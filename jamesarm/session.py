import re
import tempfile
import threading
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

from . import calib, config
from .agent import Agent
from .arm import ArmError, Stopped, make_arm
from .camera import list_cameras, make_camera
from .depth import coordinates, make_depth
from .grasp import plan
from .hand import make_hand
from .kinematics import ik, reachable
from .locate import make_locator
from .sim import SimWorld
from .words import parse


class SessionError(Exception):
    pass


class Busy(SessionError):
    pass


HELP = 'I did not understand. Try "pick up the red cup", "open hand", "move up 20" or "home"'


# [cheesecake] Clear pick orders skip the language model
PLAIN_PICK = re.compile(r"(?:please |can you |could you )?(?:pick up|pick|grab|get|fetch|bring)\b", re.I)


def overlap(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    both = max(0, w) * max(0, h)
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


class Session:
    """One robot, one job at a time. The panel, voice, command line and ROS all use this."""

    world_class = SimWorld

    def __init__(self, cfg, arm=None, hand=None):
        self.cfg = cfg
        self.world = None
        if "sim" in (cfg["camera"]["backend"], cfg["arm"]["backend"], cfg["hand"]["backend"]):
            self.world = self.world_class(cfg)
        self.log, self.listeners = [], []
        self._file_lock = threading.Lock()
        self.log_file = Path(cfg["log_dir"]) / f"{time.strftime('%Y-%m-%d_%H-%M-%S')}.txt"
        used = ", ".join(f"{k} {cfg[k]['backend']}" for k in ("arm", "hand", "camera", "locate"))
        self._write(f"JamesArm started ({type(self).__name__}): {used}")
        self._note(f"Log file: {self.log_file}")
        self.state, self.message, self.step_name, self.item = "idle", "Ready", "", ""
        self.target = None
        self.found = None
        self._job = threading.Lock()
        self._depth_lock = threading.Lock()
        self._locate_lock = threading.Lock()
        self._last_id = 0
        self.agent, self.chat_log = Agent(cfg), []
        self._gen = 0
        self._state_lock = threading.RLock()
        self._views = []
        self._whisper, self._whisper_lock = None, threading.Lock()

        self.camera, self.camera_error = None, ""
        self.first_camera = cfg["camera"].get("name") or ""
        try:
            self.camera = make_camera(cfg, self.world, self._note)
        except Exception as e:
            self.camera_error = str(e)
        self.arm = arm or make_arm(cfg, self.world)
        # [cheesecake] With a real camera, a simulated hand has nothing to hold
        sim_scene = self.world if cfg["camera"]["backend"] == "sim" else None
        self.hand_dev = hand or make_hand(cfg, sim_scene)
        if self.world and cfg["arm"]["backend"] != "sim":
            self.world.track = lambda: self.arm.state().pose
        self.locator = make_locator(cfg)
        self.depth = make_depth(cfg, self.world)
        try:
            self.arm.connect()
        except Exception as e:
            self._say(f"Arm not connected: {e}")

        self.mount = {**cfg["hand"]["mount"], **config.load_calib(cfg).get("mount", {})}
        self.sim_camera = cfg["camera"]["backend"] == "sim"
        self.calib = {} if self.sim_camera else config.load_calib(cfg)
        if self.sim_camera:
            # [cheesecake] Kept in memory, never written over the real calibration
            self.calib = self._sim_calib()

    def _sim_calib(self):
        R, t = self.world.view.robot
        lens = {**self.world.lens, "size": list(self.world.size), "rms": 0.0}
        table = calib.calibrate_table(self.camera.read(), lens, self.cfg)
        return {"lens": lens, "table": table, "robot": {"R": R.tolist(), "t": t.tolist(), "error_mm": 0.0}}

    # [cheesecake] State

    def _say(self, text):
        self.message = text
        self._note(text)

    def _note(self, text, bad=False):
        """A line for the Output tab only."""
        last = self.log[-1] if self.log else {}
        if last.get("text") != text:
            self.log = (self.log + [{"t": time.strftime("%H:%M:%S"), "text": text, "bad": bad}])[-300:]
            self._write(("ERROR  " if bad else "") + text)
        for f in self.listeners:
            f()

    def _write(self, text):
        # [cheesecake] A full disk or a locked file must never stop the arm's work
        try:
            with self._file_lock:
                self.log_file.parent.mkdir(parents=True, exist_ok=True)
                with self.log_file.open("a", encoding="utf-8") as f:
                    f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}\n")
        except OSError:
            pass

    def _set(self, state, text, step="", gen=None):
        with self._state_lock:
            if gen is not None and gen != self._gen:
                raise Stopped("Stopped")
            self.state, self.step_name, self.message = state, step, text
            self._note(f"{text}: {step}" if step else text, bad=state in ("failed", "stopped"))
            for f in self.listeners:
                f()

    def status(self):
        a = self.arm.state()
        t = self.target
        c = self.calib
        return {
            "state": self.state,
            "message": self.message,
            "step": self.step_name,
            "item": self.item,
            "busy": self._job.locked(),
            "target": t.public() if t and self.state in ("confirm", "picking") else None,
            "arm": {**a.dict(), "pose": list(a.pose), "joints": ik(*a.pose) if a.connected else None},
            "workspace": self.cfg["arm"]["workspace"],
            "mount": self.mount,
            "setup": self._setup(),
            "chat": self.chat_log,
            "arm_backend": self.cfg["arm"]["backend"],
            "hand": {"backend": self.cfg["hand"]["backend"], "closed": self.hand_dev.closed, "thumb_turn": self.cfg["hand"]["thumb_turn"]},
            "camera_ok": self.camera is not None and getattr(self.camera, "on", True) is not False,
            "camera": "Simulated camera" if self.sim_camera else getattr(self.camera, "name", "") or None,
            "locate_backend": self.cfg["locate"]["backend"],
            "depth_backend": self.cfg["depth"]["backend"],
            "calib": {
                "lens": "lens" in c,
                "table": "table" in c,
                "robot": "robot" in c,
                "lens_photos": len(self._views),
                "lens_rms": c.get("lens", {}).get("rms"),
                "table_error_mm": c.get("table", {}).get("error_mm"),
                "robot_error_mm": c.get("robot", {}).get("error_mm"),
                "touched": c.get("touched", {}),
                "markers": [str(k) for k in self.cfg["table"]["markers"]],
            },
            "speed": self.arm._speed,
            "scan_items": self.cfg["locate"]["items"],
            "found": self.found,
            "log": self.log,
        }

    # [cheesecake] Commands

    def _parse(self, text):
        action, arg = parse(text)
        # [cheesecake] "There is nothing" only means something while the app says it is blocked
        return ("unknown", None) if action == "ignore" and self.state != "blocked" else (action, arg)

    def command(self, text):
        action, arg = self._parse(text)
        if action == "unknown":
            raise SessionError(HELP)
        self._say(f'Heard: "{text.strip()[:120]}"')
        if action == "stop":
            self.stop()
            return "Stopped"
        if action == "pick":
            return self.pick(arg)
        if action == "hand":
            self.hand(arg)
            return "Hand open" if arg == 0 else "Hand closed"
        if action == "step":
            axis, amount = arg
            if abs(amount) > 50:
                raise SessionError("Steps by command are limited to 50")
            self.step(axis, amount)
            return f"Moved {axis.upper()} by {amount:g}"
        if action == "ignore":
            self.ignore(None, True)
            return self.message
        return {"home": self.home, "confirm": self.confirm, "cancel": self.cancel}[action]() or "OK"

    def _tell(self, text, who="arm"):
        with self._state_lock:
            self._write(f"Chat, {who}: {text}")
            self.chat_log = (self.chat_log + [{"t": time.strftime("%H:%M"), "who": who, "text": text}])[-40:]
        return text

    def chat(self, text):
        """Talk to the arm: plain commands run directly, other speech goes to the language model."""
        text = text.strip()
        if not text:
            raise SessionError("Say or type something first")
        history = self.chat_log[-6:]
        self._tell(text, "you")
        try:
            reply = self._answer(text, history)
            # [cheesecake] pick() has already said this, before its own results
            return reply if reply.startswith("Looking for: ") else self._tell(reply)
        except Exception as e:
            return self._tell(str(e) or type(e).__name__)

    def _answer(self, text, history):
        action, arg = self._parse(text)
        vague = action == "pick" and (not PLAIN_PICK.match(text) or len(arg.split()) > 4 or re.match(r"(?:some|any)", arg))
        if action != "unknown" and not vague:
            return self.command(text)
        gen = self._gen
        seen = ", ".join(sorted({i["label"] for i in self.found["items"]})) if self.found else "not looked yet"
        waiting = f" Waiting for the user to confirm picking up: {self.item}." if self.state == "confirm" else ""
        action, item, say = self.agent.ask(text, history, f"last seen on the table: {seen}.{waiting}")
        # [cheesecake] Stop was pressed while the model was thinking
        if gen != self._gen:
            return "Stopped"
        if action == "pick":
            return self.pick(item)
        if action == "look":
            return self.look([item] if item else self.cfg["locate"]["items"])
        if action == "cancel":
            return self.cancel() if self.state in ("confirm", "blocked", "locating") else "Nothing to cancel"
        return say or HELP

    def look(self, items):
        self.scan(items)
        names = [i["label"] for i in self.found["items"]]
        if not names:
            return f"I cannot see: {', '.join(items)}"
        return "I can see: " + ", ".join(f"{names.count(n)} x {n}" if names.count(n) > 1 else n for n in dict.fromkeys(names))

    def stop(self):
        with self._state_lock:
            self._gen += 1
            self.target = None
        # [cheesecake] In its own thread, a silent hand must not delay the arm's stop
        threading.Thread(target=self._stop_hand, daemon=True).start()
        try:
            self.arm.stop()
        except Exception as e:
            self._set("stopped", f"STOP FAILED: {e}. Press the emergency stop on the robot")
            raise
        self._set("stopped", "Stopped. Check the arm, then press Enable")

    def _stop_hand(self):
        try:
            self.hand_dev.stop()
        except Exception as e:
            self._set("stopped", f"The hand did not stop: {e}")

    def enable(self):
        with self._exclusive():
            self._note("Switching the motors on")
            try:
                self.arm.enable()
            except ArmError as e:
                self._note(f"Enable failed: {e}", bad=True)
                raise
            self._set("idle", "Arm enabled")

    def disable(self):
        with self._state_lock:
            self._gen += 1
            self.target = None
        self.arm.disable()
        self._set("idle", "Arm disabled")

    def reset(self):
        """Clears stuck states. Motors end off, limits and the table barrier stay."""
        with self._state_lock:
            self._gen += 1
            gen, self.target = self._gen, None
        self._note("Reset: motors off, clearing errors")
        try:
            self.arm.reset()
        except Stopped:
            raise
        except Exception as e:
            self._note(f"Reset failed: {e}", bad=True)
            self._set("failed", f"Reset failed: {e}", gen=gen)
            raise
        # [cheesecake] The old job sees the stop and ends by itself
        if self._job.acquire(timeout=3):
            self._job.release()
            text = "Reset done. Motors are off, press Enable"
        else:
            text = "Reset done, motors are off. An old job is still ending, press Enable when it lets you"
        self._set("idle", text, gen=gen)

    def _exclusive(self):
        return _Exclusive(self)

    def _manual(self):
        with self._state_lock:
            if self.state in ("confirm", "blocked"):
                self.target = None
                self._set("idle", "Pick cancelled, manual control used")
        return self._exclusive()

    def step(self, axis, amount):
        with self._manual():
            self.arm.step(**{"d" + axis: amount})

    def goto(self, x, y, z, r):
        with self._manual():
            self.arm.move_j(x, y, z, r)

    def home(self):
        with self._manual():
            self._go_home()

    def set_speed(self, percent):
        self.arm.set_speed(percent)

    def hand(self, closed):
        with self._manual():
            self.hand_dev.set(closed)

    # [cheesecake] Picking

    def _go_home(self):
        home = self.cfg["arm"]["home"]
        p = self.arm.state().pose
        if max(abs(a - b) for a, b in zip(p, home)) < 2:
            return
        travel = self.cfg["pick"]["travel_z"]
        if p[2] < travel - 1:
            x, y = p[:2]
            near = float(np.hypot(x, y))
            # [cheesecake] Too far out or too close to the base there is no straight up: the nearest distance that has one
            free = [r for r in np.arange(150, 441, 2) if reachable(x / near * r, y / near * r, travel, p[3])]
            if free and not reachable(x, y, travel, p[3]):
                far = min(free, key=lambda r: abs(r - near)) / near
                if far > 1:
                    # [cheesecake] Up first, so the hand moves out above the items
                    top = max((z for z in np.arange(p[2], travel, 5) if reachable(x, y, z, p[3])), default=p[2])
                    if top > p[2] + 1:
                        self.arm.move_l(x, y, top, p[3])
                        self.arm._abort_if_stopped()
                    self.arm.move_l(x * far, y * far, top, p[3])
                    self.arm._abort_if_stopped()
                x, y = x * far, y * far
            self.arm.move_l(x, y, travel, p[3])
        self.arm.move_j(*home[:2], max(home[2], travel), home[3])
        self.arm.move_j(*home)

    def view(self):
        missing = [k for k in ("lens", "table", "robot") if k not in self.calib]
        if missing:
            raise SessionError(f"Calibrate first: {', '.join(missing)}")
        return calib.View(self.calib["lens"], self.calib["table"], self.calib["robot"])

    def _check_markers(self, img, view):
        layout, seen = calib.marker_layout(self.cfg), calib.find_markers(img, self.cfg)
        both = [i for i in layout if i in seen]
        if len(both) < 2:
            raise SessionError("Cannot see the table markers. Clear the view and try again")
        for i in both:
            off = np.linalg.norm(view.to_table(calib._centre(seen[i]), 0)[:2] - layout[i][:2])
            if off > 6:
                raise SessionError(f"Marker {i} is {off:.0f} mm from where it was. Redo the table calibration")

    def scan(self, items):
        """List every one of these items the camera sees. Nothing moves."""
        items = list(dict.fromkeys(i.strip().lower() for i in items if i.strip()))
        if not items:
            raise SessionError("Type at least one item to look for")
        if self.camera is None:
            raise SessionError(f"No camera: {self.camera_error}")
        # [cheesecake] Own lock, so a scan never holds up the arm controls
        if not self._locate_lock.acquire(blocking=False):
            raise SessionError("Already looking, or the item finder is still loading. Try again in a moment")
        try:
            img, seen_by = self.camera.read(), getattr(self.camera, "name", "")
            found = self.locator.find_all(img, items)
            if getattr(self.camera, "name", "") != seen_by:
                raise SessionError("The camera was changed during the scan. Scan again")
            new = {
                **self._place(img, found),
                "t": time.strftime("%H:%M:%S"),
                "size": [img.shape[1], img.shape[0]],
            }
            new["items"] = self._number(new["items"])
            self.found = new
        finally:
            self._locate_lock.release()
        self._say(f"Scan found {len(found)}")

    def _number(self, items):
        # [cheesecake] An object that stayed put keeps its ID in the next scan
        old = list(self.found["items"]) if self.found else []
        for i in items:
            same = max((o for o in old if o["label"] == i["label"]), key=lambda o: overlap(o["box"], i["box"]), default=None)
            if same and overlap(same["box"], i["box"]) > 0.3:
                old.remove(same)
                i["id"] = same["id"]
            else:
                self._last_id += 1
                i["id"] = self._last_id
        return items

    def _place(self, img, found):
        # [cheesecake] A failed estimate must not lose the boxes
        items, frame, error, rough = [], None, "", False
        known = self.calib
        if not all(k in known for k in ("lens", "table", "robot")):
            try:
                known, rough = calib.rough_calibration(img, self.cfg), True
            except calib.CalibError:
                pass
        try:
            depth = self._measure(img) if found and self.depth else None
        except Exception as e:
            depth, error = None, f"No depth: {e}"
        for label, box in found:
            at = size = None
            if not error:
                try:
                    frame, at, size = coordinates(img, box, depth, known, self.cfg)
                except Exception as e:
                    error = str(e)
            items.append({"label": label, "box": list(box), "at": at, "size": size})
        return {"items": items, "frame": frame, "rough": rough, "place_error": error}

    def _setup(self):
        # [cheesecake] Measured marker positions once calibrated, planned ones before
        s, layout = self.cfg["setup"], calib.marker_layout(self.cfg)
        r = self.calib.get("robot") or {"R": [[0, 1, 0], [-1, 0, 0], [0, 0, 1]], "t": [*s["origin"], s["table_z"]]}
        spots = {str(i): (np.array(r["R"]) @ p + r["t"]).tolist() for i, p in layout.items()}
        return {**s, "table_z": float(np.mean([p[2] for p in spots.values()])), "markers": spots, "marker_size": self.cfg["table"]["marker_size"]}

    def _measure(self, img):
        with self._depth_lock:
            return self.depth(img)

    def _ready_to_pick(self):
        if self.cfg["arm"]["backend"] != "sim" and self.cfg["hand"]["backend"] == "brainco":
            # [cheesecake] plan() still aims a hand that points down, the real one points sideways
            raise SessionError("Picking with the sideways hand is not ready yet")
        self.view()

    def pick(self, item):
        self._ready_to_pick()
        if self.camera is None:
            raise SessionError(f"No camera: {self.camera_error}")
        a = self.arm.state()
        if a.stopped or not a.enabled:
            raise SessionError("Enable the arm first")
        if not self._job.acquire(blocking=False):
            raise SessionError("Busy with another job")
        with self._state_lock:
            self.target, self.item = None, item
            gen = self._gen
        text = self._tell(f"Looking for: {item}")
        threading.Thread(target=self._run, args=(self._find, gen, item), daemon=True).start()
        return text

    def confirm(self):
        with self._state_lock:
            if self.state != "confirm" or not self.target:
                raise SessionError("Nothing to confirm")
            if not self._job.acquire(blocking=False):
                raise SessionError("Busy with another job")
            t, gen = self.target, self._gen
            self.state = "picking"
        threading.Thread(target=self._run, args=(self._pick, gen, t), daemon=True).start()
        return "Picking"

    def cancel(self):
        with self._state_lock:
            if self.state == "picking":
                raise SessionError("Already moving. Use Stop")
            self._gen += 1
            self.target = None
            self._set("idle", "Cancelled")
        return "Cancelled"

    def _run(self, job, gen, arg):
        follow = None
        try:
            follow = job(gen, arg)
        except Stopped:
            pass
        except Exception as e:
            with self._state_lock:
                if gen == self._gen:
                    self.target = None
                    self._set("failed", str(e) or type(e).__name__)
                    self._write(traceback.format_exc().rstrip())
                    self._tell(self.message)
        finally:
            self._job.release()
        if follow:
            try:
                follow()
            except Exception as e:
                self._say(str(e))

    def _find(self, gen, item):
        self._set("locating", f"Looking for: {item}", "Moving out of view", gen)
        self._go_home()
        self._set("locating", f"Looking for: {item}", "Looking", gen)
        view, img = self.view(), self.camera.read()
        self._check_markers(img, view)
        with self._locate_lock:
            box = self.locator.find(img, item)
        if box is None:
            raise SessionError(f"I cannot see: {item}")
        self._set("locating", f"Found: {item}", "Measuring height", gen)
        t = plan(img, box, self._measure(img) if self.depth else None, view, self.cfg, item)
        for p in t.poses.values():
            self.arm.check(p)
        with self._state_lock:
            if gen != self._gen:
                raise Stopped("Stopped")
            self.target = t
            self._set("confirm", f"Found {item}: {t.width:.0f} mm wide, {t.height:.0f} mm tall. Pick it up?")
            self._tell(self.message)
        if not self.cfg["pick"]["confirm"]:
            return self.confirm

    def _pick(self, gen, t):
        above, down, bin_ = t.poses["above"], t.poses["down"], t.poses["bin"]
        travel = self.cfg["pick"]["travel_z"]
        say = lambda step: self._set("picking", f"Picking: {t.label}", step, gen)
        say("Opening hand")
        self.hand_dev.set(0)
        say("Moving above the object")
        p = self.arm.state().pose
        if p[2] < travel - 1:
            self.arm.move_l(*p[:2], travel, p[3])
        self.arm.move_j(*above)
        say("Going down")
        self.arm.move_l(*down)
        say("Gripping")
        self.hand_dev.set(1)
        self.arm._abort_if_stopped()
        held = self.hand_dev.holding()
        say("Lifting")
        self.arm.move_l(*above)
        if held is False or self.hand_dev.holding() is False:
            self.hand_dev.set(0)
            self._go_home()
            raise SessionError(f"The hand closed but is not holding: {t.label}")
        say("Moving to the bin")
        self.arm.move_j(*bin_[:2], max(travel, bin_[2]), bin_[3])
        self.arm.move_l(*bin_)
        say("Letting go")
        self.hand_dev.set(0)
        say("Going home")
        self._go_home()
        self.target = None
        note = "" if held else " (the hand cannot tell if it held the object)"
        self._set("idle", f"Done: {t.label}{note}", gen=gen)
        self._tell(self.message)

    # [cheesecake] Calibration

    def _need_camera(self):
        if self.sim_camera:
            raise SessionError("The simulated camera is already calibrated")
        if self.camera is None:
            raise SessionError(f"No camera: {self.camera_error}")

    def _store(self, **parts):
        self.calib = config.save_calib(self.cfg, **parts)

    def calib_photo(self):
        self._need_camera()
        found = calib.find_charuco(cv2.cvtColor(self.camera.read(), cv2.COLOR_BGR2GRAY), self.cfg)
        if not found:
            raise SessionError("Cannot see enough of the lens board. Move it closer or add light")
        self._views.append(found)
        self._say(f"Lens photo {len(self._views)} saved")

    def calib_clear_photos(self):
        self._views = []

    def calib_lens(self):
        self._need_camera()
        lens = calib.calibrate_lens(self._views, self.camera.size, self.cfg)
        # [cheesecake] The table fit depends on the lens, so it must be redone
        self.calib.pop("table", None)
        p = config.calib_file(self.cfg)
        p.unlink(missing_ok=True)
        self._store(**{**self.calib, "lens": lens})
        self._say(f"Lens calibrated, error {lens['rms']:.2f} px")

    def calib_table(self):
        self._need_camera()
        if "lens" not in self.calib:
            raise SessionError("Calibrate the lens first")
        t = calib.calibrate_table(self.camera.read(), self.calib["lens"], self.cfg)
        self._store(table=t)
        self._say(f"Table found, error {t['error_mm']:.1f} mm")

    def calib_touch(self, marker_id):
        self._need_camera()
        if self.cfg["arm"]["backend"] == "sim":
            raise SessionError("The arm is simulated. Connect the real arm to touch markers")
        if marker_id not in [str(k) for k in self.cfg["table"]["markers"]]:
            raise SessionError(f"Unknown marker {marker_id}")
        s = self.arm.state()
        if not s.connected or s.moving:
            raise SessionError("The arm must be connected and still")
        x, y, z, _ = s.pose
        tip = [x, y, z - self.cfg["table"]["pointer_length"]]
        self._store(touched={**self.calib.get("touched", {}), marker_id: tip})
        self._say(f"Marker {marker_id} recorded")

    def calib_robot(self):
        self._need_camera()
        r = calib.calibrate_robot(self.calib.get("touched", {}), self.cfg)
        self._store(robot=r)
        self._say(f"Robot linked to the table, error {r['error_mm']:.1f} mm")

    # [cheesecake] Camera picture and voice

    def jpeg(self):
        try:
            img = self.camera.read()
        except Exception:
            return None
        t = self.target
        if t:
            cv2.polylines(img, [np.int32(t.outline)], True, (0, 220, 255), 2)
            x1, y1, x2, y2 = t.box
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 160, 0), 1)
            view = self.view()
            a = np.radians(t.yaw - self.cfg["hand"]["yaw_offset"])
            d = np.array([np.cos(a), np.sin(a), 0]) * t.width / 2
            c = np.array([t.x, t.y, t.z])
            p, q = view.to_pixel(view.from_robot([c - d, c + d]))
            cv2.line(img, tuple(np.int32(p).tolist()), tuple(np.int32(q).tolist()), (255, 255, 255), 3)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buf.tobytes() if ok else None

    def depth_jpeg(self):
        """Depth of the live picture as colours: (jpeg, nearest mm, farthest mm)."""
        if self.depth is None:
            raise SessionError("Depth is set to fixed in the config, there is nothing to show")
        if self.camera is None:
            raise SessionError(f"No camera: {self.camera_error}")
        # [cheesecake] Skip instead of queueing, the page asks again
        if not self._depth_lock.acquire(blocking=False):
            raise SessionError("Depth is busy")
        try:
            d = self.depth(self.camera.read())
        finally:
            self._depth_lock.release()
        near, far = np.percentile(d, [2, 98])
        shade = np.uint8(np.clip((far - d) / max(far - near, 1), 0, 1) * 255)
        ok, buf = cv2.imencode(".jpg", cv2.applyColorMap(shade, cv2.COLORMAP_TURBO))
        return buf.tobytes(), float(near), float(far)

    def cameras(self):
        """What the camera menu shows. Opens no camera."""
        if self.sim_camera:
            return {"cameras": [{"index": 0, "name": "Simulated camera"}], "index": 0}
        return {"cameras": list_cameras(), "index": self.camera.index if self.camera else None}

    def use_camera(self, index):
        """Switch to this camera, or open the same one again."""
        if self.sim_camera:
            raise SessionError("The simulated camera has nothing to switch")
        with self._manual():
            name = next((c["name"] for c in list_cameras() if c["index"] == index), None)
            if name is None:
                raise SessionError(f"Camera {index} is not connected. Press Refresh")
            other = name != self.camera.name
            self.first_camera = self.first_camera or self.camera.name
            self.camera.use(index, name)
            if other:
                # [cheesecake] Another camera sees from another place: its own calibration, never this one's
                self.found = None
                self._camera_changed(name)
            self._say(f"Opening {name}")

    def _camera_changed(self, name):
        first = self.first_camera.lower() in name.lower() if self.first_camera else False
        self.cfg["camera"]["calib"] = "" if first else "_" + "".join(c if c.isalnum() else "_" for c in name)
        self.calib = config.load_calib(self.cfg)

    def transcribe(self, audio):
        with self._whisper_lock:
            if self._whisper is None:
                from faster_whisper import WhisperModel

                v = self.cfg["voice"]
                self._whisper = WhisperModel(v["model"], device=v["device"], compute_type="int8")
            with tempfile.TemporaryDirectory() as d:
                f = Path(d) / "clip"
                f.write_bytes(audio)
                parts, _ = self._whisper.transcribe(str(f), language="en", vad_filter=True, beam_size=5)
                text = " ".join(p.text for p in parts).strip()
        if not text:
            raise SessionError("I did not hear anything")
        return text

    def close(self):
        self._write("JamesArm closed")
        try:
            self.arm.close()
        finally:
            if self.camera:
                self.camera.close()


class _Exclusive:
    def __init__(self, s):
        self.s = s

    def __enter__(self):
        if not self.s._job.acquire(blocking=False):
            raise SessionError("Busy with another job")

    def __exit__(self, *exc):
        self.s._job.release()
