import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from . import calib, config
from .arm import ArmError, Stopped, make_arm
from .camera import make_camera
from .depth import make_depth
from .grasp import plan
from .hand import make_hand
from .locate import make_locator
from .words import parse


class SessionError(Exception):
    pass


HELP = 'I did not understand. Try "pick up the red cup", "open hand", "move up 20" or "home"'


class Session:
    """One robot, one job at a time. The panel, voice, command line and ROS all use this."""

    def __init__(self, cfg, arm=None, hand=None):
        self.cfg = cfg
        self.world = None
        if "sim" in (cfg["camera"]["backend"], cfg["arm"]["backend"], cfg["hand"]["backend"]):
            from .sim import SimWorld

            self.world = SimWorld(cfg)
        self.log, self.listeners = [], []
        self.state, self.message, self.step_name, self.item = "idle", "Ready", "", ""
        self.target = None
        self._job = threading.Lock()
        self._gen = 0
        self._state_lock = threading.RLock()
        self._views = []
        self._whisper, self._whisper_lock = None, threading.Lock()

        self.camera, self.camera_error = None, ""
        try:
            self.camera = make_camera(cfg, self.world)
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

        self.sim_camera = cfg["camera"]["backend"] == "sim"
        self.calib = {} if self.sim_camera else config.load_calib(cfg)
        if self.sim_camera:
            # [cheesecake] Kept in memory, never written over the real calibration
            R, t = self.world.view.robot
            self.calib = {"lens": {**self.world.lens, "size": list(self.world.size), "rms": 0.0}}
            self.calib["table"] = calib.calibrate_table(self.camera.read(), self.calib["lens"], cfg)
            self.calib["robot"] = {"R": R.tolist(), "t": t.tolist(), "error_mm": 0.0}

    # [cheesecake] State

    def _say(self, text):
        self.message = text
        self.log = (self.log + [{"t": time.strftime("%H:%M:%S"), "text": text}])[-50:]
        for f in self.listeners:
            f()

    def _set(self, state, text, step="", gen=None):
        with self._state_lock:
            if gen is not None and gen != self._gen:
                raise Stopped("Stopped")
            self.state, self.step_name = state, step
            self._say(text)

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
            "arm": {**a.dict(), "pose": list(a.pose)},
            "arm_backend": self.cfg["arm"]["backend"],
            "hand": {"backend": self.cfg["hand"]["backend"], "closed": self.hand_dev.closed},
            "camera_ok": self.camera is not None,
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
            "log": self.log,
        }

    # [cheesecake] Commands

    def command(self, text):
        action, arg = parse(text)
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
        return {"home": self.home, "confirm": self.confirm, "cancel": self.cancel}[action]() or "OK"

    def stop(self):
        with self._state_lock:
            self._gen += 1
            self.target = None
        try:
            self.arm.stop()
        except Exception as e:
            self._set("stopped", f"STOP FAILED: {e}. Press the emergency stop on the robot")
            raise
        self._set("stopped", "Stopped. Check the arm, then press Enable")

    def enable(self):
        with self._exclusive():
            self.arm.enable()
            self._set("idle", "Arm enabled")

    def disable(self):
        with self._state_lock:
            self._gen += 1
            self.target = None
        self.arm.disable()
        self._set("idle", "Arm disabled")

    def _exclusive(self):
        return _Exclusive(self)

    def _manual(self):
        with self._state_lock:
            if self.state == "confirm":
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
            self.arm.move_l(p[0], p[1], travel, p[3])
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

    def pick(self, item):
        self.view()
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
        threading.Thread(target=self._run, args=(self._find, gen, item), daemon=True).start()
        return f"Looking for: {item}"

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
        box = self.locator.find(img, item)
        if box is None:
            raise SessionError(f"I cannot see: {item}")
        self._set("locating", f"Found: {item}", "Measuring height", gen)
        t = plan(img, box, self.depth(img) if self.depth else None, view, self.cfg, item)
        for p in t.poses.values():
            self.arm.check(p)
        with self._state_lock:
            if gen != self._gen:
                raise Stopped("Stopped")
            self.target = t
            self._set("confirm", f"Found {item}: {t.width:.0f} mm wide, {t.height:.0f} mm tall. Pick it up?")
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
        p = Path(self.cfg["data_dir"]) / "calibration.json"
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
