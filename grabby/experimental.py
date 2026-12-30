import json
import threading
import time
from dataclasses import replace
from math import atan2, cos, degrees, sin
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from . import calib
from .arm import ArmError, Stopped
from .armview import arm_pieces
from .grasp import GraspError, Target, find_shift, item_outline
from .grip import GentleGrip, ThumbBlocked, choose, is_egg, preset_grip
from .hand import JOINTS, ZERO_S, HandError
from .kinematics import reachable
from .markerless import ENOUGH, MIN_SPOTS, NOT_SEEN, arm_mask, arm_seen, moved_in_view, solve_camera
from .progress import Progress
from .rimfit import RIM, find_again, fit_round
from .session import Busy, Session, SessionError, overlap
from .shape import Shape, fit_item
from .side_grasp import HAND_BELOW, PALM, SKIN, THUMB_FRONT, WRAP, between, check, follow, frame, hits, lowest_grip, moving, plan_grasp, shapes
from .sim import SimWorld
from .visual import arm_points, as_obstacle, not_table, reach_outline, tiles, unknown_things, work_area

# [cheesecake] Below this share of the learned fit, the camera or robot is not where it was
SAME = 0.5
TABLE, HIDDEN = "another table", "the spot hidden behind the arm"
# [cheesecake] A robot arm scores 0.32 or more when it is in the picture, at most 0.13 when it is not
ARM_SCORE = 0.22
# [cheesecake] (part of the config, key, name, hint, smallest, largest, step)
TUNE = (
    ("locate", "confidence", "Confidence", "How sure it must be about an item. Lower finds more, also wrong ones", 0.05, 0.6, 0.01),
    ("locate", "min_size", "Smallest item", "Shorter side in pixels. Smaller finds are dropped", 4, 80, 1),
    ("experimental", "table_tolerance", "Obstacle colour", "Colour difference from bare table that counts as an obstacle. Raise it if bare table is marked", 4, 30, 1),
    ("experimental", "smallest", "Smallest obstacle", "Pixels. Smaller spots are ignored", 20, 600, 10),
    ("experimental", "margin", "Free space", "Millimetres kept free around the hand", 3, 30, 1),
    ("experimental", "clearance", "Table gap", "Millimetres the hand always stays above the table. Used unless you set the barrier yourself", 8, 60, 1),
    ("experimental", "grip_up", "Grip higher", "Millimetres added to the lowest grip height. Tall items only", 0, 80, 5),
    ("experimental", "gap", "Palm distance", "Millimetres between palm and item after the slide. Items 48 mm and wider are then pressed onto the palm", 2, 25, 1),
    ("experimental", "check_hold", "Check the hold", "1: open and try again if the hand seems empty. 0: never open by itself", 0, 1, 1),
    ("experimental", "egg_up", "Egg height", "Millimetres from the table to the middle of the egg on its holder. Ask for the egg again after a change", 125, 200, 1),
    ("experimental", "grab", "Grab wide items", "1: against the palm. 0: pinched with the fingertips", 0, 1, 1),
)
# [cheesecake] On or off, with their own control on the page. The sliders' reset leaves them alone
SWITCHES = ("check_hold", "grab")
# [cheesecake] Drawn as cylinders in the 3D view
CANS = {"can", "tin", "soda", "coke", "beer"}
ROUND = CANS | {"can", "bottle", "cup", "mug", "jar", "tin", "glass"}
is_round = lambda name: not ROUND.isdisjoint(name.lower().split())
# [cheesecake] mm: egg middle to its top, fingertips above the wrist, and the sizes an egg can have in the picture
EGG_HALF, TIPS, EGG_SIZE = 25, 15, (34, 72)
# [cheesecake] Worst round fit taken if the name does not say it is round
ROUND_FIT = 0.35
# [cheesecake] mm. Smaller moves of the item are noise. The most it may move with the hand low beside it: not seen there yet, seen before
NOISE, MOST_OFF = 1.5, (30, 15)
# [cheesecake] Least likeness that counts as the same item, and most of it the arm may hide
ALIKE, MOST_HIDDEN = 0.5, 0.35
# [cheesecake] Largest step down while finding the lowest point, mm
LOWER_STEP = 5
FIND, SPOTS, SOLVE, REST = "Find the arm", "Look from 12 spots", "Work out the position", "Choose resting places"


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


# [cheesecake] First bit of the lift, then the fingers must still be kept open, mm
TEST_LIFT = 20


class Lost(SessionError):
    """The item is not where it was, seen from beside it."""


class SideWorld(SimWorld):
    """The fixed setup with the sideways hand, no markers. Items turn with the arm while held."""

    show_markers = False

    def __init__(self, cfg, seed=0):
        super().__init__(cfg, seed)
        self.lens = {"K": [[1020, 0, self.size[0] / 2], [0, 1020, self.size[1] / 2], [0, 0, 1]], "dist": [0, 0, 0, 0, 0]}
        self.look_from((600, -60, 1150), 0)
        self.objects = {
            "yellow": dict(pos=np.array([90.0, 60.0, 0.0]), size=(50, 50, 155), yaw=20.0),
            "blue": dict(pos=np.array([20.0, 170.0, 0.0]), size=(40, 40, 25), yaw=0.0),
            "green": dict(pos=np.array([310.0, 70.0, 0.0]), size=(55, 55, 150), yaw=0.0, round=True),
        }

    def look_from(self, spot, turn, tilt=(3.0, -2.0)):
        """Camera at robot X, Y and height above the table, looking down. At turn 0 the robot is on the right."""
        robot = calib.planned_robot(self.cfg)
        Rr, tr = np.array(robot["R"], float), np.array(robot["t"], float)
        a = np.radians(turn)
        spin = np.array([[cos(a), -sin(a), 0], [sin(a), cos(a), 0], [0, 0, 1]])
        R = cv2.Rodrigues(np.radians([*tilt, 0.0]))[0] @ spin @ np.array([[0.0, -1, 0], [-1, 0, 0], [0, 0, -1]])
        cam = Rr.T @ (np.array([spot[0], spot[1], spot[2] + tr[2]]) - tr)
        self.view = calib.View(self.lens, {"rvec": cv2.Rodrigues(R)[0].ravel(), "tvec": -R @ cam}, robot)

    def _render(self):
        img, depth = super()._render()
        pieces = arm_pieces(self.pose, self.cfg["hand"]["mount"], self.cfg["hand"]["thumb_turn"] / 1000)
        pieces = [self.view.from_robot(p) for p in pieces]
        far = [((p @ self.view.R.T) + self.view.tvec)[:, 2].min() for p in pieces]
        for i in np.argsort(far)[::-1]:
            px = np.clip(self.view.to_pixel(pieces[i]), -5000, 5000)
            # [cheesecake] Light arm, dark base and hand, like the real one
            colour = (70, 70, 70) if i < 4 or i % 3 and i > 12 else (215, 220, 222)
            cv2.fillConvexPoly(img, cv2.convexHull(np.int32(px)), colour, cv2.LINE_AA)
        return img, depth

    def _hand(self):
        j1 = degrees(atan2(self.pose[1], self.pose[0]))
        m = self.cfg["hand"]["mount"]
        ahead, left = frame(j1)
        wrist = np.array(self.pose[:2]) + m["forward"] * ahead + m["side"] * left
        return j1, ahead, left, wrist, self.pose[2] + m["up"]

    def arm_moved(self, pose):
        self.pose = pose
        if self.held:
            name, (f, s, dz, turn) = self.held
            j1, ahead, left, wrist, z = self._hand()
            o = self.objects[name]
            o["pos"] = self.view.from_robot([*(wrist + f * ahead + s * left), z + dz])
            o["yaw"] = turn + j1

    def hand_moved(self, closed):
        self.closed = closed
        if self.track:
            self.arm_moved(self.track())
        if closed < 0.5:
            if self.held:
                self.objects[self.held[0]]["pos"][2] = 0
            self.held = None
            return
        j1, ahead, left, wrist, z = self._hand()
        for name, o in self.objects.items():
            p = self.view.to_robot(o["pos"])
            d = p[:2] - wrist
            f, s, half = d @ ahead, d @ left, np.hypot(*o["size"][:2]) / 2
            if THUMB_FRONT < f < 140 and PALM < s < PALM + half + 15 and p[2] < z < p[2] + o["size"][2]:
                self.held = (name, (f, s, p[2] - z, o["yaw"] - j1))
                return


class Experimental(Session):
    """Look once, map everything, plan the whole pick, then move from the map alone."""

    world_class = SideWorld

    def __init__(self, cfg, arm=None, hand=None):
        self.shot, self.progress, self._edge, self._last_look = None, None, None, None
        self._plan_id = 0
        # [cheesecake] Name of the item left in the hand after a pick
        self.holding = None
        if cfg["arm"]["backend"] == "sim":
            # [cheesecake] Only the simulated arm goes this low by itself, the real limit stays as set
            cfg["arm"]["workspace"]["z"][0] = cfg["experimental"]["sim_z_min"]
        cfg["experimental"]["low"] = False
        cfg["experimental"]["barrier"] = self._saved_barrier(cfg)
        self.lowering = False
        self._soft, self._last_grip, self._zero_end = None, {}, 0
        self._wrapped = None  # the grip that holds an item against the palm
        self._gentle = None  # the grip that holds an egg
        self.z_limit = cfg["arm"]["workspace"]["z"][0]
        self.tune_defaults = {k: cfg[part][k] for part, k, *_ in TUNE}
        super().__init__(cfg, arm, hand)
        self._load_tune()
        self.set_mount, self.set_home = dict(self.mount), self.cfg["arm"]["home"]
        self._load_learned()
        if hasattr(self.locator, "load"):
            # [cheesecake] Loading takes a minute or more, so it starts with the app
            threading.Thread(target=self._load_locator, daemon=True).start()

    # [cheesecake] Sliders

    def _load_tune(self):
        try:
            self._apply_tune(json.loads(self._tune_file().read_text()))
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, AttributeError):
            # [cheesecake] A damaged file must not stop the app
            self._apply_tune(self.tune_defaults)

    def _tune_file(self):
        return Path(self.cfg["data_dir"]) / "tuning.json"

    def _apply_tune(self, values):
        for part, key, _, _, low, high, step in TUNE:
            if key in values:
                v = min(max(float(values[key]), low), high)
                self.cfg[part][key] = round(v, 2) if step < 1 else round(v)

    def tune(self, values=None, reset=False):
        """The sliders. New values are kept after a restart."""
        if reset or values:
            unknown = set(values or {}) - set(self.tune_defaults)
            if unknown:
                raise SessionError(f"Unknown setting: {', '.join(sorted(unknown))}")
            new = {k: v for k, v in self.tune_defaults.items() if k not in SWITCHES} if reset else values
            old = {k: self.cfg[part][k] for part, k, *_ in TUNE}
            changed = lambda key: new.get(key, old[key]) != old[key]
            # [cheesecake] The grip must stay the one the running pick was planned for
            if changed("grab") and self._job.locked():
                raise Busy("Wait until the arm is done, then change the grip")
            if self.state in ("confirm", "blocked") and self.shot and (changed("gap") or changed("grab")):
                self._replan(new, old)
            else:
                self._apply_tune(new)
                self._set_floor()
            save_json(self._tune_file(), {k: self.cfg[part][k] for part, k, *_ in TUNE})
        return {"plan": self._plan_id, "items": [dict(zip(("key", "name", "hint", "min", "max", "step"), t[1:]), value=self.cfg[t[0]][t[1]], default=self.tune_defaults[t[1]]) for t in TUNE]}

    def _replan(self, new, old):
        """Plan again from the same picture with these sliders. If that fails, the old plan and values stay."""
        with self._exclusive():
            with self._state_lock:
                shot, gen = self.shot, self._gen
                if self.state not in ("confirm", "blocked") or not shot:
                    raise SessionError("Nothing is planned")
            self._fresh(shot)
            self._apply_tune(new)
            self._set_floor()
            gap, grab = (self.cfg["experimental"][k] for k in ("gap", "grab"))
            what, back = f"Palm distance {gap} mm", f"{old['gap']} mm"
            if grab != old["grab"]:
                what, back = ("Grab", "pinch") if grab else ("Pinch", "grab")
            try:
                self._propose(gen, shot["look"])
            except BaseException as e:
                self._apply_tune(old)
                self._set_floor()
                if isinstance(e, GraspError):
                    raise SessionError(f"{what} does not work here: {e}. Kept {back}") from e
                raise
            self._note(f"{what}, planned again")

    def preview(self, again=False):
        """What the current sliders find in the live picture. Moves nothing."""
        if self.camera is None:
            raise SessionError(f"No camera: {self.camera_error}")
        if self._job.locked() or not self._locate_lock.acquire(blocking=False):
            raise Busy("Busy, or the item finder is still loading. Try again in a moment")
        try:
            start = time.monotonic()
            if not again or self._last_look is None:
                self._last_look = self.camera.read(), self.arm.state().pose, time.strftime("%H:%M:%S")
            img, pose, taken = self._last_look
            names = list(dict.fromkeys([*([self.item] if self.item else []), *self.cfg["locate"]["items"]]))
            if hasattr(self.locator, "scored"):
                items = self.locator.scored(img, names)
            else:
                items = [(n, None, b) for n, b in self.locator.find_all(img, names)]
            found = []
            if "learned" in self.calib:
                known = cv2.dilate(arm_mask(pose, self.calib["learned"], self.cfg, self.set_mount, img.shape[1::-1], 1, whole=True), np.ones((21, 21), np.uint8))
                for _, _, (x1, y1, x2, y2) in items:
                    known[y1:y2, x1:x2] = 1
                found = unknown_things(img, known, self.view(), self.cfg)
            return {
                "items": [{"label": n, "score": s, "box": list(b)} for n, s, b in items],
                "obstacles": [o["px"] for o in found],
                "size": [img.shape[1], img.shape[0]],
                "took_s": round(time.monotonic() - start, 2),
                "t": taken,
            }
        finally:
            self._locate_lock.release()

    def _load_learned(self):
        self.scene, self.mount, self.cfg["arm"]["home"] = None, dict(self.set_mount), self.set_home
        file = self._scene_file()
        if "learned" in self.calib and file.exists():
            with np.load(file) as f:
                self.scene = f["empty"], f["known"]
            self._use(self.calib["learned"])
        else:
            self.calib.pop("learned", None)
        self._set_floor()

    def set_low(self, on):
        """Grip at the lowest height the hand can go, below arm.workspace. Off at every start."""
        with self._manual():
            z = self.arm.state().pose[2]
            was, self.cfg["experimental"]["low"] = self.cfg["experimental"]["low"], on
            if not on and z < self._floor() - 0.5:
                self.cfg["experimental"]["low"] = was
                raise SessionError(f"The arm is at Z {z:.0f}. Raise it above {self.z_limit} first")
            self._set_floor()
            self._say(f"Low grip on: the arm may go down to Z {self._floor():.0f}" if on else f"Low grip off: lowest Z is {self._floor():.0f}")

    def _floor(self):
        # [cheesecake] The hand and suction cup still stay clear of the table, 1 mm for rounding. A lowest point Q set replaces arm.workspace
        low = self.cfg["setup"]["table_z"] + lowest_grip(self.cfg, self.mount) - self.mount["up"] - 1
        return low if self.cfg["experimental"]["low"] or self.cfg["experimental"].get("barrier") is not None else max(self.z_limit, low)

    # [cheesecake] Table barrier

    @staticmethod
    def _saved_barrier(cfg):
        try:
            return float(json.loads((Path(cfg["data_dir"]) / "barrier.json").read_text())["z"])
        except (OSError, ValueError, TypeError, KeyError):
            return None

    def set_barrier(self, here):
        """here: the arm's height now is the lowest it may ever go. Off: calculated from table and hand again."""
        with self._manual():
            z = None
            if here:
                a = self.arm.state()
                if not a.connected or a.moving:
                    raise SessionError("The arm must be connected and still")
                z = round(a.pose[2], 1)
            save_json(Path(self.cfg["data_dir"]) / "barrier.json", {"z": z})
            self.cfg["experimental"]["barrier"], self.lowering = z, False
            self._set_floor()
            self._say(f"Table barrier {'set here' if here else 'calculated'}: the arm never goes below Z {self.cfg['arm']['barrier']:.0f}")

    def find_lowest(self, on):
        """Calibrating: single Z steps may go below the barrier, 5 mm at most, until set, cancelled or stopped."""
        with self._manual():
            self.lowering = on
            self._say("Finding the lowest point: step Z down until the hand is just above the table, then press Set" if on else "Finding the lowest point: ended")

    def step(self, axis, amount):
        if not (self.lowering and axis == "z" and amount < 0):
            return super().step(axis, amount)
        if amount < -LOWER_STEP:
            raise SessionError(f"While finding the lowest point, steps down are {LOWER_STEP} mm at most")
        with self._manual():
            arm = self.cfg["arm"]
            try:
                # [cheesecake] Open only for this one step, every other move keeps the barrier
                arm["barrier"] = -400
                arm["workspace"]["z"][0] = -400
                self.arm.step(dz=amount)
            finally:
                self._set_floor()

    def stop(self):
        self.lowering = False
        super().stop()

    def reset(self):
        self.lowering = False
        super().reset()

    def _set_floor(self):
        # [cheesecake] The arm itself refuses anything lower, whoever asks
        self.cfg["arm"]["barrier"] = self.cfg["setup"]["table_z"] + lowest_grip(self.cfg, self.mount) - self.mount["up"] - 1
        self.cfg["arm"]["workspace"]["z"][0] = self._floor()

    def _camera_changed(self, name):
        super()._camera_changed(name)
        self._load_learned()

    def _load_locator(self):
        with self._locate_lock:
            self._note("Loading the item finder")
            start = time.monotonic()
            try:
                self.locator.load()
                self._note(f"Item finder ready after {time.monotonic() - start:.0f} s")
            except Exception as e:
                self._note(f"Item finder not loaded, it tries again when needed: {e}", bad=True)

    def _scene_file(self):
        return Path(self.cfg["data_dir"]) / f"learned_scene{self.cfg['camera'].get('calib', '')}.npz"

    def _use(self, learned):
        self.calib = {**self.calib, "learned": learned, **{k: learned[k] for k in ("lens", "table", "robot")}}
        # [cheesecake] The pictures also showed where the hand really sits on the arm
        self.mount = {**self.set_mount, **learned["mount"]}
        self.cfg["arm"]["home"] = learned["park"]
        self._set_floor()

    def _sim_calib(self):
        return {}

    def status(self):
        shown = self._shown()
        plan = {"plan": shown["id"] if shown else 0, "taken": shown["t"] if shown else None}
        plan["low"] = self.cfg["experimental"]["low"]
        plan["grab"] = bool(self.cfg["experimental"]["grab"])
        plan["check_hold"] = bool(self.cfg["experimental"]["check_hold"])
        plan["holding"] = self.holding
        learned = self.calib.get("learned")
        plan["learned"] = f"Done, within about {max(learned['error_mm'], 2):.0f} mm, {learned['spots']} spots" if learned else "Not done"
        return {**super().status(), "experimental": plan, "progress": self.progress and self.progress.public()}

    def _shown(self):
        """The plan on screen, or None."""
        return self.shot if self.state in ("confirm", "blocked", "picking") else None

    def plan_data(self):
        """The whole plan for the page: every move, the path and what is around it."""
        shot = self._shown()
        return shot["data"] if shot else {"id": 0, "item": "", "grip": "", "blocked": "", "ignored": 0, "path": [], "things": [], "moves": [], "obstacles": [], "size": None}

    def _ready_to_pick(self):
        if "learned" not in self.calib:
            raise SessionError("Open Debug and press Learn camera position first")
        self._empty_hand()

    def _empty_hand(self):
        # [cheesecake] Both a pick and learning open the hand, which would drop it
        if self.holding:
            raise SessionError(f"The hand still holds: {self.holding}. Hold it yourself, then say: open hand")

    def _setup(self):
        out = {**super()._setup(), "markerless": True, "reach": self._reach()}
        if "learned" in self.calib:
            view = self.view()
            x, y, _ = view.to_robot(view.cam).tolist()
            out["camera"] = [x, y, float(view.cam[2])]
        return out

    def learn_camera(self):
        """Look at the arm itself at known spots. The arm moves."""
        if (self.cfg["arm"]["backend"] == "sim") != self.sim_camera:
            raise SessionError("This needs the real camera and the real arm together")
        if self.camera is None:
            raise SessionError(f"No camera: {self.camera_error}")
        a = self.arm.state()
        if a.stopped or not a.enabled:
            raise SessionError("Enable the arm first")
        self._empty_hand()
        if not self._job.acquire(blocking=False):
            raise SessionError("Busy with another job")
        with self._state_lock:
            self.target = None
            gen = self._gen
        threading.Thread(target=self._run, args=(self._learn, gen, None), daemon=True).start()

    def _spots(self):
        # [cheesecake] All high enough to pass over 200 mm tall items
        box = self.cfg["arm"]["workspace"]
        for n, z in enumerate((140, 90, 40)):
            for x, y in ((235, -140), (310, -70), (310, 70), (235, 140))[:: 1 if n % 2 else -1]:
                p = (float(x + 35 * n), float(y), float(z), degrees(atan2(y, x + 35 * n)))
                if reachable(*p) and all(box[a][0] <= v <= box[a][1] for a, v in zip("xyz", p)):
                    yield p

    def _learn(self, gen, _):
        loading = hasattr(self.locator, "load") and self.locator.model is None
        self.progress = p = Progress("Learning the camera position", [(FIND, 90 if loading else 8), (SPOTS, 50), (SOLVE, 25), (REST, 8)])
        try:
            self._learn_steps(gen, p)
            p.finish("done")
        except BaseException as e:
            p.finish("stopped" if isinstance(e, Stopped) else "failed")
            raise
        finally:
            for s in p.public()["stages"]:
                if s["took_s"]:
                    self._note(f"{s['name']}: {s['took_s']} s")

    def _learn_steps(self, gen, p):
        spots, poses, looks = list(self._spots()), [], []
        say = lambda step: self._set("learning", "Learning the camera position", step, gen)
        say("Looking for the arm")
        p.to(FIND)
        if not self._arm_in(self.camera.read()):
            raise SessionError(f"{NOT_SEEN}. Nothing was moved")
        self.hand_dev.set(0)
        say("Moving up")
        p.to(SPOTS, 0.0)
        self._go_home()
        for n, spot in enumerate(spots, 1):
            say(f"Spot {n} of {len(spots)}")
            looks.append(self._look_at(spot))
            poses.append(self.arm.state().pose)
            p.to(SPOTS, n / len(spots))
            self._note("Picture taken at X {:.1f}, Y {:.1f}, Z {:.1f}, R {:.1f}".format(*poses[-1]))
            if n == MIN_SPOTS and not moved_in_view(looks):
                raise SessionError(NOT_SEEN)
        self._go_home()
        say("Working out the camera position")

        def tell(done):
            # [cheesecake] Stop ends the calculation too
            if gen != self._gen:
                raise Stopped("Stopped")
            p.to(SOLVE, done)

        tell(0.0)
        learned, self.scene = solve_camera(poses, looks, self.cfg, self.set_mount, tell)
        m = learned["mount"]
        self._note(f"Outline {learned['error_px']:.1f} px off, {learned['error_mm']:.1f} mm between two halves of the pictures, {learned['spots']} of {len(spots)} spots used")
        self._note(f"Hand mount: forward {m['forward']:.1f}, up {m['up']:.1f} mm (set: {self.set_mount['forward']:g}, {self.set_mount['up']:g})")
        say("Choosing resting places")
        p.to(REST)
        learned["park"], learned["aside"] = self._parks(learned)
        if not self.sim_camera:
            np.savez_compressed(self._scene_file(), empty=self.scene[0], known=self.scene[1])
            self._store(learned=learned)
        self._use(learned)
        self._go_home()
        self._set("idle", f"Camera position learned from {learned['spots']} spots, within about {max(learned['error_mm'], 2):.0f} mm", gen=gen)

    def _arm_in(self, img):
        """Whether the locator sees a robot arm in the picture."""
        if self.cfg["locate"]["backend"] == "color":
            return True
        with self._locate_lock:
            if hasattr(self.locator, "scored"):
                see = lambda pic: self.locator.scored(pic, ["robot arm"], ARM_SCORE)
            else:
                see = lambda pic: self.locator.find_all(pic, ["robot arm"])
            # [cheesecake] The camera may be mounted any way round, the model misses an upside-down arm
            return any(see(np.ascontiguousarray(np.rot90(img, k))) for k in range(4))

    def _parks(self, learned):
        """Two resting poses, both in the picture, that together hide the least of the table."""
        size, box = self.scene[0].shape[1::-1], self.cfg["arm"]["workspace"]
        view = calib.View(*(learned[k] for k in ("lens", "table", "robot")))
        table = np.zeros((size[1] // 4, size[0] // 4), np.uint8)
        # [cheesecake] Straight ahead matters most, items are usually there
        for turn, worth in ((110, 1), (50, 3)):
            cv2.fillPoly(table, [np.int32(work_area(view, self.cfg["setup"]["table_z"], turn=turn) / 4)], worth)
        ways = []
        for r in (220, 260, 300, 340):
            for q in range(-80, 81, 10):
                x, y = r * frame(q)[0]
                ways += [(float(x), float(y), float(z), float(q)) for z in (150, 210)]
        ways = [p for p in ways if reachable(*p) and all(box[a][0] <= v <= box[a][1] for a, v in zip("xyz", p))]
        ways = [p for p in ways if arm_seen(self.scene[0], p, learned, self.scene, self.cfg, self.set_mount)[0] >= 2 * ENOUGH]
        if not ways:
            raise SessionError("No resting place keeps the arm in the picture. Aim the camera more at the robot")
        masks = [cv2.dilate(arm_mask(p, learned, self.cfg, self.set_mount, size), np.ones((5, 5), np.uint8)) for p in ways]
        alone = [int((m * table).sum()) for m in masks]
        first = int(np.argmin(alone))
        both = [int((m * masks[first] * table).sum()) + 0.01 * a for m, a in zip(masks, alone)]
        return list(ways[first]), list(ways[int(np.argmin(both))])

    def _clear_picture(self, first):
        """The table without the arm, from two pictures with the arm in two places, and the mask still hidden."""
        def arm(pose):
            m = arm_mask(pose, self.calib["learned"], self.cfg, self.set_mount, first.shape[1::-1], 1, whole=True)
            return cv2.dilate(m, np.ones((21, 21), np.uint8)) > 0

        one = arm(self.arm.state().pose)
        second = self._look_at(self.calib["learned"]["aside"])
        self._check_arm()
        two = arm(self.arm.state().pose)
        free = ~one & ~two
        # [cheesecake] The camera changes its exposure by itself
        gain = np.median(first[free]) / max(float(np.median(second[free])), 1) if free.any() else 1
        img = first.copy()
        img[one] = np.uint8(np.clip(second[one] * gain, 0, 255))
        return img, np.uint8(one & two)

    def _look_at(self, spot):
        self.arm.move_j(*spot)
        self.arm._abort_if_stopped()
        # [cheesecake] Let the arm stop shaking and the camera catch up
        time.sleep(self.cfg["experimental"]["look_s"])
        return self.camera.read()

    def _check_arm(self):
        """The arm must be in the picture, where its joints and the learned position say. Moves nothing."""
        if self.sim_camera != (self.cfg["arm"]["backend"] == "sim"):
            return
        points, fit = arm_seen(self.camera.read(), self.arm.state().pose, self.calib["learned"], self.scene, self.cfg, self.set_mount)
        if points < ENOUGH:
            raise SessionError("The arm is not in the picture, so nothing was moved. Bring it into view first")
        if fit < SAME:
            raise SessionError("The arm is not where the picture should show it. The camera or robot was moved, or the arm is covered. Press Learn camera position again")

    def _find(self, gen, item):
        say = lambda step: self._set("locating", f"Looking for: {item}", step, gen)
        say("Checking the arm is in the picture")
        self._check_arm()
        say("Moving aside")
        self._go_home()
        self._check_arm()
        say("Taking two pictures, with the arm in two places")
        img, arm = self._clear_picture(self.camera.read())
        taken = time.monotonic(), time.strftime("%H:%M:%S")
        known = {k: self.calib[k] for k in ("lens", "table", "robot")}
        view = calib.View(*known.values())
        say("Finding every item")
        with self._locate_lock:
            box, others, note = self._search(img, item)
        say("Mapping the table")
        look = self._map(img, item, box, others, arm, view)
        look.at, look.t, look.note, look.start, look.ignored = *taken, note, self.arm.state().pose, set()
        look.found["t"] = taken[1]
        self.found = look.found
        say("Planning the whole path")
        self._propose(gen, look)
        with self._state_lock:
            if gen == self._gen:
                self._tell(self.message)

    def _search(self, img, item):
        """Box of the item, [(name, box)] of everything else, and a remark if it is not sure."""
        names = [n for n in self.cfg["locate"]["items"] if n != item]
        note = ""
        if hasattr(self.locator, "scored"):
            need = self.cfg["locate"]["confidence"]
            seen = self.locator.scored(img, [item], 0.7 * need)
            best = seen[0][1] if seen else 0
            if not seen:
                raise SessionError(f"I cannot see: {item}. Try another name, or lower Confidence in Debug")
            if best < need:
                note = f"Not sure this is the right item ({best:.2f}, normally {need:.2f} or more), check the green outline. "
            mine = [(n, b) for n, s, b in seen if s >= min(best, need)]
            boxes = mine + self.locator.find_all(img, names)
        else:
            # [cheesecake] Alone first, in a list with others the real model can miss it
            mine = self.locator.find_all(img, [item])
            boxes = mine + self.locator.find_all(img, names if mine else [item, *names])
        box = next((b for n, b in boxes if n == item), None)
        if box is None:
            raise SessionError(f"I cannot see: {item}")
        others = []
        for name, b in boxes:
            # [cheesecake] One object can match two names
            if all(overlap(b, o) < 0.4 for o in [box, *(o for _, o in others)]):
                others.append((name, b))
        return box, others, note

    def _map(self, img, item, box, others, arm, view):
        """The item's possible shapes and everything around it, in robot coordinates. arm = pixels hidden by the arm."""
        tall = self.cfg["experimental"]["max_height"]
        mask, outline = item_outline(img, box, whole_box=True)
        # [cheesecake] Every shape that explains the outline. The grasp must suit them all
        words, egg = is_round(item), is_egg(item)
        could_be = [self._egg(outline, view)] if egg else None if words else fit_item(outline, view, tall)
        can = None
        if egg:
            # [cheesecake] The egg and its holder count as one column
            foot, height = could_be[0].foot, could_be[0].height
            rings = view.to_pixel(np.c_[np.r_[foot, foot], np.repeat([height, 0.0], len(foot))])
            outline = cv2.convexHull(np.float32(rings)).reshape(-1, 2).astype(float)
            mask = cv2.fillConvexPoly(mask.copy(), np.int32(outline.round()), 1)
        elif words or could_be[0].kind == "cylinder":
            can = fit_round(img, box, view, arm, not CANS.isdisjoint(item.lower().split()))
            if can and not words and can.score < ROUND_FIT:
                can = None
        if can:
            # [cheesecake] Rim and base edges tell a round item far better than its colours
            could_be = [Shape("cylinder", RIM[::2] * can.r + (can.x, can.y), can.h, can.score)]
            rings = view.to_pixel(np.c_[np.r_[RIM, RIM] * can.r + (can.x, can.y), np.repeat([can.h, 0.0], len(RIM))])
            outline = cv2.convexHull(np.float32(rings)).reshape(-1, 2).astype(float)
            mask = cv2.fillConvexPoly(np.zeros_like(mask), np.int32(outline.round()), 1)
        elif words:
            could_be = fit_item(outline, view, tall, True)
        ground = lambda f: view.to_robot(np.c_[f, np.zeros(len(f))])
        foot, height = ground(could_be[0].foot), could_be[0].height
        table_z, foot = float(foot[:, 2].mean()), foot[:, :2]
        lo, hi = foot.min(0), foot.max(0)
        x, y = ((lo + hi) / 2).tolist()

        bare = not_table(img, work_area(view, self.cfg["setup"]["table_z"]), self.cfg["experimental"]["table_tolerance"])
        near, known = cv2.dilate(mask, np.ones((13, 13), np.uint8)) > 0, mask | arm
        named, around = [], []
        for name, b in others:
            m, edge = item_outline(img, b, whole_box=True)
            named.append({**as_obstacle(name, edge, view, tall), "box": list(b), "round": is_round(name)})
            known = known | m
            if m[near].any():
                # [cheesecake] A box drawn around the item too, like a tray: only what is really there counts
                m = m & bare
                m[near] = 0
            around += tiles(name, m, view, tall, 20)
        around += unknown_things(img, known, view, self.cfg, bare)
        # [cheesecake] What the arm hides was not seen, so it is not free
        around += tiles(HIDDEN, arm, view, tall)

        mine = {"label": item, "box": list(box), "at": [x, y, table_z + height], "size": [*(hi - lo).tolist(), height], "round": could_be[0].kind == "cylinder" or is_round(item)}
        keep = lambda o: {k: v for k, v in o.items() if k != "px"}
        return SimpleNamespace(
            img=img, view=view, item=item, box=box, outline=outline, mask=mask, can=can, at_xy=(x, y), table_z=table_z, foot=foot, around=around,
            shapes=[(ground(s.foot)[:, :2], s.height, float(np.exp((s.score - could_be[0].score) / 0.01))) for s in could_be],
            found={"items": self._number([mine, *map(keep, named)]), "frame": "robot", "rough": False, "place_error": "", "size": [img.shape[1], img.shape[0]]},
        )

    def _propose(self, gen, look):
        """Plan from this look and show it. It ends in confirm, or in blocked if something is in the way."""
        size = look.img.shape[1::-1]
        left = [o for n, o in enumerate(look.around) if n not in look.ignored]
        solve = lambda things: self._plan(look, things, left)
        blocked, blocking = "", []
        try:
            best, where = solve(left)
        except GraspError as e:
            if "is in the way" not in str(e):
                raise
            blocked, best = str(e), None
            # [cheesecake] The way it would go if the marked spots were free
            fixed, table = ([o for o in left if o["label"] in kinds] for kinds in ((TABLE, HIDDEN), (TABLE,)))
            for n, fewer in enumerate((fixed, table, [])):
                try:
                    best, where = solve(fewer)
                    break
                except GraspError:
                    if n == 2:
                        raise
            all_hits = hits(best.moves, look.start, shapes(self.cfg, self.mount), look.around, self.cfg["experimental"]["margin"])
            blocking = [n for n in all_hits if n not in look.ignored]
        moves, height = best.moves, look.shapes[0][1]
        states = ["ignored" if n in look.ignored else "blocking" if n in blocking else "clear" for n in range(len(look.around))]
        path = self._trace(look.start, moves)
        x, y = look.at_xy
        t = Target(look.item, tuple(int(v) for v in look.box), x, y, look.table_z + height, moves[2][2][3], height, float(best.width), look.outline.tolist(), {"moves": moves})
        picture = cv2.imencode(".jpg", self._draw(look, path, states), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        with self._state_lock:
            if gen != self._gen:
                raise Stopped("Stopped")
            self._plan_id += 1
            data = {
                "id": self._plan_id, "item": look.item, "grip": choose(self.presets(), best.width, look.item)["name"], "palm": round(best.palm, 1), "blocked": blocked, "ignored": len(look.ignored), "path": path,
                "things": [{**{k: o[k] for k in ("label", "at", "size", "part")}, "state": s} for o, s in zip(look.around, states)],
                "moves": self._steps(look.start, best, look.item),
                "obstacles": [{"id": n, "label": o["label"], "px": o["px"], "state": s} for n, (o, s) in enumerate(zip(look.around, states))],
                "size": list(size),
            }
            self.shot = {"look": look, "at": look.at, "t": look.t, "jpg": picture, "id": self._plan_id, "data": data}
            if blocked:
                self.target = None
                self._set("blocked", f"Found {look.item}, but {blocked[0].lower() + blocked[1:]}. {look.note}It is marked red in the picture. Move it and ask again. If nothing is there, press Ignore red or say: nothing in the way")
            else:
                self.target = t
                self._set("confirm", self._question(look, best, where))

    def _question(self, look, best, where):
        heights = [h for _, h, _ in look.shapes]
        low, high = min(heights), max(heights)
        # [cheesecake] One picture tells height poorly, so say how unsure it is
        tall = f"about {heights[0]:.0f}" if high - low < 20 else f"somewhere from {low:.0f} to {high:.0f}"
        more = len(look.found["items"]) - 1 + sum(o["part"] == 0 and o["label"] == "unknown object" for o in look.around)
        extra = f", {more} other objects mapped" if more else ""
        names = ", ".join(sorted({look.around[n]["label"] for n in look.ignored}))
        clear = f"You chose to ignore: {names}. The hand can hit it if it is really there. " if names else "Path is clear on the map. "
        asked = self.cfg["experimental"]["gap"]
        palm = f"{best.palm:.0f} mm from the palm" + (", then pressed onto it" if best.moves[3][2] else "") + (f" (you set {asked}, that did not fit)" if best.palm > asked + 1.5 else "")
        if is_egg(look.item):
            clear += f"The middle of the egg is taken as {heights[0] - EGG_HALF:.0f} mm above the table, holder included. "
        return f"{look.note}Found {look.item}: {best.width:.0f} mm wide, {tall} mm tall{extra}. Grasp {best.approach}, best of {best.possible}, {best.played} played through, {best.room:.0f} mm free before gripping, {palm}, {choose(self.presets(), best.width, look.item)['name']} grip. {where}{clear}Pick it up?"

    def ignore(self, ids=None, on=True):
        """Treat marked spots as free, or no longer. Plans again from the same picture and still asks before moving."""
        with self._exclusive():
            with self._state_lock:
                shot, gen = self.shot, self._gen
                if self.state not in ("confirm", "blocked") or not shot:
                    raise SessionError("Nothing is planned")
            self._fresh(shot)
            look = shot["look"]
            if ids is None:
                ids = [o["id"] for o in shot["data"]["obstacles"] if o["state"] == "blocking"] if on else list(look.ignored)
            if any(not 0 <= n < len(look.around) for n in ids):
                raise SessionError("Unknown obstacle")
            before = set(look.ignored)
            look.ignored = before | set(ids) if on else before - set(ids)
            try:
                self._propose(gen, look)
            except BaseException:
                look.ignored = before
                raise
            self._note(f"{len(look.ignored)} marked spots ignored")

    def _fresh(self, shot):
        old = self.cfg["experimental"]["max_age_s"]
        if time.monotonic() - shot["at"] > old:
            self.cancel()
            raise SessionError(f"The picture is over {old} s old and the table may have changed. Ask for the item again")

    def _steps(self, start, best, item):
        """Every move with the poses along it, for the preview. How far the hand closes is estimated."""
        out, pose, closed = [], start, 0.0
        opened = fingers = [0] * 6
        for text, kind, to in best.moves:
            poses = [pose]
            if moving(kind, to):
                poses, pose = between(pose, to, kind), to
            if kind == "grip":
                closed = float(np.clip(1 - best.width / self.cfg["hand"]["max_width"], 0.2, 1))
                fingers = choose(self.presets(), best.width, item)["pose"]
            elif kind == "hand":
                closed, fingers = float(to), opened
            out.append({"text": text, "kind": kind, "poses": [[round(float(v), 2) for v in p] for p in poses], "closed": closed, "fingers": fingers})
        return out

    def _plan(self, look, things, marks):
        """Grasp and put-down: the bin, else a free spot, else back where it stood. No put-down on a mark."""
        size, table_z, at = look.img.shape[1::-1], look.table_z, look.at_xy
        middle, half = (np.array([f(m) for m in marks]).reshape(-1, 2) for f in (lambda m: m["at"][:2], lambda m: np.array(m["size"][:2]) / 2))

        def free(spot):
            ring = [[spot[0] + dx, spot[1] + dy, table_z] for dx in (-90, 90) for dy in (-90, 90)]
            px = look.view.to_pixel(look.view.from_robot(ring))
            return (px >= 0).all() and (px < size).all() and ((np.abs(middle - spot) - half).max(1) >= 60).all()

        base = self.cfg
        if is_egg(look.item):
            # [cheesecake] Fingertips at its middle, and it is never dropped in the bin
            base = {**base, "experimental": {**base["experimental"], "grab": 0, "hold": True, "low": False, "grip_up": 0, "grip_at": look.shapes[0][1] - EGG_HALF - TIPS}}
        first = base["setup"]["bin"]
        turn = degrees(atan2(first[1], first[0]))
        spots = [(r * frame(q)[0]).tolist() for q in sorted(range(-80, 81, 10), key=lambda q: abs(q - turn)) for r in (450, 400, 500)]
        spots = [p for p in spots if np.hypot(*np.subtract(p, at)) >= 150 and free(p)]
        # [cheesecake] A bin on a mark is tried only while that mark counts, then the plan itself refuses it
        ways = [(first, "")] if len(things) == len(marks) or free(first) else []
        ways += [(p, f"The bin is out of view or blocked, so it goes on the table at X {p[0]:.0f}, Y {p[1]:.0f}. ") for p in spots]
        back = "No other spot is free, so it goes back down where it stood. "
        ways.append((list(at), back))
        if base["experimental"]["hold"]:
            ways = [(first, "")]
        problem, memo = None, {}
        for spot, where in ways:
            cfg = base
            if where:
                # [cheesecake] Set down 5 mm above where it stood, not dropped as into the bin
                cfg = {**cfg, "setup": {**cfg["setup"], "bin": spot}, "experimental": {**cfg["experimental"], "bin_height": -20}}
            try:
                best = plan_grasp(look.shapes, table_z, things, look.start, cfg, self.mount, memo)
                self._in_picture(best.moves, look.view, table_z, size)
            except GraspError as e:
                problem = problem or e
                if not str(e).startswith(("Moving to the bin", "Lowering", "Moving up")):
                    raise problem
                continue
            if where:
                best.moves = [(t.replace("to the bin", "back to its place" if where == back else "to a free spot"), k, v) for t, k, v in best.moves]
            return best, where
        raise problem

    def _in_picture(self, moves, view, table_z, size):
        """Refuse low moves over table the picture does not show."""
        for text, kind, to in moves:
            if kind != "line" or to[2] + self.mount["up"] - HAND_BELOW > table_z + self.cfg["experimental"]["max_height"]:
                continue
            ahead, left = frame(degrees(atan2(to[1], to[0])))
            spots = [[*(np.array(to[:2]) + f * ahead + s * left), table_z] for (f0, f1), (s0, s1), _ in shapes(self.cfg, self.mount)[1:] for f in (f0, f1) for s in (s0, s1)]
            px = view.to_pixel(view.from_robot(spots))
            if (px < 0).any() or (px >= size).any():
                raise GraspError(f"{text}: that spot is not in the picture, so it may not be clear. Aim the camera to show it")

    def _trace(self, start, moves):
        # [cheesecake] Wrist positions along the path, for the 3D view
        out, pose, m = [], start, self.mount
        for _, kind, to in moves:
            if moving(kind, to):
                for p in between(pose, to, kind):
                    ahead, left = frame(degrees(atan2(p[1], p[0])))
                    out.append([*(np.array(p[:2]) + m["forward"] * ahead + m["side"] * left).tolist(), p[2] + m["up"]])
                pose = to
        return out

    def _reach(self):
        m, e = self.mount, self.cfg["experimental"]
        # [cheesecake] Asked for with every status, worked out only when something changed
        key = repr((m, e["low"], e["gap"], e["travel_z"], e["clearance"], e.get("barrier"), self.cfg["arm"]["workspace"], self.cfg["setup"]["table_z"]))
        if self._edge and self._edge[0] == key:
            return self._edge[1]
        lowest = lowest_grip(self.cfg, m)
        # [cheesecake] For an item 60 mm wide and deep
        forward, side = m["forward"] + THUMB_FRONT + 34, m["side"] + SKIN + e["gap"] + 30
        self._edge = key, reach_outline(self.cfg, forward, side, self.cfg["setup"]["table_z"] + lowest - m["up"])
        return self._edge[1]

    def _draw(self, look, path, states):
        """The map: item green, obstacles yellow, in the way red, ignored grey, path blue, arm white."""
        img, view, table_z = look.img.copy(), look.view, self.cfg["setup"]["table_z"]
        for state, colour, strength in (("clear", (0, 200, 255), 0.25), ("ignored", (150, 150, 150), 0.35), ("blocking", (40, 40, 235), 0.55)):
            on = np.zeros(img.shape[:2], np.uint8)
            for o, s in zip(look.around, states):
                if s == state:
                    cv2.rectangle(on, *(tuple(map(int, o["px"][k])) for k in (0, 2)), 1, -1)
            spot = on > 0
            img[spot] = np.uint8(img[spot] * (1 - strength) + np.array(colour) * strength)
            cv2.drawContours(img, cv2.findContours(on, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, colour, 2 if state == "blocking" else 1, cv2.LINE_AA)

        def line(points, colour, closed=False, thick=2):
            if len(points) > 1:
                px = np.clip(view.to_pixel(view.from_robot(points)), -4000, 4000)
                cv2.polylines(img, [np.int32(px)], closed, colour, thick, cv2.LINE_AA)

        def text(words, x, y, size=0.9):
            for colour, thick in (((0, 0, 0), 5), ((255, 255, 255), 2)):
                cv2.putText(img, words, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, size, colour, thick, cv2.LINE_AA)

        line([[*p, table_z] for p in self._reach()], (160, 170, 120), True, 1)
        line(arm_points(look.start), (255, 255, 255), thick=5)
        line(path, (229, 111, 31), thick=3)
        for i in look.found["items"][1:]:
            cv2.rectangle(img, i["box"][:2], i["box"][2:], (0, 200, 255), 1)
        cv2.polylines(img, [np.int32(look.outline)], True, (80, 220, 60), 3, cv2.LINE_AA)
        # [cheesecake] The picture font has no other letters than plain ones
        text(look.item.encode("ascii", "replace").decode(), look.box[0], max(look.box[1] - 8, 60), 0.7)
        text(f"Picture from {look.t}, not live", 16, 36)
        return img

    def jpeg(self):
        shot = self._shown()
        # [cheesecake] Live while it moves
        if shot and self.state != "picking":
            return shot["jpg"]
        try:
            return cv2.imencode(".jpg", self.camera.read(), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        except Exception:
            return None

    def confirm(self):
        if self.state == "blocked":
            raise SessionError("Something is in the way, marked red. Move it and ask again, or say: nothing in the way")
        if self.state == "confirm" and self.shot:
            self._fresh(self.shot)
        return super().confirm()

    def _pick(self, gen, t):
        try:
            self._pick_it(gen, t)
        finally:
            # [cheesecake] Enable sets the speed again anyway, so a dead link here only leaves it slow
            try:
                if not self.arm.stopped:
                    self._pace(False)
            except ArmError as e:
                self._note(f"Speed not set back: {e}", bad=True)

    def _pick_it(self, gen, t):
        say = lambda step: self._set("picking", f"Picking: {t.label}", step, gen)
        say("Opening hand")
        self._open_hand()
        egg = is_egg(t.label)
        if egg:
            # [cheesecake] Refuses a faulty or pressed touch sensor before the arm moves
            GentleGrip(self.hand_dev, self.cfg["hand"]["grip_n"], self.cfg["hand"]["grip_current"], dict.fromkeys((0, 2, 3), 0))
        # [cheesecake] at_xy is the item's place in the plan, now is where it was last seen
        moves, look, held, n, missed = t.poses["moves"], self.shot["look"], None, 0, False
        now, look.checked = look.at_xy, False
        while n < len(moves):
            text, kind, to = moves[n]
            say(text)
            # [cheesecake] Slow: slide, press, grip, test lift, and lowering into the bin
            if n % 2 == 0:
                self._pace(n in (2, 6) or egg and n > 2)
            if kind == "joint":
                self.arm.move_j(*to)
            elif kind == "line":
                self.arm.move_l(*to)
            elif kind == "hand":
                self._open_hand()
            else:
                if to is not None:
                    self.arm.move_l(*to)
                    self.arm._abort_if_stopped()
                held = self._grip(gen, choose(self.presets(), t.width, t.label))
                # [cheesecake] Closed is 0 if the thumb was blocked, then there is nothing to lift
                if not egg and not self.cfg["experimental"]["check_hold"] and self.hand_dev.closed:
                    held = None
                elif held and (self._wrapped or self._gentle):
                    held = self._test_lift(say)
            self.arm._abort_if_stopped()
            if n < 3:
                say(f"{text}: looking at the item again")
                try:
                    moves, now = self._aim(look, moves, now, n)
                except Lost:
                    self._back_off(moves[:n])
                    raise
                if moves[n][2] != to:
                    (self.arm.move_j if kind == "joint" else self.arm.move_l)(*moves[n][2])
                    self.arm._abort_if_stopped()
            n += 1
            if held is False:
                say("Nothing gripped, backing off")
                self._open_hand()
                if missed:
                    self._back_off(moves[:2])
                    raise SessionError(f"The hand closed but is not holding: {t.label}")
                for _, _, back in reversed(moves[:2]):
                    self.arm.move_l(*back)
                    self.arm._abort_if_stopped()
                self._note("Missed it, one more try from new pictures")
                missed, held, n, look.checked = True, None, 0, False
        note = "" if held else " (the hand cannot tell if it held the item)" if self.cfg["experimental"]["check_hold"] else " (hold check is off)"
        if egg and not self._gentle.held():
            note = " (the fingertips no longer feel it, look)"
        self.target = None
        if egg or self.cfg["experimental"]["hold"]:
            self.holding = t.label
            self._set("idle", f"Holding: {t.label}{note}. To let go, hold it yourself and say: open hand", gen=gen)
        else:
            say("Going home")
            self._go_home()
            self.hand_dev.set(0)
            self._set("idle", f"Done: {t.label}{note}", gen=gen)
        self._tell(self.message)

    def _back_off(self, way):
        """Out again the way it came, then home."""
        for _, _, back in reversed(way):
            self.arm.move_l(*back)
            self.arm._abort_if_stopped()
        self._go_home()
        self.hand_dev.set(0)

    def _egg(self, outline, view):
        """Its column down to the table. One picture cannot tell how high it stands, so that is a setting."""
        up = self.cfg["experimental"]["egg_up"]
        foot = cv2.convexHull(np.float32(view.to_table(outline, up)[:, :2])).reshape(-1, 2)
        small, large = sorted(cv2.minAreaRect(foot)[1])
        if small < EGG_SIZE[0] or large > EGG_SIZE[1]:
            raise SessionError(f"That is {small:.0f} x {large:.0f} mm if its middle is {up} mm above the table, not the size of an egg. Check Egg height in Debug")
        return Shape("cylinder", foot.astype(float), float(up + EGG_HALF), 1.0)

    def _aim(self, look, moves, was, n):
        """Look at the item from beside it and shift the moves to where it really is."""
        try:
            now = self._see_again(look, was)
        except Lost:
            # [cheesecake] Already seen from above: go on, the fingers tell if it is there
            if n < 2 and not look.checked:
                raise
            now = None
        if now is None:
            self._note("The item is not clear to see here, so the last known place counts")
            return moves, was
        off, most = float(np.hypot(*np.subtract(now, was))), MOST_OFF[look.checked]
        look.checked = True
        self._note(f"Looked again: the item is {off:.1f} mm from where it was")
        if off < NOISE:
            return moves, was
        if n == 2 and off > most:
            return moves, was
        if n and off > most:
            raise Lost(f"{look.item} moved {off:.0f} mm while the hand was beside it, so it stopped. Ask again")
        new = follow(moves, was, now)
        left = [o for i, o in enumerate(look.around) if i not in look.ignored]
        rest = [new[n], *new[n + 1 :]]
        problem = check(rest, self.arm.state().pose, shapes(self.cfg, self.mount), left, self.cfg)
        if problem:
            raise Lost(f"{look.item} is {off:.0f} mm from where it was, and there {problem[0].lower() + problem[1:]}. Ask again")
        return new, now

    def _see_again(self, look, was):
        """Where the item is now, robot X and Y, from several pictures. None = the arm hides it."""
        view, size = look.view, look.img.shape[1::-1]
        arm = arm_mask(self.arm.state().pose, self.calib["learned"], self.cfg, self.set_mount, size, 1, whole=True)
        arm = cv2.dilate(arm, np.ones((21, 21), np.uint8))
        flat = lambda p: view.to_robot(np.array([[*p[:2], 0.0]]))[0, :2]
        table = lambda p: view.from_robot(np.array([[*p, look.table_z]]))[0, :2]
        if look.can:
            near = replace(look.can, **dict(zip("xy", map(float, table(was)))))
            rings = view.to_pixel(np.c_[np.r_[RIM, RIM] * near.r + (near.x, near.y), np.repeat([near.h, 0.0], len(RIM))])
            spot = cv2.fillConvexPoly(np.zeros_like(arm), cv2.convexHull(np.int32(rings)), 1)
        else:
            spot = look.mask
        rim = cv2.morphologyEx(spot, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        if max(arm[p > 0].mean() for p in (spot, rim)) > MOST_HIDDEN:
            return None
        time.sleep(self.cfg["experimental"]["aim_s"])
        seen = []
        for _ in range(self.cfg["experimental"]["scans"]):
            img = self.camera.read()
            if look.can:
                # [cheesecake] The first picture searches wide, the next ones only near that place
                got = find_again(img, near, view, arm, 8 if seen else 45)
                if got:
                    seen.append(flat((got.x, got.y)))
                    near = replace(near, x=got.x, y=got.y)
            else:
                shift, alike = find_shift(look.img, img, look.mask, arm)
                if alike >= ALIKE:
                    px, high = np.mean(look.outline, 0), look.shapes[0][1]
                    half = high - EGG_HALF if is_egg(look.item) else high / 2
                    seen.append(look.at_xy + flat(view.to_table(px + shift, half)) - flat(view.to_table(px, half)))
        if len(seen) * 2 <= self.cfg["experimental"]["scans"]:
            raise Lost(f"{look.item} is no longer where it was. Ask again")
        return tuple(np.median(seen, axis=0).tolist())

    def _open_hand(self):
        # [cheesecake] Thumb folded up beside the palm, so it slides past the item
        was_open = max(self.hand_dev.positions()) <= 15
        self.hand_dev._go([0] * 6)
        if not was_open:
            self.hand_dev._wait_still()
        self.hand_dev.closed = 0.0

    def _pace(self, near):
        """Slow while the hand is next to the item, the chosen speed on free ways."""
        arm = self.arm
        arm._set_speed(min(arm._speed, self.cfg["arm"]["touch_speed"]) if near else arm._speed)

    def _test_lift(self, say):
        """Lift a little and see if the fingers are still kept open. If not, back down before the hand opens."""
        say("Lifting a little to test the grip")
        x, y, z, r = self.arm.state().pose
        self.arm.move_l(x, y, z + TEST_LIFT, r)
        self.arm._abort_if_stopped()
        time.sleep(self.cfg["hand"]["settle_s"])
        if (self._wrapped or self._gentle).held():
            # [cheesecake] The item has settled into the hand by now, so tighten once more. Never an egg
            if self._wrapped:
                self._wrapped.squeeze()
            return True
        self._note("The item slipped out of the hand", bad=True)
        self.arm.move_l(x, y, z, r)
        return False

    def _grip(self, gen, preset, limit=None):
        """Close thumb, index and middle. True = holding, False = empty, None = unknown."""
        hand, h, self._wrapped, self._gentle = self.hand_dev, self.cfg["hand"], None, None
        self._note(f"Grip preset: {preset['name']}")
        try:
            wrap, most = bool(preset.get("wrap")), preset.get("n")
            limit = min(limit or most, most) if most else limit or h["grip_n"]
            grip = preset_grip(hand, preset["pose"], limit, h["grip_current"], wrap, bool(most))
            self._soft = grip
            while not grip.step():
                if gen != self._gen or self.arm.stopped and self.state == "picking":
                    hand.stop()
                    raise Stopped("Stopped")
        except Stopped:
            raise
        except ThumbBlocked as e:
            self._note(str(e), bad=True)
            return False
        except Exception:
            hand.stop()
            raise
        finally:
            self._soft = None
        hand.closed = sum(grip.targets[2:4]) / 2000
        self._last_grip = grip.done
        self._note("Grip: " + grip.result())
        if wrap:
            self._wrapped = grip
            return grip.held()
        if most:
            self._gentle = grip
            return grip.held()
        # [cheesecake] Held only between fingers and thumb, a finger alone just pushes it
        met = lambda *joints: any(grip.done[j] in ("touching", "blocked") for j in joints)
        held = met(2, 3) and met(0)
        return True if held else None if hand.holding() is None else False

    # [cheesecake] Direct finger control and presets

    def presets(self):
        built = {n: {**p, "own": False} for n, p in self.cfg["hand"]["grips"].items()}
        grab = bool(self.cfg["experimental"]["grab"])
        # [cheesecake] Wide items: only grips of the method in use
        built = {n: p if grab or not p.get("wrap") else {**p, "pose": p["pinch"], "wrap": False} for n, p in built.items()}
        built.update({n: {**p, "own": True} for n, p in self._own_grips().items() if not built.get(n, {}).get("only") and (p["from"] < WRAP or bool(p.get("wrap")) == grab)})
        return [{"name": n, **p} for n, p in built.items()]

    def _grips_file(self):
        return Path(self.cfg["data_dir"]) / "grips.json"

    def _own_grips(self):
        try:
            saved = json.loads(self._grips_file().read_text())
            return {n: p for n, p in saved.items() if len(p["pose"]) == 6 and p["from"] < p["to"]}
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            self._note("data/grips.json is damaged, only the built-in presets are used", bad=True)
            return {}

    def record_preset(self, name, low, high):
        """Keep where the fingers are now as the grip for items this wide."""
        name = name.strip()
        if not name:
            raise SessionError("Give the preset a name")
        if self.cfg["hand"]["grips"].get(name, {}).get("only"):
            raise SessionError(f"The {name} grip is built in. Choose another name")
        if not 0 <= low < high <= self.cfg["hand"]["max_width"]:
            raise SessionError(f"The size must run from small to large, up to {self.cfg['hand']['max_width']} mm")
        with self._manual():
            pose = self.hand_dev.positions()
            if max(pose[2:4]) < 100:
                raise SessionError("The index and middle finger are still open. Close them around the item first")
            wrap = low >= WRAP and bool(self.cfg["experimental"]["grab"])
            # [cheesecake] Ring and little stay out of the way in every grip
            pose = [int(v) for v in pose[:4]] + [0, 0]
            save_json(self._grips_file(), {**self._own_grips(), name: {"from": low, "to": high, "pose": pose, "wrap": wrap}})
            self._say(f"Grip preset {name} saved for {low:g} to {high:g} mm")

    def delete_preset(self, name):
        own = self._own_grips()
        if name not in own:
            raise SessionError("Only your own presets can be deleted")
        del own[name]
        save_json(self._grips_file(), own)
        self._say(f"Grip preset {name} deleted")

    def fingers(self):
        """Live fingers for the page. Moves nothing."""
        hand, soft, e = self.hand_dev, self._soft, self.cfg["experimental"]
        out = {"joints": JOINTS, "positions": None, "touch": None, "error": "", "touch_error": ""}
        try:
            # [cheesecake] A running grip shares its own readings, so the page does not slow it down
            out["positions"] = (soft.motors if soft else hand.motors())["positions"]
            try:
                out["touch"] = [{k: t[k] for k in ("force", "ok", "status")} for t in (soft.touch if soft else hand.touch())]
            except HandError as err:
                out["touch_error"] = str(err)
        except HandError as err:
            out["error"] = str(err)
        done = soft.done if soft else self._last_grip
        return {
            **out, "holding": self.holding, "tighten": bool(self.holding and self._wrapped), "gripping": bool(soft), "zeroing": time.monotonic() < self._zero_end, "grip": {str(j): why for j, why in list(done.items())},
            "grip_n": self.cfg["hand"]["grip_n"], "max_width": self.cfg["hand"]["max_width"], "presets": self.presets(),
            "barrier": {"z": round(self._floor(), 1), "capped": self._floor() > self.cfg["arm"]["barrier"] + 0.5, "set": e["barrier"] is not None, "gap": e["clearance"], "finding": self.lowering, "step": LOWER_STEP},
        }

    def finger(self, joint, percent, speed):
        with self._manual():
            hand = self.hand_dev
            # [cheesecake] From the last targets, or fingers that hold something would let go a little
            targets = list(hand.targets or hand.positions())
            targets[joint] = round(percent * 10)
            hand._go(targets, round(speed * 10))
            hand.closed, self._last_grip = sum(targets[2:4]) / 2000, {}
            if max(targets[0], *targets[2:4]) < 50:
                self.holding = None

    def hand(self, closed):
        if closed > 0.95:
            return self.close_hand("grab")
        super().hand(closed)
        if closed < 0.05:
            self.holding = None

    def close_hand(self, how):
        """The grips of a pick by hand: grab against the palm, pinch, or egg. Grab again while it holds = tighter."""
        if self.holding and how == "grab" and self._wrapped:
            with self._manual():
                self._wrapped.squeeze()
                self._say(f"Tightened. Holding: {self.holding}")
            return
        if how == "egg":
            return self.try_grip("egg", None)
        wide = next(p for p in self.cfg["hand"]["grips"].values() if p.get("wrap"))
        self._close_on({"name": how, **wide} if how == "grab" else {"name": how, "pose": wide["pinch"]})

    def try_grip(self, name, limit):
        preset = next((p for p in self.presets() if p["name"] == name), None)
        if preset is None:
            raise SessionError(f"No grip preset called {name}")
        self._close_on(preset, limit)

    def _close_on(self, preset, limit=None):
        if time.monotonic() < self._zero_end:
            raise SessionError("The touch sensors are still zeroing")
        self._empty_hand()
        gen = self._gen
        with self._manual():
            held = self._grip(gen, preset, limit)
            if held:
                self.holding = "item"
            self._say(f"Grip {preset['name']}: " + ("holding" if held else "nothing held" if held is False else "done, the hand cannot tell if it holds something"))

    def zero_touch(self):
        with self._manual():
            # [cheesecake] Zeroing while something presses would hide that force later
            if any(p > 50 for i, p in enumerate(self.hand_dev.positions()) if i != 1):
                raise SessionError("Open the hand first, nothing may touch the fingers")
            self._zero_end = time.monotonic() + ZERO_S
            try:
                self.hand_dev.zero_touch()
            except Exception:
                self._zero_end = 0
                raise
            self._zero_end = time.monotonic() + ZERO_S
            self._say("Zeroing touch sensors, 10 seconds")
