import copy
import threading
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, FiniteFloat

from . import config
from .arm import ArmState
from .grip import SoftGrip
from .hand import JOINTS, ZERO_S
from .kinematics import ik
from .server import base_app


class BenchError(Exception):
    pass


class Bench:
    """Direct test control of the real hand and arm. No camera, voice or picking."""

    def __init__(self, cfg, make_arm=None, make_hand=None):
        cfg = copy.deepcopy(cfg)
        # [cheesecake] Slow by default, whatever config.yaml says
        cfg["arm"]["speed"] = min(10, cfg["arm"]["speed"])
        if make_arm is None:
            from .arm_tcp import TcpArm as make_arm
        if make_hand is None:
            from .hand import BrainCoHand as make_hand
        self.cfg = cfg
        self.mount = {**cfg["hand"]["mount"], **config.load_calib(cfg).get("mount", {})}
        self._make_hand = lambda: make_hand(cfg)
        self.arm, self.arm_seen, self.arm_error = make_arm(cfg), False, ""
        self.hand, self.hand_error = None, ""
        self.hand_on, self.targets = False, None
        self.grip, self.grip_result = None, {}
        self.zero_end = 0
        self._hand_lock = threading.Lock()
        self.log = []
        for connect in (self.connect_hand, self.connect_arm):
            try:
                connect()
            except Exception:
                pass

    def say(self, text):
        self.log = (self.log + [{"t": time.strftime("%H:%M:%S"), "text": text}])[-50:]

    # [cheesecake] Hand

    def connect_hand(self):
        self.hand_on = False
        with self._hand_lock:
            self.grip = None
            old, self.hand = self.hand, None
            if old:
                try:
                    old.close()
                except Exception:
                    pass
            try:
                self.hand = self._make_hand()
                self.hand_error = ""
            except Exception as e:
                self.hand_error = str(e)
                self.say(f"Hand not connected: {e}")
                raise
        self.say("Hand connected")

    def hand_enable(self):
        with self._hand_lock:
            self._need_hand()
            self.targets = self.hand.positions()
            self.hand_on = True
        self.say("Hand enabled")

    def hand_disable(self):
        self.hand_on = False
        with self._hand_lock:
            self._need_hand()
            self.hand.stop()
        self.say("Hand holding position")

    def _need_hand(self):
        if not self.hand:
            raise BenchError("The hand is not connected")

    def joints(self, moves, speed):
        with self._hand_lock:
            self._need_hand()
            # [cheesecake] Checked inside the lock, so a late click cannot undo Stop
            if not self.hand_on:
                raise BenchError("Enable the hand first")
            # [cheesecake] Moving the hand yourself ends a running grip
            self.grip, self.grip_result = None, {}
            targets = list(self.targets)
            for joint, value in moves.items():
                targets[joint] = value
            self.hand._go(targets, speed)
            self.targets = targets
        self.say("Hand to " + ", ".join(f"{JOINTS[j]} {v / 10:.0f}%" for j, v in moves.items()))

    def zero_touch(self):
        with self._hand_lock:
            self._need_hand()
            if self.grip:
                raise BenchError("Stop the grip first")
            # [cheesecake] Zeroing while something presses would hide that force later
            if any(p > 50 for i, p in enumerate(self.hand.positions()) if i != 1):
                raise BenchError("Open the hand first, nothing may touch the fingers")
            self.zero_end = time.monotonic() + ZERO_S
            self.hand.zero_touch()
            self.zero_end = time.monotonic() + ZERO_S
        self.say("Zeroing touch sensors, 10 seconds")

    def soft_grip(self, limit_n):
        with self._hand_lock:
            self._need_hand()
            if not self.hand_on:
                raise BenchError("Enable the hand first")
            if self.grip:
                raise BenchError("Already gripping")
            if time.monotonic() < self.zero_end:
                raise BenchError("The sensors are still zeroing")
            self.grip_result = {}
            grip = self.grip = SoftGrip(self.hand, limit_n, self.cfg["hand"]["grip_current"])
        self.say(f"Soft grip, limit {limit_n:g} N per finger")
        threading.Thread(target=self._grip_loop, args=(grip,), daemon=True).start()

    def _grip_loop(self, grip):
        while True:
            with self._hand_lock:
                if self.grip is not grip:
                    return
                if not self.hand_on:
                    self.grip = None
                    text = "Grip stopped"
                    break
                try:
                    finished = grip.step()
                    self.targets = list(grip.targets)
                    self.grip_result = {str(j): why for j, why in grip.done.items()}
                    if finished:
                        self.grip = None
                        text = "Grip done: " + grip.result()
                        break
                except Exception as e:
                    self.grip, self.hand_on = None, False
                    text = f"Grip stopped: {e}"
                    try:
                        self.hand.stop()
                    except Exception:
                        text += ". The hand did not confirm the stop"
                    break
            # [cheesecake] Lets Stop and the page take the lock
            time.sleep(0.01)
        self.say(text)

    # [cheesecake] Arm

    def connect_arm(self):
        try:
            self.arm.connect()
            self.arm_seen, self.arm_error = True, ""
        except Exception as e:
            self.arm_error = str(e)
            self.say(f"Arm not connected: {e}")
            raise
        self.say("Arm connected")

    def arm_enable(self):
        self.arm.enable()
        self.say("Arm enabled")

    def arm_disable(self):
        self.arm.disable()
        self.say("Arm disabled")

    def step(self, axis, amount):
        self.arm.step(**{"d" + axis: amount})
        self.say(f"Arm moved {axis.upper()} {amount:+g}")

    # [cheesecake] Both

    def set_mount(self, mount):
        config.save_calib(self.cfg, mount=mount)
        self.mount = mount
        self.say("Hand mount saved")

    def stop(self):
        self.hand_on = False
        failed = []

        def hold():
            with self._hand_lock:
                if self.hand:
                    try:
                        self.hand.stop()
                    except Exception as e:
                        failed.append(f"Hand: {e}")

        t = threading.Thread(target=hold, daemon=True)
        t.start()
        if self.arm_seen:
            try:
                self.arm.stop()
            except Exception as e:
                failed.append(f"Arm: {e}")
        t.join(7)
        if t.is_alive():
            failed.append("Hand: no answer")
        if failed:
            self.say("STOP FAILED. " + ". ".join(failed))
            raise BenchError("STOP FAILED, use the emergency stop. " + ". ".join(failed))
        self.say("Stopped")

    def status(self):
        hand = {"connected": False, "error": self.hand_error, "joints": JOINTS, "touch": None, "touch_error": ""}
        with self._hand_lock:
            if self.hand:
                try:
                    # [cheesecake] The grip loop's own readings, so the page does not slow it down
                    hand.update(self.grip.motors if self.grip else self.hand.motors(), connected=True, error="")
                    try:
                        hand["touch"] = self.grip.touch if self.grip else self.hand.touch()
                    except Exception as e:
                        hand["touch_error"] = f"No touch data: {e}"
                except Exception as e:
                    self.hand_on = False
                    hand.update(error=str(e))
            hand.update(enabled=self.hand_on, zeroing=time.monotonic() < self.zero_end, gripping=bool(self.grip), grip=self.grip_result, grip_n=self.cfg["hand"]["grip_n"])
        arm = self.arm.state() if self.arm_seen else ArmState(error=self.arm_error)
        box = self.cfg["arm"]["workspace"]
        out = [f"{a.upper()} {v:.0f} is outside {box[a][0]} to {box[a][1]} mm" for a, v in zip("xyz", arm.pose) if not box[a][0] <= v <= box[a][1]]
        return {
            "hand": hand,
            "arm": {**arm.dict(), "pose": list(arm.pose), "joints": ik(*arm.pose) if arm.connected else None, "outside": out if arm.connected else [], "speed": self.arm._speed},
            "mount": self.mount,
            "log": self.log,
        }


class Joint(BaseModel):
    joint: int = Field(ge=0, le=5)
    percent: FiniteFloat = Field(ge=0, le=100)
    speed: int = Field(ge=1, le=100)


class Preset(BaseModel):
    name: Literal["open", "close"]
    speed: int = Field(ge=1, le=100)


class Grip(BaseModel):
    limit: FiniteFloat = Field(ge=0.1, le=5)


class Step(BaseModel):
    axis: Literal["x", "y", "z", "r"]
    amount: FiniteFloat = Field(ge=-10, le=10)


class Mount(BaseModel):
    forward: FiniteFloat = Field(ge=20, le=120)
    side: FiniteFloat = Field(ge=-50, le=50)
    up: FiniteFloat = Field(ge=-20, le=120)
    tilt: FiniteFloat = Field(ge=-45, le=45)
    turn: FiniteFloat = Field(ge=-45, le=45)
    roll: FiniteFloat = Field(ge=-180, le=180)


class Speed(BaseModel):
    percent: int = Field(ge=1, le=20)


def create_bench(bench):
    static = Path(__file__).with_name("static")
    app = base_app(static / "bench.html", bench.stop)

    @app.get("/api/status")
    def status():
        return bench.status()

    def simple(call):
        def endpoint():
            call()
            return {"ok": True}

        return endpoint

    for name in ("connect_hand", "hand_enable", "hand_disable", "zero_touch", "connect_arm", "arm_enable", "arm_disable"):
        app.post(f"/api/{name}")(simple(getattr(bench, name)))

    @app.post("/api/joint")
    def joint(body: Joint):
        bench.joints({body.joint: round(body.percent * 10)}, body.speed * 10)
        return {"ok": True}

    @app.post("/api/preset")
    def preset(body: Preset):
        # [cheesecake] Close leaves the thumb alone, so it cannot get trapped by the fingers
        moves = dict.fromkeys((0, 2, 3, 4, 5), 0) if body.name == "open" else dict.fromkeys((2, 3, 4, 5), 1000)
        bench.joints(moves, body.speed * 10)
        return {"ok": True}

    @app.post("/api/grip")
    def grip(body: Grip):
        bench.soft_grip(body.limit)
        return {"ok": True}

    @app.post("/api/step")
    def step(body: Step):
        bench.step(body.axis, body.amount)
        return {"ok": True}

    @app.post("/api/mount")
    def mount(body: Mount):
        bench.set_mount(body.model_dump())
        return {"ok": True}

    @app.post("/api/set_speed")
    def set_speed(body: Speed):
        bench.arm.set_speed(body.percent)
        return {"ok": True}

    return app
