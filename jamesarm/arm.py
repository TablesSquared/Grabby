import threading
import time
from dataclasses import asdict, dataclass

from .kinematics import reachable


class ArmError(Exception):
    pass


class Stopped(ArmError):
    pass


@dataclass
class ArmState:
    connected: bool = False
    enabled: bool = False
    moving: bool = False
    stopped: bool = False
    error: str = ""
    pose: tuple = (0.0, 0.0, 0.0, 0.0)  # x, y, z mm, r deg (flange)

    def dict(self):
        return asdict(self)


class Arm:
    """Safety checks live here, so every backend gets them.

    Backends implement _connect, _enable, _disable, _clear, _halt, _set_speed,
    _move(kind, pose) and _read() -> ArmState. _move blocks until the arm arrives
    and calls self._abort_if_stopped() while waiting.
    """

    def __init__(self, cfg):
        self.cfg = cfg["arm"]
        self._stop = threading.Event()
        self._stops = 0
        self._stop_lock = threading.Lock()
        self._busy = threading.Lock()
        self._speed = self.cfg["speed"]

    def connect(self):
        self._connect()

    def enable(self):
        # [cheesecake] The only way to clear a stop: a person presses Enable
        n = self._stops
        self._clear()
        self._enable()
        self._set_speed(self._speed)
        with self._stop_lock:
            if n != self._stops:
                raise Stopped("Stop was pressed while enabling")
            self._stop.clear()

    def disable(self):
        self._mark_stop()
        self._disable()

    def stop(self):
        # [cheesecake] Never waits for a running move
        self._mark_stop()
        self._halt()

    def _mark_stop(self):
        with self._stop_lock:
            self._stops += 1
            self._stop.set()

    def set_speed(self, percent):
        self._speed = max(1, min(100, int(percent)))
        self._set_speed(self._speed)

    def check(self, pose):
        for name, v in zip("xyz", pose):
            lo, hi = self.cfg["workspace"][name]
            if not lo <= v <= hi:
                raise ArmError(f"{name.upper()}={v:.0f} mm is outside the workspace {lo} to {hi}")
        if not reachable(*pose):
            raise ArmError("The MG400 cannot reach X=%.0f Y=%.0f Z=%.0f R=%.0f" % tuple(pose))

    def move_j(self, x, y, z, r):
        self._guarded("MovJ", (x, y, z, r))

    def move_l(self, x, y, z, r):
        self._guarded("MovL", (x, y, z, r))

    def step(self, dx=0, dy=0, dz=0, dr=0):
        p = self.state().pose
        self.move_l(p[0] + dx, p[1] + dy, p[2] + dz, p[3] + dr)

    def state(self):
        s = self._read()
        s.stopped = self._stop.is_set()
        return s

    def close(self):
        pass

    def _guarded(self, kind, pose):
        pose = tuple(float(v) for v in pose)
        self.check(pose)
        if not self._busy.acquire(blocking=False):
            raise ArmError("The arm is already moving")
        try:
            self._abort_if_stopped()
            s = self.state()
            if not s.enabled:
                raise ArmError("The arm is not enabled" if s.connected else f"The arm is not connected. {s.error}")
            self._move(kind, pose)
            self._abort_if_stopped()
        finally:
            self._busy.release()

    def _abort_if_stopped(self):
        if self._stop.is_set():
            raise Stopped("Stopped")


class SimArm(Arm):
    def __init__(self, cfg, world=None):
        super().__init__(cfg)
        self._s = ArmState(pose=tuple(map(float, self.cfg["home"])))
        self.world = world
        self.time_scale = 1.0
        self.log = []

    def _connect(self):
        self._s.connected = True

    def _enable(self):
        self._s.enabled = True

    def _disable(self):
        self._s.enabled = False

    def _clear(self):
        self._s.error = ""

    def _halt(self):
        self._s.enabled = False

    def _set_speed(self, percent):
        pass

    def _read(self):
        return ArmState(**asdict(self._s))

    def _move(self, kind, pose):
        self.log.append((kind, pose))
        a = self._s.pose
        dist = max(abs(p - q) for p, q in zip(a, pose))
        steps = max(1, int(dist / 5))
        self._s.moving = True
        try:
            for i in range(1, steps + 1):
                self._abort_if_stopped()
                self._s.pose = tuple(p + (q - p) * i / steps for p, q in zip(a, pose))
                if self.world:
                    self.world.arm_moved(self._s.pose)
                time.sleep(0.02 * self.time_scale)
        finally:
            self._s.moving = False


def make_arm(cfg, world=None):
    kind = cfg["arm"]["backend"]
    if kind == "sim":
        return SimArm(cfg, world)
    if kind == "tcp":
        from .arm_tcp import TcpArm

        return TcpArm(cfg)
    if kind == "ros":
        from .arm_ros import RosArm

        return RosArm(cfg)
    raise ValueError(f"Unknown arm backend: {kind}")
