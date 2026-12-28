# [cheesecake] Dobot MG400 over its TCP dashboard and motion ports
import re
import socket
import threading
import time

from .arm import Arm, ArmError, ArmState, Stopped

DASHBOARD_PORT, MOTION_PORT = 29999, 30003
TIMEOUT = 2.0
ENABLE_TIMEOUT = 10.0
MODES = {
    1: "init",
    2: "brake open",
    3: "power off",
    4: "disabled",
    5: "enabled",
    6: "backdrive",
    7: "running",
    8: "recording",
    9: "error",
    10: "pause",
    11: "jog",
}


class LinkError(ArmError):
    pass


class _Link:
    def __init__(self, ip, port, timeout=TIMEOUT):
        self.addr = (ip, port)
        self.timeout = timeout
        self.lock = threading.Lock()
        self.sock = None
        self.buf = b""

    def open(self):
        with self.lock:
            try:
                self._open()
            except OSError as e:
                raise LinkError(f"Cannot connect to {self.addr[0]}:{self.addr[1]}: {e}") from e

    def close(self):
        with self.lock:
            self._drop()

    def request(self, cmd, guard=None):
        # [cheesecake] One deadline covers connect + reply, so the lock is never held longer
        with self.lock:
            if guard:
                guard()
            deadline = time.monotonic() + self.timeout
            try:
                self._open()
                self.sock.settimeout(self.timeout)
                self.sock.sendall(cmd.encode())
                while True:
                    while b";" in self.buf:
                        raw, self.buf = self.buf.split(b";", 1)
                        reply = raw.decode(errors="replace").strip()
                        if reply.endswith(cmd):
                            return self._parse(cmd, reply)
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise socket.timeout("no reply")
                    self.sock.settimeout(left)
                    data = self.sock.recv(4096)
                    if not data:
                        raise OSError("connection closed")
                    self.buf += data
            except OSError as e:
                self._drop()
                raise LinkError(f"{cmd}: {e}") from e

    def _open(self):
        if self.sock is None:
            self.sock = socket.create_connection(self.addr, self.timeout)

    def _drop(self):
        if self.sock:
            self.sock.close()
        self.sock, self.buf = None, b""

    def _parse(self, cmd, reply):
        try:
            code = int(reply.split(",", 1)[0])
        except ValueError:
            raise ArmError(f"{cmd}: bad reply {reply!r}") from None
        if code != 0:
            raise ArmError(f"{cmd} failed with code {code}")
        return reply[reply.find("{") + 1 : reply.rfind("}")]


def _numbers(link, cmd, count):
    text = link.request(cmd)
    try:
        values = [float(v) for v in text.split(",")]
    except ValueError:
        values = []
    if len(values) < count:
        raise ArmError(f"{cmd}: bad values {text!r}")
    return tuple(values[:count])


def _mode(link):
    return int(_numbers(link, "RobotMode()", 1)[0])


def _error_ids(link):
    return [int(v) for v in re.findall(r"-?\d+", link.request("GetErrorID()"))]


def probe(ip, timeout=2, port=DASHBOARD_PORT):
    link = _Link(ip, port, timeout)
    try:
        mode = _mode(link)
        return dict(
            mode=mode,
            mode_name=MODES.get(mode, "unknown"),
            pose=_numbers(link, "GetPose()", 4),
            angles=_numbers(link, "GetAngle()", 4),
            errors=_error_ids(link),
        )
    finally:
        link.close()


class TcpArm(Arm):
    move_timeout = 30.0

    def __init__(self, cfg):
        super().__init__(cfg)
        ip = self.cfg["ip"]
        self._dash = _Link(ip, self.cfg.get("dashboard_port", DASHBOARD_PORT))
        self._motion = _Link(ip, self.cfg.get("motion_port", MOTION_PORT))
        self._halts = 0
        self._enable_mark = 0
        self._estopped = False

    def close(self):
        self._dash.close()
        self._motion.close()

    def _connect(self):
        self._dash.open()
        self._motion.open()
        _mode(self._dash)

    def _clear(self):
        self._enable_mark = self._halts
        self._dash.request("ClearError()")
        if self._estopped:
            self._dash.request("ResetRobot()")
            self._estopped = False

    def _enable(self):
        self._check_not_halted()
        self._dash.request(f"EnableRobot({float(self.cfg['load_kg']):.3f})")
        deadline = time.monotonic() + ENABLE_TIMEOUT
        while True:
            mode = _mode(self._dash)
            self._check_not_halted()
            if mode == 5:
                return
            if mode == 9:
                raise ArmError(f"Enable failed: {self._error_text()}")
            if time.monotonic() > deadline:
                raise ArmError(f"Enable timed out in mode {mode}")
            time.sleep(0.1)

    def _check_not_halted(self):
        # [cheesecake] A stop pressed during Enable must win
        if self._halts != self._enable_mark:
            raise Stopped("Stopped while enabling")

    def _disable(self):
        self._dash.request("DisableRobot()")

    def _set_speed(self, percent):
        self._dash.request(f"SpeedFactor({int(percent)})")

    def _halt(self):
        self._halts += 1
        self._estopped = True
        try:
            self._halt_command("EmergencyStop()")
            return
        except ArmError as e:
            failures = [str(e)]
        worked = False
        for cmd in ("ResetRobot()", "DisableRobot()"):
            try:
                self._halt_command(cmd)
                worked = True
            except LinkError as e:
                failures.append(str(e))
                break
            except ArmError as e:
                failures.append(str(e))
        if not worked:
            raise ArmError("STOP FAILED, use the hardware stop: " + "; ".join(failures))

    def _halt_command(self, cmd):
        try:
            self._dash.request(cmd)
        except LinkError:
            # [cheesecake] The broken socket was dropped, so this opens a new one
            self._dash.request(cmd)

    def _read(self):
        try:
            mode = _mode(self._dash)
            pose = _numbers(self._dash, "GetPose()", 4)
            error = self._error_text() if mode == 9 else ""
        except ArmError as e:
            return ArmState(connected=False, error=str(e))
        return ArmState(
            connected=True,
            enabled=mode in (5, 7, 11),
            moving=mode in (7, 11),
            error=error,
            pose=pose,
        )

    def _error_text(self):
        try:
            return f"robot error ids {_error_ids(self._dash)}"
        except ArmError as e:
            return f"robot error, ids unreadable ({e})"

    def _move(self, kind, pose):
        cmd = f"{kind}({','.join(f'{v:.3f}' for v in pose)})"
        try:
            self._motion.request(cmd, guard=self._abort_if_stopped)
            arrived = self._wait_arrival(pose)
        except Stopped:
            raise
        except LinkError:
            self._abort_if_stopped()
            # [cheesecake] Blind to the arm, so stop it
            self.stop()
            raise
        except ArmError:
            self._abort_if_stopped()
            raise
        if not arrived:
            self.stop()
            raise ArmError(f"Move timed out after {self.move_timeout:.0f} s")

    def _wait_arrival(self, target):
        deadline = time.monotonic() + self.move_timeout
        while True:
            self._abort_if_stopped()
            # [cheesecake] Mode is read first: mode 5 with an old pose just means not started
            mode = _mode(self._dash)
            pose = _numbers(self._dash, "GetPose()", 4)
            self._abort_if_stopped()
            if mode == 9:
                raise ArmError(f"Move failed: {self._error_text()}")
            if mode == 4:
                raise ArmError("The arm was disabled during the move")
            turn = (pose[3] - target[3] + 180) % 360 - 180
            near = all(abs(p - t) <= 0.5 for p, t in zip(pose[:3], target[:3]))
            if mode == 5 and near and abs(turn) <= 0.5:
                return True
            if time.monotonic() > deadline:
                return False
            time.sleep(0.1)
