# [cheesecake] Dobot MG400 over its TCP dashboard and motion ports
import json
import re
import socket
import threading
import time
import urllib.request

from .arm import Arm, ArmError, ArmState, Stopped

DASHBOARD_PORT, MOTION_PORT, SETTINGS_PORT = 29999, 30003, 22000
# [cheesecake] The arm says yes but ignores it while it starts, so ask for about a minute
MODE_TRIES, MODE_WAIT = 12, 5.0
TIMEOUT = 2.0
ENABLE_TIMEOUT = 20.0
RESET_TRIES, RESET_WAIT = 3, 2.0
# [cheesecake] The arm's own id for "felt a hit"
COLLISION = -2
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


class Refused(ArmError):
    """Code -1: the arm is not in TCP/IP mode."""


class _Link:
    def __init__(self, ip, port, timeout=TIMEOUT):
        self.addr = (ip, port)
        self.timeout = self.wait = timeout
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

    def request(self, cmd, guard=None, wait=None):
        # [cheesecake] One deadline covers connect + reply, so the lock is never held longer.
        # [cheesecake] With wait, guard can end it early and the line stays open for the next command
        with self.lock:
            if guard:
                guard()
            self.wait = wait or self.wait
            deadline = time.monotonic() + self.wait
            try:
                self._open()
                self.sock.settimeout(self.timeout)
                self.sock.sendall(cmd.encode())
                while True:
                    while b";" in self.buf:
                        raw, self.buf = self.buf.split(b";", 1)
                        reply = raw.decode(errors="replace").strip()
                        if reply.endswith(cmd):
                            self.wait = self.timeout
                            return self._parse(cmd, reply)
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise socket.timeout("no reply")
                    self.sock.settimeout(min(left, 0.1) if wait else left)
                    try:
                        data = self.sock.recv(4096)
                    except socket.timeout:
                        if guard:
                            guard()
                        continue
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
        self.sock, self.buf, self.wait = None, b"", self.timeout

    def _parse(self, cmd, reply):
        try:
            code = int(reply.split(",", 1)[0])
        except ValueError:
            raise ArmError(f"{cmd}: bad reply {reply!r}") from None
        if code == -1:
            raise Refused(f"{cmd} failed with code -1")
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
        self._mode_tries, self._mode_next = 0, 0.0
        self._mode_lock = threading.Lock()
        self._misses, self._gone, self._probe = 0, "", None
        self._enabling, self._last = False, ArmState()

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
        self._enabling = True
        load = float(self.cfg["load_kg"])
        try:
            # [cheesecake] The arm answers only when the motors are on. Hanging up early blocks its only line
            self._dash.request(f"EnableRobot({load:.3f})" if load else "EnableRobot()", guard=self._check_not_halted, wait=ENABLE_TIMEOUT)
            self._wait_enabled()
            self._soften()
        except Stopped:
            raise
        except ArmError as e:
            # [cheesecake] The motors can be on although the arm says no, so switch them off
            try:
                self._disable()
            except ArmError:
                raise ArmError(f"{e}. The motors may be ON, use the hardware stop") from e
            raise ArmError(f"{e}. Motors switched off again") from e
        finally:
            self._enabling = False

    def _soften(self):
        # [cheesecake] The arm forgets these, so after every Enable
        for name in ("AccJ", "AccL"):
            if self.cfg.get("accel"):
                try:
                    self._dash.request(f"{name}({int(self.cfg['accel'])})", guard=self._check_not_halted)
                except ArmError as e:
                    # [cheesecake] Older arms do not know every command, the default still works
                    if "code -10000" not in str(e):
                        raise
        if self.cfg.get("collision_level") is not None:
            level = int(self.cfg["collision_level"])
            if not 1 <= level <= 5:
                raise ArmError("arm.collision_level must be 1 to 5")
            self._dash.request(f"SetCollisionLevel({level})", guard=self._check_not_halted)

    def _wait_enabled(self):
        deadline = time.monotonic() + ENABLE_TIMEOUT
        mode = lost = None
        while True:
            try:
                mode = _mode(self._dash)
            except LinkError as e:
                # [cheesecake] The arm can drop the line while the motors switch on
                lost = e
            self._check_not_halted()
            if mode == 5:
                return
            if mode == 9:
                raise ArmError(f"Enable failed: {self._error_text()}")
            if time.monotonic() > deadline:
                raise ArmError(f"Enable timed out in mode {mode}" + (f", {lost}" if lost else ""))
            time.sleep(0.1)

    def _check_not_halted(self):
        # [cheesecake] A stop pressed during Enable must win
        if self._halts != self._enable_mark:
            raise Stopped("Stopped while enabling")

    def disable(self):
        self._halts += 1  # [cheesecake] Ends an Enable that is still waiting
        super().disable()

    def _disable(self):
        self._dash.request("DisableRobot()")

    def _reset(self):
        """Fresh connection, motors off, errors cleared. Never switches the motors on."""
        self._halts += 1  # [cheesecake] Ends an Enable that is still waiting
        mark = self._halts

        def check():
            if self._halts != mark:
                raise Stopped("Stop was pressed during the reset")

        self._mode_tries, self._mode_next = 0, 0.0
        for left in range(RESET_TRIES - 1, -1, -1):
            check()
            try:
                self._reset_once(check)
                break
            except Refused:
                self.close()
                if not left:
                    raise ArmError("The arm still refuses commands (code -1). Power the arm off for 10 s, then set TCP/IP mode in DobotStudio Pro 2.8.7") from None
                self._toggle_tcp_mode()
            except LinkError as e:
                self.close()
                if not left:
                    raise ArmError(f"{e}. The motors may be ON. Close DobotStudio, or power the arm off for 10 s") from e
                time.sleep(RESET_WAIT / 2)
        self._misses, self._gone = 0, ""

    def _reset_once(self, check):
        cmds = ["DisableRobot()", "ClearError()", "ResetRobot()"]
        hit = _mode(self._dash) == 9 and COLLISION in _error_ids(self._dash)
        if hit:
            # [cheesecake] An arm in error can refuse the first Disable, so again once the hit is cleared
            cmds.insert(1, "DisableRobot()")
        for n, cmd in enumerate(cmds):
            if hit and n == 1:
                check()
                self._clear_collision()
            try:
                self._dash.request(cmd, guard=check)
            except LinkError:
                raise
            except ArmError:
                # [cheesecake] An arm in error can refuse one of these, the mode below decides
                pass
        deadline = time.monotonic() + RESET_WAIT
        while (mode := _mode(self._dash)) != 4 and time.monotonic() < deadline:
            check()
            time.sleep(0.1)
        if mode in (5, 6, 7, 8, 10, 11):
            raise ArmError(f"The motors may still be ON (robot mode {mode}), use the hardware stop")
        _numbers(self._dash, "GetPose()", 4)
        if mode != 4 and hit:
            raise ArmError(f"The arm is still in mode {mode}, {self._error_text()}. Free the arm if it touches something, power it off for 10 s, then Reset again")
        if mode != 4:
            raise ArmError(f"The arm is still in mode {mode} ({MODES.get(mode, 'unknown')}), {self._error_text()}. Release the emergency stop if it is pressed in, then Reset again")
        self._motion.open()
        check()
        self._estopped = False

    def _toggle_tcp_mode(self):
        # [cheesecake] Off and on again, a plain "tcp" can be ignored
        with self._mode_lock:
            try:
                for mode in ("tp", "tcp"):
                    self._post_mode(mode)
                    time.sleep(RESET_WAIT / 2)
            except OSError:
                pass

    def _post_mode(self, mode):
        self._post("/settings/function/remoteControl", json.dumps({"mode": mode}).encode())

    def _clear_collision(self):
        # [cheesecake] ClearError leaves a collision stop. This is the call DobotStudio makes, with no body
        try:
            self._post("/interface/resetCollision", b"")
        except OSError:
            # [cheesecake] The mode after the reset decides
            pass

    def _post(self, path, body):
        url = f"http://{self.cfg['ip']}:{self.cfg.get('settings_port', SETTINGS_PORT)}{path}"
        ask = urllib.request.Request(url, body, {"Content-Type": "application/json"})
        urllib.request.urlopen(ask, timeout=TIMEOUT).close()

    def _load(self):
        # [cheesecake] A wrong load can make the arm feel a hit in free air, so the log shows what it uses
        url = f"http://{self.cfg['ip']}:{self.cfg.get('settings_port', SETTINGS_PORT)}/settings/function/loadParams"
        try:
            with urllib.request.urlopen(url, timeout=TIMEOUT) as r:
                return f"{float(json.load(r)['loadValue']):g} kg"
        except (OSError, ValueError, KeyError, TypeError):
            return "unknown"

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
        # [cheesecake] The line is busy until the motors are on, so show the last state
        if self._enabling:
            return self._last
        # [cheesecake] An arm that is away must not hold up the page, so it is asked in the background
        if self._misses >= 2:
            if self._probe is None or not self._probe.is_alive():
                self._probe = threading.Thread(target=self._ask, daemon=True)
                self._probe.start()
            return ArmState(connected=False, error=self._gone)
        return self._ask()

    def _ask(self):
        state = self._ask_arm()
        self._misses = 0 if self._reached else self._misses + 1
        self._gone = state.error
        self._last = state
        return state

    def _ask_arm(self):
        self._reached = True
        try:
            mode = _mode(self._dash)
            try:
                pose = _numbers(self._dash, "GetPose()", 4)
            except Refused:
                # [cheesecake] Only with the motors off
                if mode not in (3, 4, 9):
                    raise
                return ArmState(connected=False, error=self._ask_tcp_mode(mode))
            self._mode_tries = 0
            error = self._error_text() if mode == 9 else ""
        except LinkError as e:
            self._reached = False
            return ArmState(connected=False, error=str(e))
        except ArmError as e:
            return ArmState(connected=False, error=str(e))
        return ArmState(
            connected=True,
            enabled=mode in (5, 7, 11),
            moving=mode in (7, 11),
            error=error,
            pose=pose,
        )

    def _ask_tcp_mode(self, mode):
        """A power cycle or DobotStudio turns TCP/IP mode off. Turn it on, then connect again. Moves nothing."""
        with self._mode_lock:
            if self._mode_tries >= MODE_TRIES:
                return f"The arm refuses commands (code -1, robot mode {mode}). It did not switch to TCP/IP mode"
            if time.monotonic() >= self._mode_next:
                self._mode_next = time.monotonic() + MODE_WAIT
                try:
                    self._post_mode("tcp")
                    self._mode_tries += 1
                    # [cheesecake] A connection from before the switch can stay refused
                    self.close()
                except OSError:
                    # [cheesecake] The arm is still starting, not a used try
                    pass
        return "Switching the arm to TCP/IP mode"

    def _error_text(self):
        try:
            ids = _error_ids(self._dash)
            if COLLISION in ids:
                return f"the arm felt a hit and stopped itself (collision, robot error ids {ids}). Check what it touches, then press Reset arm"
            return f"robot error ids {ids}"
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
                text = self._error_text()
                raise ArmError(f"Move failed: {text}" + (f". Load set in the arm: {self._load()}" if "collision" in text else ""))
            if mode == 4:
                raise ArmError("The arm was disabled during the move")
            turn = (pose[3] - target[3] + 180) % 360 - 180
            near = all(abs(p - t) <= 0.5 for p, t in zip(pose[:3], target[:3]))
            if mode == 5 and near and abs(turn) <= 0.5:
                return True
            if time.monotonic() > deadline:
                return False
            time.sleep(0.1)
