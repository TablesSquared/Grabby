# [cheesecake] Fake MG400: dashboard, motion and 1440 byte feedback ports
import argparse
import re
import socket
import struct
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jamesarm.kinematics import fk, ik  # noqa: E402

COMMAND = re.compile(rb"\s*([A-Za-z_]\w*)\(([^)]*)\)")
MOVES = ("MovJ", "MovL", "MovJIO", "MovLIO")
RELATIVE = ("RelMovJUser", "RelMovLUser")


class FakeMG400:
    def __init__(self, host="127.0.0.1", ports=(0, 0, 0)):
        self.host, self.ports = host, ports
        self.lock = threading.RLock()
        self.mode = 4
        self.pose = (250.0, 0.0, 150.0, 0.0)
        self.queue = []
        self.motion = None  # [cheesecake] (start pose, target, start time, duration)
        self.errors = []
        self.speed = 100
        self.mm_per_s = 250.0
        self.start_delay = 0.05
        self.reject = {}  # [cheesecake] command name -> error code
        self.slow = {}  # [cheesecake] command name -> seconds before the reply
        self.single = False  # [cheesecake] like the real arm: one dashboard client, others are hung up on
        self._serving = 0
        self.chunk = 0  # [cheesecake] split replies into pieces of this many bytes
        self.commands = []  # [cheesecake] (port name, command text)
        self._clients = []
        self._servers = []
        self._done = threading.Event()

    def start(self):
        for name, port in zip(("dashboard", "motion", "feedback"), self.ports):
            server = socket.create_server((self.host, port))
            self._servers.append(server)
            setattr(self, name + "_port", server.getsockname()[1])
            threading.Thread(target=self._accept, args=(server, name), daemon=True).start()
        return self

    def stop(self):
        self._done.set()
        for server in self._servers:
            server.close()
        self.drop_connections()

    def drop_connections(self):
        with self.lock:
            clients, self._clients = self._clients, []
        for client in clients:
            try:
                client.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            client.close()

    def inject_error(self, code=17):
        with self.lock:
            self._halt_motion()
            self.errors, self.mode = [code], 9

    def names(self, port=None):
        with self.lock:
            return [c.split("(")[0] for p, c in self.commands if port in (None, p)]

    def _accept(self, server, name):
        serve = self._feed if name == "feedback" else self._serve
        while not self._done.is_set():
            try:
                client, _ = server.accept()
            except OSError:
                return
            with self.lock:
                self._clients.append(client)
            threading.Thread(target=serve, args=(client, name), daemon=True).start()

    def _serve(self, client, name):
        buf = b""
        with self.lock:
            if name == "dashboard" and self.single and self._serving:
                client.close()
                return
            self._serving += name == "dashboard"
        try:
            while data := client.recv(4096):
                buf += data
                while m := COMMAND.match(buf):
                    buf = buf[m.end() :]
                    self._reply(client, name, m)
        except OSError:
            pass
        finally:
            with self.lock:
                self._serving -= name == "dashboard"

    def _reply(self, client, port, match):
        text = match.group(0).decode().strip()
        cmd, args = match.group(1).decode(), match.group(2).decode()
        time.sleep(self.slow.get(cmd, 0))
        with self.lock:
            self.commands.append((port, text))
            self._update()
            code, value = self.reject.get(cmd, 0), ""
            if not code:
                code, value = self._run(port, cmd, args)
        reply = f"{code},{{{value}}},{text};".encode()
        step = self.chunk or len(reply)
        for i in range(0, len(reply), step):
            client.sendall(reply[i : i + step])
            if self.chunk:
                time.sleep(0.002)

    def _run(self, port, cmd, args):
        plain = [a for a in args.split(",") if a and "=" not in a]
        if port == "motion":
            return self._run_motion(cmd, plain), ""
        if cmd == "RobotMode":
            return 0, str(self.mode)
        if cmd == "GetPose":
            return 0, _csv((*self.pose, 0, 0))
        if cmd == "GetAngle":
            return 0, _csv((*self._joints(self.pose), 0, 0))
        if cmd == "GetErrorID":
            ids = ",".join(map(str, self.errors))
            return 0, f"[[{ids}],[],[],[],[],[]]"
        if cmd in ("DI", "ToolDI"):
            return 0, "0"
        if cmd == "EnableRobot":
            if self.mode == 9 or len(plain) not in (0, 1, 4):
                return -1, ""
            if self.mode == 4:
                self.mode = 5
        elif cmd == "DisableRobot":
            self._halt_motion()
            if self.mode != 9:
                self.mode = 4
        elif cmd == "EmergencyStop":
            self._halt_motion()
            self.mode = 9
        elif cmd == "ResetRobot":
            self._halt_motion()
            if self.mode in (7, 11):
                self.mode = 5
        elif cmd == "ClearError":
            # [cheesecake] The real arm keeps a collision until its settings port clears it
            if self.errors == [-2]:
                return 0, ""
            self.errors = []
            if self.mode == 9:
                self.mode = 4
        elif cmd == "SpeedFactor":
            if not (plain and 1 <= int(plain[0]) <= 100):
                return -1, ""
            self.speed = int(plain[0])
        return 0, ""

    def _run_motion(self, cmd, plain):
        if cmd == "Sync":
            return 0
        if self.mode not in (5, 7, 11):
            return -1
        if cmd == "MoveJog":
            # [cheesecake] Mode only, the pose does not jog
            self.mode = 11 if plain else 5
            return 0
        last = self.queue[-1] if self.queue else self.motion[1] if self.motion else self.pose
        try:
            values = [float(v) for v in plain[:4]]
            if cmd in MOVES:
                target = tuple(values)
            elif cmd in RELATIVE:
                target = tuple(p + d for p, d in zip(last, values))
            elif cmd == "JointMovJ":
                target = fk(*values)
            elif cmd == "RelJointMovJ":
                target = fk(*(j + d for j, d in zip(self._joints(last), values)))
            else:
                return -1
            if len(target) != 4 or ik(*target) is None:
                return -1
        except (ValueError, TypeError):
            return -1
        self.queue.append(target)
        self._update()
        return 0

    def _halt_motion(self):
        self.queue, self.motion = [], None

    def _update(self):
        now = time.monotonic()
        if not self.motion and self.queue:
            target = self.queue.pop(0)
            dist = max(abs(a - b) for a, b in zip(self.pose, target))
            duration = max(0.1, dist / (self.mm_per_s * self.speed / 100))
            self.motion = (self.pose, target, now + self.start_delay, duration)
        if not self.motion:
            return
        start, target, t0, duration = self.motion
        if now < t0:
            return
        f = min(1.0, (now - t0) / duration)
        self.mode = 7
        self.pose = tuple(a + (b - a) * f for a, b in zip(start, target))
        if f == 1.0:
            self.motion = None
            if not self.queue:
                self.mode = 5

    def _joints(self, pose):
        return ik(*pose) or (0.0, 0.0, 0.0, 0.0)

    def _packet(self):
        with self.lock:
            self._update()
            target = self.motion[1] if self.motion else self.pose
            p = bytearray(1440)
            struct.pack_into("<H", p, 0, len(p))
            struct.pack_into("<Q", p, 24, self.mode)
            struct.pack_into("<Q", p, 32, int(time.time() * 1000))
            struct.pack_into("<Q", p, 48, 0x123456789ABCDEF)
            struct.pack_into("<d", p, 64, self.speed)
            struct.pack_into("<6d", p, 192, *self._joints(target), 0, 0)  # q_target
            struct.pack_into("<6d", p, 432, *self._joints(self.pose), 0, 0)  # q_actual
            struct.pack_into("<6d", p, 624, *self.pose, 0, 0)  # tool_vector_actual
            struct.pack_into("<6d", p, 768, *target, 0, 0)  # tool_vector_target
            p[1026] = self.mode in (5, 7, 11)  # enable_status
            p[1028] = self.mode == 7  # running_status
            p[1029] = self.mode == 9  # error_status
        return bytes(p)

    def _feed(self, client, name):
        try:
            while not self._done.is_set():
                client.sendall(self._packet())
                time.sleep(0.02)
        except OSError:
            pass


def _csv(values):
    return ",".join(f"{v:.6f}" for v in values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--mm-per-s", type=float, default=1000)
    args = parser.parse_args()
    fake = FakeMG400(args.host, (29999, 30003, 30004)).start()
    fake.mm_per_s = args.mm_per_s
    print(f"Fake MG400 on {fake.host} ports 29999, 30003, 30004. Ctrl+C to quit.", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        fake.stop()
