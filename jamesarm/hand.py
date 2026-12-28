import struct
import threading
import time


class HandError(Exception):
    pass


class SimHand:
    def __init__(self, cfg, world=None):
        self.closed = 0.0
        self.settle = cfg["hand"]["settle_s"]
        self.world = world

    def set(self, closed):
        self.closed = max(0.0, min(1.0, float(closed)))
        time.sleep(self.settle)
        if self.world:
            self.world.hand_moved(self.closed)

    def holding(self):
        return bool(self.world.held) if self.world else None


class InspireHand:
    """Inspire RH56 over RS485. Frames and registers follow Unitree's dfx_inspire_service.

    Not confirmed on the real hand yet. Finger order: little, ring, middle, index,
    thumb bend, thumb turn. 1000 = open, 0 = closed.
    """

    ANGLE_SET, FORCE_SET, SPEED_SET, ANGLE_ACT = 1486, 1498, 1522, 1546

    def __init__(self, cfg, port=None):
        self.cfg = cfg["hand"]
        self.closed = 0.0
        self.lock = threading.Lock()
        if port is None:
            import serial

            port = serial.Serial(self.cfg["port"], self.cfg["baud"], timeout=0.2)
        self.port = port
        self.ready = False

    def _ask(self, cmd, addr, data):
        body = bytes([self.cfg["id"], len(data) + 3, cmd]) + struct.pack("<H", addr) + data
        want = 20 if cmd == 0x11 else 9
        with self.lock:
            self.port.reset_input_buffer()
            self.port.write(b"\xeb\x90" + body + bytes([sum(body) & 255]))
            r = self.port.read(want)
        if len(r) != want or r[:3] != bytes([0x90, 0xEB, self.cfg["id"]]) or r[-1] != sum(r[2:-1]) & 255:
            raise HandError("The hand did not answer. Check its power and cable")
        return r[7:-1]

    def _write6(self, addr, values):
        self._ask(0x12, addr, struct.pack("<6h", *values))

    def angles(self):
        return struct.unpack("<6h", self._ask(0x11, self.ANGLE_ACT, b"\x0c"))

    def set(self, closed):
        if not self.ready:
            self._write6(self.SPEED_SET, [self.cfg["speed"]] * 6)
            self._write6(self.FORCE_SET, [self.cfg["force_g"]] * 6)
            self.ready = True
        c = max(0.0, min(1.0, float(closed)))
        v = round(1000 * (1 - c))
        self._write6(self.ANGLE_SET, [v] * 5 + [self.cfg["thumb_turn"]])
        self.closed = c
        time.sleep(self.cfg["settle_s"])

    def holding(self):
        # [cheesecake] Fingers blocked before fully closed = something is in the hand
        return self.closed < 0.9 or max(self.angles()[:4]) > 60


def make_hand(cfg, world=None):
    kind = cfg["hand"]["backend"]
    if kind == "sim":
        return SimHand(cfg, world)
    if kind == "inspire":
        return InspireHand(cfg)
    raise ValueError(f"Unknown hand backend: {kind}")
