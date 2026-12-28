import pytest

from jamesarm.hand import HandError, InspireHand


class FakePort:
    """Answers like an RH56 register map."""

    def __init__(self, blocked_at=None):
        self.reg, self.out, self.blocked = {}, b"", blocked_at

    def reset_input_buffer(self):
        self.out = b""

    def write(self, q):
        assert q[:2] == b"\xeb\x90" and q[-1] == sum(q[2:-1]) & 255 and q[3] == len(q) - 5
        addr = q[5] | q[6] << 8
        if q[4] == 0x12:
            self.reg[addr] = q[7:-1]
            data = b"\x01"
        else:
            data = self.reg.get(1486, bytes(12))
            if self.blocked:
                data = self.blocked.to_bytes(2, "little") * 6
        body = bytes([q[2], len(data) + 3, q[4], q[5], q[6]]) + data
        self.out = b"\x90\xeb" + body + bytes([sum(body) & 255])

    def read(self, n):
        return self.out[:n]


def test_open_close_and_grip_check(cfg):
    h = InspireHand(cfg, FakePort())
    h.set(0)
    assert h.angles()[:5] == (1000,) * 5
    h.set(1)
    assert h.angles()[:5] == (0,) * 5
    assert h.holding() is False
    h = InspireHand(cfg, FakePort(blocked_at=400))
    h.set(1)
    assert h.holding() is True


def test_silent_hand(cfg):
    p = FakePort()
    p.write = lambda q: None
    with pytest.raises(HandError, match="did not answer"):
        InspireHand(cfg, p).set(1)
