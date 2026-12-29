from types import SimpleNamespace

import pytest

from jamesarm.hand import BrainCoHand, HandError


class FakeRevo2:
    def __init__(self, blocked_at=1000):
        self.pos, self.blocked, self.sent = [399, 399, 0, 0, 0, 0], blocked_at, []

    async def get_device_info(self, id):
        return SimpleNamespace(hardware_type="Revo2Touch")

    async def get_finger_positions(self, id):
        assert id == 127
        return self.pos

    async def set_finger_positions_and_speeds(self, id, positions, speeds):
        assert id == 127 and len(positions) == len(speeds) == 6
        assert all(0 <= p <= 1000 for p in positions) and all(1 <= s <= 1000 for s in speeds)
        self.sent.append(positions)
        self.pos = [min(p, self.blocked) for p in positions]


@pytest.fixture
def hand(cfg):
    cfg["hand"]["settle_s"] = 0
    return lambda **k: BrainCoHand(cfg, FakeRevo2(**k))


def test_connecting_does_not_move(hand):
    assert hand().client.sent == []


def test_open_close_and_grip_check(hand, cfg):
    turn = cfg["hand"]["thumb_turn"]
    h = hand()
    h.set(0)
    assert h.positions() == [0, turn, 0, 0, 0, 0]
    h.set(1)
    assert h.positions() == [1000, turn, 1000, 1000, 1000, 1000]
    assert h.holding() is False
    h = hand(blocked_at=600)
    h.set(1)
    assert h.holding() is True


def test_stop_holds_position(hand):
    h = hand(blocked_at=600)
    h.set(1)
    h.stop()
    assert h.client.sent[-1] == h.positions()


def test_silent_hand(hand):
    h = hand()

    async def fail(*a):
        raise RuntimeError("timeout")

    h.client.set_finger_positions_and_speeds = fail
    with pytest.raises(HandError, match="did not answer"):
        h.set(1)


def test_waits_for_slow_fingers(hand):
    h = hand()

    async def slow(id):
        h.client.now = min(1000, getattr(h.client, "now", 0) + 200)
        return [h.client.now] * 6

    h.client.get_finger_positions = slow
    h.set(1)
    assert h.holding() is False


def test_wrong_scale_is_refused(hand):
    h = hand()
    h.client.pos = [3990, 3990, 0, 0, 0, 0]
    with pytest.raises(HandError, match="impossible"):
        h.stop()
    assert h.client.sent == []
