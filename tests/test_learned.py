from math import atan2, degrees

import numpy as np
import pytest

from grabby import side_grasp as g
from grabby.grip import MORE, SoftGrip, WrapGrip, preset_grip
from grabby.learned import ACTIONS, FEATURES, NAMES, SPAN, Nudge, Policy, as_nudge, features, place

TABLE = -231
RING = np.c_[np.cos(np.arange(48) * np.pi / 24), np.sin(np.arange(48) * np.pi / 24)]


@pytest.fixture
def cfg(cfg):
    cfg["arm"]["workspace"]["z"][0] = cfg["experimental"]["sim_z_min"]
    return cfg


def plan(cfg, foot, height, nudge=None, at=(470, 60)):
    cfg["experimental"]["nudge"] = nudge
    mount = cfg["hand"]["mount"]
    return g.plan_grasp([(foot + at, height, 1.0)], TABLE, [], tuple(cfg["arm"]["home"]), cfg, mount)


def from_wrist(cfg, pose, at=(470, 60)):
    m = cfg["hand"]["mount"]
    ahead, left = g.frame(degrees(atan2(pose[1], pose[0])))
    return (np.array(at) - pose[:2]) @ np.c_[ahead, left] - (m["forward"], m["side"]), pose[2] - TABLE + m["up"]


@pytest.mark.parametrize("nudge", [None, Nudge(along=5, up=12, press=3), Nudge(along=-3, up=-10, press=-4)])
def test_training_puts_the_item_where_the_planner_does(cfg, nudge):
    foot, height = RING * 27, 160
    best = plan(cfg, foot, height, nudge)
    want = place(foot, height, g.lowest_grip(cfg, cfg["hand"]["mount"]), cfg["experimental"]["gap"], nudge or Nudge())
    (slid, grip), (pressed, _) = from_wrist(cfg, best.moves[2][2]), from_wrist(cfg, best.moves[3][2])
    assert want.wrap
    # [cheesecake] The planner also tries 2 mm deeper or less deep, and its heights are 10 mm apart
    assert np.allclose(slid, want.slid, atol=2.6) and np.allclose(pressed, want.pressed, atol=2.6)
    assert abs(grip - want.grip) <= (1 if nudge else 5)


def test_the_largest_nudge_still_keeps_off_the_table_and_other_things(cfg):
    low = g.lowest_grip(cfg, cfg["hand"]["mount"])
    for signs in (1, -1):
        try:
            best = plan(cfg, RING * 27, 150, as_nudge([signs * 9] * ACTIONS))
        except g.GraspError:
            continue
        assert from_wrist(cfg, best.moves[2][2])[1] >= low - 0.1


def test_nudges_are_bounded_whatever_the_network_says():
    n = as_nudge([np.nan, np.inf, -np.inf, 5, -5, 0, 0.5])
    assert all(abs(getattr(n, k)) <= getattr(SPAN, k) for k in NAMES) and n.along == 0
    assert as_nudge([0] * ACTIONS) == Nudge()


def test_policy_file_keeps_the_same_answers(tmp_path):
    rng = np.random.default_rng(0)
    p = Policy([(rng.normal(size=(FEATURES, 8)), rng.normal(size=8)), (rng.normal(size=(8, ACTIONS)), np.zeros(ACTIONS))], np.zeros(FEATURES), np.ones(FEATURES), "test")
    p.save(tmp_path / "a" / "p.npz")
    x = features(RING * 27, 135, 110, True, 10)
    assert x.shape == (FEATURES,)
    assert np.allclose(Policy.load(tmp_path / "a" / "p.npz").act(x), p.act(x))


class Hand:
    def __init__(self):
        self.sent = []

    def _go(self, targets, speed=0):
        self.sent.append(list(targets))

    def _wait_still(self):
        pass

    def positions(self):
        return self.sent[-1]

    def touch(self):
        return [{"force": 0.0, "ok": True}] * 5

    def motors(self):
        return {"positions": list(self.sent[-1]), "currents": [0] * 6}


def test_nudge_reaches_the_fingers_and_none_changes_nothing():
    wrap, pinch = [50, 1000, 480, 570, 0, 0], [0, 900, 170, 230, 0, 0]
    hand = Hand()
    grip = preset_grip(hand, wrap, 0.5, 400, True)
    grip.squeeze()
    assert isinstance(grip, WrapGrip) and hand.sent[0][1] == 1000 and hand.sent[-1] == [1000, 1000, 1000, 1000, 0, 0]
    hand = Hand()
    preset_grip(hand, wrap, 0.5, 400, True, Nudge(turn=-100, thumb=-200, index=300)).squeeze()
    assert hand.sent[0][1] == 900 and hand.sent[-1] == [800, 900, 1000, 1000, 0, 0]
    usual, other = (preset_grip(Hand(), pinch, 0.5, 400, False, n) for n in (None, Nudge(middle=-100)))
    assert isinstance(usual, SoftGrip) and usual.ends == {0: MORE[0], 2: 550, 3: 550}
    assert other.ends == {0: MORE[0], 2: 550, 3: 450}
