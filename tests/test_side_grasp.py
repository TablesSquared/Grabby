import copy
from math import atan2, degrees

import cv2
import numpy as np
import pytest

from jamesarm import side_grasp as g
from jamesarm.armview import hand_pieces
from jamesarm.grasp import GraspError
from jamesarm.handsim import swing_gap

TABLE = -231


@pytest.fixture
def cfg(cfg):
    # [cheesecake] The simulated arm's lower limit
    cfg["arm"]["workspace"]["z"][0] = cfg["experimental"]["sim_z_min"]
    return cfg


def box(x, y, w=50, d=50):
    return np.array([[x - w / 2, y - d / 2], [x + w / 2, y - d / 2], [x + w / 2, y + d / 2], [x - w / 2, y + d / 2]])


def thing(x, y, w, d, h):
    return {"label": "can", "at": [x, y, TABLE + h], "size": [w, d, h]}


def plan(cfg, items, things=()):
    return g.plan_grasp(items, TABLE, list(things), tuple(cfg["arm"]["home"]), cfg, cfg["hand"]["mount"])


def assert_safe(cfg, grasp, items, things=()):
    """Checked apart from the planner: finer steps, every shape, every obstacle."""
    pose, parts = tuple(cfg["arm"]["home"]), g.shapes(cfg, cfg["hand"]["mount"])
    for n, (_, kind, to) in enumerate(grasp.moves):
        if kind not in ("line", "joint"):
            continue
        for p in g.between(pose, to, kind, 60):
            assert g.in_the_way(p, parts, list(things), cfg["experimental"]["margin"] - 1) is None
            if n > 2:
                continue
            ahead, left = g.frame(degrees(atan2(p[1], p[0])))
            # [cheesecake] The last part is the thumb swung out, on the way in it is folded up
            for (f0, f1), (s0, s1), bottom in parts[:-1]:
                # [cheesecake] The item ends against the palm. Its box is too big there, the real shape is tested below
                s1 -= 8 if n == 2 else 0
                part = np.float32([p[:2] + f * ahead + s * left for f, s in ((f0, s0), (f1, s0), (f1, s1), (f0, s1))])
                for foot, height, _ in items:
                    if p[2] + bottom < TABLE + height:
                        assert cv2.intersectConvexConvex(part, np.float32(foot))[0] < 1
        pose = to


@pytest.mark.parametrize("x, y", [(460, 0), (450, -120), (450, 100), (480, 0)])
def test_plan_is_collision_free(cfg, x, y):
    items = [(box(x, y), 155, 1.0), (box(x + 6, y - 4, 56, 46), 170, 0.5)]
    things = [thing(x - 20, y + 170, 40, 40, 100)]
    got = plan(cfg, items, things)
    assert_safe(cfg, got, items, things)
    assert [m[0] for m in got.moves] == [
        "Moving beside the item", "Going down", "Sliding onto the item", "Pressing it onto the palm, then gripping", "Lifting",
        "Moving to the bin", "Lowering", "Letting go", "Moving up",
    ]
    assert got.approach in ("from the side", "on a slant", "from the front") and 0 < got.score <= 1 and got.tried >= got.possible > 0
    assert 0 < got.grip <= 155 - g.MIN_OVERLAP and 45 < got.width < 80


@pytest.mark.parametrize("x", [530, 545])
def test_blocked_right_side_comes_from_the_front(cfg, x):
    items, things = [(box(x, 0), 170, 1.0)], [thing(x, -125, 120, 40, 120)]
    got = plan(cfg, items, things)
    assert got.approach == "from the front"
    assert_safe(cfg, got, items, things)
    beside, at = got.moves[1][2], got.moves[2][2]
    assert np.hypot(*beside[:2]) < np.hypot(*at[:2]) - 50 and abs(beside[3] - at[3]) < 1e-6


@pytest.mark.xfail(strict=True, reason="Limit: pulled back, the hand is nearer the base than the arm reaches at table height")
def test_front_approach_for_a_near_item(cfg):
    plan(cfg, [(box(400, 0), 170, 1.0)], [thing(400, -125, 120, 40, 120)])


def ring(x, y, r=27):
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    return np.c_[np.cos(a), np.sin(a)] * r + (x, y)


def place(cfg, moves, spot):
    """Where a spot is from the wrist when gripping: forward, left."""
    at, mount = moves[2][2], cfg["hand"]["mount"]
    ahead, left = g.frame(at[3])
    off = np.subtract(spot, at[:2]) - mount["forward"] * ahead - mount["side"] * left
    return off @ ahead, off @ left


@pytest.mark.parametrize("x, y", [(455, 0), (489, -60), (459, 90)])
def test_a_can_ends_in_the_palm_not_at_the_fingertips(cfg, x, y):
    got = plan(cfg, [(ring(x, y), 135, 1.0)])
    forward, left = place(cfg, got.moves, (x, y))
    # [cheesecake] Palm surface 20 mm left of the wrist, finger roots 75 to 118 mm ahead of it
    assert left - 27 - 20 < 1 and forward < 110
    # [cheesecake] Then the hand goes past first touch, so the can rests on the palm
    seated = [*got.moves]
    seated[2] = seated[3]
    ahead, pressed = place(cfg, seated, (x, y))
    assert abs(ahead - forward) < 1 and pressed == pytest.approx(g.SKIN + 27 - g.PRESS, abs=0.6)
    assert got.moves[4][2][:2] == got.moves[3][2][:2]


def test_a_narrow_item_is_not_pressed(cfg):
    got = plan(cfg, [(ring(470, 0, 18), 135, 1.0)])
    assert got.moves[3] == ("Gripping", "grip", None)


def test_elbow_stays_off_the_fold_that_stops_the_real_arm(cfg):
    got, pose = plan(cfg, [(ring(455, 0), 135, 1.0)]), tuple(cfg["arm"]["home"])
    for _, kind, to in got.moves:
        if g.moving(kind, to):
            assert max(g.elbow(p) for p in g.between(pose, to, kind, 60)) <= g.ELBOW + 0.1
            pose = to
    with pytest.raises(GraspError, match="too close to the robot"):
        plan(cfg, [(ring(400, 0), 135, 1.0)])
    # [cheesecake] An arm that is already folded may still go out
    folded, out = (250, 0, -120, 0), (330, 0, -120, 0)
    parts = g.shapes(cfg, cfg["hand"]["mount"])
    assert g.elbow(folded) > g.ELBOW and g.check([("a", "line", out)], folded, parts, [], cfg) is None
    assert "too close" in g.check([("a", "line", folded)], out, parts, [], cfg)


def test_hold_ends_with_the_lift(cfg):
    cfg["experimental"]["hold"] = True
    got = plan(cfg, [(ring(455, 0), 135, 1.0)])
    assert [m[0] for m in got.moves] == ["Moving beside the item", "Going down", "Sliding onto the item", "Pressing it onto the palm, then gripping", "Lifting"]


def test_a_shifted_item_is_gripped_the_same_way(cfg):
    got = plan(cfg, [(ring(455, 0), 135, 1.0)])
    new = g.follow(got.moves, (455, 0), (463, 14))
    assert np.allclose(place(cfg, got.moves, (455, 0)), place(cfg, new, (463, 14)), atol=0.01)
    assert new[5:] == got.moves[5:] and all(a[2][2] == b[2][2] for a, b in zip(new, got.moves) if a[2])
    assert_safe(cfg, type(got)(new, *[getattr(got, k) for k in ("width", "grip", "approach", "score", "tried", "possible")]), [(ring(463, 14), 135, 1.0)])


def test_short_item_is_refused(cfg):
    with pytest.raises(GraspError, match="mm tall. The sideways hand needs at least"):
        plan(cfg, [(box(400, 0), 60, 1.0)])


def test_wide_item_is_refused(cfg):
    with pytest.raises(GraspError, match="the hand takes"):
        plan(cfg, [(box(400, 0, 100, 100), 155, 1.0)])


def test_crooked_mount_is_refused(cfg):
    cfg["hand"]["mount"]["tilt"] = 10
    with pytest.raises(GraspError, match="mount must be straight"):
        plan(cfg, [(box(400, 0), 155, 1.0)])


def test_obstacle_is_named(cfg):
    with pytest.raises(GraspError, match="can is in the way"):
        plan(cfg, [(box(470, 0), 155, 1.0)], [thing(470, -90, 300, 40, 200)])


def test_arm_z_limit_is_reported(cfg):
    real = copy.deepcopy(cfg)
    real["arm"]["workspace"]["z"][0] = -60
    with pytest.raises(GraspError, match="limit is -60"):
        plan(real, [(box(430, 30, 60, 60), 155, 1.0)])


def test_two_different_shapes_are_both_missed(cfg):
    items = [(box(460, 0), 155, 0.6), (box(470, 8, 70, 40), 215, 0.4)]
    got = plan(cfg, items)
    assert_safe(cfg, got, items)


def test_low_grip_ignores_the_height(cfg):
    items = [(box(465, 60), 28, 1.0)]
    with pytest.raises(g.GraspError, match="28 mm tall"):
        plan(cfg, items)
    cfg["experimental"]["low"] = True
    mount = cfg["hand"]["mount"]
    best = plan(cfg, items)
    assert best.grip == pytest.approx(g.lowest_grip(cfg, mount))
    # [cheesecake] Hand and suction cup stay clear of the table all the way
    under = min(bottom for _, _, bottom in g.shapes(cfg, mount))
    assert min(to[2] for _, kind, to in best.moves if kind in ("line", "joint")) + under >= TABLE + cfg["experimental"]["clearance"] - 0.1
    with pytest.raises(g.GraspError, match="in the way"):
        plan(cfg, items, [thing(465, 60, 200, 200, 100)])


def test_the_hand_is_played_through_and_never_hits_a_can(cfg):
    ring = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    can = np.c_[np.cos(ring), np.sin(ring)] * 27 + (470, -40)
    got = plan(cfg, [(can, 170, 1.0)])
    assert got.played > 20 and got.room >= g.TOUCH
    mount, pose = cfg["hand"]["mount"], tuple(cfg["arm"]["home"])

    def free(p, fingers):
        ahead, left = g.frame(degrees(atan2(p[1], p[0])))
        wrist = np.array(p[:2]) + mount["forward"] * ahead + mount["side"] * left
        out = np.inf
        for _, q in hand_pieces(fingers):
            if p[2] + mount["up"] + q[:, 2].min() < TABLE + 170:
                hull = cv2.convexHull(np.float32(wrist + q[:, :1] * ahead + q[:, 1:2] * left))
                out = min(out, -cv2.pointPolygonTest(hull, (470.0, -40.0), True) - 27)
        return out

    for _, kind, to in got.moves[:3]:
        assert min(free(p, (0,) * 6) for p in g.between(pose, to, kind, 40)) > 1
        pose = to
    assert min(free(pose, (0, t, 0, 0, 0, 0)) for t in range(0, 901, 50)) > -g.NUDGE
    # [cheesecake] Then the fingers do reach it
    assert min(free(pose, (0, 900, v, v, 0, 0)) for v in range(0, 601, 50)) < 0


def test_a_can_set_too_close_to_the_thumb_is_seen_as_hit():
    ring = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    can = lambda f: np.c_[np.cos(ring) * 27 + f, np.sin(ring) * 27 + 58]
    # [cheesecake] 81 is where the first real pick put it, the thumb hit it
    assert swing_gap(can(81), 50) < 0 < swing_gap(can(116), 50)
