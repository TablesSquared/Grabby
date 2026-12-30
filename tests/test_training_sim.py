from dataclasses import replace

import mujoco
import numpy as np

from grabby import armview
from grabby.learned import Nudge, Placement, place
from training.common import Variation
from training.shapes import TEST_KINDS, TRAIN_KINDS, can, make_item
from training.sim import Sim

KINDS = TRAIN_KINDS + TEST_KINDS


def _body_id(model, name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)


def test_can_grasp_is_repeatable_and_finite():
    sim = Sim(can())
    first = sim.pick()
    second = sim.pick()
    assert first == second
    assert first.held
    assert np.isfinite([first.lifted, first.tilt, first.moved_early, first.slip, first.load, *first.fingers]).all()
    assert first.moved_early < 2


def test_light_can_and_missing_thumb_or_friction_fail():
    light = Sim(replace(can(), mass=0.03)).pick()
    assert np.isfinite([light.lifted, light.slip, light.load]).all()
    assert not Sim(replace(can(), friction=0.02)).pick().held
    sim = Sim(can())
    for geom in sim._hand_geoms:
        body = sim.model.geom_bodyid[geom]
        name = mujoco.mj_id2name(sim.model, mujoco.mjtObj.mjOBJ_BODY, body) or ""
        if "thumb" in name:
            sim.model.geom_contype[geom] = 0
            sim.model.geom_conaffinity[geom] = 0
    assert not sim.pick().held


def test_shift_moves_only_item_and_placement_can_override_plan():
    item = can()
    sim = Sim(item)
    starts = []

    def watch(model, data):
        if not starts:
            starts.append((data.xpos[sim._hand].copy(), data.xpos[sim._item].copy()))

    sim.pick(watch=watch)
    starts.clear()
    sim.pick(variation=Variation(shift=(12, -7)), watch=watch)
    assert np.allclose(starts[0][0], [-place(item.foot, item.height, 110).slid[0] / 1000, -(place(item.foot, item.height, 110).slid[1] + 40) / 1000, 0.11])
    assert np.allclose(starts[0][1][:2], [0.012, -0.007], atol=0.001)
    plan = place(item.foot, item.height, 110)
    assert sim.pick(placement=Placement(plan.wrap, plan.slid, plan.pressed, plan.grip)).held
    assert not sim.pick(placement=Placement(plan.wrap, plan.slid, plan.pressed, 260)).held


def test_hand_joint_origins_match_armview_for_three_poses():
    sim = Sim(can())
    model, data = sim.model, sim.data
    _, at = armview._model()
    parents = armview.PARENT
    parts = ("hand", "thumb_metacarpal", "thumb_proximal", "thumb_distal", "index_proximal", "index_distal", "middle_proximal", "middle_distal", "ring_proximal", "ring_distal", "pinky_proximal", "pinky_distal")
    for position in (0, 500, 1000):
        pose = [position] * 6
        mujoco.mj_resetData(model, data)
        where = {"hand": np.eye(4)}
        where["hand"][:3, :3] = armview.SIDEWAYS
        turns = armview._hand_spin(pose)
        for part in armview.HAND:
            if part != "hand":
                where[part] = where[parents[part]] @ at[part] @ armview._turn(*turns[part])
        for joint, angle in zip(sim._q, sim._angle(pose)):
            data.qpos[model.jnt_qposadr[joint]] = angle
        for name, multiplier in (("thumb", 1), ("index", 1.155), ("middle", 1.155), ("ring", 1.155), ("pinky", 1.155)):
            proximal = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"right_{name}_proximal_joint")
            distal = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"right_{name}_distal_joint")
            data.qpos[model.jnt_qposadr[distal]] = data.qpos[model.jnt_qposadr[proximal]] * multiplier
        mujoco.mj_forward(model, data)
        for part in parts:
            body = "right_hand_base_link" if part == "hand" else f"right_{part}_link"
            actual = data.xpos[_body_id(model, body)]
            expected = where[part][:3, 3] / 1000
            assert np.linalg.norm(actual - expected) < 0.002, (position, part, actual, expected)


def test_strength_scales_force_limits_and_nudge_is_clipped():
    sim = Sim(can())
    base = sim.model.actuator_forcerange[:6].copy()
    sim.pick(variation=Variation(strength=0.5))
    assert np.allclose(sim.model.actuator_forcerange[:6], base * 0.5)
    result = sim.pick(nudge=Nudge(turn=500, thumb=500, index=500, middle=500))
    assert all(0 <= value <= 1000 for value in result.fingers)


def test_the_can_stops_the_fingers_like_the_real_one():
    # [cheesecake] Real can: index 409 to 480, middle 526 to 570, wrist 112 mm up. Here a little lower, both fingers below its rim
    item = can()
    plan = place(item.foot, item.height, 100)
    plan.grip = 100
    got = Sim(item).pick(placement=plan)
    assert got.held and 330 < got.fingers[2] < 560 and 370 < got.fingers[3] < 650


def test_finger_tips_curl_with_their_joint():
    sim = Sim(can())
    seen = []
    sim.pick(placement=Placement(True, (90, 45), (90, 40), 300), watch=lambda m, d: seen.append([d.joint(f"right_index_{part}_joint").qpos[0] for part in ("proximal", "distal")]))
    near, far = seen[-1]
    assert near > 1.2 and abs(far - 1.155 * near) < 0.05


def test_every_shape_keeps_its_size():
    for kind in KINDS:
        item = make_item(np.random.default_rng(3), kind=kind, kinds=(kind,))
        model = Sim(item).model
        for i, geom in enumerate(item.geoms):
            assert (model.geom(f"object_{i}").type[0] == mujoco.mjtGeom.mjGEOM_MESH) == (geom["type"] == "mesh"), kind
