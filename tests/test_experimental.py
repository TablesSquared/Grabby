import copy
import json
import re
import time
from math import atan2, degrees

import cv2
import numpy as np
import pytest

from grabby import experimental, grasp
from grabby.grasp import GraspError  # noqa: E402
from grabby.experimental import Experimental
from grabby.grip import choose
from grabby.side_grasp import flange_at, frame, in_the_way, plan_grasp, shapes
from grabby.markerless import arm_seen
from grabby.rimfit import find_again, fit_round
from grabby.session import Busy, SessionError
from grabby.visual import arm_points

from test_session import wait


KEPT = []


@pytest.fixture
def s(cfg):
    cfg["experimental"]["look_s"] = 0
    s = Experimental(cfg)
    s.arm.time_scale = 0.02
    s.enable()
    # [cheesecake] Learning takes 20 s, so it runs once for the default camera
    if not KEPT:
        learn(s)
        KEPT.append(copy.deepcopy((s.calib["learned"], s.scene)))
    else:
        learned, s.scene = copy.deepcopy(KEPT[0])
        s._use(learned)
        s._go_home()
    yield s
    s.close()


def learn(s):
    s.learn_camera()
    # [cheesecake] 20 s on a free computer, several times that on a busy one
    wait(s, "idle", "failed", timeout=300)
    assert "learned" in s.message, s.message


@pytest.mark.parametrize("name", ["yellow", "green"])
@pytest.mark.parametrize("camera", [None, ((450, 40, 1250), 170), ((520, 60, 1200), 75)])
def test_pick_without_markers_with_the_camera_anywhere(s, name, camera):
    if camera:
        s.world.look_from(*camera, tilt=(8.0, -6.0))
        learn(s)
    s.pick(f"{name} box")
    assert wait(s, "confirm", "failed") == "confirm", s.message
    away = re.search(r"at X (-?\d+), Y (-?\d+)", s.message)
    s.confirm()
    assert wait(s, "idle", "failed") == "idle", s.message
    p = s.world.view.to_robot(s.world.objects[name]["pos"])
    bx, by = map(float, away.groups()) if away else s.cfg["setup"]["bin"]
    assert abs(p[0] - bx) < 25 and abs(p[1] - by) < 25


def test_learned_view_is_close_to_the_truth(s):
    real, got = s.world.view, s.view()
    for x in (400, 475, 550):
        for y in (-150, 0, 150):
            px = real.to_pixel(real.from_robot([x, y, -231]))
            assert np.linalg.norm(got.to_robot(got.to_table(px, 0))[0, :2] - (x, y)) < 6


def test_learning_shows_how_far_it_is(s):
    s.learn_camera()
    seen = []
    end = time.time() + 300
    while s._job.locked() and time.time() < end:
        seen.append(s.status()["progress"])
        time.sleep(0.05)
    done = [p["done"] for p in seen]
    assert done == sorted(done) and len({round(d, 1) for d in done}) > 5
    last = s.status()["progress"]
    assert last["state"] == "done" and last["done"] == 1 and all(x["done"] == 1 for x in last["stages"])
    text = "\n".join(e["text"] for e in s.log)
    assert "Spot 12 of 12" in text and "Outline" in text and "Hand mount" in text


def test_stop_ends_the_calculation(s):
    s.learn_camera()
    end = time.time() + 300
    while s.step_name != "Working out the camera position" and time.time() < end:
        time.sleep(0.02)
    before = s.calib["learned"]
    s.stop()
    start = time.time()
    while s._job.locked():
        time.sleep(0.02)
        assert time.time() - start < 20
    assert s.state == "stopped" and s.calib["learned"] is before
    assert s.status()["progress"]["state"] == "stopped"


def test_moved_camera_is_noticed_and_nothing_moves(s):
    s.world.look_from((575, -60, 1150), 2)
    n = len(s.arm.log)
    s.pick("yellow box")
    assert wait(s, "confirm", "failed") == "failed"
    assert "was moved" in s.message and len(s.arm.log) == n


def test_nothing_moves_while_the_arm_is_out_of_the_picture(s):
    s.world.look_from((1900, 900, 1150), 0)
    n = len(s.arm.log)
    s.pick("yellow box")
    assert wait(s, "confirm", "failed") == "failed"
    assert len(s.arm.log) == n


def test_learning_moves_nothing_if_no_arm_is_seen(s):
    s.cfg["locate"]["backend"] = "locateanything"
    s.locator.find_all = lambda img, names: []
    n = len(s.arm.log)
    s.learn_camera()
    assert wait(s, "failed", "idle") == "failed"
    assert "not in the picture" in s.message and len(s.arm.log) == n


def test_resting_place_is_in_the_picture_and_clear_of_the_items(s):
    n, fit = arm_seen(s.camera.read(), s.arm.state().pose, s.calib["learned"], s.scene, s.cfg, s.set_mount)
    assert n >= 120 and fit > 0.6


def test_wrong_mount_setting_is_put_right_by_the_pictures(s):
    s.set_mount = {**s.set_mount, "forward": 24, "up": 72}
    learn(s)
    assert abs(s.mount["forward"] - 34) < 4 and abs(s.mount["up"] - 62) < 4


def test_must_learn_first_and_only_with_matching_arm_and_camera(s):
    s.calib = {}
    with pytest.raises(SessionError, match="Learn camera"):
        s.pick("yellow box")
    s.cfg["arm"]["backend"] = "tcp"
    with pytest.raises(SessionError, match="together"):
        s.learn_camera()


def test_red_item_on_the_table_does_not_confuse_learning(s):
    s.world.objects["red"] = dict(pos=np.array([60.0, 330.0, 0.0]), size=(60, 60, 120), yaw=0.0)
    learn(s)
    test_learned_view_is_close_to_the_truth(s)


def test_too_few_sightings_fail(s):
    s.world.look_from((1900, 900, 1150), 0)
    s.learn_camera()
    assert wait(s, "failed", "idle", timeout=60) == "failed"
    assert "picture" in s.message


def test_open_hand_never_touches_the_item_before_closing(s):
    for name in ("yellow", "green"):
        s.pick(f"{name} box")
        assert wait(s, "confirm", "failed") == "confirm", s.message
        o = s.world.objects[name]
        real = s.world.view.to_robot(s.world._corners(o)[: len(s.world._corners(o)) // 2])[:, :2]
        for _, kind, p in s.target.poses["moves"][:3]:
            ahead, left = frame(degrees(atan2(p[1], p[0])))
            for (f0, f1), (s0, s1), _b in shapes(s.cfg, s.mount)[:-1]:
                # [cheesecake] The item ends against the palm, whose box is too big there
                s1 -= 8
                part = np.float32([np.array(p[:2]) + f * ahead + q * left for f, q in ((f0, s0), (f1, s0), (f1, s1), (f0, s1))])
                hull = cv2.convexHull(np.float32(real)).reshape(-1, 2)
                assert cv2.intersectConvexConvex(part, hull)[0] < 1
        s.cancel()


def test_low_item_is_refused(s):
    s.pick("blue box")
    assert wait(s, "confirm", "failed") == "failed"
    assert "mm tall" in s.message


def test_something_in_the_way_is_refused_even_without_a_name(s):
    x, y, _ = s.world.objects["yellow"]["pos"]
    s.world.objects["red"] = dict(pos=np.array([x + 75, y, 0.0]), size=(50, 60, 120), yaw=0.0)
    find = s.locator.find_all
    s.locator.find_all = lambda img, names: [b for b in find(img, names) if "red" not in b[0]]
    s.pick("yellow box")
    assert wait(s, "confirm", "blocked", "failed") == "blocked"
    assert "unknown object is in the way" in s.message


def test_low_thing_under_the_hand_is_refused_too(s):
    s.world.objects["blue"]["pos"] = np.array([200.0, 30.0, 0.0])
    s.pick("yellow box")
    assert wait(s, "confirm", "blocked", "failed") == "blocked"
    assert "in the way" in s.message


def block(s):
    x, y, _ = s.world.objects["yellow"]["pos"]
    s.world.objects["red"] = dict(pos=np.array([x + 75, y, 0.0]), size=(50, 60, 120), yaw=0.0)
    s.pick("yellow box")
    assert wait(s, "confirm", "blocked", "failed") == "blocked", s.message


def test_blocked_shows_what_is_hit_and_moves_only_after_ignore_and_yes(s):
    block(s)
    n, first = len(s.arm.log), s.plan_data()
    red = [o for o in first["obstacles"] if o["state"] == "blocking"]
    assert red and first["blocked"] and s.status()["experimental"]["plan"] == first["id"] and s.status()["target"] is None
    # [cheesecake] The marks really lie on the red box
    view = s.world.view
    real = view.to_pixel(s.world._corners(s.world.objects["red"]))
    assert any((real.min(0) - 25 < np.mean(o["px"], 0)).all() and (np.mean(o["px"], 0) < real.max(0) + 25).all() for o in red)
    with pytest.raises(SessionError, match="in the way"):
        s.confirm()
    assert "Picking" not in s.chat("yes") and s.state == "blocked"
    s.chat("theres nothing in the way")
    now = s.plan_data()
    assert s.state == "confirm" and "ignore" in s.message and now["ignored"] and now["id"] > first["id"]
    s.ignore(None, False)
    assert s.state == "blocked" and s.plan_data()["ignored"] == 0
    s.ignore([o["id"] for o in red], True)
    assert len(s.arm.log) == n
    s.cancel()
    assert s.state == "idle" and s.plan_data()["id"] == 0 and s.status()["experimental"]["plan"] == 0


def test_ignoring_the_red_marks_is_always_enough(s):
    block(s)
    # [cheesecake] Table full of marks: nowhere to put it but where it stood
    s.shot["look"].around += [{"label": "unknown object", "at": [x, y, -11.0], "size": [30, 30, 220], "part": 0, "px": [[0, 0], [9, 0], [9, 9], [0, 9]]} for x in range(180, 700, 60) for y in range(-520, 521, 60)]
    s.ignore([], True)
    assert s.state == "blocked"
    s.ignore(None, True)
    assert s.state == "confirm" and "where it stood" in s.message, s.message


def test_manual_control_ends_a_blocked_plan(s):
    block(s)
    s.home()
    assert s.state == "idle"
    with pytest.raises(SessionError, match="Nothing is planned"):
        s.ignore(None, True)


def test_old_blocked_picture_cannot_be_ignored(s):
    block(s)
    s.shot["at"] -= 1000
    with pytest.raises(SessionError, match="old"):
        s.ignore(None, True)
    assert s.state == "idle"


def test_plan_lists_every_move_along_the_real_path(s):
    s.pick("yellow box")
    assert wait(s, "confirm", "failed") == "confirm", s.message
    d, moves = s.plan_data(), s.target.poses["moves"]
    json.dumps(d)
    assert [m["text"] for m in d["moves"]] == [t for t, _, _ in moves]
    for m, (_, kind, to) in zip(d["moves"], moves):
        if kind in ("line", "joint") or to and kind == "grip":
            assert np.allclose(m["poses"][-1], to, atol=0.02)
    for a, b in zip(d["moves"], d["moves"][1:]):
        assert np.allclose(a["poses"][-1], b["poses"][0], atol=0.02)
    assert not d["blocked"] and all(o["state"] == "clear" for o in d["obstacles"])
    assert s.jpeg() is s.shot["jpg"]


def test_sliders_are_kept_and_stay_in_range(s):
    s.tune({"confidence": 9, "smallest": 100})
    again = {i["key"]: i for i in s.tune()["items"]}
    assert again["confidence"]["value"] == 0.6 and s.cfg["experimental"]["smallest"] == 100
    s.cfg["experimental"]["smallest"] = 60
    s._load_tune()
    assert s.cfg["experimental"]["smallest"] == 100
    with pytest.raises(SessionError, match="Unknown"):
        s.tune({"speed": 1})
    s.tune(reset=True)
    assert all(i["value"] == i["default"] for i in s.tune()["items"])
    s._tune_file().write_text("[broken")
    s._load_tune()


def test_palm_slider_plans_again_and_moves_nothing(s, monkeypatch):
    s.pick("yellow box")
    assert wait(s, "confirm", "failed") == "confirm", s.message
    n, first = len(s.arm.log), s.plan_data()
    assert abs(first["palm"] - s.cfg["experimental"]["gap"]) < 1.5 and "from the palm" in s.message
    d = s.tune({"gap": 10})
    now = s.plan_data()
    assert s.state == "confirm" and d["plan"] == now["id"] > first["id"] and abs(now["palm"] - 10) < 1.5
    assert now["moves"][2]["poses"][-1] != first["moves"][2]["poses"][-1] and len(s.arm.log) == n
    assert s.target.poses["moves"][2][2] == pytest.approx(now["moves"][2]["poses"][-1], abs=0.02)

    def refuse(*_):
        raise GraspError("The fingers would miss the item")

    # [cheesecake] A distance that cannot work leaves plan and slider as they were
    monkeypatch.setattr(s, "_plan", refuse)
    with pytest.raises(SessionError, match="Kept 10 mm"):
        s.tune({"gap": 20})
    assert s.state == "confirm" and s.plan_data()["id"] == now["id"] and s.cfg["experimental"]["gap"] == 10
    s.cfg["experimental"]["gap"] = 3
    s._load_tune()
    assert s.cfg["experimental"]["gap"] == 10
    s.cancel()
    s.tune({"gap": 4})
    assert s.state == "idle" and len(s.arm.log) == n


def test_preview_moves_nothing_and_shows_what_it_finds(s):
    n, s.item = len(s.arm.log), "yellow box"
    p = s.preview()
    assert {"yellow box", "green box"} & {i["label"] for i in p["items"]} and len(s.arm.log) == n and s.state == "idle"
    s.camera.read = lambda: pytest.fail("looked again")
    assert s.preview(again=True)["items"] == p["items"]
    with s._locate_lock, pytest.raises(Busy):
        s.preview(True)


def test_item_below_the_confidence_is_named_as_not_sure(s):
    find, sure = s.locator.find_all, 0.2
    s.locator.scored = lambda img, names, least=0.15: [(n, sure, b) for n, b in find(img, names) if sure >= least]
    s.cfg["locate"]["confidence"] = 0.25
    s.pick("yellow box")
    assert wait(s, "confirm", "blocked", "failed") == "confirm" and s.message.startswith("Not sure"), s.message
    s.cancel()
    s.cfg["locate"]["confidence"] = 0.4
    s.pick("yellow box")
    assert wait(s, "confirm", "blocked", "failed") == "failed" and "cannot see" in s.message


def test_old_picture_is_refused(s):
    s.pick("yellow box")
    wait(s, "confirm", "failed")
    s.shot["at"] -= 1000
    n = len(s.arm.log)
    with pytest.raises(SessionError, match="old"):
        s.confirm()
    assert s.state == "idle" and len(s.arm.log) == n


def test_empty_hand_backs_off(s):
    s.pick("yellow box")
    wait(s, "confirm", "failed")
    s.world.objects["yellow"]["pos"] = np.array([390.0, 190.0, 0.0])
    s.confirm()
    assert wait(s, "idle", "failed") == "failed"
    assert "no longer where it was" in s.message
    assert "Sliding onto" not in "\n".join(e["text"] for e in s.log)
    assert np.allclose(s.arm.state().pose, s.cfg["arm"]["home"], atol=2)


def plan_for(s, name, **experimental):
    s.cfg["experimental"].update(experimental)
    s.pick(f"{name} box")
    assert wait(s, "confirm", "failed") == "confirm", s.message


@pytest.mark.parametrize("name", ["yellow", "green"])
def test_it_keeps_holding_until_the_hand_is_opened(s, name):
    plan_for(s, name, hold=True)
    assert s.plan_data()["moves"][-1]["text"] == "Lifting"
    s.confirm()
    assert wait(s, "idle", "failed") == "idle", s.message
    assert s.message.startswith("Holding") and s.world.held[0] == name and s.world.objects[name]["pos"][2] > 100
    n = len(s.arm.log)
    for job in (lambda: s.pick("yellow box"), s.learn_camera, lambda: s.try_grip("large", 0.5)):
        with pytest.raises(SessionError, match="still holds"):
            job()
    assert len(s.arm.log) == n and s.world.held
    s.chat("open hand")
    assert s.holding is None and s.world.held is None


@pytest.mark.parametrize("name", ["yellow", "green"])
def test_an_item_that_was_nudged_is_still_picked(s, name):
    plan_for(s, name, hold=True)
    pos = s.world.objects[name]["pos"]
    before = s.world.view.to_robot(pos)[:2]
    pos += (9.0, 12.0, 0.0)
    after = s.world.view.to_robot(pos)[:2]
    moves = s.target.poses["moves"]
    at = moves[3][2] or moves[2][2]
    s.confirm()
    assert wait(s, "idle", "failed") == "idle", s.message
    assert s.world.held[0] == name
    # [cheesecake] The hand moved along by as much as the item, within 4 mm
    (x, y, _, j1), (ahead, left), (ahead0, left0) = s.arm.state().pose, frame(s.arm.state().pose[3]), frame(at[3])
    was, now = np.subtract(before, at[:2]), np.subtract(after, (x, y))
    assert np.allclose((was @ ahead0, was @ left0), (now @ ahead, now @ left), atol=4)


def test_an_unclear_low_look_does_not_end_the_pick(s, monkeypatch):
    plan_for(s, "green", hold=True)
    real = experimental.find_again
    # [cheesecake] Seen from above, not from below
    monkeypatch.setattr(experimental, "find_again", lambda *a: real(*a) if s.arm.state().pose[2] > 0 else None)
    s.confirm()
    assert wait(s, "idle", "failed") == "idle", s.message
    assert s.world.held[0] == "green" and "not clear to see" in "\n".join(e["text"] for e in s.log)


def test_a_miss_is_tried_once_more_from_new_pictures(s, monkeypatch):
    plan_for(s, "green", hold=True)
    real, tries = s._grip, []

    def grip(gen, preset, limit=None):
        tries.append(1)
        if len(tries) == 1:
            s.world.objects["green"]["pos"] += (8.0, 14.0, 0.0)
            return False
        return real(gen, preset, limit)

    monkeypatch.setattr(s, "_grip", grip)
    s.confirm()
    assert wait(s, "idle", "failed") == "idle", s.message
    assert len(tries) == 2 and s.world.held[0] == "green"


def test_two_misses_end_the_pick(s, monkeypatch):
    plan_for(s, "green", hold=True)
    tries = []
    monkeypatch.setattr(s, "_grip", lambda *a, **k: bool(tries.append(1)))
    s.confirm()
    assert wait(s, "idle", "failed") == "failed"
    assert "not holding" in s.message and len(tries) == 2 and s.holding is None
    assert np.allclose(s.arm.state().pose, s.cfg["arm"]["home"], atol=2)


def test_slow_beside_the_item_and_fast_on_free_ways(s, monkeypatch):
    plan_for(s, "green", hold=True)
    s.arm._speed, speeds, at = 40, [], []
    monkeypatch.setattr(s.arm, "_set_speed", speeds.append)
    real = s.arm._move
    monkeypatch.setattr(s.arm, "_move", lambda kind, pose: (at.append((speeds[-1], round(pose[2]))), real(kind, pose)))
    s.confirm()
    assert wait(s, "idle", "failed") == "idle", s.message
    low = at[1][1]
    # [cheesecake] Beside, down, slide, press, test lift, lift
    assert [v for v, _ in at] == [40, 40, 10, 10, 10, 40] and at[4][1] == low + 20 and speeds[-1] == 40


def test_a_finger_that_moves_under_load_is_not_blocked(s):
    large = next(p for p in s.presets() if p["name"] == "large")
    s.hand_dev = hand = MotorHand({0: 51, 2: 479, 3: 570})
    hand.motors = lambda: {"positions": list(hand.p), "currents": [900] * 6}
    assert s._grip(s._gen, large) is True
    assert hand.order == [1, 2, 3, 0] and hand.p == [51, 1000, 479, 570, 0, 0]


def test_wide_items_can_be_pinched_like_before(s):
    large = lambda: next(p for p in s.presets() if p["name"] == "large")
    plan_for(s, "green", hold=True)
    assert s.plan_data()["moves"][3]["text"].startswith("Pressing") and large()["wrap"]
    first = s.plan_data()["id"]
    s.tune({"grab": 0})
    assert s.state == "confirm" and s.plan_data()["id"] > first
    assert s.plan_data()["moves"][3]["text"] == "Gripping" and s.plan_data()["moves"][3]["fingers"][:2] == [0, 900]
    assert not large()["wrap"] and large()["pose"] == [0, 900, 100, 160, 0, 0]
    s.tune(reset=True)
    assert s.status()["experimental"]["grab"] is False
    s.confirm()
    with pytest.raises(Busy):
        s.tune({"grab": 1})
    assert wait(s, "idle", "failed") == "idle", s.message
    assert s.world.held[0] == "green" and s._wrapped is None


def test_without_the_hold_check_the_hand_never_opens_by_itself(s, monkeypatch):
    s.tune({"check_hold": 0})
    assert s.status()["experimental"]["check_hold"] is False
    plan_for(s, "green", hold=True)
    real, tries, opened = s._grip, [], []

    def grip(*a, **k):
        tries.append(real(*a, **k))
        monkeypatch.setattr(s, "_open_hand", lambda: opened.append(1))
        return False

    monkeypatch.setattr(s, "_grip", grip)
    monkeypatch.setattr(s, "_test_lift", lambda say: pytest.fail("tested the hold"))
    s.confirm()
    assert wait(s, "idle", "failed") == "idle", s.message
    assert len(tries) == 1 and not opened and s.holding and "hold check is off" in s.message


def test_a_can_is_measured_by_its_rim(s):
    s.world.objects["green"]["size"] = (53, 53, 135)
    img = s.world.read()
    x, y, _ = s.world.objects["green"]["pos"]
    px = s.world.view.to_pixel(s.world._corners(s.world.objects["green"]))
    can = fit_round(img, (*px.min(0).astype(int), *px.max(0).astype(int)), s.world.view, None, True)
    assert np.hypot(can.x - x, can.y - y) < 3 and abs(2 * can.r - 53) < 4 and abs(can.h - 135) < 12
    s.world.objects["green"]["pos"] += (15.0, 10.0, 0.0)
    hidden = np.zeros(img.shape[:2], np.uint8)
    hidden[:, : int(px[:, 0].min() + 12)] = 1
    again = find_again(s.world.read(), can, s.world.view, hidden, 45)
    assert np.hypot(again.x - x - 15, again.y - y - 10) < 4
    del s.world.objects["green"]
    assert find_again(s.world.read(), can, s.world.view, None, 45) is None


def test_real_arm_keeps_its_limit(s):
    s.cfg["arm"]["workspace"]["z"][0] = -60
    foot = np.array([[400.0, 0], [460, 0], [460, 60], [400, 60]])
    with pytest.raises(Exception, match="limit is -60"):
        plan_grasp([(foot, 155, 1.0)], -231, [], s.cfg["arm"]["home"], s.cfg, s.mount)


def test_picks_from_the_picture_alone(s):
    s.depth = None
    s.pick("green box")
    assert wait(s, "confirm", "failed") == "confirm", s.message
    real = s.world.view.to_robot(s.world.objects["green"]["pos"])
    assert abs(s.target.height - 150) < 30 and np.hypot(s.target.x - real[0], s.target.y - real[1]) < 8


def test_reach_follows_the_arm_limits(s):
    edge = np.array(s._reach())
    assert 360 < np.hypot(*edge.T).min() < np.hypot(*edge.T).max() < 600
    s.cfg["arm"]["workspace"]["z"][0] = -60
    assert s._reach() == []


def test_arm_on_the_map_ends_at_its_own_position():
    assert np.allclose(arm_points((300, 40, 60, 0))[-1], (300, 40, 60))


def test_cluttered_item_falls_back_to_its_box(s, monkeypatch):
    def fail(img, box):
        raise grasp.GraspError("no outline")

    monkeypatch.setattr(grasp, "object_mask", fail)
    s.pick("yellow box")
    assert wait(s, "confirm", "failed") == "confirm" or "takes 80 mm" in s.message or "mm tall" in s.message or "upright" in s.message


def test_stop_during_the_pick(s):
    s.arm.time_scale = 0.3
    s.pick("yellow box")
    wait(s, "confirm", "failed")
    s.confirm()
    time.sleep(0.4)
    s.stop()
    wait(s, "stopped")
    n = len(s.arm.log)
    time.sleep(0.5)
    assert len(s.arm.log) == n and s.state == "stopped"


def test_soft_grip_is_used_when_the_hand_can_feel(s):
    class Feeling:
        closed, stopped = 0.0, 0

        def __init__(self):
            self.p = [0, 400, 0, 0, 0, 0]

        def touch(self):
            return [{"force": 1.0 if self.p[j] > 400 else 0.0, "ok": True} for j in (0, 2, 3, 4, 5)]

        def positions(self):
            return list(self.p)

        def motors(self):
            return {"positions": list(self.p), "currents": [0] * 6}

        def _go(self, t, speed=None):
            self.p = list(t)

        def _wait_still(self):
            pass

        def stop(self):
            self.stopped += 1

    s.hand_dev = Feeling()
    medium = next(p for p in s.presets() if p["name"] == "medium")
    assert s._grip(s._gen, medium) is True
    p = s.hand_dev.p
    assert p[1] == 900 and p[4:] == [0, 0] and 400 <= p[2] < 500 and 400 <= p[3] < 500
    s.hand_dev = Feeling()
    with pytest.raises(Exception, match="[Ss]top"):
        s._grip(s._gen - 1, medium)
    assert s.hand_dev.stopped


class MotorHand:
    """Touch sensors broken. walls: joint to the place where the item stops it."""

    def __init__(self, walls):
        self.p, self.walls, self.order = [0] * 6, walls, []

    def touch(self):
        return [{"force": 9.0, "ok": False, "status": 4}] * 5

    def positions(self):
        return list(self.p)

    def motors(self):
        return {"positions": list(self.p), "currents": [600 if self.p[j] >= self.walls.get(j, 2000) else 60 for j in range(6)]}

    def _go(self, t, speed=None):
        for j, v in enumerate(t):
            v = min(v, self.walls.get(j, 1000))
            if v > self.p[j] and j not in self.order:
                self.order.append(j)
            self.p[j] = v

    def _wait_still(self):
        pass

    def stop(self):
        pass

    def holding(self):
        return True


def test_grip_goes_by_the_motors(s):
    medium = next(p for p in s.presets() if p["name"] == "medium")
    # [cheesecake] Thumb behind the item, index and middle, then the thumb closes in
    s.hand_dev = MotorHand({0: 200, 2: 480, 3: 500})
    assert s._grip(s._gen, medium) is True
    assert s.hand_dev.order == [1, 2, 3, 0] and s.hand_dev.p == [200, 900, 480, 500, 0, 0]
    assert set(s._last_grip.values()) == {"blocked"}
    # [cheesecake] A finger that meets something the thumb does not, only pushes it
    s.hand_dev = MotorHand({2: 430, 3: 430})
    assert s._grip(s._gen, medium) is False
    s.hand_dev = MotorHand({})
    assert s._grip(s._gen, medium) is False
    assert s.hand_dev.p[0] == 0 and max(s.hand_dev.p[2:4]) <= 550


def test_large_items_are_wrapped_and_not_pinched(s):
    large = next(p for p in s.presets() if p["name"] == "large")
    # [cheesecake] Q's own order and stops: thumb round it, index, middle, thumb last, all pushing past the can
    s.hand_dev = hand = MotorHand({0: 51, 1: 977, 2: 479, 3: 570})
    sent, go = [], hand._go
    hand._go = lambda t, speed=None: (sent.append(list(t)), go(t, speed))
    assert s._grip(s._gen, large) is True
    assert hand.order == [1, 2, 3, 0] and hand.p == [51, 977, 479, 570, 0, 0]
    # [cheesecake] The thumb never squeezes before both fingers have stopped
    assert sent[-1] == [1000, 1000, 1000, 1000, 0, 0]
    assert all(t[0] == 0 for t in sent if t[3] < 570)
    # [cheesecake] The can slips out, the joints go on
    assert s._wrapped.held()
    for p in ([51, 977, 699, 749, 0, 0], [380, 977, 520, 500, 0, 0]):
        hand.p = p
        assert not s._wrapped.held(), p
    # [cheesecake] Where the can stopped the fingers when the hand let go of it, 19:13 to 19:20
    for walls in ({2: 411, 3: 526}, {2: 409, 3: 549}, {2: 415, 3: 527}, {1: 800, 2: 411, 3: 526}):
        s.hand_dev = MotorHand({0: 50, **walls})
        assert s._grip(s._gen, large) is True, walls
    # [cheesecake] Empty: the thumb stays away from the closed fingers
    s.hand_dev = MotorHand({})
    assert s._grip(s._gen, large) is False and s.hand_dev.p[0] == 0
    # [cheesecake] A slow finger that is still on its way counts as nothing held
    s.hand_dev = slow = MotorHand({})
    go2 = slow._go
    slow._go = lambda t, speed=None: go2([t[0], t[1], *(min(v, p + 6) for v, p in zip(t[2:4], slow.p[2:4])), 0, 0])
    slow.motors = lambda: {"positions": list(slow.p), "currents": [600] * 6}
    assert s._grip(s._gen, large) is False
    # [cheesecake] The item jams the thumb before it is round
    s.hand_dev = MotorHand({1: 400})
    assert s._grip(s._gen, large) is False


def test_a_can_that_slips_in_the_test_lift_is_set_down(s, monkeypatch):
    s.goto(320, 0, -100, 0)
    low = s.arm.state().pose
    s._wrapped = type("G", (), {"held": lambda self: False})()
    s.arm.log.clear()
    assert s._test_lift(lambda step: None) is False
    assert s.arm.state().pose == pytest.approx(low, abs=0.1) and len(s.arm.log) == 2


def test_flange_puts_the_hand_spot_on_the_point():
    x, y, j1 = flange_at((430, -120), 130, 60)
    ahead, left = frame(j1)
    assert np.allclose(np.array([x, y]) + 130 * ahead + 60 * left, (430, -120))
    assert abs(degrees(atan2(y, x)) - j1) < 1e-6


def test_things_below_the_hand_do_not_block(s):
    parts = shapes(s.cfg, s.mount)
    box = [{"label": "a", "at": [450, 0, -150], "size": [50, 50, 80]}]
    assert in_the_way((300, 0, 50, 0), parts, box, 8) is None
    assert in_the_way((300, 0, -190, 0), parts, box, 8) == "a"


def test_low_grip_switch(s):
    # [cheesecake] The lowest grip folds the elbow most, so the item stands further out
    s.world.objects["yellow"]["pos"] += (0.0, 25.0, 0.0)
    s.z_limit = -60
    s._set_floor()
    s.pick("yellow box")
    assert wait(s, "confirm", "failed") == "failed" and "limit is -60" in s.message
    s.set_low(True)
    # [cheesecake] Suction cup 20 mm above the table, 1 mm for rounding
    assert s.cfg["arm"]["workspace"]["z"][0] == pytest.approx(-231 + 28 + 20 - 1, abs=0.1)
    with pytest.raises(Exception, match="below the table barrier"):
        s.arm.check((300, 0, -200, 0))
    s.pick("yellow box")
    assert wait(s, "confirm", "failed") == "confirm", s.message
    s.confirm()
    assert wait(s, "idle", "failed") == "idle", s.message
    s.arm._s.pose = (300, 0, -100, 0)
    with pytest.raises(SessionError, match="Raise it"):
        s.set_low(False)
    s.home()
    s.set_low(False)
    assert s.cfg["arm"]["workspace"]["z"][0] == -60 and s.status()["experimental"]["low"] is False


def test_nothing_goes_below_the_table_barrier(s):
    low = s.cfg["arm"]["barrier"]
    assert low == pytest.approx(-231 + 28 + 20 - 1, abs=0.1)
    s.goto(300, 0, low + 2, 0)
    with pytest.raises(Exception, match="table barrier"):
        s.step("z", -5)
    with pytest.raises(Exception, match="table barrier"):
        s.goto(320, 0, low - 1, 0)
    # [cheesecake] Both ends are above it, but the joints dip on the way
    s.goto(300, 0, low + 40, 0)
    s.goto(240, 0, low + 40, 0)
    s.goto(240, 0, low + 2, 0)
    with pytest.raises(Exception, match="dips"):
        s.goto(340, 0, low + 2, 0)
    # [cheesecake] An arm found below may only go up
    s.arm._s.pose = (300, 0, low - 10, 0)
    s.step("z", 3)
    with pytest.raises(Exception, match="table barrier"):
        s.step("x", 5)


def test_lowest_point_is_found_by_hand_and_kept(s):
    low = s.cfg["arm"]["barrier"]
    s.goto(300, 0, low + 1, 0)
    s.find_lowest(True)
    with pytest.raises(SessionError, match="5 mm at most"):
        s.step("z", -10)
    s.step("z", -5)
    with pytest.raises(Exception, match="table barrier"):
        s.goto(300, 0, low - 6, 0)
    s.set_barrier(True)
    assert s.cfg["arm"]["barrier"] == pytest.approx(low - 5, abs=0.2) and not s.lowering
    with pytest.raises(Exception, match="table barrier"):
        s.step("z", -5)
    assert type(s)._saved_barrier(s.cfg) == pytest.approx(low - 4, abs=0.2)
    # [cheesecake] As on the real arm, whose own limit is -60
    s.z_limit = -60
    s._set_floor()
    s.goto(300, 0, low, 0)
    s.set_low(True)
    s.set_low(False)
    s.set_barrier(False)
    assert s.cfg["arm"]["barrier"] == low and s.cfg["arm"]["workspace"]["z"][0] == -60
    s.home()
    s.find_lowest(True)
    s.stop()
    assert not s.lowering


def test_presets_record_choose_and_delete(s):
    names = lambda w: choose(s.presets(), w)["name"]
    assert [names(w) for w in (20, 40, 55, 95)] == ["small", "medium", "large", "large"]
    with pytest.raises(SessionError, match="still open"):
        s.record_preset("can", 50, 70)
    for joint, percent in ((1, 80), (0, 30), (2, 40), (3, 45), (5, 90)):
        s.finger(joint, percent, 20)
    s.record_preset("can", 50, 70)
    assert names(55) == "can" and names(75) == "large"
    assert next(p for p in s.presets() if p["name"] == "can")["pose"] == [300, 800, 400, 450, 0, 0]
    s.try_grip("can", 0.5)
    assert "nothing held" in s.message and s.fingers()["positions"][4:] == [0, 0]
    s.delete_preset("can")
    assert names(55) == "large"
    with pytest.raises(SessionError, match="own"):
        s.delete_preset("large")


def test_the_hand_buttons_use_the_grips_of_a_pick(s):
    sent, go = [], s.hand_dev._go
    s.hand_dev._go = lambda p, speed=None: (sent.append(list(p)), go(p, speed))
    s.close_hand("pinch")
    assert max(p[1] for p in sent) == 900 and s.holding is None
    # [cheesecake] Nothing in the hand: the thumb stays away from the fingers
    s.hand(0)
    s.close_hand("grab")
    assert sent[-1][1] == 1000 and sent[-1][0] == 0 and "nothing held" in s.message and s.holding is None
    # [cheesecake] With an item it holds, a second press only pushes harder
    s.hand(0)
    s.world.held = ("green", (0, 0, 0))
    s.chat("close the hand")
    assert s.fingers()["tighten"] and s.holding == "item" and s.status()["experimental"]["holding"] == "item"
    del sent[:]
    s.close_hand("grab")
    assert sent == [[1000, 1000, 1000, 1000, 0, 0]] and s.holding == "item"
    with pytest.raises(SessionError, match="still holds"):
        s.close_hand("pinch")
    s.hand(0)
    assert s.holding is None


def test_reset_keeps_the_barrier(s):
    s.set_barrier(True)
    floor = s.cfg["arm"]["barrier"]
    s.find_lowest(True)
    s.reset()
    assert not s.lowering and s.cfg["arm"]["barrier"] == floor and not s.arm.state().enabled


class EggHand(MotorHand):
    """Touch sensors work. Force grows with every step a finger is told to go past the egg."""

    def __init__(self, walls, stiff=0.05, deaf=()):
        super().__init__(walls)
        self.t, self.stiff, self.deaf, self.most = [0] * 6, stiff, deaf, 0

    def motors(self):
        return {"positions": list(self.p), "currents": [330] * 6}

    def touch(self):
        force = [max(0, self.t[j] - self.walls.get(j, 2000)) * self.stiff for j in (0, 2, 3, 4, 5)]
        self.most = max(self.most, *force)
        return [{"force": f, "ok": i not in self.deaf, "status": 4 if i in self.deaf else 0} for i, f in enumerate(force)]

    def _go(self, t, speed=None):
        self.t = list(t)
        super()._go(t, speed)


def egg_grip(s):
    return next(p for p in s.presets() if p["name"] == "egg")


@pytest.mark.parametrize("stiff", [0.01, 0.05, 0.15])
def test_an_egg_is_held_gently(s, stiff):
    s.hand_dev = hand = EggHand({0: 200, 2: 300, 3: 340}, stiff)
    assert s._grip(s._gen, egg_grip(s), limit=5) is True
    assert hand.order == [1, 2, 3, 0] and hand.p[4:] == [0, 0]
    # [cheesecake] The slider cannot raise the limit, and the palm grab's squeeze is not offered
    assert hand.most < 1.8 and s._wrapped is None
    hand.t = [0] * 6
    assert not s._gentle.held()


def test_an_egg_needs_the_touch_sensors(s):
    s.hand_dev = hand = EggHand({0: 200, 2: 300, 3: 340}, deaf=(0,))
    with pytest.raises(Exception, match="Touch sensor fault: Thumb"):
        s._grip(s._gen, egg_grip(s))
    assert max(hand.p[0], *hand.p[2:]) == 0
    # [cheesecake] Nothing there, or only fingers: not held, and the thumb stays off the closed fingers
    s.hand_dev = hand = EggHand({})
    assert s._grip(s._gen, egg_grip(s)) is False and hand.p[0] == 0
    s.hand_dev = EggHand({2: 300, 3: 340})
    assert s._grip(s._gen, egg_grip(s)) is False


def test_only_an_egg_gets_the_egg_grip(s):
    names = lambda w, item: choose(s.presets(), w, item)["name"]
    assert [names(w, "brown egg") for w in (30, 45, 60)] == ["egg"] * 3
    assert [names(45, n) for n in ("", "box", "egg carton")] == ["medium"] * 3
    with pytest.raises(SessionError, match="built in"):
        s.record_preset("egg", 30, 50)


def put_egg(s, bottom=135.0):
    old = s.world.objects.pop("green")
    s.world.objects["red"] = {**old, "pos": np.array([*old["pos"][:2], bottom]), "size": (44, 44, 50)}


def test_an_egg_on_a_holder_is_picked_and_never_dropped(s):
    put_egg(s)
    # [cheesecake] Even with the drop, the low grip and no hold check chosen
    s.cfg["experimental"].update(hold=False, check_hold=0, low=True)
    s.pick("red egg")
    assert wait(s, "confirm", "failed") == "confirm", s.message
    plan = s.plan_data()
    assert plan["grip"] == "egg" and plan["moves"][-1]["text"] == "Lifting" and "160 mm above the table" in s.message
    # [cheesecake] Fingertips at the middle of the egg
    wrist = plan["moves"][2]["poses"][-1][2] + s.mount["up"] - s.cfg["setup"]["table_z"]
    assert abs(wrist + 15 - 160) < 6
    s.confirm()
    assert wait(s, "idle", "failed") == "idle", s.message
    assert s.message.startswith("Holding: red egg.") and s.world.held[0] == "red" and s._gentle.held()


def test_an_egg_pick_stops_before_moving_without_sensors(s, monkeypatch):
    put_egg(s)
    s.pick("red egg")
    assert wait(s, "confirm", "failed") == "confirm", s.message
    real, n = s.hand_dev.touch, len(s.arm.log)
    monkeypatch.setattr(s.hand_dev, "touch", lambda: [{**t, "ok": i != 1} for i, t in enumerate(real())])
    s.confirm()
    assert wait(s, "idle", "failed") == "failed" and "Touch sensor fault: Index" in s.message
    assert len(s.arm.log) == n


def test_an_egg_too_low_or_not_an_egg_is_refused(s):
    s.tune({"egg_up": 125})
    s.cfg["experimental"].update(barrier=s.cfg["setup"]["table_z"] + 75)
    put_egg(s, 100.0)
    s.pick("red egg")
    assert wait(s, "confirm", "failed") == "failed" and "too low" in s.message, s.message
    s.world.objects["red"]["size"] = (90, 90, 50)
    s.pick("red egg")
    assert wait(s, "confirm", "failed") == "failed" and "not the size of an egg" in s.message, s.message
