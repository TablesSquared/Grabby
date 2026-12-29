import cv2
import numpy as np
import pytest

from jamesarm import calib
from jamesarm.grasp import GraspError, plan
from jamesarm.locate import ColorLocator, LocateAnything
from jamesarm.sim import SimWorld


def test_lens_calibration_recovers_the_camera(cfg):
    board = calib.charuco_board(cfg)
    flat = board.generateImage((900, 600))
    K = np.array([[1000, 0, 640], [0, 1000, 360], [0, 0, 1.0]])
    rng = np.random.default_rng(1)
    views = []
    w, h = 9 * 28, 6 * 28
    while len(views) < 16:
        R = cv2.Rodrigues(rng.uniform(-0.5, 0.5, 3))[0]
        t = np.array([rng.uniform(-90, 90), rng.uniform(-50, 50), rng.uniform(330, 480)])
        c = np.array([[0, 0, 0], [w, 0, 0], [w, h, 0], [0, h, 0.0]]) - [w / 2, h / 2, 0]
        px = (c @ R.T + t) @ K.T
        M = cv2.getPerspectiveTransform(np.float32([[0, 0], [900, 0], [900, 600], [0, 600]]), np.float32(px[:, :2] / px[:, 2:]))
        found = calib.find_charuco(cv2.warpPerspective(flat, M, (1280, 720), borderValue=200), cfg)
        if found:
            views.append(found)
    lens = calib.calibrate_lens(views, (1280, 720), cfg)
    assert lens["rms"] < 0.5
    assert abs(lens["K"][0][0] - 1000) < 15
    with pytest.raises(calib.CalibError, match="at least 15"):
        calib.calibrate_lens(views[:5], (1280, 720), cfg)


def test_table_calibration_matches_the_real_camera(cfg):
    w = SimWorld(cfg)
    t = calib.calibrate_table(w.read(), w.lens, cfg)
    v = calib.View(w.lens, t)
    assert t["error_mm"] < 1
    assert np.linalg.norm(v.cam - w.view.cam) < 6
    p = w.view.to_pixel([[150, 90, 50]])[0]
    assert np.linalg.norm(v.to_table(p, 50)[:2] - [150, 90]) < 1.5


def test_mirrored_marker_layout_is_refused(cfg):
    img = SimWorld(cfg).read()
    lens = SimWorld(cfg).lens
    cfg["table"]["markers"] = {0: [0, 200], 1: [400, 200], 2: [400, 0], 3: [0, 0]}
    with pytest.raises(calib.CalibError):
        calib.calibrate_table(img, lens, cfg)


def test_robot_fit_and_its_checks(cfg):
    w = SimWorld(cfg)
    layout = calib.marker_layout(cfg)
    rng = np.random.default_rng(2)
    touched = {str(i): (w.view.to_robot(p) + rng.normal(0, 0.5, 3)).tolist() for i, p in layout.items()}
    r = calib.calibrate_robot(touched, cfg)
    assert r["error_mm"] < 2
    assert np.linalg.norm(np.array(r["R"]) @ [200, 100, 0] + r["t"] - w.view.to_robot([200, 100, 0])) < 1.5
    touched["2"], touched["3"] = touched["3"], touched["2"]
    with pytest.raises(calib.CalibError):
        calib.calibrate_robot(touched, cfg)


@pytest.mark.parametrize("name", ["red", "blue", "green"])
def test_plan_finds_position_height_and_width(cfg, name):
    w = SimWorld(cfg)
    img = w.read()
    t = plan(img, ColorLocator().find(img, name), w.depth(), w.view, cfg, name)
    o = w.objects[name]
    real = w.view.to_robot([*o["pos"][:2], o["size"][2]])
    assert np.hypot(t.x - real[0], t.y - real[1]) < 4
    assert abs(t.height - o["size"][2]) < 6
    assert abs(t.width - min(o["size"][:2])) < 5
    narrow = o["yaw"] + (0 if o["size"][0] <= o["size"][1] else 90) - 90
    if o["size"][0] != o["size"][1]:
        assert abs((t.yaw - narrow + 90) % 180 - 90) < 5


def test_scan_reads_every_box_of_the_model_answer(cfg):
    m, asked = LocateAnything(cfg), []
    answer = "<ref>cat</ref><box><8><112><494><988></box><box><539><52><998><775></box><ref>remote control</ref><box><62><152><273><244></box><ref>bottle</ref><box>None</box>"
    m.ask = lambda img, items, tokens: asked.append(items) or (answer if "cat" in items else "<ref>pen</ref><box>None</box>")
    found = m.find_all(np.zeros((480, 640, 3), np.uint8), ["cat", "remote control", "bottle", "a", "b", "pen"])
    assert [f[0] for f in found] == ["cat", "cat", "remote control"] and found[0][1] == (5, 53, 316, 474)
    assert [len(a) for a in asked] == [5, 1]


def test_too_wide_is_refused(cfg):
    cfg["hand"]["max_width"] = 25
    w = SimWorld(cfg)
    img = w.read()
    with pytest.raises(GraspError, match="opens to"):
        plan(img, ColorLocator().find(img, "red"), w.depth(), w.view, cfg, "red")
