import threading
import time

import numpy as np
import pytest

from jamesarm import calib
from jamesarm.session import Session, SessionError
from jamesarm.words import parse


def wait(s, *states, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        if s.state in states and not s._job.locked():
            return s.state
        time.sleep(0.01)
    raise AssertionError(f"stuck in {s.state}: {s.message}")


@pytest.fixture
def s(cfg):
    s = Session(cfg)
    s.arm.time_scale = 0.02
    yield s
    s.close()


@pytest.mark.parametrize("name", ["red", "blue", "green"])
def test_pick_each_object_into_the_bin(s, name):
    s.enable()
    s.command(f"pick up the {name} block")
    assert wait(s, "confirm", "failed") == "confirm", s.message
    before = len(s.arm.log)
    time.sleep(0.05)
    assert len(s.arm.log) == before
    s.confirm()
    assert wait(s, "idle", "failed") == "idle", s.message
    assert "Done" in s.message
    p = s.world.view.to_robot(s.world.objects[name]["pos"])
    assert abs(p[0] - 200) < 15 and abs(p[1] + 260) < 15


def test_nothing_moves_until_enabled(s):
    with pytest.raises(SessionError, match="Enable"):
        s.command("pick up the red block")
    assert s.arm.log == []


def test_scan_lists_items_without_moving(s):
    at = s.arm.state().pose
    s.scan(["Red box", " ", "red box", "blue box", "banana"])
    assert [i["label"] for i in s.status()["found"]["items"]] == ["red box", "blue box"]
    assert s.arm.state().pose == at
    with pytest.raises(SessionError):
        s.scan([" "])


def test_scan_coordinates_match_the_simulated_object(s):
    s.scan(["red box"])
    f = s.found
    x, y, _ = s.world.view.to_robot(s.world.objects["red"]["pos"])
    assert f["frame"] == "robot" and not f["place_error"]
    assert np.hypot(f["items"][0]["at"][0] - x, f["items"][0]["at"][1] - y) < 15


def test_scan_without_calibration_gives_camera_coordinates(s, monkeypatch):
    s.calib = {}
    def no_markers(img, cfg):
        raise calib.CalibError("no markers")

    monkeypatch.setattr(calib, "rough_calibration", no_markers)
    s.scan(["red box"])
    item = s.found["items"][0]
    x1, _, x2, _ = item["box"]
    assert s.found["frame"] == "camera"
    assert 550 < item["at"][2] < 800
    assert (item["at"][0] > 0) == ((x1 + x2) / 2 > 640)


def test_markers_alone_map_items_roughly(s):
    s.calib = {}
    ox, oy = s.cfg["setup"]["origin"]
    s.scan(["red box"])
    f = s.found
    x, y, _ = s.world.objects["red"]["pos"]
    assert f["frame"] == "robot" and f["rough"]
    assert np.hypot(f["items"][0]["at"][0] - (ox + y), f["items"][0]["at"][1] - (oy - x)) < 25
    with pytest.raises(SessionError, match="Calibrate"):
        s.pick("red box")


def test_ids_stay_with_their_objects(s):
    s.scan(["red box", "blue box"])
    first = {i["label"]: i["id"] for i in s.found["items"]}
    s.scan(["blue box", "red box", "green box"])
    again = {i["label"]: i["id"] for i in s.found["items"]}
    assert again["red box"] == first["red box"] and again["blue box"] == first["blue box"]
    assert again["green box"] not in first.values()


def test_scan_does_not_hold_up_the_arm(s):
    s.enable()
    with s._locate_lock:
        s.step("x", 5)
        with pytest.raises(SessionError, match="Already"):
            s.scan(["red box"])


def says(s, *answer):
    asked = []
    s.agent.ask = lambda text, history, situation: asked.append(text) or answer
    return asked


def test_chat_runs_plain_commands_without_the_model(s):
    asked = says(s, "none", "", "")
    s.enable()
    s.chat("pick up the red block")
    assert wait(s, "confirm", "failed") == "confirm"
    assert "Pick it up?" in s.chat_log[-1]["text"] and not asked
    s.chat("stop")
    assert s.state == "stopped" and not asked


def test_chat_free_speech_uses_the_model(s):
    asked = says(s, "pick", "red block", "")
    s.enable()
    s.chat("get me something red")
    assert asked and wait(s, "confirm", "failed") == "confirm"
    says(s, "look", "blue box", "")
    assert s.chat("is the blue box still there?") == "I can see: blue box"
    says(s, "none", "", "Hello")
    assert s.chat("hi there") == "Hello"
    assert s.state == "confirm"


def test_home_from_far_out_and_low(s):
    s.enable()
    s.goto(287.8, 275.7, 15, 0)
    s.home()
    assert s.arm.state().pose == tuple(s.cfg["arm"]["home"])


@pytest.mark.parametrize("x, y, z", [(208.3, 74.1, 5), (184, 66, 5), (196, -25, -40), (208.3, 74.1, 100)])
def test_home_from_close_to_the_base_and_low(s, x, y, z):
    s.enable()
    s.cfg["arm"]["workspace"]["z"][0] = -160
    s.arm._s.pose = (x, y, z, 20.0)
    lines, move = [], s.arm._move
    s.arm._move = lambda kind, pose: (lines.append((kind, pose)), move(kind, pose))
    s.home()
    assert s.arm.state().pose == tuple(s.cfg["arm"]["home"])
    # [cheesecake] Straight up comes first, then out, and never down
    first = lines[0][1]
    assert first[:2] == (x, y) and first[2] > z
    up = [pose[2] for kind, pose in lines if kind == "MovL"]
    assert up == sorted(up) and up[-1] == s.cfg["pick"]["travel_z"]


def test_stop_beats_a_slow_model(s):
    s.enable()

    def slow(*a):
        s.stop()
        return "pick", "red block", ""

    s.agent.ask = slow
    assert s.chat("get me something red") == "Stopped"
    assert s.state == "stopped" and s.arm.log == []


def test_chat_says_when_the_model_is_missing(s):
    s.agent.cfg = {**s.agent.cfg, "url": "http://127.0.0.1:9"}
    assert "Ollama" in s.chat("how are you")


def test_scan_keeps_boxes_when_depth_fails(s):
    def broken(img):
        raise RuntimeError("no model")

    s.depth = broken
    s.scan(["red box"])
    assert s.found["items"][0]["box"] and s.found["items"][0]["at"] is None
    assert "no model" in s.found["place_error"]


def test_depth_picture(s):
    data, near, far = s.depth_jpeg()
    assert data[:2] == b"\xff\xd8" and 0 < near < far
    with s._depth_lock, pytest.raises(SessionError, match="busy"):
        s.depth_jpeg()


def test_real_sideways_hand_does_not_pick_yet(s):
    s.cfg["arm"]["backend"], s.cfg["hand"]["backend"] = "tcp", "brainco"
    with pytest.raises(SessionError, match="sideways"):
        s.pick("red box")


def test_missing_object(s):
    s.enable()
    s.command("grab the banana")
    assert wait(s, "failed") and "cannot see" in s.message


def test_stop_during_pick_and_resume(s):
    s.arm.time_scale = 1
    s.enable()
    s.command("pick up the red block")
    wait(s, "confirm")
    s.confirm()
    time.sleep(0.4)
    t = time.time()
    s.command("stop")
    assert time.time() - t < 0.1
    wait(s, "stopped")
    n = len(s.arm.log)
    time.sleep(0.2)
    assert len(s.arm.log) == n
    for call in (lambda: s.step("z", 5), s.home, lambda: s.command("pick up the red block"), s.confirm):
        with pytest.raises(Exception):
            call()
    s.enable()
    s.arm.time_scale = 0.02
    s.home()
    assert s.state == "idle"


def test_stop_while_looking_never_asks_to_confirm(s):
    go = threading.Event()
    find = s.locator.find
    s.locator.find = lambda *a: (go.wait(5), find(*a))[1]
    s.enable()
    s.command("pick up the red block")
    time.sleep(0.1)
    s.stop()
    go.set()
    wait(s, "stopped")
    assert s.target is None


def test_empty_grip_is_reported(s):
    s.enable()
    s.command("pick up the red block")
    wait(s, "confirm")
    s.world.objects["red"]["pos"][0] += 60
    s.confirm()
    wait(s, "failed")
    assert "not holding" in s.message


def test_moved_marker_blocks_the_pick(s):
    s.enable()
    s.calib["table"]["tvec"][0] += 15
    s.command("pick up the red block")
    wait(s, "failed")
    assert "Redo the table" in s.message


def test_manual_move_limits(s):
    s.enable()
    s.step("z", 10)
    with pytest.raises(Exception, match="workspace"):
        s.goto(900, 0, 100, 0)
    with pytest.raises(SessionError, match="limited"):
        s.command("move up 80")


@pytest.mark.parametrize(
    "text,want",
    [
        ("Pick up the red cup, please.", ("pick", "red cup")),
        ("Can you grab me a screwdriver?", ("pick", "screwdriver")),
        ("get the blue-handled scissors", ("pick", "blue-handled scissors")),
        ("Stop!", ("stop", None)),
        ("don't pick up the cup", ("cancel", None)),
        ("Don’t pick up the cup", ("cancel", None)),
        ("yes", ("confirm", None)),
        ("yes but the other one", ("unknown", None)),
        ("open your hand", ("hand", 0.0)),
        ("close the hand", ("hand", 1.0)),
        ("move down 15 mm", ("step", ("z", -15.0))),
        ("move x -20", ("step", ("x", -20.0))),
        ("go home", ("home", None)),
        ("pick up", ("unknown", None)),
        ("what a nice day", ("unknown", None)),
    ],
)
def test_words(text, want):
    assert parse(text) == want


def test_run_is_written_to_a_text_file(s, cfg):
    s.chat("open hand")
    s.locator.find = lambda img, item: None
    s.enable()
    s.pick("red cube")
    wait(s, "failed")
    files = list((s.log_file.parent).glob("*.txt"))
    text = files[0].read_text(encoding="utf-8")
    assert len(files) == 1 and "arm sim" in text and "Chat, you: open hand" in text
    assert "ERROR  I cannot see: red cube" in text and "Traceback" in text


def test_unwritable_log_changes_nothing(cfg, tmp_path):
    (tmp_path / "taken").write_text("")
    cfg["log_dir"] = str(tmp_path / "taken")
    s = Session(cfg)
    s.enable()
    assert s.log[-1]["text"] == "Arm enabled"
    s.close()


def test_reset_ends_a_pick_and_needs_enable(s):
    s.enable()
    s.command("pick up the red block")
    assert wait(s, "confirm", "failed") == "confirm", s.message
    s.arm.time_scale = 1
    s.confirm()
    s.reset()
    a = s.arm.state()
    assert s.state == "idle" and s.target is None and a.stopped and not a.enabled
    assert "press Enable" in s.message and not s._job.locked()
    s.enable()
    s.arm.time_scale = 0.02
    s.home()


def test_reset_failure_is_shown(s, monkeypatch):
    def fail():
        raise RuntimeError("still in error")

    monkeypatch.setattr(s.arm, "_reset", fail)
    with pytest.raises(RuntimeError):
        s.reset()
    assert s.state == "failed" and "still in error" in s.message
