import threading
import time

import pytest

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
