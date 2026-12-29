import sys
import time
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from jamesarm import config
from jamesarm.arm import SimArm
from jamesarm.bench import Bench, create_bench
from jamesarm.hand import BrainCoHand
from jamesarm.kinematics import fk


class FakeRevo2:
    def __init__(self):
        self.pos, self.sent, self.dead = [399, 399, 0, 0, 0, 0], [], False
        # [cheesecake] Pretend item: joint: (position where it touches, newtons per position step)
        self.item, self.wall, self.fault, self.peak = {}, {}, set(), 0

    async def get_device_info(self, id):
        return SimpleNamespace(hardware_type="Revo2Touch")

    async def get_finger_positions(self, id):
        return self.pos

    async def get_motor_status(self, id):
        if self.dead:
            raise RuntimeError("timeout")
        return SimpleNamespace(positions=self.pos, currents=[10] * 6, states=["Idle"] * 6)

    async def set_finger_positions_and_speeds(self, id, positions, speeds):
        self.sent.append((positions, speeds))
        self.pos = [min(p, self.wall.get(j, 1000)) for j, p in enumerate(positions)]
        self.peak = max([self.peak, *map(self.force, (0, 2, 3, 4, 5))])

    def force(self, j):
        at, k = self.item.get(j, (1000, 0))
        return max(0, self.pos[j] - at) * k

    async def touch_sensor_calibrate(self, id, bits):
        self.fault = set()

    async def get_touch_sensor_status(self, id):
        if self.dead:
            raise RuntimeError("timeout")
        return [
            SimpleNamespace(normal_force1=round(100 * self.force(j)), tangential_force1=0, self_proximity1=0, status=0x9300 + 4 * (j in self.fault))
            for j in (0, 2, 3, 4, 5)
        ]


def make(cfg):
    fake = FakeRevo2()
    return Bench(cfg, make_arm=SimArm, make_hand=lambda c: BrainCoHand(c, fake)), fake


@pytest.fixture
def b(cfg):
    bench, fake = make(cfg)
    bench.arm.time_scale = 0.02
    client = TestClient(create_bench(bench), base_url="http://127.0.0.1:8421", headers={"X-JamesArm": "1"})
    post = lambda path, **body: client.post(f"/api/{path}", json=body)
    return SimpleNamespace(bench=bench, bench_client=client, fake=fake, post=post, status=lambda: client.get("/api/status").json())


def test_nothing_moves_until_enabled(b):
    s = b.status()
    assert s["hand"]["connected"] and s["arm"]["connected"]
    assert b.post("joint", joint=2, percent=20, speed=15).status_code == 400
    assert b.post("step", axis="z", amount=5).status_code == 400
    assert b.fake.sent == [] and b.bench.arm.log == []


def test_one_joint_leaves_the_others(b):
    b.post("hand_enable")
    assert b.post("joint", joint=2, percent=20, speed=15).status_code == 200
    assert b.fake.sent == [([399, 399, 200, 0, 0, 0], [150] * 6)]
    b.post("preset", name="close", speed=15)
    assert b.fake.pos == [399, 399, 1000, 1000, 1000, 1000]


def test_3d_view_files_and_joints(b):
    get = b.bench_client.get
    assert get("/static/robot3d.js").headers["content-type"].startswith("text/javascript")
    assert get("/static/model/robot.glb").content[:4] == b"glTF"
    arm = b.status()["arm"]
    assert fk(*arm["joints"]) == pytest.approx(arm["pose"], abs=0.01)


def test_hand_mount_is_saved(b, cfg):
    new = {"forward": 40, "side": 2, "up": 55, "tilt": 7, "turn": 0, "roll": 0}
    assert b.status()["mount"] == cfg["hand"]["mount"]
    assert b.post("mount", **new).status_code == 200 and b.status()["mount"] == new
    assert make(cfg)[0].mount == new
    assert b.post("mount", **{**new, "forward": 500}).status_code == 400 and b.status()["mount"] == new


def test_stop_locks_both(b):
    b.post("hand_enable"), b.post("arm_enable")
    assert b.post("step", axis="z", amount=5).status_code == 200
    assert b.post("stop").status_code == 200
    n = len(b.fake.sent)
    assert b.post("joint", joint=2, percent=50, speed=15).status_code == 400
    assert b.post("step", axis="z", amount=5).status_code == 400
    assert len(b.fake.sent) == n and b.status()["arm"]["stopped"]


def test_limits(b):
    b.post("hand_enable"), b.post("arm_enable")
    assert b.post("step", axis="z", amount=50).status_code == 400
    assert b.post("set_speed", percent=80).status_code == 400
    assert b.post("joint", joint=6, percent=5, speed=5).status_code == 400


def test_lost_hand_turns_off_and_reconnects(b):
    b.post("hand_enable")
    b.fake.dead = True
    s = b.status()["hand"]
    assert not s["connected"] and not s["enabled"] and "did not answer" in s["error"]
    b.fake.dead = False
    b.post("connect_hand")
    assert b.status()["hand"]["connected"]


def soft(fake, k=0.01):
    fake.pos = [0, 399, 0, 0, 0, 0]
    fake.item = {j: (at, k) for j, at in {0: 300, 2: 400, 3: 450, 4: 450, 5: 380}.items()}


def wait(b, until, s=8):
    end = time.monotonic() + s
    while time.monotonic() < end:
        h = b.status()["hand"]
        if until(h):
            return h
        time.sleep(0.02)
    raise AssertionError(h)


def test_grip_stops_each_finger_at_the_limit(b):
    soft(b.fake)
    b.post("hand_enable")
    assert b.post("grip", limit=0.5).status_code == 200
    h = wait(b, lambda h: not h["gripping"])
    assert set(h["grip"].values()) == {"touching"} and len(h["grip"]) == 5
    assert all(0.5 <= t["force"] <= 0.75 for t in h["touch"]) and b.fake.peak <= 0.75
    assert b.fake.pos[1] == 399
    b.post("preset", name="open", speed=15)
    assert b.fake.pos[0] == b.fake.pos[2] == 0


def test_grip_refuses_without_good_sensors(b):
    soft(b.fake)
    b.post("hand_enable")
    b.fake.fault = {4}
    r = b.post("grip", limit=0.5)
    assert r.status_code == 400 and "Ring" in r.json()["error"] and b.fake.sent == []
    # [cheesecake] High byte of the status only counts up
    b.fake.fault, b.fake.pos[2] = set(), 500
    assert "Already pressed" in b.post("grip", limit=0.5).json()["error"] and b.fake.sent == []


def test_zero_sensors_unlocks_the_grip_only_with_an_open_hand(b, monkeypatch):
    monkeypatch.setattr("jamesarm.bench.ZERO_S", 0.5)
    b.fake.fault, b.fake.pos = {0}, [0, 399, 500, 0, 0, 0]
    assert "Open the hand" in b.post("zero_touch").json()["error"] and b.fake.fault
    b.fake.pos = [0, 399, 0, 0, 0, 0]
    assert b.post("zero_touch").status_code == 200
    assert all(t["ok"] for t in b.status()["hand"]["touch"]) and b.fake.sent == []
    b.post("hand_enable")
    assert "still zeroing" in b.post("grip", limit=0.5).json()["error"]
    wait(b, lambda h: not h["zeroing"])
    assert b.post("grip", limit=0.5).status_code == 200


@pytest.mark.parametrize("what", ["fault", "dead", "stop", "joint"])
def test_grip_ends_when_interrupted(b, what):
    soft(b.fake)
    b.post("hand_enable")
    b.post("grip", limit=0.5)
    wait(b, lambda h: h["positions"][2] > 100)
    if what == "fault":
        b.fake.fault = {0}
    elif what == "dead":
        b.fake.dead = True
    elif what == "stop":
        assert b.post("stop").status_code == 200
    else:
        b.post("joint", joint=5, percent=5, speed=15)
    h = wait(b, lambda h: not h["gripping"])
    at = b.fake.pos[2]
    time.sleep(0.2)
    assert b.fake.pos[2] == at < 400 and h["enabled"] == (what == "joint")


def test_grip_stops_on_contact_away_from_the_fingertip(b):
    b.fake.wall = {j: 500 for j in (0, 2, 3, 4, 5)}
    b.post("hand_enable")
    b.post("grip", limit=0.5)
    assert set(wait(b, lambda h: not h["gripping"])["grip"].values()) == {"blocked"}
    assert max(p[2] for p, _ in b.fake.sent) <= 530


def test_empty_grip_closes_fully(b):
    b.post("hand_enable")
    b.post("grip", limit=0.5)
    assert set(wait(b, lambda h: not h["gripping"])["grip"].values()) == {"closed"}


if __name__ == "__main__":
    # [cheesecake] Test page with a pretend hand and arm: python tests/test_bench.py 8422
    import uvicorn

    bench, fake = make(config.load())
    soft(fake)
    uvicorn.run(create_bench(bench), host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
