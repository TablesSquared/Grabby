import socket
import struct
import threading
import time

import pytest
from fake_mg400 import FakeMG400

from jamesarm.arm import ArmError, Stopped, make_arm
from jamesarm.arm_tcp import probe
from jamesarm.config import load

FAR = (300, 100, 80, 20)
MOTION = {"MovJ", "MovL"}


@pytest.fixture
def fake():
    f = FakeMG400().start()
    f.mm_per_s = 500
    yield f
    f.stop()


@pytest.fixture
def arm(fake, tmp_path):
    ports = dict(dashboard_port=fake.dashboard_port, motion_port=fake.motion_port)
    cfg = load(
        overrides={
            "data_dir": str(tmp_path),
            "arm": {"backend": "tcp", "ip": "127.0.0.1", "speed": 100, **ports},
        }
    )
    a = make_arm(cfg)
    a.connect()
    yield a
    a.close()


def move_in_thread(arm, pose=FAR):
    errors = []

    def run():
        try:
            arm.move_j(*pose)
        except ArmError as e:
            errors.append(e)

    t = threading.Thread(target=run)
    t.start()
    return t, errors


def wait_for(fake, mode):
    end = time.monotonic() + 2
    while time.monotonic() < end:
        with fake.lock:
            fake._update()
            if fake.mode == mode:
                return
        time.sleep(0.01)
    raise AssertionError(f"fake never reached mode {mode}")


def test_connect_only_reads(fake, arm):
    s = arm.state()
    assert s.connected and not s.enabled
    assert s.pose == (250, 0, 150, 0)
    assert set(fake.names()) <= {"RobotMode", "GetPose"}


def test_probe(fake):
    out = probe("127.0.0.1", port=fake.dashboard_port)
    assert out["mode"] == 4 and out["mode_name"] == "disabled"
    assert out["pose"] == (250, 0, 150, 0) and len(out["angles"]) == 4 and out["errors"] == []
    assert fake.names() == ["RobotMode", "GetPose", "GetAngle", "GetErrorID"]


def test_enable_and_move(fake, arm):
    arm.enable()
    assert arm.state().enabled
    assert "EnableRobot(0.500)" in [c for _, c in fake.commands]
    arm.move_j(*FAR)
    assert arm.state().pose == pytest.approx(FAR, abs=0.5)
    arm.move_l(250, 0, 150, 0)
    assert fake.names("motion") == ["MovJ", "MovL"]


def test_stop_during_move(fake, arm):
    arm.enable()
    fake.mm_per_s = 50
    t, errors = move_in_thread(arm)
    wait_for(fake, 7)
    started = time.monotonic()
    arm.stop()
    t.join(1)
    assert time.monotonic() - started < 0.5 and not t.is_alive()
    assert isinstance(errors[0], Stopped)
    assert "EmergencyStop" in fake.names("dashboard")
    with pytest.raises(Stopped):
        arm.move_j(*FAR)
    assert fake.names("motion") == ["MovJ"]

    arm.enable()
    names = fake.names("dashboard")
    last_clear = len(names) - 1 - names[::-1].index("ClearError")
    assert names[last_clear + 1] == "ResetRobot"
    fake.mm_per_s = 500
    arm.move_j(*FAR)


def test_error_during_move(fake, arm):
    arm.enable()
    fake.mm_per_s = 50
    t, errors = move_in_thread(arm)
    wait_for(fake, 7)
    fake.inject_error(17)
    t.join(2)
    assert "17" in str(errors[0]) and not isinstance(errors[0], Stopped)
    assert arm.state().error


def test_disabled_during_move(fake, arm):
    arm.enable()
    fake.mm_per_s = 50
    t, errors = move_in_thread(arm)
    wait_for(fake, 7)
    with fake.lock:
        fake._halt_motion()
        fake.mode = 4
    t.join(2)
    assert "disabled" in str(errors[0])


def test_move_timeout_stops(fake, arm):
    arm.enable()
    fake.mm_per_s = 10
    arm.move_timeout = 0.3
    with pytest.raises(ArmError, match="timed out"):
        arm.move_j(*FAR)
    assert "EmergencyStop" in fake.names()


def test_workspace_rejection_sends_nothing(fake, arm):
    arm.enable()
    with pytest.raises(ArmError, match="workspace"):
        arm.move_j(500, 0, 0, 0)
    assert fake.names("motion") == []


def test_split_replies(fake, arm):
    fake.chunk = 3
    arm.enable()
    arm.move_j(*FAR)
    assert arm.state().pose == pytest.approx(FAR, abs=0.5)


def test_emergency_stop_rejected(fake, arm):
    arm.enable()
    fake.reject["EmergencyStop"] = -1
    arm.stop()
    assert fake.names()[-3:] == ["EmergencyStop", "ResetRobot", "DisableRobot"]
    fake.reject.update(ResetRobot=-1, DisableRobot=-1)
    with pytest.raises(ArmError, match="STOP FAILED"):
        arm.stop()


def test_stop_on_broken_socket(fake, arm):
    arm.enable()
    fake.drop_connections()
    arm.stop()
    assert "EmergencyStop" in fake.names()


def test_connection_loss_during_move(fake, arm):
    arm.enable()
    fake.mm_per_s = 50
    t, errors = move_in_thread(arm)
    wait_for(fake, 7)
    fake.drop_connections()
    t.join(3)
    assert errors and not t.is_alive()
    assert "EmergencyStop" in fake.names()


def test_robot_gone(fake, arm):
    fake.stop()
    s = arm.state()
    assert not s.connected and s.error


def test_feedback_packet(fake):
    with socket.create_connection(("127.0.0.1", fake.feedback_port), 2) as s:
        data = b""
        while len(data) < 1440:
            data += s.recv(1440 - len(data))
    assert struct.unpack_from("<H", data, 0)[0] == 1440
    assert struct.unpack_from("<Q", data, 24)[0] == 4
    assert struct.unpack_from("<Q", data, 48)[0] == 0x123456789ABCDEF
    assert struct.unpack_from("<4d", data, 624) == (250, 0, 150, 0)
