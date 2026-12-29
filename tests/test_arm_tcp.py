import json
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fake_mg400 import FakeMG400

from jamesarm.arm import ArmError, Stopped, make_arm
from jamesarm.arm_tcp import LinkError, probe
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
    assert "EnableRobot()" in [c for _, c in fake.commands]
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


def test_status_is_quick_while_the_arm_is_away(fake, arm):
    ask, away = arm._dash.request, [True]

    def slow(cmd, guard=None):
        if away[0]:
            time.sleep(0.5)
            raise LinkError(f"{cmd}: timed out")
        return ask(cmd, guard)

    arm._dash.request = slow
    arm.state(), arm.state()
    start = time.monotonic()
    for _ in range(5):
        a = arm.state()
        assert not a.connected and "timed out" in a.error
    assert time.monotonic() - start < 0.3
    away[0] = False
    end = time.monotonic() + 5
    while not arm.state().connected and time.monotonic() < end:
        time.sleep(0.05)
    assert arm.state().connected


def test_feedback_packet(fake):
    with socket.create_connection(("127.0.0.1", fake.feedback_port), 2) as s:
        data = b""
        while len(data) < 1440:
            data += s.recv(1440 - len(data))
    assert struct.unpack_from("<H", data, 0)[0] == 1440
    assert struct.unpack_from("<Q", data, 24)[0] == 4
    assert struct.unpack_from("<Q", data, 48)[0] == 0x123456789ABCDEF
    assert struct.unpack_from("<4d", data, 624) == (250, 0, 150, 0)


@pytest.fixture
def settings(fake, arm, monkeypatch):
    """The arm's settings port. Refuses commands until TCP/IP mode is asked for."""
    asked = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            asked.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])) or "null")))
            if self.path == "/interface/resetCollision" and not getattr(fake, "stuck", False):
                fake.errors = [17]
            if asked[-1][1] == {"mode": "tcp"} and not getattr(fake, "stuck", False):
                fake.reject.clear()
            self.send_response(200)
            self.end_headers()

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr("jamesarm.arm_tcp.MODE_WAIT", 0.0)
    monkeypatch.setattr("jamesarm.arm_tcp.MODE_TRIES", 3)
    arm.cfg["settings_port"] = server.server_port
    fake.reject.update(GetPose=-1, ClearError=-1)
    yield asked
    server.shutdown()
    server.server_close()


def test_turns_tcp_mode_on(fake, arm, settings):
    before = len(fake._clients)
    assert "Switching" in arm.state().error
    assert settings == [("/settings/function/remoteControl", {"mode": "tcp"})]
    # [cheesecake] The mode counts for new connections
    assert arm.state().connected and len(fake._clients) > before
    assert set(fake.names()) <= {"RobotMode", "GetPose"}
    arm.enable()


def test_gives_up_when_the_mode_does_not_help(fake, arm, settings):
    fake.stuck = True
    for _ in range(6):
        s = arm.state()
    assert len(settings) == 3 and not s.connected and "refuses commands" in s.error


def test_mode_is_left_alone_with_the_motors_on(fake, arm, settings):
    fake.mode = 5
    assert "code -1" in arm.state().error and settings == []


def test_waits_while_the_arm_starts(fake, arm, settings):
    port, arm.cfg["settings_port"] = arm.cfg["settings_port"], 1
    for _ in range(4):
        assert "Switching" in arm.state().error
    arm.cfg["settings_port"] = port
    arm.state()
    assert arm.state().connected


def test_enable_survives_a_dropped_line(fake, arm, monkeypatch):
    real, drops = arm._dash.request, [2]

    def request(cmd, guard=None, wait=None):
        if cmd == "RobotMode()" and drops[0]:
            drops[0] -= 1
            fake.drop_connections()
        return real(cmd, guard, wait)

    monkeypatch.setattr(arm._dash, "request", request)
    arm.enable()
    assert drops == [0] and arm.state().enabled


def test_failed_enable_switches_the_motors_off(fake, arm, monkeypatch):
    monkeypatch.setattr("jamesarm.arm_tcp.ENABLE_TIMEOUT", 0.3)
    monkeypatch.setattr("jamesarm.arm_tcp._mode", lambda link: 4)
    with pytest.raises(ArmError, match="mode 4. Motors switched off"):
        arm.enable()
    assert fake.names()[-1] == "DisableRobot"


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr("jamesarm.arm_tcp.RESET_WAIT", 0.2)


def test_reset_clears_an_error_and_leaves_the_motors_off(fake, arm, quick):
    arm.enable()
    fake.inject_error()
    arm.reset()
    s = arm.state()
    assert s.connected and not s.enabled and not s.error and s.stopped
    assert fake.names().count("EnableRobot") == 1
    with pytest.raises(Stopped):
        arm.move_j(*FAR)
    arm.enable()
    arm.move_j(*FAR)


def test_reset_after_stop_and_dropped_lines(fake, arm, quick):
    arm.enable()
    arm.stop()
    fake.drop_connections()
    arm.reset()
    assert fake.mode == 4 and arm.state().connected and not arm._estopped
    arm.enable()
    assert arm.state().enabled


def test_reset_ends_a_move(fake, arm, quick):
    arm.enable()
    fake.mm_per_s = 20
    t, errors = move_in_thread(arm)
    wait_for(fake, 7)
    arm.reset()
    t.join(5)
    assert not t.is_alive() and isinstance(errors[0], Stopped) and fake.mode == 4


def test_reset_switches_the_mode_off_and_on(fake, arm, settings, quick):
    fake.reject.update(GetPose=-1, ClearError=-1, DisableRobot=-1, ResetRobot=-1)
    arm.reset()
    assert [body["mode"] for _, body in settings] == ["tp", "tcp"] and arm.state().connected


def test_reset_says_when_the_mode_does_not_help(fake, arm, settings, quick):
    fake.stuck = True
    fake.reject.update(GetPose=-1)
    with pytest.raises(ArmError, match="2.8.7"):
        arm.reset()


def test_reset_says_when_the_error_or_motors_stay(fake, arm, quick):
    fake.inject_error()
    fake.reject.update(ClearError=1)
    with pytest.raises(ArmError, match="17.*emergency stop"):
        arm.reset()
    fake.reject.clear()
    arm.enable()
    fake.reject.update(DisableRobot=1)
    with pytest.raises(ArmError, match="may still be ON"):
        arm.reset()


def test_enable_sets_acceleration_and_collision_level(fake, arm):
    arm.enable()
    assert "AccL" in fake.names() and "SetCollisionLevel" not in fake.names()
    arm.disable()
    arm.cfg["collision_level"] = 1
    arm.enable()
    assert "SetCollisionLevel" in fake.names()
    arm.disable()
    # [cheesecake] 0 would switch the detection off
    arm.cfg["collision_level"] = 0
    with pytest.raises(ArmError, match="1 to 5"):
        arm.enable()


def test_failed_enable_warns_if_disable_is_refused(fake, arm, monkeypatch):
    monkeypatch.setattr("jamesarm.arm_tcp.ENABLE_TIMEOUT", 0.3)
    monkeypatch.setattr("jamesarm.arm_tcp._mode", lambda link: 4)
    fake.reject.update(DisableRobot=-1)
    with pytest.raises(ArmError, match="may be ON"):
        arm.enable()


def test_reset_clears_a_collision(fake, arm, settings, quick):
    fake.reject.clear()
    arm.enable()
    fake.inject_error(-2)
    assert "felt a hit" in arm.state().error
    arm.reset()
    assert settings == [("/interface/resetCollision", None)]
    assert fake.mode == 4 and not arm.state().error and not arm.state().enabled


def test_reset_says_when_the_collision_stays(fake, arm, settings, quick):
    fake.reject.clear()
    fake.stuck = True
    fake.inject_error(-2)
    with pytest.raises(ArmError, match="felt a hit.*power it off for 10 s"):
        arm.reset()


def test_stop_wins_over_reset(fake, arm, quick, monkeypatch):
    fake.inject_error()
    fake.reject.update(ClearError=1)
    monkeypatch.setattr("jamesarm.arm_tcp.RESET_WAIT", 2.0)
    errors = []

    def run():
        try:
            arm.reset()
        except ArmError as e:
            errors.append(e)

    t = threading.Thread(target=run)
    t.start()
    time.sleep(0.3)
    arm.stop()
    t.join(5)
    assert isinstance(errors[0], Stopped) and arm._estopped


def test_enable_waits_for_a_slow_arm_on_one_line(fake, arm):
    fake.single = True
    fake.slow["EnableRobot"] = 3
    t = threading.Thread(target=arm.enable)
    t.start()
    time.sleep(0.5)
    start = time.monotonic()
    s = arm.state()
    assert time.monotonic() - start < 0.2 and not s.enabled and not s.error
    t.join(6)
    assert arm.state().enabled


@pytest.mark.parametrize("action, mode", [("stop", 9), ("disable", 4), ("reset", 4)])
def test_stop_disable_and_reset_during_a_slow_enable(fake, arm, action, mode):
    arm.close()
    time.sleep(0.1)
    fake.single = True
    fake.slow["EnableRobot"] = 3
    errors = []

    def run():
        try:
            arm.enable()
        except ArmError as e:
            errors.append(e)

    t = threading.Thread(target=run)
    t.start()
    time.sleep(0.5)
    getattr(arm, action)()
    t.join(6)
    assert not t.is_alive() and isinstance(errors[0], Stopped) and fake.mode == mode
    assert arm.state().stopped


def test_enable_sends_a_load_when_set(fake, arm):
    arm.cfg["load_kg"] = 0.5
    arm.enable()
    assert "EnableRobot(0.500)" in [c for _, c in fake.commands]
