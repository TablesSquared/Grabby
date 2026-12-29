import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jamesarm.server import MAX_AUDIO, create_app  # noqa: E402

HEADERS = {"X-JamesArm": "1"}


class StubCore:
    def __init__(self):
        self.calls = []
        self.image = None
        self.release = threading.Event()
        self.blocked = 0
        self.lock = threading.Lock()
        self.pose = [250.0, 0.0, 150.0, 0.0]
        self.enabled = True
        self.speed = 20
        self.closed = 0.0
        self.state = "confirm"
        self.photos = 3
        self.touched = {}
        self.log = [{"t": "12:00:00", "text": "Stub started <b>not bold</b>"}]

    def status(self):
        return {
            "state": self.state, "message": "Fake data", "step": "", "item": "red cup", "busy": False,
            "target": {"label": "red cup", "x": 300, "y": 20, "z": 10, "yaw": 0, "height": 90, "width": 65},
            "arm": {"connected": True, "enabled": self.enabled, "moving": False, "stopped": False,
                    "error": "", "pose": self.pose},
            "arm_backend": "sim", "hand": {"backend": "sim", "closed": self.closed},
            "camera_ok": self.image is not None, "locate_backend": "color", "depth_backend": "sim",
            "calib": {"lens": False, "table": False, "robot": False, "lens_photos": self.photos,
                      "lens_rms": None, "table_error_mm": None, "robot_error_mm": None,
                      "touched": self.touched, "markers": ["0", "1", "2", "3"]},
            "speed": self.speed, "log": self.log[-50:],
        }

    def note(self, *call):
        self.calls.append(call)
        self.log.append({"t": time.strftime("%H:%M:%S"), "text": " ".join(map(str, call))})

    def command(self, text):
        self.note("command", text)
        return "OK: " + text

    def chat(self, text):
        self.note("chat", text)
        return "OK: " + text

    def confirm(self):
        self.note("confirm")
        self.state = "idle"

    def cancel(self):
        self.note("cancel")
        self.state = "idle"

    def stop(self):
        self.note("stop")
        self.state = "stopped"

    def enable(self):
        self.note("enable")
        self.enabled, self.state = True, "idle"

    def disable(self):
        self.note("disable")
        self.enabled = False

    def reset(self):
        self.note("reset")
        self.enabled = False

    def home(self):
        with self.lock:
            self.blocked += 1
        self.release.wait(10)

    def step(self, axis, amount):
        self.note("step", axis, amount)
        self.pose["xyzr".index(axis)] += amount

    def goto(self, x, y, z, r):
        self.note("goto", x, y, z, r)
        self.pose = [x, y, z, r]

    def set_speed(self, n):
        self.note("set_speed", n)
        self.speed = n

    def hand(self, closed):
        self.note("hand", closed)
        self.closed = closed

    def scan(self, items):
        self.note("scan", items)

    def calib_photo(self):
        self.note("calib_photo")
        self.photos += 1

    def calib_lens(self):
        raise ValueError("Need at least 15 photos")

    def calib_table(self):
        self.note("calib_table")

    def calib_touch(self, marker_id):
        self.note("calib_touch", marker_id)
        self.touched[marker_id] = self.pose[:3]

    def calib_robot(self):
        self.note("calib_robot")

    def calib_clear_photos(self):
        self.note("calib_clear_photos")
        self.photos = 0

    def jpeg(self):
        return self.image

    def transcribe(self, audio):
        self.note("transcribe", len(audio))
        return "open hand"


@pytest.fixture
def core():
    return StubCore()


@pytest.fixture
def client(core):
    with TestClient(create_app(core), base_url="http://127.0.0.1") as c:
        yield c


def test_page_and_status(client):
    page = client.get("/")
    assert page.status_code == 200 and "JamesArm" in page.text
    assert page.headers["x-frame-options"] == "DENY"
    assert client.get("/api/status").json()["arm_backend"] == "sim"
    for path in ("/server.py", "/openapi.json", "/docs"):
        assert client.get(path).status_code == 404


def test_missing_header_refused(client, core):
    for path in ("/api/stop", "/api/home", "/api/enable", "/api/voice"):
        assert client.post(path).status_code == 403
    assert core.calls == [] and core.blocked == 0


@pytest.mark.parametrize("host", ["evil.example", "127.0.0.1.evil.example:8420", "localhost@evil.example", ""])
def test_wrong_host_refused(client, core, host):
    assert client.post("/api/stop", headers={**HEADERS, "Host": host}).status_code == 403
    assert client.get("/api/status", headers={"Host": host}).status_code == 403
    assert core.calls == []


def test_allowed_hosts(core):
    client = TestClient(create_app(core, host="arm.local"), base_url="http://127.0.0.1")
    for host in ("localhost:8420", "127.0.0.1:8420", "arm.local:8420"):
        assert client.get("/api/status", headers={"Host": host}).status_code == 200


def test_actions_reach_core(client, core):
    requests = [
        ("command", {"text": "open hand"}), ("step", {"axis": "x", "amount": -5}),
        ("goto", {"x": 1, "y": 2, "z": 3, "r": 4}), ("set_speed", {"percent": 30}),
        ("hand", {"closed": 0.5}), ("calib_touch", {"marker": "2"}), ("confirm", {}),
    ]
    for path, body in requests:
        assert client.post("/api/" + path, json=body, headers=HEADERS).status_code == 200
    assert core.calls == [
        ("command", "open hand"), ("step", "x", -5.0), ("goto", 1.0, 2.0, 3.0, 4.0),
        ("set_speed", 30), ("hand", 0.5), ("calib_touch", "2"), ("confirm",),
    ]


def test_error_mapping(client):
    res = client.post("/api/calib_lens", headers=HEADERS)
    assert res.status_code == 400
    assert res.json() == {"error": "Need at least 15 photos"}


@pytest.mark.parametrize("path,body", [
    ("step", '{"axis":"x","amount":NaN}'),
    ("step", '{"axis":"q","amount":1}'),
    ("goto", '{"x":1,"y":Infinity,"z":1,"r":1}'),
    ("set_speed", '{"percent":NaN}'),
    ("hand", '{"closed":2}'),
])
def test_bad_numbers_refused(client, core, path, body):
    headers = {**HEADERS, "Content-Type": "application/json"}
    res = client.post("/api/" + path, content=body, headers=headers)
    assert res.status_code == 400 and res.json()["error"]
    assert core.calls == []


def test_stop_while_threadpool_is_full(client, core):
    threads = [threading.Thread(target=client.post, args=("/api/home",), kwargs={"headers": HEADERS})
               for _ in range(100)]
    for t in threads:
        t.start()
    try:
        deadline = time.time() + 5
        while core.blocked < 40 and time.time() < deadline:
            time.sleep(0.01)
        assert core.blocked >= 40
        start = time.time()
        assert client.post("/api/stop", headers=HEADERS).status_code == 200
        assert time.time() - start < 2
        assert ("stop",) in core.calls
    finally:
        core.release.set()
        for t in threads:
            t.join()


def test_voice(client, core):
    res = client.post("/api/voice", content=b"audio", headers=HEADERS)
    assert res.json() == {"text": "open hand", "reply": "OK: open hand"}
    assert core.calls == [("transcribe", 5), ("chat", "open hand")]


def test_voice_too_large(client, core):
    res = client.post("/api/voice", content=b"x" * (MAX_AUDIO + 1), headers=HEADERS)
    assert res.status_code == 413 and res.json()["error"]
    assert core.calls == []


def test_frame(client, core):
    assert client.get("/api/frame.jpg").status_code == 503
    core.image = b"\xff\xd8jpeg"
    res = client.get("/api/frame.jpg")
    assert res.content == core.image
    assert res.headers["cache-control"] == "no-store"


if __name__ == "__main__":
    import uvicorn

    stub = StubCore()
    try:
        import cv2
        import numpy as np

        picture = np.full((720, 1280, 3), 90, np.uint8)
        cv2.circle(picture, (760, 340), 70, (40, 40, 200), -1)
        cv2.putText(picture, "Stub camera", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 2)
        stub.image = cv2.imencode(".jpg", picture)[1].tobytes()
    except ImportError:
        pass
    stub.home = lambda: stub.note("home")
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8421
    uvicorn.run(create_app(stub), host="127.0.0.1", port=port)
