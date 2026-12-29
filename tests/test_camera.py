import time

import numpy as np
import pytest

from jamesarm import camera, config, session
from jamesarm.session import Session


class Plug:
    """A fake USB camera that can be pulled out. An opened one stays dead after that, as on the real port."""
    there, opened, last = True, 0, None
    names = []

    def __init__(self, index, *_):
        Plug.last = index
        self.ok = Plug.there
        Plug.opened += self.ok

    def isOpened(self):
        return self.ok

    def read(self):
        time.sleep(0.01)
        self.ok = self.ok and Plug.there
        return self.ok, np.zeros((720, 1280, 3), np.uint8) if self.ok else None

    def set(self, *_):
        return True

    def release(self):
        pass


@pytest.fixture
def usb(cfg, monkeypatch):
    monkeypatch.setattr(camera.cv2, "VideoCapture", Plug)
    monkeypatch.setattr(camera, "list_cameras", lambda: list(Plug.names))
    monkeypatch.setattr(session, "list_cameras", lambda: list(Plug.names))
    monkeypatch.setattr(camera.UsbCamera, "RETRY", 0.05)
    monkeypatch.setattr(camera.UsbCamera, "LOST", 0.2)
    Plug.there, Plug.opened, Plug.names = True, 0, []
    cfg["camera"]["backend"] = "usb"
    return cfg


def until(check):
    end = time.monotonic() + 10
    while not check():
        assert time.monotonic() < end
        time.sleep(0.02)


def test_comes_back_after_being_unplugged(usb):
    s = Session(usb)
    for n in (1, 2):
        until(lambda: s.status()["camera_ok"] and s.jpeg())
        Plug.there = False
        until(lambda: not s.status()["camera_ok"])
        time.sleep(0.9)
        assert s.jpeg() is None
        Plug.there = True
    until(lambda: s.jpeg())
    lines = [e["text"] for e in s.log if e["text"].startswith("Camera")]
    assert lines == ["Camera 0 connected", "Camera 0 disconnected, trying to reconnect"] * 2 + ["Camera 0 connected"]
    assert Plug.opened == 3
    s.close()


def test_plugged_in_after_the_start(usb):
    Plug.there = False
    s = Session(usb)
    until(lambda: any("not found" in e["text"] for e in s.log))
    Plug.there = True
    until(lambda: s.jpeg())
    s.close()


def cams(*names):
    Plug.names = [{"index": n, "name": name} for n, name in enumerate(names)]


def test_followed_by_name_to_another_number(usb):
    usb["camera"].update(index=1, name="LifeCam")
    cams("Laptop", "LifeCam Cinema")
    s = Session(usb)
    until(lambda: s.jpeg())
    assert Plug.last == 1
    # [cheesecake] Gone: the laptop's own camera must not take its place
    Plug.there = False
    until(lambda: not s.status()["camera_ok"])
    cams("Laptop")
    time.sleep(0.2)
    Plug.there, n = True, Plug.opened
    time.sleep(0.3)
    assert Plug.opened == n
    cams("LifeCam Cinema", "Laptop")
    until(lambda: Plug.last == 0 and s.jpeg())
    assert s.status()["camera"] == "LifeCam Cinema"
    s.close()


def test_choose_and_refresh(usb):
    usb["camera"].update(index=0, name="LifeCam")
    cams("LifeCam Cinema", "Other cam")
    config.save_calib(usb, touched={"0": [1, 2, 3]})
    s = Session(usb)
    until(lambda: s.jpeg())
    assert s.cameras() == {"cameras": Plug.names, "index": 0}
    s.use_camera(1)
    until(lambda: s.jpeg())
    # [cheesecake] The other camera's calibration would send the arm to the wrong place
    assert Plug.last == 1 and "touched" not in s.calib
    s._store(touched={"0": [9, 9, 9]})
    s.use_camera(0)
    until(lambda: s.jpeg())
    assert Plug.last == 0 and s.calib["touched"]["0"] == [1, 2, 3]
    n = Plug.opened
    s.use_camera(0)
    until(lambda: Plug.opened == n + 1 and s.jpeg())
    with pytest.raises(session.SessionError, match="not connected"):
        s.use_camera(5)
    with s._exclusive(), pytest.raises(session.SessionError, match="Busy"):
        s.use_camera(1)
    s.close()
