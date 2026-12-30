import sys
import threading
import time

import cv2


API = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_V4L2


class CameraError(Exception):
    pass


def list_cameras():
    """Connected cameras: number and name. Opens none of them."""
    try:
        from cv2_enumerate_cameras import enumerate_cameras

        return [{"index": c.index, "name": c.name} for c in enumerate_cameras(API)]
    except Exception:
        return []


class UsbCamera:
    RETRY, LOST = 1.0, 2.0  # [cheesecake] seconds

    def __init__(self, cfg, tell=lambda text, bad: None):
        self.cfg, self.tell = cfg["camera"], tell
        # [cheesecake] Followed by name: Windows can give it another number after a reconnect
        self.name, self.index = self.cfg.get("name") or "", self.cfg["index"]
        self._again = threading.Event()
        self.size = (self.cfg["width"], self.cfg["height"])
        self._frame, self._t = None, 0.0
        self.on = None
        self._end = threading.Event()
        self._lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def _open(self):
        c, there = self.cfg, list_cameras()
        if there:
            with self._lock:
                wanted = [k for k in there if self.name.lower() in k["name"].lower()] if self.name else there
                same = [k for k in wanted if k["index"] == self.index] or (wanted if self.name else [])
                if not same:
                    return None
                self.index, self.name = same[0]["index"], same[0]["name"]
        cap = cv2.VideoCapture(self.index, API)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, c["width"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, c["height"])
        # [cheesecake] Refocusing would break the lens calibration
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        cap.set(cv2.CAP_PROP_FOCUS, c["focus"])
        return cap

    def _set_on(self, on):
        if on != self.on:
            first, self.on = self.on is None, on
            who = self.name or f"Camera {self.index}"
            self.tell(f"{who} connected" if on else f"{who} not found, trying again" if first
                      else f"{who} disconnected, trying to reconnect", not on)

    def use(self, index, name):
        """Open this camera next. The same one again is a refresh."""
        with self._lock:
            self.index, self.name, self._frame = index, name, None
            self.on = None
            self._again.set()

    def _loop(self):
        while not self._end.is_set():
            cap = None
            self._again.clear()
            try:
                cap = self._open()
                if cap:
                    self._read_all(cap)
            except cv2.error:
                pass
            finally:
                if cap:
                    cap.release()
            if not self._end.is_set() and not self._again.is_set():
                self._set_on(False)
                self._again.wait(self.RETRY)

    def _read_all(self, cap):
        # [cheesecake] Read all the time, so read() never returns an old buffered frame
        last = time.monotonic()
        while not self._end.is_set() and not self._again.is_set() and time.monotonic() - last < self.LOST:
            ok, f = cap.read()
            if ok:
                last = time.monotonic()
                with self._lock:
                    if self._again.is_set():
                        return
                    self._frame, self._t = f, last
                self._set_on(True)
            else:
                self._end.wait(0.1)

    def read(self):
        with self._lock:
            if self._frame is None or time.monotonic() - self._t > 1:
                raise CameraError("No picture from the camera")
            f = self._frame.copy()
        if (f.shape[1], f.shape[0]) != self.size:
            raise CameraError(f"Camera gives {f.shape[1]}x{f.shape[0]}, config.yaml asks for {self.size[0]}x{self.size[1]}")
        return f

    def close(self):
        self._end.set()
        self._again.set()


def make_camera(cfg, world=None, tell=lambda text, bad: None):
    return world if cfg["camera"]["backend"] == "sim" else UsbCamera(cfg, tell)
