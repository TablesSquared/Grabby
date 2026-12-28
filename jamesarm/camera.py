import sys
import threading
import time

import cv2


class CameraError(Exception):
    pass


class UsbCamera:
    def __init__(self, cfg):
        c = cfg["camera"]
        api = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_V4L2
        self.cap = cv2.VideoCapture(c["index"], api)
        if not self.cap.isOpened():
            raise CameraError(f"Camera {c['index']} did not open")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, c["width"])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, c["height"])
        # [cheesecake] Refocusing would break the lens calibration
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        self.cap.set(cv2.CAP_PROP_FOCUS, c["focus"])
        self.size = (c["width"], c["height"])
        self._frame, self._t = None, 0.0
        self._run = True
        self._lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        # [cheesecake] Read all the time, so read() never returns an old buffered frame
        while self._run:
            ok, f = self.cap.read()
            if ok:
                with self._lock:
                    self._frame, self._t = f, time.monotonic()
            else:
                time.sleep(0.1)
        self.cap.release()

    def read(self):
        with self._lock:
            if self._frame is None or time.monotonic() - self._t > 1:
                raise CameraError("No picture from the camera")
            f = self._frame.copy()
        if (f.shape[1], f.shape[0]) != self.size:
            raise CameraError(f"Camera gives {f.shape[1]}x{f.shape[0]}, config.yaml asks for {self.size[0]}x{self.size[1]}")
        return f

    def close(self):
        self._run = False


def make_camera(cfg, world=None):
    return world if cfg["camera"]["backend"] == "sim" else UsbCamera(cfg)
