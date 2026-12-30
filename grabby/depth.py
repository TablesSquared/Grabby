import cv2
import numpy as np

from .calib import View, marker_layout


class DepthError(Exception):
    pass


class ModelDepth:
    """Depth from one webcam picture. Only rough by itself, see object_height()."""

    def __init__(self, cfg):
        self.name, self.model = cfg["depth"]["model"], None

    def read(self, img):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        if self.model is None:
            self.proc = AutoImageProcessor.from_pretrained(self.name)
            # [cheesecake] On the CPU, LocateAnything needs the GPU memory
            self.model = AutoModelForDepthEstimation.from_pretrained(self.name).eval()
        x = self.proc(images=cv2.cvtColor(img, cv2.COLOR_BGR2RGB), return_tensors="pt")
        with torch.no_grad():
            d = self.model(**x).predicted_depth[0].numpy()
        return cv2.resize(d, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC) * 1000


def make_depth(cfg, world=None):
    kind = cfg["depth"]["backend"]
    if kind == "sim":
        return lambda img: world.depth()
    if kind == "model":
        return ModelDepth(cfg).read
    if kind == "fixed":
        return None
    raise ValueError(f"Unknown depth backend: {kind}")


def table_correction(depth, view, area, box):
    """Fit true/measured depth as a plane over bare table, fixing scale and tilt errors."""
    H, W = depth.shape
    u, v = [a.ravel() for a in np.meshgrid(np.arange(0, W, 12), np.arange(0, H, 12))]
    x1, y1, x2, y2 = box
    m = 20
    keep = inside(area, u, v) & ~((u > x1 - m) & (u < x2 + m) & (v > y1 - m) & (v < y2 + m))
    u, v = u[keep], v[keep]
    if len(u) < 100:
        raise DepthError("Not enough bare table in view to measure height")
    ratio = view.table_depth(np.c_[u, v].astype(float)) / depth[v, u]
    A = np.c_[u / W, v / H, np.ones(len(u))]
    ok = np.isfinite(ratio)
    for _ in range(8):
        k = np.linalg.lstsq(A[ok], ratio[ok], rcond=None)[0]
        res = ratio - A @ k
        mad = np.median(np.abs(res[ok])) + 1e-6
        ok = np.isfinite(ratio) & (np.abs(res) < 3 * mad)
        if ok.sum() < 100:
            raise DepthError("The depth picture does not fit the table. Look again")
    vv, uu = np.mgrid[0:H, 0:W]
    return depth * (k[0] * uu / W + k[1] * vv / H + k[2])


def inside(poly, u, v):
    lines = np.roll(poly, -1, 0) - poly
    side = [d[0] * (v - p[1]) - d[1] * (u - p[0]) for p, d in zip(poly, lines)]
    return np.all(np.array(side) >= 0, 0) | np.all(np.array(side) <= 0, 0)


def coordinates(img, box, depth, calibration, cfg):
    """Rough middle and size of a box, mm: (frame, [x, y, z], size). Robot frame if calibrated, else camera frame."""
    x1, y1, x2, y2 = box
    px = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
    w, h = max(1, int((x2 - x1) * 0.2)), max(1, int((y2 - y1) * 0.2))
    u, v = int(px[0]), int(px[1])
    middle = np.s_[max(0, v - h) : v + h + 1, max(0, u - w) : u + w + 1]
    if all(k in calibration for k in ("lens", "table", "robot")):
        view = View(calibration["lens"], calibration["table"], calibration["robot"])
        area = view.to_pixel(list(marker_layout(cfg).values()))
        area = cv2.convexHull(np.float32(area)).reshape(-1, 2)
        if depth is None:
            tall = cfg["depth"]["fixed_height"]
        else:
            fixed = table_correction(depth, view, area, box)
            tall = float(view.height(px[None], np.median(fixed[middle]))[0])
        x, y, X, Y = x1, y1, x2, y2
        c = view.to_robot(view.to_table(np.array([[x, y], [X, y], [X, Y], [x, Y]], float), tall))
        size = [*np.ptp(c[:, :2], 0).tolist(), max(tall, 5.0)]
        return "robot", view.to_robot(view.to_table(px, tall)).tolist(), size
    if depth is None:
        raise DepthError("Coordinates need the depth model or a full calibration")
    H, W = img.shape[:2]
    if "lens" in calibration:
        K, dist = np.array(calibration["lens"]["K"]), np.array(calibration["lens"]["dist"])
    else:
        f = np.hypot(W, H) / 2 / np.tan(np.radians(cfg["camera"]["fov"] / 2))
        K, dist = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]]), np.zeros(5)
    z = float(np.median(depth[middle]))
    x, y = cv2.undistortPoints(px.reshape(1, 1, 2), K, dist).ravel()
    return "camera", [float(x * z), float(y * z), z], None


def object_height(depth, mask, view, area, box):
    fixed = table_correction(depth, view, area, box)
    v, u = np.nonzero(mask)
    h = view.height(np.c_[u, v].astype(float), fixed[v, u])
    # [cheesecake] Near the top, but not the noisiest pixels
    return float(np.percentile(h, 85))
