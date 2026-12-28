import cv2
import numpy as np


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
    vv, uu = np.mgrid[0:H, 0:W]
    return depth * (k[0] * uu / W + k[1] * vv / H + k[2])


def inside(poly, u, v):
    lines = np.roll(poly, -1, 0) - poly
    side = [d[0] * (v - p[1]) - d[1] * (u - p[0]) for p, d in zip(poly, lines)]
    return np.all(np.array(side) >= 0, 0) | np.all(np.array(side) <= 0, 0)


def object_height(depth, mask, view, area, box):
    fixed = table_correction(depth, view, area, box)
    v, u = np.nonzero(mask)
    h = view.height(np.c_[u, v].astype(float), fixed[v, u])
    # [cheesecake] Near the top, but not the noisiest pixels
    return float(np.percentile(h, 85))
