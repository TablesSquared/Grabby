from dataclasses import dataclass

import cv2
import numpy as np

from .calib import marker_layout
from .depth import object_height


class GraspError(Exception):
    pass


@dataclass
class Target:
    label: str
    box: tuple
    x: float  # object centre and top, robot frame, mm
    y: float
    z: float
    yaw: float  # flange R, deg
    height: float
    width: float
    outline: list  # pixels
    poses: dict  # flange poses for the pick

    def public(self):
        return {k: getattr(self, k) for k in ("label", "x", "y", "z", "yaw", "height", "width")}


def object_mask(img, box):
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    p = max(12, int(0.25 * max(x2 - x1, y2 - y1)))
    a, b, c, d = max(0, x1 - p), max(0, y1 - p), min(W, x2 + p), min(H, y2 + p)
    crop = img[b:d, a:c]
    m = np.zeros(crop.shape[:2], np.uint8)
    rect = (max(1, x1 - a - 3), max(1, y1 - b - 3), x2 - x1 + 6, y2 - y1 + 6)
    cv2.setRNGSeed(0)
    cv2.grabCut(crop, m, rect, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_RECT)
    m = np.uint8((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        raise GraspError("Could not separate the object from the table")
    out = np.zeros((H, W), np.uint8)
    out[b:d, a:c] = lab == 1 + int(np.argmax(stats[1:, 4]))
    if out.sum() < 0.2 * (x2 - x1) * (y2 - y1):
        raise GraspError("Could not separate the object from the table")
    return out


def footprint(outline, height, view):
    """Object outline on the table, mm.

    A tall object's sides are visible too. Mapping the outline at the top height and at
    the table each adds a different wrong part, so the overlap is the real footprint.
    """
    polys = [cv2.convexHull(np.float32(view.to_table(outline, z)[:, :2])) for z in (height, 0)]
    area, both = cv2.intersectConvexConvex(*polys)
    if area < 50:
        raise GraspError("The object outline does not make sense")
    return both.reshape(-1, 2)


def plan(img, box, depth, view, cfg, label):
    mask = object_mask(img, box)
    area = view.to_pixel(list(marker_layout(cfg).values()))
    area = cv2.convexHull(np.float32(area)).reshape(-1, 2)
    d = cfg["depth"]
    height = d["fixed_height"] if depth is None else object_height(depth, mask, view, area, box)
    if height > d["max_height"]:
        raise GraspError(f"The object looks {height:.0f} mm tall, the limit is {d['max_height']} mm")
    height = max(height, 3.0)

    contour = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    outline = contour.reshape(-1, 2).astype(float)
    foot = footprint(outline, height, view)
    robot = view.to_robot(np.c_[foot, np.full(len(foot), height)])
    (cx, cy), (w, l), ang = cv2.minAreaRect(np.float32(robot[:, :2]))
    if w > l:
        w, l, ang = l, w, ang + 90

    h = cfg["hand"]
    if w > h["max_width"]:
        raise GraspError(f"The object is {w:.0f} mm wide, the hand opens to {h['max_width']} mm")
    # [cheesecake] Fingers close along the narrow side. 180 degrees round is the same grasp
    yaw = (ang + h["yaw_offset"] + 90) % 180 - 90
    top = float(robot[:, 2].mean())
    grip = top - height + max(h["clearance"], height - h["finger_depth"])
    a = np.radians(yaw)
    ox, oy = h["offset"]
    x = cx - (ox * np.cos(a) - oy * np.sin(a))
    y = cy - (ox * np.sin(a) + oy * np.cos(a))
    travel = cfg["pick"]["travel_z"]
    down = (float(x), float(y), float(grip + h["length"]), float(yaw))
    if down[2] > travel - 10:
        raise GraspError("The object is too tall to reach over")
    poses = {"above": (*down[:2], travel, down[3]), "down": down, "bin": tuple(cfg["arm"]["bin"])}
    return Target(label, tuple(int(v) for v in box), float(cx), float(cy), top, float(yaw), float(height), float(w), contour.reshape(-1, 2).tolist(), poses)
