from dataclasses import dataclass

import cv2
import numpy as np

from .calib import marker_layout
from .depth import object_height


# [cheesecake] How well the outline's own box must match the detector's
FILLS = 0.75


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
    middle = int((x1 + x2) / 2 - a), int((y1 + y2) / 2 - b)
    # [cheesecake] Of a shiny item only the highlights are found, then ever more of the middle is set as item
    for core in (0, 0.6, 0.75, 0.9):
        m = np.zeros(crop.shape[:2], np.uint8)
        m[max(1, y1 - b - 3) : y2 - b + 3, max(1, x1 - a - 3) : x2 - a + 3] = cv2.GC_PR_FGD
        if core:
            cv2.ellipse(m, middle, (int((x2 - x1) * core / 2), int((y2 - y1) * core / 2)), 0, 0, 360, cv2.GC_FGD, -1)
        cv2.setRNGSeed(0)
        cv2.grabCut(crop, m, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
        m = np.uint8((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
        if n < 2:
            continue
        k = 1 + int(np.argmax(stats[1:, 4]))
        x, y, w, h = (int(v) for v in stats[k][:4])
        both = max(0, min(x + w + a, x2) - max(x + a, x1)) * max(0, min(y + h + b, y2) - max(y + b, y1))
        # [cheesecake] The outline must fill the box the detector gave
        if both >= FILLS * (w * h + (x2 - x1) * (y2 - y1) - both):
            out = np.zeros((H, W), np.uint8)
            out[b:d, a:c] = lab == k
            return out
    raise GraspError("Could not separate the object from the table")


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


def item_outline(img, box, whole_box=False):
    """Mask of the item and its edge in pixels."""
    try:
        mask = object_mask(img, box)
    except GraspError:
        if not whole_box:
            raise
        # [cheesecake] Shiny or cluttered: the whole box counts as the object, so it comes out too big, not too small
        mask = np.zeros(img.shape[:2], np.uint8)
        mask[box[1] : box[3], box[0] : box[2]] = 1
    contour = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    return mask, contour.reshape(-1, 2).astype(float)


def find_shift(before, after, mask, hidden, reach=45):
    """Pixels the item moved between two pictures, and how alike it looks, 0..1."""
    ys, xs = np.nonzero(cv2.dilate(mask, np.ones((13, 13), np.uint8)))
    a, b, c, d = (int(v) for v in (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    x, y = max(0, a - reach), max(0, b - reach)
    use = np.zeros(mask.shape, np.float32)
    use[ys, xs] = 1
    use[hidden > 0] = 0
    look, item = (np.float32(p) for p in (after[y : d + reach, x : c + reach], before[b:d, a:c]))
    fit = cv2.matchTemplate(look, item, cv2.TM_CCOEFF_NORMED, mask=np.dstack([use[b:d, a:c]] * 3))
    # [cheesecake] An empty patch divides by zero
    fit[~np.isfinite(fit) | (fit > 1.01)] = -1
    _, best, _, at = cv2.minMaxLoc(fit)
    return np.array([at[0] + x - a, at[1] + y - b], float), float(best)


def measure(img, box, depth, view, cfg, limit):
    """Outline in pixels, footprint on the table in mm, height in mm."""
    mask, outline = item_outline(img, box)
    area = view.to_pixel(list(marker_layout(cfg).values()))
    area = cv2.convexHull(np.float32(area)).reshape(-1, 2)
    d = cfg["depth"]
    height = d["fixed_height"] if depth is None else object_height(depth, mask, view, area, box)
    if height > limit:
        raise GraspError(f"The object looks {height:.0f} mm tall, the limit is {limit} mm")
    height = max(height, 3.0)
    return outline, footprint(outline, height, view), height


def plan(img, box, depth, view, cfg, label):
    outline, foot, height = measure(img, box, depth, view, cfg, cfg["depth"]["max_height"])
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
    return Target(label, tuple(int(v) for v in box), float(cx), float(cy), top, float(yaw), float(height), float(w), outline.astype(int).tolist(), poses)
