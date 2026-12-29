from math import cos, radians, sin

import cv2
import numpy as np

from .grasp import GraspError
from .kinematics import ELBOW, L1X, L2Z, L3X, L4X, L4Z, elbow, ik, reachable


def work_area(view, table_z, reach=(230, 640), turn=110):
    """The table around the robot where the hand works, as pixels."""
    ring = [(r * cos(radians(q)), r * sin(radians(q)), table_z) for r, way in ((reach[0], 1), (reach[1], -1)) for q in range(-turn, turn + 1, 5)[::way]]
    return np.clip(view.to_pixel(view.from_robot(ring)), -1e4, 1e4)


def _region(area, size):
    on = np.zeros(size, np.uint8)
    cv2.fillPoly(on, [np.int32(area)], 1)
    return on


def _table_colour(lab, on):
    """Bare table colour at every pixel. It changes smoothly over the picture with the light."""
    small, keep = lab[::4, ::4], on[::4, ::4] > 0
    y, x = np.mgrid[: small.shape[0], : small.shape[1]].astype(np.float32)
    x, y = x / small.shape[1] - 0.5, y / small.shape[0] - 0.5
    terms = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
    fit = np.median(small[keep], 0)[None] * (np.arange(6) == 0)[:, None]
    limit = np.array([70, 12, 12])
    for _ in range(6):
        off = np.abs(small - terms @ fit)
        good = keep & (off < limit).all(-1)
        if good.sum() < 200:
            break
        fit = np.linalg.lstsq(terms[good], small[good], rcond=None)[0]
        # [cheesecake] Tighter every round, so things on the table stop pulling on the fit
        limit = np.maximum(3.5 * np.median(np.abs(small - terms @ fit)[good], 0), [12, 3, 3])
    return cv2.resize(np.float32(terms @ fit), lab.shape[1::-1])


def not_table(img, area, tolerance):
    """Mask of everything around the robot that does not look like bare table. Shadows count as table."""
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    on = _region(area, img.shape[:2])
    if not on.any():
        raise GraspError("The table around the robot is not in the picture")
    L, a, b = np.moveaxis(lab - _table_colour(lab, on), 2, 0)
    other = (np.hypot(a, b) > tolerance) | (L < -70) | (L > 2.5 * tolerance)
    other = cv2.morphologyEx(np.uint8(other), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # [cheesecake] An item as pale as the table still has edges close together
    edge = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0), 40, 110)
    edge = cv2.morphologyEx(edge, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    return (other | cv2.morphologyEx(np.uint8(edge > 0), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))) & on


def table_edges(img, area, hide, least):
    """Long straight edges in the picture as (point, direction), pixels. Items are shorter."""
    grey = cv2.bilateralFilter(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 7, 30, 7)
    edge = cv2.Canny(grey, 25, 60)
    edge[cv2.dilate(np.uint8(hide), np.ones((25, 25), np.uint8)) > 0] = 0
    edge[cv2.dilate(_region(area, img.shape[:2]), np.ones((81, 81), np.uint8)) == 0] = 0
    found = cv2.HoughLinesP(edge, 1, np.pi / 360, 90, minLineLength=70, maxLineGap=12)
    lines = []
    for x1, y1, x2, y2 in sorted(() if found is None else found.reshape(-1, 4).astype(float), key=lambda q: -np.hypot(q[2] - q[0], q[3] - q[1])):
        ends = np.array([[x1, y1], [x2, y2]])
        along = (ends[1] - ends[0]) / np.hypot(*(ends[1] - ends[0]))
        for at, way, parts in lines:
            off = (ends - at) @ [-way[1], way[0]]
            if abs(along @ way) > 0.999 and np.abs(off).max() < 6:
                parts.append(sorted((ends - at) @ way))
                break
        else:
            lines.append((ends[0], along, [[0.0, float(np.hypot(*(ends[1] - ends[0])))]]))
    out = []
    for at, way, parts in lines:
        length, end = 0.0, -np.inf
        for a, b in sorted(parts):
            length, end = length + max(0.0, b - max(a, end)), max(end, b)
        if length >= least:
            out.append((at, way))
    return out


def other_table(img, hide, view, cfg):
    """Mask of the table beyond a long edge, seen from the robot. It can be higher or lower."""
    area = work_area(view, cfg["setup"]["table_z"])
    base = view.to_pixel(view.from_robot([(0, 0, cfg["setup"]["table_z"])]))[0]
    y, x = np.mgrid[: img.shape[0], : img.shape[1]]
    out = np.zeros(img.shape[:2], bool)
    for at, way in table_edges(img, area, hide, 0.25 * img.shape[1]):
        side = lambda px, py: (px - at[0]) * way[1] - (py - at[1]) * way[0]
        out |= side(x, y) * np.sign(side(*base)) < 0
    return np.uint8(out & (_region(area, img.shape[:2]) > 0))


def as_obstacle(label, px, view, tall):
    """Box around these pixels. The height is not known, so it counts as tall."""
    p = view.to_robot(view.to_table(np.asarray(px, float), 0.0))
    lo, hi = p[:, :2].min(0), p[:, :2].max(0)
    (x1, y1), (x2, y2) = (f(px, 0).tolist() for f in (np.min, np.max))
    return {"label": label, "px": [[x1, y1], [x2 + 1, y1], [x2 + 1, y2 + 1], [x1, y2 + 1]], "at": [*((lo + hi) / 2).tolist(), float(p[:, 2].mean()) + tall], "size": [*(hi - lo).tolist(), float(tall)]}


def unknown_things(img, known, view, cfg, left=None):
    """Everything around the robot outside the known pixels. left is the not_table mask, if already made."""
    e = cfg["experimental"]
    left = not_table(img, work_area(view, cfg["setup"]["table_z"]), e["table_tolerance"]) if left is None else left.copy()
    near = cv2.dilate(np.uint8(known), np.ones((13, 13), np.uint8)) > 0
    left[near] = 0
    far = other_table(img, known, view, cfg)
    far[near] = 0
    left[far > 0] = 0
    return tiles("unknown object", left, view, e["max_height"], 20, e["smallest"]) + tiles("another table", far, view, e["max_height"])


def tiles(label, mask, view, tall, tile=40, least=40):
    """Obstacles covering this mask. part 0 is the first tile of each separate blob."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(np.uint8(mask))
    out = []
    for k in range(1, n):
        if stats[k][4] < least:
            continue
        x, y, w, h, _ = stats[k]
        px = np.argwhere(lab[y : y + h, x : x + w] == k)[:, ::-1] + [x, y]
        # [cheesecake] In tiles, one box around a looped cable would block the free space inside it
        cells = px // tile
        for part, cell in enumerate(np.unique(cells, axis=0)):
            out.append({**as_obstacle(label, px[(cells == cell).all(1)], view, tall), "part": part})
    return out


def reach_outline(cfg, forward, side, low):
    """Edge of where an item can be picked, robot X-Y. Empty if the arm cannot get low enough."""
    box, travel = cfg["arm"]["workspace"], cfg["experimental"]["travel_z"]
    near, far = [], []
    for j1 in range(-90, 91, 3):
        ahead = np.array([cos(radians(j1)), sin(radians(j1))])
        ok = []
        for r in range(150, 451, 5):
            x, y = r * ahead
            if all(reachable(x, y, z, j1) and all(box[a][0] <= v <= box[a][1] for a, v in zip("xyz", (x, y, z))) for z in (low, travel)) and elbow((x, y, low, j1)) <= ELBOW - 2:
                ok.append(r)
        if ok:
            for r, out in ((ok[0], near), (ok[-1], far)):
                out.append(((r + forward) * ahead + side * np.array([-ahead[1], ahead[0]])).tolist())
    return near + far[::-1]


def arm_points(pose):
    """Shoulder, elbow, wrist and flange in robot coordinates, from the arm's own joint angles."""
    j = ik(*pose)
    if j is None:
        return []
    j1, a, b = (radians(v) for v in j[:3])
    out, r, z = [], L1X, 0.0
    for dr, dz in ((0, 0), (L2Z * sin(a), L2Z * cos(a)), (L3X * cos(b), -L3X * sin(b)), (L4X, L4Z)):
        r, z = r + dr, z + dz
        out.append([r * cos(j1), r * sin(j1), z])
    return out
