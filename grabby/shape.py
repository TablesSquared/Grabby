from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import minimize

from .grasp import GraspError, footprint

# [cheesecake] Worst outline match accepted, and how near the best still counts as possible
MIN_SCORE = 0.85
NEAR = 0.015
# [cheesecake] Below this it is only roughly a box or cylinder
SURE = 0.97
# [cheesecake] The same for items of any other shape
ANY_SCORE = 0.75
MOST = 6
RING = np.linspace(0, 2 * np.pi, 24, endpoint=False)
# [cheesecake] Optimiser step sizes: cylinder x y r h, cuboid x y w d yaw h
STEPS = {"cylinder": np.array([8.0, 8, 6, 12]), "cuboid": np.array([8.0, 8, 8, 8, 0.25, 12])}


@dataclass
class Shape:
    kind: str  # cylinder | cuboid | any
    foot: np.ndarray  # footprint polygon, table mm
    height: float
    score: float  # outline IoU


def _foot(kind, p):
    if kind == "cylinder":
        return p[:2] + abs(p[2]) * np.c_[np.cos(RING), np.sin(RING)]
    x, y, w, d, yaw = p[:5]
    turn = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return np.array([[-w, -d], [w, -d], [w, d], [-w, d]]) / 2 @ turn.T + (x, y)


def _score(kind, p, view, seen, area):
    """IoU of the projected shape and the outline."""
    h = p[-1]
    if h < 5 or p[2] < 5 or (kind == "cuboid" and p[3] < 5):
        return 0.0
    foot = _foot(kind, p)
    n = len(foot)
    px = view.to_pixel(np.c_[np.r_[foot, foot], np.repeat([0.0, h], n)])
    hull = cv2.convexHull(np.float32(px))
    both = cv2.intersectConvexConvex(seen, hull)[0]
    return float(np.clip(both / max(area + cv2.contourArea(hull) - both, 1e-6), 0, 1))


def _optimise(kind, p, free, view, seen, area, tries):
    """Best parameters near p, changing only the first `free` of them."""
    step = STEPS[kind][:free]

    def full(u):
        out = p.copy()
        out[:free] += u * step
        return out

    simplex = np.r_[np.zeros((1, free)), np.eye(free)]
    res = minimize(lambda u: -_score(kind, full(u), view, seen, area), np.zeros(free), method="Nelder-Mead",
                   options={"initial_simplex": simplex, "maxfev": tries, "xatol": 0.05, "fatol": 2e-4})
    return -float(res.fun), kind, full(res.x)


def _starts(outline, seen, view, h):
    """First guesses at this height."""
    try:
        (x, y), (w, d), angle = cv2.minAreaRect(np.float32(footprint(outline, h, view)))
    except GraspError:
        x, y = view.to_table(seen.reshape(-1, 2).mean(0), h / 2)[:2]
        w, d, angle = 50.0, 50.0, 0.0
    w, d, yaw = max(w, 15.0), max(d, 15.0), np.radians(angle)
    yield "cylinder", np.array([x, y, (w + d) / 4, h])
    yield "cuboid", np.array([x, y, w, d, yaw, h])
    side = (w * d) ** 0.5
    yield "cuboid", np.array([x, y, side, side, yaw + np.pi / 4, h])


def _same(a, b):
    """Too alike to count as two possibilities."""
    both = cv2.intersectConvexConvex(a.foot, b.foot)[0]
    union = cv2.contourArea(a.foot) + cv2.contourArea(b.foot) - both
    return abs(a.height - b.height) <= 8 and both / max(union, 1e-6) >= 0.8


def _apart(a, b):
    both = cv2.intersectConvexConvex(a.foot, b.foot)[0]
    union = cv2.contourArea(a.foot) + cv2.contourArea(b.foot) - both
    return abs(a.height - b.height) / 40 + 1 - both / max(union, 1e-6)


def _any_shape(outline, seen, area, view, limit):
    """For items that are no box or cylinder: the ground they can stand on at each height the outline allows."""
    out = []
    for h in np.linspace(20, limit, 9):
        try:
            foot = cv2.convexHull(np.float32(footprint(outline, h, view))).reshape(-1, 2).astype(float)
        except GraspError:
            continue
        px = view.to_pixel(np.c_[np.r_[foot, foot], np.repeat([0.0, h], len(foot))])
        hull = cv2.convexHull(np.float32(px))
        both = cv2.intersectConvexConvex(seen, hull)[0]
        if both / max(area + cv2.contourArea(hull) - both, 1e-6) >= ANY_SCORE:
            # [cheesecake] The outline does not tell which height is right, so all count the same
            out.append(Shape("any", foot, float(h), MIN_SCORE))
    if not out:
        raise GraspError("Could not work out the item's shape. Is it upright and clearly visible?")
    # [cheesecake] The middle one first, it is nearest to all others
    return sorted(out, key=lambda s: abs(s.height - out[len(out) // 2].height))


def fit_item(outline_px, view, limit, round_only=False):
    """Shapes that explain the outline, best first. round_only: known to be a can or the like."""
    outline = np.asarray(outline_px, float).reshape(-1, 2)
    seen = cv2.convexHull(np.float32(outline))
    area = cv2.contourArea(seen)
    if area < 50:
        raise GraspError("The item outline is too small")

    # [cheesecake] Best footprint at each of a spread of fixed heights
    found = []
    for h in np.linspace(20, 1.3 * limit, 8):
        for kind, p in _starts(outline, seen, view, h):
            if round_only and kind != "cylinder":
                continue
            found.append(_optimise(kind, p, len(p) - 1, view, seen, area, 120))
    # [cheesecake] Then free the height from the most promising ones
    for kind in STEPS:
        for _, _, p in sorted((f for f in found if f[1] == kind), key=lambda f: -f[0])[:2]:
            found.append(_optimise(kind, p, len(p), view, seen, area, 350))
    best = max(found, key=lambda f: f[0])
    # [cheesecake] Probe other heights near the best, this is where the doubt is
    _, kind, p = best
    for dh in (-30, -15, 15, 30):
        q = p.copy()
        q[-1] = max(q[-1] + dh, 10)
        found.append(_optimise(kind, q, len(q) - 1, view, seen, area, 200))

    found = sorted(found, key=lambda f: -f[0])
    # [cheesecake] OpenCV wants float32 while comparing
    shapes = [Shape(k, cv2.convexHull(np.float32(_foot(k, q))).reshape(-1, 2), float(q[-1]), v) for v, k, q in found]
    top = shapes[0]
    if top.score < MIN_SCORE:
        return _any_shape(outline, seen, area, view, limit)
    # [cheesecake] The kind is known, so a loose outline is no reason to doubt the shape
    rough = top.score < SURE and not round_only
    if top.height > limit and rough:
        return _any_shape(outline, seen, area, view, limit)
    if top.height > limit:
        raise GraspError(f"The item looks over {limit} mm tall or lies flat. Stand it upright")

    # [cheesecake] Keep the most different ones, they span the doubt
    out, rest = [top], [s for s in shapes[1:] if s.score >= top.score - NEAR and s.height <= limit]
    while rest and len(out) < MOST:
        rest = [s for s in rest if not any(_same(s, o) for o in out)]
        if rest:
            out.append(max(rest, key=lambda s: min(_apart(s, o) for o in out)))
    if rough:
        # [cheesecake] A handle or a narrow top upsets the height, so heights further off stay possible too
        try:
            more = _any_shape(outline, seen, area, view, limit)
        except GraspError:
            more = []
        for s in more:
            if min(abs(s.height - o.height) for o in out) >= 25:
                s.score = min(s.score, top.score - 0.005)
                out.append(s)
    for s in out:
        s.foot = s.foot.astype(float)
    return sorted(out, key=lambda s: -s.score)
