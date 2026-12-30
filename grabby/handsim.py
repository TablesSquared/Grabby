from functools import lru_cache

import cv2
import numpy as np

from .armview import hand_pieces

# [cheesecake] Thumb turn is checked at these places on its way behind the item
SWING = range(0, 1001, 100)


@lru_cache(256)
def _outlines(pose):
    """Ground outline and lowest point of every hand piece, seen from the wrist: forward, left, up. mm."""
    out = []
    for name, p in hand_pieces(pose):
        hull = cv2.convexHull(np.float32(p[:, :2])).reshape(-1, 2).astype(float)
        out.append((name, hull, float(p[:, 2].min()), _normals(hull)))
    return out


def _normals(poly):
    """Outward edge directions of convex polygons, last two axes are corners and x, y."""
    edge = np.roll(poly, -1, -2) - poly
    n = np.stack([edge[..., 1], -edge[..., 0]], -1)
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    # [cheesecake] The corners may run either way round
    out = ((poly - poly.mean(-2, keepdims=True)) * n).sum(-1).mean(-1)[..., None, None]
    return np.where(out < 0, -n, n)


def gaps(pose, feet, tops, parts=None):
    """Free space between the hand and each item outline, below zero = touching. feet: (n, corners, 2) and tops from the wrist."""
    feet, tops = np.asarray(feet, float), np.asarray(tops, float)
    n_feet, best = _normals(feet), np.full(len(feet), 1e3)
    edge = (feet * n_feet).sum(-1)
    for name, hull, low, n_hull in _outlines(tuple(pose)):
        if parts and not name.startswith(parts):
            continue
        a = ((feet @ n_hull.T).min(1) - (hull * n_hull).sum(-1)).max(1)
        b = ((hull @ n_feet.transpose(0, 2, 1)).min(1) - edge).max(1)
        best = np.minimum(best, np.where(low < tops, np.maximum(a, b), 1e3))
    return best


def swing_gap(foot, top):
    """Least free space while the thumb turns in behind the item."""
    return min(gaps((0, t, 0, 0, 0, 0), foot[None], [top], ("thumb",))[0] for t in SWING)


def closes(foot, top, most):
    """How far index and middle close before they touch, or None if one of them misses."""
    out = []
    for joint, name in ((2, "index"), (3, "middle")):
        for v in range(0, most + 1, 50):
            pose = [0, 900, 0, 0, 0, 0]
            pose[joint] = v
            if gaps(pose, foot[None], [top], (name,))[0] <= 0:
                out.append(v)
                break
        else:
            return None
    return out
