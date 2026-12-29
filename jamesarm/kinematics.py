# [cheesecake] MG400 reach check, ported from HarvestX mg400_common kinematics.hpp (Apache-2.0)
from math import asin, atan2, cos, degrees, dist, hypot, radians, sin

import numpy as np

L1X, L2Z, L3X, L4X, L4Z = 43.5, 175.0, 175.0, 66.0, -53.0
MARGIN = 1.05
# [cheesecake] The real arm stopped itself four times at 86.6 to 88 degrees with nothing near it, so no planned move folds the elbow further
ELBOW = 84


def ik(x, y, z, r):
    """Flange pose (mm, deg) to joints (deg), or None if out of reach."""
    px = hypot(x, y) - L4X - L1X
    pz = z - L4Z
    v = (px**2 + pz**2 - L2Z**2 - L3X**2) / (2 * L2Z * L3X)
    if not -1 <= v <= 1:
        return None
    j31 = asin(v)
    j2 = -(atan2(pz, px) - atan2(L2Z + L3X * sin(j31), L3X * cos(j31)))
    j1 = degrees(atan2(y, x))
    j4 = (r - j1 + 180) % 360 - 180
    return j1, degrees(j2), degrees(j2 - j31), j4


def fk(j1, j2, j3, j4):
    a, b = radians(j2), radians(j3)
    rad = L1X + L2Z * sin(a) + L3X * cos(b) + L4X
    z = L2Z * cos(a) - L3X * sin(b) + L4Z
    return rad * cos(radians(j1)), rad * sin(radians(j1)), z, j1 + j4


def elbow(pose):
    """Elbow fold in degrees, or None if out of reach."""
    j = ik(*pose)
    return j and j[2]


def reachable(x, y, z, r):
    j = ik(x, y, z, r)
    if j is None:
        return False
    j1, j2, j3, j4 = j
    lims = [
        (j1, -160, 160),
        (j2, -25 if j3 > 0 else -19, 85),
        (j3, -25, 105),
        (j4, -160, 160),
        (j3 - j2, -60, 60),
    ]
    return all(lo + MARGIN <= v <= hi - MARGIN for v, lo, hi in lims)


def between(a, b, kind, n=None):
    """Poses the arm passes from a to b, at most about 10 mm apart unless n is given."""
    if n is None:
        turn = radians(abs((degrees(atan2(b[1], b[0]) - atan2(a[1], a[0])) + 180) % 360 - 180)) * max(hypot(*a[:2]), hypot(*b[:2]))
        n = 1 if tuple(a) == tuple(b) else max(12, int((dist(a[:3], b[:3]) + turn) / 10) + 2)
    # [cheesecake] The press onto the palm, kind "grip", is a straight move too
    if kind != "joint":
        return [tuple(np.array(a) + (np.array(b) - a) * t) for t in np.linspace(0, 1, n)]
    p, q = np.array(ik(*a)), np.array(ik(*b))
    return [fk(*(p + (q - p) * t)) for t in np.linspace(0, 1, n)]
