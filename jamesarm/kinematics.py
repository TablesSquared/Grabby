# [cheesecake] MG400 reach check, ported from HarvestX mg400_common kinematics.hpp (Apache-2.0)
from math import asin, atan2, cos, degrees, hypot, radians, sin

L1X, L2Z, L3X, L4X, L4Z = 43.5, 175.0, 175.0, 66.0, -53.0
MARGIN = 1.05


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
