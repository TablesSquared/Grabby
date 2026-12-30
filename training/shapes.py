from math import cos, pi, sin

import numpy as np
from scipy.spatial import ConvexHull

from training.common import Item

TRAIN_KINDS = ("cylinder", "box", "rounded_box", "cup", "bottle", "ellipse", "stack")
TEST_KINDS = ("mug", "tri_prism", "vase", "l_shape")


def _ring(n=24):
    a = np.linspace(0, 2 * pi, n, endpoint=False)
    return np.c_[np.cos(a), np.sin(a)]


def _rot(pts, yaw):
    c, s = cos(yaw), sin(yaw)
    return pts @ np.array([[c, s], [-s, c]])


def _quat_z(yaw):
    return [float(cos(yaw / 2)), 0.0, 0.0, float(sin(yaw / 2))]


def _hull(pts):
    return pts[ConvexHull(pts).vertices].astype(float)


def _prism_mesh(pts_mm, z0_mm, z1_mm):
    xy = pts_mm / 1000.0
    n = len(xy)
    verts = np.r_[np.c_[xy, np.full(n, z0_mm / 1000.0)], np.c_[xy, np.full(n, z1_mm / 1000.0)]]
    return {"type": "mesh", "vertices": verts, "pos": [0.0, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0]}


def _frustum_mesh(r0_mm, r1_mm, z0_mm, z1_mm, n=20):
    ring = _ring(n) / 1000.0
    verts = np.r_[np.c_[ring * r0_mm, np.full(n, z0_mm / 1000.0)], np.c_[ring * r1_mm, np.full(n, z1_mm / 1000.0)]]
    return {"type": "mesh", "vertices": verts, "pos": [0.0, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0]}


def _cyl(r_mm, z0_mm, z1_mm, cx=0.0, cy=0.0):
    h = z1_mm - z0_mm
    return {
        "type": "cylinder",
        "size": [float(r_mm / 1000.0), float(h / 2000.0), 0.0],
        "pos": [float(cx / 1000.0), float(cy / 1000.0), float((z0_mm + h / 2) / 1000.0)],
        "quat": [1.0, 0.0, 0.0, 0.0],
    }


def _box(wx_mm, wy_mm, z0_mm, z1_mm, cx=0.0, cy=0.0, yaw=0.0):
    h = z1_mm - z0_mm
    return {
        "type": "box",
        "size": [float(wx_mm / 2000.0), float(wy_mm / 2000.0), float(h / 2000.0)],
        "pos": [float(cx / 1000.0), float(cy / 1000.0), float((z0_mm + h / 2) / 1000.0)],
        "quat": _quat_z(yaw),
    }


def _frustum_vol(r0_mm, r1_mm, h_mm):
    return (pi * h_mm / 3.0) * (r0_mm * r0_mm + r0_mm * r1_mm + r1_mm * r1_mm) * 1e-9


def _fits(pts):
    span = np.ptp(pts, 0)
    return bool((span >= 25.0).all() and (span <= 78.0).all())


def _centre(pts, geoms):
    # [cheesecake] Shift footprint box middle to (0, 0)
    mid = (pts.min(0) + pts.max(0)) / 2.0
    dx, dy = mid / 1000.0
    for g in geoms:
        if g["type"] == "mesh":
            g["vertices"][:, 0] -= dx
            g["vertices"][:, 1] -= dy
        else:
            g["pos"][0] -= float(dx)
            g["pos"][1] -= float(dy)
    return pts - mid


def can() -> Item:
    r, h = 26.5, 135.0
    return Item("can", "cylinder", [_cyl(r, 0.0, h)], _ring(24) * r, h, 0.35, 0.6)


def make_item(rng: np.random.Generator, kind: str | None = None, kinds=TRAIN_KINDS) -> Item:
    if kind is None:
        kind = kinds[int(rng.integers(len(kinds)))]
    h = float(rng.uniform(90.0, 200.0))

    if kind == "cylinder":
        r = float(rng.uniform(12.5, 39.0))
        geoms, foot = [_cyl(r, 0.0, h)], _ring(24) * r
        vol = pi * r * r * h * 1e-9

    elif kind == "box":
        while True:
            w, d = rng.uniform(25.0, 78.0, 2)
            yaw = float(rng.uniform(0.0, pi))
            corners = _rot(np.array([[-w, -d], [w, -d], [w, d], [-w, d]]) / 2.0, yaw)
            if _fits(corners):
                break
        geoms, foot = [_box(w, d, 0.0, h, yaw=yaw)], _hull(corners)
        vol = w * d * h * 1e-9

    elif kind == "rounded_box":
        while True:
            w, d = rng.uniform(26.0, 78.0, 2)
            rc = float(rng.uniform(0.2, 0.45) * min(w, d))
            yaw = float(rng.uniform(0.0, pi))
            hx, hy = w / 2.0 - rc, d / 2.0 - rc
            pts = []
            for i, (cx, cy) in enumerate(((hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy))):
                a = np.linspace(i * pi / 2, (i + 1) * pi / 2, 5)
                pts.append(np.c_[cx + rc * np.cos(a), cy + rc * np.sin(a)])
            pts = _rot(np.vstack(pts), yaw)
            if _fits(pts):
                break
        foot = _hull(pts)
        geoms = [_prism_mesh(foot, 0.0, h)]
        vol = (w * d - (4.0 - pi) * rc * rc) * h * 1e-9

    elif kind == "cup":
        r_top = float(rng.uniform(14.5, 39.0))
        r_bot = float(rng.uniform(max(11.0, 0.52 * r_top), r_top - 2.0))
        geoms = [_frustum_mesh(r_bot, r_top, 0.0, h, 20)]
        foot = _ring(20) * r_top
        vol = _frustum_vol(r_bot, r_top, h)

    elif kind == "bottle":
        h = float(rng.uniform(110.0, 200.0))
        rb = float(rng.uniform(15.0, 39.0))
        rn = float(rng.uniform(max(6.0, 0.28 * rb), min(16.0, 0.55 * rb)))
        hb = float(rng.uniform(0.5, 0.68) * h)
        hs = float(rng.uniform(0.12, 0.22) * h)
        geoms = [_cyl(rb, 0.0, hb), _frustum_mesh(rb, rn, hb, hb + hs, 20), _cyl(rn, hb + hs, h)]
        foot = _ring(24) * rb
        vol = (pi * rb * rb * hb + pi * rn * rn * (h - hb - hs)) * 1e-9 + _frustum_vol(rb, rn, hs)

    elif kind == "ellipse":
        while True:
            rx, ry = rng.uniform(13.0, 39.0, 2)
            if max(rx, ry) / min(rx, ry) < 1.25:
                continue
            yaw = float(rng.uniform(0.0, pi))
            pts = _rot(_ring(24) * [rx, ry], yaw)
            if _fits(pts):
                break
        foot = _hull(pts)
        geoms = [_prism_mesh(foot, 0.0, h)]
        vol = pi * rx * ry * h * 1e-9

    elif kind == "stack":
        while True:
            r1, r2 = float(rng.uniform(14.0, 38.0)), float(rng.uniform(10.0, 38.0))
            if abs(r1 - r2) >= 5.0 and max(r1, r2) >= 12.5:
                break
        h1 = float(rng.uniform(0.35, 0.65) * h)
        geoms = [_cyl(r1, 0.0, h1), _cyl(r2, h1, h)]
        foot = _ring(24) * max(r1, r2)
        vol = pi * (r1 * r1 * h1 + r2 * r2 * (h - h1)) * 1e-9

    elif kind == "mug":
        h = float(rng.uniform(90.0, 150.0))
        while True:
            r = float(rng.uniform(19.0, 29.0))
            out = float(rng.uniform(10.0, min(18.0, 76.0 - 2.0 * r)))
            t = float(rng.uniform(6.0, 9.0))
            yaw = float(rng.uniform(0.0, 2 * pi))
            handle_xy = np.array([[r - 4.0, -t / 2], [r + out, -t / 2], [r + out, t / 2], [r - 4.0, t / 2]])
            pts = _rot(np.r_[_ring(24) * r, handle_xy], yaw)
            if _fits(pts):
                break
        z_lo, z_hi = 0.26 * h, 0.74 * h
        bar = out - t + 4.0
        bx = _rot(np.array([[r - 4.0 + bar / 2, 0.0]]), yaw)[0]
        vx = _rot(np.array([[r + out - t / 2, 0.0]]), yaw)[0]
        geoms = [
            _cyl(r, 0.0, h),
            _box(bar, t, z_lo - t / 2, z_lo + t / 2, bx[0], bx[1], yaw),
            _box(bar, t, z_hi - t / 2, z_hi + t / 2, bx[0], bx[1], yaw),
            _box(t, t, z_lo - t / 2, z_hi + t / 2, vx[0], vx[1], yaw),
        ]
        foot = _centre(_hull(pts), geoms)
        vol = (pi * r * r * h + (2 * bar + z_hi - z_lo) * t * t) * 1e-9

    elif kind == "tri_prism":
        while True:
            a0 = float(rng.uniform(0.0, 2 * pi))
            ang = np.array([a0, a0 + rng.uniform(1.5, 2.6), a0 + rng.uniform(3.7, 4.8)])
            rad = rng.uniform(16.0, 44.0, 3)
            pts = np.c_[rad * np.cos(ang), rad * np.sin(ang)]
            # [cheesecake] Skip sliver triangles
            area = 0.5 * abs(
                (pts[1, 0] - pts[0, 0]) * (pts[2, 1] - pts[0, 1]) - (pts[1, 1] - pts[0, 1]) * (pts[2, 0] - pts[0, 0])
            )
            edges = np.linalg.norm(np.roll(pts, -1, 0) - pts, axis=1)
            if _fits(pts) and 2.0 * area / edges.max() >= 20.0:
                break
        foot = _centre(_hull(pts), [])
        geoms = [_prism_mesh(foot, 0.0, h)]
        vol = area * h * 1e-9

    elif kind == "vase":
        h = float(rng.uniform(100.0, 200.0))
        rb = float(rng.uniform(16.0, 36.0))
        rt = float(rng.uniform(15.0, 38.0))
        rm = min(rb, rt)
        rw = float(rng.uniform(max(8.0, 0.35 * rm), 0.65 * rm))
        zw = float(rng.uniform(0.35, 0.65) * h)
        geoms = [_frustum_mesh(rb, rw, 0.0, zw, 20), _frustum_mesh(rw, rt, zw, h, 20)]
        foot = _ring(20) * max(rb, rt)
        vol = _frustum_vol(rb, rw, zw) + _frustum_vol(rw, rt, h - zw)

    elif kind == "l_shape":
        while True:
            t = float(rng.uniform(16.0, 26.0))
            l1 = float(rng.uniform(36.0, 65.0))
            l2 = float(rng.uniform(20.0, 44.0))
            yaw = float(rng.uniform(0.0, 2 * pi))
            c1 = np.array([[0.0, 0.0], [l1, 0.0], [l1, t], [0.0, t]])
            c2 = np.array([[0.0, t], [t, t], [t, t + l2], [0.0, t + l2]])
            pts = _rot(np.r_[c1, c2], yaw)
            if _fits(pts):
                break
        p1 = _rot(np.array([[l1 / 2, t / 2]]), yaw)[0]
        p2 = _rot(np.array([[t / 2, t + l2 / 2]]), yaw)[0]
        geoms = [_box(l1, t, 0.0, h, p1[0], p1[1], yaw), _box(t, l2, 0.0, h, p2[0], p2[1], yaw)]
        foot = _centre(_hull(pts), geoms)
        vol = (l1 * t + t * l2) * h * 1e-9

    else:
        raise ValueError(f"Unknown kind: {kind}")

    mass = float(np.clip(vol * rng.uniform(350.0, 1200.0), 0.02, 0.6))
    friction = float(rng.uniform(0.3, 0.9))
    return Item(kind, kind, geoms, foot, h, mass, friction)
