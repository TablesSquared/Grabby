import itertools
from math import cos, radians, sin

import cv2
import numpy as np
from scipy.optimize import differential_evolution, least_squares, minimize

from .armview import arm_pieces, fill
from .calib import CalibError, planned_robot, rough_lens

MIN_SPOTS = 6
NOT_SEEN = "The arm is not in the picture. Aim the camera at the robot, then try again"
# [cheesecake] Aim X, Y on the table, distance, turn, two tilts, zoom, then the hand mount's forward and up
LOW = [-200, -600, 500, -180, -40, -40, 0.9, -20, -20]
HIGH = [900, 600, 1800, 180, 40, 40, 1.12, 20, 20]
STEP = np.array([25, 25, 40, 4, 3, 3, 0.03, 8, 8])
# [cheesecake] Colour change that surely is the arm, and how much of it a covered pixel must show
CHANGE, NEED = 45, 0.3
# [cheesecake] Outline points in the picture that count as seeing the arm
ENOUGH = 60
# [cheesecake] The base and first joint hardly move, they show nothing
STILL = 4


class Looks:
    """Pictures of the arm at known poses, compared with its 3D model."""

    def __init__(self, poses, images, cfg, mount):
        self.poses, self.cfg, self.mount = poses, cfg, mount
        self.size = images[0].shape[1::-1]
        self.lens, self.table_z = rough_lens(images[0], cfg), cfg["setup"]["table_z"]
        self.thumb = cfg["hand"]["thumb_turn"] / 1000
        self.images, self.parts, self.change = images, {}, None

    def compare(self, s=8):
        """How much each picture differs from the usual one, small."""
        small = [cv2.resize(i, (self.size[0] // s, self.size[1] // s), interpolation=cv2.INTER_AREA) for i in self.images]
        small = self._even([cv2.GaussianBlur(i, (0, 0), 1).astype(np.float32) for i in small])
        self.change = np.minimum(np.abs(small - np.median(small, 0)).max(3) / CHANGE, 1) - NEED

    @staticmethod
    def _even(images):
        # [cheesecake] The camera changes its exposure by itself, bring all to one brightness
        images, middle = np.stack(images), np.median(images, 0)
        gain = np.median(middle[None] / np.maximum(images, 1), axis=(1, 2))
        return images * gain[:, None, None]

    def camera(self, v):
        """Rotation and shift from robot coordinates to the camera, and its focal length."""
        c, s = cos(radians(v[3])), sin(radians(v[3]))
        R = cv2.Rodrigues(np.radians([v[4], v[5], 0.0]))[0] @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array([[0.0, -1, 0], [-1, 0, 0], [0, 0, -1]])
        return R, np.array([0, 0, v[2]]) - R @ np.array([v[0], v[1], self.table_z]), self.lens["K"][0][0] * v[6]

    def _to_pixel(self, v, s):
        R, t, f = self.camera(v)
        middle = np.array(self.size) / 2

        def project(p):
            q = p @ R.T + t
            return (q[:, :2] / np.maximum(q[:, 2:], 1) * f + middle) / s - (0.5 - 0.5 / s)

        return project

    def _points(self, k):
        """All model points at this pose, how they move with the mount, and where each piece ends."""
        if k not in self.parts:
            now = arm_pieces(self.poses[k], self.mount, self.thumb)[STILL:]
            moved = arm_pieces(self.poses[k], {**self.mount, "forward": self.mount["forward"] + 1}, self.thumb)[STILL:]
            a, b = np.concatenate(now), np.concatenate(moved)
            self.parts[k] = a, b - a, np.cumsum([len(p) for p in now])[:-1]
        return self.parts[k]

    def mask(self, v, k, s):
        p, ahead, ends = self._points(k)
        if v[7] or v[8]:
            p = p + ahead * v[7] + np.array([0, 0, v[8]]) * ahead.any(1)[:, None]
        return fill(self._to_pixel(v, s)(p), ends, (self.size[0] // s, self.size[1] // s))

    def cost(self, v, s=8):
        """Lower = the model covers more of what changed and less of what did not."""
        got = sum(cv2.sumElems(cv2.multiply(c, self.mask(v, k, s), dtype=cv2.CV_32F))[0] for k, c in enumerate(self.change))
        return -got * s * s / len(self.change) / 1000 + 0.5 * ((v[6] - 1) / 0.04) ** 2 + 0.02 * (v[7] ** 2 + v[8] ** 2) / 100

    def polish(self, v, tell=lambda done: None):
        steps = itertools.count(1)
        start = np.vstack([v, v + np.diag(STEP)])
        return minimize(self.cost, v, method="Nelder-Mead", options={"initial_simplex": start, "maxiter": 400, "xatol": 0.05, "fatol": 1e-3, "adaptive": True}, callback=lambda _: tell(next(steps) / 400)).x


class Edges:
    """Fine fit: the model's outline against where the picture really changes from table to arm."""

    def __init__(self, looks, v=None, empty=None, known=None):
        self.looks = looks
        if v is None:
            self.empty, self.known = empty, known
            image = cv2.GaussianBlur(looks.images[0], (0, 0), 1.2).astype(np.float32)
            gain = np.median(empty[known]) / max(float(np.median(image[known])), 1)
            self.diff = [image * gain - empty]
            return
        images = looks._even([cv2.GaussianBlur(i, (0, 0), 1.2).astype(np.float32) for i in looks.images])
        arm = np.stack([cv2.dilate(looks.mask(v, k, 1), np.ones((41, 41), np.uint8)) for k in range(len(images))]) > 0
        seen = np.where(arm[..., None], np.nan, images)
        self.known = (~arm).sum(0) >= 3
        seen[:, ~self.known] = 0
        # [cheesecake] In strips, the median of all pictures at once needs too much memory
        empty = np.concatenate([np.nanmedian(seen[:, r : r + 90], 0) for r in range(0, seen.shape[1], 90)])
        self.empty, self.diff = empty.astype(np.float32), images - empty

    def outline(self, v, k):
        """Points on the model's outline in 3D, how they move with the mount, pixels, and the way out."""
        looks = self.looks
        p, ahead, ends = looks._points(k)
        project = looks._to_pixel(v, 1)
        up = ahead.any(1)[:, None] * np.array([0, 0, 1.0])
        px = project(p + ahead * v[7] + up * v[8])
        mask = fill(px, ends, looks.size)
        X, A, U, N = [], [], [], []
        for idx in np.split(np.arange(len(p)), ends):
            h = idx[cv2.convexHull(np.float32(px[idx]), returnPoints=False).ravel()]
            for i, j in zip(h, np.roll(h, -1)):
                d = px[j] - px[i]
                long = np.hypot(*d)
                if long < 1:
                    continue
                t = (np.arange(max(1, int(long / 5))) + 0.5)[:, None] / max(1, int(long / 5))
                n = np.array([d[1], -d[0]]) / long
                if n @ (px[i] - px[idx].mean(0)) < 0:
                    n = -n
                X.append(p[i] + (p[j] - p[i]) * t)
                A.append(ahead[i] + (ahead[j] - ahead[i]) * t)
                U.append(px[i] + d * t)
                N.append(np.repeat(n[None], len(t), 0))
        if not X:
            return (np.zeros((0, 3)),) * 2 + (np.zeros((0, 2)),) * 2
        X, A, U, N = map(np.concatenate, (X, A, U, N))
        W, H = looks.size
        out = np.int32(np.round(U + 2.5 * N))
        ok = (out >= 8).all(1) & (out[:, 0] < W - 8) & (out[:, 1] < H - 8)
        ok[ok] = (mask[out[ok, 1], out[ok, 0]] == 0) & self.known[out[ok, 1], out[ok, 0]]
        return X[ok], A[ok], U[ok], N[ok]

    def share(self, v, k, near=4):
        """Outline points in the picture, and the share of them that lie on a real edge."""
        _, _, U, N = self.outline(v, k)
        if len(U) < ENOUGH:
            return len(U), 0.0
        d, ok = self.match(k, U, N, 12)
        return len(U), float((ok & (np.abs(d) <= near)).mean())

    def match(self, k, U, N, r):
        """Signed distance along each normal to the outer edge of the change, and whether one was found."""
        off = np.arange(-r, r + 1, dtype=np.float32)
        at = np.float32(U[:, None] + N[:, None] * off[None, :, None])
        line = cv2.remap(self.diff[k], at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        g = np.abs(line[:, 2:] - line[:, :-2]).max(2)
        peak = g.max(1)
        # [cheesecake] The outermost strong edge, edges further in are between arm parts
        strong = (g >= 0.6 * peak[:, None]) & (g >= np.pad(g, ((0, 0), (1, 0)))[:, :-1]) & (g >= np.pad(g, ((0, 0), (0, 1)))[:, 1:])
        i = g.shape[1] - 1 - strong[:, ::-1].argmax(1)
        return off[1:-1][i], (peak > 12) & (i > 0) & (i < g.shape[1] - 1)

    def fit(self, v, ks, ranges=(40, 40, 28, 20, 16, 10, 10, 7, 7)):
        v = np.array(v, float)
        for r in ranges:
            rows = []
            for k in ks:
                X, A, U, N = self.outline(v, k)
                if not len(U):
                    continue
                d, ok = self.match(k, U, N, r)
                rows.append((X[ok], A[ok], (U + N * d[:, None])[ok], N[ok]))
            if sum(len(row[0]) for row in rows) < ENOUGH * len(ks) / 2:
                raise CalibError(NOT_SEEN)
            X, A, goal, N = map(np.concatenate, zip(*rows))
            up = A.any(1)[:, None] * np.array([0, 0, 1.0])

            def off(w):
                px = self.looks._to_pixel(w, 1)(X + A * w[7] + up * w[8])
                return np.r_[((px - goal) * N).sum(1), 60 * (w[6] - 1) / 0.04, 60 * w[7] / 15, 60 * w[8] / 15]

            v = least_squares(off, v, x_scale=STEP, loss="soft_l1", f_scale=1.5, max_nfev=15).x
        d = off(v)[:-3]
        return v, float(np.median(np.abs(d)))


def _rough(looks, seed=0, tell=lambda done: None):
    """Wide search. The arm's points must lie on changed pixels, and changed pixels near the arm's points."""
    s, pts, rng = 8, [], np.random.default_rng(seed)
    some = range(seed % 2, len(looks.poses), 2)
    for k in some:
        p, _, ends = looks._points(k)
        pts.append(np.concatenate([[q.mean(0), q[0], q[len(q) // 2]] for q in np.split(p, ends)]))
    P = np.stack(pts)
    change = np.stack([cv2.GaussianBlur(np.pad(c, 1, constant_values=-NEED), (0, 0), 2) for c in looks.change[some]])
    H, W = change.shape[1:]
    moved = []
    for c in change:
        px = np.argwhere(c > 0)[:, ::-1]
        if len(px) < 20:
            px = np.zeros((1, 2)) - 1e3
        moved.append(px[rng.integers(0, len(px), 50)])
    M = np.float32(np.stack(moved))
    MM, real = (M * M).sum(2)[:, :, None], M[:, :, 0] > 0
    look = np.arange(len(P))[:, None]
    middle = np.array(looks.size) / 2

    def bad(vs):
        out = []
        for v in vs.T:
            R, t, f = looks.camera(v)
            q = P @ R.T + t
            px = np.clip((q[..., :2] / np.maximum(q[..., 2:], 1) * f + middle) / s + 1, -500, 500).astype(np.float32)
            d = MM - 2 * M @ px.transpose(0, 2, 1) + (px * px).sum(2)[:, None]
            far = np.sqrt(np.maximum(d.min(2), 0))[real]
            at = np.int32(px)
            on = change[look, np.clip(at[..., 1], 0, H - 1), np.clip(at[..., 0], 0, W - 1)].mean()
            out.append(np.minimum(far, 30).mean() / 8 - on)
        return np.array(out)

    rounds = itertools.count(1)
    r = differential_evolution(bad, list(zip(LOW[:7], HIGH[:7])), popsize=20, maxiter=90, seed=seed, tol=1e-7, polish=False, vectorized=True, updating="deferred", callback=lambda _, convergence: tell(next(rounds) / 90))
    return np.r_[r.x, 0, 0]


def moved_in_view(images):
    """Whether the arm's moves show in the pictures at all."""
    small = Looks._even([cv2.GaussianBlur(cv2.resize(i, (320, 180), interpolation=cv2.INTER_AREA), (0, 0), 1).astype(np.float32) for i in images])
    return (np.ptp(small, 0).max(2) > CHANGE / 2).mean() > 0.01


def _on_table(looks, v, spots):
    """Where this camera places these pixels on the table, robot X-Y."""
    R, t, f = looks.camera(v)
    ray = np.c_[(spots - np.array(looks.size) / 2) / f, np.ones(len(spots))] @ R
    cam = -R.T @ t
    return (cam + ((looks.table_z - cam[2]) / ray[:, 2])[:, None] * ray)[:, :2]


def solve_camera(poses, images, cfg, mount, tell=lambda done: None):
    """Camera position, and the hand's place on the arm, from pictures of the arm at known poses. No markers.

    tell gets 0 to 1 while it works, and may raise to end it. Returns what to store, and the picture of the empty scene with the mask of where it is known.
    """
    if len(poses) < MIN_SPOTS:
        raise CalibError(f"Have {len(poses)} pictures of the arm, need {MIN_SPOTS}")
    if not moved_in_view(images):
        raise CalibError(NOT_SEEN)
    looks, every = Looks(poses, images, cfg, mount), list(range(len(poses)))
    looks.compare()
    threads = cv2.getNumThreads()
    # [cheesecake] Many tiny pictures, more threads only slow it down
    cv2.setNumThreads(1)
    try:
        # [cheesecake] The shares are measured run times
        part = lambda start, size: lambda done: tell(start + size * min(done, 1))
        v = looks.polish(min([_rough(looks, n, part(0.15 * n, 0.15)) for n in range(2)], key=looks.cost), part(0.3, 0.25))
        tell(0.55)
        edges = Edges(looks, v)
        tell(0.72)
        v, error = edges.fit(v, every)
        tell(0.9)
        seen = [edges.share(v, k) for k in every]
        good = [k for k in every if seen[k][0] >= ENOUGH and seen[k][1] >= 0.3]
        if len(good) < MIN_SPOTS:
            raise CalibError(f"The arm is clear in only {len(good)} of {len(poses)} pictures, need {MIN_SPOTS}. Aim the camera at the robot")
        # [cheesecake] Two halves of the pictures solved apart: how far they differ is the honest error
        a, b = (edges.fit(v, good[n::2], (10, 7, 7))[0] for n in (0, 1))
    finally:
        cv2.setNumThreads(threads)
    robot = planned_robot(cfg)
    lens = looks.lens
    f = looks.camera(v)[2]
    lens["K"][0][0] = lens["K"][1][1] = float(f)
    R, t, _ = looks.camera(v)
    # [cheesecake] The part of the table in front of the robot that the camera sees
    around = np.array([[r * cos(q), r * sin(q), looks.table_z] for r in (300, 450, 600) for q in np.radians(range(-60, 61, 30))])
    px = looks._to_pixel(v, 1)(around)
    px = px[((px > 0) & (px < looks.size)).all(1)]
    if len(px) < 4:
        raise CalibError("The table in front of the robot is not in the picture. Aim the camera at it")
    apart = float(np.linalg.norm(_on_table(looks, a, px) - _on_table(looks, b, px), axis=1).max())
    if error > 4 or apart > 12:
        raise CalibError(f"The result is not sure enough: {error:.1f} px off, {apart:.0f} mm between two halves of the pictures. Check that the camera is still and nothing else moves")
    Rr, tr = np.array(robot["R"], float), np.array(robot["t"], float)
    table = {"rvec": cv2.Rodrigues(R @ Rr)[0].ravel().tolist(), "tvec": (R @ tr + t).tolist()}
    learned = {
        "lens": lens, "table": table, "robot": robot, "v": v.tolist(), "error_px": error, "error_mm": apart, "spots": len(good),
        "mount": {"forward": float(mount["forward"] + v[7]), "up": float(mount["up"] + v[8])},
        "share": float(np.mean([seen[k][1] for k in good])),
    }
    return learned, (np.uint8(np.clip(edges.empty, 0, 255)), edges.known)


def arm_seen(img, pose, learned, scene, cfg, mount):
    """Outline points of the arm in this picture, and how well they fit, 1 = as well as while learning."""
    empty, known = scene
    # [cheesecake] v was solved against the mount set before learning
    looks = Looks([pose], [img], cfg, mount)
    edges = Edges(looks, None, empty.astype(np.float32), known)
    n, share = edges.share(np.array(learned["v"]), 0)
    return n, share / learned["share"]


def arm_mask(pose, learned, cfg, mount, size, s=4, whole=False):
    """Where the arm is in the picture at this pose. whole: with its base."""
    looks = Looks([pose], [np.zeros((size[1], size[0], 3), np.uint8)], cfg, mount)
    if whole:
        pieces = arm_pieces(pose, {**mount, **learned["mount"]}, looks.thumb)
        ends = np.cumsum([len(p) for p in pieces])[:-1]
        return fill(looks._to_pixel(learned["v"], s)(np.concatenate(pieces)), ends, (size[0] // s, size[1] // s))
    return looks.mask(learned["v"], 0, s)
