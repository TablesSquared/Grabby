import cv2
import numpy as np


class CalibError(Exception):
    pass


def _dict(name):
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def charuco_board(cfg):
    c = cfg["charuco"]
    return cv2.aruco.CharucoBoard(tuple(c["squares"]), c["square"], c["marker"], _dict(c["dictionary"]))


def find_charuco(img, cfg):
    corners, ids, _, _ = cv2.aruco.CharucoDetector(charuco_board(cfg)).detectBoard(img)
    return (corners, ids) if ids is not None and len(ids) >= 8 else None


def calibrate_lens(views, size, cfg, minimum=15):
    if len(views) < minimum:
        raise CalibError(f"Need at least {minimum} photos, have {len(views)}")
    board = charuco_board(cfg)
    obj, img = zip(*[board.matchImagePoints(c, i) for c, i in views])
    rms, K, dist, _, _ = cv2.calibrateCamera(obj, img, size, None, None)
    if not np.isfinite(rms) or rms > 1.5:
        raise CalibError(f"Lens error is {rms:.2f} px, too high. Take sharper, more tilted photos")
    return {"K": K.tolist(), "dist": dist.ravel().tolist(), "size": list(size), "rms": float(rms)}


def find_markers(img, cfg):
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(_dict(cfg["table"]["dictionary"]), p).detectMarkers(img)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}


def _centre(quad):
    # [cheesecake] Crossing of the diagonals = true centre, even in perspective
    a, b, c, d = [np.append(p, 1.0) for p in quad]
    p = np.cross(np.cross(a, c), np.cross(b, d))
    return p[:2] / p[2]


def marker_layout(cfg):
    return {int(k): np.array([*v, 0.0]) for k, v in cfg["table"]["markers"].items()}


def calibrate_table(img, lens, cfg, limit=5):
    layout, seen = marker_layout(cfg), find_markers(img, cfg)
    ids = sorted(set(layout) & set(seen))
    if len(ids) < 4:
        raise CalibError(f"Need 4 table markers in view, found {ids or 'none'}")
    K, dist = np.array(lens["K"]), np.array(lens["dist"])
    obj = np.array([layout[i] for i in ids])
    px = np.array([_centre(seen[i]) for i in ids])
    ok, rvec, tvec = cv2.solvePnP(obj, px, K, dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise CalibError("Could not work out the camera position from the markers")
    rvec, tvec = cv2.solvePnPRefineLM(obj, px, K, dist, rvec, tvec)
    view = View(lens, {"rvec": rvec.ravel().tolist(), "tvec": tvec.ravel().tolist()})
    if view.cam[2] <= 0:
        raise CalibError("Marker positions in config.yaml are mirrored. X is right and Y is away, seen from above")
    err = max(np.linalg.norm(view.to_table(p, 0)[:2] - o[:2]) for p, o in zip(px, obj))
    if err > limit:
        raise CalibError(f"Markers are {err:.1f} mm off their positions in config.yaml. Measure them again")
    return {"rvec": rvec.ravel().tolist(), "tvec": tvec.ravel().tolist(), "error_mm": float(err), "ids": ids}


def calibrate_robot(touched, cfg):
    """Rigid fit from table to robot frame. touched: marker id -> pointer tip XYZ in the robot frame."""
    layout = marker_layout(cfg)
    ids = sorted(int(i) for i in touched if int(i) in layout)
    if len(ids) < 3:
        raise CalibError(f"Touch at least 3 markers, have {len(ids)}")
    a = np.array([layout[i] for i in ids])
    b = np.array([touched[str(i)] for i in ids], float)
    ca, cb = a.mean(0), b.mean(0)
    if np.linalg.svd(a - ca)[1][1] < 20:
        raise CalibError("Touched markers are in a line. Use ones spread around the table")
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    t = cb - R @ ca
    err = float(np.linalg.norm((a @ R.T + t) - b, axis=1).max())
    if err > 5:
        raise CalibError(f"Touched points disagree by {err:.1f} mm. Touch the marker centres again")
    if R[2, 2] < 0.98:
        raise CalibError("Table comes out tilted over 10 degrees. Check the marker IDs you touched")
    return {"R": R.tolist(), "t": t.tolist(), "error_mm": err, "ids": ids}


def rough_lens(img, cfg):
    H, W = img.shape[:2]
    f = np.hypot(W, H) / 2 / np.tan(np.radians(cfg["camera"]["fov"] / 2))
    return {"K": [[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], "dist": [0, 0, 0, 0, 0]}


def planned_robot(cfg):
    s = cfg["setup"]
    return {"R": [[0, 1, 0], [-1, 0, 0], [0, 0, 1]], "t": [*s["origin"], s["table_z"]]}


def rough_calibration(img, cfg):
    """Good enough to map items, never to pick: maker's lens angle, visible markers, planned robot position."""
    lens = rough_lens(img, cfg)
    return {"lens": lens, "table": calibrate_table(img, lens, cfg, limit=20), "robot": planned_robot(cfg)}


class View:
    """Pixel, table (mm) and robot (mm) conversions."""

    def __init__(self, lens, table, robot=None):
        self.K, self.dist = np.array(lens["K"], float), np.array(lens["dist"], float)
        self.rvec, self.tvec = np.array(table["rvec"], float), np.array(table["tvec"], float)
        self.R = cv2.Rodrigues(self.rvec)[0]
        self.cam = -self.R.T @ self.tvec
        self.robot = (np.array(robot["R"]), np.array(robot["t"])) if robot else None

    def _rays(self, px):
        px = np.asarray(px, float).reshape(-1, 1, 2)
        n = cv2.undistortPoints(px, self.K, self.dist).reshape(-1, 2)
        return np.c_[n, np.ones(len(n))]

    def to_table(self, px, z):
        """Point(s) where the pixel's line of sight crosses height z above the table."""
        d = self._rays(px) @ self.R
        s = (z - self.cam[2]) / d[:, 2:3]
        out = self.cam + s * d
        return out[0] if np.ndim(px) == 1 else out

    def height(self, px, depth):
        """Height above the table of pixels with camera-axis depth in mm."""
        d = self._rays(px) @ self.R
        return self.cam[2] + d[:, 2] * np.asarray(depth, float)

    def table_depth(self, px):
        """Camera-axis depth the bare table would have at these pixels."""
        d = self._rays(px) @ self.R
        return -self.cam[2] / d[:, 2]

    def to_pixel(self, pts):
        p, _ = cv2.projectPoints(np.asarray(pts, float).reshape(-1, 3), self.rvec, self.tvec, self.K, self.dist)
        return p.reshape(-1, 2)

    def to_robot(self, pts):
        R, t = self.robot
        return np.asarray(pts, float) @ R.T + t

    def from_robot(self, pts):
        R, t = self.robot
        return (np.asarray(pts, float) - t) @ R
