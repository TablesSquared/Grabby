import cv2
import numpy as np

from .calib import View, _dict, marker_layout

COLORS = {"red": (40, 40, 200), "blue": (190, 90, 30), "green": (60, 150, 50), "yellow": (40, 200, 230)}


class SimWorld:
    """Fake table, camera and objects. Objects follow the hand when it closes on them."""

    show_markers = True

    def __init__(self, cfg, seed=0):
        self.cfg = cfg
        c = cfg["camera"]
        self.size = (c["width"], c["height"])
        self.lens = {"K": [[1100, 0, self.size[0] / 2], [0, 1100, self.size[1] / 2], [0, 0, 1]], "dist": [0.05, -0.08, 0, 0, 0]}
        R = cv2.Rodrigues(np.radians([3.0, -2.0, 1.0]))[0] @ np.diag([1.0, -1.0, -1.0])
        cam = np.array([200.0, 100.0, 760.0])
        table = {"rvec": cv2.Rodrigues(R)[0].ravel(), "tvec": -R @ cam}
        # [cheesecake] Table X runs along robot -Y, table top 140 mm below the robot origin
        robot = {"R": [[0, 1, 0], [-1, 0, 0], [0, 0, 1]], "t": [190, 200, -140]}
        self.view = View(self.lens, table, robot)
        self.rng = np.random.default_rng(seed)
        self.objects = {
            "red": dict(pos=np.array([120.0, 120.0, 0.0]), size=(50, 30, 60), yaw=25.0),
            "blue": dict(pos=np.array([210.0, 80.0, 0.0]), size=(40, 40, 25), yaw=0.0),
            "green": dict(pos=np.array([300.0, 130.0, 0.0]), size=(35, 70, 90), yaw=-40.0),
        }
        self.held = None
        self.closed = 0.0
        self.pose = tuple(cfg["arm"]["home"])
        self.track = None  # [cheesecake] Reads the pose when the arm is not simulated here

    def grasp_point(self):
        h = self.cfg["hand"]
        a = np.radians(self.pose[3])
        ox, oy = h["offset"]
        x = self.pose[0] + ox * np.cos(a) - oy * np.sin(a)
        y = self.pose[1] + ox * np.sin(a) + oy * np.cos(a)
        return self.view.from_robot([x, y, self.pose[2] - h["length"]])

    def arm_moved(self, pose):
        self.pose = pose
        if self.held:
            name, off = self.held
            self.objects[name]["pos"] = self.grasp_point() + off

    def hand_moved(self, closed):
        self.closed = closed
        if self.track:
            self.arm_moved(self.track())
        if closed < 0.5:
            if self.held:
                self.objects[self.held[0]]["pos"][2] = 0
            self.held = None
            return
        g = self.grasp_point()
        for name, o in self.objects.items():
            d = g - o["pos"]
            if np.hypot(*d[:2]) < 12 and 0 < d[2] < o["size"][2]:
                self.held = (name, o["pos"] - g)
                return

    def _corners(self, o):
        w, d, h = o["size"]
        a = np.radians(o["yaw"])
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        flat = np.array([[-w, -d], [w, -d], [w, d], [-w, d]]) / 2
        if o.get("round"):
            ring = np.linspace(0, 2 * np.pi, 32, endpoint=False)
            flat = np.c_[np.cos(ring) * w, np.sin(ring) * d] / 2
        flat = flat @ R.T + o["pos"][:2]
        n, z = len(flat), o["pos"][2]
        return np.r_[np.c_[flat, np.full(n, z)], np.c_[flat, np.full(n, z + h)]]

    def _render(self):
        W, H = self.size
        img = np.full((H, W, 3), (165, 175, 180), np.uint8)
        s = self.cfg["table"]["marker_size"]
        d = _dict(self.cfg["table"]["dictionary"])
        for i, c in marker_layout(self.cfg).items() if self.show_markers else ():
            m = cv2.copyMakeBorder(cv2.aruco.generateImageMarker(d, i, 240), 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
            k = s / 2 * 360 / 240
            quad = self.view.to_pixel(c + np.array([[-k, k, 0], [k, k, 0], [k, -k, 0], [-k, -k, 0]]))
            M = cv2.getPerspectiveTransform(np.float32([[0, 0], [360, 0], [360, 360], [0, 360]]) - 0.5, np.float32(quad))
            warped = cv2.warpPerspective(m, M, (W, H), flags=cv2.INTER_AREA)
            mask = cv2.warpPerspective(np.full_like(m, 255), M, (W, H)) > 127
            img[mask] = warped[mask, None]
        depth = self.view.table_depth(np.stack(np.meshgrid(range(0, W, 8), range(0, H, 8)), -1).reshape(-1, 2))
        depth = cv2.resize(depth.reshape(H // 8, W // 8).astype(np.float32), (W, H))
        for name, o in sorted(self.objects.items(), key=lambda kv: kv[1]["pos"][2] + kv[1]["size"][2]):
            c = self._corners(o)
            px = self.view.to_pixel(c).astype(np.int32)
            col = np.array(COLORS[name])
            cv2.fillConvexPoly(img, cv2.convexHull(px), (col * 0.6).tolist())
            cv2.fillConvexPoly(img, px[len(px) // 2 :], col.tolist())
            top_depth = float((self.view.R @ c[len(c) // 2 :].mean(0) + self.view.tvec)[2])
            cv2.fillConvexPoly(depth, cv2.convexHull(px), top_depth)
        return img, depth

    def read(self):
        img, _ = self._render()
        noise = self.rng.normal(0, 3, img.shape)
        return np.clip(img + noise, 0, 255).astype(np.uint8)

    def depth(self):
        # [cheesecake] Wrong scale and tilt on purpose, like a single-camera depth model
        _, d = self._render()
        H, W = d.shape
        tilt = 0.8 + 0.06 * np.linspace(-1, 1, W)[None] - 0.04 * np.linspace(-1, 1, H)[:, None]
        return d * tilt + self.rng.normal(0, 1.5, d.shape)

    def close(self):
        pass
