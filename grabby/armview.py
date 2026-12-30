import json
import struct
from functools import lru_cache
from math import cos, radians, sin
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import ConvexHull

from .kinematics import ik

MODEL = Path(__file__).parent / "static" / "model" / "robot.glb"
# [cheesecake] Moving part: the part it sits on
PARENT = {"base": None, "j1": "base", "j2_1": "j1", "j3_1": "j2_1", "j4_1": "j3_1", "j2_2": "j1", "j3_2": "j2_2", "j4_2": "j3_2", "hand": "j4_1", "thumb_metacarpal": "hand", "thumb_proximal": "thumb_metacarpal", "thumb_distal": "thumb_proximal"}
FINGERS = ("index", "middle", "ring", "pinky")
for _f in FINGERS:
    PARENT[f"{_f}_proximal"], PARENT[f"{_f}_distal"] = "hand", f"{_f}_proximal"
HAND = [p for p in PARENT if p.startswith(("hand", "thumb", *FINGERS))]
# [cheesecake] The real thumb leans forward when open, like the model bent this far. Fitted to camera pictures
THUMB_REST = 0.5
# [cheesecake] Flange face in the last arm part, model height of the robot's zero
FLANGE = np.array([66.0, 17.0, -53.0])
ZERO = 228.0
# [cheesecake] Hand model axes on the arm: fingers forward, thumb up, palm left
SIDEWAYS = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)
# [cheesecake] 3D printed bracket, mm from the flange: ahead, left, up
BRACKET = np.array([[f, s, u] for f in (-22, 34) for s in (-24, 24) for u in (22, 96)], float)


@lru_cache(1)
def _model():
    """Convex pieces of each moving part in its own axes, and where each part sits on its parent. mm."""
    raw = MODEL.read_bytes()
    n = struct.unpack_from("<I", raw, 12)[0]
    doc, data = json.loads(raw[20 : 20 + n]), raw[28 + n :]
    pieces, at = {k: [] for k in PARENT}, {}

    def walk(i, part, M):
        node = doc["nodes"][i]
        local = np.array(node.get("matrix", np.eye(4).ravel()), float).reshape(4, 4).T
        name, M = node.get("name", ""), M @ local
        if name in PARENT and name != "base":
            at[name] = M.copy()
            at[name][:3, 3] *= 1000
            part, M = name, np.eye(4)
        for p in doc["meshes"][node["mesh"]]["primitives"] if "mesh" in node else []:
            a = doc["accessors"][p["attributes"]["POSITION"]]
            v = doc["bufferViews"][a["bufferView"]]
            pts = np.frombuffer(data, "<f4", a["count"] * 3, v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, 3)
            pts = (pts @ M[:3, :3].T + M[:3, 3]) * 1000
            pieces[part].append(_thin(pts))
        for c in node.get("children", []):
            walk(c, part, M)

    for r in doc["scenes"][0]["nodes"]:
        walk(r, "base", np.eye(4))
    return pieces, at


def _thin(pts, n=60):
    # [cheesecake] Outermost point in n directions is close enough to the full shape
    k = np.arange(n) + 0.5
    up, turn = np.arccos(1 - 2 * k / n), np.pi * (1 + 5**0.5) * k
    d = np.c_[np.cos(turn) * np.sin(up), np.sin(turn) * np.sin(up), np.cos(up)]
    pts = pts[ConvexHull(pts, qhull_options="QJ").vertices]
    return pts[np.unique((pts @ d.T).argmax(0))]


def _turn(axis, a):
    c, s = cos(a), sin(a)
    M = np.eye(4)
    M[:3, :3] = {"x": [[1, 0, 0], [0, c, -s], [0, s, c]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]], "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis]
    return M


def _hand_spin(p):
    """Hand position 0-1000 to joint turns, limits from BrainCo's model."""
    bend = "x", (THUMB_REST + (1 - THUMB_REST) * p[0] / 1000) * 1.03
    out = {"thumb_metacarpal": ("z", -p[1] / 1000 * 1.57), "thumb_proximal": bend, "thumb_distal": bend}
    for f, v in zip(FINGERS, p[2:]):
        out[f + "_proximal"], out[f + "_distal"] = ("y", v / 1000 * 1.41), ("y", v / 1000 * 1.41 * 1.155)
    return out


def hand_pieces(p):
    """[(part, convex piece)] of the hand alone at finger positions p, from the wrist: forward, left, up. mm."""
    pieces, at = _model()
    spin, where, out = _hand_spin(p), {"hand": np.eye(4)}, []
    where["hand"][:3, :3] = SIDEWAYS
    for part in HAND:
        if part != "hand":
            where[part] = where[PARENT[part]] @ at[part] @ _turn(*spin[part])
        T = where[part]
        out += [(part, q @ T[:3, :3].T + T[:3, 3]) for q in pieces[part]]
    return out


def arm_pieces(pose, mount, thumb=0.4):
    """Convex pieces of the whole robot at this flange pose, robot coordinates, mm. Base first."""
    pieces, at = _model()
    j1, j2, j3, _ = (radians(v) for v in ik(*pose))
    spin = {"j1": ("z", j1), "j2_1": ("y", j2), "j3_1": ("y", j3 - j2), "j4_1": ("y", -j3), "j2_2": ("y", j2), "j3_2": ("y", -j2), "j4_2": ("y", j3)}
    spin |= _hand_spin((0, 1000 * thumb, 0, 0, 0, 0))
    # [cheesecake] The J1 axis is the robot's X0 Y0
    M = np.eye(4)
    M[:3, 3] = [-at["j1"][0, 3], 0, -ZERO]
    where, out = {"base": M}, []
    for part, parent in PARENT.items():
        if part == "hand":
            r, t, w = (radians(mount[k]) for k in ("roll", "tilt", "turn"))
            R = _turn("z", w) @ _turn("y", t)
            R[:3, :3] = R[:3, :3] @ cv2.Rodrigues(np.array([r, 0.0, 0.0]))[0] @ SIDEWAYS
            R[:3, 3] = FLANGE + [mount["forward"], mount["side"], mount["up"]]
            where[part] = where[parent] @ R
        elif parent:
            where[part] = where[parent] @ at[part] @ _turn(*spin[part])
        T = where[part]
        out += [p @ T[:3, :3].T + T[:3, 3] for p in pieces[part]]
        if part == "j4_1":
            out.append((BRACKET + FLANGE) @ T[:3, :3].T + T[:3, 3])
    return out


def fill(px, ends, size):
    """Mask of convex pieces in a picture of (width, height). Their pixels come in one list, split at ends."""
    mask = np.zeros(size[::-1], np.uint8)
    # [cheesecake] Sixteenths of a pixel, for smooth scores while searching
    px = np.int32(np.clip(px, -9e3, 9e3) * 16)
    for p in np.split(px, ends):
        cv2.fillConvexPoly(mask, cv2.convexHull(p), 1, cv2.LINE_8, 4)
    return mask
