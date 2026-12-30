from __future__ import annotations

import math
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from grabby.learned import Nudge, Placement, place
from grabby.grip import FINGERS_END, MORE
from grabby import armview
from training.common import Item, Result, Variation

MODEL_DIR = Path(__file__).parent / "model"
URDF = MODEL_DIR / "revo2_right_hand.urdf"
S = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
JOINTS = ("right_thumb_proximal_joint", "right_thumb_metacarpal_joint", "right_index_proximal_joint", "right_middle_proximal_joint", "right_ring_proximal_joint", "right_pinky_proximal_joint")
# [cheesecake] N m. Q's real fingertips read 6 to 7 N on a held can, about 70 mm from the joint
EFFORTS = (0.5, 0.5, 0.5, 0.5, 0.5, 0.5)


def _rot(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2), math.cos(y / 2), math.sin(y / 2)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def _quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=float).ravel())
    return q.tolist()


def _v(text):
    return np.fromstring(text or "0 0 0", sep=" ")


def _make_model(item, dt):
    root = ET.parse(URDF).getroot()
    _, glb_at = armview._model()
    links = {e.attrib["name"]: e for e in root.findall("link")}
    joints = root.findall("joint")
    children = {j.find("child").attrib["link"]: j for j in joints}
    parent_joints = {}
    for j in joints:
        parent_joints.setdefault(j.find("parent").attrib["link"], []).append(j)
    body_to_joint = {}
    xml = ET.Element("mujoco", model="revo2_pick")
    ET.SubElement(xml, "compiler", angle="radian", meshdir=str(MODEL_DIR), inertiafromgeom="true")
    ET.SubElement(xml, "option", timestep=str(dt), integrator="implicitfast", solver="Newton", iterations="30", tolerance="1e-9", cone="elliptic", impratio="10", gravity="0 0 -9.81")
    ET.SubElement(xml, "size", njmax="200", nconmax="200")
    asset = ET.SubElement(xml, "asset")
    for name in links:
        filename = "base_link.stl" if name == "right_hand_base_link" else name.removeprefix("right_").removesuffix("_link") + "_link.stl"
        path = MODEL_DIR / filename
        if path.exists():
            ET.SubElement(asset, "mesh", name=name, file=path.name)
    temp_meshes = []
    item_meshes = {}
    for i, geom in enumerate(item.geoms):
        if geom["type"] == "mesh":
            import trimesh

            mesh = trimesh.convex.convex_hull(np.asarray(geom["vertices"]))
            f = tempfile.NamedTemporaryFile(suffix=".stl", delete=False)
            f.close()
            mesh.export(f.name)
            temp_meshes.append(Path(f.name))
            item_meshes[i] = f"itemmesh_{i}"
            ET.SubElement(asset, "mesh", name=item_meshes[i], file=f.name)
    world = ET.SubElement(xml, "worldbody")
    ET.SubElement(world, "geom", name="table", type="plane", size="2 2 .02", pos="0 0 0", friction=".01 .01 .001", rgba=".25 .27 .3 1")
    root_name = "right_hand_base_link"
    root_parent = world
    root_specs = (("hand_x", "slide", "1 0 0"), ("hand_y", "slide", "0 1 0"), ("hand_z", "slide", "0 0 1"), ("hand_rx", "hinge", "1 0 0"), ("hand_ry", "hinge", "0 1 0"), ("hand_rz", "hinge", "0 0 1"))
    for name, typ, axis in root_specs:
        root_parent = ET.SubElement(root_parent, "body", name=name)
        ET.SubElement(root_parent, "inertial", pos="0 0 0", mass=".00001", diaginertia="1e-8 1e-8 1e-8")
        ET.SubElement(root_parent, "joint", name=name, type=typ, axis=axis, range="-2 2", damping="1" if typ == "slide" else ".1")
    hand = ET.SubElement(root_parent, "body", name="right_hand_base_link")

    def add_link(parent_xml, name):
        link = links[name]
        b = hand if name == root_name else ET.SubElement(parent_xml, "body", name=name)
        b.set("name", name)
        inertial = link.find("inertial")
        if inertial is not None:
            origin = inertial.find("origin")
            xyz = S @ _v(origin.attrib.get("xyz"))
            mass = float(inertial.find("mass").attrib["value"])
            I = inertial.find("inertia").attrib
            diag = S @ np.diag([float(I["ixx"]), float(I["iyy"]), float(I["izz"])]) @ S.T
            ET.SubElement(b, "inertial", pos=" ".join(map(str, xyz)), mass=str(mass), diaginertia=" ".join(map(str, np.diag(diag))))
        mesh = name
        if mesh in [e.attrib["name"] for e in asset.findall("mesh")]:
            ET.SubElement(b, "geom", type="mesh", mesh=mesh, contype="2", conaffinity="0", friction=".9 .01 .001", rgba=".65 .68 .72 1")
        if name != root_name:
            j = children[name]
            ori = j.find("origin")
            part = name.removeprefix("right_").removesuffix("_link")
            if part in glb_at:
                frame = glb_at[part]
                pos = S @ (frame[:3, 3] / 1000)
                rot = S @ frame[:3, :3] @ S.T
            else:
                pos = S @ _v(ori.attrib.get("xyz"))
                rot = S @ _rot(_v(ori.attrib.get("rpy"))) @ S.T
            b.set("pos", " ".join(map(str, pos)))
            b.set("quat", " ".join(map(str, _quat(rot))))
            axis = S @ _v(j.find("axis").attrib.get("xyz"))
            if j.attrib["type"] == "revolute":
                lim = j.find("limit").attrib
                body_to_joint[name] = j.attrib["name"]
                ET.SubElement(b, "joint", name=j.attrib["name"], type="hinge", axis=" ".join(map(str, axis)), range=f'{lim["lower"]} {lim["upper"]}', damping=".04", armature=".0001", frictionloss=".002")
            mimic = j.find("mimic")
            if mimic is not None:
                body_to_joint[name] = (mimic.attrib["joint"], float(mimic.attrib.get("multiplier", 1)))
        for j in parent_joints.get(name, []):
            add_link(b, j.find("child").attrib["link"])

    add_link(hand, root_name)
    # [cheesecake] Keep hand self contacts off; only item contacts use its collision bits.
    target = ET.SubElement(world, "body", name="item", pos="0 0 0")
    ET.SubElement(target, "freejoint", name="item_free")
    volumes = []
    for geom in item.geoms:
        if geom["type"] == "cylinder":
            volumes.append(math.pi * geom["size"][0] ** 2 * 2 * geom["size"][1])
        elif geom["type"] == "box":
            volumes.append(8 * np.prod(geom["size"]))
        elif geom["type"] == "mesh":
            import trimesh

            volumes.append(float(trimesh.convex.convex_hull(np.asarray(geom["vertices"])).volume))
        else:
            volumes.append(1.0)
    volumes = np.asarray(volumes, float)
    volumes /= volumes.sum()
    for i, geom in enumerate(item.geoms):
        attrs = {k: " ".join(map(str, np.asarray(v).ravel())) if k != "type" else str(v) for k, v in geom.items() if k in ("type", "size", "pos", "quat")}
        if geom["type"] == "mesh":
            # [cheesecake] Without a type MuJoCo makes it a ball
            attrs["type"] = "mesh"
            attrs.pop("vertices", None)
            attrs["mesh"] = item_meshes[i]
        attrs |= {"name": f"object_{i}", "contype": "1", "conaffinity": "2", "condim": "4", "friction": ".8 .01 .001", "mass": str(item.mass * volumes[i]), "rgba": ".8 .22 .12 1"}
        ET.SubElement(target, "geom", **attrs)
    actuators = ET.SubElement(xml, "actuator")
    for i, joint in enumerate(JOINTS):
        ET.SubElement(actuators, "position", name=f"motor{i}", joint=joint, kp="5", kv=".15", ctrlrange="0 1.57" if i == 1 else ("0 1.03" if i == 0 else "0 1.41"), forcerange=f"{-EFFORTS[i]} {EFFORTS[i]}")
    for i, (name, typ, _) in enumerate(root_specs):
        ET.SubElement(actuators, "position", name=f"base{i}", joint=name, kp="2000" if i < 3 else "100", kv="80" if i < 3 else "4", ctrlrange="-2 2", forcerange="-200 200" if i < 3 else "-30 30")
    eq = ET.SubElement(xml, "equality")
    for j in joints:
        mimic = j.find("mimic")
        if mimic is not None:
            ET.SubElement(eq, "joint", name=f"couple_{j.attrib['name']}", joint1=j.attrib["name"], joint2=mimic.attrib["joint"], polycoef=f"{mimic.attrib.get('offset', 0)} {mimic.attrib.get('multiplier', 1)} 0 0 0")
    try:
        model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    finally:
        for path in temp_meshes:
            path.unlink(missing_ok=True)
    return model, body_to_joint


class Sim:
    def __init__(self, item: Item, timestep=0.002):
        self.item = item
        self.model, self._joint_map = _make_model(item, timestep)
        self.data = mujoco.MjData(self.model)
        self._hand = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_hand_base_link")
        self._item = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "item")
        self._q = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS]
        self._dof = [self.model.jnt_dofadr[j] for j in self._q]
        self._act = list(range(6))
        self._base_act = list(range(6, 12))
        self._base_qpos = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"hand_{n}") for n in ("x", "y", "z", "rx", "ry", "rz")]
        self._base_qpos = [self.model.jnt_qposadr[j] for j in self._base_qpos]
        self._base_force = self.model.actuator_forcerange[:6].copy()
        self._base_item_mass = self.model.body_mass[self._item]
        self._base_item_inertia = self.model.body_inertia[self._item].copy()
        self._item_geoms = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"object_{i}") for i in range(len(item.geoms))]
        def hand_part(body):
            while body:
                if body == self._hand:
                    return True
                body = self.model.body_parentid[body]
            return False

        self._hand_geoms = [i for i in range(self.model.ngeom) if hand_part(self.model.geom_bodyid[i])]

    @staticmethod
    def _angle(p):
        p = np.clip(p, 0, 1000) / 1000
        return np.array([(.5 + .5 * p[0]) * 1.03, p[1] * 1.57, p[2] * 1.41, p[3] * 1.41, p[4] * 1.41, p[5] * 1.41])

    def pick(self, nudge=Nudge(), lowest=110.0, gap=3.0, wrap=None, variation=Variation(), placement: Placement | None = None, watch=None):
        m, d = self.model, self.data
        m.body_mass[self._item] = self._base_item_mass * variation.mass
        m.body_inertia[self._item] = self._base_item_inertia * variation.mass
        for geom_id in self._item_geoms:
            m.geom_friction[geom_id, 0] = self.item.friction * variation.friction
        for geom_id in self._hand_geoms:
            m.geom_friction[geom_id, 0] = self.item.friction * variation.friction
        m.actuator_forcerange[:6] = self._base_force * variation.strength
        mujoco.mj_setConst(m, d)
        mujoco.mj_resetData(m, d)
        p = placement if placement is not None else place(self.item.foot, self.item.height, lowest, gap, nudge, wrap)
        if not isinstance(p, Placement):
            raise TypeError("placement must be a Placement")
        shift = np.asarray(variation.shift, float) / 1000
        d.qpos[-7:] = [shift[0], shift[1], 0, 1, 0, 0, 0]
        home = [-p.slid[0] / 1000, -(p.slid[1] + 40) / 1000, p.grip / 1000, 0, 0, 0]
        for i, v in enumerate(home):
            d.ctrl[self._base_act[i]] = v
        d.ctrl[:6] = self._angle([0, 0, 0, 0, 0, 0])
        for i, v in zip(self._base_qpos, home):
            d.qpos[i] = v
        for i, v in zip(self._dof, self._angle([0, 0, 0, 0, 0, 0])):
            d.qpos[m.jnt_qposadr[m.dof_jntid[i]]] = v
        self._peak_load = 0.0
        mujoco.mj_forward(m, d)
        maxload = 0.0
        initial = d.xpos[self._item].copy()
        for k in range(10):
            self._step(watch, k)
        # [cheesecake] Slide to the planned point before any finger closes.
        slid = [-p.slid[0] / 1000, -p.slid[1] / 1000, home[2], 0, 0, 0]
        self._move(slid, 125, watch)
        moved_early = float(np.linalg.norm((d.xpos[self._item] - initial)[:2]) * 1000)
        if p.wrap:
            # [cheesecake] Press the can onto the palm, then swing, then close index, middle and thumb.
            pressed = [home[0], -p.pressed[1] / 1000, home[2], 0, 0, 0]
            self._move(pressed, 75, watch)
        pose = np.array([50, 1000, 480, 570, 0, 0], float) if p.wrap else self._pinch_pose(np.ptp(self.item.foot, axis=0)[1])
        pose[1] = np.clip(pose[1] + nudge.turn, 0, 1000)
        if p.wrap:
            order = [(1, pose[1]), (2, 700), (3, 750), (0, 1000)]
            for j, value in order:
                d.ctrl[j] = self._angle([pose[0], pose[1], pose[2], pose[3], 0, 0])[j]
                if j == 1:
                    d.ctrl[j] = value / 1000 * 1.57
                elif j >= 2:
                    d.ctrl[j] = value / 1000 * 1.41
                for k in range(130):
                    self._step(watch, k)
            squeeze = np.clip(np.array([1000 + nudge.thumb, 1000 + nudge.turn, 1000 + nudge.index, 1000 + nudge.middle, 0, 0]), 0, 1000)
            for j in (0, 1, 2, 3):
                d.ctrl[j] = self._angle(squeeze)[j]
        else:
            d.ctrl[1] = self._angle([0, pose[1], 0, 0, 0, 0])[1]
            for k in range(130):
                self._step(watch, k)
            ends = np.clip([pose[0] + MORE[0] + nudge.thumb, max(pose[2] + MORE[2], FINGERS_END) + nudge.index, max(pose[3] + MORE[3], FINGERS_END) + nudge.middle], 0, 1000)
            for j in (2, 3, 0):
                target = pose.copy()
                target[{2: 2, 3: 3, 0: 0}[j]] = ends[{2: 1, 3: 2, 0: 0}[j]]
                d.ctrl[j] = self._angle(target)[j]
                for k in range(130):
                    self._step(watch, k)
        for k in range(150):
            self._step(watch, k)
        held_pos = d.xipos[self._item] - d.xpos[self._hand]
        lifted_pose = [slid[0], slid[1], slid[2] + .1, 0, 0, 0]
        self._move(lifted_pose, 250, watch)
        self._move([lifted_pose[0], lifted_pose[1] + .012, lifted_pose[2] - .008, 0, 0, 0], 50, watch)
        self._move([lifted_pose[0], lifted_pose[1] - .012, lifted_pose[2] + .008, 0, 0, 0], 50, watch)
        end = d.xpos[self._item].copy()
        lifted = float(end[2] * 1000)
        slip = float(np.linalg.norm(d.xipos[self._item] - d.xpos[self._hand] - held_pos) * 1000)
        contacts = any((c.geom1 in self._item_geoms and c.geom2 in self._hand_geoms) or (c.geom2 in self._item_geoms and c.geom1 in self._hand_geoms) for c in (d.contact[i] for i in range(d.ncon)))
        maxload = self._peak_load
        q = d.xquat[self._item]
        z_axis = np.array([2 * (q[1] * q[3] + q[0] * q[2]), 2 * (q[2] * q[3] - q[0] * q[1]), 1 - 2 * (q[1] ** 2 + q[2] ** 2)])
        tilt = float(math.degrees(math.acos(np.clip(z_axis[2], -1, 1))))
        fingers = [float(np.clip(d.qpos[m.jnt_qposadr[j]] / r * 1000, 0, 1000)) for j, r in zip(self._q, (1.03, 1.57, 1.41, 1.41, 1.41, 1.41))]
        fingers[0] = max(0, (fingers[0] - 500) * 2)
        return Result(bool(lifted >= 70 and contacts), lifted, tilt, moved_early, slip, fingers, maxload, "" if lifted >= 70 and contacts else "item not retained")

    def _step(self, watch, i):
        mujoco.mj_step(self.model, self.data)
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            first, second = contact.geom1, contact.geom2
            if (first in self._item_geoms and second in self._hand_geoms) or (second in self._item_geoms and first in self._hand_geoms):
                force = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, index, force)
                self._peak_load = max(self._peak_load, float(np.linalg.norm(force[:3])))
        if watch is not None and i % 8 == 0:
            watch(self.model, self.data)

    def _move(self, target, steps, watch):
        start = np.array([self.data.ctrl[i] for i in self._base_act])
        target = np.asarray(target, float)
        for k in range(steps):
            t = (k + 1) / steps
            blend = t * t * t * (10 + t * (-15 + 6 * t))
            pose = start + (target - start) * blend
            for i, value in zip(self._base_act, pose):
                self.data.ctrl[i] = value
            self._step(watch, k)

    @staticmethod
    def _pinch_pose(width):
        if width <= 30:
            return np.array([0, 900, 300, 380, 0, 0], float)
        if width <= 48:
            return np.array([0, 900, 170, 230, 0, 0], float)
        return np.array([0, 900, 100, 160, 0, 0], float)
