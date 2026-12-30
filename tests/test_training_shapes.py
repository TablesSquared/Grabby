import sys
import types
from math import degrees
from pathlib import Path

import cv2
import mujoco
import numpy as np
import pytest
from PIL import Image
from scipy.spatial import ConvexHull

from grabby.learned import ACTIONS, FEATURES, Nudge, Policy
from training import view
from training.common import Result
from training.shapes import TEST_KINDS, TRAIN_KINDS, can, make_item


def _compile_item(item):
    meshes, geoms_xml = [], []
    for i, g in enumerate(item.geoms):
        p = " ".join(f"{v:.6f}" for v in g.get("pos", (0.0, 0.0, 0.0)))
        q = " ".join(f"{v:.6f}" for v in g.get("quat", (1.0, 0.0, 0.0, 0.0)))
        if g["type"] == "mesh":
            vstr = " ".join(f"{v:.6f}" for v in np.asarray(g["vertices"], float).ravel())
            meshes.append(f'<mesh name="m{i}" vertex="{vstr}"/>')
            geoms_xml.append(f'<geom type="mesh" mesh="m{i}" pos="{p}" quat="{q}" density="1000" friction="{item.friction:.3f}"/>')
        else:
            s = " ".join(f"{v:.6f}" for v in g["size"])
            geoms_xml.append(f'<geom type="{g["type"]}" size="{s}" pos="{p}" quat="{q}" density="1000" friction="{item.friction:.3f}"/>')

    xml = f"""
    <mujoco>
      <asset>{"".join(meshes)}</asset>
      <worldbody>
        <light pos="0 0 1"/>
        <geom type="plane" size="1 1 0.1" friction="{item.friction:.3f}"/>
        <body pos="0 0 0">
          <freejoint/>
          {"".join(geoms_xml)}
        </body>
      </worldbody>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    scale = item.mass / m.body_mass[1]
    m.body_mass[1] *= scale
    m.body_inertia[1] *= scale
    return m


def _compiled_points_mm(m, d):
    pts = []
    ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    circle = np.c_[np.cos(ang), np.sin(ang)]
    for g in range(1, m.ngeom):
        pos = d.geom_xpos[g]
        mat = d.geom_xmat[g].reshape(3, 3)
        sz = m.geom_size[g]
        typ = m.geom_type[g]
        if typ == mujoco.mjtGeom.mjGEOM_CYLINDER:
            local = np.r_[np.c_[circle * sz[0], np.full(48, -sz[1])], np.c_[circle * sz[0], np.full(48, sz[1])]]
        elif typ == mujoco.mjtGeom.mjGEOM_BOX:
            local = np.array([[sx, sy, sz_] for sx in (-sz[0], sz[0]) for sy in (-sz[1], sz[1]) for sz_ in (-sz[2], sz[2])])
        elif typ == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            adr, num = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            local = m.mesh_vert[adr : adr + num]
        else:
            raise AssertionError(f"Unexpected geom type {typ}")
        pts.append(local @ mat.T + pos)
    return np.vstack(pts) * 1000.0


def _sample_boundary(poly, n_per_edge=8):
    nxt = np.roll(poly, -1, axis=0)
    t = np.linspace(0.0, 1.0, n_per_edge, endpoint=False)[:, None, None]
    return (poly[None] * (1.0 - t) + nxt[None] * t).reshape(-1, 2)


def _outline_diff_mm(a, b):
    # [cheesecake] Bidirectional max distance between polygon boundaries
    a32, b32 = np.float32(a), np.float32(b)
    d1 = max(abs(cv2.pointPolygonTest(b32, (float(x), float(y)), True)) for x, y in _sample_boundary(a))
    d2 = max(abs(cv2.pointPolygonTest(a32, (float(x), float(y)), True)) for x, y in _sample_boundary(b))
    return max(d1, d2)


def _check_item(item):
    assert 90.0 <= item.height <= 200.0
    span = np.ptp(item.foot, 0)
    assert (span >= 25.0).all() and (span <= 78.0).all()
    assert 0.02 <= item.mass <= 0.6
    assert 0.3 <= item.friction <= 0.9
    assert np.allclose((item.foot.min(0) + item.foot.max(0)) / 2.0, 0.0, atol=1e-6)
    assert len(ConvexHull(item.foot).vertices) == len(item.foot)

    for g in item.geoms:
        if g["type"] == "mesh":
            verts = np.asarray(g["vertices"], float)
            assert verts.ndim == 2 and verts.shape[1] == 3
            assert g.get("pos", [0, 0, 0]) == [0.0, 0.0, 0.0]
            assert g.get("quat", [1, 0, 0, 0]) == [1.0, 0.0, 0.0, 0.0]
            assert len(ConvexHull(verts).vertices) == len(verts)

    m = _compile_item(item)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    pts = _compiled_points_mm(m, d)
    assert abs(pts[:, 2].min()) < 0.5
    assert abs(pts[:, 2].max() - item.height) < 1.0
    compiled_foot = pts[ConvexHull(pts[:, :2]).vertices, :2]
    assert _outline_diff_mm(compiled_foot, item.foot) < 1.5

    # [cheesecake] Leave item alone on plane for 1 s
    for _ in range(500):
        mujoco.mj_step(m, d)
    mat = d.xmat[1].reshape(3, 3)
    lean = degrees(np.arccos(np.clip(mat[2, 2], -1.0, 1.0)))
    assert lean < 3.0
    assert d.qpos[2] > -0.002 and abs(d.qpos[2]) < 0.002


def test_kinds_disjoint():
    assert isinstance(TRAIN_KINDS, tuple) and isinstance(TEST_KINDS, tuple)
    assert set(TRAIN_KINDS).isdisjoint(TEST_KINDS)


def test_can():
    item = can()
    assert item.kind == "cylinder"
    assert item.height == 135.0
    assert item.mass == 0.35
    assert item.friction == 0.6
    assert np.allclose(np.ptp(item.foot, 0), 53.0, atol=0.1)
    _check_item(item)


@pytest.mark.parametrize("kind", TRAIN_KINDS + TEST_KINDS)
def test_all_kinds_many_seeds(kind):
    for seed in range(25):
        _check_item(make_item(np.random.default_rng(seed), kind=kind))


def test_default_kinds_selection():
    for seed in range(20):
        item = make_item(np.random.default_rng(seed))
        assert item.kind in TRAIN_KINDS
        _check_item(item)
        item_t = make_item(np.random.default_rng(seed), kinds=TEST_KINDS)
        assert item_t.kind in TEST_KINDS
        _check_item(item_t)


def test_same_seed_gives_same_item():
    for kind in TRAIN_KINDS + TEST_KINDS:
        a = make_item(np.random.default_rng(42), kind=kind)
        b = make_item(np.random.default_rng(42), kind=kind)
        assert (a.name, a.kind, a.height, a.mass, a.friction) == (b.name, b.kind, b.height, b.mass, b.friction)
        assert np.array_equal(a.foot, b.foot)
        assert len(a.geoms) == len(b.geoms)
        for ga, gb in zip(a.geoms, b.geoms):
            assert ga["type"] == gb["type"]
            if ga["type"] == "mesh":
                assert np.array_equal(ga["vertices"], gb["vertices"])
            else:
                assert ga == gb


def test_view_save_and_policy(tmp_path, monkeypatch):
    seen_nudges = []

    class FakeSim:
        def __init__(self, item, timestep=0.002):
            self.item = item
            self.dt = timestep

        def pick(self, nudge=Nudge(), lowest=110.0, gap=3.0, wrap=None, variation=None, watch=None):
            seen_nudges.append(nudge)
            m = _compile_item(self.item)
            d = mujoco.MjData(m)
            for _ in range(60):
                mujoco.mj_step(m, d)
                if watch is not None:
                    watch(m, d)
            return Result(True, 100.0, 0.5, 0.0, 0.0)

    fake_mod = types.SimpleNamespace(Sim=FakeSim)
    monkeypatch.setitem(sys.modules, "training.sim", fake_mod)

    out_gif = tmp_path / "out.gif"
    view.main(["--kind", "bottle", "--seed", "1", "--save", str(out_gif)])
    assert out_gif.exists() and out_gif.stat().st_size > 0
    with Image.open(out_gif) as im:
        assert getattr(im, "n_frames", 1) >= 2
    assert seen_nudges[-1] == Nudge()

    dummy = Policy([(np.zeros((FEATURES, ACTIONS)), np.full(ACTIONS, 0.5))], np.zeros(FEATURES), np.ones(FEATURES))
    monkeypatch.setattr(Policy, "load", classmethod(lambda cls: dummy))
    out_gif2 = tmp_path / "out_pol.gif"
    view.main(["--kind", "can", "--policy", "--seed", "1", "--save", str(out_gif2)])
    assert out_gif2.exists()
    assert seen_nudges[-1].along > 0

    synced = []

    class FakeViewer:
        def is_running(self):
            return True

        def sync(self):
            synced.append(1)

        def close(self):
            synced.append("closed")

    monkeypatch.setattr("mujoco.viewer.launch_passive", lambda m, d: FakeViewer())
    view.main(["--kind", "mug", "--seed", "2"])
    assert synced and synced[-1] == "closed"
