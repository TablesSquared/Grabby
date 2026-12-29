import time

import cv2
import numpy as np
import pytest

from jamesarm.experimental import SideWorld
from jamesarm.grasp import GraspError, item_outline
from jamesarm.shape import fit_item

ITEMS = {
    "square": [("cuboid", (50, 50, 130))],
    "oblong": [("cuboid", (55, 45, 130)), ("cuboid", (75, 50, 150))],
    "round": [("cylinder", (65, 65, 110)), ("cylinder", (55, 55, 160))],
}
SPOTS = [((90, 60), 20), ((200, 100), 0), ((310, 70), 55), ((60, 160), -35)]
# [cheesecake] "off" sees the items lean, "over" is nearly straight above some of them
CAMERAS = {"off": ((600, -60, 1150), 0), "side": ((520, 60, 1200), 75), "over": ((450, 40, 1250), 170)}
# [cheesecake] Measured worst height error of the best shape, mm, per camera
BEST_HEIGHT = {"off": 12, "side": 65, "over": 65}


@pytest.fixture
def world(cfg):
    return SideWorld(cfg)


def points(world, kind, size, pos, yaw):
    if kind == "cuboid":
        return world._corners(dict(pos=np.array([*pos, 0.0]), size=size, yaw=yaw))
    a = np.linspace(0, 2 * np.pi, 72)
    ring = np.c_[np.cos(a), np.sin(a)] * size[0] / 2 + pos
    return np.r_[np.c_[ring, np.zeros(72)], np.c_[ring, np.full(72, size[2])]]


def outline(world, pts):
    mask = np.zeros(world.size[::-1], np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.int32(np.round(world.view.to_pixel(pts)))), 1)
    return max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea).reshape(-1, 2)


def centre(foot):
    m = cv2.moments(np.float32(foot))
    return np.array([m["m10"], m["m01"]]) / m["m00"]


@pytest.mark.parametrize("group", ITEMS)
def test_position_and_height(world, group):
    where, height, covered = [], {c: [] for c in CAMERAS}, []
    for camera, spot in CAMERAS.items():
        world.look_from(*spot)
        for kind, size in ITEMS[group]:
            for pos, yaw in SPOTS:
                seen = outline(world, points(world, kind, size, pos, yaw))
                start = time.thread_time()
                found = fit_item(seen, world.view, 220)
                assert time.thread_time() - start < 1.5
                assert 1 <= len(found) <= 6 and found[0].score == max(f.score for f in found) > 0.97
                where.append(np.linalg.norm(centre(found[0].foot) - pos))
                height[camera].append(abs(found[0].height - size[2]))
                covered.append(min(abs(f.height - size[2]) for f in found))
    print(f"\n{group}: position typical {np.median(where):.1f}, worst {max(where):.1f} mm")
    for camera, err in height.items():
        print(f"  height {camera}: typical {np.median(err):.1f}, worst {max(err):.1f} mm")
    print(f"  true height to nearest listed shape: typical {np.median(covered):.1f}, worst {max(covered):.1f} mm")
    assert max(where) < 5
    for camera, err in height.items():
        assert max(err) < BEST_HEIGHT[camera]
    assert max(covered) < 20


@pytest.mark.parametrize("size", [(55, 45, 130), (75, 50, 150)])
def test_outline_from_a_rendered_picture(world, size):
    world.objects = {"green": dict(pos=np.array([310.0, 70.0, 0.0]), size=size, yaw=25.0)}
    px = world.view.to_pixel(world._corners(world.objects["green"]))
    box = (*(px.min(0) - 4).astype(int), *(px.max(0) + 4).astype(int))
    best = fit_item(item_outline(world.read(), box)[1], world.view, 220)[0]
    off, tall = np.linalg.norm(centre(best.foot) - (310, 70)), abs(best.height - size[2])
    print(f"\nrendered {size}: position {off:.1f}, height {tall:.1f} mm")
    # [cheesecake] Measured 1.4 and 2.0 mm, 9 and 16 mm on real segmentation
    assert off < 4 and tall < 18


def test_taller_than_the_limit(world):
    with pytest.raises(GraspError, match="over 100 mm"):
        fit_item(outline(world, points(world, "cuboid", (50, 50, 160), (90, 60), 0)), world.view, 100)


@pytest.mark.parametrize("camera", CAMERAS)
@pytest.mark.parametrize("item", ["bottle", "triangle", "mug", "toy"])
def test_any_other_shape_is_covered(world, camera, item):
    world.look_from(*CAMERAS[camera])
    a = np.linspace(0, 2 * np.pi, 40)
    ring = np.c_[np.cos(a), np.sin(a)]
    # [cheesecake] (ground outline, bottom, top) of each part
    parts = {
        "bottle": [(ring * 33, 0, 130), (ring * 14, 130, 200)],
        "triangle": [(np.array([[-35, -30], [35, -30], [0, 35]]), 0, 140)],
        "mug": [(ring * 32, 0, 120), (np.array([[30, -6], [55, -6], [55, 6], [30, 6]]), 30, 90)],
        "toy": [(np.array([[-35, -20], [35, -20], [35, 20], [-35, 20]]), 0, 50), (ring * 16, 50, 135)],
    }[item]
    mask = np.zeros(world.size[::-1], np.uint8)
    for foot, low, high in parts:
        p = np.r_[np.c_[foot + (200, 100), np.full(len(foot), low)], np.c_[foot + (200, 100), np.full(len(foot), high)]]
        cv2.fillConvexPoly(mask, cv2.convexHull(np.int32(np.round(world.view.to_pixel(p)))), 1)
    seen = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea).reshape(-1, 2)
    found = fit_item(seen, world.view, 220)
    # [cheesecake] The bottle is held by its body, its neck does not count
    tall = 130 if item == "bottle" else max(high for _, _, high in parts)
    off = min(np.linalg.norm(centre(f.foot) - (200, 100)) for f in found)
    print(item, camera, [(f.kind, round(f.height)) for f in found], round(off, 1))
    assert off < 15 and min(f.height for f in found) - 15 <= tall <= max(f.height for f in found) + 15


def test_flat_strip_is_not_taken_for_a_tall_item(world):
    strip = np.array([[0, 0], [150, 0], [150, 12], [0, 12]]) + (150, 60)
    try:
        found = fit_item(outline(world, np.r_[np.c_[strip, np.zeros(4)], np.c_[strip, np.full(4, 10)]]), world.view, 220)
    except GraspError:
        return
    assert min(f.height for f in found) < 60


def test_shiny_item_is_found_whole():
    # [cheesecake] Grey can on a grey table with bright highlights, as the real camera shows it
    img = np.full((200, 200, 3), (175, 185, 190), np.uint8)
    img = np.uint8(np.clip(img + np.random.default_rng(0).normal(0, 5, img.shape), 0, 255))
    cv2.circle(img, (100, 100), 30, (150, 155, 155), -1)
    cv2.circle(img, (100, 100), 30, (95, 95, 95), 2)
    for at in ((88, 90), (110, 112)):
        cv2.circle(img, at, 9, (255, 255, 255), -1)
    seen = item_outline(cv2.GaussianBlur(img, (3, 3), 0), (69, 69, 132, 132))[1]
    assert (np.ptp(seen, 0) > 50).all()
