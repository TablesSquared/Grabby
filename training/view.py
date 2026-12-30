import argparse
import time

import mujoco
import numpy as np

from grabby.learned import Nudge, Policy, as_nudge, features, place
from training.shapes import TEST_KINDS, can, make_item


def _camera(model, data):
    cam = mujoco.MjvCamera()
    pts = data.xpos[1:] if model.nbody > 1 else np.zeros((1, 3))
    cam.lookat[:] = [pts[:, 0].mean(), pts[:, 1].mean(), max(0.05, pts[:, 2].mean())]
    cam.distance = 0.55
    cam.azimuth = 135.0
    cam.elevation = -25.0
    return cam


def run(kind=None, use_policy=False, seed=1, save=None):
    from training.sim import Sim

    rng = np.random.default_rng(seed)
    if kind == "can":
        item = can()
    elif kind in TEST_KINDS:
        item = make_item(rng, kind=kind, kinds=TEST_KINDS)
    else:
        item = make_item(rng, kind=kind)

    if use_policy:
        p = place(item.foot, item.height, 110.0)
        nudge = as_nudge(Policy.load().act(features(item.foot, item.height, p.grip, p.wrap)))
    else:
        nudge = Nudge()

    sim = Sim(item)
    if save is not None:
        from PIL import Image

        renderer = cam = None
        frames, last_t = [], -1.0

        def watch(model, data):
            nonlocal renderer, cam, last_t
            if renderer is None:
                h = min(480, model.vis.global_.offheight)
                w = min(640, model.vis.global_.offwidth)
                renderer = mujoco.Renderer(model, height=h, width=w)
                cam = _camera(model, data)
            if data.time - last_t >= 0.04:
                renderer.update_scene(data, camera=cam)
                frames.append(Image.fromarray(renderer.render()))
                last_t = data.time

        try:
            result = sim.pick(nudge, watch=watch)
        finally:
            if renderer is not None:
                renderer.close()
        if frames:
            frames[0].save(save, save_all=True, append_images=frames[1:], duration=40, loop=0)
        return item, result

    from mujoco import viewer as mj_viewer

    viewer = t0 = s0 = None
    last_sync = -1.0

    def watch(model, data):
        nonlocal viewer, t0, s0, last_sync
        if viewer is None:
            viewer = mj_viewer.launch_passive(model, data)
            t0, s0 = time.perf_counter(), data.time
        if not viewer.is_running():
            return
        # [cheesecake] Pace simulation steps to wall-clock time
        wait = (data.time - s0) - (time.perf_counter() - t0)
        if wait > 0:
            time.sleep(wait)
        if data.time - last_sync >= 1.0 / 60.0:
            viewer.sync()
            last_sync = data.time

    try:
        result = sim.pick(nudge, watch=watch)
    finally:
        if viewer is not None:
            viewer.close()
    return item, result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default=None)
    ap.add_argument("--policy", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--save", default=None)
    args = ap.parse_args(argv)
    item, result = run(args.kind, args.policy, args.seed, args.save)
    print(item.name, result)


if __name__ == "__main__":
    main()
