from dataclasses import replace

import numpy as np

from grabby.learned import as_nudge, features, place

from .common import Variation
from .shapes import TRAIN_KINDS, make_item
from .sim import Sim


def reward(r, action):
    """1 for a firm hold. Less for slipping, leaning, pushing it early, and for straying from the usual grasp without need."""
    part = lambda v, most: min(max(v, 0) / most, 1)
    good = 1.0 if r.held else 0.2 * part(r.lifted, 70)
    return good - 0.2 * part(r.slip, 30) - 0.1 * part(r.tilt, 45) - 0.3 * part(r.moved_early, 20) - 0.03 * float(np.mean(np.square(action)))


class GraspEnv:
    """One episode = one item, one grasp. reset() gives a new item, step(action) tries it. The same item may be tried again."""

    def __init__(self, kinds=TRAIN_KINDS):
        self.kinds = kinds

    def reset(self, seed):
        rng = np.random.default_rng(seed)
        self.item = make_item(rng, kinds=self.kinds)
        self.sim = Sim(self.item)
        self.lowest, self.gap = float(rng.uniform(65, 112)), float(rng.uniform(2, 5))
        # [cheesecake] The arm only plans items that reach 25 mm above the wrist
        self.lowest = min(self.lowest, self.item.height - 26)
        self.variation = Variation(
            shift=tuple(rng.normal(0, 2.5, 2).clip(-6, 6)), strength=float(rng.uniform(0.7, 1.2)),
            friction=float(rng.uniform(0.7, 1.3)), mass=float(rng.uniform(0.8, 1.2)), seed=int(rng.integers(1 << 30)))
        # [cheesecake] The camera is unsure: a bit about the outline, a lot about the height
        self.doubt = float(rng.uniform(0, 30))
        self.seen_foot = self.item.foot * rng.normal(1, 0.03, 2).clip(0.93, 1.07)
        self.seen_height = max(self.lowest + 26, self.item.height + rng.normal(0, self.doubt / 3 + 2))
        usual = place(self.seen_foot, self.seen_height, self.lowest, self.gap)
        self.obs = features(self.seen_foot, self.seen_height, usual.grip, usual.wrap, self.doubt)
        return self.obs

    def step(self, action, watch=None):
        nudge = as_nudge(action)
        placement = place(self.seen_foot, self.seen_height, self.lowest, self.gap, nudge)
        result = self.sim.pick(nudge, variation=replace(self.variation), placement=placement, watch=watch)
        return self.obs, reward(result, action), True, {"result": result}
