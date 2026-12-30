from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from .side_grasp import MIN_OVERLAP, PRESS, SKIN, THUMB_FRONT, WRAP, WRAP_UP

POLICY = Path(__file__).parent / "policies" / "grasp.npz"
# [cheesecake] Directions from the item's middle in which its outline is measured, hand axes
ROUND = np.arange(8) * np.pi / 4
RAYS = np.c_[np.cos(ROUND), np.sin(ROUND)]


@dataclass(frozen=True)
class Nudge:
    """Small change to a planned grasp, all zero = today's grasp. mm and hand positions (0-1000)."""

    along: float = 0.0  # item deeper towards the fingertips
    up: float = 0.0  # grip higher on the item
    press: float = 0.0  # further onto the palm, wrap only
    turn: float = 0.0  # thumb turn
    thumb: float = 0.0  # how hard each joint keeps pushing (wrap) or how far it closes (pinch)
    index: float = 0.0
    middle: float = 0.0


# [cheesecake] Furthest the learned part may ever change each value
SPAN = Nudge(along=12, up=25, press=6, turn=150, thumb=300, index=300, middle=300)
NAMES = tuple(f.name for f in fields(Nudge))
ACTIONS, FEATURES = len(NAMES), 15


def as_nudge(action, scale=1.0):
    """Policy output, each -1..1, to a bounded nudge."""
    a = np.clip(np.nan_to_num(np.asarray(action, float)), -1, 1) * scale
    return Nudge(*(float(v * getattr(SPAN, n)) for n, v in zip(NAMES, a)))


@dataclass
class Placement:
    """Where the item stands seen from the wrist (forward, left) and how high the wrist is. mm."""

    wrap: bool
    slid: tuple  # item middle after the slide, before pressing
    pressed: tuple  # item middle once pressed onto the palm, the same as slid for a pinch
    grip: float  # wrist above the table


def place(foot, height, lowest, gap=3.0, nudge=Nudge(), wrap=None):
    """The planner's first-choice grasp for an outline in hand axes (forward, left), mm."""
    depth, width = np.ptp(foot, 0)
    wrap = bool(width >= WRAP) if wrap is None else wrap
    deep = float(THUMB_FRONT + (-2 if wrap else 4) + nudge.along + depth / 2)
    beside = float(SKIN + gap + width / 2)
    onto = float(SKIN + width / 2 - PRESS - nudge.press) if wrap else beside
    top = max(height, lowest + MIN_OVERLAP) - MIN_OVERLAP
    ideal = min(height - MIN_OVERLAP, WRAP_UP) if wrap else 0.55 * height
    return Placement(wrap, (deep, beside), (deep, onto), float(np.clip(ideal + nudge.up, lowest, top)))


def features(foot, height, grip, wrap, doubt=0.0):
    """What the policy sees, the same in training and on the real arm. foot: outline in hand axes, doubt: height spread, mm."""
    foot = np.asarray(foot, float)
    middle = (foot.min(0) + foot.max(0)) / 2
    depth, width = np.ptp(foot, 0)
    reach = ((foot - middle) @ RAYS.T).max(0)
    return np.float32([width / 80, depth / 80, height / 200, grip / 200, (height - grip) / 100, float(wrap), doubt / 50, *(reach / 40)])


class Policy:
    """Small network, plain numpy so the app needs nothing new."""

    def __init__(self, layers, mean, std, info=""):
        self.layers, self.mean, self.std, self.info = layers, mean, std, info

    @classmethod
    def load(cls, path=POLICY):
        with np.load(path, allow_pickle=False) as d:
            n = sum(k.startswith("w") for k in d.files)
            return cls([(d[f"w{i}"], d[f"b{i}"]) for i in range(n)], d["mean"], d["std"], str(d["info"]))

    def save(self, path=POLICY):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        parts = {f"{k}{i}": v for i, layer in enumerate(self.layers) for k, v in zip("wb", layer)}
        np.savez(path, mean=self.mean, std=self.std, info=self.info, **parts)

    def act(self, x):
        """Best action for these features, each -1..1."""
        h = np.clip((x - self.mean) / self.std, -5, 5)
        for i, (w, b) in enumerate(self.layers):
            h = h @ w + b
            if i < len(self.layers) - 1:
                h = np.tanh(h)
        return np.clip(h, -1, 1)
