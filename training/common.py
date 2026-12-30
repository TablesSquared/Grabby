from dataclasses import dataclass, field

import numpy as np


@dataclass
class Item:
    """One thing to pick. Its own axes: middle of the footprint box on the table = 0, Z up. mm, kg."""

    name: str
    kind: str
    geoms: list  # dicts for MuJoCo in metres: type, size, pos, quat, or type "mesh" with vertices (n, 3)
    foot: np.ndarray  # convex outline seen from above, (n, 2)
    height: float
    mass: float
    friction: float  # sliding, against hand and table


@dataclass
class Variation:
    """What differs from one try to the next. The default is a clean try."""

    shift: tuple = (0.0, 0.0)  # item is this far from where it was seen, hand axes, mm
    strength: float = 1.0  # finger motor strength
    friction: float = 1.0
    mass: float = 1.0
    seed: int = 0


@dataclass
class Result:
    held: bool  # still in the hand after the 100 mm lift and the shake
    lifted: float  # how far the item rose at the end, mm
    tilt: float  # item's lean at the end, degrees
    moved_early: float  # how far the item was pushed before the press, mm
    slip: float  # movement of the item in the hand during lift and shake, mm
    fingers: list = field(default_factory=list)  # six hand positions 0-1000 once closed
    load: float = 0.0  # highest contact force, N
    problem: str = ""  # "" or why the try ended early
