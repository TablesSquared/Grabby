from dataclasses import dataclass
from math import atan2, cos, degrees, hypot, radians, sin

import cv2
import numpy as np

from .grasp import GraspError
from .handsim import closes, gaps, swing_gap
from .kinematics import ELBOW, MARGIN, between, elbow, ik, reachable

# [cheesecake] Open hand from BrainCo's model, mm: forward and left of the wrist, lowest point below it
PALM = 23
# [cheesecake] Where the open hand would first touch an item beside the palm
SKIN = 15
FINGERS = (0, 165)
# [cheesecake] How far forward the open thumb reaches, seen on the real hand
THUMB_FRONT = 83
# [cheesecake] The far side of the item must stay this near, or the fingers cannot hook round it
HOOK = 158
HAND_BELOW = 39
# [cheesecake] Item top must reach this far above the wrist, so index and middle both get it
MIN_OVERLAP = 25

# [cheesecake] Items this wide are held against the palm, narrower ones between the fingertips
WRAP = 48
# [cheesecake] The hand goes this far past first touch, so the item really rests on the palm
PRESS = 8
# [cheesecake] Wrapped items are held this high above the table if they are tall enough, mm. Q's best grip of a can: 112
WRAP_UP = 110
# [cheesecake] The turning thumb may push a wrapped item this far, it slides deeper into the fingers
NUDGE = 4

# [cheesecake] Elbow degrees left unused by a plan, so a second look may still shift it a little
SPARE = 2

# [cheesecake] Free space kept between the open hand and the item
TOUCH = 2
# [cheesecake] Most doubt allowed that the fingers close on the item
MAX_LOST = 0.7
SLIDES = (25, 40, 60)
# [cheesecake] Sideways and backwards start of a slanted way in
SLANTS = ((25, 40), (40, 25), (40, 70), (60, 40))
# [cheesecake] Ways in played through with the real hand shape, best guesses first
SIMULATE = 60
# [cheesecake] Room worth having between hand and item on the way in, more scores no better
ROOM = 12
# [cheesecake] The item nears the palm over this much of the slide
SETTLE = 15
# [cheesecake] Share of possible shapes the thumb may bump into while it swings behind
MAX_BUMP = 0.3
# [cheesecake] Furthest the fingers close in any built-in grip
MOST_CLOSED = 600
# [cheesecake] Height counts most: one picture tells it poorly, and a low grip still holds if the item is shorter
WEIGHTS = {"closure": 0.25, "height": 0.4, "clearance": 0.2, "reach": 0.05, "fit": 0.1}


@dataclass
class Grasp:
    moves: list  # (text, kind, value)
    width: float  # across the palm, mm
    grip: float  # wrist above the table, mm
    approach: str  # "from the side" | "from the front"
    score: float
    tried: int
    possible: int  # passed the cheap tests
    played: int = 0  # ways in played through with the hand shape
    room: float = 0.0  # least space to the item before gripping, mm
    palm: float = 0.0  # palm to item before gripping, mm
    nudge: object = None  # learned change in it


def moving(kind, to):
    """True when this step moves the arm. A grip with a pose first presses the item onto the palm."""
    return kind in ("line", "joint") or kind == "grip" and to is not None


def frame(j1):
    """Unit vectors along the fingers and to the palm side."""
    a = radians(j1)
    return np.array([cos(a), sin(a)]), np.array([-sin(a), cos(a)])


def shapes(cfg, mount):
    """Parts of the open hand that can hit things: (forward range, left range, bottom), from the flange. The last is the thumb once it is swung out."""
    f, s, up = mount["forward"], mount["side"], mount["up"]
    return [
        # [cheesecake] Reaches forward to the hand, so the adapter between them counts too
        ((-35, max(30, f)), (-30, 30), -cfg["experimental"]["tool_below"]),
        ((f + FINGERS[0], f + FINGERS[1]), (s - 22, s + PALM), up - HAND_BELOW),
        ((f + 6, f + THUMB_FRONT), (s - 6, s + 28), up),
        ((f + 6, f + THUMB_FRONT), (s, s + 97), up),
    ]


def lowest_grip(cfg, mount):
    """Wrist height above the table with the hand just clear of it."""
    e = cfg["experimental"]
    if e.get("barrier") is not None:
        # [cheesecake] Q lowered the real hand to this flange height and set it as the limit
        return e["barrier"] - cfg["setup"]["table_z"] + mount["up"]
    return mount["up"] + max(e["tool_below"], HAND_BELOW - mount["up"]) + e["clearance"]


def flange_at(point, forward, side):
    """Flange X, Y and arm turn that put a spot of the hand frame on this point."""
    g = hypot(*point)
    if g <= abs(side):
        raise GraspError("The item is too close to the robot")
    reach = (g * g - side * side) ** 0.5
    j1 = degrees(atan2(point[1], point[0]) - atan2(side, reach))
    x, y = (reach - forward) * frame(j1)[0]
    return float(x), float(y), j1


def follow(moves, was, now):
    """The same grasp for an item that is not where it was: poses up to the lift keep their place beside it."""
    at = moves[2][2]
    ahead, left = frame(at[3])
    off = np.subtract(was, at[:2])
    x, y, j1 = flange_at(now, off @ ahead, off @ left)
    out, turn, reach = [], j1 - at[3], hypot(x, y) - hypot(*at[:2])
    for n, (text, kind, to) in enumerate(moves):
        if n < 5 and moving(kind, to):
            a = to[3] + turn
            to = (*map(float, (hypot(*to[:2]) + reach) * frame(a)[0]), to[2], a)
        out.append((text, kind, to))
    return out


def _boxes(pose, parts, grow=0):
    """Hand parts at this pose as ground rectangles with their bottom height."""
    ahead, left = frame(degrees(atan2(pose[1], pose[0])))
    for (f0, f1), (s0, s1), bottom in parts:
        f0, f1, s0, s1 = f0 - grow, f1 + grow, s0 - grow, s1 + grow
        yield np.float32([pose[:2] + f * ahead + s * left for f, s in ((f0, s0), (f1, s0), (f1, s1), (f0, s1))]), pose[2] + bottom


def _rect(t):
    (x, y, _), (w, d, _) = t["at"], t["size"]
    return np.float32([[x - w / 2, y - d / 2], [x + w / 2, y - d / 2], [x + w / 2, y + d / 2], [x - w / 2, y + d / 2]])


class Things(list):
    """Mapped things with their ground boxes as arrays, so hundreds are tested at once."""

    def __init__(self, things):
        super().__init__(things)
        at = np.array([t["at"] for t in things], float).reshape(-1, 3)
        half = np.array([t["size"][:2] for t in things], float).reshape(-1, 2) / 2
        self.middle, self.half, self.top = at[:, :2], half, at[:, 2]


def touched(poses, parts, things, margin):
    """Table of poses by mapped things: True where they would touch."""
    p, parts = np.asarray(poses, float), [(f0, f1, s0, s1, low) for (f0, f1), (s0, s1), low in parts]
    f0, f1, s0, s1, low = np.array(parts, float).T
    a = np.arctan2(p[:, 1], p[:, 0])
    ahead, left = np.c_[np.cos(a), np.sin(a)][:, None], np.c_[-np.sin(a), np.cos(a)][:, None]
    centre = p[:, None, :2] + ((f0 + f1) / 2)[:, None] * ahead + ((s0 + s1) / 2)[:, None] * left
    long, wide = (f1 - f0) / 2 + margin, (s1 - s0) / 2 + margin
    # [cheesecake] Sizes: poses, hand parts, things
    d = things.middle - centre[:, :, None]
    hit = (p[:, 2:3] + low)[..., None] < things.top + margin
    # [cheesecake] Two boxes touch if they overlap along the sides of both
    hit &= (np.abs(d) < things.half + (long[:, None] * np.abs(ahead) + wide[:, None] * np.abs(left))[:, :, None]).all(-1)
    for axis, size in ((ahead, long), (left, wide)):
        hit &= np.abs((d * axis[:, None]).sum(-1)) < size[:, None] + (things.half * np.abs(axis)).sum(-1)[:, None]
    return hit.any(1)


def in_the_way(pose, parts, things, margin):
    """Name of the first mapped thing this pose would touch, or None."""
    if not things:
        return None
    hit = touched([pose], parts, things if isinstance(things, Things) else Things(things), margin)[0]
    return things[int(hit.argmax())]["label"] if hit.any() else None


def hits(moves, start, parts, things, margin):
    """Places in the list of all mapped things touched anywhere along the path."""
    things, pose = Things(things), start
    out = np.zeros(len(things), bool)
    for _, kind, to in moves:
        if things and moving(kind, to):
            out |= touched(between(pose, to, kind), parts, things, margin).any(0)
            pose = to
    return np.flatnonzero(out).tolist()


def check(moves, start, parts, things, cfg, most=ELBOW):
    """First problem along the whole path as text, or None."""
    pose, box = start, cfg["arm"]["workspace"]
    for text, kind, to in moves:
        if not moving(kind, to):
            continue
        for a, v in zip("xyz", to):
            if not box[a][0] <= v <= box[a][1]:
                return f"{text} needs {a.upper()} {v:.0f} mm, the arm's limit is {box[a][0]} to {box[a][1]} (arm.workspace in config.yaml)"
        if not reachable(*to):
            return f"{text}: the arm cannot reach X {to[0]:.0f}, Y {to[1]:.0f}, Z {to[2]:.0f}"
        way = between(pose, to, kind)
        # [cheesecake] An arm already folded further may only unfold
        fold = max(elbow(p) or 0 for p in way)
        if fold > max(most, (elbow(pose) or 0) + 0.5 if tuple(pose) != tuple(to) else 0):
            return f"{text}: too close to the robot, the elbow would fold to {fold:.1f} degrees and {most} is the limit. Move the item further from the robot"
        far = next((n for n, p in enumerate(way) if not reachable(*p)), len(way))
        if things and far:
            hit = touched(way[:far], parts, things if isinstance(things, Things) else Things(things), cfg["experimental"]["margin"])
            if hit.any():
                first = hit[int(hit.any(1).argmax())]
                return f"{text}: {things[int(first.argmax())]['label']} is in the way"
        if far < len(way):
            return f"{text}: the arm cannot reach all the way"
        pose = to
    return None


def _play(moves, start, items, table_z, mount, most, wrap=False):
    """Plays the way in, the thumb swing and the closing with the real hand shape. (room, grip quality) or (None, failed move)."""
    def seen(pose):
        """Item outlines and tops from the wrist at this pose."""
        ahead, left = frame(degrees(atan2(pose[1], pose[0])))
        wrist = np.array(pose[:2]) + mount["forward"] * ahead + mount["side"] * left
        up = table_z - pose[2] - mount["up"]
        return [(foot - wrist) @ np.c_[ahead, left] for foot, _, _ in items], [up + h for _, h, _ in items]

    feet, tops = seen(moves[2][2])
    # [cheesecake] Cheapest test first: the hand beside the item, about to grip
    if any(gaps((0,) * 6, f[None], [t])[0] < TOUCH for f, t in zip(feet, tops)):
        return None, 2
    room, pose = 1e3, start
    # [cheesecake] Next to the palm is where it belongs, so only the last bit of the slide does not count as tight
    end = np.array(moves[2][2][:2])
    for n, (_, kind, to) in enumerate(moves[:3]):
        # [cheesecake] Straight down over one spot, the lowest place is the worst
        ways = [to] if n == 1 else between(pose, to, kind, 12)
        views = [seen(p) for p in ways]
        far = np.array([n < 2 or hypot(*(end - p[:2])) > SETTLE for p in ways])
        for k in range(len(items)):
            free = gaps((0,) * 6, np.stack([f[k] for f, _ in views]), [t[k] for _, t in views])
            if free.min() < TOUCH:
                return None, n
            room = min(room, float(free[far].min(initial=room)))
        pose = to
    weights = np.array([w for *_, w in items]) / sum(w for *_, w in items)
    swing = np.array([swing_gap(f, t) for f, t in zip(feet, tops)])
    if weights[swing < (-NUDGE if wrap else 0)].sum() > MAX_BUMP:
        return None, 3
    # [cheesecake] Both fingers must meet the item before they are fully closed
    meets = np.array([closes(f, t, most) is not None for f, t in zip(feet, tops)])
    if weights[~meets].sum() > MAX_LOST:
        return None, 4
    good = weights @ (0.5 * meets + 0.5 * (1 if wrap else np.clip(swing / 2.5, 0, 1)))
    return min(room, 1e2), float(good)


def _gap(a, b):
    """Distance between two ground polygons, 0 if they overlap."""
    if cv2.intersectConvexConvex(a, b)[0] > 1:
        return 0.0
    return max(0.0, min(-cv2.pointPolygonTest(q, (float(x), float(y)), True) for p, q in ((a, b), (b, a)) for x, y in p))


def _clearance(poses, parts, rects):
    """0..1, nearest obstacle at the key poses, full marks from 40 mm."""
    near = 40.0
    for pose in poses:
        for part, low in _boxes(pose, parts):
            lo, hi = part.min(0) - near, part.max(0) + near
            for rect, top in rects:
                if low < top and (rect.max(0) > lo).all() and (rect.min(0) < hi).all():
                    near = min(near, _gap(part, rect))
    return near / 40


def _room(pose, box):
    """0..1, how far the pose is from joint and workspace limits."""
    j1, j2, j3, j4 = ik(*pose)
    limits = ((j1, -160, 160), (j2, -25 if j3 > 0 else -19, 85), (j3, -25, ELBOW + MARGIN), (j4, -160, 160), (j3 - j2, -60, 60))
    joints = min(min(v - lo, hi - v) - MARGIN for v, lo, hi in limits) / 15
    space = min(min(v - box[a][0], box[a][1] - v) for a, v in zip("xy", pose)) / 30
    return float(np.clip(min(joints, space), 0, 1))


def _robust(values, weights):
    """Mean by weight, pulled towards the worst case."""
    return 0.6 * float(np.average(values, weights=weights)) + 0.4 * float(min(values))


def _palm(foot, at, mount):
    """Palm to item at this pose, mm."""
    ahead, left = frame(at[3])
    return float((foot @ left).min() - (np.array(at[:2]) + mount["forward"] * ahead + mount["side"] * left) @ left - SKIN)


def ideal_grip(height, width, cfg):
    """Best wrist height on the item: a bit above the middle, wrapped items higher, fingers still under the top."""
    best = min(height - MIN_OVERLAP, WRAP_UP) if cfg["experimental"]["grab"] and width >= WRAP else 0.55 * height
    nudge = cfg["experimental"].get("nudge")
    return best + (nudge.up if nudge else 0)


def _score(items, at, grip, cfg, mount):
    """Closure, height and fit, each 0..1, over all possible shapes."""
    ahead, left = frame(at[3])
    wrist = np.array(at[:2]) + mount["forward"] * ahead + mount["side"] * left
    most = cfg["hand"]["max_width"]
    closure, high, fit, weights, lost = [], [], [], [], 0.0
    for foot, height, weight in items:
        f, s = (foot - wrist) @ ahead, (foot - wrist) @ left
        width, depth, centre = np.ptp(s), np.ptp(f), (f.min() + f.max()) / 2
        closes = width <= most and depth <= most and f.max() <= HOOK and grip <= height - MIN_OVERLAP + 0.1
        # [cheesecake] Centre near the thumb, far end inside the fingers, palm as near as asked
        near = 1 - np.clip((f.min() - THUMB_FRONT - 2) / 40, 0, 1)
        inside = np.clip((FINGERS[1] - f.max()) / 40, 0, 1)
        close = 1 - np.clip((s.min() - SKIN - cfg["experimental"]["gap"]) / 15, 0, 1)
        closure.append(float(near * inside * close) if closes else 0.0)
        ideal = ideal_grip(height, width, cfg)
        high.append(float(np.clip(1 - abs(grip - ideal) / (0.45 * height), 0, 1)) if closes else 0.0)
        # [cheesecake] Spare width in the hand
        fit.append(float(np.clip((most - width) / (0.5 * most), 0, 1)))
        weights.append(weight)
        lost += 0 if closes else weight
    scores = {"closure": _robust(closure, weights), "height": _robust(high, weights), "fit": _robust(fit, weights)}
    return scores, lost / sum(weights)


def _candidates(items, table_z, start, cfg, mount):
    """Every grasp worth trying as (grip, gap, approach, width, moves), or (None, reason)."""
    e, up, most = cfg["experimental"], mount["up"], cfg["hand"]["max_width"]
    best, height, _ = items[0]
    lowest = lowest_grip(cfg, mount) + e["grip_up"]
    top = max(height, lowest + MIN_OVERLAP) - MIN_OVERLAP
    grips = [lowest] if e.get("low") else [*np.arange(lowest, top, 10), top]
    # [cheesecake] Learned change of the grasp, None = as planned. Every check below still counts
    nudge = e.get("nudge")
    along, press = (nudge.along, nudge.press) if nudge else (0, 0)
    if nudge and not e.get("low"):
        # [cheesecake] The heights are 10 mm apart, so the asked one joins them
        width = np.ptp(best @ frame(degrees(atan2(*best.mean(0)[::-1])))[1])
        grips.append(float(np.clip(ideal_grip(height, width, cfg), lowest, top)))
    # [cheesecake] Place the hand by the likeliest shape, and by the space all of them take up
    every = cv2.convexHull(np.float32(np.r_[tuple(f for f, _, _ in items)])).reshape(-1, 2)
    refs = [best] if len(items) == 1 else [best, every]
    bin_xy, travel = cfg["setup"]["bin"], float(e["travel_z"])

    for ref in refs:
        for extra in (0, 4, 8):
            gap = e["gap"] + extra
            for step in (-2, 0, 6):
                # [cheesecake] The item's width depends on the arm's turn and the other way round
                centre = (ref.min(0) + ref.max(0)) / 2
                j1, forward = degrees(atan2(centre[1], centre[0])), 0.0
                for _ in range(4):
                    ahead, left = frame(j1)
                    f, s = ref @ ahead, ref @ left
                    depth, width = np.ptp(f), np.ptp(s)
                    centre = (f.min() + f.max()) / 2 * ahead + (s.min() + s.max()) / 2 * left
                    # [cheesecake] Just past the thumb, so it swings in behind the item and never into it.
                    # A wrapped item sits deeper, further out the closing fingers squeeze it away
                    wrap = bool(e["grab"]) and width >= WRAP
                    deep = THUMB_FRONT + (-2 + max(-2, min(step, 2)) if wrap else 4 + step) + along + depth / 2
                    forward, side = mount["forward"] + deep, mount["side"] + SKIN + gap + width / 2
                    x, y, j1 = flange_at(centre, forward, side)
                ahead, left = frame(j1)
                wide, long = np.ptp(best @ left), np.ptp(best @ ahead)
                if wide > most or long > most:
                    yield None, f"The item is {wide:.0f} x {long:.0f} mm from this side, the hand takes {most} mm"
                    continue
                # [cheesecake] Pressed onto the palm before the hand closes, a lone item just slides along
                sx, sy, sj = flange_at(centre, forward, mount["side"] + SKIN + width / 2 - PRESS - press) if wrap else (x, y, j1)
                bx, by, bj = flange_at(bin_xy, forward, side)
                reach = hypot(x, y)
                # [cheesecake] Pull back far enough that the fingertips stop short of the item
                back = FINGERS[1] - (deep - depth / 2) + 10
                for grip in grips:
                    z = float(table_z + grip - up)
                    at, seat, drop = (x, y, z, j1), (sx, sy, z, sj), (bx, by, float(z + e["bin_height"] + 25), bj)
                    high = lambda p: (*p[:2], travel, p[3])
                    starts = []
                    for slide in SLIDES:
                        turn = j1 - degrees(slide / hypot(*centre))
                        starts.append(("from the side", (*map(float, reach * frame(turn)[0]), z, turn)))
                    for slide, more in SLANTS:
                        turn = j1 - degrees(slide / hypot(*centre))
                        starts.append(("on a slant", (*map(float, (reach - more) * frame(turn)[0]), z, turn)))
                    for more in (0, 20):
                        near = np.array([x, y]) - (back + more) * ahead
                        # [cheesecake] Pulling back past the base would turn the hand round
                        if near @ ahead > 0:
                            starts.append(("from the front", (*map(float, near), z, j1)))
                    for approach, beside in starts:
                        moves = [
                            ("Moving beside the item", "joint", high(beside)),
                            ("Going down", "line", beside),
                            ("Sliding onto the item", "line", at),
                            ("Pressing it onto the palm, then gripping", "grip", seat) if wrap else ("Gripping", "grip", None),
                            ("Lifting", "line", high(seat)),
                            ("Moving to the bin", "joint", high(drop)),
                            ("Lowering", "line", drop),
                            ("Letting go", "hand", 0),
                            ("Moving up", "line", high(drop)),
                        ]
                        yield (float(grip), gap, approach, float(wide), moves[:5] if e["hold"] else moves), None


def plan_grasp(items, table_z, things, start, cfg, mount, memo=None):
    """Best grasp of one item whose true shape is one of `items`: (footprint, height, weight), best first.

    memo: a dict to share between calls that differ only in the put-down spot.
    """
    if max(abs(mount[k]) for k in ("tilt", "turn", "roll")) > 3:
        raise GraspError("The hand mount must be straight. Set its tilt, turn and roll to 0")
    e = cfg["experimental"]
    items = [(cv2.convexHull(np.float32(f)).reshape(-1, 2), float(h), float(w)) for f, h, w in items]
    least = lowest_grip(cfg, mount) + e["grip_up"] + MIN_OVERLAP
    if e.get("low"):
        # [cheesecake] A person chose the lowest grip whatever the height looks like
        items = [(f, max(h, least), w) for f, h, w in items]
    height = items[0][1]
    # [cheesecake] One picture tells height poorly. Closing above a shorter item only grips air, so try if it may be tall enough
    tall = sum(w for _, h, w in items if h >= least) / sum(w for _, _, w in items)
    if tall < 1 - MAX_LOST:
        raise GraspError(f"The item is {height:.0f} mm tall. The sideways hand needs at least {least:.0f} mm")

    parts, box, margin = shapes(cfg, mount), cfg["arm"]["workspace"], e["margin"]
    things = Things(things)
    rects = [(_rect(t), t["at"][2]) for t in things]
    memo = {} if memo is None else memo
    seen, ends, touching = (memo.setdefault(k, {}) for k in ("seen", "ends", "touching"))
    # [cheesecake] (how far along the path, reason) of the candidate that got furthest
    worst, blocked = (-2, "No way to grasp the item"), (-2, "")

    def failed(progress, reason):
        nonlocal worst, blocked
        if "is in the way" in reason and progress > blocked[0]:
            blocked = (progress, reason)
        if progress > worst[0]:
            worst = (progress, reason)

    def end_problem(text, to):
        if (text, to) not in ends:
            ends[text, to] = check([(text, "line", to)], to, parts, things, cfg, ELBOW - SPARE)
        return ends[text, to]

    tried, ready = 0, []
    for candidate, reason in _candidates(items, table_z, start, cfg, mount):
        tried += 1
        if candidate is None:
            failed(-1, reason)
            continue
        grip, gap, approach, width, moves = candidate
        # [cheesecake] Cheap test first: only the end poses
        for n, (text, kind, to) in enumerate(moves):
            if moving(kind, to) and (problem := end_problem(text, to)):
                failed(n, problem)
                break
        else:
            scores, lost = _score(items, moves[2][2], grip, cfg, mount)
            if lost > MAX_LOST:
                failed(-1, "The item's shape is too unsure to close on. Look at it again")
                continue
            keys = [moves[0][2], moves[1][2], moves[2][2], moves[4][2]]
            scores["clearance"] = _clearance(keys, parts, rects) if rects else 1.0
            scores["reach"] = min(_room(moves[i][2], box) for i in (1, 2, 6) if i < len(moves))
            # [cheesecake] First of all the fingers must close on it, whatever its height really is
            total = (1 - lost) * sum(WEIGHTS[k] * v for k, v in scores.items())
            ready.append((total, len(ready), grip, approach, width, moves, gap > e["gap"]))

    def clear(moves):
        """The whole path keeps off everything else and within reach."""
        pose = start
        for n, move in enumerate(moves):
            if not moving(move[1], move[2]):
                continue
            # [cheesecake] Many candidates share moves, check each one once
            key = (move[0], tuple(pose), move[2])
            if key not in seen:
                seen[key] = check([move], pose, parts, things, cfg, ELBOW - SPARE)
            if seen[key]:
                failed(n, seen[key])
                return False
            pose = move[2]
        return True

    # [cheesecake] Play the best guesses, then take the one with the best grip and the most room
    best, best_wider, played, reasons = None, False, 0, ("The open hand would touch the item on the way in",) * 3 + ("The thumb would hit the item", "The fingers would miss the item")
    # [cheesecake] The palm distance Q set comes first, a larger one only if that one cannot work
    for total, _, grip, approach, width, moves, wider in sorted(ready, key=lambda c: (c[6], -c[0], c[1])):
        if best and (played >= SIMULATE or wider and not best_wider):
            break
        if not clear(moves):
            continue
        way_in = tuple(to for _, _, to in moves[:3])
        if way_in not in touching:
            touching[way_in] = _play(moves, start, items, table_z, mount, MOST_CLOSED, moves[3][2] is not None)
        played += 1
        room, good = touching[way_in]
        if room is None:
            failed(good, reasons[good])
            continue
        score = 0.6 * total + 0.25 * good + 0.15 * min(room / ROOM, 1)
        if best is None or score > best.score:
            best, best_wider = Grasp(moves, width, grip, approach, score, tried, len(ready), played, room, _palm(items[0][0], moves[2][2], mount)), wider
    if best:
        best.played = played
        return best
    if blocked[1] and blocked[1] != worst[1]:
        # [cheesecake] Name the thing in the way if the item could be taken without it
        try:
            plan_grasp(items, table_z, [], start, cfg, mount)
        except GraspError:
            pass
        else:
            raise GraspError(blocked[1])
    raise GraspError(worst[1])
