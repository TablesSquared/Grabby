from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import minimize

# [cheesecake] Usual drink cans, mm: width, height
CANS = ((66, 115), (66, 122), (66, 168), (58, 145), (53, 135), (53, 90))
RIM = np.linspace(0, 2 * np.pi, 48, endpoint=False)
RIM = np.c_[np.cos(RIM), np.sin(RIM)]
# [cheesecake] Worst match accepted, 1 = every edge is where it should be
GOOD = 0.25
# [cheesecake] Share of the outline that must be in view
SEEN = 0.6
# [cheesecake] Seen again only if it fits nearly as well as the first time
SAME = 0.6
PAD = 30


@dataclass
class Round:
    x: float  # table mm
    y: float
    r: float
    h: float
    score: float
    seen: float  # share not hidden by the arm


class Edges:
    """Edges around the item, to compare an upright cylinder with."""

    def __init__(self, img, box, view, hidden=None):
        H, W = img.shape[:2]
        x1, y1, x2, y2 = (int(v) for v in box)
        self.fixed_box = True
        self.box, self.view = np.array([x1, y1, x2, y2], float), view
        a, b, c, d = max(0, x1 - PAD), max(0, y1 - PAD), min(W, x2 + PAD), min(H, y2 + PAD)
        self.at = np.array([a, b], float)
        lab = cv2.GaussianBlur(cv2.cvtColor(img[b:d, a:c], cv2.COLOR_BGR2LAB).astype(np.float32), (0, 0), 1.2)
        self.hidden = np.zeros(lab.shape[:2], np.float32) if hidden is None else np.float32(hidden[b:d, a:c] > 0)
        gx, gy = (cv2.Sobel(lab, cv2.CV_32F, i, 1 - i, ksize=3) for i in (1, 0))
        power = np.sqrt((gx**2 + gy**2).sum(2))
        free = power[self.hidden == 0]
        self.norm = float(np.percentile(free if len(free) else power, 90)) + 1e-3
        # [cheesecake] What the bare table looks like here, from the edge of the crop
        rim = np.ones(lab.shape[:2], bool)
        rim[8:-8, 8:-8] = False
        rim &= self.hidden == 0
        table = np.median(lab[rim], axis=0) if rim.any() else np.median(lab.reshape(-1, 3), axis=0)
        other = np.minimum(np.linalg.norm((lab - table) * (0.5, 1, 1), axis=2) / 14, 1)
        self.across, self.down = gx, gy
        self.other = other.astype(np.float32)

    def _pick(self, field, px):
        return cv2.remap(field, np.float32(px - self.at).reshape(-1, 1, 2), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]

    def _along(self, px):
        n = np.roll(px, -1, 0) - np.roll(px, 1, 0)
        n = np.c_[n[:, 1], -n[:, 0]]
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        n *= np.sign(((px - px.mean(0)) * n).sum(1).mean()) or 1
        free = self._pick(self.hidden, px) < 0.2
        across, down = self._pick(self.across, px), self._pick(self.down, px)
        edge = np.linalg.norm(across * n[:, :1] + down * n[:, 1:], axis=1)
        # [cheesecake] Never quite full marks, so the middle of a strong edge still wins
        return edge / (edge + 0.6 * self.norm), free, px + 4 * n

    def score(self, x, y, r, h):
        """(match, share in view) of an upright cylinder."""
        if not (12 <= r <= 45 and 30 <= h <= 230):
            return -1.0, 0.0
        n = len(RIM)
        px = self.view.to_pixel(np.c_[np.r_[RIM, RIM] * r + (x, y), np.repeat([h, 0.0], n)])
        hull = cv2.convexHull(np.float32(px)).reshape(-1, 2).astype(float)
        loop = np.r_[hull, hull[:1]]
        far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(loop, axis=0), axis=1))]
        s = np.linspace(0, far[-1], 64, endpoint=False)
        edge, free, beyond = self._along(np.c_[np.interp(s, far, loop[:, 0]), np.interp(s, far, loop[:, 1])])
        rim, rim_free, _ = self._along(px[:n])
        if free.sum() < 8 or rim_free.sum() < 8:
            return -1.0, float(free.mean())
        # [cheesecake] Just outside must be table, or the outline follows an inner ring
        spill = self._pick(self.other, beyond)[free].mean()
        lo, hi = hull.min(0), hull.max(0)
        both = np.prod(np.maximum(0, np.minimum(hi, self.box[2:]) - np.maximum(lo, self.box[:2])))
        fills = both / (np.prod(hi - lo) + np.prod(self.box[2:] - self.box[:2]) - both) if self.fixed_box else 1
        return float(0.6 * edge[free].mean() + 0.4 * rim[rim_free].mean() - 0.4 * spill - max(0, 0.8 - fills)), float(free.mean())


def _search(value, start, step, tries):
    start = np.array(start, float)
    first = np.r_[[start], start + np.diag(step)]
    got = minimize(lambda u: -value(u), start, method="Nelder-Mead", options={"initial_simplex": first, "maxfev": tries, "xatol": 0.1, "fatol": 1e-4})
    return -float(got.fun), got.x


def _usual(r, h):
    return max(np.exp(-(((2 * r - w) / 4) ** 2) - ((h - t) / 10) ** 2) for w, t in CANS)


def fit_round(img, box, view, hidden=None, can=False):
    """Upright round item whose edges match the picture best, or None. can: prefer usual can sizes."""
    e = Edges(img, box, view, hidden)
    middle = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
    first = []
    for w, h in [*CANS, (75, 95), (80, 200), (45, 60)]:
        x, y = view.to_table(middle, h / 2)[:2]
        v, at = _search(lambda u: e.score(*u, w / 2, h)[0], (x, y), (6, 6), 45)
        first.append((v + 0.08 * (can and (w, h) in CANS), (*at, w / 2, h)))
    whole = lambda u: e.score(*u)[0] + (0.08 * _usual(u[2], u[3]) if can else 0)
    v, u = max((_search(whole, u, (4, 4, 4, 12), 170) for _, u in sorted(first, key=lambda f: -f[0])[:3]), key=lambda f: f[0])
    score, seen = e.score(*u)
    return Round(*map(float, u), score, seen) if score >= GOOD and seen >= SEEN else None


def find_again(img, near, view, hidden=None, reach=30):
    """The same item in a new picture, size known, at most `reach` mm from where it was. None if not clearly seen."""
    px = view.to_pixel(np.c_[np.r_[RIM, RIM] * near.r + (near.x, near.y), np.repeat([near.h, 0.0], len(RIM))])
    e = Edges(img, (*np.floor(px.min(0)), *np.ceil(px.max(0))), view, hidden)
    # [cheesecake] The item may have moved, so its old box says nothing
    e.fixed_box = False
    def value(u):
        # [cheesecake] A place mostly under the arm must not win over the real one
        score, seen = e.score(*u, near.r, near.h)
        return score if seen >= SEEN else -1.0

    # [cheesecake] Out from the last place, which is itself the first try. The match fades within 4 mm
    steps = np.arange(-(reach // 5), reach // 5 + 1) * 5
    grid = sorted(((value((near.x + a, near.y + b)), near.x + a, near.y + b) for a in steps for b in steps), reverse=True)
    best = max((_search(value, at, (3, 3), 50) for _, *at in [(0, near.x, near.y), *grid[:4]]), key=lambda f: f[0])
    score, seen = e.score(*best[1], near.r, near.h)
    if score < max(GOOD, SAME * near.score) or seen < SEEN or np.hypot(*(best[1] - (near.x, near.y))) > reach:
        return None
    return Round(*map(float, best[1]), near.r, near.h, score, seen)
