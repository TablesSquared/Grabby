import statistics
import time

from .hand import HandError

# [cheesecake] Joint to touch sensor. Thumb turn has no sensor and stays put.
SENSOR = {0: 0, 2: 1, 3: 2, 4: 3, 5: 4}
NAMES = ["Thumb", "Index", "Middle", "Ring", "Little"]

STEP = 10        # [cheesecake] Closing per sensor reading, out of 1000
LEAD = 30        # [cheesecake] Most a finger may be told to go past where it is
SPEED = 200
STUCK_READS = 12
TIMEOUT_S = 25


class ThumbBlocked(HandError):
    pass


class SoftGrip:
    """Closes the fingers a little per sensor reading. Each stops on its own force."""

    def __init__(self, hand, limit_n, max_current, ends=None, thumb_first=None, motor_only=False):
        """ends: {joint: furthest position}, only these fingers move. thumb_first: the thumb goes here, the fingers close, then the thumb.
        motor_only: a finger with a bad touch sensor goes by its motor alone."""
        self.ends = ends or dict.fromkeys(SENSOR, 1000)
        self.used = {j: i for j, i in SENSOR.items() if j in self.ends}
        self.thumb_first = thumb_first
        self.hand, self.limit, self.max_current = hand, limit_n, max_current
        self.motor_only, self.deaf = motor_only, set()
        self.push, self.time = STEP * 2 if motor_only else STEP, TIMEOUT_S * 2 if motor_only else TIMEOUT_S
        self.done, self.peak = {}, dict.fromkeys(SENSOR, 0)
        self.high = dict.fromkeys(SENSOR, 0)
        self.end = time.monotonic() + self.time
        reads = [self._touch() for _ in range(5)]
        self.zero = [statistics.median(r[i]["force"] for r in reads) for i in range(5)]
        pressed = [f"{NAMES[i]} {z:.2f} N" for i, z in enumerate(self.zero) if z >= limit_n and i in self.used.values()]
        if motor_only:
            self.deaf |= {j for j, i in self.used.items() if self.zero[i] >= limit_n}
        elif pressed:
            raise HandError(f"Already pressed before gripping: {', '.join(pressed)}. Open the hand first")
        self.motors, self.touch = hand.motors(), reads[-1]
        self.targets = list(self.motors["positions"])
        self.best = {j: (self.targets[j], 0) for j in SENSOR}

    def _touch(self):
        touch = self.hand.touch()
        faulty = [j for j, i in self.used.items() if not touch[i]["ok"]]
        bad = [NAMES[self.used[j]] for j in faulty]
        if self.motor_only:
            self.deaf.update(faulty)
        elif bad:
            raise HandError(f"Touch sensor fault: {', '.join(bad)}. No grip without it")
        return touch

    def step(self):
        """One reading and one small move. True when every finger has stopped."""
        self.touch, self.motors = self._touch(), self.hand.motors()
        late = time.monotonic() > self.end
        fingers = [j for j in self.used if j]
        waiting = []
        if self.thumb_first is not None and 0 not in self.done:
            there = self.motors["positions"][0] >= self.thumb_first - 15
            if not there:
                waiting = fingers
            elif any(j not in self.done for j in fingers):
                waiting = [0]
                self.targets[0] = self.thumb_first
        for j, i in self.used.items():
            force = 0.0 if j in self.deaf else self.touch[i]["force"] - self.zero[i]
            self.peak[j] = max(self.peak[j], abs(self.motors["currents"][j]))
            pos = self.motors["positions"][j]
            if j in waiting:
                # [cheesecake] Not its turn, so standing still means nothing
                self.best[j] = (pos, 0)
                # [cheesecake] The waiting thumb may feel the item already, it still closes in last
                if j and force >= self.limit:
                    self.done[j], self.targets[j] = "touching", pos
            elif j not in self.done and not j and self.motor_only and all(self.done.get(k) == "closed" for k in fingers):
                # [cheesecake] Fingers met nothing, so the thumb would only hit them
                self.done[j], self.targets[j] = "not used", pos
            elif j not in self.done:
                self.done[j] = self._why_stop(j, force, pos, late)
                if self.done[j]:
                    self.targets[j] = pos
                else:
                    del self.done[j]
                    self.targets[j] = min(self.ends[j], self.targets[j] + self.push, pos + LEAD)
            # [cheesecake] Other fingers can push the item into a stopped one, so ease off
            elif force > 1.5 * self.limit:
                self.targets[j] = max(0, pos - STEP)
        self.hand._go(self.targets, SPEED)
        return len(self.done) == len(self.used)

    def _why_stop(self, j, force, pos, late):
        if force >= self.limit:
            return "touching"
        # [cheesecake] Item against the finger but not its tip: motor load or no progress
        self.high[j] = self.high[j] + 1 if abs(self.motors["currents"][j]) > self.max_current else 0
        best, still = self.best[j]
        self.best[j] = (pos, 0) if pos > best + 3 else (best, still + 1)
        if pos >= self.ends[j] - 10:
            return "closed"
        if self.high[j] >= 2 or self.best[j][1] >= STUCK_READS:
            return "blocked"
        return "timed out" if late else None

    def result(self):
        felt = lambda j, i: "no touch sensor" if j in self.deaf else f"{self.touch[i]['force'] - self.zero[i]:.2f} N"
        return ", ".join(f"{NAMES[i]} {self.done[j]} {felt(j, i)}, at {self.motors['positions'][j]}, motor peak {self.peak[j]}" for j, i in self.used.items())


# [cheesecake] Wrap: the joints push towards this until the item stops them. Q's 53 mm can stopped them at 50, 480 and 570
PUSH = {0: 400, 2: 700, 3: 750}
# [cheesecake] A joint that gets past this has nothing in front of it
STOPPED = {0: 300, 2: 640, 3: 585}
# [cheesecake] Readings the closed hand keeps squeezing before it is judged
SETTLE_READS = 8
WRAP_SPEED, WRAP_STEP, SQUEEZE_SPEED = 300, 40, 600
# [cheesecake] The wrap goes by the motors, so the slow touch reading is only for the page
TOUCH_EVERY = 5


class WrapGrip:
    """Holds an item against the palm, the thumb is turned round it already: index, middle, then the thumb close until the item stops them, and keep pushing."""

    def __init__(self, hand, pose, max_current):
        self.hand, self.max_current = hand, max_current
        self.done, self.peak = {}, dict.fromkeys(SENSOR, 0)
        self.touch, self.motors = hand.touch(), hand.motors()
        self.targets = [0, pose[1], 0, 0, 0, 0]
        self.best, self.high = dict.fromkeys(PUSH, (0, 0)), dict.fromkeys(PUSH, 0)
        self.settle, self.last, self.reads = 0, [0, 0, 0], 0
        self.end = time.monotonic() + TIMEOUT_S

    def step(self):
        """One reading and one small move. True when the hand has closed."""
        self.reads += 1
        if self.reads % TOUCH_EVERY == 0:
            self.touch = self.hand.touch()
        self.motors = self.hand.motors()
        late, now = time.monotonic() > self.end, self.motors["positions"]
        # [cheesecake] One at a time, in Q's order
        j = next((j for j in (2, 3, 0) if j not in self.done), None)
        if j == 0 and not self._stopped(now):
            # [cheesecake] Fingers met nothing, so the thumb would only hit them
            self.done[0], j = "not used", None
        if j is not None:
            pos, load = now[j], abs(self.motors["currents"][j])
            self.peak[j] = max(self.peak[j], load)
            best, still = self.best[j]
            self.best[j] = (pos, 0) if pos > best + 3 else (best, still + 1)
            # [cheesecake] A finger that moves is not blocked, however hard its motor works
            self.high[j] = self.high[j] + 1 if load > self.max_current and self.best[j][1] and pos > 20 else 0
            if pos >= PUSH[j] - 15:
                self.done[j] = "closed"
            elif self.best[j][1] >= STUCK_READS or self.high[j] >= 2:
                self.done[j] = "blocked"
            elif late:
                self.done[j] = "timed out"
            # [cheesecake] A stopped joint keeps its target past the item, that push is what holds it
            self.targets[j] = PUSH[j] if j in self.done else min(PUSH[j], max(self.targets[j], pos) + WRAP_STEP, pos + 100)
        if len(self.done) == 3 and self._stopped(now):
            self.squeeze()
        else:
            self.hand._go(self.targets, WRAP_SPEED)
        now = [now[j] for j in PUSH]
        # [cheesecake] A finger that still travels is not held by anything yet
        still = max(abs(a - b) for a, b in zip(now, self.last)) <= 3
        self.last = now
        self.settle = self.settle + 1 if len(self.done) == 3 and still else 0
        return self.settle > SETTLE_READS or late and len(self.done) == 3

    def squeeze(self):
        """All three push at once, as far as the item lets them. The hand limits its own motor load."""
        self.targets = [1000, self.targets[1], 1000, 1000, 0, 0]
        self.hand._go(self.targets, SQUEEZE_SPEED)

    def _stopped(self, now):
        return any(now[j] < STOPPED[j] for j in (2, 3))

    def held(self):
        """The item still stops a finger and the thumb. One finger is enough, a wrong no would throw the item."""
        now = self.hand.motors()["positions"]
        return self._stopped(now) and now[0] < STOPPED[0]

    def result(self):
        return ", ".join(f"{NAMES[SENSOR[j]]} {self.done[j]}, at {self.motors['positions'][j]}, motor peak {self.peak[j]}" for j in PUSH)


# [cheesecake] Newtons that count as the first touch of an egg, and closing per reading
FEEL, GENTLE_STEP = 0.2, 5
GENTLE_READS = 5


class GentleGrip(SoftGrip):
    """For an egg: fingers, then thumb, stop at the first light touch. Then all tighten together up to the limit. Only with working touch sensors."""

    def __init__(self, hand, limit_n, max_current, ends):
        super().__init__(hand, limit_n, max_current, ends)
        self.firm, self.limit = limit_n, FEEL
        self.end += TIMEOUT_S
        self.tight, self.steady, self.still, self.far, self.load = False, 0, 0, 0, 0

    def _forces(self):
        return {j: self.touch[i]["force"] - self.zero[i] for j, i in self.used.items()}

    def step(self):
        self.touch, self.motors = self._touch(), self.hand.motors()
        now, force, late = self.motors["positions"], self._forces(), time.monotonic() > self.end
        for j in self.used:
            self.peak[j] = max(self.peak[j], abs(self.motors["currents"][j]))
        top, end = max(force.values()), False
        closer = lambda j: min(self.ends[j], self.targets[j] + GENTLE_STEP, now[j] + LEAD)
        if top > 1.5 * self.firm:
            self.steady = 0
            self.targets = [max(0, v - STEP) if j in self.used else v for j, v in enumerate(self.targets)]
            end = late
        elif not self.tight:
            for j in [j for j in (2, 3) if j not in self.done] or [0]:
                why = self._why_stop(j, force[j], now[j], late)
                if j == 0 and "touching" not in (self.done[2], self.done[3]):
                    # [cheesecake] Fingers met nothing, so the thumb would only hit them
                    why = "not used"
                if why:
                    self.done[j], self.targets[j] = why, now[j]
                else:
                    self.targets[j] = closer(j)
            self.tight = self.done.get(0) == "touching"
            end = len(self.done) == 3 and not self.tight
        else:
            far = sum(now[j] for j in self.used)
            self.far, self.still = (far, 0) if far > self.far + 3 else (self.far, self.still + 1)
            self.load = self.load + 1 if max(abs(self.motors["currents"][j]) for j in self.used) > self.max_current else 0
            # [cheesecake] The targets stay a little past the egg, that push holds it
            if top >= self.firm * (0.8 if self.steady else 1) or late or self.still >= STUCK_READS or self.load >= 2:
                self.steady += 1
            else:
                self.steady = 0
                for j in self.used:
                    self.targets[j] = closer(j)
            end = self.steady >= GENTLE_READS
        self.hand._go(self.targets, SPEED)
        return end

    def held(self):
        """The thumb and a finger still feel it."""
        self.touch = self._touch()
        force = self._forces()
        return self.tight and min(force[0], max(force[2], force[3])) >= FEEL / 2


# [cheesecake] How far past the preset thumb, index and middle may go until they touch
MORE = {0: 600, 2: 250, 3: 250}
# [cheesecake] Index and middle may always close this far, just before they meet the thumb
FINGERS_END = 550


def is_egg(name):
    return name.lower().split()[-1:] in (["egg"], ["eggs"])


def choose(presets, width, item=""):
    """Preset for an item this wide: own ones first, then the narrowest range, else the nearest. An egg always gets its own grip."""
    if is_egg(item):
        return next(p for p in presets if p.get("only") == "egg")
    presets = [p for p in presets if not p.get("only")]
    off = lambda p: max(p["from"] - width, width - p["to"], 0)
    return min(presets, key=lambda p: (off(p) > 0, off(p), not p["own"], p["to"] - p["from"]))


def preset_grip(hand, pose, limit_n, max_current, wrap=False, gentle=False):
    """Swings the thumb behind the item with the fingers open, ready to close. Both: fingers, then thumb."""
    hand._go([0, pose[1], 0, 0, 0, 0])
    hand._wait_still()
    # [cheesecake] A wrapped item may stop the thumb turn early, from here it is round it already
    if hand.positions()[1] < pose[1] - (250 if wrap else 80):
        hand._go([0] * 6)
        raise ThumbBlocked("The item blocks the thumb")
    if wrap:
        return WrapGrip(hand, pose, max_current)
    ends = {j: min(1000, max(pose[j] + more, FINGERS_END if j else 0)) for j, more in MORE.items()}
    if gentle:
        return GentleGrip(hand, limit_n, max_current, ends)
    return SoftGrip(hand, limit_n, max_current, ends, pose[0], motor_only=True)
