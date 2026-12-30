import time


class Progress:
    """How far a long job is, by stage, and the time it still needs."""

    def __init__(self, title, stages):
        self.title, self.state = title, "running"
        # [cheesecake] seconds is a first guess, the real pace replaces it
        self.stages = [dict(name=n, seconds=float(s), done=0.0, start=None, took=None) for n, s in stages]
        self.start, self.end, self.most = time.monotonic(), None, 0.0

    def to(self, name, done=None):
        """Stage `name` is this far, 0 to 1. None = running, not measurable."""
        now = time.monotonic()
        for s in self.stages:
            if s["name"] == name:
                s["start"] = s["start"] or now
                s["done"] = done
                if done == 1:
                    s["took"] = s["took"] or now - s["start"]
                return
            if s["took"] is None:
                s["took"], s["done"] = now - (s["start"] or now), 1.0

    def finish(self, state):
        self.state, self.end = state, time.monotonic()
        if state == "done":
            self.to(self.stages[-1]["name"], 1.0)

    def _left(self, s, now):
        if s["done"] == 1:
            return 0.0
        if s["start"] is None:
            return s["seconds"]
        gone = now - s["start"]
        if s["done"] and s["done"] >= 0.15:
            return gone / s["done"] * (1 - s["done"])
        return max(s["seconds"] - gone, 3.0)

    def public(self):
        now = self.end or time.monotonic()
        gone, left = now - self.start, sum(self._left(s, now) for s in self.stages)
        if self.state == "running":
            # [cheesecake] The bar never runs backwards when a stage turns out slower
            self.most = max(self.most, min(gone / max(gone + left, 0.1), 0.99))
        return {
            "title": self.title,
            "state": self.state,
            "done": 1.0 if self.state == "done" else self.most,
            "gone_s": round(gone),
            "left_s": round(left) if self.state == "running" else None,
            "stages": [{"name": s["name"], "done": s["done"], "started": s["start"] is not None or s["done"] == 1, "took_s": s["took"] and round(s["took"], 1)} for s in self.stages],
        }
