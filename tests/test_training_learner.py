import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("mujoco")
from grabby.learned import ACTIONS, FEATURES, Policy  # noqa: E402
from training import train  # noqa: E402


class Pool:
    def map(self, f, jobs, chunksize=1):
        return [f(j) for j in jobs]


def test_learner_finds_the_best_grasp_for_each_item(monkeypatch, tmp_path):
    # [cheesecake] A made-up item: how deep it must sit depends on its width, the thumb must turn less
    def seen(job):
        return np.random.default_rng(job[0]).uniform(0, 1, FEATURES).astype(np.float32)

    def tries(job):
        x = seen(job)
        off = [abs(np.clip(a[0], -1, 1) - (1.2 * x[0] - 0.6)) + abs(np.clip(a[3], -1, 1) + 0.5) for a in job[2]]
        return x, [1 - o for o in off], [o < 0.35 for o in off]

    monkeypatch.setattr(train, "look", seen)
    monkeypatch.setattr(train, "tries", tries)
    path = train.train(train.options(["--minutes", "0.25", "--out", str(tmp_path)]), Pool())
    held = train.compare(Pool(), Policy.load(path), (), train.FINAL, 300)[1]
    assert held[:, 0].mean() < 0.3 and held[:, 1].mean() > 0.8
    gain, sure = train.doubt(held)
    assert gain > sure
    assert Policy.load(path).act(np.zeros(FEATURES)).shape == (ACTIONS,)
