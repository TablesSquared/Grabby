import argparse
import csv
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from grabby.learned import ACTIONS, FEATURES, POLICY, Policy

from .env import GraspEnv
from .shapes import TEST_KINDS, TRAIN_KINDS

# [cheesecake] Seeds of the final test and of the check during training, never trained on
FINAL, CHECK = 900_000_000, 800_000_000
EARLY_STOP_KL = 0.03


def tries(job):
    """One item, several grasps: (features, rewards, held)."""
    seed, kinds, actions = job
    env = GraspEnv(kinds)
    obs = env.reset(seed)
    out = [env.step(a) for a in actions]
    return obs, [r for _, r, _, _ in out], [i["result"].held for *_, i in out]


def compare(pool, policy, kinds, first, n):
    """Usual and learned grasp on the same items with the same luck. Rewards and holds as (n, 2)."""
    seeds = range(first, first + n)
    seen = pool.map(look, [(s, kinds) for s in seeds], chunksize=4)
    jobs = [(s, kinds, [np.zeros(ACTIONS), policy.act(x)]) for s, x in zip(seeds, seen)]
    got = pool.map(tries, jobs, chunksize=2)
    return np.array([g[1] for g in got]), np.array([g[2] for g in got], float)


def look(job):
    """Only what the policy sees of an item."""
    return GraspEnv(job[1]).reset(job[0])


def doubt(held):
    """95 % range of the gain in percent points, from the same items picked twice."""
    gain = held[:, 1] - held[:, 0]
    return 100 * gain.mean(), 196 * gain.std(ddof=1) / len(gain) ** 0.5


def export(net, info):
    layers = [(m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy()) for m in net if hasattr(m, "weight")]
    return Policy(layers, np.zeros(FEATURES, np.float32), np.ones(FEATURES, np.float32), info)


def train(a, pool):
    import torch

    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    rng = np.random.default_rng(a.seed)
    net = torch.nn.Sequential(torch.nn.Linear(FEATURES, 64), torch.nn.Tanh(), torch.nn.Linear(64, 64), torch.nn.Tanh(), torch.nn.Linear(64, ACTIONS))
    # [cheesecake] Starts as today's grasp
    torch.nn.init.zeros_(net[-1].weight)
    torch.nn.init.zeros_(net[-1].bias)
    log_std = torch.nn.Parameter(torch.full((ACTIONS,), -0.9))
    opt = torch.optim.Adam([{"params": net.parameters(), "lr": 1e-3}, {"params": [log_std], "lr": 5e-3}])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    best, start, count = -9.0, time.time(), 0
    with open(out / "log.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["minutes", "tries", "reward", "held", "check_usual", "check_learned", "spread"])
        step = 0
        while time.time() - start < a.minutes * 60:
            seeds = [int(s) for s in rng.integers(CHECK, size=a.items)]
            obs = torch.from_numpy(np.stack(pool.map(look, [(s, TRAIN_KINDS) for s in seeds], chunksize=4)))
            with torch.no_grad():
                dist = torch.distributions.Normal(net(obs), log_std.exp())
                act = dist.sample((a.grasps,)).transpose(0, 1)
                old = dist.log_prob(act.transpose(0, 1)).sum(-1).T
            got = pool.map(tries, [(s, TRAIN_KINDS, list(x)) for s, x in zip(seeds, act.numpy())], chunksize=1)
            rew = torch.tensor([g[1] for g in got], dtype=torch.float32)
            # [cheesecake] Each grasp is judged against the others on the same item
            adv = rew - rew.mean(1, keepdim=True)
            adv = adv / (adv.std() + 1e-6)
            for _ in range(10):
                mean = net(obs)[:, None]
                new = torch.distributions.Normal(mean, log_std.exp())
                ratio = (new.log_prob(act).sum(-1) - old).exp()
                gain = torch.min(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                # [cheesecake] Past the limits an action changes nothing more, so stay inside
                loss = -gain + 0.02 * (mean.abs() - 1).clamp(min=0).square().mean() - 0.002 * new.entropy().sum(-1).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                with torch.no_grad():
                    log_std.clamp_(-2.3, -0.3)
                if (old - (ratio.log() + old)).mean() > EARLY_STOP_KL:
                    break
            count += rew.numel()
            row = [round((time.time() - start) / 60, 2), count, round(float(rew.mean()), 3), round(float(np.mean([g[2] for g in got])), 3)]
            if step % a.check_every == 0:
                policy = export(net, f"{count} tries, seed {a.seed}")
                r, held = compare(pool, policy, TRAIN_KINDS, CHECK, a.check)
                row += [*held.mean(0).round(3), round(float(log_std.exp().mean()), 3)]
                if r[:, 1].mean() > best:
                    best = r[:, 1].mean()
                    policy.save(out / "best.npz")
            print(*row, flush=True)
            log.writerow(row)
            f.flush()
            step += 1
    return out / "best.npz"


def judge(pool, path, n, install):
    """The final test on unseen items. Only a policy that is better is put into the app."""
    policy, ok = Policy.load(path), True
    for name, kinds in (("known kinds, new items", TRAIN_KINDS), ("kinds never trained on", TEST_KINDS)):
        _, held = compare(pool, policy, kinds, FINAL, n)
        gain, sure = doubt(held)
        ok &= gain - sure > 0 if kinds is TRAIN_KINDS else gain > -sure
        print(f"{name}: usual {100 * held[:, 0].mean():.1f} %, learned {100 * held[:, 1].mean():.1f} %, gain {gain:+.1f} ± {sure:.1f} points, {n} items", flush=True)
    if install and ok:
        policy.save(POLICY)
        print(f"Put into the app: {POLICY}")
    elif install:
        print("Not clearly better, so the app keeps what it has")


def options(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--minutes", type=float, default=20)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) * 5 // 8))
    p.add_argument("--items", type=int, default=96)
    p.add_argument("--grasps", type=int, default=8)
    p.add_argument("--check", type=int, default=200)
    p.add_argument("--check-every", type=int, default=5)
    p.add_argument("--final", type=int, default=600)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/training")
    p.add_argument("--install", action="store_true", help="put it into the app if it is better")
    p.add_argument("--test", metavar="FILE", help="only test this policy")
    return p.parse_args(argv)


def main():
    a = options()
    with get_context("spawn").Pool(a.workers) as pool:
        judge(pool, a.test or train(a, pool), a.final, a.install)


if __name__ == "__main__":
    main()
