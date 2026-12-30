# Learning to grip in simulation

The hand practises on items of many shapes in MuJoCo. What it learns is a small, bounded change to the grasp the planner already makes. The real arm never explores.

## Setup

In the Grabby folder:

```
.venv\Scripts\python -m pip install -r training\requirements.txt
```

## Use

| Command | Does |
|---|---|
| `python -m training.view --kind bottle` | Watch one pick |
| `python -m training.view --kind mug --policy` | The same with what was learned |
| `python -m training.train --minutes 20 --install` | Train, test on unseen items, put it into the app only if it is better |
| `python -m training.train --test data\training\best.npz` | Only the test |

In the app, tick **Learned grasp**. It is off by default and hidden until something is learned.

## How it works

| Part | File |
|---|---|
| Items: 7 kinds to train on, 4 other kinds only for the test | `shapes.py` |
| Hand, table and one item | `sim.py` |
| One try: new item, unsure camera, grasp, reward | `env.py` |
| Learning: 8 grasps on each item are compared, better ones become more likely (PPO, one decision per try) | `train.py` |
| What the network sees and may change, shared with the app | `grabby/learned.py` |

The network sees the item's outline, height, how sure the height is, and the planned grip. It may change: depth along the fingers (12 mm), height (25 mm), press onto the palm (6 mm), thumb turn (150 of 1000), and how far thumb, index and middle close (300 of 1000).

## Safety

- Every changed grasp goes through the planner's checks again: reach, table, other items, elbow. If it fails, half the change is tried, then the usual grasp.
- Speed, table barrier, collision stop, the question before each pick and Stop are not part of what is learned.

## Limits

- The hand is mounted sideways, so an item must reach about 25 mm above the wrist's lowest height. Learning cannot make short or flat items reachable.
- Friction and motor strength are guesses, varied during training. A gain in simulation is not yet a gain on the real arm.
