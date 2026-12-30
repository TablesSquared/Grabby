# Smarter grasping: research and plan

Branch `reinforcement-learning`. Checked 2026-12-29 by ChatGPT (learning), Gemini (mapping) and Claude (check of the main claims). The working version is on `main`, tag `v0.2.0`.

Goal: keep finding items as now, get a better 3D shape of the item, and learn which grasp works, so more kinds of items can be picked.

## Recommendation

1. **Shape:** SAM 2.1 for the outline, then a metric depth model held to the known table plane. A mesh model only for items that are neither round nor boxy.
2. **Learning:** keep the planner. Train a scorer in MuJoCo that ranks the planner's own grasps and nudges gap, height and finger ends. One pick is one decision with one reward, the simplest form of reinforcement learning (contextual bandit). Finger closing by residual learning can follow.
3. **Not yet:** one network from camera to motors. It needs the most data, transfers worst to the real arm and is hard to keep safe.

Why ranking first: on the real arm the failures came from where the hand was and how the fingers closed. The planner already rejects unsafe ways, so the learned part can only choose among ways that passed that check.

## What was tried here

- BrainCo's Revo 2 model loads in MuJoCo on this PC, natively on Windows: 11 joints, 6 of them driven, 5 coupled, 0.39 kg. It has no motors or tuned contacts yet, they must be added.
- The empty hand runs at about 17,800 steps per second on one CPU core (2 ms steps). With an item in contact it will be slower, not measured.

## Learning: options

| Option | Data needed | Risk on the real arm | Fits 8 GB GPU | Verdict |
|---|---|---|---|---|
| Rank and nudge the planner's grasps | Low | Low, all limits stay in charge | Yes, CPU is enough | **First** |
| Residual learning on the finger closing | Medium | Medium, needs force limits | Yes | Second |
| Residual learning on the whole motion | High | High | Perhaps | Later |
| Camera to motors, end to end | Highest | Highest | Poor | No |

Background: [Residual Policy Learning](https://arxiv.org/abs/1812.06298), [RL for a multi-fingered hand from vision and touch](https://arxiv.org/pdf/2306.03484).

### First environment

| Part | Design |
|---|---|
| Scene | Revo 2 model on a moving wrist, table, one item. The MG400 is a wrist path with its real limits, not simulated joints |
| Observation | Item points (512) or size and pose with uncertainty, planned grasp, free space. After closing: finger positions and motor load |
| Action | Choice among the planner's grasps, plus small bounded changes: gap, height, slide, finger ends |
| Reward | +1 if the item is still held after lifting 100 mm and a shake. Minus for touching it before closing, tipping it, or too much load |
| Randomised | Size, mass, friction, item position by 5 mm, height error, motor strength, delay |
| Network | Small MLP on numbers first, PointNet when shapes come from the mapping |
| Algorithm | Supervised success scorer, then contextual bandit. PPO or SAC only for the finger closing |
| Items | Primitives first, then [YCB](https://ycb-benchmarks.s3.amazonaws.com/index.html) (CC BY 4.0) |

### Simulators

| Simulator | Verdict |
|---|---|
| [MuJoCo](https://github.com/google-deepmind/mujoco) | **Use.** Apache-2.0, native Windows |
| [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground), [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) | Later, for GPU batches in WSL2. Apache-2.0. Memory on 8 GB not measured |
| [ManiSkill3](https://github.com/haosulab/ManiSkill) | No. GPU simulation in WSL is not supported |
| [Isaac Lab](https://github.com/isaac-sim/IsaacLab) | No. Documented for 16 GB GPU memory or more |

## Mapping: options

| Need | Use | Why not the others |
|---|---|---|
| Outline from the found box | [SAM 2.1](https://github.com/facebookresearch/sam2) tiny or small, Apache-2.0 | SAM 3 is heavier with its own licence, FastSAM is AGPL |
| Depth in mm | `DA3METRIC-LARGE` from [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), Apache-2.0. Compare with [MoGe](https://github.com/microsoft/MoGe), whose weights are non-commercial | `DA3-BASE` does not give metric depth |
| Full shape of odd items | [TripoSR](https://github.com/VAST-AI-Research/TripoSR), MIT, about 6 GB. Or [SPAR3D](https://github.com/Stability-AI/stable-point-aware-3d), about 7 GB in low-memory mode, own licence | [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) needs 32 GB. TRELLIS, Hunyuan3D-2, InstantMesh, VGGT and MASt3R were reported above 8 GB |
| True shape, all sides | Turn the held item in front of the camera and carve it from the outlines. Needs no new hardware | Works only after a pick |

Steps from picture to mesh in robot mm:

1. OWLv2 box, as now.
2. SAM 2.1 outline.
3. Metric depth, corrected with the bare table around the item, whose true distance is known.
4. Round or box fit, as now. If it agrees with the depth within 10 mm, use it.
5. Otherwise a mesh model. Scale and place it so its outline matches and it stands on the table.
6. If the outline match is under 0.8, fall back to today's shape and say it is unsure.

Single-picture models invent the hidden side. Treat it as a guess and prefer grasps on the seen side.

**No new hardware** (decided 2026-12-30): the LifeCam and software only.

**SAM 2.1 small, tried 2026-12-30** on 5 real LifeCam pictures of the can, against today's outline (GrabCut):

- It follows the whole can. GrabCut cuts off up to 11 % on the shiny rim.
- Its own score is 0.92 to 0.96 on the can and 0.41 to 0.56 on a box without an item, so it can refuse a false find. GrabCut always gives an outline.
- 0.2 to 0.3 s per picture and 542 MB of GPU memory. Not yet in the app.

## Repositories to use

| Repository | Use | Licence | Last push |
|---|---|---|---|
| [BrainCoTech/revo2_description](https://github.com/BrainCoTech/revo2_description) | Hand model for the simulator | Apache-2.0 | 2026-12-18 |
| [HarvestX/MG400_ROS2](https://github.com/HarvestX/MG400_ROS2) | Arm model | Apache-2.0 | 2026-12-23 |
| [google-deepmind/mujoco](https://github.com/google-deepmind/mujoco) | Simulator | Apache-2.0 | 2026-12-29 |
| [DLR-RM/stable-baselines3](https://github.com/DLR-RM/stable-baselines3) | PPO and SAC for the finger closing | MIT | 2026-12-11 |
| [facebookresearch/sam2](https://github.com/facebookresearch/sam2) | Outline | Apache-2.0 | 2026-05-30 |
| [ByteDance-Seed/Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3) | Depth | Apache-2.0 for the metric model | 2026-07-27 |
| [VAST-AI-Research/TripoSR](https://github.com/VAST-AI-Research/TripoSR) | Mesh of odd items | MIT | 2026-06-04 |
| [hsp-iit/rl-icub-dexterous-manipulation](https://github.com/hsp-iit/rl-icub-dexterous-manipulation) | To read: multi-finger grasp learning in MuJoCo | BSD-3-Clause | 2024-02-13 |
| [Bobyue0118/BrainCo-Revo2-Dex-Retargeting](https://github.com/Bobyue0118/BrainCo-Revo2-Dex-Retargeting) | Later: record grasps by showing your own hand | MIT | 2026-04-29 |

[DexGraspNet](https://github.com/PKU-EPIC/DexGraspNet) (1.32 million grasps, non-commercial) is for the Shadow Hand, so its grasps do not carry over.

## Order of work

1. Simulator scene with the hand. Repeat the known good can grasp in it: fingers must stop near index 480, middle 570, thumb 50. If they do not, fix the model before any training.
2. Label the planner's grasps on simple shapes: held or not.
3. Train the scorer. Compare with today's planner on shapes it never saw.
4. Mapping: SAM 2.1 and metric depth beside today's shape fit. Measure can, bottle, box and mug with a ruler at 5 places. Goal: height within 5 mm.
5. Join both. On the real arm, start with foam or empty items.

**Pass:** more items held in simulation than with today's planner on unseen shapes, no more unsafe grasps, and cans on the real arm no worse than now.

## Safety

- No exploring on the real arm. Training is in simulation only, and the trained model does not change while it is in use.
- Table barrier, workspace, elbow limit, collision check, speed limits, the yes before every pick and Stop stay outside the learned part.

## Not verified

- Speed and memory of any of these models together with OWLv2 on this computer.
- Depth accuracy on shiny cans with the LifeCam.
- Training time. Measure it at step 2.
- Memory numbers without a link here come from Gemini's search.
