# Heuristic Learning — Multi-Simulator Pure-Vision RGB-D Collection

[English](README.md) | [简体中文](README_zh.md) | [Full Experiment Log](EXPERIMENT_LOG.md)

Pure-code robotic manipulation policies discovered via **Heuristic Learning** (inspired by [Beating Neural Nets with Heuristic Learning](https://trinkle23897.github.io/beating-neural-nets/)).

Across **every single benchmark** in this repository:
- **Zero object coordinates / zero goal coordinates** (`--strip_privileged`, all `*_pos`, `*_quat`, `obs[4:7]`, `obs[36:39]`, `achieved_goal`, `desired_goal` completely stripped).
- **Zero simulation segmentation masks**.
- **Zero neural networks** (no IL, RL, or VLA weights).
- **Zero runtime LLM calls**.
- **Real-world-faithful inputs ONLY**: camera RGB + metric Depth + calibrated camera intrinsics/extrinsics + robot proprioception + task instruction.

## Summary Results (Pure Vision RGB-D, 8 Simulator Platforms)

| # | Simulator / Platform | Suite | Episodes | Success Rate | Policy / Harness |
| :-: | :--- | :--- | :---: | :---: | :--- |
| 1 | **robosuite 1.5.2** (MuJoCo Panda) | `Lift` | 500 | **500/500 (100.00%)** | [`robosuite_rgbd/`](robosuite_rgbd/eval_robosuite_rgbd.py) |
| 2 | **Gymnasium-Robotics Fetch** (MuJoCo) | `FetchReach-v4` (4-cam closed-loop) | 500 | **500/500 (100.00%)** | [`fetch_rgbd/eval_fetch_rgbd_v2.py`](fetch_rgbd/eval_fetch_rgbd_v2.py) |
| 3 | **Panda-Gym** (PyBullet Franka Panda) | `PandaReach-v3` (3-cam) | 500 | **500/500 (100.00%)** | [`pandagym_rgbd/`](pandagym_rgbd/eval_pandagym_rgbd.py) |
| 4 | **SimplerEnv Google Robot** (SAPIEN) | `PickCokeCan` (Random XY Stress) | 500 | **499/500 (99.80%)** | [`google_robot_rgbd_v4.py`](simpler_env/policies/google_robot_rgbd_v4.py) |
| 5 | **SimplerEnv Google Robot** (SAPIEN) | `PickCokeCan` (Official 3 × 25 Grid) | 75 | **74/75 (98.67%)** | [`google_robot_rgbd_v4.py`](simpler_env/policies/google_robot_rgbd_v4.py) |
| 6 | **SimplerEnv WidowX** (SAPIEN) | `BridgeData` (4 tasks official) | 96 | **95/96 (98.96%)** | [`stage2_rgbd_v3.py`](simpler_env/policies/stage2_rgbd_v3.py) |
| 7 | **Gymnasium-Robotics Fetch** (MuJoCo) | `FetchPickAndPlace-v4` (4-cam closed-loop) | 500 | **492/500 (98.40%)** | [`fetch_rgbd/eval_fetch_rgbd_v2.py`](fetch_rgbd/eval_fetch_rgbd_v2.py) |
| 8 | **LIBERO** (MuJoCo / robosuite Panda) | `LIBERO-Spatial` (10 tasks) | 500 | **488/500 (97.60%)** | [`stage2_rgbd_spatial_v3.py`](libero/policies/stage2_rgbd_spatial_v3.py) |
| 9 | **SimplerEnv Google Robot** (SAPIEN) | `MoveNear` (Jittered 500) | 500 | **484/500 (96.80%)** | [`google_movenear_rgbd_v3.py`](simpler_env/policies/google_movenear_rgbd_v3.py) |
| 10 | **SimplerEnv Google Robot** (SAPIEN) | `MoveNear` (Official 60) | 60 | **57/60 (95.00%)** | [`google_movenear_rgbd_v3.py`](simpler_env/policies/google_movenear_rgbd_v3.py) |
| 11 | **robosuite 1.5.2** (MuJoCo Panda) | `Stack` | 500 | **468/500 (93.60%)** | [`robosuite_rgbd/`](robosuite_rgbd/eval_robosuite_rgbd.py) |
| 12 | **Meta-World Pure RGB-D** (MuJoCo Sawyer) | `MT10` (10 tasks, zero `obs[4:7]`) | 500 | **478/500 (95.60%)** | [`mt_rgbd_v11.py`](metaworld_rgbd/policies/mt_rgbd_v11.py) |
| 13 | **Gymnasium-Robotics Fetch** (MuJoCo) | `FetchPush-v4` (4-cam closed-loop v6) | 500 | **462/500 (92.40%)** | [`fetch_rgbd/eval_fetch_rgbd_v6.py`](fetch_rgbd/eval_fetch_rgbd_v6.py) |
| 14 | **Gymnasium-Robotics Fetch** (MuJoCo) | `FetchSlide-v4` (dual-regime overhead RGB-D v17) | 500 | **428/500 (85.60%)** | [`fetch_rgbd/eval_fetch_rgbd_v17.py`](fetch_rgbd/eval_fetch_rgbd_v17.py) |
| 15 | **RoboTwin 2.0** (SAPIEN ALOHA-AgileX Dual-Arm) | `click_bell`, `grab_roller`, `stack_blocks_two` | 60 | **57/60 (95.00%)** | [`robotwin_rgbd/`](robotwin_rgbd/eval_robotwin_rgbd.py) |
| 16 | **RoboCasa365** (MuJoCo PandaOmron 12-DOF) | `OpenMicrowave` (50 unseen kitchens) | 50 | **46/50 (92.00%)** | [`rc_rgbd_v30.py`](robocasa_rgbd/policies/rc_rgbd_v30.py) |

> For detailed iteration history, bugs caught, failure diagnoses, and real-world design notes, see [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md).

## Repository Structure

```text
Heuristic Learning/
├── libero/            # LIBERO-Spatial (MuJoCo Panda) — 488/500 (97.60%)
├── simpler_env/       # SimplerEnv WidowX (95/96), Google Robot PickCokeCan (499/500) & MoveNear (484/500)
├── metaworld_rgbd/    # Meta-World MT10 Pure RGB-D (zero obs[4:7]) — 478/500 (95.60%)
├── robosuite_rgbd/    # robosuite 1.5.2 Pure RGB-D — Lift 500/500 (100%), Stack 468/500 (93.6%)
├── fetch_rgbd/        # Gymnasium-Robotics Fetch 4-cam RGB-D — Reach 500/500, PickPlace 492/500, Push 462/500, Slide 428/500
├── pandagym_rgbd/     # PyBullet Panda-Gym 3-cam RGB-D — Reach 500/500 (100%)
├── robocasa_rgbd/     # RoboCasa365 (PandaOmron 12-DOF) pure RGB-D — OpenMicrowave 46/50 (92.00%)
├── EXPERIMENT_LOG.md  # Full engineering & failure-diagnosis log
├── README.md
└── README_zh.md
```
