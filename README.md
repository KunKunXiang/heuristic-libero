# Heuristic Learning on LIBERO

English | [简体中文](README_zh.md)

A **zero-neural-network, pure-code** robotic manipulation benchmark study on [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), inspired by [Beating Neural Nets with Heuristic Learning](https://trinkle23897.github.io/beating-neural-nets/).

Instead of training imitation learning, reinforcement learning, or VLA policies, we use an iterative **Heuristic Learning** loop—code generation, closed-loop simulation, failure diagnostics, and targeted code refinement—to discover a standalone, deterministic Python controller that runs with **no neural networks and no runtime LLM calls**.

## Highlights

- **97.60% (488 / 500)** across all 10 tasks × 50 initial states of **LIBERO-Spatial** using **RGB-D + robot proprioception only** (strictly non-privileged, no simulator object coordinates).
  - **Dev split** (init states `0–24`, 250 episodes): **246 / 250 (98.40%)**
  - **Held-out Test split** (init states `25–49`, 250 episodes): **242 / 250 (96.80%)**
  - **Average episode length**: **139.1 steps**
- **Strict experimental hygiene**:
  - No modification of object poses, physics, or LIBERO BDDL success predicates.
  - Physical friction grasping only (no welding or non-physical attachments).
  - `--strip_privileged` mode strips all object pose keys (`*_pos`, `*_quat`, `object-state`) from observations before passing them to `policy(obs, step)`.
  - Clean dev/test initial-state split to prevent overfitting to evaluation scenes.
- **Lightweight & self-contained**: The final deployed policy ([`policies/stage2_rgbd_spatial_v3.py`](policies/stage2_rgbd_spatial_v3.py)) is a single deterministic Python file depending only on `numpy` and `scipy`.

---

## Results on LIBERO-Spatial (Non-Privileged RGB-D, 500 Episodes)

Evaluated with `stage2_rgbd_spatial_v3` (`--strip_privileged --camera_depths --resolution 256`):

| Task | Instruction | All 50 | Dev (0–24) | Test (25–49) | Avg Steps |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Task 00 | pick up the black bowl between the plate and the ramekin and place it on the plate | **49/50 (98.0%)** | 25/25 | 24/25 | 120.8 |
| Task 01 | pick up the black bowl next to the ramekin and place it on the plate | **50/50 (100.0%)** | 25/25 | 25/25 | 139.9 |
| Task 02 | pick up the black bowl from table center and place it on the plate | **49/50 (98.0%)** | 24/25 | 25/25 | 133.9 |
| Task 03 | pick up the black bowl on the cookie box and place it on the plate | **48/50 (96.0%)** | 24/25 | 24/25 | 120.2 |
| Task 04 | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate | **46/50 (92.0%)** | 24/25 | 22/25 | 145.6 |
| Task 05 | pick up the black bowl on the ramekin and place it on the plate | **50/50 (100.0%)** | 25/25 | 25/25 | 126.7 |
| Task 06 | pick up the black bowl next to the cookie box and place it on the plate | **49/50 (98.0%)** | 25/25 | 24/25 | 137.1 |
| Task 07 | pick up the black bowl on the stove and place it on the plate | **50/50 (100.0%)** | 25/25 | 25/25 | 169.6 |
| Task 08 | pick up the black bowl next to the plate and place it on the plate | **48/50 (96.0%)** | 25/25 | 23/25 | 132.8 |
| Task 09 | pick up the black bowl on the wooden cabinet and place it on the plate | **49/50 (98.0%)** | 24/25 | 25/25 | 163.7 |
| **Overall** | **LIBERO-Spatial (10 tasks × 50 episodes)** | **488/500 (97.60%)** | **246/250 (98.40%)** | **242/250 (96.80%)** | **139.1** |

---

## Method Overview

```text
agentview RGB + Depth
   │
   ▼ Calibrated pinhole back-projection
World-Frame 3D Point Cloud
   ├─ Multi-height Z-slicing (tabletop / stove & box / top drawer / cabinet roof)
   ├─ Shadow & dark-wall rejection (Z cutoff + ceramic rim reflectance filter)
   └─ Occlusion-compensated center estimation in the top drawer (-X unoccluded edge + radius)
   │
   ▼ 3D Object & Landmark Localization (~1–8 mm accuracy: bowls, plate, cookie box, ramekin)
Spatial-Relation Language Resolver
   │
   ▼ Target Bowl & Plate 3D Coordinates
Geometric Finite-State Machine (OSC_POSE)
   ├─ Rim-pinch grasp (bowl diameter ~11.2 cm > Panda max jaw width 8.0 cm)
   ├─ 4-direction rim candidates (+Y / -Y / +X / -X with 90° wrist yaw for drawer clearance)
   ├─ Workspace reachability scoring & 9-step descent collision-stall recovery
   └─ Proprioceptive grasp verification (gripper finger width) & low-height gentle release
```

### Iteration Log

All policy versions are preserved in [`policies/`](policies/) to document the Heuristic Learning trajectory:

| Version | Observation Mode | Split | Success Rate | Avg Steps | Key Failure Diagnosis & Fix |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `stage1_privileged_v1` | Privileged state | Spatial 10-task `dev` (100 eps) | 82.0% | 157.2 | Rim-pinch FSM; exposed drawer wall collisions (T4: 0%), cabinet overhang (T6: 50%), high-drop placement timeout (T9: 80%). |
| `stage1_privileged_v2` | Privileged state | Hard 4 tasks `dev` (40 eps) | 87.5% | 176.3 | Added 90° wrist-yaw ±X grasp (T4: **0% → 100%**), fast descent stall recovery, and closed-loop centering. |
| `stage1_privileged_v3` | Privileged state | Spatial 10-task `test` (100 eps) | **98.0%** | 136.9 | Added forward-reach penalty (`x > 0.135 m`, T6: **100%**) and tighter low release. |
| `stage2_rgbd_v1` | **RGB-D + Proprio** | Task 0 `dev` (25 eps) | 56.0% | 125.0 | First non-privileged policy; large 2D morphological closing merged tabletop shadows with the target bowl. |
| `stage2_rgbd_v2` | **RGB-D + Proprio** | Task 0 all 50 eps | **100.0%** | 118.5 | 3D Z-cutoff (`z > 0.920 m`) + 3×3 closing reduced bowl 3D error to 2.5–3.2 mm. |
| `stage2_rgbd_spatial_v1` | **RGB-D + Proprio** | Spatial 10-task `dev` (100 eps) | 88.0% | 139.4 | Multi-height Z-slice detector achieved 10/10 on 8/10 tasks; top-drawer bowl filtered out by tabletop brightness cap. |
| `stage2_rgbd_spatial_v2` | **RGB-D + Proprio** | Spatial 10-task `test` (100 eps) | 93.0% | 138.3 | Per-slice reflectance thresholds + lower release height (`0.056 m`); T4 rose to 60% (`dev` 80%), T9 to 100%. |
| `stage2_rgbd_spatial_v3` | **RGB-D + Proprio** | **Spatial all 500 eps** | **97.6%** | **139.1** | Drawer wall reflectance rejection (`p50_rgb >= 60`) + occlusion-compensated `-X` edge center; T4 rose to **92.0%** (46/50). |

---

## Repository Structure

```text
heuristic_libero/
├── README.md
├── README_zh.md
├── eval_harness.py                 # Evaluation harness (--strip_privileged, dev/test split, video logging)
├── run_parallel_eval.py            # Multi-worker runner for full 10×50=500 evaluation
├── policies/
│   ├── stage1_privileged_v1.py     # Privileged-state baseline v1
│   ├── stage1_privileged_v2.py     # Privileged-state v2 (4-direction yaw-aware rim pinch)
│   ├── stage1_privileged_v3.py     # Privileged-state v3 (98.0% on 10-task test)
│   ├── stage2_rgbd_v1.py           # Non-privileged RGB-D Task 0 v1
│   ├── stage2_rgbd_v2.py           # Non-privileged RGB-D Task 0 v2 (50/50 = 100%)
│   ├── stage2_rgbd_spatial_v1.py   # Non-privileged RGB-D 10-task v1 (88.0% dev)
│   ├── stage2_rgbd_spatial_v2.py   # Non-privileged RGB-D 10-task v2 (93.0% test)
│   └── stage2_rgbd_spatial_v3.py   # Non-privileged RGB-D 10-task v3 (488/500 = 97.6%)
└── runs/                           # Saved evaluation summaries and rollout videos
```

---

## Quick Start

### Prerequisites

- Official [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) environment (MuJoCo + robosuite, with `MUJOCO_GL=egl` for headless rendering)
- Python packages: `numpy`, `scipy`, `imageio`, `imageio-ffmpeg`

### Evaluate a Single Task (Non-Privileged RGB-D)

```bash
PYTHONPATH=. MUJOCO_GL=egl python eval_harness.py \
  --policy policies.stage2_rgbd_spatial_v3 \
  --task_ids 0 \
  --split all \
  --resolution 256 \
  --camera_depths \
  --strip_privileged \
  --save_videos \
  --out_dir runs/repro_task0
```

### Run the Full LIBERO-Spatial Benchmark (10 × 50 = 500 Episodes)

```bash
PYTHONPATH=. MUJOCO_GL=egl python run_parallel_eval.py \
  --policy policies.stage2_rgbd_spatial_v3 \
  --num_workers 5 \
  --out_dir runs/repro_spatial_all500
```

---

## Scope & Limitations

- Current results cover **LIBERO-Spatial** (10 tasks, 500 episodes). Extensions to **LIBERO-Object**, **LIBERO-Goal**, and **LIBERO-Long** are planned as future stages.
- The RGB-D perception module relies on the fixed calibrated intrinsics and extrinsics of LIBERO's `agentview` camera and classical color/depth geometry tailored to the LIBERO-Spatial scene inventory.

## References

- **Heuristic Learning**: Jiayi Weng, [*Beating Neural Nets with Heuristic Learning*](https://trinkle23897.github.io/beating-neural-nets/) ([GitHub](https://github.com/Trinkle23897/beating-neural-nets))
- **LIBERO Benchmark**: Bo Liu et al., [*LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning*](https://github.com/Lifelong-Robot-Learning/LIBERO)
