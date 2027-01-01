# Heuristic Learning on SimplerEnv

Pure-code Heuristic Learning policies for [SimplerEnv](https://github.com/simpler-env/SimplerEnv) (ManiSkill2 / SAPIEN).

Zero neural networks, zero runtime LLM calls, zero privileged object poses or SAPIEN segmentation masks in Stage 2.

## WidowX BridgeData (4 Tasks × 24 = 96 Episodes, Strictly Non-Privileged RGB-D)

Official protocol (`scripts/octo_bridge.sh`): `sim_freq=500`, `control_freq=5`, `rgb_overlay_path` real-world inpainting, `obj_episode_id` 0–23.

Final policy: [`policies/stage2_rgbd_v3.py`](policies/stage2_rgbd_v3.py) (`--strip_privileged --use_depth`, `numpy` + `scipy` only).

| Task | Instruction | All 24 eps | Mean Steps |
| :--- | :--- | :---: | :---: |
| `widowx_spoon_on_towel` | put the spoon on the towel | **23/24 (95.8%)** | 31.1 |
| `widowx_carrot_on_plate` | put carrot on plate | **24/24 (100.0%)** | 29.7 |
| `widowx_stack_cube` | stack the green block on the yellow block | **24/24 (100.0%)** | 27.0 |
| `widowx_put_eggplant_in_basket` | put eggplant into yellow basket | **24/24 (100.0%)** | 32.6 |
| **Total** | **SimplerEnv WidowX BridgeData (4 × 24)** | **95/96 (98.96%)** | **30.1** |

### Iteration History

| Policy | Mode | `dev` (48) | `test` (48) | All (96) | Key Change |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `stage1_privileged_v1` | Privileged | 25/48 (52.1%) | — | — | Initial 6-stage FSM; exposed 90° yaw mismatch & table collision |
| `stage1_privileged_v2` | Privileged | 44/48 (91.7%) | — | — | Closed-loop gripper yaw alignment + table-safe `grasp_z >= 0.893` |
| `stage1_privileged_v3` | Privileged | — | — | 87/96 (90.6%) | Low-jerk vertical lift (`max_step=0.038`) |
| `stage2_rgbd_v1` | RGB-D only | 43/48 (89.6%) | — | — | 3D backprojection + color/height seg + 2D PCA yaw |
| `stage2_rgbd_v2` | RGB-D only | 47/48 (97.9%) | 41/48 (85.4%) | 88/96 (91.7%) | Damped descend + high basket clearance + proprioceptive retry |
| **`stage2_rgbd_v3`** | **RGB-D only** | — | — | **95/96 (98.96%)** | Smooth ramped `TRANSPORT` eliminates thin-spoon lateral slip |

## Google Robot Pick Coke Can (In Progress)

Preliminary smoke test (`policies/google_robot_rgbd_v1.py`, `--strip_privileged --use_depth`):
- `coke_standing`: **4/4 (100.0%)** (avg 34.0 steps)
- `coke_horizontal` / `coke_vertical`: 0/4 (pending 3D wrist orientation alignment)

## Reproduce

```bash
# WidowX BridgeData (all 96 episodes, strictly non-privileged RGB-D)
PYTHONPATH=. conda run -n simpler_env python eval_harness.py \
  --policy policies.stage2_rgbd_v3 \
  --split all --strip_privileged --use_depth --save_videos \
  --out_dir runs/repro_widowx_all96
```
