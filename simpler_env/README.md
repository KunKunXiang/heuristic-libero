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

## Google Robot `PickCokeCan` (Visual Matching, Strictly Non-Privileged RGB-D)

Official protocol (`scripts/octo_pick_coke_can_visual_matching.sh`): 3 orientations × 5×5 XY grid = 75 episodes (`sim_freq=501`, `control_freq=3`, real-world inpainting overlay).

Final policy: [`policies/google_robot_rgbd_v4.py`](policies/google_robot_rgbd_v4.py) (`--strip_privileged --use_depth`, ignores `orientation` label hint, zero neural networks).

| Orientation | Official Grid (25) | Random XY Stress (500 total) | Avg Steps (500) |
| :--- | :---: | :---: | :---: |
| `coke_horizontal` (`lr_switch=True`) | **25/25 (100.0%)** | **167/167 (100.0%)** | 29.7 |
| `coke_standing` (`upright=True`) | **24/25 (96.0%)** | **166/167 (99.4%)** | 29.4 |
| `coke_vertical` (`laid_vertically=True`) | **25/25 (100.0%)** | **166/166 (100.0%)** | 31.6 |
| **Total** | **74/75 (98.67%)** | **499/500 (99.80%)** | — |

### Google Robot Iteration History

| Policy | Smoke (12) | Full (75) | Key Change |
| :--- | :---: | :---: | :--- |
| `google_robot_rgbd_v1` | `standing` 4/4, others 0/4 | — | Top-down pick FSM without wrist yaw alignment |
| `google_robot_rgbd_v2` | 1/12 (8.3%) | — | 3D PCA pose + forced vertical TCP (`z=[0,0,-1]`); hit far-row reach limits |
| `google_robot_rgbd_v3` | 2/12 (16.7%) | — | Planner-safe step caps + stall recovery; still limited by forced vertical TCP |
| **`google_robot_rgbd_v4`** | **12/12 (100.0%)** | **74/75 (98.67%)** | Natural-pitch reach + pure world-Z yaw alignment perpendicular to PCA can axis |

## Google Robot `MoveNear` (Visual Matching, Strictly Non-Privileged RGB-D)

Official protocol (`scripts/octo_move_near_visual_matching.sh`): `MoveNearGoogleBakedTexInScene-v0`, `sim_freq=513`, `control_freq=3`, 8 everyday objects across 5 triplets.

Final policy: [`policies/google_movenear_rgbd_v3.py`](policies/google_movenear_rgbd_v3.py) (`--strip_privileged --use_depth`, auto-estimated `table_z`, physical height/RGB prototype matching, height-adaptive flat-object grasp).

- Official 60 episodes: **57/60 (95.00%)** (172.7s)
- Expanded 500 episodes (continuous robot base/camera jitter): **484/500 (96.80%)** (1142.8s)

## Reproduce

```bash
# WidowX BridgeData (all 96 episodes, strictly non-privileged RGB-D)
PYTHONPATH=.:SimplerEnv:SimplerEnv/ManiSkill2_real2sim \
  /home/zju/miniconda3/envs/simpler_env/bin/python eval_harness.py \
  --policy policies.stage2_rgbd_v3 \
  --split all --strip_privileged --use_depth --save_videos \
  --out_dir runs/repro_widowx_all96

# Google Robot PickCokeCan (official 75 episodes, strictly non-privileged RGB-D)
PYTHONPATH=.:SimplerEnv:SimplerEnv/ManiSkill2_real2sim \
  /home/zju/miniconda3/envs/simpler_env/bin/python eval_google_robot.py \
  --policy policies.google_robot_rgbd_v4 \
  --split all --strip_privileged --use_depth --save_videos \
  --out_dir runs/google_v4_all75

# Google Robot PickCokeCan (expanded 500 continuous random XY episodes)
PYTHONPATH=.:SimplerEnv:SimplerEnv/ManiSkill2_real2sim \
  /home/zju/miniconda3/envs/simpler_env/bin/python eval_google_robot_500.py \
  --policy policies.google_robot_rgbd_v4 \
  --num_episodes 500 --seed 42 --strip_privileged --use_depth \
  --out_dir runs/google_v4_500ep
```
