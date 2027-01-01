# Heuristic Learning — Cross-Benchmark Collection

[English](README.md) | [简体中文](README_zh.md)

Pure-code robotic manipulation policies discovered via **Heuristic Learning** (inspired by [Beating Neural Nets with Heuristic Learning](https://trinkle23897.github.io/beating-neural-nets/)).

Across every benchmark in this repository:
- **Zero neural networks** (no IL, RL, or VLA weights).
- **Zero runtime LLM calls**.
- **Closed-loop discovery**: write code → simulate → diagnose physical failures → iterate.
- **Strict evaluation**: unmodified physics/success predicates, dev/test splits, and `--strip_privileged` mode on vision benchmarks.

## Summary Results

All benchmarks below run in **pure vision RGB-D mode (`--strip_privileged --use_depth`)**: policies receive **ZERO** object coordinates and **ZERO** segmentation masks — only camera RGB + Depth, calibrated camera parameters, robot proprioception, and language instructions.

| Benchmark | Suite | Episodes | Success Rate | Policy | Details |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **LIBERO** | LIBERO-Spatial (10 tasks) | 500 | **488/500 (97.60%)** | `stage2_rgbd_spatial_v3` | [`libero/`](libero/README.md) |
| **SimplerEnv** | WidowX BridgeData (4 tasks) | 96 | **95/96 (98.96%)** | `stage2_rgbd_v3` | [`simpler_env/`](simpler_env/README.md) |
| **SimplerEnv** | Google Robot `PickCokeCan` (Visual Matching, 3 × 25) | 75 | **74/75 (98.67%)** | `google_robot_rgbd_v4` | [`simpler_env/`](simpler_env/README.md) |
| **SimplerEnv** | Google Robot `PickCokeCan` (Random XY Stress Test) | 500 | **499/500 (99.80%)** | `google_robot_rgbd_v4` | [`simpler_env/`](simpler_env/README.md) |

## Repository Structure

```text
Heuristic Learning/
├── libero/          # LIBERO-Spatial (MuJoCo / robosuite) — 488/500 (97.60%)
│   ├── eval_harness.py
│   ├── run_parallel_eval.py
│   ├── policies/
│   └── README.md
├── simpler_env/     # SimplerEnv WidowX (95/96) & Google Robot PickCokeCan (74/75)
│   ├── eval_harness.py
│   ├── eval_google_robot.py
│   ├── eval_google_robot_500.py
│   ├── eval_google_movenear.py
│   ├── policies/
│   └── README.md
├── README.md
└── README_zh.md
```

## Quick Links

- **LIBERO-Spatial**: [`libero/README.md`](libero/README.md) · [`libero/policies/stage2_rgbd_spatial_v3.py`](libero/policies/stage2_rgbd_spatial_v3.py)
- **SimplerEnv**: [`simpler_env/README.md`](simpler_env/README.md) · [`simpler_env/policies/google_robot_rgbd_v4.py`](simpler_env/policies/google_robot_rgbd_v4.py) · [`simpler_env/policies/stage2_rgbd_v3.py`](simpler_env/policies/stage2_rgbd_v3.py)

## References

- **Heuristic Learning**: Jiayi Weng (Trinkle23897), [*Beating Neural Nets with Heuristic Learning*](https://trinkle23897.github.io/beating-neural-nets/)
- **LIBERO**: Bo Liu et al., [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)
- **SimplerEnv**: Xuanlin Li et al., [SimplerEnv](https://github.com/simpler-env/SimplerEnv)
