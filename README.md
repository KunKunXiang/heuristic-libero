# Heuristic Learning — Cross-Benchmark Collection

[English](README.md) | [简体中文](README_zh.md)

Pure-code robotic manipulation policies discovered via **Heuristic Learning** (inspired by [Beating Neural Nets with Heuristic Learning](https://trinkle23897.github.io/beating-neural-nets/)).

Across every benchmark in this repository:
- **Zero neural networks** (no IL, RL, or VLA weights).
- **Zero runtime LLM calls**.
- **Closed-loop discovery**: write code → simulate → diagnose physical failures → iterate.
- **Strict evaluation**: unmodified physics/success predicates, dev/test splits, and `--strip_privileged` mode on vision benchmarks.

## Summary Results

| Benchmark | Suite | Mode | Episodes | Success Rate | Policy | Details |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: |
| **LIBERO** | LIBERO-Spatial (10 tasks) | Pure Vision RGB-D (`--strip_privileged`) | 500 | **488/500 (97.60%)** | `stage2_rgbd_spatial_v3` | [`libero/`](libero/README.md) |
| **SimplerEnv** | WidowX BridgeData (4 tasks) | Pure Vision RGB-D (`--strip_privileged`) | 96 | **95/96 (98.96%)** | `stage2_rgbd_v3` | [`simpler_env/`](simpler_env/README.md) |
| **Meta-World** | MT10 (10 tasks, v3) | Standard 39-dim State | 500 | **493/500 (98.60%)** | `stage1_v4` | [`metaworld/`](metaworld/README.md) |
| **SimplerEnv** | Google Robot PickCokeCan | Pure Vision RGB-D (in progress) | 12 (smoke) | `standing` 4/4 (100%) | `google_robot_rgbd_v1` | [`simpler_env/`](simpler_env/README.md) |

## Repository Structure

```text
Heuristic Learning/
├── libero/          # LIBERO-Spatial (MuJoCo / robosuite) — 488/500 (97.60%)
│   ├── eval_harness.py
│   ├── run_parallel_eval.py
│   ├── policies/
│   └── README.md
├── simpler_env/     # SimplerEnv WidowX & Google Robot (ManiSkill2 / SAPIEN) — 95/96 (98.96%)
│   ├── eval_harness.py
│   ├── eval_google_robot.py
│   ├── policies/
│   └── README.md
├── metaworld/       # Meta-World MT10 (MuJoCo 3.3) — 493/500 (98.60%)
│   ├── eval_harness.py
│   ├── policies/
│   └── README.md
├── README.md
└── README_zh.md
```

## Quick Links

- **LIBERO-Spatial**: [`libero/README.md`](libero/README.md) · [`libero/policies/stage2_rgbd_spatial_v3.py`](libero/policies/stage2_rgbd_spatial_v3.py)
- **SimplerEnv**: [`simpler_env/README.md`](simpler_env/README.md) · [`simpler_env/policies/stage2_rgbd_v3.py`](simpler_env/policies/stage2_rgbd_v3.py)
- **Meta-World MT10**: [`metaworld/README.md`](metaworld/README.md) · [`metaworld/policies/stage1_v4.py`](metaworld/policies/stage1_v4.py)

## References

- **Heuristic Learning**: Jiayi Weng (Trinkle23897), [*Beating Neural Nets with Heuristic Learning*](https://trinkle23897.github.io/beating-neural-nets/)
- **LIBERO**: Bo Liu et al., [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)
- **SimplerEnv**: Xuanlin Li et al., [SimplerEnv](https://github.com/simpler-env/SimplerEnv)
- **Meta-World**: Tianhe Yu et al., [Meta-World](https://github.com/Farama-Foundation/Metaworld)
