# Heuristic Learning — 多仿真基准纯代码策略集合

[English](README.md) | 简体中文

基于 **Heuristic Learning（启发式学习）** 思路的跨仿真平台纯代码机器人操作评测集合，灵感来源于 [Beating Neural Nets with Heuristic Learning](https://trinkle23897.github.io/beating-neural-nets/)。

所有基准均严格遵守：
- **零神经网络**（不训练任何模仿学习、强化学习或 VLA 模型）。
- **零运行时大模型调用**。
- **闭环迭代**：编写代码 → 仿真评测 → 物理失败诊断 → 针对性改进。
- **严格评测**：不修改物体位姿、物理属性或官方成功判定；视觉基准强制 `--strip_privileged` 剥离特权物体坐标与分割掩码。

## 跨基准总览

| 基准 | 套件 | 观测模式 | 评测局数 | 成功率 | 最终策略 | 详情 |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: |
| **LIBERO** | LIBERO-Spatial（10 任务） | 纯视觉 RGB-D（`--strip_privileged`） | 500 | **488/500 (97.60%)** | `stage2_rgbd_spatial_v3` | [`libero/`](libero/README_zh.md) |
| **SimplerEnv** | WidowX BridgeData（4 任务） | 纯视觉 RGB-D（`--strip_privileged`） | 96 | **95/96 (98.96%)** | `stage2_rgbd_v3` | [`simpler_env/`](simpler_env/README.md) |
| **Meta-World** | MT10（10 任务，v3） | 标准 39 维状态观测 | 500 | **493/500 (98.60%)** | `stage1_v4` | [`metaworld/`](metaworld/README.md) |
| **SimplerEnv** | Google Robot PickCokeCan | 纯视觉 RGB-D（进行中） | 12（冒烟） | `standing` 4/4 (100%) | `google_robot_rgbd_v1` | [`simpler_env/`](simpler_env/README.md) |

## 目录结构

```text
Heuristic Learning/
├── libero/          # LIBERO-Spatial（MuJoCo / robosuite）— 488/500 (97.60%)
│   ├── eval_harness.py
│   ├── run_parallel_eval.py
│   ├── policies/
│   └── README_zh.md
├── simpler_env/     # SimplerEnv WidowX & Google Robot（ManiSkill2 / SAPIEN）— 95/96 (98.96%)
│   ├── eval_harness.py
│   ├── eval_google_robot.py
│   ├── policies/
│   └── README.md
├── metaworld/       # Meta-World MT10（MuJoCo 3.3）— 493/500 (98.60%)
│   ├── eval_harness.py
│   ├── policies/
│   └── README.md
├── README.md
└── README_zh.md
```

## 快速入口

- **LIBERO-Spatial**：[`libero/README_zh.md`](libero/README_zh.md) · [`libero/policies/stage2_rgbd_spatial_v3.py`](libero/policies/stage2_rgbd_spatial_v3.py)
- **SimplerEnv**：[`simpler_env/README.md`](simpler_env/README.md) · [`simpler_env/policies/stage2_rgbd_v3.py`](simpler_env/policies/stage2_rgbd_v3.py)
- **Meta-World MT10**：[`metaworld/README.md`](metaworld/README.md) · [`metaworld/policies/stage1_v4.py`](metaworld/policies/stage1_v4.py)
