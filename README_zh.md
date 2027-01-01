# Heuristic Learning — 多仿真基准纯代码策略集合

[English](README.md) | 简体中文

基于 **Heuristic Learning（启发式学习）** 思路的跨仿真平台纯代码机器人操作评测集合，灵感来源于 [Beating Neural Nets with Heuristic Learning](https://trinkle23897.github.io/beating-neural-nets/)。

所有基准均严格遵守：
- **零神经网络**（不训练任何模仿学习、强化学习或 VLA 模型）。
- **零运行时大模型调用**。
- **闭环迭代**：编写代码 → 仿真评测 → 物理失败诊断 → 针对性改进。
- **严格评测**：不修改物体位姿、物理属性或官方成功判定；视觉基准强制 `--strip_privileged` 剥离特权物体坐标与分割掩码。

## 跨基准总览

以下所有基准均运行在**纯视觉 RGB-D 模式（`--strip_privileged --use_depth`）**：策略**完全拿不到**任何物体坐标与仿真分割掩码，仅接收相机 RGB + 深度图 + 标定内外参 + 机械臂本体位姿 + 语言指令。

| 基准 | 套件 | 评测局数 | 成功率 | 最终策略 | 详情 |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **LIBERO** | LIBERO-Spatial（10 任务） | 500 | **488/500 (97.60%)** | `stage2_rgbd_spatial_v3` | [`libero/`](libero/README_zh.md) |
| **SimplerEnv** | WidowX BridgeData（4 任务） | 96 | **95/96 (98.96%)** | `stage2_rgbd_v3` | [`simpler_env/`](simpler_env/README.md) |
| **SimplerEnv** | Google Robot `PickCokeCan`（Visual Matching，3 × 25） | 75 | **74/75 (98.67%)** | `google_robot_rgbd_v4` | [`simpler_env/`](simpler_env/README.md) |
| **SimplerEnv** | Google Robot `PickCokeCan`（连续随机 XY 压力测试） | 500 | **499/500 (99.80%)** | `google_robot_rgbd_v4` | [`simpler_env/`](simpler_env/README.md) |

## 目录结构

```text
Heuristic Learning/
├── libero/          # LIBERO-Spatial（MuJoCo / robosuite）— 488/500 (97.60%)
│   ├── eval_harness.py
│   ├── run_parallel_eval.py
│   ├── policies/
│   └── README_zh.md
├── simpler_env/     # SimplerEnv WidowX（95/96）& Google Robot PickCokeCan（74/75）
│   ├── eval_harness.py
│   ├── eval_google_robot.py
│   ├── eval_google_robot_500.py
│   ├── eval_google_movenear.py
│   ├── policies/
│   └── README.md
├── README.md
└── README_zh.md
```

## 快速入口

- **LIBERO-Spatial**：[`libero/README_zh.md`](libero/README_zh.md) · [`libero/policies/stage2_rgbd_spatial_v3.py`](libero/policies/stage2_rgbd_spatial_v3.py)
- **SimplerEnv**：[`simpler_env/README.md`](simpler_env/README.md) · [`simpler_env/policies/google_robot_rgbd_v4.py`](simpler_env/policies/google_robot_rgbd_v4.py) · [`simpler_env/policies/stage2_rgbd_v3.py`](simpler_env/policies/stage2_rgbd_v3.py)
