# Heuristic Learning — 多仿真平台纯视觉 RGB-D 策略集合

[English](README.md) | 简体中文 | [完整实验过程文档](EXPERIMENT_LOG.md)

基于 **Heuristic Learning（启发式学习）** 思路的多仿真平台纯代码机器人操作评测集合，灵感来源于 [Beating Neural Nets with Heuristic Learning](https://trinkle23897.github.io/beating-neural-nets/)。

本仓库**所有基准**均严格遵守真机一致的纯视觉约束：
- **零物体坐标 / 零目标坐标**（`--strip_privileged`，彻底剥离 `*_pos`、`*_quat`、`obs[4:7]`、`obs[36:39]`、`achieved_goal`、`desired_goal`）。
- **零仿真分割掩码**。
- **零神经网络**（不训练任何模仿学习、强化学习或 VLA 权重）。
- **零运行时大模型调用**。
- **仅允许输入**：相机 RGB + 深度图 + 标定相机内外参 + 机械臂本体位姿 + 任务指令。

## 跨仿真器纯视觉 RGB-D 总览（6 大平台）

| # | 仿真器 / 平台 | 套件 | 局数 | 成功率 | 策略 / 入口 |
| :-: | :--- | :--- | :---: | :---: | :--- |
| 1 | **robosuite 1.5.2** (MuJoCo Panda) | `Lift` | 500 | **500/500 (100.00%)** | [`robosuite_rgbd/`](robosuite_rgbd/eval_robosuite_rgbd.py) |
| 2 | **SimplerEnv Google Robot** (SAPIEN) | `PickCokeCan`（连续随机 XY 压力测试） | 500 | **499/500 (99.80%)** | [`google_robot_rgbd_v4.py`](simpler_env/policies/google_robot_rgbd_v4.py) |
| 3 | **SimplerEnv Google Robot** (SAPIEN) | `PickCokeCan`（官方 3 × 25 网格） | 75 | **74/75 (98.67%)** | [`google_robot_rgbd_v4.py`](simpler_env/policies/google_robot_rgbd_v4.py) |
| 4 | **SimplerEnv WidowX** (SAPIEN) | `BridgeData`（4 任务官方） | 96 | **95/96 (98.96%)** | [`stage2_rgbd_v3.py`](simpler_env/policies/stage2_rgbd_v3.py) |
| 5 | **LIBERO** (MuJoCo / robosuite Panda) | `LIBERO-Spatial`（10 任务） | 500 | **488/500 (97.60%)** | [`stage2_rgbd_spatial_v3.py`](libero/policies/stage2_rgbd_spatial_v3.py) |
| 6 | **SimplerEnv Google Robot** (SAPIEN) | `MoveNear`（连续扰动 500） | 500 | **484/500 (96.80%)** | [`google_movenear_rgbd_v3.py`](simpler_env/policies/google_movenear_rgbd_v3.py) |
| 7 | **SimplerEnv Google Robot** (SAPIEN) | `MoveNear`（官方 60） | 60 | **57/60 (95.00%)** | [`google_movenear_rgbd_v3.py`](simpler_env/policies/google_movenear_rgbd_v3.py) |
| 8 | **robosuite 1.5.2** (MuJoCo Panda) | `Stack` | 500 | **468/500 (93.60%)** | [`robosuite_rgbd/`](robosuite_rgbd/eval_robosuite_rgbd.py) |
| 9 | **Gymnasium-Robotics Fetch** (MuJoCo) | `FetchPickAndPlace-v4`（三目 RGB-D） | 500 | **463/500 (92.60%)** | [`fetch_rgbd/`](fetch_rgbd/eval_fetch_rgbd.py) |
| 10 | **Meta-World Pure RGB-D** (MuJoCo Sawyer) | `MT10`（10 任务，零 `obs[4:7]`） | 500 | **430/500 (86.00%)** | [`mt_rgbd_v5.py`](metaworld_rgbd/policies/mt_rgbd_v5.py) |
| 11 | **Panda-Gym** (PyBullet Franka Panda) | `PandaReach-v3`（双目 RGB-D） | 500 | **428/500 (85.60%)** | [`pandagym_rgbd/`](pandagym_rgbd/eval_pandagym_rgbd.py) |
| 12 | **Gymnasium-Robotics Fetch** (MuJoCo) | `FetchReach-v4`（双目 RGB-D） | 500 | **424/500 (84.80%)** | [`fetch_rgbd/`](fetch_rgbd/eval_fetch_rgbd.py) |
| 13 | **Gymnasium-Robotics Fetch** (MuJoCo) | `FetchPush-v4`（双目 RGB-D） | 500 | **254/500 (50.80%)** | [`fetch_rgbd/`](fetch_rgbd/eval_fetch_rgbd.py) |
| 14 | **Gymnasium-Robotics Fetch** (MuJoCo) | `FetchSlide-v4`（双目 RGB-D） | 500 | **175/500 (35.00%)** | [`fetch_rgbd/`](fetch_rgbd/eval_fetch_rgbd.py) |

> 纯视觉 RGB-D 总评测局数：**5,731 局**。完整的迭代过程、Bug 排查与失败诊断记录见 [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md)。

## 目录结构

```text
Heuristic Learning/
├── libero/            # LIBERO-Spatial（MuJoCo Panda）— 488/500 (97.60%)
├── simpler_env/       # SimplerEnv WidowX（95/96）、Google Robot PickCokeCan（499/500）& MoveNear（484/500）
├── metaworld_rgbd/    # Meta-World MT10 纯视觉 RGB-D（零 obs[4:7]）— 430/500 (86.00%)
├── robosuite_rgbd/    # robosuite 1.5.2 纯视觉 RGB-D — Lift 500/500 (100%), Stack 468/500 (93.6%)
├── fetch_rgbd/        # Gymnasium-Robotics Fetch 双目/三目 RGB-D — PickPlace 463/500 (92.6%)
├── pandagym_rgbd/     # PyBullet Panda-Gym 双目 RGB-D — Reach 428/500 (85.6%)
├── EXPERIMENT_LOG.md  # 完整工程迭代与失败诊断日志
├── README.md
└── README_zh.md
```
