# Heuristic Learning — 多仿真平台纯视觉 RGB-D 策略集合

[English](README.md) | 简体中文 | [完整实验过程文档](EXPERIMENT_LOG.md)

基于 **Heuristic Learning（启发式学习）** 思路的多仿真平台纯代码机器人操作评测集合，灵感来源于 [Beating Neural Nets with Heuristic Learning](https://trinkle23897.github.io/beating-neural-nets/)。

本仓库**所有基准**均严格遵守真机一致的纯视觉约束：
- **零物体坐标 / 零目标坐标**（`--strip_privileged`，彻底剥离 `*_pos`、`*_quat`、`obs[4:7]`、`obs[36:39]`、`achieved_goal`、`desired_goal`）。
- **零仿真分割掩码**。
- **零神经网络**（不训练任何模仿学习、强化学习或 VLA 权重）。
- **零运行时大模型调用**。
- **仅允许输入**：相机 RGB + 深度图 + 标定相机内外参 + 机械臂本体位姿 + 任务指令。

## 跨仿真器纯视觉 RGB-D 总览（8 大平台）

| # | 仿真器 / 平台 | 套件 | 局数 | 成功率 | 策略 / 入口 |
| :-: | :--- | :--- | :---: | :---: | :--- |
| 1 | **robosuite 1.5.2** (MuJoCo Panda) | `Lift` | 500 | **500/500 (100.00%)** | [`robosuite_rgbd/`](robosuite_rgbd/eval_robosuite_rgbd.py) |
| 2 | **Gymnasium-Robotics Fetch** (MuJoCo) | `FetchReach-v4`（四目闭环） | 500 | **500/500 (100.00%)** | [`fetch_rgbd/eval_fetch_rgbd_v2.py`](fetch_rgbd/eval_fetch_rgbd_v2.py) |
| 3 | **Panda-Gym** (PyBullet Franka Panda) | `PandaReach-v3`（三目） | 500 | **500/500 (100.00%)** | [`pandagym_rgbd/`](pandagym_rgbd/eval_pandagym_rgbd.py) |
| 4 | **SimplerEnv Google Robot** (SAPIEN) | `PickCokeCan`（连续随机 XY 压力测试） | 500 | **499/500 (99.80%)** | [`google_robot_rgbd_v4.py`](simpler_env/policies/google_robot_rgbd_v4.py) |
| 5 | **SimplerEnv Google Robot** (SAPIEN) | `PickCokeCan`（官方 3 × 25 网格） | 75 | **74/75 (98.67%)** | [`google_robot_rgbd_v4.py`](simpler_env/policies/google_robot_rgbd_v4.py) |
| 6 | **SimplerEnv WidowX** (SAPIEN) | `BridgeData`（4 任务官方） | 96 | **95/96 (98.96%)** | [`stage2_rgbd_v3.py`](simpler_env/policies/stage2_rgbd_v3.py) |
| 7 | **Gymnasium-Robotics Fetch** (MuJoCo) | `FetchPickAndPlace-v4`（四目闭环） | 500 | **492/500 (98.40%)** | [`fetch_rgbd/eval_fetch_rgbd_v2.py`](fetch_rgbd/eval_fetch_rgbd_v2.py) |
| 8 | **LIBERO** (MuJoCo / robosuite Panda) | `LIBERO-Spatial`（10 任务） | 500 | **488/500 (97.60%)** | [`stage2_rgbd_spatial_v3.py`](libero/policies/stage2_rgbd_spatial_v3.py) |
| 9 | **SimplerEnv Google Robot** (SAPIEN) | `MoveNear`（连续扰动 500） | 500 | **484/500 (96.80%)** | [`google_movenear_rgbd_v3.py`](simpler_env/policies/google_movenear_rgbd_v3.py) |
| 10 | **SimplerEnv Google Robot** (SAPIEN) | `MoveNear`（官方 60） | 60 | **57/60 (95.00%)** | [`google_movenear_rgbd_v3.py`](simpler_env/policies/google_movenear_rgbd_v3.py) |
| 11 | **robosuite 1.5.2** (MuJoCo Panda) | `Stack` | 500 | **468/500 (93.60%)** | [`robosuite_rgbd/`](robosuite_rgbd/eval_robosuite_rgbd.py) |
| 12 | **Meta-World Pure RGB-D** (MuJoCo Sawyer) | `MT10`（10 任务，零 `obs[4:7]`） | 500 | **478/500 (95.60%)** | [`mt_rgbd_v11.py`](metaworld_rgbd/policies/mt_rgbd_v11.py) |
| 13 | **Gymnasium-Robotics Fetch** (MuJoCo) | `FetchPush-v4`（四目闭环 v6） | 500 | **462/500 (92.40%)** | [`fetch_rgbd/eval_fetch_rgbd_v6.py`](fetch_rgbd/eval_fetch_rgbd_v6.py) |
| 14 | **Gymnasium-Robotics Fetch** (MuJoCo) | `FetchSlide-v4`（双区间主动退臂 RGB-D v17） | 500 | **428/500 (85.60%)** | [`fetch_rgbd/eval_fetch_rgbd_v17.py`](fetch_rgbd/eval_fetch_rgbd_v17.py) |
| 15 | **RoboTwin 2.0** (SAPIEN ALOHA-AgileX 双臂) | `click_bell`、`grab_roller`、`stack_blocks_two` | 60 | **57/60 (95.00%)** | [`robotwin_rgbd/`](robotwin_rgbd/eval_robotwin_rgbd.py) |
| 16 | **RoboCasa365** (MuJoCo PandaOmron 12-DOF) | `OpenMicrowave`（50 未见随机厨房） | 50 | **46/50 (92.00%)** | [`rc_rgbd_v30.py`](robocasa_rgbd/policies/rc_rgbd_v30.py) |

> 完整的迭代过程、Bug 排查与失败诊断记录见 [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md)。

## 目录结构

```text
Heuristic Learning/
├── libero/            # LIBERO-Spatial（MuJoCo Panda）— 488/500 (97.60%)
├── simpler_env/       # SimplerEnv WidowX（95/96）、Google Robot PickCokeCan（499/500）& MoveNear（484/500）
├── metaworld_rgbd/    # Meta-World MT10 纯视觉 RGB-D（零 obs[4:7]）— 478/500 (95.60%)
├── robosuite_rgbd/    # robosuite 1.5.2 纯视觉 RGB-D — Lift 500/500 (100%), Stack 468/500 (93.6%)
├── fetch_rgbd/        # Gymnasium-Robotics Fetch 四目 RGB-D — Reach 500/500, PickPlace 492/500, Push 462/500, Slide 428/500
├── pandagym_rgbd/     # PyBullet Panda-Gym 三目 RGB-D — Reach 500/500 (100%)
├── robocasa_rgbd/     # RoboCasa365（PandaOmron 12-DOF）纯视觉 RGB-D — OpenMicrowave 46/50 (92.00%)
├── EXPERIMENT_LOG.md  # 完整工程迭代与失败诊断日志
├── README.md
└── README_zh.md
```
