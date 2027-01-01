# Heuristic Learning on LIBERO

[English](README.md) | 简体中文

基于 **Heuristic Learning（启发式学习）** 思路的 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) 纯代码机器人操作研究，灵感来源于 [Beating Neural Nets with Heuristic Learning](https://trinkle23897.github.io/beating-neural-nets/)。

本项目不训练任何模仿学习、强化学习或 VLA 神经网络模型，而是通过**代码编写 → 闭环仿真 → 失败诊断 → 针对性代码迭代**的闭环，发现独立、确定性的纯 Python 控制策略，运行时**零神经网络、零大模型调用**。

## 核心结果

- **LIBERO-Spatial 全量 10 × 50 = 500 局（严格非特权纯视觉模式，仅输入 RGB + 深度图 + 机械臂本体状态，完全不使用物体坐标）**：**488 / 500（97.60%）**
  - **开发集 `dev`**（初始状态 `0–24`，250 局）：**246 / 250（98.40%）**
  - **留出测试集 `test`**（初始状态 `25–49`，250 局）：**242 / 250（96.80%）**
  - **平均执行步数**：**139.1 步**
- **严格实验规范**：
  - 禁止修改物体位姿、物理属性或 LIBERO 官方 BDDL 成功判定条件。
  - 纯物理摩擦抓取，禁止吸附/焊接等非物理抓取。
  - `--strip_privileged` 在调用 `policy(obs, step)` 前剥离所有物体坐标（`*_pos`、`*_quat`、`object-state`）。
  - 严格划分开发集与留出测试集，避免针对测试场景过拟合。
- **轻量独立**：最终策略（[`policies/stage2_rgbd_spatial_v3.py`](policies/stage2_rgbd_spatial_v3.py)）为单个确定性 Python 文件，仅依赖 `numpy` 与 `scipy`。

---

## LIBERO-Spatial 全量 500 局结果（非特权纯视觉 `stage2_rgbd_spatial_v3`）

评测配置：`--strip_privileged --camera_depths --resolution 256`

| 任务 | 指令 | 全部 50 局 | `dev` (0–24) | `test` (25–49) | 平均步数 |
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
| **总计** | **LIBERO-Spatial（10 任务 × 50 局）** | **488/500 (97.60%)** | **246/250 (98.40%)** | **242/250 (96.80%)** | **139.1** |

---

## 快速复现

### 环境依赖
- 官方 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)（含 MuJoCo 与 robosuite，支持 `MUJOCO_GL=egl` 离屏渲染）
- Python 依赖：`numpy`, `scipy`, `imageio`, `imageio-ffmpeg`

### 单任务评测（非特权纯视觉）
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

### 全量 10 × 50 = 500 局并行评测
```bash
PYTHONPATH=. MUJOCO_GL=egl python run_parallel_eval.py \
  --policy policies.stage2_rgbd_spatial_v3 \
  --num_workers 5 \
  --out_dir runs/repro_spatial_all500
```

---

## 范围与局限

- 当前实验覆盖 **LIBERO-Spatial**（10 任务共 500 局）；后续计划扩展至 **LIBERO-Object**、**LIBERO-Goal** 与 **LIBERO-Long**。
- 视觉模块基于 LIBERO `agentview` 固定相机的标定内外参与传统 RGB-D 几何分割，面向 LIBERO-Spatial 场景物体设计。

## 参考

- **Heuristic Learning**：翁家翌（Trinkle23897），[*Beating Neural Nets with Heuristic Learning*](https://trinkle23897.github.io/beating-neural-nets/)（[GitHub](https://github.com/Trinkle23897/beating-neural-nets)）
- **LIBERO**：Bo Liu et al., [*LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning*](https://github.com/Lifelong-Robot-Learning/LIBERO)
