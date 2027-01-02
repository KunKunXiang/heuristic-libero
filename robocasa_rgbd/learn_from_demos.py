"""Learn Structured Kinematic & Geometric Priors from RoboCasa365 Human Demos.

Reads official RoboCasa365 LeRobot parquet demonstrations (`pretrain/human`) and
extracts data-driven priors for Heuristic Learning (zero neural networks):
- Episode duration statistics
- Base displacement in initial base frame (dx, dy, dyaw) & base-motion fraction
- Gripper usage (closed-fist push vs grasp-and-pull, open/close transition fraction)
- EEF local trajectory (x, y, z) at normalized phases [0%, 25%, 50%, 75%, 100%]
- EEF local tool-Z orientation (`z_axis` in base frame) at manipulation peak
- EEF bounding envelope (min/max x, y, z in base frame)

Saves structured priors to `learned_priors.json` for direct policy compilation.
"""

from __future__ import annotations

import glob
import json
import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd

def quat_xyzw_to_rotmat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    s = 2.0 / n
    xx, yy, zz = x * x * s, y * y * s, z * z * s
    xy, xz, yz = x * y * s, x * z * s, y * z * s
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    return np.array([
        [1.0 - (yy + zz), xy - wz, xz + wy],
        [xy + wz, 1.0 - (xx + zz), yz - wx],
        [xz - wy, yz + wx, 1.0 - (xx + yy)],
    ], dtype=np.float64)

DATASET_ROOT = "/media/zju/79456d79-44bd-4e31-ae4f-720129d18bb8/home/vts/robotdata/robocasa_ws/robocasa/datasets/v1.0/pretrain/atomic"


def _quat_yaw(q: np.ndarray) -> float:
    R = quat_xyzw_to_rotmat(q)
    return float(np.arctan2(R[1, 0], R[0, 0]))


def _wrap_pi(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def analyze_task(task_name: str, task_dir: str) -> Dict[str, Any]:
    parquets = sorted(glob.glob(os.path.join(task_dir, "data", "chunk-*", "episode_*.parquet")))
    if not parquets:
        return {}

    # Read task descriptions
    tasks_jsonl = os.path.join(task_dir, "meta", "tasks.jsonl")
    task_descs: Dict[int, str] = {}
    if os.path.exists(tasks_jsonl):
        with open(tasks_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    task_descs[int(rec["task_index"])] = str(rec["task"])

    # Group stats by sub-instruction variant if distinct (e.g., slide in vs out, single vs double door)
    lengths: List[int] = []
    base_dxy_yaw: List[np.ndarray] = []
    base_active_fracs: List[float] = []
    grip_closed_fracs: List[float] = []
    grip_toggles: List[int] = []
    eef_phases: List[np.ndarray] = []  # (5, 3)
    z_axes_mid: List[np.ndarray] = []  # tool Z axis in base frame at mid-manipulation
    x_axes_mid: List[np.ndarray] = []  # tool X axis in base frame at mid-manipulation
    eef_mins: List[np.ndarray] = []
    eef_maxs: List[np.ndarray] = []
    sub_counts: Dict[str, int] = {}

    for pq in parquets:
        df = pd.read_parquet(pq)
        T = len(df)
        if T < 5:
            continue
        lengths.append(T)

        t_idx = int(df["task_index"].iloc[0]) if "task_index" in df.columns else 0
        desc = task_descs.get(t_idx, task_name)
        sub_counts[desc] = sub_counts.get(desc, 0) + 1

        states = np.stack(df["observation.state"].to_numpy())  # (T, 16)
        actions = np.stack(df["action"].to_numpy())  # (T, 12)

        bp0 = states[0, 0:3]
        R0 = quat_xyzw_to_rotmat(states[0, 3:7])
        yaw0 = _quat_yaw(states[0, 3:7])

        # Base displacement in initial base frame (max excursion & final)
        bp_rel = (states[:, 0:3] - bp0) @ R0
        yaw_end = _wrap_pi(_quat_yaw(states[-1, 3:7]) - yaw0)
        base_dxy_yaw.append(
            np.array([
                float(bp_rel[-1, 0]),
                float(bp_rel[-1, 1]),
                yaw_end,
                float(np.min(bp_rel[:, 0])),
                float(np.max(bp_rel[:, 0])),
                float(np.min(bp_rel[:, 1])),
                float(np.max(bp_rel[:, 1])),
            ])
        )

        # Control mode: action[4] > 0 means base mode active (or base_motion norm > 0.05)
        bm_norm = np.linalg.norm(actions[:, 0:3], axis=-1)
        base_active_fracs.append(float(np.mean(bm_norm > 0.05)))

        # Gripper close command: action[11] > 0 means close
        g_cmd = actions[:, 11]
        grip_closed_fracs.append(float(np.mean(g_cmd > 0.0)))
        toggles = int(np.sum(np.diff((g_cmd > 0.0).astype(np.int32)) != 0))
        grip_toggles.append(toggles)

        # EEF local pos & quat
        eef_loc = states[:, 7:10]
        eef_q = states[:, 10:14]
        eef_mins.append(np.min(eef_loc, axis=0))
        eef_maxs.append(np.max(eef_loc, axis=0))

        idxs = [0, int(0.25 * (T - 1)), int(0.50 * (T - 1)), int(0.75 * (T - 1)), T - 1]
        eef_phases.append(eef_loc[idxs])

        # Orientation during manipulation peak (t in [35%..75%])
        mid_i = int(0.55 * (T - 1))
        R_mid = quat_xyzw_to_rotmat(eef_q[mid_i])
        z_axes_mid.append(R_mid[:, 2])
        x_axes_mid.append(R_mid[:, 0])

    arr_b = np.stack(base_dxy_yaw)
    arr_ph = np.stack(eef_phases)  # (N, 5, 3)
    arr_z = np.stack(z_axes_mid)
    arr_x = np.stack(x_axes_mid)
    z_mean = np.mean(arr_z, axis=0)
    z_mean = z_mean / max(np.linalg.norm(z_mean), 1e-8)
    x_mean = np.mean(arr_x, axis=0)
    x_mean = x_mean / max(np.linalg.norm(x_mean), 1e-8)

    summary = {
        "task": task_name,
        "num_demos": len(lengths),
        "sub_instructions": sub_counts,
        "steps_median": float(np.median(lengths)),
        "steps_p25_p75": [float(np.percentile(lengths, 25)), float(np.percentile(lengths, 75))],
        "base_active_frac_median": float(np.median(base_active_fracs)),
        "base_dx_min_max_median": [float(np.median(arr_b[:, 3])), float(np.median(arr_b[:, 4]))],
        "base_dy_min_max_median": [float(np.median(arr_b[:, 5])), float(np.median(arr_b[:, 6]))],
        "base_dyaw_end_median_deg": float(np.rad2deg(np.median(arr_b[:, 2]))),
        "grip_closed_frac_median": float(np.median(grip_closed_fracs)),
        "grip_toggles_median": float(np.median(grip_toggles)),
        "eef_min_median": np.round(np.median(np.stack(eef_mins), axis=0), 3).tolist(),
        "eef_max_median": np.round(np.median(np.stack(eef_maxs), axis=0), 3).tolist(),
        "eef_phases_median": np.round(np.median(arr_ph, axis=0), 3).tolist(),
        "tool_z_axis_mid_mean": np.round(z_mean, 3).tolist(),
        "tool_x_axis_mid_mean": np.round(x_mean, 3).tolist(),
    }
    return summary


def main() -> None:
    results: Dict[str, Any] = {}
    for task_dir in sorted(glob.glob(os.path.join(DATASET_ROOT, "*", "*", "lerobot"))):
        task_name = os.path.basename(os.path.dirname(os.path.dirname(task_dir)))
        res = analyze_task(task_name, task_dir)
        if not res:
            continue
        results[task_name] = res
        print(f"\n=== {task_name} ({res['num_demos']} human demos) ===")
        print(f"  steps: median={res['steps_median']:.0f} (IQR {res['steps_p25_p75'][0]:.0f}-{res['steps_p25_p75'][1]:.0f})")
        print(
            f"  base: active={res['base_active_frac_median']*100:.0f}% | "
            f"dx=[{res['base_dx_min_max_median'][0]:+.2f}, {res['base_dx_min_max_median'][1]:+.2f}] | "
            f"dy=[{res['base_dy_min_max_median'][0]:+.2f}, {res['base_dy_min_max_median'][1]:+.2f}] | "
            f"dyaw={res['base_dyaw_end_median_deg']:+.1f} deg"
        )
        print(f"  gripper: closed_frac={res['grip_closed_frac_median']*100:.0f}% | toggles_med={res['grip_toggles_median']:.0f}")
        print(f"  eef_loc range: min={res['eef_min_median']} max={res['eef_max_median']}")
        print(f"  tool_z_mid={res['tool_z_axis_mid_mean']}  tool_x_mid={res['tool_x_axis_mid_mean']}")
        print(f"  eef_phases (0,25,50,75,100%): {res['eef_phases_median']}")

    out_path = os.path.join(os.path.dirname(__file__), "learned_priors.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved learned priors -> {out_path}")


if __name__ == "__main__":
    main()
