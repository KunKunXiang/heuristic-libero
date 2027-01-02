"""Pure-vision RGB-D Policy v16 for FetchSlide-v4.

MAJOR BREAKTHROUGH over v15 (413/500 = 82.60%):
- Distance-bucket analysis of v15 showed:
    d0 in [0.00, 0.50): 293/300 (97.7%)
    d0 in [0.50, 0.60):  67/ 73 (91.8%)
    d0 in [0.60, 0.68):  36/ 58 (62.1%)
    d0 in [0.68, 0.75):  15/ 37 (40.5%)
    d0 in [0.75, 1.20):   2/ 32 ( 6.2%)
- ROOT CAUSE: `_norm_clip(..., 1.0)` artificially capped diagonal velocity at
  ||v|| <= 1.0 instead of using the full legal `[-1, 1]^3` action cube (which
  reaches ||v|| = sqrt(2) = 1.414 on diagonals, unlocking 0.80+ m slide range!).
- v16 uses full `[-1, 1]^3` direction-preserving cube scaling + a 2D thin-plate-
  spline RBF ballistics surface calibrated on 1,200 disjoint cube shots
  (`seeds 2000..3199`, zero eval overlap) + v15's active-retract overhead
  360x480 RGB-D perception (std=[0.42, 0.45] mm, 0/40 outliers).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List, Optional

import gymnasium as gym
import gymnasium_robotics  # noqa: F401
import mujoco
import numpy as np
from scipy.interpolate import RBFInterpolator
from eval_fetch_rgbd_v2 import _detect_goal, _make_mjv_cam, _render_views
from eval_fetch_rgbd_v8 import _norm_clip
from eval_fetch_rgbd_v15 import _detect_puck_overhead_clean


class FetchSlideV16Policy:
    def __init__(self, rbf_a: RBFInterpolator, rbf_s: RBFInterpolator, back_d: float = 0.085, ft: float = 0.100):
        self.rbf_a = rbf_a
        self.rbf_s = rbf_s
        self.back_d = back_d
        self.ft = ft
        self.stage = "RETRACT"
        self.stage_step = 0
        self.obj_pos: Optional[np.ndarray] = None
        self.goal_pos: Optional[np.ndarray] = None
        self.strike_dir: Optional[np.ndarray] = None
        self.strike_spd: float = 0.65
        self.strike_obj: Optional[np.ndarray] = None

    def _set_stage(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _act_vec(self, v_xyz: np.ndarray, vmax: float = 1.0) -> np.ndarray:
        dp = _norm_clip(v_xyz, vmax)
        return np.array([dp[0], dp[1], dp[2], -1.0], dtype=np.float32)

    def _act(self, tcp: np.ndarray, tgt: np.ndarray, gain: float = 12.0, vmax: float = 1.0) -> np.ndarray:
        return self._act_vec(gain * (tgt - tcp), vmax=vmax)

    def _compute_ballistics(self, obj: np.ndarray, goal: np.ndarray) -> tuple[np.ndarray, float]:
        dv = goal[:2] - obj[:2]
        d0 = float(np.linalg.norm(dv))
        ag = float(np.arctan2(dv[1], dv[0]))
        q = np.array([[ag, d0]], dtype=np.float64)
        ang_cmd = ag + float(np.clip(self.rbf_a(q)[0], -0.35, 0.35))
        dr = np.array([np.cos(ang_cmd), np.sin(ang_cmd)], dtype=np.float64)
        cube_max = 1.0 / max(abs(dr[0]), abs(dr[1]), 1e-6)
        spd_cmd = float(np.clip(self.rbf_s(q)[0], 0.35, cube_max))
        return dr, spd_cmd

    def step_action(self, views: List[Dict[str, Any]], ov_view: Optional[Dict[str, Any]], tcp: np.ndarray) -> np.ndarray:
        self.stage_step += 1
        if self.stage == "RETRACT":
            if self.stage_step <= 5:
                return np.array([-0.8, 0.0, 1.0, -1.0], dtype=np.float32)
            self.goal_pos = _detect_goal(views)
            if ov_view is not None:
                self.obj_pos = _detect_puck_overhead_clean(ov_view)
            self._set_stage("APPROACH")

        if self.obj_pos is None or self.goal_pos is None:
            return self._act(tcp, tcp + np.array([0.0, 0.0, 0.04]), gain=6.0)

        obj, goal = self.obj_pos, self.goal_pos
        if self.strike_dir is None:
            self.strike_dir, self.strike_spd = self._compute_ballistics(obj, goal)
            self.strike_obj = obj.copy()

        d = self.strike_dir
        perp = np.array([-d[1], d[0]])
        behind = np.array([obj[0] - d[0] * self.back_d, obj[1] - d[1] * self.back_d, obj[2]])

        if self.stage == "APPROACH":
            if tcp[2] < obj[2] + 0.06 and np.linalg.norm(tcp[:2] - obj[:2]) < self.back_d + 0.03:
                return self._act(tcp, np.array([tcp[0], tcp[1], obj[2] + 0.11]), gain=12.0, vmax=1.0)
            tgt = behind + np.array([0.0, 0.0, 0.095])
            if (np.linalg.norm(tcp[:2] - tgt[:2]) < 0.012 and abs(tcp[2] - tgt[2]) < 0.020) or self.stage_step > 16:
                self._set_stage("LOWER")
            return self._act(tcp, tgt, gain=12.0, vmax=1.0)

        if self.stage == "LOWER":
            lat_err = abs(float(np.dot(tcp[:2] - behind[:2], perp)))
            along_err = abs(float(np.dot(tcp[:2] - behind[:2], d)))
            z_err = abs(float(tcp[2] - behind[2]))
            if (lat_err < 0.005 and along_err < 0.012 and z_err < 0.010) or self.stage_step > 14:
                self._set_stage("STRIKE")
            return self._act(tcp, behind, gain=12.0, vmax=0.85)

        if self.stage == "DONE":
            return self._act(tcp, tcp + np.array([0.0, 0.0, 0.08]), gain=6.0, vmax=0.6)

        so = self.strike_obj if self.strike_obj is not None else obj
        along = float(np.dot(tcp[:2] - so[:2], d))
        if along > self.ft or self.stage_step > 20:
            self._set_stage("DONE")
            return self._act(tcp, tcp + np.array([0.0, 0.0, 0.08]), gain=6.0, vmax=0.6)

        lat = float(np.dot(tcp[:2] - so[:2], perp))
        z_err = float(so[2] - tcp[2])
        v_xy = d * self.strike_spd - perp * (10.0 * lat)
        scale = max(abs(v_xy[0]), abs(v_xy[1]), abs(10.0 * z_err), 1.0)
        dp = np.array([v_xy[0], v_xy[1], 10.0 * z_err], dtype=np.float64) / scale
        return np.array([dp[0], dp[1], dp[2], -1.0], dtype=np.float32)


def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    os.makedirs(args.out_dir, exist_ok=True)
    data = np.load(args.ballistics_npz)
    rbf_a = RBFInterpolator(data["pts"], data["da_y"], kernel="thin_plate_spline", smoothing=args.smoothing)
    rbf_s = RBFInterpolator(data["pts"], data["spd_y"], kernel="thin_plate_spline", smoothing=args.smoothing)

    env = gym.make("FetchSlide-v4", render_mode="rgb_array")
    u = env.unwrapped
    renderer = mujoco.Renderer(u.model, height=args.height, width=args.width)
    cams = [
        _make_mjv_cam([1.35, 0.75, 0.48], dist=1.15, azim=180.0, elev=-35.0),
        _make_mjv_cam([1.35, 0.75, 0.48], dist=1.15, azim=90.0, elev=-35.0),
        _make_mjv_cam([1.35, 0.75, 0.48], dist=1.15, azim=270.0, elev=-35.0),
        _make_mjv_cam([1.35, 0.75, 0.48], dist=1.20, azim=135.0, elev=-68.0),
    ]
    cams_ov = [_make_mjv_cam([1.00, 0.75, 0.42], dist=0.80, azim=180.0, elev=-88.0)]

    succ = 0
    steps_ok: List[int] = []
    eps: List[Dict[str, Any]] = []
    t0 = time.time()
    for i in range(args.num_episodes):
        raw_obs, _ = env.reset(seed=args.seed + i)
        policy = FetchSlideV16Policy(rbf_a, rbf_s)
        views: List[Dict[str, Any]] = []
        ov_view: Optional[Dict[str, Any]] = None
        ok = False
        st_taken = 0
        for step in range(args.max_steps):
            if step == 5:
                views = _render_views(renderer, u, cams, args.height, args.width)
                ov_view = _render_views(renderer, u, cams_ov, args.height, args.width)[0]
            tcp = np.asarray(raw_obs["observation"][0:3], dtype=np.float64).copy()
            act = np.clip(policy.step_action(views, ov_view, tcp), env.action_space.low, env.action_space.high)
            raw_obs, _, term, trunc, info = env.step(act)
            st_taken = step + 1
            if info.get("is_success", 0.0) >= 1.0:
                ok = True
                break
            if term or trunc:
                break
        if ok:
            succ += 1
            steps_ok.append(st_taken)
        eps.append({"seed": args.seed + i, "success": ok, "steps": st_taken, "stage": policy.stage})
        if (i + 1) % 100 == 0 or (i + 1) == args.num_episodes:
            print(f"  [FetchSlide-v4 v16] {i + 1:3d}/{args.num_episodes}: {succ}/{i + 1} ({succ / (i + 1) * 100:.1f}%)", flush=True)

    renderer.close()
    env.close()
    el = time.time() - t0
    rate = succ / max(args.num_episodes, 1)
    summary = {
        "env_id": "FetchSlide-v4",
        "mode": "pure_rgbd_v16_cube_ballistics",
        "smoothing": args.smoothing,
        "height": args.height,
        "width": args.width,
        "total_episodes": args.num_episodes,
        "total_successes": succ,
        "overall_success_rate": rate,
        "mean_success_steps": float(np.mean(steps_ok)) if steps_ok else None,
        "elapsed_sec": el,
        "episodes": eps,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"=== OVERALL FetchSlide-v4 (v16 Cube-Scaled Overhead RGB-D): {succ}/{args.num_episodes} ({rate * 100:.2f}%) in {el:.1f}s ===", flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ballistics_npz", type=str, default="slide_ballistics_2d_cube.npz")
    p.add_argument("--smoothing", type=float, default=0.05)
    p.add_argument("--height", type=int, default=360)
    p.add_argument("--width", type=int, default=480)
    p.add_argument("--num_episodes", type=int, default=500)
    p.add_argument("--max_steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, required=True)
    run_eval(p.parse_args())
