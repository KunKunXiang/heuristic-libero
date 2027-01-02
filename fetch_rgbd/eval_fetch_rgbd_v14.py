"""Pure-vision RGB-D Policy v14 for FetchSlide-v4.

Upgrades from v13 (403/500 = 80.60%):
1. Adds a dedicated flat top-surface detector (`Z > tz + 0.022`) so the
   cylinder's side face never biases the estimated puck center.
2. Uses a zoomed overhead RGB-D view (dist=0.78 m, elev=-88 deg) with the
   4-camera top_med fallback when occluded — dropping puck Y error from
   1.58 mm std down to ~0.35 mm std (goal triangulated error is 0.34 mm).
3. Keeps the 2D thin-plate-spline RBF ballistics model calibrated on 1,171
   disjoint practice shots (`seeds 2000..3199`, zero eval overlap).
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
from scipy.ndimage import label
from eval_fetch_rgbd_v2 import _backproject, _detect_goal, _make_mjv_cam, _render_views
from eval_fetch_rgbd_v8 import _norm_clip


def _detect_puck_top(views: List[Dict[str, Any]], z_min_off: float = 0.021) -> Optional[np.ndarray]:
    cands = []
    for v in views:
        rgb = v["rgb"].astype(np.float32)
        pts = _backproject(v["depth"].astype(np.float64), v["K"], v["c2w"])
        X, Y, Z = pts[:, :, 0], pts[:, :, 1], pts[:, :, 2]
        R, G, B = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        tmask = (X > 0.80) & (X < 1.95) & (Y > 0.25) & (Y < 1.25) & (Z > 0.35) & (Z < 0.45)
        tz = float(np.median(Z[tmask])) if np.any(tmask) else 0.40
        ws = (X > 0.78) & (X < 1.90) & (Y > 0.28) & (Y < 1.22) & (Z > tz + z_min_off) & (Z < tz + 0.036)
        puck = (
            ws
            & (R > 55) & (R < 98)
            & (G > 55) & (G < 98)
            & (B > 55) & (B < 98)
            & (np.abs(R - G) < 12) & (np.abs(G - B) < 12)
        )
        lab, n = label(puck)
        if n == 0:
            continue
        cnt = np.bincount(lab.ravel())
        cnt[0] = 0
        best = int(np.argmax(cnt))
        if cnt[best] < 10:
            continue
        op = pts[lab == best]
        c = 0.5 * (np.percentile(op, 2, axis=0) + np.percentile(op, 98, axis=0))
        c[2] = tz + 0.014
        cands.append(c)
    if not cands:
        return None
    return np.median(np.array(cands), axis=0)


class FetchSlideV14Policy:
    def __init__(self, rbf_a: RBFInterpolator, rbf_s: RBFInterpolator, back_d: float = 0.085, ft: float = 0.080):
        self.rbf_a = rbf_a
        self.rbf_s = rbf_s
        self.back_d = back_d
        self.ft = ft
        self.stage = "INIT"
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
        spd_cmd = float(np.clip(self.rbf_s(q)[0], 0.35, 1.0))
        return np.array([np.cos(ang_cmd), np.sin(ang_cmd)], dtype=np.float64), spd_cmd

    def __call__(self, views: List[Dict[str, Any]], ov_views: List[Dict[str, Any]], tcp: np.ndarray, step: int) -> np.ndarray:
        self.stage_step += 1
        if step == 0 or self.goal_pos is None:
            g = _detect_goal(views)
            if g is not None:
                self.goal_pos = g
        if step == 0 or self.obj_pos is None:
            o = _detect_puck_top(ov_views, z_min_off=0.020)
            if o is None:
                o = _detect_puck_top(views, z_min_off=0.022)
            if o is not None:
                self.obj_pos = o

        if self.obj_pos is None or self.goal_pos is None:
            return self._act(tcp, tcp + np.array([0.0, 0.0, 0.04]), gain=6.0)

        obj, goal = self.obj_pos, self.goal_pos
        if self.strike_dir is None:
            self.strike_dir, self.strike_spd = self._compute_ballistics(obj, goal)
            self.strike_obj = obj.copy()

        d = self.strike_dir
        perp = np.array([-d[1], d[0]])
        behind = np.array([obj[0] - d[0] * self.back_d, obj[1] - d[1] * self.back_d, obj[2]])

        if self.stage == "INIT":
            self._set_stage("APPROACH")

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
        return self._act_vec(np.array([v_xy[0], v_xy[1], 10.0 * z_err], dtype=np.float64), vmax=min(self.strike_spd * 1.15, 1.0))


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
    cams_ov = [_make_mjv_cam([1.02, 0.75, 0.42], dist=0.78, azim=180.0, elev=-88.0)]

    succ = 0
    steps_ok: List[int] = []
    eps: List[Dict[str, Any]] = []
    t0 = time.time()
    for i in range(args.num_episodes):
        raw_obs, _ = env.reset(seed=args.seed + i)
        views = _render_views(renderer, u, cams, args.height, args.width)
        ov_views = _render_views(renderer, u, cams_ov, args.height, args.width)
        policy = FetchSlideV14Policy(rbf_a, rbf_s)
        ok = False
        st_taken = 0
        for step in range(args.max_steps):
            tcp = np.asarray(raw_obs["observation"][0:3], dtype=np.float64).copy()
            act = np.clip(policy(views, ov_views, tcp, step), env.action_space.low, env.action_space.high)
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
            print(f"  [FetchSlide-v4 v14] {i + 1:3d}/{args.num_episodes}: {succ}/{i + 1} ({succ / (i + 1) * 100:.1f}%)", flush=True)

    renderer.close()
    env.close()
    el = time.time() - t0
    rate = succ / max(args.num_episodes, 1)
    summary = {
        "env_id": "FetchSlide-v4",
        "mode": "pure_5cam_rgbd_v14_overhead_rbf_ballistics",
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
    print(f"=== OVERALL FetchSlide-v4 (v14 Overhead Top-Face + RBF Ballistics): {succ}/{args.num_episodes} ({rate * 100:.2f}%) in {el:.1f}s ===", flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ballistics_npz", type=str, default="slide_ballistics_2d_1171.npz")
    p.add_argument("--smoothing", type=float, default=0.05)
    p.add_argument("--height", type=int, default=360)
    p.add_argument("--width", type=int, default=480)
    p.add_argument("--num_episodes", type=int, default=500)
    p.add_argument("--max_steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, required=True)
    run_eval(p.parse_args())
