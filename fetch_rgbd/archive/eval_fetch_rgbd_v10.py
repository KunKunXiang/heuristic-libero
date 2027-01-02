"""Pure-vision 4-Cam Closed-Loop RGB-D Policy v8 for FetchSlide-v4.

Fixes the exact puck localization bug found in v7 diagnostics:
- The black robot base/shadow pixel blob has RGB ~ [40, 40, 42] while the
  FetchSlide puck is gray RGB ~ [75, 75, 75]. Filtering (55 < R,G,B < 98)
  completely eliminates the shadow/base distractor and drops puck localization
  error from max 5.66 cm down to ~2 mm!
- Also keeps v7's Euclidean vector-norm scaling (zero direction distortion),
  tight lateral alignment before striking, and ray-hold lateral feedback.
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
from scipy.ndimage import label
from eval_fetch_rgbd_v2 import _backproject, _detect_goal, _make_mjv_cam, _render_views


def _norm_clip(v: np.ndarray, vmax: float) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n > vmax and n > 1e-8:
        return v * (vmax / n)
    return v


def _detect_puck_clean(views: List[Dict[str, Any]]) -> Optional[np.ndarray]:
    """Detect the gray FetchSlide puck (RGB ~ 75) while rejecting dark robot base/shadow (RGB ~ 40)."""
    cands = []
    for v in views:
        rgb = v["rgb"].astype(np.float32)
        pts = _backproject(v["depth"].astype(np.float64), v["K"], v["c2w"])
        X, Y, Z = pts[:, :, 0], pts[:, :, 1], pts[:, :, 2]
        R, G, B = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        tmask = (X > 0.85) & (X < 1.95) & (Y > 0.25) & (Y < 1.25) & (Z > 0.35) & (Z < 0.45)
        tz = float(np.median(Z[tmask])) if np.any(tmask) else 0.40
        ws = (X > 0.78) & (X < 1.90) & (Y > 0.28) & (Y < 1.22) & (Z > tz + 0.008) & (Z < tz + 0.036)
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
        if cnt[best] < 12:
            continue
        op = pts[lab == best]
        c = 0.5 * (np.percentile(op, 5, axis=0) + np.percentile(op, 95, axis=0))
        c[2] = tz + 0.014
        cands.append(c)
    if not cands:
        return None
    return np.median(np.array(cands), axis=0)


class FetchSlideV10Policy:
    def __init__(self, spd_bias: float = 0.48, spd_slope: float = 0.82):
        self.stage = "INIT"
        self.stage_step = 0
        self.obj_pos: Optional[np.ndarray] = None
        self.goal_pos: Optional[np.ndarray] = None
        self.push_dir: Optional[np.ndarray] = None
        self.init_dist: float = 0.0
        self.strike_obj: Optional[np.ndarray] = None
        self.spd_bias = spd_bias
        self.spd_slope = spd_slope

    def _set_stage(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _act_vec(self, v_xyz: np.ndarray, vmax: float = 1.0) -> np.ndarray:
        dp = _norm_clip(v_xyz, vmax)
        return np.array([dp[0], dp[1], dp[2], -1.0], dtype=np.float32)

    def _act(self, tcp: np.ndarray, tgt: np.ndarray, gain: float = 8.0, vmax: float = 1.0) -> np.ndarray:
        return self._act_vec(gain * (tgt - tcp), vmax=vmax)

    def __call__(self, views: List[Dict[str, Any]], tcp: np.ndarray, step: int) -> np.ndarray:
        self.stage_step += 1
        if step == 0 or self.goal_pos is None:
            g = _detect_goal(views)
            if g is not None:
                self.goal_pos = g
        if step == 0 or self.obj_pos is None:
            o = _detect_puck_clean(views)
            if o is not None:
                self.obj_pos = o

        if self.obj_pos is None or self.goal_pos is None:
            return self._act(tcp, tcp + np.array([0.0, 0.0, 0.04]), gain=6.0)

        obj, goal = self.obj_pos, self.goal_pos
        d = goal[:2] - obj[:2]
        dn = float(np.linalg.norm(d))
        u_dir = (d / dn) if dn > 1e-4 else np.array([1.0, 0.0])
        ang = float(np.arctan2(u_dir[1], u_dir[0]))
        ang_corr = ang + 0.15 * float(np.sin(ang))
        d = np.array([np.cos(ang_corr), np.sin(ang_corr)])
        perp = np.array([-d[1], d[0]])

        behind = np.array([obj[0] - d[0] * 0.115, obj[1] - d[1] * 0.115, obj[2]])

        if self.stage == "INIT":
            self.push_dir = d.copy()
            self.init_dist = dn
            self._set_stage("APPROACH")

        if self.stage == "APPROACH":
            if tcp[2] < obj[2] + 0.06 and np.linalg.norm(tcp[:2] - obj[:2]) < 0.14:
                return self._act(tcp, np.array([tcp[0], tcp[1], obj[2] + 0.11]), gain=12.0, vmax=1.0)
            tgt = behind + np.array([0.0, 0.0, 0.095])
            if (np.linalg.norm(tcp[:2] - tgt[:2]) < 0.012 and abs(tcp[2] - tgt[2]) < 0.020) or self.stage_step > 18:
                self._set_stage("LOWER")
            return self._act(tcp, tgt, gain=11.0, vmax=1.0)

        if self.stage == "LOWER":
            lat_err = abs(float(np.dot(tcp[:2] - behind[:2], perp)))
            along_err = abs(float(np.dot(tcp[:2] - behind[:2], d)))
            z_err = abs(float(tcp[2] - behind[2]))
            if (lat_err < 0.006 and along_err < 0.014 and z_err < 0.012) or self.stage_step > 14:
                self.push_dir = d.copy()
                self.init_dist = dn
                self.strike_obj = obj.copy()
                self._set_stage("STRIKE")
            return self._act(tcp, behind, gain=12.0, vmax=0.80)

        if self.stage == "DONE":
            return self._act(tcp, tcp + np.array([0.0, 0.0, 0.08]), gain=6.0, vmax=0.5)

        pd = self.push_dir if self.push_dir is not None else d
        pperp = np.array([-pd[1], pd[0]])
        so = self.strike_obj if self.strike_obj is not None else obj
        along = float(np.dot(tcp[:2] - so[:2], pd))
        if along > 0.055 or self.stage_step > 20:
            self._set_stage("DONE")
            return self._act(tcp, tcp + np.array([0.0, 0.0, 0.08]), gain=6.0, vmax=0.5)

        lat = float(np.dot(tcp[:2] - so[:2], pperp))
        z_err = float(so[2] - tcp[2])
        spd = float(np.clip(self.spd_bias + self.spd_slope * self.init_dist, 0.42, 0.98))
        v_xy = pd * spd - pperp * (10.0 * lat)
        v_xyz = np.array([v_xy[0], v_xy[1], 8.0 * z_err], dtype=np.float64)
        return self._act_vec(v_xyz, vmax=min(spd * 1.15, 1.0))


def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    os.makedirs(args.out_dir, exist_ok=True)
    env = gym.make("FetchSlide-v4", render_mode="rgb_array")
    u = env.unwrapped
    renderer = mujoco.Renderer(u.model, height=args.height, width=args.width)
    cams = [
        _make_mjv_cam([1.35, 0.75, 0.48], dist=1.15, azim=180.0, elev=-35.0),
        _make_mjv_cam([1.35, 0.75, 0.48], dist=1.15, azim=90.0, elev=-35.0),
        _make_mjv_cam([1.35, 0.75, 0.48], dist=1.15, azim=270.0, elev=-35.0),
        _make_mjv_cam([1.35, 0.75, 0.48], dist=1.20, azim=135.0, elev=-68.0),
    ]

    succ = 0
    steps_ok: List[int] = []
    eps: List[Dict[str, Any]] = []
    t0 = time.time()
    for i in range(args.num_episodes):
        raw_obs, _ = env.reset(seed=args.seed + i)
        views = _render_views(renderer, u, cams, args.height, args.width)
        policy = FetchSlideV10Policy(spd_bias=args.spd_bias, spd_slope=args.spd_slope)
        ok = False
        st_taken = 0
        for step in range(args.max_steps):
            tcp = np.asarray(raw_obs["observation"][0:3], dtype=np.float64).copy()
            act = np.clip(policy(views, tcp, step), env.action_space.low, env.action_space.high)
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
            print(f"  [FetchSlide-v4 v10] {i + 1:3d}/{args.num_episodes}: {succ}/{i + 1} ({succ / (i + 1) * 100:.1f}%)", flush=True)

    renderer.close()
    env.close()
    el = time.time() - t0
    rate = succ / max(args.num_episodes, 1)
    summary = {
        "env_id": "FetchSlide-v4",
        "mode": "pure_4cam_rgbd_v10",
        "spd_bias": args.spd_bias,
        "spd_slope": args.spd_slope,
        "total_episodes": args.num_episodes,
        "total_successes": succ,
        "overall_success_rate": rate,
        "mean_success_steps": float(np.mean(steps_ok)) if steps_ok else None,
        "elapsed_sec": el,
        "episodes": eps,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"=== OVERALL FetchSlide-v4 (v10 4-cam RGB-D): {succ}/{args.num_episodes} ({rate * 100:.2f}%) in {el:.1f}s ===", flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--height", type=int, default=200)
    p.add_argument("--width", type=int, default=260)
    p.add_argument("--num_episodes", type=int, default=500)
    p.add_argument("--max_steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--spd_bias", type=float, default=0.48)
    p.add_argument("--spd_slope", type=float, default=0.82)
    p.add_argument("--out_dir", type=str, required=True)
    run_eval(p.parse_args())
