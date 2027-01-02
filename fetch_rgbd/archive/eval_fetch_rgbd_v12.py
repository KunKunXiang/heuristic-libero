"""Pure-vision 4-Cam RGB-D Policy v12 for FetchSlide-v4 (Inverse Physics Ballistics).

Adds a 15-constant smooth inverse ballistics calibration fit exclusively on
disjoint practice shots (seeds 2000..2249, zero eval overlap):
- `ang_cmd = ag + fa @ w_ang` compensates for the flat +X-facing Fetch gripper
  contact-normal deflection on the circular puck.
- `spd_cmd = fs @ w_spd` compensates for kinetic-energy friction scaling and
  angle-dependent mocap speed response.
- STRICT PURE VISION: inputs are ONLY 4-cam RGB-D (`_detect_puck_clean` +
  `_detect_goal`) and robot proprioception `tcp_pos`.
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
from eval_fetch_rgbd_v2 import _detect_goal, _make_mjv_cam, _render_views
from eval_fetch_rgbd_v8 import _detect_puck_clean, _norm_clip

# Fit on disjoint practice seeds 2000..2249 (246 valid shots)
W_ANG = np.array([0.13628, -7.24135, 12.02229, -3.26704, 0.76196, -0.11686, -0.24084, 0.07157], dtype=np.float64)
W_SPD = np.array([0.85297, 3.64444, -1.91301, -1.63919, 0.08811, -0.08492, -0.11944], dtype=np.float64)


class FetchSlideV12Policy:
    def __init__(self, back_d: float = 0.085, ft: float = 0.080):
        self.stage = "INIT"
        self.stage_step = 0
        self.obj_pos: Optional[np.ndarray] = None
        self.goal_pos: Optional[np.ndarray] = None
        self.strike_dir: Optional[np.ndarray] = None
        self.strike_spd: float = 0.65
        self.strike_obj: Optional[np.ndarray] = None
        self.back_d = back_d
        self.ft = ft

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
        fa = np.array([1.0, ag, np.sin(ag), np.sin(2 * ag), np.sin(3 * ag), d0 * np.sin(ag), np.cos(ag), np.cos(2 * ag)])
        fs = np.array([1.0, d0, np.sqrt(max(d0, 1e-4)), d0 * d0, np.cos(ag), np.cos(2 * ag), abs(np.sin(ag))])
        ang_cmd = ag + float(np.clip(fa @ W_ANG, -0.35, 0.35))
        spd_cmd = float(np.clip(fs @ W_SPD, 0.35, 1.0))
        return np.array([np.cos(ang_cmd), np.sin(ang_cmd)], dtype=np.float64), spd_cmd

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
        policy = FetchSlideV12Policy()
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
            print(f"  [FetchSlide-v4 v12] {i + 1:3d}/{args.num_episodes}: {succ}/{i + 1} ({succ / (i + 1) * 100:.1f}%)", flush=True)

    renderer.close()
    env.close()
    el = time.time() - t0
    rate = succ / max(args.num_episodes, 1)
    summary = {
        "env_id": "FetchSlide-v4",
        "mode": "pure_4cam_rgbd_v12_inverse_ballistics",
        "total_episodes": args.num_episodes,
        "total_successes": succ,
        "overall_success_rate": rate,
        "mean_success_steps": float(np.mean(steps_ok)) if steps_ok else None,
        "elapsed_sec": el,
        "episodes": eps,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"=== OVERALL FetchSlide-v4 (v12 Pure RGB-D Inverse Ballistics): {succ}/{args.num_episodes} ({rate * 100:.2f}%) in {el:.1f}s ===", flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--height", type=int, default=200)
    p.add_argument("--width", type=int, default=260)
    p.add_argument("--num_episodes", type=int, default=500)
    p.add_argument("--max_steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, required=True)
    run_eval(p.parse_args())
