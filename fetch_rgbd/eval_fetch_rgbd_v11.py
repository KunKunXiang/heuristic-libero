"""Pure-vision 4-Cam Closed-Loop RGB-D Policy v11 for FetchSlide-v4.

Real-world robotic "Escort & Flick" architecture (ZERO privileged coordinates):
- Instead of blindly slapping the puck from x=0.90 all the way to x=1.69 (0.80 m),
  where even a 5° contact angle error misses the 5 cm goal by 7 cm:
  1. Approach safely behind the puck (back_d=0.082 m, lift-if-low guard).
  2. Closed-loop RGB-D ESCORT: gently push the puck straight toward the goal
     under visual servoing every 2 steps (steers puck right onto the ray to goal!).
  3. If goal is within arm reach (x <= 1.32 m): escort directly into the goal!
  4. If goal is beyond arm reach (x > 1.32 m): once the puck is cleanly aligned
     on the ray and reaches x >= 1.22 m (leaving only 0.15-0.45 m to glide!),
     execute one calibrated smooth flick along `obj -> goal`!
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


class FetchSlideV11Policy:
    def __init__(self, x_flick: float = 1.22, f_bias: float = 0.25, f_slope: float = 1.05):
        self.stage = "INIT"
        self.stage_step = 0
        self.obj_pos: Optional[np.ndarray] = None
        self.goal_pos: Optional[np.ndarray] = None
        self.flick_dir: Optional[np.ndarray] = None
        self.flick_obj: Optional[np.ndarray] = None
        self.flick_rem: float = 0.0
        self.x_flick = x_flick
        self.f_bias = f_bias
        self.f_slope = f_slope

    def _set_stage(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _act_vec(self, v_xyz: np.ndarray, vmax: float = 1.0) -> np.ndarray:
        dp = _norm_clip(v_xyz, vmax)
        return np.array([dp[0], dp[1], dp[2], -1.0], dtype=np.float32)

    def _act(self, tcp: np.ndarray, tgt: np.ndarray, gain: float = 10.0, vmax: float = 1.0) -> np.ndarray:
        return self._act_vec(gain * (tgt - tcp), vmax=vmax)

    def __call__(self, views: List[Dict[str, Any]], tcp: np.ndarray, step: int) -> np.ndarray:
        self.stage_step += 1
        if step == 0 or self.goal_pos is None:
            g = _detect_goal(views)
            if g is not None:
                self.goal_pos = g
        if step == 0 or self.obj_pos is None or (self.stage in ("ESCORT", "APPROACH", "LOWER") and step % 2 == 0):
            o = _detect_puck_clean(views)
            if o is not None:
                self.obj_pos = o

        if self.obj_pos is None or self.goal_pos is None:
            return self._act(tcp, tcp + np.array([0.0, 0.0, 0.04]), gain=6.0)

        obj, goal = self.obj_pos, self.goal_pos
        d_vec = goal[:2] - obj[:2]
        dn = float(np.linalg.norm(d_vec))
        u_dir = (d_vec / dn) if dn > 1e-4 else np.array([1.0, 0.0])
        perp = np.array([-u_dir[1], u_dir[0]])

        behind = np.array([obj[0] - u_dir[0] * 0.078, obj[1] - u_dir[1] * 0.078, obj[2]])

        if self.stage == "INIT":
            self._set_stage("APPROACH")

        if self.stage == "APPROACH":
            if tcp[2] < obj[2] + 0.06 and np.linalg.norm(tcp[:2] - obj[:2]) < 0.11:
                return self._act(tcp, np.array([tcp[0], tcp[1], obj[2] + 0.10]), gain=12.0, vmax=1.0)
            tgt = behind + np.array([0.0, 0.0, 0.080])
            if (np.linalg.norm(tcp[:2] - tgt[:2]) < 0.015 and abs(tcp[2] - tgt[2]) < 0.022) or self.stage_step > 14:
                self._set_stage("LOWER")
            return self._act(tcp, tgt, gain=12.0, vmax=1.0)

        if self.stage == "LOWER":
            lat_err = abs(float(np.dot(tcp[:2] - behind[:2], perp)))
            z_err = abs(float(tcp[2] - behind[2]))
            if (lat_err < 0.010 and z_err < 0.014) or self.stage_step > 10:
                self._set_stage("ESCORT")
            return self._act(tcp, behind, gain=12.0, vmax=0.85)

        if self.stage == "DONE":
            return self._act(tcp, tcp + np.array([0.0, 0.0, 0.08]), gain=6.0, vmax=0.5)

        if self.stage == "FLICK":
            fd = self.flick_dir if self.flick_dir is not None else u_dir
            fo = self.flick_obj if self.flick_obj is not None else obj
            fperp = np.array([-fd[1], fd[0]])
            along = float(np.dot(tcp[:2] - fo[:2], fd))
            if along > 0.05 or self.stage_step > 12:
                self._set_stage("DONE")
                return self._act(tcp, tcp + np.array([0.0, 0.0, 0.08]), gain=6.0, vmax=0.5)
            lat = float(np.dot(tcp[:2] - fo[:2], fperp))
            spd = float(np.clip(self.f_bias + self.f_slope * np.sqrt(max(self.flick_rem, 0.01)), 0.30, 1.0))
            v_xy = fd * spd - fperp * (10.0 * lat)
            return self._act_vec(np.array([v_xy[0], v_xy[1], 10.0 * (fo[2] - tcp[2])]), vmax=min(spd * 1.1, 1.0))

        # ESCORT: gentle closed-loop visual push right along obj -> goal
        if dn < 0.032:
            self._set_stage("DONE")
            return self._act(tcp, tcp, gain=1.0, vmax=0.05)

        # If goal is out of reach and puck has reached our escort boundary, launch calibrated short flick!
        if goal[0] > 1.32 and obj[0] >= self.x_flick:
            self.flick_dir = u_dir.copy()
            self.flick_obj = obj.copy()
            self.flick_rem = dn
            self._set_stage("FLICK")
            spd = float(np.clip(self.f_bias + self.f_slope * np.sqrt(max(dn, 0.01)), 0.30, 1.0))
            return self._act_vec(np.array([u_dir[0] * spd, u_dir[1] * spd, 0.0]), vmax=spd)

        # Keep contact centered gently behind the puck
        steer_xy = obj[:2] + u_dir * min(0.06, dn)
        tgt = np.array([steer_xy[0], steer_xy[1], obj[2]])
        # Gentle escort speed so puck stays glued to gripper face without bouncing off
        vmax = float(np.clip(0.22 + 0.65 * dn, 0.22, 0.42))
        return self._act(tcp, tgt, gain=8.0, vmax=vmax)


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
        policy = FetchSlideV11Policy(x_flick=args.x_flick, f_bias=args.f_bias, f_slope=args.f_slope)
        ok = False
        st_taken = 0
        for step in range(args.max_steps):
            if step > 0 and policy.stage in ("ESCORT", "APPROACH", "LOWER") and step % 2 == 0:
                views = _render_views(renderer, u, cams, args.height, args.width)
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
            print(f"  [FetchSlide-v4 v11] {i + 1:3d}/{args.num_episodes}: {succ}/{i + 1} ({succ / (i + 1) * 100:.1f}%)", flush=True)

    renderer.close()
    env.close()
    el = time.time() - t0
    rate = succ / max(args.num_episodes, 1)
    summary = {
        "env_id": "FetchSlide-v4",
        "mode": "pure_4cam_rgbd_v11_escort_flick",
        "x_flick": args.x_flick,
        "f_bias": args.f_bias,
        "f_slope": args.f_slope,
        "total_episodes": args.num_episodes,
        "total_successes": succ,
        "overall_success_rate": rate,
        "mean_success_steps": float(np.mean(steps_ok)) if steps_ok else None,
        "elapsed_sec": el,
        "episodes": eps,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"=== OVERALL FetchSlide-v4 (v11 Escort&Flick RGB-D): {succ}/{args.num_episodes} ({rate * 100:.2f}%) in {el:.1f}s ===", flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--height", type=int, default=200)
    p.add_argument("--width", type=int, default=260)
    p.add_argument("--num_episodes", type=int, default=500)
    p.add_argument("--max_steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--x_flick", type=float, default=1.22)
    p.add_argument("--f_bias", type=float, default=0.25)
    p.add_argument("--f_slope", type=float, default=1.05)
    p.add_argument("--out_dir", type=str, required=True)
    run_eval(p.parse_args())
