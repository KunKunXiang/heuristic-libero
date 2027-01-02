"""Pure-vision 4-Cam Closed-Loop RGB-D Policy v6 for FetchPush-v4 & FetchSlide-v4.

Fixes from v5 trajectory diagnostics:
- FetchPush-v4:
  - Re-render RGB-D every 2 steps during PUSH so lateral drift is caught immediately.
  - Maintain explicit alignment check: if gripper passes the block (`along < -0.012`)
    or drifts laterally off the push line (`|lat| > 0.028`), immediately LIFT,
    re-position cleanly behind the block along `obj -> goal`, LOWER, and PUSH again.
  - Steer through a dynamic target `obj + d * 0.06` (not blindly straight to `goal`),
    keeping the contact point centered on the back face of the block.
- FetchSlide-v4:
  - Lower cleanly to `z = obj[2]` before initiating the strike.
  - Strike through `obj` along `push_dir` until `dot(tcp - obj, push_dir) > 0.040`
    (instead of a blind `stage_step > 10` timer that often lifted before contact).
  - Distance-calibrated strike speed with clean lift after impact.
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
from eval_fetch_rgbd_v2 import _detect_goal, _detect_object, _make_mjv_cam, _render_views


class FetchPushSlideV6Policy:
    def __init__(self, env_id: str):
        self.env_id = env_id
        self.is_slide = "Slide" in env_id
        self.stage = "INIT"
        self.stage_step = 0
        self.obj_pos: Optional[np.ndarray] = None
        self.goal_pos: Optional[np.ndarray] = None
        self.push_dir: Optional[np.ndarray] = None
        self.init_dist: float = 0.0
        self.strike_obj: Optional[np.ndarray] = None

    def _set_stage(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _act(self, tcp: np.ndarray, tgt: np.ndarray, gain: float = 8.0, vmax: float = 1.0) -> np.ndarray:
        dp = np.clip(gain * (tgt - tcp), -vmax, vmax)
        return np.array([dp[0], dp[1], dp[2], -1.0], dtype=np.float32)

    def __call__(self, views: List[Dict[str, Any]], tcp: np.ndarray, step: int) -> np.ndarray:
        self.stage_step += 1
        if step == 0 or self.goal_pos is None:
            g = _detect_goal(views)
            if g is not None:
                self.goal_pos = g
        if step == 0 or self.obj_pos is None or (not self.is_slide and step % 2 == 0):
            o = _detect_object(views, tcp, self.is_slide)
            if o is not None:
                self.obj_pos = o

        if self.obj_pos is None or self.goal_pos is None:
            return self._act(tcp, tcp + np.array([0.0, 0.0, 0.04]), gain=6.0)

        obj, goal = self.obj_pos, self.goal_pos
        d = goal[:2] - obj[:2]
        dn = float(np.linalg.norm(d))
        d = (d / dn) if dn > 1e-4 else np.array([1.0, 0.0])

        back_d = 0.088 if self.is_slide else 0.072
        behind = np.array([obj[0] - d[0] * back_d, obj[1] - d[1] * back_d, obj[2]])

        if self.stage == "INIT":
            self.push_dir = d.copy()
            self.init_dist = dn
            self._set_stage("APPROACH")

        if self.stage == "APPROACH":
            tgt = behind + np.array([0.0, 0.0, 0.075])
            if (np.linalg.norm(tcp[:2] - tgt[:2]) < 0.015 and abs(tcp[2] - tgt[2]) < 0.025) or self.stage_step > 18:
                self._set_stage("LOWER")
            return self._act(tcp, tgt, gain=10.0, vmax=1.0)

        if self.stage == "LOWER":
            if (np.linalg.norm(tcp[:2] - behind[:2]) < 0.014 and abs(tcp[2] - behind[2]) < 0.014) or self.stage_step > 14:
                self.push_dir = d.copy()
                self.init_dist = dn
                self.strike_obj = obj.copy()
                self._set_stage("PUSH")
            return self._act(tcp, behind, gain=9.0, vmax=0.80)

        if self.stage == "LIFT":
            tgt = np.array([tcp[0], tcp[1], obj[2] + 0.075])
            if abs(tcp[2] - tgt[2]) < 0.022 or self.stage_step > 6:
                self._set_stage("APPROACH")
            return self._act(tcp, tgt, gain=10.0, vmax=1.0)

        # PUSH / SLIDE
        if self.is_slide:
            pd = self.push_dir if self.push_dir is not None else d
            so = self.strike_obj if self.strike_obj is not None else obj
            along = float(np.dot(tcp[:2] - so[:2], pd))
            if along > 0.045 or self.stage_step > 18:
                # Clean lift after puck has been struck
                return self._act(tcp, tcp + np.array([0.0, 0.0, 0.08]), gain=6.0, vmax=0.6)
            strike_pt = np.array([so[0] + pd[0] * 0.14, so[1] + pd[1] * 0.14, so[2]])
            spd = float(np.clip(0.45 + 0.72 * self.init_dist, 0.48, 0.98))
            return self._act(tcp, strike_pt, gain=10.0, vmax=spd)

        # FetchPush: closed-loop visual alignment + gentle steered push
        if dn < 0.032:
            return self._act(tcp, tcp, gain=1.0, vmax=0.05)

        rel = obj[:2] - tcp[:2]
        along = float(np.dot(rel, d))
        perp = np.array([-d[1], d[0]])
        lat = float(np.dot(rel, perp))

        # Lost the block behind TCP or drifted too far laterally -> lift and re-align cleanly
        if self.stage_step > 3 and (along < -0.010 or abs(lat) > 0.030):
            self._set_stage("LIFT")
            return self._act(tcp, tcp + np.array([0.0, 0.0, 0.08]), gain=10.0, vmax=1.0)

        # Steer dynamically through the center of the block toward the goal
        steer_xy = obj[:2] + d * min(0.065, dn)
        tgt = np.array([steer_xy[0], steer_xy[1], obj[2]])
        vmax = float(np.clip(0.24 + 1.6 * dn, 0.24, 0.65))
        return self._act(tcp, tgt, gain=7.5, vmax=vmax)


def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    os.makedirs(args.out_dir, exist_ok=True)
    env = gym.make(args.env_id, render_mode="rgb_array")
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
        policy = FetchPushSlideV6Policy(args.env_id)
        ok = False
        st_taken = 0
        for step in range(args.max_steps):
            if step > 0 and (not policy.is_slide) and step % 2 == 0:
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
            print(f"  [{args.env_id} v6] {i + 1:3d}/{args.num_episodes}: {succ}/{i + 1} ({succ / (i + 1) * 100:.1f}%)", flush=True)

    renderer.close()
    env.close()
    el = time.time() - t0
    rate = succ / max(args.num_episodes, 1)
    summary = {
        "env_id": args.env_id,
        "mode": "pure_4cam_rgbd_v6",
        "total_episodes": args.num_episodes,
        "total_successes": succ,
        "overall_success_rate": rate,
        "mean_success_steps": float(np.mean(steps_ok)) if steps_ok else None,
        "elapsed_sec": el,
        "episodes": eps,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"=== OVERALL {args.env_id} (v6 4-cam RGB-D): {succ}/{args.num_episodes} ({rate * 100:.2f}%) in {el:.1f}s ===", flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env_id", type=str, required=True)
    p.add_argument("--height", type=int, default=200)
    p.add_argument("--width", type=int, default=260)
    p.add_argument("--num_episodes", type=int, default=500)
    p.add_argument("--max_steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, required=True)
    run_eval(p.parse_args())
