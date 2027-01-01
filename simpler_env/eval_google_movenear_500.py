"""Expanded 500-episode evaluation harness for SimplerEnv Google Robot MoveNear.

Cycles through all 60 official object-triplet configurations with continuous random
robot base pose perturbations inside the official Visual Matching envelope (so every
episode presents a fresh camera viewpoint and object layout in the camera frame).

Strict non-privileged mode (`--strip_privileged --use_depth`):
- Passes ONLY overhead_camera RGB + Depth, camera_param, robot proprioception, and instruction.
- ZERO privileged object poses or segmentation masks.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import time
from typing import Any, Dict, List

import numpy as np
from eval_google_robot import SIMPLER_ROOT, build_policy_obs
from simpler_env.utils.env.env_builder import build_maniskill2_env, get_robot_control_mode


def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    os.makedirs(args.out_dir, exist_ok=True)
    mod = importlib.import_module(args.policy)
    policy_cls = getattr(mod, "Policy")
    policy_meta = getattr(mod, "POLICY_META", {})

    rng = np.random.default_rng(args.seed)
    control_mode = get_robot_control_mode("google_robot_static", "octo")
    overlay = os.path.join(
        SIMPLER_ROOT, "ManiSkill2_real2sim/data/real_inpainting/google_move_near_real_eval_1.png"
    )

    env = build_maniskill2_env(
        "MoveNearGoogleBakedTexInScene-v0",
        obs_mode="rgbd",
        robot="google_robot_static",
        sim_freq=513,
        control_mode=control_mode,
        control_freq=3,
        max_episode_steps=80,
        scene_name="google_pick_coke_can_1_v4",
        camera_cfgs={"add_segmentation": True},
        rgb_overlay_path=overlay,
    )

    total_succ = 0
    succ_steps: List[int] = []
    episodes: List[Dict[str, Any]] = []
    t_start = time.time()

    for idx in range(args.num_episodes):
        ep_id = idx % 60
        # Add mild continuous camera/base jitter around official pose (0.35, 0.21, yaw=-0.09)
        rx = 0.35 + float(rng.uniform(-0.025, 0.025))
        ry = 0.21 + float(rng.uniform(-0.025, 0.025))
        yaw = -0.09 + float(rng.uniform(-0.035, 0.035))
        hz = 0.5 * yaw
        init_quat = np.array([-np.sin(hz), 0.0, 0.0, np.cos(hz)], dtype=np.float64)

        obs, _ = env.reset(
            options={
                "obj_init_options": {"episode_id": ep_id},
                "robot_init_options": {
                    "init_xy": np.array([rx, ry], dtype=np.float64),
                    "init_rot_quat": init_quat,
                },
            }
        )
        instruction = env.unwrapped.get_language_instruction()
        policy = policy_cls(task_language=instruction)

        success = False
        steps_taken = 0
        for step in range(80):
            pobs = build_policy_obs(obs, env, instruction, args.strip_privileged, args.use_depth)
            act = np.asarray(policy(pobs, step), dtype=np.float32)
            act = np.clip(act, env.action_space.low, env.action_space.high)
            obs, _, done, truncated, info = env.step(act)
            steps_taken = step + 1
            if done:
                success = True
                break
            if truncated:
                break

        if success:
            total_succ += 1
            succ_steps.append(steps_taken)
        episodes.append(
            {
                "run_idx": idx,
                "episode_id": ep_id,
                "instruction": instruction,
                "robot_xy": [round(rx, 4), round(ry, 4)],
                "robot_yaw": round(yaw, 4),
                "success": success,
                "steps": steps_taken,
                "final_stage": getattr(policy, "stage", "unknown"),
            }
        )
        if (idx + 1) % 50 == 0 or (idx + 1) == args.num_episodes:
            print(
                f"  [MoveNear 500] {idx + 1:3d}/{args.num_episodes:3d}: "
                f"{total_succ:3d}/{idx + 1:3d} ({total_succ / (idx + 1) * 100:5.1f}%)",
                flush=True,
            )

    env.close()
    elapsed = time.time() - t_start
    rate = total_succ / max(args.num_episodes, 1)
    summary = {
        "policy": args.policy,
        "policy_meta": policy_meta,
        "seed": args.seed,
        "strip_privileged": args.strip_privileged,
        "use_depth": args.use_depth,
        "total_episodes": args.num_episodes,
        "total_successes": total_succ,
        "overall_success_rate": rate,
        "mean_success_steps": float(np.mean(succ_steps)) if succ_steps else None,
        "elapsed_sec": elapsed,
        "episodes": episodes,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"\n=== OVERALL MoveNear 500-EP ({args.policy}, strip_privileged={args.strip_privileged}): "
        f"{total_succ}/{args.num_episodes} ({rate * 100:.2f}%) in {elapsed:.1f}s ===",
        flush=True,
    )
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--policy", type=str, required=True)
    p.add_argument("--num_episodes", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--strip_privileged", action="store_true")
    p.add_argument("--use_depth", action="store_true")
    p.add_argument("--out_dir", type=str, required=True)
    return p.parse_args()


if __name__ == "__main__":
    run_eval(parse_args())
