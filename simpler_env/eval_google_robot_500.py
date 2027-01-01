"""Expanded 500-episode evaluation harness for SimplerEnv Google Robot PickCokeCan.

Evaluates pure-vision RGB-D Heuristic Learning policies over 500 diverse episodes
(random continuous XY across the official Visual Matching tabletop workspace and
balanced across horizontal, standing, and vertical orientations).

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
from typing import Any, Dict, List, Tuple

import numpy as np
from eval_google_robot import ORIENTATIONS, SIMPLER_ROOT, build_policy_obs
from simpler_env.utils.env.env_builder import build_maniskill2_env, get_robot_control_mode


def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    os.makedirs(args.out_dir, exist_ok=True)
    mod = importlib.import_module(args.policy)
    policy_cls = getattr(mod, "Policy")
    policy_meta = getattr(mod, "POLICY_META", {})

    rng = np.random.default_rng(args.seed)
    control_mode = get_robot_control_mode("google_robot_static", "octo")
    overlay = os.path.join(
        SIMPLER_ROOT, "ManiSkill2_real2sim/data/real_inpainting/google_coke_can_real_eval_1.png"
    )

    n_per_ori = args.num_episodes // len(ORIENTATIONS)
    rem = args.num_episodes % len(ORIENTATIONS)
    counts = [n_per_ori + (1 if i < rem else 0) for i in range(len(ORIENTATIONS))]

    total_eps = 0
    total_succ = 0
    all_succ_steps: List[int] = []
    task_summaries: List[Dict[str, Any]] = []
    t_start = time.time()

    for (ori_name, ori_kw), n_eps in zip(ORIENTATIONS, counts):
        env = build_maniskill2_env(
            "GraspSingleOpenedCokeCanInScene-v0",
            obs_mode="rgbd",
            robot="google_robot_static",
            sim_freq=501,
            control_mode=control_mode,
            control_freq=3,
            max_episode_steps=80,
            scene_name="google_pick_coke_can_1_v4",
            camera_cfgs={"add_segmentation": True},
            rgb_overlay_path=overlay,
            **ori_kw,
        )

        # Sample uniform random XY inside official Visual Matching tabletop region
        xs = rng.uniform(-0.35, -0.12, size=n_eps)
        ys = rng.uniform(-0.02, 0.42, size=n_eps)

        ori_succ = 0
        ori_steps: List[int] = []
        ori_eps: List[Dict[str, Any]] = []

        for idx in range(n_eps):
            ox, oy = float(xs[idx]), float(ys[idx])
            obs, _ = env.reset(
                options={
                    "robot_init_options": {
                        "init_xy": np.array([0.35, 0.20], dtype=np.float64),
                        "init_rot_quat": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
                    },
                    "obj_init_options": {"init_xy": np.array([ox, oy], dtype=np.float64)},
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

            total_eps += 1
            if success:
                total_succ += 1
                ori_succ += 1
                ori_steps.append(steps_taken)
                all_succ_steps.append(steps_taken)

            ori_eps.append(
                {
                    "orientation": ori_name,
                    "ep_idx": idx,
                    "obj_xy": [round(ox, 4), round(oy, 4)],
                    "success": success,
                    "steps": steps_taken,
                    "final_stage": getattr(policy, "stage", "unknown"),
                }
            )
            if (idx + 1) % 25 == 0 or (idx + 1) == n_eps:
                print(
                    f"  [{ori_name:10s}] progress {idx + 1:3d}/{n_eps:3d}: "
                    f"{ori_succ:3d}/{idx + 1:3d} ({ori_succ / (idx + 1) * 100:5.1f}%)",
                    flush=True,
                )

        env.close()
        rate = ori_succ / max(n_eps, 1)
        ms = float(np.mean(ori_steps)) if ori_steps else None
        task_summaries.append(
            {
                "orientation": ori_name,
                "num_episodes": n_eps,
                "successes": ori_succ,
                "success_rate": rate,
                "mean_success_steps": ms,
                "episodes": ori_eps,
            }
        )
        print(
            f"[coke_{ori_name:10s}] {ori_succ:3d}/{n_eps:3d} ({rate * 100:5.1f}%) | "
            f"avg_steps={f'{ms:.1f}' if ms else 'N/A'}",
            flush=True,
        )

    elapsed = time.time() - t_start
    overall_rate = total_succ / max(total_eps, 1)
    summary = {
        "policy": args.policy,
        "policy_meta": policy_meta,
        "seed": args.seed,
        "num_episodes": total_eps,
        "strip_privileged": args.strip_privileged,
        "use_depth": args.use_depth,
        "total_episodes": total_eps,
        "total_successes": total_succ,
        "overall_success_rate": overall_rate,
        "mean_success_steps": float(np.mean(all_succ_steps)) if all_succ_steps else None,
        "elapsed_sec": elapsed,
        "tasks": task_summaries,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"\n=== OVERALL 500-EP ({args.policy}, strip_privileged={args.strip_privileged}): "
        f"{total_succ}/{total_eps} ({overall_rate * 100:.2f}%) in {elapsed:.1f}s ===",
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
