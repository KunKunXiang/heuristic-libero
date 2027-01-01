"""Evaluation harness for Heuristic Learning policies on SimplerEnv Google Robot MoveNear.

Follows official Visual Matching protocol (scripts/octo_move_near_visual_matching.sh):
- Env: `MoveNearGoogleBakedTexInScene-v0`
- Scene: `google_pick_coke_can_1_v4`
- `sim_freq=513`, `control_freq=3`, `max_episode_steps=80`
- `obj_episode_id` 0..59 (60 official episodes)
- `--strip_privileged`: passes ONLY overhead_camera RGB (+ Depth), calibrated camera_param,
  robot proprioception, and natural language instruction. ZERO object poses or masks.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import time
from typing import Any, Dict, List

import imageio
import numpy as np
from eval_google_robot import SIMPLER_ROOT, build_policy_obs
from simpler_env.utils.env.env_builder import build_maniskill2_env, get_robot_control_mode


def get_split_indices(n_total: int, split: str, max_trials: int = 0) -> List[int]:
    if split == "dev":
        idxs = [i for i in range(n_total) if i % 2 == 0]
    elif split == "test":
        idxs = [i for i in range(n_total) if i % 2 == 1]
    elif split == "all":
        idxs = list(range(n_total))
    else:
        raise ValueError(f"Unknown split: {split}")
    if max_trials > 0:
        idxs = idxs[:max_trials]
    return idxs


def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    os.makedirs(args.out_dir, exist_ok=True)
    video_dir = os.path.join(args.out_dir, "videos")
    if args.save_videos:
        os.makedirs(video_dir, exist_ok=True)

    mod = importlib.import_module(args.policy)
    policy_cls = getattr(mod, "Policy")
    policy_meta = getattr(mod, "POLICY_META", {})

    control_mode = get_robot_control_mode("google_robot_static", "octo")
    overlay = os.path.join(
        SIMPLER_ROOT, "ManiSkill2_real2sim/data/real_inpainting/google_move_near_real_eval_1.png"
    )
    ep_indices = get_split_indices(60, args.split, args.num_trials)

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
    saved_v = 0
    t_start = time.time()

    # Exact official init pose from octo_move_near_visual_matching.sh
    # q_center (wxyz) = [0, 0, 0, 1] (yaw=pi, facing table -X), rpy_z = -0.09
    init_xy = np.array([0.35, 0.21], dtype=np.float64)
    hz = -0.09 * 0.5
    init_quat = np.array([-np.sin(hz), 0.0, 0.0, np.cos(hz)], dtype=np.float64)

    for idx in ep_indices:
        obs, _ = env.reset(
            options={
                "obj_init_options": {"episode_id": idx},
                "robot_init_options": {"init_xy": init_xy, "init_rot_quat": init_quat},
            }
        )
        instruction = env.unwrapped.get_language_instruction()
        policy = policy_cls(task_language=instruction)
        frames: List[np.ndarray] = []
        rec = args.save_videos and saved_v < 6

        success = False
        steps_taken = 0
        for step in range(80):
            if rec:
                frames.append(obs["image"]["overhead_camera"]["rgb"].copy())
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
                "episode_id": idx,
                "instruction": instruction,
                "success": success,
                "steps": steps_taken,
                "final_stage": getattr(policy, "stage", "unknown"),
            }
        )
        if rec and frames:
            tag = "succ" if success else "fail"
            imageio.mimsave(os.path.join(video_dir, f"movenear_ep{idx:02d}_{tag}.mp4"), frames, fps=6)
            saved_v += 1
        if (len(episodes) % 10 == 0) or (len(episodes) == len(ep_indices)):
            print(
                f"  [MoveNear] {len(episodes):2d}/{len(ep_indices):2d}: "
                f"{total_succ:2d}/{len(episodes):2d} ({total_succ / len(episodes) * 100:5.1f}%)",
                flush=True,
            )

    env.close()
    elapsed = time.time() - t_start
    rate = total_succ / max(len(ep_indices), 1)
    summary = {
        "policy": args.policy,
        "policy_meta": policy_meta,
        "split": args.split,
        "strip_privileged": args.strip_privileged,
        "use_depth": args.use_depth,
        "total_episodes": len(ep_indices),
        "total_successes": total_succ,
        "overall_success_rate": rate,
        "mean_success_steps": float(np.mean(succ_steps)) if succ_steps else None,
        "elapsed_sec": elapsed,
        "episodes": episodes,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"\n=== OVERALL MoveNear ({args.policy}, split={args.split}, "
        f"strip_privileged={args.strip_privileged}): "
        f"{total_succ}/{len(ep_indices)} ({rate * 100:.2f}%) in {elapsed:.1f}s ===",
        flush=True,
    )
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--policy", type=str, required=True)
    p.add_argument("--split", type=str, default="dev", choices=["dev", "test", "all"])
    p.add_argument("--num_trials", type=int, default=0)
    p.add_argument("--strip_privileged", action="store_true")
    p.add_argument("--use_depth", action="store_true")
    p.add_argument("--save_videos", action="store_true")
    p.add_argument("--out_dir", type=str, required=True)
    return p.parse_args()


if __name__ == "__main__":
    run_eval(parse_args())
