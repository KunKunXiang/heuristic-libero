"""Evaluation harness for Heuristic Learning policies on SimplerEnv Google Robot (Pick Coke Can).

Follows official SimplerEnv Visual Matching protocol (scripts/octo_pick_coke_can_visual_matching.sh):
- 3 orientations × 5×5 object XY grid = 75 episodes total:
  0: horizontal (lr_switch=True)
  1: standing   (upright=True)
  2: vertical   (laid_vertically=True)
- Strict dev/test split: even grid indices = dev (13/ori), odd = test (12/ori).
- `--strip_privileged` strips ALL object poses and Segmentation masks, passing ONLY:
  overhead_camera RGB (+ Depth), calibrated camera_param, robot proprioception, and instruction.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import time
from typing import Any, Dict, List, Tuple

import imageio
import numpy as np
from simpler_env.utils.env.env_builder import build_maniskill2_env, get_robot_control_mode

SIMPLER_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "SimplerEnv")

ORIENTATIONS: List[Tuple[str, Dict[str, Any]]] = [
    ("horizontal", {"lr_switch": True}),
    ("standing", {"upright": True}),
    ("vertical", {"laid_vertically": True}),
]


def get_grid_points() -> List[Tuple[float, float]]:
    xs = np.linspace(-0.35, -0.12, 5)
    ys = np.linspace(-0.02, 0.42, 5)
    return [(float(x), float(y)) for x in xs for y in ys]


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


def build_policy_obs(
    raw_obs: Dict[str, Any],
    env: Any,
    instruction: str,
    strip_privileged: bool,
    use_depth: bool,
) -> Dict[str, Any]:
    cam = raw_obs["image"]["overhead_camera"]
    out: Dict[str, Any] = {
        "rgb": cam["rgb"].copy(),
        "camera_param": {
            k: np.asarray(v, dtype=np.float64).copy()
            for k, v in raw_obs["camera_param"]["overhead_camera"].items()
        },
        "tcp_pose": np.asarray(raw_obs["extra"]["tcp_pose"], dtype=np.float64).copy(),
        "base_pose": np.asarray(raw_obs["agent"]["base_pose"], dtype=np.float64).copy(),
        "qpos": np.asarray(raw_obs["agent"]["qpos"], dtype=np.float64).copy(),
        "instruction": instruction,
    }
    if use_depth:
        out["depth"] = cam["depth"].copy()
    if not strip_privileged:
        u = env.unwrapped
        out["privileged"] = {
            "obj_pos": np.asarray(u.obj.pose.p, dtype=np.float64).copy(),
            "obj_quat": np.asarray(u.obj.pose.q, dtype=np.float64).copy(),
        }
    return out


def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    os.makedirs(args.out_dir, exist_ok=True)
    video_dir = os.path.join(args.out_dir, "videos")
    if args.save_videos:
        os.makedirs(video_dir, exist_ok=True)

    mod = importlib.import_module(args.policy)
    policy_cls = getattr(mod, "Policy")
    policy_meta = getattr(mod, "POLICY_META", {})

    grid = get_grid_points()
    control_mode = get_robot_control_mode("google_robot_static", "octo")
    overlay = os.path.join(SIMPLER_ROOT, "ManiSkill2_real2sim/data/real_inpainting/google_coke_can_real_eval_1.png")

    if args.orientations:
        wanted = {x.strip() for x in args.orientations.split(",") if x.strip()}
        ori_list = [(name, kw) for name, kw in ORIENTATIONS if name in wanted]
    else:
        ori_list = ORIENTATIONS

    total_eps = 0
    total_succ = 0
    all_succ_steps: List[int] = []
    task_summaries: List[Dict[str, Any]] = []
    t_start = time.time()

    for ori_name, ori_kw in ori_list:
        ep_indices = get_split_indices(len(grid), args.split, args.num_trials)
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

        ori_succ = 0
        ori_steps: List[int] = []
        ori_eps: List[Dict[str, Any]] = []
        saved_v = 0

        for idx in ep_indices:
            ox, oy = grid[idx]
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
            policy = policy_cls(task_language=instruction, orientation=ori_name)
            frames: List[np.ndarray] = []
            rec = args.save_videos and saved_v < 2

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

            total_eps += 1
            if success:
                total_succ += 1
                ori_succ += 1
                ori_steps.append(steps_taken)
                all_succ_steps.append(steps_taken)

            ori_eps.append(
                {
                    "orientation": ori_name,
                    "grid_idx": idx,
                    "obj_xy": [round(ox, 3), round(oy, 3)],
                    "success": success,
                    "steps": steps_taken,
                    "final_stage": getattr(policy, "stage", "unknown"),
                }
            )
            if rec and frames:
                tag = "succ" if success else "fail"
                imageio.mimsave(os.path.join(video_dir, f"coke_{ori_name}_g{idx:02d}_{tag}.mp4"), frames, fps=6)
                saved_v += 1

        env.close()
        rate = ori_succ / max(len(ep_indices), 1)
        ms = float(np.mean(ori_steps)) if ori_steps else None
        task_summaries.append(
            {
                "orientation": ori_name,
                "num_episodes": len(ep_indices),
                "successes": ori_succ,
                "success_rate": rate,
                "mean_success_steps": ms,
                "episodes": ori_eps,
            }
        )
        print(f"[coke_{ori_name:10s}] {ori_succ:2d}/{len(ep_indices):2d} ({rate*100:5.1f}%) | avg_steps={f'{ms:.1f}' if ms else 'N/A'}")

    elapsed = time.time() - t_start
    overall_rate = total_succ / max(total_eps, 1)
    summary = {
        "policy": args.policy,
        "policy_meta": policy_meta,
        "split": args.split,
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
    print(f"\n=== OVERALL ({args.policy}, split={args.split}, strip_privileged={args.strip_privileged}): {total_succ}/{total_eps} ({overall_rate*100:.2f}%) in {elapsed:.1f}s ===")
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--policy", type=str, required=True)
    p.add_argument("--orientations", type=str, default="")
    p.add_argument("--split", type=str, default="dev", choices=["dev", "test", "all"])
    p.add_argument("--num_trials", type=int, default=0)
    p.add_argument("--strip_privileged", action="store_true")
    p.add_argument("--use_depth", action="store_true")
    p.add_argument("--save_videos", action="store_true")
    p.add_argument("--out_dir", type=str, required=True)
    return p.parse_args()


if __name__ == "__main__":
    run_eval(parse_args())
