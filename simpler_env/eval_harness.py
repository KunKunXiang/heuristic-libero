"""
Evaluation harness for Heuristic Learning policies on SimplerEnv (WidowX BridgeData).

Strictly enforces official SimplerEnv BridgeData protocol (scripts/octo_bridge.sh):
- 4 canonical WidowX BridgeData tasks, 24 episodes each (episode_id 0..23, 96 episodes total):
  0: widowx_spoon_on_towel        (PutSpoonOnTableClothInScene-v0, max_steps=60)
  1: widowx_carrot_on_plate       (PutCarrotOnPlateInScene-v0, max_steps=60)
  2: widowx_stack_cube            (StackGreenCubeOnYellowCubeBakedTexInScene-v0, max_steps=60)
  3: widowx_put_eggplant_in_basket(PutEggplantInBasketScene-v0, max_steps=120)
- Never modifies object coordinates, physics, or success conditions.
- Supports dev (0..11) / test (12..23) / all (0..23) splitting to prevent overfitting.
- `--strip_privileged` strips all object poses AND Segmentation masks, exposing ONLY:
  3rd_view_camera RGB (+ Depth if enabled), calibrated camera_param, robot proprioception,
  and language instruction.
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
from simpler_env.utils.env.env_builder import build_maniskill2_env, get_robot_control_mode

SIMPLER_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "SimplerEnv")

WIDOWX_TASKS: List[Dict[str, Any]] = [
    {
        "task_id": 0,
        "short_name": "widowx_spoon_on_towel",
        "env_name": "PutSpoonOnTableClothInScene-v0",
        "scene_name": "bridge_table_1_v1",
        "robot": "widowx",
        "rgb_overlay_path": os.path.join(
            SIMPLER_ROOT, "ManiSkill2_real2sim/data/real_inpainting/bridge_real_eval_1.png"
        ),
        "robot_init_xy": np.array([0.147, 0.028], dtype=np.float64),
        "robot_init_quat": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        "max_episode_steps": 60,
        "num_episodes": 24,
    },
    {
        "task_id": 1,
        "short_name": "widowx_carrot_on_plate",
        "env_name": "PutCarrotOnPlateInScene-v0",
        "scene_name": "bridge_table_1_v1",
        "robot": "widowx",
        "rgb_overlay_path": os.path.join(
            SIMPLER_ROOT, "ManiSkill2_real2sim/data/real_inpainting/bridge_real_eval_1.png"
        ),
        "robot_init_xy": np.array([0.147, 0.028], dtype=np.float64),
        "robot_init_quat": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        "max_episode_steps": 60,
        "num_episodes": 24,
    },
    {
        "task_id": 2,
        "short_name": "widowx_stack_cube",
        "env_name": "StackGreenCubeOnYellowCubeBakedTexInScene-v0",
        "scene_name": "bridge_table_1_v1",
        "robot": "widowx",
        "rgb_overlay_path": os.path.join(
            SIMPLER_ROOT, "ManiSkill2_real2sim/data/real_inpainting/bridge_real_eval_1.png"
        ),
        "robot_init_xy": np.array([0.147, 0.028], dtype=np.float64),
        "robot_init_quat": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        "max_episode_steps": 60,
        "num_episodes": 24,
    },
    {
        "task_id": 3,
        "short_name": "widowx_put_eggplant_in_basket",
        "env_name": "PutEggplantInBasketScene-v0",
        "scene_name": "bridge_table_1_v2",
        "robot": "widowx_sink_camera_setup",
        "rgb_overlay_path": os.path.join(
            SIMPLER_ROOT, "ManiSkill2_real2sim/data/real_inpainting/bridge_sink.png"
        ),
        "robot_init_xy": np.array([0.127, 0.06], dtype=np.float64),
        "robot_init_quat": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        "max_episode_steps": 120,
        "num_episodes": 24,
    },
]


def get_split_indices(n_total: int, split: str, max_trials: int | None = None) -> List[int]:
    half = n_total // 2
    if split == "dev":
        idxs = list(range(0, half))
    elif split == "test":
        idxs = list(range(half, n_total))
    elif split == "all":
        idxs = list(range(0, n_total))
    else:
        raise ValueError(f"Unknown split: {split}")
    if max_trials is not None and max_trials > 0:
        idxs = idxs[:max_trials]
    return idxs


def build_policy_obs(
    raw_obs: Dict[str, Any],
    env: Any,
    instruction: str,
    strip_privileged: bool,
    use_depth: bool,
) -> Dict[str, Any]:
    cam_img = raw_obs["image"]["3rd_view_camera"]
    out: Dict[str, Any] = {
        "rgb": cam_img["rgb"].copy(),
        "camera_param": {
            k: np.asarray(v, dtype=np.float64).copy()
            for k, v in raw_obs["camera_param"]["3rd_view_camera"].items()
        },
        "tcp_pose": np.asarray(raw_obs["extra"]["tcp_pose"], dtype=np.float64).copy(),
        "base_pose": np.asarray(raw_obs["agent"]["base_pose"], dtype=np.float64).copy(),
        "qpos": np.asarray(raw_obs["agent"]["qpos"], dtype=np.float64).copy(),
        "qvel": np.asarray(raw_obs["agent"]["qvel"], dtype=np.float64).copy(),
        "instruction": instruction,
    }
    if use_depth:
        out["depth"] = cam_img["depth"].copy()

    if not strip_privileged:
        u = env.unwrapped
        out["privileged"] = {
            "source_pos": np.asarray(u.episode_source_obj.pose.p, dtype=np.float64).copy(),
            "source_quat": np.asarray(u.episode_source_obj.pose.q, dtype=np.float64).copy(),
            "source_bbox": np.asarray(u.episode_source_obj_bbox_world, dtype=np.float64).copy(),
            "source_name": u.episode_source_obj.name,
            "target_pos": np.asarray(u.episode_target_obj.pose.p, dtype=np.float64).copy(),
            "target_quat": np.asarray(u.episode_target_obj.pose.q, dtype=np.float64).copy(),
            "target_bbox": np.asarray(u.episode_target_obj_bbox_world, dtype=np.float64).copy(),
            "target_name": u.episode_target_obj.name,
        }
    return out


def diagnose_failure(
    env: Any,
    init_src_pos: np.ndarray,
    max_src_z: float,
    policy: Any,
    info: Dict[str, Any],
) -> str:
    stage = getattr(policy, "stage", "unknown")
    u = env.unwrapped
    src_pos = np.asarray(u.episode_source_obj.pose.p, dtype=np.float64)
    tgt_pos = np.asarray(u.episode_target_obj.pose.p, dtype=np.float64)
    stats = info.get("episode_stats", {})
    lifted = (max_src_z - float(init_src_pos[2])) > 0.025
    xy_dist = float(np.linalg.norm(src_pos[:2] - tgt_pos[:2]))
    dz = float(src_pos[2] - tgt_pos[2])

    if not stats.get("is_src_obj_grasped", False) and not lifted:
        return f"grasp_failed_at_{stage}(max_dz={max_src_z - init_src_pos[2]:.3f})"
    if xy_dist > 0.08:
        return f"dropped_or_missed_at_{stage}(xy={xy_dist:.3f},dz={dz:.3f})"
    return f"place_failed_at_{stage}(xy={xy_dist:.3f},dz={dz:.3f})"


def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    os.makedirs(args.out_dir, exist_ok=True)
    video_dir = os.path.join(args.out_dir, "videos")
    if args.save_videos:
        os.makedirs(video_dir, exist_ok=True)

    mod = importlib.import_module(args.policy)
    policy_cls = getattr(mod, "Policy")
    policy_meta = getattr(mod, "POLICY_META", {})

    if args.task_ids:
        task_ids = [int(x.strip()) for x in args.task_ids.split(",") if x.strip()]
    else:
        task_ids = [t["task_id"] for t in WIDOWX_TASKS]

    total_eps = 0
    total_succ = 0
    all_succ_steps: List[int] = []
    failure_counts: Dict[str, int] = {}
    task_summaries: List[Dict[str, Any]] = []
    t_start = time.time()

    for tid in task_ids:
        cfg = WIDOWX_TASKS[tid]
        ep_indices = get_split_indices(cfg["num_episodes"], args.split, args.num_trials)
        control_mode = get_robot_control_mode(cfg["robot"], "octo")

        env = build_maniskill2_env(
            cfg["env_name"],
            obs_mode="rgbd",
            robot=cfg["robot"],
            sim_freq=500,
            control_mode=control_mode,
            control_freq=5,
            max_episode_steps=cfg["max_episode_steps"],
            scene_name=cfg["scene_name"],
            camera_cfgs={"add_segmentation": True},
            rgb_overlay_path=cfg["rgb_overlay_path"],
        )

        task_succ = 0
        task_succ_steps: List[int] = []
        task_episodes: List[Dict[str, Any]] = []
        saved_succ_vid = 0
        saved_fail_vid = 0

        for ep_id in ep_indices:
            obs, _ = env.reset(
                options={
                    "robot_init_options": {
                        "init_xy": cfg["robot_init_xy"],
                        "init_rot_quat": cfg["robot_init_quat"],
                    },
                    "obj_init_options": {"episode_id": ep_id},
                }
            )
            instruction = env.unwrapped.get_language_instruction()
            policy = policy_cls(task_language=instruction, task_id=tid, task_name=cfg["short_name"])

            init_src_pos = np.asarray(env.unwrapped.episode_source_obj.pose.p, dtype=np.float64).copy()
            max_src_z = float(init_src_pos[2])

            record_this = args.save_videos and (
                saved_succ_vid < args.max_succ_videos or saved_fail_vid < args.max_fail_videos
            )
            frames: List[np.ndarray] = []

            success = False
            steps_taken = 0
            last_info: Dict[str, Any] = {}

            for step in range(cfg["max_episode_steps"]):
                if record_this:
                    frames.append(obs["image"]["3rd_view_camera"]["rgb"].copy())

                policy_obs = build_policy_obs(
                    obs,
                    env,
                    instruction=instruction,
                    strip_privileged=args.strip_privileged,
                    use_depth=args.use_depth,
                )
                action = np.asarray(policy(policy_obs, step), dtype=np.float32)
                action = np.clip(action, env.action_space.low, env.action_space.high)

                obs, reward, done, truncated, info = env.step(action)
                steps_taken = step + 1
                last_info = info

                cur_src_z = float(env.unwrapped.episode_source_obj.pose.p[2])
                if cur_src_z > max_src_z:
                    max_src_z = cur_src_z

                if done:
                    success = True
                    if record_this:
                        frames.append(obs["image"]["3rd_view_camera"]["rgb"].copy())
                    break
                if truncated:
                    break

            total_eps += 1
            reason = "success" if success else diagnose_failure(env, init_src_pos, max_src_z, policy, last_info)
            if success:
                total_succ += 1
                task_succ += 1
                task_succ_steps.append(steps_taken)
                all_succ_steps.append(steps_taken)
            else:
                failure_counts[reason] = failure_counts.get(reason, 0) + 1

            ep_rec = {
                "task_id": tid,
                "task_name": cfg["short_name"],
                "episode_id": ep_id,
                "success": success,
                "steps": steps_taken,
                "reason": reason,
                "final_stage": getattr(policy, "stage", "unknown"),
                "debug": getattr(policy, "debug_info", {}),
            }
            task_episodes.append(ep_rec)

            if record_this:
                save_flag = (success and saved_succ_vid < args.max_succ_videos) or (
                    (not success) and saved_fail_vid < args.max_fail_videos
                )
                if save_flag and frames:
                    tag = "succ" if success else "fail"
                    vpath = os.path.join(video_dir, f"t{tid}_{cfg['short_name']}_ep{ep_id:02d}_{tag}.mp4")
                    imageio.mimsave(vpath, frames, fps=10)
                    if success:
                        saved_succ_vid += 1
                    else:
                        saved_fail_vid += 1

        env.close()
        rate = task_succ / max(len(ep_indices), 1)
        mean_steps = float(np.mean(task_succ_steps)) if task_succ_steps else None
        task_summaries.append(
            {
                "task_id": tid,
                "task_name": cfg["short_name"],
                "env_name": cfg["env_name"],
                "num_episodes": len(ep_indices),
                "successes": task_succ,
                "success_rate": rate,
                "mean_success_steps": mean_steps,
                "episodes": task_episodes,
            }
        )
        ms_str = f"{mean_steps:.1f}" if mean_steps is not None else "N/A"
        print(
            f"[Task {tid} | {cfg['short_name']}] {task_succ}/{len(ep_indices)} "
            f"({rate * 100:.1f}%) | avg_steps={ms_str}"
        )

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
        "failure_counts": failure_counts,
        "elapsed_sec": elapsed,
        "tasks": task_summaries,
    }
    out_json = os.path.join(args.out_dir, "summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\n=== OVERALL ({args.policy}, split={args.split}, strip_privileged={args.strip_privileged}): "
        f"{total_succ}/{total_eps} ({overall_rate * 100:.2f}%) in {elapsed:.1f}s ==="
    )
    if failure_counts:
        print("Failure breakdown:")
        for k, v in sorted(failure_counts.items(), key=lambda kv: -kv[1]):
            print(f"  {v:3d}x  {k}")
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--policy", type=str, required=True)
    p.add_argument("--task_ids", type=str, default="")
    p.add_argument("--split", type=str, default="dev", choices=["dev", "test", "all"])
    p.add_argument("--num_trials", type=int, default=0)
    p.add_argument("--strip_privileged", action="store_true")
    p.add_argument("--use_depth", action="store_true")
    p.add_argument("--save_videos", action="store_true")
    p.add_argument("--max_succ_videos", type=int, default=2)
    p.add_argument("--max_fail_videos", type=int, default=4)
    p.add_argument("--out_dir", type=str, required=True)
    return p.parse_args()


if __name__ == "__main__":
    run_eval(parse_args())
