"""Evaluation harness for Heuristic Learning policies on LIBERO.

Strictly enforces experimental constraints:
- Never modifies object coordinates or physics.
- Never modifies environment success conditions.
- Calls policy solely via `action = policy(obs, step)`.
- Supports dev/test init-state splitting to avoid overfitting.
- Records per-iteration metrics, failure diagnostics, and rollout videos.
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
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

BDDL_ROOT = get_libero_path("bddl_files")
DUMMY_ACTION = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)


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


def diagnose_failure(
    obs: Dict[str, Any],
    init_bowl_pos: np.ndarray,
    max_bowl_z: float,
    policy: Any,
) -> str:
    stage = getattr(policy, "stage", "unknown")
    bowl_pos = obs.get("akita_black_bowl_1_pos")
    plate_pos = obs.get("plate_1_pos")
    if bowl_pos is None or plate_pos is None:
        return f"timeout_at_{stage}"

    lifted = (max_bowl_z - float(init_bowl_pos[2])) > 0.04
    xy_dist = float(np.linalg.norm(bowl_pos[:2] - plate_pos[:2]))
    z_diff = float(bowl_pos[2] - plate_pos[2])

    if not lifted:
        return f"grasp_failed_at_{stage}"
    if xy_dist > 0.08:
        return f"dropped_or_missed_transport_at_{stage}(xy={xy_dist:.3f})"
    return f"place_unsettled_at_{stage}(xy={xy_dist:.3f},dz={z_diff:.3f})"


def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    os.makedirs(args.out_dir, exist_ok=True)
    video_dir = os.path.join(args.out_dir, "videos")
    if args.save_videos:
        os.makedirs(video_dir, exist_ok=True)

    mod = importlib.import_module(args.policy)
    policy_cls = getattr(mod, "Policy")
    policy_meta = getattr(mod, "POLICY_META", {})

    suite = benchmark.get_benchmark_dict()[args.task_suite]()
    if args.task_ids:
        task_ids = [int(x.strip()) for x in args.task_ids.split(",") if x.strip()]
    else:
        task_ids = list(range(suite.n_tasks))

    total_eps = 0
    total_succ = 0
    all_succ_steps: List[int] = []
    failure_counts: Dict[str, int] = {}
    task_summaries: List[Dict[str, Any]] = []
    t_start = time.time()

    for task_id in task_ids:
        task = suite.get_task(task_id)
        init_states = suite.get_task_init_states(task_id)
        ep_indices = get_split_indices(len(init_states), args.split, args.num_trials)
        bddl_path = os.path.join(BDDL_ROOT, task.problem_folder, task.bddl_file)

        env = OffScreenRenderEnv(
            bddl_file_name=bddl_path,
            camera_heights=args.resolution,
            camera_widths=args.resolution,
            camera_depths=args.camera_depths,
        )
        env.seed(args.seed)

        task_succ = 0
        task_succ_steps: List[int] = []
        task_episodes: List[Dict[str, Any]] = []
        saved_succ_vid = 0
        saved_fail_vid = 0

        for idx_pos, init_idx in enumerate(ep_indices):
            env.reset()
            obs = env.set_init_state(init_states[init_idx])

            # Let objects settle for num_steps_wait steps with neutral open-gripper action
            for _ in range(args.num_steps_wait):
                obs, _, _, _ = env.step(DUMMY_ACTION)

            policy = policy_cls(task_language=task.language, task_id=task_id)
            init_bowl_pos = obs["akita_black_bowl_1_pos"].copy() if "akita_black_bowl_1_pos" in obs else np.zeros(3)
            max_bowl_z = float(init_bowl_pos[2])

            record_this = args.save_videos and (
                saved_succ_vid < args.max_succ_videos or saved_fail_vid < args.max_fail_videos
            )
            frames: List[np.ndarray] = []

            done = False
            steps_taken = 0
            for step in range(args.max_steps):
                if record_this and (step % args.video_stride == 0):
                    img = obs["agentview_image"][::-1, ::-1].copy()
                    frames.append(img)

                if args.strip_privileged:
                    policy_obs = {
                        k: v
                        for k, v in obs.items()
                        if k.startswith("robot0_") or k.startswith("agentview_")
                    }
                else:
                    policy_obs = obs
                action = policy(policy_obs, step)
                action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
                obs, reward, done, info = env.step(action)
                steps_taken = step + 1

                if "akita_black_bowl_1_pos" in obs:
                    max_bowl_z = max(max_bowl_z, float(obs["akita_black_bowl_1_pos"][2]))

                if done:
                    if record_this:
                        frames.append(obs["agentview_image"][::-1, ::-1].copy())
                    break

            total_eps += 1
            ep_record: Dict[str, Any] = {
                "init_idx": init_idx,
                "success": bool(done),
                "steps": steps_taken,
                "final_stage": getattr(policy, "stage", "unknown"),
                "retries": getattr(policy, "retries", 0),
            }
            if done:
                task_succ += 1
                total_succ += 1
                task_succ_steps.append(steps_taken)
                all_succ_steps.append(steps_taken)
                if args.save_videos and saved_succ_vid < args.max_succ_videos and frames:
                    vp = os.path.join(video_dir, f"task{task_id:02d}_init{init_idx:02d}_succ.mp4")
                    imageio.mimwrite(vp, frames, fps=20)
                    ep_record["video"] = vp
                    saved_succ_vid += 1
            else:
                reason = diagnose_failure(obs, init_bowl_pos, max_bowl_z, policy)
                ep_record["failure_reason"] = reason
                failure_counts[reason] = failure_counts.get(reason, 0) + 1
                if args.save_videos and saved_fail_vid < args.max_fail_videos and frames:
                    vp = os.path.join(video_dir, f"task{task_id:02d}_init{init_idx:02d}_fail.mp4")
                    imageio.mimwrite(vp, frames, fps=20)
                    ep_record["video"] = vp
                    saved_fail_vid += 1

            task_episodes.append(ep_record)

        env.close()
        rate = 100.0 * task_succ / max(1, len(ep_indices))
        avg_steps = float(np.mean(task_succ_steps)) if task_succ_steps else 0.0
        task_summaries.append(
            {
                "task_id": task_id,
                "language": task.language,
                "split": args.split,
                "success": task_succ,
                "trials": len(ep_indices),
                "rate_pct": round(rate, 2),
                "avg_succ_steps": round(avg_steps, 1),
                "episodes": task_episodes,
            }
        )
        print(
            f"[Task {task_id:02d}] {task_succ}/{len(ep_indices)} ({rate:5.1f}%) "
            f"| avg_steps={avg_steps:5.1f} | {task.language}",
            flush=True,
        )

    overall_rate = 100.0 * total_succ / max(1, total_eps)
    overall_avg_steps = float(np.mean(all_succ_steps)) if all_succ_steps else 0.0
    elapsed = time.time() - t_start

    summary = {
        "policy_module": args.policy,
        "policy_meta": policy_meta,
        "task_suite": args.task_suite,
        "split": args.split,
        "task_ids": task_ids,
        "overall_success": total_succ,
        "overall_trials": total_eps,
        "overall_rate_pct": round(overall_rate, 2),
        "overall_avg_succ_steps": round(overall_avg_steps, 1),
        "elapsed_sec": round(elapsed, 1),
        "failure_counts": failure_counts,
        "tasks": task_summaries,
    }

    summary_path = os.path.join(args.out_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("=" * 72, flush=True)
    print(
        f"OVERALL ({args.policy}, split={args.split}): "
        f"{total_succ}/{total_eps} ({overall_rate:.2f}%) | avg_steps={overall_avg_steps:.1f} | {elapsed:.1f}s",
        flush=True,
    )
    if failure_counts:
        print("Failure breakdown:", json.dumps(failure_counts, indent=2), flush=True)
    print(f"Saved summary to: {summary_path}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", required=True, help="Importable policy module, e.g. policies.stage1_privileged_v1")
    parser.add_argument("--task_suite", default="libero_spatial")
    parser.add_argument("--task_ids", default="0", help="Comma-separated task IDs, empty for all")
    parser.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    parser.add_argument("--num_trials", type=int, default=0, help="Cap trials per task (0 = all in split)")
    parser.add_argument("--max_steps", type=int, default=300)
    parser.add_argument("--num_steps_wait", type=int, default=10)
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--camera_depths", action="store_true")
    parser.add_argument("--strip_privileged", action="store_true", help="Strip all simulator object poses from obs")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--save_videos", action="store_true")
    parser.add_argument("--max_succ_videos", type=int, default=1)
    parser.add_argument("--max_fail_videos", type=int, default=2)
    parser.add_argument("--video_stride", type=int, default=2)
    args = parser.parse_args()
    run_eval(args)


if __name__ == "__main__":
    main()
