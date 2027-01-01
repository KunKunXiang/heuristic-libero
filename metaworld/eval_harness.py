"""Evaluation harness for Heuristic Learning policies on Meta-World MT10.

Follows official Meta-World MT10 benchmark protocol (seed=42):
- 10 canonical manipulation tasks × 50 task variations = 500 episodes total.
- Strict split: dev = task indices 0..24 (250 eps), test = task indices 25..49 (250 eps).
- Policy receives ONLY the standard 39-dim Meta-World observation `obs` (no env internals).
- Never modifies physics, object poses, or success predicates.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import time
from typing import Any, Dict, List

import metaworld
import numpy as np


def get_split_indices(n_total: int, split: str, max_trials: int = 0) -> List[int]:
    half = n_total // 2
    if split == "dev":
        idxs = list(range(0, half))
    elif split == "test":
        idxs = list(range(half, n_total))
    elif split == "all":
        idxs = list(range(0, n_total))
    else:
        raise ValueError(f"Unknown split: {split}")
    if max_trials > 0:
        idxs = idxs[:max_trials]
    return idxs


def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    os.makedirs(args.out_dir, exist_ok=True)

    mod = importlib.import_module(args.policy)
    policy_cls = getattr(mod, "Policy")
    policy_meta = getattr(mod, "POLICY_META", {})

    mt10 = metaworld.MT10(seed=args.seed)
    all_env_names = list(mt10.train_classes.keys())
    if args.tasks:
        wanted = {x.strip() for x in args.tasks.split(",") if x.strip()}
        env_names = [n for n in all_env_names if n in wanted]
    else:
        env_names = all_env_names

    total_eps = 0
    total_succ = 0
    all_succ_steps: List[int] = []
    task_summaries: List[Dict[str, Any]] = []
    t_start = time.time()

    for env_name in env_names:
        cls = mt10.train_classes[env_name]
        env = cls()
        tasks = [t for t in mt10.train_tasks if t.env_name == env_name]
        ep_indices = get_split_indices(len(tasks), args.split, args.num_trials)

        task_succ = 0
        task_succ_steps: List[int] = []
        task_episodes: List[Dict[str, Any]] = []

        for tidx in ep_indices:
            env.set_task(tasks[tidx])
            obs, _ = env.reset()
            policy = policy_cls(env_name=env_name)

            success = False
            steps_taken = 0
            for step in range(args.max_steps):
                act = np.asarray(policy(obs, step), dtype=np.float32)
                act = np.clip(act, env.action_space.low, env.action_space.high)
                obs, reward, terminated, truncated, info = env.step(act)
                steps_taken = step + 1
                if info.get("success", 0.0) >= 1.0:
                    success = True
                    break
                if terminated or truncated:
                    break

            total_eps += 1
            if success:
                total_succ += 1
                task_succ += 1
                task_succ_steps.append(steps_taken)
                all_succ_steps.append(steps_taken)

            task_episodes.append(
                {
                    "env_name": env_name,
                    "task_idx": tidx,
                    "success": success,
                    "steps": steps_taken,
                    "final_stage": getattr(policy, "stage", "unknown"),
                }
            )

        env.close()
        rate = task_succ / max(len(ep_indices), 1)
        mean_steps = float(np.mean(task_succ_steps)) if task_succ_steps else None
        task_summaries.append(
            {
                "env_name": env_name,
                "num_episodes": len(ep_indices),
                "successes": task_succ,
                "success_rate": rate,
                "mean_success_steps": mean_steps,
                "episodes": task_episodes,
            }
        )
        ms_str = f"{mean_steps:.1f}" if mean_steps is not None else "N/A"
        print(f"[{env_name:24s}] {task_succ:2d}/{len(ep_indices):2d} ({rate * 100:5.1f}%) | avg_steps={ms_str}")

    elapsed = time.time() - t_start
    overall_rate = total_succ / max(total_eps, 1)
    summary = {
        "policy": args.policy,
        "policy_meta": policy_meta,
        "seed": args.seed,
        "split": args.split,
        "max_steps": args.max_steps,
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
        f"\n=== OVERALL ({args.policy}, split={args.split}): "
        f"{total_succ}/{total_eps} ({overall_rate * 100:.2f}%) in {elapsed:.1f}s ==="
    )
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--policy", type=str, required=True)
    p.add_argument("--tasks", type=str, default="")
    p.add_argument("--split", type=str, default="dev", choices=["dev", "test", "all"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--num_trials", type=int, default=0)
    p.add_argument("--out_dir", type=str, required=True)
    return p.parse_args()


if __name__ == "__main__":
    run_eval(parse_args())
