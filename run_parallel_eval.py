"""Parallel multi-worker runner for full 10x50=500 LIBERO evaluation."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default="policies.stage2_rgbd_spatial_v3")
    parser.add_argument("--task_suite", default="libero_spatial")
    parser.add_argument("--split", default="all")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=5)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    vid_dst = os.path.join(args.out_dir, "videos")
    os.makedirs(vid_dst, exist_ok=True)

    # Partition 10 tasks across num_workers shards
    shards: List[List[int]] = [[] for _ in range(args.num_workers)]
    for tid in range(10):
        shards[tid % args.num_workers].append(tid)

    t0 = time.time()
    procs = []
    shard_dirs = []
    python_bin = sys.executable
    harness = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_harness.py")

    for wi, tids in enumerate(shards):
        if not tids:
            continue
        sdir = os.path.join(args.out_dir, f"_shard_{wi}")
        shard_dirs.append(sdir)
        cmd = [
            python_bin,
            harness,
            "--policy",
            args.policy,
            "--task_suite",
            args.task_suite,
            "--task_ids",
            ",".join(str(x) for x in tids),
            "--split",
            args.split,
            "--resolution",
            str(args.resolution),
            "--camera_depths",
            "--strip_privileged",
            "--save_videos",
            "--out_dir",
            sdir,
        ]
        log_f = open(os.path.join(args.out_dir, f"_shard_{wi}.log"), "w")
        p = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
        procs.append((wi, tids, p, log_f, sdir))
        print(f"Launched worker {wi} for tasks {tids} (pid={p.pid})", flush=True)

    # Wait for all workers
    for wi, tids, p, log_f, sdir in procs:
        rc = p.wait()
        log_f.close()
        if rc != 0:
            raise RuntimeError(f"Worker {wi} (tasks {tids}) failed with code {rc}")
        with open(os.path.join(sdir, "summary.json")) as f:
            sd = json.load(f)
        for t in sd["tasks"]:
            print(
                f"[Done Task {t['task_id']:02d}] {t['success']}/{t['trials']} ({t['rate_pct']:5.1f}%) "
                f"| avg_steps={t['avg_succ_steps']:5.1f} | {t['language']}",
                flush=True,
            )

    # Merge summaries
    all_tasks: List[Dict[str, Any]] = []
    failure_counts: Dict[str, int] = {}
    policy_meta: Dict[str, Any] = {}
    for sdir in shard_dirs:
        with open(os.path.join(sdir, "summary.json")) as f:
            sd = json.load(f)
        policy_meta = sd.get("policy_meta", policy_meta)
        all_tasks.extend(sd["tasks"])
        for k, v in sd.get("failure_counts", {}).items():
            failure_counts[k] = failure_counts.get(k, 0) + v
        svid = os.path.join(sdir, "videos")
        if os.path.isdir(svid):
            for fn in os.listdir(svid):
                shutil.copy2(os.path.join(svid, fn), os.path.join(vid_dst, fn))

    all_tasks.sort(key=lambda t: t["task_id"])
    total_succ = sum(t["success"] for t in all_tasks)
    total_trials = sum(t["trials"] for t in all_tasks)
    dev_succ = sum(sum(1 for e in t["episodes"] if e["init_idx"] < 25 and e["success"]) for t in all_tasks)
    dev_trials = sum(sum(1 for e in t["episodes"] if e["init_idx"] < 25) for t in all_tasks)
    test_succ = sum(sum(1 for e in t["episodes"] if e["init_idx"] >= 25 and e["success"]) for t in all_tasks)
    test_trials = sum(sum(1 for e in t["episodes"] if e["init_idx"] >= 25) for t in all_tasks)

    succ_steps = [e["steps"] for t in all_tasks for e in t["episodes"] if e["success"]]
    avg_steps = sum(succ_steps) / max(1, len(succ_steps))
    elapsed = time.time() - t0

    merged = {
        "policy_module": args.policy,
        "policy_meta": policy_meta,
        "task_suite": args.task_suite,
        "split": args.split,
        "overall_success": total_succ,
        "overall_trials": total_trials,
        "overall_rate_pct": round(100.0 * total_succ / max(1, total_trials), 2),
        "dev_success": dev_succ,
        "dev_trials": dev_trials,
        "dev_rate_pct": round(100.0 * dev_succ / max(1, dev_trials), 2),
        "test_success": test_succ,
        "test_trials": test_trials,
        "test_rate_pct": round(100.0 * test_succ / max(1, test_trials), 2),
        "overall_avg_succ_steps": round(avg_steps, 1),
        "elapsed_sec": round(elapsed, 1),
        "failure_counts": failure_counts,
        "tasks": all_tasks,
    }

    summary_path = os.path.join(args.out_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(merged, f, indent=2)

    print("=" * 76, flush=True)
    for t in all_tasks:
        d_s = sum(1 for e in t["episodes"] if e["init_idx"] < 25 and e["success"])
        te_s = sum(1 for e in t["episodes"] if e["init_idx"] >= 25 and e["success"])
        print(
            f"Task {t['task_id']:02d}: {t['success']:2d}/{t['trials']} ({t['rate_pct']:5.1f}%) "
            f"[dev={d_s:2d}/25, test={te_s:2d}/25] | avg_steps={t['avg_succ_steps']:5.1f}",
            flush=True,
        )
    print("=" * 76, flush=True)
    print(
        f"OVERALL 500-EP ({args.policy}, NON-PRIVILEGED RGB-D): "
        f"{total_succ}/{total_trials} ({merged['overall_rate_pct']:.2f}%) "
        f"[dev={dev_succ}/{dev_trials} ({merged['dev_rate_pct']:.2f}%), "
        f"test={test_succ}/{test_trials} ({merged['test_rate_pct']:.2f}%)] "
        f"| avg_steps={avg_steps:.1f} | {elapsed:.1f}s",
        flush=True,
    )
    print(f"Saved merged summary to: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
