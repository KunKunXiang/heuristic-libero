"""Pure-vision RGB-D Evaluation Harness for Meta-World MT10.

STRICT REAL-WORLD NON-PRIVILEGED MODE (`--strip_privileged`):
- COMPLETELY STRIPS `obs[4:39]` (ALL object coordinates, ALL goal coordinates, ALL velocities).
- Passes ONLY:
  - `cameras`: dict of calibrated MuJoCo cameras (`topview`, `corner3`), each with:
      - `rgb`: uint8 (H, W, 3)
      - `depth`: float32 (H, W) in metric meters
      - `K`: 3x3 pinhole intrinsic matrix (OpenCV convention)
      - `cam2world`: 4x4 camera-to-world transform (OpenCV convention: +X right, +Y down, +Z forward)
  - `tcp_pos`: float64 (3,) robot end-effector XYZ proprioception (`obs[0:3]`)
  - `grip_open`: float robot gripper opening proprioception (`obs[3]`)
  - `env_name`: task identifier string
- ZERO object coordinates, ZERO goal coordinates, ZERO segmentation masks.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import time
from typing import Any, Dict, List

import imageio
import metaworld
import mujoco
import numpy as np


def _get_camera_params(model: mujoco.MjModel, data: mujoco.MjData, cam_name: str, height: int, width: int) -> Dict[str, np.ndarray]:
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    fovy_rad = np.deg2rad(float(model.cam_fovy[cam_id]))
    fy = (height * 0.5) / np.tan(fovy_rad * 0.5)
    fx = fy
    cx, cy = width * 0.5, height * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    cam_pos = np.asarray(data.cam_xpos[cam_id], dtype=np.float64).copy()
    R_mj = np.asarray(data.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3).copy()
    # MuJoCo camera frame: +X right, +Y up, -Z forward.
    # Convert to OpenCV camera frame: +X right, +Y down, +Z forward.
    R_cv = R_mj @ np.diag([1.0, -1.0, -1.0])
    cam2world = np.eye(4, dtype=np.float64)
    cam2world[:3, :3] = R_cv
    cam2world[:3, 3] = cam_pos
    return {"K": K, "cam2world": cam2world}


def render_rgbd_obs(
    renderer: mujoco.Renderer,
    env: Any,
    raw_obs: np.ndarray,
    env_name: str,
    cam_names: List[str],
    height: int,
    width: int,
) -> Dict[str, Any]:
    u = env.unwrapped
    cams: Dict[str, Dict[str, np.ndarray]] = {}
    for cn in cam_names:
        renderer.update_scene(u.data, camera=cn)
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        depth = renderer.render().copy().astype(np.float32)
        renderer.disable_depth_rendering()
        params = _get_camera_params(u.model, u.data, cn, height, width)
        cams[cn] = {
            "rgb": rgb,
            "depth": depth,
            "K": params["K"],
            "cam2world": params["cam2world"],
        }
    return {
        "cameras": cams,
        "tcp_pos": np.asarray(raw_obs[0:3], dtype=np.float64).copy(),
        "grip_open": float(raw_obs[3]),
        "env_name": env_name,
    }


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
    video_dir = os.path.join(args.out_dir, "videos")
    if args.save_videos:
        os.makedirs(video_dir, exist_ok=True)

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

    cam_names = [c.strip() for c in args.cameras.split(",") if c.strip()]
    total_eps = 0
    total_succ = 0
    all_succ_steps: List[int] = []
    task_summaries: List[Dict[str, Any]] = []
    t_start = time.time()

    for env_name in env_names:
        cls = mt10.train_classes[env_name]
        env = cls()
        u = env.unwrapped
        renderer = mujoco.Renderer(u.model, height=args.height, width=args.width)
        tasks = [t for t in mt10.train_tasks if t.env_name == env_name]
        ep_indices = get_split_indices(len(tasks), args.split, args.num_trials)

        task_succ = 0
        task_steps: List[int] = []
        task_eps: List[Dict[str, Any]] = []
        saved_v = 0

        for tidx in ep_indices:
            env.set_task(tasks[tidx])
            raw_obs, _ = env.reset()
            policy = policy_cls(env_name=env_name)
            frames: List[np.ndarray] = []
            rec = args.save_videos and saved_v < 2

            success = False
            steps_taken = 0
            # Render at step 0 and every render_every steps for speed (real cameras run continuously)
            pobs = render_rgbd_obs(renderer, env, raw_obs, env_name, cam_names, args.height, args.width)
            for step in range(args.max_steps):
                if step > 0 and step % args.render_every == 0:
                    pobs = render_rgbd_obs(renderer, env, raw_obs, env_name, cam_names, args.height, args.width)
                else:
                    pobs["tcp_pos"] = np.asarray(raw_obs[0:3], dtype=np.float64).copy()
                    pobs["grip_open"] = float(raw_obs[3])

                if rec and step % 4 == 0:
                    frames.append(pobs["cameras"][cam_names[0]]["rgb"].copy())

                act = np.asarray(policy(pobs, step), dtype=np.float32)
                act = np.clip(act, env.action_space.low, env.action_space.high)
                raw_obs, _, term, trunc, info = env.step(act)
                steps_taken = step + 1
                if info.get("success", 0.0) >= 1.0:
                    success = True
                    break
                if term or trunc:
                    break

            total_eps += 1
            if success:
                total_succ += 1
                task_succ += 1
                task_steps.append(steps_taken)
                all_succ_steps.append(steps_taken)

            task_eps.append(
                {
                    "env_name": env_name,
                    "task_idx": tidx,
                    "success": success,
                    "steps": steps_taken,
                    "final_stage": getattr(policy, "stage", "unknown"),
                }
            )
            if rec and frames:
                tag = "succ" if success else "fail"
                imageio.mimsave(os.path.join(video_dir, f"{env_name}_t{tidx:02d}_{tag}.mp4"), frames, fps=10)
                saved_v += 1

        renderer.close()
        env.close()
        rate = task_succ / max(len(ep_indices), 1)
        ms = float(np.mean(task_steps)) if task_steps else None
        task_summaries.append(
            {
                "env_name": env_name,
                "num_episodes": len(ep_indices),
                "successes": task_succ,
                "success_rate": rate,
                "mean_success_steps": ms,
                "episodes": task_eps,
            }
        )
        print(
            f"[{env_name:24s}] {task_succ:2d}/{len(ep_indices):2d} ({rate * 100:5.1f}%) | "
            f"avg_steps={f'{ms:.1f}' if ms else 'N/A'}",
            flush=True,
        )

    elapsed = time.time() - t_start
    overall_rate = total_succ / max(total_eps, 1)
    summary = {
        "policy": args.policy,
        "policy_meta": policy_meta,
        "mode": "pure_rgbd_strip_privileged",
        "cameras": cam_names,
        "split": args.split,
        "seed": args.seed,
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
        f"\n=== OVERALL Meta-World Pure RGB-D ({args.policy}, split={args.split}): "
        f"{total_succ}/{total_eps} ({overall_rate * 100:.2f}%) in {elapsed:.1f}s ===",
        flush=True,
    )
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--policy", type=str, required=True)
    p.add_argument("--tasks", type=str, default="")
    p.add_argument("--cameras", type=str, default="topview,corner3")
    p.add_argument("--height", type=int, default=240)
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--render_every", type=int, default=5)
    p.add_argument("--split", type=str, default="dev", choices=["dev", "test", "all"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_steps", type=int, default=400)
    p.add_argument("--num_trials", type=int, default=0)
    p.add_argument("--save_videos", action="store_true")
    p.add_argument("--out_dir", type=str, required=True)
    return p.parse_args()


if __name__ == "__main__":
    run_eval(parse_args())
