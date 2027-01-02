"""Official RoboCasa365 Leaderboard Pure RGB-D Evaluation Harness.

Strictly follows the RoboCasa365 Multi-Task Leaderboard specification:
- Task splits & official v1.0.1 horizons loaded directly from
  `robocasa.utils.dataset_registry.TARGET_TASKS` (`atomic_seen`: 18 tasks,
  `composite_seen`: 16 tasks, `composite_unseen`: 16 tasks).
- Official camera set: `robot0_agentview_left`, `robot0_agentview_right`,
  `robot0_eye_in_hand` (RGB + metric depth + calibrated K/cam2world).
- Official proprioception: `eef_pos`, `eef_quat`, `base_pos`, `base_quat`,
  `gripper_qpos`, plus natural language `lang`.
- STRICT ZERO-PRIVILEGED MODE: NEVER passes object/fixture coordinates,
  bounding boxes, or simulation segmentation masks to any policy.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import time
from typing import Any, Dict, List

import imageio
import mujoco
import numpy as np
import robocasa  # noqa: F401
import robocasa.utils.dataset_registry as dr
import robosuite


def _get_cam_params(model: mujoco.MjModel, data: mujoco.MjData, cam_name: str, H: int, W: int) -> Dict[str, np.ndarray]:
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    fovy = np.deg2rad(float(model.cam_fovy[cid]))
    fy = (H * 0.5) / np.tan(fovy * 0.5)
    K = np.array([[fy, 0.0, W * 0.5], [0.0, fy, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    pos = np.asarray(data.cam_xpos[cid], dtype=np.float64).copy()
    R_mj = np.asarray(data.cam_xmat[cid], dtype=np.float64).reshape(3, 3).copy()
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = R_mj @ np.diag([1.0, -1.0, -1.0])
    c2w[:3, 3] = pos
    return {"K": K, "cam2world": c2w}


def render_rgbd_obs(
    renderer: mujoco.Renderer,
    env: Any,
    raw_obs: Dict[str, Any],
    cam_names: List[str],
    lang: str,
    H: int,
    W: int,
) -> Dict[str, Any]:
    m = env.sim.model._model
    d = env.sim.data._data
    cams: Dict[str, Dict[str, np.ndarray]] = {}
    for cn in cam_names:
        renderer.update_scene(d, camera=cn)
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        depth = renderer.render().copy().astype(np.float32)
        renderer.disable_depth_rendering()
        p = _get_cam_params(m, d, cn, H, W)
        cams[cn] = {"rgb": rgb, "depth": depth, "K": p["K"], "cam2world": p["cam2world"]}
    return {
        "cameras": cams,
        "eef_pos": np.asarray(raw_obs["robot0_eef_pos"], dtype=np.float64).copy(),
        "eef_quat": np.asarray(raw_obs["robot0_eef_quat"], dtype=np.float64).copy(),
        "base_pos": np.asarray(raw_obs.get("robot0_base_pos", np.zeros(3)), dtype=np.float64).copy(),
        "base_quat": np.asarray(raw_obs.get("robot0_base_quat", np.array([0, 0, 0, 1])), dtype=np.float64).copy(),
        "gripper_qpos": np.asarray(raw_obs["robot0_gripper_qpos"], dtype=np.float64).copy(),
        "lang": lang,
    }


def _official_horizon(task_name: str, fallback: int) -> int:
    cfg = dr.ATOMIC_TASK_DATASETS.get(task_name) or dr.COMPOSITE_TASK_DATASETS.get(task_name) or {}
    return int(cfg.get("horizon", fallback))


def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    os.makedirs(args.out_dir, exist_ok=True)
    video_dir = os.path.join(args.out_dir, "videos")
    if args.save_videos:
        os.makedirs(video_dir, exist_ok=True)

    mod = importlib.import_module(args.policy)
    policy_cls = getattr(mod, "Policy")
    policy_meta = getattr(mod, "POLICY_META", {})

    cam_names = [c.strip() for c in args.cameras.split(",") if c.strip()]
    if args.tasks:
        task_names = [t.strip() for t in args.tasks.split(",") if t.strip()]
    else:
        task_names = list(dr.TARGET_TASKS[args.split])

    total_eps = 0
    total_succ = 0
    task_summaries: List[Dict[str, Any]] = []
    t_start = time.time()

    for tname in task_names:
        horizon = args.max_steps if args.max_steps > 0 else _official_horizon(tname, 600)
        env = robosuite.make(
            tname,
            robots="PandaOmron",
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            horizon=horizon,
            seed=args.seed,
        )
        renderer = None
        t_succ = 0
        t_steps: List[int] = []
        t_eps: List[Dict[str, Any]] = []
        saved_v = 0

        for idx in range(args.num_trials):
            np.random.seed(args.seed + idx)
            for _retry in range(10):
                try:
                    raw_obs = env.reset()
                    break
                except ValueError:
                    np.random.seed(args.seed + idx + 10000 + _retry * 97)
            lang = str(env.get_ep_meta().get("lang", ""))
            policy = policy_cls(task_name=tname, lang=lang)
            frames: List[np.ndarray] = []
            rec = args.save_videos and saved_v < 1

            if renderer is not None:
                renderer.close()
            renderer = mujoco.Renderer(env.sim.model._model, height=args.height, width=args.width)
            pobs = render_rgbd_obs(renderer, env, raw_obs, cam_names, lang, args.height, args.width)

            ok = False
            st_taken = 0
            for step in range(horizon):
                if step > 0 and step % args.render_every == 0:
                    pobs = render_rgbd_obs(renderer, env, raw_obs, cam_names, lang, args.height, args.width)
                else:
                    pobs["eef_pos"] = np.asarray(raw_obs["robot0_eef_pos"], dtype=np.float64).copy()
                    pobs["eef_quat"] = np.asarray(raw_obs["robot0_eef_quat"], dtype=np.float64).copy()
                    pobs["base_pos"] = np.asarray(raw_obs.get("robot0_base_pos", np.zeros(3)), dtype=np.float64).copy()
                    pobs["base_quat"] = np.asarray(raw_obs.get("robot0_base_quat", np.array([0, 0, 0, 1])), dtype=np.float64).copy()
                    pobs["gripper_qpos"] = np.asarray(raw_obs["robot0_gripper_qpos"], dtype=np.float64).copy()
                if rec and step % 6 == 0:
                    frames.append(pobs["cameras"][cam_names[0]]["rgb"].copy())

                act = np.asarray(policy(pobs, step), dtype=np.float32)
                act = np.clip(act, env.action_spec[0], env.action_spec[1])
                raw_obs, _, done, _ = env.step(act)
                st_taken = step + 1
                if env._check_success():
                    ok = True
                    break
                if done:
                    break

            total_eps += 1
            if ok:
                total_succ += 1
                t_succ += 1
                t_steps.append(st_taken)
            t_eps.append(
                {
                    "task": tname,
                    "ep_idx": idx,
                    "lang": lang,
                    "success": ok,
                    "steps": st_taken,
                    "stage": getattr(policy, "stage", "unknown"),
                }
            )
            if rec and frames:
                tag = "succ" if ok else "fail"
                imageio.mimsave(os.path.join(video_dir, f"{tname}_ep{idx:02d}_{tag}.mp4"), frames, fps=10)
                saved_v += 1

        if renderer is not None:
            renderer.close()
        env.close()
        rate = t_succ / max(args.num_trials, 1)
        ms = float(np.mean(t_steps)) if t_steps else None
        task_summaries.append(
            {
                "task": tname,
                "horizon": horizon,
                "num_episodes": args.num_trials,
                "successes": t_succ,
                "success_rate": rate,
                "mean_success_steps": ms,
                "episodes": t_eps,
            }
        )
        print(
            f"[RoboCasa365 {tname:26s}] {t_succ:3d}/{args.num_trials:3d} ({rate * 100:5.1f}%) | "
            f"horizon={horizon:4d} | avg_steps={f'{ms:.1f}' if ms else 'N/A'}",
            flush=True,
        )

    elapsed = time.time() - t_start
    mean_task_sr = float(np.mean([t["success_rate"] for t in task_summaries])) if task_summaries else 0.0
    summary = {
        "policy": args.policy,
        "policy_meta": policy_meta,
        "split": args.split if not args.tasks else "custom",
        "mode": "pure_rgbd_strip_privileged_leaderboard",
        "cameras": cam_names,
        "total_episodes": total_eps,
        "total_successes": total_succ,
        "mean_task_success_rate": mean_task_sr,
        "elapsed_sec": elapsed,
        "tasks": task_summaries,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"\n=== RoboCasa365 Leaderboard ({args.policy}, {len(task_summaries)} tasks): "
        f"Mean Task SR = {mean_task_sr * 100:.2f}% ({total_succ}/{total_eps}) in {elapsed:.1f}s ===",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", type=str, required=True)
    p.add_argument("--split", type=str, default="atomic_seen", choices=["atomic_seen", "composite_seen", "composite_unseen"])
    p.add_argument("--tasks", type=str, default="")
    p.add_argument("--cameras", type=str, default="robot0_agentview_left,robot0_agentview_right,robot0_eye_in_hand")
    p.add_argument("--height", type=int, default=160)
    p.add_argument("--width", type=int, default=200)
    p.add_argument("--render_every", type=int, default=8)
    p.add_argument("--num_trials", type=int, default=20)
    p.add_argument("--max_steps", type=int, default=0, help="0 = use official RoboCasa365 v1.0.1 task horizon")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_videos", action="store_true")
    p.add_argument("--out_dir", type=str, required=True)
    run_eval(p.parse_args())
