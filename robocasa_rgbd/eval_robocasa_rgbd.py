"""Pure-vision RGB-D Evaluation Harness for RoboCasa365 (PandaOmron 12-DOF mobile manipulator).

STRICT REAL-WORLD NON-PRIVILEGED MODE:
- Uses native `mujoco.Renderer` on built-in robot cameras (`robot0_agentview_center`,
  `robot0_agentview_left`, `robot0_agentview_right`, `robot0_eye_in_hand`).
- Passes ONLY:
  - `cameras`: dict of RGB (uint8), metric Depth (float32), calibrated `K`, `cam2world` (OpenCV frame)
  - `eef_pos`: robot0_eef_pos (3,)
  - `eef_quat`: robot0_eef_quat (4,)
  - `base_pos`: robot0_base_pos (3,)
  - `base_quat`: robot0_base_quat (4,)
  - `gripper_qpos`: robot0_gripper_qpos
  - `lang`: natural language instruction from `env.get_ep_meta()["lang"]`
- ZERO object coordinates, ZERO fixture coordinates, ZERO segmentation masks, ZERO neural networks.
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


def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    os.makedirs(args.out_dir, exist_ok=True)
    video_dir = os.path.join(args.out_dir, "videos")
    if args.save_videos:
        os.makedirs(video_dir, exist_ok=True)

    mod = importlib.import_module(args.policy)
    policy_cls = getattr(mod, "Policy")
    policy_meta = getattr(mod, "POLICY_META", {})

    cam_names = [c.strip() for c in args.cameras.split(",") if c.strip()]
    task_names = [t.strip() for t in args.tasks.split(",") if t.strip()]

    total_eps = 0
    total_succ = 0
    task_summaries: List[Dict[str, Any]] = []
    t_start = time.time()

    for tname in task_names:
        env = robosuite.make(
            tname,
            robots="PandaOmron",
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            horizon=args.max_steps,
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
            rec = args.save_videos and saved_v < 2

            if renderer is not None:
                renderer.close()
            renderer = mujoco.Renderer(env.sim.model._model, height=args.height, width=args.width)
            pobs = render_rgbd_obs(renderer, env, raw_obs, cam_names, lang, args.height, args.width)

            ok = False
            st_taken = 0
            for step in range(args.max_steps):
                if step > 0 and step % args.render_every == 0:
                    pobs = render_rgbd_obs(renderer, env, raw_obs, cam_names, lang, args.height, args.width)
                else:
                    pobs["eef_pos"] = np.asarray(raw_obs["robot0_eef_pos"], dtype=np.float64).copy()
                    pobs["eef_quat"] = np.asarray(raw_obs["robot0_eef_quat"], dtype=np.float64).copy()
                    pobs["base_pos"] = np.asarray(raw_obs.get("robot0_base_pos", np.zeros(3)), dtype=np.float64).copy()
                    pobs["base_quat"] = np.asarray(raw_obs.get("robot0_base_quat", np.array([0, 0, 0, 1])), dtype=np.float64).copy()
                    pobs["gripper_qpos"] = np.asarray(raw_obs["robot0_gripper_qpos"], dtype=np.float64).copy()
                if rec and step % 4 == 0:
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

        renderer.close()
        env.close()
        rate = t_succ / max(args.num_trials, 1)
        ms = float(np.mean(t_steps)) if t_steps else None
        task_summaries.append(
            {
                "task": tname,
                "num_episodes": args.num_trials,
                "successes": t_succ,
                "success_rate": rate,
                "mean_success_steps": ms,
                "episodes": t_eps,
            }
        )
        print(
            f"[RoboCasa365 {tname:24s}] {t_succ:3d}/{args.num_trials:3d} ({rate * 100:5.1f}%) | "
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
        "total_episodes": total_eps,
        "total_successes": total_succ,
        "overall_success_rate": overall_rate,
        "elapsed_sec": elapsed,
        "tasks": task_summaries,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"\n=== OVERALL RoboCasa365 Pure RGB-D ({args.policy}): "
        f"{total_succ}/{total_eps} ({overall_rate * 100:.2f}%) in {elapsed:.1f}s ===",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", type=str, required=True)
    p.add_argument("--tasks", type=str, default="OpenDrawer,CloseDrawer,OpenCabinet,CloseCabinet,TurnOnStove")
    p.add_argument("--cameras", type=str, default="robot0_agentview_center,robot0_eye_in_hand")
    p.add_argument("--height", type=int, default=160)
    p.add_argument("--width", type=int, default=200)
    p.add_argument("--render_every", type=int, default=8)
    p.add_argument("--num_trials", type=int, default=5)
    p.add_argument("--max_steps", type=int, default=220)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_videos", action="store_true")
    p.add_argument("--out_dir", type=str, required=True)
    run_eval(p.parse_args())
