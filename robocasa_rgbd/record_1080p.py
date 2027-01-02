"""Record clean photorealistic 1080p (1920x1080) pure RGB-D rollout videos for RoboCasa365.

Uses a 2-pass single-renderer pipeline:
  Pass 1: Run pure RGB-D policy (160x200) and record the exact action sequence.
  Pass 2: Close obs renderer, open a single clean 1920x1080 renderer with
          visual-only geomgroup=[0, 1, 0, 0, 0, 0] (hiding collision/debug geoms
          that otherwise cause z-fighting & flickering) and replay deterministically.
"""

from __future__ import annotations

import argparse
import importlib
import os
from typing import List

import imageio
import mujoco
import numpy as np
import robocasa  # noqa: F401
import robosuite

from eval_leaderboard import _official_horizon, render_rgbd_obs


def _make_env(task_name: str, seed: int):
    return robosuite.make(
        env_name=task_name,
        robots="PandaOmron",
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        control_freq=20,
        ignore_done=True,
        seed=seed,
    )


def record_task(
    task_name: str,
    policy_mod: str,
    seed: int,
    out_mp4: str,
    video_cam: str = "robot0_agentview_left",
    fps: int = 20,
    vid_every: int = 1,
    width: int = 1920,
    height: int = 1080,
) -> bool:
    mod = importlib.import_module(policy_mod)
    policy_cls = getattr(mod, "Policy")
    cams = ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"]
    horizon = _official_horizon(task_name, 600)

    # Pass 1: Run pure RGB-D policy and record exact actions
    env = _make_env(task_name, seed)
    raw_obs = env.reset()
    lang = env.get_ep_meta().get("lang", "")
    obs_renderer = mujoco.Renderer(env.sim.model._model, height=160, width=200)
    policy = policy_cls(task_name=task_name, lang=lang)

    actions: List[np.ndarray] = []
    ok = False
    try:
        for step in range(horizon):
            obs = render_rgbd_obs(obs_renderer, env, raw_obs, cams, lang, 160, 200)
            act = policy(obs, step)
            actions.append(act.copy())
            raw_obs, _, _, _ = env.step(act)
            if env._check_success():
                ok = True
                break
    finally:
        obs_renderer.close()
        env.close()

    # Pass 2: Replay with a single clean 1080p visual-only renderer
    env = _make_env(task_name, seed)
    env.reset()
    m = env.sim.model._model
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), width)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), height)

    scene_opt = mujoco.MjvOption()
    scene_opt.geomgroup[:] = [0, 1, 0, 0, 0, 0]  # Visual geoms ONLY (no collision/debug z-fighting)
    scene_opt.sitegroup[:] = [0, 0, 0, 0, 0, 0]  # Hide debug sites

    hd_renderer = mujoco.Renderer(m, height=height, width=width)
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    writer = imageio.get_writer(
        out_mp4,
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=1,
    )

    try:
        for step, act in enumerate(actions):
            if step % vid_every == 0:
                hd_renderer.update_scene(env.sim.data._data, camera=video_cam, scene_option=scene_opt)
                writer.append_data(hd_renderer.render())
            env.step(act)
        # Hold final frame for 0.75s (15 frames)
        for _ in range(15):
            hd_renderer.update_scene(env.sim.data._data, camera=video_cam, scene_option=scene_opt)
            writer.append_data(hd_renderer.render())
    finally:
        writer.close()
        hd_renderer.close()
        env.close()

    print(f"[1080p-clean] {task_name} seed={seed} ok={ok} steps={len(actions)} -> {out_mp4}", flush=True)
    return ok


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=str, required=True)
    p.add_argument("--policy", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--cam", type=str, default="robot0_agentview_left")
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--vid_every", type=int, default=1)
    args = p.parse_args()
    record_task(args.task, args.policy, args.seed, args.out, args.cam, args.fps, args.vid_every)
