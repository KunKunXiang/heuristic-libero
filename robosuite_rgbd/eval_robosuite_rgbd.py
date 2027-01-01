"""Pure-vision RGB-D Evaluation Harness & Policy for robosuite 1.5.2 (Franka Panda).

STRICT REAL-WORLD NON-PRIVILEGED MODE:
- Policy receives ONLY:
  - `agentview_image` (RGB uint8) + metric `agentview_depth` (converted from MuJoCo z-buffer)
  - Calibrated camera intrinsics `K` and extrinsics `cam2world` (from `sim.model` / `sim.data`)
  - Robot EEF proprioception (`robot0_eef_pos`, `robot0_eef_quat`, `robot0_gripper_qpos`)
- ZERO object poses (`cube_pos`, `object-state`, etc. completely stripped).
- ZERO segmentation masks, ZERO neural networks, ZERO runtime LLM calls.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
import robosuite as suite
from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix, get_real_depth_map
from scipy.ndimage import label


def _backproject_world(sim: Any, rgb: np.ndarray, depth_raw: np.ndarray, cam_name: str, H: int, W: int) -> Tuple[np.ndarray, np.ndarray]:
    # robosuite returns images upside-down (OpenGL origin bottom-left)
    rgb_u = rgb[::-1].copy()
    d_raw_u = depth_raw[::-1, :, 0].copy()
    depth_m = get_real_depth_map(sim, d_raw_u[:, :, None])[:, :, 0].astype(np.float64)

    K = np.asarray(get_camera_intrinsic_matrix(sim, cam_name, H, W), dtype=np.float64)
    c2w = np.asarray(get_camera_extrinsic_matrix(sim, cam_name), dtype=np.float64)
    # get_camera_extrinsic_matrix uses OpenCV camera frame (+X right, +Y down, +Z forward)
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    pts_c = np.stack([(uu - K[0, 2]) / K[0, 0] * depth_m, (vv - K[1, 2]) / K[1, 1] * depth_m, depth_m], axis=-1)
    pts_w = pts_c @ c2w[:3, :3].T + c2w[:3, 3]
    return rgb_u.astype(np.float32), pts_w


def _largest_pos(pts: np.ndarray, mask: np.ndarray, min_px: int = 12, stat: str = "center") -> Optional[np.ndarray]:
    lab, n = label(mask)
    if n == 0:
        return None
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    best = int(np.argmax(counts))
    if counts[best] < min_px:
        return None
    p = pts[lab == best]
    if stat == "median":
        return np.median(p, axis=0)
    return 0.5 * (np.percentile(p, 5, axis=0) + np.percentile(p, 95, axis=0))


def _detect_robosuite(env_name: str, rgb: np.ndarray, pts: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    R, G, B = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    X, Y, Z = pts[:, :, 0], pts[:, :, 1], pts[:, :, 2]
    # Table plane auto-estimate (~0.80 m in robosuite)
    tmask = (X > -0.35) & (X < 0.35) & (Y > -0.35) & (Y < 0.35) & (Z > 0.72) & (Z < 0.85)
    table_z = float(np.median(Z[tmask])) if np.any(tmask) else 0.80
    ws = (X > -0.45) & (X < 0.45) & (Y > -0.45) & (Y < 0.45) & (Z > table_z + 0.008) & (Z < table_z + 0.25)

    if env_name == "Lift":
        red = ws & (R > 120) & ((R - G) > 55) & ((R - B) > 55)
        obj = _largest_pos(pts, red, min_px=12)
        if obj is not None:
            obj[2] = table_z + 0.022
        return obj, None

    if env_name == "Stack":
        red = ws & (R > 120) & ((R - G) > 55) & ((R - B) > 55)
        grn = ws & (G > 110) & ((G - R) > 45) & ((G - B) > 45)
        obj_a = _largest_pos(pts, red, min_px=12)
        obj_b = _largest_pos(pts, grn, min_px=12)
        if obj_a is not None:
            obj_a[2] = table_z + 0.020
        if obj_b is not None:
            obj_b[2] = table_z + 0.025
        return obj_a, obj_b

    if env_name == "Door":
        # Metallic gray door handle protruding toward robot
        ws_d = (X > -0.45) & (X < 0.45) & (Y > -0.45) & (Y < 0.45) & (Z > table_z + 0.06) & (Z < table_z + 0.28)
        gray_h = ws_d & (np.abs(R - G) < 18) & (np.abs(G - B) < 18) & (R > 100) & (R < 210)
        obj = _largest_pos(pts, gray_h, min_px=20, stat="median")
        return obj, None

    # PickPlaceCan
    red = ws & (R > 115) & ((R - G) > 45) & ((R - B) > 45)
    obj = _largest_pos(pts, red, min_px=12)
    return obj, None


class RobosuiteRGBDPolicy:
    def __init__(self, env_name: str):
        self.env_name = env_name
        self.stage = "INIT"
        self.stage_step = 0
        self.obj_pos: Optional[np.ndarray] = None
        self.tgt_pos: Optional[np.ndarray] = None

    def _set_stage(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _act(self, eef: np.ndarray, tgt: np.ndarray, grip: float, gain: float = 8.0) -> np.ndarray:
        dp = np.clip(gain * (tgt - eef), -1.0, 1.0)
        return np.array([dp[0], dp[1], dp[2], 0.0, 0.0, 0.0, grip], dtype=np.float32)

    def __call__(self, eef: np.ndarray, rgb: np.ndarray, pts: np.ndarray, step: int) -> np.ndarray:
        self.stage_step += 1
        if step == 0:
            self.obj_pos, self.tgt_pos = _detect_robosuite(self.env_name, rgb, pts)
        if self.obj_pos is None:
            return self._act(eef, eef, grip=-1.0, gain=1.0)

        obj = self.obj_pos
        if self.env_name == "Lift":
            if self.stage == "INIT":
                self._set_stage("APPROACH")
            if self.stage == "APPROACH":
                tgt = obj + np.array([0.0, 0.0, 0.09])
                if (np.linalg.norm(eef[:2] - tgt[:2]) < 0.015 and abs(eef[2] - tgt[2]) < 0.025) or self.stage_step > 45:
                    self._set_stage("DESCEND")
                return self._act(eef, tgt, grip=-1.0, gain=8.0)
            if self.stage == "DESCEND":
                tgt = obj + np.array([0.0, 0.0, -0.004])
                if np.linalg.norm(eef - tgt) < 0.012 or self.stage_step > 35:
                    self._set_stage("CLOSE")
                return self._act(eef, tgt, grip=-1.0, gain=6.0)
            if self.stage == "CLOSE":
                if self.stage_step >= 12:
                    self._set_stage("LIFT")
                return self._act(eef, obj, grip=1.0, gain=3.0)
            return self._act(eef, obj + np.array([0.0, 0.0, 0.16]), grip=1.0, gain=7.0)

        if self.env_name == "Stack":
            if self.tgt_pos is None:
                return self._act(eef, eef, grip=-1.0, gain=1.0)
            b = self.tgt_pos
            if self.stage == "INIT":
                self._set_stage("APPROACH")
            if self.stage == "APPROACH":
                tgt = obj + np.array([0.0, 0.0, 0.09])
                if (np.linalg.norm(eef[:2] - tgt[:2]) < 0.015 and abs(eef[2] - tgt[2]) < 0.025) or self.stage_step > 45:
                    self._set_stage("DESCEND")
                return self._act(eef, tgt, grip=-1.0, gain=8.0)
            if self.stage == "DESCEND":
                tgt = obj + np.array([0.0, 0.0, -0.004])
                if np.linalg.norm(eef - tgt) < 0.012 or self.stage_step > 35:
                    self._set_stage("CLOSE")
                return self._act(eef, tgt, grip=-1.0, gain=6.0)
            if self.stage == "CLOSE":
                if self.stage_step >= 12:
                    self._set_stage("LIFT")
                return self._act(eef, obj, grip=1.0, gain=3.0)
            if self.stage == "LIFT":
                tgt = np.array([eef[0], eef[1], obj[2] + 0.11])
                if abs(eef[2] - tgt[2]) < 0.02 or self.stage_step > 30:
                    self._set_stage("MOVE")
                return self._act(eef, tgt, grip=1.0, gain=6.0)
            if self.stage == "MOVE":
                tgt = np.array([b[0], b[1], obj[2] + 0.11])
                if np.linalg.norm(eef[:2] - tgt[:2]) < 0.015 or self.stage_step > 45:
                    self._set_stage("PLACE")
                return self._act(eef, tgt, grip=1.0, gain=6.0)
            if self.stage == "PLACE":
                tgt = np.array([b[0], b[1], b[2] + 0.048])
                if np.linalg.norm(eef - tgt) < 0.014 or self.stage_step > 30:
                    self._set_stage("OPEN")
                return self._act(eef, tgt, grip=1.0, gain=5.0)
            return self._act(eef, np.array([b[0], b[1], b[2] + 0.12]), grip=-1.0, gain=6.0)

        # Door: reach handle, close, pull back (-X)
        if self.stage == "INIT":
            self._set_stage("APPROACH")
        if self.stage == "APPROACH":
            tgt = obj + np.array([0.0, 0.0, 0.06])
            if np.linalg.norm(eef - tgt) < 0.02 or self.stage_step > 45:
                self._set_stage("DESCEND")
            return self._act(eef, tgt, grip=-1.0, gain=8.0)
        if self.stage == "DESCEND":
            if np.linalg.norm(eef - obj) < 0.018 or self.stage_step > 35:
                self._set_stage("CLOSE")
            return self._act(eef, obj, grip=-1.0, gain=6.0)
        if self.stage == "CLOSE":
            if self.stage_step >= 12:
                self._set_stage("PULL")
            return self._act(eef, obj, grip=1.0, gain=3.0)
        return self._act(eef, obj + np.array([-0.22, -0.10, 0.0]), grip=1.0, gain=6.0)


def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    os.makedirs(args.out_dir, exist_ok=True)
    env = suite.make(
        env_name=args.env_name,
        robots="Panda",
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names="agentview",
        camera_heights=args.height,
        camera_widths=args.width,
        camera_depths=True,
        horizon=args.max_steps,
    )

    succ = 0
    steps_ok: List[int] = []
    eps: List[Dict[str, Any]] = []
    t0 = time.time()

    for i in range(args.num_episodes):
        np.random.seed(args.seed + i)
        obs = env.reset()
        rgb, pts = _backproject_world(
            env.sim, obs["agentview_image"], obs["agentview_depth"], "agentview", args.height, args.width
        )
        policy = RobosuiteRGBDPolicy(args.env_name)
        is_ok = False
        st_taken = 0
        for step in range(args.max_steps):
            eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
            act = np.clip(policy(eef, rgb, pts, step), env.action_spec[0], env.action_spec[1])
            obs, _, done, _ = env.step(act)
            st_taken = step + 1
            if env._check_success():
                is_ok = True
                break
            if done:
                break
        if is_ok:
            succ += 1
            steps_ok.append(st_taken)
        eps.append({"seed": args.seed + i, "success": is_ok, "steps": st_taken, "stage": policy.stage})
        if (i + 1) % 50 == 0 or (i + 1) == args.num_episodes:
            print(f"  [robosuite {args.env_name}] {i + 1:3d}/{args.num_episodes}: {succ}/{i + 1} ({succ / (i + 1) * 100:.1f}%)", flush=True)

    env.close()
    el = time.time() - t0
    rate = succ / max(args.num_episodes, 1)
    summary = {
        "env_name": args.env_name,
        "mode": "pure_rgbd_strip_privileged",
        "total_episodes": args.num_episodes,
        "total_successes": succ,
        "overall_success_rate": rate,
        "mean_success_steps": float(np.mean(steps_ok)) if steps_ok else None,
        "elapsed_sec": el,
        "episodes": eps,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"=== OVERALL robosuite {args.env_name} (pure RGB-D): {succ}/{args.num_episodes} ({rate * 100:.2f}%) in {el:.1f}s ===", flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env_name", type=str, required=True)
    p.add_argument("--height", type=int, default=240)
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--num_episodes", type=int, default=500)
    p.add_argument("--max_steps", type=int, default=160)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, required=True)
    run_eval(p.parse_args())
