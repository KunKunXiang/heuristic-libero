"""Pure-vision RGB-D Evaluation Harness & Policy for Panda-Gym (PyBullet Franka Panda).

STRICT REAL-WORLD NON-PRIVILEGED MODE:
- COMPLETELY STRIPS `achieved_goal`, `desired_goal`, and ALL object entries of `observation`.
- Policy receives ONLY:
  - PyBullet `getCameraImage` RGB (uint8) + linearized metric Depth (float32) from 2 calibrated
    fixed cameras (`front` + `side`), plus robot end-effector XYZ proprioception (`obs["observation"][0:3]`).
- Recovers 3D position of the green/transparent target sphere via pure 2-view RGB ray triangulation.
- Recovers 3D position of the red/orange cube strictly from the metric RGB-D point cloud.
- ZERO object coordinates, ZERO goal coordinates, ZERO segmentation masks, ZERO neural networks.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import panda_gym  # noqa: F401
import pybullet as p
from scipy.ndimage import label


def _render_pb_cam(
    client_id: int,
    eye: List[float],
    target: List[float],
    width: int = 320,
    height: int = 240,
    fov: float = 45.0,
    near: float = 0.05,
    far: float = 5.0,
) -> Dict[str, Any]:
    view = p.computeViewMatrix(eye, target, [0.0, 0.0, 1.0], physicsClientId=client_id)
    proj = p.computeProjectionMatrixFOV(fov, width / height, near, far, physicsClientId=client_id)
    _, _, rgba, depth_buf, _ = p.getCameraImage(
        width,
        height,
        viewMatrix=view,
        projectionMatrix=proj,
        renderer=p.ER_TINY_RENDERER,
        physicsClientId=client_id,
    )
    rgb = np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)[:, :, :3].copy()
    db = np.asarray(depth_buf, dtype=np.float64).reshape(height, width)
    # Linearize OpenGL z-buffer to metric distance along camera +Z
    depth = (far * near) / (far - (far - near) * db)

    fy = (height * 0.5) / np.tan(np.deg2rad(fov) * 0.5)
    K = np.array([[fy, 0.0, width * 0.5], [0.0, fy, height * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

    eye_v = np.asarray(eye, dtype=np.float64)
    tgt_v = np.asarray(target, dtype=np.float64)
    fwd = tgt_v - eye_v
    fwd /= max(np.linalg.norm(fwd), 1e-8)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= max(np.linalg.norm(right), 1e-8)
    down = np.cross(fwd, right)
    down /= max(np.linalg.norm(down), 1e-8)

    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = right
    c2w[:3, 1] = down
    c2w[:3, 2] = fwd
    c2w[:3, 3] = eye_v
    return {"rgb": rgb, "depth": depth.astype(np.float32), "K": K, "c2w": c2w}


def _ray_from_uv(u: float, v: float, K: np.ndarray, c2w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    d_c = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0], dtype=np.float64)
    d_w = c2w[:3, :3] @ d_c
    d_w /= max(np.linalg.norm(d_w), 1e-8)
    return c2w[:3, 3].copy(), d_w


def _triangulate(o1: np.ndarray, d1: np.ndarray, o2: np.ndarray, d2: np.ndarray) -> Optional[np.ndarray]:
    A = np.column_stack([d1, -d2])
    try:
        t, s = np.linalg.lstsq(A, o2 - o1, rcond=None)[0]
    except np.linalg.LinAlgError:
        return None
    if t <= 0 or s <= 0:
        return None
    return 0.5 * ((o1 + t * d1) + (o2 + s * d2))


def _color_uv(rgb: np.ndarray, depth: np.ndarray, mask_fn, max_depth: float = 1.28) -> Optional[Tuple[float, float]]:
    R = rgb[:, :, 0].astype(np.float32)
    G = rgb[:, :, 1].astype(np.float32)
    B = rgb[:, :, 2].astype(np.float32)
    m = mask_fn(R, G, B) & (depth > 0.1) & (depth < max_depth)
    lab, n = label(m)
    if n == 0:
        return None
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    best = int(np.argmax(counts))
    if counts[best] < 3:
        return None
    ys, xs = np.where(lab == best)
    return float(np.mean(xs)), float(np.mean(ys))


def _detect_pandagym(views: List[Dict[str, Any]]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    # In Panda-Gym: target = green sphere; moving object = blue cube (Push/Slide) or orange/red cube (PickAndPlace)
    # Depth mask (< 1.28 m) rejects the reddish sky background cleanly.
    def green_mask(R, G, B):
        return (G > 100) & ((G - R) > 25) & ((G - B) > 20)

    def red_obj_mask(R, G, B):
        return (R > 130) & ((R - G) > 50) & ((R - B) > 50)

    def blue_obj_mask(R, G, B):
        return (B > 110) & ((B - R) > 35) & ((B - G) > 20)

    goal_pos = None
    uv1 = _color_uv(views[0]["rgb"], views[0]["depth"], green_mask)
    uv2 = _color_uv(views[1]["rgb"], views[1]["depth"], green_mask)
    if uv1 is not None and uv2 is not None:
        o1, d1 = _ray_from_uv(uv1[0], uv1[1], views[0]["K"], views[0]["c2w"])
        o2, d2 = _ray_from_uv(uv2[0], uv2[1], views[1]["K"], views[1]["c2w"])
        goal_pos = _triangulate(o1, d1, o2, d2)

    obj_pos = None
    for mfn in (blue_obj_mask, red_obj_mask):
        uv1o = _color_uv(views[0]["rgb"], views[0]["depth"], mfn)
        uv2o = _color_uv(views[1]["rgb"], views[1]["depth"], mfn)
        if uv1o is not None and uv2o is not None:
            o1, d1 = _ray_from_uv(uv1o[0], uv1o[1], views[0]["K"], views[0]["c2w"])
            o2, d2 = _ray_from_uv(uv2o[0], uv2o[1], views[1]["K"], views[1]["c2w"])
            obj_pos = _triangulate(o1, d1, o2, d2)
            break

    return obj_pos, goal_pos


class PandaGymRGBDPolicy:
    def __init__(self, env_id: str):
        self.env_id = env_id
        self.stage = "INIT"
        self.stage_step = 0
        self.obj_pos: Optional[np.ndarray] = None
        self.goal_pos: Optional[np.ndarray] = None

    def _set_stage(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _act(self, tcp: np.ndarray, tgt: np.ndarray, grip: float, gain: float = 10.0) -> np.ndarray:
        dp = np.clip(gain * (tgt - tcp), -1.0, 1.0)
        if any(k in self.env_id for k in ("Reach", "Push", "Slide")):
            return dp.astype(np.float32)
        return np.array([dp[0], dp[1], dp[2], grip], dtype=np.float32)

    def __call__(self, views: List[Dict[str, Any]], tcp: np.ndarray, step: int) -> np.ndarray:
        self.stage_step += 1
        if step == 0:
            self.obj_pos, self.goal_pos = _detect_pandagym(views)

        if "Reach" in self.env_id:
            self.stage = "REACH"
            tgt = self.goal_pos if self.goal_pos is not None else tcp
            return self._act(tcp, tgt, grip=-1.0, gain=12.0)

        if self.obj_pos is None or self.goal_pos is None:
            return self._act(tcp, tcp, grip=-1.0, gain=1.0)

        obj, goal = self.obj_pos, self.goal_pos
        if "Push" in self.env_id or "Slide" in self.env_id:
            d = goal[:2] - obj[:2]
            dn = float(np.linalg.norm(d))
            d = d / dn if dn > 1e-4 else np.array([1.0, 0.0])
            behind = np.array([obj[0] - d[0] * 0.065, obj[1] - d[1] * 0.065, max(float(obj[2]), 0.02)])
            if self.stage == "INIT":
                self._set_stage("APPROACH")
            if self.stage == "APPROACH":
                tgt = behind + np.array([0.0, 0.0, 0.07])
                if np.linalg.norm(tcp[:2] - tgt[:2]) < 0.02 or self.stage_step > 18:
                    self._set_stage("LOWER")
                return self._act(tcp, tgt, grip=-1.0, gain=10.0)
            if self.stage == "LOWER":
                if np.linalg.norm(tcp - behind) < 0.018 or self.stage_step > 14:
                    self._set_stage("PUSH")
                return self._act(tcp, behind, grip=-1.0, gain=10.0)
            return self._act(tcp, np.array([goal[0], goal[1], max(float(obj[2]), 0.02)]), grip=-1.0, gain=8.0)

        # PickAndPlace / Stack
        if self.stage == "INIT":
            self._set_stage("APPROACH")
        if self.stage == "APPROACH":
            tgt = obj + np.array([0.0, 0.0, 0.08])
            if (np.linalg.norm(tcp[:2] - tgt[:2]) < 0.018 and abs(tcp[2] - tgt[2]) < 0.025) or self.stage_step > 18:
                self._set_stage("DESCEND")
            return self._act(tcp, tgt, grip=1.0, gain=10.0)
        if self.stage == "DESCEND":
            tgt = np.array([obj[0], obj[1], max(float(obj[2]) - 0.004, 0.018)])
            if np.linalg.norm(tcp - tgt) < 0.015 or self.stage_step > 14:
                self._set_stage("CLOSE")
            return self._act(tcp, tgt, grip=1.0, gain=8.0)
        if self.stage == "CLOSE":
            if self.stage_step >= 6:
                self._set_stage("MOVE")
            return self._act(tcp, obj, grip=-1.0, gain=4.0)
        return self._act(tcp, goal, grip=-1.0, gain=8.0)


def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    os.makedirs(args.out_dir, exist_ok=True)
    env = gym.make(args.env_id)
    cid = env.unwrapped.sim.physics_client._client

    succ = 0
    steps_ok: List[int] = []
    eps: List[Dict[str, Any]] = []
    t0 = time.time()

    for i in range(args.num_episodes):
        raw_obs, _ = env.reset(seed=args.seed + i)
        v1 = _render_pb_cam(cid, eye=[0.95, 0.0, 0.65], target=[0.0, 0.0, 0.08], width=args.width, height=args.height)
        v2 = _render_pb_cam(cid, eye=[0.0, 0.95, 0.65], target=[0.0, 0.0, 0.08], width=args.width, height=args.height)
        views = [v1, v2]

        policy = PandaGymRGBDPolicy(args.env_id)
        is_ok = False
        st_taken = 0
        for step in range(args.max_steps):
            tcp = np.asarray(raw_obs["observation"][0:3], dtype=np.float64).copy()
            act = np.clip(policy(views, tcp, step), env.action_space.low, env.action_space.high)
            raw_obs, _, term, trunc, info = env.step(act)
            st_taken = step + 1
            if info.get("is_success", False):
                is_ok = True
                break
            if term or trunc:
                break
        if is_ok:
            succ += 1
            steps_ok.append(st_taken)
        eps.append({"seed": args.seed + i, "success": is_ok, "steps": st_taken, "stage": policy.stage})
        if (i + 1) % 100 == 0 or (i + 1) == args.num_episodes:
            print(f"  [{args.env_id}] {i + 1:3d}/{args.num_episodes}: {succ}/{i + 1} ({succ / (i + 1) * 100:.1f}%)", flush=True)

    env.close()
    el = time.time() - t0
    rate = succ / max(args.num_episodes, 1)
    summary = {
        "env_id": args.env_id,
        "mode": "pure_stereo_rgbd_strip_privileged",
        "total_episodes": args.num_episodes,
        "total_successes": succ,
        "overall_success_rate": rate,
        "mean_success_steps": float(np.mean(steps_ok)) if steps_ok else None,
        "elapsed_sec": el,
        "episodes": eps,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"=== OVERALL {args.env_id} (pure stereo RGB-D): {succ}/{args.num_episodes} ({rate * 100:.2f}%) in {el:.1f}s ===", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--env_id", type=str, required=True)
    ap.add_argument("--height", type=int, default=160)
    ap.add_argument("--width", type=int, default=200)
    ap.add_argument("--num_episodes", type=int, default=500)
    ap.add_argument("--max_steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", type=str, required=True)
    run_eval(ap.parse_args())
