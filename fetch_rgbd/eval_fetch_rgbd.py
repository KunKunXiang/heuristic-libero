"""Pure-vision Stereo RGB-D Harness & Policy for Gymnasium-Robotics Fetch (MuJoCo).

STRICT REAL-WORLD NON-PRIVILEGED MODE:
- COMPLETELY STRIPS `achieved_goal`, `desired_goal`, and ALL object entries of `observation`.
- Uses two calibrated fixed workspace cameras (`front` + `side`, standard MuJoCo `MjvCamera`)
  providing ONLY RGB + metric Depth + camera intrinsics/extrinsics, plus robot TCP XYZ.
- Recovers the 3D position of the red target sphere via pure 2-view RGB ray triangulation
  (zero ground-truth coordinates, because MuJoCo sites do not write into the depth buffer).
- Recovers the 3D position of the tabletop block strictly from the metric RGB-D point cloud.
- ZERO object coordinates, ZERO goal coordinates, ZERO segmentation masks, ZERO neural networks.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import gymnasium_robotics  # noqa: F401
import mujoco
import numpy as np
from scipy.ndimage import label


def _make_mjv_cam(lookat: List[float], dist: float, azim: float, elev: float) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = dist
    cam.azimuth = azim
    cam.elevation = elev
    return cam


def _mjv_cam_params(model: mujoco.MjModel, cam: mujoco.MjvCamera, height: int, width: int) -> Tuple[np.ndarray, np.ndarray]:
    fovy_rad = np.deg2rad(float(model.vis.global_.fovy))
    fy = (height * 0.5) / np.tan(fovy_rad * 0.5)
    K = np.array([[fy, 0.0, width * 0.5], [0.0, fy, height * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

    az = np.deg2rad(float(cam.azimuth))
    el = np.deg2rad(float(cam.elevation))
    # MuJoCo MjvCamera: negative elevation looks downward from above
    dir_to_cam = np.array([-np.cos(el) * np.cos(az), -np.cos(el) * np.sin(az), -np.sin(el)], dtype=np.float64)
    pos = np.asarray(cam.lookat, dtype=np.float64) + float(cam.distance) * dir_to_cam
    # OpenCV camera frame: +Z forward (toward lookat), +X right, +Y down
    fwd = -dir_to_cam
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    right /= max(np.linalg.norm(right), 1e-8)
    down = np.cross(fwd, right)
    down /= max(np.linalg.norm(down), 1e-8)

    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = right
    c2w[:3, 1] = down
    c2w[:3, 2] = fwd
    c2w[:3, 3] = pos
    return K, c2w


def _ray_from_uv(u: float, v: float, K: np.ndarray, c2w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    d_c = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0], dtype=np.float64)
    d_w = c2w[:3, :3] @ d_c
    d_w /= max(np.linalg.norm(d_w), 1e-8)
    return c2w[:3, 3].copy(), d_w


def _triangulate_two_rays(o1: np.ndarray, d1: np.ndarray, o2: np.ndarray, d2: np.ndarray) -> Optional[np.ndarray]:
    # Least-squares closest midpoint between two 3D rays
    A = np.column_stack([d1, -d2])
    rhs = o2 - o1
    try:
        t, s = np.linalg.lstsq(A, rhs, rcond=None)[0]
    except np.linalg.LinAlgError:
        return None
    if t <= 0 or s <= 0:
        return None
    p1 = o1 + t * d1
    p2 = o2 + s * d2
    return 0.5 * (p1 + p2)


def _backproject(depth: np.ndarray, K: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    H, W = depth.shape
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    pts_c = np.stack([(uu - K[0, 2]) / K[0, 0] * depth, (vv - K[1, 2]) / K[1, 1] * depth, depth], axis=-1)
    return pts_c @ c2w[:3, :3].T + c2w[:3, 3]


def _red_centroid_uv(rgb: np.ndarray) -> Optional[Tuple[float, float]]:
    R = rgb[:, :, 0].astype(np.float32)
    G = rgb[:, :, 1].astype(np.float32)
    B = rgb[:, :, 2].astype(np.float32)
    mask = (R > 160) & ((R - G) > 90) & ((R - B) > 90)
    lab, n = label(mask)
    if n == 0:
        return None
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    best = int(np.argmax(counts))
    if counts[best] < 3:
        return None
    ys, xs = np.where(lab == best)
    return float(np.mean(xs)), float(np.mean(ys))


def _detect_fetch_stereo_rgbd(
    views: List[Dict[str, Any]],
    tcp_pos: np.ndarray,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    # 1. Pure multi-view RGB triangulation for red goal site (try every visible pair of cameras)
    goal_pos: Optional[np.ndarray] = None
    uvs = []
    for v in views:
        uv = _red_centroid_uv(v["rgb"])
        if uv is not None:
            uvs.append((uv, v["K"], v["c2w"]))
    if len(uvs) >= 2:
        pts_tri = []
        for i in range(len(uvs)):
            for j in range(i + 1, len(uvs)):
                o1, d1 = _ray_from_uv(uvs[i][0][0], uvs[i][0][1], uvs[i][1], uvs[i][2])
                o2, d2 = _ray_from_uv(uvs[j][0][0], uvs[j][0][1], uvs[j][1], uvs[j][2])
                pt = _triangulate_two_rays(o1, d1, o2, d2)
                if pt is not None:
                    pts_tri.append(pt)
        if pts_tri:
            goal_pos = np.median(np.array(pts_tri), axis=0)

    # 2. Pure metric RGB-D point cloud detection for tabletop block (dark gray cube/cylinder)
    obj_pos: Optional[np.ndarray] = None
    for v in views:
        rgb = v["rgb"].astype(np.float32)
        pts = _backproject(v["depth"].astype(np.float64), v["K"], v["c2w"])
        X, Y, Z = pts[:, :, 0], pts[:, :, 1], pts[:, :, 2]
        R, G, B = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        tmask = (X > 1.05) & (X < 1.65) & (Y > 0.35) & (Y < 1.15) & (Z > 0.35) & (Z < 0.45)
        table_z = float(np.median(Z[tmask])) if np.any(tmask) else 0.40
        dist_tcp = np.linalg.norm(pts[:, :, :2] - tcp_pos[:2], axis=-1)
        not_arm = (dist_tcp > 0.055) | (Z < table_z + 0.052)
        ws = (X > 1.05) & (X < 1.60) & (Y > 0.40) & (Y < 1.10) & (Z > table_z + 0.012) & (Z < table_z + 0.075)
        dark = ws & not_arm & (R < 95) & (G < 95) & (B < 95)
        lab, n = label(dark)
        if n == 0:
            continue
        counts = np.bincount(lab.ravel())
        counts[0] = 0
        best = int(np.argmax(counts))
        if counts[best] < 12:
            continue
        op = pts[lab == best]
        c = 0.5 * (np.percentile(op, 5, axis=0) + np.percentile(op, 95, axis=0))
        c[2] = table_z + 0.025
        obj_pos = c
        break

    return obj_pos, goal_pos


class FetchStereoRGBDPolicy:
    def __init__(self, env_id: str):
        self.env_id = env_id
        self.stage = "INIT"
        self.stage_step = 0
        self.obj_pos: Optional[np.ndarray] = None
        self.goal_pos: Optional[np.ndarray] = None

    def _set_stage(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _act(self, tcp: np.ndarray, tgt: np.ndarray, grip: float, gain: float = 8.0) -> np.ndarray:
        dp = np.clip(gain * (tgt - tcp), -1.0, 1.0)
        return np.array([dp[0], dp[1], dp[2], grip], dtype=np.float32)

    def __call__(self, views: List[Dict[str, Any]], tcp: np.ndarray, step: int) -> np.ndarray:
        self.stage_step += 1
        if step == 0:
            self.obj_pos, self.goal_pos = _detect_fetch_stereo_rgbd(views, tcp)

        if "Reach" in self.env_id:
            self.stage = "REACH"
            tgt = self.goal_pos if self.goal_pos is not None else tcp
            return self._act(tcp, tgt, grip=-1.0, gain=10.0)

        if self.obj_pos is None or self.goal_pos is None:
            return self._act(tcp, tcp, grip=-1.0, gain=1.0)

        obj, goal = self.obj_pos, self.goal_pos
        if "Push" in self.env_id or "Slide" in self.env_id:
            d = goal[:2] - obj[:2]
            dn = float(np.linalg.norm(d))
            d = d / dn if dn > 1e-4 else np.array([1.0, 0.0])
            behind = np.array([obj[0] - d[0] * 0.075, obj[1] - d[1] * 0.075, obj[2]])
            if self.stage == "INIT":
                self._set_stage("APPROACH")
            if self.stage == "APPROACH":
                tgt = behind + np.array([0.0, 0.0, 0.07])
                if np.linalg.norm(tcp[:2] - tgt[:2]) < 0.02 or self.stage_step > 16:
                    self._set_stage("LOWER")
                return self._act(tcp, tgt, grip=-1.0, gain=10.0)
            if self.stage == "LOWER":
                if np.linalg.norm(tcp - behind) < 0.02 or self.stage_step > 12:
                    self._set_stage("PUSH")
                return self._act(tcp, behind, grip=-1.0, gain=10.0)
            ov = 0.04 if "Slide" in self.env_id else 0.0
            return self._act(tcp, np.array([goal[0] + d[0] * ov, goal[1] + d[1] * ov, obj[2]]), grip=-1.0, gain=7.0)

        # FetchPickAndPlace
        if self.stage == "INIT":
            self._set_stage("APPROACH")
        if self.stage == "APPROACH":
            tgt = obj + np.array([0.0, 0.0, 0.08])
            if (np.linalg.norm(tcp[:2] - tgt[:2]) < 0.018 and abs(tcp[2] - tgt[2]) < 0.025) or self.stage_step > 16:
                self._set_stage("DESCEND")
            return self._act(tcp, tgt, grip=1.0, gain=10.0)
        if self.stage == "DESCEND":
            tgt = obj + np.array([0.0, 0.0, -0.004])
            if np.linalg.norm(tcp - tgt) < 0.015 or self.stage_step > 12:
                self._set_stage("CLOSE")
            return self._act(tcp, tgt, grip=1.0, gain=8.0)
        if self.stage == "CLOSE":
            if self.stage_step >= 5:
                self._set_stage("MOVE")
            return self._act(tcp, obj, grip=-1.0, gain=4.0)
        return self._act(tcp, goal, grip=-1.0, gain=8.0)


def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    os.makedirs(args.out_dir, exist_ok=True)
    env = gym.make(args.env_id, render_mode="rgb_array")
    u = env.unwrapped
    renderer = mujoco.Renderer(u.model, height=args.height, width=args.width)
    cam_front = _make_mjv_cam([1.35, 0.75, 0.50], dist=1.05, azim=180.0, elev=-35.0)
    cam_side = _make_mjv_cam([1.35, 0.75, 0.50], dist=1.05, azim=90.0, elev=-35.0)
    cam_top = _make_mjv_cam([1.35, 0.75, 0.50], dist=1.10, azim=135.0, elev=-70.0)

    succ = 0
    steps_ok: List[int] = []
    eps: List[Dict[str, Any]] = []
    t0 = time.time()

    for i in range(args.num_episodes):
        raw_obs, _ = env.reset(seed=args.seed + i)
        if hasattr(u, "_render_callback"):
            u._render_callback()
        views: List[Dict[str, Any]] = []
        for cam in (cam_front, cam_side, cam_top):
            renderer.update_scene(u.data, camera=cam)
            rgb = renderer.render().copy()
            renderer.enable_depth_rendering()
            depth = renderer.render().copy().astype(np.float32)
            renderer.disable_depth_rendering()
            K, c2w = _mjv_cam_params(u.model, cam, args.height, args.width)
            views.append({"rgb": rgb, "depth": depth, "K": K, "c2w": c2w})

        policy = FetchStereoRGBDPolicy(args.env_id)
        is_ok = False
        st_taken = 0
        for step in range(args.max_steps):
            tcp = np.asarray(raw_obs["observation"][0:3], dtype=np.float64).copy()
            act = np.clip(policy(views, tcp, step), env.action_space.low, env.action_space.high)
            raw_obs, _, term, trunc, info = env.step(act)
            st_taken = step + 1
            if info.get("is_success", 0.0) >= 1.0:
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

    renderer.close()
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
    p = argparse.ArgumentParser()
    p.add_argument("--env_id", type=str, required=True)
    p.add_argument("--height", type=int, default=240)
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--num_episodes", type=int, default=500)
    p.add_argument("--max_steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, required=True)
    run_eval(p.parse_args())
