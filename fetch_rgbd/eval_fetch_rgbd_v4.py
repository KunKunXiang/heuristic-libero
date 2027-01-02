"""Pure-vision Multi-View Stereo RGB-D Harness & Closed-Loop Policy v2 for Gymnasium-Robotics Fetch.

STRICT REAL-WORLD NON-PRIVILEGED MODE:
- COMPLETELY STRIPS `achieved_goal`, `desired_goal`, and ALL object entries of `observation`.
- Uses 4 fixed calibrated workspace cameras (`front`, `side_l`, `side_r`, `top`) providing ONLY
  RGB + metric Depth + camera intrinsics/extrinsics, plus robot TCP XYZ.
- Key upgrades over v1:
  1. 4-camera rig eliminates robot-arm occlusion (triangulates red target from all visible pairs).
  2. Expanded tabletop workspace (`X in [0.80, 1.95], Y in [0.25, 1.25]`) covers FetchSlide spawns.
  3. Closed-loop visual re-detection during `PUSH` continuously re-aligns behind the block!
  4. Occlusion recovery for `Reach` (brief retract if target unseen on step 0, then re-detect).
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
    dir_to_cam = np.array([-np.cos(el) * np.cos(az), -np.cos(el) * np.sin(az), -np.sin(el)], dtype=np.float64)
    pos = np.asarray(cam.lookat, dtype=np.float64) + float(cam.distance) * dir_to_cam
    fwd = -dir_to_cam
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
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
    # Reject nearly parallel rays
    if abs(float(np.dot(d1, d2))) > 0.985:
        return None
    A = np.column_stack([d1, -d2])
    try:
        t, s = np.linalg.lstsq(A, o2 - o1, rcond=None)[0]
    except np.linalg.LinAlgError:
        return None
    if t <= 0 or s <= 0:
        return None
    p1 = o1 + t * d1
    p2 = o2 + s * d2
    if np.linalg.norm(p1 - p2) > 0.06:
        return None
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
    mask = (R > 150) & ((R - G) > 85) & ((R - B) > 85)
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


def _detect_goal(views: List[Dict[str, Any]]) -> Optional[np.ndarray]:
    uvs = []
    for v in views:
        uv = _red_centroid_uv(v["rgb"])
        if uv is not None:
            uvs.append((uv, v["K"], v["c2w"]))
    if len(uvs) < 2:
        return None
    pts_tri = []
    for i in range(len(uvs)):
        for j in range(i + 1, len(uvs)):
            o1, d1 = _ray_from_uv(uvs[i][0][0], uvs[i][0][1], uvs[i][1], uvs[i][2])
            o2, d2 = _ray_from_uv(uvs[j][0][0], uvs[j][0][1], uvs[j][1], uvs[j][2])
            pt = _triangulate_two_rays(o1, d1, o2, d2)
            if pt is not None and 0.75 < pt[0] < 2.05 and 0.20 < pt[1] < 1.30 and 0.35 < pt[2] < 0.90:
                pts_tri.append(pt)
    if not pts_tri:
        return None
    return np.median(np.array(pts_tri), axis=0)


def _detect_object(views: List[Dict[str, Any]], tcp_pos: np.ndarray, is_slide: bool = False) -> Optional[np.ndarray]:
    cands = []
    for v in views:
        rgb = v["rgb"].astype(np.float32)
        pts = _backproject(v["depth"].astype(np.float64), v["K"], v["c2w"])
        X, Y, Z = pts[:, :, 0], pts[:, :, 1], pts[:, :, 2]
        R, G, B = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        tmask = (X > 0.85) & (X < 1.95) & (Y > 0.25) & (Y < 1.25) & (Z > 0.35) & (Z < 0.45)
        table_z = float(np.median(Z[tmask])) if np.any(tmask) else 0.40
        dist_tcp = np.linalg.norm(pts[:, :, :2] - tcp_pos[:2], axis=-1)
        not_arm = (dist_tcp > 0.052) | (Z < table_z + 0.050)
        z_hi = table_z + (0.048 if is_slide else 0.075)
        ws = (X > 0.82) & (X < 1.90) & (Y > 0.28) & (Y < 1.22) & (Z > table_z + 0.008) & (Z < z_hi)
        dark = ws & not_arm & (R < 98) & (G < 98) & (B < 98)
        lab, n = label(dark)
        if n == 0:
            continue
        counts = np.bincount(lab.ravel())
        counts[0] = 0
        best = int(np.argmax(counts))
        if counts[best] < 10:
            continue
        op = pts[lab == best]
        c = 0.5 * (np.percentile(op, 5, axis=0) + np.percentile(op, 95, axis=0))
        c[2] = table_z + (0.020 if is_slide else 0.025)
        cands.append(c)
    if not cands:
        return None
    return np.median(np.array(cands), axis=0)


class FetchMultiViewPolicy:
    def __init__(self, env_id: str):
        self.env_id = env_id
        self.stage = "INIT"
        self.stage_step = 0
        self.obj_pos: Optional[np.ndarray] = None
        self.goal_pos: Optional[np.ndarray] = None
        self.is_slide = "Slide" in env_id

    def _set_stage(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _act(self, tcp: np.ndarray, tgt: np.ndarray, grip: float, gain: float = 10.0) -> np.ndarray:
        dp = np.clip(gain * (tgt - tcp), -1.0, 1.0)
        return np.array([dp[0], dp[1], dp[2], grip], dtype=np.float32)

    def __call__(self, views: List[Dict[str, Any]], tcp: np.ndarray, step: int) -> np.ndarray:
        self.stage_step += 1
        if step == 0 or self.goal_pos is None:
            g = _detect_goal(views)
            if g is not None:
                self.goal_pos = g
        if step == 0 or self.obj_pos is None:
            if "Reach" not in self.env_id:
                o = _detect_object(views, tcp, self.is_slide)
                if o is not None:
                    self.obj_pos = o

        # Closed-loop re-localization during Push / Slide every time views are refreshed
        if step > 0 and ("Push" in self.env_id or self.is_slide) and self.stage == "PUSH":
            o = _detect_object(views, tcp, self.is_slide)
            if o is not None:
                self.obj_pos = o

        if "Reach" in self.env_id:
            self.stage = "REACH"
            if self.goal_pos is None:
                # Move arm slightly up/back to clear any occlusion
                return self._act(tcp, tcp + np.array([-0.04, 0.0, 0.06]), grip=-1.0, gain=8.0)
            return self._act(tcp, self.goal_pos, grip=-1.0, gain=12.0)

        if self.obj_pos is None or self.goal_pos is None:
            return self._act(tcp, tcp + np.array([0.0, 0.0, 0.05]), grip=-1.0, gain=6.0)

        obj, goal = self.obj_pos, self.goal_pos
        if "Push" in self.env_id or self.is_slide:
            d = goal[:2] - obj[:2]
            dn = float(np.linalg.norm(d))
            d = d / dn if dn > 1e-4 else np.array([1.0, 0.0])
            back_d = 0.072 if not self.is_slide else 0.080
            behind = np.array([obj[0] - d[0] * back_d, obj[1] - d[1] * back_d, obj[2]])
            if self.stage == "INIT":
                self._set_stage("APPROACH")
            if self.stage == "APPROACH":
                tgt = behind + np.array([0.0, 0.0, 0.065])
                if np.linalg.norm(tcp[:2] - tgt[:2]) < 0.018 or self.stage_step > 14:
                    self._set_stage("LOWER")
                return self._act(tcp, tgt, grip=-1.0, gain=11.0)
            if self.stage == "LOWER":
                if np.linalg.norm(tcp - behind) < 0.016 or self.stage_step > 10:
                    self._set_stage("PUSH")
                return self._act(tcp, behind, grip=-1.0, gain=11.0)
            # Closed-loop line-following push: steer lateral error back toward obj->goal ray
            err_xy = obj[:2] - tcp[:2]
            along = float(np.dot(err_xy, d))
            # Smoothly push straight through block center toward goal without oscillating back to APPROACH
            if along < -0.06:
                self._set_stage("LOWER")
                return self._act(tcp, behind, grip=-1.0, gain=10.0)
            if self.is_slide:
                push_pt = np.array([obj[0] + d[0] * 0.14, obj[1] + d[1] * 0.14, obj[2]])
                gain = 10.0
            else:
                # Project TCP onto line behind obj -> goal for stable non-spinning push
                n = np.array([-d[1], d[0]])
                lat = float(np.dot(tcp[:2] - obj[:2], n))
                target_xy = obj[:2] + d * min(dn, 0.05) - n * (1.2 * lat)
                push_pt = np.array([target_xy[0], target_xy[1], obj[2]])
                gain = 7.5 if dn > 0.05 else 4.5
            return self._act(tcp, push_pt, grip=-1.0, gain=gain)

        # FetchPickAndPlace
        if self.stage == "INIT":
            self._set_stage("APPROACH")
        if self.stage == "APPROACH":
            tgt = obj + np.array([0.0, 0.0, 0.08])
            if (np.linalg.norm(tcp[:2] - tgt[:2]) < 0.018 and abs(tcp[2] - tgt[2]) < 0.025) or self.stage_step > 15:
                self._set_stage("DESCEND")
            return self._act(tcp, tgt, grip=1.0, gain=10.0)
        if self.stage == "DESCEND":
            tgt = obj + np.array([0.0, 0.0, -0.004])
            if np.linalg.norm(tcp - tgt) < 0.014 or self.stage_step > 11:
                self._set_stage("CLOSE")
            return self._act(tcp, tgt, grip=1.0, gain=8.0)
        if self.stage == "CLOSE":
            if self.stage_step >= 5:
                self._set_stage("MOVE")
            return self._act(tcp, obj, grip=-1.0, gain=4.0)
        return self._act(tcp, goal, grip=-1.0, gain=8.5)


def _render_views(renderer: mujoco.Renderer, u: Any, cams: List[mujoco.MjvCamera], H: int, W: int) -> List[Dict[str, Any]]:
    if hasattr(u, "_render_callback"):
        u._render_callback()
    views = []
    for cam in cams:
        renderer.update_scene(u.data, camera=cam)
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        depth = renderer.render().copy().astype(np.float32)
        renderer.disable_depth_rendering()
        K, c2w = _mjv_cam_params(u.model, cam, H, W)
        views.append({"rgb": rgb, "depth": depth, "K": K, "c2w": c2w})
    return views


def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    os.makedirs(args.out_dir, exist_ok=True)
    env = gym.make(args.env_id, render_mode="rgb_array")
    u = env.unwrapped
    renderer = mujoco.Renderer(u.model, height=args.height, width=args.width)
    cams = [
        _make_mjv_cam([1.35, 0.75, 0.48], dist=1.15, azim=180.0, elev=-35.0),
        _make_mjv_cam([1.35, 0.75, 0.48], dist=1.15, azim=90.0, elev=-35.0),
        _make_mjv_cam([1.35, 0.75, 0.48], dist=1.15, azim=270.0, elev=-35.0),
        _make_mjv_cam([1.35, 0.75, 0.48], dist=1.20, azim=135.0, elev=-68.0),
    ]
    re_detect_every = 2 if ("Push" in args.env_id or "Slide" in args.env_id) else 10

    succ = 0
    steps_ok: List[int] = []
    eps: List[Dict[str, Any]] = []
    t0 = time.time()

    for i in range(args.num_episodes):
        raw_obs, _ = env.reset(seed=args.seed + i)
        views = _render_views(renderer, u, cams, args.height, args.width)
        policy = FetchMultiViewPolicy(args.env_id)
        is_ok = False
        st_taken = 0
        for step in range(args.max_steps):
            if step > 0 and (step % re_detect_every == 0 or policy.goal_pos is None or (policy.obj_pos is None and "Reach" not in args.env_id)):
                views = _render_views(renderer, u, cams, args.height, args.width)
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
        "mode": "pure_4cam_rgbd_closed_loop",
        "total_episodes": args.num_episodes,
        "total_successes": succ,
        "overall_success_rate": rate,
        "mean_success_steps": float(np.mean(steps_ok)) if steps_ok else None,
        "elapsed_sec": el,
        "episodes": eps,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"=== OVERALL {args.env_id} (v2 4-cam closed-loop RGB-D): {succ}/{args.num_episodes} ({rate * 100:.2f}%) in {el:.1f}s ===", flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env_id", type=str, required=True)
    p.add_argument("--height", type=int, default=200)
    p.add_argument("--width", type=int, default=260)
    p.add_argument("--num_episodes", type=int, default=500)
    p.add_argument("--max_steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, required=True)
    run_eval(p.parse_args())
