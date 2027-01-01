"""Pure-vision RGB-D Heuristic Learning policy v4 for SimplerEnv Google Robot PickCokeCan.

STRICT NON-PRIVILEGED MODE:
- Inputs: overhead_camera RGB + Depth + camera_param + robot proprioception.
- ZERO privileged object poses, ZERO segmentation masks, ZERO orientation label hints,
  ZERO neural networks, ZERO LLM calls.

Key breakthrough (v4):
- Google Robot's arm hits kinematic/reach limits when forced to pure vertical TCP (+Z = [0,0,-1])
  at far table rows (x = -0.35 m).
- Instead of fighting pitch/roll, v4 keeps the arm's natural forward-reaching wrist posture and
  applies ONLY pure world-Z yaw alignment so the gripper's closing axis (TCP Y projected to XY)
  is perpendicular to the can's RGB-D PCA principal axis.
- Upright cans require zero wrist rotation (preserving full 5x5 reach).
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from scipy.ndimage import label

POLICY_META = {
    "version": "google_robot_rgbd_v4",
    "mode": "rgbd_proprio_only",
    "description": "Pure RGB-D PCA 3D pose + camera-bias compensation + natural-pitch yaw-only gripper alignment.",
}

CAN_RADIUS = 0.032


def _quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def _backproject_world(obs: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = obs["rgb"].astype(np.float32)
    depth = obs["depth"][:, :, 0].astype(np.float64)
    K = obs["camera_param"]["intrinsic_cv"]
    ext = obs["camera_param"]["extrinsic_cv"]
    H, W = depth.shape
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    pts_c = np.stack([(uu - cx) / fx * depth, (vv - cy) / fy * depth, depth], axis=-1)
    pts_w = (pts_c - ext[:3, 3]) @ ext[:3, :3]
    cam_pos_w = -ext[:3, :3].T @ ext[:3, 3]
    return rgb, pts_w, cam_pos_w


def _detect_coke_can_pose(obs: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Return (center_world, principal_axis_world, is_upright)."""
    rgb, pts_w, cam_pos_w = _backproject_world(obs)
    R, G, B = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    X, Y, Z = pts_w[:, :, 0], pts_w[:, :, 1], pts_w[:, :, 2]
    ws = (X > -0.55) & (X < 0.08) & (Y > -0.20) & (Y < 0.60) & (Z > 0.87) & (Z < 1.07)
    red_mask = ws & (R > 105.0) & ((R - G) > 50.0) & ((R - B) > 50.0)
    labeled, n = label(red_mask)
    if n == 0:
        return (
            np.array([-0.23, 0.20, 0.94], dtype=np.float64),
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
            True,
        )

    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    best = int(np.argmax(counts))
    pts = pts_w[labeled == best]

    lo = np.percentile(pts, 5, axis=0)
    hi = np.percentile(pts, 95, axis=0)
    center = 0.5 * (lo + hi)

    ctr = pts - pts.mean(axis=0)
    cov = (ctr.T @ ctr) / max(len(pts), 1)
    _, evecs = np.linalg.eigh(cov)
    axis = evecs[:, -1]
    axis = axis / max(np.linalg.norm(axis), 1e-8)

    is_upright = bool(abs(axis[2]) > 0.65)

    ray_xy = center[:2] - cam_pos_w[:2]
    ray_n = float(np.linalg.norm(ray_xy))
    ray_dir = ray_xy / ray_n if ray_n > 1e-4 else np.array([-1.0, 0.0], dtype=np.float64)

    if is_upright:
        center[:2] = center[:2] + ray_dir * 0.018
        center[2] = float(np.clip(np.percentile(pts[:, 2], 60), 0.945, 0.975))
    else:
        axis_xy = axis[:2].copy()
        an = float(np.linalg.norm(axis_xy))
        if an > 1e-4:
            axis_xy /= an
            perp_xy = ray_dir - float(np.dot(ray_dir, axis_xy)) * axis_xy
            pn = float(np.linalg.norm(perp_xy))
            if pn > 0.15:
                center[:2] = center[:2] + (perp_xy / pn) * 0.016
        z_top = float(np.percentile(pts[:, 2], 95))
        center[2] = float(np.clip(z_top - CAN_RADIUS, 0.908, 0.928))

    return center, axis, is_upright


class Policy:
    def __init__(self, task_language: str = "", orientation: str = ""):
        self.task_language = task_language
        # `orientation` argument is intentionally ignored (pure RGB-D auto-detection).
        self.stage = "APPROACH"
        self.stage_step = 0
        self.can_pos: np.ndarray | None = None
        self.can_axis: np.ndarray | None = None
        self.is_upright: bool = True
        self.des_yaw: float | None = None

    def _set_stage(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _yaw_err(self, R_tcp: np.ndarray) -> float:
        if self.is_upright or self.des_yaw is None:
            return 0.0
        cur_yaw = float(np.arctan2(R_tcp[1, 1], R_tcp[0, 1]))
        # 180-deg gripper symmetry: fold error into [-pi/2, pi/2]
        err = _wrap_angle(self.des_yaw - cur_yaw)
        if err > 0.5 * np.pi:
            err -= np.pi
        elif err < -0.5 * np.pi:
            err += np.pi
        return float(err)

    def _move(
        self,
        tcp_pos: np.ndarray,
        R_tcp: np.ndarray,
        R_base: np.ndarray,
        target: np.ndarray,
        grip: float,
        max_pos: float = 0.08,
        max_yaw: float = 0.55,
    ) -> np.ndarray:
        dp_w = target - tcp_pos
        dp_b = R_base.T @ dp_w
        pos_cmd = np.clip(1.25 * dp_b, -max_pos, max_pos)

        yaw_err = self._yaw_err(R_tcp)
        # Pure world-Z rotation mapped into base frame (keeps natural forward reach)
        rot_w = np.array([0.0, 0.0, 1.8 * yaw_err], dtype=np.float64)
        rot_b = R_base.T @ rot_w
        rot_cmd = np.clip(rot_b, -max_yaw, max_yaw)

        return np.array(
            [pos_cmd[0], pos_cmd[1], pos_cmd[2], rot_cmd[0], rot_cmd[1], rot_cmd[2], grip],
            dtype=np.float32,
        )

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        tcp = obs["tcp_pose"][:3]
        R_tcp = _quat_wxyz_to_rotmat(obs["tcp_pose"][3:])
        R_base = _quat_wxyz_to_rotmat(obs["base_pose"][3:])

        if step == 0 or self.can_pos is None:
            self.can_pos, self.can_axis, self.is_upright = _detect_coke_can_pose(obs)
            if not self.is_upright:
                a_xy = self.can_axis[:2]
                # Desired finger closing axis (TCP Y) perpendicular to can axis
                self.des_yaw = float(np.arctan2(a_xy[0], -a_xy[1]))
            else:
                self.des_yaw = None

        self.stage_step += 1

        if self.is_upright:
            grasp_z = float(np.clip(self.can_pos[2] + 0.005, 0.945, 0.975))
        else:
            grasp_z = float(np.clip(self.can_pos[2], 0.908, 0.926))
        hover_z = grasp_z + 0.12
        lift_z = grasp_z + 0.22

        ye = abs(self._yaw_err(R_tcp))

        if self.stage == "APPROACH":
            tgt = np.array([self.can_pos[0], self.can_pos[1], hover_z])
            if (
                np.linalg.norm(tcp[:2] - tgt[:2]) < 0.025
                and abs(tcp[2] - tgt[2]) < 0.045
                and ye < 0.20
            ) or self.stage_step >= 20:
                self._set_stage("DESCEND")
            return self._move(tcp, R_tcp, R_base, tgt, grip=-1.0, max_pos=0.10, max_yaw=0.65)

        if self.stage == "DESCEND":
            tgt = np.array([self.can_pos[0], self.can_pos[1], grasp_z])
            if (np.linalg.norm(tcp - tgt) < 0.020 and ye < 0.18) or self.stage_step >= 18:
                self._set_stage("CLOSE")
            return self._move(tcp, R_tcp, R_base, tgt, grip=-1.0, max_pos=0.07, max_yaw=0.55)

        if self.stage == "CLOSE":
            tgt = np.array([self.can_pos[0], self.can_pos[1], grasp_z])
            if self.stage_step >= 10:
                self._set_stage("LIFT")
            return self._move(tcp, R_tcp, R_base, tgt, grip=1.0, max_pos=0.02, max_yaw=0.15)

        # LIFT
        tgt = np.array([self.can_pos[0], self.can_pos[1], lift_z])
        return self._move(tcp, R_tcp, R_base, tgt, grip=1.0, max_pos=0.08, max_yaw=0.15)
