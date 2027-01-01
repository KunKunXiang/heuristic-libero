"""Pure-vision RGB-D Heuristic Learning policy v1 for SimplerEnv Google Robot PickCokeCan.

STRICT NON-PRIVILEGED MODE:
- Inputs: overhead_camera RGB + Depth + camera_param + robot proprioception.
- ZERO privileged object poses, ZERO segmentation masks, ZERO neural networks, ZERO LLM calls.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from scipy.ndimage import label

POLICY_META = {
    "version": "google_robot_rgbd_v1",
    "mode": "rgbd_proprio_only",
    "description": "Classical red-can 3D RGB-D detector with top-down pick & lift FSM for Google Robot.",
}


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


def _backproject_world(obs: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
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
    return rgb, pts_w


def _detect_coke_can(obs: Dict[str, Any]) -> np.ndarray:
    rgb, pts_w = _backproject_world(obs)
    R, G, B = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    X, Y, Z = pts_w[:, :, 0], pts_w[:, :, 1], pts_w[:, :, 2]
    ws = (X > -0.50) & (X < 0.05) & (Y > -0.15) & (Y < 0.55) & (Z > 0.87) & (Z < 1.06)
    red_mask = ws & (R > 110.0) & ((R - G) > 55.0) & ((R - B) > 55.0)
    labeled, n = label(red_mask)
    if n == 0:
        return np.array([-0.23, 0.20, 0.92], dtype=np.float64)
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    best = int(np.argmax(counts))
    pts = pts_w[labeled == best]
    x_lo, x_hi = np.percentile(pts[:, 0], [5, 95])
    y_lo, y_hi = np.percentile(pts[:, 1], [5, 95])
    z_med = float(np.percentile(pts[:, 2], 50))
    return np.array([0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi), z_med], dtype=np.float64)


class Policy:
    def __init__(self, task_language: str = "", orientation: str = "horizontal"):
        self.task_language = task_language
        self.orientation = orientation
        self.stage = "APPROACH"
        self.stage_step = 0
        self.can_pos: np.ndarray | None = None

    def _set_stage(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _move(self, tcp_pos: np.ndarray, base_quat: np.ndarray, target: np.ndarray, grip: float, max_step: float = 0.08) -> np.ndarray:
        dp_w = target - tcp_pos
        R_b = _quat_wxyz_to_rotmat(base_quat)
        dp_b = R_b.T @ dp_w
        # Scale up because Google Robot delta-pose planner tracks normalized delta comfortably
        cmd = np.clip(1.2 * dp_b, -max_step, max_step)
        return np.array([cmd[0], cmd[1], cmd[2], 0.0, 0.0, 0.0, grip], dtype=np.float32)

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        if step == 0 or self.can_pos is None:
            self.can_pos = _detect_coke_can(obs)

        tcp = obs["tcp_pose"][:3]
        base_q = obs["base_pose"][3:]
        self.stage_step += 1

        # Grasp height: standing can is taller than laid cans
        grasp_z = float(self.can_pos[2]) + (0.015 if self.orientation == "standing" else -0.012)
        grasp_z = max(grasp_z, 0.905)
        hover_z = grasp_z + 0.14
        lift_z = grasp_z + 0.22

        if self.stage == "APPROACH":
            tgt = np.array([self.can_pos[0], self.can_pos[1], hover_z])
            if (np.linalg.norm(tcp[:2] - tgt[:2]) < 0.03 and abs(tcp[2] - tgt[2]) < 0.05) or self.stage_step >= 18:
                self._set_stage("DESCEND")
            return self._move(tcp, base_q, tgt, grip=-1.0, max_step=0.10)

        if self.stage == "DESCEND":
            tgt = np.array([self.can_pos[0], self.can_pos[1], grasp_z])
            if np.linalg.norm(tcp - tgt) < 0.025 or self.stage_step >= 16:
                self._set_stage("CLOSE")
            return self._move(tcp, base_q, tgt, grip=-1.0, max_step=0.07)

        if self.stage == "CLOSE":
            tgt = np.array([self.can_pos[0], self.can_pos[1], grasp_z])
            if self.stage_step >= 10:
                self._set_stage("LIFT")
            return self._move(tcp, base_q, tgt, grip=1.0, max_step=0.02)

        # LIFT
        tgt = np.array([self.can_pos[0], self.can_pos[1], lift_z])
        return self._move(tcp, base_q, tgt, grip=1.0, max_step=0.08)
