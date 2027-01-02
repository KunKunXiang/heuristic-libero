"""Pure-vision RGB-D Heuristic Learning policy v3 for SimplerEnv Google Robot PickCokeCan.

STRICT NON-PRIVILEGED MODE:
- Inputs: overhead_camera RGB + Depth + camera_param + robot proprioception.
- ZERO privileged object poses, ZERO segmentation masks, ZERO orientation label hints,
  ZERO neural networks, ZERO LLM calls.

Key improvements over v2:
- Planner-safe step magnitudes (max_pos=0.06, max_rot=0.38) and reachable hover_z (+0.09 m)
  so the interpolated PD pose-align planner never rejects large simultaneous pos+rot deltas.
- Proprioceptive stall detector: when the planner freezes on a combined move, falls back to
  pure translation or smaller-step rotation automatically.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from scipy.ndimage import label

POLICY_META = {
    "version": "google_robot_rgbd_v3",
    "mode": "rgbd_proprio_only",
    "description": "RGB-D PCA 3D pose + closed-loop 3D wrist alignment + planner-safe stall recovery.",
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


def _rotmat_to_rotvec(R: np.ndarray) -> np.ndarray:
    tr = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    angle = float(np.arccos(tr))
    if angle < 1e-6:
        return np.zeros(3, dtype=np.float64)
    if angle > np.pi - 1e-3:
        diag = np.clip((np.diag(R) + 1.0) * 0.5, 0.0, 1.0)
        k = int(np.argmax(diag))
        axis = np.zeros(3, dtype=np.float64)
        axis[k] = np.sqrt(diag[k])
        if axis[k] > 1e-6:
            for j in range(3):
                if j != k:
                    axis[j] = 0.5 * (R[k, j] + R[j, k]) / (2.0 * axis[k])
        n = np.linalg.norm(axis)
        return (axis / max(n, 1e-8)) * angle
    skew = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    return skew * (angle / (2.0 * np.sin(angle)))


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
        center[2] = float(np.clip(np.median(pts[:, 2]), 0.930, 0.975))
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
        center[2] = float(np.clip(z_top - CAN_RADIUS, 0.908, 0.930))

    return center, axis, is_upright


def _compute_desired_rotmat(axis_w: np.ndarray, is_upright: bool, R_tcp_curr: np.ndarray) -> np.ndarray:
    """Desired TCP frame: +Z points straight down, +Y (finger closing axis) perpendicular to can axis."""
    z_des = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    if is_upright:
        y_proj = np.array([R_tcp_curr[0, 1], R_tcp_curr[1, 1], 0.0], dtype=np.float64)
        yn = float(np.linalg.norm(y_proj))
        y_des = y_proj / yn if yn > 1e-4 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        a_xy = np.array([axis_w[0], axis_w[1], 0.0], dtype=np.float64)
        an = float(np.linalg.norm(a_xy))
        a_xy = a_xy / an if an >= 1e-4 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        y_des = np.array([-a_xy[1], a_xy[0], 0.0], dtype=np.float64)
        if float(np.dot(y_des, R_tcp_curr[:, 1])) < 0.0:
            y_des = -y_des
    x_des = np.cross(y_des, z_des)
    x_des /= max(np.linalg.norm(x_des), 1e-8)
    y_des = np.cross(z_des, x_des)
    return np.column_stack([x_des, y_des, z_des])


class Policy:
    def __init__(self, task_language: str = "", orientation: str = ""):
        self.task_language = task_language
        # `orientation` argument is intentionally ignored (pure RGB-D auto-detection).
        self.stage = "APPROACH"
        self.stage_step = 0
        self.can_pos: np.ndarray | None = None
        self.can_axis: np.ndarray | None = None
        self.is_upright: bool = True
        self.R_des: np.ndarray | None = None
        self.prev_tcp: np.ndarray | None = None
        self.prev_R: np.ndarray | None = None
        self.stall_count = 0

    def _set_stage(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0
        self.stall_count = 0

    def _move(
        self,
        tcp_pos: np.ndarray,
        R_tcp: np.ndarray,
        R_base: np.ndarray,
        target: np.ndarray,
        grip: float,
        max_pos: float = 0.06,
        max_rot: float = 0.38,
    ) -> np.ndarray:
        dp_w = target - tcp_pos
        dp_b = R_base.T @ dp_w
        pos_cmd = np.clip(1.25 * dp_b, -max_pos, max_pos)

        assert self.R_des is not None
        R_err = self.R_des @ R_tcp.T
        rotvec_w = _rotmat_to_rotvec(R_err)
        rotvec_b = R_base.T @ rotvec_w
        rot_cmd = np.clip(1.6 * rotvec_b, -max_rot, max_rot)

        # Stall recovery: if planner froze on a combined move, alternate gentler pos-only / rot-only steps
        if self.stall_count >= 2:
            if self.stall_count % 2 == 0:
                rot_cmd = np.zeros(3, dtype=np.float64)
                pos_cmd = np.clip(dp_b, -0.04, 0.04)
            else:
                pos_cmd = np.zeros(3, dtype=np.float64)
                rot_cmd = np.clip(rotvec_b, -0.35, 0.35)

        return np.array(
            [pos_cmd[0], pos_cmd[1], pos_cmd[2], rot_cmd[0], rot_cmd[1], rot_cmd[2], grip],
            dtype=np.float32,
        )

    def _ori_err_rad(self, R_tcp: np.ndarray) -> float:
        assert self.R_des is not None
        return float(np.linalg.norm(_rotmat_to_rotvec(self.R_des @ R_tcp.T)))

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        tcp = obs["tcp_pose"][:3]
        R_tcp = _quat_wxyz_to_rotmat(obs["tcp_pose"][3:])
        R_base = _quat_wxyz_to_rotmat(obs["base_pose"][3:])

        if step == 0 or self.can_pos is None or self.R_des is None:
            self.can_pos, self.can_axis, self.is_upright = _detect_coke_can_pose(obs)
            self.R_des = _compute_desired_rotmat(self.can_axis, self.is_upright, R_tcp)

        if self.prev_tcp is not None and self.prev_R is not None and self.stage in ("APPROACH", "DESCEND"):
            moved = float(np.linalg.norm(tcp - self.prev_tcp))
            rotated = float(np.linalg.norm(_rotmat_to_rotvec(R_tcp @ self.prev_R.T)))
            if moved < 0.003 and rotated < 0.01:
                self.stall_count += 1
            else:
                self.stall_count = 0
        self.prev_tcp = tcp.copy()
        self.prev_R = R_tcp.copy()

        self.stage_step += 1

        if self.is_upright:
            grasp_z = float(np.clip(self.can_pos[2] + 0.004, 0.925, 0.968))
        else:
            grasp_z = float(np.clip(self.can_pos[2], 0.908, 0.926))
        hover_z = grasp_z + 0.09
        lift_z = grasp_z + 0.20

        ori_err = self._ori_err_rad(R_tcp)

        if self.stage == "APPROACH":
            tgt = np.array([self.can_pos[0], self.can_pos[1], hover_z])
            if (
                np.linalg.norm(tcp[:2] - tgt[:2]) < 0.025
                and abs(tcp[2] - tgt[2]) < 0.035
                and ori_err < 0.22
            ) or self.stage_step >= 20:
                self._set_stage("DESCEND")
            return self._move(tcp, R_tcp, R_base, tgt, grip=-1.0, max_pos=0.06, max_rot=0.38)

        if self.stage == "DESCEND":
            tgt = np.array([self.can_pos[0], self.can_pos[1], grasp_z])
            if (np.linalg.norm(tcp - tgt) < 0.018 and ori_err < 0.20) or self.stage_step >= 20:
                self._set_stage("CLOSE")
            return self._move(tcp, R_tcp, R_base, tgt, grip=-1.0, max_pos=0.05, max_rot=0.42)

        if self.stage == "CLOSE":
            tgt = np.array([self.can_pos[0], self.can_pos[1], grasp_z])
            if self.stage_step >= 10:
                self._set_stage("LIFT")
            return self._move(tcp, R_tcp, R_base, tgt, grip=1.0, max_pos=0.02, max_rot=0.12)

        # LIFT
        tgt = np.array([self.can_pos[0], self.can_pos[1], lift_z])
        return self._move(tcp, R_tcp, R_base, tgt, grip=1.0, max_pos=0.07, max_rot=0.15)
