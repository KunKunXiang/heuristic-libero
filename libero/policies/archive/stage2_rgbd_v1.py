"""Phase 2 Vision + Proprioception Heuristic Policy v1 for LIBERO-Spatial.

Experiment Mode: NON-PRIVILEGED (RGB + Depth + Robot Proprioception ONLY).
- Zero neural networks, zero runtime LLM calls, zero privileged object poses.
- Pure classical RGB-D 3D back-projection + morphological clustering + geometric FSM.
- Grasp verification uses gripper proprioception (`robot0_gripper_qpos`) only.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.ndimage import binary_closing, label

POLICY_META = {
    "version": "stage2_rgbd_v1",
    "mode": "rgbd_proprio_only",
    "description": "Classical RGB-D 3D point-cloud localization + rim-pinch FSM + gripper-width grasp check.",
    "params": {
        "rim_offset": 0.048,
        "hover_dz": 0.11,
        "grasp_dz": 0.036,
        "lift_clear_z": 0.14,
        "place_eef_dz": 0.068,
        "kp_pos": 12.0,
        "kp_rot": 2.5,
        "close_steps": 14,
        "release_steps": 8,
        "retreat_dz": 0.12,
        "min_grasp_grip_width": 0.0045,
        "max_retries": 3,
    },
}

# Fixed calibrated extrinsics & depth bounds of LIBERO agentview camera
_T_W_C = np.array(
    [
        [0.0, 0.6283185, -0.777956, 0.658613],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -0.777956, -0.6283185, 1.61035],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
_Z_NEAR = 0.001 * 10.60981561453384
_Z_FAR = 50.0 * 10.60981561453384


def _quat_to_rotmat_xyzw(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _desired_topdown_rotmat(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ np.diag([1.0, -1.0, -1.0])


def _rotmat_error_axis_angle(R_cur: np.ndarray, R_des: np.ndarray) -> np.ndarray:
    R_err = R_des @ R_cur.T
    trace = np.clip((np.trace(R_err) - 1.0) * 0.5, -1.0, 1.0)
    angle = math.acos(trace)
    if angle < 1e-4:
        return np.zeros(3, dtype=np.float64)
    axis = np.array(
        [
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ],
        dtype=np.float64,
    )
    norm = np.linalg.norm(axis)
    return np.zeros(3, dtype=np.float64) if norm < 1e-6 else (angle / norm) * axis


def _backproject_agentview(obs: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Return upright RGB (H,W,3) float32 and world 3D points (H,W,3) float64."""
    rgb = obs["agentview_image"][::-1].astype(np.float32)
    d_buf = obs["agentview_depth"][::-1, :, 0].astype(np.float64)
    H, W = rgb.shape[:2]

    fx = fy = 309.019 * (H / 256.0)
    cx, cy = W / 2.0, H / 2.0
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    z_c = _Z_NEAR / (1.0 - d_buf * (1.0 - _Z_NEAR / _Z_FAR))
    pts_c = np.stack([(uu - cx) / fx * z_c, (vv - cy) / fy * z_c, z_c], axis=-1)
    pts_w = pts_c @ _T_W_C[:3, :3].T + _T_W_C[:3, 3]
    return rgb, pts_w


def _detect_plate_and_bowls(obs: Dict[str, Any]) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Pure classical RGB-D detection of white plate and black bowls in 3D world frame."""
    rgb, pts_w = _backproject_agentview(obs)
    H, W = rgb.shape[:2]
    scale = (H / 128.0) ** 2  # pixel count scale factor

    in_ws = (
        (pts_w[:, :, 0] > -0.34)
        & (pts_w[:, :, 0] < 0.22)
        & (pts_w[:, :, 1] > -0.35)
        & (pts_w[:, :, 1] < 0.42)
        & (pts_w[:, :, 2] > 0.895)
        & (pts_w[:, :, 2] < 1.32)
    )
    rgb_max = rgb.max(axis=-1)
    rgb_min = rgb.min(axis=-1)
    sat = rgb_max - rgb_min

    # 1. Detect white plate on tabletop
    plate_mask = in_ws & (rgb_min > 155) & (sat < 26) & (pts_w[:, :, 2] < 0.935)
    lbl, n = label(plate_mask)
    plate_cands = []
    for c in range(1, n + 1):
        m = lbl == c
        cnt = int(m.sum())
        if cnt >= int(25 * scale):
            p = pts_w[m]
            px = 0.5 * (np.percentile(p[:, 0], 5) + np.percentile(p[:, 0], 95))
            py = 0.5 * (np.percentile(p[:, 1], 5) + np.percentile(p[:, 1], 95))
            plate_cands.append((cnt, np.array([px, py, 0.902], dtype=np.float64)))
    plate_cands.sort(key=lambda x: x[0], reverse=True)
    plate_pos = plate_cands[0][1] if plate_cands else np.array([0.055, 0.20, 0.902], dtype=np.float64)

    # 2. Detect black bowls (dark, low-saturation 3D clusters)
    # Exclude robot arm region around initial EEF (x < -0.18, y < 0.08, z > 1.02)
    not_arm = ~((pts_w[:, :, 0] < -0.15) & (pts_w[:, :, 1] < 0.08) & (pts_w[:, :, 2] > 1.02))
    raw_dark = in_ws & not_arm & (rgb_max < 105) & (sat < 30) & (pts_w[:, :, 2] > 0.908)
    k_sz = 7 if H >= 200 else 5
    closed = binary_closing(raw_dark, structure=np.ones((k_sz, k_sz)))
    lbl, n = label(closed)

    bowls: List[np.ndarray] = []
    for c in range(1, n + 1):
        m = (lbl == c) & in_ws & not_arm & (pts_w[:, :, 2] > 0.905)
        dark_cnt = int((m & raw_dark).sum())
        if dark_cnt < int(14 * scale):
            continue
        p = pts_w[m]
        dx = float(np.percentile(p[:, 0], 98) - np.percentile(p[:, 0], 2))
        dy = float(np.percentile(p[:, 1], 98) - np.percentile(p[:, 1], 2))
        z_top = float(np.percentile(p[:, 2], 95))
        # Bowl outer diameter is ~11 cm; accept 5-16 cm clusters with rim height >= 0.932
        if 0.05 < max(dx, dy) < 0.17 and z_top > 0.932:
            bx = 0.5 * (np.percentile(p[:, 0], 2) + np.percentile(p[:, 0], 98))
            by = 0.5 * (np.percentile(p[:, 1], 2) + np.percentile(p[:, 1], 98))
            bz = z_top - 0.052
            pos = np.array([bx, by, bz], dtype=np.float64)
            # Exclude false cluster right on top of the plate center
            if np.linalg.norm(pos[:2] - plate_pos[:2]) > 0.06:
                bowls.append(pos)

    return plate_pos, bowls


RIM_CANDIDATES: List[Tuple[float, float, float, str]] = [
    (0.0, -1.0, 0.0, "-Y"),
    (0.0, 1.0, 0.0, "+Y"),
    (1.0, 0.0, math.pi / 2.0, "+X"),
    (-1.0, 0.0, math.pi / 2.0, "-X"),
]


class Policy:
    def __init__(self, task_language: str = "", task_id: int = 0) -> None:
        self.task_language = task_language.lower()
        self.task_id = task_id
        self.p = POLICY_META["params"]

        self.stage = "PERCEIVE"
        self.stage_step = 0
        self.retries = 0
        self.cand_idx = 0

        self.bowl_pos = np.array([-0.06, 0.20, 0.898], dtype=np.float64)
        self.plate_pos = np.array([0.055, 0.20, 0.902], dtype=np.float64)
        self.safe_z = 1.13

    @property
    def cur_cand(self) -> Tuple[float, float, float, str]:
        return RIM_CANDIDATES[self.cand_idx % len(RIM_CANDIDATES)]

    def _select_target_bowl(self, plate_pos: np.ndarray, bowls: List[np.ndarray]) -> np.ndarray:
        if not bowls:
            return self.bowl_pos
        lang = self.task_language
        if "between the plate and the ramekin" in lang or "next to the plate" in lang:
            bowls.sort(key=lambda b: float(np.linalg.norm(b[:2] - plate_pos[:2])))
            return bowls[0]
        if "table center" in lang:
            center = np.array([-0.07, 0.02])
            bowls.sort(key=lambda b: float(np.linalg.norm(b[:2] - center)))
            return bowls[0]
        if "wooden cabinet" in lang and "drawer" not in lang:
            bowls.sort(key=lambda b: -float(b[2]))
            return bowls[0]
        # Default: closest to plate
        bowls.sort(key=lambda b: float(np.linalg.norm(b[:2] - plate_pos[:2])))
        return bowls[0]

    def _compute_action(
        self,
        eef_pos: np.ndarray,
        eef_quat: np.ndarray,
        target_pos: np.ndarray,
        target_yaw: float,
        grip_cmd: float,
        max_pos_cmd: float = 1.0,
    ) -> np.ndarray:
        pos_err = target_pos - eef_pos
        pos_cmd = np.clip(self.p["kp_pos"] * pos_err, -max_pos_cmd, max_pos_cmd)

        R_cur = _quat_to_rotmat_xyzw(eef_quat)
        R_des = _desired_topdown_rotmat(target_yaw)
        rot_err = _rotmat_error_axis_angle(R_cur, R_des)
        rot_cmd = np.clip(self.p["kp_rot"] * rot_err, -0.7, 0.7)

        return np.array(
            [pos_cmd[0], pos_cmd[1], pos_cmd[2], rot_cmd[0], rot_cmd[1], rot_cmd[2], grip_cmd],
            dtype=np.float64,
        )

    def _transition(self, new_stage: str) -> None:
        self.stage = new_stage
        self.stage_step = 0

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        eef_pos = obs["robot0_eef_pos"]
        eef_quat = obs["robot0_eef_quat"]
        grip_qpos = obs["robot0_gripper_qpos"]
        grip_width = float(abs(grip_qpos[0]) + abs(grip_qpos[1]))

        if self.stage == "PERCEIVE":
            plate_pos, bowls = _detect_plate_and_bowls(obs)
            self.plate_pos = plate_pos
            self.bowl_pos = self._select_target_bowl(plate_pos, bowls)
            self.safe_z = max(float(self.bowl_pos[2]), float(self.plate_pos[2])) + self.p["lift_clear_z"]
            self.safe_z = max(self.safe_z, 1.13)
            self._transition("APPROACH_ABOVE")

        self.stage_step += 1
        ux, uy, yaw, _ = self.cur_cand
        rim_vec = np.array([ux * self.p["rim_offset"], uy * self.p["rim_offset"], 0.0])

        if self.stage == "APPROACH_ABOVE":
            target = self.bowl_pos + rim_vec + np.array([0.0, 0.0, self.p["hover_dz"]])
            target[2] = max(target[2], self.safe_z)
            if (np.linalg.norm(eef_pos[:2] - target[:2]) < 0.015 and abs(eef_pos[2] - target[2]) < 0.025) or self.stage_step > 40:
                self._transition("DESCEND")
            return self._compute_action(eef_pos, eef_quat, target, yaw, grip_cmd=-1.0)

        if self.stage == "DESCEND":
            target = np.array(
                [self.bowl_pos[0] + rim_vec[0], self.bowl_pos[1] + rim_vec[1], self.bowl_pos[2] + self.p["grasp_dz"]]
            )
            if np.linalg.norm(eef_pos - target) < 0.012 or self.stage_step > 38:
                self._transition("CLOSE")
            return self._compute_action(eef_pos, eef_quat, target, yaw, grip_cmd=-1.0, max_pos_cmd=0.7)

        if self.stage == "CLOSE":
            target = np.array(
                [self.bowl_pos[0] + rim_vec[0], self.bowl_pos[1] + rim_vec[1], self.bowl_pos[2] + self.p["grasp_dz"]]
            )
            if self.stage_step >= self.p["close_steps"]:
                self._transition("LIFT")
            return self._compute_action(eef_pos, eef_quat, target, yaw, grip_cmd=1.0, max_pos_cmd=0.2)

        if self.stage == "LIFT":
            target = np.array([self.bowl_pos[0] + rim_vec[0], self.bowl_pos[1] + rim_vec[1], self.safe_z])
            if abs(eef_pos[2] - self.safe_z) < 0.02 or self.stage_step > 30:
                # Pure proprioceptive grasp check: empty closed gripper has width ~0.002m
                if grip_width < self.p["min_grasp_grip_width"] and self.retries < self.p["max_retries"]:
                    self.retries += 1
                    self.cand_idx += 1
                    self._transition("RECOVER")
                else:
                    self._transition("TRANSPORT")
            return self._compute_action(eef_pos, eef_quat, target, yaw, grip_cmd=1.0, max_pos_cmd=0.8)

        if self.stage == "RECOVER":
            target = np.array([eef_pos[0], eef_pos[1], self.safe_z])
            if self.stage_step >= 10:
                self._transition("APPROACH_ABOVE")
            return self._compute_action(eef_pos, eef_quat, target, yaw, grip_cmd=-1.0)

        if self.stage == "TRANSPORT":
            # Compensate for rim grasp offset so bowl center lands over plate center
            place_xy = self.plate_pos[:2] + rim_vec[:2]
            target = np.array([place_xy[0], place_xy[1], self.safe_z])
            if np.linalg.norm(eef_pos[:2] - target[:2]) < 0.015 or self.stage_step > 65:
                self._transition("LOWER_PLACE")
            return self._compute_action(eef_pos, eef_quat, target, yaw, grip_cmd=1.0, max_pos_cmd=0.9)

        if self.stage == "LOWER_PLACE":
            place_xy = self.plate_pos[:2] + rim_vec[:2]
            target = np.array([place_xy[0], place_xy[1], self.plate_pos[2] + self.p["place_eef_dz"]])
            speed = 0.85 if abs(eef_pos[2] - target[2]) > 0.06 else 0.45
            if np.linalg.norm(eef_pos - target) < 0.015 or self.stage_step > 75:
                self._transition("RELEASE")
            return self._compute_action(eef_pos, eef_quat, target, yaw, grip_cmd=1.0, max_pos_cmd=speed)

        if self.stage == "RELEASE":
            target = eef_pos.copy()
            if self.stage_step >= self.p["release_steps"]:
                self._transition("RETREAT")
            return self._compute_action(eef_pos, eef_quat, target, yaw, grip_cmd=-1.0, max_pos_cmd=0.15)

        # RETREAT
        target = np.array([eef_pos[0], eef_pos[1], self.plate_pos[2] + self.p["place_eef_dz"] + self.p["retreat_dz"]])
        return self._compute_action(eef_pos, eef_quat, target, yaw, grip_cmd=-1.0, max_pos_cmd=0.8)
