"""Stage 2 Non-Privileged Pure-Vision RGB-D Policy v3 for SimplerEnv WidowX BridgeData.

STRICT NON-PRIVILEGED MODE:
- Inputs: 3rd_view_camera RGB + Depth + calibrated camera_param + robot proprioception + instruction.
- ZERO privileged object poses, ZERO segmentation masks, ZERO neural networks, ZERO runtime LLM calls.

Fix from v2 trace on Spoon test failures (ep12, ep19):
- In both episodes, the spoon was cleanly grasped and lifted to z ~ 0.98-1.00 m, then slipped
  out on the very first step of TRANSPORT due to ~4-5 cm/step lateral acceleration jerk.
- Added smooth velocity ramp and low-jerk cap during TRANSPORT (starting at 0.018 m/step for
  spoon and ramping smoothly up to 0.028 m/step) so fragile thin objects never slip laterally.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import numpy as np
from scipy.ndimage import label

POLICY_META = {
    "version": "stage2_rgbd_v3",
    "mode": "rgbd_proprio_only",
    "description": "4-task classical RGB-D 3D detector with table-safe descend, low-jerk ramped transport, and proprioceptive retry.",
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


def _wrap_pi_half(a: float) -> float:
    a = (a + math.pi) % (2.0 * math.pi) - math.pi
    if a > math.pi / 2.0:
        a -= math.pi
    elif a < -math.pi / 2.0:
        a += math.pi
    return a


def _backproject_world(obs: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    rgb = obs["rgb"].astype(np.float32)
    depth = obs["depth"][:, :, 0].astype(np.float64)
    K = obs["camera_param"]["intrinsic_cv"]
    ext = obs["camera_param"]["extrinsic_cv"]

    H, W = depth.shape
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    xc = (uu - cx) / fx * depth
    yc = (vv - cy) / fy * depth
    pts_c = np.stack([xc, yc, depth], axis=-1)
    R = ext[:3, :3]
    t = ext[:3, 3]
    pts_w = (pts_c - t) @ R
    return rgb, pts_w


def _largest_component_pts(mask: np.ndarray, pts_w: np.ndarray, min_px: int = 30) -> np.ndarray | None:
    labeled, n = label(mask)
    if n == 0:
        return None
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    best_id = int(np.argmax(counts))
    if counts[best_id] < min_px:
        return None
    return pts_w[labeled == best_id]


def _bbox_mid_xy(pts: np.ndarray, lo: float = 5.0, hi: float = 95.0) -> np.ndarray:
    x_lo, x_hi = np.percentile(pts[:, 0], [lo, hi])
    y_lo, y_hi = np.percentile(pts[:, 1], [lo, hi])
    return np.array([0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi)], dtype=np.float64)


def _pca_major_yaw(pts: np.ndarray, min_ratio: float = 1.45) -> float | None:
    xy = pts[:, :2]
    if len(xy) < 20:
        return None
    centered = xy - xy.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / max(len(xy) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    if eigvals[0] <= 1e-10:
        return None
    ratio = math.sqrt(eigvals[1] / eigvals[0])
    if ratio < min_ratio:
        return None
    major = eigvecs[:, 1]
    return math.atan2(float(major[1]), float(major[0]))


def _infer_task_type(instruction: str, task_id: int) -> str:
    s = instruction.lower()
    if "spoon" in s or "towel" in s:
        return "spoon_on_towel"
    if "carrot" in s or "plate" in s:
        return "carrot_on_plate"
    if "green" in s or "yellow block" in s or "stack" in s:
        return "stack_cube"
    if "eggplant" in s or "basket" in s:
        return "eggplant_in_basket"
    return ["spoon_on_towel", "carrot_on_plate", "stack_cube", "eggplant_in_basket"][task_id % 4]


class Policy:
    def __init__(self, task_language: str = "", task_id: int = 0, task_name: str = ""):
        self.task_language = task_language
        self.task_id = task_id
        self.task_name = task_name
        self.task_type = _infer_task_type(task_language, task_id)
        self.stage = "APPROACH"
        self.stage_step = 0
        self.retries = 0
        self.debug_info: Dict[str, Any] = {}
        self.grasp_xy: np.ndarray | None = None
        self.grasp_z: float = 0.896
        self.place_xy: np.ndarray | None = None
        self.place_z: float = 0.915
        self.desired_finger_yaw: float = math.pi / 2.0

    def _detect_rgbd(self, obs: Dict[str, Any], update_target: bool = True) -> None:
        rgb, pts_w = _backproject_world(obs)
        R, G, B = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        X, Y, Z = pts_w[:, :, 0], pts_w[:, :, 1], pts_w[:, :, 2]

        if self.task_type == "spoon_on_towel":
            ws = (X > -0.34) & (X < -0.02) & (Y > -0.20) & (Y < 0.20) & (Z > 0.865) & (Z < 0.945)
            towel_mask = ws & (Z > 0.872) & (Z < 0.888) & ((B - R) > 20.0) & ((G - R) > 10.0)
            tgt_pts = _largest_component_pts(towel_mask, pts_w, min_px=150)

            spoon_mask = ws & (Z > 0.8755) & (Z < 0.920) & (~towel_mask) & ((B - R) < 15.0)
            src_pts = _largest_component_pts(spoon_mask, pts_w, min_px=40)

            if src_pts is not None:
                self.grasp_xy = _bbox_mid_xy(src_pts, 5.0, 95.0)
                self.grasp_z = 0.8955
                myaw = _pca_major_yaw(src_pts, min_ratio=1.35)
                if myaw is not None:
                    self.desired_finger_yaw = myaw + math.pi / 2.0
            elif self.grasp_xy is None:
                self.grasp_xy = np.array([-0.235, -0.075])
                self.grasp_z = 0.8955

            if update_target:
                if tgt_pts is not None:
                    self.place_xy = _bbox_mid_xy(tgt_pts, 5.0, 95.0)
                    self.place_z = float(np.median(tgt_pts[:, 2])) + 0.048
                else:
                    self.place_xy = np.array([-0.235, 0.075])
                    self.place_z = 0.922

        elif self.task_type == "carrot_on_plate":
            ws = (X > -0.34) & (X < -0.02) & (Y > -0.20) & (Y < 0.20) & (Z > 0.865) & (Z < 0.945)
            carrot_mask = ws & (Z > 0.875) & (Z < 0.925) & (R > 130.0) & ((R - B) > 55.0) & ((R - G) > 30.0)
            src_pts = _largest_component_pts(carrot_mask, pts_w, min_px=40)

            plate_mask = ws & (Z > 0.868) & (Z < 0.886) & (G > 195.0) & (R > 185.0) & ((G - B) > 35.0)
            tgt_pts = _largest_component_pts(plate_mask, pts_w, min_px=150)

            if src_pts is not None:
                self.grasp_xy = _bbox_mid_xy(src_pts, 8.0, 92.0)
                self.grasp_z = 0.896
                myaw = _pca_major_yaw(src_pts, min_ratio=1.35)
                if myaw is not None:
                    self.desired_finger_yaw = myaw + math.pi / 2.0
            elif self.grasp_xy is None:
                self.grasp_xy = np.array([-0.235, -0.075])
                self.grasp_z = 0.896

            if update_target:
                if tgt_pts is not None:
                    self.place_xy = _bbox_mid_xy(tgt_pts, 5.0, 95.0)
                    self.place_z = float(np.median(tgt_pts[:, 2])) + 0.055
                else:
                    self.place_xy = np.array([-0.235, 0.075])
                    self.place_z = 0.925

        elif self.task_type == "stack_cube":
            ws = (X > -0.32) & (X < -0.02) & (Y > -0.18) & (Y < 0.18) & (Z > 0.876) & (Z < 0.918)
            green_mask = ws & ((G - R) > 8.0) & ((G - B) > 8.0)
            src_pts = _largest_component_pts(green_mask, pts_w, min_px=40)

            yellow_mask = ws & (R > 160.0) & (G > 125.0) & ((R - B) > 45.0) & ((G - B) > 20.0)
            tgt_pts = _largest_component_pts(yellow_mask, pts_w, min_px=40)

            if src_pts is not None:
                z_top = np.percentile(src_pts[:, 2], 70)
                top_pts = src_pts[src_pts[:, 2] >= z_top]
                self.grasp_xy = _bbox_mid_xy(top_pts, 10.0, 90.0)
                self.grasp_z = 0.896
            elif self.grasp_xy is None:
                self.grasp_xy = np.array([-0.21, -0.05])
                self.grasp_z = 0.896

            if update_target:
                if tgt_pts is not None:
                    z_top = np.percentile(tgt_pts[:, 2], 70)
                    top_pts = tgt_pts[tgt_pts[:, 2] >= z_top]
                    self.place_xy = _bbox_mid_xy(top_pts, 10.0, 90.0)
                    self.place_z = float(np.median(top_pts[:, 2])) + 0.029
                else:
                    self.place_xy = np.array([-0.21, 0.05])
                    self.place_z = 0.929
            self.desired_finger_yaw = math.pi / 2.0

        else:  # eggplant_in_basket
            ws = (X > -0.35) & (X < 0.05) & (Y > -0.15) & (Y < 0.32) & (Z > 0.900) & (Z < 1.035)
            egg_mask = ws & (Z > 0.915) & (Z < 0.990) & ((B - G) > 35.0) & ((R - G) > 15.0) & (B > 65.0)
            src_pts = _largest_component_pts(egg_mask, pts_w, min_px=60)

            basket_mask = (
                ws
                & (Y > -0.14)
                & (Y < 0.14)
                & (Z > 0.905)
                & (Z < 1.030)
                & (R > 155.0)
                & (G > 135.0)
                & ((R - B) > 30.0)
                & ((G - B) > 20.0)
            )
            tgt_pts = _largest_component_pts(basket_mask, pts_w, min_px=200)

            if src_pts is not None:
                xy_raw = _bbox_mid_xy(src_pts, 8.0, 92.0)
                self.grasp_xy = xy_raw + np.array([-0.005, 0.0], dtype=np.float64)
                z_med = float(np.percentile(src_pts[:, 2], 50))
                self.grasp_z = max(z_med - 0.007, 0.943)
                myaw = _pca_major_yaw(src_pts, min_ratio=1.25)
                if myaw is not None:
                    self.desired_finger_yaw = myaw + math.pi / 2.0
            elif self.grasp_xy is None:
                self.grasp_xy = np.array([-0.12, 0.20])
                self.grasp_z = 0.946

            if update_target:
                if tgt_pts is not None:
                    self.place_xy = _bbox_mid_xy(tgt_pts, 5.0, 95.0) + np.array([-0.010, -0.008], dtype=np.float64)
                    self.place_z = 1.008
                else:
                    self.place_xy = np.array([-0.148, 0.022])
                    self.place_z = 1.008

        self.debug_info = {
            "task_type": self.task_type,
            "grasp_xy": np.round(self.grasp_xy, 4).tolist(),
            "grasp_z": round(self.grasp_z, 4),
            "place_xy": np.round(self.place_xy, 4).tolist(),
            "place_z": round(self.place_z, 4),
            "desired_finger_yaw_deg": round(math.degrees(self.desired_finger_yaw), 1),
            "retries": self.retries,
        }

    def _current_finger_yaw(self, tcp_quat: np.ndarray) -> float:
        R_tcp = _quat_wxyz_to_rotmat(tcp_quat)
        fy = R_tcp[:2, 1]
        return math.atan2(fy[1], fy[0])

    def _move_action(
        self,
        tcp_pose: np.ndarray,
        base_quat: np.ndarray,
        target_world: np.ndarray,
        gripper: float,
        kp: float = 1.05,
        max_step: float = 0.075,
        align_yaw: bool = False,
    ) -> np.ndarray:
        tcp_pos = tcp_pose[:3]
        dp_world = target_world - tcp_pos
        R_base = _quat_wxyz_to_rotmat(base_quat)
        dp_base = R_base.T @ dp_world
        cmd_xyz = np.clip(kp * dp_base, -max_step, max_step)

        rz = 0.0
        if align_yaw:
            cur_yaw = self._current_finger_yaw(tcp_pose[3:])
            yaw_err = _wrap_pi_half(self.desired_finger_yaw - cur_yaw)
            rz = float(np.clip(1.6 * yaw_err, -1.0, 1.0))

        return np.array([cmd_xyz[0], cmd_xyz[1], cmd_xyz[2], 0.0, 0.0, rz, gripper], dtype=np.float32)

    def _set_stage(self, new_stage: str) -> None:
        self.stage = new_stage
        self.stage_step = 0

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        if step == 0 or self.grasp_xy is None:
            self._detect_rgbd(obs, update_target=True)

        tcp_pose = obs["tcp_pose"]
        tcp_pos = tcp_pose[:3]
        base_quat = obs["base_pose"][3:]
        grip_w = float(np.mean(obs["qpos"][-2:]))
        self.stage_step += 1

        hover_z = max(self.grasp_z + 0.095, 0.99)
        if self.task_type == "eggplant_in_basket":
            lift_z = max(self.grasp_z + 0.135, self.place_z + 0.085, 1.095)
        else:
            lift_z = max(self.grasp_z + 0.090, self.place_z + 0.055, 0.995)

        if self.stage == "APPROACH":
            tgt = np.array([self.grasp_xy[0], self.grasp_xy[1], hover_z])
            xy_err = float(np.linalg.norm(tcp_pos[:2] - tgt[:2]))
            z_err = abs(tcp_pos[2] - tgt[2])
            yaw_err = abs(_wrap_pi_half(self.desired_finger_yaw - self._current_finger_yaw(tcp_pose[3:])))
            if (xy_err < 0.014 and z_err < 0.025 and yaw_err < 0.18) or self.stage_step >= 12:
                self._set_stage("DESCEND")
            return self._move_action(tcp_pose, base_quat, tgt, gripper=1.0, align_yaw=True)

        if self.stage == "DESCEND":
            tgt = np.array([self.grasp_xy[0], self.grasp_xy[1], self.grasp_z])
            err = float(np.linalg.norm(tcp_pos - tgt))
            if err < 0.009 or self.stage_step >= 10:
                self._set_stage("CLOSE")
            return self._move_action(tcp_pose, base_quat, tgt, gripper=1.0, kp=0.92, max_step=0.042, align_yaw=True)

        if self.stage == "CLOSE":
            tgt = np.array([self.grasp_xy[0], self.grasp_xy[1], self.grasp_z + 0.0015])
            if self.stage_step >= 6:
                self._set_stage("LIFT")
            return self._move_action(tcp_pose, base_quat, tgt, gripper=-1.0, kp=0.65, max_step=0.012, align_yaw=False)

        if self.stage == "LIFT":
            tgt = np.array([self.grasp_xy[0], self.grasp_xy[1], lift_z])
            if tcp_pos[2] > lift_z - 0.020 or self.stage_step >= 9:
                max_retry_step = 70 if self.task_type == "eggplant_in_basket" else 28
                if grip_w < 0.0156 and self.retries < 1 and step < max_retry_step:
                    self.retries += 1
                    self._detect_rgbd(obs, update_target=False)
                    self.grasp_z = max(self.grasp_z - 0.0015, 0.892)
                    self.debug_info["retries"] = self.retries
                    self._set_stage("APPROACH")
                    return self._move_action(tcp_pose, base_quat, tgt, gripper=1.0, kp=0.8, max_step=0.04)
                self._set_stage("TRANSPORT")
            # Gentle low-jerk vertical lift for thin objects
            l_max = 0.025 if self.task_type == "spoon_on_towel" else 0.036
            return self._move_action(tcp_pose, base_quat, tgt, gripper=-1.0, kp=0.82, max_step=l_max)

        if self.stage == "TRANSPORT":
            tgt = np.array([self.place_xy[0], self.place_xy[1], lift_z])
            xy_err = float(np.linalg.norm(tcp_pos[:2] - tgt[:2]))
            max_t_steps = 22 if self.task_type == "spoon_on_towel" else 16
            if xy_err < 0.014 or self.stage_step >= max_t_steps:
                self._set_stage("PLACE_LOWER")
            if self.task_type == "spoon_on_towel":
                # Smooth acceleration ramp prevents lateral slip of the thin spoon handle
                ramp = min(1.0, self.stage_step / 4.0)
                t_max = 0.014 + 0.014 * ramp
                return self._move_action(tcp_pose, base_quat, tgt, gripper=-1.0, kp=0.72, max_step=t_max)
            ramp = min(1.0, self.stage_step / 3.0)
            t_max = 0.026 + 0.028 * ramp
            return self._move_action(tcp_pose, base_quat, tgt, gripper=-1.0, kp=0.88, max_step=t_max)

        if self.stage == "PLACE_LOWER":
            tgt = np.array([self.place_xy[0], self.place_xy[1], self.place_z])
            err = float(np.linalg.norm(tcp_pos - tgt))
            if err < 0.014 or self.stage_step >= 9:
                self._set_stage("RELEASE")
            return self._move_action(tcp_pose, base_quat, tgt, gripper=-1.0, kp=0.90, max_step=0.040)

        if self.stage == "RELEASE":
            tgt = np.array([self.place_xy[0], self.place_xy[1], self.place_z])
            if self.stage_step >= 3:
                self._set_stage("RETREAT")
            return self._move_action(tcp_pose, base_quat, tgt, gripper=1.0, kp=0.4, max_step=0.01)

        # RETREAT
        tgt = np.array([self.place_xy[0], self.place_xy[1], lift_z])
        return self._move_action(tcp_pose, base_quat, tgt, gripper=1.0, kp=1.0, max_step=0.07)
