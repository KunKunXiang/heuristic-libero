"""Stage 1 Privileged Policy v2 for SimplerEnv WidowX BridgeData.

Fixes from v1 failure diagnosis:
1. Active closed-loop gripper yaw control: aligns finger-opening axis (R_tcp[:, 1])
   perpendicular to elongated objects' major axis (fixes all 90-deg rotated spoon/carrot/eggplant).
2. Table-clearance-safe grasp_z (>= 0.893 on table_v1): prevents finger tips from jamming
   into the table surface during CLOSE (fixes Spoon 1/12 and Cube ep 3-5).
3. Lower proportional gain (kp=1.05) to eliminate XY overshoot and speed up convergence.
"""

from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np

POLICY_META = {
    "version": "stage1_privileged_v2",
    "mode": "privileged_state",
    "description": "6-stage FSM with active yaw alignment, table-safe grasp Z, and damped PD tracking.",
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
    """Wrap angle error to [-pi/2, pi/2] (exploiting 2-finger symmetry)."""
    a = (a + math.pi) % (2.0 * math.pi) - math.pi
    if a > math.pi / 2.0:
        a -= math.pi
    elif a < -math.pi / 2.0:
        a += math.pi
    return a


class Policy:
    def __init__(self, task_language: str = "", task_id: int = 0, task_name: str = ""):
        self.task_language = task_language
        self.task_id = task_id
        self.task_name = task_name
        self.stage = "APPROACH"
        self.stage_step = 0
        self.debug_info: Dict[str, Any] = {}
        self.grasp_xy: np.ndarray | None = None
        self.grasp_z: float = 0.895
        self.place_xy: np.ndarray | None = None
        self.place_z: float = 0.915
        self.desired_finger_yaw: float = math.pi / 2.0  # default: fingers open along world Y

    def _compute_targets(self, obs: Dict[str, Any]) -> None:
        priv = obs["privileged"]
        src_p = priv["source_pos"]
        src_q = priv["source_quat"]
        src_b = np.abs(priv["source_bbox"])
        tgt_p = priv["target_pos"]
        tgt_b = np.abs(priv["target_bbox"])

        self.grasp_xy = src_p[:2].copy()
        self.place_xy = tgt_p[:2].copy()

        # Table-clearance-safe grasp heights
        if self.task_id == 0:  # spoon (table z ~ 0.870, spoon center ~ 0.880)
            self.grasp_z = max(float(src_p[2]) + 0.014, 0.893)
            self.place_z = float(tgt_p[2]) + 0.050
        elif self.task_id == 1:  # carrot (table z ~ 0.870, carrot center ~ 0.888)
            self.grasp_z = max(float(src_p[2]) + 0.008, 0.895)
            self.place_z = float(tgt_p[2]) + 0.055
        elif self.task_id == 2:  # stack green cube on yellow cube (table z ~ 0.870, cube center ~ 0.885)
            self.grasp_z = max(float(src_p[2]) + 0.011, 0.895)
            self.place_z = float(tgt_p[2]) + float(tgt_b[2]) * 0.5 + float(src_b[2]) * 0.5 + 0.014
        else:  # eggplant in basket (sink surface ~ 0.914, eggplant center ~ 0.938)
            self.grasp_z = float(src_p[2]) + 0.008
            self.place_z = float(tgt_p[2]) + 0.070

        # Compute desired finger-opening axis perpendicular to object major axis
        if src_b[0] > src_b[1] * 1.25 or src_b[1] > src_b[0] * 1.25:
            # Find actual 3D principal horizontal axis from quaternion & bbox
            R_obj = _quat_wxyz_to_rotmat(src_q)
            # In SimplerEnv, episode_source_obj_bbox_world is the rotated local extents
            # Use whichever world axis (X or Y) has larger extent, refined by R_obj
            if src_b[0] >= src_b[1]:
                # Major axis near world X -> fingers should open along world Y (pi/2)
                # Find which local column of R_obj aligns best with world X
                dots = [abs(R_obj[0, c]) for c in range(3)]
                c_maj = int(np.argmax(dots))
                major_vec = R_obj[:2, c_maj]
            else:
                dots = [abs(R_obj[1, c]) for c in range(3)]
                c_maj = int(np.argmax(dots))
                major_vec = R_obj[:2, c_maj]
            major_yaw = math.atan2(major_vec[1], major_vec[0])
            self.desired_finger_yaw = major_yaw + math.pi / 2.0
        else:
            self.desired_finger_yaw = math.pi / 2.0

        self.debug_info["desired_finger_yaw_deg"] = round(math.degrees(self.desired_finger_yaw), 1)
        self.debug_info["grasp_z"] = round(self.grasp_z, 4)

    def _current_finger_yaw(self, tcp_quat: np.ndarray) -> float:
        R_tcp = _quat_wxyz_to_rotmat(tcp_quat)
        # Column 1 of ee_gripper_link is the finger-opening axis in world frame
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
            self._compute_targets(obs)

        tcp_pose = obs["tcp_pose"]
        tcp_pos = tcp_pose[:3]
        base_quat = obs["base_pose"][3:]
        self.stage_step += 1

        if self.stage in ("APPROACH", "DESCEND"):
            src_p = obs["privileged"]["source_pos"]
            self.grasp_xy = src_p[:2].copy()
        if self.stage in ("TRANSPORT", "PLACE_LOWER"):
            tgt_p = obs["privileged"]["target_pos"]
            self.place_xy = tgt_p[:2].copy()

        hover_z = max(self.grasp_z + 0.095, 0.99)
        lift_z = max(self.grasp_z + 0.105, self.place_z + 0.065, 1.01)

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
            if err < 0.010 or self.stage_step >= 10:
                self._set_stage("CLOSE")
            return self._move_action(tcp_pose, base_quat, tgt, gripper=1.0, kp=1.0, max_step=0.055, align_yaw=True)

        if self.stage == "CLOSE":
            tgt = np.array([self.grasp_xy[0], self.grasp_xy[1], self.grasp_z])
            if self.stage_step >= 5:
                self._set_stage("LIFT")
            return self._move_action(tcp_pose, base_quat, tgt, gripper=-1.0, kp=0.7, max_step=0.015, align_yaw=False)

        if self.stage == "LIFT":
            tgt = np.array([self.grasp_xy[0], self.grasp_xy[1], lift_z])
            if tcp_pos[2] > lift_z - 0.022 or self.stage_step >= 8:
                self._set_stage("TRANSPORT")
            return self._move_action(tcp_pose, base_quat, tgt, gripper=-1.0, kp=1.1, max_step=0.075)

        if self.stage == "TRANSPORT":
            tgt = np.array([self.place_xy[0], self.place_xy[1], lift_z])
            xy_err = float(np.linalg.norm(tcp_pos[:2] - tgt[:2]))
            if xy_err < 0.014 or self.stage_step >= 12:
                self._set_stage("PLACE_LOWER")
            return self._move_action(tcp_pose, base_quat, tgt, gripper=-1.0, kp=1.05, max_step=0.075)

        if self.stage == "PLACE_LOWER":
            tgt = np.array([self.place_xy[0], self.place_xy[1], self.place_z])
            err = float(np.linalg.norm(tcp_pos - tgt))
            if err < 0.014 or self.stage_step >= 9:
                self._set_stage("RELEASE")
            return self._move_action(tcp_pose, base_quat, tgt, gripper=-1.0, kp=1.0, max_step=0.05)

        if self.stage == "RELEASE":
            tgt = np.array([self.place_xy[0], self.place_xy[1], self.place_z])
            if self.stage_step >= 3:
                self._set_stage("RETREAT")
            return self._move_action(tcp_pose, base_quat, tgt, gripper=1.0, kp=0.4, max_step=0.01)

        # RETREAT
        tgt = np.array([self.place_xy[0], self.place_xy[1], lift_z])
        return self._move_action(tcp_pose, base_quat, tgt, gripper=1.0, kp=1.0, max_step=0.07)
