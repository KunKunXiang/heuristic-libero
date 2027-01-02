"""Stage 1 Privileged Policy v1 for SimplerEnv WidowX BridgeData.

Uses privileged object poses ONLY to establish control dynamics, grasp geometry,
and evaluation harness baseline before transitioning to Stage 2 pure-vision RGB-D.
"""

from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np

POLICY_META = {
    "version": "stage1_privileged_v1",
    "mode": "privileged_state",
    "description": "Fast 6-stage top-down pick-and-place FSM in robot base frame with gripper jaw alignment.",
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


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class Policy:
    def __init__(self, task_language: str = "", task_id: int = 0, task_name: str = ""):
        self.task_language = task_language
        self.task_id = task_id
        self.task_name = task_name
        self.stage = "APPROACH"
        self.stage_step = 0
        self.debug_info: Dict[str, Any] = {}
        self.grasp_xy: np.ndarray | None = None
        self.grasp_z: float = 0.88
        self.place_xy: np.ndarray | None = None
        self.place_z: float = 0.90
        self.desired_yaw: float = 0.0

    def _compute_targets(self, obs: Dict[str, Any]) -> None:
        priv = obs["privileged"]
        src_p = priv["source_pos"]
        src_q = priv["source_quat"]
        src_b = priv["source_bbox"]
        tgt_p = priv["target_pos"]
        tgt_b = priv["target_bbox"]

        self.grasp_xy = src_p[:2].copy()
        self.place_xy = tgt_p[:2].copy()

        # Grasp height: near object center, slightly biased down for thin objects (spoon/carrot)
        if self.task_id == 0:  # spoon
            self.grasp_z = float(src_p[2]) + 0.005
            self.place_z = float(tgt_p[2]) + 0.045
        elif self.task_id == 1:  # carrot
            self.grasp_z = float(src_p[2]) + 0.005
            self.place_z = float(tgt_p[2]) + 0.050
        elif self.task_id == 2:  # stack green cube on yellow cube
            self.grasp_z = float(src_p[2]) + 0.002
            self.place_z = float(tgt_p[2]) + float(tgt_b[2]) * 0.5 + float(src_b[2]) * 0.5 + 0.012
        else:  # eggplant in basket
            self.grasp_z = float(src_p[2]) + 0.005
            self.place_z = float(tgt_p[2]) + 0.065

        # Align gripper yaw perpendicular to object's longest XY axis
        if src_b[0] > src_b[1] * 1.3 or src_b[1] > src_b[0] * 1.3:
            # Object's major axis in world XY
            R_obj = _quat_wxyz_to_rotmat(src_q)
            axis_x = R_obj[:2, 0]
            axis_y = R_obj[:2, 1]
            # Use world bbox extent to infer whether major axis is along X or Y
            if src_b[0] >= src_b[1]:
                major_yaw = math.atan2(axis_x[1], axis_x[0]) if np.linalg.norm(axis_x) > 1e-3 else 0.0
            else:
                major_yaw = math.atan2(axis_y[1], axis_y[0]) if np.linalg.norm(axis_y) > 1e-3 else math.pi / 2.0
            # Keep yaw within [-pi/2, pi/2] due to 2-finger symmetry
            while major_yaw > math.pi / 2.0:
                major_yaw -= math.pi
            while major_yaw < -math.pi / 2.0:
                major_yaw += math.pi
            self.desired_yaw = major_yaw
        else:
            self.desired_yaw = 0.0

    def _move_action(
        self,
        tcp_pos: np.ndarray,
        base_quat: np.ndarray,
        target_world: np.ndarray,
        gripper: float,
        kp: float = 1.45,
        max_step: float = 0.085,
        rz: float = 0.0,
    ) -> np.ndarray:
        dp_world = target_world - tcp_pos
        R_base = _quat_wxyz_to_rotmat(base_quat)
        dp_base = R_base.T @ dp_world
        cmd_xyz = np.clip(kp * dp_base, -max_step, max_step)
        return np.array([cmd_xyz[0], cmd_xyz[1], cmd_xyz[2], 0.0, 0.0, rz, gripper], dtype=np.float32)

    def _set_stage(self, new_stage: str) -> None:
        self.stage = new_stage
        self.stage_step = 0

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        if step == 0 or self.grasp_xy is None:
            self._compute_targets(obs)

        tcp_pos = obs["tcp_pose"][:3]
        base_quat = obs["base_pose"][3:]
        qpos = obs["qpos"]
        self.stage_step += 1

        # Refresh source xy during APPROACH/DESCEND in case object settled
        if self.stage in ("APPROACH", "DESCEND"):
            src_p = obs["privileged"]["source_pos"]
            self.grasp_xy = src_p[:2].copy()
        if self.stage in ("TRANSPORT", "PLACE_LOWER"):
            tgt_p = obs["privileged"]["target_pos"]
            self.place_xy = tgt_p[:2].copy()

        hover_z = max(self.grasp_z + 0.10, 0.99)
        lift_z = max(self.grasp_z + 0.11, self.place_z + 0.07, 1.01)

        if self.stage == "APPROACH":
            tgt = np.array([self.grasp_xy[0], self.grasp_xy[1], hover_z])
            xy_err = float(np.linalg.norm(tcp_pos[:2] - tgt[:2]))
            z_err = abs(tcp_pos[2] - tgt[2])
            if (xy_err < 0.015 and z_err < 0.025) or self.stage_step >= 12:
                self._set_stage("DESCEND")
            return self._move_action(tcp_pos, base_quat, tgt, gripper=1.0)

        if self.stage == "DESCEND":
            tgt = np.array([self.grasp_xy[0], self.grasp_xy[1], self.grasp_z])
            err = float(np.linalg.norm(tcp_pos - tgt))
            if err < 0.012 or self.stage_step >= 10:
                self._set_stage("CLOSE")
            return self._move_action(tcp_pos, base_quat, tgt, gripper=1.0, kp=1.35, max_step=0.06)

        if self.stage == "CLOSE":
            tgt = np.array([self.grasp_xy[0], self.grasp_xy[1], self.grasp_z])
            if self.stage_step >= 4:
                self._set_stage("LIFT")
            return self._move_action(tcp_pos, base_quat, tgt, gripper=-1.0, kp=1.0, max_step=0.02)

        if self.stage == "LIFT":
            tgt = np.array([self.grasp_xy[0], self.grasp_xy[1], lift_z])
            if tcp_pos[2] > lift_z - 0.025 or self.stage_step >= 8:
                self._set_stage("TRANSPORT")
            return self._move_action(tcp_pos, base_quat, tgt, gripper=-1.0)

        if self.stage == "TRANSPORT":
            tgt = np.array([self.place_xy[0], self.place_xy[1], lift_z])
            xy_err = float(np.linalg.norm(tcp_pos[:2] - tgt[:2]))
            if xy_err < 0.015 or self.stage_step >= 14:
                self._set_stage("PLACE_LOWER")
            return self._move_action(tcp_pos, base_quat, tgt, gripper=-1.0)

        if self.stage == "PLACE_LOWER":
            tgt = np.array([self.place_xy[0], self.place_xy[1], self.place_z])
            err = float(np.linalg.norm(tcp_pos - tgt))
            if err < 0.015 or self.stage_step >= 10:
                self._set_stage("RELEASE")
            return self._move_action(tcp_pos, base_quat, tgt, gripper=-1.0, kp=1.25, max_step=0.05)

        if self.stage == "RELEASE":
            tgt = np.array([self.place_xy[0], self.place_xy[1], self.place_z])
            if self.stage_step >= 3:
                self._set_stage("RETREAT")
            return self._move_action(tcp_pos, base_quat, tgt, gripper=1.0, kp=0.5, max_step=0.01)

        # RETREAT
        tgt = np.array([self.place_xy[0], self.place_xy[1], lift_z])
        return self._move_action(tcp_pos, base_quat, tgt, gripper=1.0)
