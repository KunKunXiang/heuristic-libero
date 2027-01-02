"""Stage 1/2 Privileged-State Heuristic Policy v2 for LIBERO-Spatial.

Experiment Mode: PRIVILEGED STATE (uses simulator object positions from obs).
No neural networks, no runtime LLM calls, pure geometric FSM + proportional control.

Improvements over v1 (driven by failure analysis on Tasks 3, 4, 6, 9):
1. 4-direction rim grasp candidates (+Y, -Y, +X, -X) with 90-deg wrist yaw for +-X,
   solving narrow drawer/cabinet-wall clearance (Task 4, Task 6).
2. Fast collision-stall detection during DESCEND: if EEF z stops descending while
   still >2.5 cm above target, immediately abort and cycle to the next rim direction.
3. Closed-loop bowl-to-plate centering during TRANSPORT and LOWER_PLACE, higher
   descent speed + generous timeout + lower release height (0.065 m) to eliminate
   high-drop bounces (Task 3, Task 9).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple
import numpy as np

POLICY_META = {
    "version": "stage1_privileged_v2",
    "mode": "privileged_state",
    "description": "4-direction yaw-aware rim-pinch FSM with stall detection and closed-loop placement.",
    "params": {
        "rim_offset": 0.048,
        "hover_dz": 0.14,
        "grasp_dz": 0.036,
        "lift_clear_z": 0.15,
        "place_bowl_dz": 0.032,
        "kp_pos": 10.0,
        "kp_rot": 2.5,
        "close_steps": 16,
        "release_steps": 10,
        "retreat_dz": 0.13,
        "stall_window": 10,
        "max_retries": 4,
    },
}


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
    """Top-down EEF rotation matrix with wrist rotated by `yaw` about world Z.
    At yaw=0, fingers open along world Y; at yaw=pi/2, fingers open along world X.
    """
    c, s = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R0 = np.diag([1.0, -1.0, -1.0])
    return Rz @ R0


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
    if norm < 1e-6:
        return np.zeros(3, dtype=np.float64)
    return (angle / norm) * axis


# Candidate rim directions: (dx_unit, dy_unit, yaw_rad, name)
RIM_CANDIDATES: List[Tuple[float, float, float, str]] = [
    (0.0, 1.0, 0.0, "+Y"),
    (0.0, -1.0, 0.0, "-Y"),
    (1.0, 0.0, math.pi / 2.0, "+X"),
    (-1.0, 0.0, math.pi / 2.0, "-X"),
]


class Policy:
    def __init__(self, task_language: str = "", task_id: int = 0) -> None:
        self.task_language = task_language
        self.task_id = task_id
        self.p = POLICY_META["params"]

        self.stage = "APPROACH_ABOVE"
        self.stage_step = 0
        self.retries = 0

        self.cand_order: List[Tuple[float, float, float, str]] = list(RIM_CANDIDATES)
        self.cand_idx = 0

        self.grasp_bowl_z0: float = 0.0
        self.safe_z: float = 1.15
        self.grasp_xy: np.ndarray | None = None
        self.eef_to_bowl_xy: np.ndarray = np.zeros(2, dtype=np.float64)
        self.eef_to_bowl_z: float = 0.04
        self.z_history: List[float] = []

    @property
    def cur_cand(self) -> Tuple[float, float, float, str]:
        return self.cand_order[self.cand_idx % len(self.cand_order)]

    def _rank_candidates(self, obs: Dict[str, Any]) -> List[Tuple[float, float, float, str]]:
        """Rank the 4 rim grasp directions by geometric clearance from objects & cabinet."""
        bowl = obs["akita_black_bowl_1_pos"]
        obstacles = []
        for k, v in obs.items():
            if k.endswith("_pos") and k not in ("akita_black_bowl_1_pos", "robot0_eef_pos"):
                obstacles.append(v)

        in_drawer_zone = (bowl[1] < -0.05) and (1.01 < bowl[2] < 1.11)
        near_cabinet_front = (bowl[1] < -0.02) and (bowl[2] <= 1.01)

        scored = []
        for cand in RIM_CANDIDATES:
            ux, uy, yaw, name = cand
            pt = bowl[:2] + self.p["rim_offset"] * np.array([ux, uy])
            min_d = 0.5
            for ob in obstacles:
                if abs(ob[2] - bowl[2]) < 0.08:
                    min_d = min(min_d, float(np.linalg.norm(pt - ob[:2])))
            score = min_d
            # Prefer default yaw=0 slightly on open tabletop for speed
            if yaw == 0.0:
                score += 0.02
            # Inside open drawer: X-axis is wide (19 cm), Y-axis is tight (drawer front/cabinet top)
            if in_drawer_zone:
                if name == "+X":
                    score += 0.50
                elif name == "-X":
                    score += 0.35
                else:
                    score -= 0.30
            # In front of cabinet on table: avoid -Y (cabinet overhang)
            if near_cabinet_front and name == "-Y":
                score -= 0.25
            scored.append((score, cand))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in scored]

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
        self.z_history = []

    def _next_candidate_recover(self) -> None:
        self.retries += 1
        self.cand_idx += 1
        self._transition("RECOVER")

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        eef_pos = obs["robot0_eef_pos"]
        eef_quat = obs["robot0_eef_quat"]
        bowl_pos = obs["akita_black_bowl_1_pos"]
        plate_pos = obs["plate_1_pos"]

        if step == 0:
            self.cand_order = self._rank_candidates(obs)
            self.cand_idx = 0
            self.safe_z = max(float(bowl_pos[2]), float(plate_pos[2])) + self.p["lift_clear_z"]
            self.safe_z = max(self.safe_z, 1.15)

        self.stage_step += 1
        ux, uy, yaw, _ = self.cur_cand
        rim_vec = np.array([ux * self.p["rim_offset"], uy * self.p["rim_offset"], 0.0])

        if self.stage == "APPROACH_ABOVE":
            target = bowl_pos + rim_vec + np.array([0.0, 0.0, self.p["hover_dz"]])
            target[2] = max(target[2], self.safe_z)
            # Check both position and yaw alignment before descending
            R_cur = _quat_to_rotmat_xyzw(eef_quat)
            rot_err_norm = float(np.linalg.norm(_rotmat_error_axis_angle(R_cur, _desired_topdown_rotmat(yaw))))
            pos_ok = np.linalg.norm(eef_pos[:2] - target[:2]) < 0.015 and abs(eef_pos[2] - target[2]) < 0.025
            if (pos_ok and rot_err_norm < 0.15) or self.stage_step > 55:
                self.grasp_xy = (bowl_pos[:2] + rim_vec[:2]).copy()
                self.grasp_bowl_z0 = float(bowl_pos[2])
                self._transition("DESCEND")
            return self._compute_action(eef_pos, eef_quat, target, yaw, grip_cmd=-1.0)

        if self.stage == "DESCEND":
            gx = bowl_pos[0] + ux * self.p["rim_offset"]
            gy = bowl_pos[1] + uy * self.p["rim_offset"]
            target_z = float(bowl_pos[2]) + self.p["grasp_dz"]
            target = np.array([gx, gy, target_z])
            self.z_history.append(float(eef_pos[2]))

            # Fast collision-stall detection: if EEF stops descending while still high above rim
            w = self.p["stall_window"]
            if (
                len(self.z_history) >= w
                and (self.z_history[-w] - self.z_history[-1]) < 0.004
                and (float(eef_pos[2]) - target_z) > 0.025
                and self.retries < self.p["max_retries"]
            ):
                self._next_candidate_recover()
                return self._compute_action(
                    eef_pos, eef_quat, np.array([eef_pos[0], eef_pos[1], self.safe_z]), yaw, grip_cmd=-1.0
                )

            if np.linalg.norm(eef_pos - target) < 0.012 or self.stage_step > 45:
                self.grasp_xy = np.array([gx, gy])
                self.grasp_bowl_z0 = float(bowl_pos[2])
                self._transition("CLOSE")
            return self._compute_action(eef_pos, eef_quat, target, yaw, grip_cmd=-1.0, max_pos_cmd=0.65)

        if self.stage == "CLOSE":
            target = np.array([self.grasp_xy[0], self.grasp_xy[1], self.grasp_bowl_z0 + self.p["grasp_dz"]])
            if self.stage_step >= self.p["close_steps"]:
                self._transition("LIFT")
            return self._compute_action(eef_pos, eef_quat, target, yaw, grip_cmd=1.0, max_pos_cmd=0.25)

        if self.stage == "LIFT":
            lift_z = max(self.safe_z, self.grasp_bowl_z0 + self.p["lift_clear_z"])
            target = np.array([self.grasp_xy[0], self.grasp_xy[1], lift_z])
            if abs(eef_pos[2] - lift_z) < 0.02 or self.stage_step > 35:
                if float(bowl_pos[2]) - self.grasp_bowl_z0 < 0.04 and self.retries < self.p["max_retries"]:
                    self._next_candidate_recover()
                else:
                    # Measure actual held offset between EEF and bowl center for closed-loop placement!
                    self.eef_to_bowl_xy = (eef_pos[:2] - bowl_pos[:2]).copy()
                    self.eef_to_bowl_z = float(eef_pos[2] - bowl_pos[2])
                    self._transition("TRANSPORT")
            return self._compute_action(eef_pos, eef_quat, target, yaw, grip_cmd=1.0, max_pos_cmd=0.75)

        if self.stage == "RECOVER":
            target = np.array([eef_pos[0], eef_pos[1], self.safe_z])
            if (abs(eef_pos[2] - self.safe_z) < 0.025 and self.stage_step >= 8) or self.stage_step >= 18:
                self._transition("APPROACH_ABOVE")
            return self._compute_action(eef_pos, eef_quat, target, yaw, grip_cmd=-1.0)

        if self.stage == "TRANSPORT":
            # Closed-loop: drive bowl center directly over plate center
            xy_err = plate_pos[:2] - bowl_pos[:2]
            target_xy = eef_pos[:2] + xy_err
            target = np.array([target_xy[0], target_xy[1], self.safe_z])

            if float(bowl_pos[2]) < self.grasp_bowl_z0 + 0.025 and self.retries < self.p["max_retries"]:
                self._next_candidate_recover()
                return self._compute_action(eef_pos, eef_quat, target, yaw, grip_cmd=-1.0)

            if float(np.linalg.norm(xy_err)) < 0.015 or self.stage_step > 75:
                self._transition("LOWER_PLACE")
            return self._compute_action(eef_pos, eef_quat, target, yaw, grip_cmd=1.0, max_pos_cmd=0.85)

        if self.stage == "LOWER_PLACE":
            # Keep bowl centered over plate while lowering gently
            xy_err = plate_pos[:2] - bowl_pos[:2]
            target_xy = eef_pos[:2] + xy_err
            bowl_target_z = float(plate_pos[2]) + self.p["place_bowl_dz"]
            z_err = bowl_target_z - float(bowl_pos[2])
            target_z = float(eef_pos[2]) + z_err
            target = np.array([target_xy[0], target_xy[1], target_z])

            # Fast descent while high, gentle near plate
            speed = 0.85 if abs(z_err) > 0.06 else 0.45
            if (abs(z_err) < 0.015 and float(np.linalg.norm(xy_err)) < 0.02) or self.stage_step > 95:
                self._transition("RELEASE")
            return self._compute_action(eef_pos, eef_quat, target, yaw, grip_cmd=1.0, max_pos_cmd=speed)

        if self.stage == "RELEASE":
            target = eef_pos.copy()
            if self.stage_step >= self.p["release_steps"]:
                self._transition("RETREAT")
            return self._compute_action(eef_pos, eef_quat, target, yaw, grip_cmd=-1.0, max_pos_cmd=0.15)

        # RETREAT
        target = np.array([eef_pos[0], eef_pos[1], plate_pos[2] + self.p["retreat_dz"] + 0.08])
        return self._compute_action(eef_pos, eef_quat, target, yaw, grip_cmd=-1.0, max_pos_cmd=0.75)
