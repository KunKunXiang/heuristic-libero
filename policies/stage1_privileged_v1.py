"""Stage 1 Privileged-State Heuristic Policy v1 for LIBERO-Spatial.

Experiment Mode: PRIVILEGED STATE (uses simulator object positions from obs).
No neural networks, no runtime LLM calls, pure geometric FSM + proportional control.

Key physical insight for Akita black bowl (outer diameter ~11.2 cm > Panda max jaw 8 cm):
- The gripper fingers open/close along the world Y-axis in the default top-down pose.
- Therefore we pinch the bowl's rim by offsetting EEF along +Y or -Y by ~0.048 m,
  descending so one finger enters inside the bowl and one stays outside, then closing.
"""

from __future__ import annotations

from typing import Any, Dict
import numpy as np

POLICY_META = {
    "version": "stage1_privileged_v1",
    "mode": "privileged_state",
    "description": "Top-down rim-pinch FSM with grasp verification and side-flip retry.",
    "params": {
        "rim_offset_y": 0.048,
        "hover_dz": 0.14,
        "grasp_dz": 0.036,
        "lift_clear_z": 0.16,
        "place_dz": 0.095,
        "kp_pos": 10.0,
        "kp_rot": 2.0,
        "close_steps": 16,
        "release_steps": 12,
        "retreat_dz": 0.14,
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


def _rotmat_error_axis_angle(R_cur: np.ndarray, R_des: np.ndarray) -> np.ndarray:
    R_err = R_des @ R_cur.T
    # Skew-symmetric extraction for small/moderate angles
    return 0.5 * np.array(
        [
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ],
        dtype=np.float64,
    )


class Policy:
    def __init__(self, task_language: str = "", task_id: int = 0) -> None:
        self.task_language = task_language
        self.task_id = task_id
        self.p = POLICY_META["params"]

        self.stage = "APPROACH_ABOVE"
        self.stage_step = 0
        self.retries = 0
        self.rim_sign = -1.0  # start with -Y rim, flip to +Y on retry

        self.target_R: np.ndarray | None = None
        self.grasp_bowl_z0: float = 0.0
        self.safe_z: float = 1.15
        self.grasp_xy: np.ndarray | None = None

    def _choose_rim_sign(self, obs: Dict[str, Any]) -> float:
        """Pick +Y or -Y rim side that has more clearance from nearby objects."""
        bowl = obs["akita_black_bowl_1_pos"]
        obstacles = []
        for k, v in obs.items():
            if k.endswith("_pos") and k not in ("akita_black_bowl_1_pos", "robot0_eef_pos"):
                obstacles.append(v)

        best_sign = -1.0
        best_min_dist = -1.0
        for sign in (-1.0, 1.0):
            cand = bowl[:2] + np.array([0.0, sign * self.p["rim_offset_y"]])
            min_d = 999.0
            for ob in obstacles:
                if abs(ob[2] - bowl[2]) < 0.08:
                    d = float(np.linalg.norm(cand - ob[:2]))
                    min_d = min(min_d, d)
            if min_d > best_min_dist:
                best_min_dist = min_d
                best_sign = sign
        return best_sign

    def _compute_action(
        self,
        eef_pos: np.ndarray,
        eef_quat: np.ndarray,
        target_pos: np.ndarray,
        grip_cmd: float,
        max_pos_cmd: float = 1.0,
    ) -> np.ndarray:
        pos_err = target_pos - eef_pos
        pos_cmd = np.clip(self.p["kp_pos"] * pos_err, -max_pos_cmd, max_pos_cmd)

        R_cur = _quat_to_rotmat_xyzw(eef_quat)
        if self.target_R is None:
            # Lock initial top-down orientation (fingers along Y)
            self.target_R = np.diag([1.0, -1.0, -1.0])
        rot_err = _rotmat_error_axis_angle(R_cur, self.target_R)
        rot_cmd = np.clip(self.p["kp_rot"] * rot_err, -0.5, 0.5)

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
        bowl_pos = obs["akita_black_bowl_1_pos"]
        plate_pos = obs["plate_1_pos"]

        if step == 0:
            self.rim_sign = self._choose_rim_sign(obs)
            self.safe_z = max(float(bowl_pos[2]), float(plate_pos[2])) + self.p["lift_clear_z"]
            self.safe_z = max(self.safe_z, 1.12)

        self.stage_step += 1
        rim_vec = np.array([0.0, self.rim_sign * self.p["rim_offset_y"], 0.0])

        if self.stage == "APPROACH_ABOVE":
            target = bowl_pos + rim_vec + np.array([0.0, 0.0, self.p["hover_dz"]])
            target[2] = max(target[2], self.safe_z)
            if np.linalg.norm(eef_pos[:2] - target[:2]) < 0.015 and abs(eef_pos[2] - target[2]) < 0.025:
                self.grasp_xy = (bowl_pos[:2] + rim_vec[:2]).copy()
                self.grasp_bowl_z0 = float(bowl_pos[2])
                self._transition("DESCEND")
            elif self.stage_step > 60:
                self.grasp_xy = (bowl_pos[:2] + rim_vec[:2]).copy()
                self.grasp_bowl_z0 = float(bowl_pos[2])
                self._transition("DESCEND")
            return self._compute_action(eef_pos, eef_quat, target, grip_cmd=-1.0)

        if self.stage == "DESCEND":
            # Track bowl xy lightly in case it shifted slightly
            gx, gy = bowl_pos[0], bowl_pos[1] + self.rim_sign * self.p["rim_offset_y"]
            target = np.array([gx, gy, bowl_pos[2] + self.p["grasp_dz"]])
            if np.linalg.norm(eef_pos - target) < 0.012 or self.stage_step > 40:
                self.grasp_xy = np.array([gx, gy])
                self.grasp_bowl_z0 = float(bowl_pos[2])
                self._transition("CLOSE")
            return self._compute_action(eef_pos, eef_quat, target, grip_cmd=-1.0, max_pos_cmd=0.6)

        if self.stage == "CLOSE":
            target = np.array([self.grasp_xy[0], self.grasp_xy[1], self.grasp_bowl_z0 + self.p["grasp_dz"]])
            if self.stage_step >= self.p["close_steps"]:
                self._transition("LIFT")
            return self._compute_action(eef_pos, eef_quat, target, grip_cmd=1.0, max_pos_cmd=0.3)

        if self.stage == "LIFT":
            lift_z = max(self.safe_z, self.grasp_bowl_z0 + self.p["lift_clear_z"])
            target = np.array([self.grasp_xy[0], self.grasp_xy[1], lift_z])
            if abs(eef_pos[2] - lift_z) < 0.02 or self.stage_step > 35:
                # Verify grasp: did the bowl lift with the gripper?
                if float(bowl_pos[2]) - self.grasp_bowl_z0 < 0.04 and self.retries < 2:
                    self.retries += 1
                    self.rim_sign = -self.rim_sign
                    self._transition("RECOVER")
                else:
                    self._transition("TRANSPORT")
            return self._compute_action(eef_pos, eef_quat, target, grip_cmd=1.0, max_pos_cmd=0.7)

        if self.stage == "RECOVER":
            target = np.array([eef_pos[0], eef_pos[1], self.safe_z])
            if self.stage_step >= 10:
                self._transition("APPROACH_ABOVE")
            return self._compute_action(eef_pos, eef_quat, target, grip_cmd=-1.0)

        if self.stage == "TRANSPORT":
            # Compensate for rim offset so bowl CENTER lands over plate CENTER!
            place_xy = plate_pos[:2] + np.array([0.0, self.rim_sign * self.p["rim_offset_y"]])
            target = np.array([place_xy[0], place_xy[1], self.safe_z])
            # Detect mid-transport drop
            if float(bowl_pos[2]) < self.grasp_bowl_z0 + 0.025 and self.retries < 2:
                self.retries += 1
                self.rim_sign = -self.rim_sign
                self._transition("RECOVER")
                return self._compute_action(eef_pos, eef_quat, target, grip_cmd=-1.0)

            if np.linalg.norm(eef_pos[:2] - target[:2]) < 0.015 or self.stage_step > 70:
                self._transition("LOWER_PLACE")
            return self._compute_action(eef_pos, eef_quat, target, grip_cmd=1.0, max_pos_cmd=0.8)

        if self.stage == "LOWER_PLACE":
            place_xy = plate_pos[:2] + np.array([0.0, self.rim_sign * self.p["rim_offset_y"]])
            target = np.array([place_xy[0], place_xy[1], plate_pos[2] + self.p["place_dz"]])
            if abs(eef_pos[2] - target[2]) < 0.015 or self.stage_step > 40:
                self._transition("RELEASE")
            return self._compute_action(eef_pos, eef_quat, target, grip_cmd=1.0, max_pos_cmd=0.5)

        if self.stage == "RELEASE":
            place_xy = plate_pos[:2] + np.array([0.0, self.rim_sign * self.p["rim_offset_y"]])
            target = np.array([place_xy[0], place_xy[1], plate_pos[2] + self.p["place_dz"]])
            if self.stage_step >= self.p["release_steps"]:
                self._transition("RETREAT")
            return self._compute_action(eef_pos, eef_quat, target, grip_cmd=-1.0, max_pos_cmd=0.2)

        # RETREAT
        place_xy = plate_pos[:2] + np.array([0.0, self.rim_sign * self.p["rim_offset_y"]])
        target = np.array([place_xy[0], place_xy[1], plate_pos[2] + self.p["place_dz"] + self.p["retreat_dz"]])
        return self._compute_action(eef_pos, eef_quat, target, grip_cmd=-1.0, max_pos_cmd=0.7)
