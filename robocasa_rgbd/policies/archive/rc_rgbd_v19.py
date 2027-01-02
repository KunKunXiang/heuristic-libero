"""Pure-vision RGB-D Heuristic Learning policy v19 for RoboCasa365 (OpenMicrowave).

100% real-world pure RGB-D + proprioception/odometry (ZERO privileged coords):
- Fixes the two exact physical causes of `v18` (`16/20 = 80%`) `HOOK_SWEEP` misses:
  1. Odometry-closed-loop `HOOK_ADVANCE`: `PULL` backs the mobile base up by
     0.40-0.85 m depending on when the gripper slips, so a fixed 12-step forward
     timer left the robot stranded 0.60 m back (out of arm reach!). `v19` drives
     forward (`base_vx=+0.55`) until `(hp - base_pos) · fd <= 0.64 m` while
     strafing right (`base_vy=-0.35`) to stay clear of the open door.
  2. Inside-arc `HOOK_SWEEP`: sweeps at `hp - fd*0.18 + ld*0.85` (staying inside
     the 45-85 deg door swing plane instead of pulling back to `-fd*0.38` in
     mid-air) with `base_vy=+0.45`, reliably pushing any half-open door to 90 deg.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from policies.rc_rgbd_v8 import _quat_xyzw_to_rotmat
from policies.rc_rgbd_v18 import detect_mic_handle_v18

POLICY_META = {
    "version": "rc_rgbd_v19",
    "mode": "pure_rgbd_strip_privileged",
    "description": "v18 + odometry-closed-loop HOOK_ADVANCE (reach<=0.64m) + inside-arc HOOK_SWEEP (-fd*0.18).",
}


class Policy:
    def __init__(self, task_name: str = "", lang: str = ""):
        self.task_name = task_name
        self.lang = lang
        self.stage = "INIT"
        self.stage_step = 0
        self.slip_count = 0
        self.regrasped = False
        self.handle_pos: Optional[np.ndarray] = None
        self.fwd_dir_w: Optional[np.ndarray] = None
        self.left_dir_w: Optional[np.ndarray] = None

    def _set_stage(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _arm_act(
        self,
        dp_local: np.ndarray,
        obs: Dict[str, Any],
        grip: float,
        torso: float = 0.0,
        gain: float = 16.0,
        base_vx: float = 0.0,
        base_vy: float = 0.0,
        base_mode: float = -1.0,
    ) -> np.ndarray:
        R_base = _quat_xyzw_to_rotmat(obs["base_quat"])
        R_eef = _quat_xyzw_to_rotmat(obs["eef_quat"])
        z_cur = R_base.T @ R_eef[:, 2]
        z_des = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        rot_err = np.cross(z_cur, z_des)
        act = np.zeros(12, dtype=np.float32)
        act[0:3] = np.clip(gain * dp_local, -1.0, 1.0)
        act[3:6] = np.clip(4.0 * rot_err, -1.0, 1.0)
        act[6] = torso
        act[7] = base_vx
        act[8] = base_vy
        act[10] = grip
        act[11] = base_mode
        return act

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        eef = obs["eef_pos"]
        base_pos = obs["base_pos"]
        R_base = _quat_xyzw_to_rotmat(obs["base_quat"])
        self.stage_step += 1

        if self.stage == "INIT":
            self._set_stage("BACKUP")

        if self.stage == "BACKUP":
            if self.stage_step >= 8:
                hp = detect_mic_handle_v18(obs)
                if hp is not None:
                    self.handle_pos = hp
                else:
                    self.handle_pos = base_pos + R_base @ np.array([0.50, -0.20, 0.65])
                self.fwd_dir_w = R_base[:, 0].copy()
                self.left_dir_w = R_base[:, 1].copy()
                self._set_stage("APPROACH")
            return self._arm_act(
                np.array([0.0, 0.0, 0.0]),
                obs,
                grip=-1.0,
                torso=0.0,
                gain=2.0,
                base_vx=-0.8,
                base_mode=1.0,
            )

        hp = self.handle_pos
        fd = self.fwd_dir_w
        ld = self.left_dir_w
        assert hp is not None and fd is not None and ld is not None

        def to_local(tgt_w: np.ndarray) -> np.ndarray:
            return R_base.T @ (tgt_w - eef)

        if self.stage == "APPROACH":
            tgt = hp - fd * 0.12
            if np.linalg.norm(eef - tgt) < 0.04 or self.stage_step > 55:
                self._set_stage("SEAT")
            return self._arm_act(to_local(tgt), obs, grip=-1.0, torso=0.0, gain=16.0, base_mode=-1.0)

        if self.stage == "SEAT":
            tgt = hp + fd * 0.025
            if np.linalg.norm(eef - tgt) < 0.03 or self.stage_step > 45:
                self._set_stage("CLOSE")
            return self._arm_act(to_local(tgt), obs, grip=-1.0, torso=0.0, gain=14.0, base_mode=-1.0)

        if self.stage == "CLOSE":
            if self.stage_step >= 18:
                gq = obs["gripper_qpos"]
                g_width = float(abs(gq[0] - gq[1]))
                if g_width < 0.008 and not self.regrasped:
                    self.regrasped = True
                    self.handle_pos = hp + fd * 0.02 + np.array([0.0, 0.0, 0.04])
                    self._set_stage("APPROACH")
                else:
                    self.slip_count = 0
                    self._set_stage("PULL")
            return self._arm_act(to_local(hp), obs, grip=1.0, torso=0.0, gain=8.0, base_mode=-1.0)

        if self.stage == "PULL":
            gq = obs["gripper_qpos"]
            g_width = float(abs(gq[0] - gq[1]))
            if g_width < 0.008:
                self.slip_count += 1
            else:
                self.slip_count = 0
            if (self.stage_step >= 22 and self.slip_count >= 10) or self.stage_step >= 80:
                self._set_stage("HOOK_CLEAR")
            tgt = hp - fd * 0.62 + ld * 0.36
            return self._arm_act(to_local(tgt), obs, grip=1.0, torso=0.0, gain=16.0, base_vx=-0.45, base_mode=1.0)

        # Stage 2: Odometry-closed-loop chassis-safe inside-gap sweep
        if self.stage == "HOOK_CLEAR":
            tgt = hp - fd * 0.42 - ld * 0.20
            if np.linalg.norm(eef - tgt) < 0.055 or self.stage_step >= 18:
                self._set_stage("HOOK_ADVANCE")
            return self._arm_act(to_local(tgt), obs, grip=-1.0, torso=0.0, gain=16.0, base_mode=-1.0)

        if self.stage == "HOOK_ADVANCE":
            dx_base = float(np.dot(hp - base_pos, fd))
            dy_base = float(np.dot(hp - base_pos, ld))
            if dx_base <= 0.64 or self.stage_step >= 48:
                self._set_stage("HOOK_GAP")
            bvy = -0.35 if dy_base < 0.06 else 0.0
            tgt = hp - fd * 0.32 - ld * 0.18
            return self._arm_act(
                to_local(tgt), obs, grip=-1.0, torso=0.0, gain=14.0, base_vx=0.55, base_vy=bvy, base_mode=1.0
            )

        if self.stage == "HOOK_GAP":
            tgt = hp - fd * 0.08 - ld * 0.06
            if np.linalg.norm(eef - tgt) < 0.045 or self.stage_step >= 28:
                self._set_stage("HOOK_SWEEP")
            return self._arm_act(to_local(tgt), obs, grip=1.0, torso=0.0, gain=16.0, base_mode=-1.0)

        # HOOK_SWEEP: sweep inside the 45-85 deg door arc (-fd*0.18) with base left-strafe
        tgt = hp - fd * 0.18 + ld * 0.85
        return self._arm_act(to_local(tgt), obs, grip=1.0, torso=0.0, gain=16.0, base_vy=0.45, base_mode=1.0)
