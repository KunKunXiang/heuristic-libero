"""Pure-vision RGB-D Heuristic Learning policy v17 for RoboCasa365 (OpenMicrowave).

100% real-world two-stage door opening (ZERO privileged coords):
1. Pure 3D vertical-bar handle detection (`detect_mic_handle_v12`) after 8-step
   `BACKUP`, followed by `APPROACH -> SEAT -> CLOSE -> PULL` (identical to `v14`).
2. Proprioceptive slip detection during `PULL`:
   - Monitors `gripper_width = |gripper_qpos[0] - gripper_qpos[1]|`.
   - Never interrupts a still-holding `PULL` (preserving slow 130-157 step wins).
   - Once the gripper slips off the handle (`gripper_width < 0.008` for 10 steps
     after `PULL` step 22, or timeout at step 85), executes a collision-free
     right-clearance inside-gap sweep:
     a. `HOOK_CLEAR`: move arm to the right clearance (`hp - fd*0.42 - ld*0.20`),
        completely clear of a 45-75 deg open door so it can never slam it shut.
     b. `HOOK_ADVANCE`: drive mobile base forward (`base_vx=+0.55`) while keeping
        the arm parked in the right clearance (`hp - fd*0.30 - ld*0.20`).
     c. `HOOK_GAP`: slide closed fist forward into the open microwave cavity gap
        (`hp - fd*0.06 - ld*0.10`), behind the inside face of the open door.
     d. `HOOK_SWEEP`: sweep arm smoothly LEFT & BACK (`hp - fd*0.38 + ld*0.78`)
        while strafing the mobile base LEFT (`base_vy=+0.42`, `base_mode=1.0`),
        pushing the inside of the door past 90 deg (`-1.57 rad`).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from policies.rc_rgbd_v8 import _quat_xyzw_to_rotmat
from policies.rc_rgbd_v12 import detect_mic_handle_v12

POLICY_META = {
    "version": "rc_rgbd_v17",
    "mode": "pure_rgbd_strip_privileged",
    "description": "v14 3D handle detector + proprioceptive slip-triggered right-clearance inside-gap sweep with base strafe.",
}


class Policy:
    def __init__(self, task_name: str = "", lang: str = ""):
        self.task_name = task_name
        self.lang = lang
        self.stage = "INIT"
        self.stage_step = 0
        self.slip_count = 0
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
                hp = detect_mic_handle_v12(obs)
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
            if (self.stage_step >= 22 and self.slip_count >= 10) or self.stage_step >= 85:
                self._set_stage("HOOK_CLEAR")
            tgt = hp - fd * 0.62 + ld * 0.36
            return self._arm_act(to_local(tgt), obs, grip=1.0, torso=0.0, gain=16.0, base_vx=-0.45, base_mode=1.0)

        # Stage 2: Collision-free right-clearance inside-gap sweep
        if self.stage == "HOOK_CLEAR":
            tgt = hp - fd * 0.42 - ld * 0.20
            if np.linalg.norm(eef - tgt) < 0.055 or self.stage_step >= 18:
                self._set_stage("HOOK_ADVANCE")
            return self._arm_act(to_local(tgt), obs, grip=-1.0, torso=0.0, gain=16.0, base_mode=-1.0)

        if self.stage == "HOOK_ADVANCE":
            if self.stage_step >= 16:
                self._set_stage("HOOK_GAP")
            tgt = hp - fd * 0.30 - ld * 0.20
            return self._arm_act(to_local(tgt), obs, grip=-1.0, torso=0.0, gain=14.0, base_vx=0.55, base_mode=1.0)

        if self.stage == "HOOK_GAP":
            tgt = hp - fd * 0.06 - ld * 0.10
            if np.linalg.norm(eef - tgt) < 0.045 or self.stage_step >= 28:
                self._set_stage("HOOK_SWEEP")
            return self._arm_act(to_local(tgt), obs, grip=1.0, torso=0.0, gain=16.0, base_mode=-1.0)

        # HOOK_SWEEP: push inside of the open door LEFT & BACK with base left-strafe
        tgt = hp - fd * 0.38 + ld * 0.78
        return self._arm_act(to_local(tgt), obs, grip=1.0, torso=0.0, gain=16.0, base_vy=0.42, base_mode=1.0)
