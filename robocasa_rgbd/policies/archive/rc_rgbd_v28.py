"""Pure-vision RGB-D Heuristic Learning policy v28 for RoboCasa365 (OpenMicrowave).

100% real-world pure RGB-D + proprioception/odometry (ZERO privileged coords):
- Fixes the exact root cause discovered on `v24` (`44/50 = 88.0%`) `ep=16`:
  - When `PULL` slipped early and triggered `HIGH_SCAN`, `PULL` had already
    backed the mobile base up by ~0.25 m, and `HIGH_SCAN` held `base_mode=-1.0`
    without driving back forward — leaving the 2nd grasp attempt 17 cm short of
    the handle (out of arm reach)!
  - `v28` drives the mobile base forward during `HIGH_SCAN` until
    `dx_base = dot(hp - base_pos, fd) <= 0.65 m` (capped at 22 steps) before
    re-running `detect_mic_handle_v18(obs)` and `APPROACH -> SEAT -> CLOSE -> PULL`.
  - Also gives `APPROACH` up to 42 steps (instead of 32) so low countertop
    microwaves finish aligning in Z before `SEAT` advances into the handle.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from policies.rc_rgbd_v8 import _quat_xyzw_to_rotmat
from policies.rc_rgbd_v18 import detect_mic_handle_v18

POLICY_META = {
    "version": "rc_rgbd_v28",
    "mode": "pure_rgbd_strip_privileged",
    "description": "v24 + HIGH_SCAN odometry forward positioning (dx_base<=0.65m) so re-grasps are always within arm reach.",
}


class Policy:
    def __init__(self, task_name: str = "", lang: str = ""):
        self.task_name = task_name
        self.lang = lang
        self.stage = "INIT"
        self.stage_step = 0
        self.slip_count = 0
        self.regrasped = False
        self.torso_cmd = 0.0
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
                z_loc = float(self.handle_pos[2] - base_pos[2])
                self.torso_cmd = 0.55 if z_loc > 0.84 else 0.0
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

        # Active perception: drive base back within arm reach (<=0.65m) and re-scan handle
        if self.stage == "HIGH_SCAN":
            dx_base = float(np.dot(hp - base_pos, fd))
            need_fwd = dx_base > 0.65
            if (not need_fwd and self.stage_step >= 12) or self.stage_step >= 24:
                hp_new = detect_mic_handle_v18(obs)
                if hp_new is not None:
                    self.handle_pos = hp_new
                else:
                    self.handle_pos = hp + fd * 0.015 + np.array([0.0, 0.0, 0.08])
                self._set_stage("APPROACH")
            tgt = hp - fd * 0.22
            return self._arm_act(
                to_local(tgt),
                obs,
                grip=-1.0,
                torso=self.torso_cmd,
                gain=12.0,
                base_vx=0.55 if need_fwd else 0.0,
                base_mode=1.0 if need_fwd else -1.0,
            )

        if self.stage == "APPROACH":
            tgt = hp - fd * 0.12
            if np.linalg.norm(eef - tgt) < 0.04 or self.stage_step > 42:
                self._set_stage("SEAT")
            return self._arm_act(to_local(tgt), obs, grip=-1.0, torso=self.torso_cmd, gain=16.0, base_mode=-1.0)

        if self.stage == "SEAT":
            tgt = hp + fd * 0.025
            if np.linalg.norm(eef - tgt) < 0.03 or self.stage_step > 28:
                self._set_stage("CLOSE")
            return self._arm_act(to_local(tgt), obs, grip=-1.0, torso=self.torso_cmd, gain=14.0, base_mode=-1.0)

        if self.stage == "CLOSE":
            if self.stage_step >= 14:
                gq = obs["gripper_qpos"]
                g_width = float(abs(gq[0] - gq[1]))
                if g_width < 0.008 and not self.regrasped:
                    self.regrasped = True
                    self.torso_cmd = 0.85
                    self._set_stage("HIGH_SCAN")
                else:
                    self.slip_count = 0
                    self._set_stage("PULL")
            return self._arm_act(to_local(hp), obs, grip=1.0, torso=self.torso_cmd, gain=8.0, base_mode=-1.0)

        if self.stage == "PULL":
            gq = obs["gripper_qpos"]
            g_width = float(abs(gq[0] - gq[1]))
            if g_width < 0.008:
                self.slip_count += 1
            else:
                self.slip_count = 0
            if self.stage_step <= 15 and self.slip_count >= 5 and not self.regrasped:
                self.regrasped = True
                self._set_stage("HIGH_SCAN")
            elif (self.stage_step >= 22 and self.slip_count >= 8) or self.stage_step >= 60:
                self._set_stage("HOOK_CLEAR")
            tgt = hp - fd * 0.62 + ld * 0.36
            return self._arm_act(
                to_local(tgt), obs, grip=1.0, torso=self.torso_cmd, gain=16.0, base_vx=-0.45, base_mode=1.0
            )

        # Stage 2: Strafe-before-advance chassis-safe inside-gap sweep
        if self.stage == "HOOK_CLEAR":
            tgt = hp - fd * 0.48 - ld * 0.22
            if np.linalg.norm(eef - tgt) < 0.055 or self.stage_step >= 14:
                self._set_stage("HOOK_STRAFE")
            return self._arm_act(to_local(tgt), obs, grip=-1.0, torso=self.torso_cmd, gain=16.0, base_mode=-1.0)

        if self.stage == "HOOK_STRAFE":
            dy_base = float(np.dot(hp - base_pos, ld))
            if dy_base >= 0.12 or self.stage_step >= 16:
                self._set_stage("HOOK_ADVANCE")
            tgt = hp - fd * 0.48 - ld * 0.22
            return self._arm_act(
                to_local(tgt), obs, grip=-1.0, torso=self.torso_cmd, gain=14.0, base_vx=0.0, base_vy=-0.55, base_mode=1.0
            )

        if self.stage == "HOOK_ADVANCE":
            dx_base = float(np.dot(hp - base_pos, fd))
            if dx_base <= 0.62 or self.stage_step >= 28:
                self._set_stage("HOOK_GAP")
            tgt = hp - fd * 0.32 - ld * 0.20
            return self._arm_act(
                to_local(tgt), obs, grip=-1.0, torso=self.torso_cmd, gain=14.0, base_vx=0.55, base_vy=0.0, base_mode=1.0
            )

        if self.stage == "HOOK_GAP":
            tgt = hp - fd * 0.08 - ld * 0.08
            if np.linalg.norm(eef - tgt) < 0.045 or self.stage_step >= 20:
                self._set_stage("HOOK_SWEEP")
            return self._arm_act(to_local(tgt), obs, grip=1.0, torso=self.torso_cmd, gain=16.0, base_mode=-1.0)

        # HOOK_SWEEP: sweep inside the 40-85 deg door arc (-fd*0.18) with base left-strafe
        tgt = hp - fd * 0.18 + ld * 0.85
        return self._arm_act(
            to_local(tgt), obs, grip=1.0, torso=self.torso_cmd, gain=16.0, base_vy=0.45, base_mode=1.0
        )
