"""Pure-vision RGB-D Heuristic Learning policy v5 for RoboCasa365 (PandaOmron 12-DOF).

Fixes from v4 diagnostics:
- In v4, the mobile robot spawned too close to the drawer (x_loc ~ 0.31 m) so
  pitching the gripper horizontal pushed the elbow back and left eef_z stuck
  ~27 cm above the handle!
- Verified PandaOmron base velocity sign: `act[7]=-1.0, act[11]=+1.0` backs the
  base straight up (`-0.435 m` in 15 steps with 0.000 m Y drift).
- v5 adds:
  1. `BACKUP` (8 steps): back mobile base up ~0.23 m while lowering torso
     (`act[10]=-1.0`) and pitching the wrist horizontally forward (`+x_loc`).
  2. Full arm-frame `APPROACH -> SEAT -> CLOSE -> PULL` (open) / `ALIGN -> PUSH` (close).
  3. Zero object coords, zero fixture coords, zero segmentation masks, zero neural nets.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from policies.rc_rgbd_v4 import _quat_xyzw_to_rotmat, detect_handle_local_v4

POLICY_META = {
    "version": "rc_rgbd_v5",
    "mode": "pure_rgbd_strip_privileged",
    "description": "Local-frame RGB-D handle detector + mobile-base backup + horizontal wrist pitch.",
}


class Policy:
    def __init__(self, task_name: str = "", lang: str = ""):
        self.task_name = task_name
        self.lang = lang
        self.stage = "INIT"
        self.stage_step = 0
        self.handle_pos: Optional[np.ndarray] = None
        self.fwd_dir_w: Optional[np.ndarray] = None

    def _set_stage(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _arm_act(
        self,
        dp_local: np.ndarray,
        obs: Dict[str, Any],
        grip: float,
        gain: float = 16.0,
        base_vx: float = 0.0,
        torso: float = 0.0,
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
        act[6] = grip
        act[7] = base_vx
        act[10] = torso
        act[11] = base_mode
        return act

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        eef = obs["eef_pos"]
        R_base = _quat_xyzw_to_rotmat(obs["base_quat"])
        self.stage_step += 1

        if step == 0 or self.handle_pos is None:
            hp = detect_handle_local_v4(obs, self.task_name, self.lang)
            if hp is not None:
                self.handle_pos = hp
                self.fwd_dir_w = R_base[:, 0].copy()
            else:
                self.handle_pos = eef + R_base[:, 0] * 0.30
                self.fwd_dir_w = R_base[:, 0].copy()

        hp = self.handle_pos
        fd = self.fwd_dir_w
        assert fd is not None
        is_close = "Close" in self.task_name

        def to_local(tgt_w: np.ndarray) -> np.ndarray:
            return R_base.T @ (tgt_w - eef)

        if self.stage == "INIT":
            self._set_stage("BACKUP")

        if self.stage == "BACKUP":
            if self.stage_step >= 8:
                self._set_stage("ALIGN" if is_close else "APPROACH")
            # Back mobile base up ~0.23 m and lower torso so arm unfolds cleanly
            return self._arm_act(
                np.array([0.0, 0.0, -0.5]),
                obs,
                grip=1.0 if is_close else -1.0,
                gain=2.0,
                base_vx=-1.0,
                torso=-1.0,
                base_mode=1.0,
            )

        if is_close:
            if self.stage == "ALIGN":
                tgt = hp - fd * 0.14
                if np.linalg.norm(eef - tgt) < 0.04 or self.stage_step > 55:
                    self._set_stage("PUSH")
                return self._arm_act(to_local(tgt), obs, grip=1.0, gain=16.0, base_mode=-1.0)
            tgt = hp + fd * 0.35
            return self._arm_act(to_local(tgt), obs, grip=1.0, gain=16.0, base_vx=0.4, base_mode=1.0)

        if self.stage == "APPROACH":
            tgt = hp - fd * 0.14
            if np.linalg.norm(eef - tgt) < 0.04 or self.stage_step > 55:
                self._set_stage("SEAT")
            return self._arm_act(to_local(tgt), obs, grip=-1.0, gain=16.0, base_mode=-1.0)
        if self.stage == "SEAT":
            tgt = hp + fd * 0.025
            if np.linalg.norm(eef - tgt) < 0.03 or self.stage_step > 45:
                self._set_stage("CLOSE")
            return self._arm_act(to_local(tgt), obs, grip=-1.0, gain=14.0, base_mode=-1.0)
        if self.stage == "CLOSE":
            if self.stage_step >= 18:
                self._set_stage("PULL")
            return self._arm_act(to_local(hp), obs, grip=1.0, gain=8.0, base_mode=-1.0)
        tgt = hp - fd * 0.35
        return self._arm_act(to_local(tgt), obs, grip=1.0, gain=16.0, base_vx=-0.4, base_mode=1.0)
