"""Pure-vision RGB-D Heuristic Learning policy v9 for RoboCasa365 (PandaOmron 12-DOF).

HUGE BUG FIX discovered from `HybridMobileBase._action_split_indexes`:
  - `act[0:6]`  = `right` arm delta pose `(dx, dy, dz, rx, ry, rz)` in base frame
  - `act[6]`    = `torso` (NOT gripper!) — `-1.0` lowers, `0.0` holds, `+1.0` raises
  - `act[7:10]` = `base` velocity `(vx, vy, wz)`
  - `act[10]`   = `right_gripper` (NOT torso!) — `-1.0` open, `+1.0` close
  - `act[11]`   = `base_mode` — `-1.0` arm mode, `+1.0` base mode

Every previous version (`v1..v8`) had `act[6]` and `act[10]` swapped, so "closing
the gripper" launched the robot torso +0.35 m straight up into the ceiling while
leaving the gripper wide open!
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from policies.rc_rgbd_v8 import _quat_xyzw_to_rotmat
from policies.rc_rgbd_v12 import detect_mic_handle_v12

POLICY_META = {
    "version": "rc_rgbd_v15",
    "mode": "pure_rgbd_strip_privileged",
    "description": "Fixed PandaOmron HybridMobileBase action indices (act[6]=torso, act[10]=gripper).",
}


class Policy:
    def __init__(self, task_name: str = "", lang: str = ""):
        self.task_name = task_name
        self.lang = lang
        self.stage = "INIT"
        self.stage_step = 0
        self.handle_pos: Optional[np.ndarray] = None
        self.fwd_dir_w: Optional[np.ndarray] = None
        self.left_dir_w: Optional[np.ndarray] = None
        self.side_sign: float = 1.0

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
        act[6] = torso      # TRUE torso index!
        act[7] = base_vx    # base forward/back velocity
        act[8] = base_vy    # base left/right velocity
        act[10] = grip      # TRUE gripper index! (-1=open, +1=close)
        act[11] = base_mode # -1=arm, +1=base
        return act

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        eef = obs["eef_pos"]
        base_pos = obs["base_pos"]
        R_base = _quat_xyzw_to_rotmat(obs["base_quat"])
        self.stage_step += 1
        is_close = "Close" in self.task_name

        if self.stage == "INIT":
            self._set_stage("BACKUP")

        if self.stage == "BACKUP":
            if self.stage_step >= 8:
                hp = detect_mic_handle_v12(obs); sgn = 1.0
                self.side_sign = sgn
                if hp is not None:
                    self.handle_pos = hp
                else:
                    self.handle_pos = base_pos + R_base @ np.array([0.55, 0.35 if is_close else -0.25, 0.63])
                self.fwd_dir_w = R_base[:, 0].copy()
                self.left_dir_w = R_base[:, 1].copy()
                self._set_stage("SWEEP_PREP" if is_close else "APPROACH")
            return self._arm_act(
                np.array([0.0, 0.0, 0.0]),
                obs,
                grip=1.0 if is_close else -1.0,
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

        if is_close:
            if self.stage == "SWEEP_PREP":
                tgt = hp - fd * 0.14 + ld * (self.side_sign * 0.14)
                if np.linalg.norm(eef - tgt) < 0.05 or self.stage_step > 55:
                    self._set_stage("PUSH")
                return self._arm_act(to_local(tgt), obs, grip=1.0, torso=0.0, gain=16.0, base_mode=-1.0)
            tgt = hp + fd * 0.28 - ld * (self.side_sign * 0.42)
            return self._arm_act(to_local(tgt), obs, grip=1.0, torso=0.0, gain=16.0, base_mode=-1.0)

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
                self._set_stage("PULL")
            return self._arm_act(to_local(hp), obs, grip=1.0, torso=0.0, gain=8.0, base_mode=-1.0)
        if self.stage_step <= 32:
            tgt = hp - fd * 0.62 + ld * 0.36
            return self._arm_act(to_local(tgt), obs, grip=1.0, torso=0.0, gain=16.0, base_vx=-0.45, base_vy=0.0, base_mode=1.0)
        # Finish swinging the last 10-20 deg cleanly past -1.40 rad!
        tgt = hp - fd * 0.72 + ld * 0.58
        return self._arm_act(to_local(tgt), obs, grip=1.0, torso=0.0, gain=16.0, base_vx=-0.25, base_vy=0.22, base_mode=1.0)
