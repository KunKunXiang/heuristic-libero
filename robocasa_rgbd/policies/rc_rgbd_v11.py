"""Pure-vision RGB-D Heuristic Learning policy v10 for RoboCasa365 (OpenMicrowave).

Fixes from v9 10-seed diagnostic (which opened 6/10 doors to 52-86 deg!):
- `s=43, 48, 49` already hit the handle within X=-4..-13 mm, Y=+2..+3 mm and
  pulled the door open 52-61 deg (-0.91..-1.07 rad), stopping just shy of
  RoboCasa's success threshold (~-1.2 rad).
- `s=44, 50` grabbed a protrusion on the left side (`y_loc > 0`) instead of the
  handle bar on the right side (`y_loc < -0.04`).
- v10 adds:
  1. Right-side handle band `y_loc in [-0.45, -0.04]` for `OpenMicrowave`.
  2. Wider hinge-arc pull (`-fd*0.68 + ld*0.48`, `base_vx=-0.35`) so doors open
     cleanly past `-1.35 rad` (77+ deg).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from policies.rc_rgbd_v8 import _backproject_world, _quat_xyzw_to_rotmat

POLICY_META = {
    "version": "rc_rgbd_v11",
    "mode": "pure_rgbd_strip_privileged",
    "description": "Local-frame RGB-D vertical-handle detector (right-side filter) + wide hinge-arc pull.",
}


def detect_mic_handle_v10(obs: Dict[str, Any], is_close: bool) -> Tuple[Optional[np.ndarray], float]:
    cams = obs["cameras"]
    base_pos = obs["base_pos"]
    R_base = _quat_xyzw_to_rotmat(obs["base_quat"])
    eef_loc = R_base.T @ (obs["eef_pos"] - base_pos)

    cam_order = ["robot0_agentview_center", "robot0_agentview_left", "robot0_agentview_right"]
    pts_loc_all = []
    for cn in cam_order:
        if cn not in cams:
            continue
        _, pts_w = _backproject_world(cams[cn])
        p_flat = pts_w.reshape(-1, 3)
        p_loc = (p_flat - base_pos) @ R_base
        dist_eef = np.linalg.norm(p_loc - eef_loc, axis=-1)
        if is_close:
            m = (
                (p_loc[:, 0] > 0.20) & (p_loc[:, 0] < 1.15)
                & (np.abs(p_loc[:, 1]) < 0.72)
                & (p_loc[:, 2] > 0.35) & (p_loc[:, 2] < 1.05)
                & (dist_eef > 0.16)
            )
        else:
            m = (
                (p_loc[:, 0] > 0.42) & (p_loc[:, 0] < 1.15)
                & (p_loc[:, 1] > -0.46) & (p_loc[:, 1] < -0.04)
                & (p_loc[:, 2] > 0.35) & (p_loc[:, 2] < 1.05)
                & (dist_eef > 0.16)
            )
        if np.any(m):
            pts_loc_all.append(p_loc[m])

    if not pts_loc_all:
        return None, 1.0
    pl = np.vstack(pts_loc_all)
    x_front = float(np.percentile(pl[:, 0], 1))
    h_mask = pl[:, 0] <= x_front + 0.012
    if np.sum(h_mask) < 10:
        h_mask = pl[:, 0] <= x_front + 0.030
    hp_loc = np.median(pl[h_mask], axis=0)
    side_sign = 1.0 if hp_loc[1] >= 0.0 else -1.0
    return base_pos + R_base @ hp_loc, side_sign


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
        act[10] = grip
        act[11] = base_mode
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
                hp, sgn = detect_mic_handle_v10(obs, is_close=is_close)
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
        if self.stage == "PULL":
            if self.stage_step >= 22:
                self._set_stage("PULL_ARC")
            tgt = hp - fd * 0.48 + ld * 0.10
            return self._arm_act(to_local(tgt), obs, grip=1.0, torso=0.0, gain=16.0, base_vx=-0.45, base_mode=1.0)
        tgt = hp - fd * 0.68 + ld * 0.42
        return self._arm_act(to_local(tgt), obs, grip=1.0, torso=0.0, gain=16.0, base_vx=-0.30, base_mode=1.0)
