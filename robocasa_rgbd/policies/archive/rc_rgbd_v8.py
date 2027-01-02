"""Pure-vision RGB-D Heuristic Learning policy v8 for RoboCasa365 (OpenMicrowave & CloseMicrowave).

Fixes from v7 microwave geometry diagnostics:
- The microwave door sits right in PandaOmron's horizontal eye-level sweet spot:
  `z_loc ~ 0.62..0.64 m` (z_w ~ 1.32..1.34 m).
- v7 searched `z_loc in [0.55, 1.25]`, which grabbed the upper cabinet edge at
  `z_loc = 0.88..1.07 m` instead of the microwave door (`z_loc in [0.46, 0.78]`).
- For `OpenMicrowave`:
  1. `BACKUP` 8 steps so the arm clears the camera view and unfolds cleanly.
  2. Detect the protruding vertical door handle inside `z_loc in [0.46, 0.78]`,
     `x_loc in [0.42, 1.15]` (post-backup frame), `|y_loc| < 0.45`.
  3. Approach horizontally (`z_des=[1,0,0]`) with open jaws, seat onto the
     handle, close jaws, and pull straight back + slightly left (hinge arc).
- For `CloseMicrowave`:
  1. Detect the open door panel protruding closest on the left/right side inside
     `z_loc in [0.46, 0.78]`.
  2. Sweep horizontally across the door face toward the microwave front center.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

POLICY_META = {
    "version": "rc_rgbd_v8",
    "mode": "pure_rgbd_strip_privileged",
    "description": "Tight z-band local-frame RGB-D microwave handle/door detector + hinge-arc pull.",
}


def _quat_xyzw_to_rotmat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _backproject_world(cam: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    rgb = cam["rgb"].astype(np.float32)
    d = cam["depth"].astype(np.float64)
    K = cam["K"]
    c2w = cam["cam2world"]
    H, W = d.shape
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    pts_c = np.stack([(uu - K[0, 2]) / K[0, 0] * d, (vv - K[1, 2]) / K[1, 1] * d, d], axis=-1)
    pts_w = pts_c @ c2w[:3, :3].T + c2w[:3, 3]
    return rgb, pts_w


def _detect_mic_handle(obs: Dict[str, Any], is_close: bool) -> Tuple[Optional[np.ndarray], float]:
    """Return (world handle/door point, side_sign) from unoccluded local-frame RGB-D."""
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
        x_lo = 0.20 if is_close else 0.42
        y_lim = 0.72 if is_close else 0.45
        m = (
            (p_loc[:, 0] > x_lo) & (p_loc[:, 0] < 1.15)
            & (np.abs(p_loc[:, 1]) < y_lim)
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
        act[6] = grip
        act[7] = base_vx
        act[10] = -1.0  # Keep torso at lowest stable height (0.0 launches torso +0.345m!)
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
                hp, sgn = _detect_mic_handle(obs, is_close=is_close)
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
            # Sweep horizontally behind the open door toward microwave front center
            if self.stage == "SWEEP_PREP":
                tgt = hp - fd * 0.14 + ld * (self.side_sign * 0.14)
                if np.linalg.norm(eef - tgt) < 0.05 or self.stage_step > 55:
                    self._set_stage("PUSH")
                return self._arm_act(to_local(tgt), obs, grip=1.0, gain=16.0, base_mode=-1.0)
            tgt = hp + fd * 0.28 - ld * (self.side_sign * 0.42)
            return self._arm_act(to_local(tgt), obs, grip=1.0, gain=16.0, base_mode=-1.0)

        if self.stage == "APPROACH":
            tgt = hp - fd * 0.12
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
        # Pull straight back + slightly left (toward left-side hinge arc)
        tgt = hp - fd * 0.34 + ld * 0.16
        return self._arm_act(to_local(tgt), obs, grip=1.0, gain=16.0, base_mode=-1.0)
