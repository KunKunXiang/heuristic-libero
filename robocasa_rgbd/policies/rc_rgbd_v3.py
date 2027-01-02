"""Pure-vision RGB-D Heuristic Learning policy v3 for RoboCasa365 (PandaOmron 12-DOF).

Fixes from v2 diagnostics:
- In RoboCasa365 drawer tasks, the mobile robot starts directly facing the
  target drawer with its handle around x_loc ~ 0.31 m, y_loc ~ 0.0 m, and
  z_loc ~ 0.01..0.05 m (relative to base_z = 0.70 m).
- v2 filtered x_loc > 0.42 m and z_loc < 0.45 m, which clipped the handle and
  picked the countertop edge (x_loc=0.45, z_loc=0.22)!
- v3 uses x_loc in [0.24, 0.90], |y_loc| < 0.28, and z_loc < 0.16 for drawers
  (below the countertop edge), detecting the protruding handle/front cleanly
  from pure multi-view RGB-D in the robot's local base frame.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

POLICY_META = {
    "version": "rc_rgbd_v3",
    "mode": "pure_rgbd_strip_privileged",
    "description": "Self-filtered local-frame RGB-D handle detector with countertop rejection for drawers/cabinets.",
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


def detect_handle_local_v3(obs: Dict[str, Any], task_name: str, lang: str) -> Optional[np.ndarray]:
    cams = obs["cameras"]
    base_pos = obs["base_pos"]
    R_base = _quat_xyzw_to_rotmat(obs["base_quat"])
    eef_loc = R_base.T @ (obs["eef_pos"] - base_pos)

    cam_order = ["robot0_agentview_center", "robot0_agentview_left", "robot0_agentview_right"]
    is_cab = "Cabinet" in task_name
    z_lo, z_hi = (0.20, 1.15) if is_cab else (-0.25, 0.16)
    x_lo, x_hi = (0.28, 0.95) if is_cab else (0.24, 0.85)
    y_lim = 0.30

    pts_loc_all = []
    pts_w_all = []
    for cn in cam_order:
        if cn not in cams:
            continue
        _, pts_w = _backproject_world(cams[cn])
        p_flat = pts_w.reshape(-1, 3)
        p_loc = (p_flat - base_pos) @ R_base
        dist_eef = np.linalg.norm(p_loc - eef_loc, axis=-1)
        m = (
            (p_loc[:, 0] > x_lo) & (p_loc[:, 0] < x_hi)
            & (np.abs(p_loc[:, 1]) < y_lim)
            & (p_loc[:, 2] > z_lo) & (p_loc[:, 2] < z_hi)
            & (dist_eef > 0.14)
        )
        if np.any(m):
            pts_loc_all.append(p_loc[m])
            pts_w_all.append(p_flat[m])

    if not pts_loc_all:
        return None
    pl = np.vstack(pts_loc_all)
    pw = np.vstack(pts_w_all)
    # Closest protruding surface (handle or open drawer face)
    x_front = float(np.percentile(pl[:, 0], 5))
    h_mask = pl[:, 0] <= x_front + 0.030
    if np.sum(h_mask) < 12:
        h_mask = pl[:, 0] <= x_front + 0.06
    return np.median(pw[h_mask], axis=0)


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

    def _arm_act(self, dp_local: np.ndarray, grip: float, gain: float = 16.0) -> np.ndarray:
        act = np.zeros(12, dtype=np.float32)
        act[0:3] = np.clip(gain * dp_local, -1.0, 1.0)
        act[6] = grip
        act[11] = -1.0
        return act

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        eef = obs["eef_pos"]
        R_base = _quat_xyzw_to_rotmat(obs["base_quat"])
        self.stage_step += 1

        if step == 0 or self.handle_pos is None:
            hp = detect_handle_local_v3(obs, self.task_name, self.lang)
            if hp is not None:
                self.handle_pos = hp
                self.fwd_dir_w = R_base[:, 0].copy()
            else:
                self.handle_pos = eef + R_base[:, 0] * 0.30
                self.fwd_dir_w = R_base[:, 0].copy()

        hp = self.handle_pos
        fd = self.fwd_dir_w
        assert fd is not None

        def to_local(tgt_w: np.ndarray) -> np.ndarray:
            return R_base.T @ (tgt_w - eef)

        is_close = "Close" in self.task_name
        if is_close:
            if self.stage == "INIT":
                self._set_stage("ALIGN")
            if self.stage == "ALIGN":
                tgt = hp - fd * 0.12
                if np.linalg.norm(eef - tgt) < 0.04 or self.stage_step > 55:
                    self._set_stage("PUSH")
                return self._arm_act(to_local(tgt), grip=1.0, gain=16.0)
            tgt = hp + fd * 0.32
            return self._arm_act(to_local(tgt), grip=1.0, gain=16.0)

        if self.stage == "INIT":
            self._set_stage("APPROACH")
        if self.stage == "APPROACH":
            tgt = hp - fd * 0.10
            if np.linalg.norm(eef - tgt) < 0.04 or self.stage_step > 55:
                self._set_stage("SEAT")
            return self._arm_act(to_local(tgt), grip=-1.0, gain=16.0)
        if self.stage == "SEAT":
            tgt = hp + fd * 0.025
            if np.linalg.norm(eef - tgt) < 0.03 or self.stage_step > 45:
                self._set_stage("CLOSE")
            return self._arm_act(to_local(tgt), grip=-1.0, gain=14.0)
        if self.stage == "CLOSE":
            if self.stage_step >= 18:
                self._set_stage("PULL")
            return self._arm_act(to_local(hp), grip=1.0, gain=8.0)
        tgt = hp - fd * 0.32
        return self._arm_act(to_local(tgt), grip=1.0, gain=16.0)
