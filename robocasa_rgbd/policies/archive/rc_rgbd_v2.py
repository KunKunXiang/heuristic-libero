"""Pure-vision RGB-D Heuristic Learning policy v2 for RoboCasa365 (PandaOmron 12-DOF).

Fixes from v1 diagnostics:
1. Transforms RGB-D point cloud into the robot's local base frame:
     p_loc = R_base.T @ (p_w - base_pos)
   and strictly rejects the robot's own shoulder/torso/arm (`x_loc > 0.38 m`!).
   (v1 detected the robot's own torso at x_loc = -0.19 m!)
2. Detects the closest protruding handle / drawer front strictly ahead of the
   robot in the local frame (`0.38 < x_loc < 1.15 m`, `|y_loc| < 0.45 m`).
3. Uses calibrated arm gain (`gain=16.0`, `max_pos=1.0`) in local `R_base` frame,
   with mobile base locked (`act[11]=-1.0`).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

POLICY_META = {
    "version": "rc_rgbd_v2",
    "mode": "pure_rgbd_strip_privileged",
    "description": "Robot-frame RGB-D protruding-handle detector (self-filtered) with PandaOmron arm FSM.",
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


def detect_handle_local(obs: Dict[str, Any], task_name: str, lang: str) -> Optional[np.ndarray]:
    """Detect closest protruding handle/drawer face strictly IN FRONT of robot base."""
    cams = obs["cameras"]
    base_pos = obs["base_pos"]
    R_base = _quat_xyzw_to_rotmat(obs["base_quat"])
    eef_loc = R_base.T @ (obs["eef_pos"] - base_pos)

    cam_order = ["robot0_agentview_center", "robot0_agentview_left", "robot0_agentview_right"]
    pts_loc_all = []
    pts_w_all = []
    for cn in cam_order:
        if cn not in cams:
            continue
        _, pts_w = _backproject_world(cams[cn])
        p_flat = pts_w.reshape(-1, 3)
        p_loc = (p_flat - base_pos) @ R_base  # world -> robot local frame
        # Strictly in front of robot base & outside torso/arm bubble
        dist_eef = np.linalg.norm(p_loc - eef_loc, axis=-1)
        x_lo, x_hi = 0.42, 1.15
        y_lo, y_hi = -0.45, 0.45
        l_low = lang.lower()
        if "left" in l_low:
            y_lo = -0.05
        elif "right" in l_low:
            y_hi = 0.05
        is_cab = "Cabinet" in task_name
        z_lo, z_hi = (0.20, 1.10) if is_cab else (-0.25, 0.45)  # relative to base_z=0.70
        m = (
            (p_loc[:, 0] > x_lo) & (p_loc[:, 0] < x_hi)
            & (p_loc[:, 1] > y_lo) & (p_loc[:, 1] < y_hi)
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
    # Closest protruding surface (handle / open drawer front) = smallest x_loc percentile!
    x_front = float(np.percentile(pl[:, 0], 5))
    h_mask = pl[:, 0] <= x_front + 0.035
    if np.sum(h_mask) < 10:
        h_mask = pl[:, 0] <= x_front + 0.07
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
        act[11] = -1.0  # Keep mobile base locked
        return act

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        eef = obs["eef_pos"]
        R_base = _quat_xyzw_to_rotmat(obs["base_quat"])
        self.stage_step += 1

        if step == 0 or self.handle_pos is None:
            hp = detect_handle_local(obs, self.task_name, self.lang)
            if hp is not None:
                self.handle_pos = hp
                self.fwd_dir_w = R_base[:, 0].copy()
            else:
                self.handle_pos = eef + R_base[:, 0] * 0.35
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
                tgt = hp - fd * 0.10
                if np.linalg.norm(eef - tgt) < 0.04 or self.stage_step > 55:
                    self._set_stage("PUSH")
                return self._arm_act(to_local(tgt), grip=1.0, gain=16.0)
            tgt = hp + fd * 0.28
            return self._arm_act(to_local(tgt), grip=1.0, gain=16.0)

        # OpenDrawer / OpenCabinet
        if self.stage == "INIT":
            self._set_stage("APPROACH")
        if self.stage == "APPROACH":
            tgt = hp - fd * 0.10
            if np.linalg.norm(eef - tgt) < 0.04 or self.stage_step > 55:
                self._set_stage("SEAT")
            return self._arm_act(to_local(tgt), grip=-1.0, gain=16.0)
        if self.stage == "SEAT":
            tgt = hp + fd * 0.02
            if np.linalg.norm(eef - tgt) < 0.03 or self.stage_step > 45:
                self._set_stage("CLOSE")
            return self._arm_act(to_local(tgt), grip=-1.0, gain=14.0)
        if self.stage == "CLOSE":
            if self.stage_step >= 18:
                self._set_stage("PULL")
            return self._arm_act(to_local(hp), grip=1.0, gain=8.0)
        tgt = hp - fd * 0.30
        return self._arm_act(to_local(tgt), grip=1.0, gain=16.0)
