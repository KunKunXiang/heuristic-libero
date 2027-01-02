"""Pure-vision RGB-D Heuristic Learning policy v6 for RoboCasa365 (PandaOmron 12-DOF).

Fixes from v5 diagnostics:
1. `BACKUP` FIRST (8 steps: base_vx=-1.0, torso=-1.0, base_mode=+1.0) so the
   robot arm unfolds AND moves completely clear of the camera line of sight.
2. Detect the handle AFTER `BACKUP` (`step == 8`) from unoccluded local-frame
   RGB-D, respecting the language instruction ("left" -> y_loc > 0, "right" -> y_loc < 0).
3. Keep the mobile base strictly LOCKED (`base_mode=-1.0`) during `APPROACH`,
   `SEAT`, `CLOSE`, and `PULL` / `PUSH` (preventing the collision-induced base lift
   seen in v5 where base_z jumped to +0.342 m).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

POLICY_META = {
    "version": "rc_rgbd_v6",
    "mode": "pure_rgbd_strip_privileged",
    "description": "Post-backup unoccluded local-frame RGB-D handle detector + locked-base arm manipulation.",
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


def detect_handle_local_v6(obs: Dict[str, Any], task_name: str, lang: str) -> Optional[np.ndarray]:
    cams = obs["cameras"]
    base_pos = obs["base_pos"]
    R_base = _quat_xyzw_to_rotmat(obs["base_quat"])
    eef_loc = R_base.T @ (obs["eef_pos"] - base_pos)

    cam_order = ["robot0_agentview_center", "robot0_agentview_left", "robot0_agentview_right"]
    is_cab = "Cabinet" in task_name
    z_lo, z_hi = (0.28, 1.15) if is_cab else (-0.25, 0.16)
    x_lo, x_hi = (0.45, 1.25) if is_cab else (0.35, 1.10)
    y_lo, y_hi = -0.35, 0.35
    l_low = lang.lower()
    if "left" in l_low:
        y_lo, y_hi = -0.02, 0.42
    elif "right" in l_low:
        y_lo, y_hi = -0.42, 0.02

    pts_loc_all = []
    for cn in cam_order:
        if cn not in cams:
            continue
        _, pts_w = _backproject_world(cams[cn])
        p_flat = pts_w.reshape(-1, 3)
        p_loc = (p_flat - base_pos) @ R_base
        dist_eef = np.linalg.norm(p_loc - eef_loc, axis=-1)
        m = (
            (p_loc[:, 0] > x_lo) & (p_loc[:, 0] < x_hi)
            & (p_loc[:, 1] > y_lo) & (p_loc[:, 1] < y_hi)
            & (p_loc[:, 2] > z_lo) & (p_loc[:, 2] < z_hi)
            & (dist_eef > 0.16)
        )
        if np.any(m):
            pts_loc_all.append(p_loc[m])

    if not pts_loc_all:
        return None
    pl = np.vstack(pts_loc_all)
    x_front = float(np.percentile(pl[:, 0], 5))
    h_mask = pl[:, 0] <= x_front + 0.030
    if np.sum(h_mask) < 12:
        h_mask = pl[:, 0] <= x_front + 0.06
    hp_loc = np.median(pl[h_mask], axis=0)
    if not is_cab:
        hp_loc[2] = float(np.percentile(pl[h_mask, 2], 80))
    return base_pos + R_base @ hp_loc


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
        is_close = "Close" in self.task_name

        if self.stage == "INIT":
            self._set_stage("BACKUP")

        if self.stage == "BACKUP":
            if self.stage_step >= 8:
                hp = detect_handle_local_v6(obs, self.task_name, self.lang)
                if hp is not None:
                    self.handle_pos = hp
                else:
                    self.handle_pos = eef + R_base[:, 0] * 0.55 + np.array([0.0, 0.0, -0.25])
                self.fwd_dir_w = R_base[:, 0].copy()
                self._set_stage("ALIGN" if is_close else "APPROACH")
            return self._arm_act(
                np.array([0.0, 0.0, -0.5]),
                obs,
                grip=1.0 if is_close else -1.0,
                gain=2.0,
                base_vx=-1.0,
                torso=-1.0,
                base_mode=1.0,
            )

        if self.handle_pos is None:
            hp = detect_handle_local_v6(obs, self.task_name, self.lang)
            self.handle_pos = hp if hp is not None else (eef + R_base[:, 0] * 0.45)
            self.fwd_dir_w = R_base[:, 0].copy()

        hp = self.handle_pos
        fd = self.fwd_dir_w
        assert fd is not None

        def to_local(tgt_w: np.ndarray) -> np.ndarray:
            return R_base.T @ (tgt_w - eef)

        if is_close:
            if self.stage == "ALIGN":
                tgt = hp - fd * 0.14
                if np.linalg.norm(eef - tgt) < 0.04 or self.stage_step > 55:
                    self._set_stage("PUSH")
                return self._arm_act(to_local(tgt), obs, grip=1.0, gain=16.0, base_mode=-1.0)
            tgt = hp + fd * 0.30
            return self._arm_act(to_local(tgt), obs, grip=1.0, gain=16.0, base_mode=-1.0)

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
        tgt = hp - fd * 0.32
        return self._arm_act(to_local(tgt), obs, grip=1.0, gain=16.0, base_mode=-1.0)
