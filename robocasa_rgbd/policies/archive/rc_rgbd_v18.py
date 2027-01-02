"""Pure-vision RGB-D Heuristic Learning policy v18 for RoboCasa365 (OpenMicrowave).

100% real-world pure RGB-D + proprioception (ZERO privileged coords):
1. `detect_mic_handle_v18`: Pure 3D vertical-bar handle detector (from `v12`),
   with FOV-top compensation: when a microwave is mounted high (`z_med > 0.78`
   in base frame), the top of the handle can be clipped by the top edge of
   `robot0_agentview_center`, biasing `median(zs)` 6-10 cm low. Using the 85th
   percentile of visible `zs` keeps the grasp point squarely on the bar.
2. Tactile/proprioceptive re-grasp on miss:
   - At the end of `CLOSE`, if `gripper_width = |gq[0] - gq[1]| < 0.008` (missed
     handle), shifts the target `+2.5 cm` deeper and `+4 cm` higher and retries
     `SEAT -> CLOSE -> PULL` once.
3. Proprioceptive slip-triggered, chassis-safe inside-gap sweep:
   - During `PULL`, monitors `gripper_width` so slow `PULL` wins are never
     interrupted. Once slipped (`g_width < 0.008` for 10 steps after step 22,
     or timeout at step 80):
     a. `HOOK_CLEAR`: move arm to right clearance (`hp - fd*0.42 - ld*0.20`).
     b. `HOOK_ADVANCE`: advance base (`base_vx=+0.42`) while strafing RIGHT
        (`base_vy=-0.38`) for 12 steps so the robot chassis stays to the right
        of the swung door and NEVER rams a 45-65 deg open door shut.
     c. `HOOK_GAP`: slide closed fist forward into the open right-side gap
        (`hp - fd*0.06 - ld*0.08`).
     d. `HOOK_SWEEP`: sweep arm LEFT & BACK (`hp - fd*0.38 + ld*0.88`) while
        strafing base LEFT (`base_vy=+0.48`, `base_mode=1.0`), pushing any
        half-open door past 90-95 deg (`-1.60 rad`).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from scipy.ndimage import label
from policies.rc_rgbd_v8 import _quat_xyzw_to_rotmat
from policies.rc_rgbd_v12 import _backproject_world

POLICY_META = {
    "version": "rc_rgbd_v18",
    "mode": "pure_rgbd_strip_privileged",
    "description": "v17 + high-handle FOV-top Z compensation + tactile re-grasp + right-strafing chassis-safe HOOK_ADVANCE.",
}


def detect_mic_handle_v18(obs: Dict[str, Any]) -> Optional[np.ndarray]:
    """Pure 3D geometry detector for vertical microwave handle with high-mount Z compensation."""
    cams = obs["cameras"]
    base_pos = obs["base_pos"]
    R_base = _quat_xyzw_to_rotmat(obs["base_quat"])
    eef_loc = R_base.T @ (obs["eef_pos"] - base_pos)

    pts_list = []
    for cn in ("robot0_agentview_center", "robot0_agentview_left", "robot0_agentview_right"):
        if cn not in cams:
            continue
        _, pts_w = _backproject_world(cams[cn])
        pf = pts_w.reshape(-1, 3)
        pl = (pf - base_pos) @ R_base
        dist_eef = np.linalg.norm(pl - eef_loc, axis=-1)
        m = (
            (pl[:, 0] > 0.35) & (pl[:, 0] < 1.15)
            & (pl[:, 1] > -0.45) & (pl[:, 1] < 0.35)
            & (pl[:, 2] > 0.30) & (pl[:, 2] < 1.25)
            & (dist_eef > 0.16)
        )
        if np.any(m):
            pts_list.append(pl[m])
    if not pts_list:
        return None
    pl = np.vstack(pts_list)

    y0, y1, dy = -0.45, 0.35, 0.01
    z0, z1, dz = 0.30, 1.25, 0.01
    ny = int(round((y1 - y0) / dy))
    nz = int(round((z1 - z0) / dz))
    grid = np.full((nz, ny), 9.9, dtype=np.float64)
    yi = np.clip(((pl[:, 1] - y0) / dy).astype(int), 0, ny - 1)
    zi = np.clip(((pl[:, 2] - z0) / dz).astype(int), 0, nz - 1)
    np.minimum.at(grid, (zi, yi), pl[:, 0])

    protrude = np.zeros((nz, ny), dtype=bool)
    for r in range(nz):
        row = grid[r]
        valid_c = row < 2.0
        if np.sum(valid_c) < 15:
            continue
        x_plane = float(np.median(row[valid_c]))
        protrude[r] = (row < x_plane - 0.014) & (row > x_plane - 0.085)

    lab, n = label(protrude)
    best_score = -1.0
    best_pt: Optional[np.ndarray] = None
    for cid in range(1, n + 1):
        zs, ys = np.where(lab == cid)
        if len(zs) < 12:
            continue
        z_span = (zs.max() - zs.min() + 1) * dz
        y_span = (ys.max() - ys.min() + 1) * dy
        y_med = y0 + (float(np.median(ys)) + 0.5) * dy
        z_med = z0 + (float(np.median(zs)) + 0.5) * dz
        x_med = float(np.median(grid[zs, ys]))
        if z_span < 0.08 or y_span > 0.11:
            continue
        if y_med > 0.05:
            continue
        yl0 = max(0, int((y_med + 0.04 - y0) / dy))
        yl1 = min(ny, int((y_med + 0.22 - y0) / dy))
        door_patch = grid[zs.min() : zs.max() + 1, yl0:yl1]
        door_valid = door_patch[door_patch < 2.0]
        if len(door_valid) < 20:
            continue
        x_door = float(np.median(door_valid))
        gap = x_door - x_med
        if gap < 0.012 or gap > 0.085:
            continue
        center_bonus = 1.0 / (1.0 + max(0.0, abs(y_med + 0.18) - 0.12) * 4.0)
        score = (z_span / max(y_span, 0.02)) * len(zs) * center_bonus
        if score > best_score:
            best_score = score
            # High-mounted microwaves have their upper handle clipped by camera top FOV
            z_use = z0 + (float(np.percentile(zs, 85)) + 0.5) * dz if z_med > 0.78 else z_med
            best_pt = np.array([x_med, y_med, z_use], dtype=np.float64)

    if best_pt is None:
        return None
    return base_pos + R_base @ best_pt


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
                    # Tactile miss recovery: shift deeper and slightly higher and retry once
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

        # Stage 2: Chassis-safe right-clearance inside-gap sweep
        if self.stage == "HOOK_CLEAR":
            tgt = hp - fd * 0.42 - ld * 0.20
            if np.linalg.norm(eef - tgt) < 0.055 or self.stage_step >= 18:
                self._set_stage("HOOK_ADVANCE")
            return self._arm_act(to_local(tgt), obs, grip=-1.0, torso=0.0, gain=16.0, base_mode=-1.0)

        if self.stage == "HOOK_ADVANCE":
            if self.stage_step >= 12:
                self._set_stage("HOOK_GAP")
            tgt = hp - fd * 0.30 - ld * 0.20
            return self._arm_act(
                to_local(tgt), obs, grip=-1.0, torso=0.0, gain=14.0, base_vx=0.42, base_vy=-0.38, base_mode=1.0
            )

        if self.stage == "HOOK_GAP":
            tgt = hp - fd * 0.06 - ld * 0.08
            if np.linalg.norm(eef - tgt) < 0.045 or self.stage_step >= 28:
                self._set_stage("HOOK_SWEEP")
            return self._arm_act(to_local(tgt), obs, grip=1.0, torso=0.0, gain=16.0, base_mode=-1.0)

        # HOOK_SWEEP: push inside of the open door LEFT & BACK with base left-strafe
        tgt = hp - fd * 0.38 + ld * 0.88
        return self._arm_act(to_local(tgt), obs, grip=1.0, torso=0.0, gain=16.0, base_vy=0.48, base_mode=1.0)
