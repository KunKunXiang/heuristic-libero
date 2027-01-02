"""Unified Pure RGB-D Policy v2 for RoboCasa365 Atomic-Seen Leaderboard.

STRICT ZERO-PRIVILEGED MODE (RGB-D + proprioception + lang only):
- Group A: `CloseFridge`, `CloseToasterOvenDoor`, `OpenCabinet`
- Group B: `TurnOnMicrowave`, `TurnOnSinkFaucet`
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
from policies.lb_common import (
    arm_act,
    arm_act_6d,
    detect_vertical_handles,
    get_local_pointcloud,
    quat_xyzw_to_rotmat,
)
from policies.lb_atomic_v1 import CloseFridgeSkill
from policies.rc_rgbd_v30 import detect_mic_handle_v30

POLICY_META = {
    "version": "lb_atomic_v2",
    "mode": "pure_rgbd_strip_privileged_leaderboard",
    "description": "Pure RGB-D skills for CloseFridge, CloseToasterOvenDoor, OpenCabinet, TurnOnMicrowave, TurnOnSinkFaucet.",
}

# Gripper pointing straight down (-Z), jaws opening along base X (front-to-back)
R_DOWN_OPEN_X = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)


class TurnOnMicrowaveSkill:
    """Press microwave start button via pure RGB-D handle detection (median Z) + crisp
    3x4 point pokes with 22cm retract after each poke so start_button immediately wins
    without ever sliding onto stop_button."""

    def __init__(self, lang: str = ""):
        self.lang = lang
        self.stage = "INIT"
        self.stage_step = 0
        self.hp: Optional[np.ndarray] = None
        self.fd: Optional[np.ndarray] = None
        self.ld: Optional[np.ndarray] = None
        self.torso_cmd = 0.0
        # Counter-mounted vs high-mounted 4x4 grids (all 16 pokes fit inside 450-step horizon)
        self.probes_low = [
            (-0.105, -0.148),
            (-0.065, -0.148),
            (-0.145, -0.148),
            (-0.180, -0.120),
            (-0.105, -0.180),
            (-0.065, -0.180),
            (-0.145, -0.180),
            (-0.180, -0.150),
            (-0.105, -0.120),
            (-0.065, -0.120),
            (-0.145, -0.120),
            (-0.180, -0.180),
            (-0.105, -0.200),
            (-0.065, -0.200),
            (-0.145, -0.200),
            (-0.180, -0.095),
        ]
        self.probes_high = [
            (-0.145, -0.075),
            (-0.185, -0.075),
            (-0.105, -0.075),
            (-0.065, -0.075),
            (-0.145, -0.105),
            (-0.185, -0.105),
            (-0.105, -0.105),
            (-0.065, -0.105),
            (-0.145, -0.135),
            (-0.185, -0.135),
            (-0.105, -0.135),
            (-0.065, -0.135),
            (-0.145, -0.045),
            (-0.185, -0.045),
            (-0.105, -0.045),
            (-0.065, -0.045),
        ]
        self.probes = self.probes_low
        self.probe_idx = 0

    def _set(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _detect_handle_center(self, obs: Dict[str, Any]) -> np.ndarray:
        """Use detect_mic_handle_v30, shifting down 4cm if high-mounted (85th-pct -> center)."""
        bp = obs["base_pos"]
        R_b = quat_xyzw_to_rotmat(obs["base_quat"])
        hp = detect_mic_handle_v30(obs)
        if hp is None:
            return bp + R_b @ np.array([0.52, -0.20, 0.65])
        z_loc = float(hp[2] - bp[2])
        if z_loc > 0.80:
            hp = hp - np.array([0.0, 0.0, 0.045])
        return hp

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        eef = obs["eef_pos"]
        bp = obs["base_pos"]
        R_b = quat_xyzw_to_rotmat(obs["base_quat"])
        self.stage_step += 1

        if self.stage == "INIT":
            self._set("BACKUP")
        if self.stage == "BACKUP":
            if self.stage_step >= 7:
                hp = self._detect_handle_center(obs)
                self.hp = hp
                self.fd = R_b[:, 0].copy()
                self.ld = R_b[:, 1].copy()
                z_loc = float(hp[2] - bp[2])
                if z_loc > 0.80:
                    self.z_des = np.array([0.85, 0.0, 0.52])
                    self.probes = self.probes_high
                else:
                    self.z_des = np.array([0.65, 0.0, -0.76])
                    self.probes = self.probes_low
                self.probe_idx = 0
                self._set("STRAFE_RIGHT")
            return arm_act(np.zeros(3), obs, grip=1.0, torso=0.0, gain=2.0, base_vx=-0.7, base_mode=1.0)

        assert self.hp is not None and self.fd is not None and self.ld is not None
        hp, fd, ld = self.hp, self.fd, self.ld
        z_des = getattr(self, "z_des", np.array([0.65, 0.0, -0.76]))

        def to_loc(t: np.ndarray) -> np.ndarray:
            return R_b.T @ (t - eef)

        if self.stage == "STRAFE_RIGHT":
            dx_b = float(np.dot(hp - bp, fd))
            dy_panel = float(np.dot((hp - ld * 0.12) - bp, ld))
            if (dx_b <= 0.52 and abs(dy_panel) < 0.08) or self.stage_step >= 20:
                self._set("ALIGN")
            bvx = 0.55 if dx_b > 0.52 else 0.0
            bvy = float(np.clip(3.0 * dy_panel, -0.6, 0.6))
            tgt = hp - fd * 0.16 - ld * 0.12 + np.array([0.0, 0.0, self.probes[0][1]])
            return arm_act(to_loc(tgt), obs, grip=1.0, torso=0.0, gain=14.0, z_des_local=z_des, base_vx=bvx, base_vy=bvy, base_mode=1.0)

        dy, dz = self.probes[self.probe_idx % len(self.probes)]
        btn_w = hp + ld * dy + np.array([0.0, 0.0, dz])

        if self.stage == "ALIGN":
            tgt = btn_w - fd * 0.045
            if np.linalg.norm(eef - tgt) < 0.022 or self.stage_step >= 10:
                self._set("PRESS")
            return arm_act(to_loc(tgt), obs, grip=1.0, torso=0.0, gain=22.0, z_des_local=z_des, base_mode=-1.0)

        if self.stage == "PRESS":
            tgt = btn_w + fd * 0.115
            if self.stage_step >= 9:
                self._set("RETRACT")
            return arm_act(to_loc(tgt), obs, grip=1.0, torso=0.0, gain=22.0, z_des_local=z_des, base_mode=-1.0)

        # RETRACT >= 28 cm back so `gripper_button_far` triggers immediately!
        tgt = btn_w - fd * 0.29
        if np.linalg.norm(eef - tgt) < 0.045 or self.stage_step >= 12:
            self.probe_idx += 1
            self._set("ALIGN")
        return arm_act(to_loc(tgt), obs, grip=1.0, torso=0.0, gain=22.0, z_des_local=z_des, base_mode=-1.0)


class TurnOnSinkFaucetSkill:
    """Turn on sink faucet: subtract backsplash wall to isolate pure spout stem in RGB-D,
    advance base to <=0.56m, and sweep right-side handle outward (-ld) at z=0.320."""

    def __init__(self, lang: str = ""):
        self.lang = lang
        self.stage = "INIT"
        self.stage_step = 0
        self.spout_w: Optional[np.ndarray] = None
        self.fd: Optional[np.ndarray] = None
        self.ld: Optional[np.ndarray] = None
        self.sweep_idx = 0

    def _set(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _detect_spout_base(self, obs: Dict[str, Any]) -> np.ndarray:
        bp = obs["base_pos"]
        R_b = quat_xyzw_to_rotmat(obs["base_quat"])
        pl, _ = get_local_pointcloud(obs, x_lim=(0.35, 0.90), y_lim=(-0.45, 0.45), z_lim=(0.30, 0.78))
        if len(pl) >= 20:
            hi = pl[(pl[:, 2] > 0.42) & (pl[:, 2] < 0.75) & (pl[:, 0] > 0.45) & (pl[:, 0] < 0.78)]
            if len(hi) > 900:
                # Backsplash wall entered x < 0.78; trim rear wall plane
                x_w = float(np.percentile(hi[:, 0], 90))
                hi_trim = hi[hi[:, 0] < x_w - 0.03]
                if len(hi_trim) >= 12:
                    hi = hi_trim
            if len(hi) >= 8:
                z_top = float(np.percentile(hi[:, 2], 80))
                top = hi[hi[:, 2] >= z_top]
                y_sp = float(np.median(top[:, 1]))
                col = pl[
                    (np.abs(pl[:, 1] - y_sp) < 0.045)
                    & (pl[:, 2] > 0.34)
                    & (pl[:, 2] < 0.65)
                    & (pl[:, 0] > 0.45)
                    & (pl[:, 0] < 0.78)
                ]
                if len(col) > 400:
                    x_w = float(np.percentile(col[:, 0], 90))
                    col_trim = col[col[:, 0] < x_w - 0.03]
                    if len(col_trim) >= 8:
                        col = col_trim
                x_sp = float(np.percentile(col[:, 0], 85)) if len(col) >= 5 else float(np.percentile(hi[:, 0], 85))
                return bp + R_b @ np.array([x_sp, y_sp, 0.315])
        return bp + R_b @ np.array([0.70, -0.10, 0.315])

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        eef = obs["eef_pos"]
        bp = obs["base_pos"]
        R_b = quat_xyzw_to_rotmat(obs["base_quat"])
        self.stage_step += 1

        if self.stage == "INIT":
            self._set("SCAN")
        if self.stage == "SCAN":
            if self.stage_step >= 6:
                self.spout_w = self._detect_spout_base(obs)
                self.fd = R_b[:, 0].copy()
                self.ld = R_b[:, 1].copy()
                self.sweep_idx = 0
                self._set("ADVANCE")
            return arm_act(np.zeros(3), obs, grip=1.0, torso=-0.45, gain=2.0, base_mode=-1.0)

        assert self.spout_w is not None and self.fd is not None and self.ld is not None
        sp, fd, ld = self.spout_w, self.fd, self.ld

        def to_loc(t: np.ndarray) -> np.ndarray:
            return R_b.T @ (t - eef)

        # Collinear with shoulder(0.05,0.90)->handle(0.70,0.32) vector [+0.75, 0, -0.66] for max reach!
        z_down = np.array([0.75, 0.0, -0.66])
        if self.stage == "ADVANCE":
            dx = float(np.dot(sp - bp, fd))
            dy = float(np.dot((sp - ld * 0.08) - bp, ld))
            if (dx <= 0.56 and abs(dy) < 0.07) or self.stage_step >= 32:
                self._set("PREP")
            bvx = 0.65 if dx > 0.56 else 0.0
            bvy = float(np.clip(2.8 * dy, -0.55, 0.55))
            tgt = sp - fd * 0.14 - ld * 0.02 + np.array([0.0, 0.0, 0.12])
            return arm_act(to_loc(tgt), obs, grip=1.0, torso=-1.0, gain=14.0, z_des_local=z_down, base_vx=bvx, base_vy=bvy, base_mode=1.0)

        sweeps = [
            (sp + fd * 0.00 - ld * 0.02 + np.array([0, 0, 0.00]), sp + fd * 0.00 - ld * 0.24 + np.array([0, 0, 0.03])),
            (sp + fd * 0.00 - ld * 0.02 + np.array([0, 0, -0.025]), sp + fd * 0.00 - ld * 0.24 + np.array([0, 0, 0.01])),
            (sp + fd * 0.00 - ld * 0.02 + np.array([0, 0, 0.030]), sp + fd * 0.00 - ld * 0.24 + np.array([0, 0, 0.06])),
            (sp - fd * 0.045 - ld * 0.02 + np.array([0, 0, 0.00]), sp - fd * 0.045 - ld * 0.24 + np.array([0, 0, 0.03])),
            (sp + fd * 0.040 - ld * 0.02 + np.array([0, 0, 0.00]), sp + fd * 0.040 - ld * 0.24 + np.array([0, 0, 0.03])),
            (sp + fd * 0.00 + ld * 0.02 + np.array([0, 0, 0.00]), sp + fd * 0.00 + ld * 0.24 + np.array([0, 0, 0.03])),
        ]
        p0, p1 = sweeps[self.sweep_idx % len(sweeps)]

        if self.stage == "PREP":
            tgt = p0 + np.array([0.0, 0.0, 0.09])
            if np.linalg.norm(eef - tgt) < 0.04 or self.stage_step >= 26:
                self._set("DROP")
            return arm_act(to_loc(tgt), obs, grip=1.0, torso=-1.0, gain=16.0, z_des_local=z_down, base_mode=-1.0)

        if self.stage == "DROP":
            if np.linalg.norm(eef - p0) < 0.03 or self.stage_step >= 22:
                self._set("SWEEP")
            return arm_act(to_loc(p0), obs, grip=1.0, torso=-1.0, gain=16.0, z_des_local=z_down, base_mode=-1.0)

        if np.linalg.norm(eef - p1) < 0.04 or self.stage_step >= 26:
            self.sweep_idx += 1
            self._set("PREP")
        return arm_act(to_loc(p1), obs, grip=1.0, torso=-1.0, gain=16.0, z_des_local=z_down, base_mode=-1.0)


class CloseToasterOvenDoorV2Skill:
    """Close toaster oven door using 90-deg yawed top-down grasp on front handle bar + arc + horizontal push."""

    def __init__(self, lang: str = ""):
        self.lang = lang
        self.stage = "INIT"
        self.stage_step = 0
        self.lip_w: Optional[np.ndarray] = None
        self.fd: Optional[np.ndarray] = None
        self.ld: Optional[np.ndarray] = None
        self.attempt = 0

    def _set(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _detect_handle(self, obs: Dict[str, Any]) -> np.ndarray:
        bp = obs["base_pos"]
        R_b = quat_xyzw_to_rotmat(obs["base_quat"])
        # Strictly above counter plane (z_loc > 0.225) to isolate open toaster oven door handle bar
        pl, _ = get_local_pointcloud(obs, x_lim=(0.08, 0.55), y_lim=(-0.30, 0.30), z_lim=(0.225, 0.36))
        if len(pl) >= 15:
            xf = float(np.percentile(pl[:, 0], 6))
            fr = pl[pl[:, 0] < xf + 0.035]
            if len(fr) >= 8:
                return bp + R_b @ np.array([xf + 0.005, float(np.median(fr[:, 1])), float(np.median(fr[:, 2]))])
        return bp + R_b @ np.array([0.16, 0.04, 0.24])

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        eef = obs["eef_pos"]
        R_b = quat_xyzw_to_rotmat(obs["base_quat"])
        self.stage_step += 1

        if self.stage == "INIT":
            self.lip_w = self._detect_handle(obs)
            self.fd = R_b[:, 0].copy()
            self.ld = R_b[:, 1].copy()
            self._set("ABOVE")

        assert self.lip_w is not None and self.fd is not None and self.ld is not None
        lip, fd, ld = self.lip_w, self.fd, self.ld
        x_shift = [0.0, 0.03, -0.025][self.attempt % 3]
        lip_cur = lip + fd * x_shift

        def to_loc(t: np.ndarray) -> np.ndarray:
            return R_b.T @ (t - eef)

        if self.stage == "ABOVE":
            tgt = lip_cur + np.array([0.0, 0.0, 0.09])
            if np.linalg.norm(eef - tgt) < 0.035 or self.stage_step >= 35:
                self._set("DESC")
            return arm_act_6d(to_loc(tgt), obs, grip=-1.0, R_des_local=R_DOWN_OPEN_X, torso=-1.0, gain=16.0)

        if self.stage == "DESC":
            tgt = lip_cur + np.array([0.0, 0.0, -0.005])
            if np.linalg.norm(eef - tgt) < 0.025 or self.stage_step >= 30:
                self._set("CLOSE")
            return arm_act_6d(to_loc(tgt), obs, grip=-1.0, R_des_local=R_DOWN_OPEN_X, torso=-1.0, gain=14.0)

        if self.stage == "CLOSE":
            if self.stage_step >= 14:
                self._set("ARC")
            return arm_act_6d(to_loc(lip_cur), obs, grip=1.0, R_des_local=R_DOWN_OPEN_X, torso=-1.0, gain=8.0)

        if self.stage == "ARC":
            tgt = lip_cur + fd * 0.14 + np.array([0.0, 0.0, 0.22])
            if np.linalg.norm(eef - tgt) < 0.04 or self.stage_step >= 45:
                self._set("PUSH_PREP")
            return arm_act_6d(to_loc(tgt), obs, grip=1.0, R_des_local=R_DOWN_OPEN_X, torso=-0.5, gain=14.0)

        if self.stage == "PUSH_PREP":
            tgt = lip_cur - fd * 0.04 + np.array([0.0, 0.0, 0.12])
            if np.linalg.norm(eef - tgt) < 0.045 or self.stage_step >= 20:
                self._set("PUSH")
            return arm_act(to_loc(tgt), obs, grip=1.0, torso=-0.5, gain=16.0)

        # PUSH horizontal fist forward to latch the 45-deg raised door completely shut
        tgt = lip_cur + fd * 0.24 + np.array([0.0, 0.0, 0.12])
        if self.stage_step >= 30:
            self.attempt += 1
            self._set("ABOVE")
        return arm_act(to_loc(tgt), obs, grip=1.0, torso=-0.5, gain=16.0)


class OpenCabinetV2Skill:
    """Open single or double upper cabinet doors with full torso=+1.0 lift."""

    def __init__(self, lang: str = ""):
        self.lang = lang.lower()
        self.stage = "INIT"
        self.stage_step = 0
        self.slip_count = 0
        self.handles: List[Dict[str, Any]] = []
        self.h_idx = 0
        self.fd: Optional[np.ndarray] = None
        self.ld: Optional[np.ndarray] = None
        self.init_bp: Optional[np.ndarray] = None
        self.torso_cmd = 1.0

    def _set(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _detect_handles(self, obs: Dict[str, Any]) -> List[Dict[str, Any]]:
        cands = detect_vertical_handles(obs, x_lim=(0.30, 1.35), y_lim=(-0.55, 0.55), z_lim=(0.50, 1.45))
        if not cands:
            bp = obs["base_pos"]
            R_b = quat_xyzw_to_rotmat(obs["base_quat"])
            return [{"pos_w": bp + R_b @ np.array([0.55, 0.0, 0.95]), "pos_loc": np.array([0.55, 0.0, 0.95]), "hinge_dir": 1.0}]
        if "doors" in self.lang and len(cands) >= 2:
            sel = [cands[0]]
            for c in cands[1:]:
                if abs(c["pos_loc"][1] - sel[0]["pos_loc"][1]) > 0.04:
                    sel.append(c)
                    break
            if len(sel) == 2:
                sel.sort(key=lambda c: c["pos_loc"][1], reverse=True)
                sel[0]["hinge_dir"] = 1.0
                sel[1]["hinge_dir"] = -1.0
                return sel
        h = cands[0]
        h["hinge_dir"] = 1.0 if h["gap_left"] >= h["gap_right"] else -1.0
        return [h]

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        eef = obs["eef_pos"]
        bp = obs["base_pos"]
        R_b = quat_xyzw_to_rotmat(obs["base_quat"])
        self.stage_step += 1

        if self.stage == "INIT":
            self._set("BACKUP")
        if self.stage == "BACKUP":
            if self.stage_step >= 10:
                self.fd = R_b[:, 0].copy()
                self.ld = R_b[:, 1].copy()
                self.init_bp = bp.copy()
                self.handles = self._detect_handles(obs)
                self.h_idx = 0
                z_loc = float(self.handles[0]["pos_loc"][2])
                self.torso_cmd = 1.0 if z_loc > 0.85 else 0.55
                self._set("APPROACH")
            return arm_act(np.zeros(3), obs, grip=-1.0, torso=0.9, gain=2.0, base_vx=-0.7, base_mode=1.0)

        assert self.fd is not None and self.ld is not None and self.init_bp is not None
        fd, ld = self.fd, self.ld
        h = self.handles[self.h_idx % len(self.handles)]
        hp = h["pos_w"]
        sgn = h["hinge_dir"]

        def to_loc(t: np.ndarray) -> np.ndarray:
            return R_b.T @ (t - eef)

        if self.stage == "RETURN_BASE":
            err = self.init_bp - bp
            bvx = float(np.clip(2.5 * np.dot(err, fd), -0.65, 0.65))
            bvy = float(np.clip(2.5 * np.dot(err, ld), -0.65, 0.65))
            if np.linalg.norm(err[:2]) < 0.08 or self.stage_step >= 28:
                self._set("APPROACH")
            tgt = hp - fd * 0.25
            return arm_act(to_loc(tgt), obs, grip=-1.0, torso=self.torso_cmd, gain=12.0, base_vx=bvx, base_vy=bvy, base_mode=1.0)

        if self.stage == "APPROACH":
            tgt = hp - fd * 0.12
            if np.linalg.norm(eef - tgt) < 0.04 or self.stage_step > 42:
                self._set("SEAT")
            return arm_act(to_loc(tgt), obs, grip=-1.0, torso=self.torso_cmd, gain=16.0, base_mode=-1.0)

        if self.stage == "SEAT":
            tgt = hp + fd * 0.025
            if np.linalg.norm(eef - tgt) < 0.03 or self.stage_step > 28:
                self._set("CLOSE")
            return arm_act(to_loc(tgt), obs, grip=-1.0, torso=self.torso_cmd, gain=14.0, base_mode=-1.0)

        if self.stage == "CLOSE":
            if self.stage_step >= 16:
                self.slip_count = 0
                self._set("PULL")
            return arm_act(to_loc(hp), obs, grip=1.0, torso=self.torso_cmd, gain=8.0, base_mode=-1.0)

        if self.stage == "PULL":
            gq = obs["gripper_qpos"]
            if float(abs(gq[0] - gq[1])) < 0.008:
                self.slip_count += 1
            else:
                self.slip_count = 0
            if (self.stage_step >= 20 and self.slip_count >= 8) or self.stage_step >= 52:
                self._set("HOOK_CLEAR")
            tgt = hp - fd * 0.50 + ld * (sgn * 0.34)
            return arm_act(to_loc(tgt), obs, grip=1.0, torso=self.torso_cmd, gain=16.0, base_vx=-0.42, base_mode=1.0)

        if self.stage == "HOOK_CLEAR":
            tgt = hp - fd * 0.42 - ld * (sgn * 0.20)
            if np.linalg.norm(eef - tgt) < 0.055 or self.stage_step >= 14:
                self._set("HOOK_STRAFE")
            return arm_act(to_loc(tgt), obs, grip=-1.0, torso=self.torso_cmd, gain=16.0, base_mode=-1.0)

        if self.stage == "HOOK_STRAFE":
            dy_out = float(np.dot(hp - bp, ld)) * sgn
            if dy_out >= 0.12 or self.stage_step >= 16:
                self._set("HOOK_ADVANCE")
            tgt = hp - fd * 0.42 - ld * (sgn * 0.20)
            return arm_act(to_loc(tgt), obs, grip=-1.0, torso=self.torso_cmd, gain=14.0, base_vy=-sgn * 0.55, base_mode=1.0)

        if self.stage == "HOOK_ADVANCE":
            dx_b = float(np.dot(hp - bp, fd))
            if dx_b <= 0.62 or self.stage_step >= 26:
                self._set("HOOK_GAP")
            tgt = hp - fd * 0.28 - ld * (sgn * 0.16)
            return arm_act(to_loc(tgt), obs, grip=-1.0, torso=self.torso_cmd, gain=14.0, base_vx=0.55, base_mode=1.0)

        if self.stage == "HOOK_GAP":
            tgt = hp - fd * 0.08 - ld * (sgn * 0.06)
            if np.linalg.norm(eef - tgt) < 0.045 or self.stage_step >= 18:
                self._set("HOOK_SWEEP")
            return arm_act(to_loc(tgt), obs, grip=1.0, torso=self.torso_cmd, gain=16.0, base_mode=-1.0)

        if self.stage_step >= 40 and len(self.handles) > 1:
            self.h_idx += 1
            self._set("RETURN_BASE")
        tgt = hp - fd * 0.16 + ld * (sgn * 0.72)
        return arm_act(to_loc(tgt), obs, grip=1.0, torso=self.torso_cmd, gain=16.0, base_vy=sgn * 0.45, base_mode=1.0)


class Policy:
    """Unified RoboCasa365 Atomic-Seen Router (pure natural-language routing)."""

    def __init__(self, task_name: str = "", lang: str = ""):
        self.task_name = task_name
        self.lang = lang
        ll = lang.lower()
        if "toaster oven" in ll and "close" in ll:
            self.skill: Any = CloseToasterOvenDoorV2Skill(lang)
        elif "fridge" in ll and "close" in ll:
            self.skill = CloseFridgeSkill(lang)
        elif "cabinet" in ll and "open" in ll:
            self.skill = OpenCabinetV2Skill(lang)
        elif "microwave" in ll and ("start" in ll or "turn on" in ll or "button" in ll):
            self.skill = TurnOnMicrowaveSkill(lang)
        elif "faucet" in ll and "turn on" in ll:
            self.skill = TurnOnSinkFaucetSkill(lang)
        else:
            self.skill = OpenCabinetV2Skill(lang)

    @property
    def stage(self) -> str:
        return getattr(self.skill, "stage", "INIT")

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        return self.skill(obs, step)
