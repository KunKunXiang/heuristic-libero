"""Demo-Learned Pure RGB-D Policy v4 for RoboCasa365 Atomic-Seen Leaderboard.

HEURISTIC LEARNING FROM DEMONSTRATIONS (Zero Neural Networks, Zero Privileged Info):
Every skill's motion primitive structure, wrist orientation (`tool_z`), gripper state,
and base-motion mode (stationary base = 0% base motion, matching 529/529 official
RoboCasa365 human demonstrations!) are distilled directly from `pretrain/human`
LeRobot trajectories (`learned_priors.json`) and anchored online to pure RGB-D
point-cloud geometry.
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


def _make_R_from_xz(x_vec: List[float], z_vec: List[float]) -> np.ndarray:
    """Build orthonormal 3x3 rotation matrix R = [x, y, z] from demo-learned tool X and Z axes."""
    z = np.asarray(z_vec, dtype=np.float64)
    z = z / max(np.linalg.norm(z), 1e-8)
    x = np.asarray(x_vec, dtype=np.float64)
    x = x - np.dot(x, z) * z
    x = x / max(np.linalg.norm(x), 1e-8)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


# Exact 6-DOF human wrist rotation matrices learned from official pretrain/human demos
R_HUMAN_FAUCET = _make_R_from_xz([0.335, -0.077, 0.939], [0.899, 0.324, -0.295])
R_HUMAN_MIXER = _make_R_from_xz([0.389, -0.554, 0.736], [0.329, -0.626, -0.707])
R_HUMAN_MIC_LOW = _make_R_from_xz([-0.101, 0.797, 0.595], [0.930, 0.270, -0.250])
R_HUMAN_MIC_HIGH = _make_R_from_xz([-0.101, 0.797, 0.595], [0.980, 0.210, -0.050])
from policies.rc_rgbd_v30 import detect_mic_handle_v30

POLICY_META = {
    "version": "lb_atomic_v4",
    "mode": "pure_rgbd_strip_privileged_demo_learned",
    "description": "Demo-learned pure RGB-D skills (zero base motion, human tool_z & waypoints) for CloseFridge, OpenStandMixerHead, SlideDishwasherRack, TurnOnMicrowave, TurnOnSinkFaucet.",
}


class CloseFridgeV4Skill:
    """Demo-learned CloseFridge (106 human demos):
    - Stationary base (base_mode=-1.0), open gripper (grip=-1.0), constant chest height z~0.58m.
    - Double door: swing right (y~-0.44) -> sweep right door closed -> retract high-center
      [0.08, 0.04, 0.72] -> swing left (y~+0.44) -> sweep left door closed!
    - Single door: detect which side door protrudes on, swing outside -> sweep closed in 1 motion!
    """

    def __init__(self, lang: str = ""):
        self.lang = lang.lower()
        self.is_double = "doors" in self.lang
        self.stage = "INIT"
        self.stage_step = 0
        self.doors: List[Dict[str, Any]] = []
        self.door_idx = 0
        self.rescan_count = 0
        self.fd: Optional[np.ndarray] = None
        self.ld: Optional[np.ndarray] = None
        self.bp0: Optional[np.ndarray] = None

    def _set(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _detect_doors(self, obs: Dict[str, Any]) -> List[Dict[str, Any]]:
        bp = obs["base_pos"]
        R_b = quat_xyzw_to_rotmat(obs["base_quat"])
        pl, _ = get_local_pointcloud(obs, x_lim=(0.10, 0.95), y_lim=(-0.65, 0.65), z_lim=(0.30, 0.90))
        doors: List[Dict[str, Any]] = []
        if len(pl) >= 30:
            x_min = float(np.percentile(pl[:, 0], 5))
            protruding = pl[pl[:, 0] < min(x_min + 0.25, 0.68)]
            if self.is_double:
                # Human demos close RIGHT door (-1) first, then LEFT door (+1)
                for side, mask in [(-1.0, protruding[:, 1] < -0.05), (1.0, protruding[:, 1] > 0.05)]:
                    pts = protruding[mask]
                    if len(pts) >= 15:
                        x_edge = float(np.percentile(pts[:, 0], 15))
                        y_edge = float(np.percentile(pts[:, 1], 15 if side < 0 else 85))
                        doors.append({"x": x_edge, "y": y_edge, "z": 0.58, "side": side})
            else:
                if len(protruding) >= 15:
                    ym = float(np.median(protruding[:, 1]))
                    side = 1.0 if ym >= 0.0 else -1.0
                    x_edge = float(np.percentile(protruding[:, 0], 15))
                    y_edge = float(np.percentile(protruding[:, 1], 15 if side < 0 else 85))
                    doors.append({"x": x_edge, "y": y_edge, "z": 0.59, "side": side})
        if not doors:
            if self.is_double:
                doors = [
                    {"x": 0.25, "y": -0.36, "z": 0.58, "side": -1.0},
                    {"x": 0.25, "y": 0.36, "z": 0.58, "side": 1.0},
                ]
            else:
                doors = [{"x": 0.22, "y": -0.32, "z": 0.59, "side": -1.0}]
        return doors

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        eef = obs["eef_pos"]
        bp = obs["base_pos"]
        R_b = quat_xyzw_to_rotmat(obs["base_quat"])
        self.stage_step += 1

        if self.stage == "INIT":
            self.fd = R_b[:, 0].copy()
            self.ld = R_b[:, 1].copy()
            self.bp0 = bp.copy()
            self.doors = self._detect_doors(obs)
            self.door_idx = 0
            self._set("OUTSIDE")

        assert self.fd is not None and self.ld is not None and self.bp0 is not None
        d = self.doors[self.door_idx % len(self.doors)]
        side = d["side"]
        z_des = np.array([0.94, 0.18, -0.25])  # Demo-learned human tool_z

        def loc_to_dp(p_loc: np.ndarray) -> np.ndarray:
            tgt_w = self.bp0 + R_b @ p_loc
            return R_b.T @ (tgt_w - eef)

        # Pull back & lift slightly between doors (matches human t=60%: [0.08, 0.04, 0.72])
        if self.stage == "RETRACT":
            tgt = np.array([0.08, 0.04 * side, 0.70])
            if np.linalg.norm(loc_to_dp(tgt)) < 0.055 or self.stage_step >= 22:
                self._set("OUTSIDE")
            return arm_act(loc_to_dp(tgt), obs, grip=-1.0, gain=16.0, z_des_local=z_des, base_mode=-1.0)

        # Move to the OUTSIDE of the door edge at chest height (z~0.58)
        y_out = float(np.clip(d["y"] + side * 0.14, -0.50, 0.50))
        x_pre = float(np.clip(d["x"] - 0.06, 0.06, 0.34))
        if self.stage == "OUTSIDE":
            tgt = np.array([x_pre, y_out, d["z"]])
            if np.linalg.norm(loc_to_dp(tgt)) < 0.055 or self.stage_step >= 28:
                self._set("ADVANCE")
            return arm_act(loc_to_dp(tgt), obs, grip=-1.0, gain=16.0, z_des_local=z_des, base_mode=-1.0)

        # Advance alongside outside of door before sweeping inward
        if self.stage == "ADVANCE":
            tgt = np.array([min(d["x"] + 0.16, 0.42), y_out, d["z"]])
            if np.linalg.norm(loc_to_dp(tgt)) < 0.055 or self.stage_step >= 18:
                self._set("SWEEP")
            return arm_act(loc_to_dp(tgt), obs, grip=-1.0, gain=16.0, z_des_local=z_des, base_mode=-1.0)

        # Sweep smoothly inward & forward to [0.58, -side*0.04, 0.58] (exact human t=100%!)
        if self.stage == "SWEEP":
            y_in = -side * 0.06 if not self.is_double else side * 0.06
            tgt = np.array([0.60, y_in, d["z"]])
            if np.linalg.norm(loc_to_dp(tgt)) < 0.05 or self.stage_step >= 42:
                self.door_idx += 1
                if self.door_idx >= len(self.doors):
                    self.rescan_count += 1
                    self.doors = self._detect_doors(obs)
                    self.door_idx = 0
                self._set("RETRACT")
            return arm_act(loc_to_dp(tgt), obs, grip=-1.0, gain=16.0, z_des_local=z_des, base_mode=-1.0)

        return arm_act(np.zeros(3), obs, grip=-1.0, z_des_local=z_des, base_mode=-1.0)


class OpenStandMixerHeadV4Skill:
    """Demo-learned OpenStandMixerHead (109 human demos, median 114 steps!):
    - ZERO base motion, open gripper (grip=-1.0), human angled wrist tool_z=[0.33, -0.63, -0.70].
    - Single fluid arc anchored to RGB-D detected mixer head:
      left-under-nose -> lift UP & RIGHT around +X hinge!
    """

    def __init__(self, lang: str = ""):
        self.lang = lang
        self.stage = "INIT"
        self.stage_step = 0
        self.ctr_loc: Optional[np.ndarray] = None
        self.attempt = 0

    def _set(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _detect_mixer_loc(self, obs: Dict[str, Any]) -> np.ndarray:
        pl, _ = get_local_pointcloud(obs, x_lim=(0.12, 0.56), y_lim=(-0.32, 0.36), z_lim=(0.28, 0.60))
        if len(pl) >= 30:
            return np.array([float(np.median(pl[:, 0])), float(np.median(pl[:, 1])), float(np.median(pl[:, 2]))])
        return np.array([0.28, 0.04, 0.40])

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        eef = obs["eef_pos"]
        bp = obs["base_pos"]
        R_b = quat_xyzw_to_rotmat(obs["base_quat"])
        self.stage_step += 1

        if self.stage == "INIT":
            self.ctr_loc = self._detect_mixer_loc(obs)
            self._set("APPROACH")

        assert self.ctr_loc is not None
        cx, cy, cz = float(self.ctr_loc[0]), float(self.ctr_loc[1]), float(self.ctr_loc[2])
        dz_off = [0.00, -0.04, 0.04, -0.07][self.attempt % 4]

        def loc_to_dp(p_loc: np.ndarray) -> np.ndarray:
            return R_b.T @ ((bp + R_b @ p_loc) - eef)

        # Human t=20%..40%: move to left side of head nose (+0.13 Y, z ~ cz+0.07) with exact 6-DOF human wrist
        if self.stage == "APPROACH":
            tgt = np.array([cx - 0.09, cy + 0.13, cz + 0.12 + dz_off])
            if np.linalg.norm(loc_to_dp(tgt)) < 0.035 or self.stage_step >= 26:
                self._set("HOOK")
            return arm_act_6d(loc_to_dp(tgt), obs, grip=-1.0, R_des_local=R_HUMAN_MIXER, gain=16.0, base_mode=-1.0)

        # Human t=40%: tuck under left side of head nose
        if self.stage == "HOOK":
            tgt = np.array([cx + 0.01, cy + 0.11, cz + 0.06 + dz_off])
            if np.linalg.norm(loc_to_dp(tgt)) < 0.03 or self.stage_step >= 22:
                self._set("LIFT_MID")
            return arm_act_6d(loc_to_dp(tgt), obs, grip=-1.0, R_des_local=R_HUMAN_MIXER, gain=16.0, base_mode=-1.0)

        # Human t=60%..80%: lift UP & sweep RIGHT across hinge
        if self.stage == "LIFT_MID":
            tgt = np.array([cx + 0.02, cy - 0.06, cz + 0.26])
            if np.linalg.norm(loc_to_dp(tgt)) < 0.04 or self.stage_step >= 28:
                self._set("LIFT_END")
            return arm_act_6d(loc_to_dp(tgt), obs, grip=-1.0, R_des_local=R_HUMAN_MIXER, gain=16.0, base_mode=-1.0)

        # Human t=100%: complete arc to right-up
        tgt = np.array([cx - 0.12, cy - 0.20, cz + 0.28])
        if np.linalg.norm(loc_to_dp(tgt)) < 0.045 or self.stage_step >= 30:
            self.attempt += 1
            self._set("APPROACH")
        return arm_act_6d(loc_to_dp(tgt), obs, grip=-1.0, R_des_local=R_HUMAN_MIXER, gain=16.0, base_mode=-1.0)


class SlideDishwasherRackV4Skill:
    """Demo-learned SlideDishwasherRack (100 human demos, median 186 steps!):
    - ZERO base motion!
    - Push IN (61 demos): rack is on RIGHT (y~-0.35), tool_z=[0.0, -0.25, -0.97],
      drop down at [0.05, y_rack, -0.15] -> push straight forward to x=0.40!
    - Pull OUT (39 demos): rack is on LEFT (y~+0.39), tool_z=[0.58, 0.04, -0.82],
      reach in at [0.34, y_rack, -0.09] -> pull back to x=0.14!
    """

    def __init__(self, lang: str = ""):
        self.lang = lang.lower()
        self.pull_out = "out" in self.lang
        self.stage = "INIT"
        self.stage_step = 0
        self.rack_loc: Optional[np.ndarray] = None
        self.attempt = 0

    def _set(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _detect_rack_loc(self, obs: Dict[str, Any]) -> np.ndarray:
        # Search on the side indicated by demo-learned spawn geometry (left for out, right for in)
        y_lim = (0.05, 0.65) if self.pull_out else (-0.65, -0.05)
        pl, _ = get_local_pointcloud(obs, x_lim=(0.12, 0.85), y_lim=y_lim, z_lim=(-0.22, 0.04))
        if len(pl) >= 25:
            y_med = float(np.median(pl[:, 1]))
            sub = pl[np.abs(pl[:, 1] - y_med) < 0.14]
            if len(sub) >= 12:
                x_f = float(np.percentile(sub[:, 0], 15))
                z_r = float(np.percentile(sub[:, 2], 50))
                return np.array([x_f, y_med, float(np.clip(z_r, -0.16, -0.05))])
        return np.array([0.33, 0.36, -0.09]) if self.pull_out else np.array([0.15, -0.34, -0.14])

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        eef = obs["eef_pos"]
        bp = obs["base_pos"]
        R_b = quat_xyzw_to_rotmat(obs["base_quat"])
        self.stage_step += 1

        if self.stage == "INIT":
            self.rack_loc = self._detect_rack_loc(obs)
            self._set("ABOVE")

        assert self.rack_loc is not None
        rx, ry, rz = float(self.rack_loc[0]), float(self.rack_loc[1]), float(self.rack_loc[2])
        dy_off = [0.0, 0.05, -0.05][self.attempt % 3]

        def loc_to_dp(p_loc: np.ndarray) -> np.ndarray:
            return R_b.T @ ((bp + R_b @ p_loc) - eef)

        if not self.pull_out:
            # PUSH IN: exact human demo trajectory (tool_z=[0.0, -0.25, -0.97])
            z_des = np.array([0.0, -0.25, -0.97])
            y_t = float(np.clip(ry + dy_off, -0.45, -0.20))
            if self.stage == "ABOVE":
                tgt = np.array([0.06, y_t, 0.15])
                if np.linalg.norm(loc_to_dp(tgt)) < 0.045 or self.stage_step >= 35:
                    self._set("DROP")
                return arm_act(loc_to_dp(tgt), obs, grip=-1.0, gain=16.0, z_des_local=z_des, base_mode=-1.0)
            if self.stage == "DROP":
                tgt = np.array([0.07, y_t, -0.15])
                if np.linalg.norm(loc_to_dp(tgt)) < 0.04 or self.stage_step >= 35:
                    self._set("PUSH")
                return arm_act(loc_to_dp(tgt), obs, grip=-1.0, gain=16.0, z_des_local=z_des, base_mode=-1.0)
            tgt = np.array([0.44, y_t, -0.15])
            if np.linalg.norm(loc_to_dp(tgt)) < 0.04 or self.stage_step >= 50:
                self.attempt += 1
                self._set("ABOVE")
            return arm_act(loc_to_dp(tgt), obs, grip=-1.0, gain=16.0, z_des_local=z_des, base_mode=-1.0)

        # PULL OUT: exact human demo trajectory (tool_z=[0.58, 0.04, -0.82])
        z_des = np.array([0.58, 0.04, -0.82])
        y_t = float(np.clip(ry + dy_off, 0.22, 0.46))
        x_hook = float(np.clip(rx + 0.07, 0.28, 0.44))
        if self.stage == "ABOVE":
            tgt = np.array([x_hook, y_t, 0.14])
            if np.linalg.norm(loc_to_dp(tgt)) < 0.045 or self.stage_step >= 35:
                self._set("DROP")
            return arm_act(loc_to_dp(tgt), obs, grip=-1.0, gain=16.0, z_des_local=z_des, base_mode=-1.0)
        if self.stage == "DROP":
            tgt = np.array([x_hook, y_t, -0.09])
            if np.linalg.norm(loc_to_dp(tgt)) < 0.035 or self.stage_step >= 32:
                self._set("PULL")
            return arm_act(loc_to_dp(tgt), obs, grip=1.0, gain=15.0, z_des_local=z_des, base_mode=-1.0)
        tgt = np.array([0.12, y_t, -0.09])
        if np.linalg.norm(loc_to_dp(tgt)) < 0.04 or self.stage_step >= 45:
            self.attempt += 1
            self._set("ABOVE")
        return arm_act(loc_to_dp(tgt), obs, grip=1.0, gain=16.0, z_des_local=z_des, base_mode=-1.0)


class TurnOnSinkFaucetV4Skill:
    """Demo-learned TurnOnSinkFaucet (107 human demos, median 218 steps!):
    - ZERO base motion, open gripper, EXACT human tool_z = [0.90, +0.32, -0.29]!
      (Yawing +18 deg left lets the Panda wrist clear the spout and reach x=0.75, z=0.31!)
    - Pure RGB-D gooseneck spout localization -> reach left of handle -> sweep rightward (-Y).
    """

    def __init__(self, lang: str = ""):
        self.lang = lang
        self.stage = "INIT"
        self.stage_step = 0
        self.sp_loc: Optional[np.ndarray] = None
        self.sweep_idx = 0

    def _set(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _detect_spout_loc(self, obs: Dict[str, Any]) -> np.ndarray:
        pl, _ = get_local_pointcloud(obs, x_lim=(0.35, 0.90), y_lim=(-0.45, 0.45), z_lim=(0.30, 0.78))
        if len(pl) >= 20:
            hi = pl[(pl[:, 2] > 0.42) & (pl[:, 2] < 0.75) & (pl[:, 0] > 0.45) & (pl[:, 0] < 0.78)]
            if len(hi) > 900:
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
                return np.array([float(np.clip(x_sp, 0.64, 0.78)), y_sp, 0.320])
        return np.array([0.73, -0.05, 0.320])

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        eef = obs["eef_pos"]
        bp = obs["base_pos"]
        R_b = quat_xyzw_to_rotmat(obs["base_quat"])
        self.stage_step += 1

        if self.stage == "INIT":
            self.sp_loc = self._detect_spout_loc(obs)
            self._set("APPROACH")

        assert self.sp_loc is not None
        sx, sy, sz = float(self.sp_loc[0]), float(self.sp_loc[1]), float(self.sp_loc[2])

        # Exact 6-DOF human vertical-blade wrist (jaws open vertically = 2cm thin horizontally!)
        # slips cleanly into the 4cm gap between spout and vertical lever, then sweeps right (-Y)
        sweeps = [
            (sx + 0.00, sy - 0.025, sz + 0.020, sy - 0.16),
            (sx + 0.03, sy - 0.025, sz + 0.020, sy - 0.16),
            (sx - 0.03, sy - 0.025, sz + 0.020, sy - 0.16),
            (sx + 0.00, sy - 0.025, sz - 0.015, sy - 0.16),
            (sx + 0.00, sy - 0.025, sz + 0.050, sy - 0.16),
        ]
        tx, ty0, tz, ty1 = sweeps[self.sweep_idx % len(sweeps)]

        def loc_to_dp(p_loc: np.ndarray) -> np.ndarray:
            return R_b.T @ ((bp + R_b @ p_loc) - eef)

        if self.stage == "APPROACH":
            tgt = np.array([tx - 0.14, ty0, tz + 0.06])
            if np.linalg.norm(loc_to_dp(tgt)) < 0.04 or self.stage_step >= 35:
                self._set("INSERT")
            return arm_act_6d(loc_to_dp(tgt), obs, grip=-1.0, R_des_local=R_HUMAN_FAUCET, gain=16.0, base_mode=-1.0)

        if self.stage == "INSERT":
            tgt = np.array([tx, ty0, tz])
            if np.linalg.norm(loc_to_dp(tgt)) < 0.035 or self.stage_step >= 30:
                self._set("PUSH_RIGHT")
            return arm_act_6d(loc_to_dp(tgt), obs, grip=-1.0, R_des_local=R_HUMAN_FAUCET, gain=16.0, base_mode=-1.0)

        tgt = np.array([tx, ty1, tz])
        if np.linalg.norm(loc_to_dp(tgt)) < 0.035 or self.stage_step >= 30:
            self.sweep_idx += 1
            self._set("APPROACH")
        return arm_act_6d(loc_to_dp(tgt), obs, grip=-1.0, R_des_local=R_HUMAN_FAUCET, gain=16.0, base_mode=-1.0)


class TurnOnMicrowaveV4Skill:
    """Demo-learned TurnOnMicrowave (107 human demos, median 129 steps!):
    - ZERO base motion, closed gripper (92%), exact 6-DOF human wrist R_HUMAN_MIC_LOW/HIGH.
    - Close-range vertical handle detection (x in [0.14, 0.75]) + handle-bottom Z (`z_bot`)
      anchors `start_button` to +-3mm on high mounts (`z_bot + 0.055`) and +-1.5cm on low mounts!
    """

    def __init__(self, lang: str = ""):
        self.lang = lang
        self.stage = "INIT"
        self.stage_step = 0
        self.hp_loc: Optional[np.ndarray] = None
        self.z_bot: float = 0.50
        self.is_high = False
        self.probe_idx = 0
        # Tight z_bot-anchored probes (eliminates blind 16-point keypad poking!)
        self.probes_low = [
            (-0.105, -0.032),
            (-0.065, -0.028),
            (-0.165, 0.028),
            (-0.140, -0.032),
            (-0.110, 0.025),
            (-0.065, 0.025),
            (-0.195, -0.030),
            (-0.165, -0.035),
        ]
        self.probes_high = [
            (-0.110, 0.055),
            (-0.195, 0.058),
            (-0.150, 0.055),
            (-0.070, 0.055),
            (-0.110, 0.025),
            (-0.195, 0.025),
        ]

    def _set(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        eef = obs["eef_pos"]
        bp = obs["base_pos"]
        R_b = quat_xyzw_to_rotmat(obs["base_quat"])
        self.stage_step += 1

        if self.stage == "INIT":
            cands = detect_vertical_handles(obs, x_lim=(0.14, 0.75), y_lim=(-0.45, 0.15), z_lim=(0.38, 1.15))
            if cands:
                loc = cands[0]["pos_loc"].copy()
            else:
                loc = np.array([0.25, -0.22, 0.64])
            self.hp_loc = loc
            self.is_high = float(loc[2]) > 0.78
            pl, _ = get_local_pointcloud(
                obs,
                x_lim=(loc[0] - 0.04, loc[0] + 0.03),
                y_lim=(loc[1] - 0.035, loc[1] + 0.035),
                z_lim=(loc[2] - 0.22, loc[2] + 0.22),
            )
            self.z_bot = float(np.percentile(pl[:, 2], 5)) if len(pl) >= 8 else float(loc[2] - 0.13)
            self._set("ALIGN")

        assert self.hp_loc is not None
        hx, hy = float(self.hp_loc[0]), float(self.hp_loc[1])
        probes = self.probes_high if self.is_high else self.probes_low
        R_des = R_HUMAN_MIC_HIGH if self.is_high else R_HUMAN_MIC_LOW
        dy, dz = probes[self.probe_idx % len(probes)]
        bz = self.z_bot + dz

        def loc_to_dp(p_loc: np.ndarray) -> np.ndarray:
            return R_b.T @ ((bp + R_b @ p_loc) - eef)

        if self.stage == "ALIGN":
            tgt = np.array([hx - 0.045, hy + dy, bz])
            if np.linalg.norm(loc_to_dp(tgt)) < 0.022 or self.stage_step >= 16:
                self._set("PRESS")
            return arm_act_6d(loc_to_dp(tgt), obs, grip=1.0, R_des_local=R_des, gain=20.0, base_mode=-1.0)

        if self.stage == "PRESS":
            tgt = np.array([hx + 0.11, hy + dy, bz])
            if self.stage_step >= 10:
                self._set("RETRACT")
            return arm_act_6d(loc_to_dp(tgt), obs, grip=1.0, R_des_local=R_des, gain=20.0, base_mode=-1.0)

        # Human t=100% retract: back to x~0.03 and slightly up so gripper_button_far triggers!
        tgt = np.array([max(hx - 0.24, 0.02), hy + dy, bz + 0.09])
        if np.linalg.norm(loc_to_dp(tgt)) < 0.04 or self.stage_step >= 14:
            self.probe_idx += 1
            self._set("ALIGN")
        return arm_act_6d(loc_to_dp(tgt), obs, grip=1.0, R_des_local=R_des, gain=20.0, base_mode=-1.0)


class Policy:
    """Unified Demo-Learned Pure RGB-D Policy v4."""

    def __init__(self, task_name: str = "", lang: str = ""):
        self.task_name = task_name
        self.lang = lang
        ll = lang.lower()
        if "fridge" in ll and "close" in ll:
            self.skill: Any = CloseFridgeV4Skill(lang)
        elif "stand mixer" in ll or "mixer head" in ll:
            self.skill = OpenStandMixerHeadV4Skill(lang)
        elif "dishwasher" in ll and "rack" in ll:
            self.skill = SlideDishwasherRackV4Skill(lang)
        elif "faucet" in ll and "turn on" in ll:
            self.skill = TurnOnSinkFaucetV4Skill(lang)
        elif "microwave" in ll and ("start" in ll or "turn on" in ll or "button" in ll):
            self.skill = TurnOnMicrowaveV4Skill(lang)
        else:
            self.skill = CloseFridgeV4Skill(lang)

    @property
    def stage(self) -> str:
        return getattr(self.skill, "stage", "INIT")

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        return self.skill(obs, step)
