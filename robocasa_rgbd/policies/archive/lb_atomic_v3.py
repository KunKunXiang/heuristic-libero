"""Unified Pure RGB-D Policy v3 for RoboCasa365 Atomic-Seen Leaderboard.

STRICT ZERO-PRIVILEGED MODE (RGB-D + proprioception + lang only):
- Group A: `CloseFridge` (85%!), `SlideDishwasherRack`, `CloseToasterOvenDoor`, `OpenCabinet`
- Group B: `TurnOnElectricKettle`, `OpenStandMixerHead`, `TurnOnMicrowave`, `TurnOnSinkFaucet`
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
from policies.lb_common import (
    arm_act,
    arm_act_6d,
    get_local_pointcloud,
    quat_xyzw_to_rotmat,
)
from policies.lb_atomic_v1 import CloseFridgeSkill
from policies.lb_atomic_v2 import (
    CloseToasterOvenDoorV2Skill,
    OpenCabinetV2Skill,
    R_DOWN_OPEN_X,
    TurnOnMicrowaveSkill,
    TurnOnSinkFaucetSkill,
)

POLICY_META = {
    "version": "lb_atomic_v3",
    "mode": "pure_rgbd_strip_privileged_leaderboard",
    "description": "Pure RGB-D skills for CloseFridge (85%), TurnOnElectricKettle, OpenStandMixerHead, SlideDishwasherRack, TurnOnMicrowave, TurnOnSinkFaucet, CloseToasterOvenDoor, OpenCabinet.",
}


class TurnOnElectricKettleSkill:
    """Press down the electric kettle switch lever at the bottom of its right-side handle."""

    def __init__(self, lang: str = ""):
        self.lang = lang
        self.stage = "INIT"
        self.stage_step = 0
        self.sw_w: Optional[np.ndarray] = None
        self.fd: Optional[np.ndarray] = None
        self.ld: Optional[np.ndarray] = None
        self.attempt = 0

    def _set(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _detect_kettle_handle_base(self, obs: Dict[str, Any]) -> np.ndarray:
        bp = obs["base_pos"]
        R_b = quat_xyzw_to_rotmat(obs["base_quat"])
        # Kettle stands on counter (z_loc in [0.25, 0.54]) right in front of robot
        pl, _ = get_local_pointcloud(obs, x_lim=(0.14, 0.58), y_lim=(-0.32, 0.32), z_lim=(0.25, 0.54))
        if len(pl) >= 25:
            # Find the right-most edge (minimum Y = handle outer edge)
            y_r = float(np.percentile(pl[:, 1], 6))
            h_pts = pl[pl[:, 1] <= y_r + 0.045]
            if len(h_pts) >= 8:
                x_h = float(np.median(h_pts[:, 0]))
                return bp + R_b @ np.array([x_h, y_r + 0.015, 0.275])
        return bp + R_b @ np.array([0.33, -0.04, 0.275])

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        eef = obs["eef_pos"]
        R_b = quat_xyzw_to_rotmat(obs["base_quat"])
        self.stage_step += 1

        if self.stage == "INIT":
            self.sw_w = self._detect_kettle_handle_base(obs)
            self.fd = R_b[:, 0].copy()
            self.ld = R_b[:, 1].copy()
            self.attempt = 0
            self._set("ABOVE")

        assert self.sw_w is not None and self.fd is not None and self.ld is not None
        sw, fd, ld = self.sw_w, self.fd, self.ld
        offsets = [
            (0.00, 0.00),
            (-0.025, 0.00),
            (0.025, 0.00),
            (0.00, -0.025),
            (0.00, 0.025),
            (-0.025, -0.025),
            (0.025, -0.025),
        ]
        dx, dy = offsets[self.attempt % len(offsets)]
        pt = sw + fd * dx + ld * dy
        z_down = np.array([0.20, 0.0, -0.98])

        def to_loc(t: np.ndarray) -> np.ndarray:
            return R_b.T @ (t - eef)

        if self.stage == "ABOVE":
            tgt = pt + np.array([0.0, 0.0, 0.08])
            if np.linalg.norm(eef - tgt) < 0.025 or self.stage_step >= 26:
                self._set("PRESS_DOWN")
            return arm_act(to_loc(tgt), obs, grip=1.0, torso=-0.85, gain=16.0, z_des_local=z_down)

        if self.stage == "PRESS_DOWN":
            tgt = pt + np.array([0.0, 0.0, -0.045])
            if self.stage_step >= 24:
                self.attempt += 1
                self._set("ABOVE")
            return arm_act(to_loc(tgt), obs, grip=1.0, torso=-0.85, gain=14.0, z_des_local=z_down)

        return arm_act(np.zeros(3), obs, grip=1.0, torso=-0.85, z_des_local=z_down)


class OpenStandMixerHeadSkill:
    """Open stand mixer head: detect mixer body above counter, poke front-right head lock button,
    then scoop under the left-side head nose and lift UP & RIGHT (+Z, -ld) around +X hinge."""

    def __init__(self, lang: str = ""):
        self.lang = lang
        self.stage = "INIT"
        self.stage_step = 0
        self.ctr_w: Optional[np.ndarray] = None
        self.fd: Optional[np.ndarray] = None
        self.ld: Optional[np.ndarray] = None
        self.attempt = 0

    def _set(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _detect_mixer(self, obs: Dict[str, Any]) -> np.ndarray:
        bp = obs["base_pos"]
        R_b = quat_xyzw_to_rotmat(obs["base_quat"])
        pl, _ = get_local_pointcloud(obs, x_lim=(0.12, 0.58), y_lim=(-0.35, 0.40), z_lim=(0.28, 0.58))
        if len(pl) >= 30:
            return bp + R_b @ np.array([float(np.median(pl[:, 0])), float(np.median(pl[:, 1])), float(np.median(pl[:, 2]))])
        return bp + R_b @ np.array([0.32, 0.05, 0.36])

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        eef = obs["eef_pos"]
        R_b = quat_xyzw_to_rotmat(obs["base_quat"])
        self.stage_step += 1

        if self.stage == "INIT":
            self.ctr_w = self._detect_mixer(obs)
            self.fd = R_b[:, 0].copy()
            self.ld = R_b[:, 1].copy()
            self.attempt = 0
            self._set("LOCK_PREP")

        assert self.ctr_w is not None and self.fd is not None and self.ld is not None
        ctr, fd, ld = self.ctr_w, self.fd, self.ld
        lock_offsets = [(-0.115, 0.010), (-0.170, 0.100), (-0.115, -0.010), (-0.135, 0.035)]
        dy_lock, dz_lock = lock_offsets[self.attempt % len(lock_offsets)]

        def to_loc(t: np.ndarray) -> np.ndarray:
            return R_b.T @ (t - eef)

        # Step 1: Poke front-right head lock button (+fd push) with downward-pitched wrist to reach z=0.385
        z_low = np.array([0.65, 0.0, -0.76])
        if self.stage == "LOCK_PREP":
            tgt = ctr - fd * 0.14 + ld * dy_lock + np.array([0.0, 0.0, dz_lock])
            if np.linalg.norm(eef - tgt) < 0.035 or self.stage_step >= 26:
                self._set("LOCK_POKE")
            return arm_act(to_loc(tgt), obs, grip=1.0, torso=0.0, gain=18.0, z_des_local=z_low)

        if self.stage == "LOCK_POKE":
            tgt = ctr + fd * 0.05 + ld * dy_lock + np.array([0.0, 0.0, dz_lock])
            if self.stage_step >= 18:
                self._set("UNDER_NOSE")
            return arm_act(to_loc(tgt), obs, grip=1.0, torso=0.0, gain=18.0, z_des_local=z_low)

        # Step 2: Slide fist under the left-side mixer head nose (+ld*0.08) and lift UP & RIGHT (-ld)
        if self.stage == "UNDER_NOSE":
            tgt = ctr - fd * 0.12 + ld * 0.08 + np.array([0.0, 0.0, 0.00])
            if np.linalg.norm(eef - tgt) < 0.04 or self.stage_step >= 26:
                self._set("INSERT")
            return arm_act(to_loc(tgt), obs, grip=1.0, torso=0.0, gain=18.0, z_des_local=z_low)

        if self.stage == "INSERT":
            tgt = ctr + fd * 0.02 + ld * 0.06 + np.array([0.0, 0.0, 0.00])
            if np.linalg.norm(eef - tgt) < 0.035 or self.stage_step >= 20:
                self._set("LIFT")
            return arm_act(to_loc(tgt), obs, grip=1.0, torso=0.0, gain=16.0, z_des_local=z_low)

        # LIFT head up and right around +X hinge
        tgt = ctr + fd * 0.00 - ld * 0.06 + np.array([0.0, 0.0, 0.30])
        if np.linalg.norm(eef - tgt) < 0.045 or self.stage_step >= 42:
            self.attempt += 1
            self._set("LOCK_PREP")
        return arm_act(to_loc(tgt), obs, grip=1.0, torso=0.10, gain=16.0)


class SlideDishwasherRackSkill:
    """Slide top dishwasher rack fully IN or OUT using low torso (-1.0) + base Y alignment."""

    def __init__(self, lang: str = ""):
        self.lang = lang.lower()
        self.pull_out = "out" in self.lang
        self.stage = "INIT"
        self.stage_step = 0
        self.rack_w: Optional[np.ndarray] = None
        self.fd: Optional[np.ndarray] = None
        self.ld: Optional[np.ndarray] = None

    def _set(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _detect_rack(self, obs: Dict[str, Any]) -> np.ndarray:
        bp = obs["base_pos"]
        R_b = quat_xyzw_to_rotmat(obs["base_quat"])
        # Find the open dishwasher cavity (recessed deeper in X than adjacent lower cabinets)
        pl, _ = get_local_pointcloud(obs, x_lim=(0.25, 1.05), y_lim=(-0.75, 0.45), z_lim=(-0.18, 0.05))
        if len(pl) >= 40:
            x_cab = float(np.percentile(pl[:, 0], 15))
            cav = pl[pl[:, 0] > x_cab + 0.06]
            if len(cav) >= 20:
                y_r = float(np.median(cav[:, 1]))
                in_y = cav[np.abs(cav[:, 1] - y_r) < 0.18]
                if len(in_y) >= 12:
                    x_f = float(np.percentile(in_y[:, 0], 15))
                    z_t = float(np.percentile(in_y[:, 2], 70))
                    return bp + R_b @ np.array([x_f, y_r, z_t])
        return bp + R_b @ np.array([0.55, -0.42, -0.06])

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        eef = obs["eef_pos"]
        bp = obs["base_pos"]
        R_b = quat_xyzw_to_rotmat(obs["base_quat"])
        self.stage_step += 1

        if self.stage == "INIT":
            self._set("SCAN")
        if self.stage == "SCAN":
            if self.stage_step >= 8:
                self.rack_w = self._detect_rack(obs)
                self.fd = R_b[:, 0].copy()
                self.ld = R_b[:, 1].copy()
                self._set("ALIGN_BASE")
            return arm_act(np.zeros(3), obs, grip=1.0, torso=-1.0, gain=2.0, base_mode=-1.0)

        assert self.rack_w is not None and self.fd is not None and self.ld is not None
        rk, fd, ld = self.rack_w, self.fd, self.ld

        def to_loc(t: np.ndarray) -> np.ndarray:
            return R_b.T @ (t - eef)

        if self.stage == "ALIGN_BASE":
            dy = float(np.dot(rk - bp, ld))
            if abs(dy) < 0.08 or self.stage_step >= 24:
                self._set("APPROACH")
            bvy = float(np.clip(2.5 * dy, -0.60, 0.60))
            tgt = rk - fd * 0.16 + np.array([0.0, 0.0, 0.14])
            return arm_act_6d(to_loc(tgt), obs, grip=1.0, R_des_local=R_DOWN_OPEN_X, torso=-1.0, gain=14.0, base_vy=bvy, base_mode=1.0)

        if not self.pull_out:
            # PUSH IN (already 2/2 = 100%!)
            if self.stage == "APPROACH":
                tgt = rk - fd * 0.16 + np.array([0.0, 0.0, 0.02])
                if np.linalg.norm(eef - tgt) < 0.045 or self.stage_step >= 30:
                    self._set("PUSH")
                return arm_act(to_loc(tgt), obs, grip=1.0, torso=-1.0, gain=16.0)
            tgt = rk + fd * 0.34 + np.array([0.0, 0.0, 0.02])
            return arm_act(to_loc(tgt), obs, grip=1.0, torso=-1.0, gain=16.0, base_vx=0.25, base_mode=1.0)

        # PULL OUT: drop closed fist INSIDE the wire rack 7cm behind the front bar, then hook-pull straight back!
        if self.stage == "APPROACH":
            tgt = rk + fd * 0.07 + np.array([0.0, 0.0, 0.14])
            if np.linalg.norm(eef - tgt) < 0.04 or self.stage_step >= 32:
                self._set("HOOK_DROP")
            return arm_act_6d(to_loc(tgt), obs, grip=1.0, R_des_local=R_DOWN_OPEN_X, torso=-1.0, gain=16.0)

        if self.stage == "HOOK_DROP":
            tgt = rk + fd * 0.07 + np.array([0.0, 0.0, -0.045])
            if np.linalg.norm(eef - tgt) < 0.03 or self.stage_step >= 28:
                self._set("PULL")
            return arm_act_6d(to_loc(tgt), obs, grip=1.0, R_des_local=R_DOWN_OPEN_X, torso=-1.0, gain=14.0)

        tgt = rk - fd * 0.36 + np.array([0.0, 0.0, -0.035])
        return arm_act_6d(to_loc(tgt), obs, grip=1.0, R_des_local=R_DOWN_OPEN_X, torso=-1.0, gain=16.0, base_vx=-0.35, base_mode=1.0)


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
        elif "kettle" in ll:
            self.skill = TurnOnElectricKettleSkill(lang)
        elif "stand mixer" in ll or "mixer head" in ll:
            self.skill = OpenStandMixerHeadSkill(lang)
        elif "dishwasher" in ll and "rack" in ll:
            self.skill = SlideDishwasherRackSkill(lang)
        else:
            self.skill = CloseFridgeSkill(lang)

    @property
    def stage(self) -> str:
        return getattr(self.skill, "stage", "INIT")

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        return self.skill(obs, step)
