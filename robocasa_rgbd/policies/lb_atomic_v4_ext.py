"""Demo-Learned Pure RGB-D Skills (Batch 2) for RoboCasa365 Atomic-Seen.

Directly distilled from official RoboCasa365 `pretrain/human` demonstrations:
- `CloseToasterOvenDoorV4Skill` (110 demos, 179 steps): NO grasping! Open gripper slides
  under front lip at z~0.25 with R_HUMAN_TOASTER and scoops up-and-forward to [0.39, y, 0.48].
- `TurnOnElectricKettleV4Skill` (108 demos, 111 steps): Closed gripper points LEFT & DOWN
  (`tool_z=[0.23, +0.83, -0.51]`), slips sideways under right handle loop, presses down to z=0.24.
- `OpenCabinetV4Skill` (107 demos, 375 steps): Stationary base, R_HUMAN_CABINET (jaws open
  horizontally around vertical handle at z~0.83), grasp & pull open.
- `OpenDrawerV4Skill` (102 demos, 202 steps): Stationary base, R_HUMAN_DRAWER, grasp front
  drawer handle at z~0.06..0.14 and pull straight back to x=-0.20.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
from policies.lb_common import (
    arm_act_6d,
    detect_vertical_handles,
    get_local_pointcloud,
    quat_xyzw_to_rotmat,
)
from policies.lb_atomic_v4 import _make_R_from_xz

POLICY_META = {
    "version": "lb_atomic_v4_ext",
    "mode": "pure_rgbd_strip_privileged_demo_learned",
    "description": "Demo-learned pure RGB-D skills for CloseToasterOvenDoor, TurnOnElectricKettle, OpenCabinet, OpenDrawer.",
}

# Exact 6-DOF human wrist rotation matrices learned from official pretrain/human demos
R_HUMAN_TOASTER = _make_R_from_xz([0.369, -0.036, 0.929], [0.826, 0.148, -0.544])
R_HUMAN_KETTLE = _make_R_from_xz([0.204, 0.456, 0.866], [0.234, 0.831, -0.505])
R_HUMAN_CABINET = _make_R_from_xz([0.210, 0.004, 0.978], [0.974, -0.217, -0.067])
R_HUMAN_DRAWER = _make_R_from_xz([0.053, -0.307, -0.950], [0.947, 0.042, -0.317])


class CloseToasterOvenDoorV4Skill:
    """Demo-learned CloseToasterOvenDoor (110 demos, median 179 steps, 0% grasp!):
    - Open gripper, zero base motion, R_HUMAN_TOASTER.
    - Detect protruding front door lip above counter (z in [0.225, 0.34]) -> scoop UP & FORWARD!
    """

    def __init__(self, lang: str = ""):
        self.lang = lang
        self.stage = "INIT"
        self.stage_step = 0
        self.lip_loc: Optional[np.ndarray] = None
        self.attempt = 0

    def _set(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _detect_lip_loc(self, obs: Dict[str, Any]) -> np.ndarray:
        pl, _ = get_local_pointcloud(obs, x_lim=(0.08, 0.52), y_lim=(-0.32, 0.35), z_lim=(0.225, 0.36))
        if len(pl) >= 15:
            xf = float(np.percentile(pl[:, 0], 6))
            fr = pl[pl[:, 0] < xf + 0.035]
            if len(fr) >= 8:
                return np.array([xf, float(np.median(fr[:, 1])), float(np.clip(np.median(fr[:, 2]), 0.24, 0.30))])
        return np.array([0.16, 0.16, 0.255])

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        eef = obs["eef_pos"]
        bp = obs["base_pos"]
        R_b = quat_xyzw_to_rotmat(obs["base_quat"])
        self.stage_step += 1

        if self.stage == "INIT":
            self.lip_loc = self._detect_lip_loc(obs)
            self._set("PRE")

        assert self.lip_loc is not None
        lx, ly, lz = float(self.lip_loc[0]), float(self.lip_loc[1]), float(self.lip_loc[2])
        dy = [0.0, -0.05, 0.05][self.attempt % 3]

        def loc_to_dp(p_loc: np.ndarray) -> np.ndarray:
            return R_b.T @ ((bp + R_b @ p_loc) - eef)

        # Human t=25%: position open vertical fork IN FRONT of handle bar at exact lip height
        if self.stage == "PRE":
            tgt = np.array([max(lx - 0.09, 0.06), ly + dy, lz - 0.005])
            if np.linalg.norm(loc_to_dp(tgt)) < 0.035 or self.stage_step >= 28:
                self._set("UNDER")
            return arm_act_6d(loc_to_dp(tgt), obs, grip=-1.0, R_des_local=R_HUMAN_TOASTER, gain=16.0, base_mode=-1.0)

        # Human t=50%: slide horizontally FORWARD so the handle bar slips between upper & lower fingers!
        if self.stage == "UNDER":
            tgt = np.array([lx + 0.045, ly + dy, lz - 0.005])
            if np.linalg.norm(loc_to_dp(tgt)) < 0.03 or self.stage_step >= 24:
                self._set("SCOOP")
            return arm_act_6d(loc_to_dp(tgt), obs, grip=-1.0, R_des_local=R_HUMAN_TOASTER, gain=16.0, base_mode=-1.0)

        # Human t=75%: scoop UP & FORWARD along door arc
        if self.stage == "SCOOP":
            tgt = np.array([lx + 0.12, ly + dy, lz + 0.16])
            if np.linalg.norm(loc_to_dp(tgt)) < 0.04 or self.stage_step >= 30:
                self._set("LATCH")
            return arm_act_6d(loc_to_dp(tgt), obs, grip=-1.0, R_des_local=R_HUMAN_TOASTER, gain=16.0, base_mode=-1.0)

        # Human t=100%: push firmly forward to latch closed ([0.39, y, 0.48])
        tgt = np.array([lx + 0.24, ly + dy, lz + 0.22])
        if np.linalg.norm(loc_to_dp(tgt)) < 0.04 or self.stage_step >= 32:
            self.attempt += 1
            self._set("PRE")
        return arm_act_6d(loc_to_dp(tgt), obs, grip=-1.0, R_des_local=R_HUMAN_TOASTER, gain=16.0, base_mode=-1.0)


class TurnOnElectricKettleV4Skill:
    """Demo-learned TurnOnElectricKettle (108 demos, median 111 steps!):
    - Closed gripper pointed LEFT & DOWN (`R_HUMAN_KETTLE`, tool_z=[0.23, +0.83, -0.51]).
    - Approaches from RIGHT of kettle handle, reaches sideways into switch lever at z~0.29,
      and presses firmly DOWN to z=0.235!
    """

    def __init__(self, lang: str = ""):
        self.lang = lang
        self.stage = "INIT"
        self.stage_step = 0
        self.sw_loc: Optional[np.ndarray] = None
        self.attempt = 0

    def _set(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _detect_handle_loc(self, obs: Dict[str, Any]) -> np.ndarray:
        # Isolate the kettle right in front of the robot (y in [-0.22, +0.22], x in [0.18, 0.50])
        # so neighboring appliances at y < -0.25 never hijack the 5th-percentile Y!
        pl, _ = get_local_pointcloud(obs, x_lim=(0.18, 0.50), y_lim=(-0.22, 0.22), z_lim=(0.24, 0.54))
        if len(pl) >= 25:
            # Find the connected cluster closest to the robot's forward center (0.34, 0.0)
            from scipy.ndimage import label
            gx = np.clip(((pl[:, 0] - 0.18) / 0.02).astype(int), 0, 15)
            gy = np.clip(((pl[:, 1] + 0.22) / 0.02).astype(int), 0, 21)
            occ = np.zeros((16, 22), dtype=np.int32)
            occ[gx, gy] = 1
            lbl, n_c = label(occ)
            if n_c >= 1:
                best_c = None
                best_d = 9.9
                for cid in range(1, n_c + 1):
                    mask = lbl[gx, gy] == cid
                    if np.sum(mask) < 20:
                        continue
                    pts_c = pl[mask]
                    d_c = float(np.hypot(np.median(pts_c[:, 0]) - 0.34, np.median(pts_c[:, 1]) - 0.0))
                    if d_c < best_d:
                        best_d = d_c
                        best_c = pts_c
                if best_c is not None:
                    pl = best_c
            y_r = float(np.percentile(pl[:, 1], 5))
            h_pts = pl[pl[:, 1] <= y_r + 0.045]
            if len(h_pts) >= 8:
                return np.array([float(np.median(h_pts[:, 0])), y_r, 0.295])
        return np.array([0.32, -0.10, 0.295])

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        eef = obs["eef_pos"]
        bp = obs["base_pos"]
        R_b = quat_xyzw_to_rotmat(obs["base_quat"])
        self.stage_step += 1

        if self.stage == "INIT":
            self.sw_loc = self._detect_handle_loc(obs)
            self._set("RIGHT_PRE")

        assert self.sw_loc is not None
        sx, sy, sz = float(self.sw_loc[0]), float(self.sw_loc[1]), float(self.sw_loc[2])
        offsets = [(0.0, 0.0), (-0.025, 0.0), (0.025, 0.0), (0.0, -0.025), (0.0, 0.025)]
        dx, dy = offsets[self.attempt % len(offsets)]

        def loc_to_dp(p_loc: np.ndarray) -> np.ndarray:
            return R_b.T @ ((bp + R_b @ p_loc) - eef)

        # Human t=25%..50%: move to right side of handle loop at z~0.35
        if self.stage == "RIGHT_PRE":
            tgt = np.array([sx + dx, sy - 0.05 + dy, sz + 0.07])
            if np.linalg.norm(loc_to_dp(tgt)) < 0.03 or self.stage_step >= 26:
                self._set("REACH_IN")
            return arm_act_6d(loc_to_dp(tgt), obs, grip=1.0, R_des_local=R_HUMAN_KETTLE, gain=16.0, base_mode=-1.0)

        # Human t=75%: slip fingertip LEFT into the switch tab under handle
        if self.stage == "REACH_IN":
            tgt = np.array([sx + dx, sy + 0.02 + dy, sz + 0.005])
            if np.linalg.norm(loc_to_dp(tgt)) < 0.025 or self.stage_step >= 22:
                self._set("PRESS_DOWN")
            return arm_act_6d(loc_to_dp(tgt), obs, grip=1.0, R_des_local=R_HUMAN_KETTLE, gain=16.0, base_mode=-1.0)

        # Human t=100%: press straight DOWN to z=0.235!
        tgt = np.array([sx + dx, sy + 0.01 + dy, 0.230])
        if np.linalg.norm(loc_to_dp(tgt)) < 0.025 or self.stage_step >= 22:
            self.attempt += 1
            self._set("RIGHT_PRE")
        return arm_act_6d(loc_to_dp(tgt), obs, grip=1.0, R_des_local=R_HUMAN_KETTLE, gain=16.0, base_mode=-1.0)


class OpenCabinetV4Skill:
    """Demo-learned OpenCabinet (107 demos, stationary base, R_HUMAN_CABINET):
    - Pure RGB-D vertical handle detection at upper cabinet height z in [0.60, 1.15].
    - Grasp handle at z~0.83 with jaws opening horizontally -> pull back & swing open!
    """

    def __init__(self, lang: str = ""):
        self.lang = lang.lower()
        self.is_double = "doors" in self.lang
        self.stage = "INIT"
        self.stage_step = 0
        self.handles: List[Dict[str, Any]] = []
        self.h_idx = 0

    def _set(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _detect_handles_loc(self, obs: Dict[str, Any]) -> List[Dict[str, Any]]:
        cands = detect_vertical_handles(obs, x_lim=(0.20, 0.85), y_lim=(-0.45, 0.45), z_lim=(0.55, 1.25))
        if self.is_double and len(cands) >= 2:
            sel = [cands[0]]
            for c in cands[1:]:
                if abs(c["pos_loc"][1] - sel[0]["pos_loc"][1]) > 0.04:
                    sel.append(c)
                    break
            if len(sel) == 2:
                sel.sort(key=lambda c: c["pos_loc"][1])  # right (-Y) first, then left (+Y)
                sel[0]["hinge_dir"] = -1.0
                sel[1]["hinge_dir"] = 1.0
                return sel
        if cands:
            c = cands[0]
            c["hinge_dir"] = 1.0 if c["pos_loc"][1] < 0.0 else -1.0
            return [c]
        return [{"pos_loc": np.array([0.36, 0.0, 0.84]), "hinge_dir": 1.0}]

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        eef = obs["eef_pos"]
        bp = obs["base_pos"]
        R_b = quat_xyzw_to_rotmat(obs["base_quat"])
        self.stage_step += 1

        if self.stage == "INIT":
            self.handles = self._detect_handles_loc(obs)
            self.h_idx = 0
            self._set("PRE")

        h = self.handles[self.h_idx % len(self.handles)]
        hx, hy, hz = float(h["pos_loc"][0]), float(h["pos_loc"][1]), float(np.clip(h["pos_loc"][2], 0.72, 0.88))
        hd = float(h["hinge_dir"])

        def loc_to_dp(p_loc: np.ndarray) -> np.ndarray:
            return R_b.T @ ((bp + R_b @ p_loc) - eef)

        if self.stage == "PRE":
            tgt = np.array([max(hx - 0.14, 0.10), hy, hz])
            if np.linalg.norm(loc_to_dp(tgt)) < 0.035 or self.stage_step >= 30:
                self._set("APPROACH")
            return arm_act_6d(loc_to_dp(tgt), obs, grip=-1.0, R_des_local=R_HUMAN_CABINET, gain=16.0, base_mode=-1.0)

        if self.stage == "APPROACH":
            tgt = np.array([hx + 0.015, hy, hz])
            if np.linalg.norm(loc_to_dp(tgt)) < 0.025 or self.stage_step >= 26:
                self._set("GRASP")
            return arm_act_6d(loc_to_dp(tgt), obs, grip=-1.0, R_des_local=R_HUMAN_CABINET, gain=14.0, base_mode=-1.0)

        if self.stage == "GRASP":
            if self.stage_step >= 12:
                self._set("PULL")
            return arm_act_6d(loc_to_dp(np.array([hx + 0.015, hy, hz])), obs, grip=1.0, R_des_local=R_HUMAN_CABINET, gain=8.0, base_mode=-1.0)

        if self.stage == "PULL":
            tgt = np.array([max(hx - 0.28, 0.04), hy + hd * 0.28, hz - 0.02])
            if np.linalg.norm(loc_to_dp(tgt)) < 0.045 or self.stage_step >= 45:
                self._set("RELEASE")
            return arm_act_6d(loc_to_dp(tgt), obs, grip=1.0, R_des_local=R_HUMAN_CABINET, gain=16.0, base_mode=-1.0)

        # RELEASE & switch to 2nd door if double
        if self.stage_step >= 10:
            self.h_idx += 1
            self._set("PRE")
        return arm_act_6d(np.zeros(3), obs, grip=-1.0, R_des_local=R_HUMAN_CABINET, gain=4.0, base_mode=-1.0)


class OpenDrawerV4Skill:
    """Demo-learned OpenDrawer (102 demos, median 202 steps, stationary base, R_HUMAN_DRAWER):
    - Pure RGB-D horizontal drawer handle detection at lower cabinet height z in [-0.10, 0.22].
    - Approach handle, close gripper, pull straight back to x=-0.20!
    """

    def __init__(self, lang: str = ""):
        self.lang = lang
        self.stage = "INIT"
        self.stage_step = 0
        self.hdl_loc: Optional[np.ndarray] = None
        self.attempt = 0

    def _set(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _detect_drawer_handle_loc(self, obs: Dict[str, Any]) -> np.ndarray:
        pl, _ = get_local_pointcloud(obs, x_lim=(0.15, 0.72), y_lim=(-0.55, 0.40), z_lim=(-0.05, 0.22))
        if len(pl) >= 30:
            # Handle protrudes in front (-X) of the flat drawer face
            x_face = float(np.percentile(pl[:, 0], 55))
            prot = pl[pl[:, 0] < x_face - 0.015]
            if len(prot) >= 12:
                return np.array([
                    float(np.percentile(prot[:, 0], 20)),
                    float(np.median(prot[:, 1])),
                    float(np.clip(np.median(prot[:, 2]), 0.04, 0.16)),
                ])
        return np.array([0.28, -0.42, 0.08])

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        eef = obs["eef_pos"]
        bp = obs["base_pos"]
        R_b = quat_xyzw_to_rotmat(obs["base_quat"])
        self.stage_step += 1

        if self.stage == "INIT":
            self.hdl_loc = self._detect_drawer_handle_loc(obs)
            self._set("PRE")

        assert self.hdl_loc is not None
        hx, hy, hz = float(self.hdl_loc[0]), float(self.hdl_loc[1]), float(self.hdl_loc[2])
        dz = [0.0, -0.03, 0.03][self.attempt % 3]

        def loc_to_dp(p_loc: np.ndarray) -> np.ndarray:
            return R_b.T @ ((bp + R_b @ p_loc) - eef)

        if self.stage == "PRE":
            tgt = np.array([hx - 0.14, hy, hz + 0.06 + dz])
            if np.linalg.norm(loc_to_dp(tgt)) < 0.04 or self.stage_step >= 35:
                self._set("APPROACH")
            return arm_act_6d(loc_to_dp(tgt), obs, grip=-1.0, R_des_local=R_HUMAN_DRAWER, gain=16.0, base_mode=-1.0)

        if self.stage == "APPROACH":
            tgt = np.array([hx + 0.015, hy, hz + dz])
            if np.linalg.norm(loc_to_dp(tgt)) < 0.025 or self.stage_step >= 28:
                self._set("GRASP")
            return arm_act_6d(loc_to_dp(tgt), obs, grip=-1.0, R_des_local=R_HUMAN_DRAWER, gain=14.0, base_mode=-1.0)

        if self.stage == "GRASP":
            if self.stage_step >= 12:
                self._set("PULL")
            return arm_act_6d(loc_to_dp(np.array([hx + 0.015, hy, hz + dz])), obs, grip=1.0, R_des_local=R_HUMAN_DRAWER, gain=8.0, base_mode=-1.0)

        tgt = np.array([-0.22, hy, hz + dz])
        if np.linalg.norm(loc_to_dp(tgt)) < 0.045 or self.stage_step >= 50:
            self.attempt += 1
            self._set("PRE")
        return arm_act_6d(loc_to_dp(tgt), obs, grip=1.0, R_des_local=R_HUMAN_DRAWER, gain=16.0, base_mode=-1.0)


class Policy:
    """Router for Batch-2 demo-learned pure RGB-D skills."""

    def __init__(self, task_name: str = "", lang: str = ""):
        self.task_name = task_name
        self.lang = lang
        ll = lang.lower()
        if "toaster oven" in ll:
            self.skill: Any = CloseToasterOvenDoorV4Skill(lang)
        elif "kettle" in ll:
            self.skill = TurnOnElectricKettleV4Skill(lang)
        elif "cabinet" in ll:
            self.skill = OpenCabinetV4Skill(lang)
        elif "drawer" in ll:
            self.skill = OpenDrawerV4Skill(lang)
        else:
            self.skill = CloseToasterOvenDoorV4Skill(lang)

    @property
    def stage(self) -> str:
        return getattr(self.skill, "stage", "INIT")

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        return self.skill(obs, step)
