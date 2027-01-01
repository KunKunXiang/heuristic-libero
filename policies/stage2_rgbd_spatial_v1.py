"""Phase 2 Full LIBERO-Spatial Non-Privileged RGB-D Policy v1.

Experiment Mode: NON-PRIVILEGED (RGB + Depth + Robot Proprioception ONLY).
- Zero neural networks, zero runtime LLM calls, zero privileged object poses.
- Multi-height Z-slice RGB-D 3D black-bowl detector (covers tabletop, stove,
  cookie box, ramekin, open drawer, and wooden cabinet top).
- Pure classical RGB-D detection of plate, cookie box, and ramekin landmarks
  to resolve all 10 LIBERO-Spatial language instructions geometrically.
- 4-direction yaw-aware rim-pinch FSM with reachability scoring, fast
  collision-stall detection, and proprioceptive gripper-width grasp check.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import binary_closing, label

POLICY_META = {
    "version": "stage2_rgbd_spatial_v1",
    "mode": "rgbd_proprio_only",
    "description": "10-task multi-height RGB-D 3D detector + spatial language resolver + 4-dir rim-pinch FSM.",
    "params": {
        "rim_offset": 0.048,
        "hover_dz": 0.11,
        "grasp_dz": 0.036,
        "lift_clear_z": 0.14,
        "place_eef_dz": 0.068,
        "kp_pos": 12.0,
        "kp_rot": 2.8,
        "close_steps": 14,
        "release_steps": 8,
        "retreat_dz": 0.12,
        "stall_window": 9,
        "min_grasp_grip_width": 0.0045,
        "max_retries": 4,
    },
}

_T_W_C = np.array(
    [
        [0.0, 0.6283185, -0.777956, 0.658613],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -0.777956, -0.6283185, 1.61035],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
_Z_NEAR = 0.001 * 10.60981561453384
_Z_FAR = 50.0 * 10.60981561453384


def _quat_to_rotmat_xyzw(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _desired_topdown_rotmat(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ np.diag([1.0, -1.0, -1.0])


def _rotmat_error_axis_angle(R_cur: np.ndarray, R_des: np.ndarray) -> np.ndarray:
    R_err = R_des @ R_cur.T
    trace = np.clip((np.trace(R_err) - 1.0) * 0.5, -1.0, 1.0)
    angle = math.acos(trace)
    if angle < 1e-4:
        return np.zeros(3, dtype=np.float64)
    axis = np.array(
        [
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ],
        dtype=np.float64,
    )
    norm = np.linalg.norm(axis)
    return np.zeros(3, dtype=np.float64) if norm < 1e-6 else (angle / norm) * axis


def _backproject_agentview(obs: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    rgb = obs["agentview_image"][::-1].astype(np.float32)
    d_buf = obs["agentview_depth"][::-1, :, 0].astype(np.float64)
    H, W = rgb.shape[:2]

    fx = fy = 309.019 * (H / 256.0)
    cx, cy = W / 2.0, H / 2.0
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    z_c = _Z_NEAR / (1.0 - d_buf * (1.0 - _Z_NEAR / _Z_FAR))
    pts_c = np.stack([(uu - cx) / fx * z_c, (vv - cy) / fy * z_c, z_c], axis=-1)
    pts_w = pts_c @ _T_W_C[:3, :3].T + _T_W_C[:3, 3]
    return rgb, pts_w


def detect_scene_rgbd(obs: Dict[str, Any]) -> Dict[str, Any]:
    """Pure classical RGB-D 3D perception of plate, black bowls, cookie box, and ramekin."""
    rgb, pts_w = _backproject_agentview(obs)
    H, W = rgb.shape[:2]
    scale = (H / 256.0) ** 2

    in_ws = (
        (pts_w[:, :, 0] > -0.36)
        & (pts_w[:, :, 0] < 0.25)
        & (pts_w[:, :, 1] > -0.36)
        & (pts_w[:, :, 1] < 0.42)
        & (pts_w[:, :, 2] > 0.895)
        & (pts_w[:, :, 2] < 1.25)
    )
    # Exclude initial robot arm region
    not_arm = ~((pts_w[:, :, 0] < -0.14) & (pts_w[:, :, 1] < 0.10) & (pts_w[:, :, 2] > 1.01))

    rgb_max = rgb.max(axis=-1)
    rgb_min = rgb.min(axis=-1)
    sat = rgb_max - rgb_min

    # 1. White plate (largest bright low-sat cluster on tabletop)
    plate_mask = in_ws & (rgb_min > 155) & (sat < 26) & (pts_w[:, :, 2] < 0.935)
    lbl, n = label(plate_mask)
    plate_cands = []
    for c in range(1, n + 1):
        m = lbl == c
        cnt = int(m.sum())
        if cnt >= max(25, int(100 * scale)):
            p = pts_w[m]
            px = 0.5 * (np.percentile(p[:, 0], 5) + np.percentile(p[:, 0], 95))
            py = 0.5 * (np.percentile(p[:, 1], 5) + np.percentile(p[:, 1], 95))
            plate_cands.append((cnt, np.array([px, py, 0.902], dtype=np.float64)))
    plate_cands.sort(key=lambda x: x[0], reverse=True)
    plate_pos = plate_cands[0][1] if plate_cands else np.array([0.055, 0.20, 0.902], dtype=np.float64)

    # 2. Ramekin landmark (smaller bright porcelain cluster near y > 0.10, x < -0.10)
    ramekin_pos = np.array([-0.195, 0.195, 0.899], dtype=np.float64)
    ram_mask = (
        in_ws
        & (rgb_min > 140)
        & (sat < 35)
        & (pts_w[:, :, 0] < -0.10)
        & (pts_w[:, :, 1] > 0.10)
        & (pts_w[:, :, 2] > 0.905)
        & (pts_w[:, :, 2] < 0.955)
    )
    lbl, n = label(ram_mask)
    best_ram_cnt = 0
    for c in range(1, n + 1):
        m = lbl == c
        cnt = int(m.sum())
        if cnt > best_ram_cnt and cnt >= max(15, int(40 * scale)):
            p = pts_w[m]
            cand = np.array([float(np.median(p[:, 0])), float(np.median(p[:, 1])), 0.899], dtype=np.float64)
            if np.linalg.norm(cand[:2] - plate_pos[:2]) > 0.10:
                best_ram_cnt = cnt
                ramekin_pos = cand

    # 3. Cookie box landmark (colorful box near x in [-0.02, 0.16], y in [-0.05, 0.12])
    cookie_pos = np.array([0.068, 0.033, 0.909], dtype=np.float64)
    cook_mask = (
        in_ws
        & (sat > 35)
        & (pts_w[:, :, 0] > -0.02)
        & (pts_w[:, :, 0] < 0.18)
        & (pts_w[:, :, 1] > -0.06)
        & (pts_w[:, :, 1] < 0.14)
        & (pts_w[:, :, 2] > 0.905)
        & (pts_w[:, :, 2] < 0.945)
    )
    lbl, n = label(cook_mask)
    best_ck_cnt = 0
    for c in range(1, n + 1):
        m = lbl == c
        cnt = int(m.sum())
        if cnt > best_ck_cnt and cnt >= max(20, int(60 * scale)):
            p = pts_w[m]
            best_ck_cnt = cnt
            cookie_pos = np.array(
                [
                    0.5 * (np.percentile(p[:, 0], 5) + np.percentile(p[:, 0], 95)),
                    0.5 * (np.percentile(p[:, 1], 5) + np.percentile(p[:, 1], 95)),
                    0.909,
                ],
                dtype=np.float64,
            )

    # 4. Multi-height Z-slice black bowl detector
    # Per-slice (z_lo, z_hi, max_rgb, max_sat, use_closing) tuned to cut each supporting surface cleanly:
    # - tabletop: cut table shadows (z>=0.920) & keep rgb_max<105 so bowl doesn't merge with plate/ramekin
    # - stove/cookie/ramekin: cut black stove burner (z>=0.954)
    # - drawer: z in [1.092, 1.118] without closing avoids bridging to cabinet roof (1.126) or drawer walls
    # - cabinet top: cuts cabinet roof (z>=1.148)
    z_slices = [
        (0.920, 0.966, 105.0, 22.0, True),
        (0.954, 1.005, 130.0, 14.0, True),
        (1.092, 1.118, 130.0, 12.0, False),
        (1.148, 1.205, 130.0, 14.0, True),
    ]

    raw_bowls: List[Tuple[float, int, np.ndarray]] = []
    for z_lo, z_hi, max_rgb, max_sat, use_closing in z_slices:
        sl_mask = (
            in_ws
            & not_arm
            & (rgb_max < max_rgb)
            & (sat < max_sat)
            & (pts_w[:, :, 2] >= z_lo)
            & (pts_w[:, :, 2] <= z_hi)
        )
        proc_mask = binary_closing(sl_mask, structure=np.ones((3, 3))) if use_closing else sl_mask
        lbl, n = label(proc_mask)
        for c in range(1, n + 1):
            m = (lbl == c) & sl_mask
            cnt = int(m.sum())
            if cnt < max(35, int(110 * scale)):
                continue
            # True black bowls have genuinely dark pixels (rejects white ramekin shadow)
            if float(np.percentile(rgb_max[m], 25)) > 72.0:
                continue
            p = pts_w[m]
            dx = float(np.percentile(p[:, 0], 98) - np.percentile(p[:, 0], 2))
            dy = float(np.percentile(p[:, 1], 98) - np.percentile(p[:, 1], 2))
            z_top = float(np.percentile(p[:, 2], 95))
            if 0.050 < max(dx, dy) < 0.165 and min(dx, dy) > 0.038:
                bx = 0.5 * (np.percentile(p[:, 0], 2) + np.percentile(p[:, 0], 98))
                by = 0.5 * (np.percentile(p[:, 1], 2) + np.percentile(p[:, 1], 98))
                bz = z_top - 0.052
                pos = np.array([bx, by, bz], dtype=np.float64)
                if np.linalg.norm(pos[:2] - plate_pos[:2]) > 0.06:
                    raw_bowls.append((z_top, cnt, pos))

    # Deduplicate overlapping detections across adjacent Z slices (prefer higher z_top, then higher count)
    raw_bowls.sort(key=lambda x: (round(x[0], 2), x[1]), reverse=True)
    bowls: List[np.ndarray] = []
    for z_top, cnt, pos in raw_bowls:
        if all(np.linalg.norm(pos[:2] - b[:2]) > 0.06 for b in bowls):
            bowls.append(pos)

    return {
        "plate": plate_pos,
        "ramekin": ramekin_pos,
        "cookie": cookie_pos,
        "bowls": bowls,
    }


RIM_CANDIDATES: List[Tuple[float, float, float, str]] = [
    (0.0, 1.0, 0.0, "+Y"),
    (0.0, -1.0, 0.0, "-Y"),
    (1.0, 0.0, math.pi / 2.0, "+X"),
    (-1.0, 0.0, math.pi / 2.0, "-X"),
]


class Policy:
    def __init__(self, task_language: str = "", task_id: int = 0) -> None:
        self.task_language = task_language.lower()
        self.task_id = task_id
        self.p = POLICY_META["params"]

        self.stage = "PERCEIVE"
        self.stage_step = 0
        self.retries = 0
        self.cand_order: List[Tuple[float, float, float, str]] = list(RIM_CANDIDATES)
        self.cand_idx = 0

        self.bowl_pos = np.array([-0.06, 0.20, 0.898], dtype=np.float64)
        self.plate_pos = np.array([0.055, 0.20, 0.902], dtype=np.float64)
        self.obstacles: List[np.ndarray] = []
        self.safe_z = 1.13
        self.z_history: List[float] = []

    @property
    def cur_cand(self) -> Tuple[float, float, float, str]:
        return self.cand_order[self.cand_idx % len(self.cand_order)]

    def _select_target_bowl(self, scene: Dict[str, Any]) -> np.ndarray:
        bowls: List[np.ndarray] = list(scene["bowls"])
        if not bowls:
            return self.bowl_pos

        plate = scene["plate"]
        ramekin = scene["ramekin"]
        cookie = scene["cookie"]
        lang = self.task_language

        if "in the top drawer" in lang:
            # Bowl inside top drawer: z in [1.02, 1.09]
            in_drawer = [b for b in bowls if 1.02 < b[2] < 1.09]
            if in_drawer:
                return in_drawer[0]
            bowls.sort(key=lambda b: abs(b[2] - 1.063))
            return bowls[0]

        if "on the wooden cabinet" in lang:
            bowls.sort(key=lambda b: -float(b[2]))
            return bowls[0]

        if "on the stove" in lang:
            stove_ref = np.array([-0.25, -0.13])
            bowls.sort(key=lambda b: float(np.linalg.norm(b[:2] - stove_ref)))
            return bowls[0]

        if "on the cookie box" in lang:
            bowls.sort(key=lambda b: float(np.linalg.norm(b[:2] - cookie[:2])))
            return bowls[0]

        if "next to the cookie box" in lang:
            # Tabletop bowl (z < 0.912) closest to cookie box
            table_bowls = [b for b in bowls if b[2] < 0.915] or bowls
            table_bowls.sort(key=lambda b: float(np.linalg.norm(b[:2] - cookie[:2])))
            return table_bowls[0]

        if "on the ramekin" in lang:
            bowls.sort(key=lambda b: float(np.linalg.norm(b[:2] - ramekin[:2])))
            return bowls[0]

        if "next to the ramekin" in lang:
            table_bowls = [b for b in bowls if b[2] < 0.915] or bowls
            table_bowls.sort(key=lambda b: float(np.linalg.norm(b[:2] - ramekin[:2])))
            return table_bowls[0]

        if "from table center" in lang:
            center = np.array([-0.07, 0.02])
            table_bowls = [b for b in bowls if b[2] < 0.915] or bowls
            table_bowls.sort(key=lambda b: float(np.linalg.norm(b[:2] - center)))
            return table_bowls[0]

        # "between the plate and the ramekin" or "next to the plate"
        table_bowls = [b for b in bowls if b[2] < 0.915] or bowls
        table_bowls.sort(key=lambda b: float(np.linalg.norm(b[:2] - plate[:2])))
        return table_bowls[0]

    def _rank_candidates(self, bowl: np.ndarray, obstacles: List[np.ndarray]) -> List[Tuple[float, float, float, str]]:
        in_drawer_zone = (bowl[1] < -0.05) and (1.01 < bowl[2] < 1.11)
        near_cabinet_front = (bowl[1] < -0.02) and (bowl[2] <= 1.01)

        scored = []
        for cand in RIM_CANDIDATES:
            ux, uy, yaw, name = cand
            pt = bowl[:2] + self.p["rim_offset"] * np.array([ux, uy])
            min_d = 0.5
            for ob in obstacles:
                if abs(ob[2] - bowl[2]) < 0.08:
                    min_d = min(min_d, float(np.linalg.norm(pt - ob[:2])))
            score = min_d
            if yaw == 0.0:
                score += 0.02
            if pt[0] > 0.135:
                score -= 2.0 * (pt[0] - 0.135) + 0.15
            if in_drawer_zone:
                if name == "+X":
                    score += 0.55
                elif name == "-X":
                    score += 0.40
                else:
                    score -= 0.35
            if near_cabinet_front and name == "-Y":
                score -= 0.30
            scored.append((score, cand))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in scored]

    def _compute_action(
        self,
        eef_pos: np.ndarray,
        eef_quat: np.ndarray,
        target_pos: np.ndarray,
        target_yaw: float,
        grip_cmd: float,
        max_pos_cmd: float = 1.0,
    ) -> np.ndarray:
        pos_err = target_pos - eef_pos
        pos_cmd = np.clip(self.p["kp_pos"] * pos_err, -max_pos_cmd, max_pos_cmd)

        R_cur = _quat_to_rotmat_xyzw(eef_quat)
        R_des = _desired_topdown_rotmat(target_yaw)
        rot_err = _rotmat_error_axis_angle(R_cur, R_des)
        rot_cmd = np.clip(self.p["kp_rot"] * rot_err, -0.75, 0.75)

        return np.array(
            [pos_cmd[0], pos_cmd[1], pos_cmd[2], rot_cmd[0], rot_cmd[1], rot_cmd[2], grip_cmd],
            dtype=np.float64,
        )

    def _transition(self, new_stage: str) -> None:
        self.stage = new_stage
        self.stage_step = 0
        self.z_history = []

    def _next_candidate_recover(self) -> None:
        self.retries += 1
        self.cand_idx += 1
        self._transition("RECOVER")

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        eef_pos = obs["robot0_eef_pos"]
        eef_quat = obs["robot0_eef_quat"]
        grip_qpos = obs["robot0_gripper_qpos"]
        grip_width = float(abs(grip_qpos[0]) + abs(grip_qpos[1]))

        if self.stage == "PERCEIVE":
            scene = detect_scene_rgbd(obs)
            self.plate_pos = scene["plate"]
            self.bowl_pos = self._select_target_bowl(scene)
            self.obstacles = [scene["plate"], scene["ramekin"], scene["cookie"]] + [
                b for b in scene["bowls"] if np.linalg.norm(b[:2] - self.bowl_pos[:2]) > 0.05
            ]
            self.cand_order = self._rank_candidates(self.bowl_pos, self.obstacles)
            self.cand_idx = 0
            self.safe_z = max(float(self.bowl_pos[2]), float(self.plate_pos[2])) + self.p["lift_clear_z"]
            self.safe_z = max(self.safe_z, 1.13)
            self._transition("APPROACH_ABOVE")

        self.stage_step += 1
        ux, uy, yaw, _ = self.cur_cand
        rim_vec = np.array([ux * self.p["rim_offset"], uy * self.p["rim_offset"], 0.0])

        if self.stage == "APPROACH_ABOVE":
            target = self.bowl_pos + rim_vec + np.array([0.0, 0.0, self.p["hover_dz"]])
            target[2] = max(target[2], self.safe_z)
            R_cur = _quat_to_rotmat_xyzw(eef_quat)
            rot_err_norm = float(np.linalg.norm(_rotmat_error_axis_angle(R_cur, _desired_topdown_rotmat(yaw))))
            pos_ok = np.linalg.norm(eef_pos[:2] - target[:2]) < 0.015 and abs(eef_pos[2] - target[2]) < 0.025
            if (pos_ok and rot_err_norm < 0.15) or self.stage_step > 38:
                self._transition("DESCEND")
            return self._compute_action(eef_pos, eef_quat, target, yaw, grip_cmd=-1.0)

        if self.stage == "DESCEND":
            target_z = float(self.bowl_pos[2]) + self.p["grasp_dz"]
            target = np.array([self.bowl_pos[0] + rim_vec[0], self.bowl_pos[1] + rim_vec[1], target_z])
            self.z_history.append(float(eef_pos[2]))

            w = self.p["stall_window"]
            if (
                len(self.z_history) >= w
                and (self.z_history[-w] - self.z_history[-1]) < 0.004
                and (float(eef_pos[2]) - target_z) > 0.025
                and self.retries < self.p["max_retries"]
            ):
                self._next_candidate_recover()
                return self._compute_action(
                    eef_pos, eef_quat, np.array([eef_pos[0], eef_pos[1], self.safe_z]), yaw, grip_cmd=-1.0
                )

            if np.linalg.norm(eef_pos - target) < 0.012 or self.stage_step > 36:
                self._transition("CLOSE")
            return self._compute_action(eef_pos, eef_quat, target, yaw, grip_cmd=-1.0, max_pos_cmd=0.75)

        if self.stage == "CLOSE":
            target = np.array(
                [self.bowl_pos[0] + rim_vec[0], self.bowl_pos[1] + rim_vec[1], self.bowl_pos[2] + self.p["grasp_dz"]]
            )
            if self.stage_step >= self.p["close_steps"]:
                self._transition("LIFT")
            return self._compute_action(eef_pos, eef_quat, target, yaw, grip_cmd=1.0, max_pos_cmd=0.25)

        if self.stage == "LIFT":
            lift_z = max(self.safe_z, float(self.bowl_pos[2]) + self.p["lift_clear_z"])
            target = np.array([self.bowl_pos[0] + rim_vec[0], self.bowl_pos[1] + rim_vec[1], lift_z])
            if abs(eef_pos[2] - lift_z) < 0.02 or self.stage_step > 30:
                if grip_width < self.p["min_grasp_grip_width"] and self.retries < self.p["max_retries"]:
                    self._next_candidate_recover()
                else:
                    self._transition("TRANSPORT")
            return self._compute_action(eef_pos, eef_quat, target, yaw, grip_cmd=1.0, max_pos_cmd=0.85)

        if self.stage == "RECOVER":
            target = np.array([eef_pos[0], eef_pos[1], self.safe_z])
            if (abs(eef_pos[2] - self.safe_z) < 0.025 and self.stage_step >= 7) or self.stage_step >= 16:
                self._transition("APPROACH_ABOVE")
            return self._compute_action(eef_pos, eef_quat, target, yaw, grip_cmd=-1.0)

        if self.stage == "TRANSPORT":
            place_xy = self.plate_pos[:2] + rim_vec[:2]
            target = np.array([place_xy[0], place_xy[1], self.safe_z])
            if np.linalg.norm(eef_pos[:2] - target[:2]) < 0.015 or self.stage_step > 65:
                self._transition("LOWER_PLACE")
            return self._compute_action(eef_pos, eef_quat, target, yaw, grip_cmd=1.0, max_pos_cmd=0.95)

        if self.stage == "LOWER_PLACE":
            place_xy = self.plate_pos[:2] + rim_vec[:2]
            target = np.array([place_xy[0], place_xy[1], self.plate_pos[2] + self.p["place_eef_dz"]])
            speed = 0.9 if abs(eef_pos[2] - target[2]) > 0.05 else 0.45
            if np.linalg.norm(eef_pos - target) < 0.014 or self.stage_step > 85:
                self._transition("RELEASE")
            return self._compute_action(eef_pos, eef_quat, target, yaw, grip_cmd=1.0, max_pos_cmd=speed)

        if self.stage == "RELEASE":
            target = eef_pos.copy()
            if self.stage_step >= self.p["release_steps"]:
                self._transition("RETREAT")
            return self._compute_action(eef_pos, eef_quat, target, yaw, grip_cmd=-1.0, max_pos_cmd=0.15)

        target = np.array([eef_pos[0], eef_pos[1], self.plate_pos[2] + self.p["place_eef_dz"] + self.p["retreat_dz"]])
        return self._compute_action(eef_pos, eef_quat, target, yaw, grip_cmd=-1.0, max_pos_cmd=0.8)
