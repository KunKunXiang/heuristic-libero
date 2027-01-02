"""Pure-vision RGB-D Heuristic Learning policy v1 for SimplerEnv Google Robot MoveNear.

STRICT NON-PRIVILEGED MODE:
- Inputs: overhead_camera RGB + Depth + camera_param + robot proprioception + language instruction.
- ZERO privileged object poses, ZERO segmentation masks, ZERO neural networks, ZERO LLM calls.

Pipeline:
1. Parse "move <src> near <tgt>" from the language instruction.
2. Backproject overhead_camera RGB-D depth into world 3D point cloud.
3. Segment tabletop object clusters above the table plane (Z in [0.875, 1.12]).
4. Match <src> and <tgt> clusters using classical color (RGB/HSV) + 3D height/size descriptors.
5. Execute natural-pitch pick-and-place FSM (clear lift, place next to target without knocking it).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import label

POLICY_META = {
    "version": "google_movenear_rgbd_v1",
    "mode": "rgbd_proprio_only",
    "description": "Pure RGB-D tabletop object clustering + color/height matching + natural-pitch pick-and-move-near FSM.",
}


def _quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def _backproject_world(obs: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = obs["rgb"].astype(np.float32)
    depth = obs["depth"][:, :, 0].astype(np.float64)
    K = obs["camera_param"]["intrinsic_cv"]
    ext = obs["camera_param"]["extrinsic_cv"]
    H, W = depth.shape
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    pts_c = np.stack([(uu - cx) / fx * depth, (vv - cy) / fy * depth, depth], axis=-1)
    pts_w = (pts_c - ext[:3, 3]) @ ext[:3, :3]
    cam_pos_w = -ext[:3, :3].T @ ext[:3, 3]
    return rgb, pts_w, cam_pos_w


def _parse_instruction(text: str) -> Tuple[str, str]:
    t = text.strip().lower()
    m = re.match(r"move\s+(?:the\s+)?(.+?)\s+near\s+(?:the\s+)?(.+)", t)
    if not m:
        return "", ""
    return m.group(1).strip(), m.group(2).strip()


def _object_color_mask(name: str, R: np.ndarray, G: np.ndarray, B: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Simple classical RGB + height masks for each MoveNear tabletop object class."""
    n = name.lower()
    lum = (R + G + B) / 3.0
    if "coke" in n:
        return (R > 105) & ((R - G) > 50) & ((R - B) > 50)
    if "apple" in n:
        return (R > 95) & ((R - G) > 35) & ((R - B) > 30) & (Z < 0.96)
    if "orange" in n:
        return (R > 130) & (G > 55) & (G < 180) & ((R - B) > 65) & ((R - G) > 25)
    if "7up" in n:
        return (G > 85) & ((G - R) > 22) & ((G - B) > 12)
    if "sponge" in n:
        return (R > 125) & (G > 110) & ((R - B) > 45) & ((G - B) > 35) & (Z < 0.94)
    if "blue" in n and "bottle" in n:
        return (B > 95) & ((B - R) > 25) & (lum > 55)
    if "pepsi" in n:
        return (B > 75) & ((B - G) > 10) & ((B - R) > 5)
    if "redbull" in n or "red bull" in n:
        # Silver/blue tall thin can
        return (lum > 95) & (B >= R - 5) & (np.abs(R - G) < 35)
    return (R > 0)


def _detect_object_pose(
    rgb: np.ndarray,
    pts_w: np.ndarray,
    cam_pos_w: np.ndarray,
    name: str,
    exclude_xy: Optional[np.ndarray] = None,
    exclude_r: float = 0.08,
) -> Optional[Tuple[np.ndarray, float]]:
    """Return (center_world, z_top) for the named object purely from RGB-D."""
    R, G, B = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    X, Y, Z = pts_w[:, :, 0], pts_w[:, :, 1], pts_w[:, :, 2]
    # Tabletop workspace bounds (excludes robot base/arm at X > 0.05)
    ws = (X > -0.58) & (X < 0.02) & (Y > -0.35) & (Y < 0.65) & (Z > 0.875) & (Z < 1.12)
    if exclude_xy is not None:
        dist2 = (X - exclude_xy[0]) ** 2 + (Y - exclude_xy[1]) ** 2
        ws = ws & (dist2 > exclude_r ** 2)

    mask = ws & _object_color_mask(name, R, G, B, Z)
    labeled, n = label(mask)
    if n == 0:
        return None
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    best = int(np.argmax(counts))
    if counts[best] < 60:
        return None
    pts = pts_w[labeled == best]

    lo = np.percentile(pts, 5, axis=0)
    hi = np.percentile(pts, 95, axis=0)
    center = 0.5 * (lo + hi)
    z_top = float(np.percentile(pts[:, 2], 95))

    # Compensate overhead camera front-surface viewing bias
    ray_xy = center[:2] - cam_pos_w[:2]
    rn = float(np.linalg.norm(ray_xy))
    if rn > 1e-4:
        center[:2] = center[:2] + (ray_xy / rn) * 0.015

    # Estimate comfortable grasp height from visible top height
    height = max(z_top - 0.87, 0.04)
    center[2] = float(np.clip(0.87 + 0.55 * height, 0.905, 0.985))
    return center, z_top


class Policy:
    def __init__(self, task_language: str = ""):
        self.task_language = task_language
        self.src_name, self.tgt_name = _parse_instruction(task_language)
        self.stage = "APPROACH"
        self.stage_step = 0
        self.src_pos: Optional[np.ndarray] = None
        self.tgt_pos: Optional[np.ndarray] = None
        self.place_pos: Optional[np.ndarray] = None
        self.src_top: float = 0.98

    def _set_stage(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _move(
        self,
        tcp_pos: np.ndarray,
        R_base: np.ndarray,
        target: np.ndarray,
        grip: float,
        max_pos: float = 0.085,
    ) -> np.ndarray:
        dp_w = target - tcp_pos
        dp_b = R_base.T @ dp_w
        pos_cmd = np.clip(1.25 * dp_b, -max_pos, max_pos)
        return np.array([pos_cmd[0], pos_cmd[1], pos_cmd[2], 0.0, 0.0, 0.0, grip], dtype=np.float32)

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        tcp = obs["tcp_pose"][:3]
        R_base = _quat_wxyz_to_rotmat(obs["base_pose"][3:])

        if step == 0 or self.src_pos is None or self.tgt_pos is None:
            rgb, pts_w, cam_pos_w = _backproject_world(obs)
            s_det = _detect_object_pose(rgb, pts_w, cam_pos_w, self.src_name)
            if s_det is not None:
                self.src_pos, self.src_top = s_det
            else:
                self.src_pos = np.array([-0.25, 0.20, 0.94], dtype=np.float64)
                self.src_top = 0.98

            t_det = _detect_object_pose(
                rgb, pts_w, cam_pos_w, self.tgt_name, exclude_xy=self.src_pos[:2], exclude_r=0.075
            )
            if t_det is not None:
                self.tgt_pos, _ = t_det
            else:
                self.tgt_pos = np.array([-0.25, 0.05, 0.94], dtype=np.float64)

            # Place 0.11 m away from target toward source so we never knock target over
            v = self.src_pos[:2] - self.tgt_pos[:2]
            vn = float(np.linalg.norm(v))
            offset_dir = (v / vn) if vn > 1e-3 else np.array([0.0, 1.0], dtype=np.float64)
            px, py = self.tgt_pos[0] + offset_dir[0] * 0.105, self.tgt_pos[1] + offset_dir[1] * 0.105
            self.place_pos = np.array([px, py, self.src_pos[2] + 0.03], dtype=np.float64)

        self.stage_step += 1
        grasp_z = float(self.src_pos[2])
        hover_z = grasp_z + 0.12
        carry_z = max(self.src_top + 0.09, grasp_z + 0.14, 1.06)

        if self.stage == "APPROACH":
            tgt = np.array([self.src_pos[0], self.src_pos[1], hover_z])
            if (np.linalg.norm(tcp[:2] - tgt[:2]) < 0.025 and abs(tcp[2] - tgt[2]) < 0.045) or self.stage_step >= 18:
                self._set_stage("DESCEND")
            return self._move(tcp, R_base, tgt, grip=-1.0, max_pos=0.10)

        if self.stage == "DESCEND":
            tgt = np.array([self.src_pos[0], self.src_pos[1], grasp_z])
            if np.linalg.norm(tcp - tgt) < 0.020 or self.stage_step >= 14:
                self._set_stage("CLOSE")
            return self._move(tcp, R_base, tgt, grip=-1.0, max_pos=0.07)

        if self.stage == "CLOSE":
            tgt = np.array([self.src_pos[0], self.src_pos[1], grasp_z])
            if self.stage_step >= 9:
                self._set_stage("LIFT")
            return self._move(tcp, R_base, tgt, grip=1.0, max_pos=0.02)

        if self.stage == "LIFT":
            tgt = np.array([self.src_pos[0], self.src_pos[1], carry_z])
            if abs(tcp[2] - tgt[2]) < 0.04 or self.stage_step >= 10:
                self._set_stage("TRANSPORT")
            return self._move(tcp, R_base, tgt, grip=1.0, max_pos=0.085)

        if self.stage == "TRANSPORT":
            assert self.place_pos is not None
            tgt = np.array([self.place_pos[0], self.place_pos[1], carry_z])
            if np.linalg.norm(tcp[:2] - tgt[:2]) < 0.03 or self.stage_step >= 16:
                self._set_stage("LOWER")
            return self._move(tcp, R_base, tgt, grip=1.0, max_pos=0.095)

        if self.stage == "LOWER":
            assert self.place_pos is not None
            if np.linalg.norm(tcp - self.place_pos) < 0.025 or self.stage_step >= 10:
                self._set_stage("OPEN")
            return self._move(tcp, R_base, self.place_pos, grip=1.0, max_pos=0.065)

        # OPEN & RETRACT
        assert self.place_pos is not None
        tgt = np.array([self.place_pos[0], self.place_pos[1], carry_z])
        return self._move(tcp, R_base, tgt, grip=-1.0, max_pos=0.06)
