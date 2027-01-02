"""Shared pure RGB-D perception and PandaOmron 12-DOF control primitives.

STRICT ZERO-PRIVILEGED MODE:
- Uses ONLY calibrated RGB-D cameras (`robot0_agentview_left`, `robot0_agentview_right`,
  `robot0_eye_in_hand`, optionally `robot0_agentview_center`) + robot proprioception.
- Zero object coordinates, zero fixture coordinates, zero segmentation masks.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import label


def quat_xyzw_to_rotmat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def backproject_world(cam: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    rgb = cam["rgb"].astype(np.float32)
    d = cam["depth"].astype(np.float64)
    K = cam["K"]
    c2w = cam["cam2world"]
    H, W = d.shape
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    pts_c = np.stack([(uu - K[0, 2]) / K[0, 0] * d, (vv - K[1, 2]) / K[1, 1] * d, d], axis=-1)
    pts_w = pts_c @ c2w[:3, :3].T + c2w[:3, 3]
    return rgb, pts_w


def get_local_pointcloud(
    obs: Dict[str, Any],
    x_lim: Tuple[float, float] = (0.15, 1.35),
    y_lim: Tuple[float, float] = (-0.90, 0.90),
    z_lim: Tuple[float, float] = (-0.40, 1.35),
    cam_names: Tuple[str, ...] = ("robot0_agentview_left", "robot0_agentview_right", "robot0_agentview_center"),
    min_eef_dist: float = 0.16,
    return_rgb: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Backproject agentview cameras into robot base local frame, filtering out the robot's own arm."""
    cams = obs["cameras"]
    base_pos = obs["base_pos"]
    R_base = quat_xyzw_to_rotmat(obs["base_quat"])
    eef_loc = R_base.T @ (obs["eef_pos"] - base_pos)

    pts_list: List[np.ndarray] = []
    rgb_list: List[np.ndarray] = []
    for cn in cam_names:
        if cn not in cams:
            continue
        rgb, pts_w = backproject_world(cams[cn])
        pf = pts_w.reshape(-1, 3)
        pl = (pf - base_pos) @ R_base
        m = (
            (pl[:, 0] > x_lim[0]) & (pl[:, 0] < x_lim[1])
            & (pl[:, 1] > y_lim[0]) & (pl[:, 1] < y_lim[1])
            & (pl[:, 2] > z_lim[0]) & (pl[:, 2] < z_lim[1])
        )
        if min_eef_dist > 0.0:
            m &= np.linalg.norm(pl - eef_loc, axis=-1) > min_eef_dist
        if np.any(m):
            pts_list.append(pl[m])
            if return_rgb:
                rgb_list.append(rgb.reshape(-1, 3)[m])

    if not pts_list:
        empty = np.zeros((0, 3), dtype=np.float64)
        return (empty, empty) if return_rgb else (empty, None)
    pl_all = np.vstack(pts_list)
    if return_rgb:
        return pl_all, np.vstack(rgb_list)
    return pl_all, None


def arm_act(
    dp_local: np.ndarray,
    obs: Dict[str, Any],
    grip: float,
    torso: float = 0.0,
    gain: float = 16.0,
    base_vx: float = 0.0,
    base_vy: float = 0.0,
    base_wz: float = 0.0,
    base_mode: float = -1.0,
    z_des_local: Optional[np.ndarray] = None,
) -> np.ndarray:
    """12-DOF PandaOmron HybridMobileBase action helper.

    Action map:
      act[0:3]  = arm delta pos in base frame
      act[3:6]  = arm delta rot in base frame
      act[6]    = torso (-1=down, 0=neutral, +1=up)
      act[7:10] = base vel (vx, vy, wz)
      act[10]   = right_gripper (-1=open, +1=close)
      act[11]   = base_mode (-1=arm only, +1=arm + base)
    """
    R_base = quat_xyzw_to_rotmat(obs["base_quat"])
    R_eef = quat_xyzw_to_rotmat(obs["eef_quat"])
    z_cur = R_base.T @ R_eef[:, 2]
    z_des = np.array([1.0, 0.0, 0.0], dtype=np.float64) if z_des_local is None else z_des_local
    z_des = z_des / max(np.linalg.norm(z_des), 1e-8)
    rot_err = np.cross(z_cur, z_des)

    act = np.zeros(12, dtype=np.float32)
    act[0:3] = np.clip(gain * dp_local, -1.0, 1.0)
    act[3:6] = np.clip(4.0 * rot_err, -1.0, 1.0)
    act[6] = torso
    act[7] = base_vx
    act[8] = base_vy
    act[9] = base_wz
    act[10] = grip
    act[11] = base_mode
    return act


def arm_act_6d(
    dp_local: np.ndarray,
    obs: Dict[str, Any],
    grip: float,
    R_des_local: np.ndarray,
    torso: float = 0.0,
    gain: float = 16.0,
    base_vx: float = 0.0,
    base_vy: float = 0.0,
    base_wz: float = 0.0,
    base_mode: float = -1.0,
) -> np.ndarray:
    """12-DOF PandaOmron action helper with full 3D orientation target R_des_local."""
    R_base = quat_xyzw_to_rotmat(obs["base_quat"])
    R_e = R_base.T @ quat_xyzw_to_rotmat(obs["eef_quat"])
    R_err = R_des_local @ R_e.T
    rot_err = 0.5 * np.array(
        [R_err[2, 1] - R_err[1, 2], R_err[0, 2] - R_err[2, 0], R_err[1, 0] - R_err[0, 1]],
        dtype=np.float64,
    )
    act = np.zeros(12, dtype=np.float32)
    act[0:3] = np.clip(gain * dp_local, -1.0, 1.0)
    act[3:6] = np.clip(4.0 * rot_err, -1.0, 1.0)
    act[6] = torso
    act[7] = base_vx
    act[8] = base_vy
    act[9] = base_wz
    act[10] = grip
    act[11] = base_mode
    return act


def detect_vertical_handles(
    obs: Dict[str, Any],
    x_lim: Tuple[float, float] = (0.30, 1.20),
    y_lim: Tuple[float, float] = (-0.55, 0.55),
    z_lim: Tuple[float, float] = (0.25, 1.30),
) -> List[Dict[str, Any]]:
    """Pure 3D geometry detector returning ALL protruding vertical bar handles sorted by score."""
    pl, _ = get_local_pointcloud(obs, x_lim=x_lim, y_lim=y_lim, z_lim=z_lim)
    if len(pl) < 50:
        return []

    y0, y1, dy = y_lim[0], y_lim[1], 0.01
    z0, z1, dz = z_lim[0], z_lim[1], 0.01
    ny = int(round((y1 - y0) / dy))
    nz = int(round((z1 - z0) / dz))
    grid = np.full((nz, ny), 9.9, dtype=np.float64)
    yi = np.clip(((pl[:, 1] - y0) / dy).astype(int), 0, ny - 1)
    zi = np.clip(((pl[:, 2] - z0) / dz).astype(int), 0, nz - 1)
    np.minimum.at(grid, (zi, yi), pl[:, 0])

    protrude = np.zeros((nz, ny), dtype=bool)
    for r in range(nz):
        row = grid[r]
        vc = row < 2.0
        if np.sum(vc) < 15:
            continue
        xp = float(np.median(row[vc]))
        protrude[r] = (row < xp - 0.014) & (row > xp - 0.090)

    base_pos = obs["base_pos"]
    R_base = quat_xyzw_to_rotmat(obs["base_quat"])
    lab, n = label(protrude)
    cands: List[Dict[str, Any]] = []
    for cid in range(1, n + 1):
        zs, ys = np.where(lab == cid)
        if len(zs) < 10:
            continue
        z_span = (zs.max() - zs.min() + 1) * dz
        y_span = (ys.max() - ys.min() + 1) * dy
        if z_span < 0.07 or y_span > 0.11:
            continue
        y_med = y0 + (float(np.median(ys)) + 0.5) * dy
        z_med = z0 + (float(np.median(zs)) + 0.5) * dz
        x_med = float(np.median(grid[zs, ys]))

        # Check flat door plane on LEFT (+Y) and RIGHT (-Y) to infer hinge side
        yl0, yl1 = max(0, int((y_med + 0.04 - y0) / dy)), min(ny, int((y_med + 0.22 - y0) / dy))
        yr0, yr1 = max(0, int((y_med - 0.22 - y0) / dy)), min(ny, int((y_med - 0.04 - y0) / dy))
        left_patch = grid[zs.min() : zs.max() + 1, yl0:yl1]
        right_patch = grid[zs.min() : zs.max() + 1, yr0:yr1]
        lv = left_patch[left_patch < 2.0]
        rv = right_patch[right_patch < 2.0]
        gap_l = float(np.median(lv)) - x_med if len(lv) >= 15 else -1.0
        gap_r = float(np.median(rv)) - x_med if len(rv) >= 15 else -1.0
        best_gap = max(gap_l, gap_r)
        if best_gap < 0.012 or best_gap > 0.090:
            continue
        z_use = z0 + (float(np.percentile(zs, 85)) + 0.5) * dz if z_med > 0.78 else z_med
        pt_loc = np.array([x_med, y_med, z_use], dtype=np.float64)
        score = (z_span / max(y_span, 0.02)) * len(zs)
        cands.append(
            {
                "pos_w": base_pos + R_base @ pt_loc,
                "pos_loc": pt_loc,
                "score": float(score),
                "gap_left": gap_l,
                "gap_right": gap_r,
            }
        )
    cands.sort(key=lambda c: c["score"], reverse=True)
    return cands
