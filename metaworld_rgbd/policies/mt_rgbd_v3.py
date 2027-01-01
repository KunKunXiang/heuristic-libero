"""Pure-vision RGB-D Heuristic Learning policy v1 for Meta-World MT10.

STRICT REAL-WORLD NON-PRIVILEGED MODE:
- Inputs: MuJoCo RGB + metric Depth + camera intrinsics/extrinsics (`topview`, `corner3`)
  + robot TCP/gripper proprioception (`tcp_pos`, `grip_open`) + `env_name`.
- ZERO object coordinates (`obs[4:7]` completely stripped by harness).
- ZERO goal coordinates (`obs[36:39]` completely stripped by harness).
- ZERO segmentation masks, ZERO neural networks, ZERO LLM calls.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import label

POLICY_META = {
    "version": "mt_rgbd_v3",
    "mode": "pure_rgbd_strip_privileged",
    "description": "Pure MuJoCo RGB-D point-cloud color/geometry detector with closed-loop manipulation FSMs.",
}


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


def _largest_cluster_pos(
    pts_w: np.ndarray,
    mask: np.ndarray,
    min_px: int = 8,
    stat: str = "median",
) -> Optional[np.ndarray]:
    lab, n = label(mask)
    if n == 0:
        return None
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    best = int(np.argmax(counts))
    if counts[best] < min_px:
        return None
    pts = pts_w[lab == best]
    if stat == "center":
        return 0.5 * (np.percentile(pts, 5, axis=0) + np.percentile(pts, 95, axis=0))
    if stat == "front_mid":
        # Closest (smallest Y) face of a front-facing object (e.g. drawer front/handle)
        y_front = float(np.percentile(pts[:, 1], 10))
        front = pts[pts[:, 1] <= y_front + 0.025]
        return np.median(front, axis=0) if len(front) >= 5 else np.median(pts, axis=0)
    return np.median(pts, axis=0)


def _p_ctrl(cur: np.ndarray, tgt: np.ndarray, gain: float = 12.0, grip: float = -1.0) -> np.ndarray:
    v = np.clip(gain * (tgt - cur), -1.0, 1.0)
    return np.array([v[0], v[1], v[2], grip], dtype=np.float32)


def _ws(pts_w: np.ndarray, z_lo: float = 0.005, z_hi: float = 0.36) -> np.ndarray:
    X, Y, Z = pts_w[:, :, 0], pts_w[:, :, 1], pts_w[:, :, 2]
    return (X > -0.42) & (X < 0.42) & (Y > 0.38) & (Y < 1.02) & (Z > z_lo) & (Z < z_hi)


class Policy:
    def __init__(self, env_name: str = ""):
        self.env_name = env_name
        self.stage = "INIT"
        self.stage_step = 0
        self.obj_pos: Optional[np.ndarray] = None
        self.goal_pos: Optional[np.ndarray] = None

    def _set_stage(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _detect(self, obs: Dict[str, Any]) -> None:
        en = self.env_name
        cams = obs["cameras"]
        c_top = cams.get("topview", next(iter(cams.values())))
        c_c3 = cams.get("corner3", c_top)

        rgb_t, pts_t = _backproject_world(c_top)
        rgb_3, pts_3 = _backproject_world(c_c3)
        Rt, Gt, Bt = rgb_t[:, :, 0], rgb_t[:, :, 1], rgb_t[:, :, 2]
        R3, G3, B3 = rgb_3[:, :, 0], rgb_3[:, :, 1], rgb_3[:, :, 2]
        ws_t = _ws(pts_t)
        ws_3 = _ws(pts_3)

        if en == "reach-v3":
            red_t = ws_t & (Rt > 150) & (Rt - Gt > 80) & (Rt - Bt > 80)
            p = _largest_cluster_pos(pts_t, red_t, min_px=10)
            if p is None:
                red_3 = ws_3 & (R3 > 150) & (R3 - G3 > 80) & (R3 - B3 > 80)
                p = _largest_cluster_pos(pts_3, red_3, min_px=10)
            if p is not None:
                self.goal_pos = p

        elif en == "push-v3":
            # Dark-red puck + bright-green goal marker
            puck = ws_3 & (R3 > 60) & (R3 < 170) & (G3 < 45) & (B3 < 45) & (R3 - G3 > 45) & (pts_3[:, :, 2] < 0.12)
            grn = ws_3 & (G3 > 150) & (G3 - R3 > 80) & (G3 - B3 > 80)
            p = _largest_cluster_pos(pts_3, puck, min_px=10, stat="center")
            g = _largest_cluster_pos(pts_3, grn, min_px=8, stat="median")
            if p is not None:
                self.obj_pos = p
            if g is not None:
                self.goal_pos = g

        elif en == "pick-place-v3":
            puck = ws_3 & (R3 > 60) & (R3 < 170) & (G3 < 45) & (B3 < 45) & (R3 - G3 > 45) & (pts_3[:, :, 2] < 0.12)
            blu = ws_3 & (B3 > 140) & (B3 - R3 > 80) & (B3 - G3 > 80)
            p = _largest_cluster_pos(pts_3, puck, min_px=10, stat="center")
            g = _largest_cluster_pos(pts_3, blu, min_px=8, stat="median")
            if p is not None:
                self.obj_pos = p
            if g is not None:
                self.goal_pos = g

        elif en == "button-press-topdown-v3":
            # Bright red button top seen from topview
            btn_top = ws_t & (Rt > 150) & (Rt - Gt > 80) & (Rt - Bt > 80) & (pts_t[:, :, 2] > 0.25)
            p = _largest_cluster_pos(pts_t, btn_top, min_px=10, stat="center")
            if p is None:
                btn = ws_t & (Rt > 180) & (Gt > 100) & (Bt < 60) & (pts_t[:, :, 2] > 0.10)
                p = _largest_cluster_pos(pts_t, btn, min_px=50, stat="center")
            if p is not None:
                self.obj_pos = p

        elif en in ("drawer-open-v3", "drawer-close-v3"):
            drw = ws_3 & (G3 > 120) & (G3 - R3 > 30) & (G3 - B3 > 30) & (R3 > 60)
            front = _largest_cluster_pos(pts_3, drw, min_px=200, stat="front_mid")
            if front is not None:
                if en == "drawer-open-v3":
                    h_mask = (
                        ws_3
                        & (pts_3[:, :, 1] < front[1] + 0.01)
                        & (pts_3[:, :, 1] > front[1] - 0.12)
                        & (np.abs(pts_3[:, :, 0] - front[0]) < 0.10)
                        & (pts_3[:, :, 2] < 0.18)
                        & (pts_3[:, :, 2] > 0.04)
                        & (G3 - R3 < 20)
                    )
                    h_pts = pts_3[h_mask]
                    self.obj_pos = np.median(h_pts, axis=0) if len(h_pts) >= 15 else front
                else:
                    self.obj_pos = front
            grn_goal = ws_3 & (G3 > 160) & (G3 - R3 > 100) & (G3 - B3 > 100)
            g = _largest_cluster_pos(pts_3, grn_goal, min_px=8, stat="median")
            if g is not None:
                self.goal_pos = g

        elif en == "door-open-v3":
            grn_goal = ws_3 & (G3 > 160) & (G3 - R3 > 100) & (G3 - B3 > 100)
            g = _largest_cluster_pos(pts_3, grn_goal, min_px=8, stat="median")
            if g is not None:
                self.goal_pos = g

        elif en == "peg-insert-side-v3":
            peg = ws_3 & (G3 > 160) & (G3 - R3 > 60) & (G3 - B3 > 60) & (pts_3[:, :, 2] < 0.12)
            box = ws_3 & (R3 > 85) & (R3 < 160) & (R3 - G3 > 30) & (R3 - B3 > 40) & (pts_3[:, :, 2] < 0.18)
            p = _largest_cluster_pos(pts_3, peg, min_px=30, stat="center")
            g = _largest_cluster_pos(pts_3, box, min_px=60, stat="center")
            if p is not None:
                self.obj_pos = p
            if g is not None:
                self.goal_pos = g

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        tcp = obs["tcp_pos"]
        grip_open = float(obs["grip_open"])
        en = self.env_name
        self.stage_step += 1

        if step == 0:
            self._detect(obs)

        # 1. Reach (pure RGB-D target sphere)
        if en == "reach-v3":
            self.stage = "REACH"
            tgt = self.goal_pos if self.goal_pos is not None else tcp
            return _p_ctrl(tcp, tgt, gain=15.0, grip=-1.0)

        # 2. Push (pure RGB-D puck + green goal)
        if en == "push-v3":
            if self.obj_pos is None or self.goal_pos is None:
                return _p_ctrl(tcp, tcp, gain=1.0, grip=1.0)
            obj, goal = self.obj_pos, self.goal_pos
            pdir = goal[:2] - obj[:2]
            dn = float(np.linalg.norm(pdir))
            pdir = (pdir / dn) if dn > 1e-4 else np.array([0.0, 1.0])
            behind = np.array([obj[0] - pdir[0] * 0.055, obj[1] - pdir[1] * 0.055, 0.025])
            if self.stage == "INIT":
                self._set_stage("APPROACH")
            if self.stage == "APPROACH":
                tgt = behind + np.array([0.0, 0.0, 0.06])
                if np.linalg.norm(tcp[:2] - tgt[:2]) < 0.015 or self.stage_step > 60:
                    self._set_stage("LOWER")
                return _p_ctrl(tcp, tgt, gain=10.0, grip=1.0)
            if self.stage == "LOWER":
                if np.linalg.norm(tcp - behind) < 0.012 or self.stage_step > 45:
                    self._set_stage("PUSH")
                return _p_ctrl(tcp, behind, gain=10.0, grip=1.0)
            return _p_ctrl(tcp, np.array([goal[0], goal[1], 0.025]), gain=8.0, grip=1.0)

        # 3. Pick-Place (pure RGB-D puck + blue goal)
        if en == "pick-place-v3":
            if self.obj_pos is None or self.goal_pos is None:
                return _p_ctrl(tcp, tcp, gain=1.0, grip=-1.0)
            obj, goal = self.obj_pos, self.goal_pos
            if self.stage == "INIT":
                self._set_stage("APPROACH")
            if self.stage == "APPROACH":
                tgt = np.array([obj[0], obj[1], 0.14])
                if np.linalg.norm(tcp[:2] - tgt[:2]) < 0.014 and abs(tcp[2] - tgt[2]) < 0.025:
                    self._set_stage("DESCEND")
                return _p_ctrl(tcp, tgt, gain=12.0, grip=-1.0)
            if self.stage == "DESCEND":
                tgt = np.array([obj[0], obj[1], max(obj[2] - 0.018, 0.018)])
                if np.linalg.norm(tcp - tgt) < 0.012 or self.stage_step > 45:
                    self._set_stage("CLOSE")
                return _p_ctrl(tcp, tgt, gain=10.0, grip=-1.0)
            if self.stage == "CLOSE":
                tgt = np.array([obj[0], obj[1], max(obj[2] - 0.018, 0.018)])
                if self.stage_step >= 18:
                    self._set_stage("MOVE")
                return _p_ctrl(tcp, tgt, gain=6.0, grip=1.0)
            if self.stage == "MOVE":
                if grip_open > 0.72 and self.stage_step > 12:
                    self._detect(obs)
                    self._set_stage("APPROACH")
                return _p_ctrl(tcp, goal, gain=8.0, grip=1.0)

        # 4. Button Press Topdown (pure RGB-D yellow/red button)
        if en == "button-press-topdown-v3":
            if self.obj_pos is None:
                return _p_ctrl(tcp, tcp, gain=1.0, grip=1.0)
            obj = self.obj_pos
            if self.stage == "INIT":
                self._set_stage("ABOVE")
            if self.stage == "ABOVE":
                tgt = np.array([obj[0], obj[1], max(float(obj[2]) + 0.06, 0.36)])
                if np.linalg.norm(tcp[:2] - tgt[:2]) < 0.015 and abs(tcp[2] - tgt[2]) < 0.03:
                    self._set_stage("PRESS")
                return _p_ctrl(tcp, tgt, gain=12.0, grip=1.0)
            return _p_ctrl(tcp, np.array([obj[0], obj[1], 0.14]), gain=10.0, grip=1.0)

        # 5. Drawer Open (pure RGB-D green cabinet front face -> pull toward -Y)
        if en == "drawer-open-v3":
            if self.obj_pos is None:
                return _p_ctrl(tcp, tcp, gain=1.0, grip=-1.0)
            hpos = self.obj_pos
            hz = float(np.clip(hpos[2] - 0.038, 0.045, 0.075))
            if self.stage == "INIT":
                self._set_stage("APPROACH")
            if self.stage == "APPROACH":
                tgt = np.array([hpos[0], hpos[1] - 0.08, hz + 0.015])
                if np.linalg.norm(tcp - tgt) < 0.020 or self.stage_step > 50:
                    self._set_stage("SEAT")
                return _p_ctrl(tcp, tgt, gain=10.0, grip=-1.0)
            if self.stage == "SEAT":
                tgt = np.array([hpos[0], hpos[1] + 0.015, hz])
                if np.linalg.norm(tcp - tgt) < 0.015 or self.stage_step > 45:
                    self._set_stage("CLOSE")
                return _p_ctrl(tcp, tgt, gain=10.0, grip=-1.0)
            if self.stage == "CLOSE":
                tgt = np.array([hpos[0], hpos[1] + 0.015, hz])
                if self.stage_step >= 12:
                    self._set_stage("PULL")
                return _p_ctrl(tcp, tgt, gain=10.0, grip=1.0)
            pull_y = float(self.goal_pos[1] - 0.08) if self.goal_pos is not None else float(hpos[1] - 0.25)
            return _p_ctrl(tcp, np.array([hpos[0], pull_y, hz]), gain=10.0, grip=1.0)

        # 6. Drawer Close (pure RGB-D green open drawer front face -> push toward +Y)
        if en == "drawer-close-v3":
            if self.obj_pos is None:
                return _p_ctrl(tcp, tcp, gain=1.0, grip=1.0)
            front = self.obj_pos
            if self.stage == "INIT":
                self._set_stage("ALIGN")
            if self.stage == "ALIGN":
                tgt = np.array([front[0], front[1] - 0.09, 0.09])
                if np.linalg.norm(tcp - tgt) < 0.025 or self.stage_step > 50:
                    self._set_stage("PUSH")
                return _p_ctrl(tcp, tgt, gain=12.0, grip=1.0)
            return _p_ctrl(tcp, np.array([front[0], front[1] + 0.22, 0.09]), gain=10.0, grip=1.0)

        return _p_ctrl(tcp, tcp, gain=1.0, grip=-1.0)
