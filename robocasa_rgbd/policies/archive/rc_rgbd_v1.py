"""Pure-vision RGB-D Heuristic Learning policy v1 for RoboCasa365 (PandaOmron 12-DOF).

STRICT REAL-WORLD NON-PRIVILEGED MODE:
- Inputs: built-in robot RGB + metric Depth (`robot0_agentview_center`, `robot0_eye_in_hand`)
  + calibrated camera intrinsics/extrinsics + robot proprioception + language instruction.
- ZERO object coordinates, ZERO fixture coordinates, ZERO segmentation masks, ZERO neural nets.
- Works across arbitrary kitchen world frames by operating strictly in the robot's local base frame.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

POLICY_META = {
    "version": "rc_rgbd_v1",
    "mode": "pure_rgbd_strip_privileged",
    "description": "Local-frame RGB-D depth-surface handle detector with PandaOmron arm-only manipulation FSM.",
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


def _detect_protruding_handle(
    obs: Dict[str, Any],
    lang: str,
) -> Optional[np.ndarray]:
    """Detect the closest protruding cabinet/drawer surface point in world frame from pure RGB-D."""
    cams = obs["cameras"]
    cam = cams.get("robot0_agentview_center", next(iter(cams.values())))
    _, pts_w = _backproject_world(cam)
    d = cam["depth"].astype(np.float64)
    H, W = d.shape

    # Focus on left/right/center band according to language instruction ("left" / "right")
    l_low = lang.lower()
    if "left" in l_low:
        x0, x1 = 0, int(W * 0.55)
    elif "right" in l_low:
        x0, x1 = int(W * 0.45), W
    else:
        x0, x1 = int(W * 0.20), int(W * 0.80)

    sub_d = d[int(H * 0.20) : int(H * 0.85), x0:x1]
    sub_p = pts_w[int(H * 0.20) : int(H * 0.85), x0:x1]
    valid = (sub_d > 0.42) & (sub_d < 1.35)
    if not np.any(valid):
        return None
    d_med = float(np.median(sub_d[valid]))
    # Closest 5% of valid front-facing surface points = protruding handle or open drawer front
    d_lo = float(np.percentile(sub_d[valid], 5))
    h_mask = valid & (sub_d <= d_lo + 0.04) & (sub_d < d_med + 0.02)
    pts = sub_p[h_mask]
    if len(pts) < 10:
        pts = sub_p[valid]
    return np.median(pts, axis=0)


class Policy:
    def __init__(self, task_name: str = "", lang: str = ""):
        self.task_name = task_name
        self.lang = lang
        self.stage = "INIT"
        self.stage_step = 0
        self.handle_pos: Optional[np.ndarray] = None
        self.fwd_dir: Optional[np.ndarray] = None

    def _set_stage(self, s: str) -> None:
        self.stage = s
        self.stage_step = 0

    def _arm_act(self, dp_local: np.ndarray, grip: float, gain: float = 6.0) -> np.ndarray:
        act = np.zeros(12, dtype=np.float32)
        act[0:3] = np.clip(gain * dp_local, -0.8, 0.8)
        act[6] = grip
        act[11] = -1.0  # Keep mobile base locked
        return act

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        eef = obs["eef_pos"]
        R_base = _quat_xyzw_to_rotmat(obs["base_quat"])
        self.stage_step += 1

        if step == 0 or self.handle_pos is None:
            hp = _detect_protruding_handle(obs, self.lang)
            if hp is not None:
                self.handle_pos = hp
                v = hp[:2] - eef[:2]
                vn = float(np.linalg.norm(v))
                self.fwd_dir = (v / vn) if vn > 1e-3 else np.array([1.0, 0.0])
            else:
                self.handle_pos = eef + R_base[:, 0] * 0.25
                self.fwd_dir = R_base[:2, 0]

        hp = self.handle_pos
        fd = self.fwd_dir
        assert fd is not None

        def to_local(tgt_w: np.ndarray) -> np.ndarray:
            return R_base.T @ (tgt_w - eef)

        is_close = "Close" in self.task_name

        if is_close:
            if self.stage == "INIT":
                self._set_stage("ALIGN")
            if self.stage == "ALIGN":
                tgt = hp - np.array([fd[0] * 0.08, fd[1] * 0.08, 0.0])
                if np.linalg.norm(eef - tgt) < 0.04 or self.stage_step > 45:
                    self._set_stage("PUSH")
                return self._arm_act(to_local(tgt), grip=1.0, gain=5.0)
            tgt = hp + np.array([fd[0] * 0.25, fd[1] * 0.25, 0.0])
            return self._arm_act(to_local(tgt), grip=1.0, gain=5.0)

        # OpenDrawer / OpenCabinet / OpenMicrowave
        if self.stage == "INIT":
            self._set_stage("APPROACH")
        if self.stage == "APPROACH":
            tgt = hp - np.array([fd[0] * 0.10, fd[1] * 0.10, 0.0])
            if np.linalg.norm(eef - tgt) < 0.04 or self.stage_step > 45:
                self._set_stage("SEAT")
            return self._arm_act(to_local(tgt), grip=-1.0, gain=5.0)
        if self.stage == "SEAT":
            tgt = hp + np.array([fd[0] * 0.02, fd[1] * 0.02, 0.0])
            if np.linalg.norm(eef - tgt) < 0.03 or self.stage_step > 35:
                self._set_stage("CLOSE")
            return self._arm_act(to_local(tgt), grip=-1.0, gain=4.0)
        if self.stage == "CLOSE":
            if self.stage_step >= 16:
                self._set_stage("PULL")
            return self._arm_act(to_local(hp), grip=1.0, gain=2.0)
        tgt = hp - np.array([fd[0] * 0.28, fd[1] * 0.28, 0.0])
        return self._arm_act(to_local(tgt), grip=1.0, gain=5.0)
