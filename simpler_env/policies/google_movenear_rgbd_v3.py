"""Pure-vision RGB-D Heuristic Learning policy v2 for SimplerEnv Google Robot MoveNear.

STRICT NON-PRIVILEGED MODE:
- Inputs: overhead_camera RGB + Depth + camera_param + robot proprioception + language instruction.
- ZERO privileged object poses, ZERO segmentation masks, ZERO neural networks, ZERO LLM calls.

Key upgrades over v1:
- Auto-estimates table height `table_z` directly from depth map (no hardcoded Z offset).
- Segments distinct table-grounded 3D point-cloud clusters strictly above `table_z + 0.012`.
- Rejects background/robot points using grounding check (`min_z < table_z + 0.055`).
- Matches parsed `(src_name, tgt_name)` from "move <src> near <tgt>" to clusters using
  pure physical height + mean RGB prototype scoring (Hungarian / best distinct pair).
- Compensates overhead camera viewing bias along the camera-to-object XY ray.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import label

POLICY_META = {
    "version": "google_movenear_rgbd_v3",
    "mode": "rgbd_proprio_only",
    "description": "Depth-auto-table-plane clustering + physical height/RGB prototype matching + natural-pitch move-near FSM.",
}

# Physical (height_m, mean_R, mean_G, mean_B) prototypes measured from pure RGB-D clusters
PROTO: Dict[str, Tuple[float, float, float, float]] = {
    "blue plastic bottle": (0.202, 128.0, 134.0, 140.0),
    "pepsi can":           (0.123,  75.0,  68.0,  73.0),
    "orange":              (0.068, 225.0, 135.0,  55.0),
    "sponge":              (0.036, 105.0, 102.0,  79.0),
    "7up can":             (0.121, 146.0, 127.0, 102.0),
    "apple":               (0.079, 145.0,  88.0,  62.0),
    "coke can":            (0.122, 133.0,  77.0,  55.0),
    "redbull can":         (0.131,  96.0,  78.0,  67.0),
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


def _canonical_name(raw: str) -> str:
    n = raw.lower().strip()
    for k in PROTO:
        if k in n or n in k:
            return k
    if "red bull" in n:
        return "redbull can"
    if "bottle" in n:
        return "blue plastic bottle"
    return n


def _segment_table_objects(obs: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], float, np.ndarray]:
    rgb, pts_w, cam_pos_w = _backproject_world(obs)
    X, Y, Z = pts_w[:, :, 0], pts_w[:, :, 1], pts_w[:, :, 2]

    # Auto-estimate table plane Z directly from depth map
    tmask = (X > -0.55) & (X < 0.02) & (Y > -0.15) & (Y < 0.45) & (Z > 0.80) & (Z < 0.96)
    table_z = float(np.median(Z[tmask])) if np.any(tmask) else 0.889

    ws = (
        (X > -0.52)
        & (X < -0.02)
        & (Y > -0.15)
        & (Y < 0.46)
        & (Z > table_z + 0.012)
        & (Z < table_z + 0.25)
    )
    lab, n = label(ws)
    clusters: List[Dict[str, Any]] = []
    if n == 0:
        return clusters, table_z, cam_pos_w

    counts = np.bincount(lab.ravel())
    counts[0] = 0
    for cid in np.argsort(-counts):
        if counts[cid] < 800:
            break
        m = lab == cid
        pts = pts_w[m]
        z_min = float(np.percentile(pts[:, 2], 2))
        z_max = float(np.percentile(pts[:, 2], 98))
        # Must sit on the table (reject floating background/shelf edges)
        if z_min > table_z + 0.06:
            continue
        h = z_max - table_z
        c_rgb = rgb[m].mean(axis=0)
        lo = np.percentile(pts, 5, axis=0)
        hi = np.percentile(pts, 95, axis=0)
        center = 0.5 * (lo + hi)

        # Compensate overhead camera front-surface viewing bias along camera XY ray
        ray_xy = center[:2] - cam_pos_w[:2]
        rn = float(np.linalg.norm(ray_xy))
        if rn > 1e-4:
            center[:2] = center[:2] + (ray_xy / rn) * 0.022

        # Grasp height from object height above table
        grasp_z = float(np.clip(table_z + (0.35 * h if h < 0.055 else 0.52 * h), table_z + 0.008, table_z + 0.11))
        clusters.append(
            {
                "pos": np.array([center[0], center[1], grasp_z], dtype=np.float64),
                "h": h,
                "z_top": z_max,
                "rgb": c_rgb,
                "n": int(counts[cid]),
            }
        )
    return clusters, table_z, cam_pos_w


def _proto_cost(cluster: Dict[str, Any], name: str) -> float:
    key = _canonical_name(name)
    if key not in PROTO:
        return 1e6
    ph, pr, pg, pb = PROTO[key]
    # Weight height heavily (very reliable from depth) + RGB color distance
    dh = (cluster["h"] - ph) / 0.018
    dr = (cluster["rgb"][0] - pr) / 18.0
    dg = (cluster["rgb"][1] - pg) / 18.0
    db = (cluster["rgb"][2] - pb) / 18.0
    return float(dh * dh * 2.5 + dr * dr + dg * dg + db * db)


class Policy:
    def __init__(self, task_language: str = ""):
        self.task_language = task_language
        self.src_name, self.tgt_name = _parse_instruction(task_language)
        self.stage = "APPROACH"
        self.stage_step = 0
        self.src_pos: Optional[np.ndarray] = None
        self.tgt_pos: Optional[np.ndarray] = None
        self.place_pos: Optional[np.ndarray] = None
        self.src_top: float = 1.00
        self.tgt_top: float = 1.00
        self.table_z: float = 0.889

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

    def _assign_src_tgt(self, clusters: List[Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        if len(clusters) == 0:
            return None, None
        if len(clusters) == 1:
            return clusters[0], clusters[0]
        best_cost = 1e18
        best_pair = (0, 1)
        for i in range(len(clusters)):
            ci = _proto_cost(clusters[i], self.src_name)
            for j in range(len(clusters)):
                if i == j:
                    continue
                cost = ci + _proto_cost(clusters[j], self.tgt_name)
                if cost < best_cost:
                    best_cost = cost
                    best_pair = (i, j)
        return clusters[best_pair[0]], clusters[best_pair[1]]

    def __call__(self, obs: Dict[str, Any], step: int) -> np.ndarray:
        tcp = obs["tcp_pose"][:3]
        R_base = _quat_wxyz_to_rotmat(obs["base_pose"][3:])

        if step == 0 or self.src_pos is None or self.tgt_pos is None:
            clusters, self.table_z, _ = _segment_table_objects(obs)
            s_c, t_c = self._assign_src_tgt(clusters)
            if s_c is not None and t_c is not None:
                self.src_pos = s_c["pos"].copy()
                self.src_top = s_c["z_top"]
                self.tgt_pos = t_c["pos"].copy()
                self.tgt_top = t_c["z_top"]
            else:
                self.src_pos = np.array([-0.25, 0.20, self.table_z + 0.06], dtype=np.float64)
                self.tgt_pos = np.array([-0.25, 0.05, self.table_z + 0.06], dtype=np.float64)
                self.src_top = self.table_z + 0.12
                self.tgt_top = self.table_z + 0.12

            # Place 0.105 m from target toward source so we land right next to it cleanly
            v = self.src_pos[:2] - self.tgt_pos[:2]
            vn = float(np.linalg.norm(v))
            od = (v / vn) if vn > 1e-3 else np.array([0.0, 1.0], dtype=np.float64)
            px = self.tgt_pos[0] + od[0] * 0.105
            py = self.tgt_pos[1] + od[1] * 0.105
            self.place_pos = np.array([px, py, self.src_pos[2] + 0.03], dtype=np.float64)

        self.stage_step += 1
        grasp_z = float(self.src_pos[2])
        hover_z = grasp_z + 0.11
        carry_z = max(self.src_top + 0.07, self.tgt_top + 0.04, grasp_z + 0.12, self.table_z + 0.16)

        if self.stage == "APPROACH":
            tgt = np.array([self.src_pos[0], self.src_pos[1], hover_z])
            if (np.linalg.norm(tcp[:2] - tgt[:2]) < 0.025 and abs(tcp[2] - tgt[2]) < 0.045) or self.stage_step >= 18:
                self._set_stage("DESCEND")
            return self._move(tcp, R_base, tgt, grip=-1.0, max_pos=0.10)

        if self.stage == "DESCEND":
            tgt = np.array([self.src_pos[0], self.src_pos[1], grasp_z])
            if np.linalg.norm(tcp - tgt) < 0.020 or self.stage_step >= 14:
                self._set_stage("CLOSE")
            return self._move(tcp, R_base, tgt, grip=-1.0, max_pos=0.075)

        if self.stage == "CLOSE":
            tgt = np.array([self.src_pos[0], self.src_pos[1], grasp_z])
            if self.stage_step >= 11:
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
            if np.linalg.norm(tcp[:2] - tgt[:2]) < 0.03 or self.stage_step >= 18:
                self._set_stage("LOWER")
            return self._move(tcp, R_base, tgt, grip=1.0, max_pos=0.095)

        if self.stage == "LOWER":
            assert self.place_pos is not None
            if np.linalg.norm(tcp - self.place_pos) < 0.025 or self.stage_step >= 10:
                self._set_stage("OPEN")
            return self._move(tcp, R_base, self.place_pos, grip=1.0, max_pos=0.07)

        assert self.place_pos is not None
        tgt = np.array([self.place_pos[0], self.place_pos[1], carry_z])
        return self._move(tcp, R_base, tgt, grip=-1.0, max_pos=0.06)
