"""Stage 1 Heuristic Learning Policy v2 for Meta-World MT10.

Uses ONLY the standard 39-dim Meta-World observation vector (zero env internals, zero NN).
Fixes from v1 dev diagnosis:
1. drawer-open-v3: lower solidly onto the drawer handle bar with open jaws before closing & pulling.
2. door-open-v3: solidly seat jaws around handle before closing & pulling; auto-reapproach if slipped.
3. peg-insert-side-v3: verify peg lifted (obj.z > 0.05) before aligning to hole; auto-reapproach if dropped.
"""

from __future__ import annotations

import numpy as np

POLICY_META = {
    "version": "stage1_v2",
    "mode": "standard_state_39d",
    "description": "10-task deterministic FSM with solid handle seating and drop-recovery retry.",
}


def _p_ctrl(cur: np.ndarray, tgt: np.ndarray, gain: float = 12.0, grip: float = -1.0) -> np.ndarray:
    v = np.clip(gain * (tgt - cur), -1.0, 1.0)
    return np.array([v[0], v[1], v[2], grip], dtype=np.float32)


class Policy:
    def __init__(self, env_name: str = ""):
        self.env_name = env_name
        self.stage = "INIT"
        self.stage_step = 0

    def _set_stage(self, name: str) -> None:
        self.stage = name
        self.stage_step = 0

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        tcp = obs[0:3]
        grip_open = float(obs[3])
        obj = obs[4:7]
        goal = obs[36:39]
        self.stage_step += 1

        en = self.env_name

        # 1. Reach
        if en == "reach-v3":
            self.stage = "REACH"
            return _p_ctrl(tcp, goal, gain=15.0, grip=-1.0)

        # 2. Push
        if en == "push-v3":
            push_dir = goal[:2] - obj[:2]
            dn = float(np.linalg.norm(push_dir))
            push_dir = (push_dir / dn) if dn > 1e-4 else np.array([0.0, 1.0])
            behind = np.array([obj[0] - push_dir[0] * 0.055, obj[1] - push_dir[1] * 0.055, max(obj[2] + 0.005, 0.025)])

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
            tgt = np.array([goal[0], goal[1], max(obj[2] + 0.005, 0.025)])
            return _p_ctrl(tcp, tgt, gain=8.0, grip=1.0)

        # 3. Pick-Place
        if en == "pick-place-v3":
            if self.stage == "INIT":
                self._set_stage("APPROACH")
            if self.stage == "APPROACH":
                tgt = obj + np.array([0.0, 0.0, 0.12])
                if np.linalg.norm(tcp[:2] - tgt[:2]) < 0.012 and abs(tcp[2] - tgt[2]) < 0.025:
                    self._set_stage("DESCEND")
                return _p_ctrl(tcp, tgt, gain=12.0, grip=-1.0)
            if self.stage == "DESCEND":
                tgt = obj + np.array([0.0, 0.0, -0.002])
                if np.linalg.norm(tcp - tgt) < 0.010 or self.stage_step > 45:
                    self._set_stage("CLOSE")
                return _p_ctrl(tcp, tgt, gain=10.0, grip=-1.0)
            if self.stage == "CLOSE":
                if self.stage_step >= 18:
                    self._set_stage("MOVE")
                return _p_ctrl(tcp, obj, gain=6.0, grip=1.0)
            if self.stage == "MOVE":
                if grip_open > 0.72 and self.stage_step > 10:
                    self._set_stage("APPROACH")
                return _p_ctrl(tcp, goal, gain=8.0, grip=1.0)

        # 4. Door Open (solid handle seating + slip retry)
        if en == "door-open-v3":
            if self.stage == "INIT":
                self._set_stage("APPROACH")
            if self.stage == "APPROACH":
                tgt = obj + np.array([0.02, -0.09, 0.0])
                if np.linalg.norm(tcp - tgt) < 0.020 or self.stage_step > 55:
                    self._set_stage("SEAT")
                return _p_ctrl(tcp, tgt, gain=12.0, grip=-1.0)
            if self.stage == "SEAT":
                tgt = obj + np.array([-0.02, -0.005, -0.01])
                if np.linalg.norm(tcp - tgt) < 0.018 or self.stage_step > 45:
                    self._set_stage("GRASP")
                return _p_ctrl(tcp, tgt, gain=10.0, grip=-1.0)
            if self.stage == "GRASP":
                tgt = obj + np.array([-0.02, -0.005, -0.01])
                if self.stage_step >= 14:
                    self._set_stage("PULL")
                return _p_ctrl(tcp, tgt, gain=8.0, grip=1.0)
            # Slip check: if handle escaped, re-approach
            if np.linalg.norm(tcp[:2] - obj[:2]) > 0.085 and self.stage_step > 12:
                self._set_stage("APPROACH")
            tgt = goal + np.array([0.0, -0.02, 0.0])
            return _p_ctrl(tcp, tgt, gain=7.0, grip=1.0)

        # 5. Drawer Open (open jaws hook over/onto handle bar, close solidly, pull back -Y)
        if en == "drawer-open-v3":
            if self.stage == "INIT":
                self._set_stage("APPROACH")
            if self.stage == "APPROACH":
                tgt = obj + np.array([0.0, -0.055, 0.065])
                if np.linalg.norm(tcp[:2] - tgt[:2]) < 0.018 and abs(tcp[2] - tgt[2]) < 0.025:
                    self._set_stage("LOWER_IN")
                if self.stage_step > 55:
                    self._set_stage("LOWER_IN")
                return _p_ctrl(tcp, tgt, gain=12.0, grip=-1.0)
            if self.stage == "LOWER_IN":
                tgt = obj + np.array([0.0, -0.015, 0.0])
                if np.linalg.norm(tcp - tgt) < 0.015 or self.stage_step > 40:
                    self._set_stage("CLOSE")
                return _p_ctrl(tcp, tgt, gain=10.0, grip=-1.0)
            if self.stage == "CLOSE":
                tgt = obj + np.array([0.0, -0.015, 0.0])
                if self.stage_step >= 14:
                    self._set_stage("PULL")
                return _p_ctrl(tcp, tgt, gain=8.0, grip=1.0)
            if np.linalg.norm(tcp[:2] - obj[:2]) > 0.085 and self.stage_step > 12:
                self._set_stage("APPROACH")
            tgt = np.array([goal[0], goal[1] - 0.04, obj[2]])
            return _p_ctrl(tcp, tgt, gain=8.0, grip=1.0)

        # 6. Drawer Close
        if en == "drawer-close-v3":
            if self.stage == "INIT":
                self._set_stage("ALIGN")
            if self.stage == "ALIGN":
                tgt = obj + np.array([0.0, -0.08, 0.0])
                if np.linalg.norm(tcp - tgt) < 0.025 or self.stage_step > 50:
                    self._set_stage("PUSH")
                return _p_ctrl(tcp, tgt, gain=12.0, grip=1.0)
            tgt = goal + np.array([0.0, 0.02, 0.02])
            return _p_ctrl(tcp, tgt, gain=10.0, grip=1.0)

        # 7. Button Press Topdown
        if en == "button-press-topdown-v3":
            if self.stage == "INIT":
                self._set_stage("ABOVE")
            if self.stage == "ABOVE":
                tgt = np.array([obj[0], obj[1], obj[2] + 0.08])
                if np.linalg.norm(tcp[:2] - tgt[:2]) < 0.015 and abs(tcp[2] - tgt[2]) < 0.03:
                    self._set_stage("PRESS")
                return _p_ctrl(tcp, tgt, gain=12.0, grip=1.0)
            tgt = np.array([obj[0], obj[1], goal[2] - 0.02])
            return _p_ctrl(tcp, tgt, gain=10.0, grip=1.0)

        # 8. Peg Insert Side (with drop recovery)
        if en == "peg-insert-side-v3":
            if self.stage == "INIT":
                self._set_stage("APPROACH")
            if self.stage == "APPROACH":
                tgt = obj + np.array([0.0, 0.0, 0.12])
                if np.linalg.norm(tcp[:2] - tgt[:2]) < 0.015 and abs(tcp[2] - tgt[2]) < 0.03:
                    self._set_stage("DESCEND")
                return _p_ctrl(tcp, tgt, gain=12.0, grip=-1.0)
            if self.stage == "DESCEND":
                tgt = obj + np.array([0.0, 0.0, 0.0])
                if np.linalg.norm(tcp - tgt) < 0.012 or self.stage_step > 45:
                    self._set_stage("CLOSE")
                return _p_ctrl(tcp, tgt, gain=10.0, grip=-1.0)
            if self.stage == "CLOSE":
                if self.stage_step >= 18:
                    self._set_stage("LIFT")
                return _p_ctrl(tcp, obj, gain=6.0, grip=1.0)
            if self.stage == "LIFT":
                tgt = np.array([tcp[0], tcp[1], goal[2] + 0.02])
                if (abs(tcp[2] - tgt[2]) < 0.02 or self.stage_step > 50):
                    if obj[2] < 0.05:
                        self._set_stage("APPROACH")
                    else:
                        self._set_stage("ALIGN_HOLE")
                return _p_ctrl(tcp, tgt, gain=10.0, grip=1.0)
            if self.stage == "ALIGN_HOLE":
                if obj[2] < 0.045:
                    self._set_stage("APPROACH")
                tgt = goal + np.array([0.16, 0.0, 0.0])
                if np.linalg.norm(tcp - tgt) < 0.02 or self.stage_step > 65:
                    self._set_stage("INSERT")
                return _p_ctrl(tcp, tgt, gain=10.0, grip=1.0)
            if obj[2] < 0.045:
                self._set_stage("APPROACH")
            return _p_ctrl(tcp, goal, gain=8.0, grip=1.0)

        # 9. Window Open
        if en == "window-open-v3":
            if self.stage == "INIT":
                self._set_stage("APPROACH")
            if self.stage == "APPROACH":
                tgt = obj + np.array([0.0, -0.06, 0.0])
                if np.linalg.norm(tcp - tgt) < 0.02 or self.stage_step > 50:
                    self._set_stage("HOOK")
                return _p_ctrl(tcp, tgt, gain=12.0, grip=-1.0)
            if self.stage == "HOOK":
                tgt = obj + np.array([0.0, 0.02, 0.0])
                if np.linalg.norm(tcp - tgt) < 0.018 or self.stage_step > 35:
                    self._set_stage("SLIDE")
                return _p_ctrl(tcp, tgt, gain=10.0, grip=1.0)
            tgt = goal + np.array([0.04, 0.0, 0.0])
            return _p_ctrl(tcp, tgt, gain=8.0, grip=1.0)

        # 10. Window Close
        if en == "window-close-v3":
            if self.stage == "INIT":
                self._set_stage("APPROACH")
            if self.stage == "APPROACH":
                tgt = obj + np.array([0.04, -0.06, 0.0])
                if np.linalg.norm(tcp - tgt) < 0.02 or self.stage_step > 50:
                    self._set_stage("HOOK")
                return _p_ctrl(tcp, tgt, gain=12.0, grip=-1.0)
            if self.stage == "HOOK":
                tgt = obj + np.array([0.02, 0.02, 0.0])
                if np.linalg.norm(tcp - tgt) < 0.018 or self.stage_step > 35:
                    self._set_stage("SLIDE")
                return _p_ctrl(tcp, tgt, gain=10.0, grip=1.0)
            tgt = goal + np.array([-0.04, 0.0, 0.0])
            return _p_ctrl(tcp, tgt, gain=8.0, grip=1.0)

        return _p_ctrl(tcp, goal, gain=10.0, grip=-1.0)
