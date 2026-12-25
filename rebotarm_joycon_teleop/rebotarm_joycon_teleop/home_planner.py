"""Collision-aware path back to the zero (folded) pose of the B601-RS.

In the zero pose the wrist (link5) rests on the upper arm (link2). Folding with a wrist joint
off zero drives the underside of the wrist into the upper arm (wrist_flex -20 deg at the fold:
2.3 cm penetration of the collision hulls), and folding from a low, extended pose can sweep the
gripper or wrist through the table. The plan therefore:

  1. raises the gripper vertically to a safe height (orientation kept),
  2. levels the gripper (pointing horizontally outward, no yaw, no roll) and turns the base to 0
     while shoulder/elbow stay open,
  3. moves shoulder/elbow to a pre-fold pose with the gripper kept level,
  4. folds shoulder/elbow to 0 slowly (the official safe_zero folds 2/3 last too).

Level gripper: with wrist_yaw = 0 the gripper's pitch is -q2 + q3 + q4, so q4 = q2 - q3 keeps it
horizontal. That is linear in the joints, so a straight joint-space line between two level poses
stays level all the way; the pre-fold pose (25, 25, 0) and the zero pose are both level. Where q4
cannot reach q2 - q3, step 2 also moves the elbow (or shoulder) toward the pre-fold pose just far
enough. If the levelled path fails its checks, step 2 falls back to straightening the wrist joints.

Every segment is a straight line in joint space and is checked by sampling: the distance between
the distal links (wrist, gripper) and the proximal links (base, link1, link2) from the MJCF
collision hulls must stay above `margin` (the last fold segment may come down to the resting
contact), and the lowest point of every collision hull must stay above the table plane.
"""
from __future__ import annotations

import mujoco
import numpy as np

from .kinematics import ArmKinematics

DISTAL = {"link4", "link5", "link6", "gripper_end", "gripper_left", "gripper_right"}
PROXIMAL = {"base_link", "link1", "link2"}
TOOL = {"link6", "gripper_end", "gripper_left", "gripper_right"}


class HomePlanner:
    def __init__(self, kin: ArmKinematics, table_z=0.10, margin=0.015, table_margin=0.01, table_x_min=0.13,
                 prefold_deg=(0.0, 25.0, 25.0, 0.0, 0.0, 0.0), safe_z=0.25):
        self.kin, self.m, self.d = kin, kin.m, kin.d
        self.table_z, self.margin, self.table_margin = table_z, margin, table_margin
        self.table_x_min = table_x_min  # the table starts this far in front of the base axis
        self.prefold = np.radians(prefold_deg)
        self.safe_z = safe_z
        m = self.m
        col = [i for i in range(m.ngeom) if m.geom_contype[i] or m.geom_conaffinity[i]]
        bn = lambda g: m.body(m.geom_bodyid[g]).name  # noqa: E731
        self.col = col
        self.pairs = [(a, b) for a in col for b in col if bn(a) in DISTAL and bn(b) in PROXIMAL]
        self.pairs += [(a, b) for a in col for b in col if bn(a) in TOOL and bn(b) == "link3"]
        self.pairs += [(a, b) for a in col for b in col if bn(a) == "link3" and bn(b) in {"base_link", "link1"}]
        self._ft = np.zeros(6)

    # ------------------------------------------------------------------ checks
    def _pose(self, q):
        self.d.qpos[self.kin.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)

    def clearance(self, q) -> float:
        """Smallest distance (m) between distal and proximal collision hulls (negative = overlap)."""
        q = np.asarray(q, float)
        self._pose(q)
        ds = [mujoco.mj_geomDistance(self.m, self.d, a, b, 0.2, self._ft) for a, b in self.pairs]
        bad = [i for i, v in enumerate(ds) if v == 0.0]
        # the native mesh-mesh distance sporadically returns exactly 0.0 for hulls ~1 cm apart (about
        # 0.5% of calls); re-evaluate those pairs at poses nudged by ~0.1 deg
        alt = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
        for eps in (1e-3, -1e-3, 2e-3 * alt, -2e-3 * alt):
            if not bad:
                break
            self._pose(q + eps)
            for i in bad:
                ds[i] = mujoco.mj_geomDistance(self.m, self.d, *self.pairs[i], 0.2, self._ft)
            bad = [i for i in bad if ds[i] == 0.0]
        return min(ds)

    def lowest_z(self, q) -> float:
        """Lowest point of all collision hulls' bounding boxes (conservative), base link excluded."""
        self._pose(q)
        m, d = self.m, self.d
        low = np.inf
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
        for g in self.col:
            if m.body(m.geom_bodyid[g]).name in ("base_link", "link1"):
                continue
            c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
            R = d.geom_xmat[g].reshape(3, 3)
            corners = d.geom_xpos[g] + (c + signs * h) @ R.T
            low = min(low, corners[:, 2].min())
        return float(low)

    def table_gap(self, q) -> float:
        """Smallest height of any collision-hull bounding-box corner above what is under it: the table
        (table_z) in front of x = table_x_min, the base's mounting plane (z = 0) elsewhere. Base link
        and link1 excluded. Negative = into the table."""
        self._pose(q)
        m, d = self.m, self.d
        gap = np.inf
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
        for g in self.col:
            if m.body(m.geom_bodyid[g]).name in ("base_link", "link1"):
                continue
            c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
            R = d.geom_xmat[g].reshape(3, 3)
            corners = d.geom_xpos[g] + (c + signs * h) @ R.T
            floor = np.where(corners[:, 0] >= self.table_x_min, self.table_z, 0.0)
            gap = min(gap, float((corners[:, 2] - floor).min()))
        return gap

    def segment_ok(self, qa, qb, min_clear, n=None) -> tuple[bool, float, float]:
        n = n or max(8, int(np.degrees(np.max(np.abs(qb - qa))) / 1.0))
        worst_c, worst_z = np.inf, np.inf
        for s in np.linspace(0, 1, n + 1):
            q = qa + s * (qb - qa)
            worst_c = min(worst_c, self.clearance(q))
            worst_z = min(worst_z, self.table_gap(q))
        ok = worst_c >= min_clear and worst_z >= self.table_margin
        return ok, worst_c, worst_z

    # ------------------------------------------------------------------ plan
    def level_q4(self, q) -> float:
        """wrist_flex that makes the gripper horizontal (wrist_yaw = 0), clipped to its limits."""
        return float(np.clip(q[1] - q[2], self.kin.lo[3], self.kin.hi[3]))

    def levelled(self, q):
        """Base / wrist_yaw / roll at 0, gripper horizontal. Shoulder/elbow stay, unless q2 - q3 is
        beyond what wrist_flex can level; then the one of them that moves toward the pre-fold pose
        anyway is brought in just far enough."""
        lo, hi = self.kin.lo, self.kin.hi
        out = np.zeros(6)
        q2, q3 = float(q[1]), float(q[2])
        if q2 - q3 < lo[3]:
            q3 = q2 - lo[3]      # elbow bent far past the shoulder: open the elbow
        elif q2 - q3 > hi[3]:
            q2 = q3 + hi[3]      # shoulder far past the elbow: bring the shoulder back
        out[1] = np.clip(q2, lo[1], hi[1])
        out[2] = np.clip(q3, lo[2], hi[2])
        out[3] = self.level_q4(out)
        return out

    @staticmethod
    def straightened(q):
        out = np.asarray(q, float).copy()
        out[[0, 3, 4, 5]] = 0.0
        return out

    def _raise(self, q, z_target):
        """Cartesian vertical lift (orientation kept) in 1 cm steps; returns the waypoint list."""
        p, R = self.kin.fk(q)
        wps, qc = [], q.copy()
        z = p[2]
        while z < z_target - 1e-6:
            z = min(z + 0.01, z_target)
            qn, ok, _, _ = self.kin.ik(np.array([p[0], p[1], z]), R, qc)
            if not ok:
                break
            wps.append(qn)
            qc = qn
        return wps

    def plan(self, q_now) -> tuple[list[tuple[np.ndarray, str]] | None, str]:
        """Waypoints [(q, label)], or (None, reason) if no checked path was found."""
        q_now = np.asarray(q_now, float)
        if np.max(np.abs(q_now)) < np.radians(0.5):
            return [], "already at zero"
        zero = np.zeros(6)
        rest_clear = self.clearance(zero)
        p_now, _ = self.kin.fk(q_now)
        q_pre = zero.copy()
        q_pre[[1, 2]] = self.prefold[[1, 2]]
        q_pre[3] = self.level_q4(q_pre)
        # fold (base, yaw, roll at 0, gripper level): the clearance falls steadily to the resting
        # contact (82 mm at the pre-fold pose, 0 at rest), so the check is "never deeper than the
        # rest contact", plus the table
        if not self.segment_ok(q_pre, zero, rest_clear - 0.002)[0]:
            return None, "the final fold is not collision-free (check the table settings)"
        for z_target in (max(p_now[2], self.safe_z), max(p_now[2], self.safe_z) + 0.08, max(p_now[2], self.safe_z) + 0.16):
            wps = [(q, "raise") for q in self._raise(q_now, z_target)]
            q = wps[-1][0] if wps else q_now
            # raise segments: check pairwise
            prev, good = q_now, True
            for qw, _ in wps:
                if not self.segment_ok(prev, qw, min(self.margin, self.clearance(prev) - 1e-4), n=4)[0]:
                    good = False
                    break
                prev = qw
            if not good:
                continue
            for q_turn, label in ((self.levelled(q), "level gripper + base to 0"),
                                  (self.straightened(q), "wrist+base to 0")):
                if (self.segment_ok(q, q_turn, self.margin)[0]
                        and self.segment_ok(q_turn, q_pre, self.margin)[0]):
                    return wps + [(q_turn, label), (q_pre, "pre-fold"), (zero, "fold")], "ok"
        return None, "no collision-free path found (raise or straighten the arm by hand / teleop first)"
