"""Scripted pick-and-place expert for the reBot twin (privileged: reads true object poses).

Grasp: tilted approach (steepest feasible elevation in PHIS), finger axis horizontal and
perpendicular to the approach azimuth, approach azimuth snapped to an object face normal closest
to the radial direction. Straight-line Cartesian approach/retreat, min-jerk joint interpolation
for free-space moves.
"""
from __future__ import annotations

import numpy as np

from .rebot_twin import OBJECTS, TABLE_TOP, ZONES, FPS, RebotTwin, TaskSpec

PHIS = np.deg2rad([65, 60, 55, 50, 45, 40, 35, 30])
READY_INITS = [np.array([0, 1.7, 1.5, -1.3, 0, 0.0]), np.array([0, 0.9, 0.5, -0.4, 0, 0.0])]
PRE_DIST = 0.07   # pre-grasp stand-off along the approach axis
LIFT = 0.08
GRIP_MARGIN = 0.012
OBJ_WIDTH = {"red_cube": (0.045, 0.045), "blue_block": (0.052, 0.032), "yellow_cylinder": (0.040, 0.040)}


def approach_rot(azimuth: float, phi: float) -> np.ndarray:
    u = np.array([np.cos(azimuth), np.sin(azimuth), 0.0])
    x = np.cos(phi) * u + np.array([0.0, 0.0, -np.sin(phi)])
    y = np.array([-u[1], u[0], 0.0])
    return np.column_stack([x, y, np.cross(x, y)])


def min_jerk(n: int) -> np.ndarray:
    s = np.linspace(0, 1, n + 1)[1:]
    return 10 * s**3 - 15 * s**4 + 6 * s**5


class Expert:
    def __init__(self, env: RebotTwin, speed: float = 1.0, rng=None):
        self.env = env
        self.speed = speed
        self.rng = rng or np.random.default_rng(0)

    def _steps(self, sec):
        return max(2, int(round(sec * FPS / self.speed)))

    def _solve_line(self, p0, p1, R, q_seed, n):
        """IK along a straight Cartesian segment; returns list of q6 or None."""
        qs, q = [], q_seed
        for s in np.linspace(0, 1, n + 1)[1:]:
            q, ok, _ = self.env.ik(p0 + s * (p1 - p0), R, q_init=q)
            if not ok:
                return None
            qs.append(q)
        return qs

    def _plan_grasp_frame(self, pos, yaw, sym, radial_az, q_seed):
        """Choose approach azimuth (face normal nearest radial) and steepest feasible phi."""
        cands = [yaw + k * sym for k in range(int(round(2 * np.pi / sym)))] if sym > 0 else [radial_az]
        cands = sorted(cands, key=lambda a: abs(np.angle(np.exp(1j * (a - radial_az)))))
        for az in cands:
            for phi in PHIS:
                R = approach_rot(az, phi)
                pre = pos - PRE_DIST * R[:, 0]
                for init in [q_seed] + READY_INITS:
                    qpre, ok1, _ = self.env.ik(pre, R, q_init=init)
                    if not ok1:
                        continue
                    line = self._solve_line(pre, pos, R, qpre, 6)
                    if line is None:
                        continue
                    u = np.array([np.cos(az), np.sin(az), 0.0])
                    for lift_vec in (np.array([0, 0, LIFT]), np.array([0, 0, LIFT]) - 0.04 * u):
                        if self._solve_line(pos, pos + lift_vec, R, line[-1], 6) is not None:
                            return az, phi, R, qpre, lift_vec
        return None

    def plan(self):
        """Returns list of 7-d actions for the whole episode (open loop on true initial state)."""
        env, task = self.env, self.env.task
        obj = task.target
        pos, yaw = env.obj_pose(obj)
        sym = OBJECTS[obj][2] if OBJECTS[obj][2] > 0 else 0.0
        if obj == "blue_block":
            sym = np.pi / 2  # either face pair fits within the 100 mm stroke
        radial = np.arctan2(pos[1], pos[0])
        q_now = env.joint_state()[:6]
        gpos = pos.copy()
        gpos[2] = max(pos[2], TABLE_TOP + 0.016)

        g = self._plan_grasp_frame(gpos, yaw, sym, radial, q_now)
        if g is None:
            return None
        az, phi, R, qpre, lift_vec = g
        # opening: width across the finger axis
        w = OBJ_WIDTH[obj]
        across = w[1] if obj == "blue_block" and abs(np.cos(az - yaw)) > 0.7 else w[0]
        open_q7 = min(0.05, across / 2 + GRIP_MARGIN)

        acts = []
        q = q_now
        # 1) free move to pre-grasp, opening gripper
        for s in min_jerk(self._steps(2.2)):
            acts.append(np.r_[q + s * (qpre - q), s * open_q7])
        pre = gpos - PRE_DIST * R[:, 0]
        # 2) straight approach
        line = self._solve_line(pre, gpos, R, qpre, self._steps(1.2))
        acts += [np.r_[qq, open_q7] for qq in line]
        q = line[-1]
        # 3) close
        for s in min_jerk(self._steps(0.7)):
            acts.append(np.r_[q, (1 - s) * open_q7 + s * (-0.004)])
        close_q7 = -0.004
        # 4) lift
        up = gpos + lift_vec
        line = self._solve_line(gpos, up, R, q, self._steps(1.0))
        if line is None:
            return None
        acts += [np.r_[qq, close_q7] for qq in line]
        q = line[-1]
        # 5) transport to above zone
        zc = ZONES[task.colour]
        place = np.array([zc[0], zc[1], gpos[2] + 0.01])
        zrad = np.arctan2(zc[1], zc[0])
        pf = None
        for phi in PHIS:
            for daz in [0.0, 0.3, -0.3, 0.6, -0.6]:
                Rp = approach_rot(zrad + daz, phi)
                above = place + np.array([0, 0, LIFT])
                for init in [q] + READY_INITS:
                    qa, ok, _ = env.ik(above, Rp, q_init=init)
                    if ok:
                        ln = self._solve_line(above, place, Rp, qa, self._steps(1.0))
                        if ln is not None:
                            pf = (Rp, qa, ln)
                            break
                if pf:
                    break
            if pf:
                break
        if pf is None:
            return None
        Rp, qa, down = pf
        for s in min_jerk(self._steps(2.0)):
            acts.append(np.r_[q + s * (qa - q), close_q7])
        acts += [np.r_[qq, close_q7] for qq in down]
        q = down[-1]
        # 6) release and retreat
        for s in min_jerk(self._steps(0.5)):
            acts.append(np.r_[q, close_q7 + s * (open_q7 - close_q7)])
        back = self._solve_line(place, place - 0.06 * Rp[:, 0] + np.array([0, 0, 0.04]), Rp, q, self._steps(0.8))
        if back is not None:
            acts += [np.r_[qq, open_q7] for qq in back]
        return np.array(acts)


def sample_task(rng, target=None, region=((0.18, 0.40), (-0.30, 0.30)), min_sep=0.09, cells=None, yaw_rel=None):
    """Random layout; `cells` optionally restricts the target's (x, y) to a given list of positions.
    yaw_rel (rad): if set, every object's yaw is drawn as radial azimuth + U(-yaw_rel, yaw_rel) (stage A0b)."""
    bodies = list(OBJECTS)
    target = target or bodies[rng.integers(len(bodies))]
    for _ in range(1000):
        pos = {}
        for b in [target] + [b for b in bodies if b != target]:
            for _ in range(200):
                if b == target and cells is not None:
                    xy = np.array(cells[rng.integers(len(cells))])
                else:
                    xy = np.array([rng.uniform(*region[0]), rng.uniform(*region[1])])
                if all(np.linalg.norm(xy - np.array(p[:2])) > min_sep for p in pos.values()):
                    yw = rng.uniform(-np.pi / 4, np.pi / 4) if yaw_rel is None else np.arctan2(xy[1], xy[0]) + rng.uniform(-yaw_rel, yaw_rel)
                    pos[b] = (xy[0], xy[1], yw)
                    break
        if len(pos) == len(bodies):
            return TaskSpec(target, pos)
    raise RuntimeError("layout sampling failed")
