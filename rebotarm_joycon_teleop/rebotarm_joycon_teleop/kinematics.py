"""Arm kinematics for teleop IK, on the official RS MJCF. Its joint angles equal the raw motor
angles (rad) that both the Seeed ROS 2 driver and the LeRobot follower observe, and its forward
kinematics match the RS URDF of rebotarm_bringup."""
from __future__ import annotations

import mujoco
import numpy as np

from .model import find_arm_xml, load_model


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def expm(v):
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = skew(v / th)
    return np.eye(3) + np.sin(th) * k + (1 - np.cos(th)) * k @ k


def rot_err(R, R_des):
    return 0.5 * (np.cross(R[:, 0], R_des[:, 0]) + np.cross(R[:, 1], R_des[:, 1]) + np.cross(R[:, 2], R_des[:, 2]))


class ArmKinematics:
    def __init__(self, xml: str | None = None, lo=None, hi=None):
        self.m = load_model(find_arm_xml(xml))
        self.d = mujoco.MjData(self.m)
        ids = [self.m.joint(f"joint{i}").id for i in range(1, 7)]
        self.qadr = np.array([self.m.jnt_qposadr[j] for j in ids])
        self.dadr = np.array([self.m.jnt_dofadr[j] for j in ids])
        self.site = self.m.site("tcp").id
        self.lo = self.m.jnt_range[ids, 0].copy() if lo is None else np.asarray(lo, float)
        self.hi = self.m.jnt_range[ids, 1].copy() if hi is None else np.asarray(hi, float)
        self._jp = np.zeros((3, self.m.nv))
        self._jr = np.zeros((3, self.m.nv))

    def fk(self, q6):
        self.d.qpos[self.qadr] = q6
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def ik(self, p_des, R_des, q_init, iters=30, lam=1e-3, rot_w=0.5, tol_p=1e-3, tol_r=1e-2):
        """Damped least squares. Returns (q, ok, pos_err_m, rot_err_rad)."""
        q = np.array(q_init, float)
        for _ in range(iters):
            p, R = self.fk(q)
            ep, er = p_des - p, rot_err(R, R_des)
            if np.linalg.norm(ep) < tol_p and np.linalg.norm(er) < tol_r:
                return q, True, float(np.linalg.norm(ep)), float(np.linalg.norm(er))
            mujoco.mj_comPos(self.m, self.d)
            mujoco.mj_jacSite(self.m, self.d, self._jp, self._jr, self.site)
            J = np.vstack([self._jp[:, self.dadr], rot_w * self._jr[:, self.dadr]])
            e = np.r_[ep, rot_w * er]
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.1, 0.1), self.lo, self.hi)
        p, R = self.fk(q)
        ep, er = float(np.linalg.norm(p_des - p)), float(np.linalg.norm(rot_err(R, R_des)))
        return q, (ep < tol_p and er < tol_r), ep, er


def ik_orientation(kin: ArmKinematics, R_des, q_init, joints=(3, 4, 5), iters=30, lam=1e-3, tol_r=1e-2):
    """Orientation-only damped least squares over a subset of joints (default: the three wrist joints),
    the others held fixed: the tool turns about the wrist instead of about the TCP.
    Returns (q, ok, rot_err_rad)."""
    q = np.array(q_init, float)
    J_idx = list(joints)
    for _ in range(iters):
        _, R = kin.fk(q)
        er = rot_err(R, R_des)
        if np.linalg.norm(er) < tol_r:
            return q, True, float(np.linalg.norm(er))
        mujoco.mj_comPos(kin.m, kin.d)
        mujoco.mj_jacSite(kin.m, kin.d, kin._jp, kin._jr, kin.site)
        J = kin._jr[:, kin.dadr[J_idx]]
        dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(3), er)
        q[J_idx] = np.clip(q[J_idx] + np.clip(dq, -0.1, 0.1), kin.lo[J_idx], kin.hi[J_idx])
    _, R = kin.fk(q)
    e = float(np.linalg.norm(rot_err(R, R_des)))
    return q, e < tol_r, e


def wrist_point(kin: ArmKinematics, q6):
    """Head root: where the gripper head attaches to the wrist (the wrist-roll joint's anchor, on the
    head's own axis). It is rigid with the head, so if the head's orientation is held, every point of
    the head (the tip included) moves exactly as this point does."""
    kin.fk(q6)
    return kin.d.xanchor[kin.m.joint("joint6").id].copy()


def ik_head(kin: ArmKinematics, p_des, R_des, q_init, dims=(0, 1, 2), iters=40, lam=1e-4,
            tol_p=1e-4, tol_r=2e-3):
    """Move the head root to p_des (axes in dims; (0, 1) leaves the height free) with priority, and
    turn the head toward R_des in the remaining freedom (null space of the position task).
    Returns (q, pos_err_m, rot_err_rad)."""
    q = np.array(q_init, float)
    dims = list(dims)
    j6 = kin.m.joint("joint6").id
    body = kin.m.jnt_bodyid[j6]
    jp = np.zeros((3, kin.m.nv))
    for _ in range(iters):
        p = wrist_point(kin, q)
        _, R = kin.fk(q)  # same pose, refreshes site data
        ep, er = (p_des - p)[dims], rot_err(R, R_des)
        if np.linalg.norm(ep) < tol_p and np.linalg.norm(er) < tol_r:
            break
        mujoco.mj_comPos(kin.m, kin.d)
        mujoco.mj_jac(kin.m, kin.d, jp, None, p, body)
        mujoco.mj_jacSite(kin.m, kin.d, kin._jp, kin._jr, kin.site)
        Jp0 = jp[dims][:, kin.dadr]
        Jr0 = kin._jr[:, kin.dadr]
        free = np.ones(6, bool)
        for _pass in range(3):
            # joints pinned at a limit and pushed further out are taken out of the solve, so the
            # remaining joints still reach the position (the orientation gives way instead)
            Jp, Jr = Jp0 * free, Jr0 * free
            Jp_pinv = Jp.T @ np.linalg.inv(Jp @ Jp.T + lam * np.eye(len(dims)))
            dq1 = Jp_pinv @ ep
            N = np.eye(6) - Jp_pinv @ Jp
            JrN = Jr @ N
            dq2 = JrN.T @ np.linalg.solve(JrN @ JrN.T + 1e-3 * np.eye(3), er - Jr @ dq1)
            dq = (dq1 + N @ dq2) * free
            pinned = ((q <= kin.lo + 1e-6) & (dq < 0)) | ((q >= kin.hi - 1e-6) & (dq > 0))
            if not pinned.any():
                break
            free &= ~pinned
        q = np.clip(q + np.clip(dq, -0.1, 0.1), kin.lo, kin.hi)
    p = wrist_point(kin, q)
    _, R = kin.fk(q)
    return q, float(np.linalg.norm((p_des - p)[dims])), float(np.linalg.norm(rot_err(R, R_des)))
