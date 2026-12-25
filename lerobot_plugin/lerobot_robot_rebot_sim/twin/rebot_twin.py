"""reBot B601-RS digital twin: colour pick-and-place on the official rs_grasp_scene.

Action  : 7-d absolute joint-position targets [joint1..joint6 (rad), gripper joint7 (m)] at 30 Hz,
          matching the real follower's joint-position interface.
Control : per-joint PD + gravity/Coriolis compensation on the torque motors, torques clipped to
          the MJCF ctrlrange (real motor limits). Gripper: PD with a force cap.
Obs     : overhead_rgb, wrist_rgb images, 7-d joint state; `info` carries privileged ground truth
          (object poses, TCP pose, grasp point) for experts, residual training and error models.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np

SCENE_IN_DEVARM = os.path.join("Rebot_Arm_description", "RS", "mjcf", "rs_grasp_scene.xml")


def find_scene(explicit: str | None = None) -> str:
    """rs_grasp_scene.xml from Seeed's reBot-DevArm repo: explicit path, else $REBOT_GRASP_SCENE,
    else $REBOT_DEVARM_DIR/<SCENE_IN_DEVARM>."""
    cands = [explicit, os.environ.get("REBOT_GRASP_SCENE")]
    if os.environ.get("REBOT_DEVARM_DIR"):
        cands.append(os.path.join(os.environ["REBOT_DEVARM_DIR"], SCENE_IN_DEVARM))
    for c in cands:
        if c and os.path.isfile(os.path.expanduser(c)):
            return os.path.expanduser(c)
    raise FileNotFoundError(
        "MuJoCo grasp scene not found. Clone https://github.com/Seeed-Projects/reBot-DevArm and set "
        "REBOT_DEVARM_DIR to it (or REBOT_GRASP_SCENE / --robot.scene_xml to rs_grasp_scene.xml).")


OBJECTS = {  # body name -> (colour, half-height above table, yaw symmetry in rad, grasp axis width m)
    "red_cube": ("red", 0.0225, np.pi / 2),
    "blue_block": ("blue", 0.019, np.pi),
    "yellow_cylinder": ("yellow", 0.026, 0.0),
}
ZONES = {"red": np.array([0.49, -0.16]), "blue": np.array([0.49, 0.0]), "yellow": np.array([0.49, 0.16])}
ZONE_HALF = 0.04
TABLE_TOP = 0.10
FPS = 30
SIM_DT = 0.001
SUBSTEPS = round(1.0 / FPS / SIM_DT)  # 33
ARM_KP = np.array([300.0, 300.0, 300.0, 120.0, 120.0, 60.0])
ARM_KD = np.array([20.0, 20.0, 20.0, 6.0, 6.0, 3.0])
GRIP_KP, GRIP_KD, GRIP_FMAX = 2000.0, 40.0, 30.0
HOME_Q = np.array([0.0, 0.6, 1.2, 0.0, 0.0, 0.0])
TCP_TO_GRASP = 0.015  # grasp centre lies 1.5 cm behind the fingertip end along the approach axis


@dataclass
class TaskSpec:
    target: str                      # body name of the object to move
    positions: dict = field(default_factory=dict)  # body -> (x, y, yaw)

    @property
    def colour(self) -> str:
        return OBJECTS[self.target][0]

    @property
    def instruction(self) -> str:
        shape = self.target.split("_")[1]
        return f"put the {self.colour} {shape} in the {self.colour} square"


class RebotTwin:
    def __init__(self, img_hw=(480, 640), render=True, scene: str | None = None):
        self.m = mujoco.MjModel.from_xml_path(find_scene(scene))
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.arm_qadr = np.array([m.jnt_qposadr[m.joint(f"joint{i}").id] for i in range(1, 7)])
        self.arm_dadr = np.array([m.jnt_dofadr[m.joint(f"joint{i}").id] for i in range(1, 7)])
        self.g_qadr = m.jnt_qposadr[m.joint("joint7").id]
        self.g_dadr = m.jnt_dofadr[m.joint("joint7").id]
        self.tcp = m.site("tcp").id
        self.lo = m.jnt_range[[m.joint(f"joint{i}").id for i in range(1, 8)], 0]
        self.hi = m.jnt_range[[m.joint(f"joint{i}").id for i in range(1, 8)], 1]
        self.tau_lim = m.actuator_ctrlrange[:6, 1].copy()
        self.obj_qadr = {b: m.jnt_qposadr[m.joint(f"{b}_freejoint").id] for b in OBJECTS}
        self.obj_bid = {b: m.body(b).id for b in OBJECTS}
        self.renderer = mujoco.Renderer(m, *img_hw) if render else None
        self.q_target = np.zeros(7)
        self.task: TaskSpec | None = None
        self.t = 0

    # ------------------------------------------------------------------ state
    def joint_state(self) -> np.ndarray:
        return np.r_[self.d.qpos[self.arm_qadr], self.d.qpos[self.g_qadr]].copy()

    def tcp_pose(self):
        return self.d.site_xpos[self.tcp].copy(), self.d.site_xmat[self.tcp].reshape(3, 3).copy()

    def grasp_point(self) -> np.ndarray:
        p, R = self.tcp_pose()
        return p - TCP_TO_GRASP * R[:, 0]

    def obj_pose(self, body):
        a = self.obj_qadr[body]
        pos = self.d.qpos[a : a + 3].copy()
        w, x, y, z = self.d.qpos[a + 3 : a + 7]
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return pos, yaw

    def info(self) -> dict:
        p, R = self.tcp_pose()
        return {
            "tcp_pos": p, "tcp_rot": R, "grasp_point": self.grasp_point(),
            "objects": {b: self.obj_pose(b) for b in OBJECTS},
            "target": self.task.target if self.task else None,
            "success": self.success(), "t": self.t,
        }

    # ------------------------------------------------------------------ reset
    def reset(self, task: TaskSpec, q0=HOME_Q, settle_steps=10):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.arm_qadr] = q0
        for b, (x, y, yaw) in task.positions.items():
            a = self.obj_qadr[b]
            self.d.qpos[a : a + 3] = [x, y, TABLE_TOP + OBJECTS[b][1] + 1e-4]
            self.d.qpos[a + 3 : a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_forward(self.m, self.d)
        self.task = task
        self.t = 0
        self.q_target = np.r_[q0, 0.0]
        for _ in range(settle_steps):
            self._substeps()
        self.t = 0
        return self.observe()

    # ------------------------------------------------------------------ control
    def _apply_ctrl(self):
        d = self.d
        q, qd = d.qpos[self.arm_qadr], d.qvel[self.arm_dadr]
        tau = ARM_KP * (self.q_target[:6] - q) - ARM_KD * qd + d.qfrc_bias[self.arm_dadr]
        d.ctrl[:6] = np.clip(tau, -self.tau_lim, self.tau_lim)
        g = d.qpos[self.g_qadr]
        f = GRIP_KP * (self.q_target[6] - g) - GRIP_KD * d.qvel[self.g_dadr]
        d.ctrl[6] = np.clip(f, -GRIP_FMAX, GRIP_FMAX)

    def _substeps(self):
        for _ in range(SUBSTEPS):
            self._apply_ctrl()
            mujoco.mj_step(self.m, self.d)

    def step(self, action):
        a = np.asarray(action, dtype=float)
        self.q_target = np.clip(a, self.lo, self.hi)
        self._substeps()
        self.t += 1
        return self.observe()

    # ------------------------------------------------------------------ obs / reward
    def render(self, camera: str) -> np.ndarray:
        self.renderer.update_scene(self.d, camera=camera)
        return self.renderer.render().copy()

    def observe(self) -> dict:
        obs = {"state": self.joint_state()}
        if self.renderer is not None:
            obs["overhead_rgb"] = self.render("overhead_rgb")
            obs["wrist_rgb"] = self.render("wrist_rgb")
        return obs

    def success(self) -> bool:
        if self.task is None:
            return False
        pos, _ = self.obj_pose(self.task.target)
        zc = ZONES[self.task.colour]
        in_zone = np.all(np.abs(pos[:2] - zc) < ZONE_HALF)
        on_table = pos[2] < TABLE_TOP + OBJECTS[self.task.target][1] + 0.01
        released = np.linalg.norm(self.grasp_point() - pos) > 0.03
        return bool(in_zone and on_table and released)

    # ------------------------------------------------------------------ kinematics
    def ik(self, pos, R_des, q_init=None, iters=300, tol_p=1e-4, tol_r=1e-3, use_grasp_point=True):
        """Damped least-squares IK on a scratch MjData. Returns (q6, ok, pos_err)."""
        m = self.m
        d = mujoco.MjData(m)
        d.qpos[:] = self.d.qpos
        q = np.array(self.d.qpos[self.arm_qadr] if q_init is None else q_init, dtype=float)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        lam = 1e-3
        for _ in range(iters):
            d.qpos[self.arm_qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            p = d.site_xpos[self.tcp].copy()
            R = d.site_xmat[self.tcp].reshape(3, 3)
            if use_grasp_point:
                p = p - TCP_TO_GRASP * R[:, 0]
            ep = pos - p
            er = 0.5 * (np.cross(R[:, 0], R_des[:, 0]) + np.cross(R[:, 1], R_des[:, 1]) + np.cross(R[:, 2], R_des[:, 2]))
            if np.linalg.norm(ep) < tol_p and np.linalg.norm(er) < tol_r:
                return q, True, float(np.linalg.norm(ep))
            mujoco.mj_jacSite(m, d, jp, jr, self.tcp)
            Jp, Jr = jp[:, self.arm_dadr], jr[:, self.arm_dadr]
            if use_grasp_point:  # point offset: v_g = v_tcp - w x (TCP_TO_GRASP * x_axis)
                r = -TCP_TO_GRASP * R[:, 0]
                Jp = Jp - _skew(r) @ Jr  # v_g = v_tcp + w x r
            J = np.vstack([Jp, Jr])
            e = np.r_[ep, er]
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo[:6], self.hi[:6])
        return q, False, float(np.linalg.norm(ep))


def _skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def topdown_rot(yaw: float) -> np.ndarray:
    """Gripper frame with approach axis (local x) pointing down and finger axis (local y) at `yaw`."""
    x = np.array([0.0, 0.0, -1.0])
    y = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    z = np.cross(x, y)
    return np.column_stack([x, y, z])


# ---------------------------------------------------------------------- relative end-effector actions (stage A0b)
def _rotvec(R):
    """Axis-angle vector of rotation matrix R."""
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-8:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.pi - th < 1e-4:  # near pi: use the symmetric part
        A = (R + np.eye(3)) / 2
        v = A[:, np.argmax(np.diag(A))]
        return th * v / np.linalg.norm(v)
    return th * w / (2 * np.sin(th))


def _expm(v):
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = _skew(v / th)
    return np.eye(3) + np.sin(th) * k + (1 - np.cos(th)) * k @ k


def fk_grasp(env, q6):
    """Grasp-point position and tool rotation for joint vector q6 (scratch data)."""
    d = getattr(env, "_fk_data", None)
    if d is None:
        d = env._fk_data = mujoco.MjData(env.m)
    d.qpos[:] = env.d.qpos
    d.qpos[env.arm_qadr] = q6
    mujoco.mj_kinematics(env.m, d)
    p = d.site_xpos[env.tcp].copy()
    R = d.site_xmat[env.tcp].reshape(3, 3).copy()
    return p - TCP_TO_GRASP * R[:, 0], R


def rel_action(env, q_target7):
    """7-d relative action: target grasp pose minus measured grasp pose (base frame) + absolute gripper."""
    pc, Rc = fk_grasp(env, env.d.qpos[env.arm_qadr])
    pt, Rt = fk_grasp(env, np.asarray(q_target7[:6], float))
    return np.r_[pt - pc, _rotvec(Rt @ Rc.T), q_target7[6]]


def apply_rel(env, a7, q_seed):
    """Inverse of rel_action: joint target (7) for a relative action, IK warm-started at q_seed."""
    pc, Rc = fk_grasp(env, env.d.qpos[env.arm_qadr])
    p_des = pc + a7[:3]
    R_des = _expm(np.asarray(a7[3:6], float)) @ Rc
    q, ok, err = env.ik(p_des, R_des, q_init=q_seed, iters=100)
    return np.r_[q, a7[6]], ok
