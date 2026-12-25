"""Joy-Con end-effector teleop core for the reBot B601-RS, independent of ROS and LeRobot.

Hold the Joy-Con upright (stick on top, face toward you) standing behind the robot.
Robot base frame: x forward, y left, z up.

IMU mode (default, imu=True):
  stick                   move the gripper head forward/back and left/right (horizontal, base frame)
  X / B (or stick-press)  up / down
  hold R (L on a left Joy-Con)
                          the head's pointing direction follows the controller's rotation since the
                          button went down (top tipped forward -> head tips down, twist -> turn);
                          release = freeze. Roll about the head's own axis is left to Y / A.
  Y / A                   roll the head about its own axis (Y = counter-clockwise seen from behind)
  ZR (ZL)                 toggle gripper open / closed
Button mode (imu=False):
  R / stick-press up / down;  X / B pitch up / down;  Y / A roll
Both modes:
  HOME (Capture)          EMERGENCY STOP: latch, freeze at the measured pose, ignore all input.
                          Hold it for 2 s to release (the target resyncs, nothing jumps).
                          Losing the Joy-Con connection also latches the stop.
  PLUS (Minus)            go home along a collision-checked path (press again to cancel)

translate_point="wrist" (default): the stick and up/down move the head root (where the head meets
the wrist) along the base axes and hold the head's orientation, so the whole head, tip included,
translates rigidly. Position has priority: an orientation out of reach gives way instead of
blocking. Turning alone moves only the three wrist joints (the head pivots at the wrist).

Every step is checked before it is commanded: the lowest point of every link and the gripper must
stay table_margin above the table, the wrist / gripper must not come closer than self_margin to the
upper arm or base, and the tip must stay in a (generous) workspace box. A step that fails is
dropped. This is a software stop in the teleop loop; keep the power switch in reach.

Units: joint angles in rad, equal to the raw motor angles (no joint directions). The gripper is in
"action units" (open 45, closed 0); motor deg = units * gripper_scale.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field

import numpy as np

from .home_planner import HomePlanner
from .imu import body_to_world, world_delta
from .joycon_input import JoyConReader, JoyConState
from .kinematics import ArmKinematics, expm, ik_head, ik_orientation, rot_err, wrist_point

logger = logging.getLogger(__name__)

JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
# reBot B601-RS motor limits (deg), as in Seeed's LeRobot follower config
DEFAULT_LIMITS_DEG = [(-145.0, 145.0), (0.0, 170.0), (0.0, 200.0), (-80.0, 90.0), (-90.0, 90.0), (-130.0, 130.0)]


@dataclass
class JoyConTeleopConfig:
    side: str = "right"                       # "right" or "left" Joy-Con
    connect_timeout_s: float = 30.0
    # speeds (slow mode multiplies by slow_scale)
    lin_speed_mps: float = 0.10
    z_speed_mps: float = 0.06
    rot_speed_dps: float = 60.0
    slow_scale: float = 0.35
    deadzone: float = 0.15
    # stick axis -> robot direction: forward = stick_fwd_sign * stick_y, left = stick_left_sign * stick_x
    stick_fwd_sign: float = -1.0
    stick_left_sign: float = -1.0
    # tip workspace box in the base frame (m): generous, reach is the real limit
    x_range: tuple[float, float] = (-0.60, 0.75)
    y_range: tuple[float, float] = (-0.75, 0.75)
    z_range: tuple[float, float] = (0.0, 0.85)
    # Table plane in the base frame. 0.0 when the base stands on the table; the MuJoCo grasp scene
    # has a raised table (0.10) that starts table_x_min in front of the base axis.
    table_z: float = 0.0
    table_x_min: float = -10.0       # table everywhere by default; behind it only z=0 is checked
    table_margin: float = 0.005      # lowest point of every link / gripper hull stays this far above
    self_margin: float = 0.005       # min distance wrist/gripper <-> upper arm/base, forearm <-> base
    # safety
    max_joint_step_deg: float = 2.0  # per control step (60 deg/s at 30 Hz)
    home_speed_dps: float = 40.0     # going home: fastest joint speed (the final fold runs at half)
    joint_limits_deg: list[tuple[float, float]] = field(default_factory=lambda: list(DEFAULT_LIMITS_DEG))
    # The first observation is accepted only if every joint is within expected_tol_deg of this
    # independently read pose (deg); without it, only an all-exactly-zero observation is rejected.
    expected_start_deg: list[float] | None = None
    expected_tol_deg: float = 3.0
    # gripper, in action units (motor deg = units * gripper_scale)
    gripper_open_action: float = 45.0
    gripper_closed_action: float = 0.0
    gripper_speed: float = 60.0      # action units per second
    gripper_scale: float = 6.0
    button_labels: dict[int, str] | None = None   # None: default map for `side`
    # IMU (clutch on R / L)
    imu: bool = True
    imu_gain: float = 1.0            # head rotation per controller rotation
    imu_yaw: bool = True             # include twisting about the vertical axis
    imu_roll: bool = False           # IMU also rolls the head about its own axis (off: Y / A only)
    imu_smooth: float = 0.5          # 0..1, fraction of the remaining rotation applied per step
    gyro_sign: tuple[float, float, float] = (1.0, 1.0, 1.0)
    imu_face_sign: float = 1.0       # +1: IMU body z points out of the controller face
    roll_sign: float = -1.0          # Y / A roll direction
    # "wrist": move the head root with the head's orientation held (see module doc).
    # "tcp": move the tip with full 6-DoF IK; imu_pivot then picks "wrist" (wrist joints only) or
    # "tcp" (tip stays put, whole arm turns) for the clutch.
    translate_point: str = "wrist"
    imu_pivot: str = "wrist"
    wrist_z_min: float | None = None  # lowest head-root height (m); None: table_z + 0.05
    wrist_min_radius: float = 0.06    # head root keeps this far from the base axis (horizontally)
    # emergency stop / home
    estop_button: str = "HOME"
    estop_release_hold_s: float = 2.0
    estop_on_disconnect: bool = True
    home_button: str = "PLUS"
    arm_xml: str | None = None        # rs_arm.xml; None: see model.find_arm_xml


class JoyConArmController:
    """Joy-Con -> joint targets. Feed robot readings with observe(), call tick() at the control rate
    and send (q, g) to the arm."""

    def __init__(self, config: JoyConTeleopConfig, reader=None):
        self.config = config
        self.reader = reader  # injectable for tests
        lim = np.radians(np.asarray(config.joint_limits_deg, float))
        self.kin = ArmKinematics(config.arm_xml)
        self.kin.lo = np.maximum(self.kin.lo, lim[:, 0])
        self.kin.hi = np.minimum(self.kin.hi, lim[:, 1])
        self.guard = HomePlanner(self.kin, table_z=config.table_z, table_margin=config.table_margin,
                                 table_x_min=config.table_x_min)
        self.q = None           # commanded joints (rad)
        self.p = self.R = None  # tip pose of the command
        self.w = None           # commanded head root
        self.g = None           # commanded gripper (action units)
        self.g_target = None
        self.homing = False
        self._path = []
        self.slow = False
        self._t = None
        self.rejected = 0
        self._clutch = False
        self._O0 = self._W0 = self._R_ref = None
        self.estopped = False
        self._estop_hold = 0.0
        self._estop_armed_release = False
        self._ignore_until_release = False
        self._q_meas = None     # latest measured joints (rad) / gripper (action units)
        self._g_meas = None
        self._was_connected = False

    # ------------------------------------------------------------------ input device
    def connect(self) -> None:
        if self.reader is None:
            self.reader = JoyConReader(self.config.side, self.config.button_labels, self.config.gyro_sign)
        self.reader.start()
        logger.info("waiting for %s (press any button on it to wake it)...", self.reader.name)
        if not self.reader.wait_connected(self.config.connect_timeout_s):
            self.reader.stop()
            raise ConnectionError(f"{self.reader.name} not found; pair it over Bluetooth and press a button")

    def disconnect(self) -> None:
        if self.reader is not None:
            self.reader.stop()

    # ------------------------------------------------------------------ state sync
    def observe(self, q, g) -> None:
        """A robot reading: arm joints (rad), gripper (action units). The first valid one sets the
        start pose; later ones are kept for the emergency stop."""
        q = np.asarray(q, float)
        if q.shape != (6,) or not np.all(np.isfinite(q)):
            return
        if self.q is None:
            exp = self.config.expected_start_deg
            if exp is not None:
                err = np.abs(np.degrees(q) - np.asarray(exp, float))
                if np.max(err) > self.config.expected_tol_deg:
                    self._bad_obs = getattr(self, "_bad_obs", 0) + 1
                    if self._bad_obs in (1, 25):
                        logger.warning("reading disagrees with the pre-read pose by %.1f deg (%s); waiting",
                                       float(np.max(err)), JOINT_NAMES[int(np.argmax(err))])
                    return
            elif np.all(q == 0.0) and g == 0.0:
                return  # everything exactly zero: no feedback at all
            self._q_meas, self._g_meas = q, float(g)
            self.reset_to(q, g)
            logger.info("joycon teleop synced to robot pose (deg) %s", np.round(np.degrees(q), 1).tolist())
            return
        # running: ignore readings far from the command (a dropped motor reads 0.0)
        if np.max(np.abs(q - self.q)) < np.radians(10.0):
            self._q_meas, self._g_meas = q, float(g)

    @property
    def needs_sync(self) -> bool:
        return self.q is None

    @property
    def clutch_engaged(self) -> bool:
        return self._clutch

    def reset_to(self, q, g) -> None:
        self.q = np.clip(np.asarray(q, float), self.kin.lo, self.kin.hi)
        self._sync()
        self.g = self.g_target = float(g)

    def _sync(self):
        self.p, self.R = self.kin.fk(self.q)
        self.w = wrist_point(self.kin, self.q)

    # ------------------------------------------------------------------ main entry
    def tick(self, dt: float | None = None):
        """Read the Joy-Con, advance one control step, return (q rad, gripper action units)."""
        if self.q is None:
            raise RuntimeError("no robot pose yet; call observe() with a valid reading first")
        if dt is None:
            now = time.perf_counter()
            dt = 0.0 if self._t is None else min(now - self._t, 0.1)
            self._t = now
        s = self.reader.snapshot()
        if s.connected:
            self._was_connected = True
            self.step(s, dt)
        elif self._was_connected and self.config.estop_on_disconnect:
            self.emergency_stop("Joy-Con disconnected")
        return self.q.copy(), float(self.g)

    # ------------------------------------------------------------------ e-stop
    def _axis(self, v):
        dz = self.config.deadzone
        return 0.0 if abs(v) < dz else math.copysign((abs(v) - dz) / (1 - dz), v)

    def emergency_stop(self, reason: str) -> None:
        # freeze once: re-freezing every frame at the (gravity-sagged) measured pose would creep down
        if self.estopped:
            return
        logger.error("EMERGENCY STOP (%s): holding position; hold %s for %.0f s to release",
                     reason, self.config.estop_button, self.config.estop_release_hold_s)
        self.estopped = True
        self._estop_hold = 0.0
        self._estop_armed_release = False
        self.homing = False
        self._path = []
        self._clutch = False
        if self._q_meas is not None:  # freeze where the arm actually is
            self.q = np.clip(self._q_meas, self.kin.lo, self.kin.hi)
            self.g = self.g_target = self._g_meas
        self._sync()

    def _estop_step(self, s: JoyConState, dt: float) -> None:
        """While stopped: ignore input; release only after the stop button is let go and then held."""
        held = self.config.estop_button in s.buttons
        if not held:
            self._estop_armed_release = True  # the press that caused the stop must end first
            self._estop_hold = 0.0
            return
        if self._estop_armed_release:
            self._estop_hold += dt
            if self._estop_hold >= self.config.estop_release_hold_s:
                self.estopped = False
                self._estop_armed_release = False
                self._sync()
                self._ignore_until_release = True
                logger.warning("emergency stop released")

    # ------------------------------------------------------------------ going home
    def plan_home(self, q_from=None):
        """Collision-checked waypoints [(q, label)] from q_from (default: the command) to the folded
        zero pose, or None (with a warning) if no checked path was found."""
        q_from = self.q if q_from is None else np.asarray(q_from, float)
        wps, why = self.guard.plan(q_from)
        if wps is None:
            logger.warning("go home: %s", why)
        return wps

    def start_homing(self) -> bool:
        wps = self.plan_home()
        if wps is None:
            return False
        self._path = list(wps)
        self.homing = bool(self._path)
        if self.homing:
            logger.info("going home: %s", " -> ".join(lbl for _, lbl in self._path))
        return self.homing

    def _follow_path(self, dt: float) -> None:
        q_target, label = self._path[0]
        step = math.radians(self.config.home_speed_dps) * dt * (0.5 if label == "fold" else 1.0)
        dq = q_target - self.q
        m = float(np.max(np.abs(dq)))
        if m <= step:
            self.q = q_target.copy()
            self._path.pop(0)
        else:
            self.q = self.q + dq * (step / m)  # straight line in joint space, all joints together
        if not self._path:
            self.homing = False
            logger.info("home reached")
        self._sync()

    def home_trajectory(self, dt: float, q_from=None):
        """Joint targets at the control rate along the checked home path (for shutdown), or None."""
        wps = self.plan_home(q_from)
        if wps is None:
            return None
        q = (self.q if q_from is None else np.asarray(q_from, float)).copy()
        out = []
        for q_target, label in wps:
            step = math.radians(self.config.home_speed_dps) * dt * (0.5 if label == "fold" else 1.0)
            while True:
                dq = q_target - q
                m = float(np.max(np.abs(dq)))
                if m <= step:
                    q = q_target.copy()
                    out.append(q.copy())
                    break
                q = q + dq * (step / m)
                out.append(q.copy())
        return out

    # ------------------------------------------------------------------ control step
    def step(self, s: JoyConState, dt: float) -> None:
        cfg = self.config
        if self.estopped:
            self._estop_step(s, dt)
            return
        if self._ignore_until_release:  # the release hold must not re-trigger
            if cfg.estop_button in s.buttons:
                return
            self._ignore_until_release = False
            s.pressed.discard(cfg.estop_button)
        if cfg.estop_button in s.pressed:
            self.emergency_stop("button")
            return
        if "ZR" in s.pressed:
            closed = abs(self.g_target - cfg.gripper_closed_action) < 1e-6
            self.g_target = cfg.gripper_open_action if closed else cfg.gripper_closed_action
        dg = cfg.gripper_speed * dt
        self.g += float(np.clip(self.g_target - self.g, -dg, dg))
        if cfg.home_button in s.pressed:
            if self.homing:
                self.homing, self._path = False, []
                self._sync()
                logger.info("going home cancelled")
                return
            self.start_homing()
        if self.homing:
            self._follow_path(dt)
            return

        step_max = math.radians(cfg.max_joint_step_deg)
        k = cfg.slow_scale if self.slow else 1.0
        b = s.buttons
        roll = cfg.roll_sign * (("Y" in b) - ("A" in b)) * math.radians(cfg.rot_speed_dps) * k * dt
        if cfg.imu:
            up = ("X" in b) - ("B" in b or "STICK" in b)
            pitch = 0.0
        else:
            up = ("R" in b) - ("STICK" in b)
            pitch = (("X" in b) - ("B" in b)) * math.radians(cfg.rot_speed_dps) * k * dt
        v = np.array([cfg.stick_fwd_sign * self._axis(s.stick[1]) * cfg.lin_speed_mps,
                      cfg.stick_left_sign * self._axis(s.stick[0]) * cfg.lin_speed_mps,
                      up * cfg.z_speed_mps]) * k

        clutch = cfg.imu and "R" in b and s.imu_O is not None
        if clutch and not self._clutch:  # engaged: remember controller and head orientation
            if not s.imu_ready and not getattr(self, "_warned_bias", False):
                logger.warning("gyro bias not estimated yet (controller never still); orientation may drift a "
                               "few deg/s. Set the controller down for 1 s to fix that.")
                self._warned_bias = True
            self._O0 = s.imu_O.copy()
            self._W0 = body_to_world(s.imu_acc, face_sign=cfg.imu_face_sign)
            self._R_ref = self.R.copy()
        self._clutch = clutch
        if not v.any() and pitch == 0 and roll == 0 and not clutch:
            return  # hold: keep the last command, no IK drift

        if cfg.translate_point == "wrist":
            self._wrist_mode_step(s, v, pitch, roll, clutch, dt, step_max)
        else:
            self._tcp_mode_step(s, v, pitch, roll, clutch, dt, step_max)

    def _turned(self, s, pitch, roll, clutch):
        R_new = self.R
        if pitch:
            az = math.atan2(self.p[1], self.p[0])
            axis = np.array([-math.sin(az), math.cos(az), 0.0])  # horizontal, normal to the arm plane
            R_new = expm(-axis * pitch) @ R_new                  # +pitch tips the approach axis up
        if roll:
            R_new = R_new @ expm(np.array([roll, 0.0, 0.0]))     # about the approach axis (local x)
            if clutch:  # compose with the IMU: roll the clutch reference too
                self._R_ref = self._R_ref @ expm(np.array([roll, 0.0, 0.0]))
        if clutch:
            R_new = _blend(self.R, self._imu_goal(s), self.config.imu_smooth)
        return R_new

    def _wrist_mode_step(self, s, v, pitch, roll, clutch, dt, step_max) -> None:
        cfg = self.config
        R_new = self._turned(s, pitch, roll, clutch)
        q_new, w_cmd = None, None
        if v.any():
            # translate the head rigidly: head root to w_new (priority), head orientation to R_new
            w_new = self.w + v * dt
            zmin = cfg.table_z + 0.05 if cfg.wrist_z_min is None else cfg.wrist_z_min
            w_new[2] = max(w_new[2], zmin)
            q_try, ep, _ = ik_head(self.kin, w_new, R_new, self.q)
            ok, passive = ep < 1e-3, False
            if not ok and v[2] == 0:
                # stick only: the horizontal motion must hold; the height may follow passively
                q_xy, ep, _ = ik_head(self.kin, w_new, R_new, self.q, dims=(0, 1))
                ok = ep < 1e-3 and wrist_point(self.kin, q_xy)[2] >= zmin
                if ok:
                    q_try, passive = q_xy, True
            if ok:
                r_new = float(np.hypot(*wrist_point(self.kin, q_try)[:2]))
                if r_new < cfg.wrist_min_radius and r_new < float(np.hypot(*self.w[:2])) - 1e-3:
                    ok = False  # toward the base axis: would swing the base around
            if ok:
                q_new = q_try
                w_cmd = w_new.copy()
                if passive:
                    w_cmd[2] = wrist_point(self.kin, q_try)[2]
            else:
                self._reject("position")
        if q_new is None:
            if not (pitch or roll or clutch):
                return
            q_new, _, _ = ik_orientation(self.kin, R_new, self.q)  # turning only: wrist joints alone
        dq = q_new - self.q
        if np.max(np.abs(dq)) < 1e-9:
            return
        if np.max(np.abs(dq)) > step_max:
            q_new = self.q + dq * (step_max / np.max(np.abs(dq)))
        if not self._safe(q_new):
            return
        p_chk, R_chk = self.kin.fk(q_new)
        self._rej_run = 0
        self.q, self.p = q_new, p_chk
        full = np.max(np.abs(dq)) <= step_max
        # keep the commanded targets (the solver's residual would otherwise accumulate as drift)
        # unless the step was cut short or the orientation was out of reach
        w_act = wrist_point(self.kin, q_new)
        self.w = w_cmd if (full and w_cmd is not None and np.linalg.norm(w_cmd - w_act) < 2e-3) else w_act
        self.R = R_new if (full and np.linalg.norm(rot_err(R_chk, R_new)) < 1e-2) else R_chk

    def _tcp_mode_step(self, s, v, pitch, roll, clutch, dt, step_max) -> None:
        cfg = self.config
        p_new = self.p + v * dt
        p_new = np.array([np.clip(p_new[0], *cfg.x_range), np.clip(p_new[1], *cfg.y_range),
                          np.clip(p_new[2], *cfg.z_range)])
        R_new = self._turned(s, pitch, roll, clutch)
        if clutch and cfg.imu_pivot == "wrist":
            q_new, ok, er = ik_orientation(self.kin, R_new, self.q)
            if not ok and er >= np.linalg.norm(rot_err(self.R, R_new)) - 1e-4:
                self.rejected += 1
                return
            dq = q_new - self.q
            if np.max(np.abs(dq)) > step_max:
                q_new = self.q + dq * (step_max / np.max(np.abs(dq)))
            if self._safe(q_new):
                self.q = q_new
                self._sync()
            return
        q_new, ok, ep, er = self.kin.ik(p_new, R_new, self.q)
        if not ok and ep < 0.005 and er < np.linalg.norm(rot_err(self.R, R_new)) - 1e-4:
            ok = True  # orientation partly reachable: go as far as possible, keep the position
            p_new, R_new = self.kin.fk(q_new)
        if not ok:
            self._reject("target pose")
            return
        self._rej_run = 0
        dq = q_new - self.q
        if np.max(np.abs(dq)) > step_max:
            q_new = self.q + dq * (step_max / np.max(np.abs(dq)))
            if self._safe(q_new):
                self.q = q_new
                self._sync()
            return
        if self._safe(q_new):
            self.q, self.p, self.R = q_new, p_new, R_new
            self.w = wrist_point(self.kin, q_new)

    def _imu_goal(self, s) -> np.ndarray:
        """Head orientation the IMU asks for. Without imu_roll only the approach axis follows the
        controller; the roll about the head's own axis stays as set by Y / A."""
        cfg = self.config
        R_full = world_delta(self._O0, s.imu_O, self._W0, cfg.imu_gain, cfg.imu_yaw) @ self._R_ref
        if cfg.imu_roll:
            return R_full
        x0, x1 = self._R_ref[:, 0], R_full[:, 0]
        axis = np.cross(x0, x1)
        n = np.linalg.norm(axis)
        ang = math.atan2(n, float(np.dot(x0, x1)))
        if n < 1e-9:
            if ang < 1e-6:
                return self._R_ref.copy()
            axis = np.cross(x0, [0.0, 0.0, 1.0]) if abs(x0[2]) < 0.9 else np.cross(x0, [1.0, 0.0, 0.0])
            n = np.linalg.norm(axis)
        return expm(axis / n * ang) @ self._R_ref  # shortest swing of the approach axis, no twist

    def _reject(self, what: str) -> None:
        self.rejected += 1
        self._rej_run = getattr(self, "_rej_run", 0) + 1
        now = time.monotonic()
        if self._rej_run >= 15 and now - getattr(self, "_rej_warn_t", 0.0) > 3.0:
            self._rej_warn_t = now
            near = [JOINT_NAMES[i] for i in range(6)
                    if min(self.q[i] - self.kin.lo[i], self.kin.hi[i] - self.q[i]) < math.radians(3)]
            logger.warning("%s unreachable from here%s; motion ignored.", what,
                           f" (at joint limit: {', '.join(near)})" if near else "")

    def _safe(self, q_new) -> bool:
        """Reject a step that brings any link / the gripper toward the table below the margin, the
        wrist / gripper toward the upper arm / base (or the forearm toward the base) closer than
        self_margin, or the tip out of the workspace box. A pose already violating a rule may still
        move to improve it."""
        cfg, g = self.config, self.guard
        why = None
        gap_new = g.table_gap(q_new)
        if gap_new < cfg.table_margin and gap_new < g.table_gap(self.q) - 1e-5:
            why = f"would bring the arm within {gap_new * 1000:.0f} mm of the table (z={cfg.table_z:.2f} m)"
        else:
            c_new, c_old = g.clearance(q_new), g.clearance(self.q)
            # approaching: stop at self_margin. Already inside it (the folded home pose rests link5 on
            # link2): moving is fine, but no deeper than 1 mm of hull overlap
            if (c_new < cfg.self_margin and c_old >= cfg.self_margin) or (
                    c_old < cfg.self_margin and c_new < -0.001 and c_new < c_old - 1e-5):
                why = f"wrist/gripper would hit the arm (clearance {c_new * 1000:.0f} mm)"
            else:
                p_new, _ = self.kin.fk(q_new)
                if self._outside_box(p_new) and not self._outside_box(self.kin.fk(self.q)[0]):
                    why = f"tip would leave the workspace box ({np.round(p_new, 3).tolist()} m)"
        if why is None:
            return True
        self.rejected += 1
        now = time.monotonic()
        if now - getattr(self, "_safe_warn_t", 0.0) > 3.0:
            self._safe_warn_t = now
            logger.warning("move ignored: %s", why)
        return False

    def _outside_box(self, p) -> bool:
        c = self.config
        return not (c.x_range[0] <= p[0] <= c.x_range[1] and c.y_range[0] <= p[1] <= c.y_range[1]
                    and c.z_range[0] <= p[2] <= c.z_range[1])


def _blend(R0, R1, a):
    """Rotate from R0 toward R1 by fraction a (geodesic)."""
    dR = R1 @ R0.T
    c = np.clip((np.trace(dR) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-9:
        return R1
    axis = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
    n = np.linalg.norm(axis)
    if n < 1e-9:
        return R0
    return expm(axis / n * th * a) @ R0
