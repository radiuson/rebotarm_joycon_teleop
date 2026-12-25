"""Joy-Con teleop on the sim robot with scripted (fake) controller input. No hardware.
  MUJOCO_GL=egl python -m pytest tests/test_joycon_sim.py -q"""
import numpy as np
import pytest

from lerobot_robot_rebot_sim import RebotB601RSSim, RebotB601RSSimConfig, RebotJoyCon, RebotJoyConConfig
from rebotarm_joycon_teleop.joycon_input import JoyConState

DT = 1 / 30


class FakeReader:
    name = "fake Joy-Con"

    def __init__(self):
        self.state = JoyConState(connected=True)
        self._edges = set()
        self.O = np.eye(3)                       # fake integrated IMU orientation
        self.acc = np.array([1.0, 0.0, 0.0])     # upright: body x up

    def start(self): pass
    def stop(self): pass
    def wait_connected(self, t): return True

    def hold(self, buttons=(), stick=(0.0, 0.0)):
        new = set(buttons)
        self._edges |= new - self.state.buttons
        self.state.buttons, self.state.stick = new, stick

    def snapshot(self):
        s = JoyConState(True, set(self.state.buttons), set(self._edges), self.state.stick,
                        imu_O=self.O.copy(), imu_acc=self.acc.copy(), imu_ready=True)
        self._edges.clear()
        return s


@pytest.fixture
def rig():  # button mode
    yield from make_rig(imu=False)


@pytest.fixture
def imu_rig():  # TCP pivot, tip translation (the old full-IK mode)
    yield from make_rig(imu=True, translate="tcp")


@pytest.fixture
def wrist_rig():
    yield from make_rig(imu=True, pivot="wrist")


def make_rig(imu, pivot="tcp", translate="wrist"):
    robot = RebotB601RSSim(RebotB601RSSimConfig(sim_cameras={}))
    robot.connect()
    reader = FakeReader()
    tele = RebotJoyCon(RebotJoyConConfig(imu=imu, imu_pivot=pivot, translate_point=translate), reader=reader)
    tele.connect()
    yield robot, tele, reader
    robot.disconnect()


def run(robot, tele, reader, seconds, rot=None, **hold):
    """rot(t_frac) -> fake controller orientation O, applied while running (IMU tests)."""
    reader.hold(**hold)
    n = int(seconds * 30)
    for i in range(n):
        if rot is not None:
            reader.O = rot((i + 1) / n)
        obs = robot.get_observation()
        tele.observe(obs)
        a = tele.step(reader.snapshot(), DT) or tele_action(tele)
        robot.send_action(a)
    reader.hold()


def tele_action(tele):
    import math
    d = tele.config.joint_directions
    names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll"]
    out = {f"{m}.pos": math.degrees(tele.q[i]) / d[m] for i, m in enumerate(names)}
    out["gripper.pos"] = tele.g
    return out


def tcp(robot):
    p, R = robot.env.tcp_pose()
    return p, R


def test_starts_at_robot_pose_without_jump(rig):
    robot, tele, reader = rig
    q0 = robot.env.joint_state()[:6].copy()
    run(robot, tele, reader, 1.0)  # nothing pressed
    assert np.max(np.abs(robot.env.joint_state()[:6] - q0)) < np.radians(1.0)


def test_stick_forward_left_and_up(rig):
    robot, tele, reader = rig
    p0, R0 = tcp(robot)
    run(robot, tele, reader, 1.0, stick=(0.0, -1.0))          # stick up = forward (+x)
    p1, _ = tcp(robot)
    assert p1[0] - p0[0] > 0.06 and abs(p1[1] - p0[1]) < 0.01 and abs(p1[2] - p0[2]) < 0.01
    run(robot, tele, reader, 1.0, stick=(-1.0, 0.0))          # stick left = +y
    p2, _ = tcp(robot)
    assert p2[1] - p1[1] > 0.06 and abs(p2[2] - p1[2]) < 0.01
    run(robot, tele, reader, 1.0, buttons={"R"})              # R = up
    p3, R3 = tcp(robot)
    assert p3[2] - p2[2] > 0.04
    assert np.degrees(np.arccos(np.clip(R3[:, 0] @ R0[:, 0], -1, 1))) < 3.0  # orientation kept


def test_pitch_roll_gripper_home(rig):
    robot, tele, reader = rig
    run(robot, tele, reader, 1.0, buttons={"R"})               # up, away from the table
    _, R0 = tcp(robot)
    run(robot, tele, reader, 0.5, buttons={"B"})              # B = tilt down
    _, R1 = tcp(robot)
    assert R1[2, 0] < R0[2, 0] - 0.3                           # approach axis points more downward
    run(robot, tele, reader, 0.5, buttons={"Y"})              # Y = roll
    _, R2 = tcp(robot)
    assert np.degrees(np.arccos(np.clip(R2[:, 0] @ R1[:, 0], -1, 1))) < 3.0   # approach axis unchanged
    assert np.degrees(np.arccos(np.clip(R2[:, 1] @ R1[:, 1], -1, 1))) > 15.0  # fingers rotated
    g0 = robot.get_observation()["gripper.pos"]
    run(robot, tele, reader, 0.1, buttons={"ZR"}); run(robot, tele, reader, 1.0)
    assert robot.get_observation()["gripper.pos"] > g0 + 100   # opened (motor deg)
    run(robot, tele, reader, 0.1, buttons={"PLUS"})
    assert tele.homing                       # collision-checked path to the folded zero pose
    for _ in range(20):
        if not tele.homing:
            break
        run(robot, tele, reader, 0.5)
    assert not tele.homing
    run(robot, tele, reader, 1.0)
    assert np.max(np.abs(robot.env.joint_state()[:6])) < np.radians(2.0)


def test_workspace_floor(rig):
    robot, tele, reader = rig
    run(robot, tele, reader, 1.5, stick=(0.0, -1.0))          # out over the table
    run(robot, tele, reader, 4.0, buttons={"STICK"})          # push down for a long time
    q = robot.env.joint_state()[:6]
    gap = tele.guard.table_gap(q)
    assert tele.config.table_margin - 0.005 < gap < tele.config.table_margin + 0.01   # stopped just above


# ---------------------------------------------------------------------- IMU
from rebotarm_joycon_teleop.imu import ImuIntegrator, body_to_world, world_delta  # noqa: E402
from rebotarm_joycon_teleop.kinematics import expm  # noqa: E402

UPRIGHT_ACC = np.array([1.0, 0.0, 0.0])  # body x up, face (body z) toward the user


def body_rot(world_axis, deg):
    """Body-frame relative rotation O for a world-frame rotation of an upright controller."""
    W = body_to_world(UPRIGHT_ACC)
    return W.T @ expm(np.radians(deg) * np.asarray(world_axis, float)) @ W


def test_world_delta_mapping():
    W = body_to_world(UPRIGHT_ACC)
    np.testing.assert_allclose(W, [[0, 0, -1], [0, 1, 0], [1, 0, 0]], atol=1e-9)
    fwd = np.array([1.0, 0, 0])
    # tip the top forward (world rotation about +y) -> a forward-pointing gripper tips down
    d = world_delta(np.eye(3), body_rot([0, 1, 0], 30), W)
    assert (d @ fwd)[2] < -0.45
    # drop yaw: twisting about the vertical has no effect
    d = world_delta(np.eye(3), body_rot([0, 0, 1], 30), W, yaw=False)
    np.testing.assert_allclose(d, np.eye(3), atol=1e-9)


def test_integrator_rate_and_bias():
    integ = ImuIntegrator()
    for _ in range(200):                      # 1 s still with a bias of (1, -0.5, 0.8) dps
        integ.update(UPRIGHT_ACC, (1.0, -0.5, 0.8), 0.005)
    np.testing.assert_allclose(integ.bias, [1.0, -0.5, 0.8], atol=0.05)
    O_before = integ.O.copy()
    for _ in range(200):                      # 90 dps about body x for 1 s (plus the bias)
        integ.update(UPRIGHT_ACC, (91.0, -0.5, 0.8), 0.005)
    ang = np.degrees(np.arccos(np.clip((np.trace(O_before.T @ integ.O) - 1) / 2, -1, 1)))
    assert abs(ang - 90) < 3


def test_imu_clutch_tips_gripper(imu_rig):
    robot, tele, reader = imu_rig
    run(robot, tele, reader, 1.0, buttons={"X"})                      # X = up in IMU mode
    p0, R0 = tcp(robot)
    run(robot, tele, reader, 1.5, buttons={"R"}, rot=lambda f: body_rot([0, 1, 0], 30 * min(1, 1.5 * f)))
    p1, R1 = tcp(robot)
    assert R1[2, 0] < R0[2, 0] - 0.35                                  # approach axis tipped down ~30 deg
    assert np.linalg.norm(p1 - p0) < 0.01                              # position held
    # release R, keep rotating the controller back: gripper must stay
    run(robot, tele, reader, 1.0, rot=lambda f: body_rot([0, 1, 0], 30 * (1 - f)))
    _, R2 = tcp(robot)
    assert np.degrees(np.arccos(np.clip(R2[:, 0] @ R1[:, 0], -1, 1))) < 2.0
    # re-engage from the new controller pose: relative, so no jump
    reader.O = np.eye(3)
    run(robot, tele, reader, 0.5, buttons={"R"})
    _, R3 = tcp(robot)
    assert np.degrees(np.arccos(np.clip(R3[:, 0] @ R1[:, 0], -1, 1))) < 2.0


def test_imu_mode_buttons_roll(imu_rig):
    robot, tele, reader = imu_rig
    run(robot, tele, reader, 1.0, buttons={"X"})
    _, R0 = tcp(robot)
    run(robot, tele, reader, 0.5, buttons={"Y"})                       # Y rolls in IMU mode too
    _, R1 = tcp(robot)
    assert np.degrees(np.arccos(np.clip(R1[:, 0] @ R0[:, 0], -1, 1))) < 3.0
    assert np.degrees(np.arccos(np.clip(R1[:, 1] @ R0[:, 1], -1, 1))) > 15.0
    run(robot, tele, reader, 0.5, buttons={"R", "A"})                  # and while the clutch is held
    _, R2 = tcp(robot)
    assert np.degrees(np.arccos(np.clip(R2[:, 1] @ R1[:, 1], -1, 1))) > 10.0


# ---------------------------------------------------------------------- emergency stop
def test_estop_freezes_ignores_input_and_releases(rig):
    robot, tele, reader = rig
    reader.hold(stick=(0.0, -1.0))
    for _ in range(15):                                                # moving forward
        tele.observe(robot.get_observation()); tele.step(reader.snapshot(), DT); robot.send_action(tele_action(tele))
    run(robot, tele, reader, 0.1, buttons={"HOME"})                    # e-stop
    assert tele.estopped
    q_stop = robot.env.joint_state()[:6].copy()
    run(robot, tele, reader, 1.0, stick=(0.0, -1.0), buttons={"X", "ZR"})  # all input ignored
    assert np.max(np.abs(robot.env.joint_state()[:6] - q_stop)) < np.radians(1.0)
    run(robot, tele, reader, 1.0, buttons={"HOME"})                    # 1 s hold: still stopped
    assert tele.estopped
    run(robot, tele, reader, 1.5, buttons={"HOME"})                    # >2 s total: released
    assert not tele.estopped
    run(robot, tele, reader, 0.5)                                      # letting go must not re-stop
    assert not tele.estopped
    p0, _ = tcp(robot)
    run(robot, tele, reader, 0.5, stick=(0.0, -1.0))                   # control is back
    assert tcp(robot)[0][0] - p0[0] > 0.02


def test_disconnect_latches_estop(rig):
    robot, tele, reader = rig
    tele.observe(robot.get_observation()); tele.get_action()
    reader.state.connected = False
    snap = reader.snapshot
    reader.snapshot = lambda: JoyConState(False)
    tele.get_action()
    assert tele.estopped
    reader.snapshot = snap
    reader.state.connected = True
    run(robot, tele, reader, 0.5, stick=(0.0, -1.0))                   # reconnected: still stopped
    assert tele.estopped


def test_observe_skips_missing_feedback(rig):
    robot, tele, reader = rig
    tele.ctrl.q = None
    obs = {f"{m}.pos": 0.0 for m in ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex",
                                      "wrist_yaw", "wrist_roll", "gripper"]}
    tele.observe(obs)
    assert tele.q is None                                              # all-zero = no feedback, not a pose


def _obs(arm_deg, grip=0.0):
    names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll"]
    o = {f"{m}.pos": v for m, v in zip(names, arm_deg)}
    o["gripper.pos"] = grip
    return o


def test_exact_zero_joint_is_a_valid_reading():
    tele = RebotJoyCon(RebotJoyConConfig(), reader=FakeReader())
    tele.observe(_obs([0.0, 0.0, 0.1, 0.0, -0.05, 0.0], grip=-0.1))   # arm parked at zero
    assert tele.q is not None


def test_expected_start_pose_gate():
    tele = RebotJoyCon(RebotJoyConConfig(expected_start_deg=[-0.6, 0.0, 0.1, 0.0, 0.0, -0.4]), reader=FakeReader())
    tele.observe(_obs([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))                  # matches within 3 deg -> ok
    assert tele.q is not None
    tele = RebotJoyCon(RebotJoyConConfig(expected_start_deg=[89.6, 0, 0, 0, 0, 0]), reader=FakeReader())
    tele.observe(_obs([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], grip=-0.1))      # pan feedback missing -> reject
    assert tele.q is None
    tele.observe(_obs([89.5, 0.0, 0.1, 0.0, 0.0, 0.0], grip=-0.1))
    assert tele.q is not None


def test_cli_parses_expected_start_deg():
    import draccus
    cfg = draccus.parse(config_class=RebotJoyConConfig, args=["--expected_start_deg=[-0.63,-0.05,0.09,-0.02,-0.05,-0.36]"])
    assert cfg.expected_start_deg == [-0.63, -0.05, 0.09, -0.02, -0.05, -0.36]



def test_wrist_pivot_turns_only_the_wrist(wrist_rig):
    robot, tele, reader = wrist_rig
    run(robot, tele, reader, 1.0, buttons={"X"})                      # up, away from the limits
    q0 = robot.env.joint_state()[:6].copy(); p0, R0 = tcp(robot)
    run(robot, tele, reader, 1.5, buttons={"R"}, rot=lambda f: body_rot([0, 1, 0], 30 * min(1, 1.5 * f)))
    q1 = robot.env.joint_state()[:6]; p1, R1 = tcp(robot)
    assert R1[2, 0] < R0[2, 0] - 0.35                                  # head tipped down ~30 deg
    assert np.max(np.abs(q1[:3] - q0[:3])) < np.radians(1.0)           # base / shoulder / elbow did not move
    assert np.linalg.norm(p1 - p0) > 0.03                              # the tip swung about the wrist
    run(robot, tele, reader, 1.0, buttons={"R"}, rot=lambda f: body_rot([0, 0, 1], 25 * f) @ body_rot([0, 1, 0], 30))
    q2 = robot.env.joint_state()[:6]
    assert np.max(np.abs(q2[:3] - q0[:3])) < np.radians(1.0)           # twisting also stays in the wrist
    p2, _ = tcp(robot)
    run(robot, tele, reader, 0.5, stick=(0.0, -1.0))                   # translation resumes after release
    assert tcp(robot)[0][0] - p2[0] > 0.02



def test_wrist_pivot_respects_table(wrist_rig):
    robot, tele, reader = wrist_rig
    run(robot, tele, reader, 3.0, buttons={"B"})                      # go down to the floor of the box
    run(robot, tele, reader, 2.0, buttons={"R"}, rot=lambda f: body_rot([0, 1, 0], 80 * f))  # tip hard down
    q = robot.env.joint_state()[:6]
    assert tele.guard.table_gap(q) > tele.config.table_margin - 0.005


def test_stick_and_updown_move_the_wrist_centre(wrist_rig):
    from rebotarm_joycon_teleop.kinematics import wrist_point
    robot, tele, reader = wrist_rig
    run(robot, tele, reader, 1.0, buttons={"X"})                      # up
    run(robot, tele, reader, 0.7, buttons={"B"})                      # B tips nothing in IMU mode: down
    run(robot, tele, reader, 1.0, buttons={"R"}, rot=lambda f: body_rot([0, 1, 0], 30 * f))  # head tipped down
    q0 = robot.env.joint_state()[:6].copy(); p0, R0 = tcp(robot); w0 = wrist_point(tele.kin, q0)
    run(robot, tele, reader, 1.0, stick=(0.0, -1.0))                  # forward
    q1 = robot.env.joint_state()[:6].copy(); p1, R1 = tcp(robot); w1 = wrist_point(tele.kin, q1)
    assert w1[0] - w0[0] > 0.06 and abs(w1[1] - w0[1]) < 0.01 and abs(w1[2] - w0[2]) < 0.01
    assert np.degrees(np.arccos(np.clip(R1[:, 0] @ R0[:, 0], -1, 1))) < 3.0   # head keeps its orientation
    assert np.max(np.abs(q1[3:] - q0[3:])) > np.radians(3.0)                  # ...because the wrist compensates
    run(robot, tele, reader, 1.0, buttons={"X"})                      # up moves the wrist centre up
    q2 = robot.env.joint_state()[:6]; w2 = wrist_point(tele.kin, q2); _, R2 = tcp(robot)
    assert w2[2] - w1[2] > 0.04 and abs(w2[0] - w1[0]) < 0.01
    assert np.degrees(np.arccos(np.clip(R2[:, 0] @ R0[:, 0], -1, 1))) < 3.0
    run(robot, tele, reader, 1.0, buttons={"R"}, stick=(-1.0, 0.0))   # stick works while the IMU clutch is held
    w3 = wrist_point(tele.kin, robot.env.joint_state()[:6])
    assert w3[1] - w2[1] > 0.05



def test_imu_does_not_roll_the_head(wrist_rig):
    robot, tele, reader = wrist_rig
    run(robot, tele, reader, 1.0, buttons={"X"})
    run(robot, tele, reader, 1.0, stick=(0.0, -1.0))
    _, R0 = tcp(robot)
    # lean the controller sideways (world rotation about forward x): with imu_roll off nothing rolls
    run(robot, tele, reader, 1.0, buttons={"R"}, rot=lambda f: body_rot([1, 0, 0], 30 * f))
    _, R1 = tcp(robot)
    assert np.degrees(np.arccos(np.clip(R1[:, 1] @ R0[:, 1], -1, 1))) < 3.0
    assert np.degrees(np.arccos(np.clip(R1[:, 0] @ R0[:, 0], -1, 1))) < 3.0
    # tip down + twist still work, and the fingers do not spin about the approach axis on the way
    reader.O = np.eye(3)
    run(robot, tele, reader, 0.1)
    run(robot, tele, reader, 1.5, buttons={"R"},
        rot=lambda f: body_rot([0, 0, 1], 25 * f) @ body_rot([0, 1, 0], 30 * f))
    _, R2 = tcp(robot)
    assert R2[2, 0] < R1[2, 0] - 0.3 and np.cross(R1[:, 0], R2[:, 0])[2] > 0.1
    # twist about the approach axis relative to the minimal swing: none
    from rebotarm_joycon_teleop.kinematics import expm as _expm
    ax = np.cross(R1[:, 0], R2[:, 0]); ang = np.arctan2(np.linalg.norm(ax), R1[:, 0] @ R2[:, 0])
    Rs = _expm(ax / np.linalg.norm(ax) * ang) @ R1
    assert np.degrees(np.arccos(np.clip(Rs[:, 1] @ R2[:, 1], -1, 1))) < 3.0



def test_y_rolls_head_left_seen_from_behind(wrist_rig):
    robot, tele, reader = wrist_rig
    run(robot, tele, reader, 1.0, buttons={"X"})
    _, R0 = tcp(robot)
    run(robot, tele, reader, 0.5, buttons={"Y"})               # left button
    _, R1 = tcp(robot)
    dR = R1 @ R0.T
    w = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
    assert w @ R0[:, 0] < -0.2   # negative about the forward approach axis = counter-clockwise from behind


def test_translation_stays_on_base_axes_after_head_turn(wrist_rig):
    """Regression (real arm, 12-25): after the head was turned, stick / up-down went off-axis because
    the controlled point sat behind the yaw joint. Now the head translates rigidly."""
    robot, tele, reader = wrist_rig
    run(robot, tele, reader, 1.0, buttons={"X"}); run(robot, tele, reader, 1.0, stick=(0.0, -1.0))
    run(robot, tele, reader, 0.6, buttons={"X"})
    run(robot, tele, reader, 1.5, buttons={"R"},
        rot=lambda f: body_rot([0, 0, 1], 45 * min(1, 1.5 * f)) @ body_rot([0, 1, 0], 45 * min(1, 1.5 * f)))
    run(robot, tele, reader, 0.3)
    for stick, buttons, axis, sign in [((0.0, -1.0), set(), 0, 1), ((-1.0, 0.0), set(), 1, 1),
                                       ((0.0, 0.0), {"X"}, 2, 1), ((1.0, 0.0), set(), 1, -1)]:
        p0, R0 = tele.kin.fk(tele.q)
        run(robot, tele, reader, 0.7, stick=stick, buttons=buttons)
        p1, R1 = tele.kin.fk(tele.q)
        d = p1 - p0
        assert sign * d[axis] > 0.03
        assert np.linalg.norm(np.delete(d, axis)) < 0.002          # no off-axis motion of the tip
        assert np.degrees(np.arccos(np.clip(R1[:, 0] @ R0[:, 0], -1, 1))) < 0.5


def test_real_table_settings_reach_down_to_the_table():
    """Real arm: base flush with the table (table_z=0, 5 mm margin, as teleop_joycon_real.sh sets).
    Pressing down must get the fingers to just above the table, also with the head kept level
    (the wrist pitch runs into its limit there; the head then tips a little instead of blocking)."""
    reader = FakeReader()
    tele = RebotJoyCon(RebotJoyConConfig(table_z=0.0, table_margin=0.005), reader=reader)
    tele.ctrl.reset_to(np.zeros(6), 0.0)

    def go(sec, **hold):
        reader.hold(**hold)
        for _ in range(int(sec * 30)):
            tele.step(reader.snapshot(), DT)
        reader.hold()
    go(1.0, buttons={"X"}); go(1.0, stick=(0.0, -1.0)); go(8.0, buttons={"B"})
    gap = tele.guard.table_gap(tele.q)
    assert 0.004 < gap < 0.012 and tele.p[2] < 0.03


class FakeFollower:
    """Stands in for seeed_b601_rs_follower: records actions; disconnect = its own safe zero."""

    def __init__(self, arm_deg):
        self.arm_deg = list(arm_deg)
        self.sent = []
        self.disconnected_after = None
        self.is_connected = True

    def get_observation(self):
        return _obs(self.arm_deg)

    def send_action(self, a):
        self.sent.append(a)

    def disconnect(self):
        self.disconnected_after = len(self.sent)
        self.is_connected = False


def test_exit_goes_home_before_the_follower_disconnects(monkeypatch):
    import lerobot_robot_rebot_sim as plugin

    monkeypatch.setattr(plugin.time, "sleep", lambda s: None)
    robot = FakeFollower([20.0, 60.0, 50.0, -10.0, 15.0, 5.0])
    tele = RebotJoyCon(RebotJoyConConfig(table_z=0.0, table_x_min=-10.0, table_margin=0.005),
                       reader=FakeReader())
    plugin._forward_observations(robot, tele)
    robot.get_observation()                      # syncs the teleop
    robot.disconnect()
    assert robot.disconnected_after == len(robot.sent) > 30   # path first, then the follower's own
    last = robot.sent[-1]
    assert all(abs(last[f"{m}.pos"]) < 1e-6 for m in ARM_NAMES)
    steps = [max(abs(b[f"{m}.pos"] - a[f"{m}.pos"]) for m in ARM_NAMES)
             for a, b in zip(robot.sent, robot.sent[1:])]
    assert max(steps) <= 40.0 / 30 + 1e-6               # home_speed_dps at 30 fps


ARM_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll"]
