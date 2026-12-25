"""Controller tests on the kinematic model with a scripted Joy-Con (no hardware, no ROS).
Needs the RS model: REBOTARM_RS_MJCF or a sourced workspace with rebotarm_mujoco_rs.
  python3 -m pytest test/test_controller.py -q"""
import numpy as np
import pytest

from rebotarm_joycon_teleop.controller import JoyConArmController, JoyConTeleopConfig
from rebotarm_joycon_teleop.imu import body_to_world
from rebotarm_joycon_teleop.joycon_input import JoyConState
from rebotarm_joycon_teleop.kinematics import expm, wrist_point
from rebotarm_joycon_teleop.model import find_arm_xml

try:
    find_arm_xml()
except FileNotFoundError as exc:  # pragma: no cover
    pytest.skip(str(exc), allow_module_level=True)

DT = 1 / 30
UPRIGHT_ACC = np.array([1.0, 0.0, 0.0])  # body x up, face (body z) toward the user


class FakeReader:
    name = "fake Joy-Con"

    def __init__(self):
        self.state = JoyConState(connected=True)
        self._edges = set()
        self.O = np.eye(3)
        self.acc = UPRIGHT_ACC.copy()

    def start(self): pass
    def stop(self): pass
    def wait_connected(self, t): return True

    def hold(self, buttons=(), stick=(0.0, 0.0)):
        new = set(buttons)
        self._edges |= new - self.state.buttons
        self.state.buttons, self.state.stick = new, stick

    def snapshot(self):
        s = JoyConState(self.state.connected, set(self.state.buttons), set(self._edges), self.state.stick,
                        imu_O=self.O.copy(), imu_acc=self.acc.copy(), imu_ready=True)
        self._edges.clear()
        return s


def body_rot(world_axis, deg):
    """Body-frame relative rotation for a world-frame rotation of an upright controller."""
    W = body_to_world(UPRIGHT_ACC)
    return W.T @ expm(np.radians(deg) * np.asarray(world_axis, float)) @ W


@pytest.fixture
def rig():
    reader = FakeReader()
    c = JoyConArmController(JoyConTeleopConfig(), reader=reader)
    c.observe(np.zeros(6) + 1e-4, 0.0)
    return c, reader


def run(c, reader, seconds, rot=None, **hold):
    reader.hold(**hold)
    n = int(round(seconds / DT))
    for i in range(n):
        if rot is not None:
            reader.O = rot((i + 1) / n)
        c.tick(DT)
    reader.hold()


def ang(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))


def test_start_gating():
    c = JoyConArmController(JoyConTeleopConfig(expected_start_deg=[0, 10, 10, 0, 0, 0]), reader=FakeReader())
    c.observe(np.radians([0, 30, 10, 0, 0, 0]), 0.0)      # disagrees with the pre-read pose
    assert c.needs_sync
    c.observe(np.radians([0.5, 10.4, 9.8, 0, 0, 0]), 0.0)
    assert not c.needs_sync
    c2 = JoyConArmController(JoyConTeleopConfig(), reader=FakeReader())
    c2.observe(np.zeros(6), 0.0)                           # all exactly zero: no feedback
    assert c2.needs_sync
    with pytest.raises(RuntimeError):
        c2.tick(DT)


def test_nothing_pressed_holds(rig):
    c, reader = rig
    q0 = c.q.copy()
    run(c, reader, 1.0)
    assert np.allclose(c.q, q0)


def test_translation_on_base_axes_after_head_turn(rig):
    c, reader = rig
    run(c, reader, 1.0, buttons={"X"}); run(c, reader, 1.0, stick=(0.0, -1.0)); run(c, reader, 0.6, buttons={"X"})
    run(c, reader, 1.5, buttons={"R"},
        rot=lambda f: body_rot([0, 0, 1], 45 * min(1, 1.5 * f)) @ body_rot([0, 1, 0], 45 * min(1, 1.5 * f)))
    assert c.R[2, 0] < -0.4                                 # head tipped down and turned
    for stick, buttons, axis, sign in [((0.0, -1.0), set(), 0, 1), ((-1.0, 0.0), set(), 1, 1),
                                       ((0.0, 0.0), {"X"}, 2, 1), ((1.0, 0.0), set(), 1, -1),
                                       ((0.0, 1.0), set(), 0, -1), ((0.0, 0.0), {"B"}, 2, -1)]:
        p0, R0 = c.kin.fk(c.q)
        run(c, reader, 0.7, stick=stick, buttons=buttons)
        p1, R1 = c.kin.fk(c.q)
        d = p1 - p0
        assert sign * d[axis] > 0.03
        assert np.linalg.norm(np.delete(d, axis)) < 0.002
        assert ang(R1[:, 0], R0[:, 0]) < 0.5


def test_imu_turns_only_the_wrist_and_never_rolls(rig):
    c, reader = rig
    run(c, reader, 1.0, buttons={"X"}); run(c, reader, 1.0, stick=(0.0, -1.0))
    q0, R0 = c.q.copy(), c.R.copy()                         # head level, pointing forward
    run(c, reader, 1.0, buttons={"R"}, rot=lambda f: body_rot([1, 0, 0], 30 * f))   # lean sideways
    assert ang(c.R[:, 1], R0[:, 1]) < 3.0 and ang(c.R[:, 0], R0[:, 0]) < 3.0       # = roll: ignored
    reader.O = np.eye(3); run(c, reader, 0.1)
    run(c, reader, 1.5, buttons={"R"}, rot=lambda f: body_rot([0, 1, 0], 30 * min(1, 1.5 * f)))
    assert c.R[2, 0] < R0[2, 0] - 0.35                      # tipped down
    assert np.max(np.abs(c.q[:3] - q0[:3])) < 1e-9          # base / shoulder / elbow did not move


def test_y_rolls_counter_clockwise_seen_from_behind(rig):
    c, reader = rig
    run(c, reader, 1.0, buttons={"X"})
    R0 = c.R.copy()
    run(c, reader, 0.5, buttons={"Y"})
    dR = c.R @ R0.T
    w = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
    assert w @ R0[:, 0] < -0.2


def test_gripper_toggle(rig):
    c, reader = rig
    run(c, reader, 0.1, buttons={"ZR"}); run(c, reader, 1.0)
    assert c.g == pytest.approx(c.config.gripper_open_action)
    run(c, reader, 0.1, buttons={"ZR"}); run(c, reader, 1.0)
    assert c.g == pytest.approx(c.config.gripper_closed_action)


def test_reaches_down_to_the_table(rig):
    c, reader = rig
    run(c, reader, 1.0, buttons={"X"}); run(c, reader, 1.0, stick=(0.0, -1.0)); run(c, reader, 8.0, buttons={"B"})
    gap = c.guard.table_gap(c.q)
    assert c.config.table_margin - 0.001 < gap < c.config.table_margin + 0.008
    run(c, reader, 1.0, stick=(0.0, -1.0))                  # and slides along it
    assert c.guard.table_gap(c.q) > c.config.table_margin - 0.001


def test_estop_freezes_and_releases(rig):
    c, reader = rig
    run(c, reader, 0.5, buttons={"X"})
    c.observe(c.q + 0.01, 0.0)                              # measured pose (slightly sagged)
    q_meas = c._q_meas.copy()
    run(c, reader, 0.1, buttons={"HOME"})
    assert c.estopped and np.allclose(c.q, q_meas)
    run(c, reader, 1.0, stick=(0.0, -1.0))
    assert np.allclose(c.q, q_meas)                        # input ignored
    run(c, reader, 2.5, buttons={"HOME"})
    assert not c.estopped
    run(c, reader, 0.5, stick=(0.0, -1.0))
    assert not np.allclose(c.q, q_meas)


def test_disconnect_latches_estop(rig):
    c, reader = rig
    run(c, reader, 0.2)
    reader.state.connected = False
    c.tick(DT)
    assert c.estopped


def _random_valid_pose(c, rng):
    while True:
        q = rng.uniform(c.kin.lo, c.kin.hi)
        if c.guard.table_gap(q) > 0.02 and c.guard.clearance(q) > 0.01:
            return q


def test_home_path_is_collision_checked_and_reaches_zero():
    c = JoyConArmController(JoyConTeleopConfig(), reader=FakeReader())
    rng = np.random.default_rng(1)
    for _ in range(5):
        q0 = _random_valid_pose(c, rng)
        traj = c.home_trajectory(DT, q_from=q0)
        assert traj is not None
        assert np.max(np.abs(traj[-1])) < 1e-9
        steps = np.abs(np.diff(np.vstack([q0] + traj), axis=0)).max(axis=1)
        assert steps.max() <= np.radians(c.config.home_speed_dps) * DT + 1e-9
        for q in traj:
            if np.max(np.abs(q)) > np.radians(3):          # the last degrees settle onto the rest contact
                assert c.guard.clearance(q) > 0.003
            assert c.guard.table_gap(q) > c.config.table_margin - 1e-3


def test_home_path_keeps_the_gripper_level_after_raising():
    """After the vertical lift, the gripper points horizontally (no pitch, yaw or roll) all the way
    home, also from a pose where the wrist alone cannot level it (elbow bent far past the shoulder)."""
    c = JoyConArmController(JoyConTeleopConfig(), reader=FakeReader())
    rng = np.random.default_rng(2)
    poses = [_random_valid_pose(c, rng) for _ in range(4)]
    poses.append(np.radians([30.0, 20.0, 140.0, 10.0, 20.0, 30.0]))   # q2 - q3 = -120 deg
    for q0 in poses:
        wps = c.plan_home(q0)
        labels = [lbl for _, lbl in wps]
        assert "level gripper + base to 0" in labels
        i = labels.index("level gripper + base to 0")
        path = [w for w, _ in wps[i:]]
        for qa, qb in zip(path, path[1:]):
            for s in np.linspace(0, 1, 11):
                q = qa + s * (qb - qa)
                _, R = c.kin.fk(q)
                assert abs(R[2, 0]) < 1e-6                      # approach axis horizontal
                assert abs(q[4]) < 1e-9 and abs(q[5]) < 1e-9    # no wrist yaw, no roll


def test_plus_goes_home_and_can_be_cancelled(rig):
    c, reader = rig
    run(c, reader, 1.0, buttons={"X"}); run(c, reader, 1.0, stick=(0.0, -1.0))
    run(c, reader, 0.1, buttons={"PLUS"})
    assert c.homing
    run(c, reader, 0.5)
    run(c, reader, 0.1, buttons={"PLUS"})                   # cancel
    assert not c.homing
    q_stop = c.q.copy()
    run(c, reader, 0.5)
    assert np.allclose(c.q, q_stop)
    run(c, reader, 0.1, buttons={"PLUS"}); run(c, reader, 15.0)
    assert not c.homing and np.max(np.abs(c.q)) < 1e-9
