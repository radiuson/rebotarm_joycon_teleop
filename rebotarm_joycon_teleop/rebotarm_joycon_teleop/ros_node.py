"""ROS 2 node: Nintendo Joy-Con teleoperation of the reBot B601-RS through Seeed's reBotArmController.

Subscribes  /<ns>/joint_states (sensor_msgs/JointState)   measured arm joints, rad
            /<ns>/gripper/state (rebotarm_msgs/JointMotorState)  measured gripper, motor rad
            /<ns>/arm_status (rebotarm_msgs/ArmStatus)      only to warn when the arm is not enabled
Publishes   /<ns>/joint_position_target (sensor_msgs/JointState)  arm joints + "gripper", rad
            (needs the streaming-target patch for reBotArmController, see driver_patch/)

The node never enables or disables the motors (Seeed's driver enables them when it starts). It
waits for the first valid joint reading and starts from there, so nothing jumps. On Ctrl+C it
drives the arm home along a collision-checked path (home_on_exit) and leaves it enabled at the
folded zero pose; a second Ctrl+C stops at once. Stop this node before the driver: the driver's
shutdown runs its own safe_home, which is not collision-checked.
See controller.py for the button map and the safety checks.
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "disable")  # kinematics only, never renders

import dataclasses
import logging
import math
import signal
import time

import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import JointState

from .controller import JOINT_NAMES, JoyConArmController, JoyConTeleopConfig

try:
    from rebotarm_msgs.msg import ArmStatus, JointMotorState
except ImportError:  # pragma: no cover - only without the Seeed workspace
    ArmStatus = JointMotorState = None

# config fields that are not plain ROS parameters, with how they are declared
_NONE_AS = {"arm_xml": "", "wrist_z_min": -1.0}
_SKIP = {"button_labels", "joint_limits_deg"}


def _declare_config(node: Node) -> JoyConTeleopConfig:
    defaults = JoyConTeleopConfig()
    kwargs = {}
    for f in dataclasses.fields(JoyConTeleopConfig):
        if f.name in _SKIP:
            continue
        default = getattr(defaults, f.name)
        if f.name == "expected_start_deg":  # an empty list has no type: declare it explicitly
            value = node.declare_parameter(f.name, rclpy.Parameter.Type.DOUBLE_ARRAY).value
            kwargs[f.name] = [float(v) for v in value] if value is not None and len(value) else None
            continue
        if f.name in _NONE_AS:
            value = node.declare_parameter(f.name, _NONE_AS[f.name]).value
            if f.name == "arm_xml":
                kwargs[f.name] = value or None
            else:
                kwargs[f.name] = None if value < 0 else float(value)
            continue
        if isinstance(default, tuple):
            value = node.declare_parameter(f.name, [float(v) for v in default]).value
            kwargs[f.name] = tuple(float(v) for v in value)
        else:
            kwargs[f.name] = node.declare_parameter(f.name, default).value
    return JoyConTeleopConfig(**kwargs)


class _RosLogHandler(logging.Handler):
    """Show the controller's messages (sync, e-stop, ignored moves) in the ROS log."""

    def __init__(self, node: Node):
        super().__init__()
        self.ros = node.get_logger()

    def emit(self, record):
        text = self.format(record)
        if record.levelno >= logging.ERROR:
            self.ros.error(text)
        elif record.levelno >= logging.WARNING:
            self.ros.warn(text)
        else:
            self.ros.info(text)


class JoyConTeleopNode(Node):
    def __init__(self, reader=None):
        super().__init__("rebotarm_joycon_teleop")
        pkg_log = logging.getLogger("rebotarm_joycon_teleop")
        pkg_log.setLevel(logging.INFO)
        pkg_log.propagate = False
        if not any(isinstance(h, _RosLogHandler) for h in pkg_log.handlers):
            pkg_log.addHandler(_RosLogHandler(self))
        self.ns = str(self.declare_parameter("arm_namespace", "rebotarm").value).strip("/")
        self.rate_hz = float(self.declare_parameter("rate_hz", 30.0).value)
        self.home_on_exit = bool(self.declare_parameter("home_on_exit", True).value)
        self.config = _declare_config(self)
        self.ctrl = JoyConArmController(self.config, reader=reader)
        self.q_meas = None
        self.g_meas = None          # gripper, motor rad
        self.status = None
        self._t_start = time.monotonic()
        self._warned = set()
        self._t_last = None
        self.ticks = 0

        self.create_subscription(JointState, f"/{self.ns}/joint_states", self._on_joint_state,
                                 qos_profile_sensor_data)
        if JointMotorState is not None:
            self.create_subscription(JointMotorState, f"/{self.ns}/gripper/state", self._on_gripper,
                                     qos_profile_sensor_data)
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                 reliability=ReliabilityPolicy.RELIABLE)
            self.create_subscription(ArmStatus, f"/{self.ns}/arm_status", self._on_status, latched)
        self.pub = self.create_publisher(JointState, f"/{self.ns}/joint_position_target",
                                         QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))

        self.ctrl.connect()
        self.get_logger().info(f"Joy-Con connected; commanding /{self.ns} at {self.rate_hz:.0f} Hz")
        self.timer = self.create_timer(1.0 / self.rate_hz, self._tick)

    # ------------------------------------------------------------------ readings
    def _on_joint_state(self, msg: JointState) -> None:
        by_name = dict(zip(msg.name, msg.position))
        if all(n in by_name for n in JOINT_NAMES):
            self.q_meas = np.array([by_name[n] for n in JOINT_NAMES], float)
            self._observe()

    def _on_gripper(self, msg) -> None:
        self.g_meas = float(msg.position)

    def _on_status(self, msg) -> None:
        self.status = msg

    def _gripper_units(self) -> float:
        if self.g_meas is None:
            return 0.0
        return math.degrees(self.g_meas) / self.config.gripper_scale

    def _observe(self) -> None:
        if self.ctrl.needs_sync and self.g_meas is None and time.monotonic() - self._t_start < 1.0:
            return  # give the gripper state a moment so the start pose includes it
        self.ctrl.observe(self.q_meas, self._gripper_units())

    def _warn_once(self, key: str, text: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            self.get_logger().warn(text)

    # ------------------------------------------------------------------ control
    def _tick(self) -> None:
        if self.ctrl.needs_sync:
            if time.monotonic() - self._t_start > 2.0:
                hint = ""
                if self.q_meas is not None and np.all(self.q_meas == 0.0):
                    hint = (" (every joint reads exactly 0.0, which usually means no feedback; if the arm "
                            "really is exactly at zero, e.g. the fake driver, pass "
                            "-p expected_start_deg:=[0.0,0.0,0.0,0.0,0.0,0.0])")
                self._warn_once("sync", f"waiting for valid joint readings on /{self.ns}/joint_states{hint}")
            return
        if self.status is not None and not self.status.enabled:
            self._warn_once("enabled", f"arm is not enabled: call `ros2 service call /{self.ns}/enable "
                                       "std_srvs/srv/Trigger` when it is safe; commands are ignored until then")
        now = time.monotonic()
        dt = 1.0 / self.rate_hz if self._t_last is None else min(now - self._t_last, 0.1)
        self._t_last = now
        self.ticks += 1
        q, g = self.ctrl.tick(dt)  # integrate real elapsed time: timer jitter does not change speeds
        self._publish(q, g)

    def _publish(self, q, g) -> None:
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(JOINT_NAMES)
        msg.position = [float(v) for v in q]
        if self.g_meas is not None:  # the arm has a gripper
            msg.name.append("gripper")
            msg.position.append(math.radians(g * self.config.gripper_scale))
        self.pub.publish(msg)

    def go_home(self) -> None:
        """Shutdown: follow the checked home path from the current command (or measured pose)."""
        if self.ctrl.needs_sync:
            return
        q_from = self.ctrl.q
        traj = self.ctrl.home_trajectory(1.0 / self.rate_hz, q_from=q_from)
        if traj is None:
            self.get_logger().warn("no collision-free home path from here; the arm keeps its last target")
            return
        self.get_logger().info(f"going home ({len(traj) / self.rate_hz:.1f} s); Ctrl+C again to stop here")
        g = self.ctrl.g
        try:
            for q in traj:
                self._publish(q, g)
                time.sleep(1.0 / self.rate_hz)
        except KeyboardInterrupt:
            self.get_logger().warn("stopped on the way home; the arm holds its last target")
            return
        self.get_logger().info(f"home reached; the arm is still enabled. Disable it with "
                               f"`ros2 service call /{self.ns}/disable std_srvs/srv/Trigger`, "
                               f"then stop the driver")


def main(args=None) -> None:
    # Ctrl+C must reach us as KeyboardInterrupt (to drive home first), also when the process was
    # started in the background, where SIGINT is inherited as ignored
    signal.signal(signal.SIGINT, signal.default_int_handler)
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = None
    try:
        node = JoyConTeleopNode()
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        try:
            executor.spin()
        except KeyboardInterrupt:
            if node.home_on_exit:
                node.go_home()
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.ctrl.disconnect()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
