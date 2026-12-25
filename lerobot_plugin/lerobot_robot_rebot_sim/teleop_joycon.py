"""Joy-Con teleop for the reBot B601-RS as a LeRobot teleoperator (`--teleop.type=rebot_joycon`).

The control logic (stick / buttons / IMU -> joint targets, table and self-collision checks,
emergency stop, collision-checked homing) lives in `rebotarm_joycon_teleop.controller`, shared
with the ROS 2 node; see that module for the full button map. This wrapper only converts units:

  observation `<joint>.pos` = motor degrees            -> controller joints in rad
  action      `<joint>.pos` = motor degrees / joint_directions (leader space, as rebot_arm_102_leader)
  gripper action units: motor deg = units * joint_directions['gripper']

The first robot observation sets the starting pose (installed by this package's hook), so the arm
does not jump. When lerobot-teleoperate / lerobot-record stop, the hook drives the arm home along
the collision-checked path before the follower's own disconnect (safe zero + disable) runs.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.teleoperators.teleoperator import Teleoperator
from rebotarm_joycon_teleop.controller import JoyConArmController, JoyConTeleopConfig

from .config import MOTOR_NAMES, _REAL

logger = logging.getLogger(__name__)
ARM = MOTOR_NAMES[:6]
GRIPPER = MOTOR_NAMES[6]


@TeleoperatorConfig.register_subclass("rebot_joycon")
@dataclass
class RebotJoyConConfig(TeleoperatorConfig, JoyConTeleopConfig):
    # Defaults for the MuJoCo grasp scene: raised table (z=0.10) starting 0.13 m in front of the base.
    # teleop_joycon_real.sh sets table_z=0 / table_margin=0.005 for an arm standing on the table.
    table_z: float = 0.10
    table_x_min: float = 0.13
    table_margin: float = 0.01
    max_joint_step_deg: float = 3.0           # per control step (90 deg/s at 30 Hz)
    gripper_speed: float = 90.0               # action units per second
    joint_directions: dict[str, float] = field(default_factory=lambda: dict(_REAL.joint_directions))
    joint_limits_deg: list[tuple[float, float]] = field(
        default_factory=lambda: [tuple(_REAL.joint_limits[m]) for m in ARM])
    # Start pose if the teleop is used without robot observations (outside lerobot-record /
    # lerobot-teleoperate). Off by default: on a real arm a guessed start pose would make it jump.
    start_without_observation: bool = False
    start_deg: list[float] = field(default_factory=lambda: [0.0] * 6)
    # On exit, drive the arm home along the collision-checked path before the follower disconnects.
    home_on_exit: bool = True

    def __post_init__(self):
        self.gripper_scale = float(self.joint_directions[GRIPPER])


class RebotJoyCon(Teleoperator):
    config_class = RebotJoyConConfig
    name = "rebot_joycon"

    def __init__(self, config: RebotJoyConConfig, reader=None):
        super().__init__(config)
        self.config = config
        self.ctrl = JoyConArmController(config, reader=reader)
        self._connected = False

    def __getattr__(self, name):
        # read-only view of the controller state (q, g, p, R, kin, guard, estopped, step, ...)
        ctrl = self.__dict__.get("ctrl")
        if ctrl is None:
            raise AttributeError(name)
        return getattr(ctrl, name)

    # ------------------------------------------------------------------ lerobot plumbing
    @cached_property
    def action_features(self) -> dict:
        return {f"{m}.pos": float for m in MOTOR_NAMES}

    @cached_property
    def feedback_features(self) -> dict:
        return {}

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def connect(self, calibrate: bool = True) -> None:
        self.ctrl.connect()
        self._connected = True

    def disconnect(self) -> None:
        self.ctrl.disconnect()
        self._connected = False

    def send_feedback(self, feedback: dict) -> None:
        pass

    # ------------------------------------------------------------------ units
    def observe(self, obs: dict) -> None:
        """Called with each robot observation (motor degrees)."""
        vals = [obs.get(f"{m}.pos") for m in ARM]
        if any(v is None for v in vals):
            return
        g = obs.get(f"{GRIPPER}.pos", 0.0) / self.config.joint_directions[GRIPPER]
        self.ctrl.observe(np.radians(vals), g)

    def q_to_action(self, q, g) -> dict[str, float]:
        d = self.config.joint_directions
        out = {f"{m}.pos": math.degrees(q[i]) / d[m] for i, m in enumerate(ARM)}
        out[f"{GRIPPER}.pos"] = float(g)
        return out

    def get_action(self) -> dict:
        if self.ctrl.q is None:
            if not self.config.start_without_observation:
                raise RuntimeError("rebot_joycon has no robot pose yet (no valid observation); refusing to "
                                   "send a guessed command. Set --teleop.start_without_observation=true only "
                                   "for a simulator.")
            self.ctrl.reset_to(np.radians(self.config.start_deg), self.config.gripper_closed_action)
        q, g = self.ctrl.tick()
        return self.q_to_action(q, g)

    def home_actions(self, fps: float = 30.0):
        """Actions along the collision-checked path from the measured (else commanded) pose to the
        folded zero pose, at `fps`; None if there is no pose or no checked path."""
        c = self.ctrl
        q_from = c._q_meas if c._q_meas is not None else c.q
        if q_from is None:
            return None
        traj = c.home_trajectory(1.0 / fps, q_from)
        if traj is None:
            return None
        g = c.g if c.g is not None else self.config.gripper_closed_action
        return [self.q_to_action(q, g) for q in traj]
