"""Configs for the simulated reBot B601-RS follower and the scripted-expert teleop.

Joint names, joint_directions and joint_limits are taken from the real
`seeed_b601_rs_follower` config so the recorded dataset has the same keys, units and
sign conventions as one recorded on the real arm:
  observation `<joint>.pos` = motor angle in degrees (no direction applied)
  action      `<joint>.pos` = leader/action space; motor deg = action * joint_directions
"""
from __future__ import annotations

from dataclasses import dataclass, field

from lerobot.robots.robot import RobotConfig
from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig

_REAL = SeeedB601RSFollowerConfig(port="unused-sim")  # defaults only; never connects
MOTOR_NAMES = list(_REAL.motor_can_ids.keys())


@RobotConfig.register_subclass("rebot_b601_rs_sim")
@dataclass
class RebotB601RSSimConfig(RobotConfig):
    # lerobot camera key -> MJCF camera name (rendered RGB, same shape for all)
    sim_cameras: dict[str, str] = field(
        default_factory=lambda: {"overhead": "overhead_rgb", "wrist": "wrist_rgb"}
    )
    width: int = 640
    height: int = 480

    # Task layout: target object body (red_cube / blue_block / yellow_cylinder) or "random".
    target: str = "red_cube"
    seed: int = 0
    # Arm pose at the start of every episode, motor degrees (real arm safe-zeros to 0).
    start_deg: list[float] = field(default_factory=lambda: [0.0] * 6)

    # Same conventions as the real follower.
    joint_directions: dict[str, float] = field(default_factory=lambda: dict(_REAL.joint_directions))
    joint_limits: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(_REAL.joint_limits))
    max_relative_target: float | None = None

    # Gripper: motor degrees [0, gripper_motor_max_deg] map linearly to the MJCF finger slide
    # [0, gripper_open_m]. ASSUMPTION, check against the real gripper stroke.
    gripper_motor_max_deg: float = 270.0
    gripper_open_m: float = 0.05

    # Optional: append each episode's layout to this JSONL file; replay layouts from one.
    layout_log: str | None = None
    replay_layouts: str | None = None
    replay_episode: int | None = None

    # Open a MuJoCo viewer window (needs a desktop display), e.g. to watch teleop.
    viewer: bool = False

    # rs_grasp_scene.xml from Seeed's reBot-DevArm; None: $REBOT_GRASP_SCENE or $REBOT_DEVARM_DIR
    scene_xml: str | None = None


@TeleoperatorConfig.register_subclass("rebot_sim_expert")
@dataclass
class RebotSimExpertConfig(TeleoperatorConfig):
    """Scripted pick-and-place expert that stands in for the leader arm in simulation.
    It drives the active `rebot_b601_rs_sim` robot and emits leader-space actions."""

    speed_min: float = 0.85
    speed_max: float = 1.15
    seed: int = 0
