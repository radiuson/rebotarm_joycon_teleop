"""Nintendo Joy-Con teleoperation for the Seeed reBot Arm B601-RS (ROS 2 node + shared core)."""
import os

if "MUJOCO_GL" not in os.environ:
    # only kinematics and collision queries are used; without glfw, importing mujoco would fail
    try:
        import glfw  # noqa: F401
    except ImportError:
        os.environ["MUJOCO_GL"] = "disable"
