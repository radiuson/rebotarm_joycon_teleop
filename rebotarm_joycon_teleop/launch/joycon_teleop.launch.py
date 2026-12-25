"""ros2 launch rebotarm_joycon_teleop joycon_teleop.launch.py [arm_namespace:=rebotarm] [side:=right]
[table_z:=0.0] [params_file:=...]"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    params_file = LaunchConfiguration("params_file")
    return LaunchDescription([
        DeclareLaunchArgument("arm_namespace", default_value="rebotarm"),
        DeclareLaunchArgument("side", default_value="right"),
        DeclareLaunchArgument("table_z", default_value="0.0"),
        DeclareLaunchArgument(
            "params_file",
            default_value=PathJoinSubstitution(
                [FindPackageShare("rebotarm_joycon_teleop"), "config", "joycon_teleop.yaml"]),
        ),
        Node(
            package="rebotarm_joycon_teleop",
            executable="joycon_teleop",
            name="rebotarm_joycon_teleop",
            output="screen",
            emulate_tty=True,
            sigterm_timeout="30",  # Ctrl+C: give the node time to drive the arm home
            parameters=[
                params_file,
                {
                    "arm_namespace": LaunchConfiguration("arm_namespace"),
                    "side": LaunchConfiguration("side"),
                    "table_z": LaunchConfiguration("table_z"),
                },
            ],
        ),
    ])
