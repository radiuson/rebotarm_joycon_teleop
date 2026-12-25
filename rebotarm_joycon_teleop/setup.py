from glob import glob

from setuptools import find_packages, setup

package_name = "rebotarm_joycon_teleop"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.launch.py")),
        (f"share/{package_name}/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],  # numpy, evdev, mujoco: see README
    zip_safe=True,
    maintainer="radiuson",
    maintainer_email="radiuson@users.noreply.github.com",
    description="Nintendo Joy-Con teleoperation for the Seeed reBot Arm B601-RS.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "joycon_teleop = rebotarm_joycon_teleop.ros_node:main",
            "joycon_probe = rebotarm_joycon_teleop.joycon_probe:main",
            "imu_check = rebotarm_joycon_teleop.imu_check:main",
        ],
    },
)
