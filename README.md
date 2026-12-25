# rebotarm_joycon_teleop

Teleoperate the Seeed **reBot Arm B601-RS** with one Nintendo Joy-Con: the stick moves the gripper head, the Joy-Con's IMU points it, and buttons work the gripper, an emergency stop and a collision-checked return home.

[中文说明](README_zh.md)

This is an unofficial community project. It is not affiliated with Seeed Studio or Nintendo.

**Tested on a real arm** (December 2026). The ROS 2 node ran on a reBot Arm B601-RS with:

- Ubuntu 24.04 (kernel 6.17) and ROS 2 Jazzy;
- reBotArmController_ROS2 `main` with its PR #7 merged, plus the patch from `driver_patch/`;
- a PEAK PCAN-USB adapter at 1 Mbit/s;
- a left Joy-Con.

Checked on the arm: stick and up/down directions, going home with Minus (gripper kept level), and the Ctrl+C exit (home, disable, stop the driver). Not yet tried on the real arm: the right Joy-Con with the ROS node, and the LeRobot plugin in this repository. An earlier version of the same controller has been used on the real arm through LeRobot.

The repository holds three parts:

| Folder | What it is |
|---|---|
| [`rebotarm_joycon_teleop/`](rebotarm_joycon_teleop) | ROS 2 (Jazzy) package. It drives the arm through Seeed's ROS 2 driver ([reBotArmController_ROS2](https://github.com/Seeed-Projects/reBotArmController_ROS2)). The control core in it has no ROS dependency. |
| [`driver_patch/`](driver_patch) | A small patch for Seeed's driver. It adds a topic for streaming joint targets, which the ROS node needs. |
| [`lerobot_plugin/`](lerobot_plugin) | Optional. A LeRobot plugin with the same teleop as `--teleop.type=rebot_joycon`, plus a MuJoCo twin of the arm for recording datasets without hardware. |

## How it works

1. The node reads the Joy-Con through the Linux kernel's `hid_nintendo` driver (evdev). You don't need a DKMS driver or `joycond`.
2. It turns stick, buttons and IMU into a target pose for the gripper head. Inverse kinematics runs on the arm's MuJoCo model.
3. It checks every step against the table and against the arm hitting itself. Steps that fail the check are dropped.
4. It publishes all six joint targets plus the gripper to `/<ns>/joint_position_target` at 30 Hz. The patched driver tracks them with its own position loop and gravity compensation.

The node never enables or disables the motors. Note that Seeed's driver enables all motors as soon as it starts (see below).

## Requirements

- Ubuntu 24.04, ROS 2 Jazzy, and a Linux kernel with `hid_nintendo` (5.16 or newer).
- A built workspace of [reBotArmController_ROS2](https://github.com/Seeed-Projects/reBotArmController_ROS2) with the patch from `driver_patch/` applied. The arm model is taken from its `rebotarm_mujoco_rs` and `rebotarm_bringup` packages.
- A Joy-Con, left or right, paired over Bluetooth. Your user must be able to read `/dev/input/event*` (`sudo usermod -aG input $USER`, then log in again).
- Python packages for the system Python that ROS uses:
  ```bash
  sudo apt install python3-evdev python3-numpy
  python3 -m pip install --user --break-system-packages --no-deps mujoco==3.3.7
  ```
  `--no-deps` keeps the apt numpy. The node only needs MuJoCo's computation, not its viewer.

## Install

```bash
# 1. patch and rebuild Seeed's driver
cd ~/rebot_ros2_ws                        # your reBotArmController_ROS2 workspace
git apply /path/to/rebotarm_joycon_teleop/driver_patch/0001-*.patch
colcon build --symlink-install --packages-select rebotarmcontroller

# 2. build this package in its own workspace, on top of the driver's
mkdir -p ~/joycon_ws/src && cd ~/joycon_ws/src
git clone https://github.com/radiuson/rebotarm_joycon_teleop.git
cd ~/joycon_ws
source /opt/ros/jazzy/setup.bash && source ~/rebot_ros2_ws/install/setup.bash
colcon build --symlink-install --packages-select rebotarm_joycon_teleop
source install/setup.bash
```

See [`driver_patch/README.md`](driver_patch/README.md) for what the patch changes.

Check the Joy-Con before the first run:

```bash
ros2 run rebotarm_joycon_teleop joycon_probe 30     # buttons and stick directions (add --left for a left Joy-Con)
ros2 run rebotarm_joycon_teleop imu_check           # gyro axis signs; should print best: (1, 1, 1)
```

## Try it without the arm

Seeed's fake driver accepts the same topic. It starts at exactly zero in every joint. A real arm never reports that, so the node treats it as missing feedback. Pass the start pose explicitly:

```bash
ros2 launch rebotarm_bringup fake_rs_bringup.launch.py use_rviz:=true
ros2 run rebotarm_joycon_teleop joycon_teleop --ros-args \
  -p arm_namespace:=rebotarm_rs -p side:=right -p "expected_start_deg:=[0.0,0.0,0.0,0.0,0.0,0.0]"
```

## Run on the real arm

> **Starting Seeed's driver enables all motors.** As soon as `bringup.launch.py` connects, every motor is enabled and holds its current pose; no enable service call is needed. Clear the area around the arm before you start the driver.

```bash
# terminal 1: teleop (it waits for the driver)
ros2 launch rebotarm_joycon_teleop joycon_teleop.launch.py side:=right
# terminal 2: driver = motors on (see Seeed's README for CAN setup)
ros2 launch rebotarm_bringup bringup.launch.py model:=rs channel:=can0
```

- The node waits until it has valid joint feedback, then takes the measured pose as its starting target, so the arm does not jump.
- If the motors were disabled while the driver kept running, `ros2 service call /rebotarm/enable std_srvs/srv/Trigger` enables them again.
- Keep the power switch within reach. HOME is a software stop in the teleop loop.

### Stopping: teleop first, then the driver

1. Press Ctrl+C in the **teleop** terminal. The arm goes home along the collision-checked path (Ctrl+C again stops it where it is) and stays enabled at the folded zero pose.
2. Disable the motors: `ros2 service call /rebotarm/disable std_srvs/srv/Trigger`. Only do this at the home pose: disabled motors hold no torque, and the arm drops under its own weight.
3. Stop the driver (Ctrl+C in its terminal).

**Do not stop the driver first, or both at once.** On shutdown Seeed's driver runs its own `safe_home` from wherever the arm is, and that path is not collision-checked: folding with the wrist turned can drive the underside of the wrist into the upper arm. After step 2 the driver skips `safe_home`, because the motors are already disabled.

## Controls

Stand behind the robot and hold the Joy-Con upright: stick on top, buttons facing you. On a left Joy-Con, the button in brackets takes the place of the right Joy-Con's.

| Input | Action |
|---|---|
| Stick | Move the gripper head forward/back and left/right, horizontally, along the base axes |
| X / B (↑ / ↓) | Up / down |
| Hold R (L) | The head's pointing direction follows the Joy-Con's rotation since you pressed it: tip the top forward and the head tips down, twist and it turns. Release to freeze |
| Y / A (← / →) | Roll the head about its own axis |
| ZR (ZL) | Toggle the gripper open / closed |
| HOME (Capture) | **Emergency stop.** Freezes at the measured pose and ignores all input. Hold 2 s to release. Losing the Joy-Con also triggers it |
| PLUS (Minus) | Go home along a collision-checked path; press again to cancel |

The stick moves the head root, where the head meets the wrist, and keeps the head's orientation. The whole head therefore translates rigidly, whichever way the wrist is turned. When the current height cannot be kept, the head may rise or sink a little so that the move stays horizontal. Turning alone, without the stick, moves only the three wrist joints.

## Safety checks

Before each step is sent, the node checks:

- **Table:** the lowest point of every link and of the gripper stays `table_margin` (default 5 mm) above `table_z`. Use `table_z: 0.0` when the base stands on the table. If your table sits lower or higher than the base, set it in metres in the base frame.
- **Self-collision:** the wrist and gripper keep `self_margin` (5 mm) from the upper arm and base.
- **Joint limits and speed:** each control step is capped at `max_joint_step_deg` (2° at 30 Hz). The driver also rejects any target more than `joint_target_max_jump` (0.35 rad) from the measured position.
- **Workspace:** the tip stays inside a generous box. In practice the arm's reach is the limit.

A step that fails a check is dropped and the node logs the reason (throttled).

## Parameters

All parameters are in [`config/joycon_teleop.yaml`](rebotarm_joycon_teleop/config/joycon_teleop.yaml) and documented in [`controller.py`](rebotarm_joycon_teleop/rebotarm_joycon_teleop/controller.py). Common ones:

| Parameter | Default | Meaning |
|---|---|---|
| `arm_namespace` | `rebotarm` | Driver namespace (`rebotarm_rs` for the fake driver) |
| `side` | `right` | Which Joy-Con |
| `lin_speed_mps`, `z_speed_mps` | 0.06, 0.04 | Head speed |
| `rot_speed_dps` | 40 | Roll speed for Y / A |
| `table_z`, `table_margin` | 0.0, 0.005 | Table plane and clearance (m) |
| `imu`, `imu_gain` | true, 1.0 | IMU pointing on R/L, rotation ratio |
| `roll_sign` | -1 | Flip if Y / A roll the wrong way |
| `home_on_exit` | true | Ctrl+C drives home first |
| `expected_start_deg` | (unset) | Optional pose (deg) read independently before start; the first reading must match it within 3° |

## Using it without ROS

`rebotarm_joycon_teleop.controller.JoyConArmController` needs only numpy, evdev and mujoco. Feed it measured joint angles with `observe(q_rad, gripper)`, call `tick()` at your control rate, and send the returned `(q_rad, gripper)` to your arm. The LeRobot plugin in `lerobot_plugin/` is built this way. Outside a ROS workspace, set `REBOT_DEVARM_DIR` to a clone of [reBot-DevArm](https://github.com/Seeed-Projects/reBot-DevArm) so the arm model can be found.

## License

Apache-2.0. The arm models are loaded from Seeed's repositories at run time and are not included here.
