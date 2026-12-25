# LeRobot plugin: Joy-Con teleop and MuJoCo twin for the reBot B601-RS

This plugin is optional. It plugs into the stock `lerobot-teleoperate` / `lerobot-record` CLIs of [Seeed's LeRobot fork](https://github.com/Seeed-Projects/lerobot), which drives the arm directly over CAN, without ROS.

| Option | What it is |
|---|---|
| `--teleop.type=rebot_joycon` | Joy-Con teleop. It works with the real `seeed_b601_rs_follower` and with the twin below. The control logic is the shared core in `../rebotarm_joycon_teleop`, the same one the ROS node uses. |
| `--robot.type=rebot_b601_rs_sim` | MuJoCo twin on Seeed's `rs_grasp_scene`. Its observation and action keys, units, signs and limits match `seeed_b601_rs_follower`, so datasets recorded in sim and on the real arm have the same format. |
| `--teleop.type=rebot_sim_expert` | Scripted pick-and-place expert for the twin. It stands in for a leader arm when recording sim datasets. |

## Install

Use the Python environment where Seeed's LeRobot fork and `lerobot_robot_seeed_b601` are installed:

```bash
pip install -e ../rebotarm_joycon_teleop --no-deps   # shared core (needs numpy, evdev, mujoco)
pip install evdev mujoco
pip install -e .
git clone https://github.com/Seeed-Projects/reBot-DevArm.git ~/reBot-DevArm
export REBOT_DEVARM_DIR=~/reBot-DevArm               # arm model and grasp scene
```

## Joy-Con teleop

The controls and safety checks are those of the ROS node; see the [top-level README](../README.md#controls).

```bash
./teleop_joycon_sim.sh                  # twin with a MuJoCo window (needs a desktop)
./teleop_joycon_real.sh                 # real arm: read-only pre-check, then ENTER enables the motors
```

`teleop_joycon_real.sh` works like this:

1. It reads the joint angles without enabling anything (`real/read_state.py`).
2. It asks you to press ENTER before the follower enables the motors.
3. It passes the angles it read as `--teleop.expected_start_deg`, so the teleop starts only from a pose it has confirmed independently.

The script's limits are conservative: 6 cm/s, 2° per joint per step, and `--robot.max_relative_target=5`. It sets `table_z=0` for a base that stands on the table.

On exit (Ctrl+C), the plugin first drives the arm home along the collision-checked path. The follower then runs its own disconnect, which moves to zero and releases torque.

Plugin-specific options:

| Option | Default | Meaning |
|---|---|---|
| `--teleop.side` | `right` | `left` for a left Joy-Con |
| `--teleop.table_z`, `--teleop.table_x_min` | 0.10, 0.13 | Table plane of the sim scene. The real script sets 0.0. |
| `--teleop.home_on_exit` | true | Go home along the checked path before the follower disconnects |
| `--teleop.start_without_observation` | false | Sim only: start from `start_deg` without a robot reading |

## Recording in the twin

```bash
./record_sim.sh 10 red_cube                    # 10 episodes -> data/rebot_sim_red_cube_10ep
python verify_dataset.py --root data/rebot_sim_red_cube_10ep --sheet sheet.png
NO_CAMERA=1 ./record_sim.sh 10                 # joint states only, like a real arm without cameras
```

- `lerobot-record` never resets a scene by itself. The plugin wraps `record_loop` so that each recorded episode starts from a new layout. Real robots are not affected.
- The twin renders `overhead` and `wrist` cameras at 640×480. Rename them with `--robot.sim_cameras`.
- The gripper mapping (motor 0–270° to finger 0–0.05 m, linear) is an assumption. Check it against your gripper's stroke.

## Real-arm helpers (`real/`)

| Script | What it does |
|---|---|
| `read_state.py` | Read-only: joint angles and tip pose (parameter reads; never enables) |
| `make_calibration.py` | With the arm in its zero pose, write the follower's calibration file. It keeps the factory zero. |
| `close_gripper.py` | Close the gripper (moves only the gripper motor) |
| `torque_monitor.py` | Listen-only CAN monitor: torque per motor against the static gravity torque, temperature, faults |

## Tests

```bash
MUJOCO_GL=egl python -m pytest tests -q
```
