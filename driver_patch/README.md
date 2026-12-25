# Driver patch: streaming joint targets

`0001-Add-a-streaming-joint-target-topic-for-teleoperation.patch` applies to
[reBotArmController_ROS2](https://github.com/Seeed-Projects/reBotArmController_ROS2) `main`
(tested on commit `4a2b31b`, and on top of its PR #7).

```bash
cd ~/rebot_ros2_ws
git apply --check /path/to/0001-*.patch && git apply /path/to/0001-*.patch
# or, to keep it as a commit: git am /path/to/0001-*.patch
colcon build --symlink-install --packages-select rebotarmcontroller
```

## What it adds

A topic `/<ns>/joint_position_target` (`sensor_msgs/JointState`):

- `joint1` to `joint6` in rad, plus an optional `gripper` in motor rad.
- Each message sets all six arm targets at once through the driver's own position loop with gravity compensation (`hardware.set_joint_position_target`), so a teleop can stream targets at 30 Hz. The gripper target is passed on only when it changes.

The driver's existing interfaces don't fit streaming. The per-joint `cmd/*` topics hold the other joints at their measured positions, so the arm sags. `FollowJointTrajectory` rejects a new goal while a trajectory is still running.

A message is ignored, with a throttled warning, when:

- the driver is in gravity compensation, safe homing or a running trajectory;
- the arm is not enabled or its position loop is not running;
- a joint is missing or not finite;
- any joint is more than `joint_target_max_jump` (new parameter, default 0.35 rad) from its measured position.

The topic never enables the motors. `FakeRsDriver` accepts the same topic, so you can test without hardware.

## Files

| File | Change |
|---|---|
| `rebotarmcontroller/joint_target_stream.py` | new: the subscriber and its checks |
| `rebotarmcontroller/rebotarm_controller.py` | creates it; parameter `joint_target_max_jump` |
| `rebotarmcontroller/fake_rs_driver.py` | same topic for the fake driver |
| `test/test_joint_target_stream.py` | new: unit tests (3) |
