"""Write the follower's calibration file WITHOUT re-zeroing the motors.

The official first-connect calibration disables the motors, asks you to put the arm in its zero
pose and then calls set_zero_position() on every motor. On this arm the factory zero is already
right (all joints read within a couple of degrees of 0 in the zero pose), so this script only
checks that, and writes the same file calibrate() would write (id, drive_mode 0, offset 0,
range -90..90), keeping the factory zero.

  python real/make_calibration.py [--id rebot_follower] [--tol 5]
Read-only on the bus (parameter reads); refuses unless every joint is within --tol of zero.
"""
import argparse
import math
import sys

from lerobot.motors import MotorCalibration
from motorbridge import Controller

from lerobot_robot_seeed_b601 import SeeedB601RSFollower, SeeedB601RSFollowerConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", default="rebot_follower")
    ap.add_argument("--channel", default="can0")
    ap.add_argument("--tol", type=float, default=5.0)
    args = ap.parse_args()
    cfg = SeeedB601RSFollowerConfig(port=args.channel, id=args.id)
    bus = Controller(channel=args.channel)
    motors = {n: bus.add_robstride_motor(s, r, SeeedB601RSFollower.motor_model_mapping[n])
              for n, (s, r) in cfg.motor_can_ids.items()}
    try:
        deg = {n: math.degrees(m.robstride_get_param_f32(0x7019, 300)) for n, m in motors.items()}
    finally:
        for m in motors.values():
            m.close()
        bus.close()
    bad = {n: round(v, 1) for n, v in deg.items() if abs(v) > args.tol}
    print("joint angles (deg):", {n: round(v, 1) for n, v in deg.items()})
    if bad:
        print(f"not in the zero pose (|angle| > {args.tol} deg): {bad}\n"
              "Move the arm by hand to the zero (folded, base facing forward, gripper closed) pose and rerun.")
        sys.exit(1)
    robot = SeeedB601RSFollower(cfg)  # constructing it does not touch the bus
    robot.calibration = {n: MotorCalibration(id=s, drive_mode=0, homing_offset=0, range_min=-90, range_max=90)
                         for n, (s, _) in cfg.motor_can_ids.items()}
    robot.calibration_fpath.parent.mkdir(parents=True, exist_ok=True)
    robot._save_calibration()
    print("calibration written (factory zero kept):", robot.calibration_fpath)


if __name__ == "__main__":
    main()
