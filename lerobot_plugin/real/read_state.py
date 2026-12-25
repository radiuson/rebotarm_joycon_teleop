"""Read-only: print the B601-RS joint angles (motor degrees) and the TCP pose they imply.
Reads RobStride parameter 0x7019 (mechPos); never enables a motor or sends a motion command.
  python real/read_state.py [--channel can0]
Exit code 0 if every motor answered and all joints are inside the follower's joint_limits."""
import argparse
import math
import sys

import numpy as np
from motorbridge import Controller

from rebotarm_joycon_teleop.kinematics import ArmKinematics
from lerobot_robot_seeed_b601 import SeeedB601RSFollower, SeeedB601RSFollowerConfig

MECH_POS = 0x7019


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", default="can0")
    ap.add_argument("--watch", action="store_true", help="print the base angle live (Ctrl+C to stop)")
    ap.add_argument("--target", type=float, default=None, help="with --watch: show the distance to this pan angle")
    args = ap.parse_args()
    if args.watch:
        return watch(args.channel, args.target)
    cfg = SeeedB601RSFollowerConfig(port=args.channel)
    bus = Controller(channel=args.channel)
    motors = {n: bus.add_robstride_motor(s, r, SeeedB601RSFollower.motor_model_mapping[n])
              for n, (s, r) in cfg.motor_can_ids.items()}
    deg, ok = {}, True
    try:
        for n, m in motors.items():
            try:
                deg[n] = math.degrees(m.robstride_get_param_f32(MECH_POS, 300))
            except Exception as e:
                deg[n] = None
                ok = False
                print(f"{n}: no answer ({e})")
    finally:
        for m in motors.values():
            m.close()
        bus.close()
    lim = cfg.joint_limits
    for n, v in deg.items():
        if v is None:
            continue
        inside = lim[n][0] - 2 <= v <= lim[n][1] + 2
        ok &= inside
        print(f"  {n:14s} {v:8.2f} deg   limits {lim[n]}{'' if inside else '   <-- OUTSIDE'}")
    arm = list(deg)[:6]
    if all(deg[n] is not None for n in arm):
        p, R = ArmKinematics().fk(np.radians([deg[n] for n in arm]))
        print(f"  TCP {np.round(p, 3)} m, approach axis {np.round(R[:, 0], 2)}")
        print(f"  max |joint| = {max(abs(deg[n]) for n in arm):.1f} deg from zero")
    sys.exit(0 if ok else 1)


def watch(channel, target=None):
    """Live base (shoulder_pan) angle while turning it by hand; motors stay disabled."""
    import time
    cfg = SeeedB601RSFollowerConfig(port=channel)
    bus = Controller(channel=channel)
    motors = {n: bus.add_robstride_motor(s, r, SeeedB601RSFollower.motor_model_mapping[n])
              for n, (s, r) in cfg.motor_can_ids.items()}
    print("turn the base by hand (seen from above: counter-clockwise lowers the angle); Ctrl+C to stop")
    try:
        while True:
            vals = []
            for n in ("shoulder_pan", "shoulder_lift", "elbow_flex"):
                try:
                    v = math.degrees(motors[n].robstride_get_param_f32(MECH_POS, 300))
                    vals.append(f"{n}={v:7.2f}")
                    if n == "shoulder_pan" and target is not None:
                        d = target - v
                        hint = "OK" if abs(d) <= 0.1 else ("turn clockwise (seen from above)" if d > 0 else "turn counter-clockwise")
                        vals.append(f"[to target {d:+.2f} deg: {hint}]")
                except Exception:
                    vals.append(f"{n}=  --  ")
            print("\r" + "  ".join(vals) + "      ", end="", flush=True)
            time.sleep(0.2)
    except KeyboardInterrupt:
        print()
    finally:
        for m in motors.values():
            m.close()
        bus.close()


if __name__ == "__main__":
    main()
