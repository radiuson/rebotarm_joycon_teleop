"""Close the B601-RS gripper to its zero (closed) position, moving ONLY the gripper motor.

The follower's connect() checks the gripper zero by pushing it closed with 0.3 N*m, which is too
weak to close a gripper that was left open, so connect() fails. This ramps the gripper target
down to 0 deg in MIT mode (gentle gains), then disables the motor again.
  python real/close_gripper.py [--speed 40] [--channel can0]
"""
import argparse
import math
import time

from motorbridge import Controller, Mode

GRIPPER_ID, HOST_ID = 7, 0xFD


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", default="can0")
    ap.add_argument("--speed", type=float, default=40.0, help="motor deg/s")
    ap.add_argument("--kp", type=float, default=12.0)   # follower's gripper_mit_kp
    ap.add_argument("--kd", type=float, default=0.3)
    ap.add_argument("--timeout", type=float, default=12.0)
    ap.add_argument("--max-lead", type=float, default=15.0,
                    help="target never leads the measured angle by more than this (deg): caps force ~kp*lead")
    args = ap.parse_args()
    bus = Controller(channel=args.channel)
    m = bus.add_robstride_motor(GRIPPER_ID, HOST_ID, "rs-00")
    try:
        start = math.degrees(m.robstride_get_param_f32(0x7019, 300))
        print(f"gripper at {start:.1f} deg")
        if abs(start) <= 3.0:
            print("already closed"); return
        m.ensure_mode(Mode.MIT)
        m.enable()
        tgt, t0, last, cur = start, time.time(), start, start
        stall_t = 0.0
        while time.time() - t0 < args.timeout:
            if start > 0:
                tgt = max(0.0, tgt - args.speed * 0.02, cur - args.max_lead)
            else:
                tgt = min(0.0, tgt + args.speed * 0.02, cur + args.max_lead)
            m.send_mit(math.radians(tgt), 0.0, args.kp, args.kd, 0.0)
            time.sleep(0.02)
            try:
                bus.poll_feedback_once()
            except Exception:
                pass
            st = m.get_state()
            if st is None:
                continue
            cur = math.degrees(st.pos)
            stall_t = stall_t + 0.02 if abs(cur - last) < 0.05 and abs(cur - tgt) > 5 else 0.0  # stuck
            last = cur
            if tgt == 0.0 and abs(cur) < 3.0:
                break
            if stall_t > 1.0:
                print(f"gripper stalled at {cur:.1f} deg (target {tgt:.1f}); stopping")
                break
        time.sleep(0.2)
        print(f"gripper now at {math.degrees(m.robstride_get_param_f32(0x7019, 300)):.1f} deg")
    finally:
        try:
            m.disable()
        except Exception:
            pass
        m.close()
        bus.close()


if __name__ == "__main__":
    main()
