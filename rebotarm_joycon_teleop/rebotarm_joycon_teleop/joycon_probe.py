"""Print Joy-Con events live, to check the button / stick / IMU mapping.
  python3 -m rebotarm_joycon_teleop.joycon_probe [seconds=60] [--left]"""
import sys
import time

from .joycon_input import JoyConReader

def main():
    nums = [a for a in sys.argv[1:] if not a.startswith("--")]
    dur = float(nums[0]) if nums else 60
    r = JoyConReader("left" if "--left" in sys.argv else "right")
    r.start()
    print(f"waiting for {r.name}... press any button on it to wake it", flush=True)
    if not r.wait_connected(dur):
        print("not connected"); return
    print("connected; press buttons / move the stick / tilt it", flush=True)
    t0, last, last_imu, held = time.time(), (0.0, 0.0), 0.0, set()
    while time.time() - t0 < dur:
        s = r.snapshot()
        t = time.time() - t0
        if s.buttons != held:
            print(f"{t:6.2f} held {sorted(s.buttons)}", flush=True); held = s.buttons
        if max(abs(s.stick[0] - last[0]), abs(s.stick[1] - last[1])) > 0.25:
            print(f"{t:6.2f} stick x={s.stick[0]:+.2f} y={s.stick[1]:+.2f}", flush=True); last = s.stick
        if t - last_imu > 1.0:
            last_imu = t
            print(f"{t:6.2f} acc(g) {[round(v, 2) for v in s.acc_g]} gyro(dps) {[round(v, 1) for v in s.gyro_dps]}"
                  f"{'' if s.connected else '  [disconnected]'}", flush=True)
        time.sleep(0.02)
    r.stop()

if __name__ == "__main__":
    main()
