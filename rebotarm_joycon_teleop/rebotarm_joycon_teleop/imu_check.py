"""Check the Joy-Con gyro axes against the accelerometer (no robot needed).

  python3 -m rebotarm_joycon_teleop.imu_check [seconds=15] [--left]  # record + analyse
  python3 -m rebotarm_joycon_teleop.imu_check --file imu_raw.npz    # re-analyse a recording

Tilt / twist the controller slowly in all directions. Over many 0.5 s windows the gyro is
integrated (under every axis order and sign) to predict how gravity turns in the body frame,
and compared with the accelerometer. Short windows make a wrong bias estimate harmless.
The right mapping is the identity order with signs (1, 1, 1) and a median error of a few degrees.
"""
import itertools
import sys
import time

import numpy as np

from .imu import _expm
from .joycon_input import JoyConReader

RAW = "imu_raw_left.npz" if "--left" in __import__("sys").argv else "imu_raw.npz"


def record(dur):
    r = JoyConReader("left" if "--left" in sys.argv else "right")
    rec = []
    orig = r.imu.update

    def tap(acc, gyro, dt):
        rec.append(np.r_[acc, gyro, dt])
        orig(acc, gyro, dt)

    r.imu.update = tap
    r.start()
    print(f"waiting for {r.name}... press a button on it", flush=True)
    if not r.wait_connected(60):
        print("not connected"); sys.exit(1)
    time.sleep(0.5); rec.clear()
    print(f"tilt / twist it slowly in all directions for {dur:.0f} s", flush=True)
    time.sleep(dur)
    r.stop()
    a = np.array(rec)
    np.savez(RAW, acc=a[:, :3], gyro=a[:, 3:6], dt=a[:, 6])
    print(f"saved {len(a)} samples -> {RAW}")
    return a[:, :3], a[:, 3:6], a[:, 6]


def analyse(acc, gyro, dt, win_s=0.5):
    rate = 1 / np.median(dt[dt > 0])
    n = int(win_s * rate)
    still = np.array([gyro[i:i + n].std(0).max() < 1.5 for i in range(0, len(gyro) - n, n)])
    bias = (np.concatenate([gyro[i * n:(i + 1) * n] for i in np.flatnonzero(still)]).mean(0)
            if still.any() else np.median(gyro, 0))
    print(f"{len(acc)} samples at ~{rate:.0f} Hz, still windows {still.sum()}, bias (dps) {np.round(bias, 2)}")
    good = np.abs(np.linalg.norm(acc, axis=1) - 1) < 0.06
    starts = [i for i in range(0, len(acc) - n, n // 2) if good[i] and good[i + n]]
    res = []
    for perm in itertools.permutations(range(3)):
        for sign in itertools.product([1, -1], repeat=3):
            errs, rots = [], []
            for i in starts:
                O = np.eye(3)
                for k in range(i, i + n):
                    w = (gyro[k] - bias)[list(perm)] * sign
                    O = O @ _expm(np.radians(w) * dt[k])
                a0 = acc[i] / np.linalg.norm(acc[i]); a1 = acc[i + n] / np.linalg.norm(acc[i + n])
                turned = np.degrees(np.arccos(np.clip(a0 @ a1, -1, 1)))
                if turned < 10:   # window without enough tilt says nothing
                    continue
                errs.append(np.degrees(np.arccos(np.clip((O.T @ a0) @ a1, -1, 1))))
                rots.append(turned)
            if errs:
                res.append((float(np.median(errs)), perm, sign, len(errs), float(np.median(rots))))
    res.sort()
    for e, p, s, m, r in res[:5]:
        print(f"  axis order {p} sign {s}: median error {e:5.1f} deg over {m} windows (median tilt {r:.0f} deg)")
    return res


def main():
    if "--file" in sys.argv:
        d = np.load(sys.argv[sys.argv.index("--file") + 1])
        acc, gyro, dt = d["acc"], d["gyro"], d["dt"]
    else:
        nums = [a for a in sys.argv[1:] if not a.startswith("--")]
        dur = float(nums[0]) if nums else 15
        acc, gyro, dt = record(dur)
    res = analyse(acc, gyro, dt)
    if res:
        print("best:", res[0][1], res[0][2])


if __name__ == "__main__":
    main()
