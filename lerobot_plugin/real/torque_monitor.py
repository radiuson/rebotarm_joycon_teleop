"""Live per-motor torque / speed / temperature of the B601-RS, by LISTENING to the CAN bus.

Run it in a second terminal while lerobot-teleoperate / lerobot-record drives the arm. It opens a
raw SocketCAN socket and only receives: it never transmits, so it cannot disturb the control loop.
It decodes the RobStride type-2 feedback frames the motors send back for every command.

  python real/torque_monitor.py [--channel can0] [--hz 5]

Columns: angle (deg), speed (deg/s), torque (N*m) and % of the motor's peak torque, the torque the
URDF gravity model predicts at this pose (arm joints; static, no payload), driver temperature, and
fault bits. Measured minus gravity ~ what the motor spends on motion, friction or contact.
"""
from __future__ import annotations

import argparse
import math
import os
import socket
import struct
import sys
import time

import numpy as np

# RobStride MIT feedback scaling per model: (pos range rad, vel range rad/s, torque range N*m)
MODEL = {"rs-00": (4 * math.pi, 33.0, 14.0), "rs-06": (4 * math.pi, 50.0, 36.0)}
MOTORS = [  # (name, CAN id, model) as in lerobot_robot_seeed_b601
    ("shoulder_pan", 1, "rs-06"), ("shoulder_lift", 2, "rs-06"), ("elbow_flex", 3, "rs-06"),
    ("wrist_flex", 4, "rs-00"), ("wrist_yaw", 5, "rs-00"), ("wrist_roll", 6, "rs-00"), ("gripper", 7, "rs-00"),
]
CAN_EFF_FLAG, CAN_EFF_MASK = 0x80000000, 0x1FFFFFFF
FAULTS = ["uncal", "stall", "mag", "overtemp", "overcur", "undervolt"]  # status bits 21..16 (high->low)


def u2f(x, rng):
    return x / 65535.0 * 2 * rng - rng


def decode(can_id, data):
    """RobStride type-2 frame -> (motor_id, mode, faults, pos, vel, tau, temp) or None."""
    if not can_id & CAN_EFF_FLAG or len(data) < 8:
        return None
    eid = can_id & CAN_EFF_MASK
    if (eid >> 24) & 0x1F != 2:
        return None
    motor = (eid >> 8) & 0xFF
    faults = (eid >> 16) & 0x3F
    mode = (eid >> 22) & 0x3
    p, v, t, temp = struct.unpack(">HHHH", bytes(data[:8]))
    return motor, mode, faults, p, v, t, temp / 10.0


def gravity_fn():
    try:
        from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig
        from lerobot_robot_seeed_b601.gravity import compute_generalized_gravity, load_dynamics_model

        model = load_dynamics_model(urdf_path=SeeedB601RSFollowerConfig(port="x").gravity_urdf_path)
        qidx = [j.q_idx for j in model.joints if j.jtype in ("revolute", "continuous")]
        if len(qidx) != 6:
            return None

        def g(q6):
            q = np.zeros(model.nq)
            q[qidx] = q6
            return np.asarray(compute_generalized_gravity(model=model, q=q))[qidx]
        return g
    except Exception as e:  # monitor still works without it
        print("gravity model unavailable:", e)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", default="can0")
    ap.add_argument("--hz", type=float, default=5.0)
    args = ap.parse_args()
    s = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
    s.bind((args.channel,))
    s.settimeout(0.05)
    by_id = {cid: (name, MODEL[m]) for name, cid, m in MOTORS}
    latest: dict[int, tuple] = {}
    counts: dict[int, int] = {}
    grav = gravity_fn()
    peak: dict[int, float] = {}
    t_print = time.time()
    tty = sys.stdout.isatty()
    print("listening on", args.channel, "(receive only). Ctrl+C to quit.")
    try:
        while True:
            try:
                frame = s.recv(16)
                can_id, dlc = struct.unpack("=IB3x", frame[:8])
                d = decode(can_id, frame[8:8 + dlc])
                if d and d[0] in by_id:
                    name, (prng, vrng, trng) = by_id[d[0]]
                    _, mode, faults, p, v, t, temp = d
                    tau = u2f(t, trng)
                    latest[d[0]] = (math.degrees(u2f(p, prng)), math.degrees(u2f(v, vrng)), tau, trng, temp, faults, mode, time.time())
                    counts[d[0]] = counts.get(d[0], 0) + 1
                    peak[d[0]] = max(peak.get(d[0], 0.0), abs(tau))
            except socket.timeout:
                pass
            now = time.time()
            if now - t_print < 1.0 / args.hz:
                continue
            dt, t_print = now - t_print, now
            q6 = [latest.get(cid, (0,))[0] for _, cid, _ in MOTORS[:6]]
            gv = grav(np.radians(q6)) if grav and all(cid in latest for _, cid, _ in MOTORS[:6]) else None
            lines = [f"{'motor':14s} {'angle':>8s} {'speed':>8s} {'torque':>8s} {'%peak':>6s} {'max':>6s} "
                     f"{'gravity':>8s} {'temp':>6s} {'Hz':>5s}  faults"]
            for i, (name, cid, _) in enumerate(MOTORS):
                if cid not in latest:
                    lines.append(f"{name:14s} {'-- no feedback --':>40s}")
                    continue
                ang, vel, tau, trng, temp, faults, mode, ts = latest[cid]
                stale = now - ts > 0.5
                g = f"{gv[i]:+8.2f}" if gv is not None and i < 6 else f"{'':>8s}"
                fl = ",".join(n for k, n in enumerate(FAULTS) if faults & (1 << (5 - k))) or "-"
                hz = counts.get(cid, 0) / dt
                counts[cid] = 0
                lines.append(f"{name:14s} {ang:8.1f} {vel:8.1f} {tau:+8.2f} {abs(tau) / trng * 100:5.0f}% "
                             f"{peak[cid]:6.2f} {g} {temp:5.1f}C {hz:5.0f}  {fl}{'  (stale)' if stale else ''}")
            lines.append("torque in N*m; %peak of RS06 36 N*m / RS00 14 N*m; 'max' = largest |torque| seen")
            if tty:
                sys.stdout.write("\x1b[H\x1b[J" + "\n".join(lines) + "\n")
            else:
                sys.stdout.write("\n".join(lines) + "\n\n")
            sys.stdout.flush()
    except KeyboardInterrupt:
        pass
    finally:
        s.close()


if __name__ == "__main__":
    main()
