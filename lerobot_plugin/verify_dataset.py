"""Check a dataset recorded with lerobot-record (sim or real reBot B601-RS).

  python verify_dataset.py --root <dataset root> [--sheet out.png]

Checks: feature names match the real seeed_b601_rs_follower; frames decode; observation (motor deg)
tracks action * joint_directions (the follower's mapping); prints per-episode ranges.
"""
from __future__ import annotations

import argparse

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo-id", default="local/check")
    ap.add_argument("--sheet", default=None, help="save a contact sheet of camera frames")
    args = ap.parse_args()

    real = SeeedB601RSFollowerConfig(port="unused")  # defaults only, no connection
    names = [f"{m}.pos" for m in real.motor_can_ids]
    dirs = np.array([real.joint_directions[m] for m in real.motor_can_ids])
    lo = np.array([real.joint_limits[m][0] for m in real.motor_can_ids])
    hi = np.array([real.joint_limits[m][1] for m in real.motor_can_ids])

    ds = LeRobotDataset(args.repo_id, root=args.root)
    f = ds.meta.features
    assert f["observation.state"]["names"] == names, f["observation.state"]["names"]
    assert f["action"]["names"] == names, f["action"]["names"]
    cams = [k for k in f if k.startswith("observation.images.")]
    print(f"robot_type={ds.meta.robot_type} episodes={ds.meta.total_episodes} frames={ds.meta.total_frames} "
          f"fps={ds.meta.fps} cameras={cams}")
    print("feature names match seeed_b601_rs_follower: OK")

    hf = ds.hf_dataset.with_format("numpy")
    state = np.stack(hf["observation.state"])
    action = np.stack(hf["action"])
    ep = np.asarray(hf["episode_index"]).ravel()
    cmd_motor = np.clip(action * dirs, lo, hi)  # what the follower commands, motor degrees
    for e in np.unique(ep):
        s, c = state[ep == e], cmd_motor[ep == e]
        # tracking error of state vs the previous frame's command (one control period of lag)
        err = np.abs(s[1:] - c[:-1])
        print(f"ep {e}: {len(s)} frames | state min {np.round(s.min(0), 1)} max {np.round(s.max(0), 1)}")
        print(f"        median |state - prev cmd| per joint (deg): {np.round(np.median(err, 0), 2)}")
    out_of_lim = ((state < lo - 1) | (state > hi + 1)).sum(0)
    print("state frames outside real joint_limits (+-1 deg):", dict(zip(names, out_of_lim.tolist())))

    # decode a few frames from every camera
    idx = np.linspace(0, len(ds) - 1, 6).astype(int)
    imgs = []
    for i in idx:
        item = ds[int(i)]
        row = [(item[c].permute(1, 2, 0).numpy() * 255).astype(np.uint8) for c in cams]
        imgs.append(np.concatenate(row, 1))
    print(f"decoded {len(idx)} frames x {len(cams)} cameras, shape {imgs[0].shape}: OK")
    if args.sheet:
        import imageio.v3 as iio
        sheet = np.concatenate(imgs, 0)[::2, ::2]
        iio.imwrite(args.sheet, sheet)
        print("contact sheet ->", args.sheet)


if __name__ == "__main__":
    main()
