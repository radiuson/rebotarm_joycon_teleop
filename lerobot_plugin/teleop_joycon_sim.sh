#!/usr/bin/env bash
# Drive the MuJoCo twin with a Joy-Con (right by default; --teleop.side=left) through the stock lerobot-teleoperate CLI.
# A MuJoCo window shows the arm. Ctrl+C to quit. Extra args are passed to lerobot-teleoperate,
# e.g. --teleop.lin_speed_mps=0.05
set -euo pipefail
export MUJOCO_GL=glfw   # the viewer needs a desktop display
exec lerobot-teleoperate \
  --robot.type=rebot_b601_rs_sim --robot.viewer=true --robot.sim_cameras='{}' \
  --teleop.type=rebot_joycon --fps=30 --display_data=false "$@"
