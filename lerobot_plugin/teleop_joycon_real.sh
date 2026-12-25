#!/usr/bin/env bash
# Joy-Con teleop of the REAL reBot B601-RS with conservative limits.
#   HOME = emergency stop (hold HOME 2 s to release)   PLUS = go home
#   Ctrl+C: the arm goes home along a collision-checked path, then the follower safe-zeros and
#           releases torque.
# Run it in the Python environment that has lerobot (Seeed fork) and this plugin installed.
# Extra args go to lerobot-teleoperate, e.g. --teleop.lin_speed_mps=0.05
# The real base stands flush on the table: table plane z=0, fingertips stop 5 mm above it.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-python}"
ID=rebot_follower
CAL="$HOME/.cache/huggingface/lerobot/calibration/robots/seeed_b601_rs_follower/$ID.json"

ip link show can0 2>/dev/null | grep -q "state UP" || {
  echo "can0 is not up:  sudo ip link set can0 type can bitrate 1000000 restart-ms 100 && sudo ip link set can0 up"; exit 1; }
[ -f "$CAL" ] || { echo "no calibration file; put the arm in the zero pose and run: $PY $HERE/real/make_calibration.py"; exit 1; }
echo "== current joint angles (read-only) =="
STATE="$(mktemp)"; trap 'rm -f "$STATE"' EXIT
"$PY" "$HERE/real/read_state.py" | tee "$STATE" || { echo "pre-check failed (a motor did not answer or a joint is outside its limits)"; exit 1; }
GRIP=$(awk '$1=="gripper"{print $2}' "$STATE")
EXPECTED=$(awk '$1~/^(shoulder_pan|shoulder_lift|elbow_flex|wrist_flex|wrist_yaw|wrist_roll)$/{printf "%s%s", sep, $2; sep=","}' "$STATE")
[ "$(echo "$EXPECTED" | tr ',' '\n' | wc -l)" -eq 6 ] || { echo "could not parse the pre-read joint angles"; exit 1; }
if awk -v g="$GRIP" 'BEGIN{exit !(g>5 || g<-5)}'; then
  echo
  echo "The gripper is open ($GRIP deg). The follower's connect check needs it closed."
  read -r -p "Press ENTER to close it (ONLY the gripper motor moves; keep fingers clear), Ctrl+C to abort "
  "$PY" "$HERE/real/close_gripper.py" || exit 1
fi
cat <<'TXT'

== before you press ENTER ==
 * nothing and nobody within the arm's reach; hand near the power switch (the real e-stop)
 * Joy-Con awake (press a button), held upright, face toward you, standing behind the robot
 * on connect the gripper closes gently to check its zero, then the motors hold position
 * HOME = stop (hold 2 s to release), PLUS = go home, Ctrl+C = arm goes home and releases
TXT
read -r -p "Press ENTER to enable the motors (Ctrl+C to abort) "
cd "$HERE"
rm -f "$STATE"
exec lerobot-teleoperate \
  --robot.type=seeed_b601_rs_follower --robot.port=can0 --robot.id="$ID" \
  --robot.max_relative_target=5 \
  --teleop.type=rebot_joycon --teleop.expected_start_deg="[$EXPECTED]" \
  --teleop.lin_speed_mps=0.06 --teleop.z_speed_mps=0.04 --teleop.rot_speed_dps=40 \
  --teleop.max_joint_step_deg=2.0 --teleop.imu_gain=1.0 --teleop.gripper_speed=60 \
  --teleop.table_z=0.0 --teleop.table_margin=0.005 \
  --fps=30 --display_data=false "$@"
