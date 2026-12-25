#!/usr/bin/env bash
# Record a LeRobot dataset in the MuJoCo twin with the stock lerobot-record CLI.
# Same command shape as on the real arm; only --robot.type / --teleop.type differ:
#   real: --robot.type=seeed_b601_rs_follower --robot.port=can0 --teleop.type=rebot_arm_102_leader ...
# Usage: ./record_sim.sh [num_episodes=10] [target=red_cube] [out_dir]
#   NO_CAMERA=1 ./record_sim.sh ...   # joint-state only, like the real arm without cameras
set -euo pipefail
N=${1:-10}
TARGET=${2:-red_cube}
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT=${3:-$HERE/data/rebot_sim_${TARGET}_${N}ep}
COLOUR=${TARGET%%_*}; SHAPE=${TARGET#*_}
TASK="put the $COLOUR $SHAPE in the $COLOUR square"
[ -e "$OUT" ] && { echo "exists: $OUT (remove it or pass another out_dir)"; exit 1; }
mkdir -p "$(dirname "$OUT")"
export MUJOCO_GL=egl
LOG="$OUT.log"
lerobot-record \
  --robot.type=rebot_b601_rs_sim --robot.target="$TARGET" ${NO_CAMERA:+--robot.sim_cameras={}} --robot.layout_log="$OUT.layouts.jsonl" \
  --teleop.type=rebot_sim_expert \
  --dataset.repo_id="local/$(basename "$OUT")" --dataset.root="$OUT" \
  --dataset.single_task="$TASK" \
  --dataset.num_episodes="$N" --dataset.episode_time_s=14 --dataset.reset_time_s=1 \
  --dataset.fps=30 --dataset.push_to_hub=false --display_data=false --play_sounds=false \
  2>&1 | grep --line-buffered -vE "^Svt|^\[mp4|^\s*$" | tee "$LOG" | grep --line-buffered -E "Recording episode|sim episode|expert plan|Error|Traceback"
echo "dataset: $OUT"
echo "success: $(grep -c 'success=True' "$LOG") / $(grep -c 'sim episode' "$LOG")"
