#!/usr/bin/env bash
# Tracking evaluations as checkpoints appear: for each run in order and each 1000-step checkpoint, raw and EMA,
# on one card that shows no process (GPUs 6 and 7 first). Runs one evaluation at a time per card, two cards.
# A run whose output folder never appears, or that stops before a step, is skipped after its training queue moves on.
# usage: setsid nohup queue_track.sh > $LOGS/queue_track.out 2>&1 &
set -u
HERE=$(dirname "$(readlink -f "$0")")
. "$HERE/env.sh"
export LOOPEDVOSR_JOB=1
RUNS_ORDER="A_c1_pilot:control A_loop_rms:looped A_loop_hq:looped A_loop:looped A_fb_rms_frozen:frozen A_fb_hq_frozen:frozen A_loop_rms_bp2:looped"
say() { echo "[$(kst) KST] $*"; }
card_free() {
  local u m
  u=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v i="$1" '$1==i{print $2}')
  m=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v i="$1" '$1==i{print $2}')
  ! nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" && [ "${m:-99999}" -lt 1000 ]
}
run_active() { pgrep -f "output_dir=$RUNS/$1( |$)|--config configs/looped/$1\.yml" > /dev/null; }
declare -A busy=()
launch() {  # launch <gpu> <run> <step> <w> <kind>
  local extra=""; [ "$5" = frozen ] && extra=A_c1_pilot
  ( "$HERE/track_eval.sh" "$1" "$2" "$3" "$4" "$5" $extra ) &
  busy[$1]=$!
}
pick_card() {
  local g
  while true; do
    for g in ${TRACK_CARDS:-2 3 4 5}; do   # user cap from 2026-12-14 08:45: never 6 or 7
      if [ -n "${busy[$g]:-}" ]; then kill -0 "${busy[$g]}" 2>/dev/null && continue; unset "busy[$g]"; fi
      card_free "$g" && { echo "$g"; return; }
    done
    sleep 30
  done
}
for item in $RUNS_ORDER; do
  run=${item%%:*}; kind=${item##*:}
  for step in 1000 2000 3000 4000 5000; do
    while true; do   # wait for the checkpoint, or give up on this run if it is no longer training and the step never came
      d=$(run_dir "$run")
      if [ -n "$d" ] && [ -d "$d/checkpoints/checkpoint-$(printf %08d $step)" ] && "$HERE/wait_runs.sh" ckpt "$step" "$run" > /dev/null; then break; fi
      if [ -n "$d" ] && ! run_active "$run" && [ ! -d "$d/checkpoints/checkpoint-$(printf %08d $step)" ]; then
        say "skip $run from step $step: run not active"; continue 3; fi
      [ -z "$d" ] && ! pgrep -f queue_train.sh > /dev/null && { say "skip $run: never started and the training queue has ended"; continue 3; }
      sleep 60
    done
    for w in raw ema; do
      g=$(pick_card); say "track $run step $step $w on GPU $g"; launch "$g" "$run" "$step" "$w" "$kind"; sleep 20
    done
  done
done
wait
say "TRACK_QUEUE_DONE"
