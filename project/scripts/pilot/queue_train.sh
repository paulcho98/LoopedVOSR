#!/usr/bin/env bash
# Set A queue: one 4-card run at a time (GPUs 0-1 belong to another project). Waits for the running control
# A_c1_pilot to finish, then launches each run below on 4 cards that show no process at all, waits for its
# step-5000 checkpoint, and moves on. A yielded run is NOT restaged (user rule); the queue goes on to the next run.
# Stops (and says why) on a stall, a dead watcher, or no 4 free cards for 60 minutes.
# usage: setsid nohup queue_train.sh > $LOGS/queue_train.out 2>&1 &
set -u
HERE=$(dirname "$(readlink -f "$0")")
. "$HERE/env.sh"
CANDIDATES=${CANDIDATES:-"2 3 4 5"}   # user cap from 2026-12-14 08:45: 4 GPUs in total, never 6 or 7
CTRL_W=$(run_dir A_c1_pilot)/checkpoints/checkpoint-00005000/clean_weights/ema_model.safetensors
QUEUE=(
  "A_loop_rms A_loop_rms"
  "A_loop_hq A_loop_hq"
  "A_loop A_loop"
  "A_fb_rms_frozen A_fb_rms_frozen pretrained_ckpt=$CTRL_W"
  "A_fb_hq_frozen A_fb_hq_frozen pretrained_ckpt=$CTRL_W"
  "A_loop_rms_bp2 A_loop_rms_bp2"
)
say() { echo "[$(kst) KST] $*"; }
free_cards() {  # indices among CANDIDATES with no compute process and under 1 GB used
  local map apps busy i u m
  map=$(nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits) || return 1
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || return 1
  for i in $CANDIDATES; do
    u=$(awk -F', ' -v i="$i" '$1==i{print $2}' <<< "$map"); m=$(awk -F', ' -v i="$i" '$1==i{print $3}' <<< "$map")
    grep -q "$u" <<< "$apps" && continue
    [ "${m:-99999}" -lt 1000 ] && echo "$i"
  done
}
run_gone() { ! pgrep -f "output_dir=$RUNS/$1( |$)|--config configs/looped/$1\.yml" > /dev/null; }
finish() {  # wait for run $1 to reach its step-5000 checkpoint; returns wait_runs' exit code
  local rc; "$HERE/wait_runs.sh" ckpt 5000 "$1"; rc=$?
  for _ in $(seq 1 60); do run_gone "$1" && break; sleep 10; done
  return $rc
}

say "waiting for A_c1_pilot"
finish A_c1_pilot; rc=$?
[ $rc -eq 0 ] || { say "QUEUE_STOP: A_c1_pilot did not finish cleanly (wait_runs exit $rc); the frozen runs need a decision"; exit 1; }
if [ -n "${WAIT_FIRST:-}" ]; then   # a run launched by an earlier queue instance that is still training
  say "waiting for $WAIT_FIRST (started by the previous queue)"
  finish "$WAIT_FIRST"; rc=$?
  case $rc in 0) say "DONE $WAIT_FIRST" ;; 4) say "YIELDED $WAIT_FIRST (not restaged); moving on" ;; *) say "QUEUE_STOP: $WAIT_FIRST wait_runs exit $rc"; exit 1 ;; esac
fi
port=${PORT_BASE:-29630}
for item in "${QUEUE[@]}"; do
  read -r cfg run extra <<< "$item"
  [ -d "$RUNS/$run" ] && { say "skip $run: output folder exists (never restage)"; continue; }
  n=0
  while true; do
    cards=$(free_cards | head -4 | paste -sd,)
    [ "$(tr ',' '\n' <<< "$cards" | grep -c .)" -eq 4 ] && break
    n=$((n + 1)); [ $n -ge 60 ] && { say "QUEUE_STOP: no 4 free cards among $CANDIDATES for 60 minutes (free: $cards)"; exit 1; }
    sleep 60
  done
  port=$((port + 1))
  say "launch $run on $cards"
  # shellcheck disable=SC2086
  "$HERE/launch_train.sh" "$cfg" "$run" "$cards" "$port" $extra || { say "QUEUE_STOP: launch of $run failed"; exit 1; }
  sleep 120
  finish "$run"; rc=$?
  case $rc in
    0) say "DONE $run" ;;
    4) say "YIELDED $run (not restaged); moving on" ;;
    *) say "QUEUE_STOP: $run wait_runs exit $rc"; exit 1 ;;
  esac
done
say "QUEUE_DONE"
