#!/usr/bin/env bash
# Block until the named runs reach a step, or something needs attention. Prints ONE line and exits.
# usage: wait_runs.sh <log|ckpt> <step> <run-name> [<run-name> ...]
#   log  N: every run's step_log.jsonl has reached step N
#   ckpt N: every run's checkpoint-N is completely written (sizes stable)
# Lines printed:
#   REACHED <mode> <N>: <run>=<last step> ...
#   STALLED <run> last_step=<n> (no step logged for 15 minutes; crash or hang)
#   YIELD_EVENT <newest YIELD line of $LOGS/yield_events.log>   (yield_watch.sh killed one of our jobs)
#   WATCHER_DEAD   (yield_watch.sh's heartbeat is older than 90 seconds)
# Exit codes: REACHED 0, STALLED 1, YIELD_EVENT 4, WATCHER_DEAD 5. Polls every 30 seconds.
set -u
. "$(dirname "$(readlink -f "$0")")/env.sh"
LOGS=${LOGS_OVERRIDE:-$LOGS}   # tests
MODE=$1; N=$2; shift 2
EV=$LOGS/yield_events.log
ev_size() { stat -c %s "$EV" 2>/dev/null || echo 0; }
EV0=$(ev_size)
last_step() {  # last step in a run's step log, or -1
  local f; f=$(run_dir "$1")/step_log.jsonl
  [ -s "$f" ] && tail -n 1 "$f" | sed -n 's/.*"step": *\([0-9]*\).*/\1/p' || echo -1
}
log_age() {  # seconds since the step log (or, before it exists, the launch log) was written
  local f; f=$(run_dir "$1")/step_log.jsonl; [ -e "$f" ] || f=$RUNS/$1/launch.log
  [ -e "$f" ] && echo $(( $(date +%s) - $(stat -c %Y "$f") )) || echo 0
}
ckpt_done() {  # clean_weights/ is the last thing a checkpoint writes; the pruner may already have removed the resume state
  local d s1 s2; d=$(run_dir "$1")/checkpoints/checkpoint-$(printf %08d "$N")
  [ -s "$d/clean_weights/ema_model.safetensors" ] && [ -s "$d/clean_weights/model.safetensors" ] || return 1
  s1=$(stat -c %s "$d/clean_weights/ema_model.safetensors" "$d/clean_weights/model.safetensors" | tr '\n' ' ')
  sleep 20
  s2=$(stat -c %s "$d/clean_weights/ema_model.safetensors" "$d/clean_weights/model.safetensors" | tr '\n' ' ')
  [ "$s1" = "$s2" ]
}
while true; do
  all=1; summary=""
  for r in "$@"; do
    s=$(last_step "$r"); s=${s:--1}; summary="$summary $r=$s"
    if [ "$MODE" = ckpt ]; then ckpt_done "$r" || all=0; else [ "$s" -ge "$N" ] || all=0; fi
  done
  [ $all -eq 1 ] && { echo "REACHED $MODE $N:$summary"; exit 0; }
  for r in "$@"; do
    s=$(last_step "$r"); s=${s:--1}
    if [ "$MODE" = ckpt ] && ckpt_done "$r"; then continue; fi
    if [ "$MODE" = log ] && [ "$s" -ge "$N" ]; then continue; fi
    [ "$(log_age "$r")" -gt 900 ] && { echo "STALLED $r last_step=$s"; exit 1; }
  done
  if [ "$(ev_size)" -gt "$EV0" ]; then
    echo "YIELD_EVENT $(grep 'YIELD gpu=' "$EV" | tail -n 1 | cut -c1-400)"; exit 4
  fi
  hb=$LOGS/yield_watch.heartbeat
  if [ ! -e "$hb" ] || [ $(( $(date +%s) - $(stat -c %Y "$hb") )) -gt 90 ]; then
    echo "WATCHER_DEAD (no fresh $hb): restart yield_watch.sh"; exit 5
  fi
  sleep 30
done
