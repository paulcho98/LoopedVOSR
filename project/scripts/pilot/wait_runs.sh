#!/usr/bin/env bash
# Block until the named runs reach a step, or something needs attention. Prints ONE line and exits.
# usage: wait_runs.sh <log|ckpt> <N> <run-name> [<run-name> ...]
#   log  N: every run has completed N updates. step_log.jsonl records the step index before it is
#           incremented (a 5,000-update run ends with "step": 4999), so a record s means s+1 updates.
#   ckpt N: every run's checkpoint-N clean_weights/ is completely written (sizes stable, no file open)
# Lines printed:
#   REACHED <mode> <N>: <run>=<completed updates> ...
#   STALLED <run> updates=<n> (no step logged for 15 minutes; crash or hang)
#   YIELD_EVENT <newest YIELD line of $LOGS/yield_events.log>   (yield_watch.sh killed one of our jobs;
#               counted from the smallest <run>/yield_cursor written at launch, else from now)
#   WATCHER_DEAD   (yield_watch.sh's heartbeat is older than 90 seconds)
# Exit codes: REACHED 0, STALLED 1, YIELD_EVENT 4, WATCHER_DEAD 5. Polls every 30 seconds.
# tests: LOGS_OVERRIDE, RUNS_OVERRIDE (pilot/env.sh)
set -u
. "$(dirname "$(readlink -f "$0")")/env.sh"
MODE=$1; N=$2; shift 2
EV=$LOGS/yield_events.log
ev_size() { stat -c %s "$EV" 2>/dev/null || echo 0; }
EV0=$(ev_size)
for r in "$@"; do
  c=$(cat "$RUNS/$r/yield_cursor" 2>/dev/null)
  [[ "$c" =~ ^[0-9]+$ ]] && [ "$c" -lt "$EV0" ] && EV0=$c
done
updates() {  # completed updates of a run (last logged step + 1), or 0
  local f s; f=$(run_dir "$1")/step_log.jsonl
  s=$([ -s "$f" ] && tail -n 1 "$f" | sed -n 's/.*"step": *\([0-9]*\).*/\1/p')
  echo $(( ${s:--1} + 1 ))
}
log_age() {  # seconds since the step log (or, before it exists, the launch log) was written
  local f; f=$(run_dir "$1")/step_log.jsonl; [ -e "$f" ] || f=$RUNS/$1/launch.log
  [ -e "$f" ] && echo $(( $(date +%s) - $(stat -c %Y "$f") )) || echo 0
}
in_use() {  # is any process holding a file of folder $1 open? (as in prune_ckpts.sh)
  local p
  for p in /proc/[0-9]*; do ls -l "$p/fd" 2>/dev/null | grep -qF -- "$1/" && return 0; done
  return 1
}
ckpt_done() {  # clean_weights/ is the last thing a checkpoint writes; the pruner may already have removed the resume state
  local d s1 s2; d=$(run_dir "$1")/checkpoints/checkpoint-$(printf %08d "$N")
  [ -s "$d/clean_weights/ema_model.safetensors" ] && [ -s "$d/clean_weights/model.safetensors" ] || return 1
  s1=$(stat -c %s "$d/clean_weights/ema_model.safetensors" "$d/clean_weights/model.safetensors" | tr '\n' ' ')
  sleep 20
  s2=$(stat -c %s "$d/clean_weights/ema_model.safetensors" "$d/clean_weights/model.safetensors" | tr '\n' ' ')
  [ "$s1" = "$s2" ] && ! in_use "$d"
}
while true; do
  all=1; summary=""
  for r in "$@"; do
    u=$(updates "$r"); summary="$summary $r=$u"
    if [ "$MODE" = ckpt ]; then ckpt_done "$r" || all=0; else [ "$u" -ge "$N" ] || all=0; fi
  done
  [ $all -eq 1 ] && { echo "REACHED $MODE $N:$summary"; exit 0; }
  for r in "$@"; do
    u=$(updates "$r")
    if [ "$MODE" = ckpt ] && ckpt_done "$r"; then continue; fi
    if [ "$MODE" = log ] && [ "$u" -ge "$N" ]; then continue; fi
    [ "$(log_age "$r")" -gt 900 ] && { echo "STALLED $r updates=$u"; exit 1; }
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
