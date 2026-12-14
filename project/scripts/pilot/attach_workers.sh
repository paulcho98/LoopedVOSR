#!/usr/bin/env bash
# Add evaluation workers to a running track_wave queue once the training queue has finished and the cards
# show no process. Each worker runs in its own session (yielding one card stops only that worker).
# usage: setsid nohup attach_workers.sh <queue-file> <gpu> [<gpu> ...] >> $LOGS/attach_workers.out 2>&1 &
set -u
HERE=$(dirname "$(readlink -f "$0")")
. "$HERE/env.sh"
export LOOPEDVOSR_JOB=1
Q=$1; shift
say() { echo "[$(kst) KST] $*"; }
say "waiting for the training queue to finish before adding GPUs $*"
until grep -qE "QUEUE_DONE|QUEUE_STOP" "$LOGS/queue_train.out" && ! pgrep -f queue_train.sh > /dev/null; do sleep 60; done
for g in "$@"; do
  n=0
  until [ -z "$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader)" ]; do
    n=$((n + 1)); [ $n -ge 30 ] && { say "GPU $g still busy after 30 minutes; not added"; continue 2; }
    sleep 60
  done
  require_watcher
  setsid -w "$HERE/track_wave.sh" --worker "$g" "$Q" > /dev/null 2>&1 &
  say "worker added on GPU $g"
done
wait
say "ATTACHED_WORKERS_DONE"
