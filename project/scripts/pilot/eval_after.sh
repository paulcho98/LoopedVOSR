#!/usr/bin/env bash
# Wait until <run> has its complete checkpoint <step> and its training processes have left the cards,
# then run the tracking jobs in <jobs-file> on <gpus> (one worker per card, in list order).
# usage: setsid nohup eval_after.sh <run> <step> <jobs-file> <gpu> [<gpu> ...] > $LOGS/eval_after.out 2>&1 &
set -u
HERE=$(dirname "$(readlink -f "$0")")
. "$HERE/env.sh"
RUN=$1; STEP=$2; JOBS=$3; shift 3
say() { echo "[$(kst) KST] $*"; }
say "waiting for $RUN checkpoint $STEP"
"$HERE/wait_runs.sh" ckpt "$STEP" "$RUN"; rc=$?
[ $rc -eq 0 ] || { say "EVAL_STOP: $RUN wait_runs exit $rc"; exit 1; }
n=0
while pgrep -f "output_dir=$RUNS/$RUN( |$)|--config configs/looped/$RUN\.yml" > /dev/null || \
      [ -n "$(nvidia-smi -i "$(echo "$@" | tr ' ' ',')" --query-compute-apps=pid --format=csv,noheader)" ]; do
  n=$((n + 1)); [ $n -ge 60 ] && { say "EVAL_STOP: cards $* not free 10 minutes after $RUN finished"; exit 1; }
  sleep 10
done
say "cards $* free; evaluation starts"
"$HERE/track_wave.sh" "$JOBS" "$@"
say "EVAL_DONE"
