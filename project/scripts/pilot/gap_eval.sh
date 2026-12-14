#!/usr/bin/env bash
# Evaluation gap between two training runs (user, 2026-12-14): wait for run $1 to finish and leave the cards,
# run the tracking jobs in $2 on GPUs 2-5, then restart the training queue (which skips runs already done).
# usage: setsid nohup gap_eval.sh <run> <jobs-file> > $LOGS/gap_eval.out 2>&1 &
set -u
HERE=$(dirname "$(readlink -f "$0")")
. "$HERE/env.sh"
RUN=$1; JOBS=$2; CARDS="2 3 4 5"
say() { echo "[$(kst) KST] $*"; }
say "waiting for $RUN"
"$HERE/wait_runs.sh" ckpt 5000 "$RUN"; rc=$?
[ $rc -eq 0 ] || { say "GAP_STOP: $RUN wait_runs exit $rc; queue not restarted"; exit 1; }
n=0
while pgrep -f "output_dir=$RUNS/$RUN( |$)|--config configs/looped/$RUN\.yml" > /dev/null || \
      [ -n "$(nvidia-smi -i 2,3,4,5 --query-compute-apps=pid --format=csv,noheader)" ]; do
  n=$((n + 1)); [ $n -ge 60 ] && { say "GAP_STOP: cards 2-5 not free 10 minutes after $RUN finished"; exit 1; }
  sleep 10
done
say "cards 2-5 free; evaluation gap starts"
# shellcheck disable=SC2086
"$HERE/track_wave.sh" "$JOBS" $CARDS
say "evaluation gap done; restarting the training queue"
PORT_BASE=29650 setsid nohup "$HERE/queue_train.sh" >> "$LOGS/queue_train.out" 2>&1 &
say "GAP_DONE"
