#!/usr/bin/env bash
# Extension of the A_c1_pilot / A_loop_rms pair from step 5000 to 15000 (user, 2026-12-15), one run at a time
# on 4 cards (4-GPU cap). Both resume from their full step-5000 state with the same layout; the trainer
# reseeds with seed + step, so both arms see the same data stream after the resume and stay paired with
# each other (each run logs the resume in resume_events.jsonl).
# usage: setsid nohup extend_pair.sh > $LOGS/extend_pair.out 2>&1 &
set -u
HERE=$(dirname "$(readlink -f "$0")")
. "$HERE/env.sh"
CARDS=${CARDS:-2,3,4,5}; STEPS=${STEPS:-15000}
say() { echo "[$(kst) KST] $*"; }
gone() { ! pgrep -f "output_dir=$RUNS/$1( |$)|--config configs/looped/$1\.yml" > /dev/null; }
port=29660
for pair in ${PAIRS:-A_loop_rms:A_loop_rms}; do   # config:run, in order (user 2026-12-15: loop first, control optional later)
  cfg=${pair%%:*}; run=${pair#*:}
  n=0
  until [ -z "$(nvidia-smi -i "$CARDS" --query-compute-apps=pid --format=csv,noheader)" ]; do
    n=$((n + 1)); [ $n -ge 60 ] && { say "EXTEND_STOP: cards $CARDS not free for 60 minutes before $run"; exit 1; }
    sleep 60
  done
  port=$((port + 1))
  say "resume $run to $STEPS on $CARDS"
  "$HERE/launch_train.sh" "$cfg" "$run" "$CARDS" "$port" max_train_steps="$STEPS" || { say "EXTEND_STOP: launch of $run failed"; exit 1; }
  sleep 120
  "$HERE/wait_runs.sh" ckpt "$STEPS" "$run"; rc=$?
  for _ in $(seq 1 60); do gone "$run" && break; sleep 10; done
  case $rc in
    0) say "DONE $run" ;;
    4) say "YIELDED $run (not restaged); moving on" ;;
    *) say "EXTEND_STOP: $run wait_runs exit $rc"; exit 1 ;;
  esac
done
say "EXTEND_DONE"
