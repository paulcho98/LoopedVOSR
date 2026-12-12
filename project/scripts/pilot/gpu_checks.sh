#!/usr/bin/env bash
# The four GPU checks of HANDOFF.md step 2, one per card, in parallel. All must pass before any looped run.
# usage: gpu_checks.sh <gpu> <gpu> <gpu> <gpu>
# Prints one "name exit=N" line per check and ends with CHECKS_ALL_PASS or CHECKS_FAILED.
set -u
. "$(dirname "$(readlink -f "$0")")/env.sh"
export LOOPEDVOSR_JOB=1   # marks this job and its children as ours (project/scripts/ours.sh)
require_watcher
[ $# -eq 4 ] || { echo "usage: $0 g g g g"; exit 2; }
D=$LOGS/gpu_checks_$(TZ=Asia/Seoul date +%m%d_%H%M); mkdir -p "$D"
run() {  # run <name> <gpu> <command...>; each check in its own session, so yielding one card kills only it
  local name=$1 gpu=$2; shift 2
  ( CUDA_VISIBLE_DEVICES=$gpu setsid -w "$@" > "$D/$name.log" 2>&1; echo "$name exit=$?" >> "$D/status.txt" ) &
}
run grad_check "$1" $PY/python tests/gpu_feedback_grad_check.py
run zero_fuse  "$2" $PY/python tests/gpu_zero_fuse_equiv.py
run equiv_hq   "$3" $PY/python stage0/assert_equivalence.py --loop_feedback hq
run equiv_both "$4" $PY/python stage0/assert_equivalence.py --loop_feedback both
wait
echo "logs: $D"
sort "$D/status.txt"
if [ "$(grep -c 'exit=0$' "$D/status.txt")" -eq 4 ]; then echo CHECKS_ALL_PASS; else echo CHECKS_FAILED; exit 1; fi
