#!/usr/bin/env bash
# Run one ad-hoc GPU command (full evaluation, OCR runner, stage 0 rerun) as a LoopedVOSR job:
# marked as ours for yield_watch.sh / release_gpus.sh, and only while the yield watcher is alive.
# usage: gpu_job.sh <gpu> <log-file> <command...>     (runs from the VOSR dir)
# Prints "JOB exit=N sec=S <log-file>" when the command ends.
set -u
. "$(dirname "$(readlink -f "$0")")/env.sh"
export LOOPEDVOSR_JOB=1   # marks this job and its children as ours (project/scripts/ours.sh)
require_watcher
[ $# -ge 3 ] || { echo "usage: $0 <gpu> <log-file> <command...>"; exit 2; }
GPU=$1; LOG=$2; shift 2
mkdir -p "$(dirname "$LOG")"
t0=$(date +%s)
CUDA_VISIBLE_DEVICES=$GPU "$@" >> "$LOG" 2>&1
rc=$?
echo "JOB exit=$rc sec=$(( $(date +%s) - t0 )) $LOG"
exit $rc
