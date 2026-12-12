#!/usr/bin/env bash
# Run a list of tracking evaluations over several cards: one worker per card, each taking the next job
# from a shared queue. Put the long (looped) jobs first in the list.
# usage: track_wave.sh <jobs-file> <gpu> [<gpu> ...]
#   jobs-file lines: <run-name> <step> <raw|ema> <looped|control|frozen> [control-run-name]
# Prints each job's TRACK line and ends with TRACK_WAVE_DONE ok=<n> failed=<n>.
set -u
HERE=$(dirname "$(readlink -f "$0")")
. "$HERE/env.sh"
export LOOPEDVOSR_JOB=1   # marks this job and its children as ours (project/scripts/ours.sh)
require_watcher
[ $# -ge 2 ] || { echo "usage: $0 <jobs-file> <gpu> [<gpu> ...]"; exit 2; }
JOBS=$1; shift
Q=$LOGS/track/queue_$(TZ=Asia/Seoul date +%m%d_%H%M%S).txt; mkdir -p "$LOGS/track"
grep -v '^\s*\(#\|$\)' "$JOBS" > "$Q"
RES=$Q.results; : > "$RES"
worker() {
  local gpu=$1 line
  while true; do
    line=$(flock "$Q.lock" sh -c 'head -n 1 "$0"; sed -i 1d "$0"' "$Q")
    [ -n "$line" ] || break
    # shellcheck disable=SC2086
    "$HERE/track_eval.sh" "$gpu" $line | tee -a "$RES"
  done
}
for g in "$@"; do worker "$g" & done
wait
echo "TRACK_WAVE_DONE ok=$(grep -c 'exit=0 ' "$RES") failed=$(grep -vc 'exit=0 ' "$RES")"
