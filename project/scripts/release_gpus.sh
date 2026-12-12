#!/usr/bin/env bash
# Kill every LoopedVOSR process holding the given GPUs (or all LoopedVOSR GPU work with "all"),
# then print what is left on the cards. Only touches our own jobs, as defined by ours.sh.
#
# usage: release_gpus.sh all        # everything of ours, every card
#        release_gpus.sh 0 3        # only our processes that hold GPU 0 or GPU 3
#        DRY_RUN=1 release_gpus.sh 3   # print the targets, signal nothing
# NVSMI overrides the nvidia-smi command (tests).
set -u
. "$(dirname "$(readlink -f "$0")")/ours.sh"
NVSMI=${NVSMI:-nvidia-smi}

SELF_TREE=" $$ $PPID $(ps -o ppid= -p $PPID 2>/dev/null | tr -d ' ') "
mine() {  # ours, but never this script or its caller
  case "$SELF_TREE" in *" $1 "*) return 1 ;; esac
  ours "$1"
}

pids_all() {  # every process of ours (launchers, ranks, dataloader workers)
  for d in /proc/[0-9]*; do p=${d#/proc/}; mine "$p" && echo "$p"; done
}

pids_on_gpus() {  # our processes holding the listed GPU indices
  local want=" $* " map
  map=$("$NVSMI" --query-gpu=index,uuid --format=csv,noheader)
  "$NVSMI" --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null | while IFS=', ' read -r uuid pid; do
    idx=$(awk -F', ' -v u="$uuid" '$2==u{print $1}' <<< "$map")
    case "$want" in *" $idx "*) mine "$pid" && echo "$pid" ;; esac
  done
}

if [ "${1:-}" = "all" ]; then
  targets=$(pids_all)
else
  seeds=$(pids_on_gpus "$@")
  # a multi-GPU run must die as a whole: take the whole session of each seed PID
  targets=""
  for p in $seeds; do
    sid=$(ps -o sid= -p "$p" 2>/dev/null | tr -d ' ')
    [ -n "$sid" ] && for q in $(ps -o pid= -s "$sid" 2>/dev/null); do mine "$q" && targets="$targets $q"; done
    targets="$targets $p"
  done
fi
targets=$(echo $targets | tr ' ' '\n' | sort -u | tr '\n' ' ')

if [ -z "${targets// }" ]; then
  echo "nothing of ours to kill"
elif [ "${DRY_RUN:-0}" = 1 ]; then
  echo "DRY RUN would TERM: $targets"
  for p in $targets; do echo "  $p $(tr '\0' ' ' 2>/dev/null < "/proc/$p/cmdline" | cut -c1-160)"; done
else
  echo "TERM: $targets"; kill -TERM $targets 2>/dev/null
  for i in 1 2 3 4 5 6 7 8; do
    sleep 1; alive=""; for p in $targets; do kill -0 "$p" 2>/dev/null && alive="$alive $p"; done
    [ -z "$alive" ] && break
  done
  [ -n "${alive:-}" ] && { echo "KILL: $alive"; kill -KILL $alive 2>/dev/null; sleep 2; }
fi
echo "--- GPU state $(TZ=Asia/Seoul date '+%H:%M:%S KST')"
"$NVSMI" --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ';'; echo
"$NVSMI" --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader | cut -c1-140
