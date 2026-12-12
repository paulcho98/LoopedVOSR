#!/usr/bin/env bash
# Kill every LoopedVOSR process holding the given GPUs (or all LoopedVOSR GPU work with "all"),
# then print what is left on the cards. Only touches processes started from this project's
# Python environment (/mnt/sde/hyunbin/LoopedVOSR/env/bin/...), i.e. our own jobs.
#
# usage: release_gpus.sh all        # everything of ours, every card
#        release_gpus.sh 0 3        # only our processes that hold GPU 0 or GPU 3
set -u
ENV_TAG="/mnt/sde/hyunbin/LoopedVOSR/env/bin/"

SELF_TREE=" $$ $PPID $(ps -o ppid= -p $PPID 2>/dev/null | tr -d ' ') "

ours() {  # is PID one of ours? Jobs are launched either with the absolute env path or as
          # ../env/bin/python from inside the project, so also accept python/torchrun/eval/train
          # command lines whose working directory is under the project root. Queue shells that
          # would start the next job are matched the same way, so a queue dies with its job.
  case "$SELF_TREE" in *" $1 "*) return 1 ;; esac
  local cmd cwd
  cmd=$(tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null) || return 1
  [ -z "$cmd" ] && return 1
  case "$cmd" in *"$ENV_TAG"*|*LoopedVOSR/logs/eval_queue*) return 0 ;; esac   # jobs, and queue scripts that would start the next job
  cwd=$(readlink "/proc/$1/cwd" 2>/dev/null)
  case "$cwd" in /mnt/sde/hyunbin/LoopedVOSR*)
    case "$cmd" in *env/bin/python*|*torchrun*|*eval_looped.py*|*train_vosr_distill.py*|*stage0/*) return 0 ;; esac ;;
  esac
  return 1
}

pids_all() {  # every process of ours (launchers, ranks, dataloader workers)
  for d in /proc/[0-9]*; do p=${d#/proc/}; ours "$p" && echo "$p"; done
}

pids_on_gpus() {  # our processes holding the listed GPU indices, plus their process groups
  local want=" $* "
  nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null | while IFS=', ' read -r uuid pid; do
    idx=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v u="$uuid" '$2==u{print $1}')
    case "$want" in *" $idx "*) ours "$pid" && echo "$pid" ;; esac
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
    for q in $(ps -o pid= -s "$sid" 2>/dev/null); do ours "$q" && targets="$targets $q"; done
    targets="$targets $p"
  done
fi
targets=$(echo $targets | tr ' ' '\n' | sort -u | tr '\n' ' ')

if [ -z "${targets// }" ]; then
  echo "nothing of ours to kill"
else
  echo "TERM: $targets"; kill -TERM $targets 2>/dev/null
  for i in 1 2 3 4 5 6 7 8; do
    sleep 1; alive=""; for p in $targets; do kill -0 "$p" 2>/dev/null && alive="$alive $p"; done
    [ -z "$alive" ] && break
  done
  [ -n "${alive:-}" ] && { echo "KILL: $alive"; kill -KILL $alive 2>/dev/null; sleep 2; }
fi
echo "--- GPU state $(TZ=Asia/Seoul date '+%H:%M:%S KST')"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ';'; echo
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader | cut -c1-140
