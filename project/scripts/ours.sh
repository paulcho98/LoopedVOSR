# Sourced by release_gpus.sh and yield_watch.sh: the one definition of "a LoopedVOSR process".
# ours <pid>: true if the process is one of our jobs, i.e.
#   - its environment carries LOOPEDVOSR_JOB=1 (exported by the pilot scripts that start GPU jobs,
#     inherited by everything they start: torchrun ranks, dataloader workers, OCR spotters), or
#   - its command line contains the project's Python env path or the queue scripts, or
#   - its working directory is under the project root and it runs python/torchrun/eval/train
#     (jobs launched as ../env/bin/python from inside the project).
OURS_ENV_TAG="/mnt/sde/hyunbin/LoopedVOSR/env/bin/"
ours() {
  local cmd cwd
  tr '\0' '\n' 2>/dev/null < "/proc/$1/environ" | grep -qx 'LOOPEDVOSR_JOB=1' && return 0
  cmd=$(tr '\0' ' ' 2>/dev/null < "/proc/$1/cmdline") || return 1
  [ -z "$cmd" ] && return 1
  case "$cmd" in *"$OURS_ENV_TAG"*|*LoopedVOSR/logs/eval_queue*) return 0 ;; esac
  cwd=$(readlink "/proc/$1/cwd" 2>/dev/null)
  case "$cwd" in /mnt/sde/hyunbin/LoopedVOSR*)
    case "$cmd" in *env/bin/python*|*torchrun*|*eval_looped.py*|*train_vosr_distill.py*|*stage0/*) return 0 ;; esac ;;
  esac
  return 1
}
