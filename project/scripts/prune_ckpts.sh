#!/usr/bin/env bash
# Checkpoint pruning policy. Training saves a resumable checkpoint every 500 steps.
#   (user, 2026-12-11) a checkpoint whose step is not a multiple of 1000 is deleted entirely once a
#                      newer checkpoint is completely written;
#   (user, 2026-12-12) the resume state of every checkpoint except the latest complete one is deleted;
#                      the 1000-step checkpoints keep clean_weights/ (what evaluation reads).
# So a run holds: its latest complete checkpoint L in full (and anything newer than L untouched), and
# for each older 1000-step checkpoint only clean_weights/.
#
# Deletes by explicit file name only (no recursive delete), then empty directories with rmdir.
# Anything unexpected is left in place and reported. A checkpoint that a running process has open is
# skipped. Runs named smoke_* and upstream_* are never touched.
#
# usage: prune_ckpts.sh once          # one pass over all runs
#        prune_ckpts.sh watch [secs]  # repeat every [secs] (default 120)
#        DRY_RUN=1 prune_ckpts.sh once
# tests only: PRUNE_ROOT (must lie under /mnt/sdf/hyunbin/LoopedVOSR/.tmp/), PRUNE_SETTLE_SECS (default 20)
set -u
export LC_ALL=C
REAL_ROOT=/mnt/sdf/hyunbin/LoopedVOSR/runs
ROOT=${PRUNE_ROOT:-$REAL_ROOT}
SETTLE=${PRUNE_SETTLE_SECS:-20}
case "$ROOT" in
  "$REAL_ROOT"|/mnt/sdf/hyunbin/LoopedVOSR/.tmp/?*) ;;
  *) echo "refusing root $ROOT (only $REAL_ROOT, or for tests a folder under /mnt/sdf/hyunbin/LoopedVOSR/.tmp/)"; exit 2 ;;
esac
[[ "$ROOT" =~ ^[A-Za-z0-9_./-]+$ ]] && [ "$(readlink -f "$ROOT")" = "$ROOT" ] \
  || { echo "refusing root $ROOT (not a plain absolute path)"; exit 2; }
PAT="^${ROOT//./\\.}/[A-Za-z0-9_]+/ldit_[^/]+/checkpoints/checkpoint-[0-9]{8}$"
WEIGHTS="clean_weights/ema_model.safetensors clean_weights/model.safetensors"
RESUME="optimizer.bin custom_checkpoint_0.pkl model.safetensors model_1.safetensors scheduler.bin"
G8='[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]'
log() { echo "[$(TZ=Asia/Seoul date '+%m-%d %H:%M:%S')] $*"; }

rng() { local f; for f in "$1"/random_states_[0-9].pkl "$1"/random_states_[0-9][0-9].pkl; do [ -f "$f" ] && echo "$f"; done; }

needs_work() {  # does older checkpoint dir $1 still hold something the policy removes?
  local f
  [ $((10#${1##*-} % 1000)) -ne 0 ] && return 0
  for f in $RESUME; do [ -e "$1/$f" ] && return 0; done
  [ -n "$(rng "$1")" ]
}

complete() {  # is checkpoint dir $1 fully written (all files present and non-empty, sizes stable)?
  local d=$1 f s1 s2 big
  for f in $WEIGHTS optimizer.bin model.safetensors custom_checkpoint_0.pkl scheduler.bin; do
    [ -s "$d/$f" ] || return 1
  done
  big="$d/optimizer.bin $d/custom_checkpoint_0.pkl $d/clean_weights/model.safetensors $d/clean_weights/ema_model.safetensors"
  s1=$(stat -c %s $big | tr '\n' ' ')
  sleep "$SETTLE"
  s2=$(stat -c %s $big | tr '\n' ' ')
  [ "$s1" = "$s2" ]
}

in_use() {  # is any process holding a file of checkpoint dir $1 open?
  local d=$1 p
  for p in /proc/[0-9]*; do
    ls -l "$p/fd" 2>/dev/null | grep -qF -- "$d/" && return 0
  done
  return 1
}

prune_old() {  # $1: a checkpoint older than $2, the run's latest complete checkpoint
  local d=$1 L=$2 step f files what size
  [[ "$d" =~ $PAT ]] || { log "SKIP (path does not match the expected pattern): $d"; return; }
  step=$((10#${d##*-}))
  in_use "$d" && { log "wait: $d is open in a running process"; return; }
  if [ $((step % 1000)) -ne 0 ]; then what=delete; files="$WEIGHTS $RESUME"; else what=slim; files=$RESUME; fi
  files=$(echo $(for f in $files; do [ -f "$d/$f" ] && echo "$d/$f"; done) $(rng "$d"))
  size=0; [ -n "$files" ] && size=$(du -ch $files | tail -n 1 | cut -f1)
  if [ "${DRY_RUN:-0}" = 1 ]; then
    if [ $what = delete ]; then log "DRY RUN would delete $d ($size)"; else log "DRY RUN would slim $d to clean_weights/ (frees $size)"; fi
    return
  fi
  if [ $what = delete ]; then log "deleting $d ($size); latest complete $L"; else log "slimming $d to clean_weights/ (frees $size); latest complete $L"; fi
  for f in $files; do rm -- "$f"; done
  if [ $what = delete ]; then
    rmdir -- "$d/clean_weights" 2>/dev/null
    rmdir -- "$d" 2>/dev/null || log "LEFT IN PLACE (unexpected contents): $d: $(ls -A "$d" | tr '\n' ' ')"
  else
    f=$(ls -A "$d" | grep -vx clean_weights | tr '\n' ' ')
    [ -z "$f" ] || log "LEFT IN PLACE (unexpected contents): $d: $f"
  fi
}

prune_run() {  # $1: a <run>/ldit_*/checkpoints folder
  local L="" d o todo ck
  ck=$(ls -d "$1"/checkpoint-$G8 2>/dev/null | sort -r)   # newest first
  for d in $ck; do
    if [ -z "$L" ]; then   # still looking for the latest complete checkpoint
      todo=0; for o in $ck; do [[ "$o" < "$d" ]] && needs_work "$o" && { todo=1; break; }; done
      [ $todo = 1 ] || return   # nothing older left to prune: skip the settle pause
      complete "$d" && ! in_use "$d" && L=$d   # a checkpoint still open in a process is not taken as complete
    else
      needs_work "$d" && prune_old "$d" "$L"
    fi
  done
}

pass() {
  local c
  for c in "$ROOT"/*/ldit_*/checkpoints; do
    [ -d "$c" ] || continue
    case "$c" in "$ROOT"/smoke_*|"$ROOT"/upstream_*) continue ;; esac
    prune_run "$c"
  done
}

case "${1:-once}" in
  once)  pass ;;
  watch) while true; do pass; sleep "${2:-120}"; done ;;
  *) echo "usage: $0 once|watch [secs]"; exit 2 ;;
esac
