#!/usr/bin/env bash
# Checkpoint pruning policy (user, 2026-12-11): training saves every 500 steps, but only the
# 1000-step checkpoints are kept. A checkpoint at step N with N % 1000 == 500 is a resume point
# only; it is deleted once the checkpoint at N+500 is completely written.
#
# Deletes by explicit file name only (no recursive delete): the known files of an accelerate
# checkpoint, then the two now-empty directories with rmdir. Anything unexpected is left in place
# and reported.
#
# usage: prune_ckpts.sh once          # one pass over all runs
#        prune_ckpts.sh watch [secs]  # repeat every [secs] (default 120)
#        DRY_RUN=1 prune_ckpts.sh once
set -u
ROOT=/mnt/sdf/hyunbin/LoopedVOSR/runs
PAT='^/mnt/sdf/hyunbin/LoopedVOSR/runs/[A-Za-z0-9_]+/ldit_[^/]+/checkpoints/checkpoint-[0-9]{8}$'
FILES="clean_weights/ema_model.safetensors clean_weights/model.safetensors custom_checkpoint_0.pkl model.safetensors model_1.safetensors optimizer.bin scheduler.bin"
log() { echo "[$(TZ=Asia/Seoul date '+%m-%d %H:%M:%S')] $*"; }

complete() {  # is checkpoint dir $1 fully written (all big files present, sizes stable)?
  local d=$1 f s1 s2
  for f in clean_weights/ema_model.safetensors clean_weights/model.safetensors optimizer.bin model.safetensors; do
    [ -s "$d/$f" ] || return 1
  done
  s1=$(stat -c %s "$d/optimizer.bin" "$d/clean_weights/ema_model.safetensors" | tr '\n' ' ')
  sleep 20
  s2=$(stat -c %s "$d/optimizer.bin" "$d/clean_weights/ema_model.safetensors" | tr '\n' ' ')
  [ "$s1" = "$s2" ]
}

in_use() {  # is any process holding a file of checkpoint dir $1 open?
  local d=$1 p
  for p in /proc/[0-9]*; do
    ls -l "$p/fd" 2>/dev/null | grep -q -- "$d/" && return 0
  done
  return 1
}

prune_one() {
  local d=$1 step next f
  [[ "$d" =~ $PAT ]] || { log "SKIP (path does not match the expected pattern): $d"; return; }
  step=$((10#${d##*-}))
  [ $((step % 1000)) -eq 500 ] || return
  next=$(printf '%s/checkpoint-%08d' "$(dirname "$d")" $((step + 500)))
  [ -d "$next" ] || return
  complete "$next" || { log "wait: $next not complete yet"; return; }
  in_use "$d" && { log "wait: $d is open in a running process"; return; }
  if [ "${DRY_RUN:-0}" = 1 ]; then log "DRY RUN would delete $d ($(du -sh "$d" | cut -f1))"; return; fi
  log "deleting $d ($(du -sh "$d" | cut -f1)); kept $next"
  for f in $FILES; do [ -f "$d/$f" ] && rm -- "$d/$f"; done
  for f in "$d"/random_states_[0-9].pkl "$d"/random_states_[0-9][0-9].pkl; do [ -f "$f" ] && rm -- "$f"; done
  rmdir -- "$d/clean_weights" 2>/dev/null
  rmdir -- "$d" 2>/dev/null || log "LEFT IN PLACE (unexpected contents): $d: $(ls -A "$d" | tr '\n' ' ')"
}

pass() {
  local d
  for d in "$ROOT"/*/ldit_*/checkpoints/checkpoint-[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]; do
    [ -d "$d" ] || continue
    case "$d" in "$ROOT"/smoke_*|"$ROOT"/upstream_*) continue ;; esac
    prune_one "$d"
  done
}

case "${1:-once}" in
  once)  pass ;;
  watch) while true; do pass; sleep "${2:-120}"; done ;;
  *) echo "usage: $0 once|watch [secs]"; exit 2 ;;
esac
