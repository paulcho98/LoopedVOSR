#!/usr/bin/env bash
# Borrowed-GPU rule (user, 2026-12-12): our jobs have no priority. If a process that is not ours
# (ours.sh) appears on a GPU that one of our jobs holds, we yield that GPU at once: our job on that
# card is killed (release_gpus.sh <idx>: its whole session, since a multi-GPU run dies as one) and is
# never restarted. The other process is never signalled.
#
# Each poll lists the compute processes per GPU index; a pid with no /proc entry (or a zombie) is
# ignored. The first poll that shows a GPU index holding at least one of our processes and at least
# one that is not ours yields that index, after re-checking just before the kill that the other
# process is still there and still not ours, and that one of ours is still alive. Events go to
# $LOGS/yield_events.log (one YIELD line, then the output of release_gpus.sh); the watcher's own
# messages to $LOGS/yield_watch.log. $LOGS/yield_watch.heartbeat is touched after every successful
# poll only, so a failing nvidia-smi makes the watcher look dead (require_watcher, wait_runs.sh).
#
# usage: setsid nohup yield_watch.sh [poll-seconds, default 3] > /dev/null 2>&1 &   # forever
#        yield_watch.sh --once     # a single poll
#        DRY_RUN=1 yield_watch.sh ...   # log "DRY YIELD" lines, kill nothing
# tests: NVSMI overrides the nvidia-smi command, LOGS_OVERRIDE the log folder (pilot/env.sh).
set -u
HERE=$(dirname "$(readlink -f "$0")")
. "$HERE/pilot/env.sh"   # $LOGS, kst; this watcher is not a job, so no LOOPEDVOSR_JOB here
. "$HERE/ours.sh"
NVSMI=${NVSMI:-nvidia-smi}
ONCE=0; [ "${1:-}" = --once ] && { ONCE=1; shift; }
POLL=${1:-3}
DRY=${DRY_RUN:-0}
EV=$LOGS/yield_events.log
say() { echo "[$(kst) KST] $*" >> "$LOGS/yield_watch.log"; }
cmdline() { local c; c=$(tr '\0' ' ' 2>/dev/null < "/proc/$1/cmdline"); echo "${c% }"; }
live() { [ -n "$(cmdline "$1")" ]; }   # has a /proc entry and is not a zombie

poll() {  # print "<idx> <pid> ours|foreign" per live GPU process; fail if nvidia-smi fails
  local map apps uuid pid idx
  map=$("$NVSMI" --query-gpu=index,uuid --format=csv,noheader 2>/dev/null) || return 1
  apps=$("$NVSMI" --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null) || return 1
  while IFS=', ' read -r uuid pid; do
    [ -n "$pid" ] && live "$pid" || continue   # no /proc entry (or a zombie): ignore
    idx=$(awk -F', ' -v u="$uuid" '$2==u{print $1}' <<< "$map")
    if ours "$pid"; then echo "${idx:-?} $pid ours"
    elif live "$pid"; then echo "${idx:-?} $pid foreign"   # re-read: one of ours exiting meanwhile is ignored
    fi
  done <<< "$apps"
  return 0
}

dry_done=" "
yield() {  # yield GPU $1; $2 = this poll's rows
  local idx=$1 f="" o="" p tag=YIELD c alive=0
  for p in $(awk -v i="$idx" '$1==i && $3=="foreign"{print $2}' <<< "$2"); do   # re-validate now
    live "$p" && ! ours "$p" && live "$p" && { f=$p; break; }   # still alive after ours said no: not one that just exited
  done
  for p in $(awk -v i="$idx" '$1==i && $3=="ours"{print $2}' <<< "$2"); do
    c=$(cmdline "$p"); [ -n "$c" ] && { alive=1; o="$o$p:${c:0:200}; "; }
  done
  [ -n "$f" ] && [ $alive = 1 ] || { say "gpu $idx: conflict gone before the yield (foreign=${f:-none} ours_alive=$alive)"; return; }
  if [ "$DRY" = 1 ]; then   # a dry run logs each (card, foreign pid) once instead of every poll
    case "$dry_done" in *" $idx:$f "*) return ;; esac
    dry_done="$dry_done$idx:$f "; tag="DRY YIELD"
  fi
  c=$(cmdline "$f")
  echo "[$(kst) KST] $tag gpu=$idx foreign_pid=$f foreign_cmd=${c:0:160} foreign_cwd=$(readlink "/proc/$f/cwd" 2>/dev/null || echo '?') ours=${o%; }" >> "$EV"
  DRY_RUN=$DRY "$HERE/release_gpus.sh" "$idx" >> "$EV" 2>&1
}

say "start (poll ${POLL}s, once=$ONCE, dry=$DRY, pid $$)"
failing=0
while true; do
  if rows=$(poll); then
    touch "$LOGS/yield_watch.heartbeat"
    [ $failing = 1 ] && say "nvidia-smi answers again"
    failing=0
    for idx in $(awk '{print $1}' <<< "$rows" | sort -u); do
      grep -q "^$idx .* ours$" <<< "$rows" && grep -q "^$idx .* foreign$" <<< "$rows" && yield "$idx" "$rows"
    done
  else
    [ $failing = 0 ] && say "nvidia-smi failed; heartbeat not touched until it answers again"
    failing=1
  fi
  [ $ONCE = 1 ] && break
  sleep "$POLL"
done
