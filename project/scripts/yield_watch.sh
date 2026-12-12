#!/usr/bin/env bash
# Borrowed-GPU rule (user, 2026-12-12): our jobs have no priority. If a process that is not ours
# (ours.sh) appears on a GPU that one of our jobs holds, we yield that GPU at once: our job on that
# card is killed (release_gpus.sh <idx>: its whole session, since a multi-GPU run dies as one) and is
# never restarted. The other process is never signalled.
#
# Each poll lists the compute processes per GPU index; a pid with no /proc entry (or a zombie) is
# ignored. A GPU index holding at least one of our processes and at least one that is not ours on
# two consecutive polls is yielded. Events go to $LOGS/yield_events.log (one YIELD line, then the
# output of release_gpus.sh); the watcher's own messages to $LOGS/yield_watch.log; every poll
# touches $LOGS/yield_watch.heartbeat.
#
# usage: setsid nohup yield_watch.sh [poll-seconds, default 5] > /dev/null 2>&1 &   # forever
#        yield_watch.sh --once [poll-seconds]   # one decision: two polls, poll-seconds apart
#        DRY_RUN=1 yield_watch.sh ...           # log "DRY YIELD" lines, kill nothing
# tests: NVSMI overrides the nvidia-smi command, LOGS_OVERRIDE the log folder.
set -u
HERE=$(dirname "$(readlink -f "$0")")
. "$HERE/pilot/env.sh"   # $LOGS, kst; this watcher is not a job, so no LOOPEDVOSR_JOB here
. "$HERE/ours.sh"
LOGS=${LOGS_OVERRIDE:-$LOGS}; mkdir -p "$LOGS"
NVSMI=${NVSMI:-nvidia-smi}
ONCE=0; [ "${1:-}" = --once ] && { ONCE=1; shift; }
POLL=${1:-5}
DRY=${DRY_RUN:-0}
EV=$LOGS/yield_events.log
say() { echo "[$(kst) KST] $*" >> "$LOGS/yield_watch.log"; }
cmdline() { local c; c=$(tr '\0' ' ' 2>/dev/null < "/proc/$1/cmdline"); echo "${c% }"; }

poll() {  # print "<idx> <pid> ours|foreign" per live GPU process; fail if nvidia-smi fails
  local map apps uuid pid idx
  map=$("$NVSMI" --query-gpu=index,uuid --format=csv,noheader 2>/dev/null) || return 1
  apps=$("$NVSMI" --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null) || return 1
  while IFS=', ' read -r uuid pid; do
    [ -n "$pid" ] && [ -n "$(cmdline "$pid")" ] || continue   # no /proc entry (or a zombie): ignore
    idx=$(awk -F', ' -v u="$uuid" '$2==u{print $1}' <<< "$map")
    if ours "$pid"; then echo "${idx:-?} $pid ours"; else echo "${idx:-?} $pid foreign"; fi
  done <<< "$apps"
  return 0
}

dry_done=" "
yield() {  # yield GPU $1; $2 = this poll's rows
  local idx=$1 f o="" p tag=YIELD c
  f=$(awk -v i="$idx" '$1==i && $3=="foreign"{print $2; exit}' <<< "$2")
  if [ "$DRY" = 1 ]; then   # a dry run logs each (card, foreign pid) once instead of every two polls
    case "$dry_done" in *" $idx:$f "*) return ;; esac
    dry_done="$dry_done$idx:$f "; tag="DRY YIELD"
  fi
  for p in $(awk -v i="$idx" '$1==i && $3=="ours"{print $2}' <<< "$2"); do c=$(cmdline "$p"); o="$o$p:${c:0:200}; "; done
  c=$(cmdline "$f")
  echo "[$(kst) KST] $tag gpu=$idx foreign_pid=$f foreign_cmd=${c:0:160} foreign_cwd=$(readlink "/proc/$f/cwd" 2>/dev/null || echo '?') ours=${o%; }" >> "$EV"
  DRY_RUN=$DRY "$HERE/release_gpus.sh" "$idx" >> "$EV" 2>&1
}

say "start (poll ${POLL}s, once=$ONCE, dry=$DRY, pid $$)"
prev=" "; failing=0; n=0
while true; do
  touch "$LOGS/yield_watch.heartbeat"
  if rows=$(poll); then
    [ $failing = 1 ] && say "nvidia-smi answers again"
    failing=0; cur=" "
    for idx in $(awk '{print $1}' <<< "$rows" | sort -u); do
      grep -q "^$idx .* ours$" <<< "$rows" && grep -q "^$idx .* foreign$" <<< "$rows" || continue
      case "$prev" in *" $idx "*) yield "$idx" "$rows" ;; *) cur="$cur$idx " ;; esac
    done
    prev=$cur
  else
    [ $failing = 0 ] && say "nvidia-smi failed; skipping polls until it answers again"
    failing=1; prev=" "
  fi
  n=$((n + 1)); [ $ONCE = 1 ] && [ $n -ge 2 ] && break
  sleep "$POLL"
done
