#!/usr/bin/env bash
# CPU-only test of yield_watch.sh (+ release_gpus.sh, ours.sh) and of wait_runs.sh's YIELD_EVENT exit.
# A fake nvidia-smi (NVSMI) lists sleep processes: "our" runs carry LOOPEDVOSR_JOB=1, each in its own
# session (one run of two sleeps on fake GPU 3, one on fake GPU 5); an unmarked sleep is another user.
# Only processes this test started are ever signalled. Prints one PASS/FAIL line per case.
set -u
export LC_ALL=C TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp
unset DRY_RUN LOOPEDVOSR_JOB LOGS_OVERRIDE
S=$(dirname "$(dirname "$(readlink -f "$0")")")   # project/scripts
T=$TMPDIR/yield_test_$$
export NVSMI=$S/tests/fake_nvidia_smi.sh FAKE_SMI_DIR=$T
CASES="foreign_elsewhere ours_alone ghost dry smi_fail yield wait"
fails=0; ALL=""; APPENDER=""
check() { if eval "$2"; then echo "PASS $1"; else echo "FAIL $1"; fails=$((fails + 1)); fi; }
alive() { local s; s=$(ps -o stat= -p "$1" 2>/dev/null); [ -n "$s" ] && [ "${s:0:1}" != Z ]; }
all_alive() { local p; for p in "$@"; do alive "$p" || return 1; done; }
none_alive() { local p; for p in "$@"; do alive "$p" && return 1; done; return 0; }
apps() { local r; : > "$T/apps.csv"; for r in "$@"; do echo "$r" >> "$T/apps.csv"; done; }
watch_once() { LOGS_OVERRIDE=$T/logs_$1 "$S/yield_watch.sh" --once 1; }   # watch_once <case>
nyield() { grep -c "^\[.*\] YIELD gpu=" "$T/logs_$1/yield_events.log" 2>/dev/null; }

cleanup() {  # stop our own test processes by pid; delete files by name, folders with rmdir
  local p c f
  for p in $ALL $APPENDER; do alive "$p" && kill "$p" 2>/dev/null; done
  for c in $CASES; do
    for f in yield_events.log yield_watch.log yield_watch.heartbeat; do rm -f -- "$T/logs_$c/$f"; done
    [ -d "$T/logs_$c" ] && rmdir "$T/logs_$c"
  done
  for f in gpus.csv apps.csv fail r3sh r3a r3b r5sh r5a fsh wr.out; do rm -f -- "$T/$f"; done
  rmdir "$T" || echo "NOTE: $T not empty after cleanup"
}
trap cleanup EXIT
mkdir -p "$T"; for c in $CASES; do mkdir -p "$T/logs_$c"; done
for i in 0 1 2 3 4 5 6 7; do echo "$i, GPU-fake-$i"; done > "$T/gpus.csv"
apps

# Start the stand-ins, double-forked so they are not this shell's children (no zombies when killed).
( env LOOPEDVOSR_JOB=1 setsid sh -c 'echo $$ > "$0/r3sh"; sleep 3001 & echo $! > "$0/r3a"; sleep 3002 & echo $! > "$0/r3b"; wait' "$T" 2>/dev/null & )
( env LOOPEDVOSR_JOB=1 setsid sh -c 'echo $$ > "$0/r5sh"; sleep 3005 & echo $! > "$0/r5a"; wait' "$T" 2>/dev/null & )
( cd "$T" || exit; sh -c 'echo $$ > "$0/fsh"; exec sleep 3009' "$T" 2>/dev/null & )
for i in $(seq 50); do [ -s "$T/r3b" ] && [ -s "$T/r5a" ] && [ -s "$T/fsh" ] && break; sleep 0.1; done
R3SH=$(cat "$T/r3sh"); R3A=$(cat "$T/r3a"); R3B=$(cat "$T/r3b"); R5SH=$(cat "$T/r5sh"); R5A=$(cat "$T/r5a"); F=$(cat "$T/fsh")
ALL="$R3SH $R3A $R3B $R5SH $R5A $F"
# Safety: each of our runs must be in its own session, not in this shell's.
MYSID=$(ps -o sid= -p $$ | tr -d ' ')
if [ "$(ps -o sid= -p "$R3A" | tr -d ' ')" != "$R3SH" ] || [ "$(ps -o sid= -p "$R5A" | tr -d ' ')" != "$R5SH" ] \
   || [ "$R3SH" = "$MYSID" ] || ! all_alive $ALL; then
  echo "FAIL setup (sessions or stand-in processes not as expected); aborting"; exit 1
fi
GHOST=4194000; while [ -e "/proc/$GHOST" ]; do GHOST=$((GHOST - 1)); done

apps "GPU-fake-3, $R3A" "GPU-fake-3, $R3B" "GPU-fake-5, $R5A" "GPU-fake-1, $F"
watch_once foreign_elsewhere
check "foreign process on a card without ours: nothing killed" 'all_alive $ALL && [ ! -s "$T/logs_foreign_elsewhere/yield_events.log" ]'

apps "GPU-fake-3, $R3A" "GPU-fake-3, $R3B" "GPU-fake-5, $R5A"
watch_once ours_alone
check "ours alone: nothing killed" 'all_alive $ALL && [ ! -s "$T/logs_ours_alone/yield_events.log" ]'

apps "GPU-fake-3, $R3A" "GPU-fake-3, $R3B" "GPU-fake-3, $GHOST"
watch_once ghost
check "listed pid with no /proc entry ignored" 'all_alive $ALL && [ ! -s "$T/logs_ghost/yield_events.log" ]'

apps "GPU-fake-3, $R3A" "GPU-fake-3, $R3B" "GPU-fake-3, $F" "GPU-fake-5, $R5A"
DRY_RUN=1 watch_once dry
want=$(echo $R3SH $R3A $R3B | tr ' ' '\n' | sort -u | tr '\n' ' ')
check "DRY_RUN=1: nothing killed, DRY YIELD logged, targets exactly our GPU-3 session" \
  'all_alive $ALL && grep -q "DRY YIELD gpu=3 foreign_pid=$F " "$T/logs_dry/yield_events.log" && [ "$(nyield dry)" = 0 ] && grep -qx "DRY RUN would TERM: $want" "$T/logs_dry/yield_events.log"'
[ $fails -eq 0 ] || { echo "aborting before the case that kills"; exit 1; }

touch "$T/fail"
watch_once smi_fail
rm -f -- "$T/fail"
check "nvidia-smi failure: poll skipped, logged once, heartbeat touched" \
  'all_alive $ALL && [ "$(grep -c "nvidia-smi failed" "$T/logs_smi_fail/yield_watch.log")" = 1 ] && [ -e "$T/logs_smi_fail/yield_watch.heartbeat" ] && [ ! -s "$T/logs_smi_fail/yield_events.log" ]'

apps "GPU-fake-3, $R3A" "GPU-fake-3, $R3B" "GPU-fake-3, $F" "GPU-fake-5, $R5A"
watch_once yield
check "co-located on GPU 3: our GPU-3 session dead, GPU-5 run and foreign process alive, one YIELD line" \
  'none_alive $R3SH $R3A $R3B && all_alive $R5SH $R5A $F && [ "$(nyield yield)" = 1 ] && grep -q "YIELD gpu=3 foreign_pid=$F foreign_cmd=sleep 3009 foreign_cwd=$T ours=$R3A:sleep 3001; $R3B:sleep 3002$" "$T/logs_yield/yield_events.log"'
sed 's/^/    | /' "$T/logs_yield/yield_events.log"

touch "$T/logs_wait/yield_watch.heartbeat"   # wait_runs.sh needs a live watcher (fresh heartbeat)
( sleep 3; echo "[12-12 00:00:00 KST] YIELD gpu=9 foreign_pid=1 test line" >> "$T/logs_wait/yield_events.log" ) & APPENDER=$!
LOGS_OVERRIDE=$T/logs_wait timeout 60 "$S/pilot/wait_runs.sh" log 999999 no_such_run_yield_test > "$T/wr.out" 2>&1; rc=$?
wait "$APPENDER"; APPENDER=""
check "wait_runs.sh exits 4 with YIELD_EVENT when the yield log grows" \
  '[ $rc = 4 ] && [ "$(cat "$T/wr.out")" = "YIELD_EVENT [12-12 00:00:00 KST] YIELD gpu=9 foreign_pid=1 test line" ]'

rm -f -- "$T/logs_wait/yield_watch.heartbeat"
LOGS_OVERRIDE=$T/logs_wait timeout 60 "$S/pilot/wait_runs.sh" log 999999 no_such_run_yield_test > "$T/wr.out" 2>&1; rc=$?
check "wait_runs.sh exits 5 with WATCHER_DEAD when the watcher's heartbeat is missing" \
  '[ $rc = 5 ] && grep -q "^WATCHER_DEAD" "$T/wr.out"'

[ $fails -eq 0 ] && echo "ALL PASS" || echo "$fails FAILED"
[ $fails -eq 0 ]
