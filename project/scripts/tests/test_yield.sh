#!/usr/bin/env bash
# CPU-only test of yield_watch.sh (+ release_gpus.sh, ours.sh), wait_runs.sh and launch_train.sh's
# argument checks. A fake nvidia-smi (NVSMI) lists sleep processes: "our" runs carry LOOPEDVOSR_JOB=1,
# each in its own session (one run of two sleeps on fake GPU 3, one on fake GPU 5); an unmarked sleep
# is another user. Only processes this test started are ever signalled; nothing is launched on a GPU.
# Prints one PASS/FAIL line per case.
set -u
export LC_ALL=C TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp
unset DRY_RUN LOOPEDVOSR_JOB LOGS_OVERRIDE RUNS_OVERRIDE
S=$(dirname "$(dirname "$(readlink -f "$0")")")   # project/scripts
T=$TMPDIR/yield_test_$$
export NVSMI=$S/tests/fake_nvidia_smi.sh FAKE_SMI_DIR=$T
CASES="foreign_elsewhere ours_alone ghost zombie dry smi_fail yield wait wr cursor launch"
CK=$T/runs/fck/ldit_distill_t/checkpoints/checkpoint-00001000
fails=0; ALL=""; APPENDER=""; HOLDER=""
check() { if eval "$2"; then echo "PASS $1"; else echo "FAIL $1"; fails=$((fails + 1)); fi; }
alive() { local s; s=$(ps -o stat= -p "$1" 2>/dev/null); [ -n "$s" ] && [ "${s:0:1}" != Z ]; }
all_alive() { local p; for p in "$@"; do alive "$p" || return 1; done; }
none_alive() { local p; for p in "$@"; do alive "$p" && return 1; done; return 0; }
apps() { local r; : > "$T/apps.csv"; for r in "$@"; do echo "$r" >> "$T/apps.csv"; done; }
watch_once() { LOGS_OVERRIDE=$T/logs_$1 "$S/yield_watch.sh" --once; }   # watch_once <case>: a single poll
nyield() { grep -c "^\[.*\] YIELD gpu=" "$T/logs_$1/yield_events.log" 2>/dev/null; }
waiter() {  # waiter <logs-case> <timeout> <args...>: run wait_runs.sh against the test folders
  local c=$1 t=$2; shift 2
  LOGS_OVERRIDE=$T/logs_$c RUNS_OVERRIDE=$T/runs timeout "$t" "$S/pilot/wait_runs.sh" "$@" > "$T/wr.out" 2>&1
}

cleanup() {  # stop our own test processes by pid; delete files by name, folders with rmdir
  local p c f
  for p in $ALL $APPENDER $HOLDER; do alive "$p" && kill "$p" 2>/dev/null; done
  for c in $CASES; do
    for f in yield_events.log yield_watch.log yield_watch.heartbeat; do rm -f -- "$T/logs_$c/$f"; done
    [ -d "$T/logs_$c" ] && rmdir "$T/logs_$c"
  done
  for f in gpus.csv apps.csv fail r3sh r3a r3b r5sh r5a fsh zp zc wr.out job.log; do rm -f -- "$T/$f"; done
  rm -f -- "$T/runs/flog/ldit_distill_t/step_log.jsonl" "$CK/clean_weights/ema_model.safetensors" \
           "$CK/clean_weights/model.safetensors" "$T/runs/fy/yield_cursor"
  rmdir "$CK/clean_weights" "$CK" "$T/runs/fck/ldit_distill_t/checkpoints" "$T/runs/fck/ldit_distill_t" "$T/runs/fck" \
        "$T/runs/flog/ldit_distill_t" "$T/runs/flog" "$T/runs/fy" "$T/runs" 2>/dev/null
  rmdir "$T" || echo "NOTE: $T not empty after cleanup"
}
trap cleanup EXIT
mkdir -p "$T"; for c in $CASES; do mkdir -p "$T/logs_$c"; done
for i in 0 1 2 3 4 5 6 7; do echo "$i, GPU-fake-$i"; done > "$T/gpus.csv"
apps

# Stand-ins, double-forked so they are not this shell's children (no zombies when killed). ZP is one
# of ours whose child ZC has exited and is never reaped: ZC stays a zombie (a process of ours that just exited).
( env LOOPEDVOSR_JOB=1 setsid sh -c 'echo $$ > "$0/r3sh"; sleep 3001 & echo $! > "$0/r3a"; sleep 3002 & echo $! > "$0/r3b"; wait' "$T" 2>/dev/null & )
( env LOOPEDVOSR_JOB=1 setsid sh -c 'echo $$ > "$0/r5sh"; sleep 3005 & echo $! > "$0/r5a"; wait' "$T" 2>/dev/null & )
( cd "$T" || exit; sh -c 'echo $$ > "$0/fsh"; exec sleep 3009' "$T" 2>/dev/null & )
( env LOOPEDVOSR_JOB=1 setsid sh -c 'sleep 0.2 & echo $! > "$0/zc"; echo $$ > "$0/zp"; exec sleep 3011' "$T" 2>/dev/null & )
for i in $(seq 50); do [ -s "$T/r3b" ] && [ -s "$T/r5a" ] && [ -s "$T/fsh" ] && [ -s "$T/zp" ] && break; sleep 0.1; done
sleep 0.5
R3SH=$(cat "$T/r3sh"); R3A=$(cat "$T/r3a"); R3B=$(cat "$T/r3b"); R5SH=$(cat "$T/r5sh"); R5A=$(cat "$T/r5a"); F=$(cat "$T/fsh")
ZP=$(cat "$T/zp"); ZC=$(cat "$T/zc")
ALL="$R3SH $R3A $R3B $R5SH $R5A $F $ZP"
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

apps "GPU-fake-3, $R3A" "GPU-fake-3, $R3B" "GPU-fake-3, $ZC"
watch_once zombie
check "listed pid of ours that has just exited (zombie) not taken for a foreign process" \
  '[ "$(ps -o stat= -p "$ZC" | cut -c1)" = Z ] && all_alive $ALL && [ ! -s "$T/logs_zombie/yield_events.log" ]'

apps "GPU-fake-3, $R3A" "GPU-fake-3, $R3B" "GPU-fake-3, $F" "GPU-fake-5, $R5A"
DRY_RUN=1 watch_once dry
want=$(echo $R3SH $R3A $R3B | tr ' ' '\n' | sort -u | tr '\n' ' ')
check "DRY_RUN=1: nothing killed, DRY YIELD logged, targets exactly our GPU-3 session" \
  'all_alive $ALL && grep -q "DRY YIELD gpu=3 foreign_pid=$F " "$T/logs_dry/yield_events.log" && [ "$(nyield dry)" = 0 ] && grep -qx "DRY RUN would TERM: $want" "$T/logs_dry/yield_events.log"'
[ $fails -eq 0 ] || { echo "aborting before the case that kills"; exit 1; }

touch -d '2026-01-01 00:00:00' "$T/logs_smi_fail/yield_watch.heartbeat"; old=$(stat -c %Y "$T/logs_smi_fail/yield_watch.heartbeat")
touch "$T/fail"
LOGS_OVERRIDE=$T/logs_smi_fail timeout 3.5 "$S/yield_watch.sh" 1   # about four failing polls in one streak
rm -f -- "$T/fail"
check "nvidia-smi failure: logged once per streak, heartbeat NOT touched" \
  'all_alive $ALL && [ "$(grep -c "nvidia-smi failed" "$T/logs_smi_fail/yield_watch.log")" = 1 ] && [ "$(stat -c %Y "$T/logs_smi_fail/yield_watch.heartbeat")" = "$old" ] && [ ! -s "$T/logs_smi_fail/yield_events.log" ]'
LOGS_OVERRIDE=$T/logs_smi_fail "$S/pilot/gpu_job.sh" 0 "$T/job.log" true > /dev/null 2>&1; rc=$?
check "stale heartbeat: require_watcher refuses a new job (exit 3)" '[ $rc = 3 ] && [ ! -e "$T/job.log" ]'
waiter smi_fail 60 log 999999 no_such_run_yield_test; rc=$?
check "stale heartbeat: wait_runs.sh reports WATCHER_DEAD (exit 5)" '[ $rc = 5 ] && grep -q "^WATCHER_DEAD" "$T/wr.out"'

apps "GPU-fake-3, $R3A" "GPU-fake-3, $R3B" "GPU-fake-3, $F" "GPU-fake-5, $R5A"
watch_once yield
check "a single poll yields GPU 3: our GPU-3 session dead, the GPU-5 run (own session) and the foreign process alive, one YIELD line" \
  'none_alive $R3SH $R3A $R3B && all_alive $R5SH $R5A $F && [ "$(nyield yield)" = 1 ] && grep -q "YIELD gpu=3 foreign_pid=$F foreign_cmd=sleep 3009 foreign_cwd=$T ours=$R3A:sleep 3001; $R3B:sleep 3002$" "$T/logs_yield/yield_events.log" && [ -e "$T/logs_yield/yield_watch.heartbeat" ]'
sed 's/^/    | /' "$T/logs_yield/yield_events.log"

# --- wait_runs.sh (RUNS_OVERRIDE / LOGS_OVERRIDE point at the test folders)
for c in wait wr cursor; do touch "$T/logs_$c/yield_watch.heartbeat"; done   # a live watcher
mkdir -p "$T/runs/flog/ldit_distill_t" "$CK/clean_weights" "$T/runs/fy"
printf '{"step": 4998, "loss": 1}\n{"step": 4999, "loss": 1}\n' > "$T/runs/flog/ldit_distill_t/step_log.jsonl"
waiter wr 60 log 5000 flog; rc=$?
check "wait_runs.sh log 5000: REACHED on a step log ending at 4999" '[ $rc = 0 ] && [ "$(cat "$T/wr.out")" = "REACHED log 5000: flog=5000" ]'

printf x > "$CK/clean_weights/ema_model.safetensors"; printf x > "$CK/clean_weights/model.safetensors"
sleep 300 < "$CK/clean_weights/ema_model.safetensors" & HOLDER=$!
sleep 0.5
waiter wr 30 ckpt 1000 fck; rc=$?
kill "$HOLDER"; wait "$HOLDER" 2>/dev/null; HOLDER=""
touch "$T/logs_wr/yield_watch.heartbeat"
waiter wr 60 ckpt 1000 fck; rc2=$?
check "wait_runs.sh ckpt: refuses a checkpoint with a file held open, REACHED once it is closed" \
  '[ $rc = 124 ] && [ $rc2 = 0 ] && [ "$(cat "$T/wr.out")" = "REACHED ckpt 1000: fck=0" ]'

echo 0 > "$T/runs/fy/yield_cursor"   # what launch_train.sh writes while the yield log is still empty
echo "[12-12 00:00:01 KST] YIELD gpu=2 foreign_pid=2 before the waiter" >> "$T/logs_cursor/yield_events.log"
waiter cursor 60 log 999999 fy; rc=$?
check "wait_runs.sh reports a YIELD_EVENT logged between the launch's cursor and its own start" \
  '[ $rc = 4 ] && [ "$(cat "$T/wr.out")" = "YIELD_EVENT [12-12 00:00:01 KST] YIELD gpu=2 foreign_pid=2 before the waiter" ]'

( sleep 3; echo "[12-12 00:00:00 KST] YIELD gpu=9 foreign_pid=1 test line" >> "$T/logs_wait/yield_events.log" ) & APPENDER=$!
waiter wait 60 log 999999 no_such_run_yield_test; rc=$?
wait "$APPENDER"; APPENDER=""
check "wait_runs.sh exits 4 with YIELD_EVENT when the yield log grows (run without cursor)" \
  '[ $rc = 4 ] && [ "$(cat "$T/wr.out")" = "YIELD_EVENT [12-12 00:00:00 KST] YIELD gpu=9 foreign_pid=1 test line" ]'

rm -f -- "$T/logs_wait/yield_watch.heartbeat"
waiter wait 60 log 999999 no_such_run_yield_test; rc=$?
check "wait_runs.sh exits 5 with WATCHER_DEAD when the watcher's heartbeat is missing" \
  '[ $rc = 5 ] && grep -q "^WATCHER_DEAD" "$T/wr.out"'

# --- launch_train.sh refuses the wrapper's own settings. Guard: logs_launch has no heartbeat, so even
# a broken check would stop at require_watcher (exit 3) before anything starts.
[ ! -e "$T/logs_launch/yield_watch.heartbeat" ] || { echo "FAIL guard: heartbeat in logs_launch"; exit 1; }
for kv in output_dir=/mnt/sdf/hyunbin/LoopedVOSR/.tmp/x checkpointing_steps=1000; do
  out=$(LOGS_OVERRIDE=$T/logs_launch RUNS_OVERRIDE=$T/runs "$S/pilot/launch_train.sh" A_c1 launch_test_run 0 29999 "$kv" 2>&1); rc=$?
  check "launch_train.sh exits 2 on ${kv%%=*}= without starting anything" \
    '[ $rc = 2 ] && [[ "$out" == "refusing override $kv"* ]] && [ ! -e "$T/runs/launch_test_run" ]'
done

[ $fails -eq 0 ] && echo "ALL PASS" || echo "$fails FAILED"
[ $fails -eq 0 ]
