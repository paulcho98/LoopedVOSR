#!/usr/bin/env bash
# CPU-only test of prune_ckpts.sh on fake run trees of tiny files under .tmp/prune_test_<pid>/.
# Prints one PASS/FAIL line per case; exits 1 on any failure.
set -u
export LC_ALL=C TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp PRUNE_SETTLE_SECS=1
unset DRY_RUN PRUNE_ROOT
P=$(dirname "$(dirname "$(readlink -f "$0")")")/prune_ckpts.sh
T=$TMPDIR/prune_test_$$
FILES="clean_weights/ema_model.safetensors clean_weights/model.safetensors optimizer.bin custom_checkpoint_0.pkl
       model.safetensors model_1.safetensors scheduler.bin random_states_0.pkl random_states_1.pkl notes.txt"
SLIM="./clean_weights ./clean_weights/ema_model.safetensors ./clean_weights/model.safetensors "
FULL="./clean_weights ./clean_weights/ema_model.safetensors ./clean_weights/model.safetensors ./custom_checkpoint_0.pkl ./model.safetensors ./model_1.safetensors ./optimizer.bin ./random_states_0.pkl ./random_states_1.pkl ./scheduler.bin "
HALF="./clean_weights ./clean_weights/model.safetensors ./custom_checkpoint_0.pkl ./model.safetensors ./model_1.safetensors ./optimizer.bin ./random_states_0.pkl ./random_states_1.pkl ./scheduler.bin "
fails=0; HOLDER=""
check() { if eval "$2"; then echo "PASS $1"; else echo "FAIL $1"; fails=$((fails + 1)); fi; }
ck() { printf '%s/%s/runs/%s/ldit_distill_test/checkpoints/checkpoint-%08d' "$T" "$1" "$2" "$3"; }  # ck <scenario> <run> <step>
mk() {  # mk <scenario> <run> <step> [half]: a checkpoint of 1-byte files; "half" lacks the EMA weights
  local d f; d=$(ck "$1" "$2" "$3"); mkdir -p "$d/clean_weights"
  for f in $FILES; do [ "$f" = notes.txt ] || printf x > "$d/$f"; done
  [ "${4:-}" = half ] && rm -- "$d/clean_weights/ema_model.safetensors"
  return 0
}
contents() { if [ -d "$1" ]; then (cd "$1" && find . -mindepth 1 | sort | tr '\n' ' '); else echo GONE; fi; }
prune() { PRUNE_ROOT=$T/$1/runs "$P" once; }   # prune <scenario>

cleanup() {  # explicit names and rmdir only
  local d f s r
  [ -n "$HOLDER" ] && kill "$HOLDER" 2>/dev/null
  for s in main busy odd; do
    for r in A_x smoke_A_x; do
      for d in "$T/$s/runs/$r"/ldit_distill_test/checkpoints/checkpoint-*; do
        [ -d "$d" ] || continue
        for f in $FILES; do rm -f -- "$d/$f"; done
        rmdir "$d/clean_weights" 2>/dev/null; rmdir "$d"
      done
      [ -d "$T/$s/runs/$r" ] && rmdir "$T/$s/runs/$r/ldit_distill_test/checkpoints" "$T/$s/runs/$r/ldit_distill_test" "$T/$s/runs/$r"
    done
    [ -d "$T/$s" ] && rmdir "$T/$s/runs" "$T/$s"
  done
  rm -f -- "$T"/*.out; rmdir "$T" || echo "NOTE: $T not empty after cleanup"
}
trap cleanup EXIT
mkdir -p "$T"

# --- main: 500 1000 1500 2000 complete, 2500 half-written; a smoke_ run with the same layout
for s in 500 1000 1500 2000; do mk main A_x $s; mk main smoke_A_x $s; done
mk main A_x 2500 half; mk main smoke_A_x 2500 half
before=$(contents "$T/main")
DRY_RUN=1 prune main > "$T/dry.out" 2>&1
check "DRY_RUN=1 deletes nothing (and reports what it would do)" \
  '[ "$(contents "$T/main")" = "$before" ] && grep -q "DRY RUN would delete .*checkpoint-00000500" "$T/dry.out" && grep -q "DRY RUN would slim .*checkpoint-00001000" "$T/dry.out"'

smoke_before=$(contents "$T/main/runs/smoke_A_x")
prune main > "$T/p1.out" 2>&1
check "pass 1: 500 and 1500 deleted" '[ "$(contents "$(ck main A_x 500)")" = GONE ] && [ "$(contents "$(ck main A_x 1500)")" = GONE ]'
check "pass 1: 1000 slimmed to clean_weights/" '[ "$(contents "$(ck main A_x 1000)")" = "$SLIM" ]'
check "pass 1: 2000 (latest complete) and 2500 (half-written) untouched" \
  '[ "$(contents "$(ck main A_x 2000)")" = "$FULL" ] && [ "$(contents "$(ck main A_x 2500)")" = "$HALF" ]'
check "smoke_ run skipped" '[ "$(contents "$T/main/runs/smoke_A_x")" = "$smoke_before" ] && ! grep -q smoke_ "$T/p1.out"'

printf x > "$(ck main A_x 2500)/clean_weights/ema_model.safetensors"   # 2500 finishes writing
prune main > "$T/p2.out" 2>&1
check "pass 2: 2000 slimmed, 2500 untouched" \
  '[ "$(contents "$(ck main A_x 2000)")" = "$SLIM" ] && [ "$(contents "$(ck main A_x 2500)")" = "$FULL" ]'
check "pass 2: slimmed 1000 not touched or logged again" \
  '[ "$(contents "$(ck main A_x 1000)")" = "$SLIM" ] && ! grep -q checkpoint-00001000 "$T/p2.out"'
after2=$(contents "$T/main")
prune main > "$T/p3.out" 2>&1
check "pass 3: nothing left to do, no output" '[ "$(contents "$T/main")" = "$after2" ] && [ ! -s "$T/p3.out" ]'

# --- busy: a process holds a file of 1500 open; 2000 is the latest complete
for s in 1000 1500 2000; do mk busy A_x $s; done
sleep 300 < "$(ck busy A_x 1500)/optimizer.bin" & HOLDER=$!
sleep 1
prune busy > "$T/busy.out" 2>&1
check "checkpoint held open by a process is skipped" \
  '[ "$(contents "$(ck busy A_x 1500)")" = "$FULL" ] && grep -q "checkpoint-00001500 is open in a running process" "$T/busy.out" && [ "$(contents "$(ck busy A_x 1000)")" = "$SLIM" ]'
kill "$HOLDER"; wait "$HOLDER" 2>/dev/null; HOLDER=""

# --- odd: an unexpected file in a checkpoint that is to be deleted
mk odd A_x 500; printf x > "$(ck odd A_x 500)/notes.txt"; mk odd A_x 1000
prune odd > "$T/odd.out" 2>&1
check "unexpected file left in place and reported" \
  '[ "$(contents "$(ck odd A_x 500)")" = "./notes.txt " ] && grep -q "LEFT IN PLACE (unexpected contents): .*checkpoint-00000500: notes.txt" "$T/odd.out"'

# --- roots outside the allowed places are refused (DRY_RUN=1 as a second guard)
out1=$(DRY_RUN=1 PRUNE_ROOT=/mnt/sdf/hyunbin/LoopedVOSR/.tmp_x/runs "$P" once 2>&1); rc1=$?
out2=$(DRY_RUN=1 PRUNE_ROOT=/mnt/sdf/hyunbin/LoopedVOSR/.tmp/../runs "$P" once 2>&1); rc2=$?
out3=$(DRY_RUN=1 PRUNE_ROOT=/mnt/sdf/hyunbin/LoopedVOSR/.tmp/ "$P" once 2>&1); rc3=$?
check "root outside the allowed places refused" \
  '[ $rc1 = 2 ] && [ $rc2 = 2 ] && [ $rc3 = 2 ] && [[ "$out1$out2$out3" == refusing*refusing*refusing* ]]'

[ $fails -eq 0 ] && echo "ALL PASS" || echo "$fails FAILED"
[ $fails -eq 0 ]
