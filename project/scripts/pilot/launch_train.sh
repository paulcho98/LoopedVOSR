#!/usr/bin/env bash
# Launch (or resume: rerun the identical command) one training run, detached, always through torchrun.
# usage: launch_train.sh <config-name> <run-name> <cards, e.g. 0,1,2,3> <master_port> [key=value ...]
#   config-name: configs/looped/<config-name>.yml
#   run-name:    output folder under runs/. When it differs from the config name, output_dir is overridden.
#   key=value:   further --set overrides (e.g. pretrained_ckpt=..., max_train_steps=20);
#                checkpointing_steps= and output_dir= are refused (the wrapper sets them).
# checkpointing_steps=500 is always set (user ruling; the pruner keeps the 1000-step ones).
# Writes the current size of $LOGS/yield_events.log to <run>/yield_cursor, so wait_runs.sh also sees a
# yield that happens before it starts.
set -u
. "$(dirname "$(readlink -f "$0")")/env.sh"
export LOOPEDVOSR_JOB=1   # marks this job and its children as ours (project/scripts/ours.sh)
[ $# -ge 4 ] || { echo "usage: $0 <config> <run> <cards> <port> [key=value ...]"; exit 2; }
CFG=$1; RUN=$2; CARDS=$3; PORT=$4; shift 4
[ -f "configs/looped/$CFG.yml" ] || { echo "no config configs/looped/$CFG.yml"; exit 2; }
[ "$PORT" != 29500 ] || { echo "pick a master port other than 29500"; exit 2; }
for kv in "$@"; do
  case "$kv" in checkpointing_steps=*|output_dir=*) echo "refusing override $kv (set by this wrapper)"; exit 2 ;; esac
done
require_watcher
NP=$(echo "$CARDS" | tr ',' '\n' | grep -c .)
OUT=$RUNS/$RUN
mkdir -p "$OUT"
stat -c %s "$LOGS/yield_events.log" 2>/dev/null > "$OUT/yield_cursor" || echo 0 > "$OUT/yield_cursor"
SET=(checkpointing_steps=500)
[ "$RUN" = "$CFG" ] || SET+=("output_dir=$OUT")
SET+=("$@")
{
  echo "[$(kst) KST] cards=$CARDS nproc=$NP port=$PORT commit=$(git rev-parse HEAD) set: ${SET[*]}"
  git status --short | grep -v '^??' | sed 's/^/  uncommitted: /'
} >> "$OUT/launch_info.txt"
CUDA_VISIBLE_DEVICES=$CARDS setsid nohup $PY/torchrun --nproc_per_node="$NP" --master_port "$PORT" train_vosr_distill.py \
  --config "configs/looped/$CFG.yml" --set "${SET[@]}" >> "$OUT/launch.log" 2>&1 &
echo "launched $RUN on cards $CARDS (log $OUT/launch.log)"
