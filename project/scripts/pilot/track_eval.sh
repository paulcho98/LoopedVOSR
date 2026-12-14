#!/usr/bin/env bash
# Tracking evaluation of one 1000-step checkpoint (HANDOFF.md step 4): first 300 SA-Text lv2 images,
# seed 0, one sampling step, adain. Looped runs: 1 2 4 8 16 passes with --diagnostics. Controls: 1 pass.
# Frozen-backbone runs also assert that every non-feedback tensor equals the control's step-5000 EMA weights.
# usage: track_eval.sh <gpu> <run-name> <step> <raw|ema> <looped|control|frozen> [control-run-name, for frozen]
# Prints "TRACK <tag> exit=N sec=S" when done; the full output is in logs/track/<tag>.log.
set -u
. "$(dirname "$(readlink -f "$0")")/env.sh"
export LOOPEDVOSR_JOB=1   # marks this job and its children as ours (project/scripts/ours.sh)
require_watcher
[ $# -ge 5 ] || { echo "usage: $0 <gpu> <run> <step> <raw|ema> <looped|control|frozen> [control-run]"; exit 2; }
GPU=$1; RUN=$2; STEP=$3; W=$4; KIND=$5; CTRL=${6:-}
D=$(run_dir "$RUN"); [ -n "$D" ] || { echo "TRACK ${RUN}_step${STEP}_${W} exit=no_run_dir"; exit 1; }
TAG=${RUN}_step${STEP}_${W}   # eval_looped's default tag for a run directory
mkdir -p "$LOGS/track"; LOG=$LOGS/track/$TAG.log
# kinds: control | looped | frozen          tracking subset, 1/2/4/8/16 passes (control: 1)
#        looped3 | frozen3                 tracking subset, 1/2/4 passes (trend over checkpoints)
#        fullc:<ds> | fulll:<ds> | fullf:<ds>   locked full protocol on one dataset: all images, seeds 0 1 2,
#                                          NIQE/MANIQA on seed 0, 1 pass (control) or 1/2/4 passes, no diagnostics
BASE=(--datasets satext_lv2 --seeds 0 --nr_extra_seed -1 --limit 300)
FROZ=()
if [ "${KIND#full}" != "$KIND" ] || [ "${KIND%3}" = frozen ] || [ "$KIND" = frozen ]; then
  case "$KIND" in frozen*|fullf:*)
    C=$(run_dir "$CTRL"); [ -n "$C" ] || { echo "TRACK $TAG exit=no_control_dir"; exit 1; }
    FROZ=(--assert_same_backbone "$C" --backbone_step 5000 --backbone_weights ema) ;;
  esac
fi
case "$KIND" in
  control) EXTRA=(--n_loops 1) ;;
  looped|frozen)   EXTRA=(--n_loops 1 2 4 8 16 --diagnostics "${FROZ[@]}") ;;
  looped3|frozen3) EXTRA=(--n_loops 1 2 4 --diagnostics "${FROZ[@]}") ;;
  fullc:*|fulll:*|fullf:*)
    DS=${KIND#*:}; BASE=(--datasets "$DS" --seeds 0 1 2 --nr_extra_seed 0)
    TAG=${TAG}_full_$DS; LOG=$LOGS/track/$TAG.log
    case "$KIND" in fullc:*) EXTRA=(--n_loops 1) ;; *) EXTRA=(--n_loops 1 2 4 "${FROZ[@]}") ;; esac ;;
  *) echo "unknown kind $KIND"; exit 2 ;;
esac
t0=$(date +%s)
CUDA_VISIBLE_DEVICES=$GPU $PY/python eval_looped.py --ckpt "$D" --step "$STEP" --weights "$W" \
  "${BASE[@]}" --n_steps 1 "${EXTRA[@]}" --color_fix adain \
  --out_dir "$EVAL" >> "$LOG" 2>&1
rc=$?
echo "TRACK $TAG exit=$rc sec=$(( $(date +%s) - t0 ))"
exit $rc
