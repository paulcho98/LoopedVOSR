#!/usr/bin/env bash
# Try-run evaluation queue 3: step-1500 checkpoints, raw weights, SA-Text lv2 first 300, seed 0, adain.
set -u
GPU=${1:?gpu index}
cd /mnt/sde/hyunbin/LoopedVOSR/VOSR || exit 1
export PYTHONPATH=. TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
       TORCH_HOME=$PWD/preset/ckpts/torch_cache HF_HOME=/mnt/sde/hyunbin/LoopedVOSR/.hf_cache CUDA_VISIBLE_DEVICES=$GPU
PY=/mnt/sde/hyunbin/LoopedVOSR/env/bin/python
R=/mnt/sdf/hyunbin/LoopedVOSR/runs
O=/mnt/sdf/hyunbin/LoopedVOSR/eval
ev() {  # ev <run-name> <step> <tag> <n_loops...>
  local run=$1 step=$2 tag=$3; shift 3
  local d; d=$(ls -d $R/$run/ldit_*/ | head -1)
  $PY eval_looped.py --ckpt "$d" --step $step --weights raw --tag $tag --datasets satext_lv2 --seeds 0 --n_steps 1 \
      --n_loops "$@" --color_fix adain --out_dir $O --nr_extra_seed -1 --limit 300 --save_images 0 > $O/q3_$tag.log 2>&1
  grep -E "^DONE" $O/q3_$tag.log | cut -c1-330
}
# wait for queue 2 to finish on this GPU (its last job is A_loop_rms s1000)
n=0; until grep -q "QUEUE2_DONE" "${QUEUE2_OUT:-/dev/null}" 2>/dev/null || [ -f $O/A_loop_rms_s1000_raw/satext_lv2/seed0_steps1_loops4_adain_first300.summary.json ]; do sleep 15; n=$((n+1)); [ $n -ge 80 ] && break; done
sleep 20
ev A_c1       1500 A_c1_s1500_raw       1
ev A_loop_rms 1500 A_loop_rms_s1500_raw 1 2 4
echo QUEUE3_DONE
