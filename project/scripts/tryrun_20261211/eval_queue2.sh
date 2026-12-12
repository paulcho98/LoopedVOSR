#!/usr/bin/env bash
# Try-run evaluation queue (2026-12-11 evening). Runs on ONE GPU (arg 1), sequentially.
# Each job: raw weights, SA-Text lv2 first 300 images, seed 0, one step, adain.
# Waits for each checkpoint to be fully written before evaluating it.
set -u
GPU=${1:?gpu index}
cd /mnt/sde/hyunbin/LoopedVOSR/VOSR || exit 1
export PYTHONPATH=. TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
       TORCH_HOME=$PWD/preset/ckpts/torch_cache HF_HOME=/mnt/sde/hyunbin/LoopedVOSR/.hf_cache CUDA_VISIBLE_DEVICES=$GPU
PY=/mnt/sde/hyunbin/LoopedVOSR/env/bin/python
R=/mnt/sdf/hyunbin/LoopedVOSR/runs
O=/mnt/sdf/hyunbin/LoopedVOSR/eval

wait_file() {  # wait (max ~60 min) until a file exists and has stopped growing
  local f=$1 n=0 s1 s2
  until [ -f "$f" ]; do sleep 15; n=$((n+1)); [ $n -ge 240 ] && return 1; done
  while true; do s1=$(stat -c %s "$f"); sleep 10; s2=$(stat -c %s "$f"); [ "$s1" = "$s2" ] && break; done
}

ev() {  # ev <run-name> <step> <tag> <n_loops...>
  local run=$1 step=$2 tag=$3; shift 3
  local d; d=$(ls -d $R/$run/ldit_*/ | head -1)
  wait_file "$d/checkpoints/checkpoint-$(printf %08d $step)/clean_weights/model.safetensors" || { echo "TIMEOUT waiting $run $step"; return; }
  $PY eval_looped.py --ckpt "$d" --step $step --weights raw --tag $tag --datasets satext_lv2 --seeds 0 --n_steps 1 \
      --n_loops "$@" --color_fix adain --out_dir $O --nr_extra_seed -1 --limit 300 > $O/q2_$tag.log 2>&1
  grep -E "^DONE" $O/q2_$tag.log | cut -c1-330
}

# wait for the first queue (A_loop s500, A_c1 s500, released baseline) to finish on this GPU
n=0; until [ -f $O/q_queue1.done ]; do sleep 15; n=$((n+1)); [ $n -ge 120 ] && break; done
ev A_loop     1000 A_loop_s1000_raw     1 2 4
ev A_loop_rms  500 A_loop_rms_s500_raw  1 2 4
ev A_c1       1000 A_c1_s1000_raw       1
ev A_loop_rms 1000 A_loop_rms_s1000_raw 1 2 4
echo QUEUE2_DONE
