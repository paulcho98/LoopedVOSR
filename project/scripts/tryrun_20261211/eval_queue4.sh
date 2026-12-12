#!/usr/bin/env bash
# Try-run evaluation queue 4: every 1000-step checkpoint from step 2000 on, for the control (A_c1)
# and the state-normalised loop (A_loop_rms). Raw weights, SA-Text lv2 first 300, seed 0, adain.
# One GPU (arg 1), sequential. Stops waiting for a checkpoint after ~90 minutes.
set -u
GPU=${1:?gpu index}
cd /mnt/sde/hyunbin/LoopedVOSR/VOSR || exit 1
export PYTHONPATH=. TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
       TORCH_HOME=$PWD/preset/ckpts/torch_cache HF_HOME=/mnt/sde/hyunbin/LoopedVOSR/.hf_cache CUDA_VISIBLE_DEVICES=$GPU
PY=/mnt/sde/hyunbin/LoopedVOSR/env/bin/python
R=/mnt/sdf/hyunbin/LoopedVOSR/runs
O=/mnt/sdf/hyunbin/LoopedVOSR/eval

wait_ckpt() {  # wait until the checkpoint's clean weights and optimizer state exist and stop growing
  local d=$1 n=0 s1 s2
  until [ -s "$d/clean_weights/model.safetensors" ] && [ -s "$d/optimizer.bin" ]; do
    sleep 20; n=$((n+1)); [ $n -ge 270 ] && return 1
  done
  while true; do s1=$(stat -c %s "$d/clean_weights/model.safetensors" "$d/optimizer.bin" | tr '\n' ' '); sleep 15
                 s2=$(stat -c %s "$d/clean_weights/model.safetensors" "$d/optimizer.bin" | tr '\n' ' '); [ "$s1" = "$s2" ] && break; done
}

ev() {  # ev <run-name> <step> <n_loops...>
  local run=$1 step=$2; shift 2
  local d tag; d=$(ls -d $R/$run/ldit_*/ | head -1); tag=${run}_s${step}_raw
  wait_ckpt "$d/checkpoints/checkpoint-$(printf %08d $step)" || { echo "TIMEOUT waiting for $run step $step"; return 1; }
  $PY eval_looped.py --ckpt "$d" --step $step --weights raw --tag $tag --datasets satext_lv2 --seeds 0 --n_steps 1 \
      --n_loops "$@" --color_fix adain --out_dir $O --nr_extra_seed -1 --limit 300 --save_images 0 > $O/q4_$tag.log 2>&1
  grep -E "^DONE" $O/q4_$tag.log | cut -c1-330
}

for step in 2000 3000 4000 5000; do
  ev A_loop_rms $step 1 2 4 || break
  ev A_c1       $step 1     || break
done
echo QUEUE4_DONE
