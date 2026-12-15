# Zero-shot scale test of A_loop_rms step 15000 (EMA), K = 1, 2, 4, seed 0, adain

Checkpoint (trained at x4 only, 512 targets):
`/mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm`
(evaluator tag `A_loop_rms_step15000_ema`).

Every GPU line below runs **from the clone folder**
`/mnt/sdf/hyunbin/LoopedVOSR/asr_prep/asr_20261214_opus` and is one command line; the launcher sets
`CUDA_VISIBLE_DEVICES` (one card). The clone's `preset/ckpts` must hold `sd21_lwdecoder.pth`,
`stable-diffusion-2-1-base` and a complete `torch_cache` (`checkpoints`, `facebookresearch_dinov2_main`, `pyiqa`,
`trusted_list`); all four are symlinked now. Do not edit the clone between runs: every unit records
`evaluator_code_sha256`, and the analysis refuses units of different evaluator code.

Unit layout: `<out_dir>/A_loop_rms_step15000_ema/<protocol>/<family>/<scale>/seed0_K<k>_adain.{jsonl,summary.json}`
(`<protocol>` = `controlled` for the controlled sets, `benchmark_satext_lv2` for the parity gate). Each
protocol has its own `--out_dir`, because all controlled protocols are named `controlled` (the CLI has no
name option) and would otherwise share one unit folder (eval_asr would then refuse, not overwrite).
A finished unit is skipped on rerun if its manifest matches, so an interrupted command can be repeated as is.
The first batch of each new shape is slow (the DiT blocks are `torch.compile`d).

CPU preparation (done, 15 Dec 2026; see the report): crop lists `crops/`, controlled protocols `protocols/`,
parity manifest `parity/satext_lv2_first100/protocol.json`, Part B benchmark alternatives
`protocols/realce50_1024_benchmark/` (not used below). Data root: `/mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale`.

## (i) Parity gate (first GPU run of asr.eval_asr): 3 units x 100 images

```
PYTHONPATH=. TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp OMP_NUM_THREADS=4 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m asr.eval_asr --manifest /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/parity/satext_lv2_first100/protocol.json --ckpt /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm --step 15000 --weights ema --n_loops 1 2 4 --seeds 0 --nr_extra_seed -1 --batch_size 8 --check_trace --out_dir /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/eval/parity
```
Then (CPU):
```
CUDA_VISIBLE_DEVICES= PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python /mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/zeroshot/parity_check.py --units /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/eval/parity/A_loop_rms_step15000_ema/benchmark_satext_lv2 --out_json /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/analysis/parity.json
```
`--batch_size 8` matters: the main units ran batch 8, so images 0..95 sit in identical batches (96..99 do
not; reported separately). Expect `trace check {1: 0.0, 2: 0.0}` in the log and `PARITY EXACT`, or
differences at float-rounding level if torch.compile picked other kernel configurations; anything beyond
that (e.g. lpips > 1e-3, a shifted mean) stops the study. Rerun with `--tol 2e-3` to see the
`WITHIN TOL` verdict.

## (ii) Core grid: x4, x8, x16, both families, three protocols: 54 units (18 per protocol)

```
PYTHONPATH=. TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp OMP_NUM_THREADS=4 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m asr.eval_asr --manifest /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/protocols/satext100/protocol.json --ckpt /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm --step 15000 --weights ema --n_loops 1 2 4 --seeds 0 --nr_extra_seed -1 --families bicubic complex --scale_ids x4 x8 x16 --batch_size 8 --out_dir /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/eval/satext100
PYTHONPATH=. TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp OMP_NUM_THREADS=4 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m asr.eval_asr --manifest /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/protocols/div2k92/protocol.json --ckpt /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm --step 15000 --weights ema --n_loops 1 2 4 --seeds 0 --nr_extra_seed -1 --families bicubic complex --scale_ids x4 x8 x16 --batch_size 8 --out_dir /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/eval/div2k92
PYTHONPATH=. TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp OMP_NUM_THREADS=4 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m asr.eval_asr --manifest /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/protocols/realce50/protocol.json --ckpt /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm --step 15000 --weights ema --n_loops 1 2 4 --seeds 0 --nr_extra_seed -1 --families bicubic complex --scale_ids x4 x8 x16 --batch_size 8 --out_dir /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/eval/realce50
```
Images per K: (100 + 92 + 50) x 2 families x 3 scales = 1,452; 4,356 image-runs. From the main units' timing
(0.35 / 0.52 / 0.77 s per image at K = 1 / 2 / 4, model only, batch 8) plus metrics: roughly 50-60 min.

## (iii) Part B: native 1024 target (RealCE, centre 1024 crop; x4 = LR 256, x8 = LR 128)

Smoke test on ONE image. `asr.eval_asr` has no pair filter, so a one-crop protocol was built with the same
tool (`protocols/realce1_1024`, crop 0 of `realce50_1024`, same noise index 0; verified pair for pair
identical in LR, HR and noise index). 12 units x 1 image; `--check_trace` here exercises the 1024 canvas
(dynamic RoPE path of `forward_flexible`, 4,096 tokens):
```
PYTHONPATH=. TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp OMP_NUM_THREADS=4 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m asr.eval_asr --manifest /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/protocols/realce1_1024/protocol.json --ckpt /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm --step 15000 --weights ema --n_loops 1 2 4 --seeds 0 --nr_extra_seed -1 --families bicubic complex --scale_ids x4 x8 --batch_size 2 --check_trace --out_dir /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/eval/realce1_1024
```
Look at peak memory (nvidia-smi) and the 12 summaries; optionally render that pair (step v, `--tile 512`).
Then Part B, 12 units x 50 images (600 image-runs, roughly 4x the cost of a 512 image: about 25-35 min):
```
PYTHONPATH=. TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp OMP_NUM_THREADS=4 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m asr.eval_asr --manifest /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/protocols/realce50_1024/protocol.json --ckpt /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm --step 15000 --weights ema --n_loops 1 2 4 --seeds 0 --nr_extra_seed -1 --families bicubic complex --scale_ids x4 x8 --batch_size 2 --out_dir /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/eval/realce50_1024
```
`--batch_size 2` is a memory precaution for the 1024 canvas (VAE encoder at 1024, 4x the DiT tokens,
metrics at 1024); if the smoke test shows ample headroom, 4 is fine, but keep ONE batch size for all
`realce50_1024` units (the analysis requires one value per set).

## (iv) Remaining scales x2, x5.3, x10.7, x12: 72 units (24 per protocol), same out_dirs

```
PYTHONPATH=. TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp OMP_NUM_THREADS=4 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m asr.eval_asr --manifest /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/protocols/satext100/protocol.json --ckpt /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm --step 15000 --weights ema --n_loops 1 2 4 --seeds 0 --nr_extra_seed -1 --families bicubic complex --scale_ids x2 x5.3 x10.7 x12 --batch_size 8 --out_dir /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/eval/satext100
PYTHONPATH=. TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp OMP_NUM_THREADS=4 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m asr.eval_asr --manifest /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/protocols/div2k92/protocol.json --ckpt /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm --step 15000 --weights ema --n_loops 1 2 4 --seeds 0 --nr_extra_seed -1 --families bicubic complex --scale_ids x2 x5.3 x10.7 x12 --batch_size 8 --out_dir /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/eval/div2k92
PYTHONPATH=. TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp OMP_NUM_THREADS=4 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m asr.eval_asr --manifest /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/protocols/realce50/protocol.json --ckpt /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm --step 15000 --weights ema --n_loops 1 2 4 --seeds 0 --nr_extra_seed -1 --families bicubic complex --scale_ids x2 x5.3 x10.7 x12 --batch_size 8 --out_dir /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/eval/realce50
```
1,936 images per K; roughly 70-80 min.

## (v) Analysis (CPU) and rendering (GPU)

Analysis; works on a partial grid (lists what is missing), so it can run after (ii)/(iii) and again after
(iv). It refuses to overwrite its outputs: use a new name each time.
```
CUDA_VISIBLE_DEVICES= PYTHONPATH=. TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp /mnt/sde/hyunbin/LoopedVOSR/env/bin/python /mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/zeroshot/analyze_recurrent.py --set satext100 /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/eval/satext100/A_loop_rms_step15000_ema/controlled /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/protocols/satext100/protocol.json --set div2k92 /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/eval/div2k92/A_loop_rms_step15000_ema/controlled /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/protocols/div2k92/protocol.json --set realce50 /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/eval/realce50/A_loop_rms_step15000_ema/controlled /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/protocols/realce50/protocol.json --set realce50_1024 /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/eval/realce50_1024/A_loop_rms_step15000_ema/controlled /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/protocols/realce50_1024/protocol.json --seed 0 --exits 1 2 4 --bootstrap 10000 --boot_seed 0 --ref_scale x4 --out_json /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/analysis/core.json --out_txt /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/analysis/core.txt
```
(`--set` is LABEL UNIT_ROOT PROTOCOL_JSON; drop a `--set` whose units do not exist yet: a set with no unit is an error.)
Self-test of the analysis (CPU, synthetic units, known gains and the lpips sign; prints `SELF-TEST PASSED`):
```
CUDA_VISIBLE_DEVICES= PYTHONPATH=. TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp /mnt/sde/hyunbin/LoopedVOSR/env/bin/python /mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/zeroshot/analyze_recurrent.py --self_test
```

Rendering (GPU): one case per command = (protocol, family, scale) and a selection. Examples: the 4 largest
lpips gains and the 4 largest losses (K=1 -> K=4) at bicubic x8 of SA-Text (512 tiles), and of Part B
(1024 targets shown as 512 tiles):
```
PYTHONPATH=. TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp OMP_NUM_THREADS=4 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python /mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/zeroshot/render_selected.py --manifest /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/protocols/satext100/protocol.json --units /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/eval/satext100/A_loop_rms_step15000_ema/controlled --family bicubic --scale x8 --top_gains 4 --top_losses 4 --ckpt /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm --step 15000 --weights ema --seed 0 --K 1 2 4 --batch_size 4 --tile 0 --out_dir /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/figs/satext100
PYTHONPATH=. TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp OMP_NUM_THREADS=4 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python /mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/zeroshot/render_selected.py --manifest /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/protocols/realce50_1024/protocol.json --units /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/eval/realce50_1024/A_loop_rms_step15000_ema/controlled --family bicubic --scale x8 --top_gains 4 --top_losses 4 --ckpt /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm --step 15000 --weights ema --seed 0 --K 1 2 4 --batch_size 2 --tile 512 --out_dir /mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/figs/realce50_1024
```
Explicit pairs instead: `--pair_ids bicubic/x8/d0/<crop_id> ...` (pair IDs are `<family>/<scale>/d0/<crop_id>`).
It asserts |regenerated lpips - stored| <= 2e-3 per pair and K (`RENDER OK`, else `RENDER MISMATCH`, exit 1;
`render_report.json` lists every difference). Outputs: `<out_dir>/<family>/<scale>/<pair>/{lr_to_target,K1,K2,K4,gt,sheet}.png`.
CPU self-test of the renderer's glue (stub model through the real `asr.eval_asr.evaluate` and `run_unit`):
`... render_selected.py --self_test`.

## Notes

- `--check_trace` is cheap: before any unit, it encodes the manifest's FIRST pair once and runs the DiT three
  times (a K=4 trace with `return_passes`, and independent K=1 and K=2 calls), seed-0 noise; it writes no unit
  and touches none, prints `trace check {1: 0.0, 2: 0.0}` or raises (aborting the run before any unit). Used in
  (i) and the Part B smoke test only.
- `--nr_extra_seed -1` keeps the metric list equal to the main units' (no NIQE/MANIQA).
- 1024 support: `asr.geometry.MAX_CANVAS_SIDE = 1024`, and `canvas_for_target((1024, 1024))` gives a 1024
  canvas with no padding (refused only above 1024). Nothing else to pass besides a smaller `--batch_size`.
