OpenAI Codex v0.175.0
--------
workdir: /mnt/sde/hyunbin/LoopedVOSR
model: gpt-5.6-sol
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 01a264cf-af7f-7fd2-af0e-9f6e6e76b4ba
--------
user
You are the independent, adversarial code reviewer for the EVALUATION side of an experiment ("Looped VOSR"). The code was written by a different model family. Every number the experiment's conclusions rest on is produced by this code, so a silent evaluation bug corrupts everything. Be skeptical and concrete. Do not rubber-stamp.

## What to review
Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (clone of github.com/cswry/VOSR; upstream = HEAD 516f292; nothing committed on top).
Scope (all new files): `eval_looped.py`, `looped_eval/*.py`, `stage0/*.py`, `tests/test_eval_core.py`.
Context you should read but not review (already reviewed and passed): `models/lightningdit.py`, `vosr.py` (working tree; `git diff HEAD` shows the changes), and the released reference pipeline `git show HEAD:inference_vosr_onestep.py`, `git show HEAD:inference_vosr.py`, `git show HEAD:tiled_vae.py`.
Specification: /mnt/sde/hyunbin/LoopedVOSR/plan.md, sections 5.3, 6 (stage 0), 7 and 11 (section 11 overrides earlier sections; 11.4 fixes the evaluation rules; 11.7 records the locked settings: adain colour fix, light decoder, PSNR/SSIM on the Y channel of BT.601 YCbCr).
Data: SA-Text test lv1-3 (`/mnt/nvme1n1/unit_dataset/satext_test_level_deg/lv{1,2,3}` 128px LQ vs `/mnt/nvme1n1/unit_dataset/satext/test` 512px HQ, 1000 pairs each), Real-Text (`/mnt/nvme1n1/unit_dataset/real_text/{LQ,HQ}`, 847 pairs), RealSR (`/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/{test_LR,test_HR}`, 100 pairs), ScreenSR (`/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/{LR_512,HR_512}`, 130 pairs, LR already 512px so scale 1). Existing outputs you may inspect: `/mnt/sdf/hyunbin/LoopedVOSR/eval/`.

## What the code is supposed to do
1. `eval_looped.py`: for a checkpoint (released dir, or a training run dir + step + ema|raw), run the released one-step inference path exactly (LQ bicubic-upscaled to 512 as the released script does, VAE encode in posterior mode, DINOv2 features, `VOSR.sample_onestep`, light-decoder decode, colour fix), with explicit per-image noise and a chosen number of loop passes (`n_loops`) and sampling steps (`n_steps`); compute metrics in memory on the final 8-bit image; write per-image rows and a per-unit summary; skip finished units on rerun.
2. Noise: per image from a CPU generator seeded by (seed, image index in the sorted pair list); identical across models, loop counts, step counts, batch sizes and processing order.
3. Model construction: `loop_fuse` iff the weights contain `loop_fuse.*`; every loop-related constructor option recorded in the run's `args.json` (e.g. `loop_state_norm`) must reach the model; strict loading; `n_loops > 1` refused without `loop_fuse`.
4. Metrics via pyiqa 0.1.15: PSNR and SSIM on Y of BT.601 YCbCr (also RGB and YIQ variants recorded), LPIPS (AlexNet), DISTS, MUSIQ on every seed; NIQE and MANIQA on one seed only.
5. Stage 0 scripts: `block_probe.py` (apply the model's own head to the hidden state after each block and form the HQ latent estimate), `repeat_skip.py` (repeat or skip blocks 8-19 without training), `teacher_gap.py` (25-step teacher vs one-step student from the same noise and LQ), `assert_equivalence.py` (zero-fuse looped model equals the plain model), `repro_variants.py`, `crosscheck_upstream.py`.

## What to hunt for (not exhaustive)
- Any difference from the released inference path that changes pixels: preprocessing/resampling, value ranges, VAE scaling, encode mode, decoder choice, autocast/precision, tiling defaults, `forward` vs `forward_flexible`, model.eval(), 8-bit quantisation (floor vs round), colour-fix source image and order of operations.
- Noise: dependence on batch size, order, device, dtype, dataset length, `--limit`, shards; collisions between seeds and indices (seed*1e6+index); the same noise reused across datasets is fine, but mismatched noise between two models being compared is a blocker.
- Pairing: LQ/HQ mismatch by stem, silent drops, sort order differing between LQ and HQ lists, case/extension handling, `--limit` taking different subsets for different models.
- Metrics: wrong Y definition, wrong data range or channel order, metrics computed on the wrong tensor (pre-colour-fix, float instead of uint8, HQ vs LQ swapped), per-batch vs per-image averaging errors, the last partial batch weighted wrongly, NaN handling, metric networks in train mode, a metric silently computed on resized inputs.
- Unit identity and resume: can a finished unit be skipped when it was produced with different settings (weights ema vs raw, different checkpoint with the same tag, different limit, colour fix, batch size)? Can a crashed unit be mistaken for done? Is the summary computed from all rows?
- Checkpoint resolution and loading: ema/raw mix-up, picking the wrong step, a stale or wrong `args.json`, loop options not reaching the model (evaluating an `rms`-trained checkpoint without normalisation would give silently wrong numbers), strictness.
- `n_loops`/`n_steps` plumbing: passes not applied, applied on only some sampling steps, the local sampler mirror differing from `VOSR.sample_onestep`, `--diagnostics` changing the output.
- Stage 0 scripts: wrong formulas (e.g. the HQ estimate is `noise - u` at t=1, r=0), wrong block indices (off-by-one in "after block k", in the 8-19 span), teacher guidance not matching what the released multi-step script actually does, comparisons that are not from the same noise, an equivalence assert that cannot fail.
- Tests that pass vacuously.

## How to report
Verify every claim against the code on disk; quote file:line. Do not report style, naming, or refactoring suggestions. For each finding give: id (EV-01, ...), severity (BLOCKER = wrong numbers or an invalid comparison; MAJOR = likely to mislead or fail in a real run; MINOR = worth fixing, does not change conclusions), evidence (file:line and what the code does), a concrete failure scenario (inputs/state -> wrong result), and the smallest fix. Most severe first. Under "Verified correct" list, one line each, the important things you checked and found right.

Finish with a final line that begins with the token `G2E-R1-VERDICT-T6W1:` followed by a space and exactly one word, PASS or FINDINGS.

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll trace the evaluation code against the locked spec and released inference scripts, then exercise the tests and targeted edge cases where feasible. I’ll report only reproducible correctness issues with exact line references and minimal fixes.
exec
/bin/bash -lc "pwd && rg --files VOSR | sed -n '1,240p'" in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 0ms:
/mnt/sde/hyunbin/LoopedVOSR
VOSR/LICENSE
VOSR/train_vosr_distill.py
VOSR/README.md
VOSR/inference_vosr_onestep.py
VOSR/assets/overview.jpg
VOSR/assets/vis_comp.jpg
VOSR/assets/logo.png
VOSR/assets/vosr_comparison_figure.png
VOSR/assets/montage_13x10_256px.jpg
VOSR/vosr.py
VOSR/configs/train_txt/train_dataset_tar.txt
VOSR/configs/train_txt/train_dataset_txt.txt
VOSR/configs/train_yml/one_step/VOSR_0.5B.yml
VOSR/configs/train_yml/one_step/VOSR_1.4B.yml
VOSR/configs/train_yml/multi_step/VOSR_0.5B.yml
VOSR/configs/train_yml/multi_step/VOSR_1.4B.yml
VOSR/dataloaders/params_realsr.yml
VOSR/dataloaders/realesrgan_gpu.py
VOSR/dataloaders/realsr_dataset.py
VOSR/configs/looped/satext_train_dataset.txt
VOSR/configs/looped/C_c1.yml
VOSR/configs/looped/A_loop_rms.yml
VOSR/configs/looped/C_loop.yml
VOSR/configs/looped/A_c1.yml
VOSR/configs/looped/A_loop.yml
VOSR/configs/looped/B_c1.yml
VOSR/configs/looped/B_loop.yml
VOSR/models/qwenimage_vae2d.py
VOSR/models/swiglu_ffn.py
VOSR/models/rmsnorm.py
VOSR/models/pos_embed.py
VOSR/models/light_decoder.py
VOSR/models/__init__.py
VOSR/models/lightningdit.py
VOSR/looped_eval/metrics.py
VOSR/looped_eval/data.py
VOSR/looped_eval/__init__.py
VOSR/looped_eval/pipeline.py
VOSR/looped_eval/noise.py
VOSR/looped_eval/summarize.py
VOSR/stage0/repro_variants.py
VOSR/stage0/crosscheck_upstream.py
VOSR/tools/make_satext_list.py
VOSR/requirements.txt
VOSR/eval_looped.py
VOSR/inference_vosr.py
VOSR/train_vosr.py
VOSR/tiled_vae.py
VOSR/stage0/assert_equivalence.py
VOSR/stage0/block_probe.py
VOSR/stage0/common.py
VOSR/stage0/teacher_gap.py
VOSR/stage0/repeat_skip.py
VOSR/tests/gpu_zero_fuse_equiv.py
VOSR/tests/test_looped.py
VOSR/tests/test_eval_core.py
VOSR/preset/datasets/inp_data/Nikon_024_LR4.png

exec
/bin/bash -lc "git status --short && git rev-parse HEAD && rg -n '"'^#{1,4} +(5'"\\.3|6\\b|7\\b|11\\b|11\\.4|11\\.7)' ../plan.md && wc -l ../plan.md eval_looped.py looped_eval/*.py stage0/*.py tests/test_eval_core.py inference_vosr_onestep.py inference_vosr.py tiled_vae.py vosr.py models/lightningdit.py" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
 A configs/looped/A_c1.yml
 A configs/looped/A_loop.yml
 A configs/looped/B_c1.yml
 A configs/looped/B_loop.yml
 A configs/looped/C_c1.yml
 A configs/looped/C_loop.yml
 A configs/looped/satext_train_dataset.txt
 A eval_looped.py
 A looped_eval/__init__.py
 A looped_eval/data.py
 A looped_eval/metrics.py
 A looped_eval/noise.py
 A looped_eval/pipeline.py
 A looped_eval/summarize.py
 M models/lightningdit.py
 A stage0/assert_equivalence.py
 A stage0/block_probe.py
 A stage0/common.py
 A stage0/crosscheck_upstream.py
 A stage0/repeat_skip.py
 A stage0/repro_variants.py
 A stage0/teacher_gap.py
 A tests/gpu_zero_fuse_equiv.py
 A tests/test_eval_core.py
 A tests/test_looped.py
 A tools/make_satext_list.py
 M train_vosr_distill.py
 M vosr.py
?? configs/looped/A_loop_rms.yml
516f292b99cf23c76fdc33351e86dc4f97711fe8
113:### 5.3 Noise and determinism
145:## 6. Stages
166:## 7. Evaluation
203:## 11. Decisions and verification, 2026-12-11
207:### 11.1 User decisions
215:### 11.2 Section 9, checked against VOSR commit `516f292` (2026-09-08)
227:### 11.3 Corrections to section 5
235:### 11.4 Evaluation rules fixed before any run [mine]
245:### 11.5 Coordination with the lipforcing session (agreed 2026-12-11 18:30 KST)
255:### 11.6 Plan sanity review (Codex, round 1 of at most 2, 2026-12-11)
262:### 11.7 Stage 0 item 1: reproduction and locked evaluation settings (2026-12-11)
280:### 11.8 Memory and speed on 48 GB cards (measured 2026-12-11)
286:### 11.9 Code review log (Codex `gpt-5.6-sol`, xhigh)
   299 ../plan.md
   175 eval_looped.py
     1 looped_eval/__init__.py
    49 looped_eval/data.py
    69 looped_eval/metrics.py
    21 looped_eval/noise.py
   249 looped_eval/pipeline.py
    26 looped_eval/summarize.py
    64 stage0/assert_equivalence.py
    75 stage0/block_probe.py
    99 stage0/common.py
    57 stage0/crosscheck_upstream.py
    74 stage0/repeat_skip.py
    65 stage0/repro_variants.py
    88 stage0/teacher_gap.py
   243 tests/test_eval_core.py
   506 inference_vosr_onestep.py
   501 inference_vosr.py
   206 tiled_vae.py
   389 vosr.py
   725 models/lightningdit.py
  3981 total

exec
/bin/bash -lc "nl -ba ../plan.md | sed -n '90,300p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
    90	            for block in self.blocks:
    91	                a = block(a, c0, z, self.feat_rope)
    92	            h = a
    93	    return self.unpatchify(self.final_layer(h, c))
    94	```
    95	
    96	- With `loop_fuse` at zero, every pass reproduces the released model, for any `n_loops`. Assert this numerically before training.
    97	- Time conditioning is identical on every pass. There is no pass index.
    98	- Training samples `n_loops` uniformly from 1–4 per step. Only the last pass carries gradients.
    99	- The VAE and DINOv2 run once. Only the transformer blocks loop.
   100	
   101	### 5.2 Variations
   102	
   103	| Axis | Default | Variations |
   104	|---|---|---|
   105	| What is fed back | Hidden state after the last looped block | (a) HQ estimate only; (b) hidden state and HQ estimate |
   106	| Loop span | All 28 blocks | Blocks 14–27, with 0–13 run once; blocks 8–19, with prefix and suffix run once |
   107	| State normalisation | None | RMS-normalise the fed-back state before `loop_fuse` |
   108	| Maximum training depth | 4 | 2 |
   109	| Negative control | n/a | No anchor: later passes receive only the fed-back state |
   110	
   111	HQ-estimate feedback: decode the previous pass with the head, form `z_hat = z_t − (t − r)·u_prev` (the HQ latent estimate when t=1, r=0), and add it through a new zero-initialised patch embedding. It stays in latent space, so no VAE pass is needed.
   112	
   113	### 5.3 Noise and determinism
   114	
   115	- **Within a forward pass:** the noise is part of the anchor and is identical on every pass. Never resample between passes.
   116	- **Training:** fresh noise per sample, as in VOSR. Do not switch to zero or constant noise by default; the pretrained student expects Gaussian noise.
   117	- **Evaluation:** fixed seeds, with per-image noise derived from seed and image index. Use the same noise for every model and every loop count. Run 3 seeds and report mean and standard deviation.
   118	- **Loss set A:** the noise carries no information about the target at t=1, so the model will learn to ignore it. Report output variance across seeds as a diagnostic. Zero-noise input is an optional variation.
   119	- **Random-number state:** `_rcgm_consistency` resets the CUDA generator state before student calls. Find out why before inserting extra passes, and keep that behaviour intact.
   120	
   121	### 5.4 Loss sets
   122	
   123	All runs start from `VOSR_0.5B_os`. Each loss set is run twice: looped, and single-pass control.
   124	
   125	| Set | Loss | Sampled times | Teacher |
   126	|---|---|---|---|
   127	| A | MSE + 2·LPIPS against ground truth, on the decoded one-step output | t=1, r=0 only | None |
   128	| B | VOSR's distillation loss, unchanged | As released | `VOSR_0.5B_ms` |
   129	| C | B plus λ·A, with A computed on one extra student call at t=1, r=0 | As released, plus (1, 0) | `VOSR_0.5B_ms` |
   130	
   131	- **Set A:** weights follow OSEDiff (LPIPS weight 2). Disable the weak-condition mixing. If backpropagating through the VAE decoder is too costly, use latent MSE plus pixel LPIPS on a smaller batch.
   132	- **Set B:** every student call in a training step (the two gradient calls and the two rollout calls) uses the same sampled loop count. The teacher is never looped.
   133	- **Set C:** start with λ = 0.5. This value is untuned [mine].
   134	- **Not included:** regression on precomputed teacher outputs. It is a possible fourth set.
   135	
   136	### 5.5 Controls
   137	
   138	| Control | What it is | What it rules out |
   139	|---|---|---|
   140	| C0 | Released `VOSR_0.5B_os`, untouched | Evaluation mismatch |
   141	| C1 | Single pass, same loss, steps and data | Gains from fine-tuning itself |
   142	| C2 | C0 and C1 sampled with 2 and 4 steps (`sample_onestep`, `n_steps`) | Gains available from extra compute without a loop. Not meaningful for set A |
   143	| C3 | Two copies of the block stack with separate weights, joined by the same fusion layer | Gains from capacity, not iteration |
   144	
   145	## 6. Stages
   146	
   147	**Stage 0: no training.**
   148	
   149	1. Reproduce the table in section 4 with C0. Stop if it does not reproduce.
   150	2. Run C2 on C0: 1, 2 and 4 sampling steps.
   151	3. Block probe: apply `final_layer` and `unpatchify` to the hidden state after each of the 28 blocks, form the HQ estimate, and plot distance to the final output and to ground truth per block.
   152	4. Repeat-and-skip test: repeat blocks 8–19 once with no training, and skip them, and measure the change.
   153	5. Teacher–student gap: from the same noise and LQ input, compare the teacher's 25-step output with the student's one-step output.
   154	6. Time 100 steps of `train_vosr_distill.py` and record step time and peak memory.
   155	
   156	How to read it [mine]: if the output is finished well before the last block, expect little from set B. If the student already matches the teacher closely, set B has no headroom, and sets A and C become the real experiment.
   157	
   158	**Stage 1: pilot.** Default loop. Sets A, B and C, each looped and C1: six runs of 5K steps at batch 32. Evaluate at 1, 2, 4 and 8 passes. With EMA 0.9999 the average barely moves in 5K steps, so evaluate raw weights or use EMA 0.999.
   159	
   160	**Stage 2: ablations.** On the best loss set from stage 1, run the variations in 5.2 at 5K steps each.
   161	
   162	**Stage 3: full run.** Best configuration, C1 and C3 at 50K steps. Evaluate with C2.
   163	
   164	**Budget [mine]:** about 3–6 hours per 5K-step pilot run on one H100-class GPU for sets B and C, within a factor of two. Stage 0 item 6 replaces this estimate with a measurement.
   165	
   166	## 7. Evaluation
   167	
   168	- **Benchmarks:** RealSR, LSDIR-val (250 images) and ScreenSR (130 pairs), ×4, 512² crops, no tiling, following VOSR's protocol.
   169	- **Metrics:** PSNR, SSIM, LPIPS, DISTS, NIQE, MUSIQ, MANIQA, with VOSR's settings.
   170	- **Loop diagnostics:** per-pass change in hidden state and in output, at 1–8 passes.
   171	- **Cost:** transformer passes, latency and peak memory per configuration.
   172	
   173	## 8. Decision rules
   174	
   175	These thresholds are proposals [mine].
   176	
   177	- **The loop works** if, at 4 passes against C1: LPIPS and DISTS improve by more than twice the seed standard deviation on at least two of three benchmarks, PSNR does not fall, and MUSIQ falls by no more than 1 point.
   178	- **It is iteration, not compute,** if it also beats C2 at equal passes and C3.
   179	- **Stop** if, after stage 1, more passes are within noise of one pass on the same weights for all three loss sets. Report the stage 0 diagnostics with the null result.
   180	
   181	## 9. Verify before building
   182	
   183	- [ ] Repository paths, function names and the forward pass in section 4 against the current repo.
   184	- [ ] Which checkpoint and config flags (`auxiliary_time_cond`, `distill_type`, guidance scale and time window, weak-condition strength) the released student and teacher use.
   185	- [ ] Whether RealSR, LSDIR-val and ScreenSR test sets and VOSR's metric code are available.
   186	- [ ] A training set: VOSR's is unreleased. Candidate: LSDIR plus FFHQ with Real-ESRGAN degradation, as OSEDiff uses.
   187	- [ ] Which VAE decoder inference uses for the 0.5B model (`sd21_lwdecoder.pth` or the stock decoder), for set A.
   188	- [ ] Effect of the `@torch.compile` decorators on block and head when passes alternate between gradient and no-gradient mode. Disable them if they cause recompilation.
   189	- [ ] That `forward_flexible` and the gradient-checkpointing path get the same loop change as `forward`.
   190	- [ ] LoopMap's ablation numbers in section 3 against its PDF (arXiv 2612.10865).
   191	- [ ] The [second-hand] rows in section 3: LoopMR, DOVE, SANA-SR, TinySR, and the OSEDiff ablation.
   192	
   193	## 10. Sources
   194	
   195	- LoopMap, "Structure-from-Motion by Looping a Feedforward Transformer": arxiv.org/abs/2612.10865
   196	- Solv3R: arxiv.org/abs/2611.02857
   197	- Déjà View: arxiv.org/abs/2605.30215
   198	- Depth as Time in One-Step Generative Models: arxiv.org/abs/2610.03626
   199	- VOSR: arxiv.org/abs/2604.03225, github.com/cswry/VOSR
   200	- OSEDiff: arxiv.org/abs/2406.08177
   201	- LoopMR: arxiv.org/abs/2611.14947 (ID inferred from a link, not confirmed)
   202	
   203	## 11. Decisions and verification, 2026-12-11
   204	
   205	This section overrides earlier sections where they conflict.
   206	
   207	### 11.1 User decisions
   208	
   209	- **Training data:** SA-Text train, 105,328 clean 512² crops at `/mnt/nvme1n1/unit_dataset/satext/train`. No stored low-quality inputs exist for this split. Low-quality inputs are synthesized on the fly with VOSR's own `RealESRGAN_degradation` and `params_realsr.yml`, unchanged.
   210	- **Deciding benchmarks:** SA-Text test lv1, lv2, lv3 (1,000 pairs each: `satext_test_level_deg/lv{1,2,3}` 128² against `satext/test` 512²) and Real-Text (847 pairs, `real_text/{LQ,HQ}`), all under `/mnt/nvme1n1/unit_dataset`. Seven image metrics, no OCR metric.
   211	- **Secondary benchmarks:** RealSR (`/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128`) and ScreenSR (`data/ScreenSR`). LSDIR-val is dropped: it is not on this machine.
   212	- **GPUs:** at most 4 of the 8 RTX 5880 Ada (48 GB). Yield any card another user starts using.
   213	- **Check-in:** report after the stage 1 pilot. Stop earlier only if a stop rule fires.
   214	
   215	### 11.2 Section 9, checked against VOSR commit `516f292` (2026-09-08)
   216	
   217	- [x] **Forward pass and function names:** as section 4 describes. `inference_vosr_onestep.py` replaces `model.forward` with `forward_flexible`, so the loop must live in one routine that both call.
   218	- [x] **Flags:** the released `args.json` files carry no `auxiliary_time_cond`. The inference script defaults it to true for the student; the training script builds the teacher with false. Student: `distill_type: rcgm`, `cfg_scale: 0.5`, window 0–1, `weak_cond_strength_aelq: 0.1`. Teacher `cfg_scale: 2.0`.
   219	- [x] **Metric code:** none in the repo beyond LPIPS and MUSIQ through `pyiqa` in the training loop. Use `pyiqa` for all seven.
   220	- [x] **Decoder:** inference loads `sd21_lwdecoder.pth` for the 0.5B model. The training-loop evaluation uses the stock decoder. Set A and all evaluation use the lightweight decoder, frozen.
   221	- [x] **Batch size:** `train_batch_size` is the global batch (`local = train_batch_size // num_processes`), so 32 matches the paper.
   222	- [x] **Data loader:** `dataset_type: txt` reads a text file of image paths, not a folder as the README says.
   223	- [x] **Random-number state:** the model has no dropout, so its forward pass draws no random numbers and the `set_rng_state` calls do nothing as released. The loop count must be drawn outside the forward pass and passed in.
   224	- [ ] **`torch.compile`:** test by running. Open.
   225	- [ ] **Literature rows:** not rechecked. They motivate the design and do not change what is built.
   226	
   227	### 11.3 Corrections to section 5
   228	
   229	- **Gradient switch:** `torch.set_grad_enabled(last and self.training)` would turn gradients back on inside the loss's `no_grad` blocks. Use `torch.is_grad_enabled() and last`.
   230	- **Loop count:** one draw per optimizer step from a generator seeded by (seed, global step). Same value on every GPU and for every student call in that step.
   231	- **Pairing:** a looped run and its control share the seed, so they see the same images, degradations and noise.
   232	- **Single-pass control:** built without `loop_fuse`.
   233	- **Set A inputs:** clean low-quality latent and full DINOv2 features, as at inference. Loss is pixel MSE plus 2 × LPIPS-VGG. Evaluation LPIPS is the `pyiqa` default (AlexNet), a different network.
   234	
   235	### 11.4 Evaluation rules fixed before any run [mine]
   236	
   237	- **Noise:** per-image noise from (seed, image index), identical across models, loop counts and step counts. Three seeds.
   238	- **Weights:** EMA with decay 0.999 is primary for the pilot. Raw weights are reported beside it.
   239	- **Metrics per seed:** PSNR, SSIM, LPIPS, DISTS and MUSIQ on all three seeds. NIQE and MANIQA on the first seed only, to bound cost.
   240	- **Post-processing:** stage 0 runs the released student on RealSR with and without the wavelet colour fix, and with PSNR/SSIM on the Y channel and on RGB. The combination closest to section 4's RealSR row is locked for every later evaluation.
   241	- **Reproduction tolerance:** RealSR PSNR within 0.3 dB, LPIPS within 0.01, MUSIQ within 1.0 of section 4. ScreenSR the same. Outside that, stop.
   242	- **The loop works** if, at 4 passes against the single-pass control: LPIPS and DISTS both improve by more than twice the seed standard deviation on at least three of the four deciding benchmarks; PSNR averaged over the four does not fall; MUSIQ averaged over the four falls by no more than 1 point.
   243	- **Known limit:** the seed standard deviation covers evaluation noise only. Each pilot arm is trained once, so run-to-run training variance is not measured.
   244	
   245	### 11.5 Coordination with the lipforcing session (agreed 2026-12-11 18:30 KST)
   246	
   247	The lipforcing project has full priority on GPUs and storage, always (user ruling). Message that session before every GPU launch.
   248	
   249	- **GPUs tonight:** indices 4–7 only, short interruptible work only, until lipforcing's release message (expected about 20:30 KST, possibly 20:00–21:30). Never 0–3.
   250	- **Blackout:** from that release message until lipforcing's all-clear (expected Sun Dec 13, 10:00–12:00 KST) nothing of ours runs on any GPU. Its 8-GPU run peaks within a few GB of the 48 GB limit per card.
   251	- **Disk:** LoopedVOSR stays under 35 GB total on `/mnt/sde` until the all-clear. No optimizer state saved there. Keep sustained writes modest. The disk will still be tight afterwards; settle the pilot's checkpoint policy before launch.
   252	- **Host RAM:** stay under 100 GB.
   253	- **Consequence:** the stage 1 pilot cannot start before the all-clear. Section 6's checkpoint settings must change: final clean weights only.
   254	
   255	### 11.6 Plan sanity review (Codex, round 1 of at most 2, 2026-12-11)
   256	
   257	Verdict: two findings, both confirmed and fixed in place. Output in `reviews/gate1_r1_out.md`.
   258	
   259	- **F1:** section 4 called the teacher's first branch "full condition" without saying its LQ latent is lightly noised. Wording fixed. Set B uses the released loss unchanged, so nothing built changes.
   260	- **F2:** Real-Text has 847 pairs, not 849. My count had included the two directory entries. Fixed in 11.1.
   261	
   262	### 11.7 Stage 0 item 1: reproduction and locked evaluation settings (2026-12-11)
   263	
   264	Released `VOSR_0.5B_os`, seed 0, one step, through `eval_looped.py`. The pipeline is pixel-identical to the unmodified released script on 8 RealSR images (max difference 0).
   265	
   266	| Benchmark | Setting | PSNR-Y | SSIM-Y | LPIPS | DISTS | MUSIQ |
   267	|---|---|---|---|---|---|---|
   268	| RealSR | Paper | 25.42 | 0.7220 | 0.2856 | 0.2110 | 69.78 |
   269	| RealSR | light decoder, adain | 25.23 | 0.7196 | 0.2845 | 0.2088 | 69.78 |
   270	| RealSR | light decoder, wavelet | 24.84 | 0.7117 | 0.2878 | 0.2106 | 69.91 |
   271	| RealSR | light decoder, no fix | 24.44 | 0.7112 | 0.2862 | 0.2087 | 69.95 |
   272	| ScreenSR | Paper | 21.94 | 0.6142 | 0.2198 | 0.1405 | 71.93 |
   273	| ScreenSR | light decoder, adain | 21.89 | 0.6127 | 0.2216 | 0.1421 | 72.04 |
   274	| ScreenSR | light decoder, wavelet | 21.88 | 0.6129 | 0.2155 | 0.1373 | 72.07 |
   275	
   276	- **Locked for every later evaluation:** adain colour fix, light decoder, PSNR and SSIM on the Y channel of BT.601 YCbCr (`pyiqa` `color_space='ycbcr'`; its default Y is YIQ and reads about 1.3 dB lower).
   277	- **Stop-gate:** passed. Both benchmarks are inside the 11.4 tolerances with the locked settings.
   278	- **Notes:** the released script's default is wavelet, which leaves RealSR PSNR 0.58 dB low. ScreenSR is evaluated at scale 1 (its LR images are already 512²). VAE posterior sample versus mode makes no difference to 4 decimals.
   279	
   280	### 11.8 Memory and speed on 48 GB cards (measured 2026-12-11)
   281	
   282	- The released training script runs out of memory at 32 and at 16 images per card. 8 per card fits for set B; set A needs 4 per card because the pixel loss backpropagates through the decoder.
   283	- Released set B without the loop: about 8 GPU-seconds per optimizer step at global batch 32. Looped set B on one card: 7.5 s (1 pass) to 14.1 s (4 passes), about 10.9 s on average.
   284	- Set A on four cards: about 2.7 s per step looped. On two cards: about 4.2 s per step for the control.
   285	
   286	### 11.9 Code review log (Codex `gpt-5.6-sol`, xhigh)
   287	
   288	**Training side** (`models/lightningdit.py`, `vosr.py`, `train_vosr_distill.py`, `configs/looped/`, `tools/`, `tests/test_looped.py`, `tests/gpu_zero_fuse_equiv.py`): **PASS at round 2**, 2026-12-11 19:53 KST. Outputs in `reviews/gate2_train_r{1,2}_out.md`.
   289	
   290	- Round 1: no blockers. Verified correct: loop semantics and gradient paths, default path bit-identical to upstream, loop-count plumbing, set A/B/C conventions, sampler isolation, EMA, all seven configs.
   291	- Round 1 findings and outcome:
   292	  - TR-01 (major): strict weight-loading check aborted the unchanged upstream config. Fixed with opt-in `strict_init`, set in our configs.
   293	  - TR-02 (major): a resume restarts data order and crops, so a resumed run loses pairing with its partner. Accepted as a limit; every resume is recorded in `<run>/resume_events.jsonl`. **Run each pilot pair without interruption, or treat a resumed pair as unpaired.**
   294	  - TR-03 (major): upstream's `_resume` suffix moves the output folder when `resume_ckpt` is set. Guarded: our configs refuse it. Resume by rerunning the identical command.
   295	  - TR-04 (minor): step log held one rank's loss. Now reduced across ranks.
   296	  - TR-05 (minor): GPU equivalence script could not fail. Now asserts.
   297	- Runs started before this review (try-runs, 2026-12-11 evening): `A_loop`, `A_c1`, `A_loop_rms` under `/mnt/sdf/hyunbin/LoopedVOSR/runs/`. None of the five findings changes what those runs compute, but `A_c1` was resumed once and the arms used different GPU layouts, so they are unpaired.
   298	
   299	**Evaluation side** (`eval_looped.py`, `looped_eval/`, `stage0/`, `tests/test_eval_core.py`): not yet reviewed.

exec
/bin/bash -lc 'for f in eval_looped.py looped_eval/data.py looped_eval/noise.py looped_eval/metrics.py looped_eval/summarize.py looped_eval/pipeline.py stage0/common.py stage0/block_probe.py stage0/repeat_skip.py stage0/teacher_gap.py stage0/assert_equivalence.py stage0/repro_variants.py stage0/crosscheck_upstream.py tests/test_eval_core.py; do echo "===== $f ====="; nl -ba "$f"; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 55ms:
===== eval_looped.py =====
     1	"""Looped VOSR evaluation: fixed-noise inference + in-memory metrics, resumable per unit.
     2	
     3	A unit is (checkpoint tag, dataset, seed, n_steps, n_loops, colour fix). Each finished unit has
     4	  <out_dir>/<tag>/<dataset>/<unit>.jsonl         one row per image
     5	  <out_dir>/<tag>/<dataset>/<unit>.summary.json  means + cost + config (written last = done marker)
     6	Both are written atomically; units whose summary exists are skipped.
     7	
     8	Example (released student, RealSR + ScreenSR, two colour fixes):
     9	  CUDA_VISIBLE_DEVICES=6 python eval_looped.py --ckpt preset/ckpts/VOSR_0.5B_os \
    10	      --datasets realsr screensr --seeds 0 --n_steps 1 --n_loops 1 --color_fix wavelet nofix
    11	"""
    12	import argparse
    13	import json
    14	import os
    15	import time
    16	
    17	import numpy as np
    18	import torch
    19	from PIL import Image
    20	
    21	from looped_eval.pipeline import Pipeline, resolve_checkpoint, to_uint8, color_fix, COLOR_FIXES
    22	from looped_eval.data import DATASETS, dataset_pairs
    23	from looped_eval.noise import batch_noise, __doc__ as NOISE_DOC
    24	from looped_eval.metrics import Metrics, EVERY_SEED, FIRST_SEED_ONLY
    25	
    26	
    27	def unit_name(seed, n_steps, n_loops, cf, limit=None):
    28	    return f'seed{seed}_steps{n_steps}_loops{n_loops}_{cf}' + (f'_first{limit}' if limit else '')
    29	
    30	
    31	def atomic_write(path, text):
    32	    tmp = f'{path}.tmp{os.getpid()}'
    33	    with open(tmp, 'w') as f:
    34	        f.write(text)
    35	    os.replace(tmp, path)
    36	
    37	
    38	def unit_done(out_base, name):
    39	    return os.path.isfile(os.path.join(out_base, name + '.summary.json'))
    40	
    41	
    42	def mean(xs):
    43	    return float(np.mean(xs)) if len(xs) else None
    44	
    45	
    46	def parse():
    47	    p = argparse.ArgumentParser()
    48	    p.add_argument('--ckpt', required=True, help='released ckpt dir or a training run dir')
    49	    p.add_argument('--step', type=int, default=None, help='checkpoint step (run dirs only)')
    50	    p.add_argument('--weights', choices=['ema', 'raw'], default='ema')
    51	    p.add_argument('--tag', default=None, help='override the checkpoint tag used in output paths')
    52	    p.add_argument('--datasets', nargs='+', default=['realsr', 'screensr'], choices=sorted(DATASETS))
    53	    p.add_argument('--seeds', nargs='+', type=int, default=[0])
    54	    p.add_argument('--n_steps', nargs='+', type=int, default=[1])
    55	    p.add_argument('--n_loops', nargs='+', type=int, default=[1])
    56	    p.add_argument('--color_fix', nargs='+', default=['wavelet'], choices=COLOR_FIXES)
    57	    p.add_argument('--out_dir', default='/mnt/sdf/hyunbin/LoopedVOSR/eval')
    58	    p.add_argument('--batch_size', type=int, default=8)
    59	    p.add_argument('--device', default='cuda')
    60	    p.add_argument('--save_images', type=int, default=16, help='save first N outputs per unit (seed 0 only)')
    61	    p.add_argument('--nr_extra_seed', type=int, default=0,
    62	                   help='NIQE and MANIQA are computed only for this seed (-1: never)')
    63	    p.add_argument('--diagnostics', action='store_true', help='per-pass relative change (looped ckpts)')
    64	    p.add_argument('--limit', type=int, default=None, help='first N images only (debug/cross-check)')
    65	    return p.parse_args()
    66	
    67	
    68	def run_config(pipe, metrics, a, tag, dataset, pairs, scale, seed, n_steps, n_loops, cfs):
    69	    out_base = os.path.join(a.out_dir, tag, dataset)
    70	    names = {cf: unit_name(seed, n_steps, n_loops, cf, a.limit) for cf in cfs}
    71	    metric_names = EVERY_SEED + (FIRST_SEED_ONLY if seed == a.nr_extra_seed else [])
    72	    rows = {cf: [] for cf in cfs}
    73	    diag_dh, diag_du = [], []
    74	    t_model, t_model_warm, peak = 0.0, 0.0, 0
    75	    resident = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    76	    for b0 in range(0, len(pairs), a.batch_size):
    77	        batch = pairs[b0:b0 + a.batch_size]
    78	        idx = list(range(b0, b0 + len(batch)))
    79	        if torch.cuda.is_available():
    80	            torch.cuda.synchronize()
    81	            torch.cuda.reset_peak_memory_stats()
    82	        t0 = time.perf_counter()
    83	        inputs = pipe.load_inputs([p[1] for p in batch], scale)
    84	        lq_latent, z_fea = pipe.encode(inputs)
    85	        noise = batch_noise(seed, idx, lq_latent.shape[1:])
    86	        latent, diag = pipe.sample(lq_latent, z_fea, noise, n_steps, n_loops, a.diagnostics)
    87	        sr_u8 = to_uint8(pipe.decode(latent))
    88	        if torch.cuda.is_available():
    89	            torch.cuda.synchronize()
    90	            peak = max(peak, torch.cuda.max_memory_allocated())
    91	        dt = time.perf_counter() - t0
    92	        t_model += dt
    93	        if b0 > 0:
    94	            t_model_warm += dt
    95	        if diag:
    96	            for k in range(len(batch)):
    97	                diag_dh.append([s[k] for s in diag['rel_dh']])  # [n_steps][K-1]
    98	                diag_du.append([s[k] for s in diag['rel_du']])
    99	        hq_u8 = [np.asarray(Image.open(p[2]).convert('RGB')) for p in batch]
   100	        for cf in cfs:
   101	            fixed = [color_fix(sr, inp, cf) for sr, inp in zip(sr_u8, inputs)]
   102	            assert all(f.shape == h.shape for f, h in zip(fixed, hq_u8)), 'SR/HQ size mismatch'
   103	            sc = metrics(fixed, hq_u8, metric_names)
   104	            for k, (stem, _, _) in enumerate(batch):
   105	                rows[cf].append({'index': idx[k], 'stem': stem, **{m: sc[m][k] for m in metric_names}})
   106	                if seed == 0 and idx[k] < a.save_images:
   107	                    d = os.path.join(out_base, names[cf] + '_images')
   108	                    os.makedirs(d, exist_ok=True)
   109	                    Image.fromarray(fixed[k]).save(os.path.join(d, stem + '.png'))
   110	        print(f'[{tag}/{dataset}/seed{seed}/steps{n_steps}/loops{n_loops}] '
   111	              f'{b0 + len(batch)}/{len(pairs)}', flush=True)
   112	
   113	    n = len(pairs)
   114	    n_warm = n - min(a.batch_size, n)
   115	    for cf in cfs:
   116	        summary = {
   117	            'tag': tag, 'dataset': dataset, 'seed': seed, 'n_steps': n_steps, 'n_loops': n_loops,
   118	            'color_fix': cf, 'n_images': n, 'limit': a.limit,
   119	            'weights': pipe.weight_path, 'model_loop_kwargs': pipe.model.loop_kwargs,
   120	            'shared_sampler': pipe.shared_sampler and not (a.diagnostics and n_loops > 1),
   121	            'metrics': {m: mean([r[m] for r in rows[cf]]) for m in metric_names},
   122	            'sec_per_image': t_model / n,
   123	            'sec_per_image_excl_first_batch': (t_model_warm / n_warm) if n_warm else None,
   124	            'peak_gpu_mem_gb': peak / 2**30, 'resident_gpu_mem_gb_before_unit': resident / 2**30,
   125	            'timing_scope': 'LQ load + resize + VAE encode + DINOv2 + sampling + decode + quantise; '
   126	                            'excludes colour fix and metrics; peak memory includes resident metric nets',
   127	            'batch_size': a.batch_size, 'noise': NOISE_DOC.strip(),
   128	            'torch': torch.__version__,
   129	        }
   130	        if diag_dh:
   131	            dh, du = np.array(diag_dh), np.array(diag_du)  # (N, n_steps, K-1)
   132	            summary['diagnostics'] = {
   133	                'rel_dh_mean_per_step_pass': dh.mean(0).tolist(),
   134	                'rel_du_mean_per_step_pass': du.mean(0).tolist(),
   135	            }
   136	            for r, h, u in zip(rows[cf], diag_dh, diag_du):
   137	                r['rel_dh'], r['rel_du'] = h, u
   138	        os.makedirs(out_base, exist_ok=True)
   139	        atomic_write(os.path.join(out_base, names[cf] + '.jsonl'),
   140	                     ''.join(json.dumps(r) + '\n' for r in rows[cf]))
   141	        atomic_write(os.path.join(out_base, names[cf] + '.summary.json'), json.dumps(summary, indent=1))
   142	        print(f'DONE {tag}/{dataset}/{names[cf]}: ' +
   143	              ' '.join(f'{m}={v:.4f}' for m, v in summary['metrics'].items()), flush=True)
   144	
   145	
   146	def main():
   147	    a = parse()
   148	    weight_path, args_json, tag = resolve_checkpoint(a.ckpt, a.step, a.weights)
   149	    tag = a.tag or tag
   150	    pipe = None
   151	    metrics = None
   152	    for dataset in a.datasets:
   153	        pairs, scale = dataset_pairs(dataset)
   154	        if a.limit:
   155	            pairs = pairs[:a.limit]
   156	        out_base = os.path.join(a.out_dir, tag, dataset)
   157	        for seed in a.seeds:
   158	            for n_steps in a.n_steps:
   159	                for n_loops in a.n_loops:
   160	                    cfs = [cf for cf in a.color_fix
   161	                           if not unit_done(out_base, unit_name(seed, n_steps, n_loops, cf, a.limit))]
   162	                    if not cfs:
   163	                        print(f'skip (done): {tag}/{dataset} seed{seed} steps{n_steps} loops{n_loops}')
   164	                        continue
   165	                    if pipe is None:
   166	                        pipe = Pipeline(weight_path, args_json, a.device)
   167	                        pipe.weight_path = weight_path
   168	                        if any(L > 1 for L in a.n_loops) and not pipe.model.has_loop_fuse:
   169	                            raise SystemExit(f'n_loops > 1 requested but {weight_path} has no loop_fuse')
   170	                        metrics = Metrics(EVERY_SEED + FIRST_SEED_ONLY, a.device)
   171	                    run_config(pipe, metrics, a, tag, dataset, pairs, scale, seed, n_steps, n_loops, cfs)
   172	
   173	
   174	if __name__ == '__main__':
   175	    main()
===== looped_eval/data.py =====
     1	"""Benchmark definitions and LQ/HQ pairing.
     2	
     3	Each dataset is (LQ dir, HQ dir, upscale factor applied to the LQ image, expected pair count).
     4	Pairs are matched by filename stem; the pair list is sorted by stem, and the position in that
     5	sorted list is the image index used for noise (looped_eval.noise).
     6	"""
     7	import os
     8	
     9	IMG_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}
    10	
    11	_NV = '/mnt/nvme1n1/unit_dataset'
    12	DATASETS = {
    13	    'satext_lv1': (f'{_NV}/satext_test_level_deg/lv1', f'{_NV}/satext/test', 4, 1000),
    14	    'satext_lv2': (f'{_NV}/satext_test_level_deg/lv2', f'{_NV}/satext/test', 4, 1000),
    15	    'satext_lv3': (f'{_NV}/satext_test_level_deg/lv3', f'{_NV}/satext/test', 4, 1000),
    16	    'realtext': (f'{_NV}/real_text/LQ', f'{_NV}/real_text/HQ', 4, 847),
    17	    'realsr': ('/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_LR',
    18	               '/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR', 4, 100),
    19	    # ScreenSR ships LR already at 512x512 (same size as HR), so the upscale factor is 1.
    20	    'screensr': ('/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/LR_512',
    21	                 '/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512', 1, 130),
    22	}
    23	
    24	
    25	def _stem_map(folder):
    26	    out = {}
    27	    for f in os.listdir(folder):
    28	        stem, ext = os.path.splitext(f)
    29	        if ext.lower() in IMG_EXTENSIONS:
    30	            assert stem not in out, f'duplicate stem {stem!r} in {folder}'
    31	            out[stem] = os.path.join(folder, f)
    32	    return out
    33	
    34	
    35	def list_pairs(lq_dir, hq_dir, expected=None):
    36	    """Return [(stem, lq_path, hq_path)] sorted by stem. Asserts a full 1:1 pairing."""
    37	    lq, hq = _stem_map(lq_dir), _stem_map(hq_dir)
    38	    only_lq, only_hq = sorted(set(lq) - set(hq)), sorted(set(hq) - set(lq))
    39	    assert not only_lq and not only_hq, (
    40	        f'unpaired files: {len(only_lq)} LQ-only (e.g. {only_lq[:3]}), '
    41	        f'{len(only_hq)} HQ-only (e.g. {only_hq[:3]}) in {lq_dir} vs {hq_dir}')
    42	    if expected is not None:
    43	        assert len(lq) == expected, f'{lq_dir}: expected {expected} pairs, found {len(lq)}'
    44	    return [(s, lq[s], hq[s]) for s in sorted(lq)]
    45	
    46	
    47	def dataset_pairs(name):
    48	    lq_dir, hq_dir, scale, n = DATASETS[name]
    49	    return list_pairs(lq_dir, hq_dir, n), scale
===== looped_eval/noise.py =====
     1	"""Per-image sampling noise, independent of model, loop count, step count, batch size and order.
     2	
     3	Formula: noise for image `index` (position in the stem-sorted pair list) under `seed` is
     4	    g = torch.Generator('cpu').manual_seed(seed * 1_000_000 + index)
     5	    torch.randn(shape, generator=g, dtype=torch.float32)
     6	with shape = latent shape of one image, (4, H/8, W/8) = (4, 64, 64) for 512x512 output.
     7	It is drawn on the CPU and moved to the device afterwards.
     8	"""
     9	import torch
    10	
    11	SEED_STRIDE = 1_000_000
    12	
    13	
    14	def image_noise(seed, index, shape):
    15	    assert 0 <= index < SEED_STRIDE
    16	    g = torch.Generator('cpu').manual_seed(seed * SEED_STRIDE + index)
    17	    return torch.randn(tuple(shape), generator=g, dtype=torch.float32)
    18	
    19	
    20	def batch_noise(seed, indices, shape, device='cpu'):
    21	    return torch.stack([image_noise(seed, i, shape) for i in indices]).to(device)
===== looped_eval/metrics.py =====
     1	"""Image metrics through pyiqa, computed on 8-bit images (what a saved PNG holds).
     2	
     3	Import looped_eval.pipeline first so torch.hub points at preset/ckpts/torch_cache; pyiqa then
     4	caches its weights under preset/ckpts/torch_cache/pyiqa.
     5	
     6	Names -> pyiqa constructor (pyiqa 0.1.15):
     7	  psnr_rgb   create_metric('psnr', test_y_channel=False)                      RGB, data range 1
     8	  psnr_y     create_metric('psnr', test_y_channel=True, color_space='ycbcr')   BT.601 Y (BasicSR/Matlab)
     9	  psnr_yiq   create_metric('psnry')            pyiqa default Y: YIQ luma, the package default
    10	  ssim_rgb   create_metric('ssimc')
    11	  ssim_y     create_metric('ssim', test_y_channel=True, color_space='ycbcr')
    12	  ssim_yiq   create_metric('ssim')             pyiqa default Y (YIQ)
    13	  lpips      create_metric('lpips')            AlexNet, v0.1
    14	  dists, musiq (koniq10k), niqe, maniqa (koniq): pyiqa defaults.
    15	MANIQA takes fixed uniform crops in eval mode; it is still called one image at a time so that
    16	its score cannot depend on batch composition.
    17	"""
    18	import numpy as np
    19	import torch
    20	
    21	import pyiqa
    22	
    23	SPECS = {
    24	    'psnr_rgb': ('psnr', dict(test_y_channel=False)),
    25	    'psnr_y': ('psnr', dict(test_y_channel=True, color_space='ycbcr')),
    26	    'psnr_yiq': ('psnry', {}),
    27	    'ssim_rgb': ('ssimc', {}),
    28	    'ssim_y': ('ssim', dict(test_y_channel=True, color_space='ycbcr')),
    29	    'ssim_yiq': ('ssim', {}),
    30	    'lpips': ('lpips', {}),
    31	    'dists': ('dists', {}),
    32	    'musiq': ('musiq', {}),
    33	    'niqe': ('niqe', {}),
    34	    'maniqa': ('maniqa', {}),
    35	}
    36	EVERY_SEED = ['psnr_rgb', 'psnr_y', 'psnr_yiq', 'ssim_rgb', 'ssim_y', 'ssim_yiq',
    37	              'lpips', 'dists', 'musiq']
    38	FIRST_SEED_ONLY = ['niqe', 'maniqa']
    39	PER_IMAGE = {'maniqa'}
    40	
    41	
    42	def u8_to_tensor(imgs, device):
    43	    """list of HxWx3 uint8 -> float (N,3,H,W) in [0,1]."""
    44	    a = np.stack(imgs).astype(np.float32) / 255.0
    45	    return torch.from_numpy(a).permute(0, 3, 1, 2).contiguous().to(device)
    46	
    47	
    48	class Metrics:
    49	    def __init__(self, names, device):
    50	        self.device = device
    51	        self.m = {n: pyiqa.create_metric(SPECS[n][0], device=device, **SPECS[n][1]) for n in names}
    52	
    53	    @torch.no_grad()
    54	    def __call__(self, sr_u8, hq_u8, names=None):
    55	        """Per-image scores {name: [float]*N} for the requested names."""
    56	        sr = u8_to_tensor(sr_u8, self.device)
    57	        hq = u8_to_tensor(hq_u8, self.device)
    58	        out = {}
    59	        for n in (names or self.m):
    60	            m = self.m[n]
    61	            if n in PER_IMAGE:
    62	                s = torch.cat([m(sr[i:i + 1]).flatten() for i in range(sr.shape[0])])
    63	            elif m.metric_mode == 'FR':
    64	                s = m(sr, hq).flatten()
    65	            else:
    66	                s = m(sr).flatten()
    67	            assert s.numel() == sr.shape[0], (n, s.shape)
    68	            out[n] = [float(v) for v in s.cpu()]
    69	        return out
===== looped_eval/summarize.py =====
     1	"""Print every finished unit under an eval dir as one table row (mean metrics).
     2	
     3	  python -m looped_eval.summarize /mnt/sdf/hyunbin/LoopedVOSR/eval [--metrics psnr_y ssim_y lpips ...]
     4	"""
     5	import argparse
     6	import glob
     7	import json
     8	import os
     9	
    10	
    11	def main():
    12	    p = argparse.ArgumentParser()
    13	    p.add_argument('root')
    14	    p.add_argument('--metrics', nargs='+',
    15	                   default=['psnr_y', 'psnr_rgb', 'ssim_y', 'ssim_rgb', 'lpips', 'dists', 'musiq', 'niqe', 'maniqa'])
    16	    a = p.parse_args()
    17	    print('tag dataset seed steps loops fix n ' + ' '.join(a.metrics) + ' sec/img')
    18	    for f in sorted(glob.glob(os.path.join(a.root, '*', '*', '*.summary.json'))):
    19	        s = json.load(open(f))
    20	        vals = [s['metrics'].get(m) for m in a.metrics]
    21	        print(s['tag'], s['dataset'], s['seed'], s['n_steps'], s['n_loops'], s['color_fix'], s['n_images'],
    22	              ' '.join('-' if v is None else f'{v:.4f}' for v in vals), f"{s['sec_per_image']:.3f}")
    23	
    24	
    25	if __name__ == '__main__':
    26	    main()
===== looped_eval/pipeline.py =====
     1	"""Released one-step inference path (inference_vosr_onestep.py, non-tiled branch) with fixed noise.
     2	
     3	Mirrors the released script step by step:
     4	  PIL bicubic resize of the LQ image by `scale` -> to_tensor*2-1 -> encode_dispatch (posterior mode,
     5	  no VAE tiling) -> DINOv2 features (released get_venc_features) -> one-step flow sampling ->
     6	  decode_dispatch with the light decoder -> ToPILImage quantisation (truncating, x*255 -> uint8)
     7	  -> colour fix (released wavelet_color_fix / adain_color_fix).
     8	The only change is that the initial noise is supplied (looped_eval.noise) instead of
     9	torch.randn_like on the global CUDA generator.
    10	"""
    11	import argparse
    12	import glob
    13	import inspect
    14	import json
    15	import os
    16	import sys
    17	
    18	import numpy as np
    19	import torch
    20	from PIL import Image
    21	from safetensors.torch import load_file
    22	from torchvision import transforms
    23	
    24	VOSR_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    25	CKPT_ROOT = os.path.join(VOSR_ROOT, 'preset', 'ckpts')
    26	TORCH_CACHE = os.path.join(CKPT_ROOT, 'torch_cache')
    27	if VOSR_ROOT not in sys.path:
    28	    sys.path.insert(0, VOSR_ROOT)
    29	
    30	import inference_vosr_onestep as ref  # noqa: E402  (released helpers; sets a cwd-relative hub dir)
    31	from models.lightningdit import LightningDiT  # noqa: E402
    32	from models.light_decoder import LightDecoder  # noqa: E402
    33	from tiled_vae import encode_dispatch, decode_dispatch  # noqa: E402
    34	from vosr import VOSR  # noqa: E402
    35	
    36	# The released script calls torch.hub.set_dir('preset/ckpts/torch_cache') relative to its cwd
    37	# (VOSR/). Point it at the same directory absolutely so DINOv2 and pyiqa weights resolve there
    38	# from any cwd. pyiqa reads torch.hub.get_dir() at import, so import pyiqa after this module.
    39	torch.hub.set_dir(TORCH_CACHE)
    40	
    41	COLOR_FIXES = ('wavelet', 'adain', 'nofix')
    42	
    43	
    44	# ----------------------------------------------------------------------------- checkpoints
    45	
    46	def resolve_checkpoint(ckpt, step=None, weights='ema'):
    47	    """Return (weight_path, args_json_path, tag).
    48	
    49	    Released dir: <ckpt>/checkpoints/ema_model.safetensors (+ <ckpt>/args.json); `step` must be None.
    50	    Run dir: <ckpt>/checkpoints/checkpoint-<step>/clean_weights/{ema_model|model}.safetensors, as
    51	    train_vosr_distill.py saves it (the older <ckpt>/checkpoint-<step>/ is also accepted), with
    52	    <ckpt>/args.json. <step> is matched numerically (any zero padding).
    53	    """
    54	    ckpt = os.path.abspath(ckpt)
    55	    fname = {'ema': 'ema_model.safetensors', 'raw': 'model.safetensors'}[weights]
    56	    args_json = os.path.join(ckpt, 'args.json')
    57	    assert os.path.isfile(args_json), f'missing {args_json}'
    58	    if step is None:
    59	        path = os.path.join(ckpt, 'checkpoints', fname)
    60	        tag = f'{os.path.basename(ckpt)}_{weights}'
    61	    else:
    62	        # the training script saves under <run>/checkpoints/checkpoint-XXXXXXXX/
    63	        cands = glob.glob(os.path.join(ckpt, 'checkpoints', 'checkpoint-*')) + glob.glob(os.path.join(ckpt, 'checkpoint-*'))
    64	        hits = [d for d in cands
    65	                if d.rsplit('-', 1)[-1].isdigit() and int(d.rsplit('-', 1)[-1]) == step]
    66	        assert len(hits) == 1, f'expected one checkpoint-* dir for step {step} in {ckpt}, got {hits}'
    67	        path = os.path.join(hits[0], 'clean_weights', fname)
    68	        tag = f'{os.path.basename(ckpt)}_step{step}_{weights}'
    69	    assert os.path.isfile(path), f'missing weights {path}'
    70	    return path, args_json, tag
    71	
    72	
    73	def load_run_args(args_json):
    74	    """args.json as a Namespace, with the released script's inference defaults filled in."""
    75	    with open(args_json) as f:
    76	        a = argparse.Namespace(**json.load(f))
    77	    if getattr(a, 'auxiliary_time_cond', None) is None:  # released onestep script default
    78	        a.auxiliary_time_cond = True
    79	    a.auxiliary_time_cond = bool(a.auxiliary_time_cond)
    80	    a.posterior_mode = True  # released CLI default (--posterior_mode, BooleanOptionalAction, True)
    81	    a.vae_tile_size = 0      # released default: full-image VAE
    82	    a.ae_path = os.path.join(VOSR_ROOT, getattr(a, 'ae_path', 'preset/ckpts/stable-diffusion-2-1-base'))
    83	    return a
    84	
    85	
    86	def model_kwargs(args, auxiliary_time_cond=None, **extra):
    87	    """LightningDiT constructor arguments exactly as the released scripts pass them."""
    88	    base = 4 if args.ae_type == 'sd2' else 16
    89	    return dict(
    90	        input_size=args.resolution // 8, patch_size=args.patch_size,
    91	        in_channels=2 * base, out_channels=base, hidden_size=args.dim, depth=args.depth,
    92	        num_heads=args.num_heads, mlp_ratio=args.mlp_ratio, z_dims=args.enc_dim,
    93	        encdim_ratio=args.encdim_ratio,
    94	        auxiliary_time_cond=args.auxiliary_time_cond if auxiliary_time_cond is None else auxiliary_time_cond,
    95	        use_qknorm=args.use_qknorm, use_swiglu=args.use_swiglu, use_rope=args.use_rope,
    96	        use_rmsnorm=args.use_rmsnorm, wo_shift=args.wo_shift,
    97	        num_fused_layers=len(args.layer_dinov2b_list), **extra)
    98	
    99	
   100	# args.json keys containing 'loop': those that change the model -> LightningDiT ctor argument,
   101	# and those that only affect training. Any other 'loop' key is an error (it may change the model).
   102	LOOP_CTOR_KEYS = {'loop': 'loop_fuse', 'loop_state_norm': 'loop_state_norm'}
   103	LOOP_TRAIN_ONLY_KEYS = {'loop_max_depth', 'loop_fuse_lr_mult', 'inloop_eval'}
   104	
   105	
   106	def loop_kwargs(args, has_loop_weights):
   107	    """Loop-related LightningDiT kwargs from args.json, checked against the weights.
   108	
   109	    loop_fuse: args.json `loop` if recorded (must agree with loop_fuse.* in the weights), else
   110	    whether the weights contain loop_fuse.* (released checkpoints). Other ctor keys are passed
   111	    through only when recorded. Unknown 'loop' keys raise."""
   112	    rec = vars(args)
   113	    unknown = sorted(k for k in rec if 'loop' in k and k not in LOOP_CTOR_KEYS and k not in LOOP_TRAIN_ONLY_KEYS)
   114	    if unknown:
   115	        raise ValueError(f'unrecognised loop-related args.json keys {unknown}: '
   116	                         f'add them to LOOP_CTOR_KEYS or LOOP_TRAIN_ONLY_KEYS in looped_eval/pipeline.py')
   117	    if 'loop' in rec and bool(rec['loop']) != has_loop_weights:
   118	        raise ValueError(f'args.json loop={rec["loop"]} but weights '
   119	                         f'{"contain" if has_loop_weights else "lack"} loop_fuse.*')
   120	    kw = {'loop_fuse': True} if has_loop_weights else {}
   121	    kw.update({LOOP_CTOR_KEYS[k]: rec[k] for k in LOOP_CTOR_KEYS if k in rec and k != 'loop'})
   122	    params = inspect.signature(LightningDiT.__init__).parameters
   123	    missing = [k for k in kw if k not in params]
   124	    if missing:
   125	        raise ValueError(f'checkpoint needs LightningDiT arguments {missing} that this code lacks')
   126	    return kw
   127	
   128	
   129	def build_model(args, state_dict, auxiliary_time_cond=None):
   130	    """LightningDiT as the released script builds it, plus the loop options (loop_kwargs).
   131	    Loads strictly: any missing or unexpected key is an error."""
   132	    has_loop = any(k.startswith('loop_fuse.') for k in state_dict)
   133	    kw = loop_kwargs(args, has_loop)
   134	    model = LightningDiT(**model_kwargs(args, auxiliary_time_cond, **kw))
   135	    model.load_state_dict(state_dict, strict=True)
   136	    model.has_loop_fuse = has_loop
   137	    model.loop_kwargs = kw
   138	    return model
   139	
   140	
   141	# ----------------------------------------------------------------------------- pipeline
   142	
   143	class Pipeline:
   144	    def __init__(self, weight_path, args_json, device='cuda', auxiliary_time_cond=None):
   145	        self.device = device
   146	        self.args = args = load_run_args(args_json)
   147	        assert args.ae_type == 'sd2', 'only the sd2 / light-decoder models are supported'
   148	        from diffusers import AutoencoderKL
   149	        self.vae = AutoencoderKL.from_pretrained(args.ae_path, subfolder='vae').to(device).eval()
   150	        ck = torch.load(os.path.join(CKPT_ROOT, 'sd21_lwdecoder.pth'), map_location='cpu')
   151	        cfg = ck['config']
   152	        self.light_decoder = LightDecoder(
   153	            in_channels=cfg['in_channels'], out_channels=cfg['out_channels'],
   154	            block_out_channels=tuple(cfg['block_out_channels']),
   155	            layers_per_block=cfg['layers_per_block'])
   156	        self.light_decoder.load_state_dict(ck['model_state_dict'])
   157	        self.light_decoder.to(device).eval()
   158	        self.venc = ref.load_dinov2(args, device)
   159	        self.model = build_model(args, load_file(weight_path), auxiliary_time_cond).to(device).eval()
   160	        self.model.forward = self.model.forward_flexible  # as the released script
   161	        stub = argparse.Namespace(device=torch.device(device))
   162	        self.vosr = VOSR(time_dist=args.time_dist, cfg_ratio=args.cfg_ratio,
   163	                         cfg_scale=getattr(args, 'cfg_scale', 0.0), interp_type=args.interp_type,
   164	                         accelerator=stub, t_start=getattr(args, 't_start', 0.0),
   165	                         t_end=getattr(args, 't_end', 1.0), args=args)
   166	        params = inspect.signature(self.vosr.sample_onestep).parameters
   167	        self.shared_sampler = 'noise' in params and 'n_loops' in params
   168	
   169	    # --- input side
   170	    @staticmethod
   171	    def load_inputs(lq_paths, scale):
   172	        """Released preprocessing: PIL RGB, bicubic resize by `scale`. Returns PIL images."""
   173	        out = []
   174	        for p in lq_paths:
   175	            raw = Image.open(p).convert('RGB')
   176	            w, h = raw.size
   177	            out.append(raw.resize((w * scale, h * scale), Image.BICUBIC))
   178	        return out
   179	
   180	    @torch.no_grad()
   181	    def encode(self, input_imgs):
   182	        lq = torch.stack([transforms.ToTensor()(im) for im in input_imgs]).to(self.device) * 2.0 - 1.0
   183	        lq_latent, _, _ = encode_dispatch(self.vae, lq, self.args, self.device)
   184	        z_fea = ref.get_venc_features(self.venc, lq, self.args)
   185	        return lq_latent, z_fea
   186	
   187	    # --- sampling
   188	    @torch.no_grad()
   189	    def sample(self, lq_latent, z_fea, noise, n_steps=1, n_loops=1, diagnostics=False):
   190	        """One-step-model flow sampling from the given noise. Returns (latent, diag or None).
   191	
   192	        diag (n_loops > 1 only): {'rel_dh': [n_steps][B][K-1], 'rel_du': ...}, the relative change
   193	        ||x_k - x_{k-1}|| / ||x_{k-1}|| of the hidden state / output between consecutive passes."""
   194	        assert n_loops == 1 or self.model.has_loop_fuse, \
   195	            f'n_loops={n_loops} needs a checkpoint with loop_fuse weights'
   196	        noise = noise.to(lq_latent.device, lq_latent.dtype)
   197	        assert noise.shape == lq_latent.shape
   198	        diagnostics = diagnostics and n_loops > 1
   199	        if self.shared_sampler and not diagnostics:
   200	            return self.vosr.sample_onestep(self.model, lq_latent, venc_fea=z_fea, n_steps=n_steps,
   201	                                            n_loops=n_loops, noise=noise), None
   202	        # Local mirror of VOSR.sample_onestep (linear schedule) with supplied noise.
   203	        B = lq_latent.size(0)
   204	        t_seq = torch.linspace(1., 0., n_steps + 1, device=lq_latent.device)
   205	        z = noise
   206	        diag = {'rel_dh': [], 'rel_du': []} if diagnostics else None
   207	        for i in range(n_steps):
   208	            t_cur, t_next = t_seq[i], t_seq[i + 1]
   209	            inp = torch.cat([lq_latent, z], dim=1)
   210	            if n_loops == 1:
   211	                u = self.model(inp, t_cur.repeat(B), t_next.repeat(B), z_fea)
   212	            elif not diagnostics:
   213	                u = self.model(inp, t_cur.repeat(B), t_next.repeat(B), z_fea, n_loops=n_loops)
   214	            else:
   215	                u, passes = self.model(inp, t_cur.repeat(B), t_next.repeat(B), z_fea,
   216	                                       n_loops=n_loops, return_passes=True)
   217	                diag['rel_dh'].append(rel_changes(passes['hidden']))
   218	                diag['rel_du'].append(rel_changes(passes['outputs']))
   219	            z = z - (t_cur - t_next) * u
   220	        return z, diag
   221	
   222	    @torch.no_grad()
   223	    def decode(self, latent):
   224	        return decode_dispatch(self.vae, latent, self.args, None, None, self.light_decoder)
   225	
   226	
   227	def rel_changes(xs):
   228	    """[B][K-1] list: ||x_k - x_{k-1}|| / ||x_{k-1}|| per sample, per consecutive pass pair."""
   229	    out = []
   230	    for a, b in zip(xs[:-1], xs[1:]):
   231	        a, b = a.float().flatten(1), b.float().flatten(1)
   232	        out.append(((b - a).norm(dim=1) / a.norm(dim=1).clamp_min(1e-12)).cpu())
   233	    return torch.stack(out, 1).tolist() if out else []
   234	
   235	
   236	def to_uint8(sr_tensor):
   237	    """Released quantisation: ToPILImage()(x[0].cpu()*0.5+0.5), i.e. mul(255).byte() (truncation).
   238	    sr_tensor is already clamped to [-1, 1] by decode_latent. Returns list of HxWx3 uint8 arrays."""
   239	    x = sr_tensor.cpu() * 0.5 + 0.5
   240	    return [np.asarray(transforms.ToPILImage()(x[i])) for i in range(x.shape[0])]
   241	
   242	
   243	def color_fix(sr_u8, input_img, mode):
   244	    """Released colour fix applied to the quantised output; returns HxWx3 uint8."""
   245	    if mode == 'nofix':
   246	        return sr_u8
   247	    sr = Image.fromarray(sr_u8)
   248	    fn = {'wavelet': ref.wavelet_color_fix, 'adain': ref.adain_color_fix}[mode]
   249	    return np.asarray(fn(sr, input_img))
===== stage0/common.py =====
     1	"""Shared helpers for the stage 0 diagnostics (no training).
     2	
     3	Data: by default the first 200 pairs of satext_lv2 plus all of realsr, seed 0, with the same
     4	per-image noise as eval_looped.py. Every script writes one JSON to --out.
     5	"""
     6	import argparse
     7	import json
     8	import os
     9	import sys
    10	
    11	import numpy as np
    12	import torch
    13	from PIL import Image
    14	
    15	sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    16	from looped_eval.pipeline import Pipeline, resolve_checkpoint, to_uint8, color_fix  # noqa: E402,F401
    17	from looped_eval.data import dataset_pairs  # noqa: E402
    18	from looped_eval.noise import batch_noise  # noqa: E402
    19	
    20	DEFAULT_DATA = ['satext_lv2:200', 'realsr']
    21	
    22	
    23	def base_parser(out_default):
    24	    p = argparse.ArgumentParser()
    25	    p.add_argument('--ckpt', default='preset/ckpts/VOSR_0.5B_os')
    26	    p.add_argument('--data', nargs='+', default=DEFAULT_DATA, help='name or name:first_n')
    27	    p.add_argument('--seed', type=int, default=0)
    28	    p.add_argument('--batch_size', type=int, default=8)
    29	    p.add_argument('--color_fix', default='wavelet')
    30	    p.add_argument('--device', default='cuda')
    31	    p.add_argument('--out', default=out_default)
    32	    return p
    33	
    34	
    35	def iter_data(specs, batch_size):
    36	    """Yields (dataset, indices, pairs_batch, scale)."""
    37	    for spec in specs:
    38	        name, _, n = spec.partition(':')
    39	        pairs, scale = dataset_pairs(name)
    40	        if n:
    41	            pairs = pairs[:int(n)]
    42	        for b0 in range(0, len(pairs), batch_size):
    43	            batch = pairs[b0:b0 + batch_size]
    44	            yield name, list(range(b0, b0 + len(batch))), batch, scale
    45	
    46	
    47	@torch.no_grad()
    48	def hq_latent(pipe, hq_paths):
    49	    """Ground-truth latent: HQ image through the same VAE encode (posterior mode, scaled)."""
    50	    from looped_eval.pipeline import encode_dispatch
    51	    from torchvision import transforms
    52	    hq = torch.stack([transforms.ToTensor()(Image.open(p).convert('RGB')) for p in hq_paths])
    53	    hq = hq.to(pipe.device) * 2.0 - 1.0
    54	    return encode_dispatch(pipe.vae, hq, pipe.args, pipe.device)[0]
    55	
    56	
    57	def load_hq_u8(paths):
    58	    return [np.asarray(Image.open(p).convert('RGB')) for p in paths]
    59	
    60	
    61	@torch.no_grad()
    62	def prelude(model, x, t, r, z):
    63	    """Everything forward_flexible does before the block stack (512x512 input -> stored RoPE)."""
    64	    assert x.shape[-1] // model.patch_size == model.x_embedder.img_size[0] // model.patch_size
    65	    x0 = model.x_embedder(x)
    66	    te = model.t_embedder(t)
    67	    re = model.r_embedder(r) * (t - r).unsqueeze(-1) if model.r_embedder is not None else 0
    68	    c = te + re
    69	    c0 = model.t_block(c)
    70	    if model.z_dims is not None and z is not None:
    71	        z = model.mlp_ca(model.layer_norm(z[0]))
    72	    return x0, c0, c, z
    73	
    74	
    75	@torch.no_grad()
    76	def head(model, h, c):
    77	    return model.unpatchify(model.final_layer(h, c))
    78	
    79	
    80	def rel(a, b):
    81	    """Per-sample ||a - b|| / ||b||."""
    82	    a, b = a.float().flatten(1), b.float().flatten(1)
    83	    return ((a - b).norm(dim=1) / b.norm(dim=1).clamp_min(1e-12)).cpu().numpy()
    84	
    85	
    86	def onestep_inputs(pipe, batch, idx, scale, seed):
    87	    inputs = pipe.load_inputs([p[1] for p in batch], scale)
    88	    lq_latent, z_fea = pipe.encode(inputs)
    89	    noise = batch_noise(seed, idx, lq_latent.shape[1:], pipe.device)
    90	    return inputs, lq_latent, z_fea, noise
    91	
    92	
    93	def write_json(path, obj):
    94	    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    95	    tmp = path + '.tmp'
    96	    with open(tmp, 'w') as f:
    97	        json.dump(obj, f, indent=1)
    98	    os.replace(tmp, path)
    99	    print('wrote', path)
===== stage0/block_probe.py =====
     1	"""Stage 0 item 3: block probe of the released one-step student (no training).
     2	
     3	For each of the `depth` blocks, apply final_layer + unpatchify to the hidden state after that block,
     4	form the HQ latent estimate z_hat_i = noise - u_i (one step, t=1 -> r=0), and report per block:
     5	  rel_to_final_i = ||z_hat_i - z_hat_final|| / ||z_hat_final||
     6	  rel_to_gt_i    = ||z_hat_i - z_gt|| / ||z_gt||     (z_gt = VAE posterior-mode latent of HQ)
     7	and, for the first --decode_n images of each dataset, decoded PSNR(Y, ycbcr)/LPIPS vs HQ after
     8	the colour fix. The last block's estimate is checked against the shared sampler's output.
     9	
    10	  CUDA_VISIBLE_DEVICES=6 python stage0/block_probe.py --out /mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/block_probe.json
    11	"""
    12	import numpy as np
    13	import torch
    14	
    15	from common import (base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs, prelude,
    16	                    head, rel, hq_latent, load_hq_u8, to_uint8, color_fix, write_json)
    17	
    18	
    19	def main():
    20	    p = base_parser('/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/block_probe.json')
    21	    p.add_argument('--decode_n', type=int, default=16)
    22	    a = p.parse_args()
    23	    w, j, tag = resolve_checkpoint(a.ckpt)
    24	    pipe = Pipeline(w, j, a.device)
    25	    from looped_eval.metrics import Metrics
    26	    metrics = Metrics(['psnr_y', 'lpips'], a.device)
    27	    m = pipe.model
    28	    acc = {}
    29	    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
    30	        r = acc.setdefault(ds, {'to_final': [], 'to_gt': [], 'dec_psnr_y': [], 'dec_lpips': [],
    31	                                'final_vs_sampler_max_abs': 0.0})
    32	        inputs, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
    33	        B = lq_latent.shape[0]
    34	        t, rr = torch.ones(B, device=a.device), torch.zeros(B, device=a.device)
    35	        with torch.no_grad():
    36	            x0, c0, c, z = prelude(m, torch.cat([lq_latent, noise], 1), t, rr, z_fea)
    37	            x, est = x0, []
    38	            for blk in m.blocks:
    39	                x = blk(x, c0, z, m.feat_rope)
    40	                est.append(noise - head(m, x, c))
    41	            ref, _ = pipe.sample(lq_latent, z_fea, noise, 1, 1)
    42	            zgt = hq_latent(pipe, [q[2] for q in batch])
    43	        r['final_vs_sampler_max_abs'] = max(r['final_vs_sampler_max_abs'],
    44	                                            float((est[-1] - ref).abs().max()))
    45	        r['to_final'].append(np.stack([rel(e, est[-1]) for e in est], 1))  # (B, depth)
    46	        r['to_gt'].append(np.stack([rel(e, zgt) for e in est], 1))
    47	        dec = [k for k, i in enumerate(idx) if i < a.decode_n]
    48	        if dec:
    49	            hq = load_hq_u8([batch[k][2] for k in dec])
    50	            ps, lp = [], []
    51	            for e in est:
    52	                outs = to_uint8(pipe.decode(e[dec]))
    53	                fixed = [color_fix(o, inputs[k], a.color_fix) for o, k in zip(outs, dec)]
    54	                s = metrics(fixed, hq)
    55	                ps.append(s['psnr_y'])
    56	                lp.append(s['lpips'])
    57	            r['dec_psnr_y'].append(np.array(ps).T)  # (n_dec, depth)
    58	            r['dec_lpips'].append(np.array(lp).T)
    59	        print(ds, idx[-1] + 1, flush=True)
    60	    out = {'tag': tag, 'seed': a.seed, 'color_fix': a.color_fix, 'data': a.data, 'per_dataset': {}}
    61	    for ds, r in acc.items():
    62	        out['per_dataset'][ds] = {
    63	            'n_images': int(sum(x.shape[0] for x in r['to_final'])),
    64	            'final_vs_sampler_max_abs': r['final_vs_sampler_max_abs'],
    65	            'rel_to_final_per_block': np.concatenate(r['to_final']).mean(0).tolist(),
    66	            'rel_to_gt_per_block': np.concatenate(r['to_gt']).mean(0).tolist(),
    67	            'decoded_n': int(sum(x.shape[0] for x in r['dec_psnr_y'])),
    68	            'decoded_psnr_y_per_block': np.concatenate(r['dec_psnr_y']).mean(0).tolist(),
    69	            'decoded_lpips_per_block': np.concatenate(r['dec_lpips']).mean(0).tolist(),
    70	        }
    71	    write_json(a.out, out)
    72	
    73	
    74	if __name__ == '__main__':
    75	    main()
===== stage0/repeat_skip.py =====
     1	"""Stage 0 item 4: repeat or skip a block span of the released student with no training.
     2	
     3	Variants of the block order (default span 8..19 inclusive):
     4	  normal: 0..27      repeat: 0..19, 8..19, 20..27      skip: 0..7, 20..27
     5	For each variant: latent change vs normal (||z - z_normal|| / ||z_normal||), latent distance to the
     6	ground-truth HQ latent, and decoded metrics vs HQ after the colour fix (PSNR/SSIM Y and RGB,
     7	LPIPS, DISTS, MUSIQ).
     8	
     9	  CUDA_VISIBLE_DEVICES=6 python stage0/repeat_skip.py --out /mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/repeat_skip.json
    10	"""
    11	import numpy as np
    12	import torch
    13	
    14	from common import (base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs, prelude,
    15	                    head, rel, hq_latent, load_hq_u8, to_uint8, color_fix, write_json)
    16	
    17	METRICS = ['psnr_y', 'psnr_rgb', 'ssim_y', 'ssim_rgb', 'lpips', 'dists', 'musiq']
    18	
    19	
    20	def orders(depth, lo, hi):
    21	    span = list(range(lo, hi + 1))
    22	    return {
    23	        'normal': list(range(depth)),
    24	        'repeat': list(range(hi + 1)) + span + list(range(hi + 1, depth)),
    25	        'skip': list(range(lo)) + list(range(hi + 1, depth)),
    26	    }
    27	
    28	
    29	def main():
    30	    p = base_parser('/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/repeat_skip.json')
    31	    p.add_argument('--span', type=int, nargs=2, default=[8, 19])
    32	    a = p.parse_args()
    33	    w, j, tag = resolve_checkpoint(a.ckpt)
    34	    pipe = Pipeline(w, j, a.device)
    35	    from looped_eval.metrics import Metrics
    36	    metrics = Metrics(METRICS, a.device)
    37	    m = pipe.model
    38	    ords = orders(len(m.blocks), *a.span)
    39	    acc = {}
    40	    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
    41	        inputs, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
    42	        B = lq_latent.shape[0]
    43	        t, rr = torch.ones(B, device=a.device), torch.zeros(B, device=a.device)
    44	        hq = load_hq_u8([q[2] for q in batch])
    45	        with torch.no_grad():
    46	            x0, c0, c, z = prelude(m, torch.cat([lq_latent, noise], 1), t, rr, z_fea)
    47	            zgt = hq_latent(pipe, [q[2] for q in batch])
    48	            est = {}
    49	            for name, order in ords.items():
    50	                x = x0
    51	                for i in order:
    52	                    x = m.blocks[i](x, c0, z, m.feat_rope)
    53	                est[name] = noise - head(m, x, c)
    54	        for name, e in est.items():
    55	            r = acc.setdefault(ds, {}).setdefault(name, {'rel_to_normal': [], 'rel_to_gt': [],
    56	                                                          **{k: [] for k in METRICS}})
    57	            r['rel_to_normal'].append(rel(e, est['normal']))
    58	            r['rel_to_gt'].append(rel(e, zgt))
    59	            outs = to_uint8(pipe.decode(e))
    60	            fixed = [color_fix(o, inp, a.color_fix) for o, inp in zip(outs, inputs)]
    61	            s = metrics(fixed, hq)
    62	            for k in METRICS:
    63	                r[k].extend(s[k])
    64	        print(ds, idx[-1] + 1, flush=True)
    65	    out = {'tag': tag, 'seed': a.seed, 'color_fix': a.color_fix, 'data': a.data, 'span': a.span,
    66	           'orders': ords, 'per_dataset': {
    67	               ds: {name: {k: float(np.mean(np.concatenate(v) if k.startswith('rel') else v))
    68	                           for k, v in r.items()} for name, r in d.items()}
    69	               for ds, d in acc.items()}}
    70	    write_json(a.out, out)
    71	
    72	
    73	if __name__ == '__main__':
    74	    main()
===== stage0/teacher_gap.py =====
     1	"""Stage 0 item 5: teacher (VOSR_0.5B_ms, multi-step CFG) vs one-step student from the same noise/LQ.
     2	
     3	Teacher sampling is the shared VOSR.sample_multistep_fm, as inference_vosr.py calls it, with the
     4	teacher built with auxiliary_time_cond=False (as inference_vosr.py does). Guidance notes from
     5	the released code (commit 516f292):
     6	  * inference_vosr.py's effective cfg_scale is its CLI value (default 2.0; args.json also 2.0).
     7	    The README's benchmark presets are -0.5 (RealSR) and 0.5 (ScreenSR). Default here: --cfg_scale 0.5.
     8	  * sample_multistep_fm IGNORES --weak_cond_strength_aelq: it uses the mean of
     9	    weak_cond_strength_aelq_list = (0.05 + 0.25) / 2 = 0.15. --weak_strength W reproduces a fixed W
    10	    by setting that list to [W, W]; the default (None) keeps the released behaviour.
    11	Reports, per dataset: metrics vs HQ for teacher and student, and teacher-student distance
    12	(latent relative L2, PSNR-Y and LPIPS between the two decoded+colour-fixed outputs).
    13	
    14	  CUDA_VISIBLE_DEVICES=6 python stage0/teacher_gap.py --out /mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/teacher_gap.json
    15	"""
    16	import argparse
    17	
    18	import numpy as np
    19	import torch
    20	from safetensors.torch import load_file
    21	
    22	from common import (base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs, rel,
    23	                    load_hq_u8, to_uint8, color_fix, write_json)
    24	from looped_eval.pipeline import build_model, load_run_args, VOSR
    25	
    26	METRICS = ['psnr_y', 'psnr_rgb', 'ssim_y', 'ssim_rgb', 'lpips', 'dists', 'musiq']
    27	
    28	
    29	def main():
    30	    p = base_parser('/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/teacher_gap.json')
    31	    p.add_argument('--teacher', default='preset/ckpts/VOSR_0.5B_ms')
    32	    p.add_argument('--teacher_steps', type=int, default=25)
    33	    p.add_argument('--cfg_scale', type=float, default=0.5)
    34	    p.add_argument('--weak_strength', type=float, default=None)
    35	    a = p.parse_args()
    36	    w, j, tag = resolve_checkpoint(a.ckpt)
    37	    pipe = Pipeline(w, j, a.device)
    38	    tw, tj, ttag = resolve_checkpoint(a.teacher)
    39	    targs = load_run_args(tj)
    40	    if a.weak_strength is not None:
    41	        targs.weak_cond_strength_aelq_list = [a.weak_strength, a.weak_strength]
    42	    teacher = build_model(targs, load_file(tw), auxiliary_time_cond=False).to(a.device).eval()
    43	    teacher.forward = teacher.forward_flexible
    44	    tvosr = VOSR(time_dist=targs.time_dist, cfg_ratio=targs.cfg_ratio, cfg_scale=a.cfg_scale,
    45	                 interp_type=targs.interp_type, accelerator=argparse.Namespace(device=torch.device(a.device)),
    46	                 t_start=getattr(targs, 't_start', 0.0), t_end=getattr(targs, 't_end', 1.0), args=targs)
    47	    from looped_eval.metrics import Metrics
    48	    metrics = Metrics(METRICS, a.device)
    49	    acc = {}
    50	    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
    51	        inputs, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
    52	        hq = load_hq_u8([q[2] for q in batch])
    53	        with torch.no_grad():
    54	            zs, _ = pipe.sample(lq_latent, z_fea, noise, 1, 1)
    55	            zt = tvosr.sample_multistep_fm(teacher, lq_latent, venc_fea=z_fea,
    56	                                           n_steps=a.teacher_steps, noise=noise)
    57	        imgs = {}
    58	        for name, zz in (('student', zs), ('teacher', zt)):
    59	            outs = to_uint8(pipe.decode(zz))
    60	            imgs[name] = [color_fix(o, inp, a.color_fix) for o, inp in zip(outs, inputs)]
    61	        r = acc.setdefault(ds, {'student': {k: [] for k in METRICS}, 'teacher': {k: [] for k in METRICS},
    62	                                'latent_rel_student_to_teacher': [], 'psnr_y_student_vs_teacher': [],
    63	                                'lpips_student_vs_teacher': []})
    64	        for name in ('student', 'teacher'):
    65	            s = metrics(imgs[name], hq)
    66	            for k in METRICS:
    67	                r[name][k].extend(s[k])
    68	        st = metrics(imgs['student'], imgs['teacher'], ['psnr_y', 'lpips'])
    69	        r['psnr_y_student_vs_teacher'].extend(st['psnr_y'])
    70	        r['lpips_student_vs_teacher'].extend(st['lpips'])
    71	        r['latent_rel_student_to_teacher'].extend(rel(zs, zt).tolist())
    72	        print(ds, idx[-1] + 1, flush=True)
    73	    out = {'student': tag, 'teacher': ttag, 'teacher_steps': a.teacher_steps, 'cfg_scale': a.cfg_scale,
    74	           'weak_cond_strength_effective': float(np.mean(targs.weak_cond_strength_aelq_list)),
    75	           'seed': a.seed, 'color_fix': a.color_fix, 'data': a.data, 'per_dataset': {}}
    76	    for ds, r in acc.items():
    77	        out['per_dataset'][ds] = {
    78	            'n_images': len(r['latent_rel_student_to_teacher']),
    79	            'student': {k: float(np.mean(v)) for k, v in r['student'].items()},
    80	            'teacher': {k: float(np.mean(v)) for k, v in r['teacher'].items()},
    81	            **{k: float(np.mean(r[k])) for k in ('latent_rel_student_to_teacher',
    82	                                                 'psnr_y_student_vs_teacher', 'lpips_student_vs_teacher')},
    83	        }
    84	    write_json(a.out, out)
    85	
    86	
    87	if __name__ == '__main__':
    88	    main()
===== stage0/assert_equivalence.py =====
     1	"""A looped model loaded from the released student (only loop_fuse.* missing, zero-initialised)
     2	must give the same output as the un-looped model for every n_loops, on real inputs.
     3	
     4	Loads the student twice: plain (strict), and with loop_fuse=True (strict except exactly the two
     5	loop_fuse keys, which keep their zero init). Compares the one-step latent for n_loops in
     6	{1,2,4,8} with the plain model's, and also each pass's hidden state with the plain pass.
     7	Exits non-zero on any mismatch above --tol (default 0: bit-exact).
     8	
     9	  CUDA_VISIBLE_DEVICES=6 python stage0/assert_equivalence.py --data realsr:16
    10	"""
    11	import sys
    12	
    13	import torch
    14	from safetensors.torch import load_file
    15	
    16	from common import base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs, write_json
    17	from looped_eval.pipeline import LightningDiT, model_kwargs
    18	
    19	
    20	def main():
    21	    p = base_parser('/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/assert_equivalence.json')
    22	    p.add_argument('--loops', type=int, nargs='+', default=[1, 2, 4, 8])
    23	    p.add_argument('--tol', type=float, default=0.0)
    24	    p.set_defaults(data=['realsr:16'])
    25	    a = p.parse_args()
    26	    w, j, tag = resolve_checkpoint(a.ckpt)
    27	    pipe = Pipeline(w, j, a.device)  # plain student (strict load)
    28	    assert not pipe.model.has_loop_fuse
    29	    sd = load_file(w)
    30	    # Looped model from released weights: only loop_fuse.* may be missing (kept at zero init).
    31	    looped = LightningDiT(**model_kwargs(pipe.args, loop_fuse=True))
    32	    res = looped.load_state_dict(sd, strict=False)
    33	    assert sorted(res.missing_keys) == ['loop_fuse.bias', 'loop_fuse.weight'], res.missing_keys
    34	    assert not res.unexpected_keys, res.unexpected_keys
    35	    assert float(looped.loop_fuse.weight.abs().max()) == 0 and float(looped.loop_fuse.bias.abs().max()) == 0
    36	    looped = looped.to(a.device).eval()
    37	    looped.forward = looped.forward_flexible
    38	    worst = {L: 0.0 for L in a.loops}
    39	    worst_hidden = {L: 0.0 for L in a.loops}
    40	    n = 0
    41	    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
    42	        _, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
    43	        B = lq_latent.shape[0]
    44	        inp = torch.cat([lq_latent, noise], 1)
    45	        t, r = torch.ones(B, device=a.device), torch.zeros(B, device=a.device)
    46	        with torch.no_grad():
    47	            ref = pipe.model(inp, t, r, z_fea)
    48	            ref_h = pipe.model(inp, t, r, z_fea, return_passes=True)[1]['hidden'][0]
    49	            for L in a.loops:
    50	                out, passes = looped(inp, t, r, z_fea, n_loops=L, return_passes=True)
    51	                worst[L] = max(worst[L], float((out - ref).abs().max()))
    52	                worst_hidden[L] = max(worst_hidden[L], max(float((h - ref_h).abs().max())
    53	                                                           for h in passes['hidden']))
    54	        n += B
    55	        print(ds, idx[-1] + 1, worst, flush=True)
    56	    ok = all(v <= a.tol for v in list(worst.values()) + list(worst_hidden.values()))
    57	    write_json(a.out, {'tag': tag, 'n_images': n, 'data': a.data, 'tol': a.tol, 'pass': ok,
    58	                       'max_abs_out_diff': worst, 'max_abs_hidden_diff_any_pass': worst_hidden})
    59	    print('EQUIVALENCE', 'PASS' if ok else 'FAIL')
    60	    sys.exit(0 if ok else 1)
    61	
    62	
    63	if __name__ == '__main__':
    64	    main()
===== stage0/repro_variants.py =====
     1	"""Stage 0 item 1 follow-up: which released-pipeline choice could explain a reproduction gap?
     2	
     3	Runs the released student (seed 0, one step) under pipeline variants and reports PSNR/SSIM
     4	(Y ycbcr and RGB), LPIPS, DISTS, MUSIQ per variant and colour fix:
     5	  base          released path (posterior mode, light decoder)
     6	  stock_decoder SD2 VAE decoder instead of the light decoder
     7	  post_sample   VAE posterior .sample() instead of .mode() (CPU generator, seed 0 + image index)
     8	
     9	  CUDA_VISIBLE_DEVICES=6 python stage0/repro_variants.py --data realsr screensr
    10	"""
    11	import numpy as np
    12	import torch
    13	
    14	from common import (base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs,
    15	                    load_hq_u8, to_uint8, color_fix, write_json)
    16	from looped_eval.noise import image_noise
    17	
    18	METRICS = ['psnr_y', 'psnr_rgb', 'ssim_y', 'ssim_rgb', 'lpips', 'dists', 'musiq']
    19	FIXES = ['wavelet', 'adain', 'nofix']
    20	
    21	
    22	@torch.no_grad()
    23	def encode_sample(pipe, inputs, idx):
    24	    from torchvision import transforms
    25	    lq = torch.stack([transforms.ToTensor()(im) for im in inputs]).to(pipe.device) * 2.0 - 1.0
    26	    post = pipe.vae.encode(lq).latent_dist
    27	    eps = torch.stack([image_noise(10_000 + 0, i, post.mean.shape[1:]) for i in idx]).to(pipe.device)
    28	    return (post.mean + post.std * eps) * pipe.vae.config.scaling_factor
    29	
    30	
    31	def main():
    32	    p = base_parser('/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/repro_variants.json')
    33	    p.set_defaults(data=['realsr', 'screensr'])
    34	    a = p.parse_args()
    35	    w, j, tag = resolve_checkpoint(a.ckpt)
    36	    pipe = Pipeline(w, j, a.device)
    37	    from looped_eval.metrics import Metrics
    38	    metrics = Metrics(METRICS, a.device)
    39	    sf = pipe.vae.config.scaling_factor
    40	    acc = {}
    41	    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
    42	        inputs, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
    43	        hq = load_hq_u8([q[2] for q in batch])
    44	        with torch.no_grad():
    45	            z, _ = pipe.sample(lq_latent, z_fea, noise, 1, 1)
    46	            zs, _ = pipe.sample(encode_sample(pipe, inputs, idx), z_fea, noise, 1, 1)
    47	            px = {'base': pipe.decode(z),
    48	                  'stock_decoder': pipe.vae.decode(z / sf).sample.clamp(-1, 1),
    49	                  'post_sample': pipe.decode(zs)}
    50	        for var, x in px.items():
    51	            outs = to_uint8(x)
    52	            for cf in FIXES:
    53	                fixed = [color_fix(o, inp, cf) for o, inp in zip(outs, inputs)]
    54	                s = metrics(fixed, hq)
    55	                r = acc.setdefault(ds, {}).setdefault(f'{var}/{cf}', {k: [] for k in METRICS})
    56	                for k in METRICS:
    57	                    r[k].extend(s[k])
    58	        print(ds, idx[-1] + 1, flush=True)
    59	    out = {'tag': tag, 'seed': a.seed, 'per_dataset': {
    60	        ds: {v: {k: float(np.mean(x)) for k, x in r.items()} for v, r in d.items()} for ds, d in acc.items()}}
    61	    write_json(a.out, out)
    62	
    63	
    64	if __name__ == '__main__':
    65	    main()
===== stage0/crosscheck_upstream.py =====
     1	"""Cross-check looped_eval's pipeline against PNGs written by the unmodified released script.
     2	
     3	The released script seeds torch (manual_seed(seed)) once and draws torch.randn_like(lq_latent)
     4	on CUDA for each image in sorted order; no other CUDA random draw happens in between (VAE uses
     5	posterior mode, the model has no dropout). This script replays those draws, feeds them to
     6	looped_eval as the noise, and compares the resulting uint8 images with the released PNGs.
     7	
     8	  python stage0/crosscheck_upstream.py --lq_dir DIR --upstream_dir DIR --scale 4 --seed 42 \
     9	      --color_fix wavelet
    10	"""
    11	import argparse
    12	import os
    13	import sys
    14	
    15	import numpy as np
    16	import torch
    17	from PIL import Image
    18	
    19	sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    20	from looped_eval.pipeline import Pipeline, resolve_checkpoint, to_uint8, color_fix  # noqa: E402
    21	from looped_eval.data import IMG_EXTENSIONS  # noqa: E402
    22	
    23	
    24	def main():
    25	    p = argparse.ArgumentParser()
    26	    p.add_argument('--ckpt', default='preset/ckpts/VOSR_0.5B_os')
    27	    p.add_argument('--lq_dir', required=True)
    28	    p.add_argument('--upstream_dir', required=True)
    29	    p.add_argument('--scale', type=int, default=4)
    30	    p.add_argument('--seed', type=int, default=42)
    31	    p.add_argument('--color_fix', default='wavelet')
    32	    p.add_argument('--batch_size', type=int, default=1)
    33	    a = p.parse_args()
    34	    w, j, _ = resolve_checkpoint(a.ckpt)
    35	    pipe = Pipeline(w, j, 'cuda')
    36	    files = [f for f in sorted(os.listdir(a.lq_dir)) if os.path.splitext(f)[1].lower() in IMG_EXTENSIONS]
    37	    inputs = pipe.load_inputs([os.path.join(a.lq_dir, f) for f in files], a.scale)
    38	    lat = [pipe.encode([im])[0] for im in inputs]
    39	    torch.manual_seed(a.seed)
    40	    torch.cuda.manual_seed_all(a.seed)
    41	    noises = [torch.randn_like(x) for x in lat]  # same order and device as the released loop
    42	    for b0 in range(0, len(files), a.batch_size):
    43	        sl = slice(b0, b0 + a.batch_size)
    44	        lq_latent, z_fea = pipe.encode(inputs[sl])
    45	        z, _ = pipe.sample(lq_latent, z_fea, torch.cat(noises[sl]), 1, 1)
    46	        outs = to_uint8(pipe.decode(z))
    47	        for f, inp, o in zip(files[sl], inputs[sl], outs):
    48	            mine = color_fix(o, inp, a.color_fix).astype(np.int16)
    49	            up = np.asarray(Image.open(os.path.join(a.upstream_dir, os.path.splitext(f)[0] + '.png'))
    50	                            .convert('RGB')).astype(np.int16)
    51	            d = np.abs(mine - up)
    52	            print(f'{f}: max|diff|={d.max()} mean|diff|={d.mean():.5f} '
    53	                  f'frac_px_diff={(d > 0).mean():.5f}', flush=True)
    54	
    55	
    56	if __name__ == '__main__':
    57	    main()
===== tests/test_eval_core.py =====
     1	"""CPU unit tests for looped_eval (noise, pairing, resume, metrics, strict loading).
     2	
     3	Run: CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_eval_core.py
     4	"""
     5	import argparse
     6	import inspect
     7	import json
     8	import os
     9	import sys
    10	
    11	import numpy as np
    12	import pytest
    13	import torch
    14	from PIL import Image
    15	
    16	ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    17	sys.path.insert(0, ROOT)
    18	
    19	from looped_eval import noise as N  # noqa: E402
    20	from looped_eval import data as D  # noqa: E402
    21	from looped_eval import pipeline as P  # noqa: E402
    22	
    23	
    24	# --------------------------------------------------------------------------- noise
    25	
    26	def test_noise_independent_of_batch_and_order():
    27	    shape = (4, 8, 8)
    28	    full = N.batch_noise(0, list(range(10)), shape)
    29	    for bs in (1, 3, 7):
    30	        parts = torch.cat([N.batch_noise(0, list(range(i, min(i + bs, 10))), shape)
    31	                           for i in range(0, 10, bs)])
    32	        assert torch.equal(parts, full)
    33	    rev = N.batch_noise(0, list(range(9, -1, -1)), shape)
    34	    assert torch.equal(rev.flip(0), full)
    35	    # global RNG state must not matter
    36	    torch.manual_seed(123)
    37	    assert torch.equal(N.image_noise(0, 4, shape), full[4])
    38	
    39	
    40	def test_noise_differs_across_seeds_and_indices():
    41	    shape = (4, 8, 8)
    42	    a = N.image_noise(0, 0, shape)
    43	    assert not torch.equal(a, N.image_noise(0, 1, shape))
    44	    assert not torch.equal(a, N.image_noise(1, 0, shape))
    45	    assert not torch.equal(N.image_noise(1, 0, shape), N.image_noise(0, N.SEED_STRIDE - 1, shape))
    46	
    47	
    48	# --------------------------------------------------------------------------- pairing
    49	
    50	def _img(path, size=8):
    51	    Image.fromarray(np.zeros((size, size, 3), np.uint8)).save(path)
    52	
    53	
    54	def test_pairing_ok_and_sorted(tmp_path):
    55	    lq, hq = tmp_path / 'lq', tmp_path / 'hq'
    56	    lq.mkdir(), hq.mkdir()
    57	    for s in ('b', 'a', 'c'):
    58	        _img(lq / f'{s}.png')
    59	        _img(hq / f'{s}.jpg')
    60	    pairs = D.list_pairs(str(lq), str(hq), expected=3)
    61	    assert [p[0] for p in pairs] == ['a', 'b', 'c']
    62	
    63	
    64	def test_pairing_asserts_fire(tmp_path):
    65	    lq, hq = tmp_path / 'lq', tmp_path / 'hq'
    66	    lq.mkdir(), hq.mkdir()
    67	    for s in ('a', 'b'):
    68	        _img(lq / f'{s}.png')
    69	    _img(hq / 'a.png')
    70	    _img(hq / 'z.png')
    71	    with pytest.raises(AssertionError, match='unpaired'):
    72	        D.list_pairs(str(lq), str(hq))
    73	    os.remove(hq / 'z.png')
    74	    _img(hq / 'b.png')
    75	    with pytest.raises(AssertionError, match='expected 5'):
    76	        D.list_pairs(str(lq), str(hq), expected=5)
    77	
    78	
    79	# --------------------------------------------------------------------------- metrics
    80	
    81	def test_psnr_matches_hand_computation():
    82	    from looped_eval.metrics import Metrics
    83	    rng = np.random.default_rng(0)
    84	    a = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
    85	    b = np.clip(a.astype(int) + rng.integers(-20, 21, a.shape), 0, 255).astype(np.uint8)
    86	    m = Metrics(['psnr_rgb', 'psnr_y'], 'cpu')
    87	    s = m([a], [b])
    88	    af, bf = a / 255.0, b / 255.0
    89	    rgb = 10 * np.log10(1.0 / np.mean((af - bf) ** 2))
    90	    w = np.array([65.481, 128.553, 24.966]) / 255.0  # BT.601 Y, [0,1] scale (+16/255 cancels)
    91	    y = 10 * np.log10(1.0 / np.mean(((af - bf) @ w) ** 2))
    92	    assert s['psnr_rgb'][0] == pytest.approx(rgb, abs=1e-3)
    93	    assert s['psnr_y'][0] == pytest.approx(y, abs=1e-3)
    94	
    95	
    96	# --------------------------------------------------------------------------- strict loading
    97	
    98	def _tiny_args():
    99	    return argparse.Namespace(
   100	        resolution=32, patch_size=2, dim=64, depth=2, num_heads=4, mlp_ratio=4, enc_dim=16,
   101	        encdim_ratio=3, auxiliary_time_cond=True, use_qknorm=True, use_swiglu=True, use_rope=True,
   102	        use_rmsnorm=True, wo_shift=False, layer_dinov2b_list=[0], ae_type='sd2')
   103	
   104	
   105	def test_strict_loading_rejects_unexpected_and_missing():
   106	    sd = P.LightningDiT(**_tiny_kwargs()).state_dict()
   107	    P.build_model(_tiny_args(), sd)  # exact key set loads
   108	    bad = dict(sd, extra_key=torch.zeros(1))
   109	    with pytest.raises(RuntimeError, match='Unexpected'):
   110	        P.build_model(_tiny_args(), bad)
   111	    missing = dict(sd)
   112	    missing.pop(next(iter(missing)))
   113	    with pytest.raises(RuntimeError, match='Missing'):
   114	        P.build_model(_tiny_args(), missing)
   115	
   116	
   117	def _tiny_kwargs(**extra):
   118	    return P.model_kwargs(_tiny_args(), **extra)
   119	
   120	
   121	def test_loop_fuse_built_only_when_present():
   122	    LightningDiT = P.LightningDiT
   123	    plain = LightningDiT(**_tiny_kwargs()).state_dict()
   124	    m = P.build_model(_tiny_args(), plain)
   125	    assert not m.has_loop_fuse and not any(k.startswith('loop_fuse') for k in m.state_dict())
   126	    if 'loop_fuse' not in inspect.signature(LightningDiT.__init__).parameters:
   127	        sd = dict(plain, **{'loop_fuse.weight': torch.zeros(64, 64), 'loop_fuse.bias': torch.zeros(64)})
   128	        with pytest.raises(AssertionError, match='no loop_fuse argument'):
   129	            P.build_model(_tiny_args(), sd)
   130	        pytest.skip('LightningDiT has no loop_fuse yet; only the refusal path is tested')
   131	    looped = LightningDiT(**_tiny_kwargs(loop_fuse=True)).state_dict()
   132	    m = P.build_model(_tiny_args(), looped)
   133	    assert m.has_loop_fuse and 'loop_fuse.weight' in m.state_dict()
   134	
   135	
   136	def test_loop_args_from_args_json():
   137	    plain = P.LightningDiT(**_tiny_kwargs()).state_dict()
   138	    looped = P.LightningDiT(**_tiny_kwargs(loop_fuse=True)).state_dict()
   139	    # loop_state_norm recorded in args.json reaches the model
   140	    a = _tiny_args()
   141	    a.loop, a.loop_state_norm, a.loop_max_depth, a.loop_fuse_lr_mult = True, 'rms', 4, 1.0
   142	    m = P.build_model(a, looped)
   143	    assert m.loop_state_norm == 'rms' and m.loop_kwargs == {'loop_fuse': True, 'loop_state_norm': 'rms'}
   144	    # absent -> ctor default
   145	    assert P.build_model(_tiny_args(), looped).loop_state_norm == 'none'
   146	    # unknown loop-related key -> loud failure
   147	    b = _tiny_args()
   148	    b.loop_feedback = 'hq'
   149	    with pytest.raises(ValueError, match='unrecognised loop-related'):
   150	        P.build_model(b, plain)
   151	    # args.json loop flag disagreeing with the weights -> failure
   152	    c = _tiny_args()
   153	    c.loop = True
   154	    with pytest.raises(ValueError, match='lack loop_fuse'):
   155	        P.build_model(c, plain)
   156	    c.loop = False
   157	    with pytest.raises(ValueError, match='contain loop_fuse'):
   158	        P.build_model(c, looped)
   159	
   160	
   161	def test_resolve_checkpoint_run_layout(tmp_path):
   162	    run = tmp_path / 'run'
   163	    w = run / 'checkpoints' / 'checkpoint-00000500' / 'clean_weights'
   164	    w.mkdir(parents=True)
   165	    (run / 'args.json').write_text('{}')
   166	    for f in ('ema_model.safetensors', 'model.safetensors'):
   167	        (w / f).write_bytes(b'')
   168	    path, args_json, tag = P.resolve_checkpoint(str(run), 500, 'raw')
   169	    assert path == str(w / 'model.safetensors') and tag == 'run_step500_raw'
   170	    assert P.resolve_checkpoint(str(run), 500, 'ema')[0] == str(w / 'ema_model.safetensors')
   171	    with pytest.raises(AssertionError):
   172	        P.resolve_checkpoint(str(run), 1000)
   173	
   174	
   175	# --------------------------------------------------------------------------- resume
   176	
   177	class _FakePipe:
   178	    shared_sampler = False
   179	
   180	    def __init__(self):
   181	        self.calls = 0
   182	        self.model = argparse.Namespace(has_loop_fuse=False, loop_kwargs={})
   183	
   184	    load_inputs = staticmethod(P.Pipeline.load_inputs)
   185	
   186	    def encode(self, imgs):
   187	        return torch.zeros(len(imgs), 4, 4, 4), None
   188	
   189	    def sample(self, lq_latent, z_fea, noise, n_steps, n_loops, diagnostics):
   190	        self.calls += 1
   191	        return noise, None
   192	
   193	    def decode(self, z):
   194	        return torch.zeros(z.shape[0], 3, 32, 32)
   195	
   196	
   197	class _FakeMetrics:
   198	    def __call__(self, sr, hq, names):
   199	        return {n: [1.0] * len(sr) for n in names}
   200	
   201	
   202	def _fake_setup(tmp_path, monkeypatch):
   203	    import eval_looped as E
   204	    lq, hq = tmp_path / 'lq', tmp_path / 'hq'
   205	    lq.mkdir(), hq.mkdir()
   206	    for s in ('a', 'b', 'c'):
   207	        _img(lq / f'{s}.png', 8)
   208	        _img(hq / f'{s}.png', 32)
   209	    monkeypatch.setitem(D.DATASETS, 'toy', (str(lq), str(hq), 4, 3))
   210	    monkeypatch.setitem(E.DATASETS, 'toy', (str(lq), str(hq), 4, 3))
   211	    ck = tmp_path / 'ck'
   212	    (ck / 'checkpoints').mkdir(parents=True)
   213	    (ck / 'args.json').write_text(json.dumps({}))
   214	    (ck / 'checkpoints' / 'ema_model.safetensors').write_bytes(b'')
   215	    fake = _FakePipe()
   216	    monkeypatch.setattr(E, 'Pipeline', lambda *a, **k: fake)
   217	    monkeypatch.setattr(E, 'Metrics', lambda *a, **k: _FakeMetrics())
   218	    argv = ['eval_looped.py', '--ckpt', str(ck), '--datasets', 'toy', '--seeds', '0', '1',
   219	            '--color_fix', 'nofix', '--out_dir', str(tmp_path / 'out'), '--batch_size', '2',
   220	            '--save_images', '0', '--device', 'cpu']
   221	    return E, fake, argv
   222	
   223	
   224	def test_resume_skips_finished_units(tmp_path, monkeypatch):
   225	    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
   226	    monkeypatch.setattr(sys, 'argv', argv)
   227	    E.main()
   228	    assert fake.calls == 4  # 2 seeds x 2 batches
   229	    out = tmp_path / 'out' / 'ck_ema' / 'toy'
   230	    assert (out / 'seed0_steps1_loops1_nofix.summary.json').exists()
   231	    assert len((out / 'seed1_steps1_loops1_nofix.jsonl').read_text().splitlines()) == 3
   232	    E.main()
   233	    assert fake.calls == 4  # everything done: no new sampling
   234	    os.remove(out / 'seed1_steps1_loops1_nofix.summary.json')
   235	    E.main()
   236	    assert fake.calls == 6  # only seed 1 rerun
   237	
   238	
   239	def test_refuses_loops_without_loop_fuse(tmp_path, monkeypatch):
   240	    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
   241	    monkeypatch.setattr(sys, 'argv', argv + ['--n_loops', '1', '2'])
   242	    with pytest.raises(SystemExit):
   243	        E.main()

exec
/bin/bash -lc "nl -ba looped_eval/pipeline.py | sed -n '1,320p'; nl -ba stage0/common.py | sed -n '1,180p'; nl -ba stage0/block_probe.py | sed -n '1,180p'; nl -ba stage0/repeat_skip.py | sed -n '1,180p'; nl -ba stage0/teacher_gap.py | sed -n '1,220p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	"""Released one-step inference path (inference_vosr_onestep.py, non-tiled branch) with fixed noise.
     2	
     3	Mirrors the released script step by step:
     4	  PIL bicubic resize of the LQ image by `scale` -> to_tensor*2-1 -> encode_dispatch (posterior mode,
     5	  no VAE tiling) -> DINOv2 features (released get_venc_features) -> one-step flow sampling ->
     6	  decode_dispatch with the light decoder -> ToPILImage quantisation (truncating, x*255 -> uint8)
     7	  -> colour fix (released wavelet_color_fix / adain_color_fix).
     8	The only change is that the initial noise is supplied (looped_eval.noise) instead of
     9	torch.randn_like on the global CUDA generator.
    10	"""
    11	import argparse
    12	import glob
    13	import inspect
    14	import json
    15	import os
    16	import sys
    17	
    18	import numpy as np
    19	import torch
    20	from PIL import Image
    21	from safetensors.torch import load_file
    22	from torchvision import transforms
    23	
    24	VOSR_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    25	CKPT_ROOT = os.path.join(VOSR_ROOT, 'preset', 'ckpts')
    26	TORCH_CACHE = os.path.join(CKPT_ROOT, 'torch_cache')
    27	if VOSR_ROOT not in sys.path:
    28	    sys.path.insert(0, VOSR_ROOT)
    29	
    30	import inference_vosr_onestep as ref  # noqa: E402  (released helpers; sets a cwd-relative hub dir)
    31	from models.lightningdit import LightningDiT  # noqa: E402
    32	from models.light_decoder import LightDecoder  # noqa: E402
    33	from tiled_vae import encode_dispatch, decode_dispatch  # noqa: E402
    34	from vosr import VOSR  # noqa: E402
    35	
    36	# The released script calls torch.hub.set_dir('preset/ckpts/torch_cache') relative to its cwd
    37	# (VOSR/). Point it at the same directory absolutely so DINOv2 and pyiqa weights resolve there
    38	# from any cwd. pyiqa reads torch.hub.get_dir() at import, so import pyiqa after this module.
    39	torch.hub.set_dir(TORCH_CACHE)
    40	
    41	COLOR_FIXES = ('wavelet', 'adain', 'nofix')
    42	
    43	
    44	# ----------------------------------------------------------------------------- checkpoints
    45	
    46	def resolve_checkpoint(ckpt, step=None, weights='ema'):
    47	    """Return (weight_path, args_json_path, tag).
    48	
    49	    Released dir: <ckpt>/checkpoints/ema_model.safetensors (+ <ckpt>/args.json); `step` must be None.
    50	    Run dir: <ckpt>/checkpoints/checkpoint-<step>/clean_weights/{ema_model|model}.safetensors, as
    51	    train_vosr_distill.py saves it (the older <ckpt>/checkpoint-<step>/ is also accepted), with
    52	    <ckpt>/args.json. <step> is matched numerically (any zero padding).
    53	    """
    54	    ckpt = os.path.abspath(ckpt)
    55	    fname = {'ema': 'ema_model.safetensors', 'raw': 'model.safetensors'}[weights]
    56	    args_json = os.path.join(ckpt, 'args.json')
    57	    assert os.path.isfile(args_json), f'missing {args_json}'
    58	    if step is None:
    59	        path = os.path.join(ckpt, 'checkpoints', fname)
    60	        tag = f'{os.path.basename(ckpt)}_{weights}'
    61	    else:
    62	        # the training script saves under <run>/checkpoints/checkpoint-XXXXXXXX/
    63	        cands = glob.glob(os.path.join(ckpt, 'checkpoints', 'checkpoint-*')) + glob.glob(os.path.join(ckpt, 'checkpoint-*'))
    64	        hits = [d for d in cands
    65	                if d.rsplit('-', 1)[-1].isdigit() and int(d.rsplit('-', 1)[-1]) == step]
    66	        assert len(hits) == 1, f'expected one checkpoint-* dir for step {step} in {ckpt}, got {hits}'
    67	        path = os.path.join(hits[0], 'clean_weights', fname)
    68	        tag = f'{os.path.basename(ckpt)}_step{step}_{weights}'
    69	    assert os.path.isfile(path), f'missing weights {path}'
    70	    return path, args_json, tag
    71	
    72	
    73	def load_run_args(args_json):
    74	    """args.json as a Namespace, with the released script's inference defaults filled in."""
    75	    with open(args_json) as f:
    76	        a = argparse.Namespace(**json.load(f))
    77	    if getattr(a, 'auxiliary_time_cond', None) is None:  # released onestep script default
    78	        a.auxiliary_time_cond = True
    79	    a.auxiliary_time_cond = bool(a.auxiliary_time_cond)
    80	    a.posterior_mode = True  # released CLI default (--posterior_mode, BooleanOptionalAction, True)
    81	    a.vae_tile_size = 0      # released default: full-image VAE
    82	    a.ae_path = os.path.join(VOSR_ROOT, getattr(a, 'ae_path', 'preset/ckpts/stable-diffusion-2-1-base'))
    83	    return a
    84	
    85	
    86	def model_kwargs(args, auxiliary_time_cond=None, **extra):
    87	    """LightningDiT constructor arguments exactly as the released scripts pass them."""
    88	    base = 4 if args.ae_type == 'sd2' else 16
    89	    return dict(
    90	        input_size=args.resolution // 8, patch_size=args.patch_size,
    91	        in_channels=2 * base, out_channels=base, hidden_size=args.dim, depth=args.depth,
    92	        num_heads=args.num_heads, mlp_ratio=args.mlp_ratio, z_dims=args.enc_dim,
    93	        encdim_ratio=args.encdim_ratio,
    94	        auxiliary_time_cond=args.auxiliary_time_cond if auxiliary_time_cond is None else auxiliary_time_cond,
    95	        use_qknorm=args.use_qknorm, use_swiglu=args.use_swiglu, use_rope=args.use_rope,
    96	        use_rmsnorm=args.use_rmsnorm, wo_shift=args.wo_shift,
    97	        num_fused_layers=len(args.layer_dinov2b_list), **extra)
    98	
    99	
   100	# args.json keys containing 'loop': those that change the model -> LightningDiT ctor argument,
   101	# and those that only affect training. Any other 'loop' key is an error (it may change the model).
   102	LOOP_CTOR_KEYS = {'loop': 'loop_fuse', 'loop_state_norm': 'loop_state_norm'}
   103	LOOP_TRAIN_ONLY_KEYS = {'loop_max_depth', 'loop_fuse_lr_mult', 'inloop_eval'}
   104	
   105	
   106	def loop_kwargs(args, has_loop_weights):
   107	    """Loop-related LightningDiT kwargs from args.json, checked against the weights.
   108	
   109	    loop_fuse: args.json `loop` if recorded (must agree with loop_fuse.* in the weights), else
   110	    whether the weights contain loop_fuse.* (released checkpoints). Other ctor keys are passed
   111	    through only when recorded. Unknown 'loop' keys raise."""
   112	    rec = vars(args)
   113	    unknown = sorted(k for k in rec if 'loop' in k and k not in LOOP_CTOR_KEYS and k not in LOOP_TRAIN_ONLY_KEYS)
   114	    if unknown:
   115	        raise ValueError(f'unrecognised loop-related args.json keys {unknown}: '
   116	                         f'add them to LOOP_CTOR_KEYS or LOOP_TRAIN_ONLY_KEYS in looped_eval/pipeline.py')
   117	    if 'loop' in rec and bool(rec['loop']) != has_loop_weights:
   118	        raise ValueError(f'args.json loop={rec["loop"]} but weights '
   119	                         f'{"contain" if has_loop_weights else "lack"} loop_fuse.*')
   120	    kw = {'loop_fuse': True} if has_loop_weights else {}
   121	    kw.update({LOOP_CTOR_KEYS[k]: rec[k] for k in LOOP_CTOR_KEYS if k in rec and k != 'loop'})
   122	    params = inspect.signature(LightningDiT.__init__).parameters
   123	    missing = [k for k in kw if k not in params]
   124	    if missing:
   125	        raise ValueError(f'checkpoint needs LightningDiT arguments {missing} that this code lacks')
   126	    return kw
   127	
   128	
   129	def build_model(args, state_dict, auxiliary_time_cond=None):
   130	    """LightningDiT as the released script builds it, plus the loop options (loop_kwargs).
   131	    Loads strictly: any missing or unexpected key is an error."""
   132	    has_loop = any(k.startswith('loop_fuse.') for k in state_dict)
   133	    kw = loop_kwargs(args, has_loop)
   134	    model = LightningDiT(**model_kwargs(args, auxiliary_time_cond, **kw))
   135	    model.load_state_dict(state_dict, strict=True)
   136	    model.has_loop_fuse = has_loop
   137	    model.loop_kwargs = kw
   138	    return model
   139	
   140	
   141	# ----------------------------------------------------------------------------- pipeline
   142	
   143	class Pipeline:
   144	    def __init__(self, weight_path, args_json, device='cuda', auxiliary_time_cond=None):
   145	        self.device = device
   146	        self.args = args = load_run_args(args_json)
   147	        assert args.ae_type == 'sd2', 'only the sd2 / light-decoder models are supported'
   148	        from diffusers import AutoencoderKL
   149	        self.vae = AutoencoderKL.from_pretrained(args.ae_path, subfolder='vae').to(device).eval()
   150	        ck = torch.load(os.path.join(CKPT_ROOT, 'sd21_lwdecoder.pth'), map_location='cpu')
   151	        cfg = ck['config']
   152	        self.light_decoder = LightDecoder(
   153	            in_channels=cfg['in_channels'], out_channels=cfg['out_channels'],
   154	            block_out_channels=tuple(cfg['block_out_channels']),
   155	            layers_per_block=cfg['layers_per_block'])
   156	        self.light_decoder.load_state_dict(ck['model_state_dict'])
   157	        self.light_decoder.to(device).eval()
   158	        self.venc = ref.load_dinov2(args, device)
   159	        self.model = build_model(args, load_file(weight_path), auxiliary_time_cond).to(device).eval()
   160	        self.model.forward = self.model.forward_flexible  # as the released script
   161	        stub = argparse.Namespace(device=torch.device(device))
   162	        self.vosr = VOSR(time_dist=args.time_dist, cfg_ratio=args.cfg_ratio,
   163	                         cfg_scale=getattr(args, 'cfg_scale', 0.0), interp_type=args.interp_type,
   164	                         accelerator=stub, t_start=getattr(args, 't_start', 0.0),
   165	                         t_end=getattr(args, 't_end', 1.0), args=args)
   166	        params = inspect.signature(self.vosr.sample_onestep).parameters
   167	        self.shared_sampler = 'noise' in params and 'n_loops' in params
   168	
   169	    # --- input side
   170	    @staticmethod
   171	    def load_inputs(lq_paths, scale):
   172	        """Released preprocessing: PIL RGB, bicubic resize by `scale`. Returns PIL images."""
   173	        out = []
   174	        for p in lq_paths:
   175	            raw = Image.open(p).convert('RGB')
   176	            w, h = raw.size
   177	            out.append(raw.resize((w * scale, h * scale), Image.BICUBIC))
   178	        return out
   179	
   180	    @torch.no_grad()
   181	    def encode(self, input_imgs):
   182	        lq = torch.stack([transforms.ToTensor()(im) for im in input_imgs]).to(self.device) * 2.0 - 1.0
   183	        lq_latent, _, _ = encode_dispatch(self.vae, lq, self.args, self.device)
   184	        z_fea = ref.get_venc_features(self.venc, lq, self.args)
   185	        return lq_latent, z_fea
   186	
   187	    # --- sampling
   188	    @torch.no_grad()
   189	    def sample(self, lq_latent, z_fea, noise, n_steps=1, n_loops=1, diagnostics=False):
   190	        """One-step-model flow sampling from the given noise. Returns (latent, diag or None).
   191	
   192	        diag (n_loops > 1 only): {'rel_dh': [n_steps][B][K-1], 'rel_du': ...}, the relative change
   193	        ||x_k - x_{k-1}|| / ||x_{k-1}|| of the hidden state / output between consecutive passes."""
   194	        assert n_loops == 1 or self.model.has_loop_fuse, \
   195	            f'n_loops={n_loops} needs a checkpoint with loop_fuse weights'
   196	        noise = noise.to(lq_latent.device, lq_latent.dtype)
   197	        assert noise.shape == lq_latent.shape
   198	        diagnostics = diagnostics and n_loops > 1
   199	        if self.shared_sampler and not diagnostics:
   200	            return self.vosr.sample_onestep(self.model, lq_latent, venc_fea=z_fea, n_steps=n_steps,
   201	                                            n_loops=n_loops, noise=noise), None
   202	        # Local mirror of VOSR.sample_onestep (linear schedule) with supplied noise.
   203	        B = lq_latent.size(0)
   204	        t_seq = torch.linspace(1., 0., n_steps + 1, device=lq_latent.device)
   205	        z = noise
   206	        diag = {'rel_dh': [], 'rel_du': []} if diagnostics else None
   207	        for i in range(n_steps):
   208	            t_cur, t_next = t_seq[i], t_seq[i + 1]
   209	            inp = torch.cat([lq_latent, z], dim=1)
   210	            if n_loops == 1:
   211	                u = self.model(inp, t_cur.repeat(B), t_next.repeat(B), z_fea)
   212	            elif not diagnostics:
   213	                u = self.model(inp, t_cur.repeat(B), t_next.repeat(B), z_fea, n_loops=n_loops)
   214	            else:
   215	                u, passes = self.model(inp, t_cur.repeat(B), t_next.repeat(B), z_fea,
   216	                                       n_loops=n_loops, return_passes=True)
   217	                diag['rel_dh'].append(rel_changes(passes['hidden']))
   218	                diag['rel_du'].append(rel_changes(passes['outputs']))
   219	            z = z - (t_cur - t_next) * u
   220	        return z, diag
   221	
   222	    @torch.no_grad()
   223	    def decode(self, latent):
   224	        return decode_dispatch(self.vae, latent, self.args, None, None, self.light_decoder)
   225	
   226	
   227	def rel_changes(xs):
   228	    """[B][K-1] list: ||x_k - x_{k-1}|| / ||x_{k-1}|| per sample, per consecutive pass pair."""
   229	    out = []
   230	    for a, b in zip(xs[:-1], xs[1:]):
   231	        a, b = a.float().flatten(1), b.float().flatten(1)
   232	        out.append(((b - a).norm(dim=1) / a.norm(dim=1).clamp_min(1e-12)).cpu())
   233	    return torch.stack(out, 1).tolist() if out else []
   234	
   235	
   236	def to_uint8(sr_tensor):
   237	    """Released quantisation: ToPILImage()(x[0].cpu()*0.5+0.5), i.e. mul(255).byte() (truncation).
   238	    sr_tensor is already clamped to [-1, 1] by decode_latent. Returns list of HxWx3 uint8 arrays."""
   239	    x = sr_tensor.cpu() * 0.5 + 0.5
   240	    return [np.asarray(transforms.ToPILImage()(x[i])) for i in range(x.shape[0])]
   241	
   242	
   243	def color_fix(sr_u8, input_img, mode):
   244	    """Released colour fix applied to the quantised output; returns HxWx3 uint8."""
   245	    if mode == 'nofix':
   246	        return sr_u8
   247	    sr = Image.fromarray(sr_u8)
   248	    fn = {'wavelet': ref.wavelet_color_fix, 'adain': ref.adain_color_fix}[mode]
   249	    return np.asarray(fn(sr, input_img))
     1	"""Shared helpers for the stage 0 diagnostics (no training).
     2	
     3	Data: by default the first 200 pairs of satext_lv2 plus all of realsr, seed 0, with the same
     4	per-image noise as eval_looped.py. Every script writes one JSON to --out.
     5	"""
     6	import argparse
     7	import json
     8	import os
     9	import sys
    10	
    11	import numpy as np
    12	import torch
    13	from PIL import Image
    14	
    15	sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    16	from looped_eval.pipeline import Pipeline, resolve_checkpoint, to_uint8, color_fix  # noqa: E402,F401
    17	from looped_eval.data import dataset_pairs  # noqa: E402
    18	from looped_eval.noise import batch_noise  # noqa: E402
    19	
    20	DEFAULT_DATA = ['satext_lv2:200', 'realsr']
    21	
    22	
    23	def base_parser(out_default):
    24	    p = argparse.ArgumentParser()
    25	    p.add_argument('--ckpt', default='preset/ckpts/VOSR_0.5B_os')
    26	    p.add_argument('--data', nargs='+', default=DEFAULT_DATA, help='name or name:first_n')
    27	    p.add_argument('--seed', type=int, default=0)
    28	    p.add_argument('--batch_size', type=int, default=8)
    29	    p.add_argument('--color_fix', default='wavelet')
    30	    p.add_argument('--device', default='cuda')
    31	    p.add_argument('--out', default=out_default)
    32	    return p
    33	
    34	
    35	def iter_data(specs, batch_size):
    36	    """Yields (dataset, indices, pairs_batch, scale)."""
    37	    for spec in specs:
    38	        name, _, n = spec.partition(':')
    39	        pairs, scale = dataset_pairs(name)
    40	        if n:
    41	            pairs = pairs[:int(n)]
    42	        for b0 in range(0, len(pairs), batch_size):
    43	            batch = pairs[b0:b0 + batch_size]
    44	            yield name, list(range(b0, b0 + len(batch))), batch, scale
    45	
    46	
    47	@torch.no_grad()
    48	def hq_latent(pipe, hq_paths):
    49	    """Ground-truth latent: HQ image through the same VAE encode (posterior mode, scaled)."""
    50	    from looped_eval.pipeline import encode_dispatch
    51	    from torchvision import transforms
    52	    hq = torch.stack([transforms.ToTensor()(Image.open(p).convert('RGB')) for p in hq_paths])
    53	    hq = hq.to(pipe.device) * 2.0 - 1.0
    54	    return encode_dispatch(pipe.vae, hq, pipe.args, pipe.device)[0]
    55	
    56	
    57	def load_hq_u8(paths):
    58	    return [np.asarray(Image.open(p).convert('RGB')) for p in paths]
    59	
    60	
    61	@torch.no_grad()
    62	def prelude(model, x, t, r, z):
    63	    """Everything forward_flexible does before the block stack (512x512 input -> stored RoPE)."""
    64	    assert x.shape[-1] // model.patch_size == model.x_embedder.img_size[0] // model.patch_size
    65	    x0 = model.x_embedder(x)
    66	    te = model.t_embedder(t)
    67	    re = model.r_embedder(r) * (t - r).unsqueeze(-1) if model.r_embedder is not None else 0
    68	    c = te + re
    69	    c0 = model.t_block(c)
    70	    if model.z_dims is not None and z is not None:
    71	        z = model.mlp_ca(model.layer_norm(z[0]))
    72	    return x0, c0, c, z
    73	
    74	
    75	@torch.no_grad()
    76	def head(model, h, c):
    77	    return model.unpatchify(model.final_layer(h, c))
    78	
    79	
    80	def rel(a, b):
    81	    """Per-sample ||a - b|| / ||b||."""
    82	    a, b = a.float().flatten(1), b.float().flatten(1)
    83	    return ((a - b).norm(dim=1) / b.norm(dim=1).clamp_min(1e-12)).cpu().numpy()
    84	
    85	
    86	def onestep_inputs(pipe, batch, idx, scale, seed):
    87	    inputs = pipe.load_inputs([p[1] for p in batch], scale)
    88	    lq_latent, z_fea = pipe.encode(inputs)
    89	    noise = batch_noise(seed, idx, lq_latent.shape[1:], pipe.device)
    90	    return inputs, lq_latent, z_fea, noise
    91	
    92	
    93	def write_json(path, obj):
    94	    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    95	    tmp = path + '.tmp'
    96	    with open(tmp, 'w') as f:
    97	        json.dump(obj, f, indent=1)
    98	    os.replace(tmp, path)
    99	    print('wrote', path)
     1	"""Stage 0 item 3: block probe of the released one-step student (no training).
     2	
     3	For each of the `depth` blocks, apply final_layer + unpatchify to the hidden state after that block,
     4	form the HQ latent estimate z_hat_i = noise - u_i (one step, t=1 -> r=0), and report per block:
     5	  rel_to_final_i = ||z_hat_i - z_hat_final|| / ||z_hat_final||
     6	  rel_to_gt_i    = ||z_hat_i - z_gt|| / ||z_gt||     (z_gt = VAE posterior-mode latent of HQ)
     7	and, for the first --decode_n images of each dataset, decoded PSNR(Y, ycbcr)/LPIPS vs HQ after
     8	the colour fix. The last block's estimate is checked against the shared sampler's output.
     9	
    10	  CUDA_VISIBLE_DEVICES=6 python stage0/block_probe.py --out /mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/block_probe.json
    11	"""
    12	import numpy as np
    13	import torch
    14	
    15	from common import (base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs, prelude,
    16	                    head, rel, hq_latent, load_hq_u8, to_uint8, color_fix, write_json)
    17	
    18	
    19	def main():
    20	    p = base_parser('/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/block_probe.json')
    21	    p.add_argument('--decode_n', type=int, default=16)
    22	    a = p.parse_args()
    23	    w, j, tag = resolve_checkpoint(a.ckpt)
    24	    pipe = Pipeline(w, j, a.device)
    25	    from looped_eval.metrics import Metrics
    26	    metrics = Metrics(['psnr_y', 'lpips'], a.device)
    27	    m = pipe.model
    28	    acc = {}
    29	    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
    30	        r = acc.setdefault(ds, {'to_final': [], 'to_gt': [], 'dec_psnr_y': [], 'dec_lpips': [],
    31	                                'final_vs_sampler_max_abs': 0.0})
    32	        inputs, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
    33	        B = lq_latent.shape[0]
    34	        t, rr = torch.ones(B, device=a.device), torch.zeros(B, device=a.device)
    35	        with torch.no_grad():
    36	            x0, c0, c, z = prelude(m, torch.cat([lq_latent, noise], 1), t, rr, z_fea)
    37	            x, est = x0, []
    38	            for blk in m.blocks:
    39	                x = blk(x, c0, z, m.feat_rope)
    40	                est.append(noise - head(m, x, c))
    41	            ref, _ = pipe.sample(lq_latent, z_fea, noise, 1, 1)
    42	            zgt = hq_latent(pipe, [q[2] for q in batch])
    43	        r['final_vs_sampler_max_abs'] = max(r['final_vs_sampler_max_abs'],
    44	                                            float((est[-1] - ref).abs().max()))
    45	        r['to_final'].append(np.stack([rel(e, est[-1]) for e in est], 1))  # (B, depth)
    46	        r['to_gt'].append(np.stack([rel(e, zgt) for e in est], 1))
    47	        dec = [k for k, i in enumerate(idx) if i < a.decode_n]
    48	        if dec:
    49	            hq = load_hq_u8([batch[k][2] for k in dec])
    50	            ps, lp = [], []
    51	            for e in est:
    52	                outs = to_uint8(pipe.decode(e[dec]))
    53	                fixed = [color_fix(o, inputs[k], a.color_fix) for o, k in zip(outs, dec)]
    54	                s = metrics(fixed, hq)
    55	                ps.append(s['psnr_y'])
    56	                lp.append(s['lpips'])
    57	            r['dec_psnr_y'].append(np.array(ps).T)  # (n_dec, depth)
    58	            r['dec_lpips'].append(np.array(lp).T)
    59	        print(ds, idx[-1] + 1, flush=True)
    60	    out = {'tag': tag, 'seed': a.seed, 'color_fix': a.color_fix, 'data': a.data, 'per_dataset': {}}
    61	    for ds, r in acc.items():
    62	        out['per_dataset'][ds] = {
    63	            'n_images': int(sum(x.shape[0] for x in r['to_final'])),
    64	            'final_vs_sampler_max_abs': r['final_vs_sampler_max_abs'],
    65	            'rel_to_final_per_block': np.concatenate(r['to_final']).mean(0).tolist(),
    66	            'rel_to_gt_per_block': np.concatenate(r['to_gt']).mean(0).tolist(),
    67	            'decoded_n': int(sum(x.shape[0] for x in r['dec_psnr_y'])),
    68	            'decoded_psnr_y_per_block': np.concatenate(r['dec_psnr_y']).mean(0).tolist(),
    69	            'decoded_lpips_per_block': np.concatenate(r['dec_lpips']).mean(0).tolist(),
    70	        }
    71	    write_json(a.out, out)
    72	
    73	
    74	if __name__ == '__main__':
    75	    main()
     1	"""Stage 0 item 4: repeat or skip a block span of the released student with no training.
     2	
     3	Variants of the block order (default span 8..19 inclusive):
     4	  normal: 0..27      repeat: 0..19, 8..19, 20..27      skip: 0..7, 20..27
     5	For each variant: latent change vs normal (||z - z_normal|| / ||z_normal||), latent distance to the
     6	ground-truth HQ latent, and decoded metrics vs HQ after the colour fix (PSNR/SSIM Y and RGB,
     7	LPIPS, DISTS, MUSIQ).
     8	
     9	  CUDA_VISIBLE_DEVICES=6 python stage0/repeat_skip.py --out /mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/repeat_skip.json
    10	"""
    11	import numpy as np
    12	import torch
    13	
    14	from common import (base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs, prelude,
    15	                    head, rel, hq_latent, load_hq_u8, to_uint8, color_fix, write_json)
    16	
    17	METRICS = ['psnr_y', 'psnr_rgb', 'ssim_y', 'ssim_rgb', 'lpips', 'dists', 'musiq']
    18	
    19	
    20	def orders(depth, lo, hi):
    21	    span = list(range(lo, hi + 1))
    22	    return {
    23	        'normal': list(range(depth)),
    24	        'repeat': list(range(hi + 1)) + span + list(range(hi + 1, depth)),
    25	        'skip': list(range(lo)) + list(range(hi + 1, depth)),
    26	    }
    27	
    28	
    29	def main():
    30	    p = base_parser('/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/repeat_skip.json')
    31	    p.add_argument('--span', type=int, nargs=2, default=[8, 19])
    32	    a = p.parse_args()
    33	    w, j, tag = resolve_checkpoint(a.ckpt)
    34	    pipe = Pipeline(w, j, a.device)
    35	    from looped_eval.metrics import Metrics
    36	    metrics = Metrics(METRICS, a.device)
    37	    m = pipe.model
    38	    ords = orders(len(m.blocks), *a.span)
    39	    acc = {}
    40	    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
    41	        inputs, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
    42	        B = lq_latent.shape[0]
    43	        t, rr = torch.ones(B, device=a.device), torch.zeros(B, device=a.device)
    44	        hq = load_hq_u8([q[2] for q in batch])
    45	        with torch.no_grad():
    46	            x0, c0, c, z = prelude(m, torch.cat([lq_latent, noise], 1), t, rr, z_fea)
    47	            zgt = hq_latent(pipe, [q[2] for q in batch])
    48	            est = {}
    49	            for name, order in ords.items():
    50	                x = x0
    51	                for i in order:
    52	                    x = m.blocks[i](x, c0, z, m.feat_rope)
    53	                est[name] = noise - head(m, x, c)
    54	        for name, e in est.items():
    55	            r = acc.setdefault(ds, {}).setdefault(name, {'rel_to_normal': [], 'rel_to_gt': [],
    56	                                                          **{k: [] for k in METRICS}})
    57	            r['rel_to_normal'].append(rel(e, est['normal']))
    58	            r['rel_to_gt'].append(rel(e, zgt))
    59	            outs = to_uint8(pipe.decode(e))
    60	            fixed = [color_fix(o, inp, a.color_fix) for o, inp in zip(outs, inputs)]
    61	            s = metrics(fixed, hq)
    62	            for k in METRICS:
    63	                r[k].extend(s[k])
    64	        print(ds, idx[-1] + 1, flush=True)
    65	    out = {'tag': tag, 'seed': a.seed, 'color_fix': a.color_fix, 'data': a.data, 'span': a.span,
    66	           'orders': ords, 'per_dataset': {
    67	               ds: {name: {k: float(np.mean(np.concatenate(v) if k.startswith('rel') else v))
    68	                           for k, v in r.items()} for name, r in d.items()}
    69	               for ds, d in acc.items()}}
    70	    write_json(a.out, out)
    71	
    72	
    73	if __name__ == '__main__':
    74	    main()
     1	"""Stage 0 item 5: teacher (VOSR_0.5B_ms, multi-step CFG) vs one-step student from the same noise/LQ.
     2	
     3	Teacher sampling is the shared VOSR.sample_multistep_fm, as inference_vosr.py calls it, with the
     4	teacher built with auxiliary_time_cond=False (as inference_vosr.py does). Guidance notes from
     5	the released code (commit 516f292):
     6	  * inference_vosr.py's effective cfg_scale is its CLI value (default 2.0; args.json also 2.0).
     7	    The README's benchmark presets are -0.5 (RealSR) and 0.5 (ScreenSR). Default here: --cfg_scale 0.5.
     8	  * sample_multistep_fm IGNORES --weak_cond_strength_aelq: it uses the mean of
     9	    weak_cond_strength_aelq_list = (0.05 + 0.25) / 2 = 0.15. --weak_strength W reproduces a fixed W
    10	    by setting that list to [W, W]; the default (None) keeps the released behaviour.
    11	Reports, per dataset: metrics vs HQ for teacher and student, and teacher-student distance
    12	(latent relative L2, PSNR-Y and LPIPS between the two decoded+colour-fixed outputs).
    13	
    14	  CUDA_VISIBLE_DEVICES=6 python stage0/teacher_gap.py --out /mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/teacher_gap.json
    15	"""
    16	import argparse
    17	
    18	import numpy as np
    19	import torch
    20	from safetensors.torch import load_file
    21	
    22	from common import (base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs, rel,
    23	                    load_hq_u8, to_uint8, color_fix, write_json)
    24	from looped_eval.pipeline import build_model, load_run_args, VOSR
    25	
    26	METRICS = ['psnr_y', 'psnr_rgb', 'ssim_y', 'ssim_rgb', 'lpips', 'dists', 'musiq']
    27	
    28	
    29	def main():
    30	    p = base_parser('/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/teacher_gap.json')
    31	    p.add_argument('--teacher', default='preset/ckpts/VOSR_0.5B_ms')
    32	    p.add_argument('--teacher_steps', type=int, default=25)
    33	    p.add_argument('--cfg_scale', type=float, default=0.5)
    34	    p.add_argument('--weak_strength', type=float, default=None)
    35	    a = p.parse_args()
    36	    w, j, tag = resolve_checkpoint(a.ckpt)
    37	    pipe = Pipeline(w, j, a.device)
    38	    tw, tj, ttag = resolve_checkpoint(a.teacher)
    39	    targs = load_run_args(tj)
    40	    if a.weak_strength is not None:
    41	        targs.weak_cond_strength_aelq_list = [a.weak_strength, a.weak_strength]
    42	    teacher = build_model(targs, load_file(tw), auxiliary_time_cond=False).to(a.device).eval()
    43	    teacher.forward = teacher.forward_flexible
    44	    tvosr = VOSR(time_dist=targs.time_dist, cfg_ratio=targs.cfg_ratio, cfg_scale=a.cfg_scale,
    45	                 interp_type=targs.interp_type, accelerator=argparse.Namespace(device=torch.device(a.device)),
    46	                 t_start=getattr(targs, 't_start', 0.0), t_end=getattr(targs, 't_end', 1.0), args=targs)
    47	    from looped_eval.metrics import Metrics
    48	    metrics = Metrics(METRICS, a.device)
    49	    acc = {}
    50	    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
    51	        inputs, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
    52	        hq = load_hq_u8([q[2] for q in batch])
    53	        with torch.no_grad():
    54	            zs, _ = pipe.sample(lq_latent, z_fea, noise, 1, 1)
    55	            zt = tvosr.sample_multistep_fm(teacher, lq_latent, venc_fea=z_fea,
    56	                                           n_steps=a.teacher_steps, noise=noise)
    57	        imgs = {}
    58	        for name, zz in (('student', zs), ('teacher', zt)):
    59	            outs = to_uint8(pipe.decode(zz))
    60	            imgs[name] = [color_fix(o, inp, a.color_fix) for o, inp in zip(outs, inputs)]
    61	        r = acc.setdefault(ds, {'student': {k: [] for k in METRICS}, 'teacher': {k: [] for k in METRICS},
    62	                                'latent_rel_student_to_teacher': [], 'psnr_y_student_vs_teacher': [],
    63	                                'lpips_student_vs_teacher': []})
    64	        for name in ('student', 'teacher'):
    65	            s = metrics(imgs[name], hq)
    66	            for k in METRICS:
    67	                r[name][k].extend(s[k])
    68	        st = metrics(imgs['student'], imgs['teacher'], ['psnr_y', 'lpips'])
    69	        r['psnr_y_student_vs_teacher'].extend(st['psnr_y'])
    70	        r['lpips_student_vs_teacher'].extend(st['lpips'])
    71	        r['latent_rel_student_to_teacher'].extend(rel(zs, zt).tolist())
    72	        print(ds, idx[-1] + 1, flush=True)
    73	    out = {'student': tag, 'teacher': ttag, 'teacher_steps': a.teacher_steps, 'cfg_scale': a.cfg_scale,
    74	           'weak_cond_strength_effective': float(np.mean(targs.weak_cond_strength_aelq_list)),
    75	           'seed': a.seed, 'color_fix': a.color_fix, 'data': a.data, 'per_dataset': {}}
    76	    for ds, r in acc.items():
    77	        out['per_dataset'][ds] = {
    78	            'n_images': len(r['latent_rel_student_to_teacher']),
    79	            'student': {k: float(np.mean(v)) for k, v in r['student'].items()},
    80	            'teacher': {k: float(np.mean(v)) for k, v in r['teacher'].items()},
    81	            **{k: float(np.mean(r[k])) for k in ('latent_rel_student_to_teacher',
    82	                                                 'psnr_y_student_vs_teacher', 'lpips_student_vs_teacher')},
    83	        }
    84	    write_json(a.out, out)
    85	
    86	
    87	if __name__ == '__main__':
    88	    main()

exec
/bin/bash -lc "nl -ba stage0/assert_equivalence.py; nl -ba stage0/repro_variants.py; nl -ba stage0/crosscheck_upstream.py; git show HEAD:inference_vosr_onestep.py | nl -ba | sed -n '1,560p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	"""A looped model loaded from the released student (only loop_fuse.* missing, zero-initialised)
     2	must give the same output as the un-looped model for every n_loops, on real inputs.
     3	
     4	Loads the student twice: plain (strict), and with loop_fuse=True (strict except exactly the two
     5	loop_fuse keys, which keep their zero init). Compares the one-step latent for n_loops in
     6	{1,2,4,8} with the plain model's, and also each pass's hidden state with the plain pass.
     7	Exits non-zero on any mismatch above --tol (default 0: bit-exact).
     8	
     9	  CUDA_VISIBLE_DEVICES=6 python stage0/assert_equivalence.py --data realsr:16
    10	"""
    11	import sys
    12	
    13	import torch
    14	from safetensors.torch import load_file
    15	
    16	from common import base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs, write_json
    17	from looped_eval.pipeline import LightningDiT, model_kwargs
    18	
    19	
    20	def main():
    21	    p = base_parser('/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/assert_equivalence.json')
    22	    p.add_argument('--loops', type=int, nargs='+', default=[1, 2, 4, 8])
    23	    p.add_argument('--tol', type=float, default=0.0)
    24	    p.set_defaults(data=['realsr:16'])
    25	    a = p.parse_args()
    26	    w, j, tag = resolve_checkpoint(a.ckpt)
    27	    pipe = Pipeline(w, j, a.device)  # plain student (strict load)
    28	    assert not pipe.model.has_loop_fuse
    29	    sd = load_file(w)
    30	    # Looped model from released weights: only loop_fuse.* may be missing (kept at zero init).
    31	    looped = LightningDiT(**model_kwargs(pipe.args, loop_fuse=True))
    32	    res = looped.load_state_dict(sd, strict=False)
    33	    assert sorted(res.missing_keys) == ['loop_fuse.bias', 'loop_fuse.weight'], res.missing_keys
    34	    assert not res.unexpected_keys, res.unexpected_keys
    35	    assert float(looped.loop_fuse.weight.abs().max()) == 0 and float(looped.loop_fuse.bias.abs().max()) == 0
    36	    looped = looped.to(a.device).eval()
    37	    looped.forward = looped.forward_flexible
    38	    worst = {L: 0.0 for L in a.loops}
    39	    worst_hidden = {L: 0.0 for L in a.loops}
    40	    n = 0
    41	    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
    42	        _, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
    43	        B = lq_latent.shape[0]
    44	        inp = torch.cat([lq_latent, noise], 1)
    45	        t, r = torch.ones(B, device=a.device), torch.zeros(B, device=a.device)
    46	        with torch.no_grad():
    47	            ref = pipe.model(inp, t, r, z_fea)
    48	            ref_h = pipe.model(inp, t, r, z_fea, return_passes=True)[1]['hidden'][0]
    49	            for L in a.loops:
    50	                out, passes = looped(inp, t, r, z_fea, n_loops=L, return_passes=True)
    51	                worst[L] = max(worst[L], float((out - ref).abs().max()))
    52	                worst_hidden[L] = max(worst_hidden[L], max(float((h - ref_h).abs().max())
    53	                                                           for h in passes['hidden']))
    54	        n += B
    55	        print(ds, idx[-1] + 1, worst, flush=True)
    56	    ok = all(v <= a.tol for v in list(worst.values()) + list(worst_hidden.values()))
    57	    write_json(a.out, {'tag': tag, 'n_images': n, 'data': a.data, 'tol': a.tol, 'pass': ok,
    58	                       'max_abs_out_diff': worst, 'max_abs_hidden_diff_any_pass': worst_hidden})
    59	    print('EQUIVALENCE', 'PASS' if ok else 'FAIL')
    60	    sys.exit(0 if ok else 1)
    61	
    62	
    63	if __name__ == '__main__':
    64	    main()
     1	"""Stage 0 item 1 follow-up: which released-pipeline choice could explain a reproduction gap?
     2	
     3	Runs the released student (seed 0, one step) under pipeline variants and reports PSNR/SSIM
     4	(Y ycbcr and RGB), LPIPS, DISTS, MUSIQ per variant and colour fix:
     5	  base          released path (posterior mode, light decoder)
     6	  stock_decoder SD2 VAE decoder instead of the light decoder
     7	  post_sample   VAE posterior .sample() instead of .mode() (CPU generator, seed 0 + image index)
     8	
     9	  CUDA_VISIBLE_DEVICES=6 python stage0/repro_variants.py --data realsr screensr
    10	"""
    11	import numpy as np
    12	import torch
    13	
    14	from common import (base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs,
    15	                    load_hq_u8, to_uint8, color_fix, write_json)
    16	from looped_eval.noise import image_noise
    17	
    18	METRICS = ['psnr_y', 'psnr_rgb', 'ssim_y', 'ssim_rgb', 'lpips', 'dists', 'musiq']
    19	FIXES = ['wavelet', 'adain', 'nofix']
    20	
    21	
    22	@torch.no_grad()
    23	def encode_sample(pipe, inputs, idx):
    24	    from torchvision import transforms
    25	    lq = torch.stack([transforms.ToTensor()(im) for im in inputs]).to(pipe.device) * 2.0 - 1.0
    26	    post = pipe.vae.encode(lq).latent_dist
    27	    eps = torch.stack([image_noise(10_000 + 0, i, post.mean.shape[1:]) for i in idx]).to(pipe.device)
    28	    return (post.mean + post.std * eps) * pipe.vae.config.scaling_factor
    29	
    30	
    31	def main():
    32	    p = base_parser('/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/repro_variants.json')
    33	    p.set_defaults(data=['realsr', 'screensr'])
    34	    a = p.parse_args()
    35	    w, j, tag = resolve_checkpoint(a.ckpt)
    36	    pipe = Pipeline(w, j, a.device)
    37	    from looped_eval.metrics import Metrics
    38	    metrics = Metrics(METRICS, a.device)
    39	    sf = pipe.vae.config.scaling_factor
    40	    acc = {}
    41	    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
    42	        inputs, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
    43	        hq = load_hq_u8([q[2] for q in batch])
    44	        with torch.no_grad():
    45	            z, _ = pipe.sample(lq_latent, z_fea, noise, 1, 1)
    46	            zs, _ = pipe.sample(encode_sample(pipe, inputs, idx), z_fea, noise, 1, 1)
    47	            px = {'base': pipe.decode(z),
    48	                  'stock_decoder': pipe.vae.decode(z / sf).sample.clamp(-1, 1),
    49	                  'post_sample': pipe.decode(zs)}
    50	        for var, x in px.items():
    51	            outs = to_uint8(x)
    52	            for cf in FIXES:
    53	                fixed = [color_fix(o, inp, cf) for o, inp in zip(outs, inputs)]
    54	                s = metrics(fixed, hq)
    55	                r = acc.setdefault(ds, {}).setdefault(f'{var}/{cf}', {k: [] for k in METRICS})
    56	                for k in METRICS:
    57	                    r[k].extend(s[k])
    58	        print(ds, idx[-1] + 1, flush=True)
    59	    out = {'tag': tag, 'seed': a.seed, 'per_dataset': {
    60	        ds: {v: {k: float(np.mean(x)) for k, x in r.items()} for v, r in d.items()} for ds, d in acc.items()}}
    61	    write_json(a.out, out)
    62	
    63	
    64	if __name__ == '__main__':
    65	    main()
     1	"""Cross-check looped_eval's pipeline against PNGs written by the unmodified released script.
     2	
     3	The released script seeds torch (manual_seed(seed)) once and draws torch.randn_like(lq_latent)
     4	on CUDA for each image in sorted order; no other CUDA random draw happens in between (VAE uses
     5	posterior mode, the model has no dropout). This script replays those draws, feeds them to
     6	looped_eval as the noise, and compares the resulting uint8 images with the released PNGs.
     7	
     8	  python stage0/crosscheck_upstream.py --lq_dir DIR --upstream_dir DIR --scale 4 --seed 42 \
     9	      --color_fix wavelet
    10	"""
    11	import argparse
    12	import os
    13	import sys
    14	
    15	import numpy as np
    16	import torch
    17	from PIL import Image
    18	
    19	sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    20	from looped_eval.pipeline import Pipeline, resolve_checkpoint, to_uint8, color_fix  # noqa: E402
    21	from looped_eval.data import IMG_EXTENSIONS  # noqa: E402
    22	
    23	
    24	def main():
    25	    p = argparse.ArgumentParser()
    26	    p.add_argument('--ckpt', default='preset/ckpts/VOSR_0.5B_os')
    27	    p.add_argument('--lq_dir', required=True)
    28	    p.add_argument('--upstream_dir', required=True)
    29	    p.add_argument('--scale', type=int, default=4)
    30	    p.add_argument('--seed', type=int, default=42)
    31	    p.add_argument('--color_fix', default='wavelet')
    32	    p.add_argument('--batch_size', type=int, default=1)
    33	    a = p.parse_args()
    34	    w, j, _ = resolve_checkpoint(a.ckpt)
    35	    pipe = Pipeline(w, j, 'cuda')
    36	    files = [f for f in sorted(os.listdir(a.lq_dir)) if os.path.splitext(f)[1].lower() in IMG_EXTENSIONS]
    37	    inputs = pipe.load_inputs([os.path.join(a.lq_dir, f) for f in files], a.scale)
    38	    lat = [pipe.encode([im])[0] for im in inputs]
    39	    torch.manual_seed(a.seed)
    40	    torch.cuda.manual_seed_all(a.seed)
    41	    noises = [torch.randn_like(x) for x in lat]  # same order and device as the released loop
    42	    for b0 in range(0, len(files), a.batch_size):
    43	        sl = slice(b0, b0 + a.batch_size)
    44	        lq_latent, z_fea = pipe.encode(inputs[sl])
    45	        z, _ = pipe.sample(lq_latent, z_fea, torch.cat(noises[sl]), 1, 1)
    46	        outs = to_uint8(pipe.decode(z))
    47	        for f, inp, o in zip(files[sl], inputs[sl], outs):
    48	            mine = color_fix(o, inp, a.color_fix).astype(np.int16)
    49	            up = np.asarray(Image.open(os.path.join(a.upstream_dir, os.path.splitext(f)[0] + '.png'))
    50	                            .convert('RGB')).astype(np.int16)
    51	            d = np.abs(mine - up)
    52	            print(f'{f}: max|diff|={d.max()} mean|diff|={d.mean():.5f} '
    53	                  f'frac_px_diff={(d > 0).mean():.5f}', flush=True)
    54	
    55	
    56	if __name__ == '__main__':
    57	    main()
     1	import os
     2	import sys
     3	import gc
     4	import types
     5	import glob
     6	import argparse
     7	import json
     8	import math
     9	import torch
    10	import torch.nn.functional as F
    11	import numpy as np
    12	from PIL import Image
    13	from torchvision import transforms
    14	from torchvision.transforms import Normalize
    15	from safetensors.torch import load_file
    16	from tqdm import tqdm
    17	
    18	torch.hub.set_dir('preset/ckpts/torch_cache')
    19	sys.path.append(os.getcwd())
    20	# Make the VOSR/ dir (where tiled_vae.py lives) importable from any run cwd.
    21	sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    22	
    23	from models.lightningdit import LightningDiT
    24	from models.light_decoder import LightDecoder
    25	from vosr import VOSR
    26	from tiled_vae import (
    27	    encode_dispatch, decode_dispatch,
    28	    _gaussian_weights, _make_tile_grid,
    29	)
    30	
    31	IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
    32	IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)
    33	
    34	SD2_LWDECODER_PATH = 'preset/ckpts/sd21_lwdecoder.pth'
    35	SD2_AE_PATH = 'preset/ckpts/stable-diffusion-2-1-base'
    36	QWEN_AE_PATH = 'preset/ckpts/Qwen-Image-vae-2d'
    37	
    38	
    39	IMG_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}
    40	
    41	def list_lq_images(input_path):
    42	    p = os.path.normpath(input_path)
    43	    if os.path.isfile(p):
    44	        return [p]
    45	    if os.path.isdir(p):
    46	        imgs = [
    47	            os.path.join(p, f) for f in sorted(os.listdir(p))
    48	            if os.path.splitext(f)[1].lower() in IMG_EXTENSIONS
    49	        ]
    50	        return imgs
    51	    return []
    52	
    53	
    54	def all_expected_outputs_exist(image_paths, out_dirs):
    55	    if not image_paths:
    56	        return False
    57	    for img_path in image_paths:
    58	        name = os.path.basename(img_path)
    59	        for d in out_dirs:
    60	            if not os.path.isfile(os.path.join(d, os.path.splitext(name)[0] + '.png')):
    61	                return False
    62	    return True
    63	
    64	
    65	def adain_color_fix(target, source):
    66	    from torchvision.transforms.functional import to_tensor, to_pil_image
    67	    target_tensor = to_tensor(target).unsqueeze(0)
    68	    source_tensor = to_tensor(source).unsqueeze(0)
    69	    eps = 1e-5
    70	    target_mean = torch.mean(target_tensor, dim=[2, 3], keepdim=True)
    71	    target_std = torch.std(target_tensor, dim=[2, 3], keepdim=True) + eps
    72	    source_mean = torch.mean(source_tensor, dim=[2, 3], keepdim=True)
    73	    source_std = torch.std(source_tensor, dim=[2, 3], keepdim=True) + eps
    74	    target_tensor = (target_tensor - target_mean) / target_std * source_std + source_mean
    75	    return to_pil_image(torch.clamp(target_tensor[0], 0, 1))
    76	
    77	
    78	def wavelet_color_fix(target, source):
    79	    import cv2
    80	    target_np = np.array(target).astype(np.float32) / 255.0
    81	    source_np = np.array(source.resize(target.size, Image.LANCZOS)).astype(np.float32) / 255.0
    82	    sigma = 5
    83	    source_low = cv2.GaussianBlur(source_np, (0, 0), sigma)
    84	    target_low = cv2.GaussianBlur(target_np, (0, 0), sigma)
    85	    target_high = target_np - target_low
    86	    result = np.clip(source_low + target_high, 0, 1) * 255.0
    87	    return Image.fromarray(result.astype(np.uint8))
    88	
    89	
    90	def load_config_with_cli(ckpt_path, parser):
    91	    cur = os.path.abspath(ckpt_path)
    92	    json_path = None
    93	    for _ in range(5):
    94	        candidate = os.path.join(cur, "args.json")
    95	        if os.path.isfile(candidate):
    96	            json_path = candidate
    97	            break
    98	        cur = os.path.dirname(cur)
    99	    if json_path is None:
   100	        print(f"Warning: args.json not found near {ckpt_path}, using default CLI args only.")
   101	        return parser.parse_args()
   102	    with open(json_path, 'r') as f:
   103	        json_args = json.load(f)
   104	    cli_args = parser.parse_args()
   105	    combined_args = argparse.Namespace()
   106	    for k, v in json_args.items():
   107	        setattr(combined_args, k, v)
   108	    for k, v in vars(cli_args).items():
   109	        if v is not None:
   110	            setattr(combined_args, k, v)
   111	        elif not hasattr(combined_args, k):
   112	            setattr(combined_args, k, v)
   113	    return combined_args
   114	
   115	
   116	def _clear_stale_distributed_env():
   117	    for k in (
   118	        'WORLD_SIZE', 'RANK', 'LOCAL_RANK', 'LOCAL_WORLD_SIZE',
   119	        'GROUP_RANK', 'ROLE_RANK', 'MASTER_ADDR', 'MASTER_PORT',
   120	        'TORCHELASTIC_RUN_ID', 'TORCHELASTIC_MAX_RESTARTS',
   121	    ):
   122	        os.environ.pop(k, None)
   123	
   124	
   125	def _inference_accelerator_stub():
   126	    _clear_stale_distributed_env()
   127	    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
   128	    return types.SimpleNamespace(device=dev)
   129	
   130	
   131	def preprocess_raw_image(x, args):
   132	    x = x / 255.
   133	    x = F.interpolate(x, args.dinov2_size, mode='bicubic').clip(0., 1.)
   134	    x = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)(x)
   135	    return x
   136	
   137	
   138	def load_dinov2(args, device):
   139	    if args.enc_type == 'dinov2b':
   140	        encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
   141	    elif args.enc_type == 'dinov2l':
   142	        encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14')
   143	    elif args.enc_type == 'dinov2g':
   144	        encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitg14')
   145	    del encoder.head
   146	    encoder.head = torch.nn.Identity()
   147	
   148	    def forward_with_features(self, x, masks=None):
   149	        features = {}
   150	        layer_indices = list(range(len(self.blocks)))
   151	        if isinstance(x, list):
   152	            return self.forward_features_list(x, masks)
   153	        x = self.prepare_tokens_with_masks(x, masks)
   154	        for i, blk in enumerate(self.blocks):
   155	            x = blk(x)
   156	            if i in layer_indices:
   157	                features[f'layer_{i}'] = x[:, 1:]
   158	        x_norm = self.norm(x)
   159	        return features, x_norm[:, 1:]
   160	
   161	    encoder.forward_with_features = types.MethodType(forward_with_features, encoder)
   162	    encoder = encoder.to(device).eval()
   163	    for p in encoder.parameters():
   164	        p.requires_grad_(False)
   165	    return encoder
   166	
   167	
   168	def get_venc_features(venc, lq_tensor, args):
   169	    with torch.no_grad():
   170	        raw_image = (0.5 * lq_tensor + 0.5) * 255
   171	        raw_image_ = preprocess_raw_image(raw_image, args)
   172	        features, x_norm = venc.forward_with_features(raw_image_)
   173	        z = [v for k, v in features.items() if k.startswith('layer_')]
   174	        z[-1] = x_norm
   175	        z = [z[i] for i in args.layer_dinov2b_list]
   176	    return z
   177	
   178	
   179	def _crop_venc_features(z_fea_full, hi, wi, he, we, lh, lw):
   180	    """Crop DINOv2 feature list from latent-space coordinates."""
   181	    tiles = []
   182	    for z_layer in z_fea_full:
   183	        B, N, C = z_layer.shape
   184	        fs = int(math.sqrt(N))
   185	        fh_s = int(hi / lh * fs)
   186	        fh_e = max(int(he / lh * fs), fh_s + 1)
   187	        fw_s = int(wi / lw * fs)
   188	        fw_e = max(int(we / lw * fs), fw_s + 1)
   189	        z_2d = z_layer.view(B, fs, fs, C)
   190	        tiles.append(z_2d[:, fh_s:fh_e, fw_s:fw_e, :].reshape(B, -1, C))
   191	    return tiles
   192	
   193	
   194	def tiled_latent_inference(
   195	    model, vae, venc, lq_tensor, args,
   196	    device='cuda', light_decoder=None,
   197	):
   198	    """
   199	    Latent-space tiled inference for VOSR DiT.
   200	
   201	    1. VAE-encode the full image once (no tile seams from encoder).
   202	    2. For each tile, crop the corresponding LQ pixel region, resize to
   203	       dinov2_size, and extract DINOv2 features independently.  This keeps
   204	       exact spatial correspondence (same as training) while producing a
   205	       constant feature shape across tiles (avoids @torch.compile recompilation).
   206	    3. Generate noise z for the full latent (consistent across overlapping tiles).
   207	    4. For each flow step, tile only the DiT forward pass in latent space,
   208	       blend velocity predictions with Gaussian weights, then update z globally.
   209	    5. VAE-decode the full result latent once.
   210	    """
   211	    AE_FACTOR = 8
   212	    b = lq_tensor.shape[0]
   213	    patch_size = getattr(args, 'patch_size', 2)
   214	
   215	    # --- Full-image encode (done once) ---
   216	    with torch.no_grad():
   217	        lq_latent, latents_mean, latents_std = encode_dispatch(vae, lq_tensor, args, device)
   218	
   219	    _, lc, lh, lw = lq_latent.shape
   220	
   221	    # --- Pixel tile params -> latent tile params (aligned to patch_size) ---
   222	    lt_size = max((args.tile_size // AE_FACTOR // patch_size) * patch_size, patch_size)
   223	    lt_overlap = max(args.tile_overlap // AE_FACTOR, lt_size // 8)
   224	    lt_size = min(lt_size, min(lh, lw))
   225	    lt_overlap = min(lt_overlap, lt_size - 1)
   226	
   227	    # --- Fast path: no tiling needed ---
   228	    if lh <= lt_size and lw <= lt_size:
   229	        print(f"[Tiled Latent]: latent {lh}x{lw} fits in tile {lt_size}, no tiling needed.")
   230	        with torch.no_grad():
   231	            z_fea = get_venc_features(venc, lq_tensor, args) if venc is not None else None
   232	            z = torch.randn_like(lq_latent)
   233	            n_steps = args.infer_steps
   234	            t_seq = torch.linspace(1., 0., n_steps + 1, device=device)
   235	            for i in range(n_steps):
   236	                t_cur, t_nxt = t_seq[i], t_seq[i + 1]
   237	                u = model(torch.cat([lq_latent, z], 1),
   238	                          t_cur.expand(b), t_nxt.expand(b), z_fea)
   239	                z = z - (t_cur - t_nxt) * u
   240	            return decode_dispatch(vae, z, args, latents_mean, latents_std, light_decoder)
   241	
   242	    # --- Build tile grid & Gaussian weights ---
   243	    h_pos = _make_tile_grid(lh, lt_size, lt_overlap)
   244	    w_pos = _make_tile_grid(lw, lt_size, lt_overlap)
   245	    g_weight = _gaussian_weights(lt_size, lt_size, lc, device)
   246	    print(f"[Tiled Latent]: latent {lh}x{lw}, tile={lt_size}, overlap={lt_overlap}, "
   247	          f"grid={len(h_pos)}x{len(w_pos)}")
   248	
   249	    # --- Per-tile DINOv2 features (pre-computed once) ---
   250	    # Each tile's pixel crop is independently resized to dinov2_size and fed
   251	    # through DINOv2, producing features with constant shape that exactly match
   252	    # the tile's spatial content (same as training-time behaviour).
   253	    tile_venc = {}
   254	    if venc is not None:
   255	        with torch.no_grad():
   256	            for hi in h_pos:
   257	                for wi in w_pos:
   258	                    ph_s, pw_s = hi * AE_FACTOR, wi * AE_FACTOR
   259	                    ph_e = min((hi + lt_size) * AE_FACTOR, lq_tensor.shape[2])
   260	                    pw_e = min((wi + lt_size) * AE_FACTOR, lq_tensor.shape[3])
   261	                    lq_crop = lq_tensor[:, :, ph_s:ph_e, pw_s:pw_e]
   262	                    tile_venc[(hi, wi)] = get_venc_features(venc, lq_crop, args)
   263	
   264	    # --- Full-latent noise (shared across tiles for consistency) ---
   265	    z = torch.randn_like(lq_latent)
   266	
   267	    # --- Flow matching loop with tiled DiT ---
   268	    n_steps = args.infer_steps
   269	    t_seq = torch.linspace(1., 0., n_steps + 1, device=device)
   270	
   271	    with torch.no_grad():
   272	        for step_i in range(n_steps):
   273	            t_cur, t_nxt = t_seq[step_i], t_seq[step_i + 1]
   274	            dt = t_cur - t_nxt
   275	
   276	            u_acc = torch.zeros_like(lq_latent)
   277	            w_acc = torch.zeros_like(lq_latent)
   278	
   279	            for hi in h_pos:
   280	                for wi in w_pos:
   281	                    he, we = hi + lt_size, wi + lt_size
   282	
   283	                    inp = torch.cat([lq_latent[:, :, hi:he, wi:we],
   284	                                     z[:, :, hi:he, wi:we]], dim=1)
   285	
   286	                    z_fea_tile = tile_venc.get((hi, wi))
   287	                    u_tile = model(inp, t_cur.expand(b), t_nxt.expand(b), z_fea_tile)
   288	
   289	                    u_acc[:, :, hi:he, wi:we] += u_tile * g_weight
   290	                    w_acc[:, :, hi:he, wi:we] += g_weight
   291	
   292	            z = z - dt * (u_acc / w_acc)
   293	
   294	    # --- Full-latent decode (done once) ---
   295	    with torch.no_grad():
   296	        return decode_dispatch(vae, z, args, latents_mean, latents_std, light_decoder)
   297	
   298	
   299	def main():
   300	    parser = argparse.ArgumentParser()
   301	    parser.add_argument('--checkpoint', '-c', type=str, required=True)
   302	    parser.add_argument('--input_image', '-i', type=str, required=True)
   303	    parser.add_argument('--output_dir', '-o', type=str, required=True)
   304	    parser.add_argument("--upscale", '-u', type=int, default=1)
   305	    parser.add_argument("--process_size", type=int, default=512)
   306	    parser.add_argument("--align_method", type=str, choices=['wavelet', 'adain', 'nofix'], default='wavelet')
   307	    parser.add_argument("--tile_size", type=int, default=0, help='Tile size for diffusion inference (0 to disable)')
   308	    parser.add_argument("--tile_overlap", type=int, default=32)
   309	    parser.add_argument('--vae_tile_size', type=int, default=None,
   310	                        help='VAE tile size in pixels for tiled encode/decode (default 0 = full-image VAE; '
   311	                             'the 4D-attention fix makes full VAE fit up to ~8K, so tiling is only for '
   312	                             'extreme sizes).')
   313	    parser.add_argument('--vae_tile_overlap', type=int, default=None,
   314	                        help='VAE tile overlap in pixels (default: follow --tile_overlap).')
   315	    parser.add_argument('--posterior_mode', action=argparse.BooleanOptionalAction, default=True,
   316	                        help='Deterministic VAE latent (latent_dist.mode()) instead of .sample() '
   317	                             '(needed for seam-free tiled encode).')
   318	    parser.add_argument('--infer_steps', type=int, default=1)
   319	    parser.add_argument('--seed', type=int, default=42)
   320	    parser.add_argument('--force_rerun', action='store_true')
   321	    parser.add_argument('--config', type=str, default='')
   322	
   323	    temp_args, _ = parser.parse_known_args()
   324	    args = load_config_with_cli(temp_args.checkpoint, parser)
   325	
   326	    if args.infer_steps is None:
   327	        args.infer_steps = 1
   328	    # vae_tile_size stays None (-> full-image VAE) by default; only explicit
   329	    # --vae_tile_size N enables tiled VAE for extreme (>~8K) inputs.
   330	
   331	    # Timestep-embedding structure: whether the student has the auxiliary r_embedder
   332	    # (2nd timestep embedding). Read from the ckpt's args.json — one-step models carry
   333	    # auxiliary_time_cond=False (single t_embedder), distilled students True. Old
   334	    # distilled ckpts lack the key -> default True (backward compatible). With
   335	    # infer_steps=1 the flow-matching recipe is identical for both structures, so the
   336	    # sampling path below needs no branch.
   337	    if getattr(args, 'auxiliary_time_cond', None) is None:
   338	        args.auxiliary_time_cond = True
   339	    args.auxiliary_time_cond = bool(args.auxiliary_time_cond)
   340	
   341	    seed = args.seed
   342	    image_paths = list_lq_images(args.input_image)
   343	    if not image_paths:
   344	        print("No LQ images found. Exit.")
   345	        return
   346	
   347	    # Output goes directly into the user-specified -o folder (no tag sub-dir).
   348	    out_dir = args.output_dir
   349	
   350	    if (
   351	        not getattr(args, 'force_rerun', False)
   352	        and not os.environ.get('INFER_NO_SKIP', '').lower() in ('1', 'true', 'yes')
   353	        and all_expected_outputs_exist(image_paths, [out_dir])
   354	    ):
   355	        print(f"Skip: all {len(image_paths)} outputs already exist. Use --force_rerun to override.")
   356	        return
   357	
   358	    torch.manual_seed(seed)
   359	    torch.cuda.manual_seed_all(seed)
   360	    np.random.seed(seed)
   361	
   362	    device = "cuda" if torch.cuda.is_available() else "cpu"
   363	    accelerator = _inference_accelerator_stub()
   364	    print(f"Loading model from {args.checkpoint}...")
   365	    print(f"Inference steps: {args.infer_steps}, Seed: {seed}")
   366	
   367	    # 1. Load VAE
   368	    ae_path = getattr(args, 'ae_path', QWEN_AE_PATH if args.ae_type == 'qwen' else SD2_AE_PATH)
   369	    if args.ae_type == "qwen":
   370	        from models.qwenimage_vae2d import AutoencoderKLQwenImage2D
   371	        vae = AutoencoderKLQwenImage2D.from_pretrained(ae_path)
   372	    elif args.ae_type == "sd2":
   373	        from diffusers import AutoencoderKL
   374	        vae = AutoencoderKL.from_pretrained(ae_path, subfolder="vae")
   375	    vae.to(device).eval()
   376	
   377	    # 2. Load LightDecoder (sd2 only)
   378	    light_decoder = None
   379	    if args.ae_type == 'sd2':
   380	        print(f"Loading LightDecoder from {SD2_LWDECODER_PATH}...")
   381	        ckpt = torch.load(SD2_LWDECODER_PATH, map_location="cpu")
   382	        dec_config = ckpt["config"]
   383	        light_decoder = LightDecoder(
   384	            in_channels=dec_config["in_channels"],
   385	            out_channels=dec_config["out_channels"],
   386	            block_out_channels=tuple(dec_config["block_out_channels"]),
   387	            layers_per_block=dec_config["layers_per_block"],
   388	        )
   389	        light_decoder.load_state_dict(ckpt["model_state_dict"])
   390	        light_decoder.to(device).eval()
   391	
   392	    # 3. Load Vision Encoder (dinov2)
   393	    venc = load_dinov2(args, device)
   394	
   395	    # 4. Load DiT Model (distilled student with auxiliary_time_cond)
   396	    base_channel = 4 if args.ae_type == 'sd2' else 16
   397	    model = LightningDiT(
   398	        input_size=args.resolution // 8,
   399	        patch_size=args.patch_size,
   400	        in_channels=2 * base_channel,
   401	        out_channels=base_channel,
   402	        hidden_size=args.dim,
   403	        depth=args.depth,
   404	        num_heads=args.num_heads,
   405	        mlp_ratio=args.mlp_ratio,
   406	        z_dims=args.enc_dim,
   407	        encdim_ratio=args.encdim_ratio,
   408	        auxiliary_time_cond=args.auxiliary_time_cond,
   409	        use_qknorm=args.use_qknorm,
   410	        use_swiglu=args.use_swiglu,
   411	        use_rope=args.use_rope,
   412	        use_rmsnorm=args.use_rmsnorm,
   413	        wo_shift=args.wo_shift,
   414	        num_fused_layers=len(args.layer_dinov2b_list),
   415	    )
   416	
   417	    search_dirs = [
   418	        os.path.join(args.checkpoint, "clean_weights"),
   419	        os.path.join(args.checkpoint, "checkpoints"),
   420	        args.checkpoint,
   421	    ]
   422	    weight_path = None
   423	    for d in search_dirs:
   424	        for name in ("ema_model.safetensors", "model.safetensors"):
   425	            candidate = os.path.join(d, name)
   426	            if os.path.isfile(candidate):
   427	                weight_path = candidate
   428	                break
   429	        if weight_path:
   430	            break
   431	    if weight_path is None:
   432	        hits = glob.glob(os.path.join(args.checkpoint, "**/*.safetensors"), recursive=True)
   433	        if not hits:
   434	            raise FileNotFoundError(f"No .safetensors found under {args.checkpoint}")
   435	        weight_path = hits[0]
   436	
   437	    print(f"Loading weights from {weight_path}")
   438	    state_dict = load_file(weight_path) if weight_path.endswith(".safetensors") else torch.load(weight_path, map_location="cpu")
   439	    model.load_state_dict(state_dict, strict=False)
   440	    model.to(device).eval()
   441	    model.forward = model.forward_flexible
   442	
   443	    # 5. Initialize VOSR
   444	    vosr_model = VOSR(
   445	        time_dist=args.time_dist,
   446	        cfg_ratio=args.cfg_ratio,
   447	        cfg_scale=args.cfg_scale,
   448	        interp_type=args.interp_type,
   449	        accelerator=accelerator,
   450	        t_start=args.t_start,
   451	        t_end=args.t_end,
   452	        args=args,
   453	    )
   454	
   455	    sample_fn = vosr_model.sample_onestep
   456	
   457	    # 6. Inference Loop
   458	    os.makedirs(out_dir, exist_ok=True)
   459	    args.output_dir = out_dir
   460	    to_tensor = transforms.ToTensor()
   461	    print(f"Processing {len(image_paths)} images...")
   462	
   463	    for idx, img_path in enumerate(tqdm(image_paths, file=sys.stderr)):
   464	        img_name = os.path.basename(img_path)
   465	        raw_img = Image.open(img_path).convert("RGB")
   466	        w, h = raw_img.size
   467	        target_w, target_h = w * args.upscale, h * args.upscale
   468	        if idx == 0:
   469	            print(f"Output size: {target_w}x{target_h}, input size: {w}x{h}")
   470	
   471	        input_img = raw_img.resize((target_w, target_h), Image.BICUBIC)
   472	        lq = to_tensor(input_img).unsqueeze(0).to(device) * 2.0 - 1.0
   473	
   474	        try:
   475	            if args.tile_size > 0:
   476	                sr_tensor = tiled_latent_inference(
   477	                    model, vae, venc, lq, args,
   478	                    device=device, light_decoder=light_decoder,
   479	                )
   480	            else:
   481	                with torch.no_grad():
   482	                    lq_latent, latents_mean, latents_std = encode_dispatch(vae, lq, args, device)
   483	                    z_fea = get_venc_features(venc, lq, args)
   484	                    sr_latent = sample_fn(model, lq_latent, n_steps=args.infer_steps, venc_fea=z_fea)
   485	                    sr_tensor = decode_dispatch(vae, sr_latent, args, latents_mean, latents_std, light_decoder)
   486	
   487	            sr_img = transforms.ToPILImage()(sr_tensor[0].cpu() * 0.5 + 0.5)
   488	            if args.align_method == 'adain':
   489	                sr_img = adain_color_fix(sr_img, input_img)
   490	            elif args.align_method == 'wavelet':
   491	                sr_img = wavelet_color_fix(sr_img, input_img)
   492	            sr_img.save(os.path.join(out_dir, os.path.splitext(img_name)[0] + '.png'))
   493	
   494	        except Exception as e:
   495	            print(f"Error processing {img_name}: {e}")
   496	            import traceback
   497	            traceback.print_exc()
   498	
   499	    gc.collect()
   500	    if torch.cuda.is_available():
   501	        torch.cuda.synchronize()
   502	        torch.cuda.empty_cache()
   503	    print("Done!")
   504	
   505	
   506	if __name__ == "__main__":
   507	    main()

codex
The first concrete discrepancy is already visible: the evaluator’s CLI still defaults to the released wavelet fix, while section 11.7 locks all later evaluation to AdaIN. I’m continuing into sampler parity, checkpoint identity/resume safety, and stage-0 formulas before assigning severity.
exec
/bin/bash -lc "rg -n \"def sample_onestep|def sample_multistep_fm|weak_cond_strength|def forward_flexible|return_passes|loop_state_norm|def encode_dispatch|def decode_dispatch|posterior_mode|scaling_factor|autocast\" vosr.py models/lightningdit.py tiled_vae.py inference_vosr.py inference_vosr_onestep.py && nl -ba vosr.py | sed -n '40,210p'; nl -ba tiled_vae.py | sed -n '1,240p'; nl -ba models/lightningdit.py | sed -n '500,725p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
inference_vosr_onestep.py:315:    parser.add_argument('--posterior_mode', action=argparse.BooleanOptionalAction, default=True,
inference_vosr.py:242:    weak_str = (args.weak_cond_strength_aelq_list[0] + args.weak_cond_strength_aelq_list[1]) / 2.
inference_vosr.py:319:    parser.add_argument('--posterior_mode', action=argparse.BooleanOptionalAction, default=True,
inference_vosr.py:324:    parser.add_argument('--weak_cond_strength_aelq', type=float, default=0.10)
tiled_vae.py:22:duplicated in the inference scripts, adding a deterministic `posterior_mode=True` default.
tiled_vae.py:66:def encode_latent(vae, x, args, device, posterior_mode=True):
tiled_vae.py:71:    sd2 : z * vae.config.scaling_factor
tiled_vae.py:78:        z = posterior.mode() if posterior_mode else posterior.sample()
tiled_vae.py:82:        z = posterior.mode() if posterior_mode else posterior.sample()
tiled_vae.py:83:        return z * vae.config.scaling_factor, None, None
tiled_vae.py:89:        sr_u = sr_latent / vae.config.scaling_factor
tiled_vae.py:105:def tiled_encode_latent(vae, x, args, device, tile_size, tile_overlap, posterior_mode=True):
tiled_vae.py:118:        z, mean, std = encode_latent(vae, pad, args, device, posterior_mode)
tiled_vae.py:133:            z_tile, mean, std = encode_latent(vae, crop, args, device, posterior_mode)
tiled_vae.py:184:def encode_dispatch(vae, x, args, device):
tiled_vae.py:188:    and `args.posterior_mode` (default True). Use this in the inference scripts so a
tiled_vae.py:191:    posterior_mode = bool(getattr(args, 'posterior_mode', True))
tiled_vae.py:195:        return tiled_encode_latent(vae, x, args, device, ts, overlap, posterior_mode)
tiled_vae.py:196:    return encode_latent(vae, x, args, device, posterior_mode)
tiled_vae.py:199:def decode_dispatch(vae, sr_latent, args, latents_mean, latents_std, light_decoder=None):
models/lightningdit.py:361:        loop_state_norm='none',
models/lightningdit.py:435:        assert loop_state_norm in ('none', 'rms'), loop_state_norm
models/lightningdit.py:436:        self.loop_state_norm = loop_state_norm
models/lightningdit.py:506:    def forward(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
models/lightningdit.py:527:        return self._loop_blocks_and_head(x, c0, c, z, self.feat_rope, n_loops, return_passes)
models/lightningdit.py:530:        if self.loop_state_norm == 'rms':
models/lightningdit.py:535:    def _loop_blocks_and_head(self, x0, c0, c, z, feat_rope, n_loops=1, return_passes=False):
models/lightningdit.py:564:                if return_passes:
models/lightningdit.py:571:        if return_passes:
models/lightningdit.py:613:    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
models/lightningdit.py:646:        return self._loop_blocks_and_head(x, c0, c, z, feat_rope, n_loops, return_passes)
vosr.py:85:        Fixed: use_aelq=True, use_venc=True, weak_cond_strength_venc=0, cond_strength_venc=1.
vosr.py:90:        weak_cond_strength_aelq = random.uniform(self.args.weak_cond_strength_aelq_list[0], self.args.weak_cond_strength_aelq_list[1])
vosr.py:91:        lq_weak = self.interpolate(lq, torch.zeros_like(lq), weak_cond_strength_aelq, self.interp_type)
vosr.py:96:        # weak_cond_strength_venc=0 => z_weak is zeros
vosr.py:110:        """Same as _prepare_cfg_conditions but uses args.weak_cond_strength_aelq (scalar) for distill losses."""
vosr.py:114:        lq_weak = self.interpolate(lq, torch.zeros_like(lq), self.args.weak_cond_strength_aelq, self.interp_type)
vosr.py:293:        with torch.autocast(device_type=device.type, enabled=False):
vosr.py:316:    def sample_onestep(self, model, lq, venc_fea=None, n_steps: int = 8, schedule: str = "linear", n_loops: int = 1, noise=None):
vosr.py:338:    def sample_multistep_fm(self, model, lq, venc_fea=None, n_steps: int = 25, schedule: str = "linear", noise=None):
vosr.py:344:        weak_cond_strength_aelq = (self.args.weak_cond_strength_aelq_list[0] + self.args.weak_cond_strength_aelq_list[1]) / 2.
vosr.py:345:        lq_weak = self.interpolate(lq, torch.zeros_like(lq), weak_cond_strength_aelq, self.interp_type)
vosr.py:347:        # weak_cond_strength_venc=0 => venc_fea_weak is zeros; cond_strength_venc=1 => venc_fea unchanged
    40	    def __init__(
    41	        self,
    42	        time_dist        = ['lognorm', -0.4, 1.0],
    43	        cfg_ratio        = 0.10,
    44	        cfg_scale        = 2.0,
    45	        interp_type      = 'lin',
    46	        u_weight         = 1,
    47	        a = 1.0,
    48	        b = 1.0,
    49	        accelerator = None,
    50	        t_start:                float = 0.0,
    51	        t_end:                  float = 1.0,
    52	        args=None,
    53	    ):
    54	        super().__init__()
    55	        self.time_dist   = time_dist
    56	        self.interp_type = interp_type
    57	        self.cfg_ratio   = cfg_ratio
    58	        self.cfg_scale   = cfg_scale
    59	        self.args = args
    60	        self.u_weight = u_weight
    61	        self.device = accelerator.device
    62	        self.a = a
    63	        self.b = b
    64	        self.t_start = t_start
    65	        self.t_end = t_end
    66	
    67	
    68	
    69	    def interpolate(self, cond, uncond, alpha, interp_type='linear'):
    70	        if interp_type == 'sph':
    71	            return alpha * cond + (1 - alpha**2)**0.5 * uncond
    72	        elif interp_type == 'lin':
    73	            return alpha * cond + (1 - alpha) * uncond
    74	
    75	    def sample_t_r_v1(self, B, device):
    76	        samples = torch.rand(B, 2, device=device)
    77	        t_raw, r_raw = samples[:, 0], samples[:, 1]
    78	        t = torch.maximum(t_raw, r_raw)
    79	        g = _beta_ratio((B,), self.a, self.b, device)
    80	        r = t.detach() * (1. - g)
    81	        return t, r
    82	
    83	    def _prepare_cfg_conditions(self, B, device, lq, z, cond_strength_aelq):
    84	        """Prepare lq_weak/lq_noised/lq_mixed and z_weak/z_noised/z_mixed for CFG training.
    85	        Fixed: use_aelq=True, use_venc=True, weak_cond_strength_venc=0, cond_strength_venc=1.
    86	        """
    87	        cfg_mask = torch.rand(B, device=device) < self.cfg_ratio
    88	        cfg_indices = (cfg_mask > 0).nonzero(as_tuple=True)[0]
    89	
    90	        weak_cond_strength_aelq = random.uniform(self.args.weak_cond_strength_aelq_list[0], self.args.weak_cond_strength_aelq_list[1])
    91	        lq_weak = self.interpolate(lq, torch.zeros_like(lq), weak_cond_strength_aelq, self.interp_type)
    92	        lq_noised = self.interpolate(lq, torch.randn_like(lq), cond_strength_aelq, interp_type='sph')
    93	        lq_mixed = lq_noised.clone()
    94	        lq_mixed[cfg_indices] = lq_weak[cfg_indices]
    95	
    96	        # weak_cond_strength_venc=0 => z_weak is zeros
    97	        z_weak = _zero_like(z)
    98	        # cond_strength_venc=1, sph interp with alpha=1 => z_noised = z
    99	        z_noised = z
   100	        z_mixed = _zero_like(z)  # will be overwritten below
   101	        if isinstance(z, (list, tuple)):
   102	            z_mixed = [zi.clone() for zi in z]
   103	        else:
   104	            z_mixed = z.clone()
   105	        _set_indices(z_mixed, cfg_indices, z_weak)
   106	
   107	        return cfg_indices, lq_weak, lq_noised, lq_mixed, z_weak, z_noised, z_mixed
   108	
   109	    def _prepare_cfg_conditions_distill(self, B, device, lq, z, cond_strength_aelq):
   110	        """Same as _prepare_cfg_conditions but uses args.weak_cond_strength_aelq (scalar) for distill losses."""
   111	        cfg_mask = torch.rand(B, device=device) < self.cfg_ratio
   112	        cfg_indices = (cfg_mask > 0).nonzero(as_tuple=True)[0]
   113	
   114	        lq_weak = self.interpolate(lq, torch.zeros_like(lq), self.args.weak_cond_strength_aelq, self.interp_type)
   115	        lq_noised = self.interpolate(lq, torch.randn_like(lq), cond_strength_aelq, interp_type='sph')
   116	        lq_mixed = lq_noised.clone()
   117	        lq_mixed[cfg_indices] = lq_weak[cfg_indices]
   118	
   119	        z_weak = _zero_like(z)
   120	        z_noised = z
   121	        if isinstance(z, (list, tuple)):
   122	            z_mixed = [zi.clone() for zi in z]
   123	        else:
   124	            z_mixed = z.clone()
   125	        _set_indices(z_mixed, cfg_indices, z_weak)
   126	
   127	        return cfg_indices, lq_weak, lq_noised, lq_mixed, z_weak, z_noised, z_mixed
   128	
   129	    def _teacher_target(self, model, model_tea, t, t_, lq_noised, lq_weak, z_t, z_noised, z_weak, z_mixed, v_target):
   130	        """Compute teacher/self-distill target v with CFG."""
   131	        with torch.no_grad():
   132	            inp_cond = torch.cat([lq_noised, z_t], dim=1)
   133	            inp_weak = torch.cat([lq_weak, z_t], dim=1)
   134	            omega = torch.where((t_ >= self.t_start) & (t_ <= self.t_end), self.cfg_scale, 1.0)
   135	            if model_tea is not None:
   136	                v_cond = model_tea(inp_cond, t=t, z=z_noised)
   137	                v_weak_pred = model_tea(inp_weak, t=t, z=z_weak)
   138	                v = v_weak_pred + omega * (v_cond - v_weak_pred)
   139	            else:
   140	                v_cond = v_target
   141	                v_weak_pred = model(inp_weak, t=t, r=t, z=z_weak)
   142	                v = v_weak_pred + omega * (v_cond - v_weak_pred)
   143	        return v
   144	
   145	    # ──────────────────── Training losses ──────────────────── #
   146	
   147	    def loss_fm(self, model, lq, hq, z=None, weight_dtype=None):
   148	        B, device = hq.size(0), hq.device
   149	        if self.time_dist[0] == 'uniform':
   150	            t = torch.rand(B, device=device)
   151	        elif self.time_dist[0] == 'lognorm':
   152	            mu, sigma = self.time_dist[-2], self.time_dist[-1]
   153	            rnd_normal = torch.randn(B, device=device)
   154	            t = torch.sigmoid(rnd_normal * sigma + mu)
   155	
   156	        t_ = rearrange(t, "b -> b 1 1 1")
   157	
   158	        cond_strength_aelq = torch.sigmoid(torch.randn(B, device=device) * self.args.cond_strength_aelq_list[1] + self.args.cond_strength_aelq_list[0])
   159	        cond_strength_aelq = rearrange(cond_strength_aelq, "b -> b 1 1 1")
   160	
   161	        eps = torch.randn_like(lq)
   162	
   163	        _, _, _, lq_mixed, _, _, z_mixed = self._prepare_cfg_conditions(B, device, lq, z, cond_strength_aelq)
   164	
   165	        z_t = (1 - t_) * hq + t_ * eps
   166	        inp = torch.cat([lq_mixed, z_t], dim=1)
   167	
   168	        v = eps - hq
   169	        v_current = model(inp, t, z=z_mixed)
   170	        v_error = v_current - v
   171	        loss = (v_error ** 2).mean()
   172	        return loss, loss
   173	
   174	    def loss_fm_distill_shortcut_improved(self, model, lq, hq, z=None, model_tea=None):
   175	        B, device = hq.size(0), hq.device
   176	        t, r = self.sample_t_r_v1(B, device)
   177	        t_ = rearrange(t, "b -> b 1 1 1")
   178	        r_ = rearrange(r, "b -> b 1 1 1")
   179	
   180	        cond_strength_aelq = torch.sigmoid(torch.randn(B, device=device) * self.args.cond_strength_aelq_list[1] + self.args.cond_strength_aelq_list[0])
   181	        cond_strength_aelq = rearrange(cond_strength_aelq, "b -> b 1 1 1")
   182	
   183	        eps = torch.randn_like(lq)
   184	        _, lq_weak, lq_noised, lq_mixed, z_weak, z_noised, z_mixed = self._prepare_cfg_conditions_distill(B, device, lq, z, cond_strength_aelq)
   185	
   186	        z_t = (1 - t_) * hq + t_ * eps
   187	        v_target = eps - hq
   188	        inp_mixed = torch.cat([lq_mixed, z_t], dim=1)
   189	
   190	        v = self._teacher_target(model, model_tea, t, t_, lq_noised, lq_weak, z_t, z_noised, z_weak, z_mixed, v_target)
   191	
   192	        v_current = model(inp_mixed, t=t, r=t, z=z_mixed)
   193	        v_loss = ((v_current - v) ** 2).mean()
   194	
   195	        with torch.no_grad():
   196	            s = (t + r) / 2
   197	            inp_i = torch.cat([lq_mixed, z_t], dim=1)
   198	            v1 = model(inp_i, t=t, r=s, z=z_mixed)
   199	
   200	            z_s = z_t - (t_-r_)/2*v1
   201	            inp_i = torch.cat([lq_mixed, z_s], dim=1)
   202	            v2 = model(inp_i, t=s, r=r, z=z_mixed)
   203	
   204	            integral_approx = (v1 + v2) / 2
   205	
   206	        u_current = model(inp_mixed, t, r, z_mixed)
   207	        u_loss = ((u_current - stopgrad(integral_approx)) ** 2).mean()
   208	
   209	        loss = v_loss + self.u_weight * u_loss
   210	        return loss, loss
     1	"""Tiled VAE (encoder/decoder) inference for the Qwen-Image 2D VAE (and SD2).
     2	
     3	The VOSR inference scripts tile only the DiT forward pass; the VAE encode/decode
     4	ran on the full image, which OOMs on large inputs (Qwen VAE is fp32; a 3840x2160
     5	encode needs ~130 GiB). This module adds Gaussian-blended tiled encode/decode so
     6	peak memory is bounded by one tile's activations.
     7	
     8	Why Gaussian blending is sufficient (vs. the SD/LDM `VAEHook` pad+crop machinery):
     9	Qwen's VAE uses RMSNorm2D (local, per-pixel/channel) and flat ModuleList blocks —
    10	there are no cross-tile statistics (GroupNorm) to reconcile, so each tile's forward
    11	is independent and a weighted blend is mathematically well-founded.
    12	
    13	Design:
    14	  - encode:  reflect-pad LQ to a multiple of 8, split into overlapping pixel tiles
    15	             aligned to the 8x downsample, encode each tile with `latent_dist.mode()`
    16	             (deterministic — `.sample()` draws uncorrelated randn per tile and would
    17	             create seams), Gaussian-blend latent tiles into one full normalized latent.
    18	  - decode:  split the SR latent into overlapping tiles, decode each to a pixel tile,
    19	             Gaussian-blend in pixel space (3ch) -> full SR image. Bounded memory.
    20	
    21	`encode_latent`/`decode_latent` replace the `_encode_latent`/`_decode_latent` helpers
    22	duplicated in the inference scripts, adding a deterministic `posterior_mode=True` default.
    23	"""
    24	
    25	import math
    26	import torch
    27	import torch.nn.functional as F
    28	
    29	AE_FACTOR = 8  # Qwen/SD2 VAE spatial compression ratio
    30	
    31	
    32	def _gaussian_weights(tile_h, tile_w, channels, device):
    33	    """2-D Gaussian blend mask (1, C, tile_h, tile_w) peaked at the centre."""
    34	    var = 0.01
    35	    mid_h, mid_w = (tile_h - 1) / 2, (tile_w - 1) / 2
    36	    y = torch.arange(tile_h, dtype=torch.float32)
    37	    x = torch.arange(tile_w, dtype=torch.float32)
    38	    wy = torch.exp(-((y - mid_h) / tile_h) ** 2 / (2 * var))
    39	    wx = torch.exp(-((x - mid_w) / tile_w) ** 2 / (2 * var))
    40	    w = wy[:, None] * wx[None, :]                       # (tile_h, tile_w)
    41	    return w.to(device).unsqueeze(0).unsqueeze(0).expand(1, channels, -1, -1)
    42	
    43	
    44	def _make_tile_grid(length, tile, overlap):
    45	    """Return sorted, deduplicated starting positions that cover *length*."""
    46	    stride = max(tile - overlap, 1)
    47	    if length <= tile:
    48	        return [0]
    49	    positions = list(range(0, length - tile + 1, stride))
    50	    if positions[-1] + tile < length:
    51	        positions.append(length - tile)
    52	    return sorted(set(positions))
    53	
    54	
    55	def _pad_to_multiple(x, multiple=8):
    56	    """Reflect-pad x to a multiple of `multiple`; return (padded, orig_h, orig_w)."""
    57	    _, _, h, w = x.shape
    58	    pad_h = (multiple - h % multiple) % multiple
    59	    pad_w = (multiple - w % multiple) % multiple
    60	    if pad_h == 0 and pad_w == 0:
    61	        return x, h, w
    62	    x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
    63	    return x, h, w
    64	
    65	
    66	def encode_latent(vae, x, args, device, posterior_mode=True):
    67	    """Single-shot VAE encode -> normalized latent. Mirrors the old _encode_latent,
    68	    but defaults to deterministic `latent_dist.mode()` instead of `.sample()`.
    69	
    70	    qwen: (z - latents_mean) * (1/latents_std)   (latents_std returned as 1/std)
    71	    sd2 : z * vae.config.scaling_factor
    72	    Returns (latent, latents_mean, latents_std); sd2 -> (latent, None, None).
    73	    """
    74	    if args.ae_type == 'qwen':
    75	        latents_mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1).to(device)
    76	        latents_std = 1.0 / torch.tensor(vae.config.latents_std).view(1, -1, 1, 1).to(device)
    77	        posterior = vae.encode(x).latent_dist
    78	        z = posterior.mode() if posterior_mode else posterior.sample()
    79	        return (z - latents_mean) * latents_std, latents_mean, latents_std
    80	    elif args.ae_type == 'sd2':
    81	        posterior = vae.encode(x).latent_dist
    82	        z = posterior.mode() if posterior_mode else posterior.sample()
    83	        return z * vae.config.scaling_factor, None, None
    84	
    85	
    86	def decode_latent(vae, sr_latent, args, latents_mean, latents_std, light_decoder=None):
    87	    """Single-shot VAE decode -> pixels in [-1, 1]. Mirrors the old _decode_latent."""
    88	    if args.ae_type == 'sd2':
    89	        sr_u = sr_latent / vae.config.scaling_factor
    90	        return light_decoder(sr_u).clamp(-1, 1)
    91	    elif args.ae_type == 'qwen':
    92	        sr_latent = sr_latent / latents_std + latents_mean
    93	        return vae.decode(sr_latent, return_dict=False)[0].clamp(-1, 1)
    94	
    95	
    96	def _tile_params(tile_size, tile_overlap, lh, lw):
    97	    """Latent-space tile size/overlap from pixel `tile_size`, capped to the latent dims."""
    98	    lt_size = max(tile_size // AE_FACTOR, 1)
    99	    lt_overlap = max(tile_overlap // AE_FACTOR, lt_size // 8)
   100	    lt_size = min(lt_size, min(lh, lw))
   101	    lt_overlap = min(lt_overlap, lt_size - 1)
   102	    return lt_size, lt_overlap
   103	
   104	
   105	def tiled_encode_latent(vae, x, args, device, tile_size, tile_overlap, posterior_mode=True):
   106	    """Gaussian-blended tiled VAE encode -> full normalized latent.
   107	
   108	    Output latent shape equals the untiled path: ceil(h/8) x ceil(w/8), so the
   109	    downstream DiT tile grid (which reads lh/lw from the latent) is unchanged.
   110	    Returns (latent, latents_mean, latents_std).
   111	    """
   112	    pad, orig_h, orig_w = _pad_to_multiple(x, 8)
   113	    lh, lw = pad.shape[2] // 8, pad.shape[3] // 8
   114	    lt_size, lt_overlap = _tile_params(tile_size, tile_overlap, lh, lw)
   115	
   116	    # Fast path: image fits in one tile -> single-shot encode of the padded image.
   117	    if lh <= lt_size and lw <= lt_size:
   118	        z, mean, std = encode_latent(vae, pad, args, device, posterior_mode)
   119	        return z, mean, std
   120	
   121	    h_pos = _make_tile_grid(lh, lt_size, lt_overlap)
   122	    w_pos = _make_tile_grid(lw, lt_size, lt_overlap)
   123	    print(f"[Tiled VAE encode]: pixel {orig_h}x{orig_w} -> latent {lh}x{lw}, "
   124	          f"tile={lt_size}, overlap={lt_overlap}, grid={len(h_pos)}x{len(w_pos)}")
   125	
   126	    b = pad.shape[0]
   127	    acc = wacc = g = None
   128	    mean = std = None
   129	    for hi in h_pos:
   130	        for wi in w_pos:
   131	            # Every crop boundary is a multiple of 8 -> the encoder emits exactly lt_size.
   132	            crop = pad[:, :, hi * 8:(hi + lt_size) * 8, wi * 8:(wi + lt_size) * 8]
   133	            z_tile, mean, std = encode_latent(vae, crop, args, device, posterior_mode)
   134	            if acc is None:
   135	                lc = z_tile.shape[1]
   136	                g = _gaussian_weights(lt_size, lt_size, lc, device)
   137	                acc = torch.zeros(b, lc, lh, lw, device=device, dtype=z_tile.dtype)
   138	                wacc = torch.zeros_like(acc)
   139	            acc[:, :, hi:hi + lt_size, wi:wi + lt_size] += z_tile * g
   140	            wacc[:, :, hi:hi + lt_size, wi:wi + lt_size] += g
   141	
   142	    blended = acc / wacc
   143	    # Crop back to the untiled latent size (ceil(orig/8)); padded right/bottom dropped.
   144	    out_lh, out_lw = math.ceil(orig_h / 8), math.ceil(orig_w / 8)
   145	    return blended[:, :, :out_lh, :out_lw], mean, std
   146	
   147	
   148	def tiled_decode_latent(vae, sr_latent, args, latents_mean, latents_std,
   149	                        light_decoder=None, tile_size=1024, tile_overlap=None):
   150	    """Gaussian-blended tiled VAE decode -> full pixel image (B,3,8*lh,8*lw) in [-1,1].
   151	
   152	    Decoding is done in pixel space (3ch): each latent tile maps to an exactly-8x
   153	    pixel tile, and overlapping tiles are blended with the peaked Gaussian mask.
   154	    Works for both qwen and sd2 (sd2 needs `light_decoder`).
   155	    """
   156	    b, _, lh, lw = sr_latent.shape
   157	    if tile_overlap is None:
   158	        tile_overlap = tile_size // 8
   159	    lt_size, lt_overlap = _tile_params(tile_size, tile_overlap, lh, lw)
   160	
   161	    if lh <= lt_size and lw <= lt_size:
   162	        return decode_latent(vae, sr_latent, args, latents_mean, latents_std, light_decoder)
   163	
   164	    h_pos = _make_tile_grid(lh, lt_size, lt_overlap)
   165	    w_pos = _make_tile_grid(lw, lt_size, lt_overlap)
   166	    print(f"[Tiled VAE decode]: latent {lh}x{lw}, tile={lt_size}, overlap={lt_overlap}, "
   167	          f"grid={len(h_pos)}x{len(w_pos)}")
   168	
   169	    out_h, out_w = lh * 8, lw * 8
   170	    g = _gaussian_weights(lt_size * 8, lt_size * 8, 3, sr_latent.device)
   171	    acc = torch.zeros(b, 3, out_h, out_w, device=sr_latent.device)
   172	    wacc = torch.zeros_like(acc)
   173	    for hi in h_pos:
   174	        for wi in w_pos:
   175	            he, we = hi + lt_size, wi + lt_size
   176	            pix = decode_latent(vae, sr_latent[:, :, hi:he, wi:we],
   177	                                args, latents_mean, latents_std, light_decoder)
   178	            acc[:, :, hi * 8:he * 8, wi * 8:we * 8] += pix * g
   179	            wacc[:, :, hi * 8:he * 8, wi * 8:we * 8] += g
   180	
   181	    return (acc / wacc).clamp(-1, 1)
   182	
   183	
   184	def encode_dispatch(vae, x, args, device):
   185	    """encode_latent, but tiled when args.vae_tile_size > 0.
   186	
   187	    Reads `args.vae_tile_size`, `args.vae_tile_overlap` (None -> follow tile_overlap),
   188	    and `args.posterior_mode` (default True). Use this in the inference scripts so a
   189	    single --vae_tile_size flag controls VAE tiling.
   190	    """
   191	    posterior_mode = bool(getattr(args, 'posterior_mode', True))
   192	    ts = getattr(args, 'vae_tile_size', 0)
   193	    if ts and ts > 0:
   194	        overlap = getattr(args, 'vae_tile_overlap', None) or getattr(args, 'tile_overlap', ts // 8)
   195	        return tiled_encode_latent(vae, x, args, device, ts, overlap, posterior_mode)
   196	    return encode_latent(vae, x, args, device, posterior_mode)
   197	
   198	
   199	def decode_dispatch(vae, sr_latent, args, latents_mean, latents_std, light_decoder=None):
   200	    """decode_latent, but tiled when args.vae_tile_size > 0. See encode_dispatch."""
   201	    ts = getattr(args, 'vae_tile_size', 0)
   202	    if ts and ts > 0:
   203	        overlap = getattr(args, 'vae_tile_overlap', None) or getattr(args, 'tile_overlap', ts // 8)
   204	        return tiled_decode_latent(vae, sr_latent, args, latents_mean, latents_std,
   205	                                   light_decoder, tile_size=ts, tile_overlap=overlap)
   206	    return decode_latent(vae, sr_latent, args, latents_mean, latents_std, light_decoder)
   500	    
   501	    def disable_fused_attn(self):
   502	        for block in self.blocks:
   503	            block.attn.fused_attn = False
   504	            block.cross_attn.fused_attn = False
   505	
   506	    def forward(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
   507	        """
   508	        Forward pass of LightningDiT.
   509	        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
   510	        t: (N,) tensor of diffusion timesteps
   511	        r: (N,) tensor of auxiliary timesteps (shortcut endpoint)
   512	        """
   513	
   514	        x = self.x_embedder(x)
   515	        t_raw = t                                                        # (N,) save raw timestep
   516	        t = self.t_embedder(t)                                          # (N, D)
   517	        r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
   518	        c = t + r                                                        # (N, D)
   519	
   520	        c0 = self.t_block(c)
   521	
   522	        if self.z_dims is not None:
   523	            z = z[0]
   524	            z = self.layer_norm(z)  
   525	            z = self.mlp_ca(z)  
   526	
   527	        return self._loop_blocks_and_head(x, c0, c, z, self.feat_rope, n_loops, return_passes)
   528	
   529	    def _loop_state(self, h, eps=1e-6):
   530	        if self.loop_state_norm == 'rms':
   531	            hf = h.float()
   532	            return (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(h.dtype)
   533	        return h
   534	
   535	    def _loop_blocks_and_head(self, x0, c0, c, z, feat_rope, n_loops=1, return_passes=False):
   536	        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
   537	        anchor tokens x0 (pass k>1 input: x0 + loop_fuse(h_{k-1})); head on the last pass.
   538	        Only the last pass carries gradient; an enclosing no_grad is respected."""
   539	        n_loops = int(n_loops)
   540	        if n_loops < 1:
   541	            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
   542	        if n_loops > 1 and self.loop_fuse is None:
   543	            raise ValueError("n_loops > 1 requires a model built with loop_fuse=True")
   544	        use_checkpoint = self.use_checkpoint
   545	        grad_enabled = torch.is_grad_enabled()
   546	        hidden, outputs = [], []
   547	        h = None
   548	        for k in range(n_loops):
   549	            last = (k == n_loops - 1)
   550	            # Non-last passes see detached inputs: numerically identical, and they then hit the same
   551	            # torch.compile graphs as other no-grad calls (requires_grad is part of the guards).
   552	            xa, ca, za = (x0, c0, z) if last else (x0.detach(), c0.detach(), _detach(z))
   553	            with torch.set_grad_enabled(grad_enabled and last):
   554	                x = xa if h is None else xa + self.loop_fuse(self._loop_state(h))
   555	                for block in self.blocks:
   556	                    if use_checkpoint:
   557	                        x = checkpoint(block, x, ca, za, feat_rope, use_reentrant=True)
   558	                    else:
   559	                        x = block(x, ca, za, feat_rope)
   560	                h = x
   561	                if last:
   562	                    x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
   563	                    out = self.unpatchify(x)                  # (N, out_channels, H, W)
   564	                if return_passes:
   565	                    hidden.append(h.detach())
   566	                    if last:
   567	                        outputs.append(out.detach())
   568	                    else:
   569	                        with torch.no_grad():
   570	                            outputs.append(self.unpatchify(self.final_layer(h, c.detach())).detach())
   571	        if return_passes:
   572	            return out, {"hidden": hidden, "outputs": outputs}
   573	        return out
   574	    
   575	    def _get_dynamic_rope(self, hw_seq_len, device, dtype):
   576	        """
   577	        Dynamically generate RoPE for variable-size inputs.
   578	
   579	        Args:
   580	            hw_seq_len: patch grid side length (H // patch_size)
   581	            device: target device
   582	            dtype: target dtype
   583	        Returns:
   584	            A temporary RoPE forward callable.
   585	        """
   586	        if not self.use_rope:
   587	            return None
   588	
   589	        half_head_dim = self.hidden_size // self.num_heads // 2
   590	        pt_seq_len = self.x_embedder.img_size[0] // self.patch_size
   591	
   592	        from einops import repeat
   593	        theta = 10000
   594	        freqs = 1. / (theta ** (torch.arange(0, half_head_dim, 2, device=device)[:(half_head_dim // 2)].float() / half_head_dim))
   595	
   596	        t = torch.arange(hw_seq_len, device=device).float() / hw_seq_len * pt_seq_len
   597	
   598	        freqs = torch.einsum('..., f -> ... f', t, freqs)
   599	        freqs = repeat(freqs, '... n -> ... (n r)', r=2)
   600	
   601	        from .pos_embed import broadcat
   602	        freqs = broadcat((freqs[:, None, :], freqs[None, :, :]), dim=-1)
   603	
   604	        freqs_cos = freqs.cos().view(-1, freqs.shape[-1]).to(dtype)
   605	        freqs_sin = freqs.sin().view(-1, freqs.shape[-1]).to(dtype)
   606	
   607	        def dynamic_rope_fn(t_input):
   608	            from .pos_embed import rotate_half
   609	            return t_input * freqs_cos + rotate_half(t_input) * freqs_sin
   610	
   611	        return dynamic_rope_fn
   612	
   613	    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
   614	        """
   615	        Forward pass that supports variable input sizes.
   616	        Unlike the standard forward, this dynamically generates RoPE
   617	        to accommodate the current input resolution.
   618	        """
   619	        N, C, H, W = x.shape
   620	        assert H == W, "forward_flexible currently only supports square inputs"
   621	
   622	        current_hw_seq_len = H // self.patch_size
   623	
   624	        x = self.x_embedder(x)   # (N, T, D)
   625	        t_raw = t   
   626	        t = self.t_embedder(t)                                          # (N, D)
   627	        r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
   628	        c = t + r                                                        # (N, D)
   629	
   630	        c0 = self.t_block(c)
   631	
   632	        if self.z_dims is not None and z is not None:
   633	            z = z[0]
   634	            z = self.layer_norm(z)  
   635	            z = self.mlp_ca(z)
   636	
   637	        if self.use_rope:
   638	            train_hw_seq_len = self.x_embedder.img_size[0] // self.patch_size
   639	            if current_hw_seq_len != train_hw_seq_len:
   640	                feat_rope = self._get_dynamic_rope(current_hw_seq_len, x.device, x.dtype)
   641	            else:
   642	                feat_rope = self.feat_rope
   643	        else:
   644	            feat_rope = None
   645	
   646	        return self._loop_blocks_and_head(x, c0, c, z, feat_rope, n_loops, return_passes)
   647	
   648	  
   649	
   650	def interpolate_pos_embed_2d(pos_embed, new_size, old_size):
   651	    """
   652	    Interpolate 2D positional embeddings via bicubic resize.
   653	    pos_embed: [1, old_H*old_W, D]
   654	    new_size: (new_H, new_W)
   655	    old_size: (old_H, old_W)
   656	    """
   657	    if new_size == old_size:
   658	        return pos_embed
   659	
   660	    old_H, old_W = old_size
   661	    new_H, new_W = new_size
   662	    D = pos_embed.shape[-1]
   663	
   664	    pos_embed_2d = pos_embed.reshape(1, old_H, old_W, D).permute(0, 3, 1, 2)
   665	
   666	    pos_embed_new = F.interpolate(
   667	        pos_embed_2d,
   668	        size=(new_H, new_W),
   669	        mode='bicubic',
   670	        align_corners=False
   671	    )
   672	
   673	    pos_embed_new = pos_embed_new.permute(0, 2, 3, 1).reshape(1, new_H * new_W, D)
   674	
   675	    return pos_embed_new
   676	
   677	def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
   678	    """
   679	    grid_size: int of the grid height and width
   680	    return:
   681	    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
   682	    """
   683	    grid_h = np.arange(grid_size, dtype=np.float32)
   684	    grid_w = np.arange(grid_size, dtype=np.float32)
   685	    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
   686	    grid = np.stack(grid, axis=0)
   687	
   688	    grid = grid.reshape([2, 1, grid_size, grid_size])
   689	    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
   690	    if cls_token and extra_tokens > 0:
   691	        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
   692	    return pos_embed
   693	
   694	
   695	def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
   696	    assert embed_dim % 2 == 0
   697	
   698	    # use half of dimensions to encode grid_h
   699	    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
   700	    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)
   701	
   702	    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
   703	    return emb
   704	
   705	
   706	def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
   707	    """
   708	    embed_dim: output dimension for each position
   709	    pos: a list of positions to be encoded: size (M,)
   710	    out: (M, D)
   711	    """
   712	    assert embed_dim % 2 == 0
   713	    omega = np.arange(embed_dim // 2, dtype=np.float64)
   714	    omega /= embed_dim / 2.
   715	    omega = 1. / 10000**omega  # (D/2,)
   716	
   717	    pos = pos.reshape(-1)  # (M,)
   718	    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product
   719	
   720	    emb_sin = np.sin(out) # (M, D/2)
   721	    emb_cos = np.cos(out) # (M, D/2)
   722	
   723	    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
   724	    return emb
   725	

exec
/bin/bash -lc "nl -ba vosr.py | sed -n '280,390p'; git show HEAD:vosr.py | nl -ba | sed -n '270,370p'; git show HEAD:inference_vosr.py | nl -ba | sed -n '200,500p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   280	        return loss, loss
   281	
   282	    def loss_recon_onestep(self, model, lq, z, gt_pix, decode_fn, lpips_fn, n_loops=1, lpips_weight=2.0):
   283	        """Loss set A: one-step sample at (t=1, r=0) from the clean LQ latent and full DINOv2
   284	        features (as at inference), decoded by the frozen decoder; pixel MSE + lpips_weight * LPIPS.
   285	        decode_fn: latent (model scale) -> pixels in [-1, 1]; gt_pix in [-1, 1];
   286	        lpips_fn takes two images in [0, 1]."""
   287	        B, device = lq.size(0), lq.device
   288	        eps = torch.randn_like(lq)
   289	        t = torch.ones(B, device=device)
   290	        r = torch.zeros(B, device=device)
   291	        u = model(torch.cat([lq, eps], dim=1), t=t, r=r, z=z, n_loops=n_loops)
   292	        z_hat = eps - u                                   # = sample_onestep with n_steps=1
   293	        with torch.autocast(device_type=device.type, enabled=False):
   294	            pred = decode_fn(z_hat.float())               # [-1, 1], not clamped (keeps gradient)
   295	            gt = gt_pix.float()
   296	            mse = ((pred - gt) ** 2).mean()
   297	            lp = lpips_fn(((pred + 1) / 2).clamp(0, 1), ((gt + 1) / 2).clamp(0, 1)).mean()
   298	        loss = mse + lpips_weight * lp
   299	        return loss, {"recon_mse": mse.detach(), "recon_lpips": lp.detach()}
   300	
   301	    def loss_set_c(self, model, lq, hq, z, model_tea, gt_pix, decode_fn, lpips_fn, n_loops=1, lambda_recon=0.5):
   302	        """Loss set C: released RCGM distillation loss (set B) + lambda_recon * set A, the A term
   303	        from one extra student call at (1, 0) with the same n_loops."""
   304	        loss_b, _, terms = self.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea, n_loops=n_loops, return_terms=True)
   305	        loss_a, terms_a = self.loss_recon_onestep(model, lq, z, gt_pix, decode_fn, lpips_fn, n_loops=n_loops)
   306	        loss = loss_b + lambda_recon * loss_a
   307	        terms.update(terms_a)
   308	        terms.update({"loss_b": loss_b.detach(), "loss_a": loss_a.detach()})
   309	        return loss, loss, terms
   310	
   311	    
   312	
   313	    # ──────────────────── Sampling ──────────────────── #
   314	
   315	    @torch.no_grad()
   316	    def sample_onestep(self, model, lq, venc_fea=None, n_steps: int = 8, schedule: str = "linear", n_loops: int = 1, noise=None):
   317	        B, device = lq.size(0), lq.device
   318	        z = torch.randn_like(lq) if noise is None else noise.to(device=lq.device, dtype=lq.dtype)
   319	
   320	        if schedule == "linear":
   321	            t_seq = torch.linspace(1., 0., n_steps + 1, device=device)
   322	        elif schedule == "cosine":
   323	            t_seq = torch.cos(torch.linspace(0, np.pi / 2, n_steps + 1, device=device))
   324	        else:
   325	            raise ValueError("schedule must be 'linear' or 'cosine'")
   326	
   327	        for i in range(n_steps):
   328	            t_cur, t_next = t_seq[i], t_seq[i + 1]
   329	            inp = torch.cat([lq, z], dim=1)
   330	            u = model(inp, t_cur.repeat(B), t_next.repeat(B), venc_fea, n_loops=n_loops)
   331	            z = z - (t_cur - t_next) * u
   332	
   333	        return z
   334	
   335	    
   336	
   337	    @torch.no_grad()
   338	    def sample_multistep_fm(self, model, lq, venc_fea=None, n_steps: int = 25, schedule: str = "linear", noise=None):
   339	        B, device = lq.size(0), lq.device
   340	
   341	        eps = torch.randn_like(lq) if noise is None else noise.to(device=lq.device, dtype=lq.dtype)
   342	
   343	        # CFG condition preparation (cfg_ratio > 0 always)
   344	        weak_cond_strength_aelq = (self.args.weak_cond_strength_aelq_list[0] + self.args.weak_cond_strength_aelq_list[1]) / 2.
   345	        lq_weak = self.interpolate(lq, torch.zeros_like(lq), weak_cond_strength_aelq, self.interp_type)
   346	
   347	        # weak_cond_strength_venc=0 => venc_fea_weak is zeros; cond_strength_venc=1 => venc_fea unchanged
   348	        if isinstance(venc_fea, (list, tuple)):
   349	            venc_fea_weak = [torch.zeros_like(fea) for fea in venc_fea]
   350	        else:
   351	            venc_fea_weak = torch.zeros_like(venc_fea) if venc_fea is not None else None
   352	
   353	        z = eps
   354	
   355	        if schedule == "linear":
   356	            t_seq = torch.linspace(1., 0., n_steps + 1, device=device)
   357	        elif schedule == "cosine":
   358	            t_seq = torch.cos(torch.linspace(0, np.pi / 2, n_steps + 1, device=device))
   359	        else:
   360	            raise ValueError("schedule must be 'linear' or 'cosine'")
   361	
   362	        for i in range(n_steps):
   363	            t_cur, t_next = t_seq[i], t_seq[i + 1]
   364	            dt = t_cur - t_next
   365	
   366	            model_inp = torch.cat([lq, z], dim=1)
   367	            model_t = t_cur.repeat(B)
   368	            model_venc_fea = venc_fea
   369	
   370	            if t_cur <= self.t_end and t_cur >= self.t_start:
   371	                inp_weak = torch.cat([lq_weak, z], dim=1)
   372	                model_inp = torch.cat([model_inp, inp_weak], dim=0)
   373	                model_t = model_t.repeat(2)
   374	
   375	                if venc_fea is not None:
   376	                    if isinstance(venc_fea, (list, tuple)):
   377	                        model_venc_fea = [torch.cat([v, w], dim=0) for v, w in zip(venc_fea, venc_fea_weak)]
   378	                    else:
   379	                        model_venc_fea = torch.cat([venc_fea, venc_fea_weak], dim=0)
   380	
   381	            d_cur = model(model_inp, model_t, z=model_venc_fea)
   382	
   383	            if t_cur <= self.t_end and t_cur >= self.t_start:
   384	                d_cur_cond, d_cur_weak = d_cur.chunk(2)
   385	                d_cur = d_cur_weak + self.cfg_scale * (d_cur_cond - d_cur_weak)
   386	
   387	            z = z - dt * d_cur
   388	
   389	        return z
   270	
   271	        loss = v_loss + self.u_weight * u_loss
   272	        return loss, loss
   273	
   274	    
   275	
   276	    # ──────────────────── Sampling ──────────────────── #
   277	
   278	    @torch.no_grad()
   279	    def sample_onestep(self, model, lq, venc_fea=None, n_steps: int = 8, schedule: str = "linear"):
   280	        B, device = lq.size(0), lq.device
   281	        z = torch.randn_like(lq)
   282	
   283	        if schedule == "linear":
   284	            t_seq = torch.linspace(1., 0., n_steps + 1, device=device)
   285	        elif schedule == "cosine":
   286	            t_seq = torch.cos(torch.linspace(0, np.pi / 2, n_steps + 1, device=device))
   287	        else:
   288	            raise ValueError("schedule must be 'linear' or 'cosine'")
   289	
   290	        for i in range(n_steps):
   291	            t_cur, t_next = t_seq[i], t_seq[i + 1]
   292	            inp = torch.cat([lq, z], dim=1)
   293	            u = model(inp, t_cur.repeat(B), t_next.repeat(B), venc_fea)
   294	            z = z - (t_cur - t_next) * u
   295	
   296	        return z
   297	
   298	    
   299	
   300	    @torch.no_grad()
   301	    def sample_multistep_fm(self, model, lq, venc_fea=None, n_steps: int = 25, schedule: str = "linear"):
   302	        B, device = lq.size(0), lq.device
   303	
   304	        eps = torch.randn_like(lq)
   305	
   306	        # CFG condition preparation (cfg_ratio > 0 always)
   307	        weak_cond_strength_aelq = (self.args.weak_cond_strength_aelq_list[0] + self.args.weak_cond_strength_aelq_list[1]) / 2.
   308	        lq_weak = self.interpolate(lq, torch.zeros_like(lq), weak_cond_strength_aelq, self.interp_type)
   309	
   310	        # weak_cond_strength_venc=0 => venc_fea_weak is zeros; cond_strength_venc=1 => venc_fea unchanged
   311	        if isinstance(venc_fea, (list, tuple)):
   312	            venc_fea_weak = [torch.zeros_like(fea) for fea in venc_fea]
   313	        else:
   314	            venc_fea_weak = torch.zeros_like(venc_fea) if venc_fea is not None else None
   315	
   316	        z = eps
   317	
   318	        if schedule == "linear":
   319	            t_seq = torch.linspace(1., 0., n_steps + 1, device=device)
   320	        elif schedule == "cosine":
   321	            t_seq = torch.cos(torch.linspace(0, np.pi / 2, n_steps + 1, device=device))
   322	        else:
   323	            raise ValueError("schedule must be 'linear' or 'cosine'")
   324	
   325	        for i in range(n_steps):
   326	            t_cur, t_next = t_seq[i], t_seq[i + 1]
   327	            dt = t_cur - t_next
   328	
   329	            model_inp = torch.cat([lq, z], dim=1)
   330	            model_t = t_cur.repeat(B)
   331	            model_venc_fea = venc_fea
   332	
   333	            if t_cur <= self.t_end and t_cur >= self.t_start:
   334	                inp_weak = torch.cat([lq_weak, z], dim=1)
   335	                model_inp = torch.cat([model_inp, inp_weak], dim=0)
   336	                model_t = model_t.repeat(2)
   337	
   338	                if venc_fea is not None:
   339	                    if isinstance(venc_fea, (list, tuple)):
   340	                        model_venc_fea = [torch.cat([v, w], dim=0) for v, w in zip(venc_fea, venc_fea_weak)]
   341	                    else:
   342	                        model_venc_fea = torch.cat([venc_fea, venc_fea_weak], dim=0)
   343	
   344	            d_cur = model(model_inp, model_t, z=model_venc_fea)
   345	
   346	            if t_cur <= self.t_end and t_cur >= self.t_start:
   347	                d_cur_cond, d_cur_weak = d_cur.chunk(2)
   348	                d_cur = d_cur_weak + self.cfg_scale * (d_cur_cond - d_cur_weak)
   349	
   350	            z = z - dt * d_cur
   351	
   352	        return z
   200	    # --- Full-image encode (done once) ---
   201	    with torch.no_grad():
   202	        lq_latent, latents_mean, latents_std = encode_dispatch(vae, lq_tensor, args, device)
   203	
   204	    _, lc, lh, lw = lq_latent.shape
   205	
   206	    # --- Pixel tile params -> latent tile params (aligned to patch_size) ---
   207	    lt_size = max((args.tile_size // AE_FACTOR // patch_size) * patch_size, patch_size)
   208	    lt_overlap = max(args.tile_overlap // AE_FACTOR, lt_size // 8)
   209	    lt_size = min(lt_size, min(lh, lw))
   210	    lt_overlap = min(lt_overlap, lt_size - 1)
   211	
   212	    # --- Fast path: no tiling needed ---
   213	    if lh <= lt_size and lw <= lt_size:
   214	        print(f"[Tiled Latent]: latent {lh}x{lw} fits in tile {lt_size}, no tiling needed.")
   215	        with torch.no_grad():
   216	            z_fea = get_venc_features(venc, lq_tensor, args) if venc is not None else None
   217	            sr_latent = vosr_model.sample_multistep_fm(
   218	                model, lq_latent, n_steps=args.infer_steps, venc_fea=z_fea
   219	            )
   220	            return decode_dispatch(vae, sr_latent, args, latents_mean, latents_std, light_decoder)
   221	
   222	    # --- Build tile grid & Gaussian weights ---
   223	    h_pos = _make_tile_grid(lh, lt_size, lt_overlap)
   224	    w_pos = _make_tile_grid(lw, lt_size, lt_overlap)
   225	    g_weight = _gaussian_weights(lt_size, lt_size, lc, device)
   226	    print(f"[Tiled Latent]: latent {lh}x{lw}, tile={lt_size}, overlap={lt_overlap}, "
   227	          f"grid={len(h_pos)}x{len(w_pos)}")
   228	
   229	    # --- Per-tile DINOv2 features (pre-computed once) ---
   230	    tile_venc = {}
   231	    if venc is not None:
   232	        with torch.no_grad():
   233	            for hi in h_pos:
   234	                for wi in w_pos:
   235	                    ph_s, pw_s = hi * AE_FACTOR, wi * AE_FACTOR
   236	                    ph_e = min((hi + lt_size) * AE_FACTOR, lq_tensor.shape[2])
   237	                    pw_e = min((wi + lt_size) * AE_FACTOR, lq_tensor.shape[3])
   238	                    lq_crop = lq_tensor[:, :, ph_s:ph_e, pw_s:pw_e]
   239	                    tile_venc[(hi, wi)] = get_venc_features(venc, lq_crop, args)
   240	
   241	    # --- CFG preparation on the full latent (done once) ---
   242	    weak_str = (args.weak_cond_strength_aelq_list[0] + args.weak_cond_strength_aelq_list[1]) / 2.
   243	    lq_weak_full = vosr_model.interpolate(
   244	        lq_latent, torch.zeros_like(lq_latent), weak_str, vosr_model.interp_type
   245	    )
   246	
   247	    # --- Full-latent noise (shared across tiles for consistency) ---
   248	    z = torch.randn_like(lq_latent)
   249	
   250	    # --- Flow matching loop with tiled DiT + CFG ---
   251	    n_steps = args.infer_steps
   252	    t_seq = torch.linspace(1., 0., n_steps + 1, device=device)
   253	    cfg_scale = vosr_model.cfg_scale
   254	    t_start, t_end = vosr_model.t_start, vosr_model.t_end
   255	
   256	    with torch.no_grad():
   257	        for step_i in range(n_steps):
   258	            t_cur, t_nxt = t_seq[step_i], t_seq[step_i + 1]
   259	            dt = t_cur - t_nxt
   260	            use_cfg = (t_cur >= t_start and t_cur <= t_end)
   261	
   262	            u_acc = torch.zeros_like(lq_latent)
   263	            w_acc = torch.zeros_like(lq_latent)
   264	
   265	            for hi in h_pos:
   266	                for wi in w_pos:
   267	                    he, we = hi + lt_size, wi + lt_size
   268	
   269	                    lq_tile = lq_latent[:, :, hi:he, wi:we]
   270	                    z_tile = z[:, :, hi:he, wi:we]
   271	                    z_fea_tile = tile_venc.get((hi, wi))
   272	
   273	                    inp_cond = torch.cat([lq_tile, z_tile], dim=1)
   274	
   275	                    if use_cfg:
   276	                        lq_weak_tile = lq_weak_full[:, :, hi:he, wi:we]
   277	                        inp_weak = torch.cat([lq_weak_tile, z_tile], dim=1)
   278	                        model_inp = torch.cat([inp_cond, inp_weak], dim=0)
   279	                        model_t = t_cur.expand(b).repeat(2)
   280	
   281	                        if z_fea_tile is not None:
   282	                            model_z = [torch.cat([v, torch.zeros_like(v)], dim=0)
   283	                                       for v in z_fea_tile]
   284	                        else:
   285	                            model_z = None
   286	
   287	                        d_out = model(model_inp, model_t, z=model_z)
   288	                        d_cond, d_weak = d_out.chunk(2)
   289	                        u_tile = d_weak + cfg_scale * (d_cond - d_weak)
   290	                    else:
   291	                        u_tile = model(inp_cond, t_cur.expand(b), z=z_fea_tile)
   292	
   293	                    u_acc[:, :, hi:he, wi:we] += u_tile * g_weight
   294	                    w_acc[:, :, hi:he, wi:we] += g_weight
   295	
   296	            z = z - dt * (u_acc / w_acc)
   297	
   298	    # --- Full-latent decode (done once) ---
   299	    with torch.no_grad():
   300	        return decode_dispatch(vae, z, args, latents_mean, latents_std, light_decoder)
   301	
   302	
   303	def main():
   304	    parser = argparse.ArgumentParser()
   305	    parser.add_argument('--checkpoint', '-c', type=str, required=True)
   306	    parser.add_argument('--input_image', '-i', type=str, required=True)
   307	    parser.add_argument('--output_dir', '-o', type=str, required=True)
   308	    parser.add_argument("--upscale", '-u', type=int, default=4)
   309	    parser.add_argument("--process_size", type=int, default=512)
   310	    parser.add_argument("--align_method", type=str, choices=['wavelet', 'adain', 'nofix'], default='wavelet')
   311	    parser.add_argument("--tile_size", type=int, default=0, help='Tile size for diffusion inference (0 to disable)')
   312	    parser.add_argument("--tile_overlap", type=int, default=4)
   313	    parser.add_argument('--vae_tile_size', type=int, default=None,
   314	                        help='VAE tile size in pixels for tiled encode/decode (default 0 = full-image VAE; '
   315	                             'the 4D-attention fix makes full VAE fit up to ~8K, so tiling is only for '
   316	                             'extreme sizes).')
   317	    parser.add_argument('--vae_tile_overlap', type=int, default=None,
   318	                        help='VAE tile overlap in pixels (default: follow --tile_overlap).')
   319	    parser.add_argument('--posterior_mode', action=argparse.BooleanOptionalAction, default=True,
   320	                        help='Deterministic VAE latent (latent_dist.mode()) instead of .sample() '
   321	                             '(needed for seam-free tiled encode).')
   322	    parser.add_argument('--infer_steps', type=int, default=25)
   323	    parser.add_argument('--cfg_scale', type=float, default=2.0)
   324	    parser.add_argument('--weak_cond_strength_aelq', type=float, default=0.10)
   325	    parser.add_argument('--seed', type=int, default=42)
   326	    parser.add_argument('--force_rerun', action='store_true')
   327	    parser.add_argument('--config', type=str, default='')
   328	
   329	    temp_args, _ = parser.parse_known_args()
   330	    args = load_config_with_cli(temp_args.checkpoint, parser)
   331	
   332	    if args.infer_steps is None:
   333	        args.infer_steps = 25
   334	    # vae_tile_size stays None (-> full-image VAE) by default; only explicit
   335	    # --vae_tile_size N enables tiled VAE for extreme (>~8K) inputs.
   336	
   337	    image_paths = list_lq_images(args.input_image)
   338	    if not image_paths:
   339	        print("No LQ images found. Exit.")
   340	        return
   341	
   342	    # Output goes directly into the user-specified -o folder (no tag sub-dir).
   343	    out_dir = args.output_dir
   344	
   345	    if (
   346	        not getattr(args, 'force_rerun', False)
   347	        and not os.environ.get('INFER_NO_SKIP', '').lower() in ('1', 'true', 'yes')
   348	        and all_expected_outputs_exist(image_paths, [out_dir])
   349	    ):
   350	        print(f"Skip: all {len(image_paths)} outputs already exist. Use --force_rerun to override.")
   351	        return
   352	
   353	    seed = args.seed
   354	    torch.manual_seed(seed)
   355	    torch.cuda.manual_seed_all(seed)
   356	    np.random.seed(seed)
   357	
   358	    device = "cuda" if torch.cuda.is_available() else "cpu"
   359	    accelerator = _inference_accelerator_stub()
   360	    print(f"Loading model from {args.checkpoint}...")
   361	
   362	    # 1. Load VAE
   363	    ae_path = getattr(args, 'ae_path', QWEN_AE_PATH if args.ae_type == 'qwen' else SD2_AE_PATH)
   364	    if args.ae_type == "qwen":
   365	        from models.qwenimage_vae2d import AutoencoderKLQwenImage2D
   366	        vae = AutoencoderKLQwenImage2D.from_pretrained(ae_path)
   367	    elif args.ae_type == "sd2":
   368	        from diffusers import AutoencoderKL
   369	        vae = AutoencoderKL.from_pretrained(ae_path, subfolder="vae")
   370	    vae.to(device).eval()
   371	
   372	    # 2. Load LightDecoder (sd2 only)
   373	    light_decoder = None
   374	    if args.ae_type == 'sd2':
   375	        print(f"Loading LightDecoder from {SD2_LWDECODER_PATH}...")
   376	        ckpt = torch.load(SD2_LWDECODER_PATH, map_location="cpu")
   377	        dec_config = ckpt["config"]
   378	        light_decoder = LightDecoder(
   379	            in_channels=dec_config["in_channels"],
   380	            out_channels=dec_config["out_channels"],
   381	            block_out_channels=tuple(dec_config["block_out_channels"]),
   382	            layers_per_block=dec_config["layers_per_block"],
   383	        )
   384	        light_decoder.load_state_dict(ckpt["model_state_dict"])
   385	        light_decoder.to(device).eval()
   386	
   387	    # 3. Load Vision Encoder (dinov2)
   388	    venc = load_dinov2(args, device)
   389	
   390	    # 4. Load DiT Model
   391	    base_channel = 4 if args.ae_type == 'sd2' else 16
   392	    model = LightningDiT(
   393	        input_size=args.resolution // 8,
   394	        patch_size=args.patch_size,
   395	        in_channels=2 * base_channel,
   396	        out_channels=base_channel,
   397	        hidden_size=args.dim,
   398	        depth=args.depth,
   399	        num_heads=args.num_heads,
   400	        mlp_ratio=args.mlp_ratio,
   401	        z_dims=args.enc_dim,
   402	        encdim_ratio=args.encdim_ratio,
   403	        auxiliary_time_cond=False,
   404	        use_qknorm=args.use_qknorm,
   405	        use_swiglu=args.use_swiglu,
   406	        use_rope=args.use_rope,
   407	        use_rmsnorm=args.use_rmsnorm,
   408	        wo_shift=args.wo_shift,
   409	        num_fused_layers=len(args.layer_dinov2b_list),
   410	    )
   411	
   412	    search_dirs = [
   413	        os.path.join(args.checkpoint, "clean_weights"),
   414	        os.path.join(args.checkpoint, "checkpoints"),
   415	        args.checkpoint,
   416	    ]
   417	    weight_path = None
   418	    for d in search_dirs:
   419	        for name in ("ema_model.safetensors", "model.safetensors"):
   420	            candidate = os.path.join(d, name)
   421	            if os.path.isfile(candidate):
   422	                weight_path = candidate
   423	                break
   424	        if weight_path:
   425	            break
   426	    if weight_path is None:
   427	        hits = glob.glob(os.path.join(args.checkpoint, "**/*.safetensors"), recursive=True)
   428	        if not hits:
   429	            raise FileNotFoundError(f"No .safetensors found under {args.checkpoint}")
   430	        weight_path = hits[0]
   431	
   432	    print(f"Loading weights from {weight_path}")
   433	    state_dict = load_file(weight_path) if weight_path.endswith(".safetensors") else torch.load(weight_path, map_location="cpu")
   434	    model.load_state_dict(state_dict, strict=False)
   435	    model.to(device).eval()
   436	    model.forward = model.forward_flexible
   437	
   438	    # 5. Initialize VOSR
   439	    vosr_model = VOSR(
   440	        time_dist=args.time_dist,
   441	        cfg_ratio=args.cfg_ratio,
   442	        cfg_scale=args.cfg_scale,
   443	        interp_type=args.interp_type,
   444	        accelerator=accelerator,
   445	        t_start=getattr(args, 't_start', 0.0),
   446	        t_end=getattr(args, 't_end', 1.0),
   447	        args=args,
   448	    )
   449	
   450	    # 6. Inference Loop
   451	    os.makedirs(out_dir, exist_ok=True)
   452	    args.output_dir = out_dir
   453	    to_tensor = transforms.ToTensor()
   454	    print(f"Processing {len(image_paths)} images...")
   455	
   456	    for idx, img_path in enumerate(tqdm(image_paths, file=sys.stderr)):
   457	        img_name = os.path.basename(img_path)
   458	        raw_img = Image.open(img_path).convert("RGB")
   459	        w, h = raw_img.size
   460	        target_w, target_h = w * args.upscale, h * args.upscale
   461	        if idx == 0:
   462	            print(f"Output size: {target_w}x{target_h}, input size: {w}x{h}")
   463	
   464	        input_img = raw_img.resize((target_w, target_h), Image.BICUBIC)
   465	        lq = to_tensor(input_img).unsqueeze(0).to(device) * 2.0 - 1.0
   466	
   467	        try:
   468	            if args.tile_size > 0:
   469	                sr_tensor = tiled_latent_inference(
   470	                    model, vosr_model, vae, venc, lq, args,
   471	                    device=device, light_decoder=light_decoder,
   472	                )
   473	            else:
   474	                with torch.no_grad():
   475	                    lq_latent, latents_mean, latents_std = encode_dispatch(vae, lq, args, device)
   476	                    z_fea = get_venc_features(venc, lq, args)
   477	                    sr_latent = vosr_model.sample_multistep_fm(
   478	                        model, lq_latent, n_steps=args.infer_steps, venc_fea=z_fea
   479	                    )
   480	                    sr_tensor = decode_dispatch(vae, sr_latent, args, latents_mean, latents_std, light_decoder)
   481	
   482	            sr_img = transforms.ToPILImage()(sr_tensor[0].cpu() * 0.5 + 0.5)
   483	            if args.align_method == 'adain':
   484	                sr_img = adain_color_fix(sr_img, input_img)
   485	            elif args.align_method == 'wavelet':
   486	                sr_img = wavelet_color_fix(sr_img, input_img)
   487	            sr_img.save(os.path.join(out_dir, os.path.splitext(img_name)[0] + '.png'))
   488	
   489	        except Exception as e:
   490	            print(f"Error processing {img_name}: {e}")
   491	            import traceback
   492	            traceback.print_exc()
   493	
   494	    gc.collect()
   495	    if torch.cuda.is_available():
   496	        torch.cuda.synchronize()
   497	        torch.cuda.empty_cache()
   498	    print("Done!")
   499	
   500	

exec
/bin/bash -lc 'for f in preset/ckpts/VOSR_0.5B_os/args.json preset/ckpts/VOSR_0.5B_ms/args.json configs/looped/*.yml; do if [ -f "$f" ]; then echo "===== $f ====="; sed -n '"'1,260p' \""'$f"; fi; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 11ms:
===== preset/ckpts/VOSR_0.5B_os/args.json =====
{
    "resolution": 512,
    "patch_size": 2,
    "mlp_ratio": 4,
    "use_qknorm": true,
    "use_swiglu": true,
    "use_rope": true,
    "use_rmsnorm": true,
    "wo_shift": false,
    "dim": 1024,
    "depth": 28,
    "num_heads": 16,
    "ae_type": "sd2",
    "ae_path": "preset/ckpts/stable-diffusion-2-1-base",
    "time_dist": ["uniform", 0, 1.0],
    "cfg_ratio": 0.1,
    "cfg_scale": 0.5,
    "dinov2_size": 448,
    "enc_type": "dinov2b",
    "enc_dim": 768,
    "layer_dinov2b_list": [8],
    "interp_type": "lin",
    "encdim_ratio": 3,
    "weak_cond_strength_aelq_list": [0.05, 0.25],
    "weak_cond_strength_aelq": 0.1,
    "cond_strength_aelq_list": [5, 1],
    "t_start": 0,
    "t_end": 1,
    "distill_type": "rcgm"
}
===== preset/ckpts/VOSR_0.5B_ms/args.json =====
{
    "resolution": 512,
    "patch_size": 2,
    "mlp_ratio": 4,
    "use_qknorm": true,
    "use_swiglu": true,
    "use_rope": true,
    "use_rmsnorm": true,
    "wo_shift": false,
    "dim": 1024,
    "depth": 28,
    "num_heads": 16,
    "ae_type": "sd2",
    "ae_path": "preset/ckpts/stable-diffusion-2-1-base",
    "time_dist": ["uniform", 0, 1.0],
    "cfg_ratio": 0.1,
    "cfg_scale": 2.0,
    "dinov2_size": 448,
    "enc_type": "dinov2b",
    "enc_dim": 768,
    "layer_dinov2b_list": [8],
    "interp_type": "lin",
    "encdim_ratio": 3,
    "weak_cond_strength_aelq_list": [0.05, 0.25],
    "cond_strength_aelq_list": [5, 1]
}
===== configs/looped/A_c1.yml =====
# Looped VOSR pilot, run A_c1: fine-tune VOSR_0.5B_os, loss set A, single-pass control.
# Generated from configs/train_yml/one_step/VOSR_0.5B.yml; only the keys below the marker and the
# dataset/steps/ckpt/ema/output keys differ.
train_dataset_config: configs/looped/satext_train_dataset.txt
suffix: ''

test_lq_dir: preset/datasets/RealSR/test_LR
test_gt_dir: preset/datasets/RealSR/test_HR
test_upscale: 4

infer_steps: 1
resolution: 512
train_batch_size: 16   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 4/card x accumulation 2 = 32. One card: --set train_batch_size=4 gradient_accumulation_steps=8 (micro-batch 8 OOMs in the decoder+LPIPS backward)
gradient_accumulation_steps: 2
dataloader_num_workers: 8

# Model configuration

patch_size: 2
mlp_ratio: 4
use_qknorm: True
use_swiglu: True
use_rope: True
use_rmsnorm: True
wo_shift: False

dim: 1024
depth: 28
num_heads: 16

use_8bit_adam: False


ae_type: sd2
ae_path: preset/ckpts/stable-diffusion-2-1-base
lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth


# Training configuration
learning_rate: 2.0e-5
max_train_steps: 5000
checkpointing_steps: 2500
inference_steps: 5000
adam_beta1: 0.9
adam_beta2: 0.95
adam_weight_decay: 1.0e-2
adam_epsilon: 1.0e-08
max_grad_norm: 1.0
lr_scheduler: constant_with_warmup 
lr_warmup_steps: 0
lr_num_cycles: 1

use_ema: True
mixed_precision: bf16
tracker_project_name: vosr
seed: 42
ema_decay: 0.999

time_dist: ['uniform', 0, 1.0]



cfg_ratio: 0.1
cfg_scale: 0.5

teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors



weak_cond_strength_aelq: 0.1
weak_cond_strength_aelq_list: [0.05, 0.25]



cond_strength_aelq_list: [5, 1]


dinov2_size: 448
enc_type: dinov2b
enc_dim: 768
layer_dinov2b_list: [8] # [2,5,8,11]

interp_type: lin

u_weight: 1.0
a: 1.0
b: 1.0

use_pos: False
train_steps: 2
encdim_ratio: 3
t_start: 0
t_end: 1
resume_ckpt: ~
pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
distill_type: rcgm # shortcut, rcgm

# logging
logging_dir: logs
output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1
report_to: none




dataset_type: txt
shuffle_buffer: 2000

# ---- Looped VOSR keys ----
loss_set: A
loop: false
loop_max_depth: 4
lambda_recon: 0.5
inloop_eval: false
step_log: step_log.jsonl
save_full_state: true
strict_init: true
===== configs/looped/A_loop.yml =====
# Looped VOSR pilot, run A_loop: fine-tune VOSR_0.5B_os, loss set A, looped (n_loops ~ U{1..4} per step).
# Generated from configs/train_yml/one_step/VOSR_0.5B.yml; only the keys below the marker and the
# dataset/steps/ckpt/ema/output keys differ.
train_dataset_config: configs/looped/satext_train_dataset.txt
suffix: ''

test_lq_dir: preset/datasets/RealSR/test_LR
test_gt_dir: preset/datasets/RealSR/test_HR
test_upscale: 4

infer_steps: 1
resolution: 512
train_batch_size: 16   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 4/card x accumulation 2 = 32. One card: --set train_batch_size=4 gradient_accumulation_steps=8 (micro-batch 8 OOMs in the decoder+LPIPS backward)
gradient_accumulation_steps: 2
dataloader_num_workers: 8

# Model configuration

patch_size: 2
mlp_ratio: 4
use_qknorm: True
use_swiglu: True
use_rope: True
use_rmsnorm: True
wo_shift: False

dim: 1024
depth: 28
num_heads: 16

use_8bit_adam: False


ae_type: sd2
ae_path: preset/ckpts/stable-diffusion-2-1-base
lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth


# Training configuration
learning_rate: 2.0e-5
max_train_steps: 5000
checkpointing_steps: 2500
inference_steps: 5000
adam_beta1: 0.9
adam_beta2: 0.95
adam_weight_decay: 1.0e-2
adam_epsilon: 1.0e-08
max_grad_norm: 1.0
lr_scheduler: constant_with_warmup 
lr_warmup_steps: 0
lr_num_cycles: 1

use_ema: True
mixed_precision: bf16
tracker_project_name: vosr
seed: 42
ema_decay: 0.999

time_dist: ['uniform', 0, 1.0]



cfg_ratio: 0.1
cfg_scale: 0.5

teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors



weak_cond_strength_aelq: 0.1
weak_cond_strength_aelq_list: [0.05, 0.25]



cond_strength_aelq_list: [5, 1]


dinov2_size: 448
enc_type: dinov2b
enc_dim: 768
layer_dinov2b_list: [8] # [2,5,8,11]

interp_type: lin

u_weight: 1.0
a: 1.0
b: 1.0

use_pos: False
train_steps: 2
encdim_ratio: 3
t_start: 0
t_end: 1
resume_ckpt: ~
pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
distill_type: rcgm # shortcut, rcgm

# logging
logging_dir: logs
output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop
report_to: none




dataset_type: txt
shuffle_buffer: 2000

# ---- Looped VOSR keys ----
loss_set: A
loop: true
loop_max_depth: 4
lambda_recon: 0.5
inloop_eval: false
step_log: step_log.jsonl
save_full_state: true
strict_init: true
===== configs/looped/A_loop_rms.yml =====
# Looped VOSR pilot, run A_loop_rms: fine-tune VOSR_0.5B_os, loss set A, looped (n_loops ~ U{1..4} per step), fed-back state RMS-normalised (plan 5.2).
# Generated from configs/train_yml/one_step/VOSR_0.5B.yml; only the keys below the marker and the
# dataset/steps/ckpt/ema/output keys differ.
train_dataset_config: configs/looped/satext_train_dataset.txt
suffix: ''

test_lq_dir: preset/datasets/RealSR/test_LR
test_gt_dir: preset/datasets/RealSR/test_HR
test_upscale: 4

infer_steps: 1
resolution: 512
train_batch_size: 16   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 4/card x accumulation 2 = 32. One card: --set train_batch_size=4 gradient_accumulation_steps=8 (micro-batch 8 OOMs in the decoder+LPIPS backward)
gradient_accumulation_steps: 2
dataloader_num_workers: 8

# Model configuration

patch_size: 2
mlp_ratio: 4
use_qknorm: True
use_swiglu: True
use_rope: True
use_rmsnorm: True
wo_shift: False

dim: 1024
depth: 28
num_heads: 16

use_8bit_adam: False


ae_type: sd2
ae_path: preset/ckpts/stable-diffusion-2-1-base
lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth


# Training configuration
learning_rate: 2.0e-5
max_train_steps: 5000
checkpointing_steps: 2500
inference_steps: 5000
adam_beta1: 0.9
adam_beta2: 0.95
adam_weight_decay: 1.0e-2
adam_epsilon: 1.0e-08
max_grad_norm: 1.0
lr_scheduler: constant_with_warmup 
lr_warmup_steps: 0
lr_num_cycles: 1

use_ema: True
mixed_precision: bf16
tracker_project_name: vosr
seed: 42
ema_decay: 0.999

time_dist: ['uniform', 0, 1.0]



cfg_ratio: 0.1
cfg_scale: 0.5

teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors



weak_cond_strength_aelq: 0.1
weak_cond_strength_aelq_list: [0.05, 0.25]



cond_strength_aelq_list: [5, 1]


dinov2_size: 448
enc_type: dinov2b
enc_dim: 768
layer_dinov2b_list: [8] # [2,5,8,11]

interp_type: lin

u_weight: 1.0
a: 1.0
b: 1.0

use_pos: False
train_steps: 2
encdim_ratio: 3
t_start: 0
t_end: 1
resume_ckpt: ~
pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
distill_type: rcgm # shortcut, rcgm

# logging
logging_dir: logs
output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms
report_to: none




dataset_type: txt
shuffle_buffer: 2000

# ---- Looped VOSR keys ----
loss_set: A
loop: true
loop_max_depth: 4
loop_state_norm: rms
lambda_recon: 0.5
inloop_eval: false
step_log: step_log.jsonl
save_full_state: true
strict_init: true
===== configs/looped/B_c1.yml =====
# Looped VOSR pilot, run B_c1: fine-tune VOSR_0.5B_os, loss set B, single-pass control.
# Generated from configs/train_yml/one_step/VOSR_0.5B.yml; only the keys below the marker and the
# dataset/steps/ckpt/ema/output keys differ.
train_dataset_config: configs/looped/satext_train_dataset.txt
suffix: ''

test_lq_dir: preset/datasets/RealSR/test_LR
test_gt_dir: preset/datasets/RealSR/test_HR
test_upscale: 4

infer_steps: 1
resolution: 512
train_batch_size: 32   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 8/card, accumulation 1. One card: --set train_batch_size=8 gradient_accumulation_steps=4
gradient_accumulation_steps: 1
dataloader_num_workers: 8

# Model configuration

patch_size: 2
mlp_ratio: 4
use_qknorm: True
use_swiglu: True
use_rope: True
use_rmsnorm: True
wo_shift: False

dim: 1024
depth: 28
num_heads: 16

use_8bit_adam: False


ae_type: sd2
ae_path: preset/ckpts/stable-diffusion-2-1-base
lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth


# Training configuration
learning_rate: 2.0e-5
max_train_steps: 5000
checkpointing_steps: 2500
inference_steps: 5000
adam_beta1: 0.9
adam_beta2: 0.95
adam_weight_decay: 1.0e-2
adam_epsilon: 1.0e-08
max_grad_norm: 1.0
lr_scheduler: constant_with_warmup 
lr_warmup_steps: 0
lr_num_cycles: 1

use_ema: True
mixed_precision: bf16
tracker_project_name: vosr
seed: 42
ema_decay: 0.999

time_dist: ['uniform', 0, 1.0]



cfg_ratio: 0.1
cfg_scale: 0.5

teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors



weak_cond_strength_aelq: 0.1
weak_cond_strength_aelq_list: [0.05, 0.25]



cond_strength_aelq_list: [5, 1]


dinov2_size: 448
enc_type: dinov2b
enc_dim: 768
layer_dinov2b_list: [8] # [2,5,8,11]

interp_type: lin

u_weight: 1.0
a: 1.0
b: 1.0

use_pos: False
train_steps: 2
encdim_ratio: 3
t_start: 0
t_end: 1
resume_ckpt: ~
pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
distill_type: rcgm # shortcut, rcgm

# logging
logging_dir: logs
output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/B_c1
report_to: none




dataset_type: txt
shuffle_buffer: 2000

# ---- Looped VOSR keys ----
loss_set: B
loop: false
loop_max_depth: 4
lambda_recon: 0.5
inloop_eval: false
step_log: step_log.jsonl
save_full_state: true
strict_init: true
===== configs/looped/B_loop.yml =====
# Looped VOSR pilot, run B_loop: fine-tune VOSR_0.5B_os, loss set B, looped (n_loops ~ U{1..4} per step).
# Generated from configs/train_yml/one_step/VOSR_0.5B.yml; only the keys below the marker and the
# dataset/steps/ckpt/ema/output keys differ.
train_dataset_config: configs/looped/satext_train_dataset.txt
suffix: ''

test_lq_dir: preset/datasets/RealSR/test_LR
test_gt_dir: preset/datasets/RealSR/test_HR
test_upscale: 4

infer_steps: 1
resolution: 512
train_batch_size: 32   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 8/card, accumulation 1. One card: --set train_batch_size=8 gradient_accumulation_steps=4
gradient_accumulation_steps: 1
dataloader_num_workers: 8

# Model configuration

patch_size: 2
mlp_ratio: 4
use_qknorm: True
use_swiglu: True
use_rope: True
use_rmsnorm: True
wo_shift: False

dim: 1024
depth: 28
num_heads: 16

use_8bit_adam: False


ae_type: sd2
ae_path: preset/ckpts/stable-diffusion-2-1-base
lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth


# Training configuration
learning_rate: 2.0e-5
max_train_steps: 5000
checkpointing_steps: 2500
inference_steps: 5000
adam_beta1: 0.9
adam_beta2: 0.95
adam_weight_decay: 1.0e-2
adam_epsilon: 1.0e-08
max_grad_norm: 1.0
lr_scheduler: constant_with_warmup 
lr_warmup_steps: 0
lr_num_cycles: 1

use_ema: True
mixed_precision: bf16
tracker_project_name: vosr
seed: 42
ema_decay: 0.999

time_dist: ['uniform', 0, 1.0]



cfg_ratio: 0.1
cfg_scale: 0.5

teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors



weak_cond_strength_aelq: 0.1
weak_cond_strength_aelq_list: [0.05, 0.25]



cond_strength_aelq_list: [5, 1]


dinov2_size: 448
enc_type: dinov2b
enc_dim: 768
layer_dinov2b_list: [8] # [2,5,8,11]

interp_type: lin

u_weight: 1.0
a: 1.0
b: 1.0

use_pos: False
train_steps: 2
encdim_ratio: 3
t_start: 0
t_end: 1
resume_ckpt: ~
pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
distill_type: rcgm # shortcut, rcgm

# logging
logging_dir: logs
output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/B_loop
report_to: none




dataset_type: txt
shuffle_buffer: 2000

# ---- Looped VOSR keys ----
loss_set: B
loop: true
loop_max_depth: 4
lambda_recon: 0.5
inloop_eval: false
step_log: step_log.jsonl
save_full_state: true
strict_init: true
===== configs/looped/C_c1.yml =====
# Looped VOSR pilot, run C_c1: fine-tune VOSR_0.5B_os, loss set C, single-pass control.
# Generated from configs/train_yml/one_step/VOSR_0.5B.yml; only the keys below the marker and the
# dataset/steps/ckpt/ema/output keys differ.
train_dataset_config: configs/looped/satext_train_dataset.txt
suffix: ''

test_lq_dir: preset/datasets/RealSR/test_LR
test_gt_dir: preset/datasets/RealSR/test_HR
test_upscale: 4

infer_steps: 1
resolution: 512
train_batch_size: 8   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 2/card x accumulation 4 = 32. One card: --set train_batch_size=2 gradient_accumulation_steps=16 (micro-batch 2 peaks at 34.9 GB; 4 does not fit)
gradient_accumulation_steps: 4
dataloader_num_workers: 8

# Model configuration

patch_size: 2
mlp_ratio: 4
use_qknorm: True
use_swiglu: True
use_rope: True
use_rmsnorm: True
wo_shift: False

dim: 1024
depth: 28
num_heads: 16

use_8bit_adam: False


ae_type: sd2
ae_path: preset/ckpts/stable-diffusion-2-1-base
lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth


# Training configuration
learning_rate: 2.0e-5
max_train_steps: 5000
checkpointing_steps: 2500
inference_steps: 5000
adam_beta1: 0.9
adam_beta2: 0.95
adam_weight_decay: 1.0e-2
adam_epsilon: 1.0e-08
max_grad_norm: 1.0
lr_scheduler: constant_with_warmup 
lr_warmup_steps: 0
lr_num_cycles: 1

use_ema: True
mixed_precision: bf16
tracker_project_name: vosr
seed: 42
ema_decay: 0.999

time_dist: ['uniform', 0, 1.0]



cfg_ratio: 0.1
cfg_scale: 0.5

teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors



weak_cond_strength_aelq: 0.1
weak_cond_strength_aelq_list: [0.05, 0.25]



cond_strength_aelq_list: [5, 1]


dinov2_size: 448
enc_type: dinov2b
enc_dim: 768
layer_dinov2b_list: [8] # [2,5,8,11]

interp_type: lin

u_weight: 1.0
a: 1.0
b: 1.0

use_pos: False
train_steps: 2
encdim_ratio: 3
t_start: 0
t_end: 1
resume_ckpt: ~
pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
distill_type: rcgm # shortcut, rcgm

# logging
logging_dir: logs
output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/C_c1
report_to: none




dataset_type: txt
shuffle_buffer: 2000

# ---- Looped VOSR keys ----
loss_set: C
loop: false
loop_max_depth: 4
lambda_recon: 0.5
inloop_eval: false
step_log: step_log.jsonl
save_full_state: true
strict_init: true
===== configs/looped/C_loop.yml =====
# Looped VOSR pilot, run C_loop: fine-tune VOSR_0.5B_os, loss set C, looped (n_loops ~ U{1..4} per step).
# Generated from configs/train_yml/one_step/VOSR_0.5B.yml; only the keys below the marker and the
# dataset/steps/ckpt/ema/output keys differ.
train_dataset_config: configs/looped/satext_train_dataset.txt
suffix: ''

test_lq_dir: preset/datasets/RealSR/test_LR
test_gt_dir: preset/datasets/RealSR/test_HR
test_upscale: 4

infer_steps: 1
resolution: 512
train_batch_size: 8   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 2/card x accumulation 4 = 32. One card: --set train_batch_size=2 gradient_accumulation_steps=16 (micro-batch 2 peaks at 34.9 GB; 4 does not fit)
gradient_accumulation_steps: 4
dataloader_num_workers: 8

# Model configuration

patch_size: 2
mlp_ratio: 4
use_qknorm: True
use_swiglu: True
use_rope: True
use_rmsnorm: True
wo_shift: False

dim: 1024
depth: 28
num_heads: 16

use_8bit_adam: False


ae_type: sd2
ae_path: preset/ckpts/stable-diffusion-2-1-base
lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth


# Training configuration
learning_rate: 2.0e-5
max_train_steps: 5000
checkpointing_steps: 2500
inference_steps: 5000
adam_beta1: 0.9
adam_beta2: 0.95
adam_weight_decay: 1.0e-2
adam_epsilon: 1.0e-08
max_grad_norm: 1.0
lr_scheduler: constant_with_warmup 
lr_warmup_steps: 0
lr_num_cycles: 1

use_ema: True
mixed_precision: bf16
tracker_project_name: vosr
seed: 42
ema_decay: 0.999

time_dist: ['uniform', 0, 1.0]



cfg_ratio: 0.1
cfg_scale: 0.5

teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors



weak_cond_strength_aelq: 0.1
weak_cond_strength_aelq_list: [0.05, 0.25]



cond_strength_aelq_list: [5, 1]


dinov2_size: 448
enc_type: dinov2b
enc_dim: 768
layer_dinov2b_list: [8] # [2,5,8,11]

interp_type: lin

u_weight: 1.0
a: 1.0
b: 1.0

use_pos: False
train_steps: 2
encdim_ratio: 3
t_start: 0
t_end: 1
resume_ckpt: ~
pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
distill_type: rcgm # shortcut, rcgm

# logging
logging_dir: logs
output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/C_loop
report_to: none




dataset_type: txt
shuffle_buffer: 2000

# ---- Looped VOSR keys ----
loss_set: C
loop: true
loop_max_depth: 4
lambda_recon: 0.5
inloop_eval: false
step_log: step_log.jsonl
save_full_state: true
strict_init: true

exec
/bin/bash -lc "python - <<'PY'
from looped_eval.data import DATASETS, dataset_pairs
from PIL import Image
for name in DATASETS:
    try:
        pairs, scale=dataset_pairs(name)
        shapes=[]
        for _,l,h in pairs:
            with Image.open(l) as a, Image.open(h) as b:
                shapes.append((a.size,b.size))
        print(name,len(pairs),scale, sorted(set(shapes))[:10], 'shape_count',len(set(shapes)), pairs[:2], pairs[-1:])
    except Exception as e:
        print(name, type(e).__name__, e)
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 954ms:
satext_lv1 1000 4 [((128, 128), (512, 512))] shape_count 1 [('sa_827563_crop_0', '/mnt/nvme1n1/unit_dataset/satext_test_level_deg/lv1/sa_827563_crop_0.jpg', '/mnt/nvme1n1/unit_dataset/satext/test/sa_827563_crop_0.jpg'), ('sa_827622_crop_0', '/mnt/nvme1n1/unit_dataset/satext_test_level_deg/lv1/sa_827622_crop_0.jpg', '/mnt/nvme1n1/unit_dataset/satext/test/sa_827622_crop_0.jpg')] [('sa_999856_crop_1', '/mnt/nvme1n1/unit_dataset/satext_test_level_deg/lv1/sa_999856_crop_1.jpg', '/mnt/nvme1n1/unit_dataset/satext/test/sa_999856_crop_1.jpg')]
satext_lv2 1000 4 [((128, 128), (512, 512))] shape_count 1 [('sa_827563_crop_0', '/mnt/nvme1n1/unit_dataset/satext_test_level_deg/lv2/sa_827563_crop_0.jpg', '/mnt/nvme1n1/unit_dataset/satext/test/sa_827563_crop_0.jpg'), ('sa_827622_crop_0', '/mnt/nvme1n1/unit_dataset/satext_test_level_deg/lv2/sa_827622_crop_0.jpg', '/mnt/nvme1n1/unit_dataset/satext/test/sa_827622_crop_0.jpg')] [('sa_999856_crop_1', '/mnt/nvme1n1/unit_dataset/satext_test_level_deg/lv2/sa_999856_crop_1.jpg', '/mnt/nvme1n1/unit_dataset/satext/test/sa_999856_crop_1.jpg')]
satext_lv3 1000 4 [((128, 128), (512, 512))] shape_count 1 [('sa_827563_crop_0', '/mnt/nvme1n1/unit_dataset/satext_test_level_deg/lv3/sa_827563_crop_0.jpg', '/mnt/nvme1n1/unit_dataset/satext/test/sa_827563_crop_0.jpg'), ('sa_827622_crop_0', '/mnt/nvme1n1/unit_dataset/satext_test_level_deg/lv3/sa_827622_crop_0.jpg', '/mnt/nvme1n1/unit_dataset/satext/test/sa_827622_crop_0.jpg')] [('sa_999856_crop_1', '/mnt/nvme1n1/unit_dataset/satext_test_level_deg/lv3/sa_999856_crop_1.jpg', '/mnt/nvme1n1/unit_dataset/satext/test/sa_999856_crop_1.jpg')]
realtext 847 4 [((128, 128), (512, 512))] shape_count 1 [('Canon_001_HR_crop_1', '/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_001_HR_crop_1.jpg', '/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_001_HR_crop_1.jpg'), ('Canon_013_HR_crop_2', '/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_013_HR_crop_2.jpg', '/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_013_HR_crop_2.jpg')] [('sony_85_x4_26_crop_0', '/mnt/nvme1n1/unit_dataset/real_text/LQ/sony_85_x4_26_crop_0.jpg', '/mnt/nvme1n1/unit_dataset/real_text/HQ/sony_85_x4_26_crop_0.jpg')]
realsr 100 4 [((128, 128), (512, 512))] shape_count 1 [('Canon_001_LR4', '/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_LR/Canon_001_LR4.png', '/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR/Canon_001_LR4.png'), ('Canon_002_LR4', '/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_LR/Canon_002_LR4.png', '/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR/Canon_002_LR4.png')] [('Nikon_050_LR4', '/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_LR/Nikon_050_LR4.png', '/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR/Nikon_050_LR4.png')]
screensr 130 1 [((512, 512), (512, 512))] shape_count 1 [('001', '/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/LR_512/001.png', '/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512/001.png'), ('002', '/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/LR_512/002.png', '/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512/002.png')] [('130', '/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/LR_512/130.png', '/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512/130.png')]

exec
/bin/bash -lc 'CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider tests/test_eval_core.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 96ms:
Traceback (most recent call last):
  File "<frozen runpy>", line 198, in _run_module_as_main
  File "<frozen runpy>", line 88, in _run_code
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pytest/__main__.py", line 9, in <module>
    raise SystemExit(pytest.console_main())
                     ~~~~~~~~~~~~~~~~~~~^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/config/__init__.py", line 201, in console_main
    code = main()
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/config/__init__.py", line 156, in main
    config = _prepareconfig(args, plugins)
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/config/__init__.py", line 341, in _prepareconfig
    config = pluginmanager.hook.pytest_cmdline_parse(
        pluginmanager=pluginmanager, args=args
    )
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_hooks.py", line 513, in __call__
    return self._hookexec(self.name, self._hookimpls.copy(), kwargs, firstresult)
           ~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_manager.py", line 120, in _hookexec
    return self._inner_hookexec(hook_name, methods, kwargs, firstresult)
           ~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_callers.py", line 139, in _multicall
    raise exception.with_traceback(exception.__traceback__)
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_callers.py", line 122, in _multicall
    teardown.throw(exception)  # type: ignore[union-attr]
    ~~~~~~~~~~~~~~^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/helpconfig.py", line 105, in pytest_cmdline_parse
    config = yield
             ^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_callers.py", line 103, in _multicall
    res = hook_impl.function(*args)
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/config/__init__.py", line 1140, in pytest_cmdline_parse
    self.parse(args)
    ~~~~~~~~~~^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/config/__init__.py", line 1494, in parse
    self._preparse(args, addopts=addopts)
    ~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/config/__init__.py", line 1398, in _preparse
    self.hook.pytest_load_initial_conftests(
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^
        early_config=self, args=args, parser=self._parser
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    )
    ^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_hooks.py", line 513, in __call__
    return self._hookexec(self.name, self._hookimpls.copy(), kwargs, firstresult)
           ~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_manager.py", line 120, in _hookexec
    return self._inner_hookexec(hook_name, methods, kwargs, firstresult)
           ~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_callers.py", line 139, in _multicall
    raise exception.with_traceback(exception.__traceback__)
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_callers.py", line 122, in _multicall
    teardown.throw(exception)  # type: ignore[union-attr]
    ~~~~~~~~~~~~~~^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/warnings.py", line 151, in pytest_load_initial_conftests
    return (yield)
            ^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_callers.py", line 98, in _multicall
    next(function_gen)  # first yield
    ~~~~^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/capture.py", line 151, in pytest_load_initial_conftests
    capman.start_global_capturing()
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/capture.py", line 753, in start_global_capturing
    self._global_capturing = _get_multicapture(self._method)
                             ~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/capture.py", line 694, in _get_multicapture
    return MultiCapture(in_=FDCapture(0), out=FDCapture(1), err=FDCapture(2))
                                              ~~~~~~~~~^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/capture.py", line 473, in __init__
    TemporaryFile(buffering=0),
    ~~~~~~~~~~~~~^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/tempfile.py", line 631, in TemporaryFile
    prefix, suffix, dir, output_type = _sanitize_params(prefix, suffix, dir)
                                       ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/tempfile.py", line 126, in _sanitize_params
    dir = gettempdir()
  File "/home/cvlab20/anaconda3/lib/python3.13/tempfile.py", line 315, in gettempdir
    return _os.fsdecode(_gettempdir())
                        ~~~~~~~~~~~^^
  File "/home/cvlab20/anaconda3/lib/python3.13/tempfile.py", line 308, in _gettempdir
    tempdir = _get_default_tempdir()
  File "/home/cvlab20/anaconda3/lib/python3.13/tempfile.py", line 223, in _get_default_tempdir
    raise FileNotFoundError(_errno.ENOENT,
                            "No usable temporary directory found in %s" %
                            dirlist)
FileNotFoundError: [Errno 2] No usable temporary directory found in ['/tmp', '/var/tmp', '/usr/tmp', '/mnt/sde/hyunbin/LoopedVOSR/VOSR']

exec
/bin/bash -lc 'CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider tests/test_eval_core.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 2 in 5925ms:

==================================== ERRORS ====================================
___________________ ERROR collecting tests/test_eval_core.py ___________________
ImportError while importing test module '/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_eval_core.py'.
Hint: make sure your test modules/packages have valid Python names.
Traceback:
/home/cvlab20/anaconda3/lib/python3.13/importlib/__init__.py:88: in import_module
    return _bootstrap._gcd_import(name[level:], package, level)
tests/test_eval_core.py:21: in <module>
    from looped_eval import pipeline as P  # noqa: E402
looped_eval/pipeline.py:30: in <module>
    import inference_vosr_onestep as ref  # noqa: E402  (released helpers; sets a cwd-relative hub dir)
inference_vosr_onestep.py:23: in <module>
    from models.lightningdit import LightningDiT
models/lightningdit.py:24: in <module>
    from .rmsnorm import RMSNorm
models/rmsnorm.py:8: in <module>
    import fairscale.nn.model_parallel.initialize as fs_init
E   ModuleNotFoundError: No module named 'fairscale'
=============================== warnings summary ===============================
../../../../../home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63
  /home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
    import pynvml  # type: ignore[import]

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
=========================== short test summary info ============================
ERROR tests/test_eval_core.py
!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
1 warning, 1 error in 4.48s

exec
/bin/bash -lc "which python; python --version; ls -1 /home/cvlab20/anaconda3/envs 2>/dev/null | sed -n '1,80p'; find /home/cvlab20/anaconda3/envs -maxdepth 3 -type d -name fairscale 2>/dev/null | sed -n '1,40p'; find /mnt/sdf/hyunbin/LoopedVOSR/eval -maxdepth 4 -type f \\( -name '*.summary.json' -o -name '*.json' \\) -print | sort | sed -n '1,160p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 40ms:
/home/cvlab20/anaconda3/bin/python
Python 3.13.5
4dgt_eb
NEF
TESTR_tair
VideoReward
abcnet_tair
ai504
anyflow_sf
c4g_eb
cl_BCI
cl_easi3r
cl_multinerf
cl_mvinpainter
cl_restormer
cl_spotless
cl_vgtw
cotracker3
cvr-eval
cvr-gen
da3
depthcues
desplat
dynpose_v2d
etc
fmri_py311
gam-libero
gard-dfrecon
gaussian_splatting
gr00t_n17
hb_ar
je_cosmos
je_leisaac
kubric
lagernvs
lagernvs_eb
mgld-vsr
movies_eb
mvgenmaster_yeji
mvr
neoverse_eb
nopo4d_eb
pho_cosmos
pho_dit4sr
pho_fmri_eeg
pho_mvr
pho_robocasa
pho_tair
pho_unit
rae
re10k
reflex
robocasa_bench
robotwin_bench
robust_vggt
self_forcing
som
sonjooho
synth_distractor_bproc
trackcraft3r
vbench
vggt
vggt4d
vggt_yeji
vggt_yeji_facescape
videophy
vidqual
waft
/mnt/sdf/hyunbin/LoopedVOSR/eval/A_c1_s500_raw/satext_lv2/seed0_steps1_loops1_adain_first300.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/A_loop_rms_s500_raw/satext_lv2/seed0_steps1_loops1_adain_first300.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/A_loop_s1000_raw/satext_lv2/seed0_steps1_loops1_adain_first300.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/A_loop_s1000_raw/satext_lv2/seed0_steps1_loops2_adain_first300.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/A_loop_s1000_raw/satext_lv2/seed0_steps1_loops4_adain_first300.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/A_loop_s500_raw/satext_lv2/seed0_steps1_loops1_adain_first300.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/A_loop_s500_raw/satext_lv2/seed0_steps1_loops2_adain_first300.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/A_loop_s500_raw/satext_lv2/seed0_steps1_loops4_adain_first300.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/C0_released/satext_lv2/seed0_steps1_loops1_adain_first300.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/VOSR_0.5B_os_ema/realsr/seed0_steps1_loops1_adain.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/VOSR_0.5B_os_ema/realsr/seed0_steps1_loops1_nofix.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/VOSR_0.5B_os_ema/realsr/seed0_steps1_loops1_wavelet.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/VOSR_0.5B_os_ema/realsr/seed0_steps2_loops1_adain.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/VOSR_0.5B_os_ema/realsr/seed0_steps2_loops1_nofix.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/VOSR_0.5B_os_ema/realsr/seed0_steps2_loops1_wavelet.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/VOSR_0.5B_os_ema/realsr/seed0_steps4_loops1_adain.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/VOSR_0.5B_os_ema/realsr/seed0_steps4_loops1_nofix.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/VOSR_0.5B_os_ema/realsr/seed0_steps4_loops1_wavelet.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/VOSR_0.5B_os_ema/satext_lv1/seed0_steps1_loops1_adain.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/VOSR_0.5B_os_ema/satext_lv1/seed0_steps1_loops1_wavelet.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/VOSR_0.5B_os_ema/screensr/seed0_steps1_loops1_adain.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/VOSR_0.5B_os_ema/screensr/seed0_steps1_loops1_nofix.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/VOSR_0.5B_os_ema/screensr/seed0_steps1_loops1_wavelet.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/VOSR_0.5B_os_ema/screensr/seed0_steps2_loops1_adain.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/VOSR_0.5B_os_ema/screensr/seed0_steps2_loops1_nofix.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/VOSR_0.5B_os_ema/screensr/seed0_steps2_loops1_wavelet.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/VOSR_0.5B_os_ema/screensr/seed0_steps4_loops1_adain.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/VOSR_0.5B_os_ema/screensr/seed0_steps4_loops1_nofix.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/VOSR_0.5B_os_ema/screensr/seed0_steps4_loops1_wavelet.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/assert_equivalence.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/block_probe.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/repeat_skip.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/repro_variants.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/teacher_gap.json

exec
/bin/bash -lc 'for f in /mnt/sdf/hyunbin/LoopedVOSR/eval/VOSR_0.5B_os_ema/realsr/seed0_steps1_loops1_adain.summary.json /mnt/sdf/hyunbin/LoopedVOSR/eval/A_loop_s1000_raw/satext_lv2/seed0_steps1_loops4_adain_first300.summary.json /mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/*.json; do echo "===== $f ====="; sed -n '"'1,240p' \""'$f"; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
===== /mnt/sdf/hyunbin/LoopedVOSR/eval/VOSR_0.5B_os_ema/realsr/seed0_steps1_loops1_adain.summary.json =====
{
 "tag": "VOSR_0.5B_os_ema",
 "dataset": "realsr",
 "seed": 0,
 "n_steps": 1,
 "n_loops": 1,
 "color_fix": "adain",
 "n_images": 100,
 "limit": null,
 "weights": "/mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors",
 "shared_sampler": true,
 "metrics": {
  "psnr_rgb": 23.720349349975585,
  "psnr_y": 25.23376899719238,
  "psnr_yiq": 23.911852416992186,
  "ssim_rgb": 0.6829010491513725,
  "ssim_y": 0.7196480801524348,
  "ssim_yiq": 0.6937957835384898,
  "lpips": 0.28454847894608976,
  "dists": 0.2088233494758606,
  "musiq": 69.77715866088867,
  "niqe": 5.274249667591551,
  "maniqa": 0.4908434167504311
 },
 "sec_per_image": 0.5879003691393883,
 "sec_per_image_excl_first_batch": 0.5723745445012236,
 "peak_gpu_mem_gb": 8.257791519165039,
 "resident_gpu_mem_gb_before_unit": 3.201432704925537,
 "timing_scope": "LQ load + resize + VAE encode + DINOv2 + sampling + decode + quantise; excludes colour fix and metrics; peak memory includes resident metric nets",
 "batch_size": 8,
 "noise": "Per-image sampling noise, independent of model, loop count, step count, batch size and order.\n\nFormula: noise for image `index` (position in the stem-sorted pair list) under `seed` is\n    g = torch.Generator('cpu').manual_seed(seed * 1_000_000 + index)\n    torch.randn(shape, generator=g, dtype=torch.float32)\nwith shape = latent shape of one image, (4, H/8, W/8) = (4, 64, 64) for 512x512 output.\nIt is drawn on the CPU and moved to the device afterwards.",
 "torch": "2.5.1+cu121"
}===== /mnt/sdf/hyunbin/LoopedVOSR/eval/A_loop_s1000_raw/satext_lv2/seed0_steps1_loops4_adain_first300.summary.json =====
{
 "tag": "A_loop_s1000_raw",
 "dataset": "satext_lv2",
 "seed": 0,
 "n_steps": 1,
 "n_loops": 4,
 "color_fix": "adain",
 "n_images": 300,
 "limit": 300,
 "weights": "/mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/checkpoints/checkpoint-00001000/clean_weights/model.safetensors",
 "model_loop_kwargs": {
  "loop_fuse": true
 },
 "shared_sampler": true,
 "metrics": {
  "psnr_rgb": 22.85425947189331,
  "psnr_y": 24.52373041788737,
  "psnr_yiq": 23.201814142862954,
  "ssim_rgb": 0.6428721557566343,
  "ssim_y": 0.6876240976864769,
  "ssim_yiq": 0.6588577790480739,
  "lpips": 0.22002243182932338,
  "dists": 0.15492875357468924,
  "musiq": 67.74168539683023
 },
 "sec_per_image": 1.1724110373202712,
 "sec_per_image_excl_first_batch": 1.1719348864368329,
 "peak_gpu_mem_gb": 8.261516571044922,
 "resident_gpu_mem_gb_before_unit": 3.21309232711792,
 "timing_scope": "LQ load + resize + VAE encode + DINOv2 + sampling + decode + quantise; excludes colour fix and metrics; peak memory includes resident metric nets",
 "batch_size": 8,
 "noise": "Per-image sampling noise, independent of model, loop count, step count, batch size and order.\n\nFormula: noise for image `index` (position in the stem-sorted pair list) under `seed` is\n    g = torch.Generator('cpu').manual_seed(seed * 1_000_000 + index)\n    torch.randn(shape, generator=g, dtype=torch.float32)\nwith shape = latent shape of one image, (4, H/8, W/8) = (4, 64, 64) for 512x512 output.\nIt is drawn on the CPU and moved to the device afterwards.",
 "torch": "2.5.1+cu121"
}===== /mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/assert_equivalence.json =====
{
 "tag": "VOSR_0.5B_os_ema",
 "n_images": 16,
 "data": [
  "realsr:16"
 ],
 "tol": 0.0,
 "pass": true,
 "max_abs_out_diff": {
  "1": 0.0,
  "2": 0.0,
  "4": 0.0,
  "8": 0.0
 },
 "max_abs_hidden_diff_any_pass": {
  "1": 0.0,
  "2": 0.0,
  "4": 0.0,
  "8": 0.0
 }
}===== /mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/block_probe.json =====
{
 "tag": "VOSR_0.5B_os_ema",
 "seed": 0,
 "color_fix": "wavelet",
 "data": [
  "satext_lv2:200",
  "realsr"
 ],
 "per_dataset": {
  "satext_lv2": {
   "n_images": 200,
   "final_vs_sampler_max_abs": 0.0,
   "rel_to_final_per_block": [
    7.891582012176514,
    8.272025108337402,
    8.170804023742676,
    8.066274642944336,
    7.828744411468506,
    7.512315273284912,
    7.355493545532227,
    7.383590221405029,
    7.265645980834961,
    7.094375133514404,
    6.6670684814453125,
    6.232486724853516,
    5.753326892852783,
    5.266745567321777,
    4.980985164642334,
    4.585225582122803,
    4.253344535827637,
    3.9057388305664062,
    3.8694686889648438,
    3.128401517868042,
    2.965804100036621,
    2.7008354663848877,
    2.455653190612793,
    1.6892993450164795,
    1.2148196697235107,
    0.7379907369613647,
    0.3287891149520874,
    0.0
   ],
   "rel_to_gt_per_block": [
    7.860344409942627,
    8.265995025634766,
    8.167341232299805,
    8.06231689453125,
    7.821498394012451,
    7.50177001953125,
    7.341691970825195,
    7.371053695678711,
    7.2534918785095215,
    7.0768866539001465,
    6.63686990737915,
    6.190401554107666,
    5.69827938079834,
    5.202003002166748,
    4.911012649536133,
    4.509215831756592,
    4.173790454864502,
    3.823519229888916,
    3.785658597946167,
    3.035419225692749,
    2.880345344543457,
    2.616107702255249,
    2.375735282897949,
    1.6276614665985107,
    1.209616780281067,
    0.8425741791725159,
    0.6674319505691528,
    0.7472155690193176
   ],
   "decoded_n": 16,
   "decoded_psnr_y_per_block": [
    16.553773522377014,
    17.53042596578598,
    17.749184727668762,
    17.830690562725067,
    17.890527307987213,
    18.048376381397247,
    18.12551784515381,
    18.15490436553955,
    18.21618354320526,
    18.207832753658295,
    18.2268283367157,
    18.246842324733734,
    18.30890655517578,
    18.33595645427704,
    18.348773956298828,
    18.35812520980835,
    18.36924421787262,
    18.46222585439682,
    18.451666831970215,
    18.654555916786194,
    18.845279455184937,
    18.96692383289337,
    19.104405999183655,
    19.80599021911621,
    21.149324417114258,
    23.879079937934875,
    26.12088894844055,
    24.894073724746704
   ],
   "decoded_lpips_per_block": [
    0.8581792190670967,
    0.8455127589404583,
    0.8416221365332603,
    0.8400634527206421,
    0.8386863544583321,
    0.8350583203136921,
    0.832889050245285,
    0.8326304331421852,
    0.8322755470871925,
    0.8310464844107628,
    0.8266189731657505,
    0.8224962130188942,
    0.8169300854206085,
    0.8105199709534645,
    0.8060912489891052,
    0.7991677932441235,
    0.7938146218657494,
    0.7868076898157597,
    0.7859352678060532,
    0.7650908902287483,
    0.7593556344509125,
    0.7520931474864483,
    0.744040135294199,
    0.7117948941886425,
    0.6619014292955399,
    0.4978909455239773,
    0.2576041501015425,
    0.22794806770980358
   ]
  },
  "realsr": {
   "n_images": 100,
   "final_vs_sampler_max_abs": 0.0,
   "rel_to_final_per_block": [
    8.472376823425293,
    8.914355278015137,
    8.69404411315918,
    8.590718269348145,
    8.206689834594727,
    7.873035907745361,
    7.680490493774414,
    7.811663627624512,
    7.5579705238342285,
    7.441647529602051,
    7.036713123321533,
    6.698117256164551,
    6.257152080535889,
    5.695038318634033,
    5.470602989196777,
    4.964198112487793,
    4.544673442840576,
    4.057744026184082,
    4.057158946990967,
    3.265012741088867,
    3.1207339763641357,
    2.815988779067993,
    2.583416700363159,
    1.7725422382354736,
    1.2701793909072876,
    0.7643364071846008,
    0.34161365032196045,
    0.0
   ],
   "rel_to_gt_per_block": [
    7.905973434448242,
    8.343908309936523,
    8.137232780456543,
    8.038976669311523,
    7.672184467315674,
    7.355310440063477,
    7.171566963195801,
    7.297895431518555,
    7.058794021606445,
    6.946963310241699,
    6.556380748748779,
    6.231622219085693,
    5.80888557434082,
    5.269155502319336,
    5.054441928863525,
    4.570349216461182,
    4.171703338623047,
    3.710019588470459,
    3.7086007595062256,
    2.9584033489227295,
    2.829885959625244,
    2.54544997215271,
    2.331912040710449,
    1.589025855064392,
    1.168821096420288,
    0.8012277483940125,
    0.6297162771224976,
    0.7023413181304932
   ],
   "decoded_n": 16,
   "decoded_psnr_y_per_block": [
    15.447154462337494,
    16.202611327171326,
    16.376644253730774,
    16.43532633781433,
    16.48344874382019,
    16.623246669769287,
    16.69506198167801,
    16.71833884716034,
    16.78406584262848,
    16.77222067117691,
    16.766250610351562,
    16.7834575176239,
    16.823918402194977,
    16.824819028377533,
    16.801075100898743,
    16.76644116640091,
    16.745742678642273,
    16.79562145471573,
    16.80085653066635,
    16.88146424293518,
    17.07696545124054,
    17.154665112495422,
    17.26300060749054,
    17.75139194726944,
    19.00186574459076,
    21.8660831451416,
    24.767935037612915,
    23.94603133201599
   ],
   "decoded_lpips_per_block": [
    0.7626888602972031,
    0.7521702088415623,
    0.7480845861136913,
    0.7472457997500896,
    0.7451498433947563,
    0.7409366071224213,
    0.7382820956408978,
    0.7398604266345501,
    0.7382852956652641,
    0.7377188988029957,
    0.7339780479669571,
===== /mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/repeat_skip.json =====
{
 "tag": "VOSR_0.5B_os_ema",
 "seed": 0,
 "color_fix": "adain",
 "data": [
  "satext_lv2:200",
  "realsr"
 ],
 "span": [
  8,
  19
 ],
 "orders": {
  "normal": [
   0,
   1,
   2,
   3,
   4,
   5,
   6,
   7,
   8,
   9,
   10,
   11,
   12,
   13,
   14,
   15,
   16,
   17,
   18,
   19,
   20,
   21,
   22,
   23,
   24,
   25,
   26,
   27
  ],
  "repeat": [
   0,
   1,
   2,
   3,
   4,
   5,
   6,
   7,
   8,
   9,
   10,
   11,
   12,
   13,
   14,
   15,
   16,
   17,
   18,
   19,
   8,
   9,
   10,
   11,
   12,
   13,
   14,
   15,
   16,
   17,
   18,
   19,
   20,
   21,
   22,
   23,
   24,
   25,
   26,
   27
  ],
  "skip": [
   0,
   1,
   2,
   3,
   4,
   5,
   6,
   7,
   20,
   21,
   22,
   23,
   24,
   25,
   26,
   27
  ]
 },
 "per_dataset": {
  "satext_lv2": {
   "normal": {
    "rel_to_normal": 0.0,
    "rel_to_gt": 0.7472155690193176,
    "psnr_y": 22.668804416656496,
    "psnr_rgb": 21.035134344100953,
    "ssim_y": 0.6401071102204446,
    "ssim_rgb": 0.5956732500518268,
    "lpips": 0.26107719596475365,
    "dists": 0.1745498350262642,
    "musiq": 73.64349924087524
   },
   "repeat": {
    "rel_to_normal": 0.31335383653640747,
    "rel_to_gt": 0.7325442433357239,
    "psnr_y": 22.934967317581176,
    "psnr_rgb": 21.24044996738434,
    "ssim_y": 0.6478725455142629,
    "ssim_rgb": 0.6005544211582078,
    "lpips": 0.32792546415701507,
    "dists": 0.2347072798013687,
    "musiq": 63.61594955444336
   },
   "skip": {
    "rel_to_normal": 0.45835503935813904,
    "rel_to_gt": 0.7837064862251282,
    "psnr_y": 22.635975942611694,
    "psnr_rgb": 20.803179478645326,
    "ssim_y": 0.603397936294641,
    "ssim_rgb": 0.5404663902754211,
    "lpips": 0.4115834651514888,
    "dists": 0.3191372361779213,
    "musiq": 53.9440053653717
   }
  },
  "realsr": {
   "normal": {
    "rel_to_normal": 0.0,
    "rel_to_gt": 0.7023413181304932,
    "psnr_y": 25.23376899719238,
    "psnr_rgb": 23.720349349975585,
    "ssim_y": 0.7196480801524348,
    "ssim_rgb": 0.6829010491513725,
    "lpips": 0.28454847894608976,
    "dists": 0.2088233494758606,
    "musiq": 69.77715866088867
   },
   "repeat": {
    "rel_to_normal": 0.33334770798683167,
    "rel_to_gt": 0.6781116724014282,
    "psnr_y": 25.5006494140625,
    "psnr_rgb": 23.924520397186278,
    "ssim_y": 0.7366775060028093,
    "ssim_rgb": 0.6986157089626346,
    "lpips": 0.31707232132554053,
    "dists": 0.24260289549827577,
    "musiq": 56.84728084564209
   },
   "skip": {
    "rel_to_normal": 0.4546491503715515,
    "rel_to_gt": 0.7533080577850342,
    "psnr_y": 24.826821670532226,
    "psnr_rgb": 23.12036876678467,
    "ssim_y": 0.6773559145794765,
    "ssim_rgb": 0.6239821993738525,
    "lpips": 0.41191128998994825,
    "dists": 0.3262874984741211,
    "musiq": 55.88396383285522
   }
  }
 }
}===== /mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/repro_variants.json =====
{
 "tag": "VOSR_0.5B_os_ema",
 "seed": 0,
 "per_dataset": {
  "realsr": {
   "base/wavelet": {
    "psnr_y": 24.83731939315796,
    "psnr_rgb": 23.35625078201294,
    "ssim_y": 0.711682705181245,
    "ssim_rgb": 0.6779431992269249,
    "lpips": 0.2878009986132383,
    "dists": 0.21055294215679168,
    "musiq": 69.91041595458984
   },
   "base/adain": {
    "psnr_y": 25.233771743774415,
    "psnr_rgb": 23.72034927368164,
    "ssim_y": 0.7196481062503655,
    "ssim_rgb": 0.6829011261485605,
    "lpips": 0.2845487800985575,
    "dists": 0.20882240414619446,
    "musiq": 69.77711090087891
   },
   "base/nofix": {
    "psnr_y": 24.44071168899536,
    "psnr_rgb": 22.955057916641234,
    "ssim_y": 0.7111570816792715,
    "ssim_rgb": 0.6777451649085964,
    "lpips": 0.2862102622538805,
    "dists": 0.2087089365720749,
    "musiq": 69.95226135253907
   },
   "stock_decoder/wavelet": {
    "psnr_y": 25.018591976165773,
    "psnr_rgb": 23.513844966888428,
    "ssim_y": 0.7157392270562903,
    "ssim_rgb": 0.6808157928233765,
    "lpips": 0.28779237270355223,
    "dists": 0.21331507444381714,
    "musiq": 69.66431732177735
   },
   "stock_decoder/adain": {
    "psnr_y": 25.347018585205078,
    "psnr_rgb": 23.813003158569337,
    "ssim_y": 0.7224668292268304,
    "ssim_rgb": 0.684731918892089,
    "lpips": 0.2851484052836895,
    "dists": 0.2107335913181305,
    "musiq": 69.54471286773682
   },
   "stock_decoder/nofix": {
    "psnr_y": 24.633338851928713,
    "psnr_rgb": 23.119967670440673,
    "ssim_y": 0.7150975198936765,
    "ssim_rgb": 0.6803622804785964,
    "lpips": 0.28640014082193377,
    "dists": 0.21114712834358215,
    "musiq": 69.7314631652832
   },
   "post_sample/wavelet": {
    "psnr_y": 24.83732913970947,
    "psnr_rgb": 23.35626141548157,
    "ssim_y": 0.7116841278511746,
    "ssim_rgb": 0.6779437762978411,
    "lpips": 0.28780232056975363,
    "dists": 0.21056080043315886,
    "musiq": 69.91042224884033
   },
   "post_sample/adain": {
    "psnr_y": 25.233756675720215,
    "psnr_rgb": 23.720320339202882,
    "ssim_y": 0.7196494925013296,
    "ssim_rgb": 0.682901867412257,
    "lpips": 0.2845508552342653,
    "dists": 0.20881688058376313,
    "musiq": 69.77721561431885
   },
   "post_sample/nofix": {
    "psnr_y": 24.440724391937255,
    "psnr_rgb": 22.95507227897644,
    "ssim_y": 0.7111578988161124,
    "ssim_rgb": 0.6777460631251655,
    "lpips": 0.2862118373811245,
    "dists": 0.20871179521083832,
    "musiq": 69.95317276000976
   }
  },
  "screensr": {
   "base/wavelet": {
    "psnr_y": 21.884769248962403,
    "psnr_rgb": 20.282869507716253,
    "ssim_y": 0.6128937555245422,
    "ssim_rgb": 0.5842981570757114,
    "lpips": 0.21553263584008583,
    "dists": 0.1373427404807164,
    "musiq": 72.06977638831505
   },
   "base/adain": {
    "psnr_y": 21.88657575754019,
    "psnr_rgb": 20.21908288368812,
    "ssim_y": 0.6127044500304384,
    "ssim_rgb": 0.573720979504179,
    "lpips": 0.22162529510947374,
    "dists": 0.14214425545472364,
    "musiq": 72.04062321002667
   },
   "base/nofix": {
    "psnr_y": 21.656725590045635,
    "psnr_rgb": 19.989677818004903,
    "ssim_y": 0.610471241283112,
    "ssim_rgb": 0.5797615461019433,
    "lpips": 0.22125811227239095,
    "dists": 0.14001750808495741,
    "musiq": 72.05143928527832
   },
   "stock_decoder/wavelet": {
    "psnr_y": 22.121426435617302,
    "psnr_rgb": 20.476994646512544,
    "ssim_y": 0.616269421988553,
    "ssim_rgb": 0.5854383153236226,
    "lpips": 0.2153663052389255,
    "dists": 0.13676588993806105,
    "musiq": 72.26588169978216
   },
   "stock_decoder/adain": {
    "psnr_y": 22.055280406658465,
    "psnr_rgb": 20.357100362044115,
    "ssim_y": 0.6151426533039549,
    "ssim_rgb": 0.5751143711206301,
    "lpips": 0.22174347467147387,
    "dists": 0.14009021795712984,
    "musiq": 72.23209005502554
   },
   "stock_decoder/nofix": {
    "psnr_y": 21.88961862417368,
    "psnr_rgb": 20.180565709334154,
    "ssim_y": 0.6136087802839649,
    "ssim_rgb": 0.5801541784753244,
    "lpips": 0.22116425066040113,
    "dists": 0.13843841323485742,
    "musiq": 72.30388007530799
   },
   "post_sample/wavelet": {
    "psnr_y": 21.88477165515606,
    "psnr_rgb": 20.28286914091844,
    "ssim_y": 0.6128932654171158,
    "ssim_rgb": 0.5842985830653671,
    "lpips": 0.21553090111567424,
    "dists": 0.13733884921440712,
    "musiq": 72.067943749061
   },
   "post_sample/adain": {
    "psnr_y": 21.886596826406624,
    "psnr_rgb": 20.21909854595478,
    "ssim_y": 0.6127042114774613,
    "ssim_rgb": 0.5737216830154905,
    "lpips": 0.22162366010821782,
    "dists": 0.14214811187524062,
    "musiq": 72.04068321814904
   },
   "post_sample/nofix": {
    "psnr_y": 21.65673414377066,
    "psnr_rgb": 19.989681808765116,
    "ssim_y": 0.6104718123637438,
    "ssim_rgb": 0.5797618850610508,
    "lpips": 0.22125706002116202,
    "dists": 0.140018780873372,
    "musiq": 72.05098841740535
   }
  }
 }
}===== /mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/teacher_gap.json =====
{
 "student": "VOSR_0.5B_os_ema",
 "teacher": "VOSR_0.5B_ms_ema",
 "teacher_steps": 25,
 "cfg_scale": 0.5,
 "weak_cond_strength_effective": 0.15,
 "seed": 0,
 "color_fix": "adain",
 "data": [
  "satext_lv2:200",
  "realsr"
 ],
 "per_dataset": {
  "satext_lv2": {
   "n_images": 200,
   "student": {
    "psnr_y": 22.668895082473753,
    "psnr_rgb": 21.035139036178588,
    "ssim_y": 0.6401098473012629,
    "ssim_rgb": 0.5956556424217732,
    "lpips": 0.26108565446920695,
    "dists": 0.17456025928258895,
    "musiq": 73.64271411895751
   },
   "teacher": {
    "psnr_y": 22.942515001296997,
    "psnr_rgb": 21.306316809654234,
    "ssim_y": 0.6459699292080678,
    "ssim_rgb": 0.6016677888863694,
    "lpips": 0.2560157626494765,
    "dists": 0.1755952388048172,
    "musiq": 73.80114683151245
   },
   "latent_rel_student_to_teacher": 0.16347230073064567,
   "psnr_y_student_vs_teacher": 31.079244260787963,
   "lpips_student_vs_teacher": 0.05497493655886501
  },
  "realsr": {
   "n_images": 100,
   "student": {
    "psnr_y": 25.233952541351318,
    "psnr_rgb": 23.720505046844483,
    "ssim_y": 0.7196532189147585,
    "ssim_rgb": 0.6829051472992337,
    "lpips": 0.28455374009907247,
    "dists": 0.20881304264068604,
    "musiq": 69.77622882843018
   },
   "teacher": {
    "psnr_y": 25.81502628326416,
    "psnr_rgb": 24.286438732147218,
    "ssim_y": 0.7297690685945066,
    "ssim_rgb": 0.6940944307760837,
    "lpips": 0.2889218882098794,
    "dists": 0.21653540432453156,
    "musiq": 68.1737260055542
   },
   "latent_rel_student_to_teacher": 0.1751391337811947,
   "psnr_y_student_vs_teacher": 33.08457605361939,
   "lpips_student_vs_teacher": 0.05627056376077235
  }
 }
}
exec
/bin/bash -lc "find /home/cvlab20/anaconda3/envs -path '*/site-packages/pyiqa' -type d -print 2>/dev/null | sed -n '1,80p'; find /home/cvlab20/anaconda3/envs -path '*/site-packages/fairscale' -type d -print 2>/dev/null | sed -n '1,80p'; for p in /home/cvlab20/anaconda3/envs/*/bin/python; do v="'$($p -c '"'import torch,sys; print(torch.__version__)' 2>/dev/null) && [ \""'$v" = "2.5.1+cu121" ] && echo "$p $v"; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 130 in 65879ms:
/home/cvlab20/anaconda3/envs/pho_unit/lib/python3.9/site-packages/pyiqa
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa
/home/cvlab20/anaconda3/envs/pho_mvr/lib/python3.10/site-packages/pyiqa
/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages/pyiqa
/home/cvlab20/anaconda3/envs/pho_dit4sr/lib/python3.9/site-packages/pyiqa
/home/cvlab20/anaconda3/envs/vidqual/lib/python3.10/site-packages/pyiqa
/home/cvlab20/anaconda3/envs/pho_fmri_eeg/lib/python3.10/site-packages/pyiqa
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/fairscale
/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages/fairscale
/home/cvlab20/anaconda3/envs/cl_restormer/bin/python 2.5.1+cu121
/home/cvlab20/anaconda3/envs/movies_eb/bin/python 2.5.1+cu121

exec
/bin/bash -lc 'for e in pho_unit vbench pho_mvr pho_tair pho_dit4sr vidqual pho_fmri_eeg; do p=/home/cvlab20/anaconda3/envs/$e/bin/python; echo -n "$e "; $p -c '"'import torch,pyiqa; print(torch.__version__, getattr(pyiqa,\"__version__\",\"?\"))' 2>&1 | tail -n 1; done" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 14680ms:
pho_unit FileNotFoundError: [Errno 2] No usable temporary directory found in ['/tmp', '/var/tmp', '/usr/tmp', '/mnt/sde/hyunbin/LoopedVOSR/VOSR']
vbench FileNotFoundError: [Errno 2] No usable temporary directory found in ['/tmp', '/var/tmp', '/usr/tmp', '/mnt/sde/hyunbin/LoopedVOSR/VOSR']
pho_mvr FileNotFoundError: [Errno 2] No usable temporary directory found in ['/tmp', '/var/tmp', '/usr/tmp', '/mnt/sde/hyunbin/LoopedVOSR/VOSR']
pho_tair ModuleNotFoundError: No module named 'sympy'
pho_dit4sr FileNotFoundError: [Errno 2] No usable temporary directory found in ['/tmp', '/var/tmp', '/usr/tmp', '/mnt/sde/hyunbin/LoopedVOSR/VOSR']
vidqual FileNotFoundError: [Errno 2] No usable temporary directory found in ['/tmp', '/var/tmp', '/usr/tmp', '/mnt/sde/hyunbin/LoopedVOSR/VOSR']
pho_fmri_eeg FileNotFoundError: [Errno 2] No usable temporary directory found in ['/tmp', '/var/tmp', '/usr/tmp', '/mnt/sde/hyunbin/LoopedVOSR/VOSR']

exec
/bin/bash -lc "ps -eo pid,lstart,args | rg 'LoopedVOSR|eval_looped|train_vosr' | rg -v 'rg ' | sed -n '1,120p'; rg -n \"pho_unit|eval_looped.py|teacher_gap.py\" /mnt/sde/hyunbin/LoopedVOSR -g '*.sh' -g '*.md' -g '*.txt' 2>/dev/null | sed -n '1,160p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
/mnt/sde/hyunbin/LoopedVOSR/release_gpus.sh:24:    case "$cmd" in *env/bin/python*|*torchrun*|*eval_looped.py*|*train_vosr_distill.py*|*stage0/*) return 0 ;; esac ;;
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r1_prompt.md:8:Out of scope (separate review): `eval_looped.py`, `looped_eval/`, `stage0/`, `tests/test_eval_core.py`.
/mnt/sde/hyunbin/LoopedVOSR/logs/eval_queue2.sh:24:  $PY eval_looped.py --ckpt "$d" --step $step --weights raw --tag $tag --datasets satext_lv2 --seeds 0 --n_steps 1 \
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r1_out.md:20:Out of scope (separate review): `eval_looped.py`, `looped_eval/`, `stage0/`, `tests/test_eval_core.py`.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r1_out.md:71: A eval_looped.py
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r1_out.md:85: A stage0/teacher_gap.py
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r1_out.md:288:   264	Released `VOSR_0.5B_os`, seed 0, one step, through `eval_looped.py`. The pipeline is pixel-identical to the unmodified released script on 8 RealSR images (max difference 0).
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r1_out.md:6386:pho_unit
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_prompt.md:4:Out of scope: `eval_looped.py`, `looped_eval/`, `stage0/`, `tests/test_eval_core.py`.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_prompt.md:5:Scope (all new files): `eval_looped.py`, `looped_eval/*.py`, `stage0/*.py`, `tests/test_eval_core.py`.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_prompt.md:11:1. `eval_looped.py`: for a checkpoint (released dir, or a training run dir + step + ema|raw), run the released one-step inference path exactly (LQ bicubic-upscaled to 512 as the released script does, VAE encode in posterior mode, DINOv2 features, `VOSR.sample_onestep`, light-decoder decode, colour fix), with explicit per-image noise and a chosen number of loop passes (`n_loops`) and sampling steps (`n_steps`); compute metrics in memory on the final 8-bit image; write per-image rows and a per-unit summary; skip finished units on rerun.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_prompt.md:15:5. Stage 0 scripts: `block_probe.py` (apply the model's own head to the hidden state after each block and form the HQ latent estimate), `repeat_skip.py` (repeat or skip blocks 8-19 without training), `teacher_gap.py` (25-step teacher vs one-step student from the same noise and LQ), `assert_equivalence.py` (zero-fuse looped model equals the plain model), `repro_variants.py`, `crosscheck_upstream.py`.
/mnt/sde/hyunbin/LoopedVOSR/plan.md:264:Released `VOSR_0.5B_os`, seed 0, one step, through `eval_looped.py`. The pipeline is pixel-identical to the unmodified released script on 8 RealSR images (max difference 0).
/mnt/sde/hyunbin/LoopedVOSR/plan.md:299:**Evaluation side** (`eval_looped.py`, `looped_eval/`, `stage0/`, `tests/test_eval_core.py`): not yet reviewed.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_out.md:16:Out of scope: `eval_looped.py`, `looped_eval/`, `stage0/`, `tests/test_eval_core.py`.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_out.md:288: A eval_looped.py
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_out.md:302: A stage0/teacher_gap.py
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_out.md:867:Released `VOSR_0.5B_os`, seed 0, one step, through `eval_looped.py`. The pipeline is pixel-identical to the unmodified released script on 8 RealSR images (max difference 0).
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_out.md:5474:pho_unit               /home/cvlab20/anaconda3/envs/pho_unit
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_out.md:5543:plan.md:264:Released `VOSR_0.5B_os`, seed 0, one step, through `eval_looped.py`. The pipeline is pixel-identical to the unmodified released script on 8 RealSR images (max difference 0).
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_out.md:5594:reviews/gate2_train_r2_out.md:867:Released `VOSR_0.5B_os`, seed 0, one step, through `eval_looped.py`. The pipeline is pixel-identical to the unmodified released script on 8 RealSR images (max difference 0).
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_out.md:5771:/home/cvlab20/anaconda3/envs/pho_unit False True False
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_out.md:5939:     4	Out of scope: `eval_looped.py`, `looped_eval/`, `stage0/`, `tests/test_eval_core.py`.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:17:Scope (all new files): `eval_looped.py`, `looped_eval/*.py`, `stage0/*.py`, `tests/test_eval_core.py`.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:23:1. `eval_looped.py`: for a checkpoint (released dir, or a training run dir + step + ema|raw), run the released one-step inference path exactly (LQ bicubic-upscaled to 512 as the released script does, VAE encode in posterior mode, DINOv2 features, `VOSR.sample_onestep`, light-decoder decode, colour fix), with explicit per-image noise and a chosen number of loop passes (`n_loops`) and sampling steps (`n_steps`); compute metrics in memory on the final 8-bit image; write per-image rows and a per-unit summary; skip finished units on rerun.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:27:5. Stage 0 scripts: `block_probe.py` (apply the model's own head to the hidden state after each block and form the HQ latent estimate), `repeat_skip.py` (repeat or skip blocks 8-19 without training), `teacher_gap.py` (25-step teacher vs one-step student from the same noise and LQ), `assert_equivalence.py` (zero-fuse looped model equals the plain model), `repro_variants.py`, `crosscheck_upstream.py`.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:96:VOSR/eval_looped.py
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:103:VOSR/stage0/teacher_gap.py
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:111:/bin/bash -lc "git status --short && git rev-parse HEAD && rg -n '"'^#{1,4} +(5'"\\.3|6\\b|7\\b|11\\b|11\\.4|11\\.7)' ../plan.md && wc -l ../plan.md eval_looped.py looped_eval/*.py stage0/*.py tests/test_eval_core.py inference_vosr_onestep.py inference_vosr.py tiled_vae.py vosr.py models/lightningdit.py" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:120: A eval_looped.py
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:134: A stage0/teacher_gap.py
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:157:   175 eval_looped.py
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:170:    88 stage0/teacher_gap.py
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:356:   264	Released `VOSR_0.5B_os`, seed 0, one step, through `eval_looped.py`. The pipeline is pixel-identical to the unmodified released script on 8 RealSR images (max difference 0).
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:391:   299	**Evaluation side** (`eval_looped.py`, `looped_eval/`, `stage0/`, `tests/test_eval_core.py`): not yet reviewed.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:394:/bin/bash -lc 'for f in eval_looped.py looped_eval/data.py looped_eval/noise.py looped_eval/metrics.py looped_eval/summarize.py looped_eval/pipeline.py stage0/common.py stage0/block_probe.py stage0/repeat_skip.py stage0/teacher_gap.py stage0/assert_equivalence.py stage0/repro_variants.py stage0/crosscheck_upstream.py tests/test_eval_core.py; do echo "===== $f ====="; nl -ba "$f"; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:396:===== eval_looped.py =====
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:405:     9	  CUDA_VISIBLE_DEVICES=6 python eval_looped.py --ckpt preset/ckpts/VOSR_0.5B_os \
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:995:     4	per-image noise as eval_looped.py. Every script writes one JSON to --out.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:1242:===== stage0/teacher_gap.py =====
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:1256:    14	  CUDA_VISIBLE_DEVICES=6 python stage0/teacher_gap.py --out /mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/teacher_gap.json
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:1738:   218	    argv = ['eval_looped.py', '--ckpt', str(ck), '--datasets', 'toy', '--seeds', '0', '1',
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:1766:/bin/bash -lc "nl -ba looped_eval/pipeline.py | sed -n '1,320p'; nl -ba stage0/common.py | sed -n '1,180p'; nl -ba stage0/block_probe.py | sed -n '1,180p'; nl -ba stage0/repeat_skip.py | sed -n '1,180p'; nl -ba stage0/teacher_gap.py | sed -n '1,220p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:2020:     4	per-image noise as eval_looped.py. Every script writes one JSON to --out.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:2278:    14	  CUDA_VISIBLE_DEVICES=6 python stage0/teacher_gap.py --out /mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/teacher_gap.json
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:5288:pho_unit
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:6091:/home/cvlab20/anaconda3/envs/pho_unit/lib/python3.9/site-packages/pyiqa
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:6104:/bin/bash -lc 'for e in pho_unit vbench pho_mvr pho_tair pho_dit4sr vidqual pho_fmri_eeg; do p=/home/cvlab20/anaconda3/envs/$e/bin/python; echo -n "$e "; $p -c '"'import torch,pyiqa; print(torch.__version__, getattr(pyiqa,\"__version__\",\"?\"))' 2>&1 | tail -n 1; done" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:6106:pho_unit FileNotFoundError: [Errno 2] No usable temporary directory found in ['/tmp', '/var/tmp', '/usr/tmp', '/mnt/sde/hyunbin/LoopedVOSR/VOSR']

exec
/bin/bash -lc "nl -ba ../logs/eval_queue2.sh | sed -n '1,160p'; rg -n '"'^PY=|pho_unit|conda'"' ../logs -g '*.sh' -g '*.log' | sed -n '1,160p'; /home/cvlab20/anaconda3/envs/pho_unit/bin/python -c 'import torch; print(torch.__version__)'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 1471ms:
     1	#!/usr/bin/env bash
     2	# Try-run evaluation queue (2026-12-11 evening). Runs on ONE GPU (arg 1), sequentially.
     3	# Each job: raw weights, SA-Text lv2 first 300 images, seed 0, one step, adain.
     4	# Waits for each checkpoint to be fully written before evaluating it.
     5	set -u
     6	GPU=${1:?gpu index}
     7	cd /mnt/sde/hyunbin/LoopedVOSR/VOSR || exit 1
     8	export PYTHONPATH=. TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
     9	       TORCH_HOME=$PWD/preset/ckpts/torch_cache HF_HOME=/mnt/sde/hyunbin/LoopedVOSR/.hf_cache CUDA_VISIBLE_DEVICES=$GPU
    10	PY=/mnt/sde/hyunbin/LoopedVOSR/env/bin/python
    11	R=/mnt/sdf/hyunbin/LoopedVOSR/runs
    12	O=/mnt/sdf/hyunbin/LoopedVOSR/eval
    13	
    14	wait_file() {  # wait (max ~60 min) until a file exists and has stopped growing
    15	  local f=$1 n=0 s1 s2
    16	  until [ -f "$f" ]; do sleep 15; n=$((n+1)); [ $n -ge 240 ] && return 1; done
    17	  while true; do s1=$(stat -c %s "$f"); sleep 10; s2=$(stat -c %s "$f"); [ "$s1" = "$s2" ] && break; done
    18	}
    19	
    20	ev() {  # ev <run-name> <step> <tag> <n_loops...>
    21	  local run=$1 step=$2 tag=$3; shift 3
    22	  local d; d=$(ls -d $R/$run/ldit_*/ | head -1)
    23	  wait_file "$d/checkpoints/checkpoint-$(printf %08d $step)/clean_weights/model.safetensors" || { echo "TIMEOUT waiting $run $step"; return; }
    24	  $PY eval_looped.py --ckpt "$d" --step $step --weights raw --tag $tag --datasets satext_lv2 --seeds 0 --n_steps 1 \
    25	      --n_loops "$@" --color_fix adain --out_dir $O --nr_extra_seed -1 --limit 300 > $O/q2_$tag.log 2>&1
    26	  grep -E "^DONE" $O/q2_$tag.log | cut -c1-330
    27	}
    28	
    29	# wait for the first queue (A_loop s500, A_c1 s500, released baseline) to finish on this GPU
    30	n=0; until [ -f $O/q_queue1.done ]; do sleep 15; n=$((n+1)); [ $n -ge 120 ] && break; done
    31	ev A_loop     1000 A_loop_s1000_raw     1 2 4
    32	ev A_loop_rms  500 A_loop_rms_s500_raw  1 2 4
    33	ev A_c1       1000 A_c1_s1000_raw       1
    34	ev A_loop_rms 1000 A_loop_rms_s1000_raw 1 2 4
    35	echo QUEUE2_DONE
../logs/eval_queue2.sh:10:PY=/mnt/sde/hyunbin/LoopedVOSR/env/bin/python
2.2.2+cu121

exec
/bin/bash -lc 'CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider tests/test_eval_core.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 8078ms:
...........                                                              [100%]
11 passed in 6.24s

exec
/bin/bash -lc 'PY=/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa; rg -n "class InferenceModel|def create_metric|metric_mode|set_reduction|reduction|class PSNR|class SSIM|color_space|test_y_channel|ssimc|psnry" "$PY" | sed -n '"'1,260p'; nl -ba \""'$PY/api_helpers.py" | sed -n '"'1,260p'; rg -n \"ssimc:|psnry:|musiq:|maniqa:|lpips:\" \""'$PY/default_model_configs.py" "$PY" -g '"'*.yml' -g '*.py' | sed -n '1,200p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/models/inference_model.py:14:class InferenceModel(torch.nn.Module):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/models/inference_model.py:22:        loss_reduction='mean',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/models/inference_model.py:34:        self.metric_mode = DEFAULT_CONFIGS[metric_name].get('metric_mode', None)
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/models/inference_model.py:36:        if self.metric_mode is None:
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/models/inference_model.py:37:            self.metric_mode = kwargs.pop('metric_mode')
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/models/inference_model.py:38:        elif 'metric_mode' in kwargs:
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/models/inference_model.py:39:            kwargs.pop('metric_mode')
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/models/inference_model.py:51:        self.loss_reduction = loss_reduction
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/models/inference_model.py:54:            self.loss_reduction = 'none'
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/models/inference_model.py:101:                    if self.metric_mode == 'FR':
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/models/inference_model.py:111:                if self.metric_mode == 'FR':
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/models/inference_model.py:116:                elif self.metric_mode == 'NR':
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/models/inference_model.py:122:            return weight_reduce_loss(output, self.loss_weight, self.loss_reduction)
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/pyiqa_cmd.py:89:        if args.ref is None or func.metric_mode == 'NR':
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/api_helpers.py:11:def create_metric(metric_name, as_loss=False, device=None, **kwargs):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/api_helpers.py:25:def list_models(metric_mode=None, filter='', exclude_filters=''):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/api_helpers.py:33:    if metric_mode is None:
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/api_helpers.py:36:        assert metric_mode in ['FR', 'NR'], (
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/api_helpers.py:37:            f'Metric mode only support [FR, NR], but got {metric_mode}'
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/api_helpers.py:42:            if DEFAULT_CONFIGS[key]['metric_mode'] == metric_mode
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/utils/color_util.py:19:    img: torch.Tensor, out_data_range: float = 1.0, color_space: str = 'yiq'
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/utils/color_util.py:30:    color_space = color_space.lower()
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/utils/color_util.py:31:    if color_space == 'yiq':
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/utils/color_util.py:33:    elif color_space == 'ycbcr':
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/utils/color_util.py:35:    elif color_space == 'lhm':
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/mad_arch.py:305:        - test_y_channel: bool, whether to use y channel on ycbcr which mimics official matlab code.
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/mad_arch.py:312:    def __init__(self, channels=3, test_y_channel=False):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/mad_arch.py:315:        self.test_y_channel = test_y_channel
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/mad_arch.py:323:        if self.test_y_channel and ref.shape[1] == 3:
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:83:class SSIM(torch.nn.Module):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:87:    - test_y_channel: boolean, whether to use y channel on ycbcr same as official matlab code.
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:94:        test_y_channel=True,
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:95:        color_space='yiq',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:100:        self.test_y_channel = test_y_channel
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:101:        self.color_space = color_space
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:116:            X, self.test_y_channel, self.data_range, self.color_space
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:119:            Y, self.test_y_channel, self.data_range, self.color_space
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:132:    test_y_channel=True,
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:134:    color_space='yiq',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:142:        test_y_channel: Boolean, whether to use y channel on ycbcr.
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:196:        test_y_channel: Boolean, whether to use y channel on ycbcr which mimics official matlab code.
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:203:        test_y_channel=True,
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:205:        color_space='yiq',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:209:        self.test_y_channel = test_y_channel
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:210:        self.color_space = color_space
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:228:            X, self.test_y_channel, self.data_range, self.color_space
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:231:            Y, self.test_y_channel, self.data_range, self.color_space
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:255:        - test_y_channel: Boolean, whether to use y channel on ycbcr.
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:269:        test_y_channel=True,
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:270:        color_space='yiq',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:278:        self.test_y_channel = test_y_channel
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:279:        self.color_space = color_space
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:294:    def cw_ssim(self, x, y, test_y_channel):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:299:            test_y_channel: Boolean, whether to use y channel on ycbcr.
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:304:        if test_y_channel and x.shape[1] == 3:
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:305:            x = to_y_channel(x, 255, self.color_space)
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:306:            y = to_y_channel(y, 255, self.color_space)
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/ssim_arch.py:357:            X.to(torch.float64), Y.to(torch.float64), self.test_y_channel
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/psnr_arch.py:20:def psnr(x, y, test_y_channel=False, data_range=1.0, eps=1e-8, color_space='yiq'):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/psnr_arch.py:26:        - test_y_channel (Boolean): Convert RGB image to YCbCr format and computes PSNR
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/psnr_arch.py:34:    if (x.shape[1] == 3) and test_y_channel:
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/psnr_arch.py:36:        x = to_y_channel(x, data_range, color_space)
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/psnr_arch.py:37:        y = to_y_channel(y, data_range, color_space)
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/psnr_arch.py:46:class PSNR(nn.Module):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/psnr_arch.py:50:        - test_y_channel (Boolean): Convert RGB image to YCbCr format and computes PSNR
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/psnr_arch.py:59:    def __init__(self, test_y_channel=False, crop_border=0, **kwargs):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/psnr_arch.py:61:        self.test_y_channel = test_y_channel
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/psnr_arch.py:75:        score = psnr(X, Y, self.test_y_channel, **self.kwargs)
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:12:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:19:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:28:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:38:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:49:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:60:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:70:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:80:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:88:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:96:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:104:                'test_y_channel': True,
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:106:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:109:        'ssimc': {
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:113:                'test_y_channel': False,
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:115:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:121:                'test_y_channel': False,
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:123:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:126:        'psnry': {
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:129:                'test_y_channel': True,
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:131:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:139:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:146:                'test_y_channel': True,
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:149:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:156:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:162:                'test_y_channel': True,
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:164:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:172:                'test_y_channel': True,
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:174:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:182:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:191:                'test_y_channel': True,
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:193:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:200:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:209:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:216:                'test_y_channel': True,
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:218:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:225:                'test_y_channel': True,
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:228:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:236:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:243:                'test_y_channel': True,
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:245:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:252:                'test_y_channel': True,
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:255:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:263:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:270:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:276:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:281:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:286:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:291:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:296:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:305:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:315:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:325:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:334:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:341:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:349:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:354:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:363:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:371:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:380:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:387:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:395:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:405:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:415:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:423:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:431:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:438:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:445:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:452:            'metric_mode': 'NR',  # Caption image similarity
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:459:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:469:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:480:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:490:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:501:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:512:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:523:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:533:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:543:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:556:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:570:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:577:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:582:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:587:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:596:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:605:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:612:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:620:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:628:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:635:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:642:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:650:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:658:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:666:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:674:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:682:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:690:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:698:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:706:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:713:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:722:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:730:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:738:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:747:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:756:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:765:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:774:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:784:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:794:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:803:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:811:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:821:            'metric_mode': 'NR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:831:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:841:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py:851:            'metric_mode': 'FR',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:9:_reduction_modes = ['none', 'mean', 'sum']
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:14:    return F.l1_loss(pred, target, reduction='none')
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:19:    return F.mse_loss(pred, target, reduction='none')
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:24:    return F.cross_entropy(pred, target, reduction='none')
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:29:    return F.nll_loss(pred, target, reduction='none')
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:43:        reduction (str): Specifies the reduction to apply to the output.
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:47:    def __init__(self, loss_weight=1.0, reduction='mean'):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:49:        if reduction not in ['none', 'mean', 'sum']:
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:51:                f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}'
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:55:        self.reduction = reduction
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:65:            pred, target, weight, reduction=self.reduction
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:75:        reduction (str): Specifies the reduction to apply to the output.
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:79:    def __init__(self, loss_weight=1.0, reduction='mean'):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:81:        if reduction not in ['none', 'mean', 'sum']:
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:83:                f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}'
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:87:        self.reduction = reduction
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:97:            pred, target, weight, reduction=self.reduction
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:107:        reduction (str): Specifies the reduction to apply to the output.
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:111:    def __init__(self, loss_weight=1.0, reduction='mean'):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:113:        if reduction not in ['none', 'mean', 'sum']:
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:115:                f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}'
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:119:        self.reduction = reduction
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:129:            pred, target, weight, reduction=self.reduction
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:139:        reduction (str): Specifies the reduction to apply to the output.
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:143:    def __init__(self, loss_weight=1.0, reduction='mean'):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:145:        if reduction not in ['none', 'mean', 'sum']:
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:147:                f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}'
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:151:        self.reduction = reduction
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:161:            pred, target, weight, reduction=self.reduction
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:175:        reduction (str): Specifies the reduction to apply to the output.
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:180:    def __init__(self, loss_weight=1.0, reduction='mean', eps=1e-12):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:182:        if reduction not in ['none', 'mean', 'sum']:
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:184:                f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}'
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:188:        self.reduction = reduction
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:199:            pred, target, weight, eps=self.eps, reduction=self.reduction
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:211:    def __init__(self, loss_weight=1.0, reduction='mean'):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:212:        if reduction not in ['mean', 'sum']:
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:214:                f'Unsupported reduction mode: {reduction}. Supported ones are: mean | sum'
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/losses.py:217:            loss_weight=loss_weight, reduction=reduction
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/nrqm_arch.py:403:    test_y_channel: bool = True,
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/nrqm_arch.py:404:    color_space: str = 'yiq',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/nrqm_arch.py:414:        test_y_channel (Bool): Whether converted to 'y' (of MATLAB YCbCr) or 'gray'.
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/nrqm_arch.py:420:    if test_y_channel and img.shape[1] == 3:
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/nrqm_arch.py:421:        img = to_y_channel(img, 255, color_space)
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/nrqm_arch.py:441:        - test_y_channel (Boolean): whether to use y channel on ycbcr.
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/nrqm_arch.py:449:        test_y_channel: bool = True,
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/nrqm_arch.py:450:        color_space: str = 'yiq',
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/nrqm_arch.py:455:        self.test_y_channel = test_y_channel
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/nrqm_arch.py:457:        self.color_space = color_space
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/nrqm_arch.py:490:            self.test_y_channel,
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/nrqm_arch.py:491:            self.color_space,
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/nrqm_arch.py:510:        - color_space (str): color space of y channel, default ycbcr.
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/nrqm_arch.py:514:    def __init__(self, crop_border=4, color_space='ycbcr'):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/nrqm_arch.py:516:        self.nrqm = NRQM(crop_border=crop_border, color_space=color_space)
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/nrqm_arch.py:517:        self.niqe = NIQE(crop_border=crop_border, color_space=color_space)
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/nlpd_arch.py:50:        - test_y_channel: Boolean, whether to use y channel on ycbcr which mimics official matlab code.
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/nlpd_arch.py:59:    def __init__(self, channels=1, test_y_channel=True, k=6, filt=None):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/nlpd_arch.py:67:        self.test_y_channel = test_y_channel
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/nlpd_arch.py:217:        assert (self.test_y_channel and self.channels == 1) or (
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/nlpd_arch.py:218:            not self.test_y_channel and self.channels == 3
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/nlpd_arch.py:221:        if self.test_y_channel and self.channels == 1:
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/piqe_arch.py:43:        img = to_y_channel(img, out_data_range=1, color_space='yiq')
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/brisque_arch.py:34:    test_y_channel: bool = True,
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/brisque_arch.py:48:        test_y_channel (bool): Whether to use the y-channel of YCBCR.
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/brisque_arch.py:64:    if test_y_channel and x.size(1) == 3:
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/brisque_arch.py:218:        test_y_channel (bool): Whether to use the y-channel of YCBCR.
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/brisque_arch.py:225:        test_y_channel (bool): Whether to use the y-channel of YCBCR.
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/brisque_arch.py:238:        test_y_channel: bool = True,
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/brisque_arch.py:248:        assert test_y_channel, (
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/brisque_arch.py:249:            'Only [test_y_channel=True] is supported for current BRISQUE model, which is taken directly from official codes: https://github.com/utlive/BRISQUE.'
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/brisque_arch.py:253:        self.test_y_channel = test_y_channel
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/brisque_arch.py:303:            test_y_channel=self.test_y_channel,
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/loss_util.py:5:def reduce_loss(loss, reduction):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/loss_util.py:10:        reduction (str): Options are 'none', 'mean' and 'sum'.
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/loss_util.py:15:    reduction_enum = F._Reduction.get_enum(reduction)
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/loss_util.py:17:    if reduction_enum == 0:
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/loss_util.py:19:    elif reduction_enum == 1:
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/loss_util.py:25:def weight_reduce_loss(loss, weight=None, reduction='mean'):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/losses/loss_util.py:31:        reduction (str): Same as built-in losses of PyTorch. Options are
     1	import fnmatch
     2	import re
     3	from pyiqa.default_model_configs import DEFAULT_CONFIGS
     4	import yaml
     5	import os
     6	
     7	from pyiqa.utils import get_root_logger
     8	from pyiqa.models.inference_model import InferenceModel
     9	
    10	
    11	def create_metric(metric_name, as_loss=False, device=None, **kwargs):
    12	    assert metric_name in DEFAULT_CONFIGS.keys(), (
    13	        f'Metric {metric_name} not implemented yet.'
    14	    )
    15	    metric = InferenceModel(metric_name, as_loss=as_loss, device=device, **kwargs)
    16	    logger = get_root_logger()
    17	    logger.info(f'Metric [{metric.net.__class__.__name__}] is created.')
    18	    return metric
    19	
    20	
    21	def _natural_key(string_):
    22	    return [int(s) if s.isdigit() else s for s in re.split(r'(\d+)', string_.lower())]
    23	
    24	
    25	def list_models(metric_mode=None, filter='', exclude_filters=''):
    26	    """Return list of available model names, sorted alphabetically
    27	    Args:
    28	        filter (str) - Wildcard filter string that works with fnmatch
    29	        exclude_filters (str or list[str]) - Wildcard filters to exclude models after including them with filter
    30	    Example:
    31	        model_list('*ssim*') -- returns all models including 'ssim'
    32	    """
    33	    if metric_mode is None:
    34	        all_models = DEFAULT_CONFIGS.keys()
    35	    else:
    36	        assert metric_mode in ['FR', 'NR'], (
    37	            f'Metric mode only support [FR, NR], but got {metric_mode}'
    38	        )
    39	        all_models = [
    40	            key
    41	            for key in DEFAULT_CONFIGS.keys()
    42	            if DEFAULT_CONFIGS[key]['metric_mode'] == metric_mode
    43	        ]
    44	
    45	    if filter:
    46	        models = []
    47	        include_filters = filter if isinstance(filter, (tuple, list)) else [filter]
    48	        for f in include_filters:
    49	            include_models = fnmatch.filter(all_models, f)  # include these models
    50	            if len(include_models):
    51	                models = set(models).union(include_models)
    52	    else:
    53	        models = all_models
    54	    if exclude_filters:
    55	        if not isinstance(exclude_filters, (tuple, list)):
    56	            exclude_filters = [exclude_filters]
    57	        for xf in exclude_filters:
    58	            exclude_models = fnmatch.filter(models, xf)  # exclude these models
    59	            if len(exclude_models):
    60	                models = set(models).difference(exclude_models)
    61	    return list(sorted(models, key=_natural_key))
    62	
    63	
    64	def get_dataset_info(dataset_name=None):
    65	    dataset_info = yaml.safe_load(
    66	        open(
    67	            f'{os.path.dirname(os.path.abspath(__file__))}/default_dataset_configs.yml',
    68	            'r',
    69	        )
    70	    )
    71	    if dataset_name == None:
    72	        return dataset_info
    73	    else:
    74	        assert dataset_name in dataset_info.keys(), (
    75	            f'Dataset {dataset_name} not implemented yet.'
    76	        )
    77	        return dataset_info[dataset_name]
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/stlpips_arch.py:97:        if lpips:
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/stlpips_arch.py:152:        if self.lpips:
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py:111:        if lpips:
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py:170:        if self.lpips:

exec
/bin/bash -lc "nl -ba /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/models/inference_model.py | sed -n '1,180p'; nl -ba /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py | sed -n '90,160p'; /mnt/sde/hyunbin/LoopedVOSR/env/bin/python - <<'PY'
import pyiqa
print(pyiqa.__version__)
for n in ['psnr','psnry','ssim','ssimc','lpips','dists','musiq','niqe','maniqa']:
 m=pyiqa.create_metric(n, device='cpu')
 print(n, 'training',m.training,m.net.training,'lossred',m.loss_reduction,'mode',m.metric_mode, 'net',type(m.net).__name__)
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
codex
The CPU suite passes in the project environment (11/11). I’m now checking dependency behavior that those tests do not cover—especially pyiqa reduction/eval mode and whether existing “done” markers can alias another checkpoint.
 succeeded in 56306ms:
     1	import torch
     2	
     3	from collections import OrderedDict
     4	from pyiqa.default_model_configs import DEFAULT_CONFIGS
     5	
     6	# from pyiqa.utils.registry import ARCH_REGISTRY
     7	from pyiqa.archs import build_network
     8	from pyiqa.utils.img_util import imread2tensor
     9	
    10	from pyiqa.losses.loss_util import weight_reduce_loss
    11	from pyiqa.archs.arch_util import load_pretrained_network
    12	
    13	
    14	class InferenceModel(torch.nn.Module):
    15	    """Common interface for quality inference of images with default setting of each metric."""
    16	
    17	    def __init__(
    18	        self,
    19	        metric_name,
    20	        as_loss=False,
    21	        loss_weight=None,
    22	        loss_reduction='mean',
    23	        device=None,
    24	        seed=123,
    25	        check_input_range=True,
    26	        **kwargs,  # Other metric options
    27	    ):
    28	        super(InferenceModel, self).__init__()
    29	
    30	        self.metric_name = metric_name
    31	
    32	        # ============ set metric properties ===========
    33	        self.lower_better = DEFAULT_CONFIGS[metric_name].get('lower_better', False)
    34	        self.metric_mode = DEFAULT_CONFIGS[metric_name].get('metric_mode', None)
    35	        self.score_range = DEFAULT_CONFIGS[metric_name].get('score_range', None)
    36	        if self.metric_mode is None:
    37	            self.metric_mode = kwargs.pop('metric_mode')
    38	        elif 'metric_mode' in kwargs:
    39	            kwargs.pop('metric_mode')
    40	
    41	        if device is None:
    42	            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    43	        else:
    44	            self.device = device
    45	
    46	        torch.backends.cudnn.deterministic = True
    47	        torch.backends.cudnn.benchmark = False
    48	
    49	        self.as_loss = as_loss
    50	        self.loss_weight = loss_weight
    51	        self.loss_reduction = loss_reduction
    52	        if metric_name == 'compare2score':
    53	            self.as_loss = True
    54	            self.loss_reduction = 'none'
    55	        # disable input range check when used as loss
    56	        self.check_input_range = check_input_range if not as_loss else False
    57	
    58	        # =========== define metric model ===============
    59	        net_opts = OrderedDict()
    60	        # load default setting first
    61	        if metric_name in DEFAULT_CONFIGS.keys():
    62	            default_opt = DEFAULT_CONFIGS[metric_name]['metric_opts']
    63	            net_opts.update(default_opt)
    64	        # then update with custom setting
    65	        net_opts.update(kwargs)
    66	        self.net = build_network(net_opts)
    67	        self.net = self.net.to(self.device)
    68	        self.net.eval()
    69	
    70	        self.seed = seed
    71	
    72	        self.dummy_param = torch.nn.Parameter(torch.empty(0)).to(self.device)
    73	        self.eps = 1e-6
    74	
    75	    def load_weights(self, weights_path, weight_keys='params'):
    76	        load_pretrained_network(self.net, weights_path, weight_keys=weight_keys)
    77	
    78	    def is_valid_input(self, x):
    79	        if x is not None:
    80	            assert isinstance(x, torch.Tensor), 'Input must be a torch.Tensor'
    81	            assert x.dim() == 4, 'Input must be 4D tensor (B, C, H, W)'
    82	            assert x.shape[1] in [1, 3], 'Input must be RGB or gray image'
    83	
    84	            if self.check_input_range:
    85	                assert x.min() > -self.eps and x.max() < 1 + self.eps, (
    86	                    f'Input must be normalized to [0, 1], but got min={x.min():.4f}, max={x.max():.4f}'
    87	                )
    88	
    89	    def forward(self, target, ref=None, **kwargs):
    90	        device = self.dummy_param.device
    91	
    92	        with torch.set_grad_enabled(self.as_loss):
    93	            if 'fid' in self.metric_name:
    94	                output = self.net(target, ref, device=device, **kwargs)
    95	            elif self.metric_name == 'inception_score':
    96	                output = self.net(target, device=device, **kwargs)
    97	            else:
    98	                if not torch.is_tensor(target):
    99	                    target = imread2tensor(target, rgb=True)
   100	                    target = target.unsqueeze(0)
   101	                    if self.metric_mode == 'FR':
   102	                        assert ref is not None, (
   103	                            'Please specify reference image for Full Reference metric'
   104	                        )
   105	                        ref = imread2tensor(ref, rgb=True)
   106	                        ref = ref.unsqueeze(0)
   107	                        self.is_valid_input(ref)
   108	
   109	                self.is_valid_input(target)
   110	
   111	                if self.metric_mode == 'FR':
   112	                    assert ref is not None, (
   113	                        'Please specify reference image for Full Reference metric'
   114	                    )
   115	                    output = self.net(target.to(device), ref.to(device), **kwargs)
   116	                elif self.metric_mode == 'NR':
   117	                    output = self.net(target.to(device), **kwargs)
   118	
   119	        if self.as_loss:
   120	            if isinstance(output, tuple):
   121	                output = output[0]
   122	            return weight_reduce_loss(output, self.loss_weight, self.loss_reduction)
   123	        else:
   124	            return output
    90	            'score_range': '0, 1',
    91	        },
    92	        'deepdc': {
    93	            'metric_opts': {
    94	                'type': 'DeepDC',
    95	            },
    96	            'metric_mode': 'FR',
    97	            'lower_better': True,
    98	            'score_range': '0, 1',
    99	        },
   100	        'ssim': {
   101	            'metric_opts': {
   102	                'type': 'SSIM',
   103	                'downsample': False,
   104	                'test_y_channel': True,
   105	            },
   106	            'metric_mode': 'FR',
   107	            'score_range': '0, 1',
   108	        },
   109	        'ssimc': {
   110	            'metric_opts': {
   111	                'type': 'SSIM',
   112	                'downsample': False,
   113	                'test_y_channel': False,
   114	            },
   115	            'metric_mode': 'FR',
   116	            'score_range': '0, 1',
   117	        },
   118	        'psnr': {
   119	            'metric_opts': {
   120	                'type': 'PSNR',
   121	                'test_y_channel': False,
   122	            },
   123	            'metric_mode': 'FR',
   124	            'score_range': '~0, ~40',
   125	        },
   126	        'psnry': {
   127	            'metric_opts': {
   128	                'type': 'PSNR',
   129	                'test_y_channel': True,
   130	            },
   131	            'metric_mode': 'FR',
   132	            'score_range': '~0, ~60',
   133	        },
   134	        'fsim': {
   135	            'metric_opts': {
   136	                'type': 'FSIM',
   137	                'chromatic': True,
   138	            },
   139	            'metric_mode': 'FR',
   140	            'score_range': '0, 1',
   141	        },
   142	        'ms_ssim': {
   143	            'metric_opts': {
   144	                'type': 'MS_SSIM',
   145	                'downsample': False,
   146	                'test_y_channel': True,
   147	                'is_prod': True,
   148	            },
   149	            'metric_mode': 'FR',
   150	            'score_range': '0, 1',
   151	        },
   152	        'vif': {
   153	            'metric_opts': {
   154	                'type': 'VIF',
   155	            },
   156	            'metric_mode': 'FR',
   157	            'score_range': '0, ~1',
   158	        },
   159	        'gmsd': {
   160	            'metric_opts': {
0.1.15
psnr training True False lossred mean mode FR net PSNR
psnry training True False lossred mean mode FR net PSNR
ssim training True False lossred mean mode FR net SSIM
ssimc training True False lossred mean mode FR net SSIM
Downloading: "https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/LPIPS_v0.1_alex-df73285e.pth" to /mnt/dataset1/jinlovespho/.cache/torch/hub/pyiqa/LPIPS_v0.1_alex-df73285e.pth

  0%|          | 0.00/5.87k [00:00<?, ?B/s]100%|██████████| 5.87k/5.87k [00:00<00:00, 12.2MB/s]
Loading pretrained model LPIPS from /mnt/dataset1/jinlovespho/.cache/torch/hub/pyiqa/LPIPS_v0.1_alex-df73285e.pth
lpips training True False lossred mean mode FR net LPIPS
Downloading: "https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/DISTS_weights-f5e65c96.pth" to /mnt/dataset1/jinlovespho/.cache/torch/hub/pyiqa/DISTS_weights-f5e65c96.pth

  0%|          | 0.00/12.0k [00:00<?, ?B/s]100%|██████████| 12.0k/12.0k [00:00<00:00, 17.5MB/s]
Loading pretrained model DISTS from /mnt/dataset1/jinlovespho/.cache/torch/hub/pyiqa/DISTS_weights-f5e65c96.pth
dists training True False lossred mean mode FR net DISTS
Downloading: "https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/musiq_koniq_ckpt-e95806b9.pth" to /mnt/dataset1/jinlovespho/.cache/torch/hub/pyiqa/musiq_koniq_ckpt-e95806b9.pth

  0%|          | 0.00/104M [00:00<?, ?B/s]  0%|          | 128k/104M [00:00<02:53, 624kB/s]  0%|          | 384k/104M [00:00<01:17, 1.40MB/s]  1%|          | 1.12M/104M [00:00<00:29, 3.63MB/s]  3%|▎         | 3.12M/104M [00:00<00:11, 9.30MB/s]  5%|▌         | 5.25M/104M [00:00<00:07, 13.4MB/s]  7%|▋         | 7.62M/104M [00:00<00:05, 16.9MB/s] 10%|▉         | 9.88M/104M [00:00<00:05, 18.6MB/s] 12%|█▏        | 12.1M/104M [00:00<00:04, 19.9MB/s] 14%|█▍        | 14.4M/104M [00:01<00:04, 21.0MB/s] 16%|█▌        | 16.8M/104M [00:01<00:04, 22.0MB/s] 18%|█▊        | 19.1M/104M [00:01<00:03, 22.7MB/s] 21%|██        | 21.6M/104M [00:01<00:03, 23.4MB/s] 23%|██▎       | 24.1M/104M [00:01<00:03, 23.9MB/s] 26%|██▌       | 26.5M/104M [00:01<00:03, 24.2MB/s] 28%|██▊       | 29.0M/104M [00:01<00:03, 24.5MB/s] 30%|███       | 31.5M/104M [00:01<00:03, 25.0MB/s] 33%|███▎      | 34.0M/104M [00:01<00:02, 25.0MB/s] 35%|███▌      | 36.8M/104M [00:01<00:02, 25.3MB/s] 38%|███▊      | 39.4M/104M [00:02<00:02, 25.9MB/s] 41%|████      | 42.0M/104M [00:02<00:02, 26.4MB/s] 43%|████▎     | 44.6M/104M [00:02<00:02, 26.6MB/s] 46%|████▌     | 47.5M/104M [00:02<00:02, 26.9MB/s] 49%|████▊     | 50.2M/104M [00:02<00:02, 27.2MB/s] 51%|█████▏    | 53.1M/104M [00:02<00:01, 27.6MB/s] 54%|█████▍    | 56.0M/104M [00:02<00:01, 28.2MB/s] 57%|█████▋    | 58.9M/104M [00:02<00:01, 28.7MB/s] 60%|█████▉    | 61.9M/104M [00:02<00:01, 29.3MB/s] 63%|██████▎   | 64.9M/104M [00:02<00:01, 30.0MB/s] 65%|██████▌   | 67.8M/104M [00:03<00:01, 30.0MB/s] 68%|██████▊   | 70.9M/104M [00:03<00:01, 30.6MB/s] 71%|███████▏  | 73.9M/104M [00:03<00:01, 30.8MB/s] 74%|███████▍  | 77.0M/104M [00:03<00:00, 31.3MB/s] 77%|███████▋  | 80.0M/104M [00:03<00:00, 31.3MB/s] 80%|████████  | 83.1M/104M [00:03<00:00, 31.7MB/s] 83%|████████▎ | 86.2M/104M [00:03<00:00, 31.5MB/s] 86%|████████▋ | 89.5M/104M [00:03<00:00, 32.0MB/s] 89%|████████▉ | 92.6M/104M [00:03<00:00, 32.0MB/s] 93%|█████████▎| 96.0M/104M [00:04<00:00, 32.6MB/s] 96%|█████████▌| 99.1M/104M [00:04<00:00, 32.4MB/s] 99%|█████████▉| 103M/104M [00:04<00:00, 33.5MB/s] 100%|██████████| 104M/104M [00:04<00:00, 25.5MB/s]
Loading pretrained model MUSIQ from /mnt/dataset1/jinlovespho/.cache/torch/hub/pyiqa/musiq_koniq_ckpt-e95806b9.pth
musiq training True False lossred mean mode NR net MUSIQ
Downloading: "https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/niqe_modelparameters.mat" to /mnt/dataset1/jinlovespho/.cache/torch/hub/pyiqa/niqe_modelparameters.mat

  0%|          | 0.00/8.15k [00:00<?, ?B/s]100%|██████████| 8.15k/8.15k [00:00<00:00, 22.9MB/s]
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/timm/models/layers/__init__.py:48: FutureWarning: Importing from timm.models.layers is deprecated, please import via timm.layers
  warnings.warn(f"Importing from {__name__} is deprecated, please import via timm.layers", FutureWarning)
  0%|          | 0.00/518M [00:00<?, ?B/s]niqe training True False lossred mean mode NR net NIQE
Downloading: "https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/ckpt_koniq10k.pt" to /mnt/dataset1/jinlovespho/.cache/torch/hub/pyiqa/ckpt_koniq10k.pt

  0%|          | 128k/518M [00:00<14:18, 633kB/s]  0%|          | 384k/518M [00:00<06:30, 1.39MB/s]  0%|          | 1.12M/518M [00:00<02:28, 3.64MB/s]  1%|          | 3.12M/518M [00:00<00:58, 9.29MB/s]  1%|          | 5.25M/518M [00:00<00:40, 13.3MB/s]  1%|▏         | 7.50M/518M [00:00<00:32, 16.3MB/s]  2%|▏         | 9.88M/518M [00:00<00:28, 18.8MB/s]  2%|▏         | 12.1M/518M [00:00<00:26, 20.0MB/s]  3%|▎         | 14.5M/518M [00:01<00:24, 21.3MB/s]  3%|▎         | 16.6M/518M [00:01<00:24, 21.5MB/s]  4%|▎         | 19.0M/518M [00:01<00:23, 22.5MB/s]  4%|▍         | 21.4M/518M [00:01<00:22, 23.0MB/s]  5%|▍         | 23.8M/518M [00:01<00:22, 23.4MB/s]  5%|▌         | 26.1M/518M [00:01<00:21, 23.6MB/s]  6%|▌         | 28.5M/518M [00:01<00:21, 24.0MB/s]  6%|▌         | 31.0M/518M [00:01<00:21, 24.3MB/s]  6%|▋         | 33.4M/518M [00:01<00:20, 24.5MB/s]  7%|▋         | 35.9M/518M [00:01<00:20, 24.9MB/s]  7%|▋         | 38.4M/518M [00:02<00:20, 24.9MB/s]  8%|▊         | 41.0M/518M [00:02<00:19, 25.5MB/s]  8%|▊         | 43.5M/518M [00:02<00:19, 25.2MB/s]  9%|▉         | 46.0M/518M [00:02<00:19, 25.3MB/s]  9%|▉         | 48.8M/518M [00:02<00:18, 26.1MB/s] 10%|▉         | 51.2M/518M [00:02<00:18, 26.1MB/s] 10%|█         | 53.9M/518M [00:02<00:18, 26.5MB/s] 11%|█         | 56.5M/518M [00:02<00:18, 26.7MB/s] 11%|█▏        | 59.4M/518M [00:02<00:17, 27.7MB/s] 12%|█▏        | 62.1M/518M [00:02<00:17, 27.3MB/s] 13%|█▎        | 65.1M/518M [00:03<00:16, 28.5MB/s] 13%|█▎        | 68.0M/518M [00:03<00:16, 28.8MB/s] 14%|█▎        | 70.9M/518M [00:03<00:16, 29.2MB/s] 14%|█▍        | 73.9M/518M [00:03<00:15, 29.8MB/s] 15%|█▍        | 76.8M/518M [00:03<00:15, 29.2MB/s] 15%|█▌        | 80.0M/518M [00:03<00:15, 30.5MB/s] 16%|█▌        | 83.0M/518M [00:03<00:15, 30.0MB/s] 17%|█▋        | 86.2M/518M [00:03<00:14, 31.0MB/s] 17%|█▋        | 89.2M/518M [00:03<00:14, 30.9MB/s] 18%|█▊        | 92.5M/518M [00:04<00:14, 31.7MB/s] 18%|█▊        | 95.6M/518M [00:04<00:14, 30.5MB/s] 19%|█▉        | 98.6M/518M [00:04<00:14, 30.2MB/s] 20%|█▉        | 102M/518M [00:04<00:15, 28.9MB/s]  20%|██        | 104M/518M [00:04<00:15, 27.8MB/s] 21%|██        | 107M/518M [00:04<00:16, 26.0MB/s] 21%|██▏       | 110M/518M [00:04<00:15, 27.0MB/s] 22%|██▏       | 113M/518M [00:04<00:15, 26.8MB/s] 22%|██▏       | 115M/518M [00:04<00:16, 25.8MB/s] 23%|██▎       | 118M/518M [00:05<00:16, 25.2MB/s] 23%|██▎       | 120M/518M [00:05<00:16, 25.4MB/s] 24%|██▎       | 123M/518M [00:05<00:17, 24.3MB/s] 24%|██▍       | 125M/518M [00:05<00:17, 24.2MB/s] 25%|██▍       | 128M/518M [00:05<00:16, 24.3MB/s] 25%|██▌       | 131M/518M [00:05<00:15, 26.3MB/s] 26%|██▌       | 133M/518M [00:05<00:15, 25.6MB/s] 26%|██▌       | 136M/518M [00:05<00:15, 25.5MB/s] 27%|██▋       | 138M/518M [00:05<00:15, 25.4MB/s] 27%|██▋       | 141M/518M [00:05<00:15, 26.3MB/s] 28%|██▊       | 144M/518M [00:06<00:14, 26.6MB/s] 28%|██▊       | 146M/518M [00:06<00:14, 26.8MB/s] 29%|██▊       | 149M/518M [00:06<00:14, 26.6MB/s] 29%|██▉       | 152M/518M [00:06<00:14, 25.9MB/s] 30%|██▉       | 155M/518M [00:06<00:13, 28.4MB/s] 31%|███       | 158M/518M [00:06<00:12, 30.4MB/s] 31%|███       | 162M/518M [00:06<00:11, 32.2MB/s] 32%|███▏      | 166M/518M [00:06<00:10, 34.6MB/s] 33%|███▎      | 169M/518M [00:06<00:10, 35.8MB/s] 33%|███▎      | 173M/518M [00:07<00:10, 34.7MB/s] 34%|███▍      | 176M/518M [00:07<00:10, 34.9MB/s] 35%|███▍      | 180M/518M [00:07<00:10, 35.0MB/s] 35%|███▌      | 184M/518M [00:07<00:09, 36.4MB/s] 36%|███▌      | 187M/518M [00:07<00:09, 35.4MB/s] 37%|███▋      | 190M/518M [00:07<00:09, 35.5MB/s] 37%|███▋      | 194M/518M [00:07<00:09, 35.3MB/s] 38%|███▊      | 197M/518M [00:07<00:09, 35.0MB/s] 39%|███▊      | 201M/518M [00:07<00:09, 35.0MB/s] 39%|███▉      | 204M/518M [00:07<00:09, 34.4MB/s] 40%|████      | 208M/518M [00:08<00:09, 34.6MB/s] 41%|████      | 211M/518M [00:08<00:09, 32.8MB/s] 41%|████▏     | 214M/518M [00:08<00:10, 30.9MB/s] 42%|████▏     | 217M/518M [00:08<00:10, 28.7MB/s] 42%|████▏     | 220M/518M [00:08<00:11, 28.4MB/s] 43%|████▎     | 223M/518M [00:08<00:11, 27.5MB/s] 44%|████▎     | 226M/518M [00:08<00:11, 27.0MB/s] 44%|████▍     | 228M/518M [00:08<00:11, 26.1MB/s] 45%|████▍     | 231M/518M [00:08<00:11, 26.5MB/s] 45%|████▌     | 234M/518M [00:09<00:11, 25.8MB/s] 46%|████▌     | 236M/518M [00:09<00:11, 26.7MB/s] 46%|████▌     | 239M/518M [00:09<00:11, 25.8MB/s] 47%|████▋     | 242M/518M [00:09<00:10, 27.5MB/s] 47%|████▋     | 246M/518M [00:09<00:09, 30.8MB/s] 48%|████▊     | 250M/518M [00:09<00:08, 31.8MB/s] 49%|████▉     | 254M/518M [00:09<00:07, 35.3MB/s] 50%|████▉     | 258M/518M [00:09<00:07, 37.1MB/s] 50%|█████     | 262M/518M [00:09<00:07, 38.0MB/s] 51%|█████     | 266M/518M [00:10<00:06, 38.7MB/s] 52%|█████▏    | 269M/518M [00:10<00:06, 38.2MB/s] 53%|█████▎    | 273M/518M [00:10<00:06, 37.9MB/s] 53%|█████▎    | 277M/518M [00:10<00:06, 37.9MB/s] 54%|█████▍    | 280M/518M [00:10<00:06, 37.9MB/s] 55%|█████▍    | 284M/518M [00:10<00:06, 37.1MB/s] 56%|█████▌    | 288M/518M [00:10<00:06, 35.8MB/s] 56%|█████▌    | 291M/518M [00:10<00:06, 34.4MB/s] 57%|█████▋    | 294M/518M [00:11<00:12, 19.0MB/s] 57%|█████▋    | 298M/518M [00:11<00:10, 21.2MB/s] 58%|█████▊    | 302M/518M [00:11<00:08, 25.5MB/s] 59%|█████▉    | 306M/518M [00:11<00:07, 29.4MB/s] 60%|█████▉    | 310M/518M [00:11<00:07, 30.9MB/s] 61%|██████    | 314M/518M [00:11<00:06, 34.2MB/s] 61%|██████▏   | 318M/518M [00:11<00:05, 36.6MB/s] 62%|██████▏   | 322M/518M [00:11<00:05, 38.3MB/s] 63%|██████▎   | 326M/518M [00:12<00:05, 39.3MB/s] 64%|██████▎   | 330M/518M [00:12<00:05, 39.2MB/s] 65%|██████▍   | 334M/518M [00:12<00:04, 39.9MB/s] 65%|██████▌   | 338M/518M [00:12<00:04, 41.0MB/s] 66%|██████▌   | 343M/518M [00:12<00:04, 42.2MB/s] 67%|██████▋   | 347M/518M [00:12<00:04, 41.7MB/s] 68%|██████▊   | 351M/518M [00:12<00:04, 41.4MB/s] 69%|██████▊   | 355M/518M [00:12<00:04, 42.2MB/s] 69%|██████▉   | 360M/518M [00:12<00:03, 42.6MB/s] 70%|███████   | 364M/518M [00:12<00:03, 42.5MB/s] 71%|███████   | 368M/518M [00:13<00:03, 42.6MB/s] 72%|███████▏  | 372M/518M [00:13<00:03, 42.6MB/s] 73%|███████▎  | 376M/518M [00:13<00:03, 42.1MB/s] 73%|███████▎  | 380M/518M [00:13<00:03, 39.9MB/s] 74%|███████▍  | 384M/518M [00:13<00:03, 39.0MB/s] 75%|███████▍  | 388M/518M [00:13<00:03, 38.6MB/s] 76%|███████▌  | 392M/518M [00:13<00:03, 38.7MB/s] 76%|███████▋  | 395M/518M [00:13<00:03, 38.6MB/s] 77%|███████▋  | 399M/518M [00:13<00:03, 36.2MB/s] 78%|███████▊  | 403M/518M [00:14<00:03, 34.7MB/s] 78%|███████▊  | 406M/518M [00:14<00:03, 33.4MB/s] 79%|███████▉  | 409M/518M [00:14<00:03, 33.3MB/s] 80%|███████▉  | 413M/518M [00:14<00:03, 34.5MB/s] 80%|████████  | 416M/518M [00:14<00:03, 34.3MB/s] 81%|████████  | 420M/518M [00:14<00:03, 33.6MB/s] 82%|████████▏ | 423M/518M [00:14<00:02, 34.0MB/s] 82%|████████▏ | 426M/518M [00:14<00:02, 33.0MB/s] 83%|████████▎ | 430M/518M [00:14<00:02, 33.7MB/s] 84%|████████▎ | 433M/518M [00:15<00:02, 33.8MB/s] 84%|████████▍ | 436M/518M [00:15<00:02, 33.0MB/s] 85%|████████▍ | 440M/518M [00:15<00:02, 33.5MB/s] 86%|████████▌ | 444M/518M [00:15<00:02, 35.1MB/s] 86%|████████▋ | 447M/518M [00:15<00:02, 36.4MB/s] 87%|████████▋ | 452M/518M [00:15<00:01, 38.6MB/s] 88%|████████▊ | 456M/518M [00:15<00:01, 40.1MB/s] 89%|████████▊ | 460M/518M [00:15<00:01, 40.2MB/s] 89%|████████▉ | 464M/518M [00:15<00:01, 39.7MB/s] 90%|█████████ | 468M/518M [00:15<00:01, 39.9MB/s] 91%|█████████ | 471M/518M [00:16<00:01, 38.1MB/s] 92%|█████████▏| 475M/518M [00:16<00:01, 38.3MB/s] 92%|█████████▏| 479M/518M [00:16<00:01, 39.2MB/s] 93%|█████████▎| 483M/518M [00:16<00:00, 39.7MB/s] 94%|█████████▍| 487M/518M [00:16<00:00, 39.9MB/s] 95%|█████████▍| 491M/518M [00:16<00:00, 39.5MB/s] 95%|█████████▌| 495M/518M [00:16<00:00, 36.6MB/s] 96%|█████████▌| 498M/518M [00:16<00:00, 36.3MB/s] 97%|█████████▋| 502M/518M [00:16<00:00, 36.6MB/s] 98%|█████████▊| 506M/518M [00:16<00:00, 36.7MB/s] 98%|█████████▊| 509M/518M [00:17<00:00, 37.2MB/s] 99%|█████████▉| 513M/518M [00:17<00:00, 37.1MB/s]100%|█████████▉| 517M/518M [00:17<00:00, 36.5MB/s]100%|██████████| 518M/518M [00:17<00:00, 31.3MB/s]
Loading pretrained model MANIQA from /mnt/dataset1/jinlovespho/.cache/torch/hub/pyiqa/ckpt_koniq10k.pt
maniqa training True False lossred mean mode NR net MANIQA

exec
/bin/bash -lc "rg -n 'NaN|Infinity|-Infinity' /mnt/sdf/hyunbin/LoopedVOSR/eval -g '*.json' -g '*.jsonl' | sed -n '1,120p'; find /mnt/sdf/hyunbin/LoopedVOSR/eval -name '*.summary.json' -print0 | xargs -0 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python - <<'PY'
# stdin unavailable with heredoc, intentionally no-op
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
find: ‘standard output’: Broken pipe
find: write error

exec
/bin/bash -lc "rg -n \"cfg_scale|RealSR|ScreenSR|inference_vosr.py\" README.md inference_vosr.py ../plan.md stage0/teacher_gap.py | sed -n '1,220p'; git show HEAD:README.md | nl -ba | sed -n '150,260p'; git show HEAD:inference_vosr.py | nl -ba | sed -n '300,455p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 13ms:
stage0/teacher_gap.py:3:Teacher sampling is the shared VOSR.sample_multistep_fm, as inference_vosr.py calls it, with the
stage0/teacher_gap.py:4:teacher built with auxiliary_time_cond=False (as inference_vosr.py does). Guidance notes from
stage0/teacher_gap.py:6:  * inference_vosr.py's effective cfg_scale is its CLI value (default 2.0; args.json also 2.0).
stage0/teacher_gap.py:7:    The README's benchmark presets are -0.5 (RealSR) and 0.5 (ScreenSR). Default here: --cfg_scale 0.5.
stage0/teacher_gap.py:33:    p.add_argument('--cfg_scale', type=float, default=0.5)
stage0/teacher_gap.py:44:    tvosr = VOSR(time_dist=targs.time_dist, cfg_ratio=targs.cfg_ratio, cfg_scale=a.cfg_scale,
stage0/teacher_gap.py:73:    out = {'student': tag, 'teacher': ttag, 'teacher_steps': a.teacher_steps, 'cfg_scale': a.cfg_scale,
README.md:16:[![ScreenSR-ModelScope](https://img.shields.io/badge/ScreenSR-ModelScope-0EA5E9.svg)](https://modelscope.cn/datasets/LULALULALU/ScreenSR)
README.md:17:[![ScreenSR-HuggingFace](https://img.shields.io/badge/ScreenSR-HuggingFace-FFB000.svg)](https://huggingface.co/datasets/CSWRY/ScreenSR)
README.md:57:- 2026.04.10 Public release: training and inference code, [pretrained checkpoints](https://modelscope.cn/models/LULALULALU/VOSR_CKPT), bundled VAE / decoder assets, and the [ScreenSR](https://modelscope.cn/datasets/LULALULALU/ScreenSR) benchmark. Setup and file layout: [Preparation](#preparation); commands: [Training](#training) and [Inference](#inference).
README.md:131:Download the [ScreenSR benchmark from ModelScope](https://modelscope.cn/datasets/LULALULALU/ScreenSR) or [Hugging Face](https://huggingface.co/datasets/CSWRY/ScreenSR), place it wherever you like, and then point `-i` to that folder when running inference.
README.md:133:[ScreenSR](https://modelscope.cn/datasets/LULALULALU/ScreenSR) is a real-world paired benchmark for generative SR, built with a screen re-photography pipeline. It provides cleaner references, more diverse content, and broader variation in scenes and scales than existing real-world paired SR benchmarks.
README.md:136:  <img src="assets/montage_13x10_256px.jpg" alt="ScreenSR benchmark montage" width="100%">
README.md:138:<p align="center"><em>Thumbnail montage of the ScreenSR benchmark, covering diverse scenes, subjects, and multilingual text.</em></p>
README.md:197:- `--cfg_scale` - Higher values tend to emphasize fidelity to the condition; lower values give more generative freedom. The sweet spot depends on input degradation strength. In our experiments, roughly `-0.5` to `2` is a usable range; `0.5` is a practical default.
README.md:200:Benchmark presets (multi-step): for apples-to-apples evaluation we use `--cfg_scale -0.5` on RealSR and `--cfg_scale 0.5` on [ScreenSR](https://modelscope.cn/datasets/LULALULALU/ScreenSR).
README.md:203:# Inputs under preset/datasets/inp_data follow RealSR-style evaluation; use --cfg_scale -0.5 (see benchmark presets above).
README.md:206:python inference_vosr.py \
README.md:213:python inference_vosr.py \
README.md:244:- Multi-step (`inference_vosr.py`): `--infer_steps` (default `25`), `--cfg_scale`, `--weak_cond_strength_aelq` (see above).
../plan.md:70:| RealSR | 25.42 | 0.7220 | 0.2856 | 0.2110 | 69.78 |
../plan.md:72:| ScreenSR | 21.94 | 0.6142 | 0.2198 | 0.1405 | 71.93 |
../plan.md:168:- **Benchmarks:** RealSR, LSDIR-val (250 images) and ScreenSR (130 pairs), ×4, 512² crops, no tiling, following VOSR's protocol.
../plan.md:185:- [ ] Whether RealSR, LSDIR-val and ScreenSR test sets and VOSR's metric code are available.
../plan.md:211:- **Secondary benchmarks:** RealSR (`/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128`) and ScreenSR (`data/ScreenSR`). LSDIR-val is dropped: it is not on this machine.
../plan.md:218:- [x] **Flags:** the released `args.json` files carry no `auxiliary_time_cond`. The inference script defaults it to true for the student; the training script builds the teacher with false. Student: `distill_type: rcgm`, `cfg_scale: 0.5`, window 0–1, `weak_cond_strength_aelq: 0.1`. Teacher `cfg_scale: 2.0`.
../plan.md:240:- **Post-processing:** stage 0 runs the released student on RealSR with and without the wavelet colour fix, and with PSNR/SSIM on the Y channel and on RGB. The combination closest to section 4's RealSR row is locked for every later evaluation.
../plan.md:241:- **Reproduction tolerance:** RealSR PSNR within 0.3 dB, LPIPS within 0.01, MUSIQ within 1.0 of section 4. ScreenSR the same. Outside that, stop.
../plan.md:264:Released `VOSR_0.5B_os`, seed 0, one step, through `eval_looped.py`. The pipeline is pixel-identical to the unmodified released script on 8 RealSR images (max difference 0).
../plan.md:268:| RealSR | Paper | 25.42 | 0.7220 | 0.2856 | 0.2110 | 69.78 |
../plan.md:269:| RealSR | light decoder, adain | 25.23 | 0.7196 | 0.2845 | 0.2088 | 69.78 |
../plan.md:270:| RealSR | light decoder, wavelet | 24.84 | 0.7117 | 0.2878 | 0.2106 | 69.91 |
../plan.md:271:| RealSR | light decoder, no fix | 24.44 | 0.7112 | 0.2862 | 0.2087 | 69.95 |
../plan.md:272:| ScreenSR | Paper | 21.94 | 0.6142 | 0.2198 | 0.1405 | 71.93 |
../plan.md:273:| ScreenSR | light decoder, adain | 21.89 | 0.6127 | 0.2216 | 0.1421 | 72.04 |
../plan.md:274:| ScreenSR | light decoder, wavelet | 21.88 | 0.6129 | 0.2155 | 0.1373 | 72.07 |
../plan.md:278:- **Notes:** the released script's default is wavelet, which leaves RealSR PSNR 0.58 dB low. ScreenSR is evaluated at scale 1 (its LR images are already 512²). VAE posterior sample versus mode makes no difference to 4 decimals.
inference_vosr.py:253:    cfg_scale = vosr_model.cfg_scale
inference_vosr.py:289:                        u_tile = d_weak + cfg_scale * (d_cond - d_weak)
inference_vosr.py:323:    parser.add_argument('--cfg_scale', type=float, default=2.0)
inference_vosr.py:442:        cfg_scale=args.cfg_scale,
   150	
   151	```bash
   152	# VOSR-0.5B
   153	torchrun --nproc_per_node=8 train_vosr.py --config configs/train_yml/multi_step/VOSR_0.5B.yml
   154	
   155	# VOSR-1.4B
   156	torchrun --nproc_per_node=8 train_vosr.py --config configs/train_yml/multi_step/VOSR_1.4B.yml
   157	```
   158	
   159	### One-step Distillation
   160	
   161	Requires a trained multi-step teacher checkpoint. Set `teacher_ckpt` and `pretrained_ckpt` in the YAML config.
   162	
   163	```bash
   164	# VOSR-0.5B one-step
   165	torchrun --nproc_per_node=8 train_vosr_distill.py --config configs/train_yml/one_step/VOSR_0.5B.yml
   166	
   167	# VOSR-1.4B one-step
   168	torchrun --nproc_per_node=8 train_vosr_distill.py --config configs/train_yml/one_step/VOSR_1.4B.yml
   169	```
   170	
   171	---
   172	
   173	<a id="inference"></a>
   174	## &#x1F50D; Inference
   175	
   176	Single-GPU inference. 
   177	
   178	### VOSR 2.0 one-step (default)
   179	
   180	VOSR 2.0 is the default one-step model (1.4B DiT, vision-only, with improved fine-structure restoration).
   181	
   182	```bash
   183	# VOSR2-1.4B one-step
   184	python inference_vosr_onestep.py \
   185	    -c preset/ckpts/VOSR2 \
   186	    -i preset/datasets/inp_data \
   187	    -o preset/results \
   188	    -u 4
   189	```
   190	
   191	### Multi-step models
   192	
   193	Multi-step sampling defaults to **25 steps** (`--infer_steps`, default 25). Override if you need fewer or more function evaluations.
   194	
   195	Two knobs mainly affect the trade-off between faithfulness to the LR input and generative detail (both can be set via CLI to override `args.json`):
   196	
   197	- `--cfg_scale` - Higher values tend to emphasize fidelity to the condition; lower values give more generative freedom. The sweet spot depends on input degradation strength. In our experiments, roughly `-0.5` to `2` is a usable range; `0.5` is a practical default.
   198	- `--weak_cond_strength_aelq` - During training this is sampled uniformly in `[0.05, 0.25]` so the checkpoint supports a wide range at inference via the same flag (smaller -> more generative, larger -> more faithful). Default `0.1`.
   199	
   200	Benchmark presets (multi-step): for apples-to-apples evaluation we use `--cfg_scale -0.5` on RealSR and `--cfg_scale 0.5` on [ScreenSR](https://modelscope.cn/datasets/LULALULALU/ScreenSR).
   201	
   202	```bash
   203	# Inputs under preset/datasets/inp_data follow RealSR-style evaluation; use --cfg_scale -0.5 (see benchmark presets above).
   204	
   205	# VOSR-0.5B multi-step (25 steps)
   206	python inference_vosr.py \
   207	    -c preset/ckpts/VOSR_0.5B_ms \
   208	    -i preset/datasets/inp_data \
   209	    -o preset/results \
   210	    -u 4
   211	
   212	# VOSR-1.4B multi-step (25 steps)
   213	python inference_vosr.py \
   214	    -c preset/ckpts/VOSR_1.4B_ms \
   215	    -i preset/datasets/inp_data \
   216	    -o preset/results \
   217	    -u 4
   218	```
   219	
   220	### One-step models
   221	
   222	One-step models use `--infer_steps` with default `1` (typical for distilled checkpoints).
   223	
   224	```bash
   225	# VOSR-0.5B one-step
   226	python inference_vosr_onestep.py \
   227	    -c preset/ckpts/VOSR_0.5B_os \
   228	    -i preset/datasets/inp_data \
   229	    -o preset/results \
   230	    -u 4
   231	
   232	# VOSR-1.4B one-step
   233	python inference_vosr_onestep.py \
   234	    -c preset/ckpts/VOSR_1.4B_os \
   235	    -i preset/datasets/inp_data \
   236	    -o preset/results \
   237	    -u 4
   238	```
   239	
   240	### Common arguments
   241	
   242	`-c` checkpoint path, `-i` input image or folder, `-o` output directory, `-u` upscale factor. Outputs are saved as **PNG directly into the `-o` folder**; color alignment defaults to `wavelet` (`--align_method wavelet|adain|nofix`).
   243	
   244	- Multi-step (`inference_vosr.py`): `--infer_steps` (default `25`), `--cfg_scale`, `--weak_cond_strength_aelq` (see above).
   245	- One-step (`inference_vosr_onestep.py`): `--infer_steps` (default `1`).
   246	- Both: `--posterior_mode` / `--no-posterior_mode` — deterministic VAE latent (`latent_dist.mode()`) is the default, for reproducible results and seam-free tiled inference.
   247	
   248	### Tiled inference for large images
   249	
   250	Large images are tiled in latent space to bound GPU memory:
   251	
   252	- `--tile_size 512` — DiT tile size in pixels (default `0` = disabled). Use for large images; overlapping tiles are Gaussian-blended.
   253	- `--vae_tile_size 1024` — VAE encoder/decoder tile size in pixels (default `0` = full-image VAE). The Qwen VAE attention is O(N)-memory, so full-image encode/decode already fits up to ~8K inputs; VAE tiling is only needed for extreme sizes.
   254	- `--vae_tile_overlap` — VAE tile overlap (default: follows `--tile_overlap`).
   255	
   256	```bash
   257	# VOSR-1.4B one-step on a large image with DiT + VAE tiling
   258	python inference_vosr_onestep.py \
   259	    -c preset/ckpts/VOSR_1.4B_os \
   260	    -i large_input.png \
   300	        return decode_dispatch(vae, z, args, latents_mean, latents_std, light_decoder)
   301	
   302	
   303	def main():
   304	    parser = argparse.ArgumentParser()
   305	    parser.add_argument('--checkpoint', '-c', type=str, required=True)
   306	    parser.add_argument('--input_image', '-i', type=str, required=True)
   307	    parser.add_argument('--output_dir', '-o', type=str, required=True)
   308	    parser.add_argument("--upscale", '-u', type=int, default=4)
   309	    parser.add_argument("--process_size", type=int, default=512)
   310	    parser.add_argument("--align_method", type=str, choices=['wavelet', 'adain', 'nofix'], default='wavelet')
   311	    parser.add_argument("--tile_size", type=int, default=0, help='Tile size for diffusion inference (0 to disable)')
   312	    parser.add_argument("--tile_overlap", type=int, default=4)
   313	    parser.add_argument('--vae_tile_size', type=int, default=None,
   314	                        help='VAE tile size in pixels for tiled encode/decode (default 0 = full-image VAE; '
   315	                             'the 4D-attention fix makes full VAE fit up to ~8K, so tiling is only for '
   316	                             'extreme sizes).')
   317	    parser.add_argument('--vae_tile_overlap', type=int, default=None,
   318	                        help='VAE tile overlap in pixels (default: follow --tile_overlap).')
   319	    parser.add_argument('--posterior_mode', action=argparse.BooleanOptionalAction, default=True,
   320	                        help='Deterministic VAE latent (latent_dist.mode()) instead of .sample() '
   321	                             '(needed for seam-free tiled encode).')
   322	    parser.add_argument('--infer_steps', type=int, default=25)
   323	    parser.add_argument('--cfg_scale', type=float, default=2.0)
   324	    parser.add_argument('--weak_cond_strength_aelq', type=float, default=0.10)
   325	    parser.add_argument('--seed', type=int, default=42)
   326	    parser.add_argument('--force_rerun', action='store_true')
   327	    parser.add_argument('--config', type=str, default='')
   328	
   329	    temp_args, _ = parser.parse_known_args()
   330	    args = load_config_with_cli(temp_args.checkpoint, parser)
   331	
   332	    if args.infer_steps is None:
   333	        args.infer_steps = 25
   334	    # vae_tile_size stays None (-> full-image VAE) by default; only explicit
   335	    # --vae_tile_size N enables tiled VAE for extreme (>~8K) inputs.
   336	
   337	    image_paths = list_lq_images(args.input_image)
   338	    if not image_paths:
   339	        print("No LQ images found. Exit.")
   340	        return
   341	
   342	    # Output goes directly into the user-specified -o folder (no tag sub-dir).
   343	    out_dir = args.output_dir
   344	
   345	    if (
   346	        not getattr(args, 'force_rerun', False)
   347	        and not os.environ.get('INFER_NO_SKIP', '').lower() in ('1', 'true', 'yes')
   348	        and all_expected_outputs_exist(image_paths, [out_dir])
   349	    ):
   350	        print(f"Skip: all {len(image_paths)} outputs already exist. Use --force_rerun to override.")
   351	        return
   352	
   353	    seed = args.seed
   354	    torch.manual_seed(seed)
   355	    torch.cuda.manual_seed_all(seed)
   356	    np.random.seed(seed)
   357	
   358	    device = "cuda" if torch.cuda.is_available() else "cpu"
   359	    accelerator = _inference_accelerator_stub()
   360	    print(f"Loading model from {args.checkpoint}...")
   361	
   362	    # 1. Load VAE
   363	    ae_path = getattr(args, 'ae_path', QWEN_AE_PATH if args.ae_type == 'qwen' else SD2_AE_PATH)
   364	    if args.ae_type == "qwen":
   365	        from models.qwenimage_vae2d import AutoencoderKLQwenImage2D
   366	        vae = AutoencoderKLQwenImage2D.from_pretrained(ae_path)
   367	    elif args.ae_type == "sd2":
   368	        from diffusers import AutoencoderKL
   369	        vae = AutoencoderKL.from_pretrained(ae_path, subfolder="vae")
   370	    vae.to(device).eval()
   371	
   372	    # 2. Load LightDecoder (sd2 only)
   373	    light_decoder = None
   374	    if args.ae_type == 'sd2':
   375	        print(f"Loading LightDecoder from {SD2_LWDECODER_PATH}...")
   376	        ckpt = torch.load(SD2_LWDECODER_PATH, map_location="cpu")
   377	        dec_config = ckpt["config"]
   378	        light_decoder = LightDecoder(
   379	            in_channels=dec_config["in_channels"],
   380	            out_channels=dec_config["out_channels"],
   381	            block_out_channels=tuple(dec_config["block_out_channels"]),
   382	            layers_per_block=dec_config["layers_per_block"],
   383	        )
   384	        light_decoder.load_state_dict(ckpt["model_state_dict"])
   385	        light_decoder.to(device).eval()
   386	
   387	    # 3. Load Vision Encoder (dinov2)
   388	    venc = load_dinov2(args, device)
   389	
   390	    # 4. Load DiT Model
   391	    base_channel = 4 if args.ae_type == 'sd2' else 16
   392	    model = LightningDiT(
   393	        input_size=args.resolution // 8,
   394	        patch_size=args.patch_size,
   395	        in_channels=2 * base_channel,
   396	        out_channels=base_channel,
   397	        hidden_size=args.dim,
   398	        depth=args.depth,
   399	        num_heads=args.num_heads,
   400	        mlp_ratio=args.mlp_ratio,
   401	        z_dims=args.enc_dim,
   402	        encdim_ratio=args.encdim_ratio,
   403	        auxiliary_time_cond=False,
   404	        use_qknorm=args.use_qknorm,
   405	        use_swiglu=args.use_swiglu,
   406	        use_rope=args.use_rope,
   407	        use_rmsnorm=args.use_rmsnorm,
   408	        wo_shift=args.wo_shift,
   409	        num_fused_layers=len(args.layer_dinov2b_list),
   410	    )
   411	
   412	    search_dirs = [
   413	        os.path.join(args.checkpoint, "clean_weights"),
   414	        os.path.join(args.checkpoint, "checkpoints"),
   415	        args.checkpoint,
   416	    ]
   417	    weight_path = None
   418	    for d in search_dirs:
   419	        for name in ("ema_model.safetensors", "model.safetensors"):
   420	            candidate = os.path.join(d, name)
   421	            if os.path.isfile(candidate):
   422	                weight_path = candidate
   423	                break
   424	        if weight_path:
   425	            break
   426	    if weight_path is None:
   427	        hits = glob.glob(os.path.join(args.checkpoint, "**/*.safetensors"), recursive=True)
   428	        if not hits:
   429	            raise FileNotFoundError(f"No .safetensors found under {args.checkpoint}")
   430	        weight_path = hits[0]
   431	
   432	    print(f"Loading weights from {weight_path}")
   433	    state_dict = load_file(weight_path) if weight_path.endswith(".safetensors") else torch.load(weight_path, map_location="cpu")
   434	    model.load_state_dict(state_dict, strict=False)
   435	    model.to(device).eval()
   436	    model.forward = model.forward_flexible
   437	
   438	    # 5. Initialize VOSR
   439	    vosr_model = VOSR(
   440	        time_dist=args.time_dist,
   441	        cfg_ratio=args.cfg_ratio,
   442	        cfg_scale=args.cfg_scale,
   443	        interp_type=args.interp_type,
   444	        accelerator=accelerator,
   445	        t_start=getattr(args, 't_start', 0.0),
   446	        t_end=getattr(args, 't_end', 1.0),
   447	        args=args,
   448	    )
   449	
   450	    # 6. Inference Loop
   451	    os.makedirs(out_dir, exist_ok=True)
   452	    args.output_dir = out_dir
   453	    to_tensor = transforms.ToTensor()
   454	    print(f"Processing {len(image_paths)} images...")
   455	

exec
/bin/bash -lc "rg -n \"def forward|training|rand|crop|unfold|resize\" /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/maniqa_arch.py /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py | sed -n '1,260p'; nl -ba /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/maniqa_arch.py | sed -n '250,390p'; nl -ba /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py | sed -n '350,490p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py:36:    def forward(self, x):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py:65:    def forward(self, x):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py:78:def drop_path(x, drop_prob: float = 0.0, training: bool = False):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py:79:    if drop_prob == 0.0 or not training:
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py:85:    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py:86:    random_tensor.floor_()  # binarize
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py:87:    output = x.div(keep_prob) * random_tensor
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py:98:    def forward(self, x):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py:99:        return drop_path(x, self.drop_prob, self.training)
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py:119:    def forward(self, x):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py:144:    def forward(self, x, mask=None):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py:193:    def forward(self, x, inputs_masks):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py:207:            torch.randn(1, spatial_pos_grid_size * spatial_pos_grid_size, dim)
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py:211:    def forward(self, inputs, inputs_positions):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py:220:        self.scale_emb = nn.parameter.Parameter(torch.randn(num_scales, dim))
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py:223:    def forward(self, inputs, inputs_scale_positions):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py:258:    def forward(
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py:396:    def forward(self, x, return_mos=True, return_dist=False):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py:411:        if not self.training:
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py:417:            b, num_crops, seq_len, dim = x.shape
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py:418:            x = x.reshape(b * num_crops, seq_len, dim)
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py:421:            num_crops = 1
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py:442:        q = q.reshape(b, num_crops, -1)
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py:443:        q = q.mean(dim=1)  # for multiple crops evaluation
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/maniqa_arch.py:21:from pyiqa.archs.arch_util import load_pretrained_network, random_crop, uniform_crop
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/maniqa_arch.py:41:    def forward(self, x):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/maniqa_arch.py:87:        - train_dataset (str): Name of the training dataset. Default is 'pipal'.
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/maniqa_arch.py:198:    def forward(self, x):
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/maniqa_arch.py:211:        if self.training:
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/maniqa_arch.py:212:            x = random_crop(x, crop_size=224, crop_num=1)
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/maniqa_arch.py:214:            x = uniform_crop(x, crop_size=224, crop_num=self.test_sample)
   350	
   351	        # set num_class to 10 if pretrained model used AVA dataset
   352	        # if not specified pretrained dataset, use AVA for default
   353	        if pretrained_model_path is None and pretrained:
   354	            url_key = 'ava' if isinstance(pretrained, bool) else pretrained
   355	            num_class = 10 if url_key == 'ava' else num_class
   356	            pretrained_model_path = default_model_urls[url_key]
   357	
   358	        self.conv_root = StdConv(3, resnet_token_dim, 7, 2, bias=False)
   359	        self.gn_root = nn.GroupNorm(32, resnet_token_dim, eps=1e-6)
   360	        self.root_pool = nn.Sequential(
   361	            nn.ReLU(True),
   362	            ExactPadding2d(3, 2, mode='same'),
   363	            nn.MaxPool2d(3, 2),
   364	        )
   365	
   366	        token_patch_size = patch_size // 4
   367	        self.block1 = Bottleneck(resnet_token_dim, resnet_token_dim * 4)
   368	
   369	        self.embedding = nn.Linear(
   370	            resnet_token_dim * 4 * token_patch_size**2, hidden_size
   371	        )
   372	        self.transformer_encoder = TransformerEncoder(
   373	            hidden_size,
   374	            mlp_dim,
   375	            attention_dropout_rate,
   376	            dropout_rate,
   377	            num_heads,
   378	            num_layers,
   379	            num_scales,
   380	            spatial_pos_grid_size,
   381	            use_scale_emb,
   382	            use_sinusoid_pos_emb,
   383	        )
   384	
   385	        if num_class > 1:
   386	            self.head = nn.Sequential(
   387	                nn.Linear(hidden_size, num_class),
   388	                nn.Softmax(dim=-1),
   389	            )
   390	        else:
   391	            self.head = nn.Linear(hidden_size, num_class)
   392	
   393	        if pretrained_model_path is not None:
   394	            load_pretrained_network(self, pretrained_model_path, True)
   395	
   396	    def forward(self, x, return_mos=True, return_dist=False):
   397	        """
   398	        Forward pass of the MUSIQ network.
   399	
   400	        Args:
   401	            x (torch.Tensor): Input tensor.
   402	            return_mos (bool): Whether to return the mean opinion score (MOS).
   403	            return_dist (bool): Whether to return the predicted distribution.
   404	
   405	        Returns:
   406	            torch.Tensor or tuple: If only one of return_mos and return_dist is True, returns a tensor. If both are True, returns a tuple of tensors.
   407	
   408	        """
   409	
   410	        # normalize inputs to [-1, 1] as the official code
   411	        if not self.training:
   412	            x = (x - 0.5) * 2
   413	            x = get_multiscale_patches(x, **self.data_preprocess_opts)
   414	
   415	        assert len(x.shape) in [3, 4]
   416	        if len(x.shape) == 4:
   417	            b, num_crops, seq_len, dim = x.shape
   418	            x = x.reshape(b * num_crops, seq_len, dim)
   419	        else:
   420	            b, seq_len, dim = x.shape
   421	            num_crops = 1
   422	
   423	        inputs_spatial_positions = x[:, :, -3]
   424	        inputs_scale_positions = x[:, :, -2]
   425	        inputs_masks = x[:, :, -1].bool()
   426	        x = x[:, :, :-3]
   427	
   428	        x = x.reshape(-1, 3, self.patch_size, self.patch_size)
   429	        x = self.conv_root(x)
   430	        x = self.gn_root(x)
   431	        x = self.root_pool(x)
   432	        x = self.block1(x)
   433	        # to match tensorflow channel order
   434	        x = x.permute(0, 2, 3, 1)
   435	        x = x.reshape(b, seq_len, -1)
   436	        x = self.embedding(x)
   437	        x = self.transformer_encoder(
   438	            x, inputs_spatial_positions, inputs_scale_positions, inputs_masks
   439	        )
   440	        q = self.head(x[:, 0])
   441	
   442	        q = q.reshape(b, num_crops, -1)
   443	        q = q.mean(dim=1)  # for multiple crops evaluation
   444	        mos = dist_to_mos(q)
   445	
   446	        return_list = []
   447	        if return_mos:
   448	            return_list.append(mos)
   449	        if return_dist:
   450	            return_list.append(q)
   451	
   452	        if len(return_list) > 1:
   453	            return return_list
   454	        else:
   455	            return return_list[0]

exec
/bin/bash -lc "nl -ba requirements.txt | sed -n '1,220p'; rg -n \"pyiqa|0\\.1\\.15\" . ../ -g 'requirements*.txt' -g '*.yml' -g '*.yaml' -g '*.sh' -g '*.md' | sed -n '1,200p'; git diff -- models/lightningdit.py vosr.py | sed -n '1,360p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	--extra-index-url https://download.pytorch.org/whl/cu121
     2	
     3	accelerate==1.1.0
     4	basicsr==1.4.2
     5	bitsandbytes==0.45.5
     6	datasets==3.1.0
     7	diffusers==0.35.0
     8	einops==0.8.0
     9	fairscale==0.4.13
    10	loguru==0.7.3
    11	numpy==1.26.4
    12	opencv-python-headless==4.10.0.84
    13	pillow==12.1.1
    14	pyiqa==0.1.15
    15	PyYAML==6.0.2
    16	safetensors==0.4.4
    17	timm==1.0.11
    18	torch==2.5.1+cu121
    19	torchaudio==2.5.1+cu121
    20	torchvision==0.20.1+cu121
    21	tqdm==4.66.4
    22	transformers==4.52.0
    23	triton==3.1.0
    24	typing_extensions==4.15.0
    25	wandb==0.25.0
    26	webdataset==0.2.100
../VOSR/requirements.txt:14:pyiqa==0.1.15
../plan.md:219:- [x] **Metric code:** none in the repo beyond LPIPS and MUSIQ through `pyiqa` in the training loop. Use `pyiqa` for all seven.
../plan.md:233:- **Set A inputs:** clean low-quality latent and full DINOv2 features, as at inference. Loss is pixel MSE plus 2 × LPIPS-VGG. Evaluation LPIPS is the `pyiqa` default (AlexNet), a different network.
../plan.md:276:- **Locked for every later evaluation:** adain colour fix, light decoder, PSNR and SSIM on the Y channel of BT.601 YCbCr (`pyiqa` `color_space='ycbcr'`; its default Y is YIQ and reads about 1.3 dB lower).
../reviews/gate2_train_r1_out.md:35:- Training LPIPS is VGG (pyiqa `lpips-vgg`, as_loss); evaluation LPIPS is AlexNet.
../reviews/gate2_train_r1_out.md:243:   219	- [x] **Metric code:** none in the repo beyond LPIPS and MUSIQ through `pyiqa` in the training loop. Use `pyiqa` for all seven.
../reviews/gate2_train_r1_out.md:257:   233	- **Set A inputs:** clean low-quality latent and full DINOv2 features, as at inference. Loss is pixel MSE plus 2 × LPIPS-VGG. Evaluation LPIPS is the `pyiqa` default (AlexNet), a different network.
../reviews/gate2_train_r1_out.md:300:   276	- **Locked for every later evaluation:** adain colour fix, light decoder, PSNR and SSIM on the Y channel of BT.601 YCbCr (`pyiqa` `color_space='ycbcr'`; its default Y is YIQ and reads about 1.3 dB lower).
../reviews/gate2_train_r1_out.md:1728: import pyiqa
../reviews/gate2_train_r1_out.md:2131:         iqa_lpips = pyiqa.create_metric('lpips', device='cuda')
../reviews/gate2_train_r1_out.md:2132:         iqa_musiq = pyiqa.create_metric('musiq', device='cuda')
../reviews/gate2_train_r1_out.md:2242:+        lpips_loss_fn = pyiqa.create_metric('lpips-vgg', device=accelerator.device, as_loss=True)
../reviews/gate2_train_r1_out.md:2799:    33	import pyiqa
../reviews/gate2_train_r1_out.md:3217:   450	        iqa_lpips = pyiqa.create_metric('lpips', device='cuda')
../reviews/gate2_train_r1_out.md:3218:   451	        iqa_musiq = pyiqa.create_metric('musiq', device='cuda')
../reviews/gate2_train_r1_out.md:3322:   555	        lpips_loss_fn = pyiqa.create_metric('lpips-vgg', device=accelerator.device, as_loss=True)
../reviews/gate2_train_r1_out.md:3869:   450	        iqa_lpips = pyiqa.create_metric('lpips', device='cuda')
../reviews/gate2_train_r1_out.md:3870:   451	        iqa_musiq = pyiqa.create_metric('musiq', device='cuda')
../reviews/gate2_train_r1_out.md:3974:   555	        lpips_loss_fn = pyiqa.create_metric('lpips-vgg', device=accelerator.device, as_loss=True)
../reviews/gate2_train_r1_out.md:5970:   229	    def lpips_fn(a, b):  # differentiable stand-in for pyiqa lpips-vgg (inputs in [0, 1])
../reviews/gate2_train_r1_out.md:6411:mods=['torch','fairscale','timm','diffusers','pyiqa','accelerate','safetensors','webdataset']
../reviews/gate2_train_r1_out.md:6418:mods=['torch','fairscale','timm','diffusers','pyiqa','accelerate','safetensors','webdataset']
../reviews/gate2_train_r1_out.md:6433:pyiqa ok 0.1.10
../reviews/gate2_train_r1_out.md:6441:pyiqa ERR ModuleNotFoundError("No module named 'sympy'")
../reviews/gate2_train_r1_out.md:6559:   422	        iqa_lpips = pyiqa.create_metric('lpips', device='cuda')
../reviews/gate2_train_r1_out.md:6560:   423	        iqa_musiq = pyiqa.create_metric('musiq', device='cuda')
../reviews/gate2_train_r1_out.md:7331:/bin/bash -lc "rg -n \"lpips-vgg|LPIPS|lpips\" /home/cvlab20/anaconda3/lib/python3.13/site-packages/pyiqa -g '*.py' | head -80
../reviews/gate2_train_r1_out.md:7332:rg -n \"lpips-vgg\" /home/cvlab20/anaconda3/lib/python3.13/site-packages/pyiqa -g '*.yml' -g '*.yaml' -g '*.json' | head -30" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
../reviews/gate2_train_r1_out.md:7334:rg: /home/cvlab20/anaconda3/lib/python3.13/site-packages/pyiqa: IO error for operation on /home/cvlab20/anaconda3/lib/python3.13/site-packages/pyiqa: No such file or directory (os error 2)
../reviews/gate2_train_r1_out.md:7335:rg: /home/cvlab20/anaconda3/lib/python3.13/site-packages/pyiqa: IO error for operation on /home/cvlab20/anaconda3/lib/python3.13/site-packages/pyiqa: No such file or directory (os error 2)
../reviews/gate2_train_r1_out.md:7506:rg -n \"class Metric|as_loss|lpips-vgg\" /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa -g '*.py' -g '*.yml' | head -80" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
../reviews/gate2_train_r1_out.md:7569:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/default_model_configs.py:25:    'lpips-vgg': {
../reviews/gate2_train_r1_out.md:7570:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/default_model_configs.py:43:    'stlpips-vgg': {
../reviews/gate2_train_r1_out.md:7571:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/api_helpers.py:9:def create_metric(metric_name, as_loss=False, device=None, **kwargs):
../reviews/gate2_train_r1_out.md:7572:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/api_helpers.py:11:    metric = InferenceModel(metric_name, as_loss=as_loss, device=device, **kwargs)
../reviews/gate2_train_r1_out.md:7573:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/models/inference_model.py:18:            as_loss=False,
../reviews/gate2_train_r1_out.md:7574:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/models/inference_model.py:42:        self.as_loss = as_loss
../reviews/gate2_train_r1_out.md:7575:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/models/inference_model.py:65:        with torch.set_grad_enabled(self.as_loss):
../reviews/gate2_train_r1_out.md:7576:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/models/inference_model.py:84:        if self.as_loss:
../reviews/gate2_train_r1_out.md:7579:/bin/bash -lc "nl -ba /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/default_model_configs.py | sed -n '1,55p'
../reviews/gate2_train_r1_out.md:7580:nl -ba /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/models/inference_model.py | sed -n '1,115p'
../reviews/gate2_train_r1_out.md:7581:nl -ba /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/models/archs/lpips_arch.py | sed -n '120,260p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
../reviews/gate2_train_r1_out.md:7641:     4	from pyiqa.default_model_configs import DEFAULT_CONFIGS
../reviews/gate2_train_r1_out.md:7642:     5	from pyiqa.utils.registry import ARCH_REGISTRY
../reviews/gate2_train_r1_out.md:7643:     6	from pyiqa.utils.img_util import imread2tensor
../reviews/gate2_train_r1_out.md:7644:     7	from pyiqa.utils import set_random_seed
../reviews/gate2_train_r1_out.md:7646:     9	from pyiqa.losses.loss_util import weight_reduce_loss
../reviews/gate2_train_r1_out.md:7727:nl: /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/models/archs/lpips_arch.py: No such file or directory
../reviews/gate2_train_r1_out.md:7730:/bin/bash -lc "find /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa -iname '*lpips*' -print
../reviews/gate2_train_r1_out.md:7731:rg -n \"class LPIPS|ScalingLayer|normalize\" /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa | head -100
../reviews/gate2_train_r1_out.md:7732:rg -n \"def set_random_seed\" /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa -g '*.py'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
../reviews/gate2_train_r1_out.md:7734:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/__pycache__/lpips_arch.cpython-310.pyc
../reviews/gate2_train_r1_out.md:7735:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/__pycache__/stlpips_arch.cpython-310.pyc
../reviews/gate2_train_r1_out.md:7736:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py
../reviews/gate2_train_r1_out.md:7737:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/stlpips_arch.py
../reviews/gate2_train_r1_out.md:7738:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/clip_model.py:559:        # normalized features
../reviews/gate2_train_r1_out.md:7739:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/nlpd_arch.py:4:  title={Perceptual image quality assessment using a normalized Laplacian pyramid},
../reviews/gate2_train_r1_out.md:7740:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/nlpd_arch.py:48:        "Perceptual image quality assessment using a normalized Laplacian pyramid."
../reviews/gate2_train_r1_out.md:7741:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/vsi_arch.py:179:    normalized = (x_lab - min_x) / (max_x - min_x + eps)
../reviews/gate2_train_r1_out.md:7742:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/vsi_arch.py:181:    norm = normalized[:, 1:].pow(2).sum(dim=1, keepdim=True)
../reviews/gate2_train_r1_out.md:7743:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/arch_util.py:96:    x = T.functional.normalize(x, OPENAI_CLIP_MEAN, OPENAI_CLIP_STD)
../reviews/gate2_train_r1_out.md:7744:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/liqe_arch.py:116:        # normalized features
../reviews/gate2_train_r1_out.md:7745:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py:387:        # normalize inputs to [-1, 1] as the official code
../reviews/gate2_train_r1_out.md:7746:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/iqt_arch.py:579:            torch.Tensor: The normalized input tensor.
../reviews/gate2_train_r1_out.md:7747:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:51:                 activation="relu", normalize_before=False,
../reviews/gate2_train_r1_out.md:7748:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:56:                                                dropout, activation, normalize_before)
../reviews/gate2_train_r1_out.md:7749:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:57:        encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
../reviews/gate2_train_r1_out.md:7750:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:110:                 activation="relu", normalize_before=False):
../reviews/gate2_train_r1_out.md:7751:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:124:        self.normalize_before = normalize_before
../reviews/gate2_train_r1_out.md:7752:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:162:        if self.normalize_before:
../reviews/gate2_train_r1_out.md:7753:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:173:    def __init__(self, num_pos_feats=64, temperature=10000, normalize=False, scale=None):
../reviews/gate2_train_r1_out.md:7754:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:177:        self.normalize = normalize
../reviews/gate2_train_r1_out.md:7755:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:178:        if scale is not None and normalize is False:
../reviews/gate2_train_r1_out.md:7756:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:179:            raise ValueError("normalize should be True if scale is passed")
../reviews/gate2_train_r1_out.md:7757:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:193:        if self.normalize:
../reviews/gate2_train_r1_out.md:7758:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:274:        normalize = True
../reviews/gate2_train_r1_out.md:7759:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:277:                                       dim_feedforward=dim_feedforwardt, normalize_before=normalize, dropout=ddropout)
../reviews/gate2_train_r1_out.md:7760:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:279:        self.position_embedding = PositionEmbeddingSine(dim_modelt // 2, normalize=True)
../reviews/gate2_train_r1_out.md:7761:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:338:        layer1_t = self.avg8(self.drop2d(self.L2pooling_l1(F.normalize(layer1, dim=1, p=2))))
../reviews/gate2_train_r1_out.md:7762:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:339:        layer2_t = self.avg4(self.drop2d(self.L2pooling_l2(F.normalize(layer2, dim=1, p=2))))
../reviews/gate2_train_r1_out.md:7763:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:340:        layer3_t = self.avg2(self.drop2d(self.L2pooling_l3(F.normalize(layer3, dim=1, p=2))))
../reviews/gate2_train_r1_out.md:7764:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:341:        layer4_t = self.drop2d(self.L2pooling_l4(F.normalize(layer4, dim=1, p=2)))
../reviews/gate2_train_r1_out.md:7765:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:352:        flayer1_t = self.avg8(self.L2pooling_l1(F.normalize(flayer1, dim=1, p=2)))
../reviews/gate2_train_r1_out.md:7766:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:353:        flayer2_t = self.avg4(self.L2pooling_l2(F.normalize(flayer2, dim=1, p=2)))
../reviews/gate2_train_r1_out.md:7767:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:354:        flayer3_t = self.avg2(self.L2pooling_l3(F.normalize(flayer3, dim=1, p=2)))
../reviews/gate2_train_r1_out.md:7768:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:355:        flayer4_t = self.L2pooling_l4(F.normalize(flayer4, dim=1, p=2))
../reviews/gate2_train_r1_out.md:7769:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/fid_arch.py:221:        normalize_input = False
../reviews/gate2_train_r1_out.md:7770:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/fid_arch.py:223:        normalize_input = True
../reviews/gate2_train_r1_out.md:7771:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/fid_arch.py:228:            feat = model(batch.to(device), False, normalize_input)
../reviews/gate2_train_r1_out.md:7772:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/nrqm_arch.py:176:def norm_sender_normalized(pyr, num_scale=2, num_bands=6, blksz=3, eps=1e-12):
../reviews/gate2_train_r1_out.md:7773:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/nrqm_arch.py:253:    subbands = norm_sender_normalized(lp_bands)
../reviews/gate2_train_r1_out.md:7774:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/stlpips_arch.py:42:def normalize_tensor(in_feat, eps=1e-10):
../reviews/gate2_train_r1_out.md:7775:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/stlpips_arch.py:83:        self.scaling_layer = ScalingLayer()
../reviews/gate2_train_r1_out.md:7776:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/stlpips_arch.py:121:    def forward(self, in0, in1, retPerLayer=False, normalize=True):
../reviews/gate2_train_r1_out.md:7777:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/stlpips_arch.py:128:            normalize (Boolean): Whether to normalize image data range
../reviews/gate2_train_r1_out.md:7778:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/stlpips_arch.py:136:        if (normalize):  # turn on this flag if input is [0,1] so it can be adjusted to [-1, +1]
../reviews/gate2_train_r1_out.md:7779:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/stlpips_arch.py:145:            feats0[kk], feats1[kk] = normalize_tensor(outs0[kk]), normalize_tensor(
../reviews/gate2_train_r1_out.md:7780:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/stlpips_arch.py:183:class ScalingLayer(nn.Module):
../reviews/gate2_train_r1_out.md:7781:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/stlpips_arch.py:185:        super(ScalingLayer, self).__init__()
../reviews/gate2_train_r1_out.md:7782:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py:42:def normalize_tensor(in_feat, eps=1e-10):
../reviews/gate2_train_r1_out.md:7783:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py:48:class LPIPS(nn.Module):
../reviews/gate2_train_r1_out.md:7784:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py:94:        self.scaling_layer = ScalingLayer()
../reviews/gate2_train_r1_out.md:7785:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py:130:    def forward(self, in1, in0, retPerLayer=False, normalize=True):
../reviews/gate2_train_r1_out.md:7786:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py:137:            normalize (Boolean): Whether to normalize image data range
../reviews/gate2_train_r1_out.md:7787:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py:144:        if normalize:  # turn on this flag if input is [0,1] so it can be adjusted to [-1, +1]
../reviews/gate2_train_r1_out.md:7788:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py:155:            feats0[kk], feats1[kk] = normalize_tensor(outs0[kk]), normalize_tensor(outs1[kk])
../reviews/gate2_train_r1_out.md:7789:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py:179:class ScalingLayer(nn.Module):
../reviews/gate2_train_r1_out.md:7790:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py:182:        super(ScalingLayer, self).__init__()
../reviews/gate2_train_r1_out.md:7791:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/laion_aes_arch.py:80:            img = T.functional.normalize(x, OPENAI_CLIP_MEAN, OPENAI_CLIP_STD)
../reviews/gate2_train_r1_out.md:7792:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/laion_aes_arch.py:84:        img_emb = nn.functional.normalize(img_emb.float(), p=2, dim=-1)
../reviews/gate2_train_r1_out.md:7793:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/ahiq_arch.py:242:            torch.Tensor: The normalized tensor.
../reviews/gate2_train_r1_out.md:7794:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/func_util.py:86:def normalize_img_with_guass(
../reviews/gate2_train_r1_out.md:7795:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/func_util.py:97:    img_normalized = (img - mu) / (sigma + C)
../reviews/gate2_train_r1_out.md:7796:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/func_util.py:98:    return img_normalized
../reviews/gate2_train_r1_out.md:7797:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/func_util.py:103:    r"""Utility function that returns a normalized 3x3 Scharr kernel in X direction
../reviews/gate2_train_r1_out.md:7798:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/topiq_arch.py:60:                 activation="gelu", normalize_before=False):
../reviews/gate2_train_r1_out.md:7799:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/topiq_arch.py:74:        self.normalize_before = normalize_before
../reviews/gate2_train_r1_out.md:7800:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/topiq_arch.py:89:                 activation="gelu", normalize_before=False):
../reviews/gate2_train_r1_out.md:7801:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/topiq_arch.py:106:        self.normalize_before = normalize_before
../reviews/gate2_train_r1_out.md:7802:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/topiq_arch.py:249:        tmp_layer = TransformerEncoderLayer(inter_dim, nhead=num_heads, dim_feedforward=dim_feedforward, normalize_before=True, dropout=dprate, activation=activation)
../reviews/gate2_train_r1_out.md:7803:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/topiq_arch.py:279:        tmp_layer = TransformerDecoderLayer(inter_dim, nhead=num_heads, dim_feedforward=dim_feedforward, normalize_before=True, dropout=dprate, activation=activation)
../reviews/gate2_train_r1_out.md:7804:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/topiq_arch.py:284:        self.attn_pool = TransformerEncoderLayer(inter_dim, nhead=num_heads, dim_feedforward=dim_feedforward, normalize_before=True, dropout=dprate, activation=activation)
../reviews/gate2_train_r1_out.md:7805:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/base_iqa_dataset.py:32:        self.mos_normalize(opt)
../reviews/gate2_train_r1_out.md:7806:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/base_iqa_dataset.py:54:    def mos_normalize(self, opt):
../reviews/gate2_train_r1_out.md:7807:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/base_iqa_dataset.py:57:        mos_normalize = opt.get('mos_normalize', False)
../reviews/gate2_train_r1_out.md:7808:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/base_iqa_dataset.py:59:        if mos_normalize:
../reviews/gate2_train_r1_out.md:7809:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/base_iqa_dataset.py:60:            assert mos_range is not None and mos_lower_better is not None, 'mos_range and mos_lower_better should be provided when mos_normalize is True'
../reviews/gate2_train_r1_out.md:7810:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/base_iqa_dataset.py:62:            def normalize(mos_label):
../reviews/gate2_train_r1_out.md:7811:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/base_iqa_dataset.py:70:                item[1] = normalize(float(item[1]))
../reviews/gate2_train_r1_out.md:7812:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/base_iqa_dataset.py:71:            self.logger.info(f'mos_label is normalized from {mos_range}, lower_better[{mos_lower_better}] to [0, 1], lower_better[False(higher better)].')
../reviews/gate2_train_r1_out.md:7813:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/general_fr_dataset.py:39:    def mos_normalize(self, opt):
../reviews/gate2_train_r1_out.md:7814:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/general_fr_dataset.py:42:        mos_normalize = opt.get('mos_normalize', False)
../reviews/gate2_train_r1_out.md:7815:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/general_fr_dataset.py:44:        if mos_normalize:
../reviews/gate2_train_r1_out.md:7816:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/general_fr_dataset.py:45:            assert mos_range is not None and mos_lower_better is not None, 'mos_range and mos_lower_better should be provided when mos_normalize is True'
../reviews/gate2_train_r1_out.md:7817:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/general_fr_dataset.py:47:            def normalize(mos_label):
../reviews/gate2_train_r1_out.md:7818:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/general_fr_dataset.py:53:            self.paths_mos = [item[:2] + [normalize(item[2])] for item in self.paths_mos]
../reviews/gate2_train_r1_out.md:7819:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/general_fr_dataset.py:54:            self.logger.info(f'mos_label is normalized from {mos_range}, lower_better[{mos_lower_better}] to [0, 1], higher better.')
../reviews/gate2_train_r1_out.md:7820:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/utils/img_util.py:71:    After clamping to [min, max], values will be normalized to [0, 1].
../reviews/gate2_train_r1_out.md:7821:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/utils/img_util.py:101:            img_np = make_grid(_tensor, nrow=int(math.sqrt(_tensor.size(0))), normalize=False).numpy()
../reviews/gate2_train_r1_out.md:7822:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/inception.py:35:                 normalize_input=True,
../reviews/gate2_train_r1_out.md:7823:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/inception.py:52:        - normalize_input : bool
../reviews/gate2_train_r1_out.md:7824:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/inception.py:70:        self.normalize_input = normalize_input
../reviews/gate2_train_r1_out.md:7825:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/inception.py:129:    def forward(self, inp, resize_input=False, normalize_input=False):
../reviews/gate2_train_r1_out.md:7826:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/inception.py:150:        if normalize_input:
../reviews/gate2_train_r1_out.md:7827:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/dbcnn_arch.py:176:        X = torch.nn.functional.normalize(X)
../reviews/gate2_train_r1_out.md:7828:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/niqe_arch.py:24:from .func_util import estimate_aggd_param, normalize_img_with_guass, diff_round
../reviews/gate2_train_r1_out.md:7829:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/niqe_arch.py:121:        img_normalized = normalize_img_with_guass(img, padding='replicate')
../reviews/gate2_train_r1_out.md:7830:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/niqe_arch.py:123:        distparam.append(blockproc(img_normalized, [block_size_h // scale, block_size_w // scale], fun=compute_feature))
../reviews/gate2_train_r1_out.md:7831:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/niqe_arch.py:232:    normalizedWidth = 524
../reviews/gate2_train_r1_out.md:7832:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/niqe_arch.py:248:        img = imresize(img, sizes=(normalizedWidth, normalizedWidth))
../reviews/gate2_train_r1_out.md:7833:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/niqe_arch.py:267:        struct_dis = normalize_img_with_guass(O_img[:, [2]], kernel_size=5, sigma=5. / 6, padding='replicate')
../reviews/gate2_train_r1_out.md:7834:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/losses/iqa_losses.py:54:        loss = F.normalize(vx, p=2, dim=0) * F.normalize(vy, p=2, dim=0)
../reviews/gate2_train_r1_out.md:7835:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/losses/iqa_losses.py:55:        loss = (1 - loss.sum()) / 2  # normalize to [0, 1]
../reviews/gate2_train_r1_out.md:7836:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/losses/iqa_losses.py:109:        norm_pred = F.normalize(vx, p=q, dim=0)
../reviews/gate2_train_r1_out.md:7837:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/losses/iqa_losses.py:110:        norm_target = F.normalize(vy, p=q, dim=0)
../reviews/gate2_train_r1_out.md:7838:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/utils/misc.py:12:def set_random_seed(seed=123):
../reviews/gate2_train_r1_out.md:7841:/bin/bash -lc "nl -ba /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/utils/misc.py | sed -n '1,35p'
../reviews/gate2_train_r1_out.md:7842:nl -ba /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py | sed -n '125,165p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
../reviews/gate2_train_r1_out.md:7941:/bin/bash -lc 'for d in /home/cvlab20/anaconda3/envs/*/lib/python*/site-packages; do if [ -d "$d/fairscale" ] && [ -d "$d/diffusers" ] && [ -d "$d/accelerate" ] && [ -d "$d/pyiqa" ] && [ -d "$d/webdataset" ]; then echo "$d"; fi; done
../reviews/gate2_train_r1_out.md:7942:for d in /home/cvlab20/anaconda3/envs/*/lib/python*/site-packages; do if [ -d "$d/fairscale" ]; then printf '"'%s ' \""'$d"; for p in diffusers accelerate pyiqa webdataset; do [ -e "$d/$p" ] && printf '"'%s=Y ' \""'$p" || printf '"'%s=N ' \""'$p"; done; echo; fi; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
../reviews/gate2_train_r1_out.md:7944:/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.1/site-packages diffusers=N accelerate=Y pyiqa=Y webdataset=N 
../reviews/gate2_train_r1_out.md:7945:/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages diffusers=N accelerate=Y pyiqa=Y webdataset=N 
../reviews/gate2_train_r1_out.md:7946:/home/cvlab20/anaconda3/envs/vbench/lib/python3.1/site-packages diffusers=N accelerate=N pyiqa=Y webdataset=N 
../reviews/gate2_train_r1_out.md:7947:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages diffusers=N accelerate=N pyiqa=Y webdataset=N 
../reviews/gate2_train_r1_out.md:8576:Loading pretrained model LPIPS from /mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/torch_cache/pyiqa/LPIPS_v0.1_alex-df73285e.pth
../reviews/gate2_train_r1_out.md:8579:Loading pretrained model MUSIQ from /mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/torch_cache/pyiqa/musiq_koniq_ckpt-e95806b9.pth
../reviews/gate2_train_r1_out.md:8584:Loading pretrained model LPIPS from /mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/torch_cache/pyiqa/LPIPS_v0.1_vgg-a78928a0.pth
../reviews/gate2_train_r1_out.md:8589:Loading pretrained model LPIPS from /mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/torch_cache/pyiqa/LPIPS_v0.1_vgg-a78928a0.pth
../reviews/gate2_train_r1_out.md:8624:Steps:  10%|█         | 500/5000 [00:00<?, ?it/s]Training:  10%|█         | 500/5000 [00:00<?, ?it/s]Training:  10%|█         | 500/5000 [00:09<?, ?it/s, loss=0.637, lr=2e-5, v_loss=0.637]Training:  10%|█         | 500/5000 [00:10<?, ?it/s, loss=0.676, lr=2e-5, v_loss=0.676]Training:  10%|█         | 500/5000 [00:11<?, ?it/s, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 501/5000 [00:13<16:45:19, 13.41s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 502/5000 [00:17<9:34:35,  7.66s/it, loss=0.794, lr=2e-5, v_loss=0.794] Training:  10%|█         | 503/5000 [00:20<7:09:59,  5.74s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 504/5000 [00:23<6:02:34,  4.84s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 505/5000 [00:27<5:25:39,  4.35s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 506/5000 [00:32<5:42:32,  4.57s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 507/5000 [00:35<5:15:50,  4.22s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 508/5000 [00:39<4:59:05,  3.99s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 509/5000 [00:42<4:47:27,  3.84s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 510/5000 [00:46<4:39:02,  3.73s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 511/5000 [00:50<4:42:22,  3.77s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 512/5000 [00:53<4:37:39,  3.71s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 513/5000 [00:57<4:34:21,  3.67s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 514/5000 [01:00<4:31:40,  3.63s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 515/5000 [01:05<4:56:56,  3.97s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 516/5000 [01:09<4:49:09,  3.87s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 517/5000 [01:13<4:51:15,  3.90s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 518/5000 [01:17<4:51:35,  3.90s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 519/5000 [01:21<4:49:10,  3.87s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 520/5000 [01:24<4:43:18,  3.79s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 521/5000 [01:28<4:39:24,  3.74s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 522/5000 [01:31<4:37:08,  3.71s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 523/5000 [01:35<4:41:10,  3.77s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 524/5000 [01:39<4:38:05,  3.73s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 525/5000 [01:44<5:08:40,  4.14s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 526/5000 [01:48<4:56:30,  3.98s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 527/5000 [01:51<4:53:01,  3.93s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 528/5000 [01:55<4:46:03,  3.84s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 529/5000 [01:59<4:41:40,  3.78s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 530/5000 [02:02<4:37:52,  3.73s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 531/5000 [02:06<4:35:06,  3.69s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 532/5000 [02:10<4:33:31,  3.67s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 533/5000 [02:13<4:35:08,  3.70s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 534/5000 [02:17<4:33:35,  3.68s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 535/5000 [02:21<4:31:42,  3.65s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 536/5000 [02:24<4:35:15,  3.70s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 537/5000 [02:28<4:35:25,  3.70s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 538/5000 [02:32<4:34:44,  3.69s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 539/5000 [02:35<4:33:15,  3.68s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 540/5000 [02:39<4:32:10,  3.66s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 541/5000 [02:43<4:33:01,  3.67s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 542/5000 [02:46<4:32:26,  3.67s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 543/5000 [02:50<4:31:44,  3.66s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 544/5000 [02:54<4:30:34,  3.64s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 545/5000 [02:57<4:29:58,  3.64s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 546/5000 [03:01<4:29:46,  3.63s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 547/5000 [03:05<4:29:40,  3.63s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 548/5000 [03:08<4:29:40,  3.63s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 549/5000 [03:12<4:29:57,  3.64s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 550/5000 [03:17<4:55:05,  3.98s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 550/5000 [03:17<4:55:05,  3.98s/it, loss=0.735, lr=2e-5, v_loss=0.735]Training:  11%|█         | 550/5000 [03:17<4:55:05,  3.98s/it, loss=0.606, lr=2e-5, v_loss=0.606]Training:  11%|█         | 550/5000 [03:18<4:55:05,  3.98s/it, loss=0.62, lr=2e-5, v_loss=0.62]  Training:  11%|█         | 550/5000 [03:19<4:55:05,  3.98s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█         | 551/5000 [03:20<4:47:02,  3.87s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█         | 552/5000 [03:24<4:41:21,  3.80s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█         | 553/5000 [03:27<4:38:18,  3.76s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█         | 554/5000 [03:31<4:36:45,  3.73s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█         | 555/5000 [03:35<4:35:36,  3.72s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█         | 556/5000 [03:39<4:35:01,  3.71s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█         | 557/5000 [03:42<4:33:18,  3.69s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█         | 558/5000 [03:46<4:36:23,  3.73s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█         | 559/5000 [03:50<4:35:03,  3.72s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█         | 560/5000 [03:54<4:41:34,  3.80s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█         | 561/5000 [03:57<4:37:57,  3.76s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█         | 562/5000 [04:01<4:36:09,  3.73s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█▏        | 563/5000 [04:05<4:34:11,  3.71s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█▏        | 564/5000 [04:08<4:34:13,  3.71s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█▏        | 565/5000 [04:12<4:32:42,  3.69s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█▏        | 566/5000 [04:16<4:31:14,  3.67s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█▏        | 567/5000 [04:19<4:34:55,  3.72s/it, loss=0.788, lr=2e-5, v_loss=0.788]Loading pretrained model LPIPS from /mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/torch_cache/pyiqa/LPIPS_v0.1_vgg-a78928a0.pth
../reviews/gate2_train_r1_out.md:8626:Loading pretrained model LPIPS from /mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/torch_cache/pyiqa/LPIPS_v0.1_vgg-a78928a0.pth
../reviews/gate2_train_r1_out.md:8630:Loading pretrained model LPIPS from /mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/torch_cache/pyiqa/LPIPS_v0.1_vgg-a78928a0.pth
../reviews/gate2_train_r1_out.md:9605:   555	        lpips_loss_fn = pyiqa.create_metric('lpips-vgg', device=accelerator.device, as_loss=True)
../reviews/gate2_eval_r1_prompt.md:14:4. Metrics via pyiqa 0.1.15: PSNR and SSIM on Y of BT.601 YCbCr (also RGB and YIQ variants recorded), LPIPS (AlexNet), DISTS, MUSIQ on every seed; NIQE and MANIQA on one seed only.
../reviews/gate2_train_r1_prompt.md:23:- Training LPIPS is VGG (pyiqa `lpips-vgg`, as_loss); evaluation LPIPS is AlexNet.
../reviews/gate1_r1_out.md:255:   219	- [x] **Metric code:** none in the repo beyond LPIPS and MUSIQ through `pyiqa` in the training loop. Use `pyiqa` for all seven.
../reviews/gate1_r1_out.md:269:   233	- **Set A inputs:** clean low-quality latent and full DINOv2 features, as at inference. Loss is pixel MSE plus 2 × LPIPS-VGG. Evaluation LPIPS is the `pyiqa` default (AlexNet), a different network.
../reviews/gate1_r1_out.md:1910:    33	import pyiqa
../reviews/gate1_r1_out.md:2299:   422	        iqa_lpips = pyiqa.create_metric('lpips', device='cuda')
../reviews/gate1_r1_out.md:2300:   423	        iqa_musiq = pyiqa.create_metric('musiq', device='cuda')
../reviews/gate1_r1_out.md:2892:    33	import pyiqa
../reviews/gate1_r1_out.md:4299:   422	        iqa_lpips = pyiqa.create_metric('lpips', device='cuda')
../reviews/gate1_r1_out.md:4300:   423	        iqa_musiq = pyiqa.create_metric('musiq', device='cuda')
../reviews/gate1_r1_out.md:6563:    33	import pyiqa
../reviews/gate1_r1_out.md:7088:    14	pyiqa==0.1.15
../reviews/gate1_r1_out.md:7974:/bin/bash -lc "python -c \"import pyiqa, inspect; print(pyiqa.__version__); print({n:(n in pyiqa.list_models()) for n in ['psnr','ssim','lpips','dists','niqe','musiq','maniqa']}); m=pyiqa.create_metric('lpips', as_loss=True); print(m); print(inspect.signature(pyiqa.create_metric))\"" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
../reviews/gate1_r1_out.md:7978:    import pyiqa, inspect; print(pyiqa.__version__); print({n:(n in pyiqa.list_models()) for n in ['psnr','ssim','lpips','dists','niqe','musiq','maniqa']}); m=pyiqa.create_metric('lpips', as_loss=True); print(m); print(inspect.signature(pyiqa.create_metric))
../reviews/gate1_r1_out.md:7980:ModuleNotFoundError: No module named 'pyiqa'
../reviews/gate1_r1_out.md:8060:web search: pyiqa 0.1.15 GitHub default LPIPS alex metric registry psnr ssim dists niqe musiq maniqa
./requirements.txt:14:pyiqa==0.1.15
../reviews/gate2_train_r2_out.md:822:- [x] **Metric code:** none in the repo beyond LPIPS and MUSIQ through `pyiqa` in the training loop. Use `pyiqa` for all seven.
../reviews/gate2_train_r2_out.md:836:- **Set A inputs:** clean low-quality latent and full DINOv2 features, as at inference. Loss is pixel MSE plus 2 × LPIPS-VGG. Evaluation LPIPS is the `pyiqa` default (AlexNet), a different network.
../reviews/gate2_train_r2_out.md:879:- **Locked for every later evaluation:** adain colour fix, light decoder, PSNR and SSIM on the Y channel of BT.601 YCbCr (`pyiqa` `color_space='ycbcr'`; its default Y is YIQ and reads about 1.3 dB lower).
../reviews/gate2_train_r2_out.md:1441: import pyiqa
../reviews/gate2_train_r2_out.md:1761:         iqa_lpips = pyiqa.create_metric('lpips', device='cuda')
../reviews/gate2_train_r2_out.md:1762:         iqa_musiq = pyiqa.create_metric('musiq', device='cuda')
../reviews/gate2_train_r2_out.md:1872:+        lpips_loss_fn = pyiqa.create_metric('lpips-vgg', device=accelerator.device, as_loss=True)
../reviews/gate2_train_r2_out.md:2640:   487	        iqa_lpips = pyiqa.create_metric('lpips', device='cuda')
../reviews/gate2_train_r2_out.md:2641:   488	        iqa_musiq = pyiqa.create_metric('musiq', device='cuda')
../reviews/gate2_train_r2_out.md:2907:    33	import pyiqa
../reviews/gate2_train_r2_out.md:3199:   592	        lpips_loss_fn = pyiqa.create_metric('lpips-vgg', device=accelerator.device, as_loss=True)
diff --git a/models/lightningdit.py b/models/lightningdit.py
index 9fc2020..d1cdc89 100644
--- a/models/lightningdit.py
+++ b/models/lightningdit.py
@@ -328,6 +328,10 @@ class FinalLayer(nn.Module):
         return x
 
 
+def _detach(z):
+    return z.detach() if torch.is_tensor(z) else z
+
+
 class LightningDiT(nn.Module):
     """
     Diffusion model with a Transformer backbone.
@@ -353,6 +357,8 @@ class LightningDiT(nn.Module):
         encdim_ratio=2, 
         num_fused_layers=1,
         auxiliary_time_cond=False,
+        loop_fuse=False,
+        loop_state_norm='none',
     ):
         super().__init__()
         self.learn_sigma = learn_sigma
@@ -422,7 +428,17 @@ class LightningDiT(nn.Module):
         else:
             self.r_embedder = None
 
+        # Looping: zero-initialised Linear(D, D) that feeds the previous pass's final hidden
+        # state back into the anchor tokens. Absent by default (exactly upstream).
+        self.loop_fuse = nn.Linear(hidden_size, hidden_size) if loop_fuse else None
+        # 'rms': fed-back state is RMS-normalised per token (no parameters) before loop_fuse.
+        assert loop_state_norm in ('none', 'rms'), loop_state_norm
+        self.loop_state_norm = loop_state_norm
+
         self.initialize_weights()
+        if self.loop_fuse is not None:
+            nn.init.zeros_(self.loop_fuse.weight)
+            nn.init.zeros_(self.loop_fuse.bias)
 
     def initialize_weights(self):
         # Initialize transformer layers:
@@ -487,7 +503,7 @@ class LightningDiT(nn.Module):
             block.attn.fused_attn = False
             block.cross_attn.fused_attn = False
 
-    def forward(self, x, t, r=None, z=None):
+    def forward(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
         """
         Forward pass of LightningDiT.
         x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
@@ -495,7 +511,6 @@ class LightningDiT(nn.Module):
         r: (N,) tensor of auxiliary timesteps (shortcut endpoint)
         """
 
-        use_checkpoint = self.use_checkpoint
         x = self.x_embedder(x)
         t_raw = t                                                        # (N,) save raw timestep
         t = self.t_embedder(t)                                          # (N, D)
@@ -509,16 +524,53 @@ class LightningDiT(nn.Module):
             z = self.layer_norm(z)  
             z = self.mlp_ca(z)  
 
-        for block in self.blocks:
-            if use_checkpoint:
-                x = checkpoint(block, x, c0, z, self.feat_rope, use_reentrant=True)
-            else:
-                x = block(x, c0, z, self.feat_rope)
-
-        x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
-        x = self.unpatchify(x)                   # (N, out_channels, H, W)
-
-        return x
+        return self._loop_blocks_and_head(x, c0, c, z, self.feat_rope, n_loops, return_passes)
+
+    def _loop_state(self, h, eps=1e-6):
+        if self.loop_state_norm == 'rms':
+            hf = h.float()
+            return (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(h.dtype)
+        return h
+
+    def _loop_blocks_and_head(self, x0, c0, c, z, feat_rope, n_loops=1, return_passes=False):
+        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
+        anchor tokens x0 (pass k>1 input: x0 + loop_fuse(h_{k-1})); head on the last pass.
+        Only the last pass carries gradient; an enclosing no_grad is respected."""
+        n_loops = int(n_loops)
+        if n_loops < 1:
+            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
+        if n_loops > 1 and self.loop_fuse is None:
+            raise ValueError("n_loops > 1 requires a model built with loop_fuse=True")
+        use_checkpoint = self.use_checkpoint
+        grad_enabled = torch.is_grad_enabled()
+        hidden, outputs = [], []
+        h = None
+        for k in range(n_loops):
+            last = (k == n_loops - 1)
+            # Non-last passes see detached inputs: numerically identical, and they then hit the same
+            # torch.compile graphs as other no-grad calls (requires_grad is part of the guards).
+            xa, ca, za = (x0, c0, z) if last else (x0.detach(), c0.detach(), _detach(z))
+            with torch.set_grad_enabled(grad_enabled and last):
+                x = xa if h is None else xa + self.loop_fuse(self._loop_state(h))
+                for block in self.blocks:
+                    if use_checkpoint:
+                        x = checkpoint(block, x, ca, za, feat_rope, use_reentrant=True)
+                    else:
+                        x = block(x, ca, za, feat_rope)
+                h = x
+                if last:
+                    x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
+                    out = self.unpatchify(x)                  # (N, out_channels, H, W)
+                if return_passes:
+                    hidden.append(h.detach())
+                    if last:
+                        outputs.append(out.detach())
+                    else:
+                        with torch.no_grad():
+                            outputs.append(self.unpatchify(self.final_layer(h, c.detach())).detach())
+        if return_passes:
+            return out, {"hidden": hidden, "outputs": outputs}
+        return out
     
     def _get_dynamic_rope(self, hw_seq_len, device, dtype):
         """
@@ -558,14 +610,12 @@ class LightningDiT(nn.Module):
 
         return dynamic_rope_fn
 
-    def forward_flexible(self, x, t, r=None, z=None):
+    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
         """
         Forward pass that supports variable input sizes.
         Unlike the standard forward, this dynamically generates RoPE
         to accommodate the current input resolution.
         """
-        use_checkpoint = self.use_checkpoint
-
         N, C, H, W = x.shape
         assert H == W, "forward_flexible currently only supports square inputs"
 
@@ -593,16 +643,7 @@ class LightningDiT(nn.Module):
         else:
             feat_rope = None
 
-        for block in self.blocks:
-            if use_checkpoint:
-                x = checkpoint(block, x, c0, z, feat_rope, use_reentrant=True)
-            else:
-                x = block(x, c0, z, feat_rope)
-
-        x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
-        x = self.unpatchify(x)                    # (N, out_channels, H, W)
-
-        return x
+        return self._loop_blocks_and_head(x, c0, c, z, feat_rope, n_loops, return_passes)
 
   
 
diff --git a/vosr.py b/vosr.py
index 1dacc0a..0089e72 100644
--- a/vosr.py
+++ b/vosr.py
@@ -10,6 +10,12 @@ def _beta_ratio(size, alpha: float, beta: float, device="cpu"):
     return D.Beta(alpha, beta).sample(size).to(device)
 
 
+def sample_n_loops(seed, step, max_depth):
+    """Loop count for one optimizer step: uniform on 1..max_depth, seeded by (seed, step) only.
+    Uses its own generator, so it never touches the global python/numpy/torch RNG."""
+    return int(np.random.default_rng([int(seed), int(step)]).integers(1, int(max_depth) + 1))
+
+
 def stopgrad(x):
     return x.detach().clone()
 
@@ -203,10 +209,10 @@ class VOSR(nn.Module):
         loss = v_loss + self.u_weight * u_loss
         return loss, loss
 
-    def _rcgm_consistency(self, model, rng_state, inp_mixed, lq_mixed, z_t, z_mixed, t, r, t_, r_, v, DELTA_T, RCGM_N):
+    def _rcgm_consistency(self, model, rng_state, inp_mixed, lq_mixed, z_t, z_mixed, t, r, t_, r_, v, DELTA_T, RCGM_N, n_loops=1):
         """Compute RCGM consistency loss."""
         torch.cuda.set_rng_state(rng_state)
-        u_current = model(inp_mixed, t=t, r=r, z=z_mixed)
+        u_current = model(inp_mixed, t=t, r=r, z=z_mixed, n_loops=n_loops)
 
         with torch.no_grad():
             delta = DELTA_T
@@ -225,7 +231,7 @@ class VOSR(nn.Module):
 
                 torch.cuda.set_rng_state(rng_state)
                 inp_step = torch.cat([lq_mixed, z_cur], dim=1)
-                v_step = model(inp_step, t=t_step_.reshape(-1), r=t_next_.reshape(-1), z=z_mixed)
+                v_step = model(inp_step, t=t_step_.reshape(-1), r=t_next_.reshape(-1), z=z_mixed, n_loops=n_loops)
 
                 z_cur = z_cur - dt * v_step
                 Ft_tar = Ft_tar + v_step * dt
@@ -242,7 +248,7 @@ class VOSR(nn.Module):
         u_loss = ((u_current - stopgrad(rcgm_target)) ** 2).mean()
         return u_loss
 
-    def loss_fm_distill_rcgm_improved(self, model, lq, hq, z=None, model_tea=None):
+    def loss_fm_distill_rcgm_improved(self, model, lq, hq, z=None, model_tea=None, n_loops=1, return_terms=False):
         B, device = hq.size(0), hq.device
         DELTA_T = getattr(self.args, 'rcgm_delta_t', 0.01)
         RCGM_N = getattr(self.args, 'rcgm_n_steps', 2)
@@ -263,22 +269,53 @@ class VOSR(nn.Module):
         v = self._teacher_target(model, model_tea, t, t_, lq_noised, lq_weak, z_t, z_noised, z_weak, z_mixed, v_target)
 
         rng_state = torch.cuda.get_rng_state()
-        v_current = model(inp_mixed, t=t, r=t, z=z_mixed)
+        v_current = model(inp_mixed, t=t, r=t, z=z_mixed, n_loops=n_loops)
         v_loss = ((v_current - v) ** 2).mean()
 
-        u_loss = self._rcgm_consistency(model, rng_state, inp_mixed, lq_mixed, z_t, z_mixed, t, r, t_, r_, v, DELTA_T, RCGM_N)
+        u_loss = self._rcgm_consistency(model, rng_state, inp_mixed, lq_mixed, z_t, z_mixed, t, r, t_, r_, v, DELTA_T, RCGM_N, n_loops=n_loops)
 
         loss = v_loss + self.u_weight * u_loss
+        if return_terms:
+            return loss, loss, {"v_loss": v_loss.detach(), "u_loss": u_loss.detach()}
         return loss, loss
 
+    def loss_recon_onestep(self, model, lq, z, gt_pix, decode_fn, lpips_fn, n_loops=1, lpips_weight=2.0):
+        """Loss set A: one-step sample at (t=1, r=0) from the clean LQ latent and full DINOv2
+        features (as at inference), decoded by the frozen decoder; pixel MSE + lpips_weight * LPIPS.
+        decode_fn: latent (model scale) -> pixels in [-1, 1]; gt_pix in [-1, 1];
+        lpips_fn takes two images in [0, 1]."""
+        B, device = lq.size(0), lq.device
+        eps = torch.randn_like(lq)
+        t = torch.ones(B, device=device)
+        r = torch.zeros(B, device=device)
+        u = model(torch.cat([lq, eps], dim=1), t=t, r=r, z=z, n_loops=n_loops)
+        z_hat = eps - u                                   # = sample_onestep with n_steps=1
+        with torch.autocast(device_type=device.type, enabled=False):
+            pred = decode_fn(z_hat.float())               # [-1, 1], not clamped (keeps gradient)
+            gt = gt_pix.float()
+            mse = ((pred - gt) ** 2).mean()
+            lp = lpips_fn(((pred + 1) / 2).clamp(0, 1), ((gt + 1) / 2).clamp(0, 1)).mean()
+        loss = mse + lpips_weight * lp
+        return loss, {"recon_mse": mse.detach(), "recon_lpips": lp.detach()}
+
+    def loss_set_c(self, model, lq, hq, z, model_tea, gt_pix, decode_fn, lpips_fn, n_loops=1, lambda_recon=0.5):
+        """Loss set C: released RCGM distillation loss (set B) + lambda_recon * set A, the A term
+        from one extra student call at (1, 0) with the same n_loops."""
+        loss_b, _, terms = self.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea, n_loops=n_loops, return_terms=True)
+        loss_a, terms_a = self.loss_recon_onestep(model, lq, z, gt_pix, decode_fn, lpips_fn, n_loops=n_loops)
+        loss = loss_b + lambda_recon * loss_a
+        terms.update(terms_a)
+        terms.update({"loss_b": loss_b.detach(), "loss_a": loss_a.detach()})
+        return loss, loss, terms
+
     
 
     # ──────────────────── Sampling ──────────────────── #
 
     @torch.no_grad()
-    def sample_onestep(self, model, lq, venc_fea=None, n_steps: int = 8, schedule: str = "linear"):
+    def sample_onestep(self, model, lq, venc_fea=None, n_steps: int = 8, schedule: str = "linear", n_loops: int = 1, noise=None):
         B, device = lq.size(0), lq.device
-        z = torch.randn_like(lq)
+        z = torch.randn_like(lq) if noise is None else noise.to(device=lq.device, dtype=lq.dtype)
 
         if schedule == "linear":
             t_seq = torch.linspace(1., 0., n_steps + 1, device=device)
@@ -290,7 +327,7 @@ class VOSR(nn.Module):
         for i in range(n_steps):
             t_cur, t_next = t_seq[i], t_seq[i + 1]
             inp = torch.cat([lq, z], dim=1)
-            u = model(inp, t_cur.repeat(B), t_next.repeat(B), venc_fea)
+            u = model(inp, t_cur.repeat(B), t_next.repeat(B), venc_fea, n_loops=n_loops)
             z = z - (t_cur - t_next) * u
 
         return z
@@ -298,10 +335,10 @@ class VOSR(nn.Module):
     
 
     @torch.no_grad()
-    def sample_multistep_fm(self, model, lq, venc_fea=None, n_steps: int = 25, schedule: str = "linear"):
+    def sample_multistep_fm(self, model, lq, venc_fea=None, n_steps: int = 25, schedule: str = "linear", noise=None):
         B, device = lq.size(0), lq.device
 
-        eps = torch.randn_like(lq)
+        eps = torch.randn_like(lq) if noise is None else noise.to(device=lq.device, dtype=lq.dtype)
 
         # CFG condition preparation (cfg_ratio > 0 always)
         weak_cond_strength_aelq = (self.args.weak_cond_strength_aelq_list[0] + self.args.weak_cond_strength_aelq_list[1]) / 2.

exec
/bin/bash -lc "TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python - <<'PY'
import numpy as np
from looped_eval.pipeline import TORCH_CACHE
from looped_eval.metrics import Metrics
for name in ['niqe']:
 m=Metrics([name], 'cpu')
 for v in [0, 128, 255]:
  a=np.full((512,512,3),v,np.uint8)
  try: print(name,v,m([a],[a],[name]))
  except Exception as e: print(name,v,type(e).__name__,e)
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 24277ms:
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/matlab_utils/functions.py:173: UserWarning: cov(): degrees of freedom is <= 0. Correction should be strictly less than the number of observations. (Triggered internally at ../aten/src/ATen/native/Correlation.cpp:116.)
  return torch.cov(tensor, correction=correction)
niqe 0 _LinAlgError linalg.svd: (Batch element 0): The algorithm failed to converge because the input matrix contained non-finite values.
niqe 128 _LinAlgError linalg.svd: (Batch element 0): The algorithm failed to converge because the input matrix contained non-finite values.
niqe 255 _LinAlgError linalg.svd: (Batch element 0): The algorithm failed to converge because the input matrix contained non-finite values.

codex
## Findings

### EV-01 — BLOCKER: completed units can alias a different checkpoint

**Evidence:** [`eval_looped.py:27`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:27) identifies a unit only by seed, steps, loops, colour fix and limit. [`eval_looped.py:38`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:38) considers any existing summary finished, and [`eval_looped.py:160`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:160) skips it before loading the checkpoint or validating its metadata. Checkpoint tags come only from the directory basename or unrestricted `--tag` override at [`looped_eval/pipeline.py:60`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/pipeline.py:60) and [`eval_looped.py:149`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:149).

**Failure scenario:** evaluate `/runs/a/experiment` step 500, then `/runs/b/experiment` step 500 into the same output directory. Both default to `experiment_step500_ema`; the second model is silently skipped and the first model’s metrics are attributed to it. Reusing a manual tag has the same effect. Likewise, rerunning an existing unit with `--diagnostics` skips it and produces no diagnostics because that flag is absent from the identity.

**Smallest fix:** store a unit manifest containing at least the checkpoint SHA-256, `args.json` hash, canonical pair-list fingerprint and all output-affecting options. Before skipping, compare the manifest and refuse or rerun on any mismatch. Include diagnostics, batch size and save-image requirements where they alter requested output or cost reporting.

### EV-02 — BLOCKER: CLI defaults violate the locked evaluation protocol

**Evidence:** [`eval_looped.py:53`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:53) defaults to only seed 0, despite the required three-seed evaluation. [`eval_looped.py:56`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:56) defaults to wavelet, although section 11.7 locks AdaIN. Stage-0 diagnostics inherit the same stale wavelet default from [`stage0/common.py:29`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/common.py:29).

**Failure scenario:** a normal invocation that relies on defaults produces wavelet-based numbers and only one seed. Its metrics are incompatible with the locked table, and the seed standard deviation required by the decision rule cannot be computed. The existing block-probe result was in fact produced with wavelet.

**Smallest fix:** default to AdaIN and three seeds such as `0 1 2`. Alternatively, require these arguments explicitly and reject fewer than three distinct seeds outside a clearly designated stage-0 reproduction mode. Change the stage-0 diagnostic default to AdaIN while leaving the dedicated upstream cross-check explicitly wavelet-capable.

### EV-03 — BLOCKER: teacher-gap evaluation uses the wrong guidance by default

**Evidence:** the script explicitly acknowledges that released inference and the checkpoint use `cfg_scale=2.0` at [`stage0/teacher_gap.py:6`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:6), but hard-codes `default=0.5` at [`stage0/teacher_gap.py:33`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:33) and passes it into the sampler at [`stage0/teacher_gap.py:44`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:44). It also applies that single value to RealSR, whose published benchmark preset is `-0.5`, not `0.5`.

**Failure scenario:** running the documented command compares the student against a different teacher sampling configuration from both the released default and the RealSR benchmark preset. The resulting “teacher headroom” can therefore support the wrong stage-0 conclusion.

**Smallest fix:** make the CLI default `None` and use `targs.cfg_scale`—2.0 for the released teacher—unless explicitly overridden. If benchmark presets are desired instead, select them per dataset and record that protocol clearly.

### EV-04 — MAJOR: NIQE and MANIQA are tied to seed value 0, not the first requested seed

**Evidence:** [`eval_looped.py:61`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:61) defaults `nr_extra_seed` to numeric seed 0, while [`eval_looped.py:71`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:71) includes NIQE/MANIQA only when the current seed equals it.

**Failure scenario:** `--seeds 17 18 19` silently computes neither NIQE nor MANIQA, although the protocol requires them on one seed. All three summaries simply omit the metrics.

**Smallest fix:** have the default select `a.seeds[0]`; validate that any explicit nonnegative selection is present in `--seeds`. Retain `-1` only as an explicit disable option.

### EV-05 — MAJOR: the upstream pixel cross-check never fails

**Evidence:** [`stage0/crosscheck_upstream.py:36`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:36) permits an empty input list, and [`stage0/crosscheck_upstream.py:51`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:51) merely prints differences. The script reaches the end at [`stage0/crosscheck_upstream.py:57`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:57) with exit status zero regardless of the differences.

**Failure scenario:** every compared output can differ by 255, or the LQ directory can be empty, and automation still records a successful command. This makes the claimed pixel-equivalence gate dependent on manually noticing stdout.

**Smallest fix:** require at least one input, aggregate maximum/mean differences, write a result artifact and exit nonzero unless the required tolerance—zero for the claimed pixel-identical check—is met.

### EV-06 — MAJOR: non-finite results can become successful done markers or equivalence passes

**Evidence:** [`looped_eval/metrics.py:67`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/metrics.py:67) checks only the number of metric outputs, then converts them to floats without a finiteness check. [`eval_looped.py:42`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:42) averages them unconditionally, and [`eval_looped.py:141`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:141) writes that summary as the done marker. Python’s JSON encoder permits `NaN` by default. Separately, [`stage0/assert_equivalence.py:51`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:51) updates errors with `max(old, float(diff))`; if `diff` is NaN, Python retains `old`, potentially zero, and [`stage0/assert_equivalence.py:56`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:56) reports PASS.

**Failure scenario:** a metric emits NaN after numerical instability; the unit receives a summary containing NaN and is skipped forever on rerun. A loop-path regression producing NaNs can similarly be reported as zero error by the equivalence script.

**Smallest fix:** reject non-finite metric and diagnostic values before recording rows, use `json.dumps(..., allow_nan=False)`, and explicitly require finite tensors in equivalence checks before computing maximum errors.

## Verified correct

- LQ/HQ pairing is by exact stem, rejects missing or duplicate pairs, sorts deterministically, and the six configured datasets have the expected counts and dimensions.
- Per-image CPU noise is independent of batch grouping and processing order for the intended dataset sizes; `--limit` preserves the full-list indices.
- Preprocessing, posterior-mode VAE scaling, DINOv2 features, light-decoder decoding, uint8 truncation and post-quantization colour fixing match the released non-tiled path.
- AdaIN uses the bicubic-upscaled LQ image as its source, and metrics consume the final colour-fixed uint8 image.
- The evaluator uses strict model loading, infers `loop_fuse` from weight keys, propagates `loop_state_norm`, and refuses multiple loops for plain weights.
- `n_steps` and `n_loops` reach every sampling step; the diagnostics mirror applies loops at every step and retains the same final output computation.
- PSNR/SSIM Y use pyiqa’s BT.601 YCbCr setting; RGB and YIQ variants are also recorded. LPIPS is the AlexNet default.
- Metric networks themselves are placed in evaluation mode. Per-image rows make the final partial batch correctly weighted.
- JSONL is written before the summary, so a crash before the summary does not masquerade as completion.
- Block-probe latent formula is `noise - u`; its block indexing and final-head comparison are correct.
- Repeat/skip orders correctly implement the inclusive 8–19 span.
- Teacher and student receive the same LQ latent, DINO features and explicit noise; teacher construction correctly disables auxiliary time conditioning and uses the shared 25-step sampler.
- The finite-value equivalence path genuinely compares outputs and every pass’s hidden state.
- The scoped CPU suite passes in the project environment: 11 tests passed.

G2E-R1-VERDICT-T6W1: FINDINGS
tokens used
156,297
## Findings

### EV-01 — BLOCKER: completed units can alias a different checkpoint

**Evidence:** [`eval_looped.py:27`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:27) identifies a unit only by seed, steps, loops, colour fix and limit. [`eval_looped.py:38`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:38) considers any existing summary finished, and [`eval_looped.py:160`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:160) skips it before loading the checkpoint or validating its metadata. Checkpoint tags come only from the directory basename or unrestricted `--tag` override at [`looped_eval/pipeline.py:60`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/pipeline.py:60) and [`eval_looped.py:149`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:149).

**Failure scenario:** evaluate `/runs/a/experiment` step 500, then `/runs/b/experiment` step 500 into the same output directory. Both default to `experiment_step500_ema`; the second model is silently skipped and the first model’s metrics are attributed to it. Reusing a manual tag has the same effect. Likewise, rerunning an existing unit with `--diagnostics` skips it and produces no diagnostics because that flag is absent from the identity.

**Smallest fix:** store a unit manifest containing at least the checkpoint SHA-256, `args.json` hash, canonical pair-list fingerprint and all output-affecting options. Before skipping, compare the manifest and refuse or rerun on any mismatch. Include diagnostics, batch size and save-image requirements where they alter requested output or cost reporting.

### EV-02 — BLOCKER: CLI defaults violate the locked evaluation protocol

**Evidence:** [`eval_looped.py:53`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:53) defaults to only seed 0, despite the required three-seed evaluation. [`eval_looped.py:56`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:56) defaults to wavelet, although section 11.7 locks AdaIN. Stage-0 diagnostics inherit the same stale wavelet default from [`stage0/common.py:29`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/common.py:29).

**Failure scenario:** a normal invocation that relies on defaults produces wavelet-based numbers and only one seed. Its metrics are incompatible with the locked table, and the seed standard deviation required by the decision rule cannot be computed. The existing block-probe result was in fact produced with wavelet.

**Smallest fix:** default to AdaIN and three seeds such as `0 1 2`. Alternatively, require these arguments explicitly and reject fewer than three distinct seeds outside a clearly designated stage-0 reproduction mode. Change the stage-0 diagnostic default to AdaIN while leaving the dedicated upstream cross-check explicitly wavelet-capable.

### EV-03 — BLOCKER: teacher-gap evaluation uses the wrong guidance by default

**Evidence:** the script explicitly acknowledges that released inference and the checkpoint use `cfg_scale=2.0` at [`stage0/teacher_gap.py:6`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:6), but hard-codes `default=0.5` at [`stage0/teacher_gap.py:33`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:33) and passes it into the sampler at [`stage0/teacher_gap.py:44`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:44). It also applies that single value to RealSR, whose published benchmark preset is `-0.5`, not `0.5`.

**Failure scenario:** running the documented command compares the student against a different teacher sampling configuration from both the released default and the RealSR benchmark preset. The resulting “teacher headroom” can therefore support the wrong stage-0 conclusion.

**Smallest fix:** make the CLI default `None` and use `targs.cfg_scale`—2.0 for the released teacher—unless explicitly overridden. If benchmark presets are desired instead, select them per dataset and record that protocol clearly.

### EV-04 — MAJOR: NIQE and MANIQA are tied to seed value 0, not the first requested seed

**Evidence:** [`eval_looped.py:61`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:61) defaults `nr_extra_seed` to numeric seed 0, while [`eval_looped.py:71`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:71) includes NIQE/MANIQA only when the current seed equals it.

**Failure scenario:** `--seeds 17 18 19` silently computes neither NIQE nor MANIQA, although the protocol requires them on one seed. All three summaries simply omit the metrics.

**Smallest fix:** have the default select `a.seeds[0]`; validate that any explicit nonnegative selection is present in `--seeds`. Retain `-1` only as an explicit disable option.

### EV-05 — MAJOR: the upstream pixel cross-check never fails

**Evidence:** [`stage0/crosscheck_upstream.py:36`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:36) permits an empty input list, and [`stage0/crosscheck_upstream.py:51`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:51) merely prints differences. The script reaches the end at [`stage0/crosscheck_upstream.py:57`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:57) with exit status zero regardless of the differences.

**Failure scenario:** every compared output can differ by 255, or the LQ directory can be empty, and automation still records a successful command. This makes the claimed pixel-equivalence gate dependent on manually noticing stdout.

**Smallest fix:** require at least one input, aggregate maximum/mean differences, write a result artifact and exit nonzero unless the required tolerance—zero for the claimed pixel-identical check—is met.

### EV-06 — MAJOR: non-finite results can become successful done markers or equivalence passes

**Evidence:** [`looped_eval/metrics.py:67`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/metrics.py:67) checks only the number of metric outputs, then converts them to floats without a finiteness check. [`eval_looped.py:42`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:42) averages them unconditionally, and [`eval_looped.py:141`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:141) writes that summary as the done marker. Python’s JSON encoder permits `NaN` by default. Separately, [`stage0/assert_equivalence.py:51`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:51) updates errors with `max(old, float(diff))`; if `diff` is NaN, Python retains `old`, potentially zero, and [`stage0/assert_equivalence.py:56`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:56) reports PASS.

**Failure scenario:** a metric emits NaN after numerical instability; the unit receives a summary containing NaN and is skipped forever on rerun. A loop-path regression producing NaNs can similarly be reported as zero error by the equivalence script.

**Smallest fix:** reject non-finite metric and diagnostic values before recording rows, use `json.dumps(..., allow_nan=False)`, and explicitly require finite tensors in equivalence checks before computing maximum errors.

## Verified correct

- LQ/HQ pairing is by exact stem, rejects missing or duplicate pairs, sorts deterministically, and the six configured datasets have the expected counts and dimensions.
- Per-image CPU noise is independent of batch grouping and processing order for the intended dataset sizes; `--limit` preserves the full-list indices.
- Preprocessing, posterior-mode VAE scaling, DINOv2 features, light-decoder decoding, uint8 truncation and post-quantization colour fixing match the released non-tiled path.
- AdaIN uses the bicubic-upscaled LQ image as its source, and metrics consume the final colour-fixed uint8 image.
- The evaluator uses strict model loading, infers `loop_fuse` from weight keys, propagates `loop_state_norm`, and refuses multiple loops for plain weights.
- `n_steps` and `n_loops` reach every sampling step; the diagnostics mirror applies loops at every step and retains the same final output computation.
- PSNR/SSIM Y use pyiqa’s BT.601 YCbCr setting; RGB and YIQ variants are also recorded. LPIPS is the AlexNet default.
- Metric networks themselves are placed in evaluation mode. Per-image rows make the final partial batch correctly weighted.
- JSONL is written before the summary, so a crash before the summary does not masquerade as completion.
- Block-probe latent formula is `noise - u`; its block indexing and final-head comparison are correct.
- Repeat/skip orders correctly implement the inclusive 8–19 span.
- Teacher and student receive the same LQ latent, DINO features and explicit noise; teacher construction correctly disables auxiliary time conditioning and uses the shared 25-step sampler.
- The finite-value equivalence path genuinely compares outputs and every pass’s hidden state.
- The scoped CPU suite passes in the project environment: 11 tests passed.

G2E-R1-VERDICT-T6W1: FINDINGS
