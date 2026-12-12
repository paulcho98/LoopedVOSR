OpenAI Codex v0.175.0
--------
workdir: /mnt/sde/hyunbin/LoopedVOSR
model: gpt-5.6-sol
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 01a264a4-ef18-79c1-a85b-ca8a545cfd73
--------
user
You are the independent, adversarial code reviewer for the TRAINING side of an experiment ("Looped VOSR"). The code was written by a different model family; your job is to find real defects before its numbers are trusted. Be skeptical and concrete. Do not rubber-stamp.

## What to review
Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (clone of github.com/cswry/VOSR; upstream is commit HEAD = 516f292; nothing is committed on top).
Scope of this review (the scoped diff):
- `git -C /mnt/sde/hyunbin/LoopedVOSR/VOSR diff HEAD -- models/lightningdit.py vosr.py train_vosr_distill.py`
- new files: `configs/looped/*.yml`, `configs/looped/satext_train_dataset.txt`, `tools/make_satext_list.py`, `tests/test_looped.py`, `tests/gpu_zero_fuse_equiv.py`
Out of scope (separate review): `eval_looped.py`, `looped_eval/`, `stage0/`, `tests/test_eval_core.py`.
Upstream reference for any file: `git -C /mnt/sde/hyunbin/LoopedVOSR/VOSR show HEAD:<path>`.
Specification: /mnt/sde/hyunbin/LoopedVOSR/plan.md, sections 5.1, 5.3, 5.4 and 11 (section 11 overrides earlier sections; 11.3 corrects 5.1's pseudo-code).
The working tree may still be receiving small edits (two options, `loop_state_norm` and `loop_fuse_lr_mult`, were being added when this review was dispatched); review what is on disk when you read it and say which options you saw.

## What the code is supposed to do
1. `LightningDiT` gains `loop_fuse` (zero-initialised Linear(D, D)). `forward` and `forward_flexible` take `n_loops` and `return_passes` and share one loop routine: embed once (anchor x0), time conditioning once, DINOv2 projection once; pass 1 input x0; pass k>1 input x0 + loop_fuse(h_{k-1}); head on the last pass only; no pass index. Only the last pass carries gradient and an enclosing `torch.no_grad()` must be respected. `n_loops > 1` without `loop_fuse` raises. With default arguments the module is exactly upstream.
2. With `loop_fuse` at zero the output equals the un-looped model for any `n_loops`.
3. Losses (`vosr.py`): set B = upstream `loss_fm_distill_rcgm_improved` unchanged except that every student call in a step (two gradient calls, the rollout calls) receives the same `n_loops`; the teacher is never looped; the `set_rng_state` behaviour is intact. Set A = one student call at t=1, r=0 on pure noise with the clean LQ latent and full DINOv2 features, `z_hat = eps - u`, decoded by the frozen light decoder, loss = pixel MSE + 2 x LPIPS-VGG against the ground-truth image; gradient flows through the decoder into the student, decoder parameters frozen. Set C = B + lambda_recon x A, the A term from one extra student call with the same `n_loops`.
4. Training script: new keys default to upstream behaviour. One loop-count draw per OPTIMIZER step, uniform on 1..loop_max_depth, from a generator seeded by (seed, global_step), independent of global RNG state, identical on every DDP rank, every student call and every gradient-accumulation micro-batch; controls always 1. A looped run and its control with the same seed and layout must consume identical data order, degradations and noise ("pairing"). Loading the pretrained student into a looped model must leave exactly `loop_fuse.*` missing. EMA includes `loop_fuse`. Saved clean weights and `args.json` carry what the evaluation needs. Resume (rerun the same command) must continue correctly.
5. Global batch is 32 = train_batch_size (global per micro-step, divided by process count) x gradient_accumulation_steps.

## Deliberate choices (not defects by themselves, but check they are implemented correctly)
- Looped runs use DDP `find_unused_parameters=True` because `loop_fuse` gets no gradient on n_loops == 1 steps.
- Passes other than the last receive detached inputs so the `@torch.compile` decorators do not hit the recompile limit.
- Training LPIPS is VGG (pyiqa `lpips-vgg`, as_loss); evaluation LPIPS is AlexNet.
- Set A decode and loss terms run in float32 outside bf16 autocast.
- Per-card batches: B 8, A 4, C 2, with accumulation to reach 32.
- EMA decay 0.999 for the 5K-step pilot.

## What to hunt for (not exhaustive)
- Loop semantics that differ from the specification; gradient leaking into earlier passes or being cut on the last pass; the detach trick changing values or cutting a gradient path that should exist (e.g. into x_embedder, time embedders, the DINOv2 projection, loop_fuse itself).
- Any way the looped model with default/zero fuse is not bit-identical to upstream; any change to upstream behaviour when the new keys are absent.
- `n_loops` not reaching one of the student calls, or reaching the teacher; mismatched `n_loops` between calls of a step, between ranks, or between accumulation micro-batches; off-by-one in the step used for the draw; resume changing the sequence.
- Pairing violations: anything that draws from the global CPU/CUDA RNG differently between `loop: true` and `loop: false` after the script's `set_seed`.
- Set A/C conventions: latent scaling into the decoder, image ranges for MSE and LPIPS, whether the ground-truth image is the right tensor (not overwritten, right range, right pairing with the LQ), clamp placement, dtype/autocast, whether decoder or LPIPS parameters can receive updates, whether the loss is silently detached.
- Accumulation: loss scaling, the logged values, EMA update frequency, scheduler stepping, gradient clipping, `max_train_steps` accounting, compared with upstream.
- DDP: `find_unused_parameters` side effects, what AdamW does to `loop_fuse` on n_loops == 1 steps, per-rank logging.
- `loop_state_norm` / `loop_fuse_lr_mult` if present: default path unchanged; zero-fuse equivalence under `rms`; parameter groups and resume compatibility.
- Checkpoints: missing `loop_fuse.*`, EMA/raw mix-ups, `args.json` contents, the resume path (including the auto-discovery of the latest checkpoint and the upstream `_resume` suffix trap).
- Configs: any of the six that does not implement its arm (wrong `loss_set`/`loop`, wrong init checkpoint, batch layout not summing to 32, teacher loaded or not as intended, output paths colliding).
- Tests that pass vacuously or assert the wrong thing.

## How to report
Verify every claim against the code on disk; quote file:line. Do not report style, naming, or refactoring suggestions. For each finding give: id, severity (BLOCKER = wrong numbers or a broken arm; MAJOR = likely to mislead or fail in a real run; MINOR = worth fixing, does not change conclusions), the evidence (file:line and what the code does), a concrete failure scenario (inputs/state -> wrong result), and the smallest fix. List findings most severe first. If you checked something important and found it correct, say so in one line each under "Verified correct", because that list tells the author what was actually covered.

Finish with a final line that begins with the token `G2T-R1-VERDICT-M4X9:` followed by a space and exactly one word, PASS or FINDINGS.

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll audit the scoped working-tree code against the specified plan sections and upstream HEAD, then trace training state, RNG, accumulation, checkpoint/resume, configs, and test assertions. I’ll also explicitly record whether `loop_state_norm` and `loop_fuse_lr_mult` are present.
exec
/bin/bash -lc 'git status --short && git diff --stat HEAD -- models/lightningdit.py vosr.py train_vosr_distill.py && git diff --name-status HEAD -- models/lightningdit.py vosr.py train_vosr_distill.py && find configs/looped tests tools -maxdepth 2 -type f -print | sort' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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
 models/lightningdit.py |  91 +++++++++++++++++++++++++++----------
 train_vosr_distill.py  | 121 ++++++++++++++++++++++++++++++++++++++++++-------
 vosr.py                |  59 +++++++++++++++++++-----
 3 files changed, 218 insertions(+), 53 deletions(-)
M	models/lightningdit.py
M	train_vosr_distill.py
M	vosr.py
configs/looped/A_c1.yml
configs/looped/A_loop.yml
configs/looped/A_loop_rms.yml
configs/looped/B_c1.yml
configs/looped/B_loop.yml
configs/looped/C_c1.yml
configs/looped/C_loop.yml
configs/looped/satext_train_dataset.txt
tests/__pycache__/test_eval_core.cpython-310-pytest-9.2.0.pyc
tests/__pycache__/test_looped.cpython-310-pytest-9.2.0.pyc
tests/__pycache__/test_looped.cpython-310.pyc
tests/gpu_zero_fuse_equiv.py
tests/test_eval_core.py
tests/test_looped.py
tools/make_satext_list.py

exec
/bin/bash -lc "rg -n '"'^#{1,4} |''^5'"\\.1|"'^5'"\\.3|"'^5'"\\.4|"'^11'"\\.' ../plan.md && nl -ba ../plan.md | sed -n '120,320p' && nl -ba ../plan.md | sed -n '640,940p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
1:# Looped VOSR: experiment plan
5:## 1. Goal
17:## 2. Evidence labels
26:## 3. Where the design comes from
47:## 4. VOSR facts
74:## 5. Design
76:### 5.1 Default loop
101:### 5.2 Variations
113:### 5.3 Noise and determinism
121:### 5.4 Loss sets
136:### 5.5 Controls
145:## 6. Stages
166:## 7. Evaluation
173:## 8. Decision rules
181:## 9. Verify before building
193:## 10. Sources
203:## 11. Decisions and verification, 2026-12-11
207:### 11.1 User decisions
215:### 11.2 Section 9, checked against VOSR commit `516f292` (2026-09-08)
227:### 11.3 Corrections to section 5
235:### 11.4 Evaluation rules fixed before any run [mine]
245:### 11.5 Coordination with the lipforcing session (agreed 2026-12-11 18:30 KST)
255:### 11.6 Plan sanity review (Codex, round 1 of at most 2, 2026-12-11)
262:### 11.7 Stage 0 item 1: reproduction and locked evaluation settings (2026-12-11)
280:### 11.8 Memory and speed on 48 GB cards (measured 2026-12-11)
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

exec
/bin/bash -lc "nl -ba ../plan.md | sed -n '70,140p'

git diff --no-ext-diff --unified=100 HEAD -- models/lightningdit.py" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
    70	| RealSR | 25.42 | 0.7220 | 0.2856 | 0.2110 | 69.78 |
    71	| LSDIR-val | 19.39 | 0.4300 | 0.3888 | 0.2079 | 72.42 |
    72	| ScreenSR | 21.94 | 0.6142 | 0.2198 | 0.1405 | 71.93 |
    73	
    74	## 5. Design
    75	
    76	### 5.1 Default loop
    77	
    78	```python
    79	def forward(self, x, t, r=None, z=None, n_loops=1):
    80	    x0 = self.x_embedder(x)                     # anchor: tokens of cat([lq, z_t]), computed once
    81	    c  = self.t_embedder(t) + self.r_embedder(r) * (t - r).unsqueeze(-1)
    82	    c0 = self.t_block(c)
    83	    z  = self.mlp_ca(self.layer_norm(z[0]))     # DINOv2 tokens, computed once
    84	
    85	    h = None
    86	    for k in range(n_loops):
    87	        last = (k == n_loops - 1)
    88	        with torch.set_grad_enabled(last and self.training):
    89	            a = x0 if h is None else x0 + self.loop_fuse(h)   # Linear(D, D), weight and bias zero-initialised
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
diff --git a/models/lightningdit.py b/models/lightningdit.py
index 9fc2020..d1cdc89 100644
--- a/models/lightningdit.py
+++ b/models/lightningdit.py
@@ -231,454 +231,495 @@ class LightningDiTBlock(nn.Module):
         use_qknorm=False,
         use_swiglu=False, 
         use_rmsnorm=False,
         wo_shift=False,
         z_dims=None,
         num_fused_layers=1,
         encdim_ratio=2,
         **block_kwargs
     ):
         super().__init__()
         # Initialize normalization layers
         if not use_rmsnorm:
             self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
             self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
         else:
             self.norm1 = RMSNorm(hidden_size)
             self.norm2 = RMSNorm(hidden_size)
             
         # Initialize attention layer
         self.attn = Attention(
             hidden_size,
             num_heads=num_heads,
             qkv_bias=True,
             qk_norm=use_qknorm,
             use_rmsnorm=use_rmsnorm,
             **block_kwargs
         )
         
         # Initialize MLP layer
         mlp_hidden_dim = int(hidden_size * mlp_ratio)
         approx_gelu = lambda: nn.GELU(approximate="tanh")
         if use_swiglu:
             # here we did not use SwiGLU from xformers because it is not compatible with torch.compile for now.
             self.mlp = SwiGLUFFN(hidden_size, int(2/3 * mlp_hidden_dim))
         else:
             self.mlp = Mlp(
                 in_features=hidden_size,
                 hidden_features=mlp_hidden_dim,
                 act_layer=approx_gelu,
                 drop=0
             )
 
 
         self.scale_shift_table = nn.Parameter(torch.randn(6, hidden_size) / hidden_size**0.5)
 
         self.z_dims = z_dims
         if self.z_dims is not None:
             # self.num_fused_layers = num_fused_layers
             # self.layer_weights = nn.Parameter(torch.zeros(num_fused_layers))
             # approx_gelu = lambda: nn.GELU(approximate="tanh")
             # self.layer_norm = nn.LayerNorm(self.z_dims)
             # self.mlp_ca = Mlp(
             #     in_features=self.z_dims,
             #     hidden_features=hidden_size * encdim_ratio,
             #     out_features=hidden_size,
             #     act_layer=approx_gelu,
             #     drop=0
             # )
 
             self.cross_attn = MultiHeadCrossAttention(d_model=hidden_size, num_heads=num_heads, qk_norm=use_qknorm)
             # self.cross_attn = MultiHeadCrossAttention(d_model=hidden_size, num_heads=num_heads, qk_norm=use_qknorm, **block_kwargs)
 
     @torch.compile
     def forward(self, x, c, z=None, feat_rope=None):
         B, N, C = x.shape
 
         shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
             self.scale_shift_table[None] + c.reshape(B, 6, -1)
         ).chunk(6, dim=1)
 
         x = x + gate_msa * self.attn(modulate_adasin(self.norm1(x), shift_msa, scale_msa), rope=feat_rope)
         if self.z_dims is not None:
             x = x + self.cross_attn(x, z)
         x = x + gate_mlp * self.mlp(modulate_adasin(self.norm2(x), shift_mlp, scale_mlp))
 
         return x
 
 class FinalLayer(nn.Module):
     """
     The final layer of LightningDiT.
     """
     def __init__(self, hidden_size, patch_size, out_channels, use_rmsnorm=False):
         super().__init__()
         if not use_rmsnorm:
             self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
         else:
             self.norm_final = RMSNorm(hidden_size)
         self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
         self.adaLN_modulation = nn.Sequential(
             nn.SiLU(),
             nn.Linear(hidden_size, 2 * hidden_size, bias=True)
         )
     @torch.compile
     def forward(self, x, c):
         shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
         x = modulate(self.norm_final(x), shift, scale)
         x = self.linear(x)
         return x
 
 
+def _detach(z):
+    return z.detach() if torch.is_tensor(z) else z
+
+
 class LightningDiT(nn.Module):
     """
     Diffusion model with a Transformer backbone.
     """
     def __init__(
         self,
         input_size=32,
         patch_size=2,
         in_channels=32,
         out_channels=32,
         hidden_size=1152,
         depth=28,
         num_heads=16,
         mlp_ratio=4.0,
         learn_sigma=False,
         use_qknorm=False,
         use_swiglu=False,
         use_rope=False,
         use_rmsnorm=False,
         wo_shift=False,
         use_checkpoint=False,
         z_dims=None,
         encdim_ratio=2, 
         num_fused_layers=1,
         auxiliary_time_cond=False,
+        loop_fuse=False,
+        loop_state_norm='none',
     ):
         super().__init__()
         self.learn_sigma = learn_sigma
         self.in_channels = in_channels  # lq + zt
         self.out_channels = out_channels
         self.patch_size = patch_size
         self.num_heads = num_heads
         self.use_rope = use_rope
         self.use_rmsnorm = use_rmsnorm
         self.depth = depth
         self.hidden_size = hidden_size
         self.use_checkpoint = use_checkpoint
         self.x_embedder = PatchEmbed(input_size, patch_size, self.in_channels, hidden_size, bias=True, strict_img_size=False)
         self.t_embedder = TimestepEmbedder(hidden_size)
         num_patches = self.x_embedder.num_patches
         # Will use fixed sin-cos embedding:
         # self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)
 
         # use rotary position encoding, borrow from EVA
         if self.use_rope:
             half_head_dim = hidden_size // num_heads // 2
             hw_seq_len = input_size // patch_size
             self.feat_rope = VisionRotaryEmbeddingFast(
                 dim=half_head_dim,
                 pt_seq_len=hw_seq_len,
             )
         else:
             self.feat_rope = None
 
         self.t_block = nn.Sequential(
             nn.SiLU(),
             nn.Linear(hidden_size, 6 * hidden_size, bias=True)
         )
 
         self.blocks = nn.ModuleList([
             LightningDiTBlock(hidden_size, 
                      num_heads, 
                      mlp_ratio=mlp_ratio, 
                      use_qknorm=use_qknorm, 
                      use_swiglu=use_swiglu, 
                      use_rmsnorm=use_rmsnorm,
                      wo_shift=wo_shift,
                      z_dims=z_dims,
                      num_fused_layers=num_fused_layers,
                      encdim_ratio=encdim_ratio,
                      ) for _ in range(depth)
         ])
         self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels, use_rmsnorm=use_rmsnorm)
 
         self.z_dims = z_dims
         if self.z_dims is not None:
             self.num_fused_layers = num_fused_layers
             # self.layer_weights = nn.Parameter(torch.zeros(num_fused_layers))
             approx_gelu = lambda: nn.GELU(approximate="tanh")
             self.layer_norm = nn.LayerNorm(self.z_dims)
             self.mlp_ca = Mlp(
                 in_features=self.z_dims,
                 hidden_features=hidden_size * encdim_ratio,
                 out_features=hidden_size,
                 act_layer=approx_gelu,
                 drop=0
             )
             
         self.auxiliary_time_cond = auxiliary_time_cond
         if auxiliary_time_cond:
             self.r_embedder = TimestepEmbedder(hidden_size)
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
         def _basic_init(module):
             if isinstance(module, nn.Linear):
                 torch.nn.init.xavier_uniform_(module.weight)
                 if module.bias is not None:
                     nn.init.constant_(module.bias, 0)
         self.apply(_basic_init)
 
         # Initialize (and freeze) pos_embed by sin-cos embedding:
         # pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
         # self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
 
         # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
         w = self.x_embedder.proj.weight.data
         nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
         nn.init.constant_(self.x_embedder.proj.bias, 0)
 
         # Initialize label embedding table:
         # nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)
 
         # Initialize timestep embedding MLP:
         nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
         nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
         if self.auxiliary_time_cond:
             nn.init.normal_(self.r_embedder.mlp[0].weight, std=0.02)
             nn.init.normal_(self.r_embedder.mlp[2].weight, std=0.02)
 
 
         nn.init.normal_(self.t_block[1].weight, std=0.02)
 
         # Zero-out output layers:
         nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
         nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
         nn.init.constant_(self.final_layer.linear.weight, 0)
         nn.init.constant_(self.final_layer.linear.bias, 0)
 
     def unpatchify(self, x):
         """
         x: (N, T, patch_size**2 * C)
         imgs: (N, H, W, C)
         """
         c = self.out_channels
         p = self.x_embedder.patch_size[0]
         h = w = int(x.shape[1] ** 0.5)
         assert h * w == x.shape[1]
 
         x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
         x = torch.einsum('nhwpqc->nchpwq', x)
         imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
         return imgs
 
     def enable_fused_attn(self):
         for block in self.blocks:
             block.attn.fused_attn = True
             block.cross_attn.fused_attn = True
             
     
     def disable_fused_attn(self):
         for block in self.blocks:
             block.attn.fused_attn = False
             block.cross_attn.fused_attn = False
 
-    def forward(self, x, t, r=None, z=None):
+    def forward(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
         """
         Forward pass of LightningDiT.
         x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
         t: (N,) tensor of diffusion timesteps
         r: (N,) tensor of auxiliary timesteps (shortcut endpoint)
         """
 
-        use_checkpoint = self.use_checkpoint
         x = self.x_embedder(x)
         t_raw = t                                                        # (N,) save raw timestep
         t = self.t_embedder(t)                                          # (N, D)
         r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
         c = t + r                                                        # (N, D)
 
         c0 = self.t_block(c)
 
         if self.z_dims is not None:
             z = z[0]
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
         Dynamically generate RoPE for variable-size inputs.
 
         Args:
             hw_seq_len: patch grid side length (H // patch_size)
             device: target device
             dtype: target dtype
         Returns:
             A temporary RoPE forward callable.
         """
         if not self.use_rope:
             return None
 
         half_head_dim = self.hidden_size // self.num_heads // 2
         pt_seq_len = self.x_embedder.img_size[0] // self.patch_size
 
         from einops import repeat
         theta = 10000
         freqs = 1. / (theta ** (torch.arange(0, half_head_dim, 2, device=device)[:(half_head_dim // 2)].float() / half_head_dim))
 
         t = torch.arange(hw_seq_len, device=device).float() / hw_seq_len * pt_seq_len
 
         freqs = torch.einsum('..., f -> ... f', t, freqs)
         freqs = repeat(freqs, '... n -> ... (n r)', r=2)
 
         from .pos_embed import broadcat
         freqs = broadcat((freqs[:, None, :], freqs[None, :, :]), dim=-1)
 
         freqs_cos = freqs.cos().view(-1, freqs.shape[-1]).to(dtype)
         freqs_sin = freqs.sin().view(-1, freqs.shape[-1]).to(dtype)
 
         def dynamic_rope_fn(t_input):
             from .pos_embed import rotate_half
             return t_input * freqs_cos + rotate_half(t_input) * freqs_sin
 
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
 
         current_hw_seq_len = H // self.patch_size
 
         x = self.x_embedder(x)   # (N, T, D)
         t_raw = t   
         t = self.t_embedder(t)                                          # (N, D)
         r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
         c = t + r                                                        # (N, D)
 
         c0 = self.t_block(c)
 
         if self.z_dims is not None and z is not None:
             z = z[0]
             z = self.layer_norm(z)  
             z = self.mlp_ca(z)
 
         if self.use_rope:
             train_hw_seq_len = self.x_embedder.img_size[0] // self.patch_size
             if current_hw_seq_len != train_hw_seq_len:
                 feat_rope = self._get_dynamic_rope(current_hw_seq_len, x.device, x.dtype)
             else:
                 feat_rope = self.feat_rope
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
 
   
 
 def interpolate_pos_embed_2d(pos_embed, new_size, old_size):
     """
     Interpolate 2D positional embeddings via bicubic resize.
     pos_embed: [1, old_H*old_W, D]
     new_size: (new_H, new_W)
     old_size: (old_H, old_W)
     """
     if new_size == old_size:
         return pos_embed
 
     old_H, old_W = old_size
     new_H, new_W = new_size
     D = pos_embed.shape[-1]
 
     pos_embed_2d = pos_embed.reshape(1, old_H, old_W, D).permute(0, 3, 1, 2)
 
     pos_embed_new = F.interpolate(
         pos_embed_2d,
         size=(new_H, new_W),
         mode='bicubic',
         align_corners=False
     )
 
     pos_embed_new = pos_embed_new.permute(0, 2, 3, 1).reshape(1, new_H * new_W, D)
 
     return pos_embed_new
 
 def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
     """
     grid_size: int of the grid height and width
     return:
     pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
     """
     grid_h = np.arange(grid_size, dtype=np.float32)
     grid_w = np.arange(grid_size, dtype=np.float32)
     grid = np.meshgrid(grid_w, grid_h)  # here w goes first
     grid = np.stack(grid, axis=0)
 
     grid = grid.reshape([2, 1, grid_size, grid_size])
     pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
     if cls_token and extra_tokens > 0:
         pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
     return pos_embed
 
 
 def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
     assert embed_dim % 2 == 0
 
     # use half of dimensions to encode grid_h
     emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
     emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)
 
     emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
     return emb
 
 
 def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
     """
     embed_dim: output dimension for each position
     pos: a list of positions to be encoded: size (M,)
     out: (M, D)
     """
     assert embed_dim % 2 == 0
     omega = np.arange(embed_dim // 2, dtype=np.float64)
     omega /= embed_dim / 2.
     omega = 1. / 10000**omega  # (D/2,)
 
     pos = pos.reshape(-1)  # (M,)
     out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product
 
     emb_sin = np.sin(out) # (M, D/2)
     emb_cos = np.cos(out) # (M, D/2)
 
     emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
     return emb
 

exec
/bin/bash -lc "git diff --no-ext-diff --unified=120 HEAD -- vosr.py

nl -ba vosr.py | sed -n '1,360p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
diff --git a/vosr.py b/vosr.py
index 1dacc0a..0089e72 100644
--- a/vosr.py
+++ b/vosr.py
@@ -1,352 +1,389 @@
 import torch
 import torch.nn as nn
 from einops import rearrange
 import numpy as np
 import random
 import torch.distributions as D
 
 
 def _beta_ratio(size, alpha: float, beta: float, device="cpu"):
     return D.Beta(alpha, beta).sample(size).to(device)
 
 
+def sample_n_loops(seed, step, max_depth):
+    """Loop count for one optimizer step: uniform on 1..max_depth, seeded by (seed, step) only.
+    Uses its own generator, so it never touches the global python/numpy/torch RNG."""
+    return int(np.random.default_rng([int(seed), int(step)]).integers(1, int(max_depth) + 1))
+
+
 def stopgrad(x):
     return x.detach().clone()
 
 
 def _zero_like(x):
     """Create zero tensor(s) matching x, which can be Tensor or list of Tensors."""
     if isinstance(x, (list, tuple)):
         return [torch.zeros_like(xi) for xi in x]
     return torch.zeros_like(x)
 
 
 def _set_indices(x, indices, src):
     """x[indices] = src[indices] for Tensor or list of Tensors."""
     if isinstance(x, (list, tuple)):
         for i in range(len(x)):
             x[i][indices] = src[i][indices]
     else:
         x[indices] = src[indices]
 
 
 class VOSR(nn.Module):
     def __init__(
         self,
         time_dist        = ['lognorm', -0.4, 1.0],
         cfg_ratio        = 0.10,
         cfg_scale        = 2.0,
         interp_type      = 'lin',
         u_weight         = 1,
         a = 1.0,
         b = 1.0,
         accelerator = None,
         t_start:                float = 0.0,
         t_end:                  float = 1.0,
         args=None,
     ):
         super().__init__()
         self.time_dist   = time_dist
         self.interp_type = interp_type
         self.cfg_ratio   = cfg_ratio
         self.cfg_scale   = cfg_scale
         self.args = args
         self.u_weight = u_weight
         self.device = accelerator.device
         self.a = a
         self.b = b
         self.t_start = t_start
         self.t_end = t_end
 
 
 
     def interpolate(self, cond, uncond, alpha, interp_type='linear'):
         if interp_type == 'sph':
             return alpha * cond + (1 - alpha**2)**0.5 * uncond
         elif interp_type == 'lin':
             return alpha * cond + (1 - alpha) * uncond
 
     def sample_t_r_v1(self, B, device):
         samples = torch.rand(B, 2, device=device)
         t_raw, r_raw = samples[:, 0], samples[:, 1]
         t = torch.maximum(t_raw, r_raw)
         g = _beta_ratio((B,), self.a, self.b, device)
         r = t.detach() * (1. - g)
         return t, r
 
     def _prepare_cfg_conditions(self, B, device, lq, z, cond_strength_aelq):
         """Prepare lq_weak/lq_noised/lq_mixed and z_weak/z_noised/z_mixed for CFG training.
         Fixed: use_aelq=True, use_venc=True, weak_cond_strength_venc=0, cond_strength_venc=1.
         """
         cfg_mask = torch.rand(B, device=device) < self.cfg_ratio
         cfg_indices = (cfg_mask > 0).nonzero(as_tuple=True)[0]
 
         weak_cond_strength_aelq = random.uniform(self.args.weak_cond_strength_aelq_list[0], self.args.weak_cond_strength_aelq_list[1])
         lq_weak = self.interpolate(lq, torch.zeros_like(lq), weak_cond_strength_aelq, self.interp_type)
         lq_noised = self.interpolate(lq, torch.randn_like(lq), cond_strength_aelq, interp_type='sph')
         lq_mixed = lq_noised.clone()
         lq_mixed[cfg_indices] = lq_weak[cfg_indices]
 
         # weak_cond_strength_venc=0 => z_weak is zeros
         z_weak = _zero_like(z)
         # cond_strength_venc=1, sph interp with alpha=1 => z_noised = z
         z_noised = z
         z_mixed = _zero_like(z)  # will be overwritten below
         if isinstance(z, (list, tuple)):
             z_mixed = [zi.clone() for zi in z]
         else:
             z_mixed = z.clone()
         _set_indices(z_mixed, cfg_indices, z_weak)
 
         return cfg_indices, lq_weak, lq_noised, lq_mixed, z_weak, z_noised, z_mixed
 
     def _prepare_cfg_conditions_distill(self, B, device, lq, z, cond_strength_aelq):
         """Same as _prepare_cfg_conditions but uses args.weak_cond_strength_aelq (scalar) for distill losses."""
         cfg_mask = torch.rand(B, device=device) < self.cfg_ratio
         cfg_indices = (cfg_mask > 0).nonzero(as_tuple=True)[0]
 
         lq_weak = self.interpolate(lq, torch.zeros_like(lq), self.args.weak_cond_strength_aelq, self.interp_type)
         lq_noised = self.interpolate(lq, torch.randn_like(lq), cond_strength_aelq, interp_type='sph')
         lq_mixed = lq_noised.clone()
         lq_mixed[cfg_indices] = lq_weak[cfg_indices]
 
         z_weak = _zero_like(z)
         z_noised = z
         if isinstance(z, (list, tuple)):
             z_mixed = [zi.clone() for zi in z]
         else:
             z_mixed = z.clone()
         _set_indices(z_mixed, cfg_indices, z_weak)
 
         return cfg_indices, lq_weak, lq_noised, lq_mixed, z_weak, z_noised, z_mixed
 
     def _teacher_target(self, model, model_tea, t, t_, lq_noised, lq_weak, z_t, z_noised, z_weak, z_mixed, v_target):
         """Compute teacher/self-distill target v with CFG."""
         with torch.no_grad():
             inp_cond = torch.cat([lq_noised, z_t], dim=1)
             inp_weak = torch.cat([lq_weak, z_t], dim=1)
             omega = torch.where((t_ >= self.t_start) & (t_ <= self.t_end), self.cfg_scale, 1.0)
             if model_tea is not None:
                 v_cond = model_tea(inp_cond, t=t, z=z_noised)
                 v_weak_pred = model_tea(inp_weak, t=t, z=z_weak)
                 v = v_weak_pred + omega * (v_cond - v_weak_pred)
             else:
                 v_cond = v_target
                 v_weak_pred = model(inp_weak, t=t, r=t, z=z_weak)
                 v = v_weak_pred + omega * (v_cond - v_weak_pred)
         return v
 
     # ──────────────────── Training losses ──────────────────── #
 
     def loss_fm(self, model, lq, hq, z=None, weight_dtype=None):
         B, device = hq.size(0), hq.device
         if self.time_dist[0] == 'uniform':
             t = torch.rand(B, device=device)
         elif self.time_dist[0] == 'lognorm':
             mu, sigma = self.time_dist[-2], self.time_dist[-1]
             rnd_normal = torch.randn(B, device=device)
             t = torch.sigmoid(rnd_normal * sigma + mu)
 
         t_ = rearrange(t, "b -> b 1 1 1")
 
         cond_strength_aelq = torch.sigmoid(torch.randn(B, device=device) * self.args.cond_strength_aelq_list[1] + self.args.cond_strength_aelq_list[0])
         cond_strength_aelq = rearrange(cond_strength_aelq, "b -> b 1 1 1")
 
         eps = torch.randn_like(lq)
 
         _, _, _, lq_mixed, _, _, z_mixed = self._prepare_cfg_conditions(B, device, lq, z, cond_strength_aelq)
 
         z_t = (1 - t_) * hq + t_ * eps
         inp = torch.cat([lq_mixed, z_t], dim=1)
 
         v = eps - hq
         v_current = model(inp, t, z=z_mixed)
         v_error = v_current - v
         loss = (v_error ** 2).mean()
         return loss, loss
 
     def loss_fm_distill_shortcut_improved(self, model, lq, hq, z=None, model_tea=None):
         B, device = hq.size(0), hq.device
         t, r = self.sample_t_r_v1(B, device)
         t_ = rearrange(t, "b -> b 1 1 1")
         r_ = rearrange(r, "b -> b 1 1 1")
 
         cond_strength_aelq = torch.sigmoid(torch.randn(B, device=device) * self.args.cond_strength_aelq_list[1] + self.args.cond_strength_aelq_list[0])
         cond_strength_aelq = rearrange(cond_strength_aelq, "b -> b 1 1 1")
 
         eps = torch.randn_like(lq)
         _, lq_weak, lq_noised, lq_mixed, z_weak, z_noised, z_mixed = self._prepare_cfg_conditions_distill(B, device, lq, z, cond_strength_aelq)
 
         z_t = (1 - t_) * hq + t_ * eps
         v_target = eps - hq
         inp_mixed = torch.cat([lq_mixed, z_t], dim=1)
 
         v = self._teacher_target(model, model_tea, t, t_, lq_noised, lq_weak, z_t, z_noised, z_weak, z_mixed, v_target)
 
         v_current = model(inp_mixed, t=t, r=t, z=z_mixed)
         v_loss = ((v_current - v) ** 2).mean()
 
         with torch.no_grad():
             s = (t + r) / 2
             inp_i = torch.cat([lq_mixed, z_t], dim=1)
             v1 = model(inp_i, t=t, r=s, z=z_mixed)
 
             z_s = z_t - (t_-r_)/2*v1
             inp_i = torch.cat([lq_mixed, z_s], dim=1)
             v2 = model(inp_i, t=s, r=r, z=z_mixed)
 
             integral_approx = (v1 + v2) / 2
 
         u_current = model(inp_mixed, t, r, z_mixed)
         u_loss = ((u_current - stopgrad(integral_approx)) ** 2).mean()
 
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
             t_m_ = (t_ - delta).clamp(min=r_)
             actual_delta = t_ - t_m_
             z_t_m = z_t - v * actual_delta
 
             z_cur = z_t_m
             Ft_tar = torch.zeros_like(z_t)
             for step_i in range(RCGM_N):
                 frac_start = step_i / RCGM_N
                 frac_end = (step_i + 1) / RCGM_N
                 t_step_ = t_m_ * (1 - frac_start) + r_ * frac_start
                 t_next_ = t_m_ * (1 - frac_end) + r_ * frac_end
                 dt = t_step_ - t_next_
 
                 torch.cuda.set_rng_state(rng_state)
                 inp_step = torch.cat([lq_mixed, z_cur], dim=1)
-                v_step = model(inp_step, t=t_step_.reshape(-1), r=t_next_.reshape(-1), z=z_mixed)
+                v_step = model(inp_step, t=t_step_.reshape(-1), r=t_next_.reshape(-1), z=z_mixed, n_loops=n_loops)
 
                 z_cur = z_cur - dt * v_step
                 Ft_tar = Ft_tar + v_step * dt
 
             d = (t_ - r_).clamp(min=1e-6)
             near_mask = (t_ < (r_ + delta + 1e-6))
             cof_l = torch.where(near_mask, torch.ones_like(t_), d / delta)
             cof_r = torch.where(near_mask, 1.0 / d, torch.ones_like(t_) / delta)
 
             correction = (u_current.detach() * cof_l - Ft_tar * cof_r) - v
             correction = correction.clamp(min=-1.0, max=1.0)
             rcgm_target = u_current.detach() - correction
 
         u_loss = ((u_current - stopgrad(rcgm_target)) ** 2).mean()
         return u_loss
 
-    def loss_fm_distill_rcgm_improved(self, model, lq, hq, z=None, model_tea=None):
+    def loss_fm_distill_rcgm_improved(self, model, lq, hq, z=None, model_tea=None, n_loops=1, return_terms=False):
         B, device = hq.size(0), hq.device
         DELTA_T = getattr(self.args, 'rcgm_delta_t', 0.01)
         RCGM_N = getattr(self.args, 'rcgm_n_steps', 2)
         t, r = self.sample_t_r_v1(B, device)
         t_ = rearrange(t, "b -> b 1 1 1")
         r_ = rearrange(r, "b -> b 1 1 1")
 
         cond_strength_aelq = torch.sigmoid(torch.randn(B, device=device) * self.args.cond_strength_aelq_list[1] + self.args.cond_strength_aelq_list[0])
         cond_strength_aelq = rearrange(cond_strength_aelq, "b -> b 1 1 1")
 
         eps = torch.randn_like(lq)
         _, lq_weak, lq_noised, lq_mixed, z_weak, z_noised, z_mixed = self._prepare_cfg_conditions_distill(B, device, lq, z, cond_strength_aelq)
 
         z_t = (1 - t_) * hq + t_ * eps
         v_target = eps - hq
         inp_mixed = torch.cat([lq_mixed, z_t], dim=1)
 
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
         elif schedule == "cosine":
             t_seq = torch.cos(torch.linspace(0, np.pi / 2, n_steps + 1, device=device))
         else:
             raise ValueError("schedule must be 'linear' or 'cosine'")
 
         for i in range(n_steps):
             t_cur, t_next = t_seq[i], t_seq[i + 1]
             inp = torch.cat([lq, z], dim=1)
-            u = model(inp, t_cur.repeat(B), t_next.repeat(B), venc_fea)
+            u = model(inp, t_cur.repeat(B), t_next.repeat(B), venc_fea, n_loops=n_loops)
             z = z - (t_cur - t_next) * u
 
         return z
 
     
 
     @torch.no_grad()
-    def sample_multistep_fm(self, model, lq, venc_fea=None, n_steps: int = 25, schedule: str = "linear"):
+    def sample_multistep_fm(self, model, lq, venc_fea=None, n_steps: int = 25, schedule: str = "linear", noise=None):
         B, device = lq.size(0), lq.device
 
-        eps = torch.randn_like(lq)
+        eps = torch.randn_like(lq) if noise is None else noise.to(device=lq.device, dtype=lq.dtype)
 
         # CFG condition preparation (cfg_ratio > 0 always)
         weak_cond_strength_aelq = (self.args.weak_cond_strength_aelq_list[0] + self.args.weak_cond_strength_aelq_list[1]) / 2.
         lq_weak = self.interpolate(lq, torch.zeros_like(lq), weak_cond_strength_aelq, self.interp_type)
 
         # weak_cond_strength_venc=0 => venc_fea_weak is zeros; cond_strength_venc=1 => venc_fea unchanged
         if isinstance(venc_fea, (list, tuple)):
             venc_fea_weak = [torch.zeros_like(fea) for fea in venc_fea]
         else:
             venc_fea_weak = torch.zeros_like(venc_fea) if venc_fea is not None else None
 
         z = eps
 
         if schedule == "linear":
             t_seq = torch.linspace(1., 0., n_steps + 1, device=device)
         elif schedule == "cosine":
             t_seq = torch.cos(torch.linspace(0, np.pi / 2, n_steps + 1, device=device))
         else:
             raise ValueError("schedule must be 'linear' or 'cosine'")
 
         for i in range(n_steps):
             t_cur, t_next = t_seq[i], t_seq[i + 1]
             dt = t_cur - t_next
 
             model_inp = torch.cat([lq, z], dim=1)
             model_t = t_cur.repeat(B)
             model_venc_fea = venc_fea
 
             if t_cur <= self.t_end and t_cur >= self.t_start:
                 inp_weak = torch.cat([lq_weak, z], dim=1)
                 model_inp = torch.cat([model_inp, inp_weak], dim=0)
                 model_t = model_t.repeat(2)
 
                 if venc_fea is not None:
                     if isinstance(venc_fea, (list, tuple)):
                         model_venc_fea = [torch.cat([v, w], dim=0) for v, w in zip(venc_fea, venc_fea_weak)]
                     else:
                         model_venc_fea = torch.cat([venc_fea, venc_fea_weak], dim=0)
 
             d_cur = model(model_inp, model_t, z=model_venc_fea)
 
             if t_cur <= self.t_end and t_cur >= self.t_start:
                 d_cur_cond, d_cur_weak = d_cur.chunk(2)
                 d_cur = d_cur_weak + self.cfg_scale * (d_cur_cond - d_cur_weak)
 
             z = z - dt * d_cur
 
         return z
     1	import torch
     2	import torch.nn as nn
     3	from einops import rearrange
     4	import numpy as np
     5	import random
     6	import torch.distributions as D
     7	
     8	
     9	def _beta_ratio(size, alpha: float, beta: float, device="cpu"):
    10	    return D.Beta(alpha, beta).sample(size).to(device)
    11	
    12	
    13	def sample_n_loops(seed, step, max_depth):
    14	    """Loop count for one optimizer step: uniform on 1..max_depth, seeded by (seed, step) only.
    15	    Uses its own generator, so it never touches the global python/numpy/torch RNG."""
    16	    return int(np.random.default_rng([int(seed), int(step)]).integers(1, int(max_depth) + 1))
    17	
    18	
    19	def stopgrad(x):
    20	    return x.detach().clone()
    21	
    22	
    23	def _zero_like(x):
    24	    """Create zero tensor(s) matching x, which can be Tensor or list of Tensors."""
    25	    if isinstance(x, (list, tuple)):
    26	        return [torch.zeros_like(xi) for xi in x]
    27	    return torch.zeros_like(x)
    28	
    29	
    30	def _set_indices(x, indices, src):
    31	    """x[indices] = src[indices] for Tensor or list of Tensors."""
    32	    if isinstance(x, (list, tuple)):
    33	        for i in range(len(x)):
    34	            x[i][indices] = src[i][indices]
    35	    else:
    36	        x[indices] = src[indices]
    37	
    38	
    39	class VOSR(nn.Module):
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
   211	
   212	    def _rcgm_consistency(self, model, rng_state, inp_mixed, lq_mixed, z_t, z_mixed, t, r, t_, r_, v, DELTA_T, RCGM_N, n_loops=1):
   213	        """Compute RCGM consistency loss."""
   214	        torch.cuda.set_rng_state(rng_state)
   215	        u_current = model(inp_mixed, t=t, r=r, z=z_mixed, n_loops=n_loops)
   216	
   217	        with torch.no_grad():
   218	            delta = DELTA_T
   219	            t_m_ = (t_ - delta).clamp(min=r_)
   220	            actual_delta = t_ - t_m_
   221	            z_t_m = z_t - v * actual_delta
   222	
   223	            z_cur = z_t_m
   224	            Ft_tar = torch.zeros_like(z_t)
   225	            for step_i in range(RCGM_N):
   226	                frac_start = step_i / RCGM_N
   227	                frac_end = (step_i + 1) / RCGM_N
   228	                t_step_ = t_m_ * (1 - frac_start) + r_ * frac_start
   229	                t_next_ = t_m_ * (1 - frac_end) + r_ * frac_end
   230	                dt = t_step_ - t_next_
   231	
   232	                torch.cuda.set_rng_state(rng_state)
   233	                inp_step = torch.cat([lq_mixed, z_cur], dim=1)
   234	                v_step = model(inp_step, t=t_step_.reshape(-1), r=t_next_.reshape(-1), z=z_mixed, n_loops=n_loops)
   235	
   236	                z_cur = z_cur - dt * v_step
   237	                Ft_tar = Ft_tar + v_step * dt
   238	
   239	            d = (t_ - r_).clamp(min=1e-6)
   240	            near_mask = (t_ < (r_ + delta + 1e-6))
   241	            cof_l = torch.where(near_mask, torch.ones_like(t_), d / delta)
   242	            cof_r = torch.where(near_mask, 1.0 / d, torch.ones_like(t_) / delta)
   243	
   244	            correction = (u_current.detach() * cof_l - Ft_tar * cof_r) - v
   245	            correction = correction.clamp(min=-1.0, max=1.0)
   246	            rcgm_target = u_current.detach() - correction
   247	
   248	        u_loss = ((u_current - stopgrad(rcgm_target)) ** 2).mean()
   249	        return u_loss
   250	
   251	    def loss_fm_distill_rcgm_improved(self, model, lq, hq, z=None, model_tea=None, n_loops=1, return_terms=False):
   252	        B, device = hq.size(0), hq.device
   253	        DELTA_T = getattr(self.args, 'rcgm_delta_t', 0.01)
   254	        RCGM_N = getattr(self.args, 'rcgm_n_steps', 2)
   255	        t, r = self.sample_t_r_v1(B, device)
   256	        t_ = rearrange(t, "b -> b 1 1 1")
   257	        r_ = rearrange(r, "b -> b 1 1 1")
   258	
   259	        cond_strength_aelq = torch.sigmoid(torch.randn(B, device=device) * self.args.cond_strength_aelq_list[1] + self.args.cond_strength_aelq_list[0])
   260	        cond_strength_aelq = rearrange(cond_strength_aelq, "b -> b 1 1 1")
   261	
   262	        eps = torch.randn_like(lq)
   263	        _, lq_weak, lq_noised, lq_mixed, z_weak, z_noised, z_mixed = self._prepare_cfg_conditions_distill(B, device, lq, z, cond_strength_aelq)
   264	
   265	        z_t = (1 - t_) * hq + t_ * eps
   266	        v_target = eps - hq
   267	        inp_mixed = torch.cat([lq_mixed, z_t], dim=1)
   268	
   269	        v = self._teacher_target(model, model_tea, t, t_, lq_noised, lq_weak, z_t, z_noised, z_weak, z_mixed, v_target)
   270	
   271	        rng_state = torch.cuda.get_rng_state()
   272	        v_current = model(inp_mixed, t=t, r=t, z=z_mixed, n_loops=n_loops)
   273	        v_loss = ((v_current - v) ** 2).mean()
   274	
   275	        u_loss = self._rcgm_consistency(model, rng_state, inp_mixed, lq_mixed, z_t, z_mixed, t, r, t_, r_, v, DELTA_T, RCGM_N, n_loops=n_loops)
   276	
   277	        loss = v_loss + self.u_weight * u_loss
   278	        if return_terms:
   279	            return loss, loss, {"v_loss": v_loss.detach(), "u_loss": u_loss.detach()}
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

codex
The loop API and both new tuning options are present on disk: `loop_state_norm` is implemented in the model, and `loop_fuse_lr_mult` appears in the training/config surface. I’m now tracing their initialization, optimizer grouping, and resume behavior together with the actual A/B/C data path.
exec
/bin/bash -lc 'git diff --no-ext-diff --unified=120 HEAD -- train_vosr_distill.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
diff --git a/train_vosr_distill.py b/train_vosr_distill.py
index 820c12f..bef148c 100644
--- a/train_vosr_distill.py
+++ b/train_vosr_distill.py
@@ -1,204 +1,206 @@
 import os
 import yaml
 import copy, glob
 import logging
 from collections import OrderedDict
 from tqdm import tqdm
 from models.lightningdit import LightningDiT
 from pathlib import Path
-from vosr import VOSR
+from vosr import VOSR, sample_n_loops
 from datasets import load_dataset
 from dataloaders.realsr_dataset import TxtPairDataset
 import gc
 
 
 import torch, timm
 from torch.utils.data import DataLoader
 from torchvision.utils import make_grid, save_image
 from accelerate import Accelerator
 from accelerate.logging import get_logger
-from accelerate.utils import DistributedType, ProjectConfiguration, set_seed
+from accelerate.utils import DistributedType, ProjectConfiguration, set_seed, DistributedDataParallelKwargs
 from safetensors.torch import save_file
 from diffusers.optimization import get_scheduler
 from diffusers.utils import check_min_version, make_image_grid
 my_torch_cache_root = 'preset/ckpts/torch_cache'
 os.makedirs(my_torch_cache_root, exist_ok=True)
 torch.hub.set_dir(my_torch_cache_root)
 import torchvision
 from torchvision import transforms
 from torchvision.transforms import Normalize
 from PIL import Image
-import math, json
+import math, json, time
 from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
 import pyiqa
 import os, random
 import numpy as np
 from dataloaders.realesrgan_gpu import RealESRGAN_degradation
 
 import os
 import logging
 
 
 torch.set_float32_matmul_precision("high")  # PyTorch 2.x
 torch.backends.cuda.matmul.allow_tf32 = True
 torch.backends.cudnn.allow_tf32 = True
 torch.backends.cudnn.benchmark = True
 torch.backends.cudnn.deterministic = False
 
 if hasattr(torch, '_C') and hasattr(torch._C, '_cuda_setDeviceAllocator'):
     os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
 
 def load_model_weights_with_interpolation(accelerator, target_model, state_dict, model_name="model"):
     target_model_state = target_model.state_dict()
     new_state_dict = {}
     
     for k, v in state_dict.items():
         if k in target_model_state:
             if "pos_embed" in k and v.shape != target_model_state[k].shape:
                 if accelerator.is_main_process:
                     print(f"[{model_name}] Resizing {k} from {v.shape} to {target_model_state[k].shape}")
                 
                 v_len = v.shape[1]
                 target_len = target_model_state[k].shape[1]
                 dim = v.shape[-1]
                 
                 src_size = int(math.sqrt(v_len))
                 tgt_size = int(math.sqrt(target_len))
                 
                 v_img = v.reshape(1, src_size, src_size, dim).permute(0, 3, 1, 2)
                 v_img = torch.nn.functional.interpolate(
                     v_img, size=(tgt_size, tgt_size), mode='bicubic', align_corners=False
                 )
                 v = v_img.permute(0, 2, 3, 1).reshape(1, tgt_size * tgt_size, dim)
             
             if "rope" in k or "freqs_cos" in k or "freqs_sin" in k:
                 continue
                 
             new_state_dict[k] = v
         else:
             if accelerator.is_main_process:
                 print(f"[{model_name}] Skipping key {k} (not in current model)")
 
     msg = target_model.load_state_dict(new_state_dict, strict=False)
     if accelerator.is_main_process:
         print(f"[{model_name}] Loaded weights. Missing keys: {len(msg.missing_keys)}")
+    skipped = [k for k in state_dict if k not in target_model_state]
+    return msg, skipped
          
 
 def _resolve_ckpt_dir(weight_file_path):
     """
     Given a weight file like .../checkpoint-00010000/clean_weights/ema_model.safetensors,
     walk up to find the checkpoint-XXXXXXXX directory and parse global_step.
     Returns: (ckpt_dir, global_step)  or  (None, 0).
     """
     cur = os.path.abspath(weight_file_path)
     for _ in range(5):
         cur = os.path.dirname(cur)
         basename = os.path.basename(cur)
         if basename.startswith("checkpoint-"):
             try:
                 step = int(basename.split("-")[-1])
             except ValueError:
                 step = 0
             return cur, step
     return None, 0
 
 
 def find_latest_checkpoint(args):
     """
     Resolve checkpoint path and parse global step.
     - If args.resume_ckpt is a .safetensors / .pth file, trace up to find
       the checkpoint-XXXXXXXX directory for accelerator.load_state().
     - Otherwise auto-discover the latest checkpoint directory.
     Returns: (resume_dir, global_step)
     """
     checkpoint_dir = f"{args.output_dir}/checkpoints"
     resume_ckpt = args.resume_ckpt
 
     if resume_ckpt is not None and resume_ckpt != "":
         if os.path.isfile(resume_ckpt):
             ckpt_dir, step = _resolve_ckpt_dir(resume_ckpt)
             if ckpt_dir is not None:
                 print(f"resume_ckpt file: {resume_ckpt} -> checkpoint dir: {ckpt_dir} (Step {step})")
                 return ckpt_dir, step
             else:
                 raise ValueError(
                     f"Cannot locate checkpoint-XXXXXXXX directory from: {resume_ckpt}"
                 )
         elif os.path.isdir(resume_ckpt):
             try:
                 step = int(os.path.basename(os.path.normpath(resume_ckpt)).split("-")[-1])
             except ValueError:
                 step = 0
             return resume_ckpt, step
         else:
             print(f"resume_ckpt does not exist: {resume_ckpt}. Will try auto-discovery.")
 
     elif os.path.exists(checkpoint_dir):
         subdirs = [d for d in os.listdir(checkpoint_dir) if d.startswith("checkpoint-")]
         if len(subdirs) > 0:
             subdirs.sort(key=lambda x: int(x.split("-")[-1]))
             latest_ckpt_name = subdirs[-1]
             resume_path = os.path.join(checkpoint_dir, latest_ckpt_name)
             
             try:
                 ckpt_files = os.listdir(resume_path)
                 has_model_file = any(f in ckpt_files for f in ["pytorch_model.bin", "model.safetensors", "pytorch_model.bin.index.json"])
                 if not has_model_file:
                     raise ValueError(f"Checkpoint directory missing model files: {resume_path}")
                 
                 global_step = int(latest_ckpt_name.split("-")[-1])
                 print(f"Found latest checkpoint: {resume_path} (Step {global_step})")
                 return resume_path, global_step
             except (ValueError, Exception) as e:
                 if len(subdirs) >= 2:
                     second_latest_ckpt_name = subdirs[-2]
                     resume_path = os.path.join(checkpoint_dir, second_latest_ckpt_name)
                     try:
                         global_step = int(second_latest_ckpt_name.split("-")[-1])
                         print(f"Latest checkpoint failed ({str(e)}). Using second-latest: {resume_path} (Step {global_step})")
                         return resume_path, global_step
                     except ValueError:
                         global_step = 0
                         print(f"Using second-latest checkpoint: {resume_path} (Step {global_step})")
                         return resume_path, global_step
                 else:
                     try:
                         global_step = int(latest_ckpt_name.split("-")[-1])
                     except ValueError:
                         global_step = 0
                     print(f"Warning: latest checkpoint validation failed ({str(e)}), still using: {resume_path} (Step {global_step})")
                     return resume_path, global_step
 
     return None, 0
 
 
 
 logger = get_logger(__name__)
 
 
 def normalize_report_to(report_to):
     if report_to is None:
         return None
     if isinstance(report_to, str):
         value = report_to.strip()
         if value.lower() in {"", "none", "null", "false", "off", "no"}:
             return None
         return value
     return report_to
 
 
 def report_to_wandb(report_to):
     if report_to is None:
         return False
     if isinstance(report_to, str):
         return report_to.lower() in {"wandb", "all"}
     return any(str(item).lower() in {"wandb", "all"} for item in report_to)
 
 def filter_collate_fn(batch):
     """
     Collate that keeps only Tensor (and numeric) fields and drops strings.
     Prevents metadata like 'base_name' from breaking accelerate.
     """
     if not batch:
         return {}
         
@@ -221,758 +223,843 @@ def requires_grad(model, flag=True):
 
 class SafeFileHandler(logging.FileHandler):
     """FileHandler that silently ignores flush errors on filesystems that don't support it."""
     def flush(self):
         try:
             super().flush()
         except OSError:
             pass
 
     def emit(self, record):
         try:
             super().emit(record)
         except OSError:
             pass
 
 def create_logger(logging_dir):
     """
     Create a logger that writes to a log file and stdout.
     """
     logging.basicConfig(
         level=logging.INFO,
         format='[\033[34m%(asctime)s\033[0m] %(message)s',
         datefmt='%Y-%m-%d %H:%M:%S',
         handlers=[logging.StreamHandler(), SafeFileHandler(f"{logging_dir}/log.txt")]
     )
     logger = logging.getLogger(__name__)
     return logger
 
 
 @torch.no_grad()
 def update_ema(ema_model, model, decay=0.9999):
     """
     Step the EMA model towards the current model.
     Strips DDP (module.) and torch.compile (_orig_mod.) name prefixes.
     """
     ema_params = OrderedDict(ema_model.named_parameters())
     model_params = OrderedDict(model.named_parameters())
 
     for name, param in model_params.items():
         name = name.replace("module.", "")
         name = name.replace("_orig_mod.", "")
         # TODO: Consider applying only to params that require_grad to avoid small numerical changes of pos_embed
         ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)
 
 
 def load_dinov2(args, device):
     if args.enc_type == 'dinov2b':
         encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
     elif args.enc_type == 'dinov2l':
         encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14')
     elif args.enc_type == 'dinov2g':
         encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitg14')
         # encoder.load_state_dict(checkpoint, strict=False)
 
     del encoder.head
 
     encoder.head = torch.nn.Identity()
 
     def forward_with_features(self, x, masks=None):
         # print(f'++++> x_input size is {x.shape}')
         features = {}
         layer_indices = list(range(len(self.blocks)))
 
         if isinstance(x, list):
             return self.forward_features_list(x, masks)
 
         x = self.prepare_tokens_with_masks(x, masks)
 
         for i, blk in enumerate(self.blocks):
             x = blk(x)
             if i in layer_indices:
                 features[f'layer_{i}'] = x[:, 1:]
         
         x_norm = self.norm(x)
         # print(f'++++> x_norm size is {x_norm.shape}')
         
         return features, x_norm[:, 1:]
     
     import types
     encoder.forward_with_features = types.MethodType(forward_with_features, encoder)
 
     encoder = encoder.to(device)
     encoder.eval()
 
     return encoder
 
 
 def preprocess_raw_image(x, args):
     x = x / 255.
     x = torch.nn.functional.interpolate(x, args.dinov2_size, mode='bicubic').clip(0., 1.)
     x = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)(x)
     return x
 
 
 def load_config(config_path):
     with open(config_path, 'r') as f:
         config = yaml.safe_load(f)
     return config
 
 
 def load_dataset_config(path):
     txt_paths = []
     probs = []
     with open(path, "r") as f:
         for line in f:
             line = line.strip()
             if not line or line.startswith("#"):
                 continue
             parts = [x.strip() for x in line.split(",")]
             if len(parts) == 1:
                 dataset_path, repeat = parts[0], 1
             elif len(parts) == 2:
                 dataset_path, repeat = parts[0], int(parts[1])
             else:
                 raise ValueError(f"Invalid line format: {line}")
             txt_paths.append(dataset_path)
             probs.append(repeat)
     return txt_paths, probs
 
 
-def main(config_path):
+LOOPED_DEFAULTS = dict(loss_set='B', loop=False, loop_max_depth=4, lambda_recon=0.5,
+                       inloop_eval=True, step_log=None, save_full_state=True,
+                       loop_state_norm='none', loop_fuse_lr_mult=1.0)
+
+
+def optimizer_params(model, lr, loop_fuse_lr_mult=1.0):
+    """Parameters for the optimizer: model.parameters() exactly as upstream when the multiplier is 1,
+    else two groups with loop_fuse.* at lr * loop_fuse_lr_mult."""
+    if loop_fuse_lr_mult == 1.0:
+        return model.parameters()
+    fuse = [p for n, p in model.named_parameters() if n.startswith('loop_fuse.')]
+    assert fuse, "loop_fuse_lr_mult != 1 requires loop: true"
+    rest = [p for n, p in model.named_parameters() if not n.startswith('loop_fuse.')]
+    return [{'params': rest}, {'params': fuse, 'lr': lr * loop_fuse_lr_mult}]
+
+
+def main(config_path, overrides=()):
     
     
     # Load configuration
     import os
     from argparse import Namespace
     config = load_config(config_path)
+    for kv in overrides:  # --set key=value (value parsed as YAML)
+        k, v = kv.split('=', 1)
+        config[k] = yaml.safe_load(v)
+    for k, v in LOOPED_DEFAULTS.items():
+        config.setdefault(k, v)
+    assert config['loss_set'] in ('A', 'B', 'C'), config['loss_set']
     args = Namespace(**config)
     args.report_to = normalize_report_to(getattr(args, "report_to", None))
 
 
 
     if args.train_dataset_config is not None:
         txt_paths, probs = load_dataset_config(args.train_dataset_config)
         args.train_dataset_txt_paths_list = txt_paths
         args.train_dataset_prob_paths_list = probs
 
     weak_cond_strength_aelq = f'{args.weak_cond_strength_aelq_list[0]}-{args.weak_cond_strength_aelq_list[1]}'
     cfg_param = f's{args.cfg_scale}-r{args.cfg_ratio}-wc{weak_cond_strength_aelq}'
 
     if args.time_dist[0] == 'uniform':
         td = 'uni'
     elif args.time_dist[0] == 'lognorm':
         td = f'ln_{args.time_dist[1]}_{args.time_dist[2]}'
 
     resume = '_resume' if args.resume_ckpt is not None else ''
 
     downsample_scale = 8
     channel = 4 if args.ae_type == 'sd2' else 16
     args.exp_name = (
         f'ldit_distill_bs{args.train_batch_size*args.gradient_accumulation_steps:03d}'
         f'_{args.ae_type}f{downsample_scale}c{channel}'
         f'_size{args.resolution}'
         f'_ps{args.patch_size}_psr1'
         f'_d{args.dim}'
         f'_b{args.depth}'
         f'_h{args.num_heads}'
         f'_uw{args.u_weight}'
         f'_cfg{cfg_param}'
         f'_ts{args.t_start}e{args.t_end}'
         f'_edr{args.encdim_ratio}'
         f'_td{td}'
         f'_type{args.dataset_type}'
         f'_dist{args.distill_type}'
         f"{resume}"
         f"{args.suffix}"
     )
 
                     
     print(f'===> expname is {args.exp_name}')
 
     args.output_dir = os.path.join(args.output_dir, args.exp_name)
+    if args.step_log and not os.path.isabs(args.step_log):
+        args.step_log = os.path.join(args.output_dir, args.step_log)
     
     logging_out_dir = Path(args.output_dir, args.logging_dir)
     accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=str(args.logging_dir))
 
     accelerator = Accelerator(
             gradient_accumulation_steps=args.gradient_accumulation_steps,
             mixed_precision=args.mixed_precision,
             log_with=args.report_to,
             project_config=accelerator_project_config,
+            # loop_fuse is unused on n_loops == 1 steps: let DDP tolerate it (same n_loops on every rank).
+            kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)] if args.loop else None,
         )
 
     print(f'===> choose {len(args.layer_dinov2b_list)} layer fea for CA.')
     venc = load_dinov2(args, device=accelerator.device)
     print('===> loading vision encoder')
     checkpoint_dir = f"{args.output_dir}/checkpoints"  # Stores saved model checkpoints
     if accelerator.is_main_process:
         if args.output_dir is not None:
             os.makedirs(args.output_dir, exist_ok=True)
         
         args_dict = vars(args)
         # Save to a JSON file
         json_dir = os.path.join(args.output_dir, "args.json")
         with open(json_dir, 'w') as f:
             json.dump(args_dict, f, indent=4)
         # checkpoint_dir = f"{args.output_dir}/checkpoints"  # Stores saved model checkpoints
         os.makedirs(checkpoint_dir, exist_ok=True)
         logger = create_logger(args.output_dir)
         logger.info(f"Experiment directory created at {args.output_dir}")
 
         iqa_lpips = pyiqa.create_metric('lpips', device='cuda')
         iqa_musiq = pyiqa.create_metric('musiq', device='cuda')
             
     if args.ae_type == "qwen":
         from models.qwenimage_vae2d import AutoencoderKLQwenImage2D
         model_ae = AutoencoderKLQwenImage2D.from_pretrained(args.ae_path)
     elif args.ae_type == "sd2":
         from diffusers import AutoencoderKL
         model_ae = AutoencoderKL.from_pretrained(args.ae_path, subfolder="vae")
 
     model_ae = model_ae.to(accelerator.device)
     model_ae.eval()
     
     # If passed along, set the training seed now.
     
     
     if accelerator.is_main_process:
         if args.output_dir is not None:
             os.makedirs(args.output_dir, exist_ok=True)
     
     base_channel = 4 if args.ae_type == 'sd2' else 16
 
     # Teacher: multi-step flow matching, same architecture as student, no auxiliary_time_cond
-    model_tea = LightningDiT(
+    model_tea = None if args.loss_set == 'A' else LightningDiT(
         input_size=args.resolution // 8,
         patch_size=args.patch_size,
         in_channels=2*base_channel,
         out_channels=base_channel,
         hidden_size=args.dim,
         depth=args.depth,
         num_heads=args.num_heads,
         mlp_ratio=args.mlp_ratio,
         z_dims=args.enc_dim,
         encdim_ratio=args.encdim_ratio,
         auxiliary_time_cond=False,
         use_qknorm=args.use_qknorm,
         use_swiglu=args.use_swiglu,
         use_rope=args.use_rope,
         use_rmsnorm=args.use_rmsnorm,
         wo_shift=args.wo_shift,
         num_fused_layers=len(args.layer_dinov2b_list), 
     )
 
     tea_ckpt_path = getattr(args, 'teacher_ckpt', None)
-    if tea_ckpt_path is not None:
+    if tea_ckpt_path is not None and model_tea is not None:
         from safetensors.torch import load_file as _load_file
         if tea_ckpt_path.endswith(".safetensors"):
             tea_state_dict = _load_file(tea_ckpt_path)
         else:
             tea_state_dict = torch.load(tea_ckpt_path, map_location="cpu")
         load_model_weights_with_interpolation(accelerator, model_tea, tea_state_dict, model_name="Teacher Model")
         if accelerator.is_main_process:
             print(f'=======> Loaded teacher weights from {tea_ckpt_path}')
     
-    model_tea = model_tea.to(accelerator.device)
-    model_tea.eval()
-    requires_grad(model_tea, False)
+    if model_tea is not None:
+        model_tea = model_tea.to(accelerator.device)
+        model_tea.eval()
+        requires_grad(model_tea, False)
 
-    if accelerator.is_main_process:
+    if accelerator.is_main_process and model_tea is not None:
         tea_total_params = sum(p.numel() for p in model_tea.parameters())
         logger.info(f"===========> Teacher parameters: {tea_total_params} ({tea_total_params / 1e9:.3f} B)")
 
     # Student: with auxiliary_time_cond
     model = LightningDiT(
         input_size=args.resolution // 8,
         patch_size=args.patch_size,
         in_channels=2*base_channel,
         out_channels=base_channel,
         hidden_size=args.dim,
         depth=args.depth,
         num_heads=args.num_heads,
         mlp_ratio=args.mlp_ratio,
         z_dims=args.enc_dim,
         encdim_ratio=args.encdim_ratio,
         auxiliary_time_cond=True,
         use_qknorm=args.use_qknorm,
         use_swiglu=args.use_swiglu,
         use_rope=args.use_rope,
         use_rmsnorm=args.use_rmsnorm,
         wo_shift=args.wo_shift,
         num_fused_layers=len(args.layer_dinov2b_list), 
+        loop_fuse=args.loop,
+        loop_state_norm=args.loop_state_norm,
     )
 
+    # Sets A/C: frozen light decoder (as in inference_vosr_onestep.py) and LPIPS-VGG loss.
+    # Built before set_seed, so their init-time RNG draws do not affect data/noise pairing.
+    decode_fn = lpips_loss_fn = None
+    if args.loss_set in ('A', 'C'):
+        assert args.ae_type == 'sd2', "loss sets A/C use the SD2 light decoder"
+        from models.light_decoder import LightDecoder
+        lw_ckpt = torch.load(getattr(args, 'lwdecoder_path', 'preset/ckpts/sd21_lwdecoder.pth'), map_location="cpu")
+        dec_config = lw_ckpt["config"]
+        light_decoder = LightDecoder(
+            in_channels=dec_config["in_channels"],
+            out_channels=dec_config["out_channels"],
+            block_out_channels=tuple(dec_config["block_out_channels"]),
+            layers_per_block=dec_config["layers_per_block"],
+        )
+        light_decoder.load_state_dict(lw_ckpt["model_state_dict"])
+        light_decoder = light_decoder.to(accelerator.device).eval()
+        requires_grad(light_decoder, False)
+        ae_scaling_factor = model_ae.config.scaling_factor
+        decode_fn = lambda zl: light_decoder(zl / ae_scaling_factor)  # same as tiled_vae.decode_latent, without clamp
+        lpips_loss_fn = pyiqa.create_metric('lpips-vgg', device=accelerator.device, as_loss=True)
+        lpips_loss_fn.eval()
+        requires_grad(lpips_loss_fn, False)
+
     total_params = sum(p.numel() for p in model.parameters())
     total_params_in_billion = total_params / 1e9
     if accelerator.is_main_process:
         logger.info(f"===========> Student parameters: {total_params} ({total_params_in_billion:.3f} B)")
 
     model.train()
 
     def unwrap_model(model):
         model = accelerator.unwrap_model(model)
         return model
 
     # Optimizer creation
-    params_to_optimize = model.parameters()
+    params_to_optimize = optimizer_params(model, args.learning_rate, args.loop_fuse_lr_mult)
 
     if args.use_8bit_adam:
         try:
             import bitsandbytes as bnb
         except ImportError:
             raise ImportError(
                 "To use 8-bit Adam, please install the bitsandbytes library: `pip install bitsandbytes`."
             )
 
         optimizer_class = bnb.optim.AdamW8bit
     else:
         optimizer_class = torch.optim.AdamW
 
     optimizer = optimizer_class(
             params_to_optimize,
             lr=args.learning_rate,
             betas=(args.adam_beta1, args.adam_beta2),
             weight_decay=args.adam_weight_decay,
             eps=args.adam_epsilon,
         )
 
     lr_scheduler = get_scheduler(
         args.lr_scheduler,
         optimizer=optimizer,
         num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
         num_training_steps=args.max_train_steps * accelerator.num_processes,
         num_cycles=args.lr_num_cycles,
         # power=args.lr_power,
     )
 
     weight_dtype = torch.float32
     if accelerator.mixed_precision == "fp16":
         weight_dtype = torch.float16
     elif accelerator.mixed_precision == "bf16":
         weight_dtype = torch.bfloat16
 
     degradation = RealESRGAN_degradation('params_realsr.yml', device=accelerator.device)
     
 
     global_step = 0
 
     resume_path, current_step = find_latest_checkpoint(args)
     
     if args.seed is not None:
         seed_to_use = args.seed + current_step
         set_seed(seed_to_use)
         if accelerator.is_main_process:
             logger.info(f"Seed set to {seed_to_use} (Base {args.seed} + Step {current_step})")
     
     local_batch_size = int(args.train_batch_size // accelerator.num_processes)
     
     if accelerator.is_main_process:
         logger.info(f"===========> Batch Size Debug Info (DDP):")
         logger.info(f"  args.train_batch_size (global) = {args.train_batch_size}")
         logger.info(f"  accelerator.num_processes (total GPUs) = {accelerator.num_processes}")
         logger.info(f"  local_batch_size (per GPU) = {local_batch_size}")
         logger.info(f"  gradient_accumulation_steps = {args.gradient_accumulation_steps}")
         logger.info(f"  Effective batch size per GPU = {local_batch_size * args.gradient_accumulation_steps}")
         logger.info(f"  Total effective batch size = {local_batch_size * accelerator.num_processes * args.gradient_accumulation_steps}")
         logger.info(f"  Expected total batch size = {args.train_batch_size * args.gradient_accumulation_steps}")
         if local_batch_size * accelerator.num_processes * args.gradient_accumulation_steps != args.train_batch_size * args.gradient_accumulation_steps:
             logger.warning(f"  ⚠️ WARNING: Batch size mismatch! This may cause training issues.")
     
     num_workers = args.dataloader_num_workers
     prefetch_factor = 4 if args.dataloader_num_workers > 0 else None
     
     # Create dataset
     if args.dataset_type == 'txt':
         train_dataset = TxtPairDataset(split='train', args=args)
         train_dataloader = DataLoader(
             train_dataset,
             batch_size=local_batch_size,
             shuffle=True,
             num_workers=num_workers,
             pin_memory=True,
             drop_last=True,
             persistent_workers=True if num_workers > 0 else False,
             prefetch_factor=prefetch_factor
         )
     elif args.dataset_type == 'webdataset':
         from dataloaders.realsr_dataset import build_webdataset_pipeline
         train_dataset = build_webdataset_pipeline(args, split='train')
         
         train_dataloader = DataLoader(
             train_dataset,
             batch_size=local_batch_size,
             shuffle=False,  # IterableDataset
             num_workers=args.dataloader_num_workers,
             pin_memory=True,
             drop_last=True,
             persistent_workers=True if args.dataloader_num_workers > 0 else False,
             prefetch_factor=4,
             collate_fn=filter_collate_fn,
         )
     
     
 
     if accelerator.is_main_process:
         # logger.info(f"Dataset contains {len(train_dataset):,} images")
         to_tensor = transforms.ToTensor()             # [0,1]
         to_pil    = transforms.ToPILImage()
 
 
     vosr = VOSR(
         u_weight=args.u_weight,
         time_dist=args.time_dist,
         cfg_ratio=args.cfg_ratio,
         cfg_scale=args.cfg_scale,
         interp_type=args.interp_type,
         a=args.a,
         b=args.b,
         accelerator=accelerator,
         t_start=args.t_start,
         t_end=args.t_end,
         args=args
     )
     
 
     if args.use_ema:
         ema = copy.deepcopy(model)
         ema = ema.to(accelerator.device)
         requires_grad(ema, False)
         ema.eval()
         accelerator.register_for_checkpointing(ema)
 
     model, model_ae, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
         model, model_ae, optimizer, train_dataloader, lr_scheduler
     )
 
     
     
     if resume_path:
         global_step = current_step
         if accelerator.is_main_process:
             logger.info(f"Loading state from {resume_path}")
         accelerator.load_state(resume_path)
     elif args.pretrained_ckpt:
         pretrained_path = args.pretrained_ckpt
         if accelerator.is_main_process:
             print(f'=======> Loading pretrained weights from {pretrained_path}')
         
         from safetensors.torch import load_file
 
         if pretrained_path.endswith(".safetensors"):
             state_dict = load_file(pretrained_path)
         else:
             state_dict = torch.load(pretrained_path, map_location="cpu")
 
         unwrapped_model = accelerator.unwrap_model(model)
-        load_model_weights_with_interpolation(accelerator, unwrapped_model, state_dict, model_name="Main Model")
+        load_msg, skipped_keys = load_model_weights_with_interpolation(accelerator, unwrapped_model, state_dict, model_name="Main Model")
+        # rope buffers are deliberately skipped by the loader (deterministic); anything else must match.
+        missing = set(load_msg.missing_keys) - {'feat_rope.freqs_cos', 'feat_rope.freqs_sin'}
+        expected_missing = {'loop_fuse.weight', 'loop_fuse.bias'} if args.loop else set()
+        assert missing == expected_missing and not skipped_keys and not load_msg.unexpected_keys, \
+            f"pretrained load mismatch: missing={sorted(missing)} skipped={skipped_keys} unexpected={load_msg.unexpected_keys}"
 
         if args.use_ema:
             if accelerator.is_main_process:
                 print("=======> Re-initializing EMA from loaded model weights")
             ema.load_state_dict(unwrapped_model.state_dict())
 
         global_step = 0
         if accelerator.is_main_process:
             print("=======> Optimizer and Scheduler reset. Global step set to 0.")
     else:
         global_step = 0
         
     if accelerator.is_main_process and args.report_to is not None:
         tracker_config = vars(copy.deepcopy(args))
         
         for key, value in tracker_config.items():
             if isinstance(value, list):
                 tracker_config[key] = str(value)
 
         init_kwargs = {}
         if report_to_wandb(args.report_to):
             wandb_id_file = os.path.join(args.output_dir, "wandb_id.txt")
             wandb_id = None
 
             if os.path.exists(wandb_id_file):
                 with open(wandb_id_file, 'r') as f:
                     wandb_id = f.read().strip()
                 print(f"=======> Resuming WandB run with ID: {wandb_id}")
 
             if wandb_id is None or wandb_id == "":
                 import uuid
                 wandb_id = uuid.uuid4().hex
                 os.makedirs(args.output_dir, exist_ok=True)
                 with open(wandb_id_file, 'w') as f:
                     f.write(wandb_id)
                 print(f"=======> Created new WandB run with ID: {wandb_id}")
 
             init_kwargs["wandb"] = {
                 "name": f"{args.exp_name}",
                 "dir": args.output_dir,
                 "id": wandb_id,
                 "resume": "allow"
             }
 
         accelerator.init_trackers(
             project_name=args.tracker_project_name, 
             config=tracker_config,
             init_kwargs=init_kwargs,
         )
 
     # Train!
     total_batch_size = args.train_batch_size 
     if accelerator.is_main_process:
         logger.info("***** Running training *****")
         logger.info(f"  Instantaneous batch size per device = {local_batch_size}")
         logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
         logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
         logger.info(f"  Total optimization steps = {args.max_train_steps}")
         logger.info(f"  Number of processes (GPUs) = {accelerator.num_processes}")
         logger.info(f"  Number of nodes = {accelerator.num_processes // 8 if accelerator.num_processes >= 8 else 1} (assuming 8 GPUs per node)")
         logger.info(f"  Distributed type = {accelerator.distributed_type}")
         logger.info(f"  ⚠️ DDP uses all-reduce for gradient synchronization")
         logger.info(f"  ⚠️ If communication bandwidth is high, communication time can be hidden by computation")
         logger.info(f" EXP = {args.exp_name}")
     # Training variables
     # global_step = 0
     losses = 0.0
     mse_losses = 0.0
 
     # initial_global_step = 0
     initial_global_step = global_step 
 
     # Training loop
     progress_bar = tqdm(
         range(0, args.max_train_steps),
         initial=initial_global_step,
         desc="Steps",
         # Only show the progress bar once on each machine.
         disable=not accelerator.is_local_main_process,
     )
     progress_bar.set_description("Training")
     epoch = 0
     unwrapped_model_ae = accelerator.unwrap_model(model_ae)
     
     
     unwrapped_venc = accelerator.unwrap_model(venc)
     if args.ae_type == "qwen":
         latents_mean = (
             torch.tensor(unwrapped_model_ae.config.latents_mean)
             .view(1, unwrapped_model_ae.config.z_dim, 1, 1)
             .to(unwrapped_model_ae.device, unwrapped_model_ae.dtype)
         )
         latents_std = 1.0 / torch.tensor(unwrapped_model_ae.config.latents_std).view(1, unwrapped_model_ae.config.z_dim, 1, 1).to(
             unwrapped_model_ae.device, unwrapped_model_ae.dtype
         )
 
     gc.disable()
+    step_terms, step_t0 = [], time.time()
     
     while global_step < args.max_train_steps:
         epoch += 1
         
         if epoch > 1:
             gc.collect()
             torch.cuda.empty_cache()
             
         for batch in train_dataloader:
 
             hq = batch["hq"].to(accelerator.device, non_blocking=True)
             with torch.no_grad():
                 _, lq = degradation.degrade_process(hq, resize_bak=True)
                 hq, lq = hq*2-1, lq*2-1
 
             with torch.no_grad():
                 with accelerator.autocast():
                     raw_image = (0.5*lq + 0.5)*255 
                     raw_image_ = preprocess_raw_image(raw_image, args)
                     features, x_norm = unwrapped_venc.forward_with_features(raw_image_)
                     z = [v for k, v in features.items() if k.startswith('layer_')]
                     z[-1] = x_norm
                     z = [z[i] for i in args.layer_dinov2b_list]
                     
             with accelerator.accumulate(model):
                 if global_step >= args.max_train_steps:
                     break
                     
+                hq_pix = hq  # ground-truth pixels in [-1, 1] (loss sets A/C)
+                n_loops = sample_n_loops(args.seed or 0, global_step, args.loop_max_depth) if args.loop else 1
                 with torch.no_grad():
                     combined = torch.cat([lq, hq], dim=0)
                     if args.ae_type == 'qwen':
                         combined_latent = (unwrapped_model_ae.encode(combined).latent_dist.sample() - latents_mean) * latents_std
                     elif args.ae_type == 'sd2':
                         combined_latent = unwrapped_model_ae.encode(combined.to(unwrapped_model_ae.dtype)).latent_dist.sample() * unwrapped_model_ae.config.scaling_factor
                     lq, hq = combined_latent.chunk(2, dim=0)
                 
+                terms = {}
                 with accelerator.autocast():
-                    if args.distill_type == 'shortcut':
+                    if args.loss_set == 'A':
+                        loss, terms = vosr.loss_recon_onestep(model, lq, z, hq_pix, decode_fn, lpips_loss_fn, n_loops=n_loops)
+                        loss_backward = loss
+                    elif args.loss_set == 'C':
+                        assert args.distill_type == 'rcgm'
+                        loss, loss_backward, terms = vosr.loss_set_c(model, lq, hq, z, model_tea, hq_pix, decode_fn, lpips_loss_fn,
+                                                                     n_loops=n_loops, lambda_recon=args.lambda_recon)
+                    elif args.distill_type == 'shortcut':
+                        assert not args.loop, "looping is implemented for the rcgm loss only"
                         loss, loss_backward = vosr.loss_fm_distill_shortcut_improved(model, lq, hq, z, model_tea=model_tea)
                     elif args.distill_type == 'rcgm':
-                        loss, loss_backward = vosr.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea)
+                        loss, loss_backward, terms = vosr.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea,
+                                                                                         n_loops=n_loops, return_terms=True)
                     else:
                         raise ValueError(f"Invalid distill type: {args.distill_type}")
+                if args.step_log:
+                    step_terms.append({"loss": loss.detach(), **terms})
 
                 # Backward and optimize
                 accelerator.backward(loss_backward)
                 
                 if accelerator.sync_gradients and args.max_grad_norm > 0:
                     accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                 
                 optimizer.step()
                 optimizer.zero_grad(set_to_none=True)
 
                 if accelerator.sync_gradients:
                     update_ema(ema, accelerator.unwrap_model(model), args.ema_decay)
                     # update_ema(ema, model)
                 
             # Checks if the accelerator has performed an optimization step behind the scenes
             if accelerator.sync_gradients:
                 lr_scheduler.step()              
                 progress_bar.update(1)
+                if args.step_log and accelerator.is_main_process:
+                    rec = {"step": global_step, "n_loops": n_loops}
+                    for k in step_terms[0]:  # mean over accumulation micro-batches (this process)
+                        rec[k] = torch.stack([d[k].float() for d in step_terms]).mean().item()
+                    now = time.time()
+                    rec["sec_per_step"] = now - step_t0
+                    rec["max_mem_alloc_gb"] = torch.cuda.max_memory_allocated() / 2**30
+                    with open(args.step_log, "a") as f:
+                        f.write(json.dumps(rec) + "\n")
+                    step_t0 = now
+                step_terms = []
                 global_step += 1
                 if global_step % args.checkpointing_steps == 0 and global_step > 0:
                     accelerator.wait_for_everyone()
                     gc.collect()
                     torch.cuda.empty_cache()
                     ckpt_dir = f"{checkpoint_dir}/checkpoint-{global_step:08d}"
                     
-                    accelerator.save_state(ckpt_dir)
+                    if args.save_full_state:
+                        accelerator.save_state(ckpt_dir)
                     
                     if accelerator.is_main_process:
                         import threading
                         
                         unwrapped_model = accelerator.unwrap_model(model)
                         model_state_cpu = {k: v.cpu().clone() for k, v in unwrapped_model.state_dict().items()}
                         ema_state_cpu = {k: v.cpu().clone() for k, v in ema.state_dict().items()} if args.use_ema else None
                         
                         def save_clean_weights(model_state, ema_state, save_dir):
                             os.makedirs(save_dir, exist_ok=True)
                             clean_model_dir = f"{save_dir}/clean_weights"
                             os.makedirs(clean_model_dir, exist_ok=True)
                             
                             save_file(model_state, f"{clean_model_dir}/model.safetensors")
                             if ema_state is not None:
                                 save_file(ema_state, f"{clean_model_dir}/ema_model.safetensors")
                         
                         save_thread = threading.Thread(
                             target=save_clean_weights, 
                             args=(model_state_cpu, ema_state_cpu, ckpt_dir),
                             daemon=False  # avoid thread killed mid-write on process exit
                         )
                         save_thread.start()
                         
                     accelerator.wait_for_everyone()
                     torch.cuda.empty_cache()
-                if global_step % args.inference_steps == 1 and global_step > 0:
+                if args.inloop_eval and global_step % args.inference_steps == 1 and global_step > 0:
                     if accelerator.is_main_process:   
                         model.eval()
                         lq_dir   = Path(args.test_lq_dir)
                         gt_dir   = Path(args.test_gt_dir)
 
                         sr_dir   = Path(args.output_dir, "sr", f"{global_step:08d}")
                         sr_dir.mkdir(parents=True, exist_ok=True)
 
 
                         lpips_sum, musiq_sum, n_img = 0.0, 0.0, 0
 
                         with torch.no_grad():
                             for lq_path in sorted(lq_dir.glob("*.png")):
                                 name = lq_path.stem
                                 gt_path = gt_dir / f"{name}.png"
                                 if not gt_path.exists():
                                     continue
 
                                 # lq_img = Image.open(lq_path).convert("RGB")
                                 with Image.open(lq_path) as img:
                                     lq_img = img.convert("RGB")
                                 if hasattr(args, 'test_upscale') and args.test_upscale > 1:
                                     w, h = lq_img.size
                                     lq_img = lq_img.resize((w * args.test_upscale, h * args.test_upscale), Image.LANCZOS)
 
                                 lq = to_tensor(lq_img).unsqueeze(0).to(accelerator.device)  # 0-1
                                 lq = lq * 2.0 - 1.0                                                         # -1-1
 
 
                                 with Image.open(gt_path) as img:
                                     rgb_img = img.convert("RGB")
                                     gt_01 = to_tensor(rgb_img).unsqueeze(0).to(accelerator.device)
                                 # gt_m11 = gt_01 * 2.0 - 1.0                                                             # -1-1
 
                                 with accelerator.autocast():
                                     raw_image = (0.5*lq + 0.5)*255 
                                     raw_image_ = preprocess_raw_image(raw_image, args)
                                     features, x_norm = unwrapped_venc.forward_with_features(raw_image_)
                                     z = [v for k, v in features.items() if k.startswith('layer_')]
                                     z[-1] = x_norm
                                     z = [z[i] for i in args.layer_dinov2b_list]
 
 
                                 if args.ae_type == 'qwen':
                                     lq = (unwrapped_model_ae.encode(lq).latent_dist.sample() - latents_mean) * latents_std
                                     sr_m11 = vosr.sample_onestep(ema, lq, n_steps=args.infer_steps, venc_fea=z)
                                     sr_m11 = sr_m11 / latents_std + latents_mean
                                     sr_m11 = unwrapped_model_ae.decode(sr_m11, return_dict=False)[0].clamp(-1, 1)
                                 elif args.ae_type == 'sd2':
                                     lq = unwrapped_model_ae.encode(lq).latent_dist.sample() * unwrapped_model_ae.config.scaling_factor
                                     sr_m11 = vosr.sample_onestep(ema, lq, n_steps=args.infer_steps, venc_fea=z)
                                     sr_m11 = sr_m11 / unwrapped_model_ae.config.scaling_factor
                                     sr_m11 = unwrapped_model_ae.decode(sr_m11, return_dict=False)[0].clamp(-1, 1)
                                     
                                 sr_01 = (sr_m11 + 1.0) / 2.0
                                 sr_01 = sr_01.clamp(0, 1)
                                 to_pil(sr_01.squeeze(0).cpu()).save(sr_dir / f"{name}.png")
                                 sr_01 = (sr_01 * 255).clamp(0, 255).byte()  # uint8 [0, 255]
                                 sr_01 = sr_01.float() / 255.0      # float [0, 1]
                                 
                                 lpips_sum += iqa_lpips(gt_01, sr_01.clip(0, 1))
                                 musiq_sum += iqa_musiq(sr_01.clip(0, 1))
                                 n_img += 1
 
                         if n_img:
                             lpips_avg = lpips_sum.float().item() / n_img
                             musiq_avg = musiq_sum.float().item() / n_img
 
                         logger.info(
                             f"[Eval @ step {global_step}] "
                             f"LPIPS: {lpips_avg:.4f}  "
                             f"MUSIQ: {musiq_avg:.4f}"
                         )
 
                         accelerator.log(
                             {
                                 "eval/lpips": lpips_avg,
                                 "eval/musiq": musiq_avg,
                             },
                             step=global_step
                         )
                         model.train()
                     ###############################################################################
                     # End of added eval block                                                        #
                     ###############################################################################
 
             if global_step % 50 == 0:
                 logs = {
                     "loss": loss.detach().item(), 
                     "lr": lr_scheduler.get_last_lr()[0], 
                     "v_loss": loss.item()
                 }
                 progress_bar.set_postfix(**logs)
                 
             if accelerator.is_main_process and global_step % 250 == 0:
                 logs = {
                     "loss": loss.detach().item(), 
                     "lr": lr_scheduler.get_last_lr()[0], 
                     "v_loss": loss.item()
                 }
                 accelerator.log(logs, step=global_step)
 
     gc.enable()
     gc.collect()
     
     # one_logger_callback_utils.on_train_end()            
     accelerator.wait_for_everyone()
     accelerator.end_training()
     # one_logger_callback_utils.on_app_end() 
 
 
 if __name__ == '__main__':
     import argparse
     parser = argparse.ArgumentParser()
     parser.add_argument('--config', type=str, default='configs/train_yml/vosr_fm_256_tar.yml', help='Path to config file')
+    parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='override config keys (YAML values)')
     args = parser.parse_args()
     
-    main(args.config)
+    main(args.config, args.set)

exec
/bin/bash -lc "nl -ba train_vosr_distill.py | sed -n '1,260p'
nl -ba train_vosr_distill.py | sed -n '260,560p'
nl -ba train_vosr_distill.py | sed -n '560,900p'
nl -ba train_vosr_distill.py | sed -n '900,1160p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 64ms:
     1	import os
     2	import yaml
     3	import copy, glob
     4	import logging
     5	from collections import OrderedDict
     6	from tqdm import tqdm
     7	from models.lightningdit import LightningDiT
     8	from pathlib import Path
     9	from vosr import VOSR, sample_n_loops
    10	from datasets import load_dataset
    11	from dataloaders.realsr_dataset import TxtPairDataset
    12	import gc
    13	
    14	
    15	import torch, timm
    16	from torch.utils.data import DataLoader
    17	from torchvision.utils import make_grid, save_image
    18	from accelerate import Accelerator
    19	from accelerate.logging import get_logger
    20	from accelerate.utils import DistributedType, ProjectConfiguration, set_seed, DistributedDataParallelKwargs
    21	from safetensors.torch import save_file
    22	from diffusers.optimization import get_scheduler
    23	from diffusers.utils import check_min_version, make_image_grid
    24	my_torch_cache_root = 'preset/ckpts/torch_cache'
    25	os.makedirs(my_torch_cache_root, exist_ok=True)
    26	torch.hub.set_dir(my_torch_cache_root)
    27	import torchvision
    28	from torchvision import transforms
    29	from torchvision.transforms import Normalize
    30	from PIL import Image
    31	import math, json, time
    32	from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
    33	import pyiqa
    34	import os, random
    35	import numpy as np
    36	from dataloaders.realesrgan_gpu import RealESRGAN_degradation
    37	
    38	import os
    39	import logging
    40	
    41	
    42	torch.set_float32_matmul_precision("high")  # PyTorch 2.x
    43	torch.backends.cuda.matmul.allow_tf32 = True
    44	torch.backends.cudnn.allow_tf32 = True
    45	torch.backends.cudnn.benchmark = True
    46	torch.backends.cudnn.deterministic = False
    47	
    48	if hasattr(torch, '_C') and hasattr(torch._C, '_cuda_setDeviceAllocator'):
    49	    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    50	
    51	def load_model_weights_with_interpolation(accelerator, target_model, state_dict, model_name="model"):
    52	    target_model_state = target_model.state_dict()
    53	    new_state_dict = {}
    54	    
    55	    for k, v in state_dict.items():
    56	        if k in target_model_state:
    57	            if "pos_embed" in k and v.shape != target_model_state[k].shape:
    58	                if accelerator.is_main_process:
    59	                    print(f"[{model_name}] Resizing {k} from {v.shape} to {target_model_state[k].shape}")
    60	                
    61	                v_len = v.shape[1]
    62	                target_len = target_model_state[k].shape[1]
    63	                dim = v.shape[-1]
    64	                
    65	                src_size = int(math.sqrt(v_len))
    66	                tgt_size = int(math.sqrt(target_len))
    67	                
    68	                v_img = v.reshape(1, src_size, src_size, dim).permute(0, 3, 1, 2)
    69	                v_img = torch.nn.functional.interpolate(
    70	                    v_img, size=(tgt_size, tgt_size), mode='bicubic', align_corners=False
    71	                )
    72	                v = v_img.permute(0, 2, 3, 1).reshape(1, tgt_size * tgt_size, dim)
    73	            
    74	            if "rope" in k or "freqs_cos" in k or "freqs_sin" in k:
    75	                continue
    76	                
    77	            new_state_dict[k] = v
    78	        else:
    79	            if accelerator.is_main_process:
    80	                print(f"[{model_name}] Skipping key {k} (not in current model)")
    81	
    82	    msg = target_model.load_state_dict(new_state_dict, strict=False)
    83	    if accelerator.is_main_process:
    84	        print(f"[{model_name}] Loaded weights. Missing keys: {len(msg.missing_keys)}")
    85	    skipped = [k for k in state_dict if k not in target_model_state]
    86	    return msg, skipped
    87	         
    88	
    89	def _resolve_ckpt_dir(weight_file_path):
    90	    """
    91	    Given a weight file like .../checkpoint-00010000/clean_weights/ema_model.safetensors,
    92	    walk up to find the checkpoint-XXXXXXXX directory and parse global_step.
    93	    Returns: (ckpt_dir, global_step)  or  (None, 0).
    94	    """
    95	    cur = os.path.abspath(weight_file_path)
    96	    for _ in range(5):
    97	        cur = os.path.dirname(cur)
    98	        basename = os.path.basename(cur)
    99	        if basename.startswith("checkpoint-"):
   100	            try:
   101	                step = int(basename.split("-")[-1])
   102	            except ValueError:
   103	                step = 0
   104	            return cur, step
   105	    return None, 0
   106	
   107	
   108	def find_latest_checkpoint(args):
   109	    """
   110	    Resolve checkpoint path and parse global step.
   111	    - If args.resume_ckpt is a .safetensors / .pth file, trace up to find
   112	      the checkpoint-XXXXXXXX directory for accelerator.load_state().
   113	    - Otherwise auto-discover the latest checkpoint directory.
   114	    Returns: (resume_dir, global_step)
   115	    """
   116	    checkpoint_dir = f"{args.output_dir}/checkpoints"
   117	    resume_ckpt = args.resume_ckpt
   118	
   119	    if resume_ckpt is not None and resume_ckpt != "":
   120	        if os.path.isfile(resume_ckpt):
   121	            ckpt_dir, step = _resolve_ckpt_dir(resume_ckpt)
   122	            if ckpt_dir is not None:
   123	                print(f"resume_ckpt file: {resume_ckpt} -> checkpoint dir: {ckpt_dir} (Step {step})")
   124	                return ckpt_dir, step
   125	            else:
   126	                raise ValueError(
   127	                    f"Cannot locate checkpoint-XXXXXXXX directory from: {resume_ckpt}"
   128	                )
   129	        elif os.path.isdir(resume_ckpt):
   130	            try:
   131	                step = int(os.path.basename(os.path.normpath(resume_ckpt)).split("-")[-1])
   132	            except ValueError:
   133	                step = 0
   134	            return resume_ckpt, step
   135	        else:
   136	            print(f"resume_ckpt does not exist: {resume_ckpt}. Will try auto-discovery.")
   137	
   138	    elif os.path.exists(checkpoint_dir):
   139	        subdirs = [d for d in os.listdir(checkpoint_dir) if d.startswith("checkpoint-")]
   140	        if len(subdirs) > 0:
   141	            subdirs.sort(key=lambda x: int(x.split("-")[-1]))
   142	            latest_ckpt_name = subdirs[-1]
   143	            resume_path = os.path.join(checkpoint_dir, latest_ckpt_name)
   144	            
   145	            try:
   146	                ckpt_files = os.listdir(resume_path)
   147	                has_model_file = any(f in ckpt_files for f in ["pytorch_model.bin", "model.safetensors", "pytorch_model.bin.index.json"])
   148	                if not has_model_file:
   149	                    raise ValueError(f"Checkpoint directory missing model files: {resume_path}")
   150	                
   151	                global_step = int(latest_ckpt_name.split("-")[-1])
   152	                print(f"Found latest checkpoint: {resume_path} (Step {global_step})")
   153	                return resume_path, global_step
   154	            except (ValueError, Exception) as e:
   155	                if len(subdirs) >= 2:
   156	                    second_latest_ckpt_name = subdirs[-2]
   157	                    resume_path = os.path.join(checkpoint_dir, second_latest_ckpt_name)
   158	                    try:
   159	                        global_step = int(second_latest_ckpt_name.split("-")[-1])
   160	                        print(f"Latest checkpoint failed ({str(e)}). Using second-latest: {resume_path} (Step {global_step})")
   161	                        return resume_path, global_step
   162	                    except ValueError:
   163	                        global_step = 0
   164	                        print(f"Using second-latest checkpoint: {resume_path} (Step {global_step})")
   165	                        return resume_path, global_step
   166	                else:
   167	                    try:
   168	                        global_step = int(latest_ckpt_name.split("-")[-1])
   169	                    except ValueError:
   170	                        global_step = 0
   171	                    print(f"Warning: latest checkpoint validation failed ({str(e)}), still using: {resume_path} (Step {global_step})")
   172	                    return resume_path, global_step
   173	
   174	    return None, 0
   175	
   176	
   177	
   178	logger = get_logger(__name__)
   179	
   180	
   181	def normalize_report_to(report_to):
   182	    if report_to is None:
   183	        return None
   184	    if isinstance(report_to, str):
   185	        value = report_to.strip()
   186	        if value.lower() in {"", "none", "null", "false", "off", "no"}:
   187	            return None
   188	        return value
   189	    return report_to
   190	
   191	
   192	def report_to_wandb(report_to):
   193	    if report_to is None:
   194	        return False
   195	    if isinstance(report_to, str):
   196	        return report_to.lower() in {"wandb", "all"}
   197	    return any(str(item).lower() in {"wandb", "all"} for item in report_to)
   198	
   199	def filter_collate_fn(batch):
   200	    """
   201	    Collate that keeps only Tensor (and numeric) fields and drops strings.
   202	    Prevents metadata like 'base_name' from breaking accelerate.
   203	    """
   204	    if not batch:
   205	        return {}
   206	        
   207	    filtered_batch = []
   208	    for item in batch:
   209	        clean_item = {}
   210	        for k, v in item.items():
   211	            if isinstance(v, (torch.Tensor, int, float, np.ndarray)):
   212	                clean_item[k] = v
   213	        filtered_batch.append(clean_item)
   214	    
   215	    return torch.utils.data.default_collate(filtered_batch)
   216	
   217	def requires_grad(model, flag=True):
   218	    """
   219	    Set requires_grad flag for all parameters in a model.
   220	    """
   221	    for p in model.parameters():
   222	        p.requires_grad = flag
   223	
   224	class SafeFileHandler(logging.FileHandler):
   225	    """FileHandler that silently ignores flush errors on filesystems that don't support it."""
   226	    def flush(self):
   227	        try:
   228	            super().flush()
   229	        except OSError:
   230	            pass
   231	
   232	    def emit(self, record):
   233	        try:
   234	            super().emit(record)
   235	        except OSError:
   236	            pass
   237	
   238	def create_logger(logging_dir):
   239	    """
   240	    Create a logger that writes to a log file and stdout.
   241	    """
   242	    logging.basicConfig(
   243	        level=logging.INFO,
   244	        format='[\033[34m%(asctime)s\033[0m] %(message)s',
   245	        datefmt='%Y-%m-%d %H:%M:%S',
   246	        handlers=[logging.StreamHandler(), SafeFileHandler(f"{logging_dir}/log.txt")]
   247	    )
   248	    logger = logging.getLogger(__name__)
   249	    return logger
   250	
   251	
   252	@torch.no_grad()
   253	def update_ema(ema_model, model, decay=0.9999):
   254	    """
   255	    Step the EMA model towards the current model.
   256	    Strips DDP (module.) and torch.compile (_orig_mod.) name prefixes.
   257	    """
   258	    ema_params = OrderedDict(ema_model.named_parameters())
   259	    model_params = OrderedDict(model.named_parameters())
   260	
   260	
   261	    for name, param in model_params.items():
   262	        name = name.replace("module.", "")
   263	        name = name.replace("_orig_mod.", "")
   264	        # TODO: Consider applying only to params that require_grad to avoid small numerical changes of pos_embed
   265	        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)
   266	
   267	
   268	def load_dinov2(args, device):
   269	    if args.enc_type == 'dinov2b':
   270	        encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
   271	    elif args.enc_type == 'dinov2l':
   272	        encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14')
   273	    elif args.enc_type == 'dinov2g':
   274	        encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitg14')
   275	        # encoder.load_state_dict(checkpoint, strict=False)
   276	
   277	    del encoder.head
   278	
   279	    encoder.head = torch.nn.Identity()
   280	
   281	    def forward_with_features(self, x, masks=None):
   282	        # print(f'++++> x_input size is {x.shape}')
   283	        features = {}
   284	        layer_indices = list(range(len(self.blocks)))
   285	
   286	        if isinstance(x, list):
   287	            return self.forward_features_list(x, masks)
   288	
   289	        x = self.prepare_tokens_with_masks(x, masks)
   290	
   291	        for i, blk in enumerate(self.blocks):
   292	            x = blk(x)
   293	            if i in layer_indices:
   294	                features[f'layer_{i}'] = x[:, 1:]
   295	        
   296	        x_norm = self.norm(x)
   297	        # print(f'++++> x_norm size is {x_norm.shape}')
   298	        
   299	        return features, x_norm[:, 1:]
   300	    
   301	    import types
   302	    encoder.forward_with_features = types.MethodType(forward_with_features, encoder)
   303	
   304	    encoder = encoder.to(device)
   305	    encoder.eval()
   306	
   307	    return encoder
   308	
   309	
   310	def preprocess_raw_image(x, args):
   311	    x = x / 255.
   312	    x = torch.nn.functional.interpolate(x, args.dinov2_size, mode='bicubic').clip(0., 1.)
   313	    x = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)(x)
   314	    return x
   315	
   316	
   317	def load_config(config_path):
   318	    with open(config_path, 'r') as f:
   319	        config = yaml.safe_load(f)
   320	    return config
   321	
   322	
   323	def load_dataset_config(path):
   324	    txt_paths = []
   325	    probs = []
   326	    with open(path, "r") as f:
   327	        for line in f:
   328	            line = line.strip()
   329	            if not line or line.startswith("#"):
   330	                continue
   331	            parts = [x.strip() for x in line.split(",")]
   332	            if len(parts) == 1:
   333	                dataset_path, repeat = parts[0], 1
   334	            elif len(parts) == 2:
   335	                dataset_path, repeat = parts[0], int(parts[1])
   336	            else:
   337	                raise ValueError(f"Invalid line format: {line}")
   338	            txt_paths.append(dataset_path)
   339	            probs.append(repeat)
   340	    return txt_paths, probs
   341	
   342	
   343	LOOPED_DEFAULTS = dict(loss_set='B', loop=False, loop_max_depth=4, lambda_recon=0.5,
   344	                       inloop_eval=True, step_log=None, save_full_state=True,
   345	                       loop_state_norm='none', loop_fuse_lr_mult=1.0)
   346	
   347	
   348	def optimizer_params(model, lr, loop_fuse_lr_mult=1.0):
   349	    """Parameters for the optimizer: model.parameters() exactly as upstream when the multiplier is 1,
   350	    else two groups with loop_fuse.* at lr * loop_fuse_lr_mult."""
   351	    if loop_fuse_lr_mult == 1.0:
   352	        return model.parameters()
   353	    fuse = [p for n, p in model.named_parameters() if n.startswith('loop_fuse.')]
   354	    assert fuse, "loop_fuse_lr_mult != 1 requires loop: true"
   355	    rest = [p for n, p in model.named_parameters() if not n.startswith('loop_fuse.')]
   356	    return [{'params': rest}, {'params': fuse, 'lr': lr * loop_fuse_lr_mult}]
   357	
   358	
   359	def main(config_path, overrides=()):
   360	    
   361	    
   362	    # Load configuration
   363	    import os
   364	    from argparse import Namespace
   365	    config = load_config(config_path)
   366	    for kv in overrides:  # --set key=value (value parsed as YAML)
   367	        k, v = kv.split('=', 1)
   368	        config[k] = yaml.safe_load(v)
   369	    for k, v in LOOPED_DEFAULTS.items():
   370	        config.setdefault(k, v)
   371	    assert config['loss_set'] in ('A', 'B', 'C'), config['loss_set']
   372	    args = Namespace(**config)
   373	    args.report_to = normalize_report_to(getattr(args, "report_to", None))
   374	
   375	
   376	
   377	    if args.train_dataset_config is not None:
   378	        txt_paths, probs = load_dataset_config(args.train_dataset_config)
   379	        args.train_dataset_txt_paths_list = txt_paths
   380	        args.train_dataset_prob_paths_list = probs
   381	
   382	    weak_cond_strength_aelq = f'{args.weak_cond_strength_aelq_list[0]}-{args.weak_cond_strength_aelq_list[1]}'
   383	    cfg_param = f's{args.cfg_scale}-r{args.cfg_ratio}-wc{weak_cond_strength_aelq}'
   384	
   385	    if args.time_dist[0] == 'uniform':
   386	        td = 'uni'
   387	    elif args.time_dist[0] == 'lognorm':
   388	        td = f'ln_{args.time_dist[1]}_{args.time_dist[2]}'
   389	
   390	    resume = '_resume' if args.resume_ckpt is not None else ''
   391	
   392	    downsample_scale = 8
   393	    channel = 4 if args.ae_type == 'sd2' else 16
   394	    args.exp_name = (
   395	        f'ldit_distill_bs{args.train_batch_size*args.gradient_accumulation_steps:03d}'
   396	        f'_{args.ae_type}f{downsample_scale}c{channel}'
   397	        f'_size{args.resolution}'
   398	        f'_ps{args.patch_size}_psr1'
   399	        f'_d{args.dim}'
   400	        f'_b{args.depth}'
   401	        f'_h{args.num_heads}'
   402	        f'_uw{args.u_weight}'
   403	        f'_cfg{cfg_param}'
   404	        f'_ts{args.t_start}e{args.t_end}'
   405	        f'_edr{args.encdim_ratio}'
   406	        f'_td{td}'
   407	        f'_type{args.dataset_type}'
   408	        f'_dist{args.distill_type}'
   409	        f"{resume}"
   410	        f"{args.suffix}"
   411	    )
   412	
   413	                    
   414	    print(f'===> expname is {args.exp_name}')
   415	
   416	    args.output_dir = os.path.join(args.output_dir, args.exp_name)
   417	    if args.step_log and not os.path.isabs(args.step_log):
   418	        args.step_log = os.path.join(args.output_dir, args.step_log)
   419	    
   420	    logging_out_dir = Path(args.output_dir, args.logging_dir)
   421	    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=str(args.logging_dir))
   422	
   423	    accelerator = Accelerator(
   424	            gradient_accumulation_steps=args.gradient_accumulation_steps,
   425	            mixed_precision=args.mixed_precision,
   426	            log_with=args.report_to,
   427	            project_config=accelerator_project_config,
   428	            # loop_fuse is unused on n_loops == 1 steps: let DDP tolerate it (same n_loops on every rank).
   429	            kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)] if args.loop else None,
   430	        )
   431	
   432	    print(f'===> choose {len(args.layer_dinov2b_list)} layer fea for CA.')
   433	    venc = load_dinov2(args, device=accelerator.device)
   434	    print('===> loading vision encoder')
   435	    checkpoint_dir = f"{args.output_dir}/checkpoints"  # Stores saved model checkpoints
   436	    if accelerator.is_main_process:
   437	        if args.output_dir is not None:
   438	            os.makedirs(args.output_dir, exist_ok=True)
   439	        
   440	        args_dict = vars(args)
   441	        # Save to a JSON file
   442	        json_dir = os.path.join(args.output_dir, "args.json")
   443	        with open(json_dir, 'w') as f:
   444	            json.dump(args_dict, f, indent=4)
   445	        # checkpoint_dir = f"{args.output_dir}/checkpoints"  # Stores saved model checkpoints
   446	        os.makedirs(checkpoint_dir, exist_ok=True)
   447	        logger = create_logger(args.output_dir)
   448	        logger.info(f"Experiment directory created at {args.output_dir}")
   449	
   450	        iqa_lpips = pyiqa.create_metric('lpips', device='cuda')
   451	        iqa_musiq = pyiqa.create_metric('musiq', device='cuda')
   452	            
   453	    if args.ae_type == "qwen":
   454	        from models.qwenimage_vae2d import AutoencoderKLQwenImage2D
   455	        model_ae = AutoencoderKLQwenImage2D.from_pretrained(args.ae_path)
   456	    elif args.ae_type == "sd2":
   457	        from diffusers import AutoencoderKL
   458	        model_ae = AutoencoderKL.from_pretrained(args.ae_path, subfolder="vae")
   459	
   460	    model_ae = model_ae.to(accelerator.device)
   461	    model_ae.eval()
   462	    
   463	    # If passed along, set the training seed now.
   464	    
   465	    
   466	    if accelerator.is_main_process:
   467	        if args.output_dir is not None:
   468	            os.makedirs(args.output_dir, exist_ok=True)
   469	    
   470	    base_channel = 4 if args.ae_type == 'sd2' else 16
   471	
   472	    # Teacher: multi-step flow matching, same architecture as student, no auxiliary_time_cond
   473	    model_tea = None if args.loss_set == 'A' else LightningDiT(
   474	        input_size=args.resolution // 8,
   475	        patch_size=args.patch_size,
   476	        in_channels=2*base_channel,
   477	        out_channels=base_channel,
   478	        hidden_size=args.dim,
   479	        depth=args.depth,
   480	        num_heads=args.num_heads,
   481	        mlp_ratio=args.mlp_ratio,
   482	        z_dims=args.enc_dim,
   483	        encdim_ratio=args.encdim_ratio,
   484	        auxiliary_time_cond=False,
   485	        use_qknorm=args.use_qknorm,
   486	        use_swiglu=args.use_swiglu,
   487	        use_rope=args.use_rope,
   488	        use_rmsnorm=args.use_rmsnorm,
   489	        wo_shift=args.wo_shift,
   490	        num_fused_layers=len(args.layer_dinov2b_list), 
   491	    )
   492	
   493	    tea_ckpt_path = getattr(args, 'teacher_ckpt', None)
   494	    if tea_ckpt_path is not None and model_tea is not None:
   495	        from safetensors.torch import load_file as _load_file
   496	        if tea_ckpt_path.endswith(".safetensors"):
   497	            tea_state_dict = _load_file(tea_ckpt_path)
   498	        else:
   499	            tea_state_dict = torch.load(tea_ckpt_path, map_location="cpu")
   500	        load_model_weights_with_interpolation(accelerator, model_tea, tea_state_dict, model_name="Teacher Model")
   501	        if accelerator.is_main_process:
   502	            print(f'=======> Loaded teacher weights from {tea_ckpt_path}')
   503	    
   504	    if model_tea is not None:
   505	        model_tea = model_tea.to(accelerator.device)
   506	        model_tea.eval()
   507	        requires_grad(model_tea, False)
   508	
   509	    if accelerator.is_main_process and model_tea is not None:
   510	        tea_total_params = sum(p.numel() for p in model_tea.parameters())
   511	        logger.info(f"===========> Teacher parameters: {tea_total_params} ({tea_total_params / 1e9:.3f} B)")
   512	
   513	    # Student: with auxiliary_time_cond
   514	    model = LightningDiT(
   515	        input_size=args.resolution // 8,
   516	        patch_size=args.patch_size,
   517	        in_channels=2*base_channel,
   518	        out_channels=base_channel,
   519	        hidden_size=args.dim,
   520	        depth=args.depth,
   521	        num_heads=args.num_heads,
   522	        mlp_ratio=args.mlp_ratio,
   523	        z_dims=args.enc_dim,
   524	        encdim_ratio=args.encdim_ratio,
   525	        auxiliary_time_cond=True,
   526	        use_qknorm=args.use_qknorm,
   527	        use_swiglu=args.use_swiglu,
   528	        use_rope=args.use_rope,
   529	        use_rmsnorm=args.use_rmsnorm,
   530	        wo_shift=args.wo_shift,
   531	        num_fused_layers=len(args.layer_dinov2b_list), 
   532	        loop_fuse=args.loop,
   533	        loop_state_norm=args.loop_state_norm,
   534	    )
   535	
   536	    # Sets A/C: frozen light decoder (as in inference_vosr_onestep.py) and LPIPS-VGG loss.
   537	    # Built before set_seed, so their init-time RNG draws do not affect data/noise pairing.
   538	    decode_fn = lpips_loss_fn = None
   539	    if args.loss_set in ('A', 'C'):
   540	        assert args.ae_type == 'sd2', "loss sets A/C use the SD2 light decoder"
   541	        from models.light_decoder import LightDecoder
   542	        lw_ckpt = torch.load(getattr(args, 'lwdecoder_path', 'preset/ckpts/sd21_lwdecoder.pth'), map_location="cpu")
   543	        dec_config = lw_ckpt["config"]
   544	        light_decoder = LightDecoder(
   545	            in_channels=dec_config["in_channels"],
   546	            out_channels=dec_config["out_channels"],
   547	            block_out_channels=tuple(dec_config["block_out_channels"]),
   548	            layers_per_block=dec_config["layers_per_block"],
   549	        )
   550	        light_decoder.load_state_dict(lw_ckpt["model_state_dict"])
   551	        light_decoder = light_decoder.to(accelerator.device).eval()
   552	        requires_grad(light_decoder, False)
   553	        ae_scaling_factor = model_ae.config.scaling_factor
   554	        decode_fn = lambda zl: light_decoder(zl / ae_scaling_factor)  # same as tiled_vae.decode_latent, without clamp
   555	        lpips_loss_fn = pyiqa.create_metric('lpips-vgg', device=accelerator.device, as_loss=True)
   556	        lpips_loss_fn.eval()
   557	        requires_grad(lpips_loss_fn, False)
   558	
   559	    total_params = sum(p.numel() for p in model.parameters())
   560	    total_params_in_billion = total_params / 1e9
   560	    total_params_in_billion = total_params / 1e9
   561	    if accelerator.is_main_process:
   562	        logger.info(f"===========> Student parameters: {total_params} ({total_params_in_billion:.3f} B)")
   563	
   564	    model.train()
   565	
   566	    def unwrap_model(model):
   567	        model = accelerator.unwrap_model(model)
   568	        return model
   569	
   570	    # Optimizer creation
   571	    params_to_optimize = optimizer_params(model, args.learning_rate, args.loop_fuse_lr_mult)
   572	
   573	    if args.use_8bit_adam:
   574	        try:
   575	            import bitsandbytes as bnb
   576	        except ImportError:
   577	            raise ImportError(
   578	                "To use 8-bit Adam, please install the bitsandbytes library: `pip install bitsandbytes`."
   579	            )
   580	
   581	        optimizer_class = bnb.optim.AdamW8bit
   582	    else:
   583	        optimizer_class = torch.optim.AdamW
   584	
   585	    optimizer = optimizer_class(
   586	            params_to_optimize,
   587	            lr=args.learning_rate,
   588	            betas=(args.adam_beta1, args.adam_beta2),
   589	            weight_decay=args.adam_weight_decay,
   590	            eps=args.adam_epsilon,
   591	        )
   592	
   593	    lr_scheduler = get_scheduler(
   594	        args.lr_scheduler,
   595	        optimizer=optimizer,
   596	        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
   597	        num_training_steps=args.max_train_steps * accelerator.num_processes,
   598	        num_cycles=args.lr_num_cycles,
   599	        # power=args.lr_power,
   600	    )
   601	
   602	    weight_dtype = torch.float32
   603	    if accelerator.mixed_precision == "fp16":
   604	        weight_dtype = torch.float16
   605	    elif accelerator.mixed_precision == "bf16":
   606	        weight_dtype = torch.bfloat16
   607	
   608	    degradation = RealESRGAN_degradation('params_realsr.yml', device=accelerator.device)
   609	    
   610	
   611	    global_step = 0
   612	
   613	    resume_path, current_step = find_latest_checkpoint(args)
   614	    
   615	    if args.seed is not None:
   616	        seed_to_use = args.seed + current_step
   617	        set_seed(seed_to_use)
   618	        if accelerator.is_main_process:
   619	            logger.info(f"Seed set to {seed_to_use} (Base {args.seed} + Step {current_step})")
   620	    
   621	    local_batch_size = int(args.train_batch_size // accelerator.num_processes)
   622	    
   623	    if accelerator.is_main_process:
   624	        logger.info(f"===========> Batch Size Debug Info (DDP):")
   625	        logger.info(f"  args.train_batch_size (global) = {args.train_batch_size}")
   626	        logger.info(f"  accelerator.num_processes (total GPUs) = {accelerator.num_processes}")
   627	        logger.info(f"  local_batch_size (per GPU) = {local_batch_size}")
   628	        logger.info(f"  gradient_accumulation_steps = {args.gradient_accumulation_steps}")
   629	        logger.info(f"  Effective batch size per GPU = {local_batch_size * args.gradient_accumulation_steps}")
   630	        logger.info(f"  Total effective batch size = {local_batch_size * accelerator.num_processes * args.gradient_accumulation_steps}")
   631	        logger.info(f"  Expected total batch size = {args.train_batch_size * args.gradient_accumulation_steps}")
   632	        if local_batch_size * accelerator.num_processes * args.gradient_accumulation_steps != args.train_batch_size * args.gradient_accumulation_steps:
   633	            logger.warning(f"  ⚠️ WARNING: Batch size mismatch! This may cause training issues.")
   634	    
   635	    num_workers = args.dataloader_num_workers
   636	    prefetch_factor = 4 if args.dataloader_num_workers > 0 else None
   637	    
   638	    # Create dataset
   639	    if args.dataset_type == 'txt':
   640	        train_dataset = TxtPairDataset(split='train', args=args)
   641	        train_dataloader = DataLoader(
   642	            train_dataset,
   643	            batch_size=local_batch_size,
   644	            shuffle=True,
   645	            num_workers=num_workers,
   646	            pin_memory=True,
   647	            drop_last=True,
   648	            persistent_workers=True if num_workers > 0 else False,
   649	            prefetch_factor=prefetch_factor
   650	        )
   651	    elif args.dataset_type == 'webdataset':
   652	        from dataloaders.realsr_dataset import build_webdataset_pipeline
   653	        train_dataset = build_webdataset_pipeline(args, split='train')
   654	        
   655	        train_dataloader = DataLoader(
   656	            train_dataset,
   657	            batch_size=local_batch_size,
   658	            shuffle=False,  # IterableDataset
   659	            num_workers=args.dataloader_num_workers,
   660	            pin_memory=True,
   661	            drop_last=True,
   662	            persistent_workers=True if args.dataloader_num_workers > 0 else False,
   663	            prefetch_factor=4,
   664	            collate_fn=filter_collate_fn,
   665	        )
   666	    
   667	    
   668	
   669	    if accelerator.is_main_process:
   670	        # logger.info(f"Dataset contains {len(train_dataset):,} images")
   671	        to_tensor = transforms.ToTensor()             # [0,1]
   672	        to_pil    = transforms.ToPILImage()
   673	
   674	
   675	    vosr = VOSR(
   676	        u_weight=args.u_weight,
   677	        time_dist=args.time_dist,
   678	        cfg_ratio=args.cfg_ratio,
   679	        cfg_scale=args.cfg_scale,
   680	        interp_type=args.interp_type,
   681	        a=args.a,
   682	        b=args.b,
   683	        accelerator=accelerator,
   684	        t_start=args.t_start,
   685	        t_end=args.t_end,
   686	        args=args
   687	    )
   688	    
   689	
   690	    if args.use_ema:
   691	        ema = copy.deepcopy(model)
   692	        ema = ema.to(accelerator.device)
   693	        requires_grad(ema, False)
   694	        ema.eval()
   695	        accelerator.register_for_checkpointing(ema)
   696	
   697	    model, model_ae, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
   698	        model, model_ae, optimizer, train_dataloader, lr_scheduler
   699	    )
   700	
   701	    
   702	    
   703	    if resume_path:
   704	        global_step = current_step
   705	        if accelerator.is_main_process:
   706	            logger.info(f"Loading state from {resume_path}")
   707	        accelerator.load_state(resume_path)
   708	    elif args.pretrained_ckpt:
   709	        pretrained_path = args.pretrained_ckpt
   710	        if accelerator.is_main_process:
   711	            print(f'=======> Loading pretrained weights from {pretrained_path}')
   712	        
   713	        from safetensors.torch import load_file
   714	
   715	        if pretrained_path.endswith(".safetensors"):
   716	            state_dict = load_file(pretrained_path)
   717	        else:
   718	            state_dict = torch.load(pretrained_path, map_location="cpu")
   719	
   720	        unwrapped_model = accelerator.unwrap_model(model)
   721	        load_msg, skipped_keys = load_model_weights_with_interpolation(accelerator, unwrapped_model, state_dict, model_name="Main Model")
   722	        # rope buffers are deliberately skipped by the loader (deterministic); anything else must match.
   723	        missing = set(load_msg.missing_keys) - {'feat_rope.freqs_cos', 'feat_rope.freqs_sin'}
   724	        expected_missing = {'loop_fuse.weight', 'loop_fuse.bias'} if args.loop else set()
   725	        assert missing == expected_missing and not skipped_keys and not load_msg.unexpected_keys, \
   726	            f"pretrained load mismatch: missing={sorted(missing)} skipped={skipped_keys} unexpected={load_msg.unexpected_keys}"
   727	
   728	        if args.use_ema:
   729	            if accelerator.is_main_process:
   730	                print("=======> Re-initializing EMA from loaded model weights")
   731	            ema.load_state_dict(unwrapped_model.state_dict())
   732	
   733	        global_step = 0
   734	        if accelerator.is_main_process:
   735	            print("=======> Optimizer and Scheduler reset. Global step set to 0.")
   736	    else:
   737	        global_step = 0
   738	        
   739	    if accelerator.is_main_process and args.report_to is not None:
   740	        tracker_config = vars(copy.deepcopy(args))
   741	        
   742	        for key, value in tracker_config.items():
   743	            if isinstance(value, list):
   744	                tracker_config[key] = str(value)
   745	
   746	        init_kwargs = {}
   747	        if report_to_wandb(args.report_to):
   748	            wandb_id_file = os.path.join(args.output_dir, "wandb_id.txt")
   749	            wandb_id = None
   750	
   751	            if os.path.exists(wandb_id_file):
   752	                with open(wandb_id_file, 'r') as f:
   753	                    wandb_id = f.read().strip()
   754	                print(f"=======> Resuming WandB run with ID: {wandb_id}")
   755	
   756	            if wandb_id is None or wandb_id == "":
   757	                import uuid
   758	                wandb_id = uuid.uuid4().hex
   759	                os.makedirs(args.output_dir, exist_ok=True)
   760	                with open(wandb_id_file, 'w') as f:
   761	                    f.write(wandb_id)
   762	                print(f"=======> Created new WandB run with ID: {wandb_id}")
   763	
   764	            init_kwargs["wandb"] = {
   765	                "name": f"{args.exp_name}",
   766	                "dir": args.output_dir,
   767	                "id": wandb_id,
   768	                "resume": "allow"
   769	            }
   770	
   771	        accelerator.init_trackers(
   772	            project_name=args.tracker_project_name, 
   773	            config=tracker_config,
   774	            init_kwargs=init_kwargs,
   775	        )
   776	
   777	    # Train!
   778	    total_batch_size = args.train_batch_size 
   779	    if accelerator.is_main_process:
   780	        logger.info("***** Running training *****")
   781	        logger.info(f"  Instantaneous batch size per device = {local_batch_size}")
   782	        logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
   783	        logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
   784	        logger.info(f"  Total optimization steps = {args.max_train_steps}")
   785	        logger.info(f"  Number of processes (GPUs) = {accelerator.num_processes}")
   786	        logger.info(f"  Number of nodes = {accelerator.num_processes // 8 if accelerator.num_processes >= 8 else 1} (assuming 8 GPUs per node)")
   787	        logger.info(f"  Distributed type = {accelerator.distributed_type}")
   788	        logger.info(f"  ⚠️ DDP uses all-reduce for gradient synchronization")
   789	        logger.info(f"  ⚠️ If communication bandwidth is high, communication time can be hidden by computation")
   790	        logger.info(f" EXP = {args.exp_name}")
   791	    # Training variables
   792	    # global_step = 0
   793	    losses = 0.0
   794	    mse_losses = 0.0
   795	
   796	    # initial_global_step = 0
   797	    initial_global_step = global_step 
   798	
   799	    # Training loop
   800	    progress_bar = tqdm(
   801	        range(0, args.max_train_steps),
   802	        initial=initial_global_step,
   803	        desc="Steps",
   804	        # Only show the progress bar once on each machine.
   805	        disable=not accelerator.is_local_main_process,
   806	    )
   807	    progress_bar.set_description("Training")
   808	    epoch = 0
   809	    unwrapped_model_ae = accelerator.unwrap_model(model_ae)
   810	    
   811	    
   812	    unwrapped_venc = accelerator.unwrap_model(venc)
   813	    if args.ae_type == "qwen":
   814	        latents_mean = (
   815	            torch.tensor(unwrapped_model_ae.config.latents_mean)
   816	            .view(1, unwrapped_model_ae.config.z_dim, 1, 1)
   817	            .to(unwrapped_model_ae.device, unwrapped_model_ae.dtype)
   818	        )
   819	        latents_std = 1.0 / torch.tensor(unwrapped_model_ae.config.latents_std).view(1, unwrapped_model_ae.config.z_dim, 1, 1).to(
   820	            unwrapped_model_ae.device, unwrapped_model_ae.dtype
   821	        )
   822	
   823	    gc.disable()
   824	    step_terms, step_t0 = [], time.time()
   825	    
   826	    while global_step < args.max_train_steps:
   827	        epoch += 1
   828	        
   829	        if epoch > 1:
   830	            gc.collect()
   831	            torch.cuda.empty_cache()
   832	            
   833	        for batch in train_dataloader:
   834	
   835	            hq = batch["hq"].to(accelerator.device, non_blocking=True)
   836	            with torch.no_grad():
   837	                _, lq = degradation.degrade_process(hq, resize_bak=True)
   838	                hq, lq = hq*2-1, lq*2-1
   839	
   840	            with torch.no_grad():
   841	                with accelerator.autocast():
   842	                    raw_image = (0.5*lq + 0.5)*255 
   843	                    raw_image_ = preprocess_raw_image(raw_image, args)
   844	                    features, x_norm = unwrapped_venc.forward_with_features(raw_image_)
   845	                    z = [v for k, v in features.items() if k.startswith('layer_')]
   846	                    z[-1] = x_norm
   847	                    z = [z[i] for i in args.layer_dinov2b_list]
   848	                    
   849	            with accelerator.accumulate(model):
   850	                if global_step >= args.max_train_steps:
   851	                    break
   852	                    
   853	                hq_pix = hq  # ground-truth pixels in [-1, 1] (loss sets A/C)
   854	                n_loops = sample_n_loops(args.seed or 0, global_step, args.loop_max_depth) if args.loop else 1
   855	                with torch.no_grad():
   856	                    combined = torch.cat([lq, hq], dim=0)
   857	                    if args.ae_type == 'qwen':
   858	                        combined_latent = (unwrapped_model_ae.encode(combined).latent_dist.sample() - latents_mean) * latents_std
   859	                    elif args.ae_type == 'sd2':
   860	                        combined_latent = unwrapped_model_ae.encode(combined.to(unwrapped_model_ae.dtype)).latent_dist.sample() * unwrapped_model_ae.config.scaling_factor
   861	                    lq, hq = combined_latent.chunk(2, dim=0)
   862	                
   863	                terms = {}
   864	                with accelerator.autocast():
   865	                    if args.loss_set == 'A':
   866	                        loss, terms = vosr.loss_recon_onestep(model, lq, z, hq_pix, decode_fn, lpips_loss_fn, n_loops=n_loops)
   867	                        loss_backward = loss
   868	                    elif args.loss_set == 'C':
   869	                        assert args.distill_type == 'rcgm'
   870	                        loss, loss_backward, terms = vosr.loss_set_c(model, lq, hq, z, model_tea, hq_pix, decode_fn, lpips_loss_fn,
   871	                                                                     n_loops=n_loops, lambda_recon=args.lambda_recon)
   872	                    elif args.distill_type == 'shortcut':
   873	                        assert not args.loop, "looping is implemented for the rcgm loss only"
   874	                        loss, loss_backward = vosr.loss_fm_distill_shortcut_improved(model, lq, hq, z, model_tea=model_tea)
   875	                    elif args.distill_type == 'rcgm':
   876	                        loss, loss_backward, terms = vosr.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea,
   877	                                                                                         n_loops=n_loops, return_terms=True)
   878	                    else:
   879	                        raise ValueError(f"Invalid distill type: {args.distill_type}")
   880	                if args.step_log:
   881	                    step_terms.append({"loss": loss.detach(), **terms})
   882	
   883	                # Backward and optimize
   884	                accelerator.backward(loss_backward)
   885	                
   886	                if accelerator.sync_gradients and args.max_grad_norm > 0:
   887	                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
   888	                
   889	                optimizer.step()
   890	                optimizer.zero_grad(set_to_none=True)
   891	
   892	                if accelerator.sync_gradients:
   893	                    update_ema(ema, accelerator.unwrap_model(model), args.ema_decay)
   894	                    # update_ema(ema, model)
   895	                
   896	            # Checks if the accelerator has performed an optimization step behind the scenes
   897	            if accelerator.sync_gradients:
   898	                lr_scheduler.step()              
   899	                progress_bar.update(1)
   900	                if args.step_log and accelerator.is_main_process:
   900	                if args.step_log and accelerator.is_main_process:
   901	                    rec = {"step": global_step, "n_loops": n_loops}
   902	                    for k in step_terms[0]:  # mean over accumulation micro-batches (this process)
   903	                        rec[k] = torch.stack([d[k].float() for d in step_terms]).mean().item()
   904	                    now = time.time()
   905	                    rec["sec_per_step"] = now - step_t0
   906	                    rec["max_mem_alloc_gb"] = torch.cuda.max_memory_allocated() / 2**30
   907	                    with open(args.step_log, "a") as f:
   908	                        f.write(json.dumps(rec) + "\n")
   909	                    step_t0 = now
   910	                step_terms = []
   911	                global_step += 1
   912	                if global_step % args.checkpointing_steps == 0 and global_step > 0:
   913	                    accelerator.wait_for_everyone()
   914	                    gc.collect()
   915	                    torch.cuda.empty_cache()
   916	                    ckpt_dir = f"{checkpoint_dir}/checkpoint-{global_step:08d}"
   917	                    
   918	                    if args.save_full_state:
   919	                        accelerator.save_state(ckpt_dir)
   920	                    
   921	                    if accelerator.is_main_process:
   922	                        import threading
   923	                        
   924	                        unwrapped_model = accelerator.unwrap_model(model)
   925	                        model_state_cpu = {k: v.cpu().clone() for k, v in unwrapped_model.state_dict().items()}
   926	                        ema_state_cpu = {k: v.cpu().clone() for k, v in ema.state_dict().items()} if args.use_ema else None
   927	                        
   928	                        def save_clean_weights(model_state, ema_state, save_dir):
   929	                            os.makedirs(save_dir, exist_ok=True)
   930	                            clean_model_dir = f"{save_dir}/clean_weights"
   931	                            os.makedirs(clean_model_dir, exist_ok=True)
   932	                            
   933	                            save_file(model_state, f"{clean_model_dir}/model.safetensors")
   934	                            if ema_state is not None:
   935	                                save_file(ema_state, f"{clean_model_dir}/ema_model.safetensors")
   936	                        
   937	                        save_thread = threading.Thread(
   938	                            target=save_clean_weights, 
   939	                            args=(model_state_cpu, ema_state_cpu, ckpt_dir),
   940	                            daemon=False  # avoid thread killed mid-write on process exit
   941	                        )
   942	                        save_thread.start()
   943	                        
   944	                    accelerator.wait_for_everyone()
   945	                    torch.cuda.empty_cache()
   946	                if args.inloop_eval and global_step % args.inference_steps == 1 and global_step > 0:
   947	                    if accelerator.is_main_process:   
   948	                        model.eval()
   949	                        lq_dir   = Path(args.test_lq_dir)
   950	                        gt_dir   = Path(args.test_gt_dir)
   951	
   952	                        sr_dir   = Path(args.output_dir, "sr", f"{global_step:08d}")
   953	                        sr_dir.mkdir(parents=True, exist_ok=True)
   954	
   955	
   956	                        lpips_sum, musiq_sum, n_img = 0.0, 0.0, 0
   957	
   958	                        with torch.no_grad():
   959	                            for lq_path in sorted(lq_dir.glob("*.png")):
   960	                                name = lq_path.stem
   961	                                gt_path = gt_dir / f"{name}.png"
   962	                                if not gt_path.exists():
   963	                                    continue
   964	
   965	                                # lq_img = Image.open(lq_path).convert("RGB")
   966	                                with Image.open(lq_path) as img:
   967	                                    lq_img = img.convert("RGB")
   968	                                if hasattr(args, 'test_upscale') and args.test_upscale > 1:
   969	                                    w, h = lq_img.size
   970	                                    lq_img = lq_img.resize((w * args.test_upscale, h * args.test_upscale), Image.LANCZOS)
   971	
   972	                                lq = to_tensor(lq_img).unsqueeze(0).to(accelerator.device)  # 0-1
   973	                                lq = lq * 2.0 - 1.0                                                         # -1-1
   974	
   975	
   976	                                with Image.open(gt_path) as img:
   977	                                    rgb_img = img.convert("RGB")
   978	                                    gt_01 = to_tensor(rgb_img).unsqueeze(0).to(accelerator.device)
   979	                                # gt_m11 = gt_01 * 2.0 - 1.0                                                             # -1-1
   980	
   981	                                with accelerator.autocast():
   982	                                    raw_image = (0.5*lq + 0.5)*255 
   983	                                    raw_image_ = preprocess_raw_image(raw_image, args)
   984	                                    features, x_norm = unwrapped_venc.forward_with_features(raw_image_)
   985	                                    z = [v for k, v in features.items() if k.startswith('layer_')]
   986	                                    z[-1] = x_norm
   987	                                    z = [z[i] for i in args.layer_dinov2b_list]
   988	
   989	
   990	                                if args.ae_type == 'qwen':
   991	                                    lq = (unwrapped_model_ae.encode(lq).latent_dist.sample() - latents_mean) * latents_std
   992	                                    sr_m11 = vosr.sample_onestep(ema, lq, n_steps=args.infer_steps, venc_fea=z)
   993	                                    sr_m11 = sr_m11 / latents_std + latents_mean
   994	                                    sr_m11 = unwrapped_model_ae.decode(sr_m11, return_dict=False)[0].clamp(-1, 1)
   995	                                elif args.ae_type == 'sd2':
   996	                                    lq = unwrapped_model_ae.encode(lq).latent_dist.sample() * unwrapped_model_ae.config.scaling_factor
   997	                                    sr_m11 = vosr.sample_onestep(ema, lq, n_steps=args.infer_steps, venc_fea=z)
   998	                                    sr_m11 = sr_m11 / unwrapped_model_ae.config.scaling_factor
   999	                                    sr_m11 = unwrapped_model_ae.decode(sr_m11, return_dict=False)[0].clamp(-1, 1)
  1000	                                    
  1001	                                sr_01 = (sr_m11 + 1.0) / 2.0
  1002	                                sr_01 = sr_01.clamp(0, 1)
  1003	                                to_pil(sr_01.squeeze(0).cpu()).save(sr_dir / f"{name}.png")
  1004	                                sr_01 = (sr_01 * 255).clamp(0, 255).byte()  # uint8 [0, 255]
  1005	                                sr_01 = sr_01.float() / 255.0      # float [0, 1]
  1006	                                
  1007	                                lpips_sum += iqa_lpips(gt_01, sr_01.clip(0, 1))
  1008	                                musiq_sum += iqa_musiq(sr_01.clip(0, 1))
  1009	                                n_img += 1
  1010	
  1011	                        if n_img:
  1012	                            lpips_avg = lpips_sum.float().item() / n_img
  1013	                            musiq_avg = musiq_sum.float().item() / n_img
  1014	
  1015	                        logger.info(
  1016	                            f"[Eval @ step {global_step}] "
  1017	                            f"LPIPS: {lpips_avg:.4f}  "
  1018	                            f"MUSIQ: {musiq_avg:.4f}"
  1019	                        )
  1020	
  1021	                        accelerator.log(
  1022	                            {
  1023	                                "eval/lpips": lpips_avg,
  1024	                                "eval/musiq": musiq_avg,
  1025	                            },
  1026	                            step=global_step
  1027	                        )
  1028	                        model.train()
  1029	                    ###############################################################################
  1030	                    # End of added eval block                                                        #
  1031	                    ###############################################################################
  1032	
  1033	            if global_step % 50 == 0:
  1034	                logs = {
  1035	                    "loss": loss.detach().item(), 
  1036	                    "lr": lr_scheduler.get_last_lr()[0], 
  1037	                    "v_loss": loss.item()
  1038	                }
  1039	                progress_bar.set_postfix(**logs)
  1040	                
  1041	            if accelerator.is_main_process and global_step % 250 == 0:
  1042	                logs = {
  1043	                    "loss": loss.detach().item(), 
  1044	                    "lr": lr_scheduler.get_last_lr()[0], 
  1045	                    "v_loss": loss.item()
  1046	                }
  1047	                accelerator.log(logs, step=global_step)
  1048	
  1049	    gc.enable()
  1050	    gc.collect()
  1051	    
  1052	    # one_logger_callback_utils.on_train_end()            
  1053	    accelerator.wait_for_everyone()
  1054	    accelerator.end_training()
  1055	    # one_logger_callback_utils.on_app_end() 
  1056	
  1057	
  1058	if __name__ == '__main__':
  1059	    import argparse
  1060	    parser = argparse.ArgumentParser()
  1061	    parser.add_argument('--config', type=str, default='configs/train_yml/vosr_fm_256_tar.yml', help='Path to config file')
  1062	    parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='override config keys (YAML values)')
  1063	    args = parser.parse_args()
  1064	    
  1065	    main(args.config, args.set)

exec
/bin/bash -lc "nl -ba train_vosr_distill.py | sed -n '420,780p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   420	    logging_out_dir = Path(args.output_dir, args.logging_dir)
   421	    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=str(args.logging_dir))
   422	
   423	    accelerator = Accelerator(
   424	            gradient_accumulation_steps=args.gradient_accumulation_steps,
   425	            mixed_precision=args.mixed_precision,
   426	            log_with=args.report_to,
   427	            project_config=accelerator_project_config,
   428	            # loop_fuse is unused on n_loops == 1 steps: let DDP tolerate it (same n_loops on every rank).
   429	            kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)] if args.loop else None,
   430	        )
   431	
   432	    print(f'===> choose {len(args.layer_dinov2b_list)} layer fea for CA.')
   433	    venc = load_dinov2(args, device=accelerator.device)
   434	    print('===> loading vision encoder')
   435	    checkpoint_dir = f"{args.output_dir}/checkpoints"  # Stores saved model checkpoints
   436	    if accelerator.is_main_process:
   437	        if args.output_dir is not None:
   438	            os.makedirs(args.output_dir, exist_ok=True)
   439	        
   440	        args_dict = vars(args)
   441	        # Save to a JSON file
   442	        json_dir = os.path.join(args.output_dir, "args.json")
   443	        with open(json_dir, 'w') as f:
   444	            json.dump(args_dict, f, indent=4)
   445	        # checkpoint_dir = f"{args.output_dir}/checkpoints"  # Stores saved model checkpoints
   446	        os.makedirs(checkpoint_dir, exist_ok=True)
   447	        logger = create_logger(args.output_dir)
   448	        logger.info(f"Experiment directory created at {args.output_dir}")
   449	
   450	        iqa_lpips = pyiqa.create_metric('lpips', device='cuda')
   451	        iqa_musiq = pyiqa.create_metric('musiq', device='cuda')
   452	            
   453	    if args.ae_type == "qwen":
   454	        from models.qwenimage_vae2d import AutoencoderKLQwenImage2D
   455	        model_ae = AutoencoderKLQwenImage2D.from_pretrained(args.ae_path)
   456	    elif args.ae_type == "sd2":
   457	        from diffusers import AutoencoderKL
   458	        model_ae = AutoencoderKL.from_pretrained(args.ae_path, subfolder="vae")
   459	
   460	    model_ae = model_ae.to(accelerator.device)
   461	    model_ae.eval()
   462	    
   463	    # If passed along, set the training seed now.
   464	    
   465	    
   466	    if accelerator.is_main_process:
   467	        if args.output_dir is not None:
   468	            os.makedirs(args.output_dir, exist_ok=True)
   469	    
   470	    base_channel = 4 if args.ae_type == 'sd2' else 16
   471	
   472	    # Teacher: multi-step flow matching, same architecture as student, no auxiliary_time_cond
   473	    model_tea = None if args.loss_set == 'A' else LightningDiT(
   474	        input_size=args.resolution // 8,
   475	        patch_size=args.patch_size,
   476	        in_channels=2*base_channel,
   477	        out_channels=base_channel,
   478	        hidden_size=args.dim,
   479	        depth=args.depth,
   480	        num_heads=args.num_heads,
   481	        mlp_ratio=args.mlp_ratio,
   482	        z_dims=args.enc_dim,
   483	        encdim_ratio=args.encdim_ratio,
   484	        auxiliary_time_cond=False,
   485	        use_qknorm=args.use_qknorm,
   486	        use_swiglu=args.use_swiglu,
   487	        use_rope=args.use_rope,
   488	        use_rmsnorm=args.use_rmsnorm,
   489	        wo_shift=args.wo_shift,
   490	        num_fused_layers=len(args.layer_dinov2b_list), 
   491	    )
   492	
   493	    tea_ckpt_path = getattr(args, 'teacher_ckpt', None)
   494	    if tea_ckpt_path is not None and model_tea is not None:
   495	        from safetensors.torch import load_file as _load_file
   496	        if tea_ckpt_path.endswith(".safetensors"):
   497	            tea_state_dict = _load_file(tea_ckpt_path)
   498	        else:
   499	            tea_state_dict = torch.load(tea_ckpt_path, map_location="cpu")
   500	        load_model_weights_with_interpolation(accelerator, model_tea, tea_state_dict, model_name="Teacher Model")
   501	        if accelerator.is_main_process:
   502	            print(f'=======> Loaded teacher weights from {tea_ckpt_path}')
   503	    
   504	    if model_tea is not None:
   505	        model_tea = model_tea.to(accelerator.device)
   506	        model_tea.eval()
   507	        requires_grad(model_tea, False)
   508	
   509	    if accelerator.is_main_process and model_tea is not None:
   510	        tea_total_params = sum(p.numel() for p in model_tea.parameters())
   511	        logger.info(f"===========> Teacher parameters: {tea_total_params} ({tea_total_params / 1e9:.3f} B)")
   512	
   513	    # Student: with auxiliary_time_cond
   514	    model = LightningDiT(
   515	        input_size=args.resolution // 8,
   516	        patch_size=args.patch_size,
   517	        in_channels=2*base_channel,
   518	        out_channels=base_channel,
   519	        hidden_size=args.dim,
   520	        depth=args.depth,
   521	        num_heads=args.num_heads,
   522	        mlp_ratio=args.mlp_ratio,
   523	        z_dims=args.enc_dim,
   524	        encdim_ratio=args.encdim_ratio,
   525	        auxiliary_time_cond=True,
   526	        use_qknorm=args.use_qknorm,
   527	        use_swiglu=args.use_swiglu,
   528	        use_rope=args.use_rope,
   529	        use_rmsnorm=args.use_rmsnorm,
   530	        wo_shift=args.wo_shift,
   531	        num_fused_layers=len(args.layer_dinov2b_list), 
   532	        loop_fuse=args.loop,
   533	        loop_state_norm=args.loop_state_norm,
   534	    )
   535	
   536	    # Sets A/C: frozen light decoder (as in inference_vosr_onestep.py) and LPIPS-VGG loss.
   537	    # Built before set_seed, so their init-time RNG draws do not affect data/noise pairing.
   538	    decode_fn = lpips_loss_fn = None
   539	    if args.loss_set in ('A', 'C'):
   540	        assert args.ae_type == 'sd2', "loss sets A/C use the SD2 light decoder"
   541	        from models.light_decoder import LightDecoder
   542	        lw_ckpt = torch.load(getattr(args, 'lwdecoder_path', 'preset/ckpts/sd21_lwdecoder.pth'), map_location="cpu")
   543	        dec_config = lw_ckpt["config"]
   544	        light_decoder = LightDecoder(
   545	            in_channels=dec_config["in_channels"],
   546	            out_channels=dec_config["out_channels"],
   547	            block_out_channels=tuple(dec_config["block_out_channels"]),
   548	            layers_per_block=dec_config["layers_per_block"],
   549	        )
   550	        light_decoder.load_state_dict(lw_ckpt["model_state_dict"])
   551	        light_decoder = light_decoder.to(accelerator.device).eval()
   552	        requires_grad(light_decoder, False)
   553	        ae_scaling_factor = model_ae.config.scaling_factor
   554	        decode_fn = lambda zl: light_decoder(zl / ae_scaling_factor)  # same as tiled_vae.decode_latent, without clamp
   555	        lpips_loss_fn = pyiqa.create_metric('lpips-vgg', device=accelerator.device, as_loss=True)
   556	        lpips_loss_fn.eval()
   557	        requires_grad(lpips_loss_fn, False)
   558	
   559	    total_params = sum(p.numel() for p in model.parameters())
   560	    total_params_in_billion = total_params / 1e9
   561	    if accelerator.is_main_process:
   562	        logger.info(f"===========> Student parameters: {total_params} ({total_params_in_billion:.3f} B)")
   563	
   564	    model.train()
   565	
   566	    def unwrap_model(model):
   567	        model = accelerator.unwrap_model(model)
   568	        return model
   569	
   570	    # Optimizer creation
   571	    params_to_optimize = optimizer_params(model, args.learning_rate, args.loop_fuse_lr_mult)
   572	
   573	    if args.use_8bit_adam:
   574	        try:
   575	            import bitsandbytes as bnb
   576	        except ImportError:
   577	            raise ImportError(
   578	                "To use 8-bit Adam, please install the bitsandbytes library: `pip install bitsandbytes`."
   579	            )
   580	
   581	        optimizer_class = bnb.optim.AdamW8bit
   582	    else:
   583	        optimizer_class = torch.optim.AdamW
   584	
   585	    optimizer = optimizer_class(
   586	            params_to_optimize,
   587	            lr=args.learning_rate,
   588	            betas=(args.adam_beta1, args.adam_beta2),
   589	            weight_decay=args.adam_weight_decay,
   590	            eps=args.adam_epsilon,
   591	        )
   592	
   593	    lr_scheduler = get_scheduler(
   594	        args.lr_scheduler,
   595	        optimizer=optimizer,
   596	        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
   597	        num_training_steps=args.max_train_steps * accelerator.num_processes,
   598	        num_cycles=args.lr_num_cycles,
   599	        # power=args.lr_power,
   600	    )
   601	
   602	    weight_dtype = torch.float32
   603	    if accelerator.mixed_precision == "fp16":
   604	        weight_dtype = torch.float16
   605	    elif accelerator.mixed_precision == "bf16":
   606	        weight_dtype = torch.bfloat16
   607	
   608	    degradation = RealESRGAN_degradation('params_realsr.yml', device=accelerator.device)
   609	    
   610	
   611	    global_step = 0
   612	
   613	    resume_path, current_step = find_latest_checkpoint(args)
   614	    
   615	    if args.seed is not None:
   616	        seed_to_use = args.seed + current_step
   617	        set_seed(seed_to_use)
   618	        if accelerator.is_main_process:
   619	            logger.info(f"Seed set to {seed_to_use} (Base {args.seed} + Step {current_step})")
   620	    
   621	    local_batch_size = int(args.train_batch_size // accelerator.num_processes)
   622	    
   623	    if accelerator.is_main_process:
   624	        logger.info(f"===========> Batch Size Debug Info (DDP):")
   625	        logger.info(f"  args.train_batch_size (global) = {args.train_batch_size}")
   626	        logger.info(f"  accelerator.num_processes (total GPUs) = {accelerator.num_processes}")
   627	        logger.info(f"  local_batch_size (per GPU) = {local_batch_size}")
   628	        logger.info(f"  gradient_accumulation_steps = {args.gradient_accumulation_steps}")
   629	        logger.info(f"  Effective batch size per GPU = {local_batch_size * args.gradient_accumulation_steps}")
   630	        logger.info(f"  Total effective batch size = {local_batch_size * accelerator.num_processes * args.gradient_accumulation_steps}")
   631	        logger.info(f"  Expected total batch size = {args.train_batch_size * args.gradient_accumulation_steps}")
   632	        if local_batch_size * accelerator.num_processes * args.gradient_accumulation_steps != args.train_batch_size * args.gradient_accumulation_steps:
   633	            logger.warning(f"  ⚠️ WARNING: Batch size mismatch! This may cause training issues.")
   634	    
   635	    num_workers = args.dataloader_num_workers
   636	    prefetch_factor = 4 if args.dataloader_num_workers > 0 else None
   637	    
   638	    # Create dataset
   639	    if args.dataset_type == 'txt':
   640	        train_dataset = TxtPairDataset(split='train', args=args)
   641	        train_dataloader = DataLoader(
   642	            train_dataset,
   643	            batch_size=local_batch_size,
   644	            shuffle=True,
   645	            num_workers=num_workers,
   646	            pin_memory=True,
   647	            drop_last=True,
   648	            persistent_workers=True if num_workers > 0 else False,
   649	            prefetch_factor=prefetch_factor
   650	        )
   651	    elif args.dataset_type == 'webdataset':
   652	        from dataloaders.realsr_dataset import build_webdataset_pipeline
   653	        train_dataset = build_webdataset_pipeline(args, split='train')
   654	        
   655	        train_dataloader = DataLoader(
   656	            train_dataset,
   657	            batch_size=local_batch_size,
   658	            shuffle=False,  # IterableDataset
   659	            num_workers=args.dataloader_num_workers,
   660	            pin_memory=True,
   661	            drop_last=True,
   662	            persistent_workers=True if args.dataloader_num_workers > 0 else False,
   663	            prefetch_factor=4,
   664	            collate_fn=filter_collate_fn,
   665	        )
   666	    
   667	    
   668	
   669	    if accelerator.is_main_process:
   670	        # logger.info(f"Dataset contains {len(train_dataset):,} images")
   671	        to_tensor = transforms.ToTensor()             # [0,1]
   672	        to_pil    = transforms.ToPILImage()
   673	
   674	
   675	    vosr = VOSR(
   676	        u_weight=args.u_weight,
   677	        time_dist=args.time_dist,
   678	        cfg_ratio=args.cfg_ratio,
   679	        cfg_scale=args.cfg_scale,
   680	        interp_type=args.interp_type,
   681	        a=args.a,
   682	        b=args.b,
   683	        accelerator=accelerator,
   684	        t_start=args.t_start,
   685	        t_end=args.t_end,
   686	        args=args
   687	    )
   688	    
   689	
   690	    if args.use_ema:
   691	        ema = copy.deepcopy(model)
   692	        ema = ema.to(accelerator.device)
   693	        requires_grad(ema, False)
   694	        ema.eval()
   695	        accelerator.register_for_checkpointing(ema)
   696	
   697	    model, model_ae, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
   698	        model, model_ae, optimizer, train_dataloader, lr_scheduler
   699	    )
   700	
   701	    
   702	    
   703	    if resume_path:
   704	        global_step = current_step
   705	        if accelerator.is_main_process:
   706	            logger.info(f"Loading state from {resume_path}")
   707	        accelerator.load_state(resume_path)
   708	    elif args.pretrained_ckpt:
   709	        pretrained_path = args.pretrained_ckpt
   710	        if accelerator.is_main_process:
   711	            print(f'=======> Loading pretrained weights from {pretrained_path}')
   712	        
   713	        from safetensors.torch import load_file
   714	
   715	        if pretrained_path.endswith(".safetensors"):
   716	            state_dict = load_file(pretrained_path)
   717	        else:
   718	            state_dict = torch.load(pretrained_path, map_location="cpu")
   719	
   720	        unwrapped_model = accelerator.unwrap_model(model)
   721	        load_msg, skipped_keys = load_model_weights_with_interpolation(accelerator, unwrapped_model, state_dict, model_name="Main Model")
   722	        # rope buffers are deliberately skipped by the loader (deterministic); anything else must match.
   723	        missing = set(load_msg.missing_keys) - {'feat_rope.freqs_cos', 'feat_rope.freqs_sin'}
   724	        expected_missing = {'loop_fuse.weight', 'loop_fuse.bias'} if args.loop else set()
   725	        assert missing == expected_missing and not skipped_keys and not load_msg.unexpected_keys, \
   726	            f"pretrained load mismatch: missing={sorted(missing)} skipped={skipped_keys} unexpected={load_msg.unexpected_keys}"
   727	
   728	        if args.use_ema:
   729	            if accelerator.is_main_process:
   730	                print("=======> Re-initializing EMA from loaded model weights")
   731	            ema.load_state_dict(unwrapped_model.state_dict())
   732	
   733	        global_step = 0
   734	        if accelerator.is_main_process:
   735	            print("=======> Optimizer and Scheduler reset. Global step set to 0.")
   736	    else:
   737	        global_step = 0
   738	        
   739	    if accelerator.is_main_process and args.report_to is not None:
   740	        tracker_config = vars(copy.deepcopy(args))
   741	        
   742	        for key, value in tracker_config.items():
   743	            if isinstance(value, list):
   744	                tracker_config[key] = str(value)
   745	
   746	        init_kwargs = {}
   747	        if report_to_wandb(args.report_to):
   748	            wandb_id_file = os.path.join(args.output_dir, "wandb_id.txt")
   749	            wandb_id = None
   750	
   751	            if os.path.exists(wandb_id_file):
   752	                with open(wandb_id_file, 'r') as f:
   753	                    wandb_id = f.read().strip()
   754	                print(f"=======> Resuming WandB run with ID: {wandb_id}")
   755	
   756	            if wandb_id is None or wandb_id == "":
   757	                import uuid
   758	                wandb_id = uuid.uuid4().hex
   759	                os.makedirs(args.output_dir, exist_ok=True)
   760	                with open(wandb_id_file, 'w') as f:
   761	                    f.write(wandb_id)
   762	                print(f"=======> Created new WandB run with ID: {wandb_id}")
   763	
   764	            init_kwargs["wandb"] = {
   765	                "name": f"{args.exp_name}",
   766	                "dir": args.output_dir,
   767	                "id": wandb_id,
   768	                "resume": "allow"
   769	            }
   770	
   771	        accelerator.init_trackers(
   772	            project_name=args.tracker_project_name, 
   773	            config=tracker_config,
   774	            init_kwargs=init_kwargs,
   775	        )
   776	
   777	    # Train!
   778	    total_batch_size = args.train_batch_size 
   779	    if accelerator.is_main_process:
   780	        logger.info("***** Running training *****")

exec
/bin/bash -lc 'for f in configs/looped/*.yml; do echo "===== $f"; nl -ba "$f"; done

echo '"'===== dataset list head/tail/count'; wc -l configs/looped/satext_train_dataset.txt; sed -n '1,5p' configs/looped/satext_train_dataset.txt; tail -5 configs/looped/satext_train_dataset.txt

echo '===== list maker'; nl -ba tools/make_satext_list.py" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
===== configs/looped/A_c1.yml
     1	# Looped VOSR pilot, run A_c1: fine-tune VOSR_0.5B_os, loss set A, single-pass control.
     2	# Generated from configs/train_yml/one_step/VOSR_0.5B.yml; only the keys below the marker and the
     3	# dataset/steps/ckpt/ema/output keys differ.
     4	train_dataset_config: configs/looped/satext_train_dataset.txt
     5	suffix: ''
     6	
     7	test_lq_dir: preset/datasets/RealSR/test_LR
     8	test_gt_dir: preset/datasets/RealSR/test_HR
     9	test_upscale: 4
    10	
    11	infer_steps: 1
    12	resolution: 512
    13	train_batch_size: 16   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 4/card x accumulation 2 = 32. One card: --set train_batch_size=4 gradient_accumulation_steps=8 (micro-batch 8 OOMs in the decoder+LPIPS backward)
    14	gradient_accumulation_steps: 2
    15	dataloader_num_workers: 8
    16	
    17	# Model configuration
    18	
    19	patch_size: 2
    20	mlp_ratio: 4
    21	use_qknorm: True
    22	use_swiglu: True
    23	use_rope: True
    24	use_rmsnorm: True
    25	wo_shift: False
    26	
    27	dim: 1024
    28	depth: 28
    29	num_heads: 16
    30	
    31	use_8bit_adam: False
    32	
    33	
    34	ae_type: sd2
    35	ae_path: preset/ckpts/stable-diffusion-2-1-base
    36	lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth
    37	
    38	
    39	# Training configuration
    40	learning_rate: 2.0e-5
    41	max_train_steps: 5000
    42	checkpointing_steps: 2500
    43	inference_steps: 5000
    44	adam_beta1: 0.9
    45	adam_beta2: 0.95
    46	adam_weight_decay: 1.0e-2
    47	adam_epsilon: 1.0e-08
    48	max_grad_norm: 1.0
    49	lr_scheduler: constant_with_warmup 
    50	lr_warmup_steps: 0
    51	lr_num_cycles: 1
    52	
    53	use_ema: True
    54	mixed_precision: bf16
    55	tracker_project_name: vosr
    56	seed: 42
    57	ema_decay: 0.999
    58	
    59	time_dist: ['uniform', 0, 1.0]
    60	
    61	
    62	
    63	cfg_ratio: 0.1
    64	cfg_scale: 0.5
    65	
    66	teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
    67	
    68	
    69	
    70	weak_cond_strength_aelq: 0.1
    71	weak_cond_strength_aelq_list: [0.05, 0.25]
    72	
    73	
    74	
    75	cond_strength_aelq_list: [5, 1]
    76	
    77	
    78	dinov2_size: 448
    79	enc_type: dinov2b
    80	enc_dim: 768
    81	layer_dinov2b_list: [8] # [2,5,8,11]
    82	
    83	interp_type: lin
    84	
    85	u_weight: 1.0
    86	a: 1.0
    87	b: 1.0
    88	
    89	use_pos: False
    90	train_steps: 2
    91	encdim_ratio: 3
    92	t_start: 0
    93	t_end: 1
    94	resume_ckpt: ~
    95	pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
    96	distill_type: rcgm # shortcut, rcgm
    97	
    98	# logging
    99	logging_dir: logs
   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1
   101	report_to: none
   102	
   103	
   104	
   105	
   106	dataset_type: txt
   107	shuffle_buffer: 2000
   108	
   109	# ---- Looped VOSR keys ----
   110	loss_set: A
   111	loop: false
   112	loop_max_depth: 4
   113	lambda_recon: 0.5
   114	inloop_eval: false
   115	step_log: step_log.jsonl
   116	save_full_state: true
===== configs/looped/A_loop.yml
     1	# Looped VOSR pilot, run A_loop: fine-tune VOSR_0.5B_os, loss set A, looped (n_loops ~ U{1..4} per step).
     2	# Generated from configs/train_yml/one_step/VOSR_0.5B.yml; only the keys below the marker and the
     3	# dataset/steps/ckpt/ema/output keys differ.
     4	train_dataset_config: configs/looped/satext_train_dataset.txt
     5	suffix: ''
     6	
     7	test_lq_dir: preset/datasets/RealSR/test_LR
     8	test_gt_dir: preset/datasets/RealSR/test_HR
     9	test_upscale: 4
    10	
    11	infer_steps: 1
    12	resolution: 512
    13	train_batch_size: 16   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 4/card x accumulation 2 = 32. One card: --set train_batch_size=4 gradient_accumulation_steps=8 (micro-batch 8 OOMs in the decoder+LPIPS backward)
    14	gradient_accumulation_steps: 2
    15	dataloader_num_workers: 8
    16	
    17	# Model configuration
    18	
    19	patch_size: 2
    20	mlp_ratio: 4
    21	use_qknorm: True
    22	use_swiglu: True
    23	use_rope: True
    24	use_rmsnorm: True
    25	wo_shift: False
    26	
    27	dim: 1024
    28	depth: 28
    29	num_heads: 16
    30	
    31	use_8bit_adam: False
    32	
    33	
    34	ae_type: sd2
    35	ae_path: preset/ckpts/stable-diffusion-2-1-base
    36	lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth
    37	
    38	
    39	# Training configuration
    40	learning_rate: 2.0e-5
    41	max_train_steps: 5000
    42	checkpointing_steps: 2500
    43	inference_steps: 5000
    44	adam_beta1: 0.9
    45	adam_beta2: 0.95
    46	adam_weight_decay: 1.0e-2
    47	adam_epsilon: 1.0e-08
    48	max_grad_norm: 1.0
    49	lr_scheduler: constant_with_warmup 
    50	lr_warmup_steps: 0
    51	lr_num_cycles: 1
    52	
    53	use_ema: True
    54	mixed_precision: bf16
    55	tracker_project_name: vosr
    56	seed: 42
    57	ema_decay: 0.999
    58	
    59	time_dist: ['uniform', 0, 1.0]
    60	
    61	
    62	
    63	cfg_ratio: 0.1
    64	cfg_scale: 0.5
    65	
    66	teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
    67	
    68	
    69	
    70	weak_cond_strength_aelq: 0.1
    71	weak_cond_strength_aelq_list: [0.05, 0.25]
    72	
    73	
    74	
    75	cond_strength_aelq_list: [5, 1]
    76	
    77	
    78	dinov2_size: 448
    79	enc_type: dinov2b
    80	enc_dim: 768
    81	layer_dinov2b_list: [8] # [2,5,8,11]
    82	
    83	interp_type: lin
    84	
    85	u_weight: 1.0
    86	a: 1.0
    87	b: 1.0
    88	
    89	use_pos: False
    90	train_steps: 2
    91	encdim_ratio: 3
    92	t_start: 0
    93	t_end: 1
    94	resume_ckpt: ~
    95	pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
    96	distill_type: rcgm # shortcut, rcgm
    97	
    98	# logging
    99	logging_dir: logs
   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop
   101	report_to: none
   102	
   103	
   104	
   105	
   106	dataset_type: txt
   107	shuffle_buffer: 2000
   108	
   109	# ---- Looped VOSR keys ----
   110	loss_set: A
   111	loop: true
   112	loop_max_depth: 4
   113	lambda_recon: 0.5
   114	inloop_eval: false
   115	step_log: step_log.jsonl
   116	save_full_state: true
===== configs/looped/A_loop_rms.yml
     1	# Looped VOSR pilot, run A_loop_rms: fine-tune VOSR_0.5B_os, loss set A, looped (n_loops ~ U{1..4} per step), fed-back state RMS-normalised (plan 5.2).
     2	# Generated from configs/train_yml/one_step/VOSR_0.5B.yml; only the keys below the marker and the
     3	# dataset/steps/ckpt/ema/output keys differ.
     4	train_dataset_config: configs/looped/satext_train_dataset.txt
     5	suffix: ''
     6	
     7	test_lq_dir: preset/datasets/RealSR/test_LR
     8	test_gt_dir: preset/datasets/RealSR/test_HR
     9	test_upscale: 4
    10	
    11	infer_steps: 1
    12	resolution: 512
    13	train_batch_size: 16   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 4/card x accumulation 2 = 32. One card: --set train_batch_size=4 gradient_accumulation_steps=8 (micro-batch 8 OOMs in the decoder+LPIPS backward)
    14	gradient_accumulation_steps: 2
    15	dataloader_num_workers: 8
    16	
    17	# Model configuration
    18	
    19	patch_size: 2
    20	mlp_ratio: 4
    21	use_qknorm: True
    22	use_swiglu: True
    23	use_rope: True
    24	use_rmsnorm: True
    25	wo_shift: False
    26	
    27	dim: 1024
    28	depth: 28
    29	num_heads: 16
    30	
    31	use_8bit_adam: False
    32	
    33	
    34	ae_type: sd2
    35	ae_path: preset/ckpts/stable-diffusion-2-1-base
    36	lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth
    37	
    38	
    39	# Training configuration
    40	learning_rate: 2.0e-5
    41	max_train_steps: 5000
    42	checkpointing_steps: 2500
    43	inference_steps: 5000
    44	adam_beta1: 0.9
    45	adam_beta2: 0.95
    46	adam_weight_decay: 1.0e-2
    47	adam_epsilon: 1.0e-08
    48	max_grad_norm: 1.0
    49	lr_scheduler: constant_with_warmup 
    50	lr_warmup_steps: 0
    51	lr_num_cycles: 1
    52	
    53	use_ema: True
    54	mixed_precision: bf16
    55	tracker_project_name: vosr
    56	seed: 42
    57	ema_decay: 0.999
    58	
    59	time_dist: ['uniform', 0, 1.0]
    60	
    61	
    62	
    63	cfg_ratio: 0.1
    64	cfg_scale: 0.5
    65	
    66	teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
    67	
    68	
    69	
    70	weak_cond_strength_aelq: 0.1
    71	weak_cond_strength_aelq_list: [0.05, 0.25]
    72	
    73	
    74	
    75	cond_strength_aelq_list: [5, 1]
    76	
    77	
    78	dinov2_size: 448
    79	enc_type: dinov2b
    80	enc_dim: 768
    81	layer_dinov2b_list: [8] # [2,5,8,11]
    82	
    83	interp_type: lin
    84	
    85	u_weight: 1.0
    86	a: 1.0
    87	b: 1.0
    88	
    89	use_pos: False
    90	train_steps: 2
    91	encdim_ratio: 3
    92	t_start: 0
    93	t_end: 1
    94	resume_ckpt: ~
    95	pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
    96	distill_type: rcgm # shortcut, rcgm
    97	
    98	# logging
    99	logging_dir: logs
   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms
   101	report_to: none
   102	
   103	
   104	
   105	
   106	dataset_type: txt
   107	shuffle_buffer: 2000
   108	
   109	# ---- Looped VOSR keys ----
   110	loss_set: A
   111	loop: true
   112	loop_max_depth: 4
   113	loop_state_norm: rms
   114	lambda_recon: 0.5
   115	inloop_eval: false
   116	step_log: step_log.jsonl
   117	save_full_state: true
===== configs/looped/B_c1.yml
     1	# Looped VOSR pilot, run B_c1: fine-tune VOSR_0.5B_os, loss set B, single-pass control.
     2	# Generated from configs/train_yml/one_step/VOSR_0.5B.yml; only the keys below the marker and the
     3	# dataset/steps/ckpt/ema/output keys differ.
     4	train_dataset_config: configs/looped/satext_train_dataset.txt
     5	suffix: ''
     6	
     7	test_lq_dir: preset/datasets/RealSR/test_LR
     8	test_gt_dir: preset/datasets/RealSR/test_HR
     9	test_upscale: 4
    10	
    11	infer_steps: 1
    12	resolution: 512
    13	train_batch_size: 32   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 8/card, accumulation 1. One card: --set train_batch_size=8 gradient_accumulation_steps=4
    14	gradient_accumulation_steps: 1
    15	dataloader_num_workers: 8
    16	
    17	# Model configuration
    18	
    19	patch_size: 2
    20	mlp_ratio: 4
    21	use_qknorm: True
    22	use_swiglu: True
    23	use_rope: True
    24	use_rmsnorm: True
    25	wo_shift: False
    26	
    27	dim: 1024
    28	depth: 28
    29	num_heads: 16
    30	
    31	use_8bit_adam: False
    32	
    33	
    34	ae_type: sd2
    35	ae_path: preset/ckpts/stable-diffusion-2-1-base
    36	lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth
    37	
    38	
    39	# Training configuration
    40	learning_rate: 2.0e-5
    41	max_train_steps: 5000
    42	checkpointing_steps: 2500
    43	inference_steps: 5000
    44	adam_beta1: 0.9
    45	adam_beta2: 0.95
    46	adam_weight_decay: 1.0e-2
    47	adam_epsilon: 1.0e-08
    48	max_grad_norm: 1.0
    49	lr_scheduler: constant_with_warmup 
    50	lr_warmup_steps: 0
    51	lr_num_cycles: 1
    52	
    53	use_ema: True
    54	mixed_precision: bf16
    55	tracker_project_name: vosr
    56	seed: 42
    57	ema_decay: 0.999
    58	
    59	time_dist: ['uniform', 0, 1.0]
    60	
    61	
    62	
    63	cfg_ratio: 0.1
    64	cfg_scale: 0.5
    65	
    66	teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
    67	
    68	
    69	
    70	weak_cond_strength_aelq: 0.1
    71	weak_cond_strength_aelq_list: [0.05, 0.25]
    72	
    73	
    74	
    75	cond_strength_aelq_list: [5, 1]
    76	
    77	
    78	dinov2_size: 448
    79	enc_type: dinov2b
    80	enc_dim: 768
    81	layer_dinov2b_list: [8] # [2,5,8,11]
    82	
    83	interp_type: lin
    84	
    85	u_weight: 1.0
    86	a: 1.0
    87	b: 1.0
    88	
    89	use_pos: False
    90	train_steps: 2
    91	encdim_ratio: 3
    92	t_start: 0
    93	t_end: 1
    94	resume_ckpt: ~
    95	pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
    96	distill_type: rcgm # shortcut, rcgm
    97	
    98	# logging
    99	logging_dir: logs
   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/B_c1
   101	report_to: none
   102	
   103	
   104	
   105	
   106	dataset_type: txt
   107	shuffle_buffer: 2000
   108	
   109	# ---- Looped VOSR keys ----
   110	loss_set: B
   111	loop: false
   112	loop_max_depth: 4
   113	lambda_recon: 0.5
   114	inloop_eval: false
   115	step_log: step_log.jsonl
   116	save_full_state: true
===== configs/looped/B_loop.yml
     1	# Looped VOSR pilot, run B_loop: fine-tune VOSR_0.5B_os, loss set B, looped (n_loops ~ U{1..4} per step).
     2	# Generated from configs/train_yml/one_step/VOSR_0.5B.yml; only the keys below the marker and the
     3	# dataset/steps/ckpt/ema/output keys differ.
     4	train_dataset_config: configs/looped/satext_train_dataset.txt
     5	suffix: ''
     6	
     7	test_lq_dir: preset/datasets/RealSR/test_LR
     8	test_gt_dir: preset/datasets/RealSR/test_HR
     9	test_upscale: 4
    10	
    11	infer_steps: 1
    12	resolution: 512
    13	train_batch_size: 32   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 8/card, accumulation 1. One card: --set train_batch_size=8 gradient_accumulation_steps=4
    14	gradient_accumulation_steps: 1
    15	dataloader_num_workers: 8
    16	
    17	# Model configuration
    18	
    19	patch_size: 2
    20	mlp_ratio: 4
    21	use_qknorm: True
    22	use_swiglu: True
    23	use_rope: True
    24	use_rmsnorm: True
    25	wo_shift: False
    26	
    27	dim: 1024
    28	depth: 28
    29	num_heads: 16
    30	
    31	use_8bit_adam: False
    32	
    33	
    34	ae_type: sd2
    35	ae_path: preset/ckpts/stable-diffusion-2-1-base
    36	lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth
    37	
    38	
    39	# Training configuration
    40	learning_rate: 2.0e-5
    41	max_train_steps: 5000
    42	checkpointing_steps: 2500
    43	inference_steps: 5000
    44	adam_beta1: 0.9
    45	adam_beta2: 0.95
    46	adam_weight_decay: 1.0e-2
    47	adam_epsilon: 1.0e-08
    48	max_grad_norm: 1.0
    49	lr_scheduler: constant_with_warmup 
    50	lr_warmup_steps: 0
    51	lr_num_cycles: 1
    52	
    53	use_ema: True
    54	mixed_precision: bf16
    55	tracker_project_name: vosr
    56	seed: 42
    57	ema_decay: 0.999
    58	
    59	time_dist: ['uniform', 0, 1.0]
    60	
    61	
    62	
    63	cfg_ratio: 0.1
    64	cfg_scale: 0.5
    65	
    66	teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
    67	
    68	
    69	
    70	weak_cond_strength_aelq: 0.1
    71	weak_cond_strength_aelq_list: [0.05, 0.25]
    72	
    73	
    74	
    75	cond_strength_aelq_list: [5, 1]
    76	
    77	
    78	dinov2_size: 448
    79	enc_type: dinov2b
    80	enc_dim: 768
    81	layer_dinov2b_list: [8] # [2,5,8,11]
    82	
    83	interp_type: lin
    84	
    85	u_weight: 1.0
    86	a: 1.0
    87	b: 1.0
    88	
    89	use_pos: False
    90	train_steps: 2
    91	encdim_ratio: 3
    92	t_start: 0
    93	t_end: 1
    94	resume_ckpt: ~
    95	pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
    96	distill_type: rcgm # shortcut, rcgm
    97	
    98	# logging
    99	logging_dir: logs
   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/B_loop
   101	report_to: none
   102	
   103	
   104	
   105	
   106	dataset_type: txt
   107	shuffle_buffer: 2000
   108	
   109	# ---- Looped VOSR keys ----
   110	loss_set: B
   111	loop: true
   112	loop_max_depth: 4
   113	lambda_recon: 0.5
   114	inloop_eval: false
   115	step_log: step_log.jsonl
   116	save_full_state: true
===== configs/looped/C_c1.yml
     1	# Looped VOSR pilot, run C_c1: fine-tune VOSR_0.5B_os, loss set C, single-pass control.
     2	# Generated from configs/train_yml/one_step/VOSR_0.5B.yml; only the keys below the marker and the
     3	# dataset/steps/ckpt/ema/output keys differ.
     4	train_dataset_config: configs/looped/satext_train_dataset.txt
     5	suffix: ''
     6	
     7	test_lq_dir: preset/datasets/RealSR/test_LR
     8	test_gt_dir: preset/datasets/RealSR/test_HR
     9	test_upscale: 4
    10	
    11	infer_steps: 1
    12	resolution: 512
    13	train_batch_size: 8   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 2/card x accumulation 4 = 32. One card: --set train_batch_size=2 gradient_accumulation_steps=16 (micro-batch 2 peaks at 34.9 GB; 4 does not fit)
    14	gradient_accumulation_steps: 4
    15	dataloader_num_workers: 8
    16	
    17	# Model configuration
    18	
    19	patch_size: 2
    20	mlp_ratio: 4
    21	use_qknorm: True
    22	use_swiglu: True
    23	use_rope: True
    24	use_rmsnorm: True
    25	wo_shift: False
    26	
    27	dim: 1024
    28	depth: 28
    29	num_heads: 16
    30	
    31	use_8bit_adam: False
    32	
    33	
    34	ae_type: sd2
    35	ae_path: preset/ckpts/stable-diffusion-2-1-base
    36	lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth
    37	
    38	
    39	# Training configuration
    40	learning_rate: 2.0e-5
    41	max_train_steps: 5000
    42	checkpointing_steps: 2500
    43	inference_steps: 5000
    44	adam_beta1: 0.9
    45	adam_beta2: 0.95
    46	adam_weight_decay: 1.0e-2
    47	adam_epsilon: 1.0e-08
    48	max_grad_norm: 1.0
    49	lr_scheduler: constant_with_warmup 
    50	lr_warmup_steps: 0
    51	lr_num_cycles: 1
    52	
    53	use_ema: True
    54	mixed_precision: bf16
    55	tracker_project_name: vosr
    56	seed: 42
    57	ema_decay: 0.999
    58	
    59	time_dist: ['uniform', 0, 1.0]
    60	
    61	
    62	
    63	cfg_ratio: 0.1
    64	cfg_scale: 0.5
    65	
    66	teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
    67	
    68	
    69	
    70	weak_cond_strength_aelq: 0.1
    71	weak_cond_strength_aelq_list: [0.05, 0.25]
    72	
    73	
    74	
    75	cond_strength_aelq_list: [5, 1]
    76	
    77	
    78	dinov2_size: 448
    79	enc_type: dinov2b
    80	enc_dim: 768
    81	layer_dinov2b_list: [8] # [2,5,8,11]
    82	
    83	interp_type: lin
    84	
    85	u_weight: 1.0
    86	a: 1.0
    87	b: 1.0
    88	
    89	use_pos: False
    90	train_steps: 2
    91	encdim_ratio: 3
    92	t_start: 0
    93	t_end: 1
    94	resume_ckpt: ~
    95	pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
    96	distill_type: rcgm # shortcut, rcgm
    97	
    98	# logging
    99	logging_dir: logs
   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/C_c1
   101	report_to: none
   102	
   103	
   104	
   105	
   106	dataset_type: txt
   107	shuffle_buffer: 2000
   108	
   109	# ---- Looped VOSR keys ----
   110	loss_set: C
   111	loop: false
   112	loop_max_depth: 4
   113	lambda_recon: 0.5
   114	inloop_eval: false
   115	step_log: step_log.jsonl
   116	save_full_state: true
===== configs/looped/C_loop.yml
     1	# Looped VOSR pilot, run C_loop: fine-tune VOSR_0.5B_os, loss set C, looped (n_loops ~ U{1..4} per step).
     2	# Generated from configs/train_yml/one_step/VOSR_0.5B.yml; only the keys below the marker and the
     3	# dataset/steps/ckpt/ema/output keys differ.
     4	train_dataset_config: configs/looped/satext_train_dataset.txt
     5	suffix: ''
     6	
     7	test_lq_dir: preset/datasets/RealSR/test_LR
     8	test_gt_dir: preset/datasets/RealSR/test_HR
     9	test_upscale: 4
    10	
    11	infer_steps: 1
    12	resolution: 512
    13	train_batch_size: 8   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 2/card x accumulation 4 = 32. One card: --set train_batch_size=2 gradient_accumulation_steps=16 (micro-batch 2 peaks at 34.9 GB; 4 does not fit)
    14	gradient_accumulation_steps: 4
    15	dataloader_num_workers: 8
    16	
    17	# Model configuration
    18	
    19	patch_size: 2
    20	mlp_ratio: 4
    21	use_qknorm: True
    22	use_swiglu: True
    23	use_rope: True
    24	use_rmsnorm: True
    25	wo_shift: False
    26	
    27	dim: 1024
    28	depth: 28
    29	num_heads: 16
    30	
    31	use_8bit_adam: False
    32	
    33	
    34	ae_type: sd2
    35	ae_path: preset/ckpts/stable-diffusion-2-1-base
    36	lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth
    37	
    38	
    39	# Training configuration
    40	learning_rate: 2.0e-5
    41	max_train_steps: 5000
    42	checkpointing_steps: 2500
    43	inference_steps: 5000
    44	adam_beta1: 0.9
    45	adam_beta2: 0.95
    46	adam_weight_decay: 1.0e-2
    47	adam_epsilon: 1.0e-08
    48	max_grad_norm: 1.0
    49	lr_scheduler: constant_with_warmup 
    50	lr_warmup_steps: 0
    51	lr_num_cycles: 1
    52	
    53	use_ema: True
    54	mixed_precision: bf16
    55	tracker_project_name: vosr
    56	seed: 42
    57	ema_decay: 0.999
    58	
    59	time_dist: ['uniform', 0, 1.0]
    60	
    61	
    62	
    63	cfg_ratio: 0.1
    64	cfg_scale: 0.5
    65	
    66	teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
    67	
    68	
    69	
    70	weak_cond_strength_aelq: 0.1
    71	weak_cond_strength_aelq_list: [0.05, 0.25]
    72	
    73	
    74	
    75	cond_strength_aelq_list: [5, 1]
    76	
    77	
    78	dinov2_size: 448
    79	enc_type: dinov2b
    80	enc_dim: 768
    81	layer_dinov2b_list: [8] # [2,5,8,11]
    82	
    83	interp_type: lin
    84	
    85	u_weight: 1.0
    86	a: 1.0
    87	b: 1.0
    88	
    89	use_pos: False
    90	train_steps: 2
    91	encdim_ratio: 3
    92	t_start: 0
    93	t_end: 1
    94	resume_ckpt: ~
    95	pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
    96	distill_type: rcgm # shortcut, rcgm
    97	
    98	# logging
    99	logging_dir: logs
   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/C_loop
   101	report_to: none
   102	
   103	
   104	
   105	
   106	dataset_type: txt
   107	shuffle_buffer: 2000
   108	
   109	# ---- Looped VOSR keys ----
   110	loss_set: C
   111	loop: true
   112	loop_max_depth: 4
   113	lambda_recon: 0.5
   114	inloop_eval: false
   115	step_log: step_log.jsonl
   116	save_full_state: true
===== dataset list head/tail/count
1 configs/looped/satext_train_dataset.txt
/mnt/sde/hyunbin/LoopedVOSR/data/satext_train_list.txt, 1
/mnt/sde/hyunbin/LoopedVOSR/data/satext_train_list.txt, 1
===== list maker
     1	"""Write the SA-Text train image list (one absolute path per line, sorted) and the dataset
     2	config txt read by train_vosr_distill.load_dataset_config ("<list path>, <repeat>")."""
     3	import argparse
     4	import os
     5	
     6	parser = argparse.ArgumentParser()
     7	parser.add_argument('--root', default='/mnt/nvme1n1/unit_dataset/satext/train')
     8	parser.add_argument('--list_out', default='/mnt/sde/hyunbin/LoopedVOSR/data/satext_train_list.txt')
     9	parser.add_argument('--config_out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
    10	                                                         '..', 'configs', 'looped', 'satext_train_dataset.txt'))
    11	parser.add_argument('--expected', type=int, default=105328)
    12	args = parser.parse_args()
    13	
    14	paths = sorted(os.path.join(os.path.abspath(args.root), f) for f in os.listdir(args.root)
    15	               if f.lower().endswith(('.jpg', '.jpeg')))
    16	assert len(paths) == args.expected, f"found {len(paths)} images, expected {args.expected}"
    17	os.makedirs(os.path.dirname(args.list_out), exist_ok=True)
    18	with open(args.list_out, 'w') as f:
    19	    f.write('\n'.join(paths) + '\n')
    20	with open(os.path.abspath(args.config_out), 'w') as f:
    21	    f.write(f'{os.path.abspath(args.list_out)}, 1\n')
    22	print(f'{len(paths)} paths -> {args.list_out}; config -> {os.path.abspath(args.config_out)}')

exec
/bin/bash -lc "ls -ld /mnt/sdf/hyunbin/LoopedVOSR /mnt/sde/hyunbin/LoopedVOSR/data /mnt/nvme1n1/unit_dataset/satext/train 2>&1
wc -l /mnt/sde/hyunbin/LoopedVOSR/data/satext_train_list.txt 2>&1
sed -n '1,3p' /mnt/sde/hyunbin/LoopedVOSR/data/satext_train_list.txt 2>&1
tail -3 /mnt/sde/hyunbin/LoopedVOSR/data/satext_train_list.txt 2>&1
rg -n \"class TxtPairDataset|train_dataset_txt_paths_list|__getitem__|hq\" dataloaders/realsr_dataset.py | head -80
nl -ba dataloaders/realsr_dataset.py | sed -n '1,230p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 17ms:
drwxrwxr-x 2 cvlab20 cvlab20 4636672 Dec 22  2025 /mnt/nvme1n1/unit_dataset/satext/train
drwxrwxr-x 3 cvlab20 cvlab20    4096 Dec 11 18:38 /mnt/sde/hyunbin/LoopedVOSR/data
drwxrwxr-x 7 cvlab20 cvlab20    4096 Dec 11 19:01 /mnt/sdf/hyunbin/LoopedVOSR
105328 /mnt/sde/hyunbin/LoopedVOSR/data/satext_train_list.txt
/mnt/nvme1n1/unit_dataset/satext/train/sa_100000_crop_2.jpg
/mnt/nvme1n1/unit_dataset/satext/train/sa_1000011_crop_0.jpg
/mnt/nvme1n1/unit_dataset/satext/train/sa_1000018_crop_0.jpg
/mnt/nvme1n1/unit_dataset/satext/train/sa_827464_crop_0.jpg
/mnt/nvme1n1/unit_dataset/satext/train/sa_827465_crop_0.jpg
/mnt/nvme1n1/unit_dataset/satext/train/sa_827467_crop_0.jpg
56:class TxtPairDataset(Dataset):
74:            assert len(args.train_dataset_txt_paths_list) == len(args.train_dataset_prob_paths_list)
75:            for idx_dataset in range(len(args.train_dataset_txt_paths_list)):
76:                with open(args.train_dataset_txt_paths_list[idx_dataset], 'r') as f:
103:    def __getitem__(self, idx):
115:                hq_tensor = self.to_tensor(gt_img)
116:                return {"hq": hq_tensor}
125:        raise RuntimeError(f"Unexpected error in __getitem__ for idx {idx}")
171:            hq_tensor = self.to_tensor(gt_img)
172:            return {"hq": hq_tensor}
180:        folders = args.train_dataset_txt_paths_list
     1	import os
     2	import random
     3	import numpy as np
     4	import torch
     5	import glob
     6	import webdataset as wds
     7	from torch.utils.data import Dataset
     8	from PIL import Image
     9	from torchvision import transforms
    10	import torchvision.transforms as T
    11	
    12	
    13	class CenterCropTestTransform:
    14	    def __init__(self, image_size):
    15	        self.image_size = image_size
    16	
    17	    def __call__(self, pil_image: Image.Image):
    18	        if min(*pil_image.size) < self.image_size:
    19	            scale = self.image_size / min(*pil_image.size)
    20	            new_size = tuple(round(x * scale) for x in pil_image.size)
    21	            pil_image = pil_image.resize(new_size, resample=Image.Resampling.BICUBIC)
    22	
    23	        crop_y = (pil_image.height - self.image_size) // 2
    24	        crop_x = (pil_image.width - self.image_size) // 2
    25	        pil_image = pil_image.crop((
    26	            crop_x, crop_y,
    27	            crop_x + self.image_size, crop_y + self.image_size
    28	        ))
    29	
    30	        return pil_image
    31	
    32	
    33	class RandomCropTransform:
    34	    def __init__(self, image_size):
    35	        self.image_size = image_size
    36	
    37	    def __call__(self, pil_image: Image.Image):
    38	        if min(pil_image.size) < self.image_size:
    39	            scale = self.image_size / min(pil_image.size)
    40	            new_size = tuple(round(x * scale) for x in pil_image.size)
    41	            pil_image = pil_image.resize(new_size, resample=Image.Resampling.BICUBIC)
    42	
    43	        max_x = pil_image.width - self.image_size
    44	        max_y = pil_image.height - self.image_size
    45	        crop_x = random.randint(0, max_x)
    46	        crop_y = random.randint(0, max_y)
    47	
    48	        pil_image = pil_image.crop((
    49	            crop_x, crop_y,
    50	            crop_x + self.image_size, crop_y + self.image_size
    51	        ))
    52	
    53	        return pil_image
    54	
    55	
    56	class TxtPairDataset(Dataset):
    57	    """
    58	    Outputs HQ images as Tensors in [0,1]. Degradation is applied
    59	    in the main training loop as a batched GPU operation.
    60	    """
    61	    def __init__(self, split=None, args=None):
    62	        super().__init__()
    63	        self.max_retry = 10000
    64	        self.args = args
    65	        self.to_tensor = transforms.ToTensor()
    66	
    67	        self.gt_list = []
    68	        self.split = split
    69	
    70	        if self.split == 'train':
    71	            self.random_crop_preproc = transforms.Compose([
    72	                RandomCropTransform(args.resolution),
    73	            ])
    74	            assert len(args.train_dataset_txt_paths_list) == len(args.train_dataset_prob_paths_list)
    75	            for idx_dataset in range(len(args.train_dataset_txt_paths_list)):
    76	                with open(args.train_dataset_txt_paths_list[idx_dataset], 'r') as f:
    77	                    dataset_list = [line.strip() for line in f.readlines()]
    78	                    for idx_ratio in range(args.train_dataset_prob_paths_list[idx_dataset]):
    79	                        gt_length = len(self.gt_list)
    80	                        self.gt_list += dataset_list
    81	                        print(f'=====> append {len(self.gt_list) - gt_length} data.')
    82	        elif self.split == 'test':
    83	            self.test_center_crop_preproc = transforms.Compose([
    84	                CenterCropTestTransform(args.resolution),
    85	            ])
    86	            assert len(args.test_dataset_txt_paths_list) == len(args.test_dataset_prob_paths_list)
    87	            for idx_dataset in range(len(args.test_dataset_txt_paths_list)):
    88	                with open(args.test_dataset_txt_paths_list[idx_dataset], 'r') as f:
    89	                    dataset_list = [line.strip() for line in f.readlines()]
    90	                    for idx_ratio in range(args.test_dataset_prob_paths_list[idx_dataset]):
    91	                        gt_length = len(self.gt_list)
    92	                        self.gt_list += dataset_list
    93	                        print(f'=====> append {len(self.gt_list) - gt_length} data.')
    94	
    95	    def __len__(self):
    96	        return len(self.gt_list)
    97	
    98	    def _load_rgb(self, path):
    99	        with Image.open(path) as im:
   100	            im.load()
   101	            return im.convert("RGB")
   102	
   103	    def __getitem__(self, idx):
   104	        for retry in range(self.max_retry):
   105	            try:
   106	                current_idx = (idx + retry) % len(self.gt_list)
   107	                path = self.gt_list[current_idx]
   108	
   109	                gt_img = self._load_rgb(path)
   110	                if self.split == 'train':
   111	                    gt_img = self.random_crop_preproc(gt_img)
   112	                elif self.split == 'test':
   113	                    gt_img = self.test_center_crop_preproc(gt_img)
   114	
   115	                hq_tensor = self.to_tensor(gt_img)
   116	                return {"hq": hq_tensor}
   117	
   118	            except Exception as e:
   119	                if retry == 0:
   120	                    print(f"Warning: Failed to load {self.gt_list[(idx + retry) % len(self.gt_list)]}: {str(e)}")
   121	                if retry == self.max_retry - 1:
   122	                    raise RuntimeError(f"Failed to load data after {self.max_retry} retries. Last error: {str(e)}")
   123	                continue
   124	
   125	        raise RuntimeError(f"Unexpected error in __getitem__ for idx {idx}")
   126	
   127	
   128	class DegradationMapper:
   129	    """
   130	    Reads images, applies geometric transforms, and outputs [0,1] Tensors.
   131	    Degradation is handled in the GPU training loop.
   132	    """
   133	    def __init__(self, args, split='train'):
   134	        self.args = args
   135	        self.split = split
   136	        self.resolution = args.resolution
   137	
   138	        if self.split == 'train':
   139	            self.random_crop = RandomCropTransform(args.resolution)
   140	        else:
   141	            self.test_center_crop = CenterCropTestTransform(args.resolution)
   142	
   143	        self.to_tensor = T.ToTensor()
   144	
   145	    def __call__(self, sample):
   146	        if not isinstance(sample, dict):
   147	            return None
   148	
   149	        img_key = None
   150	        for k in sample.keys():
   151	            if k in ("jpg", "png", "jpeg", "bmp", "webp"):
   152	                img_key = k
   153	                break
   154	        if img_key is None:
   155	            return None
   156	
   157	        try:
   158	            gt_img = sample[img_key]
   159	
   160	            if isinstance(gt_img, np.ndarray):
   161	                gt_img = Image.fromarray(gt_img)
   162	            else:
   163	                if gt_img.mode != 'RGB':
   164	                    gt_img = gt_img.convert("RGB")
   165	
   166	            if self.split == 'train':
   167	                gt_img = self.random_crop(gt_img)
   168	            elif self.split == 'test':
   169	                gt_img = self.test_center_crop(gt_img)
   170	
   171	            hq_tensor = self.to_tensor(gt_img)
   172	            return {"hq": hq_tensor}
   173	
   174	        except Exception:
   175	            return None
   176	
   177	
   178	def build_webdataset_pipeline(args, split='train'):
   179	    if split == 'train':
   180	        folders = args.train_dataset_txt_paths_list
   181	        ratios = args.train_dataset_prob_paths_list
   182	    else:
   183	        folders = args.test_dataset_txt_paths_list
   184	        ratios = args.test_dataset_prob_paths_list
   185	
   186	    total_ratio = sum(ratios)
   187	    probs = [r / total_ratio for r in ratios]
   188	
   189	    shuffle_buffer = getattr(args, 'shuffle_buffer', 5000)
   190	
   191	    datasets = []
   192	    for folder in folders:
   193	        tar_files = sorted(glob.glob(os.path.join(folder, "*.tar")))
   194	        if not tar_files:
   195	            print(f"Warning: No tar files found in {folder}")
   196	            continue
   197	
   198	        ds = wds.DataPipeline(
   199	            wds.ResampledShards(tar_files, deterministic=False),
   200	            wds.split_by_node,
   201	            wds.split_by_worker,
   202	            wds.tarfile_to_samples(handler=wds.warn_and_continue),
   203	            wds.shuffle(shuffle_buffer),
   204	            wds.decode("rgb8", handler=wds.warn_and_continue),
   205	        )
   206	        datasets.append(ds)
   207	
   208	    if not datasets:
   209	        raise RuntimeError("No valid datasets created.")
   210	
   211	    if len(datasets) > 1:
   212	        mixed_loader = wds.RandomMix(datasets, probs)
   213	    else:
   214	        mixed_loader = datasets[0]
   215	
   216	    mapper = DegradationMapper(args, split=split)
   217	
   218	    loader = wds.DataPipeline(
   219	        mixed_loader,
   220	        wds.map(mapper),
   221	        wds.select(lambda x: x is not None),
   222	    )
   223	
   224	    total_tars = sum([len(glob.glob(os.path.join(f, "*.tar"))) for f in folders])
   225	    num_samples_est = total_tars * 100
   226	
   227	    if split == 'train':
   228	        loader = loader.with_length(1000000000)
   229	    else:
   230	        loader = loader.with_length(num_samples_est)

exec
/bin/bash -lc "rg -n \"LightDecoder|decode_latent|scaling_factor|lwdecoder|lpips-vgg|create_metric\\('lpips\" inference_vosr_onestep.py models -g '*.py'
nl -ba inference_vosr_onestep.py | sed -n '160,330p'
rg -n \"class TiledVAE|def decode_latent|light_decoder\" -g '*.py' . | head -100" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
inference_vosr_onestep.py:24:from models.light_decoder import LightDecoder
inference_vosr_onestep.py:34:SD2_LWDECODER_PATH = 'preset/ckpts/sd21_lwdecoder.pth'
inference_vosr_onestep.py:377:    # 2. Load LightDecoder (sd2 only)
inference_vosr_onestep.py:380:        print(f"Loading LightDecoder from {SD2_LWDECODER_PATH}...")
inference_vosr_onestep.py:383:        light_decoder = LightDecoder(
models/light_decoder.py:27:class LightDecoder(nn.Module):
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
./looped_eval/pipeline.py:32:from models.light_decoder import LightDecoder  # noqa: E402
./looped_eval/pipeline.py:152:        self.light_decoder = LightDecoder(
./looped_eval/pipeline.py:156:        self.light_decoder.load_state_dict(ck['model_state_dict'])
./looped_eval/pipeline.py:157:        self.light_decoder.to(device).eval()
./looped_eval/pipeline.py:224:        return decode_dispatch(self.vae, latent, self.args, None, None, self.light_decoder)
./tiled_vae.py:86:def decode_latent(vae, sr_latent, args, latents_mean, latents_std, light_decoder=None):
./tiled_vae.py:90:        return light_decoder(sr_u).clamp(-1, 1)
./tiled_vae.py:149:                        light_decoder=None, tile_size=1024, tile_overlap=None):
./tiled_vae.py:154:    Works for both qwen and sd2 (sd2 needs `light_decoder`).
./tiled_vae.py:162:        return decode_latent(vae, sr_latent, args, latents_mean, latents_std, light_decoder)
./tiled_vae.py:177:                                args, latents_mean, latents_std, light_decoder)
./tiled_vae.py:199:def decode_dispatch(vae, sr_latent, args, latents_mean, latents_std, light_decoder=None):
./tiled_vae.py:205:                                   light_decoder, tile_size=ts, tile_overlap=overlap)
./tiled_vae.py:206:    return decode_latent(vae, sr_latent, args, latents_mean, latents_std, light_decoder)
./inference_vosr.py:24:from models.light_decoder import LightDecoder
./inference_vosr.py:181:    device='cuda', light_decoder=None,
./inference_vosr.py:220:            return decode_dispatch(vae, sr_latent, args, latents_mean, latents_std, light_decoder)
./inference_vosr.py:300:        return decode_dispatch(vae, z, args, latents_mean, latents_std, light_decoder)
./inference_vosr.py:373:    light_decoder = None
./inference_vosr.py:378:        light_decoder = LightDecoder(
./inference_vosr.py:384:        light_decoder.load_state_dict(ckpt["model_state_dict"])
./inference_vosr.py:385:        light_decoder.to(device).eval()
./inference_vosr.py:471:                    device=device, light_decoder=light_decoder,
./inference_vosr.py:480:                    sr_tensor = decode_dispatch(vae, sr_latent, args, latents_mean, latents_std, light_decoder)
./train_vosr_distill.py:541:        from models.light_decoder import LightDecoder
./train_vosr_distill.py:544:        light_decoder = LightDecoder(
./train_vosr_distill.py:550:        light_decoder.load_state_dict(lw_ckpt["model_state_dict"])
./train_vosr_distill.py:551:        light_decoder = light_decoder.to(accelerator.device).eval()
./train_vosr_distill.py:552:        requires_grad(light_decoder, False)
./train_vosr_distill.py:554:        decode_fn = lambda zl: light_decoder(zl / ae_scaling_factor)  # same as tiled_vae.decode_latent, without clamp
./tests/test_looped.py:14:from models.light_decoder import LightDecoder
./inference_vosr_onestep.py:24:from models.light_decoder import LightDecoder
./inference_vosr_onestep.py:196:    device='cuda', light_decoder=None,
./inference_vosr_onestep.py:240:            return decode_dispatch(vae, z, args, latents_mean, latents_std, light_decoder)
./inference_vosr_onestep.py:296:        return decode_dispatch(vae, z, args, latents_mean, latents_std, light_decoder)
./inference_vosr_onestep.py:378:    light_decoder = None
./inference_vosr_onestep.py:383:        light_decoder = LightDecoder(
./inference_vosr_onestep.py:389:        light_decoder.load_state_dict(ckpt["model_state_dict"])
./inference_vosr_onestep.py:390:        light_decoder.to(device).eval()
./inference_vosr_onestep.py:478:                    device=device, light_decoder=light_decoder,
./inference_vosr_onestep.py:485:                    sr_tensor = decode_dispatch(vae, sr_latent, args, latents_mean, latents_std, light_decoder)

exec
/bin/bash -lc "nl -ba tiled_vae.py | sed -n '70,115p'
nl -ba models/light_decoder.py | sed -n '1,220p'
python - <<'PY'
import yaml,glob,os
for f in sorted(glob.glob('configs/looped/*.yml')):
 d=yaml.safe_load(open(f)); print(os.path.basename(f), d['loss_set'],d['loop'],d['train_batch_size'],d['gradient_accumulation_steps'],d.get('loop_state_norm','none'),d.get('loop_fuse_lr_mult',1.0),d['save_full_state'],d['output_dir'])
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
     1	# coding=utf-8
     2	"""
     3	Lightweight SD2 VAE Decoder with halved channel dimensions.
     4	
     5	Original SD2 VAE Decoder:
     6	    block_out_channels = [128, 256, 512, 512]
     7	    layers_per_block = 2  (results in 3 resnets per UpBlock)
     8	    mid_block: 2 ResnetBlock2D + 1 Attention (512-dim)
     9	    conv_in: 4 -> 512
    10	    conv_out: 128 -> 3
    11	
    12	Light Decoder (this file):
    13	    block_out_channels = [64, 128, 256, 256]
    14	    layers_per_block = 2  (results in 3 resnets per UpBlock, same structure)
    15	    mid_block: 2 ResnetBlock2D + 1 Attention (256-dim)
    16	    conv_in: 4 -> 256
    17	    conv_out: 64 -> 3
    18	
    19	Self-attention in mid_block is preserved. Channel dimensions are halved.
    20	"""
    21	
    22	import torch
    23	import torch.nn as nn
    24	from diffusers.models.unets.unet_2d_blocks import UpDecoderBlock2D, UNetMidBlock2D
    25	
    26	
    27	class LightDecoder(nn.Module):
    28	    """
    29	    Lightweight VAE Decoder for SD2 with halved channels.
    30	    
    31	    Accepts latent z of shape [B, 4, H/8, W/8] and outputs RGB image [B, 3, H, W].
    32	    """
    33	
    34	    def __init__(
    35	        self,
    36	        in_channels: int = 4,
    37	        out_channels: int = 3,
    38	        block_out_channels=(64, 128, 256, 256),
    39	        layers_per_block: int = 2,
    40	        norm_num_groups: int = 32,
    41	        act_fn: str = "silu",
    42	        mid_block_add_attention: bool = True,
    43	    ):
    44	        super().__init__()
    45	
    46	        self.in_channels = in_channels
    47	        self.out_channels = out_channels
    48	        self.block_out_channels = block_out_channels
    49	        self.layers_per_block = layers_per_block
    50	
    51	        # Reversed block_out_channels for decoder (goes from deepest to shallowest)
    52	        reversed_block_out_channels = list(reversed(block_out_channels))
    53	
    54	        # conv_in: latent_channels -> deepest channel dim
    55	        self.conv_in = nn.Conv2d(
    56	            in_channels,
    57	            reversed_block_out_channels[0],
    58	            kernel_size=3,
    59	            stride=1,
    60	            padding=1,
    61	        )
    62	
    63	        # Mid block with attention
    64	        # attention_head_dim should match in_channels (single-head attention),
    65	        # consistent with diffusers Decoder which uses attention_head_dim=block_out_channels[-1]
    66	        self.mid_block = UNetMidBlock2D(
    67	            in_channels=reversed_block_out_channels[0],
    68	            temb_channels=None,
    69	            dropout=0.0,
    70	            num_layers=1,
    71	            resnet_eps=1e-6,
    72	            resnet_act_fn=act_fn,
    73	            resnet_groups=norm_num_groups,
    74	            add_attention=mid_block_add_attention,
    75	            attention_head_dim=reversed_block_out_channels[0],
    76	        )
    77	
    78	        # Up blocks
    79	        self.up_blocks = nn.ModuleList([])
    80	        output_channel = reversed_block_out_channels[0]
    81	        for i, up_block_out_channel in enumerate(reversed_block_out_channels):
    82	            prev_output_channel = output_channel
    83	            output_channel = up_block_out_channel
    84	            is_final_block = i == len(reversed_block_out_channels) - 1
    85	
    86	            up_block = UpDecoderBlock2D(
    87	                in_channels=prev_output_channel,
    88	                out_channels=output_channel,
    89	                num_layers=layers_per_block + 1,  # diffusers convention: layers_per_block + 1 resnets
    90	                resnet_eps=1e-6,
    91	                resnet_act_fn=act_fn,
    92	                resnet_groups=norm_num_groups,
    93	                add_upsample=not is_final_block,
    94	            )
    95	            self.up_blocks.append(up_block)
    96	
    97	        # Output layers
    98	        self.conv_norm_out = nn.GroupNorm(
    99	            num_channels=block_out_channels[0],
   100	            num_groups=norm_num_groups,
   101	            eps=1e-6,
   102	        )
   103	        self.conv_act = nn.SiLU()
   104	        self.conv_out = nn.Conv2d(
   105	            block_out_channels[0],
   106	            out_channels,
   107	            kernel_size=3,
   108	            stride=1,
   109	            padding=1,
   110	        )
   111	
   112	    def forward(self, z: torch.Tensor) -> torch.Tensor:
   113	        """
   114	        Args:
   115	            z: Latent tensor of shape [B, in_channels, H', W']
   116	        Returns:
   117	            Decoded image of shape [B, out_channels, H, W]
   118	        """
   119	        # conv_in
   120	        h = self.conv_in(z)
   121	
   122	        # mid block
   123	        h = self.mid_block(h)
   124	
   125	        # up blocks
   126	        for up_block in self.up_blocks:
   127	            h = up_block(h)
   128	
   129	        # output
   130	        h = self.conv_norm_out(h)
   131	        h = self.conv_act(h)
   132	        h = self.conv_out(h)
   133	
   134	        return h
A_c1.yml A False 16 2 none 1.0 True /mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1
A_loop.yml A True 16 2 none 1.0 True /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop
A_loop_rms.yml A True 16 2 rms 1.0 True /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms
B_c1.yml B False 32 1 none 1.0 True /mnt/sdf/hyunbin/LoopedVOSR/runs/B_c1
B_loop.yml B True 32 1 none 1.0 True /mnt/sdf/hyunbin/LoopedVOSR/runs/B_loop
C_c1.yml C False 8 4 none 1.0 True /mnt/sdf/hyunbin/LoopedVOSR/runs/C_c1
C_loop.yml C True 8 4 none 1.0 True /mnt/sdf/hyunbin/LoopedVOSR/runs/C_loop

exec
/bin/bash -lc 'nl -ba tests/test_looped.py

nl -ba tests/gpu_zero_fuse_equiv.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	"""CPU unit tests for the looped LightningDiT, the loop-aware losses and the loop-count sampler.
     2	Run from the VOSR dir:
     3	  CUDA_VISIBLE_DEVICES="" TORCHDYNAMO_DISABLE=1 PYTHONPATH=. python -m pytest -q tests/test_looped.py
     4	"""
     5	import random
     6	from types import SimpleNamespace
     7	
     8	import numpy as np
     9	import pytest
    10	import torch
    11	import torch.nn as nn
    12	
    13	from models.lightningdit import LightningDiT
    14	from models.light_decoder import LightDecoder
    15	from vosr import VOSR, sample_n_loops
    16	
    17	KW = dict(input_size=8, patch_size=2, in_channels=8, out_channels=4, hidden_size=64, depth=2, num_heads=4,
    18	          z_dims=32, encdim_ratio=1, auxiliary_time_cond=True, use_qknorm=True, use_swiglu=True,
    19	          use_rope=True, use_rmsnorm=True)
    20	
    21	
    22	@pytest.fixture(autouse=True)
    23	def _no_cuda_rng(monkeypatch):
    24	    # the RCGM loss saves/restores the CUDA RNG state; make that a no-op on CPU
    25	    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda *a, **k: None)
    26	    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda *a, **k: None)
    27	
    28	
    29	def _models(seed=0):
    30	    torch.manual_seed(seed)
    31	    m0 = LightningDiT(**KW)
    32	    # give the zero-initialised head non-zero weights so outputs depend on the blocks
    33	    for p in m0.final_layer.parameters():
    34	        nn.init.normal_(p, std=0.1)
    35	    m1 = LightningDiT(**KW, loop_fuse=True)
    36	    m1.load_state_dict(m0.state_dict(), strict=False)
    37	    return m0, m1
    38	
    39	
    40	def _inputs(B=2, seed=1):
    41	    g = torch.Generator().manual_seed(seed)
    42	    x = torch.randn(B, 8, 8, 8, generator=g)
    43	    t = torch.rand(B, generator=g)
    44	    r = torch.rand(B, generator=g) * t
    45	    z = [torch.randn(B, 16, 32, generator=g)]
    46	    return x, t, r, z
    47	
    48	
    49	def test_default_model_has_no_loop_fuse_and_upstream_keys():
    50	    m0, m1 = _models()
    51	    assert m0.loop_fuse is None
    52	    assert not any(k.startswith("loop_fuse") for k in m0.state_dict())
    53	    assert set(m1.state_dict()) - set(m0.state_dict()) == {"loop_fuse.weight", "loop_fuse.bias"}
    54	    assert torch.count_nonzero(m1.loop_fuse.weight) == 0 and torch.count_nonzero(m1.loop_fuse.bias) == 0
    55	
    56	
    57	def test_upstream_state_dict_load_missing_keys():
    58	    m0, _ = _models()
    59	    looped = LightningDiT(**KW, loop_fuse=True)
    60	    msg = looped.load_state_dict(m0.state_dict(), strict=False)
    61	    assert sorted(msg.missing_keys) == ["loop_fuse.bias", "loop_fuse.weight"] and not msg.unexpected_keys
    62	    plain = LightningDiT(**KW)
    63	    msg = plain.load_state_dict(m0.state_dict(), strict=False)
    64	    assert not msg.missing_keys and not msg.unexpected_keys
    65	
    66	
    67	@pytest.mark.parametrize("flexible", [False, True])
    68	def test_zero_fuse_equivalence(flexible):
    69	    m0, m1 = _models()
    70	    m0.eval(), m1.eval()
    71	    x, t, r, z = _inputs()
    72	    with torch.no_grad():
    73	        f0 = m0.forward_flexible if flexible else m0.forward
    74	        f1 = m1.forward_flexible if flexible else m1.forward
    75	        ref = f0(x, t, r, z)
    76	        for n in (1, 2, 3, 4, 8):
    77	            assert torch.equal(f1(x, t, r, z, n_loops=n), ref)
    78	
    79	
    80	@pytest.mark.parametrize("flexible", [False, True])
    81	def test_nonzero_fuse_changes_output_only_for_two_or_more_loops(flexible):
    82	    m0, m1 = _models()
    83	    nn.init.normal_(m1.loop_fuse.weight, std=0.1)
    84	    nn.init.normal_(m1.loop_fuse.bias, std=0.1)
    85	    x, t, r, z = _inputs()
    86	    with torch.no_grad():
    87	        f1 = m1.forward_flexible if flexible else m1.forward
    88	        ref = m0(x, t, r, z)
    89	        assert torch.equal(f1(x, t, r, z, n_loops=1), ref)
    90	        for n in (2, 3):
    91	            assert (f1(x, t, r, z, n_loops=n) - ref).abs().max() > 1e-4
    92	
    93	
    94	def test_n_loops_without_loop_fuse_raises():
    95	    m0, _ = _models()
    96	    x, t, r, z = _inputs()
    97	    with pytest.raises(ValueError):
    98	        m0(x, t, r, z, n_loops=2)
    99	    with pytest.raises(ValueError):
   100	        m0.forward_flexible(x, t, r, z, n_loops=2)
   101	
   102	
   103	def _record_block_grad_mode(model):
   104	    seen = []
   105	    blk = model.blocks[0]
   106	    orig = blk.forward
   107	
   108	    def wrapped(*a, **k):
   109	        seen.append(torch.is_grad_enabled())
   110	        return orig(*a, **k)
   111	    blk.forward = wrapped
   112	    return seen
   113	
   114	
   115	@pytest.mark.parametrize("use_checkpoint", [False, True])
   116	def test_gradient_only_through_last_pass(use_checkpoint):
   117	    _, m1 = _models()
   118	    m1.use_checkpoint = use_checkpoint
   119	    nn.init.normal_(m1.loop_fuse.weight, std=0.1)
   120	    seen = _record_block_grad_mode(m1)
   121	    x, t, r, z = _inputs()
   122	    out = m1(x, t, r, z, n_loops=3)
   123	    # checkpoint(use_reentrant=True) runs the block forward under no_grad, then re-runs it in backward
   124	    if not use_checkpoint:
   125	        assert seen == [False, False, True]
   126	    else:
   127	        assert seen == [False, False, False]
   128	    out.square().mean().backward()
   129	    if use_checkpoint:
   130	        assert seen[-1] is True  # recomputation in backward happens for the last pass only
   131	        assert len(seen) == 4
   132	    assert m1.loop_fuse.weight.grad is not None and m1.loop_fuse.weight.grad.abs().sum() > 0
   133	    assert m1.x_embedder.proj.weight.grad.abs().sum() > 0
   134	
   135	    # the gradient equals that of a manual "previous passes detached" computation
   136	    g_loop = {n: p.grad.clone() for n, p in m1.named_parameters() if p.grad is not None}
   137	    m1.zero_grad(set_to_none=True)
   138	    with torch.no_grad():
   139	        _, passes = m1(x, t, r, z, n_loops=2, return_passes=True)
   140	    h_prev = passes["hidden"][-1]
   141	    orig_fuse = m1.loop_fuse.forward
   142	    calls = []
   143	
   144	    def fuse_from_fixed_h(h):
   145	        calls.append(1)
   146	        return orig_fuse(h_prev)
   147	    m1.loop_fuse.forward = fuse_from_fixed_h
   148	    out2 = m1(x, t, r, z, n_loops=2)  # pass 2 input = x0 + loop_fuse(h_prev of the 3-loop run)
   149	    m1.loop_fuse.forward = orig_fuse
   150	    torch.testing.assert_close(out2, out.detach(), rtol=0, atol=1e-6)
   151	    out2.square().mean().backward()
   152	    for n, g in g_loop.items():
   153	        torch.testing.assert_close(m1.get_parameter(n).grad, g, rtol=1e-5, atol=1e-7)
   154	
   155	
   156	def test_no_grad_respected():
   157	    _, m1 = _models()
   158	    seen = _record_block_grad_mode(m1)
   159	    x, t, r, z = _inputs()
   160	    with torch.no_grad():
   161	        out = m1(x, t, r, z, n_loops=3)
   162	    assert seen == [False, False, False] and not out.requires_grad
   163	
   164	
   165	def test_return_passes():
   166	    _, m1 = _models()
   167	    nn.init.normal_(m1.loop_fuse.weight, std=0.1)
   168	    x, t, r, z = _inputs()
   169	    out, passes = m1(x, t, r, z, n_loops=3, return_passes=True)
   170	    assert len(passes["hidden"]) == 3 and len(passes["outputs"]) == 3
   171	    assert all(not h.requires_grad for h in passes["hidden"] + passes["outputs"])
   172	    assert out.requires_grad
   173	    torch.testing.assert_close(passes["outputs"][-1], out.detach())
   174	    with torch.no_grad():
   175	        for k in (1, 2):
   176	            torch.testing.assert_close(passes["outputs"][k - 1], m1(x, t, r, z, n_loops=k))
   177	
   178	
   179	def test_sample_onestep_explicit_noise_and_n_loops():
   180	    _, m1 = _models()
   181	    calls = []
   182	
   183	    class Rec(nn.Module):
   184	        def __init__(self, m):
   185	            super().__init__()
   186	            self.m = m
   187	
   188	        def forward(self, *a, **k):
   189	            calls.append(k.get("n_loops"))
   190	            return self.m(*a, **k)
   191	    vosr = _vosr()
   192	    lq = torch.randn(2, 4, 8, 8)
   193	    z = [torch.randn(2, 16, 32)]
   194	    noise = torch.randn(2, 4, 8, 8)
   195	    a = vosr.sample_onestep(Rec(m1), lq, venc_fea=z, n_steps=2, n_loops=3, noise=noise)
   196	    b = vosr.sample_onestep(Rec(m1), lq, venc_fea=z, n_steps=2, n_loops=3, noise=noise.clone())
   197	    assert torch.equal(a, b) and calls == [3, 3, 3, 3]
   198	    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False})
   199	    vosr.args.weak_cond_strength_aelq_list = [0.05, 0.25]
   200	    c = vosr.sample_multistep_fm(tea, lq, venc_fea=z, n_steps=2, noise=noise)
   201	    d = vosr.sample_multistep_fm(tea, lq, venc_fea=z, n_steps=2, noise=noise)
   202	    assert torch.equal(c, d)
   203	
   204	
   205	# ---------------- losses ----------------
   206	
   207	def _vosr():
   208	    args = SimpleNamespace(cond_strength_aelq_list=[5, 1], weak_cond_strength_aelq=0.1,
   209	                           weak_cond_strength_aelq_list=[0.05, 0.25])
   210	    return VOSR(u_weight=1.0, time_dist=["uniform", 0, 1.0], cfg_ratio=0.1, cfg_scale=0.5, interp_type="lin",
   211	                accelerator=SimpleNamespace(device=torch.device("cpu")), args=args)
   212	
   213	
   214	class Recorder(nn.Module):
   215	    def __init__(self, m, log):
   216	        super().__init__()
   217	        self.m, self.log = m, log
   218	
   219	    def forward(self, *a, **k):
   220	        self.log.append(k.get("n_loops", "absent"))
   221	        return self.m(*a, **k)
   222	
   223	
   224	def _decoder_and_lpips():
   225	    dec = LightDecoder(block_out_channels=(32, 32), layers_per_block=1)
   226	    dec.eval().requires_grad_(False)
   227	    feat = nn.Conv2d(3, 8, 3, padding=1).requires_grad_(False)
   228	
   229	    def lpips_fn(a, b):  # differentiable stand-in for pyiqa lpips-vgg (inputs in [0, 1])
   230	        assert a.dtype == torch.float32 and b.dtype == torch.float32
   231	        return (feat(a) - feat(b)).abs().mean(dim=(1, 2, 3))
   232	    return dec, lpips_fn
   233	
   234	
   235	@pytest.mark.parametrize("loss_set", ["A", "B", "C"])
   236	@pytest.mark.parametrize("n_loops", [1, 3])
   237	def test_loss_sets_forward_backward_and_n_loops(loss_set, n_loops):
   238	    torch.manual_seed(0)
   239	    _, student = _models()
   240	    nn.init.normal_(student.loop_fuse.weight, std=0.01)
   241	    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
   242	    s_log, t_log = [], []
   243	    s, te = Recorder(student, s_log), Recorder(tea, t_log)
   244	    vosr = _vosr()
   245	    dec, lpips_fn = _decoder_and_lpips()
   246	    B = 2
   247	    lq, hq = torch.randn(B, 4, 8, 8), torch.randn(B, 4, 8, 8)
   248	    z = [torch.randn(B, 16, 32)]
   249	    gt = torch.rand(B, 3, 16, 16) * 2 - 1          # decoder upsamples 2x in this tiny config
   250	    decode_fn = lambda zl: dec(zl / 0.18215)
   251	    if loss_set == "A":
   252	        loss, terms = vosr.loss_recon_onestep(s, lq, z, gt, decode_fn, lpips_fn, n_loops=n_loops)
   253	        assert set(terms) == {"recon_mse", "recon_lpips"}
   254	        assert len(s_log) == 1 and not t_log
   255	    elif loss_set == "B":
   256	        loss, _, terms = vosr.loss_fm_distill_rcgm_improved(s, lq, hq, z, model_tea=te, n_loops=n_loops, return_terms=True)
   257	        assert set(terms) == {"v_loss", "u_loss"}
   258	        assert len(s_log) == 4  # v call, u call, 2 rollout calls
   259	    else:
   260	        loss, _, terms = vosr.loss_set_c(s, lq, hq, z, te, gt, decode_fn, lpips_fn, n_loops=n_loops, lambda_recon=0.5)
   261	        assert {"v_loss", "u_loss", "recon_mse", "recon_lpips", "loss_a", "loss_b"} <= set(terms)
   262	        torch.testing.assert_close(loss.detach(), terms["loss_b"] + 0.5 * terms["loss_a"])
   263	        assert len(s_log) == 5
   264	    assert s_log == [n_loops] * len(s_log)
   265	    assert all(v == "absent" for v in t_log)        # teacher never gets n_loops
   266	    assert torch.isfinite(loss)
   267	    loss.backward()
   268	    assert student.x_embedder.proj.weight.grad.abs().sum() > 0
   269	    if n_loops > 1:
   270	        assert student.loop_fuse.weight.grad.abs().sum() > 0
   271	    assert all(p.grad is None for p in tea.parameters())
   272	    assert all(p.grad is None for p in dec.parameters())
   273	
   274	
   275	def test_rcgm_default_call_unchanged_signature():
   276	    # upstream call shape still works and returns (loss, loss)
   277	    _, student = _models()
   278	    vosr = _vosr()
   279	    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
   280	    out = vosr.loss_fm_distill_rcgm_improved(student, torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8),
   281	                                             [torch.randn(2, 16, 32)], model_tea=tea)
   282	    assert len(out) == 2 and out[0] is out[1]
   283	
   284	
   285	def test_set_a_gradient_reaches_student_not_decoder():
   286	    torch.manual_seed(0)
   287	    _, student = _models()
   288	    dec, lpips_fn = _decoder_and_lpips()
   289	    vosr = _vosr()
   290	    lq = torch.randn(2, 4, 8, 8)
   291	    loss, _ = vosr.loss_recon_onestep(student, lq, [torch.randn(2, 16, 32)], torch.rand(2, 3, 16, 16) * 2 - 1,
   292	                                      lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=1)
   293	    loss.backward()
   294	    assert student.final_layer.linear.weight.grad.abs().sum() > 0
   295	    assert student.blocks[0].attn.qkv.weight.grad.abs().sum() > 0
   296	    assert all(p.grad is None for p in dec.parameters())
   297	    assert student.loop_fuse.weight.grad is None   # unused at n_loops == 1
   298	
   299	
   300	# ---------------- loop-count sampler ----------------
   301	
   302	def test_sampler_deterministic_uniform_and_isolated():
   303	    st = (random.getstate(), np.random.get_state(), torch.get_rng_state())
   304	    a = [sample_n_loops(42, s, 4) for s in range(4000)]
   305	    b = [sample_n_loops(42, s, 4) for s in range(4000)]
   306	    assert a == b
   307	    assert random.getstate() == st[0]
   308	    assert all(np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y
   309	               for x, y in zip(np.random.get_state(), st[1]))
   310	    assert torch.equal(torch.get_rng_state(), st[2])
   311	    assert set(a) == {1, 2, 3, 4}
   312	    counts = np.bincount(a, minlength=5)[1:]
   313	    assert np.all(np.abs(counts / len(a) - 0.25) < 0.03), counts
   314	    assert [sample_n_loops(43, s, 4) for s in range(200)] != a[:200]
   315	    assert all(sample_n_loops(42, s, 1) == 1 for s in range(50))
   316	
   317	
   318	
   319	# ---------------- DDP: loop_fuse unused on n_loops == 1 steps ----------------
   320	
   321	def _ddp_worker(rank, world, port, find_unused, q):
   322	    import os
   323	    import torch.distributed as dist
   324	    from torch.nn.parallel import DistributedDataParallel as DDP
   325	    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
   326	    dist.init_process_group("gloo", rank=rank, world_size=world)
   327	    try:
   328	        torch.manual_seed(0)
   329	        m = DDP(LightningDiT(**KW, loop_fuse=True), find_unused_parameters=find_unused)
   330	        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
   331	        x, t, r, z = _inputs(seed=10 + rank)
   332	        for step in range(4):
   333	            n = sample_n_loops(42, step, 2)  # same on every rank
   334	            opt.zero_grad(set_to_none=True)
   335	            m(x, t, r, z, n_loops=n).square().mean().backward()
   336	            opt.step()
   337	        w = m.module.loop_fuse.weight.detach().clone()
   338	        dist.all_reduce(w)
   339	        q.put((rank, "ok", torch.allclose(w / world, m.module.loop_fuse.weight)))
   340	    except Exception as e:  # noqa
   341	        q.put((rank, "err", repr(e)[:200]))
   342	    finally:
   343	        dist.destroy_process_group()
   344	
   345	
   346	def test_ddp_unused_loop_fuse_with_find_unused_parameters():
   347	    import torch.multiprocessing as mp
   348	    seq = [sample_n_loops(42, s, 2) for s in range(4)]
   349	    assert 1 in seq and 2 in seq  # the run exercises both an unused and a used loop_fuse step
   350	    ctx = mp.get_context("spawn")
   351	    q = ctx.Queue()
   352	    procs = [ctx.Process(target=_ddp_worker, args=(r, 2, 29511, True, q)) for r in range(2)]
   353	    [p.start() for p in procs]
   354	    [p.join(120) for p in procs]
   355	    res = sorted(q.get(timeout=10) for _ in procs)
   356	    assert all(s == "ok" and same for _, s, same in res), res
   357	
   358	
   359	# ---------------- loop_state_norm / loop_fuse_lr_mult ----------------
   360	
   361	def _models_rms(seed=0):
   362	    m0, _ = _models(seed)
   363	    m_rms = LightningDiT(**KW, loop_fuse=True, loop_state_norm="rms")
   364	    m_rms.load_state_dict(m0.state_dict(), strict=False)
   365	    return m0, m_rms
   366	
   367	
   368	@pytest.mark.parametrize("flexible", [False, True])
   369	def test_rms_zero_fuse_equivalence(flexible):
   370	    m0, m_rms = _models_rms()
   371	    x, t, r, z = _inputs()
   372	    with torch.no_grad():
   373	        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
   374	        f = m_rms.forward_flexible if flexible else m_rms
   375	        for n in (1, 2, 4):
   376	            assert torch.equal(f(x, t, r, z, n_loops=n), ref)
   377	
   378	
   379	def test_rms_changes_output_only_with_nonzero_fuse_and_two_or_more_loops():
   380	    _, m_none = _models()
   381	    _, m_rms = _models_rms()
   382	    for m in (m_none, m_rms):
   383	        torch.manual_seed(5)
   384	        nn.init.normal_(m.loop_fuse.weight, std=0.1)
   385	        nn.init.normal_(m.loop_fuse.bias, std=0.1)
   386	    x, t, r, z = _inputs()
   387	    with torch.no_grad():
   388	        assert torch.equal(m_rms(x, t, r, z, n_loops=1), m_none(x, t, r, z, n_loops=1))
   389	        for n in (2, 3):
   390	            assert (m_rms(x, t, r, z, n_loops=n) - m_none(x, t, r, z, n_loops=n)).abs().max() > 1e-4
   391	        # the fused input is the RMS-normalised state
   392	        _, p = m_rms(x, t, r, z, n_loops=2, return_passes=True)
   393	        h = p["hidden"][0]
   394	        hn = m_rms._loop_state(h)
   395	        torch.testing.assert_close(hn.pow(2).mean(-1), torch.ones_like(hn[..., 0]), rtol=1e-4, atol=1e-4)
   396	        assert torch.equal(m_none._loop_state(h), h)
   397	    with pytest.raises(AssertionError):
   398	        LightningDiT(**KW, loop_fuse=True, loop_state_norm="layer")
   399	
   400	
   401	def test_rms_gradient_only_last_pass():
   402	    _, m = _models_rms()
   403	    nn.init.normal_(m.loop_fuse.weight, std=0.1)
   404	    seen = _record_block_grad_mode(m)
   405	    x, t, r, z = _inputs()
   406	    m(x, t, r, z, n_loops=3).square().mean().backward()
   407	    assert seen == [False, False, True]
   408	    assert m.loop_fuse.weight.grad.abs().sum() > 0
   409	
   410	
   411	def test_optimizer_param_groups():
   412	    from train_vosr_distill import optimizer_params
   413	    _, m = _models()
   414	    # default: exactly model.parameters() -> one group, as upstream
   415	    opt = torch.optim.AdamW(optimizer_params(m, 2e-5, 1.0), lr=2e-5)
   416	    assert len(opt.param_groups) == 1 and len(opt.param_groups[0]["params"]) == len(list(m.parameters()))
   417	    opt = torch.optim.AdamW(optimizer_params(m, 2e-5, 0.1), lr=2e-5)
   418	    assert len(opt.param_groups) == 2
   419	    assert opt.param_groups[0]["lr"] == 2e-5 and opt.param_groups[1]["lr"] == pytest.approx(2e-6)
   420	    ids = {id(p) for p in opt.param_groups[1]["params"]}
   421	    assert ids == {id(m.loop_fuse.weight), id(m.loop_fuse.bias)}
   422	    assert len(opt.param_groups[0]["params"]) + 2 == len(list(m.parameters()))
   423	    # the scheduler scales each group from its own base lr
   424	    from diffusers.optimization import get_scheduler
   425	    sch = get_scheduler("constant_with_warmup", optimizer=opt, num_warmup_steps=0, num_training_steps=10)
   426	    sch.step()
   427	    assert sch.get_last_lr() == pytest.approx([2e-5, 2e-6])
   428	    m0, _ = _models()
   429	    with pytest.raises(AssertionError):
   430	        optimizer_params(m0, 2e-5, 0.1)
     1	"""GPU check (not collected by pytest): looped student with loop_fuse loaded from the released
     2	VOSR_0.5B_os checkpoint (loop_fuse stays zero) reproduces the un-looped model for n_loops in {1,2,4,8}.
     3	Run from the VOSR dir: python tests/gpu_zero_fuse_equiv.py"""
     4	import torch
     5	import yaml
     6	from argparse import Namespace
     7	from safetensors.torch import load_file
     8	from models.lightningdit import LightningDiT
     9	
    10	args = Namespace(**yaml.safe_load(open('configs/looped/B_loop.yml')))
    11	sd = load_file(args.pretrained_ckpt)
    12	
    13	
    14	def build(loop_fuse):
    15	    m = LightningDiT(input_size=args.resolution // 8, patch_size=args.patch_size, in_channels=8, out_channels=4,
    16	                     hidden_size=args.dim, depth=args.depth, num_heads=args.num_heads, mlp_ratio=args.mlp_ratio,
    17	                     z_dims=args.enc_dim, encdim_ratio=args.encdim_ratio, auxiliary_time_cond=True,
    18	                     use_qknorm=args.use_qknorm, use_swiglu=args.use_swiglu, use_rope=args.use_rope,
    19	                     use_rmsnorm=args.use_rmsnorm, wo_shift=args.wo_shift,
    20	                     num_fused_layers=len(args.layer_dinov2b_list), loop_fuse=loop_fuse)
    21	    msg = m.load_state_dict(sd, strict=False)
    22	    print(f'loop_fuse={loop_fuse}: missing={msg.missing_keys} unexpected={msg.unexpected_keys}')
    23	    return m.cuda().eval()
    24	
    25	
    26	m0, m1 = build(False), build(True)
    27	g = torch.Generator(device='cuda').manual_seed(0)
    28	B = 2
    29	x = torch.randn(B, 8, 64, 64, device='cuda', generator=g)
    30	z = [torch.randn(B, 1024, 768, device='cuda', generator=g)]
    31	t = torch.ones(B, device='cuda')
    32	r = torch.zeros(B, device='cuda')
    33	with torch.no_grad():
    34	    for dtype_name, ctx in [('fp32', torch.autocast('cuda', enabled=False)),
    35	                            ('bf16-autocast', torch.autocast('cuda', dtype=torch.bfloat16))]:
    36	        with ctx:
    37	            ref = m0(x, t, r, z).float()
    38	            ref_flex = m0.forward_flexible(x, t, r, z).float()
    39	            for n in (1, 2, 4, 8):
    40	                d = (m1(x, t, r, z, n_loops=n).float() - ref).abs().max().item()
    41	                df = (m1.forward_flexible(x, t, r, z, n_loops=n).float() - ref_flex).abs().max().item()
    42	                print(f'{dtype_name} n_loops={n}: max|diff| forward={d:.3e} forward_flexible={df:.3e} (|ref| max {ref.abs().max().item():.3f})')

codex
The six pilot arms are configured with the intended A/B/C per-card layouts and unique output roots; there is also a seventh `A_loop_rms.yml` ablation currently on disk. The main risk area left is restart fidelity: I’m checking the upstream checkpoint behavior and whether a resumed DataLoader continues at the same sample/micro-batch rather than merely restoring model state.
exec
/bin/bash -lc 'TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. pytest -q -p no:cacheprovider tests/test_looped.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 121ms:
Traceback (most recent call last):
  File "/home/cvlab20/anaconda3/bin/pytest", line 11, in <module>
    sys.exit(console_main())
             ~~~~~~~~~~~~^^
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
/bin/bash -lc 'TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. pytest -q -p no:cacheprovider tests/test_looped.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 2 in 6750ms:

==================================== ERRORS ====================================
____________________ ERROR collecting tests/test_looped.py _____________________
ImportError while importing test module '/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py'.
Hint: make sure your test modules/packages have valid Python names.
Traceback:
/home/cvlab20/anaconda3/lib/python3.13/importlib/__init__.py:88: in import_module
    return _bootstrap._gcd_import(name[level:], package, level)
tests/test_looped.py:13: in <module>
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
ERROR tests/test_looped.py
!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
1 warning, 1 error in 5.33s

exec
/bin/bash -lc "ls -1 /home/cvlab20/anaconda3/envs 2>/dev/null | head -50
find /home/cvlab20/anaconda3/envs -maxdepth 3 -path '*/site-packages/fairscale' -type d -print 2>/dev/null
rg -n \"conda|environment|fairscale|python\" README.md requirements* environment* 2>/dev/null | head -100" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
requirements.txt:9:fairscale==0.4.13
requirements.txt:12:opencv-python-headless==4.10.0.84
README.md:81:# create an environment with python >= 3.8
README.md:82:conda create -n vosr python=3.8
README.md:83:conda activate vosr
README.md:184:python inference_vosr_onestep.py \
README.md:206:python inference_vosr.py \
README.md:213:python inference_vosr.py \
README.md:226:python inference_vosr_onestep.py \
README.md:233:python inference_vosr_onestep.py \
README.md:258:python inference_vosr_onestep.py \

exec
/bin/bash -lc "find /home/cvlab20/anaconda3/envs -path '*/site-packages/fairscale' -type d -print 2>/dev/null | head -30
find /mnt/nvme1n1/hyunbin -path '*/site-packages/fairscale' -type d -print 2>/dev/null | head -30" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 130 in 12432ms:
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/fairscale
/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages/fairscale

exec
/bin/bash -lc "/home/cvlab20/anaconda3/envs/vbench/bin/python - <<'PY'
mods=['torch','fairscale','timm','diffusers','pyiqa','accelerate','safetensors','webdataset']
for x in mods:
 try:
  m=__import__(x); print(x,'ok',getattr(m,'__version__',''))
 except Exception as e: print(x,'ERR',repr(e))
PY
/home/cvlab20/anaconda3/envs/pho_tair/bin/python - <<'PY'
mods=['torch','fairscale','timm','diffusers','pyiqa','accelerate','safetensors','webdataset']
for x in mods:
 try:
  m=__import__(x); print(x,'ok',getattr(m,'__version__',''))
 except Exception as e: print(x,'ERR',repr(e))
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 7837ms:
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/clip/clip.py:6: UserWarning: pkg_resources is deprecated as an API. See https://setuptools.pypa.io/en/latest/pkg_resources.html. The pkg_resources package is slated for removal as early as 2025-11-30. Refrain from using this package or pin to Setuptools<81.
  from pkg_resources import packaging
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/timm/models/layers/__init__.py:48: FutureWarning: Importing from timm.models.layers is deprecated, please import via timm.layers
  warnings.warn(f"Importing from {__name__} is deprecated, please import via timm.layers", FutureWarning)
torch ok 2.5.1+cu121
fairscale ok 0.4.13
timm ERR FileNotFoundError(2, "No usable temporary directory found in ['/tmp', '/var/tmp', '/usr/tmp', '/mnt/sde/hyunbin/LoopedVOSR/VOSR']")
diffusers ERR ModuleNotFoundError("No module named 'diffusers'")
pyiqa ok 0.1.10
accelerate ERR ModuleNotFoundError("No module named 'accelerate'")
safetensors ok 0.8.0
webdataset ERR ModuleNotFoundError("No module named 'webdataset'")
torch ok 2.2.2+cu121
fairscale ok 0.4.4
timm ERR ModuleNotFoundError("No module named 'sympy'")
diffusers ERR ModuleNotFoundError("No module named 'diffusers'")
pyiqa ERR ModuleNotFoundError("No module named 'sympy'")
accelerate ERR ModuleNotFoundError("No module named 'safetensors'")
safetensors ERR ModuleNotFoundError("No module named 'safetensors'")
webdataset ERR ModuleNotFoundError("No module named 'webdataset'")

exec
/bin/bash -lc 'git diff --check HEAD -- models/lightningdit.py vosr.py train_vosr_distill.py configs/looped tests/test_looped.py tests/gpu_zero_fuse_equiv.py tools/make_satext_list.py
python -m py_compile models/lightningdit.py vosr.py train_vosr_distill.py tests/test_looped.py tests/gpu_zero_fuse_equiv.py tools/make_satext_list.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 63ms:
configs/looped/A_c1.yml:49: trailing whitespace.
+lr_scheduler: constant_with_warmup 
configs/looped/A_loop.yml:49: trailing whitespace.
+lr_scheduler: constant_with_warmup 
configs/looped/B_c1.yml:49: trailing whitespace.
+lr_scheduler: constant_with_warmup 
configs/looped/B_loop.yml:49: trailing whitespace.
+lr_scheduler: constant_with_warmup 
configs/looped/C_c1.yml:49: trailing whitespace.
+lr_scheduler: constant_with_warmup 
configs/looped/C_loop.yml:49: trailing whitespace.
+lr_scheduler: constant_with_warmup 
[Errno 30] Read-only file system: 'models/__pycache__/lightningdit.cpython-313.pyc.140262496942192'
exec
/bin/bash -lc "git show HEAD:train_vosr_distill.py | nl -ba | sed -n '330,760p'
git show HEAD:train_vosr_distill.py | nl -ba | sed -n '760,1010p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   330	            if len(parts) == 1:
   331	                dataset_path, repeat = parts[0], 1
   332	            elif len(parts) == 2:
   333	                dataset_path, repeat = parts[0], int(parts[1])
   334	            else:
   335	                raise ValueError(f"Invalid line format: {line}")
   336	            txt_paths.append(dataset_path)
   337	            probs.append(repeat)
   338	    return txt_paths, probs
   339	
   340	
   341	def main(config_path):
   342	    
   343	    
   344	    # Load configuration
   345	    import os
   346	    from argparse import Namespace
   347	    config = load_config(config_path)
   348	    args = Namespace(**config)
   349	    args.report_to = normalize_report_to(getattr(args, "report_to", None))
   350	
   351	
   352	
   353	    if args.train_dataset_config is not None:
   354	        txt_paths, probs = load_dataset_config(args.train_dataset_config)
   355	        args.train_dataset_txt_paths_list = txt_paths
   356	        args.train_dataset_prob_paths_list = probs
   357	
   358	    weak_cond_strength_aelq = f'{args.weak_cond_strength_aelq_list[0]}-{args.weak_cond_strength_aelq_list[1]}'
   359	    cfg_param = f's{args.cfg_scale}-r{args.cfg_ratio}-wc{weak_cond_strength_aelq}'
   360	
   361	    if args.time_dist[0] == 'uniform':
   362	        td = 'uni'
   363	    elif args.time_dist[0] == 'lognorm':
   364	        td = f'ln_{args.time_dist[1]}_{args.time_dist[2]}'
   365	
   366	    resume = '_resume' if args.resume_ckpt is not None else ''
   367	
   368	    downsample_scale = 8
   369	    channel = 4 if args.ae_type == 'sd2' else 16
   370	    args.exp_name = (
   371	        f'ldit_distill_bs{args.train_batch_size*args.gradient_accumulation_steps:03d}'
   372	        f'_{args.ae_type}f{downsample_scale}c{channel}'
   373	        f'_size{args.resolution}'
   374	        f'_ps{args.patch_size}_psr1'
   375	        f'_d{args.dim}'
   376	        f'_b{args.depth}'
   377	        f'_h{args.num_heads}'
   378	        f'_uw{args.u_weight}'
   379	        f'_cfg{cfg_param}'
   380	        f'_ts{args.t_start}e{args.t_end}'
   381	        f'_edr{args.encdim_ratio}'
   382	        f'_td{td}'
   383	        f'_type{args.dataset_type}'
   384	        f'_dist{args.distill_type}'
   385	        f"{resume}"
   386	        f"{args.suffix}"
   387	    )
   388	
   389	                    
   390	    print(f'===> expname is {args.exp_name}')
   391	
   392	    args.output_dir = os.path.join(args.output_dir, args.exp_name)
   393	    
   394	    logging_out_dir = Path(args.output_dir, args.logging_dir)
   395	    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=str(args.logging_dir))
   396	
   397	    accelerator = Accelerator(
   398	            gradient_accumulation_steps=args.gradient_accumulation_steps,
   399	            mixed_precision=args.mixed_precision,
   400	            log_with=args.report_to,
   401	            project_config=accelerator_project_config,
   402	        )
   403	
   404	    print(f'===> choose {len(args.layer_dinov2b_list)} layer fea for CA.')
   405	    venc = load_dinov2(args, device=accelerator.device)
   406	    print('===> loading vision encoder')
   407	    checkpoint_dir = f"{args.output_dir}/checkpoints"  # Stores saved model checkpoints
   408	    if accelerator.is_main_process:
   409	        if args.output_dir is not None:
   410	            os.makedirs(args.output_dir, exist_ok=True)
   411	        
   412	        args_dict = vars(args)
   413	        # Save to a JSON file
   414	        json_dir = os.path.join(args.output_dir, "args.json")
   415	        with open(json_dir, 'w') as f:
   416	            json.dump(args_dict, f, indent=4)
   417	        # checkpoint_dir = f"{args.output_dir}/checkpoints"  # Stores saved model checkpoints
   418	        os.makedirs(checkpoint_dir, exist_ok=True)
   419	        logger = create_logger(args.output_dir)
   420	        logger.info(f"Experiment directory created at {args.output_dir}")
   421	
   422	        iqa_lpips = pyiqa.create_metric('lpips', device='cuda')
   423	        iqa_musiq = pyiqa.create_metric('musiq', device='cuda')
   424	            
   425	    if args.ae_type == "qwen":
   426	        from models.qwenimage_vae2d import AutoencoderKLQwenImage2D
   427	        model_ae = AutoencoderKLQwenImage2D.from_pretrained(args.ae_path)
   428	    elif args.ae_type == "sd2":
   429	        from diffusers import AutoencoderKL
   430	        model_ae = AutoencoderKL.from_pretrained(args.ae_path, subfolder="vae")
   431	
   432	    model_ae = model_ae.to(accelerator.device)
   433	    model_ae.eval()
   434	    
   435	    # If passed along, set the training seed now.
   436	    
   437	    
   438	    if accelerator.is_main_process:
   439	        if args.output_dir is not None:
   440	            os.makedirs(args.output_dir, exist_ok=True)
   441	    
   442	    base_channel = 4 if args.ae_type == 'sd2' else 16
   443	
   444	    # Teacher: multi-step flow matching, same architecture as student, no auxiliary_time_cond
   445	    model_tea = LightningDiT(
   446	        input_size=args.resolution // 8,
   447	        patch_size=args.patch_size,
   448	        in_channels=2*base_channel,
   449	        out_channels=base_channel,
   450	        hidden_size=args.dim,
   451	        depth=args.depth,
   452	        num_heads=args.num_heads,
   453	        mlp_ratio=args.mlp_ratio,
   454	        z_dims=args.enc_dim,
   455	        encdim_ratio=args.encdim_ratio,
   456	        auxiliary_time_cond=False,
   457	        use_qknorm=args.use_qknorm,
   458	        use_swiglu=args.use_swiglu,
   459	        use_rope=args.use_rope,
   460	        use_rmsnorm=args.use_rmsnorm,
   461	        wo_shift=args.wo_shift,
   462	        num_fused_layers=len(args.layer_dinov2b_list), 
   463	    )
   464	
   465	    tea_ckpt_path = getattr(args, 'teacher_ckpt', None)
   466	    if tea_ckpt_path is not None:
   467	        from safetensors.torch import load_file as _load_file
   468	        if tea_ckpt_path.endswith(".safetensors"):
   469	            tea_state_dict = _load_file(tea_ckpt_path)
   470	        else:
   471	            tea_state_dict = torch.load(tea_ckpt_path, map_location="cpu")
   472	        load_model_weights_with_interpolation(accelerator, model_tea, tea_state_dict, model_name="Teacher Model")
   473	        if accelerator.is_main_process:
   474	            print(f'=======> Loaded teacher weights from {tea_ckpt_path}')
   475	    
   476	    model_tea = model_tea.to(accelerator.device)
   477	    model_tea.eval()
   478	    requires_grad(model_tea, False)
   479	
   480	    if accelerator.is_main_process:
   481	        tea_total_params = sum(p.numel() for p in model_tea.parameters())
   482	        logger.info(f"===========> Teacher parameters: {tea_total_params} ({tea_total_params / 1e9:.3f} B)")
   483	
   484	    # Student: with auxiliary_time_cond
   485	    model = LightningDiT(
   486	        input_size=args.resolution // 8,
   487	        patch_size=args.patch_size,
   488	        in_channels=2*base_channel,
   489	        out_channels=base_channel,
   490	        hidden_size=args.dim,
   491	        depth=args.depth,
   492	        num_heads=args.num_heads,
   493	        mlp_ratio=args.mlp_ratio,
   494	        z_dims=args.enc_dim,
   495	        encdim_ratio=args.encdim_ratio,
   496	        auxiliary_time_cond=True,
   497	        use_qknorm=args.use_qknorm,
   498	        use_swiglu=args.use_swiglu,
   499	        use_rope=args.use_rope,
   500	        use_rmsnorm=args.use_rmsnorm,
   501	        wo_shift=args.wo_shift,
   502	        num_fused_layers=len(args.layer_dinov2b_list), 
   503	    )
   504	
   505	    total_params = sum(p.numel() for p in model.parameters())
   506	    total_params_in_billion = total_params / 1e9
   507	    if accelerator.is_main_process:
   508	        logger.info(f"===========> Student parameters: {total_params} ({total_params_in_billion:.3f} B)")
   509	
   510	    model.train()
   511	
   512	    def unwrap_model(model):
   513	        model = accelerator.unwrap_model(model)
   514	        return model
   515	
   516	    # Optimizer creation
   517	    params_to_optimize = model.parameters()
   518	
   519	    if args.use_8bit_adam:
   520	        try:
   521	            import bitsandbytes as bnb
   522	        except ImportError:
   523	            raise ImportError(
   524	                "To use 8-bit Adam, please install the bitsandbytes library: `pip install bitsandbytes`."
   525	            )
   526	
   527	        optimizer_class = bnb.optim.AdamW8bit
   528	    else:
   529	        optimizer_class = torch.optim.AdamW
   530	
   531	    optimizer = optimizer_class(
   532	            params_to_optimize,
   533	            lr=args.learning_rate,
   534	            betas=(args.adam_beta1, args.adam_beta2),
   535	            weight_decay=args.adam_weight_decay,
   536	            eps=args.adam_epsilon,
   537	        )
   538	
   539	    lr_scheduler = get_scheduler(
   540	        args.lr_scheduler,
   541	        optimizer=optimizer,
   542	        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
   543	        num_training_steps=args.max_train_steps * accelerator.num_processes,
   544	        num_cycles=args.lr_num_cycles,
   545	        # power=args.lr_power,
   546	    )
   547	
   548	    weight_dtype = torch.float32
   549	    if accelerator.mixed_precision == "fp16":
   550	        weight_dtype = torch.float16
   551	    elif accelerator.mixed_precision == "bf16":
   552	        weight_dtype = torch.bfloat16
   553	
   554	    degradation = RealESRGAN_degradation('params_realsr.yml', device=accelerator.device)
   555	    
   556	
   557	    global_step = 0
   558	
   559	    resume_path, current_step = find_latest_checkpoint(args)
   560	    
   561	    if args.seed is not None:
   562	        seed_to_use = args.seed + current_step
   563	        set_seed(seed_to_use)
   564	        if accelerator.is_main_process:
   565	            logger.info(f"Seed set to {seed_to_use} (Base {args.seed} + Step {current_step})")
   566	    
   567	    local_batch_size = int(args.train_batch_size // accelerator.num_processes)
   568	    
   569	    if accelerator.is_main_process:
   570	        logger.info(f"===========> Batch Size Debug Info (DDP):")
   571	        logger.info(f"  args.train_batch_size (global) = {args.train_batch_size}")
   572	        logger.info(f"  accelerator.num_processes (total GPUs) = {accelerator.num_processes}")
   573	        logger.info(f"  local_batch_size (per GPU) = {local_batch_size}")
   574	        logger.info(f"  gradient_accumulation_steps = {args.gradient_accumulation_steps}")
   575	        logger.info(f"  Effective batch size per GPU = {local_batch_size * args.gradient_accumulation_steps}")
   576	        logger.info(f"  Total effective batch size = {local_batch_size * accelerator.num_processes * args.gradient_accumulation_steps}")
   577	        logger.info(f"  Expected total batch size = {args.train_batch_size * args.gradient_accumulation_steps}")
   578	        if local_batch_size * accelerator.num_processes * args.gradient_accumulation_steps != args.train_batch_size * args.gradient_accumulation_steps:
   579	            logger.warning(f"  ⚠️ WARNING: Batch size mismatch! This may cause training issues.")
   580	    
   581	    num_workers = args.dataloader_num_workers
   582	    prefetch_factor = 4 if args.dataloader_num_workers > 0 else None
   583	    
   584	    # Create dataset
   585	    if args.dataset_type == 'txt':
   586	        train_dataset = TxtPairDataset(split='train', args=args)
   587	        train_dataloader = DataLoader(
   588	            train_dataset,
   589	            batch_size=local_batch_size,
   590	            shuffle=True,
   591	            num_workers=num_workers,
   592	            pin_memory=True,
   593	            drop_last=True,
   594	            persistent_workers=True if num_workers > 0 else False,
   595	            prefetch_factor=prefetch_factor
   596	        )
   597	    elif args.dataset_type == 'webdataset':
   598	        from dataloaders.realsr_dataset import build_webdataset_pipeline
   599	        train_dataset = build_webdataset_pipeline(args, split='train')
   600	        
   601	        train_dataloader = DataLoader(
   602	            train_dataset,
   603	            batch_size=local_batch_size,
   604	            shuffle=False,  # IterableDataset
   605	            num_workers=args.dataloader_num_workers,
   606	            pin_memory=True,
   607	            drop_last=True,
   608	            persistent_workers=True if args.dataloader_num_workers > 0 else False,
   609	            prefetch_factor=4,
   610	            collate_fn=filter_collate_fn,
   611	        )
   612	    
   613	    
   614	
   615	    if accelerator.is_main_process:
   616	        # logger.info(f"Dataset contains {len(train_dataset):,} images")
   617	        to_tensor = transforms.ToTensor()             # [0,1]
   618	        to_pil    = transforms.ToPILImage()
   619	
   620	
   621	    vosr = VOSR(
   622	        u_weight=args.u_weight,
   623	        time_dist=args.time_dist,
   624	        cfg_ratio=args.cfg_ratio,
   625	        cfg_scale=args.cfg_scale,
   626	        interp_type=args.interp_type,
   627	        a=args.a,
   628	        b=args.b,
   629	        accelerator=accelerator,
   630	        t_start=args.t_start,
   631	        t_end=args.t_end,
   632	        args=args
   633	    )
   634	    
   635	
   636	    if args.use_ema:
   637	        ema = copy.deepcopy(model)
   638	        ema = ema.to(accelerator.device)
   639	        requires_grad(ema, False)
   640	        ema.eval()
   641	        accelerator.register_for_checkpointing(ema)
   642	
   643	    model, model_ae, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
   644	        model, model_ae, optimizer, train_dataloader, lr_scheduler
   645	    )
   646	
   647	    
   648	    
   649	    if resume_path:
   650	        global_step = current_step
   651	        if accelerator.is_main_process:
   652	            logger.info(f"Loading state from {resume_path}")
   653	        accelerator.load_state(resume_path)
   654	    elif args.pretrained_ckpt:
   655	        pretrained_path = args.pretrained_ckpt
   656	        if accelerator.is_main_process:
   657	            print(f'=======> Loading pretrained weights from {pretrained_path}')
   658	        
   659	        from safetensors.torch import load_file
   660	
   661	        if pretrained_path.endswith(".safetensors"):
   662	            state_dict = load_file(pretrained_path)
   663	        else:
   664	            state_dict = torch.load(pretrained_path, map_location="cpu")
   665	
   666	        unwrapped_model = accelerator.unwrap_model(model)
   667	        load_model_weights_with_interpolation(accelerator, unwrapped_model, state_dict, model_name="Main Model")
   668	
   669	        if args.use_ema:
   670	            if accelerator.is_main_process:
   671	                print("=======> Re-initializing EMA from loaded model weights")
   672	            ema.load_state_dict(unwrapped_model.state_dict())
   673	
   674	        global_step = 0
   675	        if accelerator.is_main_process:
   676	            print("=======> Optimizer and Scheduler reset. Global step set to 0.")
   677	    else:
   678	        global_step = 0
   679	        
   680	    if accelerator.is_main_process and args.report_to is not None:
   681	        tracker_config = vars(copy.deepcopy(args))
   682	        
   683	        for key, value in tracker_config.items():
   684	            if isinstance(value, list):
   685	                tracker_config[key] = str(value)
   686	
   687	        init_kwargs = {}
   688	        if report_to_wandb(args.report_to):
   689	            wandb_id_file = os.path.join(args.output_dir, "wandb_id.txt")
   690	            wandb_id = None
   691	
   692	            if os.path.exists(wandb_id_file):
   693	                with open(wandb_id_file, 'r') as f:
   694	                    wandb_id = f.read().strip()
   695	                print(f"=======> Resuming WandB run with ID: {wandb_id}")
   696	
   697	            if wandb_id is None or wandb_id == "":
   698	                import uuid
   699	                wandb_id = uuid.uuid4().hex
   700	                os.makedirs(args.output_dir, exist_ok=True)
   701	                with open(wandb_id_file, 'w') as f:
   702	                    f.write(wandb_id)
   703	                print(f"=======> Created new WandB run with ID: {wandb_id}")
   704	
   705	            init_kwargs["wandb"] = {
   706	                "name": f"{args.exp_name}",
   707	                "dir": args.output_dir,
   708	                "id": wandb_id,
   709	                "resume": "allow"
   710	            }
   711	
   712	        accelerator.init_trackers(
   713	            project_name=args.tracker_project_name, 
   714	            config=tracker_config,
   715	            init_kwargs=init_kwargs,
   716	        )
   717	
   718	    # Train!
   719	    total_batch_size = args.train_batch_size 
   720	    if accelerator.is_main_process:
   721	        logger.info("***** Running training *****")
   722	        logger.info(f"  Instantaneous batch size per device = {local_batch_size}")
   723	        logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
   724	        logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
   725	        logger.info(f"  Total optimization steps = {args.max_train_steps}")
   726	        logger.info(f"  Number of processes (GPUs) = {accelerator.num_processes}")
   727	        logger.info(f"  Number of nodes = {accelerator.num_processes // 8 if accelerator.num_processes >= 8 else 1} (assuming 8 GPUs per node)")
   728	        logger.info(f"  Distributed type = {accelerator.distributed_type}")
   729	        logger.info(f"  ⚠️ DDP uses all-reduce for gradient synchronization")
   730	        logger.info(f"  ⚠️ If communication bandwidth is high, communication time can be hidden by computation")
   731	        logger.info(f" EXP = {args.exp_name}")
   732	    # Training variables
   733	    # global_step = 0
   734	    losses = 0.0
   735	    mse_losses = 0.0
   736	
   737	    # initial_global_step = 0
   738	    initial_global_step = global_step 
   739	
   740	    # Training loop
   741	    progress_bar = tqdm(
   742	        range(0, args.max_train_steps),
   743	        initial=initial_global_step,
   744	        desc="Steps",
   745	        # Only show the progress bar once on each machine.
   746	        disable=not accelerator.is_local_main_process,
   747	    )
   748	    progress_bar.set_description("Training")
   749	    epoch = 0
   750	    unwrapped_model_ae = accelerator.unwrap_model(model_ae)
   751	    
   752	    
   753	    unwrapped_venc = accelerator.unwrap_model(venc)
   754	    if args.ae_type == "qwen":
   755	        latents_mean = (
   756	            torch.tensor(unwrapped_model_ae.config.latents_mean)
   757	            .view(1, unwrapped_model_ae.config.z_dim, 1, 1)
   758	            .to(unwrapped_model_ae.device, unwrapped_model_ae.dtype)
   759	        )
   760	        latents_std = 1.0 / torch.tensor(unwrapped_model_ae.config.latents_std).view(1, unwrapped_model_ae.config.z_dim, 1, 1).to(
   760	        latents_std = 1.0 / torch.tensor(unwrapped_model_ae.config.latents_std).view(1, unwrapped_model_ae.config.z_dim, 1, 1).to(
   761	            unwrapped_model_ae.device, unwrapped_model_ae.dtype
   762	        )
   763	
   764	    gc.disable()
   765	    
   766	    while global_step < args.max_train_steps:
   767	        epoch += 1
   768	        
   769	        if epoch > 1:
   770	            gc.collect()
   771	            torch.cuda.empty_cache()
   772	            
   773	        for batch in train_dataloader:
   774	
   775	            hq = batch["hq"].to(accelerator.device, non_blocking=True)
   776	            with torch.no_grad():
   777	                _, lq = degradation.degrade_process(hq, resize_bak=True)
   778	                hq, lq = hq*2-1, lq*2-1
   779	
   780	            with torch.no_grad():
   781	                with accelerator.autocast():
   782	                    raw_image = (0.5*lq + 0.5)*255 
   783	                    raw_image_ = preprocess_raw_image(raw_image, args)
   784	                    features, x_norm = unwrapped_venc.forward_with_features(raw_image_)
   785	                    z = [v for k, v in features.items() if k.startswith('layer_')]
   786	                    z[-1] = x_norm
   787	                    z = [z[i] for i in args.layer_dinov2b_list]
   788	                    
   789	            with accelerator.accumulate(model):
   790	                if global_step >= args.max_train_steps:
   791	                    break
   792	                    
   793	                with torch.no_grad():
   794	                    combined = torch.cat([lq, hq], dim=0)
   795	                    if args.ae_type == 'qwen':
   796	                        combined_latent = (unwrapped_model_ae.encode(combined).latent_dist.sample() - latents_mean) * latents_std
   797	                    elif args.ae_type == 'sd2':
   798	                        combined_latent = unwrapped_model_ae.encode(combined.to(unwrapped_model_ae.dtype)).latent_dist.sample() * unwrapped_model_ae.config.scaling_factor
   799	                    lq, hq = combined_latent.chunk(2, dim=0)
   800	                
   801	                with accelerator.autocast():
   802	                    if args.distill_type == 'shortcut':
   803	                        loss, loss_backward = vosr.loss_fm_distill_shortcut_improved(model, lq, hq, z, model_tea=model_tea)
   804	                    elif args.distill_type == 'rcgm':
   805	                        loss, loss_backward = vosr.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea)
   806	                    else:
   807	                        raise ValueError(f"Invalid distill type: {args.distill_type}")
   808	
   809	                # Backward and optimize
   810	                accelerator.backward(loss_backward)
   811	                
   812	                if accelerator.sync_gradients and args.max_grad_norm > 0:
   813	                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
   814	                
   815	                optimizer.step()
   816	                optimizer.zero_grad(set_to_none=True)
   817	
   818	                if accelerator.sync_gradients:
   819	                    update_ema(ema, accelerator.unwrap_model(model), args.ema_decay)
   820	                    # update_ema(ema, model)
   821	                
   822	            # Checks if the accelerator has performed an optimization step behind the scenes
   823	            if accelerator.sync_gradients:
   824	                lr_scheduler.step()              
   825	                progress_bar.update(1)
   826	                global_step += 1
   827	                if global_step % args.checkpointing_steps == 0 and global_step > 0:
   828	                    accelerator.wait_for_everyone()
   829	                    gc.collect()
   830	                    torch.cuda.empty_cache()
   831	                    ckpt_dir = f"{checkpoint_dir}/checkpoint-{global_step:08d}"
   832	                    
   833	                    accelerator.save_state(ckpt_dir)
   834	                    
   835	                    if accelerator.is_main_process:
   836	                        import threading
   837	                        
   838	                        unwrapped_model = accelerator.unwrap_model(model)
   839	                        model_state_cpu = {k: v.cpu().clone() for k, v in unwrapped_model.state_dict().items()}
   840	                        ema_state_cpu = {k: v.cpu().clone() for k, v in ema.state_dict().items()} if args.use_ema else None
   841	                        
   842	                        def save_clean_weights(model_state, ema_state, save_dir):
   843	                            os.makedirs(save_dir, exist_ok=True)
   844	                            clean_model_dir = f"{save_dir}/clean_weights"
   845	                            os.makedirs(clean_model_dir, exist_ok=True)
   846	                            
   847	                            save_file(model_state, f"{clean_model_dir}/model.safetensors")
   848	                            if ema_state is not None:
   849	                                save_file(ema_state, f"{clean_model_dir}/ema_model.safetensors")
   850	                        
   851	                        save_thread = threading.Thread(
   852	                            target=save_clean_weights, 
   853	                            args=(model_state_cpu, ema_state_cpu, ckpt_dir),
   854	                            daemon=False  # avoid thread killed mid-write on process exit
   855	                        )
   856	                        save_thread.start()
   857	                        
   858	                    accelerator.wait_for_everyone()
   859	                    torch.cuda.empty_cache()
   860	                if global_step % args.inference_steps == 1 and global_step > 0:
   861	                    if accelerator.is_main_process:   
   862	                        model.eval()
   863	                        lq_dir   = Path(args.test_lq_dir)
   864	                        gt_dir   = Path(args.test_gt_dir)
   865	
   866	                        sr_dir   = Path(args.output_dir, "sr", f"{global_step:08d}")
   867	                        sr_dir.mkdir(parents=True, exist_ok=True)
   868	
   869	
   870	                        lpips_sum, musiq_sum, n_img = 0.0, 0.0, 0
   871	
   872	                        with torch.no_grad():
   873	                            for lq_path in sorted(lq_dir.glob("*.png")):
   874	                                name = lq_path.stem
   875	                                gt_path = gt_dir / f"{name}.png"
   876	                                if not gt_path.exists():
   877	                                    continue
   878	
   879	                                # lq_img = Image.open(lq_path).convert("RGB")
   880	                                with Image.open(lq_path) as img:
   881	                                    lq_img = img.convert("RGB")
   882	                                if hasattr(args, 'test_upscale') and args.test_upscale > 1:
   883	                                    w, h = lq_img.size
   884	                                    lq_img = lq_img.resize((w * args.test_upscale, h * args.test_upscale), Image.LANCZOS)
   885	
   886	                                lq = to_tensor(lq_img).unsqueeze(0).to(accelerator.device)  # 0-1
   887	                                lq = lq * 2.0 - 1.0                                                         # -1-1
   888	
   889	
   890	                                with Image.open(gt_path) as img:
   891	                                    rgb_img = img.convert("RGB")
   892	                                    gt_01 = to_tensor(rgb_img).unsqueeze(0).to(accelerator.device)
   893	                                # gt_m11 = gt_01 * 2.0 - 1.0                                                             # -1-1
   894	
   895	                                with accelerator.autocast():
   896	                                    raw_image = (0.5*lq + 0.5)*255 
   897	                                    raw_image_ = preprocess_raw_image(raw_image, args)
   898	                                    features, x_norm = unwrapped_venc.forward_with_features(raw_image_)
   899	                                    z = [v for k, v in features.items() if k.startswith('layer_')]
   900	                                    z[-1] = x_norm
   901	                                    z = [z[i] for i in args.layer_dinov2b_list]
   902	
   903	
   904	                                if args.ae_type == 'qwen':
   905	                                    lq = (unwrapped_model_ae.encode(lq).latent_dist.sample() - latents_mean) * latents_std
   906	                                    sr_m11 = vosr.sample_onestep(ema, lq, n_steps=args.infer_steps, venc_fea=z)
   907	                                    sr_m11 = sr_m11 / latents_std + latents_mean
   908	                                    sr_m11 = unwrapped_model_ae.decode(sr_m11, return_dict=False)[0].clamp(-1, 1)
   909	                                elif args.ae_type == 'sd2':
   910	                                    lq = unwrapped_model_ae.encode(lq).latent_dist.sample() * unwrapped_model_ae.config.scaling_factor
   911	                                    sr_m11 = vosr.sample_onestep(ema, lq, n_steps=args.infer_steps, venc_fea=z)
   912	                                    sr_m11 = sr_m11 / unwrapped_model_ae.config.scaling_factor
   913	                                    sr_m11 = unwrapped_model_ae.decode(sr_m11, return_dict=False)[0].clamp(-1, 1)
   914	                                    
   915	                                sr_01 = (sr_m11 + 1.0) / 2.0
   916	                                sr_01 = sr_01.clamp(0, 1)
   917	                                to_pil(sr_01.squeeze(0).cpu()).save(sr_dir / f"{name}.png")
   918	                                sr_01 = (sr_01 * 255).clamp(0, 255).byte()  # uint8 [0, 255]
   919	                                sr_01 = sr_01.float() / 255.0      # float [0, 1]
   920	                                
   921	                                lpips_sum += iqa_lpips(gt_01, sr_01.clip(0, 1))
   922	                                musiq_sum += iqa_musiq(sr_01.clip(0, 1))
   923	                                n_img += 1
   924	
   925	                        if n_img:
   926	                            lpips_avg = lpips_sum.float().item() / n_img
   927	                            musiq_avg = musiq_sum.float().item() / n_img
   928	
   929	                        logger.info(
   930	                            f"[Eval @ step {global_step}] "
   931	                            f"LPIPS: {lpips_avg:.4f}  "
   932	                            f"MUSIQ: {musiq_avg:.4f}"
   933	                        )
   934	
   935	                        accelerator.log(
   936	                            {
   937	                                "eval/lpips": lpips_avg,
   938	                                "eval/musiq": musiq_avg,
   939	                            },
   940	                            step=global_step
   941	                        )
   942	                        model.train()
   943	                    ###############################################################################
   944	                    # End of added eval block                                                        #
   945	                    ###############################################################################
   946	
   947	            if global_step % 50 == 0:
   948	                logs = {
   949	                    "loss": loss.detach().item(), 
   950	                    "lr": lr_scheduler.get_last_lr()[0], 
   951	                    "v_loss": loss.item()
   952	                }
   953	                progress_bar.set_postfix(**logs)
   954	                
   955	            if accelerator.is_main_process and global_step % 250 == 0:
   956	                logs = {
   957	                    "loss": loss.detach().item(), 
   958	                    "lr": lr_scheduler.get_last_lr()[0], 
   959	                    "v_loss": loss.item()
   960	                }
   961	                accelerator.log(logs, step=global_step)
   962	
   963	    gc.enable()
   964	    gc.collect()
   965	    
   966	    # one_logger_callback_utils.on_train_end()            
   967	    accelerator.wait_for_everyone()
   968	    accelerator.end_training()
   969	    # one_logger_callback_utils.on_app_end() 
   970	
   971	
   972	if __name__ == '__main__':
   973	    import argparse
   974	    parser = argparse.ArgumentParser()
   975	    parser.add_argument('--config', type=str, default='configs/train_yml/vosr_fm_256_tar.yml', help='Path to config file')
   976	    args = parser.parse_args()
   977	    
   978	    main(args.config)

exec
/bin/bash -lc "python - <<'PY'
import accelerate,inspect
from accelerate import Accelerator
print(accelerate.__version__)
print(inspect.signature(Accelerator.prepare_data_loader))
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 1640ms:
/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
  import pynvml  # type: ignore[import]
Traceback (most recent call last):
  File "<stdin>", line 1, in <module>
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/__init__.py", line 16, in <module>
    from .accelerator import Accelerator
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/accelerator.py", line 32, in <module>
    import torch
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/__init__.py", line 2161, in <module>
    from torch import _VF as _VF, functional as functional  # usort: skip
    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/functional.py", line 8, in <module>
    import torch.nn.functional as F
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/nn/__init__.py", line 8, in <module>
    from torch.nn.modules import *  # usort: skip # noqa: F403
    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/nn/modules/__init__.py", line 1, in <module>
    from .module import Module  # usort: skip
    ^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/nn/modules/module.py", line 17, in <module>
    from torch.utils._python_dispatch import is_traceable_wrapper_subclass
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/__init__.py", line 8, in <module>
    from torch.utils import (
    ...<5 lines>...
    )
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/__init__.py", line 1, in <module>
    from torch.utils.data.dataloader import (
    ...<5 lines>...
    )
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/dataloader.py", line 24, in <module>
    import torch.utils.data.graph_settings
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/graph_settings.py", line 8, in <module>
    from torch.utils.data.datapipes.iter.sharding import (
    ...<2 lines>...
    )
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/__init__.py", line 1, in <module>
    from torch.utils.data.datapipes import dataframe as dataframe, iter as iter, map as map
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/dataframe/__init__.py", line 1, in <module>
    from torch.utils.data.datapipes.dataframe.dataframes import (
    ...<2 lines>...
    )
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/dataframe/dataframes.py", line 4, in <module>
    from torch.utils.data.datapipes._decorator import functional_datapipe
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/_decorator.py", line 7, in <module>
    from torch.utils.data.datapipes.datapipe import IterDataPipe, MapDataPipe
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/datapipe.py", line 17, in <module>
    dill = import_dill()
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/_import_utils.py", line 31, in import_dill
    import dill
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/dill/__init__.py", line 33, in <module>
    from .session import (
    ...<2 lines>...
    )
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/dill/session.py", line 25, in <module>
    TEMPDIR = pathlib.PurePath(tempfile.gettempdir())
                               ~~~~~~~~~~~~~~~~~~~^^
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
/bin/bash -lc "rg -n \"use_stateful_dataloader|StatefulDataLoader|dataloader.*state|save_state\" /home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate | head -100
sed -n '1,80p' /home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/__init__.py
rg -n \"__version__\" /home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate | head" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/accelerator.py:666:    def use_stateful_dataloader(self):
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/accelerator.py:667:        if hasattr(self.dataloader_config, "use_stateful_dataloader"):
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/accelerator.py:668:            return self.dataloader_config.use_stateful_dataloader
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/accelerator.py:1092:        if self.gradient_state.sync_with_dataloader and self.gradient_state.end_of_dataloader:
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/accelerator.py:2236:            use_stateful_dataloader=self.use_stateful_dataloader,
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/accelerator.py:3044:    def register_save_state_pre_hook(self, hook: Callable[..., None]) -> hooks.RemovableHandle:
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/accelerator.py:3046:        Registers a pre hook to be run before `save_checkpoint` is called in [`Accelerator.save_state`].
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/accelerator.py:3050:                A function to be called in [`Accelerator.save_state`] before `save_checkpoint`.
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/accelerator.py:3076:    def save_state(self, output_dir: str = None, safe_serialization: bool = True, **save_model_func_kwargs):
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/accelerator.py:3111:        >>> accelerator.save_state(output_dir="my_checkpoint")
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/accelerator.py:3228:        Should only be used in conjunction with [`Accelerator.register_save_state_pre_hook`]. Can be useful to load
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/accelerator.py:3248:        Should only be used in conjunction with [`Accelerator.save_state`]. If a file is not registered for
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/accelerator.py:3512:        Makes note of `objects` and will save or load them in during `save_state` or `load_state`.
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/accelerator.py:3532:        >>> accelerator.save_state("checkpoint.pt")
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/test_utils/testing.py:522:        is_torchdata_stateful_dataloader_available(), "test requires torchdata.stateful_dataloader"
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/checkpointing.py:89:            A list of dataloader instances to save their sampler states
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/checkpointing.py:135:        if getattr(dataloader, "use_stateful_dataloader", False):
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/checkpointing.py:136:            dataloader_state_dict_name = "dl_state_dict.bin" if i == 0 else f"dl_state_dict_{i}.bin"
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/checkpointing.py:137:            output_dataloader_state_dict_file = output_dir.joinpath(dataloader_state_dict_name)
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/checkpointing.py:138:            state_dict = dataloader.state_dict()
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/checkpointing.py:139:            torch.save(state_dict, output_dataloader_state_dict_file)
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/checkpointing.py:261:        if getattr(dataloader, "use_stateful_dataloader", False):
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/checkpointing.py:262:            dataloader_state_dict_name = "dl_state_dict.bin" if i == 0 else f"dl_state_dict_{i}.bin"
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/checkpointing.py:263:            input_dataloader_state_dict_file = input_dir.joinpath(dataloader_state_dict_name)
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/checkpointing.py:264:            if input_dataloader_state_dict_file.exists():
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/checkpointing.py:265:                state_dict = load(input_dataloader_state_dict_file)
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/checkpointing.py:266:                dataloader.load_state_dict(state_dict)
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/checkpointing.py:267:    logger.info("All dataloader sampler states loaded successfully")
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:413:    def __init__(self, dataset, use_stateful_dataloader=False, batch_sampler=None, **kwargs):
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:414:        self.use_stateful_dataloader = use_stateful_dataloader
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:416:            from torchdata.stateful_dataloader import StatefulDataLoader
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:418:        if use_stateful_dataloader and not is_torchdata_stateful_dataloader_available():
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:420:                "StatefulDataLoader is not available. Please install torchdata version 0.8.0 or higher to use it."
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:422:        if use_stateful_dataloader:
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:430:            self.base_dataloader = StatefulDataLoader(dataset, batch_sampler=batch_sampler, **kwargs)
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:434:        if hasattr(self.base_dataloader, "state_dict"):
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:435:            self.dl_state_dict = self.base_dataloader.state_dict()
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:448:        self.base_dataloader.load_state_dict(state_dict)
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:491:        if hasattr(self.base_dataloader, "state_dict"):
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:492:            self.dl_state_dict = self.base_dataloader.state_dict()
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:520:        use_stateful_dataloader (`bool`, *optional*, defaults to `False`):
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:521:            Whether to have this class adapt `StatefulDataLoader` from `torchdata` instead of the regular `DataLoader`.
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:541:        use_stateful_dataloader=False,
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:547:        super().__init__(dataset, use_stateful_dataloader=use_stateful_dataloader, **kwargs)
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:711:        use_stateful_dataloader (`bool`, *optional*, defaults to `False`):
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:712:            Whether to have this class adapt `StatefulDataLoader` from `torchdata` instead of the regular `DataLoader`.
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:728:        use_stateful_dataloader=False,
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:741:        super().__init__(dataset, use_stateful_dataloader=use_stateful_dataloader, **kwargs)
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:1002:    use_stateful_dataloader: bool = False,
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:1067:        use_stateful_dataloader (`bool`, *optional*, defaults to `False`):
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:1069:            "[torchdata.StatefulDataLoader](https://github.com/pytorch/data/tree/main/torchdata/stateful_dataloader).
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:1070:            This requires `torchdata` version 0.8.0 or higher that supports StatefulDataLoader to be installed."
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:1169:    if isinstance(dataloader.sampler, RandomSampler) and state.distributed_type == DistributedType.XLA:
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:1238:            use_stateful_dataloader=use_stateful_dataloader,
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:1252:            use_stateful_dataloader=use_stateful_dataloader,
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:1264:            use_stateful_dataloader=use_stateful_dataloader,
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:1278:    Should not be used if the original dataloader is a `StatefulDataLoader`.
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:1301:    `skip_first_batches`/`torchdata.StatefulDataLoader` instead of this class.
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:1312:    def __init__(self, dataset, skip_batches=0, use_stateful_dataloader=False, **kwargs):
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:1313:        super().__init__(dataset, use_stateful_dataloader=use_stateful_dataloader, **kwargs)
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/data_loader.py:1341:    the original dataloader is a `StatefulDataLoader`.
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/utils/dataclasses.py:792:        use_stateful_dataloader (`bool`, defaults to `False`):
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/utils/dataclasses.py:794:            [torchdata.StatefulDataLoader](https://github.com/pytorch/data/tree/main/torchdata/stateful_dataloader).
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/utils/dataclasses.py:795:            This requires `torchdata` version 0.8.0 or higher that supports StatefulDataLoader to be installed.
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/utils/dataclasses.py:847:    use_stateful_dataloader: bool = field(
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/utils/dataclasses.py:851:            "[torchdata.StatefulDataLoader](https://github.com/pytorch/data/tree/main/torchdata/stateful_dataloader). This requires `torchdata` version 0.8.0 or higher that supports StatefulDataLoader to be installed."
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/utils/fsdp_utils.py:108:            dist_cp.save_state_dict(
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/utils/fsdp_utils.py:200:            dist_cp.save_state_dict(
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/test_utils/scripts/test_distributed_data_loop.py:281:    Tests that a stateful dataloader can be iterated over, saved after a few batches using `load_state_dict`, and then
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/test_utils/scripts/test_distributed_data_loop.py:288:        accelerator.dataloader_config = DataLoaderConfiguration(use_stateful_dataloader=True)
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/test_utils/scripts/test_distributed_data_loop.py:316:def test_stateful_dataloader_save_state(accelerator):
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/test_utils/scripts/test_distributed_data_loop.py:318:    Tests that a stateful dataloader can be iterated over, saved after a few batches using `Accelerator.save_state`,
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/test_utils/scripts/test_distributed_data_loop.py:326:            accelerator.dataloader_config = DataLoaderConfiguration(use_stateful_dataloader=True)
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/test_utils/scripts/test_distributed_data_loop.py:337:                    accelerator.save_state(tmpdir)
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/test_utils/scripts/test_distributed_data_loop.py:405:    test_stateful_dataloader_save_state(accelerator)
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/test_utils/scripts/external_deps/test_checkpointing.py:213:        accelerator.save_state(output_dir)
# Copyright 2020 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
__version__ = "1.5.2"

from .accelerator import Accelerator
from .big_modeling import (
    cpu_offload,
    cpu_offload_with_hook,
    disk_offload,
    dispatch_model,
    init_empty_weights,
    init_on_device,
    load_checkpoint_and_dispatch,
)
from .data_loader import skip_first_batches
from .inference import prepare_pippy
from .launchers import debug_launcher, notebook_launcher
from .state import PartialState
from .utils import (
    AutocastKwargs,
    DataLoaderConfiguration,
    DDPCommunicationHookType,
    DeepSpeedPlugin,
    DistributedDataParallelKwargs,
    DistributedType,
    FullyShardedDataParallelPlugin,
    GradScalerKwargs,
    InitProcessGroupKwargs,
    ProfileKwargs,
    find_executable_batch_size,
    infer_auto_device_map,
    is_rich_available,
    load_checkpoint_in_model,
    synchronize_rng_states,
)


if is_rich_available():
    from .utils import rich
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/utils/memory.py:185:    elif version.parse(torch.__version__).release >= version.parse("2.6").release:
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/commands/env.py:26:from accelerate import __version__ as version
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/commands/env.py:48:    pt_version = torch.__version__
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/commands/env.py:75:        "Numpy version": np.__version__,
/home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/__init__.py:14:__version__ = "1.5.2"

exec
/bin/bash -lc "rg -n \"lpips-vgg|LPIPS|lpips\" /home/cvlab20/anaconda3/lib/python3.13/site-packages/pyiqa -g '*.py' | head -80
rg -n \"lpips-vgg\" /home/cvlab20/anaconda3/lib/python3.13/site-packages/pyiqa -g '*.yml' -g '*.yaml' -g '*.json' | head -30" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
rg: /home/cvlab20/anaconda3/lib/python3.13/site-packages/pyiqa: IO error for operation on /home/cvlab20/anaconda3/lib/python3.13/site-packages/pyiqa: No such file or directory (os error 2)
rg: /home/cvlab20/anaconda3/lib/python3.13/site-packages/pyiqa: IO error for operation on /home/cvlab20/anaconda3/lib/python3.13/site-packages/pyiqa: No such file or directory (os error 2)

exec
/bin/bash -lc "diff -u configs/train_yml/one_step/VOSR_0.5B.yml configs/looped/B_c1.yml | sed -n '1,260p'

ls -lh preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors preset/ckpts/sd21_lwdecoder.pth 2>&1

du -sh preset/ckpts/stable-diffusion-2-1-base 2>/dev/null || true" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 58ms:
--- configs/train_yml/one_step/VOSR_0.5B.yml	2026-12-11 18:16:37.392668935 +0900
+++ configs/looped/B_c1.yml	2026-12-11 18:43:17.259732740 +0900
@@ -1,4 +1,7 @@
-train_dataset_config: configs/train_txt/train_dataset_txt.txt
+# Looped VOSR pilot, run B_c1: fine-tune VOSR_0.5B_os, loss set B, single-pass control.
+# Generated from configs/train_yml/one_step/VOSR_0.5B.yml; only the keys below the marker and the
+# dataset/steps/ckpt/ema/output keys differ.
+train_dataset_config: configs/looped/satext_train_dataset.txt
 suffix: ''
 
 test_lq_dir: preset/datasets/RealSR/test_LR
@@ -7,9 +10,9 @@
 
 infer_steps: 1
 resolution: 512
-train_batch_size: 32
+train_batch_size: 32   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 8/card, accumulation 1. One card: --set train_batch_size=8 gradient_accumulation_steps=4
 gradient_accumulation_steps: 1
-dataloader_num_workers: 16
+dataloader_num_workers: 8
 
 # Model configuration
 
@@ -35,8 +38,8 @@
 
 # Training configuration
 learning_rate: 2.0e-5
-max_train_steps: 100001
-checkpointing_steps: 5000
+max_train_steps: 5000
+checkpointing_steps: 2500
 inference_steps: 5000
 adam_beta1: 0.9
 adam_beta2: 0.95
@@ -51,7 +54,7 @@
 mixed_precision: bf16
 tracker_project_name: vosr
 seed: 42
-ema_decay: 0.9999
+ema_decay: 0.999
 
 time_dist: ['uniform', 0, 1.0]
 
@@ -89,16 +92,25 @@
 t_start: 0
 t_end: 1
 resume_ckpt: ~
-pretrained_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
+pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
 distill_type: rcgm # shortcut, rcgm
 
 # logging
 logging_dir: logs
-output_dir: exp_vosr/
+output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/B_c1
 report_to: none
 
 
 
 
-dataset_type: 'webdataset' # txt, webdataset
+dataset_type: txt
 shuffle_buffer: 2000
+
+# ---- Looped VOSR keys ----
+loss_set: B
+loop: false
+loop_max_depth: 4
+lambda_recon: 0.5
+inloop_eval: false
+step_log: step_log.jsonl
+save_full_state: true
-rw-rw-r-- 1 cvlab20 cvlab20 1.9G Dec 11 18:23 preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
-rw-rw-r-- 1 cvlab20 cvlab20 1.9G Dec 11 18:23 preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
-rw-rw-r-- 1 cvlab20 cvlab20  50M Dec 11 18:21 preset/ckpts/sd21_lwdecoder.pth
958M	preset/ckpts/stable-diffusion-2-1-base

exec
/bin/bash -lc "python - <<'PY'
from safetensors import safe_open
for p in ['preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors','preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors']:
 with safe_open(p,framework='pt',device='cpu') as f:
  ks=list(f.keys()); print(p,len(ks),ks[:8],ks[-8:])
PY
python - <<'PY'
import ast
for p in ['models/lightningdit.py','vosr.py','train_vosr_distill.py','tests/test_looped.py','tests/gpu_zero_fuse_equiv.py','tools/make_satext_list.py']:
 ast.parse(open(p).read(),filename=p); print('AST OK',p)
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 746ms:
/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
  import pynvml  # type: ignore[import]
Traceback (most recent call last):
  File "<stdin>", line 3, in <module>
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/__init__.py", line 2161, in <module>
    from torch import _VF as _VF, functional as functional  # usort: skip
    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/functional.py", line 8, in <module>
    import torch.nn.functional as F
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/nn/__init__.py", line 8, in <module>
    from torch.nn.modules import *  # usort: skip # noqa: F403
    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/nn/modules/__init__.py", line 1, in <module>
    from .module import Module  # usort: skip
    ^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/nn/modules/module.py", line 17, in <module>
    from torch.utils._python_dispatch import is_traceable_wrapper_subclass
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/__init__.py", line 8, in <module>
    from torch.utils import (
    ...<5 lines>...
    )
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/__init__.py", line 1, in <module>
    from torch.utils.data.dataloader import (
    ...<5 lines>...
    )
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/dataloader.py", line 24, in <module>
    import torch.utils.data.graph_settings
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/graph_settings.py", line 8, in <module>
    from torch.utils.data.datapipes.iter.sharding import (
    ...<2 lines>...
    )
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/__init__.py", line 1, in <module>
    from torch.utils.data.datapipes import dataframe as dataframe, iter as iter, map as map
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/dataframe/__init__.py", line 1, in <module>
    from torch.utils.data.datapipes.dataframe.dataframes import (
    ...<2 lines>...
    )
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/dataframe/dataframes.py", line 4, in <module>
    from torch.utils.data.datapipes._decorator import functional_datapipe
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/_decorator.py", line 7, in <module>
    from torch.utils.data.datapipes.datapipe import IterDataPipe, MapDataPipe
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/datapipe.py", line 17, in <module>
    dill = import_dill()
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/_import_utils.py", line 31, in import_dill
    import dill
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/dill/__init__.py", line 33, in <module>
    from .session import (
    ...<2 lines>...
    )
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/dill/session.py", line 25, in <module>
    TEMPDIR = pathlib.PurePath(tempfile.gettempdir())
                               ~~~~~~~~~~~~~~~~~~~^^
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
AST OK models/lightningdit.py
AST OK vosr.py
AST OK train_vosr_distill.py
AST OK tests/test_looped.py
AST OK tests/gpu_zero_fuse_equiv.py
AST OK tools/make_satext_list.py

exec
/bin/bash -lc "rg -n \"def degrade_process|return\" dataloaders/realesrgan_gpu.py | head -60
nl -ba dataloaders/realesrgan_gpu.py | sed -n '330,520p'
rg -n \"class Metric|as_loss|lpips-vgg\" /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa -g '*.py' -g '*.yml' | head -80" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 141ms:
37:        return dumper.represent_dict(data.items())
40:        return OrderedDict(loader.construct_pairs(node))
44:    return Loader, Dumper
51:    return opt
110:        return img
114:        # img_gt, status = augment(img_gt, hflip=True, rotation=False, return_status=True)
131:        return img_gt
192:        return kernel, kernel2, sinc_kernel
195:    def degrade_process(self, img_gt, resize_bak=False):
380:        return img_gt, img_lq
   330	            # We also need to resize images to desired sizes. We group [resize back + sinc filter] together
   331	            # as one operation.
   332	            # We consider two orders:
   333	            #   1. [resize back + sinc filter] + JPEG compression
   334	            #   2. JPEG compression + [resize back + sinc filter]
   335	            # Empirically, we find other combinations (sinc + JPEG + Resize) will introduce twisted lines.
   336	            if sinc_kernel.dim() == 2:
   337	                sinc_kernel = sinc_kernel.unsqueeze(0).unsqueeze(0).repeat(batch_size, 1, 1, 1)
   338	            elif sinc_kernel.dim() == 3:
   339	                sinc_kernel = sinc_kernel.unsqueeze(0).repeat(batch_size, 1, 1, 1)
   340	            elif sinc_kernel.dim() == 4 and sinc_kernel.size(0) == 1:
   341	                sinc_kernel = sinc_kernel.repeat(batch_size, 1, 1, 1)
   342	            if np.random.uniform() < 0.5:
   343	                # resize back + the final sinc filter
   344	                mode = random.choice(['area', 'bilinear', 'bicubic'])
   345	                out = F.interpolate(out, size=(ori_h // scale_final, ori_w // scale_final), mode=mode)
   346	                out = filter2D(out.contiguous(), sinc_kernel)
   347	                # JPEG compression
   348	                jpeg_p = out.new_zeros(out.size(0)).uniform_(*self.opt['jpeg_range2'])
   349	                out = torch.clamp(out, 0, 1)
   350	                out = self.jpeger(out, quality=jpeg_p)
   351	            else:
   352	                # JPEG compression
   353	                jpeg_p = out.new_zeros(out.size(0)).uniform_(*self.opt['jpeg_range2'])
   354	                out = torch.clamp(out, 0, 1)
   355	                out = self.jpeger(out, quality=jpeg_p)
   356	                # resize back + the final sinc filter
   357	                mode = random.choice(['area', 'bilinear', 'bicubic'])
   358	                out = F.interpolate(out, size=(ori_h // scale_final, ori_w // scale_final), mode=mode)
   359	                out = filter2D(out.contiguous(), sinc_kernel)
   360	
   361	        if np.random.uniform() < self.opt['gray_prob']:
   362	            out = rgb_to_grayscale(out, num_output_channels=3)
   363	
   364	        if np.random.uniform() < self.opt['color_jitter_prob']:
   365	            brightness = self.opt.get('brightness', (0.5, 1.5))
   366	            contrast = self.opt.get('contrast', (0.5, 1.5))
   367	            saturation = self.opt.get('saturation', (0, 1.5))
   368	            hue = self.opt.get('hue', (-0.1, 0.1))
   369	            out = self.color_jitter_pt(out, brightness, contrast, saturation, hue)
   370	
   371	        if resize_bak:
   372	            if random.random() > self.second_order_prob and random.random() > self.first_order_prob:
   373	                mode = random.choice(['bicubic'])
   374	            else:
   375	                mode = random.choice(['area', 'bilinear', 'bicubic'])
   376	            out = F.interpolate(out, size=(ori_h, ori_w), mode=mode)
   377	        # clamp and round
   378	        img_lq = torch.clamp((out * 255.0).round(), 0, 255) / 255.
   379	
   380	        return img_gt, img_lq
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/default_model_configs.py:25:    'lpips-vgg': {
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/default_model_configs.py:43:    'stlpips-vgg': {
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/api_helpers.py:9:def create_metric(metric_name, as_loss=False, device=None, **kwargs):
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/api_helpers.py:11:    metric = InferenceModel(metric_name, as_loss=as_loss, device=device, **kwargs)
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/models/inference_model.py:18:            as_loss=False,
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/models/inference_model.py:42:        self.as_loss = as_loss
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/models/inference_model.py:65:        with torch.set_grad_enabled(self.as_loss):
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/models/inference_model.py:84:        if self.as_loss:

exec
/bin/bash -lc "nl -ba /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/default_model_configs.py | sed -n '1,55p'
nl -ba /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/models/inference_model.py | sed -n '1,115p'
nl -ba /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/models/archs/lpips_arch.py | sed -n '120,260p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 11ms:
     1	from collections import OrderedDict
     2	
     3	DEFAULT_CONFIGS = OrderedDict({
     4	    'ahiq': {
     5	        'metric_opts': {
     6	            'type': 'AHIQ',
     7	        },
     8	        'metric_mode': 'FR',
     9	    },
    10	    'ckdn': {
    11	        'metric_opts': {
    12	            'type': 'CKDN',
    13	        },
    14	        'metric_mode': 'FR',
    15	    },
    16	    'lpips': {
    17	        'metric_opts': {
    18	            'type': 'LPIPS',
    19	            'net': 'alex',
    20	            'version': '0.1',
    21	        },
    22	        'metric_mode': 'FR',
    23	        'lower_better': True,
    24	    },
    25	    'lpips-vgg': {
    26	        'metric_opts': {
    27	            'type': 'LPIPS',
    28	            'net': 'vgg',
    29	            'version': '0.1',
    30	        },
    31	        'metric_mode': 'FR',
    32	        'lower_better': True,
    33	    },
    34	    'stlpips': {
    35	        'metric_opts': {
    36	            'type': 'STLPIPS',
    37	            'net': 'alex',
    38	            'variant': 'shift_tolerant',
    39	        },
    40	        'metric_mode': 'FR',
    41	        'lower_better': True,
    42	    },
    43	    'stlpips-vgg': {
    44	        'metric_opts': {
    45	            'type': 'STLPIPS',
    46	            'net': 'vgg',
    47	            'variant': 'shift_tolerant',
    48	        },
    49	        'metric_mode': 'FR',
    50	        'lower_better': True,
    51	    },
    52	    'dists': {
    53	        'metric_opts': {
    54	            'type': 'DISTS',
    55	        },
     1	import torch
     2	
     3	from collections import OrderedDict
     4	from pyiqa.default_model_configs import DEFAULT_CONFIGS
     5	from pyiqa.utils.registry import ARCH_REGISTRY
     6	from pyiqa.utils.img_util import imread2tensor
     7	from pyiqa.utils import set_random_seed
     8	
     9	from pyiqa.losses.loss_util import weight_reduce_loss
    10	
    11	
    12	class InferenceModel(torch.nn.Module):
    13	    """Common interface for quality inference of images with default setting of each metric."""
    14	
    15	    def __init__(
    16	            self,
    17	            metric_name,
    18	            as_loss=False,
    19	            loss_weight=None,
    20	            loss_reduction='mean',
    21	            device=None,
    22	            seed=123,
    23	            **kwargs  # Other metric options
    24	    ):
    25	        super(InferenceModel, self).__init__()
    26	
    27	        self.metric_name = metric_name
    28	
    29	        # ============ set metric properties ===========
    30	        self.lower_better = DEFAULT_CONFIGS[metric_name].get('lower_better', False)
    31	        self.metric_mode = DEFAULT_CONFIGS[metric_name].get('metric_mode', None)
    32	        if self.metric_mode is None:
    33	            self.metric_mode = kwargs.pop('metric_mode')
    34	        elif 'metric_mode' in kwargs:
    35	            kwargs.pop('metric_mode')
    36	
    37	        if device is None:
    38	            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    39	        else:
    40	            self.device = device
    41	
    42	        self.as_loss = as_loss
    43	        self.loss_weight = loss_weight
    44	        self.loss_reduction = loss_reduction
    45	
    46	        # =========== define metric model ===============
    47	        net_opts = OrderedDict()
    48	        # load default setting first
    49	        if metric_name in DEFAULT_CONFIGS.keys():
    50	            default_opt = DEFAULT_CONFIGS[metric_name]['metric_opts']
    51	            net_opts.update(default_opt)
    52	        # then update with custom setting
    53	        net_opts.update(kwargs)
    54	        network_type = net_opts.pop('type')
    55	        self.net = ARCH_REGISTRY.get(network_type)(**net_opts)
    56	        self.net = self.net.to(self.device)
    57	        self.net.eval()
    58	        set_random_seed(seed)
    59	
    60	        self.dummy_param = torch.nn.Parameter(torch.empty(0)).to(self.device)
    61	    
    62	    def forward(self, target, ref=None, **kwargs):
    63	        device = self.dummy_param.device
    64	
    65	        with torch.set_grad_enabled(self.as_loss):
    66	
    67	            if 'fid' in self.metric_name:
    68	                output = self.net(target, ref, device=device, **kwargs)
    69	            else:
    70	                if not torch.is_tensor(target):
    71	                    target = imread2tensor(target, rgb=True)
    72	                    target = target.unsqueeze(0)
    73	                    if self.metric_mode == 'FR':
    74	                        assert ref is not None, 'Please specify reference image for Full Reference metric'
    75	                        ref = imread2tensor(ref, rgb=True)
    76	                        ref = ref.unsqueeze(0)
    77	
    78	                if self.metric_mode == 'FR':
    79	                    assert ref is not None, 'Please specify reference image for Full Reference metric'
    80	                    output = self.net(target.to(device), ref.to(device), **kwargs)
    81	                elif self.metric_mode == 'NR':
    82	                    output = self.net(target.to(device), **kwargs)
    83	
    84	        if self.as_loss:
    85	            if isinstance(output, tuple):
    86	                output = output[0]
    87	            return weight_reduce_loss(output, self.loss_weight, self.loss_reduction)
    88	        else:
    89	            return output
nl: /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/models/archs/lpips_arch.py: No such file or directory

exec
/bin/bash -lc "find /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa -iname '*lpips*' -print
rg -n \"class LPIPS|ScalingLayer|normalize\" /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa | head -100
rg -n \"def set_random_seed\" /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa -g '*.py'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 45ms:
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/__pycache__/lpips_arch.cpython-310.pyc
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/__pycache__/stlpips_arch.cpython-310.pyc
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/stlpips_arch.py
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/clip_model.py:559:        # normalized features
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/nlpd_arch.py:4:  title={Perceptual image quality assessment using a normalized Laplacian pyramid},
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/nlpd_arch.py:48:        "Perceptual image quality assessment using a normalized Laplacian pyramid."
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/vsi_arch.py:179:    normalized = (x_lab - min_x) / (max_x - min_x + eps)
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/vsi_arch.py:181:    norm = normalized[:, 1:].pow(2).sum(dim=1, keepdim=True)
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/arch_util.py:96:    x = T.functional.normalize(x, OPENAI_CLIP_MEAN, OPENAI_CLIP_STD)
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/liqe_arch.py:116:        # normalized features
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py:387:        # normalize inputs to [-1, 1] as the official code
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/iqt_arch.py:579:            torch.Tensor: The normalized input tensor.
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:51:                 activation="relu", normalize_before=False,
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:56:                                                dropout, activation, normalize_before)
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:57:        encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:110:                 activation="relu", normalize_before=False):
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:124:        self.normalize_before = normalize_before
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:162:        if self.normalize_before:
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:173:    def __init__(self, num_pos_feats=64, temperature=10000, normalize=False, scale=None):
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:177:        self.normalize = normalize
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:178:        if scale is not None and normalize is False:
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:179:            raise ValueError("normalize should be True if scale is passed")
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:193:        if self.normalize:
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:274:        normalize = True
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:277:                                       dim_feedforward=dim_feedforwardt, normalize_before=normalize, dropout=ddropout)
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:279:        self.position_embedding = PositionEmbeddingSine(dim_modelt // 2, normalize=True)
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:338:        layer1_t = self.avg8(self.drop2d(self.L2pooling_l1(F.normalize(layer1, dim=1, p=2))))
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:339:        layer2_t = self.avg4(self.drop2d(self.L2pooling_l2(F.normalize(layer2, dim=1, p=2))))
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:340:        layer3_t = self.avg2(self.drop2d(self.L2pooling_l3(F.normalize(layer3, dim=1, p=2))))
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:341:        layer4_t = self.drop2d(self.L2pooling_l4(F.normalize(layer4, dim=1, p=2)))
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:352:        flayer1_t = self.avg8(self.L2pooling_l1(F.normalize(flayer1, dim=1, p=2)))
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:353:        flayer2_t = self.avg4(self.L2pooling_l2(F.normalize(flayer2, dim=1, p=2)))
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:354:        flayer3_t = self.avg2(self.L2pooling_l3(F.normalize(flayer3, dim=1, p=2)))
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/tres_arch.py:355:        flayer4_t = self.L2pooling_l4(F.normalize(flayer4, dim=1, p=2))
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/fid_arch.py:221:        normalize_input = False
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/fid_arch.py:223:        normalize_input = True
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/fid_arch.py:228:            feat = model(batch.to(device), False, normalize_input)
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/nrqm_arch.py:176:def norm_sender_normalized(pyr, num_scale=2, num_bands=6, blksz=3, eps=1e-12):
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/nrqm_arch.py:253:    subbands = norm_sender_normalized(lp_bands)
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/stlpips_arch.py:42:def normalize_tensor(in_feat, eps=1e-10):
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/stlpips_arch.py:83:        self.scaling_layer = ScalingLayer()
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/stlpips_arch.py:121:    def forward(self, in0, in1, retPerLayer=False, normalize=True):
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/stlpips_arch.py:128:            normalize (Boolean): Whether to normalize image data range
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/stlpips_arch.py:136:        if (normalize):  # turn on this flag if input is [0,1] so it can be adjusted to [-1, +1]
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/stlpips_arch.py:145:            feats0[kk], feats1[kk] = normalize_tensor(outs0[kk]), normalize_tensor(
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/stlpips_arch.py:183:class ScalingLayer(nn.Module):
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/stlpips_arch.py:185:        super(ScalingLayer, self).__init__()
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py:42:def normalize_tensor(in_feat, eps=1e-10):
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py:48:class LPIPS(nn.Module):
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py:94:        self.scaling_layer = ScalingLayer()
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py:130:    def forward(self, in1, in0, retPerLayer=False, normalize=True):
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py:137:            normalize (Boolean): Whether to normalize image data range
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py:144:        if normalize:  # turn on this flag if input is [0,1] so it can be adjusted to [-1, +1]
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py:155:            feats0[kk], feats1[kk] = normalize_tensor(outs0[kk]), normalize_tensor(outs1[kk])
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py:179:class ScalingLayer(nn.Module):
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py:182:        super(ScalingLayer, self).__init__()
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/laion_aes_arch.py:80:            img = T.functional.normalize(x, OPENAI_CLIP_MEAN, OPENAI_CLIP_STD)
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/laion_aes_arch.py:84:        img_emb = nn.functional.normalize(img_emb.float(), p=2, dim=-1)
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/ahiq_arch.py:242:            torch.Tensor: The normalized tensor.
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/func_util.py:86:def normalize_img_with_guass(
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/func_util.py:97:    img_normalized = (img - mu) / (sigma + C)
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/func_util.py:98:    return img_normalized
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/func_util.py:103:    r"""Utility function that returns a normalized 3x3 Scharr kernel in X direction
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/topiq_arch.py:60:                 activation="gelu", normalize_before=False):
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/topiq_arch.py:74:        self.normalize_before = normalize_before
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/topiq_arch.py:89:                 activation="gelu", normalize_before=False):
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/topiq_arch.py:106:        self.normalize_before = normalize_before
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/topiq_arch.py:249:        tmp_layer = TransformerEncoderLayer(inter_dim, nhead=num_heads, dim_feedforward=dim_feedforward, normalize_before=True, dropout=dprate, activation=activation)
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/topiq_arch.py:279:        tmp_layer = TransformerDecoderLayer(inter_dim, nhead=num_heads, dim_feedforward=dim_feedforward, normalize_before=True, dropout=dprate, activation=activation)
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/topiq_arch.py:284:        self.attn_pool = TransformerEncoderLayer(inter_dim, nhead=num_heads, dim_feedforward=dim_feedforward, normalize_before=True, dropout=dprate, activation=activation)
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/base_iqa_dataset.py:32:        self.mos_normalize(opt)
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/base_iqa_dataset.py:54:    def mos_normalize(self, opt):
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/base_iqa_dataset.py:57:        mos_normalize = opt.get('mos_normalize', False)
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/base_iqa_dataset.py:59:        if mos_normalize:
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/base_iqa_dataset.py:60:            assert mos_range is not None and mos_lower_better is not None, 'mos_range and mos_lower_better should be provided when mos_normalize is True'
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/base_iqa_dataset.py:62:            def normalize(mos_label):
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/base_iqa_dataset.py:70:                item[1] = normalize(float(item[1]))
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/base_iqa_dataset.py:71:            self.logger.info(f'mos_label is normalized from {mos_range}, lower_better[{mos_lower_better}] to [0, 1], lower_better[False(higher better)].')
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/general_fr_dataset.py:39:    def mos_normalize(self, opt):
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/general_fr_dataset.py:42:        mos_normalize = opt.get('mos_normalize', False)
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/general_fr_dataset.py:44:        if mos_normalize:
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/general_fr_dataset.py:45:            assert mos_range is not None and mos_lower_better is not None, 'mos_range and mos_lower_better should be provided when mos_normalize is True'
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/general_fr_dataset.py:47:            def normalize(mos_label):
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/general_fr_dataset.py:53:            self.paths_mos = [item[:2] + [normalize(item[2])] for item in self.paths_mos]
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/data/general_fr_dataset.py:54:            self.logger.info(f'mos_label is normalized from {mos_range}, lower_better[{mos_lower_better}] to [0, 1], higher better.')
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/utils/img_util.py:71:    After clamping to [min, max], values will be normalized to [0, 1].
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/utils/img_util.py:101:            img_np = make_grid(_tensor, nrow=int(math.sqrt(_tensor.size(0))), normalize=False).numpy()
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/inception.py:35:                 normalize_input=True,
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/inception.py:52:        - normalize_input : bool
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/inception.py:70:        self.normalize_input = normalize_input
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/inception.py:129:    def forward(self, inp, resize_input=False, normalize_input=False):
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/inception.py:150:        if normalize_input:
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/dbcnn_arch.py:176:        X = torch.nn.functional.normalize(X)
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/niqe_arch.py:24:from .func_util import estimate_aggd_param, normalize_img_with_guass, diff_round
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/niqe_arch.py:121:        img_normalized = normalize_img_with_guass(img, padding='replicate')
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/niqe_arch.py:123:        distparam.append(blockproc(img_normalized, [block_size_h // scale, block_size_w // scale], fun=compute_feature))
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/niqe_arch.py:232:    normalizedWidth = 524
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/niqe_arch.py:248:        img = imresize(img, sizes=(normalizedWidth, normalizedWidth))
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/niqe_arch.py:267:        struct_dis = normalize_img_with_guass(O_img[:, [2]], kernel_size=5, sigma=5. / 6, padding='replicate')
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/losses/iqa_losses.py:54:        loss = F.normalize(vx, p=2, dim=0) * F.normalize(vy, p=2, dim=0)
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/losses/iqa_losses.py:55:        loss = (1 - loss.sum()) / 2  # normalize to [0, 1]
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/losses/iqa_losses.py:109:        norm_pred = F.normalize(vx, p=q, dim=0)
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/losses/iqa_losses.py:110:        norm_target = F.normalize(vy, p=q, dim=0)
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/utils/misc.py:12:def set_random_seed(seed=123):

exec
/bin/bash -lc "nl -ba /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/utils/misc.py | sed -n '1,35p'
nl -ba /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py | sed -n '125,165p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 76ms:
     1	import numpy as np
     2	import os
     3	import random
     4	import time
     5	import torch
     6	from os import path as osp
     7	import shutil
     8	
     9	from .dist_util import master_only
    10	
    11	
    12	def set_random_seed(seed=123):
    13	    """Set random seeds."""
    14	    random.seed(seed)
    15	    os.environ['PYTHONHASHSEED'] = str(seed)
    16	    np.random.seed(seed)
    17	    torch.manual_seed(seed)
    18	    torch.cuda.manual_seed(seed)
    19	    torch.cuda.manual_seed_all(seed)
    20	    torch.backends.cudnn.benchmark = False
    21	    torch.backends.cudnn.deterministic = True
    22	
    23	
    24	def get_time_str():
    25	    return time.strftime('%Y%m%d_%H%M%S', time.localtime())
    26	
    27	
    28	def mkdir_and_rename(path):
    29	    """mkdirs. If path exists, rename it with timestamp, create a new one, and move it to archive folder.
    30	
    31	    Args:
    32	        path (str): Folder path.
    33	    """
    34	    if osp.exists(path):
    35	        new_name = path + '_archived_' + get_time_str()
   125	                load_pretrained_network(self, default_model_urls[f'{version}_{net}'], False)
   126	
   127	        if (eval_mode):
   128	            self.eval()
   129	
   130	    def forward(self, in1, in0, retPerLayer=False, normalize=True):
   131	        r"""Computation IQA using LPIPS.
   132	        Args:
   133	            in1: An input tensor. Shape :math:`(N, C, H, W)`.
   134	            in0: A reference tensor. Shape :math:`(N, C, H, W)`.
   135	            retPerLayer (Boolean): return result contains ressult of
   136	                each layer or not. Default: False.
   137	            normalize (Boolean): Whether to normalize image data range
   138	                in [0,1] to [-1,1]. Default: True.
   139	
   140	        Returns:
   141	            Quality score.
   142	
   143	        """
   144	        if normalize:  # turn on this flag if input is [0,1] so it can be adjusted to [-1, +1]
   145	            in0 = 2 * in0 - 1
   146	            in1 = 2 * in1 - 1
   147	
   148	        # v0.0 - original release had a bug, where input was not scaled
   149	        in0_input, in1_input = (self.scaling_layer(in0), self.scaling_layer(in1)) if self.version == '0.1' else (in0,
   150	                                                                                                                 in1)
   151	        outs0, outs1 = self.net.forward(in0_input), self.net.forward(in1_input)
   152	        feats0, feats1, diffs = {}, {}, {}
   153	
   154	        for kk in range(self.L):
   155	            feats0[kk], feats1[kk] = normalize_tensor(outs0[kk]), normalize_tensor(outs1[kk])
   156	            diffs[kk] = (feats0[kk] - feats1[kk])**2
   157	
   158	        if (self.lpips):
   159	            if (self.spatial):
   160	                res = [upsample(self.lins[kk](diffs[kk]), out_HW=in0.shape[2:]) for kk in range(self.L)]
   161	            else:
   162	                res = [spatial_average(self.lins[kk](diffs[kk]), keepdim=True) for kk in range(self.L)]
   163	        else:
   164	            if (self.spatial):
   165	                res = [upsample(diffs[kk].sum(dim=1, keepdim=True), out_HW=in0.shape[2:]) for kk in range(self.L)]

exec
/bin/bash -lc "TMPDIR=/tmp python - <<'PY'
from safetensors import safe_open
for p in ['preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors','preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors']:
 with safe_open(p,framework='pt',device='cpu') as f:
  ks=list(f.keys()); print(p,len(ks)); print(ks[:8]); print(ks[-8:]); print([x for x in ks if 'rope' in x or 'freqs_' in x])
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 1711ms:
/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
  import pynvml  # type: ignore[import]
preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors 669
['blocks.0.attn.k_norm.weight', 'blocks.0.attn.proj.bias', 'blocks.0.attn.proj.weight', 'blocks.0.attn.q_norm.weight', 'blocks.0.attn.qkv.bias', 'blocks.0.attn.qkv.weight', 'blocks.0.cross_attn.k_linear.bias', 'blocks.0.cross_attn.k_linear.weight']
['t_block.1.bias', 't_block.1.weight', 't_embedder.mlp.0.bias', 't_embedder.mlp.0.weight', 't_embedder.mlp.2.bias', 't_embedder.mlp.2.weight', 'x_embedder.proj.bias', 'x_embedder.proj.weight']
['feat_rope.freqs_cos', 'feat_rope.freqs_sin']
preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors 665
['blocks.0.attn.k_norm.weight', 'blocks.0.attn.proj.bias', 'blocks.0.attn.proj.weight', 'blocks.0.attn.q_norm.weight', 'blocks.0.attn.qkv.bias', 'blocks.0.attn.qkv.weight', 'blocks.0.cross_attn.k_linear.bias', 'blocks.0.cross_attn.k_linear.weight']
['t_block.1.bias', 't_block.1.weight', 't_embedder.mlp.0.bias', 't_embedder.mlp.0.weight', 't_embedder.mlp.2.bias', 't_embedder.mlp.2.weight', 'x_embedder.proj.bias', 'x_embedder.proj.weight']
['feat_rope.freqs_cos', 'feat_rope.freqs_sin']

exec
/bin/bash -lc 'for d in /home/cvlab20/anaconda3/envs/*/lib/python*/site-packages; do if [ -d "$d/fairscale" ] && [ -d "$d/diffusers" ] && [ -d "$d/accelerate" ] && [ -d "$d/pyiqa" ] && [ -d "$d/webdataset" ]; then echo "$d"; fi; done
for d in /home/cvlab20/anaconda3/envs/*/lib/python*/site-packages; do if [ -d "$d/fairscale" ]; then printf '"'%s ' \""'$d"; for p in diffusers accelerate pyiqa webdataset; do [ -e "$d/$p" ] && printf '"'%s=Y ' \""'$p" || printf '"'%s=N ' \""'$p"; done; echo; fi; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.1/site-packages diffusers=N accelerate=Y pyiqa=Y webdataset=N 
/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages diffusers=N accelerate=Y pyiqa=Y webdataset=N 
/home/cvlab20/anaconda3/envs/vbench/lib/python3.1/site-packages diffusers=N accelerate=N pyiqa=Y webdataset=N 
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages diffusers=N accelerate=N pyiqa=Y webdataset=N 

exec
/bin/bash -lc "TMPDIR=/tmp TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python - <<'PY'
import sys, types
sys.path.append('/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages')
sys.modules.setdefault('webdataset', types.ModuleType('webdataset'))
import pytest
raise SystemExit(pytest.main(['-q','-p','no:cacheprovider','tests/test_looped.py']))
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 2 in 5406ms:

==================================== ERRORS ====================================
____________________ ERROR collecting tests/test_looped.py _____________________
/home/cvlab20/anaconda3/lib/python3.13/site-packages/diffusers/utils/import_utils.py:811: in _get_module
    return importlib.import_module("." + module_name, self.__name__)
/home/cvlab20/anaconda3/lib/python3.13/importlib/__init__.py:88: in import_module
    return _bootstrap._gcd_import(name[level:], package, level)
<frozen importlib._bootstrap>:1387: in _gcd_import
    ???
<frozen importlib._bootstrap>:1360: in _find_and_load
    ???
<frozen importlib._bootstrap>:1331: in _find_and_load_unlocked
    ???
<frozen importlib._bootstrap>:935: in _load_unlocked
    ???
<frozen importlib._bootstrap_external>:1026: in exec_module
    ???
<frozen importlib._bootstrap>:488: in _call_with_frames_removed
    ???
/home/cvlab20/anaconda3/lib/python3.13/site-packages/diffusers/loaders/unet.py:46: in <module>
    from .lora_pipeline import LORA_WEIGHT_NAME, LORA_WEIGHT_NAME_SAFE, TEXT_ENCODER_NAME, UNET_NAME
/home/cvlab20/anaconda3/lib/python3.13/site-packages/diffusers/loaders/lora_pipeline.py:33: in <module>
    from .lora_base import LoraBaseMixin
/home/cvlab20/anaconda3/lib/python3.13/site-packages/diffusers/loaders/lora_base.py:44: in <module>
    from transformers import PreTrainedModel
/home/cvlab20/anaconda3/lib/python3.13/site-packages/transformers/__init__.py:26: in <module>
    from . import dependency_versions_check
/home/cvlab20/anaconda3/lib/python3.13/site-packages/transformers/dependency_versions_check.py:57: in <module>
    require_version_core(deps[pkg])
/home/cvlab20/anaconda3/lib/python3.13/site-packages/transformers/utils/versions.py:117: in require_version_core
    return require_version(requirement, hint)
/home/cvlab20/anaconda3/lib/python3.13/site-packages/transformers/utils/versions.py:111: in require_version
    _compare_versions(op, got_ver, want_ver, requirement, pkg, hint)
/home/cvlab20/anaconda3/lib/python3.13/site-packages/transformers/utils/versions.py:44: in _compare_versions
    raise ImportError(
E   ImportError: huggingface-hub>=0.19.3,<1.0 is required for a normal functioning of this module, but found huggingface-hub==1.31.0.
E   Try: pip install transformers -U or pip install -e '.[dev]' if you're working with git main

The above exception was the direct cause of the following exception:
tests/test_looped.py:14: in <module>
    from models.light_decoder import LightDecoder
models/light_decoder.py:24: in <module>
    from diffusers.models.unets.unet_2d_blocks import UpDecoderBlock2D, UNetMidBlock2D
/home/cvlab20/anaconda3/lib/python3.13/site-packages/diffusers/models/unets/__init__.py:6: in <module>
    from .unet_2d import UNet2DModel
/home/cvlab20/anaconda3/lib/python3.13/site-packages/diffusers/models/unets/unet_2d.py:24: in <module>
    from .unet_2d_blocks import UNetMidBlock2D, get_down_block, get_up_block
/home/cvlab20/anaconda3/lib/python3.13/site-packages/diffusers/models/unets/unet_2d_blocks.py:36: in <module>
    from ..transformers.dual_transformer_2d import DualTransformer2DModel
/home/cvlab20/anaconda3/lib/python3.13/site-packages/diffusers/models/transformers/__init__.py:13: in <module>
    from .prior_transformer import PriorTransformer
/home/cvlab20/anaconda3/lib/python3.13/site-packages/diffusers/models/transformers/prior_transformer.py:9: in <module>
    from ...loaders import PeftAdapterMixin, UNet2DConditionLoadersMixin
<frozen importlib._bootstrap>:1412: in _handle_fromlist
    ???
/home/cvlab20/anaconda3/lib/python3.13/site-packages/diffusers/utils/import_utils.py:801: in __getattr__
    module = self._get_module(self._class_to_module[name])
/home/cvlab20/anaconda3/lib/python3.13/site-packages/diffusers/utils/import_utils.py:813: in _get_module
    raise RuntimeError(
E   RuntimeError: Failed to import diffusers.loaders.unet because of the following error (look up to see its traceback):
E   huggingface-hub>=0.19.3,<1.0 is required for a normal functioning of this module, but found huggingface-hub==1.31.0.
E   Try: pip install transformers -U or pip install -e '.[dev]' if you're working with git main
=============================== warnings summary ===============================
../../../../../home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63
  /home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
    import pynvml  # type: ignore[import]

../../../../../home/cvlab20/anaconda3/lib/python3.13/site-packages/transformers/utils/generic.py:441
  /home/cvlab20/anaconda3/lib/python3.13/site-packages/transformers/utils/generic.py:441: FutureWarning: `torch.utils._pytree._register_pytree_node` is deprecated. Please use `torch.utils._pytree.register_pytree_node` instead.
    _torch_pytree._register_pytree_node(

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
=========================== short test summary info ============================
ERROR tests/test_looped.py - RuntimeError: Failed to import diffusers.loaders...
!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
2 warnings, 1 error in 4.29s

exec
/bin/bash -lc 'for s in A B C; do echo "=== $s pair semantic diff"; diff -u "configs/looped/${s}_c1.yml" "configs/looped/${s}_loop.yml" | sed -n '"'1,180p'; done
sha256sum /mnt/sde/hyunbin/LoopedVOSR/data/satext_train_list.txt
find /mnt/nvme1n1/unit_dataset/satext/train -maxdepth 1 -type f \\( -iname '*.jpg' -o -iname '*.jpeg' \\) | wc -l" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 356ms:
=== A pair semantic diff
--- configs/looped/A_c1.yml	2026-12-11 18:52:58.509973333 +0900
+++ configs/looped/A_loop.yml	2026-12-11 18:52:58.473973206 +0900
@@ -1,4 +1,4 @@
-# Looped VOSR pilot, run A_c1: fine-tune VOSR_0.5B_os, loss set A, single-pass control.
+# Looped VOSR pilot, run A_loop: fine-tune VOSR_0.5B_os, loss set A, looped (n_loops ~ U{1..4} per step).
 # Generated from configs/train_yml/one_step/VOSR_0.5B.yml; only the keys below the marker and the
 # dataset/steps/ckpt/ema/output keys differ.
 train_dataset_config: configs/looped/satext_train_dataset.txt
@@ -97,7 +97,7 @@
 
 # logging
 logging_dir: logs
-output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1
+output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop
 report_to: none
 
 
@@ -108,7 +108,7 @@
 
 # ---- Looped VOSR keys ----
 loss_set: A
-loop: false
+loop: true
 loop_max_depth: 4
 lambda_recon: 0.5
 inloop_eval: false
=== B pair semantic diff
--- configs/looped/B_c1.yml	2026-12-11 18:43:17.259732740 +0900
+++ configs/looped/B_loop.yml	2026-12-11 18:43:17.255732723 +0900
@@ -1,4 +1,4 @@
-# Looped VOSR pilot, run B_c1: fine-tune VOSR_0.5B_os, loss set B, single-pass control.
+# Looped VOSR pilot, run B_loop: fine-tune VOSR_0.5B_os, loss set B, looped (n_loops ~ U{1..4} per step).
 # Generated from configs/train_yml/one_step/VOSR_0.5B.yml; only the keys below the marker and the
 # dataset/steps/ckpt/ema/output keys differ.
 train_dataset_config: configs/looped/satext_train_dataset.txt
@@ -97,7 +97,7 @@
 
 # logging
 logging_dir: logs
-output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/B_c1
+output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/B_loop
 report_to: none
 
 
@@ -108,7 +108,7 @@
 
 # ---- Looped VOSR keys ----
 loss_set: B
-loop: false
+loop: true
 loop_max_depth: 4
 lambda_recon: 0.5
 inloop_eval: false
=== C pair semantic diff
--- configs/looped/C_c1.yml	2026-12-11 19:03:04.339655064 +0900
+++ configs/looped/C_loop.yml	2026-12-11 19:03:04.391654205 +0900
@@ -1,4 +1,4 @@
-# Looped VOSR pilot, run C_c1: fine-tune VOSR_0.5B_os, loss set C, single-pass control.
+# Looped VOSR pilot, run C_loop: fine-tune VOSR_0.5B_os, loss set C, looped (n_loops ~ U{1..4} per step).
 # Generated from configs/train_yml/one_step/VOSR_0.5B.yml; only the keys below the marker and the
 # dataset/steps/ckpt/ema/output keys differ.
 train_dataset_config: configs/looped/satext_train_dataset.txt
@@ -97,7 +97,7 @@
 
 # logging
 logging_dir: logs
-output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/C_c1
+output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/C_loop
 report_to: none
 
 
@@ -108,7 +108,7 @@
 
 # ---- Looped VOSR keys ----
 loss_set: C
-loop: false
+loop: true
 loop_max_depth: 4
 lambda_recon: 0.5
 inloop_eval: false
00e2dc47b0fac36b41d2df5e3705965d5c11c7058b334e6939a2a01ff30677dc  /mnt/sde/hyunbin/LoopedVOSR/data/satext_train_list.txt
105328

exec
/bin/bash -lc "python - <<'PY'
import numpy as np
for m in [2,4]: print(m,[int(np.random.default_rng([42,s]).integers(1,m+1)) for s in range(12)])
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
2 [1, 2, 1, 2, 1, 1, 2, 1, 1, 2, 2, 1]
4 [1, 3, 1, 4, 2, 2, 3, 2, 2, 4, 4, 2]

exec
/bin/bash -lc "TMPDIR=/tmp TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python - <<'PY'
import sys, types
sys.path.append('/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages')
import torch
import torch.nn as nn
import torch.nn.functional as F
fake=types.ModuleType('models.light_decoder')
class LightDecoder(nn.Module):
    def __init__(self, in_channels=4, out_channels=3, block_out_channels=(32,32), **kw):
        super().__init__(); self.conv=nn.Conv2d(in_channels,out_channels,3,padding=1); self.scale=2**(len(block_out_channels)-1)
    def forward(self,z): return F.interpolate(self.conv(z),scale_factor=self.scale,mode='bilinear')
fake.LightDecoder=LightDecoder
sys.modules['models.light_decoder']=fake
import pytest
raise SystemExit(pytest.main(['-q','-p','no:cacheprovider','tests/test_looped.py','-k','not optimizer_param_groups and not ddp_unused']))
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
codex
Static tracing confirms the A/C decoder scaling and image ranges are consistent with the lightweight SD2 decoder, and every B/C student call receives the same loop count while teacher calls remain unlooped. The repository’s documented test command cannot collect in the current default Python environment (missing `fairscale`, then an incompatible `diffusers` stack), so I’m separately exercising the core loop/loss tests with only the decoder dependency isolated; I’ll distinguish that from the unmodified-suite result.
 succeeded in 175491ms:
/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
  import pynvml  # type: ignore[import]
.........................                                                [100%]
=============================== warnings summary ===============================
tests/test_looped.py::test_gradient_only_through_last_pass[True]
  /home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/checkpoint.py:85: UserWarning: None of the inputs have requires_grad=True. Gradients will be None
    warnings.warn(

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
25 passed, 2 deselected, 1 warning in 173.39s (0:02:53)

exec
/bin/bash -lc "TMPDIR=/tmp python - <<'PY'
import inspect,torch.nn.parallel.distributed as d
print(inspect.getsource(d.DistributedDataParallel._post_forward))
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 1050ms:
/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
  import pynvml  # type: ignore[import]
    def _post_forward(self, output):
        if self._use_python_reducer:
            return output

        if self._delay_all_reduce_all_params:
            self._clear_grad_buffer()
            return output

        # sync params according to location (before/after forward) user
        # specified as part of hook, if hook was specified.
        if self._check_sync_bufs_post_fwd():
            self._sync_buffers()

        if torch.is_grad_enabled() and self.require_backward_grad_sync:
            self.require_forward_param_sync = True
            # We'll return the output object verbatim since it is a freeform
            # object. We need to find any tensors in this object, though,
            # because we need to figure out which parameters were used during
            # this forward pass, to ensure we short circuit reduction for any
            # unused parameters. Only if `find_unused_parameters` is set.
            if self.find_unused_parameters and not self.static_graph:
                # Do not need to populate this for static graph.
                self.reducer.prepare_for_backward(list(_find_tensors(output)))
            else:
                self.reducer.prepare_for_backward([])
        else:
            self.require_forward_param_sync = False

        # TODO: DDPSink is currently enabled for unused parameter detection and
        # static graph training for first iteration.
        if (self.find_unused_parameters and not self.static_graph) or (
            self.static_graph and not self._static_graph_delay_allreduce_enqueued
        ):
            (
                output_tensor_list,
                treespec,
                output_is_rref,
            ) = _tree_flatten_with_rref(output)
            output_placeholders: list[Optional[torch.Tensor]] = [
                None for _ in range(len(output_tensor_list))
            ]
            # Do not touch tensors that have no grad_fn, which can cause issues
            # such as https://github.com/pytorch/pytorch/issues/60733
            for i, output in enumerate(output_tensor_list):
                if torch.is_tensor(output) and output.grad_fn is None:
                    output_placeholders[i] = output

            # When find_unused_parameters=True, makes tensors which require grad
            # run through the DDPSink backward pass. When not all outputs are
            # used in loss, this makes those corresponding tensors receive
            # undefined gradient which the reducer then handles to ensure
            # param.grad field is not touched and we don't error out.
            passthrough_tensor_list = _DDPSink.apply(
                weakref.ref(self),
                *output_tensor_list,
            )
            for i in range(len(output_placeholders)):
                if output_placeholders[i] is None:
                    output_placeholders[i] = passthrough_tensor_list[i]

            # Reconstruct output data structure.
            output = _tree_unflatten_with_rref(
                output_placeholders, treespec, output_is_rref
            )

        # At the end of the forward pass, reset the grad buffer and grad views
        self._clear_grad_buffer()
        return output


exec
/bin/bash -lc "TMPDIR=/tmp TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python - <<'PY'
import sys,os,types
sys.path.append('/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages')
import torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from types import SimpleNamespace
from models.lightningdit import LightningDiT
from vosr import VOSR
os.environ.update(MASTER_ADDR='127.0.0.1',MASTER_PORT='29637')
dist.init_process_group('gloo',rank=0,world_size=1)
torch.cuda.get_rng_state=lambda *a,**k: None
torch.cuda.set_rng_state=lambda *a,**k: None
kw=dict(input_size=8,patch_size=2,in_channels=8,out_channels=4,hidden_size=64,depth=2,num_heads=4,z_dims=32,encdim_ratio=1,auxiliary_time_cond=True,use_qknorm=True,use_swiglu=True,use_rope=True,use_rmsnorm=True)
s=DDP(LightningDiT(**kw,loop_fuse=True),find_unused_parameters=True)
t=LightningDiT(**{**kw,'auxiliary_time_cond':False}).requires_grad_(False)
a=SimpleNamespace(cond_strength_aelq_list=[5,1],weak_cond_strength_aelq=.1,weak_cond_strength_aelq_list=[.05,.25])
v=VOSR(accelerator=SimpleNamespace(device=torch.device('cpu')),args=a,cfg_scale=.5,cfg_ratio=.1)
opt=torch.optim.AdamW(s.parameters(),lr=1e-3)
for n in [1,2,1,2]:
 lq=torch.randn(2,4,8,8); hq=torch.randn_like(lq); z=[torch.randn(2,16,32)]
 loss,_=v.loss_fm_distill_rcgm_improved(s,lq,hq,z,model_tea=t,n_loops=n)
 loss.backward(); opt.step(); opt.zero_grad(set_to_none=True); print('ok',n,float(loss))
dist.destroy_process_group()
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 37047ms:
/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
  import pynvml  # type: ignore[import]
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
<stdin>:21: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:836.)
[rank0]:[W1211 19:38:00.586443174 reducer.cpp:1431] Warning: find_unused_parameters=True was specified in DDP constructor, but did not find any unused parameters in the forward pass. This flag results in an extra traversal of the autograd graph every iteration,  which can adversely affect performance. If your model indeed never has any unused parameters in the forward pass, consider turning this flag off. Note that this warning may be a false positive if your model has flow control causing later iterations to have unused parameters. (function operator())
ok 1 0.0
ok 2 0.0
ok 1 0.0
ok 2 0.0

exec
/bin/bash -lc "nl -ba configs/train_yml/one_step/VOSR_0.5B.yml | sed -n '84,102p'
python - <<'PY'
# Parse safetensors header directly without importing torch, and show student-only keys.
import json,struct
ps=['preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors','preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors']
sets=[]
for p in ps:
 with open(p,'rb') as f:
  n=struct.unpack('<Q',f.read(8))[0]; hdr=json.loads(f.read(n))
 ks=set(hdr)-{'__metadata__'}; sets.append(ks); print(p,len(ks))
print('os - ms',sorted(sets[0]-sets[1]))
print('ms - os',sorted(sets[1]-sets[0]))
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
    84	b: 1.0
    85	
    86	use_pos: False
    87	train_steps: 2
    88	encdim_ratio: 3
    89	t_start: 0
    90	t_end: 1
    91	resume_ckpt: ~
    92	pretrained_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
    93	distill_type: rcgm # shortcut, rcgm
    94	
    95	# logging
    96	logging_dir: logs
    97	output_dir: exp_vosr/
    98	report_to: none
    99	
   100	
   101	
   102	
preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors 669
preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors 665
os - ms ['r_embedder.mlp.0.bias', 'r_embedder.mlp.0.weight', 'r_embedder.mlp.2.bias', 'r_embedder.mlp.2.weight']
ms - os []

exec
/bin/bash -lc "nl -ba /home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/checkpointing.py | sed -n '78,145p'
nl -ba /home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/checkpointing.py | sed -n '245,272p'
nl -ba /home/cvlab20/anaconda3/lib/python3.13/site-packages/accelerate/utils/dataclasses.py | sed -n '835,858p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
    78	
    79	    Args:
    80	        output_dir (`str` or `os.PathLike`):
    81	            The name of the folder to save all relevant weights and states.
    82	        model_states (`List[torch.nn.Module]`):
    83	            A list of model states
    84	        optimizers (`List[torch.optim.Optimizer]`):
    85	            A list of optimizer instances
    86	        schedulers (`List[torch.optim.lr_scheduler._LRScheduler]`):
    87	            A list of learning rate schedulers
    88	        dataloaders (`List[torch.utils.data.DataLoader]`):
    89	            A list of dataloader instances to save their sampler states
    90	        process_index (`int`):
    91	            The current process index in the Accelerator state
    92	        step (`int`):
    93	            The current step in the internal step tracker
    94	        scaler (`torch.amp.GradScaler`, *optional*):
    95	            An optional gradient scaler instance to save;
    96	        save_on_each_node (`bool`, *optional*):
    97	            Whether to save on every node, or only the main node.
    98	        safe_serialization (`bool`, *optional*, defaults to `True`):
    99	            Whether to save the model using `safetensors` or the traditional PyTorch way (that uses `pickle`).
   100	    """
   101	    output_dir = Path(output_dir)
   102	    # Model states
   103	    for i, state in enumerate(model_states):
   104	        weights_name = WEIGHTS_NAME if not safe_serialization else SAFE_WEIGHTS_NAME
   105	        if i > 0:
   106	            weights_name = weights_name.replace(".", f"_{i}.")
   107	        output_model_file = output_dir.joinpath(weights_name)
   108	        save(state, output_model_file, save_on_each_node=save_on_each_node, safe_serialization=safe_serialization)
   109	        logger.info(f"Model weights saved in {output_model_file}")
   110	    # Optimizer states
   111	    for i, opt in enumerate(optimizers):
   112	        state = opt.state_dict()
   113	        optimizer_name = f"{OPTIMIZER_NAME}.bin" if i == 0 else f"{OPTIMIZER_NAME}_{i}.bin"
   114	        output_optimizer_file = output_dir.joinpath(optimizer_name)
   115	        save(state, output_optimizer_file, save_on_each_node=save_on_each_node, safe_serialization=False)
   116	        logger.info(f"Optimizer state saved in {output_optimizer_file}")
   117	    # Scheduler states
   118	    for i, scheduler in enumerate(schedulers):
   119	        state = scheduler.state_dict()
   120	        scheduler_name = f"{SCHEDULER_NAME}.bin" if i == 0 else f"{SCHEDULER_NAME}_{i}.bin"
   121	        output_scheduler_file = output_dir.joinpath(scheduler_name)
   122	        save(state, output_scheduler_file, save_on_each_node=save_on_each_node, safe_serialization=False)
   123	        logger.info(f"Scheduler state saved in {output_scheduler_file}")
   124	    # DataLoader states
   125	    for i, dataloader in enumerate(dataloaders):
   126	        sampler_name = f"{SAMPLER_NAME}.bin" if i == 0 else f"{SAMPLER_NAME}_{i}.bin"
   127	        output_sampler_file = output_dir.joinpath(sampler_name)
   128	        # Only save if we have our custom sampler
   129	        from .data_loader import IterableDatasetShard, SeedableRandomSampler
   130	
   131	        if isinstance(dataloader.dataset, IterableDatasetShard):
   132	            sampler = dataloader.get_sampler()
   133	            if isinstance(sampler, SeedableRandomSampler):
   134	                save(sampler, output_sampler_file, save_on_each_node=save_on_each_node, safe_serialization=False)
   135	        if getattr(dataloader, "use_stateful_dataloader", False):
   136	            dataloader_state_dict_name = "dl_state_dict.bin" if i == 0 else f"dl_state_dict_{i}.bin"
   137	            output_dataloader_state_dict_file = output_dir.joinpath(dataloader_state_dict_name)
   138	            state_dict = dataloader.state_dict()
   139	            torch.save(state_dict, output_dataloader_state_dict_file)
   140	        logger.info(f"Sampler state for dataloader {i} saved in {output_sampler_file}")
   141	
   142	    # GradScaler state
   143	    if scaler is not None:
   144	        state = scaler.state_dict()
   145	        output_scaler_file = output_dir.joinpath(SCALER_NAME)
   245	        scheduler_name = f"{SCHEDULER_NAME}.bin" if i == 0 else f"{SCHEDULER_NAME}_{i}.bin"
   246	        input_scheduler_file = input_dir.joinpath(scheduler_name)
   247	        scheduler_state = load(input_scheduler_file)
   248	        scheduler.load_state_dict(scheduler_state)
   249	    logger.info("All scheduler states loaded successfully")
   250	
   251	    for i, dataloader in enumerate(dataloaders):
   252	        sampler_name = f"{SAMPLER_NAME}.bin" if i == 0 else f"{SAMPLER_NAME}_{i}.bin"
   253	        input_sampler_file = input_dir.joinpath(sampler_name)
   254	        # Only load if we have our custom sampler
   255	        from .data_loader import IterableDatasetShard, SeedableRandomSampler
   256	
   257	        if isinstance(dataloader.dataset, IterableDatasetShard):
   258	            sampler = dataloader.get_sampler()
   259	            if isinstance(sampler, SeedableRandomSampler):
   260	                sampler = dataloader.set_sampler(load(input_sampler_file))
   261	        if getattr(dataloader, "use_stateful_dataloader", False):
   262	            dataloader_state_dict_name = "dl_state_dict.bin" if i == 0 else f"dl_state_dict_{i}.bin"
   263	            input_dataloader_state_dict_file = input_dir.joinpath(dataloader_state_dict_name)
   264	            if input_dataloader_state_dict_file.exists():
   265	                state_dict = load(input_dataloader_state_dict_file)
   266	                dataloader.load_state_dict(state_dict)
   267	    logger.info("All dataloader sampler states loaded successfully")
   268	
   269	    # GradScaler state
   270	    if scaler is not None:
   271	        input_scaler_file = input_dir.joinpath(SCALER_NAME)
   272	        scaler_state = load(input_scaler_file)
   835	            "help": "The seed to use for the underlying generator when using `use_seedable_sampler`. If `None`, the generator"
   836	            " will use the current default seed from torch."
   837	        },
   838	    )
   839	    non_blocking: bool = field(
   840	        default=False,
   841	        metadata={
   842	            "help": "If set to `True`, the dataloader prepared by the Accelerator will utilize non-blocking host-to-device"
   843	            " transfers, allowing for better overlap between dataloader communication and computation.  Recommended that the"
   844	            " prepared dataloader has `pin_memory` set to `True` to work properly."
   845	        },
   846	    )
   847	    use_stateful_dataloader: bool = field(
   848	        default=False,
   849	        metadata={
   850	            "help": "If set to `True`, the dataloader prepared by the Accelerator will be backed by "
   851	            "[torchdata.StatefulDataLoader](https://github.com/pytorch/data/tree/main/torchdata/stateful_dataloader). This requires `torchdata` version 0.8.0 or higher that supports StatefulDataLoader to be installed."
   852	        },
   853	    )
   854	
   855	
   856	@dataclass
   857	class ProjectConfiguration:
   858	    """

exec
/bin/bash -lc "TMPDIR=/tmp TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python - <<'PY'
import sys,types,subprocess
sys.path.append('/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages')
import torch,torch.nn as nn
from models.lightningdit import LightningDiT as New
src=subprocess.check_output(['git','show','HEAD:models/lightningdit.py'],text=True)
mod=types.ModuleType('models.lightningdit_upstream'); mod.__package__='models'; sys.modules[mod.__name__]=mod; exec(compile(src,'HEAD:models/lightningdit.py','exec'),mod.__dict__)
Old=mod.LightningDiT
kw=dict(input_size=8,patch_size=2,in_channels=8,out_channels=4,hidden_size=64,depth=2,num_heads=4,z_dims=32,encdim_ratio=1,auxiliary_time_cond=True,use_qknorm=True,use_swiglu=True,use_rope=True,use_rmsnorm=True)
torch.manual_seed(3); old=Old(**kw)
for p in old.final_layer.parameters(): nn.init.normal_(p,std=.1)
new=New(**kw); msg=new.load_state_dict(old.state_dict()); print(msg)
g=torch.Generator().manual_seed(5); x=torch.randn(2,8,8,8,generator=g); t=torch.rand(2,generator=g); r=torch.rand(2,generator=g)*t; z=[torch.randn(2,16,32,generator=g)]
y0=old(x,t,r,z); y1=new(x,t,r,z); print('forward equal',torch.equal(y0,y1),'max',float((y0-y1).abs().max()))
(y0.square().mean()).backward(); (y1.square().mean()).backward(); print('all grads equal',all(torch.equal(dict(old.named_parameters())[n].grad, p.grad) for n,p in new.named_parameters()))
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 8095ms:
/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
  import pynvml  # type: ignore[import]
<stdin>:13: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:836.)
<All keys matched successfully>
forward equal True max 0.0
all grads equal True

exec
/bin/bash -lc "df -h /mnt/sdf /mnt/sde
find /mnt/sdf/hyunbin/LoopedVOSR/runs -maxdepth 3 -type f -printf '%p %s\\n' 2>/dev/null | head -50
du -sh /mnt/sdf/hyunbin/LoopedVOSR/runs 2>/dev/null || true" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
Filesystem      Size  Used Avail Use% Mounted on
/dev/sde        3.6T  3.1T  587G  84% /mnt/sdf
/dev/sdd        7.3T  7.0T  275G  97% /mnt/sde
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/args.json 2954
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/step_log.jsonl 1577
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/log.txt 1856
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_C_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/args.json 2955
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_C_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/step_log.jsonl 1915
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_C_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/log.txt 1942
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/args.json 3014
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/step_log.jsonl 7149
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/log.txt 1867
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms/launch_1939.log 17711
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms/code_at_launch_1939.diff 148624
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_A_loop/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/args.json 2958
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_A_loop/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/step_log.jsonl 3977
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_A_loop/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/log.txt 1859
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_C_loop_mb2/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/args.json 2959
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_C_loop_mb2/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/step_log.jsonl 3504
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_C_loop_mb2/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/log.txt 1945
/mnt/sdf/hyunbin/LoopedVOSR/runs/upstream_timing/mem_samples.csv 969
/mnt/sdf/hyunbin/LoopedVOSR/runs/upstream_timing/bs8x4_1gpu.log 7433
/mnt/sdf/hyunbin/LoopedVOSR/runs/upstream_timing/bs16x2_1gpu.log 23414
/mnt/sdf/hyunbin/LoopedVOSR/runs/upstream_timing/bs16x2_1gpu.yml 1621
/mnt/sdf/hyunbin/LoopedVOSR/runs/upstream_timing/mem_samples2.csv 2539
/mnt/sdf/hyunbin/LoopedVOSR/runs/upstream_timing/bs32_2gpu.log 33312
/mnt/sdf/hyunbin/LoopedVOSR/runs/upstream_timing/bs16x2_2gpu.log 8799
/mnt/sdf/hyunbin/LoopedVOSR/runs/upstream_timing/bs8x4_1gpu.yml 1618
/mnt/sdf/hyunbin/LoopedVOSR/runs/upstream_timing/bs32_1gpu.log 19233
/mnt/sdf/hyunbin/LoopedVOSR/runs/upstream_timing/bs32_1gpu.yml 1619
/mnt/sdf/hyunbin/LoopedVOSR/runs/upstream_timing/bs4x8_1gpu.log 6182
/mnt/sdf/hyunbin/LoopedVOSR/runs/upstream_timing/satext_train_paths.txt 6374854
/mnt/sdf/hyunbin/LoopedVOSR/runs/upstream_timing/bs4x8_1gpu.yml 1618
/mnt/sdf/hyunbin/LoopedVOSR/runs/upstream_timing/bs32_2gpu.yml 1619
/mnt/sdf/hyunbin/LoopedVOSR/runs/upstream_timing/bs16x2_2gpu.yml 1620
/mnt/sdf/hyunbin/LoopedVOSR/runs/upstream_timing/dataset_cfg.txt 75
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_C_loop_mb4_chunk2_variant_not_kept/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/args.json 2980
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_C_loop_mb4_chunk2_variant_not_kept/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/step_log.jsonl 1591
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_C_loop_mb4_chunk2_variant_not_kept/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/log.txt 1943
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/args.json 3003
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/step_log.jsonl 123441
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/log.txt 10109
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/code_at_launch_1854.diff 101990
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/launch_1936_resume2.log 16306
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/launch_1934_resume.log 15051
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/launch_1854.log 71049
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_A_loop_try1_oom_mb8/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/args.json 2958
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_A_loop_try1_oom_mb8/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/log.txt 1859
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_B_loop_nocompile/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/args.json 2978
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_B_loop_nocompile/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/log.txt 1953
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_B_loop_try1_oom/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/args.json 2955
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_B_loop_try1_oom/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/step_log.jsonl 188
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_B_loop_try1_oom/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/log.txt 1943
49G	/mnt/sdf/hyunbin/LoopedVOSR/runs

exec
/bin/bash -lc "find /mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1 -maxdepth 5 -type f -printf '%p %s\\n' | sort | tail -30
tail -80 /mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/launch_1936_resume2.log 2>/dev/null
tail -40 /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms/launch_1939.log 2>/dev/null" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/code_at_launch_1854.diff 101990
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/launch_1854.log 71049
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/launch_1934_resume.log 15051
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/launch_1936_resume2.log 16408
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/args.json 3003
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/checkpoints/checkpoint-00000500/clean_weights/ema_model.safetensors 1948337520
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/checkpoints/checkpoint-00000500/clean_weights/model.safetensors 1948337520
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/checkpoints/checkpoint-00000500/custom_checkpoint_0.pkl 1948519620
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/checkpoints/checkpoint-00000500/model.safetensors 1948337552
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/checkpoints/checkpoint-00000500/model_1.safetensors 334643268
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/checkpoints/checkpoint-00000500/optimizer.bin 3896049251
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/checkpoints/checkpoint-00000500/random_states_0.pkl 14540
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/checkpoints/checkpoint-00000500/random_states_1.pkl 14540
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/checkpoints/checkpoint-00000500/scheduler.bin 1000
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/log.txt 10109
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/step_log.jsonl 123641
W1211 19:36:19.295000 3204226 torch/distributed/run.py:793] 
W1211 19:36:19.295000 3204226 torch/distributed/run.py:793] *****************************************
W1211 19:36:19.295000 3204226 torch/distributed/run.py:793] Setting OMP_NUM_THREADS environment variable for each process to be 1 in default, to avoid your system being overloaded, please further tune the variable for optimal performance in your application as needed. 
W1211 19:36:19.295000 3204226 torch/distributed/run.py:793] *****************************************
===> expname is ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm
===> expname is ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm
===> choose 1 layer fea for CA.
===> choose 1 layer fea for CA.
Using cache found in preset/ckpts/torch_cache/facebookresearch_dinov2_main
/mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/torch_cache/facebookresearch_dinov2_main/dinov2/layers/swiglu_ffn.py:51: UserWarning: xFormers is not available (SwiGLU)
  warnings.warn("xFormers is not available (SwiGLU)")
/mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/torch_cache/facebookresearch_dinov2_main/dinov2/layers/attention.py:33: UserWarning: xFormers is not available (Attention)
  warnings.warn("xFormers is not available (Attention)")
/mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/torch_cache/facebookresearch_dinov2_main/dinov2/layers/block.py:40: UserWarning: xFormers is not available (Block)
  warnings.warn("xFormers is not available (Block)")
Using cache found in preset/ckpts/torch_cache/facebookresearch_dinov2_main
/mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/torch_cache/facebookresearch_dinov2_main/dinov2/layers/swiglu_ffn.py:51: UserWarning: xFormers is not available (SwiGLU)
  warnings.warn("xFormers is not available (SwiGLU)")
/mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/torch_cache/facebookresearch_dinov2_main/dinov2/layers/attention.py:33: UserWarning: xFormers is not available (Attention)
  warnings.warn("xFormers is not available (Attention)")
/mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/torch_cache/facebookresearch_dinov2_main/dinov2/layers/block.py:40: UserWarning: xFormers is not available (Block)
  warnings.warn("xFormers is not available (Block)")
===> loading vision encoder
===> loading vision encoder
[[34m2026-12-11 19:36:27[0m] Experiment directory created at /mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm
Loading pretrained model LPIPS from /mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/torch_cache/pyiqa/LPIPS_v0.1_alex-df73285e.pth
2026-12-11 19:36:28,254 INFO: Network [LPIPS] is created.
2026-12-11 19:36:28,257 INFO: Metric [LPIPS] is created.
Loading pretrained model MUSIQ from /mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/torch_cache/pyiqa/musiq_koniq_ckpt-e95806b9.pth
2026-12-11 19:36:28,484 INFO: Network [MUSIQ] is created.
2026-12-11 19:36:28,542 INFO: Metric [MUSIQ] is created.
/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:542: FutureWarning: You are using `torch.load` with `weights_only=False` (the current default value), which uses the default pickle module implicitly. It is possible to construct malicious pickle data which will execute arbitrary code during unpickling (See https://github.com/pytorch/pytorch/blob/main/SECURITY.md#untrusted-models for more details). In a future release, the default value for `weights_only` will be flipped to `True`. This limits the functions that could be executed during unpickling. Arbitrary objects will no longer be allowed to be loaded via this mode unless they are explicitly allowlisted by the user via `torch.serialization.add_safe_globals`. We recommend you start setting `weights_only=True` for any use case where you don't have full control of the loaded file. Please open an issue on GitHub for any issues related to this experimental feature.
  lw_ckpt = torch.load(getattr(args, 'lwdecoder_path', 'preset/ckpts/sd21_lwdecoder.pth'), map_location="cpu")
Loading pretrained model LPIPS from /mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/torch_cache/pyiqa/LPIPS_v0.1_vgg-a78928a0.pth
Found latest checkpoint: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/checkpoints/checkpoint-00000500 (Step 500)
=====> append 105328 data.
/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:542: FutureWarning: You are using `torch.load` with `weights_only=False` (the current default value), which uses the default pickle module implicitly. It is possible to construct malicious pickle data which will execute arbitrary code during unpickling (See https://github.com/pytorch/pytorch/blob/main/SECURITY.md#untrusted-models for more details). In a future release, the default value for `weights_only` will be flipped to `True`. This limits the functions that could be executed during unpickling. Arbitrary objects will no longer be allowed to be loaded via this mode unless they are explicitly allowlisted by the user via `torch.serialization.add_safe_globals`. We recommend you start setting `weights_only=True` for any use case where you don't have full control of the loaded file. Please open an issue on GitHub for any issues related to this experimental feature.
  lw_ckpt = torch.load(getattr(args, 'lwdecoder_path', 'preset/ckpts/sd21_lwdecoder.pth'), map_location="cpu")
Loading pretrained model LPIPS from /mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/torch_cache/pyiqa/LPIPS_v0.1_vgg-a78928a0.pth
2026-12-11 19:36:37,172 INFO: Network [LPIPS] is created.
2026-12-11 19:36:37,190 INFO: Metric [LPIPS] is created.
[[34m2026-12-11 19:36:37[0m] ===========> Student parameters: 486936384 (0.487 B)
Found latest checkpoint: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/checkpoints/checkpoint-00000500 (Step 500)
[[34m2026-12-11 19:36:37[0m] Seed set to 542 (Base 42 + Step 500)
[[34m2026-12-11 19:36:37[0m] ===========> Batch Size Debug Info (DDP):
[[34m2026-12-11 19:36:37[0m]   args.train_batch_size (global) = 8
[[34m2026-12-11 19:36:37[0m]   accelerator.num_processes (total GPUs) = 2
[[34m2026-12-11 19:36:37[0m]   local_batch_size (per GPU) = 4
[[34m2026-12-11 19:36:37[0m]   gradient_accumulation_steps = 4
[[34m2026-12-11 19:36:37[0m]   Effective batch size per GPU = 16
[[34m2026-12-11 19:36:37[0m]   Total effective batch size = 32
[[34m2026-12-11 19:36:37[0m]   Expected total batch size = 32
=====> append 105328 data.
[[34m2026-12-11 19:36:39[0m] Loading state from /mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/checkpoints/checkpoint-00000500
[[34m2026-12-11 19:36:39[0m] Loading states from /mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/checkpoints/checkpoint-00000500
[[34m2026-12-11 19:36:40[0m] All model weights loaded successfully
[[34m2026-12-11 19:36:42[0m] All optimizer states loaded successfully
[[34m2026-12-11 19:36:42[0m] All scheduler states loaded successfully
[[34m2026-12-11 19:36:42[0m] All dataloader sampler states loaded successfully
[[34m2026-12-11 19:36:42[0m] All random states loaded successfully
[[34m2026-12-11 19:36:42[0m] Loading in 1 custom states
[[34m2026-12-11 19:36:42[0m] Loading the state of LightningDiT from /mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/checkpoints/checkpoint-00000500/custom_checkpoint_0.pkl
[[34m2026-12-11 19:36:43[0m] ***** Running training *****
[[34m2026-12-11 19:36:43[0m]   Instantaneous batch size per device = 4
[[34m2026-12-11 19:36:43[0m]   Total train batch size (w. parallel, distributed & accumulation) = 8
[[34m2026-12-11 19:36:43[0m]   Gradient Accumulation steps = 4
[[34m2026-12-11 19:36:43[0m]   Total optimization steps = 5000
[[34m2026-12-11 19:36:43[0m]   Number of processes (GPUs) = 2
[[34m2026-12-11 19:36:43[0m]   Number of nodes = 1 (assuming 8 GPUs per node)
[[34m2026-12-11 19:36:43[0m]   Distributed type = MULTI_GPU
[[34m2026-12-11 19:36:43[0m]   ⚠️ DDP uses all-reduce for gradient synchronization
[[34m2026-12-11 19:36:43[0m]   ⚠️ If communication bandwidth is high, communication time can be hidden by computation
[[34m2026-12-11 19:36:43[0m]  EXP = ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm
Steps:  10%|█         | 500/5000 [00:00<?, ?it/s]Training:  10%|█         | 500/5000 [00:00<?, ?it/s]Training:  10%|█         | 500/5000 [00:09<?, ?it/s, loss=0.637, lr=2e-5, v_loss=0.637]Training:  10%|█         | 500/5000 [00:10<?, ?it/s, loss=0.676, lr=2e-5, v_loss=0.676]Training:  10%|█         | 500/5000 [00:11<?, ?it/s, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 501/5000 [00:13<16:45:19, 13.41s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 502/5000 [00:17<9:34:35,  7.66s/it, loss=0.794, lr=2e-5, v_loss=0.794] Training:  10%|█         | 503/5000 [00:20<7:09:59,  5.74s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 504/5000 [00:23<6:02:34,  4.84s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 505/5000 [00:27<5:25:39,  4.35s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 506/5000 [00:32<5:42:32,  4.57s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 507/5000 [00:35<5:15:50,  4.22s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 508/5000 [00:39<4:59:05,  3.99s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 509/5000 [00:42<4:47:27,  3.84s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 510/5000 [00:46<4:39:02,  3.73s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 511/5000 [00:50<4:42:22,  3.77s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 512/5000 [00:53<4:37:39,  3.71s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 513/5000 [00:57<4:34:21,  3.67s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 514/5000 [01:00<4:31:40,  3.63s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 515/5000 [01:05<4:56:56,  3.97s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 516/5000 [01:09<4:49:09,  3.87s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 517/5000 [01:13<4:51:15,  3.90s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 518/5000 [01:17<4:51:35,  3.90s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 519/5000 [01:21<4:49:10,  3.87s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 520/5000 [01:24<4:43:18,  3.79s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 521/5000 [01:28<4:39:24,  3.74s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 522/5000 [01:31<4:37:08,  3.71s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 523/5000 [01:35<4:41:10,  3.77s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 524/5000 [01:39<4:38:05,  3.73s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  10%|█         | 525/5000 [01:44<5:08:40,  4.14s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 526/5000 [01:48<4:56:30,  3.98s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 527/5000 [01:51<4:53:01,  3.93s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 528/5000 [01:55<4:46:03,  3.84s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 529/5000 [01:59<4:41:40,  3.78s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 530/5000 [02:02<4:37:52,  3.73s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 531/5000 [02:06<4:35:06,  3.69s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 532/5000 [02:10<4:33:31,  3.67s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 533/5000 [02:13<4:35:08,  3.70s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 534/5000 [02:17<4:33:35,  3.68s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 535/5000 [02:21<4:31:42,  3.65s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 536/5000 [02:24<4:35:15,  3.70s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 537/5000 [02:28<4:35:25,  3.70s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 538/5000 [02:32<4:34:44,  3.69s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 539/5000 [02:35<4:33:15,  3.68s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 540/5000 [02:39<4:32:10,  3.66s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 541/5000 [02:43<4:33:01,  3.67s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 542/5000 [02:46<4:32:26,  3.67s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 543/5000 [02:50<4:31:44,  3.66s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 544/5000 [02:54<4:30:34,  3.64s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 545/5000 [02:57<4:29:58,  3.64s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 546/5000 [03:01<4:29:46,  3.63s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 547/5000 [03:05<4:29:40,  3.63s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 548/5000 [03:08<4:29:40,  3.63s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 549/5000 [03:12<4:29:57,  3.64s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 550/5000 [03:17<4:55:05,  3.98s/it, loss=0.794, lr=2e-5, v_loss=0.794]Training:  11%|█         | 550/5000 [03:17<4:55:05,  3.98s/it, loss=0.735, lr=2e-5, v_loss=0.735]Training:  11%|█         | 550/5000 [03:17<4:55:05,  3.98s/it, loss=0.606, lr=2e-5, v_loss=0.606]Training:  11%|█         | 550/5000 [03:18<4:55:05,  3.98s/it, loss=0.62, lr=2e-5, v_loss=0.62]  Training:  11%|█         | 550/5000 [03:19<4:55:05,  3.98s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█         | 551/5000 [03:20<4:47:02,  3.87s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█         | 552/5000 [03:24<4:41:21,  3.80s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█         | 553/5000 [03:27<4:38:18,  3.76s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█         | 554/5000 [03:31<4:36:45,  3.73s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█         | 555/5000 [03:35<4:35:36,  3.72s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█         | 556/5000 [03:39<4:35:01,  3.71s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█         | 557/5000 [03:42<4:33:18,  3.69s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█         | 558/5000 [03:46<4:36:23,  3.73s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█         | 559/5000 [03:50<4:35:03,  3.72s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█         | 560/5000 [03:54<4:41:34,  3.80s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█         | 561/5000 [03:57<4:37:57,  3.76s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█         | 562/5000 [04:01<4:36:09,  3.73s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█▏        | 563/5000 [04:05<4:34:11,  3.71s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█▏        | 564/5000 [04:08<4:34:13,  3.71s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█▏        | 565/5000 [04:12<4:32:42,  3.69s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█▏        | 566/5000 [04:16<4:31:14,  3.67s/it, loss=0.788, lr=2e-5, v_loss=0.788]Training:  11%|█▏        | 567/5000 [04:19<4:34:55,  3.72s/it, loss=0.788, lr=2e-5, v_loss=0.788]Loading pretrained model LPIPS from /mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/torch_cache/pyiqa/LPIPS_v0.1_vgg-a78928a0.pth
=====> append 105328 data.
Loading pretrained model LPIPS from /mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/torch_cache/pyiqa/LPIPS_v0.1_vgg-a78928a0.pth
=====> append 105328 data.
/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:542: FutureWarning: You are using `torch.load` with `weights_only=False` (the current default value), which uses the default pickle module implicitly. It is possible to construct malicious pickle data which will execute arbitrary code during unpickling (See https://github.com/pytorch/pytorch/blob/main/SECURITY.md#untrusted-models for more details). In a future release, the default value for `weights_only` will be flipped to `True`. This limits the functions that could be executed during unpickling. Arbitrary objects will no longer be allowed to be loaded via this mode unless they are explicitly allowlisted by the user via `torch.serialization.add_safe_globals`. We recommend you start setting `weights_only=True` for any use case where you don't have full control of the loaded file. Please open an issue on GitHub for any issues related to this experimental feature.
  lw_ckpt = torch.load(getattr(args, 'lwdecoder_path', 'preset/ckpts/sd21_lwdecoder.pth'), map_location="cpu")
Loading pretrained model LPIPS from /mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/torch_cache/pyiqa/LPIPS_v0.1_vgg-a78928a0.pth
2026-12-11 19:39:21,547 INFO: Network [LPIPS] is created.
2026-12-11 19:39:21,568 INFO: Metric [LPIPS] is created.
[[34m2026-12-11 19:39:21[0m] ===========> Student parameters: 487985984 (0.488 B)
[[34m2026-12-11 19:39:21[0m] Seed set to 42 (Base 42 + Step 0)
[[34m2026-12-11 19:39:21[0m] ===========> Batch Size Debug Info (DDP):
[[34m2026-12-11 19:39:21[0m]   args.train_batch_size (global) = 16
[[34m2026-12-11 19:39:21[0m]   accelerator.num_processes (total GPUs) = 4
[[34m2026-12-11 19:39:21[0m]   local_batch_size (per GPU) = 4
[[34m2026-12-11 19:39:21[0m]   gradient_accumulation_steps = 2
[[34m2026-12-11 19:39:21[0m]   Effective batch size per GPU = 8
[[34m2026-12-11 19:39:21[0m]   Total effective batch size = 32
[[34m2026-12-11 19:39:21[0m]   Expected total batch size = 32
=====> append 105328 data.
=======> Loading pretrained weights from preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
[Main Model] Loaded weights. Missing keys: 4
=======> Re-initializing EMA from loaded model weights
=======> Optimizer and Scheduler reset. Global step set to 0.
[[34m2026-12-11 19:39:24[0m] ***** Running training *****
[[34m2026-12-11 19:39:24[0m]   Instantaneous batch size per device = 4
[[34m2026-12-11 19:39:24[0m]   Total train batch size (w. parallel, distributed & accumulation) = 16
[[34m2026-12-11 19:39:24[0m]   Gradient Accumulation steps = 2
[[34m2026-12-11 19:39:24[0m]   Total optimization steps = 5000
[[34m2026-12-11 19:39:24[0m]   Number of processes (GPUs) = 4
[[34m2026-12-11 19:39:24[0m]   Number of nodes = 1 (assuming 8 GPUs per node)
[[34m2026-12-11 19:39:24[0m]   Distributed type = MULTI_GPU
[[34m2026-12-11 19:39:24[0m]   ⚠️ DDP uses all-reduce for gradient synchronization
[[34m2026-12-11 19:39:24[0m]   ⚠️ If communication bandwidth is high, communication time can be hidden by computation
[[34m2026-12-11 19:39:24[0m]  EXP = ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm
Steps:   0%|          | 0/5000 [00:00<?, ?it/s]Training:   0%|          | 0/5000 [00:00<?, ?it/s]Training:   0%|          | 0/5000 [00:08<?, ?it/s, loss=0.796, lr=2e-5, v_loss=0.796]Training:   0%|          | 1/5000 [00:11<15:48:46, 11.39s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   0%|          | 2/5000 [00:15<9:54:37,  7.14s/it, loss=0.796, lr=2e-5, v_loss=0.796] Training:   0%|          | 3/5000 [00:17<6:38:05,  4.78s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   0%|          | 4/5000 [00:19<5:18:20,  3.82s/it, loss=0.796, lr=2e-5, v_loss=0.796][rank2]:[W1211 19:39:45.577444952 reducer.cpp:1400] Warning: find_unused_parameters=True was specified in DDP constructor, but did not find any unused parameters in the forward pass. This flag results in an extra traversal of the autograd graph every iteration,  which can adversely affect performance. If your model indeed never has any unused parameters in the forward pass, consider turning this flag off. Note that this warning may be a false positive if your model has flow control causing later iterations to have unused parameters. (function operator())
[rank3]:[W1211 19:39:45.583258706 reducer.cpp:1400] Warning: find_unused_parameters=True was specified in DDP constructor, but did not find any unused parameters in the forward pass. This flag results in an extra traversal of the autograd graph every iteration,  which can adversely affect performance. If your model indeed never has any unused parameters in the forward pass, consider turning this flag off. Note that this warning may be a false positive if your model has flow control causing later iterations to have unused parameters. (function operator())
[rank1]:[W1211 19:39:45.603661345 reducer.cpp:1400] Warning: find_unused_parameters=True was specified in DDP constructor, but did not find any unused parameters in the forward pass. This flag results in an extra traversal of the autograd graph every iteration,  which can adversely affect performance. If your model indeed never has any unused parameters in the forward pass, consider turning this flag off. Note that this warning may be a false positive if your model has flow control causing later iterations to have unused parameters. (function operator())
[rank0]:[W1211 19:39:45.627489961 reducer.cpp:1400] Warning: find_unused_parameters=True was specified in DDP constructor, but did not find any unused parameters in the forward pass. This flag results in an extra traversal of the autograd graph every iteration,  which can adversely affect performance. If your model indeed never has any unused parameters in the forward pass, consider turning this flag off. Note that this warning may be a false positive if your model has flow control causing later iterations to have unused parameters. (function operator())
Training:   0%|          | 5/5000 [00:21<4:25:54,  3.19s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   0%|          | 6/5000 [00:24<3:54:19,  2.82s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   0%|          | 7/5000 [00:26<3:38:47,  2.63s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   0%|          | 8/5000 [00:28<3:24:42,  2.46s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   0%|          | 9/5000 [00:30<3:15:45,  2.35s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   0%|          | 10/5000 [00:32<3:18:51,  2.39s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   0%|          | 11/5000 [00:36<3:48:09,  2.74s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   0%|          | 12/5000 [00:38<3:32:01,  2.55s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   0%|          | 13/5000 [00:40<3:24:56,  2.47s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   0%|          | 14/5000 [00:42<3:12:59,  2.32s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   0%|          | 15/5000 [00:45<3:15:03,  2.35s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   0%|          | 16/5000 [00:47<3:17:04,  2.37s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   0%|          | 17/5000 [00:49<3:12:00,  2.31s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   0%|          | 18/5000 [00:51<3:04:34,  2.22s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   0%|          | 19/5000 [00:54<3:09:57,  2.29s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   0%|          | 20/5000 [00:56<3:06:28,  2.25s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   0%|          | 21/5000 [00:58<3:11:18,  2.31s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   0%|          | 22/5000 [01:01<3:14:43,  2.35s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   0%|          | 23/5000 [01:03<3:10:08,  2.29s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   0%|          | 24/5000 [01:06<3:15:11,  2.35s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   0%|          | 25/5000 [01:08<3:17:40,  2.38s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   1%|          | 26/5000 [01:10<3:12:31,  2.32s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   1%|          | 27/5000 [01:13<3:21:06,  2.43s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   1%|          | 28/5000 [01:15<3:18:41,  2.40s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   1%|          | 29/5000 [01:18<3:20:09,  2.42s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   1%|          | 30/5000 [01:20<3:15:36,  2.36s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   1%|          | 31/5000 [01:22<3:19:05,  2.40s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   1%|          | 32/5000 [01:25<3:14:07,  2.34s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   1%|          | 33/5000 [01:27<3:18:08,  2.39s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   1%|          | 34/5000 [01:29<3:13:18,  2.34s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   1%|          | 35/5000 [01:32<3:17:35,  2.39s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   1%|          | 36/5000 [01:34<3:16:42,  2.38s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   1%|          | 37/5000 [01:36<3:08:55,  2.28s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   1%|          | 38/5000 [01:39<3:12:29,  2.33s/it, loss=0.796, lr=2e-5, v_loss=0.796]Training:   1%|          | 39/5000 [01:41<3:06:22,  2.25s/it, loss=0.796, lr=2e-5, v_loss=0.796]
codex
I found a concrete default-path regression and a restart-fidelity defect. The former is independent of the loop math: the new strict preload assertion rejects the repository’s unchanged upstream config because that config intentionally loads the multi-step checkpoint into an auxiliary-time student, leaving four `r_embedder.*` keys missing. The latter is confirmed by the checkpoint design: optimizer/RNG state is saved, but the shuffled DataLoader cursor and worker crop RNG are not. I’m doing the final line-level pass now and checking that the working tree did not change underneath the review.
exec
/bin/bash -lc "git status --short -- models/lightningdit.py vosr.py train_vosr_distill.py configs/looped tools/make_satext_list.py tests/test_looped.py tests/gpu_zero_fuse_equiv.py
stat -c '%y %n' models/lightningdit.py vosr.py train_vosr_distill.py configs/looped/*.yml tests/test_looped.py tests/gpu_zero_fuse_equiv.py
sha256sum models/lightningdit.py vosr.py train_vosr_distill.py configs/looped/*.yml tests/test_looped.py tests/gpu_zero_fuse_equiv.py
nl -ba train_vosr_distill.py | sed -n '108,176p;343,430p;697,738p;823,912p'
nl -ba models/lightningdit.py | sed -n '340,560p'
nl -ba tests/gpu_zero_fuse_equiv.py | sed -n '26,48p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
 A configs/looped/A_c1.yml
 A configs/looped/A_loop.yml
 A configs/looped/B_c1.yml
 A configs/looped/B_loop.yml
 A configs/looped/C_c1.yml
 A configs/looped/C_loop.yml
 A configs/looped/satext_train_dataset.txt
 M models/lightningdit.py
 A tests/gpu_zero_fuse_equiv.py
 A tests/test_looped.py
 A tools/make_satext_list.py
 M train_vosr_distill.py
 M vosr.py
?? configs/looped/A_loop_rms.yml
2026-12-11 19:24:49.591808248 +0900 models/lightningdit.py
2026-12-11 19:02:56.643783182 +0900 vosr.py
2026-12-11 19:24:49.623808205 +0900 train_vosr_distill.py
2026-12-11 18:52:58.509973333 +0900 configs/looped/A_c1.yml
2026-12-11 18:52:58.473973206 +0900 configs/looped/A_loop.yml
2026-12-11 19:24:49.635808189 +0900 configs/looped/A_loop_rms.yml
2026-12-11 18:43:17.259732740 +0900 configs/looped/B_c1.yml
2026-12-11 18:43:17.255732723 +0900 configs/looped/B_loop.yml
2026-12-11 19:03:04.339655064 +0900 configs/looped/C_c1.yml
2026-12-11 19:03:04.391654205 +0900 configs/looped/C_loop.yml
2026-12-11 19:25:04.011789075 +0900 tests/test_looped.py
2026-12-11 18:39:09.014566365 +0900 tests/gpu_zero_fuse_equiv.py
eec6b5cd7f41a7791c36b0f3752a4dd299e7b625bda645c970ed8c60d95d0300  models/lightningdit.py
4415225b6eb4a74c16b516e26490c15bdf3d4553f1e3bd8d09ee954535079710  vosr.py
2b4e2d45952be67938748918b541861ff6c3faadef37d2f5a78ca092083bc9a2  train_vosr_distill.py
4fb33468d90401a9883e30d7409eb0b992b41f174b281fd6f0234a73caabe691  configs/looped/A_c1.yml
9edd691bdb54a4d5ec16367189555dbe9f65c3a78d85c379a3a33b08ac8f2824  configs/looped/A_loop.yml
51cf63f5044470c4ceada42b415b6b1c8b3785bab29353ebb2fce380867bfc5f  configs/looped/A_loop_rms.yml
5a0777eeb02862457f3e50900542e42106be2398cc1e14bc125e705de37ee1a8  configs/looped/B_c1.yml
def73b68cf1c7a20695f5fa51780e33cba8852a1d93110f699e8d6586fcd5ceb  configs/looped/B_loop.yml
b88e0ef8e3bc074b5eedfafc3696fc0811fd5057a5820b5b95e813fef3fcbe2a  configs/looped/C_c1.yml
4ec8276852e9455d0d2ee6d73f5ba6735c08b90f32e8150dc5fc6b80430a5b7d  configs/looped/C_loop.yml
acea280c023c1ca39169265f9afa2c48228a3322fcc0110ea370ece800459284  tests/test_looped.py
1c0b1d8f4158e1b9dbdccd3a64640db067295351f656d1c213f28ca711c1deab  tests/gpu_zero_fuse_equiv.py
   108	def find_latest_checkpoint(args):
   109	    """
   110	    Resolve checkpoint path and parse global step.
   111	    - If args.resume_ckpt is a .safetensors / .pth file, trace up to find
   112	      the checkpoint-XXXXXXXX directory for accelerator.load_state().
   113	    - Otherwise auto-discover the latest checkpoint directory.
   114	    Returns: (resume_dir, global_step)
   115	    """
   116	    checkpoint_dir = f"{args.output_dir}/checkpoints"
   117	    resume_ckpt = args.resume_ckpt
   118	
   119	    if resume_ckpt is not None and resume_ckpt != "":
   120	        if os.path.isfile(resume_ckpt):
   121	            ckpt_dir, step = _resolve_ckpt_dir(resume_ckpt)
   122	            if ckpt_dir is not None:
   123	                print(f"resume_ckpt file: {resume_ckpt} -> checkpoint dir: {ckpt_dir} (Step {step})")
   124	                return ckpt_dir, step
   125	            else:
   126	                raise ValueError(
   127	                    f"Cannot locate checkpoint-XXXXXXXX directory from: {resume_ckpt}"
   128	                )
   129	        elif os.path.isdir(resume_ckpt):
   130	            try:
   131	                step = int(os.path.basename(os.path.normpath(resume_ckpt)).split("-")[-1])
   132	            except ValueError:
   133	                step = 0
   134	            return resume_ckpt, step
   135	        else:
   136	            print(f"resume_ckpt does not exist: {resume_ckpt}. Will try auto-discovery.")
   137	
   138	    elif os.path.exists(checkpoint_dir):
   139	        subdirs = [d for d in os.listdir(checkpoint_dir) if d.startswith("checkpoint-")]
   140	        if len(subdirs) > 0:
   141	            subdirs.sort(key=lambda x: int(x.split("-")[-1]))
   142	            latest_ckpt_name = subdirs[-1]
   143	            resume_path = os.path.join(checkpoint_dir, latest_ckpt_name)
   144	            
   145	            try:
   146	                ckpt_files = os.listdir(resume_path)
   147	                has_model_file = any(f in ckpt_files for f in ["pytorch_model.bin", "model.safetensors", "pytorch_model.bin.index.json"])
   148	                if not has_model_file:
   149	                    raise ValueError(f"Checkpoint directory missing model files: {resume_path}")
   150	                
   151	                global_step = int(latest_ckpt_name.split("-")[-1])
   152	                print(f"Found latest checkpoint: {resume_path} (Step {global_step})")
   153	                return resume_path, global_step
   154	            except (ValueError, Exception) as e:
   155	                if len(subdirs) >= 2:
   156	                    second_latest_ckpt_name = subdirs[-2]
   157	                    resume_path = os.path.join(checkpoint_dir, second_latest_ckpt_name)
   158	                    try:
   159	                        global_step = int(second_latest_ckpt_name.split("-")[-1])
   160	                        print(f"Latest checkpoint failed ({str(e)}). Using second-latest: {resume_path} (Step {global_step})")
   161	                        return resume_path, global_step
   162	                    except ValueError:
   163	                        global_step = 0
   164	                        print(f"Using second-latest checkpoint: {resume_path} (Step {global_step})")
   165	                        return resume_path, global_step
   166	                else:
   167	                    try:
   168	                        global_step = int(latest_ckpt_name.split("-")[-1])
   169	                    except ValueError:
   170	                        global_step = 0
   171	                    print(f"Warning: latest checkpoint validation failed ({str(e)}), still using: {resume_path} (Step {global_step})")
   172	                    return resume_path, global_step
   173	
   174	    return None, 0
   175	
   176	
   343	LOOPED_DEFAULTS = dict(loss_set='B', loop=False, loop_max_depth=4, lambda_recon=0.5,
   344	                       inloop_eval=True, step_log=None, save_full_state=True,
   345	                       loop_state_norm='none', loop_fuse_lr_mult=1.0)
   346	
   347	
   348	def optimizer_params(model, lr, loop_fuse_lr_mult=1.0):
   349	    """Parameters for the optimizer: model.parameters() exactly as upstream when the multiplier is 1,
   350	    else two groups with loop_fuse.* at lr * loop_fuse_lr_mult."""
   351	    if loop_fuse_lr_mult == 1.0:
   352	        return model.parameters()
   353	    fuse = [p for n, p in model.named_parameters() if n.startswith('loop_fuse.')]
   354	    assert fuse, "loop_fuse_lr_mult != 1 requires loop: true"
   355	    rest = [p for n, p in model.named_parameters() if not n.startswith('loop_fuse.')]
   356	    return [{'params': rest}, {'params': fuse, 'lr': lr * loop_fuse_lr_mult}]
   357	
   358	
   359	def main(config_path, overrides=()):
   360	    
   361	    
   362	    # Load configuration
   363	    import os
   364	    from argparse import Namespace
   365	    config = load_config(config_path)
   366	    for kv in overrides:  # --set key=value (value parsed as YAML)
   367	        k, v = kv.split('=', 1)
   368	        config[k] = yaml.safe_load(v)
   369	    for k, v in LOOPED_DEFAULTS.items():
   370	        config.setdefault(k, v)
   371	    assert config['loss_set'] in ('A', 'B', 'C'), config['loss_set']
   372	    args = Namespace(**config)
   373	    args.report_to = normalize_report_to(getattr(args, "report_to", None))
   374	
   375	
   376	
   377	    if args.train_dataset_config is not None:
   378	        txt_paths, probs = load_dataset_config(args.train_dataset_config)
   379	        args.train_dataset_txt_paths_list = txt_paths
   380	        args.train_dataset_prob_paths_list = probs
   381	
   382	    weak_cond_strength_aelq = f'{args.weak_cond_strength_aelq_list[0]}-{args.weak_cond_strength_aelq_list[1]}'
   383	    cfg_param = f's{args.cfg_scale}-r{args.cfg_ratio}-wc{weak_cond_strength_aelq}'
   384	
   385	    if args.time_dist[0] == 'uniform':
   386	        td = 'uni'
   387	    elif args.time_dist[0] == 'lognorm':
   388	        td = f'ln_{args.time_dist[1]}_{args.time_dist[2]}'
   389	
   390	    resume = '_resume' if args.resume_ckpt is not None else ''
   391	
   392	    downsample_scale = 8
   393	    channel = 4 if args.ae_type == 'sd2' else 16
   394	    args.exp_name = (
   395	        f'ldit_distill_bs{args.train_batch_size*args.gradient_accumulation_steps:03d}'
   396	        f'_{args.ae_type}f{downsample_scale}c{channel}'
   397	        f'_size{args.resolution}'
   398	        f'_ps{args.patch_size}_psr1'
   399	        f'_d{args.dim}'
   400	        f'_b{args.depth}'
   401	        f'_h{args.num_heads}'
   402	        f'_uw{args.u_weight}'
   403	        f'_cfg{cfg_param}'
   404	        f'_ts{args.t_start}e{args.t_end}'
   405	        f'_edr{args.encdim_ratio}'
   406	        f'_td{td}'
   407	        f'_type{args.dataset_type}'
   408	        f'_dist{args.distill_type}'
   409	        f"{resume}"
   410	        f"{args.suffix}"
   411	    )
   412	
   413	                    
   414	    print(f'===> expname is {args.exp_name}')
   415	
   416	    args.output_dir = os.path.join(args.output_dir, args.exp_name)
   417	    if args.step_log and not os.path.isabs(args.step_log):
   418	        args.step_log = os.path.join(args.output_dir, args.step_log)
   419	    
   420	    logging_out_dir = Path(args.output_dir, args.logging_dir)
   421	    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=str(args.logging_dir))
   422	
   423	    accelerator = Accelerator(
   424	            gradient_accumulation_steps=args.gradient_accumulation_steps,
   425	            mixed_precision=args.mixed_precision,
   426	            log_with=args.report_to,
   427	            project_config=accelerator_project_config,
   428	            # loop_fuse is unused on n_loops == 1 steps: let DDP tolerate it (same n_loops on every rank).
   429	            kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)] if args.loop else None,
   430	        )
   697	    model, model_ae, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
   698	        model, model_ae, optimizer, train_dataloader, lr_scheduler
   699	    )
   700	
   701	    
   702	    
   703	    if resume_path:
   704	        global_step = current_step
   705	        if accelerator.is_main_process:
   706	            logger.info(f"Loading state from {resume_path}")
   707	        accelerator.load_state(resume_path)
   708	    elif args.pretrained_ckpt:
   709	        pretrained_path = args.pretrained_ckpt
   710	        if accelerator.is_main_process:
   711	            print(f'=======> Loading pretrained weights from {pretrained_path}')
   712	        
   713	        from safetensors.torch import load_file
   714	
   715	        if pretrained_path.endswith(".safetensors"):
   716	            state_dict = load_file(pretrained_path)
   717	        else:
   718	            state_dict = torch.load(pretrained_path, map_location="cpu")
   719	
   720	        unwrapped_model = accelerator.unwrap_model(model)
   721	        load_msg, skipped_keys = load_model_weights_with_interpolation(accelerator, unwrapped_model, state_dict, model_name="Main Model")
   722	        # rope buffers are deliberately skipped by the loader (deterministic); anything else must match.
   723	        missing = set(load_msg.missing_keys) - {'feat_rope.freqs_cos', 'feat_rope.freqs_sin'}
   724	        expected_missing = {'loop_fuse.weight', 'loop_fuse.bias'} if args.loop else set()
   725	        assert missing == expected_missing and not skipped_keys and not load_msg.unexpected_keys, \
   726	            f"pretrained load mismatch: missing={sorted(missing)} skipped={skipped_keys} unexpected={load_msg.unexpected_keys}"
   727	
   728	        if args.use_ema:
   729	            if accelerator.is_main_process:
   730	                print("=======> Re-initializing EMA from loaded model weights")
   731	            ema.load_state_dict(unwrapped_model.state_dict())
   732	
   733	        global_step = 0
   734	        if accelerator.is_main_process:
   735	            print("=======> Optimizer and Scheduler reset. Global step set to 0.")
   736	    else:
   737	        global_step = 0
   738	        
   823	    gc.disable()
   824	    step_terms, step_t0 = [], time.time()
   825	    
   826	    while global_step < args.max_train_steps:
   827	        epoch += 1
   828	        
   829	        if epoch > 1:
   830	            gc.collect()
   831	            torch.cuda.empty_cache()
   832	            
   833	        for batch in train_dataloader:
   834	
   835	            hq = batch["hq"].to(accelerator.device, non_blocking=True)
   836	            with torch.no_grad():
   837	                _, lq = degradation.degrade_process(hq, resize_bak=True)
   838	                hq, lq = hq*2-1, lq*2-1
   839	
   840	            with torch.no_grad():
   841	                with accelerator.autocast():
   842	                    raw_image = (0.5*lq + 0.5)*255 
   843	                    raw_image_ = preprocess_raw_image(raw_image, args)
   844	                    features, x_norm = unwrapped_venc.forward_with_features(raw_image_)
   845	                    z = [v for k, v in features.items() if k.startswith('layer_')]
   846	                    z[-1] = x_norm
   847	                    z = [z[i] for i in args.layer_dinov2b_list]
   848	                    
   849	            with accelerator.accumulate(model):
   850	                if global_step >= args.max_train_steps:
   851	                    break
   852	                    
   853	                hq_pix = hq  # ground-truth pixels in [-1, 1] (loss sets A/C)
   854	                n_loops = sample_n_loops(args.seed or 0, global_step, args.loop_max_depth) if args.loop else 1
   855	                with torch.no_grad():
   856	                    combined = torch.cat([lq, hq], dim=0)
   857	                    if args.ae_type == 'qwen':
   858	                        combined_latent = (unwrapped_model_ae.encode(combined).latent_dist.sample() - latents_mean) * latents_std
   859	                    elif args.ae_type == 'sd2':
   860	                        combined_latent = unwrapped_model_ae.encode(combined.to(unwrapped_model_ae.dtype)).latent_dist.sample() * unwrapped_model_ae.config.scaling_factor
   861	                    lq, hq = combined_latent.chunk(2, dim=0)
   862	                
   863	                terms = {}
   864	                with accelerator.autocast():
   865	                    if args.loss_set == 'A':
   866	                        loss, terms = vosr.loss_recon_onestep(model, lq, z, hq_pix, decode_fn, lpips_loss_fn, n_loops=n_loops)
   867	                        loss_backward = loss
   868	                    elif args.loss_set == 'C':
   869	                        assert args.distill_type == 'rcgm'
   870	                        loss, loss_backward, terms = vosr.loss_set_c(model, lq, hq, z, model_tea, hq_pix, decode_fn, lpips_loss_fn,
   871	                                                                     n_loops=n_loops, lambda_recon=args.lambda_recon)
   872	                    elif args.distill_type == 'shortcut':
   873	                        assert not args.loop, "looping is implemented for the rcgm loss only"
   874	                        loss, loss_backward = vosr.loss_fm_distill_shortcut_improved(model, lq, hq, z, model_tea=model_tea)
   875	                    elif args.distill_type == 'rcgm':
   876	                        loss, loss_backward, terms = vosr.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea,
   877	                                                                                         n_loops=n_loops, return_terms=True)
   878	                    else:
   879	                        raise ValueError(f"Invalid distill type: {args.distill_type}")
   880	                if args.step_log:
   881	                    step_terms.append({"loss": loss.detach(), **terms})
   882	
   883	                # Backward and optimize
   884	                accelerator.backward(loss_backward)
   885	                
   886	                if accelerator.sync_gradients and args.max_grad_norm > 0:
   887	                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
   888	                
   889	                optimizer.step()
   890	                optimizer.zero_grad(set_to_none=True)
   891	
   892	                if accelerator.sync_gradients:
   893	                    update_ema(ema, accelerator.unwrap_model(model), args.ema_decay)
   894	                    # update_ema(ema, model)
   895	                
   896	            # Checks if the accelerator has performed an optimization step behind the scenes
   897	            if accelerator.sync_gradients:
   898	                lr_scheduler.step()              
   899	                progress_bar.update(1)
   900	                if args.step_log and accelerator.is_main_process:
   901	                    rec = {"step": global_step, "n_loops": n_loops}
   902	                    for k in step_terms[0]:  # mean over accumulation micro-batches (this process)
   903	                        rec[k] = torch.stack([d[k].float() for d in step_terms]).mean().item()
   904	                    now = time.time()
   905	                    rec["sec_per_step"] = now - step_t0
   906	                    rec["max_mem_alloc_gb"] = torch.cuda.max_memory_allocated() / 2**30
   907	                    with open(args.step_log, "a") as f:
   908	                        f.write(json.dumps(rec) + "\n")
   909	                    step_t0 = now
   910	                step_terms = []
   911	                global_step += 1
   912	                if global_step % args.checkpointing_steps == 0 and global_step > 0:
   340	        self,
   341	        input_size=32,
   342	        patch_size=2,
   343	        in_channels=32,
   344	        out_channels=32,
   345	        hidden_size=1152,
   346	        depth=28,
   347	        num_heads=16,
   348	        mlp_ratio=4.0,
   349	        learn_sigma=False,
   350	        use_qknorm=False,
   351	        use_swiglu=False,
   352	        use_rope=False,
   353	        use_rmsnorm=False,
   354	        wo_shift=False,
   355	        use_checkpoint=False,
   356	        z_dims=None,
   357	        encdim_ratio=2, 
   358	        num_fused_layers=1,
   359	        auxiliary_time_cond=False,
   360	        loop_fuse=False,
   361	        loop_state_norm='none',
   362	    ):
   363	        super().__init__()
   364	        self.learn_sigma = learn_sigma
   365	        self.in_channels = in_channels  # lq + zt
   366	        self.out_channels = out_channels
   367	        self.patch_size = patch_size
   368	        self.num_heads = num_heads
   369	        self.use_rope = use_rope
   370	        self.use_rmsnorm = use_rmsnorm
   371	        self.depth = depth
   372	        self.hidden_size = hidden_size
   373	        self.use_checkpoint = use_checkpoint
   374	        self.x_embedder = PatchEmbed(input_size, patch_size, self.in_channels, hidden_size, bias=True, strict_img_size=False)
   375	        self.t_embedder = TimestepEmbedder(hidden_size)
   376	        num_patches = self.x_embedder.num_patches
   377	        # Will use fixed sin-cos embedding:
   378	        # self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)
   379	
   380	        # use rotary position encoding, borrow from EVA
   381	        if self.use_rope:
   382	            half_head_dim = hidden_size // num_heads // 2
   383	            hw_seq_len = input_size // patch_size
   384	            self.feat_rope = VisionRotaryEmbeddingFast(
   385	                dim=half_head_dim,
   386	                pt_seq_len=hw_seq_len,
   387	            )
   388	        else:
   389	            self.feat_rope = None
   390	
   391	        self.t_block = nn.Sequential(
   392	            nn.SiLU(),
   393	            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
   394	        )
   395	
   396	        self.blocks = nn.ModuleList([
   397	            LightningDiTBlock(hidden_size, 
   398	                     num_heads, 
   399	                     mlp_ratio=mlp_ratio, 
   400	                     use_qknorm=use_qknorm, 
   401	                     use_swiglu=use_swiglu, 
   402	                     use_rmsnorm=use_rmsnorm,
   403	                     wo_shift=wo_shift,
   404	                     z_dims=z_dims,
   405	                     num_fused_layers=num_fused_layers,
   406	                     encdim_ratio=encdim_ratio,
   407	                     ) for _ in range(depth)
   408	        ])
   409	        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels, use_rmsnorm=use_rmsnorm)
   410	
   411	        self.z_dims = z_dims
   412	        if self.z_dims is not None:
   413	            self.num_fused_layers = num_fused_layers
   414	            # self.layer_weights = nn.Parameter(torch.zeros(num_fused_layers))
   415	            approx_gelu = lambda: nn.GELU(approximate="tanh")
   416	            self.layer_norm = nn.LayerNorm(self.z_dims)
   417	            self.mlp_ca = Mlp(
   418	                in_features=self.z_dims,
   419	                hidden_features=hidden_size * encdim_ratio,
   420	                out_features=hidden_size,
   421	                act_layer=approx_gelu,
   422	                drop=0
   423	            )
   424	            
   425	        self.auxiliary_time_cond = auxiliary_time_cond
   426	        if auxiliary_time_cond:
   427	            self.r_embedder = TimestepEmbedder(hidden_size)
   428	        else:
   429	            self.r_embedder = None
   430	
   431	        # Looping: zero-initialised Linear(D, D) that feeds the previous pass's final hidden
   432	        # state back into the anchor tokens. Absent by default (exactly upstream).
   433	        self.loop_fuse = nn.Linear(hidden_size, hidden_size) if loop_fuse else None
   434	        # 'rms': fed-back state is RMS-normalised per token (no parameters) before loop_fuse.
   435	        assert loop_state_norm in ('none', 'rms'), loop_state_norm
   436	        self.loop_state_norm = loop_state_norm
   437	
   438	        self.initialize_weights()
   439	        if self.loop_fuse is not None:
   440	            nn.init.zeros_(self.loop_fuse.weight)
   441	            nn.init.zeros_(self.loop_fuse.bias)
   442	
   443	    def initialize_weights(self):
   444	        # Initialize transformer layers:
   445	        def _basic_init(module):
   446	            if isinstance(module, nn.Linear):
   447	                torch.nn.init.xavier_uniform_(module.weight)
   448	                if module.bias is not None:
   449	                    nn.init.constant_(module.bias, 0)
   450	        self.apply(_basic_init)
   451	
   452	        # Initialize (and freeze) pos_embed by sin-cos embedding:
   453	        # pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
   454	        # self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
   455	
   456	        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
   457	        w = self.x_embedder.proj.weight.data
   458	        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
   459	        nn.init.constant_(self.x_embedder.proj.bias, 0)
   460	
   461	        # Initialize label embedding table:
   462	        # nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)
   463	
   464	        # Initialize timestep embedding MLP:
   465	        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
   466	        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
   467	        if self.auxiliary_time_cond:
   468	            nn.init.normal_(self.r_embedder.mlp[0].weight, std=0.02)
   469	            nn.init.normal_(self.r_embedder.mlp[2].weight, std=0.02)
   470	
   471	
   472	        nn.init.normal_(self.t_block[1].weight, std=0.02)
   473	
   474	        # Zero-out output layers:
   475	        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
   476	        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
   477	        nn.init.constant_(self.final_layer.linear.weight, 0)
   478	        nn.init.constant_(self.final_layer.linear.bias, 0)
   479	
   480	    def unpatchify(self, x):
   481	        """
   482	        x: (N, T, patch_size**2 * C)
   483	        imgs: (N, H, W, C)
   484	        """
   485	        c = self.out_channels
   486	        p = self.x_embedder.patch_size[0]
   487	        h = w = int(x.shape[1] ** 0.5)
   488	        assert h * w == x.shape[1]
   489	
   490	        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
   491	        x = torch.einsum('nhwpqc->nchpwq', x)
   492	        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
   493	        return imgs
   494	
   495	    def enable_fused_attn(self):
   496	        for block in self.blocks:
   497	            block.attn.fused_attn = True
   498	            block.cross_attn.fused_attn = True
   499	            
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
    26	m0, m1 = build(False), build(True)
    27	g = torch.Generator(device='cuda').manual_seed(0)
    28	B = 2
    29	x = torch.randn(B, 8, 64, 64, device='cuda', generator=g)
    30	z = [torch.randn(B, 1024, 768, device='cuda', generator=g)]
    31	t = torch.ones(B, device='cuda')
    32	r = torch.zeros(B, device='cuda')
    33	with torch.no_grad():
    34	    for dtype_name, ctx in [('fp32', torch.autocast('cuda', enabled=False)),
    35	                            ('bf16-autocast', torch.autocast('cuda', dtype=torch.bfloat16))]:
    36	        with ctx:
    37	            ref = m0(x, t, r, z).float()
    38	            ref_flex = m0.forward_flexible(x, t, r, z).float()
    39	            for n in (1, 2, 4, 8):
    40	                d = (m1(x, t, r, z, n_loops=n).float() - ref).abs().max().item()
    41	                df = (m1.forward_flexible(x, t, r, z, n_loops=n).float() - ref_flex).abs().max().item()
    42	                print(f'{dtype_name} n_loops={n}: max|diff| forward={d:.3e} forward_flexible={df:.3e} (|ref| max {ref.abs().max().item():.3f})')

exec
/bin/bash -lc "nl -ba models/lightningdit.py | sed -n '535,660p'
nl -ba vosr.py | sed -n '1,25p;125,145p;212,315p'
nl -ba train_vosr_distill.py | sed -n '472,610p;611,700p;912,945p'
nl -ba tests/test_looped.py | sed -n '49,180p;235,315p;346,430p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
     1	import torch
     2	import torch.nn as nn
     3	from einops import rearrange
     4	import numpy as np
     5	import random
     6	import torch.distributions as D
     7	
     8	
     9	def _beta_ratio(size, alpha: float, beta: float, device="cpu"):
    10	    return D.Beta(alpha, beta).sample(size).to(device)
    11	
    12	
    13	def sample_n_loops(seed, step, max_depth):
    14	    """Loop count for one optimizer step: uniform on 1..max_depth, seeded by (seed, step) only.
    15	    Uses its own generator, so it never touches the global python/numpy/torch RNG."""
    16	    return int(np.random.default_rng([int(seed), int(step)]).integers(1, int(max_depth) + 1))
    17	
    18	
    19	def stopgrad(x):
    20	    return x.detach().clone()
    21	
    22	
    23	def _zero_like(x):
    24	    """Create zero tensor(s) matching x, which can be Tensor or list of Tensors."""
    25	    if isinstance(x, (list, tuple)):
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
   212	    def _rcgm_consistency(self, model, rng_state, inp_mixed, lq_mixed, z_t, z_mixed, t, r, t_, r_, v, DELTA_T, RCGM_N, n_loops=1):
   213	        """Compute RCGM consistency loss."""
   214	        torch.cuda.set_rng_state(rng_state)
   215	        u_current = model(inp_mixed, t=t, r=r, z=z_mixed, n_loops=n_loops)
   216	
   217	        with torch.no_grad():
   218	            delta = DELTA_T
   219	            t_m_ = (t_ - delta).clamp(min=r_)
   220	            actual_delta = t_ - t_m_
   221	            z_t_m = z_t - v * actual_delta
   222	
   223	            z_cur = z_t_m
   224	            Ft_tar = torch.zeros_like(z_t)
   225	            for step_i in range(RCGM_N):
   226	                frac_start = step_i / RCGM_N
   227	                frac_end = (step_i + 1) / RCGM_N
   228	                t_step_ = t_m_ * (1 - frac_start) + r_ * frac_start
   229	                t_next_ = t_m_ * (1 - frac_end) + r_ * frac_end
   230	                dt = t_step_ - t_next_
   231	
   232	                torch.cuda.set_rng_state(rng_state)
   233	                inp_step = torch.cat([lq_mixed, z_cur], dim=1)
   234	                v_step = model(inp_step, t=t_step_.reshape(-1), r=t_next_.reshape(-1), z=z_mixed, n_loops=n_loops)
   235	
   236	                z_cur = z_cur - dt * v_step
   237	                Ft_tar = Ft_tar + v_step * dt
   238	
   239	            d = (t_ - r_).clamp(min=1e-6)
   240	            near_mask = (t_ < (r_ + delta + 1e-6))
   241	            cof_l = torch.where(near_mask, torch.ones_like(t_), d / delta)
   242	            cof_r = torch.where(near_mask, 1.0 / d, torch.ones_like(t_) / delta)
   243	
   244	            correction = (u_current.detach() * cof_l - Ft_tar * cof_r) - v
   245	            correction = correction.clamp(min=-1.0, max=1.0)
   246	            rcgm_target = u_current.detach() - correction
   247	
   248	        u_loss = ((u_current - stopgrad(rcgm_target)) ** 2).mean()
   249	        return u_loss
   250	
   251	    def loss_fm_distill_rcgm_improved(self, model, lq, hq, z=None, model_tea=None, n_loops=1, return_terms=False):
   252	        B, device = hq.size(0), hq.device
   253	        DELTA_T = getattr(self.args, 'rcgm_delta_t', 0.01)
   254	        RCGM_N = getattr(self.args, 'rcgm_n_steps', 2)
   255	        t, r = self.sample_t_r_v1(B, device)
   256	        t_ = rearrange(t, "b -> b 1 1 1")
   257	        r_ = rearrange(r, "b -> b 1 1 1")
   258	
   259	        cond_strength_aelq = torch.sigmoid(torch.randn(B, device=device) * self.args.cond_strength_aelq_list[1] + self.args.cond_strength_aelq_list[0])
   260	        cond_strength_aelq = rearrange(cond_strength_aelq, "b -> b 1 1 1")
   261	
   262	        eps = torch.randn_like(lq)
   263	        _, lq_weak, lq_noised, lq_mixed, z_weak, z_noised, z_mixed = self._prepare_cfg_conditions_distill(B, device, lq, z, cond_strength_aelq)
   264	
   265	        z_t = (1 - t_) * hq + t_ * eps
   266	        v_target = eps - hq
   267	        inp_mixed = torch.cat([lq_mixed, z_t], dim=1)
   268	
   269	        v = self._teacher_target(model, model_tea, t, t_, lq_noised, lq_weak, z_t, z_noised, z_weak, z_mixed, v_target)
   270	
   271	        rng_state = torch.cuda.get_rng_state()
   272	        v_current = model(inp_mixed, t=t, r=t, z=z_mixed, n_loops=n_loops)
   273	        v_loss = ((v_current - v) ** 2).mean()
   274	
   275	        u_loss = self._rcgm_consistency(model, rng_state, inp_mixed, lq_mixed, z_t, z_mixed, t, r, t_, r_, v, DELTA_T, RCGM_N, n_loops=n_loops)
   276	
   277	        loss = v_loss + self.u_weight * u_loss
   278	        if return_terms:
   279	            return loss, loss, {"v_loss": v_loss.detach(), "u_loss": u_loss.detach()}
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
   472	    # Teacher: multi-step flow matching, same architecture as student, no auxiliary_time_cond
   473	    model_tea = None if args.loss_set == 'A' else LightningDiT(
   474	        input_size=args.resolution // 8,
   475	        patch_size=args.patch_size,
   476	        in_channels=2*base_channel,
   477	        out_channels=base_channel,
   478	        hidden_size=args.dim,
   479	        depth=args.depth,
   480	        num_heads=args.num_heads,
   481	        mlp_ratio=args.mlp_ratio,
   482	        z_dims=args.enc_dim,
   483	        encdim_ratio=args.encdim_ratio,
   484	        auxiliary_time_cond=False,
   485	        use_qknorm=args.use_qknorm,
   486	        use_swiglu=args.use_swiglu,
   487	        use_rope=args.use_rope,
   488	        use_rmsnorm=args.use_rmsnorm,
   489	        wo_shift=args.wo_shift,
   490	        num_fused_layers=len(args.layer_dinov2b_list), 
   491	    )
   492	
   493	    tea_ckpt_path = getattr(args, 'teacher_ckpt', None)
   494	    if tea_ckpt_path is not None and model_tea is not None:
   495	        from safetensors.torch import load_file as _load_file
   496	        if tea_ckpt_path.endswith(".safetensors"):
   497	            tea_state_dict = _load_file(tea_ckpt_path)
   498	        else:
   499	            tea_state_dict = torch.load(tea_ckpt_path, map_location="cpu")
   500	        load_model_weights_with_interpolation(accelerator, model_tea, tea_state_dict, model_name="Teacher Model")
   501	        if accelerator.is_main_process:
   502	            print(f'=======> Loaded teacher weights from {tea_ckpt_path}')
   503	    
   504	    if model_tea is not None:
   505	        model_tea = model_tea.to(accelerator.device)
   506	        model_tea.eval()
   507	        requires_grad(model_tea, False)
   508	
   509	    if accelerator.is_main_process and model_tea is not None:
   510	        tea_total_params = sum(p.numel() for p in model_tea.parameters())
   511	        logger.info(f"===========> Teacher parameters: {tea_total_params} ({tea_total_params / 1e9:.3f} B)")
   512	
   513	    # Student: with auxiliary_time_cond
   514	    model = LightningDiT(
   515	        input_size=args.resolution // 8,
   516	        patch_size=args.patch_size,
   517	        in_channels=2*base_channel,
   518	        out_channels=base_channel,
   519	        hidden_size=args.dim,
   520	        depth=args.depth,
   521	        num_heads=args.num_heads,
   522	        mlp_ratio=args.mlp_ratio,
   523	        z_dims=args.enc_dim,
   524	        encdim_ratio=args.encdim_ratio,
   525	        auxiliary_time_cond=True,
   526	        use_qknorm=args.use_qknorm,
   527	        use_swiglu=args.use_swiglu,
   528	        use_rope=args.use_rope,
   529	        use_rmsnorm=args.use_rmsnorm,
   530	        wo_shift=args.wo_shift,
   531	        num_fused_layers=len(args.layer_dinov2b_list), 
   532	        loop_fuse=args.loop,
   533	        loop_state_norm=args.loop_state_norm,
   534	    )
   535	
   536	    # Sets A/C: frozen light decoder (as in inference_vosr_onestep.py) and LPIPS-VGG loss.
   537	    # Built before set_seed, so their init-time RNG draws do not affect data/noise pairing.
   538	    decode_fn = lpips_loss_fn = None
   539	    if args.loss_set in ('A', 'C'):
   540	        assert args.ae_type == 'sd2', "loss sets A/C use the SD2 light decoder"
   541	        from models.light_decoder import LightDecoder
   542	        lw_ckpt = torch.load(getattr(args, 'lwdecoder_path', 'preset/ckpts/sd21_lwdecoder.pth'), map_location="cpu")
   543	        dec_config = lw_ckpt["config"]
   544	        light_decoder = LightDecoder(
   545	            in_channels=dec_config["in_channels"],
   546	            out_channels=dec_config["out_channels"],
   547	            block_out_channels=tuple(dec_config["block_out_channels"]),
   548	            layers_per_block=dec_config["layers_per_block"],
   549	        )
   550	        light_decoder.load_state_dict(lw_ckpt["model_state_dict"])
   551	        light_decoder = light_decoder.to(accelerator.device).eval()
   552	        requires_grad(light_decoder, False)
   553	        ae_scaling_factor = model_ae.config.scaling_factor
   554	        decode_fn = lambda zl: light_decoder(zl / ae_scaling_factor)  # same as tiled_vae.decode_latent, without clamp
   555	        lpips_loss_fn = pyiqa.create_metric('lpips-vgg', device=accelerator.device, as_loss=True)
   556	        lpips_loss_fn.eval()
   557	        requires_grad(lpips_loss_fn, False)
   558	
   559	    total_params = sum(p.numel() for p in model.parameters())
   560	    total_params_in_billion = total_params / 1e9
   561	    if accelerator.is_main_process:
   562	        logger.info(f"===========> Student parameters: {total_params} ({total_params_in_billion:.3f} B)")
   563	
   564	    model.train()
   565	
   566	    def unwrap_model(model):
   567	        model = accelerator.unwrap_model(model)
   568	        return model
   569	
   570	    # Optimizer creation
   571	    params_to_optimize = optimizer_params(model, args.learning_rate, args.loop_fuse_lr_mult)
   572	
   573	    if args.use_8bit_adam:
   574	        try:
   575	            import bitsandbytes as bnb
   576	        except ImportError:
   577	            raise ImportError(
   578	                "To use 8-bit Adam, please install the bitsandbytes library: `pip install bitsandbytes`."
   579	            )
   580	
   581	        optimizer_class = bnb.optim.AdamW8bit
   582	    else:
   583	        optimizer_class = torch.optim.AdamW
   584	
   585	    optimizer = optimizer_class(
   586	            params_to_optimize,
   587	            lr=args.learning_rate,
   588	            betas=(args.adam_beta1, args.adam_beta2),
   589	            weight_decay=args.adam_weight_decay,
   590	            eps=args.adam_epsilon,
   591	        )
   592	
   593	    lr_scheduler = get_scheduler(
   594	        args.lr_scheduler,
   595	        optimizer=optimizer,
   596	        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
   597	        num_training_steps=args.max_train_steps * accelerator.num_processes,
   598	        num_cycles=args.lr_num_cycles,
   599	        # power=args.lr_power,
   600	    )
   601	
   602	    weight_dtype = torch.float32
   603	    if accelerator.mixed_precision == "fp16":
   604	        weight_dtype = torch.float16
   605	    elif accelerator.mixed_precision == "bf16":
   606	        weight_dtype = torch.bfloat16
   607	
   608	    degradation = RealESRGAN_degradation('params_realsr.yml', device=accelerator.device)
   609	    
   610	
   611	    global_step = 0
   612	
   613	    resume_path, current_step = find_latest_checkpoint(args)
   614	    
   615	    if args.seed is not None:
   616	        seed_to_use = args.seed + current_step
   617	        set_seed(seed_to_use)
   618	        if accelerator.is_main_process:
   619	            logger.info(f"Seed set to {seed_to_use} (Base {args.seed} + Step {current_step})")
   620	    
   621	    local_batch_size = int(args.train_batch_size // accelerator.num_processes)
   622	    
   623	    if accelerator.is_main_process:
   624	        logger.info(f"===========> Batch Size Debug Info (DDP):")
   625	        logger.info(f"  args.train_batch_size (global) = {args.train_batch_size}")
   626	        logger.info(f"  accelerator.num_processes (total GPUs) = {accelerator.num_processes}")
   627	        logger.info(f"  local_batch_size (per GPU) = {local_batch_size}")
   628	        logger.info(f"  gradient_accumulation_steps = {args.gradient_accumulation_steps}")
   629	        logger.info(f"  Effective batch size per GPU = {local_batch_size * args.gradient_accumulation_steps}")
   630	        logger.info(f"  Total effective batch size = {local_batch_size * accelerator.num_processes * args.gradient_accumulation_steps}")
   631	        logger.info(f"  Expected total batch size = {args.train_batch_size * args.gradient_accumulation_steps}")
   632	        if local_batch_size * accelerator.num_processes * args.gradient_accumulation_steps != args.train_batch_size * args.gradient_accumulation_steps:
   633	            logger.warning(f"  ⚠️ WARNING: Batch size mismatch! This may cause training issues.")
   634	    
   635	    num_workers = args.dataloader_num_workers
   636	    prefetch_factor = 4 if args.dataloader_num_workers > 0 else None
   637	    
   638	    # Create dataset
   639	    if args.dataset_type == 'txt':
   640	        train_dataset = TxtPairDataset(split='train', args=args)
   641	        train_dataloader = DataLoader(
   642	            train_dataset,
   643	            batch_size=local_batch_size,
   644	            shuffle=True,
   645	            num_workers=num_workers,
   646	            pin_memory=True,
   647	            drop_last=True,
   648	            persistent_workers=True if num_workers > 0 else False,
   649	            prefetch_factor=prefetch_factor
   650	        )
   651	    elif args.dataset_type == 'webdataset':
   652	        from dataloaders.realsr_dataset import build_webdataset_pipeline
   653	        train_dataset = build_webdataset_pipeline(args, split='train')
   654	        
   655	        train_dataloader = DataLoader(
   656	            train_dataset,
   657	            batch_size=local_batch_size,
   658	            shuffle=False,  # IterableDataset
   659	            num_workers=args.dataloader_num_workers,
   660	            pin_memory=True,
   661	            drop_last=True,
   662	            persistent_workers=True if args.dataloader_num_workers > 0 else False,
   663	            prefetch_factor=4,
   664	            collate_fn=filter_collate_fn,
   665	        )
   666	    
   667	    
   668	
   669	    if accelerator.is_main_process:
   670	        # logger.info(f"Dataset contains {len(train_dataset):,} images")
   671	        to_tensor = transforms.ToTensor()             # [0,1]
   672	        to_pil    = transforms.ToPILImage()
   673	
   674	
   675	    vosr = VOSR(
   676	        u_weight=args.u_weight,
   677	        time_dist=args.time_dist,
   678	        cfg_ratio=args.cfg_ratio,
   679	        cfg_scale=args.cfg_scale,
   680	        interp_type=args.interp_type,
   681	        a=args.a,
   682	        b=args.b,
   683	        accelerator=accelerator,
   684	        t_start=args.t_start,
   685	        t_end=args.t_end,
   686	        args=args
   687	    )
   688	    
   689	
   690	    if args.use_ema:
   691	        ema = copy.deepcopy(model)
   692	        ema = ema.to(accelerator.device)
   693	        requires_grad(ema, False)
   694	        ema.eval()
   695	        accelerator.register_for_checkpointing(ema)
   696	
   697	    model, model_ae, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
   698	        model, model_ae, optimizer, train_dataloader, lr_scheduler
   699	    )
   700	
   912	                if global_step % args.checkpointing_steps == 0 and global_step > 0:
   913	                    accelerator.wait_for_everyone()
   914	                    gc.collect()
   915	                    torch.cuda.empty_cache()
   916	                    ckpt_dir = f"{checkpoint_dir}/checkpoint-{global_step:08d}"
   917	                    
   918	                    if args.save_full_state:
   919	                        accelerator.save_state(ckpt_dir)
   920	                    
   921	                    if accelerator.is_main_process:
   922	                        import threading
   923	                        
   924	                        unwrapped_model = accelerator.unwrap_model(model)
   925	                        model_state_cpu = {k: v.cpu().clone() for k, v in unwrapped_model.state_dict().items()}
   926	                        ema_state_cpu = {k: v.cpu().clone() for k, v in ema.state_dict().items()} if args.use_ema else None
   927	                        
   928	                        def save_clean_weights(model_state, ema_state, save_dir):
   929	                            os.makedirs(save_dir, exist_ok=True)
   930	                            clean_model_dir = f"{save_dir}/clean_weights"
   931	                            os.makedirs(clean_model_dir, exist_ok=True)
   932	                            
   933	                            save_file(model_state, f"{clean_model_dir}/model.safetensors")
   934	                            if ema_state is not None:
   935	                                save_file(ema_state, f"{clean_model_dir}/ema_model.safetensors")
   936	                        
   937	                        save_thread = threading.Thread(
   938	                            target=save_clean_weights, 
   939	                            args=(model_state_cpu, ema_state_cpu, ckpt_dir),
   940	                            daemon=False  # avoid thread killed mid-write on process exit
   941	                        )
   942	                        save_thread.start()
   943	                        
   944	                    accelerator.wait_for_everyone()
   945	                    torch.cuda.empty_cache()
    49	def test_default_model_has_no_loop_fuse_and_upstream_keys():
    50	    m0, m1 = _models()
    51	    assert m0.loop_fuse is None
    52	    assert not any(k.startswith("loop_fuse") for k in m0.state_dict())
    53	    assert set(m1.state_dict()) - set(m0.state_dict()) == {"loop_fuse.weight", "loop_fuse.bias"}
    54	    assert torch.count_nonzero(m1.loop_fuse.weight) == 0 and torch.count_nonzero(m1.loop_fuse.bias) == 0
    55	
    56	
    57	def test_upstream_state_dict_load_missing_keys():
    58	    m0, _ = _models()
    59	    looped = LightningDiT(**KW, loop_fuse=True)
    60	    msg = looped.load_state_dict(m0.state_dict(), strict=False)
    61	    assert sorted(msg.missing_keys) == ["loop_fuse.bias", "loop_fuse.weight"] and not msg.unexpected_keys
    62	    plain = LightningDiT(**KW)
    63	    msg = plain.load_state_dict(m0.state_dict(), strict=False)
    64	    assert not msg.missing_keys and not msg.unexpected_keys
    65	
    66	
    67	@pytest.mark.parametrize("flexible", [False, True])
    68	def test_zero_fuse_equivalence(flexible):
    69	    m0, m1 = _models()
    70	    m0.eval(), m1.eval()
    71	    x, t, r, z = _inputs()
    72	    with torch.no_grad():
    73	        f0 = m0.forward_flexible if flexible else m0.forward
    74	        f1 = m1.forward_flexible if flexible else m1.forward
    75	        ref = f0(x, t, r, z)
    76	        for n in (1, 2, 3, 4, 8):
    77	            assert torch.equal(f1(x, t, r, z, n_loops=n), ref)
    78	
    79	
    80	@pytest.mark.parametrize("flexible", [False, True])
    81	def test_nonzero_fuse_changes_output_only_for_two_or_more_loops(flexible):
    82	    m0, m1 = _models()
    83	    nn.init.normal_(m1.loop_fuse.weight, std=0.1)
    84	    nn.init.normal_(m1.loop_fuse.bias, std=0.1)
    85	    x, t, r, z = _inputs()
    86	    with torch.no_grad():
    87	        f1 = m1.forward_flexible if flexible else m1.forward
    88	        ref = m0(x, t, r, z)
    89	        assert torch.equal(f1(x, t, r, z, n_loops=1), ref)
    90	        for n in (2, 3):
    91	            assert (f1(x, t, r, z, n_loops=n) - ref).abs().max() > 1e-4
    92	
    93	
    94	def test_n_loops_without_loop_fuse_raises():
    95	    m0, _ = _models()
    96	    x, t, r, z = _inputs()
    97	    with pytest.raises(ValueError):
    98	        m0(x, t, r, z, n_loops=2)
    99	    with pytest.raises(ValueError):
   100	        m0.forward_flexible(x, t, r, z, n_loops=2)
   101	
   102	
   103	def _record_block_grad_mode(model):
   104	    seen = []
   105	    blk = model.blocks[0]
   106	    orig = blk.forward
   107	
   108	    def wrapped(*a, **k):
   109	        seen.append(torch.is_grad_enabled())
   110	        return orig(*a, **k)
   111	    blk.forward = wrapped
   112	    return seen
   113	
   114	
   115	@pytest.mark.parametrize("use_checkpoint", [False, True])
   116	def test_gradient_only_through_last_pass(use_checkpoint):
   117	    _, m1 = _models()
   118	    m1.use_checkpoint = use_checkpoint
   119	    nn.init.normal_(m1.loop_fuse.weight, std=0.1)
   120	    seen = _record_block_grad_mode(m1)
   121	    x, t, r, z = _inputs()
   122	    out = m1(x, t, r, z, n_loops=3)
   123	    # checkpoint(use_reentrant=True) runs the block forward under no_grad, then re-runs it in backward
   124	    if not use_checkpoint:
   125	        assert seen == [False, False, True]
   126	    else:
   127	        assert seen == [False, False, False]
   128	    out.square().mean().backward()
   129	    if use_checkpoint:
   130	        assert seen[-1] is True  # recomputation in backward happens for the last pass only
   131	        assert len(seen) == 4
   132	    assert m1.loop_fuse.weight.grad is not None and m1.loop_fuse.weight.grad.abs().sum() > 0
   133	    assert m1.x_embedder.proj.weight.grad.abs().sum() > 0
   134	
   135	    # the gradient equals that of a manual "previous passes detached" computation
   136	    g_loop = {n: p.grad.clone() for n, p in m1.named_parameters() if p.grad is not None}
   137	    m1.zero_grad(set_to_none=True)
   138	    with torch.no_grad():
   139	        _, passes = m1(x, t, r, z, n_loops=2, return_passes=True)
   140	    h_prev = passes["hidden"][-1]
   141	    orig_fuse = m1.loop_fuse.forward
   142	    calls = []
   143	
   144	    def fuse_from_fixed_h(h):
   145	        calls.append(1)
   146	        return orig_fuse(h_prev)
   147	    m1.loop_fuse.forward = fuse_from_fixed_h
   148	    out2 = m1(x, t, r, z, n_loops=2)  # pass 2 input = x0 + loop_fuse(h_prev of the 3-loop run)
   149	    m1.loop_fuse.forward = orig_fuse
   150	    torch.testing.assert_close(out2, out.detach(), rtol=0, atol=1e-6)
   151	    out2.square().mean().backward()
   152	    for n, g in g_loop.items():
   153	        torch.testing.assert_close(m1.get_parameter(n).grad, g, rtol=1e-5, atol=1e-7)
   154	
   155	
   156	def test_no_grad_respected():
   157	    _, m1 = _models()
   158	    seen = _record_block_grad_mode(m1)
   159	    x, t, r, z = _inputs()
   160	    with torch.no_grad():
   161	        out = m1(x, t, r, z, n_loops=3)
   162	    assert seen == [False, False, False] and not out.requires_grad
   163	
   164	
   165	def test_return_passes():
   166	    _, m1 = _models()
   167	    nn.init.normal_(m1.loop_fuse.weight, std=0.1)
   168	    x, t, r, z = _inputs()
   169	    out, passes = m1(x, t, r, z, n_loops=3, return_passes=True)
   170	    assert len(passes["hidden"]) == 3 and len(passes["outputs"]) == 3
   171	    assert all(not h.requires_grad for h in passes["hidden"] + passes["outputs"])
   172	    assert out.requires_grad
   173	    torch.testing.assert_close(passes["outputs"][-1], out.detach())
   174	    with torch.no_grad():
   175	        for k in (1, 2):
   176	            torch.testing.assert_close(passes["outputs"][k - 1], m1(x, t, r, z, n_loops=k))
   177	
   178	
   179	def test_sample_onestep_explicit_noise_and_n_loops():
   180	    _, m1 = _models()
   235	@pytest.mark.parametrize("loss_set", ["A", "B", "C"])
   236	@pytest.mark.parametrize("n_loops", [1, 3])
   237	def test_loss_sets_forward_backward_and_n_loops(loss_set, n_loops):
   238	    torch.manual_seed(0)
   239	    _, student = _models()
   240	    nn.init.normal_(student.loop_fuse.weight, std=0.01)
   241	    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
   242	    s_log, t_log = [], []
   243	    s, te = Recorder(student, s_log), Recorder(tea, t_log)
   244	    vosr = _vosr()
   245	    dec, lpips_fn = _decoder_and_lpips()
   246	    B = 2
   247	    lq, hq = torch.randn(B, 4, 8, 8), torch.randn(B, 4, 8, 8)
   248	    z = [torch.randn(B, 16, 32)]
   249	    gt = torch.rand(B, 3, 16, 16) * 2 - 1          # decoder upsamples 2x in this tiny config
   250	    decode_fn = lambda zl: dec(zl / 0.18215)
   251	    if loss_set == "A":
   252	        loss, terms = vosr.loss_recon_onestep(s, lq, z, gt, decode_fn, lpips_fn, n_loops=n_loops)
   253	        assert set(terms) == {"recon_mse", "recon_lpips"}
   254	        assert len(s_log) == 1 and not t_log
   255	    elif loss_set == "B":
   256	        loss, _, terms = vosr.loss_fm_distill_rcgm_improved(s, lq, hq, z, model_tea=te, n_loops=n_loops, return_terms=True)
   257	        assert set(terms) == {"v_loss", "u_loss"}
   258	        assert len(s_log) == 4  # v call, u call, 2 rollout calls
   259	    else:
   260	        loss, _, terms = vosr.loss_set_c(s, lq, hq, z, te, gt, decode_fn, lpips_fn, n_loops=n_loops, lambda_recon=0.5)
   261	        assert {"v_loss", "u_loss", "recon_mse", "recon_lpips", "loss_a", "loss_b"} <= set(terms)
   262	        torch.testing.assert_close(loss.detach(), terms["loss_b"] + 0.5 * terms["loss_a"])
   263	        assert len(s_log) == 5
   264	    assert s_log == [n_loops] * len(s_log)
   265	    assert all(v == "absent" for v in t_log)        # teacher never gets n_loops
   266	    assert torch.isfinite(loss)
   267	    loss.backward()
   268	    assert student.x_embedder.proj.weight.grad.abs().sum() > 0
   269	    if n_loops > 1:
   270	        assert student.loop_fuse.weight.grad.abs().sum() > 0
   271	    assert all(p.grad is None for p in tea.parameters())
   272	    assert all(p.grad is None for p in dec.parameters())
   273	
   274	
   275	def test_rcgm_default_call_unchanged_signature():
   276	    # upstream call shape still works and returns (loss, loss)
   277	    _, student = _models()
   278	    vosr = _vosr()
   279	    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
   280	    out = vosr.loss_fm_distill_rcgm_improved(student, torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8),
   281	                                             [torch.randn(2, 16, 32)], model_tea=tea)
   282	    assert len(out) == 2 and out[0] is out[1]
   283	
   284	
   285	def test_set_a_gradient_reaches_student_not_decoder():
   286	    torch.manual_seed(0)
   287	    _, student = _models()
   288	    dec, lpips_fn = _decoder_and_lpips()
   289	    vosr = _vosr()
   290	    lq = torch.randn(2, 4, 8, 8)
   291	    loss, _ = vosr.loss_recon_onestep(student, lq, [torch.randn(2, 16, 32)], torch.rand(2, 3, 16, 16) * 2 - 1,
   292	                                      lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=1)
   293	    loss.backward()
   294	    assert student.final_layer.linear.weight.grad.abs().sum() > 0
   295	    assert student.blocks[0].attn.qkv.weight.grad.abs().sum() > 0
   296	    assert all(p.grad is None for p in dec.parameters())
   297	    assert student.loop_fuse.weight.grad is None   # unused at n_loops == 1
   298	
   299	
   300	# ---------------- loop-count sampler ----------------
   301	
   302	def test_sampler_deterministic_uniform_and_isolated():
   303	    st = (random.getstate(), np.random.get_state(), torch.get_rng_state())
   304	    a = [sample_n_loops(42, s, 4) for s in range(4000)]
   305	    b = [sample_n_loops(42, s, 4) for s in range(4000)]
   306	    assert a == b
   307	    assert random.getstate() == st[0]
   308	    assert all(np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y
   309	               for x, y in zip(np.random.get_state(), st[1]))
   310	    assert torch.equal(torch.get_rng_state(), st[2])
   311	    assert set(a) == {1, 2, 3, 4}
   312	    counts = np.bincount(a, minlength=5)[1:]
   313	    assert np.all(np.abs(counts / len(a) - 0.25) < 0.03), counts
   314	    assert [sample_n_loops(43, s, 4) for s in range(200)] != a[:200]
   315	    assert all(sample_n_loops(42, s, 1) == 1 for s in range(50))
   346	def test_ddp_unused_loop_fuse_with_find_unused_parameters():
   347	    import torch.multiprocessing as mp
   348	    seq = [sample_n_loops(42, s, 2) for s in range(4)]
   349	    assert 1 in seq and 2 in seq  # the run exercises both an unused and a used loop_fuse step
   350	    ctx = mp.get_context("spawn")
   351	    q = ctx.Queue()
   352	    procs = [ctx.Process(target=_ddp_worker, args=(r, 2, 29511, True, q)) for r in range(2)]
   353	    [p.start() for p in procs]
   354	    [p.join(120) for p in procs]
   355	    res = sorted(q.get(timeout=10) for _ in procs)
   356	    assert all(s == "ok" and same for _, s, same in res), res
   357	
   358	
   359	# ---------------- loop_state_norm / loop_fuse_lr_mult ----------------
   360	
   361	def _models_rms(seed=0):
   362	    m0, _ = _models(seed)
   363	    m_rms = LightningDiT(**KW, loop_fuse=True, loop_state_norm="rms")
   364	    m_rms.load_state_dict(m0.state_dict(), strict=False)
   365	    return m0, m_rms
   366	
   367	
   368	@pytest.mark.parametrize("flexible", [False, True])
   369	def test_rms_zero_fuse_equivalence(flexible):
   370	    m0, m_rms = _models_rms()
   371	    x, t, r, z = _inputs()
   372	    with torch.no_grad():
   373	        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
   374	        f = m_rms.forward_flexible if flexible else m_rms
   375	        for n in (1, 2, 4):
   376	            assert torch.equal(f(x, t, r, z, n_loops=n), ref)
   377	
   378	
   379	def test_rms_changes_output_only_with_nonzero_fuse_and_two_or_more_loops():
   380	    _, m_none = _models()
   381	    _, m_rms = _models_rms()
   382	    for m in (m_none, m_rms):
   383	        torch.manual_seed(5)
   384	        nn.init.normal_(m.loop_fuse.weight, std=0.1)
   385	        nn.init.normal_(m.loop_fuse.bias, std=0.1)
   386	    x, t, r, z = _inputs()
   387	    with torch.no_grad():
   388	        assert torch.equal(m_rms(x, t, r, z, n_loops=1), m_none(x, t, r, z, n_loops=1))
   389	        for n in (2, 3):
   390	            assert (m_rms(x, t, r, z, n_loops=n) - m_none(x, t, r, z, n_loops=n)).abs().max() > 1e-4
   391	        # the fused input is the RMS-normalised state
   392	        _, p = m_rms(x, t, r, z, n_loops=2, return_passes=True)
   393	        h = p["hidden"][0]
   394	        hn = m_rms._loop_state(h)
   395	        torch.testing.assert_close(hn.pow(2).mean(-1), torch.ones_like(hn[..., 0]), rtol=1e-4, atol=1e-4)
   396	        assert torch.equal(m_none._loop_state(h), h)
   397	    with pytest.raises(AssertionError):
   398	        LightningDiT(**KW, loop_fuse=True, loop_state_norm="layer")
   399	
   400	
   401	def test_rms_gradient_only_last_pass():
   402	    _, m = _models_rms()
   403	    nn.init.normal_(m.loop_fuse.weight, std=0.1)
   404	    seen = _record_block_grad_mode(m)
   405	    x, t, r, z = _inputs()
   406	    m(x, t, r, z, n_loops=3).square().mean().backward()
   407	    assert seen == [False, False, True]
   408	    assert m.loop_fuse.weight.grad.abs().sum() > 0
   409	
   410	
   411	def test_optimizer_param_groups():
   412	    from train_vosr_distill import optimizer_params
   413	    _, m = _models()
   414	    # default: exactly model.parameters() -> one group, as upstream
   415	    opt = torch.optim.AdamW(optimizer_params(m, 2e-5, 1.0), lr=2e-5)
   416	    assert len(opt.param_groups) == 1 and len(opt.param_groups[0]["params"]) == len(list(m.parameters()))
   417	    opt = torch.optim.AdamW(optimizer_params(m, 2e-5, 0.1), lr=2e-5)
   418	    assert len(opt.param_groups) == 2
   419	    assert opt.param_groups[0]["lr"] == 2e-5 and opt.param_groups[1]["lr"] == pytest.approx(2e-6)
   420	    ids = {id(p) for p in opt.param_groups[1]["params"]}
   421	    assert ids == {id(m.loop_fuse.weight), id(m.loop_fuse.bias)}
   422	    assert len(opt.param_groups[0]["params"]) + 2 == len(list(m.parameters()))
   423	    # the scheduler scales each group from its own base lr
   424	    from diffusers.optimization import get_scheduler
   425	    sch = get_scheduler("constant_with_warmup", optimizer=opt, num_warmup_steps=0, num_training_steps=10)
   426	    sch.step()
   427	    assert sch.get_last_lr() == pytest.approx([2e-5, 2e-6])
   428	    m0, _ = _models()
   429	    with pytest.raises(AssertionError):
   430	        optimizer_params(m0, 2e-5, 0.1)

codex
Reviewed the on-disk snapshot including both new options. `loop_state_norm` supports `none`/`rms`; the untracked `A_loop_rms.yml` uses `rms`. `loop_fuse_lr_mult` is implemented with default `1.0`; no reviewed config sets a non-default multiplier.

## Findings

### TR-01 — MAJOR — New strict loading breaks the unchanged upstream default

Evidence: the default remains `loop=False` ([train_vosr_distill.py:343](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:343)), but non-looped loading now requires no missing keys after excluding RoPE ([train_vosr_distill.py:720](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:720)). The unchanged upstream config loads `VOSR_0.5B_ms` ([VOSR_0.5B.yml:92](/mnt/sde/hyunbin/LoopedVOSR/VOSR/configs/train_yml/one_step/VOSR_0.5B.yml:92)) into a student constructed with `auxiliary_time_cond=True` ([train_vosr_distill.py:513](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:513)). I inspected both released checkpoint headers: `VOSR_0.5B_ms` lacks exactly the four `r_embedder.mlp.{0,2}.{weight,bias}` keys present in `VOSR_0.5B_os`.

Failure scenario: running the original upstream config with none of the new keys reaches the assertion with those four missing keys and aborts before training. This violates the requirement that absent new keys preserve upstream behavior.

Smallest fix: enforce the exact `loop_fuse.*` missing-key assertion only for looped student initialization, or make the allowed baseline missing-key set checkpoint-aware. Preserve upstream permissive loading for ordinary non-looped configs.

### TR-02 — MAJOR — Resume does not restore the data/crop position

Evidence: training uses a normal shuffled, multi-worker DataLoader ([train_vosr_distill.py:638](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:638)); the Accelerator is created without a stateful DataLoader configuration ([train_vosr_distill.py:423](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:423)). Resume loads model/optimizer/RNG state ([train_vosr_distill.py:703](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:703)), but no epoch or consumed-microbatch offset is retained, and training immediately starts a new `for batch in train_dataloader` iteration ([train_vosr_distill.py:826](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:826)). Random crops also use worker-local Python RNG ([realsr_dataset.py:43](/mnt/sde/hyunbin/LoopedVOSR/VOSR/dataloaders/realsr_dataset.py:43)).

Failure scenario: checkpoint 2500 occurs mid-epoch. After interruption, step 2500 resumes with a new shuffled permutation and restarted worker crop streams, while CUDA noise resumes from the saved state. Samples, degradations, and noise are therefore rematched differently. If only one member of a loop/control pair is resumed, pairing is lost.

Smallest fix: use Accelerate’s stateful DataLoader support and checkpoint its state, or persist epoch plus microbatch offset and resume through a deterministic sampler while consuming skipped worker batches. Add an interrupted-versus-uninterrupted equivalence test.

### TR-03 — MAJOR — The `_resume` naming trap remains

Evidence: any non-`None` `resume_ckpt`, including `""`, adds `_resume` to the experiment name ([train_vosr_distill.py:390](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:390)), changing the checkpoint root at [train_vosr_distill.py:416](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:416). Explicit paths are always preferred over auto-discovery ([train_vosr_distill.py:119](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:119)).

Failure scenario: `resume_ckpt: ""` searches the new `_resume` tree, finds no previous checkpoint, and starts over. With an explicit checkpoint, continuation writes to a second experiment tree; rerunning the same command reloads the originally pinned checkpoint rather than the newer continuation.

Smallest fix: do not include resume state in experiment identity. Keep the original output directory, and define whether an explicit checkpoint is a one-time lower bound or a permanently pinned state.

### TR-04 — MINOR — Step losses are main-rank-local, not global-batch losses

Evidence: only the main process writes the record, and values are explicitly averaged over “this process” ([train_vosr_distill.py:900](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:900)).

Failure scenario: on four ranks with different local examples, `step_log.jsonl` reports rank 0’s microbatch mean rather than the loss corresponding to the global batch whose gradients were averaged. Training curves can therefore be misleading.

Smallest fix: have every rank reduce each accumulated term with `accelerator.reduce(..., reduction="mean")`, then let the main rank write it.

### TR-05 — MINOR — The GPU equivalence check cannot fail

Evidence: the script calculates differences but only prints them ([gpu_zero_fuse_equiv.py:33](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_zero_fuse_equiv.py:33)); there is no assertion or nonzero exit.

Failure scenario: a bf16/GPU regression producing a large zero-fuse difference still exits successfully.

Smallest fix: assert exact equality where required, or assert an explicitly justified tolerance for each forward variant and loop depth.

## Verified correct

- The shared loop embeds anchor/time/DINO once, detaches non-final passes, preserves outer `no_grad`, and leaves gradient paths through final-pass anchor, conditioning, DINO projection, and `loop_fuse` ([lightningdit.py:535](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:535)).
- A direct tiny-model comparison against `git show HEAD:models/lightningdit.py` produced bit-identical default outputs and gradients.
- Zero-initialized fusion, `n_loops > 1` validation, `forward_flexible`, and RMS zero-fuse equivalence are implemented correctly.
- Set B passes the same `n_loops` to both gradient calls and all rollout calls, preserves CUDA RNG resets, and never loops the teacher ([vosr.py:212](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:212)).
- Set A uses pure noise at `(1,0)`, clean LQ latent/full DINO features, `z_hat = eps-u`, float32 light decoding, `[-1,1]` pixel MSE, and `[0,1]` LPIPS-VGG; decoder and LPIPS parameters are frozen ([vosr.py:282](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:282), [train_vosr_distill.py:536](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:536)).
- Set C adds one extra A call with the same loop count and correct λ scaling ([vosr.py:301](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:301)).
- Loop-count sampling is isolated from global RNG, rank-independent, and constant across accumulation microbatches because it is keyed by unchanged `global_step` ([vosr.py:13](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:13), [train_vosr_distill.py:853](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:853)).
- EMA contains `loop_fuse`; clean raw/EMA weights and populated `args.json` are saved.
- All six requested pilot configs have the correct loss/loop pairing, unique output roots, EMA 0.999, and effective global batch 32. The seventh RMS config also has batch 32.
- The core isolated loop/loss checks passed 25 tests; a real four-forward RCGM DDP smoke test also completed for loop counts 1 and 2. The repository’s unmodified pytest command could not collect in the current default shell because its installed dependency environment lacks `fairscale` and has an incompatible `diffusers` stack.

G2T-R1-VERDICT-M4X9: FINDINGS
tokens used
202,157
Reviewed the on-disk snapshot including both new options. `loop_state_norm` supports `none`/`rms`; the untracked `A_loop_rms.yml` uses `rms`. `loop_fuse_lr_mult` is implemented with default `1.0`; no reviewed config sets a non-default multiplier.

## Findings

### TR-01 — MAJOR — New strict loading breaks the unchanged upstream default

Evidence: the default remains `loop=False` ([train_vosr_distill.py:343](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:343)), but non-looped loading now requires no missing keys after excluding RoPE ([train_vosr_distill.py:720](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:720)). The unchanged upstream config loads `VOSR_0.5B_ms` ([VOSR_0.5B.yml:92](/mnt/sde/hyunbin/LoopedVOSR/VOSR/configs/train_yml/one_step/VOSR_0.5B.yml:92)) into a student constructed with `auxiliary_time_cond=True` ([train_vosr_distill.py:513](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:513)). I inspected both released checkpoint headers: `VOSR_0.5B_ms` lacks exactly the four `r_embedder.mlp.{0,2}.{weight,bias}` keys present in `VOSR_0.5B_os`.

Failure scenario: running the original upstream config with none of the new keys reaches the assertion with those four missing keys and aborts before training. This violates the requirement that absent new keys preserve upstream behavior.

Smallest fix: enforce the exact `loop_fuse.*` missing-key assertion only for looped student initialization, or make the allowed baseline missing-key set checkpoint-aware. Preserve upstream permissive loading for ordinary non-looped configs.

### TR-02 — MAJOR — Resume does not restore the data/crop position

Evidence: training uses a normal shuffled, multi-worker DataLoader ([train_vosr_distill.py:638](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:638)); the Accelerator is created without a stateful DataLoader configuration ([train_vosr_distill.py:423](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:423)). Resume loads model/optimizer/RNG state ([train_vosr_distill.py:703](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:703)), but no epoch or consumed-microbatch offset is retained, and training immediately starts a new `for batch in train_dataloader` iteration ([train_vosr_distill.py:826](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:826)). Random crops also use worker-local Python RNG ([realsr_dataset.py:43](/mnt/sde/hyunbin/LoopedVOSR/VOSR/dataloaders/realsr_dataset.py:43)).

Failure scenario: checkpoint 2500 occurs mid-epoch. After interruption, step 2500 resumes with a new shuffled permutation and restarted worker crop streams, while CUDA noise resumes from the saved state. Samples, degradations, and noise are therefore rematched differently. If only one member of a loop/control pair is resumed, pairing is lost.

Smallest fix: use Accelerate’s stateful DataLoader support and checkpoint its state, or persist epoch plus microbatch offset and resume through a deterministic sampler while consuming skipped worker batches. Add an interrupted-versus-uninterrupted equivalence test.

### TR-03 — MAJOR — The `_resume` naming trap remains

Evidence: any non-`None` `resume_ckpt`, including `""`, adds `_resume` to the experiment name ([train_vosr_distill.py:390](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:390)), changing the checkpoint root at [train_vosr_distill.py:416](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:416). Explicit paths are always preferred over auto-discovery ([train_vosr_distill.py:119](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:119)).

Failure scenario: `resume_ckpt: ""` searches the new `_resume` tree, finds no previous checkpoint, and starts over. With an explicit checkpoint, continuation writes to a second experiment tree; rerunning the same command reloads the originally pinned checkpoint rather than the newer continuation.

Smallest fix: do not include resume state in experiment identity. Keep the original output directory, and define whether an explicit checkpoint is a one-time lower bound or a permanently pinned state.

### TR-04 — MINOR — Step losses are main-rank-local, not global-batch losses

Evidence: only the main process writes the record, and values are explicitly averaged over “this process” ([train_vosr_distill.py:900](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:900)).

Failure scenario: on four ranks with different local examples, `step_log.jsonl` reports rank 0’s microbatch mean rather than the loss corresponding to the global batch whose gradients were averaged. Training curves can therefore be misleading.

Smallest fix: have every rank reduce each accumulated term with `accelerator.reduce(..., reduction="mean")`, then let the main rank write it.

### TR-05 — MINOR — The GPU equivalence check cannot fail

Evidence: the script calculates differences but only prints them ([gpu_zero_fuse_equiv.py:33](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_zero_fuse_equiv.py:33)); there is no assertion or nonzero exit.

Failure scenario: a bf16/GPU regression producing a large zero-fuse difference still exits successfully.

Smallest fix: assert exact equality where required, or assert an explicitly justified tolerance for each forward variant and loop depth.

## Verified correct

- The shared loop embeds anchor/time/DINO once, detaches non-final passes, preserves outer `no_grad`, and leaves gradient paths through final-pass anchor, conditioning, DINO projection, and `loop_fuse` ([lightningdit.py:535](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:535)).
- A direct tiny-model comparison against `git show HEAD:models/lightningdit.py` produced bit-identical default outputs and gradients.
- Zero-initialized fusion, `n_loops > 1` validation, `forward_flexible`, and RMS zero-fuse equivalence are implemented correctly.
- Set B passes the same `n_loops` to both gradient calls and all rollout calls, preserves CUDA RNG resets, and never loops the teacher ([vosr.py:212](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:212)).
- Set A uses pure noise at `(1,0)`, clean LQ latent/full DINO features, `z_hat = eps-u`, float32 light decoding, `[-1,1]` pixel MSE, and `[0,1]` LPIPS-VGG; decoder and LPIPS parameters are frozen ([vosr.py:282](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:282), [train_vosr_distill.py:536](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:536)).
- Set C adds one extra A call with the same loop count and correct λ scaling ([vosr.py:301](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:301)).
- Loop-count sampling is isolated from global RNG, rank-independent, and constant across accumulation microbatches because it is keyed by unchanged `global_step` ([vosr.py:13](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:13), [train_vosr_distill.py:853](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:853)).
- EMA contains `loop_fuse`; clean raw/EMA weights and populated `args.json` are saved.
- All six requested pilot configs have the correct loss/loop pairing, unique output roots, EMA 0.999, and effective global batch 32. The seventh RMS config also has batch 32.
- The core isolated loop/loss checks passed 25 tests; a real four-forward RCGM DDP smoke test also completed for loop counts 1 and 2. The repository’s unmodified pytest command could not collect in the current default shell because its installed dependency environment lacks `fairscale` and has an incompatible `diffusers` stack.

G2T-R1-VERDICT-M4X9: FINDINGS
