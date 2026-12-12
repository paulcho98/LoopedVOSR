OpenAI Codex v0.175.0
--------
workdir: /mnt/sde/hyunbin/LoopedVOSR
model: gpt-5.6-sol
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 01a2646a-8d6b-7053-b7c6-b5db43b75666
--------
user
You are doing a LIGHT SANITY PASS on an experiment plan. This is not an adversarial design review.

Read:
- /mnt/sde/hyunbin/LoopedVOSR/plan.md  (section 11 overrides earlier sections where they conflict)
- the upstream code in /mnt/sde/hyunbin/LoopedVOSR/VOSR at commit 516f292. Implementers may have uncommitted edits in progress in that working tree; ignore them and judge the plan against upstream using `git -C /mnt/sde/hyunbin/LoopedVOSR/VOSR show HEAD:<path>`.
- dataset locations named in section 11.1 (you may list directories to confirm they exist and count files).

Report ONLY these three classes of problem:
1. Existence-class errors: anything the plan names (functions, files, flags, config keys, dataset paths, checkpoint names, library calls) that does not exist, or that behaves differently from what the plan states about it.
2. Internal contradictions inside the plan.
3. Requirements that cannot be implemented as stated.

Do NOT propose design improvements, alternative experiments, extra controls, or statistical refinements. Do not review literature claims in section 3. Checkpoints are still downloading, so absence of files under VOSR/preset/ckpts is not a finding.

Format: at most 10 findings, most severe first. For each: an id (F1, F2, ...), the plan section it concerns, the evidence as file:line or a command result, and one sentence on the consequence. If there are none, say so.

Finish with a final line that begins with the token `G1R1-VERDICT-K7Q2:` followed by a space and exactly one word, PASS or FINDINGS.

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll check the plan against the committed upstream tree only, treating §11 as authoritative, and limit the report to the three requested problem classes. I’ll also verify the named dataset directories and counts, while ignoring checkpoint download state.
exec
/bin/bash -lc 'nl -ba plan.md' in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 0ms:
     1	# Looped VOSR: experiment plan
     2	
     3	Written 2026-12-11 as a brief for an implementing agent. Verify the items in section 9 before building anything.
     4	
     5	## 1. Goal
     6	
     7	Test whether looping a one-step restoration transformer improves restoration quality, and under which training loss.
     8	
     9	"Looping" here means re-applying the model's transformer blocks several times in one forward pass, with the previous pass's hidden state fed back and the original input tokens re-injected on every pass. It is the recipe LoopMap used to convert a pretrained feed-forward 3D reconstruction model. It is not loop closure and not extra sampling steps.
    10	
    11	**Base model:** VOSR-0.5B one-step (`VOSR_0.5B_os`).
    12	
    13	**Hypothesis:** two to four passes improve fidelity (PSNR, SSIM, LPIPS, DISTS) over a single-pass model trained with the same loss, steps and data, without a large drop in no-reference scores.
    14	
    15	**The comparison that counts:** looped model against a single-pass control fine-tuned identically. Comparison against the released checkpoint alone proves nothing, because fine-tuning itself moves the metrics.
    16	
    17	## 2. Evidence labels
    18	
    19	Every claim below carries one of these:
    20	
    21	- **[code]** read directly in VOSR's source on 2026-12-11.
    22	- **[paper-auto]** taken from the paper through an automated page reader. Headline numbers cross-checked; individual table cells not checked against the PDF.
    23	- **[second-hand]** from another session's literature summary. Not checked.
    24	- **[mine]** my inference or proposal.
    25	
    26	## 3. Where the design comes from
    27	
    28	| Finding | Source | Consequence for this plan |
    29	|---|---|---|
    30	| At matched training, 4 looped passes scored 67.6 pose AUC@5 against 59.7 for one pass and 62.1 for a 4×-deeper single pass. | LoopMap ablation table [paper-auto] | Iteration can beat added depth. Include a deeper untied control. |
    31	| Without re-injecting the input, accuracy collapsed to 21.7 at 32 passes (67.7 with it). | LoopMap [paper-auto] | Re-inject the input tokens on every pass. |
    32	| A single linear fusion layer, initialised so the first pass equals the pretrained model, beat gated and cross-attention fusion (68.0 vs 64.7–65.3). | LoopMap [paper-auto] | Zero-initialised linear fusion. |
    33	| Training with a random depth of 1–4, gradients only through the last pass, cost +0.9% memory and +5.7% time, within one point of full unrolling. Maximum depth 4 was best of 2–5. | LoopMap [paper-auto] | Random-depth training, maximum depth 4. |
    34	| Looping only the last layer or only the heads gained nothing. Replaying from the middle layer nearly matched the full loop (67.5 vs 68.0) at about 54% of the compute. | LoopMap [paper-auto] | Loop the block stack, not the head. Loop span is an ablation. |
    35	| Of LoopMap's 21-point headline gain, about 11.7 came from post-training and 9.3 from looping. | My arithmetic on LoopMap's main table [mine] | Same-loss single-pass control is mandatory. |
    36	| Most of the gain arrived by 4 passes on small problems. | LoopMap [paper-auto] | Evaluate at 1, 2, 4 and 8 passes. |
    37	| A stable loop needed: no step index, input re-injection, state normalisation, gradient-free warm-up passes. Removing any one collapsed accuracy at 1,024 passes. | Solv3R ablation [paper-auto] | No pass-index conditioning. State normalisation is an ablation. |
    38	| A loop conditioned on a fixed step schedule collapsed beyond its trained step count (76.5, 0.0, 0.0 at 16, 128, 1,024). | Déjà View, as measured by Solv3R [paper-auto] | Same. |
    39	| Supervising only the final output cost 2.64 dB when run to twice the trained iterations; supervising every iteration cost 0.15 dB. | LoopMR, arXiv ID inferred [second-hand] | Random depth supervises every exit in expectation. Test 8 passes for stability. |
    40	| Applying the model's own output head to each block's hidden state shows whether the output is still changing at the last block. | Depth as Time in One-Step Generative Models, Sec. 3.1 [paper-auto] | Stage 0 probe. |
    41	| One-step regression on ground truth alone gives the blurry average. OSEDiff without its distribution term: PSNR 25.42 vs 25.15, MUSIQ 65.23 vs 69.09. | Standard result; OSEDiff ablation [second-hand] | Loss set A needs a perceptual term and will trade no-reference scores for fidelity. |
    42	| One-step transformers trained with reconstruction plus perceptual losses and no teacher exist (DOVE, SANA-SR). Papers that continue training OSEDiff drop its distillation term. | [second-hand] | Loss set A has precedent. |
    43	| TinySR halves the depth of a one-step SR transformer by pruning. | [second-hand], quality cost unknown | Depth may not be the limit. Run the probe before training. |
    44	
    45	**Main risk [mine]:** LoopMap's task has one correct answer and its gain has a structural cause (information spreads about one view-graph hop per layer). Restoration has many valid answers and no obvious equivalent. A null result is plausible.
    46	
    47	## 4. VOSR facts
    48	
    49	- **Paper:** "VOSR: A Vision-Only Generative Model for Image Super-Resolution", CVPR 2026, arXiv 2604.03225. [paper-auto]
    50	- **Code and weights:** github.com/cswry/VOSR (Apache-2.0), huggingface.co/CSWRY/VOSR. Training and distillation scripts are released. Training data is not. [paper-auto]
    51	- **Checkpoints needed:** `VOSR_0.5B_os` (student) and `VOSR_0.5B_ms` (25-step teacher).
    52	- **Architecture, 0.5B:** 28 blocks, width 1024, patch size 2, SD2.1 VAE (4 latent channels), 1,024 tokens at 512². No skip connections between blocks. [paper-auto]
    53	- **Forward pass, `LightningDiT.forward`:** [code]
    54	  1. `x_embedder` patch-embeds `cat([lq, z_t])`.
    55	  2. Time conditioning `c = t_embedder(t) + r_embedder(r) * (t - r)`, then `c0 = t_block(c)`.
    56	  3. DINOv2 tokens go through `layer_norm` and `mlp_ca` once and are cross-attended in every block.
    57	  4. All blocks run in sequence, then `final_layer(x, c)` and `unpatchify`.
    58	- **One-step inference, `VOSR.sample_onestep`:** `z = randn`, then `z = z - (t_cur - t_next) * model(cat([lq, z]), t_cur, t_next, dino)`. One step is t=1, r=0. The same function runs 2 or 4 steps. [code]
    59	- **Distillation loss, `VOSR.loss_fm_distill_rcgm_improved`:** [code]
    60	  - `z_t = (1 - t)·hq + t·eps`, a noised ground-truth latent.
    61	  - `_teacher_target`: the frozen teacher runs twice at `z_t` (full condition; weak condition with scaled-down LQ and zeroed DINOv2 features), combined as `v = v_weak + omega·(v_cond − v_weak)`.
    62	  - Velocity term: `MSE(student(z_t, t, r=t), v)`.
    63	  - Consistency term, `_rcgm_consistency`: the student's jump t→r must match one step of 0.01 along `v` plus the frozen student's own two sub-jumps to r. Weight `u_weight` = 1.
    64	  - The teacher is never sampled end to end.
    65	- **Released recipe:** 50K steps, global batch 32, learning rate 2e-5, AdamW, EMA 0.9999, all transformer parameters trained, student initialised from the teacher. [paper-auto] GPU count and hours are not stated. The released YAML differs from the paper (`max_train_steps: 100001`, different batch size), so set these explicitly.
    66	- **Reference metrics for `VOSR_0.5B_os`:** [paper-auto]
    67	
    68	| Benchmark | PSNR | SSIM | LPIPS | DISTS | MUSIQ |
    69	|---|---|---|---|---|---|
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
   210	- **Deciding benchmarks:** SA-Text test lv1, lv2, lv3 (1,000 pairs each: `satext_test_level_deg/lv{1,2,3}` 128² against `satext/test` 512²) and Real-Text (849 pairs, `real_text/{LQ,HQ}`), all under `/mnt/nvme1n1/unit_dataset`. Seven image metrics, no OCR metric.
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

exec
/bin/bash -lc 'git -C VOSR rev-parse HEAD && git -C VOSR ls-tree -r --name-only HEAD' in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 0ms:
516f292b99cf23c76fdc33351e86dc4f97711fe8
.gitignore
LICENSE
README.md
assets/logo.png
assets/montage_13x10_256px.jpg
assets/overview.jpg
assets/vis_comp.jpg
assets/vosr_comparison_figure.png
configs/train_txt/train_dataset_tar.txt
configs/train_txt/train_dataset_txt.txt
configs/train_yml/multi_step/VOSR_0.5B.yml
configs/train_yml/multi_step/VOSR_1.4B.yml
configs/train_yml/one_step/VOSR_0.5B.yml
configs/train_yml/one_step/VOSR_1.4B.yml
dataloaders/params_realsr.yml
dataloaders/realesrgan_gpu.py
dataloaders/realsr_dataset.py
inference_vosr.py
inference_vosr_onestep.py
models/__init__.py
models/light_decoder.py
models/lightningdit.py
models/pos_embed.py
models/qwenimage_vae2d.py
models/rmsnorm.py
models/swiglu_ffn.py
preset/datasets/inp_data/Nikon_024_LR4.png
requirements.txt
tiled_vae.py
train_vosr.py
train_vosr_distill.py
vosr.py

codex
The repository is at the exact requested commit. I’m now tracing the committed model, inference, distillation, configuration, data-loader, and dependency code, then I’ll reconcile those findings specifically against §11’s overrides.
exec
/bin/bash -lc 'git show HEAD:inference_vosr_onestep.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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

exec
/bin/bash -lc 'git show HEAD:models/lightningdit.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc 'git show HEAD:train_vosr_distill.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	"""
     2	Lightning DiT's codes are built from original DiT & SiT.
     3	(https://github.com/facebookresearch/DiT; https://github.com/willisma/SiT)
     4	It demonstrates that a advanced DiT together with advanced diffusion skills
     5	could also achieve a very promising result with 1.35 FID on ImageNet 256 generation.
     6	
     7	Enjoy everyone, DiT strikes back!
     8	
     9	by Maple (Jingfeng Yao) from HUST-VL
    10	"""
    11	
    12	import os
    13	import math
    14	import numpy as np
    15	
    16	import torch
    17	import torch.nn as nn
    18	import torch.nn.functional as F
    19	from torch.utils.checkpoint import checkpoint
    20	
    21	from timm.models.vision_transformer import PatchEmbed, Mlp
    22	from .swiglu_ffn import SwiGLUFFN 
    23	from .pos_embed import VisionRotaryEmbeddingFast
    24	from .rmsnorm import RMSNorm
    25	
    26	
    27	
    28	class MultiHeadCrossAttention(nn.Module):
    29	    def __init__(self, d_model, num_heads, attn_drop=0.0, proj_drop=0.0, qk_norm=False, fused_attn: bool = True, **block_kwargs):
    30	        super().__init__()
    31	        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
    32	
    33	        self.d_model = d_model
    34	        self.num_heads = num_heads
    35	        self.head_dim = d_model // num_heads
    36	        self.scale = self.head_dim ** -0.5  
    37	        self.fused_attn = fused_attn
    38	
    39	        self.q_linear = nn.Linear(d_model, d_model)
    40	        self.k_linear = nn.Linear(d_model, d_model)
    41	        self.v_linear = nn.Linear(d_model, d_model)
    42	        
    43	        self.attn_drop = nn.Dropout(attn_drop)
    44	        self.proj = nn.Linear(d_model, d_model)
    45	        self.proj_drop = nn.Dropout(proj_drop)
    46	
    47	        if qk_norm:
    48	            self.q_norm = RMSNorm(self.head_dim)
    49	            self.k_norm = RMSNorm(self.head_dim)
    50	        else:
    51	            self.q_norm = nn.Identity()
    52	            self.k_norm = nn.Identity()
    53	
    54	    def forward(self, x, cond, mask=None):
    55	        B, N, C = x.shape
    56	        B_cond, N_cond, _ = cond.shape
    57	
    58	        q = self.q_linear(x)
    59	        k = self.k_linear(cond)
    60	        v = self.v_linear(cond)
    61	
    62	
    63	        q = q.view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
    64	        k = k.view(B_cond, N_cond, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
    65	        v = v.view(B_cond, N_cond, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
    66	        
    67	    
    68	        q = self.q_norm(q)
    69	        k = self.k_norm(k)
    70	
    71	
    72	        if self.fused_attn:
    73	            x = F.scaled_dot_product_attention(
    74	                q, k, v, 
    75	                attn_mask=None, 
    76	                dropout_p=self.attn_drop.p if self.training else 0.0
    77	            )
    78	        else:
    79	            q = q * self.scale
    80	            attn = q @ k.transpose(-2, -1)
    81	            attn = attn.softmax(dim=-1)
    82	            attn = self.attn_drop(attn)
    83	            x = attn @ v
    84	
    85	
    86	        x = x.permute(0, 2, 1, 3).contiguous().view(B, N, C)
    87	
    88	        x = self.proj(x)
    89	        x = self.proj_drop(x)
    90	
    91	        return x
    92	
    93	
    94	
    95	
    96	
    97	@torch.compile
    98	def modulate_adasin(x, shift, scale):
    99	    if shift is None:
   100	        return x * (1 + scale.unsqueeze(1))
   101	    return x * (1 + scale) + shift
   102	@torch.compile
   103	def modulate(x, shift, scale):
   104	    if shift is None:
   105	        return x * (1 + scale.unsqueeze(1))
   106	    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
   107	
   108	class Attention(nn.Module):
   109	    """
   110	    Attention module of LightningDiT.
   111	    """
   112	    def __init__(
   113	        self,
   114	        dim: int,
   115	        num_heads: int = 8,
   116	        qkv_bias: bool = False,
   117	        qk_norm: bool = False,
   118	        attn_drop: float = 0.,
   119	        proj_drop: float = 0.,
   120	        norm_layer: nn.Module = nn.LayerNorm,
   121	        fused_attn: bool = True,
   122	        use_rmsnorm: bool = False,
   123	    ) -> None:
   124	        super().__init__()
   125	        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
   126	        
   127	        self.num_heads = num_heads
   128	        self.head_dim = dim // num_heads
   129	        self.scale = self.head_dim ** -0.5
   130	        self.fused_attn = fused_attn
   131	        
   132	        if use_rmsnorm:
   133	            norm_layer = RMSNorm
   134	            
   135	        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
   136	        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
   137	        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
   138	        self.attn_drop = nn.Dropout(attn_drop)
   139	        self.proj = nn.Linear(dim, dim)
   140	        self.proj_drop = nn.Dropout(proj_drop)
   141	        
   142	    def forward(self, x: torch.Tensor, rope=None) -> torch.Tensor:
   143	        B, N, C = x.shape
   144	        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
   145	        q, k, v = qkv.unbind(0)
   146	        q, k = self.q_norm(q), self.k_norm(k)
   147	        
   148	        if rope is not None:
   149	            q = rope(q)
   150	            k = rope(k)
   151	
   152	        if self.fused_attn:
   153	            x = F.scaled_dot_product_attention(
   154	                q, k, v,
   155	                dropout_p=self.attn_drop.p if self.training else 0.,
   156	            )
   157	        else:
   158	            q = q * self.scale
   159	            attn = q @ k.transpose(-2, -1)
   160	            attn = attn.softmax(dim=-1)
   161	            attn = self.attn_drop(attn)
   162	            x = attn @ v
   163	
   164	        x = x.transpose(1, 2).reshape(B, N, C)
   165	        x = self.proj(x)
   166	        x = self.proj_drop(x)
   167	        return x
   168	
   169	
   170	class TimestepEmbedder(nn.Module):
   171	    """
   172	    Embeds scalar timesteps into vector representations.
   173	    Same as DiT.
   174	    """
   175	    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256) -> None:
   176	        super().__init__()
   177	        self.frequency_embedding_size = frequency_embedding_size
   178	        self.mlp = nn.Sequential(
   179	            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
   180	            nn.SiLU(),
   181	            nn.Linear(hidden_size, hidden_size, bias=True),
   182	        )
   183	
   184	    @staticmethod
   185	    def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
   186	        """
   187	        Create sinusoidal timestep embeddings.
   188	        Args:
   189	            t: A 1-D Tensor of N indices, one per batch element. These may be fractional.
   190	            dim: The dimension of the output.
   191	            max_period: Controls the minimum frequency of the embeddings.
   192	        Returns:
   193	            An (N, D) Tensor of positional embeddings.
   194	        """
   195	        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
   196	        half = dim // 2
   197	        freqs = torch.exp(
   198	            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
   199	        ).to(device=t.device)
   200	        
   201	        args = t[:, None].float() * freqs[None]
   202	        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
   203	        
   204	        if dim % 2:
   205	            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
   206	            
   207	        return embedding
   208	    
   209	    # @torch.compile
   210	    def forward(self, t: torch.Tensor) -> torch.Tensor:
   211	        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
   212	        t_emb = self.mlp(t_freq)
   213	        return t_emb
   214	
   215	
   216	class LightningDiTBlock(nn.Module):
   217	    """
   218	    Lightning DiT Block. We add features including: 
   219	    - ROPE
   220	    - QKNorm 
   221	    - RMSNorm
   222	    - SwiGLU
   223	    - No shift AdaLN.
   224	    Not all of them are used in the final model, please refer to the paper for more details.
   225	    """
   226	    def __init__(
   227	        self,
   228	        hidden_size,
   229	        num_heads,
   230	        mlp_ratio=4.0,
   231	        use_qknorm=False,
   232	        use_swiglu=False, 
   233	        use_rmsnorm=False,
   234	        wo_shift=False,
   235	        z_dims=None,
   236	        num_fused_layers=1,
   237	        encdim_ratio=2,
   238	        **block_kwargs
   239	    ):
   240	        super().__init__()
   241	        # Initialize normalization layers
   242	        if not use_rmsnorm:
   243	            self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
   244	            self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
   245	        else:
   246	            self.norm1 = RMSNorm(hidden_size)
   247	            self.norm2 = RMSNorm(hidden_size)
   248	            
   249	        # Initialize attention layer
   250	        self.attn = Attention(
   251	            hidden_size,
   252	            num_heads=num_heads,
   253	            qkv_bias=True,
   254	            qk_norm=use_qknorm,
   255	            use_rmsnorm=use_rmsnorm,
   256	            **block_kwargs
   257	        )
   258	        
   259	        # Initialize MLP layer
   260	        mlp_hidden_dim = int(hidden_size * mlp_ratio)
   261	        approx_gelu = lambda: nn.GELU(approximate="tanh")
   262	        if use_swiglu:
   263	            # here we did not use SwiGLU from xformers because it is not compatible with torch.compile for now.
   264	            self.mlp = SwiGLUFFN(hidden_size, int(2/3 * mlp_hidden_dim))
   265	        else:
   266	            self.mlp = Mlp(
   267	                in_features=hidden_size,
   268	                hidden_features=mlp_hidden_dim,
   269	                act_layer=approx_gelu,
   270	                drop=0
   271	            )
   272	
   273	
   274	        self.scale_shift_table = nn.Parameter(torch.randn(6, hidden_size) / hidden_size**0.5)
   275	
   276	        self.z_dims = z_dims
   277	        if self.z_dims is not None:
   278	            # self.num_fused_layers = num_fused_layers
   279	            # self.layer_weights = nn.Parameter(torch.zeros(num_fused_layers))
   280	            # approx_gelu = lambda: nn.GELU(approximate="tanh")
   281	            # self.layer_norm = nn.LayerNorm(self.z_dims)
   282	            # self.mlp_ca = Mlp(
   283	            #     in_features=self.z_dims,
   284	            #     hidden_features=hidden_size * encdim_ratio,
   285	            #     out_features=hidden_size,
   286	            #     act_layer=approx_gelu,
   287	            #     drop=0
   288	            # )
   289	
   290	            self.cross_attn = MultiHeadCrossAttention(d_model=hidden_size, num_heads=num_heads, qk_norm=use_qknorm)
   291	            # self.cross_attn = MultiHeadCrossAttention(d_model=hidden_size, num_heads=num_heads, qk_norm=use_qknorm, **block_kwargs)
   292	
   293	    @torch.compile
   294	    def forward(self, x, c, z=None, feat_rope=None):
   295	        B, N, C = x.shape
   296	
   297	        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
   298	            self.scale_shift_table[None] + c.reshape(B, 6, -1)
   299	        ).chunk(6, dim=1)
   300	
   301	        x = x + gate_msa * self.attn(modulate_adasin(self.norm1(x), shift_msa, scale_msa), rope=feat_rope)
   302	        if self.z_dims is not None:
   303	            x = x + self.cross_attn(x, z)
   304	        x = x + gate_mlp * self.mlp(modulate_adasin(self.norm2(x), shift_mlp, scale_mlp))
   305	
   306	        return x
   307	
   308	class FinalLayer(nn.Module):
   309	    """
   310	    The final layer of LightningDiT.
   311	    """
   312	    def __init__(self, hidden_size, patch_size, out_channels, use_rmsnorm=False):
   313	        super().__init__()
   314	        if not use_rmsnorm:
   315	            self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
   316	        else:
   317	            self.norm_final = RMSNorm(hidden_size)
   318	        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
   319	        self.adaLN_modulation = nn.Sequential(
   320	            nn.SiLU(),
   321	            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
   322	        )
   323	    @torch.compile
   324	    def forward(self, x, c):
   325	        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
   326	        x = modulate(self.norm_final(x), shift, scale)
   327	        x = self.linear(x)
   328	        return x
   329	
   330	
   331	class LightningDiT(nn.Module):
   332	    """
   333	    Diffusion model with a Transformer backbone.
   334	    """
   335	    def __init__(
   336	        self,
   337	        input_size=32,
   338	        patch_size=2,
   339	        in_channels=32,
   340	        out_channels=32,
   341	        hidden_size=1152,
   342	        depth=28,
   343	        num_heads=16,
   344	        mlp_ratio=4.0,
   345	        learn_sigma=False,
   346	        use_qknorm=False,
   347	        use_swiglu=False,
   348	        use_rope=False,
   349	        use_rmsnorm=False,
   350	        wo_shift=False,
   351	        use_checkpoint=False,
   352	        z_dims=None,
   353	        encdim_ratio=2, 
   354	        num_fused_layers=1,
   355	        auxiliary_time_cond=False,
   356	    ):
   357	        super().__init__()
   358	        self.learn_sigma = learn_sigma
   359	        self.in_channels = in_channels  # lq + zt
   360	        self.out_channels = out_channels
   361	        self.patch_size = patch_size
   362	        self.num_heads = num_heads
   363	        self.use_rope = use_rope
   364	        self.use_rmsnorm = use_rmsnorm
   365	        self.depth = depth
   366	        self.hidden_size = hidden_size
   367	        self.use_checkpoint = use_checkpoint
   368	        self.x_embedder = PatchEmbed(input_size, patch_size, self.in_channels, hidden_size, bias=True, strict_img_size=False)
   369	        self.t_embedder = TimestepEmbedder(hidden_size)
   370	        num_patches = self.x_embedder.num_patches
   371	        # Will use fixed sin-cos embedding:
   372	        # self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)
   373	
   374	        # use rotary position encoding, borrow from EVA
   375	        if self.use_rope:
   376	            half_head_dim = hidden_size // num_heads // 2
   377	            hw_seq_len = input_size // patch_size
   378	            self.feat_rope = VisionRotaryEmbeddingFast(
   379	                dim=half_head_dim,
   380	                pt_seq_len=hw_seq_len,
   381	            )
   382	        else:
   383	            self.feat_rope = None
   384	
   385	        self.t_block = nn.Sequential(
   386	            nn.SiLU(),
   387	            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
   388	        )
   389	
   390	        self.blocks = nn.ModuleList([
   391	            LightningDiTBlock(hidden_size, 
   392	                     num_heads, 
   393	                     mlp_ratio=mlp_ratio, 
   394	                     use_qknorm=use_qknorm, 
   395	                     use_swiglu=use_swiglu, 
   396	                     use_rmsnorm=use_rmsnorm,
   397	                     wo_shift=wo_shift,
   398	                     z_dims=z_dims,
   399	                     num_fused_layers=num_fused_layers,
   400	                     encdim_ratio=encdim_ratio,
   401	                     ) for _ in range(depth)
   402	        ])
   403	        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels, use_rmsnorm=use_rmsnorm)
   404	
   405	        self.z_dims = z_dims
   406	        if self.z_dims is not None:
   407	            self.num_fused_layers = num_fused_layers
   408	            # self.layer_weights = nn.Parameter(torch.zeros(num_fused_layers))
   409	            approx_gelu = lambda: nn.GELU(approximate="tanh")
   410	            self.layer_norm = nn.LayerNorm(self.z_dims)
   411	            self.mlp_ca = Mlp(
   412	                in_features=self.z_dims,
   413	                hidden_features=hidden_size * encdim_ratio,
   414	                out_features=hidden_size,
   415	                act_layer=approx_gelu,
   416	                drop=0
   417	            )
   418	            
   419	        self.auxiliary_time_cond = auxiliary_time_cond
   420	        if auxiliary_time_cond:
   421	            self.r_embedder = TimestepEmbedder(hidden_size)
   422	        else:
   423	            self.r_embedder = None
   424	
   425	        self.initialize_weights()
   426	
   427	    def initialize_weights(self):
   428	        # Initialize transformer layers:
   429	        def _basic_init(module):
   430	            if isinstance(module, nn.Linear):
   431	                torch.nn.init.xavier_uniform_(module.weight)
   432	                if module.bias is not None:
   433	                    nn.init.constant_(module.bias, 0)
   434	        self.apply(_basic_init)
   435	
   436	        # Initialize (and freeze) pos_embed by sin-cos embedding:
   437	        # pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
   438	        # self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
   439	
   440	        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
   441	        w = self.x_embedder.proj.weight.data
   442	        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
   443	        nn.init.constant_(self.x_embedder.proj.bias, 0)
   444	
   445	        # Initialize label embedding table:
   446	        # nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)
   447	
   448	        # Initialize timestep embedding MLP:
   449	        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
   450	        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
   451	        if self.auxiliary_time_cond:
   452	            nn.init.normal_(self.r_embedder.mlp[0].weight, std=0.02)
   453	            nn.init.normal_(self.r_embedder.mlp[2].weight, std=0.02)
   454	
   455	
   456	        nn.init.normal_(self.t_block[1].weight, std=0.02)
   457	
   458	        # Zero-out output layers:
   459	        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
   460	        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
   461	        nn.init.constant_(self.final_layer.linear.weight, 0)
   462	        nn.init.constant_(self.final_layer.linear.bias, 0)
   463	
   464	    def unpatchify(self, x):
   465	        """
   466	        x: (N, T, patch_size**2 * C)
   467	        imgs: (N, H, W, C)
   468	        """
   469	        c = self.out_channels
   470	        p = self.x_embedder.patch_size[0]
   471	        h = w = int(x.shape[1] ** 0.5)
   472	        assert h * w == x.shape[1]
   473	
   474	        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
   475	        x = torch.einsum('nhwpqc->nchpwq', x)
   476	        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
   477	        return imgs
   478	
   479	    def enable_fused_attn(self):
   480	        for block in self.blocks:
   481	            block.attn.fused_attn = True
   482	            block.cross_attn.fused_attn = True
   483	            
   484	    
   485	    def disable_fused_attn(self):
   486	        for block in self.blocks:
   487	            block.attn.fused_attn = False
   488	            block.cross_attn.fused_attn = False
   489	
   490	    def forward(self, x, t, r=None, z=None):
   491	        """
   492	        Forward pass of LightningDiT.
   493	        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
   494	        t: (N,) tensor of diffusion timesteps
   495	        r: (N,) tensor of auxiliary timesteps (shortcut endpoint)
   496	        """
   497	
   498	        use_checkpoint = self.use_checkpoint
   499	        x = self.x_embedder(x)
   500	        t_raw = t                                                        # (N,) save raw timestep
   501	        t = self.t_embedder(t)                                          # (N, D)
   502	        r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
   503	        c = t + r                                                        # (N, D)
   504	
   505	        c0 = self.t_block(c)
   506	
   507	        if self.z_dims is not None:
   508	            z = z[0]
   509	            z = self.layer_norm(z)  
   510	            z = self.mlp_ca(z)  
   511	
   512	        for block in self.blocks:
   513	            if use_checkpoint:
   514	                x = checkpoint(block, x, c0, z, self.feat_rope, use_reentrant=True)
   515	            else:
   516	                x = block(x, c0, z, self.feat_rope)
   517	
   518	        x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
   519	        x = self.unpatchify(x)                   # (N, out_channels, H, W)
   520	
   521	        return x
   522	    
   523	    def _get_dynamic_rope(self, hw_seq_len, device, dtype):
   524	        """
   525	        Dynamically generate RoPE for variable-size inputs.
   526	
   527	        Args:
   528	            hw_seq_len: patch grid side length (H // patch_size)
   529	            device: target device
   530	            dtype: target dtype
   531	        Returns:
   532	            A temporary RoPE forward callable.
   533	        """
   534	        if not self.use_rope:
   535	            return None
   536	
   537	        half_head_dim = self.hidden_size // self.num_heads // 2
   538	        pt_seq_len = self.x_embedder.img_size[0] // self.patch_size
   539	
   540	        from einops import repeat
   541	        theta = 10000
   542	        freqs = 1. / (theta ** (torch.arange(0, half_head_dim, 2, device=device)[:(half_head_dim // 2)].float() / half_head_dim))
   543	
   544	        t = torch.arange(hw_seq_len, device=device).float() / hw_seq_len * pt_seq_len
   545	
   546	        freqs = torch.einsum('..., f -> ... f', t, freqs)
   547	        freqs = repeat(freqs, '... n -> ... (n r)', r=2)
   548	
   549	        from .pos_embed import broadcat
   550	        freqs = broadcat((freqs[:, None, :], freqs[None, :, :]), dim=-1)
   551	
   552	        freqs_cos = freqs.cos().view(-1, freqs.shape[-1]).to(dtype)
   553	        freqs_sin = freqs.sin().view(-1, freqs.shape[-1]).to(dtype)
   554	
   555	        def dynamic_rope_fn(t_input):
   556	            from .pos_embed import rotate_half
   557	            return t_input * freqs_cos + rotate_half(t_input) * freqs_sin
   558	
   559	        return dynamic_rope_fn
   560	
   561	    def forward_flexible(self, x, t, r=None, z=None):
   562	        """
   563	        Forward pass that supports variable input sizes.
   564	        Unlike the standard forward, this dynamically generates RoPE
   565	        to accommodate the current input resolution.
   566	        """
   567	        use_checkpoint = self.use_checkpoint
   568	
   569	        N, C, H, W = x.shape
   570	        assert H == W, "forward_flexible currently only supports square inputs"
   571	
   572	        current_hw_seq_len = H // self.patch_size
   573	
   574	        x = self.x_embedder(x)   # (N, T, D)
   575	        t_raw = t   
   576	        t = self.t_embedder(t)                                          # (N, D)
   577	        r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
   578	        c = t + r                                                        # (N, D)
   579	
   580	        c0 = self.t_block(c)
   581	
   582	        if self.z_dims is not None and z is not None:
   583	            z = z[0]
   584	            z = self.layer_norm(z)  
   585	            z = self.mlp_ca(z)
   586	
   587	        if self.use_rope:
   588	            train_hw_seq_len = self.x_embedder.img_size[0] // self.patch_size
   589	            if current_hw_seq_len != train_hw_seq_len:
   590	                feat_rope = self._get_dynamic_rope(current_hw_seq_len, x.device, x.dtype)
   591	            else:
   592	                feat_rope = self.feat_rope
   593	        else:
   594	            feat_rope = None
   595	
   596	        for block in self.blocks:
   597	            if use_checkpoint:
   598	                x = checkpoint(block, x, c0, z, feat_rope, use_reentrant=True)
   599	            else:
   600	                x = block(x, c0, z, feat_rope)
   601	
   602	        x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
   603	        x = self.unpatchify(x)                    # (N, out_channels, H, W)
   604	
   605	        return x
   606	
   607	  
   608	
   609	def interpolate_pos_embed_2d(pos_embed, new_size, old_size):
   610	    """
   611	    Interpolate 2D positional embeddings via bicubic resize.
   612	    pos_embed: [1, old_H*old_W, D]
   613	    new_size: (new_H, new_W)
   614	    old_size: (old_H, old_W)
   615	    """
   616	    if new_size == old_size:
   617	        return pos_embed
   618	
   619	    old_H, old_W = old_size
   620	    new_H, new_W = new_size
   621	    D = pos_embed.shape[-1]
   622	
   623	    pos_embed_2d = pos_embed.reshape(1, old_H, old_W, D).permute(0, 3, 1, 2)
   624	
   625	    pos_embed_new = F.interpolate(
   626	        pos_embed_2d,
   627	        size=(new_H, new_W),
   628	        mode='bicubic',
   629	        align_corners=False
   630	    )
   631	
   632	    pos_embed_new = pos_embed_new.permute(0, 2, 3, 1).reshape(1, new_H * new_W, D)
   633	
   634	    return pos_embed_new
   635	
   636	def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
   637	    """
   638	    grid_size: int of the grid height and width
   639	    return:
   640	    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
   641	    """
   642	    grid_h = np.arange(grid_size, dtype=np.float32)
   643	    grid_w = np.arange(grid_size, dtype=np.float32)
   644	    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
   645	    grid = np.stack(grid, axis=0)
   646	
   647	    grid = grid.reshape([2, 1, grid_size, grid_size])
   648	    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
   649	    if cls_token and extra_tokens > 0:
   650	        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
   651	    return pos_embed
   652	
   653	
   654	def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
   655	    assert embed_dim % 2 == 0
   656	
   657	    # use half of dimensions to encode grid_h
   658	    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
   659	    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)
   660	
   661	    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
   662	    return emb
   663	
   664	
   665	def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
   666	    """
   667	    embed_dim: output dimension for each position
   668	    pos: a list of positions to be encoded: size (M,)
   669	    out: (M, D)
   670	    """
   671	    assert embed_dim % 2 == 0
   672	    omega = np.arange(embed_dim // 2, dtype=np.float64)
   673	    omega /= embed_dim / 2.
   674	    omega = 1. / 10000**omega  # (D/2,)
   675	
   676	    pos = pos.reshape(-1)  # (M,)
   677	    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product
   678	
   679	    emb_sin = np.sin(out) # (M, D/2)
   680	    emb_cos = np.cos(out) # (M, D/2)
   681	
   682	    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
   683	    return emb
   684	

exec
/bin/bash -lc 'git show HEAD:vosr.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
    13	def stopgrad(x):
    14	    return x.detach().clone()
    15	
    16	
    17	def _zero_like(x):
    18	    """Create zero tensor(s) matching x, which can be Tensor or list of Tensors."""
    19	    if isinstance(x, (list, tuple)):
    20	        return [torch.zeros_like(xi) for xi in x]
    21	    return torch.zeros_like(x)
    22	
    23	
    24	def _set_indices(x, indices, src):
    25	    """x[indices] = src[indices] for Tensor or list of Tensors."""
    26	    if isinstance(x, (list, tuple)):
    27	        for i in range(len(x)):
    28	            x[i][indices] = src[i][indices]
    29	    else:
    30	        x[indices] = src[indices]
    31	
    32	
    33	class VOSR(nn.Module):
    34	    def __init__(
    35	        self,
    36	        time_dist        = ['lognorm', -0.4, 1.0],
    37	        cfg_ratio        = 0.10,
    38	        cfg_scale        = 2.0,
    39	        interp_type      = 'lin',
    40	        u_weight         = 1,
    41	        a = 1.0,
    42	        b = 1.0,
    43	        accelerator = None,
    44	        t_start:                float = 0.0,
    45	        t_end:                  float = 1.0,
    46	        args=None,
    47	    ):
    48	        super().__init__()
    49	        self.time_dist   = time_dist
    50	        self.interp_type = interp_type
    51	        self.cfg_ratio   = cfg_ratio
    52	        self.cfg_scale   = cfg_scale
    53	        self.args = args
    54	        self.u_weight = u_weight
    55	        self.device = accelerator.device
    56	        self.a = a
    57	        self.b = b
    58	        self.t_start = t_start
    59	        self.t_end = t_end
    60	
    61	
    62	
    63	    def interpolate(self, cond, uncond, alpha, interp_type='linear'):
    64	        if interp_type == 'sph':
    65	            return alpha * cond + (1 - alpha**2)**0.5 * uncond
    66	        elif interp_type == 'lin':
    67	            return alpha * cond + (1 - alpha) * uncond
    68	
    69	    def sample_t_r_v1(self, B, device):
    70	        samples = torch.rand(B, 2, device=device)
    71	        t_raw, r_raw = samples[:, 0], samples[:, 1]
    72	        t = torch.maximum(t_raw, r_raw)
    73	        g = _beta_ratio((B,), self.a, self.b, device)
    74	        r = t.detach() * (1. - g)
    75	        return t, r
    76	
    77	    def _prepare_cfg_conditions(self, B, device, lq, z, cond_strength_aelq):
    78	        """Prepare lq_weak/lq_noised/lq_mixed and z_weak/z_noised/z_mixed for CFG training.
    79	        Fixed: use_aelq=True, use_venc=True, weak_cond_strength_venc=0, cond_strength_venc=1.
    80	        """
    81	        cfg_mask = torch.rand(B, device=device) < self.cfg_ratio
    82	        cfg_indices = (cfg_mask > 0).nonzero(as_tuple=True)[0]
    83	
    84	        weak_cond_strength_aelq = random.uniform(self.args.weak_cond_strength_aelq_list[0], self.args.weak_cond_strength_aelq_list[1])
    85	        lq_weak = self.interpolate(lq, torch.zeros_like(lq), weak_cond_strength_aelq, self.interp_type)
    86	        lq_noised = self.interpolate(lq, torch.randn_like(lq), cond_strength_aelq, interp_type='sph')
    87	        lq_mixed = lq_noised.clone()
    88	        lq_mixed[cfg_indices] = lq_weak[cfg_indices]
    89	
    90	        # weak_cond_strength_venc=0 => z_weak is zeros
    91	        z_weak = _zero_like(z)
    92	        # cond_strength_venc=1, sph interp with alpha=1 => z_noised = z
    93	        z_noised = z
    94	        z_mixed = _zero_like(z)  # will be overwritten below
    95	        if isinstance(z, (list, tuple)):
    96	            z_mixed = [zi.clone() for zi in z]
    97	        else:
    98	            z_mixed = z.clone()
    99	        _set_indices(z_mixed, cfg_indices, z_weak)
   100	
   101	        return cfg_indices, lq_weak, lq_noised, lq_mixed, z_weak, z_noised, z_mixed
   102	
   103	    def _prepare_cfg_conditions_distill(self, B, device, lq, z, cond_strength_aelq):
   104	        """Same as _prepare_cfg_conditions but uses args.weak_cond_strength_aelq (scalar) for distill losses."""
   105	        cfg_mask = torch.rand(B, device=device) < self.cfg_ratio
   106	        cfg_indices = (cfg_mask > 0).nonzero(as_tuple=True)[0]
   107	
   108	        lq_weak = self.interpolate(lq, torch.zeros_like(lq), self.args.weak_cond_strength_aelq, self.interp_type)
   109	        lq_noised = self.interpolate(lq, torch.randn_like(lq), cond_strength_aelq, interp_type='sph')
   110	        lq_mixed = lq_noised.clone()
   111	        lq_mixed[cfg_indices] = lq_weak[cfg_indices]
   112	
   113	        z_weak = _zero_like(z)
   114	        z_noised = z
   115	        if isinstance(z, (list, tuple)):
   116	            z_mixed = [zi.clone() for zi in z]
   117	        else:
   118	            z_mixed = z.clone()
   119	        _set_indices(z_mixed, cfg_indices, z_weak)
   120	
   121	        return cfg_indices, lq_weak, lq_noised, lq_mixed, z_weak, z_noised, z_mixed
   122	
   123	    def _teacher_target(self, model, model_tea, t, t_, lq_noised, lq_weak, z_t, z_noised, z_weak, z_mixed, v_target):
   124	        """Compute teacher/self-distill target v with CFG."""
   125	        with torch.no_grad():
   126	            inp_cond = torch.cat([lq_noised, z_t], dim=1)
   127	            inp_weak = torch.cat([lq_weak, z_t], dim=1)
   128	            omega = torch.where((t_ >= self.t_start) & (t_ <= self.t_end), self.cfg_scale, 1.0)
   129	            if model_tea is not None:
   130	                v_cond = model_tea(inp_cond, t=t, z=z_noised)
   131	                v_weak_pred = model_tea(inp_weak, t=t, z=z_weak)
   132	                v = v_weak_pred + omega * (v_cond - v_weak_pred)
   133	            else:
   134	                v_cond = v_target
   135	                v_weak_pred = model(inp_weak, t=t, r=t, z=z_weak)
   136	                v = v_weak_pred + omega * (v_cond - v_weak_pred)
   137	        return v
   138	
   139	    # ──────────────────── Training losses ──────────────────── #
   140	
   141	    def loss_fm(self, model, lq, hq, z=None, weight_dtype=None):
   142	        B, device = hq.size(0), hq.device
   143	        if self.time_dist[0] == 'uniform':
   144	            t = torch.rand(B, device=device)
   145	        elif self.time_dist[0] == 'lognorm':
   146	            mu, sigma = self.time_dist[-2], self.time_dist[-1]
   147	            rnd_normal = torch.randn(B, device=device)
   148	            t = torch.sigmoid(rnd_normal * sigma + mu)
   149	
   150	        t_ = rearrange(t, "b -> b 1 1 1")
   151	
   152	        cond_strength_aelq = torch.sigmoid(torch.randn(B, device=device) * self.args.cond_strength_aelq_list[1] + self.args.cond_strength_aelq_list[0])
   153	        cond_strength_aelq = rearrange(cond_strength_aelq, "b -> b 1 1 1")
   154	
   155	        eps = torch.randn_like(lq)
   156	
   157	        _, _, _, lq_mixed, _, _, z_mixed = self._prepare_cfg_conditions(B, device, lq, z, cond_strength_aelq)
   158	
   159	        z_t = (1 - t_) * hq + t_ * eps
   160	        inp = torch.cat([lq_mixed, z_t], dim=1)
   161	
   162	        v = eps - hq
   163	        v_current = model(inp, t, z=z_mixed)
   164	        v_error = v_current - v
   165	        loss = (v_error ** 2).mean()
   166	        return loss, loss
   167	
   168	    def loss_fm_distill_shortcut_improved(self, model, lq, hq, z=None, model_tea=None):
   169	        B, device = hq.size(0), hq.device
   170	        t, r = self.sample_t_r_v1(B, device)
   171	        t_ = rearrange(t, "b -> b 1 1 1")
   172	        r_ = rearrange(r, "b -> b 1 1 1")
   173	
   174	        cond_strength_aelq = torch.sigmoid(torch.randn(B, device=device) * self.args.cond_strength_aelq_list[1] + self.args.cond_strength_aelq_list[0])
   175	        cond_strength_aelq = rearrange(cond_strength_aelq, "b -> b 1 1 1")
   176	
   177	        eps = torch.randn_like(lq)
   178	        _, lq_weak, lq_noised, lq_mixed, z_weak, z_noised, z_mixed = self._prepare_cfg_conditions_distill(B, device, lq, z, cond_strength_aelq)
   179	
   180	        z_t = (1 - t_) * hq + t_ * eps
   181	        v_target = eps - hq
   182	        inp_mixed = torch.cat([lq_mixed, z_t], dim=1)
   183	
   184	        v = self._teacher_target(model, model_tea, t, t_, lq_noised, lq_weak, z_t, z_noised, z_weak, z_mixed, v_target)
   185	
   186	        v_current = model(inp_mixed, t=t, r=t, z=z_mixed)
   187	        v_loss = ((v_current - v) ** 2).mean()
   188	
   189	        with torch.no_grad():
   190	            s = (t + r) / 2
   191	            inp_i = torch.cat([lq_mixed, z_t], dim=1)
   192	            v1 = model(inp_i, t=t, r=s, z=z_mixed)
   193	
   194	            z_s = z_t - (t_-r_)/2*v1
   195	            inp_i = torch.cat([lq_mixed, z_s], dim=1)
   196	            v2 = model(inp_i, t=s, r=r, z=z_mixed)
   197	
   198	            integral_approx = (v1 + v2) / 2
   199	
   200	        u_current = model(inp_mixed, t, r, z_mixed)
   201	        u_loss = ((u_current - stopgrad(integral_approx)) ** 2).mean()
   202	
   203	        loss = v_loss + self.u_weight * u_loss
   204	        return loss, loss
   205	
   206	    def _rcgm_consistency(self, model, rng_state, inp_mixed, lq_mixed, z_t, z_mixed, t, r, t_, r_, v, DELTA_T, RCGM_N):
   207	        """Compute RCGM consistency loss."""
   208	        torch.cuda.set_rng_state(rng_state)
   209	        u_current = model(inp_mixed, t=t, r=r, z=z_mixed)
   210	
   211	        with torch.no_grad():
   212	            delta = DELTA_T
   213	            t_m_ = (t_ - delta).clamp(min=r_)
   214	            actual_delta = t_ - t_m_
   215	            z_t_m = z_t - v * actual_delta
   216	
   217	            z_cur = z_t_m
   218	            Ft_tar = torch.zeros_like(z_t)
   219	            for step_i in range(RCGM_N):
   220	                frac_start = step_i / RCGM_N
   221	                frac_end = (step_i + 1) / RCGM_N
   222	                t_step_ = t_m_ * (1 - frac_start) + r_ * frac_start
   223	                t_next_ = t_m_ * (1 - frac_end) + r_ * frac_end
   224	                dt = t_step_ - t_next_
   225	
   226	                torch.cuda.set_rng_state(rng_state)
   227	                inp_step = torch.cat([lq_mixed, z_cur], dim=1)
   228	                v_step = model(inp_step, t=t_step_.reshape(-1), r=t_next_.reshape(-1), z=z_mixed)
   229	
   230	                z_cur = z_cur - dt * v_step
   231	                Ft_tar = Ft_tar + v_step * dt
   232	
   233	            d = (t_ - r_).clamp(min=1e-6)
   234	            near_mask = (t_ < (r_ + delta + 1e-6))
   235	            cof_l = torch.where(near_mask, torch.ones_like(t_), d / delta)
   236	            cof_r = torch.where(near_mask, 1.0 / d, torch.ones_like(t_) / delta)
   237	
   238	            correction = (u_current.detach() * cof_l - Ft_tar * cof_r) - v
   239	            correction = correction.clamp(min=-1.0, max=1.0)
   240	            rcgm_target = u_current.detach() - correction
   241	
   242	        u_loss = ((u_current - stopgrad(rcgm_target)) ** 2).mean()
   243	        return u_loss
   244	
   245	    def loss_fm_distill_rcgm_improved(self, model, lq, hq, z=None, model_tea=None):
   246	        B, device = hq.size(0), hq.device
   247	        DELTA_T = getattr(self.args, 'rcgm_delta_t', 0.01)
   248	        RCGM_N = getattr(self.args, 'rcgm_n_steps', 2)
   249	        t, r = self.sample_t_r_v1(B, device)
   250	        t_ = rearrange(t, "b -> b 1 1 1")
   251	        r_ = rearrange(r, "b -> b 1 1 1")
   252	
   253	        cond_strength_aelq = torch.sigmoid(torch.randn(B, device=device) * self.args.cond_strength_aelq_list[1] + self.args.cond_strength_aelq_list[0])
   254	        cond_strength_aelq = rearrange(cond_strength_aelq, "b -> b 1 1 1")
   255	
   256	        eps = torch.randn_like(lq)
   257	        _, lq_weak, lq_noised, lq_mixed, z_weak, z_noised, z_mixed = self._prepare_cfg_conditions_distill(B, device, lq, z, cond_strength_aelq)
   258	
   259	        z_t = (1 - t_) * hq + t_ * eps
   260	        v_target = eps - hq
   261	        inp_mixed = torch.cat([lq_mixed, z_t], dim=1)
   262	
   263	        v = self._teacher_target(model, model_tea, t, t_, lq_noised, lq_weak, z_t, z_noised, z_weak, z_mixed, v_target)
   264	
   265	        rng_state = torch.cuda.get_rng_state()
   266	        v_current = model(inp_mixed, t=t, r=t, z=z_mixed)
   267	        v_loss = ((v_current - v) ** 2).mean()
   268	
   269	        u_loss = self._rcgm_consistency(model, rng_state, inp_mixed, lq_mixed, z_t, z_mixed, t, r, t_, r_, v, DELTA_T, RCGM_N)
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

 succeeded in 0ms:
     1	import os
     2	import yaml
     3	import copy, glob
     4	import logging
     5	from collections import OrderedDict
     6	from tqdm import tqdm
     7	from models.lightningdit import LightningDiT
     8	from pathlib import Path
     9	from vosr import VOSR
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
    20	from accelerate.utils import DistributedType, ProjectConfiguration, set_seed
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
    31	import math, json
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
    85	         
    86	
    87	def _resolve_ckpt_dir(weight_file_path):
    88	    """
    89	    Given a weight file like .../checkpoint-00010000/clean_weights/ema_model.safetensors,
    90	    walk up to find the checkpoint-XXXXXXXX directory and parse global_step.
    91	    Returns: (ckpt_dir, global_step)  or  (None, 0).
    92	    """
    93	    cur = os.path.abspath(weight_file_path)
    94	    for _ in range(5):
    95	        cur = os.path.dirname(cur)
    96	        basename = os.path.basename(cur)
    97	        if basename.startswith("checkpoint-"):
    98	            try:
    99	                step = int(basename.split("-")[-1])
   100	            except ValueError:
   101	                step = 0
   102	            return cur, step
   103	    return None, 0
   104	
   105	
   106	def find_latest_checkpoint(args):
   107	    """
   108	    Resolve checkpoint path and parse global step.
   109	    - If args.resume_ckpt is a .safetensors / .pth file, trace up to find
   110	      the checkpoint-XXXXXXXX directory for accelerator.load_state().
   111	    - Otherwise auto-discover the latest checkpoint directory.
   112	    Returns: (resume_dir, global_step)
   113	    """
   114	    checkpoint_dir = f"{args.output_dir}/checkpoints"
   115	    resume_ckpt = args.resume_ckpt
   116	
   117	    if resume_ckpt is not None and resume_ckpt != "":
   118	        if os.path.isfile(resume_ckpt):
   119	            ckpt_dir, step = _resolve_ckpt_dir(resume_ckpt)
   120	            if ckpt_dir is not None:
   121	                print(f"resume_ckpt file: {resume_ckpt} -> checkpoint dir: {ckpt_dir} (Step {step})")
   122	                return ckpt_dir, step
   123	            else:
   124	                raise ValueError(
   125	                    f"Cannot locate checkpoint-XXXXXXXX directory from: {resume_ckpt}"
   126	                )
   127	        elif os.path.isdir(resume_ckpt):
   128	            try:
   129	                step = int(os.path.basename(os.path.normpath(resume_ckpt)).split("-")[-1])
   130	            except ValueError:
   131	                step = 0
   132	            return resume_ckpt, step
   133	        else:
   134	            print(f"resume_ckpt does not exist: {resume_ckpt}. Will try auto-discovery.")
   135	
   136	    elif os.path.exists(checkpoint_dir):
   137	        subdirs = [d for d in os.listdir(checkpoint_dir) if d.startswith("checkpoint-")]
   138	        if len(subdirs) > 0:
   139	            subdirs.sort(key=lambda x: int(x.split("-")[-1]))
   140	            latest_ckpt_name = subdirs[-1]
   141	            resume_path = os.path.join(checkpoint_dir, latest_ckpt_name)
   142	            
   143	            try:
   144	                ckpt_files = os.listdir(resume_path)
   145	                has_model_file = any(f in ckpt_files for f in ["pytorch_model.bin", "model.safetensors", "pytorch_model.bin.index.json"])
   146	                if not has_model_file:
   147	                    raise ValueError(f"Checkpoint directory missing model files: {resume_path}")
   148	                
   149	                global_step = int(latest_ckpt_name.split("-")[-1])
   150	                print(f"Found latest checkpoint: {resume_path} (Step {global_step})")
   151	                return resume_path, global_step
   152	            except (ValueError, Exception) as e:
   153	                if len(subdirs) >= 2:
   154	                    second_latest_ckpt_name = subdirs[-2]
   155	                    resume_path = os.path.join(checkpoint_dir, second_latest_ckpt_name)
   156	                    try:
   157	                        global_step = int(second_latest_ckpt_name.split("-")[-1])
   158	                        print(f"Latest checkpoint failed ({str(e)}). Using second-latest: {resume_path} (Step {global_step})")
   159	                        return resume_path, global_step
   160	                    except ValueError:
   161	                        global_step = 0
   162	                        print(f"Using second-latest checkpoint: {resume_path} (Step {global_step})")
   163	                        return resume_path, global_step
   164	                else:
   165	                    try:
   166	                        global_step = int(latest_ckpt_name.split("-")[-1])
   167	                    except ValueError:
   168	                        global_step = 0
   169	                    print(f"Warning: latest checkpoint validation failed ({str(e)}), still using: {resume_path} (Step {global_step})")
   170	                    return resume_path, global_step
   171	
   172	    return None, 0
   173	
   174	
   175	
   176	logger = get_logger(__name__)
   177	
   178	
   179	def normalize_report_to(report_to):
   180	    if report_to is None:
   181	        return None
   182	    if isinstance(report_to, str):
   183	        value = report_to.strip()
   184	        if value.lower() in {"", "none", "null", "false", "off", "no"}:
   185	            return None
   186	        return value
   187	    return report_to
   188	
   189	
   190	def report_to_wandb(report_to):
   191	    if report_to is None:
   192	        return False
   193	    if isinstance(report_to, str):
   194	        return report_to.lower() in {"wandb", "all"}
   195	    return any(str(item).lower() in {"wandb", "all"} for item in report_to)
   196	
   197	def filter_collate_fn(batch):
   198	    """
   199	    Collate that keeps only Tensor (and numeric) fields and drops strings.
   200	    Prevents metadata like 'base_name' from breaking accelerate.
   201	    """
   202	    if not batch:
   203	        return {}
   204	        
   205	    filtered_batch = []
   206	    for item in batch:
   207	        clean_item = {}
   208	        for k, v in item.items():
   209	            if isinstance(v, (torch.Tensor, int, float, np.ndarray)):
   210	                clean_item[k] = v
   211	        filtered_batch.append(clean_item)
   212	    
   213	    return torch.utils.data.default_collate(filtered_batch)
   214	
   215	def requires_grad(model, flag=True):
   216	    """
   217	    Set requires_grad flag for all parameters in a model.
   218	    """
   219	    for p in model.parameters():
   220	        p.requires_grad = flag
   221	
   222	class SafeFileHandler(logging.FileHandler):
   223	    """FileHandler that silently ignores flush errors on filesystems that don't support it."""
   224	    def flush(self):
   225	        try:
   226	            super().flush()
   227	        except OSError:
   228	            pass
   229	
   230	    def emit(self, record):
   231	        try:
   232	            super().emit(record)
   233	        except OSError:
   234	            pass
   235	
   236	def create_logger(logging_dir):
   237	    """
   238	    Create a logger that writes to a log file and stdout.
   239	    """
   240	    logging.basicConfig(
   241	        level=logging.INFO,
   242	        format='[\033[34m%(asctime)s\033[0m] %(message)s',
   243	        datefmt='%Y-%m-%d %H:%M:%S',
   244	        handlers=[logging.StreamHandler(), SafeFileHandler(f"{logging_dir}/log.txt")]
   245	    )
   246	    logger = logging.getLogger(__name__)
   247	    return logger
   248	
   249	
   250	@torch.no_grad()
   251	def update_ema(ema_model, model, decay=0.9999):
   252	    """
   253	    Step the EMA model towards the current model.
   254	    Strips DDP (module.) and torch.compile (_orig_mod.) name prefixes.
   255	    """
   256	    ema_params = OrderedDict(ema_model.named_parameters())
   257	    model_params = OrderedDict(model.named_parameters())
   258	
   259	    for name, param in model_params.items():
   260	        name = name.replace("module.", "")
   261	        name = name.replace("_orig_mod.", "")
   262	        # TODO: Consider applying only to params that require_grad to avoid small numerical changes of pos_embed
   263	        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)
   264	
   265	
   266	def load_dinov2(args, device):
   267	    if args.enc_type == 'dinov2b':
   268	        encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
   269	    elif args.enc_type == 'dinov2l':
   270	        encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14')
   271	    elif args.enc_type == 'dinov2g':
   272	        encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitg14')
   273	        # encoder.load_state_dict(checkpoint, strict=False)
   274	
   275	    del encoder.head
   276	
   277	    encoder.head = torch.nn.Identity()
   278	
   279	    def forward_with_features(self, x, masks=None):
   280	        # print(f'++++> x_input size is {x.shape}')
   281	        features = {}
   282	        layer_indices = list(range(len(self.blocks)))
   283	
   284	        if isinstance(x, list):
   285	            return self.forward_features_list(x, masks)
   286	
   287	        x = self.prepare_tokens_with_masks(x, masks)
   288	
   289	        for i, blk in enumerate(self.blocks):
   290	            x = blk(x)
   291	            if i in layer_indices:
   292	                features[f'layer_{i}'] = x[:, 1:]
   293	        
   294	        x_norm = self.norm(x)
   295	        # print(f'++++> x_norm size is {x_norm.shape}')
   296	        
   297	        return features, x_norm[:, 1:]
   298	    
   299	    import types
   300	    encoder.forward_with_features = types.MethodType(forward_with_features, encoder)
   301	
   302	    encoder = encoder.to(device)
   303	    encoder.eval()
   304	
   305	    return encoder
   306	
   307	
   308	def preprocess_raw_image(x, args):
   309	    x = x / 255.
   310	    x = torch.nn.functional.interpolate(x, args.dinov2_size, mode='bicubic').clip(0., 1.)
   311	    x = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)(x)
   312	    return x
   313	
   314	
   315	def load_config(config_path):
   316	    with open(config_path, 'r') as f:
   317	        config = yaml.safe_load(f)
   318	    return config
   319	
   320	
   321	def load_dataset_config(path):
   322	    txt_paths = []
   323	    probs = []
   324	    with open(path, "r") as f:
   325	        for line in f:
   326	            line = line.strip()
   327	            if not line or line.startswith("#"):
   328	                continue
   329	            parts = [x.strip() for x in line.split(",")]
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
/bin/bash -lc "git show HEAD:train_vosr_distill.py | nl -ba | sed -n '1,360p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	import os
     2	import yaml
     3	import copy, glob
     4	import logging
     5	from collections import OrderedDict
     6	from tqdm import tqdm
     7	from models.lightningdit import LightningDiT
     8	from pathlib import Path
     9	from vosr import VOSR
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
    20	from accelerate.utils import DistributedType, ProjectConfiguration, set_seed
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
    31	import math, json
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
    85	         
    86	
    87	def _resolve_ckpt_dir(weight_file_path):
    88	    """
    89	    Given a weight file like .../checkpoint-00010000/clean_weights/ema_model.safetensors,
    90	    walk up to find the checkpoint-XXXXXXXX directory and parse global_step.
    91	    Returns: (ckpt_dir, global_step)  or  (None, 0).
    92	    """
    93	    cur = os.path.abspath(weight_file_path)
    94	    for _ in range(5):
    95	        cur = os.path.dirname(cur)
    96	        basename = os.path.basename(cur)
    97	        if basename.startswith("checkpoint-"):
    98	            try:
    99	                step = int(basename.split("-")[-1])
   100	            except ValueError:
   101	                step = 0
   102	            return cur, step
   103	    return None, 0
   104	
   105	
   106	def find_latest_checkpoint(args):
   107	    """
   108	    Resolve checkpoint path and parse global step.
   109	    - If args.resume_ckpt is a .safetensors / .pth file, trace up to find
   110	      the checkpoint-XXXXXXXX directory for accelerator.load_state().
   111	    - Otherwise auto-discover the latest checkpoint directory.
   112	    Returns: (resume_dir, global_step)
   113	    """
   114	    checkpoint_dir = f"{args.output_dir}/checkpoints"
   115	    resume_ckpt = args.resume_ckpt
   116	
   117	    if resume_ckpt is not None and resume_ckpt != "":
   118	        if os.path.isfile(resume_ckpt):
   119	            ckpt_dir, step = _resolve_ckpt_dir(resume_ckpt)
   120	            if ckpt_dir is not None:
   121	                print(f"resume_ckpt file: {resume_ckpt} -> checkpoint dir: {ckpt_dir} (Step {step})")
   122	                return ckpt_dir, step
   123	            else:
   124	                raise ValueError(
   125	                    f"Cannot locate checkpoint-XXXXXXXX directory from: {resume_ckpt}"
   126	                )
   127	        elif os.path.isdir(resume_ckpt):
   128	            try:
   129	                step = int(os.path.basename(os.path.normpath(resume_ckpt)).split("-")[-1])
   130	            except ValueError:
   131	                step = 0
   132	            return resume_ckpt, step
   133	        else:
   134	            print(f"resume_ckpt does not exist: {resume_ckpt}. Will try auto-discovery.")
   135	
   136	    elif os.path.exists(checkpoint_dir):
   137	        subdirs = [d for d in os.listdir(checkpoint_dir) if d.startswith("checkpoint-")]
   138	        if len(subdirs) > 0:
   139	            subdirs.sort(key=lambda x: int(x.split("-")[-1]))
   140	            latest_ckpt_name = subdirs[-1]
   141	            resume_path = os.path.join(checkpoint_dir, latest_ckpt_name)
   142	            
   143	            try:
   144	                ckpt_files = os.listdir(resume_path)
   145	                has_model_file = any(f in ckpt_files for f in ["pytorch_model.bin", "model.safetensors", "pytorch_model.bin.index.json"])
   146	                if not has_model_file:
   147	                    raise ValueError(f"Checkpoint directory missing model files: {resume_path}")
   148	                
   149	                global_step = int(latest_ckpt_name.split("-")[-1])
   150	                print(f"Found latest checkpoint: {resume_path} (Step {global_step})")
   151	                return resume_path, global_step
   152	            except (ValueError, Exception) as e:
   153	                if len(subdirs) >= 2:
   154	                    second_latest_ckpt_name = subdirs[-2]
   155	                    resume_path = os.path.join(checkpoint_dir, second_latest_ckpt_name)
   156	                    try:
   157	                        global_step = int(second_latest_ckpt_name.split("-")[-1])
   158	                        print(f"Latest checkpoint failed ({str(e)}). Using second-latest: {resume_path} (Step {global_step})")
   159	                        return resume_path, global_step
   160	                    except ValueError:
   161	                        global_step = 0
   162	                        print(f"Using second-latest checkpoint: {resume_path} (Step {global_step})")
   163	                        return resume_path, global_step
   164	                else:
   165	                    try:
   166	                        global_step = int(latest_ckpt_name.split("-")[-1])
   167	                    except ValueError:
   168	                        global_step = 0
   169	                    print(f"Warning: latest checkpoint validation failed ({str(e)}), still using: {resume_path} (Step {global_step})")
   170	                    return resume_path, global_step
   171	
   172	    return None, 0
   173	
   174	
   175	
   176	logger = get_logger(__name__)
   177	
   178	
   179	def normalize_report_to(report_to):
   180	    if report_to is None:
   181	        return None
   182	    if isinstance(report_to, str):
   183	        value = report_to.strip()
   184	        if value.lower() in {"", "none", "null", "false", "off", "no"}:
   185	            return None
   186	        return value
   187	    return report_to
   188	
   189	
   190	def report_to_wandb(report_to):
   191	    if report_to is None:
   192	        return False
   193	    if isinstance(report_to, str):
   194	        return report_to.lower() in {"wandb", "all"}
   195	    return any(str(item).lower() in {"wandb", "all"} for item in report_to)
   196	
   197	def filter_collate_fn(batch):
   198	    """
   199	    Collate that keeps only Tensor (and numeric) fields and drops strings.
   200	    Prevents metadata like 'base_name' from breaking accelerate.
   201	    """
   202	    if not batch:
   203	        return {}
   204	        
   205	    filtered_batch = []
   206	    for item in batch:
   207	        clean_item = {}
   208	        for k, v in item.items():
   209	            if isinstance(v, (torch.Tensor, int, float, np.ndarray)):
   210	                clean_item[k] = v
   211	        filtered_batch.append(clean_item)
   212	    
   213	    return torch.utils.data.default_collate(filtered_batch)
   214	
   215	def requires_grad(model, flag=True):
   216	    """
   217	    Set requires_grad flag for all parameters in a model.
   218	    """
   219	    for p in model.parameters():
   220	        p.requires_grad = flag
   221	
   222	class SafeFileHandler(logging.FileHandler):
   223	    """FileHandler that silently ignores flush errors on filesystems that don't support it."""
   224	    def flush(self):
   225	        try:
   226	            super().flush()
   227	        except OSError:
   228	            pass
   229	
   230	    def emit(self, record):
   231	        try:
   232	            super().emit(record)
   233	        except OSError:
   234	            pass
   235	
   236	def create_logger(logging_dir):
   237	    """
   238	    Create a logger that writes to a log file and stdout.
   239	    """
   240	    logging.basicConfig(
   241	        level=logging.INFO,
   242	        format='[\033[34m%(asctime)s\033[0m] %(message)s',
   243	        datefmt='%Y-%m-%d %H:%M:%S',
   244	        handlers=[logging.StreamHandler(), SafeFileHandler(f"{logging_dir}/log.txt")]
   245	    )
   246	    logger = logging.getLogger(__name__)
   247	    return logger
   248	
   249	
   250	@torch.no_grad()
   251	def update_ema(ema_model, model, decay=0.9999):
   252	    """
   253	    Step the EMA model towards the current model.
   254	    Strips DDP (module.) and torch.compile (_orig_mod.) name prefixes.
   255	    """
   256	    ema_params = OrderedDict(ema_model.named_parameters())
   257	    model_params = OrderedDict(model.named_parameters())
   258	
   259	    for name, param in model_params.items():
   260	        name = name.replace("module.", "")
   261	        name = name.replace("_orig_mod.", "")
   262	        # TODO: Consider applying only to params that require_grad to avoid small numerical changes of pos_embed
   263	        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)
   264	
   265	
   266	def load_dinov2(args, device):
   267	    if args.enc_type == 'dinov2b':
   268	        encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
   269	    elif args.enc_type == 'dinov2l':
   270	        encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14')
   271	    elif args.enc_type == 'dinov2g':
   272	        encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitg14')
   273	        # encoder.load_state_dict(checkpoint, strict=False)
   274	
   275	    del encoder.head
   276	
   277	    encoder.head = torch.nn.Identity()
   278	
   279	    def forward_with_features(self, x, masks=None):
   280	        # print(f'++++> x_input size is {x.shape}')
   281	        features = {}
   282	        layer_indices = list(range(len(self.blocks)))
   283	
   284	        if isinstance(x, list):
   285	            return self.forward_features_list(x, masks)
   286	
   287	        x = self.prepare_tokens_with_masks(x, masks)
   288	
   289	        for i, blk in enumerate(self.blocks):
   290	            x = blk(x)
   291	            if i in layer_indices:
   292	                features[f'layer_{i}'] = x[:, 1:]
   293	        
   294	        x_norm = self.norm(x)
   295	        # print(f'++++> x_norm size is {x_norm.shape}')
   296	        
   297	        return features, x_norm[:, 1:]
   298	    
   299	    import types
   300	    encoder.forward_with_features = types.MethodType(forward_with_features, encoder)
   301	
   302	    encoder = encoder.to(device)
   303	    encoder.eval()
   304	
   305	    return encoder
   306	
   307	
   308	def preprocess_raw_image(x, args):
   309	    x = x / 255.
   310	    x = torch.nn.functional.interpolate(x, args.dinov2_size, mode='bicubic').clip(0., 1.)
   311	    x = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)(x)
   312	    return x
   313	
   314	
   315	def load_config(config_path):
   316	    with open(config_path, 'r') as f:
   317	        config = yaml.safe_load(f)
   318	    return config
   319	
   320	
   321	def load_dataset_config(path):
   322	    txt_paths = []
   323	    probs = []
   324	    with open(path, "r") as f:
   325	        for line in f:
   326	            line = line.strip()
   327	            if not line or line.startswith("#"):
   328	                continue
   329	            parts = [x.strip() for x in line.split(",")]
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

exec
/bin/bash -lc 'git show HEAD:inference_vosr_onestep.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc "git show HEAD:models/lightningdit.py | nl -ba | sed -n '479,620p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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

 succeeded in 0ms:
   479	    def enable_fused_attn(self):
   480	        for block in self.blocks:
   481	            block.attn.fused_attn = True
   482	            block.cross_attn.fused_attn = True
   483	            
   484	    
   485	    def disable_fused_attn(self):
   486	        for block in self.blocks:
   487	            block.attn.fused_attn = False
   488	            block.cross_attn.fused_attn = False
   489	
   490	    def forward(self, x, t, r=None, z=None):
   491	        """
   492	        Forward pass of LightningDiT.
   493	        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
   494	        t: (N,) tensor of diffusion timesteps
   495	        r: (N,) tensor of auxiliary timesteps (shortcut endpoint)
   496	        """
   497	
   498	        use_checkpoint = self.use_checkpoint
   499	        x = self.x_embedder(x)
   500	        t_raw = t                                                        # (N,) save raw timestep
   501	        t = self.t_embedder(t)                                          # (N, D)
   502	        r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
   503	        c = t + r                                                        # (N, D)
   504	
   505	        c0 = self.t_block(c)
   506	
   507	        if self.z_dims is not None:
   508	            z = z[0]
   509	            z = self.layer_norm(z)  
   510	            z = self.mlp_ca(z)  
   511	
   512	        for block in self.blocks:
   513	            if use_checkpoint:
   514	                x = checkpoint(block, x, c0, z, self.feat_rope, use_reentrant=True)
   515	            else:
   516	                x = block(x, c0, z, self.feat_rope)
   517	
   518	        x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
   519	        x = self.unpatchify(x)                   # (N, out_channels, H, W)
   520	
   521	        return x
   522	    
   523	    def _get_dynamic_rope(self, hw_seq_len, device, dtype):
   524	        """
   525	        Dynamically generate RoPE for variable-size inputs.
   526	
   527	        Args:
   528	            hw_seq_len: patch grid side length (H // patch_size)
   529	            device: target device
   530	            dtype: target dtype
   531	        Returns:
   532	            A temporary RoPE forward callable.
   533	        """
   534	        if not self.use_rope:
   535	            return None
   536	
   537	        half_head_dim = self.hidden_size // self.num_heads // 2
   538	        pt_seq_len = self.x_embedder.img_size[0] // self.patch_size
   539	
   540	        from einops import repeat
   541	        theta = 10000
   542	        freqs = 1. / (theta ** (torch.arange(0, half_head_dim, 2, device=device)[:(half_head_dim // 2)].float() / half_head_dim))
   543	
   544	        t = torch.arange(hw_seq_len, device=device).float() / hw_seq_len * pt_seq_len
   545	
   546	        freqs = torch.einsum('..., f -> ... f', t, freqs)
   547	        freqs = repeat(freqs, '... n -> ... (n r)', r=2)
   548	
   549	        from .pos_embed import broadcat
   550	        freqs = broadcat((freqs[:, None, :], freqs[None, :, :]), dim=-1)
   551	
   552	        freqs_cos = freqs.cos().view(-1, freqs.shape[-1]).to(dtype)
   553	        freqs_sin = freqs.sin().view(-1, freqs.shape[-1]).to(dtype)
   554	
   555	        def dynamic_rope_fn(t_input):
   556	            from .pos_embed import rotate_half
   557	            return t_input * freqs_cos + rotate_half(t_input) * freqs_sin
   558	
   559	        return dynamic_rope_fn
   560	
   561	    def forward_flexible(self, x, t, r=None, z=None):
   562	        """
   563	        Forward pass that supports variable input sizes.
   564	        Unlike the standard forward, this dynamically generates RoPE
   565	        to accommodate the current input resolution.
   566	        """
   567	        use_checkpoint = self.use_checkpoint
   568	
   569	        N, C, H, W = x.shape
   570	        assert H == W, "forward_flexible currently only supports square inputs"
   571	
   572	        current_hw_seq_len = H // self.patch_size
   573	
   574	        x = self.x_embedder(x)   # (N, T, D)
   575	        t_raw = t   
   576	        t = self.t_embedder(t)                                          # (N, D)
   577	        r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
   578	        c = t + r                                                        # (N, D)
   579	
   580	        c0 = self.t_block(c)
   581	
   582	        if self.z_dims is not None and z is not None:
   583	            z = z[0]
   584	            z = self.layer_norm(z)  
   585	            z = self.mlp_ca(z)
   586	
   587	        if self.use_rope:
   588	            train_hw_seq_len = self.x_embedder.img_size[0] // self.patch_size
   589	            if current_hw_seq_len != train_hw_seq_len:
   590	                feat_rope = self._get_dynamic_rope(current_hw_seq_len, x.device, x.dtype)
   591	            else:
   592	                feat_rope = self.feat_rope
   593	        else:
   594	            feat_rope = None
   595	
   596	        for block in self.blocks:
   597	            if use_checkpoint:
   598	                x = checkpoint(block, x, c0, z, feat_rope, use_reentrant=True)
   599	            else:
   600	                x = block(x, c0, z, feat_rope)
   601	
   602	        x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
   603	        x = self.unpatchify(x)                    # (N, out_channels, H, W)
   604	
   605	        return x
   606	
   607	  
   608	
   609	def interpolate_pos_embed_2d(pos_embed, new_size, old_size):
   610	    """
   611	    Interpolate 2D positional embeddings via bicubic resize.
   612	    pos_embed: [1, old_H*old_W, D]
   613	    new_size: (new_H, new_W)
   614	    old_size: (old_H, old_W)
   615	    """
   616	    if new_size == old_size:
   617	        return pos_embed
   618	
   619	    old_H, old_W = old_size
   620	    new_H, new_W = new_size

exec
/bin/bash -lc 'git show HEAD:vosr.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
    13	def stopgrad(x):
    14	    return x.detach().clone()
    15	
    16	
    17	def _zero_like(x):
    18	    """Create zero tensor(s) matching x, which can be Tensor or list of Tensors."""
    19	    if isinstance(x, (list, tuple)):
    20	        return [torch.zeros_like(xi) for xi in x]
    21	    return torch.zeros_like(x)
    22	
    23	
    24	def _set_indices(x, indices, src):
    25	    """x[indices] = src[indices] for Tensor or list of Tensors."""
    26	    if isinstance(x, (list, tuple)):
    27	        for i in range(len(x)):
    28	            x[i][indices] = src[i][indices]
    29	    else:
    30	        x[indices] = src[indices]
    31	
    32	
    33	class VOSR(nn.Module):
    34	    def __init__(
    35	        self,
    36	        time_dist        = ['lognorm', -0.4, 1.0],
    37	        cfg_ratio        = 0.10,
    38	        cfg_scale        = 2.0,
    39	        interp_type      = 'lin',
    40	        u_weight         = 1,
    41	        a = 1.0,
    42	        b = 1.0,
    43	        accelerator = None,
    44	        t_start:                float = 0.0,
    45	        t_end:                  float = 1.0,
    46	        args=None,
    47	    ):
    48	        super().__init__()
    49	        self.time_dist   = time_dist
    50	        self.interp_type = interp_type
    51	        self.cfg_ratio   = cfg_ratio
    52	        self.cfg_scale   = cfg_scale
    53	        self.args = args
    54	        self.u_weight = u_weight
    55	        self.device = accelerator.device
    56	        self.a = a
    57	        self.b = b
    58	        self.t_start = t_start
    59	        self.t_end = t_end
    60	
    61	
    62	
    63	    def interpolate(self, cond, uncond, alpha, interp_type='linear'):
    64	        if interp_type == 'sph':
    65	            return alpha * cond + (1 - alpha**2)**0.5 * uncond
    66	        elif interp_type == 'lin':
    67	            return alpha * cond + (1 - alpha) * uncond
    68	
    69	    def sample_t_r_v1(self, B, device):
    70	        samples = torch.rand(B, 2, device=device)
    71	        t_raw, r_raw = samples[:, 0], samples[:, 1]
    72	        t = torch.maximum(t_raw, r_raw)
    73	        g = _beta_ratio((B,), self.a, self.b, device)
    74	        r = t.detach() * (1. - g)
    75	        return t, r
    76	
    77	    def _prepare_cfg_conditions(self, B, device, lq, z, cond_strength_aelq):
    78	        """Prepare lq_weak/lq_noised/lq_mixed and z_weak/z_noised/z_mixed for CFG training.
    79	        Fixed: use_aelq=True, use_venc=True, weak_cond_strength_venc=0, cond_strength_venc=1.
    80	        """
    81	        cfg_mask = torch.rand(B, device=device) < self.cfg_ratio
    82	        cfg_indices = (cfg_mask > 0).nonzero(as_tuple=True)[0]
    83	
    84	        weak_cond_strength_aelq = random.uniform(self.args.weak_cond_strength_aelq_list[0], self.args.weak_cond_strength_aelq_list[1])
    85	        lq_weak = self.interpolate(lq, torch.zeros_like(lq), weak_cond_strength_aelq, self.interp_type)
    86	        lq_noised = self.interpolate(lq, torch.randn_like(lq), cond_strength_aelq, interp_type='sph')
    87	        lq_mixed = lq_noised.clone()
    88	        lq_mixed[cfg_indices] = lq_weak[cfg_indices]
    89	
    90	        # weak_cond_strength_venc=0 => z_weak is zeros
    91	        z_weak = _zero_like(z)
    92	        # cond_strength_venc=1, sph interp with alpha=1 => z_noised = z
    93	        z_noised = z
    94	        z_mixed = _zero_like(z)  # will be overwritten below
    95	        if isinstance(z, (list, tuple)):
    96	            z_mixed = [zi.clone() for zi in z]
    97	        else:
    98	            z_mixed = z.clone()
    99	        _set_indices(z_mixed, cfg_indices, z_weak)
   100	
   101	        return cfg_indices, lq_weak, lq_noised, lq_mixed, z_weak, z_noised, z_mixed
   102	
   103	    def _prepare_cfg_conditions_distill(self, B, device, lq, z, cond_strength_aelq):
   104	        """Same as _prepare_cfg_conditions but uses args.weak_cond_strength_aelq (scalar) for distill losses."""
   105	        cfg_mask = torch.rand(B, device=device) < self.cfg_ratio
   106	        cfg_indices = (cfg_mask > 0).nonzero(as_tuple=True)[0]
   107	
   108	        lq_weak = self.interpolate(lq, torch.zeros_like(lq), self.args.weak_cond_strength_aelq, self.interp_type)
   109	        lq_noised = self.interpolate(lq, torch.randn_like(lq), cond_strength_aelq, interp_type='sph')
   110	        lq_mixed = lq_noised.clone()
   111	        lq_mixed[cfg_indices] = lq_weak[cfg_indices]
   112	
   113	        z_weak = _zero_like(z)
   114	        z_noised = z
   115	        if isinstance(z, (list, tuple)):
   116	            z_mixed = [zi.clone() for zi in z]
   117	        else:
   118	            z_mixed = z.clone()
   119	        _set_indices(z_mixed, cfg_indices, z_weak)
   120	
   121	        return cfg_indices, lq_weak, lq_noised, lq_mixed, z_weak, z_noised, z_mixed
   122	
   123	    def _teacher_target(self, model, model_tea, t, t_, lq_noised, lq_weak, z_t, z_noised, z_weak, z_mixed, v_target):
   124	        """Compute teacher/self-distill target v with CFG."""
   125	        with torch.no_grad():
   126	            inp_cond = torch.cat([lq_noised, z_t], dim=1)
   127	            inp_weak = torch.cat([lq_weak, z_t], dim=1)
   128	            omega = torch.where((t_ >= self.t_start) & (t_ <= self.t_end), self.cfg_scale, 1.0)
   129	            if model_tea is not None:
   130	                v_cond = model_tea(inp_cond, t=t, z=z_noised)
   131	                v_weak_pred = model_tea(inp_weak, t=t, z=z_weak)
   132	                v = v_weak_pred + omega * (v_cond - v_weak_pred)
   133	            else:
   134	                v_cond = v_target
   135	                v_weak_pred = model(inp_weak, t=t, r=t, z=z_weak)
   136	                v = v_weak_pred + omega * (v_cond - v_weak_pred)
   137	        return v
   138	
   139	    # ──────────────────── Training losses ──────────────────── #
   140	
   141	    def loss_fm(self, model, lq, hq, z=None, weight_dtype=None):
   142	        B, device = hq.size(0), hq.device
   143	        if self.time_dist[0] == 'uniform':
   144	            t = torch.rand(B, device=device)
   145	        elif self.time_dist[0] == 'lognorm':
   146	            mu, sigma = self.time_dist[-2], self.time_dist[-1]
   147	            rnd_normal = torch.randn(B, device=device)
   148	            t = torch.sigmoid(rnd_normal * sigma + mu)
   149	
   150	        t_ = rearrange(t, "b -> b 1 1 1")
   151	
   152	        cond_strength_aelq = torch.sigmoid(torch.randn(B, device=device) * self.args.cond_strength_aelq_list[1] + self.args.cond_strength_aelq_list[0])
   153	        cond_strength_aelq = rearrange(cond_strength_aelq, "b -> b 1 1 1")
   154	
   155	        eps = torch.randn_like(lq)
   156	
   157	        _, _, _, lq_mixed, _, _, z_mixed = self._prepare_cfg_conditions(B, device, lq, z, cond_strength_aelq)
   158	
   159	        z_t = (1 - t_) * hq + t_ * eps
   160	        inp = torch.cat([lq_mixed, z_t], dim=1)
   161	
   162	        v = eps - hq
   163	        v_current = model(inp, t, z=z_mixed)
   164	        v_error = v_current - v
   165	        loss = (v_error ** 2).mean()
   166	        return loss, loss
   167	
   168	    def loss_fm_distill_shortcut_improved(self, model, lq, hq, z=None, model_tea=None):
   169	        B, device = hq.size(0), hq.device
   170	        t, r = self.sample_t_r_v1(B, device)
   171	        t_ = rearrange(t, "b -> b 1 1 1")
   172	        r_ = rearrange(r, "b -> b 1 1 1")
   173	
   174	        cond_strength_aelq = torch.sigmoid(torch.randn(B, device=device) * self.args.cond_strength_aelq_list[1] + self.args.cond_strength_aelq_list[0])
   175	        cond_strength_aelq = rearrange(cond_strength_aelq, "b -> b 1 1 1")
   176	
   177	        eps = torch.randn_like(lq)
   178	        _, lq_weak, lq_noised, lq_mixed, z_weak, z_noised, z_mixed = self._prepare_cfg_conditions_distill(B, device, lq, z, cond_strength_aelq)
   179	
   180	        z_t = (1 - t_) * hq + t_ * eps
   181	        v_target = eps - hq
   182	        inp_mixed = torch.cat([lq_mixed, z_t], dim=1)
   183	
   184	        v = self._teacher_target(model, model_tea, t, t_, lq_noised, lq_weak, z_t, z_noised, z_weak, z_mixed, v_target)
   185	
   186	        v_current = model(inp_mixed, t=t, r=t, z=z_mixed)
   187	        v_loss = ((v_current - v) ** 2).mean()
   188	
   189	        with torch.no_grad():
   190	            s = (t + r) / 2
   191	            inp_i = torch.cat([lq_mixed, z_t], dim=1)
   192	            v1 = model(inp_i, t=t, r=s, z=z_mixed)
   193	
   194	            z_s = z_t - (t_-r_)/2*v1
   195	            inp_i = torch.cat([lq_mixed, z_s], dim=1)
   196	            v2 = model(inp_i, t=s, r=r, z=z_mixed)
   197	
   198	            integral_approx = (v1 + v2) / 2
   199	
   200	        u_current = model(inp_mixed, t, r, z_mixed)
   201	        u_loss = ((u_current - stopgrad(integral_approx)) ** 2).mean()
   202	
   203	        loss = v_loss + self.u_weight * u_loss
   204	        return loss, loss
   205	
   206	    def _rcgm_consistency(self, model, rng_state, inp_mixed, lq_mixed, z_t, z_mixed, t, r, t_, r_, v, DELTA_T, RCGM_N):
   207	        """Compute RCGM consistency loss."""
   208	        torch.cuda.set_rng_state(rng_state)
   209	        u_current = model(inp_mixed, t=t, r=r, z=z_mixed)
   210	
   211	        with torch.no_grad():
   212	            delta = DELTA_T
   213	            t_m_ = (t_ - delta).clamp(min=r_)
   214	            actual_delta = t_ - t_m_
   215	            z_t_m = z_t - v * actual_delta
   216	
   217	            z_cur = z_t_m
   218	            Ft_tar = torch.zeros_like(z_t)
   219	            for step_i in range(RCGM_N):
   220	                frac_start = step_i / RCGM_N
   221	                frac_end = (step_i + 1) / RCGM_N
   222	                t_step_ = t_m_ * (1 - frac_start) + r_ * frac_start
   223	                t_next_ = t_m_ * (1 - frac_end) + r_ * frac_end
   224	                dt = t_step_ - t_next_
   225	
   226	                torch.cuda.set_rng_state(rng_state)
   227	                inp_step = torch.cat([lq_mixed, z_cur], dim=1)
   228	                v_step = model(inp_step, t=t_step_.reshape(-1), r=t_next_.reshape(-1), z=z_mixed)
   229	
   230	                z_cur = z_cur - dt * v_step
   231	                Ft_tar = Ft_tar + v_step * dt
   232	
   233	            d = (t_ - r_).clamp(min=1e-6)
   234	            near_mask = (t_ < (r_ + delta + 1e-6))
   235	            cof_l = torch.where(near_mask, torch.ones_like(t_), d / delta)
   236	            cof_r = torch.where(near_mask, 1.0 / d, torch.ones_like(t_) / delta)
   237	
   238	            correction = (u_current.detach() * cof_l - Ft_tar * cof_r) - v
   239	            correction = correction.clamp(min=-1.0, max=1.0)
   240	            rcgm_target = u_current.detach() - correction
   241	
   242	        u_loss = ((u_current - stopgrad(rcgm_target)) ** 2).mean()
   243	        return u_loss
   244	
   245	    def loss_fm_distill_rcgm_improved(self, model, lq, hq, z=None, model_tea=None):
   246	        B, device = hq.size(0), hq.device
   247	        DELTA_T = getattr(self.args, 'rcgm_delta_t', 0.01)
   248	        RCGM_N = getattr(self.args, 'rcgm_n_steps', 2)
   249	        t, r = self.sample_t_r_v1(B, device)
   250	        t_ = rearrange(t, "b -> b 1 1 1")
   251	        r_ = rearrange(r, "b -> b 1 1 1")
   252	
   253	        cond_strength_aelq = torch.sigmoid(torch.randn(B, device=device) * self.args.cond_strength_aelq_list[1] + self.args.cond_strength_aelq_list[0])
   254	        cond_strength_aelq = rearrange(cond_strength_aelq, "b -> b 1 1 1")
   255	
   256	        eps = torch.randn_like(lq)
   257	        _, lq_weak, lq_noised, lq_mixed, z_weak, z_noised, z_mixed = self._prepare_cfg_conditions_distill(B, device, lq, z, cond_strength_aelq)
   258	
   259	        z_t = (1 - t_) * hq + t_ * eps
   260	        v_target = eps - hq
   261	        inp_mixed = torch.cat([lq_mixed, z_t], dim=1)
   262	
   263	        v = self._teacher_target(model, model_tea, t, t_, lq_noised, lq_weak, z_t, z_noised, z_weak, z_mixed, v_target)
   264	
   265	        rng_state = torch.cuda.get_rng_state()
   266	        v_current = model(inp_mixed, t=t, r=t, z=z_mixed)
   267	        v_loss = ((v_current - v) ** 2).mean()
   268	
   269	        u_loss = self._rcgm_consistency(model, rng_state, inp_mixed, lq_mixed, z_t, z_mixed, t, r, t_, r_, v, DELTA_T, RCGM_N)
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

exec
/bin/bash -lc "git show HEAD:train_vosr_distill.py | nl -ba | sed -n '360,620p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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

exec
/bin/bash -lc "git show HEAD:vosr.py | nl -ba | sed -n '245,330p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   245	    def loss_fm_distill_rcgm_improved(self, model, lq, hq, z=None, model_tea=None):
   246	        B, device = hq.size(0), hq.device
   247	        DELTA_T = getattr(self.args, 'rcgm_delta_t', 0.01)
   248	        RCGM_N = getattr(self.args, 'rcgm_n_steps', 2)
   249	        t, r = self.sample_t_r_v1(B, device)
   250	        t_ = rearrange(t, "b -> b 1 1 1")
   251	        r_ = rearrange(r, "b -> b 1 1 1")
   252	
   253	        cond_strength_aelq = torch.sigmoid(torch.randn(B, device=device) * self.args.cond_strength_aelq_list[1] + self.args.cond_strength_aelq_list[0])
   254	        cond_strength_aelq = rearrange(cond_strength_aelq, "b -> b 1 1 1")
   255	
   256	        eps = torch.randn_like(lq)
   257	        _, lq_weak, lq_noised, lq_mixed, z_weak, z_noised, z_mixed = self._prepare_cfg_conditions_distill(B, device, lq, z, cond_strength_aelq)
   258	
   259	        z_t = (1 - t_) * hq + t_ * eps
   260	        v_target = eps - hq
   261	        inp_mixed = torch.cat([lq_mixed, z_t], dim=1)
   262	
   263	        v = self._teacher_target(model, model_tea, t, t_, lq_noised, lq_weak, z_t, z_noised, z_weak, z_mixed, v_target)
   264	
   265	        rng_state = torch.cuda.get_rng_state()
   266	        v_current = model(inp_mixed, t=t, r=t, z=z_mixed)
   267	        v_loss = ((v_current - v) ** 2).mean()
   268	
   269	        u_loss = self._rcgm_consistency(model, rng_state, inp_mixed, lq_mixed, z_t, z_mixed, t, r, t_, r_, v, DELTA_T, RCGM_N)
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

exec
/bin/bash -lc "git show HEAD:dataloaders/realesrgan_gpu.py | nl -ba | sed -n '1,320p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	import os
     2	import numpy as np
     3	import cv2
     4	import glob
     5	import math
     6	import yaml
     7	import random
     8	from collections import OrderedDict
     9	import torch
    10	import torch.nn.functional as F
    11	
    12	from basicsr.data.transforms import augment
    13	from basicsr.data.degradations import circular_lowpass_kernel, random_mixed_kernels
    14	from basicsr.utils import DiffJPEG, USMSharp, img2tensor, tensor2img
    15	from basicsr.utils.img_process_util import filter2D
    16	from basicsr.data.degradations import random_add_gaussian_noise_pt, random_add_poisson_noise_pt
    17	from torchvision.transforms.functional import (adjust_brightness, adjust_contrast, adjust_hue, adjust_saturation,
    18	                                               normalize, rgb_to_grayscale)
    19	
    20	cur_path = os.path.dirname(os.path.abspath(__file__))
    21	
    22	def ordered_yaml():
    23	    """Support OrderedDict for yaml.
    24	
    25	    Returns:
    26	        yaml Loader and Dumper.
    27	    """
    28	    try:
    29	        from yaml import CDumper as Dumper
    30	        from yaml import CLoader as Loader
    31	    except ImportError:
    32	        from yaml import Dumper, Loader
    33	
    34	    _mapping_tag = yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG
    35	
    36	    def dict_representer(dumper, data):
    37	        return dumper.represent_dict(data.items())
    38	
    39	    def dict_constructor(loader, node):
    40	        return OrderedDict(loader.construct_pairs(node))
    41	
    42	    Dumper.add_representer(OrderedDict, dict_representer)
    43	    Loader.add_constructor(_mapping_tag, dict_constructor)
    44	    return Loader, Dumper
    45	
    46	def opt_parse(opt_path):
    47	    with open(opt_path, mode='r') as f:
    48	        Loader, _ = ordered_yaml()
    49	        opt = yaml.load(f, Loader=Loader)  # ignore_security_alert_wait_for_fix RCE
    50	
    51	    return opt
    52	
    53	class RealESRGAN_degradation(object):
    54	    def __init__(self, opt_name='params_realesrgan.yml', device='cpu'):
    55	        opt_path = f'{cur_path}/{opt_name}'
    56	        self.opt = opt_parse(opt_path)
    57	        self.device = device #torch.device('cpu')
    58	        optk = self.opt['kernel_info']       
    59	
    60	        # blur settings for the first degradation
    61	        self.blur_kernel_size = optk['blur_kernel_size']
    62	        self.kernel_list = optk['kernel_list']
    63	        self.kernel_prob = optk['kernel_prob']
    64	        self.blur_sigma = optk['blur_sigma']
    65	        self.betag_range = optk['betag_range']
    66	        self.betap_range = optk['betap_range']
    67	        self.sinc_prob = optk['sinc_prob']
    68	
    69	        # second degradation
    70	        self.second_order_prob = self.opt['second_order_prob']
    71	        self.first_order_prob = self.opt['first_order_prob']
    72	
    73	        # blur settings for the second degradation
    74	        self.blur_kernel_size2 = optk['blur_kernel_size2']
    75	        self.kernel_list2 = optk['kernel_list2']
    76	        self.kernel_prob2 = optk['kernel_prob2']
    77	        self.blur_sigma2 = optk['blur_sigma2']
    78	        self.betag_range2 = optk['betag_range2']
    79	        self.betap_range2 = optk['betap_range2']
    80	        self.sinc_prob2 = optk['sinc_prob2']
    81	
    82	        # a final sinc filter
    83	        self.final_sinc_prob = optk['final_sinc_prob']
    84	
    85	        self.kernel_range = [2 * v + 1 for v in range(3, 11)]  # kernel size ranges from 7 to 21
    86	        self.pulse_tensor = torch.zeros(21, 21).float()  # convolving with pulse tensor brings no blurry effect
    87	        self.pulse_tensor[10, 10] = 1
    88	
    89	        self.jpeger = DiffJPEG(differentiable=False).to(self.device)
    90	        self.usm_shaper = USMSharp().to(self.device)
    91	    
    92	    def color_jitter_pt(self, img, brightness, contrast, saturation, hue):
    93	        fn_idx = torch.randperm(4)
    94	        for fn_id in fn_idx:
    95	            if fn_id == 0 and brightness is not None:
    96	                brightness_factor = torch.tensor(1.0).uniform_(brightness[0], brightness[1]).item()
    97	                img = adjust_brightness(img, brightness_factor)
    98	
    99	            if fn_id == 1 and contrast is not None:
   100	                contrast_factor = torch.tensor(1.0).uniform_(contrast[0], contrast[1]).item()
   101	                img = adjust_contrast(img, contrast_factor)
   102	
   103	            if fn_id == 2 and saturation is not None:
   104	                saturation_factor = torch.tensor(1.0).uniform_(saturation[0], saturation[1]).item()
   105	                img = adjust_saturation(img, saturation_factor)
   106	
   107	            if fn_id == 3 and hue is not None:
   108	                hue_factor = torch.tensor(1.0).uniform_(hue[0], hue[1]).item()
   109	                img = adjust_hue(img, hue_factor)
   110	        return img
   111	
   112	    def random_augment(self, img_gt):
   113	        # random horizontal flip
   114	        # img_gt, status = augment(img_gt, hflip=True, rotation=False, return_status=True)
   115	        """
   116	        # random color jitter 
   117	        if np.random.uniform() < self.opt['color_jitter_prob']:
   118	            jitter_val = np.random.uniform(-shift, shift, 3).astype(np.float32)
   119	            img_gt = img_gt + jitter_val
   120	            img_gt = np.clip(img_gt, 0, 1)    
   121	
   122	        # random grayscale
   123	        if np.random.uniform() < self.opt['gray_prob']:
   124	            #img_gt = cv2.cvtColor(img_gt, cv2.COLOR_BGR2GRAY)
   125	            img_gt = cv2.cvtColor(img_gt, cv2.COLOR_RGB2GRAY)
   126	            img_gt = np.tile(img_gt[:, :, None], [1, 1, 3])
   127	        """
   128	        # BGR to RGB, HWC to CHW, numpy to tensor
   129	        # img_gt = img2tensor([img_gt], bgr2rgb=False, float32=True)[0].unsqueeze(0)
   130	
   131	        return img_gt
   132	
   133	    def random_kernels(self):
   134	        # ------------------------ Generate kernels (used in the first degradation) ------------------------ #
   135	        kernel_size = random.choice(self.kernel_range)
   136	        if np.random.uniform() < self.sinc_prob:
   137	            # this sinc filter setting is for kernels ranging from [7, 21]
   138	            if kernel_size < 13:
   139	                omega_c = np.random.uniform(np.pi / 3, np.pi)
   140	            else:
   141	                omega_c = np.random.uniform(np.pi / 5, np.pi)
   142	            kernel = circular_lowpass_kernel(omega_c, kernel_size, pad_to=False)
   143	        else:
   144	            kernel = random_mixed_kernels(
   145	                    self.kernel_list,
   146	                    self.kernel_prob,
   147	                    kernel_size,
   148	                    self.blur_sigma,
   149	                    self.blur_sigma, [-math.pi, math.pi],
   150	                    self.betag_range,
   151	                    self.betap_range,
   152	                    noise_range=None)
   153	        # pad kernel
   154	        pad_size = (21 - kernel_size) // 2
   155	        kernel = np.pad(kernel, ((pad_size, pad_size), (pad_size, pad_size)))
   156	
   157	        # ------------------------ Generate kernels (used in the second degradation) ------------------------ #
   158	        kernel_size = random.choice(self.kernel_range)
   159	        if np.random.uniform() < self.sinc_prob2:
   160	            if kernel_size < 13:
   161	                omega_c = np.random.uniform(np.pi / 3, np.pi)
   162	            else:
   163	                omega_c = np.random.uniform(np.pi / 5, np.pi)
   164	            kernel2 = circular_lowpass_kernel(omega_c, kernel_size, pad_to=False)
   165	        else:
   166	            kernel2 = random_mixed_kernels(
   167	                self.kernel_list2,
   168	                self.kernel_prob2,
   169	                kernel_size,
   170	                self.blur_sigma2,
   171	                self.blur_sigma2, [-math.pi, math.pi],
   172	                self.betag_range2,
   173	                self.betap_range2,
   174	                noise_range=None)
   175	
   176	        # pad kernel
   177	        pad_size = (21 - kernel_size) // 2
   178	        kernel2 = np.pad(kernel2, ((pad_size, pad_size), (pad_size, pad_size)))
   179	
   180	        # ------------------------------------- sinc kernel ------------------------------------- #
   181	        if np.random.uniform() < self.final_sinc_prob:
   182	            kernel_size = random.choice(self.kernel_range)
   183	            omega_c = np.random.uniform(np.pi / 3, np.pi)
   184	            sinc_kernel = circular_lowpass_kernel(omega_c, kernel_size, pad_to=21)
   185	            sinc_kernel = torch.FloatTensor(sinc_kernel)
   186	        else:
   187	            sinc_kernel = self.pulse_tensor
   188	
   189	        kernel = torch.FloatTensor(kernel)
   190	        kernel2 = torch.FloatTensor(kernel2) 
   191	
   192	        return kernel, kernel2, sinc_kernel
   193	
   194	    @torch.no_grad()
   195	    def degrade_process(self, img_gt, resize_bak=False):
   196	        """
   197	        img_gt: GPU Tensor of shape (B, C, H, W) in [0, 1].
   198	        """
   199	        img_gt = img_gt.to(self.device)
   200	        if img_gt.dim() == 3:
   201	            img_gt = img_gt.unsqueeze(0)
   202	
   203	        batch_size = img_gt.size(0)
   204	        ori_h, ori_w = img_gt.size()[2:4]
   205	
   206	        kernel1, kernel2, sinc_kernel = self.random_kernels()
   207	        kernel1, kernel2, sinc_kernel = kernel1.to(self.device), kernel2.to(self.device), sinc_kernel.to(self.device)
   208	        
   209	        #scale_final = random.randint(4, 16)
   210	        scale_final = self.opt['scale']
   211	        out = img_gt
   212	
   213	        if random.random() > self.second_order_prob and random.random() > self.first_order_prob:
   214	            mode = random.choice(['bicubic'])
   215	            out = F.interpolate(out, size=(ori_h//scale_final, ori_w//scale_final), mode=mode)
   216	
   217	        if random.random() < self.first_order_prob and random.random() > self.second_order_prob:
   218	            # ----------------------- The first degradation process ----------------------- #
   219	            # blur
   220	            if kernel1.dim() == 2:
   221	                kernel1 = kernel1.unsqueeze(0).unsqueeze(0).repeat(batch_size, 1, 1, 1)
   222	            elif kernel1.dim() == 3:
   223	                kernel1 = kernel1.unsqueeze(0).repeat(batch_size, 1, 1, 1)
   224	            elif kernel1.dim() == 4 and kernel1.size(0) == 1: # [1, 1, k, k]
   225	                kernel1 = kernel1.repeat(batch_size, 1, 1, 1)
   226	
   227	            out = filter2D(out.contiguous(), kernel1)
   228	            # random resize
   229	            updown_type = random.choices(['up', 'down', 'keep'], self.opt['resize_prob'])[0]
   230	            if updown_type == 'up':
   231	                scale = np.random.uniform(1, self.opt['resize_range'][1])
   232	            elif updown_type == 'down':
   233	                scale = np.random.uniform(self.opt['resize_range'][0], 1)
   234	            else:
   235	                scale = 1
   236	            mode = random.choice(['area', 'bilinear', 'bicubic'])
   237	            out = F.interpolate(out, scale_factor=scale, mode=mode)
   238	            # noise
   239	            gray_noise_prob = self.opt['gray_noise_prob']
   240	            if np.random.uniform() < self.opt['gaussian_noise_prob']:
   241	                out = random_add_gaussian_noise_pt(
   242	                    out, sigma_range=self.opt['noise_range'], clip=True, rounds=False, gray_prob=gray_noise_prob)
   243	            else:
   244	                out = random_add_poisson_noise_pt(
   245	                    out,
   246	                    scale_range=self.opt['poisson_scale_range'],
   247	                    gray_prob=gray_noise_prob,
   248	                    clip=True,
   249	                    rounds=False)
   250	            # JPEG compression
   251	            jpeg_p = out.new_zeros(out.size(0)).uniform_(*self.opt['jpeg_range'])
   252	            out = torch.clamp(out, 0, 1)
   253	            out = self.jpeger(out, quality=jpeg_p)
   254	            mode = random.choice(['area', 'bilinear', 'bicubic'])
   255	            out = F.interpolate(out, size=(ori_h // scale_final, ori_w // scale_final), mode=mode)
   256	
   257	        if random.random() < self.first_order_prob and random.random() < self.second_order_prob:
   258	            # ----------------------- The first degradation process ----------------------- #
   259	            # blur
   260	            if kernel1.dim() == 2:
   261	                kernel1 = kernel1.unsqueeze(0).unsqueeze(0).repeat(batch_size, 1, 1, 1)
   262	            elif kernel1.dim() == 3:
   263	                kernel1 = kernel1.unsqueeze(0).repeat(batch_size, 1, 1, 1)
   264	            elif kernel1.dim() == 4 and kernel1.size(0) == 1: # [1, 1, k, k]
   265	                kernel1 = kernel1.repeat(batch_size, 1, 1, 1)
   266	
   267	            out = filter2D(out.contiguous(), kernel1)
   268	            # random resize
   269	            updown_type = random.choices(['up', 'down', 'keep'], self.opt['resize_prob'])[0]
   270	            if updown_type == 'up':
   271	                scale = np.random.uniform(1, self.opt['resize_range'][1])
   272	            elif updown_type == 'down':
   273	                scale = np.random.uniform(self.opt['resize_range'][0], 1)
   274	            else:
   275	                scale = 1
   276	            mode = random.choice(['area', 'bilinear', 'bicubic'])
   277	            out = F.interpolate(out, scale_factor=scale, mode=mode)
   278	            # noise
   279	            gray_noise_prob = self.opt['gray_noise_prob']
   280	            if np.random.uniform() < self.opt['gaussian_noise_prob']:
   281	                out = random_add_gaussian_noise_pt(
   282	                    out, sigma_range=self.opt['noise_range'], clip=True, rounds=False, gray_prob=gray_noise_prob)
   283	            else:
   284	                out = random_add_poisson_noise_pt(
   285	                    out,
   286	                    scale_range=self.opt['poisson_scale_range'],
   287	                    gray_prob=gray_noise_prob,
   288	                    clip=True,
   289	                    rounds=False)
   290	            # JPEG compression
   291	            jpeg_p = out.new_zeros(out.size(0)).uniform_(*self.opt['jpeg_range'])
   292	            out = torch.clamp(out, 0, 1)
   293	            out = self.jpeger(out, quality=jpeg_p)
   294	
   295	            # ----------------------- The second degradation process ----------------------- #
   296	            # blur
   297	            if np.random.uniform() < self.opt['second_blur_prob']:
   298	                if kernel2.dim() == 2:
   299	                    kernel2 = kernel2.unsqueeze(0).unsqueeze(0).repeat(batch_size, 1, 1, 1)
   300	                elif kernel2.dim() == 3:
   301	                    kernel2 = kernel2.unsqueeze(0).repeat(batch_size, 1, 1, 1)
   302	                elif kernel2.dim() == 4 and kernel2.size(0) == 1:
   303	                    kernel2 = kernel2.repeat(batch_size, 1, 1, 1)
   304	                out = filter2D(out.contiguous(), kernel2)
   305	            # random resize
   306	            updown_type = random.choices(['up', 'down', 'keep'], self.opt['resize_prob2'])[0]
   307	            if updown_type == 'up':
   308	                scale = np.random.uniform(1, self.opt['resize_range2'][1])
   309	            elif updown_type == 'down':
   310	                scale = np.random.uniform(self.opt['resize_range2'][0], 1)
   311	            else:
   312	                scale = 1
   313	            mode = random.choice(['area', 'bilinear', 'bicubic'])
   314	            out = F.interpolate(
   315	                out, size=(int(ori_h / scale_final * scale), int(ori_w / scale_final * scale)), mode=mode)
   316	            # noise
   317	            gray_noise_prob = self.opt['gray_noise_prob2']
   318	            if np.random.uniform() < self.opt['gaussian_noise_prob2']:
   319	                out = random_add_gaussian_noise_pt(
   320	                    out, sigma_range=self.opt['noise_range2'], clip=True, rounds=False, gray_prob=gray_noise_prob)

exec
/bin/bash -lc "git show HEAD:dataloaders/realsr_dataset.py | nl -ba | sed -n '1,300p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
   231	
   232	    return loader

exec
/bin/bash -lc "git show HEAD:inference_vosr_onestep.py | nl -ba | sed -n '1,260p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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

exec
/bin/bash -lc 'git show HEAD:configs/train_yml/multi_step/VOSR_0.5B.yml | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	
     2	train_dataset_config: configs/train_txt/train_dataset_txt.txt
     3	suffix: ''
     4	
     5	
     6	test_lq_dir: preset/datasets/RealSR/test_LR
     7	test_gt_dir: preset/datasets/RealSR/test_HR
     8	test_upscale: 4
     9	
    10	infer_steps: 25
    11	resolution: 512
    12	train_batch_size: 8
    13	gradient_accumulation_steps: 1
    14	dataloader_num_workers: 8
    15	
    16	# Model configuration
    17	patch_size: 2
    18	mlp_ratio: 4
    19	use_qknorm: True
    20	use_swiglu: True
    21	use_rope: True
    22	use_rmsnorm: True
    23	wo_shift: False
    24	
    25	
    26	dim: 1024
    27	depth: 28
    28	num_heads: 16
    29	
    30	
    31	use_8bit_adam: False
    32	
    33	
    34	# AE
    35	ae_type: sd2
    36	ae_path: preset/ckpts/stable-diffusion-2-1-base
    37	lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth
    38	
    39	
    40	# Training configuration
    41	learning_rate: 5.0e-5
    42	max_train_steps: 400001
    43	checkpointing_steps: 10000
    44	inference_steps: 10000
    45	adam_beta1: 0.9
    46	adam_beta2: 0.95
    47	adam_weight_decay: 1.0e-2
    48	adam_epsilon: 1.0e-08
    49	max_grad_norm: 1.0
    50	lr_scheduler: constant_with_warmup 
    51	lr_warmup_steps: 0
    52	lr_num_cycles: 1
    53	use_ema: True
    54	mixed_precision: bf16
    55	tracker_project_name: vosr
    56	seed: 42
    57	ema_decay: 0.9999
    58	
    59	time_dist: ['uniform', 0, 1.0]
    60	
    61	
    62	
    63	cfg_ratio: 0.1
    64	cfg_scale: -0.5
    65	
    66	
    67	weak_cond_strength_aelq_list: [0.05, 0.25]
    68	
    69	
    70	cond_strength_aelq_list: [5, 1]
    71	
    72	
    73	dinov2_size: 448
    74	enc_type: dinov2b
    75	enc_dim: 768
    76	layer_dinov2b_list: [8] # [2,5,8,11]
    77	
    78	interp_type: lin
    79	
    80	a: 1.0
    81	b: 1.0
    82	
    83	use_pos: False
    84	train_steps: 2
    85	encdim_ratio: 3
    86	t_start: 0
    87	t_end: 1
    88	resume_ckpt: ~
    89	pretrained_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
    90	
    91	# logging
    92	logging_dir: logs
    93	output_dir: exp_vosr/
    94	report_to: none
    95	
    96	
    97	
    98	
    99	dataset_type: 'webdataset' # txt, webdataset
   100	shuffle_buffer: 2000

exec
/bin/bash -lc "git show HEAD:inference_vosr_onestep.py | nl -ba | sed -n '261,560p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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

exec
/bin/bash -lc 'git show HEAD:configs/train_yml/one_step/VOSR_0.5B.yml | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	train_dataset_config: configs/train_txt/train_dataset_txt.txt
     2	suffix: ''
     3	
     4	test_lq_dir: preset/datasets/RealSR/test_LR
     5	test_gt_dir: preset/datasets/RealSR/test_HR
     6	test_upscale: 4
     7	
     8	infer_steps: 1
     9	resolution: 512
    10	train_batch_size: 32
    11	gradient_accumulation_steps: 1
    12	dataloader_num_workers: 16
    13	
    14	# Model configuration
    15	
    16	patch_size: 2
    17	mlp_ratio: 4
    18	use_qknorm: True
    19	use_swiglu: True
    20	use_rope: True
    21	use_rmsnorm: True
    22	wo_shift: False
    23	
    24	dim: 1024
    25	depth: 28
    26	num_heads: 16
    27	
    28	use_8bit_adam: False
    29	
    30	
    31	ae_type: sd2
    32	ae_path: preset/ckpts/stable-diffusion-2-1-base
    33	lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth
    34	
    35	
    36	# Training configuration
    37	learning_rate: 2.0e-5
    38	max_train_steps: 100001
    39	checkpointing_steps: 5000
    40	inference_steps: 5000
    41	adam_beta1: 0.9
    42	adam_beta2: 0.95
    43	adam_weight_decay: 1.0e-2
    44	adam_epsilon: 1.0e-08
    45	max_grad_norm: 1.0
    46	lr_scheduler: constant_with_warmup 
    47	lr_warmup_steps: 0
    48	lr_num_cycles: 1
    49	
    50	use_ema: True
    51	mixed_precision: bf16
    52	tracker_project_name: vosr
    53	seed: 42
    54	ema_decay: 0.9999
    55	
    56	time_dist: ['uniform', 0, 1.0]
    57	
    58	
    59	
    60	cfg_ratio: 0.1
    61	cfg_scale: 0.5
    62	
    63	teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
    64	
    65	
    66	
    67	weak_cond_strength_aelq: 0.1
    68	weak_cond_strength_aelq_list: [0.05, 0.25]
    69	
    70	
    71	
    72	cond_strength_aelq_list: [5, 1]
    73	
    74	
    75	dinov2_size: 448
    76	enc_type: dinov2b
    77	enc_dim: 768
    78	layer_dinov2b_list: [8] # [2,5,8,11]
    79	
    80	interp_type: lin
    81	
    82	u_weight: 1.0
    83	a: 1.0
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
   103	dataset_type: 'webdataset' # txt, webdataset
   104	shuffle_buffer: 2000

exec
/bin/bash -lc 'for f in configs/train_yml/one_step/VOSR_0.5B.yml configs/train_yml/multi_step/VOSR_0.5B.yml; do git show HEAD:$f | nl -ba; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	train_dataset_config: configs/train_txt/train_dataset_txt.txt
     2	suffix: ''
     3	
     4	test_lq_dir: preset/datasets/RealSR/test_LR
     5	test_gt_dir: preset/datasets/RealSR/test_HR
     6	test_upscale: 4
     7	
     8	infer_steps: 1
     9	resolution: 512
    10	train_batch_size: 32
    11	gradient_accumulation_steps: 1
    12	dataloader_num_workers: 16
    13	
    14	# Model configuration
    15	
    16	patch_size: 2
    17	mlp_ratio: 4
    18	use_qknorm: True
    19	use_swiglu: True
    20	use_rope: True
    21	use_rmsnorm: True
    22	wo_shift: False
    23	
    24	dim: 1024
    25	depth: 28
    26	num_heads: 16
    27	
    28	use_8bit_adam: False
    29	
    30	
    31	ae_type: sd2
    32	ae_path: preset/ckpts/stable-diffusion-2-1-base
    33	lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth
    34	
    35	
    36	# Training configuration
    37	learning_rate: 2.0e-5
    38	max_train_steps: 100001
    39	checkpointing_steps: 5000
    40	inference_steps: 5000
    41	adam_beta1: 0.9
    42	adam_beta2: 0.95
    43	adam_weight_decay: 1.0e-2
    44	adam_epsilon: 1.0e-08
    45	max_grad_norm: 1.0
    46	lr_scheduler: constant_with_warmup 
    47	lr_warmup_steps: 0
    48	lr_num_cycles: 1
    49	
    50	use_ema: True
    51	mixed_precision: bf16
    52	tracker_project_name: vosr
    53	seed: 42
    54	ema_decay: 0.9999
    55	
    56	time_dist: ['uniform', 0, 1.0]
    57	
    58	
    59	
    60	cfg_ratio: 0.1
    61	cfg_scale: 0.5
    62	
    63	teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
    64	
    65	
    66	
    67	weak_cond_strength_aelq: 0.1
    68	weak_cond_strength_aelq_list: [0.05, 0.25]
    69	
    70	
    71	
    72	cond_strength_aelq_list: [5, 1]
    73	
    74	
    75	dinov2_size: 448
    76	enc_type: dinov2b
    77	enc_dim: 768
    78	layer_dinov2b_list: [8] # [2,5,8,11]
    79	
    80	interp_type: lin
    81	
    82	u_weight: 1.0
    83	a: 1.0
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
   103	dataset_type: 'webdataset' # txt, webdataset
   104	shuffle_buffer: 2000
     1	
     2	train_dataset_config: configs/train_txt/train_dataset_txt.txt
     3	suffix: ''
     4	
     5	
     6	test_lq_dir: preset/datasets/RealSR/test_LR
     7	test_gt_dir: preset/datasets/RealSR/test_HR
     8	test_upscale: 4
     9	
    10	infer_steps: 25
    11	resolution: 512
    12	train_batch_size: 8
    13	gradient_accumulation_steps: 1
    14	dataloader_num_workers: 8
    15	
    16	# Model configuration
    17	patch_size: 2
    18	mlp_ratio: 4
    19	use_qknorm: True
    20	use_swiglu: True
    21	use_rope: True
    22	use_rmsnorm: True
    23	wo_shift: False
    24	
    25	
    26	dim: 1024
    27	depth: 28
    28	num_heads: 16
    29	
    30	
    31	use_8bit_adam: False
    32	
    33	
    34	# AE
    35	ae_type: sd2
    36	ae_path: preset/ckpts/stable-diffusion-2-1-base
    37	lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth
    38	
    39	
    40	# Training configuration
    41	learning_rate: 5.0e-5
    42	max_train_steps: 400001
    43	checkpointing_steps: 10000
    44	inference_steps: 10000
    45	adam_beta1: 0.9
    46	adam_beta2: 0.95
    47	adam_weight_decay: 1.0e-2
    48	adam_epsilon: 1.0e-08
    49	max_grad_norm: 1.0
    50	lr_scheduler: constant_with_warmup 
    51	lr_warmup_steps: 0
    52	lr_num_cycles: 1
    53	use_ema: True
    54	mixed_precision: bf16
    55	tracker_project_name: vosr
    56	seed: 42
    57	ema_decay: 0.9999
    58	
    59	time_dist: ['uniform', 0, 1.0]
    60	
    61	
    62	
    63	cfg_ratio: 0.1
    64	cfg_scale: -0.5
    65	
    66	
    67	weak_cond_strength_aelq_list: [0.05, 0.25]
    68	
    69	
    70	cond_strength_aelq_list: [5, 1]
    71	
    72	
    73	dinov2_size: 448
    74	enc_type: dinov2b
    75	enc_dim: 768
    76	layer_dinov2b_list: [8] # [2,5,8,11]
    77	
    78	interp_type: lin
    79	
    80	a: 1.0
    81	b: 1.0
    82	
    83	use_pos: False
    84	train_steps: 2
    85	encdim_ratio: 3
    86	t_start: 0
    87	t_end: 1
    88	resume_ckpt: ~
    89	pretrained_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
    90	
    91	# logging
    92	logging_dir: logs
    93	output_dir: exp_vosr/
    94	report_to: none
    95	
    96	
    97	
    98	
    99	dataset_type: 'webdataset' # txt, webdataset
   100	shuffle_buffer: 2000

exec
/bin/bash -lc "git show HEAD:dataloaders/realsr_dataset.py | nl -ba | sed -n '1,245p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
   231	
   232	    return loader

exec
/bin/bash -lc "git show HEAD:train_vosr_distill.py | nl -ba | sed -n '1,130p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc "git show HEAD:inference_vosr_onestep.py | nl -ba | sed -n '299,500p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc "git show HEAD:dataloaders/realesrgan_gpu.py | nl -ba | sed -n '315,460p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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

 succeeded in 0ms:
     1	import os
     2	import yaml
     3	import copy, glob
     4	import logging
     5	from collections import OrderedDict
     6	from tqdm import tqdm
     7	from models.lightningdit import LightningDiT
     8	from pathlib import Path
     9	from vosr import VOSR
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
    20	from accelerate.utils import DistributedType, ProjectConfiguration, set_seed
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
    31	import math, json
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
    85	         
    86	
    87	def _resolve_ckpt_dir(weight_file_path):
    88	    """
    89	    Given a weight file like .../checkpoint-00010000/clean_weights/ema_model.safetensors,
    90	    walk up to find the checkpoint-XXXXXXXX directory and parse global_step.
    91	    Returns: (ckpt_dir, global_step)  or  (None, 0).
    92	    """
    93	    cur = os.path.abspath(weight_file_path)
    94	    for _ in range(5):
    95	        cur = os.path.dirname(cur)
    96	        basename = os.path.basename(cur)
    97	        if basename.startswith("checkpoint-"):
    98	            try:
    99	                step = int(basename.split("-")[-1])
   100	            except ValueError:
   101	                step = 0
   102	            return cur, step
   103	    return None, 0
   104	
   105	
   106	def find_latest_checkpoint(args):
   107	    """
   108	    Resolve checkpoint path and parse global step.
   109	    - If args.resume_ckpt is a .safetensors / .pth file, trace up to find
   110	      the checkpoint-XXXXXXXX directory for accelerator.load_state().
   111	    - Otherwise auto-discover the latest checkpoint directory.
   112	    Returns: (resume_dir, global_step)
   113	    """
   114	    checkpoint_dir = f"{args.output_dir}/checkpoints"
   115	    resume_ckpt = args.resume_ckpt
   116	
   117	    if resume_ckpt is not None and resume_ckpt != "":
   118	        if os.path.isfile(resume_ckpt):
   119	            ckpt_dir, step = _resolve_ckpt_dir(resume_ckpt)
   120	            if ckpt_dir is not None:
   121	                print(f"resume_ckpt file: {resume_ckpt} -> checkpoint dir: {ckpt_dir} (Step {step})")
   122	                return ckpt_dir, step
   123	            else:
   124	                raise ValueError(
   125	                    f"Cannot locate checkpoint-XXXXXXXX directory from: {resume_ckpt}"
   126	                )
   127	        elif os.path.isdir(resume_ckpt):
   128	            try:
   129	                step = int(os.path.basename(os.path.normpath(resume_ckpt)).split("-")[-1])
   130	            except ValueError:

 succeeded in 0ms:
   315	                out, size=(int(ori_h / scale_final * scale), int(ori_w / scale_final * scale)), mode=mode)
   316	            # noise
   317	            gray_noise_prob = self.opt['gray_noise_prob2']
   318	            if np.random.uniform() < self.opt['gaussian_noise_prob2']:
   319	                out = random_add_gaussian_noise_pt(
   320	                    out, sigma_range=self.opt['noise_range2'], clip=True, rounds=False, gray_prob=gray_noise_prob)
   321	            else:
   322	                out = random_add_poisson_noise_pt(
   323	                    out,
   324	                    scale_range=self.opt['poisson_scale_range2'],
   325	                    gray_prob=gray_noise_prob,
   326	                    clip=True,
   327	                    rounds=False)
   328	
   329	            # JPEG compression + the final sinc filter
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

exec
/bin/bash -lc "git grep -n -E 'VOSR_0.5B_(os|ms)|args.json|ScreenSR|RealSR|sd21_lwdecoder|params_realsr|forward_flexible' HEAD -- README.md inference_vosr_onestep.py train_vosr_distill.py dataloaders configs" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
HEAD:README.md:16:[![ScreenSR-ModelScope](https://img.shields.io/badge/ScreenSR-ModelScope-0EA5E9.svg)](https://modelscope.cn/datasets/LULALULALU/ScreenSR)
HEAD:README.md:17:[![ScreenSR-HuggingFace](https://img.shields.io/badge/ScreenSR-HuggingFace-FFB000.svg)](https://huggingface.co/datasets/CSWRY/ScreenSR)
HEAD:README.md:57:- 2026.04.10 Public release: training and inference code, [pretrained checkpoints](https://modelscope.cn/models/LULALULALU/VOSR_CKPT), bundled VAE / decoder assets, and the [ScreenSR](https://modelscope.cn/datasets/LULALULALU/ScreenSR) benchmark. Setup and file layout: [Preparation](#preparation); commands: [Training](#training) and [Inference](#inference).
HEAD:README.md:95:|-- sd21_lwdecoder.pth          # Lightweight decoder for SD2.1 VAE
HEAD:README.md:98:|-- VOSR_0.5B_ms/               # 0.5B multi-step model
HEAD:README.md:99:|-- VOSR_0.5B_os/               # 0.5B one-step (distilled) model
HEAD:README.md:106:For `VOSR-0.5B`, we provide `sd21_lwdecoder.pth`, a lightweight replacement for the original SD2.1 VAE decoder. It achieves comparable overall visual quality in our evaluation, while performing slightly better on text-rich and document-like images.
HEAD:README.md:131:Download the [ScreenSR benchmark from ModelScope](https://modelscope.cn/datasets/LULALULALU/ScreenSR) or [Hugging Face](https://huggingface.co/datasets/CSWRY/ScreenSR), place it wherever you like, and then point `-i` to that folder when running inference.
HEAD:README.md:133:[ScreenSR](https://modelscope.cn/datasets/LULALULALU/ScreenSR) is a real-world paired benchmark for generative SR, built with a screen re-photography pipeline. It provides cleaner references, more diverse content, and broader variation in scenes and scales than existing real-world paired SR benchmarks.
HEAD:README.md:136:  <img src="assets/montage_13x10_256px.jpg" alt="ScreenSR benchmark montage" width="100%">
HEAD:README.md:138:<p align="center"><em>Thumbnail montage of the ScreenSR benchmark, covering diverse scenes, subjects, and multilingual text.</em></p>
HEAD:README.md:195:Two knobs mainly affect the trade-off between faithfulness to the LR input and generative detail (both can be set via CLI to override `args.json`):
HEAD:README.md:200:Benchmark presets (multi-step): for apples-to-apples evaluation we use `--cfg_scale -0.5` on RealSR and `--cfg_scale 0.5` on [ScreenSR](https://modelscope.cn/datasets/LULALULALU/ScreenSR).
HEAD:README.md:203:# Inputs under preset/datasets/inp_data follow RealSR-style evaluation; use --cfg_scale -0.5 (see benchmark presets above).
HEAD:README.md:207:    -c preset/ckpts/VOSR_0.5B_ms \
HEAD:README.md:227:    -c preset/ckpts/VOSR_0.5B_os \
HEAD:configs/train_yml/multi_step/VOSR_0.5B.yml:6:test_lq_dir: preset/datasets/RealSR/test_LR
HEAD:configs/train_yml/multi_step/VOSR_0.5B.yml:7:test_gt_dir: preset/datasets/RealSR/test_HR
HEAD:configs/train_yml/multi_step/VOSR_0.5B.yml:37:lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth
HEAD:configs/train_yml/multi_step/VOSR_0.5B.yml:89:pretrained_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
HEAD:configs/train_yml/multi_step/VOSR_1.4B.yml:6:test_lq_dir: preset/datasets/RealSR/test_LR
HEAD:configs/train_yml/multi_step/VOSR_1.4B.yml:7:test_gt_dir: preset/datasets/RealSR/test_HR
HEAD:configs/train_yml/one_step/VOSR_0.5B.yml:4:test_lq_dir: preset/datasets/RealSR/test_LR
HEAD:configs/train_yml/one_step/VOSR_0.5B.yml:5:test_gt_dir: preset/datasets/RealSR/test_HR
HEAD:configs/train_yml/one_step/VOSR_0.5B.yml:33:lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth
HEAD:configs/train_yml/one_step/VOSR_0.5B.yml:63:teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
HEAD:configs/train_yml/one_step/VOSR_0.5B.yml:92:pretrained_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
HEAD:configs/train_yml/one_step/VOSR_1.4B.yml:4:test_lq_dir: preset/datasets/RealSR/test_LR
HEAD:configs/train_yml/one_step/VOSR_1.4B.yml:5:test_gt_dir: preset/datasets/RealSR/test_HR
HEAD:inference_vosr_onestep.py:34:SD2_LWDECODER_PATH = 'preset/ckpts/sd21_lwdecoder.pth'
HEAD:inference_vosr_onestep.py:94:        candidate = os.path.join(cur, "args.json")
HEAD:inference_vosr_onestep.py:100:        print(f"Warning: args.json not found near {ckpt_path}, using default CLI args only.")
HEAD:inference_vosr_onestep.py:332:    # (2nd timestep embedding). Read from the ckpt's args.json — one-step models carry
HEAD:inference_vosr_onestep.py:441:    model.forward = model.forward_flexible
HEAD:train_vosr_distill.py:414:        json_dir = os.path.join(args.output_dir, "args.json")
HEAD:train_vosr_distill.py:554:    degradation = RealESRGAN_degradation('params_realsr.yml', device=accelerator.device)

exec
/bin/bash -lc 'for p in /mnt/nvme1n1/unit_dataset/satext/train /mnt/nvme1n1/unit_dataset/satext/test /mnt/nvme1n1/unit_dataset/satext_test_level_deg/lv1 /mnt/nvme1n1/unit_dataset/satext_test_level_deg/lv2 /mnt/nvme1n1/unit_dataset/satext_test_level_deg/lv3 /mnt/nvme1n1/unit_dataset/real_text/LQ /mnt/nvme1n1/unit_dataset/real_text/HQ /mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128 /mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR /mnt/sde/hyunbin/LoopedVOSR/VOSR/data/ScreenSR; do if [ -d "$p" ]; then printf '"'%s\\tDIR\\t' \""'$p"; find "$p" -type f | awk '"'BEGIN{IGNORECASE=1} /\\.(png|jpg|jpeg|bmp|tif|tiff|webp)"'$/{n++} END{print n+0}'"'; find \""'$p" -mindepth 1 -maxdepth 2 -type d | head -n 8; else printf '"'%s\\tMISSING\\n' \""'$p"; fi; done' in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 119ms:
/mnt/nvme1n1/unit_dataset/satext/train	DIR	105328
/mnt/nvme1n1/unit_dataset/satext/test	DIR	1000
/mnt/nvme1n1/unit_dataset/satext_test_level_deg/lv1	DIR	1000
/mnt/nvme1n1/unit_dataset/satext_test_level_deg/lv2	DIR	1000
/mnt/nvme1n1/unit_dataset/satext_test_level_deg/lv3	DIR	1000
/mnt/nvme1n1/unit_dataset/real_text/LQ	DIR	847
/mnt/nvme1n1/unit_dataset/real_text/HQ	DIR	847
/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128	DIR	200
/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR
/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_LR
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR	DIR	38
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/.cache
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/.cache/huggingface
/mnt/sde/hyunbin/LoopedVOSR/VOSR/data/ScreenSR	MISSING

codex
The SA-Text train and three synthetic test levels match the stated counts, but the Real-Text count does not: both `LQ` and `HQ` currently contain 847 images, not 849. I’m checking filename pairing and the exact ScreenSR/RealSR layouts before deciding whether any additional existence-class finding is warranted.
exec
/bin/bash -lc "for p in /mnt/nvme1n1/unit_dataset/real_text/LQ /mnt/nvme1n1/unit_dataset/real_text/HQ /mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128 /mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR; do printf '\\n%s\\n' \""'$p"; find "$p" -maxdepth 3 -type f | sort | head -n 25; done' in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 0ms:

/mnt/nvme1n1/unit_dataset/real_text/LQ
/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_001_HR_crop_1.jpg
/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_013_HR_crop_2.jpg
/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_027_HR_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_033_HR_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_085_HR_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_089_HR_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_105_HR_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_115_HR_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_127_HR_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_12_x4_13_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_12_x4_14_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_12_x4_23_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_12_x4_24_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_12_x4_5_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_130_HR_crop_1.jpg
/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_144_HR_crop_1.jpg
/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_156_HR_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_163_HR_crop_1.jpg
/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_181_HR_crop_1.jpg
/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_181_HR_crop_2.jpg
/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_19_x4_51_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_21_x4_16_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_21_x4_5_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_21_x4_9_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_24_x4_21_crop_0.jpg

/mnt/nvme1n1/unit_dataset/real_text/HQ
/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_001_HR_crop_1.jpg
/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_013_HR_crop_2.jpg
/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_027_HR_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_033_HR_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_085_HR_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_089_HR_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_105_HR_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_115_HR_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_127_HR_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_12_x4_13_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_12_x4_14_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_12_x4_23_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_12_x4_24_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_12_x4_5_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_130_HR_crop_1.jpg
/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_144_HR_crop_1.jpg
/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_156_HR_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_163_HR_crop_1.jpg
/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_181_HR_crop_1.jpg
/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_181_HR_crop_2.jpg
/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_19_x4_51_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_21_x4_16_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_21_x4_5_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_21_x4_9_crop_0.jpg
/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_24_x4_21_crop_0.jpg

/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128
/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR/Canon_001_LR4.png
/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR/Canon_002_LR4.png
/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR/Canon_003_LR4.png
/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR/Canon_004_LR4.png
/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR/Canon_005_LR4.png
/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR/Canon_006_LR4.png
/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR/Canon_007_LR4.png
/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR/Canon_008_LR4.png
/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR/Canon_009_LR4.png
/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR/Canon_010_LR4.png
/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR/Canon_011_LR4.png
/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR/Canon_012_LR4.png
/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR/Canon_013_LR4.png
/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR/Canon_014_LR4.png
/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR/Canon_015_LR4.png
/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR/Canon_016_LR4.png
/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR/Canon_017_LR4.png
/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR/Canon_018_LR4.png
/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR/Canon_019_LR4.png
/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR/Canon_020_LR4.png
/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR/Canon_021_LR4.png
/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR/Canon_022_LR4.png
/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR/Canon_023_LR4.png
/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR/Canon_024_LR4.png
/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR/Canon_025_LR4.png

/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/.cache/huggingface/.gitignore
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/.cache/huggingface/CACHEDIR.TAG
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/.gitattributes
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512/001.png
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512/002.png
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512/003.png
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512/004.png
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512/005.png
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512/006.png
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512/007.png
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512/008.png
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512/009.png
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512/010.png
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512/011.png
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512/012.png
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512/013.png
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512/014.png
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512/015.png
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512/016.png
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512/017.png
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512/018.png
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512/019.png
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512/020.png
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512/021.png
/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512/022.png

exec
/bin/bash -lc 'find data/ScreenSR -maxdepth 2 -type d -print && find data/ScreenSR/HR_512 -maxdepth 1 -type f | wc -l && find data/ScreenSR -maxdepth 2 -type f | sort | tail -n 20 && find /mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR -maxdepth 1 -type f | wc -l && find /mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_LR -maxdepth 1 -type f | wc -l' in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 0ms:
data/ScreenSR
data/ScreenSR/HR_512
data/ScreenSR/.cache
data/ScreenSR/.cache/huggingface
65
data/ScreenSR/HR_512/046.png
data/ScreenSR/HR_512/047.png
data/ScreenSR/HR_512/048.png
data/ScreenSR/HR_512/049.png
data/ScreenSR/HR_512/050.png
data/ScreenSR/HR_512/051.png
data/ScreenSR/HR_512/052.png
data/ScreenSR/HR_512/053.png
data/ScreenSR/HR_512/054.png
data/ScreenSR/HR_512/055.png
data/ScreenSR/HR_512/056.png
data/ScreenSR/HR_512/057.png
data/ScreenSR/HR_512/058.png
data/ScreenSR/HR_512/059.png
data/ScreenSR/HR_512/060.png
data/ScreenSR/HR_512/061.png
data/ScreenSR/HR_512/062.png
data/ScreenSR/HR_512/063.png
data/ScreenSR/HR_512/064.png
data/ScreenSR/HR_512/065.png
100
100

exec
/bin/bash -lc 'git show HEAD:models/light_decoder.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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

exec
/bin/bash -lc 'git show HEAD:requirements.txt | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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

exec
/bin/bash -lc 'git show HEAD:dataloaders/params_realsr.yml | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	scale: 4
     2	color_jitter_prob: 0.0
     3	gray_prob: 0.0
     4	
     5	# the first degradation process
     6	resize_prob: [0.2, 0.7, 0.1]  # up, down, keep
     7	resize_range: [0.15, 1.5]
     8	gaussian_noise_prob: 0.5
     9	noise_range: [1, 30]
    10	poisson_scale_range: [0.05, 3.0]
    11	gray_noise_prob: 0.4
    12	jpeg_range: [30, 95]
    13	
    14	# the second degradation process
    15	second_blur_prob: 0.8
    16	resize_prob2: [0.3, 0.4, 0.3]  # up, down, keep
    17	resize_range2: [0.3, 1.2]
    18	gaussian_noise_prob2: 0.5
    19	noise_range2: [1, 25]
    20	poisson_scale_range2: [0.05, 2.5]
    21	gray_noise_prob2: 0.4
    22	jpeg_range2: [30, 95]
    23	
    24	first_order_prob: 1
    25	second_order_prob: 1
    26	
    27	kernel_info:
    28	    blur_kernel_size: 21
    29	    kernel_list: ['iso', 'aniso', 'generalized_iso', 'generalized_aniso', 'plateau_iso', 'plateau_aniso']
    30	    kernel_prob: [0.45, 0.25, 0.12, 0.03, 0.12, 0.03]
    31	    sinc_prob: 0.1
    32	    blur_sigma: [0.2, 3]
    33	    betag_range: [0.5, 4]
    34	    betap_range: [1, 2]
    35	
    36	    blur_kernel_size2: 21
    37	    kernel_list2: ['iso', 'aniso', 'generalized_iso', 'generalized_aniso', 'plateau_iso', 'plateau_aniso']
    38	    kernel_prob2: [0.45, 0.25, 0.12, 0.03, 0.12, 0.03]
    39	    sinc_prob2: 0.1
    40	    blur_sigma2: [0.2, 1.5]
    41	    betag_range2: [0.5, 4]
    42	    betap_range2: [1, 2]
    43	
    44	    final_sinc_prob: 0.8

exec
/bin/bash -lc "git show HEAD:README.md | nl -ba | sed -n '80,250p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
    80	
    81	# create an environment with python >= 3.8
    82	conda create -n vosr python=3.8
    83	conda activate vosr
    84	pip install -r requirements.txt
    85	```
    86	
    87	### &#x1F4E6; Model Weights
    88	
    89	Download all pretrained weights from [ModelScope](https://modelscope.cn/models/LULALULALU/VOSR_CKPT) or [Hugging Face](https://huggingface.co/CSWRY/VOSR), and place them under `preset/ckpts/`. The expected structure:
    90	
    91	```text
    92	preset/ckpts/
    93	|-- Qwen-Image-vae-2d/          # Qwen-Image VAE (2D, for 1.4B models)
    94	|-- stable-diffusion-2-1-base/  # SD2.1 VAE (for 0.5B models)
    95	|-- sd21_lwdecoder.pth          # Lightweight decoder for SD2.1 VAE
    96	|-- torch_cache/                # DINOv2 pretrained weights
    97	|-- VOSR2/                     # VOSR 2.0 one-step (1.4B) model
    98	|-- VOSR_0.5B_ms/               # 0.5B multi-step model
    99	|-- VOSR_0.5B_os/               # 0.5B one-step (distilled) model
   100	|-- VOSR_1.4B_ms/               # 1.4B multi-step model
   101	`-- VOSR_1.4B_os/               # 1.4B one-step (distilled) model
   102	```
   103	
   104	#### VAE and decoder
   105	
   106	For `VOSR-0.5B`, we provide `sd21_lwdecoder.pth`, a lightweight replacement for the original SD2.1 VAE decoder. It achieves comparable overall visual quality in our evaluation, while performing slightly better on text-rich and document-like images.
   107	
   108	When scaling to `VOSR-1.4B`, we adopt the 16-channel Qwen-Image VAE to better preserve input fidelity. Although Qwen-Image is designed for T2I generation, it is released in a video-VAE form, which is unnecessarily slow for image SR inference. We therefore provide `Qwen-Image-vae-2d`, an image-only 2D variant extracted from the original model to remove the overhead of the full 3D design.
   109	
   110	### &#x1F5C2;&#xFE0F; Training Data
   111	
   112	We support two data loading modes, configured via `dataset_type` in the YAML config:
   113	
   114	- `txt` - Each folder contains individual image files. A txt config lists folders with sampling weights.
   115	- `webdataset` - Each folder contains `.tar` shards. Same txt config format, loaded via WebDataset.
   116	
   117	Create a dataset config file (e.g., `configs/train_txt/train_dataset_txt.txt`):
   118	
   119	```text
   120	/path/to/dataset_A, 2
   121	/path/to/dataset_B, 1
   122	/path/to/dataset_C, 1
   123	```
   124	
   125	Each line: `<folder_path>, <sampling_weight>`. Higher weight = more frequent sampling.
   126	
   127	For `txt` mode, each folder should contain HQ images (`.png` / `.jpg`). For `webdataset` mode, each folder should contain `.tar` shards with images inside.
   128	
   129	### &#x1F9EA; New Real-World Paired Benchmark
   130	
   131	Download the [ScreenSR benchmark from ModelScope](https://modelscope.cn/datasets/LULALULALU/ScreenSR) or [Hugging Face](https://huggingface.co/datasets/CSWRY/ScreenSR), place it wherever you like, and then point `-i` to that folder when running inference.
   132	
   133	[ScreenSR](https://modelscope.cn/datasets/LULALULALU/ScreenSR) is a real-world paired benchmark for generative SR, built with a screen re-photography pipeline. It provides cleaner references, more diverse content, and broader variation in scenes and scales than existing real-world paired SR benchmarks.
   134	
   135	<p align="center">
   136	  <img src="assets/montage_13x10_256px.jpg" alt="ScreenSR benchmark montage" width="100%">
   137	</p>
   138	<p align="center"><em>Thumbnail montage of the ScreenSR benchmark, covering diverse scenes, subjects, and multilingual text.</em></p>
   139	
   140	---
   141	
   142	<a id="training"></a>
   143	## &#x1F3CB;&#xFE0F; Training
   144	
   145	The provided training configs disable experiment tracking by default
   146	(`report_to: none`). To enable Weights & Biases logging, run `wandb login`
   147	with your own account and set `report_to: wandb` in the YAML config.
   148	
   149	### Multi-step Training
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

exec
/bin/bash -lc "git show HEAD:tiled_vae.py | nl -ba | sed -n '1,220p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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

exec
/bin/bash -lc "git show HEAD:inference_vosr.py | nl -ba | sed -n '1,420p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
   179	def tiled_latent_inference(
   180	    model, vosr_model, vae, venc, lq_tensor, args,
   181	    device='cuda', light_decoder=None,
   182	):
   183	    """
   184	    Latent-space tiled inference for VOSR DiT (multi-step FM with CFG).
   185	
   186	    1. VAE-encode the full image once.
   187	    2. For each tile, crop the corresponding LQ pixel region, resize to
   188	       dinov2_size, and extract DINOv2 features independently — keeps exact
   189	       spatial correspondence and constant feature shape across tiles.
   190	    3. Generate noise z for the full latent (consistent across overlapping tiles).
   191	    4. For each flow step, tile only the DiT forward pass in latent space
   192	       (with CFG: cond + weak batched together), blend velocity predictions
   193	       with Gaussian weights, then update z globally.
   194	    5. VAE-decode the full result latent once.
   195	    """
   196	    AE_FACTOR = 8
   197	    b = lq_tensor.shape[0]
   198	    patch_size = getattr(args, 'patch_size', 2)
   199	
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

exec
/bin/bash -lc "find data/ScreenSR/HR_512 -maxdepth 1 -type f | wc -l && find data/ScreenSR -maxdepth 2 -type f -name '*.png' | wc -l && find data/ScreenSR -maxdepth 2 -type f | sort | tail -n 5 && ps -eo pid,etimes,cmd | rg -i 'ScreenSR|huggingface|hf download|git lfs'" in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 0ms:
111
111
data/ScreenSR/HR_512/107.png
data/ScreenSR/HR_512/108.png
data/ScreenSR/HR_512/109.png
data/ScreenSR/HR_512/110.png
data/ScreenSR/HR_512/112.png
      1       0 codex-linux-sandbox --sandbox-policy-cwd /mnt/sde/hyunbin/LoopedVOSR --command-cwd /mnt/sde/hyunbin/LoopedVOSR --permission-profile {"type":"managed","file_system":{"type":"restricted","entries":[{"path":{"type":"special","value":{"kind":"root"}},"access":"read"}]},"network":"restricted"} --apply-seccomp-then-exec -- /bin/bash -c __CODEX_SNAPSHOT_OVERRIDE_SET_0="${CODEX_APPLY_PATCH_PRESERVE_LINE_ENDINGS+x}" __CODEX_SNAPSHOT_OVERRIDE_0="${CODEX_APPLY_PATCH_PRESERVE_LINE_ENDINGS-}" __CODEX_SNAPSHOT_OVERRIDE_SET_1="${CODEX_PERMISSION_PROFILE+x}" __CODEX_SNAPSHOT_OVERRIDE_1="${CODEX_PERMISSION_PROFILE-}" __CODEX_SNAPSHOT_OVERRIDE_SET_2="${CODEX_PLUGIN_METRICS_OUTPUT+x}" __CODEX_SNAPSHOT_OVERRIDE_2="${CODEX_PLUGIN_METRICS_OUTPUT-}" __CODEX_SNAPSHOT_OVERRIDE_SET_3="${CODEX_SESSION_ID+x}" __CODEX_SNAPSHOT_OVERRIDE_3="${CODEX_SESSION_ID-}" __CODEX_SNAPSHOT_OVERRIDE_SET_4="${CODEX_THREAD_ID+x}" __CODEX_SNAPSHOT_OVERRIDE_4="${CODEX_THREAD_ID-}" __CODEX_SNAPSHOT_OVERRIDE_SET_5="${CODEX_TOOL_CALL_ID+x}" __CODEX_SNAPSHOT_OVERRIDE_5="${CODEX_TOOL_CALL_ID-}" __CODEX_SNAPSHOT_OVERRIDE_SET_6="${CODEX_VERSION+x}" __CODEX_SNAPSHOT_OVERRIDE_6="${CODEX_VERSION-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_0="${ALL_PROXY+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_0="${ALL_PROXY-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_1="${BUNDLE_HTTPS_PROXY+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_1="${BUNDLE_HTTPS_PROXY-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_2="${BUNDLE_HTTP_PROXY+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_2="${BUNDLE_HTTP_PROXY-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_3="${BUNDLE_NO_PROXY+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_3="${BUNDLE_NO_PROXY-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_4="${BUNDLE_SSL_CA_CERT+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_4="${BUNDLE_SSL_CA_CERT-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_5="${CARGO_HTTP_CAINFO+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_5="${CARGO_HTTP_CAINFO-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_6="${CODEX_CA_CERTIFICATE+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_6="${CODEX_CA_CERTIFICATE-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_7="${CODEX_NETWORK_ALLOW_LOCAL_BINDING+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_7="${CODEX_NETWORK_ALLOW_LOCAL_BINDING-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_8="${CODEX_NETWORK_PROXY_ACTIVE+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_8="${CODEX_NETWORK_PROXY_ACTIVE-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_9="${CODEX_NETWORK_PROXY_ATTRIBUTION+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_9="${CODEX_NETWORK_PROXY_ATTRIBUTION-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_10="${CODEX_NETWORK_PROXY_BROKERED_CREDENTIALS+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_10="${CODEX_NETWORK_PROXY_BROKERED_CREDENTIALS-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_11="${CODEX_NETWORK_PROXY_CREDENTIAL_BROKER_ACTIVE+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_11="${CODEX_NETWORK_PROXY_CREDENTIAL_BROKER_ACTIVE-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_12="${CURL_CA_BUNDLE+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_12="${CURL_CA_BUNDLE-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_13="${DOCKER_HTTPS_PROXY+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_13="${DOCKER_HTTPS_PROXY-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_14="${DOCKER_HTTP_PROXY+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_14="${DOCKER_HTTP_PROXY-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_15="${ELECTRON_GET_USE_PROXY+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_15="${ELECTRON_GET_USE_PROXY-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_16="${FTP_PROXY+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_16="${FTP_PROXY-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_17="${GIT_SSL_CAINFO+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_17="${GIT_SSL_CAINFO-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_18="${HTTPS_PROXY+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_18="${HTTPS_PROXY-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_19="${HTTP_PROXY+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_19="${HTTP_PROXY-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_20="${NODE_EXTRA_CA_CERTS+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_20="${NODE_EXTRA_CA_CERTS-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_21="${NODE_USE_ENV_PROXY+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_21="${NODE_USE_ENV_PROXY-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_22="${NO_PROXY+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_22="${NO_PROXY-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_23="${NPM_CONFIG_CAFILE+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_23="${NPM_CONFIG_CAFILE-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_24="${NPM_CONFIG_HTTPS_PROXY+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_24="${NPM_CONFIG_HTTPS_PROXY-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_25="${NPM_CONFIG_HTTP_PROXY+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_25="${NPM_CONFIG_HTTP_PROXY-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_26="${NPM_CONFIG_NOPROXY+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_26="${NPM_CONFIG_NOPROXY-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_27="${NPM_CONFIG_PROXY+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_27="${NPM_CONFIG_PROXY-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_28="${PIP_CERT+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_28="${PIP_CERT-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_29="${PIP_PROXY+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_29="${PIP_PROXY-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_30="${REQUESTS_CA_BUNDLE+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_30="${REQUESTS_CA_BUNDLE-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_31="${SSL_CERT_FILE+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_31="${SSL_CERT_FILE-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_32="${WSS_PROXY+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_32="${WSS_PROXY-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_33="${WS_PROXY+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_33="${WS_PROXY-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_34="${YARN_HTTPS_PROXY+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_34="${YARN_HTTPS_PROXY-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_35="${YARN_HTTP_PROXY+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_35="${YARN_HTTP_PROXY-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_36="${YARN_NO_PROXY+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_36="${YARN_NO_PROXY-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_37="${all_proxy+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_37="${all_proxy-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_38="${ftp_proxy+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_38="${ftp_proxy-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_39="${http_proxy+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_39="${http_proxy-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_40="${https_proxy+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_40="${https_proxy-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_41="${no_proxy+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_41="${no_proxy-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_42="${npm_config_cafile+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_42="${npm_config_cafile-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_43="${npm_config_http_proxy+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_43="${npm_config_http_proxy-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_44="${npm_config_https_proxy+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_44="${npm_config_https_proxy-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_45="${npm_config_noproxy+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_45="${npm_config_noproxy-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_46="${npm_config_proxy+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_46="${npm_config_proxy-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_47="${ws_proxy+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_47="${ws_proxy-}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_48="${wss_proxy+x}" __CODEX_SNAPSHOT_PROXY_OVERRIDE_48="${wss_proxy-}" __CODEX_SNAPSHOT_PROXY_ENV_SET="${CODEX_NETWORK_PROXY_ACTIVE+x}"  if . '/mnt/nvme1n1/hyunbin/codex_hb/shell_snapshots/01a2646a-8d6b-7053-b7c6-b5db43b75666.1796981037205813976.sh' >/dev/null 2>&1; then :; fi  if [ -n "${__CODEX_SNAPSHOT_OVERRIDE_SET_0}" ]; then   if [ -z "${CODEX_APPLY_PATCH_PRESERVE_LINE_ENDINGS+x}" ] || [ "${CODEX_APPLY_PATCH_PRESERVE_LINE_ENDINGS-}" != "${__CODEX_SNAPSHOT_OVERRIDE_0}" ]; then export CODEX_APPLY_PATCH_PRESERVE_LINE_ENDINGS="${__CODEX_SNAPSHOT_OVERRIDE_0}"; else export CODEX_APPLY_PATCH_PRESERVE_LINE_ENDINGS; fi else builtin unset CODEX_APPLY_PATCH_PRESERVE_LINE_ENDINGS 2>/dev/null || command unset CODEX_APPLY_PATCH_PRESERVE_LINE_ENDINGS; fi builtin unset __CODEX_SNAPSHOT_OVERRIDE_SET_0 __CODEX_SNAPSHOT_OVERRIDE_0 2>/dev/null || command unset __CODEX_SNAPSHOT_OVERRIDE_SET_0 __CODEX_SNAPSHOT_OVERRIDE_0 if [ -n "${__CODEX_SNAPSHOT_OVERRIDE_SET_1}" ]; then   if [ -z "${CODEX_PERMISSION_PROFILE+x}" ] || [ "${CODEX_PERMISSION_PROFILE-}" != "${__CODEX_SNAPSHOT_OVERRIDE_1}" ]; then export CODEX_PERMISSION_PROFILE="${__CODEX_SNAPSHOT_OVERRIDE_1}"; else export CODEX_PERMISSION_PROFILE; fi else builtin unset CODEX_PERMISSION_PROFILE 2>/dev/null || command unset CODEX_PERMISSION_PROFILE; fi builtin unset __CODEX_SNAPSHOT_OVERRIDE_SET_1 __CODEX_SNAPSHOT_OVERRIDE_1 2>/dev/null || command unset __CODEX_SNAPSHOT_OVERRIDE_SET_1 __CODEX_SNAPSHOT_OVERRIDE_1 if [ -n "${__CODEX_SNAPSHOT_OVERRIDE_SET_2}" ]; then   if [ -z "${CODEX_PLUGIN_METRICS_OUTPUT+x}" ] || [ "${CODEX_PLUGIN_METRICS_OUTPUT-}" != "${__CODEX_SNAPSHOT_OVERRIDE_2}" ]; then export CODEX_PLUGIN_METRICS_OUTPUT="${__CODEX_SNAPSHOT_OVERRIDE_2}"; else export CODEX_PLUGIN_METRICS_OUTPUT; fi else builtin unset CODEX_PLUGIN_METRICS_OUTPUT 2>/dev/null || command unset CODEX_PLUGIN_METRICS_OUTPUT; fi builtin unset __CODEX_SNAPSHOT_OVERRIDE_SET_2 __CODEX_SNAPSHOT_OVERRIDE_2 2>/dev/null || command unset __CODEX_SNAPSHOT_OVERRIDE_SET_2 __CODEX_SNAPSHOT_OVERRIDE_2 if [ -n "${__CODEX_SNAPSHOT_OVERRIDE_SET_3}" ]; then   if [ -z "${CODEX_SESSION_ID+x}" ] || [ "${CODEX_SESSION_ID-}" != "${__CODEX_SNAPSHOT_OVERRIDE_3}" ]; then export CODEX_SESSION_ID="${__CODEX_SNAPSHOT_OVERRIDE_3}"; else export CODEX_SESSION_ID; fi else builtin unset CODEX_SESSION_ID 2>/dev/null || command unset CODEX_SESSION_ID; fi builtin unset __CODEX_SNAPSHOT_OVERRIDE_SET_3 __CODEX_SNAPSHOT_OVERRIDE_3 2>/dev/null || command unset __CODEX_SNAPSHOT_OVERRIDE_SET_3 __CODEX_SNAPSHOT_OVERRIDE_3 if [ -n "${__CODEX_SNAPSHOT_OVERRIDE_SET_4}" ]; then   if [ -z "${CODEX_THREAD_ID+x}" ] || [ "${CODEX_THREAD_ID-}" != "${__CODEX_SNAPSHOT_OVERRIDE_4}" ]; then export CODEX_THREAD_ID="${__CODEX_SNAPSHOT_OVERRIDE_4}"; else export CODEX_THREAD_ID; fi else builtin unset CODEX_THREAD_ID 2>/dev/null || command unset CODEX_THREAD_ID; fi builtin unset __CODEX_SNAPSHOT_OVERRIDE_SET_4 __CODEX_SNAPSHOT_OVERRIDE_4 2>/dev/null || command unset __CODEX_SNAPSHOT_OVERRIDE_SET_4 __CODEX_SNAPSHOT_OVERRIDE_4 if [ -n "${__CODEX_SNAPSHOT_OVERRIDE_SET_5}" ]; then   if [ -z "${CODEX_TOOL_CALL_ID+x}" ] || [ "${CODEX_TOOL_CALL_ID-}" != "${__CODEX_SNAPSHOT_OVERRIDE_5}" ]; then export CODEX_TOOL_CALL_ID="${__CODEX_SNAPSHOT_OVERRIDE_5}"; else export CODEX_TOOL_CALL_ID; fi else builtin unset CODEX_TOOL_CALL_ID 2>/dev/null || command unset CODEX_TOOL_CALL_ID; fi builtin unset __CODEX_SNAPSHOT_OVERRIDE_SET_5 __CODEX_SNAPSHOT_OVERRIDE_5 2>/dev/null || command unset __CODEX_SNAPSHOT_OVERRIDE_SET_5 __CODEX_SNAPSHOT_OVERRIDE_5 if [ -n "${__CODEX_SNAPSHOT_OVERRIDE_SET_6}" ]; then   if [ -z "${CODEX_VERSION+x}" ] || [ "${CODEX_VERSION-}" != "${__CODEX_SNAPSHOT_OVERRIDE_6}" ]; then export CODEX_VERSION="${__CODEX_SNAPSHOT_OVERRIDE_6}"; else export CODEX_VERSION; fi else builtin unset CODEX_VERSION 2>/dev/null || command unset CODEX_VERSION; fi builtin unset __CODEX_SNAPSHOT_OVERRIDE_SET_6 __CODEX_SNAPSHOT_OVERRIDE_6 2>/dev/null || command unset __CODEX_SNAPSHOT_OVERRIDE_SET_6 __CODEX_SNAPSHOT_OVERRIDE_6 if [ -n "$__CODEX_SNAPSHOT_PROXY_ENV_SET" ] || [ -n "${CODEX_NETWORK_PROXY_ACTIVE+x}" ]; then if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_0}" ]; then   if [ -z "${ALL_PROXY+x}" ] || [ "${ALL_PROXY-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_0}" ]; then export ALL_PROXY="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_0}"; else export ALL_PROXY; fi else builtin unset ALL_PROXY 2>/dev/null || command unset ALL_PROXY; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_0 __CODEX_SNAPSHOT_PROXY_OVERRIDE_0 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_0 __CODEX_SNAPSHOT_PROXY_OVERRIDE_0 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_1}" ]; then   if [ -z "${BUNDLE_HTTPS_PROXY+x}" ] || [ "${BUNDLE_HTTPS_PROXY-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_1}" ]; then export BUNDLE_HTTPS_PROXY="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_1}"; else export BUNDLE_HTTPS_PROXY; fi else builtin unset BUNDLE_HTTPS_PROXY 2>/dev/null || command unset BUNDLE_HTTPS_PROXY; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_1 __CODEX_SNAPSHOT_PROXY_OVERRIDE_1 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_1 __CODEX_SNAPSHOT_PROXY_OVERRIDE_1 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_2}" ]; then   if [ -z "${BUNDLE_HTTP_PROXY+x}" ] || [ "${BUNDLE_HTTP_PROXY-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_2}" ]; then export BUNDLE_HTTP_PROXY="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_2}"; else export BUNDLE_HTTP_PROXY; fi else builtin unset BUNDLE_HTTP_PROXY 2>/dev/null || command unset BUNDLE_HTTP_PROXY; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_2 __CODEX_SNAPSHOT_PROXY_OVERRIDE_2 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_2 __CODEX_SNAPSHOT_PROXY_OVERRIDE_2 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_3}" ]; then   if [ -z "${BUNDLE_NO_PROXY+x}" ] || [ "${BUNDLE_NO_PROXY-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_3}" ]; then export BUNDLE_NO_PROXY="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_3}"; else export BUNDLE_NO_PROXY; fi else builtin unset BUNDLE_NO_PROXY 2>/dev/null || command unset BUNDLE_NO_PROXY; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_3 __CODEX_SNAPSHOT_PROXY_OVERRIDE_3 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_3 __CODEX_SNAPSHOT_PROXY_OVERRIDE_3 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_4}" ]; then   if [ -z "${BUNDLE_SSL_CA_CERT+x}" ] || [ "${BUNDLE_SSL_CA_CERT-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_4}" ]; then export BUNDLE_SSL_CA_CERT="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_4}"; else export BUNDLE_SSL_CA_CERT; fi else builtin unset BUNDLE_SSL_CA_CERT 2>/dev/null || command unset BUNDLE_SSL_CA_CERT; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_4 __CODEX_SNAPSHOT_PROXY_OVERRIDE_4 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_4 __CODEX_SNAPSHOT_PROXY_OVERRIDE_4 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_5}" ]; then   if [ -z "${CARGO_HTTP_CAINFO+x}" ] || [ "${CARGO_HTTP_CAINFO-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_5}" ]; then export CARGO_HTTP_CAINFO="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_5}"; else export CARGO_HTTP_CAINFO; fi else builtin unset CARGO_HTTP_CAINFO 2>/dev/null || command unset CARGO_HTTP_CAINFO; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_5 __CODEX_SNAPSHOT_PROXY_OVERRIDE_5 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_5 __CODEX_SNAPSHOT_PROXY_OVERRIDE_5 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_6}" ]; then   if [ -z "${CODEX_CA_CERTIFICATE+x}" ] || [ "${CODEX_CA_CERTIFICATE-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_6}" ]; then export CODEX_CA_CERTIFICATE="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_6}"; else export CODEX_CA_CERTIFICATE; fi else builtin unset CODEX_CA_CERTIFICATE 2>/dev/null || command unset CODEX_CA_CERTIFICATE; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_6 __CODEX_SNAPSHOT_PROXY_OVERRIDE_6 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_6 __CODEX_SNAPSHOT_PROXY_OVERRIDE_6 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_7}" ]; then   if [ -z "${CODEX_NETWORK_ALLOW_LOCAL_BINDING+x}" ] || [ "${CODEX_NETWORK_ALLOW_LOCAL_BINDING-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_7}" ]; then export CODEX_NETWORK_ALLOW_LOCAL_BINDING="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_7}"; else export CODEX_NETWORK_ALLOW_LOCAL_BINDING; fi else builtin unset CODEX_NETWORK_ALLOW_LOCAL_BINDING 2>/dev/null || command unset CODEX_NETWORK_ALLOW_LOCAL_BINDING; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_7 __CODEX_SNAPSHOT_PROXY_OVERRIDE_7 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_7 __CODEX_SNAPSHOT_PROXY_OVERRIDE_7 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_8}" ]; then   if [ -z "${CODEX_NETWORK_PROXY_ACTIVE+x}" ] || [ "${CODEX_NETWORK_PROXY_ACTIVE-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_8}" ]; then export CODEX_NETWORK_PROXY_ACTIVE="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_8}"; else export CODEX_NETWORK_PROXY_ACTIVE; fi else builtin unset CODEX_NETWORK_PROXY_ACTIVE 2>/dev/null || command unset CODEX_NETWORK_PROXY_ACTIVE; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_8 __CODEX_SNAPSHOT_PROXY_OVERRIDE_8 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_8 __CODEX_SNAPSHOT_PROXY_OVERRIDE_8 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_9}" ]; then   if [ -z "${CODEX_NETWORK_PROXY_ATTRIBUTION+x}" ] || [ "${CODEX_NETWORK_PROXY_ATTRIBUTION-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_9}" ]; then export CODEX_NETWORK_PROXY_ATTRIBUTION="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_9}"; else export CODEX_NETWORK_PROXY_ATTRIBUTION; fi else builtin unset CODEX_NETWORK_PROXY_ATTRIBUTION 2>/dev/null || command unset CODEX_NETWORK_PROXY_ATTRIBUTION; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_9 __CODEX_SNAPSHOT_PROXY_OVERRIDE_9 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_9 __CODEX_SNAPSHOT_PROXY_OVERRIDE_9 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_10}" ]; then   if [ -z "${CODEX_NETWORK_PROXY_BROKERED_CREDENTIALS+x}" ] || [ "${CODEX_NETWORK_PROXY_BROKERED_CREDENTIALS-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_10}" ]; then export CODEX_NETWORK_PROXY_BROKERED_CREDENTIALS="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_10}"; else export CODEX_NETWORK_PROXY_BROKERED_CREDENTIALS; fi else builtin unset CODEX_NETWORK_PROXY_BROKERED_CREDENTIALS 2>/dev/null || command unset CODEX_NETWORK_PROXY_BROKERED_CREDENTIALS; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_10 __CODEX_SNAPSHOT_PROXY_OVERRIDE_10 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_10 __CODEX_SNAPSHOT_PROXY_OVERRIDE_10 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_11}" ]; then   if [ -z "${CODEX_NETWORK_PROXY_CREDENTIAL_BROKER_ACTIVE+x}" ] || [ "${CODEX_NETWORK_PROXY_CREDENTIAL_BROKER_ACTIVE-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_11}" ]; then export CODEX_NETWORK_PROXY_CREDENTIAL_BROKER_ACTIVE="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_11}"; else export CODEX_NETWORK_PROXY_CREDENTIAL_BROKER_ACTIVE; fi else builtin unset CODEX_NETWORK_PROXY_CREDENTIAL_BROKER_ACTIVE 2>/dev/null || command unset CODEX_NETWORK_PROXY_CREDENTIAL_BROKER_ACTIVE; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_11 __CODEX_SNAPSHOT_PROXY_OVERRIDE_11 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_11 __CODEX_SNAPSHOT_PROXY_OVERRIDE_11 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_12}" ]; then   if [ -z "${CURL_CA_BUNDLE+x}" ] || [ "${CURL_CA_BUNDLE-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_12}" ]; then export CURL_CA_BUNDLE="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_12}"; else export CURL_CA_BUNDLE; fi else builtin unset CURL_CA_BUNDLE 2>/dev/null || command unset CURL_CA_BUNDLE; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_12 __CODEX_SNAPSHOT_PROXY_OVERRIDE_12 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_12 __CODEX_SNAPSHOT_PROXY_OVERRIDE_12 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_13}" ]; then   if [ -z "${DOCKER_HTTPS_PROXY+x}" ] || [ "${DOCKER_HTTPS_PROXY-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_13}" ]; then export DOCKER_HTTPS_PROXY="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_13}"; else export DOCKER_HTTPS_PROXY; fi else builtin unset DOCKER_HTTPS_PROXY 2>/dev/null || command unset DOCKER_HTTPS_PROXY; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_13 __CODEX_SNAPSHOT_PROXY_OVERRIDE_13 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_13 __CODEX_SNAPSHOT_PROXY_OVERRIDE_13 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_14}" ]; then   if [ -z "${DOCKER_HTTP_PROXY+x}" ] || [ "${DOCKER_HTTP_PROXY-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_14}" ]; then export DOCKER_HTTP_PROXY="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_14}"; else export DOCKER_HTTP_PROXY; fi else builtin unset DOCKER_HTTP_PROXY 2>/dev/null || command unset DOCKER_HTTP_PROXY; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_14 __CODEX_SNAPSHOT_PROXY_OVERRIDE_14 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_14 __CODEX_SNAPSHOT_PROXY_OVERRIDE_14 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_15}" ]; then   if [ -z "${ELECTRON_GET_USE_PROXY+x}" ] || [ "${ELECTRON_GET_USE_PROXY-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_15}" ]; then export ELECTRON_GET_USE_PROXY="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_15}"; else export ELECTRON_GET_USE_PROXY; fi else builtin unset ELECTRON_GET_USE_PROXY 2>/dev/null || command unset ELECTRON_GET_USE_PROXY; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_15 __CODEX_SNAPSHOT_PROXY_OVERRIDE_15 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_15 __CODEX_SNAPSHOT_PROXY_OVERRIDE_15 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_16}" ]; then   if [ -z "${FTP_PROXY+x}" ] || [ "${FTP_PROXY-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_16}" ]; then export FTP_PROXY="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_16}"; else export FTP_PROXY; fi else builtin unset FTP_PROXY 2>/dev/null || command unset FTP_PROXY; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_16 __CODEX_SNAPSHOT_PROXY_OVERRIDE_16 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_16 __CODEX_SNAPSHOT_PROXY_OVERRIDE_16 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_17}" ]; then   if [ -z "${GIT_SSL_CAINFO+x}" ] || [ "${GIT_SSL_CAINFO-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_17}" ]; then export GIT_SSL_CAINFO="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_17}"; else export GIT_SSL_CAINFO; fi else builtin unset GIT_SSL_CAINFO 2>/dev/null || command unset GIT_SSL_CAINFO; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_17 __CODEX_SNAPSHOT_PROXY_OVERRIDE_17 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_17 __CODEX_SNAPSHOT_PROXY_OVERRIDE_17 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_18}" ]; then   if [ -z "${HTTPS_PROXY+x}" ] || [ "${HTTPS_PROXY-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_18}" ]; then export HTTPS_PROXY="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_18}"; else export HTTPS_PROXY; fi else builtin unset HTTPS_PROXY 2>/dev/null || command unset HTTPS_PROXY; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_18 __CODEX_SNAPSHOT_PROXY_OVERRIDE_18 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_18 __CODEX_SNAPSHOT_PROXY_OVERRIDE_18 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_19}" ]; then   if [ -z "${HTTP_PROXY+x}" ] || [ "${HTTP_PROXY-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_19}" ]; then export HTTP_PROXY="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_19}"; else export HTTP_PROXY; fi else builtin unset HTTP_PROXY 2>/dev/null || command unset HTTP_PROXY; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_19 __CODEX_SNAPSHOT_PROXY_OVERRIDE_19 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_19 __CODEX_SNAPSHOT_PROXY_OVERRIDE_19 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_20}" ]; then   if [ -z "${NODE_EXTRA_CA_CERTS+x}" ] || [ "${NODE_EXTRA_CA_CERTS-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_20}" ]; then export NODE_EXTRA_CA_CERTS="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_20}"; else export NODE_EXTRA_CA_CERTS; fi else builtin unset NODE_EXTRA_CA_CERTS 2>/dev/null || command unset NODE_EXTRA_CA_CERTS; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_20 __CODEX_SNAPSHOT_PROXY_OVERRIDE_20 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_20 __CODEX_SNAPSHOT_PROXY_OVERRIDE_20 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_21}" ]; then   if [ -z "${NODE_USE_ENV_PROXY+x}" ] || [ "${NODE_USE_ENV_PROXY-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_21}" ]; then export NODE_USE_ENV_PROXY="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_21}"; else export NODE_USE_ENV_PROXY; fi else builtin unset NODE_USE_ENV_PROXY 2>/dev/null || command unset NODE_USE_ENV_PROXY; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_21 __CODEX_SNAPSHOT_PROXY_OVERRIDE_21 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_21 __CODEX_SNAPSHOT_PROXY_OVERRIDE_21 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_22}" ]; then   if [ -z "${NO_PROXY+x}" ] || [ "${NO_PROXY-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_22}" ]; then export NO_PROXY="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_22}"; else export NO_PROXY; fi else builtin unset NO_PROXY 2>/dev/null || command unset NO_PROXY; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_22 __CODEX_SNAPSHOT_PROXY_OVERRIDE_22 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_22 __CODEX_SNAPSHOT_PROXY_OVERRIDE_22 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_23}" ]; then   if [ -z "${NPM_CONFIG_CAFILE+x}" ] || [ "${NPM_CONFIG_CAFILE-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_23}" ]; then export NPM_CONFIG_CAFILE="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_23}"; else export NPM_CONFIG_CAFILE; fi else builtin unset NPM_CONFIG_CAFILE 2>/dev/null || command unset NPM_CONFIG_CAFILE; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_23 __CODEX_SNAPSHOT_PROXY_OVERRIDE_23 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_23 __CODEX_SNAPSHOT_PROXY_OVERRIDE_23 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_24}" ]; then   if [ -z "${NPM_CONFIG_HTTPS_PROXY+x}" ] || [ "${NPM_CONFIG_HTTPS_PROXY-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_24}" ]; then export NPM_CONFIG_HTTPS_PROXY="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_24}"; else export NPM_CONFIG_HTTPS_PROXY; fi else builtin unset NPM_CONFIG_HTTPS_PROXY 2>/dev/null || command unset NPM_CONFIG_HTTPS_PROXY; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_24 __CODEX_SNAPSHOT_PROXY_OVERRIDE_24 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_24 __CODEX_SNAPSHOT_PROXY_OVERRIDE_24 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_25}" ]; then   if [ -z "${NPM_CONFIG_HTTP_PROXY+x}" ] || [ "${NPM_CONFIG_HTTP_PROXY-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_25}" ]; then export NPM_CONFIG_HTTP_PROXY="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_25}"; else export NPM_CONFIG_HTTP_PROXY; fi else builtin unset NPM_CONFIG_HTTP_PROXY 2>/dev/null || command unset NPM_CONFIG_HTTP_PROXY; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_25 __CODEX_SNAPSHOT_PROXY_OVERRIDE_25 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_25 __CODEX_SNAPSHOT_PROXY_OVERRIDE_25 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_26}" ]; then   if [ -z "${NPM_CONFIG_NOPROXY+x}" ] || [ "${NPM_CONFIG_NOPROXY-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_26}" ]; then export NPM_CONFIG_NOPROXY="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_26}"; else export NPM_CONFIG_NOPROXY; fi else builtin unset NPM_CONFIG_NOPROXY 2>/dev/null || command unset NPM_CONFIG_NOPROXY; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_26 __CODEX_SNAPSHOT_PROXY_OVERRIDE_26 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_26 __CODEX_SNAPSHOT_PROXY_OVERRIDE_26 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_27}" ]; then   if [ -z "${NPM_CONFIG_PROXY+x}" ] || [ "${NPM_CONFIG_PROXY-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_27}" ]; then export NPM_CONFIG_PROXY="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_27}"; else export NPM_CONFIG_PROXY; fi else builtin unset NPM_CONFIG_PROXY 2>/dev/null || command unset NPM_CONFIG_PROXY; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_27 __CODEX_SNAPSHOT_PROXY_OVERRIDE_27 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_27 __CODEX_SNAPSHOT_PROXY_OVERRIDE_27 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_28}" ]; then   if [ -z "${PIP_CERT+x}" ] || [ "${PIP_CERT-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_28}" ]; then export PIP_CERT="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_28}"; else export PIP_CERT; fi else builtin unset PIP_CERT 2>/dev/null || command unset PIP_CERT; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_28 __CODEX_SNAPSHOT_PROXY_OVERRIDE_28 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_28 __CODEX_SNAPSHOT_PROXY_OVERRIDE_28 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_29}" ]; then   if [ -z "${PIP_PROXY+x}" ] || [ "${PIP_PROXY-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_29}" ]; then export PIP_PROXY="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_29}"; else export PIP_PROXY; fi else builtin unset PIP_PROXY 2>/dev/null || command unset PIP_PROXY; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_29 __CODEX_SNAPSHOT_PROXY_OVERRIDE_29 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_29 __CODEX_SNAPSHOT_PROXY_OVERRIDE_29 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_30}" ]; then   if [ -z "${REQUESTS_CA_BUNDLE+x}" ] || [ "${REQUESTS_CA_BUNDLE-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_30}" ]; then export REQUESTS_CA_BUNDLE="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_30}"; else export REQUESTS_CA_BUNDLE; fi else builtin unset REQUESTS_CA_BUNDLE 2>/dev/null || command unset REQUESTS_CA_BUNDLE; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_30 __CODEX_SNAPSHOT_PROXY_OVERRIDE_30 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_30 __CODEX_SNAPSHOT_PROXY_OVERRIDE_30 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_31}" ]; then   if [ -z "${SSL_CERT_FILE+x}" ] || [ "${SSL_CERT_FILE-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_31}" ]; then export SSL_CERT_FILE="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_31}"; else export SSL_CERT_FILE; fi else builtin unset SSL_CERT_FILE 2>/dev/null || command unset SSL_CERT_FILE; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_31 __CODEX_SNAPSHOT_PROXY_OVERRIDE_31 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_31 __CODEX_SNAPSHOT_PROXY_OVERRIDE_31 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_32}" ]; then   if [ -z "${WSS_PROXY+x}" ] || [ "${WSS_PROXY-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_32}" ]; then export WSS_PROXY="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_32}"; else export WSS_PROXY; fi else builtin unset WSS_PROXY 2>/dev/null || command unset WSS_PROXY; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_32 __CODEX_SNAPSHOT_PROXY_OVERRIDE_32 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_32 __CODEX_SNAPSHOT_PROXY_OVERRIDE_32 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_33}" ]; then   if [ -z "${WS_PROXY+x}" ] || [ "${WS_PROXY-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_33}" ]; then export WS_PROXY="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_33}"; else export WS_PROXY; fi else builtin unset WS_PROXY 2>/dev/null || command unset WS_PROXY; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_33 __CODEX_SNAPSHOT_PROXY_OVERRIDE_33 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_33 __CODEX_SNAPSHOT_PROXY_OVERRIDE_33 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_34}" ]; then   if [ -z "${YARN_HTTPS_PROXY+x}" ] || [ "${YARN_HTTPS_PROXY-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_34}" ]; then export YARN_HTTPS_PROXY="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_34}"; else export YARN_HTTPS_PROXY; fi else builtin unset YARN_HTTPS_PROXY 2>/dev/null || command unset YARN_HTTPS_PROXY; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_34 __CODEX_SNAPSHOT_PROXY_OVERRIDE_34 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_34 __CODEX_SNAPSHOT_PROXY_OVERRIDE_34 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_35}" ]; then   if [ -z "${YARN_HTTP_PROXY+x}" ] || [ "${YARN_HTTP_PROXY-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_35}" ]; then export YARN_HTTP_PROXY="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_35}"; else export YARN_HTTP_PROXY; fi else builtin unset YARN_HTTP_PROXY 2>/dev/null || command unset YARN_HTTP_PROXY; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_35 __CODEX_SNAPSHOT_PROXY_OVERRIDE_35 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_35 __CODEX_SNAPSHOT_PROXY_OVERRIDE_35 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_36}" ]; then   if [ -z "${YARN_NO_PROXY+x}" ] || [ "${YARN_NO_PROXY-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_36}" ]; then export YARN_NO_PROXY="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_36}"; else export YARN_NO_PROXY; fi else builtin unset YARN_NO_PROXY 2>/dev/null || command unset YARN_NO_PROXY; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_36 __CODEX_SNAPSHOT_PROXY_OVERRIDE_36 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_36 __CODEX_SNAPSHOT_PROXY_OVERRIDE_36 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_37}" ]; then   if [ -z "${all_proxy+x}" ] || [ "${all_proxy-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_37}" ]; then export all_proxy="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_37}"; else export all_proxy; fi else builtin unset all_proxy 2>/dev/null || command unset all_proxy; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_37 __CODEX_SNAPSHOT_PROXY_OVERRIDE_37 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_37 __CODEX_SNAPSHOT_PROXY_OVERRIDE_37 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_38}" ]; then   if [ -z "${ftp_proxy+x}" ] || [ "${ftp_proxy-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_38}" ]; then export ftp_proxy="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_38}"; else export ftp_proxy; fi else builtin unset ftp_proxy 2>/dev/null || command unset ftp_proxy; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_38 __CODEX_SNAPSHOT_PROXY_OVERRIDE_38 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_38 __CODEX_SNAPSHOT_PROXY_OVERRIDE_38 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_39}" ]; then   if [ -z "${http_proxy+x}" ] || [ "${http_proxy-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_39}" ]; then export http_proxy="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_39}"; else export http_proxy; fi else builtin unset http_proxy 2>/dev/null || command unset http_proxy; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_39 __CODEX_SNAPSHOT_PROXY_OVERRIDE_39 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_39 __CODEX_SNAPSHOT_PROXY_OVERRIDE_39 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_40}" ]; then   if [ -z "${https_proxy+x}" ] || [ "${https_proxy-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_40}" ]; then export https_proxy="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_40}"; else export https_proxy; fi else builtin unset https_proxy 2>/dev/null || command unset https_proxy; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_40 __CODEX_SNAPSHOT_PROXY_OVERRIDE_40 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_40 __CODEX_SNAPSHOT_PROXY_OVERRIDE_40 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_41}" ]; then   if [ -z "${no_proxy+x}" ] || [ "${no_proxy-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_41}" ]; then export no_proxy="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_41}"; else export no_proxy; fi else builtin unset no_proxy 2>/dev/null || command unset no_proxy; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_41 __CODEX_SNAPSHOT_PROXY_OVERRIDE_41 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_41 __CODEX_SNAPSHOT_PROXY_OVERRIDE_41 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_42}" ]; then   if [ -z "${npm_config_cafile+x}" ] || [ "${npm_config_cafile-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_42}" ]; then export npm_config_cafile="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_42}"; else export npm_config_cafile; fi else builtin unset npm_config_cafile 2>/dev/null || command unset npm_config_cafile; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_42 __CODEX_SNAPSHOT_PROXY_OVERRIDE_42 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_42 __CODEX_SNAPSHOT_PROXY_OVERRIDE_42 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_43}" ]; then   if [ -z "${npm_config_http_proxy+x}" ] || [ "${npm_config_http_proxy-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_43}" ]; then export npm_config_http_proxy="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_43}"; else export npm_config_http_proxy; fi else builtin unset npm_config_http_proxy 2>/dev/null || command unset npm_config_http_proxy; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_43 __CODEX_SNAPSHOT_PROXY_OVERRIDE_43 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_43 __CODEX_SNAPSHOT_PROXY_OVERRIDE_43 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_44}" ]; then   if [ -z "${npm_config_https_proxy+x}" ] || [ "${npm_config_https_proxy-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_44}" ]; then export npm_config_https_proxy="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_44}"; else export npm_config_https_proxy; fi else builtin unset npm_config_https_proxy 2>/dev/null || command unset npm_config_https_proxy; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_44 __CODEX_SNAPSHOT_PROXY_OVERRIDE_44 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_44 __CODEX_SNAPSHOT_PROXY_OVERRIDE_44 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_45}" ]; then   if [ -z "${npm_config_noproxy+x}" ] || [ "${npm_config_noproxy-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_45}" ]; then export npm_config_noproxy="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_45}"; else export npm_config_noproxy; fi else builtin unset npm_config_noproxy 2>/dev/null || command unset npm_config_noproxy; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_45 __CODEX_SNAPSHOT_PROXY_OVERRIDE_45 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_45 __CODEX_SNAPSHOT_PROXY_OVERRIDE_45 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_46}" ]; then   if [ -z "${npm_config_proxy+x}" ] || [ "${npm_config_proxy-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_46}" ]; then export npm_config_proxy="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_46}"; else export npm_config_proxy; fi else builtin unset npm_config_proxy 2>/dev/null || command unset npm_config_proxy; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_46 __CODEX_SNAPSHOT_PROXY_OVERRIDE_46 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_46 __CODEX_SNAPSHOT_PROXY_OVERRIDE_46 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_47}" ]; then   if [ -z "${ws_proxy+x}" ] || [ "${ws_proxy-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_47}" ]; then export ws_proxy="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_47}"; else export ws_proxy; fi else builtin unset ws_proxy 2>/dev/null || command unset ws_proxy; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_47 __CODEX_SNAPSHOT_PROXY_OVERRIDE_47 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_47 __CODEX_SNAPSHOT_PROXY_OVERRIDE_47 if [ -n "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_48}" ]; then   if [ -z "${wss_proxy+x}" ] || [ "${wss_proxy-}" != "${__CODEX_SNAPSHOT_PROXY_OVERRIDE_48}" ]; then export wss_proxy="${__CODEX_SNAPSHOT_PROXY_OVERRIDE_48}"; else export wss_proxy; fi else builtin unset wss_proxy 2>/dev/null || command unset wss_proxy; fi builtin unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_48 __CODEX_SNAPSHOT_PROXY_OVERRIDE_48 2>/dev/null || command unset __CODEX_SNAPSHOT_PROXY_OVERRIDE_SET_48 __CODEX_SNAPSHOT_PROXY_OVERRIDE_48 fi if [ -n "${PATH:-}" ]; then export PATH='/home/cvlab20/.nvm/versions/node/v22.17.1/lib/node_modules/@openai/codex/node_modules/@openai/codex-linux-x64/vendor/x86_64-unknown-linux-musl/codex-path':"$PATH"; else export PATH='/home/cvlab20/.nvm/versions/node/v22.17.1/lib/node_modules/@openai/codex/node_modules/@openai/codex-linux-x64/vendor/x86_64-unknown-linux-musl/codex-path'; fi  exec '/bin/bash' -c 'find data/ScreenSR/HR_512 -maxdepth 1 -type f | wc -l && find data/ScreenSR -maxdepth 2 -type f -name '"'"'*.png'"'"' | wc -l && find data/ScreenSR -maxdepth 2 -type f | sort | tail -n 5 && ps -eo pid,etimes,cmd | rg -i '"'"'ScreenSR|huggingface|hf download|git lfs'"'"''
      2       0 /bin/bash -c find data/ScreenSR/HR_512 -maxdepth 1 -type f | wc -l && find data/ScreenSR -maxdepth 2 -type f -name '*.png' | wc -l && find data/ScreenSR -maxdepth 2 -type f | sort | tail -n 5 && ps -eo pid,etimes,cmd | rg -i 'ScreenSR|huggingface|hf download|git lfs'
     11       0 rg -i ScreenSR|huggingface|hf download|git lfs

exec
/bin/bash -lc "python -c \"import pyiqa, inspect; print(pyiqa.__version__); print({n:(n in pyiqa.list_models()) for n in ['psnr','ssim','lpips','dists','niqe','musiq','maniqa']}); m=pyiqa.create_metric('lpips', as_loss=True); print(m); print(inspect.signature(pyiqa.create_metric))\"" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 0ms:
Traceback (most recent call last):
  File "<string>", line 1, in <module>
    import pyiqa, inspect; print(pyiqa.__version__); print({n:(n in pyiqa.list_models()) for n in ['psnr','ssim','lpips','dists','niqe','musiq','maniqa']}); m=pyiqa.create_metric('lpips', as_loss=True); print(m); print(inspect.signature(pyiqa.create_metric))
    ^^^^^^^^^^^^^^^^^^^^^
ModuleNotFoundError: No module named 'pyiqa'

exec
/bin/bash -lc "printf 'Real-Text unmatched basenames:\\n'; comm -3 <(find /mnt/nvme1n1/unit_dataset/real_text/LQ -maxdepth 1 -type f -printf '%f\\n' | sort) <(find /mnt/nvme1n1/unit_dataset/real_text/HQ -maxdepth 1 -type f -printf '%f\\n' | sort) | head -n 20; for level in lv1 lv2 lv3; do printf '%s unmatched vs HQ: ' \""'$level"; comm -3 <(find "/mnt/nvme1n1/unit_dataset/satext_test_level_deg/$level" -maxdepth 1 -type f -printf '"'%f\\n' | sort) <(find /mnt/nvme1n1/unit_dataset/satext/test -maxdepth 1 -type f -printf '%f\\n' | sort) | wc -l; done; file /mnt/nvme1n1/unit_dataset/satext/train/* | head -n 3; file /mnt/nvme1n1/unit_dataset/satext_test_level_deg/lv1/* | head -n 3; file /mnt/nvme1n1/unit_dataset/satext/test/* | head -n 3; file /mnt/nvme1n1/unit_dataset/real_text/LQ/* | head -n 3; file /mnt/nvme1n1/unit_dataset/real_text/HQ/* | head -n 3" in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 1615ms:
Real-Text unmatched basenames:
lv1 unmatched vs HQ: 0
lv2 unmatched vs HQ: 0
lv3 unmatched vs HQ: 0
/bin/bash: line 1: /usr/bin/file: Argument list too long
/mnt/nvme1n1/unit_dataset/satext_test_level_deg/lv1/sa_827563_crop_0.jpg: JPEG image data, JFIF standard 1.01, aspect ratio, density 1x1, segment length 16, baseline, precision 8, 128x128, components 3
/mnt/nvme1n1/unit_dataset/satext_test_level_deg/lv1/sa_827622_crop_0.jpg: JPEG image data, JFIF standard 1.01, aspect ratio, density 1x1, segment length 16, baseline, precision 8, 128x128, components 3
/mnt/nvme1n1/unit_dataset/satext_test_level_deg/lv1/sa_827695_crop_0.jpg: JPEG image data, JFIF standard 1.01, aspect ratio, density 1x1, segment length 16, baseline, precision 8, 128x128, components 3
/mnt/nvme1n1/unit_dataset/satext/test/sa_827563_crop_0.jpg: JPEG image data, JFIF standard 1.01, aspect ratio, density 1x1, segment length 16, baseline, precision 8, 512x512, components 3
/mnt/nvme1n1/unit_dataset/satext/test/sa_827622_crop_0.jpg: JPEG image data, JFIF standard 1.01, aspect ratio, density 1x1, segment length 16, baseline, precision 8, 512x512, components 3
/mnt/nvme1n1/unit_dataset/satext/test/sa_827695_crop_0.jpg: JPEG image data, JFIF standard 1.01, aspect ratio, density 1x1, segment length 16, baseline, precision 8, 512x512, components 3
/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_001_HR_crop_1.jpg:        JPEG image data, JFIF standard 1.01, aspect ratio, density 1x1, segment length 16, baseline, precision 8, 128x128, components 3
/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_013_HR_crop_2.jpg:        JPEG image data, JFIF standard 1.01, aspect ratio, density 1x1, segment length 16, baseline, precision 8, 128x128, components 3
/mnt/nvme1n1/unit_dataset/real_text/LQ/Canon_027_HR_crop_0.jpg:        JPEG image data, JFIF standard 1.01, aspect ratio, density 1x1, segment length 16, baseline, precision 8, 128x128, components 3
/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_001_HR_crop_1.jpg:        JPEG image data, JFIF standard 1.01, aspect ratio, density 1x1, segment length 16, baseline, precision 8, 512x512, components 3
/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_013_HR_crop_2.jpg:        JPEG image data, JFIF standard 1.01, aspect ratio, density 1x1, segment length 16, baseline, precision 8, 512x512, components 3
/mnt/nvme1n1/unit_dataset/real_text/HQ/Canon_027_HR_crop_0.jpg:        JPEG image data, JFIF standard 1.01, aspect ratio, density 1x1, segment length 16, baseline, precision 8, 512x512, components 3

exec
/bin/bash -lc 'nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader' in /mnt/sde/hyunbin/LoopedVOSR
 exited 9 in 0ms:
NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver. Make sure that the latest NVIDIA driver is installed and running.


exec
/bin/bash -lc "for p in /mnt/nvme1n1/unit_dataset/real_text/LQ /mnt/nvme1n1/unit_dataset/real_text/HQ; do printf '%s all=' \""'$p"; find "$p" -maxdepth 1 -type f | wc -l; find "$p" -maxdepth 1 -type f -printf '"'%f\\n' | sed 's/.*\\.//' | sort | uniq -c; done; printf 'ScreenSR HR='; find data/ScreenSR/HR_512 -maxdepth 1 -type f | wc -l; find data/ScreenSR -mindepth 1 -maxdepth 1 -type d -printf '%f\\n' | sort" in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 0ms:
/mnt/nvme1n1/unit_dataset/real_text/LQ all=847
    847 jpg
/mnt/nvme1n1/unit_dataset/real_text/HQ all=847
    847 jpg
ScreenSR HR=130
.cache
HR_512
LR_512

exec
/bin/bash -lc "printf 'ScreenSR HR='; find data/ScreenSR/HR_512 -maxdepth 1 -type f | wc -l; printf 'ScreenSR LR='; find data/ScreenSR/LR_512 -maxdepth 1 -type f | wc -l; printf 'ScreenSR unmatched='; comm -3 <(find data/ScreenSR/HR_512 -maxdepth 1 -type f -printf '%f\\n' | sort) <(find data/ScreenSR/LR_512 -maxdepth 1 -type f -printf '%f\\n' | sort) | wc -l; printf 'RealSR unmatched='; comm -3 <(find /mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR -maxdepth 1 -type f -printf '%f\\n' | sort) <(find /mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_LR -maxdepth 1 -type f -printf '%f\\n' | sort) | wc -l" in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 20ms:
ScreenSR HR=130
ScreenSR LR=39
ScreenSR unmatched=91
RealSR unmatched=0

exec
/bin/bash -lc "printf 'ScreenSR HR='; find data/ScreenSR/HR_512 -maxdepth 1 -type f | wc -l; printf 'ScreenSR LR='; find data/ScreenSR/LR_512 -maxdepth 1 -type f | wc -l; printf 'ScreenSR unmatched='; comm -3 <(find data/ScreenSR/HR_512 -maxdepth 1 -type f -printf '%f\\n' | sort) <(find data/ScreenSR/LR_512 -maxdepth 1 -type f -printf '%f\\n' | sort) | wc -l" in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 0ms:
ScreenSR HR=130
ScreenSR LR=58
ScreenSR unmatched=71

exec
/bin/bash -lc "find preset/ckpts -path '*/args.json' -type f -print -exec sh -c 'for f; do printf \"-- %s\\n\" \""'$f"; rg -n '"'\"(auxiliary_time_cond|distill_type|cfg_scale|t_start|t_end|weak_cond_strength_aelq)\"' \""'$f"; done'"' sh {} +" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 0ms:
preset/ckpts/VOSR_0.5B_ms/args.json
preset/ckpts/VOSR_0.5B_os/args.json
sh: 1: Syntax error: "(" unexpected (expecting "done")

exec
/bin/bash -lc "printf '%s\\n' '-- multi-step'; rg -n 'auxiliary_time_cond|distill_type|cfg_scale|t_start|t_end|weak_cond_strength_aelq' preset/ckpts/VOSR_0.5B_ms/args.json; printf '%s\\n' '-- one-step'; rg -n 'auxiliary_time_cond|distill_type|cfg_scale|t_start|t_end|weak_cond_strength_aelq' preset/ckpts/VOSR_0.5B_os/args.json" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
-- multi-step
17:    "cfg_scale": 2.0,
24:    "weak_cond_strength_aelq_list": [0.05, 0.25],
-- one-step
17:    "cfg_scale": 0.5,
24:    "weak_cond_strength_aelq_list": [0.05, 0.25],
25:    "weak_cond_strength_aelq": 0.1,
27:    "t_start": 0,
28:    "t_end": 1,
29:    "distill_type": "rcgm"

codex
The committed checkpoint metadata also matches §11’s stated student/teacher flags. I’m doing one final pass over the pinned metric API and the completed benchmark layouts; so far, the only definite dataset discrepancy is Real-Text’s 847-vs-849 count.
web search: 
web search: pyiqa 0.1.15 GitHub default LPIPS alex metric registry psnr ssim dists niqe musiq maniqa
exec
/bin/bash -lc "printf 'ScreenSR HR='; find data/ScreenSR/HR_512 -maxdepth 1 -type f | wc -l; printf 'ScreenSR LR='; find data/ScreenSR/LR_512 -maxdepth 1 -type f | wc -l; printf 'ScreenSR unmatched='; comm -3 <(find data/ScreenSR/HR_512 -maxdepth 1 -type f -printf '%f\\n' | sort) <(find data/ScreenSR/LR_512 -maxdepth 1 -type f -printf '%f\\n' | sort) | wc -l" in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 34ms:
ScreenSR HR=130
ScreenSR LR=86
ScreenSR unmatched=44

exec
/bin/bash -lc "printf 'ScreenSR HR='; find data/ScreenSR/HR_512 -maxdepth 1 -type f | wc -l; printf 'ScreenSR LR='; find data/ScreenSR/LR_512 -maxdepth 1 -type f | wc -l; printf 'ScreenSR unmatched='; comm -3 <(find data/ScreenSR/HR_512 -maxdepth 1 -type f -printf '%f\\n' | sort) <(find data/ScreenSR/LR_512 -maxdepth 1 -type f -printf '%f\\n' | sort) | wc -l" in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 0ms:
ScreenSR HR=130
ScreenSR LR=102
ScreenSR unmatched=28

exec
/bin/bash -lc 'for i in 1 2 3 4 5 6; do n=$(find data/ScreenSR/LR_512 -maxdepth 1 -type f | wc -l); printf '"'ScreenSR LR=%s\\n' \""'$n"; [ "$n" -ge 130 ] && break; sleep 5; done' in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 30086ms:
ScreenSR LR=107
ScreenSR LR=107
ScreenSR LR=110
ScreenSR LR=111
ScreenSR LR=111
ScreenSR LR=111

exec
/bin/bash -lc "printf 'ScreenSR HR='; find data/ScreenSR/HR_512 -maxdepth 1 -type f | wc -l; printf 'ScreenSR LR='; find data/ScreenSR/LR_512 -maxdepth 1 -type f | wc -l; printf 'ScreenSR unmatched='; comm -3 <(find data/ScreenSR/HR_512 -maxdepth 1 -type f -printf '%f\\n' | sort) <(find data/ScreenSR/LR_512 -maxdepth 1 -type f -printf '%f\\n' | sort) | wc -l; printf 'RealText LQ='; find /mnt/nvme1n1/unit_dataset/real_text/LQ -maxdepth 1 -type f | wc -l; printf 'RealText HQ='; find /mnt/nvme1n1/unit_dataset/real_text/HQ -maxdepth 1 -type f | wc -l" in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 0ms:
ScreenSR HR=130
ScreenSR LR=123
ScreenSR unmatched=7
RealText LQ=847
RealText HQ=847

exec
/bin/bash -lc 'for i in 1 2 3 4; do n=$(find data/ScreenSR/LR_512 -maxdepth 1 -type f | wc -l); printf '"'ScreenSR LR=%s\\n' \""'$n"; [ "$n" -ge 130 ] && break; sleep 3; done' in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 11939ms:
ScreenSR LR=124
ScreenSR LR=124
ScreenSR LR=124
ScreenSR LR=127

exec
/bin/bash -lc 'for i in 1 2 3 4 5; do n=$(find data/ScreenSR/LR_512 -maxdepth 1 -type f | wc -l); printf '"'ScreenSR LR=%s\\n' \""'$n"; [ "$n" -ge 130 ] && break; sleep 3; done' in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 2879ms:
ScreenSR LR=128
ScreenSR LR=130

exec
/bin/bash -lc "printf 'ScreenSR HR='; find data/ScreenSR/HR_512 -maxdepth 1 -type f | wc -l; printf 'ScreenSR LR='; find data/ScreenSR/LR_512 -maxdepth 1 -type f | wc -l; printf 'ScreenSR unmatched='; comm -3 <(find data/ScreenSR/HR_512 -maxdepth 1 -type f -printf '%f\\n' | sort) <(find data/ScreenSR/LR_512 -maxdepth 1 -type f -printf '%f\\n' | sort) | wc -l; printf 'SA train='; find /mnt/nvme1n1/unit_dataset/satext/train -maxdepth 1 -type f | wc -l; printf 'SA HQ='; find /mnt/nvme1n1/unit_dataset/satext/test -maxdepth 1 -type f | wc -l; for level in lv1 lv2 lv3; do printf 'SA %s=' \""'$level"; find "/mnt/nvme1n1/unit_dataset/satext_test_level_deg/$level" -maxdepth 1 -type f | wc -l; done; printf '"'RealSR HR='; find /mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR -maxdepth 1 -type f | wc -l; printf 'RealSR LR='; find /mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_LR -maxdepth 1 -type f | wc -l" in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 321ms:
ScreenSR HR=130
ScreenSR LR=130
ScreenSR unmatched=0
SA train=105328
SA HQ=1000
SA lv1=1000
SA lv2=1000
SA lv3=1000
RealSR HR=100
RealSR LR=100

codex
F1 — §4, §5.4 (distillation loss B/C)  
Evidence: `plan.md:61` calls the teacher branch “full condition,” but committed `VOSR/vosr.py:108-110,126-132` mixes the LQ latent with fresh Gaussian noise before passing it to the teacher.  
Consequence: Implementing the description with clean LQ would change the supposedly unchanged VOSR distillation targets.

F2 — §11.1 (Real-Text)  
Evidence: command counts returned `real_text/LQ=847` and `real_text/HQ=847`, with matching filenames, versus the stated 849 pairs at `plan.md:210`.  
Consequence: Real-Text evaluation contains 847 pairs, and any 849-image expectation will fail or misreport coverage.

G1R1-VERDICT-K7Q2: FINDINGS
tokens used
103,163
F1 — §4, §5.4 (distillation loss B/C)  
Evidence: `plan.md:61` calls the teacher branch “full condition,” but committed `VOSR/vosr.py:108-110,126-132` mixes the LQ latent with fresh Gaussian noise before passing it to the teacher.  
Consequence: Implementing the description with clean LQ would change the supposedly unchanged VOSR distillation targets.

F2 — §11.1 (Real-Text)  
Evidence: command counts returned `real_text/LQ=847` and `real_text/HQ=847`, with matching filenames, versus the stated 849 pairs at `plan.md:210`.  
Consequence: Real-Text evaluation contains 847 pairs, and any 849-image expectation will fail or misreport coverage.

G1R1-VERDICT-K7Q2: FINDINGS
