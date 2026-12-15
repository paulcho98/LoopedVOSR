# Looped VOSR: experiment plan

> **Current state and next steps are in `project/HANDOFF.md`; read that first.** Sections 1–10 below are the original brief of 2026-12-11. Section 11 records every later decision, measurement, review and change, and overrides the earlier sections where they conflict.

Written 2026-12-11 as a brief for an implementing agent. Verify the items in section 9 before building anything.

## 1. Goal

Test whether looping a one-step restoration transformer improves restoration quality, and under which training loss.

"Looping" here means re-applying the model's transformer blocks several times in one forward pass, with the previous pass's hidden state fed back and the original input tokens re-injected on every pass. It is the recipe LoopMap used to convert a pretrained feed-forward 3D reconstruction model. It is not loop closure and not extra sampling steps.

**Base model:** VOSR-0.5B one-step (`VOSR_0.5B_os`).

**Hypothesis:** two to four passes improve fidelity (PSNR, SSIM, LPIPS, DISTS) over a single-pass model trained with the same loss, steps and data, without a large drop in no-reference scores.

**The comparison that counts:** looped model against a single-pass control fine-tuned identically. Comparison against the released checkpoint alone proves nothing, because fine-tuning itself moves the metrics.

## 2. Evidence labels

Every claim below carries one of these:

- **[code]** read directly in VOSR's source on 2026-12-11.
- **[paper-auto]** taken from the paper through an automated page reader. Headline numbers cross-checked; individual table cells not checked against the PDF.
- **[second-hand]** from another session's literature summary. Not checked.
- **[mine]** my inference or proposal.

## 3. Where the design comes from

| Finding | Source | Consequence for this plan |
|---|---|---|
| At matched training, 4 looped passes scored 67.6 pose AUC@5 against 59.7 for one pass and 62.1 for a 4×-deeper single pass. | LoopMap ablation table [paper-auto] | Iteration can beat added depth. Include a deeper untied control. |
| Without re-injecting the input, accuracy collapsed to 21.7 at 32 passes (67.7 with it). | LoopMap [paper-auto] | Re-inject the input tokens on every pass. |
| A single linear fusion layer, initialised so the first pass equals the pretrained model, beat gated and cross-attention fusion (68.0 vs 64.7–65.3). | LoopMap [paper-auto] | Zero-initialised linear fusion. |
| Training with a random depth of 1–4, gradients only through the last pass, cost +0.9% memory and +5.7% time, within one point of full unrolling. Maximum depth 4 was best of 2–5. | LoopMap [paper-auto] | Random-depth training, maximum depth 4. |
| Looping only the last layer or only the heads gained nothing. Replaying from the middle layer nearly matched the full loop (67.5 vs 68.0) at about 54% of the compute. | LoopMap [paper-auto] | Loop the block stack, not the head. Loop span is an ablation. |
| Of LoopMap's 21-point headline gain, about 11.7 came from post-training and 9.3 from looping. | My arithmetic on LoopMap's main table [mine] | Same-loss single-pass control is mandatory. |
| Most of the gain arrived by 4 passes on small problems. | LoopMap [paper-auto] | Evaluate at 1, 2, 4 and 8 passes. |
| A stable loop needed: no step index, input re-injection, state normalisation, gradient-free warm-up passes. Removing any one collapsed accuracy at 1,024 passes. | Solv3R ablation [paper-auto] | No pass-index conditioning. State normalisation is an ablation. |
| A loop conditioned on a fixed step schedule collapsed beyond its trained step count (76.5, 0.0, 0.0 at 16, 128, 1,024). | Déjà View, as measured by Solv3R [paper-auto] | Same. |
| Supervising only the final output cost 2.64 dB when run to twice the trained iterations; supervising every iteration cost 0.15 dB. | LoopMR, arXiv ID inferred [second-hand] | Random depth supervises every exit in expectation. Test 8 passes for stability. |
| Applying the model's own output head to each block's hidden state shows whether the output is still changing at the last block. | Depth as Time in One-Step Generative Models, Sec. 3.1 [paper-auto] | Stage 0 probe. |
| One-step regression on ground truth alone gives the blurry average. OSEDiff without its distribution term: PSNR 25.42 vs 25.15, MUSIQ 65.23 vs 69.09. | Standard result; OSEDiff ablation [second-hand] | Loss set A needs a perceptual term and will trade no-reference scores for fidelity. |
| One-step transformers trained with reconstruction plus perceptual losses and no teacher exist (DOVE, SANA-SR). Papers that continue training OSEDiff drop its distillation term. | [second-hand] | Loss set A has precedent. |
| TinySR halves the depth of a one-step SR transformer by pruning. | [second-hand], quality cost unknown | Depth may not be the limit. Run the probe before training. |

**Main risk [mine]:** LoopMap's task has one correct answer and its gain has a structural cause (information spreads about one view-graph hop per layer). Restoration has many valid answers and no obvious equivalent. A null result is plausible.

## 4. VOSR facts

- **Paper:** "VOSR: A Vision-Only Generative Model for Image Super-Resolution", CVPR 2026, arXiv 2604.03225. [paper-auto]
- **Code and weights:** github.com/cswry/VOSR (Apache-2.0), huggingface.co/CSWRY/VOSR. Training and distillation scripts are released. Training data is not. [paper-auto]
- **Checkpoints needed:** `VOSR_0.5B_os` (student) and `VOSR_0.5B_ms` (25-step teacher).
- **Architecture, 0.5B:** 28 blocks, width 1024, patch size 2, SD2.1 VAE (4 latent channels), 1,024 tokens at 512². No skip connections between blocks. [paper-auto]
- **Forward pass, `LightningDiT.forward`:** [code]
  1. `x_embedder` patch-embeds `cat([lq, z_t])`.
  2. Time conditioning `c = t_embedder(t) + r_embedder(r) * (t - r)`, then `c0 = t_block(c)`.
  3. DINOv2 tokens go through `layer_norm` and `mlp_ca` once and are cross-attended in every block.
  4. All blocks run in sequence, then `final_layer(x, c)` and `unpatchify`.
- **One-step inference, `VOSR.sample_onestep`:** `z = randn`, then `z = z - (t_cur - t_next) * model(cat([lq, z]), t_cur, t_next, dino)`. One step is t=1, r=0. The same function runs 2 or 4 steps. [code]
- **Distillation loss, `VOSR.loss_fm_distill_rcgm_improved`:** [code]
  - `z_t = (1 - t)·hq + t·eps`, a noised ground-truth latent.
  - `_teacher_target`: the frozen teacher runs twice at `z_t` (full condition, whose LQ latent is lightly mixed with fresh Gaussian noise by `_prepare_cfg_conditions_distill`; weak condition with scaled-down LQ and zeroed DINOv2 features), combined as `v = v_weak + omega·(v_cond − v_weak)`.
  - Velocity term: `MSE(student(z_t, t, r=t), v)`.
  - Consistency term, `_rcgm_consistency`: the student's jump t→r must match one step of 0.01 along `v` plus the frozen student's own two sub-jumps to r. Weight `u_weight` = 1.
  - The teacher is never sampled end to end.
- **Released recipe:** 50K steps, global batch 32, learning rate 2e-5, AdamW, EMA 0.9999, all transformer parameters trained, student initialised from the teacher. [paper-auto] GPU count and hours are not stated. The released YAML differs from the paper (`max_train_steps: 100001`, different batch size), so set these explicitly.
- **Reference metrics for `VOSR_0.5B_os`:** [paper-auto]

| Benchmark | PSNR | SSIM | LPIPS | DISTS | MUSIQ |
|---|---|---|---|---|---|
| RealSR | 25.42 | 0.7220 | 0.2856 | 0.2110 | 69.78 |
| LSDIR-val | 19.39 | 0.4300 | 0.3888 | 0.2079 | 72.42 |
| ScreenSR | 21.94 | 0.6142 | 0.2198 | 0.1405 | 71.93 |

## 5. Design

### 5.1 Default loop

```python
def forward(self, x, t, r=None, z=None, n_loops=1):
    x0 = self.x_embedder(x)                     # anchor: tokens of cat([lq, z_t]), computed once
    c  = self.t_embedder(t) + self.r_embedder(r) * (t - r).unsqueeze(-1)
    c0 = self.t_block(c)
    z  = self.mlp_ca(self.layer_norm(z[0]))     # DINOv2 tokens, computed once

    h = None
    for k in range(n_loops):
        last = (k == n_loops - 1)
        with torch.set_grad_enabled(last and self.training):
            a = x0 if h is None else x0 + self.loop_fuse(h)   # Linear(D, D), weight and bias zero-initialised
            for block in self.blocks:
                a = block(a, c0, z, self.feat_rope)
            h = a
    return self.unpatchify(self.final_layer(h, c))
```

- With `loop_fuse` at zero, every pass reproduces the released model, for any `n_loops`. Assert this numerically before training.
- Time conditioning is identical on every pass. There is no pass index.
- Training samples `n_loops` uniformly from 1–4 per step. Only the last pass carries gradients.
- The VAE and DINOv2 run once. Only the transformer blocks loop.

### 5.2 Variations

| Axis | Default | Variations |
|---|---|---|
| What is fed back | Hidden state after the last looped block | (a) HQ estimate only; (b) hidden state and HQ estimate |
| Loop span | All 28 blocks | Blocks 14–27, with 0–13 run once; blocks 8–19, with prefix and suffix run once |
| State normalisation | None | RMS-normalise the fed-back state before `loop_fuse` |
| Maximum training depth | 4 | 2 |
| Negative control | n/a | No anchor: later passes receive only the fed-back state |

HQ-estimate feedback: decode the previous pass with the head, form `z_hat = z_t − (t − r)·u_prev` (the HQ latent estimate when t=1, r=0), and add it through a new zero-initialised patch embedding. It stays in latent space, so no VAE pass is needed.

### 5.3 Noise and determinism

- **Within a forward pass:** the noise is part of the anchor and is identical on every pass. Never resample between passes.
- **Training:** fresh noise per sample, as in VOSR. Do not switch to zero or constant noise by default; the pretrained student expects Gaussian noise.
- **Evaluation:** fixed seeds, with per-image noise derived from seed and image index. Use the same noise for every model and every loop count. Run 3 seeds and report mean and standard deviation.
- **Loss set A:** the noise carries no information about the target at t=1, so the model will learn to ignore it. Report output variance across seeds as a diagnostic. Zero-noise input is an optional variation.
- **Random-number state:** `_rcgm_consistency` resets the CUDA generator state before student calls. Find out why before inserting extra passes, and keep that behaviour intact.

### 5.4 Loss sets

All runs start from `VOSR_0.5B_os`. Each loss set is run twice: looped, and single-pass control.

| Set | Loss | Sampled times | Teacher |
|---|---|---|---|
| A | MSE + 2·LPIPS against ground truth, on the decoded one-step output | t=1, r=0 only | None |
| B | VOSR's distillation loss, unchanged | As released | `VOSR_0.5B_ms` |
| C | B plus λ·A, with A computed on one extra student call at t=1, r=0 | As released, plus (1, 0) | `VOSR_0.5B_ms` |

- **Set A:** weights follow OSEDiff (LPIPS weight 2). Disable the weak-condition mixing. If backpropagating through the VAE decoder is too costly, use latent MSE plus pixel LPIPS on a smaller batch.
- **Set B:** every student call in a training step (the two gradient calls and the two rollout calls) uses the same sampled loop count. The teacher is never looped.
- **Set C:** start with λ = 0.5. This value is untuned [mine].
- **Not included:** regression on precomputed teacher outputs. It is a possible fourth set.

### 5.5 Controls

| Control | What it is | What it rules out |
|---|---|---|
| C0 | Released `VOSR_0.5B_os`, untouched | Evaluation mismatch |
| C1 | Single pass, same loss, steps and data | Gains from fine-tuning itself |
| C2 | C0 and C1 sampled with 2 and 4 steps (`sample_onestep`, `n_steps`) | Gains available from extra compute without a loop. Not meaningful for set A |
| C3 | Two copies of the block stack with separate weights, joined by the same fusion layer | Gains from capacity, not iteration |

## 6. Stages

**Stage 0: no training.**

1. Reproduce the table in section 4 with C0. Stop if it does not reproduce.
2. Run C2 on C0: 1, 2 and 4 sampling steps.
3. Block probe: apply `final_layer` and `unpatchify` to the hidden state after each of the 28 blocks, form the HQ estimate, and plot distance to the final output and to ground truth per block.
4. Repeat-and-skip test: repeat blocks 8–19 once with no training, and skip them, and measure the change.
5. Teacher–student gap: from the same noise and LQ input, compare the teacher's 25-step output with the student's one-step output.
6. Time 100 steps of `train_vosr_distill.py` and record step time and peak memory.

How to read it [mine]: if the output is finished well before the last block, expect little from set B. If the student already matches the teacher closely, set B has no headroom, and sets A and C become the real experiment.

**Stage 1: pilot.** Default loop. Sets A, B and C, each looped and C1: six runs of 5K steps at batch 32. Evaluate at 1, 2, 4 and 8 passes. With EMA 0.9999 the average barely moves in 5K steps, so evaluate raw weights or use EMA 0.999.

**Stage 2: ablations.** On the best loss set from stage 1, run the variations in 5.2 at 5K steps each.

**Stage 3: full run.** Best configuration, C1 and C3 at 50K steps. Evaluate with C2.

**Budget [mine]:** about 3–6 hours per 5K-step pilot run on one H100-class GPU for sets B and C, within a factor of two. Stage 0 item 6 replaces this estimate with a measurement.

## 7. Evaluation

- **Benchmarks:** RealSR, LSDIR-val (250 images) and ScreenSR (130 pairs), ×4, 512² crops, no tiling, following VOSR's protocol.
- **Metrics:** PSNR, SSIM, LPIPS, DISTS, NIQE, MUSIQ, MANIQA, with VOSR's settings.
- **Loop diagnostics:** per-pass change in hidden state and in output, at 1–8 passes.
- **Cost:** transformer passes, latency and peak memory per configuration.

## 8. Decision rules

These thresholds are proposals [mine].

- **The loop works** if, at 4 passes against C1: LPIPS and DISTS improve by more than twice the seed standard deviation on at least two of three benchmarks, PSNR does not fall, and MUSIQ falls by no more than 1 point.
- **It is iteration, not compute,** if it also beats C2 at equal passes and C3.
- **Stop** if, after stage 1, more passes are within noise of one pass on the same weights for all three loss sets. Report the stage 0 diagnostics with the null result.

## 9. Verify before building

- [ ] Repository paths, function names and the forward pass in section 4 against the current repo.
- [ ] Which checkpoint and config flags (`auxiliary_time_cond`, `distill_type`, guidance scale and time window, weak-condition strength) the released student and teacher use.
- [ ] Whether RealSR, LSDIR-val and ScreenSR test sets and VOSR's metric code are available.
- [ ] A training set: VOSR's is unreleased. Candidate: LSDIR plus FFHQ with Real-ESRGAN degradation, as OSEDiff uses.
- [ ] Which VAE decoder inference uses for the 0.5B model (`sd21_lwdecoder.pth` or the stock decoder), for set A.
- [ ] Effect of the `@torch.compile` decorators on block and head when passes alternate between gradient and no-gradient mode. Disable them if they cause recompilation.
- [ ] That `forward_flexible` and the gradient-checkpointing path get the same loop change as `forward`.
- [ ] LoopMap's ablation numbers in section 3 against its PDF (arXiv 2612.10865).
- [ ] The [second-hand] rows in section 3: LoopMR, DOVE, SANA-SR, TinySR, and the OSEDiff ablation.

## 10. Sources

- LoopMap, "Structure-from-Motion by Looping a Feedforward Transformer": arxiv.org/abs/2612.10865
- Solv3R: arxiv.org/abs/2611.02857
- Déjà View: arxiv.org/abs/2605.30215
- Depth as Time in One-Step Generative Models: arxiv.org/abs/2610.03626
- VOSR: arxiv.org/abs/2604.03225, github.com/cswry/VOSR
- OSEDiff: arxiv.org/abs/2406.08177
- LoopMR: arxiv.org/abs/2611.14947 (ID inferred from a link, not confirmed)

## 11. Decisions and verification, 2026-12-11

This section overrides earlier sections where they conflict.

### 11.1 User decisions

- **Training data:** SA-Text train, 105,328 clean 512² crops at `/mnt/nvme1n1/unit_dataset/satext/train`. No stored low-quality inputs exist for this split. Low-quality inputs are synthesized on the fly with VOSR's own `RealESRGAN_degradation` and `params_realsr.yml`, unchanged.
- **Deciding benchmarks:** SA-Text test lv1, lv2, lv3 (1,000 pairs each: `satext_test_level_deg/lv{1,2,3}` 128² against `satext/test` 512²) and Real-Text (847 pairs, `real_text/{LQ,HQ}`), all under `/mnt/nvme1n1/unit_dataset`. Seven image metrics, no OCR metric.
- **Secondary benchmarks:** RealSR (`/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128`) and ScreenSR (`data/ScreenSR`). LSDIR-val is dropped: it is not on this machine.
- **GPUs:** at most 4 of the 8 RTX 5880 Ada (48 GB). Yield any card another user starts using.
- **Check-in:** report after the stage 1 pilot. Stop earlier only if a stop rule fires.

### 11.2 Section 9, checked against VOSR commit `516f292` (2026-09-08)

- [x] **Forward pass and function names:** as section 4 describes. `inference_vosr_onestep.py` replaces `model.forward` with `forward_flexible`, so the loop must live in one routine that both call.
- [x] **Flags:** the released `args.json` files carry no `auxiliary_time_cond`. The inference script defaults it to true for the student; the training script builds the teacher with false. Student: `distill_type: rcgm`, `cfg_scale: 0.5`, window 0–1, `weak_cond_strength_aelq: 0.1`. Teacher `cfg_scale: 2.0`.
- [x] **Metric code:** none in the repo beyond LPIPS and MUSIQ through `pyiqa` in the training loop. Use `pyiqa` for all seven.
- [x] **Decoder:** inference loads `sd21_lwdecoder.pth` for the 0.5B model. The training-loop evaluation uses the stock decoder. Set A and all evaluation use the lightweight decoder, frozen.
- [x] **Batch size:** `train_batch_size` is the global batch (`local = train_batch_size // num_processes`), so 32 matches the paper.
- [x] **Data loader:** `dataset_type: txt` reads a text file of image paths, not a folder as the README says.
- [x] **Random-number state:** the model has no dropout, so its forward pass draws no random numbers and the `set_rng_state` calls do nothing as released. The loop count must be drawn outside the forward pass and passed in.
- [ ] **`torch.compile`:** test by running. Open.
- [ ] **Literature rows:** not rechecked. They motivate the design and do not change what is built.

### 11.3 Corrections to section 5

- **Gradient switch:** `torch.set_grad_enabled(last and self.training)` would turn gradients back on inside the loss's `no_grad` blocks. Use `torch.is_grad_enabled() and last`.
- **Loop count:** one draw per optimizer step from a generator seeded by (seed, global step). Same value on every GPU and for every student call in that step.
- **Pairing:** a looped run and its control share the seed, so they see the same images, degradations and noise.
- **Single-pass control:** built without `loop_fuse`.
- **Set A inputs:** clean low-quality latent and full DINOv2 features, as at inference. Loss is pixel MSE plus 2 × LPIPS-VGG. Evaluation LPIPS is the `pyiqa` default (AlexNet), a different network.

### 11.4 Evaluation rules fixed before any run [mine]

- **Noise:** per-image noise from (seed, image index), identical across models, loop counts and step counts. Three seeds.
- **Weights:** EMA with decay 0.999 is primary for the pilot. Raw weights are reported beside it.
- **Metrics per seed:** PSNR, SSIM, LPIPS, DISTS and MUSIQ on all three seeds. NIQE and MANIQA on the first seed only, to bound cost.
- **Post-processing:** stage 0 runs the released student on RealSR with and without the wavelet colour fix, and with PSNR/SSIM on the Y channel and on RGB. The combination closest to section 4's RealSR row is locked for every later evaluation.
- **Reproduction tolerance:** RealSR PSNR within 0.3 dB, LPIPS within 0.01, MUSIQ within 1.0 of section 4. ScreenSR the same. Outside that, stop.
- **The loop works** if, at 4 passes against the single-pass control: LPIPS and DISTS both improve by more than twice the seed standard deviation on at least three of the four deciding benchmarks; PSNR averaged over the four does not fall; MUSIQ averaged over the four falls by no more than 1 point.
- **Known limit:** the seed standard deviation covers evaluation noise only. Each pilot arm is trained once, so run-to-run training variance is not measured.

### 11.5 Coordination with the lipforcing session (agreed 2026-12-11 18:30 KST)

The lipforcing project has full priority on GPUs and storage, always (user ruling). Message that session before every GPU launch.

- **GPUs tonight:** indices 4–7 only, short interruptible work only, until lipforcing's release message (expected about 20:30 KST, possibly 20:00–21:30). Never 0–3.
- **Blackout:** from that release message until lipforcing's all-clear (expected Sun Dec 13, 10:00–12:00 KST) nothing of ours runs on any GPU. Its 8-GPU run peaks within a few GB of the 48 GB limit per card.
- **Disk:** LoopedVOSR stays under 35 GB total on `/mnt/sde` until the all-clear. No optimizer state saved there. Keep sustained writes modest. The disk will still be tight afterwards; settle the pilot's checkpoint policy before launch.
- **Host RAM:** stay under 100 GB.
- **Consequence:** the stage 1 pilot cannot start before the all-clear. Section 6's checkpoint settings must change: final clean weights only.

### 11.6 Plan sanity review (Codex, round 1 of at most 2, 2026-12-11)

Verdict: two findings, both confirmed and fixed in place. Output in `reviews/gate1_r1_out.md`.

- **F1:** section 4 called the teacher's first branch "full condition" without saying its LQ latent is lightly noised. Wording fixed. Set B uses the released loss unchanged, so nothing built changes.
- **F2:** Real-Text has 847 pairs, not 849. My count had included the two directory entries. Fixed in 11.1.

### 11.7 Stage 0 item 1: reproduction and locked evaluation settings (2026-12-11)

Released `VOSR_0.5B_os`, seed 0, one step, through `eval_looped.py`. The pipeline is pixel-identical to the unmodified released script on 8 RealSR images (max difference 0).

| Benchmark | Setting | PSNR-Y | SSIM-Y | LPIPS | DISTS | MUSIQ |
|---|---|---|---|---|---|---|
| RealSR | Paper | 25.42 | 0.7220 | 0.2856 | 0.2110 | 69.78 |
| RealSR | light decoder, adain | 25.23 | 0.7196 | 0.2845 | 0.2088 | 69.78 |
| RealSR | light decoder, wavelet | 24.84 | 0.7117 | 0.2878 | 0.2106 | 69.91 |
| RealSR | light decoder, no fix | 24.44 | 0.7112 | 0.2862 | 0.2087 | 69.95 |
| ScreenSR | Paper | 21.94 | 0.6142 | 0.2198 | 0.1405 | 71.93 |
| ScreenSR | light decoder, adain | 21.89 | 0.6127 | 0.2216 | 0.1421 | 72.04 |
| ScreenSR | light decoder, wavelet | 21.88 | 0.6129 | 0.2155 | 0.1373 | 72.07 |

- **Locked for every later evaluation:** adain colour fix, light decoder, PSNR and SSIM on the Y channel of BT.601 YCbCr (`pyiqa` `color_space='ycbcr'`; its default Y is YIQ and reads about 1.3 dB lower).
- **Stop-gate:** passed. Both benchmarks are inside the 11.4 tolerances with the locked settings.
- **Notes:** the released script's default is wavelet, which leaves RealSR PSNR 0.58 dB low. ScreenSR is evaluated at scale 1 (its LR images are already 512²). VAE posterior sample versus mode makes no difference to 4 decimals.

### 11.8 Memory and speed on 48 GB cards (measured 2026-12-11)

- The released training script runs out of memory at 32 and at 16 images per card. 8 per card fits for set B; set A needs 4 per card because the pixel loss backpropagates through the decoder.
- Released set B without the loop: about 8 GPU-seconds per optimizer step at global batch 32. Looped set B on one card: 7.5 s (1 pass) to 14.1 s (4 passes), about 10.9 s on average.
- Set A on four cards: about 2.7 s per step looped. On two cards: about 4.2 s per step for the control.

### 11.9 Code review log (Codex `gpt-5.6-sol`, xhigh)

**Training side** (`models/lightningdit.py`, `vosr.py`, `train_vosr_distill.py`, `configs/looped/`, `tools/`, `tests/test_looped.py`, `tests/gpu_zero_fuse_equiv.py`): **PASS at round 2**, 2026-12-11 19:53 KST. Outputs in `reviews/gate2_train_r{1,2}_out.md`.

- Round 1: no blockers. Verified correct: loop semantics and gradient paths, default path bit-identical to upstream, loop-count plumbing, set A/B/C conventions, sampler isolation, EMA, all seven configs.
- Round 1 findings and outcome:
  - TR-01 (major): strict weight-loading check aborted the unchanged upstream config. Fixed with opt-in `strict_init`, set in our configs.
  - TR-02 (major): a resume restarts data order and crops, so a resumed run loses pairing with its partner. Accepted as a limit; every resume is recorded in `<run>/resume_events.jsonl`. **Run each pilot pair without interruption, or treat a resumed pair as unpaired.**
  - TR-03 (major): upstream's `_resume` suffix moves the output folder when `resume_ckpt` is set. Guarded: our configs refuse it. Resume by rerunning the identical command.
  - TR-04 (minor): step log held one rank's loss. Now reduced across ranks.
  - TR-05 (minor): GPU equivalence script could not fail. Now asserts.
- Runs started before this review (try-runs, 2026-12-11 evening): `A_loop`, `A_c1`, `A_loop_rms` under `/mnt/sdf/hyunbin/LoopedVOSR/runs/`. None of the five findings changes what those runs compute, but `A_c1` was resumed once and the arms used different GPU layouts, so they are unpaired.

**Evaluation side** (`eval_looped.py`, `looped_eval/`, `stage0/`, `tests/test_eval_core.py`): **PASS at round 4**, 2026-12-11 20:50 KST. Outputs in `reviews/gate2_eval_r{1,2,3,4}_out.md`.

- Round 1 verified correct: pairing, per-image noise, the match to the released non-tiled path, AdaIN source, strict loading and loop-option propagation, `n_steps`/`n_loops` plumbing, the Y definition, per-image averaging, block-probe formula and indices, the 8-19 span.
- Findings and outcome:
  - EV-01 (blocker): a finished unit was identified without the checkpoint, and every run's default tag was the same directory name, so two runs at one step could alias. Fixed: default tag carries the run name; each unit has a manifest of content hashes and options, compared before any skip; older units need `--accept_legacy`.
  - EV-02 (blocker as rated; a defaults issue): defaults were one seed and wavelet. Now `--seeds 0 1 2` and adain.
  - EV-03 (blocker as rated): teacher-gap guidance 0.5 versus the teacher's default 2.0. Rebutted and accepted: the student was distilled toward omega 0.5 with weak strength 0.1, so that is the teacher that measures set B's headroom. Default weak strength changed from the sampler's 0.15 to 0.1. **Rerun `teacher_gap.py` with the new default before quoting its numbers.**
  - EV-04 (major): NIQE/MANIQA followed seed value 0. Now the first requested seed; negative seeds rejected.
  - EV-05 (major): the cross-check against the released script could not fail. Now asserts.
  - EV-06 (major): non-finite values could be recorded. Now rejected everywhere.
  - EV-R3-01 (major, introduced in round 2's fixes): a shadowed name crashed `assert_equivalence.py`. Fixed, with end-to-end tests of its main path.
- Results written before the manifest existed (all of 2026-12-11 evening) used explicit unique tags and correct settings. They are valid but carry no manifest.

### 11.10 Checkpoint retention (user ruling, 2026-12-11 20:55 KST)

- Training saves a resumable checkpoint every 500 steps, on `/mnt/sdf/hyunbin/LoopedVOSR/runs/`. Only the 1000-step checkpoints are kept: a checkpoint at a step ending in 500 is deleted as soon as the next 1000-step checkpoint is completely written.
- `prune_ckpts.sh watch` enforces this. It deletes by explicit file name and `rmdir`, never recursively, skips anything a running process has open, and leaves unexpected contents in place. Log: `logs/prune.log`.
- Evaluate only 1000-step checkpoints from now on. The step-500 checkpoints of `A_loop`, `A_c1` and `A_loop_rms` were evaluated (raw weights, 300 SA-Text lv2 images) before deletion.

### 11.11 Stage 0 results and the try-runs of 2026-12-11 (evening)

All numbers below: seed 0, one sampling step, adain, Y channel. The try-run rows are raw weights on the first 300 SA-Text lv2 images.

**Stage 0 (released student)**

- **Item 1, reproduction:** passed, see 11.7.
- **Item 2, more sampling steps:** worse on both sets. RealSR PSNR 25.23 / 24.28 / 22.45 and LPIPS 0.285 / 0.300 / 0.336 at 1 / 2 / 4 steps. ScreenSR PSNR 21.89 / 21.03 / 19.58.
- **Item 3, block probe:** the output forms in blocks 23–27 and is still changing at the last block. Block 26 has higher PSNR than the final block (+1.2 dB on SA-Text lv2) and worse LPIPS (+0.03). Ran with wavelet; rerun with adain.
- **Item 4, repeat or skip blocks 8–19 untrained:** repeating gives PSNR +0.27 dB, LPIPS +0.033, MUSIQ −12.9 on RealSR (smoothing). Skipping hurts every metric.
- **Item 5, teacher gap:** the student is 0.3–0.6 dB PSNR behind its 25-step teacher with LPIPS about equal, so set B has little headroom. Ran at weak strength 0.15; rerun at the corrected 0.1.
- **Item 6, timing:** see 11.8.
- **Baseline on the deciding sets (released student, full 1,000 images):** SA-Text lv1 PSNR 22.92 / LPIPS 0.2216 / MUSIQ 74.25; lv2 22.94 / 0.2467 / 74.08; lv3 21.87 / 0.3054 / 73.67. Real-Text not finished.

**Try-runs, loss set A** (not paired: different GPU layouts, control resumed twice)

> **Superseded for the two loop rows (see 11.13).** A gradient bug meant the feedback layer was trained only on 2-pass steps in both looped runs. The control and released-student rows stand. The loop rows and the three loop bullets below are kept as a record of what was measured, not as evidence about looping.

| Model | Step | Passes | PSNR | SSIM | LPIPS | DISTS | MUSIQ |
|---|---|---|---|---|---|---|---|
| Released student | 0 | 1 | 22.95 | 0.6489 | 0.2542 | 0.1731 | 73.84 |
| Control `A_c1` | 500 | 1 | 24.78 | 0.7029 | 0.2101 | 0.1506 | 69.51 |
| Control `A_c1` | 1000 | 1 | 24.86 | 0.7032 | 0.2069 | 0.1476 | 69.01 |
| Control `A_c1` | 1500 | 1 | 24.78 | 0.6990 | 0.2021 | 0.1467 | 69.16 |
| Plain loop `A_loop` | 500 | 1 / 2 / 4 | 24.47 / 24.45 / 24.29 | 0.6919 / 0.6920 / 0.6838 | 0.2175 / 0.2203 / 0.2344 | 0.1557 / 0.1548 / 0.1616 | 69.45 / 69.44 / 68.14 |
| Plain loop `A_loop` | 1000 | 1 / 2 / 4 | 24.82 / 24.64 / 24.52 | 0.6985 / 0.6926 / 0.6876 | 0.2105 / 0.2167 / 0.2200 | 0.1509 / 0.1563 / 0.1549 | 68.57 / 67.28 / 67.74 |
| Normalised loop `A_loop_rms` | 500 | 1 / 2 / 4 | 24.85 / 24.77 / 24.77 | 0.7048 / 0.7042 / 0.7041 | 0.2109 / 0.2107 / 0.2107 | 0.1508 / 0.1505 / 0.1505 | 69.11 / 69.27 / 69.27 |
| Normalised loop `A_loop_rms` | 1000 | 1 / 2 / 4 | 24.89 / 24.86 / 24.86 | 0.7008 / 0.7018 / 0.7018 | 0.2064 / 0.2079 / 0.2080 | 0.1491 / 0.1496 / 0.1497 | 68.54 / 68.64 / 68.65 |
| Normalised loop `A_loop_rms` | 1500 | 1 / 2 / 4 | 24.81 / 24.77 / 24.77 | 0.6998 / 0.7006 / 0.7006 | 0.2052 / 0.2055 / 0.2054 | 0.1468 / 0.1471 / 0.1471 | 69.24 / 69.53 / 69.54 |
| Normalised loop `A_loop_rms` | 2000 | 1 | 24.86 | 0.7012 | 0.2037 | 0.1478 | 69.55 |

- **Fine-tuning dominates:** 500 steps of set A on SA-Text gain 1.8 dB PSNR and 0.044 LPIPS over the released student and lose about 4 MUSIQ points.
- **Plain feedback (plan 5.1 as written) hurts:** the hidden state fed back has RMS about 13 against 0.33 for the input tokens, so the zero-initialised layer grows fast (40% of the input's magnitude after 20 steps). Training loss spikes at steps 200–400, and extra passes are worse than one at steps 500 and 1000.
- **RMS-normalised feedback is neutral:** level with the control at every pass count and step. Two and four passes are identical to three decimals, so the loop settles after one extra pass. No gain yet.
- **Training loss, normalised loop, steps 500 onward:** 0.715 / 0.714 / 0.708 / 0.704 at 1 / 2 / 3 / 4 passes (control 0.706). The 4-versus-1 difference is 0.011 with standard error 0.007.
- **How scale is handled elsewhere:** LoopMap states no normalisation for its linear fusion and trains with Muon; Solv3R rescales the state to a fixed RMS after every pass and reports collapse at 1,024 passes without it.

**Where the runs stopped (all GPUs released to lipforcing at 21:10 KST)**

| Run | Last step | Checkpoints kept | Resume |
|---|---|---|---|
| `A_loop` | 1016 | 1000 | rerun the same command (4 GPUs) |
| `A_c1` | 1936 | 1000, 1500 | rerun the same command (2 GPUs, `train_batch_size=8 gradient_accumulation_steps=4`) |
| `A_loop_rms` | 2197 | 1000, 2000 | rerun the same command (4 GPUs) |

### 11.12 Why the normalised loop is neutral, and what changes for the pilot (2026-12-11, 21:30 KST)

> **Partly superseded (see 11.13).** The layer sizes below were measured on runs where the feedback layer was updated on about a quarter of the steps only. The scale mismatch (state RMS 13 against 0.33) stands. The reading of the growth as optimizer noise and the 'neutral' label do not.

Feedback layer (`loop_fuse`, 1024 × 1024, zero-initialised, AdamW at 2e-5), raw weights:

| Run | Step | Frobenius norm | Top singular value | Feedback RMS / anchor RMS (isotropic estimate) |
|---|---|---|---|---|
| Plain loop | 1000 | 0.292 | 0.144 | about 36% (state RMS 13) |
| Normalised loop | 1000 | 0.288 | 0.077 | about 3% (state RMS 1) |
| Normalised loop | 2000 | 0.383 | 0.094 | about 4% |

- The layer is the same size in both runs at step 1000: Adam's step size does not depend on the input scale. The plain loop's feedback is 13 times stronger only through its input.
- Growth from step 1000 to 2000 is close to the square root of the step ratio, and the spectrum is near flat (top 8 singular values hold about 8% of the total). That is mostly accumulated optimizer noise with a modest structured part. [mine]
- Extrapolated, the normalised loop reaches about 6% at step 5,000 and about 18% at 50,000. Tonight's two points were strong unstructured feedback (harmful) and weak feedback (no effect).

Changes to the pilot's set A stage [mine]:

- Looped arm: state-normalised (`A_loop_rms`). The plain loop stays as a finished ablation.
- Add `A_loop_rms_lr3`: the same with a 3× learning rate on the feedback layer. Not 10×, which would reach the plain loop's magnitude within 1,000 steps.
- Add `A_loop_hq`: plan 5.2(a), feed back the previous pass's clean-latent estimate `z_t − t·u_prev` through a zero-initialised patch embedding (about 16K weights). Uses `t`, not `t − r`, so the fed-back tensor is always a clean-latent estimate; identical to the plan's formula in the one-step case.
- At every 1000 steps record the feedback layer's size and the per-pass output change (`--diagnostics`). Extend a pair beyond 5,000 steps only if both are still rising.

### 11.13 Gradient bug in the looped try-runs, and its fix (found 2026-12-11 22:37 KST)

- **Bug (Codex finding FB-01, reproduced independently on CPU):** training runs under bf16 autocast, which caches the cast of each weight on first use. In a 3- or 4-pass step the feedback layer is first used in a no-gradient pass, so its cached cast carries no graph and the final pass reuses it. The feedback layer received a gradient only on 2-pass steps, about a quarter of all steps. With the compile decorators on, as in the real runs, blocks, head and embedders kept their gradients (checked on CPU with the inductor backend; CUDA check pending).
- **Why the earlier reviews and tests missed it:** none ran under autocast.
- **Effect:** both looped try-runs (`A_loop`, `A_loop_rms`) are invalid as evidence about looping. Unaffected: the control `A_c1`, the released-student baselines, all of stage 0, and the scale-mismatch measurement.
- **Fix:** a looped model clears the autocast cache at the start of every gradient call and again before the final pass, making each gradient call self-contained. The un-looped control never clears and stays bit-identical to upstream. The second clear alone was not enough: in set C the reconstruction call after set B's no-gradient rollouts lost its gradient to the embedders and the DINOv2 projection (Codex round 2).
- **Tests:** 134 in `tests/test_looped.py`, including per-term isolation for set C, bit-identical gradients after a prior no-gradient call, and negative controls. `tests/gpu_feedback_grad_check.py` runs the real loss sequences on GPU and must pass before any looped run.
- **Housekeeping:** the two compromised runs are renamed `runs/A_loop_tryrun_gradbug` and `runs/A_loop_rms_tryrun_gradbug` (logs kept, checkpoints deleted with the user's approval), and their evaluations moved to `eval/tryrun_20261211_gradbug/`.
- **Consequence for the pilot:** every looped arm starts from scratch. Rerun both the plain and the normalised loop on set A: their comparison was the main thing the try-runs seemed to show and it is no longer supported.

### 11.14 Feedback-variant review and the Sunday runbook (written 2026-12-11 23:25 KST)

**Review:** the `loop_feedback` feature (modes `hidden`, `hq`, `both`) and the gradient fix **passed Codex at round 3**, 23:21 KST. Outputs in `reviews/gate2_feedback_r{1,2,3}_out.md`. A diff of the reviewed tree is saved as `reviews/snapshot_tree_reviewed_*.diff`. Not yet run on a GPU: the `hq` and `both` modes, the gradient fix on CUDA, the rewritten `tests/gpu_feedback_grad_check.py`, the edited `stage0/teacher_gap.py`.

**State when the GPUs went to lipforcing (21:10 KST):** nothing of ours on any GPU. Control `A_c1` stopped at step 1936 with checkpoints 1000 and 1500 (2-GPU layout, resumed twice). `prune_ckpts.sh watch` may still be running (CPU only, harmless).

**When lipforcing sends the all-clear (expected Sun 2026-12-13, 10:00–12:00 KST):**

1. Confirm all eight cards are empty (`nvidia-smi`), then tell the `lipforcing` session which cards we take and for how long. It keeps full priority: on any release request run `release_gpus.sh <indices|all>` and confirm.
2. GPU checks, one card, from `VOSR/` with `PYTHONPATH=. TORCH_HOME=$PWD/preset/ckpts/torch_cache` (about 10 minutes). All must pass before any looped run:
   - `python tests/gpu_feedback_grad_check.py`
   - `python tests/gpu_zero_fuse_equiv.py`
   - `python stage0/assert_equivalence.py --loop_feedback hq` and `--loop_feedback both`
   - first `A_loop_hq` steps with `TORCH_LOGS=recompiles`, to confirm no recompile-limit hit, plus step time and peak memory.
3. Set A stage, four cards per run, same seed, uninterrupted, so every looped arm is paired with the control. Launch as in 11.8/T's report: `torchrun --nproc_per_node=4 --master_port <unique> train_vosr_distill.py --config configs/looped/<name>.yml --set checkpointing_steps=500`. About 3.5 hours per pair of runs.
   - Wave 1: `A_c1` (fresh, into a new output folder; keep tonight's unpaired run as is) and `A_loop_rms`.
   - Wave 2: `A_loop_hq` and `A_loop_rms_lr3`.
   - Wave 3: `A_loop` (plain) alongside `B_c1`.
4. At every 1000-step checkpoint: `eval_looped.py` on raw and EMA weights with `--diagnostics`, plus the feedback layer's norm. Use the first 300 SA-Text lv2 images for tracking; the locked full protocol (four deciding sets, seeds 0 1 2) only at step 5000.
5. Pick the feedback variant for sets B and C from the set A stage. Then `B_loop`, `C_c1`, `C_loop`. Rough total for everything: 130 GPU-hours of training, about 17 hours on eight cards, plus about 4 hours of full evaluation.
6. Rerun with reviewed code before quoting: `stage0/teacher_gap.py` (new default weak strength 0.1), `stage0/block_probe.py` (adain), the released student on Real-Text.
7. Report to the user after the pilot, or earlier if a stop rule fires (section 8, as amended in 11.4).

### 11.15 Repository (2026-12-12)

- **Remote:** `git@github.com-paulcho:paulcho98/LoopedVOSR.git` (private), default branch `main`. Local branch `looped` tracks it. Tag `upstream-base` marks VOSR commit `516f292`; `git diff upstream-base` is the whole project diff. Remote `upstream` is `cswry/VOSR`.
- **Layout:** the repository root is the VOSR code tree. The plan, the review log and the server scripts live under `project/`; the old paths `/mnt/sde/hyunbin/LoopedVOSR/{plan.md,reviews,release_gpus.sh,prune_ckpts.sh}` are symlinks into it.
- **Identity:** repo-local `user.name paulcho98`. The machine's global git identity and `gh` logins belong to other people and must not be used. No attribution trailers in commits.
- **Convention:** commit after each reviewed change and after each stage's results are written into this file, and push. Reviews from now on diff against the last reviewed commit, not against `upstream-base`.
- **Not tracked:** weights, datasets, the environment, run and evaluation outputs. Before making the repository public: add change notices to the three modified upstream files (Apache-2.0), and remove server paths and scheduling notes from this file and the review transcripts.

### 11.16 External design review (Astra) and what it changes (2026-12-12)

Accepted after discussion with the user. Nothing here changes the decision rule in 11.4.

**Framing.** The objective lets the model ignore the loop (feedback at zero is a valid solution) while the backbone improves by ordinary fine-tuning. The primary quantity is therefore the same-checkpoint gain between pass counts, measured per image with the same noise.

**Analysis**
- Report three gains separately: fine-tuning (control minus released), recurrent (K passes minus 1 pass, same weights), total (looped at K minus control).
- Report the recurrent gain per interval: 1→2, 2→4, 4→8, 8→16, and 1→4. Gains confined to 1→2 mean two-pass self-conditioning, not iterative refinement; falling numbers at 8 and 16 mean instability.
- Statistics: average over the three noise seeds within an image, then bootstrap over source images (several crops share one source image; SA-Text lv1–3 are the same crops at three levels). This does not cover training-run variance.
- Diagnostics per pass transition, in latent space and on a small decoded subset, split into text and non-text regions: update size `r = |Δ|/|e|`, alignment `a = cos(e, Δ)`, and the exact relative error reduction `G = 2ra − r²`. Also the measured feedback magnitude relative to the anchor, with its spatial distribution.
- OCR as a secondary analysis: recognition inside ground-truth text regions; character error rate, word accuracy, and wrong/right transitions between pass counts; stratified by text height in the LQ image, length, and degradation level. Recogniser to be chosen.

**Experiments added**
- **Frozen control plus feedback** (central): freeze the 5,000-step control and train only the feedback modules, depths 2–4. Pass 1 is then exactly the control, so the recurrent gain is the total gain with no run-to-run noise. Freezing the released student would be confounded: under set A the feedback path would absorb the 1.8 dB fine-tuning gain. A null here is a lower bound, since the backbone cannot adapt. If positive, add a parameter-matched single-pass adapter as a control for "extra trainable capacity".
- **Gradient through the last two passes** on the normalised hidden-state loop, global batch unchanged. LoopMap reports last-pass-only within one point of full unrolling; for output feedback the stop-gradient is the natural design.

**Deferred**
- HQ − LQ residual feedback. It is not a reparametrisation of output feedback (my first claim was wrong: absorbing the LQ term into the shared input embedding would also change pass 1), but it is close, and it is only worth an arm if frozen output feedback shows gains.
- Feedback shuffling (correct, zero, shuffled, magnitude-matched random): run once any loop's output measurably depends on the pass count, including harmfully.
- Observation-consistency error across passes: only on a diagnostic set built with a replayable, seeded degradation. The existing lv1–3 inputs cannot be used; their degradation parameters are unknown.
- The 3× learning-rate arm drops below the two experiments above.

**GPU order:** checks; fresh control with normalised loop; output feedback with plain loop; frozen control plus feedback (hidden and output variants); two-pass gradient; then sets B and C as the results direct.

### 11.17 Additions after the design review: what was built and reviewed (2026-12-12)

All built on CPU; nothing here has run on a GPU or on a real checkpoint. Each piece is its own commit and was reviewed by Codex against that commit. Prompts and outputs: `project/reviews/gate2_{frozen,diag,bptt,ocr,region,ocrregion}_r*`.

| Piece | Commits | Review outcome |
|---|---|---|
| Test hardening; feedback-only training on a frozen backbone (`train_feedback_only`, `loop_min_depth`) | `423bdd1` | Pass, round 1, no findings |
| Per-pass correction diagnostics, measured feedback magnitude, paired-gain analysis (`looped_eval/mech.py`, `analyze.py`) | `430994f`, `4a68425`, `f3dab74` | Pass, round 3 |
| Gradient through the last N passes (`loop_grad_passes`) | `1f8aea1`, `234ad87` | Pass, round 2 (three minor findings) |
| OCR: TAIR spotting runner, image export, parsing, analysis | `47611d5`, `6d6e49b`, `1624b24`, `eb938b3` | Pass, round 4 |
| OCR: recognition inside ground-truth regions with ABCNet v2 | `e234947`, `1624b24`, `eb938b3` | Pass, round 4 (combined with the above) |

Findings worth remembering:

- **Checkpoint identity.** Same-checkpoint comparisons require equal weight hashes on both sides; overrides only admit results that carry no hash, and region comparisons admit none.
- **Source images.** Real-Text's 847 crops come from 235 photographs (up to 27 crops each); SA-Text test's 1,000 crops from 986. The bootstrap resamples source images, with the three SA-Text levels pooled by source.
- **Correction diagnostics are one-step only.** With more sampling steps, `z_t − t·u` is an extrapolation at the early steps, not a clean-latent estimate.
- **Character error rate** is total edits over total reference characters. The per-instance mean is reported separately.
- **Completeness.** Both OCR paths validate against the dataset's full image list; limited runs record their image set.
- **ABCNet v2 on CPU is not the protocol.** Its CPU BezierAlign omits the half-pixel shift the CUDA path applies. CPU region reads are smoke tests only and marked not reportable.

OCR protocol (secondary analysis, never part of the decision rule):

- **Spotting:** the user's TAIR setup, TESTR and ABCNet v2, on SA-Text lv1–3 and Real-Text; headline is end-to-end F without lexicon, with detection F. Lexicon scores are optional and omitted when the lexicon is missing or empty.
- **TAIR installation:** lives at `/mnt/nvme1n1/hyunbin/TAIR_eval`; its code and environments point at `/mnt/dataset1/hyunbin/TAIR_eval`. That path was missing until 2026-12-12 15:19 KST, when a symlink to the real location was created with the user's approval. Every ground-truth, lexicon and checkpoint path in its evaluators resolves again, and our launcher no longer needs its in-process path translation (it adds it only when the old path is absent). The launcher never writes into the installation.
- **TESTR on Real-Text:** its ground truth has 932 samples, 85 not among the 847 images; their 160 instances count as missed. Report both the protocol's score and the one restricted to the 847 images (on an existing result: F 0.5263 against 0.5509), with the protocol's as the headline for comparability with TAIR (user decision, 2026-12-12).
- **Region recognition:** ABCNet v2's recogniser on ground-truth regions (SA-Text and Real-Text), for per-instance right/wrong transitions between pass counts, stratified by text height in the LQ image, length, character class, level, vertical and poor-fit flags.
- **Agreement gate, fixed in advance:** on the first GPU session, on a full SA-Text level and on Real-Text, against an ABCNet v2 spotting run on the same exported images. The integration fails if case-insensitive exact agreement on matched instances is below 0.80, or if the region reader is right on fewer than 0.90 of the instances the protocol read correctly. No region number is used before it passes.

Additions to the runbook in 11.14:

- GPU checks now also cover the un-looped control (`tests/gpu_feedback_grad_check.py`).
- After the fresh control finishes: `A_fb_rms_frozen` and `A_fb_hq_frozen` with `--set pretrained_ckpt=<control>/checkpoints/checkpoint-00005000/clean_weights/ema_model.safetensors`; evaluate with `--assert_same_backbone` against that control.
- `A_loop_rms_bp2` (two gradient-carrying passes, 2 images per card): measure memory on its first steps.
- Tracking at each 1000-step checkpoint adds `--diagnostics` (one-step) and `--n_loops 1 2 4 8 16` on the 300-image subset; `python -m looped_eval.analyze` for the paired gains.
- At step 5000: `--export_images` (seed 0) for 1, 2, 4, 8 passes, then the spotting runner for both spotters and the region recogniser, then `python -m looped_eval.ocr_analyze`.

### 11.18 Pickup by a new session; borrowed-GPU and checkpoint rulings; run-time scripts (2026-12-12, 17:15–18:25 KST)

Nothing ran on a GPU. Lipforcing still holds all eight cards; its all-clear is expected about Sun 2026-12-13 02:30–03:00 KST.

**User rulings (2026-12-12, about 18:00 KST)**

- **Borrowed GPUs.** Our runs have no priority at all; preemption by another user of the machine is likely. If another user's process lands on a card we hold, yield it at once and do not restage the run. Read as: the preempted run is never relaunched anywhere; its checkpoints so far are kept and evaluated; the taken card is off-limits until its user leaves; the run's other cards return to the queue.
- **Layout.** Four cards per run, two runs at a time on all eight (confirmed after I offered two cards per run with two cards left free).
- **Checkpoints.** As runs progress, delete every optimizer/resume state except the latest; older 1000-step checkpoints keep `clean_weights/`; older in-between checkpoints are deleted. With this a finished 5,000-step run holds about 28 GB instead of 60 GB, so the eleven pilot runs fit in the 539 GB free on `/mnt/sdf`.

**Consequences for the pilot**

- A preempted arm is lost from that point on. If the fresh control is preempted, the arms paired with it are compared at its last 1000-step checkpoint, and the frozen-backbone runs start from that checkpoint instead of step 5000. Any such case is marked in the results.
- Set A at 4 images per card peaks at 40 GB of 48 GB, so a tracking evaluation cannot share a training card. With two 4-card runs no card is free: the 1000-step tracking evaluations of a wave run in the gap after it, on all eight cards.
- Lipforcing asked that nothing more be added to `/mnt/sde` after its all-clear. Temp files and run-time logs go to `/mnt/sdf/hyunbin/LoopedVOSR/{.tmp,logs}`.

**Run-time scripts** (bash, `project/scripts/`; CPU tests in `project/scripts/tests/`, all passing)

| Script | What it does |
|---|---|
| `prune_ckpts.sh` | The checkpoint rule above. Deletes by explicit name; never touches the latest complete checkpoint, a checkpoint still open in a process, or `smoke_*` runs. |
| `yield_watch.sh`, `release_gpus.sh`, `ours.sh` | Polls every 3 seconds; when a process that is not ours is on a card with one of ours, kills our job's whole session on that card and logs the event. Ours means: carries `LOOPEDVOSR_JOB=1`, or runs from the project's Python environment. |
| `pilot/launch_train.sh`, `gpu_checks.sh`, `track_eval.sh`, `track_wave.sh`, `gpu_job.sh` | Start GPU jobs with the marker, only while the watcher's heartbeat is fresh. Per-card checks and evaluation workers each run in their own session. |
| `pilot/wait_runs.sh` | Reports when runs reach a step or a complete checkpoint, stall, are yielded, or the watcher dies. |

**Review (Codex `gpt-5.6-sol`, xhigh, infrastructure depth, 2 rounds).** Prompts and outputs: `reviews/gate2_infra_r{1,2}_*`. CPU tests of 471 Python cases were rerun at pickup and pass.

- Round 1 on `d0efde2`: the cleaner was found sound. Eight findings, all accepted and fixed in `3590b46`:
  - INF-01: the watcher's heartbeat stayed fresh while `nvidia-smi` failed. Now touched only after a successful poll.
  - INF-02: a yield needed two consecutive polls, so a short-lived process was missed. Now the first poll yields, after re-checking both sides.
  - INF-03: per-card checks and evaluation workers shared one session, so one yield killed all cards. Now one session per card.
  - INF-04: `wait_runs.sh log 5000` could never fire (the step log is 0-based). Fixed.
  - INF-05: a checkpoint with a stalled writer could be reported complete. Now also requires that no process has it open.
  - INF-06: a yield between launch and the waiter's start was missed. The launch now records a cursor.
  - INF-07: caller overrides could replace `checkpointing_steps` or `output_dir`. Now refused.
  - INF-08: one-card launches bypassed `torchrun`. Now always `torchrun`.
- Round 2 on `3590b46`: seven closed; INF-02 had one remaining race (the other process exiting between two reads in the re-check). Fixed in `b379e7b` with the reviewer's one-line fix; tests rerun; no third round (cap of two for infrastructure).
- Noted, not fixed: if an evaluation worker is between two jobs at the instant of a yield, it can start its next job on the yielded card. The watcher's next poll, 3 seconds later, kills it.

### 11.19 First looping results: step 5000 of the three end-to-end looped arms (2026-12-14, tracking subset)

Evaluation gap after `A_loop` (user request), GPUs 2–5, 10:44–12:13 KST. **Tracking protocol only**: first 300 SA-Text lv2 images, seed 0, one step, adain, 1/2/4/8/16 passes with `--diagnostics`. This is not the locked decision protocol (four deciding sets, seeds 0 1 2), so no decision-rule verdict is drawn here. Paired analysis: `python -m looped_eval.analyze` (cluster bootstrap over source images, 297 sources), outputs in `/mnt/sdf/hyunbin/LoopedVOSR/eval/analysis/*_s5000_{ema,raw}.{json,txt}`. Gains are signed so that positive is better (LPIPS and DISTS: decrease).

Raw means, EMA weights (raw weights in brackets where they differ in direction):

| Model | Passes | PSNR-Y | SSIM-Y | LPIPS | DISTS | MUSIQ |
|---|---|---|---|---|---|---|
| Control `A_c1_pilot` | 1 | 24.908 | 0.7031 | 0.2006 | 0.1441 | 69.49 |
| `A_loop_rms` | 1 / 2 / 4 / 16 | 24.901 / 24.933 / 24.939 / 24.938 | 0.7025 / 0.7040 / 0.7042 / 0.7042 | 0.2004 / 0.2000 / 0.2000 / 0.2000 | 0.1442 / 0.1444 / 0.1445 / 0.1446 | 69.51 / 69.59 / 69.62 / 69.63 |
| `A_loop_hq` | 1 / 2 / 4 / 16 | 24.900 / 24.902 / 24.902 / 24.902 | 0.7028 / 0.7030 / 0.7030 / 0.7030 | 0.2003 / 0.2005 / 0.2005 / 0.2005 | 0.1442 | 69.50 / 69.52 / 69.52 / 69.52 |
| `A_loop` (plain) | 1 / 2 / 4 / 16 | 24.871 / 24.882 / 24.854 / 24.840 | 0.7026 / 0.7032 / 0.7022 / 0.7017 | 0.2034 / 0.2038 / 0.2049 / 0.2051 | 0.1465 / 0.1485 / 0.1491 / 0.1494 | 69.58 / 69.69 / 69.74 / 69.75 |

Paired gains, EMA, 95% intervals:

- **`A_loop_rms`, recurrent 1→4:** PSNR +0.037 dB [+0.026, +0.050], SSIM +0.0017, LPIPS +0.0004 [−0.0002, +0.0009], DISTS −0.0003 [−0.0007, +0.0000], MUSIQ +0.12. Almost all of it is 1→2 (+0.032 dB); 2→4 adds +0.006; 4→8 and 8→16 are zero. Stable to 16 passes. At 1 pass it equals the control (joint training did not weaken the first exit). Total gain at 4 passes over the control: PSNR +0.030 dB [+0.013, +0.050], LPIPS and DISTS not distinguishable from zero.
- **`A_loop_hq` (output feedback):** inert. Feedback magnitude rho = 0.018 of the anchor; 1→4 PSNR +0.003 [−0.000, +0.005]; level with the control.
- **`A_loop` (plain hidden feedback):** active and harmful for fidelity. rho ≈ 0.93 (EMA) to 1.09 (raw): the fed-back state is as large as the input tokens. Correction gain G is negative at every transition. EMA 1→4: LPIPS −0.0015, DISTS −0.0026 (worse), PSNR −0.017; at 4 passes against the control: PSNR −0.054 dB, LPIPS −0.0043, DISTS −0.0050, MUSIQ +0.25. Raw weights are worse and keep degrading to 16 passes (PSNR 24.87 → 24.76).

Correction diagnostics (latent, all pixels, transitions 1→2, 2→3, 3→4; `G = 2ra − r²` is the relative error reduction):

| Run | Weights | r | a | G | rho |
|---|---|---|---|---|---|
| `A_loop_rms` | EMA | 0.142 / 0.048 / 0.025 | 0.089 / 0.027 / 0.003 | +0.0057 / +0.0004 / −0.0003 | 0.160 |
| `A_loop_rms` | raw | 0.160 / 0.056 / 0.029 | 0.089 / 0.025 / 0.010 | +0.0032 / −0.0002 / −0.0001 | 0.189 |
| `A_loop_hq` | EMA | 0.040 / 0.006 / 0.002 | 0.101 / −0.015 / −0.007 | +0.0059 / −0.0002 / 0.0000 | 0.018 |
| `A_loop` | EMA | 0.204 / 0.099 / 0.060 | 0.072 / 0.028 / −0.005 | −0.0113 / −0.0043 / −0.0040 | 0.933 |
| `A_loop` | raw | 0.254 / 0.127 / 0.079 | 0.091 / 0.013 / −0.006 | −0.0179 / −0.0125 / −0.0069 | 1.074 |

Reading [mine]:
- Only the normalised hidden loop helps, and by very little: +0.03 dB, with no perceptual gain. Its update is mostly orthogonal to the error (a ≈ 0.09), and the loop settles after the second pass. This is two-pass self-conditioning, not iterative refinement (11.16).
- Output feedback learned to stay near zero. The plain loop's feedback is as large as its input and makes things worse.
- The normalised loop's feedback is larger in the raw weights than in the EMA (rho 0.189 against 0.160), so the feedback layer was still growing at step 5000.
- The frozen-backbone runs (now training) are the cleaner test of whether feedback can add anything when the backbone cannot absorb it.

### 11.20 Frozen-backbone runs at step 5000 (2026-12-14 20:56, tracking subset)

Same protocol as 11.19. Pass 1 of both runs reproduces the control exactly (PSNR-Y 24.9083, LPIPS 0.2006, identical to `A_c1_pilot` step 5000 EMA), and `--assert_same_backbone` confirmed every non-feedback tensor bit for bit. Gains positive = better (LPIPS and DISTS: decrease), 95% cluster-bootstrap intervals, 297 sources.

| Run | Weights | 1→4 PSNR-Y | 1→4 LPIPS | 1→4 DISTS | 1→4 MUSIQ |
|---|---|---|---|---|---|
| `A_fb_rms_frozen` | EMA | +0.008 [−0.005, +0.022] | +0.0016 [+0.0010, +0.0023] | +0.0010 [+0.0006, +0.0014] | −0.12 [−0.18, −0.05] |
| `A_fb_rms_frozen` | raw | +0.010 [−0.002, +0.024] | +0.0012 [+0.0005, +0.0018] | +0.0008 [+0.0004, +0.0012] | −0.28 [−0.36, −0.21] |
| `A_fb_hq_frozen` | EMA | −0.014 [−0.018, −0.010] | +0.0011 [+0.0008, +0.0014] | +0.0009 [+0.0008, +0.0011] | +0.02 [−0.01, +0.05] |
| `A_fb_hq_frozen` | raw | −0.008 [−0.012, −0.004] | +0.0011 [+0.0007, +0.0014] | +0.0008 [+0.0007, +0.0010] | +0.00 [−0.03, +0.03] |

- Both feedback modules, trained alone on a frozen control, give a small, clearly non-zero perceptual gain: LPIPS 0.2006 → 0.1990 (−0.8% relative) and DISTS 0.1441 → 0.1431. PSNR is flat (hidden) or slightly lower (clean latent).
- Again almost all of it arrives at the second pass; passes 3–16 change nothing.
- Scale [mine]: fine-tuning alone moved LPIPS by 0.054 on this subset; the feedback adds about 3% of that. Whether a parameter-matched single-pass adapter (about 1M parameters, same loss) would get the same is untested (11.16); without that control the gain cannot be attributed to looping rather than extra trainable capacity.

### 11.21 Trend over checkpoints, all set-A runs (2026-12-15 01:21, tracking subset)

58 tracking evaluations (2026-12-14 20:05 to 2026-12-15 01:21), on 8 GPUs after the user lifted the 4-card cap for evaluation. All succeeded; no preemption. The full protocol was dropped at the user's request. Steps 1000 to 4000: 1/2/4 passes with diagnostics; step 5000: 1 to 16 passes. Same subset as 11.19: 300 SA-Text lv2 images, seed 0. One noise seed means single differences below about 0.015 dB or 0.0007 LPIPS are noise. The trend across five checkpoints is the signal.

Gain from 1 to 4 passes, same checkpoint; positive is better; rho is the feedback size relative to the anchor:

| Run | Weights | 1000 | 2000 | 3000 | 4000 | 5000 |
|---|---|---|---|---|---|---|
| `A_loop_rms` | EMA, PSNR dB | −0.044 | −0.011 | +0.008 | +0.022 | +0.037 |
| `A_loop_rms` | raw, PSNR dB | −0.017 | −0.005 | −0.004 | +0.039 | +0.016 |
| `A_loop_rms` | rho (EMA) | 0.049 | 0.082 | 0.111 | 0.137 | 0.160 |
| `A_loop_rms_bp2` | EMA, PSNR dB | −0.048 | −0.012 | +0.001 | +0.020 | +0.031 |
| `A_loop_rms_bp2` | raw, PSNR dB | +0.004 | +0.005 | −0.001 | +0.017 | +0.037 |
| `A_loop_hq` | EMA, PSNR dB | −0.001 | +0.002 | 0.000 | +0.002 | +0.003 |
| `A_loop` | raw, LPIPS ×10⁻³ | −1.95 | −3.54 | −4.68 | −6.22 | −7.27 |
| `A_fb_rms_frozen` | EMA, LPIPS ×10⁻³ | +0.93 | +1.34 | +1.56 | +1.76 | +1.62 |
| `A_fb_hq_frozen` | EMA, LPIPS ×10⁻³ | +0.35 | +0.60 | +0.80 | +1.00 | +1.10 |

Control at 1 pass, PSNR-Y (EMA / raw): step 1000 24.65 / 24.85; 2000 24.85 / 24.86; 3000 24.88 / 24.86; 4000 24.88 / 24.85; 5000 24.91 / 24.87. The raw control has been flat since step 1000; the EMA rise is lag catching up.

`A_loop_rms_bp2` at step 5000 (EMA): 1→4 PSNR +0.031 [+0.021, +0.043], LPIPS +0.0006 [+0.0001, +0.0011]. At 4 passes against the control: PSNR +0.008 [−0.019, +0.032], LPIPS +0.0013 [−0.0004, +0.0027]. Its first exit is a little weaker than the control's (−0.023 dB at 1 pass). This is no better than gradient through the last pass only.

Reading [mine]:
- **The only rising signal is the normalised hidden loop's PSNR gain from extra passes.** It rises about +0.02 dB per 1,000 steps in the EMA weights, roughly in step with its feedback size, from both `A_loop_rms` and `A_loop_rms_bp2`. Its LPIPS gain stays at noise level throughout.
- **Gradient through two passes adds nothing** over the last pass alone.
- **Output feedback trained end to end stays inert.** The plain loop gets steadily worse as its feedback grows.
- **The frozen runs' perceptual gain** levels off for hidden feedback after step 4000 (about 0.0017 LPIPS). For clean-latent feedback it is still creeping up (0.35 to 1.1 ×10⁻³ over 5,000 steps).
- **The extension candidate:** only the `A_c1_pilot` / `A_loop_rms` pair, resumed together from step 5000 so it stays paired. All other arms can stop.

### 11.22 `A_loop_rms` extended to 15,000 updates (2026-12-15, tracking subset)

User decision (2026-12-15 03:30): extend the normalised loop, the only arm whose recurrent gain was still rising, on 4 GPUs; the control was not needed "at the moment". `A_loop_rms` resumed from its full step-5000 state at 03:34 (reseeded with seed + 5000, logged in `resume_events.jsonl`) and reached 15,000 at 09:52, about 2.2 s per update. The control `A_c1_pilot` was started first and stopped at step 5071 before writing a checkpoint, so its full step-5000 state is intact and it can still be extended on the same data stream.

Training loss (MSE + 2 × LPIPS-VGG, mean per 1,000 updates, ±0.0017): 0.692 at 4,000–4,999, 0.686 at 5,000–5,999, 0.678 at 9,000–9,999, 0.673 at 13,000–13,800. Still falling, about −0.002 per 1,000 updates. Over the first 5,000 updates, where the control saw identical data, the looped run's loss was lower by 0.000 / 0.0007 / 0.0015 / 0.0016 / 0.0023 per 1,000-update bin.

Gain from 1 to 4 passes, same checkpoint, EMA weights, 300 SA-Text lv2 images, seed 0 (positive = better):

| Step | PSNR-Y at 1 pass | LPIPS at 1 pass | 1→4 PSNR | 1→4 LPIPS | 1→4 DISTS | rho |
|---|---|---|---|---|---|---|
| 5000 | 24.901 | 0.2004 | +0.037 | +0.0004 | −0.0003 | 0.160 |
| 6000 | 24.902 | 0.1999 | +0.040 | +0.0006 | −0.0003 | 0.180 |
| 7000 | 24.906 | 0.1996 | +0.042 | +0.0007 | −0.0003 | 0.195 |
| 8000 | 24.905 | 0.1994 | +0.046 | +0.0010 | 0.0000 | 0.209 |
| 9000 | 24.897 | 0.1991 | +0.050 | +0.0010 | +0.0002 | 0.220 |
| 10000 | 24.898 | 0.1987 | +0.054 | +0.0010 | +0.0004 | 0.229 |
| 11000 | 24.904 | 0.1975 | +0.056 | +0.0011 | +0.0001 | 0.238 |
| 12000 | 24.899 | 0.1976 | +0.062 | +0.0011 | 0.0000 | 0.246 |
| 13000 | 24.899 | 0.1977 | +0.060 | +0.0013 | 0.0000 | 0.254 |
| 14000 | 24.913 | 0.1977 | +0.066 | +0.0017 | +0.0002 | 0.261 |
| 15000 | 24.914 | 0.1975 | +0.072 | +0.0013 | +0.0002 | 0.268 |

Step 15000 with intervals (`eval/analysis/A_loop_rms_s15000_{ema,raw}.txt`):
- EMA: 1→2 PSNR +0.061 [+0.048, +0.076]; 1→4 PSNR +0.072 [+0.054, +0.092], LPIPS +0.0013 [+0.0007, +0.0020], DISTS +0.0002 [−0.0003, +0.0007], MUSIQ +0.07 (n.s.); 4→8 zero (stable).
- Raw: 1→4 PSNR +0.059 [+0.041, +0.078], LPIPS +0.0009 [+0.0000, +0.0018], MUSIQ −0.30.

Raw weights, same protocol (added 2026-12-15 11:36, step 7000 at 12:10; `eval/A_loop_rms_step<N>_raw/`):

| Step | PSNR-Y at 1 pass | LPIPS at 1 pass | 1→4 PSNR | 1→4 LPIPS | 1→4 DISTS | rho |
|---|---|---|---|---|---|---|
| 5000 | 24.908 | 0.2042 | +0.016 | +0.0010 | +0.0004 | 0.189 |
| 7000 | 24.886 | 0.2002 | +0.036 | +0.0013 | +0.0002 | 0.218 |
| 8000 | 24.790 | 0.2013 | +0.050 | +0.0014 | +0.0005 | 0.227 |
| 9000 | 24.788 | 0.2015 | +0.007 | +0.0018 | +0.0008 | 0.234 |
| 10000 | 24.888 | 0.2012 | +0.063 | +0.0010 | +0.0005 | 0.239 |
| 11000 | 24.938 | 0.2008 | +0.027 | +0.0013 | +0.0002 | 0.253 |
| 12000 | 24.723 | 0.1993 | +0.015 | +0.0011 | +0.0007 | 0.260 |
| 14000 | 24.851 | 0.2001 | +0.049 | +0.0015 | +0.0009 | 0.272 |
| 15000 | 24.927 | 0.2019 | +0.059 | +0.0009 | +0.0002 | 0.280 |

- Steps 6000 and 13000 are missing: their evaluations were stopped at 11:04 by the borrowed-GPU rule when another user's jobs started on GPUs 2 and 7, and were not restaged. Step 7000 was moved to GPU 5 and finished at 12:07.
- The raw weights are noisy from one checkpoint to the next: PSNR-Y at 1 pass moves between 24.72 and 24.94, and the 1→4 PSNR gain between +0.007 and +0.063, with no clear trend. The EMA weights are the ones to read. The raw LPIPS gain is positive at every step (+0.0009 to +0.0018) and so is the raw DISTS gain (+0.0002 to +0.0009), a little more than in the EMA weights.

Reading [mine]:
- **Tripling the training doubled the recurrent gain**, from +0.037 to +0.072 dB. From step 5000 on it rises at a steady rate of about +0.0035 dB per 1,000 updates (+0.017 over 5,000–10,000, +0.018 over 10,000–15,000), in proportion to the feedback size (gain / rho stays between 0.22 and 0.27).
- **Correction (2026-12-15 11:00, after the odd-thousand steps were added):** this section first said the growth slows after step 10000. That holds for the feedback size (rho +0.069 over 5,000–10,000, +0.039 over 10,000–15,000), not for the PSNR gain. The slowdown is at step 5000: over 2,000–5,000 the gain rose about +0.016 dB per 1,000 updates, four to five times faster. Step 5000 is also the resume point; the log shows weights, optimizer, scheduler and EMA state restored and the learning rate is constant (2e-5), so only the data order changed there. Why the rate drops at that step is not established. (Checked 2026-12-15 14:25, after an outside review attributed the change to EMA lag: the trainer, model, data and config files are identical at the two launch commits, `a6382bb` and `75ce428`; removing the lag from the EMA series under a linear-mixing approximation with decay 0.999 leaves the change in place, with implied interval averages +0.029, +0.047, +0.041, +0.043 for 3–4k to 6–7k; EMA lag does explain the negative values at 1,000–2,000; single raw checkpoints are too noisy to decide. Still not established, and no decision depends on it.) At the present rate the 1→4 gain would reach +0.1 dB near step 23,000 (linear extrapolation, not measured).
- **The gain is statistically clear and practically negligible.** It is 1–3% of what fine-tuning alone gives (+1.96 dB, LPIPS −0.054), DISTS does not move, and about 85% of it comes from the second pass.
- **No total-gain comparison past 5,000:** the control was not extended. At step 5000 the recurrent gain and the gain over the control were nearly equal.
- **Conclusion for loss set A at ×4 on SA-Text:** the loop is active but negligible. The decision rule of 11.4 would not be met; it was not formally evaluated with the full protocol (user: not worth it unless something shows a meaningful change).

### 11.23 Does the gain grow as the input gets worse? `A_loop_rms` step 15000 on lv1, lv2, lv3 (2026-12-15 12:10)

Asked for by the user as evidence for the arbitrary-scale decision: if recurrence helps more on harder inputs, the gain from extra passes should rise from SA-Text lv1 to lv3. Same checkpoint (step 15000, EMA), same 300 crops at the three degradation levels (297 sources), seed 0, one step, adain, 1/2/4 passes. lv2 is the unit of 11.22; lv1 and lv3 were run on GPU 5 with `--diagnostics --pixel_diagnostics 300` (11:28 to 11:56, no preemption). Paired analysis: `eval/analysis/A_loop_rms_s15000_ema_levels.{txt,json}`. Degradation level is a stand-in for magnification, not the same thing. Positive = better.

Means at 1 / 2 / 4 passes:

| Level | PSNR-Y | LPIPS | DISTS | MUSIQ |
|---|---|---|---|---|
| lv1 | 24.788 / 24.887 / 24.912 | 0.1737 / 0.1728 / 0.1725 | 0.1278 / 0.1277 / 0.1277 | 70.12 / 70.14 / 70.16 |
| lv2 | 24.914 / 24.974 / 24.985 | 0.1975 / 0.1963 / 0.1962 | 0.1411 / 0.1408 / 0.1409 | 69.33 / 69.33 / 69.40 |
| lv3 | 23.754 / 23.795 / 23.797 | 0.2556 / 0.2533 / 0.2521 | 0.1758 / 0.1752 / 0.1749 | 67.93 / 68.01 / 68.16 |

Gain from 1 to 4 passes, 95% cluster-bootstrap intervals:

| Level | PSNR-Y | LPIPS | DISTS | MUSIQ |
|---|---|---|---|---|
| lv1 | +0.124 [+0.097, +0.153] | +0.0012 [+0.0004, +0.0018] | +0.0001 [−0.0002, +0.0005] | +0.04 [−0.04, +0.12] |
| lv2 | +0.072 [+0.054, +0.092] | +0.0013 [+0.0007, +0.0020] | +0.0002 [−0.0003, +0.0007] | +0.07 [−0.02, +0.15] |
| lv3 | +0.043 [+0.027, +0.060] | +0.0035 [+0.0020, +0.0055] | +0.0009 [+0.0002, +0.0017] | +0.24 [+0.11, +0.37] |
| lv3 − lv2, paired | −0.029 [−0.054, −0.005] | +0.0021 [+0.0005, +0.0042] | +0.0007 [−0.0002, +0.0016] | +0.17 [+0.03, +0.32] |
| lv3 − lv1, paired | −0.081 [−0.114, −0.050] | +0.0023 [+0.0007, +0.0044] | +0.0007 [−0.0000, +0.0016] | +0.20 [+0.06, +0.34] |

Gain from 2 to 4 passes: PSNR-Y +0.025 / +0.011 / +0.002 (lv1 / lv2 / lv3); LPIPS +0.0003 / +0.0001 / +0.0012 [+0.0002, +0.0026]; MUSIQ +0.02 / +0.07 / +0.15.

Decoded-pixel diagnostics (first run of `--pixel_diagnostics`; relative squared-error reduction per pass transition, pixels before the colour fix, mean ± standard error over 300 images):

| Level | Region | 1→2 | 2→3 | 3→4 |
|---|---|---|---|---|
| lv1 | all | +2.30% ± 0.22 | +0.55% ± 0.09 | +0.10% ± 0.04 |
| lv1 | text | +2.76% ± 0.37 | +0.86% ± 0.18 | +0.20% ± 0.07 |
| lv1 | non-text | +2.29% ± 0.21 | +0.56% ± 0.08 | +0.08% ± 0.04 |
| lv3 | all | +0.92% ± 0.17 | +0.17% ± 0.05 | −0.01% ± 0.03 |
| lv3 | text | +1.62% ± 0.27 | +0.13% ± 0.11 | +0.05% ± 0.07 |
| lv3 | non-text | +0.80% ± 0.15 | +0.14% ± 0.05 | −0.03% ± 0.03 |

Text minus non-text at the second pass, paired per image: lv1 +0.47% ± 0.32; lv3 +0.83% ± 0.28. The feedback size and the update statistics barely change with the level (rho 0.264 / 0.268 / 0.278; first update r 0.176 / 0.187 / 0.199, alignment a 0.109 / 0.108 / 0.115).

How the lv3 LPIPS gain is distributed: median +0.0021 and 5%-trimmed mean +0.0024 (lv2: +0.0010 and +0.0013); 68% of images improve; the ten largest gains carry half of the total. One crop, `sa_858602_crop_0`, goes from LPIPS 0.513 to 0.465 to 0.285 over 1 / 2 / 4 passes (PSNR-Y 24.90 to 25.45, MUSIQ 51.6 to 63.0); without it the mean gain is +0.0027, without the top three +0.0022. Its images were not saved (only the first 16 of a unit are).

Reading [mine]:
- **Fidelity and perception move in opposite directions with difficulty.** The PSNR gain from extra passes falls by two thirds from the lightest to the heaviest level; the LPIPS gain is unchanged from lv1 to lv2 and about doubles at lv3 for the typical image (2.7 times in the mean), and DISTS and MUSIQ move for the first time. The prediction written before the run (little growth with difficulty) holds for PSNR and fails for the perceptual metrics.
- **Later passes matter perceptually only at the hardest level**, and there mostly in a few images; in pixel error they matter more at the easiest level. The 2→4 LPIPS gain at lv3 has median +0.0003.
- **Text regions do gain more than the rest at the second pass on hard inputs** (1.6% against 0.8% of squared pixel error at lv3, three standard errors apart), which the latent statistic of 11.19 only hinted at. In decibels this is about 0.07 against 0.035.
- **Pixel-space error reduction is about three times the latent figure** at lv1 (2.3% against 0.8%) and matches the PSNR gain (+0.10 dB), so the latent `G` understates what the loop does in the image; comparisons between arms that rest on latent `G` alone should be read with that in mind.
- **Everything is still small.** The largest effect here is LPIPS −0.0035 on 0.2556 (1.4%) for about twice the compute. One seed, one 300-image subset.
- **For the arbitrary-scale decision:** the check did not come out flat. On the brief's own measure (LPIPS) the gain rises at the hardest level and the pass-2-to-4 part appears there for the first time, which is the direction that experiment needs; on PSNR it goes the other way. This supports at most a 5,000-step go/no-go pilot with a perceptual primary readout, not the 20,000-step run. Undecided (user).

### 11.24 Two follow-up checks on the step-15000 checkpoint: what changes at lv3, and Real-Text (2026-12-15 13:16)

Both on GPU 0 at the user's direction, 12:52 to 13:16, no preemption (`logs/track/chain_gpu0_1215.sh`). Same checkpoint and settings as 11.23 (EMA, seed 0, one step, adain, 1/2/4 passes).

**1. SA-Text lv3 again with all 300 outputs saved** (tag `A_loop_rms_step15000_ema_img`; no diagnostics). The rerun reproduces 11.23 per image to within 0.00012 LPIPS and 0.004 dB. Side-by-side sheets (input, 1, 2, 4 passes, ground truth) of the five largest LPIPS gains and the four largest losses: `eval/analysis/figs/lv3_s15000_{top1_gain_full,top5_gains,top4_losses}.png`.

- The largest gains are texture and repeated structure appearing. `sa_858602_crop_0` (LPIPS 0.513 / 0.465 / 0.285): after one and two passes the building facade is a smeared, streaky surface; after four it is a regular window grid, close to the ground truth. `sa_838655_crop_0` (0.408 / 0.327 / 0.307): wood grain appears at the second pass. `sa_862341_crop_1` (0.184 / 0.145 / 0.129): the grid of a glass facade becomes sharper and more regular.
- Characters are not corrected. The sign in the first crop reads "PLAD7" after one pass and "PLAEZ" after four (ground truth "PLATZ"); wrong letters in the other crops ("NINTANDO", the Boots and Nike logos) are the same at every pass count. The larger pixel gain in text regions (11.23) is sharper strokes, not right characters. OCR is unlikely to move; it was not run.
- Gains and losses are lopsided: the three largest gains are 0.228, 0.102 and 0.056 LPIPS, the largest loss 0.029, and the loss cases show no visible difference between pass counts.

**2. Real-Text, first 300 images** (default tag; `--diagnostics --pixel_diagnostics 300`; analysis `eval/analysis/A_loop_rms_s15000_ema_realtext.{txt,json}`). The first 300 crops in name order come from 76 photographs taken with two of the set's cameras, so the sample is narrower than an SA-Text level and the bootstrap has 76 clusters.

| Passes | PSNR-Y | LPIPS | DISTS | MUSIQ |
|---|---|---|---|---|
| 1 | 27.724 | 0.2411 | 0.2010 | 53.99 |
| 2 | 27.673 | 0.2374 | 0.2001 | 53.78 |
| 4 | 27.654 | 0.2381 | 0.2009 | 53.67 |

Paired gains (positive = better): 1→2 PSNR −0.051 [−0.078, −0.024], LPIPS +0.0036 [+0.0014, +0.0056], DISTS +0.0009 [−0.0001, +0.0016]; 2→4 PSNR −0.019 [−0.031, −0.008], LPIPS −0.0007 [−0.0015, +0.0001], DISTS −0.0008 [−0.0012, −0.0004]; 1→4 PSNR −0.070 [−0.106, −0.036], LPIPS +0.0030 [+0.0006, +0.0053], DISTS +0.0001, MUSIQ −0.32 [−0.64, +0.04]. 67% of images improve in LPIPS at the second pass (median +0.0022). The update is as large as on SA-Text (r 0.191, rho 0.268) but less aligned with the error (a 0.068 against 0.11), so the squared pixel error rises by 1.1% ± 0.3 at the second pass, in text and non-text regions alike.

Gain from 1 to 4 passes across the four sets, same checkpoint:

| Set | PSNR-Y | LPIPS | Best pass count for LPIPS |
|---|---|---|---|
| SA-Text lv1 | +0.124 | +0.0012 | 4 |
| SA-Text lv2 | +0.072 | +0.0013 | 4 |
| SA-Text lv3 | +0.043 | +0.0035 | 4 |
| Real-Text (subset) | −0.070 | +0.0030 (+0.0036 at 2 passes) | 2 |

Reading [mine]:
- **What the loop adds is texture.** On easy synthetic inputs that lowers pixel error; on hard synthetic inputs it raises perceptual scores with PSNR nearly flat; on real photographs, which the fine-tuning data does not match, it raises LPIPS at a small cost in PSNR, and passes 3 and 4 take part of it back.
- **The one case of structure emerging over later passes** (the facade at lv3) is the behaviour the project set out to find. It is three clear images in 300 and does not appear in the Real-Text aggregate.
- **The decision rule of 11.4 would still not be met**: DISTS does not improve on three of four sets and PSNR is down on Real-Text.
- **For the arbitrary-scale decision:** the perceptual gain is present on all four sets and larger where the input is worse or unfamiliar, which is the direction that experiment needs; its late-pass readout is supported only by the lv3 tail. Undecided (user).

### 11.25 Zero-shot magnification and output-size test of the step-15000 checkpoint (2026-12-15 16:10)

Asked for by the user (the design came from the Antigravity discussion; changes mine): does the gain from extra passes grow at higher magnification, or at a larger output, on the existing checkpoint? `A_loop_rms` step 15000 EMA, which was trained at ×4 and 512 output only, is evaluated without any training at seven magnifications and at 1024 output. K = 1, 2, 4 passes, seed 0, one step, adain. GPU 0 only, 14:49 to 16:07, no preemption.

**How it was run.** Evaluation with the reviewed code of the arbitrary-scale clone (`asr.protocol controlled`, `asr.eval_asr`; `asr_prep/asr_20261214_opus`, head `b09ca11`, unmodified; its first GPU use). Inputs: 512 crops from SA-Text test (first 100), DIV2K_V2_val (one crop per scene, 92) and RealCE val 52mm (centre crop of the first 50 photographs); each crop at ×2, ×4, ×5.3, ×8, ×10.7, ×12, ×16 in two families, bicubic (clean downsampling) and complex (the realistic degradation, one draw per crop with the same physical parameters at every scale); and the centre 1024 crop of the same 50 RealCE photographs at ×4 (LR 256) and ×8 (LR 128). The same noise per crop at every scale, family and K. Scripts, runbook and commands: `project/scripts/zeroshot/` (written by an Opus agent; Codex `gpt-6.3-astra` Gate 2: round 1 FAIL on the parity tooling with the analysis confirmed correct, round 2 PASS_WITH_MINORS, minors fixed; `eval/zeroshot_scale/reviews/`). Data, units, analysis and figures: `eval/zeroshot_scale/` (analysis `analysis/full.{txt,json}`).

**Parity gate before any new number.** On the first 100 SA-Text lv2 pairs the clone's evaluator reproduces the main evaluator's per-image results to within 0.00015 LPIPS, 0.006 dB PSNR-Y and 0.033 MUSIQ; two runs of the main evaluator on identical inputs differ by up to 0.00012, 0.004 and 0.048. Means agree to five decimals; the reviewer's own check puts the largest discrepancy in a mean gain at 0.2–1.1% of the effects reported here. The pass-consistency check (`--check_trace`) is exact at 512 and at 1024. `analysis/parity_r2.json`.

Gain from 1 to 4 passes, positive = better, source-level bootstrap; * = 95% interval excludes zero.

Bicubic inputs, PSNR-Y (dB):

| Set | ×2 | ×4 | ×5.3 | ×8 | ×10.7 | ×12 | ×16 |
|---|---|---|---|---|---|---|---|
| SA-Text (100 crops) | +0.092* | +0.079* | +0.056* | +0.053* | +0.103* | +0.125* | +0.127* |
| DIV2K (92 crops) | +0.097* | +0.076* | +0.048* | +0.041* | +0.066* | +0.058* | +0.097* |
| RealCE (50 crops) | +0.127* | +0.138* | +0.105* | +0.176* | +0.232* | +0.227* | +0.260* |

Bicubic inputs, LPIPS:

| Set | ×2 | ×4 | ×5.3 | ×8 | ×10.7 | ×12 | ×16 |
|---|---|---|---|---|---|---|---|
| SA-Text (100 crops) | +0.0019* | +0.0009* | +0.0010* | +0.0029* | +0.0016* | +0.0016 | +0.0052* |
| DIV2K (92 crops) | +0.0023* | +0.0010 | +0.0002 | +0.0009 | +0.0032* | +0.0024* | +0.0056* |
| RealCE (50 crops) | +0.0008 | +0.0013 | +0.0013 | −0.0003 | +0.0009 | +0.0013 | +0.0052 |

Complex inputs, PSNR-Y (dB):

| Set | ×2 | ×4 | ×5.3 | ×8 | ×10.7 | ×12 | ×16 |
|---|---|---|---|---|---|---|---|
| SA-Text (100 crops) | +0.038* | +0.038* | +0.030* | +0.038* | +0.020 | +0.021 | +0.002 |
| DIV2K (92 crops) | +0.030* | +0.013 | +0.006 | −0.001 | −0.003 | −0.016 | −0.039* |
| RealCE (50 crops) | +0.057* | +0.046 | +0.088* | +0.038 | +0.029 | +0.023 | −0.011 |

Complex inputs, LPIPS:

| Set | ×2 | ×4 | ×5.3 | ×8 | ×10.7 | ×12 | ×16 |
|---|---|---|---|---|---|---|---|
| SA-Text (100 crops) | +0.0018* | +0.0023* | +0.0020* | +0.0012 | −0.0013 | +0.0002 | −0.0006 |
| DIV2K (92 crops) | +0.0013 | +0.0011 | +0.0021 | −0.0016 | −0.0011 | +0.0010 | −0.0051* |
| RealCE (50 crops) | +0.0053 | +0.0014 | +0.0097* | +0.0039 | −0.0002 | +0.0058 | −0.0149* |

For scale, one-pass LPIPS at ×4 / ×8 / ×16: bicubic SA-Text 0.146 / 0.198 / 0.281; DIV2K 0.181 / 0.254 / 0.349; RealCE 0.163 / 0.192 / 0.248; complex SA-Text 0.258 / 0.344 / 0.473; DIV2K 0.319 / 0.413 / 0.545; RealCE 0.241 / 0.308 / 0.457.

Gain at ×16 minus gain at ×4 on the same crops (1→4): bicubic LPIPS +0.0043 [+0.0019, +0.0070] on SA-Text, +0.0046 [+0.0018, +0.0074] on DIV2K, +0.0039 [−0.0060, +0.0116] on RealCE; bicubic PSNR-Y +0.048 [+0.017, +0.080], +0.022 [−0.014, +0.062], +0.122 [+0.020, +0.228]; complex LPIPS −0.0029 [−0.0083, +0.0028], −0.0062 [−0.0112, −0.0014], −0.0164 [−0.0338, −0.0013]. The gain from pass 2 to pass 4 is within ±0.001 LPIPS of zero in every bicubic cell and reaches +0.05 dB PSNR-Y only for RealCE at ×16; in the complex cells at ×16 it is negative (PSNR-Y −0.012, −0.019, −0.032; LPIPS −0.0019, −0.0025, −0.0078).

1024 output (RealCE, 50 photographs, batch 2):

| Case | One-pass PSNR-Y / LPIPS | 1→4 PSNR-Y | 1→4 LPIPS | Crops improved (LPIPS) | 2→4 LPIPS |
|---|---|---|---|---|---|
| Bicubic ×4 (256 → 1024) | 27.68 / 0.2247 | +0.024 [−0.036, +0.092] | −0.0060 [−0.0103, −0.0023] | 26% | −0.0004 [−0.0012, +0.0003] |
| Bicubic ×8 (128 → 1024) | 24.68 / 0.3272 | −0.100 [−0.181, −0.027] | −0.0139 [−0.0209, −0.0077] | 30% | −0.0031 [−0.0067, −0.0004] |
| Complex ×4 | 23.37 / 0.4032 | −0.231 [−0.361, −0.116] | −0.0119 [−0.0169, −0.0074] | 18% | −0.0023 [−0.0060, +0.0008] |
| Complex ×8 | 22.12 / 0.4448 | −0.004 [−0.072, +0.083] | −0.0018 [−0.0088, +0.0081] | 40% | −0.0026 [−0.0049, −0.0009] |

The same photographs at 512 output (centre 512 crop), bicubic ×4: one pass 29.72 dB / 0.1629, 1→4 PSNR-Y +0.138 [+0.095, +0.185], LPIPS +0.0013 [−0.0004, +0.0030].

Images (`eval/zeroshot_scale/figs/<set>/<family>/<scale>/<pair>/sheet.png`; the four largest LPIPS gains and losses in four cells, regenerated and checked against the stored values):
- SA-Text bicubic ×16, largest gain (`sa_827929_crop_1`, LPIPS 0.381 / 0.298 / 0.292): the second pass lays a fine texture over a wall that one pass leaves smooth, and sharpens edges; the ground truth wall is marble.
- DIV2K complex ×16, largest loss (`0866_pch_00018`, 0.450 / 0.512 / 0.535): extra passes put a mesh-like texture on a penguin's smooth belly.
- RealCE 1024 bicubic ×8, largest loss (`ip11pro_output_TextSR_renew_17`, 0.349 / 0.387 / 0.455, PSNR-Y 23.33 / 22.86 / 22.38): each extra pass strengthens a horizontal comb-like artifact across lines of text.

Reading [mine]:
- **On clean inputs the gain from extra passes is present at every magnification and is largest at the extremes.** It is clearly larger at ×16 than at ×4 (LPIPS five to six times, on SA-Text and DIV2K), but it does not rise steadily: on those two sets it is smallest between ×4 and ×8, and ×2 gains more than ×4. On RealCE the PSNR gain rises with magnification from ×5.3 up and the LPIPS gain is not distinguishable from zero at any magnification (50 crops). The whole effect stays small: at ×16 it is about 2% of the one-pass LPIPS and +0.10 to +0.26 dB.
- **On realistically degraded inputs there is no growth.** The gain is present near the training magnification (×2 to ×5.3), absent from ×8 on, and at ×16 extra passes make LPIPS worse on two of three sets (DIV2K and RealCE) and DISTS lower on all three (clearly on DIV2K).
- **It remains a second-pass effect.** Passes 3 and 4 add almost nothing on clean inputs at any magnification and do the damage on complex ×16 inputs. No sign of multi-pass refinement appearing at higher magnification.
- **At 1024 output the loop hurts.** On the photographs where extra passes help at 512, they make LPIPS worse in 70–82% of crops in three of the four 1024 cells (the fourth, complex ×8, shows no clear change), and PSNR too at bicubic ×8 and complex ×4. The one-pass model is already weaker at 1024 than at 512 on the same scenes, and the loop amplifies a periodic artifact. The hypothesis that a larger canvas gives later passes more to refine is not supported zero-shot.
- **Same mechanism as 11.24:** what the extra pass adds is texture. Where texture is called for (a marble wall) scores improve; where it is not (a smooth surface) or where the model is outside its training range (the 4,096-token grid of a 1024 output, heavy realistic degradation at ×16) it adds artifacts.
- **What this does not show.** Everything is zero-shot: the checkpoint saw only ×4 at 512. Poor behaviour at complex ×16 and at 1024 says the loop as trained does not transfer there, not what a loop trained at those magnifications or sizes would do. The bicubic growth at ×16 is the only support here for "more benefit at higher magnification", and bicubic is not the blind setting the user is targeting. One seed; RealCE has 50 crops and wide intervals.
- **For the direction decision:** no support for late-pass refinement at higher magnification (the arbitrary-scale brief's primary readout), weak support for a larger second-pass gain at high magnification on clean inputs, and a warning that the loop is fragile outside its training distribution. Undecided (user).
