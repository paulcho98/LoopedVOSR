OpenAI Codex v0.175.0
--------
workdir: /mnt/sde/hyunbin/LoopedVOSR
model: gpt-5.6-sol
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 01a2687b-77c4-7403-8fb3-424f5f8952cb
--------
user
You are the independent, adversarial code reviewer for the "Looped VOSR" experiment. You have passed the training side, the evaluation side, and the feedback feature with its autocast gradient fix. This review covers ONE new commit that changes the reviewed loop routine. Verify everything against the code; do not take the author's word for anything.

Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (git branch `looped`). The commit under review is the one whose subject starts with "Add gradient through the last N passes (loop_grad_passes)"; find it with `git log --oneline -6` and review `git show <sha>`. Files in it: `models/lightningdit.py`, `train_vosr_distill.py`, `configs/looped/A_loop_rms_bp2.yml`, `tests/test_looped.py`. It sits on top of two other unreviewed-at-dispatch commits (feedback-only training; evaluation diagnostics) that have their own reviews running; judge THIS commit's diff, reading file contents at the commit with `git show <sha>:<path>`, and ignore the working tree, which may hold later edits. Specification: `project/plan.md` section 11.16 ("Gradient through the last two passes") and 11.13 (the autocast gradient bug and its fix). Earlier reports: `project/reviews/`, in particular `gate2_feedback_r{1,2,3}_out.md`.

## What the commit claims to do
- New model option `loop_grad_passes` (constructor argument, config key recorded in args.json). Default 1 is the reviewed behaviour, claimed bit-identical in outputs and gradients. With an integer N >= 2, or the string `all`, the last N passes of a call ("carry" passes) run with gradient on undetached anchor, conditioning and DINOv2 tokens, and the state handed from one carry pass to the next is NOT detached: the hidden state, and in `hq`/`both` mode the head output of a carry pass and the clean-latent estimate z_t - t*u built from it. Earlier passes stay gradient-free with detached inputs. An enclosing no_grad is still respected. `return_passes` still returns detached tensors.
- The autocast-cache clear that used to sit before the final pass now sits before the FIRST carry pass (when that is not pass 0); the entry clear at the start of every gradient call is unchanged. Claim: every gradient call remains self-contained for any N.
- Config `A_loop_rms_bp2.yml` = `A_loop_rms.yml` with `loop_grad_passes: 2`, per-card micro-batch halved and accumulation doubled so the global batch stays 32.
- Tests: gradients for N = 2 and `all` equal a hand-written unrolled reference in fp32 for every parameter (hidden with and without RMS, hq, both; depths 2-4); N = 1 bit-identical to the default; under bf16 autocast the output equals a cache-disabled run and gradients are close to it; the extra gradient contributed by the second carry pass is preserved under bf16; zero-init equivalence; per-pass grad modes; the isolated-term and self-contained-call tests at N = 2; a compiled CPU probe.

## What to hunt for
- Correctness of the gradient for N >= 2: is the dependence of pass k+1 on pass k differentiated through every path that exists in the forward computation (hidden state through `loop_fuse` and through RMS normalisation; in hq/both the head output, the estimate, and `loop_embed`; the shared anchor and conditioning) and through nothing that should be cut? Does the hand-written reference in the tests really implement the intended unroll independently of the code under test, or does it share the code path so that both could be wrong together?
- The default: any change at N = 1 in values, gradients, number of head evaluations, RNG, or the autocast behaviour you passed in the previous review (re-check the "self-contained gradient call" property at N = 1 against the previous implementation).
- The moved clear: for N >= 2 can any carry pass use a cast cached under no_grad, in any feedback mode, at any depth, in sets A, B and C with their real call order, with gradient accumulation and DDP, and when combined with feedback-only training (frozen backbone) where some passes have gradient enabled but no requires-grad inputs? Is a clear needed in any case where the condition is false?
- The head on carry passes in hq/both: gradient flows through the head parameters via the fed-back estimate; is that intended and tested, and does it interact with `@torch.compile` (grad-mode variants, recompile limit of 8) in a way that could fail or silently fall back to eager in a real run?
- Memory and the config: does `A_loop_rms_bp2.yml` differ from `A_loop_rms.yml` only in the intended keys, and is its global batch really 32 under the 4-GPU layout?
- Interaction with `train_feedback_only`, `loop_min_depth`, `loop_fuse_lr_mult`, `strict_init`, checkpoint loading (a checkpoint trained with N = 2 is an ordinary looped state dict), and the evaluation loader, which rejects unknown args.json keys containing "loop" (the key is training-only; the loader change is in a separate commit and is not under review here, but say if evaluation of such a run would be wrong rather than merely refused).
- Tests that pass vacuously, including whether the bf16 comparisons would detect a misplaced clear in every mode (the author says the hq mode needs the "extra contribution" test for that).

## How to report
Quote file:line at the commit. No style or naming remarks. For each finding: id (BP-01, ...), severity (BLOCKER = wrong numbers or a broken arm; MAJOR = likely to mislead or fail in a real run; MINOR = worth fixing, does not change conclusions), evidence, a concrete failure scenario, and the smallest fix. Most severe first. Under "Verified correct", one line each for the important things you checked. Under "Regressions against previously passed behaviour" say "none" or list them.

Finish with a final line that begins with the token `G2B-R1-VERDICT-V5H9:` followed by a space and exactly one word, PASS or FINDINGS.

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll anchor the review to the target commit, read the specification and prior feedback reports, then inspect the commit snapshots—not the working tree. I’ll also run focused tests where the environment permits, with special attention to the autocast cache boundary and the independence of the reference unroll.
exec
/bin/bash -lc "git log --oneline -6 && git status --short --branch && git rev-parse --show-toplevel && rg -n \"11\\.13|11\\.16\" project/plan.md" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 4ms:
1f8aea1 Add gradient through the last N passes (loop_grad_passes)
430994f Add per-pass correction diagnostics, measured feedback magnitude and paired-gain analysis
423bdd1 Add feedback-only training on a frozen backbone; harden gradient tests
7b07779 plan: integrate external design review (paired gains, diagnostics, frozen-control and two-pass experiments)
415c6ed plan: record repository setup and conventions
bf17245 Add project plan, code review log and server scripts
## looped...origin/main [ahead 3]
 M eval_looped.py
 A looped_eval/ocr_analyze.py
 A looped_eval/ocr_common.py
 A looped_eval/ocr_regions.py
 A looped_eval/ocr_tair.py
 M looped_eval/pipeline.py
 A looped_eval/tair/launch.py
 A tests/fixtures/tair/abcnet_samtext_lv1/details/lexicon/sa_827563_crop_0.json
 A tests/fixtures/tair/abcnet_samtext_lv1/details/lexicon/sa_827622_crop_0.json
 A tests/fixtures/tair/abcnet_samtext_lv1/details/lexicon/sa_828073_crop_1.json
 A tests/fixtures/tair/abcnet_samtext_lv1/details/lexicon/summary.csv
 A tests/fixtures/tair/abcnet_samtext_lv1/details/non_lexicon/sa_827563_crop_0.json
 A tests/fixtures/tair/abcnet_samtext_lv1/details/non_lexicon/sa_827622_crop_0.json
 A tests/fixtures/tair/abcnet_samtext_lv1/details/non_lexicon/sa_828073_crop_1.json
 A tests/fixtures/tair/abcnet_samtext_lv1/details/non_lexicon/summary.csv
 A tests/fixtures/tair/abcnet_samtext_lv1/run.log
 A tests/fixtures/tair/testr_samtext_lv1/details/sa_827563_crop_0.json
 A tests/fixtures/tair/testr_samtext_lv1/details/sa_827622_crop_0.json
 A tests/fixtures/tair/testr_samtext_lv1/details/sa_828073_crop_1.json
 A tests/fixtures/tair/testr_samtext_lv1/details/summary.csv
 A tests/fixtures/tair/testr_samtext_lv1/run.log
 M tests/test_eval_mech.py
 A tests/test_eval_ocr.py
?? project/reviews/gate2_bptt_r1_out.md
?? project/reviews/gate2_bptt_r1_prompt.md
?? project/reviews/gate2_diag_r1_out.md
?? project/reviews/gate2_diag_r1_prompt.md
?? project/reviews/gate2_frozen_r1_out.md
?? project/reviews/gate2_frozen_r1_prompt.md
/mnt/sde/hyunbin/LoopedVOSR/VOSR
334:> **Superseded for the two loop rows (see 11.13).** A gradient bug meant the feedback layer was trained only on 2-pass steps in both looped runs. The control and released-student rows stand. The loop rows and the three loop bullets below are kept as a record of what was measured, not as evidence about looping.
365:> **Partly superseded (see 11.13).** The layer sizes below were measured on runs where the feedback layer was updated on about a quarter of the steps only. The scale mismatch (state RMS 13 against 0.33) stands. The reading of the growth as optimizer noise and the 'neutral' label do not.
386:### 11.13 Gradient bug in the looped try-runs, and its fix (found 2026-12-11 22:37 KST)
427:### 11.16 External design review (Astra) and what it changes (2026-12-12)

exec
/bin/bash -lc "sed -n '386,490p' project/plan.md && for f in project/reviews/gate2_feedback_r1_out.md project/reviews/gate2_feedback_r2_out.md project/reviews/gate2_feedback_r3_out.md; do echo \"FILE "'$f"; sed -n '"'1,260p' \""'$f"; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
FILE project/reviews/gate2_feedback_r1_out.md
OpenAI Codex v0.175.0
--------
workdir: /mnt/sde/hyunbin/LoopedVOSR
model: gpt-5.6-sol
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 01a26544-63c4-7d71-b908-b7965a43c2ef
--------
user
You are the independent, adversarial code reviewer for the "Looped VOSR" experiment. You reviewed and passed the training side (round 2) and the evaluation side (round 4) earlier today. Since then the author (a different model family) added one feature across both sides: selectable loop feedback. Review that feature and check it did not break what you passed. Be skeptical and concrete; verify everything against the code on disk.

Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (upstream = HEAD 516f292; nothing is committed, so `git diff HEAD` plus the new files is the whole project diff). Files touched by this feature: `models/lightningdit.py`, `train_vosr_distill.py`, `configs/looped/*.yml` (new: `A_loop_hq.yml`, `A_loop_rms_lr3.yml`), `tests/test_looped.py`, `looped_eval/pipeline.py`, `eval_looped.py`, `stage0/assert_equivalence.py`, `tests/test_eval_core.py`. Your earlier reports are in /mnt/sde/hyunbin/LoopedVOSR/reviews/ (`gate2_train_r{1,2}_out.md`, `gate2_eval_r{1,2,3,4}_out.md`). Specification: /mnt/sde/hyunbin/LoopedVOSR/plan.md sections 5.1, 5.2 and 11 (11.12 describes this feature and why it exists).

## The feature
`LightningDiT(..., loop_fuse=True, loop_feedback='hidden'|'hq'|'both')`; `loop_fuse=True` still means "looping enabled".
- `hidden` (default): unchanged behaviour. Pass k > 1 input = x0 + loop_fuse(state(h_{k-1})), where `state` is identity or per-token RMS normalisation (`loop_state_norm`).
- `hq`: no `loop_fuse` module. After each non-final pass the head is run (no grad, detached inputs) to get u_{k-1}; the clean-latent estimate z_hat = z_t - t * u_{k-1} is formed per sample (z_t = the noisy-latent half of the model input, i.e. the last `out_channels` channels of `cat([lq, z_t], dim=1)`), and pass k input = x0 + loop_embed(z_hat). `loop_embed` is a zero-initialised patch embedding (latent channels -> hidden size, same patch size as `x_embedder`). The use of t rather than (t - r) is deliberate: the fed-back tensor is always a clean-latent estimate; for the one-step case (t=1, r=0) it equals the plan's formula.
- `both`: the two terms added.
- Only the last pass carries gradient; an enclosing no_grad is respected; `n_loops > 1` raises unless a feedback module exists; with zero-initialised feedback every mode equals the un-looped model for any `n_loops`; the default path computes no extra head.
- Training script: `loop_feedback` config key (default `hidden`, recorded in args.json); `strict_init` expects exactly the mode's feedback keys as missing; `loop_fuse_lr_mult` now applies to all `loop_fuse.*` and `loop_embed.*` parameters; DDP `find_unused_parameters=True` for every looped run.
- Evaluation loader: the mode is inferred from which of `loop_fuse.*` / `loop_embed.*` are in the weights, cross-checked against args.json (`loop`, `loop_feedback`), loading stays strict, `model.is_looped` replaces the old has-loop_fuse guards, and `stage0/assert_equivalence.py` takes `--loop_feedback`.

## What to hunt for
1. Correctness of `hq`/`both`: is z_t the right slice of the input for every caller (training losses in vosr.py for sets A, B, C; `sample_onestep` with n_steps > 1; the evaluation pipeline; `forward` and `forward_flexible`)? Is t broadcast per sample correctly, with the right dtype under bf16 autocast? Is the head for non-final passes really gradient-free, and can gradient leak into earlier passes through z_hat, x0, c or the detached inputs? Does the last pass keep every gradient path it should have (x_embedder, time embedders, DINOv2 projection, loop_embed, loop_fuse)? Any shape, channel-count or patch-size assumption that breaks for `forward_flexible` at non-default resolution?
2. Zero-init equivalence in every mode; anything that makes the default `hidden` path differ from what you passed (state-dict keys and order, outputs, gradients, RNG consumption, number of head evaluations).
3. Interaction with the `@torch.compile` decorators: the head is now called on non-final passes. Reason about recompilation and say what you expect; it could not be run on a GPU.
4. Training script: `strict_init` per mode, the optimizer parameter groups (default multiplier 1.0 must still build the same single group so earlier checkpoints resume), EMA and checkpoint contents, DDP unused parameters on n_loops == 1 steps for the new module, args.json contents.
5. Evaluation loader: any way a checkpoint of one mode is built as another mode or as an un-looped model, any way feedback weights are silently dropped or left at zero, any disagreement between args.json and weights that is not caught, strictness, `n_loops > 1` guards, diagnostics, and whether the manifest/resume logic you passed is affected.
6. Configs: do `A_loop_hq.yml` and `A_loop_rms_lr3.yml` implement exactly their arm and differ from `A_loop.yml` / `A_loop_rms.yml` only in the intended keys and output directory?
7. Tests that pass vacuously, in particular the claims "the fed-back tensor equals z_t - t*u_prev" and "gradient reaches loop_embed only through the last pass".

## How to report
Quote file:line. No style, naming or refactoring remarks. For each finding: id (FB-01, ...), severity (BLOCKER = wrong numbers or a broken arm; MAJOR = likely to mislead or fail in a real run; MINOR = worth fixing, does not change conclusions), evidence, a concrete failure scenario, and the smallest fix. Most severe first. Under "Verified correct", one line each for the important things you checked and found right. Under "Regressions against previously passed behaviour" say "none" or list them.

Finish with a final line that begins with the token `G2F-R1-VERDICT-Z5C8:` followed by a space and exactly one word, PASS or FINDINGS.

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll audit the feature against the cited specification and earlier gate reports, then run focused tests and inspect the surrounding training/evaluation call paths. I’ll keep the review read-only and report only concrete behavioral findings with file:line evidence.
exec
/bin/bash -lc "pwd && git status --short && git rev-parse HEAD && git diff --stat HEAD && git diff --name-status HEAD && rg --files . | sed -n '1,240p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
/mnt/sde/hyunbin/LoopedVOSR/VOSR
 A configs/looped/A_c1.yml
 A configs/looped/A_loop.yml
 A configs/looped/A_loop_hq.yml
 A configs/looped/A_loop_rms.yml
 A configs/looped/A_loop_rms_lr3.yml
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
516f292b99cf23c76fdc33351e86dc4f97711fe8
 configs/looped/A_c1.yml                 | 117 +++++
 configs/looped/A_loop.yml               | 117 +++++
 configs/looped/A_loop_hq.yml            | 118 +++++
 configs/looped/A_loop_rms.yml           | 118 +++++
 configs/looped/A_loop_rms_lr3.yml       | 119 +++++
 configs/looped/B_c1.yml                 | 117 +++++
 configs/looped/B_loop.yml               | 117 +++++
 configs/looped/C_c1.yml                 | 117 +++++
 configs/looped/C_loop.yml               | 117 +++++
 configs/looped/satext_train_dataset.txt |   1 +
 eval_looped.py                          | 271 +++++++++++
 looped_eval/__init__.py                 |   1 +
 looped_eval/data.py                     |  49 ++
 looped_eval/metrics.py                  |  69 +++
 looped_eval/noise.py                    |  21 +
 looped_eval/pipeline.py                 | 276 ++++++++++++
 looped_eval/summarize.py                |  26 ++
 models/lightningdit.py                  | 120 +++--
 stage0/assert_equivalence.py            |  90 ++++
 stage0/block_probe.py                   |  75 ++++
 stage0/common.py                        |  99 ++++
 stage0/crosscheck_upstream.py           |  76 ++++
 stage0/repeat_skip.py                   |  74 +++
 stage0/repro_variants.py                |  65 +++
 stage0/teacher_gap.py                   | 103 +++++
 tests/gpu_zero_fuse_equiv.py            |  52 +++
 tests/test_eval_core.py                 | 531 ++++++++++++++++++++++
 tests/test_looped.py                    | 769 ++++++++++++++++++++++++++++++++
 tools/make_satext_list.py               |  22 +
 train_vosr_distill.py                   | 178 +++++++-
 vosr.py                                 |  59 ++-
 31 files changed, 4031 insertions(+), 53 deletions(-)
A	configs/looped/A_c1.yml
A	configs/looped/A_loop.yml
A	configs/looped/A_loop_hq.yml
A	configs/looped/A_loop_rms.yml
A	configs/looped/A_loop_rms_lr3.yml
A	configs/looped/B_c1.yml
A	configs/looped/B_loop.yml
A	configs/looped/C_c1.yml
A	configs/looped/C_loop.yml
A	configs/looped/satext_train_dataset.txt
A	eval_looped.py
A	looped_eval/__init__.py
A	looped_eval/data.py
A	looped_eval/metrics.py
A	looped_eval/noise.py
A	looped_eval/pipeline.py
A	looped_eval/summarize.py
M	models/lightningdit.py
A	stage0/assert_equivalence.py
A	stage0/block_probe.py
A	stage0/common.py
A	stage0/crosscheck_upstream.py
A	stage0/repeat_skip.py
A	stage0/repro_variants.py
A	stage0/teacher_gap.py
A	tests/gpu_zero_fuse_equiv.py
A	tests/test_eval_core.py
A	tests/test_looped.py
A	tools/make_satext_list.py
M	train_vosr_distill.py
M	vosr.py
./assets/overview.jpg
./assets/vis_comp.jpg
./assets/logo.png
./assets/vosr_comparison_figure.png
./assets/montage_13x10_256px.jpg
./vosr.py
./configs/train_txt/train_dataset_tar.txt
./configs/train_txt/train_dataset_txt.txt
./configs/train_yml/one_step/VOSR_0.5B.yml
./configs/train_yml/one_step/VOSR_1.4B.yml
./configs/train_yml/multi_step/VOSR_0.5B.yml
./configs/train_yml/multi_step/VOSR_1.4B.yml
./configs/looped/satext_train_dataset.txt
./configs/looped/C_c1.yml
./configs/looped/A_loop_hq.yml
./configs/looped/A_loop_rms_lr3.yml
./configs/looped/A_loop_rms.yml
./configs/looped/C_loop.yml
./configs/looped/A_c1.yml
./configs/looped/A_loop.yml
./configs/looped/B_c1.yml
./configs/looped/B_loop.yml
./looped_eval/metrics.py
./looped_eval/data.py
./looped_eval/__init__.py
./looped_eval/pipeline.py
./looped_eval/noise.py
./looped_eval/summarize.py
./dataloaders/realsr_dataset.py
./requirements.txt
./dataloaders/params_realsr.yml
./models/qwenimage_vae2d.py
./models/swiglu_ffn.py
./models/rmsnorm.py
./models/pos_embed.py
./models/light_decoder.py
./dataloaders/realesrgan_gpu.py
./models/__init__.py
./models/lightningdit.py
./train_vosr.py
./LICENSE
./train_vosr_distill.py
./inference_vosr.py
./tiled_vae.py
./eval_looped.py
./inference_vosr_onestep.py
./stage0/repeat_skip.py
./stage0/teacher_gap.py
./stage0/assert_equivalence.py
./README.md
./stage0/block_probe.py
./stage0/common.py
./stage0/repro_variants.py
./stage0/crosscheck_upstream.py
./tools/make_satext_list.py
./tests/gpu_zero_fuse_equiv.py
./tests/test_looped.py
./tests/test_eval_core.py
./preset/datasets/inp_data/Nikon_024_LR4.png

exec
/bin/bash -lc "rg -n '"'^#{1,4} .*5'"\\.1|"'^#{1,4} .*5'"\\.2|"'^#{1,4} .*11|11'"\\.12|loop_feedback|feedback' /mnt/sde/hyunbin/LoopedVOSR/plan.md /mnt/sde/hyunbin/LoopedVOSR/reviews/*.md" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 41ms:
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate1_r1_out.md:147:   111	HQ-estimate feedback: decode the previous pass with the head, form `z_hat = z_t − (t − r)·u_prev` (the HQ latent estimate when t=1, r=0), and add it through a new zero-initialised patch embedding. It stays in latent space, so no VAE pass is needed.
/mnt/sde/hyunbin/LoopedVOSR/plan.md:76:### 5.1 Default loop
/mnt/sde/hyunbin/LoopedVOSR/plan.md:101:### 5.2 Variations
/mnt/sde/hyunbin/LoopedVOSR/plan.md:111:HQ-estimate feedback: decode the previous pass with the head, form `z_hat = z_t − (t − r)·u_prev` (the HQ latent estimate when t=1, r=0), and add it through a new zero-initialised patch embedding. It stays in latent space, so no VAE pass is needed.
/mnt/sde/hyunbin/LoopedVOSR/plan.md:203:## 11. Decisions and verification, 2026-12-11
/mnt/sde/hyunbin/LoopedVOSR/plan.md:207:### 11.1 User decisions
/mnt/sde/hyunbin/LoopedVOSR/plan.md:215:### 11.2 Section 9, checked against VOSR commit `516f292` (2026-09-08)
/mnt/sde/hyunbin/LoopedVOSR/plan.md:227:### 11.3 Corrections to section 5
/mnt/sde/hyunbin/LoopedVOSR/plan.md:235:### 11.4 Evaluation rules fixed before any run [mine]
/mnt/sde/hyunbin/LoopedVOSR/plan.md:245:### 11.5 Coordination with the lipforcing session (agreed 2026-12-11 18:30 KST)
/mnt/sde/hyunbin/LoopedVOSR/plan.md:255:### 11.6 Plan sanity review (Codex, round 1 of at most 2, 2026-12-11)
/mnt/sde/hyunbin/LoopedVOSR/plan.md:262:### 11.7 Stage 0 item 1: reproduction and locked evaluation settings (2026-12-11)
/mnt/sde/hyunbin/LoopedVOSR/plan.md:280:### 11.8 Memory and speed on 48 GB cards (measured 2026-12-11)
/mnt/sde/hyunbin/LoopedVOSR/plan.md:286:### 11.9 Code review log (Codex `gpt-5.6-sol`, xhigh)
/mnt/sde/hyunbin/LoopedVOSR/plan.md:312:### 11.10 Checkpoint retention (user ruling, 2026-12-11 20:55 KST)
/mnt/sde/hyunbin/LoopedVOSR/plan.md:318:### 11.11 Stage 0 results and the try-runs of 2026-12-11 (evening)
/mnt/sde/hyunbin/LoopedVOSR/plan.md:348:- **Plain feedback (plan 5.1 as written) hurts:** the hidden state fed back has RMS about 13 against 0.33 for the input tokens, so the zero-initialised layer grows fast (40% of the input's magnitude after 20 steps). Training loss spikes at steps 200–400, and extra passes are worse than one at steps 500 and 1000.
/mnt/sde/hyunbin/LoopedVOSR/plan.md:349:- **RMS-normalised feedback is neutral:** level with the control at every pass count and step. Two and four passes are identical to three decimals, so the loop settles after one extra pass. No gain yet.
/mnt/sde/hyunbin/LoopedVOSR/plan.md:361:### 11.12 Why the normalised loop is neutral, and what changes for the pilot (2026-12-11, 21:30 KST)
/mnt/sde/hyunbin/LoopedVOSR/plan.md:371:- The layer is the same size in both runs at step 1000: Adam's step size does not depend on the input scale. The plain loop's feedback is 13 times stronger only through its input.
/mnt/sde/hyunbin/LoopedVOSR/plan.md:373:- Extrapolated, the normalised loop reaches about 6% at step 5,000 and about 18% at 50,000. Tonight's two points were strong unstructured feedback (harmful) and weak feedback (no effect).
/mnt/sde/hyunbin/LoopedVOSR/plan.md:378:- Add `A_loop_rms_lr3`: the same with a 3× learning rate on the feedback layer. Not 10×, which would reach the plain loop's magnitude within 1,000 steps.
/mnt/sde/hyunbin/LoopedVOSR/plan.md:380:- At every 1000 steps record the feedback layer's size and the per-pass output change (`--diagnostics`). Extend a pair beyond 5,000 steps only if both are still rising.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_prompt.md:1:You are the independent, adversarial code reviewer for the "Looped VOSR" experiment. You reviewed and passed the training side (round 2) and the evaluation side (round 4) earlier today. Since then the author (a different model family) added one feature across both sides: selectable loop feedback. Review that feature and check it did not break what you passed. Be skeptical and concrete; verify everything against the code on disk.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_prompt.md:3:Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (upstream = HEAD 516f292; nothing is committed, so `git diff HEAD` plus the new files is the whole project diff). Files touched by this feature: `models/lightningdit.py`, `train_vosr_distill.py`, `configs/looped/*.yml` (new: `A_loop_hq.yml`, `A_loop_rms_lr3.yml`), `tests/test_looped.py`, `looped_eval/pipeline.py`, `eval_looped.py`, `stage0/assert_equivalence.py`, `tests/test_eval_core.py`. Your earlier reports are in /mnt/sde/hyunbin/LoopedVOSR/reviews/ (`gate2_train_r{1,2}_out.md`, `gate2_eval_r{1,2,3,4}_out.md`). Specification: /mnt/sde/hyunbin/LoopedVOSR/plan.md sections 5.1, 5.2 and 11 (11.12 describes this feature and why it exists).
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_prompt.md:6:`LightningDiT(..., loop_fuse=True, loop_feedback='hidden'|'hq'|'both')`; `loop_fuse=True` still means "looping enabled".
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_prompt.md:10:- Only the last pass carries gradient; an enclosing no_grad is respected; `n_loops > 1` raises unless a feedback module exists; with zero-initialised feedback every mode equals the un-looped model for any `n_loops`; the default path computes no extra head.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_prompt.md:11:- Training script: `loop_feedback` config key (default `hidden`, recorded in args.json); `strict_init` expects exactly the mode's feedback keys as missing; `loop_fuse_lr_mult` now applies to all `loop_fuse.*` and `loop_embed.*` parameters; DDP `find_unused_parameters=True` for every looped run.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_prompt.md:12:- Evaluation loader: the mode is inferred from which of `loop_fuse.*` / `loop_embed.*` are in the weights, cross-checked against args.json (`loop`, `loop_feedback`), loading stays strict, `model.is_looped` replaces the old has-loop_fuse guards, and `stage0/assert_equivalence.py` takes `--loop_feedback`.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_prompt.md:19:5. Evaluation loader: any way a checkpoint of one mode is built as another mode or as an un-looped model, any way feedback weights are silently dropped or left at zero, any disagreement between args.json and weights that is not caught, strictness, `n_loops > 1` guards, diagnostics, and whether the manifest/resume logic you passed is affected.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md:358:   111	HQ-estimate feedback: decode the previous pass with the head, form `z_hat = z_t − (t − r)·u_prev` (the HQ latent estimate when t=1, r=0), and add it through a new zero-initialised patch embedding. It stays in latent space, so no VAE pass is needed.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md:1369:   148	    b.loop_feedback = 'hq'
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:13:You are the independent, adversarial code reviewer for the "Looped VOSR" experiment. You reviewed and passed the training side (round 2) and the evaluation side (round 4) earlier today. Since then the author (a different model family) added one feature across both sides: selectable loop feedback. Review that feature and check it did not break what you passed. Be skeptical and concrete; verify everything against the code on disk.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:15:Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (upstream = HEAD 516f292; nothing is committed, so `git diff HEAD` plus the new files is the whole project diff). Files touched by this feature: `models/lightningdit.py`, `train_vosr_distill.py`, `configs/looped/*.yml` (new: `A_loop_hq.yml`, `A_loop_rms_lr3.yml`), `tests/test_looped.py`, `looped_eval/pipeline.py`, `eval_looped.py`, `stage0/assert_equivalence.py`, `tests/test_eval_core.py`. Your earlier reports are in /mnt/sde/hyunbin/LoopedVOSR/reviews/ (`gate2_train_r{1,2}_out.md`, `gate2_eval_r{1,2,3,4}_out.md`). Specification: /mnt/sde/hyunbin/LoopedVOSR/plan.md sections 5.1, 5.2 and 11 (11.12 describes this feature and why it exists).
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:18:`LightningDiT(..., loop_fuse=True, loop_feedback='hidden'|'hq'|'both')`; `loop_fuse=True` still means "looping enabled".
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:22:- Only the last pass carries gradient; an enclosing no_grad is respected; `n_loops > 1` raises unless a feedback module exists; with zero-initialised feedback every mode equals the un-looped model for any `n_loops`; the default path computes no extra head.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:23:- Training script: `loop_feedback` config key (default `hidden`, recorded in args.json); `strict_init` expects exactly the mode's feedback keys as missing; `loop_fuse_lr_mult` now applies to all `loop_fuse.*` and `loop_embed.*` parameters; DDP `find_unused_parameters=True` for every looped run.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:24:- Evaluation loader: the mode is inferred from which of `loop_fuse.*` / `loop_embed.*` are in the weights, cross-checked against args.json (`loop`, `loop_feedback`), loading stays strict, `model.is_looped` replaces the old has-loop_fuse guards, and `stage0/assert_equivalence.py` takes `--loop_feedback`.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:31:5. Evaluation loader: any way a checkpoint of one mode is built as another mode or as an un-looped model, any way feedback weights are silently dropped or left at zero, any disagreement between args.json and weights that is not caught, strictness, `n_loops > 1` guards, diagnostics, and whether the manifest/resume logic you passed is affected.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r1_out.md:356:   111	HQ-estimate feedback: decode the previous pass with the head, form `z_hat = z_t − (t − r)·u_prev` (the HQ latent estimate when t=1, r=0), and add it through a new zero-initialised patch embedding. It stays in latent space, so no VAE pass is needed.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:203:   111	HQ-estimate feedback: decode the previous pass with the head, form `z_hat = z_t − (t − r)·u_prev` (the HQ latent estimate when t=1, r=0), and add it through a new zero-initialised patch embedding. It stays in latent space, so no VAE pass is needed.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:1668:   148	    b.loop_feedback = 'hq'
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:4499:# Looped VOSR pilot, run A_loop_rms: fine-tune VOSR_0.5B_os, loss set A, looped (n_loops ~ U{1..4} per step), fed-back state RMS-normalised (plan 5.2).
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md:1590:+    b.loop_feedback = 'hq'
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md:2807:   148	    b.loop_feedback = 'hq'
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r4_out.md:1591:+    b.loop_feedback = 'hq'
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r4_out.md:2094:   111	HQ-estimate feedback: decode the previous pass with the head, form `z_hat = z_t − (t − r)·u_prev` (the HQ latent estimate when t=1, r=0), and add it through a new zero-initialised patch embedding. It stays in latent space, so no VAE pass is needed.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_out.md:736:### 5.1 Default loop
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_out.md:761:### 5.2 Variations
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_out.md:771:HQ-estimate feedback: decode the previous pass with the head, form `z_hat = z_t − (t − r)·u_prev` (the HQ latent estimate when t=1, r=0), and add it through a new zero-initialised patch embedding. It stays in latent space, so no VAE pass is needed.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_out.md:806:## 11. Decisions and verification, 2026-12-11
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_out.md:810:### 11.1 User decisions
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_out.md:818:### 11.2 Section 9, checked against VOSR commit `516f292` (2026-09-08)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_out.md:830:### 11.3 Corrections to section 5
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_out.md:838:### 11.4 Evaluation rules fixed before any run [mine]
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_out.md:848:### 11.5 Coordination with the lipforcing session (agreed 2026-12-11 18:30 KST)
FILE project/reviews/gate2_feedback_r2_out.md
OpenAI Codex v0.175.0
--------
workdir: /mnt/sde/hyunbin/LoopedVOSR
model: gpt-5.6-sol
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 01a26559-d2f1-7c40-b17f-104312b9d120
--------
user
You are the independent, adversarial code reviewer for the "Looped VOSR" experiment, feedback-feature review, round 2 (confirmation of the fix for your round-1 blocker). Verify against the code on disk; do not take the author's word for anything.

Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (upstream = HEAD 516f292; nothing committed). Your round-1 report: /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md (final answer near the end). It had one finding, FB-01 (BLOCKER): under bf16 autocast the eager feedback modules (`loop_fuse`, `loop_embed`) receive no gradient when n_loops >= 3, because autocast caches the cast of their weights on first use under no_grad in a non-final pass and the final pass reuses the cached, graph-less cast. The project lead reproduced it independently (eager mode: also block weights for n_loops >= 2; with torch.compile on: only the feedback modules).

Author's response:
- Fix at the model level, in `LightningDiT._loop_blocks_and_head` (`models/lightningdit.py`): immediately before the final pass of a multi-pass call, when gradients were enabled at entry and autocast is active (CUDA or CPU), call `torch.clear_autocast_cache()`, so the final pass re-casts every weight it touches with a graph. The default path (n_loops == 1, or no grad, or no autocast) is untouched.
- The author chose this over your suggested trainer-level `AutocastKwargs(cache_enabled=False)` because a caller-level setting leaves other callers exposed and changes the default path, and over a nested cache-disabled autocast around the non-final passes because the final pass could still reuse a graph-less entry left by an earlier no-grad use of the model in the same context.
- Claimed call-sequence analysis inside one autocast context: set A (one call: non-final passes create graph-less entries, cleared, final pass re-casts); set B in vosr.py order (teacher weights do not require grad so are never cached; `v_current` as set A; `u_current` reuses graph-bearing entries harmlessly in its non-final passes, then clears and re-casts; rollouts are no-grad and come after every grad call); set C (B, then the A call, same pattern); hq mode (non-final head calls precede the clear).
- Audit: one upstream instance of the same pattern that this project does not use (the self-distill branch of `_teacher_target` when `model_tea` is None runs the student under no_grad before the grad calls); left as upstream.
- Tests added in `tests/test_looped.py` (72 pass): gradients present under bf16 autocast for hidden (none and rms), hq, both at n_loops 2/3/4 for every feedback parameter, block weights, embedders and head (dynamo disabled); the same with torch.compile on via the CPU inductor backend in a subprocess; bf16-vs-fp32 gradient direction (cosine > 0.98) at n_loops 3 and 4; each loss set (A, B, C) through the real vosr.py functions inside one autocast context at n_loops 3 and 4. A negative control with the cache clear stubbed out makes the eager tests fail.
- New GPU scripts, written but not run (no GPU available): `tests/gpu_feedback_grad_check.py` and an extended `tests/gpu_zero_fuse_equiv.py`.

Your tasks:
1. FB-01: is the fix present, correct and complete? Quote file:line. Mark RESOLVED, PARTIAL or NOT RESOLVED. Probe it yourself if you can (CPU bf16 autocast, eager and compiled). Check specifically:
   - every call sequence the training code can produce inside one autocast context (sets A, B, C; n_loops 1 to 4; all three feedback modes; gradient accumulation; the order of calls in vosr.py), including whether a graph-less cached cast created AFTER the clear but before the final pass's use of a module can exist (e.g. modules used between the clear and the final pass, or the non-final head in hq mode);
   - whether clearing the cache can break the backward of an EARLIER call in the same context whose graph references cached casts, or change any numerical value;
   - whether any parametrised module of the student other than the ones tested can still lose its gradient (walk the forward path: embedders, time blocks, DINOv2 projection, blocks, head, feedback modules), in eager and in compiled mode;
   - whether the condition (grad enabled at entry, autocast active, k > 0) can be false in a real training call that needs the clear.
2. Regressions from this fix: default-path bit-identity, zero-init equivalence, RNG consumption, memory or recompilation concerns that could fail a real run.
3. Are the new tests meaningful (would they fail without the fix; do they run under the production precision), and is anything about the two GPU scripts wrong on reading (they could not be run)?
4. New BLOCKER/MAJOR issues only. No new minors or style points.

Format: FB-01 status with evidence; "Regressions"; "Tests"; "New issues" (say "none" where there are none). Finish with a final line that begins with the token `G2F-R2-VERDICT-W7J4:` followed by a space and exactly one word, PASS or FINDINGS. PASS means FB-01 is RESOLVED and there are no new BLOCKER/MAJOR issues.

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll independently inspect the round-1 evidence, the uncommitted diff, training call order, and test scripts, then run focused CPU bf16 probes in eager and compiled modes where the environment permits.
exec
/bin/bash -lc "pwd && git status --short && git rev-parse HEAD && git diff -- models/lightningdit.py tests/test_looped.py tests/gpu_feedback_grad_check.py tests/gpu_zero_fuse_equiv.py && sed -n '1,260p' /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
/mnt/sde/hyunbin/LoopedVOSR/VOSR
 A configs/looped/A_c1.yml
 A configs/looped/A_loop.yml
 A configs/looped/A_loop_hq.yml
 A configs/looped/A_loop_rms.yml
 A configs/looped/A_loop_rms_lr3.yml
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
 A tests/gpu_feedback_grad_check.py
 A tests/gpu_zero_fuse_equiv.py
 A tests/test_eval_core.py
 A tests/test_looped.py
 A tools/make_satext_list.py
 M train_vosr_distill.py
 M vosr.py
516f292b99cf23c76fdc33351e86dc4f97711fe8
diff --git a/models/lightningdit.py b/models/lightningdit.py
index 9fc2020..9a01bd2 100644
--- a/models/lightningdit.py
+++ b/models/lightningdit.py
@@ -328,6 +328,14 @@ class FinalLayer(nn.Module):
         return x
 
 
+def _detach(z):
+    return z.detach() if torch.is_tensor(z) else z
+
+
+def _autocast_active():
+    return torch.is_autocast_enabled('cuda') or torch.is_autocast_enabled('cpu')
+
+
 class LightningDiT(nn.Module):
     """
     Diffusion model with a Transformer backbone.
@@ -353,6 +361,9 @@ class LightningDiT(nn.Module):
         encdim_ratio=2, 
         num_fused_layers=1,
         auxiliary_time_cond=False,
+        loop_fuse=False,
+        loop_state_norm='none',
+        loop_feedback='hidden',
     ):
         super().__init__()
         self.learn_sigma = learn_sigma
@@ -422,7 +433,28 @@ class LightningDiT(nn.Module):
         else:
             self.r_embedder = None
 
+        # Looping: zero-initialised Linear(D, D) that feeds the previous pass's final hidden
+        # state back into the anchor tokens. Absent by default (exactly upstream).
+        # loop_feedback (only with loop_fuse=True, which enables looping): 'hidden' feeds the last hidden
+        # state through loop_fuse; 'hq' feeds the previous pass's clean-latent estimate through loop_embed
+        # (a patch embedding of the latent); 'both' adds the two. All feedback modules are zero-initialised.
+        assert loop_feedback in ('hidden', 'hq', 'both'), loop_feedback
+        assert loop_fuse or loop_feedback == 'hidden', "loop_feedback other than 'hidden' requires loop_fuse=True"
+        self.loop_feedback = loop_feedback
+        self.loop_fuse = nn.Linear(hidden_size, hidden_size) if loop_fuse and loop_feedback != 'hq' else None
+        self.loop_embed = (PatchEmbed(input_size, patch_size, out_channels, hidden_size, bias=True, strict_img_size=False)
+                           if loop_fuse and loop_feedback != 'hidden' else None)
+        # 'rms': fed-back state is RMS-normalised per token (no parameters) before loop_fuse.
+        assert loop_state_norm in ('none', 'rms'), loop_state_norm
+        self.loop_state_norm = loop_state_norm
+
         self.initialize_weights()
+        if self.loop_fuse is not None:
+            nn.init.zeros_(self.loop_fuse.weight)
+            nn.init.zeros_(self.loop_fuse.bias)
+        if self.loop_embed is not None:
+            nn.init.zeros_(self.loop_embed.proj.weight)
+            nn.init.zeros_(self.loop_embed.proj.bias)
 
     def initialize_weights(self):
         # Initialize transformer layers:
@@ -487,7 +519,7 @@ class LightningDiT(nn.Module):
             block.attn.fused_attn = False
             block.cross_attn.fused_attn = False
 
-    def forward(self, x, t, r=None, z=None):
+    def forward(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
         """
         Forward pass of LightningDiT.
         x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
@@ -495,7 +527,7 @@ class LightningDiT(nn.Module):
         r: (N,) tensor of auxiliary timesteps (shortcut endpoint)
         """
 
-        use_checkpoint = self.use_checkpoint
+        x_in = x
         x = self.x_embedder(x)
         t_raw = t                                                        # (N,) save raw timestep
         t = self.t_embedder(t)                                          # (N, D)
@@ -509,16 +541,73 @@ class LightningDiT(nn.Module):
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
+        return self._loop_blocks_and_head(x, c0, c, z, self.feat_rope, n_loops, return_passes, x_in, t_raw)
+
+    def _loop_state(self, h, eps=1e-6):
+        if self.loop_state_norm == 'rms':
+            hf = h.float()
+            return (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(h.dtype)
+        return h
+
+    def _feedback(self, h, u_prev, x_in, t_raw):
+        """Added to the anchor on pass k > 1, from pass k-1's hidden state h and head output u_prev."""
+        f = None
+        if self.loop_fuse is not None:
+            f = self.loop_fuse(self._loop_state(h))
+        if self.loop_embed is not None:
+            # Clean-latent estimate z_t - t * u_prev, z_t = noisy-latent half of the input cat([lq, z_t]).
+            # Deliberately t, not (t - r): it is always an estimate of the clean latent, also for calls with
+            # r > 0 or r = t; at the one-step point (t=1, r=0) it equals z_t - (t - r) * u.
+            z_t = x_in[:, -self.out_channels:]
+            z_hat = z_t - t_raw.reshape(-1, 1, 1, 1).to(z_t.dtype) * u_prev
+            e = self.loop_embed(z_hat)
+            f = e if f is None else f + e
+        return f
+
+    def _loop_blocks_and_head(self, x0, c0, c, z, feat_rope, n_loops=1, return_passes=False, x_in=None, t_raw=None):
+        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
+        anchor tokens x0 (pass k>1 input: x0 + feedback from pass k-1, see _feedback); head on the
+        last pass (and, without gradient, on earlier passes when the feedback or return_passes needs it).
+        Only the last pass carries gradient; an enclosing no_grad is respected."""
+        n_loops = int(n_loops)
+        if n_loops < 1:
+            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
+        if n_loops > 1 and self.loop_fuse is None and self.loop_embed is None:
+            raise ValueError("n_loops > 1 requires a model built with loop_fuse=True")
+        use_checkpoint = self.use_checkpoint
+        grad_enabled = torch.is_grad_enabled()
+        hidden, outputs = [], []
+        h = u_prev = None
+        for k in range(n_loops):
+            last = (k == n_loops - 1)
+            # Non-last passes see detached inputs: numerically identical, and they then hit the same
+            # torch.compile graphs as other no-grad calls (requires_grad is part of the guards).
+            xa, ca, za = (x0, c0, z) if last else (x0.detach(), c0.detach(), _detach(z))
+            if last and k > 0 and grad_enabled and _autocast_active():
+                # Autocast caches the low-precision cast of a weight at its first use inside the autocast
+                # context, also under no_grad. Casts made in the earlier (no-grad) passes carry no graph;
+                # reusing them here would cut those weights out of backward. Re-cast for the last pass.
+                torch.clear_autocast_cache()
+            with torch.set_grad_enabled(grad_enabled and last):
+                x = xa if h is None else xa + self._feedback(h, u_prev, x_in, t_raw)
+                for block in self.blocks:
+                    if use_checkpoint:
+                        x = checkpoint(block, x, ca, za, feat_rope, use_reentrant=True)
+                    else:
+                        x = block(x, ca, za, feat_rope)
+                h = x
+                if last:
+                    x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
+                    out = self.unpatchify(x)                  # (N, out_channels, H, W)
+                elif self.loop_embed is not None or return_passes:
+                    with torch.no_grad():
+                        u_prev = self.unpatchify(self.final_layer(h, c.detach())).detach()
+                if return_passes:
+                    hidden.append(h.detach())
+                    outputs.append(out.detach() if last else u_prev)
+        if return_passes:
+            return out, {"hidden": hidden, "outputs": outputs}
+        return out
     
     def _get_dynamic_rope(self, hw_seq_len, device, dtype):
         """
@@ -558,19 +647,18 @@ class LightningDiT(nn.Module):
 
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
 
+        x_in = x
         x = self.x_embedder(x)   # (N, T, D)
         t_raw = t   
         t = self.t_embedder(t)                                          # (N, D)
@@ -593,16 +681,7 @@ class LightningDiT(nn.Module):
         else:
FILE project/reviews/gate2_feedback_r3_out.md
OpenAI Codex v0.175.0
--------
workdir: /mnt/sde/hyunbin/LoopedVOSR
model: gpt-5.6-sol
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 01a26571-df2c-7e50-b9a3-f726b779e461
--------
user
You are the independent, adversarial code reviewer for the "Looped VOSR" experiment, feedback-feature review, round 3 (confirmation of the completed gradient fix). Verify against the code on disk; do not take the author's word for anything.

Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (upstream = HEAD 516f292; nothing committed). Your earlier reports: /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md and gate2_feedback_r2_out.md (final answers near the end). In round 2 you marked FB-01 PARTIAL: the pre-final cache clear fixed the feedback modules, but in loss set C the reconstruction call that follows set B's no-grad rollouts reused graph-less cached casts of the student's prefix modules (x_embedder, t_embedder, r_embedder, t_block, mlp_ca), losing that term's gradient to them for n_loops >= 2. You also said the set-C test did not isolate the term and the GPU check script would have missed it.

Author's response:
- New `LightningDiT._fresh_autocast_casts()`, called as the first statement of both `forward` and `forward_flexible`, before any prefix module. It calls `torch.clear_autocast_cache()` only when the model has a feedback module (`loop_fuse` or `loop_embed`), gradients are enabled and autocast is active; it applies at every n_loops including 1. The pre-final clear is kept. Claim: together they make every gradient call of a looped model self-contained.
- The un-looped control is deliberately left exactly as upstream (no clear ever). Argument: a model with no feedback module never runs a non-final pass and never clears; in sets A, B and C its first use inside the autocast context is a gradient call (the teacher is frozen, and autocast never caches leaves that do not require grad), so graph-bearing casts are cached first and every later call reuses them.
- Tests added in `tests/test_looped.py` (134 pass): (1) set C through the real `vosr.loss_set_c` with each term isolated (A, u, v) for hidden (none and rms), hq, both at n_loops 2/3/4, asserting non-zero gradients for every prefix module, block weights, the head and every feedback weight and bias (r_embedder exempt for the v term where r = t); (2) a self-contained-call test: gradients after a prior no-grad use of the model in the same autocast context equal the call-alone gradients bit-for-bit, for modes x n_loops 1..4 x three kinds of prior use; (3) the un-looped control over the set-C sequence gives losses and per-term gradients bit-identical to `git show HEAD:models/lightningdit.py`; (4) the set-C isolation check with torch.compile on (CPU inductor, subprocess). Negative controls: with the entry clear stubbed out, all set-C isolation tests and all self-contained tests with a prior use fail.
- `tests/gpu_feedback_grad_check.py` rewritten (not run; no GPU): real teacher, light decoder, LPIPS-VGG, the real loss functions for sets A, B, C in training order at n_loops 2/3/4 in each mode, bf16 autocast with compile on, each term isolated, asserting non-zero gradients for all prefix modules, a mid-stack block, the head and every feedback weight and bias.

Your tasks:
1. FB-01: now RESOLVED, PARTIAL or NOT RESOLVED? Quote file:line. Probe it yourself if you can (CPU bf16 eager and compiled; CUDA if available). Try to break the "self-contained gradient call" claim: any call order the training code can produce (sets A, B, C; n_loops 1 to 4; three feedback modes; gradient accumulation across micro-batches inside or across autocast contexts; DDP), any parametrised student module that can still be used with a graph-less cached cast in a gradient call, including modules used between the entry clear and the pre-final clear, and the last pass's use of prefix-derived tensors (x0, c, c0, DINOv2 tokens) that were computed before the pre-final clear.
2. The un-looped control: is the argument that it never needs the clear correct for every call order in this project (sets A, B, C as configured, with a teacher)? Is its behaviour still bit-identical to upstream?
3. Regressions: values, RNG, default-path identity, zero-init equivalence, memory or recompilation risks that could fail a real run (the looped model now clears the cache on every gradient call).
4. Tests and the rewritten GPU script: meaningful, and correct on reading?
5. New BLOCKER/MAJOR issues only. No new minors or style points.

Format: FB-01 status with evidence; "Control"; "Regressions"; "Tests"; "New issues" (say "none" where there are none). Finish with a final line that begins with the token `G2F-R3-VERDICT-D4M6:` followed by a space and exactly one word, PASS or FINDINGS. PASS means FB-01 is RESOLVED and there are no new BLOCKER/MAJOR issues.

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll verify the implementation, training call order, prior reports, and tests directly from disk, then run focused CPU bf16 probes in eager and compiled modes. No available skill fits this repository audit, so I’m proceeding with a direct adversarial review.
exec
/bin/bash -lc 'git status --short && git rev-parse HEAD && rg -n "FB-01|G2F-R2|PARTIAL|clear_autocast|fresh_autocast|forward_flexible|loss_set_[abc]" /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md models/lightningdit.py vosr.py tests/test_looped.py tests/gpu_feedback_grad_check.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
 A configs/looped/A_c1.yml
 A configs/looped/A_loop.yml
 A configs/looped/A_loop_hq.yml
 A configs/looped/A_loop_rms.yml
 A configs/looped/A_loop_rms_lr3.yml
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
 A tests/gpu_feedback_grad_check.py
 A tests/gpu_zero_fuse_equiv.py
 A tests/test_eval_core.py
 A tests/test_looped.py
 A tools/make_satext_list.py
 M train_vosr_distill.py
 M vosr.py
516f292b99cf23c76fdc33351e86dc4f97711fe8
tests/gpu_feedback_grad_check.py:1:"""GPU check for FB-01 (not collected by pytest; run first when GPUs return).
tests/gpu_feedback_grad_check.py:99:        loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, decode_fn, lpips_fn, n_loops=n_loops,
models/lightningdit.py:530:        self._fresh_autocast_casts()
models/lightningdit.py:547:    def _fresh_autocast_casts(self):
models/lightningdit.py:554:            torch.clear_autocast_cache()
models/lightningdit.py:578:        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
models/lightningdit.py:600:                torch.clear_autocast_cache()
models/lightningdit.py:660:    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
models/lightningdit.py:667:        assert H == W, "forward_flexible currently only supports square inputs"
models/lightningdit.py:671:        self._fresh_autocast_casts()
vosr.py:301:    def loss_set_c(self, model, lq, hq, z, model_tea, gt_pix, decode_fn, lpips_fn, n_loops=1, lambda_recon=0.5):
tests/test_looped.py:73:        f0 = m0.forward_flexible if flexible else m0.forward
tests/test_looped.py:74:        f1 = m1.forward_flexible if flexible else m1.forward
tests/test_looped.py:87:        f1 = m1.forward_flexible if flexible else m1.forward
tests/test_looped.py:100:        m0.forward_flexible(x, t, r, z, n_loops=2)
tests/test_looped.py:260:        loss, _, terms = vosr.loss_set_c(s, lq, hq, z, te, gt, decode_fn, lpips_fn, n_loops=n_loops, lambda_recon=0.5)
tests/test_looped.py:373:        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
tests/test_looped.py:374:        f = m_rms.forward_flexible if flexible else m_rms
tests/test_looped.py:575:        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
tests/test_looped.py:576:        f = m.forward_flexible if flexible else m
tests/test_looped.py:588:        f = m.forward_flexible if flexible else m
tests/test_looped.py:709:        assert torch.equal(m.forward_flexible(x, t, r, z), mu.forward_flexible(x, t, r, z))
tests/test_looped.py:741:def test_loss_set_b_with_hq_feedback_runs():
tests/test_looped.py:772:# ---------------- FB-01: bf16 autocast weight-cast cache vs. no-grad earlier passes ----------------
tests/test_looped.py:851:            loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, decode_fn, lpips_fn, n_loops=n_loops)
tests/test_looped.py:894:# ---------------- FB-01 round 2: every gradient call self-contained (entry clear) ----------------
tests/test_looped.py:903:    """Run set C through the real vosr.loss_set_c inside one bf16 autocast context; return the graph-
tests/test_looped.py:926:        loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=n_loops,
tests/test_looped.py:983:                    m.forward_flexible(x2, t2, r2, z2, n_loops=1)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:15:Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (upstream = HEAD 516f292; nothing committed). Your round-1 report: /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md (final answer near the end). It had one finding, FB-01 (BLOCKER): under bf16 autocast the eager feedback modules (`loop_fuse`, `loop_embed`) receive no gradient when n_loops >= 3, because autocast caches the cast of their weights on first use under no_grad in a non-final pass and the final pass reuses the cached, graph-less cast. The project lead reproduced it independently (eager mode: also block weights for n_loops >= 2; with torch.compile on: only the feedback modules).
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:18:- Fix at the model level, in `LightningDiT._loop_blocks_and_head` (`models/lightningdit.py`): immediately before the final pass of a multi-pass call, when gradients were enabled at entry and autocast is active (CUDA or CPU), call `torch.clear_autocast_cache()`, so the final pass re-casts every weight it touches with a graph. The default path (n_loops == 1, or no grad, or no autocast) is untouched.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:26:1. FB-01: is the fix present, correct and complete? Quote file:line. Mark RESOLVED, PARTIAL or NOT RESOLVED. Probe it yourself if you can (CPU bf16 autocast, eager and compiled). Check specifically:
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:35:Format: FB-01 status with evidence; "Regressions"; "Tests"; "New issues" (say "none" where there are none). Finish with a final line that begins with the token `G2F-R2-VERDICT-W7J4:` followed by a space and exactly one word, PASS or FINDINGS. PASS means FB-01 is RESOLVED and there are no new BLOCKER/MAJOR issues.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:191:+        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:213:+                torch.clear_autocast_cache()
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:241:-    def forward_flexible(self, x, t, r=None, z=None):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:242:+    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:251:         assert H == W, "forward_flexible currently only supports square inputs"
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:283:+"""GPU check for FB-01 (not collected by pytest; run first when GPUs return): the released VOSR_0.5B_os
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:339:+n_loops in {1,2,4,8}, through forward and forward_flexible, fp32 and bf16 autocast. Exits non-zero on failure.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:388:+                ref_flex = m0.forward_flexible(x, t, r, z).float()
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:391:+                    df = (m1.forward_flexible(x, t, r, z, n_loops=n).float() - ref_flex).abs().max().item()
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:392:+                    print(f'{mode} {dtype_name} n_loops={n}: max|diff| forward={d:.3e} forward_flexible={df:.3e} (|ref| max {ref.abs().max().item():.3f})')
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:394:+                                 for name, v in (('forward', d), ('forward_flexible', df)) if v != 0]
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:478:+        f0 = m0.forward_flexible if flexible else m0.forward
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:479:+        f1 = m1.forward_flexible if flexible else m1.forward
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:492:+        f1 = m1.forward_flexible if flexible else m1.forward
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:505:+        m0.forward_flexible(x, t, r, z, n_loops=2)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:665:+        loss, _, terms = vosr.loss_set_c(s, lq, hq, z, te, gt, decode_fn, lpips_fn, n_loops=n_loops, lambda_recon=0.5)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:778:+        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:779:+        f = m_rms.forward_flexible if flexible else m_rms
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:980:+        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:981:+        f = m.forward_flexible if flexible else m
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:993:+        f = m.forward_flexible if flexible else m
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:1114:+        assert torch.equal(m.forward_flexible(x, t, r, z), mu.forward_flexible(x, t, r, z))
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:1146:+def test_loss_set_b_with_hq_feedback_runs():
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:1177:+# ---------------- FB-01: bf16 autocast weight-cast cache vs. no-grad earlier passes ----------------
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:1256:+            loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, decode_fn, lpips_fn, n_loops=n_loops)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:1323:1. Correctness of `hq`/`both`: is z_t the right slice of the input for every caller (training losses in vosr.py for sets A, B, C; `sample_onestep` with n_steps > 1; the evaluation pipeline; `forward` and `forward_flexible`)? Is t broadcast per sample correctly, with the right dtype under bf16 autocast? Is the head for non-final passes really gradient-free, and can gradient leak into earlier passes through z_hat, x0, c or the detached inputs? Does the last pass keep every gradient path it should have (x_embedder, time embedders, DINOv2 projection, loop_embed, loop_fuse)? Any shape, channel-count or patch-size assumption that breaks for `forward_flexible` at non-default resolution?
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:1332:Quote file:line. No style, naming or refactoring remarks. For each finding: id (FB-01, ...), severity (BLOCKER = wrong numbers or a broken arm; MAJOR = likely to mislead or fail in a real run; MINOR = worth fixing, does not change conclusions), evidence, a concrete failure scenario, and the smallest fix. Most severe first. Under "Verified correct", one line each for the important things you checked and found right. Under "Regressions against previously passed behaviour" say "none" or list them.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:1613:### FB-01 — BLOCKER — bf16 autocast silently drops feedback gradients at depths 3–4
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:1652:FB-01 also invalidates the earlier hidden-training gradient conclusion: under production bf16, `loop_fuse` receives no gradient on depth-3/4 steps. No state-dict, output, RNG, head-count, evaluation, or manifest regression was found.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:1659:### FB-01 — BLOCKER — bf16 autocast silently drops feedback gradients at depths 3–4
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:1698:FB-01 also invalidates the earlier hidden-training gradient conclusion: under production bf16, `loop_fuse` receives no gradient on depth-3/4 steps. No state-dict, output, RNG, head-count, evaluation, or manifest regression was found.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:1939:   568	        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:1961:   590	                torch.clear_autocast_cache()
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:2021:   650	    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:2028:   657	        assert H == W, "forward_flexible currently only supports square inputs"
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:2402:   301	    def loss_set_c(self, model, lq, hq, z, model_tea, gt_pix, decode_fn, lpips_fn, n_loops=1, lambda_recon=0.5):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:2452:vosr.py:301:    def loss_set_c(self, model, lq, hq, z, model_tea, gt_pix, decode_fn, lpips_fn, n_loops=1, lambda_recon=0.5):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:2495:train_vosr_distill.py:927:                        loss, loss_backward, terms = vosr.loss_set_c(model, lq, hq, z, model_tea, hq_pix, decode_fn, lpips_loss_fn,
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:2913:   568	        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:2935:   590	                torch.clear_autocast_cache()
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:2995:   650	    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3002:   657	        assert H == W, "forward_flexible currently only supports square inputs"
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3108:   927	                        loss, loss_backward, terms = vosr.loss_set_c(model, lq, hq, z, model_tea, hq_pix, decode_fn, lpips_loss_fn,
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3333:   301	    def loss_set_c(self, model, lq, hq, z, model_tea, gt_pix, decode_fn, lpips_fn, n_loops=1, lambda_recon=0.5):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3350:/bin/bash -lc "rg -n \"autocast|clear_autocast|cosine|gradient|grad_check|loss_set|compile|dynamo|negative|cache\" tests/test_looped.py && nl -ba tests/test_looped.py | sed -n '560,895p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3358:260:        loss, _, terms = vosr.loss_set_c(s, lq, hq, z, te, gt, decode_fn, lpips_fn, n_loops=n_loops, lambda_recon=0.5)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3363:741:def test_loss_set_b_with_hq_feedback_runs():
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3364:772:# ---------------- FB-01: bf16 autocast weight-cast cache vs. no-grad earlier passes ----------------
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3373:851:            loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, decode_fn, lpips_fn, n_loops=n_loops)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3394:   575	        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3395:   576	        f = m.forward_flexible if flexible else m
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3407:   588	        f = m.forward_flexible if flexible else m
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3528:   709	        assert torch.equal(m.forward_flexible(x, t, r, z), mu.forward_flexible(x, t, r, z))
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3560:   741	def test_loss_set_b_with_hq_feedback_runs():
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3591:   772	# ---------------- FB-01: bf16 autocast weight-cast cache vs. no-grad earlier passes ----------------
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3670:   851	            loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, decode_fn, lpips_fn, n_loops=n_loops)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3713:/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 python -c \"import torch; print('torch', torch.__version__, 'cuda_available', torch.cuda.is_available(), 'bf16_cpu_autocast', hasattr(torch, 'clear_autocast_cache'))\" && PYTHONDONTWRITEBYTECODE=1 TORCHDYNAMO_DISABLE=1 PYTHONPATH=. pytest -q tests/test_looped.py -k 'autocast_bf16_all_gradients_present or autocast_gradients_match_fp32_direction or loss_sets_under_autocast_train_feedback' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3719:    import torch; print('torch', torch.__version__, 'cuda_available', torch.cuda.is_available(), 'bf16_cpu_autocast', hasattr(torch, 'clear_autocast_cache'))
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3781:/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 python -c \"import torch; print('torch', torch.__version__, 'cuda_available', torch.cuda.is_available(), 'clear_cache', hasattr(torch, 'clear_autocast_cache'))\" && PYTHONDONTWRITEBYTECODE=1 TORCHDYNAMO_DISABLE=1 PYTHONPATH=. pytest -q tests/test_looped.py -k 'autocast_bf16_all_gradients_present or autocast_gradients_match_fp32_direction or loss_sets_under_autocast_train_feedback' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:4438:   260	        loss, _, terms = vosr.loss_set_c(s, lq, hq, z, te, gt, decode_fn, lpips_fn, n_loops=n_loops, lambda_recon=0.5)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:4489:   772	# ---------------- FB-01: bf16 autocast weight-cast cache vs. no-grad earlier passes ----------------
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:4568:   851	            loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, decode_fn, lpips_fn, n_loops=n_loops)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5305:/bin/bash -lc "rg -n \"clear_autocast_cache|monkeypatch.*clear|stub|negative control\" tests models . -g '*.py'; git diff --unified=30 models/lightningdit.py | sed -n '200,360p'; git diff --no-index /dev/null tests/test_looped.py | tail -n 160" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5307:models/lightningdit.py:590:                torch.clear_autocast_cache()
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5312:./models/lightningdit.py:590:                torch.clear_autocast_cache()
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5389:+        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5411:+                torch.clear_autocast_cache()
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5471:-    def forward_flexible(self, x, t, r=None, z=None):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5472:+    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5485:+def test_loss_set_b_with_hq_feedback_runs():
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5516:+# ---------------- FB-01: bf16 autocast weight-cast cache vs. no-grad earlier passes ----------------
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5595:+            loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, decode_fn, lpips_fn, n_loops=n_loops)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5659:    87	        f1 = m1.forward_flexible if flexible else m1.forward
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5672:   100	        m0.forward_flexible(x, t, r, z, n_loops=2)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5743:     1	"""GPU check for FB-01 (not collected by pytest; run first when GPUs return): the released VOSR_0.5B_os
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5793:     3	n_loops in {1,2,4,8}, through forward and forward_flexible, fp32 and bf16 autocast. Exits non-zero on failure.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5842:    52	                ref_flex = m0.forward_flexible(x, t, r, z).float()
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5845:    55	                    df = (m1.forward_flexible(x, t, r, z, n_loops=n).float() - ref_flex).abs().max().item()
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5846:    56	                    print(f'{mode} {dtype_name} n_loops={n}: max|diff| forward={d:.3e} forward_flexible={df:.3e} (|ref| max {ref.abs().max().item():.3f})')
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5848:    58	                                 for name, v in (('forward', d), ('forward_flexible', df)) if v != 0]
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5966:orig=torch.clear_autocast_cache
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5967:torch.clear_autocast_cache=lambda:None
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5969:torch.clear_autocast_cache=orig
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:6007:## FB-01 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:6016:- Stubbing out `clear_autocast_cache()` made both feedback gradients disappear.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:6039:The smallest robust model-level correction is an additional cache clear at the beginning of every grad-enabled autocast `forward`/`forward_flexible`, before any prefix module, while retaining the pre-final clear for multi-pass calls.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:6068:None separate from the incomplete FB-01 fix.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:6070:G2F-R2-VERDICT-W7J4: FINDINGS
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:6073:## FB-01 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:6082:- Stubbing out `clear_autocast_cache()` made both feedback gradients disappear.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:6105:The smallest robust model-level correction is an additional cache clear at the beginning of every grad-enabled autocast `forward`/`forward_flexible`, before any prefix module, while retaining the pre-final clear for multi-pass calls.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:6134:None separate from the incomplete FB-01 fix.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:6136:G2F-R2-VERDICT-W7J4: FINDINGS
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:27:1. Correctness of `hq`/`both`: is z_t the right slice of the input for every caller (training losses in vosr.py for sets A, B, C; `sample_onestep` with n_steps > 1; the evaluation pipeline; `forward` and `forward_flexible`)? Is t broadcast per sample correctly, with the right dtype under bf16 autocast? Is the head for non-final passes really gradient-free, and can gradient leak into earlier passes through z_hat, x0, c or the detached inputs? Does the last pass keep every gradient path it should have (x_embedder, time embedders, DINOv2 projection, loop_embed, loop_fuse)? Any shape, channel-count or patch-size assumption that breaks for `forward_flexible` at non-default resolution?
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:36:Quote file:line. No style, naming or refactoring remarks. For each finding: id (FB-01, ...), severity (BLOCKER = wrong numbers or a broken arm; MAJOR = likely to mislead or fail in a real run; MINOR = worth fixing, does not change conclusions), evidence, a concrete failure scenario, and the smallest fix. Most severe first. Under "Verified correct", one line each for the important things you checked and found right. Under "Regressions against previously passed behaviour" say "none" or list them.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:341:   217	- [x] **Forward pass and function names:** as section 4 describes. `inference_vosr_onestep.py` replaces `model.forward` with `forward_flexible`, so the loop must live in one routine that both call.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:666:2933:### EV-01 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:669:2971:### EV-04 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:671:2991:### EV-06 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:675:3014:### EV-01 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:678:3052:### EV-04 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:680:3072:### EV-06 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:685:2106:### EV-01 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:688:2144:### EV-04 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:690:2164:### EV-06 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:694:2187:### EV-01 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:697:2225:### EV-04 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:699:2245:### EV-06 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:703:3420:### EV-01 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:705:3438:### EV-06 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:710:3469:### EV-01 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:712:3487:### EV-06 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:722:2912:### EV-01 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:724:2930:### EV-06 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:729:2961:### EV-01 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:731:2979:### EV-06 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:736:3031:### EV-01 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:739:3069:### EV-04 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:741:3089:### EV-06 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:745:3112:### EV-01 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:748:3150:### EV-04 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:750:3170:### EV-06 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:882:+        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:927:-    def forward_flexible(self, x, t, r=None, z=None):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:928:+    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:937:         assert H == W, "forward_flexible currently only supports square inputs"
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:1244:+                        loss, loss_backward, terms = vosr.loss_set_c(model, lq, hq, z, model_tea, hq_pix, decode_fn, lpips_loss_fn,
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:1389:+    def loss_set_c(self, model, lq, hq, z, model_tea, gt_pix, decode_fn, lpips_fn, n_loops=1, lambda_recon=0.5):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:2005:   564	        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:2082:   641	    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:2089:   648	        assert H == W, "forward_flexible currently only supports square inputs"
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:2447:   301	    def loss_set_c(self, model, lq, hq, z, model_tea, gt_pix, decode_fn, lpips_fn, n_loops=1, lambda_recon=0.5):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:3361:   927	                        loss, loss_backward, terms = vosr.loss_set_c(model, lq, hq, z, model_tea, hq_pix, decode_fn, lpips_loss_fn,
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:5012:   927	                        loss, loss_backward, terms = vosr.loss_set_c(model, lq, hq, z, model_tea, hq_pix, decode_fn, lpips_loss_fn,
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:5181:tests/test_looped.py:100:        m0.forward_flexible(x, t, r, z, n_loops=2)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:5204:tests/test_looped.py:260:        loss, _, terms = vosr.loss_set_c(s, lq, hq, z, te, gt, decode_fn, lpips_fn, n_loops=n_loops, lambda_recon=0.5)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:5660:   187	        self.model.forward = self.model.forward_flexible  # as the released script
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:6082:    62	    looped.forward = looped.forward_flexible
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:6188:    73	        f0 = m0.forward_flexible if flexible else m0.forward
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:6189:    74	        f1 = m1.forward_flexible if flexible else m1.forward
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:6202:    87	        f1 = m1.forward_flexible if flexible else m1.forward
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:6215:   100	        m0.forward_flexible(x, t, r, z, n_loops=2)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:6376:   260	        loss, _, terms = vosr.loss_set_c(s, lq, hq, z, te, gt, decode_fn, lpips_fn, n_loops=n_loops, lambda_recon=0.5)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:6489:   373	        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:6490:   374	        f = m_rms.forward_flexible if flexible else m_rms
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:6702:   575	        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:6703:   576	        f = m.forward_flexible if flexible else m
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:6715:   588	        f = m.forward_flexible if flexible else m
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:6836:   709	        assert torch.equal(m.forward_flexible(x, t, r, z), mu.forward_flexible(x, t, r, z))
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:6868:   741	def test_loss_set_b_with_hq_feedback_runs():
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:7006:   398	    plain.forward = plain.forward_flexible
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:7115:   507	    hq_model.forward = hq_model.forward_flexible
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:7120:   512	        plain.forward = plain.forward_flexible
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:7289:   575	        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:7290:   576	        f = m.forward_flexible if flexible else m
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:7302:   588	        f = m.forward_flexible if flexible else m
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:7511:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r4_out.md:2837:15:Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (upstream = HEAD 516f292, nothing committed on top). Scope (new files): `eval_looped.py`, `looped_eval/*.py`, `stage0/*.py`, `tests/test_eval_core.py`. Your earlier reports: /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md and gate2_eval_r2_out.md (final answers near the end of each file). In round 2 you marked EV-02, EV-03 and EV-05 RESOLVED and EV-01, EV-04, EV-06 PARTIAL.

exec
/bin/bash -lc 'for f in project/reviews/gate2_feedback_r1_out.md project/reviews/gate2_feedback_r2_out.md project/reviews/gate2_feedback_r3_out.md; do echo "FILE $f"; tail -n 100 "$f"; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 91ms:
FILE project/reviews/gate2_feedback_r1_out.md
models/lightningdit.py:102:@torch.compile
models/lightningdit.py:209:    # @torch.compile
models/lightningdit.py:293:    @torch.compile
models/lightningdit.py:323:    @torch.compile
models/lightningdit.py:582:            with torch.set_grad_enabled(grad_enabled and last):
models/lightningdit.py:583:                x = xa if h is None else xa + self._feedback(h, u_prev, x_in, t_raw)
models/lightningdit.py:591:                    x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
models/lightningdit.py:595:                        u_prev = self.unpatchify(self.final_layer(h, c.detach())).detach()

codex
## Findings

### FB-01 — BLOCKER — bf16 autocast silently drops feedback gradients at depths 3–4

Evidence: training runs inside `"with accelerator.autocast()"` at [train_vosr_distill.py:921](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:921), with bf16 configured at [A_loop_hq.yml:54](/mnt/sde/hyunbin/LoopedVOSR/VOSR/configs/looped/A_loop_hq.yml:54). Non-final passes disable gradients at [lightningdit.py:582](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:582) but invoke the eager feedback module at [lightningdit.py:583](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:583). For `n_loops >= 3`, pass 2 therefore first autocasts and caches `loop_fuse`/`loop_embed` weights under `no_grad`; the final pass reuses those non-differentiable cached casts.

A CPU bf16 probe with `torch.compile` enabled produced:

```text
blocks.0.attn.qkv.weight grad: True
final_layer.linear.weight grad: True
loop_embed.proj.weight grad: False
```

Thus compilation protects the decorated blocks/head by producing separate grad/no-grad graphs, but not the undecorated feedback modules. The same autocast weight-cache mechanism applies to CUDA. With uniform depths 1–4, feedback parameters receive gradients only on depth-2 steps—25% of steps—instead of every depth 2–4 step—75%. DDP’s unused-parameter setting at [train_vosr_distill.py:481](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:481) makes this silent.

The claimed regression test at [test_looped.py:611](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:611)-[test_looped.py:620](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:620) runs without autocast, so it does not substantiate the production-bf16 gradient claim.

Concrete failure scenario: `A_loop_hq`, `A_loop_rms`, or `A_loop_rms_lr3` samples `n_loops=3` or `4`; the loss changes backbone parameters, but contributes no gradient to `loop_embed` or `loop_fuse`. The HQ and LR-multiplier arms consequently train under a different effective schedule than specified.

Smallest fix: add `AutocastKwargs(cache_enabled=False)` to the Accelerator handlers for looped runs at [train_vosr_distill.py:481](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:481). A cache-disabled bf16 probe restored feedback gradients for hidden, HQ, and both at depth 4. Add an autocast regression test covering depths 3 and 4.

## Verified correct

- HQ feedback takes the last `out_channels`, broadcasts per-sample `t`, preserves the latent dtype, and computes exactly `z_t - t*u_prev` at [lightningdit.py:557](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:557)-[lightningdit.py:559](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:559).
- Sets A/B/C, RCGM rollouts, multi-step sampling, and evaluation consistently place the current noisy latent in the final input channels.
- Non-final hidden/head results are detached and enclosing `no_grad` is respected at [lightningdit.py:581](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:581)-[lightningdit.py:595](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:595); no earlier-pass graph leak was found.
- A non-default 12×12 flexible-resolution bf16 probe produced the correct shape and exact captured HQ feedback formula with unchanged RNG state.
- All feedback modules are zero-initialized at [lightningdit.py:448](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:448)-[lightningdit.py:453](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:453); all modes remain exactly equivalent at zero initialization.
- Hidden remains the constructor default, retains its prior state-dict layout/algorithm, and performs no non-final head evaluation unless diagnostics request pass outputs.
- Strict initialization expects exactly the selected mode’s keys; the default optimizer still forms one group, while the multiplier group includes both feedback prefixes.
- Args recording, EMA copying/updating, clean checkpoints, and looped DDP configuration include the selected feedback module.
- Evaluation infers mode from weight keys, cross-checks `loop` and `loop_feedback`, loads strictly, sets `is_looped`, and rejects multi-loop use of plain checkpoints.
- Weight and args hashes remain in evaluation manifests, so mode changes cannot alias previously completed units.
- `A_loop_hq.yml` and `A_loop_rms_lr3.yml` differ from their parent arms only in the requested mode/LR key, output directory, and descriptive comment.
- The formula test at [test_looped.py:595](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:595)-[test_looped.py:608](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:608) is meaningful and would catch the wrong latent slice, `t-r`, or wrong previous-pass output.
- Full CPU suites passed: 92 tests.
- `torch.compile`: expect separate cached graphs for grad and no-grad calls; HQ adds a no-grad head variant, while loop count alone should not keep recompiling after both variants exist. The CPU compiled probe behaved accordingly. No CUDA runtime was available for a GPU run.

## Regressions against previously passed behaviour

FB-01 also invalidates the earlier hidden-training gradient conclusion: under production bf16, `loop_fuse` receives no gradient on depth-3/4 steps. No state-dict, output, RNG, head-count, evaluation, or manifest regression was found.

G2F-R1-VERDICT-Z5C8: FINDINGS
tokens used
177,269
## Findings

### FB-01 — BLOCKER — bf16 autocast silently drops feedback gradients at depths 3–4

Evidence: training runs inside `"with accelerator.autocast()"` at [train_vosr_distill.py:921](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:921), with bf16 configured at [A_loop_hq.yml:54](/mnt/sde/hyunbin/LoopedVOSR/VOSR/configs/looped/A_loop_hq.yml:54). Non-final passes disable gradients at [lightningdit.py:582](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:582) but invoke the eager feedback module at [lightningdit.py:583](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:583). For `n_loops >= 3`, pass 2 therefore first autocasts and caches `loop_fuse`/`loop_embed` weights under `no_grad`; the final pass reuses those non-differentiable cached casts.

A CPU bf16 probe with `torch.compile` enabled produced:

```text
blocks.0.attn.qkv.weight grad: True
final_layer.linear.weight grad: True
loop_embed.proj.weight grad: False
```

Thus compilation protects the decorated blocks/head by producing separate grad/no-grad graphs, but not the undecorated feedback modules. The same autocast weight-cache mechanism applies to CUDA. With uniform depths 1–4, feedback parameters receive gradients only on depth-2 steps—25% of steps—instead of every depth 2–4 step—75%. DDP’s unused-parameter setting at [train_vosr_distill.py:481](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:481) makes this silent.

The claimed regression test at [test_looped.py:611](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:611)-[test_looped.py:620](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:620) runs without autocast, so it does not substantiate the production-bf16 gradient claim.

Concrete failure scenario: `A_loop_hq`, `A_loop_rms`, or `A_loop_rms_lr3` samples `n_loops=3` or `4`; the loss changes backbone parameters, but contributes no gradient to `loop_embed` or `loop_fuse`. The HQ and LR-multiplier arms consequently train under a different effective schedule than specified.

Smallest fix: add `AutocastKwargs(cache_enabled=False)` to the Accelerator handlers for looped runs at [train_vosr_distill.py:481](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:481). A cache-disabled bf16 probe restored feedback gradients for hidden, HQ, and both at depth 4. Add an autocast regression test covering depths 3 and 4.

## Verified correct

- HQ feedback takes the last `out_channels`, broadcasts per-sample `t`, preserves the latent dtype, and computes exactly `z_t - t*u_prev` at [lightningdit.py:557](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:557)-[lightningdit.py:559](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:559).
- Sets A/B/C, RCGM rollouts, multi-step sampling, and evaluation consistently place the current noisy latent in the final input channels.
- Non-final hidden/head results are detached and enclosing `no_grad` is respected at [lightningdit.py:581](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:581)-[lightningdit.py:595](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:595); no earlier-pass graph leak was found.
- A non-default 12×12 flexible-resolution bf16 probe produced the correct shape and exact captured HQ feedback formula with unchanged RNG state.
- All feedback modules are zero-initialized at [lightningdit.py:448](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:448)-[lightningdit.py:453](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:453); all modes remain exactly equivalent at zero initialization.
- Hidden remains the constructor default, retains its prior state-dict layout/algorithm, and performs no non-final head evaluation unless diagnostics request pass outputs.
- Strict initialization expects exactly the selected mode’s keys; the default optimizer still forms one group, while the multiplier group includes both feedback prefixes.
- Args recording, EMA copying/updating, clean checkpoints, and looped DDP configuration include the selected feedback module.
- Evaluation infers mode from weight keys, cross-checks `loop` and `loop_feedback`, loads strictly, sets `is_looped`, and rejects multi-loop use of plain checkpoints.
- Weight and args hashes remain in evaluation manifests, so mode changes cannot alias previously completed units.
- `A_loop_hq.yml` and `A_loop_rms_lr3.yml` differ from their parent arms only in the requested mode/LR key, output directory, and descriptive comment.
- The formula test at [test_looped.py:595](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:595)-[test_looped.py:608](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:608) is meaningful and would catch the wrong latent slice, `t-r`, or wrong previous-pass output.
- Full CPU suites passed: 92 tests.
- `torch.compile`: expect separate cached graphs for grad and no-grad calls; HQ adds a no-grad head variant, while loop count alone should not keep recompiling after both variants exist. The CPU compiled probe behaved accordingly. No CUDA runtime was available for a GPU run.

## Regressions against previously passed behaviour

FB-01 also invalidates the earlier hidden-training gradient conclusion: under production bf16, `loop_fuse` receives no gradient on depth-3/4 steps. No state-dict, output, RNG, head-count, evaluation, or manifest regression was found.

G2F-R1-VERDICT-Z5C8: FINDINGS
FILE project/reviews/gate2_feedback_r2_out.md
Thus set C silently omits the reconstruction-loss gradient for the input, time, auxiliary-time, conditioning-block and DINO projection weights. Aggregate gradients still exist from set B, masking the defect. This leaves the original BLOCKER only partially resolved.

The smallest robust model-level correction is an additional cache clear at the beginning of every grad-enabled autocast `forward`/`forward_flexible`, before any prefix module, while retaining the pre-final clear for multi-pass calls.

The existing condition is true for every production multi-pass gradient call: training enters autocast at [train_vosr_distill.py:921](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:921), accumulation does not disable gradients, and `k > 0` holds for depths 2–4. Its problem is placement, not a false condition. Depth 1 is safe in the current teacher-backed A/B/C ordering.

## Regressions

No numerical, RNG, or graph-lifetime regression was found:

- The `n_loops=1`, no-grad and non-autocast paths do not execute the clear.
- The upstream bit-identity test passed.
- With nonzero feedback, bf16 output was bit-identical with and without the clear, and RNG state was unchanged.
- HQ’s non-final head runs before the clear at [models/lightningdit.py:602](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:602)-[604](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:604), so its graph-less casts are removed before the final head.
- No Dynamo/Inductor recompilation concern was found; clearing the autocast cache does not clear compiled graphs.

Multiple live gradient calls can retain separate bf16 cast copies after each eviction—potentially roughly 1 GB per additional full 0.5B-model copy. Set C has three gradient calls, but its recorded 34.9 GB peak on 48 GB cards leaves substantial headroom. This should still be remeasured on the full GPU run, but it is not presently a separate major issue.

## Tests

The added tests are meaningful: the full eager suite passed `72/72`, the CPU inductor subprocess passed, and the negative control independently failed as expected.

The gap is [tests/test_looped.py:834](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:834)-[855](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:855): the set-C assertion checks aggregate gradients only for feedback, block and head weights. Set B supplies those gradients even when set A loses its prefix contribution. It neither isolates `loss_a` nor checks the prefix parameters.

The GPU scripts have no fatal reading error, but:

- [gpu_feedback_grad_check.py:35](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_feedback_grad_check.py:35)-[43](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_feedback_grad_check.py:43) tests single calls only, checks feedback weights but not biases, and omits the real A/B/C call ordering and most prefix modules. It would miss this defect.
- [gpu_zero_fuse_equiv.py:47](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_zero_fuse_equiv.py:47) runs wholly under `no_grad`, so it validly checks inference/zero-init equivalence but never exercises the new clear condition.

## New issues

None separate from the incomplete FB-01 fix.

G2F-R2-VERDICT-W7J4: FINDINGS
tokens used
108,201
## FB-01 — PARTIAL

The fix is present at [models/lightningdit.py:586](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:586)-[590](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:590). It correctly clears graph-less casts before the final pass.

Direct validation succeeded:

- CPU bf16 eager: all feedback modes and `n_loops=2/3/4` received feedback, block, embedder and head gradients.
- CPU bf16 compiled test passed.
- CUDA bf16 eager tiny-model probe passed for all modes and depths.
- Stubbing out `clear_autocast_cache()` made both feedback gradients disappear.
- Clearing the cache did not invalidate an earlier call’s graph: after a later call cleared the cache, backward through only the earlier output still produced every expected gradient.

However, the fix is incomplete for the real set-C call sequence. Student prefix modules execute before the clear at [models/lightningdit.py:530](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:530)-[542](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:542). Set C executes all of set B and its no-grad rollouts before set A at [vosr.py:304](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:304)-[305](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:305); those rollouts are at [vosr.py:217](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:217)-[237](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:237).

For `n_loops=2/3/4`, the rollouts leave graph-less cached casts for the next set-A call’s prefix. The later clear is too late. Backpropagating only the set-A term after the exact set-B sequence produced:

```text
x_embedder.proj.weight      False
t_embedder.mlp.0.weight     False
r_embedder.mlp.0.weight     False
t_block.1.weight            False
mlp_ca.fc1.weight           False
blocks.0.attn.qkv.weight    True
final_layer.linear.weight   True
loop_fuse.weight            True
loop_embed.proj.weight      True
```

This reproduced under CPU bf16 eager, CPU compiled, and CUDA bf16 eager. The affine `layer_norm` parameter survives because LayerNorm is not autocast-cast, but the DINO MLP projection does not.

Thus set C silently omits the reconstruction-loss gradient for the input, time, auxiliary-time, conditioning-block and DINO projection weights. Aggregate gradients still exist from set B, masking the defect. This leaves the original BLOCKER only partially resolved.

The smallest robust model-level correction is an additional cache clear at the beginning of every grad-enabled autocast `forward`/`forward_flexible`, before any prefix module, while retaining the pre-final clear for multi-pass calls.

The existing condition is true for every production multi-pass gradient call: training enters autocast at [train_vosr_distill.py:921](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:921), accumulation does not disable gradients, and `k > 0` holds for depths 2–4. Its problem is placement, not a false condition. Depth 1 is safe in the current teacher-backed A/B/C ordering.

## Regressions

No numerical, RNG, or graph-lifetime regression was found:

- The `n_loops=1`, no-grad and non-autocast paths do not execute the clear.
- The upstream bit-identity test passed.
- With nonzero feedback, bf16 output was bit-identical with and without the clear, and RNG state was unchanged.
- HQ’s non-final head runs before the clear at [models/lightningdit.py:602](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:602)-[604](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:604), so its graph-less casts are removed before the final head.
- No Dynamo/Inductor recompilation concern was found; clearing the autocast cache does not clear compiled graphs.

Multiple live gradient calls can retain separate bf16 cast copies after each eviction—potentially roughly 1 GB per additional full 0.5B-model copy. Set C has three gradient calls, but its recorded 34.9 GB peak on 48 GB cards leaves substantial headroom. This should still be remeasured on the full GPU run, but it is not presently a separate major issue.

## Tests

The added tests are meaningful: the full eager suite passed `72/72`, the CPU inductor subprocess passed, and the negative control independently failed as expected.

The gap is [tests/test_looped.py:834](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:834)-[855](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:855): the set-C assertion checks aggregate gradients only for feedback, block and head weights. Set B supplies those gradients even when set A loses its prefix contribution. It neither isolates `loss_a` nor checks the prefix parameters.

The GPU scripts have no fatal reading error, but:

- [gpu_feedback_grad_check.py:35](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_feedback_grad_check.py:35)-[43](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_feedback_grad_check.py:43) tests single calls only, checks feedback weights but not biases, and omits the real A/B/C call ordering and most prefix modules. It would miss this defect.
- [gpu_zero_fuse_equiv.py:47](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_zero_fuse_equiv.py:47) runs wholly under `no_grad`, so it validly checks inference/zero-init equivalence but never exercises the new clear condition.

## New issues

None separate from the incomplete FB-01 fix.

G2F-R2-VERDICT-W7J4: FINDINGS
FILE project/reviews/gate2_feedback_r3_out.md
- Single-rank DDP, real set-C order, two accumulated microbatches: `DDP_ACCUM_MISSING []`.

CUDA was unavailable on this host.

## Control

The un-looped argument is correct for the configured project call orders.

Without feedback modules, the entry condition is false, while `n_loops > 1` is rejected at [models/lightningdit.py:585](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:585). Training therefore uses depth 1 for controls at [train_vosr_distill.py:911](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:911).

For sets B/C, the teacher is separately constructed and frozen at [train_vosr_distill.py:525](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:525) and [train_vosr_distill.py:556](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:556). Consequently, the first un-looped student use is gradient-bearing; the no-grad RCGM rollouts occur only after v and u. Set A likewise starts with its gradient-bearing reconstruction call. Gradient accumulation enters a new autocast context per microbatch at [train_vosr_distill.py:921](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:921) and exits before backward.

The upstream-control test compares every isolated set-C term and per-parameter gradient bit-for-bit at [tests/test_looped.py:995](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:995); it passed. The separate default-forward upstream identity checks also passed.

## Regressions

None found.

- Value/default-path, zero-initialization, upstream identity, and RNG-focused checks: `12 passed`.
- No-grad inference never executes the new clear.
- Clearing changes cast ownership, not numeric values or RNG state.
- It does not clear Dynamo/Inductor caches; the compiled probes completed without failure.
- At depth 1, set C can retain up to two additional bf16 model-cast copies because v/u/A no longer share one cache—roughly 2 GB for a 0.5B-parameter model. At depths 2–4, the retained full-stack casts already existed because of the pre-final clears; the new persistent increment is mainly prefix casts. This is not a credible failure risk against the previously measured 48 GB run headroom, though it remains worth observing in the first full GPU run.

## Tests

The added tests are meaningful and correctly constructed.

- Real set-C A/u/v terms are captured and isolated at [tests/test_looped.py:915](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:915) and [tests/test_looped.py:928](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:928).
- The isolation matrix covers depths 2–4 and all feedback modes at [tests/test_looped.py:956](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:956).
- The self-contained-call test compares every named parameter bit-for-bit after prior standard and flexible no-grad calls, across depths 1–4, at [tests/test_looped.py:963](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:963).
- The CPU-Inductor set-C subprocess genuinely enables compilation at [tests/test_looped.py:1067](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:1067).

The rewritten GPU script is correct on reading: it uses the released-size student, real frozen teacher, light decoder and LPIPS-VGG; isolates the real A/B/C terms; covers all modes and depths 2–4; and includes every feedback weight and bias. It could not be executed here because CUDA was unavailable.

## New issues

None.

G2F-R3-VERDICT-D4M6: PASS
tokens used
109,073
## FB-01 — RESOLVED

The required entry clear is correctly placed before every parametrized prefix operation in `forward`: [models/lightningdit.py:530](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:530), and before the prefix in `forward_flexible`: [models/lightningdit.py:671](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:671).

The helper restricts clearing to looped, grad-enabled autocast calls at [models/lightningdit.py:552](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:552), with the actual `torch.clear_autocast_cache()` at [models/lightningdit.py:554](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:554). The pre-final clear remains at [models/lightningdit.py:596](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:596).

This closes both exposure windows:

- Prefix modules run after the entry clear at [models/lightningdit.py:532](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:532)–543, so their casts are graph-bearing.
- Non-final block, feedback, and head casts are removed before the final pass.
- Clearing does not invalidate the graphs for `x0`, `c0`, `c`, or DINO tokens. The final pass explicitly consumes the original undetached tensors at [models/lightningdit.py:595](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:595), and the head consumes the original `c` at [models/lightningdit.py:610](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:610).

Validation performed:

- Focused CPU bf16 eager suite: `61 passed`.
- CPU-Inductor probes: `2 passed`.
- Independent all-parameter probe: every parametrized student tensor received a nonzero isolated A/u/v gradient in all four mode/norm combinations; only `r_embedder` was exempted for v.
- Negative control disabling only `_fresh_autocast_casts`: the isolated A term again lost every cached prefix cast, including `x_embedder`, both time embedders, `t_block`, and `mlp_ca`.
- Single-rank DDP, real set-C order, two accumulated microbatches: `DDP_ACCUM_MISSING []`.

CUDA was unavailable on this host.

## Control

The un-looped argument is correct for the configured project call orders.

Without feedback modules, the entry condition is false, while `n_loops > 1` is rejected at [models/lightningdit.py:585](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:585). Training therefore uses depth 1 for controls at [train_vosr_distill.py:911](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:911).

For sets B/C, the teacher is separately constructed and frozen at [train_vosr_distill.py:525](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:525) and [train_vosr_distill.py:556](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:556). Consequently, the first un-looped student use is gradient-bearing; the no-grad RCGM rollouts occur only after v and u. Set A likewise starts with its gradient-bearing reconstruction call. Gradient accumulation enters a new autocast context per microbatch at [train_vosr_distill.py:921](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:921) and exits before backward.

The upstream-control test compares every isolated set-C term and per-parameter gradient bit-for-bit at [tests/test_looped.py:995](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:995); it passed. The separate default-forward upstream identity checks also passed.

## Regressions

None found.

- Value/default-path, zero-initialization, upstream identity, and RNG-focused checks: `12 passed`.
- No-grad inference never executes the new clear.
- Clearing changes cast ownership, not numeric values or RNG state.
- It does not clear Dynamo/Inductor caches; the compiled probes completed without failure.
- At depth 1, set C can retain up to two additional bf16 model-cast copies because v/u/A no longer share one cache—roughly 2 GB for a 0.5B-parameter model. At depths 2–4, the retained full-stack casts already existed because of the pre-final clears; the new persistent increment is mainly prefix casts. This is not a credible failure risk against the previously measured 48 GB run headroom, though it remains worth observing in the first full GPU run.

## Tests

The added tests are meaningful and correctly constructed.

- Real set-C A/u/v terms are captured and isolated at [tests/test_looped.py:915](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:915) and [tests/test_looped.py:928](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:928).
- The isolation matrix covers depths 2–4 and all feedback modes at [tests/test_looped.py:956](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:956).
- The self-contained-call test compares every named parameter bit-for-bit after prior standard and flexible no-grad calls, across depths 1–4, at [tests/test_looped.py:963](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:963).
- The CPU-Inductor set-C subprocess genuinely enables compilation at [tests/test_looped.py:1067](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:1067).

The rewritten GPU script is correct on reading: it uses the released-size student, real frozen teacher, light decoder and LPIPS-VGG; isolates the real A/B/C terms; covers all modes and depths 2–4; and includes every feedback weight and bias. It could not be executed here because CUDA was unavailable.

## New issues

None.

G2F-R3-VERDICT-D4M6: PASS

exec
/bin/bash -lc 'git show --stat --oneline 1f8aea1 && git show --format=fuller --find-renames --find-copies 1f8aea1 -- models/lightningdit.py train_vosr_distill.py configs/looped/A_loop_rms_bp2.yml tests/test_looped.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
1f8aea1 Add gradient through the last N passes (loop_grad_passes)
 configs/looped/A_loop_rms_bp2.yml | 119 +++++++++++++++
 models/lightningdit.py            |  31 ++--
 tests/test_looped.py              | 296 ++++++++++++++++++++++++++++++++++++++
 train_vosr_distill.py             |   3 +-
 4 files changed, 439 insertions(+), 10 deletions(-)
commit 1f8aea136c4c766509b0bb77be75ae7ca2d66aa5
Author:     paulcho98 <paul.hyunbin@gmail.com>
AuthorDate: Sat Dec 12 13:20:37 2026 +0900
Commit:     paulcho98 <paul.hyunbin@gmail.com>
CommitDate: Sat Dec 12 13:20:37 2026 +0900

    Add gradient through the last N passes (loop_grad_passes)
    
    Default 1 is the reviewed behaviour, bit-identical. With N >= 2 (or
    'all') the last N passes of a call carry gradient and the state passed
    between them (hidden state; head output and clean-latent estimate in
    hq/both) is not detached; earlier passes stay gradient-free on detached
    inputs. The autocast-cache clear moves to just before the first
    gradient-carrying pass.
    
    Config A_loop_rms_bp2: the normalised hidden-state loop with two
    gradient-carrying passes, per-card batch halved and accumulation doubled
    to keep the global batch at 32.
    
    Not yet reviewed.

diff --git a/configs/looped/A_loop_rms_bp2.yml b/configs/looped/A_loop_rms_bp2.yml
new file mode 100644
index 0000000..d1d5ba0
--- /dev/null
+++ b/configs/looped/A_loop_rms_bp2.yml
@@ -0,0 +1,119 @@
+# Looped VOSR, run A_loop_rms_bp2: A_loop_rms (loss set A, hidden feedback RMS-normalised, n_loops ~ U{1..4}) with gradient through the last 2 passes (loop_grad_passes: 2).
+# Generated from configs/train_yml/one_step/VOSR_0.5B.yml; only the keys below the marker and the
+# dataset/steps/ckpt/ema/output keys differ.
+train_dataset_config: configs/looped/satext_train_dataset.txt
+suffix: ''
+
+test_lq_dir: preset/datasets/RealSR/test_LR
+test_gt_dir: preset/datasets/RealSR/test_HR
+test_upscale: 4
+
+infer_steps: 1
+resolution: 512
+train_batch_size: 8   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 2/card x accumulation 4 = 32 (half of A_loop_rms per card: activations of 2 passes are kept). One card: --set train_batch_size=2 gradient_accumulation_steps=16
+gradient_accumulation_steps: 4
+dataloader_num_workers: 8
+
+# Model configuration
+
+patch_size: 2
+mlp_ratio: 4
+use_qknorm: True
+use_swiglu: True
+use_rope: True
+use_rmsnorm: True
+wo_shift: False
+
+dim: 1024
+depth: 28
+num_heads: 16
+
+use_8bit_adam: False
+
+
+ae_type: sd2
+ae_path: preset/ckpts/stable-diffusion-2-1-base
+lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth
+
+
+# Training configuration
+learning_rate: 2.0e-5
+max_train_steps: 5000
+checkpointing_steps: 2500
+inference_steps: 5000
+adam_beta1: 0.9
+adam_beta2: 0.95
+adam_weight_decay: 1.0e-2
+adam_epsilon: 1.0e-08
+max_grad_norm: 1.0
+lr_scheduler: constant_with_warmup 
+lr_warmup_steps: 0
+lr_num_cycles: 1
+
+use_ema: True
+mixed_precision: bf16
+tracker_project_name: vosr
+seed: 42
+ema_decay: 0.999
+
+time_dist: ['uniform', 0, 1.0]
+
+
+
+cfg_ratio: 0.1
+cfg_scale: 0.5
+
+teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
+
+
+
+weak_cond_strength_aelq: 0.1
+weak_cond_strength_aelq_list: [0.05, 0.25]
+
+
+
+cond_strength_aelq_list: [5, 1]
+
+
+dinov2_size: 448
+enc_type: dinov2b
+enc_dim: 768
+layer_dinov2b_list: [8] # [2,5,8,11]
+
+interp_type: lin
+
+u_weight: 1.0
+a: 1.0
+b: 1.0
+
+use_pos: False
+train_steps: 2
+encdim_ratio: 3
+t_start: 0
+t_end: 1
+resume_ckpt: ~
+pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
+distill_type: rcgm # shortcut, rcgm
+
+# logging
+logging_dir: logs
+output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms_bp2
+report_to: none
+
+
+
+
+dataset_type: txt
+shuffle_buffer: 2000
+
+# ---- Looped VOSR keys ----
+loss_set: A
+loop: true
+loop_max_depth: 4
+loop_state_norm: rms
+loop_grad_passes: 2
+lambda_recon: 0.5
+inloop_eval: false
+step_log: step_log.jsonl
+save_full_state: true
+strict_init: true
diff --git a/models/lightningdit.py b/models/lightningdit.py
index 606528e..71fcb60 100644
--- a/models/lightningdit.py
+++ b/models/lightningdit.py
@@ -364,6 +364,7 @@ class LightningDiT(nn.Module):
         loop_fuse=False,
         loop_state_norm='none',
         loop_feedback='hidden',
+        loop_grad_passes=1,
     ):
         super().__init__()
         self.learn_sigma = learn_sigma
@@ -441,6 +442,11 @@ class LightningDiT(nn.Module):
         assert loop_feedback in ('hidden', 'hq', 'both'), loop_feedback
         assert loop_fuse or loop_feedback == 'hidden', "loop_feedback other than 'hidden' requires loop_fuse=True"
         self.loop_feedback = loop_feedback
+        # How many of the last passes of a call carry gradient: an int >= 1, or 'all'. 1 = only the last.
+        assert loop_grad_passes == 'all' or (isinstance(loop_grad_passes, int) and loop_grad_passes >= 1), \
+            loop_grad_passes
+        assert loop_fuse or loop_grad_passes == 1, "loop_grad_passes other than 1 requires loop_fuse=True"
+        self.loop_grad_passes = loop_grad_passes
         self.loop_fuse = nn.Linear(hidden_size, hidden_size) if loop_fuse and loop_feedback != 'hq' else None
         self.loop_embed = (PatchEmbed(input_size, patch_size, out_channels, hidden_size, bias=True, strict_img_size=False)
                            if loop_fuse and loop_feedback != 'hidden' else None)
@@ -577,8 +583,10 @@ class LightningDiT(nn.Module):
     def _loop_blocks_and_head(self, x0, c0, c, z, feat_rope, n_loops=1, return_passes=False, x_in=None, t_raw=None):
         """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
         anchor tokens x0 (pass k>1 input: x0 + feedback from pass k-1, see _feedback); head on the
-        last pass (and, without gradient, on earlier passes when the feedback or return_passes needs it).
-        Only the last pass carries gradient; an enclosing no_grad is respected."""
+        last pass (and on earlier passes when the feedback or return_passes needs it).
+        The last loop_grad_passes passes carry gradient (default: the last only), and the state fed from one
+        gradient-carrying pass to the next is not detached; earlier passes run without gradient on detached
+        inputs. An enclosing no_grad is respected."""
         n_loops = int(n_loops)
         if n_loops < 1:
             raise ValueError(f"n_loops must be >= 1, got {n_loops}")
@@ -588,17 +596,20 @@ class LightningDiT(nn.Module):
         grad_enabled = torch.is_grad_enabled()
         hidden, outputs = [], []
         h = u_prev = None
+        n_grad = n_loops if self.loop_grad_passes == 'all' else min(self.loop_grad_passes, n_loops)
+        first_grad = n_loops - n_grad
         for k in range(n_loops):
             last = (k == n_loops - 1)
-            # Non-last passes see detached inputs: numerically identical, and they then hit the same
+            carry = k >= first_grad            # this pass carries gradient (when grad is enabled)
+            # No-gradient passes see detached inputs: numerically identical, and they then hit the same
             # torch.compile graphs as other no-grad calls (requires_grad is part of the guards).
-            xa, ca, za = (x0, c0, z) if last else (x0.detach(), c0.detach(), _detach(z))
-            if last and k > 0 and grad_enabled and _autocast_active():
+            xa, ca, za = (x0, c0, z) if carry else (x0.detach(), c0.detach(), _detach(z))
+            if k == first_grad and k > 0 and grad_enabled and _autocast_active():
                 # Autocast caches the low-precision cast of a weight at its first use inside the autocast
                 # context, also under no_grad. Casts made in the earlier (no-grad) passes carry no graph;
-                # reusing them here would cut those weights out of backward. Re-cast for the last pass.
+                # reusing them in the gradient passes would cut those weights out of backward. Re-cast here.
                 torch.clear_autocast_cache()
-            with torch.set_grad_enabled(grad_enabled and last):
+            with torch.set_grad_enabled(grad_enabled and carry):
                 x = xa if h is None else xa + self._feedback(h, u_prev, x_in, t_raw)
                 for block in self.blocks:
                     if use_checkpoint:
@@ -609,12 +620,14 @@ class LightningDiT(nn.Module):
                 if last:
                     x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
                     out = self.unpatchify(x)                  # (N, out_channels, H, W)
+                elif carry and grad_enabled and self.loop_embed is not None:
+                    u_prev = self.unpatchify(self.final_layer(h, c))   # graph kept into the next gradient pass
                 elif self.loop_embed is not None or return_passes:
                     with torch.no_grad():
-                        u_prev = self.unpatchify(self.final_layer(h, c.detach())).detach()
+                        u_prev = self.unpatchify(self.final_layer(h.detach(), c.detach())).detach()
                 if return_passes:
                     hidden.append(h.detach())
-                    outputs.append(out.detach() if last else u_prev)
+                    outputs.append(out.detach() if last else u_prev.detach())
         if return_passes:
             return out, {"hidden": hidden, "outputs": outputs}
         return out
diff --git a/tests/test_looped.py b/tests/test_looped.py
index 0176157..ae4142d 100644
--- a/tests/test_looped.py
+++ b/tests/test_looped.py
@@ -1293,3 +1293,299 @@ def test_frozen_configs_need_pretrained_override():
     assert yaml.safe_load(open("configs/looped/A_fb_hq_frozen.yml"))["loop_feedback"] == "hq"
     rms = yaml.safe_load(open("configs/looped/A_fb_rms_frozen.yml"))
     assert rms.get("loop_feedback", "hidden") == "hidden" and rms["loop_state_norm"] == "rms"
+
+
+# ---------------- T3: gradient through the last N passes (loop_grad_passes) ----------------
+
+FB_MODES = [("hidden", "none"), ("hidden", "rms"), ("hq", "none"), ("both", "none")]
+
+
+def _looped_n(mode, norm="none", n_grad=1, seed_fb=3):
+    m0, _ = _models()
+    m = LightningDiT(**KW, loop_fuse=True, loop_feedback=mode, loop_state_norm=norm, loop_grad_passes=n_grad)
+    m.load_state_dict(m0.state_dict(), strict=False)
+    if seed_fb is not None:
+        torch.manual_seed(seed_fb)
+        for k, p in m.named_parameters():
+            if k.startswith(("loop_fuse.", "loop_embed.")):
+                nn.init.normal_(p, std=0.05)
+    return m
+
+
+def _unrolled_reference(m, x, t, r, z, n_loops, n_grad):
+    """Hand-written unrolled loop: passes before the last n_grad run without gradient on detached inputs;
+    the last n_grad passes run with gradient and pass hidden state / head output on undetached."""
+    x0 = m.x_embedder(x)
+    c = m.t_embedder(t) + m.r_embedder(r) * (t - r).unsqueeze(-1)
+    c0 = m.t_block(c)
+    zz = m.mlp_ca(m.layer_norm(z[0]))
+    first = n_loops - (n_loops if n_grad == "all" else min(n_grad, n_loops))
+    z_t = x[:, -4:]
+    h = u = None
+    for k in range(n_loops):
+        g = k >= first
+        with torch.set_grad_enabled(g):
+            xa, ca, za = (x0, c0, zz) if g else (x0.detach(), c0.detach(), zz.detach())
+            a = xa
+            if h is not None:
+                if m.loop_fuse is not None:
+                    a = a + m.loop_fuse(m._loop_state(h))
+                if m.loop_embed is not None:
+                    a = a + m.loop_embed(z_t - t.view(-1, 1, 1, 1) * u)
+            for blk in m.blocks:
+                a = blk(a, ca, za, m.feat_rope)
+            h = a
+            if k < n_loops - 1 and m.loop_embed is not None:
+                u = m.unpatchify(m.final_layer(h, c if g else c.detach()))
+                if not g:
+                    u = u.detach()
+    return m.unpatchify(m.final_layer(h, c))
+
+
+def _all_grads(m, out):
+    names = [n for n, _ in m.named_parameters()]
+    return dict(zip(names, torch.autograd.grad(out.float().square().mean(), [m.get_parameter(n) for n in names],
+                                               allow_unused=True)))
+
+
+@pytest.mark.parametrize("mode,norm", FB_MODES)
+@pytest.mark.parametrize("n_grad", [2, "all"])
+@pytest.mark.parametrize("n_loops", [2, 3, 4])
+def test_grad_passes_match_unrolled_reference(mode, norm, n_grad, n_loops):
+    m = _looped_n(mode, norm, n_grad)
+    x, t, r, z = _inputs_t()
+    out = m(x, t, r, z, n_loops=n_loops)
+    ref = _unrolled_reference(m, x, t, r, z, n_loops, n_grad)
+    torch.testing.assert_close(out, ref, rtol=0, atol=1e-6)
+    g, gr = _all_grads(m, out), _all_grads(m, ref)
+    for n in g:
+        assert (g[n] is None) == (gr[n] is None), n
+        if g[n] is not None:
+            torch.testing.assert_close(g[n], gr[n], rtol=1e-5, atol=1e-7, msg=n)
+    # more than one pass really carries gradient: differs from the last-pass-only gradient
+    if n_loops >= 2:
+        g1 = _all_grads(m, _unrolled_reference(m, x, t, r, z, n_loops, 1))
+        fb = [n for n in g if n.startswith(("loop_fuse.", "loop_embed.")) and n.endswith("weight")]
+        assert any(not torch.allclose(g[n], g1[n]) for n in fb + ["blocks.1.mlp.w12.weight"])
+
+
+@pytest.mark.parametrize("mode,norm", FB_MODES)
+@pytest.mark.parametrize("n_loops", [1, 2, 3, 4])
+def test_grad_passes_one_is_bit_identical_to_default(mode, norm, n_loops):
+    m_def = _looped_n(mode, norm)                                    # ctor default
+    m1 = _looped_n(mode, norm, 1)
+    m1.load_state_dict(m_def.state_dict())
+    x, t, r, z = _inputs_t()
+    for amp in (False, True):
+        ctx = _bf16() if amp else torch.autocast("cpu", enabled=False)
+        with ctx:
+            o_def, o1 = m_def(x, t, r, z, n_loops=n_loops), m1(x, t, r, z, n_loops=n_loops)
+        assert torch.equal(o_def, o1)
+        gd, g1 = _all_grads(m_def, o_def), _all_grads(m1, o1)
+        for n in gd:
+            assert (gd[n] is None) == (g1[n] is None) and (gd[n] is None or torch.equal(gd[n], g1[n])), n
+
+
+@pytest.mark.parametrize("mode,norm", FB_MODES)
+@pytest.mark.parametrize("n_grad", [2, "all"])
+@pytest.mark.parametrize("n_loops", [2, 3, 4])
+def test_grad_passes_bf16_match_uncached_autocast(mode, norm, n_grad, n_loops):
+    """Under bf16 autocast the gradients match those computed with the autocast cache disabled (every use
+    casts afresh, so no graph-less cast can be reused), are finite and non-zero, and point like fp32.
+    Not bit-equal: with the cache, passes share one bf16 weight cast, so their gradient contributions are
+    summed in bf16 before the fp32 cast; a lost pass would be an O(1) relative error, not O(1e-3)."""
+    m = _looped_n(mode, norm, n_grad)
+    x, t, r, z = _inputs_t()
+    with _bf16():
+        out = m(x, t, r, z, n_loops=n_loops)
+    g = _all_grads(m, out)
+    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
+        out_nc = m(x, t, r, z, n_loops=n_loops)
+    gnc = _all_grads(m, out_nc)
+    assert torch.equal(out, out_nc)
+    for n in g:
+        assert (g[n] is None) == (gnc[n] is None), n
+        if g[n] is not None and gnc[n].norm() > 0:
+            rel = float((g[n] - gnc[n]).norm() / gnc[n].norm())
+            assert rel < 0.02, (n, rel)
+    check = PREFIX + CORE + [n for n in g if n.startswith(("loop_fuse.", "loop_embed."))]
+    assert not _missing({n: g[n] for n in check})
+    g32 = _all_grads(m, m(x, t, r, z, n_loops=n_loops))
+    for n in CORE + [n for n in g if n.startswith(("loop_fuse.", "loop_embed.")) and n.endswith("weight")]:
+        assert _cos(g[n], g32[n]) > 0.98, (n, _cos(g[n], g32[n]))
+
+
+@pytest.mark.parametrize("mode", ["hidden", "hq", "both"])
+@pytest.mark.parametrize("n_grad", [2, "all"])
+def test_grad_passes_zero_init_equivalence(mode, n_grad):
+    m0, _ = _models()
+    m = _looped_n(mode, n_grad=n_grad, seed_fb=None)
+    x, t, r, z = _inputs_t()
+    with torch.no_grad():
+        ref, ref_f = m0(x, t, r, z), m0.forward_flexible(x, t, r, z)
+        for n in (1, 2, 3, 4):
+            assert torch.equal(m(x, t, r, z, n_loops=n), ref)
+            assert torch.equal(m.forward_flexible(x, t, r, z, n_loops=n), ref_f)
+    out = m(x, t, r, z, n_loops=3)                     # with grad: same value too
+    assert torch.equal(out.detach(), ref)
+
+
+@pytest.mark.parametrize("n_grad,expect", [(1, [False, False, True]), (2, [False, True, True]),
+                                           ("all", [True, True, True]), (5, [True, True, True])])
+def test_grad_passes_grad_mode_per_pass_and_no_grad(n_grad, expect):
+    m = _looped_n("both", n_grad=n_grad)
+    seen = _record_block_grad_mode(m)
+    x, t, r, z = _inputs_t()
+    m(x, t, r, z, n_loops=3)
+    assert seen == expect
+    seen.clear()
+    with torch.no_grad():
+        out = m(x, t, r, z, n_loops=3)
+    assert seen == [False] * 3 and not out.requires_grad
+    _, passes = m(x, t, r, z, n_loops=3, return_passes=True)
+    assert all(not v.requires_grad for v in passes["hidden"] + passes["outputs"])
+
+
+def test_grad_passes_ctor_validation():
+    for bad in (0, -1, "some", 2.0):
+        with pytest.raises(AssertionError):
+            LightningDiT(**KW, loop_fuse=True, loop_grad_passes=bad)
+    with pytest.raises(AssertionError):
+        LightningDiT(**KW, loop_grad_passes=2)          # not looped
+    assert LightningDiT(**KW, loop_fuse=True, loop_grad_passes="all").loop_grad_passes == "all"
+
+
+def _set_c_isolated_missing_n(mode, norm, n_loops, n_grad):
+    m = _looped_n(mode, norm, n_grad, seed_fb=None)
+    names = PREFIX + CORE + [n for n, _ in m.named_parameters() if n.startswith(("loop_fuse.", "loop_embed."))]
+    terms = _set_c_terms(m, n_loops)
+    bad = {}
+    for term in ("A", "u", "v"):
+        nm = [n for n in names if not (term == "v" and n.startswith("r_embedder"))]
+        miss = _missing(_grads(terms[term], m, nm))
+        if miss:
+            bad[term] = miss
+    return bad
+
+
+@pytest.mark.parametrize("mode,norm", FB_MODES)
+@pytest.mark.parametrize("n_loops", [2, 3, 4])
+def test_grad_passes_two_set_c_each_term_trains_every_module(mode, norm, n_loops):
+    bad = _set_c_isolated_missing_n(mode, norm, n_loops, 2)
+    assert not bad, bad
+
+
+@pytest.mark.parametrize("mode,norm", FB_MODES)
+@pytest.mark.parametrize("n_loops", [1, 2, 3, 4])
+@pytest.mark.parametrize("pre", [1, 3])
+def test_grad_passes_two_call_is_self_contained(mode, norm, n_loops, pre):
+    m = _looped_n(mode, norm, 2)
+    x, t, r, z = _inputs_t()
+    x2, t2, r2, z2 = _inputs_t(seed=9)
+    names = [n for n, _ in m.named_parameters()]
+
+    def run(pre_n):
+        with _bf16():
+            if pre_n is not None:
+                with torch.no_grad():
+                    m(x2, t2, r2, z2, n_loops=pre_n)
+            out = m(x, t, r, z, n_loops=n_loops)
+        return _grads(out.float().square().mean(), m, names)
+    alone, after = run(None), run(pre)
+    for n in names:
+        assert (alone[n] is None) == (after[n] is None), n
+        if alone[n] is not None:
+            assert torch.equal(alone[n], after[n]), n
+
+
+@pytest.mark.parametrize("loss_set", ["A", "B", "C"])
+@pytest.mark.parametrize("n_grad", [2, "all"])
+def test_grad_passes_loss_sets_run(loss_set, n_grad):
+    m = _looped_n("both", n_grad=n_grad)
+    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
+    vosr = _vosr()
+    dec, lpips_fn = _decoder_and_lpips()
+    lq, hq, z = torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8), [torch.randn(2, 16, 32)]
+    gt = torch.rand(2, 3, 16, 16) * 2 - 1
+    with _bf16():
+        if loss_set == "A":
+            loss, _ = vosr.loss_recon_onestep(m, lq, z, gt, lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=4)
+        elif loss_set == "B":
+            loss, _ = vosr.loss_fm_distill_rcgm_improved(m, lq, hq, z, model_tea=tea, n_loops=4)
+        else:
+            loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=4)
+    loss.float().backward()
+    assert torch.isfinite(loss)
+    for n in ["loop_fuse.weight", "loop_fuse.bias", "loop_embed.proj.weight", "loop_embed.proj.bias"] + PREFIX[:1] + CORE:
+        assert grad_ok(m.get_parameter(n).grad), n
+
+
+@pytest.mark.parametrize("mode,norm", FB_MODES)
+@pytest.mark.parametrize("n_loops", [3, 4])
+def test_grad_passes_bf16_extra_pass_contribution_kept(mode, norm, n_loops):
+    """The extra gradient that N = 2 adds over N = 1 (the earlier gradient-carrying pass) survives bf16
+    autocast: it matches the cache-disabled computation (relative error ~0.005-0.2 from bf16 summation).
+    If the cache clear sat before the last pass instead of the first gradient pass, this part would be
+    lost entirely (relative error 1.0)."""
+    deltas = {}
+    for cache in (True, False):
+        gs = {}
+        for ng in (2, 1):
+            m = _looped_n(mode, norm, ng)
+            x, t, r, z = _inputs_t()
+            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=cache):
+                o = m(x, t, r, z, n_loops=n_loops)
+            gs[ng] = _all_grads(m, o)
+        deltas[cache] = {n: gs[2][n] - gs[1][n] for n in ["blocks.0.attn.qkv.weight", "blocks.1.mlp.w12.weight",
+                                                          "final_layer.linear.weight"]}
+    for n, du in deltas[False].items():
+        dc = deltas[True][n]
+        if du.norm() == 0:
+            assert dc.norm() == 0, n
+            continue
+        rel = float((dc - du).norm() / du.norm())
+        assert rel < 0.5, (n, rel)
+
+
+_COMPILED_SET_C_N2_PROBE = r'''
+import sys, torch
+sys.path[:0] = ["tests", "."]
+import test_looped as T
+torch.cuda.get_rng_state = lambda *a, **k: None
+torch.cuda.set_rng_state = lambda *a, **k: None
+bad = {}
+for mode, norm in T.FB_MODES:
+    for n_loops in (2, 3, 4):
+        b = T._set_c_isolated_missing_n(mode, norm, n_loops, 2)
+        if b:
+            bad[(mode, norm, n_loops)] = b
+print("BAD", bad)
+sys.exit(1 if bad else 0)
+'''
+
+
+def test_grad_passes_two_set_c_with_torch_compile_cpu(tmp_path):
+    import os
+    import shutil
+    import subprocess
+    import sys
+    if shutil.which("g++") is None:
+        pytest.skip("no C++ compiler for the inductor CPU backend")
+    env = {k: v for k, v in os.environ.items() if k != "TORCHDYNAMO_DISABLE"}
+    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
+    p = subprocess.run([sys.executable, "-c", _COMPILED_SET_C_N2_PROBE], env=env, capture_output=True, text=True,
+                       timeout=2400)
+    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
+
+
+def test_bp2_config():
+    import yaml
+    T = _train_mod()
+    cfg = yaml.safe_load(open("configs/looped/A_loop_rms_bp2.yml"))
+    base = yaml.safe_load(open("configs/looped/A_loop_rms.yml"))
+    assert cfg["loop_grad_passes"] == 2 and cfg["loop_state_norm"] == "rms" and cfg["loop"] is True
+    assert cfg["train_batch_size"] * cfg["gradient_accumulation_steps"] == 32
+    assert cfg["train_batch_size"] * 2 == base["train_batch_size"]
+    assert T.LOOPED_DEFAULTS["loop_grad_passes"] == 1
+    for k in set(base) - {"train_batch_size", "gradient_accumulation_steps", "output_dir"}:
+        assert cfg[k] == base[k], k
diff --git a/train_vosr_distill.py b/train_vosr_distill.py
index 5f7ea2a..067f008 100644
--- a/train_vosr_distill.py
+++ b/train_vosr_distill.py
@@ -345,7 +345,7 @@ def load_dataset_config(path):
 LOOPED_DEFAULTS = dict(loss_set='B', loop=False, loop_max_depth=4, lambda_recon=0.5,
                        inloop_eval=True, step_log=None, save_full_state=True,
                        loop_state_norm='none', loop_fuse_lr_mult=1.0, strict_init=False, loop_feedback='hidden',
-                       train_feedback_only=False, loop_min_depth=1)
+                       train_feedback_only=False, loop_min_depth=1, loop_grad_passes=1)
 PRETRAINED_PLACEHOLDER = '__SET_AT_LAUNCH__'  # configs whose pretrained_ckpt must come from --set
 
 ROPE_BUFFERS = {'feat_rope.freqs_cos', 'feat_rope.freqs_sin'}  # skipped by the loader on purpose
@@ -616,6 +616,7 @@ def main(config_path, overrides=()):
         loop_fuse=args.loop,
         loop_state_norm=args.loop_state_norm,
         loop_feedback=args.loop_feedback,
+        loop_grad_passes=args.loop_grad_passes,
     )
     if args.train_feedback_only:  # before the optimizer and the EMA copy are built
         freeze_all_but_feedback(model)

codex
The target diff is small but changes graph boundaries inside a shared compiled loop, so I’m now tracing the exact commit snapshot through `_feedback`, checkpointing, all three loss sets, frozen-backbone mode, and the loader’s loop-key policy. I’m also comparing the new config structurally against its parent rather than relying on the added test’s partial key check.
exec
/bin/bash -lc "git show 1f8aea1:models/lightningdit.py | nl -ba | sed -n '340,710p'; git show 1f8aea1:train_vosr_distill.py | nl -ba | sed -n '330,720p'; git show 1f8aea1:train_vosr_distill.py | nl -ba | sed -n '820,1010p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 4ms:
   340	    """
   341	    Diffusion model with a Transformer backbone.
   342	    """
   343	    def __init__(
   344	        self,
   345	        input_size=32,
   346	        patch_size=2,
   347	        in_channels=32,
   348	        out_channels=32,
   349	        hidden_size=1152,
   350	        depth=28,
   351	        num_heads=16,
   352	        mlp_ratio=4.0,
   353	        learn_sigma=False,
   354	        use_qknorm=False,
   355	        use_swiglu=False,
   356	        use_rope=False,
   357	        use_rmsnorm=False,
   358	        wo_shift=False,
   359	        use_checkpoint=False,
   360	        z_dims=None,
   361	        encdim_ratio=2, 
   362	        num_fused_layers=1,
   363	        auxiliary_time_cond=False,
   364	        loop_fuse=False,
   365	        loop_state_norm='none',
   366	        loop_feedback='hidden',
   367	        loop_grad_passes=1,
   368	    ):
   369	        super().__init__()
   370	        self.learn_sigma = learn_sigma
   371	        self.in_channels = in_channels  # lq + zt
   372	        self.out_channels = out_channels
   373	        self.patch_size = patch_size
   374	        self.num_heads = num_heads
   375	        self.use_rope = use_rope
   376	        self.use_rmsnorm = use_rmsnorm
   377	        self.depth = depth
   378	        self.hidden_size = hidden_size
   379	        self.use_checkpoint = use_checkpoint
   380	        self.x_embedder = PatchEmbed(input_size, patch_size, self.in_channels, hidden_size, bias=True, strict_img_size=False)
   381	        self.t_embedder = TimestepEmbedder(hidden_size)
   382	        num_patches = self.x_embedder.num_patches
   383	        # Will use fixed sin-cos embedding:
   384	        # self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)
   385	
   386	        # use rotary position encoding, borrow from EVA
   387	        if self.use_rope:
   388	            half_head_dim = hidden_size // num_heads // 2
   389	            hw_seq_len = input_size // patch_size
   390	            self.feat_rope = VisionRotaryEmbeddingFast(
   391	                dim=half_head_dim,
   392	                pt_seq_len=hw_seq_len,
   393	            )
   394	        else:
   395	            self.feat_rope = None
   396	
   397	        self.t_block = nn.Sequential(
   398	            nn.SiLU(),
   399	            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
   400	        )
   401	
   402	        self.blocks = nn.ModuleList([
   403	            LightningDiTBlock(hidden_size, 
   404	                     num_heads, 
   405	                     mlp_ratio=mlp_ratio, 
   406	                     use_qknorm=use_qknorm, 
   407	                     use_swiglu=use_swiglu, 
   408	                     use_rmsnorm=use_rmsnorm,
   409	                     wo_shift=wo_shift,
   410	                     z_dims=z_dims,
   411	                     num_fused_layers=num_fused_layers,
   412	                     encdim_ratio=encdim_ratio,
   413	                     ) for _ in range(depth)
   414	        ])
   415	        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels, use_rmsnorm=use_rmsnorm)
   416	
   417	        self.z_dims = z_dims
   418	        if self.z_dims is not None:
   419	            self.num_fused_layers = num_fused_layers
   420	            # self.layer_weights = nn.Parameter(torch.zeros(num_fused_layers))
   421	            approx_gelu = lambda: nn.GELU(approximate="tanh")
   422	            self.layer_norm = nn.LayerNorm(self.z_dims)
   423	            self.mlp_ca = Mlp(
   424	                in_features=self.z_dims,
   425	                hidden_features=hidden_size * encdim_ratio,
   426	                out_features=hidden_size,
   427	                act_layer=approx_gelu,
   428	                drop=0
   429	            )
   430	            
   431	        self.auxiliary_time_cond = auxiliary_time_cond
   432	        if auxiliary_time_cond:
   433	            self.r_embedder = TimestepEmbedder(hidden_size)
   434	        else:
   435	            self.r_embedder = None
   436	
   437	        # Looping: zero-initialised Linear(D, D) that feeds the previous pass's final hidden
   438	        # state back into the anchor tokens. Absent by default (exactly upstream).
   439	        # loop_feedback (only with loop_fuse=True, which enables looping): 'hidden' feeds the last hidden
   440	        # state through loop_fuse; 'hq' feeds the previous pass's clean-latent estimate through loop_embed
   441	        # (a patch embedding of the latent); 'both' adds the two. All feedback modules are zero-initialised.
   442	        assert loop_feedback in ('hidden', 'hq', 'both'), loop_feedback
   443	        assert loop_fuse or loop_feedback == 'hidden', "loop_feedback other than 'hidden' requires loop_fuse=True"
   444	        self.loop_feedback = loop_feedback
   445	        # How many of the last passes of a call carry gradient: an int >= 1, or 'all'. 1 = only the last.
   446	        assert loop_grad_passes == 'all' or (isinstance(loop_grad_passes, int) and loop_grad_passes >= 1), \
   447	            loop_grad_passes
   448	        assert loop_fuse or loop_grad_passes == 1, "loop_grad_passes other than 1 requires loop_fuse=True"
   449	        self.loop_grad_passes = loop_grad_passes
   450	        self.loop_fuse = nn.Linear(hidden_size, hidden_size) if loop_fuse and loop_feedback != 'hq' else None
   451	        self.loop_embed = (PatchEmbed(input_size, patch_size, out_channels, hidden_size, bias=True, strict_img_size=False)
   452	                           if loop_fuse and loop_feedback != 'hidden' else None)
   453	        # 'rms': fed-back state is RMS-normalised per token (no parameters) before loop_fuse.
   454	        assert loop_state_norm in ('none', 'rms'), loop_state_norm
   455	        self.loop_state_norm = loop_state_norm
   456	
   457	        self.initialize_weights()
   458	        if self.loop_fuse is not None:
   459	            nn.init.zeros_(self.loop_fuse.weight)
   460	            nn.init.zeros_(self.loop_fuse.bias)
   461	        if self.loop_embed is not None:
   462	            nn.init.zeros_(self.loop_embed.proj.weight)
   463	            nn.init.zeros_(self.loop_embed.proj.bias)
   464	
   465	    def initialize_weights(self):
   466	        # Initialize transformer layers:
   467	        def _basic_init(module):
   468	            if isinstance(module, nn.Linear):
   469	                torch.nn.init.xavier_uniform_(module.weight)
   470	                if module.bias is not None:
   471	                    nn.init.constant_(module.bias, 0)
   472	        self.apply(_basic_init)
   473	
   474	        # Initialize (and freeze) pos_embed by sin-cos embedding:
   475	        # pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
   476	        # self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
   477	
   478	        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
   479	        w = self.x_embedder.proj.weight.data
   480	        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
   481	        nn.init.constant_(self.x_embedder.proj.bias, 0)
   482	
   483	        # Initialize label embedding table:
   484	        # nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)
   485	
   486	        # Initialize timestep embedding MLP:
   487	        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
   488	        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
   489	        if self.auxiliary_time_cond:
   490	            nn.init.normal_(self.r_embedder.mlp[0].weight, std=0.02)
   491	            nn.init.normal_(self.r_embedder.mlp[2].weight, std=0.02)
   492	
   493	
   494	        nn.init.normal_(self.t_block[1].weight, std=0.02)
   495	
   496	        # Zero-out output layers:
   497	        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
   498	        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
   499	        nn.init.constant_(self.final_layer.linear.weight, 0)
   500	        nn.init.constant_(self.final_layer.linear.bias, 0)
   501	
   502	    def unpatchify(self, x):
   503	        """
   504	        x: (N, T, patch_size**2 * C)
   505	        imgs: (N, H, W, C)
   506	        """
   507	        c = self.out_channels
   508	        p = self.x_embedder.patch_size[0]
   509	        h = w = int(x.shape[1] ** 0.5)
   510	        assert h * w == x.shape[1]
   511	
   512	        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
   513	        x = torch.einsum('nhwpqc->nchpwq', x)
   514	        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
   515	        return imgs
   516	
   517	    def enable_fused_attn(self):
   518	        for block in self.blocks:
   519	            block.attn.fused_attn = True
   520	            block.cross_attn.fused_attn = True
   521	            
   522	    
   523	    def disable_fused_attn(self):
   524	        for block in self.blocks:
   525	            block.attn.fused_attn = False
   526	            block.cross_attn.fused_attn = False
   527	
   528	    def forward(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
   529	        """
   530	        Forward pass of LightningDiT.
   531	        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
   532	        t: (N,) tensor of diffusion timesteps
   533	        r: (N,) tensor of auxiliary timesteps (shortcut endpoint)
   534	        """
   535	
   536	        self._fresh_autocast_casts()
   537	        x_in = x
   538	        x = self.x_embedder(x)
   539	        t_raw = t                                                        # (N,) save raw timestep
   540	        t = self.t_embedder(t)                                          # (N, D)
   541	        r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
   542	        c = t + r                                                        # (N, D)
   543	
   544	        c0 = self.t_block(c)
   545	
   546	        if self.z_dims is not None:
   547	            z = z[0]
   548	            z = self.layer_norm(z)  
   549	            z = self.mlp_ca(z)  
   550	
   551	        return self._loop_blocks_and_head(x, c0, c, z, self.feat_rope, n_loops, return_passes, x_in, t_raw)
   552	
   553	    def _fresh_autocast_casts(self):
   554	        """Looped models only: a gradient call under autocast starts from an empty autocast cast cache.
   555	        Autocast caches the low-precision cast of a weight at its first use in the autocast context, also
   556	        under no_grad (earlier no-grad calls, e.g. RCGM rollouts, or earlier loop passes); reusing such a
   557	        graph-less cast in a gradient call would cut that weight out of backward. Values are unchanged."""
   558	        if ((self.loop_fuse is not None or self.loop_embed is not None)
   559	                and torch.is_grad_enabled() and _autocast_active()):
   560	            torch.clear_autocast_cache()
   561	
   562	    def _loop_state(self, h, eps=1e-6):
   563	        if self.loop_state_norm == 'rms':
   564	            hf = h.float()
   565	            return (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(h.dtype)
   566	        return h
   567	
   568	    def _feedback(self, h, u_prev, x_in, t_raw):
   569	        """Added to the anchor on pass k > 1, from pass k-1's hidden state h and head output u_prev."""
   570	        f = None
   571	        if self.loop_fuse is not None:
   572	            f = self.loop_fuse(self._loop_state(h))
   573	        if self.loop_embed is not None:
   574	            # Clean-latent estimate z_t - t * u_prev, z_t = noisy-latent half of the input cat([lq, z_t]).
   575	            # Deliberately t, not (t - r): it is always an estimate of the clean latent, also for calls with
   576	            # r > 0 or r = t; at the one-step point (t=1, r=0) it equals z_t - (t - r) * u.
   577	            z_t = x_in[:, -self.out_channels:]
   578	            z_hat = z_t - t_raw.reshape(-1, 1, 1, 1).to(z_t.dtype) * u_prev
   579	            e = self.loop_embed(z_hat)
   580	            f = e if f is None else f + e
   581	        return f
   582	
   583	    def _loop_blocks_and_head(self, x0, c0, c, z, feat_rope, n_loops=1, return_passes=False, x_in=None, t_raw=None):
   584	        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
   585	        anchor tokens x0 (pass k>1 input: x0 + feedback from pass k-1, see _feedback); head on the
   586	        last pass (and on earlier passes when the feedback or return_passes needs it).
   587	        The last loop_grad_passes passes carry gradient (default: the last only), and the state fed from one
   588	        gradient-carrying pass to the next is not detached; earlier passes run without gradient on detached
   589	        inputs. An enclosing no_grad is respected."""
   590	        n_loops = int(n_loops)
   591	        if n_loops < 1:
   592	            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
   593	        if n_loops > 1 and self.loop_fuse is None and self.loop_embed is None:
   594	            raise ValueError("n_loops > 1 requires a model built with loop_fuse=True")
   595	        use_checkpoint = self.use_checkpoint
   596	        grad_enabled = torch.is_grad_enabled()
   597	        hidden, outputs = [], []
   598	        h = u_prev = None
   599	        n_grad = n_loops if self.loop_grad_passes == 'all' else min(self.loop_grad_passes, n_loops)
   600	        first_grad = n_loops - n_grad
   601	        for k in range(n_loops):
   602	            last = (k == n_loops - 1)
   603	            carry = k >= first_grad            # this pass carries gradient (when grad is enabled)
   604	            # No-gradient passes see detached inputs: numerically identical, and they then hit the same
   605	            # torch.compile graphs as other no-grad calls (requires_grad is part of the guards).
   606	            xa, ca, za = (x0, c0, z) if carry else (x0.detach(), c0.detach(), _detach(z))
   607	            if k == first_grad and k > 0 and grad_enabled and _autocast_active():
   608	                # Autocast caches the low-precision cast of a weight at its first use inside the autocast
   609	                # context, also under no_grad. Casts made in the earlier (no-grad) passes carry no graph;
   610	                # reusing them in the gradient passes would cut those weights out of backward. Re-cast here.
   611	                torch.clear_autocast_cache()
   612	            with torch.set_grad_enabled(grad_enabled and carry):
   613	                x = xa if h is None else xa + self._feedback(h, u_prev, x_in, t_raw)
   614	                for block in self.blocks:
   615	                    if use_checkpoint:
   616	                        x = checkpoint(block, x, ca, za, feat_rope, use_reentrant=True)
   617	                    else:
   618	                        x = block(x, ca, za, feat_rope)
   619	                h = x
   620	                if last:
   621	                    x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
   622	                    out = self.unpatchify(x)                  # (N, out_channels, H, W)
   623	                elif carry and grad_enabled and self.loop_embed is not None:
   624	                    u_prev = self.unpatchify(self.final_layer(h, c))   # graph kept into the next gradient pass
   625	                elif self.loop_embed is not None or return_passes:
   626	                    with torch.no_grad():
   627	                        u_prev = self.unpatchify(self.final_layer(h.detach(), c.detach())).detach()
   628	                if return_passes:
   629	                    hidden.append(h.detach())
   630	                    outputs.append(out.detach() if last else u_prev.detach())
   631	        if return_passes:
   632	            return out, {"hidden": hidden, "outputs": outputs}
   633	        return out
   634	    
   635	    def _get_dynamic_rope(self, hw_seq_len, device, dtype):
   636	        """
   637	        Dynamically generate RoPE for variable-size inputs.
   638	
   639	        Args:
   640	            hw_seq_len: patch grid side length (H // patch_size)
   641	            device: target device
   642	            dtype: target dtype
   643	        Returns:
   644	            A temporary RoPE forward callable.
   645	        """
   646	        if not self.use_rope:
   647	            return None
   648	
   649	        half_head_dim = self.hidden_size // self.num_heads // 2
   650	        pt_seq_len = self.x_embedder.img_size[0] // self.patch_size
   651	
   652	        from einops import repeat
   653	        theta = 10000
   654	        freqs = 1. / (theta ** (torch.arange(0, half_head_dim, 2, device=device)[:(half_head_dim // 2)].float() / half_head_dim))
   655	
   656	        t = torch.arange(hw_seq_len, device=device).float() / hw_seq_len * pt_seq_len
   657	
   658	        freqs = torch.einsum('..., f -> ... f', t, freqs)
   659	        freqs = repeat(freqs, '... n -> ... (n r)', r=2)
   660	
   661	        from .pos_embed import broadcat
   662	        freqs = broadcat((freqs[:, None, :], freqs[None, :, :]), dim=-1)
   663	
   664	        freqs_cos = freqs.cos().view(-1, freqs.shape[-1]).to(dtype)
   665	        freqs_sin = freqs.sin().view(-1, freqs.shape[-1]).to(dtype)
   666	
   667	        def dynamic_rope_fn(t_input):
   668	            from .pos_embed import rotate_half
   669	            return t_input * freqs_cos + rotate_half(t_input) * freqs_sin
   670	
   671	        return dynamic_rope_fn
   672	
   673	    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
   674	        """
   675	        Forward pass that supports variable input sizes.
   676	        Unlike the standard forward, this dynamically generates RoPE
   677	        to accommodate the current input resolution.
   678	        """
   679	        N, C, H, W = x.shape
   680	        assert H == W, "forward_flexible currently only supports square inputs"
   681	
   682	        current_hw_seq_len = H // self.patch_size
   683	
   684	        self._fresh_autocast_casts()
   685	        x_in = x
   686	        x = self.x_embedder(x)   # (N, T, D)
   687	        t_raw = t   
   688	        t = self.t_embedder(t)                                          # (N, D)
   689	        r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
   690	        c = t + r                                                        # (N, D)
   691	
   692	        c0 = self.t_block(c)
   693	
   694	        if self.z_dims is not None and z is not None:
   695	            z = z[0]
   696	            z = self.layer_norm(z)  
   697	            z = self.mlp_ca(z)
   698	
   699	        if self.use_rope:
   700	            train_hw_seq_len = self.x_embedder.img_size[0] // self.patch_size
   701	            if current_hw_seq_len != train_hw_seq_len:
   702	                feat_rope = self._get_dynamic_rope(current_hw_seq_len, x.device, x.dtype)
   703	            else:
   704	                feat_rope = self.feat_rope
   705	        else:
   706	            feat_rope = None
   707	
   708	        return self._loop_blocks_and_head(x, c0, c, z, feat_rope, n_loops, return_passes, x_in, t_raw)
   709	
   710	  
   330	            line = line.strip()
   331	            if not line or line.startswith("#"):
   332	                continue
   333	            parts = [x.strip() for x in line.split(",")]
   334	            if len(parts) == 1:
   335	                dataset_path, repeat = parts[0], 1
   336	            elif len(parts) == 2:
   337	                dataset_path, repeat = parts[0], int(parts[1])
   338	            else:
   339	                raise ValueError(f"Invalid line format: {line}")
   340	            txt_paths.append(dataset_path)
   341	            probs.append(repeat)
   342	    return txt_paths, probs
   343	
   344	
   345	LOOPED_DEFAULTS = dict(loss_set='B', loop=False, loop_max_depth=4, lambda_recon=0.5,
   346	                       inloop_eval=True, step_log=None, save_full_state=True,
   347	                       loop_state_norm='none', loop_fuse_lr_mult=1.0, strict_init=False, loop_feedback='hidden',
   348	                       train_feedback_only=False, loop_min_depth=1, loop_grad_passes=1)
   349	PRETRAINED_PLACEHOLDER = '__SET_AT_LAUNCH__'  # configs whose pretrained_ckpt must come from --set
   350	
   351	ROPE_BUFFERS = {'feat_rope.freqs_cos', 'feat_rope.freqs_sin'}  # skipped by the loader on purpose
   352	
   353	
   354	FEEDBACK_PREFIXES = ('loop_fuse.', 'loop_embed.')  # parameters of the loop feedback modules
   355	
   356	
   357	def feedback_keys(loop, loop_feedback='hidden'):
   358	    """State-dict keys of the feedback modules a student built with (loop, loop_feedback) has."""
   359	    if not loop:
   360	        return set()
   361	    keys = set()
   362	    if loop_feedback in ('hidden', 'both'):
   363	        keys |= {'loop_fuse.weight', 'loop_fuse.bias'}
   364	    if loop_feedback in ('hq', 'both'):
   365	        keys |= {'loop_embed.proj.weight', 'loop_embed.proj.bias'}
   366	    return keys
   367	
   368	
   369	def check_strict_init(missing_keys, unexpected_keys, skipped_keys, loop, loop_feedback='hidden'):
   370	    """strict_init: a looped student misses exactly its feedback modules' keys, a control misses
   371	    nothing (rope buffers excluded); no unexpected or skipped keys in either case."""
   372	    missing = set(missing_keys) - ROPE_BUFFERS
   373	    expected = feedback_keys(loop, loop_feedback)
   374	    if missing != expected or unexpected_keys or skipped_keys:
   375	        raise ValueError(f"strict_init: pretrained load mismatch: missing={sorted(missing)} expected={sorted(expected)} "
   376	                         f"unexpected={list(unexpected_keys)} skipped={list(skipped_keys)}")
   377	
   378	
   379	def check_resume_ckpt(args):
   380	    """Our configs (strict_init) must auto-resume: upstream appends '_resume' to exp_name whenever
   381	    resume_ckpt is not None, which silently moves the output directory."""
   382	    if args.strict_init and getattr(args, 'resume_ckpt', None) is not None:
   383	        raise ValueError("resume_ckpt is set (adds '_resume' to the output dir). To resume, leave resume_ckpt "
   384	                         "unset and rerun the identical command: the latest checkpoint is found automatically.")
   385	
   386	
   387	def resume_event(step, resume_path, num_processes, local_batch_size, args):
   388	    return {"resumed_from_step": int(step), "resume_path": str(resume_path), "unix_time": time.time(),
   389	            "time": time.strftime('%Y-%m-%d %H:%M:%S %Z'), "num_processes": int(num_processes),
   390	            "local_batch_size": int(local_batch_size), "train_batch_size": args.train_batch_size,
   391	            "gradient_accumulation_steps": args.gradient_accumulation_steps,
   392	            "global_batch_per_optimizer_step": int(local_batch_size) * int(num_processes) * args.gradient_accumulation_steps}
   393	
   394	
   395	def step_log_terms(step_terms, reduce_mean):
   396	    """Mean of each logged term over this process's accumulation micro-batches, then over processes
   397	    (reduce_mean: one collective on a stacked, detached tensor; called on every rank)."""
   398	    keys = list(step_terms[0])
   399	    local = torch.stack([torch.stack([d[k].detach().float() for d in step_terms]).mean() for k in keys])
   400	    return dict(zip(keys, reduce_mean(local).tolist()))
   401	
   402	
   403	def check_loop_config(args):
   404	    """Fail loudly on inconsistent loop keys (train_feedback_only, loop_min_depth, placeholder ckpt)."""
   405	    if not 1 <= args.loop_min_depth <= args.loop_max_depth:
   406	        raise ValueError(f"need 1 <= loop_min_depth ({args.loop_min_depth}) <= loop_max_depth ({args.loop_max_depth})")
   407	    if args.loop_min_depth != 1 and not args.loop:
   408	        raise ValueError("loop_min_depth != 1 requires loop: true")
   409	    if args.train_feedback_only and not args.loop:
   410	        raise ValueError("train_feedback_only requires loop: true")
   411	    if args.train_feedback_only and args.loop_min_depth < 2:
   412	        raise ValueError("train_feedback_only requires loop_min_depth >= 2 (a 1-pass step has no trainable "
   413	                         "parameter in the graph)")
   414	    if PRETRAINED_PLACEHOLDER in str(getattr(args, 'pretrained_ckpt', '')):
   415	        raise ValueError(f"pretrained_ckpt is the placeholder {args.pretrained_ckpt!r}: pass "
   416	                         f"--set pretrained_ckpt=<control run clean weights> at launch")
   417	
   418	
   419	def freeze_all_but_feedback(model):
   420	    """train_feedback_only: only loop_fuse.* / loop_embed.* stay trainable."""
   421	    for n, p in model.named_parameters():
   422	        p.requires_grad_(n.startswith(FEEDBACK_PREFIXES))
   423	
   424	
   425	def optimizer_params(model, lr, loop_fuse_lr_mult=1.0, feedback_only=False):
   426	    """Parameters for the optimizer: model.parameters() exactly as upstream when the multiplier is 1,
   427	    else two groups with the feedback modules (loop_fuse.*, loop_embed.*) at lr * loop_fuse_lr_mult.
   428	    feedback_only: the feedback parameters only (one group at lr * loop_fuse_lr_mult)."""
   429	    if feedback_only:
   430	        fuse = [p for n, p in model.named_parameters() if n.startswith(FEEDBACK_PREFIXES)]
   431	        assert fuse, "train_feedback_only requires loop: true"
   432	        return [{'params': fuse, 'lr': lr * loop_fuse_lr_mult}]
   433	    if loop_fuse_lr_mult == 1.0:
   434	        return model.parameters()
   435	    fuse = [p for n, p in model.named_parameters() if n.startswith(FEEDBACK_PREFIXES)]
   436	    assert fuse, "loop_fuse_lr_mult != 1 requires loop: true"
   437	    rest = [p for n, p in model.named_parameters() if not n.startswith(FEEDBACK_PREFIXES)]
   438	    return [{'params': rest}, {'params': fuse, 'lr': lr * loop_fuse_lr_mult}]
   439	
   440	
   441	def main(config_path, overrides=()):
   442	    
   443	    
   444	    # Load configuration
   445	    import os
   446	    from argparse import Namespace
   447	    config = load_config(config_path)
   448	    for kv in overrides:  # --set key=value (value parsed as YAML)
   449	        k, v = kv.split('=', 1)
   450	        config[k] = yaml.safe_load(v)
   451	    for k, v in LOOPED_DEFAULTS.items():
   452	        config.setdefault(k, v)
   453	    assert config['loss_set'] in ('A', 'B', 'C'), config['loss_set']
   454	    args = Namespace(**config)
   455	    check_resume_ckpt(args)
   456	    check_loop_config(args)
   457	    args.report_to = normalize_report_to(getattr(args, "report_to", None))
   458	
   459	
   460	
   461	    if args.train_dataset_config is not None:
   462	        txt_paths, probs = load_dataset_config(args.train_dataset_config)
   463	        args.train_dataset_txt_paths_list = txt_paths
   464	        args.train_dataset_prob_paths_list = probs
   465	
   466	    weak_cond_strength_aelq = f'{args.weak_cond_strength_aelq_list[0]}-{args.weak_cond_strength_aelq_list[1]}'
   467	    cfg_param = f's{args.cfg_scale}-r{args.cfg_ratio}-wc{weak_cond_strength_aelq}'
   468	
   469	    if args.time_dist[0] == 'uniform':
   470	        td = 'uni'
   471	    elif args.time_dist[0] == 'lognorm':
   472	        td = f'ln_{args.time_dist[1]}_{args.time_dist[2]}'
   473	
   474	    resume = '_resume' if args.resume_ckpt is not None else ''
   475	
   476	    downsample_scale = 8
   477	    channel = 4 if args.ae_type == 'sd2' else 16
   478	    args.exp_name = (
   479	        f'ldit_distill_bs{args.train_batch_size*args.gradient_accumulation_steps:03d}'
   480	        f'_{args.ae_type}f{downsample_scale}c{channel}'
   481	        f'_size{args.resolution}'
   482	        f'_ps{args.patch_size}_psr1'
   483	        f'_d{args.dim}'
   484	        f'_b{args.depth}'
   485	        f'_h{args.num_heads}'
   486	        f'_uw{args.u_weight}'
   487	        f'_cfg{cfg_param}'
   488	        f'_ts{args.t_start}e{args.t_end}'
   489	        f'_edr{args.encdim_ratio}'
   490	        f'_td{td}'
   491	        f'_type{args.dataset_type}'
   492	        f'_dist{args.distill_type}'
   493	        f"{resume}"
   494	        f"{args.suffix}"
   495	    )
   496	
   497	                    
   498	    print(f'===> expname is {args.exp_name}')
   499	
   500	    args.output_dir = os.path.join(args.output_dir, args.exp_name)
   501	    if args.step_log and not os.path.isabs(args.step_log):
   502	        args.step_log = os.path.join(args.output_dir, args.step_log)
   503	    
   504	    logging_out_dir = Path(args.output_dir, args.logging_dir)
   505	    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=str(args.logging_dir))
   506	
   507	    accelerator = Accelerator(
   508	            gradient_accumulation_steps=args.gradient_accumulation_steps,
   509	            mixed_precision=args.mixed_precision,
   510	            log_with=args.report_to,
   511	            project_config=accelerator_project_config,
   512	            # feedback modules are unused on n_loops == 1 steps: let DDP tolerate it (same n_loops on every rank).
   513	            kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)] if args.loop else None,
   514	        )
   515	
   516	    print(f'===> choose {len(args.layer_dinov2b_list)} layer fea for CA.')
   517	    venc = load_dinov2(args, device=accelerator.device)
   518	    print('===> loading vision encoder')
   519	    checkpoint_dir = f"{args.output_dir}/checkpoints"  # Stores saved model checkpoints
   520	    if accelerator.is_main_process:
   521	        if args.output_dir is not None:
   522	            os.makedirs(args.output_dir, exist_ok=True)
   523	        
   524	        args_dict = vars(args)
   525	        # Save to a JSON file
   526	        json_dir = os.path.join(args.output_dir, "args.json")
   527	        with open(json_dir, 'w') as f:
   528	            json.dump(args_dict, f, indent=4)
   529	        # checkpoint_dir = f"{args.output_dir}/checkpoints"  # Stores saved model checkpoints
   530	        os.makedirs(checkpoint_dir, exist_ok=True)
   531	        logger = create_logger(args.output_dir)
   532	        logger.info(f"Experiment directory created at {args.output_dir}")
   533	
   534	        iqa_lpips = pyiqa.create_metric('lpips', device='cuda')
   535	        iqa_musiq = pyiqa.create_metric('musiq', device='cuda')
   536	            
   537	    if args.ae_type == "qwen":
   538	        from models.qwenimage_vae2d import AutoencoderKLQwenImage2D
   539	        model_ae = AutoencoderKLQwenImage2D.from_pretrained(args.ae_path)
   540	    elif args.ae_type == "sd2":
   541	        from diffusers import AutoencoderKL
   542	        model_ae = AutoencoderKL.from_pretrained(args.ae_path, subfolder="vae")
   543	
   544	    model_ae = model_ae.to(accelerator.device)
   545	    model_ae.eval()
   546	    
   547	    # If passed along, set the training seed now.
   548	    
   549	    
   550	    if accelerator.is_main_process:
   551	        if args.output_dir is not None:
   552	            os.makedirs(args.output_dir, exist_ok=True)
   553	    
   554	    base_channel = 4 if args.ae_type == 'sd2' else 16
   555	
   556	    # Teacher: multi-step flow matching, same architecture as student, no auxiliary_time_cond
   557	    model_tea = None if args.loss_set == 'A' else LightningDiT(
   558	        input_size=args.resolution // 8,
   559	        patch_size=args.patch_size,
   560	        in_channels=2*base_channel,
   561	        out_channels=base_channel,
   562	        hidden_size=args.dim,
   563	        depth=args.depth,
   564	        num_heads=args.num_heads,
   565	        mlp_ratio=args.mlp_ratio,
   566	        z_dims=args.enc_dim,
   567	        encdim_ratio=args.encdim_ratio,
   568	        auxiliary_time_cond=False,
   569	        use_qknorm=args.use_qknorm,
   570	        use_swiglu=args.use_swiglu,
   571	        use_rope=args.use_rope,
   572	        use_rmsnorm=args.use_rmsnorm,
   573	        wo_shift=args.wo_shift,
   574	        num_fused_layers=len(args.layer_dinov2b_list), 
   575	    )
   576	
   577	    tea_ckpt_path = getattr(args, 'teacher_ckpt', None)
   578	    if tea_ckpt_path is not None and model_tea is not None:
   579	        from safetensors.torch import load_file as _load_file
   580	        if tea_ckpt_path.endswith(".safetensors"):
   581	            tea_state_dict = _load_file(tea_ckpt_path)
   582	        else:
   583	            tea_state_dict = torch.load(tea_ckpt_path, map_location="cpu")
   584	        load_model_weights_with_interpolation(accelerator, model_tea, tea_state_dict, model_name="Teacher Model")
   585	        if accelerator.is_main_process:
   586	            print(f'=======> Loaded teacher weights from {tea_ckpt_path}')
   587	    
   588	    if model_tea is not None:
   589	        model_tea = model_tea.to(accelerator.device)
   590	        model_tea.eval()
   591	        requires_grad(model_tea, False)
   592	
   593	    if accelerator.is_main_process and model_tea is not None:
   594	        tea_total_params = sum(p.numel() for p in model_tea.parameters())
   595	        logger.info(f"===========> Teacher parameters: {tea_total_params} ({tea_total_params / 1e9:.3f} B)")
   596	
   597	    # Student: with auxiliary_time_cond
   598	    model = LightningDiT(
   599	        input_size=args.resolution // 8,
   600	        patch_size=args.patch_size,
   601	        in_channels=2*base_channel,
   602	        out_channels=base_channel,
   603	        hidden_size=args.dim,
   604	        depth=args.depth,
   605	        num_heads=args.num_heads,
   606	        mlp_ratio=args.mlp_ratio,
   607	        z_dims=args.enc_dim,
   608	        encdim_ratio=args.encdim_ratio,
   609	        auxiliary_time_cond=True,
   610	        use_qknorm=args.use_qknorm,
   611	        use_swiglu=args.use_swiglu,
   612	        use_rope=args.use_rope,
   613	        use_rmsnorm=args.use_rmsnorm,
   614	        wo_shift=args.wo_shift,
   615	        num_fused_layers=len(args.layer_dinov2b_list), 
   616	        loop_fuse=args.loop,
   617	        loop_state_norm=args.loop_state_norm,
   618	        loop_feedback=args.loop_feedback,
   619	        loop_grad_passes=args.loop_grad_passes,
   620	    )
   621	    if args.train_feedback_only:  # before the optimizer and the EMA copy are built
   622	        freeze_all_but_feedback(model)
   623	
   624	    # Sets A/C: frozen light decoder (as in inference_vosr_onestep.py) and LPIPS-VGG loss.
   625	    # Built before set_seed, so their init-time RNG draws do not affect data/noise pairing.
   626	    decode_fn = lpips_loss_fn = None
   627	    if args.loss_set in ('A', 'C'):
   628	        assert args.ae_type == 'sd2', "loss sets A/C use the SD2 light decoder"
   629	        from models.light_decoder import LightDecoder
   630	        lw_ckpt = torch.load(getattr(args, 'lwdecoder_path', 'preset/ckpts/sd21_lwdecoder.pth'), map_location="cpu")
   631	        dec_config = lw_ckpt["config"]
   632	        light_decoder = LightDecoder(
   633	            in_channels=dec_config["in_channels"],
   634	            out_channels=dec_config["out_channels"],
   635	            block_out_channels=tuple(dec_config["block_out_channels"]),
   636	            layers_per_block=dec_config["layers_per_block"],
   637	        )
   638	        light_decoder.load_state_dict(lw_ckpt["model_state_dict"])
   639	        light_decoder = light_decoder.to(accelerator.device).eval()
   640	        requires_grad(light_decoder, False)
   641	        ae_scaling_factor = model_ae.config.scaling_factor
   642	        decode_fn = lambda zl: light_decoder(zl / ae_scaling_factor)  # same as tiled_vae.decode_latent, without clamp
   643	        lpips_loss_fn = pyiqa.create_metric('lpips-vgg', device=accelerator.device, as_loss=True)
   644	        lpips_loss_fn.eval()
   645	        requires_grad(lpips_loss_fn, False)
   646	
   647	    total_params = sum(p.numel() for p in model.parameters())
   648	    total_params_in_billion = total_params / 1e9
   649	    if accelerator.is_main_process:
   650	        logger.info(f"===========> Student parameters: {total_params} ({total_params_in_billion:.3f} B)")
   651	
   652	    model.train()
   653	
   654	    def unwrap_model(model):
   655	        model = accelerator.unwrap_model(model)
   656	        return model
   657	
   658	    # Optimizer creation
   659	    params_to_optimize = optimizer_params(model, args.learning_rate, args.loop_fuse_lr_mult, args.train_feedback_only)
   660	
   661	    if args.use_8bit_adam:
   662	        try:
   663	            import bitsandbytes as bnb
   664	        except ImportError:
   665	            raise ImportError(
   666	                "To use 8-bit Adam, please install the bitsandbytes library: `pip install bitsandbytes`."
   667	            )
   668	
   669	        optimizer_class = bnb.optim.AdamW8bit
   670	    else:
   671	        optimizer_class = torch.optim.AdamW
   672	
   673	    optimizer = optimizer_class(
   674	            params_to_optimize,
   675	            lr=args.learning_rate,
   676	            betas=(args.adam_beta1, args.adam_beta2),
   677	            weight_decay=args.adam_weight_decay,
   678	            eps=args.adam_epsilon,
   679	        )
   680	
   681	    lr_scheduler = get_scheduler(
   682	        args.lr_scheduler,
   683	        optimizer=optimizer,
   684	        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
   685	        num_training_steps=args.max_train_steps * accelerator.num_processes,
   686	        num_cycles=args.lr_num_cycles,
   687	        # power=args.lr_power,
   688	    )
   689	
   690	    weight_dtype = torch.float32
   691	    if accelerator.mixed_precision == "fp16":
   692	        weight_dtype = torch.float16
   693	    elif accelerator.mixed_precision == "bf16":
   694	        weight_dtype = torch.bfloat16
   695	
   696	    degradation = RealESRGAN_degradation('params_realsr.yml', device=accelerator.device)
   697	    
   698	
   699	    global_step = 0
   700	
   701	    resume_path, current_step = find_latest_checkpoint(args)
   702	    
   703	    if args.seed is not None:
   704	        seed_to_use = args.seed + current_step
   705	        set_seed(seed_to_use)
   706	        if accelerator.is_main_process:
   707	            logger.info(f"Seed set to {seed_to_use} (Base {args.seed} + Step {current_step})")
   708	    
   709	    local_batch_size = int(args.train_batch_size // accelerator.num_processes)
   710	    
   711	    if accelerator.is_main_process:
   712	        logger.info(f"===========> Batch Size Debug Info (DDP):")
   713	        logger.info(f"  args.train_batch_size (global) = {args.train_batch_size}")
   714	        logger.info(f"  accelerator.num_processes (total GPUs) = {accelerator.num_processes}")
   715	        logger.info(f"  local_batch_size (per GPU) = {local_batch_size}")
   716	        logger.info(f"  gradient_accumulation_steps = {args.gradient_accumulation_steps}")
   717	        logger.info(f"  Effective batch size per GPU = {local_batch_size * args.gradient_accumulation_steps}")
   718	        logger.info(f"  Total effective batch size = {local_batch_size * accelerator.num_processes * args.gradient_accumulation_steps}")
   719	        logger.info(f"  Expected total batch size = {args.train_batch_size * args.gradient_accumulation_steps}")
   720	        if local_batch_size * accelerator.num_processes * args.gradient_accumulation_steps != args.train_batch_size * args.gradient_accumulation_steps:
   820	        if args.use_ema:
   821	            if accelerator.is_main_process:
   822	                print("=======> Re-initializing EMA from loaded model weights")
   823	            ema.load_state_dict(unwrapped_model.state_dict())
   824	
   825	        global_step = 0
   826	        if accelerator.is_main_process:
   827	            print("=======> Optimizer and Scheduler reset. Global step set to 0.")
   828	    else:
   829	        global_step = 0
   830	        
   831	    if accelerator.is_main_process and args.report_to is not None:
   832	        tracker_config = vars(copy.deepcopy(args))
   833	        
   834	        for key, value in tracker_config.items():
   835	            if isinstance(value, list):
   836	                tracker_config[key] = str(value)
   837	
   838	        init_kwargs = {}
   839	        if report_to_wandb(args.report_to):
   840	            wandb_id_file = os.path.join(args.output_dir, "wandb_id.txt")
   841	            wandb_id = None
   842	
   843	            if os.path.exists(wandb_id_file):
   844	                with open(wandb_id_file, 'r') as f:
   845	                    wandb_id = f.read().strip()
   846	                print(f"=======> Resuming WandB run with ID: {wandb_id}")
   847	
   848	            if wandb_id is None or wandb_id == "":
   849	                import uuid
   850	                wandb_id = uuid.uuid4().hex
   851	                os.makedirs(args.output_dir, exist_ok=True)
   852	                with open(wandb_id_file, 'w') as f:
   853	                    f.write(wandb_id)
   854	                print(f"=======> Created new WandB run with ID: {wandb_id}")
   855	
   856	            init_kwargs["wandb"] = {
   857	                "name": f"{args.exp_name}",
   858	                "dir": args.output_dir,
   859	                "id": wandb_id,
   860	                "resume": "allow"
   861	            }
   862	
   863	        accelerator.init_trackers(
   864	            project_name=args.tracker_project_name, 
   865	            config=tracker_config,
   866	            init_kwargs=init_kwargs,
   867	        )
   868	
   869	    # Train!
   870	    total_batch_size = args.train_batch_size 
   871	    if accelerator.is_main_process:
   872	        logger.info("***** Running training *****")
   873	        logger.info(f"  Instantaneous batch size per device = {local_batch_size}")
   874	        logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
   875	        logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
   876	        logger.info(f"  Total optimization steps = {args.max_train_steps}")
   877	        logger.info(f"  Number of processes (GPUs) = {accelerator.num_processes}")
   878	        logger.info(f"  Number of nodes = {accelerator.num_processes // 8 if accelerator.num_processes >= 8 else 1} (assuming 8 GPUs per node)")
   879	        logger.info(f"  Distributed type = {accelerator.distributed_type}")
   880	        logger.info(f"  ⚠️ DDP uses all-reduce for gradient synchronization")
   881	        logger.info(f"  ⚠️ If communication bandwidth is high, communication time can be hidden by computation")
   882	        logger.info(f" EXP = {args.exp_name}")
   883	    # Training variables
   884	    # global_step = 0
   885	    losses = 0.0
   886	    mse_losses = 0.0
   887	
   888	    # initial_global_step = 0
   889	    initial_global_step = global_step 
   890	
   891	    # Training loop
   892	    progress_bar = tqdm(
   893	        range(0, args.max_train_steps),
   894	        initial=initial_global_step,
   895	        desc="Steps",
   896	        # Only show the progress bar once on each machine.
   897	        disable=not accelerator.is_local_main_process,
   898	    )
   899	    progress_bar.set_description("Training")
   900	    epoch = 0
   901	    unwrapped_model_ae = accelerator.unwrap_model(model_ae)
   902	    
   903	    
   904	    unwrapped_venc = accelerator.unwrap_model(venc)
   905	    if args.ae_type == "qwen":
   906	        latents_mean = (
   907	            torch.tensor(unwrapped_model_ae.config.latents_mean)
   908	            .view(1, unwrapped_model_ae.config.z_dim, 1, 1)
   909	            .to(unwrapped_model_ae.device, unwrapped_model_ae.dtype)
   910	        )
   911	        latents_std = 1.0 / torch.tensor(unwrapped_model_ae.config.latents_std).view(1, unwrapped_model_ae.config.z_dim, 1, 1).to(
   912	            unwrapped_model_ae.device, unwrapped_model_ae.dtype
   913	        )
   914	
   915	    gc.disable()
   916	    step_terms, step_t0 = [], time.time()
   917	    
   918	    while global_step < args.max_train_steps:
   919	        epoch += 1
   920	        
   921	        if epoch > 1:
   922	            gc.collect()
   923	            torch.cuda.empty_cache()
   924	            
   925	        for batch in train_dataloader:
   926	
   927	            hq = batch["hq"].to(accelerator.device, non_blocking=True)
   928	            with torch.no_grad():
   929	                _, lq = degradation.degrade_process(hq, resize_bak=True)
   930	                hq, lq = hq*2-1, lq*2-1
   931	
   932	            with torch.no_grad():
   933	                with accelerator.autocast():
   934	                    raw_image = (0.5*lq + 0.5)*255 
   935	                    raw_image_ = preprocess_raw_image(raw_image, args)
   936	                    features, x_norm = unwrapped_venc.forward_with_features(raw_image_)
   937	                    z = [v for k, v in features.items() if k.startswith('layer_')]
   938	                    z[-1] = x_norm
   939	                    z = [z[i] for i in args.layer_dinov2b_list]
   940	                    
   941	            with accelerator.accumulate(model):
   942	                if global_step >= args.max_train_steps:
   943	                    break
   944	                    
   945	                hq_pix = hq  # ground-truth pixels in [-1, 1] (loss sets A/C)
   946	                n_loops = sample_n_loops(args.seed or 0, global_step, args.loop_max_depth, args.loop_min_depth) if args.loop else 1
   947	                with torch.no_grad():
   948	                    combined = torch.cat([lq, hq], dim=0)
   949	                    if args.ae_type == 'qwen':
   950	                        combined_latent = (unwrapped_model_ae.encode(combined).latent_dist.sample() - latents_mean) * latents_std
   951	                    elif args.ae_type == 'sd2':
   952	                        combined_latent = unwrapped_model_ae.encode(combined.to(unwrapped_model_ae.dtype)).latent_dist.sample() * unwrapped_model_ae.config.scaling_factor
   953	                    lq, hq = combined_latent.chunk(2, dim=0)
   954	                
   955	                terms = {}
   956	                with accelerator.autocast():
   957	                    if args.loss_set == 'A':
   958	                        loss, terms = vosr.loss_recon_onestep(model, lq, z, hq_pix, decode_fn, lpips_loss_fn, n_loops=n_loops)
   959	                        loss_backward = loss
   960	                    elif args.loss_set == 'C':
   961	                        assert args.distill_type == 'rcgm'
   962	                        loss, loss_backward, terms = vosr.loss_set_c(model, lq, hq, z, model_tea, hq_pix, decode_fn, lpips_loss_fn,
   963	                                                                     n_loops=n_loops, lambda_recon=args.lambda_recon)
   964	                    elif args.distill_type == 'shortcut':
   965	                        assert not args.loop, "looping is implemented for the rcgm loss only"
   966	                        loss, loss_backward = vosr.loss_fm_distill_shortcut_improved(model, lq, hq, z, model_tea=model_tea)
   967	                    elif args.distill_type == 'rcgm':
   968	                        loss, loss_backward, terms = vosr.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea,
   969	                                                                                         n_loops=n_loops, return_terms=True)
   970	                    else:
   971	                        raise ValueError(f"Invalid distill type: {args.distill_type}")
   972	                if args.step_log:
   973	                    step_terms.append({"loss": loss.detach(), **terms})
   974	
   975	                # Backward and optimize
   976	                accelerator.backward(loss_backward)
   977	                
   978	                if accelerator.sync_gradients and args.max_grad_norm > 0:
   979	                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
   980	                
   981	                optimizer.step()
   982	                optimizer.zero_grad(set_to_none=True)
   983	
   984	                if accelerator.sync_gradients:
   985	                    update_ema(ema, accelerator.unwrap_model(model), args.ema_decay)
   986	                    # update_ema(ema, model)
   987	                
   988	            # Checks if the accelerator has performed an optimization step behind the scenes
   989	            if accelerator.sync_gradients:
   990	                lr_scheduler.step()              
   991	                progress_bar.update(1)
   992	                if args.step_log:  # every rank joins the reduction; the main process writes
   993	                    terms_mean = step_log_terms(step_terms, lambda t: accelerator.reduce(t, reduction="mean"))
   994	                if args.step_log and accelerator.is_main_process:
   995	                    rec = {"step": global_step, "n_loops": n_loops, **terms_mean}
   996	                    now = time.time()
   997	                    rec["sec_per_step"] = now - step_t0
   998	                    rec["max_mem_alloc_gb"] = torch.cuda.max_memory_allocated() / 2**30
   999	                    with open(args.step_log, "a") as f:
  1000	                        f.write(json.dumps(rec) + "\n")
  1001	                    step_t0 = now
  1002	                step_terms = []
  1003	                global_step += 1
  1004	                if global_step % args.checkpointing_steps == 0 and global_step > 0:
  1005	                    accelerator.wait_for_everyone()
  1006	                    gc.collect()
  1007	                    torch.cuda.empty_cache()
  1008	                    ckpt_dir = f"{checkpoint_dir}/checkpoint-{global_step:08d}"
  1009	                    
  1010	                    if args.save_full_state:

exec
/bin/bash -lc "git show 1f8aea1:train_vosr_distill.py | nl -ba | sed -n '340,530p'; git show 1f8aea1:train_vosr_distill.py | nl -ba | sed -n '720,835p'; git show 1f8aea1:eval_looped.py | nl -ba | sed -n '1,300p'; git show 1f8aea1:looped_eval/pipeline.py | nl -ba | sed -n '1,260p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   340	            txt_paths.append(dataset_path)
   341	            probs.append(repeat)
   342	    return txt_paths, probs
   343	
   344	
   345	LOOPED_DEFAULTS = dict(loss_set='B', loop=False, loop_max_depth=4, lambda_recon=0.5,
   346	                       inloop_eval=True, step_log=None, save_full_state=True,
   347	                       loop_state_norm='none', loop_fuse_lr_mult=1.0, strict_init=False, loop_feedback='hidden',
   348	                       train_feedback_only=False, loop_min_depth=1, loop_grad_passes=1)
   349	PRETRAINED_PLACEHOLDER = '__SET_AT_LAUNCH__'  # configs whose pretrained_ckpt must come from --set
   350	
   351	ROPE_BUFFERS = {'feat_rope.freqs_cos', 'feat_rope.freqs_sin'}  # skipped by the loader on purpose
   352	
   353	
   354	FEEDBACK_PREFIXES = ('loop_fuse.', 'loop_embed.')  # parameters of the loop feedback modules
   355	
   356	
   357	def feedback_keys(loop, loop_feedback='hidden'):
   358	    """State-dict keys of the feedback modules a student built with (loop, loop_feedback) has."""
   359	    if not loop:
   360	        return set()
   361	    keys = set()
   362	    if loop_feedback in ('hidden', 'both'):
   363	        keys |= {'loop_fuse.weight', 'loop_fuse.bias'}
   364	    if loop_feedback in ('hq', 'both'):
   365	        keys |= {'loop_embed.proj.weight', 'loop_embed.proj.bias'}
   366	    return keys
   367	
   368	
   369	def check_strict_init(missing_keys, unexpected_keys, skipped_keys, loop, loop_feedback='hidden'):
   370	    """strict_init: a looped student misses exactly its feedback modules' keys, a control misses
   371	    nothing (rope buffers excluded); no unexpected or skipped keys in either case."""
   372	    missing = set(missing_keys) - ROPE_BUFFERS
   373	    expected = feedback_keys(loop, loop_feedback)
   374	    if missing != expected or unexpected_keys or skipped_keys:
   375	        raise ValueError(f"strict_init: pretrained load mismatch: missing={sorted(missing)} expected={sorted(expected)} "
   376	                         f"unexpected={list(unexpected_keys)} skipped={list(skipped_keys)}")
   377	
   378	
   379	def check_resume_ckpt(args):
   380	    """Our configs (strict_init) must auto-resume: upstream appends '_resume' to exp_name whenever
   381	    resume_ckpt is not None, which silently moves the output directory."""
   382	    if args.strict_init and getattr(args, 'resume_ckpt', None) is not None:
   383	        raise ValueError("resume_ckpt is set (adds '_resume' to the output dir). To resume, leave resume_ckpt "
   384	                         "unset and rerun the identical command: the latest checkpoint is found automatically.")
   385	
   386	
   387	def resume_event(step, resume_path, num_processes, local_batch_size, args):
   388	    return {"resumed_from_step": int(step), "resume_path": str(resume_path), "unix_time": time.time(),
   389	            "time": time.strftime('%Y-%m-%d %H:%M:%S %Z'), "num_processes": int(num_processes),
   390	            "local_batch_size": int(local_batch_size), "train_batch_size": args.train_batch_size,
   391	            "gradient_accumulation_steps": args.gradient_accumulation_steps,
   392	            "global_batch_per_optimizer_step": int(local_batch_size) * int(num_processes) * args.gradient_accumulation_steps}
   393	
   394	
   395	def step_log_terms(step_terms, reduce_mean):
   396	    """Mean of each logged term over this process's accumulation micro-batches, then over processes
   397	    (reduce_mean: one collective on a stacked, detached tensor; called on every rank)."""
   398	    keys = list(step_terms[0])
   399	    local = torch.stack([torch.stack([d[k].detach().float() for d in step_terms]).mean() for k in keys])
   400	    return dict(zip(keys, reduce_mean(local).tolist()))
   401	
   402	
   403	def check_loop_config(args):
   404	    """Fail loudly on inconsistent loop keys (train_feedback_only, loop_min_depth, placeholder ckpt)."""
   405	    if not 1 <= args.loop_min_depth <= args.loop_max_depth:
   406	        raise ValueError(f"need 1 <= loop_min_depth ({args.loop_min_depth}) <= loop_max_depth ({args.loop_max_depth})")
   407	    if args.loop_min_depth != 1 and not args.loop:
   408	        raise ValueError("loop_min_depth != 1 requires loop: true")
   409	    if args.train_feedback_only and not args.loop:
   410	        raise ValueError("train_feedback_only requires loop: true")
   411	    if args.train_feedback_only and args.loop_min_depth < 2:
   412	        raise ValueError("train_feedback_only requires loop_min_depth >= 2 (a 1-pass step has no trainable "
   413	                         "parameter in the graph)")
   414	    if PRETRAINED_PLACEHOLDER in str(getattr(args, 'pretrained_ckpt', '')):
   415	        raise ValueError(f"pretrained_ckpt is the placeholder {args.pretrained_ckpt!r}: pass "
   416	                         f"--set pretrained_ckpt=<control run clean weights> at launch")
   417	
   418	
   419	def freeze_all_but_feedback(model):
   420	    """train_feedback_only: only loop_fuse.* / loop_embed.* stay trainable."""
   421	    for n, p in model.named_parameters():
   422	        p.requires_grad_(n.startswith(FEEDBACK_PREFIXES))
   423	
   424	
   425	def optimizer_params(model, lr, loop_fuse_lr_mult=1.0, feedback_only=False):
   426	    """Parameters for the optimizer: model.parameters() exactly as upstream when the multiplier is 1,
   427	    else two groups with the feedback modules (loop_fuse.*, loop_embed.*) at lr * loop_fuse_lr_mult.
   428	    feedback_only: the feedback parameters only (one group at lr * loop_fuse_lr_mult)."""
   429	    if feedback_only:
   430	        fuse = [p for n, p in model.named_parameters() if n.startswith(FEEDBACK_PREFIXES)]
   431	        assert fuse, "train_feedback_only requires loop: true"
   432	        return [{'params': fuse, 'lr': lr * loop_fuse_lr_mult}]
   433	    if loop_fuse_lr_mult == 1.0:
   434	        return model.parameters()
   435	    fuse = [p for n, p in model.named_parameters() if n.startswith(FEEDBACK_PREFIXES)]
   436	    assert fuse, "loop_fuse_lr_mult != 1 requires loop: true"
   437	    rest = [p for n, p in model.named_parameters() if not n.startswith(FEEDBACK_PREFIXES)]
   438	    return [{'params': rest}, {'params': fuse, 'lr': lr * loop_fuse_lr_mult}]
   439	
   440	
   441	def main(config_path, overrides=()):
   442	    
   443	    
   444	    # Load configuration
   445	    import os
   446	    from argparse import Namespace
   447	    config = load_config(config_path)
   448	    for kv in overrides:  # --set key=value (value parsed as YAML)
   449	        k, v = kv.split('=', 1)
   450	        config[k] = yaml.safe_load(v)
   451	    for k, v in LOOPED_DEFAULTS.items():
   452	        config.setdefault(k, v)
   453	    assert config['loss_set'] in ('A', 'B', 'C'), config['loss_set']
   454	    args = Namespace(**config)
   455	    check_resume_ckpt(args)
   456	    check_loop_config(args)
   457	    args.report_to = normalize_report_to(getattr(args, "report_to", None))
   458	
   459	
   460	
   461	    if args.train_dataset_config is not None:
   462	        txt_paths, probs = load_dataset_config(args.train_dataset_config)
   463	        args.train_dataset_txt_paths_list = txt_paths
   464	        args.train_dataset_prob_paths_list = probs
   465	
   466	    weak_cond_strength_aelq = f'{args.weak_cond_strength_aelq_list[0]}-{args.weak_cond_strength_aelq_list[1]}'
   467	    cfg_param = f's{args.cfg_scale}-r{args.cfg_ratio}-wc{weak_cond_strength_aelq}'
   468	
   469	    if args.time_dist[0] == 'uniform':
   470	        td = 'uni'
   471	    elif args.time_dist[0] == 'lognorm':
   472	        td = f'ln_{args.time_dist[1]}_{args.time_dist[2]}'
   473	
   474	    resume = '_resume' if args.resume_ckpt is not None else ''
   475	
   476	    downsample_scale = 8
   477	    channel = 4 if args.ae_type == 'sd2' else 16
   478	    args.exp_name = (
   479	        f'ldit_distill_bs{args.train_batch_size*args.gradient_accumulation_steps:03d}'
   480	        f'_{args.ae_type}f{downsample_scale}c{channel}'
   481	        f'_size{args.resolution}'
   482	        f'_ps{args.patch_size}_psr1'
   483	        f'_d{args.dim}'
   484	        f'_b{args.depth}'
   485	        f'_h{args.num_heads}'
   486	        f'_uw{args.u_weight}'
   487	        f'_cfg{cfg_param}'
   488	        f'_ts{args.t_start}e{args.t_end}'
   489	        f'_edr{args.encdim_ratio}'
   490	        f'_td{td}'
   491	        f'_type{args.dataset_type}'
   492	        f'_dist{args.distill_type}'
   493	        f"{resume}"
   494	        f"{args.suffix}"
   495	    )
   496	
   497	                    
   498	    print(f'===> expname is {args.exp_name}')
   499	
   500	    args.output_dir = os.path.join(args.output_dir, args.exp_name)
   501	    if args.step_log and not os.path.isabs(args.step_log):
   502	        args.step_log = os.path.join(args.output_dir, args.step_log)
   503	    
   504	    logging_out_dir = Path(args.output_dir, args.logging_dir)
   505	    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=str(args.logging_dir))
   506	
   507	    accelerator = Accelerator(
   508	            gradient_accumulation_steps=args.gradient_accumulation_steps,
   509	            mixed_precision=args.mixed_precision,
   510	            log_with=args.report_to,
   511	            project_config=accelerator_project_config,
   512	            # feedback modules are unused on n_loops == 1 steps: let DDP tolerate it (same n_loops on every rank).
   513	            kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)] if args.loop else None,
   514	        )
   515	
   516	    print(f'===> choose {len(args.layer_dinov2b_list)} layer fea for CA.')
   517	    venc = load_dinov2(args, device=accelerator.device)
   518	    print('===> loading vision encoder')
   519	    checkpoint_dir = f"{args.output_dir}/checkpoints"  # Stores saved model checkpoints
   520	    if accelerator.is_main_process:
   521	        if args.output_dir is not None:
   522	            os.makedirs(args.output_dir, exist_ok=True)
   523	        
   524	        args_dict = vars(args)
   525	        # Save to a JSON file
   526	        json_dir = os.path.join(args.output_dir, "args.json")
   527	        with open(json_dir, 'w') as f:
   528	            json.dump(args_dict, f, indent=4)
   529	        # checkpoint_dir = f"{args.output_dir}/checkpoints"  # Stores saved model checkpoints
   530	        os.makedirs(checkpoint_dir, exist_ok=True)
   720	        if local_batch_size * accelerator.num_processes * args.gradient_accumulation_steps != args.train_batch_size * args.gradient_accumulation_steps:
   721	            logger.warning(f"  ⚠️ WARNING: Batch size mismatch! This may cause training issues.")
   722	    
   723	    num_workers = args.dataloader_num_workers
   724	    prefetch_factor = 4 if args.dataloader_num_workers > 0 else None
   725	    
   726	    # Create dataset
   727	    if args.dataset_type == 'txt':
   728	        train_dataset = TxtPairDataset(split='train', args=args)
   729	        train_dataloader = DataLoader(
   730	            train_dataset,
   731	            batch_size=local_batch_size,
   732	            shuffle=True,
   733	            num_workers=num_workers,
   734	            pin_memory=True,
   735	            drop_last=True,
   736	            persistent_workers=True if num_workers > 0 else False,
   737	            prefetch_factor=prefetch_factor
   738	        )
   739	    elif args.dataset_type == 'webdataset':
   740	        from dataloaders.realsr_dataset import build_webdataset_pipeline
   741	        train_dataset = build_webdataset_pipeline(args, split='train')
   742	        
   743	        train_dataloader = DataLoader(
   744	            train_dataset,
   745	            batch_size=local_batch_size,
   746	            shuffle=False,  # IterableDataset
   747	            num_workers=args.dataloader_num_workers,
   748	            pin_memory=True,
   749	            drop_last=True,
   750	            persistent_workers=True if args.dataloader_num_workers > 0 else False,
   751	            prefetch_factor=4,
   752	            collate_fn=filter_collate_fn,
   753	        )
   754	    
   755	    
   756	
   757	    if accelerator.is_main_process:
   758	        # logger.info(f"Dataset contains {len(train_dataset):,} images")
   759	        to_tensor = transforms.ToTensor()             # [0,1]
   760	        to_pil    = transforms.ToPILImage()
   761	
   762	
   763	    vosr = VOSR(
   764	        u_weight=args.u_weight,
   765	        time_dist=args.time_dist,
   766	        cfg_ratio=args.cfg_ratio,
   767	        cfg_scale=args.cfg_scale,
   768	        interp_type=args.interp_type,
   769	        a=args.a,
   770	        b=args.b,
   771	        accelerator=accelerator,
   772	        t_start=args.t_start,
   773	        t_end=args.t_end,
   774	        args=args
   775	    )
   776	    
   777	
   778	    if args.use_ema:
   779	        ema = copy.deepcopy(model)
   780	        ema = ema.to(accelerator.device)
   781	        requires_grad(ema, False)
   782	        ema.eval()
   783	        accelerator.register_for_checkpointing(ema)
   784	
   785	    model, model_ae, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
   786	        model, model_ae, optimizer, train_dataloader, lr_scheduler
   787	    )
   788	
   789	    
   790	    
   791	    if resume_path:
   792	        global_step = current_step
   793	        if accelerator.is_main_process:
   794	            logger.info(f"Loading state from {resume_path}")
   795	        accelerator.load_state(resume_path)
   796	        if accelerator.is_main_process:
   797	            # Resume restarts the shuffled DataLoader / worker crop streams: the run is no longer
   798	            # sample-paired with its partner from this step on. Record it for the analysis.
   799	            with open(os.path.join(args.output_dir, "resume_events.jsonl"), "a") as f:
   800	                f.write(json.dumps(resume_event(current_step, resume_path, accelerator.num_processes, local_batch_size, args)) + "\n")
   801	            logger.warning(f"RESUMED at step {current_step}: data order/crops restart, so loop/control pairing is lost "
   802	                           f"from here (logged to resume_events.jsonl)")
   803	    elif args.pretrained_ckpt:
   804	        pretrained_path = args.pretrained_ckpt
   805	        if accelerator.is_main_process:
   806	            print(f'=======> Loading pretrained weights from {pretrained_path}')
   807	        
   808	        from safetensors.torch import load_file
   809	
   810	        if pretrained_path.endswith(".safetensors"):
   811	            state_dict = load_file(pretrained_path)
   812	        else:
   813	            state_dict = torch.load(pretrained_path, map_location="cpu")
   814	
   815	        unwrapped_model = accelerator.unwrap_model(model)
   816	        load_msg, skipped_keys = load_model_weights_with_interpolation(accelerator, unwrapped_model, state_dict, model_name="Main Model")
   817	        if args.strict_init:  # off by default: upstream configs load ms weights into the student (r_embedder missing)
   818	            check_strict_init(load_msg.missing_keys, load_msg.unexpected_keys, skipped_keys, args.loop, args.loop_feedback)
   819	
   820	        if args.use_ema:
   821	            if accelerator.is_main_process:
   822	                print("=======> Re-initializing EMA from loaded model weights")
   823	            ema.load_state_dict(unwrapped_model.state_dict())
   824	
   825	        global_step = 0
   826	        if accelerator.is_main_process:
   827	            print("=======> Optimizer and Scheduler reset. Global step set to 0.")
   828	    else:
   829	        global_step = 0
   830	        
   831	    if accelerator.is_main_process and args.report_to is not None:
   832	        tracker_config = vars(copy.deepcopy(args))
   833	        
   834	        for key, value in tracker_config.items():
   835	            if isinstance(value, list):
     1	"""Looped VOSR evaluation: fixed-noise inference + in-memory metrics, resumable per unit.
     2	
     3	A unit is (checkpoint tag, dataset, seed, n_steps, n_loops, colour fix). Each finished unit has
     4	  <out_dir>/<tag>/<dataset>/<unit>.jsonl         one row per image
     5	  <out_dir>/<tag>/<dataset>/<unit>.summary.json  means + cost + manifest (written last = done marker)
     6	Both are written atomically. A unit whose summary exists is skipped only if its manifest (weights
     7	SHA-256, args.json SHA-256, dataset pair-list fingerprint, every output-affecting option, batch
     8	size and save_images; see COMPARED) equals the current one; any mismatch is an error. Summaries without a manifest (written before manifests
     9	existed) are "legacy" and are skipped only with --accept_legacy. Metric and diagnostic values must
    10	be finite, otherwise the unit fails and nothing is written.
    11	
    12	Example (released student, RealSR + ScreenSR, locked colour fix, three seeds):
    13	  CUDA_VISIBLE_DEVICES=6 python eval_looped.py --ckpt preset/ckpts/VOSR_0.5B_os --datasets realsr screensr
    14	"""
    15	import argparse
    16	import hashlib
    17	import json
    18	import math
    19	import os
    20	import time
    21	
    22	import numpy as np
    23	import torch
    24	from PIL import Image
    25	
    26	from looped_eval.pipeline import Pipeline, resolve_checkpoint, to_uint8, color_fix, COLOR_FIXES, backbone_check
    27	from looped_eval.data import DATASETS, dataset_pairs
    28	from looped_eval.noise import batch_noise, __doc__ as NOISE_DOC
    29	from looped_eval.metrics import Metrics, EVERY_SEED, FIRST_SEED_ONLY
    30	from looped_eval.mech import per_image_records, pixel_records, flat_values, mean_structure
    31	from looped_eval.text_regions import instances_for, polygon_mask, token_coverage
    32	
    33	
    34	def unit_name(seed, n_steps, n_loops, cf, limit=None):
    35	    return f'seed{seed}_steps{n_steps}_loops{n_loops}_{cf}' + (f'_first{limit}' if limit else '')
    36	
    37	
    38	def atomic_write(path, text):
    39	    tmp = f'{path}.tmp{os.getpid()}'
    40	    with open(tmp, 'w') as f:
    41	        f.write(text)
    42	    os.replace(tmp, path)
    43	
    44	
    45	def file_sha256(path, _cache={}):
    46	    st = os.stat(path)
    47	    key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)  # hash each file version once
    48	    if key not in _cache:
    49	        h = hashlib.sha256()
    50	        with open(path, 'rb') as f:
    51	            for chunk in iter(lambda: f.read(1 << 24), b''):
    52	                h.update(chunk)
    53	        _cache[key] = h.hexdigest()
    54	    return _cache[key]
    55	
    56	
    57	def pairs_fingerprint(pairs, scale):
    58	    return hashlib.sha256(json.dumps([scale, pairs]).encode()).hexdigest()
    59	
    60	
    61	MANIFEST_VERSION = 2
    62	# Compared before a finished unit is skipped. Content hashes, not paths, identify the checkpoint,
    63	# args.json and pair list (paths are recorded as realpaths for information only). batch_size is
    64	# compared because the summary's latency/peak memory depend on it; save_images because raising
    65	# it on a finished unit would otherwise silently save nothing.
    66	COMPARED = ['weights_sha256', 'args_json_sha256', 'dataset', 'pairs_sha256', 'n_images', 'scale',
    67	            'limit', 'seed', 'n_steps', 'n_loops', 'color_fix', 'metrics', 'diagnostics', 'noise',
    68	            'batch_size', 'save_images', 'pixel_diagnostics']
    69	# Value assumed for a compared key that an older manifest does not have.
    70	MANIFEST_DEFAULTS = {'pixel_diagnostics': 0}
    71	# 'diagnostics' in the manifest: False, or the version of the diagnostic record set. Version 1
    72	# (recorded as True) had rel_dh/rel_du only; version 2 adds looped_eval.mech's records, so a
    73	# version-1 unit asked for again with --diagnostics fails loudly instead of being skipped.
    74	DIAGNOSTICS_VERSION = 2
    75	
    76	
    77	def unit_manifest(a, weight_path, args_json, dataset, pairs, scale, seed, n_steps, n_loops, cf):
    78	    """Everything that determines a unit's recorded numbers and outputs."""
    79	    return {
    80	        'manifest_version': MANIFEST_VERSION,
    81	        'weights': os.path.realpath(weight_path), 'weights_sha256': file_sha256(weight_path),
    82	        'args_json': os.path.realpath(args_json), 'args_json_sha256': file_sha256(args_json),
    83	        'dataset': dataset, 'pairs_sha256': pairs_fingerprint(pairs, scale), 'n_images': len(pairs),
    84	        'scale': scale, 'limit': a.limit, 'seed': seed, 'n_steps': n_steps, 'n_loops': n_loops,
    85	        'color_fix': cf, 'metrics': EVERY_SEED + (FIRST_SEED_ONLY if seed == a.nr_extra_seed else []),
    86	        'diagnostics': DIAGNOSTICS_VERSION if (a.diagnostics and n_loops > 1) else False,
    87	        'pixel_diagnostics': a.pixel_diagnostics if (a.diagnostics and n_loops > 1) else 0,
    88	        'noise': NOISE_DOC.strip(),
    89	        'batch_size': a.batch_size, 'save_images': a.save_images if seed == 0 else 0,
    90	        'backbone_check': a.backbone_check,  # recorded, not compared (does not change outputs)
    91	    }
    92	
    93	
    94	def unit_done(out_base, name, manifest, accept_legacy=False):
    95	    """False if not finished; True if finished with this manifest; raises on any mismatch."""
    96	    path = os.path.join(out_base, name + '.summary.json')
    97	    if not os.path.isfile(path):
    98	        return False
    99	    with open(path) as f:
   100	        summary = json.load(f)
   101	    old = summary.get('manifest')
   102	    if old is None:
   103	        if not accept_legacy:
   104	            raise SystemExit(f'{path}: finished unit is legacy (no manifest); pass --accept_legacy '
   105	                             f'to skip it, or use another --tag/--out_dir')
   106	        print(f'skip legacy unit (no manifest): {path}')
   107	        return True
   108	    keys = COMPARED
   109	    if 'manifest_version' not in old:  # version 1 (2026-12-11 ~20:25-20:45): no batch/save keys
   110	        if not accept_legacy:
   111	            raise SystemExit(f'{path}: finished unit has a version-1 manifest (save_images not '
   112	                             f'recorded); pass --accept_legacy to skip it, or use another --tag/--out_dir')
   113	        old = dict(old, batch_size=summary.get('batch_size'))
   114	        keys = [k for k in COMPARED if k != 'save_images']
   115	        print(f'skip version-1 unit (--accept_legacy; save_images not compared): {path}')
   116	    diff = [k for k in keys if old.get(k, MANIFEST_DEFAULTS.get(k)) != manifest.get(k)]
   117	    if diff:
   118	        raise SystemExit(f'{path}: finished unit has a different manifest for {diff}; '
   119	                         f'use another --tag/--out_dir (nothing was skipped or overwritten)')
   120	    return True
   121	
   122	
   123	def check_finite(name, values):
   124	    bad = [v for v in values if not math.isfinite(v)]
   125	    if bad:
   126	        raise ValueError(f'non-finite {name} values {bad[:5]}: unit not recorded')
   127	
   128	
   129	def diagnostic_records(pipe, a, dataset, batch, idx, diag, hq_u8):
   130	    """Per-image loop diagnostics (looped_eval.mech) for one batch: rel_dh/rel_du, latent-space
   131	    correction stats vs the GT latent, feedback/anchor ratio (with text/non-text split on annotated
   132	    datasets) and, for images with index < --pixel_diagnostics, pixel-space correction stats."""
   133	    B = len(batch)
   134	    z_gt = pipe.encode_hq(hq_u8)
   135	    inst = instances_for(dataset, [p[0] for p in batch])
   136	    masks = [polygon_mask(i, hq_u8[0].shape[0]) for i in inst] if inst is not None else None
   137	    cov = None
   138	    if masks is not None:
   139	        grid = int(round(diag['rho'][0][0].shape[1] ** 0.5))
   140	        cov = np.stack([token_coverage(m, grid).ravel() for m in masks])
   141	    recs = per_image_records(diag, z_gt, cov)
   142	    for k in range(B):
   143	        recs[k]['rel_dh'] = [s[k] for s in diag['rel_dh']]  # [n_steps][K-1]
   144	        recs[k]['rel_du'] = [s[k] for s in diag['rel_du']]
   145	    sel = [k for k in range(B) if idx[k] < a.pixel_diagnostics]
   146	    if sel:
   147	        gt = torch.from_numpy(np.stack([hq_u8[k] for k in sel])).permute(0, 3, 1, 2).double() / 255.0
   148	        tm = torch.from_numpy(np.stack([masks[k] for k in sel]))[:, None].double() if masks is not None else None
   149	        for z_hat in diag['z_hat']:  # per sampling step
   150	            dec = [(pipe.decode(zk[sel].to(pipe.device)) * 0.5 + 0.5).double().cpu() for zk in z_hat]
   151	            for j, px in zip(sel, pixel_records(dec, gt, tm)):
   152	                recs[j].setdefault('pixel', []).append(px)
   153	    check_finite('diagnostic', flat_values(recs))
   154	    return recs
   155	
   156	
   157	def mean(xs):
   158	    return float(np.mean(xs)) if len(xs) else None
   159	
   160	
   161	def parse():
   162	    p = argparse.ArgumentParser()
   163	    p.add_argument('--ckpt', required=True, help='released ckpt dir or a training run dir')
   164	    p.add_argument('--step', type=int, default=None, help='checkpoint step (run dirs only)')
   165	    p.add_argument('--weights', choices=['ema', 'raw'], default='ema')
   166	    p.add_argument('--tag', default=None, help='override the checkpoint tag used in output paths')
   167	    p.add_argument('--datasets', nargs='+', default=['realsr', 'screensr'], choices=sorted(DATASETS))
   168	    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
   169	    p.add_argument('--n_steps', nargs='+', type=int, default=[1])
   170	    p.add_argument('--n_loops', nargs='+', type=int, default=[1])
   171	    p.add_argument('--color_fix', nargs='+', default=['adain'], choices=COLOR_FIXES,
   172	                   help='adain is the locked protocol (plan 11.4, stage 0 item 1)')
   173	    p.add_argument('--out_dir', default='/mnt/sdf/hyunbin/LoopedVOSR/eval')
   174	    p.add_argument('--batch_size', type=int, default=8)
   175	    p.add_argument('--device', default='cuda')
   176	    p.add_argument('--save_images', type=int, default=16, help='save first N outputs per unit (seed 0 only)')
   177	    p.add_argument('--nr_extra_seed', type=int, default=None,
   178	                   help='NIQE and MANIQA are computed only for this seed; default: first of --seeds; '
   179	                        '-1: never; any other value must be in --seeds')
   180	    p.add_argument('--diagnostics', action='store_true',
   181	                   help='looped ckpts, n_loops > 1: per-pass change, latent correction stats vs the GT latent, '
   182	                        'feedback/anchor ratio (looped_eval.mech)')
   183	    p.add_argument('--pixel_diagnostics', type=int, default=0,
   184	                   help='with --diagnostics: decoded pixel-space correction stats for the first N images')
   185	    p.add_argument('--assert_same_backbone', default=None, metavar='CONTROL_CKPT',
   186	                   help='fail unless every non-feedback tensor equals this checkpoint\'s bit for bit')
   187	    p.add_argument('--backbone_step', type=int, default=None, help='step of --assert_same_backbone (run dirs)')
   188	    p.add_argument('--backbone_weights', choices=['ema', 'raw'], default='ema')
   189	    p.add_argument('--limit', type=int, default=None, help='first N images only (debug/cross-check)')
   190	    p.add_argument('--accept_legacy', action='store_true',
   191	                   help='skip finished units that have no manifest instead of failing')
   192	    a = p.parse_args()
   193	    a.backbone_check = None
   194	    if a.pixel_diagnostics and not a.diagnostics:
   195	        p.error('--pixel_diagnostics needs --diagnostics')
   196	    if any(s < 0 for s in a.seeds):
   197	        p.error(f'--seeds must be >= 0, got {a.seeds}')
   198	    if a.nr_extra_seed is None:
   199	        a.nr_extra_seed = a.seeds[0]
   200	    elif a.nr_extra_seed != -1 and a.nr_extra_seed not in a.seeds:
   201	        p.error(f'--nr_extra_seed {a.nr_extra_seed} is not in --seeds {a.seeds}')
   202	    return a
   203	
   204	
   205	def run_config(pipe, metrics, a, tag, dataset, pairs, scale, seed, n_steps, n_loops, cfs, manifests):
   206	    out_base = os.path.join(a.out_dir, tag, dataset)
   207	    names = {cf: unit_name(seed, n_steps, n_loops, cf, a.limit) for cf in cfs}
   208	    metric_names = EVERY_SEED + (FIRST_SEED_ONLY if seed == a.nr_extra_seed else [])
   209	    rows = {cf: [] for cf in cfs}
   210	    diag_recs = []
   211	    t_model, t_model_warm, peak = 0.0, 0.0, 0
   212	    resident = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
   213	    for b0 in range(0, len(pairs), a.batch_size):
   214	        batch = pairs[b0:b0 + a.batch_size]
   215	        idx = list(range(b0, b0 + len(batch)))
   216	        if torch.cuda.is_available():
   217	            torch.cuda.synchronize()
   218	            torch.cuda.reset_peak_memory_stats()
   219	        t0 = time.perf_counter()
   220	        inputs = pipe.load_inputs([p[1] for p in batch], scale)
   221	        lq_latent, z_fea = pipe.encode(inputs)
   222	        noise = batch_noise(seed, idx, lq_latent.shape[1:])
   223	        latent, diag = pipe.sample(lq_latent, z_fea, noise, n_steps, n_loops, a.diagnostics)
   224	        sr_u8 = to_uint8(pipe.decode(latent))
   225	        if torch.cuda.is_available():
   226	            torch.cuda.synchronize()
   227	            peak = max(peak, torch.cuda.max_memory_allocated())
   228	        dt = time.perf_counter() - t0
   229	        t_model += dt
   230	        if b0 > 0:
   231	            t_model_warm += dt
   232	        hq_u8 = [np.asarray(Image.open(p[2]).convert('RGB')) for p in batch]
   233	        recs = diagnostic_records(pipe, a, dataset, batch, idx, diag, hq_u8) if diag else None
   234	        if recs:
   235	            diag_recs.extend(recs)
   236	        for cf in cfs:
   237	            fixed = [color_fix(sr, inp, cf) for sr, inp in zip(sr_u8, inputs)]
   238	            assert all(f.shape == h.shape for f, h in zip(fixed, hq_u8)), 'SR/HQ size mismatch'
   239	            sc = metrics(fixed, hq_u8, metric_names)
   240	            for m in metric_names:
   241	                check_finite(f'{cf}/{m}', sc[m])
   242	            for k, (stem, _, _) in enumerate(batch):
   243	                rows[cf].append({'index': idx[k], 'stem': stem, **{m: sc[m][k] for m in metric_names},
   244	                                 **(recs[k] if recs else {})})
   245	                if seed == 0 and idx[k] < a.save_images:
   246	                    d = os.path.join(out_base, names[cf] + '_images')
   247	                    os.makedirs(d, exist_ok=True)
   248	                    Image.fromarray(fixed[k]).save(os.path.join(d, stem + '.png'))
   249	        print(f'[{tag}/{dataset}/seed{seed}/steps{n_steps}/loops{n_loops}] '
   250	              f'{b0 + len(batch)}/{len(pairs)}', flush=True)
   251	
   252	    n = len(pairs)
   253	    n_warm = n - min(a.batch_size, n)
   254	    for cf in cfs:
   255	        summary = {
   256	            'tag': tag, 'dataset': dataset, 'seed': seed, 'n_steps': n_steps, 'n_loops': n_loops,
   257	            'color_fix': cf, 'n_images': n, 'limit': a.limit,
   258	            'weights': pipe.weight_path, 'model_loop_kwargs': pipe.model.loop_kwargs,
   259	            'shared_sampler': pipe.shared_sampler and not (a.diagnostics and n_loops > 1),
   260	            'metrics': {m: mean([r[m] for r in rows[cf]]) for m in metric_names},
   261	            'sec_per_image': t_model / n,
   262	            'sec_per_image_excl_first_batch': (t_model_warm / n_warm) if n_warm else None,
   263	            'peak_gpu_mem_gb': peak / 2**30, 'resident_gpu_mem_gb_before_unit': resident / 2**30,
   264	            'timing_scope': 'LQ load + resize + VAE encode + DINOv2 + sampling + decode + quantise; '
   265	                            'excludes colour fix and metrics; peak memory includes resident metric nets',
   266	            'transformer_passes_per_image': n_steps * n_loops,
   267	            'timing_includes_diagnostics': bool(diag_recs),
   268	            'batch_size': a.batch_size, 'noise': NOISE_DOC.strip(),
   269	            'torch': torch.__version__, 'manifest': manifests[cf],
   270	        }
   271	        if diag_recs:
   272	            summary['diagnostics'] = mean_structure([{k: v for k, v in r.items() if k != 'pixel'}
   273	                                                     for r in diag_recs])
   274	            pix = [r['pixel'] for r in diag_recs if 'pixel' in r]
   275	            if pix:
   276	                summary['diagnostics']['pixel'] = mean_structure(pix)
   277	        os.makedirs(out_base, exist_ok=True)
   278	        atomic_write(os.path.join(out_base, names[cf] + '.jsonl'),
   279	                     ''.join(json.dumps(r, allow_nan=False) + '\n' for r in rows[cf]))
   280	        atomic_write(os.path.join(out_base, names[cf] + '.summary.json'),
   281	                     json.dumps(summary, indent=1, allow_nan=False))
   282	        print(f'DONE {tag}/{dataset}/{names[cf]}: ' +
   283	              ' '.join(f'{m}={v:.4f}' for m, v in summary['metrics'].items()), flush=True)
   284	
   285	
   286	def main():
   287	    a = parse()
   288	    weight_path, args_json, tag = resolve_checkpoint(a.ckpt, a.step, a.weights)
   289	    tag = a.tag or tag
   290	    if a.assert_same_backbone:
   291	        control_path = resolve_checkpoint(a.assert_same_backbone, a.backbone_step, a.backbone_weights)[0]
   292	        a.backbone_check = backbone_check(weight_path, control_path)  # raises on any difference
   293	        print(f'backbone identical to {control_path}: {a.backbone_check["n_tensors"]} tensors')
   294	    pipe = None
   295	    metrics = None
   296	    for dataset in a.datasets:
   297	        pairs, scale = dataset_pairs(dataset)
   298	        if a.limit:
   299	            pairs = pairs[:a.limit]
   300	        out_base = os.path.join(a.out_dir, tag, dataset)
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
    13	import hashlib
    14	import inspect
    15	import json
    16	import os
    17	import sys
    18	
    19	import numpy as np
    20	import torch
    21	from PIL import Image
    22	from safetensors import safe_open
    23	from safetensors.torch import load_file
    24	from torchvision import transforms
    25	
    26	VOSR_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    27	CKPT_ROOT = os.path.join(VOSR_ROOT, 'preset', 'ckpts')
    28	TORCH_CACHE = os.path.join(CKPT_ROOT, 'torch_cache')
    29	if VOSR_ROOT not in sys.path:
    30	    sys.path.insert(0, VOSR_ROOT)
    31	
    32	import inference_vosr_onestep as ref  # noqa: E402  (released helpers; sets a cwd-relative hub dir)
    33	from models.lightningdit import LightningDiT  # noqa: E402
    34	from models.light_decoder import LightDecoder  # noqa: E402
    35	from tiled_vae import encode_dispatch, decode_dispatch  # noqa: E402
    36	from vosr import VOSR  # noqa: E402
    37	from looped_eval.mech import replay_passes, feedback_ratio  # noqa: E402
    38	
    39	# The released script calls torch.hub.set_dir('preset/ckpts/torch_cache') relative to its cwd
    40	# (VOSR/). Point it at the same directory absolutely so DINOv2 and pyiqa weights resolve there
    41	# from any cwd. pyiqa reads torch.hub.get_dir() at import, so import pyiqa after this module.
    42	torch.hub.set_dir(TORCH_CACHE)
    43	
    44	COLOR_FIXES = ('wavelet', 'adain', 'nofix')
    45	
    46	
    47	# ----------------------------------------------------------------------------- checkpoints
    48	
    49	def resolve_checkpoint(ckpt, step=None, weights='ema'):
    50	    """Return (weight_path, args_json_path, tag).
    51	
    52	    Released dir: <ckpt>/checkpoints/ema_model.safetensors (+ <ckpt>/args.json); `step` must be None.
    53	    Run dir: <ckpt>/checkpoints/checkpoint-<step>/clean_weights/{ema_model|model}.safetensors, as
    54	    train_vosr_distill.py saves it (the older <ckpt>/checkpoint-<step>/ is also accepted), with
    55	    <ckpt>/args.json. <step> is matched numerically (any zero padding).
    56	    Default tag: released '<dir>_<weights>'; run '<parent of ckpt>_step<step>_<weights>'. Two config
    57	    dirs under one run name would share a tag; eval_looped's unit manifest then fails loudly.
    58	    """
    59	    ckpt = os.path.abspath(ckpt)
    60	    fname = {'ema': 'ema_model.safetensors', 'raw': 'model.safetensors'}[weights]
    61	    args_json = os.path.join(ckpt, 'args.json')
    62	    assert os.path.isfile(args_json), f'missing {args_json}'
    63	    if step is None:
    64	        path = os.path.join(ckpt, 'checkpoints', fname)
    65	        tag = f'{os.path.basename(ckpt)}_{weights}'
    66	    else:
    67	        # the training script saves under <run>/checkpoints/checkpoint-XXXXXXXX/
    68	        cands = glob.glob(os.path.join(ckpt, 'checkpoints', 'checkpoint-*')) + glob.glob(os.path.join(ckpt, 'checkpoint-*'))
    69	        hits = [d for d in cands
    70	                if d.rsplit('-', 1)[-1].isdigit() and int(d.rsplit('-', 1)[-1]) == step]
    71	        assert len(hits) == 1, f'expected one checkpoint-* dir for step {step} in {ckpt}, got {hits}'
    72	        path = os.path.join(hits[0], 'clean_weights', fname)
    73	        # <ckpt> is the training script's auto-named config dir (ldit_distill_...), identical across
    74	        # runs; the run name is its parent (e.g. runs/A_loop_rms/ldit_.../ -> A_loop_rms).
    75	        tag = f'{os.path.basename(os.path.dirname(ckpt))}_step{step}_{weights}'
    76	    assert os.path.isfile(path), f'missing weights {path}'
    77	    return path, args_json, tag
    78	
    79	
    80	def load_run_args(args_json):
    81	    """args.json as a Namespace, with the released script's inference defaults filled in."""
    82	    with open(args_json) as f:
    83	        a = argparse.Namespace(**json.load(f))
    84	    if getattr(a, 'auxiliary_time_cond', None) is None:  # released onestep script default
    85	        a.auxiliary_time_cond = True
    86	    a.auxiliary_time_cond = bool(a.auxiliary_time_cond)
    87	    a.posterior_mode = True  # released CLI default (--posterior_mode, BooleanOptionalAction, True)
    88	    a.vae_tile_size = 0      # released default: full-image VAE
    89	    a.ae_path = os.path.join(VOSR_ROOT, getattr(a, 'ae_path', 'preset/ckpts/stable-diffusion-2-1-base'))
    90	    return a
    91	
    92	
    93	def model_kwargs(args, auxiliary_time_cond=None, **extra):
    94	    """LightningDiT constructor arguments exactly as the released scripts pass them."""
    95	    base = 4 if args.ae_type == 'sd2' else 16
    96	    return dict(
    97	        input_size=args.resolution // 8, patch_size=args.patch_size,
    98	        in_channels=2 * base, out_channels=base, hidden_size=args.dim, depth=args.depth,
    99	        num_heads=args.num_heads, mlp_ratio=args.mlp_ratio, z_dims=args.enc_dim,
   100	        encdim_ratio=args.encdim_ratio,
   101	        auxiliary_time_cond=args.auxiliary_time_cond if auxiliary_time_cond is None else auxiliary_time_cond,
   102	        use_qknorm=args.use_qknorm, use_swiglu=args.use_swiglu, use_rope=args.use_rope,
   103	        use_rmsnorm=args.use_rmsnorm, wo_shift=args.wo_shift,
   104	        num_fused_layers=len(args.layer_dinov2b_list), **extra)
   105	
   106	
   107	# args.json keys containing 'loop': those that change the model -> LightningDiT ctor argument,
   108	# and those that only affect training. Any other 'loop' key is an error (it may change the model).
   109	LOOP_CTOR_KEYS = {'loop': 'loop_fuse', 'loop_state_norm': 'loop_state_norm', 'loop_feedback': 'loop_feedback'}
   110	LOOP_TRAIN_ONLY_KEYS = {'loop_max_depth', 'loop_min_depth', 'loop_fuse_lr_mult', 'inloop_eval'}
   111	# Feedback modules a looped checkpoint carries, by loop_feedback mode (models/lightningdit.py).
   112	FEEDBACK_PREFIXES = {'hidden': {'loop_fuse.'}, 'hq': {'loop_embed.'}, 'both': {'loop_fuse.', 'loop_embed.'}}
   113	
   114	
   115	def feedback_mode_from_keys(state_dict):
   116	    """'hidden' | 'hq' | 'both' from the feedback-module keys present, or None if un-looped."""
   117	    present = {p for p in ('loop_fuse.', 'loop_embed.') if any(k.startswith(p) for k in state_dict)}
   118	    for mode, prefixes in FEEDBACK_PREFIXES.items():
   119	        if present == prefixes:
   120	            return mode
   121	    return None
   122	
   123	
   124	def loop_kwargs(args, weight_mode):
   125	    """Loop-related LightningDiT kwargs from args.json, checked against the weights' feedback mode.
   126	
   127	    Looping is enabled (loop_fuse=True) iff the weights carry a feedback module (loop_fuse.* and/or
   128	    loop_embed.*). args.json `loop`, if recorded, must agree. loop_feedback: the recorded value must
   129	    equal the mode the keys imply; a missing record is accepted only for 'hidden' (runs from before
   130	    the option existed). loop_state_norm passes through when recorded. Unknown 'loop' keys raise."""
   131	    rec = vars(args)
   132	    unknown = sorted(k for k in rec if 'loop' in k and k not in LOOP_CTOR_KEYS and k not in LOOP_TRAIN_ONLY_KEYS)
   133	    if unknown:
   134	        raise ValueError(f'unrecognised loop-related args.json keys {unknown}: '
   135	                         f'add them to LOOP_CTOR_KEYS or LOOP_TRAIN_ONLY_KEYS in looped_eval/pipeline.py')
   136	    looped = weight_mode is not None
   137	    if 'loop' in rec and bool(rec['loop']) != looped:
   138	        raise ValueError(f'args.json loop={rec["loop"]} but weights '
   139	                         f'{"contain" if looped else "lack"} a loop feedback module (loop_fuse.*/loop_embed.*)')
   140	    recorded = rec.get('loop_feedback')
   141	    if looped and recorded is None and weight_mode != 'hidden':
   142	        raise ValueError(f'weights imply loop_feedback={weight_mode!r} but args.json records no loop_feedback')
   143	    if looped and recorded is not None and recorded != weight_mode:
   144	        raise ValueError(f'args.json loop_feedback={recorded!r} but the weights imply {weight_mode!r}')
   145	    if not looped and recorded not in (None, 'hidden'):
   146	        raise ValueError(f'args.json loop_feedback={recorded!r} but the weights have no feedback module')
   147	    kw = {'loop_fuse': True, 'loop_feedback': weight_mode} if looped else {}
   148	    kw.update({LOOP_CTOR_KEYS[k]: rec[k] for k in ('loop_state_norm',) if k in rec})
   149	    params = inspect.signature(LightningDiT.__init__).parameters
   150	    missing = [k for k in kw if k not in params]
   151	    if missing:
   152	        raise ValueError(f'checkpoint needs LightningDiT arguments {missing} that this code lacks')
   153	    return kw
   154	
   155	
   156	def build_model(args, state_dict, auxiliary_time_cond=None):
   157	    """LightningDiT as the released script builds it, plus the loop options (loop_kwargs).
   158	    Loads strictly: any missing or unexpected key is an error, for every feedback mode."""
   159	    mode = feedback_mode_from_keys(state_dict)
   160	    present = {p for p in ('loop_fuse.', 'loop_embed.') if any(k.startswith(p) for k in state_dict)}
   161	    if present and mode is None:
   162	        raise ValueError(f'unrecognised combination of feedback-module keys {sorted(present)}')
   163	    kw = loop_kwargs(args, mode)
   164	    model = LightningDiT(**model_kwargs(args, auxiliary_time_cond, **kw))
   165	    model.load_state_dict(state_dict, strict=True)
   166	    model.is_looped = mode is not None
   167	    model.loop_kwargs = kw
   168	    return model
   169	
   170	
   171	FEEDBACK_KEY_PREFIXES = ('loop_fuse.', 'loop_embed.')
   172	
   173	
   174	def tensor_sha256(t):
   175	    """SHA-256 over dtype, shape and raw bytes of a tensor."""
   176	    h = hashlib.sha256(f'{t.dtype}|{tuple(t.shape)}|'.encode())
   177	    h.update(t.contiguous().flatten().view(torch.uint8).numpy().tobytes())
   178	    return h.hexdigest()
   179	
   180	
   181	def backbone_check(weight_path, control_path):
   182	    """Every non-feedback tensor of `weight_path` must be bit-identical to `control_path`'s, with the
   183	    same key set (feedback keys: loop_fuse.*, loop_embed.*). Raises SystemExit otherwise; returns the
   184	    record stored in the unit manifest."""
   185	    def hashes(path):
   186	        with safe_open(path, 'pt') as f:
   187	            return {k: tensor_sha256(f.get_tensor(k)) for k in f.keys() if not k.startswith(FEEDBACK_KEY_PREFIXES)}
   188	    run, ctl = hashes(weight_path), hashes(control_path)
   189	    only_run, only_ctl = sorted(set(run) - set(ctl)), sorted(set(ctl) - set(run))
   190	    differ = sorted(k for k in set(run) & set(ctl) if run[k] != ctl[k])
   191	    if only_run or only_ctl or differ:
   192	        raise SystemExit(f'backbone check failed against {control_path}: {len(differ)} tensors differ '
   193	                         f'(e.g. {differ[:3]}), only in run {only_run[:3]}, only in control {only_ctl[:3]}')
   194	    joint = hashlib.sha256(''.join(f'{k}={run[k]};' for k in sorted(run)).encode()).hexdigest()
   195	    return {'control_weights': os.path.realpath(control_path), 'identical': True, 'n_tensors': len(run),
   196	            'backbone_sha256': joint}
   197	
   198	
   199	# ----------------------------------------------------------------------------- pipeline
   200	
   201	class Pipeline:
   202	    def __init__(self, weight_path, args_json, device='cuda', auxiliary_time_cond=None):
   203	        self.device = device
   204	        self.args = args = load_run_args(args_json)
   205	        assert args.ae_type == 'sd2', 'only the sd2 / light-decoder models are supported'
   206	        from diffusers import AutoencoderKL
   207	        self.vae = AutoencoderKL.from_pretrained(args.ae_path, subfolder='vae').to(device).eval()
   208	        ck = torch.load(os.path.join(CKPT_ROOT, 'sd21_lwdecoder.pth'), map_location='cpu')
   209	        cfg = ck['config']
   210	        self.light_decoder = LightDecoder(
   211	            in_channels=cfg['in_channels'], out_channels=cfg['out_channels'],
   212	            block_out_channels=tuple(cfg['block_out_channels']),
   213	            layers_per_block=cfg['layers_per_block'])
   214	        self.light_decoder.load_state_dict(ck['model_state_dict'])
   215	        self.light_decoder.to(device).eval()
   216	        self.venc = ref.load_dinov2(args, device)
   217	        self.model = build_model(args, load_file(weight_path), auxiliary_time_cond).to(device).eval()
   218	        self.model.forward = self.model.forward_flexible  # as the released script
   219	        stub = argparse.Namespace(device=torch.device(device))
   220	        self.vosr = VOSR(time_dist=args.time_dist, cfg_ratio=args.cfg_ratio,
   221	                         cfg_scale=getattr(args, 'cfg_scale', 0.0), interp_type=args.interp_type,
   222	                         accelerator=stub, t_start=getattr(args, 't_start', 0.0),
   223	                         t_end=getattr(args, 't_end', 1.0), args=args)
   224	        params = inspect.signature(self.vosr.sample_onestep).parameters
   225	        self.shared_sampler = 'noise' in params and 'n_loops' in params
   226	
   227	    # --- input side
   228	    @staticmethod
   229	    def load_inputs(lq_paths, scale):
   230	        """Released preprocessing: PIL RGB, bicubic resize by `scale`. Returns PIL images."""
   231	        out = []
   232	        for p in lq_paths:
   233	            raw = Image.open(p).convert('RGB')
   234	            w, h = raw.size
   235	            out.append(raw.resize((w * scale, h * scale), Image.BICUBIC))
   236	        return out
   237	
   238	    @torch.no_grad()
   239	    def encode(self, input_imgs):
   240	        lq = torch.stack([transforms.ToTensor()(im) for im in input_imgs]).to(self.device) * 2.0 - 1.0
   241	        lq_latent, _, _ = encode_dispatch(self.vae, lq, self.args, self.device)
   242	        z_fea = ref.get_venc_features(self.venc, lq, self.args)
   243	        return lq_latent, z_fea
   244	
   245	    # --- sampling
   246	    @torch.no_grad()
   247	    def sample(self, lq_latent, z_fea, noise, n_steps=1, n_loops=1, diagnostics=False):
   248	        """One-step-model flow sampling from the given noise. Returns (latent, diag or None).
   249	
   250	        diag (n_loops > 1 only), one entry per sampling step:
   251	          'rel_dh', 'rel_du': [n_steps][B][K-1], ||x_k - x_{k-1}|| / ||x_{k-1}|| of hidden state / output;
   252	          'z_hat': [n_steps][K] CPU tensors (B, C, h, w), clean-latent estimate z_t - t * u_k of pass k
   253	                   (the model's own convention for the hq feedback; = z - (t - r) u_k at t=1, r=0);
   254	          'rho':   [n_steps][K-1] CPU tensors (B, T), per token ||feedback_k|| / ||anchor x0||.
   255	        The diagnostic forward is replayed from the model's modules (looped_eval.mech) and must equal
   256	        the model's own return_passes output bit for bit; otherwise this raises."""
   257	        assert n_loops == 1 or self.model.is_looped, \
   258	            f'n_loops={n_loops} needs a looped checkpoint (loop_fuse.* or loop_embed.* weights)'
   259	        noise = noise.to(lq_latent.device, lq_latent.dtype)
   260	        assert noise.shape == lq_latent.shape

exec
/bin/bash -lc "git show 1f8aea1:configs/looped/A_loop_rms.yml | nl -ba | sed -n '1,150p'; git diff 1f8aea1"'^:configs/looped/A_loop_rms.yml 1f8aea1:configs/looped/A_loop_rms_bp2.yml; git show 1f8aea1:tests/test_looped.py | nl -ba | sed -n '"'1260,1630p'; git show 1f8aea1:vosr.py | nl -ba | sed -n '150,350p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
   118	strict_init: true
diff --git a/configs/looped/A_loop_rms.yml b/configs/looped/A_loop_rms_bp2.yml
index e22ea83..d1d5ba0 100644
--- a/configs/looped/A_loop_rms.yml
+++ b/configs/looped/A_loop_rms_bp2.yml
@@ -1,4 +1,4 @@
-# Looped VOSR pilot, run A_loop_rms: fine-tune VOSR_0.5B_os, loss set A, looped (n_loops ~ U{1..4} per step), fed-back state RMS-normalised (plan 5.2).
+# Looped VOSR, run A_loop_rms_bp2: A_loop_rms (loss set A, hidden feedback RMS-normalised, n_loops ~ U{1..4}) with gradient through the last 2 passes (loop_grad_passes: 2).
 # Generated from configs/train_yml/one_step/VOSR_0.5B.yml; only the keys below the marker and the
 # dataset/steps/ckpt/ema/output keys differ.
 train_dataset_config: configs/looped/satext_train_dataset.txt
@@ -10,8 +10,8 @@ test_upscale: 4
 
 infer_steps: 1
 resolution: 512
-train_batch_size: 16   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 4/card x accumulation 2 = 32. One card: --set train_batch_size=4 gradient_accumulation_steps=8 (micro-batch 8 OOMs in the decoder+LPIPS backward)
-gradient_accumulation_steps: 2
+train_batch_size: 8   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 2/card x accumulation 4 = 32 (half of A_loop_rms per card: activations of 2 passes are kept). One card: --set train_batch_size=2 gradient_accumulation_steps=16
+gradient_accumulation_steps: 4
 dataloader_num_workers: 8
 
 # Model configuration
@@ -97,7 +97,7 @@ distill_type: rcgm # shortcut, rcgm
 
 # logging
 logging_dir: logs
-output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms
+output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms_bp2
 report_to: none
 
 
@@ -111,6 +111,7 @@ loss_set: A
 loop: true
 loop_max_depth: 4
 loop_state_norm: rms
+loop_grad_passes: 2
 lambda_recon: 0.5
 inloop_eval: false
 step_log: step_log.jsonl
  1260	                          if not k.startswith(T.FEEDBACK_PREFIXES))
  1261	        w = m.loop_fuse.weight.detach().clone()
  1262	        dist.all_reduce(w)
  1263	        q.put((rank, frozen_same, torch.allclose(w / world, m.loop_fuse.weight), not torch.equal(w / world, sd0["loop_fuse.weight"])))
  1264	    except Exception as e:  # noqa
  1265	        q.put((rank, "err", repr(e)[:300], None))
  1266	    finally:
  1267	        dist.destroy_process_group()
  1268	
  1269	
  1270	def test_ddp_train_feedback_only():
  1271	    import torch.multiprocessing as mp
  1272	    ctx = mp.get_context("spawn")
  1273	    q = ctx.Queue()
  1274	    procs = [ctx.Process(target=_ddp_frozen_worker, args=(r, 2, 29514, q)) for r in range(2)]
  1275	    [p.start() for p in procs]
  1276	    [p.join(180) for p in procs]
  1277	    res = sorted(q.get(timeout=10) for _ in procs)
  1278	    assert all(r[1] is True and r[2] is True and r[3] is True for r in res), res
  1279	
  1280	
  1281	def test_frozen_configs_need_pretrained_override():
  1282	    import yaml
  1283	    T = _train_mod()
  1284	    for f in ("configs/looped/A_fb_rms_frozen.yml", "configs/looped/A_fb_hq_frozen.yml"):
  1285	        cfg = yaml.safe_load(open(f))
  1286	        for k, v in T.LOOPED_DEFAULTS.items():
  1287	            cfg.setdefault(k, v)
  1288	        assert cfg["train_feedback_only"] is True and cfg["loop_min_depth"] == 2 and cfg["loop"] is True
  1289	        with pytest.raises(ValueError, match="placeholder"):
  1290	            T.check_loop_config(SimpleNamespace(**cfg))
  1291	        cfg["pretrained_ckpt"] = "/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/x/clean_weights/ema_model.safetensors"
  1292	        T.check_loop_config(SimpleNamespace(**cfg))
  1293	    assert yaml.safe_load(open("configs/looped/A_fb_hq_frozen.yml"))["loop_feedback"] == "hq"
  1294	    rms = yaml.safe_load(open("configs/looped/A_fb_rms_frozen.yml"))
  1295	    assert rms.get("loop_feedback", "hidden") == "hidden" and rms["loop_state_norm"] == "rms"
  1296	
  1297	
  1298	# ---------------- T3: gradient through the last N passes (loop_grad_passes) ----------------
  1299	
  1300	FB_MODES = [("hidden", "none"), ("hidden", "rms"), ("hq", "none"), ("both", "none")]
  1301	
  1302	
  1303	def _looped_n(mode, norm="none", n_grad=1, seed_fb=3):
  1304	    m0, _ = _models()
  1305	    m = LightningDiT(**KW, loop_fuse=True, loop_feedback=mode, loop_state_norm=norm, loop_grad_passes=n_grad)
  1306	    m.load_state_dict(m0.state_dict(), strict=False)
  1307	    if seed_fb is not None:
  1308	        torch.manual_seed(seed_fb)
  1309	        for k, p in m.named_parameters():
  1310	            if k.startswith(("loop_fuse.", "loop_embed.")):
  1311	                nn.init.normal_(p, std=0.05)
  1312	    return m
  1313	
  1314	
  1315	def _unrolled_reference(m, x, t, r, z, n_loops, n_grad):
  1316	    """Hand-written unrolled loop: passes before the last n_grad run without gradient on detached inputs;
  1317	    the last n_grad passes run with gradient and pass hidden state / head output on undetached."""
  1318	    x0 = m.x_embedder(x)
  1319	    c = m.t_embedder(t) + m.r_embedder(r) * (t - r).unsqueeze(-1)
  1320	    c0 = m.t_block(c)
  1321	    zz = m.mlp_ca(m.layer_norm(z[0]))
  1322	    first = n_loops - (n_loops if n_grad == "all" else min(n_grad, n_loops))
  1323	    z_t = x[:, -4:]
  1324	    h = u = None
  1325	    for k in range(n_loops):
  1326	        g = k >= first
  1327	        with torch.set_grad_enabled(g):
  1328	            xa, ca, za = (x0, c0, zz) if g else (x0.detach(), c0.detach(), zz.detach())
  1329	            a = xa
  1330	            if h is not None:
  1331	                if m.loop_fuse is not None:
  1332	                    a = a + m.loop_fuse(m._loop_state(h))
  1333	                if m.loop_embed is not None:
  1334	                    a = a + m.loop_embed(z_t - t.view(-1, 1, 1, 1) * u)
  1335	            for blk in m.blocks:
  1336	                a = blk(a, ca, za, m.feat_rope)
  1337	            h = a
  1338	            if k < n_loops - 1 and m.loop_embed is not None:
  1339	                u = m.unpatchify(m.final_layer(h, c if g else c.detach()))
  1340	                if not g:
  1341	                    u = u.detach()
  1342	    return m.unpatchify(m.final_layer(h, c))
  1343	
  1344	
  1345	def _all_grads(m, out):
  1346	    names = [n for n, _ in m.named_parameters()]
  1347	    return dict(zip(names, torch.autograd.grad(out.float().square().mean(), [m.get_parameter(n) for n in names],
  1348	                                               allow_unused=True)))
  1349	
  1350	
  1351	@pytest.mark.parametrize("mode,norm", FB_MODES)
  1352	@pytest.mark.parametrize("n_grad", [2, "all"])
  1353	@pytest.mark.parametrize("n_loops", [2, 3, 4])
  1354	def test_grad_passes_match_unrolled_reference(mode, norm, n_grad, n_loops):
  1355	    m = _looped_n(mode, norm, n_grad)
  1356	    x, t, r, z = _inputs_t()
  1357	    out = m(x, t, r, z, n_loops=n_loops)
  1358	    ref = _unrolled_reference(m, x, t, r, z, n_loops, n_grad)
  1359	    torch.testing.assert_close(out, ref, rtol=0, atol=1e-6)
  1360	    g, gr = _all_grads(m, out), _all_grads(m, ref)
  1361	    for n in g:
  1362	        assert (g[n] is None) == (gr[n] is None), n
  1363	        if g[n] is not None:
  1364	            torch.testing.assert_close(g[n], gr[n], rtol=1e-5, atol=1e-7, msg=n)
  1365	    # more than one pass really carries gradient: differs from the last-pass-only gradient
  1366	    if n_loops >= 2:
  1367	        g1 = _all_grads(m, _unrolled_reference(m, x, t, r, z, n_loops, 1))
  1368	        fb = [n for n in g if n.startswith(("loop_fuse.", "loop_embed.")) and n.endswith("weight")]
  1369	        assert any(not torch.allclose(g[n], g1[n]) for n in fb + ["blocks.1.mlp.w12.weight"])
  1370	
  1371	
  1372	@pytest.mark.parametrize("mode,norm", FB_MODES)
  1373	@pytest.mark.parametrize("n_loops", [1, 2, 3, 4])
  1374	def test_grad_passes_one_is_bit_identical_to_default(mode, norm, n_loops):
  1375	    m_def = _looped_n(mode, norm)                                    # ctor default
  1376	    m1 = _looped_n(mode, norm, 1)
  1377	    m1.load_state_dict(m_def.state_dict())
  1378	    x, t, r, z = _inputs_t()
  1379	    for amp in (False, True):
  1380	        ctx = _bf16() if amp else torch.autocast("cpu", enabled=False)
  1381	        with ctx:
  1382	            o_def, o1 = m_def(x, t, r, z, n_loops=n_loops), m1(x, t, r, z, n_loops=n_loops)
  1383	        assert torch.equal(o_def, o1)
  1384	        gd, g1 = _all_grads(m_def, o_def), _all_grads(m1, o1)
  1385	        for n in gd:
  1386	            assert (gd[n] is None) == (g1[n] is None) and (gd[n] is None or torch.equal(gd[n], g1[n])), n
  1387	
  1388	
  1389	@pytest.mark.parametrize("mode,norm", FB_MODES)
  1390	@pytest.mark.parametrize("n_grad", [2, "all"])
  1391	@pytest.mark.parametrize("n_loops", [2, 3, 4])
  1392	def test_grad_passes_bf16_match_uncached_autocast(mode, norm, n_grad, n_loops):
  1393	    """Under bf16 autocast the gradients match those computed with the autocast cache disabled (every use
  1394	    casts afresh, so no graph-less cast can be reused), are finite and non-zero, and point like fp32.
  1395	    Not bit-equal: with the cache, passes share one bf16 weight cast, so their gradient contributions are
  1396	    summed in bf16 before the fp32 cast; a lost pass would be an O(1) relative error, not O(1e-3)."""
  1397	    m = _looped_n(mode, norm, n_grad)
  1398	    x, t, r, z = _inputs_t()
  1399	    with _bf16():
  1400	        out = m(x, t, r, z, n_loops=n_loops)
  1401	    g = _all_grads(m, out)
  1402	    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
  1403	        out_nc = m(x, t, r, z, n_loops=n_loops)
  1404	    gnc = _all_grads(m, out_nc)
  1405	    assert torch.equal(out, out_nc)
  1406	    for n in g:
  1407	        assert (g[n] is None) == (gnc[n] is None), n
  1408	        if g[n] is not None and gnc[n].norm() > 0:
  1409	            rel = float((g[n] - gnc[n]).norm() / gnc[n].norm())
  1410	            assert rel < 0.02, (n, rel)
  1411	    check = PREFIX + CORE + [n for n in g if n.startswith(("loop_fuse.", "loop_embed."))]
  1412	    assert not _missing({n: g[n] for n in check})
  1413	    g32 = _all_grads(m, m(x, t, r, z, n_loops=n_loops))
  1414	    for n in CORE + [n for n in g if n.startswith(("loop_fuse.", "loop_embed.")) and n.endswith("weight")]:
  1415	        assert _cos(g[n], g32[n]) > 0.98, (n, _cos(g[n], g32[n]))
  1416	
  1417	
  1418	@pytest.mark.parametrize("mode", ["hidden", "hq", "both"])
  1419	@pytest.mark.parametrize("n_grad", [2, "all"])
  1420	def test_grad_passes_zero_init_equivalence(mode, n_grad):
  1421	    m0, _ = _models()
  1422	    m = _looped_n(mode, n_grad=n_grad, seed_fb=None)
  1423	    x, t, r, z = _inputs_t()
  1424	    with torch.no_grad():
  1425	        ref, ref_f = m0(x, t, r, z), m0.forward_flexible(x, t, r, z)
  1426	        for n in (1, 2, 3, 4):
  1427	            assert torch.equal(m(x, t, r, z, n_loops=n), ref)
  1428	            assert torch.equal(m.forward_flexible(x, t, r, z, n_loops=n), ref_f)
  1429	    out = m(x, t, r, z, n_loops=3)                     # with grad: same value too
  1430	    assert torch.equal(out.detach(), ref)
  1431	
  1432	
  1433	@pytest.mark.parametrize("n_grad,expect", [(1, [False, False, True]), (2, [False, True, True]),
  1434	                                           ("all", [True, True, True]), (5, [True, True, True])])
  1435	def test_grad_passes_grad_mode_per_pass_and_no_grad(n_grad, expect):
  1436	    m = _looped_n("both", n_grad=n_grad)
  1437	    seen = _record_block_grad_mode(m)
  1438	    x, t, r, z = _inputs_t()
  1439	    m(x, t, r, z, n_loops=3)
  1440	    assert seen == expect
  1441	    seen.clear()
  1442	    with torch.no_grad():
  1443	        out = m(x, t, r, z, n_loops=3)
  1444	    assert seen == [False] * 3 and not out.requires_grad
  1445	    _, passes = m(x, t, r, z, n_loops=3, return_passes=True)
  1446	    assert all(not v.requires_grad for v in passes["hidden"] + passes["outputs"])
  1447	
  1448	
  1449	def test_grad_passes_ctor_validation():
  1450	    for bad in (0, -1, "some", 2.0):
  1451	        with pytest.raises(AssertionError):
  1452	            LightningDiT(**KW, loop_fuse=True, loop_grad_passes=bad)
  1453	    with pytest.raises(AssertionError):
  1454	        LightningDiT(**KW, loop_grad_passes=2)          # not looped
  1455	    assert LightningDiT(**KW, loop_fuse=True, loop_grad_passes="all").loop_grad_passes == "all"
  1456	
  1457	
  1458	def _set_c_isolated_missing_n(mode, norm, n_loops, n_grad):
  1459	    m = _looped_n(mode, norm, n_grad, seed_fb=None)
  1460	    names = PREFIX + CORE + [n for n, _ in m.named_parameters() if n.startswith(("loop_fuse.", "loop_embed."))]
  1461	    terms = _set_c_terms(m, n_loops)
  1462	    bad = {}
  1463	    for term in ("A", "u", "v"):
  1464	        nm = [n for n in names if not (term == "v" and n.startswith("r_embedder"))]
  1465	        miss = _missing(_grads(terms[term], m, nm))
  1466	        if miss:
  1467	            bad[term] = miss
  1468	    return bad
  1469	
  1470	
  1471	@pytest.mark.parametrize("mode,norm", FB_MODES)
  1472	@pytest.mark.parametrize("n_loops", [2, 3, 4])
  1473	def test_grad_passes_two_set_c_each_term_trains_every_module(mode, norm, n_loops):
  1474	    bad = _set_c_isolated_missing_n(mode, norm, n_loops, 2)
  1475	    assert not bad, bad
  1476	
  1477	
  1478	@pytest.mark.parametrize("mode,norm", FB_MODES)
  1479	@pytest.mark.parametrize("n_loops", [1, 2, 3, 4])
  1480	@pytest.mark.parametrize("pre", [1, 3])
  1481	def test_grad_passes_two_call_is_self_contained(mode, norm, n_loops, pre):
  1482	    m = _looped_n(mode, norm, 2)
  1483	    x, t, r, z = _inputs_t()
  1484	    x2, t2, r2, z2 = _inputs_t(seed=9)
  1485	    names = [n for n, _ in m.named_parameters()]
  1486	
  1487	    def run(pre_n):
  1488	        with _bf16():
  1489	            if pre_n is not None:
  1490	                with torch.no_grad():
  1491	                    m(x2, t2, r2, z2, n_loops=pre_n)
  1492	            out = m(x, t, r, z, n_loops=n_loops)
  1493	        return _grads(out.float().square().mean(), m, names)
  1494	    alone, after = run(None), run(pre)
  1495	    for n in names:
  1496	        assert (alone[n] is None) == (after[n] is None), n
  1497	        if alone[n] is not None:
  1498	            assert torch.equal(alone[n], after[n]), n
  1499	
  1500	
  1501	@pytest.mark.parametrize("loss_set", ["A", "B", "C"])
  1502	@pytest.mark.parametrize("n_grad", [2, "all"])
  1503	def test_grad_passes_loss_sets_run(loss_set, n_grad):
  1504	    m = _looped_n("both", n_grad=n_grad)
  1505	    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
  1506	    vosr = _vosr()
  1507	    dec, lpips_fn = _decoder_and_lpips()
  1508	    lq, hq, z = torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8), [torch.randn(2, 16, 32)]
  1509	    gt = torch.rand(2, 3, 16, 16) * 2 - 1
  1510	    with _bf16():
  1511	        if loss_set == "A":
  1512	            loss, _ = vosr.loss_recon_onestep(m, lq, z, gt, lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=4)
  1513	        elif loss_set == "B":
  1514	            loss, _ = vosr.loss_fm_distill_rcgm_improved(m, lq, hq, z, model_tea=tea, n_loops=4)
  1515	        else:
  1516	            loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=4)
  1517	    loss.float().backward()
  1518	    assert torch.isfinite(loss)
  1519	    for n in ["loop_fuse.weight", "loop_fuse.bias", "loop_embed.proj.weight", "loop_embed.proj.bias"] + PREFIX[:1] + CORE:
  1520	        assert grad_ok(m.get_parameter(n).grad), n
  1521	
  1522	
  1523	@pytest.mark.parametrize("mode,norm", FB_MODES)
  1524	@pytest.mark.parametrize("n_loops", [3, 4])
  1525	def test_grad_passes_bf16_extra_pass_contribution_kept(mode, norm, n_loops):
  1526	    """The extra gradient that N = 2 adds over N = 1 (the earlier gradient-carrying pass) survives bf16
  1527	    autocast: it matches the cache-disabled computation (relative error ~0.005-0.2 from bf16 summation).
  1528	    If the cache clear sat before the last pass instead of the first gradient pass, this part would be
  1529	    lost entirely (relative error 1.0)."""
  1530	    deltas = {}
  1531	    for cache in (True, False):
  1532	        gs = {}
  1533	        for ng in (2, 1):
  1534	            m = _looped_n(mode, norm, ng)
  1535	            x, t, r, z = _inputs_t()
  1536	            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=cache):
  1537	                o = m(x, t, r, z, n_loops=n_loops)
  1538	            gs[ng] = _all_grads(m, o)
  1539	        deltas[cache] = {n: gs[2][n] - gs[1][n] for n in ["blocks.0.attn.qkv.weight", "blocks.1.mlp.w12.weight",
  1540	                                                          "final_layer.linear.weight"]}
  1541	    for n, du in deltas[False].items():
  1542	        dc = deltas[True][n]
  1543	        if du.norm() == 0:
  1544	            assert dc.norm() == 0, n
  1545	            continue
  1546	        rel = float((dc - du).norm() / du.norm())
  1547	        assert rel < 0.5, (n, rel)
  1548	
  1549	
  1550	_COMPILED_SET_C_N2_PROBE = r'''
  1551	import sys, torch
  1552	sys.path[:0] = ["tests", "."]
  1553	import test_looped as T
  1554	torch.cuda.get_rng_state = lambda *a, **k: None
  1555	torch.cuda.set_rng_state = lambda *a, **k: None
  1556	bad = {}
  1557	for mode, norm in T.FB_MODES:
  1558	    for n_loops in (2, 3, 4):
  1559	        b = T._set_c_isolated_missing_n(mode, norm, n_loops, 2)
  1560	        if b:
  1561	            bad[(mode, norm, n_loops)] = b
  1562	print("BAD", bad)
  1563	sys.exit(1 if bad else 0)
  1564	'''
  1565	
  1566	
  1567	def test_grad_passes_two_set_c_with_torch_compile_cpu(tmp_path):
  1568	    import os
  1569	    import shutil
  1570	    import subprocess
  1571	    import sys
  1572	    if shutil.which("g++") is None:
  1573	        pytest.skip("no C++ compiler for the inductor CPU backend")
  1574	    env = {k: v for k, v in os.environ.items() if k != "TORCHDYNAMO_DISABLE"}
  1575	    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
  1576	    p = subprocess.run([sys.executable, "-c", _COMPILED_SET_C_N2_PROBE], env=env, capture_output=True, text=True,
  1577	                       timeout=2400)
  1578	    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
  1579	
  1580	
  1581	def test_bp2_config():
  1582	    import yaml
  1583	    T = _train_mod()
  1584	    cfg = yaml.safe_load(open("configs/looped/A_loop_rms_bp2.yml"))
  1585	    base = yaml.safe_load(open("configs/looped/A_loop_rms.yml"))
  1586	    assert cfg["loop_grad_passes"] == 2 and cfg["loop_state_norm"] == "rms" and cfg["loop"] is True
  1587	    assert cfg["train_batch_size"] * cfg["gradient_accumulation_steps"] == 32
  1588	    assert cfg["train_batch_size"] * 2 == base["train_batch_size"]
  1589	    assert T.LOOPED_DEFAULTS["loop_grad_passes"] == 1
  1590	    for k in set(base) - {"train_batch_size", "gradient_accumulation_steps", "output_dir"}:
  1591	        assert cfg[k] == base[k], k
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

exec
/bin/bash -lc "git show 1f8aea1:tests/test_looped.py | nl -ba | sed -n '1,180p'; rg -n \"return_passes=True|return_passes\" <(git show 1f8aea1:tests/test_looped.py) <(git show 1f8aea1:looped_eval/mech.py) <(git show 1f8aea1:looped_eval/pipeline.py)" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 3ms:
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
    22	def grad_ok(g):
    23	    """A gradient is present: not None, every value finite, and not all zero (NaN/inf fail)."""
    24	    return g is not None and bool(torch.isfinite(g).all()) and bool(g.abs().sum() > 0)
    25	
    26	
    27	@pytest.fixture(autouse=True)
    28	def _no_cuda_rng(monkeypatch):
    29	    # the RCGM loss saves/restores the CUDA RNG state; make that a no-op on CPU
    30	    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda *a, **k: None)
    31	    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda *a, **k: None)
    32	
    33	
    34	def _models(seed=0):
    35	    torch.manual_seed(seed)
    36	    m0 = LightningDiT(**KW)
    37	    # give the zero-initialised head non-zero weights so outputs depend on the blocks
    38	    for p in m0.final_layer.parameters():
    39	        nn.init.normal_(p, std=0.1)
    40	    m1 = LightningDiT(**KW, loop_fuse=True)
    41	    m1.load_state_dict(m0.state_dict(), strict=False)
    42	    return m0, m1
    43	
    44	
    45	def _inputs(B=2, seed=1):
    46	    g = torch.Generator().manual_seed(seed)
    47	    x = torch.randn(B, 8, 8, 8, generator=g)
    48	    t = torch.rand(B, generator=g)
    49	    r = torch.rand(B, generator=g) * t
    50	    z = [torch.randn(B, 16, 32, generator=g)]
    51	    return x, t, r, z
    52	
    53	
    54	def test_default_model_has_no_loop_fuse_and_upstream_keys():
    55	    m0, m1 = _models()
    56	    assert m0.loop_fuse is None
    57	    assert not any(k.startswith("loop_fuse") for k in m0.state_dict())
    58	    assert set(m1.state_dict()) - set(m0.state_dict()) == {"loop_fuse.weight", "loop_fuse.bias"}
    59	    assert torch.count_nonzero(m1.loop_fuse.weight) == 0 and torch.count_nonzero(m1.loop_fuse.bias) == 0
    60	
    61	
    62	def test_upstream_state_dict_load_missing_keys():
    63	    m0, _ = _models()
    64	    looped = LightningDiT(**KW, loop_fuse=True)
    65	    msg = looped.load_state_dict(m0.state_dict(), strict=False)
    66	    assert sorted(msg.missing_keys) == ["loop_fuse.bias", "loop_fuse.weight"] and not msg.unexpected_keys
    67	    plain = LightningDiT(**KW)
    68	    msg = plain.load_state_dict(m0.state_dict(), strict=False)
    69	    assert not msg.missing_keys and not msg.unexpected_keys
    70	
    71	
    72	@pytest.mark.parametrize("flexible", [False, True])
    73	def test_zero_fuse_equivalence(flexible):
    74	    m0, m1 = _models()
    75	    m0.eval(), m1.eval()
    76	    x, t, r, z = _inputs()
    77	    with torch.no_grad():
    78	        f0 = m0.forward_flexible if flexible else m0.forward
    79	        f1 = m1.forward_flexible if flexible else m1.forward
    80	        ref = f0(x, t, r, z)
    81	        for n in (1, 2, 3, 4, 8):
    82	            assert torch.equal(f1(x, t, r, z, n_loops=n), ref)
    83	
    84	
    85	@pytest.mark.parametrize("flexible", [False, True])
    86	def test_nonzero_fuse_changes_output_only_for_two_or_more_loops(flexible):
    87	    m0, m1 = _models()
    88	    nn.init.normal_(m1.loop_fuse.weight, std=0.1)
    89	    nn.init.normal_(m1.loop_fuse.bias, std=0.1)
    90	    x, t, r, z = _inputs()
    91	    with torch.no_grad():
    92	        f1 = m1.forward_flexible if flexible else m1.forward
    93	        ref = m0(x, t, r, z)
    94	        assert torch.equal(f1(x, t, r, z, n_loops=1), ref)
    95	        for n in (2, 3):
    96	            assert (f1(x, t, r, z, n_loops=n) - ref).abs().max() > 1e-4
    97	
    98	
    99	def test_n_loops_without_loop_fuse_raises():
   100	    m0, _ = _models()
   101	    x, t, r, z = _inputs()
   102	    with pytest.raises(ValueError):
   103	        m0(x, t, r, z, n_loops=2)
   104	    with pytest.raises(ValueError):
   105	        m0.forward_flexible(x, t, r, z, n_loops=2)
   106	
   107	
   108	def _record_block_grad_mode(model):
   109	    seen = []
   110	    blk = model.blocks[0]
   111	    orig = blk.forward
   112	
   113	    def wrapped(*a, **k):
   114	        seen.append(torch.is_grad_enabled())
   115	        return orig(*a, **k)
   116	    blk.forward = wrapped
   117	    return seen
   118	
   119	
   120	@pytest.mark.parametrize("use_checkpoint", [False, True])
   121	def test_gradient_only_through_last_pass(use_checkpoint):
   122	    _, m1 = _models()
   123	    m1.use_checkpoint = use_checkpoint
   124	    nn.init.normal_(m1.loop_fuse.weight, std=0.1)
   125	    seen = _record_block_grad_mode(m1)
   126	    x, t, r, z = _inputs()
   127	    out = m1(x, t, r, z, n_loops=3)
   128	    # checkpoint(use_reentrant=True) runs the block forward under no_grad, then re-runs it in backward
   129	    if not use_checkpoint:
   130	        assert seen == [False, False, True]
   131	    else:
   132	        assert seen == [False, False, False]
   133	    out.square().mean().backward()
   134	    if use_checkpoint:
   135	        assert seen[-1] is True  # recomputation in backward happens for the last pass only
   136	        assert len(seen) == 4
   137	    assert grad_ok(m1.loop_fuse.weight.grad)
   138	    assert grad_ok(m1.x_embedder.proj.weight.grad)
   139	
   140	    # the gradient equals that of a manual "previous passes detached" computation
   141	    g_loop = {n: p.grad.clone() for n, p in m1.named_parameters() if p.grad is not None}
   142	    m1.zero_grad(set_to_none=True)
   143	    with torch.no_grad():
   144	        _, passes = m1(x, t, r, z, n_loops=2, return_passes=True)
   145	    h_prev = passes["hidden"][-1]
   146	    orig_fuse = m1.loop_fuse.forward
   147	    calls = []
   148	
   149	    def fuse_from_fixed_h(h):
   150	        calls.append(1)
   151	        return orig_fuse(h_prev)
   152	    m1.loop_fuse.forward = fuse_from_fixed_h
   153	    out2 = m1(x, t, r, z, n_loops=2)  # pass 2 input = x0 + loop_fuse(h_prev of the 3-loop run)
   154	    m1.loop_fuse.forward = orig_fuse
   155	    torch.testing.assert_close(out2, out.detach(), rtol=0, atol=1e-6)
   156	    out2.square().mean().backward()
   157	    for n, g in g_loop.items():
   158	        torch.testing.assert_close(m1.get_parameter(n).grad, g, rtol=1e-5, atol=1e-7)
   159	
   160	
   161	def test_no_grad_respected():
   162	    _, m1 = _models()
   163	    seen = _record_block_grad_mode(m1)
   164	    x, t, r, z = _inputs()
   165	    with torch.no_grad():
   166	        out = m1(x, t, r, z, n_loops=3)
   167	    assert seen == [False, False, False] and not out.requires_grad
   168	
   169	
   170	def test_return_passes():
   171	    _, m1 = _models()
   172	    nn.init.normal_(m1.loop_fuse.weight, std=0.1)
   173	    x, t, r, z = _inputs()
   174	    out, passes = m1(x, t, r, z, n_loops=3, return_passes=True)
   175	    assert len(passes["hidden"]) == 3 and len(passes["outputs"]) == 3
   176	    assert all(not h.requires_grad for h in passes["hidden"] + passes["outputs"])
   177	    assert out.requires_grad
   178	    torch.testing.assert_close(passes["outputs"][-1], out.detach())
   179	    with torch.no_grad():
   180	        for k in (1, 2):
/dev/fd/62:5:changing the model, exposing what return_passes does not: the anchor tokens x0 and the feedback
/dev/fd/61:256:        the model's own return_passes output bit for bit; otherwise this raises."""
/dev/fd/61:279:                u, passes = self.model(inp, t, r, z_fea, n_loops=n_loops, return_passes=True)
/dev/fd/63:144:        _, passes = m1(x, t, r, z, n_loops=2, return_passes=True)
/dev/fd/63:170:def test_return_passes():
/dev/fd/63:174:    out, passes = m1(x, t, r, z, n_loops=3, return_passes=True)
/dev/fd/63:397:        _, p = m_rms(x, t, r, z, n_loops=2, return_passes=True)
/dev/fd/63:608:        _, passes = m(x, t, r, z, n_loops=3, return_passes=True)
/dev/fd/63:630:        _, passes = m(x, t, r, z, n_loops=2, return_passes=True)
/dev/fd/63:642:def test_feedback_no_grad_respected_and_return_passes():
/dev/fd/63:650:    out, passes = m(x, t, r, z, n_loops=3, return_passes=True)
/dev/fd/63:1445:    _, passes = m(x, t, r, z, n_loops=3, return_passes=True)

exec
/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 TORCHDYNAMO_DISABLE=1 PYTHONPATH=. python - <<'PY'
import sys, torch
sys.path.insert(0, 'tests')
import test_looped as T
for ng in (2, 'all'):
    for ret in (False, True):
        m=T._looped_n('hidden', 'rms', ng)
        x,t,r,z=T._inputs_t()
        with T._bf16():
            val=m(x,t,r,z,n_loops=3,return_passes=ret)
        out=val[0] if ret else val
        names=['final_layer.linear.weight','final_layer.adaLN_modulation.1.weight','blocks.0.attn.qkv.weight','loop_fuse.weight']
        gs=torch.autograd.grad(out.float().square().mean(),[m.get_parameter(n) for n in names],allow_unused=True)
        print('ng',ng,'return',ret,[(n, g is None, None if g is None else float(g.abs().sum())) for n,g in zip(names,gs)])
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 1218ms:
/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
  import pynvml  # type: ignore[import]
Traceback (most recent call last):
  File "<stdin>", line 1, in <module>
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
/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 TORCHDYNAMO_DISABLE=1 PYTHONPATH=. python - <<'PY'
import sys, torch
sys.path.insert(0, 'tests')
import test_looped as T
for ng in (2, 'all'):
    for ret in (False, True):
        m=T._looped_n('hidden', 'rms', ng)
        x,t,r,z=T._inputs_t()
        with T._bf16():
            val=m(x,t,r,z,n_loops=3,return_passes=ret)
        out=val[0] if ret else val
        names=['final_layer.linear.weight','final_layer.adaLN_modulation.1.weight','blocks.0.attn.qkv.weight','loop_fuse.weight']
        gs=torch.autograd.grad(out.float().square().mean(),[m.get_parameter(n) for n in names],allow_unused=True)
        print('ng',ng,'return',ret,[(n, g is None, None if g is None else float(g.abs().sum())) for n,g in zip(names,gs)])
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 3469ms:
/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
  import pynvml  # type: ignore[import]
Traceback (most recent call last):
  File "<stdin>", line 3, in <module>
  File "/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py", line 13, in <module>
    from models.lightningdit import LightningDiT
  File "/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py", line 24, in <module>
    from .rmsnorm import RMSNorm
  File "/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/rmsnorm.py", line 8, in <module>
    import fairscale.nn.model_parallel.initialize as fs_init
ModuleNotFoundError: No module named 'fairscale'

exec
/bin/bash -lc "rg -n \"conda|python.*pytest|fairscale|PYTHONPATH\" project/reviews/gate2_feedback_r3_out.md | tail -n 80; command -v python; ls -d /home/cvlab20/anaconda3/envs/* 2>/dev/null | sed -n '1,100p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
160:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3713:/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 python -c \"import torch; print('torch', torch.__version__, 'cuda_available', torch.cuda.is_available(), 'bf16_cpu_autocast', hasattr(torch, 'clear_autocast_cache'))\" && PYTHONDONTWRITEBYTECODE=1 TORCHDYNAMO_DISABLE=1 PYTHONPATH=. pytest -q tests/test_looped.py -k 'autocast_bf16_all_gradients_present or autocast_gradients_match_fp32_direction or loss_sets_under_autocast_train_feedback' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
162:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3781:/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 python -c \"import torch; print('torch', torch.__version__, 'cuda_available', torch.cuda.is_available(), 'clear_cache', hasattr(torch, 'clear_autocast_cache'))\" && PYTHONDONTWRITEBYTECODE=1 TORCHDYNAMO_DISABLE=1 PYTHONPATH=. pytest -q tests/test_looped.py -k 'autocast_bf16_all_gradients_present or autocast_gradients_match_fp32_direction or loss_sets_under_autocast_train_feedback' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
2922:    13	  PYTHONPATH=. TORCH_HOME=$PWD/preset/ckpts/torch_cache CUDA_VISIBLE_DEVICES=<one free GPU> \
4765:3:  CUDA_VISIBLE_DEVICES="" TORCHDYNAMO_DISABLE=1 PYTHONPATH=. python -m pytest -q tests/test_looped.py
4778:     3	  CUDA_VISIBLE_DEVICES="" TORCHDYNAMO_DISABLE=1 PYTHONPATH=. python -m pytest -q tests/test_looped.py
4856:/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
4860:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/__init__.py", line 2161, in <module>
4863:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/functional.py", line 8, in <module>
4865:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/nn/__init__.py", line 8, in <module>
4868:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/nn/modules/__init__.py", line 1, in <module>
4871:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/nn/modules/module.py", line 17, in <module>
4873:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/__init__.py", line 8, in <module>
4877:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/__init__.py", line 1, in <module>
4881:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/dataloader.py", line 24, in <module>
4883:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/graph_settings.py", line 8, in <module>
4887:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/__init__.py", line 1, in <module>
4889:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/dataframe/__init__.py", line 1, in <module>
4893:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/dataframe/dataframes.py", line 4, in <module>
4895:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/_decorator.py", line 7, in <module>
4897:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/datapipe.py", line 17, in <module>
4899:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/_import_utils.py", line 31, in import_dill
4901:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/dill/__init__.py", line 33, in <module>
4905:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/dill/session.py", line 25, in <module>
4908:  File "/home/cvlab20/anaconda3/lib/python3.13/tempfile.py", line 315, in gettempdir
4911:  File "/home/cvlab20/anaconda3/lib/python3.13/tempfile.py", line 308, in _gettempdir
4913:  File "/home/cvlab20/anaconda3/lib/python3.13/tempfile.py", line 223, in _get_default_tempdir
4973:/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q tests/test_looped.py -k 'set_c_each_term_trains_every_module or gradient_call_is_self_contained or unlooped_control_set_c_matches_upstream_head' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
5289:/bin/bash -lc "TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q tests/test_looped.py -k 'autocast_gradients_with_torch_compile_cpu or set_c_isolated_terms_with_torch_compile_cpu' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
5612:     4	Run from the VOSR dir: PYTHONPATH=. python tests/gpu_zero_fuse_equiv.py"""
5680:/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:tests /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c \"import torch, test_looped as T; torch.cuda.get_rng_state=lambda *a,**k:None; torch.cuda.set_rng_state=lambda *a,**k:None; [(lambda m,terms: print(mode, {term:[n for n,g in zip([x for x,_ in m.named_parameters() if not(term=='v' and x.startswith('r_embedder'))], torch.autograd.grad(terms[term].float(),[p for n,p in m.named_parameters() if not(term=='v' and n.startswith('r_embedder'))],retain_graph=True,allow_unused=True)) if g is None or g.abs().sum()==0] for term in ('A','u','v')}))(T._looped(mode,norm), None) for mode,norm in []]\"" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
5685:/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:tests /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c '
5713:/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:tests /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c '
5735:/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:tests /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c '
5867:/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q tests/test_looped.py -k 'zero_fuse_equivalence or feedback_zero_init_equivalence or default_hidden_mode_matches_previous_algorithm or default_model_bit_identical_to_upstream_head or sampler_deterministic_uniform_and_isolated' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
/home/cvlab20/anaconda3/bin/python
/home/cvlab20/anaconda3/envs/4dgt_eb
/home/cvlab20/anaconda3/envs/NEF
/home/cvlab20/anaconda3/envs/TESTR_tair
/home/cvlab20/anaconda3/envs/VideoReward
/home/cvlab20/anaconda3/envs/abcnet_tair
/home/cvlab20/anaconda3/envs/ai504
/home/cvlab20/anaconda3/envs/anyflow_sf
/home/cvlab20/anaconda3/envs/c4g_eb
/home/cvlab20/anaconda3/envs/cl_BCI
/home/cvlab20/anaconda3/envs/cl_easi3r
/home/cvlab20/anaconda3/envs/cl_multinerf
/home/cvlab20/anaconda3/envs/cl_mvinpainter
/home/cvlab20/anaconda3/envs/cl_restormer
/home/cvlab20/anaconda3/envs/cl_spotless
/home/cvlab20/anaconda3/envs/cl_vgtw
/home/cvlab20/anaconda3/envs/cotracker3
/home/cvlab20/anaconda3/envs/cvr-eval
/home/cvlab20/anaconda3/envs/cvr-gen
/home/cvlab20/anaconda3/envs/da3
/home/cvlab20/anaconda3/envs/depthcues
/home/cvlab20/anaconda3/envs/desplat
/home/cvlab20/anaconda3/envs/dynpose_v2d
/home/cvlab20/anaconda3/envs/etc
/home/cvlab20/anaconda3/envs/fmri_py311
/home/cvlab20/anaconda3/envs/gam-libero
/home/cvlab20/anaconda3/envs/gard-dfrecon
/home/cvlab20/anaconda3/envs/gaussian_splatting
/home/cvlab20/anaconda3/envs/gr00t_n17
/home/cvlab20/anaconda3/envs/hb_ar
/home/cvlab20/anaconda3/envs/je_cosmos
/home/cvlab20/anaconda3/envs/je_leisaac
/home/cvlab20/anaconda3/envs/kubric
/home/cvlab20/anaconda3/envs/lagernvs
/home/cvlab20/anaconda3/envs/lagernvs_eb
/home/cvlab20/anaconda3/envs/mgld-vsr
/home/cvlab20/anaconda3/envs/movies_eb
/home/cvlab20/anaconda3/envs/mvgenmaster_yeji
/home/cvlab20/anaconda3/envs/mvr
/home/cvlab20/anaconda3/envs/neoverse_eb
/home/cvlab20/anaconda3/envs/nopo4d_eb
/home/cvlab20/anaconda3/envs/pho_cosmos
/home/cvlab20/anaconda3/envs/pho_dit4sr
/home/cvlab20/anaconda3/envs/pho_fmri_eeg
/home/cvlab20/anaconda3/envs/pho_mvr
/home/cvlab20/anaconda3/envs/pho_robocasa
/home/cvlab20/anaconda3/envs/pho_tair
/home/cvlab20/anaconda3/envs/pho_unit
/home/cvlab20/anaconda3/envs/rae
/home/cvlab20/anaconda3/envs/re10k
/home/cvlab20/anaconda3/envs/reflex
/home/cvlab20/anaconda3/envs/robocasa_bench
/home/cvlab20/anaconda3/envs/robotwin_bench
/home/cvlab20/anaconda3/envs/robust_vggt
/home/cvlab20/anaconda3/envs/self_forcing
/home/cvlab20/anaconda3/envs/som
/home/cvlab20/anaconda3/envs/sonjooho
/home/cvlab20/anaconda3/envs/synth_distractor_bproc
/home/cvlab20/anaconda3/envs/trackcraft3r
/home/cvlab20/anaconda3/envs/vbench
/home/cvlab20/anaconda3/envs/vggt
/home/cvlab20/anaconda3/envs/vggt4d
/home/cvlab20/anaconda3/envs/vggt_yeji
/home/cvlab20/anaconda3/envs/vggt_yeji_facescape
/home/cvlab20/anaconda3/envs/videophy
/home/cvlab20/anaconda3/envs/vidqual
/home/cvlab20/anaconda3/envs/waft

exec
/bin/bash -lc "CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 TORCHDYNAMO_DISABLE=1 PYTHONPATH=.:tests /mnt/sde/hyunbin/LoopedVOSR/env/bin/python - <<'PY'
import torch
import test_looped as T
for ng in (2, 'all'):
    for ret in (False, True):
        m=T._looped_n('hidden', 'rms', ng)
        x,t,r,z=T._inputs_t()
        with T._bf16():
            val=m(x,t,r,z,n_loops=3,return_passes=ret)
        out=val[0] if ret else val
        names=['final_layer.linear.weight','final_layer.adaLN_modulation.1.weight','blocks.0.attn.qkv.weight','loop_fuse.weight']
        gs=torch.autograd.grad(out.float().square().mean(),[m.get_parameter(n) for n in names],allow_unused=True)
        print('ng',ng,'return',ret,[(n, g is None, None if g is None else float(g.abs().sum())) for n,g in zip(names,gs)])
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 10145ms:
The installed version of bitsandbytes was compiled without GPU support. 8-bit optimizers, 8-bit multiplication, and GPU quantization are unavailable.
ng 2 return False [('final_layer.linear.weight', False, 1.2913596630096436), ('final_layer.adaLN_modulation.1.weight', False, 0.19702492654323578), ('blocks.0.attn.qkv.weight', False, 0.14000043272972107), ('loop_fuse.weight', False, 0.8066070079803467)]
ng 2 return True [('final_layer.linear.weight', True, None), ('final_layer.adaLN_modulation.1.weight', True, None), ('blocks.0.attn.qkv.weight', False, 0.14000043272972107), ('loop_fuse.weight', False, 0.8066070079803467)]
ng all return False [('final_layer.linear.weight', False, 1.2913596630096436), ('final_layer.adaLN_modulation.1.weight', False, 0.19702492654323578), ('blocks.0.attn.qkv.weight', False, 0.14626027643680573), ('loop_fuse.weight', False, 0.8066070079803467)]
ng all return True [('final_layer.linear.weight', True, None), ('final_layer.adaLN_modulation.1.weight', True, None), ('blocks.0.attn.qkv.weight', False, 0.14626027643680573), ('loop_fuse.weight', False, 0.8066070079803467)]

exec
/bin/bash -lc "CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 TORCHDYNAMO_DISABLE=1 PYTHONPATH=.:tests /mnt/sde/hyunbin/LoopedVOSR/env/bin/python - <<'PY'
import torch
import test_looped as T
for mode,norm in T.FB_MODES:
  for ng in (2,'all'):
    a=T._looped_n(mode,norm,ng); b=T._looped_n(mode,norm,ng); b.load_state_dict(a.state_dict()); b.use_checkpoint=True
    x,t,r,z=T._inputs_t()
    oa=a(x,t,r,z,n_loops=4); ob=b(x,t,r,z,n_loops=4)
    ga=T._all_grads(a,oa); gb=T._all_grads(b,ob)
    bad=[]
    for n in ga:
      if (ga[n] is None)"'!=(gb[n] is None) or (ga[n] is not None and not torch.allclose(ga[n],gb[n],rtol=1e-5,atol=1e-7)):
        bad.append(n)
    print(mode,norm,ng,'"'out',float((oa-ob).abs().max()),'bad',bad[:5],len(bad))
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 15877ms:
The installed version of bitsandbytes was compiled without GPU support. 8-bit optimizers, 8-bit multiplication, and GPU quantization are unavailable.
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/checkpoint.py:87: UserWarning: None of the inputs have requires_grad=True. Gradients will be None
  warnings.warn(
Traceback (most recent call last):
  File "<stdin>", line 8, in <module>
  File "/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py", line 1347, in _all_grads
    return dict(zip(names, torch.autograd.grad(out.float().square().mean(), [m.get_parameter(n) for n in names],
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/autograd/__init__.py", line 496, in grad
    result = _engine_run_backward(
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/autograd/graph.py", line 825, in _engine_run_backward
    return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/autograd/function.py", line 307, in apply
    return user_fn(self, *args)
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/checkpoint.py", line 270, in backward
    raise RuntimeError(
RuntimeError: When use_reentrant=True, torch.utils.checkpoint is incompatible with .grad() or passing an `inputs` parameter to .backward(). To resolve this error, you can either set use_reentrant=False, or call .backward() without passing the `inputs` argument.

exec
/bin/bash -lc "CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 TORCHDYNAMO_DISABLE=1 PYTHONPATH=.:tests /mnt/sde/hyunbin/LoopedVOSR/env/bin/python - <<'PY'
import torch
import test_looped as T
for mode,norm in T.FB_MODES:
  for ng in (2,'all'):
    a=T._looped_n(mode,norm,ng); b=T._looped_n(mode,norm,ng); b.load_state_dict(a.state_dict()); b.use_checkpoint=True
    x,t,r,z=T._inputs_t()
    oa=a(x,t,r,z,n_loops=4); ob=b(x,t,r,z,n_loops=4)
    oa.float().square().mean().backward(); ob.float().square().mean().backward()
    bad=[]
    for (n,pa),(n2,pb) in zip(a.named_parameters(),b.named_parameters()):
      assert n==n2
      if (pa.grad is None)"'!=(pb.grad is None) or (pa.grad is not None and not torch.allclose(pa.grad,pb.grad,rtol=1e-5,atol=1e-7)):
        bad.append((n, None if pa.grad is None else float(pa.grad.norm()), None if pb.grad is None else float(pb.grad.norm())))
    print(mode,norm,ng,'"'out',float((oa-ob).abs().max()),'bad',bad[:5],len(bad))
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
codex
A focused probe exposed one real edge-case regression: under bf16, `return_passes=True` in hidden-feedback mode can make the diagnostic head populate autocast’s cache under `no_grad`, after the cache has already been cleared for the carry region. The final head then loses all parameter gradients. I’m checking whether any additional issue appears with activation checkpointing and whether this affects production call sites or only gradient-bearing diagnostics.
 exited 130 in 172881ms:
The installed version of bitsandbytes was compiled without GPU support. 8-bit optimizers, 8-bit multiplication, and GPU quantization are unavailable.
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/checkpoint.py:87: UserWarning: None of the inputs have requires_grad=True. Gradients will be None
  warnings.warn(
hidden none 2 out 0.0 bad [] 0
hidden none all out 0.0 bad [] 0
hidden rms 2 out 0.0 bad [] 0
hidden rms all out 0.0 bad [] 0
hq none 2 out 0.0 bad [] 0
hq none all out 0.0 bad [] 0
Traceback (most recent call last):
  File "<stdin>", line 8, in <module>
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/_tensor.py", line 581, in backward
    torch.autograd.backward(
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/autograd/__init__.py", line 347, in backward
    _engine_run_backward(
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/autograd/graph.py", line 825, in _engine_run_backward
    return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass
KeyboardInterrupt

exec
/bin/bash -lc "rg -n \"use_checkpoint|loop_grad_passes|train_feedback_only|loop_min_depth\" configs train_vosr_distill.py models tests -g '*.yml' -g '*.py'; git show 1f8aea1:models/lightningdit.py | nl -ba | sed -n '90,340p'; git show 1f8aea1"'^:models/lightningdit.py | nl -ba | sed -n '"'575,640p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 27ms:
train_vosr_distill.py:263:            continue  # frozen (train_feedback_only): keep the EMA copy bit-identical. Upstream freezes nothing.
train_vosr_distill.py:348:                       train_feedback_only=False, loop_min_depth=1, loop_grad_passes=1)
train_vosr_distill.py:404:    """Fail loudly on inconsistent loop keys (train_feedback_only, loop_min_depth, placeholder ckpt)."""
train_vosr_distill.py:405:    if not 1 <= args.loop_min_depth <= args.loop_max_depth:
train_vosr_distill.py:406:        raise ValueError(f"need 1 <= loop_min_depth ({args.loop_min_depth}) <= loop_max_depth ({args.loop_max_depth})")
train_vosr_distill.py:407:    if args.loop_min_depth != 1 and not args.loop:
train_vosr_distill.py:408:        raise ValueError("loop_min_depth != 1 requires loop: true")
train_vosr_distill.py:409:    if args.train_feedback_only and not args.loop:
train_vosr_distill.py:410:        raise ValueError("train_feedback_only requires loop: true")
train_vosr_distill.py:411:    if args.train_feedback_only and args.loop_min_depth < 2:
train_vosr_distill.py:412:        raise ValueError("train_feedback_only requires loop_min_depth >= 2 (a 1-pass step has no trainable "
train_vosr_distill.py:420:    """train_feedback_only: only loop_fuse.* / loop_embed.* stay trainable."""
train_vosr_distill.py:431:        assert fuse, "train_feedback_only requires loop: true"
train_vosr_distill.py:619:        loop_grad_passes=args.loop_grad_passes,
train_vosr_distill.py:621:    if args.train_feedback_only:  # before the optimizer and the EMA copy are built
train_vosr_distill.py:659:    params_to_optimize = optimizer_params(model, args.learning_rate, args.loop_fuse_lr_mult, args.train_feedback_only)
train_vosr_distill.py:946:                n_loops = sample_n_loops(args.seed or 0, global_step, args.loop_max_depth, args.loop_min_depth) if args.loop else 1
tests/test_eval_mech.py:429:    a = _args(loop=True, loop_feedback='hq', loop_min_depth=2, loop_max_depth=4, train_feedback_only=True)
tests/test_eval_mech.py:435:def test_loop_grad_passes_is_training_only(grad_passes):
tests/test_eval_mech.py:436:    a = _args(loop=True, loop_feedback='hidden', loop_grad_passes=grad_passes)
models/lightningdit.py:359:        use_checkpoint=False,
models/lightningdit.py:367:        loop_grad_passes=1,
models/lightningdit.py:379:        self.use_checkpoint = use_checkpoint
models/lightningdit.py:446:        assert loop_grad_passes == 'all' or (isinstance(loop_grad_passes, int) and loop_grad_passes >= 1), \
models/lightningdit.py:447:            loop_grad_passes
models/lightningdit.py:448:        assert loop_fuse or loop_grad_passes == 1, "loop_grad_passes other than 1 requires loop_fuse=True"
models/lightningdit.py:449:        self.loop_grad_passes = loop_grad_passes
models/lightningdit.py:587:        The last loop_grad_passes passes carry gradient (default: the last only), and the state fed from one
models/lightningdit.py:595:        use_checkpoint = self.use_checkpoint
models/lightningdit.py:599:        n_grad = n_loops if self.loop_grad_passes == 'all' else min(self.loop_grad_passes, n_loops)
models/lightningdit.py:615:                    if use_checkpoint:
tests/test_looped.py:120:@pytest.mark.parametrize("use_checkpoint", [False, True])
tests/test_looped.py:121:def test_gradient_only_through_last_pass(use_checkpoint):
tests/test_looped.py:123:    m1.use_checkpoint = use_checkpoint
tests/test_looped.py:129:    if not use_checkpoint:
tests/test_looped.py:134:    if use_checkpoint:
tests/test_looped.py:1117:    for ok in (_cfg(), _cfg(loop=True), _cfg(loop=True, loop_min_depth=2),
tests/test_looped.py:1118:               _cfg(loop=True, train_feedback_only=True, loop_min_depth=2),
tests/test_looped.py:1119:               _cfg(loop=True, train_feedback_only=True, loop_min_depth=4)):
tests/test_looped.py:1121:    for bad in (_cfg(loop=True, train_feedback_only=True),                       # min depth 1
tests/test_looped.py:1122:                _cfg(loop=False, train_feedback_only=True, loop_min_depth=2),    # not looped
tests/test_looped.py:1123:                _cfg(loop=True, loop_min_depth=5),                               # min > max
tests/test_looped.py:1124:                _cfg(loop=True, loop_min_depth=0),
tests/test_looped.py:1125:                _cfg(loop=False, loop_min_depth=2),
tests/test_looped.py:1178:def test_train_feedback_only_keeps_backbone_bit_identical(mode, norm, loss_set):
tests/test_looped.py:1206:def test_train_feedback_only_lr_mult_and_requires_grad():
tests/test_looped.py:1233:    """Why train_feedback_only requires loop_min_depth >= 2: a 1-pass call has nothing to backprop into."""
tests/test_looped.py:1270:def test_ddp_train_feedback_only():
tests/test_looped.py:1288:        assert cfg["train_feedback_only"] is True and cfg["loop_min_depth"] == 2 and cfg["loop"] is True
tests/test_looped.py:1298:# ---------------- T3: gradient through the last N passes (loop_grad_passes) ----------------
tests/test_looped.py:1305:    m = LightningDiT(**KW, loop_fuse=True, loop_feedback=mode, loop_state_norm=norm, loop_grad_passes=n_grad)
tests/test_looped.py:1452:            LightningDiT(**KW, loop_fuse=True, loop_grad_passes=bad)
tests/test_looped.py:1454:        LightningDiT(**KW, loop_grad_passes=2)          # not looped
tests/test_looped.py:1455:    assert LightningDiT(**KW, loop_fuse=True, loop_grad_passes="all").loop_grad_passes == "all"
tests/test_looped.py:1586:    assert cfg["loop_grad_passes"] == 2 and cfg["loop_state_norm"] == "rms" and cfg["loop"] is True
tests/test_looped.py:1589:    assert T.LOOPED_DEFAULTS["loop_grad_passes"] == 1
configs/looped/A_fb_hq_frozen.yml:114:train_feedback_only: true
configs/looped/A_fb_hq_frozen.yml:115:loop_min_depth: 2
configs/looped/A_loop_rms_bp2.yml:1:# Looped VOSR, run A_loop_rms_bp2: A_loop_rms (loss set A, hidden feedback RMS-normalised, n_loops ~ U{1..4}) with gradient through the last 2 passes (loop_grad_passes: 2).
configs/looped/A_loop_rms_bp2.yml:114:loop_grad_passes: 2
configs/looped/A_fb_rms_frozen.yml:114:train_feedback_only: true
configs/looped/A_fb_rms_frozen.yml:115:loop_min_depth: 2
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
   331	def _detach(z):
   332	    return z.detach() if torch.is_tensor(z) else z
   333	
   334	
   335	def _autocast_active():
   336	    return torch.is_autocast_enabled('cuda') or torch.is_autocast_enabled('cpu')
   337	
   338	
   339	class LightningDiT(nn.Module):
   340	    """
   575	        return f
   576	
   577	    def _loop_blocks_and_head(self, x0, c0, c, z, feat_rope, n_loops=1, return_passes=False, x_in=None, t_raw=None):
   578	        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
   579	        anchor tokens x0 (pass k>1 input: x0 + feedback from pass k-1, see _feedback); head on the
   580	        last pass (and, without gradient, on earlier passes when the feedback or return_passes needs it).
   581	        Only the last pass carries gradient; an enclosing no_grad is respected."""
   582	        n_loops = int(n_loops)
   583	        if n_loops < 1:
   584	            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
   585	        if n_loops > 1 and self.loop_fuse is None and self.loop_embed is None:
   586	            raise ValueError("n_loops > 1 requires a model built with loop_fuse=True")
   587	        use_checkpoint = self.use_checkpoint
   588	        grad_enabled = torch.is_grad_enabled()
   589	        hidden, outputs = [], []
   590	        h = u_prev = None
   591	        for k in range(n_loops):
   592	            last = (k == n_loops - 1)
   593	            # Non-last passes see detached inputs: numerically identical, and they then hit the same
   594	            # torch.compile graphs as other no-grad calls (requires_grad is part of the guards).
   595	            xa, ca, za = (x0, c0, z) if last else (x0.detach(), c0.detach(), _detach(z))
   596	            if last and k > 0 and grad_enabled and _autocast_active():
   597	                # Autocast caches the low-precision cast of a weight at its first use inside the autocast
   598	                # context, also under no_grad. Casts made in the earlier (no-grad) passes carry no graph;
   599	                # reusing them here would cut those weights out of backward. Re-cast for the last pass.
   600	                torch.clear_autocast_cache()
   601	            with torch.set_grad_enabled(grad_enabled and last):
   602	                x = xa if h is None else xa + self._feedback(h, u_prev, x_in, t_raw)
   603	                for block in self.blocks:
   604	                    if use_checkpoint:
   605	                        x = checkpoint(block, x, ca, za, feat_rope, use_reentrant=True)
   606	                    else:
   607	                        x = block(x, ca, za, feat_rope)
   608	                h = x
   609	                if last:
   610	                    x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
   611	                    out = self.unpatchify(x)                  # (N, out_channels, H, W)
   612	                elif self.loop_embed is not None or return_passes:
   613	                    with torch.no_grad():
   614	                        u_prev = self.unpatchify(self.final_layer(h, c.detach())).detach()
   615	                if return_passes:
   616	                    hidden.append(h.detach())
   617	                    outputs.append(out.detach() if last else u_prev)
   618	        if return_passes:
   619	            return out, {"hidden": hidden, "outputs": outputs}
   620	        return out
   621	    
   622	    def _get_dynamic_rope(self, hw_seq_len, device, dtype):
   623	        """
   624	        Dynamically generate RoPE for variable-size inputs.
   625	
   626	        Args:
   627	            hw_seq_len: patch grid side length (H // patch_size)
   628	            device: target device
   629	            dtype: target dtype
   630	        Returns:
   631	            A temporary RoPE forward callable.
   632	        """
   633	        if not self.use_rope:
   634	            return None
   635	
   636	        half_head_dim = self.hidden_size // self.num_heads // 2
   637	        pt_seq_len = self.x_embedder.img_size[0] // self.patch_size
   638	
   639	        from einops import repeat
   640	        theta = 10000

exec
/bin/bash -lc "TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q tests/test_looped.py -k 'grad_passes and not torch_compile' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc "git show 1f8aea1:tests/test_looped.py | nl -ba | sed -n '540,730p'; git show 1f8aea1:tests/test_looped.py | nl -ba | sed -n '880,1110p'; git diff --check 1f8aea1"'^ 1f8aea1' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 2 in 0ms:
   540	def _models_fb(mode, seed=0):
   541	    m0, _ = _models(seed)
   542	    m = LightningDiT(**KW, loop_fuse=True, loop_feedback=mode)
   543	    msg = m.load_state_dict(m0.state_dict(), strict=False)
   544	    return m0, m, msg
   545	
   546	
   547	def _inputs_t(B=3, seed=2):
   548	    x, _, _, z = _inputs(B=B, seed=seed)
   549	    t = torch.tensor([1.0, 0.6, 0.25])[:B]          # different t per sample
   550	    r = torch.tensor([0.0, 0.3, 0.25])[:B]          # incl. r > 0 and r == t
   551	    return x, t, r, z
   552	
   553	
   554	def test_feedback_modules_and_keys_per_mode():
   555	    expect = {"hidden": {"loop_fuse.weight", "loop_fuse.bias"},
   556	              "hq": {"loop_embed.proj.weight", "loop_embed.proj.bias"},
   557	              "both": {"loop_fuse.weight", "loop_fuse.bias", "loop_embed.proj.weight", "loop_embed.proj.bias"}}
   558	    for mode, keys in expect.items():
   559	        m0, m, msg = _models_fb(mode)
   560	        assert set(m.state_dict()) - set(m0.state_dict()) == keys
   561	        assert set(msg.missing_keys) == keys and not msg.unexpected_keys
   562	        assert all(torch.count_nonzero(m.get_parameter(k)) == 0 for k in keys)
   563	        assert (m.loop_fuse is None) == (mode == "hq") and (m.loop_embed is None) == (mode == "hidden")
   564	    # default ctor == 'hidden'; non-looped model has no feedback modules
   565	    assert set(LightningDiT(**KW, loop_fuse=True).state_dict()) == set(_models_fb("hidden")[1].state_dict())
   566	    plain = LightningDiT(**KW)
   567	    assert plain.loop_fuse is None and plain.loop_embed is None
   568	    with pytest.raises(AssertionError):
   569	        LightningDiT(**KW, loop_feedback="hq")       # feedback mode without looping
   570	    with pytest.raises(AssertionError):
   571	        LightningDiT(**KW, loop_fuse=True, loop_feedback="pixels")
   572	
   573	
   574	@pytest.mark.parametrize("mode", ["hq", "both"])
   575	@pytest.mark.parametrize("flexible", [False, True])
   576	def test_feedback_zero_init_equivalence(mode, flexible):
   577	    m0, m, _ = _models_fb(mode)
   578	    x, t, r, z = _inputs_t()
   579	    with torch.no_grad():
   580	        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
   581	        f = m.forward_flexible if flexible else m
   582	        for n in (1, 2, 3, 4):
   583	            assert torch.equal(f(x, t, r, z, n_loops=n), ref)
   584	
   585	
   586	@pytest.mark.parametrize("flexible", [False, True])
   587	def test_hq_nonzero_embed_changes_output_only_for_two_or_more_loops(flexible):
   588	    m0, m, _ = _models_fb("hq")
   589	    nn.init.normal_(m.loop_embed.proj.weight, std=0.1)
   590	    nn.init.normal_(m.loop_embed.proj.bias, std=0.1)
   591	    x, t, r, z = _inputs_t()
   592	    with torch.no_grad():
   593	        f = m.forward_flexible if flexible else m
   594	        ref = m0(x, t, r, z)
   595	        assert torch.equal(f(x, t, r, z, n_loops=1), ref)
   596	        for n in (2, 3):
   597	            assert (f(x, t, r, z, n_loops=n) - ref).abs().max() > 1e-4
   598	
   599	
   600	def test_hq_fed_back_tensor_is_clean_latent_estimate():
   601	    _, m, _ = _models_fb("both")
   602	    for p in (m.loop_embed.proj.weight, m.loop_fuse.weight):
   603	        nn.init.normal_(p, std=0.05)
   604	    seen = []
   605	    m.loop_embed.register_forward_pre_hook(lambda mod, inp: seen.append(inp[0].detach().clone()))
   606	    x, t, r, z = _inputs_t()
   607	    with torch.no_grad():
   608	        _, passes = m(x, t, r, z, n_loops=3, return_passes=True)
   609	    assert len(seen) == 2                                # passes 2 and 3
   610	    z_t = x[:, -4:]
   611	    for k in (0, 1):
   612	        expected = z_t - t.view(-1, 1, 1, 1) * passes["outputs"][k]
   613	        torch.testing.assert_close(seen[k], expected, rtol=0, atol=1e-6)
   614	
   615	
   616	def test_feedback_gradient_only_through_last_pass():
   617	    _, m, _ = _models_fb("both")
   618	    for p in (m.loop_embed.proj.weight, m.loop_embed.proj.bias, m.loop_fuse.weight):
   619	        nn.init.normal_(p, std=0.05)
   620	    seen = _record_block_grad_mode(m)
   621	    x, t, r, z = _inputs_t()
   622	    out = m(x, t, r, z, n_loops=3)
   623	    assert seen == [False, False, True]
   624	    out.square().mean().backward()
   625	    assert grad_ok(m.loop_embed.proj.weight.grad) and grad_ok(m.loop_fuse.weight.grad)
   626	    g_loop = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
   627	    # same as feeding pass 3 a fixed (detached) pass-2 state: nothing flows into earlier passes
   628	    m.zero_grad(set_to_none=True)
   629	    with torch.no_grad():
   630	        _, passes = m(x, t, r, z, n_loops=2, return_passes=True)
   631	    h2, u2 = passes["hidden"][-1], passes["outputs"][-1]
   632	    orig = m._feedback
   633	    m._feedback = lambda h, u, x_in, t_raw: orig(h2, u2, x_in, t_raw)
   634	    out2 = m(x, t, r, z, n_loops=2)
   635	    del m._feedback
   636	    torch.testing.assert_close(out2, out.detach(), rtol=0, atol=1e-6)
   637	    out2.square().mean().backward()
   638	    for n, g in g_loop.items():
   639	        torch.testing.assert_close(m.get_parameter(n).grad, g, rtol=1e-5, atol=1e-7)
   640	
   641	
   642	def test_feedback_no_grad_respected_and_return_passes():
   643	    _, m, _ = _models_fb("hq")
   644	    nn.init.normal_(m.loop_embed.proj.weight, std=0.05)
   645	    seen = _record_block_grad_mode(m)
   646	    x, t, r, z = _inputs_t()
   647	    with torch.no_grad():
   648	        out = m(x, t, r, z, n_loops=3)
   649	    assert seen == [False, False, False] and not out.requires_grad
   650	    out, passes = m(x, t, r, z, n_loops=3, return_passes=True)
   651	    assert len(passes["hidden"]) == 3 and len(passes["outputs"]) == 3
   652	    assert all(not v.requires_grad for v in passes["hidden"] + passes["outputs"])
   653	    torch.testing.assert_close(passes["outputs"][-1], out.detach())
   654	    with torch.no_grad():
   655	        for k in (1, 2):
   656	            torch.testing.assert_close(passes["outputs"][k - 1], m(x, t, r, z, n_loops=k))
   657	
   658	
   659	def _reference_hidden_loop(m, x, t, r, z, n_loops):
   660	    """The pre-loop_feedback algorithm, written out: x0 + loop_fuse(state(h)) on every later pass."""
   661	    x0 = m.x_embedder(x)
   662	    c = m.t_embedder(t) + m.r_embedder(r) * (t - r).unsqueeze(-1)
   663	    c0 = m.t_block(c)
   664	    zz = m.mlp_ca(m.layer_norm(z[0]))
   665	    h = None
   666	    for _ in range(n_loops):
   667	        a = x0 if h is None else x0 + m.loop_fuse(m._loop_state(h))
   668	        for blk in m.blocks:
   669	            a = blk(a, c0, zz, m.feat_rope)
   670	        h = a
   671	    return m.unpatchify(m.final_layer(h, c))
   672	
   673	
   674	@pytest.mark.parametrize("norm", ["none", "rms"])
   675	def test_default_hidden_mode_matches_previous_algorithm(norm):
   676	    m0, _ = _models()
   677	    m = LightningDiT(**KW, loop_fuse=True, loop_state_norm=norm)   # loop_feedback defaults to 'hidden'
   678	    m.load_state_dict(m0.state_dict(), strict=False)
   679	    nn.init.normal_(m.loop_fuse.weight, std=0.05)
   680	    x, t, r, z = _inputs_t()
   681	    with torch.no_grad():
   682	        for n in (1, 2, 3):
   683	            assert torch.equal(m(x, t, r, z, n_loops=n), _reference_hidden_loop(m, x, t, r, z, n))
   684	
   685	
   686	def test_default_model_bit_identical_to_upstream_head(tmp_path):
   687	    import importlib
   688	    import shutil
   689	    import subprocess
   690	    import sys
   691	    try:
   692	        src = subprocess.run(["git", "show", "HEAD:models/lightningdit.py"], capture_output=True, text=True,
   693	                             check=True).stdout
   694	    except Exception:
   695	        pytest.skip("git HEAD not available")
   696	    pkg = tmp_path / "upstream_models"
   697	    shutil.copytree("models", pkg)
   698	    (pkg / "lightningdit.py").write_text(src)
   699	    sys.path.insert(0, str(tmp_path))
   700	    try:
   701	        up = importlib.import_module("upstream_models.lightningdit")
   702	    finally:
   703	        sys.path.pop(0)
   704	    torch.manual_seed(0)
   705	    mu = up.LightningDiT(**KW)
   706	    for p in mu.final_layer.parameters():
   707	        nn.init.normal_(p, std=0.1)
   708	    m = LightningDiT(**KW)
   709	    m.load_state_dict(mu.state_dict(), strict=True)
   710	    assert list(m.state_dict()) == list(mu.state_dict())
   711	    x, t, r, z = _inputs_t()
   712	    with torch.no_grad():
   713	        assert torch.equal(m(x, t, r, z), mu(x, t, r, z))
   714	        assert torch.equal(m.forward_flexible(x, t, r, z), mu.forward_flexible(x, t, r, z))
   715	
   716	
   717	def test_strict_init_per_feedback_mode():
   718	    T = _train_mod()
   719	    m0, _ = _models()
   720	    sd = {k: v for k, v in m0.state_dict().items() if "rope" not in k}
   721	    for mode in ("hidden", "hq", "both"):
   722	        m = LightningDiT(**KW, loop_fuse=True, loop_feedback=mode)
   723	        msg = m.load_state_dict(sd, strict=False)
   724	        T.check_strict_init(msg.missing_keys, msg.unexpected_keys, [], True, mode)
   725	        assert T.feedback_keys(True, mode) == {k for k in m.state_dict() if k.startswith(T.FEEDBACK_PREFIXES)}
   726	        for other in {"hidden", "hq", "both"} - {mode}:
   727	            with pytest.raises(ValueError):
   728	                T.check_strict_init(msg.missing_keys, msg.unexpected_keys, [], True, other)
   729	        with pytest.raises(ValueError):
   730	            T.check_strict_init(msg.missing_keys, msg.unexpected_keys, [], False, mode)
   880	sys.exit(1 if bad else 0)
   881	'''
   882	
   883	
   884	def test_autocast_gradients_with_torch_compile_cpu(tmp_path):
   885	    """Same as test_autocast_bf16_all_gradients_present, with the model's @torch.compile active
   886	    (inductor CPU backend; needs a C++ compiler). Runs in a subprocess without TORCHDYNAMO_DISABLE."""
   887	    import os
   888	    import shutil
   889	    import subprocess
   890	    import sys
   891	    if shutil.which("g++") is None:
   892	        pytest.skip("no C++ compiler for the inductor CPU backend")
   893	    env = {k: v for k, v in os.environ.items() if k != "TORCHDYNAMO_DISABLE"}
   894	    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
   895	    p = subprocess.run([sys.executable, "-c", _COMPILED_PROBE], env=env, capture_output=True, text=True, timeout=1500)
   896	    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]
   897	
   898	
   899	# ---------------- FB-01 round 2: every gradient call self-contained (entry clear) ----------------
   900	
   901	PREFIX = ["x_embedder.proj.weight", "x_embedder.proj.bias", "t_embedder.mlp.0.weight", "t_embedder.mlp.2.weight",
   902	          "r_embedder.mlp.0.weight", "r_embedder.mlp.2.weight", "t_block.1.weight", "mlp_ca.fc1.weight", "mlp_ca.fc2.weight"]
   903	CORE = ["blocks.1.mlp.w12.weight", "blocks.0.attn.qkv.weight", "final_layer.linear.weight"]
   904	MODES = [("hidden", "none"), ("hidden", "rms"), ("hq", "none"), ("both", "none")]
   905	
   906	
   907	def _set_c_terms(m, n_loops, seed=0, tea_seed=1):
   908	    """Run set C through the real vosr.loss_set_c inside one bf16 autocast context; return the graph-
   909	    bearing terms: A (reconstruction), u (RCGM consistency), v (velocity) and the total."""
   910	    torch.manual_seed(tea_seed)
   911	    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
   912	    vosr = _vosr()
   913	    dec, lpips_fn = _decoder_and_lpips()
   914	    g = torch.Generator().manual_seed(seed)
   915	    lq, hq = torch.randn(2, 4, 8, 8, generator=g), torch.randn(2, 4, 8, 8, generator=g)
   916	    z, gt = [torch.randn(2, 16, 32, generator=g)], torch.rand(2, 3, 16, 16, generator=g) * 2 - 1
   917	    cap = {}
   918	    orig_a, orig_u = vosr.loss_recon_onestep, vosr._rcgm_consistency
   919	
   920	    def cap_a(*a, **k):
   921	        out = orig_a(*a, **k)
   922	        cap["A"] = out[0]
   923	        return out
   924	
   925	    def cap_u(*a, **k):
   926	        cap["u"] = orig_u(*a, **k)
   927	        return cap["u"]
   928	    vosr.loss_recon_onestep, vosr._rcgm_consistency = cap_a, cap_u
   929	    torch.manual_seed(seed)
   930	    with _bf16():
   931	        loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=n_loops,
   932	                                     lambda_recon=0.5)
   933	    loss_b = loss - 0.5 * cap["A"]
   934	    return {"A": cap["A"], "u": cap["u"], "v": loss_b - cap["u"], "total": loss}  # u_weight = 1
   935	
   936	
   937	def _grads(term, m, names):
   938	    params = [m.get_parameter(n) for n in names]
   939	    gs = torch.autograd.grad(term.float(), params, retain_graph=True, allow_unused=True)
   940	    return dict(zip(names, gs))
   941	
   942	
   943	def _missing(gd):
   944	    return sorted(n for n, g in gd.items() if not grad_ok(g))
   945	
   946	
   947	def _set_c_isolated_missing(mode, norm, n_loops):
   948	    m = _looped(mode, norm)
   949	    names = PREFIX + CORE + [n for n, _ in m.named_parameters() if n.startswith(("loop_fuse.", "loop_embed."))]
   950	    terms = _set_c_terms(m, n_loops)
   951	    bad = {}
   952	    for term in ("A", "u", "v"):
   953	        # velocity call has r = t, so r_embedder(r) * (t - r) contributes exactly zero there
   954	        nm = [n for n in names if not (term == "v" and n.startswith("r_embedder"))]
   955	        miss = _missing(_grads(terms[term], m, nm))
   956	        if miss:
   957	            bad[term] = miss
   958	    return bad
   959	
   960	
   961	@pytest.mark.parametrize("mode,norm", MODES)
   962	@pytest.mark.parametrize("n_loops", [2, 3, 4])
   963	def test_set_c_each_term_trains_every_module(mode, norm, n_loops):
   964	    bad = _set_c_isolated_missing(mode, norm, n_loops)
   965	    assert not bad, bad
   966	
   967	
   968	@pytest.mark.parametrize("mode,norm", MODES)
   969	@pytest.mark.parametrize("n_loops", [1, 2, 3, 4])
   970	@pytest.mark.parametrize("pre", [None, 1, 3])
   971	def test_gradient_call_is_self_contained(mode, norm, n_loops, pre):
   972	    """A gradient call after arbitrary no-grad use of the model in the same autocast context gives the
   973	    same gradients as that call alone in a fresh context."""
   974	    m = _looped(mode, norm)
   975	    torch.manual_seed(3)
   976	    for n, p in m.named_parameters():
   977	        if n.startswith(("loop_fuse.", "loop_embed.")):
   978	            nn.init.normal_(p, std=0.02)
   979	    x, t, r, z = _inputs_t()
   980	    x2, t2, r2, z2 = _inputs_t(seed=9)
   981	    names = [n for n, _ in m.named_parameters()]
   982	
   983	    def run(pre_n):
   984	        with _bf16():
   985	            if pre_n is not None:
   986	                with torch.no_grad():
   987	                    m(x2, t2, r2, z2, n_loops=pre_n)
   988	                    m.forward_flexible(x2, t2, r2, z2, n_loops=1)
   989	            out = m(x, t, r, z, n_loops=n_loops)
   990	        return _grads(out.float().square().mean(), m, names)
   991	    alone, after = run(None), run(pre)
   992	    for n in names:
   993	        a, b = alone[n], after[n]
   994	        assert (a is None) == (b is None), n
   995	        if a is not None:
   996	            assert torch.equal(a, b), n
   997	    assert not _missing({n: alone[n] for n in PREFIX + CORE})
   998	
   999	
  1000	def test_unlooped_control_set_c_matches_upstream_head(tmp_path):
  1001	    """The un-looped control (no feedback module, so no cache clearing) gives the same set-C gradients as
  1002	    the unmodified upstream LightningDiT, and its reconstruction term reaches every prefix module."""
  1003	    import importlib
  1004	    import shutil
  1005	    import subprocess
  1006	    import sys
  1007	    try:
  1008	        src = subprocess.run(["git", "show", "HEAD:models/lightningdit.py"], capture_output=True, text=True,
  1009	                             check=True).stdout
  1010	    except Exception:
  1011	        pytest.skip("git HEAD not available")
  1012	    pkg = tmp_path / "upstream_models_c"
  1013	    shutil.copytree("models", pkg)
  1014	    (pkg / "lightningdit.py").write_text(src)
  1015	    sys.path.insert(0, str(tmp_path))
  1016	    try:
  1017	        up = importlib.import_module("upstream_models_c.lightningdit")
  1018	    finally:
  1019	        sys.path.pop(0)
  1020	
  1021	    class NoLoops(nn.Module):  # upstream forward has no n_loops argument
  1022	        def __init__(self, m):
  1023	            super().__init__()
  1024	            self.m = m
  1025	
  1026	        def forward(self, *a, n_loops=1, **k):
  1027	            assert n_loops == 1
  1028	            return self.m(*a, **k)
  1029	
  1030	    m0, _ = _models()
  1031	    mu = up.LightningDiT(**KW)
  1032	    mu.load_state_dict(m0.state_dict(), strict=True)
  1033	    names = [n for n, _ in m0.named_parameters()]
  1034	    ours = _set_c_terms(m0, 1)
  1035	    theirs = _set_c_terms(NoLoops(mu), 1)
  1036	    for term in ("A", "u", "v", "total"):
  1037	        torch.testing.assert_close(ours[term].detach(), theirs[term].detach(), rtol=0, atol=0)
  1038	        go = _grads(ours[term], m0, names)
  1039	        gu = dict(zip(names, torch.autograd.grad(theirs[term].float(), [mu.get_parameter(n) for n in names],
  1040	                                                 retain_graph=True, allow_unused=True)))
  1041	        for n in names:
  1042	            assert (go[n] is None) == (gu[n] is None), (term, n)
  1043	            if go[n] is not None:
  1044	                assert torch.equal(go[n], gu[n]), (term, n)
  1045	    assert not _missing(_grads(ours["A"], m0, PREFIX + CORE))
  1046	
  1047	
  1048	_COMPILED_SET_C_PROBE = r'''
  1049	import sys, torch
  1050	sys.path[:0] = ["tests", "."]
  1051	import test_looped as T
  1052	torch.cuda.get_rng_state = lambda *a, **k: None   # as the _no_cuda_rng fixture (CPU only)
  1053	torch.cuda.set_rng_state = lambda *a, **k: None
  1054	bad = {}
  1055	for mode, norm in T.MODES:
  1056	    for n_loops in (2, 3, 4):
  1057	        b = T._set_c_isolated_missing(mode, norm, n_loops)
  1058	        if b:
  1059	            bad[(mode, norm, n_loops)] = b
  1060	print("BAD", bad)
  1061	sys.exit(1 if bad else 0)
  1062	'''
  1063	
  1064	
  1065	def test_set_c_isolated_terms_with_torch_compile_cpu(tmp_path):
  1066	    import os
  1067	    import shutil
  1068	    import subprocess
  1069	    import sys
  1070	    if shutil.which("g++") is None:
  1071	        pytest.skip("no C++ compiler for the inductor CPU backend")
  1072	    env = {k: v for k, v in os.environ.items() if k != "TORCHDYNAMO_DISABLE"}
  1073	    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
  1074	    p = subprocess.run([sys.executable, "-c", _COMPILED_SET_C_PROBE], env=env, capture_output=True, text=True,
  1075	                       timeout=2400)
  1076	    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
  1077	
  1078	
  1079	def test_grad_ok_helper_rejects_none_nonfinite_and_zero():
  1080	    assert grad_ok(torch.tensor([0.0, 1e-8]))
  1081	    for bad in (None, torch.zeros(3), torch.tensor([1.0, float("nan")]), torch.tensor([float("nan")] * 2),
  1082	                torch.tensor([1.0, float("inf")]), torch.tensor([-float("inf")])):
  1083	        assert not grad_ok(bad), bad
  1084	    # a NaN gradient from a real backward is rejected (the old "None or sum == 0" check let it pass)
  1085	    _, m = _models()
  1086	    x, t, r, z = _inputs()
  1087	    out = m(x, t, r, z)
  1088	    (out.square().mean() * float("nan")).backward()
  1089	    g = m.x_embedder.proj.weight.grad
  1090	    assert g is not None and not bool(g.abs().sum() == 0) and not grad_ok(g)
  1091	
  1092	
  1093	# ---------------- T2: feedback-only training on a frozen backbone ----------------
  1094	
  1095	def test_sample_n_loops_min_depth():
  1096	    base = [sample_n_loops(42, s, 4) for s in range(2000)]
  1097	    # default unchanged: same as min_depth=1 and as the original formula integers(1, max + 1)
  1098	    assert base == [sample_n_loops(42, s, 4, 1) for s in range(2000)]
  1099	    assert base == [int(np.random.default_rng([42, s]).integers(1, 5)) for s in range(2000)]
  1100	    m2 = [sample_n_loops(42, s, 4, 2) for s in range(2000)]
  1101	    assert m2 == [sample_n_loops(42, s, 4, 2) for s in range(2000)] and set(m2) == {2, 3, 4}
  1102	    counts = np.bincount(m2, minlength=5)[2:]
  1103	    assert np.all(np.abs(counts / len(m2) - 1 / 3) < 0.04), counts
  1104	    assert all(sample_n_loops(7, s, 3, 3) == 3 for s in range(20))
  1105	
  1106	
  1107	def _cfg(**kw):
  1108	    T = _train_mod()
  1109	    d = dict(T.LOOPED_DEFAULTS)
  1110	    d.update(pretrained_ckpt="preset/x.safetensors")
configs/looped/A_loop_rms_bp2.yml:49: trailing whitespace.
+lr_scheduler: constant_with_warmup 

 exited 2 in 108692ms:
...
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!! KeyboardInterrupt !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/autograd/graph.py:825: KeyboardInterrupt
(to show a full traceback on KeyboardInterrupt use --full-trace)
3 passed, 167 deselected in 107.31s (0:01:47)

exec
/bin/bash -lc "TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest --collect-only -q tests/test_looped.py -k 'grad_passes_match_unrolled_reference or grad_passes_bf16_match_uncached_autocast or grad_passes_bf16_extra_pass_contribution_kept or grad_passes_two_call_is_self_contained or bp2_config'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 8225ms:
tests/test_looped.py::test_grad_passes_match_unrolled_reference[2-2-hidden-none]
tests/test_looped.py::test_grad_passes_match_unrolled_reference[2-2-hidden-rms]
tests/test_looped.py::test_grad_passes_match_unrolled_reference[2-2-hq-none]
tests/test_looped.py::test_grad_passes_match_unrolled_reference[2-2-both-none]
tests/test_looped.py::test_grad_passes_match_unrolled_reference[2-all-hidden-none]
tests/test_looped.py::test_grad_passes_match_unrolled_reference[2-all-hidden-rms]
tests/test_looped.py::test_grad_passes_match_unrolled_reference[2-all-hq-none]
tests/test_looped.py::test_grad_passes_match_unrolled_reference[2-all-both-none]
tests/test_looped.py::test_grad_passes_match_unrolled_reference[3-2-hidden-none]
tests/test_looped.py::test_grad_passes_match_unrolled_reference[3-2-hidden-rms]
tests/test_looped.py::test_grad_passes_match_unrolled_reference[3-2-hq-none]
tests/test_looped.py::test_grad_passes_match_unrolled_reference[3-2-both-none]
tests/test_looped.py::test_grad_passes_match_unrolled_reference[3-all-hidden-none]
tests/test_looped.py::test_grad_passes_match_unrolled_reference[3-all-hidden-rms]
tests/test_looped.py::test_grad_passes_match_unrolled_reference[3-all-hq-none]
tests/test_looped.py::test_grad_passes_match_unrolled_reference[3-all-both-none]
tests/test_looped.py::test_grad_passes_match_unrolled_reference[4-2-hidden-none]
tests/test_looped.py::test_grad_passes_match_unrolled_reference[4-2-hidden-rms]
tests/test_looped.py::test_grad_passes_match_unrolled_reference[4-2-hq-none]
tests/test_looped.py::test_grad_passes_match_unrolled_reference[4-2-both-none]
tests/test_looped.py::test_grad_passes_match_unrolled_reference[4-all-hidden-none]
tests/test_looped.py::test_grad_passes_match_unrolled_reference[4-all-hidden-rms]
tests/test_looped.py::test_grad_passes_match_unrolled_reference[4-all-hq-none]
tests/test_looped.py::test_grad_passes_match_unrolled_reference[4-all-both-none]
tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[2-2-hidden-none]
tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[2-2-hidden-rms]
tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[2-2-hq-none]
tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[2-2-both-none]
tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[2-all-hidden-none]
tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[2-all-hidden-rms]
tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[2-all-hq-none]
tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[2-all-both-none]
tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[3-2-hidden-none]
tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[3-2-hidden-rms]
tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[3-2-hq-none]
tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[3-2-both-none]
tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[3-all-hidden-none]
tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[3-all-hidden-rms]
tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[3-all-hq-none]
tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[3-all-both-none]
tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[4-2-hidden-none]
tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[4-2-hidden-rms]
tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[4-2-hq-none]
tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[4-2-both-none]
tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[4-all-hidden-none]
tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[4-all-hidden-rms]
tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[4-all-hq-none]
tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[4-all-both-none]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[1-1-hidden-none]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[1-1-hidden-rms]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[1-1-hq-none]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[1-1-both-none]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[1-2-hidden-none]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[1-2-hidden-rms]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[1-2-hq-none]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[1-2-both-none]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[1-3-hidden-none]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[1-3-hidden-rms]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[1-3-hq-none]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[1-3-both-none]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[1-4-hidden-none]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[1-4-hidden-rms]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[1-4-hq-none]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[1-4-both-none]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[3-1-hidden-none]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[3-1-hidden-rms]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[3-1-hq-none]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[3-1-both-none]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[3-2-hidden-none]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[3-2-hidden-rms]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[3-2-hq-none]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[3-2-both-none]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[3-3-hidden-none]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[3-3-hidden-rms]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[3-3-hq-none]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[3-3-both-none]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[3-4-hidden-none]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[3-4-hidden-rms]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[3-4-hq-none]
tests/test_looped.py::test_grad_passes_two_call_is_self_contained[3-4-both-none]
tests/test_looped.py::test_grad_passes_bf16_extra_pass_contribution_kept[3-hidden-none]
tests/test_looped.py::test_grad_passes_bf16_extra_pass_contribution_kept[3-hidden-rms]
tests/test_looped.py::test_grad_passes_bf16_extra_pass_contribution_kept[3-hq-none]
tests/test_looped.py::test_grad_passes_bf16_extra_pass_contribution_kept[3-both-none]
tests/test_looped.py::test_grad_passes_bf16_extra_pass_contribution_kept[4-hidden-none]
tests/test_looped.py::test_grad_passes_bf16_extra_pass_contribution_kept[4-hidden-rms]
tests/test_looped.py::test_grad_passes_bf16_extra_pass_contribution_kept[4-hq-none]
tests/test_looped.py::test_grad_passes_bf16_extra_pass_contribution_kept[4-both-none]
tests/test_looped.py::test_bp2_config

89/300 tests collected (211 deselected) in 5.92s

exec
/bin/bash -lc "TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q 'tests/test_looped.py::test_grad_passes_match_unrolled_reference[4-2-hidden-rms]' 'tests/test_looped.py::test_grad_passes_match_unrolled_reference[4-all-both-none]' 'tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[4-2-hq-none]' 'tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[4-all-hidden-rms]' 'tests/test_looped.py::test_grad_passes_two_call_is_self_contained[3-4-both-none]' 'tests/test_looped.py::test_grad_passes_bf16_extra_pass_contribution_kept[4-hq-none]' tests/test_looped.py::test_bp2_config --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc 'rg -n "final_layer|compiled|compile|head" project/reviews/gate2_feedback_r1_out.md project/reviews/gate2_feedback_r2_out.md project/reviews/gate2_feedback_r3_out.md | tail -n 120' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
project/reviews/gate2_feedback_r3_out.md:2719:   881	    (inductor CPU backend; needs a C++ compiler). Runs in a subprocess without TORCHDYNAMO_DISABLE."""
project/reviews/gate2_feedback_r3_out.md:2725:   887	        pytest.skip("no C++ compiler for the inductor CPU backend")
project/reviews/gate2_feedback_r3_out.md:2736:   898	CORE = ["blocks.1.mlp.w12.weight", "blocks.0.attn.qkv.weight", "final_layer.linear.weight"]
project/reviews/gate2_feedback_r3_out.md:2833:   995	def test_unlooped_control_set_c_matches_upstream_head(tmp_path):
project/reviews/gate2_feedback_r3_out.md:2898:  1060	def test_set_c_isolated_terms_with_torch_compile_cpu(tmp_path):
project/reviews/gate2_feedback_r3_out.md:2904:  1066	        pytest.skip("no C++ compiler for the inductor CPU backend")
project/reviews/gate2_feedback_r3_out.md:2914:     5	per loss call, with the model's torch.compile ON (do not set TORCHDYNAMO_DISABLE), at n_loops 2, 3, 4.
project/reviews/gate2_feedback_r3_out.md:2917:     8	r_embedder, t_block, mlp_ca), a mid-stack block, the head and every feedback parameter (weights and
project/reviews/gate2_feedback_r3_out.md:2940:    31	assert os.environ.get('TORCHDYNAMO_DISABLE', '0') in ('', '0'), 'run with torch.compile enabled'
project/reviews/gate2_feedback_r3_out.md:2947:    38	CORE = ['blocks.14.attn.qkv.weight', 'blocks.14.mlp.w12.weight', 'final_layer.linear.weight']
project/reviews/gate2_feedback_r3_out.md:2952:    43	                     hidden_size=args.dim, depth=args.depth, num_heads=args.num_heads, mlp_ratio=args.mlp_ratio,
project/reviews/gate2_feedback_r3_out.md:3034:   125	print('PASS: every term of sets A/B/C trains every prefix module, the mid block, the head and all feedback '
project/reviews/gate2_feedback_r3_out.md:3035:   126	      'parameters under bf16 autocast + torch.compile, n_loops 2-4, all feedback modes')
project/reviews/gate2_feedback_r3_out.md:3130:   518	        x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
project/reviews/gate2_feedback_r3_out.md:3149:   537	        half_head_dim = self.hidden_size // self.num_heads // 2
project/reviews/gate2_feedback_r3_out.md:3154:   542	        freqs = 1. / (theta ** (torch.arange(0, half_head_dim, 2, device=device)[:(half_head_dim // 2)].float() / half_head_dim))
project/reviews/gate2_feedback_r3_out.md:3214:   602	        x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
project/reviews/gate2_feedback_r3_out.md:3340:/bin/bash -lc "rg -n \"@torch.compile|def forward|class LightningDiT|_autocast_active|loop_fuse|loop_embed|use_checkpoint\" models/lightningdit.py | head -100; nl -ba models/lightningdit.py | sed -n '1,180p'; nl -ba models/lightningdit.py | sed -n '300,470p'; git diff --unified=12 HEAD -- models/lightningdit.py | sed -n '1,420p'; tail -n 75 /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_feedback_r3_out.md:3343:97:@torch.compile
project/reviews/gate2_feedback_r3_out.md:3344:102:@torch.compile
project/reviews/gate2_feedback_r3_out.md:3346:209:    # @torch.compile
project/reviews/gate2_feedback_r3_out.md:3349:293:    @torch.compile
project/reviews/gate2_feedback_r3_out.md:3351:323:    @torch.compile
project/reviews/gate2_feedback_r3_out.md:3413:    29	    def __init__(self, d_model, num_heads, attn_drop=0.0, proj_drop=0.0, qk_norm=False, fused_attn: bool = True, **block_kwargs):
project/reviews/gate2_feedback_r3_out.md:3415:    31	        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
project/reviews/gate2_feedback_r3_out.md:3418:    34	        self.num_heads = num_heads
project/reviews/gate2_feedback_r3_out.md:3419:    35	        self.head_dim = d_model // num_heads
project/reviews/gate2_feedback_r3_out.md:3420:    36	        self.scale = self.head_dim ** -0.5  
project/reviews/gate2_feedback_r3_out.md:3432:    48	            self.q_norm = RMSNorm(self.head_dim)
project/reviews/gate2_feedback_r3_out.md:3433:    49	            self.k_norm = RMSNorm(self.head_dim)
project/reviews/gate2_feedback_r3_out.md:3447:    63	        q = q.view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
project/reviews/gate2_feedback_r3_out.md:3448:    64	        k = k.view(B_cond, N_cond, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
project/reviews/gate2_feedback_r3_out.md:3449:    65	        v = v.view(B_cond, N_cond, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
project/reviews/gate2_feedback_r3_out.md:3481:    97	@torch.compile
project/reviews/gate2_feedback_r3_out.md:3486:   102	@torch.compile
project/reviews/gate2_feedback_r3_out.md:3499:   115	        num_heads: int = 8,
project/reviews/gate2_feedback_r3_out.md:3509:   125	        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
project/reviews/gate2_feedback_r3_out.md:3511:   127	        self.num_heads = num_heads
project/reviews/gate2_feedback_r3_out.md:3512:   128	        self.head_dim = dim // num_heads
project/reviews/gate2_feedback_r3_out.md:3513:   129	        self.scale = self.head_dim ** -0.5
project/reviews/gate2_feedback_r3_out.md:3520:   136	        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
project/reviews/gate2_feedback_r3_out.md:3521:   137	        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
project/reviews/gate2_feedback_r3_out.md:3528:   144	        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
project/reviews/gate2_feedback_r3_out.md:3588:   323	    @torch.compile
project/reviews/gate2_feedback_r3_out.md:3616:   351	        num_heads=16,
project/reviews/gate2_feedback_r3_out.md:3638:   373	        self.num_heads = num_heads
project/reviews/gate2_feedback_r3_out.md:3652:   387	            half_head_dim = hidden_size // num_heads // 2
project/reviews/gate2_feedback_r3_out.md:3655:   390	                dim=half_head_dim,
project/reviews/gate2_feedback_r3_out.md:3668:   403	                     num_heads, 
project/reviews/gate2_feedback_r3_out.md:3679:   414	        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels, use_rmsnorm=use_rmsnorm)
project/reviews/gate2_feedback_r3_out.md:3745:     @torch.compile
project/reviews/gate2_feedback_r3_out.md:3795:         self.num_heads = num_heads
project/reviews/gate2_feedback_r3_out.md:3892:-        x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
project/reviews/gate2_feedback_r3_out.md:3896:+        return self._loop_blocks_and_head(x, c0, c, z, self.feat_rope, n_loops, return_passes, x_in, t_raw)
project/reviews/gate2_feedback_r3_out.md:3914:+        """Added to the anchor on pass k > 1, from pass k-1's hidden state h and head output u_prev."""
project/reviews/gate2_feedback_r3_out.md:3928:+    def _loop_blocks_and_head(self, x0, c0, c, z, feat_rope, n_loops=1, return_passes=False, x_in=None, t_raw=None):
project/reviews/gate2_feedback_r3_out.md:3930:+        anchor tokens x0 (pass k>1 input: x0 + feedback from pass k-1, see _feedback); head on the
project/reviews/gate2_feedback_r3_out.md:3945:+            # torch.compile graphs as other no-grad calls (requires_grad is part of the guards).
project/reviews/gate2_feedback_r3_out.md:3961:+                    x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
project/reviews/gate2_feedback_r3_out.md:3965:+                        u_prev = self.unpatchify(self.final_layer(h, c.detach())).detach()
project/reviews/gate2_feedback_r3_out.md:4041:-        x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
project/reviews/gate2_feedback_r3_out.md:4045:+        return self._loop_blocks_and_head(x, c0, c, z, feat_rope, n_loops, return_passes, x_in, t_raw)
project/reviews/gate2_feedback_r3_out.md:4075:- CPU bf16 eager: all feedback modes and `n_loops=2/3/4` received feedback, block, embedder and head gradients.
project/reviews/gate2_feedback_r3_out.md:4076:- CPU bf16 compiled test passed.
project/reviews/gate2_feedback_r3_out.md:4092:final_layer.linear.weight   True
project/reviews/gate2_feedback_r3_out.md:4097:This reproduced under CPU bf16 eager, CPU compiled, and CUDA bf16 eager. The affine `layer_norm` parameter survives because LayerNorm is not autocast-cast, but the DINO MLP projection does not.
project/reviews/gate2_feedback_r3_out.md:4112:- HQ’s non-final head runs before the clear at [models/lightningdit.py:602](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:602)-[604](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:604), so its graph-less casts are removed before the final head.
project/reviews/gate2_feedback_r3_out.md:4113:- No Dynamo/Inductor recompilation concern was found; clearing the autocast cache does not clear compiled graphs.
project/reviews/gate2_feedback_r3_out.md:4115:Multiple live gradient calls can retain separate bf16 cast copies after each eviction—potentially roughly 1 GB per additional full 0.5B-model copy. Set C has three gradient calls, but its recorded 34.9 GB peak on 48 GB cards leaves substantial headroom. This should still be remeasured on the full GPU run, but it is not presently a separate major issue.
project/reviews/gate2_feedback_r3_out.md:4121:The gap is [tests/test_looped.py:834](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:834)-[855](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:855): the set-C assertion checks aggregate gradients only for feedback, block and head weights. Set B supplies those gradients even when set A loses its prefix contribution. It neither isolates `loss_a` nor checks the prefix parameters.
project/reviews/gate2_feedback_r3_out.md:4235:num_heads: 16
project/reviews/gate2_feedback_r3_out.md:4352:num_heads: 16
project/reviews/gate2_feedback_r3_out.md:4469:num_heads: 16
project/reviews/gate2_feedback_r3_out.md:4563:/bin/bash -lc "nl -ba train_vosr_distill.py | sed -n '460,625p'; nl -ba train_vosr_distill.py | sed -n '735,765p'; rg -n \"def _models|KW =|def _inputs_t|def _decoder_and_lpips|def _vosr|fixture.*cuda|TORCHDYNAMO\" tests/test_looped.py | head -80; nl -ba tests/test_looped.py | sed -n '1,80p'; python - <<'PY'
project/reviews/gate2_feedback_r3_out.md:4640:   532	        num_heads=args.num_heads,
project/reviews/gate2_feedback_r3_out.md:4681:   573	        num_heads=args.num_heads,
project/reviews/gate2_feedback_r3_out.md:4766:17:KW = dict(input_size=8, patch_size=2, in_channels=8, out_channels=4, hidden_size=64, depth=2, num_heads=4,
project/reviews/gate2_feedback_r3_out.md:4773:881:    (inductor CPU backend; needs a C++ compiler). Runs in a subprocess without TORCHDYNAMO_DISABLE."""
project/reviews/gate2_feedback_r3_out.md:4792:    17	KW = dict(input_size=8, patch_size=2, in_channels=8, out_channels=4, hidden_size=64, depth=2, num_heads=4,
project/reviews/gate2_feedback_r3_out.md:4807:    32	    # give the zero-initialised head non-zero weights so outputs depend on the blocks
project/reviews/gate2_feedback_r3_out.md:4808:    33	    for p in m0.final_layer.parameters():
project/reviews/gate2_feedback_r3_out.md:4973:/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q tests/test_looped.py -k 'set_c_each_term_trains_every_module or gradient_call_is_self_contained or unlooped_control_set_c_matches_upstream_head' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_feedback_r3_out.md:5289:/bin/bash -lc "TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q tests/test_looped.py -k 'autocast_gradients_with_torch_compile_cpu or set_c_isolated_terms_with_torch_compile_cpu' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_feedback_r3_out.md:5328:681:def test_default_model_bit_identical_to_upstream_head(tmp_path):
project/reviews/gate2_feedback_r3_out.md:5338:995:def test_unlooped_control_set_c_matches_upstream_head(tmp_path):
project/reviews/gate2_feedback_r3_out.md:5539:   666	    return m.unpatchify(m.final_layer(h, c))
project/reviews/gate2_feedback_r3_out.md:5554:   681	def test_default_model_bit_identical_to_upstream_head(tmp_path):
project/reviews/gate2_feedback_r3_out.md:5574:   701	    for p in mu.final_layer.parameters():
project/reviews/gate2_feedback_r3_out.md:5632:    24	                     hidden_size=args.dim, depth=args.depth, num_heads=args.num_heads, mlp_ratio=args.mlp_ratio,
project/reviews/gate2_feedback_r3_out.md:5674:/bin/bash -lc 'nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader 2>&1 | head -20' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_feedback_r3_out.md:5682:The installed version of bitsandbytes was compiled without GPU support. 8-bit optimizers, 8-bit multiplication, and GPU quantization are unavailable.
project/reviews/gate2_feedback_r3_out.md:5702:The installed version of bitsandbytes was compiled without GPU support. 8-bit optimizers, 8-bit multiplication, and GPU quantization are unavailable.
project/reviews/gate2_feedback_r3_out.md:5727:The installed version of bitsandbytes was compiled without GPU support. 8-bit optimizers, 8-bit multiplication, and GPU quantization are unavailable.
project/reviews/gate2_feedback_r3_out.md:5760:The installed version of bitsandbytes was compiled without GPU support. 8-bit optimizers, 8-bit multiplication, and GPU quantization are unavailable.
project/reviews/gate2_feedback_r3_out.md:5776:   294	    assert student.final_layer.linear.weight.grad.abs().sum() > 0
project/reviews/gate2_feedback_r3_out.md:5852:681:def test_default_model_bit_identical_to_upstream_head(tmp_path):
project/reviews/gate2_feedback_r3_out.md:5860:879:def test_autocast_gradients_with_torch_compile_cpu(tmp_path):
project/reviews/gate2_feedback_r3_out.md:5863:995:def test_unlooped_control_set_c_matches_upstream_head(tmp_path):
project/reviews/gate2_feedback_r3_out.md:5864:1060:def test_set_c_isolated_terms_with_torch_compile_cpu(tmp_path):
project/reviews/gate2_feedback_r3_out.md:5867:/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q tests/test_looped.py -k 'zero_fuse_equivalence or feedback_zero_init_equivalence or default_hidden_mode_matches_previous_algorithm or default_model_bit_identical_to_upstream_head or sampler_deterministic_uniform_and_isolated' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_feedback_r3_out.md:5920:   898	CORE = ["blocks.1.mlp.w12.weight", "blocks.0.attn.qkv.weight", "final_layer.linear.weight"]
project/reviews/gate2_feedback_r3_out.md:6017:   995	def test_unlooped_control_set_c_matches_upstream_head(tmp_path):
project/reviews/gate2_feedback_r3_out.md:6082:  1060	def test_set_c_isolated_terms_with_torch_compile_cpu(tmp_path):
project/reviews/gate2_feedback_r3_out.md:6088:  1066	        pytest.skip("no C++ compiler for the inductor CPU backend")
project/reviews/gate2_feedback_r3_out.md:6117:   545	        return self._loop_blocks_and_head(x, c0, c, z, self.feat_rope, n_loops, return_passes, x_in, t_raw)
project/reviews/gate2_feedback_r3_out.md:6135:   563	        """Added to the anchor on pass k > 1, from pass k-1's hidden state h and head output u_prev."""
project/reviews/gate2_feedback_r3_out.md:6149:   577	    def _loop_blocks_and_head(self, x0, c0, c, z, feat_rope, n_loops=1, return_passes=False, x_in=None, t_raw=None):
project/reviews/gate2_feedback_r3_out.md:6151:   579	        anchor tokens x0 (pass k>1 input: x0 + feedback from pass k-1, see _feedback); head on the
project/reviews/gate2_feedback_r3_out.md:6166:   594	            # torch.compile graphs as other no-grad calls (requires_grad is part of the guards).
project/reviews/gate2_feedback_r3_out.md:6182:   610	                    x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
project/reviews/gate2_feedback_r3_out.md:6186:   614	                        u_prev = self.unpatchify(self.final_layer(h, c.detach())).detach()
project/reviews/gate2_feedback_r3_out.md:6201:   532	        num_heads=args.num_heads,
project/reviews/gate2_feedback_r3_out.md:6280:- Non-final block, feedback, and head casts are removed before the final pass.
project/reviews/gate2_feedback_r3_out.md:6281:- Clearing does not invalidate the graphs for `x0`, `c0`, `c`, or DINO tokens. The final pass explicitly consumes the original undetached tensors at [models/lightningdit.py:595](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:595), and the head consumes the original `c` at [models/lightningdit.py:610](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:610).
project/reviews/gate2_feedback_r3_out.md:6310:- It does not clear Dynamo/Inductor caches; the compiled probes completed without failure.
project/reviews/gate2_feedback_r3_out.md:6311:- At depth 1, set C can retain up to two additional bf16 model-cast copies because v/u/A no longer share one cache—roughly 2 GB for a 0.5B-parameter model. At depths 2–4, the retained full-stack casts already existed because of the pre-final clears; the new persistent increment is mainly prefix casts. This is not a credible failure risk against the previously measured 48 GB run headroom, though it remains worth observing in the first full GPU run.
project/reviews/gate2_feedback_r3_out.md:6340:- Non-final block, feedback, and head casts are removed before the final pass.
project/reviews/gate2_feedback_r3_out.md:6341:- Clearing does not invalidate the graphs for `x0`, `c0`, `c`, or DINO tokens. The final pass explicitly consumes the original undetached tensors at [models/lightningdit.py:595](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:595), and the head consumes the original `c` at [models/lightningdit.py:610](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:610).
project/reviews/gate2_feedback_r3_out.md:6370:- It does not clear Dynamo/Inductor caches; the compiled probes completed without failure.
project/reviews/gate2_feedback_r3_out.md:6371:- At depth 1, set C can retain up to two additional bf16 model-cast copies because v/u/A no longer share one cache—roughly 2 GB for a 0.5B-parameter model. At depths 2–4, the retained full-stack casts already existed because of the pre-final clears; the new persistent increment is mainly prefix casts. This is not a credible failure risk against the previously measured 48 GB run headroom, though it remains worth observing in the first full GPU run.

 succeeded in 80416ms:
.......                                                                  [100%]
7 passed, 1 warning in 79.31s (0:01:19)

exec
/bin/bash -lc "TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp TORCHINDUCTOR_CACHE_DIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp/inductor_bp_review CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:tests /mnt/sde/hyunbin/LoopedVOSR/env/bin/python - <<'PY'
import os, torch
assert os.environ.get('TORCHDYNAMO_DISABLE','0') in ('','0')
import test_looped as T
m=T._looped_n('hidden','rms',2)
x,t,r,z=T._inputs_t()
with T._bf16():
    out,passes=m(x,t,r,z,n_loops=3,return_passes=True)
names=['final_layer.linear.weight','final_layer.adaLN_modulation.1.weight','blocks.0.attn.qkv.weight','loop_fuse.weight']
gs=torch.autograd.grad(out.float().square().mean(),[m.get_parameter(n) for n in names],allow_unused=True)
print([(n,g is None,None if g is None else float(g.abs().sum())) for n,g in zip(names,gs)])
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 57051ms:
The installed version of bitsandbytes was compiled without GPU support. 8-bit optimizers, 8-bit multiplication, and GPU quantization are unavailable.
No CUDA runtime is found, using CUDA_HOME='/usr/local/cuda'
[('final_layer.linear.weight', False, 1.2913429737091064), ('final_layer.adaLN_modulation.1.weight', False, 0.19700339436531067), ('blocks.0.attn.qkv.weight', False, 0.1400420367717743), ('loop_fuse.weight', False, 0.8067408800125122)]

exec
/bin/bash -lc "git diff -- looped_eval/pipeline.py tests/test_eval_mech.py | sed -n '1,260p'; git diff 1f8aea1"'^ 1f8aea1 --numstat; git show 1f8aea1:configs/looped/A_loop_rms_bp2.yml | nl -ba | sed -n '"'1,130p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
diff --git a/looped_eval/pipeline.py b/looped_eval/pipeline.py
index 85ad6b1..fd02c33 100644
--- a/looped_eval/pipeline.py
+++ b/looped_eval/pipeline.py
@@ -107,7 +107,7 @@ def model_kwargs(args, auxiliary_time_cond=None, **extra):
 # args.json keys containing 'loop': those that change the model -> LightningDiT ctor argument,
 # and those that only affect training. Any other 'loop' key is an error (it may change the model).
 LOOP_CTOR_KEYS = {'loop': 'loop_fuse', 'loop_state_norm': 'loop_state_norm', 'loop_feedback': 'loop_feedback'}
-LOOP_TRAIN_ONLY_KEYS = {'loop_max_depth', 'loop_min_depth', 'loop_fuse_lr_mult', 'inloop_eval'}
+LOOP_TRAIN_ONLY_KEYS = {'loop_max_depth', 'loop_min_depth', 'loop_grad_passes', 'loop_fuse_lr_mult', 'inloop_eval'}
 # Feedback modules a looped checkpoint carries, by loop_feedback mode (models/lightningdit.py).
 FEEDBACK_PREFIXES = {'hidden': {'loop_fuse.'}, 'hq': {'loop_embed.'}, 'both': {'loop_fuse.', 'loop_embed.'}}
 
@@ -278,9 +278,7 @@ class Pipeline:
             else:
                 u, passes = self.model(inp, t, r, z_fea, n_loops=n_loops, return_passes=True)
                 rep = replay_passes(self.model, inp, t, r, z_fea, n_loops)
-                for name in ('hidden', 'outputs'):
-                    if not all(torch.equal(a, b) for a, b in zip(rep[name], passes[name])):
-                        raise RuntimeError(f'replayed {name} differ from the model: update looped_eval/mech.py')
+                check_replay(rep, passes, u, n_loops)
                 diag['rel_dh'].append(rel_changes(passes['hidden']))
                 diag['rel_du'].append(rel_changes(passes['outputs']))
                 diag['z_hat'].append([(z - t_cur * uk).cpu() for uk in passes['outputs']])
@@ -300,6 +298,22 @@ class Pipeline:
         return decode_dispatch(self.vae, latent, self.args, None, None, self.light_decoder)
 
 
+def check_replay(rep, passes, u, n_loops):
+    """The replay must reproduce the model's return_passes exactly: n_loops entries in every list,
+    each equal, and the sampled output u equal to the last output."""
+    for name in ('hidden', 'outputs'):
+        if not (len(rep[name]) == len(passes[name]) == n_loops):
+            raise RuntimeError(f'{name}: {len(rep[name])} replayed and {len(passes[name])} returned passes, '
+                               f'expected {n_loops}')
+        for k, (a, b) in enumerate(zip(rep[name], passes[name])):
+            if not torch.equal(a, b):
+                raise RuntimeError(f'replayed {name}[{k}] differs from the model: update looped_eval/mech.py')
+    if not (torch.equal(u, passes['outputs'][-1]) and torch.equal(u, rep['outputs'][-1])):
+        raise RuntimeError('sampled output differs from the last returned/replayed output')
+    if len(rep['feedback']) != n_loops - 1:
+        raise RuntimeError(f'{len(rep["feedback"])} feedback terms for {n_loops} passes')
+
+
 def rel_changes(xs):
     """[B][K-1] list: ||x_k - x_{k-1}|| / ||x_{k-1}|| per sample, per consecutive pass pair."""
     out = []
diff --git a/tests/test_eval_mech.py b/tests/test_eval_mech.py
index ffc3b08..2d5c11d 100644
--- a/tests/test_eval_mech.py
+++ b/tests/test_eval_mech.py
@@ -82,6 +82,10 @@ def test_degenerate_cases_are_explicit():
     cs = M.correction_stats(t, [t, x])  # zero error, non-zero update: undefined
     assert (cs['r'][0], cs['a'][0], cs['G'][0]) == ([None], [None], [None])
     assert M.flat_values(cs) == []
+    cs = M.correction_stats(t, [t, t])  # zero error AND zero update (e.g. an empty region): undefined
+    assert (cs['r'][0], cs['a'][0], cs['G'][0]) == ([None], [None], [None])
+    empty = M.weighted_correction_stats(torch.randn(1, 4), [torch.randn(1, 4), torch.randn(1, 4)], torch.zeros(1, 4))
+    assert empty['G'][0] == [None]
     assert M.mean_structure([{'r': [None]}, {'r': [2.0]}]) == {'r': [{'mean': 2.0, 'n': 1}]}
 
 
@@ -92,7 +96,25 @@ def test_masked_stats_only_use_masked_elements():
     mask = torch.zeros(1, 1, 4, 4, dtype=torch.float64)
     mask[..., :2, :] = 1
     full = M.correction_stats(tgt[..., :2, :], [e[..., :2, :] for e in est])
-    assert M.masked_correction_stats(tgt, est, mask)['G'][0][0] == pytest.approx(full['G'][0][0], rel=1e-12)
+    assert M.weighted_correction_stats(tgt, est, mask)['G'][0][0] == pytest.approx(full['G'][0][0], rel=1e-12)
+
+
+def test_coverage_weighted_stats_by_hand():
+    # one latent channel, 2x2 cells with text coverage c; errors e = g - x0, updates D = x1 - x0
+    g = torch.tensor([[[[1.0, 2.0], [0.0, -1.0]]]], dtype=torch.float64)
+    x0 = torch.tensor([[[[0.0, 0.0], [1.0, 1.0]]]], dtype=torch.float64)
+    x1 = torch.tensor([[[[0.5, 3.0], [1.0, 0.0]]]], dtype=torch.float64)
+    c = torch.tensor([[[[1.0, 0.25], [0.0, 0.5]]]], dtype=torch.float64)
+    e, d = [1, 2, -1, -2], [0.5, 3, 0, -1]
+    for w, weights in ((c, [1, 0.25, 0, 0.5]), (1 - c, [0, 0.75, 1, 0.5])):
+        see = sum(wi * ei * ei for wi, ei in zip(weights, e))
+        sdd = sum(wi * di * di for wi, di in zip(weights, d))
+        sed = sum(wi * ei * di for wi, ei, di in zip(weights, e, d))
+        s_next = sum(wi * (ei - di) ** 2 for wi, ei, di in zip(weights, e, d))
+        st = M.weighted_correction_stats(g, [x0, x1], w)
+        assert st['r'][0][0] == pytest.approx((sdd / see) ** 0.5, rel=1e-12)
+        assert st['a'][0][0] == pytest.approx(sed / (see * sdd) ** 0.5, rel=1e-12)
+        assert st['G'][0][0] == pytest.approx((see - s_next) / see, rel=1e-12)
 
 
 # --------------------------------------------------------------------------- replay
@@ -105,8 +127,17 @@ def test_replay_reproduces_model_exactly(mode, norm):
         out, passes = m(x, t, r, z, n_loops=4, return_passes=True)
         rep = M.replay_passes(m, x, t, r, z, 4)
         assert torch.equal(rep['outputs'][-1], out)
-        assert all(torch.equal(a, b) for a, b in zip(rep['hidden'], passes['hidden']))
-        assert all(torch.equal(a, b) for a, b in zip(rep['outputs'], passes['outputs']))
+        for name in ('hidden', 'outputs'):
+            assert len(rep[name]) == len(passes[name]) == 4
+            for a, b in zip(rep[name], passes[name]):
+                assert torch.equal(a, b)
+        P.check_replay(rep, passes, out, 4)
+        for broken in (dict(rep, hidden=rep['hidden'][:-1]), dict(rep, outputs=[]),
+                       dict(rep, feedback=rep['feedback'][:1])):
+            with pytest.raises(RuntimeError):
+                P.check_replay(broken, passes, out, 4)
+        with pytest.raises(RuntimeError, match='sampled output'):
+            P.check_replay(rep, passes, out + 1, 4)
         assert len(rep['feedback']) == 3 and all(float(f.abs().max()) > 0 for f in rep['feedback'])
         # the recomputed pass input x0 + f_k, run through the blocks, gives the model's next pass
         x0, c0, c, zz, rope = M._prelude(m, x, t, r, z)
@@ -214,17 +245,19 @@ def test_eval_diagnostics_end_to_end_to_16_passes(toy, monkeypatch, mode):
     s = json.loads((out / 'seed0_steps1_loops16_nofix.summary.json').read_text())
     assert s['transformer_passes_per_image'] == 16 and s['timing_includes_diagnostics'] is True
     assert s['sec_per_image'] > 0 and 'peak_gpu_mem_gb' in s
-    assert s['manifest']['diagnostics'] == 2 and s['manifest']['pixel_diagnostics'] == 2
+    assert s['manifest']['diagnostics'] == 3 and s['manifest']['pixel_diagnostics'] == 2
+    assert s['manifest']['annotations_sha256'] == E.file_sha256(T.ANNOTATIONS['toy'])
     rows = [json.loads(x) for x in (out / 'seed0_steps1_loops16_nofix.jsonl').read_text().splitlines()]
     for i, r in enumerate(rows):
         lat = r['latent']
-        assert len(lat['G']) == 1 and len(lat['G'][0]) == 15  # one step, 15 transitions
+        assert set(lat) == {'all', 'text', 'nontext'}
+        assert len(lat['all']['G']) == 1 and len(lat['text']['G'][0]) == 15  # one step, 15 transitions
         assert set(r['rho']) == {'mean', 'p95', 'text', 'nontext'} and len(r['rho']['mean'][0]) == 15
         assert ('pixel' in r) == (i < 2)
         if 'pixel' in r:
             assert set(r['pixel'][0]) == {'all', 'text', 'nontext'} and len(r['pixel'][0]['all']['G']) == 15
     d = s['diagnostics']
-    assert len(d['latent']['r'][0]) == 15 and d['pixel'][0]['all']['G'][0]['n'] == 2  # [step][region][k]
+    assert len(d['latent']['nontext']['r'][0]) == 15 and d['pixel'][0]['all']['G'][0]['n'] == 2  # [step][region][k]
 
 
 def test_backbone_check(tmp_path, toy, monkeypatch):
@@ -258,6 +291,26 @@ def test_backbone_check(tmp_path, toy, monkeypatch):
     assert m['backbone_check']['identical'] and m['backbone_check']['n_tensors'] == 2
 
 
+def test_diagnostics_are_one_step_only(monkeypatch):
+    import eval_looped as E
+    monkeypatch.setattr(sys, 'argv', ['eval_looped.py', '--ckpt', 'x', '--diagnostics', '--n_steps', '1', '2'])
+    with pytest.raises(SystemExit):
+        E.parse()
+
+
+def test_changed_annotations_fail_loudly(toy, monkeypatch, tmp_path):
+    E, argv, out = toy
+    monkeypatch.setattr(E, 'Pipeline', lambda *x, **k: _tiny_pipeline('hq'))
+    monkeypatch.setattr(sys, 'argv', argv + ['--n_loops', '2', '--diagnostics'])
+    with torch._dynamo.config.patch(disable=True):
+        E.main()
+        ann = json.loads((tmp_path / 'ann.json').read_text())
+        ann['sa_1_crop_0']['0']['text_instances'][0]['text'] = 'AC'  # a corrected annotation
+        (tmp_path / 'ann.json').write_text(json.dumps(ann))
+        with pytest.raises(SystemExit, match='annotations_sha256'):
+            E.main()
+
+
 def test_pixel_diagnostics_requires_diagnostics(monkeypatch):
     import eval_looped as E
     monkeypatch.setattr(sys, 'argv', ['eval_looped.py', '--ckpt', 'x', '--pixel_diagnostics', '2'])
@@ -273,7 +326,7 @@ def test_old_diagnostics_unit_fails_loudly(toy, monkeypatch):
         E.main()
     f = out / 'seed0_steps1_loops2_nofix.summary.json'
     d = json.loads(f.read_text())
-    d['manifest']['diagnostics'] = True  # as written by the round-4 code (rel_dh/rel_du only)
+    d['manifest']['diagnostics'] = 2  # as written by commit 430994f (latent stats without text split)
     d['manifest'].pop('pixel_diagnostics')
     f.write_text(json.dumps(d))
     with pytest.raises(SystemExit, match="'diagnostics'"):
@@ -302,20 +355,37 @@ def test_cluster_bootstrap_known_answers():
     assert (r_iid['hi'] - r_iid['lo']) < 0.6 * (r['hi'] - r['lo'])
 
 
-def test_source_clusters():
-    assert A.source_of('sa_827563_crop_2') == 'sa_827563'
-    assert A.source_of('Canon_001_HR_crop_1') == 'Canon_001_HR'
-    assert A.source_of('Canon_001_LR4') == 'Canon_001_LR4'
-
-
-def _write_unit(root, tag, ds, seed, loops, rows, cf='adain', limit=None, steps=1, pairs_sha='p'):
+def test_source_clusters_on_real_stems():
+    import collections
+    from looped_eval.data import dataset_pairs
+    srcs = {}
+    for ds in ('satext_lv1', 'realtext', 'realsr', 'screensr'):
+        pairs, _ = dataset_pairs(ds)
+        srcs[ds] = collections.Counter(A.source_of(p[0], ds) for p in pairs)
+    assert len(srcs['satext_lv1']) == 986
+    assert collections.Counter(srcs['satext_lv1'].values()) == {1: 972, 2: 14}
+    assert len(srcs['realtext']) == 235 and max(srcs['realtext'].values()) == 27
+    assert len(srcs['realsr']) == 100 and len(srcs['screensr']) == 130
+    assert A.source_of('sa_827563_crop_2', 'satext_lv3') == 'sa_827563'
+    assert A.source_of('Canon_001_HR_crop_1', 'realtext') == 'Canon_001'
+    assert A.source_of('DSC_1302_x4_16_crop_0', 'realtext') == 'DSC_1302'
+    assert A.source_of('P1160820_x4_crop_0', 'realtext') == 'P1160820'
+    assert A.source_of('Canon_001_LR4', 'realsr') == 'Canon_001'
+    for stem, ds in (('Canon_001_crop_1', 'realtext'), ('sa_1', 'satext_lv1'), ('x_crop_0', 'satext_lv2')):
+        with pytest.raises(ValueError, match='no known source form'):
+            A.source_of(stem, ds)
+
+
+def _write_unit(root, tag, ds, seed, loops, rows, cf='adain', limit=None, steps=1, pairs_sha='p', weights='w',
+                manifest=True):
     d = root / tag / ds
     d.mkdir(parents=True, exist_ok=True)
     name = A.unit_name(seed, steps, loops, cf, limit)
     (d / f'{name}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
-    (d / f'{name}.summary.json').write_text(json.dumps({
-        'dataset': ds, 'seed': seed, 'n_steps': steps, 'color_fix': cf, 'limit': limit, 'n_images': len(rows),
-        'manifest': {'pairs_sha256': pairs_sha}}))
+    summ = {'dataset': ds, 'seed': seed, 'n_steps': steps, 'color_fix': cf, 'limit': limit, 'n_images': len(rows)}
+    if manifest:
+        summ['manifest'] = {'pairs_sha256': pairs_sha, 'weights_sha256': weights, 'args_json_sha256': 'j'}
+    (d / f'{name}.summary.json').write_text(json.dumps(summ))
 
 
 def _rows(stems, psnr, lpips):
@@ -329,13 +399,14 @@ def test_analyze_paired_gains(tmp_path):
             _write_unit(tmp_path, 'L', ds, seed, 1, _rows(stems, [20, 20, 20], [0.3, 0.3, 0.3]))
             # 2 passes: +1 dB on seed 0, +3 dB on seed 1 (mean +2); LPIPS lower by 0.1 (better)
             _write_unit(tmp_path, 'L', ds, seed, 2, _rows(stems, [21 + 2 * seed] * 3, [0.2] * 3))
-            _write_unit(tmp_path, 'C', ds, seed, 1, _rows(stems, [19, 19, 19], [0.3, 0.3, 0.3]))
+            _write_unit(tmp_path, 'C', ds, seed, 1, _rows(stems, [19, 19, 19], [0.3, 0.3, 0.3]), weights='c')
     res = A.main(['--root', str(tmp_path), '--tag', 'L', '--control', 'C', '--control_loops', '2',
                   '--datasets', 'satext_lv1', 'satext_lv2', '--seeds', '0', '1', '--transitions', '1-2', '1-4',
                   '--metrics', 'psnr_y', 'lpips', '--n_boot', '200', '--out', str(tmp_path / 'g.json')])
     get = {(r['comparison'], r['dataset'], r['metric']): r for r in res}
     r = get[('L: 1->2 passes', 'satext_lv1', 'psnr_y')]
     assert r['mean'] == pytest.approx(2.0) and r['n_units'] == 3 and r['n_clusters'] == 2 and r['n_seeds'] == 2
+    assert r['identity_verified'] is True
     assert get[('L: 1->2 passes', 'satext_lv1', 'lpips')]['mean'] == pytest.approx(0.1)  # oriented
     pooled = get[('L: 1->2 passes', 'satext_all', 'psnr_y')]
     assert pooled['n_units'] == 6 and pooled['n_clusters'] == 2  # levels share source images
@@ -344,14 +415,16 @@ def test_analyze_paired_gains(tmp_path):
     assert json.loads((tmp_path / 'g.json').read_text())['results']
 
 
+RT = ['Canon_001_HR_crop_0', 'DSC_0001_x4_3_crop_0']
+
+
 @pytest.mark.parametrize('break_how', ['color_fix', 'rows', 'pairs', 'seed'])
 def test_analyze_refuses_mismatched_units(tmp_path, break_how):
-    stems = ['a_crop_0', 'b_crop_0']
-    _write_unit(tmp_path, 'L', 'realtext', 0, 1, _rows(stems, [1, 1], [0, 0]))
-    _write_unit(tmp_path, 'L', 'realtext', 1, 1, _rows(stems, [1, 1], [0, 0]))
-    _write_unit(tmp_path, 'L', 'realtext', 0, 2, _rows(stems, [2, 2], [0, 0]))
+    _write_unit(tmp_path, 'L', 'realtext', 0, 1, _rows(RT, [1, 1], [0, 0]))
+    _write_unit(tmp_path, 'L', 'realtext', 1, 1, _rows(RT, [1, 1], [0, 0]))
+    _write_unit(tmp_path, 'L', 'realtext', 0, 2, _rows(RT, [2, 2], [0, 0]))
     if break_how != 'seed':
-        _write_unit(tmp_path, 'L', 'realtext', 1, 2, _rows(stems, [2, 2], [0, 0]))
+        _write_unit(tmp_path, 'L', 'realtext', 1, 2, _rows(RT, [2, 2], [0, 0]))
     s = json.loads((tmp_path / 'L' / 'realtext' / 'seed0_steps1_loops2_adain.summary.json').read_text())
     if break_how == 'color_fix':
         s['color_fix'] = 'wavelet'
@@ -360,12 +433,49 @@ def test_analyze_refuses_mismatched_units(tmp_path, break_how):
     (tmp_path / 'L' / 'realtext' / 'seed0_steps1_loops2_adain.summary.json').write_text(json.dumps(s))
     if break_how == 'rows':
         (tmp_path / 'L' / 'realtext' / 'seed0_steps1_loops2_adain.jsonl').write_text(
-            ''.join(json.dumps(r) + '\n' for r in _rows(['b_crop_0', 'a_crop_0'], [2, 2], [0, 0])))
+            ''.join(json.dumps(r) + '\n' for r in _rows(RT[::-1], [2, 2], [0, 0])))
119	0	configs/looped/A_loop_rms_bp2.yml
22	9	models/lightningdit.py
296	0	tests/test_looped.py
2	1	train_vosr_distill.py
     1	# Looped VOSR, run A_loop_rms_bp2: A_loop_rms (loss set A, hidden feedback RMS-normalised, n_loops ~ U{1..4}) with gradient through the last 2 passes (loop_grad_passes: 2).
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
    13	train_batch_size: 8   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 2/card x accumulation 4 = 32 (half of A_loop_rms per card: activations of 2 passes are kept). One card: --set train_batch_size=2 gradient_accumulation_steps=16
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
   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms_bp2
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
   114	loop_grad_passes: 2
   115	lambda_recon: 0.5
   116	inloop_eval: false
   117	step_log: step_log.jsonl
   118	save_full_state: true
   119	strict_init: true

codex
## Findings

### BP-01 — MINOR — Eager bf16 diagnostics can remove final-head gradients

Evidence: the autocast cache is cleared only before the first carry pass at [models/lightningdit.py:607](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:607). In hidden-feedback mode, `return_passes=True` subsequently evaluates a non-final diagnostic head under `no_grad` at [models/lightningdit.py:625](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:625), repopulating the cache with graphless head casts. The final head at [models/lightningdit.py:620](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:620) reuses them.

A CPU eager-bf16 probe at depths three with `loop_grad_passes=2` and `all` gave:

```text
return_passes=False: final_layer gradients present
return_passes=True:  final_layer.linear and adaLN gradients None
```

The test at [tests/test_looped.py:1445](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:1445) checks only that returned tensors are detached, without autocast or backward.

Concrete failure scenario: a hidden-feedback gradient call requests per-pass diagnostics under bf16 with compilation disabled or after a compile fallback. The output remains correct and backbone/feedback gradients survive, but every final-head parameter silently receives no gradient. Current training never requests `return_passes`, and a CPU-Inductor probe retained the gradients, so the bp2 arm itself is unaffected.

Smallest fix: before the final pass, clear again when a hidden-mode diagnostic head ran after the first-carry clear. Add an eager-bf16 backward test combining `loop_grad_passes >= 2` and `return_passes=True`.

### BP-02 — MINOR — YAML `true` is silently accepted as one gradient pass

Evidence: validation uses `isinstance(loop_grad_passes, int)` at [models/lightningdit.py:446](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:446). In Python, `bool` is an `int`, so YAML `loop_grad_passes: true` is accepted and behaves as `1`. The invalid-input test at [tests/test_looped.py:1449](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:1449) omits booleans.

Concrete failure scenario: an operator treats the option as an enable/disable flag and writes `true`; training silently remains last-pass-only while `args.json` misleadingly records `true`.

Smallest fix: require `type(loop_grad_passes) is int`, or explicitly reject `bool`, and add `True`/`False` validation cases.

### BP-03 — MINOR — The claimed N=1 regression test compares the new implementation with itself

Evidence: [tests/test_looped.py:1375](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:1375) constructs one model with the default and another with explicit `1`; both necessarily store the same value and execute the same new routine. Comparisons at [tests/test_looped.py:1382](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:1382) cannot detect a regression against the parent commit.

Concrete failure scenario: removing or misplacing the N=1 cache clear would break the reviewed behavior but both sides would fail identically and the test would pass.

Smallest fix: compare against an independent legacy-N=1 reference or the parent implementation, covering outputs, all parameter gradients, head-call count, RNG, and bf16 self-contained-call behavior.

## Verified correct

- The N≥2 graph carries hidden state through `loop_fuse`, RMS normalization, and—in HQ/both—through the intermediate head, clean estimate, and `loop_embed`; earlier state is graphless and shared anchor/conditioning/DINO tensors remain live.
- The handwritten reference independently spells out the unroll, detachment boundary, HQ estimate, and intermediate head at [tests/test_looped.py:1315](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:1315); it shares only the model’s leaf modules and RMS helper.
- Entry clearing remains before every parametrized prefix, and the first-carry clear is correct for ordinary A/B/C calls, accumulation, DDP, all feedback modes, and feedback-only training.
- N=1 source behavior is unchanged in values, gradients, head count, RNG, and cache-clear placement despite BP-03’s ineffective test.
- Enclosing `no_grad` is respected, and returned pass tensors are detached at [models/lightningdit.py:628](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:628).
- Intermediate HQ heads intentionally contribute parameter and input-path gradients; the compiled block/head variants remain below the recompile limit. A focused CPU-Inductor probe succeeded.
- `loop_grad_passes` adds no state-dict keys; strict initialization, LR groups, EMA, checkpoint resume, `loop_min_depth`, and frozen-backbone handling remain compatible.
- The bp2 config differs from `A_loop_rms.yml` only in its description, batch/accumulation, output directory, and new option. Four GPUs use `2/card × 4 accumulation × 4 cards = 32`.
- At commit `1f8aea1`, evaluation safely refuses the recorded key through `looped_eval/pipeline.py:132-135`; it does not evaluate with wrong numbers. Treating it as training-only is correct because inference runs under `no_grad`.
- Ten representative focused tests passed, including fp32 references, bf16 cached-versus-uncached gradients, HQ isolated contribution, self-contained calls, and config arithmetic.

## Regressions against previously passed behaviour

None in the previously reviewed N=1 path. BP-01 is confined to the new N≥2 gradient path.

G2B-R1-VERDICT-V5H9: FINDINGS
tokens used
133,742
## Findings

### BP-01 — MINOR — Eager bf16 diagnostics can remove final-head gradients

Evidence: the autocast cache is cleared only before the first carry pass at [models/lightningdit.py:607](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:607). In hidden-feedback mode, `return_passes=True` subsequently evaluates a non-final diagnostic head under `no_grad` at [models/lightningdit.py:625](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:625), repopulating the cache with graphless head casts. The final head at [models/lightningdit.py:620](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:620) reuses them.

A CPU eager-bf16 probe at depths three with `loop_grad_passes=2` and `all` gave:

```text
return_passes=False: final_layer gradients present
return_passes=True:  final_layer.linear and adaLN gradients None
```

The test at [tests/test_looped.py:1445](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:1445) checks only that returned tensors are detached, without autocast or backward.

Concrete failure scenario: a hidden-feedback gradient call requests per-pass diagnostics under bf16 with compilation disabled or after a compile fallback. The output remains correct and backbone/feedback gradients survive, but every final-head parameter silently receives no gradient. Current training never requests `return_passes`, and a CPU-Inductor probe retained the gradients, so the bp2 arm itself is unaffected.

Smallest fix: before the final pass, clear again when a hidden-mode diagnostic head ran after the first-carry clear. Add an eager-bf16 backward test combining `loop_grad_passes >= 2` and `return_passes=True`.

### BP-02 — MINOR — YAML `true` is silently accepted as one gradient pass

Evidence: validation uses `isinstance(loop_grad_passes, int)` at [models/lightningdit.py:446](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:446). In Python, `bool` is an `int`, so YAML `loop_grad_passes: true` is accepted and behaves as `1`. The invalid-input test at [tests/test_looped.py:1449](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:1449) omits booleans.

Concrete failure scenario: an operator treats the option as an enable/disable flag and writes `true`; training silently remains last-pass-only while `args.json` misleadingly records `true`.

Smallest fix: require `type(loop_grad_passes) is int`, or explicitly reject `bool`, and add `True`/`False` validation cases.

### BP-03 — MINOR — The claimed N=1 regression test compares the new implementation with itself

Evidence: [tests/test_looped.py:1375](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:1375) constructs one model with the default and another with explicit `1`; both necessarily store the same value and execute the same new routine. Comparisons at [tests/test_looped.py:1382](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:1382) cannot detect a regression against the parent commit.

Concrete failure scenario: removing or misplacing the N=1 cache clear would break the reviewed behavior but both sides would fail identically and the test would pass.

Smallest fix: compare against an independent legacy-N=1 reference or the parent implementation, covering outputs, all parameter gradients, head-call count, RNG, and bf16 self-contained-call behavior.

## Verified correct

- The N≥2 graph carries hidden state through `loop_fuse`, RMS normalization, and—in HQ/both—through the intermediate head, clean estimate, and `loop_embed`; earlier state is graphless and shared anchor/conditioning/DINO tensors remain live.
- The handwritten reference independently spells out the unroll, detachment boundary, HQ estimate, and intermediate head at [tests/test_looped.py:1315](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:1315); it shares only the model’s leaf modules and RMS helper.
- Entry clearing remains before every parametrized prefix, and the first-carry clear is correct for ordinary A/B/C calls, accumulation, DDP, all feedback modes, and feedback-only training.
- N=1 source behavior is unchanged in values, gradients, head count, RNG, and cache-clear placement despite BP-03’s ineffective test.
- Enclosing `no_grad` is respected, and returned pass tensors are detached at [models/lightningdit.py:628](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:628).
- Intermediate HQ heads intentionally contribute parameter and input-path gradients; the compiled block/head variants remain below the recompile limit. A focused CPU-Inductor probe succeeded.
- `loop_grad_passes` adds no state-dict keys; strict initialization, LR groups, EMA, checkpoint resume, `loop_min_depth`, and frozen-backbone handling remain compatible.
- The bp2 config differs from `A_loop_rms.yml` only in its description, batch/accumulation, output directory, and new option. Four GPUs use `2/card × 4 accumulation × 4 cards = 32`.
- At commit `1f8aea1`, evaluation safely refuses the recorded key through `looped_eval/pipeline.py:132-135`; it does not evaluate with wrong numbers. Treating it as training-only is correct because inference runs under `no_grad`.
- Ten representative focused tests passed, including fp32 references, bf16 cached-versus-uncached gradients, HQ isolated contribution, self-contained calls, and config arithmetic.

## Regressions against previously passed behaviour

None in the previously reviewed N=1 path. BP-01 is confined to the new N≥2 gradient path.

G2B-R1-VERDICT-V5H9: FINDINGS
