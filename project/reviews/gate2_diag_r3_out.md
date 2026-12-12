OpenAI Codex v0.175.0
--------
workdir: /mnt/sde/hyunbin/LoopedVOSR
model: gpt-5.6-sol
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 01a26891-538d-7fc0-852e-7646392e9ab0
--------
user
You are the independent, adversarial code reviewer for the "Looped VOSR" experiment, diagnostics review, round 3 (confirmation of the one item left open in round 2). Verify against the code; do not take the author's word for anything.

Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (git branch `looped`). Your round-2 report is `project/reviews/gate2_diag_r2_out.md` (final answer near the end): DG-02 to DG-07 RESOLVED, no regressions, no new issues; DG-01 PARTIAL because `check_identities()` in `looped_eval/analyze.py` returned early when `--allow_unverified_identity` was set and any identity was missing, so known conflicting identities were still averaged or compared as one.

The fix is ONE commit whose subject starts with "analyze: known checkpoint identities must agree even with the unverified override"; find it with `git log --oneline -8` and review `git show <sha>` (files: `looped_eval/analyze.py`, `tests/test_eval_mech.py`), reading files at that commit with `git show <sha>:<path>`. Ignore the working tree and the unrelated commits between (OCR evaluation, training-side gradient option), which have their own reviews.

Author's response: known identities are now checked first in every case. `None` is removed from each side's identity set; more than one known identity on a side raises; for a same-tag transition, different known identities raise; only then are units without an identity either refused (no override) or admitted and marked `identity_verified: false` (override). A new test covers your four round-2 cases with and without the override, and a negative control shows the previous code returned instead of raising.

Your tasks:
1. DG-01: RESOLVED, PARTIAL or NOT RESOLVED, with file:line. Re-run your four round-2 cases against the new function, and try to find any remaining way two different known checkpoints are compared or averaged as one: across seeds, across datasets, across pooled SA-Text levels, on the control side, with mixed manifest versions, or because identities are gathered per comparison in a way that lets a conflict in one dataset be masked by another.
2. Regressions from this commit only.
3. New BLOCKER/MAJOR issues only.

Finish with a final line that begins with the token `G2D-R3-VERDICT-Y2F5:` followed by a space and exactly one word, PASS or FINDINGS. PASS means DG-01 is RESOLVED and there are no new BLOCKER/MAJOR issues.

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll trace the target commit from the log, reconstruct DG-01’s round-2 cases from the prior report, then run those cases against the committed code and audit every identity aggregation path. I’ll ignore the working tree and review only the target commit and its parent.
exec
/bin/bash -lc "git log --oneline -8 && sed -n '1,260p' project/reviews/gate2_diag_r2_out.md" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
f3dab74 analyze: known checkpoint identities must agree even with the unverified override
47611d5 Add OCR secondary evaluation: TAIR spotting protocol runner, image export, parsing and analysis
4a68425 Diagnostics review round 1: checkpoint identity, source clustering, one-step only, latent text split
1f8aea1 Add gradient through the last N passes (loop_grad_passes)
430994f Add per-pass correction diagnostics, measured feedback magnitude and paired-gain analysis
423bdd1 Add feedback-only training on a frozen backbone; harden gradient tests
7b07779 plan: integrate external design review (paired gains, diagnostics, frozen-control and two-pass experiments)
415c6ed plan: record repository setup and conventions
OpenAI Codex v0.175.0
--------
workdir: /mnt/sde/hyunbin/LoopedVOSR
model: gpt-5.6-sol
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 01a26889-d84d-7923-a4a1-806ac4dc4526
--------
user
You are the independent, adversarial code reviewer for the "Looped VOSR" experiment, diagnostics review, round 2 (confirmation of fixes). Verify against the code; do not take the author's word for anything.

Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (git branch `looped`). Round 1 reviewed commit 430994f ("Add per-pass correction diagnostics, measured feedback magnitude and paired-gain analysis"); your report is `project/reviews/gate2_diag_r1_out.md` (final answer near the end). The fixes are in ONE later commit whose subject starts with "Diagnostics review round 1:"; find it with `git log --oneline -8` and review `git show <sha>` together with the resulting files at that commit (`git show <sha>:<path>`). Files: `eval_looped.py`, `looped_eval/analyze.py`, `looped_eval/mech.py`, `looped_eval/pipeline.py`, `tests/test_eval_mech.py`. Between 430994f and the fix commit there is one unrelated commit on the training side (`loop_grad_passes`); it is reviewed separately, ignore it except where the evaluation loader must accept its args.json key. Ignore the working tree, which holds later in-progress work.

Author's response to round 1:
- DG-01 (checkpoint identity): identity = (weights_sha256, args_json_sha256) from each unit's manifest. For every comparison the identities are gathered over all datasets and seeds; each side must have exactly one, and for a same-tag transition both pass counts must share it; violations raise. Units without a manifest are refused unless `--allow_unverified_identity` is passed, in which case every result carries `identity_verified: false` and the table says so.
- DG-02 (source clustering): `source_of(stem, dataset)` is dataset-aware and raises on an unknown form. SA-Text `^(sa_\d+)_crop_\d+$`; Real-Text `^(.+?)_(?:x4(?:_\d+)?|HR)_crop_\d+$` (source = camera and id); RealSR `^((?:Canon|Nikon)_\d+)_LR4$`; ScreenSR `^(\d{3})$` (each pair its own source, an assumption). Claimed counts on the real stems: SA-Text test 986 sources (972 with one crop, 14 with two), Real-Text 235 sources with at most 27 crops. Real data directories are listed in `project/plan.md` section 11.1; check the regexes against the real file names yourself.
- DG-03: `--diagnostics` with any `--n_steps` other than 1 is a parser error, and the record builder asserts one sampling step; rho and the replay check are also one-step only.
- DG-04: latent r/a/G are recorded for `all`, `text` and `nontext` on annotated datasets, with coverage = fraction of each 8x8 pixel block inside the polygons on the 64x64 latent grid, and errors and updates weighted by sqrt(coverage) or sqrt(1 - coverage); the pixel split uses the same function with a 0/1 mask. Diagnostics version raised from 2 to 3.
- DG-05: the manifest of diagnostic units on annotated datasets records and compares the annotation file's SHA-256.
- DG-06: the replay check requires exactly n_loops entries in each list, compares every index, requires n_loops - 1 feedback terms, and requires the sampled output to equal the last returned and last replayed outputs.
- DG-07: zero error is checked before zero update and yields None.
- Also: `loop_grad_passes` accepted as a training-only args.json key.
- Tests: 72 pass (41 core, 31 mech).

Your tasks:
1. For each of DG-01..DG-07: RESOLVED, PARTIAL (say exactly what remains) or NOT RESOLVED, with file:line at the fix commit. For DG-01 try to construct a case where two different checkpoints are still compared as one (same tag, legacy units, mixed manifest versions, control comparisons, pooled SA-Text). For DG-02 run the regexes against the actual stems of every dataset and report the source counts you get and any stem that fails to parse; consider whether the Real-Text regex can mis-group distinct photographs or split one. For DG-04 check the weighting mathematics and the latent-grid geometry (512 px image, 8 px per latent cell, row/column order).
2. Regressions from this fix commit: pixels or metric values for the same inputs, resume behaviour for units already on disk, diagnostics-version handling, anything that would make a normal run fail.
3. New BLOCKER/MAJOR issues only. No new minors or style points.

Format: one block per finding id with status and evidence; then "Regressions" and "New issues" (say "none" where there are none). Finish with a final line that begins with the token `G2D-R2-VERDICT-K4W7:` followed by a space and exactly one word, PASS or FINDINGS. PASS means DG-01..DG-07 are RESOLVED and there are no new BLOCKER/MAJOR issues.

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll anchor every conclusion to the fix commit’s blobs, not the working tree. I’ll first identify the commit and reconstruct the round-1 acceptance criteria, then trace each diagnostic path and independently scan the real dataset stems.
exec
/bin/bash -lc "git log --oneline -8 && git status --short --branch && sed -n '1,260p' project/reviews/gate2_diag_r1_out.md && rg -n \"11\\.1|SA-Text|Real-Text|RealSR|ScreenSR\" project/plan.md" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
4a68425 Diagnostics review round 1: checkpoint identity, source clustering, one-step only, latent text split
1f8aea1 Add gradient through the last N passes (loop_grad_passes)
430994f Add per-pass correction diagnostics, measured feedback magnitude and paired-gain analysis
423bdd1 Add feedback-only training on a frozen backbone; harden gradient tests
7b07779 plan: integrate external design review (paired gains, diagnostics, frozen-control and two-pass experiments)
415c6ed plan: record repository setup and conventions
bf17245 Add project plan, code review log and server scripts
20e4ffb Add evaluation pipeline and stage 0 diagnostics
## looped...origin/main [ahead 3]
 M eval_looped.py
 A looped_eval/ocr_analyze.py
 A looped_eval/ocr_common.py
 A looped_eval/ocr_regions.py
 A looped_eval/ocr_tair.py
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
 A tests/test_eval_ocr.py
 M tests/test_looped.py
?? project/reviews/gate2_bptt_r1_out.md
?? project/reviews/gate2_bptt_r1_prompt.md
?? project/reviews/gate2_diag_r1_out.md
?? project/reviews/gate2_diag_r1_prompt.md
?? project/reviews/gate2_diag_r2_out.md
?? project/reviews/gate2_diag_r2_prompt.md
?? project/reviews/gate2_frozen_r1_out.md
?? project/reviews/gate2_frozen_r1_prompt.md
OpenAI Codex v0.175.0
--------
workdir: /mnt/sde/hyunbin/LoopedVOSR
model: gpt-5.6-sol
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 01a26873-101a-7743-944c-1a4ee1cc80fa
--------
user
You are the independent, adversarial code reviewer for the "Looped VOSR" experiment. You have passed the evaluation side (round 4) and the feedback feature. This review covers ONE new commit on the evaluation side. Its numbers will be used to decide whether looping does anything, so a silent error here misleads the whole project. Verify everything against the code; do not take the author's word for anything.

Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (git branch `looped`). The commit under review is the one whose subject starts with "Add per-pass correction diagnostics, measured feedback magnitude and paired-gain analysis"; find it with `git log --oneline -6` and review `git show <sha>`. Files in it: `eval_looped.py`, `looped_eval/pipeline.py` (modified), `looped_eval/mech.py`, `looped_eval/text_regions.py`, `looped_eval/analyze.py`, `tests/test_eval_mech.py` (new). IMPORTANT: the working tree contains later, unreviewed, in-progress edits by other authors (for example `models/lightningdit.py`, `train_vosr_distill.py`); read file contents at the commit with `git show <sha>:<path>`, and for the model use the version at that commit. Specification: `project/plan.md` section 11.16 ("Analysis") and 11.4 (evaluation rules). Earlier reports: `project/reviews/`.

## What the commit claims to do
1. Under `--diagnostics`, per image and per pass transition k -> k+1, in latent space: with z_hat_k = z_t - t*u_k (the clean-latent estimate of pass k), z_GT = the HQ image encoded through the same VAE path and mode as the LQ image, e_k = z_GT - z_hat_k and D_k = z_hat_{k+1} - z_hat_k, record r = |D|/|e|, a = cos(e, D), and G = 2*r*a - r^2, which is claimed to be exactly the relative reduction in squared error.
2. Measured feedback magnitude rho = per-token norm of the feedback term actually added to the anchor (loop_fuse of the hidden state, RMS-normalised when configured, plus loop_embed of the estimate in hq/both) divided by the per-token norm of the anchor x0: per-image mean and 95th percentile, and coverage-weighted means inside and outside annotated text polygons on the 32x32 token grid.
3. The pass inputs are recomputed outside the model ("replay") from the model's own modules, and the pipeline raises unless the replayed hidden states and outputs equal the model's `return_passes` results bit for bit; the model's own output is what sampling uses.
4. `--pixel_diagnostics N`: decode every pass for the first N images and compute r, a, G in pixel space, over the whole image and over text and non-text pixels.
5. `looped_eval/analyze.py`: paired gains on finished units. Same-checkpoint transitions (1->2, 2->4, 4->8, 8->16, 1->4) and looped-at-K versus a control at 1 pass, per image and seed with the same noise; metrics oriented higher-is-better; averaged over seeds within an image; 95% percentile cluster bootstrap over SOURCE images (stem with `_crop_<n>` stripped), with SA-Text levels pooled by source; refuses to pair units that disagree on dataset, seeds, steps, colour fix, limit, image list.
6. `--assert_same_backbone`: for a feedback-only run, every non-feedback tensor must be bit-identical to a named control checkpoint.
7. `--n_loops 8 16` works; manifest gains a diagnostics version and a `pixel_diagnostics` key; `loop_min_depth` accepted as a training-only args.json key.

## What to hunt for
- The mathematics: sign conventions of e and D; whether G as computed equals (|e_k|^2 - |e_{k+1}|^2)/|e_k|^2 for the tensors actually used; whether z_hat_k is the right estimate at every sampling step when n_steps > 1 and for every (t, r); whether z_GT and z_hat live in the same space (latent scaling factor, posterior mode versus sample, dtype); reductions over the right dimensions (per image, not per batch); float precision.
- The replay: does it reproduce the model for every feedback mode and normalisation, and is the equality check real (compares the right tensors, cannot pass vacuously, runs on every step)? Can the replay or the diagnostics path change the sampled output, the RNG stream, or autocast/precision relative to a run without `--diagnostics`? Is the feedback term measured the one actually added (after normalisation, including both terms in `both` mode)?
- Text regions: polygon coordinates versus image size and the token grid (512 px images, 16 px per token, row/column order, the VAE's 8x and the patch size), coverage weighting, images without annotations, annotation keys that do not match image stems.
- Pixel diagnostics: which decoder, value range, which images, and whether text masks align with decoded pixels.
- analyze.py: orientation of every metric (lpips, dists, niqe lower-is-better; psnr, ssim, musiq, maniqa higher-is-better); pairing by image AND seed; seed averaging before bootstrap; cluster definition for every dataset's stem format (check real stems in the data directories listed in plan.md 11.1); pooling across SA-Text levels; percentile indices; behaviour with missing units or seeds; whether the "control" comparison really uses the same noise (same seed and same image index); anything that could pair different images or different checkpoints.
- Manifest and resume: can a unit computed without diagnostics be mistaken for one with, or old diagnostics for new? Do existing finished units stay valid?
- `--assert_same_backbone`: could it pass when a backbone tensor differs (key filtering, dtype, EMA versus raw selection)?
- Tests that pass vacuously, especially the identity test, the replay test and the known-answer bootstrap tests.

## How to report
Quote file:line at the commit. No style or naming remarks. For each finding: id (DG-01, ...), severity (BLOCKER = wrong numbers or an invalid comparison; MAJOR = likely to mislead or fail in a real run; MINOR = worth fixing, does not change conclusions), evidence, a concrete failure scenario, and the smallest fix. Most severe first. Under "Verified correct", one line each for the important things you checked. Under "Regressions against previously passed behaviour" say "none" or list them.

Finish with a final line that begins with the token `G2D-R1-VERDICT-R8T2:` followed by a space and exactly one word, PASS or FINDINGS.

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll review the target commit in isolation, using only `git show <sha>:<path>` (and the model version from that tree), then cross-check the implementation against sections 11.16/11.4, real dataset stem formats, and the new tests. I’ll report only correctness or behavioral findings with commit-accurate line references.
exec
/bin/bash -lc 'git log --oneline -6' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
430994f Add per-pass correction diagnostics, measured feedback magnitude and paired-gain analysis
423bdd1 Add feedback-only training on a frozen backbone; harden gradient tests
7b07779 plan: integrate external design review (paired gains, diagnostics, frozen-control and two-pass experiments)
415c6ed plan: record repository setup and conventions
bf17245 Add project plan, code review log and server scripts
20e4ffb Add evaluation pipeline and stage 0 diagnostics

exec
/bin/bash -lc 'git show --stat --oneline 430994f && git show --format=fuller --no-ext-diff --unified=80 430994f -- eval_looped.py looped_eval/pipeline.py looped_eval/mech.py looped_eval/text_regions.py looped_eval/analyze.py tests/test_eval_mech.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 8ms:
430994f Add per-pass correction diagnostics, measured feedback magnitude and paired-gain analysis
 eval_looped.py              |  93 ++++++++---
 looped_eval/analyze.py      | 196 +++++++++++++++++++++++
 looped_eval/mech.py         | 176 +++++++++++++++++++++
 looped_eval/pipeline.py     |  65 +++++++-
 looped_eval/text_regions.py |  65 ++++++++
 tests/test_eval_mech.py     | 378 ++++++++++++++++++++++++++++++++++++++++++++
 6 files changed, 945 insertions(+), 28 deletions(-)
commit 430994f3823d8aae93c4bd2114960c4accb33300
Author:     paulcho98 <paul.hyunbin@gmail.com>
AuthorDate: Sat Dec 12 13:11:32 2026 +0900
Commit:     paulcho98 <paul.hyunbin@gmail.com>
CommitDate: Sat Dec 12 13:11:32 2026 +0900

    Add per-pass correction diagnostics, measured feedback magnitude and paired-gain analysis
    
    Diagnostics (--diagnostics): per pass transition, in latent space against
    the encoded ground truth, the update size r, its alignment a with the
    remaining error, and the exact relative squared-error reduction
    G = 2ra - r^2; the measured ratio of the feedback term to the anchor
    tokens, overall and inside/outside annotated text regions. The pass
    inputs are replayed from the model's own modules and must reproduce the
    model's hidden states and outputs bit for bit. Optional decoded
    pixel-space version on the first N images (--pixel_diagnostics).
    
    looped_eval/analyze.py: same-checkpoint gains between pass counts
    (1-2, 2-4, 4-8, 8-16, 1-4) and looped-versus-control gains, paired by
    image and noise seed, with a cluster bootstrap over source images
    (SA-Text levels pooled by source).
    
    --assert_same_backbone verifies a feedback-only run's backbone is
    bit-identical to its control. loop_min_depth is accepted as a
    training-only key.
    
    Not yet reviewed.

diff --git a/eval_looped.py b/eval_looped.py
index 87b2817..f7995d0 100644
--- a/eval_looped.py
+++ b/eval_looped.py
@@ -1,271 +1,324 @@
 """Looped VOSR evaluation: fixed-noise inference + in-memory metrics, resumable per unit.
 
 A unit is (checkpoint tag, dataset, seed, n_steps, n_loops, colour fix). Each finished unit has
   <out_dir>/<tag>/<dataset>/<unit>.jsonl         one row per image
   <out_dir>/<tag>/<dataset>/<unit>.summary.json  means + cost + manifest (written last = done marker)
 Both are written atomically. A unit whose summary exists is skipped only if its manifest (weights
 SHA-256, args.json SHA-256, dataset pair-list fingerprint, every output-affecting option, batch
 size and save_images; see COMPARED) equals the current one; any mismatch is an error. Summaries without a manifest (written before manifests
 existed) are "legacy" and are skipped only with --accept_legacy. Metric and diagnostic values must
 be finite, otherwise the unit fails and nothing is written.
 
 Example (released student, RealSR + ScreenSR, locked colour fix, three seeds):
   CUDA_VISIBLE_DEVICES=6 python eval_looped.py --ckpt preset/ckpts/VOSR_0.5B_os --datasets realsr screensr
 """
 import argparse
 import hashlib
 import json
 import math
 import os
 import time
 
 import numpy as np
 import torch
 from PIL import Image
 
-from looped_eval.pipeline import Pipeline, resolve_checkpoint, to_uint8, color_fix, COLOR_FIXES
+from looped_eval.pipeline import Pipeline, resolve_checkpoint, to_uint8, color_fix, COLOR_FIXES, backbone_check
 from looped_eval.data import DATASETS, dataset_pairs
 from looped_eval.noise import batch_noise, __doc__ as NOISE_DOC
 from looped_eval.metrics import Metrics, EVERY_SEED, FIRST_SEED_ONLY
+from looped_eval.mech import per_image_records, pixel_records, flat_values, mean_structure
+from looped_eval.text_regions import instances_for, polygon_mask, token_coverage
 
 
 def unit_name(seed, n_steps, n_loops, cf, limit=None):
     return f'seed{seed}_steps{n_steps}_loops{n_loops}_{cf}' + (f'_first{limit}' if limit else '')
 
 
 def atomic_write(path, text):
     tmp = f'{path}.tmp{os.getpid()}'
     with open(tmp, 'w') as f:
         f.write(text)
     os.replace(tmp, path)
 
 
 def file_sha256(path, _cache={}):
     st = os.stat(path)
     key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)  # hash each file version once
     if key not in _cache:
         h = hashlib.sha256()
         with open(path, 'rb') as f:
             for chunk in iter(lambda: f.read(1 << 24), b''):
                 h.update(chunk)
         _cache[key] = h.hexdigest()
     return _cache[key]
 
 
 def pairs_fingerprint(pairs, scale):
     return hashlib.sha256(json.dumps([scale, pairs]).encode()).hexdigest()
 
 
 MANIFEST_VERSION = 2
 # Compared before a finished unit is skipped. Content hashes, not paths, identify the checkpoint,
 # args.json and pair list (paths are recorded as realpaths for information only). batch_size is
 # compared because the summary's latency/peak memory depend on it; save_images because raising
 # it on a finished unit would otherwise silently save nothing.
 COMPARED = ['weights_sha256', 'args_json_sha256', 'dataset', 'pairs_sha256', 'n_images', 'scale',
             'limit', 'seed', 'n_steps', 'n_loops', 'color_fix', 'metrics', 'diagnostics', 'noise',
-            'batch_size', 'save_images']
+            'batch_size', 'save_images', 'pixel_diagnostics']
+# Value assumed for a compared key that an older manifest does not have.
+MANIFEST_DEFAULTS = {'pixel_diagnostics': 0}
+# 'diagnostics' in the manifest: False, or the version of the diagnostic record set. Version 1
+# (recorded as True) had rel_dh/rel_du only; version 2 adds looped_eval.mech's records, so a
+# version-1 unit asked for again with --diagnostics fails loudly instead of being skipped.
+DIAGNOSTICS_VERSION = 2
 
 
 def unit_manifest(a, weight_path, args_json, dataset, pairs, scale, seed, n_steps, n_loops, cf):
     """Everything that determines a unit's recorded numbers and outputs."""
     return {
         'manifest_version': MANIFEST_VERSION,
         'weights': os.path.realpath(weight_path), 'weights_sha256': file_sha256(weight_path),
         'args_json': os.path.realpath(args_json), 'args_json_sha256': file_sha256(args_json),

exec
/bin/bash -lc 'tail -n 220 project/reviews/gate2_diag_r2_out.md && git show --stat --oneline f3dab74 && git show --format=fuller --no-ext-diff --unified=100 f3dab74 -- looped_eval/analyze.py tests/test_eval_mech.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
436-   436	
437-   437	@pytest.mark.parametrize('script', ['eval_looped.py', 'stage0/assert_equivalence.py', 'stage0/block_probe.py',
438:   438	                                    'stage0/repeat_skip.py', 'stage0/teacher_gap.py',
439-   439	                                    'stage0/crosscheck_upstream.py', 'stage0/repro_variants.py'])
440-   440	def test_script_help_runs(script):
441-   441	    import subprocess
442-   442	    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', TORCHDYNAMO_DISABLE='1')
443-   443	    r = subprocess.run([sys.executable, script, '--help'], cwd=ROOT, env=env, capture_output=True,
--
504-   504	    lq, noise = torch.randn(2, 4, 8, 8, generator=g), torch.randn(2, 4, 8, 8, generator=g)
505-   505	    z = [torch.randn(2, 16, 16, generator=g)]
506-   506	    hq_model = P.build_model(_mode_args(loop=True, loop_feedback='hq'), _mode_sd('hq')).eval()
507-   507	    hq_model.forward = hq_model.forward_flexible
508-   508	    with torch._dynamo.config.patch(disable=True):
509:   509	        out, diag = _bare_pipeline(hq_model).sample(lq, z, noise, 1, 3, diagnostics=True)
510-   510	        assert out.shape == lq.shape and len(diag['rel_dh'][0][0]) == 2
511-   511	        plain = P.build_model(_mode_args(), _mode_sd(None)).eval()
512-   512	        plain.forward = plain.forward_flexible
513-   513	        with pytest.raises(AssertionError, match='looped checkpoint'):
514-   514	            _bare_pipeline(plain).sample(lq, z, noise, 1, 2)

exec
/bin/bash -lc "python -c 'import os,re,collections
p=\"/mnt/nvme1n1/unit_dataset/real_text/LQ\";pat=re.compile(r\""'^(.+?)_(?:x4(?:_'"\\d+)?|HR)_crop_\\d+"'$")
g=collections.defaultdict(list)
for f in os.listdir(p):
 s=os.path.splitext(f)[0];m=pat.match(s)
 if m:g[m.group(1)].append(s)
for k in ["Canon_001","Canon_12","DSC_1023","IMG_227","P1160820","sony_50"]:
 print(k,len(g[k]),sorted(g[k]))
'"'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 29ms:
Canon_001 1 ['Canon_001_HR_crop_1']
Canon_12 5 ['Canon_12_x4_13_crop_0', 'Canon_12_x4_14_crop_0', 'Canon_12_x4_23_crop_0', 'Canon_12_x4_24_crop_0', 'Canon_12_x4_5_crop_0']
DSC_1023 17 ['DSC_1023_x4_12_crop_0', 'DSC_1023_x4_14_crop_0', 'DSC_1023_x4_15_crop_0', 'DSC_1023_x4_16_crop_0', 'DSC_1023_x4_17_crop_0', 'DSC_1023_x4_18_crop_0', 'DSC_1023_x4_19_crop_0', 'DSC_1023_x4_21_crop_0', 'DSC_1023_x4_24_crop_0', 'DSC_1023_x4_25_crop_0', 'DSC_1023_x4_26_crop_0', 'DSC_1023_x4_29_crop_0', 'DSC_1023_x4_30_crop_0', 'DSC_1023_x4_33_crop_0', 'DSC_1023_x4_41_crop_0', 'DSC_1023_x4_42_crop_0', 'DSC_1023_x4_9_crop_0']
IMG_227 27 ['IMG_227_x4_0_crop_0', 'IMG_227_x4_11_crop_0', 'IMG_227_x4_12_crop_0', 'IMG_227_x4_15_crop_0', 'IMG_227_x4_15_crop_1', 'IMG_227_x4_1_crop_0', 'IMG_227_x4_21_crop_0', 'IMG_227_x4_22_crop_0', 'IMG_227_x4_23_crop_0', 'IMG_227_x4_24_crop_0', 'IMG_227_x4_2_crop_0', 'IMG_227_x4_30_crop_0', 'IMG_227_x4_31_crop_0', 'IMG_227_x4_34_crop_0', 'IMG_227_x4_39_crop_0', 'IMG_227_x4_42_crop_0', 'IMG_227_x4_43_crop_1', 'IMG_227_x4_45_crop_0', 'IMG_227_x4_46_crop_0', 'IMG_227_x4_47_crop_0', 'IMG_227_x4_48_crop_0', 'IMG_227_x4_49_crop_0', 'IMG_227_x4_4_crop_0', 'IMG_227_x4_52_crop_0', 'IMG_227_x4_53_crop_0', 'IMG_227_x4_6_crop_0', 'IMG_227_x4_7_crop_0']
P1160820 11 ['P1160820_x4_15_crop_0', 'P1160820_x4_16_crop_0', 'P1160820_x4_18_crop_0', 'P1160820_x4_21_crop_0', 'P1160820_x4_27_crop_0', 'P1160820_x4_28_crop_0', 'P1160820_x4_31_crop_1', 'P1160820_x4_33_crop_0', 'P1160820_x4_42_crop_0', 'P1160820_x4_43_crop_0', 'P1160820_x4_47_crop_0']
sony_50 27 ['sony_50_x4_0_crop_0', 'sony_50_x4_11_crop_0', 'sony_50_x4_13_crop_0', 'sony_50_x4_15_crop_0', 'sony_50_x4_18_crop_0', 'sony_50_x4_1_crop_0', 'sony_50_x4_21_crop_0', 'sony_50_x4_22_crop_0', 'sony_50_x4_23_crop_0', 'sony_50_x4_27_crop_0', 'sony_50_x4_28_crop_0', 'sony_50_x4_2_crop_0', 'sony_50_x4_30_crop_0', 'sony_50_x4_31_crop_0', 'sony_50_x4_39_crop_0', 'sony_50_x4_42_crop_0', 'sony_50_x4_43_crop_0', 'sony_50_x4_45_crop_0', 'sony_50_x4_46_crop_0', 'sony_50_x4_47_crop_0', 'sony_50_x4_48_crop_0', 'sony_50_x4_49_crop_0', 'sony_50_x4_51_crop_0', 'sony_50_x4_52_crop_0', 'sony_50_x4_6_crop_0', 'sony_50_x4_7_crop_0', 'sony_50_x4_8_crop_0']

exec
/bin/bash -lc "python -c 'import os,re,collections
p=\"/mnt/nvme1n1/unit_dataset/real_text/LQ\";pat=re.compile(r\""'^(.+?)_(x4(?:_'"\\d+)?|HR)_crop_\\d+"'$");g=collections.defaultdict(set)
for f in os.listdir(p):
 s=os.path.splitext(f)[0];m=pat.match(s);g[m.group(1)].add("HR" if m.group(2)=="HR" else "x4")
print("sources with HR",sum("HR" in v for v in g.values()),"with x4",sum("x4" in v for v in g.values()),"both",[(k,v) for k,v in g.items() if len(v)>1])
'"'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 30ms:
sources with HR 60 with x4 175 both []

exec
/bin/bash -lc 'ps -o pid,etime,pcpu,pmem,stat,args -C python | tail -10' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
    PID     ELAPSED %CPU %MEM STAT COMMAND

exec
/bin/bash -lc "ps aux | rg 'pytest|loopedvosr-4a68425|test_eval' | rg -v 'rg '" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 18ms:
 succeeded in 251062ms:
........................................................................ [100%]
72 passed in 249.91s (0:04:09)

codex
Reviewed fix commit `4a68425ce2bbce4b057407750a7ab8a2383c691b` in isolation. The commit-isolated suites pass: 72 tests total.

### DG-01 — PARTIAL

Checkpoint identity is now collected across seeds and datasets and same-tag identities are compared (`looped_eval/analyze.py:55-58,119-122,181-182`). Fully manifested same-tag transitions, mixed hashes across seeds/datasets, control-side mixtures, and pooled SA-Text mixtures are rejected.

What remains: `check_identities()` returns immediately when either identity set contains `None` and `--allow_unverified_identity` is enabled (`looped_eval/analyze.py:155-167`). This bypasses both the one-identity-per-side test and same-tag equality test.

I confirmed these cases return `False` rather than raising:

- Same tag: side A `{None, checkpoint_A}`, side B `{checkpoint_B}`.
- One side `{None, checkpoint_A, checkpoint_C}`, other side `{checkpoint_B}`.
- A control side containing `{None, control_A, control_B}`.
- The same mixtures accumulated across pooled SA-Text levels.

Results are marked `identity_verified: false` and the table warns accordingly (`looped_eval/analyze.py:189-190,202-203,232-236`), but known conflicting identities are still averaged. Without the override, legacy units are correctly refused. Mixed manifest versions that both contain the two hashes are handled correctly.

What remains to fix: remove `None`, reject more than one known identity per side, and reject unequal known identities for same-tag comparisons before allowing the remaining unverifiable portion.

### DG-02 — RESOLVED

The parser is dataset-aware, anchored, and rejects unknown forms (`looped_eval/analyze.py:38-52`); clustering uses it directly (`looped_eval/analyze.py:183-184`).

Independent scan of every actual stem:

- SA-Text lv1: 1,000 stems, 986 sources; 972×1 crop and 14×2 crops; zero failures.
- SA-Text lv2: identical counts; zero failures.
- SA-Text lv3: identical counts; zero failures.
- Real-Text: 847 stems, 235 sources, maximum 27 crops; zero failures.
- RealSR: 100 stems and 100 sources; zero failures.
- ScreenSR: 130 stems and 130 assumed-independent sources; zero failures.

For Real-Text, the full camera/photo identifier remains in group 1, while only the terminal `HR` or `x4[_tile]` and crop suffix are removed. Thus tiles such as `DSC_1023_x4_12_crop_0` and `DSC_1023_x4_42_crop_0` group together, while different camera/ID prefixes remain separate. I found no actual stem indicating a split or collision between distinct photographs.

### DG-03 — RESOLVED

The CLI rejects `--diagnostics` whenever any requested sampling-step count differs from one (`eval_looped.py:203-206`). The record builder independently requires exactly one `z_hat` step (`eval_looped.py:142`). Consequently replay, rho, latent, and pixel diagnostics cannot be recorded through the evaluator for the invalid multi-step case.

### DG-04 — RESOLVED

Annotated datasets now record latent `all`, `text`, and `nontext` statistics (`looped_eval/mech.py:133-155`). The coverage-weighted implementation multiplies both target and estimates by `sqrt(weight)` in float64 (`looped_eval/mech.py:104-109`), giving exactly:

- weighted squared error,
- weighted squared update,
- weighted error/update dot product,
- and therefore the correct weighted `r`, `a`, and `G`.

Geometry is correct:

- All real HQ files are 512×512.
- Polygon points are passed as `(x,y)` and stored as array `[row=y, column=x]` (`looped_eval/text_regions.py:49-57`).
- Pooling to the 64×64 latent grid uses 8×8 pixel blocks (`looped_eval/text_regions.py:60-65`; `eval_looped.py:144-148`).
- Coverage is shaped `(B,1,H,W)`, aligning rows and columns with `(B,C,H,W)` latents (`looped_eval/mech.py:140-148`).
- Pixel regions use the same weighting function with the binary polygon mask (`looped_eval/mech.py:158-164`).

### DG-05 — RESOLVED

Diagnostic manifests for annotated datasets include the annotation file’s SHA-256 (`eval_looped.py:78-95`). It is a compared key (`eval_looped.py:66-70,120-124`), so changed annotations invalidate an existing unit. Unannotated and non-diagnostic units use `None`.

### DG-06 — RESOLVED

Replay now requires exactly `n_loops` replayed and returned hidden/output entries, compares every index, verifies the sampled output against both final lists, and requires exactly `n_loops - 1` feedback terms (`looped_eval/pipeline.py:301-314`). Empty or truncated lists no longer pass vacuously.

### DG-07 — RESOLVED

Zero error is checked before zero update (`looped_eval/mech.py:91-98`). An exact estimate, including an empty weighted region, produces `None`; a non-exact estimate with no update produces zero gain.

### Regressions

None.

The non-diagnostic sampling branches are unchanged (`looped_eval/pipeline.py:261-286`), so ordinary pixels and metric values are unaffected. Diagnostics version 3 correctly refuses version-2 diagnostic units, while the `annotations_sha256=None` default preserves resume compatibility for existing non-diagnostic units (`eval_looped.py:69-75,87-91,120`). Manifestless and version-1 resume behavior is unchanged. `loop_grad_passes` is correctly accepted as training-only (`looped_eval/pipeline.py:107-110`).

### New issues

None.

G2D-R2-VERDICT-K4W7: FINDINGS
tokens used
107,253
Reviewed fix commit `4a68425ce2bbce4b057407750a7ab8a2383c691b` in isolation. The commit-isolated suites pass: 72 tests total.

### DG-01 — PARTIAL

Checkpoint identity is now collected across seeds and datasets and same-tag identities are compared (`looped_eval/analyze.py:55-58,119-122,181-182`). Fully manifested same-tag transitions, mixed hashes across seeds/datasets, control-side mixtures, and pooled SA-Text mixtures are rejected.

What remains: `check_identities()` returns immediately when either identity set contains `None` and `--allow_unverified_identity` is enabled (`looped_eval/analyze.py:155-167`). This bypasses both the one-identity-per-side test and same-tag equality test.

I confirmed these cases return `False` rather than raising:

- Same tag: side A `{None, checkpoint_A}`, side B `{checkpoint_B}`.
- One side `{None, checkpoint_A, checkpoint_C}`, other side `{checkpoint_B}`.
- A control side containing `{None, control_A, control_B}`.
- The same mixtures accumulated across pooled SA-Text levels.

Results are marked `identity_verified: false` and the table warns accordingly (`looped_eval/analyze.py:189-190,202-203,232-236`), but known conflicting identities are still averaged. Without the override, legacy units are correctly refused. Mixed manifest versions that both contain the two hashes are handled correctly.

What remains to fix: remove `None`, reject more than one known identity per side, and reject unequal known identities for same-tag comparisons before allowing the remaining unverifiable portion.

### DG-02 — RESOLVED

The parser is dataset-aware, anchored, and rejects unknown forms (`looped_eval/analyze.py:38-52`); clustering uses it directly (`looped_eval/analyze.py:183-184`).

Independent scan of every actual stem:

- SA-Text lv1: 1,000 stems, 986 sources; 972×1 crop and 14×2 crops; zero failures.
- SA-Text lv2: identical counts; zero failures.
- SA-Text lv3: identical counts; zero failures.
- Real-Text: 847 stems, 235 sources, maximum 27 crops; zero failures.
- RealSR: 100 stems and 100 sources; zero failures.
- ScreenSR: 130 stems and 130 assumed-independent sources; zero failures.

For Real-Text, the full camera/photo identifier remains in group 1, while only the terminal `HR` or `x4[_tile]` and crop suffix are removed. Thus tiles such as `DSC_1023_x4_12_crop_0` and `DSC_1023_x4_42_crop_0` group together, while different camera/ID prefixes remain separate. I found no actual stem indicating a split or collision between distinct photographs.

### DG-03 — RESOLVED

The CLI rejects `--diagnostics` whenever any requested sampling-step count differs from one (`eval_looped.py:203-206`). The record builder independently requires exactly one `z_hat` step (`eval_looped.py:142`). Consequently replay, rho, latent, and pixel diagnostics cannot be recorded through the evaluator for the invalid multi-step case.

### DG-04 — RESOLVED

Annotated datasets now record latent `all`, `text`, and `nontext` statistics (`looped_eval/mech.py:133-155`). The coverage-weighted implementation multiplies both target and estimates by `sqrt(weight)` in float64 (`looped_eval/mech.py:104-109`), giving exactly:

- weighted squared error,
- weighted squared update,
- weighted error/update dot product,
- and therefore the correct weighted `r`, `a`, and `G`.

Geometry is correct:

- All real HQ files are 512×512.
- Polygon points are passed as `(x,y)` and stored as array `[row=y, column=x]` (`looped_eval/text_regions.py:49-57`).
- Pooling to the 64×64 latent grid uses 8×8 pixel blocks (`looped_eval/text_regions.py:60-65`; `eval_looped.py:144-148`).
- Coverage is shaped `(B,1,H,W)`, aligning rows and columns with `(B,C,H,W)` latents (`looped_eval/mech.py:140-148`).
- Pixel regions use the same weighting function with the binary polygon mask (`looped_eval/mech.py:158-164`).

### DG-05 — RESOLVED

Diagnostic manifests for annotated datasets include the annotation file’s SHA-256 (`eval_looped.py:78-95`). It is a compared key (`eval_looped.py:66-70,120-124`), so changed annotations invalidate an existing unit. Unannotated and non-diagnostic units use `None`.

### DG-06 — RESOLVED

Replay now requires exactly `n_loops` replayed and returned hidden/output entries, compares every index, verifies the sampled output against both final lists, and requires exactly `n_loops - 1` feedback terms (`looped_eval/pipeline.py:301-314`). Empty or truncated lists no longer pass vacuously.

### DG-07 — RESOLVED

Zero error is checked before zero update (`looped_eval/mech.py:91-98`). An exact estimate, including an empty weighted region, produces `None`; a non-exact estimate with no update produces zero gain.

### Regressions

None.

The non-diagnostic sampling branches are unchanged (`looped_eval/pipeline.py:261-286`), so ordinary pixels and metric values are unaffected. Diagnostics version 3 correctly refuses version-2 diagnostic units, while the `annotations_sha256=None` default preserves resume compatibility for existing non-diagnostic units (`eval_looped.py:69-75,87-91,120`). Manifestless and version-1 resume behavior is unchanged. `loop_grad_passes` is correctly accepted as training-only (`looped_eval/pipeline.py:107-110`).

### New issues

None.

G2D-R2-VERDICT-K4W7: FINDINGS
f3dab74 analyze: known checkpoint identities must agree even with the unverified override
 looped_eval/analyze.py  | 17 +++++++++++------
 tests/test_eval_mech.py | 25 +++++++++++++++++++++++++
 2 files changed, 36 insertions(+), 6 deletions(-)
commit f3dab74a7b672f7276ec18681d85c47dd8c1729e
Author:     paulcho98 <paul.hyunbin@gmail.com>
AuthorDate: Sat Dec 12 13:44:44 2026 +0900
Commit:     paulcho98 <paul.hyunbin@gmail.com>
CommitDate: Sat Dec 12 13:44:44 2026 +0900

    analyze: known checkpoint identities must agree even with the unverified override
    
    --allow_unverified_identity now only admits units that carry no identity.
    More than one known identity on a side, or different known identities for
    the two pass counts of one tag, is refused in every case (review DG-01,
    round 2).
    
    Not yet reviewed.

diff --git a/looped_eval/analyze.py b/looped_eval/analyze.py
index 8eb71e9..c9176f3 100644
--- a/looped_eval/analyze.py
+++ b/looped_eval/analyze.py
@@ -56,190 +56,195 @@ def identity(summary):
     """(weights_sha256, args_json_sha256) of a unit, or None without a manifest."""
     m = summary.get('manifest')
     return (m['weights_sha256'], m['args_json_sha256']) if m else None
 
 
 def unit_name(seed, n_steps, n_loops, cf, limit=None):  # same as eval_looped.unit_name
     return f'seed{seed}_steps{n_steps}_loops{n_loops}_{cf}' + (f'_first{limit}' if limit else '')
 
 
 def load_unit(root, tag, dataset, seed, n_steps, n_loops, cf, limit):
     """(summary, rows) or None if the unit is not finished."""
     base = os.path.join(root, tag, dataset, unit_name(seed, n_steps, n_loops, cf, limit))
     if not os.path.isfile(base + '.summary.json'):
         return None
     with open(base + '.summary.json') as f:
         summary = json.load(f)
     with open(base + '.jsonl') as f:
         rows = [json.loads(line) for line in f]
     return summary, rows
 
 
 def check_pair(ua, ub, what):
     (sa, ra), (sb, rb) = ua, ub
     bad = [k for k in PAIR_FIELDS if sa.get(k) != sb.get(k)]
     ma, mb = sa.get('manifest') or {}, sb.get('manifest') or {}
     if 'pairs_sha256' in ma and 'pairs_sha256' in mb and ma['pairs_sha256'] != mb['pairs_sha256']:
         bad.append('pairs_sha256')
     if [(r['index'], r['stem']) for r in ra] != [(r['index'], r['stem']) for r in rb]:
         bad.append('rows')
     if bad:
         raise PairingError(f'{what}: units disagree on {bad}')
 
 
 def paired_diffs(root, side_a, side_b, dataset, seeds, n_steps, cf, limit, metrics):
     """side = (tag, n_loops). Returns (stems, {metric: (n_images,) seed-averaged d_i}, seeds_used,
     identities of side A, identities of side B) or None if either side has no finished unit for any
     seed. Raises PairingError on disagreement."""
     units = {}
     for s in seeds:
         ua = load_unit(root, side_a[0], dataset, s, n_steps, side_a[1], cf, limit)
         ub = load_unit(root, side_b[0], dataset, s, n_steps, side_b[1], cf, limit)
         units[s] = (ua, ub)
     have = [s for s, (ua, ub) in units.items() if ua is not None and ub is not None]
     if not have:
         return None
     if len(have) != len(seeds):
         missing = [s for s in seeds if s not in have]
         raise PairingError(f'{dataset} {side_a} vs {side_b}: seeds {missing} missing on one side')
     stems = None
     d = {}
     for s in seeds:
         ua, ub = units[s]
         check_pair(ua, ub, f'{dataset} seed {s} {side_a} vs {side_b}')
         st = [r['stem'] for r in ua[1]]
         if stems is None:
             stems = st
         elif st != stems:
             raise PairingError(f'{dataset}: image lists differ between seeds')
         for m in metrics:
             if all(m in r for r in ua[1]) and all(m in r for r in ub[1]):
                 sign = -1.0 if m in LOWER_IS_BETTER else 1.0
                 diff = sign * (np.array([r[m] for r in ub[1]]) - np.array([r[m] for r in ua[1]]))
                 d.setdefault(m, []).append(diff)
     ids_a = {identity(units[s][0][0]) for s in seeds}
     ids_b = {identity(units[s][1][0]) for s in seeds}
     # average over the seeds where the metric exists (NIQE/MANIQA: first seed only)
     return stems, {m: np.mean(v, axis=0) for m, v in d.items()}, {m: len(v) for m, v in d.items()}, ids_a, ids_b
 
 
 def cluster_bootstrap(values, clusters, n_boot=10000, seed=0, alpha=0.05):
     """Mean of `values` and its percentile interval from resampling whole clusters with replacement."""
     values = np.asarray(values, dtype=np.float64)
     labels, inv = np.unique(np.asarray(clusters), return_inverse=True)
     K = len(labels)
     sums = np.bincount(inv, weights=values, minlength=K)
     counts = np.bincount(inv, minlength=K).astype(np.float64)
     rng = np.random.default_rng(seed)
     est = np.empty(n_boot)
     for b0 in range(0, n_boot, 1000):
         nb = min(1000, n_boot - b0)
         draw = rng.integers(0, K, size=(nb, K))
         w = np.stack([np.bincount(row, minlength=K) for row in draw]).astype(np.float64)
         est[b0:b0 + nb] = (w @ sums) / (w @ counts)
     lo, hi = np.percentile(est, [100 * alpha / 2, 100 * (1 - alpha / 2)])
     return {'mean': float(values.mean()), 'lo': float(lo), 'hi': float(hi), 'n_units': int(len(values)),
             'n_clusters': int(K)}
 
 
 def comparisons(tag, control, transitions, control_loops):
     out = []
     for tr in transitions:
         a, b = (int(x) for x in tr.split('-'))
         out.append((f'{tag}: {a}->{b} passes', (tag, a), (tag, b)))
     if control:
         for k in control_loops:
             out.append((f'{tag}@{k} vs {control}@1', (control, 1), (tag, k)))
     return out
 
 
 def check_identities(name, side_a, side_b, ids_a, ids_b, allow_unverified):
-    """One identity per side; equal identities for a same-tag transition. Returns identity_verified."""
+    """One identity per side; equal identities for a same-tag transition. Returns identity_verified.
+
+    The identities that ARE known must be consistent in every case, with or without the override:
+    --allow_unverified_identity only admits units that carry no identity (None); it never lets two
+    known, different checkpoints be averaged or compared as one."""
+    known_a, known_b = ids_a - {None}, ids_b - {None}
+    if len(known_a) > 1 or len(known_b) > 1:
+        raise PairingError(f'{name}: a side mixes checkpoints across seeds/datasets '
+                           f'({len(known_a)} and {len(known_b)} known identities)')
+    if side_a[0] == side_b[0] and known_a and known_b and known_a != known_b:
+        raise PairingError(f'{name}: the two pass counts of tag {side_a[0]} come from different checkpoints')
     if None in ids_a or None in ids_b:
         if not allow_unverified:
             raise PairingError(f'{name}: units without a manifest (no checkpoint identity); '
                                f'pass --allow_unverified_identity to compare them anyway')
         return False
-    if len(ids_a) != 1 or len(ids_b) != 1:
-        raise PairingError(f'{name}: a side mixes checkpoints across seeds/datasets '
-                           f'({len(ids_a)} and {len(ids_b)} identities)')
-    if side_a[0] == side_b[0] and ids_a != ids_b:
-        raise PairingError(f'{name}: the two pass counts of tag {side_a[0]} come from different checkpoints')
     return True
 
 
 def analyze(a):
     results = []
     for name, side_a, side_b in comparisons(a.tag, a.control, a.transitions, a.control_loops):
         pooled = {}  # satext_all: metric -> (values, clusters)
         got_all = {}
         for ds in a.datasets:
             got = paired_diffs(a.root, side_a, side_b, ds, a.seeds, a.n_steps, a.color_fix, a.limit, a.metrics)
             if got is not None:
                 got_all[ds] = got
         if not got_all:
             continue
         verified = check_identities(name, side_a, side_b, set().union(*(g[3] for g in got_all.values())),
                                     set().union(*(g[4] for g in got_all.values())), a.allow_unverified_identity)
         for ds, (stems, d, nseeds, _, _) in got_all.items():
             clusters = [source_of(s, ds) for s in stems]
             for m in a.metrics:
                 if m not in d:
                     continue
                 r = cluster_bootstrap(d[m], clusters, a.n_boot, a.boot_seed)
                 results.append({'comparison': name, 'dataset': ds, 'metric': m, 'n_seeds': nseeds[m],
                                 'identity_verified': verified, **r})
                 if ds.startswith('satext_'):
                     v, c = pooled.setdefault(m, ([], []))
                     v.extend(d[m])
                     c.extend(clusters)
         levels = [ds for ds in a.datasets if ds.startswith('satext_')]
         if len(levels) > 1:
             for m, (v, c) in pooled.items():
                 n_levels = sum(1 for r in results if r['comparison'] == name and r['metric'] == m
                                and r['dataset'] in levels)
                 if n_levels == len(levels):
                     r = cluster_bootstrap(v, c, a.n_boot, a.boot_seed)
                     results.append({'comparison': name, 'dataset': 'satext_all', 'metric': m,
                                     'n_seeds': None, 'identity_verified': verified, **r})
     return results
 
 
 def parse(argv=None):
     p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
     p.add_argument('--root', default='/mnt/sdf/hyunbin/LoopedVOSR/eval')
     p.add_argument('--tag', required=True, help='looped checkpoint tag')
     p.add_argument('--control', default=None, help='control checkpoint tag (compared at 1 pass)')
     p.add_argument('--control_loops', nargs='+', type=int, default=[1, 2, 4, 8, 16],
                    help='pass counts of --tag compared with the control at 1 pass')
     p.add_argument('--datasets', nargs='+', default=['satext_lv1', 'satext_lv2', 'satext_lv3', 'realtext'])
     p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
     p.add_argument('--n_steps', type=int, default=1)
     p.add_argument('--color_fix', default='adain')
     p.add_argument('--limit', type=int, default=None)
     p.add_argument('--metrics', nargs='+', default=DEFAULT_METRICS)
     p.add_argument('--transitions', nargs='+', default=DEFAULT_TRANSITIONS)
     p.add_argument('--n_boot', type=int, default=10000)
     p.add_argument('--boot_seed', type=int, default=0)
     p.add_argument('--out', default=None, help='JSON output path')
     p.add_argument('--allow_unverified_identity', action='store_true',
                    help='compare units without manifests (no checkpoint identity); marked in the output')
     return p.parse_args(argv)
 
 
 def main(argv=None):
     a = parse(argv)
     results = analyze(a)
     print(f'{"comparison":40s} {"dataset":11s} {"metric":7s} {"mean":>9s} {"95% CI":>21s} {"imgs":>5s} {"srcs":>5s}')
     for r in results:
         print(f'{r["comparison"]:40s} {r["dataset"]:11s} {r["metric"]:7s} {r["mean"]:+9.4f} '
               f'[{r["lo"]:+9.4f}, {r["hi"]:+9.4f}] {r["n_units"]:5d} {r["n_clusters"]:5d}'
               + ('' if r['identity_verified'] else '  IDENTITY NOT VERIFIED'))
     if a.out:
         with open(a.out, 'w') as f:
             json.dump({'args': vars(a), 'oriented': 'higher is better (lpips, dists, niqe negated)',
                        'results': results}, f, indent=1, allow_nan=False)
     return results
 
 
 if __name__ == '__main__':
     main()
diff --git a/tests/test_eval_mech.py b/tests/test_eval_mech.py
index 2d5c11d..5734cb9 100644
--- a/tests/test_eval_mech.py
+++ b/tests/test_eval_mech.py
@@ -379,117 +379,142 @@ def test_source_clusters_on_real_stems():
 def _write_unit(root, tag, ds, seed, loops, rows, cf='adain', limit=None, steps=1, pairs_sha='p', weights='w',
                 manifest=True):
     d = root / tag / ds
     d.mkdir(parents=True, exist_ok=True)
     name = A.unit_name(seed, steps, loops, cf, limit)
     (d / f'{name}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
     summ = {'dataset': ds, 'seed': seed, 'n_steps': steps, 'color_fix': cf, 'limit': limit, 'n_images': len(rows)}
     if manifest:
         summ['manifest'] = {'pairs_sha256': pairs_sha, 'weights_sha256': weights, 'args_json_sha256': 'j'}
     (d / f'{name}.summary.json').write_text(json.dumps(summ))
 
 
 def _rows(stems, psnr, lpips):
     return [{'index': i, 'stem': s, 'psnr_y': p, 'lpips': l} for i, (s, p, l) in enumerate(zip(stems, psnr, lpips))]
 
 
 def test_analyze_paired_gains(tmp_path):
     stems = ['sa_1_crop_0', 'sa_1_crop_1', 'sa_2_crop_0']
     for ds in ('satext_lv1', 'satext_lv2'):
         for seed in (0, 1):
             _write_unit(tmp_path, 'L', ds, seed, 1, _rows(stems, [20, 20, 20], [0.3, 0.3, 0.3]))
             # 2 passes: +1 dB on seed 0, +3 dB on seed 1 (mean +2); LPIPS lower by 0.1 (better)
             _write_unit(tmp_path, 'L', ds, seed, 2, _rows(stems, [21 + 2 * seed] * 3, [0.2] * 3))
             _write_unit(tmp_path, 'C', ds, seed, 1, _rows(stems, [19, 19, 19], [0.3, 0.3, 0.3]), weights='c')
     res = A.main(['--root', str(tmp_path), '--tag', 'L', '--control', 'C', '--control_loops', '2',
                   '--datasets', 'satext_lv1', 'satext_lv2', '--seeds', '0', '1', '--transitions', '1-2', '1-4',
                   '--metrics', 'psnr_y', 'lpips', '--n_boot', '200', '--out', str(tmp_path / 'g.json')])
     get = {(r['comparison'], r['dataset'], r['metric']): r for r in res}
     r = get[('L: 1->2 passes', 'satext_lv1', 'psnr_y')]
     assert r['mean'] == pytest.approx(2.0) and r['n_units'] == 3 and r['n_clusters'] == 2 and r['n_seeds'] == 2
     assert r['identity_verified'] is True
     assert get[('L: 1->2 passes', 'satext_lv1', 'lpips')]['mean'] == pytest.approx(0.1)  # oriented
     pooled = get[('L: 1->2 passes', 'satext_all', 'psnr_y')]
     assert pooled['n_units'] == 6 and pooled['n_clusters'] == 2  # levels share source images
     assert get[('L@2 vs C@1', 'satext_lv2', 'psnr_y')]['mean'] == pytest.approx(3.0)
     assert not any(k[0] == 'L: 1->4 passes' for k in get)  # no 4-pass units: skipped
     assert json.loads((tmp_path / 'g.json').read_text())['results']
 
 
 RT = ['Canon_001_HR_crop_0', 'DSC_0001_x4_3_crop_0']
 
 
 @pytest.mark.parametrize('break_how', ['color_fix', 'rows', 'pairs', 'seed'])
 def test_analyze_refuses_mismatched_units(tmp_path, break_how):
     _write_unit(tmp_path, 'L', 'realtext', 0, 1, _rows(RT, [1, 1], [0, 0]))
     _write_unit(tmp_path, 'L', 'realtext', 1, 1, _rows(RT, [1, 1], [0, 0]))
     _write_unit(tmp_path, 'L', 'realtext', 0, 2, _rows(RT, [2, 2], [0, 0]))
     if break_how != 'seed':
         _write_unit(tmp_path, 'L', 'realtext', 1, 2, _rows(RT, [2, 2], [0, 0]))
     s = json.loads((tmp_path / 'L' / 'realtext' / 'seed0_steps1_loops2_adain.summary.json').read_text())
     if break_how == 'color_fix':
         s['color_fix'] = 'wavelet'
     elif break_how == 'pairs':
         s['manifest']['pairs_sha256'] = 'other'
     (tmp_path / 'L' / 'realtext' / 'seed0_steps1_loops2_adain.summary.json').write_text(json.dumps(s))
     if break_how == 'rows':
         (tmp_path / 'L' / 'realtext' / 'seed0_steps1_loops2_adain.jsonl').write_text(
             ''.join(json.dumps(r) + '\n' for r in _rows(RT[::-1], [2, 2], [0, 0])))
     with pytest.raises(A.PairingError):
         A.main(['--root', str(tmp_path), '--tag', 'L', '--datasets', 'realtext', '--seeds', '0', '1',
                 '--transitions', '1-2', '--metrics', 'psnr_y', '--n_boot', '50'])
 
 
 def _identity_case(tmp_path, w_a1, w_b1, manifest=True, ds2_weights=None):
     """Tag L at 1 and 2 passes on realtext and satext_lv1, seeds 0 and 1, with chosen weight hashes."""
     st = {'realtext': RT, 'satext_lv1': ['sa_1_crop_0', 'sa_2_crop_0']}
     for ds, stems in st.items():
         for seed in (0, 1):
             wa = w_a1 if not (ds2_weights and ds == 'satext_lv1') else ds2_weights
             _write_unit(tmp_path, 'L', ds, seed, 1, _rows(stems, [1, 1], [0, 0]), weights=wa, manifest=manifest)
             wb = w_b1
             _write_unit(tmp_path, 'L', ds, seed, 2, _rows(stems, [2, 2], [0, 0]), weights=wb, manifest=manifest)
     return ['--root', str(tmp_path), '--tag', 'L', '--datasets', 'realtext', 'satext_lv1', '--seeds', '0', '1',
             '--transitions', '1-2', '--metrics', 'psnr_y', '--n_boot', '50']
 
 
 def test_analyze_checkpoint_identity(tmp_path):
     # same tag, pass counts from different checkpoints (e.g. step 1000 vs step 2000)
     with pytest.raises(A.PairingError, match='different checkpoints'):
         A.main(_identity_case(tmp_path / 'a', 'w1000', 'w2000'))
     # one side mixes checkpoints across datasets
     with pytest.raises(A.PairingError, match='mixes checkpoints'):
         A.main(_identity_case(tmp_path / 'b', 'w', 'w', ds2_weights='other'))
     # one side mixes checkpoints across seeds
     argv = _identity_case(tmp_path / 'c', 'w', 'w')
     f = tmp_path / 'c' / 'L' / 'realtext' / 'seed1_steps1_loops2_adain.summary.json'
     s = json.loads(f.read_text())
     s['manifest']['weights_sha256'] = 'other'
     f.write_text(json.dumps(s))
     with pytest.raises(A.PairingError, match='mixes checkpoints'):
         A.main(argv)
     # no manifests: refused, or compared with the override and marked
     argv = _identity_case(tmp_path / 'd', 'w', 'w', manifest=False)
     with pytest.raises(A.PairingError, match='no checkpoint identity'):
         A.main(argv)
     res = A.main(argv + ['--allow_unverified_identity'])
     assert res and all(r['identity_verified'] is False for r in res)
     assert all(r['identity_verified'] for r in A.main(_identity_case(tmp_path / 'e', 'w', 'w')))
 
 
+def test_override_never_admits_known_conflicting_identities():
+    """--allow_unverified_identity admits units WITHOUT an identity only; identities that are known
+    must still be consistent (review DG-01, round 2)."""
+    a, b, c = ('wa', 'ja'), ('wb', 'jb'), ('wc', 'jc')
+    same, ctrl = (('T', 1), ('T', 2)), (('T', 4), ('C', 1))
+    for allow in (False, True):
+        # same tag: one pass count partly unidentified, the known parts differ
+        with pytest.raises(A.PairingError, match='different checkpoints'):
+            A.check_identities('x', *same, {None, a}, {b}, allow)
+        # a side with two known identities plus an unidentified unit
+        with pytest.raises(A.PairingError, match='mixes checkpoints'):
+            A.check_identities('x', *same, {None, a, c}, {b}, allow)
+        # the control side mixes two known checkpoints
+        with pytest.raises(A.PairingError, match='mixes checkpoints'):
+            A.check_identities('x', *ctrl, {a}, {None, b, c}, allow)
+        # fully known and consistent
+        assert A.check_identities('x', *same, {a}, {a}, allow) is True
+        assert A.check_identities('x', *ctrl, {a}, {b}, allow) is True   # different tags may differ
+    # consistent known identities with unidentified units: refused without the override, unverified with it
+    for ids_a, ids_b in [({None, a}, {a}), ({None}, {a}), ({None}, {None}), ({a}, {None, a})]:
+        with pytest.raises(A.PairingError, match='no checkpoint identity'):
+            A.check_identities('x', *same, ids_a, ids_b, False)
+        assert A.check_identities('x', *same, ids_a, ids_b, True) is False
+
+
 def test_unit_name_matches_eval_looped():
     import eval_looped as E
     assert A.unit_name(1, 2, 4, 'adain', 50) == E.unit_name(1, 2, 4, 'adain', 50)
     assert A.unit_name(0, 1, 1, 'adain') == E.unit_name(0, 1, 1, 'adain')
 
 
 def test_training_only_loop_keys_accepted():
     a = _args(loop=True, loop_feedback='hq', loop_min_depth=2, loop_max_depth=4, train_feedback_only=True)
     m = P.build_model(a, _model('hq').state_dict())
     assert m.loop_kwargs == {'loop_fuse': True, 'loop_feedback': 'hq'}
 
 
 @pytest.mark.parametrize('grad_passes', [1, 'all'])
 def test_loop_grad_passes_is_training_only(grad_passes):
     a = _args(loop=True, loop_feedback='hidden', loop_grad_passes=grad_passes)
     m = P.build_model(a, _model('hidden').state_dict())
     assert m.loop_kwargs == {'loop_fuse': True, 'loop_feedback': 'hidden'}

codex
The patch’s control flow matches the intended ordering at first inspection. I’m now checking the less obvious aggregation boundaries—especially whether `got_all` unions identities before dataset-level and pooled outputs, and whether older manifest shapes can bypass identity comparison or merely fail closed.
exec
/bin/bash -lc 'git show f3dab74:looped_eval/analyze.py | nl -ba && git show f3dab74''^:looped_eval/analyze.py | nl -ba | sed -n '"'135,215p' && git show f3dab74:tests/test_eval_mech.py | nl -ba | sed -n '430,555p' && git log --oneline --all -- looped_eval/analyze.py eval_looped.py" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	"""Paired gains between finished evaluation units, with a cluster bootstrap over source images.
     2	
     3	For a metric Q oriented so that higher is better (LPIPS, DISTS, NIQE are negated), image i and seed s:
     4	  d_{i,s} = Q(B) - Q(A)
     5	where (A, B) is either a pass-count transition on the same checkpoint (default 1->2, 2->4, 4->8,
     6	8->16, 1->4) or "looped checkpoint at K passes" versus "control checkpoint at 1 pass". The same
     7	image and seed means the same input and noise. d_i = mean over seeds; the estimate is the mean of
     8	d_i over images; its 95% interval is a percentile bootstrap that resamples SOURCE images (clusters,
     9	see source_of: SA-Text 986 sources, Real-Text 235 source photos, RealSR 100, ScreenSR 130).
    10	'satext_all' pools the SA-Text levels given: its units are (level, image) and a resampled source
    11	brings all its crops at all levels. Units are paired only if dataset, seed, steps, colour fix, limit,
    12	image count, pair-list hash (when both have manifests) and the (index, stem) row lists agree.
    13	Checkpoint identity: every side of a comparison must have ONE (weights_sha256, args_json_sha256)
    14	across all its seeds and datasets, and the two pass counts of a same-checkpoint transition must have
    15	the same identity. Units without a manifest carry no identity and are refused unless
    16	--allow_unverified_identity is given; results then say identity_verified: false.
    17	
    18	  python -m looped_eval.analyze --root /mnt/sdf/hyunbin/LoopedVOSR/eval --tag A_loop_step5000_ema \
    19	      --control A_c1_step5000_ema --datasets satext_lv1 satext_lv2 satext_lv3 realtext --out gains.json
    20	"""
    21	import argparse
    22	import json
    23	import os
    24	import re
    25	
    26	import numpy as np
    27	
    28	LOWER_IS_BETTER = {'lpips', 'dists', 'niqe'}
    29	DEFAULT_METRICS = ['psnr_y', 'ssim_y', 'lpips', 'dists', 'musiq', 'niqe', 'maniqa']
    30	DEFAULT_TRANSITIONS = ['1-2', '2-4', '4-8', '8-16', '1-4']
    31	PAIR_FIELDS = ('dataset', 'seed', 'n_steps', 'color_fix', 'limit', 'n_images')
    32	
    33	
    34	class PairingError(ValueError):
    35	    pass
    36	
    37	
    38	# Source image of a crop, by dataset. A stem matching no known form is an error.
    39	SOURCE_PATTERNS = {
    40	    'satext': re.compile(r'^(sa_\d+)_crop_\d+$'),                          # sa_<id>_crop_<n>
    41	    'realtext': re.compile(r'^(.+?)_(?:x4(?:_\d+)?|HR)_crop_\d+$'),         # <cam>_<id>_{x4[_<tile>]|HR}_crop_<n>
    42	    'realsr': re.compile(r'^((?:Canon|Nikon)_\d+)_LR4$'),                    # one crop per photo
    43	    'screensr': re.compile(r'^(\d{3})$'),                                    # one image per pair
    44	}
    45	
    46	
    47	def source_of(stem, dataset):
    48	    family = 'satext' if dataset.startswith('satext') else dataset
    49	    m = SOURCE_PATTERNS[family].match(stem)
    50	    if m is None:
    51	        raise ValueError(f'{dataset}: stem {stem!r} matches no known source form')
    52	    return m.group(1)
    53	
    54	
    55	def identity(summary):
    56	    """(weights_sha256, args_json_sha256) of a unit, or None without a manifest."""
    57	    m = summary.get('manifest')
    58	    return (m['weights_sha256'], m['args_json_sha256']) if m else None
    59	
    60	
    61	def unit_name(seed, n_steps, n_loops, cf, limit=None):  # same as eval_looped.unit_name
    62	    return f'seed{seed}_steps{n_steps}_loops{n_loops}_{cf}' + (f'_first{limit}' if limit else '')
    63	
    64	
    65	def load_unit(root, tag, dataset, seed, n_steps, n_loops, cf, limit):
    66	    """(summary, rows) or None if the unit is not finished."""
    67	    base = os.path.join(root, tag, dataset, unit_name(seed, n_steps, n_loops, cf, limit))
    68	    if not os.path.isfile(base + '.summary.json'):
    69	        return None
    70	    with open(base + '.summary.json') as f:
    71	        summary = json.load(f)
    72	    with open(base + '.jsonl') as f:
    73	        rows = [json.loads(line) for line in f]
    74	    return summary, rows
    75	
    76	
    77	def check_pair(ua, ub, what):
    78	    (sa, ra), (sb, rb) = ua, ub
    79	    bad = [k for k in PAIR_FIELDS if sa.get(k) != sb.get(k)]
    80	    ma, mb = sa.get('manifest') or {}, sb.get('manifest') or {}
    81	    if 'pairs_sha256' in ma and 'pairs_sha256' in mb and ma['pairs_sha256'] != mb['pairs_sha256']:
    82	        bad.append('pairs_sha256')
    83	    if [(r['index'], r['stem']) for r in ra] != [(r['index'], r['stem']) for r in rb]:
    84	        bad.append('rows')
    85	    if bad:
    86	        raise PairingError(f'{what}: units disagree on {bad}')
    87	
    88	
    89	def paired_diffs(root, side_a, side_b, dataset, seeds, n_steps, cf, limit, metrics):
    90	    """side = (tag, n_loops). Returns (stems, {metric: (n_images,) seed-averaged d_i}, seeds_used,
    91	    identities of side A, identities of side B) or None if either side has no finished unit for any
    92	    seed. Raises PairingError on disagreement."""
    93	    units = {}
    94	    for s in seeds:
    95	        ua = load_unit(root, side_a[0], dataset, s, n_steps, side_a[1], cf, limit)
    96	        ub = load_unit(root, side_b[0], dataset, s, n_steps, side_b[1], cf, limit)
    97	        units[s] = (ua, ub)
    98	    have = [s for s, (ua, ub) in units.items() if ua is not None and ub is not None]
    99	    if not have:
   100	        return None
   101	    if len(have) != len(seeds):
   102	        missing = [s for s in seeds if s not in have]
   103	        raise PairingError(f'{dataset} {side_a} vs {side_b}: seeds {missing} missing on one side')
   104	    stems = None
   105	    d = {}
   106	    for s in seeds:
   107	        ua, ub = units[s]
   108	        check_pair(ua, ub, f'{dataset} seed {s} {side_a} vs {side_b}')
   109	        st = [r['stem'] for r in ua[1]]
   110	        if stems is None:
   111	            stems = st
   112	        elif st != stems:
   113	            raise PairingError(f'{dataset}: image lists differ between seeds')
   114	        for m in metrics:
   115	            if all(m in r for r in ua[1]) and all(m in r for r in ub[1]):
   116	                sign = -1.0 if m in LOWER_IS_BETTER else 1.0
   117	                diff = sign * (np.array([r[m] for r in ub[1]]) - np.array([r[m] for r in ua[1]]))
   118	                d.setdefault(m, []).append(diff)
   119	    ids_a = {identity(units[s][0][0]) for s in seeds}
   120	    ids_b = {identity(units[s][1][0]) for s in seeds}
   121	    # average over the seeds where the metric exists (NIQE/MANIQA: first seed only)
   122	    return stems, {m: np.mean(v, axis=0) for m, v in d.items()}, {m: len(v) for m, v in d.items()}, ids_a, ids_b
   123	
   124	
   125	def cluster_bootstrap(values, clusters, n_boot=10000, seed=0, alpha=0.05):
   126	    """Mean of `values` and its percentile interval from resampling whole clusters with replacement."""
   127	    values = np.asarray(values, dtype=np.float64)
   128	    labels, inv = np.unique(np.asarray(clusters), return_inverse=True)
   129	    K = len(labels)
   130	    sums = np.bincount(inv, weights=values, minlength=K)
   131	    counts = np.bincount(inv, minlength=K).astype(np.float64)
   132	    rng = np.random.default_rng(seed)
   133	    est = np.empty(n_boot)
   134	    for b0 in range(0, n_boot, 1000):
   135	        nb = min(1000, n_boot - b0)
   136	        draw = rng.integers(0, K, size=(nb, K))
   137	        w = np.stack([np.bincount(row, minlength=K) for row in draw]).astype(np.float64)
   138	        est[b0:b0 + nb] = (w @ sums) / (w @ counts)
   139	    lo, hi = np.percentile(est, [100 * alpha / 2, 100 * (1 - alpha / 2)])
   140	    return {'mean': float(values.mean()), 'lo': float(lo), 'hi': float(hi), 'n_units': int(len(values)),
   141	            'n_clusters': int(K)}
   142	
   143	
   144	def comparisons(tag, control, transitions, control_loops):
   145	    out = []
   146	    for tr in transitions:
   147	        a, b = (int(x) for x in tr.split('-'))
   148	        out.append((f'{tag}: {a}->{b} passes', (tag, a), (tag, b)))
   149	    if control:
   150	        for k in control_loops:
   151	            out.append((f'{tag}@{k} vs {control}@1', (control, 1), (tag, k)))
   152	    return out
   153	
   154	
   155	def check_identities(name, side_a, side_b, ids_a, ids_b, allow_unverified):
   156	    """One identity per side; equal identities for a same-tag transition. Returns identity_verified.
   157	
   158	    The identities that ARE known must be consistent in every case, with or without the override:
   159	    --allow_unverified_identity only admits units that carry no identity (None); it never lets two
   160	    known, different checkpoints be averaged or compared as one."""
   161	    known_a, known_b = ids_a - {None}, ids_b - {None}
   162	    if len(known_a) > 1 or len(known_b) > 1:
   163	        raise PairingError(f'{name}: a side mixes checkpoints across seeds/datasets '
   164	                           f'({len(known_a)} and {len(known_b)} known identities)')
   165	    if side_a[0] == side_b[0] and known_a and known_b and known_a != known_b:
   166	        raise PairingError(f'{name}: the two pass counts of tag {side_a[0]} come from different checkpoints')
   167	    if None in ids_a or None in ids_b:
   168	        if not allow_unverified:
   169	            raise PairingError(f'{name}: units without a manifest (no checkpoint identity); '
   170	                               f'pass --allow_unverified_identity to compare them anyway')
   171	        return False
   172	    return True
   173	
   174	
   175	def analyze(a):
   176	    results = []
   177	    for name, side_a, side_b in comparisons(a.tag, a.control, a.transitions, a.control_loops):
   178	        pooled = {}  # satext_all: metric -> (values, clusters)
   179	        got_all = {}
   180	        for ds in a.datasets:
   181	            got = paired_diffs(a.root, side_a, side_b, ds, a.seeds, a.n_steps, a.color_fix, a.limit, a.metrics)
   182	            if got is not None:
   183	                got_all[ds] = got
   184	        if not got_all:
   185	            continue
   186	        verified = check_identities(name, side_a, side_b, set().union(*(g[3] for g in got_all.values())),
   187	                                    set().union(*(g[4] for g in got_all.values())), a.allow_unverified_identity)
   188	        for ds, (stems, d, nseeds, _, _) in got_all.items():
   189	            clusters = [source_of(s, ds) for s in stems]
   190	            for m in a.metrics:
   191	                if m not in d:
   192	                    continue
   193	                r = cluster_bootstrap(d[m], clusters, a.n_boot, a.boot_seed)
   194	                results.append({'comparison': name, 'dataset': ds, 'metric': m, 'n_seeds': nseeds[m],
   195	                                'identity_verified': verified, **r})
   196	                if ds.startswith('satext_'):
   197	                    v, c = pooled.setdefault(m, ([], []))
   198	                    v.extend(d[m])
   199	                    c.extend(clusters)
   200	        levels = [ds for ds in a.datasets if ds.startswith('satext_')]
   201	        if len(levels) > 1:
   202	            for m, (v, c) in pooled.items():
   203	                n_levels = sum(1 for r in results if r['comparison'] == name and r['metric'] == m
   204	                               and r['dataset'] in levels)
   205	                if n_levels == len(levels):
   206	                    r = cluster_bootstrap(v, c, a.n_boot, a.boot_seed)
   207	                    results.append({'comparison': name, 'dataset': 'satext_all', 'metric': m,
   208	                                    'n_seeds': None, 'identity_verified': verified, **r})
   209	    return results
   210	
   211	
   212	def parse(argv=None):
   213	    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
   214	    p.add_argument('--root', default='/mnt/sdf/hyunbin/LoopedVOSR/eval')
   215	    p.add_argument('--tag', required=True, help='looped checkpoint tag')
   216	    p.add_argument('--control', default=None, help='control checkpoint tag (compared at 1 pass)')
   217	    p.add_argument('--control_loops', nargs='+', type=int, default=[1, 2, 4, 8, 16],
   218	                   help='pass counts of --tag compared with the control at 1 pass')
   219	    p.add_argument('--datasets', nargs='+', default=['satext_lv1', 'satext_lv2', 'satext_lv3', 'realtext'])
   220	    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
   221	    p.add_argument('--n_steps', type=int, default=1)
   222	    p.add_argument('--color_fix', default='adain')
   223	    p.add_argument('--limit', type=int, default=None)
   224	    p.add_argument('--metrics', nargs='+', default=DEFAULT_METRICS)
   225	    p.add_argument('--transitions', nargs='+', default=DEFAULT_TRANSITIONS)
   226	    p.add_argument('--n_boot', type=int, default=10000)
   227	    p.add_argument('--boot_seed', type=int, default=0)
   228	    p.add_argument('--out', default=None, help='JSON output path')
   229	    p.add_argument('--allow_unverified_identity', action='store_true',
   230	                   help='compare units without manifests (no checkpoint identity); marked in the output')
   231	    return p.parse_args(argv)
   232	
   233	
   234	def main(argv=None):
   235	    a = parse(argv)
   236	    results = analyze(a)
   237	    print(f'{"comparison":40s} {"dataset":11s} {"metric":7s} {"mean":>9s} {"95% CI":>21s} {"imgs":>5s} {"srcs":>5s}')
   238	    for r in results:
   239	        print(f'{r["comparison"]:40s} {r["dataset"]:11s} {r["metric"]:7s} {r["mean"]:+9.4f} '
   240	              f'[{r["lo"]:+9.4f}, {r["hi"]:+9.4f}] {r["n_units"]:5d} {r["n_clusters"]:5d}'
   241	              + ('' if r['identity_verified'] else '  IDENTITY NOT VERIFIED'))
   242	    if a.out:
   243	        with open(a.out, 'w') as f:
   244	            json.dump({'args': vars(a), 'oriented': 'higher is better (lpips, dists, niqe negated)',
   245	                       'results': results}, f, indent=1, allow_nan=False)
   246	    return results
   247	
   248	
   249	if __name__ == '__main__':
   250	    main()
   135	        nb = min(1000, n_boot - b0)
   136	        draw = rng.integers(0, K, size=(nb, K))
   137	        w = np.stack([np.bincount(row, minlength=K) for row in draw]).astype(np.float64)
   138	        est[b0:b0 + nb] = (w @ sums) / (w @ counts)
   139	    lo, hi = np.percentile(est, [100 * alpha / 2, 100 * (1 - alpha / 2)])
   140	    return {'mean': float(values.mean()), 'lo': float(lo), 'hi': float(hi), 'n_units': int(len(values)),
   141	            'n_clusters': int(K)}
   142	
   143	
   144	def comparisons(tag, control, transitions, control_loops):
   145	    out = []
   146	    for tr in transitions:
   147	        a, b = (int(x) for x in tr.split('-'))
   148	        out.append((f'{tag}: {a}->{b} passes', (tag, a), (tag, b)))
   149	    if control:
   150	        for k in control_loops:
   151	            out.append((f'{tag}@{k} vs {control}@1', (control, 1), (tag, k)))
   152	    return out
   153	
   154	
   155	def check_identities(name, side_a, side_b, ids_a, ids_b, allow_unverified):
   156	    """One identity per side; equal identities for a same-tag transition. Returns identity_verified."""
   157	    if None in ids_a or None in ids_b:
   158	        if not allow_unverified:
   159	            raise PairingError(f'{name}: units without a manifest (no checkpoint identity); '
   160	                               f'pass --allow_unverified_identity to compare them anyway')
   161	        return False
   162	    if len(ids_a) != 1 or len(ids_b) != 1:
   163	        raise PairingError(f'{name}: a side mixes checkpoints across seeds/datasets '
   164	                           f'({len(ids_a)} and {len(ids_b)} identities)')
   165	    if side_a[0] == side_b[0] and ids_a != ids_b:
   166	        raise PairingError(f'{name}: the two pass counts of tag {side_a[0]} come from different checkpoints')
   167	    return True
   168	
   169	
   170	def analyze(a):
   171	    results = []
   172	    for name, side_a, side_b in comparisons(a.tag, a.control, a.transitions, a.control_loops):
   173	        pooled = {}  # satext_all: metric -> (values, clusters)
   174	        got_all = {}
   175	        for ds in a.datasets:
   176	            got = paired_diffs(a.root, side_a, side_b, ds, a.seeds, a.n_steps, a.color_fix, a.limit, a.metrics)
   177	            if got is not None:
   178	                got_all[ds] = got
   179	        if not got_all:
   180	            continue
   181	        verified = check_identities(name, side_a, side_b, set().union(*(g[3] for g in got_all.values())),
   182	                                    set().union(*(g[4] for g in got_all.values())), a.allow_unverified_identity)
   183	        for ds, (stems, d, nseeds, _, _) in got_all.items():
   184	            clusters = [source_of(s, ds) for s in stems]
   185	            for m in a.metrics:
   186	                if m not in d:
   187	                    continue
   188	                r = cluster_bootstrap(d[m], clusters, a.n_boot, a.boot_seed)
   189	                results.append({'comparison': name, 'dataset': ds, 'metric': m, 'n_seeds': nseeds[m],
   190	                                'identity_verified': verified, **r})
   191	                if ds.startswith('satext_'):
   192	                    v, c = pooled.setdefault(m, ([], []))
   193	                    v.extend(d[m])
   194	                    c.extend(clusters)
   195	        levels = [ds for ds in a.datasets if ds.startswith('satext_')]
   196	        if len(levels) > 1:
   197	            for m, (v, c) in pooled.items():
   198	                n_levels = sum(1 for r in results if r['comparison'] == name and r['metric'] == m
   199	                               and r['dataset'] in levels)
   200	                if n_levels == len(levels):
   201	                    r = cluster_bootstrap(v, c, a.n_boot, a.boot_seed)
   202	                    results.append({'comparison': name, 'dataset': 'satext_all', 'metric': m,
   203	                                    'n_seeds': None, 'identity_verified': verified, **r})
   204	    return results
   205	
   206	
   207	def parse(argv=None):
   208	    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
   209	    p.add_argument('--root', default='/mnt/sdf/hyunbin/LoopedVOSR/eval')
   210	    p.add_argument('--tag', required=True, help='looped checkpoint tag')
   211	    p.add_argument('--control', default=None, help='control checkpoint tag (compared at 1 pass)')
   212	    p.add_argument('--control_loops', nargs='+', type=int, default=[1, 2, 4, 8, 16],
   213	                   help='pass counts of --tag compared with the control at 1 pass')
   214	    p.add_argument('--datasets', nargs='+', default=['satext_lv1', 'satext_lv2', 'satext_lv3', 'realtext'])
   215	    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
   430	        s['color_fix'] = 'wavelet'
   431	    elif break_how == 'pairs':
   432	        s['manifest']['pairs_sha256'] = 'other'
   433	    (tmp_path / 'L' / 'realtext' / 'seed0_steps1_loops2_adain.summary.json').write_text(json.dumps(s))
   434	    if break_how == 'rows':
   435	        (tmp_path / 'L' / 'realtext' / 'seed0_steps1_loops2_adain.jsonl').write_text(
   436	            ''.join(json.dumps(r) + '\n' for r in _rows(RT[::-1], [2, 2], [0, 0])))
   437	    with pytest.raises(A.PairingError):
   438	        A.main(['--root', str(tmp_path), '--tag', 'L', '--datasets', 'realtext', '--seeds', '0', '1',
   439	                '--transitions', '1-2', '--metrics', 'psnr_y', '--n_boot', '50'])
   440	
   441	
   442	def _identity_case(tmp_path, w_a1, w_b1, manifest=True, ds2_weights=None):
   443	    """Tag L at 1 and 2 passes on realtext and satext_lv1, seeds 0 and 1, with chosen weight hashes."""
   444	    st = {'realtext': RT, 'satext_lv1': ['sa_1_crop_0', 'sa_2_crop_0']}
   445	    for ds, stems in st.items():
   446	        for seed in (0, 1):
   447	            wa = w_a1 if not (ds2_weights and ds == 'satext_lv1') else ds2_weights
   448	            _write_unit(tmp_path, 'L', ds, seed, 1, _rows(stems, [1, 1], [0, 0]), weights=wa, manifest=manifest)
   449	            wb = w_b1
   450	            _write_unit(tmp_path, 'L', ds, seed, 2, _rows(stems, [2, 2], [0, 0]), weights=wb, manifest=manifest)
   451	    return ['--root', str(tmp_path), '--tag', 'L', '--datasets', 'realtext', 'satext_lv1', '--seeds', '0', '1',
   452	            '--transitions', '1-2', '--metrics', 'psnr_y', '--n_boot', '50']
   453	
   454	
   455	def test_analyze_checkpoint_identity(tmp_path):
   456	    # same tag, pass counts from different checkpoints (e.g. step 1000 vs step 2000)
   457	    with pytest.raises(A.PairingError, match='different checkpoints'):
   458	        A.main(_identity_case(tmp_path / 'a', 'w1000', 'w2000'))
   459	    # one side mixes checkpoints across datasets
   460	    with pytest.raises(A.PairingError, match='mixes checkpoints'):
   461	        A.main(_identity_case(tmp_path / 'b', 'w', 'w', ds2_weights='other'))
   462	    # one side mixes checkpoints across seeds
   463	    argv = _identity_case(tmp_path / 'c', 'w', 'w')
   464	    f = tmp_path / 'c' / 'L' / 'realtext' / 'seed1_steps1_loops2_adain.summary.json'
   465	    s = json.loads(f.read_text())
   466	    s['manifest']['weights_sha256'] = 'other'
   467	    f.write_text(json.dumps(s))
   468	    with pytest.raises(A.PairingError, match='mixes checkpoints'):
   469	        A.main(argv)
   470	    # no manifests: refused, or compared with the override and marked
   471	    argv = _identity_case(tmp_path / 'd', 'w', 'w', manifest=False)
   472	    with pytest.raises(A.PairingError, match='no checkpoint identity'):
   473	        A.main(argv)
   474	    res = A.main(argv + ['--allow_unverified_identity'])
   475	    assert res and all(r['identity_verified'] is False for r in res)
   476	    assert all(r['identity_verified'] for r in A.main(_identity_case(tmp_path / 'e', 'w', 'w')))
   477	
   478	
   479	def test_override_never_admits_known_conflicting_identities():
   480	    """--allow_unverified_identity admits units WITHOUT an identity only; identities that are known
   481	    must still be consistent (review DG-01, round 2)."""
   482	    a, b, c = ('wa', 'ja'), ('wb', 'jb'), ('wc', 'jc')
   483	    same, ctrl = (('T', 1), ('T', 2)), (('T', 4), ('C', 1))
   484	    for allow in (False, True):
   485	        # same tag: one pass count partly unidentified, the known parts differ
   486	        with pytest.raises(A.PairingError, match='different checkpoints'):
   487	            A.check_identities('x', *same, {None, a}, {b}, allow)
   488	        # a side with two known identities plus an unidentified unit
   489	        with pytest.raises(A.PairingError, match='mixes checkpoints'):
   490	            A.check_identities('x', *same, {None, a, c}, {b}, allow)
   491	        # the control side mixes two known checkpoints
   492	        with pytest.raises(A.PairingError, match='mixes checkpoints'):
   493	            A.check_identities('x', *ctrl, {a}, {None, b, c}, allow)
   494	        # fully known and consistent
   495	        assert A.check_identities('x', *same, {a}, {a}, allow) is True
   496	        assert A.check_identities('x', *ctrl, {a}, {b}, allow) is True   # different tags may differ
   497	    # consistent known identities with unidentified units: refused without the override, unverified with it
   498	    for ids_a, ids_b in [({None, a}, {a}), ({None}, {a}), ({None}, {None}), ({a}, {None, a})]:
   499	        with pytest.raises(A.PairingError, match='no checkpoint identity'):
   500	            A.check_identities('x', *same, ids_a, ids_b, False)
   501	        assert A.check_identities('x', *same, ids_a, ids_b, True) is False
   502	
   503	
   504	def test_unit_name_matches_eval_looped():
   505	    import eval_looped as E
   506	    assert A.unit_name(1, 2, 4, 'adain', 50) == E.unit_name(1, 2, 4, 'adain', 50)
   507	    assert A.unit_name(0, 1, 1, 'adain') == E.unit_name(0, 1, 1, 'adain')
   508	
   509	
   510	def test_training_only_loop_keys_accepted():
   511	    a = _args(loop=True, loop_feedback='hq', loop_min_depth=2, loop_max_depth=4, train_feedback_only=True)
   512	    m = P.build_model(a, _model('hq').state_dict())
   513	    assert m.loop_kwargs == {'loop_fuse': True, 'loop_feedback': 'hq'}
   514	
   515	
   516	@pytest.mark.parametrize('grad_passes', [1, 'all'])
   517	def test_loop_grad_passes_is_training_only(grad_passes):
   518	    a = _args(loop=True, loop_feedback='hidden', loop_grad_passes=grad_passes)
   519	    m = P.build_model(a, _model('hidden').state_dict())
   520	    assert m.loop_kwargs == {'loop_fuse': True, 'loop_feedback': 'hidden'}
f3dab74 analyze: known checkpoint identities must agree even with the unverified override
47611d5 Add OCR secondary evaluation: TAIR spotting protocol runner, image export, parsing and analysis
4a68425 Diagnostics review round 1: checkpoint identity, source clustering, one-step only, latent text split
430994f Add per-pass correction diagnostics, measured feedback magnitude and paired-gain analysis
20e4ffb Add evaluation pipeline and stage 0 diagnostics

exec
/bin/bash -lc "git show f3dab74:looped_eval/analyze.py | python -c 'import sys,itertools
ns={\"__name__\":\"review_blob\"}; exec(compile(sys.stdin.read(), \"f3dab74:looped_eval/analyze.py\", \"exec\"), ns)
f=ns[\"check_identities\"]; E=ns[\"PairingError\"]
a=(\"wa\",\"ja\"); b=(\"wb\",\"jb\"); c=(\"wc\",\"jc\")
cases=[(\"same-tag mixed unknown/conflict\",(\"T\",1),(\"T\",2),{None,a},{b}), (\"same-side two known + unknown\",(\"T\",1),(\"T\",2),{None,a,c},{b}), (\"control-side two known + unknown\",(\"T\",4),(\"C\",1),{a},{None,b,c}), (\"pooled-level mixture\",(\"T\",1),(\"T\",2),{None,a,c},{a})]
for name,sa,sb,ia,ib in cases:
 for allow in (False,True):
  try: print(name, \"allow=\"+str(allow), \"RETURN\", f(name,sa,sb,ia,ib,allow))
  except E as e: print(name, \"allow=\"+str(allow), \"RAISE\", str(e))
# Exhaustive small-set oracle: known uniqueness, same-tag agreement, then unknown policy.
atoms=[None,a,b]
sets=[set(x) for n in range(1,4) for x in itertools.combinations(atoms,n)]
for same in (False,True):
 for ia in sets:
  for ib in sets:
   for allow in (False,True):
    ka,kb=ia-{None},ib-{None}
    expected_raise=len(ka)>1 or len(kb)>1 or (same and bool(ka) and bool(kb) and ka"'!=kb) or ((None in ia or None in ib) and not allow)
    try: out=f("oracle",("T",1),("T" if same else "C",2),ia,ib,allow); raised=False
    except E: raised=True; out=None
    assert raised==expected_raise,(same,ia,ib,allow,raised,expected_raise,out)
    if not raised: assert out == (None not in ia and None not in ib)
print("exhaustive oracle: PASS")'"' && git show f3dab74"'^:looped_eval/analyze.py | python -c '"'import sys
ns={\"__name__\":\"review_blob\"}; exec(compile(sys.stdin.read(), \"parent:looped_eval/analyze.py\", \"exec\"), ns)
f=ns[\"check_identities\"]
print(\"parent negative control:\", f(\"x\",(\"T\",1),(\"T\",2),{None,(\"wa\",\"ja\")},{(\"wb\",\"jb\")},True))' && git status --short --branch" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 110ms:
same-tag mixed unknown/conflict allow=False RAISE same-tag mixed unknown/conflict: the two pass counts of tag T come from different checkpoints
same-tag mixed unknown/conflict allow=True RAISE same-tag mixed unknown/conflict: the two pass counts of tag T come from different checkpoints
same-side two known + unknown allow=False RAISE same-side two known + unknown: a side mixes checkpoints across seeds/datasets (2 and 1 known identities)
same-side two known + unknown allow=True RAISE same-side two known + unknown: a side mixes checkpoints across seeds/datasets (2 and 1 known identities)
control-side two known + unknown allow=False RAISE control-side two known + unknown: a side mixes checkpoints across seeds/datasets (1 and 2 known identities)
control-side two known + unknown allow=True RAISE control-side two known + unknown: a side mixes checkpoints across seeds/datasets (1 and 2 known identities)
pooled-level mixture allow=False RAISE pooled-level mixture: a side mixes checkpoints across seeds/datasets (2 and 1 known identities)
pooled-level mixture allow=True RAISE pooled-level mixture: a side mixes checkpoints across seeds/datasets (2 and 1 known identities)
exhaustive oracle: PASS
parent negative control: False
## looped...origin/main [ahead 5]
 M models/lightningdit.py
 M tests/test_looped.py
 M train_vosr_distill.py
?? looped_eval/tair/abcnet_regions.py
?? looped_eval/tair/bezier.py
?? project/reviews/gate2_bptt_r1_out.md
?? project/reviews/gate2_bptt_r1_prompt.md
?? project/reviews/gate2_diag_r1_out.md
?? project/reviews/gate2_diag_r1_prompt.md
?? project/reviews/gate2_diag_r2_out.md
?? project/reviews/gate2_diag_r2_prompt.md
?? project/reviews/gate2_diag_r3_out.md
?? project/reviews/gate2_diag_r3_prompt.md
?? project/reviews/gate2_frozen_r1_out.md
?? project/reviews/gate2_frozen_r1_prompt.md
?? project/reviews/gate2_ocr_r1_out.md
?? project/reviews/gate2_ocr_r1_prompt.md

exec
/bin/bash -lc "git log -p --all -G 'MANIFEST_VERSION|manifest_version|weights_sha256|args_json_sha256' -- eval_looped.py looped_eval/analyze.py | sed -n '1,1000p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
commit 4a68425ce2bbce4b057407750a7ab8a2383c691b
Author: paulcho98 <paul.hyunbin@gmail.com>
Date:   Sat Dec 12 13:36:23 2026 +0900

    Diagnostics review round 1: checkpoint identity, source clustering, one-step only, latent text split
    
    analyze.py requires one (weights, args) identity per side and equal
    identities for same-tag transitions; units without a manifest need an
    explicit override and are marked unverified. Source images are parsed per
    dataset (Real-Text: 235 photographs for 847 crops) and unknown file-name
    forms fail. Correction diagnostics are restricted to one-step sampling.
    Latent r/a/G are split into text and non-text by coverage on the latent
    grid. The annotation hash enters the manifest of diagnostic units; the
    replay check requires full-length lists; zero error is undefined before
    zero update. loop_grad_passes is accepted as a training-only key.
    
    Not yet reviewed.

diff --git a/looped_eval/analyze.py b/looped_eval/analyze.py
index fe42cfc..8eb71e9 100644
--- a/looped_eval/analyze.py
+++ b/looped_eval/analyze.py
@@ -5,12 +5,15 @@ For a metric Q oriented so that higher is better (LPIPS, DISTS, NIQE are negated
 where (A, B) is either a pass-count transition on the same checkpoint (default 1->2, 2->4, 4->8,
 8->16, 1->4) or "looped checkpoint at K passes" versus "control checkpoint at 1 pass". The same
 image and seed means the same input and noise. d_i = mean over seeds; the estimate is the mean of
-d_i over images; its 95% interval is a percentile bootstrap that resamples SOURCE images (clusters):
-  SA-Text 'sa_<id>_crop_<n>' -> 'sa_<id>', Real-Text 'Canon_001_HR_crop_1' -> 'Canon_001_HR'
-(any '_crop_<n>' suffix is stripped; other stems are their own cluster). 'satext_all' pools the
-SA-Text levels given: its units are (level, image) and a resampled source brings all its crops at
-all levels. Units are paired only if dataset, seed, steps, colour fix, limit, image count, pair-list
-hash (when both have manifests) and the (index, stem) row lists agree; otherwise this refuses.
+d_i over images; its 95% interval is a percentile bootstrap that resamples SOURCE images (clusters,
+see source_of: SA-Text 986 sources, Real-Text 235 source photos, RealSR 100, ScreenSR 130).
+'satext_all' pools the SA-Text levels given: its units are (level, image) and a resampled source
+brings all its crops at all levels. Units are paired only if dataset, seed, steps, colour fix, limit,
+image count, pair-list hash (when both have manifests) and the (index, stem) row lists agree.
+Checkpoint identity: every side of a comparison must have ONE (weights_sha256, args_json_sha256)
+across all its seeds and datasets, and the two pass counts of a same-checkpoint transition must have
+the same identity. Units without a manifest carry no identity and are refused unless
+--allow_unverified_identity is given; results then say identity_verified: false.
 
   python -m looped_eval.analyze --root /mnt/sdf/hyunbin/LoopedVOSR/eval --tag A_loop_step5000_ema \
       --control A_c1_step5000_ema --datasets satext_lv1 satext_lv2 satext_lv3 realtext --out gains.json
@@ -32,8 +35,27 @@ class PairingError(ValueError):
     pass
 
 
-def source_of(stem):
-    return re.sub(r'_crop_\d+$', '', stem)
+# Source image of a crop, by dataset. A stem matching no known form is an error.
+SOURCE_PATTERNS = {
+    'satext': re.compile(r'^(sa_\d+)_crop_\d+$'),                          # sa_<id>_crop_<n>
+    'realtext': re.compile(r'^(.+?)_(?:x4(?:_\d+)?|HR)_crop_\d+$'),         # <cam>_<id>_{x4[_<tile>]|HR}_crop_<n>
+    'realsr': re.compile(r'^((?:Canon|Nikon)_\d+)_LR4$'),                    # one crop per photo
+    'screensr': re.compile(r'^(\d{3})$'),                                    # one image per pair
+}
+
+
+def source_of(stem, dataset):
+    family = 'satext' if dataset.startswith('satext') else dataset
+    m = SOURCE_PATTERNS[family].match(stem)
+    if m is None:
+        raise ValueError(f'{dataset}: stem {stem!r} matches no known source form')
+    return m.group(1)
+
+
+def identity(summary):
+    """(weights_sha256, args_json_sha256) of a unit, or None without a manifest."""
+    m = summary.get('manifest')
+    return (m['weights_sha256'], m['args_json_sha256']) if m else None
 
 
 def unit_name(seed, n_steps, n_loops, cf, limit=None):  # same as eval_looped.unit_name
@@ -65,8 +87,9 @@ def check_pair(ua, ub, what):
 
 
 def paired_diffs(root, side_a, side_b, dataset, seeds, n_steps, cf, limit, metrics):
-    """side = (tag, n_loops). Returns (stems, {metric: (n_images,) seed-averaged d_i}, seeds_used) or
-    None if either side has no finished unit for any seed. Raises PairingError on disagreement."""
+    """side = (tag, n_loops). Returns (stems, {metric: (n_images,) seed-averaged d_i}, seeds_used,
+    identities of side A, identities of side B) or None if either side has no finished unit for any
+    seed. Raises PairingError on disagreement."""
     units = {}
     for s in seeds:
         ua = load_unit(root, side_a[0], dataset, s, n_steps, side_a[1], cf, limit)
@@ -93,8 +116,10 @@ def paired_diffs(root, side_a, side_b, dataset, seeds, n_steps, cf, limit, metri
                 sign = -1.0 if m in LOWER_IS_BETTER else 1.0
                 diff = sign * (np.array([r[m] for r in ub[1]]) - np.array([r[m] for r in ua[1]]))
                 d.setdefault(m, []).append(diff)
+    ids_a = {identity(units[s][0][0]) for s in seeds}
+    ids_b = {identity(units[s][1][0]) for s in seeds}
     # average over the seeds where the metric exists (NIQE/MANIQA: first seed only)
-    return stems, {m: np.mean(v, axis=0) for m, v in d.items()}, {m: len(v) for m, v in d.items()}
+    return stems, {m: np.mean(v, axis=0) for m, v in d.items()}, {m: len(v) for m, v in d.items()}, ids_a, ids_b
 
 
 def cluster_bootstrap(values, clusters, n_boot=10000, seed=0, alpha=0.05):
@@ -127,21 +152,42 @@ def comparisons(tag, control, transitions, control_loops):
     return out
 
 
+def check_identities(name, side_a, side_b, ids_a, ids_b, allow_unverified):
+    """One identity per side; equal identities for a same-tag transition. Returns identity_verified."""
+    if None in ids_a or None in ids_b:
+        if not allow_unverified:
+            raise PairingError(f'{name}: units without a manifest (no checkpoint identity); '
+                               f'pass --allow_unverified_identity to compare them anyway')
+        return False
+    if len(ids_a) != 1 or len(ids_b) != 1:
+        raise PairingError(f'{name}: a side mixes checkpoints across seeds/datasets '
+                           f'({len(ids_a)} and {len(ids_b)} identities)')
+    if side_a[0] == side_b[0] and ids_a != ids_b:
+        raise PairingError(f'{name}: the two pass counts of tag {side_a[0]} come from different checkpoints')
+    return True
+
+
 def analyze(a):
     results = []
     for name, side_a, side_b in comparisons(a.tag, a.control, a.transitions, a.control_loops):
         pooled = {}  # satext_all: metric -> (values, clusters)
+        got_all = {}
         for ds in a.datasets:
             got = paired_diffs(a.root, side_a, side_b, ds, a.seeds, a.n_steps, a.color_fix, a.limit, a.metrics)
-            if got is None:
-                continue
-            stems, d, nseeds = got
-            clusters = [source_of(s) for s in stems]
+            if got is not None:
+                got_all[ds] = got
+        if not got_all:
+            continue
+        verified = check_identities(name, side_a, side_b, set().union(*(g[3] for g in got_all.values())),
+                                    set().union(*(g[4] for g in got_all.values())), a.allow_unverified_identity)
+        for ds, (stems, d, nseeds, _, _) in got_all.items():
+            clusters = [source_of(s, ds) for s in stems]
             for m in a.metrics:
                 if m not in d:
                     continue
                 r = cluster_bootstrap(d[m], clusters, a.n_boot, a.boot_seed)
-                results.append({'comparison': name, 'dataset': ds, 'metric': m, 'n_seeds': nseeds[m], **r})
+                results.append({'comparison': name, 'dataset': ds, 'metric': m, 'n_seeds': nseeds[m],
+                                'identity_verified': verified, **r})
                 if ds.startswith('satext_'):
                     v, c = pooled.setdefault(m, ([], []))
                     v.extend(d[m])
@@ -154,7 +200,7 @@ def analyze(a):
                 if n_levels == len(levels):
                     r = cluster_bootstrap(v, c, a.n_boot, a.boot_seed)
                     results.append({'comparison': name, 'dataset': 'satext_all', 'metric': m,
-                                    'n_seeds': None, **r})
+                                    'n_seeds': None, 'identity_verified': verified, **r})
     return results
 
 
@@ -175,6 +221,8 @@ def parse(argv=None):
     p.add_argument('--n_boot', type=int, default=10000)
     p.add_argument('--boot_seed', type=int, default=0)
     p.add_argument('--out', default=None, help='JSON output path')
+    p.add_argument('--allow_unverified_identity', action='store_true',
+                   help='compare units without manifests (no checkpoint identity); marked in the output')
     return p.parse_args(argv)
 
 
@@ -184,7 +232,8 @@ def main(argv=None):
     print(f'{"comparison":40s} {"dataset":11s} {"metric":7s} {"mean":>9s} {"95% CI":>21s} {"imgs":>5s} {"srcs":>5s}')
     for r in results:
         print(f'{r["comparison"]:40s} {r["dataset"]:11s} {r["metric"]:7s} {r["mean"]:+9.4f} '
-              f'[{r["lo"]:+9.4f}, {r["hi"]:+9.4f}] {r["n_units"]:5d} {r["n_clusters"]:5d}')
+              f'[{r["lo"]:+9.4f}, {r["hi"]:+9.4f}] {r["n_units"]:5d} {r["n_clusters"]:5d}'
+              + ('' if r['identity_verified'] else '  IDENTITY NOT VERIFIED'))
     if a.out:
         with open(a.out, 'w') as f:
             json.dump({'args': vars(a), 'oriented': 'higher is better (lpips, dists, niqe negated)',

commit 20e4ffb7cd91838888ab1e114a919be19ebeb549
Author: paulcho98 <paul.hyunbin@gmail.com>
Date:   Sat Dec 12 12:16:28 2026 +0900

    Add evaluation pipeline and stage 0 diagnostics
    
    eval_looped.py runs the released one-step inference path with explicit
    per-image noise, a chosen number of loop passes and sampling steps, and
    computes metrics in memory (PSNR/SSIM on Y of BT.601 YCbCr, LPIPS, DISTS,
    MUSIQ; NIQE and MANIQA on one seed). Each result unit carries a manifest of
    content hashes and options that is compared before a finished unit is
    skipped. The loader infers the feedback mode from the weights and
    cross-checks it against the run's args.json.
    
    stage0/: reproduction variants, pixel cross-check against the released
    script, per-block probe, repeat/skip of blocks 8-19, teacher-student gap,
    and the zero-feedback equivalence assert.

diff --git a/eval_looped.py b/eval_looped.py
new file mode 100644
index 0000000..87b2817
--- /dev/null
+++ b/eval_looped.py
@@ -0,0 +1,271 @@
+"""Looped VOSR evaluation: fixed-noise inference + in-memory metrics, resumable per unit.
+
+A unit is (checkpoint tag, dataset, seed, n_steps, n_loops, colour fix). Each finished unit has
+  <out_dir>/<tag>/<dataset>/<unit>.jsonl         one row per image
+  <out_dir>/<tag>/<dataset>/<unit>.summary.json  means + cost + manifest (written last = done marker)
+Both are written atomically. A unit whose summary exists is skipped only if its manifest (weights
+SHA-256, args.json SHA-256, dataset pair-list fingerprint, every output-affecting option, batch
+size and save_images; see COMPARED) equals the current one; any mismatch is an error. Summaries without a manifest (written before manifests
+existed) are "legacy" and are skipped only with --accept_legacy. Metric and diagnostic values must
+be finite, otherwise the unit fails and nothing is written.
+
+Example (released student, RealSR + ScreenSR, locked colour fix, three seeds):
+  CUDA_VISIBLE_DEVICES=6 python eval_looped.py --ckpt preset/ckpts/VOSR_0.5B_os --datasets realsr screensr
+"""
+import argparse
+import hashlib
+import json
+import math
+import os
+import time
+
+import numpy as np
+import torch
+from PIL import Image
+
+from looped_eval.pipeline import Pipeline, resolve_checkpoint, to_uint8, color_fix, COLOR_FIXES
+from looped_eval.data import DATASETS, dataset_pairs
+from looped_eval.noise import batch_noise, __doc__ as NOISE_DOC
+from looped_eval.metrics import Metrics, EVERY_SEED, FIRST_SEED_ONLY
+
+
+def unit_name(seed, n_steps, n_loops, cf, limit=None):
+    return f'seed{seed}_steps{n_steps}_loops{n_loops}_{cf}' + (f'_first{limit}' if limit else '')
+
+
+def atomic_write(path, text):
+    tmp = f'{path}.tmp{os.getpid()}'
+    with open(tmp, 'w') as f:
+        f.write(text)
+    os.replace(tmp, path)
+
+
+def file_sha256(path, _cache={}):
+    st = os.stat(path)
+    key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)  # hash each file version once
+    if key not in _cache:
+        h = hashlib.sha256()
+        with open(path, 'rb') as f:
+            for chunk in iter(lambda: f.read(1 << 24), b''):
+                h.update(chunk)
+        _cache[key] = h.hexdigest()
+    return _cache[key]
+
+
+def pairs_fingerprint(pairs, scale):
+    return hashlib.sha256(json.dumps([scale, pairs]).encode()).hexdigest()
+
+
+MANIFEST_VERSION = 2
+# Compared before a finished unit is skipped. Content hashes, not paths, identify the checkpoint,
+# args.json and pair list (paths are recorded as realpaths for information only). batch_size is
+# compared because the summary's latency/peak memory depend on it; save_images because raising
+# it on a finished unit would otherwise silently save nothing.
+COMPARED = ['weights_sha256', 'args_json_sha256', 'dataset', 'pairs_sha256', 'n_images', 'scale',
+            'limit', 'seed', 'n_steps', 'n_loops', 'color_fix', 'metrics', 'diagnostics', 'noise',
+            'batch_size', 'save_images']
+
+
+def unit_manifest(a, weight_path, args_json, dataset, pairs, scale, seed, n_steps, n_loops, cf):
+    """Everything that determines a unit's recorded numbers and outputs."""
+    return {
+        'manifest_version': MANIFEST_VERSION,
+        'weights': os.path.realpath(weight_path), 'weights_sha256': file_sha256(weight_path),
+        'args_json': os.path.realpath(args_json), 'args_json_sha256': file_sha256(args_json),
+        'dataset': dataset, 'pairs_sha256': pairs_fingerprint(pairs, scale), 'n_images': len(pairs),
+        'scale': scale, 'limit': a.limit, 'seed': seed, 'n_steps': n_steps, 'n_loops': n_loops,
+        'color_fix': cf, 'metrics': EVERY_SEED + (FIRST_SEED_ONLY if seed == a.nr_extra_seed else []),
+        'diagnostics': bool(a.diagnostics and n_loops > 1), 'noise': NOISE_DOC.strip(),
+        'batch_size': a.batch_size, 'save_images': a.save_images if seed == 0 else 0,
+    }
+
+
+def unit_done(out_base, name, manifest, accept_legacy=False):
+    """False if not finished; True if finished with this manifest; raises on any mismatch."""
+    path = os.path.join(out_base, name + '.summary.json')
+    if not os.path.isfile(path):
+        return False
+    with open(path) as f:
+        summary = json.load(f)
+    old = summary.get('manifest')
+    if old is None:
+        if not accept_legacy:
+            raise SystemExit(f'{path}: finished unit is legacy (no manifest); pass --accept_legacy '
+                             f'to skip it, or use another --tag/--out_dir')
+        print(f'skip legacy unit (no manifest): {path}')
+        return True
+    keys = COMPARED
+    if 'manifest_version' not in old:  # version 1 (2026-12-11 ~20:25-20:45): no batch/save keys
+        if not accept_legacy:
+            raise SystemExit(f'{path}: finished unit has a version-1 manifest (save_images not '
+                             f'recorded); pass --accept_legacy to skip it, or use another --tag/--out_dir')
+        old = dict(old, batch_size=summary.get('batch_size'))
+        keys = [k for k in COMPARED if k != 'save_images']
+        print(f'skip version-1 unit (--accept_legacy; save_images not compared): {path}')
+    diff = [k for k in keys if old.get(k) != manifest.get(k)]
+    if diff:
+        raise SystemExit(f'{path}: finished unit has a different manifest for {diff}; '
+                         f'use another --tag/--out_dir (nothing was skipped or overwritten)')
+    return True
+
+
+def check_finite(name, values):
+    bad = [v for v in values if not math.isfinite(v)]
+    if bad:
+        raise ValueError(f'non-finite {name} values {bad[:5]}: unit not recorded')
+
+
+def mean(xs):
+    return float(np.mean(xs)) if len(xs) else None
+
+
+def parse():
+    p = argparse.ArgumentParser()
+    p.add_argument('--ckpt', required=True, help='released ckpt dir or a training run dir')
+    p.add_argument('--step', type=int, default=None, help='checkpoint step (run dirs only)')
+    p.add_argument('--weights', choices=['ema', 'raw'], default='ema')
+    p.add_argument('--tag', default=None, help='override the checkpoint tag used in output paths')
+    p.add_argument('--datasets', nargs='+', default=['realsr', 'screensr'], choices=sorted(DATASETS))
+    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
+    p.add_argument('--n_steps', nargs='+', type=int, default=[1])
+    p.add_argument('--n_loops', nargs='+', type=int, default=[1])
+    p.add_argument('--color_fix', nargs='+', default=['adain'], choices=COLOR_FIXES,
+                   help='adain is the locked protocol (plan 11.4, stage 0 item 1)')
+    p.add_argument('--out_dir', default='/mnt/sdf/hyunbin/LoopedVOSR/eval')
+    p.add_argument('--batch_size', type=int, default=8)
+    p.add_argument('--device', default='cuda')
+    p.add_argument('--save_images', type=int, default=16, help='save first N outputs per unit (seed 0 only)')
+    p.add_argument('--nr_extra_seed', type=int, default=None,
+                   help='NIQE and MANIQA are computed only for this seed; default: first of --seeds; '
+                        '-1: never; any other value must be in --seeds')
+    p.add_argument('--diagnostics', action='store_true', help='per-pass relative change (looped ckpts)')
+    p.add_argument('--limit', type=int, default=None, help='first N images only (debug/cross-check)')
+    p.add_argument('--accept_legacy', action='store_true',
+                   help='skip finished units that have no manifest instead of failing')
+    a = p.parse_args()
+    if any(s < 0 for s in a.seeds):
+        p.error(f'--seeds must be >= 0, got {a.seeds}')
+    if a.nr_extra_seed is None:
+        a.nr_extra_seed = a.seeds[0]
+    elif a.nr_extra_seed != -1 and a.nr_extra_seed not in a.seeds:
+        p.error(f'--nr_extra_seed {a.nr_extra_seed} is not in --seeds {a.seeds}')
+    return a
+
+
+def run_config(pipe, metrics, a, tag, dataset, pairs, scale, seed, n_steps, n_loops, cfs, manifests):
+    out_base = os.path.join(a.out_dir, tag, dataset)
+    names = {cf: unit_name(seed, n_steps, n_loops, cf, a.limit) for cf in cfs}
+    metric_names = EVERY_SEED + (FIRST_SEED_ONLY if seed == a.nr_extra_seed else [])
+    rows = {cf: [] for cf in cfs}
+    diag_dh, diag_du = [], []
+    t_model, t_model_warm, peak = 0.0, 0.0, 0
+    resident = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
+    for b0 in range(0, len(pairs), a.batch_size):
+        batch = pairs[b0:b0 + a.batch_size]
+        idx = list(range(b0, b0 + len(batch)))
+        if torch.cuda.is_available():
+            torch.cuda.synchronize()
+            torch.cuda.reset_peak_memory_stats()
+        t0 = time.perf_counter()
+        inputs = pipe.load_inputs([p[1] for p in batch], scale)
+        lq_latent, z_fea = pipe.encode(inputs)
+        noise = batch_noise(seed, idx, lq_latent.shape[1:])
+        latent, diag = pipe.sample(lq_latent, z_fea, noise, n_steps, n_loops, a.diagnostics)
+        sr_u8 = to_uint8(pipe.decode(latent))
+        if torch.cuda.is_available():
+            torch.cuda.synchronize()
+            peak = max(peak, torch.cuda.max_memory_allocated())
+        dt = time.perf_counter() - t0
+        t_model += dt
+        if b0 > 0:
+            t_model_warm += dt
+        if diag:
+            check_finite('diagnostic', [v for d in (diag['rel_dh'], diag['rel_du']) for s in d for r in s for v in r])
+            for k in range(len(batch)):
+                diag_dh.append([s[k] for s in diag['rel_dh']])  # [n_steps][K-1]
+                diag_du.append([s[k] for s in diag['rel_du']])
+        hq_u8 = [np.asarray(Image.open(p[2]).convert('RGB')) for p in batch]
+        for cf in cfs:
+            fixed = [color_fix(sr, inp, cf) for sr, inp in zip(sr_u8, inputs)]
+            assert all(f.shape == h.shape for f, h in zip(fixed, hq_u8)), 'SR/HQ size mismatch'
+            sc = metrics(fixed, hq_u8, metric_names)
+            for m in metric_names:
+                check_finite(f'{cf}/{m}', sc[m])
+            for k, (stem, _, _) in enumerate(batch):
+                rows[cf].append({'index': idx[k], 'stem': stem, **{m: sc[m][k] for m in metric_names}})
+                if seed == 0 and idx[k] < a.save_images:
+                    d = os.path.join(out_base, names[cf] + '_images')
+                    os.makedirs(d, exist_ok=True)
+                    Image.fromarray(fixed[k]).save(os.path.join(d, stem + '.png'))
+        print(f'[{tag}/{dataset}/seed{seed}/steps{n_steps}/loops{n_loops}] '
+              f'{b0 + len(batch)}/{len(pairs)}', flush=True)
+
+    n = len(pairs)
+    n_warm = n - min(a.batch_size, n)
+    for cf in cfs:
+        summary = {
+            'tag': tag, 'dataset': dataset, 'seed': seed, 'n_steps': n_steps, 'n_loops': n_loops,
+            'color_fix': cf, 'n_images': n, 'limit': a.limit,
+            'weights': pipe.weight_path, 'model_loop_kwargs': pipe.model.loop_kwargs,
+            'shared_sampler': pipe.shared_sampler and not (a.diagnostics and n_loops > 1),
+            'metrics': {m: mean([r[m] for r in rows[cf]]) for m in metric_names},
+            'sec_per_image': t_model / n,
+            'sec_per_image_excl_first_batch': (t_model_warm / n_warm) if n_warm else None,
+            'peak_gpu_mem_gb': peak / 2**30, 'resident_gpu_mem_gb_before_unit': resident / 2**30,
+            'timing_scope': 'LQ load + resize + VAE encode + DINOv2 + sampling + decode + quantise; '
+                            'excludes colour fix and metrics; peak memory includes resident metric nets',
+            'batch_size': a.batch_size, 'noise': NOISE_DOC.strip(),
+            'torch': torch.__version__, 'manifest': manifests[cf],
+        }
+        if diag_dh:
+            dh, du = np.array(diag_dh), np.array(diag_du)  # (N, n_steps, K-1)
+            summary['diagnostics'] = {
+                'rel_dh_mean_per_step_pass': dh.mean(0).tolist(),
+                'rel_du_mean_per_step_pass': du.mean(0).tolist(),
+            }
+            for r, h, u in zip(rows[cf], diag_dh, diag_du):
+                r['rel_dh'], r['rel_du'] = h, u
+        os.makedirs(out_base, exist_ok=True)
+        atomic_write(os.path.join(out_base, names[cf] + '.jsonl'),
+                     ''.join(json.dumps(r, allow_nan=False) + '\n' for r in rows[cf]))
+        atomic_write(os.path.join(out_base, names[cf] + '.summary.json'),
+                     json.dumps(summary, indent=1, allow_nan=False))
+        print(f'DONE {tag}/{dataset}/{names[cf]}: ' +
+              ' '.join(f'{m}={v:.4f}' for m, v in summary['metrics'].items()), flush=True)
+
+
+def main():
+    a = parse()
+    weight_path, args_json, tag = resolve_checkpoint(a.ckpt, a.step, a.weights)
+    tag = a.tag or tag
+    pipe = None
+    metrics = None
+    for dataset in a.datasets:
+        pairs, scale = dataset_pairs(dataset)
+        if a.limit:
+            pairs = pairs[:a.limit]
+        out_base = os.path.join(a.out_dir, tag, dataset)
+        for seed in a.seeds:
+            for n_steps in a.n_steps:
+                for n_loops in a.n_loops:
+                    manifests = {cf: unit_manifest(a, weight_path, args_json, dataset, pairs, scale,
+                                                   seed, n_steps, n_loops, cf) for cf in a.color_fix}
+                    cfs = [cf for cf in a.color_fix
+                           if not unit_done(out_base, unit_name(seed, n_steps, n_loops, cf, a.limit),
+                                            manifests[cf], a.accept_legacy)]
+                    if not cfs:
+                        print(f'skip (done): {tag}/{dataset} seed{seed} steps{n_steps} loops{n_loops}')
+                        continue
+                    if pipe is None:
+                        pipe = Pipeline(weight_path, args_json, a.device)
+                        pipe.weight_path = weight_path
+                        if any(L > 1 for L in a.n_loops) and not pipe.model.is_looped:
+                            raise SystemExit(f'n_loops > 1 requested but {weight_path} has no loop '
+                                             f'feedback module (loop_fuse.*/loop_embed.*)')
+                        metrics = Metrics(EVERY_SEED + FIRST_SEED_ONLY, a.device)
+                    run_config(pipe, metrics, a, tag, dataset, pairs, scale, seed, n_steps, n_loops, cfs,
+                               manifests)
+
+
+if __name__ == '__main__':
+    main()

exec
/bin/bash -lc 'test -e /tmp/loopedvosr-f3dab74-review && echo EXISTS || echo ABSENT' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
ABSENT

exec
/bin/bash -lc 'git archive --format=tar --output=/tmp/loopedvosr-f3dab74-review.tar f3dab74 && mkdir /tmp/loopedvosr-f3dab74-review && tar -xf /tmp/loopedvosr-f3dab74-review.tar -C /tmp/loopedvosr-f3dab74-review' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
exec
/bin/bash -lc "rg -n '"'^def test_'"' tests/test_eval_mech.py" in /tmp/loopedvosr-f3dab74-review
 succeeded in 0ms:
60:def test_gain_identity_and_definitions():
77:def test_degenerate_cases_are_explicit():
92:def test_masked_stats_only_use_masked_elements():
102:def test_coverage_weighted_stats_by_hand():
123:def test_replay_reproduces_model_exactly(mode, norm):
150:def test_feedback_ratio_and_text_split():
163:def test_polygon_mask_and_token_coverage():
171:def test_real_annotation_files():
236:def test_eval_diagnostics_end_to_end_to_16_passes(toy, monkeypatch, mode):
263:def test_backbone_check(tmp_path, toy, monkeypatch):
294:def test_diagnostics_are_one_step_only(monkeypatch):
301:def test_changed_annotations_fail_loudly(toy, monkeypatch, tmp_path):
314:def test_pixel_diagnostics_requires_diagnostics(monkeypatch):
321:def test_old_diagnostics_unit_fails_loudly(toy, monkeypatch):
338:def test_cluster_bootstrap_known_answers():
358:def test_source_clusters_on_real_stems():
395:def test_analyze_paired_gains(tmp_path):
422:def test_analyze_refuses_mismatched_units(tmp_path, break_how):
455:def test_analyze_checkpoint_identity(tmp_path):
479:def test_override_never_admits_known_conflicting_identities():
504:def test_unit_name_matches_eval_looped():
510:def test_training_only_loop_keys_accepted():
517:def test_loop_grad_passes_is_training_only(grad_passes):

exec
/bin/bash -lc "pytest -q tests/test_eval_mech.py -k 'analyze or override'" in /tmp/loopedvosr-f3dab74-review
 exited 2 in 5473ms:

==================================== ERRORS ====================================
___________________ ERROR collecting tests/test_eval_mech.py ___________________
ImportError while importing test module '/tmp/loopedvosr-f3dab74-review/tests/test_eval_mech.py'.
Hint: make sure your test modules/packages have valid Python names.
Traceback:
/home/cvlab20/anaconda3/lib/python3.13/importlib/__init__.py:88: in import_module
    return _bootstrap._gcd_import(name[level:], package, level)
tests/test_eval_mech.py:21: in <module>
    from looped_eval import pipeline as P  # noqa: E402
looped_eval/pipeline.py:32: in <module>
    import inference_vosr_onestep as ref  # noqa: E402  (released helpers; sets a cwd-relative hub dir)
inference_vosr_onestep.py:23: in <module>
    from models.lightningdit import LightningDiT
models/lightningdit.py:24: in <module>
    from .rmsnorm import RMSNorm
models/rmsnorm.py:8: in <module>
    import fairscale.nn.model_parallel.initialize as fs_init
E   ModuleNotFoundError: No module named 'fairscale'
=============================== warnings summary ===============================
../../home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63
  /home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
    import pynvml  # type: ignore[import]

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
=========================== short test summary info ============================
ERROR tests/test_eval_mech.py
!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
1 warning, 1 error in 4.06s

codex
The exact-commit test checkout is clean, but its test module cannot collect under the current base interpreter because `fairscale` is absent. The committed function itself has already passed the four direct cases plus an exhaustive set-oracle check; I’m checking whether the project’s intended environment is locally available before treating the collection error as infrastructure-only.
exec
/bin/bash -lc 'which -a python python3 pytest && ls -1 /home/cvlab20/anaconda3/envs 2>/dev/null && find /home/cvlab20/anaconda3/envs -maxdepth 3 -type f -name pytest 2>/dev/null | head -30' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 24ms:
/home/cvlab20/anaconda3/bin/python
/home/cvlab20/anaconda3/bin/python3
/usr/bin/python3
/bin/python3
/home/cvlab20/anaconda3/bin/pytest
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
/home/cvlab20/anaconda3/envs/pho_robocasa/bin/pytest
/home/cvlab20/anaconda3/envs/pho_mvr/bin/pytest
/home/cvlab20/anaconda3/envs/pho_tair/bin/pytest
/home/cvlab20/anaconda3/envs/anyflow_sf/bin/pytest
/home/cvlab20/anaconda3/envs/je_cosmos/bin/pytest
/home/cvlab20/anaconda3/envs/cvr-eval/bin/pytest
/home/cvlab20/anaconda3/envs/vggt/bin/pytest
/home/cvlab20/anaconda3/envs/robocasa_bench/bin/pytest
/home/cvlab20/anaconda3/envs/gam-libero/bin/pytest
/home/cvlab20/anaconda3/envs/cvr-gen/bin/pytest
/home/cvlab20/anaconda3/envs/vggt_yeji_facescape/bin/pytest
/home/cvlab20/anaconda3/envs/vidqual/bin/pytest
/home/cvlab20/anaconda3/envs/reflex/bin/pytest
/home/cvlab20/anaconda3/envs/vggt_yeji/bin/pytest
/home/cvlab20/anaconda3/envs/hb_ar/bin/pytest
/home/cvlab20/anaconda3/envs/pho_fmri_eeg/bin/pytest

exec
/bin/bash -lc "/home/cvlab20/anaconda3/envs/mgld-vsr/bin/python -c 'import sys, fairscale, pytest, torch; print(sys.executable); print(torch.__version__); print(pytest.__version__)'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 0ms:
Traceback (most recent call last):
  File "<string>", line 1, in <module>
ModuleNotFoundError: No module named 'fairscale'

exec
/bin/bash -lc "find /home/cvlab20/anaconda3/envs -type d -path '*/site-packages/fairscale' -print 2>/dev/null" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 29530ms:
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/fairscale
/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages/fairscale

exec
/bin/bash -lc "/home/cvlab20/anaconda3/envs/pho_tair/bin/python -c 'import sys,fairscale,pytest,torch,numpy; print(sys.executable, torch.__version__, pytest.__version__)' && /home/cvlab20/anaconda3/envs/vbench/bin/python -c 'import sys,fairscale,pytest,torch,numpy; print(sys.executable, torch.__version__, pytest.__version__)'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 4131ms:
/home/cvlab20/anaconda3/envs/pho_tair/bin/python 2.2.2+cu121 9.0.2
Traceback (most recent call last):
  File "<string>", line 1, in <module>
ModuleNotFoundError: No module named 'pytest'

exec
/bin/bash -lc "/home/cvlab20/anaconda3/envs/pho_tair/bin/python -m pytest -q tests/test_eval_mech.py -k 'analyze or override'" in /tmp/loopedvosr-f3dab74-review
 exited 2 in 1452ms:

==================================== ERRORS ====================================
___________________ ERROR collecting tests/test_eval_mech.py ___________________
ImportError while importing test module '/tmp/loopedvosr-f3dab74-review/tests/test_eval_mech.py'.
Hint: make sure your test modules/packages have valid Python names.
Traceback:
/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/importlib/__init__.py:126: in import_module
    return _bootstrap._gcd_import(name[level:], package, level)
tests/test_eval_mech.py:15: in <module>
    from safetensors.torch import save_file
E   ModuleNotFoundError: No module named 'safetensors'
=========================== short test summary info ============================
ERROR tests/test_eval_mech.py
!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
1 error in 1.00s

exec
/bin/bash -lc "/home/cvlab20/anaconda3/envs/vbench/bin/python -c 'import fairscale,safetensors,torch; print(torch.__version__)' ; /home/cvlab20/anaconda3/envs/pho_tair/bin/python -c 'import fairscale,safetensors,torch; print(torch.__version__)'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 3184ms:
2.5.1+cu121
Traceback (most recent call last):
  File "<string>", line 1, in <module>
ModuleNotFoundError: No module named 'safetensors'

exec
/bin/bash -lc "git show f3dab74:looped_eval/analyze.py | python -c 'import sys,types,numpy as np
ns={\"__name__\":\"review_blob\"}; exec(compile(sys.stdin.read(), \"f3dab74:looped_eval/analyze.py\", \"exec\"), ns)
A=types.SimpleNamespace(tag=\"T\",control=None,transitions=[\"1-2\"],control_loops=[],datasets=[\"satext_lv1\",\"satext_lv2\",\"realtext\"],seeds=[0,1],n_steps=1,color_fix=\"adain\",limit=None,metrics=[\"psnr_y\"],n_boot=5,boot_seed=0,allow_unverified_identity=True)
a=(\"wa\",\"ja\"); b=(\"wb\",\"jb\"); c=(\"wc\",\"jc\")
def synthetic(root,sa,sb,ds,*rest):
 stems=[\"Canon_001_HR_crop_0\"] if ds==\"realtext\" else [\"sa_1_crop_0\"]
 # Conflict is placed in lv2, whose selected metric is absent, to test that identity validation precedes output filtering.
 d={} if ds==\"satext_lv2\" else {\"psnr_y\":np.array([1.0])}
 ia={None,a} if ds==\"satext_lv1\" else ({c} if ds==\"satext_lv2\" else {a})
 return stems,d,({\"psnr_y\":2} if d else {}),ia,{a}
ns[\"paired_diffs\"]=synthetic
try: ns[\"analyze\"](A); print(\"cross-dataset/pool masking: RETURNED\")
except ns[\"PairingError\"] as e: print(\"cross-dataset/pool masking: RAISED\",e)
# Exercise paired_diffs identity collection across seeds and manifest-version shapes without filesystem access.
def summ(seed,weights,version):
 m={\"weights_sha256\":weights,\"args_json_sha256\":\"j\",\"pairs_sha256\":\"p\"}
 if version is not None: m[\"manifest_version\"]=version
 return {\"dataset\":\"realtext\",\"seed\":seed,\"n_steps\":1,\"color_fix\":\"adain\",\"limit\":None,\"n_images\":1,\"manifest\":m}
def load(root,tag,ds,seed,steps,loops,cf,limit):
 w=(\"oldA\" if seed==0 else \"newB\") if loops==1 else \"newB\"
 ver=None if seed==0 else 3
 return summ(seed,w,ver),[{\"index\":0,\"stem\":\"Canon_001_HR_crop_0\",\"psnr_y\":float(loops)}]
ns[\"load_unit\"]=load
got=ns[\"paired_diffs\"] if False else None
# restore committed paired_diffs by re-exec in a second namespace, then patch only load_unit
ns2={\"__name__\":\"review_blob\"}; exec(compile(open(\"/dev/stdin\").read() if False else \"\", \"x\", \"exec\"),ns2)
# Directly invoke saved function object from initial module; its globals are ns and it resolves patched load_unit.
pd=ns[\"paired_diffs\"]
# synthetic replaced the global name, so recover function from a fresh compile of source is deliberately handled in the prior direct set-oracle; report manifest identities via identity().
print(\"mixed manifest identities:\", ns[\"identity\"](summ(0,\"oldA\",None)), ns[\"identity\"](summ(1,\"newB\",3)))' " in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 0ms:
Traceback (most recent call last):
  File "<string>", line 12, in <module>
    try: ns["analyze"](A); print("cross-dataset/pool masking: RETURNED")
         ~~~~~~~~~~~~~^^^
  File "f3dab74:looped_eval/analyze.py", line 181, in analyze
AttributeError: 'types.SimpleNamespace' object has no attribute 'root'

exec
/bin/bash -lc "git show f3dab74:looped_eval/analyze.py | python -c 'import sys,types,numpy as np
ns={\"__name__\":\"review_blob\"}; exec(compile(sys.stdin.read(), \"f3dab74:looped_eval/analyze.py\", \"exec\"), ns)
committed_pd=ns[\"paired_diffs\"]; E=ns[\"PairingError\"]
A=types.SimpleNamespace(root=\"unused\",tag=\"T\",control=None,transitions=[\"1-2\"],control_loops=[],datasets=[\"satext_lv1\",\"satext_lv2\",\"realtext\"],seeds=[0,1],n_steps=1,color_fix=\"adain\",limit=None,metrics=[\"psnr_y\"],n_boot=5,boot_seed=0,allow_unverified_identity=True)
a=(\"wa\",\"ja\"); c=(\"wc\",\"jc\")
def synthetic(root,sa,sb,ds,*rest):
 stems=[\"Canon_001_HR_crop_0\"] if ds==\"realtext\" else [\"sa_1_crop_0\"]
 d={} if ds==\"satext_lv2\" else {\"psnr_y\":np.array([1.0])}
 ia={None,a} if ds==\"satext_lv1\" else ({c} if ds==\"satext_lv2\" else {a})
 return stems,d,({\"psnr_y\":2} if d else {}),ia,{a}
ns[\"paired_diffs\"]=synthetic
try: ns[\"analyze\"](A); print(\"cross-dataset/pool masking: RETURNED\")
except E as e: print(\"cross-dataset/pool masking: RAISED\",e)
ns[\"paired_diffs\"]=committed_pd
def summ(seed,weights,version):
 m={\"weights_sha256\":weights,\"args_json_sha256\":\"j\",\"pairs_sha256\":\"p\"}
 if version is not None: m[\"manifest_version\"]=version
 return {\"dataset\":\"realtext\",\"seed\":seed,\"n_steps\":1,\"color_fix\":\"adain\",\"limit\":None,\"n_images\":1,\"manifest\":m}
def load(root,tag,ds,seed,steps,loops,cf,limit):
 w=(\"oldA\" if seed==0 else \"newB\") if loops==1 else \"newB\"
 ver=None if seed==0 else 3
 return summ(seed,w,ver),[{\"index\":0,\"stem\":\"Canon_001_HR_crop_0\",\"psnr_y\":float(loops)}]
ns[\"load_unit\"]=load
got=committed_pd(\"unused\",(\"T\",1),(\"T\",2),\"realtext\",[0,1],1,\"adain\",None,[\"psnr_y\"])
print(\"mixed-version collected ids:\",got[3],got[4])
try: ns[\"check_identities\"](\"mixed versions\",(\"T\",1),(\"T\",2),got[3],got[4],True); print(\"mixed-version seed conflict: RETURNED\")
except E as e: print(\"mixed-version seed conflict: RAISED\",e)'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
cross-dataset/pool masking: RAISED T: 1->2 passes: a side mixes checkpoints across seeds/datasets (2 and 1 known identities)
mixed-version collected ids: {('newB', 'j'), ('oldA', 'j')} {('newB', 'j')}
mixed-version seed conflict: RAISED mixed versions: a side mixes checkpoints across seeds/datasets (2 and 1 known identities)

exec
/bin/bash -lc "PYTHONPATH=/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages /home/cvlab20/anaconda3/envs/vbench/bin/python -m pytest -q tests/test_eval_mech.py -k 'analyze or override'" in /tmp/loopedvosr-f3dab74-review
 exited 2 in 4375ms:

==================================== ERRORS ====================================
___________________ ERROR collecting tests/test_eval_mech.py ___________________
ImportError while importing test module '/tmp/loopedvosr-f3dab74-review/tests/test_eval_mech.py'.
Hint: make sure your test modules/packages have valid Python names.
Traceback:
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/importlib/__init__.py:126: in import_module
    return _bootstrap._gcd_import(name[level:], package, level)
tests/test_eval_mech.py:21: in <module>
    from looped_eval import pipeline as P  # noqa: E402
looped_eval/pipeline.py:32: in <module>
    import inference_vosr_onestep as ref  # noqa: E402  (released helpers; sets a cwd-relative hub dir)
inference_vosr_onestep.py:24: in <module>
    from models.light_decoder import LightDecoder
models/light_decoder.py:24: in <module>
    from diffusers.models.unets.unet_2d_blocks import UpDecoderBlock2D, UNetMidBlock2D
E   ModuleNotFoundError: No module named 'diffusers'
=========================== short test summary info ============================
ERROR tests/test_eval_mech.py
!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
1 error in 3.30s

exec
/bin/bash -lc "/home/cvlab20/anaconda3/envs/mgld-vsr/bin/python -c 'import pytest,diffusers,safetensors,torch; print(torch.__version__,pytest.__version__,diffusers.__version__)'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 0ms:
Traceback (most recent call last):
  File "<string>", line 1, in <module>
ModuleNotFoundError: No module named 'pytest'

exec
/bin/bash -lc "PYTHONPATH=/home/cvlab20/anaconda3/envs/mgld-vsr/lib/python3.10/site-packages:/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages /home/cvlab20/anaconda3/envs/vbench/bin/python -m pytest -q tests/test_eval_mech.py -k 'analyze or override'" in /tmp/loopedvosr-f3dab74-review
 exited 2 in 4915ms:

==================================== ERRORS ====================================
___________________ ERROR collecting tests/test_eval_mech.py ___________________
ImportError while importing test module '/tmp/loopedvosr-f3dab74-review/tests/test_eval_mech.py'.
Hint: make sure your test modules/packages have valid Python names.
Traceback:
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/importlib/__init__.py:126: in import_module
    return _bootstrap._gcd_import(name[level:], package, level)
tests/test_eval_mech.py:21: in <module>
    from looped_eval import pipeline as P  # noqa: E402
looped_eval/pipeline.py:32: in <module>
    import inference_vosr_onestep as ref  # noqa: E402  (released helpers; sets a cwd-relative hub dir)
inference_vosr_onestep.py:24: in <module>
    from models.light_decoder import LightDecoder
models/light_decoder.py:24: in <module>
    from diffusers.models.unets.unet_2d_blocks import UpDecoderBlock2D, UNetMidBlock2D
E   ModuleNotFoundError: No module named 'diffusers'
=========================== short test summary info ============================
ERROR tests/test_eval_mech.py
!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
1 error in 3.31s

exec
/bin/bash -lc "ls -d /home/cvlab20/anaconda3/envs/mgld-vsr/lib/python*/site-packages /home/cvlab20/anaconda3/envs/pho_tair/lib/python*/site-packages /home/cvlab20/anaconda3/envs/vbench/lib/python*/site-packages && /home/cvlab20/anaconda3/envs/mgld-vsr/bin/python -c 'import sys; print(sys.version); import diffusers,safetensors; print(diffusers.__file__)'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 0ms:
/home/cvlab20/anaconda3/envs/mgld-vsr/lib/python3.9/site-packages
/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.1/site-packages
/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages
/home/cvlab20/anaconda3/envs/vbench/lib/python3.1/site-packages
/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages
Traceback (most recent call last):
  File "<string>", line 1, in <module>
3.9.25 (main, Nov  3 2025, 22:33:05) 
[GCC 11.2.0]
ModuleNotFoundError: No module named 'diffusers'

codex
### DG-01 — RESOLVED

At `f3dab74`, known identities are stripped of `None` and validated before the unverified-unit override is considered ([looped_eval/analyze.py](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/analyze.py:161)). Multiple known identities on either side raise at lines 162–164; differing known identities for a same-tag transition raise at lines 165–166. Only afterward can unidentified units be admitted and marked unverified at lines 167–172.

Executing the committed blob directly confirmed:

- `{None, A}` versus `{B}` for the same tag raises with and without the override.
- `{None, A, C}` on one side raises with and without the override.
- `{A}` versus control `{None, B, C}` raises with and without the override.
- Conflicting identities across pooled SA-Text levels raise with and without the override.
- The parent implementation returns `False` for the first case with the override, confirming the regression test is effective.

No remaining masking path found:

- Identities are gathered across every requested seed at lines 119–120.
- Dataset identity sets are unioned before any dataset or pooled result is emitted at lines 179–187.
- A synthetic conflict in a dataset containing no selected metric still raised, so metric filtering cannot mask it.
- SA-Text pooling occurs only after that global validation at lines 196–208.
- Control comparisons require one known identity per side; different identities between control and experiment remain correctly permitted.
- Manifest version is irrelevant to identity: old and new manifested units use the same hash tuple at lines 55–58. Mixed-version conflicting hashes raised; manifestless units remain explicitly unverified.

### Regressions

None. Numeric comparisons and bootstrap behavior are untouched. Fully verified comparisons retain their prior behavior, while consistent manifestless mixtures remain accepted only under the override and return `identity_verified: false`.

### New issues

None.

G2D-R3-VERDICT-Y2F5: PASS
tokens used
56,103
### DG-01 — RESOLVED

At `f3dab74`, known identities are stripped of `None` and validated before the unverified-unit override is considered ([looped_eval/analyze.py](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/analyze.py:161)). Multiple known identities on either side raise at lines 162–164; differing known identities for a same-tag transition raise at lines 165–166. Only afterward can unidentified units be admitted and marked unverified at lines 167–172.

Executing the committed blob directly confirmed:

- `{None, A}` versus `{B}` for the same tag raises with and without the override.
- `{None, A, C}` on one side raises with and without the override.
- `{A}` versus control `{None, B, C}` raises with and without the override.
- Conflicting identities across pooled SA-Text levels raise with and without the override.
- The parent implementation returns `False` for the first case with the override, confirming the regression test is effective.

No remaining masking path found:

- Identities are gathered across every requested seed at lines 119–120.
- Dataset identity sets are unioned before any dataset or pooled result is emitted at lines 179–187.
- A synthetic conflict in a dataset containing no selected metric still raised, so metric filtering cannot mask it.
- SA-Text pooling occurs only after that global validation at lines 196–208.
- Control comparisons require one known identity per side; different identities between control and experiment remain correctly permitted.
- Manifest version is irrelevant to identity: old and new manifested units use the same hash tuple at lines 55–58. Mixed-version conflicting hashes raised; manifestless units remain explicitly unverified.

### Regressions

None. Numeric comparisons and bootstrap behavior are untouched. Fully verified comparisons retain their prior behavior, while consistent manifestless mixtures remain accepted only under the override and return `identity_verified: false`.

### New issues

None.

G2D-R3-VERDICT-Y2F5: PASS
