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
         'dataset': dataset, 'pairs_sha256': pairs_fingerprint(pairs, scale), 'n_images': len(pairs),
         'scale': scale, 'limit': a.limit, 'seed': seed, 'n_steps': n_steps, 'n_loops': n_loops,
         'color_fix': cf, 'metrics': EVERY_SEED + (FIRST_SEED_ONLY if seed == a.nr_extra_seed else []),
-        'diagnostics': bool(a.diagnostics and n_loops > 1), 'noise': NOISE_DOC.strip(),
+        'diagnostics': DIAGNOSTICS_VERSION if (a.diagnostics and n_loops > 1) else False,
+        'pixel_diagnostics': a.pixel_diagnostics if (a.diagnostics and n_loops > 1) else 0,
+        'noise': NOISE_DOC.strip(),
         'batch_size': a.batch_size, 'save_images': a.save_images if seed == 0 else 0,
+        'backbone_check': a.backbone_check,  # recorded, not compared (does not change outputs)
     }
 
 
 def unit_done(out_base, name, manifest, accept_legacy=False):
     """False if not finished; True if finished with this manifest; raises on any mismatch."""
     path = os.path.join(out_base, name + '.summary.json')
     if not os.path.isfile(path):
         return False
     with open(path) as f:
         summary = json.load(f)
     old = summary.get('manifest')
     if old is None:
         if not accept_legacy:
             raise SystemExit(f'{path}: finished unit is legacy (no manifest); pass --accept_legacy '
                              f'to skip it, or use another --tag/--out_dir')
         print(f'skip legacy unit (no manifest): {path}')
         return True
     keys = COMPARED
     if 'manifest_version' not in old:  # version 1 (2026-12-11 ~20:25-20:45): no batch/save keys
         if not accept_legacy:
             raise SystemExit(f'{path}: finished unit has a version-1 manifest (save_images not '
                              f'recorded); pass --accept_legacy to skip it, or use another --tag/--out_dir')
         old = dict(old, batch_size=summary.get('batch_size'))
         keys = [k for k in COMPARED if k != 'save_images']
         print(f'skip version-1 unit (--accept_legacy; save_images not compared): {path}')
-    diff = [k for k in keys if old.get(k) != manifest.get(k)]
+    diff = [k for k in keys if old.get(k, MANIFEST_DEFAULTS.get(k)) != manifest.get(k)]
     if diff:
         raise SystemExit(f'{path}: finished unit has a different manifest for {diff}; '
                          f'use another --tag/--out_dir (nothing was skipped or overwritten)')
     return True
 
 
 def check_finite(name, values):
     bad = [v for v in values if not math.isfinite(v)]
     if bad:
         raise ValueError(f'non-finite {name} values {bad[:5]}: unit not recorded')
 
 
+def diagnostic_records(pipe, a, dataset, batch, idx, diag, hq_u8):
+    """Per-image loop diagnostics (looped_eval.mech) for one batch: rel_dh/rel_du, latent-space
+    correction stats vs the GT latent, feedback/anchor ratio (with text/non-text split on annotated
+    datasets) and, for images with index < --pixel_diagnostics, pixel-space correction stats."""
+    B = len(batch)
+    z_gt = pipe.encode_hq(hq_u8)
+    inst = instances_for(dataset, [p[0] for p in batch])
+    masks = [polygon_mask(i, hq_u8[0].shape[0]) for i in inst] if inst is not None else None
+    cov = None
+    if masks is not None:
+        grid = int(round(diag['rho'][0][0].shape[1] ** 0.5))
+        cov = np.stack([token_coverage(m, grid).ravel() for m in masks])
+    recs = per_image_records(diag, z_gt, cov)
+    for k in range(B):
+        recs[k]['rel_dh'] = [s[k] for s in diag['rel_dh']]  # [n_steps][K-1]
+        recs[k]['rel_du'] = [s[k] for s in diag['rel_du']]
+    sel = [k for k in range(B) if idx[k] < a.pixel_diagnostics]
+    if sel:
+        gt = torch.from_numpy(np.stack([hq_u8[k] for k in sel])).permute(0, 3, 1, 2).double() / 255.0
+        tm = torch.from_numpy(np.stack([masks[k] for k in sel]))[:, None].double() if masks is not None else None
+        for z_hat in diag['z_hat']:  # per sampling step
+            dec = [(pipe.decode(zk[sel].to(pipe.device)) * 0.5 + 0.5).double().cpu() for zk in z_hat]
+            for j, px in zip(sel, pixel_records(dec, gt, tm)):
+                recs[j].setdefault('pixel', []).append(px)
+    check_finite('diagnostic', flat_values(recs))
+    return recs
+
+
 def mean(xs):
     return float(np.mean(xs)) if len(xs) else None
 
70:| RealSR | 25.42 | 0.7220 | 0.2856 | 0.2110 | 69.78 |
72:| ScreenSR | 21.94 | 0.6142 | 0.2198 | 0.1405 | 71.93 |
168:- **Benchmarks:** RealSR, LSDIR-val (250 images) and ScreenSR (130 pairs), ×4, 512² crops, no tiling, following VOSR's protocol.
185:- [ ] Whether RealSR, LSDIR-val and ScreenSR test sets and VOSR's metric code are available.
201:- LoopMR: arxiv.org/abs/2611.14947 (ID inferred from a link, not confirmed)
207:### 11.1 User decisions
209:- **Training data:** SA-Text train, 105,328 clean 512² crops at `/mnt/nvme1n1/unit_dataset/satext/train`. No stored low-quality inputs exist for this split. Low-quality inputs are synthesized on the fly with VOSR's own `RealESRGAN_degradation` and `params_realsr.yml`, unchanged.
210:- **Deciding benchmarks:** SA-Text test lv1, lv2, lv3 (1,000 pairs each: `satext_test_level_deg/lv{1,2,3}` 128² against `satext/test` 512²) and Real-Text (847 pairs, `real_text/{LQ,HQ}`), all under `/mnt/nvme1n1/unit_dataset`. Seven image metrics, no OCR metric.
211:- **Secondary benchmarks:** RealSR (`/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128`) and ScreenSR (`data/ScreenSR`). LSDIR-val is dropped: it is not on this machine.
240:- **Post-processing:** stage 0 runs the released student on RealSR with and without the wavelet colour fix, and with PSNR/SSIM on the Y channel and on RGB. The combination closest to section 4's RealSR row is locked for every later evaluation.
241:- **Reproduction tolerance:** RealSR PSNR within 0.3 dB, LPIPS within 0.01, MUSIQ within 1.0 of section 4. ScreenSR the same. Outside that, stop.
260:- **F2:** Real-Text has 847 pairs, not 849. My count had included the two directory entries. Fixed in 11.1.
264:Released `VOSR_0.5B_os`, seed 0, one step, through `eval_looped.py`. The pipeline is pixel-identical to the unmodified released script on 8 RealSR images (max difference 0).
268:| RealSR | Paper | 25.42 | 0.7220 | 0.2856 | 0.2110 | 69.78 |
269:| RealSR | light decoder, adain | 25.23 | 0.7196 | 0.2845 | 0.2088 | 69.78 |
270:| RealSR | light decoder, wavelet | 24.84 | 0.7117 | 0.2878 | 0.2106 | 69.91 |
271:| RealSR | light decoder, no fix | 24.44 | 0.7112 | 0.2862 | 0.2087 | 69.95 |
272:| ScreenSR | Paper | 21.94 | 0.6142 | 0.2198 | 0.1405 | 71.93 |
273:| ScreenSR | light decoder, adain | 21.89 | 0.6127 | 0.2216 | 0.1421 | 72.04 |
274:| ScreenSR | light decoder, wavelet | 21.88 | 0.6129 | 0.2155 | 0.1373 | 72.07 |
278:- **Notes:** the released script's default is wavelet, which leaves RealSR PSNR 0.58 dB low. ScreenSR is evaluated at scale 1 (its LR images are already 512²). VAE posterior sample versus mode makes no difference to 4 decimals.
312:### 11.10 Checkpoint retention (user ruling, 2026-12-11 20:55 KST)
316:- Evaluate only 1000-step checkpoints from now on. The step-500 checkpoints of `A_loop`, `A_c1` and `A_loop_rms` were evaluated (raw weights, 300 SA-Text lv2 images) before deletion.
318:### 11.11 Stage 0 results and the try-runs of 2026-12-11 (evening)
320:All numbers below: seed 0, one sampling step, adain, Y channel. The try-run rows are raw weights on the first 300 SA-Text lv2 images.
325:- **Item 2, more sampling steps:** worse on both sets. RealSR PSNR 25.23 / 24.28 / 22.45 and LPIPS 0.285 / 0.300 / 0.336 at 1 / 2 / 4 steps. ScreenSR PSNR 21.89 / 21.03 / 19.58.
326:- **Item 3, block probe:** the output forms in blocks 23–27 and is still changing at the last block. Block 26 has higher PSNR than the final block (+1.2 dB on SA-Text lv2) and worse LPIPS (+0.03). Ran with wavelet; rerun with adain.
327:- **Item 4, repeat or skip blocks 8–19 untrained:** repeating gives PSNR +0.27 dB, LPIPS +0.033, MUSIQ −12.9 on RealSR (smoothing). Skipping hurts every metric.
330:- **Baseline on the deciding sets (released student, full 1,000 images):** SA-Text lv1 PSNR 22.92 / LPIPS 0.2216 / MUSIQ 74.25; lv2 22.94 / 0.2467 / 74.08; lv3 21.87 / 0.3054 / 73.67. Real-Text not finished.
334:> **Superseded for the two loop rows (see 11.13).** A gradient bug meant the feedback layer was trained only on 2-pass steps in both looped runs. The control and released-student rows stand. The loop rows and the three loop bullets below are kept as a record of what was measured, not as evidence about looping.
349:- **Fine-tuning dominates:** 500 steps of set A on SA-Text gain 1.8 dB PSNR and 0.044 LPIPS over the released student and lose about 4 MUSIQ points.
363:### 11.12 Why the normalised loop is neutral, and what changes for the pilot (2026-12-11, 21:30 KST)
365:> **Partly superseded (see 11.13).** The layer sizes below were measured on runs where the feedback layer was updated on about a quarter of the steps only. The scale mismatch (state RMS 13 against 0.33) stands. The reading of the growth as optimizer noise and the 'neutral' label do not.
386:### 11.13 Gradient bug in the looped try-runs, and its fix (found 2026-12-11 22:37 KST)
396:### 11.14 Feedback-variant review and the Sunday runbook (written 2026-12-11 23:25 KST)
414:4. At every 1000-step checkpoint: `eval_looped.py` on raw and EMA weights with `--diagnostics`, plus the feedback layer's norm. Use the first 300 SA-Text lv2 images for tracking; the locked full protocol (four deciding sets, seeds 0 1 2) only at step 5000.
416:6. Rerun with reviewed code before quoting: `stage0/teacher_gap.py` (new default weak strength 0.1), `stage0/block_probe.py` (adain), the released student on Real-Text.
419:### 11.15 Repository (2026-12-12)
427:### 11.16 External design review (Astra) and what it changes (2026-12-12)
436:- Statistics: average over the three noise seeds within an image, then bootstrap over source images (several crops share one source image; SA-Text lv1–3 are the same crops at three levels). This does not cover training-run variance.

exec
/bin/bash -lc 'rg -n "DG-0[1-7]|Verified correct|Regressions|G2D-R1" project/reviews/gate2_diag_r1_out.md && git show --stat --oneline 4a68425 && git show --format=fuller --no-ext-diff --find-renames --find-copies --unified=45 4a68425 -- eval_looped.py looped_eval/analyze.py looped_eval/mech.py looped_eval/pipeline.py tests/test_eval_mech.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
37:Quote file:line at the commit. No style or naming remarks. For each finding: id (DG-01, ...), severity (BLOCKER = wrong numbers or an invalid comparison; MAJOR = likely to mislead or fail in a real run; MINOR = worth fixing, does not change conclusions), evidence, a concrete failure scenario, and the smallest fix. Most severe first. Under "Verified correct", one line each for the important things you checked. Under "Regressions against previously passed behaviour" say "none" or list them.
39:Finish with a final line that begins with the token `G2D-R1-VERDICT-R8T2:` followed by a space and exactly one word, PASS or FINDINGS.
1793:   290	- Round 1: no blockers. Verified correct: loop semantics and gradient paths, default path bit-identical to upstream, loop-count plumbing, set A/B/C conventions, sampler isolation, EMA, all seven configs.
3935:2. Regressions from this round only (pixels, metric values, resume behaviour).
3938:Format: one block per item with status and evidence; then "Regressions" and "New issues" (say "none" if none). Finish with a final line that begins with the token `G2E-R4-VERDICT-Q9L2:` followed by a space and exactly one word, PASS or FINDINGS. PASS means EV-01, EV-06 and EV-R3-01 are RESOLVED and there are no new BLOCKER/MAJOR issues.
5843:Verify every claim against the code on disk; quote file:line. Do not report style, naming, or refactoring suggestions. For each finding give: id (EV-01, ...), severity (BLOCKER = wrong numbers or an invalid comparison; MAJOR = likely to mislead or fail in a real run; MINOR = worth fixing, does not change conclusions), evidence (file:line and what the code does), a concrete failure scenario (inputs/state -> wrong result), and the smallest fix. Most severe first. Under "Verified correct" list, one line each, the important things you checked and found right.
6089:2. Regressions: did any fix change the pixels or metric values the evaluator produces for the same inputs, break resume for legitimately finished units, or make the manifest comparison fail spuriously (e.g. on absolute-vs-relative paths, symlinked checkpoint paths, mtime changes, key ordering, float formatting)? Can the manifest check be bypassed silently?
6092:Format: one block per finding id with status and evidence; then "Regressions" and "New issues" (say "none" if none). Finish with a final line that begins with the token `G2E-R2-VERDICT-H3N7:` followed by a space and exactly one word, PASS or FINDINGS. PASS means every round-1 item is RESOLVED (EV-03 either resolved or the rebuttal accepted) and there are no new BLOCKER/MAJOR issues.
6317:  7843	## Verified correct
6387:2. Regressions from this round only: any change to pixels or metric values for the same inputs; any way a legitimately finished unit is now refused spuriously; any way a unit produced from a DIFFERENT checkpoint, dataset list or output-affecting option is now accepted (the version-1 path deserves particular attention: can a version-1 or manifest-less summary be mistaken for a match?).
6390:Format: one block per finding id with status and evidence; then "Regressions" and "New issues" (say "none" if none). Finish with a final line that begins with the token `G2E-R3-VERDICT-B2K5:` followed by a space and exactly one word, PASS or FINDINGS. PASS means EV-01, EV-04 and EV-06 are RESOLVED and there are no new BLOCKER/MAJOR issues.
6725:/bin/bash -lc 'for f in /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r{1,2,3}_out.md; do echo "$f"; rg -n "''^EV-|''^Regressions|''^New issues|''^G2E-|''^## Final|RESOLVED|PARTIAL|NOT RESOLVED" "$f" | tail -80; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
6732:30:Format: one block per finding id with status and evidence; then "Regressions" and "New issues" (say "none" if none). Finish with a final line that begins with the token `G2E-R2-VERDICT-H3N7:` followed by a space and exactly one word, PASS or FINDINGS. PASS means every round-1 item is RESOLVED (EV-03 either resolved or the rebuttal accepted) and there are no new BLOCKER/MAJOR issues.
6751:28:Format: one block per finding id with status and evidence; then "Regressions" and "New issues" (say "none" if none). Finish with a final line that begins with the token `G2E-R3-VERDICT-B2K5:` followed by a space and exactly one word, PASS or FINDINGS. PASS means EV-01, EV-04 and EV-06 are RESOLVED and there are no new BLOCKER/MAJOR issues.
6753:1851:Format: one block per finding id with status and evidence; then "Regressions" and "New issues" (say "none" if none). Finish with a final line that begins with the token `G2E-R2-VERDICT-H3N7:` followed by a space and exactly one word, PASS or FINDINGS. PASS means every round-1 item is RESOLVED (EV-03 either resolved or the rebuttal accepted) and there are no new BLOCKER/MAJOR issues.
6768:2268:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md:30:Format: one block per finding id with status and evidence; then "Regressions" and "New issues" (say "none" if none). Finish with a final line that begins with the token `G2E-R2-VERDICT-H3N7:` followed by a space and exactly one word, PASS or FINDINGS. PASS means every round-1 item is RESOLVED (EV-03 either resolved or the rebuttal accepted) and there are no new BLOCKER/MAJOR issues.
6853:### Regressions
6902:### Regressions
7008:## Regressions
7089:## Regressions
8105:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-2172-## Regressions
8113:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-2253-## Regressions
8168:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-2999-## Regressions
8176:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-3080-## Regressions
8549:### Regressions
8578:### Regressions
8613:3. Regressions: values, RNG, default-path identity, zero-init equivalence, memory or recompilation risks that could fail a real run (the looped model now clears the cache on every gradient call).
8617:Format: FB-01 status with evidence; "Control"; "Regressions"; "Tests"; "New issues" (say "none" where there are none). Finish with a final line that begins with the token `G2F-R3-VERDICT-D4M6:` followed by a space and exactly one word, PASS or FINDINGS. PASS means FB-01 is RESOLVED and there are no new BLOCKER/MAJOR issues.
8690:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:35:Format: FB-01 status with evidence; "Regressions"; "Tests"; "New issues" (say "none" where there are none). Finish with a final line that begins with the token `G2F-R2-VERDICT-W7J4:` followed by a space and exactly one word, PASS or FINDINGS. PASS means FB-01 is RESOLVED and there are no new BLOCKER/MAJOR issues.
8717:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:1332:Quote file:line. No style, naming or refactoring remarks. For each finding: id (FB-01, ...), severity (BLOCKER = wrong numbers or a broken arm; MAJOR = likely to mislead or fail in a real run; MINOR = worth fixing, does not change conclusions), evidence, a concrete failure scenario, and the smallest fix. Most severe first. Under "Verified correct", one line each for the important things you checked and found right. Under "Regressions against previously passed behaviour" say "none" or list them.
8785:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:36:Quote file:line. No style, naming or refactoring remarks. For each finding: id (FB-01, ...), severity (BLOCKER = wrong numbers or a broken arm; MAJOR = likely to mislead or fail in a real run; MINOR = worth fixing, does not change conclusions), evidence, a concrete failure scenario, and the smallest fix. Most severe first. Under "Verified correct", one line each for the important things you checked and found right. Under "Regressions against previously passed behaviour" say "none" or list them.
8856:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:8443:36:Quote file:line. No style, naming or refactoring remarks. For each finding: id (FB-01, ...), severity (BLOCKER = wrong numbers or a broken arm; MAJOR = likely to mislead or fail in a real run; MINOR = worth fixing, does not change conclusions), evidence, a concrete failure scenario, and the smallest fix. Most severe first. Under "Verified correct", one line each for the important things you checked and found right. Under "Regressions against previously passed behaviour" say "none" or list them.
9396:## Regressions
9462:## Regressions
12692:## Regressions
14890:## Regressions
14950:## Regressions
19475:2. Regressions from this round only (pixels, metric values, resume behaviour).
19478:Format: one block per item with status and evidence; then "Regressions" and "New issues" (say "none" if none). Finish with a final line that begins with the token `G2E-R4-VERDICT-Q9L2:` followed by a space and exactly one word, PASS or FINDINGS. PASS means EV-01, EV-06 and EV-R3-01 are RESOLVED and there are no new BLOCKER/MAJOR issues.
20557:### DG-01 — BLOCKER — “Same-checkpoint” comparisons do not verify checkpoint identity
20565:### DG-02 — BLOCKER — Real-Text source clusters are split into hundreds of false independent clusters
20580:### DG-03 — MAJOR — Early multi-step diagnostics are not clean-latent estimates
20588:### DG-04 — MAJOR — Required latent text/non-text correction statistics are absent
20596:### DG-05 — MINOR — Annotation inputs are absent from the resume manifest
20604:### DG-06 — MINOR — Replay equality can pass on truncated or empty lists
20612:### DG-07 — MINOR — Exact-and-unchanged estimates are recorded as defined zero gain
20620:## Verified correct
20628:- Metric orientation, seed averaging before bootstrap, percentile calculation, and SA-Text cross-level pooling are correct apart from DG-01/DG-02.
20633:## Regressions against previously passed behaviour
20637:G2D-R1-VERDICT-R8T2: FINDINGS
20644:### DG-01 — BLOCKER — “Same-checkpoint” comparisons do not verify checkpoint identity
20652:### DG-02 — BLOCKER — Real-Text source clusters are split into hundreds of false independent clusters
20667:### DG-03 — MAJOR — Early multi-step diagnostics are not clean-latent estimates
20675:### DG-04 — MAJOR — Required latent text/non-text correction statistics are absent
20683:### DG-05 — MINOR — Annotation inputs are absent from the resume manifest
20691:### DG-06 — MINOR — Replay equality can pass on truncated or empty lists
20699:### DG-07 — MINOR — Exact-and-unchanged estimates are recorded as defined zero gain
20707:## Verified correct
20715:- Metric orientation, seed averaging before bootstrap, percentile calculation, and SA-Text cross-level pooling are correct apart from DG-01/DG-02.
20720:## Regressions against previously passed behaviour
20724:G2D-R1-VERDICT-R8T2: FINDINGS
4a68425 Diagnostics review round 1: checkpoint identity, source clustering, one-step only, latent text split
 eval_looped.py          |  33 ++++++----
 looped_eval/analyze.py  |  85 +++++++++++++++++++------
 looped_eval/mech.py     |  49 ++++++++------
 looped_eval/pipeline.py |  22 +++++--
 tests/test_eval_mech.py | 165 +++++++++++++++++++++++++++++++++++++++++-------
 5 files changed, 278 insertions(+), 76 deletions(-)
commit 4a68425ce2bbce4b057407750a7ab8a2383c691b
Author:     paulcho98 <paul.hyunbin@gmail.com>
AuthorDate: Sat Dec 12 13:36:23 2026 +0900
Commit:     paulcho98 <paul.hyunbin@gmail.com>
CommitDate: Sat Dec 12 13:36:23 2026 +0900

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

diff --git a/eval_looped.py b/eval_looped.py
index f7995d0..f520ca3 100644
--- a/eval_looped.py
+++ b/eval_looped.py
@@ -1,240 +1,251 @@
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
 
 from looped_eval.pipeline import Pipeline, resolve_checkpoint, to_uint8, color_fix, COLOR_FIXES, backbone_check
 from looped_eval.data import DATASETS, dataset_pairs
 from looped_eval.noise import batch_noise, __doc__ as NOISE_DOC
 from looped_eval.metrics import Metrics, EVERY_SEED, FIRST_SEED_ONLY
 from looped_eval.mech import per_image_records, pixel_records, flat_values, mean_structure
-from looped_eval.text_regions import instances_for, polygon_mask, token_coverage
+from looped_eval.text_regions import ANNOTATIONS, instances_for, polygon_mask, token_coverage
 
 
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
-            'batch_size', 'save_images', 'pixel_diagnostics']
+            'batch_size', 'save_images', 'pixel_diagnostics', 'annotations_sha256']
 # Value assumed for a compared key that an older manifest does not have.
-MANIFEST_DEFAULTS = {'pixel_diagnostics': 0}
+MANIFEST_DEFAULTS = {'pixel_diagnostics': 0, 'annotations_sha256': None}
 # 'diagnostics' in the manifest: False, or the version of the diagnostic record set. Version 1
-# (recorded as True) had rel_dh/rel_du only; version 2 adds looped_eval.mech's records, so a
-# version-1 unit asked for again with --diagnostics fails loudly instead of being skipped.
-DIAGNOSTICS_VERSION = 2
+# (recorded as True) had rel_dh/rel_du only; version 2 added looped_eval.mech's records; version 3
+# splits the latent correction statistics into all/text/nontext. A unit of an older version asked
+# for again with --diagnostics fails loudly instead of being skipped.
+DIAGNOSTICS_VERSION = 3
 
 
 def unit_manifest(a, weight_path, args_json, dataset, pairs, scale, seed, n_steps, n_loops, cf):
     """Everything that determines a unit's recorded numbers and outputs."""
     return {
         'manifest_version': MANIFEST_VERSION,
         'weights': os.path.realpath(weight_path), 'weights_sha256': file_sha256(weight_path),
         'args_json': os.path.realpath(args_json), 'args_json_sha256': file_sha256(args_json),
         'dataset': dataset, 'pairs_sha256': pairs_fingerprint(pairs, scale), 'n_images': len(pairs),
         'scale': scale, 'limit': a.limit, 'seed': seed, 'n_steps': n_steps, 'n_loops': n_loops,
         'color_fix': cf, 'metrics': EVERY_SEED + (FIRST_SEED_ONLY if seed == a.nr_extra_seed else []),
         'diagnostics': DIAGNOSTICS_VERSION if (a.diagnostics and n_loops > 1) else False,
         'pixel_diagnostics': a.pixel_diagnostics if (a.diagnostics and n_loops > 1) else 0,
+        # text regions used by the diagnostics: corrected annotations must not be silently skipped
+        'annotations_sha256': (file_sha256(ANNOTATIONS[dataset]) if (a.diagnostics and n_loops > 1
+                                                                       and dataset in ANNOTATIONS) else None),
         'noise': NOISE_DOC.strip(),
         'batch_size': a.batch_size, 'save_images': a.save_images if seed == 0 else 0,
         'backbone_check': a.backbone_check,  # recorded, not compared (does not change outputs)
     }
 
 
 def unit_done(out_base, name, manifest, accept_legacy=False):
     """False if not finished; True if finished with this manifest; raises on any mismatch."""
     path = os.path.join(out_base, name + '.summary.json')
     if not os.path.isfile(path):
         return False
     with open(path) as f:
         summary = json.load(f)
     old = summary.get('manifest')
     if old is None:
         if not accept_legacy:
             raise SystemExit(f'{path}: finished unit is legacy (no manifest); pass --accept_legacy '
                              f'to skip it, or use another --tag/--out_dir')
         print(f'skip legacy unit (no manifest): {path}')
         return True
     keys = COMPARED
     if 'manifest_version' not in old:  # version 1 (2026-12-11 ~20:25-20:45): no batch/save keys
         if not accept_legacy:
             raise SystemExit(f'{path}: finished unit has a version-1 manifest (save_images not '
                              f'recorded); pass --accept_legacy to skip it, or use another --tag/--out_dir')
         old = dict(old, batch_size=summary.get('batch_size'))
         keys = [k for k in COMPARED if k != 'save_images']
         print(f'skip version-1 unit (--accept_legacy; save_images not compared): {path}')
     diff = [k for k in keys if old.get(k, MANIFEST_DEFAULTS.get(k)) != manifest.get(k)]
     if diff:
         raise SystemExit(f'{path}: finished unit has a different manifest for {diff}; '
                          f'use another --tag/--out_dir (nothing was skipped or overwritten)')
     return True
 
 
 def check_finite(name, values):
     bad = [v for v in values if not math.isfinite(v)]
     if bad:
         raise ValueError(f'non-finite {name} values {bad[:5]}: unit not recorded')
 
 
 def diagnostic_records(pipe, a, dataset, batch, idx, diag, hq_u8):
-    """Per-image loop diagnostics (looped_eval.mech) for one batch: rel_dh/rel_du, latent-space
-    correction stats vs the GT latent, feedback/anchor ratio (with text/non-text split on annotated
-    datasets) and, for images with index < --pixel_diagnostics, pixel-space correction stats."""
+    """Per-image loop diagnostics (looped_eval.mech) for one batch (one sampling step): rel_dh/rel_du,
+    latent-space correction stats vs the GT latent and feedback/anchor ratio (both with text/non-text
+    splits on annotated datasets) and, for images with index < --pixel_diagnostics, pixel-space
+    correction stats."""
     B = len(batch)
     z_gt = pipe.encode_hq(hq_u8)
     inst = instances_for(dataset, [p[0] for p in batch])
     masks = [polygon_mask(i, hq_u8[0].shape[0]) for i in inst] if inst is not None else None
-    cov = None
+    assert len(diag['z_hat']) == 1, 'diagnostics are defined for one sampling step only'
+    cov = lat_cov = None
     if masks is not None:
         grid = int(round(diag['rho'][0][0].shape[1] ** 0.5))
         cov = np.stack([token_coverage(m, grid).ravel() for m in masks])
-    recs = per_image_records(diag, z_gt, cov)
+        lat_cov = np.stack([token_coverage(m, z_gt.shape[-1]) for m in masks])  # (B, h, w) latent cells
+    recs = per_image_records(diag, z_gt, cov, lat_cov)
     for k in range(B):
         recs[k]['rel_dh'] = [s[k] for s in diag['rel_dh']]  # [n_steps][K-1]
         recs[k]['rel_du'] = [s[k] for s in diag['rel_du']]
     sel = [k for k in range(B) if idx[k] < a.pixel_diagnostics]
     if sel:
         gt = torch.from_numpy(np.stack([hq_u8[k] for k in sel])).permute(0, 3, 1, 2).double() / 255.0
         tm = torch.from_numpy(np.stack([masks[k] for k in sel]))[:, None].double() if masks is not None else None
         for z_hat in diag['z_hat']:  # per sampling step
             dec = [(pipe.decode(zk[sel].to(pipe.device)) * 0.5 + 0.5).double().cpu() for zk in z_hat]
             for j, px in zip(sel, pixel_records(dec, gt, tm)):
                 recs[j].setdefault('pixel', []).append(px)
     check_finite('diagnostic', flat_values(recs))
     return recs
 
 
 def mean(xs):
     return float(np.mean(xs)) if len(xs) else None
 
 
 def parse():
     p = argparse.ArgumentParser()
     p.add_argument('--ckpt', required=True, help='released ckpt dir or a training run dir')
     p.add_argument('--step', type=int, default=None, help='checkpoint step (run dirs only)')
     p.add_argument('--weights', choices=['ema', 'raw'], default='ema')
     p.add_argument('--tag', default=None, help='override the checkpoint tag used in output paths')
     p.add_argument('--datasets', nargs='+', default=['realsr', 'screensr'], choices=sorted(DATASETS))
     p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
     p.add_argument('--n_steps', nargs='+', type=int, default=[1])
     p.add_argument('--n_loops', nargs='+', type=int, default=[1])
     p.add_argument('--color_fix', nargs='+', default=['adain'], choices=COLOR_FIXES,
                    help='adain is the locked protocol (plan 11.4, stage 0 item 1)')
     p.add_argument('--out_dir', default='/mnt/sdf/hyunbin/LoopedVOSR/eval')
     p.add_argument('--batch_size', type=int, default=8)
     p.add_argument('--device', default='cuda')
     p.add_argument('--save_images', type=int, default=16, help='save first N outputs per unit (seed 0 only)')
     p.add_argument('--nr_extra_seed', type=int, default=None,
                    help='NIQE and MANIQA are computed only for this seed; default: first of --seeds; '
                         '-1: never; any other value must be in --seeds')
     p.add_argument('--diagnostics', action='store_true',
                    help='looped ckpts, n_loops > 1: per-pass change, latent correction stats vs the GT latent, '
                         'feedback/anchor ratio (looped_eval.mech)')
     p.add_argument('--pixel_diagnostics', type=int, default=0,
                    help='with --diagnostics: decoded pixel-space correction stats for the first N images')
     p.add_argument('--assert_same_backbone', default=None, metavar='CONTROL_CKPT',
                    help='fail unless every non-feedback tensor equals this checkpoint\'s bit for bit')
     p.add_argument('--backbone_step', type=int, default=None, help='step of --assert_same_backbone (run dirs)')
     p.add_argument('--backbone_weights', choices=['ema', 'raw'], default='ema')
     p.add_argument('--limit', type=int, default=None, help='first N images only (debug/cross-check)')
     p.add_argument('--accept_legacy', action='store_true',
                    help='skip finished units that have no manifest instead of failing')
     a = p.parse_args()
     a.backbone_check = None
     if a.pixel_diagnostics and not a.diagnostics:
         p.error('--pixel_diagnostics needs --diagnostics')
+    if a.diagnostics and any(n != 1 for n in a.n_steps):
+        # with r = t_next > 0 the model's output is not a clean-latent estimate, so the correction
+        # statistics against the GT would be mislabelled: diagnostics are one-step only
+        p.error('--diagnostics needs --n_steps 1')
     if any(s < 0 for s in a.seeds):
         p.error(f'--seeds must be >= 0, got {a.seeds}')
     if a.nr_extra_seed is None:
         a.nr_extra_seed = a.seeds[0]
     elif a.nr_extra_seed != -1 and a.nr_extra_seed not in a.seeds:
         p.error(f'--nr_extra_seed {a.nr_extra_seed} is not in --seeds {a.seeds}')
     return a
 
 
 def run_config(pipe, metrics, a, tag, dataset, pairs, scale, seed, n_steps, n_loops, cfs, manifests):
     out_base = os.path.join(a.out_dir, tag, dataset)
     names = {cf: unit_name(seed, n_steps, n_loops, cf, a.limit) for cf in cfs}
     metric_names = EVERY_SEED + (FIRST_SEED_ONLY if seed == a.nr_extra_seed else [])
     rows = {cf: [] for cf in cfs}
     diag_recs = []
     t_model, t_model_warm, peak = 0.0, 0.0, 0
     resident = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
     for b0 in range(0, len(pairs), a.batch_size):
         batch = pairs[b0:b0 + a.batch_size]
         idx = list(range(b0, b0 + len(batch)))
         if torch.cuda.is_available():
             torch.cuda.synchronize()
             torch.cuda.reset_peak_memory_stats()
         t0 = time.perf_counter()
         inputs = pipe.load_inputs([p[1] for p in batch], scale)
         lq_latent, z_fea = pipe.encode(inputs)
         noise = batch_noise(seed, idx, lq_latent.shape[1:])
         latent, diag = pipe.sample(lq_latent, z_fea, noise, n_steps, n_loops, a.diagnostics)
         sr_u8 = to_uint8(pipe.decode(latent))
         if torch.cuda.is_available():
             torch.cuda.synchronize()
             peak = max(peak, torch.cuda.max_memory_allocated())
         dt = time.perf_counter() - t0
         t_model += dt
         if b0 > 0:
             t_model_warm += dt
         hq_u8 = [np.asarray(Image.open(p[2]).convert('RGB')) for p in batch]
         recs = diagnostic_records(pipe, a, dataset, batch, idx, diag, hq_u8) if diag else None
         if recs:
             diag_recs.extend(recs)
         for cf in cfs:
             fixed = [color_fix(sr, inp, cf) for sr, inp in zip(sr_u8, inputs)]
             assert all(f.shape == h.shape for f, h in zip(fixed, hq_u8)), 'SR/HQ size mismatch'
             sc = metrics(fixed, hq_u8, metric_names)
             for m in metric_names:
diff --git a/looped_eval/analyze.py b/looped_eval/analyze.py
index fe42cfc..8eb71e9 100644
--- a/looped_eval/analyze.py
+++ b/looped_eval/analyze.py
@@ -1,196 +1,245 @@
 """Paired gains between finished evaluation units, with a cluster bootstrap over source images.
 
 For a metric Q oriented so that higher is better (LPIPS, DISTS, NIQE are negated), image i and seed s:
   d_{i,s} = Q(B) - Q(A)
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
 """
 import argparse
 import json
 import os
 import re
 
 import numpy as np
 
 LOWER_IS_BETTER = {'lpips', 'dists', 'niqe'}
 DEFAULT_METRICS = ['psnr_y', 'ssim_y', 'lpips', 'dists', 'musiq', 'niqe', 'maniqa']
 DEFAULT_TRANSITIONS = ['1-2', '2-4', '4-8', '8-16', '1-4']
 PAIR_FIELDS = ('dataset', 'seed', 'n_steps', 'color_fix', 'limit', 'n_images')
 
 
 class PairingError(ValueError):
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
-    """side = (tag, n_loops). Returns (stems, {metric: (n_images,) seed-averaged d_i}, seeds_used) or
-    None if either side has no finished unit for any seed. Raises PairingError on disagreement."""
+    """side = (tag, n_loops). Returns (stems, {metric: (n_images,) seed-averaged d_i}, seeds_used,
+    identities of side A, identities of side B) or None if either side has no finished unit for any
+    seed. Raises PairingError on disagreement."""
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
+    ids_a = {identity(units[s][0][0]) for s in seeds}
+    ids_b = {identity(units[s][1][0]) for s in seeds}
     # average over the seeds where the metric exists (NIQE/MANIQA: first seed only)
-    return stems, {m: np.mean(v, axis=0) for m, v in d.items()}, {m: len(v) for m, v in d.items()}
+    return stems, {m: np.mean(v, axis=0) for m, v in d.items()}, {m: len(v) for m, v in d.items()}, ids_a, ids_b
 
 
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
                     c.extend(clusters)
         levels = [ds for ds in a.datasets if ds.startswith('satext_')]
         if len(levels) > 1:
             for m, (v, c) in pooled.items():
                 n_levels = sum(1 for r in results if r['comparison'] == name and r['metric'] == m
                                and r['dataset'] in levels)
                 if n_levels == len(levels):
                     r = cluster_bootstrap(v, c, a.n_boot, a.boot_seed)
                     results.append({'comparison': name, 'dataset': 'satext_all', 'metric': m,
-                                    'n_seeds': None, **r})
+                                    'n_seeds': None, 'identity_verified': verified, **r})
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
+    p.add_argument('--allow_unverified_identity', action='store_true',
+                   help='compare units without manifests (no checkpoint identity); marked in the output')
     return p.parse_args(argv)
 
 
 def main(argv=None):
     a = parse(argv)
     results = analyze(a)
     print(f'{"comparison":40s} {"dataset":11s} {"metric":7s} {"mean":>9s} {"95% CI":>21s} {"imgs":>5s} {"srcs":>5s}')
     for r in results:
         print(f'{r["comparison"]:40s} {r["dataset"]:11s} {r["metric"]:7s} {r["mean"]:+9.4f} '
-              f'[{r["lo"]:+9.4f}, {r["hi"]:+9.4f}] {r["n_units"]:5d} {r["n_clusters"]:5d}')
+              f'[{r["lo"]:+9.4f}, {r["hi"]:+9.4f}] {r["n_units"]:5d} {r["n_clusters"]:5d}'
+              + ('' if r['identity_verified'] else '  IDENTITY NOT VERIFIED'))
     if a.out:
         with open(a.out, 'w') as f:
             json.dump({'args': vars(a), 'oriented': 'higher is better (lpips, dists, niqe negated)',
                        'results': results}, f, indent=1, allow_nan=False)
     return results
 
 
 if __name__ == '__main__':
     main()
diff --git a/looped_eval/mech.py b/looped_eval/mech.py
index cadff56..4dbd0b9 100644
--- a/looped_eval/mech.py
+++ b/looped_eval/mech.py
@@ -1,176 +1,187 @@
 """Mechanistic loop diagnostics: replay of the looped forward pass and per-pass statistics.
 
 replay_passes re-runs LightningDiT.forward_flexible from the model's own modules (x_embedder,
 t/r embedders, t_block, layer_norm/mlp_ca, blocks, final_layer, loop_fuse, loop_embed) without
 changing the model, exposing what return_passes does not: the anchor tokens x0 and the feedback
 term f_k added to the anchor on pass k+1. Pipeline.sample checks at run time that the replayed
 output equals the model's own output bit for bit.
 
 Correction statistics for one transition k -> k+1, with GT target g and estimates x_k, x_{k+1}:
   e_k = g - x_k,  D_k = x_{k+1} - x_k
   r_k = |D_k| / |e_k|,  a_k = cos(e_k, D_k),  G_k = 2 r_k a_k - r_k^2
 G_k = (|e_k|^2 - |e_{k+1}|^2) / |e_k|^2 exactly, since |e_{k+1}|^2 = |e_k|^2 - 2<e_k, D_k> + |D_k|^2.
-Degenerate cases are explicit, never NaN: |D_k| = 0 -> r = a = G = 0 (nothing changed);
-|e_k| = 0 (estimate already exact) -> r, a, G are None (undefined) and counted as degenerate.
+Degenerate cases are explicit, never NaN, and checked in this order: |e_k| = 0 (estimate already
+exact, or an empty region) -> r, a, G are None (undefined) and counted as degenerate; otherwise
+|D_k| = 0 -> r = a = G = 0 (nothing changed).
+Text/non-text splits weight errors and updates by sqrt(c) and sqrt(1 - c), c = text coverage of
+each latent cell (8x8 pixel block) or pixel, so squared norms are coverage-weighted.
 """
 import numpy as np
 import torch
 
 RMS_EPS = 1e-6  # models/lightningdit.py LightningDiT._loop_state
 
 
 def _prelude(model, x, t, r, z):
     x0 = model.x_embedder(x)
     te = model.t_embedder(t)
     re = model.r_embedder(r) * (t - r).unsqueeze(-1) if model.r_embedder is not None else 0
     c = te + re
     c0 = model.t_block(c)
     if model.z_dims is not None and z is not None:
         z = model.mlp_ca(model.layer_norm(z[0]))
     rope = None
     if model.use_rope:
         hw = x.shape[-1] // model.patch_size
         train_hw = model.x_embedder.img_size[0] // model.patch_size
         rope = model.feat_rope if hw == train_hw else model._get_dynamic_rope(hw, x.device, x0.dtype)
     return x0, c0, c, z, rope
 
 
 def feedback(model, h, u_prev, x_in, t):
     """The term added to the anchor on the next pass, recomputed from the model's modules."""
     f = None
     if model.loop_fuse is not None:
         s = h
         if model.loop_state_norm == 'rms':
             hf = h.float()
             s = (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)).to(h.dtype)
         f = model.loop_fuse(s)
     if model.loop_embed is not None:
         z_t = x_in[:, -model.out_channels:]
         e = model.loop_embed(z_t - t.reshape(-1, 1, 1, 1).to(z_t.dtype) * u_prev)
         f = e if f is None else f + e
     return f
 
 
 @torch.no_grad()
 def replay_passes(model, x, t, r, z, n_loops):
     """Returns {'x0', 'hidden': [h_k], 'outputs': [u_k], 'feedback': [f_k for k < K]}; outputs[-1] is
     the model's output for (x, t, r, z, n_loops)."""
     assert x.shape[-1] == x.shape[-2]
     x0, c0, c, zz, rope = _prelude(model, x, t, r, z)
     hidden, outputs, fbs = [], [], []
     h = u = None
     for k in range(n_loops):
         if h is None:
             xk = x0
         else:
             f = feedback(model, h, u, x, t)
             fbs.append(f)
             xk = x0 + f
         for block in model.blocks:
             xk = block(xk, c0, zz, rope)
         h = xk
         u = model.unpatchify(model.final_layer(h, c))
         hidden.append(h)
         outputs.append(u)
     return {'x0': x0, 'hidden': hidden, 'outputs': outputs, 'feedback': fbs}
 
 
 def correction_stats(target, est):
     """Per sample and transition: lists r, a, G (float or None) for estimates est[0..K-1] (B, ...)."""
     B = target.shape[0]
     g = target.double().flatten(1)
     xs = [e.double().flatten(1) for e in est]
     out = {'r': [[] for _ in range(B)], 'a': [[] for _ in range(B)], 'G': [[] for _ in range(B)]}
     for xk, xk1 in zip(xs[:-1], xs[1:]):
         e, d = g - xk, xk1 - xk
         ne, nd, dot = e.norm(dim=1), d.norm(dim=1), (e * d).sum(dim=1)
         for b in range(B):
-            if nd[b] == 0:
-                vals = (0.0, 0.0, 0.0)
-            elif ne[b] == 0:
+            if ne[b] == 0:  # estimate already exact (or empty region): undefined, also with no update
                 vals = (None, None, None)
+            elif nd[b] == 0:
+                vals = (0.0, 0.0, 0.0)
             else:
                 rr = float(nd[b] / ne[b])
                 aa = float(dot[b] / (ne[b] * nd[b]))
                 vals = (rr, aa, 2 * rr * aa - rr * rr)
             for key, v in zip(('r', 'a', 'G'), vals):
                 out[key][b].append(v)
     return out
 
 
-def masked_correction_stats(target, est, mask):
-    """correction_stats restricted to the elements where mask (broadcastable, 0/1) is 1."""
-    m = mask.bool().expand_as(target)
-    sel = lambda x: torch.where(m, x, torch.zeros_like(x))  # noqa: E731  zeros outside: no contribution
-    return correction_stats(sel(target), [sel(e) for e in est])
+def weighted_correction_stats(target, est, weight):
+    """correction_stats on a region given by per-element weights in [0, 1] (broadcastable): errors and
+    updates are multiplied by sqrt(weight), so squared norms are weight-weighted sums. A 0/1 mask
+    restricts to the masked elements exactly."""
+    w = weight.double().clamp(0, 1).sqrt()
+    return correction_stats(target.double() * w, [e.double() * w for e in est])
 
 
 def feedback_ratio(f, x0):
     """Per token ||f|| / ||x0||: (B, T) float64. A zero-norm anchor token is an error."""
     nx = x0.double().norm(dim=-1)
     assert bool((nx > 0).all()), 'anchor token with zero norm'
     return f.double().norm(dim=-1) / nx
 
 
 def ratio_summary(rho, coverage=None):
     """Per sample: mean and 95th percentile over tokens; with a token text-coverage map (T,) per sample
     (B, T), coverage-weighted means inside (weight c) and outside (weight 1 - c) text."""
     rho = rho.cpu().numpy()
     out = {'mean': rho.mean(1).tolist(), 'p95': np.percentile(rho, 95, axis=1).tolist()}
     if coverage is not None:
         cov = np.asarray(coverage, dtype=np.float64)
         win, wout = cov.sum(1), (1 - cov).sum(1)
         out['text'] = [float((rho[b] * cov[b]).sum() / win[b]) if win[b] > 0 else None for b in range(len(rho))]
         out['nontext'] = [float((rho[b] * (1 - cov[b])).sum() / wout[b]) if wout[b] > 0 else None
                           for b in range(len(rho))]
     return out
 
 
-def per_image_records(diag, z_gt, coverage=None):
+def per_image_records(diag, z_gt, coverage=None, latent_coverage=None):
     """Per-image diagnostic records from Pipeline.sample's diag for one batch.
 
-    Returns a list (B) of {'latent': {'r','a','G'}: [n_steps][K-1], 'rho': {'mean','p95'[,'text','nontext']}:
-    [n_steps][K-1]}. z_gt: (B, C, h, w) ground-truth latent; coverage: (B, T) token text coverage or None."""
+    Returns a list (B) of {'latent': {region: {'r','a','G'}: [n_steps][K-1]}, 'rho': {'mean','p95'
+    [,'text','nontext']}: [n_steps][K-1]}, region in all [, text, nontext]. z_gt: (B, C, h, w) ground-truth
+    latent; coverage: (B, T) token text coverage; latent_coverage: (B, h, w) latent-cell text coverage."""
     B = z_gt.shape[0]
-    recs = [{'latent': {'r': [], 'a': [], 'G': []}, 'rho': {}} for _ in range(B)]
+    regions = {'all': None}
+    if latent_coverage is not None:
+        c = torch.as_tensor(np.asarray(latent_coverage), dtype=torch.float64)[:, None]
+        regions.update(text=c, nontext=1 - c)
+    recs = [{'latent': {g: {'r': [], 'a': [], 'G': []} for g in regions}, 'rho': {}} for _ in range(B)]
     for z_hat, rho in zip(diag['z_hat'], diag['rho']):
-        cs = correction_stats(z_gt.cpu(), z_hat)
+        for g, w in regions.items():
+            cs = correction_stats(z_gt.cpu(), z_hat) if w is None else weighted_correction_stats(z_gt.cpu(), z_hat, w)
+            for b in range(B):
+                for key in ('r', 'a', 'G'):
+                    recs[b]['latent'][g][key].append(cs[key][b])
         rs = [ratio_summary(x, coverage) for x in rho]  # one per transition
         for b in range(B):
-            for key in ('r', 'a', 'G'):
-                recs[b]['latent'][key].append(cs[key][b])
             for key in rs[0]:
                 recs[b]['rho'].setdefault(key, []).append([s[key][b] for s in rs])
     return recs
 
 
 def pixel_records(decoded, gt, text_mask=None):
     """Pixel-space r, a, G over the whole image and, with a (B, 1, H, W) text mask, inside/outside it.
     decoded: [K] tensors (B, 3, H, W) in [0, 1]; gt: (B, 3, H, W) in [0, 1]."""
     out = {'all': correction_stats(gt, decoded)}
     if text_mask is not None:
-        out['text'] = masked_correction_stats(gt, decoded, text_mask)
-        out['nontext'] = masked_correction_stats(gt, decoded, 1 - text_mask)
+        out['text'] = weighted_correction_stats(gt, decoded, text_mask)
+        out['nontext'] = weighted_correction_stats(gt, decoded, 1 - text_mask)
     B = gt.shape[0]
     return [{region: {k: v[b] for k, v in st.items()} for region, st in out.items()} for b in range(B)]
 
 
 def flat_values(obj):
     """All numbers in a nested dict/list structure (None skipped)."""
     if isinstance(obj, dict):
         return [v for x in obj.values() for v in flat_values(x)]
     if isinstance(obj, (list, tuple)):
         return [v for x in obj for v in flat_values(x)]
     return [] if obj is None else [float(obj)]
 
 
 def mean_structure(items):
     """Element-wise mean over a list of identically shaped nested structures, ignoring None.
     Leaves become {'mean': float or None, 'n': count of non-None values}."""
     first = items[0]
     if isinstance(first, dict):
         return {k: mean_structure([it[k] for it in items]) for k in first}
     if isinstance(first, (list, tuple)):
         return [mean_structure([it[i] for it in items]) for i in range(len(first))]
     vals = [v for v in items if v is not None]
     return {'mean': float(np.mean(vals)) if vals else None, 'n': len(vals)}
diff --git a/looped_eval/pipeline.py b/looped_eval/pipeline.py
index 85ad6b1..fd02c33 100644
--- a/looped_eval/pipeline.py
+++ b/looped_eval/pipeline.py
@@ -65,91 +65,91 @@ def resolve_checkpoint(ckpt, step=None, weights='ema'):
         tag = f'{os.path.basename(ckpt)}_{weights}'
     else:
         # the training script saves under <run>/checkpoints/checkpoint-XXXXXXXX/
         cands = glob.glob(os.path.join(ckpt, 'checkpoints', 'checkpoint-*')) + glob.glob(os.path.join(ckpt, 'checkpoint-*'))
         hits = [d for d in cands
                 if d.rsplit('-', 1)[-1].isdigit() and int(d.rsplit('-', 1)[-1]) == step]
         assert len(hits) == 1, f'expected one checkpoint-* dir for step {step} in {ckpt}, got {hits}'
         path = os.path.join(hits[0], 'clean_weights', fname)
         # <ckpt> is the training script's auto-named config dir (ldit_distill_...), identical across
         # runs; the run name is its parent (e.g. runs/A_loop_rms/ldit_.../ -> A_loop_rms).
         tag = f'{os.path.basename(os.path.dirname(ckpt))}_step{step}_{weights}'
     assert os.path.isfile(path), f'missing weights {path}'
     return path, args_json, tag
 
 
 def load_run_args(args_json):
     """args.json as a Namespace, with the released script's inference defaults filled in."""
     with open(args_json) as f:
         a = argparse.Namespace(**json.load(f))
     if getattr(a, 'auxiliary_time_cond', None) is None:  # released onestep script default
         a.auxiliary_time_cond = True
     a.auxiliary_time_cond = bool(a.auxiliary_time_cond)
     a.posterior_mode = True  # released CLI default (--posterior_mode, BooleanOptionalAction, True)
     a.vae_tile_size = 0      # released default: full-image VAE
     a.ae_path = os.path.join(VOSR_ROOT, getattr(a, 'ae_path', 'preset/ckpts/stable-diffusion-2-1-base'))
     return a
 
 
 def model_kwargs(args, auxiliary_time_cond=None, **extra):
     """LightningDiT constructor arguments exactly as the released scripts pass them."""
     base = 4 if args.ae_type == 'sd2' else 16
     return dict(
         input_size=args.resolution // 8, patch_size=args.patch_size,
         in_channels=2 * base, out_channels=base, hidden_size=args.dim, depth=args.depth,
         num_heads=args.num_heads, mlp_ratio=args.mlp_ratio, z_dims=args.enc_dim,
         encdim_ratio=args.encdim_ratio,
         auxiliary_time_cond=args.auxiliary_time_cond if auxiliary_time_cond is None else auxiliary_time_cond,
         use_qknorm=args.use_qknorm, use_swiglu=args.use_swiglu, use_rope=args.use_rope,
         use_rmsnorm=args.use_rmsnorm, wo_shift=args.wo_shift,
         num_fused_layers=len(args.layer_dinov2b_list), **extra)
 
 
 # args.json keys containing 'loop': those that change the model -> LightningDiT ctor argument,
 # and those that only affect training. Any other 'loop' key is an error (it may change the model).
 LOOP_CTOR_KEYS = {'loop': 'loop_fuse', 'loop_state_norm': 'loop_state_norm', 'loop_feedback': 'loop_feedback'}
-LOOP_TRAIN_ONLY_KEYS = {'loop_max_depth', 'loop_min_depth', 'loop_fuse_lr_mult', 'inloop_eval'}
+LOOP_TRAIN_ONLY_KEYS = {'loop_max_depth', 'loop_min_depth', 'loop_grad_passes', 'loop_fuse_lr_mult', 'inloop_eval'}
 # Feedback modules a looped checkpoint carries, by loop_feedback mode (models/lightningdit.py).
 FEEDBACK_PREFIXES = {'hidden': {'loop_fuse.'}, 'hq': {'loop_embed.'}, 'both': {'loop_fuse.', 'loop_embed.'}}
 
 
 def feedback_mode_from_keys(state_dict):
     """'hidden' | 'hq' | 'both' from the feedback-module keys present, or None if un-looped."""
     present = {p for p in ('loop_fuse.', 'loop_embed.') if any(k.startswith(p) for k in state_dict)}
     for mode, prefixes in FEEDBACK_PREFIXES.items():
         if present == prefixes:
             return mode
     return None
 
 
 def loop_kwargs(args, weight_mode):
     """Loop-related LightningDiT kwargs from args.json, checked against the weights' feedback mode.
 
     Looping is enabled (loop_fuse=True) iff the weights carry a feedback module (loop_fuse.* and/or
     loop_embed.*). args.json `loop`, if recorded, must agree. loop_feedback: the recorded value must
     equal the mode the keys imply; a missing record is accepted only for 'hidden' (runs from before
     the option existed). loop_state_norm passes through when recorded. Unknown 'loop' keys raise."""
     rec = vars(args)
     unknown = sorted(k for k in rec if 'loop' in k and k not in LOOP_CTOR_KEYS and k not in LOOP_TRAIN_ONLY_KEYS)
     if unknown:
         raise ValueError(f'unrecognised loop-related args.json keys {unknown}: '
                          f'add them to LOOP_CTOR_KEYS or LOOP_TRAIN_ONLY_KEYS in looped_eval/pipeline.py')
     looped = weight_mode is not None
     if 'loop' in rec and bool(rec['loop']) != looped:
         raise ValueError(f'args.json loop={rec["loop"]} but weights '
                          f'{"contain" if looped else "lack"} a loop feedback module (loop_fuse.*/loop_embed.*)')
     recorded = rec.get('loop_feedback')
     if looped and recorded is None and weight_mode != 'hidden':
         raise ValueError(f'weights imply loop_feedback={weight_mode!r} but args.json records no loop_feedback')
     if looped and recorded is not None and recorded != weight_mode:
         raise ValueError(f'args.json loop_feedback={recorded!r} but the weights imply {weight_mode!r}')
     if not looped and recorded not in (None, 'hidden'):
         raise ValueError(f'args.json loop_feedback={recorded!r} but the weights have no feedback module')
     kw = {'loop_fuse': True, 'loop_feedback': weight_mode} if looped else {}
     kw.update({LOOP_CTOR_KEYS[k]: rec[k] for k in ('loop_state_norm',) if k in rec})
     params = inspect.signature(LightningDiT.__init__).parameters
     missing = [k for k in kw if k not in params]
     if missing:
         raise ValueError(f'checkpoint needs LightningDiT arguments {missing} that this code lacks')
     return kw
 
 
@@ -236,90 +236,104 @@ class Pipeline:
         return out
 
     @torch.no_grad()
     def encode(self, input_imgs):
         lq = torch.stack([transforms.ToTensor()(im) for im in input_imgs]).to(self.device) * 2.0 - 1.0
         lq_latent, _, _ = encode_dispatch(self.vae, lq, self.args, self.device)
         z_fea = ref.get_venc_features(self.venc, lq, self.args)
         return lq_latent, z_fea
 
     # --- sampling
     @torch.no_grad()
     def sample(self, lq_latent, z_fea, noise, n_steps=1, n_loops=1, diagnostics=False):
         """One-step-model flow sampling from the given noise. Returns (latent, diag or None).
 
         diag (n_loops > 1 only), one entry per sampling step:
           'rel_dh', 'rel_du': [n_steps][B][K-1], ||x_k - x_{k-1}|| / ||x_{k-1}|| of hidden state / output;
           'z_hat': [n_steps][K] CPU tensors (B, C, h, w), clean-latent estimate z_t - t * u_k of pass k
                    (the model's own convention for the hq feedback; = z - (t - r) u_k at t=1, r=0);
           'rho':   [n_steps][K-1] CPU tensors (B, T), per token ||feedback_k|| / ||anchor x0||.
         The diagnostic forward is replayed from the model's modules (looped_eval.mech) and must equal
         the model's own return_passes output bit for bit; otherwise this raises."""
         assert n_loops == 1 or self.model.is_looped, \
             f'n_loops={n_loops} needs a looped checkpoint (loop_fuse.* or loop_embed.* weights)'
         noise = noise.to(lq_latent.device, lq_latent.dtype)
         assert noise.shape == lq_latent.shape
         diagnostics = diagnostics and n_loops > 1
         if self.shared_sampler and not diagnostics:
             return self.vosr.sample_onestep(self.model, lq_latent, venc_fea=z_fea, n_steps=n_steps,
                                             n_loops=n_loops, noise=noise), None
         # Local mirror of VOSR.sample_onestep (linear schedule) with supplied noise.
         B = lq_latent.size(0)
         t_seq = torch.linspace(1., 0., n_steps + 1, device=lq_latent.device)
         z = noise
         diag = {'rel_dh': [], 'rel_du': [], 'z_hat': [], 'rho': []} if diagnostics else None
         for i in range(n_steps):
             t_cur, t_next = t_seq[i], t_seq[i + 1]
             inp = torch.cat([lq_latent, z], dim=1)
             t, r = t_cur.repeat(B), t_next.repeat(B)
             if n_loops == 1:
                 u = self.model(inp, t, r, z_fea)
             elif not diagnostics:
                 u = self.model(inp, t, r, z_fea, n_loops=n_loops)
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
                 diag['rho'].append([feedback_ratio(f, rep['x0']).cpu() for f in rep['feedback']])
             z = z - (t_cur - t_next) * u
         return z, diag
 
     @torch.no_grad()
     def encode_hq(self, hq_u8):
         """Ground-truth latent: HQ uint8 images through the same VAE path and mode as the LQ input."""
         hq = torch.stack([torch.from_numpy(np.ascontiguousarray(h)).permute(2, 0, 1) for h in hq_u8])
         hq = hq.to(self.device, torch.float32) / 255.0 * 2.0 - 1.0
         return encode_dispatch(self.vae, hq, self.args, self.device)[0]
 
     @torch.no_grad()
     def decode(self, latent):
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
     for a, b in zip(xs[:-1], xs[1:]):
         a, b = a.float().flatten(1), b.float().flatten(1)
         out.append(((b - a).norm(dim=1) / a.norm(dim=1).clamp_min(1e-12)).cpu())
     return torch.stack(out, 1).tolist() if out else []
 
 
 def to_uint8(sr_tensor):
     """Released quantisation: ToPILImage()(x[0].cpu()*0.5+0.5), i.e. mul(255).byte() (truncation).
     sr_tensor is already clamped to [-1, 1] by decode_latent. Returns list of HxWx3 uint8 arrays."""
     x = sr_tensor.cpu() * 0.5 + 0.5
     return [np.asarray(transforms.ToPILImage()(x[i])) for i in range(x.shape[0])]
 
 
 def color_fix(sr_u8, input_img, mode):
     """Released colour fix applied to the quantised output; returns HxWx3 uint8."""
     if mode == 'nofix':
         return sr_u8
     sr = Image.fromarray(sr_u8)
     fn = {'wavelet': ref.wavelet_color_fix, 'adain': ref.adain_color_fix}[mode]
     return np.asarray(fn(sr, input_img))
diff --git a/tests/test_eval_mech.py b/tests/test_eval_mech.py
index ffc3b08..2d5c11d 100644
--- a/tests/test_eval_mech.py
+++ b/tests/test_eval_mech.py
@@ -40,115 +40,146 @@ def _model(mode=None, state_norm='none', seed=0):
     m = P.LightningDiT(**P.model_kwargs(_args(), **kw))
     for prm in m.final_layer.parameters():
         torch.nn.init.normal_(prm, std=0.1)
     for mod in (m.loop_fuse, m.loop_embed):
         if mod is not None:
             for prm in mod.parameters():
                 torch.nn.init.normal_(prm, std=0.05)
     m.eval()
     m.forward = m.forward_flexible
     return m
 
 
 def _inputs(B=2, seed=1):
     g = torch.Generator().manual_seed(seed)
     return (torch.randn(B, 8, 8, 8, generator=g), torch.ones(B), torch.zeros(B),
             [torch.randn(B, 16, 16, generator=g)])
 
 
 # --------------------------------------------------------------------------- correction statistics
 
 def test_gain_identity_and_definitions():
     g = torch.Generator().manual_seed(0)
     target = torch.randn(3, 4, 8, 8, generator=g, dtype=torch.float64)
     est = [torch.randn(3, 4, 8, 8, generator=g, dtype=torch.float64) for _ in range(4)]
     cs = M.correction_stats(target, est)
     for b in range(3):
         for k in range(3):
             e = (target[b] - est[k][b]).flatten()
             e1 = (target[b] - est[k + 1][b]).flatten()
             dd = (est[k + 1][b] - est[k][b]).flatten()
             # |e_k|^2 - |e_{k+1}|^2 = 2<e_k, D_k> - |D_k|^2, so G_k is the relative squared-error reduction
             assert float(e.norm() ** 2 - e1.norm() ** 2) == pytest.approx(float(2 * e @ dd - dd.norm() ** 2), rel=1e-9)
             assert cs['G'][b][k] == pytest.approx(float((e.norm() ** 2 - e1.norm() ** 2) / e.norm() ** 2), rel=1e-9)
             assert cs['r'][b][k] == pytest.approx(float(dd.norm() / e.norm()), rel=1e-12)
             assert cs['a'][b][k] == pytest.approx(float(e @ dd / (e.norm() * dd.norm())), rel=1e-12)
 
 
 def test_degenerate_cases_are_explicit():
     t = torch.zeros(1, 4)
     x = torch.ones(1, 4)
     cs = M.correction_stats(t, [x, x])  # zero update
     assert (cs['r'][0], cs['a'][0], cs['G'][0]) == ([0.0], [0.0], [0.0])
     cs = M.correction_stats(t, [t, x])  # zero error, non-zero update: undefined
     assert (cs['r'][0], cs['a'][0], cs['G'][0]) == ([None], [None], [None])
     assert M.flat_values(cs) == []
+    cs = M.correction_stats(t, [t, t])  # zero error AND zero update (e.g. an empty region): undefined
+    assert (cs['r'][0], cs['a'][0], cs['G'][0]) == ([None], [None], [None])
+    empty = M.weighted_correction_stats(torch.randn(1, 4), [torch.randn(1, 4), torch.randn(1, 4)], torch.zeros(1, 4))
+    assert empty['G'][0] == [None]
     assert M.mean_structure([{'r': [None]}, {'r': [2.0]}]) == {'r': [{'mean': 2.0, 'n': 1}]}
 
 
 def test_masked_stats_only_use_masked_elements():
     g = torch.Generator().manual_seed(0)
     tgt = torch.randn(1, 3, 4, 4, generator=g, dtype=torch.float64)
     est = [torch.randn(1, 3, 4, 4, generator=g, dtype=torch.float64) for _ in range(2)]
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
 
 @pytest.mark.parametrize('mode,norm', [('hidden', 'none'), ('hidden', 'rms'), ('hq', 'none'), ('both', 'rms')])
 def test_replay_reproduces_model_exactly(mode, norm):
     m = _model(mode, norm)
     x, t, r, z = _inputs()
     with torch._dynamo.config.patch(disable=True), torch.no_grad():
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
         h = x0 + rep['feedback'][0]
         for blk in m.blocks:
             h = blk(h, c0, zz, rope)
         assert torch.equal(h, passes['hidden'][1])
 
 
 def test_feedback_ratio_and_text_split():
     f = torch.tensor([[[3.0, 4.0], [0.0, 0.0]]])   # token norms 5, 0
     x0 = torch.tensor([[[0.0, 10.0], [1.0, 0.0]]])  # token norms 10, 1
     rho = M.feedback_ratio(f, x0)
     assert rho.tolist() == [[0.5, 0.0]]
     s = M.ratio_summary(rho, coverage=np.array([[1.0, 0.0]]))
     assert s['mean'] == [0.25] and s['text'] == [0.5] and s['nontext'] == [0.0]
     with pytest.raises(AssertionError):
         M.feedback_ratio(f, torch.zeros_like(x0))
 
 
 # --------------------------------------------------------------------------- text regions
 
 def test_polygon_mask_and_token_coverage():
     inst = [{'polygon': [[0, 0], [15.5, 0], [15.5, 15.5], [0, 15.5]], 'text': 'A', 'bbox': [0, 0, 16, 16]}]
     m = T.polygon_mask(inst, 32)
     assert m[:16, :16].all() and m.sum() == 256
     cov = T.token_coverage(m, 4)
     assert cov[0, 0] == 1.0 and cov[0, 1] == 1.0 and cov[1, 1] == 1.0 and cov[2:, :].sum() == 0
 
 
 def test_real_annotation_files():
     sa = T.load_annotations('satext_lv2')
     rt = T.load_annotations('realtext')
     assert len(sa) == 1000 and sum(map(len, sa.values())) == 2206
     assert len(rt) == 847 and sum(map(len, rt.values())) == 1857
     pairs, _ = D.dataset_pairs('realtext')
     assert len(T.instances_for('realtext', [p[0] for p in pairs])) == 847
     assert T.load_annotations('realsr') is None
     with pytest.raises(AssertionError, match='no annotation'):
         T.instances_for('realtext', ['not_a_stem'])
 
 
 # --------------------------------------------------------------------------- end to end (tiny pipeline)
 
 def _tiny_pipeline(mode):
@@ -172,207 +203,293 @@ def _tiny_pipeline(mode):
 
 
 @pytest.fixture
 def toy(tmp_path, monkeypatch):
     import eval_looped as E
     lq, hq = tmp_path / 'lq', tmp_path / 'hq'
     lq.mkdir(), hq.mkdir()
     rng = np.random.default_rng(0)
     for s in ('sa_1_crop_0', 'sa_1_crop_1', 'sa_2_crop_0'):
         Image.fromarray(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)).save(lq / f'{s}.png')
         Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(hq / f'{s}.png')
     for mod in (D, E):
         monkeypatch.setitem(mod.DATASETS, 'toy', (str(lq), str(hq), 4, 3))
     ann = {s: {'blur_category': 'x', '0': {'text_instances': [
         {'bbox': [0, 0, 16, 8], 'text': 'AB', 'polygon': [[0, 0], [15.5, 0], [15.5, 7.5], [0, 7.5]]}]}}
         for s in ('sa_1_crop_0', 'sa_1_crop_1', 'sa_2_crop_0')}
     (tmp_path / 'ann.json').write_text(json.dumps(ann))
     monkeypatch.setitem(T.ANNOTATIONS, 'toy', str(tmp_path / 'ann.json'))
     ck = tmp_path / 'ck'
     (ck / 'checkpoints').mkdir(parents=True)
     (ck / 'args.json').write_text('{}')
     (ck / 'checkpoints' / 'ema_model.safetensors').write_bytes(b'')
 
     class FakeMetrics:
         def __call__(self, sr, hq, names):
             return {n: [float(np.mean(s)) / 255 for s in sr] for n in names}
     monkeypatch.setattr(E, 'Metrics', lambda *x, **k: FakeMetrics())
     argv = ['eval_looped.py', '--ckpt', str(ck), '--datasets', 'toy', '--seeds', '0', '--color_fix', 'nofix',
             '--out_dir', str(tmp_path / 'out'), '--batch_size', '2', '--save_images', '0', '--device', 'cpu']
     return E, argv, tmp_path / 'out' / 'ck_ema' / 'toy'
 
 
 @pytest.mark.parametrize('mode', ['hidden', 'hq', 'both'])
 def test_eval_diagnostics_end_to_end_to_16_passes(toy, monkeypatch, mode):
     E, argv, out = toy
     monkeypatch.setattr(E, 'Pipeline', lambda *x, **k: _tiny_pipeline(mode))
     loops = ['1', '8', '16'] if mode == 'hq' else ['1', '16']
     monkeypatch.setattr(sys, 'argv', argv + ['--n_loops', *loops, '--diagnostics', '--pixel_diagnostics', '2'])
     with torch._dynamo.config.patch(disable=True):
         E.main()
     s1 = json.loads((out / 'seed0_steps1_loops1_nofix.summary.json').read_text())
     assert 'diagnostics' not in s1 and s1['transformer_passes_per_image'] == 1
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
     base = {'a.weight': torch.randn(3, 3), 'b.bias': torch.randn(3).to(torch.bfloat16)}
     run = dict(base, **{'loop_fuse.weight': torch.randn(3, 3), 'loop_embed.proj.bias': torch.randn(3)})
     save_file(base, str(tmp_path / 'ctl.safetensors'))
     save_file(run, str(tmp_path / 'run.safetensors'))
     rec = P.backbone_check(str(tmp_path / 'run.safetensors'), str(tmp_path / 'ctl.safetensors'))
     assert rec['identical'] and rec['n_tensors'] == 2
     bad = dict(run, **{'a.weight': base['a.weight'].clone()})
     bad['a.weight'][0, 0] += 1e-6
     save_file(bad, str(tmp_path / 'bad.safetensors'))
     with pytest.raises(SystemExit, match='1 tensors differ'):
         P.backbone_check(str(tmp_path / 'bad.safetensors'), str(tmp_path / 'ctl.safetensors'))
     save_file(dict(run, extra=torch.zeros(1)), str(tmp_path / 'extra.safetensors'))
     with pytest.raises(SystemExit, match='only in run'):
         P.backbone_check(str(tmp_path / 'extra.safetensors'), str(tmp_path / 'ctl.safetensors'))
     # recorded in the unit manifest through eval_looped
     E, argv, out = toy
     ck = tmp_path / 'ck'
     os.replace(tmp_path / 'run.safetensors', ck / 'checkpoints' / 'ema_model.safetensors')
     cdir = tmp_path / 'ctl_dir'
     (cdir / 'checkpoints').mkdir(parents=True)
     (cdir / 'args.json').write_text('{}')
     os.replace(tmp_path / 'ctl.safetensors', cdir / 'checkpoints' / 'ema_model.safetensors')
     monkeypatch.setattr(E, 'Pipeline', lambda *x, **k: _tiny_pipeline('hq'))
     monkeypatch.setattr(sys, 'argv', argv + ['--assert_same_backbone', str(cdir)])
     with torch._dynamo.config.patch(disable=True):
         E.main()
     m = json.loads((out / 'seed0_steps1_loops1_nofix.summary.json').read_text())['manifest']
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
     with pytest.raises(SystemExit):
         E.parse()
 
 
 def test_old_diagnostics_unit_fails_loudly(toy, monkeypatch):
     E, argv, out = toy
     monkeypatch.setattr(E, 'Pipeline', lambda *x, **k: _tiny_pipeline('hq'))
     monkeypatch.setattr(sys, 'argv', argv + ['--n_loops', '2', '--diagnostics'])
     with torch._dynamo.config.patch(disable=True):
         E.main()
     f = out / 'seed0_steps1_loops2_nofix.summary.json'
     d = json.loads(f.read_text())
-    d['manifest']['diagnostics'] = True  # as written by the round-4 code (rel_dh/rel_du only)
+    d['manifest']['diagnostics'] = 2  # as written by commit 430994f (latent stats without text split)
     d['manifest'].pop('pixel_diagnostics')
     f.write_text(json.dumps(d))
     with pytest.raises(SystemExit, match="'diagnostics'"):
         E.main()
 
 
 # --------------------------------------------------------------------------- analyze
 
 def test_cluster_bootstrap_known_answers():
     # two equal-size clusters with constant values 0 and 1: replicates are 0, 0.5 or 1
     r = A.cluster_bootstrap([0, 0, 1, 1], ['a', 'a', 'b', 'b'], n_boot=4000)
     assert r['mean'] == 0.5 and r['lo'] == 0.0 and r['hi'] == 1.0 and r['n_clusters'] == 2
     # constant data: degenerate interval
     r = A.cluster_bootstrap([0.3] * 10, list('aabbccddee'), n_boot=500)
     assert r['lo'] == pytest.approx(0.3) and r['hi'] == pytest.approx(0.3)
     # K equal-size clusters constant within: bootstrap SD of the mean = pop. SD of cluster values / sqrt(K)
     rng = np.random.default_rng(0)
     c = rng.normal(size=200)
     vals = np.repeat(c, 5)
     labels = np.repeat(np.arange(200), 5)
     r = A.cluster_bootstrap(vals, labels, n_boot=20000, seed=1)
     half = (r['hi'] - r['lo']) / 2
     assert half == pytest.approx(1.96 * c.std() / np.sqrt(200), rel=0.06)
     # ignoring the clusters (each crop its own cluster) would understate the interval by about sqrt(5)
     r_iid = A.cluster_bootstrap(vals, np.arange(1000), n_boot=20000, seed=1)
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
     return [{'index': i, 'stem': s, 'psnr_y': p, 'lpips': l} for i, (s, p, l) in enumerate(zip(stems, psnr, lpips))]
 
 
 def test_analyze_paired_gains(tmp_path):
     stems = ['sa_1_crop_0', 'sa_1_crop_1', 'sa_2_crop_0']
     for ds in ('satext_lv1', 'satext_lv2'):
         for seed in (0, 1):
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
     assert get[('L@2 vs C@1', 'satext_lv2', 'psnr_y')]['mean'] == pytest.approx(3.0)
     assert not any(k[0] == 'L: 1->4 passes' for k in get)  # no 4-pass units: skipped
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
     elif break_how == 'pairs':
         s['manifest']['pairs_sha256'] = 'other'
     (tmp_path / 'L' / 'realtext' / 'seed0_steps1_loops2_adain.summary.json').write_text(json.dumps(s))
     if break_how == 'rows':
         (tmp_path / 'L' / 'realtext' / 'seed0_steps1_loops2_adain.jsonl').write_text(
-            ''.join(json.dumps(r) + '\n' for r in _rows(['b_crop_0', 'a_crop_0'], [2, 2], [0, 0])))
+            ''.join(json.dumps(r) + '\n' for r in _rows(RT[::-1], [2, 2], [0, 0])))
     with pytest.raises(A.PairingError):
         A.main(['--root', str(tmp_path), '--tag', 'L', '--datasets', 'realtext', '--seeds', '0', '1',
                 '--transitions', '1-2', '--metrics', 'psnr_y', '--n_boot', '50'])
 
 
+def _identity_case(tmp_path, w_a1, w_b1, manifest=True, ds2_weights=None):
+    """Tag L at 1 and 2 passes on realtext and satext_lv1, seeds 0 and 1, with chosen weight hashes."""
+    st = {'realtext': RT, 'satext_lv1': ['sa_1_crop_0', 'sa_2_crop_0']}
+    for ds, stems in st.items():
+        for seed in (0, 1):
+            wa = w_a1 if not (ds2_weights and ds == 'satext_lv1') else ds2_weights
+            _write_unit(tmp_path, 'L', ds, seed, 1, _rows(stems, [1, 1], [0, 0]), weights=wa, manifest=manifest)
+            wb = w_b1
+            _write_unit(tmp_path, 'L', ds, seed, 2, _rows(stems, [2, 2], [0, 0]), weights=wb, manifest=manifest)
+    return ['--root', str(tmp_path), '--tag', 'L', '--datasets', 'realtext', 'satext_lv1', '--seeds', '0', '1',
+            '--transitions', '1-2', '--metrics', 'psnr_y', '--n_boot', '50']
+
+
+def test_analyze_checkpoint_identity(tmp_path):
+    # same tag, pass counts from different checkpoints (e.g. step 1000 vs step 2000)
+    with pytest.raises(A.PairingError, match='different checkpoints'):
+        A.main(_identity_case(tmp_path / 'a', 'w1000', 'w2000'))
+    # one side mixes checkpoints across datasets
+    with pytest.raises(A.PairingError, match='mixes checkpoints'):
+        A.main(_identity_case(tmp_path / 'b', 'w', 'w', ds2_weights='other'))
+    # one side mixes checkpoints across seeds
+    argv = _identity_case(tmp_path / 'c', 'w', 'w')
+    f = tmp_path / 'c' / 'L' / 'realtext' / 'seed1_steps1_loops2_adain.summary.json'
+    s = json.loads(f.read_text())
+    s['manifest']['weights_sha256'] = 'other'
+    f.write_text(json.dumps(s))
+    with pytest.raises(A.PairingError, match='mixes checkpoints'):
+        A.main(argv)
+    # no manifests: refused, or compared with the override and marked
+    argv = _identity_case(tmp_path / 'd', 'w', 'w', manifest=False)
+    with pytest.raises(A.PairingError, match='no checkpoint identity'):
+        A.main(argv)
+    res = A.main(argv + ['--allow_unverified_identity'])
+    assert res and all(r['identity_verified'] is False for r in res)
+    assert all(r['identity_verified'] for r in A.main(_identity_case(tmp_path / 'e', 'w', 'w')))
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
+
+
+@pytest.mark.parametrize('grad_passes', [1, 'all'])
+def test_loop_grad_passes_is_training_only(grad_passes):
+    a = _args(loop=True, loop_feedback='hidden', loop_grad_passes=grad_passes)
+    m = P.build_model(a, _model('hidden').state_dict())
+    assert m.loop_kwargs == {'loop_fuse': True, 'loop_feedback': 'hidden'}

exec
/bin/bash -lc "sed -n '20535,20640p' project/reviews/gate2_diag_r1_out.md" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
 succeeded in 180368ms:
.........................                                                [100%]
25 passed in 179.29s (0:02:59)

codex
The commit-isolated new suite completed: 25 tests passed. I’m also running the previously passed evaluation-core suite against the same commit to check for regressions; the current findings are semantic/integrity gaps that the passing tests do not cover, not ordinary test failures.
exec
/bin/bash -lc 'review_dir=$(mktemp -d /tmp/loopedvosr-430994f-core.XXXXXX)
git archive 430994f | tar -x -C "$review_dir"
cd "$review_dir"
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='"'' TORCHDYNAMO_DISABLE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider tests/test_eval_core.py" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
codex
The older evaluation-core suite is also progressing without failures. The review is converging on two invalid-analysis blockers, two diagnostic-scope/semantics majors, and a few narrowly scoped integrity minors; I have not found a regression in the previously passed sampling, metric, or resume behavior.
 succeeded in 84467ms:
.........................................                                [100%]
41 passed in 83.05s (0:01:23)

codex
Reviewed commit `430994f3823d8aae93c4bd2114960c4accb33300` in isolation. Commit-isolated tests passed: `25 passed` in `test_eval_mech.py`; previously passed evaluation tests: `41 passed` in `test_eval_core.py`.

## Findings

### DG-01 — BLOCKER — “Same-checkpoint” comparisons do not verify checkpoint identity

Evidence: `looped_eval/analyze.py:55-64` compares summary fields, pair-list hash and rows, but never the stored `weights_sha256` or `args_json_sha256`. Across seeds, `looped_eval/analyze.py:83-90` checks only stems. The required hashes are available in each manifest at `eval_looped.py:81-82`.

Concrete failure: evaluate pass 1 from step 1000 and pass 2 from step 2000 under the same `--tag`. Their unit filenames differ by loop count, so resume protection never compares them. `analyze.py` then reports their difference as a same-checkpoint recurrent gain. The same problem can mix checkpoints across seeds or SA-Text levels before producing `satext_all`.

Smallest fix: require a stable `(weights_sha256, args_json_sha256)` for every side across seeds and datasets; when both sides have the same tag, require those identities to be equal. Refuse units without enough identity metadata rather than trusting the tag.

### DG-02 — BLOCKER — Real-Text source clusters are split into hundreds of false independent clusters

Evidence: `looped_eval/analyze.py:35-36` only removes the final `_crop_<n>` suffix, and that result is used as the cluster label at `looped_eval/analyze.py:139`. Real benchmark stems include families such as:

- `DSC_1023_x4_12_crop_0`
- `DSC_1023_x4_42_crop_0`
- `Canon_12_x4_13_crop_0`
- `Canon_12_x4_24_crop_0`

The `_x4_<tile>` component identifies multiple tiles from the same source photograph. On the actual 847 Real-Text stems, the current function produces 814 clusters; removing the tile component produces 235 source-family labels. The test at `tests/test_eval_mech.py:305-308` covers only the simpler `Canon_001_HR_crop_1` form.

Concrete failure: correlated crops from `DSC_1023` are resampled independently, substantially narrowing the reported Real-Text confidence interval and overstating evidence for a gain.

Smallest fix: use a dataset-aware provenance parser or explicit source mapping. For Real-Text, strip `_crop_<n>` and the terminal `_x4`/`_x4_<tile>` component. Add tests using actual stem forms and assert the expected source count.

### DG-03 — MAJOR — Early multi-step diagnostics are not clean-latent estimates

Evidence: the sampler calls the shortcut model with `r=t_next` at `looped_eval/pipeline.py:271-279`, then records `z - t_cur * u` at `looped_eval/pipeline.py:286`. But the model’s arbitrary-`r` output is trained as the average update over `[r,t]`: `vosr.py:212-248` constructs the target from interval updates, and sampling applies `z -= (t-r)u` at `vosr.py:327-331`. Thus `z-t*u` is a clean endpoint only when `r=0`; at `r>0` it is an extrapolation of an interval-specific shortcut. The model deliberately feeds that extrapolation back at `models/lightningdit.py:568-573`, but that does not make it the model-predicted clean endpoint.

Concrete failure: with `n_steps=2`, the first call is `(t=1,r=0.5)`. The predicted endpoint is `z-0.5u`; the diagnostic decodes and compares `z-u` against HQ, so its first-step latent and pixel `r/a/G` describe an extrapolation, not clean-estimate correction.

Smallest fix: restrict these diagnostics to `n_steps=1`, or make an additional diagnostic-only call with `r=0`. If the extrapolated feedback quantity is intentionally retained, label it as such rather than as a clean-latent prediction.

### DG-04 — MAJOR — Required latent text/non-text correction statistics are absent

Evidence: plan section 11.16 requires the correction diagnostics “in latent space and on a small decoded subset, split into text and non-text regions” at `project/plan.md:437`. `looped_eval/mech.py:135-144` computes latent `r/a/G` once over the entire tensor; coverage is used only for `rho`. Only decoded pixel statistics are split at `looped_eval/mech.py:147-155`.

Concrete failure: the output cannot answer whether latent corrections improve text while degrading background—the central spatial mechanistic question—despite appearing to implement section 11.16 diagnostics.

Smallest fix: downsample polygon coverage to the 64×64 latent grid and record `all`, `text`, and `nontext` latent statistics. For coverage-weighted squared norms, apply `sqrt(coverage)`/`sqrt(1-coverage)` to errors and updates.

### DG-05 — MINOR — Annotation inputs are absent from the resume manifest

Evidence: text diagnostics read external annotation files at `eval_looped.py:135` and `looped_eval/text_regions.py:16-22`, but `unit_manifest()` at `eval_looped.py:77-91` records no annotation path or content hash.

Concrete failure: after correcting a polygon file, rerunning the same diagnostic command silently skips the finished unit and retains stale text/non-text statistics.

Smallest fix: include the applicable annotation SHA-256 in compared diagnostic manifests; leave non-diagnostic units unaffected.

### DG-06 — MINOR — Replay equality can pass on truncated or empty lists

Evidence: `looped_eval/pipeline.py:281-283` uses `all(... for zip(...))` without checking lengths and does not verify that returned `u` equals `passes['outputs'][-1]`. `zip` accepts a matching prefix and `all([])` is true. The output-list test at `tests/test_eval_mech.py:107-110` has the same missing length assertion.

Concrete failure: if `return_passes` accidentally returns an empty or truncated output list, the guard can accept it and record incomplete pass diagnostics.

Smallest fix: require both lists to have exactly `n_loops` entries, compare every entry, and assert `torch.equal(u, passes['outputs'][-1])`.

### DG-07 — MINOR — Exact-and-unchanged estimates are recorded as defined zero gain

Evidence: documentation says zero error is undefined at `looped_eval/mech.py:13-14`, but `correction_stats()` tests `nd == 0` before `ne == 0` at `looped_eval/mech.py:88-91`.

Concrete failure: when both error and update are zero—including an empty masked region—the code records `(r,a,G)=(0,0,0)` and includes it in summary counts instead of recording `None`.

Smallest fix: check `ne == 0` first, then handle a zero update.

## Verified correct

- For the tensors actually supplied, `e=target-estimate`, `D=next-estimate`, and `G=2ra-r²` have the correct sign and exact squared-error identity; reductions are per image in float64 (`looped_eval/mech.py:78-98`).
- HQ and LQ use the same VAE, posterior mode and latent scaling (`looped_eval/pipeline.py:238-243,291-300`).
- Current replay logic matches the committed model’s hidden states and outputs for hidden/HQ/both feedback and RMS normalization; the model-returned output drives sampling (`looped_eval/pipeline.py:279-288`).
- `rho` includes the post-normalization hidden term and `loop_embed` term together in `both` mode, divided by the anchor-token norm (`looped_eval/mech.py:38-51,108-126`).
- Polygon coordinates, `(x,y)` order, row-major token flattening and 512→32 coverage geometry are consistent; actual annotation keys match all benchmark stems.
- Pixel diagnostics use the evaluation light decoder, convert `[-1,1]` to `[0,1]`, select global image indices, and align masks with 512×512 decoded pixels (`eval_looped.py:145-152`).
- Metric orientation, seed averaging before bootstrap, percentile calculation, and SA-Text cross-level pooling are correct apart from DG-01/DG-02.
- Diagnostic versioning and `pixel_diagnostics` comparison correctly distinguish old diagnostics while preserving existing non-diagnostic units (`eval_looped.py:66-87,116`).
- Backbone checking includes key set, dtype, shape and raw tensor bytes for every non-feedback tensor and honors EMA/raw selection (`looped_eval/pipeline.py:171-196`).
- Loop counts 8/16 and the `loop_min_depth` training-only key are accepted.

## Regressions against previously passed behaviour

None. The commit-isolated prior evaluation suite passed all 41 tests.

G2D-R1-VERDICT-R8T2: FINDINGS
tokens used
188,878
Reviewed commit `430994f3823d8aae93c4bd2114960c4accb33300` in isolation. Commit-isolated tests passed: `25 passed` in `test_eval_mech.py`; previously passed evaluation tests: `41 passed` in `test_eval_core.py`.

codex
The target is `4a68425`. I’ve recovered the exact round-1 findings; next I’m stress-testing the identity proof across every comparison mode and manifest state, because that is the highest-risk place for a “passing” analysis to remain invalid.
exec
/bin/bash -lc 'git show 4a68425:looped_eval/analyze.py | nl -ba && git show 4a68425:looped_eval/mech.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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
   216	    p.add_argument('--n_steps', type=int, default=1)
   217	    p.add_argument('--color_fix', default='adain')
   218	    p.add_argument('--limit', type=int, default=None)
   219	    p.add_argument('--metrics', nargs='+', default=DEFAULT_METRICS)
   220	    p.add_argument('--transitions', nargs='+', default=DEFAULT_TRANSITIONS)
   221	    p.add_argument('--n_boot', type=int, default=10000)
   222	    p.add_argument('--boot_seed', type=int, default=0)
   223	    p.add_argument('--out', default=None, help='JSON output path')
   224	    p.add_argument('--allow_unverified_identity', action='store_true',
   225	                   help='compare units without manifests (no checkpoint identity); marked in the output')
   226	    return p.parse_args(argv)
   227	
   228	
   229	def main(argv=None):
   230	    a = parse(argv)
   231	    results = analyze(a)
   232	    print(f'{"comparison":40s} {"dataset":11s} {"metric":7s} {"mean":>9s} {"95% CI":>21s} {"imgs":>5s} {"srcs":>5s}')
   233	    for r in results:
   234	        print(f'{r["comparison"]:40s} {r["dataset"]:11s} {r["metric"]:7s} {r["mean"]:+9.4f} '
   235	              f'[{r["lo"]:+9.4f}, {r["hi"]:+9.4f}] {r["n_units"]:5d} {r["n_clusters"]:5d}'
   236	              + ('' if r['identity_verified'] else '  IDENTITY NOT VERIFIED'))
   237	    if a.out:
   238	        with open(a.out, 'w') as f:
   239	            json.dump({'args': vars(a), 'oriented': 'higher is better (lpips, dists, niqe negated)',
   240	                       'results': results}, f, indent=1, allow_nan=False)
   241	    return results
   242	
   243	
   244	if __name__ == '__main__':
   245	    main()
     1	"""Mechanistic loop diagnostics: replay of the looped forward pass and per-pass statistics.
     2	
     3	replay_passes re-runs LightningDiT.forward_flexible from the model's own modules (x_embedder,
     4	t/r embedders, t_block, layer_norm/mlp_ca, blocks, final_layer, loop_fuse, loop_embed) without
     5	changing the model, exposing what return_passes does not: the anchor tokens x0 and the feedback
     6	term f_k added to the anchor on pass k+1. Pipeline.sample checks at run time that the replayed
     7	output equals the model's own output bit for bit.
     8	
     9	Correction statistics for one transition k -> k+1, with GT target g and estimates x_k, x_{k+1}:
    10	  e_k = g - x_k,  D_k = x_{k+1} - x_k
    11	  r_k = |D_k| / |e_k|,  a_k = cos(e_k, D_k),  G_k = 2 r_k a_k - r_k^2
    12	G_k = (|e_k|^2 - |e_{k+1}|^2) / |e_k|^2 exactly, since |e_{k+1}|^2 = |e_k|^2 - 2<e_k, D_k> + |D_k|^2.
    13	Degenerate cases are explicit, never NaN, and checked in this order: |e_k| = 0 (estimate already
    14	exact, or an empty region) -> r, a, G are None (undefined) and counted as degenerate; otherwise
    15	|D_k| = 0 -> r = a = G = 0 (nothing changed).
    16	Text/non-text splits weight errors and updates by sqrt(c) and sqrt(1 - c), c = text coverage of
    17	each latent cell (8x8 pixel block) or pixel, so squared norms are coverage-weighted.
    18	"""
    19	import numpy as np
    20	import torch
    21	
    22	RMS_EPS = 1e-6  # models/lightningdit.py LightningDiT._loop_state
    23	
    24	
    25	def _prelude(model, x, t, r, z):
    26	    x0 = model.x_embedder(x)
    27	    te = model.t_embedder(t)
    28	    re = model.r_embedder(r) * (t - r).unsqueeze(-1) if model.r_embedder is not None else 0
    29	    c = te + re
    30	    c0 = model.t_block(c)
    31	    if model.z_dims is not None and z is not None:
    32	        z = model.mlp_ca(model.layer_norm(z[0]))
    33	    rope = None
    34	    if model.use_rope:
    35	        hw = x.shape[-1] // model.patch_size
    36	        train_hw = model.x_embedder.img_size[0] // model.patch_size
    37	        rope = model.feat_rope if hw == train_hw else model._get_dynamic_rope(hw, x.device, x0.dtype)
    38	    return x0, c0, c, z, rope
    39	
    40	
    41	def feedback(model, h, u_prev, x_in, t):
    42	    """The term added to the anchor on the next pass, recomputed from the model's modules."""
    43	    f = None
    44	    if model.loop_fuse is not None:
    45	        s = h
    46	        if model.loop_state_norm == 'rms':
    47	            hf = h.float()
    48	            s = (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)).to(h.dtype)
    49	        f = model.loop_fuse(s)
    50	    if model.loop_embed is not None:
    51	        z_t = x_in[:, -model.out_channels:]
    52	        e = model.loop_embed(z_t - t.reshape(-1, 1, 1, 1).to(z_t.dtype) * u_prev)
    53	        f = e if f is None else f + e
    54	    return f
    55	
    56	
    57	@torch.no_grad()
    58	def replay_passes(model, x, t, r, z, n_loops):
    59	    """Returns {'x0', 'hidden': [h_k], 'outputs': [u_k], 'feedback': [f_k for k < K]}; outputs[-1] is
    60	    the model's output for (x, t, r, z, n_loops)."""
    61	    assert x.shape[-1] == x.shape[-2]
    62	    x0, c0, c, zz, rope = _prelude(model, x, t, r, z)
    63	    hidden, outputs, fbs = [], [], []
    64	    h = u = None
    65	    for k in range(n_loops):
    66	        if h is None:
    67	            xk = x0
    68	        else:
    69	            f = feedback(model, h, u, x, t)
    70	            fbs.append(f)
    71	            xk = x0 + f
    72	        for block in model.blocks:
    73	            xk = block(xk, c0, zz, rope)
    74	        h = xk
    75	        u = model.unpatchify(model.final_layer(h, c))
    76	        hidden.append(h)
    77	        outputs.append(u)
    78	    return {'x0': x0, 'hidden': hidden, 'outputs': outputs, 'feedback': fbs}
    79	
    80	
    81	def correction_stats(target, est):
    82	    """Per sample and transition: lists r, a, G (float or None) for estimates est[0..K-1] (B, ...)."""
    83	    B = target.shape[0]
    84	    g = target.double().flatten(1)
    85	    xs = [e.double().flatten(1) for e in est]
    86	    out = {'r': [[] for _ in range(B)], 'a': [[] for _ in range(B)], 'G': [[] for _ in range(B)]}
    87	    for xk, xk1 in zip(xs[:-1], xs[1:]):
    88	        e, d = g - xk, xk1 - xk
    89	        ne, nd, dot = e.norm(dim=1), d.norm(dim=1), (e * d).sum(dim=1)
    90	        for b in range(B):
    91	            if ne[b] == 0:  # estimate already exact (or empty region): undefined, also with no update
    92	                vals = (None, None, None)
    93	            elif nd[b] == 0:
    94	                vals = (0.0, 0.0, 0.0)
    95	            else:
    96	                rr = float(nd[b] / ne[b])
    97	                aa = float(dot[b] / (ne[b] * nd[b]))
    98	                vals = (rr, aa, 2 * rr * aa - rr * rr)
    99	            for key, v in zip(('r', 'a', 'G'), vals):
   100	                out[key][b].append(v)
   101	    return out
   102	
   103	
   104	def weighted_correction_stats(target, est, weight):
   105	    """correction_stats on a region given by per-element weights in [0, 1] (broadcastable): errors and
   106	    updates are multiplied by sqrt(weight), so squared norms are weight-weighted sums. A 0/1 mask
   107	    restricts to the masked elements exactly."""
   108	    w = weight.double().clamp(0, 1).sqrt()
   109	    return correction_stats(target.double() * w, [e.double() * w for e in est])
   110	
   111	
   112	def feedback_ratio(f, x0):
   113	    """Per token ||f|| / ||x0||: (B, T) float64. A zero-norm anchor token is an error."""
   114	    nx = x0.double().norm(dim=-1)
   115	    assert bool((nx > 0).all()), 'anchor token with zero norm'
   116	    return f.double().norm(dim=-1) / nx
   117	
   118	
   119	def ratio_summary(rho, coverage=None):
   120	    """Per sample: mean and 95th percentile over tokens; with a token text-coverage map (T,) per sample
   121	    (B, T), coverage-weighted means inside (weight c) and outside (weight 1 - c) text."""
   122	    rho = rho.cpu().numpy()
   123	    out = {'mean': rho.mean(1).tolist(), 'p95': np.percentile(rho, 95, axis=1).tolist()}
   124	    if coverage is not None:
   125	        cov = np.asarray(coverage, dtype=np.float64)
   126	        win, wout = cov.sum(1), (1 - cov).sum(1)
   127	        out['text'] = [float((rho[b] * cov[b]).sum() / win[b]) if win[b] > 0 else None for b in range(len(rho))]
   128	        out['nontext'] = [float((rho[b] * (1 - cov[b])).sum() / wout[b]) if wout[b] > 0 else None
   129	                          for b in range(len(rho))]
   130	    return out
   131	
   132	
   133	def per_image_records(diag, z_gt, coverage=None, latent_coverage=None):
   134	    """Per-image diagnostic records from Pipeline.sample's diag for one batch.
   135	
   136	    Returns a list (B) of {'latent': {region: {'r','a','G'}: [n_steps][K-1]}, 'rho': {'mean','p95'
   137	    [,'text','nontext']}: [n_steps][K-1]}, region in all [, text, nontext]. z_gt: (B, C, h, w) ground-truth
   138	    latent; coverage: (B, T) token text coverage; latent_coverage: (B, h, w) latent-cell text coverage."""
   139	    B = z_gt.shape[0]
   140	    regions = {'all': None}
   141	    if latent_coverage is not None:
   142	        c = torch.as_tensor(np.asarray(latent_coverage), dtype=torch.float64)[:, None]
   143	        regions.update(text=c, nontext=1 - c)
   144	    recs = [{'latent': {g: {'r': [], 'a': [], 'G': []} for g in regions}, 'rho': {}} for _ in range(B)]
   145	    for z_hat, rho in zip(diag['z_hat'], diag['rho']):
   146	        for g, w in regions.items():
   147	            cs = correction_stats(z_gt.cpu(), z_hat) if w is None else weighted_correction_stats(z_gt.cpu(), z_hat, w)
   148	            for b in range(B):
   149	                for key in ('r', 'a', 'G'):
   150	                    recs[b]['latent'][g][key].append(cs[key][b])
   151	        rs = [ratio_summary(x, coverage) for x in rho]  # one per transition
   152	        for b in range(B):
   153	            for key in rs[0]:
   154	                recs[b]['rho'].setdefault(key, []).append([s[key][b] for s in rs])
   155	    return recs
   156	
   157	
   158	def pixel_records(decoded, gt, text_mask=None):
   159	    """Pixel-space r, a, G over the whole image and, with a (B, 1, H, W) text mask, inside/outside it.
   160	    decoded: [K] tensors (B, 3, H, W) in [0, 1]; gt: (B, 3, H, W) in [0, 1]."""
   161	    out = {'all': correction_stats(gt, decoded)}
   162	    if text_mask is not None:
   163	        out['text'] = weighted_correction_stats(gt, decoded, text_mask)
   164	        out['nontext'] = weighted_correction_stats(gt, decoded, 1 - text_mask)
   165	    B = gt.shape[0]
   166	    return [{region: {k: v[b] for k, v in st.items()} for region, st in out.items()} for b in range(B)]
   167	
   168	
   169	def flat_values(obj):
   170	    """All numbers in a nested dict/list structure (None skipped)."""
   171	    if isinstance(obj, dict):
   172	        return [v for x in obj.values() for v in flat_values(x)]
   173	    if isinstance(obj, (list, tuple)):
   174	        return [v for x in obj for v in flat_values(x)]
   175	    return [] if obj is None else [float(obj)]
   176	
   177	
   178	def mean_structure(items):
   179	    """Element-wise mean over a list of identically shaped nested structures, ignoring None.
   180	    Leaves become {'mean': float or None, 'n': count of non-None values}."""
   181	    first = items[0]
   182	    if isinstance(first, dict):
   183	        return {k: mean_structure([it[k] for it in items]) for k in first}
   184	    if isinstance(first, (list, tuple)):
   185	        return [mean_structure([it[i] for it in items]) for i in range(len(first))]
   186	    vals = [v for v in items if v is not None]
   187	    return {'mean': float(np.mean(vals)) if vals else None, 'n': len(vals)}

exec
/bin/bash -lc "git show 4a68425:looped_eval/data.py | nl -ba && git show 4a68425:eval_looped.py | nl -ba | sed -n '45,210p' && git show 4a68425:eval_looped.py | nl -ba | sed -n '210,430p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
    68	            'batch_size', 'save_images', 'pixel_diagnostics', 'annotations_sha256']
    69	# Value assumed for a compared key that an older manifest does not have.
    70	MANIFEST_DEFAULTS = {'pixel_diagnostics': 0, 'annotations_sha256': None}
    71	# 'diagnostics' in the manifest: False, or the version of the diagnostic record set. Version 1
    72	# (recorded as True) had rel_dh/rel_du only; version 2 added looped_eval.mech's records; version 3
    73	# splits the latent correction statistics into all/text/nontext. A unit of an older version asked
    74	# for again with --diagnostics fails loudly instead of being skipped.
    75	DIAGNOSTICS_VERSION = 3
    76	
    77	
    78	def unit_manifest(a, weight_path, args_json, dataset, pairs, scale, seed, n_steps, n_loops, cf):
    79	    """Everything that determines a unit's recorded numbers and outputs."""
    80	    return {
    81	        'manifest_version': MANIFEST_VERSION,
    82	        'weights': os.path.realpath(weight_path), 'weights_sha256': file_sha256(weight_path),
    83	        'args_json': os.path.realpath(args_json), 'args_json_sha256': file_sha256(args_json),
    84	        'dataset': dataset, 'pairs_sha256': pairs_fingerprint(pairs, scale), 'n_images': len(pairs),
    85	        'scale': scale, 'limit': a.limit, 'seed': seed, 'n_steps': n_steps, 'n_loops': n_loops,
    86	        'color_fix': cf, 'metrics': EVERY_SEED + (FIRST_SEED_ONLY if seed == a.nr_extra_seed else []),
    87	        'diagnostics': DIAGNOSTICS_VERSION if (a.diagnostics and n_loops > 1) else False,
    88	        'pixel_diagnostics': a.pixel_diagnostics if (a.diagnostics and n_loops > 1) else 0,
    89	        # text regions used by the diagnostics: corrected annotations must not be silently skipped
    90	        'annotations_sha256': (file_sha256(ANNOTATIONS[dataset]) if (a.diagnostics and n_loops > 1
    91	                                                                       and dataset in ANNOTATIONS) else None),
    92	        'noise': NOISE_DOC.strip(),
    93	        'batch_size': a.batch_size, 'save_images': a.save_images if seed == 0 else 0,
    94	        'backbone_check': a.backbone_check,  # recorded, not compared (does not change outputs)
    95	    }
    96	
    97	
    98	def unit_done(out_base, name, manifest, accept_legacy=False):
    99	    """False if not finished; True if finished with this manifest; raises on any mismatch."""
   100	    path = os.path.join(out_base, name + '.summary.json')
   101	    if not os.path.isfile(path):
   102	        return False
   103	    with open(path) as f:
   104	        summary = json.load(f)
   105	    old = summary.get('manifest')
   106	    if old is None:
   107	        if not accept_legacy:
   108	            raise SystemExit(f'{path}: finished unit is legacy (no manifest); pass --accept_legacy '
   109	                             f'to skip it, or use another --tag/--out_dir')
   110	        print(f'skip legacy unit (no manifest): {path}')
   111	        return True
   112	    keys = COMPARED
   113	    if 'manifest_version' not in old:  # version 1 (2026-12-11 ~20:25-20:45): no batch/save keys
   114	        if not accept_legacy:
   115	            raise SystemExit(f'{path}: finished unit has a version-1 manifest (save_images not '
   116	                             f'recorded); pass --accept_legacy to skip it, or use another --tag/--out_dir')
   117	        old = dict(old, batch_size=summary.get('batch_size'))
   118	        keys = [k for k in COMPARED if k != 'save_images']
   119	        print(f'skip version-1 unit (--accept_legacy; save_images not compared): {path}')
   120	    diff = [k for k in keys if old.get(k, MANIFEST_DEFAULTS.get(k)) != manifest.get(k)]
   121	    if diff:
   122	        raise SystemExit(f'{path}: finished unit has a different manifest for {diff}; '
   123	                         f'use another --tag/--out_dir (nothing was skipped or overwritten)')
   124	    return True
   125	
   126	
   127	def check_finite(name, values):
   128	    bad = [v for v in values if not math.isfinite(v)]
   129	    if bad:
   130	        raise ValueError(f'non-finite {name} values {bad[:5]}: unit not recorded')
   131	
   132	
   133	def diagnostic_records(pipe, a, dataset, batch, idx, diag, hq_u8):
   134	    """Per-image loop diagnostics (looped_eval.mech) for one batch (one sampling step): rel_dh/rel_du,
   135	    latent-space correction stats vs the GT latent and feedback/anchor ratio (both with text/non-text
   136	    splits on annotated datasets) and, for images with index < --pixel_diagnostics, pixel-space
   137	    correction stats."""
   138	    B = len(batch)
   139	    z_gt = pipe.encode_hq(hq_u8)
   140	    inst = instances_for(dataset, [p[0] for p in batch])
   141	    masks = [polygon_mask(i, hq_u8[0].shape[0]) for i in inst] if inst is not None else None
   142	    assert len(diag['z_hat']) == 1, 'diagnostics are defined for one sampling step only'
   143	    cov = lat_cov = None
   144	    if masks is not None:
   145	        grid = int(round(diag['rho'][0][0].shape[1] ** 0.5))
   146	        cov = np.stack([token_coverage(m, grid).ravel() for m in masks])
   147	        lat_cov = np.stack([token_coverage(m, z_gt.shape[-1]) for m in masks])  # (B, h, w) latent cells
   148	    recs = per_image_records(diag, z_gt, cov, lat_cov)
   149	    for k in range(B):
   150	        recs[k]['rel_dh'] = [s[k] for s in diag['rel_dh']]  # [n_steps][K-1]
   151	        recs[k]['rel_du'] = [s[k] for s in diag['rel_du']]
   152	    sel = [k for k in range(B) if idx[k] < a.pixel_diagnostics]
   153	    if sel:
   154	        gt = torch.from_numpy(np.stack([hq_u8[k] for k in sel])).permute(0, 3, 1, 2).double() / 255.0
   155	        tm = torch.from_numpy(np.stack([masks[k] for k in sel]))[:, None].double() if masks is not None else None
   156	        for z_hat in diag['z_hat']:  # per sampling step
   157	            dec = [(pipe.decode(zk[sel].to(pipe.device)) * 0.5 + 0.5).double().cpu() for zk in z_hat]
   158	            for j, px in zip(sel, pixel_records(dec, gt, tm)):
   159	                recs[j].setdefault('pixel', []).append(px)
   160	    check_finite('diagnostic', flat_values(recs))
   161	    return recs
   162	
   163	
   164	def mean(xs):
   165	    return float(np.mean(xs)) if len(xs) else None
   166	
   167	
   168	def parse():
   169	    p = argparse.ArgumentParser()
   170	    p.add_argument('--ckpt', required=True, help='released ckpt dir or a training run dir')
   171	    p.add_argument('--step', type=int, default=None, help='checkpoint step (run dirs only)')
   172	    p.add_argument('--weights', choices=['ema', 'raw'], default='ema')
   173	    p.add_argument('--tag', default=None, help='override the checkpoint tag used in output paths')
   174	    p.add_argument('--datasets', nargs='+', default=['realsr', 'screensr'], choices=sorted(DATASETS))
   175	    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
   176	    p.add_argument('--n_steps', nargs='+', type=int, default=[1])
   177	    p.add_argument('--n_loops', nargs='+', type=int, default=[1])
   178	    p.add_argument('--color_fix', nargs='+', default=['adain'], choices=COLOR_FIXES,
   179	                   help='adain is the locked protocol (plan 11.4, stage 0 item 1)')
   180	    p.add_argument('--out_dir', default='/mnt/sdf/hyunbin/LoopedVOSR/eval')
   181	    p.add_argument('--batch_size', type=int, default=8)
   182	    p.add_argument('--device', default='cuda')
   183	    p.add_argument('--save_images', type=int, default=16, help='save first N outputs per unit (seed 0 only)')
   184	    p.add_argument('--nr_extra_seed', type=int, default=None,
   185	                   help='NIQE and MANIQA are computed only for this seed; default: first of --seeds; '
   186	                        '-1: never; any other value must be in --seeds')
   187	    p.add_argument('--diagnostics', action='store_true',
   188	                   help='looped ckpts, n_loops > 1: per-pass change, latent correction stats vs the GT latent, '
   189	                        'feedback/anchor ratio (looped_eval.mech)')
   190	    p.add_argument('--pixel_diagnostics', type=int, default=0,
   191	                   help='with --diagnostics: decoded pixel-space correction stats for the first N images')
   192	    p.add_argument('--assert_same_backbone', default=None, metavar='CONTROL_CKPT',
   193	                   help='fail unless every non-feedback tensor equals this checkpoint\'s bit for bit')
   194	    p.add_argument('--backbone_step', type=int, default=None, help='step of --assert_same_backbone (run dirs)')
   195	    p.add_argument('--backbone_weights', choices=['ema', 'raw'], default='ema')
   196	    p.add_argument('--limit', type=int, default=None, help='first N images only (debug/cross-check)')
   197	    p.add_argument('--accept_legacy', action='store_true',
   198	                   help='skip finished units that have no manifest instead of failing')
   199	    a = p.parse_args()
   200	    a.backbone_check = None
   201	    if a.pixel_diagnostics and not a.diagnostics:
   202	        p.error('--pixel_diagnostics needs --diagnostics')
   203	    if a.diagnostics and any(n != 1 for n in a.n_steps):
   204	        # with r = t_next > 0 the model's output is not a clean-latent estimate, so the correction
   205	        # statistics against the GT would be mislabelled: diagnostics are one-step only
   206	        p.error('--diagnostics needs --n_steps 1')
   207	    if any(s < 0 for s in a.seeds):
   208	        p.error(f'--seeds must be >= 0, got {a.seeds}')
   209	    if a.nr_extra_seed is None:
   210	        a.nr_extra_seed = a.seeds[0]
   210	        a.nr_extra_seed = a.seeds[0]
   211	    elif a.nr_extra_seed != -1 and a.nr_extra_seed not in a.seeds:
   212	        p.error(f'--nr_extra_seed {a.nr_extra_seed} is not in --seeds {a.seeds}')
   213	    return a
   214	
   215	
   216	def run_config(pipe, metrics, a, tag, dataset, pairs, scale, seed, n_steps, n_loops, cfs, manifests):
   217	    out_base = os.path.join(a.out_dir, tag, dataset)
   218	    names = {cf: unit_name(seed, n_steps, n_loops, cf, a.limit) for cf in cfs}
   219	    metric_names = EVERY_SEED + (FIRST_SEED_ONLY if seed == a.nr_extra_seed else [])
   220	    rows = {cf: [] for cf in cfs}
   221	    diag_recs = []
   222	    t_model, t_model_warm, peak = 0.0, 0.0, 0
   223	    resident = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
   224	    for b0 in range(0, len(pairs), a.batch_size):
   225	        batch = pairs[b0:b0 + a.batch_size]
   226	        idx = list(range(b0, b0 + len(batch)))
   227	        if torch.cuda.is_available():
   228	            torch.cuda.synchronize()
   229	            torch.cuda.reset_peak_memory_stats()
   230	        t0 = time.perf_counter()
   231	        inputs = pipe.load_inputs([p[1] for p in batch], scale)
   232	        lq_latent, z_fea = pipe.encode(inputs)
   233	        noise = batch_noise(seed, idx, lq_latent.shape[1:])
   234	        latent, diag = pipe.sample(lq_latent, z_fea, noise, n_steps, n_loops, a.diagnostics)
   235	        sr_u8 = to_uint8(pipe.decode(latent))
   236	        if torch.cuda.is_available():
   237	            torch.cuda.synchronize()
   238	            peak = max(peak, torch.cuda.max_memory_allocated())
   239	        dt = time.perf_counter() - t0
   240	        t_model += dt
   241	        if b0 > 0:
   242	            t_model_warm += dt
   243	        hq_u8 = [np.asarray(Image.open(p[2]).convert('RGB')) for p in batch]
   244	        recs = diagnostic_records(pipe, a, dataset, batch, idx, diag, hq_u8) if diag else None
   245	        if recs:
   246	            diag_recs.extend(recs)
   247	        for cf in cfs:
   248	            fixed = [color_fix(sr, inp, cf) for sr, inp in zip(sr_u8, inputs)]
   249	            assert all(f.shape == h.shape for f, h in zip(fixed, hq_u8)), 'SR/HQ size mismatch'
   250	            sc = metrics(fixed, hq_u8, metric_names)
   251	            for m in metric_names:
   252	                check_finite(f'{cf}/{m}', sc[m])
   253	            for k, (stem, _, _) in enumerate(batch):
   254	                rows[cf].append({'index': idx[k], 'stem': stem, **{m: sc[m][k] for m in metric_names},
   255	                                 **(recs[k] if recs else {})})
   256	                if seed == 0 and idx[k] < a.save_images:
   257	                    d = os.path.join(out_base, names[cf] + '_images')
   258	                    os.makedirs(d, exist_ok=True)
   259	                    Image.fromarray(fixed[k]).save(os.path.join(d, stem + '.png'))
   260	        print(f'[{tag}/{dataset}/seed{seed}/steps{n_steps}/loops{n_loops}] '
   261	              f'{b0 + len(batch)}/{len(pairs)}', flush=True)
   262	
   263	    n = len(pairs)
   264	    n_warm = n - min(a.batch_size, n)
   265	    for cf in cfs:
   266	        summary = {
   267	            'tag': tag, 'dataset': dataset, 'seed': seed, 'n_steps': n_steps, 'n_loops': n_loops,
   268	            'color_fix': cf, 'n_images': n, 'limit': a.limit,
   269	            'weights': pipe.weight_path, 'model_loop_kwargs': pipe.model.loop_kwargs,
   270	            'shared_sampler': pipe.shared_sampler and not (a.diagnostics and n_loops > 1),
   271	            'metrics': {m: mean([r[m] for r in rows[cf]]) for m in metric_names},
   272	            'sec_per_image': t_model / n,
   273	            'sec_per_image_excl_first_batch': (t_model_warm / n_warm) if n_warm else None,
   274	            'peak_gpu_mem_gb': peak / 2**30, 'resident_gpu_mem_gb_before_unit': resident / 2**30,
   275	            'timing_scope': 'LQ load + resize + VAE encode + DINOv2 + sampling + decode + quantise; '
   276	                            'excludes colour fix and metrics; peak memory includes resident metric nets',
   277	            'transformer_passes_per_image': n_steps * n_loops,
   278	            'timing_includes_diagnostics': bool(diag_recs),
   279	            'batch_size': a.batch_size, 'noise': NOISE_DOC.strip(),
   280	            'torch': torch.__version__, 'manifest': manifests[cf],
   281	        }
   282	        if diag_recs:
   283	            summary['diagnostics'] = mean_structure([{k: v for k, v in r.items() if k != 'pixel'}
   284	                                                     for r in diag_recs])
   285	            pix = [r['pixel'] for r in diag_recs if 'pixel' in r]
   286	            if pix:
   287	                summary['diagnostics']['pixel'] = mean_structure(pix)
   288	        os.makedirs(out_base, exist_ok=True)
   289	        atomic_write(os.path.join(out_base, names[cf] + '.jsonl'),
   290	                     ''.join(json.dumps(r, allow_nan=False) + '\n' for r in rows[cf]))
   291	        atomic_write(os.path.join(out_base, names[cf] + '.summary.json'),
   292	                     json.dumps(summary, indent=1, allow_nan=False))
   293	        print(f'DONE {tag}/{dataset}/{names[cf]}: ' +
   294	              ' '.join(f'{m}={v:.4f}' for m, v in summary['metrics'].items()), flush=True)
   295	
   296	
   297	def main():
   298	    a = parse()
   299	    weight_path, args_json, tag = resolve_checkpoint(a.ckpt, a.step, a.weights)
   300	    tag = a.tag or tag
   301	    if a.assert_same_backbone:
   302	        control_path = resolve_checkpoint(a.assert_same_backbone, a.backbone_step, a.backbone_weights)[0]
   303	        a.backbone_check = backbone_check(weight_path, control_path)  # raises on any difference
   304	        print(f'backbone identical to {control_path}: {a.backbone_check["n_tensors"]} tensors')
   305	    pipe = None
   306	    metrics = None
   307	    for dataset in a.datasets:
   308	        pairs, scale = dataset_pairs(dataset)
   309	        if a.limit:
   310	            pairs = pairs[:a.limit]
   311	        out_base = os.path.join(a.out_dir, tag, dataset)
   312	        for seed in a.seeds:
   313	            for n_steps in a.n_steps:
   314	                for n_loops in a.n_loops:
   315	                    manifests = {cf: unit_manifest(a, weight_path, args_json, dataset, pairs, scale,
   316	                                                   seed, n_steps, n_loops, cf) for cf in a.color_fix}
   317	                    cfs = [cf for cf in a.color_fix
   318	                           if not unit_done(out_base, unit_name(seed, n_steps, n_loops, cf, a.limit),
   319	                                            manifests[cf], a.accept_legacy)]
   320	                    if not cfs:
   321	                        print(f'skip (done): {tag}/{dataset} seed{seed} steps{n_steps} loops{n_loops}')
   322	                        continue
   323	                    if pipe is None:
   324	                        pipe = Pipeline(weight_path, args_json, a.device)
   325	                        pipe.weight_path = weight_path
   326	                        if any(L > 1 for L in a.n_loops) and not pipe.model.is_looped:
   327	                            raise SystemExit(f'n_loops > 1 requested but {weight_path} has no loop '
   328	                                             f'feedback module (loop_fuse.*/loop_embed.*)')
   329	                        metrics = Metrics(EVERY_SEED + FIRST_SEED_ONLY, a.device)
   330	                    run_config(pipe, metrics, a, tag, dataset, pairs, scale, seed, n_steps, n_loops, cfs,
   331	                               manifests)
   332	
   333	
   334	if __name__ == '__main__':
   335	    main()

exec
/bin/bash -lc "git show 4a68425:looped_eval/text_regions.py | nl -ba && git show 4a68425:looped_eval/pipeline.py | nl -ba | sed -n '1,380p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	"""Ground-truth text regions (polygons) for the text benchmarks, as masks.
     2	
     3	Annotation format (both files): {stem: {"blur_category": str, "0": {"text_instances": [
     4	    {"bbox": [x0, y0, x1, y1], "text": str, "polygon": [[x, y], ...]}, ...]}}}
     5	in HQ (512x512) pixel coordinates. SA-Text test: 1000 crops, 2206 instances; Real-Text: 847 crops,
     6	1857 instances; every crop has at least one instance.
     7	"""
     8	import json
     9	import os
    10	
    11	import numpy as np
    12	import torch
    13	import torch.nn.functional as F
    14	from PIL import Image, ImageDraw
    15	
    16	_NV = '/mnt/nvme1n1/unit_dataset'
    17	ANNOTATIONS = {
    18	    'satext_lv1': f'{_NV}/satext/test_ann.json',
    19	    'satext_lv2': f'{_NV}/satext/test_ann.json',
    20	    'satext_lv3': f'{_NV}/satext/test_ann.json',
    21	    'realtext': f'{_NV}/real_text/realtext_ann.json',
    22	}
    23	_CACHE = {}
    24	
    25	
    26	def load_annotations(dataset):
    27	    """{stem: [instance dict, ...]} or None for datasets without text annotations."""
    28	    path = ANNOTATIONS.get(dataset)
    29	    if path is None:
    30	        return None
    31	    if path not in _CACHE:
    32	        with open(path) as f:
    33	            raw = json.load(f)
    34	        _CACHE[path] = {stem: [t for k, v in rec.items() if isinstance(v, dict)
    35	                               for t in v.get('text_instances', [])] for stem, rec in raw.items()}
    36	    return _CACHE[path]
    37	
    38	
    39	def instances_for(dataset, stems):
    40	    """Per stem, the annotated instances; asserts every stem is annotated."""
    41	    ann = load_annotations(dataset)
    42	    if ann is None:
    43	        return None
    44	    missing = [s for s in stems if s not in ann]
    45	    assert not missing, f'{dataset}: no annotation for {missing[:3]} ({os.path.basename(ANNOTATIONS[dataset])})'
    46	    return [ann[s] for s in stems]
    47	
    48	
    49	def polygon_mask(instances, size=512):
    50	    """float32 (size, size) array, 1 inside any instance polygon (PIL polygon fill, outline included)."""
    51	    img = Image.new('L', (size, size), 0)
    52	    draw = ImageDraw.Draw(img)
    53	    for t in instances:
    54	        pts = [(float(x), float(y)) for x, y in t['polygon']]
    55	        if len(pts) >= 3:
    56	            draw.polygon(pts, fill=1)
    57	    return np.asarray(img, dtype=np.float32)
    58	
    59	
    60	def token_coverage(pixel_mask, grid=32):
    61	    """Fraction of each token's pixel block covered by text: (grid, grid) array in [0, 1]."""
    62	    size = pixel_mask.shape[0]
    63	    assert pixel_mask.shape == (size, size) and size % grid == 0, pixel_mask.shape
    64	    m = torch.from_numpy(pixel_mask)[None, None]
    65	    return F.avg_pool2d(m, size // grid)[0, 0].numpy()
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
   110	LOOP_TRAIN_ONLY_KEYS = {'loop_max_depth', 'loop_min_depth', 'loop_grad_passes', 'loop_fuse_lr_mult', 'inloop_eval'}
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
   261	        diagnostics = diagnostics and n_loops > 1
   262	        if self.shared_sampler and not diagnostics:
   263	            return self.vosr.sample_onestep(self.model, lq_latent, venc_fea=z_fea, n_steps=n_steps,
   264	                                            n_loops=n_loops, noise=noise), None
   265	        # Local mirror of VOSR.sample_onestep (linear schedule) with supplied noise.
   266	        B = lq_latent.size(0)
   267	        t_seq = torch.linspace(1., 0., n_steps + 1, device=lq_latent.device)
   268	        z = noise
   269	        diag = {'rel_dh': [], 'rel_du': [], 'z_hat': [], 'rho': []} if diagnostics else None
   270	        for i in range(n_steps):
   271	            t_cur, t_next = t_seq[i], t_seq[i + 1]
   272	            inp = torch.cat([lq_latent, z], dim=1)
   273	            t, r = t_cur.repeat(B), t_next.repeat(B)
   274	            if n_loops == 1:
   275	                u = self.model(inp, t, r, z_fea)
   276	            elif not diagnostics:
   277	                u = self.model(inp, t, r, z_fea, n_loops=n_loops)
   278	            else:
   279	                u, passes = self.model(inp, t, r, z_fea, n_loops=n_loops, return_passes=True)
   280	                rep = replay_passes(self.model, inp, t, r, z_fea, n_loops)
   281	                check_replay(rep, passes, u, n_loops)
   282	                diag['rel_dh'].append(rel_changes(passes['hidden']))
   283	                diag['rel_du'].append(rel_changes(passes['outputs']))
   284	                diag['z_hat'].append([(z - t_cur * uk).cpu() for uk in passes['outputs']])
   285	                diag['rho'].append([feedback_ratio(f, rep['x0']).cpu() for f in rep['feedback']])
   286	            z = z - (t_cur - t_next) * u
   287	        return z, diag
   288	
   289	    @torch.no_grad()
   290	    def encode_hq(self, hq_u8):
   291	        """Ground-truth latent: HQ uint8 images through the same VAE path and mode as the LQ input."""
   292	        hq = torch.stack([torch.from_numpy(np.ascontiguousarray(h)).permute(2, 0, 1) for h in hq_u8])
   293	        hq = hq.to(self.device, torch.float32) / 255.0 * 2.0 - 1.0
   294	        return encode_dispatch(self.vae, hq, self.args, self.device)[0]
   295	
   296	    @torch.no_grad()
   297	    def decode(self, latent):
   298	        return decode_dispatch(self.vae, latent, self.args, None, None, self.light_decoder)
   299	
   300	
   301	def check_replay(rep, passes, u, n_loops):
   302	    """The replay must reproduce the model's return_passes exactly: n_loops entries in every list,
   303	    each equal, and the sampled output u equal to the last output."""
   304	    for name in ('hidden', 'outputs'):
   305	        if not (len(rep[name]) == len(passes[name]) == n_loops):
   306	            raise RuntimeError(f'{name}: {len(rep[name])} replayed and {len(passes[name])} returned passes, '
   307	                               f'expected {n_loops}')
   308	        for k, (a, b) in enumerate(zip(rep[name], passes[name])):
   309	            if not torch.equal(a, b):
   310	                raise RuntimeError(f'replayed {name}[{k}] differs from the model: update looped_eval/mech.py')
   311	    if not (torch.equal(u, passes['outputs'][-1]) and torch.equal(u, rep['outputs'][-1])):
   312	        raise RuntimeError('sampled output differs from the last returned/replayed output')
   313	    if len(rep['feedback']) != n_loops - 1:
   314	        raise RuntimeError(f'{len(rep["feedback"])} feedback terms for {n_loops} passes')
   315	
   316	
   317	def rel_changes(xs):
   318	    """[B][K-1] list: ||x_k - x_{k-1}|| / ||x_{k-1}|| per sample, per consecutive pass pair."""
   319	    out = []
   320	    for a, b in zip(xs[:-1], xs[1:]):
   321	        a, b = a.float().flatten(1), b.float().flatten(1)
   322	        out.append(((b - a).norm(dim=1) / a.norm(dim=1).clamp_min(1e-12)).cpu())
   323	    return torch.stack(out, 1).tolist() if out else []
   324	
   325	
   326	def to_uint8(sr_tensor):
   327	    """Released quantisation: ToPILImage()(x[0].cpu()*0.5+0.5), i.e. mul(255).byte() (truncation).
   328	    sr_tensor is already clamped to [-1, 1] by decode_latent. Returns list of HxWx3 uint8 arrays."""
   329	    x = sr_tensor.cpu() * 0.5 + 0.5
   330	    return [np.asarray(transforms.ToPILImage()(x[i])) for i in range(x.shape[0])]
   331	
   332	
   333	def color_fix(sr_u8, input_img, mode):
   334	    """Released colour fix applied to the quantised output; returns HxWx3 uint8."""
   335	    if mode == 'nofix':
   336	        return sr_u8
   337	    sr = Image.fromarray(sr_u8)
   338	    fn = {'wavelet': ref.wavelet_color_fix, 'adain': ref.adain_color_fix}[mode]
   339	    return np.asarray(fn(sr, input_img))

exec
/bin/bash -lc "python -c 'import os,re,collections
exts={\".png\",\".jpg\",\".jpeg\",\".bmp\",\".tif\",\".tiff\",\".webp\"}
ds={\"satext_lv1\":\"/mnt/nvme1n1/unit_dataset/satext_test_level_deg/lv1\",\"satext_lv2\":\"/mnt/nvme1n1/unit_dataset/satext_test_level_deg/lv2\",\"satext_lv3\":\"/mnt/nvme1n1/unit_dataset/satext_test_level_deg/lv3\",\"realtext\":\"/mnt/nvme1n1/unit_dataset/real_text/LQ\",\"realsr\":\"/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_LR\",\"screensr\":\"/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/LR_512\"}
pat={\"satext\":re.compile(r\""'^(sa_'"\\d+)_crop_\\d+"'$"),"realtext":re.compile(r"''^(.+?)_(?:x4(?:_'"\\d+)?|HR)_crop_\\d+"'$"),"realsr":re.compile(r"''^((?:Canon|Nikon)_'"\\d+)_LR4"'$"),"screensr":re.compile(r"''^('"\\d{3})"'$")}
allst={}
for d,p in ds.items():
 st=sorted(os.path.splitext(f)[0] for f in os.listdir(p) if os.path.splitext(f)[1].lower() in exts); allst[d]=st
 fam="satext" if d.startswith("satext") else d; bad=[]; c=collections.Counter()
 for s in st:
  m=pat[fam].match(s)
  if not m: bad.append(s)
  else:c[m.group(1)]+=1
 print(d,"stems",len(st),"sources",len(c),"sizes",dict(sorted(collections.Counter(c.values()).items())),"bad",bad[:20])
 if d=="realtext":
  print("realtext max",[(k,v) for k,v in c.items() if v==max(c.values())])
  print("realtext sources",sorted(c))
print("satext stem sets equal",allst["satext_lv1"]==allst["satext_lv2"]==allst["satext_lv3"])
'"'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 17ms:
satext_lv1 stems 1000 sources 986 sizes {1: 972, 2: 14} bad []
satext_lv2 stems 1000 sources 986 sizes {1: 972, 2: 14} bad []
satext_lv3 stems 1000 sources 986 sizes {1: 972, 2: 14} bad []
realtext stems 847 sources 235 sizes {1: 101, 2: 37, 3: 27, 4: 23, 5: 10, 6: 9, 7: 5, 8: 2, 9: 5, 10: 2, 11: 2, 15: 1, 17: 2, 19: 2, 21: 2, 22: 1, 25: 1, 27: 3} bad []
realtext max [('IMG_227', 27), ('sony_50', 27), ('sony_51', 27)]
realtext sources ['Canon_001', 'Canon_013', 'Canon_027', 'Canon_033', 'Canon_085', 'Canon_089', 'Canon_105', 'Canon_115', 'Canon_12', 'Canon_127', 'Canon_130', 'Canon_144', 'Canon_156', 'Canon_163', 'Canon_181', 'Canon_19', 'Canon_21', 'Canon_24', 'Canon_26', 'Canon_28', 'Canon_29', 'Canon_30', 'Canon_31', 'Canon_32', 'Canon_33', 'Canon_34', 'Canon_35', 'Canon_36', 'Canon_37', 'Canon_41', 'Canon_44', 'Canon_45', 'Canon_47', 'Canon_5', 'Canon_51', 'Canon_53', 'Canon_58', 'Canon_59', 'Canon_6', 'Canon_60', 'Canon_61', 'Canon_62', 'Canon_63', 'Canon_64', 'Canon_67', 'Canon_7', 'Canon_8', 'Canon_81', 'Canon_83', 'Canon_95', 'DSC_0972', 'DSC_0976', 'DSC_0980', 'DSC_0984', 'DSC_1001', 'DSC_1011', 'DSC_1023', 'DSC_1045', 'DSC_1049', 'DSC_1085', 'DSC_1221', 'DSC_1229', 'DSC_1237', 'DSC_1249', 'DSC_1253', 'DSC_1257', 'DSC_1261', 'DSC_1265', 'DSC_1278', 'DSC_1298', 'DSC_1302', 'DSC_1306', 'DSC_1310', 'DSC_1314', 'DSC_1318', 'DSC_1322', 'DSC_1330', 'DSC_1334', 'DSC_1342', 'DSC_1346', 'DSC_1358', 'DSC_1370', 'DSC_1382', 'DSC_1470', 'IMG_108', 'IMG_110', 'IMG_158', 'IMG_171', 'IMG_172', 'IMG_174', 'IMG_186', 'IMG_187', 'IMG_199', 'IMG_202', 'IMG_204', 'IMG_211', 'IMG_212', 'IMG_224', 'IMG_225', 'IMG_227', 'IMG_228', 'IMG_229', 'Nikon_001', 'Nikon_002', 'Nikon_003', 'Nikon_005', 'Nikon_010', 'Nikon_011', 'Nikon_013', 'Nikon_014', 'Nikon_017', 'Nikon_020', 'Nikon_022', 'Nikon_025', 'Nikon_030', 'Nikon_031', 'Nikon_032', 'Nikon_033', 'Nikon_034', 'Nikon_035', 'Nikon_039', 'Nikon_041', 'Nikon_049', 'Nikon_051', 'Nikon_057', 'Nikon_060', 'Nikon_066', 'Nikon_069', 'Nikon_072', 'Nikon_074', 'Nikon_087', 'Nikon_090', 'Nikon_093', 'Nikon_095', 'Nikon_107', 'Nikon_110', 'Nikon_119', 'Nikon_132', 'Nikon_140', 'Nikon_144', 'Nikon_165', 'Nikon_175', 'Nikon_176', 'Nikon_179', 'Nikon_184', 'Nikon_185', 'Nikon_188', 'Nikon_199', 'P1140357', 'P1160524', 'P1160550', 'P1160558', 'P1160562', 'P1160566', 'P1160579', 'P1160584', 'P1160588', 'P1160612', 'P1160620', 'P1160646', 'P1160740', 'P1160744', 'P1160764', 'P1160768', 'P1160772', 'P1160776', 'P1160780', 'P1160784', 'P1160816', 'P1160820', 'P1171006', 'P1171018', 'P1171035', 'P1171116', 'panasonic_100', 'panasonic_102', 'panasonic_107', 'panasonic_109', 'panasonic_113', 'panasonic_114', 'panasonic_115', 'panasonic_118', 'panasonic_119', 'panasonic_137', 'panasonic_138', 'panasonic_146', 'panasonic_151', 'panasonic_152', 'panasonic_153', 'panasonic_154', 'panasonic_155', 'panasonic_165', 'panasonic_166', 'panasonic_167', 'panasonic_171', 'panasonic_172', 'panasonic_185', 'panasonic_195', 'panasonic_198', 'panasonic_228', 'panasonic_36', 'panasonic_38', 'panasonic_44', 'panasonic_63', 'panasonic_80', 'panasonic_84', 'sony_131', 'sony_159', 'sony_165', 'sony_166', 'sony_171', 'sony_172', 'sony_173', 'sony_181', 'sony_182', 'sony_185', 'sony_193', 'sony_195', 'sony_201', 'sony_21', 'sony_38', 'sony_4', 'sony_44', 'sony_48', 'sony_50', 'sony_51', 'sony_54', 'sony_6', 'sony_64', 'sony_7', 'sony_74', 'sony_77', 'sony_78', 'sony_83', 'sony_85']
realsr stems 100 sources 100 sizes {1: 100} bad []
screensr stems 130 sources 130 sizes {1: 130} bad []
satext stem sets equal True

exec
/bin/bash -lc 'git diff --no-ext-diff --unified=20 430994f 4a68425 -- eval_looped.py looped_eval/analyze.py looped_eval/mech.py looped_eval/pipeline.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
diff --git a/eval_looped.py b/eval_looped.py
index f7995d0..f520ca3 100644
--- a/eval_looped.py
+++ b/eval_looped.py
@@ -11,97 +11,101 @@ be finite, otherwise the unit fails and nothing is written.
 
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
 
 from looped_eval.pipeline import Pipeline, resolve_checkpoint, to_uint8, color_fix, COLOR_FIXES, backbone_check
 from looped_eval.data import DATASETS, dataset_pairs
 from looped_eval.noise import batch_noise, __doc__ as NOISE_DOC
 from looped_eval.metrics import Metrics, EVERY_SEED, FIRST_SEED_ONLY
 from looped_eval.mech import per_image_records, pixel_records, flat_values, mean_structure
-from looped_eval.text_regions import instances_for, polygon_mask, token_coverage
+from looped_eval.text_regions import ANNOTATIONS, instances_for, polygon_mask, token_coverage
 
 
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
-            'batch_size', 'save_images', 'pixel_diagnostics']
+            'batch_size', 'save_images', 'pixel_diagnostics', 'annotations_sha256']
 # Value assumed for a compared key that an older manifest does not have.
-MANIFEST_DEFAULTS = {'pixel_diagnostics': 0}
+MANIFEST_DEFAULTS = {'pixel_diagnostics': 0, 'annotations_sha256': None}
 # 'diagnostics' in the manifest: False, or the version of the diagnostic record set. Version 1
-# (recorded as True) had rel_dh/rel_du only; version 2 adds looped_eval.mech's records, so a
-# version-1 unit asked for again with --diagnostics fails loudly instead of being skipped.
-DIAGNOSTICS_VERSION = 2
+# (recorded as True) had rel_dh/rel_du only; version 2 added looped_eval.mech's records; version 3
+# splits the latent correction statistics into all/text/nontext. A unit of an older version asked
+# for again with --diagnostics fails loudly instead of being skipped.
+DIAGNOSTICS_VERSION = 3
 
 
 def unit_manifest(a, weight_path, args_json, dataset, pairs, scale, seed, n_steps, n_loops, cf):
     """Everything that determines a unit's recorded numbers and outputs."""
     return {
         'manifest_version': MANIFEST_VERSION,
         'weights': os.path.realpath(weight_path), 'weights_sha256': file_sha256(weight_path),
         'args_json': os.path.realpath(args_json), 'args_json_sha256': file_sha256(args_json),
         'dataset': dataset, 'pairs_sha256': pairs_fingerprint(pairs, scale), 'n_images': len(pairs),
         'scale': scale, 'limit': a.limit, 'seed': seed, 'n_steps': n_steps, 'n_loops': n_loops,
         'color_fix': cf, 'metrics': EVERY_SEED + (FIRST_SEED_ONLY if seed == a.nr_extra_seed else []),
         'diagnostics': DIAGNOSTICS_VERSION if (a.diagnostics and n_loops > 1) else False,
         'pixel_diagnostics': a.pixel_diagnostics if (a.diagnostics and n_loops > 1) else 0,
+        # text regions used by the diagnostics: corrected annotations must not be silently skipped
+        'annotations_sha256': (file_sha256(ANNOTATIONS[dataset]) if (a.diagnostics and n_loops > 1
+                                                                       and dataset in ANNOTATIONS) else None),
         'noise': NOISE_DOC.strip(),
         'batch_size': a.batch_size, 'save_images': a.save_images if seed == 0 else 0,
         'backbone_check': a.backbone_check,  # recorded, not compared (does not change outputs)
     }
 
 
 def unit_done(out_base, name, manifest, accept_legacy=False):
     """False if not finished; True if finished with this manifest; raises on any mismatch."""
     path = os.path.join(out_base, name + '.summary.json')
     if not os.path.isfile(path):
         return False
     with open(path) as f:
         summary = json.load(f)
     old = summary.get('manifest')
     if old is None:
         if not accept_legacy:
             raise SystemExit(f'{path}: finished unit is legacy (no manifest); pass --accept_legacy '
                              f'to skip it, or use another --tag/--out_dir')
         print(f'skip legacy unit (no manifest): {path}')
         return True
@@ -110,52 +114,55 @@ def unit_done(out_base, name, manifest, accept_legacy=False):
         if not accept_legacy:
             raise SystemExit(f'{path}: finished unit has a version-1 manifest (save_images not '
                              f'recorded); pass --accept_legacy to skip it, or use another --tag/--out_dir')
         old = dict(old, batch_size=summary.get('batch_size'))
         keys = [k for k in COMPARED if k != 'save_images']
         print(f'skip version-1 unit (--accept_legacy; save_images not compared): {path}')
     diff = [k for k in keys if old.get(k, MANIFEST_DEFAULTS.get(k)) != manifest.get(k)]
     if diff:
         raise SystemExit(f'{path}: finished unit has a different manifest for {diff}; '
                          f'use another --tag/--out_dir (nothing was skipped or overwritten)')
     return True
 
 
 def check_finite(name, values):
     bad = [v for v in values if not math.isfinite(v)]
     if bad:
         raise ValueError(f'non-finite {name} values {bad[:5]}: unit not recorded')
 
 
 def diagnostic_records(pipe, a, dataset, batch, idx, diag, hq_u8):
-    """Per-image loop diagnostics (looped_eval.mech) for one batch: rel_dh/rel_du, latent-space
-    correction stats vs the GT latent, feedback/anchor ratio (with text/non-text split on annotated
-    datasets) and, for images with index < --pixel_diagnostics, pixel-space correction stats."""
+    """Per-image loop diagnostics (looped_eval.mech) for one batch (one sampling step): rel_dh/rel_du,
+    latent-space correction stats vs the GT latent and feedback/anchor ratio (both with text/non-text
+    splits on annotated datasets) and, for images with index < --pixel_diagnostics, pixel-space
+    correction stats."""
     B = len(batch)
     z_gt = pipe.encode_hq(hq_u8)
     inst = instances_for(dataset, [p[0] for p in batch])
     masks = [polygon_mask(i, hq_u8[0].shape[0]) for i in inst] if inst is not None else None
-    cov = None
+    assert len(diag['z_hat']) == 1, 'diagnostics are defined for one sampling step only'
+    cov = lat_cov = None
     if masks is not None:
         grid = int(round(diag['rho'][0][0].shape[1] ** 0.5))
         cov = np.stack([token_coverage(m, grid).ravel() for m in masks])
-    recs = per_image_records(diag, z_gt, cov)
+        lat_cov = np.stack([token_coverage(m, z_gt.shape[-1]) for m in masks])  # (B, h, w) latent cells
+    recs = per_image_records(diag, z_gt, cov, lat_cov)
     for k in range(B):
         recs[k]['rel_dh'] = [s[k] for s in diag['rel_dh']]  # [n_steps][K-1]
         recs[k]['rel_du'] = [s[k] for s in diag['rel_du']]
     sel = [k for k in range(B) if idx[k] < a.pixel_diagnostics]
     if sel:
         gt = torch.from_numpy(np.stack([hq_u8[k] for k in sel])).permute(0, 3, 1, 2).double() / 255.0
         tm = torch.from_numpy(np.stack([masks[k] for k in sel]))[:, None].double() if masks is not None else None
         for z_hat in diag['z_hat']:  # per sampling step
             dec = [(pipe.decode(zk[sel].to(pipe.device)) * 0.5 + 0.5).double().cpu() for zk in z_hat]
             for j, px in zip(sel, pixel_records(dec, gt, tm)):
                 recs[j].setdefault('pixel', []).append(px)
     check_finite('diagnostic', flat_values(recs))
     return recs
 
 
 def mean(xs):
     return float(np.mean(xs)) if len(xs) else None
 
 
 def parse():
@@ -176,40 +183,44 @@ def parse():
     p.add_argument('--save_images', type=int, default=16, help='save first N outputs per unit (seed 0 only)')
     p.add_argument('--nr_extra_seed', type=int, default=None,
                    help='NIQE and MANIQA are computed only for this seed; default: first of --seeds; '
                         '-1: never; any other value must be in --seeds')
     p.add_argument('--diagnostics', action='store_true',
                    help='looped ckpts, n_loops > 1: per-pass change, latent correction stats vs the GT latent, '
                         'feedback/anchor ratio (looped_eval.mech)')
     p.add_argument('--pixel_diagnostics', type=int, default=0,
                    help='with --diagnostics: decoded pixel-space correction stats for the first N images')
     p.add_argument('--assert_same_backbone', default=None, metavar='CONTROL_CKPT',
                    help='fail unless every non-feedback tensor equals this checkpoint\'s bit for bit')
     p.add_argument('--backbone_step', type=int, default=None, help='step of --assert_same_backbone (run dirs)')
     p.add_argument('--backbone_weights', choices=['ema', 'raw'], default='ema')
     p.add_argument('--limit', type=int, default=None, help='first N images only (debug/cross-check)')
     p.add_argument('--accept_legacy', action='store_true',
                    help='skip finished units that have no manifest instead of failing')
     a = p.parse_args()
     a.backbone_check = None
     if a.pixel_diagnostics and not a.diagnostics:
         p.error('--pixel_diagnostics needs --diagnostics')
+    if a.diagnostics and any(n != 1 for n in a.n_steps):
+        # with r = t_next > 0 the model's output is not a clean-latent estimate, so the correction
+        # statistics against the GT would be mislabelled: diagnostics are one-step only
+        p.error('--diagnostics needs --n_steps 1')
     if any(s < 0 for s in a.seeds):
         p.error(f'--seeds must be >= 0, got {a.seeds}')
     if a.nr_extra_seed is None:
         a.nr_extra_seed = a.seeds[0]
     elif a.nr_extra_seed != -1 and a.nr_extra_seed not in a.seeds:
         p.error(f'--nr_extra_seed {a.nr_extra_seed} is not in --seeds {a.seeds}')
     return a
 
 
 def run_config(pipe, metrics, a, tag, dataset, pairs, scale, seed, n_steps, n_loops, cfs, manifests):
     out_base = os.path.join(a.out_dir, tag, dataset)
     names = {cf: unit_name(seed, n_steps, n_loops, cf, a.limit) for cf in cfs}
     metric_names = EVERY_SEED + (FIRST_SEED_ONLY if seed == a.nr_extra_seed else [])
     rows = {cf: [] for cf in cfs}
     diag_recs = []
     t_model, t_model_warm, peak = 0.0, 0.0, 0
     resident = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
     for b0 in range(0, len(pairs), a.batch_size):
         batch = pairs[b0:b0 + a.batch_size]
         idx = list(range(b0, b0 + len(batch)))
diff --git a/looped_eval/analyze.py b/looped_eval/analyze.py
index fe42cfc..8eb71e9 100644
--- a/looped_eval/analyze.py
+++ b/looped_eval/analyze.py
@@ -1,196 +1,245 @@
 """Paired gains between finished evaluation units, with a cluster bootstrap over source images.
 
 For a metric Q oriented so that higher is better (LPIPS, DISTS, NIQE are negated), image i and seed s:
   d_{i,s} = Q(B) - Q(A)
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
 """
 import argparse
 import json
 import os
 import re
 
 import numpy as np
 
 LOWER_IS_BETTER = {'lpips', 'dists', 'niqe'}
 DEFAULT_METRICS = ['psnr_y', 'ssim_y', 'lpips', 'dists', 'musiq', 'niqe', 'maniqa']
 DEFAULT_TRANSITIONS = ['1-2', '2-4', '4-8', '8-16', '1-4']
 PAIR_FIELDS = ('dataset', 'seed', 'n_steps', 'color_fix', 'limit', 'n_images')
 
 
 class PairingError(ValueError):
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
-    """side = (tag, n_loops). Returns (stems, {metric: (n_images,) seed-averaged d_i}, seeds_used) or
-    None if either side has no finished unit for any seed. Raises PairingError on disagreement."""
+    """side = (tag, n_loops). Returns (stems, {metric: (n_images,) seed-averaged d_i}, seeds_used,
+    identities of side A, identities of side B) or None if either side has no finished unit for any
+    seed. Raises PairingError on disagreement."""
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
+    ids_a = {identity(units[s][0][0]) for s in seeds}
+    ids_b = {identity(units[s][1][0]) for s in seeds}
     # average over the seeds where the metric exists (NIQE/MANIQA: first seed only)
-    return stems, {m: np.mean(v, axis=0) for m, v in d.items()}, {m: len(v) for m, v in d.items()}
+    return stems, {m: np.mean(v, axis=0) for m, v in d.items()}, {m: len(v) for m, v in d.items()}, ids_a, ids_b
 
 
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
                     c.extend(clusters)
         levels = [ds for ds in a.datasets if ds.startswith('satext_')]
         if len(levels) > 1:
             for m, (v, c) in pooled.items():
                 n_levels = sum(1 for r in results if r['comparison'] == name and r['metric'] == m
                                and r['dataset'] in levels)
                 if n_levels == len(levels):
                     r = cluster_bootstrap(v, c, a.n_boot, a.boot_seed)
                     results.append({'comparison': name, 'dataset': 'satext_all', 'metric': m,
-                                    'n_seeds': None, **r})
+                                    'n_seeds': None, 'identity_verified': verified, **r})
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
+    p.add_argument('--allow_unverified_identity', action='store_true',
+                   help='compare units without manifests (no checkpoint identity); marked in the output')
     return p.parse_args(argv)
 
 
 def main(argv=None):
     a = parse(argv)
     results = analyze(a)
     print(f'{"comparison":40s} {"dataset":11s} {"metric":7s} {"mean":>9s} {"95% CI":>21s} {"imgs":>5s} {"srcs":>5s}')
     for r in results:
         print(f'{r["comparison"]:40s} {r["dataset"]:11s} {r["metric"]:7s} {r["mean"]:+9.4f} '
-              f'[{r["lo"]:+9.4f}, {r["hi"]:+9.4f}] {r["n_units"]:5d} {r["n_clusters"]:5d}')
+              f'[{r["lo"]:+9.4f}, {r["hi"]:+9.4f}] {r["n_units"]:5d} {r["n_clusters"]:5d}'
+              + ('' if r['identity_verified'] else '  IDENTITY NOT VERIFIED'))
     if a.out:
         with open(a.out, 'w') as f:
             json.dump({'args': vars(a), 'oriented': 'higher is better (lpips, dists, niqe negated)',
                        'results': results}, f, indent=1, allow_nan=False)
     return results
 
 
 if __name__ == '__main__':
     main()
diff --git a/looped_eval/mech.py b/looped_eval/mech.py
index cadff56..4dbd0b9 100644
--- a/looped_eval/mech.py
+++ b/looped_eval/mech.py
@@ -1,34 +1,37 @@
 """Mechanistic loop diagnostics: replay of the looped forward pass and per-pass statistics.
 
 replay_passes re-runs LightningDiT.forward_flexible from the model's own modules (x_embedder,
 t/r embedders, t_block, layer_norm/mlp_ca, blocks, final_layer, loop_fuse, loop_embed) without
 changing the model, exposing what return_passes does not: the anchor tokens x0 and the feedback
 term f_k added to the anchor on pass k+1. Pipeline.sample checks at run time that the replayed
 output equals the model's own output bit for bit.
 
 Correction statistics for one transition k -> k+1, with GT target g and estimates x_k, x_{k+1}:
   e_k = g - x_k,  D_k = x_{k+1} - x_k
   r_k = |D_k| / |e_k|,  a_k = cos(e_k, D_k),  G_k = 2 r_k a_k - r_k^2
 G_k = (|e_k|^2 - |e_{k+1}|^2) / |e_k|^2 exactly, since |e_{k+1}|^2 = |e_k|^2 - 2<e_k, D_k> + |D_k|^2.
-Degenerate cases are explicit, never NaN: |D_k| = 0 -> r = a = G = 0 (nothing changed);
-|e_k| = 0 (estimate already exact) -> r, a, G are None (undefined) and counted as degenerate.
+Degenerate cases are explicit, never NaN, and checked in this order: |e_k| = 0 (estimate already
+exact, or an empty region) -> r, a, G are None (undefined) and counted as degenerate; otherwise
+|D_k| = 0 -> r = a = G = 0 (nothing changed).
+Text/non-text splits weight errors and updates by sqrt(c) and sqrt(1 - c), c = text coverage of
+each latent cell (8x8 pixel block) or pixel, so squared norms are coverage-weighted.
 """
 import numpy as np
 import torch
 
 RMS_EPS = 1e-6  # models/lightningdit.py LightningDiT._loop_state
 
 
 def _prelude(model, x, t, r, z):
     x0 = model.x_embedder(x)
     te = model.t_embedder(t)
     re = model.r_embedder(r) * (t - r).unsqueeze(-1) if model.r_embedder is not None else 0
     c = te + re
     c0 = model.t_block(c)
     if model.z_dims is not None and z is not None:
         z = model.mlp_ca(model.layer_norm(z[0]))
     rope = None
     if model.use_rope:
         hw = x.shape[-1] // model.patch_size
         train_hw = model.x_embedder.img_size[0] // model.patch_size
         rope = model.feat_rope if hw == train_hw else model._get_dynamic_rope(hw, x.device, x0.dtype)
@@ -68,106 +71,114 @@ def replay_passes(model, x, t, r, z, n_loops):
             xk = x0 + f
         for block in model.blocks:
             xk = block(xk, c0, zz, rope)
         h = xk
         u = model.unpatchify(model.final_layer(h, c))
         hidden.append(h)
         outputs.append(u)
     return {'x0': x0, 'hidden': hidden, 'outputs': outputs, 'feedback': fbs}
 
 
 def correction_stats(target, est):
     """Per sample and transition: lists r, a, G (float or None) for estimates est[0..K-1] (B, ...)."""
     B = target.shape[0]
     g = target.double().flatten(1)
     xs = [e.double().flatten(1) for e in est]
     out = {'r': [[] for _ in range(B)], 'a': [[] for _ in range(B)], 'G': [[] for _ in range(B)]}
     for xk, xk1 in zip(xs[:-1], xs[1:]):
         e, d = g - xk, xk1 - xk
         ne, nd, dot = e.norm(dim=1), d.norm(dim=1), (e * d).sum(dim=1)
         for b in range(B):
-            if nd[b] == 0:
-                vals = (0.0, 0.0, 0.0)
-            elif ne[b] == 0:
+            if ne[b] == 0:  # estimate already exact (or empty region): undefined, also with no update
                 vals = (None, None, None)
+            elif nd[b] == 0:
+                vals = (0.0, 0.0, 0.0)
             else:
                 rr = float(nd[b] / ne[b])
                 aa = float(dot[b] / (ne[b] * nd[b]))
                 vals = (rr, aa, 2 * rr * aa - rr * rr)
             for key, v in zip(('r', 'a', 'G'), vals):
                 out[key][b].append(v)
     return out
 
 
-def masked_correction_stats(target, est, mask):
-    """correction_stats restricted to the elements where mask (broadcastable, 0/1) is 1."""
-    m = mask.bool().expand_as(target)
-    sel = lambda x: torch.where(m, x, torch.zeros_like(x))  # noqa: E731  zeros outside: no contribution
-    return correction_stats(sel(target), [sel(e) for e in est])
+def weighted_correction_stats(target, est, weight):
+    """correction_stats on a region given by per-element weights in [0, 1] (broadcastable): errors and
+    updates are multiplied by sqrt(weight), so squared norms are weight-weighted sums. A 0/1 mask
+    restricts to the masked elements exactly."""
+    w = weight.double().clamp(0, 1).sqrt()
+    return correction_stats(target.double() * w, [e.double() * w for e in est])
 
 
 def feedback_ratio(f, x0):
     """Per token ||f|| / ||x0||: (B, T) float64. A zero-norm anchor token is an error."""
     nx = x0.double().norm(dim=-1)
     assert bool((nx > 0).all()), 'anchor token with zero norm'
     return f.double().norm(dim=-1) / nx
 
 
 def ratio_summary(rho, coverage=None):
     """Per sample: mean and 95th percentile over tokens; with a token text-coverage map (T,) per sample
     (B, T), coverage-weighted means inside (weight c) and outside (weight 1 - c) text."""
     rho = rho.cpu().numpy()
     out = {'mean': rho.mean(1).tolist(), 'p95': np.percentile(rho, 95, axis=1).tolist()}
     if coverage is not None:
         cov = np.asarray(coverage, dtype=np.float64)
         win, wout = cov.sum(1), (1 - cov).sum(1)
         out['text'] = [float((rho[b] * cov[b]).sum() / win[b]) if win[b] > 0 else None for b in range(len(rho))]
         out['nontext'] = [float((rho[b] * (1 - cov[b])).sum() / wout[b]) if wout[b] > 0 else None
                           for b in range(len(rho))]
     return out
 
 
-def per_image_records(diag, z_gt, coverage=None):
+def per_image_records(diag, z_gt, coverage=None, latent_coverage=None):
     """Per-image diagnostic records from Pipeline.sample's diag for one batch.
 
-    Returns a list (B) of {'latent': {'r','a','G'}: [n_steps][K-1], 'rho': {'mean','p95'[,'text','nontext']}:
-    [n_steps][K-1]}. z_gt: (B, C, h, w) ground-truth latent; coverage: (B, T) token text coverage or None."""
+    Returns a list (B) of {'latent': {region: {'r','a','G'}: [n_steps][K-1]}, 'rho': {'mean','p95'
+    [,'text','nontext']}: [n_steps][K-1]}, region in all [, text, nontext]. z_gt: (B, C, h, w) ground-truth
+    latent; coverage: (B, T) token text coverage; latent_coverage: (B, h, w) latent-cell text coverage."""
     B = z_gt.shape[0]
-    recs = [{'latent': {'r': [], 'a': [], 'G': []}, 'rho': {}} for _ in range(B)]
+    regions = {'all': None}
+    if latent_coverage is not None:
+        c = torch.as_tensor(np.asarray(latent_coverage), dtype=torch.float64)[:, None]
+        regions.update(text=c, nontext=1 - c)
+    recs = [{'latent': {g: {'r': [], 'a': [], 'G': []} for g in regions}, 'rho': {}} for _ in range(B)]
     for z_hat, rho in zip(diag['z_hat'], diag['rho']):
-        cs = correction_stats(z_gt.cpu(), z_hat)
+        for g, w in regions.items():
+            cs = correction_stats(z_gt.cpu(), z_hat) if w is None else weighted_correction_stats(z_gt.cpu(), z_hat, w)
+            for b in range(B):
+                for key in ('r', 'a', 'G'):
+                    recs[b]['latent'][g][key].append(cs[key][b])
         rs = [ratio_summary(x, coverage) for x in rho]  # one per transition
         for b in range(B):
-            for key in ('r', 'a', 'G'):
-                recs[b]['latent'][key].append(cs[key][b])
             for key in rs[0]:
                 recs[b]['rho'].setdefault(key, []).append([s[key][b] for s in rs])
     return recs
 
 
 def pixel_records(decoded, gt, text_mask=None):
     """Pixel-space r, a, G over the whole image and, with a (B, 1, H, W) text mask, inside/outside it.
     decoded: [K] tensors (B, 3, H, W) in [0, 1]; gt: (B, 3, H, W) in [0, 1]."""
     out = {'all': correction_stats(gt, decoded)}
     if text_mask is not None:
-        out['text'] = masked_correction_stats(gt, decoded, text_mask)
-        out['nontext'] = masked_correction_stats(gt, decoded, 1 - text_mask)
+        out['text'] = weighted_correction_stats(gt, decoded, text_mask)
+        out['nontext'] = weighted_correction_stats(gt, decoded, 1 - text_mask)
     B = gt.shape[0]
     return [{region: {k: v[b] for k, v in st.items()} for region, st in out.items()} for b in range(B)]
 
 
 def flat_values(obj):
     """All numbers in a nested dict/list structure (None skipped)."""
     if isinstance(obj, dict):
         return [v for x in obj.values() for v in flat_values(x)]
     if isinstance(obj, (list, tuple)):
         return [v for x in obj for v in flat_values(x)]
     return [] if obj is None else [float(obj)]
 
 
 def mean_structure(items):
     """Element-wise mean over a list of identically shaped nested structures, ignoring None.
     Leaves become {'mean': float or None, 'n': count of non-None values}."""
     first = items[0]
     if isinstance(first, dict):
         return {k: mean_structure([it[k] for it in items]) for k in first}
     if isinstance(first, (list, tuple)):
diff --git a/looped_eval/pipeline.py b/looped_eval/pipeline.py
index 85ad6b1..fd02c33 100644
--- a/looped_eval/pipeline.py
+++ b/looped_eval/pipeline.py
@@ -90,41 +90,41 @@ def load_run_args(args_json):
     return a
 
 
 def model_kwargs(args, auxiliary_time_cond=None, **extra):
     """LightningDiT constructor arguments exactly as the released scripts pass them."""
     base = 4 if args.ae_type == 'sd2' else 16
     return dict(
         input_size=args.resolution // 8, patch_size=args.patch_size,
         in_channels=2 * base, out_channels=base, hidden_size=args.dim, depth=args.depth,
         num_heads=args.num_heads, mlp_ratio=args.mlp_ratio, z_dims=args.enc_dim,
         encdim_ratio=args.encdim_ratio,
         auxiliary_time_cond=args.auxiliary_time_cond if auxiliary_time_cond is None else auxiliary_time_cond,
         use_qknorm=args.use_qknorm, use_swiglu=args.use_swiglu, use_rope=args.use_rope,
         use_rmsnorm=args.use_rmsnorm, wo_shift=args.wo_shift,
         num_fused_layers=len(args.layer_dinov2b_list), **extra)
 
 
 # args.json keys containing 'loop': those that change the model -> LightningDiT ctor argument,
 # and those that only affect training. Any other 'loop' key is an error (it may change the model).
 LOOP_CTOR_KEYS = {'loop': 'loop_fuse', 'loop_state_norm': 'loop_state_norm', 'loop_feedback': 'loop_feedback'}
-LOOP_TRAIN_ONLY_KEYS = {'loop_max_depth', 'loop_min_depth', 'loop_fuse_lr_mult', 'inloop_eval'}
+LOOP_TRAIN_ONLY_KEYS = {'loop_max_depth', 'loop_min_depth', 'loop_grad_passes', 'loop_fuse_lr_mult', 'inloop_eval'}
 # Feedback modules a looped checkpoint carries, by loop_feedback mode (models/lightningdit.py).
 FEEDBACK_PREFIXES = {'hidden': {'loop_fuse.'}, 'hq': {'loop_embed.'}, 'both': {'loop_fuse.', 'loop_embed.'}}
 
 
 def feedback_mode_from_keys(state_dict):
     """'hidden' | 'hq' | 'both' from the feedback-module keys present, or None if un-looped."""
     present = {p for p in ('loop_fuse.', 'loop_embed.') if any(k.startswith(p) for k in state_dict)}
     for mode, prefixes in FEEDBACK_PREFIXES.items():
         if present == prefixes:
             return mode
     return None
 
 
 def loop_kwargs(args, weight_mode):
     """Loop-related LightningDiT kwargs from args.json, checked against the weights' feedback mode.
 
     Looping is enabled (loop_fuse=True) iff the weights carry a feedback module (loop_fuse.* and/or
     loop_embed.*). args.json `loop`, if recorded, must agree. loop_feedback: the recorded value must
     equal the mode the keys imply; a missing record is accepted only for 'hidden' (runs from before
     the option existed). loop_state_norm passes through when recorded. Unknown 'loop' keys raise."""
@@ -261,62 +261,76 @@ class Pipeline:
         diagnostics = diagnostics and n_loops > 1
         if self.shared_sampler and not diagnostics:
             return self.vosr.sample_onestep(self.model, lq_latent, venc_fea=z_fea, n_steps=n_steps,
                                             n_loops=n_loops, noise=noise), None
         # Local mirror of VOSR.sample_onestep (linear schedule) with supplied noise.
         B = lq_latent.size(0)
         t_seq = torch.linspace(1., 0., n_steps + 1, device=lq_latent.device)
         z = noise
         diag = {'rel_dh': [], 'rel_du': [], 'z_hat': [], 'rho': []} if diagnostics else None
         for i in range(n_steps):
             t_cur, t_next = t_seq[i], t_seq[i + 1]
             inp = torch.cat([lq_latent, z], dim=1)
             t, r = t_cur.repeat(B), t_next.repeat(B)
             if n_loops == 1:
                 u = self.model(inp, t, r, z_fea)
             elif not diagnostics:
                 u = self.model(inp, t, r, z_fea, n_loops=n_loops)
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
                 diag['rho'].append([feedback_ratio(f, rep['x0']).cpu() for f in rep['feedback']])
             z = z - (t_cur - t_next) * u
         return z, diag
 
     @torch.no_grad()
     def encode_hq(self, hq_u8):
         """Ground-truth latent: HQ uint8 images through the same VAE path and mode as the LQ input."""
         hq = torch.stack([torch.from_numpy(np.ascontiguousarray(h)).permute(2, 0, 1) for h in hq_u8])
         hq = hq.to(self.device, torch.float32) / 255.0 * 2.0 - 1.0
         return encode_dispatch(self.vae, hq, self.args, self.device)[0]
 
     @torch.no_grad()
     def decode(self, latent):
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
     for a, b in zip(xs[:-1], xs[1:]):
         a, b = a.float().flatten(1), b.float().flatten(1)
         out.append(((b - a).norm(dim=1) / a.norm(dim=1).clamp_min(1e-12)).cpu())
     return torch.stack(out, 1).tolist() if out else []
 
 
 def to_uint8(sr_tensor):
     """Released quantisation: ToPILImage()(x[0].cpu()*0.5+0.5), i.e. mul(255).byte() (truncation).
     sr_tensor is already clamped to [-1, 1] by decode_latent. Returns list of HxWx3 uint8 arrays."""
     x = sr_tensor.cpu() * 0.5 + 0.5
     return [np.asarray(transforms.ToPILImage()(x[i])) for i in range(x.shape[0])]
 
 
 def color_fix(sr_u8, input_img, mode):
     """Released colour fix applied to the quantised output; returns HxWx3 uint8."""
     if mode == 'nofix':
         return sr_u8

codex
The real stem scan matches the claimed counts with zero parse failures across all six benchmark entries (all three SA-Text levels plus Real-Text, RealSR, and ScreenSR). The identity check, however, has an override-path hole: once any legacy unit contributes `None`, it returns before checking known checkpoint mismatches. I’m constructing that case against the commit code and checking whether it can contaminate pooled and control results.
exec
/bin/bash -lc 'review_dir=$(mktemp -d /tmp/loopedvosr-4a68425.XXXXXX)
git archive 4a68425 | tar -x -C "$review_dir"
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='"'' TORCHDYNAMO_DISABLE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider tests/test_eval_core.py tests/test_eval_mech.py" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc "git diff --no-ext-diff 4a68425 -- looped_eval/analyze.py looped_eval/mech.py looped_eval/pipeline.py tests/test_eval_mech.py && git diff --no-ext-diff 4a68425 -- eval_looped.py | sed -n '1,80p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
diff --git a/eval_looped.py b/eval_looped.py
index f520ca3..594e5db 100644
--- a/eval_looped.py
+++ b/eval_looped.py
@@ -29,6 +29,7 @@ from looped_eval.noise import batch_noise, __doc__ as NOISE_DOC
 from looped_eval.metrics import Metrics, EVERY_SEED, FIRST_SEED_ONLY
 from looped_eval.mech import per_image_records, pixel_records, flat_values, mean_structure
 from looped_eval.text_regions import ANNOTATIONS, instances_for, polygon_mask, token_coverage
+from looped_eval.ocr_tair import TAIR_DATASETS, expected_files
 
 
 def unit_name(seed, n_steps, n_loops, cf, limit=None):
@@ -65,9 +66,9 @@ MANIFEST_VERSION = 2
 # it on a finished unit would otherwise silently save nothing.
 COMPARED = ['weights_sha256', 'args_json_sha256', 'dataset', 'pairs_sha256', 'n_images', 'scale',
             'limit', 'seed', 'n_steps', 'n_loops', 'color_fix', 'metrics', 'diagnostics', 'noise',
-            'batch_size', 'save_images', 'pixel_diagnostics', 'annotations_sha256']
+            'batch_size', 'save_images', 'pixel_diagnostics', 'annotations_sha256', 'export_images']
 # Value assumed for a compared key that an older manifest does not have.
-MANIFEST_DEFAULTS = {'pixel_diagnostics': 0, 'annotations_sha256': None}
+MANIFEST_DEFAULTS = {'pixel_diagnostics': 0, 'annotations_sha256': None, 'export_images': False}
 # 'diagnostics' in the manifest: False, or the version of the diagnostic record set. Version 1
 # (recorded as True) had rel_dh/rel_du only; version 2 added looped_eval.mech's records; version 3
 # splits the latent correction statistics into all/text/nontext. A unit of an older version asked
@@ -91,6 +92,7 @@ def unit_manifest(a, weight_path, args_json, dataset, pairs, scale, seed, n_step
                                                                        and dataset in ANNOTATIONS) else None),
         'noise': NOISE_DOC.strip(),
         'batch_size': a.batch_size, 'save_images': a.save_images if seed == 0 else 0,
+        'export_images': bool(a.export_images and seed == 0),
         'backbone_check': a.backbone_check,  # recorded, not compared (does not change outputs)
     }
 
@@ -161,6 +163,30 @@ def diagnostic_records(pipe, a, dataset, batch, idx, diag, hq_u8):
     return recs
 
 
+def start_export(out_base, name):
+    """Export directory for a unit's full image set, written as <name>_export.partial and renamed when
+    complete, so an interrupted export never looks finished."""
+    final = os.path.join(out_base, name + '_export')
+    if os.path.exists(final):
+        raise SystemExit(f'{final} exists but its unit is not finished; move it away first')
+    os.makedirs(final + '.partial', exist_ok=True)
+    return final + '.partial'
+
+
+def finish_export(partial, dataset, stems):
+    """Checks the exported names against what the TAIR coco json lists (all of them for a full unit,
+    a subset with --limit), then renames the directory into place."""
+    have = sorted(os.listdir(partial))
+    assert have == sorted(s + '.png' for s in stems), f'{partial}: unexpected export contents'
+    if dataset in TAIR_DATASETS:
+        expected = expected_files(dataset)
+        assert set(have) <= set(expected), f'{partial}: names not in the TAIR coco json'
+        assert len(stems) < len(expected) or have == expected, f'{partial}: export incomplete vs coco json'
+    final = partial[:-len('.partial')]
+    os.replace(partial, final)
+    return final
+
+
 def mean(xs):
     return float(np.mean(xs)) if len(xs) else None
 
@@ -181,6 +207,9 @@ def parse():
     p.add_argument('--batch_size', type=int, default=8)
     p.add_argument('--device', default='cuda')
     p.add_argument('--save_images', type=int, default=16, help='save first N outputs per unit (seed 0 only)')
+    p.add_argument('--export_images', action='store_true',
+                   help='seed 0 only: write ALL outputs of each unit as PNG, named as the TAIR ground-truth coco '
+                        'json expects (<stem>.png), into <unit>_export/ (for looped_eval.ocr_tair)')
     p.add_argument('--nr_extra_seed', type=int, default=None,
                    help='NIQE and MANIQA are computed only for this seed; default: first of --seeds; '
                         '-1: never; any other value must be in --seeds')
@@ -219,6 +248,7 @@ def run_config(pipe, metrics, a, tag, dataset, pairs, scale, seed, n_steps, n_lo
     metric_names = EVERY_SEED + (FIRST_SEED_ONLY if seed == a.nr_extra_seed else [])
     rows = {cf: [] for cf in cfs}
     diag_recs = []
+    export_dir = {cf: start_export(out_base, names[cf]) for cf in cfs} if (a.export_images and seed == 0) else None
     t_model, t_model_warm, peak = 0.0, 0.0, 0
     resident = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0

exec
/bin/bash -lc 'for c in 20e4ffb bf17245 415c6ed 430994f; do echo COMMIT:$c; git show $c:eval_looped.py 2>/dev/null | rg -n "MANIFEST|weights_sha256|args_json_sha256|manifest_version|unit_manifest" | head -30; done
python -c '"'from looped_eval.analyze import check_identities,PairingError
A=(\"wa\",\"ja\"); B=(\"wb\",\"jb\"); C=(\"wc\",\"jc\")
cases=[(\"same-tag known mismatch hidden by legacy\",(\"L\",1),(\"L\",2),{None,A},{B}), (\"mixed known ids hidden by legacy\",(\"L\",1),(\"L\",2),{None,A,C},{B}), (\"control side mixed hidden by legacy\",(\"C\",1),(\"L\",2),{None,A,C},{B})]
for name,sa,sb,ia,ib in cases:
 try: print(name,\"=>\",check_identities(name,sa,sb,ia,ib,True))
 except Exception as e: print(name,\"RAISED\",type(e).__name__,e)
try: check_identities(\"no override\",(\"L\",1),(\"L\",2),{None,A},{B},False)
except Exception as e: print(\"no override =>\",type(e).__name__,e)
try: check_identities(\"fully verified\",(\"L\",1),(\"L\",2),{A},{B},True)
except Exception as e: print(\"fully verified mismatch =>\",type(e).__name__,e)
'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 131ms:
COMMIT:20e4ffb
59:MANIFEST_VERSION = 2
64:COMPARED = ['weights_sha256', 'args_json_sha256', 'dataset', 'pairs_sha256', 'n_images', 'scale',
69:def unit_manifest(a, weight_path, args_json, dataset, pairs, scale, seed, n_steps, n_loops, cf):
72:        'manifest_version': MANIFEST_VERSION,
73:        'weights': os.path.realpath(weight_path), 'weights_sha256': file_sha256(weight_path),
74:        'args_json': os.path.realpath(args_json), 'args_json_sha256': file_sha256(args_json),
98:    if 'manifest_version' not in old:  # version 1 (2026-12-11 ~20:25-20:45): no batch/save keys
251:                    manifests = {cf: unit_manifest(a, weight_path, args_json, dataset, pairs, scale,
COMMIT:bf17245
59:MANIFEST_VERSION = 2
64:COMPARED = ['weights_sha256', 'args_json_sha256', 'dataset', 'pairs_sha256', 'n_images', 'scale',
69:def unit_manifest(a, weight_path, args_json, dataset, pairs, scale, seed, n_steps, n_loops, cf):
72:        'manifest_version': MANIFEST_VERSION,
73:        'weights': os.path.realpath(weight_path), 'weights_sha256': file_sha256(weight_path),
74:        'args_json': os.path.realpath(args_json), 'args_json_sha256': file_sha256(args_json),
98:    if 'manifest_version' not in old:  # version 1 (2026-12-11 ~20:25-20:45): no batch/save keys
251:                    manifests = {cf: unit_manifest(a, weight_path, args_json, dataset, pairs, scale,
COMMIT:415c6ed
59:MANIFEST_VERSION = 2
64:COMPARED = ['weights_sha256', 'args_json_sha256', 'dataset', 'pairs_sha256', 'n_images', 'scale',
69:def unit_manifest(a, weight_path, args_json, dataset, pairs, scale, seed, n_steps, n_loops, cf):
72:        'manifest_version': MANIFEST_VERSION,
73:        'weights': os.path.realpath(weight_path), 'weights_sha256': file_sha256(weight_path),
74:        'args_json': os.path.realpath(args_json), 'args_json_sha256': file_sha256(args_json),
98:    if 'manifest_version' not in old:  # version 1 (2026-12-11 ~20:25-20:45): no batch/save keys
251:                    manifests = {cf: unit_manifest(a, weight_path, args_json, dataset, pairs, scale,
COMMIT:430994f
61:MANIFEST_VERSION = 2
66:COMPARED = ['weights_sha256', 'args_json_sha256', 'dataset', 'pairs_sha256', 'n_images', 'scale',
70:MANIFEST_DEFAULTS = {'pixel_diagnostics': 0}
77:def unit_manifest(a, weight_path, args_json, dataset, pairs, scale, seed, n_steps, n_loops, cf):
80:        'manifest_version': MANIFEST_VERSION,
81:        'weights': os.path.realpath(weight_path), 'weights_sha256': file_sha256(weight_path),
82:        'args_json': os.path.realpath(args_json), 'args_json_sha256': file_sha256(args_json),
109:    if 'manifest_version' not in old:  # version 1 (2026-12-11 ~20:25-20:45): no batch/save keys
116:    diff = [k for k in keys if old.get(k, MANIFEST_DEFAULTS.get(k)) != manifest.get(k)]
304:                    manifests = {cf: unit_manifest(a, weight_path, args_json, dataset, pairs, scale,
same-tag known mismatch hidden by legacy => False
mixed known ids hidden by legacy => False
control side mixed hidden by legacy => False
no override => PairingError no override: units without a manifest (no checkpoint identity); pass --allow_unverified_identity to compare them anyway
fully verified mismatch => PairingError fully verified: the two pass counts of tag L come from different checkpoints

exec
/bin/bash -lc "git show 4a68425:tests/test_eval_mech.py | nl -ba | sed -n '1,230p' && git show 4a68425:tests/test_eval_mech.py | nl -ba | sed -n '230,520p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	"""CPU tests for the mechanistic loop diagnostics, the backbone check and the paired analysis (E1).
     2	
     3	Run: CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_eval_mech.py
     4	"""
     5	import argparse
     6	import json
     7	import os
     8	import sys
     9	
    10	import numpy as np
    11	import pytest
    12	import torch
    13	import torch.nn.functional as F
    14	from PIL import Image
    15	from safetensors.torch import save_file
    16	
    17	ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    18	sys.path.insert(0, ROOT)
    19	
    20	from looped_eval import mech as M  # noqa: E402
    21	from looped_eval import pipeline as P  # noqa: E402
    22	from looped_eval import text_regions as T  # noqa: E402
    23	from looped_eval import analyze as A  # noqa: E402
    24	from looped_eval import data as D  # noqa: E402
    25	
    26	
    27	def _args(**rec):
    28	    a = argparse.Namespace(resolution=64, patch_size=2, dim=64, depth=2, num_heads=4, mlp_ratio=4, enc_dim=16,
    29	                           encdim_ratio=3, auxiliary_time_cond=True, use_qknorm=True, use_swiglu=True,
    30	                           use_rope=True, use_rmsnorm=True, wo_shift=False, layer_dinov2b_list=[0], ae_type='sd2')
    31	    for k, v in rec.items():
    32	        setattr(a, k, v)
    33	    return a
    34	
    35	
    36	def _model(mode=None, state_norm='none', seed=0):
    37	    """Tiny LightningDiT with non-zero head and (if looped) non-zero random feedback weights."""
    38	    torch.manual_seed(seed)
    39	    kw = {} if mode is None else dict(loop_fuse=True, loop_feedback=mode, loop_state_norm=state_norm)
    40	    m = P.LightningDiT(**P.model_kwargs(_args(), **kw))
    41	    for prm in m.final_layer.parameters():
    42	        torch.nn.init.normal_(prm, std=0.1)
    43	    for mod in (m.loop_fuse, m.loop_embed):
    44	        if mod is not None:
    45	            for prm in mod.parameters():
    46	                torch.nn.init.normal_(prm, std=0.05)
    47	    m.eval()
    48	    m.forward = m.forward_flexible
    49	    return m
    50	
    51	
    52	def _inputs(B=2, seed=1):
    53	    g = torch.Generator().manual_seed(seed)
    54	    return (torch.randn(B, 8, 8, 8, generator=g), torch.ones(B), torch.zeros(B),
    55	            [torch.randn(B, 16, 16, generator=g)])
    56	
    57	
    58	# --------------------------------------------------------------------------- correction statistics
    59	
    60	def test_gain_identity_and_definitions():
    61	    g = torch.Generator().manual_seed(0)
    62	    target = torch.randn(3, 4, 8, 8, generator=g, dtype=torch.float64)
    63	    est = [torch.randn(3, 4, 8, 8, generator=g, dtype=torch.float64) for _ in range(4)]
    64	    cs = M.correction_stats(target, est)
    65	    for b in range(3):
    66	        for k in range(3):
    67	            e = (target[b] - est[k][b]).flatten()
    68	            e1 = (target[b] - est[k + 1][b]).flatten()
    69	            dd = (est[k + 1][b] - est[k][b]).flatten()
    70	            # |e_k|^2 - |e_{k+1}|^2 = 2<e_k, D_k> - |D_k|^2, so G_k is the relative squared-error reduction
    71	            assert float(e.norm() ** 2 - e1.norm() ** 2) == pytest.approx(float(2 * e @ dd - dd.norm() ** 2), rel=1e-9)
    72	            assert cs['G'][b][k] == pytest.approx(float((e.norm() ** 2 - e1.norm() ** 2) / e.norm() ** 2), rel=1e-9)
    73	            assert cs['r'][b][k] == pytest.approx(float(dd.norm() / e.norm()), rel=1e-12)
    74	            assert cs['a'][b][k] == pytest.approx(float(e @ dd / (e.norm() * dd.norm())), rel=1e-12)
    75	
    76	
    77	def test_degenerate_cases_are_explicit():
    78	    t = torch.zeros(1, 4)
    79	    x = torch.ones(1, 4)
    80	    cs = M.correction_stats(t, [x, x])  # zero update
    81	    assert (cs['r'][0], cs['a'][0], cs['G'][0]) == ([0.0], [0.0], [0.0])
    82	    cs = M.correction_stats(t, [t, x])  # zero error, non-zero update: undefined
    83	    assert (cs['r'][0], cs['a'][0], cs['G'][0]) == ([None], [None], [None])
    84	    assert M.flat_values(cs) == []
    85	    cs = M.correction_stats(t, [t, t])  # zero error AND zero update (e.g. an empty region): undefined
    86	    assert (cs['r'][0], cs['a'][0], cs['G'][0]) == ([None], [None], [None])
    87	    empty = M.weighted_correction_stats(torch.randn(1, 4), [torch.randn(1, 4), torch.randn(1, 4)], torch.zeros(1, 4))
    88	    assert empty['G'][0] == [None]
    89	    assert M.mean_structure([{'r': [None]}, {'r': [2.0]}]) == {'r': [{'mean': 2.0, 'n': 1}]}
    90	
    91	
    92	def test_masked_stats_only_use_masked_elements():
    93	    g = torch.Generator().manual_seed(0)
    94	    tgt = torch.randn(1, 3, 4, 4, generator=g, dtype=torch.float64)
    95	    est = [torch.randn(1, 3, 4, 4, generator=g, dtype=torch.float64) for _ in range(2)]
    96	    mask = torch.zeros(1, 1, 4, 4, dtype=torch.float64)
    97	    mask[..., :2, :] = 1
    98	    full = M.correction_stats(tgt[..., :2, :], [e[..., :2, :] for e in est])
    99	    assert M.weighted_correction_stats(tgt, est, mask)['G'][0][0] == pytest.approx(full['G'][0][0], rel=1e-12)
   100	
   101	
   102	def test_coverage_weighted_stats_by_hand():
   103	    # one latent channel, 2x2 cells with text coverage c; errors e = g - x0, updates D = x1 - x0
   104	    g = torch.tensor([[[[1.0, 2.0], [0.0, -1.0]]]], dtype=torch.float64)
   105	    x0 = torch.tensor([[[[0.0, 0.0], [1.0, 1.0]]]], dtype=torch.float64)
   106	    x1 = torch.tensor([[[[0.5, 3.0], [1.0, 0.0]]]], dtype=torch.float64)
   107	    c = torch.tensor([[[[1.0, 0.25], [0.0, 0.5]]]], dtype=torch.float64)
   108	    e, d = [1, 2, -1, -2], [0.5, 3, 0, -1]
   109	    for w, weights in ((c, [1, 0.25, 0, 0.5]), (1 - c, [0, 0.75, 1, 0.5])):
   110	        see = sum(wi * ei * ei for wi, ei in zip(weights, e))
   111	        sdd = sum(wi * di * di for wi, di in zip(weights, d))
   112	        sed = sum(wi * ei * di for wi, ei, di in zip(weights, e, d))
   113	        s_next = sum(wi * (ei - di) ** 2 for wi, ei, di in zip(weights, e, d))
   114	        st = M.weighted_correction_stats(g, [x0, x1], w)
   115	        assert st['r'][0][0] == pytest.approx((sdd / see) ** 0.5, rel=1e-12)
   116	        assert st['a'][0][0] == pytest.approx(sed / (see * sdd) ** 0.5, rel=1e-12)
   117	        assert st['G'][0][0] == pytest.approx((see - s_next) / see, rel=1e-12)
   118	
   119	
   120	# --------------------------------------------------------------------------- replay
   121	
   122	@pytest.mark.parametrize('mode,norm', [('hidden', 'none'), ('hidden', 'rms'), ('hq', 'none'), ('both', 'rms')])
   123	def test_replay_reproduces_model_exactly(mode, norm):
   124	    m = _model(mode, norm)
   125	    x, t, r, z = _inputs()
   126	    with torch._dynamo.config.patch(disable=True), torch.no_grad():
   127	        out, passes = m(x, t, r, z, n_loops=4, return_passes=True)
   128	        rep = M.replay_passes(m, x, t, r, z, 4)
   129	        assert torch.equal(rep['outputs'][-1], out)
   130	        for name in ('hidden', 'outputs'):
   131	            assert len(rep[name]) == len(passes[name]) == 4
   132	            for a, b in zip(rep[name], passes[name]):
   133	                assert torch.equal(a, b)
   134	        P.check_replay(rep, passes, out, 4)
   135	        for broken in (dict(rep, hidden=rep['hidden'][:-1]), dict(rep, outputs=[]),
   136	                       dict(rep, feedback=rep['feedback'][:1])):
   137	            with pytest.raises(RuntimeError):
   138	                P.check_replay(broken, passes, out, 4)
   139	        with pytest.raises(RuntimeError, match='sampled output'):
   140	            P.check_replay(rep, passes, out + 1, 4)
   141	        assert len(rep['feedback']) == 3 and all(float(f.abs().max()) > 0 for f in rep['feedback'])
   142	        # the recomputed pass input x0 + f_k, run through the blocks, gives the model's next pass
   143	        x0, c0, c, zz, rope = M._prelude(m, x, t, r, z)
   144	        h = x0 + rep['feedback'][0]
   145	        for blk in m.blocks:
   146	            h = blk(h, c0, zz, rope)
   147	        assert torch.equal(h, passes['hidden'][1])
   148	
   149	
   150	def test_feedback_ratio_and_text_split():
   151	    f = torch.tensor([[[3.0, 4.0], [0.0, 0.0]]])   # token norms 5, 0
   152	    x0 = torch.tensor([[[0.0, 10.0], [1.0, 0.0]]])  # token norms 10, 1
   153	    rho = M.feedback_ratio(f, x0)
   154	    assert rho.tolist() == [[0.5, 0.0]]
   155	    s = M.ratio_summary(rho, coverage=np.array([[1.0, 0.0]]))
   156	    assert s['mean'] == [0.25] and s['text'] == [0.5] and s['nontext'] == [0.0]
   157	    with pytest.raises(AssertionError):
   158	        M.feedback_ratio(f, torch.zeros_like(x0))
   159	
   160	
   161	# --------------------------------------------------------------------------- text regions
   162	
   163	def test_polygon_mask_and_token_coverage():
   164	    inst = [{'polygon': [[0, 0], [15.5, 0], [15.5, 15.5], [0, 15.5]], 'text': 'A', 'bbox': [0, 0, 16, 16]}]
   165	    m = T.polygon_mask(inst, 32)
   166	    assert m[:16, :16].all() and m.sum() == 256
   167	    cov = T.token_coverage(m, 4)
   168	    assert cov[0, 0] == 1.0 and cov[0, 1] == 1.0 and cov[1, 1] == 1.0 and cov[2:, :].sum() == 0
   169	
   170	
   171	def test_real_annotation_files():
   172	    sa = T.load_annotations('satext_lv2')
   173	    rt = T.load_annotations('realtext')
   174	    assert len(sa) == 1000 and sum(map(len, sa.values())) == 2206
   175	    assert len(rt) == 847 and sum(map(len, rt.values())) == 1857
   176	    pairs, _ = D.dataset_pairs('realtext')
   177	    assert len(T.instances_for('realtext', [p[0] for p in pairs])) == 847
   178	    assert T.load_annotations('realsr') is None
   179	    with pytest.raises(AssertionError, match='no annotation'):
   180	        T.instances_for('realtext', ['not_a_stem'])
   181	
   182	
   183	# --------------------------------------------------------------------------- end to end (tiny pipeline)
   184	
   185	def _tiny_pipeline(mode):
   186	    pipe = object.__new__(P.Pipeline)
   187	    # non-zero head and feedback weights (from _model), loaded through the real strict loader
   188	    pipe.model = P.build_model(_args(loop=True, loop_feedback=mode), _model(mode).state_dict()).eval()
   189	    pipe.model.forward = pipe.model.forward_flexible
   190	    pipe.shared_sampler, pipe.device, pipe.weight_path = False, 'cpu', 'tiny'
   191	    g = torch.Generator().manual_seed(3)
   192	    proj = torch.randn(4, 3, generator=g)
   193	
   194	    def encode(imgs):
   195	        x = torch.stack([torch.from_numpy(np.asarray(i, dtype=np.float32) / 255.0).permute(2, 0, 1) for i in imgs])
   196	        lat = torch.einsum('cd,bdhw->bchw', proj, F.avg_pool2d(x, 4))
   197	        return lat, [torch.randn(len(imgs), 16, 16, generator=torch.Generator().manual_seed(4))]
   198	    pipe.encode = encode
   199	    pipe.encode_hq = lambda hq: torch.einsum('cd,bdhw->bchw', proj, F.avg_pool2d(
   200	        torch.from_numpy(np.stack(hq)).permute(0, 3, 1, 2).float() / 255.0, 4))
   201	    pipe.decode = lambda z: torch.tanh(F.interpolate(z[:, :3], scale_factor=4))
   202	    return pipe
   203	
   204	
   205	@pytest.fixture
   206	def toy(tmp_path, monkeypatch):
   207	    import eval_looped as E
   208	    lq, hq = tmp_path / 'lq', tmp_path / 'hq'
   209	    lq.mkdir(), hq.mkdir()
   210	    rng = np.random.default_rng(0)
   211	    for s in ('sa_1_crop_0', 'sa_1_crop_1', 'sa_2_crop_0'):
   212	        Image.fromarray(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)).save(lq / f'{s}.png')
   213	        Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(hq / f'{s}.png')
   214	    for mod in (D, E):
   215	        monkeypatch.setitem(mod.DATASETS, 'toy', (str(lq), str(hq), 4, 3))
   216	    ann = {s: {'blur_category': 'x', '0': {'text_instances': [
   217	        {'bbox': [0, 0, 16, 8], 'text': 'AB', 'polygon': [[0, 0], [15.5, 0], [15.5, 7.5], [0, 7.5]]}]}}
   218	        for s in ('sa_1_crop_0', 'sa_1_crop_1', 'sa_2_crop_0')}
   219	    (tmp_path / 'ann.json').write_text(json.dumps(ann))
   220	    monkeypatch.setitem(T.ANNOTATIONS, 'toy', str(tmp_path / 'ann.json'))
   221	    ck = tmp_path / 'ck'
   222	    (ck / 'checkpoints').mkdir(parents=True)
   223	    (ck / 'args.json').write_text('{}')
   224	    (ck / 'checkpoints' / 'ema_model.safetensors').write_bytes(b'')
   225	
   226	    class FakeMetrics:
   227	        def __call__(self, sr, hq, names):
   228	            return {n: [float(np.mean(s)) / 255 for s in sr] for n in names}
   229	    monkeypatch.setattr(E, 'Metrics', lambda *x, **k: FakeMetrics())
   230	    argv = ['eval_looped.py', '--ckpt', str(ck), '--datasets', 'toy', '--seeds', '0', '--color_fix', 'nofix',
   230	    argv = ['eval_looped.py', '--ckpt', str(ck), '--datasets', 'toy', '--seeds', '0', '--color_fix', 'nofix',
   231	            '--out_dir', str(tmp_path / 'out'), '--batch_size', '2', '--save_images', '0', '--device', 'cpu']
   232	    return E, argv, tmp_path / 'out' / 'ck_ema' / 'toy'
   233	
   234	
   235	@pytest.mark.parametrize('mode', ['hidden', 'hq', 'both'])
   236	def test_eval_diagnostics_end_to_end_to_16_passes(toy, monkeypatch, mode):
   237	    E, argv, out = toy
   238	    monkeypatch.setattr(E, 'Pipeline', lambda *x, **k: _tiny_pipeline(mode))
   239	    loops = ['1', '8', '16'] if mode == 'hq' else ['1', '16']
   240	    monkeypatch.setattr(sys, 'argv', argv + ['--n_loops', *loops, '--diagnostics', '--pixel_diagnostics', '2'])
   241	    with torch._dynamo.config.patch(disable=True):
   242	        E.main()
   243	    s1 = json.loads((out / 'seed0_steps1_loops1_nofix.summary.json').read_text())
   244	    assert 'diagnostics' not in s1 and s1['transformer_passes_per_image'] == 1
   245	    s = json.loads((out / 'seed0_steps1_loops16_nofix.summary.json').read_text())
   246	    assert s['transformer_passes_per_image'] == 16 and s['timing_includes_diagnostics'] is True
   247	    assert s['sec_per_image'] > 0 and 'peak_gpu_mem_gb' in s
   248	    assert s['manifest']['diagnostics'] == 3 and s['manifest']['pixel_diagnostics'] == 2
   249	    assert s['manifest']['annotations_sha256'] == E.file_sha256(T.ANNOTATIONS['toy'])
   250	    rows = [json.loads(x) for x in (out / 'seed0_steps1_loops16_nofix.jsonl').read_text().splitlines()]
   251	    for i, r in enumerate(rows):
   252	        lat = r['latent']
   253	        assert set(lat) == {'all', 'text', 'nontext'}
   254	        assert len(lat['all']['G']) == 1 and len(lat['text']['G'][0]) == 15  # one step, 15 transitions
   255	        assert set(r['rho']) == {'mean', 'p95', 'text', 'nontext'} and len(r['rho']['mean'][0]) == 15
   256	        assert ('pixel' in r) == (i < 2)
   257	        if 'pixel' in r:
   258	            assert set(r['pixel'][0]) == {'all', 'text', 'nontext'} and len(r['pixel'][0]['all']['G']) == 15
   259	    d = s['diagnostics']
   260	    assert len(d['latent']['nontext']['r'][0]) == 15 and d['pixel'][0]['all']['G'][0]['n'] == 2  # [step][region][k]
   261	
   262	
   263	def test_backbone_check(tmp_path, toy, monkeypatch):
   264	    base = {'a.weight': torch.randn(3, 3), 'b.bias': torch.randn(3).to(torch.bfloat16)}
   265	    run = dict(base, **{'loop_fuse.weight': torch.randn(3, 3), 'loop_embed.proj.bias': torch.randn(3)})
   266	    save_file(base, str(tmp_path / 'ctl.safetensors'))
   267	    save_file(run, str(tmp_path / 'run.safetensors'))
   268	    rec = P.backbone_check(str(tmp_path / 'run.safetensors'), str(tmp_path / 'ctl.safetensors'))
   269	    assert rec['identical'] and rec['n_tensors'] == 2
   270	    bad = dict(run, **{'a.weight': base['a.weight'].clone()})
   271	    bad['a.weight'][0, 0] += 1e-6
   272	    save_file(bad, str(tmp_path / 'bad.safetensors'))
   273	    with pytest.raises(SystemExit, match='1 tensors differ'):
   274	        P.backbone_check(str(tmp_path / 'bad.safetensors'), str(tmp_path / 'ctl.safetensors'))
   275	    save_file(dict(run, extra=torch.zeros(1)), str(tmp_path / 'extra.safetensors'))
   276	    with pytest.raises(SystemExit, match='only in run'):
   277	        P.backbone_check(str(tmp_path / 'extra.safetensors'), str(tmp_path / 'ctl.safetensors'))
   278	    # recorded in the unit manifest through eval_looped
   279	    E, argv, out = toy
   280	    ck = tmp_path / 'ck'
   281	    os.replace(tmp_path / 'run.safetensors', ck / 'checkpoints' / 'ema_model.safetensors')
   282	    cdir = tmp_path / 'ctl_dir'
   283	    (cdir / 'checkpoints').mkdir(parents=True)
   284	    (cdir / 'args.json').write_text('{}')
   285	    os.replace(tmp_path / 'ctl.safetensors', cdir / 'checkpoints' / 'ema_model.safetensors')
   286	    monkeypatch.setattr(E, 'Pipeline', lambda *x, **k: _tiny_pipeline('hq'))
   287	    monkeypatch.setattr(sys, 'argv', argv + ['--assert_same_backbone', str(cdir)])
   288	    with torch._dynamo.config.patch(disable=True):
   289	        E.main()
   290	    m = json.loads((out / 'seed0_steps1_loops1_nofix.summary.json').read_text())['manifest']
   291	    assert m['backbone_check']['identical'] and m['backbone_check']['n_tensors'] == 2
   292	
   293	
   294	def test_diagnostics_are_one_step_only(monkeypatch):
   295	    import eval_looped as E
   296	    monkeypatch.setattr(sys, 'argv', ['eval_looped.py', '--ckpt', 'x', '--diagnostics', '--n_steps', '1', '2'])
   297	    with pytest.raises(SystemExit):
   298	        E.parse()
   299	
   300	
   301	def test_changed_annotations_fail_loudly(toy, monkeypatch, tmp_path):
   302	    E, argv, out = toy
   303	    monkeypatch.setattr(E, 'Pipeline', lambda *x, **k: _tiny_pipeline('hq'))
   304	    monkeypatch.setattr(sys, 'argv', argv + ['--n_loops', '2', '--diagnostics'])
   305	    with torch._dynamo.config.patch(disable=True):
   306	        E.main()
   307	        ann = json.loads((tmp_path / 'ann.json').read_text())
   308	        ann['sa_1_crop_0']['0']['text_instances'][0]['text'] = 'AC'  # a corrected annotation
   309	        (tmp_path / 'ann.json').write_text(json.dumps(ann))
   310	        with pytest.raises(SystemExit, match='annotations_sha256'):
   311	            E.main()
   312	
   313	
   314	def test_pixel_diagnostics_requires_diagnostics(monkeypatch):
   315	    import eval_looped as E
   316	    monkeypatch.setattr(sys, 'argv', ['eval_looped.py', '--ckpt', 'x', '--pixel_diagnostics', '2'])
   317	    with pytest.raises(SystemExit):
   318	        E.parse()
   319	
   320	
   321	def test_old_diagnostics_unit_fails_loudly(toy, monkeypatch):
   322	    E, argv, out = toy
   323	    monkeypatch.setattr(E, 'Pipeline', lambda *x, **k: _tiny_pipeline('hq'))
   324	    monkeypatch.setattr(sys, 'argv', argv + ['--n_loops', '2', '--diagnostics'])
   325	    with torch._dynamo.config.patch(disable=True):
   326	        E.main()
   327	    f = out / 'seed0_steps1_loops2_nofix.summary.json'
   328	    d = json.loads(f.read_text())
   329	    d['manifest']['diagnostics'] = 2  # as written by commit 430994f (latent stats without text split)
   330	    d['manifest'].pop('pixel_diagnostics')
   331	    f.write_text(json.dumps(d))
   332	    with pytest.raises(SystemExit, match="'diagnostics'"):
   333	        E.main()
   334	
   335	
   336	# --------------------------------------------------------------------------- analyze
   337	
   338	def test_cluster_bootstrap_known_answers():
   339	    # two equal-size clusters with constant values 0 and 1: replicates are 0, 0.5 or 1
   340	    r = A.cluster_bootstrap([0, 0, 1, 1], ['a', 'a', 'b', 'b'], n_boot=4000)
   341	    assert r['mean'] == 0.5 and r['lo'] == 0.0 and r['hi'] == 1.0 and r['n_clusters'] == 2
   342	    # constant data: degenerate interval
   343	    r = A.cluster_bootstrap([0.3] * 10, list('aabbccddee'), n_boot=500)
   344	    assert r['lo'] == pytest.approx(0.3) and r['hi'] == pytest.approx(0.3)
   345	    # K equal-size clusters constant within: bootstrap SD of the mean = pop. SD of cluster values / sqrt(K)
   346	    rng = np.random.default_rng(0)
   347	    c = rng.normal(size=200)
   348	    vals = np.repeat(c, 5)
   349	    labels = np.repeat(np.arange(200), 5)
   350	    r = A.cluster_bootstrap(vals, labels, n_boot=20000, seed=1)
   351	    half = (r['hi'] - r['lo']) / 2
   352	    assert half == pytest.approx(1.96 * c.std() / np.sqrt(200), rel=0.06)
   353	    # ignoring the clusters (each crop its own cluster) would understate the interval by about sqrt(5)
   354	    r_iid = A.cluster_bootstrap(vals, np.arange(1000), n_boot=20000, seed=1)
   355	    assert (r_iid['hi'] - r_iid['lo']) < 0.6 * (r['hi'] - r['lo'])
   356	
   357	
   358	def test_source_clusters_on_real_stems():
   359	    import collections
   360	    from looped_eval.data import dataset_pairs
   361	    srcs = {}
   362	    for ds in ('satext_lv1', 'realtext', 'realsr', 'screensr'):
   363	        pairs, _ = dataset_pairs(ds)
   364	        srcs[ds] = collections.Counter(A.source_of(p[0], ds) for p in pairs)
   365	    assert len(srcs['satext_lv1']) == 986
   366	    assert collections.Counter(srcs['satext_lv1'].values()) == {1: 972, 2: 14}
   367	    assert len(srcs['realtext']) == 235 and max(srcs['realtext'].values()) == 27
   368	    assert len(srcs['realsr']) == 100 and len(srcs['screensr']) == 130
   369	    assert A.source_of('sa_827563_crop_2', 'satext_lv3') == 'sa_827563'
   370	    assert A.source_of('Canon_001_HR_crop_1', 'realtext') == 'Canon_001'
   371	    assert A.source_of('DSC_1302_x4_16_crop_0', 'realtext') == 'DSC_1302'
   372	    assert A.source_of('P1160820_x4_crop_0', 'realtext') == 'P1160820'
   373	    assert A.source_of('Canon_001_LR4', 'realsr') == 'Canon_001'
   374	    for stem, ds in (('Canon_001_crop_1', 'realtext'), ('sa_1', 'satext_lv1'), ('x_crop_0', 'satext_lv2')):
   375	        with pytest.raises(ValueError, match='no known source form'):
   376	            A.source_of(stem, ds)
   377	
   378	
   379	def _write_unit(root, tag, ds, seed, loops, rows, cf='adain', limit=None, steps=1, pairs_sha='p', weights='w',
   380	                manifest=True):
   381	    d = root / tag / ds
   382	    d.mkdir(parents=True, exist_ok=True)
   383	    name = A.unit_name(seed, steps, loops, cf, limit)
   384	    (d / f'{name}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
   385	    summ = {'dataset': ds, 'seed': seed, 'n_steps': steps, 'color_fix': cf, 'limit': limit, 'n_images': len(rows)}
   386	    if manifest:
   387	        summ['manifest'] = {'pairs_sha256': pairs_sha, 'weights_sha256': weights, 'args_json_sha256': 'j'}
   388	    (d / f'{name}.summary.json').write_text(json.dumps(summ))
   389	
   390	
   391	def _rows(stems, psnr, lpips):
   392	    return [{'index': i, 'stem': s, 'psnr_y': p, 'lpips': l} for i, (s, p, l) in enumerate(zip(stems, psnr, lpips))]
   393	
   394	
   395	def test_analyze_paired_gains(tmp_path):
   396	    stems = ['sa_1_crop_0', 'sa_1_crop_1', 'sa_2_crop_0']
   397	    for ds in ('satext_lv1', 'satext_lv2'):
   398	        for seed in (0, 1):
   399	            _write_unit(tmp_path, 'L', ds, seed, 1, _rows(stems, [20, 20, 20], [0.3, 0.3, 0.3]))
   400	            # 2 passes: +1 dB on seed 0, +3 dB on seed 1 (mean +2); LPIPS lower by 0.1 (better)
   401	            _write_unit(tmp_path, 'L', ds, seed, 2, _rows(stems, [21 + 2 * seed] * 3, [0.2] * 3))
   402	            _write_unit(tmp_path, 'C', ds, seed, 1, _rows(stems, [19, 19, 19], [0.3, 0.3, 0.3]), weights='c')
   403	    res = A.main(['--root', str(tmp_path), '--tag', 'L', '--control', 'C', '--control_loops', '2',
   404	                  '--datasets', 'satext_lv1', 'satext_lv2', '--seeds', '0', '1', '--transitions', '1-2', '1-4',
   405	                  '--metrics', 'psnr_y', 'lpips', '--n_boot', '200', '--out', str(tmp_path / 'g.json')])
   406	    get = {(r['comparison'], r['dataset'], r['metric']): r for r in res}
   407	    r = get[('L: 1->2 passes', 'satext_lv1', 'psnr_y')]
   408	    assert r['mean'] == pytest.approx(2.0) and r['n_units'] == 3 and r['n_clusters'] == 2 and r['n_seeds'] == 2
   409	    assert r['identity_verified'] is True
   410	    assert get[('L: 1->2 passes', 'satext_lv1', 'lpips')]['mean'] == pytest.approx(0.1)  # oriented
   411	    pooled = get[('L: 1->2 passes', 'satext_all', 'psnr_y')]
   412	    assert pooled['n_units'] == 6 and pooled['n_clusters'] == 2  # levels share source images
   413	    assert get[('L@2 vs C@1', 'satext_lv2', 'psnr_y')]['mean'] == pytest.approx(3.0)
   414	    assert not any(k[0] == 'L: 1->4 passes' for k in get)  # no 4-pass units: skipped
   415	    assert json.loads((tmp_path / 'g.json').read_text())['results']
   416	
   417	
   418	RT = ['Canon_001_HR_crop_0', 'DSC_0001_x4_3_crop_0']
   419	
   420	
   421	@pytest.mark.parametrize('break_how', ['color_fix', 'rows', 'pairs', 'seed'])
   422	def test_analyze_refuses_mismatched_units(tmp_path, break_how):
   423	    _write_unit(tmp_path, 'L', 'realtext', 0, 1, _rows(RT, [1, 1], [0, 0]))
   424	    _write_unit(tmp_path, 'L', 'realtext', 1, 1, _rows(RT, [1, 1], [0, 0]))
   425	    _write_unit(tmp_path, 'L', 'realtext', 0, 2, _rows(RT, [2, 2], [0, 0]))
   426	    if break_how != 'seed':
   427	        _write_unit(tmp_path, 'L', 'realtext', 1, 2, _rows(RT, [2, 2], [0, 0]))
   428	    s = json.loads((tmp_path / 'L' / 'realtext' / 'seed0_steps1_loops2_adain.summary.json').read_text())
   429	    if break_how == 'color_fix':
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
   479	def test_unit_name_matches_eval_looped():
   480	    import eval_looped as E
   481	    assert A.unit_name(1, 2, 4, 'adain', 50) == E.unit_name(1, 2, 4, 'adain', 50)
   482	    assert A.unit_name(0, 1, 1, 'adain') == E.unit_name(0, 1, 1, 'adain')
   483	
   484	
   485	def test_training_only_loop_keys_accepted():
   486	    a = _args(loop=True, loop_feedback='hq', loop_min_depth=2, loop_max_depth=4, train_feedback_only=True)
   487	    m = P.build_model(a, _model('hq').state_dict())
   488	    assert m.loop_kwargs == {'loop_fuse': True, 'loop_feedback': 'hq'}
   489	
   490	
   491	@pytest.mark.parametrize('grad_passes', [1, 'all'])
   492	def test_loop_grad_passes_is_training_only(grad_passes):
   493	    a = _args(loop=True, loop_feedback='hidden', loop_grad_passes=grad_passes)
   494	    m = P.build_model(a, _model('hidden').state_dict())
   495	    assert m.loop_kwargs == {'loop_fuse': True, 'loop_feedback': 'hidden'}

exec
/bin/bash -lc "python -c 'import os,json,collections
from PIL import Image
exts={\".png\",\".jpg\",\".jpeg\",\".bmp\",\".tif\",\".tiff\",\".webp\"}
folders={\"satext_hq\":\"/mnt/nvme1n1/unit_dataset/satext/test\",\"realtext_hq\":\"/mnt/nvme1n1/unit_dataset/real_text/HQ\",\"realsr_hq\":\"/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR\",\"screensr_hq\":\"/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512\",\"satext_lq1\":\"/mnt/nvme1n1/unit_dataset/satext_test_level_deg/lv1\",\"realtext_lq\":\"/mnt/nvme1n1/unit_dataset/real_text/LQ\",\"realsr_lq\":\"/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_LR\",\"screensr_lq\":\"/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/LR_512\"}
for name,p in folders.items():
 c=collections.Counter()
 for f in os.listdir(p):
  if os.path.splitext(f)[1].lower() in exts:
   with Image.open(os.path.join(p,f)) as im:c[im.size]+=1
 print(name,dict(c))
for name,p in [(\"satext\",\"/mnt/nvme1n1/unit_dataset/satext/test_ann.json\"),(\"realtext\",\"/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json\")]:
 raw=json.load(open(p)); xy=[]; bad=[]
 for stem,rec in raw.items():
  for v in rec.values():
   if isinstance(v,dict):
    for t in v.get(\"text_instances\",[]):
     for x,y in t[\"polygon\"]:
      xy.append((x,y))
      if not (0<=x<=512 and 0<=y<=512):bad.append((stem,x,y))
 print(name,\"points\",len(xy),\"xrange\",(min(x for x,y in xy),max(x for x,y in xy)),\"yrange\",(min(y for x,y in xy),max(y for x,y in xy)),\"out_of_bounds\",bad[:5])
'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 1986ms:
satext_hq {(512, 512): 1000}
realtext_hq {(512, 512): 847}
realsr_hq {(512, 512): 100}
screensr_hq {(512, 512): 130}
satext_lq1 {(128, 128): 1000}
realtext_lq {(128, 128): 847}
realsr_lq {(128, 128): 100}
screensr_lq {(512, 512): 130}
satext points 35296 xrange (0.005119868088513613, 511.9949035644531) yrange (0.005119798704981804, 511.9949035644531) out_of_bounds []
realtext points 29712 xrange (0.005119868088513613, 511.9949035644531) yrange (0.005119798704981804, 511.9949035644531) out_of_bounds []

exec
/bin/bash -lc 'git show 4a68425:tiled_vae.py | nl -ba | rg -n "def encode_dispatch|scaling_factor|posterior_mode|latent_dist|sample|mode" -C 5 && git show 4a68425:models/lightningdit.py | nl -ba | rg -n "x_embedder|flatten|PatchEmbed|forward_flexible|return_passes" -C 4 | head -180' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 30ms:
10-    10	there are no cross-tile statistics (GroupNorm) to reconcile, so each tile's forward
11-    11	is independent and a weighted blend is mathematically well-founded.
12-    12	
13-    13	Design:
14-    14	  - encode:  reflect-pad LQ to a multiple of 8, split into overlapping pixel tiles
15:    15	             aligned to the 8x downsample, encode each tile with `latent_dist.mode()`
16:    16	             (deterministic — `.sample()` draws uncorrelated randn per tile and would
17-    17	             create seams), Gaussian-blend latent tiles into one full normalized latent.
18-    18	  - decode:  split the SR latent into overlapping tiles, decode each to a pixel tile,
19-    19	             Gaussian-blend in pixel space (3ch) -> full SR image. Bounded memory.
20-    20	
21-    21	`encode_latent`/`decode_latent` replace the `_encode_latent`/`_decode_latent` helpers
22:    22	duplicated in the inference scripts, adding a deterministic `posterior_mode=True` default.
23-    23	"""
24-    24	
25-    25	import math
26-    26	import torch
27-    27	import torch.nn.functional as F
--
57-    57	    _, _, h, w = x.shape
58-    58	    pad_h = (multiple - h % multiple) % multiple
59-    59	    pad_w = (multiple - w % multiple) % multiple
60-    60	    if pad_h == 0 and pad_w == 0:
61-    61	        return x, h, w
62:    62	    x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
63-    63	    return x, h, w
64-    64	
65-    65	
66:    66	def encode_latent(vae, x, args, device, posterior_mode=True):
67-    67	    """Single-shot VAE encode -> normalized latent. Mirrors the old _encode_latent,
68:    68	    but defaults to deterministic `latent_dist.mode()` instead of `.sample()`.
69-    69	
70-    70	    qwen: (z - latents_mean) * (1/latents_std)   (latents_std returned as 1/std)
71:    71	    sd2 : z * vae.config.scaling_factor
72-    72	    Returns (latent, latents_mean, latents_std); sd2 -> (latent, None, None).
73-    73	    """
74-    74	    if args.ae_type == 'qwen':
75-    75	        latents_mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1).to(device)
76-    76	        latents_std = 1.0 / torch.tensor(vae.config.latents_std).view(1, -1, 1, 1).to(device)
77:    77	        posterior = vae.encode(x).latent_dist
78:    78	        z = posterior.mode() if posterior_mode else posterior.sample()
79-    79	        return (z - latents_mean) * latents_std, latents_mean, latents_std
80-    80	    elif args.ae_type == 'sd2':
81:    81	        posterior = vae.encode(x).latent_dist
82:    82	        z = posterior.mode() if posterior_mode else posterior.sample()
83:    83	        return z * vae.config.scaling_factor, None, None
84-    84	
85-    85	
86-    86	def decode_latent(vae, sr_latent, args, latents_mean, latents_std, light_decoder=None):
87-    87	    """Single-shot VAE decode -> pixels in [-1, 1]. Mirrors the old _decode_latent."""
88-    88	    if args.ae_type == 'sd2':
89:    89	        sr_u = sr_latent / vae.config.scaling_factor
90-    90	        return light_decoder(sr_u).clamp(-1, 1)
91-    91	    elif args.ae_type == 'qwen':
92-    92	        sr_latent = sr_latent / latents_std + latents_mean
93-    93	        return vae.decode(sr_latent, return_dict=False)[0].clamp(-1, 1)
94-    94	
--
100-   100	    lt_size = min(lt_size, min(lh, lw))
101-   101	    lt_overlap = min(lt_overlap, lt_size - 1)
102-   102	    return lt_size, lt_overlap
103-   103	
104-   104	
105:   105	def tiled_encode_latent(vae, x, args, device, tile_size, tile_overlap, posterior_mode=True):
106-   106	    """Gaussian-blended tiled VAE encode -> full normalized latent.
107-   107	
108-   108	    Output latent shape equals the untiled path: ceil(h/8) x ceil(w/8), so the
109-   109	    downstream DiT tile grid (which reads lh/lw from the latent) is unchanged.
110-   110	    Returns (latent, latents_mean, latents_std).
--
113-   113	    lh, lw = pad.shape[2] // 8, pad.shape[3] // 8
114-   114	    lt_size, lt_overlap = _tile_params(tile_size, tile_overlap, lh, lw)
115-   115	
116-   116	    # Fast path: image fits in one tile -> single-shot encode of the padded image.
117-   117	    if lh <= lt_size and lw <= lt_size:
118:   118	        z, mean, std = encode_latent(vae, pad, args, device, posterior_mode)
119-   119	        return z, mean, std
120-   120	
121-   121	    h_pos = _make_tile_grid(lh, lt_size, lt_overlap)
122-   122	    w_pos = _make_tile_grid(lw, lt_size, lt_overlap)
123-   123	    print(f"[Tiled VAE encode]: pixel {orig_h}x{orig_w} -> latent {lh}x{lw}, "
--
128-   128	    mean = std = None
129-   129	    for hi in h_pos:
130-   130	        for wi in w_pos:
131-   131	            # Every crop boundary is a multiple of 8 -> the encoder emits exactly lt_size.
132-   132	            crop = pad[:, :, hi * 8:(hi + lt_size) * 8, wi * 8:(wi + lt_size) * 8]
133:   133	            z_tile, mean, std = encode_latent(vae, crop, args, device, posterior_mode)
134-   134	            if acc is None:
135-   135	                lc = z_tile.shape[1]
136-   136	                g = _gaussian_weights(lt_size, lt_size, lc, device)
137-   137	                acc = torch.zeros(b, lc, lh, lw, device=device, dtype=z_tile.dtype)
138-   138	                wacc = torch.zeros_like(acc)
--
179-   179	            wacc[:, :, hi * 8:he * 8, wi * 8:we * 8] += g
180-   180	
181-   181	    return (acc / wacc).clamp(-1, 1)
182-   182	
183-   183	
184:   184	def encode_dispatch(vae, x, args, device):
185-   185	    """encode_latent, but tiled when args.vae_tile_size > 0.
186-   186	
187-   187	    Reads `args.vae_tile_size`, `args.vae_tile_overlap` (None -> follow tile_overlap),
188:   188	    and `args.posterior_mode` (default True). Use this in the inference scripts so a
189-   189	    single --vae_tile_size flag controls VAE tiling.
190-   190	    """
191:   191	    posterior_mode = bool(getattr(args, 'posterior_mode', True))
192-   192	    ts = getattr(args, 'vae_tile_size', 0)
193-   193	    if ts and ts > 0:
194-   194	        overlap = getattr(args, 'vae_tile_overlap', None) or getattr(args, 'tile_overlap', ts // 8)
195:   195	        return tiled_encode_latent(vae, x, args, device, ts, overlap, posterior_mode)
196:   196	    return encode_latent(vae, x, args, device, posterior_mode)
197-   197	
198-   198	
199-   199	def decode_dispatch(vae, sr_latent, args, latents_mean, latents_std, light_decoder=None):
200-   200	    """decode_latent, but tiled when args.vae_tile_size > 0. See encode_dispatch."""
201-   201	    ts = getattr(args, 'vae_tile_size', 0)
17-    17	import torch.nn as nn
18-    18	import torch.nn.functional as F
19-    19	from torch.utils.checkpoint import checkpoint
20-    20	
21:    21	from timm.models.vision_transformer import PatchEmbed, Mlp
22-    22	from .swiglu_ffn import SwiGLUFFN 
23-    23	from .pos_embed import VisionRotaryEmbeddingFast
24-    24	from .rmsnorm import RMSNorm
25-    25	
--
376-   376	        self.use_rmsnorm = use_rmsnorm
377-   377	        self.depth = depth
378-   378	        self.hidden_size = hidden_size
379-   379	        self.use_checkpoint = use_checkpoint
380:   380	        self.x_embedder = PatchEmbed(input_size, patch_size, self.in_channels, hidden_size, bias=True, strict_img_size=False)
381-   381	        self.t_embedder = TimestepEmbedder(hidden_size)
382:   382	        num_patches = self.x_embedder.num_patches
383-   383	        # Will use fixed sin-cos embedding:
384-   384	        # self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)
385-   385	
386-   386	        # use rotary position encoding, borrow from EVA
--
447-   447	            loop_grad_passes
448-   448	        assert loop_fuse or loop_grad_passes == 1, "loop_grad_passes other than 1 requires loop_fuse=True"
449-   449	        self.loop_grad_passes = loop_grad_passes
450-   450	        self.loop_fuse = nn.Linear(hidden_size, hidden_size) if loop_fuse and loop_feedback != 'hq' else None
451:   451	        self.loop_embed = (PatchEmbed(input_size, patch_size, out_channels, hidden_size, bias=True, strict_img_size=False)
452-   452	                           if loop_fuse and loop_feedback != 'hidden' else None)
453-   453	        # 'rms': fed-back state is RMS-normalised per token (no parameters) before loop_fuse.
454-   454	        assert loop_state_norm in ('none', 'rms'), loop_state_norm
455-   455	        self.loop_state_norm = loop_state_norm
--
471-   471	                    nn.init.constant_(module.bias, 0)
472-   472	        self.apply(_basic_init)
473-   473	
474-   474	        # Initialize (and freeze) pos_embed by sin-cos embedding:
475:   475	        # pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
476-   476	        # self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
477-   477	
478-   478	        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
479:   479	        w = self.x_embedder.proj.weight.data
480-   480	        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
481:   481	        nn.init.constant_(self.x_embedder.proj.bias, 0)
482-   482	
483-   483	        # Initialize label embedding table:
484-   484	        # nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)
485-   485	
--
504-   504	        x: (N, T, patch_size**2 * C)
505-   505	        imgs: (N, H, W, C)
506-   506	        """
507-   507	        c = self.out_channels
508:   508	        p = self.x_embedder.patch_size[0]
509-   509	        h = w = int(x.shape[1] ** 0.5)
510-   510	        assert h * w == x.shape[1]
511-   511	
512-   512	        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
--
524-   524	        for block in self.blocks:
525-   525	            block.attn.fused_attn = False
526-   526	            block.cross_attn.fused_attn = False
527-   527	
528:   528	    def forward(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
529-   529	        """
530-   530	        Forward pass of LightningDiT.
531-   531	        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
532-   532	        t: (N,) tensor of diffusion timesteps
--
534-   534	        """
535-   535	
536-   536	        self._fresh_autocast_casts()
537-   537	        x_in = x
538:   538	        x = self.x_embedder(x)
539-   539	        t_raw = t                                                        # (N,) save raw timestep
540-   540	        t = self.t_embedder(t)                                          # (N, D)
541-   541	        r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
542-   542	        c = t + r                                                        # (N, D)
--
547-   547	            z = z[0]
548-   548	            z = self.layer_norm(z)  
549-   549	            z = self.mlp_ca(z)  
550-   550	
551:   551	        return self._loop_blocks_and_head(x, c0, c, z, self.feat_rope, n_loops, return_passes, x_in, t_raw)
552-   552	
553-   553	    def _fresh_autocast_casts(self):
554-   554	        """Looped models only: a gradient call under autocast starts from an empty autocast cast cache.
555-   555	        Autocast caches the low-precision cast of a weight at its first use in the autocast context, also
--
579-   579	            e = self.loop_embed(z_hat)
580-   580	            f = e if f is None else f + e
581-   581	        return f
582-   582	
583:   583	    def _loop_blocks_and_head(self, x0, c0, c, z, feat_rope, n_loops=1, return_passes=False, x_in=None, t_raw=None):
584:   584	        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
585-   585	        anchor tokens x0 (pass k>1 input: x0 + feedback from pass k-1, see _feedback); head on the
586:   586	        last pass (and on earlier passes when the feedback or return_passes needs it).
587-   587	        The last loop_grad_passes passes carry gradient (default: the last only), and the state fed from one
588-   588	        gradient-carrying pass to the next is not detached; earlier passes run without gradient on detached
589-   589	        inputs. An enclosing no_grad is respected."""
590-   590	        n_loops = int(n_loops)
--
621-   621	                    x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
622-   622	                    out = self.unpatchify(x)                  # (N, out_channels, H, W)
623-   623	                elif carry and grad_enabled and self.loop_embed is not None:
624-   624	                    u_prev = self.unpatchify(self.final_layer(h, c))   # graph kept into the next gradient pass
625:   625	                elif self.loop_embed is not None or return_passes:
626-   626	                    with torch.no_grad():
627-   627	                        u_prev = self.unpatchify(self.final_layer(h.detach(), c.detach())).detach()
628:   628	                if return_passes:
629-   629	                    hidden.append(h.detach())
630-   630	                    outputs.append(out.detach() if last else u_prev.detach())
631:   631	        if return_passes:
632-   632	            return out, {"hidden": hidden, "outputs": outputs}
633-   633	        return out
634-   634	    
635-   635	    def _get_dynamic_rope(self, hw_seq_len, device, dtype):
--
646-   646	        if not self.use_rope:
647-   647	            return None
648-   648	
649-   649	        half_head_dim = self.hidden_size // self.num_heads // 2
650:   650	        pt_seq_len = self.x_embedder.img_size[0] // self.patch_size
651-   651	
652-   652	        from einops import repeat
653-   653	        theta = 10000
654-   654	        freqs = 1. / (theta ** (torch.arange(0, half_head_dim, 2, device=device)[:(half_head_dim // 2)].float() / half_head_dim))
--
669-   669	            return t_input * freqs_cos + rotate_half(t_input) * freqs_sin
670-   670	
671-   671	        return dynamic_rope_fn
672-   672	
673:   673	    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
674-   674	        """
675-   675	        Forward pass that supports variable input sizes.
676-   676	        Unlike the standard forward, this dynamically generates RoPE
677-   677	        to accommodate the current input resolution.
678-   678	        """
679-   679	        N, C, H, W = x.shape
680:   680	        assert H == W, "forward_flexible currently only supports square inputs"
681-   681	
682-   682	        current_hw_seq_len = H // self.patch_size
683-   683	
684-   684	        self._fresh_autocast_casts()
685-   685	        x_in = x
686:   686	        x = self.x_embedder(x)   # (N, T, D)
687-   687	        t_raw = t   
688-   688	        t = self.t_embedder(t)                                          # (N, D)
689-   689	        r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
690-   690	        c = t + r                                                        # (N, D)
--
696-   696	            z = self.layer_norm(z)  
697-   697	            z = self.mlp_ca(z)
698-   698	
699-   699	        if self.use_rope:
700:   700	            train_hw_seq_len = self.x_embedder.img_size[0] // self.patch_size
701-   701	            if current_hw_seq_len != train_hw_seq_len:
702-   702	                feat_rope = self._get_dynamic_rope(current_hw_seq_len, x.device, x.dtype)
703-   703	            else:
704-   704	                feat_rope = self.feat_rope
705-   705	        else:
706-   706	            feat_rope = None
707-   707	
708:   708	        return self._loop_blocks_and_head(x, c0, c, z, feat_rope, n_loops, return_passes, x_in, t_raw)
709-   709	
710-   710	  
711-   711	
712-   712	def interpolate_pos_embed_2d(pos_embed, new_size, old_size):

exec
/bin/bash -lc "rg --files -g 'AGENTS.md' -g '"'!preset/ckpts/**'"' -g '"'!data/**'"' .." in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 0ms:
exec
/bin/bash -lc "git show 4a68425:looped_eval/noise.py | nl -ba && git log --oneline --all -- looped_eval/noise.py && git log -p --all -- looped_eval/noise.py | sed -n '1,260p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
20e4ffb Add evaluation pipeline and stage 0 diagnostics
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

diff --git a/looped_eval/noise.py b/looped_eval/noise.py
new file mode 100644
index 0000000..9ee295e
--- /dev/null
+++ b/looped_eval/noise.py
@@ -0,0 +1,21 @@
+"""Per-image sampling noise, independent of model, loop count, step count, batch size and order.
+
+Formula: noise for image `index` (position in the stem-sorted pair list) under `seed` is
+    g = torch.Generator('cpu').manual_seed(seed * 1_000_000 + index)
+    torch.randn(shape, generator=g, dtype=torch.float32)
+with shape = latent shape of one image, (4, H/8, W/8) = (4, 64, 64) for 512x512 output.
+It is drawn on the CPU and moved to the device afterwards.
+"""
+import torch
+
+SEED_STRIDE = 1_000_000
+
+
+def image_noise(seed, index, shape):
+    assert 0 <= index < SEED_STRIDE
+    g = torch.Generator('cpu').manual_seed(seed * SEED_STRIDE + index)
+    return torch.randn(tuple(shape), generator=g, dtype=torch.float32)
+
+
+def batch_noise(seed, indices, shape, device='cpu'):
+    return torch.stack([image_noise(seed, i, shape) for i in indices]).to(device)

exec
/bin/bash -lc "if [ -d /mnt/sdf/hyunbin/LoopedVOSR/eval ]; then find /mnt/sdf/hyunbin/LoopedVOSR/eval -name '*.summary.json' -type f | head -20; find /mnt/sdf/hyunbin/LoopedVOSR/eval -name '*.summary.json' -type f | wc -l; else echo 'eval root absent'; fi" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
/mnt/sdf/hyunbin/LoopedVOSR/eval/A_c1_s500_raw/satext_lv2/seed0_steps1_loops1_adain_first300.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/A_c1_s1500_raw/satext_lv2/seed0_steps1_loops1_adain_first300.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/tryrun_20261211_gradbug/A_loop_rms_s1000_raw/satext_lv2/seed0_steps1_loops1_adain_first300.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/tryrun_20261211_gradbug/A_loop_rms_s1000_raw/satext_lv2/seed0_steps1_loops2_adain_first300.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/tryrun_20261211_gradbug/A_loop_rms_s1000_raw/satext_lv2/seed0_steps1_loops4_adain_first300.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/tryrun_20261211_gradbug/A_loop_s1000_raw/satext_lv2/seed0_steps1_loops1_adain_first300.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/tryrun_20261211_gradbug/A_loop_s1000_raw/satext_lv2/seed0_steps1_loops2_adain_first300.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/tryrun_20261211_gradbug/A_loop_s1000_raw/satext_lv2/seed0_steps1_loops4_adain_first300.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/tryrun_20261211_gradbug/A_loop_rms_s1500_raw/satext_lv2/seed0_steps1_loops1_adain_first300.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/tryrun_20261211_gradbug/A_loop_rms_s1500_raw/satext_lv2/seed0_steps1_loops2_adain_first300.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/tryrun_20261211_gradbug/A_loop_rms_s1500_raw/satext_lv2/seed0_steps1_loops4_adain_first300.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/tryrun_20261211_gradbug/A_loop_rms_s500_raw/satext_lv2/seed0_steps1_loops1_adain_first300.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/tryrun_20261211_gradbug/A_loop_rms_s500_raw/satext_lv2/seed0_steps1_loops2_adain_first300.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/tryrun_20261211_gradbug/A_loop_rms_s500_raw/satext_lv2/seed0_steps1_loops4_adain_first300.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/tryrun_20261211_gradbug/A_loop_s500_raw/satext_lv2/seed0_steps1_loops1_adain_first300.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/tryrun_20261211_gradbug/A_loop_s500_raw/satext_lv2/seed0_steps1_loops2_adain_first300.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/tryrun_20261211_gradbug/A_loop_s500_raw/satext_lv2/seed0_steps1_loops4_adain_first300.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/tryrun_20261211_gradbug/A_loop_rms_s2000_raw/satext_lv2/seed0_steps1_loops1_adain_first300.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/A_c1_s1000_raw/satext_lv2/seed0_steps1_loops1_adain_first300.summary.json
/mnt/sdf/hyunbin/LoopedVOSR/eval/C0_released/satext_lv2/seed0_steps1_loops1_adain_first300.summary.json
44

exec
/bin/bash -lc "python -c 'import glob,json,collections,os
fs=glob.glob(\"/mnt/sdf/hyunbin/LoopedVOSR/eval/**/*.summary.json\",recursive=True)
c=collections.Counter(); examples={}
for f in fs:
 try:s=json.load(open(f))
 except Exception as e:c[\"bad_json\"]+=1;continue
 m=s.get(\"manifest\")
 if m is None:k=\"no_manifest\"
 elif not m:k=\"empty_manifest\"
 elif \"manifest_version\" not in m:k=\"manifest_no_version\"
 else:k=\"manifest_v\"+str(m[\"manifest_version\"])
 c[k]+=1;examples.setdefault(k,f)
print(dict(c));print(examples)
for f in fs:
 s=json.load(open(f));m=s.get(\"manifest\")
 if m and (\"weights_sha256\" not in m or \"args_json_sha256\" not in m):print(\"missing hashes\",f,sorted(m))
'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 41ms:
{'no_manifest': 36, 'manifest_v2': 5, 'manifest_no_version': 3}
{'no_manifest': '/mnt/sdf/hyunbin/LoopedVOSR/eval/A_c1_s500_raw/satext_lv2/seed0_steps1_loops1_adain_first300.summary.json', 'manifest_v2': '/mnt/sdf/hyunbin/LoopedVOSR/eval/A_c1_s1500_raw/satext_lv2/seed0_steps1_loops1_adain_first300.summary.json', 'manifest_no_version': '/mnt/sdf/hyunbin/LoopedVOSR/eval/tryrun_20261211_gradbug/A_loop_rms_s1000_raw/satext_lv2/seed0_steps1_loops1_adain_first300.summary.json'}

codex
The latent split checks out mathematically and geometrically: the real HQ files are all 512×512, the VAE latent is 64×64, the mask is pooled in 8×8 pixel blocks, and `(x,y)` polygons land in tensor `[row=y, col=x]`. Multiplying both target and estimates by `sqrt(coverage)` yields exactly coverage-weighted error, update, dot product, and squared gain; the binary pixel mask is the same formula at 0/1 weights.
exec
/bin/bash -lc 'git show 4a68425:tests/test_eval_core.py | nl -ba | rg -n "manifest|resume|legacy|diagnostic|pixel|bit|identical|unit_done|skip" -C 5' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 26ms:
1:     1	"""CPU unit tests for looped_eval (noise, pairing, resume, metrics, strict loading).
2-     2	
3-     3	Run: CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_eval_core.py
4-     4	"""
5-     5	import argparse
6-     6	import inspect
--
125-   125	    assert not m.is_looped and not any(k.startswith('loop_') for k in m.state_dict())
126-   126	    if 'loop_fuse' not in inspect.signature(LightningDiT.__init__).parameters:
127-   127	        sd = dict(plain, **{'loop_fuse.weight': torch.zeros(64, 64), 'loop_fuse.bias': torch.zeros(64)})
128-   128	        with pytest.raises(AssertionError, match='no loop_fuse argument'):
129-   129	            P.build_model(_tiny_args(), sd)
130:   130	        pytest.skip('LightningDiT has no loop_fuse yet; only the refusal path is tested')
131-   131	    looped = LightningDiT(**_tiny_kwargs(loop_fuse=True)).state_dict()
132-   132	    m = P.build_model(_tiny_args(), looped)
133-   133	    assert m.is_looped and 'loop_fuse.weight' in m.state_dict()
134-   134	
135-   135	
--
172-   172	    assert P.resolve_checkpoint(str(run), 500, 'ema')[0] == str(w / 'ema_model.safetensors')
173-   173	    with pytest.raises(AssertionError):
174-   174	        P.resolve_checkpoint(str(run), 1000)
175-   175	
176-   176	
177:   177	# --------------------------------------------------------------------------- resume
178-   178	
179-   179	class _FakePipe:
180-   180	    shared_sampler = False
181-   181	
182-   182	    def __init__(self):
--
186-   186	    load_inputs = staticmethod(P.Pipeline.load_inputs)
187-   187	
188-   188	    def encode(self, imgs):
189-   189	        return torch.zeros(len(imgs), 4, 4, 4), None
190-   190	
191:   191	    def sample(self, lq_latent, z_fea, noise, n_steps, n_loops, diagnostics):
192-   192	        self.calls += 1
193-   193	        return noise, None
194-   194	
195-   195	    def decode(self, z):
196-   196	        return torch.zeros(z.shape[0], 3, 32, 32)
--
224-   224	            '--color_fix', 'nofix', '--out_dir', str(tmp_path / 'out'), '--batch_size', '2',
225-   225	            '--save_images', '0', '--device', 'cpu']
226-   226	    return E, fake, argv
227-   227	
228-   228	
229:   229	def test_resume_skips_finished_units(tmp_path, monkeypatch):
230-   230	    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
231-   231	    monkeypatch.setattr(sys, 'argv', argv)
232-   232	    E.main()
233-   233	    assert fake.calls == 4  # 2 seeds x 2 batches
234-   234	    out = tmp_path / 'out' / 'ck_ema' / 'toy'
--
251-   251	def _run(E, monkeypatch, argv):
252-   252	    monkeypatch.setattr(sys, 'argv', argv)
253-   253	    E.main()
254-   254	
255-   255	
256:   256	def test_manifest_mismatch_fails_loudly(tmp_path, monkeypatch):
257-   257	    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
258-   258	    _run(E, monkeypatch, argv)
259-   259	    out = tmp_path / 'out' / 'ck_ema' / 'toy'
260:   260	    assert json.loads((out / 'seed0_steps1_loops1_nofix.summary.json').read_text())['manifest']['seed'] == 0
261:   261	    # different weights / config under the same tag: must not be skipped silently
262-   262	    (tmp_path / 'ck' / 'args.json').write_text(json.dumps({'loop': False}))
263:   263	    with pytest.raises(SystemExit, match='different manifest.*args_json_sha256'):
264-   264	        _run(E, monkeypatch, argv)
265-   265	    (tmp_path / 'ck' / 'args.json').write_text(json.dumps({}))
266-   266	    # different metric set (NIQE/MANIQA off) for an existing unit: also a mismatch
267:   267	    with pytest.raises(SystemExit, match='different manifest.*metrics'):
268-   268	        _run(E, monkeypatch, argv + ['--nr_extra_seed', '-1'])
269-   269	    assert fake.calls == 4
270-   270	
271-   271	
272:   272	def test_legacy_units_need_flag(tmp_path, monkeypatch):
273-   273	    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
274-   274	    out = tmp_path / 'out' / 'ck_ema' / 'toy'
275-   275	    out.mkdir(parents=True)
276-   276	    for s in (0, 1):
277-   277	        (out / f'seed{s}_steps1_loops1_nofix.summary.json').write_text(json.dumps({'metrics': {}}))
278:   278	    with pytest.raises(SystemExit, match='legacy'):
279-   279	        _run(E, monkeypatch, argv)
280:   280	    _run(E, monkeypatch, argv + ['--accept_legacy'])
281-   281	    assert fake.calls == 0
282-   282	
283-   283	
284-   284	def test_nonfinite_metric_rejected(tmp_path, monkeypatch):
285-   285	    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
--
328-   328	    assert AE.max_abs_diff(x, x) == 0.0
329-   329	    assert AE.max_abs_diff(torch.tensor([0., float('nan'), 0.]), x) == float('inf')
330-   330	    assert max(0.0, AE.max_abs_diff(x, torch.tensor([float('inf'), 0., 0.]))) > 0
331-   331	
332-   332	
333:   333	def test_manifest_content_not_path_and_cost_options(tmp_path, monkeypatch):
334-   334	    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
335-   335	    _run(E, monkeypatch, argv)
336:   336	    # same content through a symlinked checkpoint dir: accepted (skipped)
337-   337	    os.symlink(tmp_path / 'ck', tmp_path / 'ck_link')
338-   338	    i = argv.index('--ckpt')
339-   339	    linked = argv[:i + 1] + [str(tmp_path / 'ck_link')] + argv[i + 2:] + ['--tag', 'ck_ema']
340-   340	    _run(E, monkeypatch, linked)
341-   341	    assert fake.calls == 4
--
344-   344	    with pytest.raises(SystemExit, match='save_images'):  # seed-0 unit
345-   345	        _run(E, monkeypatch, argv + ['--save_images', '2'])
346-   346	    assert fake.calls == 4
347-   347	
348-   348	
349:   349	def test_version1_manifest_needs_accept_legacy(tmp_path, monkeypatch):
350-   350	    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
351-   351	    _run(E, monkeypatch, argv)
352-   352	    out = tmp_path / 'out' / 'ck_ema' / 'toy'
353:   353	    for f in out.glob('*.summary.json'):  # rewrite as a round-1 (version 1) manifest
354-   354	        d = json.loads(f.read_text())
355:   355	        for k in ('manifest_version', 'batch_size', 'save_images'):
356:   356	            d['manifest'].pop(k)
357-   357	        f.write_text(json.dumps(d))
358:   358	    with pytest.raises(SystemExit, match='version-1'):  # never skipped without the flag
359-   359	        _run(E, monkeypatch, argv)
360:   360	    _run(E, monkeypatch, argv + ['--accept_legacy'])
361-   361	    assert fake.calls == 4
362-   362	    with pytest.raises(SystemExit, match='batch_size'):  # still compared, from the summary
363:   363	        _run(E, monkeypatch, argv + ['--accept_legacy', '--batch_size', '3'])
364-   364	
365-   365	
366-   366	def test_negative_seed_rejected(monkeypatch):
367-   367	    import eval_looped as E
368-   368	    monkeypatch.setattr(sys, 'argv', ['eval_looped.py', '--ckpt', 'x', '--seeds', '-1', '0',
--
433-   433	    r = json.loads(out.read_text())
434-   434	    assert r['pass'] is False and all(v > 0 for v in r['max_abs_out_diff'].values())
435-   435	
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
