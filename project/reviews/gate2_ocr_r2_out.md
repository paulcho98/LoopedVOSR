OpenAI Codex v0.175.0
--------
workdir: /mnt/sde/hyunbin/LoopedVOSR
model: gpt-5.6-sol
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 01a268a7-8b30-7e01-a310-b16cba1dcaf1
--------
user
You are the independent, adversarial code reviewer for the "Looped VOSR" experiment, OCR evaluation review, round 2 (confirmation of fixes). Verify against the code; do not take the author's word for anything.

Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (git branch `looped`). Round 1 reviewed commit 47611d5 ("Add OCR secondary evaluation ..."); your report is `project/reviews/gate2_ocr_r1_out.md` (final answer near the end): findings OC-01 to OC-07. The fixes are in ONE commit whose subject starts with "OCR review round 1:"; find it with `git log --oneline -10` and review `git show <sha>` together with the resulting files at that commit (`git show <sha>:<path>`). Between 47611d5 and the fix commit there are other commits: two already-reviewed ones (diagnostics identity fix, training-side fix) and one with its own review in progress, "Add recognition inside ground-truth text regions with ABCNet v2's recogniser" (files `looped_eval/tair/bezier.py`, `looped_eval/tair/abcnet_regions.py`, `looped_eval/ocr_abcnet.py`). The fix commit touches those region files where the row format changed; review those hunks for consistency with the OC fixes, but the region recogniser's geometry is not under review here. Ignore the working tree. External material (read-only, not project code): `/mnt/nvme1n1/hyunbin/TAIR_eval/`.

Author's response to round 1:
- OC-01: `ocr_common.edits()` returns (edit distance, reference length) on normalised strings; `corpus_cer()` = sum of edits / sum of reference lengths and is what `cer` now reports; the per-instance mean is kept as `mean_instance_ned`. The protocol's own per-match `ned` field (a similarity) is renamed `ned_similarity` in parsed rows.
- OC-02 (accepted in part by the project lead): at export time the evaluator hashes the export (file names plus per-file SHA-256) and stores `summary['export'] = {dir, n_images, sha256}`; the summary is written first and the directory rename happens last, and a later run finishes an interrupted rename only if the partial directory matches the recorded hash. Both OCR runners call `linked_unit()` before scoring: it requires the linked unit's `manifest.export_images`, the recorded hash, and a matching recomputed hash. `.partial` directories are always refused; a directory with no linked unit is refused unless `--allow_unlinked_images`, in which case the result is marked `linked: false` and the CLI prints a banner. DELIBERATELY NOT DONE, by the project lead's decision: a second hash after inference to detect files modified during a run. Do not re-raise that; judge whether the rest is correct.
- OC-03: `ocr_analyze.check_pairing` always compares dataset, seed, sampling steps and colour fix when both runs have units; known identities must agree for a same-checkpoint comparison even with the identity override; a unit without identity needs `allow_unverified_identity`; a run with no unit needs the separate `allow_unlinked`; results are marked accordingly.
- OC-04: with an invalid (missing or empty) lexicon, `e2e_full` is dropped from the parsed result and the comparison refuses it.
- OC-05: comparison outputs carry the direction and both sides' provenance (path, linkage, tag, identity, seed, steps, pass count, colour fix, image hash, scorer); a same-checkpoint comparison with equal pass counts and any self-comparison are errors. `compare_regions()` applies the same rules to region results.
- OC-06: `ocr_common.validate_instances()` requires exactly the annotated (image, instance index) set, rejects duplicates, missing and extra instances, and checks each string and polygon (spotting details within 1.0 px of the annotation; region rows exactly).
- OC-07: only 16-point finite polygons with non-zero area are accepted by rectification, text height and the Bezier fit; the 4-point branch is deleted.
- 113 CPU tests pass across the four evaluation test files.

Your tasks:
1. For each of OC-01..OC-07: RESOLVED, PARTIAL (say exactly what remains) or NOT RESOLVED, with file:line at the fix commit. Try to defeat each fix: a way OCR results are still attributed to the wrong checkpoint, pass count, seed or dataset through a normal (non-malicious) workflow; a pairing field skipped under some override combination; `e2e_full` reported from an empty lexicon; a comparison whose direction or sides cannot be recovered from the saved output; a missing, duplicated or swapped instance that passes validation; a CER that is not the corpus rate in some output.
2. Regressions from this commit: the evaluator's pixels and metrics, manifest and resume behaviour for units already on disk (no exported units exist yet), the parsing of real existing TAIR outputs (re-check that recomputed scores still equal the logged ones on a real output directory), and consistency between the changed row formats and every consumer in the tree at that commit.
3. New BLOCKER/MAJOR issues only. No new minors or style points.

Format: one block per finding id with status and evidence; then "Regressions" and "New issues" (say "none" where there are none). Finish with a final line that begins with the token `G2O-R2-VERDICT-M8D5:` followed by a space and exactly one word, PASS or FINDINGS. PASS means OC-01..OC-07 are RESOLVED (OC-02 judged without the declined post-inference hash) and there are no new BLOCKER/MAJOR issues.

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll trace each round-1 finding against the exact fix commit, then challenge the cross-file invariants and replay the real TAIR-output parsing from a commit snapshot. I’ll treat the working tree as untrusted and use only Git objects plus the read-only external TAIR material.
exec
/bin/bash -lc "git log --oneline -10 && git status --short --branch && sed -n '1,260p' project/reviews/gate2_ocr_r1_out.md" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
6d6e49b OCR review round 1: corpus CER, export hash linkage, pairing checks, lexicon validity, provenance, instance validation
e234947 Add recognition inside ground-truth text regions with ABCNet v2's recogniser
234ad87 loop_grad_passes review round 1: diagnostic head with grad on carry passes, reject bool, legacy reference test
f3dab74 analyze: known checkpoint identities must agree even with the unverified override
47611d5 Add OCR secondary evaluation: TAIR spotting protocol runner, image export, parsing and analysis
4a68425 Diagnostics review round 1: checkpoint identity, source clustering, one-step only, latent text split
1f8aea1 Add gradient through the last N passes (loop_grad_passes)
430994f Add per-pass correction diagnostics, measured feedback magnitude and paired-gain analysis
423bdd1 Add feedback-only training on a frozen backbone; harden gradient tests
7b07779 plan: integrate external design review (paired gains, diagnostics, frozen-control and two-pass experiments)
## looped...origin/main [ahead 5]
?? project/reviews/gate2_bptt_r1_out.md
?? project/reviews/gate2_bptt_r1_prompt.md
?? project/reviews/gate2_bptt_r2_out.md
?? project/reviews/gate2_bptt_r2_prompt.md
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
?? project/reviews/gate2_ocr_r2_out.md
?? project/reviews/gate2_ocr_r2_prompt.md
?? project/reviews/gate2_region_r1_out.md
?? project/reviews/gate2_region_r1_prompt.md
OpenAI Codex v0.175.0
--------
workdir: /mnt/sde/hyunbin/LoopedVOSR
model: gpt-5.6-sol
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 01a2688f-60be-71c3-8edd-4ab077eb47a8
--------
user
You are the independent, adversarial code reviewer for the "Looped VOSR" experiment. This review covers ONE new commit: a secondary OCR evaluation built on the user's existing TAIR text-spotting protocol. Its numbers are not part of the pre-registered decision rule, but they will be reported, so wrong numbers or a mis-attributed comparison still matter. Verify everything against the code; do not take the author's word for anything.

Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (git branch `looped`). The commit under review is the one whose subject starts with "Add OCR secondary evaluation"; find it with `git log --oneline -8` and review `git show <sha>`, reading files at the commit with `git show <sha>:<path>`. Files: `eval_looped.py` (one hunk: `--export_images`), `looped_eval/ocr_tair.py`, `looped_eval/tair/launch.py`, `looped_eval/ocr_common.py`, `looped_eval/ocr_regions.py`, `looped_eval/ocr_analyze.py`, `tests/test_eval_ocr.py`, `tests/fixtures/tair/`. Ignore the working tree (later in-progress edits by others). Plan context: `project/plan.md` section 11.16 (OCR as a secondary analysis).

External material you may READ but which is NOT under review and must not be judged as project code:
- The TAIR installation: `/mnt/nvme1n1/hyunbin/TAIR_eval/` (`README.md`, `TESTR/`, `ABCNetv2/`, `gt_data/`; conda envs `TESTR_tair`, `abcnet_tair`). Its code and develop-installs contain absolute paths under `/mnt/dataset1/hyunbin/TAIR_eval`, which no longer exists; the tree now lives under `/mnt/nvme1n1/hyunbin/TAIR_eval`.
- Benchmark data: see `project/plan.md` section 11.1; annotations at `/mnt/nvme1n1/unit_dataset/satext/test_ann.json` and the Real-Text annotation the code points at.

## What the commit claims to do
1. `looped_eval/tair/launch.py` runs inside a spotter's own Python environment (started with `-I`, bytecode writing off, from a fresh private working directory per job), loads the spotter's own `tools/train_net.py` by path and calls its `main` as `--eval-only` would, after registering one directory of restored images as a dataset at run time under a name that keeps the `samtext_lvN` / `real_benchmark` prefix the protocol's evaluator dispatches on. It never writes into the TAIR installation. With `--remap` it translates file paths under the stale prefix to the real one inside its own process and logs each translation.
2. `eval_looped.py --export_images` (seed 0 only) writes every restored image of a unit as `<stem>.png`, verifies the names against the pair list and the protocol's coco json, and only then renames the directory to its final name; the option is a compared manifest key.
3. `looped_eval/ocr_tair.py` parses the protocol's outputs: headline scores from the log's `copypaste:` blocks; per-image counts from `summary.csv`, from which P/R/F are recomputed (including a "restricted" variant using only this dataset's images, relevant because TESTR's Real-Text ground-truth zip holds 932 samples of which 85 are not among the 847 images); per-ground-truth-instance outcomes from the details files (matched and correct, matched with wrong text, missed). It links an export directory back to its unit's checkpoint identity, seed and pass count.
4. `looped_eval/ocr_common.py`: string normalisation, character error rate, text height in the LQ image, strata (height, length, character class, level), transition tables, and a bootstrap of F over resampled per-image counts.
5. `looped_eval/ocr_analyze.py`: paired comparison of two OCR runs (pass counts of one checkpoint, or a run against a control), refusing mismatched checkpoints, seeds, steps, colour fix or datasets; bootstrap over source images; per-instance transitions.
6. `looped_eval/ocr_regions.py`: rectification of 16-point ground-truth polygons and recognition inside them with any recogniser callable (no recogniser is integrated yet).

## What to hunt for
- Attribution errors: any way OCR results of one checkpoint, pass count, seed, dataset or level are recorded or compared as another's (export directory to unit linkage, tags, the runtime dataset name and its hash, stale output directories being re-parsed, parallel jobs).
- The export: are the exported pixels exactly the final evaluated image (after colour fix and 8-bit quantisation, same as the metrics see)? Can a partial or stale export be scored? Name and count checks against the real coco files.
- The launcher: does it really leave the TAIR installation unwritten (scratch files, bytecode, caches, output dirs, the working directory assumptions in the spotters' code)? Does the path translation risk translating a path it should not, or missing one, such that the evaluator silently uses a wrong or empty ground truth or lexicon? Does the registered name select the right ground truth for each level and for Real-Text in BOTH spotters? Anything that differs from what `train_net.py --eval-only` does (config, weights, test-time settings, lexicon flag) and would change scores relative to the user's documented protocol.
- Parsing: do the recomputed P/R/F from per-image counts reproduce the protocol's printed scores on the fixtures and on a real existing output directory under the TAIR installation (use one to check)? Is the "restricted" variant computed correctly and clearly labelled as different from the protocol's number? Per-instance mapping: is "instance i of an image in the protocol's zip equals annotation instance i" actually enforced or merely assumed, and what happens when it fails? Handling of images with no detections, no ground truth, duplicates, and of the details layout for TESTR lexicon runs (assumed, not observed).
- Statistics: the bootstrap of a ratio statistic (F from resampled counts), source-image clustering (must use the dataset-aware parser), pairing by image, transitions counted once per ground-truth instance, strata definitions (text height: annotated polygon geometry divided by the x4 scale), normalisation consistency between ground truth and predictions, and the exclusion of non-ASCII ground truth.
- Rectification geometry in `ocr_regions.py` (point ordering of the 16-point polygons, reading direction, degenerate polygons).
- Tests that pass vacuously; fixtures that do not exercise the paths claimed.

## How to report
Quote file:line at the commit. No style or naming remarks. For each finding: id (OC-01, ...), severity (BLOCKER = wrong numbers or an invalid comparison; MAJOR = likely to mislead or fail in a real run; MINOR = worth fixing, does not change conclusions), evidence, a concrete failure scenario, and the smallest fix. Most severe first. Under "Verified correct", one line each for the important things you checked. Under "Regressions against previously passed behaviour" (the `eval_looped.py` hunk) say "none" or list them. Note explicitly what could not be checked without a GPU.

Finish with a final line that begins with the token `G2O-R1-VERDICT-J6S3:` followed by a space and exactly one word, PASS or FINDINGS.

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll anchor the review to the exact commit object and read every listed file from that tree, not the working tree. I’ll then cross-check the launcher against both TAIR spotters, replay parsing on fixtures and one real output, and run the commit’s tests in an isolated snapshot if the environment permits it.
exec
/bin/bash -lc 'git log --oneline -8' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
47611d5 Add OCR secondary evaluation: TAIR spotting protocol runner, image export, parsing and analysis
4a68425 Diagnostics review round 1: checkpoint identity, source clustering, one-step only, latent text split
1f8aea1 Add gradient through the last N passes (loop_grad_passes)
430994f Add per-pass correction diagnostics, measured feedback magnitude and paired-gain analysis
423bdd1 Add feedback-only training on a frozen backbone; harden gradient tests
7b07779 plan: integrate external design review (paired gains, diagnostics, frozen-control and two-pass experiments)
415c6ed plan: record repository setup and conventions
bf17245 Add project plan, code review log and server scripts

exec
/bin/bash -lc 'git show --stat --oneline --decorate=short 47611d5 && git show --format=fuller --no-ext-diff --unified=80 47611d5 -- eval_looped.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
47611d5 (HEAD -> looped) Add OCR secondary evaluation: TAIR spotting protocol runner, image export, parsing and analysis
 eval_looped.py                                     |  38 ++-
 looped_eval/ocr_analyze.py                         | 119 +++++++++
 looped_eval/ocr_common.py                          | 145 +++++++++++
 looped_eval/ocr_regions.py                         |  81 ++++++
 looped_eval/ocr_tair.py                            | 233 +++++++++++++++++
 looped_eval/tair/launch.py                         | 117 +++++++++
 .../details/lexicon/sa_827563_crop_0.json          | 276 ++++++++++++++++++++
 .../details/lexicon/sa_827622_crop_0.json          | 274 ++++++++++++++++++++
 .../details/lexicon/sa_828073_crop_1.json          | 149 +++++++++++
 .../abcnet_samtext_lv1/details/lexicon/summary.csv |   4 +
 .../details/non_lexicon/sa_827563_crop_0.json      | 276 ++++++++++++++++++++
 .../details/non_lexicon/sa_827622_crop_0.json      | 274 ++++++++++++++++++++
 .../details/non_lexicon/sa_828073_crop_1.json      | 149 +++++++++++
 .../details/non_lexicon/summary.csv                |   4 +
 tests/fixtures/tair/abcnet_samtext_lv1/run.log     |  19 ++
 .../details/sa_827563_crop_0.json                  | 140 ++++++++++
 .../details/sa_827622_crop_0.json                  | 101 ++++++++
 .../details/sa_828073_crop_1.json                  | 101 ++++++++
 .../tair/testr_samtext_lv1/details/summary.csv     |   4 +
 tests/fixtures/tair/testr_samtext_lv1/run.log      |  10 +
 tests/test_eval_ocr.py                             | 288 +++++++++++++++++++++
 21 files changed, 2800 insertions(+), 2 deletions(-)
commit 47611d5b036d9b13179a31064e55689c4384f19e
Author:     paulcho98 <paul.hyunbin@gmail.com>
AuthorDate: Sat Dec 12 13:42:15 2026 +0900
Commit:     paulcho98 <paul.hyunbin@gmail.com>
CommitDate: Sat Dec 12 13:42:15 2026 +0900

    Add OCR secondary evaluation: TAIR spotting protocol runner, image export, parsing and analysis
    
    Scores exported restored images with the TAIR text-spotting protocol
    (TESTR and ABCNet v2) without modifying that installation: a launcher run
    inside each spotter's environment registers the result directory at run
    time, works from a private directory per job, and translates the
    installation's stale absolute paths inside its own process.
    
    eval_looped.py --export_images writes every restored image of a unit
    (seed 0) under the names the protocol's ground truth expects, checked
    against the pair list and the coco json, and covered by the manifest.
    
    Parsing recovers the headline scores, per-image counts and per-instance
    outcomes; ocr_analyze.py compares pass counts of one checkpoint (or a
    run against a control) with a bootstrap over source images and
    per-instance transition tables, stratified by text height in the LQ
    image, length, character class and degradation level. ocr_regions.py
    rectifies ground-truth polygons for recognition inside them with any
    recogniser.
    
    Secondary analysis only; not part of the decision rule. Not yet reviewed.

diff --git a/eval_looped.py b/eval_looped.py
index f520ca3..594e5db 100644
--- a/eval_looped.py
+++ b/eval_looped.py
@@ -1,335 +1,369 @@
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
 from looped_eval.text_regions import ANNOTATIONS, instances_for, polygon_mask, token_coverage
+from looped_eval.ocr_tair import TAIR_DATASETS, expected_files
 
 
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
-            'batch_size', 'save_images', 'pixel_diagnostics', 'annotations_sha256']
+            'batch_size', 'save_images', 'pixel_diagnostics', 'annotations_sha256', 'export_images']
 # Value assumed for a compared key that an older manifest does not have.
-MANIFEST_DEFAULTS = {'pixel_diagnostics': 0, 'annotations_sha256': None}
+MANIFEST_DEFAULTS = {'pixel_diagnostics': 0, 'annotations_sha256': None, 'export_images': False}
 # 'diagnostics' in the manifest: False, or the version of the diagnostic record set. Version 1
 # (recorded as True) had rel_dh/rel_du only; version 2 added looped_eval.mech's records; version 3
 # splits the latent correction statistics into all/text/nontext. A unit of an older version asked
 # for again with --diagnostics fails loudly instead of being skipped.
 DIAGNOSTICS_VERSION = 3
 
 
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
         # text regions used by the diagnostics: corrected annotations must not be silently skipped
         'annotations_sha256': (file_sha256(ANNOTATIONS[dataset]) if (a.diagnostics and n_loops > 1
                                                                        and dataset in ANNOTATIONS) else None),
         'noise': NOISE_DOC.strip(),
         'batch_size': a.batch_size, 'save_images': a.save_images if seed == 0 else 0,
+        'export_images': bool(a.export_images and seed == 0),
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
     """Per-image loop diagnostics (looped_eval.mech) for one batch (one sampling step): rel_dh/rel_du,
     latent-space correction stats vs the GT latent and feedback/anchor ratio (both with text/non-text
     splits on annotated datasets) and, for images with index < --pixel_diagnostics, pixel-space
     correction stats."""
     B = len(batch)
     z_gt = pipe.encode_hq(hq_u8)
     inst = instances_for(dataset, [p[0] for p in batch])

exec
/bin/bash -lc "git show --stat --oneline 6d6e49b && rg -n '"'^##? |''^OC-0[1-7]|G2O-R1|BLOCKER|MAJOR|MINOR|Verified correct|Regressions'"' project/reviews/gate2_ocr_r1_out.md | tail -100 && tail -260 project/reviews/gate2_ocr_r1_out.md" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
6d6e49b OCR review round 1: corpus CER, export hash linkage, pairing checks, lexicon validity, provenance, instance validation
 eval_looped.py                                     |  30 +++-
 looped_eval/ocr_abcnet.py                          |  35 ++--
 looped_eval/ocr_analyze.py                         |  96 ++++++++--
 looped_eval/ocr_common.py                          |  77 ++++++--
 looped_eval/ocr_regions.py                         |  24 +--
 looped_eval/ocr_tair.py                            |  81 ++++++---
 looped_eval/tair/abcnet_regions.py                 |   7 +-
 looped_eval/tair/bezier.py                         |   6 +-
 .../abcnet_regions/regions_hq_2images.jsonl        |   6 +-
 tests/test_eval_abcnet.py                          |  14 +-
 tests/test_eval_ocr.py                             | 198 +++++++++++++++++++--
 11 files changed, 456 insertions(+), 118 deletions(-)
21:## What the commit claims to do
29:## What to hunt for
38:## How to report
39:Quote file:line at the commit. No style or naming remarks. For each finding: id (OC-01, ...), severity (BLOCKER = wrong numbers or an invalid comparison; MAJOR = likely to mislead or fail in a real run; MINOR = worth fixing, does not change conclusions), evidence, a concrete failure scenario, and the smallest fix. Most severe first. Under "Verified correct", one line each for the important things you checked. Under "Regressions against previously passed behaviour" (the `eval_looped.py` hunk) say "none" or list them. Note explicitly what could not be checked without a GPU.
41:Finish with a final line that begins with the token `G2O-R1-VERDICT-J6S3:` followed by a space and exactly one word, PASS or FINDINGS.
10222:## Findings
10224:### OC-01 — BLOCKER — Reported CER is not corpus character error rate
10236:### OC-02 — BLOCKER — Export contents are not cryptographically tied to their checkpoint identity
10250:### OC-03 — BLOCKER — `--allow_unverified_identity` disables unrelated pairing checks
10260:### OC-04 — MAJOR — Known-invalid lexicon results remain reportable as `e2e_full`
10271:### OC-05 — MAJOR — Comparison artifacts omit the comparison’s pass/checkpoint provenance
10279:### OC-06 — MINOR — Instance completeness and polygon correspondence are not enforced
10294:### OC-07 — MINOR — Non-16-point rectification does not follow the longer edge and lacks degeneracy checks
10302:## Verified correct
10319:## Regressions against previously passed behaviour
10323:## Could not check without a GPU
10327:G2O-R1-VERDICT-J6S3: FINDINGS
10332:## Findings
10334:### OC-01 — BLOCKER — Reported CER is not corpus character error rate
10346:### OC-02 — BLOCKER — Export contents are not cryptographically tied to their checkpoint identity
10360:### OC-03 — BLOCKER — `--allow_unverified_identity` disables unrelated pairing checks
10370:### OC-04 — MAJOR — Known-invalid lexicon results remain reportable as `e2e_full`
10381:### OC-05 — MAJOR — Comparison artifacts omit the comparison’s pass/checkpoint provenance
10389:### OC-06 — MINOR — Instance completeness and polygon correspondence are not enforced
10404:### OC-07 — MINOR — Non-16-point rectification does not follow the longer edge and lacks degeneracy checks
10412:## Verified correct
10429:## Regressions against previously passed behaviour
10433:## Could not check without a GPU
10437:G2O-R1-VERDICT-J6S3: FINDINGS
    p=np.array(a['polygon'],float)
    # GT files store the same polygon in the opposite traversal direction.
    errs.append(np.max(np.abs(p-v[::-1])))
    if a['text']"'!=t:wrong.append((s,i))
 print(name,'"'instances',len(errs),'text_order_mismatch',len(wrong),'max_polygon_delta_after_reverse',max(errs),'p99',np.percentile(errs,99))
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 742ms:
satext instances 2206 text_order_mismatch 0 max_polygon_delta_after_reverse 0.4999847412109375 p99 0.49981689453125
real_jul instances 1857 text_order_mismatch 0 max_polygon_delta_after_reverse 0.0 p99 0.0
real_oct instances 1857 text_order_mismatch 0 max_polygon_delta_after_reverse 0.0 p99 0.0

codex
The launcher checks selected 1,000-file SA GT and 932-file TESTR / 847-file ABCNet Real-Text GT exactly as intended, and the TAIR installation’s file inventory/mtimes were unchanged across all four checks. I’m doing the final regression run for the pre-existing evaluator and consolidating only issues that can change a reported number or attribution.
exec
/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TORCHDYNAMO_DISABLE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider --basetemp /tmp/loopedvosr-47611d5-core tests/test_eval_core.py' in /tmp/loopedvosr-47611d5.PJVJcb
 succeeded in 65705ms:
.........................................                                [100%]
41 passed in 64.68s (0:01:04)

exec
/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 TMPDIR=/tmp /mnt/sde/hyunbin/LoopedVOSR/env/bin/python - <<'PY'
from looped_eval.ocr_tair import expected_files
from looped_eval.analyze import source_of
for ds in ['satext_lv1','satext_lv2','satext_lv3','realtext']:
 s=[n.rsplit('.',1)[0] for n in expected_files(ds)]; c={source_of(x,ds) for x in s}; print(ds,len(s),len(c))
PY" in /tmp/loopedvosr-47611d5.PJVJcb
 succeeded in 209ms:
satext_lv1 1000 986
satext_lv2 1000 986
satext_lv3 1000 986
realtext 847 235

exec
/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python - <<'PY'
from looped_eval.ocr_tair import read_summary_csv,read_instances
p='/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv1/v1_baseline'
print(len(read_summary_csv(p+'/summary.csv')),len(read_instances(p)))
PY" in /tmp/loopedvosr-47611d5.PJVJcb
 succeeded in 109ms:
1000 2206

codex
Reviewed commit `47611d5`.

## Findings

### OC-01 — BLOCKER — Reported CER is not corpus character error rate

Evidence: `looped_eval/ocr_common.py:46-49` computes an edit-rate separately for each instance, then `looped_eval/ocr_regions.py:74-79` reports:

> `"cer": float(np.mean([r["cer"] for r in scored]))`

That is a macro-average of per-word normalized edit distances, not CER defined as total edits divided by total reference characters.

Failure scenario: one correct two-character word and one wrong one-character word produces `0.5`; corpus CER is `1/3`. Word-length distributions across pass counts can therefore change the reported effect.

Smallest fix: retain edit distance and normalized reference length per instance, report `sum(edits) / sum(reference_lengths)`. If macro averaging is intentional, rename it `mean_instance_cer` and additionally report corpus CER.

### OC-02 — BLOCKER — Export contents are not cryptographically tied to their checkpoint identity

Evidence:

- `eval_looped.py:321-326` stores only `export_dir`; no content hash enters the unit summary.
- `looped_eval/ocr_tair.py:173-184` assigns checkpoint identity solely from an adjacent filename-compatible summary.
- `looped_eval/ocr_tair.py:187-210` computes the image hash only after OCR has run and never compares it with an export-time hash.

A directory containing different or modified pixels can therefore be named beside another unit’s summary and be attributed to that unit. Concurrent modification during OCR can also make the post-run hash describe pixels other than those actually scored.

The scorer also accepts a complete `.partial` directory, and there is a crash window after the final rename but before the summary is written. Those runs receive `unit: null`, yet the CLI still prints headline scores.

Smallest fix: calculate and store the deterministic export hash in the unit summary; before OCR require that hash, `manifest.export_images`, and the recorded real path to match. Hash before and after inference and reject changes. Reject `.partial` and unlinked exports by default, with an explicit override for external image directories.

### OC-03 — BLOCKER — `--allow_unverified_identity` disables unrelated pairing checks

Evidence: `looped_eval/ocr_analyze.py:49-53` returns immediately when identity is absent; seed, sampling steps, color fix, and unit dataset are checked only afterward at lines 54-56.

A focused reproduction showed units differing simultaneously in seed, `n_steps`, and color fix were accepted when both identities were `None`.

Failure scenario: legacy/unlinked results from seed 0/adain/one-step and seed 1/wavelet/two-step can be reported as a paired pass-count comparison.

Smallest fix: check every available pairing field before handling checkpoint identity. The override should relax only identity verification; runs lacking pairing metadata should require a separate, explicit unsafe override.

### OC-04 — MAJOR — Known-invalid lexicon results remain reportable as `e2e_full`

Evidence: `looped_eval/ocr_tair.py:139-143` records `lexicon_invalid`, but:

- `ocr_tair.py:227-229` prints protocol/restricted scores without the warning.
- `looped_eval/ocr_analyze.py:62-80` never checks the flag.

Failure scenario: ABCNet can continue with an absent or empty lexicon, making “full lexicon” results effectively non-lexicon results. The code detects that condition but still permits comparison and reporting under `e2e_full`.

Smallest fix: omit/refuse `e2e_full` whenever `lexicon_invalid` is true, make the analyzer reject it, and surface the condition in CLI output.

### OC-05 — MAJOR — Comparison artifacts omit the comparison’s pass/checkpoint provenance

Evidence: `looped_eval/ocr_analyze.py:78-80` returns only spotter, dataset, mode, verification boolean, statistics, and transitions. It omits both units’ tags, identities, seeds, pass counts, image hashes, and input result paths. It also permits comparing the same pass/run with itself.

Failure scenario: supplying the same result twice yields a valid zero comparison; reversing 1-pass and 4-pass inputs yields a sign-reversed result. The saved JSON contains no pass labels allowing either mistake to be detected later.

Smallest fix: embed immutable A/B provenance, including complete unit metadata and image hashes. For same-checkpoint comparisons, require distinct `n_loops` and record the explicit `A→B` direction.

### OC-06 — MINOR — Instance completeness and polygon correspondence are not enforced

Evidence:

- `looped_eval/ocr_tair.py:99-113` accepts any subset and does not reject duplicate `(stem, gt_idx)` keys.
- `ocr_tair.py:125-138` does not compare the detail-instance set with annotations or per-image GT counts.
- `looped_eval/ocr_analyze.py:28-38` checks only GT text.
- `looped_eval/ocr_common.py:111-114` silently collapses duplicates through dictionary construction.

The fixture test at `tests/test_eval_ocr.py:53-79` accepts only four instances from three of the expected 1,000 images.

Failure scenario: if the same detail file is absent from both runs, transitions silently cover a subset. A swapped pair of equal-text instances can pass the text check and receive the wrong height stratum; 84 SA-Text images contain repeated GT strings.

Smallest fix: require the exact expected `(stem, gt_idx)` set, reject duplicates, retain `gt_points`, and compare polygons to annotations within the known quantization tolerance.

### OC-07 — MINOR — Non-16-point rectification does not follow the longer edge and lacks degeneracy checks

Evidence: despite the comment at `looped_eval/ocr_regions.py:26`, lines 27-29 always choose conventional top-left/top-right corners. For a tall rectangle, that rectifies across its short edge. Lines 22-41 also accept non-finite, zero-area, or too-short polygons without validation.

Failure scenario: a four-point vertical text box can become a roughly 3-pixel-wide crop instead of a rotated, long horizontal word strip.

Smallest fix: explicitly choose the longer rectangle edge as reading direction and reject non-finite, fewer-than-four-point, singular, or zero-area polygons.

## Verified correct

- Exported pixels are the same post-color-fix `uint8` arrays passed to metrics (`eval_looped.py:265-287`), and PNG is lossless.
- Full exports are checked against pair stems and the real COCO filenames before rename.
- Export state is a compared manifest key and is seed-0-only.
- Runtime registration selected SA GT with 1,000 files, TESTR Real-Text July GT with 932 files, and ABCNet Real-Text October GT with 847 files.
- Both launcher environments loaded `adet` from the intended TAIR checkout, used the documented configs/weights, and preserved level/Real-Text evaluator dispatch.
- Four `--check_only` launcher runs left the TAIR installation’s file inventory, sizes, and mtimes unchanged.
- Real TESTR and ABCNet outputs recomputed exactly to logged four-decimal scores. For TESTR Real-Text, the 932-image protocol gives F=0.5263 while the clearly labelled 847-image restricted result gives F=0.5509.
- An existing TESTR lexicon output uses the assumed direct details layout and parsed as 1,000 images/2,206 instances.
- Actual GT line ordering matches all 2,206 SA-Text instances and all 1,857 included Real-Text instances in both GT zips; polygons match after reversed traversal, within 0.5 px for quantized SA-Text and exactly for Real-Text.
- All actual annotations are 16-point, nondegenerate polygons; rectification preserves their supplied reading direction.
- Region recognition excludes the 38 non-ASCII SA-Text instances from accuracy/CER and paired accuracy; Real-Text has none.
- Dataset-aware source parsing covers every stem and produces 986 SA-Text and 235 Real-Text source clusters.
- The paired ratio bootstrap resamples source clusters and recomputes F from resampled summed counts.
- Isolated tests: 18/18 OCR tests and 41/41 pre-existing evaluator tests passed under the project environment.

## Regressions against previously passed behaviour

None.

## Could not check without a GPU

A full TESTR/ABCNet model forward on a newly exported unit, real-model export pixel generation, end-to-end score equivalence for the new launcher, and full-inference scratch cleanup/write behavior were not executed. Launcher setup, evaluator construction, GT/lexicon remapping, and installation immutability were checked without loading a model.

G2O-R1-VERDICT-J6S3: FINDINGS
tokens used
243,874
Reviewed commit `47611d5`.

## Findings

### OC-01 — BLOCKER — Reported CER is not corpus character error rate

Evidence: `looped_eval/ocr_common.py:46-49` computes an edit-rate separately for each instance, then `looped_eval/ocr_regions.py:74-79` reports:

> `"cer": float(np.mean([r["cer"] for r in scored]))`

That is a macro-average of per-word normalized edit distances, not CER defined as total edits divided by total reference characters.

Failure scenario: one correct two-character word and one wrong one-character word produces `0.5`; corpus CER is `1/3`. Word-length distributions across pass counts can therefore change the reported effect.

Smallest fix: retain edit distance and normalized reference length per instance, report `sum(edits) / sum(reference_lengths)`. If macro averaging is intentional, rename it `mean_instance_cer` and additionally report corpus CER.

### OC-02 — BLOCKER — Export contents are not cryptographically tied to their checkpoint identity

Evidence:

- `eval_looped.py:321-326` stores only `export_dir`; no content hash enters the unit summary.
- `looped_eval/ocr_tair.py:173-184` assigns checkpoint identity solely from an adjacent filename-compatible summary.
- `looped_eval/ocr_tair.py:187-210` computes the image hash only after OCR has run and never compares it with an export-time hash.

A directory containing different or modified pixels can therefore be named beside another unit’s summary and be attributed to that unit. Concurrent modification during OCR can also make the post-run hash describe pixels other than those actually scored.

The scorer also accepts a complete `.partial` directory, and there is a crash window after the final rename but before the summary is written. Those runs receive `unit: null`, yet the CLI still prints headline scores.

Smallest fix: calculate and store the deterministic export hash in the unit summary; before OCR require that hash, `manifest.export_images`, and the recorded real path to match. Hash before and after inference and reject changes. Reject `.partial` and unlinked exports by default, with an explicit override for external image directories.

### OC-03 — BLOCKER — `--allow_unverified_identity` disables unrelated pairing checks

Evidence: `looped_eval/ocr_analyze.py:49-53` returns immediately when identity is absent; seed, sampling steps, color fix, and unit dataset are checked only afterward at lines 54-56.

A focused reproduction showed units differing simultaneously in seed, `n_steps`, and color fix were accepted when both identities were `None`.

Failure scenario: legacy/unlinked results from seed 0/adain/one-step and seed 1/wavelet/two-step can be reported as a paired pass-count comparison.

Smallest fix: check every available pairing field before handling checkpoint identity. The override should relax only identity verification; runs lacking pairing metadata should require a separate, explicit unsafe override.

### OC-04 — MAJOR — Known-invalid lexicon results remain reportable as `e2e_full`

Evidence: `looped_eval/ocr_tair.py:139-143` records `lexicon_invalid`, but:

- `ocr_tair.py:227-229` prints protocol/restricted scores without the warning.
- `looped_eval/ocr_analyze.py:62-80` never checks the flag.

Failure scenario: ABCNet can continue with an absent or empty lexicon, making “full lexicon” results effectively non-lexicon results. The code detects that condition but still permits comparison and reporting under `e2e_full`.

Smallest fix: omit/refuse `e2e_full` whenever `lexicon_invalid` is true, make the analyzer reject it, and surface the condition in CLI output.

### OC-05 — MAJOR — Comparison artifacts omit the comparison’s pass/checkpoint provenance

Evidence: `looped_eval/ocr_analyze.py:78-80` returns only spotter, dataset, mode, verification boolean, statistics, and transitions. It omits both units’ tags, identities, seeds, pass counts, image hashes, and input result paths. It also permits comparing the same pass/run with itself.

Failure scenario: supplying the same result twice yields a valid zero comparison; reversing 1-pass and 4-pass inputs yields a sign-reversed result. The saved JSON contains no pass labels allowing either mistake to be detected later.

Smallest fix: embed immutable A/B provenance, including complete unit metadata and image hashes. For same-checkpoint comparisons, require distinct `n_loops` and record the explicit `A→B` direction.

### OC-06 — MINOR — Instance completeness and polygon correspondence are not enforced

Evidence:

- `looped_eval/ocr_tair.py:99-113` accepts any subset and does not reject duplicate `(stem, gt_idx)` keys.
- `ocr_tair.py:125-138` does not compare the detail-instance set with annotations or per-image GT counts.
- `looped_eval/ocr_analyze.py:28-38` checks only GT text.
- `looped_eval/ocr_common.py:111-114` silently collapses duplicates through dictionary construction.

The fixture test at `tests/test_eval_ocr.py:53-79` accepts only four instances from three of the expected 1,000 images.

Failure scenario: if the same detail file is absent from both runs, transitions silently cover a subset. A swapped pair of equal-text instances can pass the text check and receive the wrong height stratum; 84 SA-Text images contain repeated GT strings.

Smallest fix: require the exact expected `(stem, gt_idx)` set, reject duplicates, retain `gt_points`, and compare polygons to annotations within the known quantization tolerance.

### OC-07 — MINOR — Non-16-point rectification does not follow the longer edge and lacks degeneracy checks

Evidence: despite the comment at `looped_eval/ocr_regions.py:26`, lines 27-29 always choose conventional top-left/top-right corners. For a tall rectangle, that rectifies across its short edge. Lines 22-41 also accept non-finite, zero-area, or too-short polygons without validation.

Failure scenario: a four-point vertical text box can become a roughly 3-pixel-wide crop instead of a rotated, long horizontal word strip.

Smallest fix: explicitly choose the longer rectangle edge as reading direction and reject non-finite, fewer-than-four-point, singular, or zero-area polygons.

## Verified correct

- Exported pixels are the same post-color-fix `uint8` arrays passed to metrics (`eval_looped.py:265-287`), and PNG is lossless.
- Full exports are checked against pair stems and the real COCO filenames before rename.
- Export state is a compared manifest key and is seed-0-only.
- Runtime registration selected SA GT with 1,000 files, TESTR Real-Text July GT with 932 files, and ABCNet Real-Text October GT with 847 files.
- Both launcher environments loaded `adet` from the intended TAIR checkout, used the documented configs/weights, and preserved level/Real-Text evaluator dispatch.
- Four `--check_only` launcher runs left the TAIR installation’s file inventory, sizes, and mtimes unchanged.
- Real TESTR and ABCNet outputs recomputed exactly to logged four-decimal scores. For TESTR Real-Text, the 932-image protocol gives F=0.5263 while the clearly labelled 847-image restricted result gives F=0.5509.
- An existing TESTR lexicon output uses the assumed direct details layout and parsed as 1,000 images/2,206 instances.
- Actual GT line ordering matches all 2,206 SA-Text instances and all 1,857 included Real-Text instances in both GT zips; polygons match after reversed traversal, within 0.5 px for quantized SA-Text and exactly for Real-Text.
- All actual annotations are 16-point, nondegenerate polygons; rectification preserves their supplied reading direction.
- Region recognition excludes the 38 non-ASCII SA-Text instances from accuracy/CER and paired accuracy; Real-Text has none.
- Dataset-aware source parsing covers every stem and produces 986 SA-Text and 235 Real-Text source clusters.
- The paired ratio bootstrap resamples source clusters and recomputes F from resampled summed counts.
- Isolated tests: 18/18 OCR tests and 41/41 pre-existing evaluator tests passed under the project environment.

## Regressions against previously passed behaviour

None.

## Could not check without a GPU

A full TESTR/ABCNet model forward on a newly exported unit, real-model export pixel generation, end-to-end score equivalence for the new launcher, and full-inference scratch cleanup/write behavior were not executed. Launcher setup, evaluator construction, GT/lexicon remapping, and installation immutability were checked without loading a model.

G2O-R1-VERDICT-J6S3: FINDINGS

exec
/bin/bash -lc 'git diff --no-ext-diff --stat 6d6e49b''^ 6d6e49b && git diff --no-ext-diff --unified=40 6d6e49b''^ 6d6e49b -- eval_looped.py looped_eval/ocr_common.py looped_eval/ocr_regions.py looped_eval/ocr_tair.py looped_eval/ocr_analyze.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
 eval_looped.py                                     |  30 +++-
 looped_eval/ocr_abcnet.py                          |  35 ++--
 looped_eval/ocr_analyze.py                         |  96 ++++++++--
 looped_eval/ocr_common.py                          |  77 ++++++--
 looped_eval/ocr_regions.py                         |  24 +--
 looped_eval/ocr_tair.py                            |  81 ++++++---
 looped_eval/tair/abcnet_regions.py                 |   7 +-
 looped_eval/tair/bezier.py                         |   6 +-
 .../abcnet_regions/regions_hq_2images.jsonl        |   6 +-
 tests/test_eval_abcnet.py                          |  14 +-
 tests/test_eval_ocr.py                             | 198 +++++++++++++++++++--
 11 files changed, 456 insertions(+), 118 deletions(-)
diff --git a/eval_looped.py b/eval_looped.py
index 594e5db..4761d36 100644
--- a/eval_looped.py
+++ b/eval_looped.py
@@ -1,72 +1,72 @@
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
 from looped_eval.text_regions import ANNOTATIONS, instances_for, polygon_mask, token_coverage
-from looped_eval.ocr_tair import TAIR_DATASETS, expected_files
+from looped_eval.ocr_tair import TAIR_DATASETS, expected_files, image_dir_fingerprint
 
 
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
             'batch_size', 'save_images', 'pixel_diagnostics', 'annotations_sha256', 'export_images']
 # Value assumed for a compared key that an older manifest does not have.
 MANIFEST_DEFAULTS = {'pixel_diagnostics': 0, 'annotations_sha256': None, 'export_images': False}
 # 'diagnostics' in the manifest: False, or the version of the diagnostic record set. Version 1
@@ -86,142 +86,156 @@ def unit_manifest(a, weight_path, args_json, dataset, pairs, scale, seed, n_step
         'scale': scale, 'limit': a.limit, 'seed': seed, 'n_steps': n_steps, 'n_loops': n_loops,
         'color_fix': cf, 'metrics': EVERY_SEED + (FIRST_SEED_ONLY if seed == a.nr_extra_seed else []),
         'diagnostics': DIAGNOSTICS_VERSION if (a.diagnostics and n_loops > 1) else False,
         'pixel_diagnostics': a.pixel_diagnostics if (a.diagnostics and n_loops > 1) else 0,
         # text regions used by the diagnostics: corrected annotations must not be silently skipped
         'annotations_sha256': (file_sha256(ANNOTATIONS[dataset]) if (a.diagnostics and n_loops > 1
                                                                        and dataset in ANNOTATIONS) else None),
         'noise': NOISE_DOC.strip(),
         'batch_size': a.batch_size, 'save_images': a.save_images if seed == 0 else 0,
         'export_images': bool(a.export_images and seed == 0),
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
+    ex = summary.get('export')
+    if ex and not os.path.isdir(ex['dir']):  # died between the summary write and the rename
+        part = ex['dir'] + '.partial'
+        if not (os.path.isdir(part) and image_dir_fingerprint(part, sorted(os.listdir(part))) == ex['sha256']):
+            raise SystemExit(f'{path}: its export {ex["dir"]} is missing and no matching .partial exists')
+        finish_export(ex)
+        print(f'finished interrupted export: {ex["dir"]}')
     return True
 
 
 def check_finite(name, values):
     bad = [v for v in values if not math.isfinite(v)]
     if bad:
         raise ValueError(f'non-finite {name} values {bad[:5]}: unit not recorded')
 
 
 def diagnostic_records(pipe, a, dataset, batch, idx, diag, hq_u8):
     """Per-image loop diagnostics (looped_eval.mech) for one batch (one sampling step): rel_dh/rel_du,
     latent-space correction stats vs the GT latent and feedback/anchor ratio (both with text/non-text
     splits on annotated datasets) and, for images with index < --pixel_diagnostics, pixel-space
     correction stats."""
     B = len(batch)
     z_gt = pipe.encode_hq(hq_u8)
     inst = instances_for(dataset, [p[0] for p in batch])
     masks = [polygon_mask(i, hq_u8[0].shape[0]) for i in inst] if inst is not None else None
     assert len(diag['z_hat']) == 1, 'diagnostics are defined for one sampling step only'
     cov = lat_cov = None
     if masks is not None:
         grid = int(round(diag['rho'][0][0].shape[1] ** 0.5))
         cov = np.stack([token_coverage(m, grid).ravel() for m in masks])
         lat_cov = np.stack([token_coverage(m, z_gt.shape[-1]) for m in masks])  # (B, h, w) latent cells
     recs = per_image_records(diag, z_gt, cov, lat_cov)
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
 
 
 def start_export(out_base, name):
     """Export directory for a unit's full image set, written as <name>_export.partial and renamed when
     complete, so an interrupted export never looks finished."""
     final = os.path.join(out_base, name + '_export')
     if os.path.exists(final):
         raise SystemExit(f'{final} exists but its unit is not finished; move it away first')
     os.makedirs(final + '.partial', exist_ok=True)
     return final + '.partial'
 
 
-def finish_export(partial, dataset, stems):
+def check_export(partial, dataset, stems):
     """Checks the exported names against what the TAIR coco json lists (all of them for a full unit,
-    a subset with --limit), then renames the directory into place."""
+    a subset with --limit) and returns the export record stored in the unit summary: final directory,
+    image count and content hash (looped_eval.ocr_tair.image_dir_fingerprint). The OCR runners verify
+    this hash before scoring."""
     have = sorted(os.listdir(partial))
     assert have == sorted(s + '.png' for s in stems), f'{partial}: unexpected export contents'
     if dataset in TAIR_DATASETS:
         expected = expected_files(dataset)
         assert set(have) <= set(expected), f'{partial}: names not in the TAIR coco json'
         assert len(stems) < len(expected) or have == expected, f'{partial}: export incomplete vs coco json'
-    final = partial[:-len('.partial')]
-    os.replace(partial, final)
-    return final
+    return {'dir': partial[:-len('.partial')], 'n_images': len(have), 'sha256': image_dir_fingerprint(partial, have)}
+
+
+def finish_export(export):
+    """Renames <dir>.partial into place: done AFTER the unit summary (with the hash) is written. If the
+    process dies in between, the next run finishes the rename (see unit_done)."""
+    os.replace(export['dir'] + '.partial', export['dir'])
+    return export['dir']
 
 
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
     p.add_argument('--export_images', action='store_true',
                    help='seed 0 only: write ALL outputs of each unit as PNG, named as the TAIR ground-truth coco '
                         'json expects (<stem>.png), into <unit>_export/ (for looped_eval.ocr_tair)')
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
@@ -282,85 +296,87 @@ def run_config(pipe, metrics, a, tag, dataset, pairs, scale, seed, n_steps, n_lo
                 check_finite(f'{cf}/{m}', sc[m])
             for k, (stem, _, _) in enumerate(batch):
                 rows[cf].append({'index': idx[k], 'stem': stem, **{m: sc[m][k] for m in metric_names},
                                  **(recs[k] if recs else {})})
                 if export_dir:
                     Image.fromarray(fixed[k]).save(os.path.join(export_dir[cf], stem + '.png'))
                 if seed == 0 and idx[k] < a.save_images:
                     d = os.path.join(out_base, names[cf] + '_images')
                     os.makedirs(d, exist_ok=True)
                     Image.fromarray(fixed[k]).save(os.path.join(d, stem + '.png'))
         print(f'[{tag}/{dataset}/seed{seed}/steps{n_steps}/loops{n_loops}] '
               f'{b0 + len(batch)}/{len(pairs)}', flush=True)
 
     n = len(pairs)
     n_warm = n - min(a.batch_size, n)
     for cf in cfs:
         summary = {
             'tag': tag, 'dataset': dataset, 'seed': seed, 'n_steps': n_steps, 'n_loops': n_loops,
             'color_fix': cf, 'n_images': n, 'limit': a.limit,
             'weights': pipe.weight_path, 'model_loop_kwargs': pipe.model.loop_kwargs,
             'shared_sampler': pipe.shared_sampler and not (a.diagnostics and n_loops > 1),
             'metrics': {m: mean([r[m] for r in rows[cf]]) for m in metric_names},
             'sec_per_image': t_model / n,
             'sec_per_image_excl_first_batch': (t_model_warm / n_warm) if n_warm else None,
             'peak_gpu_mem_gb': peak / 2**30, 'resident_gpu_mem_gb_before_unit': resident / 2**30,
             'timing_scope': 'LQ load + resize + VAE encode + DINOv2 + sampling + decode + quantise; '
                             'excludes colour fix and metrics; peak memory includes resident metric nets',
             'transformer_passes_per_image': n_steps * n_loops,
             'timing_includes_diagnostics': bool(diag_recs),
             'batch_size': a.batch_size, 'noise': NOISE_DOC.strip(),
             'torch': torch.__version__, 'manifest': manifests[cf],
         }
         if diag_recs:
             summary['diagnostics'] = mean_structure([{k: v for k, v in r.items() if k != 'pixel'}
                                                      for r in diag_recs])
             pix = [r['pixel'] for r in diag_recs if 'pixel' in r]
             if pix:
                 summary['diagnostics']['pixel'] = mean_structure(pix)
         os.makedirs(out_base, exist_ok=True)
         if export_dir:
-            summary['export_dir'] = finish_export(export_dir[cf], dataset, [p[0] for p in pairs])
+            summary['export'] = check_export(export_dir[cf], dataset, [p[0] for p in pairs])
         atomic_write(os.path.join(out_base, names[cf] + '.jsonl'),
                      ''.join(json.dumps(r, allow_nan=False) + '\n' for r in rows[cf]))
         atomic_write(os.path.join(out_base, names[cf] + '.summary.json'),
                      json.dumps(summary, indent=1, allow_nan=False))
+        if export_dir:
+            finish_export(summary['export'])  # last: a finished export always has its summary and hash
         print(f'DONE {tag}/{dataset}/{names[cf]}: ' +
               ' '.join(f'{m}={v:.4f}' for m, v in summary['metrics'].items()), flush=True)
 
 
 def main():
     a = parse()
     weight_path, args_json, tag = resolve_checkpoint(a.ckpt, a.step, a.weights)
     tag = a.tag or tag
     if a.assert_same_backbone:
         control_path = resolve_checkpoint(a.assert_same_backbone, a.backbone_step, a.backbone_weights)[0]
         a.backbone_check = backbone_check(weight_path, control_path)  # raises on any difference
         print(f'backbone identical to {control_path}: {a.backbone_check["n_tensors"]} tensors')
     pipe = None
     metrics = None
     for dataset in a.datasets:
         pairs, scale = dataset_pairs(dataset)
         if a.limit:
             pairs = pairs[:a.limit]
         out_base = os.path.join(a.out_dir, tag, dataset)
         for seed in a.seeds:
             for n_steps in a.n_steps:
                 for n_loops in a.n_loops:
                     manifests = {cf: unit_manifest(a, weight_path, args_json, dataset, pairs, scale,
                                                    seed, n_steps, n_loops, cf) for cf in a.color_fix}
                     cfs = [cf for cf in a.color_fix
                            if not unit_done(out_base, unit_name(seed, n_steps, n_loops, cf, a.limit),
                                             manifests[cf], a.accept_legacy)]
                     if not cfs:
                         print(f'skip (done): {tag}/{dataset} seed{seed} steps{n_steps} loops{n_loops}')
                         continue
                     if pipe is None:
                         pipe = Pipeline(weight_path, args_json, a.device)
                         pipe.weight_path = weight_path
                         if any(L > 1 for L in a.n_loops) and not pipe.model.is_looped:
                             raise SystemExit(f'n_loops > 1 requested but {weight_path} has no loop '
                                              f'feedback module (loop_fuse.*/loop_embed.*)')
                         metrics = Metrics(EVERY_SEED + FIRST_SEED_ONLY, a.device)
                     run_config(pipe, metrics, a, tag, dataset, pairs, scale, seed, n_steps, n_loops, cfs,
                                manifests)
 
diff --git a/looped_eval/ocr_analyze.py b/looped_eval/ocr_analyze.py
index 1fe3708..72fa0b2 100644
--- a/looped_eval/ocr_analyze.py
+++ b/looped_eval/ocr_analyze.py
@@ -1,119 +1,181 @@
 """Paired OCR comparisons between two runs on the same images and instances (e.g. 1 vs 4 passes).
 
 TAIR protocol (looped_eval.ocr_tair result.json files):
   * E2E hmean difference B - A, recomputed from per-image counts restricted to this dataset's images,
     with a cluster bootstrap over source images (looped_eval.analyze.source_of);
   * per ground-truth instance transitions (right->right, wrong->right, right->wrong, wrong->same wrong,
     wrong->different wrong; a missed instance is wrong with no prediction), overall and by height in
     the LQ image, length, numeric/alphabetic/mixed and degradation level.
 Region recognition (looped_eval.ocr_regions rows): accuracy difference over scored instances with
 the same cluster bootstrap, and the same transition tables.
 
   python -m looped_eval.ocr_analyze --a run1/result.json --b run4/result.json [--mode e2e_none] --out x.json
+Either kind of result.json (spotting or region recognition) is accepted; both runs must be the same
+kind. Outputs carry both sides' provenance and the direction A -> B (see check_pairing).
 """
 import argparse
 import json
 import os
 
 import numpy as np
 
 from looped_eval.analyze import cluster_bootstrap, source_of
 from looped_eval.ocr_common import cluster_bootstrap_prf_diff, strata, transition_table
 from looped_eval.ocr_tair import expected_files
 from looped_eval.text_regions import instances_for
 
 STRATA = ('height_bin', 'length_bin', 'kind', 'level')
 
 
 def with_strata(rows, dataset):
     """Adds strata fields from the annotations to TAIR instance rows; checks the GT strings agree."""
     stems = sorted({r['stem'] for r in rows})
     ann = dict(zip(stems, instances_for(dataset, stems)))
     out = []
     for r in rows:
         t = ann[r['stem']][r['gt_idx']]
         if t['text'] != r['gt_text']:
             raise ValueError(f'{r["stem"]}#{r["gt_idx"]}: protocol GT {r["gt_text"]!r} != annotation {t["text"]!r}')
         out.append({**r, **strata(t, dataset)})
     return out
 
 
 def tables(rows_a, rows_b):
     return {'all': transition_table(rows_a, rows_b)['all'],
             **{by: transition_table(rows_a, rows_b, by) for by in STRATA}}
 
 
-def check_units(res_a, res_b, same_checkpoint=True, allow_unverified=False):
-    """Both runs must come from eval_looped units with a checkpoint identity, the same seed, steps and
-    colour fix, and (same_checkpoint) the same identity. Returns identity_verified."""
+PAIR_KEYS = ('dataset', 'seed', 'n_steps', 'color_fix')
+
+
+def provenance(res, path=None):
+    u = res.get('unit') or {}
+    return {'path': path, 'linked': bool(res.get('unit')), 'tag': u.get('tag'), 'identity': u.get('identity'),
+            'seed': u.get('seed'), 'n_steps': u.get('n_steps'), 'n_loops': u.get('n_loops'),
+            'color_fix': u.get('color_fix'), 'images_sha256': res.get('images_sha256'),
+            'scorer': res.get('spotter') or res.get('recogniser')}
+
+
+def check_pairing(res_a, res_b, same_checkpoint=True, allow_unverified_identity=False, allow_unlinked=False):
+    """Every available pairing field is checked first, in every case; overrides only relax what is
+    missing. Units must agree on dataset, seed, steps and colour fix; known checkpoint identities must
+    agree for a same-checkpoint comparison (even with the identity override), whose pass counts must
+    differ; a run compared with itself is an error. A run without an eval_looped unit needs
+    allow_unlinked; a unit without a checkpoint identity needs allow_unverified_identity.
+    Returns {'pairing_verified', 'identity_verified'}."""
+    if res_a is res_b:
+        raise ValueError('comparing a run with itself')
     ua, ub = res_a.get('unit'), res_b.get('unit')
-    if not (ua and ub and ua['identity'] and ub['identity']):
-        if allow_unverified:
-            return False
-        raise ValueError('a run has no eval_looped unit identity; pass allow_unverified=True to compare anyway')
-    for k in ('seed', 'n_steps', 'color_fix', 'dataset'):
+    if res_a.get('images_sha256') and res_a.get('images_sha256') == res_b.get('images_sha256') and ua == ub:
+        raise ValueError('comparing a run with itself (same images and unit)')
+    if ua is None or ub is None:
+        if not allow_unlinked:
+            raise ValueError('a run has no eval_looped unit (no pairing metadata); pass allow_unlinked to compare it')
+        return {'pairing_verified': False, 'identity_verified': False}
+    for k in PAIR_KEYS:
         if ua[k] != ub[k]:
             raise ValueError(f'runs come from units with different {k}: {ua[k]} vs {ub[k]}')
-    if same_checkpoint and ua['identity'] != ub['identity']:
-        raise ValueError('runs come from different checkpoints')
-    return True
+    ia, ib = ua.get('identity'), ub.get('identity')
+    if same_checkpoint:
+        if ia and ib and ia != ib:
+            raise ValueError('runs come from different checkpoints')
+        if ua.get('n_loops') == ub.get('n_loops'):
+            raise ValueError(f'same-checkpoint comparison needs distinct pass counts (both {ua["n_loops"]})')
+    verified = bool(ia and ib)
+    if not verified and not allow_unverified_identity:
+        raise ValueError('a run has no checkpoint identity; pass allow_unverified_identity to compare anyway')
+    return {'pairing_verified': True, 'identity_verified': verified}
+
 
+def _header(res_a, res_b, paths, checks):
+    return {'direction': 'A -> B (differences are B minus A)', 'a': provenance(res_a, paths[0]),
+            'b': provenance(res_b, paths[1]), **checks}
 
-def compare_tair(res_a, res_b, mode='e2e_none', n_boot=10000, seed=0, same_checkpoint=True, allow_unverified=False):
+
+def compare_tair(res_a, res_b, mode='e2e_none', n_boot=10000, seed=0, same_checkpoint=True,
+                 allow_unverified=False, allow_unlinked=False, paths=(None, None)):
     for k in ('spotter', 'dataset'):
         if res_a[k] != res_b[k]:
             raise ValueError(f'runs differ in {k}: {res_a[k]} vs {res_b[k]}')
-    verified = check_units(res_a, res_b, same_checkpoint, allow_unverified)
+    for r in (res_a, res_b):
+        if mode not in r['modes'] or (mode == 'e2e_full' and r.get('lexicon_invalid')):
+            raise ValueError(f'{mode} is not available in a run (lexicon invalid or not scored)')
+    checks = check_pairing(res_a, res_b, same_checkpoint, allow_unverified, allow_unlinked)
     ma, mb = res_a['modes'][mode], res_b['modes'][mode]
     pa = {r['stem']: r for r in ma['per_image']}
     pb = {r['stem']: r for r in mb['per_image']}
     images = {os.path.splitext(n)[0] for n in expected_files(res_a['dataset'])}  # this dataset's images only
     keep = sorted(s for s in pa if s in pb and s in images)
     if len(keep) != len(images):
         raise ValueError(f'per-image counts cover {len(keep)} of {len(images)} images')
     ca = [[pa[s]['e2e_correct'], pa[s]['det_care'], pa[s]['gt_care']] for s in keep]
     cb = [[pb[s]['e2e_correct'], pb[s]['det_care'], pb[s]['gt_care']] for s in keep]
     ds = res_a['dataset']
     ra, rb = with_strata(ma['instances'], ds), with_strata(mb['instances'], ds)
-    return {'spotter': res_a['spotter'], 'dataset': ds, 'mode': mode, 'identity_verified': verified,
+    return {**_header(res_a, res_b, paths, checks), 'spotter': res_a['spotter'], 'dataset': ds, 'mode': mode,
             'e2e_hmean_diff': cluster_bootstrap_prf_diff(ca, cb, [source_of(s, ds) for s in keep], n_boot, seed),
             'transitions': tables(ra, rb)}
 
 
 def compare_region_rows(rows_a, rows_b, dataset, n_boot=10000, seed=0):
     ia = {(r['stem'], r['gt_idx']): r for r in rows_a if r['correct'] is not None}
     ib = {(r['stem'], r['gt_idx']): r for r in rows_b if r['correct'] is not None}
     if set(ia) != set(ib):
         raise ValueError('scored instance sets differ')
     keys = sorted(ia)
     d = np.array([float(ib[k]['correct']) - float(ia[k]['correct']) for k in keys])
     return {'accuracy_diff': cluster_bootstrap(d, [source_of(k[0], dataset) for k in keys], n_boot, seed),
             'transitions': tables([ia[k] for k in keys], [ib[k] for k in keys])}
 
 
+def compare_regions(res_a, res_b, n_boot=10000, seed=0, same_checkpoint=True, allow_unverified=False,
+                    allow_unlinked=False, paths=(None, None)):
+    """Two region-recognition results (looped_eval.ocr_abcnet result.json)."""
+    for k in ('recogniser', 'dataset'):
+        if res_a[k] != res_b[k]:
+            raise ValueError(f'runs differ in {k}: {res_a[k]} vs {res_b[k]}')
+    checks = check_pairing(res_a, res_b, same_checkpoint, allow_unverified, allow_unlinked)
+    return {**_header(res_a, res_b, paths, checks), 'recogniser': res_a['recogniser'], 'dataset': res_a['dataset'],
+            **compare_region_rows(res_a['rows'], res_b['rows'], res_a['dataset'], n_boot, seed)}
+
+
 def main(argv=None):
     p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
     p.add_argument('--a', required=True, help='result.json of run A (e.g. 1 pass)')
     p.add_argument('--b', required=True, help='result.json of run B')
     p.add_argument('--mode', default='e2e_none', choices=['e2e_none', 'e2e_full'])
     p.add_argument('--n_boot', type=int, default=10000)
     p.add_argument('--out', default=None)
     p.add_argument('--control', action='store_true', help='B is a different (control) checkpoint')
     p.add_argument('--allow_unverified_identity', action='store_true')
+    p.add_argument('--allow_unlinked', action='store_true', help='runs without eval_looped units (marked)')
     a = p.parse_args(argv)
+    if os.path.realpath(a.a) == os.path.realpath(a.b):
+        raise SystemExit('comparing a result with itself')
     with open(a.a) as f:
         ra = json.load(f)
     with open(a.b) as f:
         rb = json.load(f)
-    res = compare_tair(ra, rb, a.mode, a.n_boot, same_checkpoint=not a.control,
-                       allow_unverified=a.allow_unverified_identity)
-    print(json.dumps({k: res[k] for k in ('spotter', 'dataset', 'mode', 'e2e_hmean_diff')}, indent=1))
+    kw = dict(same_checkpoint=not a.control, allow_unverified=a.allow_unverified_identity,
+              allow_unlinked=a.allow_unlinked, paths=(os.path.realpath(a.a), os.path.realpath(a.b)))
+    if 'spotter' in ra:
+        res = compare_tair(ra, rb, a.mode, a.n_boot, **kw)
+        head = res['e2e_hmean_diff']
+    else:
+        res = compare_regions(ra, rb, a.n_boot, **kw)
+        head = res['accuracy_diff']
+    if not res['pairing_verified']:
+        print('UNLINKED RUN(S): pairing and checkpoint identity not verified')
+    elif not res['identity_verified']:
+        print('CHECKPOINT IDENTITY NOT VERIFIED')
+    print(json.dumps({k: res[k] for k in ('direction', 'a', 'b')}, indent=1))
+    print(json.dumps(head, indent=1))
     print(json.dumps(res['transitions']['all'], indent=1))
     if a.out:
         with open(a.out, 'w') as f:
             json.dump(res, f, indent=1, allow_nan=False)
     return res
 
 
 if __name__ == '__main__':
     main()
diff --git a/looped_eval/ocr_common.py b/looped_eval/ocr_common.py
index e87684a..1be220c 100644
--- a/looped_eval/ocr_common.py
+++ b/looped_eval/ocr_common.py
@@ -1,105 +1,160 @@
 """Recogniser-independent OCR analysis: string normalisation, CER, instance strata, transitions.
 
 Instances are the annotated ground-truth text instances (looped_eval.text_regions); instance i of
 an image is gt_idx i in the TAIR protocol's ground-truth zip (same order and polygons, verified for
 SA-Text and both Real-Text zips), so outcomes from both analyses refer to the same instance.
 
 Normalisation (word accuracy and CER): Unicode NFKC, upper-case, surrounding whitespace removed,
 then leading and trailing characters from the TAIR protocol's special set !?.:,*"()·[]/' removed
 (repeatedly) from both strings; inner punctuation and spaces are kept. A ground truth with a
 character outside printable ASCII is "out of charset" (the recognisers and the TAIR protocol emit
 ASCII only); such instances are recorded but excluded from accuracy and CER by default.
+
+CER is a corpus rate: sum of edit distances / sum of reference lengths (normalised strings). The
+per-instance ratio edit / max(1, reference length) is kept as `instance_ned`; its mean is reported
+as `mean_instance_ned`, never as CER.
+
+Polygons: every annotation is a 16-point polygon (8 top points in reading direction, then 8 bottom
+points in reverse); anything else is an error (check_polygon).
 """
 import unicodedata
 
 import numpy as np
 
 SPECIAL = '!?.:,*"()·[]/\''
 HEIGHT_BINS = [0, 4, 8, 16, float('inf')]    # text height in the LQ image, pixels
 LENGTH_BINS = [1, 2, 4, 7, float('inf')]     # characters: 1 | 2-3 | 4-6 | 7+
 LEVEL_OF = {'satext_lv1': 'lv1', 'satext_lv2': 'lv2', 'satext_lv3': 'lv3', 'realtext': 'realtext'}
 
 
 def normalize(s):
     s = unicodedata.normalize('NFKC', s or '').upper().strip()
     while s and s[0] in SPECIAL:
         s = s[1:]
     while s and s[-1] in SPECIAL:
         s = s[:-1]
     return s.strip()
 
 
 def in_charset(s):
     return all(32 <= ord(c) < 127 for c in s)
 
 
 def levenshtein(a, b):
     prev = list(range(len(b) + 1))
     for i, ca in enumerate(a, 1):
         cur = [i]
         for j, cb in enumerate(b, 1):
             cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
         prev = cur
     return prev[-1]
 
 
-def cer(gt, pred):
-    """Character error rate of normalised strings: edit distance / max(1, len(gt))."""
+def edits(gt, pred):
+    """(edit distance, reference length) of the normalised strings; a missing prediction is ''."""
     g, p = normalize(gt), normalize(pred)
-    return levenshtein(g, p) / max(1, len(g))
+    return levenshtein(g, p), len(g)
+
+
+def corpus_cer(pairs):
+    """Corpus character error rate from (edits, reference length) pairs: sum(edits) / sum(lengths)."""
+    e = sum(x for x, _ in pairs)
+    n = sum(y for _, y in pairs)
+    return e / n if n else None
+
+
+def check_polygon(polygon):
+    """A 16-point polygon of finite coordinates with non-zero area, as float64 (16, 2)."""
+    p = np.asarray(polygon, dtype=np.float64)
+    if p.shape != (16, 2) or not np.isfinite(p).all():
+        raise ValueError(f'expected 16 finite (x, y) points, got shape {p.shape}')
+    x, y = p[:, 0], p[:, 1]
+    if abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)) == 0:
+        raise ValueError('polygon has zero area')
+    return p
+
+
+def polygon_distance(points, polygon):
+    """Symmetric max nearest-point distance between two point sets (e.g. protocol GT points, which are
+    rounded to integers, and an annotation polygon)."""
+    a = np.asarray(points, dtype=np.float64).reshape(-1, 2)
+    b = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
+    d = np.linalg.norm(a[:, None] - b[None], axis=2)
+    return float(max(d.min(1).max(), d.min(0).max()))
 
 
 def word_correct(gt, pred):
     return pred is not None and normalize(gt) == normalize(pred)
 
 
+GT_POINT_TOL = 1.0  # px: the protocol's GT zip rounds polygon points to integers (max 0.7 px measured)
+
+
+def validate_instances(rows, dataset, stems, points_key, tol):
+    """Per-instance rows must be exactly the annotated instances of `stems`: no duplicates, none missing
+    or extra, and each row's ground-truth string and polygon (rows[points_key], within `tol` px) must
+    match annotation instance gt_idx of its image (strings alone repeat within 84 SA-Text images)."""
+    from looped_eval.text_regions import instances_for
+    stems = sorted(stems)
+    ann = dict(zip(stems, instances_for(dataset, stems)))
+    keys = [(r['stem'], r['gt_idx']) for r in rows]
+    if len(set(keys)) != len(keys):
+        raise ValueError(f'duplicate instances: {sorted(k for k in set(keys) if keys.count(k) > 1)[:3]}')
+    expected = {(st, i) for st in stems for i in range(len(ann[st]))}
+    missing, extra = sorted(expected - set(keys)), sorted(set(keys) - expected)
+    if missing or extra:
+        raise ValueError(f'instance set differs from the annotations: missing {missing[:3]}, extra {extra[:3]}')
+    for r in rows:
+        t = ann[r['stem']][r['gt_idx']]
+        if t['text'] != r['gt_text']:
+            raise ValueError(f'{r["stem"]}#{r["gt_idx"]}: GT text {r["gt_text"]!r} != annotation {t["text"]!r}')
+        d = polygon_distance(r[points_key], t['polygon'])
+        if d > tol:
+            raise ValueError(f'{r["stem"]}#{r["gt_idx"]}: GT polygon is {d:.2f} px from annotation instance {r["gt_idx"]}')
+
+
 def text_height(polygon):
     """Height along the text of a 16-point polygon (8 top points, then 8 bottom points in reverse):
-    mean distance between top point i and bottom point 15 - i. Other point counts: the shorter side
-    of the minimum-area rectangle."""
-    p = np.asarray(polygon, dtype=np.float64)
-    if len(p) == 16:
-        return float(np.linalg.norm(p[:8] - p[::-1][:8], axis=1).mean())
-    import cv2
-    (_, _), (w, h), _ = cv2.minAreaRect(p.astype(np.float32))
-    return float(min(w, h))
+    mean distance between top point i and bottom point 15 - i."""
+    p = check_polygon(polygon)
+    return float(np.linalg.norm(p[:8] - p[::-1][:8], axis=1).mean())
 
 
 def _bin(v, edges, fmt):
     for lo, hi in zip(edges[:-1], edges[1:]):
         if lo <= v < hi:
             return fmt(lo, hi)
     raise ValueError(v)
 
 
 def strata(instance, dataset, scale=4):
     """Stratification fields of one annotated instance."""
     s = normalize(instance['text']).replace(' ', '')
     h_lq = text_height(instance['polygon']) / scale
     n = len(s)
     return {
         'height_lq': h_lq,
         'height_bin': _bin(h_lq, HEIGHT_BINS, lambda lo, hi: f'{lo:g}-{hi:g}px' if hi != float('inf') else f'>={lo:g}px'),
         'length': n,
         'length_bin': _bin(max(n, 1), LENGTH_BINS,
                            lambda lo, hi: f'{lo}' if hi - lo == 1 else (f'{lo}-{hi - 1}' if hi != float('inf') else f'{lo}+')),
         'kind': 'numeric' if s.isdigit() else ('alphabetic' if s.isalpha() else 'mixed'),
         'level': LEVEL_OF.get(dataset, dataset),
         'in_charset': in_charset(instance['text']),
     }
 
 
 def transition(a, b):
     """Per-instance outcome change between two runs. a, b: {'correct': bool, 'pred': str or None}."""
     if a['correct'] and b['correct']:
         return 'right->right'
     if b['correct']:
         return 'wrong->right'
     if a['correct']:
         return 'right->wrong'
     same = normalize(a['pred']) == normalize(b['pred']) if (a['pred'] is not None and b['pred'] is not None) \
         else a['pred'] is None and b['pred'] is None
     return 'wrong->same wrong' if same else 'wrong->different wrong'
 
 
 TRANSITIONS = ['right->right', 'wrong->right', 'right->wrong', 'wrong->same wrong', 'wrong->different wrong']
diff --git a/looped_eval/ocr_regions.py b/looped_eval/ocr_regions.py
index 05c561a..f83f141 100644
--- a/looped_eval/ocr_regions.py
+++ b/looped_eval/ocr_regions.py
@@ -1,84 +1,78 @@
 """Recognition restricted to ground-truth text regions (recogniser-independent part).
 
 Each annotated instance is cut out of the restored image and rectified, then passed to a recogniser;
 the outcome per instance does not depend on detection. Polygons have 16 points: 8 along the top edge
 (reading direction), then 8 along the bottom edge in reverse (verified on all 2206 SA-Text and 1857
 Real-Text instances). Rectification maps each of the 7 quadrilaterals (top i, top i+1, bottom i+1,
 bottom i) to a strip of height `out_h` and width proportional to its mean edge length, with a
 perspective warp per strip, and concatenates the strips: curved text becomes a straight line.
 
 A recogniser is any callable: list of HxWx3 uint8 crops -> list of (text, confidence).
 """
 import cv2
 import numpy as np
 
-from looped_eval.ocr_common import cer, normalize, strata, word_correct
+from looped_eval.ocr_common import check_polygon, corpus_cer, edits, normalize, strata, word_correct
 from looped_eval.text_regions import instances_for
 
 
 def rectify(img, polygon, out_h=32, max_w=1024):
-    """Rectified crop (out_h, W, 3) uint8 of a 16-point text polygon; other point counts use the
-    minimum-area rectangle."""
-    p = np.asarray(polygon, dtype=np.float32)
-    if len(p) != 16:
-        rect = cv2.minAreaRect(p)
-        box = cv2.boxPoints(rect)
-        # order: top-left, top-right, bottom-right, bottom-left along the longer side
-        s, d = box.sum(1), np.diff(box, axis=1).ravel()
-        tl, br, tr, bl = box[np.argmin(s)], box[np.argmax(s)], box[np.argmin(d)], box[np.argmax(d)]
-        top, bottom = np.stack([tl, tr]), np.stack([bl, br])
-    else:
-        top, bottom = p[:8], p[8:][::-1]
+    """Rectified crop (out_h, W, 3) uint8 of a 16-point text polygon (anything else is an error)."""
+    p = check_polygon(polygon).astype(np.float32)
+    top, bottom = p[:8], p[8:][::-1]
     strips = []
     for i in range(len(top) - 1):
         q = np.stack([top[i], top[i + 1], bottom[i + 1], bottom[i]]).astype(np.float32)
         seg_len = 0.5 * (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]))
         seg_h = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
         w = max(1, int(round(seg_len * out_h / max(seg_h, 1e-3))))
         dst = np.float32([[0, 0], [w, 0], [w, out_h], [0, out_h]])
         M = cv2.getPerspectiveTransform(q, dst)
         strips.append(cv2.warpPerspective(img, M, (w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
     out = np.concatenate(strips, axis=1)
     if out.shape[1] > max_w:
         out = cv2.resize(out, (max_w, out_h), interpolation=cv2.INTER_AREA)
     return out
 
 
 def region_ocr(images, dataset, recognise, batch=64, include_out_of_charset=False):
     """Per-instance rows for restored images {stem: HxWx3 uint8} of an annotated dataset."""
     stems = sorted(images)
     inst = instances_for(dataset, stems)
     if inst is None:
         raise ValueError(f'{dataset} has no text annotations')
     jobs = []
     for stem, instances in zip(stems, inst):
         for i, t in enumerate(instances):
             jobs.append((stem, i, t))
     preds = []
     for b0 in range(0, len(jobs), batch):
         crops = [rectify(images[s], t['polygon']) for s, _, t in jobs[b0:b0 + batch]]
         out = recognise(crops)
         assert len(out) == len(crops), 'recogniser returned a different number of results'
         preds.extend(out)
     return [score_row(stem, i, t, text, conf, dataset, include_out_of_charset)
             for (stem, i, t), (text, conf) in zip(jobs, preds)]
 
 
 def score_row(stem, gt_idx, instance, pred, conf, dataset, include_out_of_charset=False):
     """One per-instance row (the format ocr_analyze consumes) from a ground-truth instance and a prediction."""
     st = strata(instance, dataset)
     scored = st['in_charset'] or include_out_of_charset
+    e, n = edits(instance['text'], pred)
     return {'stem': stem, 'gt_idx': gt_idx, 'gt_text': instance['text'], 'gt_norm': normalize(instance['text']),
             'pred': pred, 'pred_norm': normalize(pred), 'confidence': float(conf),
             'correct': bool(word_correct(instance['text'], pred)) if scored else None,
-            'cer': cer(instance['text'], pred) if scored else None, **st}
+            'edits': e if scored else None, 'ref_len': n if scored else None,
+            'instance_ned': e / max(1, n) if scored else None, **st}
 
 
 def summarize(rows):
     scored = [r for r in rows if r['correct'] is not None]
     return {'n_instances': len(rows), 'n_scored': len(scored),
             'n_out_of_charset': sum(1 for r in rows if not r['in_charset']),
             'word_accuracy': float(np.mean([r['correct'] for r in scored])) if scored else None,
-            'cer': float(np.mean([r['cer'] for r in scored])) if scored else None,
+            'cer': corpus_cer([(r['edits'], r['ref_len']) for r in scored]) if scored else None,
+            'mean_instance_ned': float(np.mean([r['instance_ned'] for r in scored])) if scored else None,
             'normalisation': 'NFKC, upper-case, strip surrounding whitespace and the TAIR special characters '
                              '!?.:,*"()·[]/\' at both ends; inner punctuation kept; non-ASCII ground truth excluded'}
diff --git a/looped_eval/ocr_tair.py b/looped_eval/ocr_tair.py
index 280f74a..1921692 100644
--- a/looped_eval/ocr_tair.py
+++ b/looped_eval/ocr_tair.py
@@ -1,233 +1,274 @@
 """TAIR text-spotting protocol (TESTR, ABCNet v2) on one directory of restored images, and parsing.
 
 Runner: `looped_eval/tair/launch.py` is started with the spotter's conda-env python (`-I`) from a
 private working directory under the job's output directory, with EVAL_SAVE_DETAILS=1 and
 EVAL_DETAILS_DIR=<out>/details. Nothing under /mnt/nvme1n1/hyunbin/TAIR_eval is written. See the
 launcher's docstring for how registration, scratch files and the path remap work.
 
   python -m looped_eval.ocr_tair --images <unit>_export --dataset satext_lv1 --spotter testr \
       --gpu 6 --out <unit>_tair_testr [--lexicon]
 
 Outputs in --out: run.log, work/ (their scratch, deleted by their code), details/, result.json:
   protocol: the evaluator's own numbers (copypaste blocks): det, e2e_none, e2e_full (when run).
   restricted: the same recomputed from per-image counts over the images of this dataset only.
     They differ only for TESTR on real_benchmark: its July GT zip has 932 samples, 85 of which are
     not among the 847 images, and the protocol counts their 160 instances as missed.
   per_image: [{stem, gt_care, det_care, e2e_correct, det_correct}] (from details/summary.csv)
   instances: [{stem, gt_idx, gt_text, outcome: correct|wrong_text|missed, correct, pred, ned, iou}]
 """
 import argparse
 import csv
 import glob
 import hashlib
 import json
 import os
 import re
 import subprocess
 import time
 
-from looped_eval.ocr_common import prf
+from looped_eval.ocr_common import GT_POINT_TOL, prf, validate_instances
 
 TAIR_ROOT = '/mnt/nvme1n1/hyunbin/TAIR_eval'
 OLD_ROOT = '/mnt/dataset1/hyunbin/TAIR_eval'  # hardcoded in their code and develop installs
 CONDA = '/home/cvlab20/anaconda3/envs'
 LAUNCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tair', 'launch.py')
 
 SPOTTERS = {
     'testr': dict(python=f'{CONDA}/TESTR_tair/bin/python', repo=f'{TAIR_ROOT}/TESTR',
                   config='configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml',
                   weights='totaltext_testr_R_50_polygon.pth', gt={'samtext': 'samtext', 'real_benchmark': 'real_benchmark_jul'}),
     'abcnet': dict(python=f'{CONDA}/abcnet_tair/bin/python', repo=f'{TAIR_ROOT}/ABCNetv2',
                    config='configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml',
                    weights='model_v2_totaltext.pth', gt={'samtext': 'samtext', 'real_benchmark': 'real_benchmark_oct'}),
 }
 # our dataset -> (TAIR name prefix, ground-truth family, coco json listing the images)
 TAIR_DATASETS = {
     'satext_lv1': ('samtext_lv1', 'samtext', f'{TAIR_ROOT}/gt_data/samtext/dataset_coco_png.json'),
     'satext_lv2': ('samtext_lv2', 'samtext', f'{TAIR_ROOT}/gt_data/samtext/dataset_coco_png.json'),
     'satext_lv3': ('samtext_lv3', 'samtext', f'{TAIR_ROOT}/gt_data/samtext/dataset_coco_png.json'),
     'realtext': ('real_benchmark', 'real_benchmark', f'{TAIR_ROOT}/gt_data/real_benchmark_jul/dataset_coco_png.json'),
 }
 
 
 def expected_files(dataset):
     """Sorted image file names the coco json (and so the protocol's data loader) expects."""
     with open(TAIR_DATASETS[dataset][2]) as f:
         return sorted(im['file_name'] for im in json.load(f)['images'])
 
 
 # ----------------------------------------------------------------------------- parsing
 
 _TASK = re.compile(r'copypaste: Task: (\S+)')
 _VALS = re.compile(r'copypaste: ([0-9.]+),([0-9.]+),([0-9.]+)\s*$')
 
 
 def parse_copypaste(log_text):
     """{task: {'precision','recall','hmean'}} from detectron2's copypaste blocks (last occurrence wins)."""
     out, task = {}, None
     for line in log_text.splitlines():
         m = _TASK.search(line)
         if m:
             task = m.group(1)
             continue
         m = _VALS.search(line)
         if m and task:
             out[task] = dict(zip(('precision', 'recall', 'hmean'), map(float, m.groups())))
             task = None
     return out
 
 
 def protocol_numbers(tasks, spotter, lexicon):
     """Map the evaluator's task names to det / e2e_none / e2e_full."""
     res = {'det': tasks.get('DETECTION_ONLY_RESULTS')}
     if spotter == 'testr':  # one E2E task per run; lexicon chosen by TEST.USE_LEXICON
         res['e2e_full' if lexicon else 'e2e_none'] = tasks.get('E2E_RESULTS')
     else:  # ABCNet v2 scores both in one run
         res['e2e_none'] = tasks.get('None-E2E_RESULTS')
         res['e2e_full'] = tasks.get('Generic-E2E_RESULTS')
     return {k: v for k, v in res.items() if v is not None}
 
 
 def read_summary_csv(path):
     with open(path, newline='', encoding='utf-8') as f:
         rows = list(csv.DictReader(f))
     assert rows and 'num_gt_care' in rows[0], f'{path}: no header or wrong format'
     return [{'stem': r['sample'], 'gt_care': int(r['num_gt_care']), 'det_care': int(r['num_det_care']),
              'e2e_correct': int(float(r['detCorrect'])), 'det_correct': int(float(r['detOnlyCorrect']))} for r in rows]
 
 
 def read_instances(details_dir):
-    """Per ground-truth instance outcomes from the per-sample details JSONs."""
+    """Per ground-truth instance outcomes from the per-sample details JSONs. `ned_similarity` is the
+    protocol's 1 - edit / max(len) for matched instances (a similarity, not an error rate)."""
     out = []
     for path in sorted(glob.glob(os.path.join(details_dir, '*.json'))):
         with open(path, encoding='utf-8') as f:
             d = json.load(f)
         stem = os.path.splitext(os.path.basename(d['sample_id']))[0]
         for m in d['matches']:
-            out.append({'stem': stem, 'gt_idx': m['gt_idx'], 'gt_text': m['gt_text'],
+            out.append({'stem': stem, 'gt_idx': m['gt_idx'], 'gt_text': m['gt_text'], 'gt_points': m['gt_points'],
                         'outcome': 'correct' if m['text_exact'] else 'wrong_text', 'correct': bool(m['text_exact']),
-                        'pred': m['det_text'], 'ned': m['ned'], 'iou': m['iou']})
+                        'pred': m['det_text'], 'ned_similarity': m['ned'], 'iou': m['iou']})
         for u in d['unmatched_gt']:
-            out.append({'stem': stem, 'gt_idx': u['gt_idx'], 'gt_text': u['gt_text'], 'outcome': 'missed',
-                        'correct': False, 'pred': None, 'ned': None, 'iou': None})
+            out.append({'stem': stem, 'gt_idx': u['gt_idx'], 'gt_text': u['gt_text'], 'gt_points': u['gt_points'],
+                        'outcome': 'missed', 'correct': False, 'pred': None, 'ned_similarity': None, 'iou': None})
     return sorted(out, key=lambda r: (r['stem'], r['gt_idx']))
 
 
 def restricted(per_image, stems):
     keep = [r for r in per_image if r['stem'] in stems]
     tot = {k: sum(r[k] for r in keep) for k in ('gt_care', 'det_care', 'e2e_correct', 'det_correct')}
     p, r, f = prf(tot['e2e_correct'], tot['det_care'], tot['gt_care'])
     dp, dr, df = prf(tot['det_correct'], tot['det_care'], tot['gt_care'])
     return {'n_images': len(keep), **tot, 'e2e': {'precision': p, 'recall': r, 'hmean': f},
             'det': {'precision': dp, 'recall': dr, 'hmean': df}}
 
 
 def collect(out_dir, spotter, dataset, lexicon):
     """Parse a finished run directory into the result record."""
     with open(os.path.join(out_dir, 'run.log'), encoding='utf-8', errors='replace') as f:
         log = f.read()
     stems = {os.path.splitext(n)[0] for n in expected_files(dataset)}
     # ABCNet v2 writes details per lexicon mode into sub-directories; TESTR directly.
     sub = {'testr': {'e2e_full' if lexicon else 'e2e_none': ''},
            'abcnet': {'e2e_none': 'non_lexicon', 'e2e_full': 'lexicon'}}[spotter]
+    lexicon_missing = ('lexicon/pair file not found' in log) or ('lexicon file at' in log and 'was empty' in log)
+    if lexicon_missing:
+        print(f'LEXICON INVALID in {out_dir}: missing or empty lexicon file; e2e_full omitted', flush=True)
+        sub.pop('e2e_full', None)
     modes = {}
     for mode, d in sub.items():
         ddir = os.path.join(out_dir, 'details', d)
         per_image = read_summary_csv(os.path.join(ddir, 'summary.csv'))
-        modes[mode] = {'restricted': restricted(per_image, stems), 'per_image': per_image,
-                       'instances': [r for r in read_instances(ddir) if r['stem'] in stems]}
-    lexicon_missing = ('lexicon/pair file not found' in log) or ('lexicon file at' in log and 'was empty' in log)
+        instances = [r for r in read_instances(ddir) if r['stem'] in stems]
+        # every annotated instance of every scored image, exactly once, with matching string and polygon
+        validate_instances(instances, dataset, {r['stem'] for r in per_image} & stems, 'gt_points', GT_POINT_TOL)
+        modes[mode] = {'restricted': restricted(per_image, stems), 'per_image': per_image, 'instances': instances}
     m = re.search(r'Total inference time: ([0-9:.]+) \(([0-9.]+) s / (?:img|iter)', log)
-    return {'spotter': spotter, 'dataset': dataset, 'lexicon_run': lexicon,
-            'protocol': protocol_numbers(parse_copypaste(log), spotter, lexicon),
+    protocol = protocol_numbers(parse_copypaste(log), spotter, lexicon)
+    if lexicon_missing:
+        protocol.pop('e2e_full', None)
+    return {'spotter': spotter, 'dataset': dataset, 'lexicon_run': lexicon, 'protocol': protocol,
             'lexicon_invalid': bool(lexicon_missing), 'sec_per_image': float(m.group(2)) if m else None,
             'modes': modes}
 
 
 # ----------------------------------------------------------------------------- running
 
 def image_dir_fingerprint(image_dir, names):
     h = hashlib.sha256()
     for n in names:
         h.update(n.encode())
         with open(os.path.join(image_dir, n), 'rb') as f:
             h.update(hashlib.sha256(f.read()).digest())
     return h.hexdigest()
 
 
 def build_command(spotter, dataset, image_dir, out_dir, lexicon=False):
     s, (prefix, family, coco) = SPOTTERS[spotter], TAIR_DATASETS[dataset]
     name = f'{prefix}__lvosr_{hashlib.sha1(os.path.realpath(image_dir).encode()).hexdigest()[:12]}'
     cmd = [s['python'], '-I', LAUNCH, '--repo', s['repo'], '--config', os.path.join(s['repo'], s['config']),
            '--weights', os.path.join(s['repo'], s['weights']), '--name', name, '--coco_json', coco,
            '--image_root', os.path.realpath(image_dir), '--output_dir', os.path.join(out_dir, 'd2')]
     if spotter == 'testr':
         cmd += ['--use_lexicon', 'True' if lexicon else 'False']
     elif lexicon:
         raise ValueError('ABCNet v2 scores with and without lexicon in one run; do not pass --lexicon')
     if not os.path.isdir(OLD_ROOT):
         cmd += ['--remap', f'{OLD_ROOT}={TAIR_ROOT}']
     return cmd, name
 
 
 def unit_of(image_dir):
     """The eval_looped unit an export directory belongs to (<unit>_export next to <unit>.summary.json):
     its checkpoint identity and settings, or None for a directory not written by eval_looped."""
     d = os.path.realpath(image_dir)
     if not d.endswith('_export') or not os.path.isfile(d[:-len('_export')] + '.summary.json'):
         return None
     with open(d[:-len('_export')] + '.summary.json') as f:
         s = json.load(f)
     m = s.get('manifest') or {}
     return {'tag': s.get('tag'), 'dataset': s.get('dataset'), 'seed': s.get('seed'), 'n_steps': s.get('n_steps'),
             'n_loops': s.get('n_loops'), 'color_fix': s.get('color_fix'),
-            'identity': [m['weights_sha256'], m['args_json_sha256']] if m else None}
+            'identity': [m['weights_sha256'], m['args_json_sha256']] if m else None,
+            'export_images': bool(m.get('export_images')), 'export_sha256': (s.get('export') or {}).get('sha256')}
 
 
-def run(spotter, dataset, image_dir, out_dir, gpu, lexicon=False):
+def linked_unit(image_dir, dataset, allow_unlinked=False):
+    """Checks an image directory before scoring and returns (unit or None, content hash).
+    Refused: an unfinished export (.partial); names differing from the coco json; a directory without
+    an eval_looped unit (unless allow_unlinked: external images, marked unlinked); a unit that did not
+    export images; content whose hash differs from the one recorded in the unit summary at export time."""
+    d = os.path.realpath(image_dir)
+    if d.endswith('.partial'):
+        raise SystemExit(f'{image_dir}: an unfinished export (.partial) is never scored')
     names = expected_files(dataset)
-    have = sorted(f for f in os.listdir(image_dir) if f.endswith('.png'))
+    have = sorted(f for f in os.listdir(d) if f.endswith('.png'))
     if have != names:
         raise SystemExit(f'{image_dir}: image names differ from {TAIR_DATASETS[dataset][2]} '
                          f'({len(set(names) - set(have))} missing, {len(set(have) - set(names))} extra)')
+    fp = image_dir_fingerprint(d, names)
+    unit = unit_of(d)
+    if unit is None:
+        if not allow_unlinked:
+            raise SystemExit(f'{image_dir}: no eval_looped unit next to it (<unit>_export + <unit>.summary.json); '
+                             f'pass --allow_unlinked_images to score external images (marked unlinked)')
+        return None, fp
+    if unit['dataset'] != dataset:
+        raise SystemExit(f'{image_dir} belongs to a {unit["dataset"]} unit, not {dataset}')
+    if not unit['export_images'] or not unit['export_sha256']:
+        raise SystemExit(f'{image_dir}: its unit did not record an image export (manifest.export_images / hash)')
+    if unit['export_sha256'] != fp:
+        raise SystemExit(f'{image_dir}: content hash differs from the one recorded at export time')
+    return unit, fp
+
+
+UNLINKED_BANNER = 'UNLINKED IMAGE DIRECTORY: no eval_looped unit, no checkpoint identity; numbers are not attributable'
+
+
+def run(spotter, dataset, image_dir, out_dir, gpu, lexicon=False, allow_unlinked=False):
+    unit, fp = linked_unit(image_dir, dataset, allow_unlinked)
+    names = expected_files(dataset)
     if os.path.exists(os.path.join(out_dir, 'result.json')):
         raise SystemExit(f'{out_dir}/result.json exists; use a new --out')
     work = os.path.join(out_dir, 'work')
     os.makedirs(work, exist_ok=False)  # a fresh private cwd per job (their scratch files live here)
     cmd, name = build_command(spotter, dataset, image_dir, out_dir, lexicon)
     env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), EVAL_SAVE_DETAILS='1',
                EVAL_DETAILS_DIR=os.path.join(out_dir, 'details'))
     t0 = time.time()
     with open(os.path.join(out_dir, 'run.log'), 'w') as log:
         rc = subprocess.call(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
     if rc != 0:
         raise SystemExit(f'{spotter} on {dataset} failed (rc={rc}); see {out_dir}/run.log')
     res = collect(out_dir, spotter, dataset, lexicon)
-    unit = unit_of(image_dir)
-    if unit is not None and unit['dataset'] != dataset:
-        raise SystemExit(f'{image_dir} belongs to a {unit["dataset"]} unit, not {dataset}')
-    res.update(images=os.path.realpath(image_dir), images_sha256=image_dir_fingerprint(image_dir, names), unit=unit,
-               registered_name=name, command=cmd, wall_seconds=time.time() - t0)
+    res.update(images=os.path.realpath(image_dir), images_sha256=fp, unit=unit, linked=unit is not None,
+               n_images=len(names), registered_name=name, command=cmd, wall_seconds=time.time() - t0)
     tmp = os.path.join(out_dir, 'result.json.tmp')
     with open(tmp, 'w') as f:
         json.dump(res, f, indent=1, allow_nan=False)
     os.replace(tmp, os.path.join(out_dir, 'result.json'))
     return res
 
 
 def main(argv=None):
     p = argparse.ArgumentParser(description='TAIR spotting evaluation of one restored-image directory')
     p.add_argument('--images', required=True)
     p.add_argument('--dataset', required=True, choices=sorted(TAIR_DATASETS))
     p.add_argument('--spotter', required=True, choices=sorted(SPOTTERS))
     p.add_argument('--out', required=True)
     p.add_argument('--gpu', required=True)
     p.add_argument('--lexicon', action='store_true', help='TESTR only: lexicon-constrained run')
+    p.add_argument('--allow_unlinked_images', action='store_true',
+                   help='score an image directory that is not an eval_looped export (result marked unlinked)')
     a = p.parse_args(argv)
-    res = run(a.spotter, a.dataset, a.images, a.out, a.gpu, a.lexicon)
+    res = run(a.spotter, a.dataset, a.images, a.out, a.gpu, a.lexicon, a.allow_unlinked_images)
+    if not res['linked']:
+        print(UNLINKED_BANNER)
+    if res['lexicon_invalid']:
+        print('LEXICON INVALID: e2e_full not reported')
     print(json.dumps({'protocol': res['protocol'],
                       'restricted': {m: v['restricted'] for m, v in res['modes'].items()}}, indent=1))
 
 
 if __name__ == '__main__':
     main()

codex
The patch is anchored at `6d6e49b`. One risk has already surfaced in the export-resume ordering, so I’m now checking whether it is an actual attribution path or merely a recoverable crash state, and I’m enumerating every consumer of the renamed instance fields before judging it.
exec
/bin/bash -lc 'git show 6d6e49b:looped_eval/ocr_analyze.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	"""Paired OCR comparisons between two runs on the same images and instances (e.g. 1 vs 4 passes).
     2	
     3	TAIR protocol (looped_eval.ocr_tair result.json files):
     4	  * E2E hmean difference B - A, recomputed from per-image counts restricted to this dataset's images,
     5	    with a cluster bootstrap over source images (looped_eval.analyze.source_of);
     6	  * per ground-truth instance transitions (right->right, wrong->right, right->wrong, wrong->same wrong,
     7	    wrong->different wrong; a missed instance is wrong with no prediction), overall and by height in
     8	    the LQ image, length, numeric/alphabetic/mixed and degradation level.
     9	Region recognition (looped_eval.ocr_regions rows): accuracy difference over scored instances with
    10	the same cluster bootstrap, and the same transition tables.
    11	
    12	  python -m looped_eval.ocr_analyze --a run1/result.json --b run4/result.json [--mode e2e_none] --out x.json
    13	Either kind of result.json (spotting or region recognition) is accepted; both runs must be the same
    14	kind. Outputs carry both sides' provenance and the direction A -> B (see check_pairing).
    15	"""
    16	import argparse
    17	import json
    18	import os
    19	
    20	import numpy as np
    21	
    22	from looped_eval.analyze import cluster_bootstrap, source_of
    23	from looped_eval.ocr_common import cluster_bootstrap_prf_diff, strata, transition_table
    24	from looped_eval.ocr_tair import expected_files
    25	from looped_eval.text_regions import instances_for
    26	
    27	STRATA = ('height_bin', 'length_bin', 'kind', 'level')
    28	
    29	
    30	def with_strata(rows, dataset):
    31	    """Adds strata fields from the annotations to TAIR instance rows; checks the GT strings agree."""
    32	    stems = sorted({r['stem'] for r in rows})
    33	    ann = dict(zip(stems, instances_for(dataset, stems)))
    34	    out = []
    35	    for r in rows:
    36	        t = ann[r['stem']][r['gt_idx']]
    37	        if t['text'] != r['gt_text']:
    38	            raise ValueError(f'{r["stem"]}#{r["gt_idx"]}: protocol GT {r["gt_text"]!r} != annotation {t["text"]!r}')
    39	        out.append({**r, **strata(t, dataset)})
    40	    return out
    41	
    42	
    43	def tables(rows_a, rows_b):
    44	    return {'all': transition_table(rows_a, rows_b)['all'],
    45	            **{by: transition_table(rows_a, rows_b, by) for by in STRATA}}
    46	
    47	
    48	PAIR_KEYS = ('dataset', 'seed', 'n_steps', 'color_fix')
    49	
    50	
    51	def provenance(res, path=None):
    52	    u = res.get('unit') or {}
    53	    return {'path': path, 'linked': bool(res.get('unit')), 'tag': u.get('tag'), 'identity': u.get('identity'),
    54	            'seed': u.get('seed'), 'n_steps': u.get('n_steps'), 'n_loops': u.get('n_loops'),
    55	            'color_fix': u.get('color_fix'), 'images_sha256': res.get('images_sha256'),
    56	            'scorer': res.get('spotter') or res.get('recogniser')}
    57	
    58	
    59	def check_pairing(res_a, res_b, same_checkpoint=True, allow_unverified_identity=False, allow_unlinked=False):
    60	    """Every available pairing field is checked first, in every case; overrides only relax what is
    61	    missing. Units must agree on dataset, seed, steps and colour fix; known checkpoint identities must
    62	    agree for a same-checkpoint comparison (even with the identity override), whose pass counts must
    63	    differ; a run compared with itself is an error. A run without an eval_looped unit needs
    64	    allow_unlinked; a unit without a checkpoint identity needs allow_unverified_identity.
    65	    Returns {'pairing_verified', 'identity_verified'}."""
    66	    if res_a is res_b:
    67	        raise ValueError('comparing a run with itself')
    68	    ua, ub = res_a.get('unit'), res_b.get('unit')
    69	    if res_a.get('images_sha256') and res_a.get('images_sha256') == res_b.get('images_sha256') and ua == ub:
    70	        raise ValueError('comparing a run with itself (same images and unit)')
    71	    if ua is None or ub is None:
    72	        if not allow_unlinked:
    73	            raise ValueError('a run has no eval_looped unit (no pairing metadata); pass allow_unlinked to compare it')
    74	        return {'pairing_verified': False, 'identity_verified': False}
    75	    for k in PAIR_KEYS:
    76	        if ua[k] != ub[k]:
    77	            raise ValueError(f'runs come from units with different {k}: {ua[k]} vs {ub[k]}')
    78	    ia, ib = ua.get('identity'), ub.get('identity')
    79	    if same_checkpoint:
    80	        if ia and ib and ia != ib:
    81	            raise ValueError('runs come from different checkpoints')
    82	        if ua.get('n_loops') == ub.get('n_loops'):
    83	            raise ValueError(f'same-checkpoint comparison needs distinct pass counts (both {ua["n_loops"]})')
    84	    verified = bool(ia and ib)
    85	    if not verified and not allow_unverified_identity:
    86	        raise ValueError('a run has no checkpoint identity; pass allow_unverified_identity to compare anyway')
    87	    return {'pairing_verified': True, 'identity_verified': verified}
    88	
    89	
    90	def _header(res_a, res_b, paths, checks):
    91	    return {'direction': 'A -> B (differences are B minus A)', 'a': provenance(res_a, paths[0]),
    92	            'b': provenance(res_b, paths[1]), **checks}
    93	
    94	
    95	def compare_tair(res_a, res_b, mode='e2e_none', n_boot=10000, seed=0, same_checkpoint=True,
    96	                 allow_unverified=False, allow_unlinked=False, paths=(None, None)):
    97	    for k in ('spotter', 'dataset'):
    98	        if res_a[k] != res_b[k]:
    99	            raise ValueError(f'runs differ in {k}: {res_a[k]} vs {res_b[k]}')
   100	    for r in (res_a, res_b):
   101	        if mode not in r['modes'] or (mode == 'e2e_full' and r.get('lexicon_invalid')):
   102	            raise ValueError(f'{mode} is not available in a run (lexicon invalid or not scored)')
   103	    checks = check_pairing(res_a, res_b, same_checkpoint, allow_unverified, allow_unlinked)
   104	    ma, mb = res_a['modes'][mode], res_b['modes'][mode]
   105	    pa = {r['stem']: r for r in ma['per_image']}
   106	    pb = {r['stem']: r for r in mb['per_image']}
   107	    images = {os.path.splitext(n)[0] for n in expected_files(res_a['dataset'])}  # this dataset's images only
   108	    keep = sorted(s for s in pa if s in pb and s in images)
   109	    if len(keep) != len(images):
   110	        raise ValueError(f'per-image counts cover {len(keep)} of {len(images)} images')
   111	    ca = [[pa[s]['e2e_correct'], pa[s]['det_care'], pa[s]['gt_care']] for s in keep]
   112	    cb = [[pb[s]['e2e_correct'], pb[s]['det_care'], pb[s]['gt_care']] for s in keep]
   113	    ds = res_a['dataset']
   114	    ra, rb = with_strata(ma['instances'], ds), with_strata(mb['instances'], ds)
   115	    return {**_header(res_a, res_b, paths, checks), 'spotter': res_a['spotter'], 'dataset': ds, 'mode': mode,
   116	            'e2e_hmean_diff': cluster_bootstrap_prf_diff(ca, cb, [source_of(s, ds) for s in keep], n_boot, seed),
   117	            'transitions': tables(ra, rb)}
   118	
   119	
   120	def compare_region_rows(rows_a, rows_b, dataset, n_boot=10000, seed=0):
   121	    ia = {(r['stem'], r['gt_idx']): r for r in rows_a if r['correct'] is not None}
   122	    ib = {(r['stem'], r['gt_idx']): r for r in rows_b if r['correct'] is not None}
   123	    if set(ia) != set(ib):
   124	        raise ValueError('scored instance sets differ')
   125	    keys = sorted(ia)
   126	    d = np.array([float(ib[k]['correct']) - float(ia[k]['correct']) for k in keys])
   127	    return {'accuracy_diff': cluster_bootstrap(d, [source_of(k[0], dataset) for k in keys], n_boot, seed),
   128	            'transitions': tables([ia[k] for k in keys], [ib[k] for k in keys])}
   129	
   130	
   131	def compare_regions(res_a, res_b, n_boot=10000, seed=0, same_checkpoint=True, allow_unverified=False,
   132	                    allow_unlinked=False, paths=(None, None)):
   133	    """Two region-recognition results (looped_eval.ocr_abcnet result.json)."""
   134	    for k in ('recogniser', 'dataset'):
   135	        if res_a[k] != res_b[k]:
   136	            raise ValueError(f'runs differ in {k}: {res_a[k]} vs {res_b[k]}')
   137	    checks = check_pairing(res_a, res_b, same_checkpoint, allow_unverified, allow_unlinked)
   138	    return {**_header(res_a, res_b, paths, checks), 'recogniser': res_a['recogniser'], 'dataset': res_a['dataset'],
   139	            **compare_region_rows(res_a['rows'], res_b['rows'], res_a['dataset'], n_boot, seed)}
   140	
   141	
   142	def main(argv=None):
   143	    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
   144	    p.add_argument('--a', required=True, help='result.json of run A (e.g. 1 pass)')
   145	    p.add_argument('--b', required=True, help='result.json of run B')
   146	    p.add_argument('--mode', default='e2e_none', choices=['e2e_none', 'e2e_full'])
   147	    p.add_argument('--n_boot', type=int, default=10000)
   148	    p.add_argument('--out', default=None)
   149	    p.add_argument('--control', action='store_true', help='B is a different (control) checkpoint')
   150	    p.add_argument('--allow_unverified_identity', action='store_true')
   151	    p.add_argument('--allow_unlinked', action='store_true', help='runs without eval_looped units (marked)')
   152	    a = p.parse_args(argv)
   153	    if os.path.realpath(a.a) == os.path.realpath(a.b):
   154	        raise SystemExit('comparing a result with itself')
   155	    with open(a.a) as f:
   156	        ra = json.load(f)
   157	    with open(a.b) as f:
   158	        rb = json.load(f)
   159	    kw = dict(same_checkpoint=not a.control, allow_unverified=a.allow_unverified_identity,
   160	              allow_unlinked=a.allow_unlinked, paths=(os.path.realpath(a.a), os.path.realpath(a.b)))
   161	    if 'spotter' in ra:
   162	        res = compare_tair(ra, rb, a.mode, a.n_boot, **kw)
   163	        head = res['e2e_hmean_diff']
   164	    else:
   165	        res = compare_regions(ra, rb, a.n_boot, **kw)
   166	        head = res['accuracy_diff']
   167	    if not res['pairing_verified']:
   168	        print('UNLINKED RUN(S): pairing and checkpoint identity not verified')
   169	    elif not res['identity_verified']:
   170	        print('CHECKPOINT IDENTITY NOT VERIFIED')
   171	    print(json.dumps({k: res[k] for k in ('direction', 'a', 'b')}, indent=1))
   172	    print(json.dumps(head, indent=1))
   173	    print(json.dumps(res['transitions']['all'], indent=1))
   174	    if a.out:
   175	        with open(a.out, 'w') as f:
   176	            json.dump(res, f, indent=1, allow_nan=False)
   177	    return res
   178	
   179	
   180	if __name__ == '__main__':
   181	    main()

exec
/bin/bash -lc 'git show 6d6e49b:looped_eval/ocr_common.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	"""Recogniser-independent OCR analysis: string normalisation, CER, instance strata, transitions.
     2	
     3	Instances are the annotated ground-truth text instances (looped_eval.text_regions); instance i of
     4	an image is gt_idx i in the TAIR protocol's ground-truth zip (same order and polygons, verified for
     5	SA-Text and both Real-Text zips), so outcomes from both analyses refer to the same instance.
     6	
     7	Normalisation (word accuracy and CER): Unicode NFKC, upper-case, surrounding whitespace removed,
     8	then leading and trailing characters from the TAIR protocol's special set !?.:,*"()·[]/' removed
     9	(repeatedly) from both strings; inner punctuation and spaces are kept. A ground truth with a
    10	character outside printable ASCII is "out of charset" (the recognisers and the TAIR protocol emit
    11	ASCII only); such instances are recorded but excluded from accuracy and CER by default.
    12	
    13	CER is a corpus rate: sum of edit distances / sum of reference lengths (normalised strings). The
    14	per-instance ratio edit / max(1, reference length) is kept as `instance_ned`; its mean is reported
    15	as `mean_instance_ned`, never as CER.
    16	
    17	Polygons: every annotation is a 16-point polygon (8 top points in reading direction, then 8 bottom
    18	points in reverse); anything else is an error (check_polygon).
    19	"""
    20	import unicodedata
    21	
    22	import numpy as np
    23	
    24	SPECIAL = '!?.:,*"()·[]/\''
    25	HEIGHT_BINS = [0, 4, 8, 16, float('inf')]    # text height in the LQ image, pixels
    26	LENGTH_BINS = [1, 2, 4, 7, float('inf')]     # characters: 1 | 2-3 | 4-6 | 7+
    27	LEVEL_OF = {'satext_lv1': 'lv1', 'satext_lv2': 'lv2', 'satext_lv3': 'lv3', 'realtext': 'realtext'}
    28	
    29	
    30	def normalize(s):
    31	    s = unicodedata.normalize('NFKC', s or '').upper().strip()
    32	    while s and s[0] in SPECIAL:
    33	        s = s[1:]
    34	    while s and s[-1] in SPECIAL:
    35	        s = s[:-1]
    36	    return s.strip()
    37	
    38	
    39	def in_charset(s):
    40	    return all(32 <= ord(c) < 127 for c in s)
    41	
    42	
    43	def levenshtein(a, b):
    44	    prev = list(range(len(b) + 1))
    45	    for i, ca in enumerate(a, 1):
    46	        cur = [i]
    47	        for j, cb in enumerate(b, 1):
    48	            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
    49	        prev = cur
    50	    return prev[-1]
    51	
    52	
    53	def edits(gt, pred):
    54	    """(edit distance, reference length) of the normalised strings; a missing prediction is ''."""
    55	    g, p = normalize(gt), normalize(pred)
    56	    return levenshtein(g, p), len(g)
    57	
    58	
    59	def corpus_cer(pairs):
    60	    """Corpus character error rate from (edits, reference length) pairs: sum(edits) / sum(lengths)."""
    61	    e = sum(x for x, _ in pairs)
    62	    n = sum(y for _, y in pairs)
    63	    return e / n if n else None
    64	
    65	
    66	def check_polygon(polygon):
    67	    """A 16-point polygon of finite coordinates with non-zero area, as float64 (16, 2)."""
    68	    p = np.asarray(polygon, dtype=np.float64)
    69	    if p.shape != (16, 2) or not np.isfinite(p).all():
    70	        raise ValueError(f'expected 16 finite (x, y) points, got shape {p.shape}')
    71	    x, y = p[:, 0], p[:, 1]
    72	    if abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)) == 0:
    73	        raise ValueError('polygon has zero area')
    74	    return p
    75	
    76	
    77	def polygon_distance(points, polygon):
    78	    """Symmetric max nearest-point distance between two point sets (e.g. protocol GT points, which are
    79	    rounded to integers, and an annotation polygon)."""
    80	    a = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    81	    b = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    82	    d = np.linalg.norm(a[:, None] - b[None], axis=2)
    83	    return float(max(d.min(1).max(), d.min(0).max()))
    84	
    85	
    86	def word_correct(gt, pred):
    87	    return pred is not None and normalize(gt) == normalize(pred)
    88	
    89	
    90	GT_POINT_TOL = 1.0  # px: the protocol's GT zip rounds polygon points to integers (max 0.7 px measured)
    91	
    92	
    93	def validate_instances(rows, dataset, stems, points_key, tol):
    94	    """Per-instance rows must be exactly the annotated instances of `stems`: no duplicates, none missing
    95	    or extra, and each row's ground-truth string and polygon (rows[points_key], within `tol` px) must
    96	    match annotation instance gt_idx of its image (strings alone repeat within 84 SA-Text images)."""
    97	    from looped_eval.text_regions import instances_for
    98	    stems = sorted(stems)
    99	    ann = dict(zip(stems, instances_for(dataset, stems)))
   100	    keys = [(r['stem'], r['gt_idx']) for r in rows]
   101	    if len(set(keys)) != len(keys):
   102	        raise ValueError(f'duplicate instances: {sorted(k for k in set(keys) if keys.count(k) > 1)[:3]}')
   103	    expected = {(st, i) for st in stems for i in range(len(ann[st]))}
   104	    missing, extra = sorted(expected - set(keys)), sorted(set(keys) - expected)
   105	    if missing or extra:
   106	        raise ValueError(f'instance set differs from the annotations: missing {missing[:3]}, extra {extra[:3]}')
   107	    for r in rows:
   108	        t = ann[r['stem']][r['gt_idx']]
   109	        if t['text'] != r['gt_text']:
   110	            raise ValueError(f'{r["stem"]}#{r["gt_idx"]}: GT text {r["gt_text"]!r} != annotation {t["text"]!r}')
   111	        d = polygon_distance(r[points_key], t['polygon'])
   112	        if d > tol:
   113	            raise ValueError(f'{r["stem"]}#{r["gt_idx"]}: GT polygon is {d:.2f} px from annotation instance {r["gt_idx"]}')
   114	
   115	
   116	def text_height(polygon):
   117	    """Height along the text of a 16-point polygon (8 top points, then 8 bottom points in reverse):
   118	    mean distance between top point i and bottom point 15 - i."""
   119	    p = check_polygon(polygon)
   120	    return float(np.linalg.norm(p[:8] - p[::-1][:8], axis=1).mean())
   121	
   122	
   123	def _bin(v, edges, fmt):
   124	    for lo, hi in zip(edges[:-1], edges[1:]):
   125	        if lo <= v < hi:
   126	            return fmt(lo, hi)
   127	    raise ValueError(v)
   128	
   129	
   130	def strata(instance, dataset, scale=4):
   131	    """Stratification fields of one annotated instance."""
   132	    s = normalize(instance['text']).replace(' ', '')
   133	    h_lq = text_height(instance['polygon']) / scale
   134	    n = len(s)
   135	    return {
   136	        'height_lq': h_lq,
   137	        'height_bin': _bin(h_lq, HEIGHT_BINS, lambda lo, hi: f'{lo:g}-{hi:g}px' if hi != float('inf') else f'>={lo:g}px'),
   138	        'length': n,
   139	        'length_bin': _bin(max(n, 1), LENGTH_BINS,
   140	                           lambda lo, hi: f'{lo}' if hi - lo == 1 else (f'{lo}-{hi - 1}' if hi != float('inf') else f'{lo}+')),
   141	        'kind': 'numeric' if s.isdigit() else ('alphabetic' if s.isalpha() else 'mixed'),
   142	        'level': LEVEL_OF.get(dataset, dataset),
   143	        'in_charset': in_charset(instance['text']),
   144	    }
   145	
   146	
   147	def transition(a, b):
   148	    """Per-instance outcome change between two runs. a, b: {'correct': bool, 'pred': str or None}."""
   149	    if a['correct'] and b['correct']:
   150	        return 'right->right'
   151	    if b['correct']:
   152	        return 'wrong->right'
   153	    if a['correct']:
   154	        return 'right->wrong'
   155	    same = normalize(a['pred']) == normalize(b['pred']) if (a['pred'] is not None and b['pred'] is not None) \
   156	        else a['pred'] is None and b['pred'] is None
   157	    return 'wrong->same wrong' if same else 'wrong->different wrong'
   158	
   159	
   160	TRANSITIONS = ['right->right', 'wrong->right', 'right->wrong', 'wrong->same wrong', 'wrong->different wrong']
   161	
   162	
   163	def transition_table(rows_a, rows_b, by=None):
   164	    """Counts of transitions between two runs over the same instances, keyed (stem, gt_idx); optionally
   165	    split by a strata field. Rows need 'stem', 'gt_idx', 'correct', 'pred' and (for by) that field."""
   166	    ia = {(r['stem'], r['gt_idx']): r for r in rows_a}
   167	    ib = {(r['stem'], r['gt_idx']): r for r in rows_b}
   168	    if set(ia) != set(ib):
   169	        raise ValueError(f'instance sets differ: {len(set(ia) ^ set(ib))} not in both runs')
   170	    out = {}
   171	    for k in sorted(ia):
   172	        g = ia[k].get(by, 'all') if by else 'all'
   173	        t = out.setdefault(g, dict.fromkeys(TRANSITIONS, 0))
   174	        t[transition(ia[k], ib[k])] += 1
   175	    return out
   176	
   177	
   178	def prf(correct, n_det, n_gt):
   179	    p = correct / n_det if n_det else 0.0
   180	    r = correct / n_gt if n_gt else 0.0
   181	    return p, r, (2 * p * r / (p + r) if p + r else 0.0)
   182	
   183	
   184	def cluster_bootstrap_prf_diff(counts_a, counts_b, clusters, n_boot=10000, seed=0, alpha=0.05):
   185	    """Paired F (hmean) difference B - A recomputed from per-image counts of resampled source clusters.
   186	    counts_*: (N, 3) arrays of [correct, n_det, n_gt] per image in the same image order."""
   187	    ca, cb = np.asarray(counts_a, float), np.asarray(counts_b, float)
   188	    labels, inv = np.unique(np.asarray(clusters), return_inverse=True)
   189	    K = len(labels)
   190	    sa = np.stack([np.bincount(inv, weights=ca[:, j], minlength=K) for j in range(3)], 1)
   191	    sb = np.stack([np.bincount(inv, weights=cb[:, j], minlength=K) for j in range(3)], 1)
   192	    f = lambda s: prf(*s)[2]  # noqa: E731
   193	    point = f(sb.sum(0)) - f(sa.sum(0))
   194	    rng = np.random.default_rng(seed)
   195	    est = np.empty(n_boot)
   196	    for b in range(n_boot):
   197	        w = np.bincount(rng.integers(0, K, K), minlength=K).astype(float)
   198	        est[b] = f(w @ sb) - f(w @ sa)
   199	    lo, hi = np.percentile(est, [100 * alpha / 2, 100 * (1 - alpha / 2)])
   200	    return {'diff': float(point), 'lo': float(lo), 'hi': float(hi), 'n_images': int(len(ca)), 'n_clusters': int(K)}

exec
/bin/bash -lc 'git show 6d6e49b:looped_eval/ocr_regions.py | nl -ba && git show 6d6e49b:looped_eval/ocr_abcnet.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	"""Recognition restricted to ground-truth text regions (recogniser-independent part).
     2	
     3	Each annotated instance is cut out of the restored image and rectified, then passed to a recogniser;
     4	the outcome per instance does not depend on detection. Polygons have 16 points: 8 along the top edge
     5	(reading direction), then 8 along the bottom edge in reverse (verified on all 2206 SA-Text and 1857
     6	Real-Text instances). Rectification maps each of the 7 quadrilaterals (top i, top i+1, bottom i+1,
     7	bottom i) to a strip of height `out_h` and width proportional to its mean edge length, with a
     8	perspective warp per strip, and concatenates the strips: curved text becomes a straight line.
     9	
    10	A recogniser is any callable: list of HxWx3 uint8 crops -> list of (text, confidence).
    11	"""
    12	import cv2
    13	import numpy as np
    14	
    15	from looped_eval.ocr_common import check_polygon, corpus_cer, edits, normalize, strata, word_correct
    16	from looped_eval.text_regions import instances_for
    17	
    18	
    19	def rectify(img, polygon, out_h=32, max_w=1024):
    20	    """Rectified crop (out_h, W, 3) uint8 of a 16-point text polygon (anything else is an error)."""
    21	    p = check_polygon(polygon).astype(np.float32)
    22	    top, bottom = p[:8], p[8:][::-1]
    23	    strips = []
    24	    for i in range(len(top) - 1):
    25	        q = np.stack([top[i], top[i + 1], bottom[i + 1], bottom[i]]).astype(np.float32)
    26	        seg_len = 0.5 * (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]))
    27	        seg_h = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
    28	        w = max(1, int(round(seg_len * out_h / max(seg_h, 1e-3))))
    29	        dst = np.float32([[0, 0], [w, 0], [w, out_h], [0, out_h]])
    30	        M = cv2.getPerspectiveTransform(q, dst)
    31	        strips.append(cv2.warpPerspective(img, M, (w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
    32	    out = np.concatenate(strips, axis=1)
    33	    if out.shape[1] > max_w:
    34	        out = cv2.resize(out, (max_w, out_h), interpolation=cv2.INTER_AREA)
    35	    return out
    36	
    37	
    38	def region_ocr(images, dataset, recognise, batch=64, include_out_of_charset=False):
    39	    """Per-instance rows for restored images {stem: HxWx3 uint8} of an annotated dataset."""
    40	    stems = sorted(images)
    41	    inst = instances_for(dataset, stems)
    42	    if inst is None:
    43	        raise ValueError(f'{dataset} has no text annotations')
    44	    jobs = []
    45	    for stem, instances in zip(stems, inst):
    46	        for i, t in enumerate(instances):
    47	            jobs.append((stem, i, t))
    48	    preds = []
    49	    for b0 in range(0, len(jobs), batch):
    50	        crops = [rectify(images[s], t['polygon']) for s, _, t in jobs[b0:b0 + batch]]
    51	        out = recognise(crops)
    52	        assert len(out) == len(crops), 'recogniser returned a different number of results'
    53	        preds.extend(out)
    54	    return [score_row(stem, i, t, text, conf, dataset, include_out_of_charset)
    55	            for (stem, i, t), (text, conf) in zip(jobs, preds)]
    56	
    57	
    58	def score_row(stem, gt_idx, instance, pred, conf, dataset, include_out_of_charset=False):
    59	    """One per-instance row (the format ocr_analyze consumes) from a ground-truth instance and a prediction."""
    60	    st = strata(instance, dataset)
    61	    scored = st['in_charset'] or include_out_of_charset
    62	    e, n = edits(instance['text'], pred)
    63	    return {'stem': stem, 'gt_idx': gt_idx, 'gt_text': instance['text'], 'gt_norm': normalize(instance['text']),
    64	            'pred': pred, 'pred_norm': normalize(pred), 'confidence': float(conf),
    65	            'correct': bool(word_correct(instance['text'], pred)) if scored else None,
    66	            'edits': e if scored else None, 'ref_len': n if scored else None,
    67	            'instance_ned': e / max(1, n) if scored else None, **st}
    68	
    69	
    70	def summarize(rows):
    71	    scored = [r for r in rows if r['correct'] is not None]
    72	    return {'n_instances': len(rows), 'n_scored': len(scored),
    73	            'n_out_of_charset': sum(1 for r in rows if not r['in_charset']),
    74	            'word_accuracy': float(np.mean([r['correct'] for r in scored])) if scored else None,
    75	            'cer': corpus_cer([(r['edits'], r['ref_len']) for r in scored]) if scored else None,
    76	            'mean_instance_ned': float(np.mean([r['instance_ned'] for r in scored])) if scored else None,
    77	            'normalisation': 'NFKC, upper-case, strip surrounding whitespace and the TAIR special characters '
    78	                             '!?.:,*"()·[]/\' at both ends; inner punctuation kept; non-ASCII ground truth excluded'}
     1	"""Recognition inside ground-truth regions with ABCNet v2's own recogniser (runner, parsing, agreement).
     2	
     3	Runs looped_eval/tair/abcnet_regions.py in the abcnet_tair env, with the same conventions as the
     4	spotting runner (looped_eval.ocr_tair): isolated start, private working directory under --out, path
     5	translation while /mnt/dataset1/hyunbin/TAIR_eval is missing, image names checked against the coco
     6	json, and the eval_looped unit (checkpoint identity, seed, pass count) recorded from the export dir.
     7	
     8	  python -m looped_eval.ocr_abcnet --images <unit>_export --dataset satext_lv1 --gpu 6 --out <unit>_abcnet_regions
     9	
    10	result.json: rows (one per ground-truth instance, the ocr_regions row format: stem, gt_idx, gt_text,
    11	pred, confidence, correct, cer, strata ... plus bezier fit info), summary (word accuracy, CER),
    12	unit, images_sha256. Compare two runs with looped_eval.ocr_analyze.compare_region_rows.
    13	
    14	Integration check for the first GPU session (agreement): on the instances that ABCNet v2's spotting
    15	run matched to a ground-truth instance (IoU > 0.5), compare the region recogniser's string with the
    16	string the spotter recognised from its own proposal. Pre-registered failure criteria (either fails
    17	the integration): (A) case-insensitive exact agreement < 0.80 over all matched instances; (B) among
    18	instances the spotting protocol read correctly, the region recogniser reads < 0.90 correctly.
    19	"""
    20	import argparse
    21	import json
    22	import os
    23	import subprocess
    24	import time
    25	
    26	from looped_eval.ocr_common import normalize, validate_instances
    27	from looped_eval.ocr_regions import score_row, summarize
    28	from looped_eval.ocr_tair import (CONDA, OLD_ROOT, SPOTTERS, TAIR_DATASETS, TAIR_ROOT, UNLINKED_BANNER,
    29	                                  expected_files, linked_unit)
    30	from looped_eval.text_regions import ANNOTATIONS, instances_for
    31	
    32	SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tair', 'abcnet_regions.py')
    33	AGREE_MIN, PROTOCOL_CORRECT_MIN = 0.80, 0.90
    34	REGION_POLYGON_TOL = 1e-6  # the recogniser echoes the annotation polygon it used
    35	
    36	
    37	def build_command(dataset, image_dir, out_dir, device='cuda', limit=None):
    38	    import hashlib
    39	    s, (prefix, _, coco) = SPOTTERS['abcnet'], TAIR_DATASETS[dataset]
    40	    name = f'{prefix}__lvosr_regions_{hashlib.sha1(os.path.realpath(image_dir).encode()).hexdigest()[:12]}'
    41	    cmd = [f'{CONDA}/abcnet_tair/bin/python', '-I', SCRIPT, '--repo', s['repo'],
    42	           '--config', os.path.join(s['repo'], s['config']), '--weights', os.path.join(s['repo'], s['weights']),
    43	           '--name', name, '--coco_json', coco, '--image_root', os.path.realpath(image_dir),
    44	           '--annotations', ANNOTATIONS[dataset], '--output_dir', os.path.join(out_dir, 'd2'),
    45	           '--out', os.path.join(out_dir, 'regions.jsonl'), '--device', device]
    46	    if limit:
    47	        cmd += ['--limit', str(limit)]
    48	    if not os.path.isdir(OLD_ROOT):
    49	        cmd += ['--remap', f'{OLD_ROOT}={TAIR_ROOT}']
    50	    return cmd
    51	
    52	
    53	def collect(regions_jsonl, dataset):
    54	    """Raw recogniser lines -> scored rows (checked against our annotations) and a summary."""
    55	    with open(regions_jsonl, encoding='utf-8') as f:
    56	        raw = [json.loads(line) for line in f]
    57	    stems = sorted({r['stem'] for r in raw})
    58	    # exactly the annotated instances of these images, once each, with the annotation's string and polygon
    59	    validate_instances(raw, dataset, stems, 'polygon', REGION_POLYGON_TOL)
    60	    ann = dict(zip(stems, instances_for(dataset, stems)))
    61	    rows = []
    62	    for r in raw:
    63	        row = score_row(r['stem'], r['gt_idx'], ann[r['stem']][r['gt_idx']], r['pred'], r['confidence'], dataset)
    64	        row.update(fit_rms=r['fit_rms'], vertical=r['vertical'], reversed=r['reversed'])
    65	        rows.append(row)
    66	    return rows, summarize(rows)
    67	
    68	
    69	def agreement(region_result, tair_result, mode='e2e_none'):
    70	    """Region recogniser vs the ABCNet v2 spotting run on the same images, on the instances the spotter
    71	    matched."""
    72	    if tair_result['spotter'] != 'abcnet':
    73	        raise ValueError('agreement is defined against an ABCNet v2 spotting run')
    74	    for k in ('dataset', 'images_sha256'):
    75	        if region_result[k] != tair_result[k]:
    76	            raise ValueError(f'region and spotting runs differ in {k}')
    77	    reg = {(r['stem'], r['gt_idx']): r for r in region_result['rows']}
    78	    matched = [i for i in tair_result['modes'][mode]['instances'] if i['outcome'] != 'missed']
    79	    pairs = [(i, reg[(i['stem'], i['gt_idx'])]) for i in matched if (i['stem'], i['gt_idx']) in reg]
    80	    if not pairs:
    81	        raise ValueError('no matched instance in common')
    82	    same = [normalize(i['pred']) == normalize(r['pred']) for i, r in pairs]
    83	    prot_ok = [r for i, r in pairs if i['correct']]
    84	    a = sum(same) / len(same)
    85	    b = (sum(1 for r in prot_ok if r['correct']) / len(prot_ok)) if prot_ok else None
    86	    return {'n_matched': len(pairs), 'agreement': a, 'n_protocol_correct': len(prot_ok),
    87	            'region_correct_given_protocol_correct': b,
    88	            'criteria': {'agreement_min': AGREE_MIN, 'region_correct_given_protocol_correct_min': PROTOCOL_CORRECT_MIN},
    89	            'passed': a >= AGREE_MIN and (b is None or b >= PROTOCOL_CORRECT_MIN)}
    90	
    91	
    92	def run(dataset, image_dir, out_dir, gpu, device='cuda', limit=None, allow_unlinked=False):
    93	    unit, fp = linked_unit(image_dir, dataset, allow_unlinked)
    94	    names = expected_files(dataset)
    95	    if os.path.exists(os.path.join(out_dir, 'result.json')):
    96	        raise SystemExit(f'{out_dir}/result.json exists; use a new --out')
    97	    work = os.path.join(out_dir, 'work')
    98	    os.makedirs(work, exist_ok=False)
    99	    cmd = build_command(dataset, image_dir, out_dir, device, limit)
   100	    env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if device == 'cpu' else str(gpu))
   101	    t0 = time.time()
   102	    with open(os.path.join(out_dir, 'run.log'), 'w') as log:
   103	        rc = subprocess.call(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
   104	    if rc != 0:
   105	        raise SystemExit(f'ABCNet v2 region recognition on {dataset} failed (rc={rc}); see {out_dir}/run.log')
   106	    rows, summary = collect(os.path.join(out_dir, 'regions.jsonl'), dataset)
   107	    res = {'recogniser': 'abcnet_v2_gt_regions', 'dataset': dataset, 'limit': limit, 'summary': summary,
   108	           'rows': rows, 'unit': unit, 'linked': unit is not None, 'n_images': len(names),
   109	           'images': os.path.realpath(image_dir), 'images_sha256': fp, 'command': cmd,
   110	           'wall_seconds': time.time() - t0}
   111	    tmp = os.path.join(out_dir, 'result.json.tmp')
   112	    with open(tmp, 'w') as f:
   113	        json.dump(res, f, indent=1, allow_nan=False, ensure_ascii=False)
   114	    os.replace(tmp, os.path.join(out_dir, 'result.json'))
   115	    return res
   116	
   117	
   118	def main(argv=None):
   119	    p = argparse.ArgumentParser(description='ABCNet v2 recognition inside ground-truth regions')
   120	    p.add_argument('--images', required=True)
   121	    p.add_argument('--dataset', required=True, choices=sorted(TAIR_DATASETS))
   122	    p.add_argument('--out', required=True)
   123	    p.add_argument('--gpu', required=True)
   124	    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
   125	    p.add_argument('--limit', type=int, default=None)
   126	    p.add_argument('--agreement_with', default=None, help='result.json of an ABCNet v2 spotting run on the same images')
   127	    p.add_argument('--allow_unlinked_images', action='store_true',
   128	                   help='score an image directory that is not an eval_looped export (result marked unlinked)')
   129	    a = p.parse_args(argv)
   130	    res = run(a.dataset, a.images, a.out, a.gpu, a.device, a.limit, a.allow_unlinked_images)
   131	    if not res['linked']:
   132	        print(UNLINKED_BANNER)
   133	    print(json.dumps(res['summary'], indent=1))
   134	    if a.agreement_with:
   135	        with open(a.agreement_with) as f:
   136	            ag = agreement(res, json.load(f))
   137	        print(json.dumps(ag, indent=1))
   138	        with open(os.path.join(a.out, 'agreement.json'), 'w') as f:
   139	            json.dump(ag, f, indent=1)
   140	
   141	
   142	if __name__ == '__main__':
   143	    main()

exec
/bin/bash -lc "git grep -n -E \"\\b(cer|instance_ned|mean_instance_ned|ned_similarity|\\['ned'\\]|\\['cer'\\])\\b\" 6d6e49b -- ':"'!project/reviews/*'"' ':"'!tests/fixtures/tair/*'"'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 16ms:
6d6e49b:looped_eval/ocr_abcnet.py:11:pred, confidence, correct, cer, strata ... plus bezier fit info), summary (word accuracy, CER),
6d6e49b:looped_eval/ocr_common.py:14:per-instance ratio edit / max(1, reference length) is kept as `instance_ned`; its mean is reported
6d6e49b:looped_eval/ocr_common.py:15:as `mean_instance_ned`, never as CER.
6d6e49b:looped_eval/ocr_regions.py:67:            'instance_ned': e / max(1, n) if scored else None, **st}
6d6e49b:looped_eval/ocr_regions.py:75:            'cer': corpus_cer([(r['edits'], r['ref_len']) for r in scored]) if scored else None,
6d6e49b:looped_eval/ocr_regions.py:76:            'mean_instance_ned': float(np.mean([r['instance_ned'] for r in scored])) if scored else None,
6d6e49b:looped_eval/ocr_tair.py:100:    """Per ground-truth instance outcomes from the per-sample details JSONs. `ned_similarity` is the
6d6e49b:looped_eval/ocr_tair.py:110:                        'pred': m['det_text'], 'ned_similarity': m['ned'], 'iou': m['iou']})
6d6e49b:looped_eval/ocr_tair.py:113:                        'outcome': 'missed', 'correct': False, 'pred': None, 'ned_similarity': None, 'iou': None})
6d6e49b:tests/test_eval_ocr.py:139:    assert s['cer'] == pytest.approx(1 / 3) and s['mean_instance_ned'] == pytest.approx(0.25)
6d6e49b:tests/test_eval_ocr.py:285:    assert rows[2]['instance_ned'] == 1.0 and rows[1]['in_charset'] is False and rows[1]['edits'] is None

exec
/bin/bash -lc 'git show 6d6e49b:looped_eval/ocr_tair.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	"""TAIR text-spotting protocol (TESTR, ABCNet v2) on one directory of restored images, and parsing.
     2	
     3	Runner: `looped_eval/tair/launch.py` is started with the spotter's conda-env python (`-I`) from a
     4	private working directory under the job's output directory, with EVAL_SAVE_DETAILS=1 and
     5	EVAL_DETAILS_DIR=<out>/details. Nothing under /mnt/nvme1n1/hyunbin/TAIR_eval is written. See the
     6	launcher's docstring for how registration, scratch files and the path remap work.
     7	
     8	  python -m looped_eval.ocr_tair --images <unit>_export --dataset satext_lv1 --spotter testr \
     9	      --gpu 6 --out <unit>_tair_testr [--lexicon]
    10	
    11	Outputs in --out: run.log, work/ (their scratch, deleted by their code), details/, result.json:
    12	  protocol: the evaluator's own numbers (copypaste blocks): det, e2e_none, e2e_full (when run).
    13	  restricted: the same recomputed from per-image counts over the images of this dataset only.
    14	    They differ only for TESTR on real_benchmark: its July GT zip has 932 samples, 85 of which are
    15	    not among the 847 images, and the protocol counts their 160 instances as missed.
    16	  per_image: [{stem, gt_care, det_care, e2e_correct, det_correct}] (from details/summary.csv)
    17	  instances: [{stem, gt_idx, gt_text, outcome: correct|wrong_text|missed, correct, pred, ned, iou}]
    18	"""
    19	import argparse
    20	import csv
    21	import glob
    22	import hashlib
    23	import json
    24	import os
    25	import re
    26	import subprocess
    27	import time
    28	
    29	from looped_eval.ocr_common import GT_POINT_TOL, prf, validate_instances
    30	
    31	TAIR_ROOT = '/mnt/nvme1n1/hyunbin/TAIR_eval'
    32	OLD_ROOT = '/mnt/dataset1/hyunbin/TAIR_eval'  # hardcoded in their code and develop installs
    33	CONDA = '/home/cvlab20/anaconda3/envs'
    34	LAUNCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tair', 'launch.py')
    35	
    36	SPOTTERS = {
    37	    'testr': dict(python=f'{CONDA}/TESTR_tair/bin/python', repo=f'{TAIR_ROOT}/TESTR',
    38	                  config='configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml',
    39	                  weights='totaltext_testr_R_50_polygon.pth', gt={'samtext': 'samtext', 'real_benchmark': 'real_benchmark_jul'}),
    40	    'abcnet': dict(python=f'{CONDA}/abcnet_tair/bin/python', repo=f'{TAIR_ROOT}/ABCNetv2',
    41	                   config='configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml',
    42	                   weights='model_v2_totaltext.pth', gt={'samtext': 'samtext', 'real_benchmark': 'real_benchmark_oct'}),
    43	}
    44	# our dataset -> (TAIR name prefix, ground-truth family, coco json listing the images)
    45	TAIR_DATASETS = {
    46	    'satext_lv1': ('samtext_lv1', 'samtext', f'{TAIR_ROOT}/gt_data/samtext/dataset_coco_png.json'),
    47	    'satext_lv2': ('samtext_lv2', 'samtext', f'{TAIR_ROOT}/gt_data/samtext/dataset_coco_png.json'),
    48	    'satext_lv3': ('samtext_lv3', 'samtext', f'{TAIR_ROOT}/gt_data/samtext/dataset_coco_png.json'),
    49	    'realtext': ('real_benchmark', 'real_benchmark', f'{TAIR_ROOT}/gt_data/real_benchmark_jul/dataset_coco_png.json'),
    50	}
    51	
    52	
    53	def expected_files(dataset):
    54	    """Sorted image file names the coco json (and so the protocol's data loader) expects."""
    55	    with open(TAIR_DATASETS[dataset][2]) as f:
    56	        return sorted(im['file_name'] for im in json.load(f)['images'])
    57	
    58	
    59	# ----------------------------------------------------------------------------- parsing
    60	
    61	_TASK = re.compile(r'copypaste: Task: (\S+)')
    62	_VALS = re.compile(r'copypaste: ([0-9.]+),([0-9.]+),([0-9.]+)\s*$')
    63	
    64	
    65	def parse_copypaste(log_text):
    66	    """{task: {'precision','recall','hmean'}} from detectron2's copypaste blocks (last occurrence wins)."""
    67	    out, task = {}, None
    68	    for line in log_text.splitlines():
    69	        m = _TASK.search(line)
    70	        if m:
    71	            task = m.group(1)
    72	            continue
    73	        m = _VALS.search(line)
    74	        if m and task:
    75	            out[task] = dict(zip(('precision', 'recall', 'hmean'), map(float, m.groups())))
    76	            task = None
    77	    return out
    78	
    79	
    80	def protocol_numbers(tasks, spotter, lexicon):
    81	    """Map the evaluator's task names to det / e2e_none / e2e_full."""
    82	    res = {'det': tasks.get('DETECTION_ONLY_RESULTS')}
    83	    if spotter == 'testr':  # one E2E task per run; lexicon chosen by TEST.USE_LEXICON
    84	        res['e2e_full' if lexicon else 'e2e_none'] = tasks.get('E2E_RESULTS')
    85	    else:  # ABCNet v2 scores both in one run
    86	        res['e2e_none'] = tasks.get('None-E2E_RESULTS')
    87	        res['e2e_full'] = tasks.get('Generic-E2E_RESULTS')
    88	    return {k: v for k, v in res.items() if v is not None}
    89	
    90	
    91	def read_summary_csv(path):
    92	    with open(path, newline='', encoding='utf-8') as f:
    93	        rows = list(csv.DictReader(f))
    94	    assert rows and 'num_gt_care' in rows[0], f'{path}: no header or wrong format'
    95	    return [{'stem': r['sample'], 'gt_care': int(r['num_gt_care']), 'det_care': int(r['num_det_care']),
    96	             'e2e_correct': int(float(r['detCorrect'])), 'det_correct': int(float(r['detOnlyCorrect']))} for r in rows]
    97	
    98	
    99	def read_instances(details_dir):
   100	    """Per ground-truth instance outcomes from the per-sample details JSONs. `ned_similarity` is the
   101	    protocol's 1 - edit / max(len) for matched instances (a similarity, not an error rate)."""
   102	    out = []
   103	    for path in sorted(glob.glob(os.path.join(details_dir, '*.json'))):
   104	        with open(path, encoding='utf-8') as f:
   105	            d = json.load(f)
   106	        stem = os.path.splitext(os.path.basename(d['sample_id']))[0]
   107	        for m in d['matches']:
   108	            out.append({'stem': stem, 'gt_idx': m['gt_idx'], 'gt_text': m['gt_text'], 'gt_points': m['gt_points'],
   109	                        'outcome': 'correct' if m['text_exact'] else 'wrong_text', 'correct': bool(m['text_exact']),
   110	                        'pred': m['det_text'], 'ned_similarity': m['ned'], 'iou': m['iou']})
   111	        for u in d['unmatched_gt']:
   112	            out.append({'stem': stem, 'gt_idx': u['gt_idx'], 'gt_text': u['gt_text'], 'gt_points': u['gt_points'],
   113	                        'outcome': 'missed', 'correct': False, 'pred': None, 'ned_similarity': None, 'iou': None})
   114	    return sorted(out, key=lambda r: (r['stem'], r['gt_idx']))
   115	
   116	
   117	def restricted(per_image, stems):
   118	    keep = [r for r in per_image if r['stem'] in stems]
   119	    tot = {k: sum(r[k] for r in keep) for k in ('gt_care', 'det_care', 'e2e_correct', 'det_correct')}
   120	    p, r, f = prf(tot['e2e_correct'], tot['det_care'], tot['gt_care'])
   121	    dp, dr, df = prf(tot['det_correct'], tot['det_care'], tot['gt_care'])
   122	    return {'n_images': len(keep), **tot, 'e2e': {'precision': p, 'recall': r, 'hmean': f},
   123	            'det': {'precision': dp, 'recall': dr, 'hmean': df}}
   124	
   125	
   126	def collect(out_dir, spotter, dataset, lexicon):
   127	    """Parse a finished run directory into the result record."""
   128	    with open(os.path.join(out_dir, 'run.log'), encoding='utf-8', errors='replace') as f:
   129	        log = f.read()
   130	    stems = {os.path.splitext(n)[0] for n in expected_files(dataset)}
   131	    # ABCNet v2 writes details per lexicon mode into sub-directories; TESTR directly.
   132	    sub = {'testr': {'e2e_full' if lexicon else 'e2e_none': ''},
   133	           'abcnet': {'e2e_none': 'non_lexicon', 'e2e_full': 'lexicon'}}[spotter]
   134	    lexicon_missing = ('lexicon/pair file not found' in log) or ('lexicon file at' in log and 'was empty' in log)
   135	    if lexicon_missing:
   136	        print(f'LEXICON INVALID in {out_dir}: missing or empty lexicon file; e2e_full omitted', flush=True)
   137	        sub.pop('e2e_full', None)
   138	    modes = {}
   139	    for mode, d in sub.items():
   140	        ddir = os.path.join(out_dir, 'details', d)
   141	        per_image = read_summary_csv(os.path.join(ddir, 'summary.csv'))
   142	        instances = [r for r in read_instances(ddir) if r['stem'] in stems]
   143	        # every annotated instance of every scored image, exactly once, with matching string and polygon
   144	        validate_instances(instances, dataset, {r['stem'] for r in per_image} & stems, 'gt_points', GT_POINT_TOL)
   145	        modes[mode] = {'restricted': restricted(per_image, stems), 'per_image': per_image, 'instances': instances}
   146	    m = re.search(r'Total inference time: ([0-9:.]+) \(([0-9.]+) s / (?:img|iter)', log)
   147	    protocol = protocol_numbers(parse_copypaste(log), spotter, lexicon)
   148	    if lexicon_missing:
   149	        protocol.pop('e2e_full', None)
   150	    return {'spotter': spotter, 'dataset': dataset, 'lexicon_run': lexicon, 'protocol': protocol,
   151	            'lexicon_invalid': bool(lexicon_missing), 'sec_per_image': float(m.group(2)) if m else None,
   152	            'modes': modes}
   153	
   154	
   155	# ----------------------------------------------------------------------------- running
   156	
   157	def image_dir_fingerprint(image_dir, names):
   158	    h = hashlib.sha256()
   159	    for n in names:
   160	        h.update(n.encode())
   161	        with open(os.path.join(image_dir, n), 'rb') as f:
   162	            h.update(hashlib.sha256(f.read()).digest())
   163	    return h.hexdigest()
   164	
   165	
   166	def build_command(spotter, dataset, image_dir, out_dir, lexicon=False):
   167	    s, (prefix, family, coco) = SPOTTERS[spotter], TAIR_DATASETS[dataset]
   168	    name = f'{prefix}__lvosr_{hashlib.sha1(os.path.realpath(image_dir).encode()).hexdigest()[:12]}'
   169	    cmd = [s['python'], '-I', LAUNCH, '--repo', s['repo'], '--config', os.path.join(s['repo'], s['config']),
   170	           '--weights', os.path.join(s['repo'], s['weights']), '--name', name, '--coco_json', coco,
   171	           '--image_root', os.path.realpath(image_dir), '--output_dir', os.path.join(out_dir, 'd2')]
   172	    if spotter == 'testr':
   173	        cmd += ['--use_lexicon', 'True' if lexicon else 'False']
   174	    elif lexicon:
   175	        raise ValueError('ABCNet v2 scores with and without lexicon in one run; do not pass --lexicon')
   176	    if not os.path.isdir(OLD_ROOT):
   177	        cmd += ['--remap', f'{OLD_ROOT}={TAIR_ROOT}']
   178	    return cmd, name
   179	
   180	
   181	def unit_of(image_dir):
   182	    """The eval_looped unit an export directory belongs to (<unit>_export next to <unit>.summary.json):
   183	    its checkpoint identity and settings, or None for a directory not written by eval_looped."""
   184	    d = os.path.realpath(image_dir)
   185	    if not d.endswith('_export') or not os.path.isfile(d[:-len('_export')] + '.summary.json'):
   186	        return None
   187	    with open(d[:-len('_export')] + '.summary.json') as f:
   188	        s = json.load(f)
   189	    m = s.get('manifest') or {}
   190	    return {'tag': s.get('tag'), 'dataset': s.get('dataset'), 'seed': s.get('seed'), 'n_steps': s.get('n_steps'),
   191	            'n_loops': s.get('n_loops'), 'color_fix': s.get('color_fix'),
   192	            'identity': [m['weights_sha256'], m['args_json_sha256']] if m else None,
   193	            'export_images': bool(m.get('export_images')), 'export_sha256': (s.get('export') or {}).get('sha256')}
   194	
   195	
   196	def linked_unit(image_dir, dataset, allow_unlinked=False):
   197	    """Checks an image directory before scoring and returns (unit or None, content hash).
   198	    Refused: an unfinished export (.partial); names differing from the coco json; a directory without
   199	    an eval_looped unit (unless allow_unlinked: external images, marked unlinked); a unit that did not
   200	    export images; content whose hash differs from the one recorded in the unit summary at export time."""
   201	    d = os.path.realpath(image_dir)
   202	    if d.endswith('.partial'):
   203	        raise SystemExit(f'{image_dir}: an unfinished export (.partial) is never scored')
   204	    names = expected_files(dataset)
   205	    have = sorted(f for f in os.listdir(d) if f.endswith('.png'))
   206	    if have != names:
   207	        raise SystemExit(f'{image_dir}: image names differ from {TAIR_DATASETS[dataset][2]} '
   208	                         f'({len(set(names) - set(have))} missing, {len(set(have) - set(names))} extra)')
   209	    fp = image_dir_fingerprint(d, names)
   210	    unit = unit_of(d)
   211	    if unit is None:
   212	        if not allow_unlinked:
   213	            raise SystemExit(f'{image_dir}: no eval_looped unit next to it (<unit>_export + <unit>.summary.json); '
   214	                             f'pass --allow_unlinked_images to score external images (marked unlinked)')
   215	        return None, fp
   216	    if unit['dataset'] != dataset:
   217	        raise SystemExit(f'{image_dir} belongs to a {unit["dataset"]} unit, not {dataset}')
   218	    if not unit['export_images'] or not unit['export_sha256']:
   219	        raise SystemExit(f'{image_dir}: its unit did not record an image export (manifest.export_images / hash)')
   220	    if unit['export_sha256'] != fp:
   221	        raise SystemExit(f'{image_dir}: content hash differs from the one recorded at export time')
   222	    return unit, fp
   223	
   224	
   225	UNLINKED_BANNER = 'UNLINKED IMAGE DIRECTORY: no eval_looped unit, no checkpoint identity; numbers are not attributable'
   226	
   227	
   228	def run(spotter, dataset, image_dir, out_dir, gpu, lexicon=False, allow_unlinked=False):
   229	    unit, fp = linked_unit(image_dir, dataset, allow_unlinked)
   230	    names = expected_files(dataset)
   231	    if os.path.exists(os.path.join(out_dir, 'result.json')):
   232	        raise SystemExit(f'{out_dir}/result.json exists; use a new --out')
   233	    work = os.path.join(out_dir, 'work')
   234	    os.makedirs(work, exist_ok=False)  # a fresh private cwd per job (their scratch files live here)
   235	    cmd, name = build_command(spotter, dataset, image_dir, out_dir, lexicon)
   236	    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), EVAL_SAVE_DETAILS='1',
   237	               EVAL_DETAILS_DIR=os.path.join(out_dir, 'details'))
   238	    t0 = time.time()
   239	    with open(os.path.join(out_dir, 'run.log'), 'w') as log:
   240	        rc = subprocess.call(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
   241	    if rc != 0:
   242	        raise SystemExit(f'{spotter} on {dataset} failed (rc={rc}); see {out_dir}/run.log')
   243	    res = collect(out_dir, spotter, dataset, lexicon)
   244	    res.update(images=os.path.realpath(image_dir), images_sha256=fp, unit=unit, linked=unit is not None,
   245	               n_images=len(names), registered_name=name, command=cmd, wall_seconds=time.time() - t0)
   246	    tmp = os.path.join(out_dir, 'result.json.tmp')
   247	    with open(tmp, 'w') as f:
   248	        json.dump(res, f, indent=1, allow_nan=False)
   249	    os.replace(tmp, os.path.join(out_dir, 'result.json'))
   250	    return res
   251	
   252	
   253	def main(argv=None):
   254	    p = argparse.ArgumentParser(description='TAIR spotting evaluation of one restored-image directory')
   255	    p.add_argument('--images', required=True)
   256	    p.add_argument('--dataset', required=True, choices=sorted(TAIR_DATASETS))
   257	    p.add_argument('--spotter', required=True, choices=sorted(SPOTTERS))
   258	    p.add_argument('--out', required=True)
   259	    p.add_argument('--gpu', required=True)
   260	    p.add_argument('--lexicon', action='store_true', help='TESTR only: lexicon-constrained run')
   261	    p.add_argument('--allow_unlinked_images', action='store_true',
   262	                   help='score an image directory that is not an eval_looped export (result marked unlinked)')
   263	    a = p.parse_args(argv)
   264	    res = run(a.spotter, a.dataset, a.images, a.out, a.gpu, a.lexicon, a.allow_unlinked_images)
   265	    if not res['linked']:
   266	        print(UNLINKED_BANNER)
   267	    if res['lexicon_invalid']:
   268	        print('LEXICON INVALID: e2e_full not reported')
   269	    print(json.dumps({'protocol': res['protocol'],
   270	                      'restricted': {m: v['restricted'] for m, v in res['modes'].items()}}, indent=1))
   271	
   272	
   273	if __name__ == '__main__':
   274	    main()

exec
/bin/bash -lc 'rg -n "lexicon/pair file not found|lexicon file at|was empty|lexicon_invalid|LEXICON" /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2 | head -100' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_agentic_v2_q3.sh:36:        TEST.USE_LEXICON ${lex}
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_gpu3.sh:11:        TEST.USE_LEXICON False
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference.sh:9:        TEST.USE_LEXICON True
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon.sh:14:#         TEST.USE_LEXICON True
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon.sh:26:        TEST.USE_LEXICON True
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon.sh:38:#         TEST.USE_LEXICON True
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_non_lexicon.sh:15:#             TEST.USE_LEXICON False
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_non_lexicon.sh:27:        TEST.USE_LEXICON False
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_non_lexicon.sh:40:#         TEST.USE_LEXICON False
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:129:        # - real_benchmark: OUTPUT_DIR = outputs/real_benchmark/{model}/ with USE_LEXICON False
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:130:        # - samtext_lv3: OUTPUT_DIR = outputs/samtext_lv3_lexicon/{model}/ with USE_LEXICON True
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:134:        # - Generic-E2E_RESULTS = with lexicon (if USE_LEXICON=True, otherwise same as None)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_agentic_v2_hl.sh:4:# evaluator ignores TEST.USE_LEXICON (lexicon_type = MODEL.BATEXT.EVAL_TYPE = 1)
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon_gpu3.sh:12:        TEST.USE_LEXICON True
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon_gpu0.sh:12:        TEST.USE_LEXICON True
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:11:        TEST.USE_LEXICON False
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:25:#         TEST.USE_LEXICON False
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:39:#         TEST.USE_LEXICON True
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:52:#         TEST.USE_LEXICON True
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:66:#         TEST.USE_LEXICON True
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_gpu1.sh:11:        TEST.USE_LEXICON False
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon_gpu2.sh:12:        TEST.USE_LEXICON True
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/config/defaults.py:366:_C.TEST.USE_LEXICON = False
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/config/defaults.py:368:_C.TEST.LEXICON_TYPE = 1
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_agentic_v2_hl.sh:37:        TEST.USE_LEXICON ${lex}
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_gpu2.sh:11:        TEST.USE_LEXICON False
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/Base-SAM_text_test-Polygon.yaml:19:  USE_LEXICON: False
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/Base-SAM_text_test-Polygon.yaml:20:  LEXICON_TYPE: 1 # Value doesn't matter if USE_LEXICON is False
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml:41:  USE_LEXICON: True
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/CTW1500/Base-CTW1500.yaml:13:  USE_LEXICON: False
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/CTW1500/Base-CTW1500.yaml:14:  LEXICON_TYPE: 1
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/TotalText/Base-TotalText-Polygon.yaml:12:  USE_LEXICON: False
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/TotalText/Base-TotalText-Polygon.yaml:13:  LEXICON_TYPE: 1
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/CTW1500/Base-CTW1500-Polygon.yaml:17:  USE_LEXICON: False
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/CTW1500/Base-CTW1500-Polygon.yaml:18:  LEXICON_TYPE: 1
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/TotalText/Base-TotalText.yaml:6:  USE_LEXICON: False
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/TotalText/Base-TotalText.yaml:7:  LEXICON_TYPE: 1
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:280:                    self._logger.warning(f"SAM lexicon file at {lexicon_path} was empty.")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:282:                self._logger.warning(f"Full lexicon/pair file not found for {self.dataset_name} at {lexicon_path} or {pair_list_path}")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:314:                    self._logger.warning(f"RealBenchmark lexicon file at {lexicon_path} was empty.")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:316:                self._logger.warning(f"Full lexicon/pair file not found for {self.dataset_name} at {lexicon_path} or {pair_list_path}")
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_evaluation.py:57:        self._lexicon_matcher = LexiconMatcher(dataset_name, cfg.TEST.LEXICON_TYPE, cfg.TEST.USE_LEXICON, 
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/ICDAR15/Base-ICDAR15-Polygon.yaml:12:  USE_LEXICON: True
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/ICDAR15/Base-ICDAR15-Polygon.yaml:13:  LEXICON_TYPE: 3
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/config/defaults.py:378:_C.TEST.USE_LEXICON = False
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/config/defaults.py:381:_C.TEST.LEXICON_TYPE = 1
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml:53:#     EVAL_TYPE: 1 # Align this with LEXICON_TYPE for consistency if sort_detection uses it

exec
/bin/bash -lc 'git show 6d6e49b:tests/test_eval_ocr.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	"""CPU tests for the OCR side (E2): TAIR runner plumbing and parsing, region recognition, analysis.
     2	
     3	Fixtures in tests/fixtures/tair are three samples of the user's own July 2026 TAIR results
     4	(TESTR non-lexicon and ABCNet v2 on samtext_lv1, model wacv27_stage2__FINAL-qwen3vl-prompt__cfg1):
     5	log lines with the copypaste blocks, three per-sample details JSONs and the matching summary.csv rows.
     6	Run: CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_eval_ocr.py
     7	"""
     8	import json
     9	import os
    10	import shutil
    11	import subprocess
    12	import sys
    13	
    14	import numpy as np
    15	import pytest
    16	
    17	ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    18	sys.path.insert(0, ROOT)
    19	sys.path.insert(0, os.path.join(ROOT, 'tests'))
    20	FIX = os.path.join(ROOT, 'tests', 'fixtures', 'tair')
    21	
    22	from looped_eval import ocr_common as C  # noqa: E402
    23	from looped_eval import ocr_tair as O  # noqa: E402
    24	from looped_eval import ocr_regions as R  # noqa: E402
    25	from looped_eval import ocr_analyze as OA  # noqa: E402
    26	from looped_eval import text_regions as T  # noqa: E402
    27	from looped_eval.tair import bezier as B  # noqa: E402
    28	
    29	FIX_STEMS = ['sa_827563_crop_0', 'sa_827622_crop_0', 'sa_828073_crop_1']
    30	
    31	
    32	# --------------------------------------------------------------------------- parsing real outputs
    33	
    34	def test_parse_copypaste_real_logs():
    35	    with open(os.path.join(FIX, 'testr_samtext_lv1', 'run.log')) as f:
    36	        t = O.parse_copypaste(f.read())
    37	    assert t['E2E_RESULTS'] == {'precision': 0.4244, 'recall': 0.2520, 'hmean': 0.3163}
    38	    assert t['DETECTION_ONLY_RESULTS']['hmean'] == 0.6536
    39	    assert O.protocol_numbers(t, 'testr', lexicon=False) == {'det': t['DETECTION_ONLY_RESULTS'],
    40	                                                             'e2e_none': t['E2E_RESULTS']}
    41	    assert set(O.protocol_numbers(t, 'testr', lexicon=True)) == {'det', 'e2e_full'}
    42	    with open(os.path.join(FIX, 'abcnet_samtext_lv1', 'run.log')) as f:
    43	        a = O.parse_copypaste(f.read())
    44	    p = O.protocol_numbers(a, 'abcnet', lexicon=False)
    45	    assert p['e2e_none']['hmean'] == 0.3069 and p['e2e_full']['hmean'] == 0.0595 and p['det']['hmean'] == 0.6722
    46	
    47	
    48	def _run_dir(tmp_path, which):
    49	    d = tmp_path / which
    50	    shutil.copytree(os.path.join(FIX, which), d)
    51	    return str(d)
    52	
    53	
    54	def test_collect_testr_fixture(tmp_path):
    55	    res = O.collect(_run_dir(tmp_path, 'testr_samtext_lv1'), 'testr', 'satext_lv1', lexicon=False)
    56	    assert res['protocol']['e2e_none']['hmean'] == 0.3163 and not res['lexicon_invalid']
    57	    assert res['sec_per_image'] == pytest.approx(0.088532)
    58	    m = res['modes']['e2e_none']
    59	    r = m['restricted']
    60	    assert (r['n_images'], r['gt_care'], r['det_care'], r['e2e_correct'], r['det_correct']) == (3, 4, 3, 1, 2)
    61	    assert r['e2e']['recall'] == pytest.approx(0.25) and r['e2e']['precision'] == pytest.approx(1 / 3)
    62	    out = {(i['stem'], i['gt_idx']): i['outcome'] for i in m['instances']}
    63	    assert out == {('sa_827563_crop_0', 0): 'missed', ('sa_827563_crop_0', 1): 'missed',
    64	                   ('sa_827622_crop_0', 0): 'correct', ('sa_828073_crop_1', 0): 'wrong_text'}
    65	
    66	
    67	def test_collect_abcnet_fixture_both_modes(tmp_path):
    68	    res = O.collect(_run_dir(tmp_path, 'abcnet_samtext_lv1'), 'abcnet', 'satext_lv1', lexicon=False)
    69	    assert set(res['modes']) == {'e2e_none', 'e2e_full'}
    70	    assert all(len(m['instances']) == 4 for m in res['modes'].values())
    71	
    72	
    73	def test_protocol_instances_are_annotation_instances(tmp_path):
    74	    res = O.collect(_run_dir(tmp_path, 'testr_samtext_lv1'), 'testr', 'satext_lv1', lexicon=False)
    75	    rows = OA.with_strata(res['modes']['e2e_none']['instances'], 'satext_lv1')
    76	    assert {r['gt_text'] for r in rows} == {t['text'] for s in FIX_STEMS for t in T.load_annotations('satext_lv1')[s]}
    77	    assert all(r['level'] == 'lv1' and r['height_bin'] for r in rows)
    78	    bad = [dict(rows[0], gt_text='different')]
    79	    with pytest.raises(ValueError, match='protocol GT'):
    80	        OA.with_strata(bad, 'satext_lv1')
    81	
    82	
    83	# --------------------------------------------------------------------------- runner plumbing
    84	
    85	def test_build_command(tmp_path):
    86	    cmd, name = O.build_command('testr', 'realtext', str(tmp_path), str(tmp_path / 'out'))
    87	    assert cmd[1] == '-I' and cmd[2] == O.LAUNCH and name.startswith('real_benchmark__lvosr_')
    88	    assert cmd[cmd.index('--use_lexicon') + 1] == 'False'
    89	    assert cmd[cmd.index('--coco_json') + 1].endswith('real_benchmark_jul/dataset_coco_png.json')
    90	    assert ('--remap' in cmd) == (not os.path.isdir(O.OLD_ROOT))
    91	    cmd, name = O.build_command('abcnet', 'satext_lv3', str(tmp_path), str(tmp_path / 'o'))
    92	    assert name.startswith('samtext_lv3__lvosr_') and '--use_lexicon' not in cmd
    93	    with pytest.raises(ValueError):
    94	        O.build_command('abcnet', 'satext_lv3', str(tmp_path), str(tmp_path / 'o'), lexicon=True)
    95	
    96	
    97	def test_expected_files_match_our_datasets():
    98	    from looped_eval.data import dataset_pairs
    99	    for ds, n in (('satext_lv1', 1000), ('realtext', 847)):
   100	        files = O.expected_files(ds)
   101	        pairs, _ = dataset_pairs(ds)
   102	        assert len(files) == n and files == sorted(p[0] + '.png' for p in pairs)
   103	
   104	
   105	def test_run_refuses_wrong_image_set(tmp_path):
   106	    (tmp_path / 'imgs').mkdir()
   107	    (tmp_path / 'imgs' / 'x.png').write_bytes(b'')
   108	    with pytest.raises(SystemExit, match='image names differ'):
   109	        O.run('testr', 'satext_lv1', str(tmp_path / 'imgs'), str(tmp_path / 'out'), gpu=0)
   110	    assert not (tmp_path / 'out').exists()
   111	
   112	
   113	@pytest.mark.parametrize('env', ['TESTR_tair', 'abcnet_tair'])
   114	def test_launcher_parses_under_env_python(env):
   115	    py = f'{O.CONDA}/{env}/bin/python'
   116	    if not os.path.isfile(py):
   117	        pytest.skip(f'{env} not present')
   118	    r = subprocess.run([py, '-I', '-c', 'import ast,sys; ast.parse(open(sys.argv[1]).read())', O.LAUNCH],
   119	                       capture_output=True, text=True)
   120	    assert r.returncode == 0, r.stderr
   121	
   122	
   123	# --------------------------------------------------------------------------- normalisation, strata, transitions
   124	
   125	def test_normalisation_and_cer():
   126	    assert C.normalize('  "Café,"  ') == 'CAFÉ'
   127	    assert C.normalize("(mike's)") == "MIKE'S"  # outer punctuation removed, inner kept
   128	    assert C.word_correct('Hotel.', 'HOTEL') and not C.word_correct('Hotel', None)
   129	    assert C.levenshtein('kitten', 'sitting') == 3
   130	    assert C.edits('ABCD', 'ABXD') == (1, 4) and C.edits('A', None) == (1, 1)
   131	    assert not C.in_charset('ГАЗПРОМ') and C.in_charset('54,462')
   132	
   133	
   134	def test_corpus_cer_is_not_a_mean_of_ratios():
   135	    # two words: 'AB' read as 'AX' (1 edit of 2), 'C' read correctly (0 of 1): corpus CER 1/3, not 1/4
   136	    rows = [R.score_row('sa_1_crop_0', i, {'text': g, 'polygon': _rect(10 * i)}, p, 1.0, 'satext_lv1')
   137	            for i, (g, p) in enumerate([('AB', 'AX'), ('C', 'C')])]
   138	    s = R.summarize(rows)
   139	    assert s['cer'] == pytest.approx(1 / 3) and s['mean_instance_ned'] == pytest.approx(0.25)
   140	    assert [(r['edits'], r['ref_len']) for r in rows] == [(1, 2), (0, 1)]
   141	    assert C.corpus_cer([]) is None
   142	
   143	
   144	def _rect(y0, x0=10, w=80, h=20):
   145	    return [[x0 + w * i / 7, y0] for i in range(8)] + [[x0 + w * i / 7, y0 + h] for i in range(8)][::-1]
   146	
   147	
   148	def test_only_16_point_polygons():
   149	    img = np.zeros((64, 64, 3), np.uint8)
   150	    good = _rect(10, w=40)
   151	    for bad in (good[:4], good[:15], good + [[1, 1]], [[float('nan'), 0]] + good[1:], [[5, 5]] * 16):
   152	        with pytest.raises(ValueError):
   153	            R.rectify(img, bad)
   154	        with pytest.raises(ValueError):
   155	            C.text_height(bad)
   156	        with pytest.raises(ValueError):
   157	            B.polygon_to_bezier(bad)
   158	
   159	
   160	def test_text_height_and_strata():
   161	    top = [[10 + 10 * i, 100] for i in range(8)]
   162	    bottom = [[10 + 10 * i, 120] for i in range(8)][::-1]
   163	    inst = {'polygon': top + bottom, 'text': '12-AB'}
   164	    assert C.text_height(inst['polygon']) == pytest.approx(20.0)
   165	    s = C.strata(inst, 'satext_lv2')
   166	    assert s['height_lq'] == pytest.approx(5.0) and s['height_bin'] == '4-8px'
   167	    assert s['length'] == 5 and s['length_bin'] == '4-6' and s['kind'] == 'mixed' and s['level'] == 'lv2'
   168	    assert C.strata({'polygon': top + bottom, 'text': '7'}, 'realtext')['length_bin'] == '1'
   169	    assert C.strata({'polygon': top + bottom, 'text': 'Exit'}, 'realtext')['kind'] == 'alphabetic'
   170	
   171	
   172	def test_transitions():
   173	    def r(stem, ok, pred, **kw):
   174	        return {'stem': stem, 'gt_idx': 0, 'correct': ok, 'pred': pred, **kw}
   175	    a = [r('a', True, 'X', h='s'), r('b', False, None, h='s'), r('c', False, 'Q', h='t'), r('d', False, 'Q', h='t'),
   176	         r('e', True, 'Y', h='t')]
   177	    b = [r('a', True, 'X'), r('b', False, None), r('c', False, 'q'), r('d', False, 'Z'), r('e', False, None)]
   178	    b = [dict(x, h=y['h']) for x, y in zip(b, a)]
   179	    t = C.transition_table(a, b)['all']
   180	    assert t == {'right->right': 1, 'wrong->right': 0, 'right->wrong': 1, 'wrong->same wrong': 2,
   181	                 'wrong->different wrong': 1}
   182	    by = C.transition_table(a, b, by='h')
   183	    assert by['s']['wrong->same wrong'] == 1 and by['t']['right->wrong'] == 1
   184	    with pytest.raises(ValueError):
   185	        C.transition_table(a, b[:-1])
   186	
   187	
   188	def test_prf_bootstrap_known_answers():
   189	    counts = [[1, 2, 2], [0, 1, 2], [2, 2, 3]]
   190	    r = C.cluster_bootstrap_prf_diff(counts, counts, ['a', 'a', 'b'], n_boot=200)
   191	    assert r['diff'] == 0 and r['lo'] == 0 and r['hi'] == 0
   192	    better = [[2, 2, 2], [2, 2, 2], [3, 3, 3]]  # B perfect
   193	    r = C.cluster_bootstrap_prf_diff(counts, better, ['a', 'b', 'c'], n_boot=500)
   194	    p, rr, f = C.prf(3, 5, 7)
   195	    assert r['diff'] == pytest.approx(1 - f) and r['lo'] <= r['diff'] <= r['hi'] and r['n_clusters'] == 3
   196	
   197	
   198	def test_compare_tair_end_to_end_synthetic():
   199	    ann = T.load_annotations('satext_lv1')
   200	    stems = [os.path.splitext(n)[0] for n in O.expected_files('satext_lv1')]
   201	
   202	    def res(flip):
   203	        per_image, inst = [], []
   204	        for k, s in enumerate(stems):
   205	            ok = [((k + i) % 3 == 0) != (flip and i == 0) for i in range(len(ann[s]))]
   206	            per_image.append({'stem': s, 'gt_care': len(ok), 'det_care': len(ok), 'e2e_correct': sum(ok),
   207	                              'det_correct': len(ok)})
   208	            inst += [{'stem': s, 'gt_idx': i, 'gt_text': t['text'], 'correct': c, 'pred': t['text'] if c else None,
   209	                      'outcome': 'correct' if c else 'missed'} for i, (t, c) in enumerate(zip(ann[s], ok))]
   210	        unit = {'seed': 0, 'n_steps': 1, 'n_loops': 1, 'color_fix': 'adain', 'dataset': 'satext_lv1',
   211	                'identity': ['w', 'j']}
   212	        return {'spotter': 'testr', 'dataset': 'satext_lv1', 'unit': unit,
   213	                'modes': {'e2e_none': {'per_image': per_image, 'instances': inst}}}
   214	    a, b = res(False), res(True)
   215	    a['images_sha256'], b['images_sha256'] = 'ha', 'hb'
   216	    b['unit'] = dict(b['unit'], n_loops=4, tag='T')
   217	    out = OA.compare_tair(a, b, n_boot=200, paths=('/r/a.json', '/r/b.json'))
   218	    assert out['identity_verified'] is True and out['pairing_verified'] is True
   219	    assert out['direction'].startswith('A -> B') and out['a']['n_loops'] == 1 and out['b']['n_loops'] == 4
   220	    assert out['a']['path'] == '/r/a.json' and out['b']['images_sha256'] == 'hb' and out['b']['tag'] == 'T'
   221	    other = dict(b, unit=dict(b['unit'], identity=['w2', 'j']))
   222	    with pytest.raises(ValueError, match='different checkpoints'):
   223	        OA.compare_tair(a, other, n_boot=10)
   224	    with pytest.raises(ValueError, match='different checkpoints'):  # the identity override never admits this
   225	        OA.compare_tair(a, other, n_boot=10, allow_unverified=True)
   226	    assert OA.compare_tair(a, other, n_boot=10, same_checkpoint=False)['identity_verified'] is True
   227	    for k, v in (('seed', 1), ('n_steps', 2), ('color_fix', 'wavelet')):  # refused even with every override
   228	        with pytest.raises(ValueError, match=f'different {k}'):
   229	            OA.compare_tair(a, dict(b, unit=dict(b['unit'], **{k: v})), n_boot=10, allow_unverified=True,
   230	                            allow_unlinked=True)
   231	    with pytest.raises(ValueError, match='distinct pass counts'):
   232	        OA.compare_tair(a, dict(b, unit=dict(b['unit'], n_loops=1)), n_boot=10)
   233	    with pytest.raises(ValueError, match='itself'):
   234	        OA.compare_tair(a, a, n_boot=10)
   235	    with pytest.raises(ValueError, match='itself'):
   236	        OA.compare_tair(a, dict(a), n_boot=10)
   237	    no_id = dict(b, unit=dict(b['unit'], identity=None))
   238	    with pytest.raises(ValueError, match='no checkpoint identity'):
   239	        OA.compare_tair(a, no_id, n_boot=10)
   240	    r = OA.compare_tair(a, no_id, n_boot=10, allow_unverified=True)
   241	    assert r['identity_verified'] is False and r['pairing_verified'] is True
   242	    with pytest.raises(ValueError, match='no eval_looped unit'):
   243	        OA.compare_tair(a, dict(b, unit=None), n_boot=10, allow_unverified=True)
   244	    r = OA.compare_tair(a, dict(b, unit=None), n_boot=10, allow_unlinked=True)
   245	    assert r['pairing_verified'] is False and r['identity_verified'] is False and r['b']['linked'] is False
   246	    with pytest.raises(ValueError, match='e2e_full'):
   247	        OA.compare_tair(a, b, mode='e2e_full', n_boot=10)
   248	    t = out['transitions']['all']
   249	    assert t['wrong->right'] + t['right->wrong'] == 1000  # instance 0 of every image flipped
   250	    assert sum(t.values()) == 2206 and set(out['transitions']) == {'all', 'height_bin', 'length_bin', 'kind', 'level'}
   251	    assert out['e2e_hmean_diff']['n_clusters'] == 986
   252	
   253	
   254	# --------------------------------------------------------------------------- region recognition
   255	
   256	def test_rectify_straight_and_curved():
   257	    img = np.zeros((100, 200, 3), np.uint8)
   258	    img[40:60, 20:100] = (255, 0, 0)
   259	    img[40:60, 100:180] = (0, 0, 255)
   260	    top = [[20 + 160 * i / 7, 40] for i in range(8)]
   261	    bottom = [[20 + 160 * i / 7, 60] for i in range(8)][::-1]
   262	    crop = R.rectify(img, top + bottom, out_h=32)
   263	    assert crop.shape[0] == 32 and abs(crop.shape[1] - 256) <= 7  # 160 x 20 at height 32
   264	    assert crop[16, 10, 0] > 200 and crop[16, -10, 2] > 200       # red left, blue right: reading order kept
   265	    # an arc keeps the text band: a curved polygon still yields a 32-high strip
   266	    arc_top = [[20 + 20 * i, 40 + 0.5 * (i - 3.5) ** 2] for i in range(8)]
   267	    arc_bot = [[x, y + 20] for x, y in arc_top][::-1]
   268	    assert R.rectify(img, arc_top + arc_bot).shape[0] == 32
   269	
   270	
   271	def test_region_ocr_with_fake_recogniser(tmp_path, monkeypatch):
   272	    ann = {'sa_1_crop_0': {'0': {'text_instances': [
   273	        {'text': 'AB', 'polygon': [[10 + 4 * i, 10] for i in range(8)] + [[10 + 4 * i, 20] for i in range(8)][::-1]},
   274	        {'text': 'ГА', 'polygon': [[10 + 4 * i, 30] for i in range(8)] + [[10 + 4 * i, 40] for i in range(8)][::-1]},
   275	        {'text': '7.', 'polygon': [[10 + 4 * i, 50] for i in range(8)] + [[10 + 4 * i, 60] for i in range(8)][::-1]}]}}}
   276	    (tmp_path / 'a.json').write_text(json.dumps(ann))
   277	    monkeypatch.setitem(T.ANNOTATIONS, 'toy', str(tmp_path / 'a.json'))
   278	    seen = []
   279	
   280	    def fake(crops):
   281	        seen.extend(c.shape for c in crops)
   282	        return [('ab', 0.9), ('XX', 0.5), ('1', 0.4)]
   283	    rows = R.region_ocr({'sa_1_crop_0': np.zeros((64, 64, 3), np.uint8)}, 'toy', fake)
   284	    assert [r['correct'] for r in rows] == [True, None, False] and all(h == 32 for h, _, _ in seen)
   285	    assert rows[2]['instance_ned'] == 1.0 and rows[1]['in_charset'] is False and rows[1]['edits'] is None
   286	    s = R.summarize(rows)
   287	    assert s['n_scored'] == 2 and s['word_accuracy'] == 0.5 and s['n_out_of_charset'] == 1
   288	    other = [dict(r, correct=(not r['correct']) if r['correct'] is not None else None) for r in rows]
   289	    cmp_ = OA.compare_region_rows(rows, other, 'satext_lv1', n_boot=100)
   290	    assert cmp_['accuracy_diff']['mean'] == 0.0 and cmp_['transitions']['all']['right->wrong'] == 1
   291	
   292	
   293	# --------------------------------------------------------------------------- image export in eval_looped
   294	
   295	def test_export_images_all_and_named(tmp_path, monkeypatch):
   296	    import test_eval_core as TC
   297	    E, fake, argv = TC._fake_setup(tmp_path, monkeypatch)
   298	    coco = {'images': [{'file_name': f'{s}.png'} for s in ('a', 'b', 'c')]}
   299	    (tmp_path / 'coco.json').write_text(json.dumps(coco))
   300	    monkeypatch.setitem(O.TAIR_DATASETS, 'toy', ('samtext_lv1', 'samtext', str(tmp_path / 'coco.json')))
   301	    monkeypatch.setitem(E.TAIR_DATASETS, 'toy', ('samtext_lv1', 'samtext', str(tmp_path / 'coco.json')))
   302	    TC._run(E, monkeypatch, argv + ['--export_images'])
   303	    out = tmp_path / 'out' / 'ck_ema' / 'toy'
   304	    assert sorted(os.listdir(out / 'seed0_steps1_loops1_nofix_export')) == ['a.png', 'b.png', 'c.png']
   305	    assert not (out / 'seed1_steps1_loops1_nofix_export').exists()  # seed 0 only
   306	    s0 = json.loads((out / 'seed0_steps1_loops1_nofix.summary.json').read_text())
   307	    ex = s0['export']
   308	    assert s0['manifest']['export_images'] is True and ex['dir'].endswith('_export') and ex['n_images'] == 3
   309	    assert ex['sha256'] == O.image_dir_fingerprint(ex['dir'], ['a.png', 'b.png', 'c.png'])
   310	    unit, fp = O.linked_unit(ex['dir'], 'toy')  # the OCR runners find and verify the unit before scoring
   311	    assert unit['seed'] == 0 and unit['n_loops'] == 1 and fp == ex['sha256']
   312	    assert unit['identity'] == [s0['manifest']['weights_sha256'], s0['manifest']['args_json_sha256']]
   313	    assert O.unit_of(str(tmp_path)) is None
   314	    s1 = json.loads((out / 'seed1_steps1_loops1_nofix.summary.json').read_text())
   315	    assert s1['manifest']['export_images'] is False
   316	    # a finished unit without export, asked again with --export_images: manifest mismatch, loud
   317	    os.replace(out / 'seed0_steps1_loops1_nofix_export', tmp_path / 'moved')
   318	    s0['manifest']['export_images'] = False
   319	    (out / 'seed0_steps1_loops1_nofix.summary.json').write_text(json.dumps(s0))
   320	    with pytest.raises(SystemExit, match='export_images'):
   321	        TC._run(E, monkeypatch, argv + ['--export_images'])
   322	
   323	
   324	def test_export_name_check_against_coco(tmp_path, monkeypatch):
   325	    import eval_looped as E
   326	    (tmp_path / 'coco.json').write_text(json.dumps({'images': [{'file_name': f'{s}.png'} for s in 'abc']}))
   327	    monkeypatch.setitem(O.TAIR_DATASETS, 'toy2', ('samtext_lv1', 'samtext', str(tmp_path / 'coco.json')))
   328	    part = tmp_path / 'u_export.partial'
   329	    part.mkdir()
   330	    for s in ('a', 'z'):
   331	        (part / f'{s}.png').write_bytes(b'')
   332	    with pytest.raises(AssertionError, match='not in the TAIR coco json'):
   333	        E.check_export(str(part), 'toy2', ['a', 'z'])
   334	    with pytest.raises(AssertionError, match='unexpected export contents'):
   335	        E.check_export(str(part), 'toy2', ['a'])
   336	    os.remove(part / 'z.png')
   337	    for s in ('b', 'c'):
   338	        (part / f'{s}.png').write_bytes(s.encode())
   339	    ex = E.check_export(str(part), 'toy2', ['a', 'b', 'c'])
   340	    assert ex['dir'].endswith('u_export') and ex['n_images'] == 3
   341	    assert E.finish_export(ex) == ex['dir'] and sorted(os.listdir(ex['dir'])) == ['a.png', 'b.png', 'c.png']
   342	
   343	
   344	def _exported_unit(tmp_path, monkeypatch):
   345	    import test_eval_core as TC
   346	    E, fake, argv = TC._fake_setup(tmp_path, monkeypatch)
   347	    (tmp_path / 'coco.json').write_text(json.dumps({'images': [{'file_name': f'{s}.png'} for s in 'abc']}))
   348	    for mod in (O, E):
   349	        monkeypatch.setitem(mod.TAIR_DATASETS, 'toy', ('samtext_lv1', 'samtext', str(tmp_path / 'coco.json')))
   350	    TC._run(E, monkeypatch, argv + ['--export_images'])
   351	    out = tmp_path / 'out' / 'ck_ema' / 'toy'
   352	    return E, TC, argv, out, out / 'seed0_steps1_loops1_nofix_export'
   353	
   354	
   355	def test_runners_refuse_bad_image_dirs_before_scoring(tmp_path, monkeypatch):
   356	    from looped_eval import ocr_abcnet as OB
   357	    E, TC, argv, out, ex = _exported_unit(tmp_path, monkeypatch)
   358	    calls = []
   359	    monkeypatch.setattr(O.subprocess, 'call', lambda *a, **k: calls.append(a) or 0)
   360	    # tampered after export
   361	    (ex / 'b.png').write_bytes(b'changed')
   362	    for runner in (lambda: O.run('testr', 'toy', str(ex), str(tmp_path / 'o1'), 0),
   363	                   lambda: OB.run('toy', str(ex), str(tmp_path / 'o2'), 0)):
   364	        with pytest.raises(SystemExit, match='content hash differs'):
   365	            runner()
   366	    # re-used elsewhere (copied away from its unit): no linked unit
   367	    import shutil
   368	    shutil.copytree(ex, tmp_path / 'copy_export')
   369	    with pytest.raises(SystemExit, match='no eval_looped unit'):
   370	        O.run('testr', 'toy', str(tmp_path / 'copy_export'), str(tmp_path / 'o3'), 0)
   371	    # an unfinished export
   372	    shutil.copytree(ex, tmp_path / 'x_export.partial')
   373	    with pytest.raises(SystemExit, match='partial'):
   374	        O.run('testr', 'toy', str(tmp_path / 'x_export.partial'), str(tmp_path / 'o4'), 0, allow_unlinked=True)
   375	    assert calls == [] and not (tmp_path / 'o1').exists()
   376	
   377	
   378	def test_unlinked_override_marks_result(tmp_path, monkeypatch, capsys):
   379	    E, TC, argv, out, ex = _exported_unit(tmp_path, monkeypatch)
   380	    import shutil
   381	    shutil.copytree(ex, tmp_path / 'ext')
   382	    monkeypatch.setattr(O.subprocess, 'call', lambda *a, **k: 0)
   383	    monkeypatch.setattr(O, 'collect', lambda *a, **k: {'protocol': {}, 'modes': {}, 'lexicon_invalid': False})
   384	    O.main(['--images', str(tmp_path / 'ext'), '--dataset', 'toy', '--spotter', 'testr', '--out',
   385	            str(tmp_path / 'o'), '--gpu', '0', '--allow_unlinked_images'])
   386	    res = json.loads((tmp_path / 'o' / 'result.json').read_text())
   387	    assert res['linked'] is False and res['unit'] is None
   388	    assert O.UNLINKED_BANNER in capsys.readouterr().out
   389	    # a linked export scores as linked
   390	    O.main(['--images', str(ex), '--dataset', 'toy', '--spotter', 'testr', '--out', str(tmp_path / 'o2'), '--gpu', '0'])
   391	    assert json.loads((tmp_path / 'o2' / 'result.json').read_text())['linked'] is True
   392	
   393	
   394	def test_export_rename_happens_after_summary(tmp_path, monkeypatch):
   395	    E, TC, argv, out, ex = _exported_unit(tmp_path, monkeypatch)
   396	    # simulate a crash between the summary write and the rename: the next run finishes the rename
   397	    os.replace(ex, str(ex) + '.partial')
   398	    TC._run(E, monkeypatch, argv + ['--export_images'])
   399	    assert ex.is_dir() and not os.path.exists(str(ex) + '.partial')
   400	    # ... but only if the .partial content matches the hash recorded in the summary
   401	    os.replace(ex, str(ex) + '.partial')
   402	    (tmp_path / 'out' / 'ck_ema' / 'toy' / 'seed0_steps1_loops1_nofix_export.partial' / 'a.png').write_bytes(b'x')
   403	    with pytest.raises(SystemExit, match='no matching .partial'):
   404	        TC._run(E, monkeypatch, argv + ['--export_images'])
   405	
   406	
   407	def test_lexicon_invalid_drops_e2e_full(tmp_path):
   408	    d = _run_dir(tmp_path, 'abcnet_samtext_lv1')
   409	    with open(os.path.join(d, 'run.log'), 'a') as f:
   410	        f.write('[07/13 02:20:56] adet WARNING: Full lexicon/pair file not found for x at y or z\n')
   411	    res = O.collect(d, 'abcnet', 'satext_lv1', lexicon=False)
   412	    assert res['lexicon_invalid'] and 'e2e_full' not in res['protocol'] and 'e2e_full' not in res['modes']
   413	    assert 'e2e_none' in res['modes']
   414	    with pytest.raises(ValueError, match='e2e_full'):
   415	        OA.compare_tair(res, dict(res, images_sha256='other'), mode='e2e_full', n_boot=10)
   416	
   417	
   418	def test_instance_set_and_polygons_validated():
   419	    ann = T.load_annotations('satext_lv1')
   420	    # an image with two instances that share the same string
   421	    stem = next(s for s, inst in ann.items() if len(inst) >= 2 and inst[0]['text'] == inst[1]['text'])
   422	    rows = [{'stem': stem, 'gt_idx': i, 'gt_text': t['text'], 'polygon': t['polygon']} for i, t in enumerate(ann[stem])]
   423	    C.validate_instances(rows, 'satext_lv1', [stem], 'polygon', 1e-6)
   424	    swapped = [dict(rows[0], polygon=rows[1]['polygon']), dict(rows[1], polygon=rows[0]['polygon'])] + rows[2:]
   425	    with pytest.raises(ValueError, match='px from annotation'):
   426	        C.validate_instances(swapped, 'satext_lv1', [stem], 'polygon', 1e-6)
   427	    with pytest.raises(ValueError, match='missing'):
   428	        C.validate_instances(rows[1:], 'satext_lv1', [stem], 'polygon', 1e-6)
   429	    with pytest.raises(ValueError, match='duplicate'):
   430	        C.validate_instances(rows + rows[:1], 'satext_lv1', [stem], 'polygon', 1e-6)
   431	    with pytest.raises(ValueError, match='GT text'):
   432	        C.validate_instances([dict(rows[0], gt_text='?')] + rows[1:], 'satext_lv1', [stem], 'polygon', 1e-6)
   433	
   434	
   435	def test_protocol_details_validated(tmp_path):
   436	    d = _run_dir(tmp_path, 'testr_samtext_lv1')
   437	    p = os.path.join(d, 'details', 'sa_827563_crop_0.json')
   438	    j = json.load(open(p))
   439	    a, b = j['unmatched_gt']  # '3' and '4': swap their polygons
   440	    a['gt_points'], b['gt_points'] = b['gt_points'], a['gt_points']
   441	    json.dump(j, open(p, 'w'))
   442	    with pytest.raises(ValueError, match='px from annotation'):
   443	        O.collect(d, 'testr', 'satext_lv1', lexicon=False)
   444	    j['unmatched_gt'] = [b]  # one instance missing
   445	    b['gt_points'] = a['gt_points']
   446	    json.dump(j, open(p, 'w'))
   447	    with pytest.raises(ValueError, match='missing'):
   448	        O.collect(d, 'testr', 'satext_lv1', lexicon=False)

exec
/bin/bash -lc "git show 6d6e49b:eval_looped.py | nl -ba | sed -n '35,180p;240,390p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
    35	def unit_name(seed, n_steps, n_loops, cf, limit=None):
    36	    return f'seed{seed}_steps{n_steps}_loops{n_loops}_{cf}' + (f'_first{limit}' if limit else '')
    37	
    38	
    39	def atomic_write(path, text):
    40	    tmp = f'{path}.tmp{os.getpid()}'
    41	    with open(tmp, 'w') as f:
    42	        f.write(text)
    43	    os.replace(tmp, path)
    44	
    45	
    46	def file_sha256(path, _cache={}):
    47	    st = os.stat(path)
    48	    key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)  # hash each file version once
    49	    if key not in _cache:
    50	        h = hashlib.sha256()
    51	        with open(path, 'rb') as f:
    52	            for chunk in iter(lambda: f.read(1 << 24), b''):
    53	                h.update(chunk)
    54	        _cache[key] = h.hexdigest()
    55	    return _cache[key]
    56	
    57	
    58	def pairs_fingerprint(pairs, scale):
    59	    return hashlib.sha256(json.dumps([scale, pairs]).encode()).hexdigest()
    60	
    61	
    62	MANIFEST_VERSION = 2
    63	# Compared before a finished unit is skipped. Content hashes, not paths, identify the checkpoint,
    64	# args.json and pair list (paths are recorded as realpaths for information only). batch_size is
    65	# compared because the summary's latency/peak memory depend on it; save_images because raising
    66	# it on a finished unit would otherwise silently save nothing.
    67	COMPARED = ['weights_sha256', 'args_json_sha256', 'dataset', 'pairs_sha256', 'n_images', 'scale',
    68	            'limit', 'seed', 'n_steps', 'n_loops', 'color_fix', 'metrics', 'diagnostics', 'noise',
    69	            'batch_size', 'save_images', 'pixel_diagnostics', 'annotations_sha256', 'export_images']
    70	# Value assumed for a compared key that an older manifest does not have.
    71	MANIFEST_DEFAULTS = {'pixel_diagnostics': 0, 'annotations_sha256': None, 'export_images': False}
    72	# 'diagnostics' in the manifest: False, or the version of the diagnostic record set. Version 1
    73	# (recorded as True) had rel_dh/rel_du only; version 2 added looped_eval.mech's records; version 3
    74	# splits the latent correction statistics into all/text/nontext. A unit of an older version asked
    75	# for again with --diagnostics fails loudly instead of being skipped.
    76	DIAGNOSTICS_VERSION = 3
    77	
    78	
    79	def unit_manifest(a, weight_path, args_json, dataset, pairs, scale, seed, n_steps, n_loops, cf):
    80	    """Everything that determines a unit's recorded numbers and outputs."""
    81	    return {
    82	        'manifest_version': MANIFEST_VERSION,
    83	        'weights': os.path.realpath(weight_path), 'weights_sha256': file_sha256(weight_path),
    84	        'args_json': os.path.realpath(args_json), 'args_json_sha256': file_sha256(args_json),
    85	        'dataset': dataset, 'pairs_sha256': pairs_fingerprint(pairs, scale), 'n_images': len(pairs),
    86	        'scale': scale, 'limit': a.limit, 'seed': seed, 'n_steps': n_steps, 'n_loops': n_loops,
    87	        'color_fix': cf, 'metrics': EVERY_SEED + (FIRST_SEED_ONLY if seed == a.nr_extra_seed else []),
    88	        'diagnostics': DIAGNOSTICS_VERSION if (a.diagnostics and n_loops > 1) else False,
    89	        'pixel_diagnostics': a.pixel_diagnostics if (a.diagnostics and n_loops > 1) else 0,
    90	        # text regions used by the diagnostics: corrected annotations must not be silently skipped
    91	        'annotations_sha256': (file_sha256(ANNOTATIONS[dataset]) if (a.diagnostics and n_loops > 1
    92	                                                                       and dataset in ANNOTATIONS) else None),
    93	        'noise': NOISE_DOC.strip(),
    94	        'batch_size': a.batch_size, 'save_images': a.save_images if seed == 0 else 0,
    95	        'export_images': bool(a.export_images and seed == 0),
    96	        'backbone_check': a.backbone_check,  # recorded, not compared (does not change outputs)
    97	    }
    98	
    99	
   100	def unit_done(out_base, name, manifest, accept_legacy=False):
   101	    """False if not finished; True if finished with this manifest; raises on any mismatch."""
   102	    path = os.path.join(out_base, name + '.summary.json')
   103	    if not os.path.isfile(path):
   104	        return False
   105	    with open(path) as f:
   106	        summary = json.load(f)
   107	    old = summary.get('manifest')
   108	    if old is None:
   109	        if not accept_legacy:
   110	            raise SystemExit(f'{path}: finished unit is legacy (no manifest); pass --accept_legacy '
   111	                             f'to skip it, or use another --tag/--out_dir')
   112	        print(f'skip legacy unit (no manifest): {path}')
   113	        return True
   114	    keys = COMPARED
   115	    if 'manifest_version' not in old:  # version 1 (2026-12-11 ~20:25-20:45): no batch/save keys
   116	        if not accept_legacy:
   117	            raise SystemExit(f'{path}: finished unit has a version-1 manifest (save_images not '
   118	                             f'recorded); pass --accept_legacy to skip it, or use another --tag/--out_dir')
   119	        old = dict(old, batch_size=summary.get('batch_size'))
   120	        keys = [k for k in COMPARED if k != 'save_images']
   121	        print(f'skip version-1 unit (--accept_legacy; save_images not compared): {path}')
   122	    diff = [k for k in keys if old.get(k, MANIFEST_DEFAULTS.get(k)) != manifest.get(k)]
   123	    if diff:
   124	        raise SystemExit(f'{path}: finished unit has a different manifest for {diff}; '
   125	                         f'use another --tag/--out_dir (nothing was skipped or overwritten)')
   126	    ex = summary.get('export')
   127	    if ex and not os.path.isdir(ex['dir']):  # died between the summary write and the rename
   128	        part = ex['dir'] + '.partial'
   129	        if not (os.path.isdir(part) and image_dir_fingerprint(part, sorted(os.listdir(part))) == ex['sha256']):
   130	            raise SystemExit(f'{path}: its export {ex["dir"]} is missing and no matching .partial exists')
   131	        finish_export(ex)
   132	        print(f'finished interrupted export: {ex["dir"]}')
   133	    return True
   134	
   135	
   136	def check_finite(name, values):
   137	    bad = [v for v in values if not math.isfinite(v)]
   138	    if bad:
   139	        raise ValueError(f'non-finite {name} values {bad[:5]}: unit not recorded')
   140	
   141	
   142	def diagnostic_records(pipe, a, dataset, batch, idx, diag, hq_u8):
   143	    """Per-image loop diagnostics (looped_eval.mech) for one batch (one sampling step): rel_dh/rel_du,
   144	    latent-space correction stats vs the GT latent and feedback/anchor ratio (both with text/non-text
   145	    splits on annotated datasets) and, for images with index < --pixel_diagnostics, pixel-space
   146	    correction stats."""
   147	    B = len(batch)
   148	    z_gt = pipe.encode_hq(hq_u8)
   149	    inst = instances_for(dataset, [p[0] for p in batch])
   150	    masks = [polygon_mask(i, hq_u8[0].shape[0]) for i in inst] if inst is not None else None
   151	    assert len(diag['z_hat']) == 1, 'diagnostics are defined for one sampling step only'
   152	    cov = lat_cov = None
   153	    if masks is not None:
   154	        grid = int(round(diag['rho'][0][0].shape[1] ** 0.5))
   155	        cov = np.stack([token_coverage(m, grid).ravel() for m in masks])
   156	        lat_cov = np.stack([token_coverage(m, z_gt.shape[-1]) for m in masks])  # (B, h, w) latent cells
   157	    recs = per_image_records(diag, z_gt, cov, lat_cov)
   158	    for k in range(B):
   159	        recs[k]['rel_dh'] = [s[k] for s in diag['rel_dh']]  # [n_steps][K-1]
   160	        recs[k]['rel_du'] = [s[k] for s in diag['rel_du']]
   161	    sel = [k for k in range(B) if idx[k] < a.pixel_diagnostics]
   162	    if sel:
   163	        gt = torch.from_numpy(np.stack([hq_u8[k] for k in sel])).permute(0, 3, 1, 2).double() / 255.0
   164	        tm = torch.from_numpy(np.stack([masks[k] for k in sel]))[:, None].double() if masks is not None else None
   165	        for z_hat in diag['z_hat']:  # per sampling step
   166	            dec = [(pipe.decode(zk[sel].to(pipe.device)) * 0.5 + 0.5).double().cpu() for zk in z_hat]
   167	            for j, px in zip(sel, pixel_records(dec, gt, tm)):
   168	                recs[j].setdefault('pixel', []).append(px)
   169	    check_finite('diagnostic', flat_values(recs))
   170	    return recs
   171	
   172	
   173	def start_export(out_base, name):
   174	    """Export directory for a unit's full image set, written as <name>_export.partial and renamed when
   175	    complete, so an interrupted export never looks finished."""
   176	    final = os.path.join(out_base, name + '_export')
   177	    if os.path.exists(final):
   178	        raise SystemExit(f'{final} exists but its unit is not finished; move it away first')
   179	    os.makedirs(final + '.partial', exist_ok=True)
   180	    return final + '.partial'
   240	    p.add_argument('--accept_legacy', action='store_true',
   241	                   help='skip finished units that have no manifest instead of failing')
   242	    a = p.parse_args()
   243	    a.backbone_check = None
   244	    if a.pixel_diagnostics and not a.diagnostics:
   245	        p.error('--pixel_diagnostics needs --diagnostics')
   246	    if a.diagnostics and any(n != 1 for n in a.n_steps):
   247	        # with r = t_next > 0 the model's output is not a clean-latent estimate, so the correction
   248	        # statistics against the GT would be mislabelled: diagnostics are one-step only
   249	        p.error('--diagnostics needs --n_steps 1')
   250	    if any(s < 0 for s in a.seeds):
   251	        p.error(f'--seeds must be >= 0, got {a.seeds}')
   252	    if a.nr_extra_seed is None:
   253	        a.nr_extra_seed = a.seeds[0]
   254	    elif a.nr_extra_seed != -1 and a.nr_extra_seed not in a.seeds:
   255	        p.error(f'--nr_extra_seed {a.nr_extra_seed} is not in --seeds {a.seeds}')
   256	    return a
   257	
   258	
   259	def run_config(pipe, metrics, a, tag, dataset, pairs, scale, seed, n_steps, n_loops, cfs, manifests):
   260	    out_base = os.path.join(a.out_dir, tag, dataset)
   261	    names = {cf: unit_name(seed, n_steps, n_loops, cf, a.limit) for cf in cfs}
   262	    metric_names = EVERY_SEED + (FIRST_SEED_ONLY if seed == a.nr_extra_seed else [])
   263	    rows = {cf: [] for cf in cfs}
   264	    diag_recs = []
   265	    export_dir = {cf: start_export(out_base, names[cf]) for cf in cfs} if (a.export_images and seed == 0) else None
   266	    t_model, t_model_warm, peak = 0.0, 0.0, 0
   267	    resident = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
   268	    for b0 in range(0, len(pairs), a.batch_size):
   269	        batch = pairs[b0:b0 + a.batch_size]
   270	        idx = list(range(b0, b0 + len(batch)))
   271	        if torch.cuda.is_available():
   272	            torch.cuda.synchronize()
   273	            torch.cuda.reset_peak_memory_stats()
   274	        t0 = time.perf_counter()
   275	        inputs = pipe.load_inputs([p[1] for p in batch], scale)
   276	        lq_latent, z_fea = pipe.encode(inputs)
   277	        noise = batch_noise(seed, idx, lq_latent.shape[1:])
   278	        latent, diag = pipe.sample(lq_latent, z_fea, noise, n_steps, n_loops, a.diagnostics)
   279	        sr_u8 = to_uint8(pipe.decode(latent))
   280	        if torch.cuda.is_available():
   281	            torch.cuda.synchronize()
   282	            peak = max(peak, torch.cuda.max_memory_allocated())
   283	        dt = time.perf_counter() - t0
   284	        t_model += dt
   285	        if b0 > 0:
   286	            t_model_warm += dt
   287	        hq_u8 = [np.asarray(Image.open(p[2]).convert('RGB')) for p in batch]
   288	        recs = diagnostic_records(pipe, a, dataset, batch, idx, diag, hq_u8) if diag else None
   289	        if recs:
   290	            diag_recs.extend(recs)
   291	        for cf in cfs:
   292	            fixed = [color_fix(sr, inp, cf) for sr, inp in zip(sr_u8, inputs)]
   293	            assert all(f.shape == h.shape for f, h in zip(fixed, hq_u8)), 'SR/HQ size mismatch'
   294	            sc = metrics(fixed, hq_u8, metric_names)
   295	            for m in metric_names:
   296	                check_finite(f'{cf}/{m}', sc[m])
   297	            for k, (stem, _, _) in enumerate(batch):
   298	                rows[cf].append({'index': idx[k], 'stem': stem, **{m: sc[m][k] for m in metric_names},
   299	                                 **(recs[k] if recs else {})})
   300	                if export_dir:
   301	                    Image.fromarray(fixed[k]).save(os.path.join(export_dir[cf], stem + '.png'))
   302	                if seed == 0 and idx[k] < a.save_images:
   303	                    d = os.path.join(out_base, names[cf] + '_images')
   304	                    os.makedirs(d, exist_ok=True)
   305	                    Image.fromarray(fixed[k]).save(os.path.join(d, stem + '.png'))
   306	        print(f'[{tag}/{dataset}/seed{seed}/steps{n_steps}/loops{n_loops}] '
   307	              f'{b0 + len(batch)}/{len(pairs)}', flush=True)
   308	
   309	    n = len(pairs)
   310	    n_warm = n - min(a.batch_size, n)
   311	    for cf in cfs:
   312	        summary = {
   313	            'tag': tag, 'dataset': dataset, 'seed': seed, 'n_steps': n_steps, 'n_loops': n_loops,
   314	            'color_fix': cf, 'n_images': n, 'limit': a.limit,
   315	            'weights': pipe.weight_path, 'model_loop_kwargs': pipe.model.loop_kwargs,
   316	            'shared_sampler': pipe.shared_sampler and not (a.diagnostics and n_loops > 1),
   317	            'metrics': {m: mean([r[m] for r in rows[cf]]) for m in metric_names},
   318	            'sec_per_image': t_model / n,
   319	            'sec_per_image_excl_first_batch': (t_model_warm / n_warm) if n_warm else None,
   320	            'peak_gpu_mem_gb': peak / 2**30, 'resident_gpu_mem_gb_before_unit': resident / 2**30,
   321	            'timing_scope': 'LQ load + resize + VAE encode + DINOv2 + sampling + decode + quantise; '
   322	                            'excludes colour fix and metrics; peak memory includes resident metric nets',
   323	            'transformer_passes_per_image': n_steps * n_loops,
   324	            'timing_includes_diagnostics': bool(diag_recs),
   325	            'batch_size': a.batch_size, 'noise': NOISE_DOC.strip(),
   326	            'torch': torch.__version__, 'manifest': manifests[cf],
   327	        }
   328	        if diag_recs:
   329	            summary['diagnostics'] = mean_structure([{k: v for k, v in r.items() if k != 'pixel'}
   330	                                                     for r in diag_recs])
   331	            pix = [r['pixel'] for r in diag_recs if 'pixel' in r]
   332	            if pix:
   333	                summary['diagnostics']['pixel'] = mean_structure(pix)
   334	        os.makedirs(out_base, exist_ok=True)
   335	        if export_dir:
   336	            summary['export'] = check_export(export_dir[cf], dataset, [p[0] for p in pairs])
   337	        atomic_write(os.path.join(out_base, names[cf] + '.jsonl'),
   338	                     ''.join(json.dumps(r, allow_nan=False) + '\n' for r in rows[cf]))
   339	        atomic_write(os.path.join(out_base, names[cf] + '.summary.json'),
   340	                     json.dumps(summary, indent=1, allow_nan=False))
   341	        if export_dir:
   342	            finish_export(summary['export'])  # last: a finished export always has its summary and hash
   343	        print(f'DONE {tag}/{dataset}/{names[cf]}: ' +
   344	              ' '.join(f'{m}={v:.4f}' for m, v in summary['metrics'].items()), flush=True)
   345	
   346	
   347	def main():
   348	    a = parse()
   349	    weight_path, args_json, tag = resolve_checkpoint(a.ckpt, a.step, a.weights)
   350	    tag = a.tag or tag
   351	    if a.assert_same_backbone:
   352	        control_path = resolve_checkpoint(a.assert_same_backbone, a.backbone_step, a.backbone_weights)[0]
   353	        a.backbone_check = backbone_check(weight_path, control_path)  # raises on any difference
   354	        print(f'backbone identical to {control_path}: {a.backbone_check["n_tensors"]} tensors')
   355	    pipe = None
   356	    metrics = None
   357	    for dataset in a.datasets:
   358	        pairs, scale = dataset_pairs(dataset)
   359	        if a.limit:
   360	            pairs = pairs[:a.limit]
   361	        out_base = os.path.join(a.out_dir, tag, dataset)
   362	        for seed in a.seeds:
   363	            for n_steps in a.n_steps:
   364	                for n_loops in a.n_loops:
   365	                    manifests = {cf: unit_manifest(a, weight_path, args_json, dataset, pairs, scale,
   366	                                                   seed, n_steps, n_loops, cf) for cf in a.color_fix}
   367	                    cfs = [cf for cf in a.color_fix
   368	                           if not unit_done(out_base, unit_name(seed, n_steps, n_loops, cf, a.limit),
   369	                                            manifests[cf], a.accept_legacy)]
   370	                    if not cfs:
   371	                        print(f'skip (done): {tag}/{dataset} seed{seed} steps{n_steps} loops{n_loops}')
   372	                        continue
   373	                    if pipe is None:
   374	                        pipe = Pipeline(weight_path, args_json, a.device)
   375	                        pipe.weight_path = weight_path
   376	                        if any(L > 1 for L in a.n_loops) and not pipe.model.is_looped:
   377	                            raise SystemExit(f'n_loops > 1 requested but {weight_path} has no loop '
   378	                                             f'feedback module (loop_fuse.*/loop_embed.*)')
   379	                        metrics = Metrics(EVERY_SEED + FIRST_SEED_ONLY, a.device)
   380	                    run_config(pipe, metrics, a, tag, dataset, pairs, scale, seed, n_steps, n_loops, cfs,
   381	                               manifests)
   382	
   383	
   384	if __name__ == '__main__':
   385	    main()

exec
/bin/bash -lc "git show 6d6e49b:eval_looped.py | nl -ba | sed -n '170,235p' && git show 6d6e49b:looped_eval/tair/bezier.py | nl -ba && git show 6d6e49b:looped_eval/tair/abcnet_regions.py | nl -ba | sed -n '1,260p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   170	    return recs
   171	
   172	
   173	def start_export(out_base, name):
   174	    """Export directory for a unit's full image set, written as <name>_export.partial and renamed when
   175	    complete, so an interrupted export never looks finished."""
   176	    final = os.path.join(out_base, name + '_export')
   177	    if os.path.exists(final):
   178	        raise SystemExit(f'{final} exists but its unit is not finished; move it away first')
   179	    os.makedirs(final + '.partial', exist_ok=True)
   180	    return final + '.partial'
   181	
   182	
   183	def check_export(partial, dataset, stems):
   184	    """Checks the exported names against what the TAIR coco json lists (all of them for a full unit,
   185	    a subset with --limit) and returns the export record stored in the unit summary: final directory,
   186	    image count and content hash (looped_eval.ocr_tair.image_dir_fingerprint). The OCR runners verify
   187	    this hash before scoring."""
   188	    have = sorted(os.listdir(partial))
   189	    assert have == sorted(s + '.png' for s in stems), f'{partial}: unexpected export contents'
   190	    if dataset in TAIR_DATASETS:
   191	        expected = expected_files(dataset)
   192	        assert set(have) <= set(expected), f'{partial}: names not in the TAIR coco json'
   193	        assert len(stems) < len(expected) or have == expected, f'{partial}: export incomplete vs coco json'
   194	    return {'dir': partial[:-len('.partial')], 'n_images': len(have), 'sha256': image_dir_fingerprint(partial, have)}
   195	
   196	
   197	def finish_export(export):
   198	    """Renames <dir>.partial into place: done AFTER the unit summary (with the hash) is written. If the
   199	    process dies in between, the next run finishes the rename (see unit_done)."""
   200	    os.replace(export['dir'] + '.partial', export['dir'])
   201	    return export['dir']
   202	
   203	
   204	def mean(xs):
   205	    return float(np.mean(xs)) if len(xs) else None
   206	
   207	
   208	def parse():
   209	    p = argparse.ArgumentParser()
   210	    p.add_argument('--ckpt', required=True, help='released ckpt dir or a training run dir')
   211	    p.add_argument('--step', type=int, default=None, help='checkpoint step (run dirs only)')
   212	    p.add_argument('--weights', choices=['ema', 'raw'], default='ema')
   213	    p.add_argument('--tag', default=None, help='override the checkpoint tag used in output paths')
   214	    p.add_argument('--datasets', nargs='+', default=['realsr', 'screensr'], choices=sorted(DATASETS))
   215	    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
   216	    p.add_argument('--n_steps', nargs='+', type=int, default=[1])
   217	    p.add_argument('--n_loops', nargs='+', type=int, default=[1])
   218	    p.add_argument('--color_fix', nargs='+', default=['adain'], choices=COLOR_FIXES,
   219	                   help='adain is the locked protocol (plan 11.4, stage 0 item 1)')
   220	    p.add_argument('--out_dir', default='/mnt/sdf/hyunbin/LoopedVOSR/eval')
   221	    p.add_argument('--batch_size', type=int, default=8)
   222	    p.add_argument('--device', default='cuda')
   223	    p.add_argument('--save_images', type=int, default=16, help='save first N outputs per unit (seed 0 only)')
   224	    p.add_argument('--export_images', action='store_true',
   225	                   help='seed 0 only: write ALL outputs of each unit as PNG, named as the TAIR ground-truth coco '
   226	                        'json expects (<stem>.png), into <unit>_export/ (for looped_eval.ocr_tair)')
   227	    p.add_argument('--nr_extra_seed', type=int, default=None,
   228	                   help='NIQE and MANIQA are computed only for this seed; default: first of --seeds; '
   229	                        '-1: never; any other value must be in --seeds')
   230	    p.add_argument('--diagnostics', action='store_true',
   231	                   help='looped ckpts, n_loops > 1: per-pass change, latent correction stats vs the GT latent, '
   232	                        'feedback/anchor ratio (looped_eval.mech)')
   233	    p.add_argument('--pixel_diagnostics', type=int, default=0,
   234	                   help='with --diagnostics: decoded pixel-space correction stats for the first N images')
   235	    p.add_argument('--assert_same_backbone', default=None, metavar='CONTROL_CKPT',
     1	"""Ground-truth polygon -> ABCNet v2 Bezier proposal (pure numpy, Python 3.8; used inside abcnet_tair).
     2	
     3	ABCNet v2 represents a text instance by 8 control points (16 numbers): a cubic Bezier for the top edge
     4	in reading direction (points 0-3), then a cubic for the bottom edge stored in REVERSE (points 4-7 run
     5	from the reading end back to the start). Evidence: BezierAlign (adet/layers/csrc/BezierAlign/
     6	BezierAlign_cpu.cpp, forward) reads p0..p3 from rois[1..8] and p4..p7 from rois[15,16], [13,14],
     7	[11,12], [9,10], i.e. it reverses the stored bottom curve, then samples x(u, v) = (1 - v) * top(u) +
     8	v * bottom(u) with u along the reading direction and v from top (0) to bottom (1).
     9	
    10	Our annotations use the same layout: 16 points, 8 along the top in reading direction then 8 along the
    11	bottom in reverse. So the top cubic is fitted to points 0-7 and the bottom cubic to points 8-15 in
    12	their stored order; no reordering is needed. A polygon listed the other way round (negative shoelace
    13	area in image coordinates, y down) is reversed first; none of the 2206 SA-Text or 1857 Real-Text
    14	polygons needs it. Fitting: least squares on the Bernstein basis (end points free), starting from
    15	chord-length parameters and refined by re-projecting the points onto the curve (fit_cubic).
    16	"""
    17	import numpy as np
    18	
    19	
    20	def signed_area(points):
    21	    p = np.asarray(points, dtype=np.float64)
    22	    x, y = p[:, 0], p[:, 1]
    23	    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    24	
    25	
    26	def chord_params(points):
    27	    p = np.asarray(points, dtype=np.float64)
    28	    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    29	    return d / d[-1] if d[-1] > 0 else np.linspace(0.0, 1.0, len(p))
    30	
    31	
    32	def bernstein(t):
    33	    t = np.asarray(t, dtype=np.float64)[:, None]
    34	    return np.concatenate([(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t ** 2 * (1 - t), t ** 3], axis=1)
    35	
    36	
    37	def fit_cubic(points, iters=5, grid=512):
    38	    """Least-squares cubic Bezier through ordered points: (4, 2) control points. Starts from chord-length
    39	    parameters, then re-parameterises each inner point to its nearest point on the current curve
    40	    (kept monotone; end points stay at 0 and 1) and refits, `iters` times."""
    41	    p = np.asarray(points, dtype=np.float64)
    42	    t = chord_params(p)
    43	    ctrl, _, _, _ = np.linalg.lstsq(bernstein(t), p, rcond=None)
    44	    tg = np.linspace(0.0, 1.0, grid)
    45	    for _ in range(iters):
    46	        curve = eval_cubic(ctrl, tg)
    47	        t = tg[np.argmin(np.linalg.norm(p[:, None] - curve[None], axis=2), axis=1)]
    48	        t[0], t[-1] = 0.0, 1.0
    49	        t = np.maximum.accumulate(t)
    50	        ctrl, _, _, _ = np.linalg.lstsq(bernstein(t), p, rcond=None)
    51	    return ctrl, t
    52	
    53	
    54	def eval_cubic(ctrl, t):
    55	    return bernstein(t) @ np.asarray(ctrl, dtype=np.float64)
    56	
    57	
    58	def polygon_to_bezier(polygon):
    59	    """16-point polygon -> (16,) ABCNet bezier [top p0..p3, bottom stored reading-end first], plus info:
    60	    {'reversed': bool, 'fit_rms': rms distance of the polygon points to their fitted curves,
    61	     'vertical': top chord steeper than 45 degrees}."""
    62	    p = np.asarray(polygon, dtype=np.float64)
    63	    if p.shape != (16, 2) or not np.isfinite(p).all():
    64	        raise ValueError(f'expected a 16-point polygon of finite coordinates, got shape {p.shape}')
    65	    if signed_area(p) == 0:
    66	        raise ValueError('polygon has zero area')
    67	    reversed_ = signed_area(p) < 0
    68	    if reversed_:
    69	        p = p[::-1]
    70	    top, bottom = p[:8], p[8:]
    71	    (ct, tt), (cb, tb) = fit_cubic(top), fit_cubic(bottom)
    72	    res = np.concatenate([eval_cubic(ct, tt) - top, eval_cubic(cb, tb) - bottom])
    73	    chord = top[-1] - top[0]
    74	    info = {'reversed': bool(reversed_), 'fit_rms': float(np.sqrt((res ** 2).sum(1).mean())),
    75	            'vertical': bool(abs(chord[1]) > abs(chord[0]))}
    76	    return np.concatenate([ct, cb]).reshape(16), info
    77	
    78	
    79	def scale_bezier(bezier, sx, sy):
    80	    """Map control points from image coordinates to the network input (test-time resize factors)."""
    81	    b = np.asarray(bezier, dtype=np.float64).reshape(8, 2).copy()
    82	    b[:, 0] *= sx
    83	    b[:, 1] *= sy
    84	    return b.reshape(16)
     1	"""ABCNet v2's own recogniser driven by ground-truth text regions (runs INSIDE the abcnet_tair env).
     2	
     3	Started like launch.py: `<abcnet_tair python> -I abcnet_regions.py ...` from a private working directory,
     4	with the same process-local path translation and no bytecode. Steps:
     5	  1. Build the protocol's model from its config and checkpoint (their tools/train_net.py: setup,
     6	     Trainer.build_model, AdetCheckpointer), eval mode.
     7	  2. Read the exported images through the protocol's own test loader (Trainer.build_test_loader on the
     8	     runtime-registered dataset), so the images reach the network exactly as in the protocol:
     9	     detectron2 DatasetMapper(is_train=False), BGR, ResizeShortestEdge(MIN_SIZE_TEST=1000,
    10	     MAX_SIZE_TEST=1824) from configs/BAText/Base-BAText.yaml -> 512 x 512 becomes 1000 x 1000;
    11	     model.preprocess_image normalises and pads bottom/right to the backbone's size divisibility
    12	     (ImageList.from_tensors), which does not move coordinates.
    13	  3. For each ground-truth instance (our annotation file, instance i = protocol gt_idx i), fit the
    14	     Bezier control points (bezier.py), scale them by (input width / 512, input height / 512) taken
    15	     from the loaded tensor, and pass them as the proposals' `top_feat`.
    16	  4. Run model.backbone and model.roi_heads (TextHead.forward, inference branch: coordconv mask head,
    17	     BezierAlign pooler, tower, attention recogniser) with those proposals.
    18	  5. Decode each instance's `recs` with the protocol's own TextEvaluator.decode (96-character set,
    19	     index 95 -> '口', 96 = end/pad skipped, the whole 25-step sequence kept, exactly as in the
    20	     protocol's text_results.json; the ABCNet v2 evaluator does not strip non-ASCII).
    21	     Confidence: the protocol has none for a given region (its score is the detector's). We record
    22	     the geometric mean of the decoder's per-step max probability over the steps up to and including
    23	     the first end token (log-probabilities captured by a forward hook on the attention decoder).
    24	Writes one JSON line per instance: stem, gt_idx, gt_text, polygon (as read from the annotations), pred,
    25	confidence, rec (indices), bezier (network-input coordinates), fit_rms, vertical, reversed.
    26	Python 3.8 compatible.
    27	"""
    28	import argparse
    29	import importlib.util
    30	import json
    31	import math
    32	import os
    33	import sys
    34	
    35	sys.dont_write_bytecode = True
    36	HERE = os.path.dirname(os.path.abspath(__file__))
    37	
    38	
    39	def _load(name):
    40	    """Our helper modules, loaded by path so nothing is added to sys.path (no shadowing)."""
    41	    spec = importlib.util.spec_from_file_location('lvosr_' + name, os.path.join(HERE, name + '.py'))
    42	    mod = importlib.util.module_from_spec(spec)
    43	    spec.loader.exec_module(mod)
    44	    return mod
    45	
    46	
    47	EOS = 96  # MODEL.BATEXT.VOC_SIZE: end/pad index of the attention decoder (output size VOC_SIZE + 1)
    48	
    49	
    50	def confidence(logp_steps, eos=EOS):
    51	    """Geometric mean of the per-step max probability up to and including the first end token.
    52	    logp_steps: list of per-step lists of log-probabilities (one vector per step)."""
    53	    tot, n = 0.0, 0
    54	    for lp in logp_steps:
    55	        k = max(range(len(lp)), key=lambda i: lp[i])
    56	        tot += lp[k]
    57	        n += 1
    58	        if k == eos:
    59	            break
    60	    return math.exp(tot / n) if n else 0.0
    61	
    62	
    63	def syncbn_to_bn(module):
    64	    """CPU only: SyncBatchNorm refuses CPU tensors even in eval mode. In eval mode both compute
    65	    batch_norm with the running statistics, so swapping in BatchNorm2d with the same parameters and
    66	    buffers leaves the outputs unchanged."""
    67	    import torch
    68	    for name, child in module.named_children():
    69	        if isinstance(child, torch.nn.SyncBatchNorm):
    70	            bn = torch.nn.BatchNorm2d(child.num_features, child.eps, child.momentum, child.affine,
    71	                                      child.track_running_stats)
    72	            bn.load_state_dict(child.state_dict())
    73	            bn.eval()
    74	            setattr(module, name, bn)
    75	        else:
    76	            syncbn_to_bn(child)
    77	    return module
    78	
    79	
    80	def main():
    81	    p = argparse.ArgumentParser()
    82	    for k in ('repo', 'config', 'weights', 'name', 'coco_json', 'image_root', 'annotations', 'output_dir', 'out'):
    83	        p.add_argument('--' + k, required=True)
    84	    p.add_argument('--remap', default=None, metavar='OLD=NEW')
    85	    p.add_argument('--device', default='cuda')
    86	    p.add_argument('--limit', type=int, default=None, help='first N images only (smoke)')
    87	    p.add_argument('--dump_fixture', default=None, help='write rec indices + per-step log-probs (tests)')
    88	    a = p.parse_args()
    89	    launch = _load('launch')
    90	    bez = _load('bezier')
    91	    if a.remap:
    92	        old, new = a.remap.split('=', 1)
    93	        launch.install_remap(old, new)
    94	    sys.path.insert(0, a.repo)
    95	    assert os.path.realpath(os.getcwd()) != os.path.realpath(a.repo), 'run from a private working directory'
    96	
    97	    spec = importlib.util.spec_from_file_location('tair_train_net', os.path.join(a.repo, 'tools', 'train_net.py'))
    98	    tn = importlib.util.module_from_spec(spec)
    99	    spec.loader.exec_module(tn)
   100	    import torch
   101	    import adet
   102	    from adet.checkpoint import AdetCheckpointer
   103	    from adet.data.builtin import metadata_text
   104	    from adet.data.datasets.text import register_text_instances
   105	    from adet.evaluation.text_evaluation_all import TextEvaluator
   106	    from detectron2.engine import default_argument_parser
   107	    from detectron2.structures import Instances
   108	    assert os.path.realpath(adet.__file__).startswith(os.path.realpath(a.repo))
   109	    register_text_instances(a.name, metadata_text, a.coco_json, a.image_root)
   110	    args = default_argument_parser().parse_args(
   111	        ['--eval-only', '--config-file', a.config, 'DATASETS.TEST', "('%s',)" % a.name,
   112	         'MODEL.WEIGHTS', a.weights, 'OUTPUT_DIR', a.output_dir, 'MODEL.DEVICE', a.device])
   113	    cfg = tn.setup(args)
   114	    assert cfg.MODEL.BATEXT.VOC_SIZE == EOS and cfg.MODEL.BATEXT.USE_AET, 'unexpected recogniser config'
   115	    model = tn.Trainer.build_model(cfg)
   116	    AdetCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(cfg.MODEL.WEIGHTS, resume=False)
   117	    model.eval()
   118	    if a.device == 'cpu':
   119	        syncbn_to_bn(model)
   120	    evaluator = TextEvaluator(a.name, cfg, False, a.output_dir)  # for its decode() only
   121	
   122	    steps = []
   123	    model.roi_heads.recognizer.attention.register_forward_hook(
   124	        lambda m, inp, out: steps.append(out[0].detach().float().cpu()))
   125	
   126	    with open(a.annotations) as f:
   127	        ann = json.load(f)
   128	    loader = tn.Trainer.build_test_loader(cfg, a.name)
   129	    fixture = []
   130	    n_img = 0
   131	    with open(a.out + '.tmp', 'w') as fout, torch.no_grad():
   132	        for batch in loader:
   133	            assert len(batch) == 1
   134	            inp = batch[0]
   135	            stem = inp['image_id']
   136	            inst = [t for k, v in ann[stem].items() if isinstance(v, dict) for t in v.get('text_instances', [])]
   137	            _, H, W = inp['image'].shape
   138	            sx, sy = W / float(inp['width']), H / float(inp['height'])
   139	            fitted = [bez.polygon_to_bezier(t['polygon']) for t in inst]
   140	            top = torch.tensor([bez.scale_bezier(b, sx, sy) for b, _ in fitted], dtype=torch.float32,
   141	                               device=model.device)
   142	            images = model.preprocess_image(batch)
   143	            features = model.backbone(images.tensor)
   144	            prop = Instances(images.image_sizes[0])
   145	            prop.top_feat = top
   146	            del steps[:]
   147	            results, _ = model.roi_heads(images, features, [prop], None)
   148	            recs = results[0].recs.cpu()
   149	            assert recs.shape[0] == len(inst) and len(steps) == recs.shape[1], (recs.shape, len(steps))
   150	            lp = torch.stack(steps, 0)  # (25 steps, N, 97)
   151	            assert torch.equal(lp.argmax(-1).t().to(recs.dtype), recs), 'hooked log-probs disagree with recs'
   152	            for i, (t, (b, info)) in enumerate(zip(inst, fitted)):
   153	                row = {'stem': stem, 'gt_idx': i, 'gt_text': t['text'], 'polygon': t['polygon'],
   154	                       'pred': evaluator.decode(recs[i]),
   155	                       'confidence': confidence(lp[:, i].tolist()), 'rec': [int(c) for c in recs[i]],
   156	                       'bezier': [float(v) for v in top[i].cpu()], 'scale': [sx, sy], **info}
   157	                fout.write(json.dumps(row, ensure_ascii=False) + '\n')
   158	                if a.dump_fixture and len(fixture) < 8:
   159	                    fixture.append({'rec': row['rec'], 'logp': lp[:, i].tolist(), 'pred': row['pred'],
   160	                                    'confidence': row['confidence']})
   161	            n_img += 1
   162	            if a.limit and n_img >= a.limit:
   163	                break
   164	    os.replace(a.out + '.tmp', a.out)
   165	    if a.dump_fixture:
   166	        with open(a.dump_fixture, 'w') as f:
   167	            json.dump({'ctlabels': evaluator.CTLABELS, 'voc_size': evaluator.voc_size, 'items': fixture}, f)
   168	    print('ABCNET_REGIONS_DONE images=%d out=%s' % (n_img, a.out), flush=True)
   169	
   170	
   171	if __name__ == '__main__':
   172	    main()

exec
/bin/bash -lc 'git diff --name-only 6d6e49b -- && git diff --cached --name-only && find /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details -name summary.csv -print | head -20 && find /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details -name summary.csv -print | head -20' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 118ms:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv2/v1_baseline/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv2/conf_threshold/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv2/static/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv2/always_accept/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv2/agentctx/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/e6w_w8/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/e6w_w5/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/e6w_w0/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/e6b_v0/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/b2lv3_vlm_global/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/gt_router/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/a2ii_fullest/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/policy_oracle/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/e6w_w7/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/lv3c_agentctx/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/ceiling_oracle/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/v1_baseline/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/a2i_tsmseed/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/conf_threshold/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/static/summary.csv
find: ‘standard output’: Broken pipe
find: write error
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv2/v1_baseline/lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv2/v1_baseline/non_lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv2/conf_threshold/lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv2/conf_threshold/non_lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv2/static/lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv2/static/non_lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv2/always_accept/lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv2/always_accept/non_lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv2/agentctx/lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv2/agentctx/non_lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv3/b2lv3_vlm_global/lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv3/b2lv3_vlm_global/non_lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv3/gt_router/lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv3/gt_router/non_lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv3/policy_oracle/lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv3/policy_oracle/non_lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv3/lv3c_agentctx/lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv3/lv3c_agentctx/non_lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv3/ceiling_oracle/lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv3/ceiling_oracle/non_lexicon/summary.csv
find: ‘standard output’: Broken pipe
find: write error

exec
/bin/bash -lc 'rg -n "/mnt/nvme1n1/hyunbin/TAIR_eval/(TESTR|ABCNetv2).*|recomputed|real existing" project/reviews/gate2_ocr_r1_out.md | tail -100' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
8130:/bin/bash -lc "nl -ba /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/lexicon_procesor.py | sed -n '1,190p'; sed -n '/copypaste:/p' /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1/v1_baseline/log.txt 2>/dev/null | tail -12 || true; find /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs -type f -name log.txt | head -1" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
8316:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/real_benchmark_default/a1s43_agentctx/log.txt
8321:/bin/bash -lc 'for f in /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/Base-SAM_text_test-Polygon.yaml /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/Base-SAM_text_test.yaml; do echo FILE:$f; nl -ba "$f"; done; rg -n "CUSTOM_DICT|LEXICON_TYPE|WEIGHTED_EDIT_DIST|TEST:|AUG:|INPUT:|MIN_SIZE_TEST|MAX_SIZE_TEST" /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/Base-TESTR.yaml /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/Base-BAText.yaml' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
8323:FILE:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/Base-SAM_text_test-Polygon.yaml
8346:FILE:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/Base-SAM_text_test.yaml
8363:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/Base-BAText.yaml:17:    INFERENCE_TH_TEST: 0.45
8364:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/Base-BAText.yaml:24:INPUT:
8365:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/Base-BAText.yaml:28:  MIN_SIZE_TEST: 1000
8366:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/Base-BAText.yaml:29:  MAX_SIZE_TEST: 1824
8367:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/Base-TESTR.yaml:13:    INFERENCE_TH_TEST: 0.45
8368:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/Base-TESTR.yaml:25:INPUT:
8369:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/Base-TESTR.yaml:29:  MIN_SIZE_TEST: 1600
8370:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/Base-TESTR.yaml:30:  MAX_SIZE_TEST: 1824
8371:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/Base-SAM_text_test-Polygon.yaml:16:  TEST: ("sam_text_test",)   # Replace with your registered test dataset name
8372:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/Base-SAM_text_test-Polygon.yaml:18:TEST:
8373:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/Base-SAM_text_test-Polygon.yaml:20:  LEXICON_TYPE: 1 # Value doesn't matter if USE_LEXICON is False
8374:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText.yaml:15:    INFERENCE_TH_TEST: 0.4 # Confidence threshold for predictions, tune as needed
8375:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText.yaml:39:TEST:
8376:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon.yaml:15:    INFERENCE_TH_TEST: 0.4 # Confidence threshold for predictions, tune as needed
8377:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon.yaml:39:TEST:
8378:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml:15:    INFERENCE_TH_TEST: 0.4 # Confidence threshold for predictions, tune as needed
8379:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml:39:TEST:
8380:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText.yaml:36:    # POOLER_RESOLUTION, NUM_CHARS, VOC_SIZE, CUSTOM_DICT are inherited from Base-SAM_text_test.yaml (and its base)
8381:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText.yaml:47:TEST:
8382:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml:38:    # POOLER_RESOLUTION, NUM_CHARS, VOC_SIZE, CUSTOM_DICT are inherited from Base-SAM_text_test.yaml (and its base)
8383:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml:49:TEST:
8384:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml:53:#     EVAL_TYPE: 1 # Align this with LEXICON_TYPE for consistency if sort_detection uses it
8385:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml:54:#     # ... VOC_SIZE, CUSTOM_DICT as needed for the checkpoint ...
8386:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/Base-SAM_text_test.yaml:4:  # VOC_SIZE and CUSTOM_DICT will be inherited from Base-BAText.yaml (VOC_SIZE: 96, no CUSTOM_DICT)
8387:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/Base-SAM_text_test.yaml:9:  #   CUSTOM_DICT: "path/to/corresponding_ctlabels.pkl" # If VOC_SIZE is not 96
8388:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/Base-SAM_text_test.yaml:12:    INFERENCE_TH_TEST: 0.45 # Tune this threshold for SAM_text_test. Default in Base-BAText is 0.45
8389:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/Base-SAM_text_test.yaml:16:  TEST: ("sam_text_test",)   # Default test set is the original SAM_text_test
8390:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_PretrainEval.yaml:36:    # POOLER_RESOLUTION, NUM_CHARS, VOC_SIZE, CUSTOM_DICT are inherited from Base-SAM_text_test.yaml (and its base)
8391:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_PretrainEval.yaml:47:TEST:
9186:for SPEC in '"'testr samtext_lv1 /mnt/nvme1n1/unit_dataset/satext/test /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR /home/cvlab20/anaconda3/envs/TESTR_tair/bin/python /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/totaltext_testr_R_50_polygon.pth /mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json' 'testr real_benchmark /mnt/nvme1n1/unit_dataset/real_text/HQ /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR /home/cvlab20/anaconda3/envs/TESTR_tair/bin/python /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/totaltext_testr_R_50_polygon.pth /mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json' 'abcnet samtext_lv3 /mnt/nvme1n1/unit_dataset/satext/test /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2 /home/cvlab20/anaconda3/envs/abcnet_tair/bin/python /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/model_v2_totaltext.pth /mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json' 'abcnet real_benchmark /mnt/nvme1n1/unit_dataset/real_text/HQ /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2 /home/cvlab20/anaconda3/envs/abcnet_tair/bin/python /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/model_v2_totaltext.pth /mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json'; do
9197:TAIR_LAUNCH adet=/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/__init__.py cwd=/tmp/tair-launch-check.jT3jIl/testr-samtext_lv1/work args=Namespace(config_file='/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml', dist_url='tcp://127.0.0.1:50153', eval_only=True, machine_rank=0, num_gpus=1, num_machines=1, opts=['DATASETS.TEST', "('samtext_lv1__reviewcheck',)", 'MODEL.WEIGHTS', '/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/totaltext_testr_R_50_polygon.pth', 'OUTPUT_DIR', '/tmp/tair-launch-check.jT3jIl/testr-samtext_lv1/d2'], resume=False)
9201:TAIR_CHECK gt_zip=['/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip'] gt_files=[1000] n_images=1000 weights=/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/totaltext_testr_R_50_polygon.pth weights_exist=True
9202:TAIR_LAUNCH adet=/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/__init__.py cwd=/tmp/tair-launch-check.jT3jIl/testr-real_benchmark/work args=Namespace(config_file='/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml', dist_url='tcp://127.0.0.1:50153', eval_only=True, machine_rank=0, num_gpus=1, num_machines=1, opts=['DATASETS.TEST', "('real_benchmark__reviewcheck',)", 'MODEL.WEIGHTS', '/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/totaltext_testr_R_50_polygon.pth', 'OUTPUT_DIR', '/tmp/tair-launch-check.jT3jIl/testr-real_benchmark/d2'], resume=False)
9206:TAIR_CHECK gt_zip=['/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_test.zip'] gt_files=[932] n_images=847 weights=/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/totaltext_testr_R_50_polygon.pth weights_exist=True
9207:TAIR_LAUNCH adet=/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/__init__.py cwd=/tmp/tair-launch-check.jT3jIl/abcnet-samtext_lv3/work args=Namespace(config_file='/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml', resume=False, eval_only=True, num_gpus=1, num_machines=1, machine_rank=0, dist_url='tcp://127.0.0.1:50153', opts=['DATASETS.TEST', "('samtext_lv3__reviewcheck',)", 'MODEL.WEIGHTS', '/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/model_v2_totaltext.pth', 'OUTPUT_DIR', '/tmp/tair-launch-check.jT3jIl/abcnet-samtext_lv3/d2'])
9209:TAIR_CHECK gt_zip=['/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip'] gt_files=[1000] n_images=1000 weights=/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/model_v2_totaltext.pth weights_exist=True
9210:TAIR_LAUNCH adet=/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/__init__.py cwd=/tmp/tair-launch-check.jT3jIl/abcnet-real_benchmark/work args=Namespace(config_file='/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml', resume=False, eval_only=True, num_gpus=1, num_machines=1, machine_rank=0, dist_url='tcp://127.0.0.1:50153', opts=['DATASETS.TEST', "('real_benchmark__reviewcheck',)", 'MODEL.WEIGHTS', '/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/model_v2_totaltext.pth', 'OUTPUT_DIR', '/tmp/tair-launch-check.jT3jIl/abcnet-real_benchmark/d2'])
9212:TAIR_CHECK gt_zip=['/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_oct/dataset_test.zip'] gt_files=[847] n_images=847 weights=/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/model_v2_totaltext.pth weights_exist=True
9216:/bin/bash -lc "find /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details -type f -path '*samtext_lv1*summary.csv' | head -20; find /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs -type f -path '*samtext_lv1*log.txt' | head -20; find /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details -type f -path '*real_benchmark*summary.csv' | head -20" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
9218:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/v1_baseline/lexicon/summary.csv
9219:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/v1_baseline/non_lexicon/summary.csv
9220:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/conf_threshold/lexicon/summary.csv
9221:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/conf_threshold/non_lexicon/summary.csv
9222:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/static/lexicon/summary.csv
9223:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/static/non_lexicon/summary.csv
9224:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/always_accept/lexicon/summary.csv
9225:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/always_accept/non_lexicon/summary.csv
9226:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/agentctx/lexicon/summary.csv
9227:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/agentctx/non_lexicon/summary.csv
9228:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/samtext_lv1_lexicon/wacv27_stage2__FINAL-qwen3vl-prompt__cfg1/lexicon/summary.csv
9229:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/samtext_lv1_lexicon/wacv27_stage2__FINAL-qwen3vl-prompt__cfg1/non_lexicon/summary.csv
9230:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/samtext_lv1/wacv27_stage2__FINAL-qwen3vl-prompt__cfg1/lexicon/summary.csv
9231:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/samtext_lv1/wacv27_stage2__FINAL-qwen3vl-prompt__cfg1/non_lexicon/summary.csv
9232:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/v1_baseline/log.txt
9233:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/conf_threshold/log.txt
9234:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/static/log.txt
9235:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/always_accept/log.txt
9236:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/agentctx/log.txt
9237:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/samtext_lv1_lexicon/wacv27_stage2__FINAL-qwen3vl-prompt__cfg1/log.txt
9238:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/samtext_lv1/wacv27_stage2__FINAL-qwen3vl-prompt__cfg1/log.txt
9239:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/a1s43_agentctx/lexicon/summary.csv
9240:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/a1s43_agentctx/non_lexicon/summary.csv
9241:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/gt_router/lexicon/summary.csv
9242:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/gt_router/non_lexicon/summary.csv
9243:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/b1rt_fullest/lexicon/summary.csv
9244:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/b1rt_fullest/non_lexicon/summary.csv
9245:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/policy_oracle/lexicon/summary.csv
9246:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/policy_oracle/non_lexicon/summary.csv
9247:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/sched_c10-18-32/lexicon/summary.csv
9248:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/sched_c10-18-32/non_lexicon/summary.csv
9249:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/sched_c25/lexicon/summary.csv
9250:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/sched_c25/non_lexicon/summary.csv
9251:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/ceiling_oracle/lexicon/summary.csv
9252:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/ceiling_oracle/non_lexicon/summary.csv
9253:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/v1_baseline/lexicon/summary.csv
9254:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/v1_baseline/non_lexicon/summary.csv
9255:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/conf_threshold/lexicon/summary.csv
9256:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/conf_threshold/non_lexicon/summary.csv
9257:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/e1r_agentctx/lexicon/summary.csv
9258:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/e1r_agentctx/non_lexicon/summary.csv
9266:('testr','satext_lv1','/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv1_non_lexicon/v1_baseline/log.txt','/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/samtext_lv1/v1_baseline/summary.csv','e2e_none'),
9267:('testr','realtext','/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/real_benchmark_non_lexicon/v1_baseline/log.txt','/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/real_benchmark/v1_baseline/summary.csv','e2e_none'),
9268:('abcnet','satext_lv1','/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/v1_baseline/log.txt','/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/v1_baseline/non_lexicon/summary.csv','e2e_none'),
9269:('abcnet','satext_lv1','/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/v1_baseline/log.txt','/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/v1_baseline/lexicon/summary.csv','e2e_full')]
9273: print(sp,ds,mode,'rows',len(rows),'protocol',prot,'recomputed',rec,'rounded_equal',all(round(rec[k],4)==prot[k] for k in prot))
9276:testr satext_lv1 e2e_none rows 1000 protocol {'precision': 0.4147, 'recall': 0.2965, 'hmean': 0.3458} recomputed {'precision': 0.41471147748890297, 'recall': 0.2964641885766092, 'hmean': 0.3457573354480571} rounded_equal True
9277:testr realtext e2e_none rows 932 protocol {'precision': 0.6027, 'recall': 0.467, 'hmean': 0.5263} recomputed {'precision': 0.6026871401151631, 'recall': 0.5072697899838449, 'hmean': 0.5508771929824561} rounded_equal False
9278:abcnet satext_lv1 e2e_none rows 1000 protocol {'precision': 0.3808, 'recall': 0.2933, 'hmean': 0.3314} recomputed {'precision': 0.38081224249558565, 'recall': 0.2932910244786945, 'hmean': 0.33137003841229196} rounded_equal True
9279:abcnet satext_lv1 e2e_full rows 1000 protocol {'precision': 0.4597, 'recall': 0.354, 'hmean': 0.4} recomputed {'precision': 0.45968216597998823, 'recall': 0.3540344514959202, 'hmean': 0.39999999999999997} rounded_equal True
9995:   130	    """Paired F (hmean) difference B - A recomputed from per-image counts of resampled source clusters.
10097:p='/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/samtext_lv1/v1_baseline'
10156:p='/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/samtext_lv1/v1_baseline'
10213:p='/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv1/v1_baseline'
10310:- Real TESTR and ABCNet outputs recomputed exactly to logged four-decimal scores. For TESTR Real-Text, the 932-image protocol gives F=0.5263 while the clearly labelled 847-image restricted result gives F=0.5509.
10420:- Real TESTR and ABCNet outputs recomputed exactly to logged four-decimal scores. For TESTR Real-Text, the 932-image protocol gives F=0.5263 while the clearly labelled 847-image restricted result gives F=0.5509.

exec
/bin/bash -lc "git show --format=fuller --no-patch 6d6e49b && git show 6d6e49b:tests/test_eval_abcnet.py | nl -ba | sed -n '1,280p' && git ls-tree -r --name-only 6d6e49b tests | sort" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
commit 6d6e49bc0481201cc42fc913750f35e7106ae09c
Author:     paulcho98 <paul.hyunbin@gmail.com>
AuthorDate: Sat Dec 12 14:08:52 2026 +0900
Commit:     paulcho98 <paul.hyunbin@gmail.com>
CommitDate: Sat Dec 12 14:08:52 2026 +0900

    OCR review round 1: corpus CER, export hash linkage, pairing checks, lexicon validity, provenance, instance validation
    
    cer is now total edits over total reference characters (the per-instance
    mean is kept as mean_instance_ned). Exports record a content hash in the
    unit summary and both OCR runners verify it before scoring; unfinished
    exports are refused and unlinked directories need an explicit override
    and are marked. Pairing fields are always compared and known identities
    must agree; overrides relax only what they name. e2e_full is omitted when
    the lexicon is missing or empty. Comparisons record both sides'
    provenance and their direction and refuse self- or same-pass
    comparisons. The annotated (image, instance) set, strings and polygons
    are validated on both the spotting and the region paths. Only 16-point
    polygons are accepted.
    
    Not yet reviewed.
     1	"""CPU tests for ABCNet v2 recognition inside ground-truth regions (E3), everything not needing the model.
     2	
     3	tests/fixtures/abcnet_regions/ holds output recorded on CPU inside abcnet_tair (2026-12-12): the region
     4	recogniser run with --device cpu on two SA-Text HQ images (3 instances), and for those instances the
     5	decoder's per-step log-probabilities, recognised indices, decoded strings and confidences.
     6	Run: CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_eval_abcnet.py
     7	"""
     8	import importlib.util
     9	import json
    10	import math
    11	import os
    12	import subprocess
    13	import sys
    14	
    15	import numpy as np
    16	import pytest
    17	import torch
    18	
    19	ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    20	sys.path.insert(0, ROOT)
    21	FIX = os.path.join(ROOT, 'tests', 'fixtures', 'abcnet_regions')
    22	
    23	from looped_eval.tair import bezier as B  # noqa: E402
    24	from looped_eval import ocr_abcnet as OB  # noqa: E402
    25	from looped_eval import ocr_tair as O  # noqa: E402
    26	from looped_eval import text_regions as T  # noqa: E402
    27	
    28	
    29	def _script():
    30	    spec = importlib.util.spec_from_file_location('abcnet_regions', OB.SCRIPT)
    31	    m = importlib.util.module_from_spec(spec)
    32	    spec.loader.exec_module(m)
    33	    return m
    34	
    35	
    36	def _poly(top_fn, bottom_fn, n=8):
    37	    """16-point polygon in our annotation layout: top in reading direction, then bottom reversed."""
    38	    u = np.linspace(0, 1, n)
    39	    top = np.stack([top_fn(x) for x in u])
    40	    bottom = np.stack([bottom_fn(x) for x in u])[::-1]
    41	    return np.concatenate([top, bottom]).tolist()
    42	
    43	
    44	# --------------------------------------------------------------------------- Bezier fitting
    45	
    46	def test_straight_text():
    47	    poly = _poly(lambda u: (100 + 200 * u, 50.0), lambda u: (100 + 200 * u, 80.0))
    48	    b, info = B.polygon_to_bezier(poly)
    49	    c = b.reshape(8, 2)
    50	    assert info['fit_rms'] < 1e-9 and not info['reversed'] and not info['vertical']
    51	    assert np.allclose(c[:4, 1], 50) and np.allclose(c[4:, 1], 80)
    52	    assert np.allclose(c[0], [100, 50]) and np.allclose(c[3], [300, 50])
    53	    # bottom stored from the reading END back to the start (ABCNet layout): BezierAlign reverses it
    54	    assert np.allclose(c[4], [300, 80]) and np.allclose(c[7], [100, 80])
    55	    top_u0, bot_u0 = c[0], c[7]  # what BezierAlign pairs at u = 0 (p0 with stored point 7)
    56	    assert top_u0[0] == pytest.approx(bot_u0[0]) and top_u0[1] < bot_u0[1]
    57	
    58	
    59	def test_curved_text_exact_cubic():
    60	    ctrl_t = np.array([[50, 200], [150, 100], [250, 100], [350, 200]], float)
    61	    ctrl_b = ctrl_t + [0, 40]
    62	    pts_t = B.eval_cubic(ctrl_t, np.linspace(0, 1, 8))
    63	    pts_b = B.eval_cubic(ctrl_b, np.linspace(0, 1, 8))
    64	    poly = np.concatenate([pts_t, pts_b[::-1]])
    65	    b, info = B.polygon_to_bezier(poly)
    66	    # chord-length parameters differ from the generating ones, so the least-squares fit is close, not
    67	    # exact: within 5% of the 40-px text height (ABCNet's own generator makes the same approximation)
    68	    assert info['fit_rms'] < 0.05 * 40
    69	    c = b.reshape(8, 2)
    70	    assert np.allclose(c[0], ctrl_t[0], atol=4) and np.allclose(c[3], ctrl_t[3], atol=4)
    71	    assert np.allclose(c[4], ctrl_b[3], atol=4) and np.allclose(c[7], ctrl_b[0], atol=4)
    72	    # the fitted curves pass close to every annotated point
    73	    top = B.eval_cubic(c[:4], np.linspace(0, 1, 400))
    74	    assert max(np.min(np.linalg.norm(top - p, axis=1)) for p in pts_t) < 2.0
    75	
    76	
    77	def test_reversed_orientation_detected_and_fixed():
    78	    poly = _poly(lambda u: (100 + 200 * u, 50.0 + 20 * u * u), lambda u: (100 + 200 * u, 80.0 + 20 * u * u))
    79	    b0, i0 = B.polygon_to_bezier(poly)
    80	    b1, i1 = B.polygon_to_bezier(poly[::-1])  # listed the other way round: negative area
    81	    assert B.signed_area(poly) > 0 > B.signed_area(poly[::-1])
    82	    assert i1['reversed'] and not i0['reversed'] and np.allclose(b0, b1)
    83	
    84	
    85	def test_vertical_flag_and_errors():
    86	    poly = _poly(lambda u: (100.0, 50 + 200 * u), lambda u: (70.0, 50 + 200 * u))  # reading downwards
    87	    _, info = B.polygon_to_bezier(poly)
    88	    assert info['vertical']
    89	    with pytest.raises(ValueError, match='16-point'):
    90	        B.polygon_to_bezier(poly[:10])
    91	    with pytest.raises(ValueError, match='zero area'):
    92	        B.polygon_to_bezier([[1.0, 1.0]] * 16)
    93	
    94	
    95	def test_scaling_to_network_input():
    96	    b, _ = B.polygon_to_bezier(_poly(lambda u: (10 + 100 * u, 20.0), lambda u: (10 + 100 * u, 40.0)))
    97	    s = B.scale_bezier(b, 1000 / 512, 1000 / 512).reshape(8, 2)
    98	    assert np.allclose(s, b.reshape(8, 2) * 1000 / 512)
    99	    s2 = B.scale_bezier(b, 2.0, 0.5).reshape(8, 2)
   100	    assert np.allclose(s2[:, 0], b.reshape(8, 2)[:, 0] * 2) and np.allclose(s2[:, 1], b.reshape(8, 2)[:, 1] * 0.5)
   101	
   102	
   103	def test_real_polygons_fit_well():
   104	    for ds in ('satext_lv1', 'realtext'):
   105	        rel, rev = [], 0
   106	        for inst in T.load_annotations(ds).values():
   107	            for t in inst:
   108	                _, info = B.polygon_to_bezier(t['polygon'])
   109	                q = np.asarray(t['polygon'])
   110	                rel.append(info['fit_rms'] / np.linalg.norm(q[:8] - q[::-1][:8], axis=1).mean())
   111	                rev += info['reversed']
   112	        assert rev == 0 and np.percentile(rel, 99) < 0.05 and max(rel) < 0.15
   113	
   114	
   115	# --------------------------------------------------------------------------- recorded decoder outputs
   116	
   117	def test_recorded_decoding_and_confidence():
   118	    with open(os.path.join(FIX, 'fixture.json')) as f:
   119	        fx = json.load(f)
   120	    labels, voc = fx['ctlabels'], fx['voc_size']
   121	    assert voc == 96 and len(labels) == 95
   122	    m = _script()
   123	    for it in fx['items']:
   124	        lp = np.asarray(it['logp'])  # (25 steps, 97)
   125	        assert lp.argmax(1).tolist() == it['rec']
   126	        # the protocol's decode: c < 95 -> character, 95 -> '口', 96 (end/pad) skipped, all 25 steps
   127	        s = ''.join(labels[c] if c < voc - 1 else ('口' if c == voc - 1 else '') for c in it['rec'])
   128	        assert s == it['pred']
   129	        assert m.confidence(it['logp']) == pytest.approx(it['confidence'], rel=1e-12)
   130	        k = it['rec'].index(96) + 1
   131	        assert it['confidence'] == pytest.approx(math.exp(lp.max(1)[:k].mean()), rel=1e-12)
   132	
   133	
   134	def test_confidence_definition():
   135	    m = _script()
   136	    lp = [[math.log(0.5)] + [-50.0] * 96, [-50.0] * 96 + [math.log(0.8)], [0.0] + [-50.0] * 96]
   137	    assert m.confidence(lp) == pytest.approx(math.sqrt(0.5 * 0.8))  # stops at the first end token
   138	
   139	
   140	def test_syncbn_swap_is_exact_in_eval():
   141	    m = _script()
   142	    net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1), torch.nn.SyncBatchNorm(4))
   143	    net[1].running_mean.uniform_(-1, 1)
   144	    net[1].running_var.uniform_(0.5, 2)
   145	    net[1].weight.data.uniform_(0.5, 1.5)
   146	    net.eval()
   147	    x = torch.randn(2, 3, 5, 5)
   148	    ref = torch.nn.functional.batch_norm(net[0](x), net[1].running_mean, net[1].running_var, net[1].weight,
   149	                                         net[1].bias, False, 0.0, net[1].eps)
   150	    m.syncbn_to_bn(net)
   151	    assert isinstance(net[1], torch.nn.BatchNorm2d) and torch.equal(net(x), ref)
   152	
   153	
   154	# --------------------------------------------------------------------------- runner and parsing
   155	
   156	def test_collect_recorded_rows():
   157	    rows, summary = OB.collect(os.path.join(FIX, 'regions_hq_2images.jsonl'), 'satext_lv1')
   158	    assert len(rows) == 3 and all(r['correct'] for r in rows) and summary['word_accuracy'] == 1.0
   159	    assert {'height_bin', 'length_bin', 'kind', 'level', 'fit_rms'} <= set(rows[0])
   160	
   161	
   162	def test_collect_rejects_mismatch(tmp_path):
   163	    with open(os.path.join(FIX, 'regions_hq_2images.jsonl')) as f:
   164	        lines = [json.loads(x) for x in f]
   165	    bad = tmp_path / 'r.jsonl'
   166	    bad.write_text(''.join(json.dumps(dict(r, gt_text='X') if i == 0 else r) + '\n' for i, r in enumerate(lines)))
   167	    with pytest.raises(ValueError, match='GT text'):
   168	        OB.collect(str(bad), 'satext_lv1')
   169	    bad.write_text(''.join(json.dumps(r) + '\n' for r in lines[1:]))
   170	    with pytest.raises(ValueError, match='missing'):
   171	        OB.collect(str(bad), 'satext_lv1')
   172	    bad.write_text(''.join(json.dumps(r) + '\n' for r in lines + lines[:1]))
   173	    with pytest.raises(ValueError, match='duplicate'):
   174	        OB.collect(str(bad), 'satext_lv1')
   175	    a, b = lines[0], lines[1]  # two instances of one image: swap their polygons
   176	    bad.write_text(''.join(json.dumps(r) + '\n' for r in [dict(a, polygon=b['polygon']), dict(b, polygon=a['polygon'])]
   177	                           + lines[2:]))
   178	    with pytest.raises(ValueError, match='px from annotation'):
   179	        OB.collect(str(bad), 'satext_lv1')
   180	
   181	
   182	def test_build_command(tmp_path):
   183	    cmd = OB.build_command('realtext', str(tmp_path), str(tmp_path / 'o'), device='cpu', limit=2)
   184	    assert cmd[1] == '-I' and cmd[2] == OB.SCRIPT and cmd[cmd.index('--device') + 1] == 'cpu'
   185	    assert cmd[cmd.index('--annotations') + 1] == T.ANNOTATIONS['realtext']
   186	    assert cmd[cmd.index('--name') + 1].startswith('real_benchmark__lvosr_regions_')
   187	    assert ('--remap' in cmd) == (not os.path.isdir(O.OLD_ROOT))
   188	
   189	
   190	def test_agreement_criteria():
   191	    rows = [{'stem': 's', 'gt_idx': i, 'pred': p, 'correct': c} for i, (p, c) in
   192	            enumerate([('ABC', True), ('XY', False), ('Q', True), ('W', True), ('Z', True)])]
   193	    region = {'dataset': 'satext_lv1', 'images_sha256': 'h', 'rows': rows}
   194	
   195	    def tair(preds, corrects):
   196	        inst = [{'stem': 's', 'gt_idx': i, 'pred': p, 'correct': c, 'outcome': 'missed' if p is None else
   197	                 ('correct' if c else 'wrong_text')} for i, (p, c) in enumerate(zip(preds, corrects))]
   198	        return {'spotter': 'abcnet', 'dataset': 'satext_lv1', 'images_sha256': 'h',
   199	                'modes': {'e2e_none': {'instances': inst}}}
   200	    ok = OB.agreement(region, tair(['abc', 'XY', 'Q', 'W', None], [True, False, True, True, False]))
   201	    assert ok['n_matched'] == 4 and ok['agreement'] == 1.0 and ok['passed']
   202	    bad = OB.agreement(region, tair(['abc', 'XX', 'P', 'V', 'Z'], [True, False, True, True, True]))
   203	    assert bad['agreement'] == pytest.approx(2 / 5) and not bad['passed']
   204	    with pytest.raises(ValueError, match='images_sha256'):
   205	        OB.agreement(dict(region, images_sha256='other'), tair(['a'] * 5, [True] * 5))
   206	
   207	
   208	def test_regions_script_parses_under_env_python():
   209	    py = f'{O.CONDA}/abcnet_tair/bin/python'
   210	    if not os.path.isfile(py):
   211	        pytest.skip('abcnet_tair not present')
   212	    for f in (OB.SCRIPT, os.path.join(os.path.dirname(OB.SCRIPT), 'bezier.py')):
   213	        r = subprocess.run([py, '-I', '-c', 'import ast,sys; ast.parse(open(sys.argv[1]).read())', f],
   214	                           capture_output=True, text=True)
   215	        assert r.returncode == 0, r.stderr
tests/fixtures/abcnet_regions/fixture.json
tests/fixtures/abcnet_regions/regions_hq_2images.jsonl
tests/fixtures/tair/abcnet_samtext_lv1/details/lexicon/sa_827563_crop_0.json
tests/fixtures/tair/abcnet_samtext_lv1/details/lexicon/sa_827622_crop_0.json
tests/fixtures/tair/abcnet_samtext_lv1/details/lexicon/sa_828073_crop_1.json
tests/fixtures/tair/abcnet_samtext_lv1/details/lexicon/summary.csv
tests/fixtures/tair/abcnet_samtext_lv1/details/non_lexicon/sa_827563_crop_0.json
tests/fixtures/tair/abcnet_samtext_lv1/details/non_lexicon/sa_827622_crop_0.json
tests/fixtures/tair/abcnet_samtext_lv1/details/non_lexicon/sa_828073_crop_1.json
tests/fixtures/tair/abcnet_samtext_lv1/details/non_lexicon/summary.csv
tests/fixtures/tair/abcnet_samtext_lv1/run.log
tests/fixtures/tair/testr_samtext_lv1/details/sa_827563_crop_0.json
tests/fixtures/tair/testr_samtext_lv1/details/sa_827622_crop_0.json
tests/fixtures/tair/testr_samtext_lv1/details/sa_828073_crop_1.json
tests/fixtures/tair/testr_samtext_lv1/details/summary.csv
tests/fixtures/tair/testr_samtext_lv1/run.log
tests/gpu_feedback_grad_check.py
tests/gpu_zero_fuse_equiv.py
tests/test_eval_abcnet.py
tests/test_eval_core.py
tests/test_eval_mech.py
tests/test_eval_ocr.py
tests/test_looped.py

codex
The override logic and saved comparison provenance withstand the main adversarial combinations. I did confirm one unresolved completeness gap: if an entire image disappears from both `summary.csv` and the details JSONs, `collect()` shrinks the expected instance universe to the remaining CSV stems, so validation succeeds. I’ll reproduce that against the commit snapshot while running the claimed four-file CPU suite and the real-output replay.
exec
/bin/bash -lc 'review_dir=$(mktemp -d /tmp/loopedvosr-6d6e49b.XXXXXX)
git archive 6d6e49b | tar -x -C "$review_dir"
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TORCHDYNAMO_DISABLE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider --basetemp "$review_dir/.pytest_tmp" tests/test_eval_core.py tests/test_eval_mech.py tests/test_eval_ocr.py tests/test_eval_abcnet.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
codex
The exact-tree suite is still running and has passed its first 52 tests. Static consistency checks show no live consumer still reading the old per-row `cer` or `ned` fields; only two stale docstring descriptions retain those words, which is not a result-path defect.
codex
The long-running evaluator tests are advancing rather than hung; 54 tests have completed without failure. While they run, I’m separately checking the real protocol counts and exact four-decimal agreement, including the special 932-vs-847 Real-Text case.
exec
/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python - <<'PY'
from pathlib import Path
from looped_eval.ocr_common import GT_POINT_TOL, prf, validate_instances
from looped_eval.ocr_tair import expected_files, parse_copypaste, protocol_numbers, read_instances, read_summary_csv, restricted
cases = [
 ('testr','satext_lv1',False,
  Path('/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv1_non_lexicon/v1_baseline/log.txt'),
  Path('/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/samtext_lv1/v1_baseline'),'e2e_none'),
 ('abcnet','satext_lv1',False,
  Path('/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/v1_baseline/log.txt'),
  Path('/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/v1_baseline/non_lexicon'),'e2e_none'),
 ('abcnet','satext_lv1',False,
  Path('/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/v1_baseline/log.txt'),
  Path('/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/v1_baseline/lexicon'),'e2e_full'),
]
for spotter, dataset, lexicon, log_path, details, mode in cases:
    tasks = parse_copypaste(log_path.read_text(errors='replace'))
    logged = protocol_numbers(tasks, spotter, lexicon)[mode]
    per_image = read_summary_csv(details/'summary.csv')
    total = {k:sum(r[k] for r in per_image) for k in ('gt_care','det_care','e2e_correct')}
    p,r,f = prf(total['e2e_correct'], total['det_care'], total['gt_care'])
    recomputed = dict(precision=p, recall=r, hmean=f)
    rows = read_instances(str(details))
    stems = {Path(n).stem for n in expected_files(dataset)}
    validate_instances(rows, dataset, stems, 'gt_points', GT_POINT_TOL)
    print(spotter, mode, 'images',len(per_image),'instances',len(rows),'logged',logged,'recomputed',recomputed,
          'rounded_equal',all(round(recomputed[k],4)==logged[k] for k in logged))
log_path = Path('/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/real_benchmark_non_lexicon/v1_baseline/log.txt')
details = Path('/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/real_benchmark/v1_baseline')
logged = protocol_numbers(parse_copypaste(log_path.read_text(errors='replace')),'testr',False)['e2e_none']
per_image = read_summary_csv(details/'summary.csv')
stems = {Path(n).stem for n in expected_files('realtext')}
rr = restricted(per_image, stems)['e2e']
rows = [x for x in read_instances(str(details)) if x['stem'] in stems]
validate_instances(rows,'realtext',stems,'gt_points',GT_POINT_TOL)
print('testr realtext','protocol_images',len(per_image),'restricted_images',len(stems),'instances',len(rows),
      'logged_protocol',logged,'restricted',rr)
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 782ms:
Traceback (most recent call last):
  File "<stdin>", line 24, in <module>
  File "/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_common.py", line 97, in validate_instances
    from looped_eval.text_regions import instances_for
  File "/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/text_regions.py", line 12, in <module>
    import torch
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/__init__.py", line 2016, in <module>
    from torch import _VF as _VF, functional as functional  # usort: skip
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/functional.py", line 7, in <module>
    import torch.nn.functional as F
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/nn/__init__.py", line 8, in <module>
    from torch.nn.modules import *  # usort: skip # noqa: F403
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/nn/modules/__init__.py", line 1, in <module>
    from .module import Module  # usort: skip
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/nn/modules/module.py", line 29, in <module>
    from torch.utils._python_dispatch import is_traceable_wrapper_subclass
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/__init__.py", line 8, in <module>
    from torch.utils import (
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/data/__init__.py", line 1, in <module>
    from torch.utils.data.dataloader import (
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/data/dataloader.py", line 21, in <module>
    import torch.utils.data.graph_settings
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/data/graph_settings.py", line 8, in <module>
    from torch.utils.data.datapipes.iter.sharding import (
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/data/datapipes/__init__.py", line 1, in <module>
    from torch.utils.data.datapipes import dataframe as dataframe, iter as iter, map as map
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/data/datapipes/dataframe/__init__.py", line 1, in <module>
    from torch.utils.data.datapipes.dataframe.dataframes import (
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/data/datapipes/dataframe/dataframes.py", line 4, in <module>
    from torch.utils.data.datapipes._decorator import functional_datapipe
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/data/datapipes/_decorator.py", line 7, in <module>
    from torch.utils.data.datapipes.datapipe import IterDataPipe, MapDataPipe
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/data/datapipes/datapipe.py", line 16, in <module>
    dill = import_dill()
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/_import_utils.py", line 36, in import_dill
    import dill
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/dill/__init__.py", line 33, in <module>
    from .session import (
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/dill/session.py", line 36, in <module>
    TEMPDIR = pathlib.PurePath(tempfile.gettempdir())
  File "/usr/lib/python3.10/tempfile.py", line 454, in gettempdir
    return _os.fsdecode(_gettempdir())
  File "/usr/lib/python3.10/tempfile.py", line 447, in _gettempdir
    tempdir = _get_default_tempdir()
  File "/usr/lib/python3.10/tempfile.py", line 362, in _get_default_tempdir
    raise FileNotFoundError(_errno.ENOENT,
FileNotFoundError: [Errno 2] No usable temporary directory found in ['/tmp', '/var/tmp', '/usr/tmp', '/mnt/sde/hyunbin/LoopedVOSR/VOSR']

 succeeded in 169360ms:
........................................................................ [ 63%]
.........................................                                [100%]
113 passed in 168.20s (0:02:48)

codex
The exact commit snapshot completed exactly as claimed: `113 passed` across `test_eval_core.py`, `test_eval_mech.py`, `test_eval_ocr.py`, and `test_eval_abcnet.py`. The test suite does not cover the whole-image omission case; its spotting fixtures intentionally define only three CSV stems and validation adopts those three as complete.
exec
/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python - <<'PY'
from pathlib import Path
from looped_eval.ocr_common import GT_POINT_TOL, prf, validate_instances
from looped_eval.ocr_tair import expected_files, parse_copypaste, protocol_numbers, read_instances, read_summary_csv, restricted
cases = [
 ('testr','satext_lv1',False,Path('/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv1_non_lexicon/v1_baseline/log.txt'),Path('/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/samtext_lv1/v1_baseline'),'e2e_none'),
 ('abcnet','satext_lv1',False,Path('/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/v1_baseline/log.txt'),Path('/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/v1_baseline/non_lexicon'),'e2e_none'),
 ('abcnet','satext_lv1',False,Path('/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/v1_baseline/log.txt'),Path('/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/v1_baseline/lexicon'),'e2e_full'),
]
for spotter,dataset,lexicon,log_path,details,mode in cases:
    logged=protocol_numbers(parse_copypaste(log_path.read_text(errors='replace')),spotter,lexicon)[mode]
    per_image=read_summary_csv(details/'summary.csv')
    total={k:sum(r[k] for r in per_image) for k in ('gt_care','det_care','e2e_correct')}
    p,r,f=prf(total['e2e_correct'],total['det_care'],total['gt_care'])
    rec=dict(precision=p,recall=r,hmean=f)
    rows=read_instances(str(details)); stems={Path(n).stem for n in expected_files(dataset)}
    validate_instances(rows,dataset,stems,'gt_points',GT_POINT_TOL)
    print(spotter,mode,'images',len(per_image),'instances',len(rows),'logged',logged,'recomputed',rec,'rounded_equal',all(round(rec[k],4)==logged[k] for k in logged))
log_path=Path('/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/real_benchmark_non_lexicon/v1_baseline/log.txt')
details=Path('/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/real_benchmark/v1_baseline')
logged=protocol_numbers(parse_copypaste(log_path.read_text(errors='replace')),'testr',False)['e2e_none']
per_image=read_summary_csv(details/'summary.csv'); stems={Path(n).stem for n in expected_files('realtext')}
rr=restricted(per_image,stems)['e2e']; rows=[x for x in read_instances(str(details)) if x['stem'] in stems]
validate_instances(rows,'realtext',stems,'gt_points',GT_POINT_TOL)
print('testr','realtext','protocol_images',len(per_image),'restricted_images',len(stems),'instances',len(rows),'logged_protocol',logged,'restricted',rr)
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 2443ms:
testr e2e_none images 1000 instances 2206 logged {'precision': 0.4147, 'recall': 0.2965, 'hmean': 0.3458} recomputed {'precision': 0.41471147748890297, 'recall': 0.2964641885766092, 'hmean': 0.3457573354480571} rounded_equal True
abcnet e2e_none images 1000 instances 2206 logged {'precision': 0.3808, 'recall': 0.2933, 'hmean': 0.3314} recomputed {'precision': 0.38081224249558565, 'recall': 0.2932910244786945, 'hmean': 0.33137003841229196} rounded_equal True
abcnet e2e_full images 1000 instances 2206 logged {'precision': 0.4597, 'recall': 0.354, 'hmean': 0.4} recomputed {'precision': 0.45968216597998823, 'recall': 0.3540344514959202, 'hmean': 0.39999999999999997} rounded_equal True
testr realtext protocol_images 932 restricted_images 847 instances 1857 logged_protocol {'precision': 0.6027, 'recall': 0.467, 'hmean': 0.5263} restricted {'precision': 0.6026871401151631, 'recall': 0.5072697899838449, 'hmean': 0.5508771929824561}

exec
/bin/bash -lc 'git diff --no-ext-diff --unified=80 6d6e49b''^ 6d6e49b -- looped_eval/ocr_abcnet.py looped_eval/tair/abcnet_regions.py looped_eval/tair/bezier.py tests/test_eval_abcnet.py tests/fixtures/abcnet_regions/regions_hq_2images.jsonl' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
diff --git a/looped_eval/ocr_abcnet.py b/looped_eval/ocr_abcnet.py
index d90f73e..fe94e4c 100644
--- a/looped_eval/ocr_abcnet.py
+++ b/looped_eval/ocr_abcnet.py
@@ -1,146 +1,143 @@
 """Recognition inside ground-truth regions with ABCNet v2's own recogniser (runner, parsing, agreement).
 
 Runs looped_eval/tair/abcnet_regions.py in the abcnet_tair env, with the same conventions as the
 spotting runner (looped_eval.ocr_tair): isolated start, private working directory under --out, path
 translation while /mnt/dataset1/hyunbin/TAIR_eval is missing, image names checked against the coco
 json, and the eval_looped unit (checkpoint identity, seed, pass count) recorded from the export dir.
 
   python -m looped_eval.ocr_abcnet --images <unit>_export --dataset satext_lv1 --gpu 6 --out <unit>_abcnet_regions
 
 result.json: rows (one per ground-truth instance, the ocr_regions row format: stem, gt_idx, gt_text,
 pred, confidence, correct, cer, strata ... plus bezier fit info), summary (word accuracy, CER),
 unit, images_sha256. Compare two runs with looped_eval.ocr_analyze.compare_region_rows.
 
 Integration check for the first GPU session (agreement): on the instances that ABCNet v2's spotting
 run matched to a ground-truth instance (IoU > 0.5), compare the region recogniser's string with the
 string the spotter recognised from its own proposal. Pre-registered failure criteria (either fails
 the integration): (A) case-insensitive exact agreement < 0.80 over all matched instances; (B) among
 instances the spotting protocol read correctly, the region recogniser reads < 0.90 correctly.
 """
 import argparse
 import json
 import os
 import subprocess
 import time
 
-from looped_eval.ocr_common import normalize
+from looped_eval.ocr_common import normalize, validate_instances
 from looped_eval.ocr_regions import score_row, summarize
-from looped_eval.ocr_tair import (CONDA, OLD_ROOT, SPOTTERS, TAIR_DATASETS, TAIR_ROOT, expected_files,
-                                  image_dir_fingerprint, unit_of)
+from looped_eval.ocr_tair import (CONDA, OLD_ROOT, SPOTTERS, TAIR_DATASETS, TAIR_ROOT, UNLINKED_BANNER,
+                                  expected_files, linked_unit)
 from looped_eval.text_regions import ANNOTATIONS, instances_for
 
 SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tair', 'abcnet_regions.py')
 AGREE_MIN, PROTOCOL_CORRECT_MIN = 0.80, 0.90
+REGION_POLYGON_TOL = 1e-6  # the recogniser echoes the annotation polygon it used
 
 
 def build_command(dataset, image_dir, out_dir, device='cuda', limit=None):
     import hashlib
     s, (prefix, _, coco) = SPOTTERS['abcnet'], TAIR_DATASETS[dataset]
     name = f'{prefix}__lvosr_regions_{hashlib.sha1(os.path.realpath(image_dir).encode()).hexdigest()[:12]}'
     cmd = [f'{CONDA}/abcnet_tair/bin/python', '-I', SCRIPT, '--repo', s['repo'],
            '--config', os.path.join(s['repo'], s['config']), '--weights', os.path.join(s['repo'], s['weights']),
            '--name', name, '--coco_json', coco, '--image_root', os.path.realpath(image_dir),
            '--annotations', ANNOTATIONS[dataset], '--output_dir', os.path.join(out_dir, 'd2'),
            '--out', os.path.join(out_dir, 'regions.jsonl'), '--device', device]
     if limit:
         cmd += ['--limit', str(limit)]
     if not os.path.isdir(OLD_ROOT):
         cmd += ['--remap', f'{OLD_ROOT}={TAIR_ROOT}']
     return cmd
 
 
 def collect(regions_jsonl, dataset):
     """Raw recogniser lines -> scored rows (checked against our annotations) and a summary."""
     with open(regions_jsonl, encoding='utf-8') as f:
         raw = [json.loads(line) for line in f]
     stems = sorted({r['stem'] for r in raw})
+    # exactly the annotated instances of these images, once each, with the annotation's string and polygon
+    validate_instances(raw, dataset, stems, 'polygon', REGION_POLYGON_TOL)
     ann = dict(zip(stems, instances_for(dataset, stems)))
     rows = []
     for r in raw:
-        t = ann[r['stem']][r['gt_idx']]
-        if t['text'] != r['gt_text']:
-            raise ValueError(f'{r["stem"]}#{r["gt_idx"]}: recogniser GT {r["gt_text"]!r} != annotation {t["text"]!r}')
-        row = score_row(r['stem'], r['gt_idx'], t, r['pred'], r['confidence'], dataset)
+        row = score_row(r['stem'], r['gt_idx'], ann[r['stem']][r['gt_idx']], r['pred'], r['confidence'], dataset)
         row.update(fit_rms=r['fit_rms'], vertical=r['vertical'], reversed=r['reversed'])
         rows.append(row)
-    if sorted((r['stem'], r['gt_idx']) for r in rows) != sorted((s, i) for s in stems for i in range(len(ann[s]))):
-        raise ValueError('recogniser output does not cover every annotated instance of its images')
     return rows, summarize(rows)
 
 
 def agreement(region_result, tair_result, mode='e2e_none'):
     """Region recogniser vs the ABCNet v2 spotting run on the same images, on the instances the spotter
     matched."""
     if tair_result['spotter'] != 'abcnet':
         raise ValueError('agreement is defined against an ABCNet v2 spotting run')
     for k in ('dataset', 'images_sha256'):
         if region_result[k] != tair_result[k]:
             raise ValueError(f'region and spotting runs differ in {k}')
     reg = {(r['stem'], r['gt_idx']): r for r in region_result['rows']}
     matched = [i for i in tair_result['modes'][mode]['instances'] if i['outcome'] != 'missed']
     pairs = [(i, reg[(i['stem'], i['gt_idx'])]) for i in matched if (i['stem'], i['gt_idx']) in reg]
     if not pairs:
         raise ValueError('no matched instance in common')
     same = [normalize(i['pred']) == normalize(r['pred']) for i, r in pairs]
     prot_ok = [r for i, r in pairs if i['correct']]
     a = sum(same) / len(same)
     b = (sum(1 for r in prot_ok if r['correct']) / len(prot_ok)) if prot_ok else None
     return {'n_matched': len(pairs), 'agreement': a, 'n_protocol_correct': len(prot_ok),
             'region_correct_given_protocol_correct': b,
             'criteria': {'agreement_min': AGREE_MIN, 'region_correct_given_protocol_correct_min': PROTOCOL_CORRECT_MIN},
             'passed': a >= AGREE_MIN and (b is None or b >= PROTOCOL_CORRECT_MIN)}
 
 
-def run(dataset, image_dir, out_dir, gpu, device='cuda', limit=None):
+def run(dataset, image_dir, out_dir, gpu, device='cuda', limit=None, allow_unlinked=False):
+    unit, fp = linked_unit(image_dir, dataset, allow_unlinked)
     names = expected_files(dataset)
-    have = sorted(f for f in os.listdir(image_dir) if f.endswith('.png'))
-    if have != names:
-        raise SystemExit(f'{image_dir}: image names differ from {TAIR_DATASETS[dataset][2]}')
     if os.path.exists(os.path.join(out_dir, 'result.json')):
         raise SystemExit(f'{out_dir}/result.json exists; use a new --out')
-    unit = unit_of(image_dir)
-    if unit is not None and unit['dataset'] != dataset:
-        raise SystemExit(f'{image_dir} belongs to a {unit["dataset"]} unit, not {dataset}')
     work = os.path.join(out_dir, 'work')
     os.makedirs(work, exist_ok=False)
     cmd = build_command(dataset, image_dir, out_dir, device, limit)
     env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if device == 'cpu' else str(gpu))
     t0 = time.time()
     with open(os.path.join(out_dir, 'run.log'), 'w') as log:
         rc = subprocess.call(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
     if rc != 0:
         raise SystemExit(f'ABCNet v2 region recognition on {dataset} failed (rc={rc}); see {out_dir}/run.log')
     rows, summary = collect(os.path.join(out_dir, 'regions.jsonl'), dataset)
     res = {'recogniser': 'abcnet_v2_gt_regions', 'dataset': dataset, 'limit': limit, 'summary': summary,
-           'rows': rows, 'unit': unit, 'images': os.path.realpath(image_dir),
-           'images_sha256': image_dir_fingerprint(image_dir, names), 'command': cmd,
+           'rows': rows, 'unit': unit, 'linked': unit is not None, 'n_images': len(names),
+           'images': os.path.realpath(image_dir), 'images_sha256': fp, 'command': cmd,
            'wall_seconds': time.time() - t0}
     tmp = os.path.join(out_dir, 'result.json.tmp')
     with open(tmp, 'w') as f:
         json.dump(res, f, indent=1, allow_nan=False, ensure_ascii=False)
     os.replace(tmp, os.path.join(out_dir, 'result.json'))
     return res
 
 
 def main(argv=None):
     p = argparse.ArgumentParser(description='ABCNet v2 recognition inside ground-truth regions')
     p.add_argument('--images', required=True)
     p.add_argument('--dataset', required=True, choices=sorted(TAIR_DATASETS))
     p.add_argument('--out', required=True)
     p.add_argument('--gpu', required=True)
     p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
     p.add_argument('--limit', type=int, default=None)
     p.add_argument('--agreement_with', default=None, help='result.json of an ABCNet v2 spotting run on the same images')
+    p.add_argument('--allow_unlinked_images', action='store_true',
+                   help='score an image directory that is not an eval_looped export (result marked unlinked)')
     a = p.parse_args(argv)
-    res = run(a.dataset, a.images, a.out, a.gpu, a.device, a.limit)
+    res = run(a.dataset, a.images, a.out, a.gpu, a.device, a.limit, a.allow_unlinked_images)
+    if not res['linked']:
+        print(UNLINKED_BANNER)
     print(json.dumps(res['summary'], indent=1))
     if a.agreement_with:
         with open(a.agreement_with) as f:
             ag = agreement(res, json.load(f))
         print(json.dumps(ag, indent=1))
         with open(os.path.join(a.out, 'agreement.json'), 'w') as f:
             json.dump(ag, f, indent=1)
 
 
 if __name__ == '__main__':
     main()
diff --git a/looped_eval/tair/abcnet_regions.py b/looped_eval/tair/abcnet_regions.py
index 553347b..54c7135 100644
--- a/looped_eval/tair/abcnet_regions.py
+++ b/looped_eval/tair/abcnet_regions.py
@@ -1,171 +1,172 @@
 """ABCNet v2's own recogniser driven by ground-truth text regions (runs INSIDE the abcnet_tair env).
 
 Started like launch.py: `<abcnet_tair python> -I abcnet_regions.py ...` from a private working directory,
 with the same process-local path translation and no bytecode. Steps:
   1. Build the protocol's model from its config and checkpoint (their tools/train_net.py: setup,
      Trainer.build_model, AdetCheckpointer), eval mode.
   2. Read the exported images through the protocol's own test loader (Trainer.build_test_loader on the
      runtime-registered dataset), so the images reach the network exactly as in the protocol:
      detectron2 DatasetMapper(is_train=False), BGR, ResizeShortestEdge(MIN_SIZE_TEST=1000,
      MAX_SIZE_TEST=1824) from configs/BAText/Base-BAText.yaml -> 512 x 512 becomes 1000 x 1000;
      model.preprocess_image normalises and pads bottom/right to the backbone's size divisibility
      (ImageList.from_tensors), which does not move coordinates.
   3. For each ground-truth instance (our annotation file, instance i = protocol gt_idx i), fit the
      Bezier control points (bezier.py), scale them by (input width / 512, input height / 512) taken
      from the loaded tensor, and pass them as the proposals' `top_feat`.
   4. Run model.backbone and model.roi_heads (TextHead.forward, inference branch: coordconv mask head,
      BezierAlign pooler, tower, attention recogniser) with those proposals.
   5. Decode each instance's `recs` with the protocol's own TextEvaluator.decode (96-character set,
      index 95 -> '口', 96 = end/pad skipped, the whole 25-step sequence kept, exactly as in the
      protocol's text_results.json; the ABCNet v2 evaluator does not strip non-ASCII).
      Confidence: the protocol has none for a given region (its score is the detector's). We record
      the geometric mean of the decoder's per-step max probability over the steps up to and including
      the first end token (log-probabilities captured by a forward hook on the attention decoder).
-Writes one JSON line per instance: stem, gt_idx, gt_text, pred, confidence, rec (indices), bezier
-(network-input coordinates), fit_rms, vertical, reversed.
+Writes one JSON line per instance: stem, gt_idx, gt_text, polygon (as read from the annotations), pred,
+confidence, rec (indices), bezier (network-input coordinates), fit_rms, vertical, reversed.
 Python 3.8 compatible.
 """
 import argparse
 import importlib.util
 import json
 import math
 import os
 import sys
 
 sys.dont_write_bytecode = True
 HERE = os.path.dirname(os.path.abspath(__file__))
 
 
 def _load(name):
     """Our helper modules, loaded by path so nothing is added to sys.path (no shadowing)."""
     spec = importlib.util.spec_from_file_location('lvosr_' + name, os.path.join(HERE, name + '.py'))
     mod = importlib.util.module_from_spec(spec)
     spec.loader.exec_module(mod)
     return mod
 
 
 EOS = 96  # MODEL.BATEXT.VOC_SIZE: end/pad index of the attention decoder (output size VOC_SIZE + 1)
 
 
 def confidence(logp_steps, eos=EOS):
     """Geometric mean of the per-step max probability up to and including the first end token.
     logp_steps: list of per-step lists of log-probabilities (one vector per step)."""
     tot, n = 0.0, 0
     for lp in logp_steps:
         k = max(range(len(lp)), key=lambda i: lp[i])
         tot += lp[k]
         n += 1
         if k == eos:
             break
     return math.exp(tot / n) if n else 0.0
 
 
 def syncbn_to_bn(module):
     """CPU only: SyncBatchNorm refuses CPU tensors even in eval mode. In eval mode both compute
     batch_norm with the running statistics, so swapping in BatchNorm2d with the same parameters and
     buffers leaves the outputs unchanged."""
     import torch
     for name, child in module.named_children():
         if isinstance(child, torch.nn.SyncBatchNorm):
             bn = torch.nn.BatchNorm2d(child.num_features, child.eps, child.momentum, child.affine,
                                       child.track_running_stats)
             bn.load_state_dict(child.state_dict())
             bn.eval()
             setattr(module, name, bn)
         else:
             syncbn_to_bn(child)
     return module
 
 
 def main():
     p = argparse.ArgumentParser()
     for k in ('repo', 'config', 'weights', 'name', 'coco_json', 'image_root', 'annotations', 'output_dir', 'out'):
         p.add_argument('--' + k, required=True)
     p.add_argument('--remap', default=None, metavar='OLD=NEW')
     p.add_argument('--device', default='cuda')
     p.add_argument('--limit', type=int, default=None, help='first N images only (smoke)')
     p.add_argument('--dump_fixture', default=None, help='write rec indices + per-step log-probs (tests)')
     a = p.parse_args()
     launch = _load('launch')
     bez = _load('bezier')
     if a.remap:
         old, new = a.remap.split('=', 1)
         launch.install_remap(old, new)
     sys.path.insert(0, a.repo)
     assert os.path.realpath(os.getcwd()) != os.path.realpath(a.repo), 'run from a private working directory'
 
     spec = importlib.util.spec_from_file_location('tair_train_net', os.path.join(a.repo, 'tools', 'train_net.py'))
     tn = importlib.util.module_from_spec(spec)
     spec.loader.exec_module(tn)
     import torch
     import adet
     from adet.checkpoint import AdetCheckpointer
     from adet.data.builtin import metadata_text
     from adet.data.datasets.text import register_text_instances
     from adet.evaluation.text_evaluation_all import TextEvaluator
     from detectron2.engine import default_argument_parser
     from detectron2.structures import Instances
     assert os.path.realpath(adet.__file__).startswith(os.path.realpath(a.repo))
     register_text_instances(a.name, metadata_text, a.coco_json, a.image_root)
     args = default_argument_parser().parse_args(
         ['--eval-only', '--config-file', a.config, 'DATASETS.TEST', "('%s',)" % a.name,
          'MODEL.WEIGHTS', a.weights, 'OUTPUT_DIR', a.output_dir, 'MODEL.DEVICE', a.device])
     cfg = tn.setup(args)
     assert cfg.MODEL.BATEXT.VOC_SIZE == EOS and cfg.MODEL.BATEXT.USE_AET, 'unexpected recogniser config'
     model = tn.Trainer.build_model(cfg)
     AdetCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(cfg.MODEL.WEIGHTS, resume=False)
     model.eval()
     if a.device == 'cpu':
         syncbn_to_bn(model)
     evaluator = TextEvaluator(a.name, cfg, False, a.output_dir)  # for its decode() only
 
     steps = []
     model.roi_heads.recognizer.attention.register_forward_hook(
         lambda m, inp, out: steps.append(out[0].detach().float().cpu()))
 
     with open(a.annotations) as f:
         ann = json.load(f)
     loader = tn.Trainer.build_test_loader(cfg, a.name)
     fixture = []
     n_img = 0
     with open(a.out + '.tmp', 'w') as fout, torch.no_grad():
         for batch in loader:
             assert len(batch) == 1
             inp = batch[0]
             stem = inp['image_id']
             inst = [t for k, v in ann[stem].items() if isinstance(v, dict) for t in v.get('text_instances', [])]
             _, H, W = inp['image'].shape
             sx, sy = W / float(inp['width']), H / float(inp['height'])
             fitted = [bez.polygon_to_bezier(t['polygon']) for t in inst]
             top = torch.tensor([bez.scale_bezier(b, sx, sy) for b, _ in fitted], dtype=torch.float32,
                                device=model.device)
             images = model.preprocess_image(batch)
             features = model.backbone(images.tensor)
             prop = Instances(images.image_sizes[0])
             prop.top_feat = top
             del steps[:]
             results, _ = model.roi_heads(images, features, [prop], None)
             recs = results[0].recs.cpu()
             assert recs.shape[0] == len(inst) and len(steps) == recs.shape[1], (recs.shape, len(steps))
             lp = torch.stack(steps, 0)  # (25 steps, N, 97)
             assert torch.equal(lp.argmax(-1).t().to(recs.dtype), recs), 'hooked log-probs disagree with recs'
             for i, (t, (b, info)) in enumerate(zip(inst, fitted)):
-                row = {'stem': stem, 'gt_idx': i, 'gt_text': t['text'], 'pred': evaluator.decode(recs[i]),
+                row = {'stem': stem, 'gt_idx': i, 'gt_text': t['text'], 'polygon': t['polygon'],
+                       'pred': evaluator.decode(recs[i]),
                        'confidence': confidence(lp[:, i].tolist()), 'rec': [int(c) for c in recs[i]],
                        'bezier': [float(v) for v in top[i].cpu()], 'scale': [sx, sy], **info}
                 fout.write(json.dumps(row, ensure_ascii=False) + '\n')
                 if a.dump_fixture and len(fixture) < 8:
                     fixture.append({'rec': row['rec'], 'logp': lp[:, i].tolist(), 'pred': row['pred'],
                                     'confidence': row['confidence']})
             n_img += 1
             if a.limit and n_img >= a.limit:
                 break
     os.replace(a.out + '.tmp', a.out)
     if a.dump_fixture:
         with open(a.dump_fixture, 'w') as f:
             json.dump({'ctlabels': evaluator.CTLABELS, 'voc_size': evaluator.voc_size, 'items': fixture}, f)
     print('ABCNET_REGIONS_DONE images=%d out=%s' % (n_img, a.out), flush=True)
 
 
 if __name__ == '__main__':
     main()
diff --git a/looped_eval/tair/bezier.py b/looped_eval/tair/bezier.py
index fab6985..3a2442f 100644
--- a/looped_eval/tair/bezier.py
+++ b/looped_eval/tair/bezier.py
@@ -1,82 +1,84 @@
 """Ground-truth polygon -> ABCNet v2 Bezier proposal (pure numpy, Python 3.8; used inside abcnet_tair).
 
 ABCNet v2 represents a text instance by 8 control points (16 numbers): a cubic Bezier for the top edge
 in reading direction (points 0-3), then a cubic for the bottom edge stored in REVERSE (points 4-7 run
 from the reading end back to the start). Evidence: BezierAlign (adet/layers/csrc/BezierAlign/
 BezierAlign_cpu.cpp, forward) reads p0..p3 from rois[1..8] and p4..p7 from rois[15,16], [13,14],
 [11,12], [9,10], i.e. it reverses the stored bottom curve, then samples x(u, v) = (1 - v) * top(u) +
 v * bottom(u) with u along the reading direction and v from top (0) to bottom (1).
 
 Our annotations use the same layout: 16 points, 8 along the top in reading direction then 8 along the
 bottom in reverse. So the top cubic is fitted to points 0-7 and the bottom cubic to points 8-15 in
 their stored order; no reordering is needed. A polygon listed the other way round (negative shoelace
 area in image coordinates, y down) is reversed first; none of the 2206 SA-Text or 1857 Real-Text
 polygons needs it. Fitting: least squares on the Bernstein basis (end points free), starting from
 chord-length parameters and refined by re-projecting the points onto the curve (fit_cubic).
 """
 import numpy as np
 
 
 def signed_area(points):
     p = np.asarray(points, dtype=np.float64)
     x, y = p[:, 0], p[:, 1]
     return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
 
 
 def chord_params(points):
     p = np.asarray(points, dtype=np.float64)
     d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
     return d / d[-1] if d[-1] > 0 else np.linspace(0.0, 1.0, len(p))
 
 
 def bernstein(t):
     t = np.asarray(t, dtype=np.float64)[:, None]
     return np.concatenate([(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t ** 2 * (1 - t), t ** 3], axis=1)
 
 
 def fit_cubic(points, iters=5, grid=512):
     """Least-squares cubic Bezier through ordered points: (4, 2) control points. Starts from chord-length
     parameters, then re-parameterises each inner point to its nearest point on the current curve
     (kept monotone; end points stay at 0 and 1) and refits, `iters` times."""
     p = np.asarray(points, dtype=np.float64)
     t = chord_params(p)
     ctrl, _, _, _ = np.linalg.lstsq(bernstein(t), p, rcond=None)
     tg = np.linspace(0.0, 1.0, grid)
     for _ in range(iters):
         curve = eval_cubic(ctrl, tg)
         t = tg[np.argmin(np.linalg.norm(p[:, None] - curve[None], axis=2), axis=1)]
         t[0], t[-1] = 0.0, 1.0
         t = np.maximum.accumulate(t)
         ctrl, _, _, _ = np.linalg.lstsq(bernstein(t), p, rcond=None)
     return ctrl, t
 
 
 def eval_cubic(ctrl, t):
     return bernstein(t) @ np.asarray(ctrl, dtype=np.float64)
 
 
 def polygon_to_bezier(polygon):
     """16-point polygon -> (16,) ABCNet bezier [top p0..p3, bottom stored reading-end first], plus info:
     {'reversed': bool, 'fit_rms': rms distance of the polygon points to their fitted curves,
      'vertical': top chord steeper than 45 degrees}."""
     p = np.asarray(polygon, dtype=np.float64)
-    if p.shape != (16, 2):
-        raise ValueError(f'expected a 16-point polygon, got {p.shape}')
+    if p.shape != (16, 2) or not np.isfinite(p).all():
+        raise ValueError(f'expected a 16-point polygon of finite coordinates, got shape {p.shape}')
+    if signed_area(p) == 0:
+        raise ValueError('polygon has zero area')
     reversed_ = signed_area(p) < 0
     if reversed_:
         p = p[::-1]
     top, bottom = p[:8], p[8:]
     (ct, tt), (cb, tb) = fit_cubic(top), fit_cubic(bottom)
     res = np.concatenate([eval_cubic(ct, tt) - top, eval_cubic(cb, tb) - bottom])
     chord = top[-1] - top[0]
     info = {'reversed': bool(reversed_), 'fit_rms': float(np.sqrt((res ** 2).sum(1).mean())),
             'vertical': bool(abs(chord[1]) > abs(chord[0]))}
     return np.concatenate([ct, cb]).reshape(16), info
 
 
 def scale_bezier(bezier, sx, sy):
     """Map control points from image coordinates to the network input (test-time resize factors)."""
     b = np.asarray(bezier, dtype=np.float64).reshape(8, 2).copy()
     b[:, 0] *= sx
     b[:, 1] *= sy
     return b.reshape(16)
diff --git a/tests/fixtures/abcnet_regions/regions_hq_2images.jsonl b/tests/fixtures/abcnet_regions/regions_hq_2images.jsonl
index cb22ad7..f59008c 100644
--- a/tests/fixtures/abcnet_regions/regions_hq_2images.jsonl
+++ b/tests/fixtures/abcnet_regions/regions_hq_2images.jsonl
@@ -1,3 +1,3 @@
-{"stem": "sa_827563_crop_0", "gt_idx": 0, "gt_text": "3", "pred": "3", "confidence": 0.9896362260117108, "rec": [19, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96], "bezier": [708.455810546875, 574.3850708007812, 718.0458984375, 574.7277221679688, 727.5618286132812, 574.4149169921875, 737.1231079101562, 575.01220703125, 738.0427856445312, 609.9976806640625, 727.75732421875, 611.8281860351562, 717.4845581054688, 609.2960815429688, 707.3048706054688, 608.40380859375], "scale": [1.953125, 1.953125], "reversed": false, "fit_rms": 0.019864912890782866, "vertical": false}
-{"stem": "sa_827563_crop_0", "gt_idx": 1, "gt_text": "4", "pred": "4", "confidence": 0.983737853149576, "rec": [20, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96], "bezier": [122.78162384033203, 577.5233764648438, 132.26004028320312, 577.4288330078125, 141.9080352783203, 576.6854858398438, 151.39935302734375, 577.5352783203125, 150.51463317871094, 608.9764404296875, 140.66348266601562, 610.6571655273438, 130.9139404296875, 606.413330078125, 121.08663177490234, 606.090087890625], "scale": [1.953125, 1.953125], "reversed": false, "fit_rms": 0.041714198133902966, "vertical": false}
-{"stem": "sa_827622_crop_0", "gt_idx": 0, "gt_text": "BRAZZERS", "pred": "BRAZZERS", "confidence": 0.9755161672679957, "rec": [34, 50, 33, 58, 58, 37, 50, 51, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96], "bezier": [191.53587341308594, 470.3877868652344, 398.2563781738281, 467.1902160644531, 601.57080078125, 469.2572326660156, 807.4996948242188, 467.3968200683594, 807.6002807617188, 531.9967651367188, 603.9684448242188, 534.3916625976562, 398.899169921875, 536.3037109375, 195.5089569091797, 535.8983764648438], "scale": [1.953125, 1.953125], "reversed": false, "fit_rms": 0.17977385434826648, "vertical": false}
+{"stem": "sa_827563_crop_0", "gt_idx": 0, "gt_text": "3", "polygon": [[362.736328125, 294.075439453125], [364.1296081542969, 294.1551513671875], [366.2107849121094, 294.13525390625], [368.6632080078125, 294.18487548828125], [370.9444580078125, 294.2352600097656], [373.1321716308594, 294.21429443359375], [375.0459289550781, 294.294921875], [377.4096374511719, 294.40777587890625], [377.8731384277344, 312.3102722167969], [375.44903564453125, 312.6214904785156], [373.2958068847656, 312.65020751953125], [370.90191650390625, 312.50457763671875], [368.42547607421875, 312.2356262207031], [366.15692138671875, 312.0008850097656], [363.8669738769531, 311.6739807128906], [362.1334533691406, 311.4988708496094]], "pred": "3", "confidence": 0.9896362260117108, "rec": [19, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96], "bezier": [708.455810546875, 574.3850708007812, 718.0458984375, 574.7277221679688, 727.5618286132812, 574.4149169921875, 737.1231079101562, 575.01220703125, 738.0427856445312, 609.9976806640625, 727.75732421875, 611.8281860351562, 717.4845581054688, 609.2960815429688, 707.3048706054688, 608.40380859375], "scale": [1.953125, 1.953125], "reversed": false, "fit_rms": 0.019864912890782866, "vertical": false}
+{"stem": "sa_827563_crop_0", "gt_idx": 1, "gt_text": "4", "polygon": [[62.85964584350586, 295.7156677246094], [64.66837310791016, 295.61798095703125], [66.78919219970703, 295.6141357421875], [68.90413665771484, 295.5286865234375], [70.8832778930664, 295.5409851074219], [72.9898910522461, 295.5181884765625], [75.26997375488281, 295.48406982421875], [77.5108642578125, 295.7248840332031], [77.06130981445312, 311.74951171875], [75.11908721923828, 312.0877990722656], [72.6822280883789, 311.869140625], [70.30681610107422, 311.5367126464844], [68.01881408691406, 311.1443786621094], [65.79141235351562, 310.7838439941406], [63.77028274536133, 310.4677734375], [61.9962272644043, 310.2978210449219]], "pred": "4", "confidence": 0.983737853149576, "rec": [20, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96], "bezier": [122.78162384033203, 577.5233764648438, 132.26004028320312, 577.4288330078125, 141.9080352783203, 576.6854858398438, 151.39935302734375, 577.5352783203125, 150.51463317871094, 608.9764404296875, 140.66348266601562, 610.6571655273438, 130.9139404296875, 606.413330078125, 121.08663177490234, 606.090087890625], "scale": [1.953125, 1.953125], "reversed": false, "fit_rms": 0.041714198133902966, "vertical": false}
+{"stem": "sa_827622_crop_0", "gt_idx": 0, "gt_text": "BRAZZERS", "polygon": [[98.06472778320312, 240.87522888183594], [142.69410705566406, 240.14076232910156], [187.84934997558594, 240.17942810058594], [234.045166015625, 239.85269165039062], [278.40869140625, 239.6474151611328], [322.5365905761719, 239.76620483398438], [367.8820495605469, 239.6848602294922], [413.38592529296875, 239.27389526367188], [413.5787353515625, 272.4588928222656], [368.54052734375, 272.79534912109375], [323.5036315917969, 273.2341613769531], [278.5660400390625, 273.81536865234375], [234.4381103515625, 274.2520446777344], [188.76174926757812, 274.3964538574219], [143.5842742919922, 274.0235290527344], [100.11601257324219, 274.545654296875]], "pred": "BRAZZERS", "confidence": 0.9755161672679957, "rec": [34, 50, 33, 58, 58, 37, 50, 51, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96], "bezier": [191.53587341308594, 470.3877868652344, 398.2563781738281, 467.1902160644531, 601.57080078125, 469.2572326660156, 807.4996948242188, 467.3968200683594, 807.6002807617188, 531.9967651367188, 603.9684448242188, 534.3916625976562, 398.899169921875, 536.3037109375, 195.5089569091797, 535.8983764648438], "scale": [1.953125, 1.953125], "reversed": false, "fit_rms": 0.17977385434826648, "vertical": false}
diff --git a/tests/test_eval_abcnet.py b/tests/test_eval_abcnet.py
index 3ae8c2d..2f7c6d2 100644
--- a/tests/test_eval_abcnet.py
+++ b/tests/test_eval_abcnet.py
@@ -11,195 +11,205 @@ import math
 import os
 import subprocess
 import sys
 
 import numpy as np
 import pytest
 import torch
 
 ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
 sys.path.insert(0, ROOT)
 FIX = os.path.join(ROOT, 'tests', 'fixtures', 'abcnet_regions')
 
 from looped_eval.tair import bezier as B  # noqa: E402
 from looped_eval import ocr_abcnet as OB  # noqa: E402
 from looped_eval import ocr_tair as O  # noqa: E402
 from looped_eval import text_regions as T  # noqa: E402
 
 
 def _script():
     spec = importlib.util.spec_from_file_location('abcnet_regions', OB.SCRIPT)
     m = importlib.util.module_from_spec(spec)
     spec.loader.exec_module(m)
     return m
 
 
 def _poly(top_fn, bottom_fn, n=8):
     """16-point polygon in our annotation layout: top in reading direction, then bottom reversed."""
     u = np.linspace(0, 1, n)
     top = np.stack([top_fn(x) for x in u])
     bottom = np.stack([bottom_fn(x) for x in u])[::-1]
     return np.concatenate([top, bottom]).tolist()
 
 
 # --------------------------------------------------------------------------- Bezier fitting
 
 def test_straight_text():
     poly = _poly(lambda u: (100 + 200 * u, 50.0), lambda u: (100 + 200 * u, 80.0))
     b, info = B.polygon_to_bezier(poly)
     c = b.reshape(8, 2)
     assert info['fit_rms'] < 1e-9 and not info['reversed'] and not info['vertical']
     assert np.allclose(c[:4, 1], 50) and np.allclose(c[4:, 1], 80)
     assert np.allclose(c[0], [100, 50]) and np.allclose(c[3], [300, 50])
     # bottom stored from the reading END back to the start (ABCNet layout): BezierAlign reverses it
     assert np.allclose(c[4], [300, 80]) and np.allclose(c[7], [100, 80])
     top_u0, bot_u0 = c[0], c[7]  # what BezierAlign pairs at u = 0 (p0 with stored point 7)
     assert top_u0[0] == pytest.approx(bot_u0[0]) and top_u0[1] < bot_u0[1]
 
 
 def test_curved_text_exact_cubic():
     ctrl_t = np.array([[50, 200], [150, 100], [250, 100], [350, 200]], float)
     ctrl_b = ctrl_t + [0, 40]
     pts_t = B.eval_cubic(ctrl_t, np.linspace(0, 1, 8))
     pts_b = B.eval_cubic(ctrl_b, np.linspace(0, 1, 8))
     poly = np.concatenate([pts_t, pts_b[::-1]])
     b, info = B.polygon_to_bezier(poly)
     # chord-length parameters differ from the generating ones, so the least-squares fit is close, not
     # exact: within 5% of the 40-px text height (ABCNet's own generator makes the same approximation)
     assert info['fit_rms'] < 0.05 * 40
     c = b.reshape(8, 2)
     assert np.allclose(c[0], ctrl_t[0], atol=4) and np.allclose(c[3], ctrl_t[3], atol=4)
     assert np.allclose(c[4], ctrl_b[3], atol=4) and np.allclose(c[7], ctrl_b[0], atol=4)
     # the fitted curves pass close to every annotated point
     top = B.eval_cubic(c[:4], np.linspace(0, 1, 400))
     assert max(np.min(np.linalg.norm(top - p, axis=1)) for p in pts_t) < 2.0
 
 
 def test_reversed_orientation_detected_and_fixed():
     poly = _poly(lambda u: (100 + 200 * u, 50.0 + 20 * u * u), lambda u: (100 + 200 * u, 80.0 + 20 * u * u))
     b0, i0 = B.polygon_to_bezier(poly)
     b1, i1 = B.polygon_to_bezier(poly[::-1])  # listed the other way round: negative area
     assert B.signed_area(poly) > 0 > B.signed_area(poly[::-1])
     assert i1['reversed'] and not i0['reversed'] and np.allclose(b0, b1)
 
 
 def test_vertical_flag_and_errors():
     poly = _poly(lambda u: (100.0, 50 + 200 * u), lambda u: (70.0, 50 + 200 * u))  # reading downwards
     _, info = B.polygon_to_bezier(poly)
     assert info['vertical']
     with pytest.raises(ValueError, match='16-point'):
         B.polygon_to_bezier(poly[:10])
+    with pytest.raises(ValueError, match='zero area'):
+        B.polygon_to_bezier([[1.0, 1.0]] * 16)
 
 
 def test_scaling_to_network_input():
     b, _ = B.polygon_to_bezier(_poly(lambda u: (10 + 100 * u, 20.0), lambda u: (10 + 100 * u, 40.0)))
     s = B.scale_bezier(b, 1000 / 512, 1000 / 512).reshape(8, 2)
     assert np.allclose(s, b.reshape(8, 2) * 1000 / 512)
     s2 = B.scale_bezier(b, 2.0, 0.5).reshape(8, 2)
     assert np.allclose(s2[:, 0], b.reshape(8, 2)[:, 0] * 2) and np.allclose(s2[:, 1], b.reshape(8, 2)[:, 1] * 0.5)
 
 
 def test_real_polygons_fit_well():
     for ds in ('satext_lv1', 'realtext'):
         rel, rev = [], 0
         for inst in T.load_annotations(ds).values():
             for t in inst:
                 _, info = B.polygon_to_bezier(t['polygon'])
                 q = np.asarray(t['polygon'])
                 rel.append(info['fit_rms'] / np.linalg.norm(q[:8] - q[::-1][:8], axis=1).mean())
                 rev += info['reversed']
         assert rev == 0 and np.percentile(rel, 99) < 0.05 and max(rel) < 0.15
 
 
 # --------------------------------------------------------------------------- recorded decoder outputs
 
 def test_recorded_decoding_and_confidence():
     with open(os.path.join(FIX, 'fixture.json')) as f:
         fx = json.load(f)
     labels, voc = fx['ctlabels'], fx['voc_size']
     assert voc == 96 and len(labels) == 95
     m = _script()
     for it in fx['items']:
         lp = np.asarray(it['logp'])  # (25 steps, 97)
         assert lp.argmax(1).tolist() == it['rec']
         # the protocol's decode: c < 95 -> character, 95 -> '口', 96 (end/pad) skipped, all 25 steps
         s = ''.join(labels[c] if c < voc - 1 else ('口' if c == voc - 1 else '') for c in it['rec'])
         assert s == it['pred']
         assert m.confidence(it['logp']) == pytest.approx(it['confidence'], rel=1e-12)
         k = it['rec'].index(96) + 1
         assert it['confidence'] == pytest.approx(math.exp(lp.max(1)[:k].mean()), rel=1e-12)
 
 
 def test_confidence_definition():
     m = _script()
     lp = [[math.log(0.5)] + [-50.0] * 96, [-50.0] * 96 + [math.log(0.8)], [0.0] + [-50.0] * 96]
     assert m.confidence(lp) == pytest.approx(math.sqrt(0.5 * 0.8))  # stops at the first end token
 
 
 def test_syncbn_swap_is_exact_in_eval():
     m = _script()
     net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1), torch.nn.SyncBatchNorm(4))
     net[1].running_mean.uniform_(-1, 1)
     net[1].running_var.uniform_(0.5, 2)
     net[1].weight.data.uniform_(0.5, 1.5)
     net.eval()
     x = torch.randn(2, 3, 5, 5)
     ref = torch.nn.functional.batch_norm(net[0](x), net[1].running_mean, net[1].running_var, net[1].weight,
                                          net[1].bias, False, 0.0, net[1].eps)
     m.syncbn_to_bn(net)
     assert isinstance(net[1], torch.nn.BatchNorm2d) and torch.equal(net(x), ref)
 
 
 # --------------------------------------------------------------------------- runner and parsing
 
 def test_collect_recorded_rows():
     rows, summary = OB.collect(os.path.join(FIX, 'regions_hq_2images.jsonl'), 'satext_lv1')
     assert len(rows) == 3 and all(r['correct'] for r in rows) and summary['word_accuracy'] == 1.0
     assert {'height_bin', 'length_bin', 'kind', 'level', 'fit_rms'} <= set(rows[0])
 
 
 def test_collect_rejects_mismatch(tmp_path):
     with open(os.path.join(FIX, 'regions_hq_2images.jsonl')) as f:
         lines = [json.loads(x) for x in f]
     bad = tmp_path / 'r.jsonl'
     bad.write_text(''.join(json.dumps(dict(r, gt_text='X') if i == 0 else r) + '\n' for i, r in enumerate(lines)))
-    with pytest.raises(ValueError, match='recogniser GT'):
+    with pytest.raises(ValueError, match='GT text'):
         OB.collect(str(bad), 'satext_lv1')
     bad.write_text(''.join(json.dumps(r) + '\n' for r in lines[1:]))
-    with pytest.raises(ValueError, match='does not cover'):
+    with pytest.raises(ValueError, match='missing'):
+        OB.collect(str(bad), 'satext_lv1')
+    bad.write_text(''.join(json.dumps(r) + '\n' for r in lines + lines[:1]))
+    with pytest.raises(ValueError, match='duplicate'):
+        OB.collect(str(bad), 'satext_lv1')
+    a, b = lines[0], lines[1]  # two instances of one image: swap their polygons
+    bad.write_text(''.join(json.dumps(r) + '\n' for r in [dict(a, polygon=b['polygon']), dict(b, polygon=a['polygon'])]
+                           + lines[2:]))
+    with pytest.raises(ValueError, match='px from annotation'):
         OB.collect(str(bad), 'satext_lv1')
 
 
 def test_build_command(tmp_path):
     cmd = OB.build_command('realtext', str(tmp_path), str(tmp_path / 'o'), device='cpu', limit=2)
     assert cmd[1] == '-I' and cmd[2] == OB.SCRIPT and cmd[cmd.index('--device') + 1] == 'cpu'
     assert cmd[cmd.index('--annotations') + 1] == T.ANNOTATIONS['realtext']
     assert cmd[cmd.index('--name') + 1].startswith('real_benchmark__lvosr_regions_')
     assert ('--remap' in cmd) == (not os.path.isdir(O.OLD_ROOT))
 
 
 def test_agreement_criteria():
     rows = [{'stem': 's', 'gt_idx': i, 'pred': p, 'correct': c} for i, (p, c) in
             enumerate([('ABC', True), ('XY', False), ('Q', True), ('W', True), ('Z', True)])]
     region = {'dataset': 'satext_lv1', 'images_sha256': 'h', 'rows': rows}
 
     def tair(preds, corrects):
         inst = [{'stem': 's', 'gt_idx': i, 'pred': p, 'correct': c, 'outcome': 'missed' if p is None else
                  ('correct' if c else 'wrong_text')} for i, (p, c) in enumerate(zip(preds, corrects))]
         return {'spotter': 'abcnet', 'dataset': 'satext_lv1', 'images_sha256': 'h',
                 'modes': {'e2e_none': {'instances': inst}}}
     ok = OB.agreement(region, tair(['abc', 'XY', 'Q', 'W', None], [True, False, True, True, False]))
     assert ok['n_matched'] == 4 and ok['agreement'] == 1.0 and ok['passed']
     bad = OB.agreement(region, tair(['abc', 'XX', 'P', 'V', 'Z'], [True, False, True, True, True]))
     assert bad['agreement'] == pytest.approx(2 / 5) and not bad['passed']
     with pytest.raises(ValueError, match='images_sha256'):
         OB.agreement(dict(region, images_sha256='other'), tair(['a'] * 5, [True] * 5))
 
 
 def test_regions_script_parses_under_env_python():
     py = f'{O.CONDA}/abcnet_tair/bin/python'
     if not os.path.isfile(py):
         pytest.skip('abcnet_tair not present')
     for f in (OB.SCRIPT, os.path.join(os.path.dirname(OB.SCRIPT), 'bezier.py')):
         r = subprocess.run([py, '-I', '-c', 'import ast,sys; ast.parse(open(sys.argv[1]).read())', f],
                            capture_output=True, text=True)
         assert r.returncode == 0, r.stderr

exec
/bin/bash -lc "git grep -n -E \"accept_legacy|unit_done|resume|skip \\(done\\)|manifest|metrics|uint8|color_fix\" 6d6e49b -- tests/test_eval_core.py tests/test_eval_mech.py | head -180" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
6d6e49b:tests/test_eval_core.py:1:"""CPU unit tests for looped_eval (noise, pairing, resume, metrics, strict loading).
6d6e49b:tests/test_eval_core.py:51:    Image.fromarray(np.zeros((size, size, 3), np.uint8)).save(path)
6d6e49b:tests/test_eval_core.py:79:# --------------------------------------------------------------------------- metrics
6d6e49b:tests/test_eval_core.py:82:    from looped_eval.metrics import Metrics
6d6e49b:tests/test_eval_core.py:84:    a = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
6d6e49b:tests/test_eval_core.py:85:    b = np.clip(a.astype(int) + rng.integers(-20, 21, a.shape), 0, 255).astype(np.uint8)
6d6e49b:tests/test_eval_core.py:177:# --------------------------------------------------------------------------- resume
6d6e49b:tests/test_eval_core.py:220:    fake.metrics = _FakeMetrics()
6d6e49b:tests/test_eval_core.py:222:    monkeypatch.setattr(E, 'Metrics', lambda *a, **k: fake.metrics)
6d6e49b:tests/test_eval_core.py:224:            '--color_fix', 'nofix', '--out_dir', str(tmp_path / 'out'), '--batch_size', '2',
6d6e49b:tests/test_eval_core.py:229:def test_resume_skips_finished_units(tmp_path, monkeypatch):
6d6e49b:tests/test_eval_core.py:256:def test_manifest_mismatch_fails_loudly(tmp_path, monkeypatch):
6d6e49b:tests/test_eval_core.py:260:    assert json.loads((out / 'seed0_steps1_loops1_nofix.summary.json').read_text())['manifest']['seed'] == 0
6d6e49b:tests/test_eval_core.py:263:    with pytest.raises(SystemExit, match='different manifest.*args_json_sha256'):
6d6e49b:tests/test_eval_core.py:267:    with pytest.raises(SystemExit, match='different manifest.*metrics'):
6d6e49b:tests/test_eval_core.py:277:        (out / f'seed{s}_steps1_loops1_nofix.summary.json').write_text(json.dumps({'metrics': {}}))
6d6e49b:tests/test_eval_core.py:280:    _run(E, monkeypatch, argv + ['--accept_legacy'])
6d6e49b:tests/test_eval_core.py:286:    fake.metrics.value = float('nan')
6d6e49b:tests/test_eval_core.py:302:    m1 = json.loads((out / 'seed1_steps1_loops1_nofix.summary.json').read_text())['metrics']
6d6e49b:tests/test_eval_core.py:303:    m2 = json.loads((out / 'seed2_steps1_loops1_nofix.summary.json').read_text())['metrics']
6d6e49b:tests/test_eval_core.py:311:    assert a.color_fix == ['adain'] and a.seeds == [0, 1, 2] and a.nr_extra_seed == 0
6d6e49b:tests/test_eval_core.py:317:    a = np.zeros((4, 4, 3), np.uint8)
6d6e49b:tests/test_eval_core.py:333:def test_manifest_content_not_path_and_cost_options(tmp_path, monkeypatch):
6d6e49b:tests/test_eval_core.py:349:def test_version1_manifest_needs_accept_legacy(tmp_path, monkeypatch):
6d6e49b:tests/test_eval_core.py:353:    for f in out.glob('*.summary.json'):  # rewrite as a round-1 (version 1) manifest
6d6e49b:tests/test_eval_core.py:355:        for k in ('manifest_version', 'batch_size', 'save_images'):
6d6e49b:tests/test_eval_core.py:356:            d['manifest'].pop(k)
6d6e49b:tests/test_eval_core.py:360:    _run(E, monkeypatch, argv + ['--accept_legacy'])
6d6e49b:tests/test_eval_core.py:363:        _run(E, monkeypatch, argv + ['--accept_legacy', '--batch_size', '3'])
6d6e49b:tests/test_eval_mech.py:212:        Image.fromarray(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)).save(lq / f'{s}.png')
6d6e49b:tests/test_eval_mech.py:213:        Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(hq / f'{s}.png')
6d6e49b:tests/test_eval_mech.py:230:    argv = ['eval_looped.py', '--ckpt', str(ck), '--datasets', 'toy', '--seeds', '0', '--color_fix', 'nofix',
6d6e49b:tests/test_eval_mech.py:248:    assert s['manifest']['diagnostics'] == 3 and s['manifest']['pixel_diagnostics'] == 2
6d6e49b:tests/test_eval_mech.py:249:    assert s['manifest']['annotations_sha256'] == E.file_sha256(T.ANNOTATIONS['toy'])
6d6e49b:tests/test_eval_mech.py:278:    # recorded in the unit manifest through eval_looped
6d6e49b:tests/test_eval_mech.py:290:    m = json.loads((out / 'seed0_steps1_loops1_nofix.summary.json').read_text())['manifest']
6d6e49b:tests/test_eval_mech.py:329:    d['manifest']['diagnostics'] = 2  # as written by commit 430994f (latent stats without text split)
6d6e49b:tests/test_eval_mech.py:330:    d['manifest'].pop('pixel_diagnostics')
6d6e49b:tests/test_eval_mech.py:380:                manifest=True):
6d6e49b:tests/test_eval_mech.py:385:    summ = {'dataset': ds, 'seed': seed, 'n_steps': steps, 'color_fix': cf, 'limit': limit, 'n_images': len(rows)}
6d6e49b:tests/test_eval_mech.py:386:    if manifest:
6d6e49b:tests/test_eval_mech.py:387:        summ['manifest'] = {'pairs_sha256': pairs_sha, 'weights_sha256': weights, 'args_json_sha256': 'j'}
6d6e49b:tests/test_eval_mech.py:405:                  '--metrics', 'psnr_y', 'lpips', '--n_boot', '200', '--out', str(tmp_path / 'g.json')])
6d6e49b:tests/test_eval_mech.py:421:@pytest.mark.parametrize('break_how', ['color_fix', 'rows', 'pairs', 'seed'])
6d6e49b:tests/test_eval_mech.py:429:    if break_how == 'color_fix':
6d6e49b:tests/test_eval_mech.py:430:        s['color_fix'] = 'wavelet'
6d6e49b:tests/test_eval_mech.py:432:        s['manifest']['pairs_sha256'] = 'other'
6d6e49b:tests/test_eval_mech.py:439:                '--transitions', '1-2', '--metrics', 'psnr_y', '--n_boot', '50'])
6d6e49b:tests/test_eval_mech.py:442:def _identity_case(tmp_path, w_a1, w_b1, manifest=True, ds2_weights=None):
6d6e49b:tests/test_eval_mech.py:448:            _write_unit(tmp_path, 'L', ds, seed, 1, _rows(stems, [1, 1], [0, 0]), weights=wa, manifest=manifest)
6d6e49b:tests/test_eval_mech.py:450:            _write_unit(tmp_path, 'L', ds, seed, 2, _rows(stems, [2, 2], [0, 0]), weights=wb, manifest=manifest)
6d6e49b:tests/test_eval_mech.py:452:            '--transitions', '1-2', '--metrics', 'psnr_y', '--n_boot', '50']
6d6e49b:tests/test_eval_mech.py:466:    s['manifest']['weights_sha256'] = 'other'
6d6e49b:tests/test_eval_mech.py:470:    # no manifests: refused, or compared with the override and marked
6d6e49b:tests/test_eval_mech.py:471:    argv = _identity_case(tmp_path / 'd', 'w', 'w', manifest=False)

exec
/bin/bash -lc "git show 6d6e49b:tests/test_eval_core.py | nl -ba | sed -n '170,380p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   170	    assert path == str(w / 'model.safetensors')
   171	    assert tag == 'A_loop_rms_step500_raw'  # run name, not the shared ldit_distill_... dir name
   172	    assert P.resolve_checkpoint(str(run), 500, 'ema')[0] == str(w / 'ema_model.safetensors')
   173	    with pytest.raises(AssertionError):
   174	        P.resolve_checkpoint(str(run), 1000)
   175	
   176	
   177	# --------------------------------------------------------------------------- resume
   178	
   179	class _FakePipe:
   180	    shared_sampler = False
   181	
   182	    def __init__(self):
   183	        self.calls = 0
   184	        self.model = argparse.Namespace(is_looped=False, loop_kwargs={})
   185	
   186	    load_inputs = staticmethod(P.Pipeline.load_inputs)
   187	
   188	    def encode(self, imgs):
   189	        return torch.zeros(len(imgs), 4, 4, 4), None
   190	
   191	    def sample(self, lq_latent, z_fea, noise, n_steps, n_loops, diagnostics):
   192	        self.calls += 1
   193	        return noise, None
   194	
   195	    def decode(self, z):
   196	        return torch.zeros(z.shape[0], 3, 32, 32)
   197	
   198	
   199	class _FakeMetrics:
   200	    value = 1.0
   201	
   202	    def __call__(self, sr, hq, names):
   203	        return {n: [self.value] * len(sr) for n in names}
   204	
   205	
   206	def _fake_setup(tmp_path, monkeypatch):
   207	    import eval_looped as E
   208	    lq, hq = tmp_path / 'lq', tmp_path / 'hq'
   209	    lq.mkdir(), hq.mkdir()
   210	    for s in ('a', 'b', 'c'):
   211	        _img(lq / f'{s}.png', 8)
   212	        _img(hq / f'{s}.png', 32)
   213	    monkeypatch.setitem(D.DATASETS, 'toy', (str(lq), str(hq), 4, 3))
   214	    monkeypatch.setitem(E.DATASETS, 'toy', (str(lq), str(hq), 4, 3))
   215	    ck = tmp_path / 'ck'
   216	    (ck / 'checkpoints').mkdir(parents=True)
   217	    (ck / 'args.json').write_text(json.dumps({}))
   218	    (ck / 'checkpoints' / 'ema_model.safetensors').write_bytes(b'')
   219	    fake = _FakePipe()
   220	    fake.metrics = _FakeMetrics()
   221	    monkeypatch.setattr(E, 'Pipeline', lambda *a, **k: fake)
   222	    monkeypatch.setattr(E, 'Metrics', lambda *a, **k: fake.metrics)
   223	    argv = ['eval_looped.py', '--ckpt', str(ck), '--datasets', 'toy', '--seeds', '0', '1',
   224	            '--color_fix', 'nofix', '--out_dir', str(tmp_path / 'out'), '--batch_size', '2',
   225	            '--save_images', '0', '--device', 'cpu']
   226	    return E, fake, argv
   227	
   228	
   229	def test_resume_skips_finished_units(tmp_path, monkeypatch):
   230	    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
   231	    monkeypatch.setattr(sys, 'argv', argv)
   232	    E.main()
   233	    assert fake.calls == 4  # 2 seeds x 2 batches
   234	    out = tmp_path / 'out' / 'ck_ema' / 'toy'
   235	    assert (out / 'seed0_steps1_loops1_nofix.summary.json').exists()
   236	    assert len((out / 'seed1_steps1_loops1_nofix.jsonl').read_text().splitlines()) == 3
   237	    E.main()
   238	    assert fake.calls == 4  # everything done: no new sampling
   239	    os.remove(out / 'seed1_steps1_loops1_nofix.summary.json')
   240	    E.main()
   241	    assert fake.calls == 6  # only seed 1 rerun
   242	
   243	
   244	def test_refuses_loops_without_loop_fuse(tmp_path, monkeypatch):
   245	    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
   246	    monkeypatch.setattr(sys, 'argv', argv + ['--n_loops', '1', '2'])
   247	    with pytest.raises(SystemExit):
   248	        E.main()
   249	
   250	
   251	def _run(E, monkeypatch, argv):
   252	    monkeypatch.setattr(sys, 'argv', argv)
   253	    E.main()
   254	
   255	
   256	def test_manifest_mismatch_fails_loudly(tmp_path, monkeypatch):
   257	    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
   258	    _run(E, monkeypatch, argv)
   259	    out = tmp_path / 'out' / 'ck_ema' / 'toy'
   260	    assert json.loads((out / 'seed0_steps1_loops1_nofix.summary.json').read_text())['manifest']['seed'] == 0
   261	    # different weights / config under the same tag: must not be skipped silently
   262	    (tmp_path / 'ck' / 'args.json').write_text(json.dumps({'loop': False}))
   263	    with pytest.raises(SystemExit, match='different manifest.*args_json_sha256'):
   264	        _run(E, monkeypatch, argv)
   265	    (tmp_path / 'ck' / 'args.json').write_text(json.dumps({}))
   266	    # different metric set (NIQE/MANIQA off) for an existing unit: also a mismatch
   267	    with pytest.raises(SystemExit, match='different manifest.*metrics'):
   268	        _run(E, monkeypatch, argv + ['--nr_extra_seed', '-1'])
   269	    assert fake.calls == 4
   270	
   271	
   272	def test_legacy_units_need_flag(tmp_path, monkeypatch):
   273	    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
   274	    out = tmp_path / 'out' / 'ck_ema' / 'toy'
   275	    out.mkdir(parents=True)
   276	    for s in (0, 1):
   277	        (out / f'seed{s}_steps1_loops1_nofix.summary.json').write_text(json.dumps({'metrics': {}}))
   278	    with pytest.raises(SystemExit, match='legacy'):
   279	        _run(E, monkeypatch, argv)
   280	    _run(E, monkeypatch, argv + ['--accept_legacy'])
   281	    assert fake.calls == 0
   282	
   283	
   284	def test_nonfinite_metric_rejected(tmp_path, monkeypatch):
   285	    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
   286	    fake.metrics.value = float('nan')
   287	    with pytest.raises(ValueError, match='non-finite'):
   288	        _run(E, monkeypatch, argv)
   289	    assert not list((tmp_path / 'out').rglob('*.summary.json'))
   290	    assert not list((tmp_path / 'out').rglob('*.jsonl'))
   291	
   292	
   293	def test_nr_metric_seed_selection(tmp_path, monkeypatch):
   294	    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
   295	    base = [x for x in argv]
   296	    i = base.index('--seeds')
   297	    base[i + 1:i + 3] = ['1', '2']  # seeds 1 2
   298	    with pytest.raises(SystemExit):  # explicit NR seed not among --seeds
   299	        _run(E, monkeypatch, base + ['--nr_extra_seed', '0'])
   300	    _run(E, monkeypatch, base)  # default: first requested seed
   301	    out = tmp_path / 'out' / 'ck_ema' / 'toy'
   302	    m1 = json.loads((out / 'seed1_steps1_loops1_nofix.summary.json').read_text())['metrics']
   303	    m2 = json.loads((out / 'seed2_steps1_loops1_nofix.summary.json').read_text())['metrics']
   304	    assert 'niqe' in m1 and 'maniqa' in m1 and 'niqe' not in m2 and 'maniqa' not in m2
   305	
   306	
   307	def test_default_protocol(monkeypatch):
   308	    import eval_looped as E
   309	    monkeypatch.setattr(sys, 'argv', ['eval_looped.py', '--ckpt', 'x'])
   310	    a = E.parse()
   311	    assert a.color_fix == ['adain'] and a.seeds == [0, 1, 2] and a.nr_extra_seed == 0
   312	
   313	
   314	def test_crosscheck_verdict():
   315	    sys.path.insert(0, os.path.join(ROOT, 'stage0'))
   316	    import crosscheck_upstream as X
   317	    a = np.zeros((4, 4, 3), np.uint8)
   318	    b = a.copy()
   319	    b[0, 0, 0] = 1
   320	    assert X.image_diff(a, a)[0] == 0 and X.image_diff(a, b)[0] == 1
   321	    assert X.verdict([0, 0]) and not X.verdict([0, 1]) and not X.verdict([])
   322	
   323	
   324	def test_equivalence_diff_rejects_nan():
   325	    sys.path.insert(0, os.path.join(ROOT, 'stage0'))
   326	    import assert_equivalence as AE
   327	    x = torch.zeros(3)
   328	    assert AE.max_abs_diff(x, x) == 0.0
   329	    assert AE.max_abs_diff(torch.tensor([0., float('nan'), 0.]), x) == float('inf')
   330	    assert max(0.0, AE.max_abs_diff(x, torch.tensor([float('inf'), 0., 0.]))) > 0
   331	
   332	
   333	def test_manifest_content_not_path_and_cost_options(tmp_path, monkeypatch):
   334	    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
   335	    _run(E, monkeypatch, argv)
   336	    # same content through a symlinked checkpoint dir: accepted (skipped)
   337	    os.symlink(tmp_path / 'ck', tmp_path / 'ck_link')
   338	    i = argv.index('--ckpt')
   339	    linked = argv[:i + 1] + [str(tmp_path / 'ck_link')] + argv[i + 2:] + ['--tag', 'ck_ema']
   340	    _run(E, monkeypatch, linked)
   341	    assert fake.calls == 4
   342	    with pytest.raises(SystemExit, match='batch_size'):
   343	        _run(E, monkeypatch, argv + ['--batch_size', '3'])
   344	    with pytest.raises(SystemExit, match='save_images'):  # seed-0 unit
   345	        _run(E, monkeypatch, argv + ['--save_images', '2'])
   346	    assert fake.calls == 4
   347	
   348	
   349	def test_version1_manifest_needs_accept_legacy(tmp_path, monkeypatch):
   350	    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
   351	    _run(E, monkeypatch, argv)
   352	    out = tmp_path / 'out' / 'ck_ema' / 'toy'
   353	    for f in out.glob('*.summary.json'):  # rewrite as a round-1 (version 1) manifest
   354	        d = json.loads(f.read_text())
   355	        for k in ('manifest_version', 'batch_size', 'save_images'):
   356	            d['manifest'].pop(k)
   357	        f.write_text(json.dumps(d))
   358	    with pytest.raises(SystemExit, match='version-1'):  # never skipped without the flag
   359	        _run(E, monkeypatch, argv)
   360	    _run(E, monkeypatch, argv + ['--accept_legacy'])
   361	    assert fake.calls == 4
   362	    with pytest.raises(SystemExit, match='batch_size'):  # still compared, from the summary
   363	        _run(E, monkeypatch, argv + ['--accept_legacy', '--batch_size', '3'])
   364	
   365	
   366	def test_negative_seed_rejected(monkeypatch):
   367	    import eval_looped as E
   368	    monkeypatch.setattr(sys, 'argv', ['eval_looped.py', '--ckpt', 'x', '--seeds', '-1', '0',
   369	                                      '--nr_extra_seed', '-1'])
   370	    with pytest.raises(SystemExit):
   371	        E.parse()
   372	
   373	
   374	def test_equivalence_tolerance_rules(monkeypatch):
   375	    sys.path.insert(0, os.path.join(ROOT, 'stage0'))
   376	    import assert_equivalence as AE
   377	    for tol in ('inf', 'nan', '-1'):
   378	        monkeypatch.setattr(sys, 'argv', ['assert_equivalence.py', '--tol', tol])
   379	        with pytest.raises(SystemExit):
   380	            AE.main()  # rejected at parse time, before any model is loaded

codex
Reviewed fix commit `6d6e49b`.

### OC-01 — RESOLVED

[`ocr_common.py:53`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_common.py:53) returns edit distance and normalized reference length; [`ocr_regions.py:70`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_regions.py:70) reports `cer` as summed edits divided by summed reference lengths and keeps the macro-average as `mean_instance_ned`. TAIR’s similarity field is now `ned_similarity` at [`ocr_tair.py:99`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_tair.py:99). No remaining output computes CER as a mean of per-instance ratios.

### OC-02 — RESOLVED

Judged without the deliberately declined post-inference rehash.

The evaluator hashes filenames and PNG contents before writing the summary, then renames last at [`eval_looped.py:183`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:183) and [`eval_looped.py:335`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:335). Interrupted renames resume only after hash agreement at [`eval_looped.py:126`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:126).

Before either OCR runner starts, [`ocr_tair.py:196`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_tair.py:196) rejects partial exports, wrong image sets, missing units, dataset mismatches, missing export metadata, and hash mismatches. Unlinked images require the explicit override and are marked at [`ocr_tair.py:228`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_tair.py:228); the region runner uses the same gate at [`ocr_abcnet.py:92`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_abcnet.py:92). I found no normal workflow that attributes different pixels to another checkpoint, pass count, seed, or dataset.

### OC-03 — RESOLVED

When both runs have units, dataset, seed, sampling steps, and color fix are always checked before identity overrides at [`ocr_analyze.py:48`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_analyze.py:48) and [`ocr_analyze.py:75`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_analyze.py:75). Known identity disagreement remains fatal even with `allow_unverified_identity`; missing identity and missing linkage require separate overrides at [`ocr_analyze.py:71`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_analyze.py:71). No override combination skips an available pairing field.

### OC-04 — RESOLVED

Missing or empty lexicons remove `e2e_full` from both modes and protocol scores at [`ocr_tair.py:134`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_tair.py:134) and [`ocr_tair.py:147`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_tair.py:147). Comparisons independently reject unavailable or invalid full-lexicon results at [`ocr_analyze.py:100`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_analyze.py:100).

### OC-05 — RESOLVED

Saved comparisons contain direction plus both sides’ path, linkage, tag, identity, seed, steps, pass count, color fix, image hash, and scorer at [`ocr_analyze.py:51`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_analyze.py:51) and [`ocr_analyze.py:90`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_analyze.py:90). Self-comparisons and same-checkpoint equal-pass comparisons are rejected at [`ocr_analyze.py:66`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_analyze.py:66). Region comparisons use the same checks and header at [`ocr_analyze.py:131`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_analyze.py:131). Direction and sides are recoverable from CLI-saved output.

### OC-06 — PARTIAL

Duplicate keys, missing instances within a represented image, extra indices, text mismatches, and polygon swaps are now rejected by [`ocr_common.py:93`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_common.py:93).

What remains: whole-image omission still passes validation.

- Spotting derives the validation universe from stems remaining in `summary.csv`, rather than all expected dataset stems, at [`ocr_tair.py:142`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_tair.py:142). If an image is absent from both the CSV and its details JSON, all its instances disappear without an error.
- The committed fixture demonstrates this: `collect()` accepts three images from a 1,000-image dataset at [`test_eval_ocr.py:54`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_eval_ocr.py:54).
- Region parsing similarly derives its expected stems from the rows that survived at [`ocr_abcnet.py:53`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_abcnet.py:53). Two region results missing the same whole image can pass the equal-set comparison at [`ocr_analyze.py:120`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_analyze.py:120).

Non-limited runs should validate against the complete expected stem set; limited runs need their selected stem set recorded and compared explicitly.

### OC-07 — RESOLVED

Rectification now accepts only finite 16-point, non-zero-area polygons through [`ocr_common.py:66`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_common.py:66) and [`ocr_regions.py:19`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_regions.py:19). Text height uses the same validator, and the Bezier path independently enforces equivalent checks at [`bezier.py:58`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/tair/bezier.py:58). The four-point branch is gone.

## Regressions

None found.

- Pixel generation and metric inputs remain the same post-color-fix `uint8` arrays; hashing only reads the already-written PNGs.
- Existing non-exported units retain resume compatibility through the `export_images=False` manifest default at [`eval_looped.py:67`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:67).
- Exact-tree CPU suite: 113 passed across the four evaluation test files.
- Real-output replay reproduced logged four-decimal scores:
  - TESTR non-lexicon: `0.4147 / 0.2965 / 0.3458`
  - ABCNet non-lexicon: `0.3808 / 0.2933 / 0.3314`
  - ABCNet full lexicon: `0.4597 / 0.3540 / 0.4000`
- TESTR Real-Text retained the expected distinction: protocol F `0.5263` over 932 GT samples versus restricted F `0.550877...` over 847 images.
- All live consumers use the changed row fields consistently; no consumer still reads per-row `cer` or `ned`.

## New issues

None at BLOCKER or MAJOR severity.

G2O-R2-VERDICT-M8D5: FINDINGS
tokens used
133,498
Reviewed fix commit `6d6e49b`.

### OC-01 — RESOLVED

[`ocr_common.py:53`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_common.py:53) returns edit distance and normalized reference length; [`ocr_regions.py:70`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_regions.py:70) reports `cer` as summed edits divided by summed reference lengths and keeps the macro-average as `mean_instance_ned`. TAIR’s similarity field is now `ned_similarity` at [`ocr_tair.py:99`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_tair.py:99). No remaining output computes CER as a mean of per-instance ratios.

### OC-02 — RESOLVED

Judged without the deliberately declined post-inference rehash.

The evaluator hashes filenames and PNG contents before writing the summary, then renames last at [`eval_looped.py:183`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:183) and [`eval_looped.py:335`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:335). Interrupted renames resume only after hash agreement at [`eval_looped.py:126`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:126).

Before either OCR runner starts, [`ocr_tair.py:196`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_tair.py:196) rejects partial exports, wrong image sets, missing units, dataset mismatches, missing export metadata, and hash mismatches. Unlinked images require the explicit override and are marked at [`ocr_tair.py:228`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_tair.py:228); the region runner uses the same gate at [`ocr_abcnet.py:92`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_abcnet.py:92). I found no normal workflow that attributes different pixels to another checkpoint, pass count, seed, or dataset.

### OC-03 — RESOLVED

When both runs have units, dataset, seed, sampling steps, and color fix are always checked before identity overrides at [`ocr_analyze.py:48`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_analyze.py:48) and [`ocr_analyze.py:75`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_analyze.py:75). Known identity disagreement remains fatal even with `allow_unverified_identity`; missing identity and missing linkage require separate overrides at [`ocr_analyze.py:71`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_analyze.py:71). No override combination skips an available pairing field.

### OC-04 — RESOLVED

Missing or empty lexicons remove `e2e_full` from both modes and protocol scores at [`ocr_tair.py:134`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_tair.py:134) and [`ocr_tair.py:147`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_tair.py:147). Comparisons independently reject unavailable or invalid full-lexicon results at [`ocr_analyze.py:100`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_analyze.py:100).

### OC-05 — RESOLVED

Saved comparisons contain direction plus both sides’ path, linkage, tag, identity, seed, steps, pass count, color fix, image hash, and scorer at [`ocr_analyze.py:51`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_analyze.py:51) and [`ocr_analyze.py:90`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_analyze.py:90). Self-comparisons and same-checkpoint equal-pass comparisons are rejected at [`ocr_analyze.py:66`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_analyze.py:66). Region comparisons use the same checks and header at [`ocr_analyze.py:131`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_analyze.py:131). Direction and sides are recoverable from CLI-saved output.

### OC-06 — PARTIAL

Duplicate keys, missing instances within a represented image, extra indices, text mismatches, and polygon swaps are now rejected by [`ocr_common.py:93`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_common.py:93).

What remains: whole-image omission still passes validation.

- Spotting derives the validation universe from stems remaining in `summary.csv`, rather than all expected dataset stems, at [`ocr_tair.py:142`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_tair.py:142). If an image is absent from both the CSV and its details JSON, all its instances disappear without an error.
- The committed fixture demonstrates this: `collect()` accepts three images from a 1,000-image dataset at [`test_eval_ocr.py:54`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_eval_ocr.py:54).
- Region parsing similarly derives its expected stems from the rows that survived at [`ocr_abcnet.py:53`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_abcnet.py:53). Two region results missing the same whole image can pass the equal-set comparison at [`ocr_analyze.py:120`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_analyze.py:120).

Non-limited runs should validate against the complete expected stem set; limited runs need their selected stem set recorded and compared explicitly.

### OC-07 — RESOLVED

Rectification now accepts only finite 16-point, non-zero-area polygons through [`ocr_common.py:66`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_common.py:66) and [`ocr_regions.py:19`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_regions.py:19). Text height uses the same validator, and the Bezier path independently enforces equivalent checks at [`bezier.py:58`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/tair/bezier.py:58). The four-point branch is gone.

## Regressions

None found.

- Pixel generation and metric inputs remain the same post-color-fix `uint8` arrays; hashing only reads the already-written PNGs.
- Existing non-exported units retain resume compatibility through the `export_images=False` manifest default at [`eval_looped.py:67`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:67).
- Exact-tree CPU suite: 113 passed across the four evaluation test files.
- Real-output replay reproduced logged four-decimal scores:
  - TESTR non-lexicon: `0.4147 / 0.2965 / 0.3458`
  - ABCNet non-lexicon: `0.3808 / 0.2933 / 0.3314`
  - ABCNet full lexicon: `0.4597 / 0.3540 / 0.4000`
- TESTR Real-Text retained the expected distinction: protocol F `0.5263` over 932 GT samples versus restricted F `0.550877...` over 847 images.
- All live consumers use the changed row fields consistently; no consumer still reads per-row `cer` or `ned`.

## New issues

None at BLOCKER or MAJOR severity.

G2O-R2-VERDICT-M8D5: FINDINGS
