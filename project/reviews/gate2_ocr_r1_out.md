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
+    p.add_argument('--export_images', action='store_true',
+                   help='seed 0 only: write ALL outputs of each unit as PNG, named as the TAIR ground-truth coco '
+                        'json expects (<stem>.png), into <unit>_export/ (for looped_eval.ocr_tair)')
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
     if a.diagnostics and any(n != 1 for n in a.n_steps):
         # with r = t_next > 0 the model's output is not a clean-latent estimate, so the correction
         # statistics against the GT would be mislabelled: diagnostics are one-step only
         p.error('--diagnostics needs --n_steps 1')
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
+    export_dir = {cf: start_export(out_base, names[cf]) for cf in cfs} if (a.export_images and seed == 0) else None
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
                 check_finite(f'{cf}/{m}', sc[m])
             for k, (stem, _, _) in enumerate(batch):
                 rows[cf].append({'index': idx[k], 'stem': stem, **{m: sc[m][k] for m in metric_names},
                                  **(recs[k] if recs else {})})
+                if export_dir:
+                    Image.fromarray(fixed[k]).save(os.path.join(export_dir[cf], stem + '.png'))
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
+        if export_dir:
+            summary['export_dir'] = finish_export(export_dir[cf], dataset, [p[0] for p in pairs])
         atomic_write(os.path.join(out_base, names[cf] + '.jsonl'),
                      ''.join(json.dumps(r, allow_nan=False) + '\n' for r in rows[cf]))
         atomic_write(os.path.join(out_base, names[cf] + '.summary.json'),
                      json.dumps(summary, indent=1, allow_nan=False))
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
 
 
 if __name__ == '__main__':
     main()

exec
/bin/bash -lc 'git diff-tree --no-commit-id --name-status -r 47611d5' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
M	eval_looped.py
A	looped_eval/ocr_analyze.py
A	looped_eval/ocr_common.py
A	looped_eval/ocr_regions.py
A	looped_eval/ocr_tair.py
A	looped_eval/tair/launch.py
A	tests/fixtures/tair/abcnet_samtext_lv1/details/lexicon/sa_827563_crop_0.json
A	tests/fixtures/tair/abcnet_samtext_lv1/details/lexicon/sa_827622_crop_0.json
A	tests/fixtures/tair/abcnet_samtext_lv1/details/lexicon/sa_828073_crop_1.json
A	tests/fixtures/tair/abcnet_samtext_lv1/details/lexicon/summary.csv
A	tests/fixtures/tair/abcnet_samtext_lv1/details/non_lexicon/sa_827563_crop_0.json
A	tests/fixtures/tair/abcnet_samtext_lv1/details/non_lexicon/sa_827622_crop_0.json
A	tests/fixtures/tair/abcnet_samtext_lv1/details/non_lexicon/sa_828073_crop_1.json
A	tests/fixtures/tair/abcnet_samtext_lv1/details/non_lexicon/summary.csv
A	tests/fixtures/tair/abcnet_samtext_lv1/run.log
A	tests/fixtures/tair/testr_samtext_lv1/details/sa_827563_crop_0.json
A	tests/fixtures/tair/testr_samtext_lv1/details/sa_827622_crop_0.json
A	tests/fixtures/tair/testr_samtext_lv1/details/sa_828073_crop_1.json
A	tests/fixtures/tair/testr_samtext_lv1/details/summary.csv
A	tests/fixtures/tair/testr_samtext_lv1/run.log
A	tests/test_eval_ocr.py

exec
/bin/bash -lc "git show 47611d5:project/plan.md | sed -n '/"'^### 11'"\\.16/,/"'^### 11'"\\.17/p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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

codex
The review target is `47611d5`. The export hunk does place export after color correction and the same `uint8` decode used by metrics, but its completion/manifest ordering and directory lifecycle need closer scrutiny. I’m now tracing those paths together with parser identity checks and the two spotters’ evaluator dispatch.
exec
/bin/bash -lc 'git show 47611d5:looped_eval/ocr_common.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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
    12	"""
    13	import unicodedata
    14	
    15	import numpy as np
    16	
    17	SPECIAL = '!?.:,*"()·[]/\''
    18	HEIGHT_BINS = [0, 4, 8, 16, float('inf')]    # text height in the LQ image, pixels
    19	LENGTH_BINS = [1, 2, 4, 7, float('inf')]     # characters: 1 | 2-3 | 4-6 | 7+
    20	LEVEL_OF = {'satext_lv1': 'lv1', 'satext_lv2': 'lv2', 'satext_lv3': 'lv3', 'realtext': 'realtext'}
    21	
    22	
    23	def normalize(s):
    24	    s = unicodedata.normalize('NFKC', s or '').upper().strip()
    25	    while s and s[0] in SPECIAL:
    26	        s = s[1:]
    27	    while s and s[-1] in SPECIAL:
    28	        s = s[:-1]
    29	    return s.strip()
    30	
    31	
    32	def in_charset(s):
    33	    return all(32 <= ord(c) < 127 for c in s)
    34	
    35	
    36	def levenshtein(a, b):
    37	    prev = list(range(len(b) + 1))
    38	    for i, ca in enumerate(a, 1):
    39	        cur = [i]
    40	        for j, cb in enumerate(b, 1):
    41	            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
    42	        prev = cur
    43	    return prev[-1]
    44	
    45	
    46	def cer(gt, pred):
    47	    """Character error rate of normalised strings: edit distance / max(1, len(gt))."""
    48	    g, p = normalize(gt), normalize(pred)
    49	    return levenshtein(g, p) / max(1, len(g))
    50	
    51	
    52	def word_correct(gt, pred):
    53	    return pred is not None and normalize(gt) == normalize(pred)
    54	
    55	
    56	def text_height(polygon):
    57	    """Height along the text of a 16-point polygon (8 top points, then 8 bottom points in reverse):
    58	    mean distance between top point i and bottom point 15 - i. Other point counts: the shorter side
    59	    of the minimum-area rectangle."""
    60	    p = np.asarray(polygon, dtype=np.float64)
    61	    if len(p) == 16:
    62	        return float(np.linalg.norm(p[:8] - p[::-1][:8], axis=1).mean())
    63	    import cv2
    64	    (_, _), (w, h), _ = cv2.minAreaRect(p.astype(np.float32))
    65	    return float(min(w, h))
    66	
    67	
    68	def _bin(v, edges, fmt):
    69	    for lo, hi in zip(edges[:-1], edges[1:]):
    70	        if lo <= v < hi:
    71	            return fmt(lo, hi)
    72	    raise ValueError(v)
    73	
    74	
    75	def strata(instance, dataset, scale=4):
    76	    """Stratification fields of one annotated instance."""
    77	    s = normalize(instance['text']).replace(' ', '')
    78	    h_lq = text_height(instance['polygon']) / scale
    79	    n = len(s)
    80	    return {
    81	        'height_lq': h_lq,
    82	        'height_bin': _bin(h_lq, HEIGHT_BINS, lambda lo, hi: f'{lo:g}-{hi:g}px' if hi != float('inf') else f'>={lo:g}px'),
    83	        'length': n,
    84	        'length_bin': _bin(max(n, 1), LENGTH_BINS,
    85	                           lambda lo, hi: f'{lo}' if hi - lo == 1 else (f'{lo}-{hi - 1}' if hi != float('inf') else f'{lo}+')),
    86	        'kind': 'numeric' if s.isdigit() else ('alphabetic' if s.isalpha() else 'mixed'),
    87	        'level': LEVEL_OF.get(dataset, dataset),
    88	        'in_charset': in_charset(instance['text']),
    89	    }
    90	
    91	
    92	def transition(a, b):
    93	    """Per-instance outcome change between two runs. a, b: {'correct': bool, 'pred': str or None}."""
    94	    if a['correct'] and b['correct']:
    95	        return 'right->right'
    96	    if b['correct']:
    97	        return 'wrong->right'
    98	    if a['correct']:
    99	        return 'right->wrong'
   100	    same = normalize(a['pred']) == normalize(b['pred']) if (a['pred'] is not None and b['pred'] is not None) \
   101	        else a['pred'] is None and b['pred'] is None
   102	    return 'wrong->same wrong' if same else 'wrong->different wrong'
   103	
   104	
   105	TRANSITIONS = ['right->right', 'wrong->right', 'right->wrong', 'wrong->same wrong', 'wrong->different wrong']
   106	
   107	
   108	def transition_table(rows_a, rows_b, by=None):
   109	    """Counts of transitions between two runs over the same instances, keyed (stem, gt_idx); optionally
   110	    split by a strata field. Rows need 'stem', 'gt_idx', 'correct', 'pred' and (for by) that field."""
   111	    ia = {(r['stem'], r['gt_idx']): r for r in rows_a}
   112	    ib = {(r['stem'], r['gt_idx']): r for r in rows_b}
   113	    if set(ia) != set(ib):
   114	        raise ValueError(f'instance sets differ: {len(set(ia) ^ set(ib))} not in both runs')
   115	    out = {}
   116	    for k in sorted(ia):
   117	        g = ia[k].get(by, 'all') if by else 'all'
   118	        t = out.setdefault(g, dict.fromkeys(TRANSITIONS, 0))
   119	        t[transition(ia[k], ib[k])] += 1
   120	    return out
   121	
   122	
   123	def prf(correct, n_det, n_gt):
   124	    p = correct / n_det if n_det else 0.0
   125	    r = correct / n_gt if n_gt else 0.0
   126	    return p, r, (2 * p * r / (p + r) if p + r else 0.0)
   127	
   128	
   129	def cluster_bootstrap_prf_diff(counts_a, counts_b, clusters, n_boot=10000, seed=0, alpha=0.05):
   130	    """Paired F (hmean) difference B - A recomputed from per-image counts of resampled source clusters.
   131	    counts_*: (N, 3) arrays of [correct, n_det, n_gt] per image in the same image order."""
   132	    ca, cb = np.asarray(counts_a, float), np.asarray(counts_b, float)
   133	    labels, inv = np.unique(np.asarray(clusters), return_inverse=True)
   134	    K = len(labels)
   135	    sa = np.stack([np.bincount(inv, weights=ca[:, j], minlength=K) for j in range(3)], 1)
   136	    sb = np.stack([np.bincount(inv, weights=cb[:, j], minlength=K) for j in range(3)], 1)
   137	    f = lambda s: prf(*s)[2]  # noqa: E731
   138	    point = f(sb.sum(0)) - f(sa.sum(0))
   139	    rng = np.random.default_rng(seed)
   140	    est = np.empty(n_boot)
   141	    for b in range(n_boot):
   142	        w = np.bincount(rng.integers(0, K, K), minlength=K).astype(float)
   143	        est[b] = f(w @ sb) - f(w @ sa)
   144	    lo, hi = np.percentile(est, [100 * alpha / 2, 100 * (1 - alpha / 2)])
   145	    return {'diff': float(point), 'lo': float(lo), 'hi': float(hi), 'n_images': int(len(ca)), 'n_clusters': int(K)}

exec
/bin/bash -lc 'git show 47611d5:looped_eval/tair/launch.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	"""Run one TAIR text-spotting evaluation (TESTR or ABCNet v2) on a directory of restored images.
     2	
     3	Runs INSIDE the spotter's conda env (TESTR_tair / abcnet_tair), started by looped_eval/ocr_tair.py
     4	as `<env python> -I launch.py ...` from a private working directory:
     5	  * -I keeps this file's directory off sys.path (so nothing here can shadow their modules) and
     6	    ignores PYTHON* environment variables; bytecode writing is disabled below, so their checkout
     7	    is never written to.
     8	  * `adet` is imported from the env's develop install of the TAIR_eval checkout.
     9	  * The repo's own tools/train_net.py is loaded by path (its `if __name__ == "__main__"` block does
    10	    not run) and its main(args) is called exactly as `train_net.py --eval-only` would (one GPU:
    11	    detectron2's launch() calls main directly in that case).
    12	  * The dataset is registered at runtime with the repo's register_text_instances and the same
    13	    metadata as builtin.py, under a name keeping the samtext_lvN / real_benchmark prefix that
    14	    the evaluator matches by substring.
    15	  * The evaluator writes temp_all_det_cors.txt, temp_det_results/, final_temp_det_results/,
    16	    (full_final_temp_det_results/,) det.zip (det_full.zip) relative to the working directory:
    17	    the private cwd keeps concurrent jobs apart. Ground truth and lexicon paths are absolute in
    18	    their code. EVAL_DETAILS_DIR / EVAL_SAVE_DETAILS come from the caller's environment.
    19	  * Path remap (--remap OLD=NEW): both repos hardcode ground-truth and lexicon paths, and their
    20	    develop installs point, under /mnt/dataset1/hyunbin/TAIR_eval, which no longer exists (the tree
    21	    is now at /mnt/nvme1n1/hyunbin/TAIR_eval). The repo is put on sys.path explicitly, and
    22	    open / io.open / os.path.exists / os.path.isfile are wrapped IN THIS PROCESS ONLY so paths under
    23	    OLD resolve under NEW. Every remapped path is printed once (TAIR_REMAP ...). No file of theirs
    24	    is changed. A symlink OLD -> NEW would make this unnecessary.
    25	Python 3.8 compatible (TESTR_tair).
    26	"""
    27	import argparse
    28	import builtins
    29	import importlib.util
    30	import io
    31	import os
    32	import sys
    33	
    34	sys.dont_write_bytecode = True
    35	
    36	
    37	def install_remap(old, new):
    38	    """Process-local path translation old/... -> new/... for open, io.open, os.path.exists/isfile."""
    39	    old, new = old.rstrip('/') + '/', new.rstrip('/') + '/'
    40	    seen = set()
    41	
    42	    def tr(path):
    43	        if isinstance(path, (str, os.PathLike)):
    44	            sp = os.fspath(path)
    45	            if isinstance(sp, str) and sp.startswith(old):
    46	                out = new + sp[len(old):]
    47	                if sp not in seen:
    48	                    seen.add(sp)
    49	                    print('TAIR_REMAP %s -> %s' % (sp, out), flush=True)
    50	                return out
    51	        return path
    52	
    53	    def wrap(fn):
    54	        def inner(path, *args, **kwargs):
    55	            return fn(tr(path), *args, **kwargs)
    56	        inner.__wrapped__ = fn
    57	        return inner
    58	    builtins.open = io.open = wrap(builtins.open)
    59	    os.path.exists = wrap(os.path.exists)
    60	    os.path.isfile = wrap(os.path.isfile)
    61	
    62	
    63	def main():
    64	    p = argparse.ArgumentParser()
    65	    p.add_argument('--repo', required=True)
    66	    p.add_argument('--config', required=True)
    67	    p.add_argument('--weights', required=True)
    68	    p.add_argument('--name', required=True, help='dataset name to register (keeps the GT prefix)')
    69	    p.add_argument('--coco_json', required=True)
    70	    p.add_argument('--image_root', required=True)
    71	    p.add_argument('--output_dir', required=True)
    72	    p.add_argument('--use_lexicon', choices=['True', 'False'], default=None, help='TESTR only')
    73	    p.add_argument('--check_only', action='store_true', help='import, register, build cfg and evaluator; no model')
    74	    p.add_argument('--remap', default=None, metavar='OLD=NEW', help='process-local path translation')
    75	    a = p.parse_args()
    76	    if a.remap:
    77	        old, new = a.remap.split('=', 1)
    78	        install_remap(old, new)
    79	    sys.path.insert(0, a.repo)  # their develop install points at the old location
    80	    assert os.path.realpath(os.getcwd()) != os.path.realpath(a.repo), 'run from a private working directory'
    81	
    82	    spec = importlib.util.spec_from_file_location('tair_train_net', os.path.join(a.repo, 'tools', 'train_net.py'))
    83	    tn = importlib.util.module_from_spec(spec)
    84	    spec.loader.exec_module(tn)
    85	
    86	    import adet
    87	    from adet.data.builtin import metadata_text
    88	    from adet.data.datasets.text import register_text_instances
    89	    from detectron2.data import DatasetCatalog
    90	    from detectron2.engine import default_argument_parser
    91	    assert os.path.realpath(adet.__file__).startswith(os.path.realpath(a.repo)), (adet.__file__, a.repo)
    92	    assert a.name not in DatasetCatalog.list(), 'dataset name already registered: ' + a.name
    93	    register_text_instances(a.name, metadata_text, a.coco_json, a.image_root)
    94	
    95	    opts = ['DATASETS.TEST', "('%s',)" % a.name, 'MODEL.WEIGHTS', a.weights, 'OUTPUT_DIR', a.output_dir]
    96	    if a.use_lexicon is not None:
    97	        opts += ['TEST.USE_LEXICON', a.use_lexicon]
    98	    args = default_argument_parser().parse_args(['--eval-only', '--config-file', a.config] + opts)
    99	    print('TAIR_LAUNCH adet=%s cwd=%s args=%s' % (adet.__file__, os.getcwd(), args), flush=True)
   100	
   101	    if a.check_only:
   102	        cfg = tn.setup(args)
   103	        ev = tn.Trainer.build_evaluator(cfg, a.name, os.path.join(a.output_dir, 'inference'))
   104	        evs = getattr(ev, '_evaluators', [ev])
   105	        gt = [getattr(e, '_text_eval_gt_path', None) for e in evs]
   106	        n = len(DatasetCatalog.get(a.name))
   107	        import zipfile
   108	        nz = [len(zipfile.ZipFile(g).namelist()) for g in gt if g]
   109	        print('TAIR_CHECK gt_zip=%s gt_files=%s n_images=%d weights=%s weights_exist=%s'
   110	              % (gt, nz, n, cfg.MODEL.WEIGHTS, os.path.isfile(cfg.MODEL.WEIGHTS)), flush=True)
   111	        return
   112	    tn.main(args)
   113	    print('TAIR_LAUNCH_DONE', flush=True)
   114	
   115	
   116	if __name__ == '__main__':
   117	    main()

exec
/bin/bash -lc 'git show 47611d5:looped_eval/ocr_tair.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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
    29	from looped_eval.ocr_common import prf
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
   100	    """Per ground-truth instance outcomes from the per-sample details JSONs."""
   101	    out = []
   102	    for path in sorted(glob.glob(os.path.join(details_dir, '*.json'))):
   103	        with open(path, encoding='utf-8') as f:
   104	            d = json.load(f)
   105	        stem = os.path.splitext(os.path.basename(d['sample_id']))[0]
   106	        for m in d['matches']:
   107	            out.append({'stem': stem, 'gt_idx': m['gt_idx'], 'gt_text': m['gt_text'],
   108	                        'outcome': 'correct' if m['text_exact'] else 'wrong_text', 'correct': bool(m['text_exact']),
   109	                        'pred': m['det_text'], 'ned': m['ned'], 'iou': m['iou']})
   110	        for u in d['unmatched_gt']:
   111	            out.append({'stem': stem, 'gt_idx': u['gt_idx'], 'gt_text': u['gt_text'], 'outcome': 'missed',
   112	                        'correct': False, 'pred': None, 'ned': None, 'iou': None})
   113	    return sorted(out, key=lambda r: (r['stem'], r['gt_idx']))
   114	
   115	
   116	def restricted(per_image, stems):
   117	    keep = [r for r in per_image if r['stem'] in stems]
   118	    tot = {k: sum(r[k] for r in keep) for k in ('gt_care', 'det_care', 'e2e_correct', 'det_correct')}
   119	    p, r, f = prf(tot['e2e_correct'], tot['det_care'], tot['gt_care'])
   120	    dp, dr, df = prf(tot['det_correct'], tot['det_care'], tot['gt_care'])
   121	    return {'n_images': len(keep), **tot, 'e2e': {'precision': p, 'recall': r, 'hmean': f},
   122	            'det': {'precision': dp, 'recall': dr, 'hmean': df}}
   123	
   124	
   125	def collect(out_dir, spotter, dataset, lexicon):
   126	    """Parse a finished run directory into the result record."""
   127	    with open(os.path.join(out_dir, 'run.log'), encoding='utf-8', errors='replace') as f:
   128	        log = f.read()
   129	    stems = {os.path.splitext(n)[0] for n in expected_files(dataset)}
   130	    # ABCNet v2 writes details per lexicon mode into sub-directories; TESTR directly.
   131	    sub = {'testr': {'e2e_full' if lexicon else 'e2e_none': ''},
   132	           'abcnet': {'e2e_none': 'non_lexicon', 'e2e_full': 'lexicon'}}[spotter]
   133	    modes = {}
   134	    for mode, d in sub.items():
   135	        ddir = os.path.join(out_dir, 'details', d)
   136	        per_image = read_summary_csv(os.path.join(ddir, 'summary.csv'))
   137	        modes[mode] = {'restricted': restricted(per_image, stems), 'per_image': per_image,
   138	                       'instances': [r for r in read_instances(ddir) if r['stem'] in stems]}
   139	    lexicon_missing = ('lexicon/pair file not found' in log) or ('lexicon file at' in log and 'was empty' in log)
   140	    m = re.search(r'Total inference time: ([0-9:.]+) \(([0-9.]+) s / (?:img|iter)', log)
   141	    return {'spotter': spotter, 'dataset': dataset, 'lexicon_run': lexicon,
   142	            'protocol': protocol_numbers(parse_copypaste(log), spotter, lexicon),
   143	            'lexicon_invalid': bool(lexicon_missing), 'sec_per_image': float(m.group(2)) if m else None,
   144	            'modes': modes}
   145	
   146	
   147	# ----------------------------------------------------------------------------- running
   148	
   149	def image_dir_fingerprint(image_dir, names):
   150	    h = hashlib.sha256()
   151	    for n in names:
   152	        h.update(n.encode())
   153	        with open(os.path.join(image_dir, n), 'rb') as f:
   154	            h.update(hashlib.sha256(f.read()).digest())
   155	    return h.hexdigest()
   156	
   157	
   158	def build_command(spotter, dataset, image_dir, out_dir, lexicon=False):
   159	    s, (prefix, family, coco) = SPOTTERS[spotter], TAIR_DATASETS[dataset]
   160	    name = f'{prefix}__lvosr_{hashlib.sha1(os.path.realpath(image_dir).encode()).hexdigest()[:12]}'
   161	    cmd = [s['python'], '-I', LAUNCH, '--repo', s['repo'], '--config', os.path.join(s['repo'], s['config']),
   162	           '--weights', os.path.join(s['repo'], s['weights']), '--name', name, '--coco_json', coco,
   163	           '--image_root', os.path.realpath(image_dir), '--output_dir', os.path.join(out_dir, 'd2')]
   164	    if spotter == 'testr':
   165	        cmd += ['--use_lexicon', 'True' if lexicon else 'False']
   166	    elif lexicon:
   167	        raise ValueError('ABCNet v2 scores with and without lexicon in one run; do not pass --lexicon')
   168	    if not os.path.isdir(OLD_ROOT):
   169	        cmd += ['--remap', f'{OLD_ROOT}={TAIR_ROOT}']
   170	    return cmd, name
   171	
   172	
   173	def unit_of(image_dir):
   174	    """The eval_looped unit an export directory belongs to (<unit>_export next to <unit>.summary.json):
   175	    its checkpoint identity and settings, or None for a directory not written by eval_looped."""
   176	    d = os.path.realpath(image_dir)
   177	    if not d.endswith('_export') or not os.path.isfile(d[:-len('_export')] + '.summary.json'):
   178	        return None
   179	    with open(d[:-len('_export')] + '.summary.json') as f:
   180	        s = json.load(f)
   181	    m = s.get('manifest') or {}
   182	    return {'tag': s.get('tag'), 'dataset': s.get('dataset'), 'seed': s.get('seed'), 'n_steps': s.get('n_steps'),
   183	            'n_loops': s.get('n_loops'), 'color_fix': s.get('color_fix'),
   184	            'identity': [m['weights_sha256'], m['args_json_sha256']] if m else None}
   185	
   186	
   187	def run(spotter, dataset, image_dir, out_dir, gpu, lexicon=False):
   188	    names = expected_files(dataset)
   189	    have = sorted(f for f in os.listdir(image_dir) if f.endswith('.png'))
   190	    if have != names:
   191	        raise SystemExit(f'{image_dir}: image names differ from {TAIR_DATASETS[dataset][2]} '
   192	                         f'({len(set(names) - set(have))} missing, {len(set(have) - set(names))} extra)')
   193	    if os.path.exists(os.path.join(out_dir, 'result.json')):
   194	        raise SystemExit(f'{out_dir}/result.json exists; use a new --out')
   195	    work = os.path.join(out_dir, 'work')
   196	    os.makedirs(work, exist_ok=False)  # a fresh private cwd per job (their scratch files live here)
   197	    cmd, name = build_command(spotter, dataset, image_dir, out_dir, lexicon)
   198	    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), EVAL_SAVE_DETAILS='1',
   199	               EVAL_DETAILS_DIR=os.path.join(out_dir, 'details'))
   200	    t0 = time.time()
   201	    with open(os.path.join(out_dir, 'run.log'), 'w') as log:
   202	        rc = subprocess.call(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
   203	    if rc != 0:
   204	        raise SystemExit(f'{spotter} on {dataset} failed (rc={rc}); see {out_dir}/run.log')
   205	    res = collect(out_dir, spotter, dataset, lexicon)
   206	    unit = unit_of(image_dir)
   207	    if unit is not None and unit['dataset'] != dataset:
   208	        raise SystemExit(f'{image_dir} belongs to a {unit["dataset"]} unit, not {dataset}')
   209	    res.update(images=os.path.realpath(image_dir), images_sha256=image_dir_fingerprint(image_dir, names), unit=unit,
   210	               registered_name=name, command=cmd, wall_seconds=time.time() - t0)
   211	    tmp = os.path.join(out_dir, 'result.json.tmp')
   212	    with open(tmp, 'w') as f:
   213	        json.dump(res, f, indent=1, allow_nan=False)
   214	    os.replace(tmp, os.path.join(out_dir, 'result.json'))
   215	    return res
   216	
   217	
   218	def main(argv=None):
   219	    p = argparse.ArgumentParser(description='TAIR spotting evaluation of one restored-image directory')
   220	    p.add_argument('--images', required=True)
   221	    p.add_argument('--dataset', required=True, choices=sorted(TAIR_DATASETS))
   222	    p.add_argument('--spotter', required=True, choices=sorted(SPOTTERS))
   223	    p.add_argument('--out', required=True)
   224	    p.add_argument('--gpu', required=True)
   225	    p.add_argument('--lexicon', action='store_true', help='TESTR only: lexicon-constrained run')
   226	    a = p.parse_args(argv)
   227	    res = run(a.spotter, a.dataset, a.images, a.out, a.gpu, a.lexicon)
   228	    print(json.dumps({'protocol': res['protocol'],
   229	                      'restricted': {m: v['restricted'] for m, v in res['modes'].items()}}, indent=1))
   230	
   231	
   232	if __name__ == '__main__':
   233	    main()

exec
/bin/bash -lc 'git show 47611d5:looped_eval/ocr_regions.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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
    15	from looped_eval.ocr_common import cer, normalize, strata, word_correct
    16	from looped_eval.text_regions import instances_for
    17	
    18	
    19	def rectify(img, polygon, out_h=32, max_w=1024):
    20	    """Rectified crop (out_h, W, 3) uint8 of a 16-point text polygon; other point counts use the
    21	    minimum-area rectangle."""
    22	    p = np.asarray(polygon, dtype=np.float32)
    23	    if len(p) != 16:
    24	        rect = cv2.minAreaRect(p)
    25	        box = cv2.boxPoints(rect)
    26	        # order: top-left, top-right, bottom-right, bottom-left along the longer side
    27	        s, d = box.sum(1), np.diff(box, axis=1).ravel()
    28	        tl, br, tr, bl = box[np.argmin(s)], box[np.argmax(s)], box[np.argmin(d)], box[np.argmax(d)]
    29	        top, bottom = np.stack([tl, tr]), np.stack([bl, br])
    30	    else:
    31	        top, bottom = p[:8], p[8:][::-1]
    32	    strips = []
    33	    for i in range(len(top) - 1):
    34	        q = np.stack([top[i], top[i + 1], bottom[i + 1], bottom[i]]).astype(np.float32)
    35	        seg_len = 0.5 * (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]))
    36	        seg_h = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
    37	        w = max(1, int(round(seg_len * out_h / max(seg_h, 1e-3))))
    38	        dst = np.float32([[0, 0], [w, 0], [w, out_h], [0, out_h]])
    39	        M = cv2.getPerspectiveTransform(q, dst)
    40	        strips.append(cv2.warpPerspective(img, M, (w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
    41	    out = np.concatenate(strips, axis=1)
    42	    if out.shape[1] > max_w:
    43	        out = cv2.resize(out, (max_w, out_h), interpolation=cv2.INTER_AREA)
    44	    return out
    45	
    46	
    47	def region_ocr(images, dataset, recognise, batch=64, include_out_of_charset=False):
    48	    """Per-instance rows for restored images {stem: HxWx3 uint8} of an annotated dataset."""
    49	    stems = sorted(images)
    50	    inst = instances_for(dataset, stems)
    51	    if inst is None:
    52	        raise ValueError(f'{dataset} has no text annotations')
    53	    jobs = []
    54	    for stem, instances in zip(stems, inst):
    55	        for i, t in enumerate(instances):
    56	            jobs.append((stem, i, t))
    57	    preds = []
    58	    for b0 in range(0, len(jobs), batch):
    59	        crops = [rectify(images[s], t['polygon']) for s, _, t in jobs[b0:b0 + batch]]
    60	        out = recognise(crops)
    61	        assert len(out) == len(crops), 'recogniser returned a different number of results'
    62	        preds.extend(out)
    63	    rows = []
    64	    for (stem, i, t), (text, conf) in zip(jobs, preds):
    65	        st = strata(t, dataset)
    66	        scored = st['in_charset'] or include_out_of_charset
    67	        rows.append({'stem': stem, 'gt_idx': i, 'gt_text': t['text'], 'gt_norm': normalize(t['text']),
    68	                     'pred': text, 'pred_norm': normalize(text), 'confidence': float(conf),
    69	                     'correct': bool(word_correct(t['text'], text)) if scored else None,
    70	                     'cer': cer(t['text'], text) if scored else None, **st})
    71	    return rows
    72	
    73	
    74	def summarize(rows):
    75	    scored = [r for r in rows if r['correct'] is not None]
    76	    return {'n_instances': len(rows), 'n_scored': len(scored),
    77	            'n_out_of_charset': sum(1 for r in rows if not r['in_charset']),
    78	            'word_accuracy': float(np.mean([r['correct'] for r in scored])) if scored else None,
    79	            'cer': float(np.mean([r['cer'] for r in scored])) if scored else None,
    80	            'normalisation': 'NFKC, upper-case, strip surrounding whitespace and the TAIR special characters '
    81	                             '!?.:,*"()·[]/\' at both ends; inner punctuation kept; non-ASCII ground truth excluded'}

exec
/bin/bash -lc 'git show 47611d5:looped_eval/ocr_analyze.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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
    13	"""
    14	import argparse
    15	import json
    16	import os
    17	
    18	import numpy as np
    19	
    20	from looped_eval.analyze import cluster_bootstrap, source_of
    21	from looped_eval.ocr_common import cluster_bootstrap_prf_diff, strata, transition_table
    22	from looped_eval.ocr_tair import expected_files
    23	from looped_eval.text_regions import instances_for
    24	
    25	STRATA = ('height_bin', 'length_bin', 'kind', 'level')
    26	
    27	
    28	def with_strata(rows, dataset):
    29	    """Adds strata fields from the annotations to TAIR instance rows; checks the GT strings agree."""
    30	    stems = sorted({r['stem'] for r in rows})
    31	    ann = dict(zip(stems, instances_for(dataset, stems)))
    32	    out = []
    33	    for r in rows:
    34	        t = ann[r['stem']][r['gt_idx']]
    35	        if t['text'] != r['gt_text']:
    36	            raise ValueError(f'{r["stem"]}#{r["gt_idx"]}: protocol GT {r["gt_text"]!r} != annotation {t["text"]!r}')
    37	        out.append({**r, **strata(t, dataset)})
    38	    return out
    39	
    40	
    41	def tables(rows_a, rows_b):
    42	    return {'all': transition_table(rows_a, rows_b)['all'],
    43	            **{by: transition_table(rows_a, rows_b, by) for by in STRATA}}
    44	
    45	
    46	def check_units(res_a, res_b, same_checkpoint=True, allow_unverified=False):
    47	    """Both runs must come from eval_looped units with a checkpoint identity, the same seed, steps and
    48	    colour fix, and (same_checkpoint) the same identity. Returns identity_verified."""
    49	    ua, ub = res_a.get('unit'), res_b.get('unit')
    50	    if not (ua and ub and ua['identity'] and ub['identity']):
    51	        if allow_unverified:
    52	            return False
    53	        raise ValueError('a run has no eval_looped unit identity; pass allow_unverified=True to compare anyway')
    54	    for k in ('seed', 'n_steps', 'color_fix', 'dataset'):
    55	        if ua[k] != ub[k]:
    56	            raise ValueError(f'runs come from units with different {k}: {ua[k]} vs {ub[k]}')
    57	    if same_checkpoint and ua['identity'] != ub['identity']:
    58	        raise ValueError('runs come from different checkpoints')
    59	    return True
    60	
    61	
    62	def compare_tair(res_a, res_b, mode='e2e_none', n_boot=10000, seed=0, same_checkpoint=True, allow_unverified=False):
    63	    for k in ('spotter', 'dataset'):
    64	        if res_a[k] != res_b[k]:
    65	            raise ValueError(f'runs differ in {k}: {res_a[k]} vs {res_b[k]}')
    66	    verified = check_units(res_a, res_b, same_checkpoint, allow_unverified)
    67	    ma, mb = res_a['modes'][mode], res_b['modes'][mode]
    68	    pa = {r['stem']: r for r in ma['per_image']}
    69	    pb = {r['stem']: r for r in mb['per_image']}
    70	    images = {os.path.splitext(n)[0] for n in expected_files(res_a['dataset'])}  # this dataset's images only
    71	    keep = sorted(s for s in pa if s in pb and s in images)
    72	    if len(keep) != len(images):
    73	        raise ValueError(f'per-image counts cover {len(keep)} of {len(images)} images')
    74	    ca = [[pa[s]['e2e_correct'], pa[s]['det_care'], pa[s]['gt_care']] for s in keep]
    75	    cb = [[pb[s]['e2e_correct'], pb[s]['det_care'], pb[s]['gt_care']] for s in keep]
    76	    ds = res_a['dataset']
    77	    ra, rb = with_strata(ma['instances'], ds), with_strata(mb['instances'], ds)
    78	    return {'spotter': res_a['spotter'], 'dataset': ds, 'mode': mode, 'identity_verified': verified,
    79	            'e2e_hmean_diff': cluster_bootstrap_prf_diff(ca, cb, [source_of(s, ds) for s in keep], n_boot, seed),
    80	            'transitions': tables(ra, rb)}
    81	
    82	
    83	def compare_region_rows(rows_a, rows_b, dataset, n_boot=10000, seed=0):
    84	    ia = {(r['stem'], r['gt_idx']): r for r in rows_a if r['correct'] is not None}
    85	    ib = {(r['stem'], r['gt_idx']): r for r in rows_b if r['correct'] is not None}
    86	    if set(ia) != set(ib):
    87	        raise ValueError('scored instance sets differ')
    88	    keys = sorted(ia)
    89	    d = np.array([float(ib[k]['correct']) - float(ia[k]['correct']) for k in keys])
    90	    return {'accuracy_diff': cluster_bootstrap(d, [source_of(k[0], dataset) for k in keys], n_boot, seed),
    91	            'transitions': tables([ia[k] for k in keys], [ib[k] for k in keys])}
    92	
    93	
    94	def main(argv=None):
    95	    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    96	    p.add_argument('--a', required=True, help='result.json of run A (e.g. 1 pass)')
    97	    p.add_argument('--b', required=True, help='result.json of run B')
    98	    p.add_argument('--mode', default='e2e_none', choices=['e2e_none', 'e2e_full'])
    99	    p.add_argument('--n_boot', type=int, default=10000)
   100	    p.add_argument('--out', default=None)
   101	    p.add_argument('--control', action='store_true', help='B is a different (control) checkpoint')
   102	    p.add_argument('--allow_unverified_identity', action='store_true')
   103	    a = p.parse_args(argv)
   104	    with open(a.a) as f:
   105	        ra = json.load(f)
   106	    with open(a.b) as f:
   107	        rb = json.load(f)
   108	    res = compare_tair(ra, rb, a.mode, a.n_boot, same_checkpoint=not a.control,
   109	                       allow_unverified=a.allow_unverified_identity)
   110	    print(json.dumps({k: res[k] for k in ('spotter', 'dataset', 'mode', 'e2e_hmean_diff')}, indent=1))
   111	    print(json.dumps(res['transitions']['all'], indent=1))
   112	    if a.out:
   113	        with open(a.out, 'w') as f:
   114	            json.dump(res, f, indent=1, allow_nan=False)
   115	    return res
   116	
   117	
   118	if __name__ == '__main__':
   119	    main()

exec
/bin/bash -lc 'git show 47611d5:tests/test_eval_ocr.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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
    27	
    28	FIX_STEMS = ['sa_827563_crop_0', 'sa_827622_crop_0', 'sa_828073_crop_1']
    29	
    30	
    31	# --------------------------------------------------------------------------- parsing real outputs
    32	
    33	def test_parse_copypaste_real_logs():
    34	    with open(os.path.join(FIX, 'testr_samtext_lv1', 'run.log')) as f:
    35	        t = O.parse_copypaste(f.read())
    36	    assert t['E2E_RESULTS'] == {'precision': 0.4244, 'recall': 0.2520, 'hmean': 0.3163}
    37	    assert t['DETECTION_ONLY_RESULTS']['hmean'] == 0.6536
    38	    assert O.protocol_numbers(t, 'testr', lexicon=False) == {'det': t['DETECTION_ONLY_RESULTS'],
    39	                                                             'e2e_none': t['E2E_RESULTS']}
    40	    assert set(O.protocol_numbers(t, 'testr', lexicon=True)) == {'det', 'e2e_full'}
    41	    with open(os.path.join(FIX, 'abcnet_samtext_lv1', 'run.log')) as f:
    42	        a = O.parse_copypaste(f.read())
    43	    p = O.protocol_numbers(a, 'abcnet', lexicon=False)
    44	    assert p['e2e_none']['hmean'] == 0.3069 and p['e2e_full']['hmean'] == 0.0595 and p['det']['hmean'] == 0.6722
    45	
    46	
    47	def _run_dir(tmp_path, which):
    48	    d = tmp_path / which
    49	    shutil.copytree(os.path.join(FIX, which), d)
    50	    return str(d)
    51	
    52	
    53	def test_collect_testr_fixture(tmp_path):
    54	    res = O.collect(_run_dir(tmp_path, 'testr_samtext_lv1'), 'testr', 'satext_lv1', lexicon=False)
    55	    assert res['protocol']['e2e_none']['hmean'] == 0.3163 and not res['lexicon_invalid']
    56	    assert res['sec_per_image'] == pytest.approx(0.088532)
    57	    m = res['modes']['e2e_none']
    58	    r = m['restricted']
    59	    assert (r['n_images'], r['gt_care'], r['det_care'], r['e2e_correct'], r['det_correct']) == (3, 4, 3, 1, 2)
    60	    assert r['e2e']['recall'] == pytest.approx(0.25) and r['e2e']['precision'] == pytest.approx(1 / 3)
    61	    out = {(i['stem'], i['gt_idx']): i['outcome'] for i in m['instances']}
    62	    assert out == {('sa_827563_crop_0', 0): 'missed', ('sa_827563_crop_0', 1): 'missed',
    63	                   ('sa_827622_crop_0', 0): 'correct', ('sa_828073_crop_1', 0): 'wrong_text'}
    64	
    65	
    66	def test_collect_abcnet_fixture_both_modes(tmp_path):
    67	    res = O.collect(_run_dir(tmp_path, 'abcnet_samtext_lv1'), 'abcnet', 'satext_lv1', lexicon=False)
    68	    assert set(res['modes']) == {'e2e_none', 'e2e_full'}
    69	    assert all(len(m['instances']) == 4 for m in res['modes'].values())
    70	
    71	
    72	def test_protocol_instances_are_annotation_instances(tmp_path):
    73	    res = O.collect(_run_dir(tmp_path, 'testr_samtext_lv1'), 'testr', 'satext_lv1', lexicon=False)
    74	    rows = OA.with_strata(res['modes']['e2e_none']['instances'], 'satext_lv1')
    75	    assert {r['gt_text'] for r in rows} == {t['text'] for s in FIX_STEMS for t in T.load_annotations('satext_lv1')[s]}
    76	    assert all(r['level'] == 'lv1' and r['height_bin'] for r in rows)
    77	    bad = [dict(rows[0], gt_text='different')]
    78	    with pytest.raises(ValueError, match='protocol GT'):
    79	        OA.with_strata(bad, 'satext_lv1')
    80	
    81	
    82	# --------------------------------------------------------------------------- runner plumbing
    83	
    84	def test_build_command(tmp_path):
    85	    cmd, name = O.build_command('testr', 'realtext', str(tmp_path), str(tmp_path / 'out'))
    86	    assert cmd[1] == '-I' and cmd[2] == O.LAUNCH and name.startswith('real_benchmark__lvosr_')
    87	    assert cmd[cmd.index('--use_lexicon') + 1] == 'False'
    88	    assert cmd[cmd.index('--coco_json') + 1].endswith('real_benchmark_jul/dataset_coco_png.json')
    89	    assert ('--remap' in cmd) == (not os.path.isdir(O.OLD_ROOT))
    90	    cmd, name = O.build_command('abcnet', 'satext_lv3', str(tmp_path), str(tmp_path / 'o'))
    91	    assert name.startswith('samtext_lv3__lvosr_') and '--use_lexicon' not in cmd
    92	    with pytest.raises(ValueError):
    93	        O.build_command('abcnet', 'satext_lv3', str(tmp_path), str(tmp_path / 'o'), lexicon=True)
    94	
    95	
    96	def test_expected_files_match_our_datasets():
    97	    from looped_eval.data import dataset_pairs
    98	    for ds, n in (('satext_lv1', 1000), ('realtext', 847)):
    99	        files = O.expected_files(ds)
   100	        pairs, _ = dataset_pairs(ds)
   101	        assert len(files) == n and files == sorted(p[0] + '.png' for p in pairs)
   102	
   103	
   104	def test_run_refuses_wrong_image_set(tmp_path):
   105	    (tmp_path / 'imgs').mkdir()
   106	    (tmp_path / 'imgs' / 'x.png').write_bytes(b'')
   107	    with pytest.raises(SystemExit, match='image names differ'):
   108	        O.run('testr', 'satext_lv1', str(tmp_path / 'imgs'), str(tmp_path / 'out'), gpu=0)
   109	    assert not (tmp_path / 'out').exists()
   110	
   111	
   112	@pytest.mark.parametrize('env', ['TESTR_tair', 'abcnet_tair'])
   113	def test_launcher_parses_under_env_python(env):
   114	    py = f'{O.CONDA}/{env}/bin/python'
   115	    if not os.path.isfile(py):
   116	        pytest.skip(f'{env} not present')
   117	    r = subprocess.run([py, '-I', '-c', 'import ast,sys; ast.parse(open(sys.argv[1]).read())', O.LAUNCH],
   118	                       capture_output=True, text=True)
   119	    assert r.returncode == 0, r.stderr
   120	
   121	
   122	# --------------------------------------------------------------------------- normalisation, strata, transitions
   123	
   124	def test_normalisation_and_cer():
   125	    assert C.normalize('  "Café,"  ') == 'CAFÉ'
   126	    assert C.normalize("(mike's)") == "MIKE'S"  # outer punctuation removed, inner kept
   127	    assert C.word_correct('Hotel.', 'HOTEL') and not C.word_correct('Hotel', None)
   128	    assert C.levenshtein('kitten', 'sitting') == 3
   129	    assert C.cer('ABCD', 'ABXD') == pytest.approx(0.25) and C.cer('', 'A') == 1.0
   130	    assert not C.in_charset('ГАЗПРОМ') and C.in_charset('54,462')
   131	
   132	
   133	def test_text_height_and_strata():
   134	    top = [[10 + 10 * i, 100] for i in range(8)]
   135	    bottom = [[10 + 10 * i, 120] for i in range(8)][::-1]
   136	    inst = {'polygon': top + bottom, 'text': '12-AB'}
   137	    assert C.text_height(inst['polygon']) == pytest.approx(20.0)
   138	    s = C.strata(inst, 'satext_lv2')
   139	    assert s['height_lq'] == pytest.approx(5.0) and s['height_bin'] == '4-8px'
   140	    assert s['length'] == 5 and s['length_bin'] == '4-6' and s['kind'] == 'mixed' and s['level'] == 'lv2'
   141	    assert C.strata({'polygon': top + bottom, 'text': '7'}, 'realtext')['length_bin'] == '1'
   142	    assert C.strata({'polygon': top + bottom, 'text': 'Exit'}, 'realtext')['kind'] == 'alphabetic'
   143	
   144	
   145	def test_transitions():
   146	    def r(stem, ok, pred, **kw):
   147	        return {'stem': stem, 'gt_idx': 0, 'correct': ok, 'pred': pred, **kw}
   148	    a = [r('a', True, 'X', h='s'), r('b', False, None, h='s'), r('c', False, 'Q', h='t'), r('d', False, 'Q', h='t'),
   149	         r('e', True, 'Y', h='t')]
   150	    b = [r('a', True, 'X'), r('b', False, None), r('c', False, 'q'), r('d', False, 'Z'), r('e', False, None)]
   151	    b = [dict(x, h=y['h']) for x, y in zip(b, a)]
   152	    t = C.transition_table(a, b)['all']
   153	    assert t == {'right->right': 1, 'wrong->right': 0, 'right->wrong': 1, 'wrong->same wrong': 2,
   154	                 'wrong->different wrong': 1}
   155	    by = C.transition_table(a, b, by='h')
   156	    assert by['s']['wrong->same wrong'] == 1 and by['t']['right->wrong'] == 1
   157	    with pytest.raises(ValueError):
   158	        C.transition_table(a, b[:-1])
   159	
   160	
   161	def test_prf_bootstrap_known_answers():
   162	    counts = [[1, 2, 2], [0, 1, 2], [2, 2, 3]]
   163	    r = C.cluster_bootstrap_prf_diff(counts, counts, ['a', 'a', 'b'], n_boot=200)
   164	    assert r['diff'] == 0 and r['lo'] == 0 and r['hi'] == 0
   165	    better = [[2, 2, 2], [2, 2, 2], [3, 3, 3]]  # B perfect
   166	    r = C.cluster_bootstrap_prf_diff(counts, better, ['a', 'b', 'c'], n_boot=500)
   167	    p, rr, f = C.prf(3, 5, 7)
   168	    assert r['diff'] == pytest.approx(1 - f) and r['lo'] <= r['diff'] <= r['hi'] and r['n_clusters'] == 3
   169	
   170	
   171	def test_compare_tair_end_to_end_synthetic():
   172	    ann = T.load_annotations('satext_lv1')
   173	    stems = [os.path.splitext(n)[0] for n in O.expected_files('satext_lv1')]
   174	
   175	    def res(flip):
   176	        per_image, inst = [], []
   177	        for k, s in enumerate(stems):
   178	            ok = [((k + i) % 3 == 0) != (flip and i == 0) for i in range(len(ann[s]))]
   179	            per_image.append({'stem': s, 'gt_care': len(ok), 'det_care': len(ok), 'e2e_correct': sum(ok),
   180	                              'det_correct': len(ok)})
   181	            inst += [{'stem': s, 'gt_idx': i, 'gt_text': t['text'], 'correct': c, 'pred': t['text'] if c else None,
   182	                      'outcome': 'correct' if c else 'missed'} for i, (t, c) in enumerate(zip(ann[s], ok))]
   183	        unit = {'seed': 0, 'n_steps': 1, 'color_fix': 'adain', 'dataset': 'satext_lv1', 'identity': ['w', 'j']}
   184	        return {'spotter': 'testr', 'dataset': 'satext_lv1', 'unit': unit,
   185	                'modes': {'e2e_none': {'per_image': per_image, 'instances': inst}}}
   186	    a, b = res(False), res(True)
   187	    out = OA.compare_tair(a, b, n_boot=200)
   188	    assert out['identity_verified'] is True
   189	    other = dict(b, unit=dict(b['unit'], identity=['w2', 'j']))
   190	    with pytest.raises(ValueError, match='different checkpoints'):
   191	        OA.compare_tair(a, other, n_boot=10)
   192	    assert OA.compare_tair(a, other, n_boot=10, same_checkpoint=False)['identity_verified'] is True
   193	    with pytest.raises(ValueError, match='different seed'):
   194	        OA.compare_tair(a, dict(b, unit=dict(b['unit'], seed=1)), n_boot=10)
   195	    with pytest.raises(ValueError, match='no eval_looped unit identity'):
   196	        OA.compare_tair(a, dict(b, unit=None), n_boot=10)
   197	    assert OA.compare_tair(a, dict(b, unit=None), n_boot=10, allow_unverified=True)['identity_verified'] is False
   198	    t = out['transitions']['all']
   199	    assert t['wrong->right'] + t['right->wrong'] == 1000  # instance 0 of every image flipped
   200	    assert sum(t.values()) == 2206 and set(out['transitions']) == {'all', 'height_bin', 'length_bin', 'kind', 'level'}
   201	    assert out['e2e_hmean_diff']['n_clusters'] == 986
   202	
   203	
   204	# --------------------------------------------------------------------------- region recognition
   205	
   206	def test_rectify_straight_and_curved():
   207	    img = np.zeros((100, 200, 3), np.uint8)
   208	    img[40:60, 20:100] = (255, 0, 0)
   209	    img[40:60, 100:180] = (0, 0, 255)
   210	    top = [[20 + 160 * i / 7, 40] for i in range(8)]
   211	    bottom = [[20 + 160 * i / 7, 60] for i in range(8)][::-1]
   212	    crop = R.rectify(img, top + bottom, out_h=32)
   213	    assert crop.shape[0] == 32 and abs(crop.shape[1] - 256) <= 7  # 160 x 20 at height 32
   214	    assert crop[16, 10, 0] > 200 and crop[16, -10, 2] > 200       # red left, blue right: reading order kept
   215	    # an arc keeps the text band: a curved polygon still yields a 32-high strip
   216	    arc_top = [[20 + 20 * i, 40 + 0.5 * (i - 3.5) ** 2] for i in range(8)]
   217	    arc_bot = [[x, y + 20] for x, y in arc_top][::-1]
   218	    assert R.rectify(img, arc_top + arc_bot).shape[0] == 32
   219	
   220	
   221	def test_region_ocr_with_fake_recogniser(tmp_path, monkeypatch):
   222	    ann = {'sa_1_crop_0': {'0': {'text_instances': [
   223	        {'text': 'AB', 'polygon': [[10 + 4 * i, 10] for i in range(8)] + [[10 + 4 * i, 20] for i in range(8)][::-1]},
   224	        {'text': 'ГА', 'polygon': [[10 + 4 * i, 30] for i in range(8)] + [[10 + 4 * i, 40] for i in range(8)][::-1]},
   225	        {'text': '7.', 'polygon': [[10 + 4 * i, 50] for i in range(8)] + [[10 + 4 * i, 60] for i in range(8)][::-1]}]}}}
   226	    (tmp_path / 'a.json').write_text(json.dumps(ann))
   227	    monkeypatch.setitem(T.ANNOTATIONS, 'toy', str(tmp_path / 'a.json'))
   228	    seen = []
   229	
   230	    def fake(crops):
   231	        seen.extend(c.shape for c in crops)
   232	        return [('ab', 0.9), ('XX', 0.5), ('1', 0.4)]
   233	    rows = R.region_ocr({'sa_1_crop_0': np.zeros((64, 64, 3), np.uint8)}, 'toy', fake)
   234	    assert [r['correct'] for r in rows] == [True, None, False] and all(h == 32 for h, _, _ in seen)
   235	    assert rows[2]['cer'] == 1.0 and rows[1]['in_charset'] is False
   236	    s = R.summarize(rows)
   237	    assert s['n_scored'] == 2 and s['word_accuracy'] == 0.5 and s['n_out_of_charset'] == 1
   238	    other = [dict(r, correct=(not r['correct']) if r['correct'] is not None else None) for r in rows]
   239	    cmp_ = OA.compare_region_rows(rows, other, 'satext_lv1', n_boot=100)
   240	    assert cmp_['accuracy_diff']['mean'] == 0.0 and cmp_['transitions']['all']['right->wrong'] == 1
   241	
   242	
   243	# --------------------------------------------------------------------------- image export in eval_looped
   244	
   245	def test_export_images_all_and_named(tmp_path, monkeypatch):
   246	    import test_eval_core as TC
   247	    E, fake, argv = TC._fake_setup(tmp_path, monkeypatch)
   248	    coco = {'images': [{'file_name': f'{s}.png'} for s in ('a', 'b', 'c')]}
   249	    (tmp_path / 'coco.json').write_text(json.dumps(coco))
   250	    monkeypatch.setitem(O.TAIR_DATASETS, 'toy', ('samtext_lv1', 'samtext', str(tmp_path / 'coco.json')))
   251	    monkeypatch.setitem(E.TAIR_DATASETS, 'toy', ('samtext_lv1', 'samtext', str(tmp_path / 'coco.json')))
   252	    TC._run(E, monkeypatch, argv + ['--export_images'])
   253	    out = tmp_path / 'out' / 'ck_ema' / 'toy'
   254	    assert sorted(os.listdir(out / 'seed0_steps1_loops1_nofix_export')) == ['a.png', 'b.png', 'c.png']
   255	    assert not (out / 'seed1_steps1_loops1_nofix_export').exists()  # seed 0 only
   256	    s0 = json.loads((out / 'seed0_steps1_loops1_nofix.summary.json').read_text())
   257	    assert s0['manifest']['export_images'] is True and s0['export_dir'].endswith('_export')
   258	    u = O.unit_of(s0['export_dir'])  # the OCR runner finds the unit (and its checkpoint) from the export dir
   259	    assert u['seed'] == 0 and u['n_loops'] == 1 and u['identity'] == [s0['manifest']['weights_sha256'],
   260	                                                                     s0['manifest']['args_json_sha256']]
   261	    assert O.unit_of(str(tmp_path)) is None
   262	    s1 = json.loads((out / 'seed1_steps1_loops1_nofix.summary.json').read_text())
   263	    assert s1['manifest']['export_images'] is False
   264	    # a finished unit without export, asked again with --export_images: manifest mismatch, loud
   265	    os.replace(out / 'seed0_steps1_loops1_nofix_export', tmp_path / 'moved')
   266	    s0['manifest']['export_images'] = False
   267	    (out / 'seed0_steps1_loops1_nofix.summary.json').write_text(json.dumps(s0))
   268	    with pytest.raises(SystemExit, match='export_images'):
   269	        TC._run(E, monkeypatch, argv + ['--export_images'])
   270	
   271	
   272	def test_export_name_check_against_coco(tmp_path, monkeypatch):
   273	    import eval_looped as E
   274	    (tmp_path / 'coco.json').write_text(json.dumps({'images': [{'file_name': f'{s}.png'} for s in 'abc']}))
   275	    monkeypatch.setitem(O.TAIR_DATASETS, 'toy2', ('samtext_lv1', 'samtext', str(tmp_path / 'coco.json')))
   276	    part = tmp_path / 'u_export.partial'
   277	    part.mkdir()
   278	    for s in ('a', 'z'):
   279	        (part / f'{s}.png').write_bytes(b'')
   280	    with pytest.raises(AssertionError, match='not in the TAIR coco json'):
   281	        E.finish_export(str(part), 'toy2', ['a', 'z'])
   282	    with pytest.raises(AssertionError, match='unexpected export contents'):
   283	        E.finish_export(str(part), 'toy2', ['a'])
   284	    os.remove(part / 'z.png')
   285	    for s in ('b', 'c'):
   286	        (part / f'{s}.png').write_bytes(b'')
   287	    final = E.finish_export(str(part), 'toy2', ['a', 'b', 'c'])
   288	    assert final.endswith('u_export') and sorted(os.listdir(final)) == ['a.png', 'b.png', 'c.png']

exec
/bin/bash -lc 'git show 47611d5:looped_eval/ocr_analyze.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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
    13	"""
    14	import argparse
    15	import json
    16	import os
    17	
    18	import numpy as np
    19	
    20	from looped_eval.analyze import cluster_bootstrap, source_of
    21	from looped_eval.ocr_common import cluster_bootstrap_prf_diff, strata, transition_table
    22	from looped_eval.ocr_tair import expected_files
    23	from looped_eval.text_regions import instances_for
    24	
    25	STRATA = ('height_bin', 'length_bin', 'kind', 'level')
    26	
    27	
    28	def with_strata(rows, dataset):
    29	    """Adds strata fields from the annotations to TAIR instance rows; checks the GT strings agree."""
    30	    stems = sorted({r['stem'] for r in rows})
    31	    ann = dict(zip(stems, instances_for(dataset, stems)))
    32	    out = []
    33	    for r in rows:
    34	        t = ann[r['stem']][r['gt_idx']]
    35	        if t['text'] != r['gt_text']:
    36	            raise ValueError(f'{r["stem"]}#{r["gt_idx"]}: protocol GT {r["gt_text"]!r} != annotation {t["text"]!r}')
    37	        out.append({**r, **strata(t, dataset)})
    38	    return out
    39	
    40	
    41	def tables(rows_a, rows_b):
    42	    return {'all': transition_table(rows_a, rows_b)['all'],
    43	            **{by: transition_table(rows_a, rows_b, by) for by in STRATA}}
    44	
    45	
    46	def check_units(res_a, res_b, same_checkpoint=True, allow_unverified=False):
    47	    """Both runs must come from eval_looped units with a checkpoint identity, the same seed, steps and
    48	    colour fix, and (same_checkpoint) the same identity. Returns identity_verified."""
    49	    ua, ub = res_a.get('unit'), res_b.get('unit')
    50	    if not (ua and ub and ua['identity'] and ub['identity']):
    51	        if allow_unverified:
    52	            return False
    53	        raise ValueError('a run has no eval_looped unit identity; pass allow_unverified=True to compare anyway')
    54	    for k in ('seed', 'n_steps', 'color_fix', 'dataset'):
    55	        if ua[k] != ub[k]:
    56	            raise ValueError(f'runs come from units with different {k}: {ua[k]} vs {ub[k]}')
    57	    if same_checkpoint and ua['identity'] != ub['identity']:
    58	        raise ValueError('runs come from different checkpoints')
    59	    return True
    60	
    61	
    62	def compare_tair(res_a, res_b, mode='e2e_none', n_boot=10000, seed=0, same_checkpoint=True, allow_unverified=False):
    63	    for k in ('spotter', 'dataset'):
    64	        if res_a[k] != res_b[k]:
    65	            raise ValueError(f'runs differ in {k}: {res_a[k]} vs {res_b[k]}')
    66	    verified = check_units(res_a, res_b, same_checkpoint, allow_unverified)
    67	    ma, mb = res_a['modes'][mode], res_b['modes'][mode]
    68	    pa = {r['stem']: r for r in ma['per_image']}
    69	    pb = {r['stem']: r for r in mb['per_image']}
    70	    images = {os.path.splitext(n)[0] for n in expected_files(res_a['dataset'])}  # this dataset's images only
    71	    keep = sorted(s for s in pa if s in pb and s in images)
    72	    if len(keep) != len(images):
    73	        raise ValueError(f'per-image counts cover {len(keep)} of {len(images)} images')
    74	    ca = [[pa[s]['e2e_correct'], pa[s]['det_care'], pa[s]['gt_care']] for s in keep]
    75	    cb = [[pb[s]['e2e_correct'], pb[s]['det_care'], pb[s]['gt_care']] for s in keep]
    76	    ds = res_a['dataset']
    77	    ra, rb = with_strata(ma['instances'], ds), with_strata(mb['instances'], ds)
    78	    return {'spotter': res_a['spotter'], 'dataset': ds, 'mode': mode, 'identity_verified': verified,
    79	            'e2e_hmean_diff': cluster_bootstrap_prf_diff(ca, cb, [source_of(s, ds) for s in keep], n_boot, seed),
    80	            'transitions': tables(ra, rb)}
    81	
    82	
    83	def compare_region_rows(rows_a, rows_b, dataset, n_boot=10000, seed=0):
    84	    ia = {(r['stem'], r['gt_idx']): r for r in rows_a if r['correct'] is not None}
    85	    ib = {(r['stem'], r['gt_idx']): r for r in rows_b if r['correct'] is not None}
    86	    if set(ia) != set(ib):
    87	        raise ValueError('scored instance sets differ')
    88	    keys = sorted(ia)
    89	    d = np.array([float(ib[k]['correct']) - float(ia[k]['correct']) for k in keys])
    90	    return {'accuracy_diff': cluster_bootstrap(d, [source_of(k[0], dataset) for k in keys], n_boot, seed),
    91	            'transitions': tables([ia[k] for k in keys], [ib[k] for k in keys])}
    92	
    93	
    94	def main(argv=None):
    95	    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    96	    p.add_argument('--a', required=True, help='result.json of run A (e.g. 1 pass)')
    97	    p.add_argument('--b', required=True, help='result.json of run B')
    98	    p.add_argument('--mode', default='e2e_none', choices=['e2e_none', 'e2e_full'])
    99	    p.add_argument('--n_boot', type=int, default=10000)
   100	    p.add_argument('--out', default=None)
   101	    p.add_argument('--control', action='store_true', help='B is a different (control) checkpoint')
   102	    p.add_argument('--allow_unverified_identity', action='store_true')
   103	    a = p.parse_args(argv)
   104	    with open(a.a) as f:
   105	        ra = json.load(f)
   106	    with open(a.b) as f:
   107	        rb = json.load(f)
   108	    res = compare_tair(ra, rb, a.mode, a.n_boot, same_checkpoint=not a.control,
   109	                       allow_unverified=a.allow_unverified_identity)
   110	    print(json.dumps({k: res[k] for k in ('spotter', 'dataset', 'mode', 'e2e_hmean_diff')}, indent=1))
   111	    print(json.dumps(res['transitions']['all'], indent=1))
   112	    if a.out:
   113	        with open(a.out, 'w') as f:
   114	            json.dump(res, f, indent=1, allow_nan=False)
   115	    return res
   116	
   117	
   118	if __name__ == '__main__':
   119	    main()

exec
/bin/bash -lc 'git show 47611d5:looped_eval/ocr_common.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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
    12	"""
    13	import unicodedata
    14	
    15	import numpy as np
    16	
    17	SPECIAL = '!?.:,*"()·[]/\''
    18	HEIGHT_BINS = [0, 4, 8, 16, float('inf')]    # text height in the LQ image, pixels
    19	LENGTH_BINS = [1, 2, 4, 7, float('inf')]     # characters: 1 | 2-3 | 4-6 | 7+
    20	LEVEL_OF = {'satext_lv1': 'lv1', 'satext_lv2': 'lv2', 'satext_lv3': 'lv3', 'realtext': 'realtext'}
    21	
    22	
    23	def normalize(s):
    24	    s = unicodedata.normalize('NFKC', s or '').upper().strip()
    25	    while s and s[0] in SPECIAL:
    26	        s = s[1:]
    27	    while s and s[-1] in SPECIAL:
    28	        s = s[:-1]
    29	    return s.strip()
    30	
    31	
    32	def in_charset(s):
    33	    return all(32 <= ord(c) < 127 for c in s)
    34	
    35	
    36	def levenshtein(a, b):
    37	    prev = list(range(len(b) + 1))
    38	    for i, ca in enumerate(a, 1):
    39	        cur = [i]
    40	        for j, cb in enumerate(b, 1):
    41	            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
    42	        prev = cur
    43	    return prev[-1]
    44	
    45	
    46	def cer(gt, pred):
    47	    """Character error rate of normalised strings: edit distance / max(1, len(gt))."""
    48	    g, p = normalize(gt), normalize(pred)
    49	    return levenshtein(g, p) / max(1, len(g))
    50	
    51	
    52	def word_correct(gt, pred):
    53	    return pred is not None and normalize(gt) == normalize(pred)
    54	
    55	
    56	def text_height(polygon):
    57	    """Height along the text of a 16-point polygon (8 top points, then 8 bottom points in reverse):
    58	    mean distance between top point i and bottom point 15 - i. Other point counts: the shorter side
    59	    of the minimum-area rectangle."""
    60	    p = np.asarray(polygon, dtype=np.float64)
    61	    if len(p) == 16:
    62	        return float(np.linalg.norm(p[:8] - p[::-1][:8], axis=1).mean())
    63	    import cv2
    64	    (_, _), (w, h), _ = cv2.minAreaRect(p.astype(np.float32))
    65	    return float(min(w, h))
    66	
    67	
    68	def _bin(v, edges, fmt):
    69	    for lo, hi in zip(edges[:-1], edges[1:]):
    70	        if lo <= v < hi:
    71	            return fmt(lo, hi)
    72	    raise ValueError(v)
    73	
    74	
    75	def strata(instance, dataset, scale=4):
    76	    """Stratification fields of one annotated instance."""
    77	    s = normalize(instance['text']).replace(' ', '')
    78	    h_lq = text_height(instance['polygon']) / scale
    79	    n = len(s)
    80	    return {
    81	        'height_lq': h_lq,
    82	        'height_bin': _bin(h_lq, HEIGHT_BINS, lambda lo, hi: f'{lo:g}-{hi:g}px' if hi != float('inf') else f'>={lo:g}px'),
    83	        'length': n,
    84	        'length_bin': _bin(max(n, 1), LENGTH_BINS,
    85	                           lambda lo, hi: f'{lo}' if hi - lo == 1 else (f'{lo}-{hi - 1}' if hi != float('inf') else f'{lo}+')),
    86	        'kind': 'numeric' if s.isdigit() else ('alphabetic' if s.isalpha() else 'mixed'),
    87	        'level': LEVEL_OF.get(dataset, dataset),
    88	        'in_charset': in_charset(instance['text']),
    89	    }
    90	
    91	
    92	def transition(a, b):
    93	    """Per-instance outcome change between two runs. a, b: {'correct': bool, 'pred': str or None}."""
    94	    if a['correct'] and b['correct']:
    95	        return 'right->right'
    96	    if b['correct']:
    97	        return 'wrong->right'
    98	    if a['correct']:
    99	        return 'right->wrong'
   100	    same = normalize(a['pred']) == normalize(b['pred']) if (a['pred'] is not None and b['pred'] is not None) \
   101	        else a['pred'] is None and b['pred'] is None
   102	    return 'wrong->same wrong' if same else 'wrong->different wrong'
   103	
   104	
   105	TRANSITIONS = ['right->right', 'wrong->right', 'right->wrong', 'wrong->same wrong', 'wrong->different wrong']
   106	
   107	
   108	def transition_table(rows_a, rows_b, by=None):
   109	    """Counts of transitions between two runs over the same instances, keyed (stem, gt_idx); optionally
   110	    split by a strata field. Rows need 'stem', 'gt_idx', 'correct', 'pred' and (for by) that field."""
   111	    ia = {(r['stem'], r['gt_idx']): r for r in rows_a}
   112	    ib = {(r['stem'], r['gt_idx']): r for r in rows_b}
   113	    if set(ia) != set(ib):
   114	        raise ValueError(f'instance sets differ: {len(set(ia) ^ set(ib))} not in both runs')
   115	    out = {}
   116	    for k in sorted(ia):
   117	        g = ia[k].get(by, 'all') if by else 'all'
   118	        t = out.setdefault(g, dict.fromkeys(TRANSITIONS, 0))
   119	        t[transition(ia[k], ib[k])] += 1
   120	    return out
   121	
   122	
   123	def prf(correct, n_det, n_gt):
   124	    p = correct / n_det if n_det else 0.0
   125	    r = correct / n_gt if n_gt else 0.0
   126	    return p, r, (2 * p * r / (p + r) if p + r else 0.0)
   127	
   128	
   129	def cluster_bootstrap_prf_diff(counts_a, counts_b, clusters, n_boot=10000, seed=0, alpha=0.05):
   130	    """Paired F (hmean) difference B - A recomputed from per-image counts of resampled source clusters.
   131	    counts_*: (N, 3) arrays of [correct, n_det, n_gt] per image in the same image order."""
   132	    ca, cb = np.asarray(counts_a, float), np.asarray(counts_b, float)
   133	    labels, inv = np.unique(np.asarray(clusters), return_inverse=True)
   134	    K = len(labels)
   135	    sa = np.stack([np.bincount(inv, weights=ca[:, j], minlength=K) for j in range(3)], 1)
   136	    sb = np.stack([np.bincount(inv, weights=cb[:, j], minlength=K) for j in range(3)], 1)
   137	    f = lambda s: prf(*s)[2]  # noqa: E731
   138	    point = f(sb.sum(0)) - f(sa.sum(0))
   139	    rng = np.random.default_rng(seed)
   140	    est = np.empty(n_boot)
   141	    for b in range(n_boot):
   142	        w = np.bincount(rng.integers(0, K, K), minlength=K).astype(float)
   143	        est[b] = f(w @ sb) - f(w @ sa)
   144	    lo, hi = np.percentile(est, [100 * alpha / 2, 100 * (1 - alpha / 2)])
   145	    return {'diff': float(point), 'lo': float(lo), 'hi': float(hi), 'n_images': int(len(ca)), 'n_clusters': int(K)}

exec
/bin/bash -lc 'git show 47611d5:looped_eval/ocr_regions.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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
    15	from looped_eval.ocr_common import cer, normalize, strata, word_correct
    16	from looped_eval.text_regions import instances_for
    17	
    18	
    19	def rectify(img, polygon, out_h=32, max_w=1024):
    20	    """Rectified crop (out_h, W, 3) uint8 of a 16-point text polygon; other point counts use the
    21	    minimum-area rectangle."""
    22	    p = np.asarray(polygon, dtype=np.float32)
    23	    if len(p) != 16:
    24	        rect = cv2.minAreaRect(p)
    25	        box = cv2.boxPoints(rect)
    26	        # order: top-left, top-right, bottom-right, bottom-left along the longer side
    27	        s, d = box.sum(1), np.diff(box, axis=1).ravel()
    28	        tl, br, tr, bl = box[np.argmin(s)], box[np.argmax(s)], box[np.argmin(d)], box[np.argmax(d)]
    29	        top, bottom = np.stack([tl, tr]), np.stack([bl, br])
    30	    else:
    31	        top, bottom = p[:8], p[8:][::-1]
    32	    strips = []
    33	    for i in range(len(top) - 1):
    34	        q = np.stack([top[i], top[i + 1], bottom[i + 1], bottom[i]]).astype(np.float32)
    35	        seg_len = 0.5 * (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]))
    36	        seg_h = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
    37	        w = max(1, int(round(seg_len * out_h / max(seg_h, 1e-3))))
    38	        dst = np.float32([[0, 0], [w, 0], [w, out_h], [0, out_h]])
    39	        M = cv2.getPerspectiveTransform(q, dst)
    40	        strips.append(cv2.warpPerspective(img, M, (w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
    41	    out = np.concatenate(strips, axis=1)
    42	    if out.shape[1] > max_w:
    43	        out = cv2.resize(out, (max_w, out_h), interpolation=cv2.INTER_AREA)
    44	    return out
    45	
    46	
    47	def region_ocr(images, dataset, recognise, batch=64, include_out_of_charset=False):
    48	    """Per-instance rows for restored images {stem: HxWx3 uint8} of an annotated dataset."""
    49	    stems = sorted(images)
    50	    inst = instances_for(dataset, stems)
    51	    if inst is None:
    52	        raise ValueError(f'{dataset} has no text annotations')
    53	    jobs = []
    54	    for stem, instances in zip(stems, inst):
    55	        for i, t in enumerate(instances):
    56	            jobs.append((stem, i, t))
    57	    preds = []
    58	    for b0 in range(0, len(jobs), batch):
    59	        crops = [rectify(images[s], t['polygon']) for s, _, t in jobs[b0:b0 + batch]]
    60	        out = recognise(crops)
    61	        assert len(out) == len(crops), 'recogniser returned a different number of results'
    62	        preds.extend(out)
    63	    rows = []
    64	    for (stem, i, t), (text, conf) in zip(jobs, preds):
    65	        st = strata(t, dataset)
    66	        scored = st['in_charset'] or include_out_of_charset
    67	        rows.append({'stem': stem, 'gt_idx': i, 'gt_text': t['text'], 'gt_norm': normalize(t['text']),
    68	                     'pred': text, 'pred_norm': normalize(text), 'confidence': float(conf),
    69	                     'correct': bool(word_correct(t['text'], text)) if scored else None,
    70	                     'cer': cer(t['text'], text) if scored else None, **st})
    71	    return rows
    72	
    73	
    74	def summarize(rows):
    75	    scored = [r for r in rows if r['correct'] is not None]
    76	    return {'n_instances': len(rows), 'n_scored': len(scored),
    77	            'n_out_of_charset': sum(1 for r in rows if not r['in_charset']),
    78	            'word_accuracy': float(np.mean([r['correct'] for r in scored])) if scored else None,
    79	            'cer': float(np.mean([r['cer'] for r in scored])) if scored else None,
    80	            'normalisation': 'NFKC, upper-case, strip surrounding whitespace and the TAIR special characters '
    81	                             '!?.:,*"()·[]/\' at both ends; inner punctuation kept; non-ASCII ground truth excluded'}

exec
/bin/bash -lc 'git show 47611d5:looped_eval/tair/launch.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	"""Run one TAIR text-spotting evaluation (TESTR or ABCNet v2) on a directory of restored images.
     2	
     3	Runs INSIDE the spotter's conda env (TESTR_tair / abcnet_tair), started by looped_eval/ocr_tair.py
     4	as `<env python> -I launch.py ...` from a private working directory:
     5	  * -I keeps this file's directory off sys.path (so nothing here can shadow their modules) and
     6	    ignores PYTHON* environment variables; bytecode writing is disabled below, so their checkout
     7	    is never written to.
     8	  * `adet` is imported from the env's develop install of the TAIR_eval checkout.
     9	  * The repo's own tools/train_net.py is loaded by path (its `if __name__ == "__main__"` block does
    10	    not run) and its main(args) is called exactly as `train_net.py --eval-only` would (one GPU:
    11	    detectron2's launch() calls main directly in that case).
    12	  * The dataset is registered at runtime with the repo's register_text_instances and the same
    13	    metadata as builtin.py, under a name keeping the samtext_lvN / real_benchmark prefix that
    14	    the evaluator matches by substring.
    15	  * The evaluator writes temp_all_det_cors.txt, temp_det_results/, final_temp_det_results/,
    16	    (full_final_temp_det_results/,) det.zip (det_full.zip) relative to the working directory:
    17	    the private cwd keeps concurrent jobs apart. Ground truth and lexicon paths are absolute in
    18	    their code. EVAL_DETAILS_DIR / EVAL_SAVE_DETAILS come from the caller's environment.
    19	  * Path remap (--remap OLD=NEW): both repos hardcode ground-truth and lexicon paths, and their
    20	    develop installs point, under /mnt/dataset1/hyunbin/TAIR_eval, which no longer exists (the tree
    21	    is now at /mnt/nvme1n1/hyunbin/TAIR_eval). The repo is put on sys.path explicitly, and
    22	    open / io.open / os.path.exists / os.path.isfile are wrapped IN THIS PROCESS ONLY so paths under
    23	    OLD resolve under NEW. Every remapped path is printed once (TAIR_REMAP ...). No file of theirs
    24	    is changed. A symlink OLD -> NEW would make this unnecessary.
    25	Python 3.8 compatible (TESTR_tair).
    26	"""
    27	import argparse
    28	import builtins
    29	import importlib.util
    30	import io
    31	import os
    32	import sys
    33	
    34	sys.dont_write_bytecode = True
    35	
    36	
    37	def install_remap(old, new):
    38	    """Process-local path translation old/... -> new/... for open, io.open, os.path.exists/isfile."""
    39	    old, new = old.rstrip('/') + '/', new.rstrip('/') + '/'
    40	    seen = set()
    41	
    42	    def tr(path):
    43	        if isinstance(path, (str, os.PathLike)):
    44	            sp = os.fspath(path)
    45	            if isinstance(sp, str) and sp.startswith(old):
    46	                out = new + sp[len(old):]
    47	                if sp not in seen:
    48	                    seen.add(sp)
    49	                    print('TAIR_REMAP %s -> %s' % (sp, out), flush=True)
    50	                return out
    51	        return path
    52	
    53	    def wrap(fn):
    54	        def inner(path, *args, **kwargs):
    55	            return fn(tr(path), *args, **kwargs)
    56	        inner.__wrapped__ = fn
    57	        return inner
    58	    builtins.open = io.open = wrap(builtins.open)
    59	    os.path.exists = wrap(os.path.exists)
    60	    os.path.isfile = wrap(os.path.isfile)
    61	
    62	
    63	def main():
    64	    p = argparse.ArgumentParser()
    65	    p.add_argument('--repo', required=True)
    66	    p.add_argument('--config', required=True)
    67	    p.add_argument('--weights', required=True)
    68	    p.add_argument('--name', required=True, help='dataset name to register (keeps the GT prefix)')
    69	    p.add_argument('--coco_json', required=True)
    70	    p.add_argument('--image_root', required=True)
    71	    p.add_argument('--output_dir', required=True)
    72	    p.add_argument('--use_lexicon', choices=['True', 'False'], default=None, help='TESTR only')
    73	    p.add_argument('--check_only', action='store_true', help='import, register, build cfg and evaluator; no model')
    74	    p.add_argument('--remap', default=None, metavar='OLD=NEW', help='process-local path translation')
    75	    a = p.parse_args()
    76	    if a.remap:
    77	        old, new = a.remap.split('=', 1)
    78	        install_remap(old, new)
    79	    sys.path.insert(0, a.repo)  # their develop install points at the old location
    80	    assert os.path.realpath(os.getcwd()) != os.path.realpath(a.repo), 'run from a private working directory'
    81	
    82	    spec = importlib.util.spec_from_file_location('tair_train_net', os.path.join(a.repo, 'tools', 'train_net.py'))
    83	    tn = importlib.util.module_from_spec(spec)
    84	    spec.loader.exec_module(tn)
    85	
    86	    import adet
    87	    from adet.data.builtin import metadata_text
    88	    from adet.data.datasets.text import register_text_instances
    89	    from detectron2.data import DatasetCatalog
    90	    from detectron2.engine import default_argument_parser
    91	    assert os.path.realpath(adet.__file__).startswith(os.path.realpath(a.repo)), (adet.__file__, a.repo)
    92	    assert a.name not in DatasetCatalog.list(), 'dataset name already registered: ' + a.name
    93	    register_text_instances(a.name, metadata_text, a.coco_json, a.image_root)
    94	
    95	    opts = ['DATASETS.TEST', "('%s',)" % a.name, 'MODEL.WEIGHTS', a.weights, 'OUTPUT_DIR', a.output_dir]
    96	    if a.use_lexicon is not None:
    97	        opts += ['TEST.USE_LEXICON', a.use_lexicon]
    98	    args = default_argument_parser().parse_args(['--eval-only', '--config-file', a.config] + opts)
    99	    print('TAIR_LAUNCH adet=%s cwd=%s args=%s' % (adet.__file__, os.getcwd(), args), flush=True)
   100	
   101	    if a.check_only:
   102	        cfg = tn.setup(args)
   103	        ev = tn.Trainer.build_evaluator(cfg, a.name, os.path.join(a.output_dir, 'inference'))
   104	        evs = getattr(ev, '_evaluators', [ev])
   105	        gt = [getattr(e, '_text_eval_gt_path', None) for e in evs]
   106	        n = len(DatasetCatalog.get(a.name))
   107	        import zipfile
   108	        nz = [len(zipfile.ZipFile(g).namelist()) for g in gt if g]
   109	        print('TAIR_CHECK gt_zip=%s gt_files=%s n_images=%d weights=%s weights_exist=%s'
   110	              % (gt, nz, n, cfg.MODEL.WEIGHTS, os.path.isfile(cfg.MODEL.WEIGHTS)), flush=True)
   111	        return
   112	    tn.main(args)
   113	    print('TAIR_LAUNCH_DONE', flush=True)
   114	
   115	
   116	if __name__ == '__main__':
   117	    main()

exec
/bin/bash -lc 'git show 47611d5:looped_eval/text_regions.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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

exec
/bin/bash -lc "find /mnt/nvme1n1/hyunbin/TAIR_eval -maxdepth 3 -type f \\( -name 'README.md' -o -name 'train_net.py' -o -name 'builtin.py' -o -name '*text*eval*.py' -o -name '*.yaml' \\) | sort | head -200" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/README.md
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/datasets/README.md
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/onnx/README.md
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/tools/train_net.py
/mnt/nvme1n1/hyunbin/TAIR_eval/README.md
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/README.md
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/tools/train_net.py

exec
/bin/bash -lc "git show 47611d5:looped_eval/data.py | nl -ba | sed -n '1,260p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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

exec
/bin/bash -lc "git show 47611d5:looped_eval/analyze.py | nl -ba | sed -n '1,220p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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

exec
/bin/bash -lc "git show 47611d5:project/plan.md | nl -ba | sed -n '330,520p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   330	- **Baseline on the deciding sets (released student, full 1,000 images):** SA-Text lv1 PSNR 22.92 / LPIPS 0.2216 / MUSIQ 74.25; lv2 22.94 / 0.2467 / 74.08; lv3 21.87 / 0.3054 / 73.67. Real-Text not finished.
   331	
   332	**Try-runs, loss set A** (not paired: different GPU layouts, control resumed twice)
   333	
   334	> **Superseded for the two loop rows (see 11.13).** A gradient bug meant the feedback layer was trained only on 2-pass steps in both looped runs. The control and released-student rows stand. The loop rows and the three loop bullets below are kept as a record of what was measured, not as evidence about looping.
   335	
   336	| Model | Step | Passes | PSNR | SSIM | LPIPS | DISTS | MUSIQ |
   337	|---|---|---|---|---|---|---|---|
   338	| Released student | 0 | 1 | 22.95 | 0.6489 | 0.2542 | 0.1731 | 73.84 |
   339	| Control `A_c1` | 500 | 1 | 24.78 | 0.7029 | 0.2101 | 0.1506 | 69.51 |
   340	| Control `A_c1` | 1000 | 1 | 24.86 | 0.7032 | 0.2069 | 0.1476 | 69.01 |
   341	| Control `A_c1` | 1500 | 1 | 24.78 | 0.6990 | 0.2021 | 0.1467 | 69.16 |
   342	| Plain loop `A_loop` | 500 | 1 / 2 / 4 | 24.47 / 24.45 / 24.29 | 0.6919 / 0.6920 / 0.6838 | 0.2175 / 0.2203 / 0.2344 | 0.1557 / 0.1548 / 0.1616 | 69.45 / 69.44 / 68.14 |
   343	| Plain loop `A_loop` | 1000 | 1 / 2 / 4 | 24.82 / 24.64 / 24.52 | 0.6985 / 0.6926 / 0.6876 | 0.2105 / 0.2167 / 0.2200 | 0.1509 / 0.1563 / 0.1549 | 68.57 / 67.28 / 67.74 |
   344	| Normalised loop `A_loop_rms` | 500 | 1 / 2 / 4 | 24.85 / 24.77 / 24.77 | 0.7048 / 0.7042 / 0.7041 | 0.2109 / 0.2107 / 0.2107 | 0.1508 / 0.1505 / 0.1505 | 69.11 / 69.27 / 69.27 |
   345	| Normalised loop `A_loop_rms` | 1000 | 1 / 2 / 4 | 24.89 / 24.86 / 24.86 | 0.7008 / 0.7018 / 0.7018 | 0.2064 / 0.2079 / 0.2080 | 0.1491 / 0.1496 / 0.1497 | 68.54 / 68.64 / 68.65 |
   346	| Normalised loop `A_loop_rms` | 1500 | 1 / 2 / 4 | 24.81 / 24.77 / 24.77 | 0.6998 / 0.7006 / 0.7006 | 0.2052 / 0.2055 / 0.2054 | 0.1468 / 0.1471 / 0.1471 | 69.24 / 69.53 / 69.54 |
   347	| Normalised loop `A_loop_rms` | 2000 | 1 | 24.86 | 0.7012 | 0.2037 | 0.1478 | 69.55 |
   348	
   349	- **Fine-tuning dominates:** 500 steps of set A on SA-Text gain 1.8 dB PSNR and 0.044 LPIPS over the released student and lose about 4 MUSIQ points.
   350	- **Plain feedback (plan 5.1 as written) hurts:** the hidden state fed back has RMS about 13 against 0.33 for the input tokens, so the zero-initialised layer grows fast (40% of the input's magnitude after 20 steps). Training loss spikes at steps 200–400, and extra passes are worse than one at steps 500 and 1000.
   351	- **RMS-normalised feedback is neutral:** level with the control at every pass count and step. Two and four passes are identical to three decimals, so the loop settles after one extra pass. No gain yet.
   352	- **Training loss, normalised loop, steps 500 onward:** 0.715 / 0.714 / 0.708 / 0.704 at 1 / 2 / 3 / 4 passes (control 0.706). The 4-versus-1 difference is 0.011 with standard error 0.007.
   353	- **How scale is handled elsewhere:** LoopMap states no normalisation for its linear fusion and trains with Muon; Solv3R rescales the state to a fixed RMS after every pass and reports collapse at 1,024 passes without it.
   354	
   355	**Where the runs stopped (all GPUs released to lipforcing at 21:10 KST)**
   356	
   357	| Run | Last step | Checkpoints kept | Resume |
   358	|---|---|---|---|
   359	| `A_loop` | 1016 | 1000 | rerun the same command (4 GPUs) |
   360	| `A_c1` | 1936 | 1000, 1500 | rerun the same command (2 GPUs, `train_batch_size=8 gradient_accumulation_steps=4`) |
   361	| `A_loop_rms` | 2197 | 1000, 2000 | rerun the same command (4 GPUs) |
   362	
   363	### 11.12 Why the normalised loop is neutral, and what changes for the pilot (2026-12-11, 21:30 KST)
   364	
   365	> **Partly superseded (see 11.13).** The layer sizes below were measured on runs where the feedback layer was updated on about a quarter of the steps only. The scale mismatch (state RMS 13 against 0.33) stands. The reading of the growth as optimizer noise and the 'neutral' label do not.
   366	
   367	Feedback layer (`loop_fuse`, 1024 × 1024, zero-initialised, AdamW at 2e-5), raw weights:
   368	
   369	| Run | Step | Frobenius norm | Top singular value | Feedback RMS / anchor RMS (isotropic estimate) |
   370	|---|---|---|---|---|
   371	| Plain loop | 1000 | 0.292 | 0.144 | about 36% (state RMS 13) |
   372	| Normalised loop | 1000 | 0.288 | 0.077 | about 3% (state RMS 1) |
   373	| Normalised loop | 2000 | 0.383 | 0.094 | about 4% |
   374	
   375	- The layer is the same size in both runs at step 1000: Adam's step size does not depend on the input scale. The plain loop's feedback is 13 times stronger only through its input.
   376	- Growth from step 1000 to 2000 is close to the square root of the step ratio, and the spectrum is near flat (top 8 singular values hold about 8% of the total). That is mostly accumulated optimizer noise with a modest structured part. [mine]
   377	- Extrapolated, the normalised loop reaches about 6% at step 5,000 and about 18% at 50,000. Tonight's two points were strong unstructured feedback (harmful) and weak feedback (no effect).
   378	
   379	Changes to the pilot's set A stage [mine]:
   380	
   381	- Looped arm: state-normalised (`A_loop_rms`). The plain loop stays as a finished ablation.
   382	- Add `A_loop_rms_lr3`: the same with a 3× learning rate on the feedback layer. Not 10×, which would reach the plain loop's magnitude within 1,000 steps.
   383	- Add `A_loop_hq`: plan 5.2(a), feed back the previous pass's clean-latent estimate `z_t − t·u_prev` through a zero-initialised patch embedding (about 16K weights). Uses `t`, not `t − r`, so the fed-back tensor is always a clean-latent estimate; identical to the plan's formula in the one-step case.
   384	- At every 1000 steps record the feedback layer's size and the per-pass output change (`--diagnostics`). Extend a pair beyond 5,000 steps only if both are still rising.
   385	
   386	### 11.13 Gradient bug in the looped try-runs, and its fix (found 2026-12-11 22:37 KST)
   387	
   388	- **Bug (Codex finding FB-01, reproduced independently on CPU):** training runs under bf16 autocast, which caches the cast of each weight on first use. In a 3- or 4-pass step the feedback layer is first used in a no-gradient pass, so its cached cast carries no graph and the final pass reuses it. The feedback layer received a gradient only on 2-pass steps, about a quarter of all steps. With the compile decorators on, as in the real runs, blocks, head and embedders kept their gradients (checked on CPU with the inductor backend; CUDA check pending).
   389	- **Why the earlier reviews and tests missed it:** none ran under autocast.
   390	- **Effect:** both looped try-runs (`A_loop`, `A_loop_rms`) are invalid as evidence about looping. Unaffected: the control `A_c1`, the released-student baselines, all of stage 0, and the scale-mismatch measurement.
   391	- **Fix:** a looped model clears the autocast cache at the start of every gradient call and again before the final pass, making each gradient call self-contained. The un-looped control never clears and stays bit-identical to upstream. The second clear alone was not enough: in set C the reconstruction call after set B's no-gradient rollouts lost its gradient to the embedders and the DINOv2 projection (Codex round 2).
   392	- **Tests:** 134 in `tests/test_looped.py`, including per-term isolation for set C, bit-identical gradients after a prior no-gradient call, and negative controls. `tests/gpu_feedback_grad_check.py` runs the real loss sequences on GPU and must pass before any looped run.
   393	- **Housekeeping:** the two compromised runs are renamed `runs/A_loop_tryrun_gradbug` and `runs/A_loop_rms_tryrun_gradbug` (logs kept, checkpoints deleted with the user's approval), and their evaluations moved to `eval/tryrun_20261211_gradbug/`.
   394	- **Consequence for the pilot:** every looped arm starts from scratch. Rerun both the plain and the normalised loop on set A: their comparison was the main thing the try-runs seemed to show and it is no longer supported.
   395	
   396	### 11.14 Feedback-variant review and the Sunday runbook (written 2026-12-11 23:25 KST)
   397	
   398	**Review:** the `loop_feedback` feature (modes `hidden`, `hq`, `both`) and the gradient fix **passed Codex at round 3**, 23:21 KST. Outputs in `reviews/gate2_feedback_r{1,2,3}_out.md`. A diff of the reviewed tree is saved as `reviews/snapshot_tree_reviewed_*.diff`. Not yet run on a GPU: the `hq` and `both` modes, the gradient fix on CUDA, the rewritten `tests/gpu_feedback_grad_check.py`, the edited `stage0/teacher_gap.py`.
   399	
   400	**State when the GPUs went to lipforcing (21:10 KST):** nothing of ours on any GPU. Control `A_c1` stopped at step 1936 with checkpoints 1000 and 1500 (2-GPU layout, resumed twice). `prune_ckpts.sh watch` may still be running (CPU only, harmless).
   401	
   402	**When lipforcing sends the all-clear (expected Sun 2026-12-13, 10:00–12:00 KST):**
   403	
   404	1. Confirm all eight cards are empty (`nvidia-smi`), then tell the `lipforcing` session which cards we take and for how long. It keeps full priority: on any release request run `release_gpus.sh <indices|all>` and confirm.
   405	2. GPU checks, one card, from `VOSR/` with `PYTHONPATH=. TORCH_HOME=$PWD/preset/ckpts/torch_cache` (about 10 minutes). All must pass before any looped run:
   406	   - `python tests/gpu_feedback_grad_check.py`
   407	   - `python tests/gpu_zero_fuse_equiv.py`
   408	   - `python stage0/assert_equivalence.py --loop_feedback hq` and `--loop_feedback both`
   409	   - first `A_loop_hq` steps with `TORCH_LOGS=recompiles`, to confirm no recompile-limit hit, plus step time and peak memory.
   410	3. Set A stage, four cards per run, same seed, uninterrupted, so every looped arm is paired with the control. Launch as in 11.8/T's report: `torchrun --nproc_per_node=4 --master_port <unique> train_vosr_distill.py --config configs/looped/<name>.yml --set checkpointing_steps=500`. About 3.5 hours per pair of runs.
   411	   - Wave 1: `A_c1` (fresh, into a new output folder; keep tonight's unpaired run as is) and `A_loop_rms`.
   412	   - Wave 2: `A_loop_hq` and `A_loop_rms_lr3`.
   413	   - Wave 3: `A_loop` (plain) alongside `B_c1`.
   414	4. At every 1000-step checkpoint: `eval_looped.py` on raw and EMA weights with `--diagnostics`, plus the feedback layer's norm. Use the first 300 SA-Text lv2 images for tracking; the locked full protocol (four deciding sets, seeds 0 1 2) only at step 5000.
   415	5. Pick the feedback variant for sets B and C from the set A stage. Then `B_loop`, `C_c1`, `C_loop`. Rough total for everything: 130 GPU-hours of training, about 17 hours on eight cards, plus about 4 hours of full evaluation.
   416	6. Rerun with reviewed code before quoting: `stage0/teacher_gap.py` (new default weak strength 0.1), `stage0/block_probe.py` (adain), the released student on Real-Text.
   417	7. Report to the user after the pilot, or earlier if a stop rule fires (section 8, as amended in 11.4).
   418	
   419	### 11.15 Repository (2026-12-12)
   420	
   421	- **Remote:** `git@github.com-paulcho:paulcho98/LoopedVOSR.git` (private), default branch `main`. Local branch `looped` tracks it. Tag `upstream-base` marks VOSR commit `516f292`; `git diff upstream-base` is the whole project diff. Remote `upstream` is `cswry/VOSR`.
   422	- **Layout:** the repository root is the VOSR code tree. The plan, the review log and the server scripts live under `project/`; the old paths `/mnt/sde/hyunbin/LoopedVOSR/{plan.md,reviews,release_gpus.sh,prune_ckpts.sh}` are symlinks into it.
   423	- **Identity:** repo-local `user.name paulcho98`. The machine's global git identity and `gh` logins belong to other people and must not be used. No attribution trailers in commits.
   424	- **Convention:** commit after each reviewed change and after each stage's results are written into this file, and push. Reviews from now on diff against the last reviewed commit, not against `upstream-base`.
   425	- **Not tracked:** weights, datasets, the environment, run and evaluation outputs. Before making the repository public: add change notices to the three modified upstream files (Apache-2.0), and remove server paths and scheduling notes from this file and the review transcripts.
   426	
   427	### 11.16 External design review (Astra) and what it changes (2026-12-12)
   428	
   429	Accepted after discussion with the user. Nothing here changes the decision rule in 11.4.
   430	
   431	**Framing.** The objective lets the model ignore the loop (feedback at zero is a valid solution) while the backbone improves by ordinary fine-tuning. The primary quantity is therefore the same-checkpoint gain between pass counts, measured per image with the same noise.
   432	
   433	**Analysis**
   434	- Report three gains separately: fine-tuning (control minus released), recurrent (K passes minus 1 pass, same weights), total (looped at K minus control).
   435	- Report the recurrent gain per interval: 1→2, 2→4, 4→8, 8→16, and 1→4. Gains confined to 1→2 mean two-pass self-conditioning, not iterative refinement; falling numbers at 8 and 16 mean instability.
   436	- Statistics: average over the three noise seeds within an image, then bootstrap over source images (several crops share one source image; SA-Text lv1–3 are the same crops at three levels). This does not cover training-run variance.
   437	- Diagnostics per pass transition, in latent space and on a small decoded subset, split into text and non-text regions: update size `r = |Δ|/|e|`, alignment `a = cos(e, Δ)`, and the exact relative error reduction `G = 2ra − r²`. Also the measured feedback magnitude relative to the anchor, with its spatial distribution.
   438	- OCR as a secondary analysis: recognition inside ground-truth text regions; character error rate, word accuracy, and wrong/right transitions between pass counts; stratified by text height in the LQ image, length, and degradation level. Recogniser to be chosen.
   439	
   440	**Experiments added**
   441	- **Frozen control plus feedback** (central): freeze the 5,000-step control and train only the feedback modules, depths 2–4. Pass 1 is then exactly the control, so the recurrent gain is the total gain with no run-to-run noise. Freezing the released student would be confounded: under set A the feedback path would absorb the 1.8 dB fine-tuning gain. A null here is a lower bound, since the backbone cannot adapt. If positive, add a parameter-matched single-pass adapter as a control for "extra trainable capacity".
   442	- **Gradient through the last two passes** on the normalised hidden-state loop, global batch unchanged. LoopMap reports last-pass-only within one point of full unrolling; for output feedback the stop-gradient is the natural design.
   443	
   444	**Deferred**
   445	- HQ − LQ residual feedback. It is not a reparametrisation of output feedback (my first claim was wrong: absorbing the LQ term into the shared input embedding would also change pass 1), but it is close, and it is only worth an arm if frozen output feedback shows gains.
   446	- Feedback shuffling (correct, zero, shuffled, magnitude-matched random): run once any loop's output measurably depends on the pass count, including harmfully.
   447	- Observation-consistency error across passes: only on a diagnostic set built with a replayable, seeded degradation. The existing lv1–3 inputs cannot be used; their degradation parameters are unknown.
   448	- The 3× learning-rate arm drops below the two experiments above.
   449	
   450	**GPU order:** checks; fresh control with normalised loop; output feedback with plain loop; frozen control plus feedback (hidden and output variants); two-pass gradient; then sets B and C as the results direct.

exec
/bin/bash -lc "rg -n --hidden --glob '"'!*.pyc'"' --glob '"'!*.pth'"' --glob '"'!*.zip'"' \"samtext|real_benchmark|EVAL_SAVE_DETAILS|temp_all_det|USE_LEXICON|copypaste|text_eval_gt|lexicon\" /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2 /mnt/nvme1n1/hyunbin/TAIR_eval/README.md | head -1200" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
/mnt/nvme1n1/hyunbin/TAIR_eval/README.md:12:    ├── samtext/            dataset_test.zip, dataset_coco_png.json,
/mnt/nvme1n1/hyunbin/TAIR_eval/README.md:13:    │                       sam_text_test_lexicon.txt, sam_text_test_pair_list.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/README.md:14:    ├── real_benchmark_jul/ Jul 2025 GT (zip, coco json, lexicon, pair list) — read by TESTR
/mnt/nvme1n1/hyunbin/TAIR_eval/README.md:15:    └── real_benchmark_oct/ Oct 2025 GT (zip, lexicon, pair list)           — read by ABCNetv2
/mnt/nvme1n1/hyunbin/TAIR_eval/README.md:28:   `<dataset>` ∈ `samtext_lv1|samtext_lv2|samtext_lv3|real_benchmark` — the eval code
/mnt/nvme1n1/hyunbin/TAIR_eval/README.md:29:   dispatches GT/lexicons by substring-matching the key, so keep the dataset prefix:
/mnt/nvme1n1/hyunbin/TAIR_eval/README.md:32:   "samtext_lv3_myexperiment": (
/mnt/nvme1n1/hyunbin/TAIR_eval/README.md:33:       "/path/to/results/final_restored_img",   # 1000 imgs for samtext, 847 for real_benchmark
/mnt/nvme1n1/hyunbin/TAIR_eval/README.md:34:       "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/README.md:35:       # real_benchmark entries use gt_data/real_benchmark_jul/dataset_coco_png.json
/mnt/nvme1n1/hyunbin/TAIR_eval/README.md:46:   EVAL_SAVE_DETAILS=1 EVAL_DETAILS_DIR=details/<dataset>/<model> \
/mnt/nvme1n1/hyunbin/TAIR_eval/README.md:48:       --config-file configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml \
/mnt/nvme1n1/hyunbin/TAIR_eval/README.md:51:       TEST.USE_LEXICON False          # True for the lexicon-constrained numbers
/mnt/nvme1n1/hyunbin/TAIR_eval/README.md:54:   ABCNetv2 config: `configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml`.
/mnt/nvme1n1/hyunbin/TAIR_eval/README.md:58:3. **Read scores** from stdout (`d2.evaluation.testing: copypaste:` blocks —
/mnt/nvme1n1/hyunbin/TAIR_eval/README.md:70:  real_benchmark lexicon, ABCNetv2 the Oct 2025 one. Cross-repo lexicon numbers on
/mnt/nvme1n1/hyunbin/TAIR_eval/README.md:71:  real_benchmark are not directly comparable until one version is chosen for both.
/mnt/nvme1n1/hyunbin/TAIR_eval/README.md:72:- **ABCNetv2 samtext lexicon runs** load the *real_benchmark* lexicon (leftover hack at
/mnt/nvme1n1/hyunbin/TAIR_eval/README.md:74:  samtext lexicon files first if you need true samtext lexicon numbers.
/mnt/nvme1n1/hyunbin/TAIR_eval/README.md:87:entries) — all 4 datasets × both repos × lexicon and non-lexicon.
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_agentic_v2_q3.sh:2:# agentic_v2 Qwen3-VL matched matrix — ABCNetv2 official eval (post-lexicon-fix:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_agentic_v2_q3.sh:10:DATASETS=${DATASETS:-"samtext_lv3 real_benchmark"}   # 5.2: "samtext_lv1 samtext_lv2"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_agentic_v2_q3.sh:21:    if grep -q "copypaste:.*E2E" "${out}/log.txt" 2>/dev/null; then
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_agentic_v2_q3.sh:28:    EVAL_SAVE_DETAILS=1 EVAL_DETAILS_DIR=details/agentic_v2_q3/default/${dataset}/${model} \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_agentic_v2_q3.sh:30:      --config-file configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_gpu3.sh:1:for dataset in "samtext_lv3"; do #"real_benchmark"; do
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_gpu3.sh:6:        EVAL_SAVE_DETAILS=1 EVAL_DETAILS_DIR=details/${dataset}/${model} CUDA_VISIBLE_DEVICES=3 python tools/train_net.py \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_gpu3.sh:8:        --config-file configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_gpu3.sh:11:        TEST.USE_LEXICON False
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference.sh:1:for dataset in "real_benchmark"; do #"real_benchmark"; do
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference.sh:6:        --config-file /home/cvlab08/projects/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference.sh:8:        OUTPUT_DIR ./outputs/${dataset}_lexicon/${model} \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference.sh:9:        TEST.USE_LEXICON True
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/config/defaults.py:366:_C.TEST.USE_LEXICON = False
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/config/defaults.py:367:# 1 - Full lexicon (for totaltext, ctw1500...)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:129:    "real_benchmark_hq": ( # Assuming this is the original/HQ for real_benchmark
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:130:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/HQ",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:131:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_jpg.json" # Annotation file for real_benchmark
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:133:    "real_benchmark_lq_upscaled": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:134:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full_LQ_upscaled", # EXAMPLE path for upscaled LQ
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:135:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_jpg.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:137:    "real_benchmark_swinir": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:138:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/SwinIR/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:139:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json" # Assuming PNG outputs for SwinIR
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:141:    "real_benchmark_real-esrgan": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:142:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/Real-ESRGAN/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:143:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_jpg.json" # Assuming JPG outputs for Real-ESRGAN
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:145:    "real_benchmark_resshift": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:146:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/ResShift/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:147:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:149:    "real_benchmark_stablesr": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:150:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/StableSR/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:151:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:153:    "real_benchmark_diffbirv2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:154:        "/home/cvlab08/projects/data2/text_restoration/benchmarks/real_benchmark/DiffBIRv2/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:155:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:157:    "real_benchmark_diffbirv21": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:158:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/DiffBIRv21/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:159:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:161:    "real_benchmark_seesr": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:162:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/SeeSR/sample00/", # Assuming similar structure
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:163:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:165:    "real_benchmark_jihye_prompt1_caption": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:166:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/realbench_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_OCRprompt1_CAPTIONstyle/", # Adjusted base path
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:167:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:169:    "real_benchmark_jihye_prompt1_tag": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:170:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/realbench_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_OCRprompt1_TAGstyle/", # Adjusted base path
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:171:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:173:    "real_benchmark_jihye_prompt2_caption": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:174:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/realbench_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_OCRprompt2_CAPTIONstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:175:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:177:    "real_benchmark_jihye_prompt2_tag": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:178:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/realbench_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_OCRprompt2_TAGstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:179:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:181:    "real_benchmark_jihye_prompt0_caption": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:182:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/realbench_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_OCRprompt0_CAPTIONstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:183:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:185:    "real_benchmark_jihye_prompt0_tag": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:186:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/realbench_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_OCRprompt0_TAGstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:187:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:189:    "real_benchmark_jihye_GT_tag": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:190:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/realbench_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_GTrompt_TAGstyle/", # Note: GTrompt vs GTprompt
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:191:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:193:    "real_benchmark_jihye_GT_caption": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:194:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/realbench_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_GTrompt_CAPTIONstyle/", # Note: GTrompt vs GTprompt
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:195:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:198:    "real_benchmark_lv1_lq_upscaled": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:200:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_jpg.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:202:    "real_benchmark_lv1_swinir": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:204:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:206:    "real_benchmark_lv1_real-esrgan": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:208:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_jpg.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:210:    "real_benchmark_lv1_resshift": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:212:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:214:    "real_benchmark_lv1_stablesr": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:216:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:218:    "real_benchmark_lv1_diffbirv2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:220:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:222:    "real_benchmark_lv1_diffbirv21": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:224:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:226:    "real_benchmark_lv1_seesr": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:228:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:230:    "real_benchmark_lv1_jihye_prompt0_caption": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:232:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:234:    "real_benchmark_lv1_jihye_prompt0_tag": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:236:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:238:    "real_benchmark_lv1_jihye_GT_caption": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:240:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:242:    "real_benchmark_lv1_jihye_GT_tag": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:244:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:248:    "real_benchmark_lv2_lq_upscaled": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:250:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_jpg.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:252:    "real_benchmark_lv2_swinir": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:254:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:256:    "real_benchmark_lv2_real-esrgan": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:258:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_jpg.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:260:    "real_benchmark_lv2_resshift": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:262:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:264:    "real_benchmark_lv2_stablesr": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:266:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:268:    "real_benchmark_lv2_diffbirv2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:270:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:272:    "real_benchmark_lv2_diffbirv21": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:274:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:276:    "real_benchmark_lv2_seesr": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:278:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:280:    "real_benchmark_lv2_jihye_prompt0_caption": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:282:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:284:    "real_benchmark_lv2_jihye_prompt0_tag": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:286:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:288:    "real_benchmark_lv2_jihye_GT_caption": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:290:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:292:    "real_benchmark_lv2_jihye_GT_tag": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:294:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:298:    "real_benchmark_lv3_lq_upscaled": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:300:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_jpg.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:302:    "real_benchmark_lv3_swinir": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:304:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:306:    "real_benchmark_lv3_real-esrgan": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:308:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_jpg.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:310:    "real_benchmark_lv3_resshift": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:312:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:314:    "real_benchmark_lv3_stablesr": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:316:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:318:    "real_benchmark_lv3_diffbirv2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:320:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:322:    "real_benchmark_lv3_diffbirv21": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:324:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:326:    "real_benchmark_lv3_seesr": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:328:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:330:    "real_benchmark_lv3_jihye_prompt0_caption": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:332:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:334:    "real_benchmark_lv3_jihye_prompt0_tag": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:336:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:338:    "real_benchmark_lv3_jihye_GT_caption": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:340:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:342:    "real_benchmark_lv3_jihye_GT_tag": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:344:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:347:    "samtext_lv1_lq_upscaled": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:351:    "samtext_lv1_swinir": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:355:    "samtext_lv1_real-esrgan": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:359:    "samtext_lv1_resshift": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:363:    "samtext_lv1_stablesr": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:367:    "samtext_lv1_diffbirv2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:371:    "samtext_lv1_diffbirv21": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:375:    "samtext_lv1_seesr": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:379:    "samtext_lv1_jihye_prompt0_caption": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:380:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv1/val_pho/real_real_v21/samtext_LV1_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_OCRprompt0_CAPTIONstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:383:    "samtext_lv1_jihye_prompt0_tag": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:384:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv1/val_pho/real_real_v21/samtext_LV1_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_OCRprompt0_TAGstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:387:    "samtext_lv1_jihye_GT_caption": ( # Assuming GT means prompt0 for this context based on your example
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:388:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv1/val_pho/real_real_v21/samtext_LV1_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_GTrompt_CAPTIONstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:391:    "samtext_lv1_jihye_GT_tag": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:392:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv1/val_pho/real_real_v21/samtext_LV1_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_GTrompt_TAGstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:397:    "samtext_lv2_lq_upscaled": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:401:    "samtext_lv2_swinir": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:405:    "samtext_lv2_real-esrgan": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:409:    "samtext_lv2_resshift": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:413:    "samtext_lv2_stablesr": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:417:    "samtext_lv2_diffbirv2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:421:    "samtext_lv2_diffbirv21": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:425:    "samtext_lv2_seesr": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:429:    "samtext_lv2_jihye_prompt0_caption": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:430:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv2/val_pho/real_real_v21/samtext_LV2_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_OCRprompt0_CAPTIONstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:433:    "samtext_lv2_jihye_prompt0_tag": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:434:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv2/val_pho/real_real_v21/samtext_LV2_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_OCRprompt0_TAGstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:437:    "samtext_lv2_jihye_GT_caption": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:438:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv2/val_pho/real_real_v21/samtext_LV2_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_GTrompt_CAPTIONstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:441:    "samtext_lv2_jihye_GT_tag": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:442:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv2/val_pho/real_real_v21/samtext_LV2_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_GTrompt_TAGstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:447:    "samtext_lv3_lq_upscaled": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:451:    "samtext_lv3_swinir": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:455:    "samtext_lv3_real-esrgan": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:459:    "samtext_lv3_resshift": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:463:    "samtext_lv3_stablesr": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:467:    "samtext_lv3_diffbirv2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:471:    "samtext_lv3_diffbirv21": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:475:    "samtext_lv3_seesr": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:479:    "samtext_lv3_jihye_prompt0_caption": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:480:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv3/val_pho/real_real_v21/samtext_LV3_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_OCRprompt0_CAPTIONstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:483:    "samtext_lv3_jihye_prompt0_tag": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:484:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv3/val_pho/real_real_v21/samtext_LV3_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_OCRprompt0_TAGstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:487:    "samtext_lv3_jihye_GT_caption": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:488:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv3/val_pho/real_real_v21/samtext_LV3_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_GTrompt_CAPTIONstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:491:    "samtext_lv3_jihye_GT_tag": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:492:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv3/val_pho/real_real_v21/samtext_LV3_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_GTrompt_TAGstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:501:    "real_benchmark_diffbirv21_no_prompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:502:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/DiffBIRv21_no_prompt/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:503:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:505:    "samtext_lv1_diffbirv21_no_prompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:509:    "samtext_lv2_diffbirv21_no_prompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:513:    "samtext_lv3_diffbirv21_no_prompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:518:    "samtext_lv1_jihye_GT_tag_v2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:519:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv1/val_pho/real_real_v2/samtext_LV1_JIHYE_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_GTrompt_TAGstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:522:    "samtext_lv1_jihye_prompt0_tag_v2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:523:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv1/val_pho/real_real_v2/samtext_LV1_JIHYE_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_OCRprompt0_TAGstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:526:    "samtext_lv2_jihye_GT_tag_v2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:527:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv2/val_pho/real_real_v2/samtext_LV2_JIHYE_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_GTrompt_TAGstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:530:    "samtext_lv2_jihye_prompt0_tag_v2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:531:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv2/val_pho/real_real_v2/samtext_LV2_JIHYE_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_OCRprompt0_TAGstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:534:    "samtext_lv3_jihye_GT_tag_v2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:535:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv3/val_pho/real_real_v2/samtext_LV3_JIHYE_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_GTrompt_TAGstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:538:    "samtext_lv3_jihye_prompt0_tag_v2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:539:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv3/val_pho/real_real_v2/samtext_LV3_JIHYE_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_OCRprompt0_TAGstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:550:    "real_benchmark_jihye_GT_tag_v2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:551:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/real_real_v2/realbench_JIHYE_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_GTrompt_TAGstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:552:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:554:    "real_benchmark_jihye_prompt0_tag_v2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:555:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/real_real_v2/realbench_JIHYE_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_OCRprompt0_TAGstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:556:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:559:    "samtext_lv1_jihye_GT_caption_v2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:560:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv1/val_pho/real_real_v2/samtext_LV1_JIHYE_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_GTrompt_CAPTIONstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:563:    "samtext_lv1_jihye_prompt0_caption_v2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:564:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv1/val_pho/real_real_v2/samtext_LV1_JIHYE_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_OCRprompt0_CAPTIONstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:567:    "samtext_lv2_jihye_GT_caption_v2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:568:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv2/val_pho/real_real_v2/samtext_LV2_JIHYE_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_GTrompt_CAPTIONstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:571:    "samtext_lv2_jihye_prompt0_caption_v2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:572:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv2/val_pho/real_real_v2/samtext_LV2_JIHYE_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_OCRprompt0_CAPTIONstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:575:    "samtext_lv3_jihye_GT_caption_v2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:576:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv3/val_pho/real_real_v2/samtext_LV3_JIHYE_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_GTrompt_CAPTIONstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:579:    "samtext_lv3_jihye_prompt0_caption_v2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:580:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv3/val_pho/real_real_v2/samtext_LV3_JIHYE_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_OCRprompt0_CAPTIONstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:591:    "real_benchmark_jihye_GT_caption_v2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:592:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/real_real_v2/realbench_JIHYE_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_GTrompt_CAPTIONstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:593:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:595:    "real_benchmark_jihye_prompt0_caption_v2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:596:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/real_real_v2/realbench_JIHYE_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_OCRprompt0_CAPTIONstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:597:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:604:    "real_benchmark_supir": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:605:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/SUPIR/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:606:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:608:    "samtext_lv1_supir": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:612:    "samtext_lv2_supir": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:616:    "samtext_lv3_supir": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:625:    "real_benchmark_faithdiff": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:626:        "/home/cvlab08/projects/data2/text_restoration/benchmarks/real_benchmark/FaithDiff",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:627:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:629:    "samtext_lv1_faithdiff": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:633:    "samtext_lv2_faithdiff": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:637:    "samtext_lv3_faithdiff": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:642:    "samtext_lv1_jihye_null_v2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:643:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv1/val_pho/real_real_v2/samtext_LV1_JIHYE_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_NULLprompt",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:646:    "samtext_lv2_jihye_null_v2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:647:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv2/val_pho/real_real_v2/samtext_LV2_JIHYE_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_NULLprompt",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:650:    "samtext_lv3_jihye_null_v2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:651:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv3/val_pho/real_real_v2/samtext_LV3_JIHYE_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_NULLprompt",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:658:    # "real_benchmark_jihye_null_v2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:659:    #     "/media/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/real_real_v2/realbench_JIHYE_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_GTrompt_CAPTIONstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:660:    #     "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:663:    "samtext_lv1_jihye_GT_tag_v2_final": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:664:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv1/val_pho/real_real_v2_final/samtext_LV1_JIHYE_FINAL_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_GTrompt_TAGstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:667:    "samtext_lv2_jihye_GT_tag_v2_final": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:668:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv2/val_pho/real_real_v2_final/samtext_LV2_JIHYE_FINAL_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_GTprompt_TAGstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:671:    "samtext_lv3_jihye_GT_tag_v2_final": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:672:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv3/val_pho/real_real_v2_final/samtext_LV3_JIHYE_FINAL_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_GTprompt_TAGstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:675:    "samtext_lv1_jihye_prompt0_tag_v2_final": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:676:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv1/val_pho/real_real_v2_final/samtext_LV1_JIHYE_FINAL_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_OCRprompt0_TAGstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:679:    "samtext_lv2_jihye_prompt0_tag_v2_final": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:680:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv2/val_pho/real_real_v2_final/samtext_LV2_JIHYE_FINAL_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_OCRprompt0_TAGstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:683:    "samtext_lv3_jihye_prompt0_tag_v2_final": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:684:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv3/val_pho/real_real_v2_final/samtext_LV3_JIHYE_FINAL_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_OCRprompt0_TAGstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:688:    "real_benchmark_jihye_GT_tag_v2_final": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:689:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/real_real_v2_final/realbench_JIHYE_FINAL_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_GTprompt_TAGstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:690:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:692:    "real_benchmark_jihye_GT_caption_v2_final": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:693:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/real_real_v2_final/realbench_JIHYE_FINAL_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_GTprompt_CAPTIONstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:694:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:696:    "real_benchmark_jihye_null_v2_final": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:697:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/real_real_v2_final/realbench_JIHYE_FINAL_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_NULLprompt",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:698:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:700:    "real_benchmark_jihye_prompt0_tag_v2_final": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:701:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/real_real_v2_final/realbench_JIHYE_FINAL_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_OCRprompt0_TAGstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:702:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:704:    "real_benchmark_jihye_prompt0_caption_v2_final": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:705:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/real_real_v2_final/realbench_JIHYE_FINAL_STAGE3_swinReal_kernelReal_ctrlV2_unetV2_OCRprompt0_CAPTIONstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:706:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:709:    "samtext_lv1_jihye_prompt0_caption_v21_final": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:710:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv1/val_pho/real_real_v21_final/samtext_LV1_JIHYE_FINAL_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_OCRprompt0_CAPTIONstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:713:    "samtext_lv1_jihye_GT_caption_v21_final": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:714:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv1/val_pho/real_real_v21_final/samtext_LV1_JIHYE_FINAL_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_GTprompt_CAPTIONstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:717:    "samtext_lv2_jihye_prompt0_caption_v21_final": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:718:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv2/val_pho/real_real_v21_final/samtext_LV2_JIHYE_FINAL_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_OCRprompt0_CAPTIONstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:721:    "samtext_lv2_jihye_GT_caption_v21_final": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:722:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv2/val_pho/real_real_v21_final/samtext_LV2_JIHYE_FINAL_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_GTprompt_CAPTIONstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:725:    "samtext_lv3_jihye_prompt0_caption_v21_final": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:726:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv3/val_pho/real_real_v21_final/samtext_LV3_JIHYE_FINAL_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_OCRprompt0_CAPTIONstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:729:    "samtext_lv3_jihye_GT_caption_v21_final": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:730:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv3/val_pho/real_real_v21_final/samtext_LV3_JIHYE_FINAL_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_GTprompt_CAPTIONstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:734:    "real_benchmark_jihye_prompt0_caption_v21_final": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:735:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/real_real_v21_final/realbench_JIHYE_FINAL_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_OCRprompt0_CAPTIONstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:736:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:738:    "real_benchmark_jihye_GT_caption_v21_final": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:739:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/real_real_v21_final/realbench_JIHYE_FINAL_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_GTrompt_CAPTIONstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:740:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:743:        "/media/dataset1/hyunbin/benchmarks/SAM_text_test/val_pho/real_real_v21_final/samtext_JIHYE_FINAL_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_OCRprompt0_CAPTIONstyle", # image_root
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:747:        "/media/dataset1/hyunbin/benchmarks/SAM_text_test/val_pho/real_real_v21_final/samtext_JIHYE_FINAL_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_GTrompt_CAPTIONstyle", # image_root
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:751:    "samtext_lv2_jihye_prompt0_caption_v21_final_real_ours": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:752:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv2/val_pho/real_real_v21_final/samtext_LV2_JIHYE_FINAL_STAGE3_swinReal_kernelOurs_ctrlV21_unetV21_OCRprompt0_CAPTIONstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:755:    "samtext_lv2_jihye_prompt0_caption_v21_final_code_ours": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:756:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv2/val_pho/real_real_v21_final/samtext_LV2_JIHYE_FINAL_STAGE3_swinCode_kernelOurs_ctrlV21_unetV21_OCRprompt0_CAPTIONstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:759:    "samtext_lv2_jihye_GT_caption_v21_final_stage1": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:760:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv2/val_pho/real_real_v21_final/samtext_LV2_JIHYE_FINAL_STAGE1_swinReal_kernelReal_ctrlV21_unetV21_GTprompt_CAPTIONstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:763:    "samtext_lv2_jihye_GT_tag_v21_final": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:764:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv2/val_pho/real_real_v21_final/samtext_LV2_JIHYE_FINAL_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_NULLprompt",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:767:    "samtext_lv2_jihye_prompt0_tag_v21_final": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:768:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv2/val_pho/real_real_v21_final/samtext_LV2_JIHYE_FINAL_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_OCRprompt0_TAGstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:771:    "samtext_lv2_jihye_null_v21_final": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:772:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv2/val_pho/real_real_v21_final/samtext_LV2_JIHYE_FINAL_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_NULLprompt",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:775:    "real_benchmark_jihye_prompt0_caption": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:776:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/real_real_v21/realbench_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_OCRprompt0_CAPTIONstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:777:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:779:    "samtext_lv2_jihye_null_v21_stage1": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:780:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv2/val_pho/real_real_v21/samtext_LV2_JIHYE_STAGE1_swinReal_kernelReal_ctrlV21_unetV21_Nullprompt",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:785:    "samtext_lv2_jihye_null_v21": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:786:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv2/val_pho/real_real_v21/samtext_LV2_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_NULLprompt",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:789:    "samtext_lv2_jihye_GT_caption_v21_stage1": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:790:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv2/val_pho/real_real_v21/samtext_LV2_JIHYE_STAGE1_swinReal_kernelReal_ctrlV21_unetV21_GTprompt_CAPTIONstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:793:    "samtext_lv1_jihye_null_v21_stage1": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:794:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv1/val_pho/real_real_v21/samtext_LV1_JIHYE_STAGE1_swinReal_kernelReal_ctrlV21_unetV21_NULLprompt",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:797:    "samtext_lv1_jihye_GT_caption_v21_stage1": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:798:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv1/val_pho/real_real_v21/samtext_LV1_JIHYE_STAGE1_swinReal_kernelReal_ctrlV21_unetV21_GTrompt_CAPTIONstyle/",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:801:    "samtext_lv1_jihye_null_v21": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:802:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv1/val_pho/real_real_v21/samtext_LV1_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_NULLprompt",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:805:    "samtext_lv3_jihye_null_v21_stage1": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:806:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv3/val_pho/real_real_v21/samtext_LV3_JIHYE_STAGE1_swinReal_kernelReal_ctrlV21_unetV21_NULLprompt",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:809:    "samtext_lv3_jihye_GT_caption_v21_stage1": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:810:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv3/val_pho/real_real_v21/samtext_LV3_JIHYE_STAGE1_swinReal_kernelReal_ctrlV21_unetV21_GTprompt_CAPTIONstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:813:    "samtext_lv3_jihye_null_v21": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:814:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv3/val_pho/real_real_v21/samtext_LV3_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_NULLprompt",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:817:    "real_benchmark_jihye_null_v21": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:818:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/real_real_v21/realbench_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_NULLprompt",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:819:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:821:    "real_benchmark_jihye_GT_caption_v21": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:822:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/real_real_v21/realbench_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_GTprompt_CAPTIONstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:823:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:825:    "real_benchmark_jihye_null_v21_stage1": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:826:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/real_real_v21/realbench_JIHYE_STAGE1_swinReal_kernelReal_ctrlV21_unetV21_NULLprompt",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:827:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:829:    "real_benchmark_jihye_GT_caption_v21_stage1": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:830:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/real_real_v21/realbench_JIHYE_STAGE1_swinReal_kernelReal_ctrlV21_unetV21_GTprompt_CAPTIONstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:831:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:834:    "real_benchmark_jihye_llava_v21_stage1": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:835:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/real_real_v21/realbench_JIHYE_STAGE1_swinReal_kernelReal_ctrlV21_unetV21_LLAVAprompt",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:836:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:838:    "real_benchmark_jihye_llava_v21": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:839:        "/media/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/real_real_v21/realbench_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_LLAVAprompt",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:840:        "/media/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:842:    "samtext_lv1_jihye_llava_v21": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:843:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv1/val_pho/real_real_v21/samtext_LV1_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_LLAVAprompt",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:846:    "samtext_lv2_jihye_llava_v21": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:847:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv2/val_pho/real_real_v21/samtext_LV2_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_LLAVAprompt",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:850:    "samtext_lv3_jihye_llava_v21": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:851:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv3/val_pho/real_real_v21/samtext_LV3_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_LLAVAprompt",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:854:    "samtext_lv1_jihye_llava_v21_stage1": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:855:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv1/val_pho/real_real_v21/samtext_LV1_JIHYE_STAGE1_swinReal_kernelReal_ctrlV21_unetV21_LLAVAprompt",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:858:    "samtext_lv2_jihye_llava_v21_stage1": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:859:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv2/val_pho/real_real_v21/samtext_LV2_JIHYE_STAGE1_swinReal_kernelReal_ctrlV21_unetV21_LLAVAprompt",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:862:    "samtext_lv3_jihye_llava_v21_stage1": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:863:        "/media/dataset1/hyunbin/benchmarks/SAMText_test_lv3/val_pho/real_real_v21/samtext_LV3_JIHYE_STAGE1_swinReal_kernelReal_ctrlV21_unetV21_LLAVAprompt",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:867:    "real_benchmark_vlm_lq_correction_true": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:869:        "/data/hyunbin/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:871:    "real_benchmark_vlm_clean_correction_false": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:873:        "/data/hyunbin/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:875:    "real_benchmark_vlm_lq_correction_false": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:877:        "/data/hyunbin/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:879:    "real_benchmark_vlm_none": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:881:        "/data/hyunbin/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:883:    "real_benchmark_vlm_clean_correction_true": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:885:        "/data/hyunbin/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:887:    "real_benchmark_vlm_restore_step2_correction_false": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:889:        "/data/hyunbin/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:891:    "real_benchmark_vlm_restore_step50_correction_false": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:893:        "/data/hyunbin/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:894:    ),"real_benchmark_vlm_restore_step2_correction_true": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:896:        "/data/hyunbin/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:897:    ),"real_benchmark_vlm_restore_step50_correction_true": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:899:        "/data/hyunbin/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:901:    "real_benchmark_no_prompt_training": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:903:        "/data/hyunbin/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:905:    "samtext_lv3_dit4sr_q": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:909:    "real_benchmark_dit4sr_q": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:911:        "/data/hyunbin/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:913:    "samtext_lv3_dit4sr_q_llava_gt_prompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:917:    "samtext_lv3_dit4sr_q_llava_null_prompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:921:    "samtext_lv3_hq": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:925:    "samtext_lv2_hq": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:929:    "samtext_lv1_hq": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:933:    "samtext_lv3_tair": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:934:        "/data/hyunbin/dataset1/hyunbin/benchmarks/SAMText_test_lv3/val_pho/real_real_v21/samtext_LV3_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_OCRprompt0_CAPTIONstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:937:    "samtext_lv3_dit4sr_q_gtprompt_lremb": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:941:    "samtext_lv3_dit4sr_q_llavaprompt_lremb": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:945:    "samtext_lv3_dit4sr_q_nullprompt_lremb": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:949:    "samtext_lv3_dit4sr_q_qwen3_prompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:953:    "samtext_lv3_dit4sr_q_qwen7_prompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:957:    "samtext_lv3_dit4sr_q_qwen32_prompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:961:    "samtext_lv3_dit4sr_q_qwen72_prompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:965:    "samtext_lv3_dit4sr_llava_prompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:969:    "samtext_lv3_dit4sr_llava_prompt_ckpt12000": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:973:    "samtext_lv3_dit4sr_llava_prompt_all_ckpt10000": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:977:    "samtext_lv3_dit4sr_qwen7_prompt_all_ckpt10000": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:981:    "samtext_lv3_dit4sr_q_qwen7_prompt_ckpt26000": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:985:    "samtext_lv3_qwen7b_prompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:989:    "real_benchmark_terediff_pred_tsmprompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:990:        "/data/hyunbin/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/real_real_v21/realbench_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_OCRprompt0_CAPTIONstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:991:        "/data/hyunbin/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:993:    "real_benchmark_terediff_gtprompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:995:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:997:    "real_benchmark_terediff_nullprompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:998:        "/data/hyunbin/dataset1/hyunbin/benchmarks/real_benchmark/val_pho/real_real_v21/realbench_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_NULLprompt",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:999:        "/data/hyunbin/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1001:    "real_benchmark_dit4sr_baseline_nullprompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1003:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1005:    "real_benchmark_dit4sr_baseline_vlmprompt_llava7b_ques3": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1007:        '/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json'
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1009:    "real_benchmark_dit4sr_baseline_gtprompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1011:        '/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json'
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1013:    "real_benchmark_stage3_dit4sr_testr_5e6_5e5_nullprompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1015:        '/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json'
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1017:    "real_benchmark_stage3_dit4sr_testr_5e6_5e5_tsmprompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1019:        '/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json'
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1021:    "real_benchmark_stage3_dit4sr_testr_5e6_5e5_gtprompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1023:        '/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json'
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1026:    "samtext_lv2_dit4sr_baseline_nullprompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1030:    "samtext_lv2_dit4sr_baseline_vlmprompt_llava7b_ques3": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1034:    "samtext_lv2_dit4sr_baseline_gtprompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1038:    "samtext_lv2_stage3_dit4sr_testr_5e6_5e5_nullprompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1042:    "samtext_lv2_stage3_dit4sr_testr_5e6_5e5_tsmprompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1046:    "samtext_lv2_stage3_dit4sr_testr_5e6_5e5_gtprompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1050:    "real_benchmark_full_dit4sr_baseline_cfg1_null": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1052:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1054:    "real_benchmark_full_dit4sr_baseline_cfg1_vlm": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1056:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1058:    "real_benchmark_full_dit4sr_baseline_cfg1_gt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1060:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1062:    "real_benchmark_full_dit4sr_baseline_cfg8_null": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1064:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1066:    "real_benchmark_full_dit4sr_baseline_cfg8_vlm": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1068:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1070:    "real_benchmark_full_dit4sr_baseline_cfg8_gt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1072:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1074:    "samtext_lv2_full_dit4sr_baseline_cfg1_null": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1078:    "samtext_lv2_full_dit4sr_baseline_cfg1_vlm": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1082:    "samtext_lv2_full_dit4sr_baseline_cfg1_gt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1086:    "samtext_lv2_full_dit4sr_baseline_cfg8_null": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1090:    "samtext_lv2_full_dit4sr_baseline_cfg8_vlm": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1094:    "samtext_lv2_full_dit4sr_baseline_cfg8_gt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1099:    "samtext_lv3_full_dit4sr_baseline_cfg1_null": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1103:    "samtext_lv3_full_dit4sr_baseline_cfg1_vlm": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1107:    "samtext_lv3_full_dit4sr_baseline_cfg1_gt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1111:    "samtext_lv3_full_dit4sr_baseline_cfg8_null": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1115:    "samtext_lv3_full_dit4sr_baseline_cfg8_vlm": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1119:    "samtext_lv3_full_dit4sr_baseline_cfg8_gt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1124:    "samtext_lv1_full_dit4sr_baseline_cfg1_null": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1128:    "samtext_lv1_full_dit4sr_baseline_cfg1_vlm": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1132:    "samtext_lv1_full_dit4sr_baseline_cfg1_gt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1136:    "samtext_lv1_full_dit4sr_baseline_cfg8_null": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1140:    "samtext_lv1_full_dit4sr_baseline_cfg8_vlm": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1144:    "samtext_lv1_full_dit4sr_baseline_cfg8_gt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1148:    "samtext_lv1_terediff_pred_tsmprompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1149:        "/data/hyunbin/dataset1/hyunbin/benchmarks/SAMText_test_lv1/val_pho/real_real_v21/samtext_LV1_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_OCRprompt0_CAPTIONstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1152:    "samtext_lv1_terediff_gtprompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1156:    "samtext_lv1_terediff_nullprompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1157:        "/data/hyunbin/dataset1/hyunbin/benchmarks/SAMText_test_lv1/val_pho/real_real_v21/samtext_LV1_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_NULLprompt",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1160:    "samtext_lv2_terediff_pred_tsmprompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1161:        "/data/hyunbin/dataset1/hyunbin/benchmarks/SAMText_test_lv2/val_pho/real_real_v21/samtext_LV2_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_OCRprompt0_CAPTIONstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1164:    "samtext_lv2_terediff_gtprompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1168:    "samtext_lv2_terediff_nullprompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1169:        "/data/hyunbin/dataset1/hyunbin/benchmarks/SAMText_test_lv2/val_pho/real_real_v21/samtext_LV2_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_NULLprompt",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1172:    "samtext_lv3_terediff_pred_tsmprompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1173:        "/data/hyunbin/dataset1/hyunbin/benchmarks/SAMText_test_lv3/val_pho/real_real_v21/samtext_LV3_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_OCRprompt0_CAPTIONstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1176:    "samtext_lv3_terediff_gtprompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1177:        "/data/hyunbin/dataset1/hyunbin/benchmarks/SAMText_test_lv3/val_pho/real_real_v21/samtext_LV3_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_OCRprompt0_CAPTIONstyle",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1180:    "samtext_lv3_terediff_nullprompt": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1181:        "/data/hyunbin/dataset1/hyunbin/benchmarks/SAMText_test_lv3/val_pho/real_real_v21/samtext_LV3_JIHYE_STAGE3_swinReal_kernelReal_ctrlV21_unetV21_NULLprompt",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1184:    "real_benchmark_stage3_dit4sr_testr_jihye":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1186:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1188:    "real_benchmark_stage3_dit4sr_testr_q":( 
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1190:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1192:    "real_benchmark_stage2_testr_q":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1194:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1196:    "real_benchmark_stage1_dit4sr_finetune_lqbranch":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1198:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1200:    "real_benchmark_stage3_dit4sr_ocrloss_001_hqlq_3k":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1202:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1204:    "real_benchmark_stage3_dit4sr_ocrloss_001_hqlq_5k":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1206:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1208:    "real_benchmark_stage3_dit4sr_orcloss_00002_hqlq_3k":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1210:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1212:    "real_benchmark_stage3_dit4sr_orcloss_00002_lq_3k":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1214:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1216:    "real_benchmark_stage1_dit4sr_jihye_32k":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1218:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1220:    "real_benchmark_stage1_jihye_stage2_dit4sr_40k_gt_prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1222:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1224:    "real_benchmark_stage1_jihye_stage2_dit4sr_40k_null_prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1226:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1228:    "real_benchmark_stage1_jihye_stage2_q_dit4sr_40k_tsm_prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1230:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1232:    "real_benchmark_stage1_jihye_stage2_dit4sr_40k_tsm_prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1234:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1236:    "real_benchmark_cfg-1__pred_tsm-prompt__extended-stage2__finetune-lq__ckpt1k":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1238:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1240:    "real_benchmark_cfg-1__pred_tsm-prompt__extended-stage2__ft-lq-hq__ckpt1k":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1242:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1244:    "real_benchmark_cfg-1__pred_tsm-prompt__extended-stage3__ft-lq__ckpt1k":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1246:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1248:    "real_benchmark_cfg-1__pred_tsm-prompt__extended-stage3__ft-lq-hq__ckpt1k":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1250:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1252:    "samtext_lv2_stage2__finetune-tsm__ckpt-40k__ir-dit4sr-s1-jihye__tsm-prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1256:    "samtext_lv3_stage2__finetune-tsm__ckpt-40k__ir-dit4sr-s1-jihye__tsm-prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1260:    "samtext_lv1_STAGE1__finetune-lq__ckpt-8k__null-prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1264:    "samtext_lv1_STAGE1__finetune-lq-hq__ckpt-jihye__null-prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1268:    "samtext_lv1_STAGE2__finetune-tsm__ckpt-40k__ir-dit4sr-q__tsm-prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1272:    "samtext_lv1_STAGE2__finetune-tsm__ckpt-40k__ir-dit4sr-s1-jihye__tsm-prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1276:    "samtext_lv2_STAGE1__finetune-lq-hq__ckpt-jihye__null-prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1280:    "samtext_lv2_STAGE2__finetune-tsm__ckpt-40k__ir-dit4sr-q__tsm-prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1284:    "samtext_lv3_STAGE1__finetune-lq-hq__ckpt-jihye__null-prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1288:    "samtext_lv3_STAGE2__finetune-tsm__ckpt-40k__ir-dit4sr-q__tsm-prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1292:    "samtext_lv3_STAGE2__finetune-tsm__ckpt-40k__ir-dit4sr-s1-jihye__null-prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1296:    "samtext_lv3_STAGE2__finetune-tsm__ckpt-40k__ir-dit4sr-s1-jihye__gt-prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1300:    "samtext_lv3_STAGE2__finetune-tsm-frozen-ir-lq__ckpt2k__tsm-prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1304:    "samtext_lv3_STAGE2__finetune-tsm-frozen-ir-lq-hq__ckpt2k__tsm-prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1308:    "samtext_lv3_STAGE3__finetune-tsm-frozen-ir-lq__ckpt2k__tsm-prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1312:    "samtext_lv3_STAGE3__finetune-tsm-frozen-ir-lq-hq__ckpt2k__tsm-prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1316:    "real_benchmark_stage1__finetune-lq-hq__ckpt-jihye__vlm-prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1318:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1320:    "samtext_lv3_STAGE1__finetune-lq-hq__ckpt-jihye__vlm-prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1324:    "real_benchmark_stage1__finetune-lq-hq__ckpt-jihye__gt-prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1326:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1328:    "real_benchmark_stage1__finetune-lq-hq__ckpt-jihye__vlm-prompt-ques0-qwen7b":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1330:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1332:    "real_benchmark_stage1__finetune-lq-hq__ckpt-jihye__vlm-prompt-ques3-qwen7b":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1334:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1336:    "real_benchmark_stage1__finetune-lq-hq__ckpt-jihye__vlm-prompt-ques1-qwen7b":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1338:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1340:    "real_benchmark_stage1__finetune-lq-hq__ckpt-jihye__vlm-prompt-ques2-qwen7b":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1342:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1344:    "samtext_lv1_STAGE1__finetune-lq-hq__ckpt-jihye__vlm-prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1348:    "samtext_lv1_STAGE2__finetune-tsm__ckpt-40k__ir-dit4sr-s1-jihye__null-prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1352:    "samtext_lv2_STAGE1__finetune-lq-hq__ckpt-jihye__vlm-prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1356:    "samtext_lv2_STAGE2__finetune-tsm__ckpt-40k__ir-dit4sr-s1-jihye__null-prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1360:    "samtext_lv2_STAGE1__finetune-lq-hq__ckpt-jihye__vlm-prompt-ques0-qwen7b":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1364:    "samtext_lv2_STAGE1__finetune-lq-hq__ckpt-jihye__vlm-prompt-ques1-qwen7b":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1368:    "samtext_lv3_STAGE1__finetune-lq-hq__ckpt-jihye__gt-prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1372:    "samtext_lv3_STAGE1__finetune-lq-hq__ckpt-jihye__vlm-prompt-ques0-qwen7b":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1376:    "samtext_lv3_STAGE1__finetune-lq-hq__ckpt-jihye__vlm-prompt-ques1-qwen7b":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1380:    "samtext_lv3_STAGE1__finetune-lq-hq__ckpt-jihye__vlm-prompt-ques2-qwen7b":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1384:    "samtext_lv3_STAGE1__finetune-lq-hq__ckpt-jihye__vlm-prompt-ques3-qwen7b":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1388:    "real_benchmark_stage2__vlm-qwenvl-7b-correct-5-10-15-20-25-30-35__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1390:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1392:    "real_benchmark_stage2__vlm-qwenvl-7b-correct-5-10-15-20-25-30-35__cfg8":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1394:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1396:    "real_benchmark_straight-to-stage3__vlm-qwenvl-7b-correct-5-10-15-20-25-30-35__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1398:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1400:    "real_benchmark_straight-to-stage3__vlm-qwenvl-7b-correct-5-10-15-20-25-30-35__cfg8":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1402:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1404:    "samtext_lv2_stage2__vlm-qwenvl-7b-correct-5-10-15-20-25-30-35__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1408:    "samtext_lv3_stage2__vlm-qwenvl-7b-correct-5-10-15-20-25-30-35__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1412:    "real_benchmark_stage2__FINAL-vlm-qwenvl-7b-correct-10__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1414:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1416:    "real_benchmark_stage2__FINAL-vlm-qwenvl-7b-correct-10-20__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1418:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1420:    "real_benchmark_stage2__FINAL-vlm-qwenvl-7b-correct-20__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1422:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1424:    "real_benchmark_stage2__FINAL-vlm-qwenvl-7b-correct-20-25-30-35__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1426:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1428:    "real_benchmark_stage2__FINAL-vlm-qwenvl-7b-correct-20-30__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1430:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1432:    "real_benchmark_stage2__FINAL-vlm-qwenvl-7b-correct-30__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1434:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1436:    "samtext_lv3_stage2__FINAL-vlm-qwenvl-7b-correct-20-30__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1440:    "samtext_lv3_stage2__FINAL-vlm-qwenvl-7b-correct-30__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1444:    "real_benchmark_stage2__FINAL__finetune-ir-lq-tsm-frozen__ckpt2k__vlm-prompt-ques2-qwenvl-7b":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1446:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1448:    "real_benchmark_stage2__FINAL__finetune-ir-lq-hq-tsm-frozen__ckpt2k__vlm-prompt-ques2-qwenvl-7b":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1450:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1452:    "real_benchmark_stage3__FINAL__finetune-ir-lq-tsm-frozen__ckpt2k__vlm-prompt-ques2-qwenvl-7b":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1454:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1456:    "real_benchmark_stage3__FINAL__finetune-ir-lq-hq-tsm-frozen__ckpt2k__vlm-prompt-ques2-qwenvl-7b":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1458:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1460:    "real_benchmark_straight-to-stage3__vlm-prompt-ques2-qwenvl-7b_cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1462:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1464:    "real_benchmark_straight-to-stage3__gt-prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1466:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1468:    "samtext_lv3_straight-to-stage3__vlm-prompt-ques2-qwenvl-7b_cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1472:    "samtext_lv3_straight-to-stage3__gt-prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1476:    "samtext_lv3_stage2__FINAL-vlm-ques1-qwenvl-7b-correct-10__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1480:    "samtext_lv3_stage2__FINAL-vlm-ques1-qwenvl-7b-correct-10-20__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1484:    "samtext_lv3_stage2__FINAL-vlm-ques1-qwenvl-7b-correct-20__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1488:    "samtext_lv3_stage2__FINAL-vlm-ques1-qwenvl-7b-correct-20-25-30-35__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1492:    "samtext_lv3_stage2__FINAL-vlm-ques1-qwenvl-7b-correct-20-30__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1496:    "samtext_lv3_stage2__FINAL-vlm-ques1-qwenvl-7b-correct-30__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1501:    "samtext_lv2_stage2__FINAL-vlm-ques1-qwenvl-7b-correct-10__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1505:    "samtext_lv2_stage2__FINAL-vlm-ques1-qwenvl-7b-correct-10-20__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1509:    "samtext_lv2_stage2__FINAL-vlm-ques1-qwenvl-7b-correct-20__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1513:    "samtext_lv2_stage2__FINAL-vlm-ques1-qwenvl-7b-correct-20-25-30-35__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1517:    "samtext_lv2_stage2__FINAL-vlm-ques1-qwenvl-7b-correct-20-30__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1521:    "samtext_lv2_stage2__FINAL-vlm-ques1-qwenvl-7b-correct-30__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1525:    "real_benchmark_dreamclear":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1527:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_jpg.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1530:    "samtext_lv1_stage2__FINAL-vlm-ques1-qwenvl-7b-correct-10__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1534:    "samtext_lv1_stage2__FINAL-vlm-ques1-qwenvl-7b-correct-10-20__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1538:    "samtext_lv1_stage2__FINAL-vlm-ques1-qwenvl-7b-correct-20__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1542:    "samtext_lv1_stage2__FINAL-vlm-ques1-qwenvl-7b-correct-20-25-30-35__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1546:    "samtext_lv1_stage2__FINAL-vlm-ques1-qwenvl-7b-correct-20-30__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1550:    "samtext_lv1_stage2__FINAL-vlm-ques1-qwenvl-7b-correct-30__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1554:    "real_benchmark_stage2__FINAL-vlm-ques2-qwenvl-7b-correct-10__cfg8":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1556:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1558:    "real_benchmark_stage2__FINAL-vlm-ques2-qwenvl-7b-correct-10__cfg8-added-prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1560:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1562:    "samtext_lv3_stage2__FINAL-vlm-ques2-qwenvl-7b-correct-10__cfg8":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1566:    "samtext_lv3_stage2__FINAL-vlm-ques2-qwenvl-7b-correct-10__cfg8-added-prompt":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1571:    "samtext_lv1_stage1__finetune-lq-hq__ckpt-jihye__vlm-prompt-ques0-qwen7b":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1575:    "samtext_lv1_stage1__finetune-lq-hq__ckpt-jihye__vlm-prompt-ques1-qwen7b":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1579:    "samtext_lv1_stage1__finetune-lq-hq__ckpt-jihye__vlm-prompt-ques2-qwen7b":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1583:    "samtext_lv1_stage1__finetune-lq-hq__ckpt-jihye__vlm-prompt-ques3-qwen7b":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1587:    "real_benchmark_dit4sr-baseline__vlm-ques2-qwenvl-7b-cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1589:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1591:    "real_benchmark_dit4sr-baseline__vlm-ques2-qwenvl-7b-cfg8":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1593:        "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/dataset_coco_png.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1595:    "samtext_lv3_dit4sr-baseline__vlm-ques1-qwenvl-7b-cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1599:    "samtext_lv3_dit4sr-baseline__vlm-ques1-qwenvl-7b-cfg8":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1603:    "samtext_lv1_dreamclear":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1607:    "samtext_lv2_dreamclear":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1611:    "samtext_lv3_dreamclear":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1616:    "real_benchmark_stage2_FINAL-gt-prompt__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1618:        "/data/text_restoration/real_benchmark_full/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1621:    "real_benchmark_stage2_FINAL-null-prompt__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1623:        "/data/text_restoration/real_benchmark_full/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1625:    "real_benchmark_stage2_FINAL-onlyvlm-prompt__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1627:        "/data/text_restoration/real_benchmark_full/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1629:    "real_benchmark_stage2__FINAL-vlm-ques2-qwen3vl-8b-correct-10-20__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1631:        "/data/text_restoration/real_benchmark_full/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1633:    "real_benchmark_stage2__FINAL-vlm-ques2-qwenvl-7b-correct-10-20__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1635:        "/data/text_restoration/real_benchmark_full/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1637:    "samtext_lv3_stage2_FINAL-gt-prompt__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1641:    "samtext_lv3_stage2_FINAL-null-prompt__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1645:    "samtext_lv3_stage2__FINAL-vlm-ques1-qwen3vl-7b-correct-10__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1649:    "samtext_lv3_stage2__FINAL-vlm-ques1-qwenvl-7b-correct-10__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1653:    "samtext_lv1_stage2__FINAL-null-prompt__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1657:    "samtext_lv1_stage2__FINAL-vlm-ques1-qwenvl-7b-correct-10__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1661:    "samtext_lv1_stage2__FINAL-vlm-ques1-qwen3vl-8b-correct-10__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1665:    "samtext_lv2_stage2__FINAL-null-prompt__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1669:    "samtext_lv2_stage2__FINAL-vlm-ques1-qwenvl-7b-correct-10__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1673:    "samtext_lv2_stage2__FINAL-vlm-ques1-qwen3vl-8b-correct-10__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1679:    "real_benchmark_stage2__FINAL-qwen3vl-prompt__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1681:        "/data/text_restoration/real_benchmark_full/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1683:    "samtext_lv3_stage2__FINAL-qwen3vl-prompt__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1687:    "samtext_lv2_stage2__FINAL-qwen3vl-prompt__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1691:    "samtext_lv1_stage2__FINAL-qwen3vl-prompt__cfg1":(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1697:    #   samtext:        /mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1698:    #   real_benchmark: /mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1699:    #   (the Oct real_benchmark GT dir has no coco json; the zip/lexicon at
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1700:    #    gt_data/real_benchmark_oct/ are what text_evaluation_all.py reads)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1702:    # "samtext_lv3_<experiment>": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1704:    #     "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1707:    "samtext_lv1_wacv27_stage2__FINAL-qwen3vl-prompt__cfg1": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1709:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1711:    "samtext_lv2_wacv27_stage2__FINAL-qwen3vl-prompt__cfg1": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1713:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1715:    "samtext_lv3_wacv27_stage2__FINAL-qwen3vl-prompt__cfg1": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1717:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1719:    "real_benchmark_wacv27_stage2__FINAL-vlm-ques2-qwenvl-7b-correct-10-20__cfg1": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1721:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1724:    "samtext_lv3_agent": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1726:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1728:    "samtext_lv3_policy_oracle": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1730:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1732:    "samtext_lv3_always_accept": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1734:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1736:    "samtext_lv3_always_correct": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1738:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1740:    "samtext_lv3_v1_baseline": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1742:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1744:    "real_benchmark_agent": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1746:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1748:    "real_benchmark_policy_oracle": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1750:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1752:    "real_benchmark_always_accept": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1754:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1756:    "real_benchmark_always_correct": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1758:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1760:    "real_benchmark_v1_baseline": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1762:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1765:    "samtext_lv3_q3_agent": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1767:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1769:    "samtext_lv3_q3_policy_oracle": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1771:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1773:    "samtext_lv3_q3_always_correct": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1775:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1777:    "samtext_lv3_q3_v1_baseline": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1779:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1781:    "real_benchmark_q3_agent": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1783:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1785:    "real_benchmark_q3_policy_oracle": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1787:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1789:    "real_benchmark_q3_always_correct": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1791:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1793:    "real_benchmark_q3_v1_baseline": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1795:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1799:    "real_benchmark_q3_sup_base": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1801:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1803:    "real_benchmark_q3_sup_nohist": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1805:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1807:    "real_benchmark_q3_sup_k2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1809:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1811:    "real_benchmark_q3_sup_k5": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1813:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1815:    "real_benchmark_q3_sup_nofull": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1817:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1819:    "real_benchmark_q3_sup_lqonly": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1821:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1823:    "real_benchmark_q3_sup_x0only": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1825:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1827:    "real_benchmark_q3_sup_nocrops": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1829:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1832:    "samtext_lv3_q3_gt_router": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1834:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1836:    "real_benchmark_q3_gt_router": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1838:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1841:    "samtext_lv3_q3_agentctx": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1843:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1845:    "real_benchmark_q3_agentctx": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1847:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1851:    # row on lv3/realtext. lv1/lv2 share the samtext HQ-test GT json.
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1852:    "samtext_lv1_q3_agentctx": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1854:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1856:    "samtext_lv1_q3_v1_baseline": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1858:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1860:    "samtext_lv1_q3_always_accept": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1862:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1864:    "samtext_lv2_q3_agentctx": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1866:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1868:    "samtext_lv2_q3_v1_baseline": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1870:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1872:    "samtext_lv2_q3_always_accept": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1874:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1876:    "samtext_lv3_q3_ceiling_oracle": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1878:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1880:    "real_benchmark_q3_ceiling_oracle": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1882:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1885:    "samtext_lv1_q3_static": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1887:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1889:    "samtext_lv2_q3_static": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1891:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1893:    "samtext_lv3_q3_static": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1895:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1897:    "real_benchmark_q3_static": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1899:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1902:    "real_benchmark_q3_a1s43_agentctx": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1904:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1906:    "real_benchmark_q3_a1s43_vlm_global": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1908:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1911:    "real_benchmark_q3_b1rt_fullest": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1913:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1916:    "samtext_lv3_q3_b2lv3_vlm_global": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1918:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1920:    "samtext_lv3_q3_e1rlv3_agentctx": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1922:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1926:    "samtext_lv3_q3_lv3c_agentctx": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1928:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1931:    "samtext_lv3_q3_conf_threshold": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1933:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1935:    "real_benchmark_q3_conf_threshold": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1937:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1940:    "samtext_lv1_q3_conf_threshold": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1942:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1944:    "samtext_lv2_q3_conf_threshold": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1946:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1949:    "real_benchmark_q3_ic3_static": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1951:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1953:    "real_benchmark_q3_ic3_agentctx": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1955:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1958:    "real_benchmark_q3_e1r_agentctx": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1960:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1963:    "real_benchmark_q3_sched_c25": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1965:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1967:    "real_benchmark_q3_sched_c10-25": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1969:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1971:    "real_benchmark_q3_sched_c10-18-25": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1973:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1975:    "real_benchmark_q3_sched_c18": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1977:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1979:    "real_benchmark_q3_sched_c5-10-18-25": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1981:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1983:    "real_benchmark_q3_sched_c10-15-20-25": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1985:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1987:    "real_benchmark_q3_sched_c10-18-32": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1989:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1992:    "samtext_lv3_q3_vlm_global": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1994:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1996:    "real_benchmark_q3_vlm_global": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1998:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:2001:    "real_benchmark_pho_budget": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:2003:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:2005:    "real_benchmark_pho_confidence": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:2007:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:2009:    "real_benchmark_pho_consistency": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:2011:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:2013:    "real_benchmark_pho_tsmadaptive": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:2015:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:2017:    "real_benchmark_pho_tsmgated": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:2019:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:2021:    "real_benchmark_pho_correct1020": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:2023:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:61:        self.lexicon_type = cfg.MODEL.BATEXT.EVAL_TYPE
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:64:            self._text_eval_gt_path = "datasets/evaluation/gt_totaltext.zip"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:68:            self._text_eval_gt_path = "datasets/evaluation/gt_ctw1500.zip"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:72:            self._text_eval_gt_path = "datasets/evaluation/gt_icdar2015.zip"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:76:            self._text_eval_gt_path = "datasets/evaluation/gt_custom.zip"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:79:            self._text_eval_gt_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:81:        elif "real_benchmark" in dataset_name:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:82:            self._text_eval_gt_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_oct/dataset_test.zip"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:84:        elif "samtext" in dataset_name:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:85:            self._text_eval_gt_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:113:            with open('temp_all_det_cors.txt', 'w') as f2:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:131:        fres = open('temp_all_det_cors.txt', 'r').readlines()
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:151:        os.remove("temp_all_det_cors.txt")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:164:        lexicon = []
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:166:            if not self.lexicon_type == None:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:167:                lexicon_path = 'datasets/totaltext/weak_voc_new.txt'
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:168:                lexicon_fid=open(lexicon_path, 'r')
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:176:                lexicon_fid=open(lexicon_path, 'r')
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:177:                lexicon=[]
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:178:                for line in lexicon_fid.readlines():
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:180:                    lexicon.append(line)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:182:            if not self.lexicon_type == None:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:183:                lexicon_path = 'datasets/CTW1500/weak_voc_new.txt'
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:184:                lexicon_fid=open(lexicon_path, 'r')
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:187:                lexicon_fid=open(lexicon_path, 'r')
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:188:                lexicon=[]
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:189:                for line in lexicon_fid.readlines():
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:191:                    lexicon.append(line)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:194:            if self.lexicon_type==1: 
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:195:                # generic lexicon
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:196:                lexicon_path = 'datasets/icdar2015/GenericVocabulary_new.txt'
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:197:                lexicon_fid=open(lexicon_path, 'r')
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:205:                lexicon_fid=open(lexicon_path, 'r')
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:206:                lexicon=[]
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:207:                for line in lexicon_fid.readlines():
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:209:                    lexicon.append(line)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:210:            if self.lexicon_type==2:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:211:                # weak lexicon
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:212:                lexicon_path = 'datasets/icdar2015/ch4_test_vocabulary_new.txt'
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:213:                lexicon_fid=open(lexicon_path, 'r')
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:221:                lexicon_fid=open(lexicon_path, 'r')
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:222:                lexicon=[]
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:223:                for line in lexicon_fid.readlines():
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:225:                    lexicon.append(line)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:228:        #       "samtext" in self.dataset_name or \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:229:        #       "real_benchmark" in self.dataset_name) and \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:230:        #      self.lexicon_type == 1: # Assuming EVAL_TYPE=1 means "Full Lexicon" for these
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:231:        #     self._logger.info(f"Loading FULL lexicon for {self.dataset_name} (EVAL_TYPE: {self.lexicon_type})")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:232:        #     lexicon_path = "/media/dataset1/text_restoration/100K/images/test/sam_text_test_lexicon.txt"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:243:        #     with open(lexicon_path) as fp:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:244:        #         lexicon = []
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:246:        #             lexicon.append(line.strip())
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:249:              "samtext" in self.dataset_name) and self.lexicon_type == 1:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:250:            #   "real_benchmark" in self.dataset_name) and \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:252:            self._logger.info(f"Loading FULL lexicon for {self.dataset_name} (EVAL_TYPE: {self.lexicon_type})")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:254:            # real_benchmark (Oct) lexicon for samtext datasets (leftover hack, PORTING.md §6),
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:255:            # producing junk Generic-E2E (~0.04) on samtext. Now points at the samtext lexicon.
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:256:            lexicon_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/sam_text_test_lexicon.txt"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:257:            pair_list_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/sam_text_test_pair_list.txt"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:259:            if os.path.exists(lexicon_path) and os.path.exists(pair_list_path):
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:260:                # `pairs` and `lexicon` are already defined in the outer scope.
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:273:                with open(lexicon_path) as fp_lex:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:275:                        lexicon.append(line.strip())
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:276:                if lexicon: # Check if lexicon was actually populated
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:277:                    lexicon_loaded_for_this_eval_type = True
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:278:                    self._logger.info(f"Loaded {len(lexicon)} words and {len(pairs)} pairs for SAM/RealBenchmark.")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:280:                    self._logger.warning(f"SAM lexicon file at {lexicon_path} was empty.")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:282:                self._logger.warning(f"Full lexicon/pair file not found for {self.dataset_name} at {lexicon_path} or {pair_list_path}")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:283:        elif ("real_benchmark" in self.dataset_name) and \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:284:             self.lexicon_type == 1:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:285:            self._logger.info(f"Loading FULL lexicon for {self.dataset_name} (EVAL_TYPE: {self.lexicon_type})")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:287:            # old machine (/home/cvlab08/...), so the lexicon silently stayed EMPTY and
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:288:            # Generic-E2E == None-E2E on every real_benchmark eval run on this machine
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:289:            # (find_match_word returns rec_str unchanged when lexicon is empty).
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:290:            lexicon_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_oct/real_benchmark_lexicon.txt"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:291:            pair_list_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_oct/real_benchmark_pair_list.txt"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:293:            if os.path.exists(lexicon_path) and os.path.exists(pair_list_path):
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:294:                # `pairs` and `lexicon` are already defined in the outer scope.
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:307:                with open(lexicon_path) as fp_lex:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:309:                        lexicon.append(line.strip())
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:310:                if lexicon: # Check if lexicon was actually populated
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:311:                    lexicon_loaded_for_this_eval_type = True
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:312:                    self._logger.info(f"Loaded {len(lexicon)} words and {len(pairs)} pairs for SAM/RealBenchmark.")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:314:                    self._logger.warning(f"RealBenchmark lexicon file at {lexicon_path} was empty.")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:316:                self._logger.warning(f"Full lexicon/pair file not found for {self.dataset_name} at {lexicon_path} or {pair_list_path}")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:318:        def find_match_word(rec_str, pairs, lexicon=None):
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:319:            if not lexicon: # If lexicon list is empty
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:320:                return rec_str, 0 # Return original string, 0 distance (treat as perfect match for "lexicon" purpose)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:326:            for word in lexicon:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:340:                if self.lexicon_type==3:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:341:                    lexicon_path = 'datasets/icdar2015/new_strong_lexicon/new_voc_img_' + str(int(i.split('/')[-1].split('.')[0])) + '.txt'
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:342:                    lexicon_fid=open(lexicon_path, 'r')
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:343:                    pair_list = open('datasets/icdar2015/new_strong_lexicon/pair_voc_img_' + str(int(i.split('/')[-1].split('.')[0])) + '.txt')
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:350:                    lexicon_fid=open(lexicon_path, 'r')
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:351:                    lexicon=[]
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:352:                    for line in lexicon_fid.readlines():
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:354:                        lexicon.append(line)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:392:                if self.lexicon_type is None:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:399:                    match_word, match_dist = find_match_word(rec,pairs,lexicon)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:493:        if not self._text_eval_gt_path:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:498:        # Evaluate non-lexicon results (save details to non_lexicon subdirectory if SAVE_DETAILS is enabled)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:499:        text_result = self.evaluate_with_official_code(result_path, self._text_eval_gt_path, details_dir_suffix="non_lexicon")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:501:        dict_lexicon = {"1": "Generic", "2": "Weak", "3": "Strong"}
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:502:        # Evaluate lexicon results (save details to lexicon subdirectory if SAVE_DETAILS is enabled)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:503:        text_result_full = self.evaluate_with_official_code(result_path_full, self._text_eval_gt_path, details_dir_suffix="lexicon")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:504:        text_result_full["e2e_method"] = dict_lexicon[str(self.lexicon_type)] + "-" + text_result_full["e2e_method"]
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py:60:        # If EVAL_DETAILS_DIR is set, enable saving (unless explicitly disabled via EVAL_SAVE_DETAILS)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py:62:    # Check EVAL_SAVE_DETAILS - it can enable saving or override the default
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py:63:    # If EVAL_DETAILS_DIR is set, EVAL_SAVE_DETAILS will only override if it's explicitly False
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py:64:    eval_save_env = os.getenv("EVAL_SAVE_DETAILS")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py:66:        # EVAL_SAVE_DETAILS was explicitly set, use it
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py:67:        params["SAVE_DETAILS"] = _env_bool("EVAL_SAVE_DETAILS", params["SAVE_DETAILS"])
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py:68:    # If EVAL_SAVE_DETAILS was not set but EVAL_DETAILS_DIR was, SAVE_DETAILS is already True from above
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_gpu2.sh:1:for dataset in "samtext_lv2"; do #"real_benchmark"; do
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_gpu2.sh:6:        EVAL_SAVE_DETAILS=1 EVAL_DETAILS_DIR=details/${dataset}/${model} CUDA_VISIBLE_DEVICES=2 python tools/train_net.py \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_gpu2.sh:8:        --config-file configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_gpu2.sh:11:        TEST.USE_LEXICON False
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_agentic_v2_hl.sh:2:# agentic_v2 Phase 5.1 headline matrix — ABCNetv2 official eval (post-lexicon-fix).
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_agentic_v2_hl.sh:3:# 10 runs: {samtext_lv3,real_benchmark} x 5 arms. ONE pass per cell: the ABCNet
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_agentic_v2_hl.sh:4:# evaluator ignores TEST.USE_LEXICON (lexicon_type = MODEL.BATEXT.EVAL_TYPE = 1)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_agentic_v2_hl.sh:5:# and always emits BOTH None-E2E (unconstrained) and Generic-E2E (lexicon) blocks.
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_agentic_v2_hl.sh:6:# Lexicon paths in text_evaluation_all.py fixed 2026-07-15: samtext now loads the
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_agentic_v2_hl.sh:7:# samtext lexicon (was: real_benchmark Oct hack), real_benchmark now loads the
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_agentic_v2_hl.sh:8:# local Oct files (was: dead /home/cvlab08 path -> silently empty lexicon).
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_agentic_v2_hl.sh:9:# Outputs go to ${dataset}_default/ — the pre-fix ${dataset}_{non_lexicon,lexicon}/
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_agentic_v2_hl.sh:11:# Serialized (evaluator writes scratch files in repo root). Resume: copypaste-E2E
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_agentic_v2_hl.sh:24:for dataset in samtext_lv3 real_benchmark; do
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_agentic_v2_hl.sh:27:    if grep -q "copypaste:.*E2E" "${out}/log.txt" 2>/dev/null; then
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_agentic_v2_hl.sh:36:    EVAL_SAVE_DETAILS=1 EVAL_DETAILS_DIR=details/agentic_v2_hl/default/${dataset}/${model} \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_agentic_v2_hl.sh:38:      --config-file configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/PORTING.md:62:`ABCNETv2_R_50_TotalText_lexicon.yaml` (the config every run script uses).
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/PORTING.md:83:| `/data/hyunbin/dataset1/text_restoration/100K/images/test/dataset_test.zip` | `adet/evaluation/text_evaluation_all.py:79,85` (samtext GT) |
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/PORTING.md:84:| `/data/hyunbin/dataset1/hyunbin/generated_data/real_benchmark_full/dataset_test.zip` | `adet/evaluation/text_evaluation_all.py:82` (real_benchmark GT) |
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/PORTING.md:85:| `/data/hyunbin/dataset1/hyunbin/generated_data/real_benchmark_full/real_benchmark_lexicon.txt` | `adet/evaluation/text_evaluation_all.py:253` |
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/PORTING.md:86:| `/data/hyunbin/dataset1/hyunbin/generated_data/real_benchmark_full/real_benchmark_pair_list.txt` | `adet/evaluation/text_evaluation_all.py:254` |
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/PORTING.md:87:| `/data/text_restoration/real_benchmark_full/dataset_coco_png.json` | `adet/data/builtin.py` — GT json of every `real_benchmark_*` rebuttal registration |
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/PORTING.md:88:| `/data/text_restoration/100K/test/dataset_coco_png.json` | `adet/data/builtin.py` — GT json of every `samtext_lv*` rebuttal registration |
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/PORTING.md:90:⚠️ **Lexicon version mismatch vs TESTR.** This repo reads the *updated* real_benchmark
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/PORTING.md:91:lexicon/pair-list (Oct 2025, 4,545 B lexicon), while TESTR reads the *original* ones
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/PORTING.md:92:(Jul 2025, 5,403 B) from `/data/text_restoration/real_benchmark_full/`. If the two models'
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/PORTING.md:100:| `adet/evaluation/text_evaluation_all.py:253-254` | "FULL lexicon" lexicon + pair-list paths (§3) — see quirk in §6 |
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/PORTING.md:104:Older registrations in `builtin.py` pointing at `/home/cvlab08/...` (and the stale lexicon
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/PORTING.md:124:`EVAL_SAVE_DETAILS=1 EVAL_DETAILS_DIR=...` to dump per-image details). Cross-repo
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/PORTING.md:130:- `text_evaluation_all.py:253-254` hardcodes the **real_benchmark** lexicon inside the
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/PORTING.md:131:  "Loading FULL lexicon" branch that also serves samtext datasets — a leftover hack from a
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/PORTING.md:132:  real_benchmark run. If you evaluate samtext with lexicons through that path, repoint it to
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/PORTING.md:133:  `sam_text_test_lexicon.txt` / `sam_text_test_pair_list.txt` first.
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/PORTING.md:134:- `builtin.py`: `real_benchmark_stage2_FINAL-onlyvlm-prompt__cfg1` points at the
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/PORTING.md:137:- `samtext_lv3_terediff_gtprompt` points at the same `...OCRprompt0_CAPTIONstyle` dir as
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/PORTING.md:138:  `samtext_lv3_terediff_pred_tsmprompt` — likely another copy-paste slip.
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/PORTING.md:139:- See the lexicon version mismatch warning in §3.
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_gpu1.sh:1:for dataset in "samtext_lv1"; do #"real_benchmark"; do
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_gpu1.sh:6:        EVAL_SAVE_DETAILS=1 EVAL_DETAILS_DIR=details/${dataset}/${model} CUDA_VISIBLE_DEVICES=1 python tools/train_net.py \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_gpu1.sh:8:        --config-file configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_gpu1.sh:11:        TEST.USE_LEXICON False
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:1:for dataset in "samtext_lv1" "samtext_lv2" "samtext_lv3" "real_benchmark" ; do #"real_benchmark"; do
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:6:        EVAL_SAVE_DETAILS=1 EVAL_DETAILS_DIR=details/${dataset}/${model} CUDA_VISIBLE_DEVICES=3 python tools/train_net.py \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:8:        --config-file configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:10:        OUTPUT_DIR ./outputs/${dataset}_lexicon/${model} \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:11:        TEST.USE_LEXICON False
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:15:# for dataset in "real_benchmark"; do #"real_benchmark"; do
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:20:#         EVAL_SAVE_DETAILS=1 EVAL_DETAILS_DIR=details/${dataset}/${model} CUDA_VISIBLE_DEVICES=2 python tools/train_net.py \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:22:#         --config-file configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:25:#         TEST.USE_LEXICON False
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:29:# for dataset in "samtext_lv2"; do #"real_benchmark"; do
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:34:#         EVAL_SAVE_DETAILS=1 EVAL_DETAILS_DIR=details/${dataset}/${model} CUDA_VISIBLE_DEVICES=2 python tools/train_net.py \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:36:#         --config-file configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:38:#         OUTPUT_DIR ./outputs/${dataset}_lexicon/${model} \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:39:#         TEST.USE_LEXICON True
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:42:# for dataset in "samtext_lv3"; do #"real_benchmark"; do
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:47:#         EVAL_SAVE_DETAILS=1 EVAL_DETAILS_DIR=details/${dataset}/${model} CUDA_VISIBLE_DEVICES=3 python tools/train_net.py \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:49:#         --config-file configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:51:#         OUTPUT_DIR ./outputs/${dataset}_lexicon/${model} \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:52:#         TEST.USE_LEXICON True
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:56:# for dataset in "real_benchmark"; do #"real_benchmark"; do
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:61:#         EVAL_SAVE_DETAILS=1 EVAL_DETAILS_DIR=details/${dataset}/${model} CUDA_VISIBLE_DEVICES=2 python tools/train_net.py \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:63:#         --config-file /home/cvlab08/projects/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:65:#         OUTPUT_DIR ./outputs/${dataset}_lexicon/${model} \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:66:#         TEST.USE_LEXICON True
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_batch_vis_testr.sh:2:for dataset in "real_benchmark" "samtext_lv1" "samtext_lv2" "samtext_lv3"; do
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_batch_vis_testr.sh:4:  --root  ~/projects/TAIR_eval/TESTR/details/non_lexicon/${dataset} \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_batch_vis_testr.sh:5:  --out   ~/projects/data/tair_result/TESTR_visualizations/non_lexicon/${dataset}_viz \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/.git/logs/refs/heads/master:6:905ff5b1e306c711aae749a408911d5402295740 012a351b2aeecfc76edca894c28a0b412d396469 Paul Cho <paul.hyunbin@gmail.com> 1784072215 +0900	commit: Fix lexicon loading: samtext used real_benchmark-Oct lexicon (hack), real_benchmark pointed at dead cvlab08 path (empty lexicon -> Generic-E2E==None-E2E)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/.git/logs/refs/heads/master:8:c688ca6b4b8cfaa9d3838e9b1aeeca3a31f07296 df0d0f01809a71dd09ac5a47d0b6c98a2ac0a34a Paul Cho <paul.hyunbin@gmail.com> 1784261834 +0900	commit: register Phase 5.2 eval keys (samtext_lv1/lv2 q3 mains + ceiling_oracle lv3/realtext); DATASETS env on q3 runner
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/.git/logs/refs/heads/master:10:0d89d0f977bdf1a8c8e2ad66650f4919b301dfe7 e69d1ebb02a279aa75b21ae51490b7e1bb9d8738 Paul Cho <paul.hyunbin@gmail.com> 1784476367 +0900	commit: Register T2.2 conf_threshold eval keys (samtext_lv3/real_benchmark, tau=0.9951 @ 06508cbe)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/.git/logs/refs/heads/master:11:e69d1ebb02a279aa75b21ae51490b7e1bb9d8738 0510d67c10000ba9c2d597bf3bf9b6d12cbb711e Paul Cho <paul.hyunbin@gmail.com> 1784667066 +0900	commit: Register E1 vlm_global eval keys (samtext_lv3/real_benchmark)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/.git/logs/refs/heads/master:12:0510d67c10000ba9c2d597bf3bf9b6d12cbb711e b3418017d0c94db37fe27e27d2485b38c68f9303 Paul Cho <paul.hyunbin@gmail.com> 1784698912 +0900	commit: register real_benchmark_q3_sched_* keys (E5 schedule ablation, 7 arms)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/.git/logs/refs/heads/master:13:b3418017d0c94db37fe27e27d2485b38c68f9303 6b41e9d2634bb3ec0c6b9d4920587f644ce6e745 Paul Cho <paul.hyunbin@gmail.com> 1784709642 +0900	commit: register real_benchmark_q3_e1r_agentctx (E1-R same-day rerun)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/.git/logs/refs/heads/master:15:0f0b3a09b68f25bdbcdbb952d8ace604fd0d39a6 7a6efd42ab8aa4133d58afe92f538a273dbd3bcc Paul Cho <paul.hyunbin@gmail.com> 1784824072 +0900	commit: register real_benchmark_q3_b1rt_fullest (B-slate B1 frozen readout; full-set GT)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/.git/logs/refs/heads/master:16:7a6efd42ab8aa4133d58afe92f538a273dbd3bcc 8c8b73cf92217729981f960ce5068ac57dc5abf0 Paul Cho <paul.hyunbin@gmail.com> 1784892043 +0900	commit: register samtext_lv3_q3_b2lv3_vlm_global (B-slate B2 frozen readout; lv3 full-set GT; mirrors b1rt registration)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/.git/logs/refs/heads/master:17:8c8b73cf92217729981f960ce5068ac57dc5abf0 8f2cf463f1fe91e58bd697192ba20c6168b3bc36 Paul Cho <paul.hyunbin@gmail.com> 1785261216 +0900	commit: Register T2.2 conf_threshold Lv1/Lv2 eval keys (samtext_lv1/lv2, same frozen tau @ 06508cbe)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/.git/logs/refs/heads/master:18:8f2cf463f1fe91e58bd697192ba20c6168b3bc36 29aaf07326e1fc8430cb7d4ab5f6439f5553bcc6 Paul Cho <paul.hyunbin@gmail.com> 1785337875 +0900	commit: Register initcap_q3 ic3 eval keys (real_benchmark, Qwen3-VL initial-caption ablation)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/.git/logs/refs/heads/master:19:29aaf07326e1fc8430cb7d4ab5f6439f5553bcc6 045f26796a6ea54492635cf0823e613e859e42f6 Paul Cho <paul.hyunbin@gmail.com> 1785488280 +0900	commit: Register suppl_abl eight-arm real_benchmark_q3 keys (noreverify dropped by author decision 2026-07-31)
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_record_comparisons_abcnet_tsm.sh:1:for dataset in samtext_lv1 samtext_lv2 samtext_lv3 real_benchmark; do
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/PORTING.md:61:`TESTR_R_50_Polygon_TotalText_lexicon.yaml:6` (the config every `run_*.sh` uses).
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/PORTING.md:82:| `/data/text_restoration/100K/test/dataset_test.zip` | `adet/evaluation/text_evaluation.py:77,83` (samtext GT) |
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/PORTING.md:83:| `/data/text_restoration/real_benchmark_full/dataset_test.zip` | `adet/evaluation/text_evaluation.py:80` (real_benchmark GT) |
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/PORTING.md:84:| `/data/hyunbin/dataset1/text_restoration/100K/images/test/sam_text_test_lexicon.txt` | `adet/evaluation/lexicon_procesor.py:124` |
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/PORTING.md:85:| `/data/hyunbin/dataset1/text_restoration/100K/images/test/sam_text_test_pair_list.txt` | `adet/evaluation/lexicon_procesor.py:125` |
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/PORTING.md:86:| `/data/text_restoration/real_benchmark_full/real_benchmark_lexicon.txt` | `adet/evaluation/lexicon_procesor.py:128` |
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/PORTING.md:87:| `/data/text_restoration/real_benchmark_full/real_benchmark_pair_list.txt` | `adet/evaluation/lexicon_procesor.py:129` |
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/PORTING.md:88:| `/data/text_restoration/real_benchmark_full/dataset_coco_png.json` | `adet/data/builtin.py` — GT json of every `real_benchmark_*` rebuttal registration |
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/PORTING.md:89:| `/data/text_restoration/100K/test/dataset_coco_png.json` | `adet/data/builtin.py` — GT json of every `samtext_lv*` rebuttal registration |
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/PORTING.md:91:⚠️ **Lexicon version mismatch vs ABCNetv2.** This repo reads the *original* real_benchmark
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/PORTING.md:92:lexicon/pair-list (Jul 2025, 5,403 B lexicon), while ABCNetv2 reads the *updated* ones
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/PORTING.md:93:(Oct 2025, 4,545 B) from `/data/hyunbin/dataset1/hyunbin/generated_data/real_benchmark_full/`.
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/PORTING.md:101:| `adet/evaluation/lexicon_procesor.py:124-129` | lexicon + pair-list paths (§3) |
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/PORTING.md:124:Typical run entry points: `run_lexicon.sh` / `run_non_lexicon.sh` (evaluation),
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/PORTING.md:131:- `builtin.py`: `real_benchmark_stage2_FINAL-onlyvlm-prompt__cfg1` points at the
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/PORTING.md:134:- See the lexicon version mismatch warning in §3.
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/.git/COMMIT_EDITMSG:1:Register suppl_abl eight-arm real_benchmark_q3 keys (noreverify dropped by author decision 2026-07-31)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/.git/logs/HEAD:6:905ff5b1e306c711aae749a408911d5402295740 012a351b2aeecfc76edca894c28a0b412d396469 Paul Cho <paul.hyunbin@gmail.com> 1784072215 +0900	commit: Fix lexicon loading: samtext used real_benchmark-Oct lexicon (hack), real_benchmark pointed at dead cvlab08 path (empty lexicon -> Generic-E2E==None-E2E)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/.git/logs/HEAD:8:c688ca6b4b8cfaa9d3838e9b1aeeca3a31f07296 df0d0f01809a71dd09ac5a47d0b6c98a2ac0a34a Paul Cho <paul.hyunbin@gmail.com> 1784261834 +0900	commit: register Phase 5.2 eval keys (samtext_lv1/lv2 q3 mains + ceiling_oracle lv3/realtext); DATASETS env on q3 runner
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/.git/logs/HEAD:10:0d89d0f977bdf1a8c8e2ad66650f4919b301dfe7 e69d1ebb02a279aa75b21ae51490b7e1bb9d8738 Paul Cho <paul.hyunbin@gmail.com> 1784476367 +0900	commit: Register T2.2 conf_threshold eval keys (samtext_lv3/real_benchmark, tau=0.9951 @ 06508cbe)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/.git/logs/HEAD:11:e69d1ebb02a279aa75b21ae51490b7e1bb9d8738 0510d67c10000ba9c2d597bf3bf9b6d12cbb711e Paul Cho <paul.hyunbin@gmail.com> 1784667066 +0900	commit: Register E1 vlm_global eval keys (samtext_lv3/real_benchmark)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/.git/logs/HEAD:12:0510d67c10000ba9c2d597bf3bf9b6d12cbb711e b3418017d0c94db37fe27e27d2485b38c68f9303 Paul Cho <paul.hyunbin@gmail.com> 1784698912 +0900	commit: register real_benchmark_q3_sched_* keys (E5 schedule ablation, 7 arms)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/.git/logs/HEAD:13:b3418017d0c94db37fe27e27d2485b38c68f9303 6b41e9d2634bb3ec0c6b9d4920587f644ce6e745 Paul Cho <paul.hyunbin@gmail.com> 1784709642 +0900	commit: register real_benchmark_q3_e1r_agentctx (E1-R same-day rerun)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/.git/logs/HEAD:15:0f0b3a09b68f25bdbcdbb952d8ace604fd0d39a6 7a6efd42ab8aa4133d58afe92f538a273dbd3bcc Paul Cho <paul.hyunbin@gmail.com> 1784824072 +0900	commit: register real_benchmark_q3_b1rt_fullest (B-slate B1 frozen readout; full-set GT)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/.git/logs/HEAD:16:7a6efd42ab8aa4133d58afe92f538a273dbd3bcc 8c8b73cf92217729981f960ce5068ac57dc5abf0 Paul Cho <paul.hyunbin@gmail.com> 1784892043 +0900	commit: register samtext_lv3_q3_b2lv3_vlm_global (B-slate B2 frozen readout; lv3 full-set GT; mirrors b1rt registration)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/.git/logs/HEAD:17:8c8b73cf92217729981f960ce5068ac57dc5abf0 8f2cf463f1fe91e58bd697192ba20c6168b3bc36 Paul Cho <paul.hyunbin@gmail.com> 1785261216 +0900	commit: Register T2.2 conf_threshold Lv1/Lv2 eval keys (samtext_lv1/lv2, same frozen tau @ 06508cbe)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/.git/logs/HEAD:18:8f2cf463f1fe91e58bd697192ba20c6168b3bc36 29aaf07326e1fc8430cb7d4ab5f6439f5553bcc6 Paul Cho <paul.hyunbin@gmail.com> 1785337875 +0900	commit: Register initcap_q3 ic3 eval keys (real_benchmark, Qwen3-VL initial-caption ablation)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/.git/logs/HEAD:19:29aaf07326e1fc8430cb7d4ab5f6439f5553bcc6 045f26796a6ea54492635cf0823e613e859e42f6 Paul Cho <paul.hyunbin@gmail.com> 1785488280 +0900	commit: Register suppl_abl eight-arm real_benchmark_q3 keys (noreverify dropped by author decision 2026-07-31)
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_agentic_v2_q3.sh:3:# {non_lexicon,lexicon} x {samtext_lv3,real_benchmark} x $ARMS (env-overridable
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_agentic_v2_q3.sh:11:DATASETS=${DATASETS:-"samtext_lv3 real_benchmark"}   # 5.2: "samtext_lv1 samtext_lv2"
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_agentic_v2_q3.sh:19:for mode in non_lexicon lexicon; do
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_agentic_v2_q3.sh:20:  lex=False; [ "$mode" = "lexicon" ] && lex=True
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_agentic_v2_q3.sh:24:      if grep -q "copypaste:.*E2E" "${out}/log.txt" 2>/dev/null; then
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_agentic_v2_q3.sh:31:      EVAL_SAVE_DETAILS=1 EVAL_DETAILS_DIR=details/agentic_v2_q3/${mode}/${dataset}/${model} \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_agentic_v2_q3.sh:33:        --config-file configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_agentic_v2_q3.sh:36:        TEST.USE_LEXICON ${lex}
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/compare_model_stats_testr_tsm.py:189:        help="Directory containing per-image CSVs (e.g., details/non_lexicon/<dataset>_compare_csv).",
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/compare_model_stats_testr_tsm.py:204:        help="Optional dataset name for labeling in the report (e.g., real_benchmark, samtext_lv3).",
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_record_comprasions_testr_tsm.sh:1:for dataset in samtext_lv1 samtext_lv2 samtext_lv3 realtext; do
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_record_comprasions_testr_tsm.sh:3:  --csv-dir details/non_lexicon/${dataset}_compare_csv \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon.sh:1:# # EVAL_SAVE_DETAILS=1 EVAL_DETAILS_DIR=details/${dataset}_lexicon/${model} <= 얘로 결과 저장하게 설정
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon.sh:4:# for dataset in "real_benchmark"; do
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon.sh:6:# # # for dataset in "samtext_lv3"; do #"real_benchmark"; do
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon.sh:9:#         EVAL_SAVE_DETAILS=1 EVAL_DETAILS_DIR=details/${dataset}_lexicon/${model} CUDA_VISIBLE_DEVICES=1 python tools/train_net.py \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon.sh:11:#         --config-file configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon.sh:13:#         OUTPUT_DIR ./outputs/${dataset}_lexicon/test_${model} \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon.sh:14:#         TEST.USE_LEXICON True
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon.sh:18:for dataset in "samtext_lv1" "samtext_lv2" "samtext_lv3" "real_benchmark" ; do #"real_benchmark"; do
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon.sh:21:        EVAL_SAVE_DETAILS=1 EVAL_DETAILS_DIR=details/${dataset}_lexicon/${model} CUDA_VISIBLE_DEVICES=1 python tools/train_net.py \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon.sh:23:        --config-file configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon.sh:25:        OUTPUT_DIR ./outputs/${dataset}_lexicon/test_${model} \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon.sh:26:        TEST.USE_LEXICON True
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon.sh:30:# for dataset in "real_benchmark" ; do #"real_benchmark"; do
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon.sh:33:#         EVAL_SAVE_DETAILS=1 EVAL_DETAILS_DIR=details/${dataset}_lexicon/${model} CUDA_VISIBLE_DEVICES=1 python tools/train_net.py \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon.sh:35:#         --config-file configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon.sh:37:#         OUTPUT_DIR ./outputs/${dataset}_lexicon/test_${model} \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon.sh:38:#         TEST.USE_LEXICON True
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_batch_vis.sh:2:for dataset in "real_benchmark" "samtext_lv1" "samtext_lv2" "samtext_lv3"; do
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_batch_vis.sh:4:  --root  ~/projects/TAIR_eval/TESTR/details/${dataset}_lexicon \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_batch_vis.sh:5:  --out   ~/projects/data/tair_result/TESTR_visualizations/${dataset}_lexicon_viz \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_find_comparison_visualize_only.sh:2:    --dataset samtext_lv2 \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_find_comparison_visualize_only.sh:3:    --csv-dir ~/projects/TAIR_eval/TESTR/details/samtext_lv2_lexicon_compare_csv \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_find_comparison_visualize_only.sh:5:    --out-dir ~/projects/TAIR_eval/TESTR/details/sample_samtext_lv2_lexicon_compare_grid \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_non_lexicon.sh:3:# for dataset in "samtext_lv3"; do
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_non_lexicon.sh:7:# for dataset in "real_benchmark"; do #"real_benchmark"; do
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_non_lexicon.sh:10:#         EVAL_SAVE_DETAILS=1 EVAL_DETAILS_DIR=details/non_lexicon/${dataset}/${model} CUDA_VISIBLE_DEVICES=0 python tools/train_net.py \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_non_lexicon.sh:12:#             --config-file configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_non_lexicon.sh:14:#             OUTPUT_DIR ./outputs/${dataset}_non_lexicon/test_${model} \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_non_lexicon.sh:15:#             TEST.USE_LEXICON False
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_non_lexicon.sh:19:for dataset in "samtext_lv1" "samtext_lv2" "samtext_lv3" "real_benchmark" ; do #"real_benchmark"; do
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_non_lexicon.sh:22:        EVAL_SAVE_DETAILS=1 EVAL_DETAILS_DIR=details/non_lexicon/${dataset}/${model} CUDA_VISIBLE_DEVICES=2 python tools/train_net.py \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_non_lexicon.sh:24:        --config-file configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_non_lexicon.sh:26:        OUTPUT_DIR ./outputs/${dataset}_non_lexicon/test_${model} \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_non_lexicon.sh:27:        TEST.USE_LEXICON False
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_non_lexicon.sh:31:# for dataset in "real_benchmark"; do #"real_benchmark"; do
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_non_lexicon.sh:35:#         EVAL_SAVE_DETAILS=1 EVAL_DETAILS_DIR=details/non_lexicon/${dataset}/${model} CUDA_VISIBLE_DEVICES=0 python tools/train_net.py \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_non_lexicon.sh:37:#         --config-file configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_non_lexicon.sh:39:#         OUTPUT_DIR ./outputs/${dataset}_non_lexicon/test_${model} \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_non_lexicon.sh:40:#         TEST.USE_LEXICON False
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/testr_lexicon_results.csv:2:TESTR (TotalText Finetuned),samtext_lv2,stage1_dit4sr_finetune_lqbranch,,,,,,,,,,,
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/testr_lexicon_results.csv:3:TESTR (TotalText Finetuned),samtext_lv2,stage3_dit4sr_ocrloss_001_hqlq_3k,,,,,,,,,,,
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/testr_lexicon_results.csv:4:TESTR (TotalText Finetuned),samtext_lv2,stage3_dit4sr_ocrloss_001_hqlq_5k,,,,,,,,,,,
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/testr_lexicon_results.csv:5:TESTR (TotalText Finetuned),samtext_lv2,stage3_dit4sr_orcloss_00002_hqlq_3k,,,,,,,,,,,
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/testr_lexicon_results.csv:6:TESTR (TotalText Finetuned),samtext_lv2,stage3_dit4sr_orcloss_00002_lq_3k,,,,,,,,,,,
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/testr_lexicon_results.csv:7:TESTR (TotalText Finetuned),samtext_lv2,stage1_dit4sr_jihye_32k,,,,,,,,,,,
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/testr_lexicon_results.csv:8:TESTR (TotalText Finetuned),real_benchmark,stage1_dit4sr_finetune_lqbranch,,,,,,,,,,,
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/testr_lexicon_results.csv:9:TESTR (TotalText Finetuned),real_benchmark,stage3_dit4sr_ocrloss_001_hqlq_3k,,,,,,,,,,,
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/testr_lexicon_results.csv:10:TESTR (TotalText Finetuned),real_benchmark,stage3_dit4sr_ocrloss_001_hqlq_5k,,,,,,,,,,,
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/testr_lexicon_results.csv:11:TESTR (TotalText Finetuned),real_benchmark,stage3_dit4sr_orcloss_00002_hqlq_3k,,,,,,,,,,,
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/testr_lexicon_results.csv:12:TESTR (TotalText Finetuned),real_benchmark,stage3_dit4sr_orcloss_00002_lq_3k,,,,,,,,,,,
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/testr_lexicon_results.csv:13:TESTR (TotalText Finetuned),real_benchmark,stage1_dit4sr_jihye_32k,,,,,,,,,,,
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon_gpu2.sh:2:# for dataset in "samtext_lv2" "real_benchmark"; do
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon_gpu2.sh:4:for dataset in "samtext_lv2"; do #"real_benchmark"; do
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon_gpu2.sh:7:        EVAL_SAVE_DETAILS=1 EVAL_DETAILS_DIR=details/${dataset}_lexicon/${model} CUDA_VISIBLE_DEVICES=2 python tools/train_net.py \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon_gpu2.sh:9:        --config-file configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon_gpu2.sh:11:        OUTPUT_DIR ./outputs/${dataset}_lexicon/test_${model} \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon_gpu2.sh:12:        TEST.USE_LEXICON True
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon_gpu0.sh:2:# for dataset in "samtext_lv2" "real_benchmark"; do
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon_gpu0.sh:4:for dataset in "real_benchmark"; do #"real_benchmark"; do
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon_gpu0.sh:7:        EVAL_SAVE_DETAILS=1 EVAL_DETAILS_DIR=details/${dataset}_lexicon/${model} CUDA_VISIBLE_DEVICES=0 python tools/train_net.py \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon_gpu0.sh:9:        --config-file configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon_gpu0.sh:11:        OUTPUT_DIR ./outputs/${dataset}_lexicon/test_${model} \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon_gpu0.sh:12:        TEST.USE_LEXICON True
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:36:    prh_pattern = re.compile(r"copypaste:\s*([0-9.]+),([0-9.]+),([0-9.]+)")
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:60:        elif "Task: None-E2E_RESULTS" in line:  # ABCNetv2 non-lexicon
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:62:        elif "Task: Generic-E2E_RESULTS" in line:  # ABCNetv2 with lexicon (generic/full)
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:64:        elif "Task: Full-E2E_RESULTS" in line:  # TESTR with lexicon
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:66:        elif "copypaste: precision,recall,hmean" in line:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:70:        elif current_task and "copypaste:" in line:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:96:        # real_benchmark models
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:97:        ("real_benchmark", "stage2_FINAL-null-prompt__cfg1", "Null Prompt", "null"),
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:98:        ("real_benchmark", "stage2_FINAL-gt-prompt__cfg1", "GT Prompt", "gt"),
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:99:        ("real_benchmark", "stage2__FINAL-vlm-ques2-qwenvl-7b-correct-10-20__cfg1", "Qwen-VL 7B", "qwenvl-7b"),
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:100:        ("real_benchmark", "stage2__FINAL-vlm-ques2-qwen3vl-8b-correct-10-20__cfg1", "Qwen3-VL 8B", "qwen3vl-8b"),
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:101:        ("real_benchmark", "stage2_FINAL-onlyvlm-prompt__cfg1", "Only VLM Prompt", "onlyvlm"),
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:102:        ("real_benchmark", "stage2__FINAL-qwen3vl-prompt__cfg1", "Qwen3-VL 8B", "qwen3vl-8b"),
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:104:        # samtext_lv3 models
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:105:        ("samtext_lv3", "stage2_FINAL-null-prompt__cfg1", "Null Prompt", "null"),
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:106:        ("samtext_lv3", "stage2_FINAL-gt-prompt__cfg1", "GT Prompt", "gt"),
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:107:        ("samtext_lv3", "stage2__FINAL-vlm-ques1-qwenvl-7b-correct-10__cfg1", "Qwen-VL 7B", "qwenvl-7b"),
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:108:        ("samtext_lv3", "stage2__FINAL-vlm-ques1-qwen3vl-7b-correct-10__cfg1", "Qwen3-VL 7B", "qwen3vl-7b"),
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:109:        ("samtext_lv3", "stage2__FINAL-qwen3vl-prompt__cfg1", "Qwen3-VL 8B", "qwen3vl-8b"),
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:110:        # samtext_lv1 models
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:111:        ("samtext_lv1", "stage2__FINAL-null-prompt__cfg1", "Null Prompt", "null"),
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:112:        ("samtext_lv1", "stage2__FINAL-vlm-ques1-qwenvl-7b-correct-10__cfg1", "Qwen-VL 7B", "qwenvl-7b"),
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:113:        ("samtext_lv1", "stage2__FINAL-vlm-ques1-qwen3vl-8b-correct-10__cfg1", "Qwen3-VL 8B", "qwen3vl-8b"),
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:114:        ("samtext_lv1", "stage2__FINAL-qwen3vl-prompt__cfg1", "Qwen3-VL 8B", "qwen3vl-8b"),
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:115:        # samtext_lv2 models
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:116:        ("samtext_lv2", "stage2__FINAL-null-prompt__cfg1", "Null Prompt", "null"),
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:117:        ("samtext_lv2", "stage2__FINAL-vlm-ques1-qwenvl-7b-correct-10__cfg1", "Qwen-VL 7B", "qwenvl-7b"),
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:118:        ("samtext_lv2", "stage2__FINAL-vlm-ques1-qwen3vl-8b-correct-10__cfg1", "Qwen3-VL 8B", "qwen3vl-8b"),
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:119:        ("samtext_lv2", "stage2__FINAL-qwen3vl-prompt__cfg1", "Qwen3-VL 8B", "qwen3vl-8b"),
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:129:        # - real_benchmark: OUTPUT_DIR = outputs/real_benchmark/{model}/ with USE_LEXICON False
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:130:        # - samtext_lv3: OUTPUT_DIR = outputs/samtext_lv3_lexicon/{model}/ with USE_LEXICON True
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:133:        # - None-E2E_RESULTS = without lexicon
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:134:        # - Generic-E2E_RESULTS = with lexicon (if USE_LEXICON=True, otherwise same as None)
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:136:        # All datasets use outputs/{dataset}_lexicon/{model}/ based on run_inference_logging.sh
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:137:        log_dir = os.path.join(base_dir, f"{dataset}_lexicon", model_name)
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:143:        # E2E = None-E2E_RESULTS (without lexicon)
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:144:        # E2E_Full = Generic-E2E_RESULTS (with lexicon if enabled)
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:175:        non_lexicon_dir = os.path.join(base_dir, f"{dataset}_non_lexicon", f"test_{model_name}")
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:176:        lexicon_dir = os.path.join(base_dir, f"{dataset}_lexicon", f"test_{model_name}")
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:178:        non_lexicon_log = os.path.join(non_lexicon_dir, "log.txt")
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:179:        lexicon_log = os.path.join(lexicon_dir, "log.txt")
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:181:        non_lex_metrics = parse_log_file(non_lexicon_log)
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:182:        lex_metrics = parse_log_file(lexicon_log)
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:238:        for dataset in ["real_benchmark", "samtext_lv3", "samtext_lv1", "samtext_lv2"]:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/find_model_comparisons.py:177:    if dataset == "real_benchmark":
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/find_model_comparisons.py:178:        annot_path = "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/real_benchmark_dataset.json"
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/find_model_comparisons.py:179:        image_dir = "/home/cvlab08/projects/data2/text_restoration/real_benchmark_full/HQ"
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/find_model_comparisons.py:180:    elif dataset.startswith("samtext"):
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/find_model_comparisons.py:291:        dataset: Dataset name (e.g., "real_benchmark")
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/find_model_comparisons.py:321:        # Support both old format ({dataset}_lexicon_viz) and new format ({dataset}_viz)
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/find_model_comparisons.py:325:            os.path.join(viz_root, f"{dataset}_lexicon_viz", model, f"{sample_id}.jpg"),
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/find_model_comparisons.py:326:            os.path.join(viz_root, f"{dataset}_lexicon_viz", model, f"{sample_id}.png"),
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/find_model_comparisons.py:524:        help="Dataset name (e.g., 'real_benchmark', 'samtext_lv1')"
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/find_model_comparisons.py:530:             "Defaults to ~/projects/TAIR_eval/TESTR/details/{dataset}_lexicon_compare_csv"
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/find_model_comparisons.py:605:            f"~/projects/TAIR_eval/TESTR/details/{args.dataset}_lexicon_compare_csv"
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon_gpu3.sh:2:# for dataset in "samtext_lv2" "real_benchmark"; do
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon_gpu3.sh:4:for dataset in "samtext_lv3"; do #"real_benchmark"; do
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon_gpu3.sh:7:        EVAL_SAVE_DETAILS=1 EVAL_DETAILS_DIR=details/${dataset}_lexicon/${model} CUDA_VISIBLE_DEVICES=3 python tools/train_net.py \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon_gpu3.sh:9:        --config-file configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon_gpu3.sh:11:        OUTPUT_DIR ./outputs/${dataset}_lexicon/test_${model} \
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon_gpu3.sh:12:        TEST.USE_LEXICON True
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_testr_results.py:24:    prh_pattern = re.compile(r"copypaste:\s*([0-9.]+),([0-9.]+),([0-9.]+)")
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_testr_results.py:50:        elif "copypaste: precision,recall,hmean" in line:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_testr_results.py:76:    datasets = ["samtext_lv2", "real_benchmark"]
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_testr_results.py:91:    csv_output_file = "testr_lexicon_results.csv"
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_testr_results.py:108:            # Construct paths for both lexicon and non-lexicon versions
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_testr_results.py:109:            non_lexicon_dir = os.path.join(base_output_dir, f"{dataset}_non_lexicon", f"test_{model}")
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_testr_results.py:110:            lexicon_dir = os.path.join(base_output_dir, f"{dataset}_lexicon", f"test_{model}")
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_testr_results.py:112:            non_lexicon_log = os.path.join(non_lexicon_dir, "log.txt")
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_testr_results.py:113:            lexicon_log = os.path.join(lexicon_dir, "log.txt")
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_testr_results.py:115:            # Parse non-lexicon results
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_testr_results.py:116:            non_lexicon_metrics = parse_log_file(non_lexicon_log)
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_testr_results.py:117:            # Parse lexicon results
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_testr_results.py:118:            lexicon_metrics = parse_log_file(lexicon_log)
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_testr_results.py:121:            # Detection results should be the same, so we use non-lexicon (or lexicon, doesn't matter)
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_testr_results.py:122:            # E2E results from non-lexicon go to E2E_P/R/F
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_testr_results.py:123:            # E2E results from lexicon go to E2E_Full_P/R/F
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_testr_results.py:124:            # NED can come from either (typically from the version being used, let's use lexicon)

exec
/bin/bash -lc "find /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet -type f -name '*.py' -print0 | xargs -0 rg -l \"DETECTION_ONLY_RESULTS|EVAL_SAVE_DETAILS|real_benchmark_jul|real_benchmark_oct|dataset_test.zip|sam_text_test_pair|summary.csv\" | sort" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script_ic15.py
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/data/builtin.py
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/lexicon_procesor.py
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_scrip_orig.py
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_evaluation.py

exec
/bin/bash -lc "nl -ba /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/tools/train_net.py | sed -n '1,260p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
     2	"""
     3	Detection Training Script.
     4	
     5	This scripts reads a given config file and runs the training or evaluation.
     6	It is an entry point that is made to train standard models in detectron2.
     7	
     8	In order to let one script support training of many models,
     9	this script contains logic that are specific to these built-in models and therefore
    10	may not be suitable for your own project.
    11	For example, your research project perhaps only needs a single "evaluator".
    12	
    13	Therefore, we recommend you to use detectron2 as an library and take
    14	this file as an example of how to use the library.
    15	You may want to write your own script with your datasets and other customizations.
    16	"""
    17	
    18	import logging
    19	import os
    20	from collections import OrderedDict
    21	from typing import Any, Dict, List, Set
    22	import torch
    23	import itertools
    24	from torch.nn.parallel import DistributedDataParallel
    25	
    26	import detectron2.utils.comm as comm
    27	from detectron2.data import MetadataCatalog, build_detection_train_loader
    28	from detectron2.engine import DefaultTrainer, default_argument_parser, default_setup, hooks, launch
    29	from detectron2.utils.events import EventStorage
    30	from detectron2.evaluation import (
    31	    COCOEvaluator,
    32	    COCOPanopticEvaluator,
    33	    DatasetEvaluators,
    34	    LVISEvaluator,
    35	    PascalVOCDetectionEvaluator,
    36	    SemSegEvaluator,
    37	    verify_results,
    38	)
    39	from detectron2.solver.build import maybe_add_gradient_clipping
    40	from detectron2.modeling import GeneralizedRCNNWithTTA
    41	from detectron2.utils.logger import setup_logger
    42	
    43	from adet.data.dataset_mapper import DatasetMapperWithBasis
    44	from adet.config import get_cfg
    45	from adet.checkpoint import AdetCheckpointer
    46	from adet.evaluation import TextEvaluator
    47	
    48	
    49	class Trainer(DefaultTrainer):
    50	    """
    51	    This is the same Trainer except that we rewrite the
    52	    `build_train_loader`/`resume_or_load` method.
    53	    """
    54	    def build_hooks(self):
    55	        """
    56	        Replace `DetectionCheckpointer` with `AdetCheckpointer`.
    57	
    58	        Build a list of default hooks, including timing, evaluation,
    59	        checkpointing, lr scheduling, precise BN, writing events.
    60	        """
    61	        ret = super().build_hooks()
    62	        for i in range(len(ret)):
    63	            if isinstance(ret[i], hooks.PeriodicCheckpointer):
    64	                self.checkpointer = AdetCheckpointer(
    65	                    self.model,
    66	                    self.cfg.OUTPUT_DIR,
    67	                    optimizer=self.optimizer,
    68	                    scheduler=self.scheduler,
    69	                )
    70	                ret[i] = hooks.PeriodicCheckpointer(self.checkpointer, self.cfg.SOLVER.CHECKPOINT_PERIOD)
    71	        return ret
    72	    
    73	    def resume_or_load(self, resume=True):
    74	        checkpoint = self.checkpointer.resume_or_load(self.cfg.MODEL.WEIGHTS, resume=resume)
    75	        if resume and self.checkpointer.has_checkpoint():
    76	            self.start_iter = checkpoint.get("iteration", -1) + 1
    77	
    78	    def train_loop(self, start_iter: int, max_iter: int):
    79	        """
    80	        Args:
    81	            start_iter, max_iter (int): See docs above
    82	        """
    83	        logger = logging.getLogger("adet.trainer")
    84	        logger.info("Starting training from iteration {}".format(start_iter))
    85	
    86	        self.iter = self.start_iter = start_iter
    87	        self.max_iter = max_iter
    88	
    89	        with EventStorage(start_iter) as self.storage:
    90	            self.before_train()
    91	            for self.iter in range(start_iter, max_iter):
    92	                self.before_step()
    93	                self.run_step()
    94	                self.after_step()
    95	            self.after_train()
    96	
    97	    def train(self):
    98	        """
    99	        Run training.
   100	
   101	        Returns:
   102	            OrderedDict of results, if evaluation is enabled. Otherwise None.
   103	        """
   104	        self.train_loop(self.start_iter, self.max_iter)
   105	        if hasattr(self, "_last_eval_results") and comm.is_main_process():
   106	            verify_results(self.cfg, self._last_eval_results)
   107	            return self._last_eval_results
   108	
   109	    @classmethod
   110	    def build_train_loader(cls, cfg):
   111	        """
   112	        Returns:
   113	            iterable
   114	
   115	        It calls :func:`detectron2.data.build_detection_train_loader` with a customized
   116	        DatasetMapper, which adds categorical labels as a semantic mask.
   117	        """
   118	        mapper = DatasetMapperWithBasis(cfg, True)
   119	        return build_detection_train_loader(cfg, mapper=mapper)
   120	
   121	    @classmethod
   122	    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
   123	        """
   124	        Create evaluator(s) for a given dataset.
   125	        This uses the special metadata "evaluator_type" associated with each builtin dataset.
   126	        For your own dataset, you can simply create an evaluator manually in your
   127	        script and do not have to worry about the hacky if-else logic here.
   128	        """
   129	        if output_folder is None:
   130	            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
   131	        evaluator_list = []
   132	        evaluator_type = MetadataCatalog.get(dataset_name).evaluator_type
   133	        if evaluator_type in ["sem_seg", "coco_panoptic_seg"]:
   134	            evaluator_list.append(
   135	                SemSegEvaluator(
   136	                    dataset_name,
   137	                    distributed=True,
   138	                    num_classes=cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES,
   139	                    ignore_label=cfg.MODEL.SEM_SEG_HEAD.IGNORE_VALUE,
   140	                    output_dir=output_folder,
   141	                )
   142	            )
   143	        if evaluator_type in ["coco", "coco_panoptic_seg"]:
   144	            evaluator_list.append(COCOEvaluator(dataset_name, cfg, True, output_folder))
   145	        if evaluator_type == "coco_panoptic_seg":
   146	            evaluator_list.append(COCOPanopticEvaluator(dataset_name, output_folder))
   147	        if evaluator_type == "pascal_voc":
   148	            return PascalVOCDetectionEvaluator(dataset_name)
   149	        if evaluator_type == "lvis":
   150	            return LVISEvaluator(dataset_name, cfg, True, output_folder)
   151	        if evaluator_type == "text":
   152	            return TextEvaluator(dataset_name, cfg, True, output_folder)
   153	        if len(evaluator_list) == 0:
   154	            raise NotImplementedError(
   155	                "no Evaluator for the dataset {} with the type {}".format(
   156	                    dataset_name, evaluator_type
   157	                )
   158	            )
   159	        if len(evaluator_list) == 1:
   160	            return evaluator_list[0]
   161	        return DatasetEvaluators(evaluator_list)
   162	
   163	    @classmethod
   164	    def test_with_TTA(cls, cfg, model):
   165	        logger = logging.getLogger("adet.trainer")
   166	        # In the end of training, run an evaluation with TTA
   167	        # Only support some R-CNN models.
   168	        logger.info("Running inference with test-time augmentation ...")
   169	        model = GeneralizedRCNNWithTTA(cfg, model)
   170	        evaluators = [
   171	            cls.build_evaluator(
   172	                cfg, name, output_folder=os.path.join(cfg.OUTPUT_DIR, "inference_TTA")
   173	            )
   174	            for name in cfg.DATASETS.TEST
   175	        ]
   176	        res = cls.test(cfg, model, evaluators)
   177	        res = OrderedDict({k + "_TTA": v for k, v in res.items()})
   178	        return res
   179	
   180	    @classmethod
   181	    def build_optimizer(cls, cfg, model):
   182	        def match_name_keywords(n, name_keywords):
   183	            out = False
   184	            for b in name_keywords:
   185	                if b in n:
   186	                    out = True
   187	                    break
   188	            return out
   189	
   190	        params: List[Dict[str, Any]] = []
   191	        memo: Set[torch.nn.parameter.Parameter] = set()
   192	        for key, value in model.named_parameters(recurse=True):
   193	            if not value.requires_grad:
   194	                continue
   195	            # Avoid duplicating parameters
   196	            if value in memo:
   197	                continue
   198	            memo.add(value)
   199	            lr = cfg.SOLVER.BASE_LR
   200	            weight_decay = cfg.SOLVER.WEIGHT_DECAY
   201	
   202	            if match_name_keywords(key, cfg.SOLVER.LR_BACKBONE_NAMES):
   203	                lr = cfg.SOLVER.LR_BACKBONE
   204	            elif match_name_keywords(key, cfg.SOLVER.LR_LINEAR_PROJ_NAMES):
   205	                lr = cfg.SOLVER.BASE_LR * cfg.SOLVER.LR_LINEAR_PROJ_MULT
   206	
   207	            params += [{"params": [value], "lr": lr, "weight_decay": weight_decay}]
   208	
   209	        def maybe_add_full_model_gradient_clipping(optim):  # optim: the optimizer class
   210	            # detectron2 doesn't have full model gradient clipping now
   211	            clip_norm_val = cfg.SOLVER.CLIP_GRADIENTS.CLIP_VALUE
   212	            enable = (
   213	                cfg.SOLVER.CLIP_GRADIENTS.ENABLED
   214	                and cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == "full_model"
   215	                and clip_norm_val > 0.0
   216	            )
   217	
   218	            class FullModelGradientClippingOptimizer(optim):
   219	                def step(self, closure=None):
   220	                    all_params = itertools.chain(*[x["params"] for x in self.param_groups])
   221	                    torch.nn.utils.clip_grad_norm_(all_params, clip_norm_val)
   222	                    super().step(closure=closure)
   223	
   224	            return FullModelGradientClippingOptimizer if enable else optim
   225	
   226	        optimizer_type = cfg.SOLVER.OPTIMIZER
   227	        if optimizer_type == "SGD":
   228	            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.SGD)(
   229	                params, cfg.SOLVER.BASE_LR, momentum=cfg.SOLVER.MOMENTUM
   230	            )
   231	        elif optimizer_type == "ADAMW":
   232	            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.AdamW)(
   233	                params, cfg.SOLVER.BASE_LR
   234	            )
   235	        else:
   236	            raise NotImplementedError(f"no optimizer type {optimizer_type}")
   237	        if not cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == "full_model":
   238	            optimizer = maybe_add_gradient_clipping(cfg, optimizer)
   239	        return optimizer
   240	
   241	
   242	def setup(args):
   243	    """
   244	    Create configs and perform basic setups.
   245	    """
   246	    cfg = get_cfg()
   247	    cfg.merge_from_file(args.config_file)
   248	    cfg.merge_from_list(args.opts)
   249	    cfg.freeze()
   250	    default_setup(cfg, args)
   251	
   252	    rank = comm.get_rank()
   253	    setup_logger(cfg.OUTPUT_DIR, distributed_rank=rank, name="adet")
   254	
   255	    return cfg
   256	
   257	
   258	def main(args):
   259	    cfg = setup(args)
   260	

exec
/bin/bash -lc "nl -ba /mnt/nvme1n1/hyunbin/TAIR_eval/README.md | sed -n '1,130p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	# TAIR text-restoration evaluation suite (this machine)
     2	
     3	Scores text-restoration outputs with two text-spotting models: **TESTR** and **ABCNet v2**.
     4	Ported July 2026 from `cvlab18@100.114.159.10` (see each repo's `PORTING.md` for the
     5	migration details; this file is the operational guide for running evals here).
     6	
     7	```
     8	/mnt/dataset1/hyunbin/TAIR_eval/
     9	├── TESTR/                  https://github.com/paulcho98/TESTR      conda env: TESTR_tair
    10	├── ABCNetv2/               https://github.com/paulcho98/ABCNetv2   conda env: abcnet_tair
    11	└── gt_data/
    12	    ├── samtext/            dataset_test.zip, dataset_coco_png.json,
    13	    │                       sam_text_test_lexicon.txt, sam_text_test_pair_list.txt
    14	    ├── real_benchmark_jul/ Jul 2025 GT (zip, coco json, lexicon, pair list) — read by TESTR
    15	    └── real_benchmark_oct/ Oct 2025 GT (zip, lexicon, pair list)           — read by ABCNetv2
    16	```
    17	
    18	Checkpoints (verified md5, see PORTING.md §2): `TESTR/totaltext_testr_R_50_polygon.pth`,
    19	`ABCNetv2/model_v2_totaltext.pth`.
    20	
    21	## Running an evaluation
    22	
    23	Evaluation scores a **directory of restored images** (usually a `final_restored_img/` dir)
    24	against fixed GT. Three steps, done identically in whichever repo(s) you want scores from:
    25	
    26	1. **Register the result** at the end of `_PREDEFINED_SPLITS_TEXT` in `adet/data/builtin.py`
    27	   (see the template comment there). Key convention is `<dataset>_<model-variant>` where
    28	   `<dataset>` ∈ `samtext_lv1|samtext_lv2|samtext_lv3|real_benchmark` — the eval code
    29	   dispatches GT/lexicons by substring-matching the key, so keep the dataset prefix:
    30	
    31	   ```python
    32	   "samtext_lv3_myexperiment": (
    33	       "/path/to/results/final_restored_img",   # 1000 imgs for samtext, 847 for real_benchmark
    34	       "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
    35	       # real_benchmark entries use gt_data/real_benchmark_jul/dataset_coco_png.json
    36	   ),
    37	   ```
    38	
    39	   The restored filenames must exactly match the coco json's `file_name`s
    40	   (`sa_*_crop_*.png` / `Canon_*_crop_*.png` etc.), or the run dies at dataset load.
    41	
    42	2. **Run** from the repo root, in that repo's conda env:
    43	
    44	   ```bash
    45	   conda activate TESTR_tair       # or abcnet_tair, in ABCNetv2/
    46	   EVAL_SAVE_DETAILS=1 EVAL_DETAILS_DIR=details/<dataset>/<model> \
    47	   CUDA_VISIBLE_DEVICES=<gpu> python tools/train_net.py --eval-only \
    48	       --config-file configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml \
    49	       DATASETS.TEST "('<registered-name>',)" \
    50	       OUTPUT_DIR ./outputs/<dataset>/<model> \
    51	       TEST.USE_LEXICON False          # True for the lexicon-constrained numbers
    52	   ```
    53	
    54	   ABCNetv2 config: `configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml`.
    55	   The existing `run_*.sh` scripts are loop wrappers around exactly this call — edit their
    56	   dataset/model lists in place, as previous experiments did.
    57	
    58	3. **Read scores** from stdout (`d2.evaluation.testing: copypaste:` blocks —
    59	   DETECTION_ONLY / None-E2E / Generic-E2E precision,recall,hmean) or later from
    60	   `outputs/.../log.txt`. `TESTR/parse_rebuttal_results.py` aggregates both repos' outputs
    61	   into a CSV (its model list is hardcoded in `get_model_configs()` — extend it for new runs).
    62	
    63	## Gotchas (will bite)
    64	
    65	- **Never run two evals in the same repo concurrently.** The evaluator writes scratch files
    66	  (`det.zip`, `det_full.zip`, `temp_det_results/`) into the repo root, so parallel runs in
    67	  one repo silently corrupt or crash each other (`FileNotFoundError: det_full.zip`).
    68	  Serialize within a repo; TESTR and ABCNetv2 can run at the same time.
    69	- **Lexicon version mismatch between repos** (PORTING.md §3/§6): TESTR reads the Jul 2025
    70	  real_benchmark lexicon, ABCNetv2 the Oct 2025 one. Cross-repo lexicon numbers on
    71	  real_benchmark are not directly comparable until one version is chosen for both.
    72	- **ABCNetv2 samtext lexicon runs** load the *real_benchmark* lexicon (leftover hack at
    73	  `adet/evaluation/text_evaluation_all.py:253` — see the NOTE there) — repoint to the
    74	  samtext lexicon files first if you need true samtext lexicon numbers.
    75	- **detectron2 in both envs was copied verbatim from the old machine, not pip-installed.**
    76	  TESTR's "0.1.3" is a heavily backported hybrid; ABCNetv2's "0.6" is a post-0.6 main
    77	  snapshot (its `detectron2._C` is broken — same as on the old machine — and unused by the
    78	  eval). Stock releases do NOT work with these repos. Don't "upgrade" or reinstall them;
    79	  to rebuild `adet._C` see PORTING.md §1 (CUDA 11.1 nvcc + gcc 10 live inside each env;
    80	  build with `TORCH_CUDA_ARCH_LIST="8.6+PTX"` and `pip install -e . --no-build-isolation`).
    81	- GPUs 4–7 are typically occupied by other users; check `nvidia-smi` before picking one.
    82	
    83	## Verified
    84	
    85	2026-07-13: full end-to-end validation on fresh DiT4SR results
    86	(`/mnt/dataset1/hyunbin/DiT4SR/result_val/wacv27`, registered as `*_wacv27_stage2__FINAL-*`
    87	entries) — all 4 datasets × both repos × lexicon and non-lexicon.

exec
/bin/bash -lc "nl -ba /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py | sed -n '1,440p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	import contextlib
     2	import copy
     3	import io
     4	import itertools
     5	import json
     6	import logging
     7	import numpy as np
     8	import os
     9	import re
    10	import torch
    11	from collections import OrderedDict
    12	from fvcore.common.file_io import PathManager
    13	from pycocotools.coco import COCO
    14	
    15	from detectron2.utils import comm
    16	from detectron2.data import MetadataCatalog
    17	from detectron2.evaluation.evaluator import DatasetEvaluator
    18	
    19	import glob
    20	import shutil
    21	from shapely.geometry import Polygon, LinearRing
    22	from adet.evaluation import text_eval_script
    23	from adet.evaluation import text_eval_script_ic15
    24	import zipfile
    25	import pickle
    26	import editdistance
    27	import cv2
    28	class TextEvaluator():
    29	    """
    30	    Evaluate text proposals and recognition.
    31	    """
    32	
    33	    def __init__(self, dataset_name, cfg, distributed, output_dir=None):
    34	        self._tasks = ("polygon", "recognition")
    35	        self._distributed = distributed
    36	        self._output_dir = output_dir
    37	
    38	        self._cpu_device = torch.device("cpu")
    39	        self._logger = logging.getLogger(__name__)
    40	
    41	        self._metadata = MetadataCatalog.get(dataset_name)
    42	        if not hasattr(self._metadata, "json_file"):
    43	            raise AttributeError(
    44	                f"json_file was not found in MetaDataCatalog for '{dataset_name}'."
    45	            )
    46	
    47	        self.voc_size = cfg.MODEL.BATEXT.VOC_SIZE
    48	        self.use_customer_dictionary = cfg.MODEL.BATEXT.CUSTOM_DICT
    49	        if not self.use_customer_dictionary:
    50	            self.CTLABELS = [' ','!','"','#','$','%','&','\'','(',')','*','+',',','-','.','/','0','1','2','3','4','5','6','7','8','9',':',';','<','=','>','?','@','A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y','Z','[','\\',']','^','_','`','a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p','q','r','s','t','u','v','w','x','y','z','{','|','}','~']
    51	        else:
    52	            with open(self.use_customer_dictionary, 'rb') as fp:
    53	                self.CTLABELS = pickle.load(fp)
    54	        assert(int(self.voc_size - 1) == len(self.CTLABELS)), "voc_size is not matched dictionary size, got {} and {}.".format(int(self.voc_size - 1), len(self.CTLABELS))
    55	
    56	        json_file = PathManager.get_local_path(self._metadata.json_file)
    57	        with contextlib.redirect_stdout(io.StringIO()):
    58	            self._coco_api = COCO(json_file)    
    59	        self.dataset_name = dataset_name
    60	        # use dataset_name to decide eval_gt_path
    61	        self.lexicon_type = cfg.MODEL.BATEXT.EVAL_TYPE
    62	        
    63	        if "totaltext" in dataset_name:
    64	            self._text_eval_gt_path = "datasets/evaluation/gt_totaltext.zip"
    65	            self._word_spotting = True
    66	            self.dataset_name = "totaltext"
    67	        elif "ctw1500" in dataset_name:
    68	            self._text_eval_gt_path = "datasets/evaluation/gt_ctw1500.zip"
    69	            self._word_spotting = False
    70	            self.dataset_name = "ctw1500"
    71	        elif "icdar2015" in dataset_name:
    72	            self._text_eval_gt_path = "datasets/evaluation/gt_icdar2015.zip"
    73	            self._word_spotting = False
    74	            self.dataset_name = "icdar2015"
    75	        elif "custom" in dataset_name:
    76	            self._text_eval_gt_path = "datasets/evaluation/gt_custom.zip"
    77	            self._word_spotting = False
    78	        elif "sam_text_test" in dataset_name:
    79	            self._text_eval_gt_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip"
    80	            self._word_spotting = False
    81	        elif "real_benchmark" in dataset_name:
    82	            self._text_eval_gt_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_oct/dataset_test.zip"
    83	            self._word_spotting = False
    84	        elif "samtext" in dataset_name:
    85	            self._text_eval_gt_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip"
    86	            self._word_spotting = False
    87	
    88	        self._text_eval_confidence = cfg.MODEL.FCOS.INFERENCE_TH_TEST
    89	    def reset(self):
    90	        self._predictions = []
    91	
    92	    def process(self, inputs, outputs):
    93	        for input, output in zip(inputs, outputs):
    94	            prediction = {"image_id": input["image_id"]}
    95	            instances = output["instances"].to(self._cpu_device)
    96	            prediction["instances"] = self.instances_to_coco_json(instances, input)
    97	            self._predictions.append(prediction)
    98	
    99	    def to_eval_format(self, file_path, temp_dir="temp_det_results", cf_th=0.5):
   100	        def fis_ascii(s):
   101	            a = (ord(c) < 128 for c in s)
   102	            return all(a)
   103	
   104	        def de_ascii(s):
   105	            a = [c for c in s if ord(c) < 128]
   106	            outa = ''
   107	            for i in a:
   108	                outa +=i
   109	            return outa
   110	
   111	        with open(file_path, 'r') as f:
   112	            data = json.load(f)
   113	            with open('temp_all_det_cors.txt', 'w') as f2:
   114	                for ix in range(len(data)):
   115	                    if data[ix]['score'] > 0.1:
   116	                        outstr = '{}: '.format(data[ix]['image_id'])
   117	                        xmin = 1000000
   118	                        ymin = 1000000
   119	                        xmax = 0 
   120	                        ymax = 0
   121	                        for i in range(len(data[ix]['polys'])):
   122	                            outstr = outstr + str(int(data[ix]['polys'][i][0])) +','+str(int(data[ix]['polys'][i][1])) +','
   123	                        # ass = de_ascii(data[ix]['rec'])
   124	                        ass = str(data[ix]['rec'])
   125	                        if len(ass)>=0: # 
   126	                            outstr = outstr + str(round(data[ix]['score'], 3)) +',####'+ass+'\n'	
   127	                            f2.writelines(outstr)
   128	                f2.close()
   129	        dirn = temp_dir
   130	        lsc = [cf_th] 
   131	        fres = open('temp_all_det_cors.txt', 'r').readlines()
   132	        for isc in lsc:	
   133	            if not os.path.isdir(dirn):
   134	                os.mkdir(dirn)
   135	            for line in fres:
   136	                line = line.strip()
   137	                s = line.split(': ')
   138	                # filename = '{:07d}.txt'.format(int(s[0]))
   139	                image_id_str = s[0] # This is your basename string
   140	                filename = f'{image_id_str}.txt' # Use the basename directly
   141	                outName = os.path.join(dirn, filename)
   142	                with open(outName, 'a') as fout:
   143	                    ptr = s[1].strip().split(',####')
   144	                    score = ptr[0].split(',')[-1]
   145	                    if float(score) < isc:
   146	                        continue
   147	                    if "icdar2015" in self.dataset_name and float(score) < 0.45:
   148	                        continue
   149	                    cors = ','.join(e for e in ptr[0].split(',')[:-1])
   150	                    fout.writelines(cors+',####'+str(ptr[1])+'\n')
   151	        os.remove("temp_all_det_cors.txt")
   152	
   153	    def sort_detection(self, temp_dir):
   154	        origin_file = temp_dir
   155	        output_file = "final_"+temp_dir
   156	        output_file_full = "full_final_"+temp_dir
   157	        if not os.path.isdir(output_file_full):
   158	            os.mkdir(output_file_full)
   159	        if not os.path.isdir(output_file):
   160	            os.mkdir(output_file)
   161	        files = glob.glob(origin_file+'*.txt')
   162	        files.sort()
   163	        pairs = {}
   164	        lexicon = []
   165	        if "totaltext" in self.dataset_name:
   166	            if not self.lexicon_type == None:
   167	                lexicon_path = 'datasets/totaltext/weak_voc_new.txt'
   168	                lexicon_fid=open(lexicon_path, 'r')
   169	                pair_list = open('datasets/totaltext/weak_voc_pair_list.txt', 'r')
   170	                pairs = dict()
   171	                for line in pair_list.readlines():
   172	                    line=line.strip()
   173	                    word = line.split(' ')[0].upper()
   174	                    word_gt = line[len(word)+1:]
   175	                    pairs[word] = word_gt
   176	                lexicon_fid=open(lexicon_path, 'r')
   177	                lexicon=[]
   178	                for line in lexicon_fid.readlines():
   179	                    line=line.strip()
   180	                    lexicon.append(line)
   181	        elif "ctw1500" in self.dataset_name:
   182	            if not self.lexicon_type == None:
   183	                lexicon_path = 'datasets/CTW1500/weak_voc_new.txt'
   184	                lexicon_fid=open(lexicon_path, 'r')
   185	                pair_list = open('datasets/CTW1500/weak_voc_pair_list.txt', 'r')
   186	                pairs = dict()
   187	                lexicon_fid=open(lexicon_path, 'r')
   188	                lexicon=[]
   189	                for line in lexicon_fid.readlines():
   190	                    line=line.strip()
   191	                    lexicon.append(line)
   192	                    pairs[line.upper()] = line
   193	        elif "icdar2015" in self.dataset_name:
   194	            if self.lexicon_type==1: 
   195	                # generic lexicon
   196	                lexicon_path = 'datasets/icdar2015/GenericVocabulary_new.txt'
   197	                lexicon_fid=open(lexicon_path, 'r')
   198	                pair_list = open('datasets/icdar2015/GenericVocabulary_pair_list.txt', 'r')
   199	                pairs = dict()
   200	                for line in pair_list.readlines():
   201	                    line=line.strip()
   202	                    word = line.split(' ')[0].upper()
   203	                    word_gt = line[len(word)+1:]
   204	                    pairs[word] = word_gt
   205	                lexicon_fid=open(lexicon_path, 'r')
   206	                lexicon=[]
   207	                for line in lexicon_fid.readlines():
   208	                    line=line.strip()
   209	                    lexicon.append(line)
   210	            if self.lexicon_type==2:
   211	                # weak lexicon
   212	                lexicon_path = 'datasets/icdar2015/ch4_test_vocabulary_new.txt'
   213	                lexicon_fid=open(lexicon_path, 'r')
   214	                pair_list = open('datasets/icdar2015/ch4_test_vocabulary_pair_list.txt', 'r')
   215	                pairs = dict()
   216	                for line in pair_list.readlines():
   217	                    line=line.strip()
   218	                    word = line.split(' ')[0].upper()
   219	                    word_gt = line[len(word)+1:]
   220	                    pairs[word] = word_gt
   221	                lexicon_fid=open(lexicon_path, 'r')
   222	                lexicon=[]
   223	                for line in lexicon_fid.readlines():
   224	                    line=line.strip()
   225	                    lexicon.append(line)
   226	
   227	        # elif ("sam_text_test" in self.dataset_name or \
   228	        #       "samtext" in self.dataset_name or \
   229	        #       "real_benchmark" in self.dataset_name) and \
   230	        #      self.lexicon_type == 1: # Assuming EVAL_TYPE=1 means "Full Lexicon" for these
   231	        #     self._logger.info(f"Loading FULL lexicon for {self.dataset_name} (EVAL_TYPE: {self.lexicon_type})")
   232	        #     lexicon_path = "/media/dataset1/text_restoration/100K/images/test/sam_text_test_lexicon.txt"
   233	        #     pair_list= open("/media/dataset1/text_restoration/100K/images/test/sam_text_test_pair_list.txt", 'r')
   234	        #     pairs = dict()
   235	        #     for line in pair_list.readlines():
   236	        #         line = line.strip()
   237	        #             # might contain space in key word
   238	        #         split = line.split(' ')
   239	        #         half = len(split) // 2
   240	        #         word = ' '.join(split[:half]).upper()
   241	        #         word_gt = line[len(word)+1:]
   242	        #         pairs[word] = word_gt
   243	        #     with open(lexicon_path) as fp:
   244	        #         lexicon = []
   245	        #         for line in fp.readlines():
   246	        #             lexicon.append(line.strip())
   247	        #     pair_list.close()
   248	        elif ("sam_text_test" in self.dataset_name or \
   249	              "samtext" in self.dataset_name) and self.lexicon_type == 1:
   250	            #   "real_benchmark" in self.dataset_name) and \
   251	             
   252	            self._logger.info(f"Loading FULL lexicon for {self.dataset_name} (EVAL_TYPE: {self.lexicon_type})")
   253	            # FIXED 2026-07-15 (agentic_v2 5.1 gate follow-up): this branch used to load the
   254	            # real_benchmark (Oct) lexicon for samtext datasets (leftover hack, PORTING.md §6),
   255	            # producing junk Generic-E2E (~0.04) on samtext. Now points at the samtext lexicon.
   256	            lexicon_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/sam_text_test_lexicon.txt"
   257	            pair_list_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/sam_text_test_pair_list.txt"
   258	            
   259	            if os.path.exists(lexicon_path) and os.path.exists(pair_list_path):
   260	                # `pairs` and `lexicon` are already defined in the outer scope.
   261	                # We are now populating them.
   262	                with open(pair_list_path) as fp_pair:
   263	                    for line in fp_pair.readlines():
   264	                        line = line.strip()
   265	                        split = line.split(' ', 1) # Split only on first space for robustness
   266	                        if len(split) > 1:
   267	                            word_key = split[0].upper()
   268	                            word_gt = split[1]
   269	                            pairs[word_key] = word_gt
   270	                        elif len(split) == 1 and split[0]: # Handle lines with only one word
   271	                            word_key = split[0].upper()
   272	                            pairs[word_key] = split[0] 
   273	                with open(lexicon_path) as fp_lex:
   274	                    for line in fp_lex.readlines():
   275	                        lexicon.append(line.strip())
   276	                if lexicon: # Check if lexicon was actually populated
   277	                    lexicon_loaded_for_this_eval_type = True
   278	                    self._logger.info(f"Loaded {len(lexicon)} words and {len(pairs)} pairs for SAM/RealBenchmark.")
   279	                else:
   280	                    self._logger.warning(f"SAM lexicon file at {lexicon_path} was empty.")
   281	            else:
   282	                self._logger.warning(f"Full lexicon/pair file not found for {self.dataset_name} at {lexicon_path} or {pair_list_path}")
   283	        elif ("real_benchmark" in self.dataset_name) and \
   284	             self.lexicon_type == 1:
   285	            self._logger.info(f"Loading FULL lexicon for {self.dataset_name} (EVAL_TYPE: {self.lexicon_type})")
   286	            # FIXED 2026-07-15 (agentic_v2 5.1 gate follow-up): these paths pointed at the dead
   287	            # old machine (/home/cvlab08/...), so the lexicon silently stayed EMPTY and
   288	            # Generic-E2E == None-E2E on every real_benchmark eval run on this machine
   289	            # (find_match_word returns rec_str unchanged when lexicon is empty).
   290	            lexicon_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_oct/real_benchmark_lexicon.txt"
   291	            pair_list_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_oct/real_benchmark_pair_list.txt"
   292	            
   293	            if os.path.exists(lexicon_path) and os.path.exists(pair_list_path):
   294	                # `pairs` and `lexicon` are already defined in the outer scope.
   295	                # We are now populating them.
   296	                with open(pair_list_path) as fp_pair:
   297	                    for line in fp_pair.readlines():
   298	                        line = line.strip()
   299	                        split = line.split(' ', 1) # Split only on first space for robustness
   300	                        if len(split) > 1:
   301	                            word_key = split[0].upper()
   302	                            word_gt = split[1]
   303	                            pairs[word_key] = word_gt
   304	                        elif len(split) == 1 and split[0]: # Handle lines with only one word
   305	                            word_key = split[0].upper()
   306	                            pairs[word_key] = split[0] 
   307	                with open(lexicon_path) as fp_lex:
   308	                    for line in fp_lex.readlines():
   309	                        lexicon.append(line.strip())
   310	                if lexicon: # Check if lexicon was actually populated
   311	                    lexicon_loaded_for_this_eval_type = True
   312	                    self._logger.info(f"Loaded {len(lexicon)} words and {len(pairs)} pairs for SAM/RealBenchmark.")
   313	                else:
   314	                    self._logger.warning(f"RealBenchmark lexicon file at {lexicon_path} was empty.")
   315	            else:
   316	                self._logger.warning(f"Full lexicon/pair file not found for {self.dataset_name} at {lexicon_path} or {pair_list_path}")
   317	
   318	        def find_match_word(rec_str, pairs, lexicon=None):
   319	            if not lexicon: # If lexicon list is empty
   320	                return rec_str, 0 # Return original string, 0 distance (treat as perfect match for "lexicon" purpose)
   321	            rec_str = rec_str.upper()
   322	            dist_min = 100
   323	            dist_min_pre = 100
   324	            match_word = ''
   325	            match_dist = 100
   326	            for word in lexicon:
   327	                word = word.upper()
   328	                ed = editdistance.eval(rec_str, word)
   329	                length_dist = abs(len(word) - len(rec_str))
   330	                dist = ed
   331	                if dist<dist_min:
   332	                    dist_min = dist
   333	                    match_word = pairs[word]
   334	                    match_dist = dist
   335	            return match_word, match_dist
   336	        for i in files:
   337	            if "icdar2015" in self.dataset_name:
   338	                out = output_file + 'res_img_' + str(int(i.split('/')[-1].split('.')[0])) + '.txt'
   339	                out_full = output_file_full + 'res_img_' + str(int(i.split('/')[-1].split('.')[0])) + '.txt'
   340	                if self.lexicon_type==3:
   341	                    lexicon_path = 'datasets/icdar2015/new_strong_lexicon/new_voc_img_' + str(int(i.split('/')[-1].split('.')[0])) + '.txt'
   342	                    lexicon_fid=open(lexicon_path, 'r')
   343	                    pair_list = open('datasets/icdar2015/new_strong_lexicon/pair_voc_img_' + str(int(i.split('/')[-1].split('.')[0])) + '.txt')
   344	                    pairs = dict()
   345	                    for line in pair_list.readlines():
   346	                        line=line.strip()
   347	                        word = line.split(' ')[0].upper()
   348	                        word_gt = line[len(word)+1:]
   349	                        pairs[word] = word_gt
   350	                    lexicon_fid=open(lexicon_path, 'r')
   351	                    lexicon=[]
   352	                    for line in lexicon_fid.readlines():
   353	                        line=line.strip()
   354	                        lexicon.append(line)
   355	            else:
   356	                out = i.replace(origin_file, output_file)
   357	                out_full = i.replace(origin_file, output_file_full)
   358	            fin = open(i, 'r').readlines()
   359	            fout = open(out, 'w')
   360	            fout_full = open(out_full, 'w')
   361	            for iline, line in enumerate(fin):
   362	                ptr = line.strip().split(',####')
   363	                rec  = ptr[1]
   364	                cors = ptr[0].split(',')
   365	                assert(len(cors) %2 == 0), 'cors invalid.'
   366	                pts = [(int(cors[j]), int(cors[j+1])) for j in range(0,len(cors),2)]
   367	                try:
   368	                    pgt = Polygon(pts)
   369	                except Exception as e:
   370	                    print(e)
   371	                    print('An invalid detection in {} line {} is removed ... '.format(i, iline))
   372	                    continue
   373	                
   374	                if not pgt.is_valid:
   375	                    print('An invalid detection in {} line {} is removed ... '.format(i, iline))
   376	                    continue
   377	                    
   378	                pRing = LinearRing(pts)
   379	                if not "icdar2015" in self.dataset_name:
   380	                    if pRing.is_ccw:
   381	                        pts.reverse()
   382	                outstr = ''
   383	                for ipt in pts[:-1]:
   384	                    outstr += (str(int(ipt[0]))+','+ str(int(ipt[1]))+',')
   385	                outstr += (str(int(pts[-1][0]))+','+ str(int(pts[-1][1])))
   386	                pts = outstr
   387	                if "icdar2015" in self.dataset_name:
   388	                    outstr = outstr + ',' + rec
   389	                else:
   390	                    outstr = outstr + ',####' + rec
   391	                fout.writelines(outstr+'\n')
   392	                if self.lexicon_type is None:
   393	                    rec_full = rec
   394	                    if "icdar2015" in self.dataset_name:
   395	                         fout_full.writelines(pts + ',' + rec_full + '\n')
   396	                    else:
   397	                         fout_full.writelines(pts + ',####' + rec_full + '\n')
   398	                else:
   399	                    match_word, match_dist = find_match_word(rec,pairs,lexicon)
   400	                    # self._logger.info(f"Rec: '{rec}'  Match word: '{match_word}', Match dist: {match_dist}")
   401	                    # if match_dist<1.5:
   402	                    rec_full = match_word
   403	                    if "icdar2015" in self.dataset_name:
   404	                        pts = pts + ',' + rec_full
   405	                    else:
   406	                        pts = pts + ',####' + rec_full
   407	                    fout_full.writelines(pts+'\n')
   408	            fout.close()
   409	            fout_full.close()
   410	        def zipdir(path, ziph):
   411	            # ziph is zipfile handle
   412	            for root, dirs, files in os.walk(path):
   413	                for file in files:
   414	                    ziph.write(os.path.join(root, file))
   415	        if "icdar2015" in self.dataset_name:
   416	            os.system('zip -r -q -j '+'det.zip'+' '+output_file+'/*')
   417	            os.system('zip -r -q -j '+'det_full.zip'+' '+output_file_full+'/*')
   418	            shutil.rmtree(origin_file)
   419	            shutil.rmtree(output_file)
   420	            shutil.rmtree(output_file_full)
   421	            return "det.zip", "det_full.zip"
   422	        else:
   423	            os.chdir(output_file)
   424	            zipf = zipfile.ZipFile('../det.zip', 'w', zipfile.ZIP_DEFLATED)
   425	            zipdir('./', zipf)
   426	            zipf.close()
   427	            os.chdir("../")
   428	
   429	            os.chdir(output_file_full)
   430	            zipf_full = zipfile.ZipFile('../det_full.zip', 'w', zipfile.ZIP_DEFLATED)
   431	            zipdir('./', zipf_full)
   432	            zipf_full.close()
   433	            os.chdir("../")
   434	            # clean temp files
   435	
   436	            shutil.rmtree(origin_file)
   437	            shutil.rmtree(output_file)
   438	            shutil.rmtree(output_file_full)
   439	            return "det.zip", "det_full.zip"
   440	    

exec
/bin/bash -lc "nl -ba /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_evaluation.py | sed -n '1,360p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	import contextlib
     2	import copy
     3	import io
     4	import itertools
     5	import json
     6	import logging
     7	import numpy as np
     8	import os
     9	import re
    10	import torch
    11	from collections import OrderedDict
    12	from fvcore.common.file_io import PathManager
    13	from pycocotools.coco import COCO
    14	
    15	from detectron2.utils import comm
    16	from detectron2.data import MetadataCatalog
    17	from detectron2.evaluation.evaluator import DatasetEvaluator
    18	
    19	import glob
    20	import shutil
    21	from shapely.geometry import Polygon, LinearRing
    22	from adet.evaluation import text_eval_script
    23	import zipfile
    24	import pickle
    25	
    26	from adet.evaluation.lexicon_procesor import LexiconMatcher
    27	
    28	NULL_CHAR = u'口'
    29	
    30	class TextEvaluator(DatasetEvaluator):
    31	    """
    32	    Evaluate text proposals and recognition.
    33	    """
    34	
    35	    def __init__(self, dataset_name, cfg, distributed, output_dir=None):
    36	        self._tasks = ("polygon", "recognition")
    37	        self._distributed = distributed
    38	        self._output_dir = output_dir
    39	
    40	        self._cpu_device = torch.device("cpu")
    41	        self._logger = logging.getLogger(__name__)
    42	
    43	        self._metadata = MetadataCatalog.get(dataset_name)
    44	        if not hasattr(self._metadata, "json_file"):
    45	            raise AttributeError(
    46	                f"json_file was not found in MetaDataCatalog for '{dataset_name}'."
    47	            )
    48	        
    49	        self.voc_size = cfg.MODEL.BATEXT.VOC_SIZE
    50	        self.use_customer_dictionary = cfg.MODEL.BATEXT.CUSTOM_DICT
    51	        self.use_polygon = cfg.MODEL.TRANSFORMER.USE_POLYGON
    52	        if not self.use_customer_dictionary:
    53	            self.CTLABELS = [' ','!','"','#','$','%','&','\'','(',')','*','+',',','-','.','/','0','1','2','3','4','5','6','7','8','9',':',';','<','=','>','?','@','A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y','Z','[','\\',']','^','_','`','a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p','q','r','s','t','u','v','w','x','y','z','{','|','}','~']
    54	        else:
    55	            with open(self.use_customer_dictionary, 'rb') as fp:
    56	                self.CTLABELS = pickle.load(fp)
    57	        self._lexicon_matcher = LexiconMatcher(dataset_name, cfg.TEST.LEXICON_TYPE, cfg.TEST.USE_LEXICON, 
    58	                                               self.CTLABELS + [NULL_CHAR],
    59	                                               weighted_ed=cfg.TEST.WEIGHTED_EDIT_DIST)
    60	        assert(int(self.voc_size - 1) == len(self.CTLABELS)), "voc_size is not matched dictionary size, got {} and {}.".format(int(self.voc_size - 1), len(self.CTLABELS))
    61	
    62	        json_file = PathManager.get_local_path(self._metadata.json_file)
    63	        with contextlib.redirect_stdout(io.StringIO()):
    64	            self._coco_api = COCO(json_file)
    65	
    66	        # use dataset_name to decide eval_gt_path
    67	        if "totaltext" in dataset_name:
    68	            self._text_eval_gt_path = "datasets/evaluation/gt_totaltext.zip"
    69	            self._word_spotting = True
    70	        elif "ctw1500" in dataset_name:
    71	            self._text_eval_gt_path = "datasets/evaluation/gt_ctw1500.zip"
    72	            self._word_spotting = False
    73	        elif "icdar2015" in dataset_name:
    74	            self._text_eval_gt_path = "datasets/evaluation/gt_icdar2015.zip"
    75	            self._word_spotting = False
    76	        elif "sam_text_test" in dataset_name:
    77	            self._text_eval_gt_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip"
    78	            self._word_spotting = False
    79	        elif "real_benchmark" in dataset_name:
    80	            self._text_eval_gt_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_test.zip"
    81	            self._word_spotting = False
    82	        elif "samtext" in dataset_name:
    83	            self._text_eval_gt_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip"
    84	            self._word_spotting = False
    85	        else:
    86	            self._text_eval_gt_path = ""
    87	        self._text_eval_confidence = cfg.MODEL.FCOS.INFERENCE_TH_TEST
    88	
    89	    def reset(self):
    90	        self._predictions = []
    91	
    92	    def process(self, inputs, outputs):
    93	        for input, output in zip(inputs, outputs):
    94	            prediction = {"image_id": input["image_id"]} # 'sa_827563_crop_0'
    95	            instances = output["instances"].to(self._cpu_device)
    96	            prediction["instances"] = self.instances_to_coco_json(instances, input["image_id"])
    97	            self._predictions.append(prediction)
    98	
    99	    def to_eval_format(self, file_path, temp_dir="temp_det_results", cf_th=0.5):
   100	        def fis_ascii(s):
   101	            a = (ord(c) < 128 for c in s)
   102	            return all(a)
   103	
   104	        def de_ascii(s):
   105	            a = [c for c in s if ord(c) < 128]
   106	            outa = ''
   107	            for i in a:
   108	                outa +=i
   109	            return outa
   110	
   111	        with open(file_path, 'r') as f:
   112	            data = json.load(f)
   113	            with open('temp_all_det_cors.txt', 'w') as f2:
   114	                for ix in range(len(data)):
   115	                    if data[ix]['score'] > 0.1:
   116	                        outstr = '{}: '.format(data[ix]['image_id'])
   117	                        xmin = 1000000
   118	                        ymin = 1000000
   119	                        xmax = 0 
   120	                        ymax = 0
   121	                        for i in range(len(data[ix]['polys'])):
   122	                            outstr = outstr + str(int(data[ix]['polys'][i][0])) +','+str(int(data[ix]['polys'][i][1])) +','
   123	                        ass = de_ascii(data[ix]['rec'])
   124	                        if len(ass)>=0: # 
   125	                            outstr = outstr + str(round(data[ix]['score'], 3)) +',####'+ass+'\n'	
   126	                            f2.writelines(outstr)
   127	                f2.close()
   128	        dirn = temp_dir
   129	        lsc = [cf_th] 
   130	        fres = open('temp_all_det_cors.txt', 'r').readlines()
   131	        for isc in lsc:	
   132	            if not os.path.isdir(dirn):
   133	                os.mkdir(dirn)
   134	
   135	            for line in fres:
   136	                line = line.strip()
   137	                s = line.split(': ')
   138	                # filename = '{:07d}.txt'.format(int(s[0]))
   139	                image_id_str = s[0] # This is your basename string
   140	                filename = f'{image_id_str}.txt' # Use the basename directly
   141	                outName = os.path.join(dirn, filename)
   142	                with open(outName, 'a') as fout:
   143	                    ptr = s[1].strip().split(',####')
   144	                    score = ptr[0].split(',')[-1]
   145	                    if float(score) < isc:
   146	                        continue
   147	                    cors = ','.join(e for e in ptr[0].split(',')[:-1])
   148	                    fout.writelines(cors+',####'+ptr[1]+'\n')
   149	        os.remove("temp_all_det_cors.txt")
   150	
   151	    def sort_detection(self, temp_dir):
   152	        origin_file = temp_dir
   153	        output_file = "final_"+temp_dir
   154	
   155	        if not os.path.isdir(output_file):
   156	            os.mkdir(output_file)
   157	
   158	        files = glob.glob(origin_file+'*.txt')
   159	        files.sort()
   160	
   161	        for i in files:
   162	            out = i.replace(origin_file, output_file)
   163	            fin = open(i, 'r').readlines()
   164	            fout = open(out, 'w')
   165	            for iline, line in enumerate(fin):
   166	                ptr = line.strip().split(',####')
   167	                rec  = ptr[1]
   168	                cors = ptr[0].split(',')
   169	                assert(len(cors) %2 == 0), 'cors invalid.'
   170	                pts = [(int(cors[j]), int(cors[j+1])) for j in range(0,len(cors),2)]
   171	                try:
   172	                    pgt = Polygon(pts)
   173	                except Exception as e:
   174	                    print(e)
   175	                    print('An invalid detection in {} line {} is removed ... '.format(i, iline))
   176	                    continue
   177	                
   178	                if not pgt.is_valid:
   179	                    print('An invalid detection in {} line {} is removed ... '.format(i, iline))
   180	                    continue
   181	                    
   182	                pRing = LinearRing(pts)
   183	                if pRing.is_ccw:
   184	                    pts.reverse()
   185	                outstr = ''
   186	                for ipt in pts[:-1]:
   187	                    outstr += (str(int(ipt[0]))+','+ str(int(ipt[1]))+',')
   188	                outstr += (str(int(pts[-1][0]))+','+ str(int(pts[-1][1])))
   189	                outstr = outstr+',####' + rec
   190	                fout.writelines(outstr+'\n')
   191	            fout.close()
   192	        os.chdir(output_file)
   193	
   194	        def zipdir(path, ziph):
   195	            # ziph is zipfile handle
   196	            for root, dirs, files in os.walk(path):
   197	                for file in files:
   198	                    ziph.write(os.path.join(root, file))
   199	
   200	        zipf = zipfile.ZipFile('../det.zip', 'w', zipfile.ZIP_DEFLATED)
   201	        zipdir('./', zipf)
   202	        zipf.close()
   203	        os.chdir("../")
   204	        # clean temp files
   205	        shutil.rmtree(origin_file)
   206	        shutil.rmtree(output_file)
   207	        return "det.zip"
   208	    
   209	    def evaluate_with_official_code(self, result_path, gt_path):
   210	        return text_eval_script.text_eval_main(det_file=result_path, gt_file=gt_path, is_word_spotting=self._word_spotting)
   211	
   212	    def evaluate(self):
   213	        if self._distributed:
   214	            comm.synchronize()
   215	            predictions = comm.gather(self._predictions, dst=0)
   216	            predictions = list(itertools.chain(*predictions))
   217	
   218	            if not comm.is_main_process():
   219	                return {}
   220	        else:
   221	            predictions = self._predictions
   222	
   223	        if len(predictions) == 0:
   224	            self._logger.warning("[COCOEvaluator] Did not receive valid predictions.")
   225	            return {}
   226	
   227	        coco_results = list(itertools.chain(*[x["instances"] for x in predictions]))
   228	        PathManager.mkdirs(self._output_dir)
   229	
   230	        file_path = os.path.join(self._output_dir, "text_results.json")
   231	        self._logger.info("Saving results to {}".format(file_path))
   232	        with PathManager.open(file_path, "w") as f:
   233	            f.write(json.dumps(coco_results))
   234	            f.flush()
   235	
   236	        self._results = OrderedDict()
   237	        
   238	        if not self._text_eval_gt_path:
   239	            return copy.deepcopy(self._results)
   240	        # eval text
   241	        temp_dir = "temp_det_results/"
   242	        self.to_eval_format(file_path, temp_dir, self._text_eval_confidence)
   243	        result_path = self.sort_detection(temp_dir)
   244	        text_result = self.evaluate_with_official_code(result_path, self._text_eval_gt_path)
   245	        os.remove(result_path)
   246	        self._logger.info("Overall Average NED (instance-level): {:.4f}".format(text_result['overall_avg_ned']))
   247	        self._logger.info("Overall Average NED (per-image-level): {:.4f}".format(text_result['overall_per_image_avg_ned']))
   248	
   249	        # parse
   250	        template = "(\S+): (\S+): (\S+), (\S+): (\S+), (\S+): (\S+)"
   251	        for task in ("e2e_method", "det_only_method"):
   252	            result = text_result[task]
   253	            groups = re.match(template, result).groups()
   254	            self._results[groups[0]] = {groups[i*2+1]: float(groups[(i+1)*2]) for i in range(3)}
   255	
   256	        return copy.deepcopy(self._results)
   257	
   258	
   259	    def instances_to_coco_json(self, instances, img_id):
   260	        num_instances = len(instances)
   261	        if num_instances == 0:
   262	            return []
   263	        
   264	        scores = instances.scores.tolist() # [0.6173678636550903]
   265	        if self.use_polygon:
   266	            pnts = instances.polygons.numpy() # shape: (1,32)
   267	        else:
   268	            pnts = instances.beziers.numpy() 
   269	        recs = instances.recs.numpy() # shape: (1,25)
   270	        rec_scores = instances.rec_scores.numpy() # (1,25,97)
   271	    
   272	        results = []
   273	        for pnt, rec, score, rec_score in zip(pnts, recs, scores, rec_scores):
   274	            # convert beziers to polygons
   275	            poly = self.pnt_to_polygon(pnt) # [(x,y) *16]
   276	            s = self.decode(rec)
   277	            word = self._lexicon_matcher.find_match_word(s, img_id=str(img_id), scores=rec_score)
   278	            if word is None:
   279	                continue
   280	            result = {
   281	                "image_id": img_id,
   282	                "category_id": 1,
   283	                "polys": poly,
   284	                "rec": word,
   285	                "score": score,
   286	            }
   287	            results.append(result)
   288	        return results
   289	
   290	
   291	    def pnt_to_polygon(self, ctrl_pnt):
   292	        if self.use_polygon:
   293	            return ctrl_pnt.reshape(-1, 2).tolist()
   294	        else:
   295	            u = np.linspace(0, 1, 20)
   296	            ctrl_pnt = ctrl_pnt.reshape(2, 4, 2).transpose(0, 2, 1).reshape(4, 4)
   297	            points = np.outer((1 - u) ** 3, ctrl_pnt[:, 0]) \
   298	                + np.outer(3 * u * ((1 - u) ** 2), ctrl_pnt[:, 1]) \
   299	                + np.outer(3 * (u ** 2) * (1 - u), ctrl_pnt[:, 2]) \
   300	                + np.outer(u ** 3, ctrl_pnt[:, 3])
   301	            
   302	            # convert points to polygon
   303	            points = np.concatenate((points[:, :2], points[:, 2:]), axis=0)
   304	            return points.tolist()
   305	
   306	    def ctc_decode(self, rec):
   307	        # ctc decoding
   308	        last_char = False
   309	        s = ''
   310	        for c in rec:
   311	            c = int(c)
   312	            if c < self.voc_size - 1:
   313	                if last_char != c:
   314	                    if self.voc_size == 96:
   315	                        s += self.CTLABELS[c]
   316	                        last_char = c
   317	                    else:
   318	                        s += str(chr(self.CTLABELS[c]))
   319	                        last_char = c
   320	            elif c == self.voc_size -1:
   321	                s += u'口'
   322	            else:
   323	                last_char = False
   324	        return s
   325	    
   326	    
   327	    def decode(self, rec):
   328	        s = ''
   329	        for c in rec:
   330	            c = int(c)
   331	            if c < self.voc_size - 1:
   332	                if self.voc_size == 96:
   333	                    s += self.CTLABELS[c]
   334	                else:
   335	                    s += str(chr(self.CTLABELS[c]))
   336	            elif c == self.voc_size -1:
   337	                s += NULL_CHAR
   338	    
   339	        return s
   340	            

exec
/bin/bash -lc 'for f in /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml; do echo FILE:$f; nl -ba "$f"; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
FILE:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml
     1	_BASE_: "Base-SAM_text_test-Polygon.yaml" # Inherits your custom dataset's base settings
     2	
     3	MODEL:
     4	  # Using general polygon-pretrained weights.
     5	  # Ensure this path is correct and the weights are compatible (e.g., trained with polygon annotations).
     6	  WEIGHTS: "totaltext_testr_R_50_polygon.pth"
     7	  # If you have your own model trained on your custom dataset, point to its .pth file instead,
     8	  # especially for evaluation after fine-tuning.
     9	  # WEIGHTS: "output/TESTR/MyCustom100K/TESTR_R_50_Polygon_Finetuned/model_final.pth" # Example if fine-tuned
    10	
    11	  RESNETS:
    12	    DEPTH: 50
    13	  TRANSFORMER:
    14	    NUM_FEATURE_LEVELS: 4 # Default, usually good
    15	    INFERENCE_TH_TEST: 0.4 # Confidence threshold for predictions, tune as needed
    16	                           # Default in Base-TESTR.yaml is 0.45, often lowered for specific datasets
    17	    ENC_LAYERS: 6
    18	    DEC_LAYERS: 6
    19	    DIM_FEEDFORWARD: 1024
    20	    HIDDEN_DIM: 256
    21	    DROPOUT: 0.1
    22	    NHEADS: 8
    23	    NUM_QUERIES: 100
    24	    ENC_N_POINTS: 4
    25	    DEC_N_POINTS: 4
    26	
    27	# SOLVER settings are primarily for training. For --eval-only, they are less critical
    28	# but are included for completeness if you decide to fine-tune later.
    29	SOLVER:
    30	  IMS_PER_BATCH: 8
    31	  BASE_LR: 1e-5
    32	  LR_BACKBONE: 1e-6
    33	  WARMUP_ITERS: 0
    34	  STEPS: (200000,)
    35	  MAX_ITER: 20000
    36	  CHECKPOINT_PERIOD: 1000
    37	  # CLIP_GRADIENTS settings are inherited from Base-TESTR.yaml
    38	
    39	TEST:
    40	  EVAL_PERIOD: 1000 # How often to evaluate during training
    41	  USE_LEXICON: True
    42	
    43	OUTPUT_DIR: "output/TESTR/SAM_text_test/TESTR_R_50_Polygon" # Output directory for this specific evaluation run
FILE:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml
     1	_BASE_: "Base-SAM_text_test.yaml" # Inherits your SAM_text_test specific base settings
     2	
     3	MODEL:
     4	  # Path to the general ABCNetV2 R50 pretrained model.
     5	  # This model is from 'configs/BAText/Pretrain/v2_attn_R_50.yaml'
     6	  # Ensure this file "model_v2_pretrain.pth" is accessible, e.g., in the root project directory or a 'weights/' folder.
     7	  WEIGHTS: "model_v2_totaltext.pth"
     8	    
     9	
    10	  # These settings should match the architecture of model_v2_pretrain.pth
    11	  # which are typically defined in configs/BAText/Pretrain/v2_attn_R_50.yaml
    12	  # and its base configs/BAText/Pretrain/Base-Pretrain.yaml -> configs/BAText/Base-BAText.yaml
    13	  # We are inheriting most of these via _BASE_, but explicitly listing key architectural ones for clarity
    14	  # or if they differ from the ultimate base.
    15	
    16	  BACKBONE:
    17	    NAME: "build_fcos_resnet_bifpn_backbone" # From v2_attn_R_50.yaml
    18	  BiFPN: # From v2_attn_R_50.yaml
    19	    IN_FEATURES: ["res2", "res3", "res4", "res5"]
    20	    OUT_CHANNELS: 256
    21	    NUM_REPEATS: 2
    22	    NORM: "SyncBN"
    23	  RESNETS: # From v2_attn_R_50.yaml (via Base-BAText.yaml)
    24	    DEPTH: 50
    25	    OUT_FEATURES: ["res2", "res3", "res4", "res5"] # From Base-BAText.yaml
    26	  FPN: # From Base-BAText.yaml
    27	    IN_FEATURES: ["res2", "res3", "res4", "res5"]
    28	  PROPOSAL_GENERATOR: # From Base-BAText.yaml
    29	    NAME: "BAText"
    30	  ROI_HEADS: # From Base-BAText.yaml
    31	    NAME: "TextHead"
    32	
    33	  BATEXT: # Settings from v2_attn_R_50.yaml
    34	    RECOGNIZER: "attn"
    35	    USE_COORDCONV: True
    36	    USE_AET: True
    37	    EVAL_TYPE: 1
    38	    # POOLER_RESOLUTION, NUM_CHARS, VOC_SIZE, CUSTOM_DICT are inherited from Base-SAM_text_test.yaml (and its base)
    39	
    40	# SOLVER settings are not strictly needed for --eval-only but included for completeness.
    41	# These are copied from configs/BAText/Pretrain/v2_attn_R_50.yaml
    42	SOLVER:
    43	  IMS_PER_BATCH: 8
    44	  BASE_LR: 0.01
    45	  STEPS: (160000, 220000)
    46	  MAX_ITER: 260000
    47	  CHECKPOINT_PERIOD: 20000
    48	
    49	TEST:
    50	  EVAL_PERIOD: 20000 # From Pretrain/v2_attn_R_50.yaml   # Indicate it's the full/generic type
    51	# MODEL:
    52	#   BATEXT:
    53	#     EVAL_TYPE: 1 # Align this with LEXICON_TYPE for consistency if sort_detection uses it
    54	#     # ... VOC_SIZE, CUSTOM_DICT as needed for the checkpoint ...
    55	
    56	# Default OUTPUT_DIR for this specific config. Can be overridden.
    57	OUTPUT_DIR: "output/ABCNETv2/SAM_text_test/GT"

exec
/bin/bash -lc "nl -ba /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/tools/train_net.py | sed -n '1,280p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
     2	"""
     3	Detection Training Script.
     4	
     5	This scripts reads a given config file and runs the training or evaluation.
     6	It is an entry point that is made to train standard models in detectron2.
     7	
     8	In order to let one script support training of many models,
     9	this script contains logic that are specific to these built-in models and therefore
    10	may not be suitable for your own project.
    11	For example, your research project perhaps only needs a single "evaluator".
    12	
    13	Therefore, we recommend you to use detectron2 as an library and take
    14	this file as an example of how to use the library.
    15	You may want to write your own script with your datasets and other customizations.
    16	"""
    17	
    18	import logging
    19	import os
    20	from collections import OrderedDict
    21	import torch
    22	from torch.nn.parallel import DistributedDataParallel
    23	
    24	import detectron2.utils.comm as comm
    25	from detectron2.data import MetadataCatalog, build_detection_train_loader
    26	from detectron2.engine import DefaultTrainer, default_argument_parser, default_setup, hooks, launch
    27	from detectron2.utils.events import EventStorage
    28	from detectron2.evaluation import (
    29	    COCOEvaluator,
    30	    COCOPanopticEvaluator,
    31	    DatasetEvaluators,
    32	    LVISEvaluator,
    33	    PascalVOCDetectionEvaluator,
    34	    SemSegEvaluator,
    35	    verify_results,
    36	)
    37	from detectron2.modeling import GeneralizedRCNNWithTTA
    38	from detectron2.utils.logger import setup_logger
    39	
    40	from adet.data.dataset_mapper import DatasetMapperWithBasis
    41	from adet.data.fcpose_dataset_mapper import FCPoseDatasetMapper
    42	from adet.config import get_cfg
    43	from adet.checkpoint import AdetCheckpointer
    44	from adet.evaluation import TextEvaluator
    45	
    46	
    47	class Trainer(DefaultTrainer):
    48	    """
    49	    This is the same Trainer except that we rewrite the
    50	    `build_train_loader`/`resume_or_load` method.
    51	    """
    52	    def build_hooks(self):
    53	        """
    54	        Replace `DetectionCheckpointer` with `AdetCheckpointer`.
    55	
    56	        Build a list of default hooks, including timing, evaluation,
    57	        checkpointing, lr scheduling, precise BN, writing events.
    58	        """
    59	        ret = super().build_hooks()
    60	        for i in range(len(ret)):
    61	            if isinstance(ret[i], hooks.PeriodicCheckpointer):
    62	                self.checkpointer = AdetCheckpointer(
    63	                    self.model,
    64	                    self.cfg.OUTPUT_DIR,
    65	                    optimizer=self.optimizer,
    66	                    scheduler=self.scheduler,
    67	                )
    68	                ret[i] = hooks.PeriodicCheckpointer(self.checkpointer, self.cfg.SOLVER.CHECKPOINT_PERIOD)
    69	        return ret
    70	    
    71	    def resume_or_load(self, resume=True):
    72	        checkpoint = self.checkpointer.resume_or_load(self.cfg.MODEL.WEIGHTS, resume=resume)
    73	        if resume and self.checkpointer.has_checkpoint():
    74	            self.start_iter = checkpoint.get("iteration", -1) + 1
    75	
    76	    def train_loop(self, start_iter: int, max_iter: int):
    77	        """
    78	        Args:
    79	            start_iter, max_iter (int): See docs above
    80	        """
    81	        logger = logging.getLogger("adet.trainer")
    82	        logger.info("Starting training from iteration {}".format(start_iter))
    83	
    84	        self.iter = self.start_iter = start_iter
    85	        self.max_iter = max_iter
    86	
    87	        with EventStorage(start_iter) as self.storage:
    88	            self.before_train()
    89	            for self.iter in range(start_iter, max_iter):
    90	                self.before_step()
    91	                self.run_step()
    92	                self.after_step()
    93	            self.after_train()
    94	
    95	    def train(self):
    96	        """
    97	        Run training.
    98	
    99	        Returns:
   100	            OrderedDict of results, if evaluation is enabled. Otherwise None.
   101	        """
   102	        self.train_loop(self.start_iter, self.max_iter)
   103	        if hasattr(self, "_last_eval_results") and comm.is_main_process():
   104	            verify_results(self.cfg, self._last_eval_results)
   105	            return self._last_eval_results
   106	
   107	    @classmethod
   108	    def build_train_loader(cls, cfg):
   109	        """
   110	        Returns:
   111	            iterable
   112	
   113	        It calls :func:`detectron2.data.build_detection_train_loader` with a customized
   114	        DatasetMapper, which adds categorical labels as a semantic mask.
   115	        """
   116	        if cfg.MODEL.FCPOSE_ON:
   117	            mapper = FCPoseDatasetMapper(cfg, True)
   118	        else:
   119	            mapper = DatasetMapperWithBasis(cfg, True)
   120	        return build_detection_train_loader(cfg, mapper=mapper)
   121	
   122	    @classmethod
   123	    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
   124	        """
   125	        Create evaluator(s) for a given dataset.
   126	        This uses the special metadata "evaluator_type" associated with each builtin dataset.
   127	        For your own dataset, you can simply create an evaluator manually in your
   128	        script and do not have to worry about the hacky if-else logic here.
   129	        """
   130	        if output_folder is None:
   131	            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
   132	        evaluator_list = []
   133	        evaluator_type = MetadataCatalog.get(dataset_name).evaluator_type
   134	        if evaluator_type in ["sem_seg", "coco_panoptic_seg"]:
   135	            evaluator_list.append(
   136	                SemSegEvaluator(
   137	                    dataset_name,
   138	                    distributed=True,
   139	                    num_classes=cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES,
   140	                    ignore_label=cfg.MODEL.SEM_SEG_HEAD.IGNORE_VALUE,
   141	                    output_dir=output_folder,
   142	                )
   143	            )
   144	        if evaluator_type in ["coco", "coco_panoptic_seg"]:
   145	            evaluator_list.append(COCOEvaluator(dataset_name, cfg, True, output_folder))
   146	        if evaluator_type == "coco_panoptic_seg":
   147	            evaluator_list.append(COCOPanopticEvaluator(dataset_name, output_folder))
   148	        if evaluator_type == "pascal_voc":
   149	            return PascalVOCDetectionEvaluator(dataset_name)
   150	        if evaluator_type == "lvis":
   151	            return LVISEvaluator(dataset_name, cfg, True, output_folder)
   152	        if evaluator_type == "text":
   153	            return TextEvaluator(dataset_name, cfg, True, output_folder)
   154	        if len(evaluator_list) == 0:
   155	            raise NotImplementedError(
   156	                "no Evaluator for the dataset {} with the type {}".format(
   157	                    dataset_name, evaluator_type
   158	                )
   159	            )
   160	        if len(evaluator_list) == 1:
   161	            return evaluator_list[0]
   162	        return DatasetEvaluators(evaluator_list)
   163	
   164	    @classmethod
   165	    def test_with_TTA(cls, cfg, model):
   166	        logger = logging.getLogger("adet.trainer")
   167	        # In the end of training, run an evaluation with TTA
   168	        # Only support some R-CNN models.
   169	        logger.info("Running inference with test-time augmentation ...")
   170	        model = GeneralizedRCNNWithTTA(cfg, model)
   171	        evaluators = [
   172	            cls.build_evaluator(
   173	                cfg, name, output_folder=os.path.join(cfg.OUTPUT_DIR, "inference_TTA")
   174	            )
   175	            for name in cfg.DATASETS.TEST
   176	        ]
   177	        res = cls.test(cfg, model, evaluators)
   178	        res = OrderedDict({k + "_TTA": v for k, v in res.items()})
   179	        return res
   180	
   181	
   182	def setup(args):
   183	    """
   184	    Create configs and perform basic setups.
   185	    """
   186	    cfg = get_cfg()
   187	    cfg.merge_from_file(args.config_file)
   188	    cfg.merge_from_list(args.opts)
   189	    cfg.freeze()
   190	    default_setup(cfg, args)
   191	
   192	    rank = comm.get_rank()
   193	    setup_logger(cfg.OUTPUT_DIR, distributed_rank=rank, name="adet")
   194	
   195	    return cfg
   196	
   197	
   198	def main(args):
   199	    cfg = setup(args)
   200	
   201	    if args.eval_only:
   202	        model = Trainer.build_model(cfg)
   203	        AdetCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
   204	            cfg.MODEL.WEIGHTS, resume=args.resume
   205	        )
   206	        res = Trainer.test(cfg, model) # d2 defaults.py
   207	        if comm.is_main_process():
   208	            verify_results(cfg, res)
   209	        if cfg.TEST.AUG.ENABLED:
   210	            res.update(Trainer.test_with_TTA(cfg, model))
   211	        return res
   212	
   213	    """
   214	    If you'd like to do anything fancier than the standard training logic,
   215	    consider writing your own training loop or subclassing the trainer.
   216	    """
   217	    trainer = Trainer(cfg)
   218	    trainer.resume_or_load(resume=args.resume)
   219	    if cfg.TEST.AUG.ENABLED:
   220	        trainer.register_hooks(
   221	            [hooks.EvalHook(0, lambda: trainer.test_with_TTA(cfg, trainer.model))]
   222	        )
   223	    return trainer.train()
   224	
   225	
   226	if __name__ == "__main__":
   227	    args = default_argument_parser().parse_args()
   228	    print("Command Line Args:", args)
   229	    launch(
   230	        main,
   231	        args.num_gpus,
   232	        num_machines=args.num_machines,
   233	        machine_rank=args.machine_rank,
   234	        dist_url=args.dist_url,
   235	        args=(args,),
   236	    )

exec
/bin/bash -lc "nl -ba /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_evaluation.py | sed -n '1,520p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	import contextlib
     2	import copy
     3	import io
     4	import itertools
     5	import json
     6	import logging
     7	import numpy as np
     8	import os
     9	import re
    10	import torch
    11	from collections import OrderedDict
    12	from fvcore.common.file_io import PathManager
    13	from pycocotools.coco import COCO
    14	
    15	from detectron2.utils import comm
    16	from detectron2.data import MetadataCatalog
    17	from detectron2.evaluation.evaluator import DatasetEvaluator
    18	
    19	import glob
    20	import shutil
    21	from shapely.geometry import Polygon, LinearRing
    22	from adet.evaluation import text_eval_script
    23	import zipfile
    24	import pickle
    25	
    26	from adet.evaluation.lexicon_procesor import LexiconMatcher
    27	
    28	NULL_CHAR = u'口'
    29	
    30	class TextEvaluator(DatasetEvaluator):
    31	    """
    32	    Evaluate text proposals and recognition.
    33	    """
    34	
    35	    def __init__(self, dataset_name, cfg, distributed, output_dir=None):
    36	        self._tasks = ("polygon", "recognition")
    37	        self._distributed = distributed
    38	        self._output_dir = output_dir
    39	
    40	        self._cpu_device = torch.device("cpu")
    41	        self._logger = logging.getLogger(__name__)
    42	
    43	        self._metadata = MetadataCatalog.get(dataset_name)
    44	        if not hasattr(self._metadata, "json_file"):
    45	            raise AttributeError(
    46	                f"json_file was not found in MetaDataCatalog for '{dataset_name}'."
    47	            )
    48	        
    49	        self.voc_size = cfg.MODEL.BATEXT.VOC_SIZE
    50	        self.use_customer_dictionary = cfg.MODEL.BATEXT.CUSTOM_DICT
    51	        self.use_polygon = cfg.MODEL.TRANSFORMER.USE_POLYGON
    52	        if not self.use_customer_dictionary:
    53	            self.CTLABELS = [' ','!','"','#','$','%','&','\'','(',')','*','+',',','-','.','/','0','1','2','3','4','5','6','7','8','9',':',';','<','=','>','?','@','A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y','Z','[','\\',']','^','_','`','a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p','q','r','s','t','u','v','w','x','y','z','{','|','}','~']
    54	        else:
    55	            with open(self.use_customer_dictionary, 'rb') as fp:
    56	                self.CTLABELS = pickle.load(fp)
    57	        self._lexicon_matcher = LexiconMatcher(dataset_name, cfg.TEST.LEXICON_TYPE, cfg.TEST.USE_LEXICON, 
    58	                                               self.CTLABELS + [NULL_CHAR],
    59	                                               weighted_ed=cfg.TEST.WEIGHTED_EDIT_DIST)
    60	        assert(int(self.voc_size - 1) == len(self.CTLABELS)), "voc_size is not matched dictionary size, got {} and {}.".format(int(self.voc_size - 1), len(self.CTLABELS))
    61	
    62	        json_file = PathManager.get_local_path(self._metadata.json_file)
    63	        with contextlib.redirect_stdout(io.StringIO()):
    64	            self._coco_api = COCO(json_file)
    65	
    66	        # use dataset_name to decide eval_gt_path
    67	        if "totaltext" in dataset_name:
    68	            self._text_eval_gt_path = "datasets/evaluation/gt_totaltext.zip"
    69	            self._word_spotting = True
    70	        elif "ctw1500" in dataset_name:
    71	            self._text_eval_gt_path = "datasets/evaluation/gt_ctw1500.zip"
    72	            self._word_spotting = False
    73	        elif "icdar2015" in dataset_name:
    74	            self._text_eval_gt_path = "datasets/evaluation/gt_icdar2015.zip"
    75	            self._word_spotting = False
    76	        elif "sam_text_test" in dataset_name:
    77	            self._text_eval_gt_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip"
    78	            self._word_spotting = False
    79	        elif "real_benchmark" in dataset_name:
    80	            self._text_eval_gt_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_test.zip"
    81	            self._word_spotting = False
    82	        elif "samtext" in dataset_name:
    83	            self._text_eval_gt_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip"
    84	            self._word_spotting = False
    85	        else:
    86	            self._text_eval_gt_path = ""
    87	        self._text_eval_confidence = cfg.MODEL.FCOS.INFERENCE_TH_TEST
    88	
    89	    def reset(self):
    90	        self._predictions = []
    91	
    92	    def process(self, inputs, outputs):
    93	        for input, output in zip(inputs, outputs):
    94	            prediction = {"image_id": input["image_id"]} # 'sa_827563_crop_0'
    95	            instances = output["instances"].to(self._cpu_device)
    96	            prediction["instances"] = self.instances_to_coco_json(instances, input["image_id"])
    97	            self._predictions.append(prediction)
    98	
    99	    def to_eval_format(self, file_path, temp_dir="temp_det_results", cf_th=0.5):
   100	        def fis_ascii(s):
   101	            a = (ord(c) < 128 for c in s)
   102	            return all(a)
   103	
   104	        def de_ascii(s):
   105	            a = [c for c in s if ord(c) < 128]
   106	            outa = ''
   107	            for i in a:
   108	                outa +=i
   109	            return outa
   110	
   111	        with open(file_path, 'r') as f:
   112	            data = json.load(f)
   113	            with open('temp_all_det_cors.txt', 'w') as f2:
   114	                for ix in range(len(data)):
   115	                    if data[ix]['score'] > 0.1:
   116	                        outstr = '{}: '.format(data[ix]['image_id'])
   117	                        xmin = 1000000
   118	                        ymin = 1000000
   119	                        xmax = 0 
   120	                        ymax = 0
   121	                        for i in range(len(data[ix]['polys'])):
   122	                            outstr = outstr + str(int(data[ix]['polys'][i][0])) +','+str(int(data[ix]['polys'][i][1])) +','
   123	                        ass = de_ascii(data[ix]['rec'])
   124	                        if len(ass)>=0: # 
   125	                            outstr = outstr + str(round(data[ix]['score'], 3)) +',####'+ass+'\n'	
   126	                            f2.writelines(outstr)
   127	                f2.close()
   128	        dirn = temp_dir
   129	        lsc = [cf_th] 
   130	        fres = open('temp_all_det_cors.txt', 'r').readlines()
   131	        for isc in lsc:	
   132	            if not os.path.isdir(dirn):
   133	                os.mkdir(dirn)
   134	
   135	            for line in fres:
   136	                line = line.strip()
   137	                s = line.split(': ')
   138	                # filename = '{:07d}.txt'.format(int(s[0]))
   139	                image_id_str = s[0] # This is your basename string
   140	                filename = f'{image_id_str}.txt' # Use the basename directly
   141	                outName = os.path.join(dirn, filename)
   142	                with open(outName, 'a') as fout:
   143	                    ptr = s[1].strip().split(',####')
   144	                    score = ptr[0].split(',')[-1]
   145	                    if float(score) < isc:
   146	                        continue
   147	                    cors = ','.join(e for e in ptr[0].split(',')[:-1])
   148	                    fout.writelines(cors+',####'+ptr[1]+'\n')
   149	        os.remove("temp_all_det_cors.txt")
   150	
   151	    def sort_detection(self, temp_dir):
   152	        origin_file = temp_dir
   153	        output_file = "final_"+temp_dir
   154	
   155	        if not os.path.isdir(output_file):
   156	            os.mkdir(output_file)
   157	
   158	        files = glob.glob(origin_file+'*.txt')
   159	        files.sort()
   160	
   161	        for i in files:
   162	            out = i.replace(origin_file, output_file)
   163	            fin = open(i, 'r').readlines()
   164	            fout = open(out, 'w')
   165	            for iline, line in enumerate(fin):
   166	                ptr = line.strip().split(',####')
   167	                rec  = ptr[1]
   168	                cors = ptr[0].split(',')
   169	                assert(len(cors) %2 == 0), 'cors invalid.'
   170	                pts = [(int(cors[j]), int(cors[j+1])) for j in range(0,len(cors),2)]
   171	                try:
   172	                    pgt = Polygon(pts)
   173	                except Exception as e:
   174	                    print(e)
   175	                    print('An invalid detection in {} line {} is removed ... '.format(i, iline))
   176	                    continue
   177	                
   178	                if not pgt.is_valid:
   179	                    print('An invalid detection in {} line {} is removed ... '.format(i, iline))
   180	                    continue
   181	                    
   182	                pRing = LinearRing(pts)
   183	                if pRing.is_ccw:
   184	                    pts.reverse()
   185	                outstr = ''
   186	                for ipt in pts[:-1]:
   187	                    outstr += (str(int(ipt[0]))+','+ str(int(ipt[1]))+',')
   188	                outstr += (str(int(pts[-1][0]))+','+ str(int(pts[-1][1])))
   189	                outstr = outstr+',####' + rec
   190	                fout.writelines(outstr+'\n')
   191	            fout.close()
   192	        os.chdir(output_file)
   193	
   194	        def zipdir(path, ziph):
   195	            # ziph is zipfile handle
   196	            for root, dirs, files in os.walk(path):
   197	                for file in files:
   198	                    ziph.write(os.path.join(root, file))
   199	
   200	        zipf = zipfile.ZipFile('../det.zip', 'w', zipfile.ZIP_DEFLATED)
   201	        zipdir('./', zipf)
   202	        zipf.close()
   203	        os.chdir("../")
   204	        # clean temp files
   205	        shutil.rmtree(origin_file)
   206	        shutil.rmtree(output_file)
   207	        return "det.zip"
   208	    
   209	    def evaluate_with_official_code(self, result_path, gt_path):
   210	        return text_eval_script.text_eval_main(det_file=result_path, gt_file=gt_path, is_word_spotting=self._word_spotting)
   211	
   212	    def evaluate(self):
   213	        if self._distributed:
   214	            comm.synchronize()
   215	            predictions = comm.gather(self._predictions, dst=0)
   216	            predictions = list(itertools.chain(*predictions))
   217	
   218	            if not comm.is_main_process():
   219	                return {}
   220	        else:
   221	            predictions = self._predictions
   222	
   223	        if len(predictions) == 0:
   224	            self._logger.warning("[COCOEvaluator] Did not receive valid predictions.")
   225	            return {}
   226	
   227	        coco_results = list(itertools.chain(*[x["instances"] for x in predictions]))
   228	        PathManager.mkdirs(self._output_dir)
   229	
   230	        file_path = os.path.join(self._output_dir, "text_results.json")
   231	        self._logger.info("Saving results to {}".format(file_path))
   232	        with PathManager.open(file_path, "w") as f:
   233	            f.write(json.dumps(coco_results))
   234	            f.flush()
   235	
   236	        self._results = OrderedDict()
   237	        
   238	        if not self._text_eval_gt_path:
   239	            return copy.deepcopy(self._results)
   240	        # eval text
   241	        temp_dir = "temp_det_results/"
   242	        self.to_eval_format(file_path, temp_dir, self._text_eval_confidence)
   243	        result_path = self.sort_detection(temp_dir)
   244	        text_result = self.evaluate_with_official_code(result_path, self._text_eval_gt_path)
   245	        os.remove(result_path)
   246	        self._logger.info("Overall Average NED (instance-level): {:.4f}".format(text_result['overall_avg_ned']))
   247	        self._logger.info("Overall Average NED (per-image-level): {:.4f}".format(text_result['overall_per_image_avg_ned']))
   248	
   249	        # parse
   250	        template = "(\S+): (\S+): (\S+), (\S+): (\S+), (\S+): (\S+)"
   251	        for task in ("e2e_method", "det_only_method"):
   252	            result = text_result[task]
   253	            groups = re.match(template, result).groups()
   254	            self._results[groups[0]] = {groups[i*2+1]: float(groups[(i+1)*2]) for i in range(3)}
   255	
   256	        return copy.deepcopy(self._results)
   257	
   258	
   259	    def instances_to_coco_json(self, instances, img_id):
   260	        num_instances = len(instances)
   261	        if num_instances == 0:
   262	            return []
   263	        
   264	        scores = instances.scores.tolist() # [0.6173678636550903]
   265	        if self.use_polygon:
   266	            pnts = instances.polygons.numpy() # shape: (1,32)
   267	        else:
   268	            pnts = instances.beziers.numpy() 
   269	        recs = instances.recs.numpy() # shape: (1,25)
   270	        rec_scores = instances.rec_scores.numpy() # (1,25,97)
   271	    
   272	        results = []
   273	        for pnt, rec, score, rec_score in zip(pnts, recs, scores, rec_scores):
   274	            # convert beziers to polygons
   275	            poly = self.pnt_to_polygon(pnt) # [(x,y) *16]
   276	            s = self.decode(rec)
   277	            word = self._lexicon_matcher.find_match_word(s, img_id=str(img_id), scores=rec_score)
   278	            if word is None:
   279	                continue
   280	            result = {
   281	                "image_id": img_id,
   282	                "category_id": 1,
   283	                "polys": poly,
   284	                "rec": word,
   285	                "score": score,
   286	            }
   287	            results.append(result)
   288	        return results
   289	
   290	
   291	    def pnt_to_polygon(self, ctrl_pnt):
   292	        if self.use_polygon:
   293	            return ctrl_pnt.reshape(-1, 2).tolist()
   294	        else:
   295	            u = np.linspace(0, 1, 20)
   296	            ctrl_pnt = ctrl_pnt.reshape(2, 4, 2).transpose(0, 2, 1).reshape(4, 4)
   297	            points = np.outer((1 - u) ** 3, ctrl_pnt[:, 0]) \
   298	                + np.outer(3 * u * ((1 - u) ** 2), ctrl_pnt[:, 1]) \
   299	                + np.outer(3 * (u ** 2) * (1 - u), ctrl_pnt[:, 2]) \
   300	                + np.outer(u ** 3, ctrl_pnt[:, 3])
   301	            
   302	            # convert points to polygon
   303	            points = np.concatenate((points[:, :2], points[:, 2:]), axis=0)
   304	            return points.tolist()
   305	
   306	    def ctc_decode(self, rec):
   307	        # ctc decoding
   308	        last_char = False
   309	        s = ''
   310	        for c in rec:
   311	            c = int(c)
   312	            if c < self.voc_size - 1:
   313	                if last_char != c:
   314	                    if self.voc_size == 96:
   315	                        s += self.CTLABELS[c]
   316	                        last_char = c
   317	                    else:
   318	                        s += str(chr(self.CTLABELS[c]))
   319	                        last_char = c
   320	            elif c == self.voc_size -1:
   321	                s += u'口'
   322	            else:
   323	                last_char = False
   324	        return s
   325	    
   326	    
   327	    def decode(self, rec):
   328	        s = ''
   329	        for c in rec:
   330	            c = int(c)
   331	            if c < self.voc_size - 1:
   332	                if self.voc_size == 96:
   333	                    s += self.CTLABELS[c]
   334	                else:
   335	                    s += str(chr(self.CTLABELS[c]))
   336	            elif c == self.voc_size -1:
   337	                s += NULL_CHAR
   338	    
   339	        return s
   340	            

exec
/bin/bash -lc "nl -ba /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py | sed -n '1,560p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	import contextlib
     2	import copy
     3	import io
     4	import itertools
     5	import json
     6	import logging
     7	import numpy as np
     8	import os
     9	import re
    10	import torch
    11	from collections import OrderedDict
    12	from fvcore.common.file_io import PathManager
    13	from pycocotools.coco import COCO
    14	
    15	from detectron2.utils import comm
    16	from detectron2.data import MetadataCatalog
    17	from detectron2.evaluation.evaluator import DatasetEvaluator
    18	
    19	import glob
    20	import shutil
    21	from shapely.geometry import Polygon, LinearRing
    22	from adet.evaluation import text_eval_script
    23	from adet.evaluation import text_eval_script_ic15
    24	import zipfile
    25	import pickle
    26	import editdistance
    27	import cv2
    28	class TextEvaluator():
    29	    """
    30	    Evaluate text proposals and recognition.
    31	    """
    32	
    33	    def __init__(self, dataset_name, cfg, distributed, output_dir=None):
    34	        self._tasks = ("polygon", "recognition")
    35	        self._distributed = distributed
    36	        self._output_dir = output_dir
    37	
    38	        self._cpu_device = torch.device("cpu")
    39	        self._logger = logging.getLogger(__name__)
    40	
    41	        self._metadata = MetadataCatalog.get(dataset_name)
    42	        if not hasattr(self._metadata, "json_file"):
    43	            raise AttributeError(
    44	                f"json_file was not found in MetaDataCatalog for '{dataset_name}'."
    45	            )
    46	
    47	        self.voc_size = cfg.MODEL.BATEXT.VOC_SIZE
    48	        self.use_customer_dictionary = cfg.MODEL.BATEXT.CUSTOM_DICT
    49	        if not self.use_customer_dictionary:
    50	            self.CTLABELS = [' ','!','"','#','$','%','&','\'','(',')','*','+',',','-','.','/','0','1','2','3','4','5','6','7','8','9',':',';','<','=','>','?','@','A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y','Z','[','\\',']','^','_','`','a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p','q','r','s','t','u','v','w','x','y','z','{','|','}','~']
    51	        else:
    52	            with open(self.use_customer_dictionary, 'rb') as fp:
    53	                self.CTLABELS = pickle.load(fp)
    54	        assert(int(self.voc_size - 1) == len(self.CTLABELS)), "voc_size is not matched dictionary size, got {} and {}.".format(int(self.voc_size - 1), len(self.CTLABELS))
    55	
    56	        json_file = PathManager.get_local_path(self._metadata.json_file)
    57	        with contextlib.redirect_stdout(io.StringIO()):
    58	            self._coco_api = COCO(json_file)    
    59	        self.dataset_name = dataset_name
    60	        # use dataset_name to decide eval_gt_path
    61	        self.lexicon_type = cfg.MODEL.BATEXT.EVAL_TYPE
    62	        
    63	        if "totaltext" in dataset_name:
    64	            self._text_eval_gt_path = "datasets/evaluation/gt_totaltext.zip"
    65	            self._word_spotting = True
    66	            self.dataset_name = "totaltext"
    67	        elif "ctw1500" in dataset_name:
    68	            self._text_eval_gt_path = "datasets/evaluation/gt_ctw1500.zip"
    69	            self._word_spotting = False
    70	            self.dataset_name = "ctw1500"
    71	        elif "icdar2015" in dataset_name:
    72	            self._text_eval_gt_path = "datasets/evaluation/gt_icdar2015.zip"
    73	            self._word_spotting = False
    74	            self.dataset_name = "icdar2015"
    75	        elif "custom" in dataset_name:
    76	            self._text_eval_gt_path = "datasets/evaluation/gt_custom.zip"
    77	            self._word_spotting = False
    78	        elif "sam_text_test" in dataset_name:
    79	            self._text_eval_gt_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip"
    80	            self._word_spotting = False
    81	        elif "real_benchmark" in dataset_name:
    82	            self._text_eval_gt_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_oct/dataset_test.zip"
    83	            self._word_spotting = False
    84	        elif "samtext" in dataset_name:
    85	            self._text_eval_gt_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip"
    86	            self._word_spotting = False
    87	
    88	        self._text_eval_confidence = cfg.MODEL.FCOS.INFERENCE_TH_TEST
    89	    def reset(self):
    90	        self._predictions = []
    91	
    92	    def process(self, inputs, outputs):
    93	        for input, output in zip(inputs, outputs):
    94	            prediction = {"image_id": input["image_id"]}
    95	            instances = output["instances"].to(self._cpu_device)
    96	            prediction["instances"] = self.instances_to_coco_json(instances, input)
    97	            self._predictions.append(prediction)
    98	
    99	    def to_eval_format(self, file_path, temp_dir="temp_det_results", cf_th=0.5):
   100	        def fis_ascii(s):
   101	            a = (ord(c) < 128 for c in s)
   102	            return all(a)
   103	
   104	        def de_ascii(s):
   105	            a = [c for c in s if ord(c) < 128]
   106	            outa = ''
   107	            for i in a:
   108	                outa +=i
   109	            return outa
   110	
   111	        with open(file_path, 'r') as f:
   112	            data = json.load(f)
   113	            with open('temp_all_det_cors.txt', 'w') as f2:
   114	                for ix in range(len(data)):
   115	                    if data[ix]['score'] > 0.1:
   116	                        outstr = '{}: '.format(data[ix]['image_id'])
   117	                        xmin = 1000000
   118	                        ymin = 1000000
   119	                        xmax = 0 
   120	                        ymax = 0
   121	                        for i in range(len(data[ix]['polys'])):
   122	                            outstr = outstr + str(int(data[ix]['polys'][i][0])) +','+str(int(data[ix]['polys'][i][1])) +','
   123	                        # ass = de_ascii(data[ix]['rec'])
   124	                        ass = str(data[ix]['rec'])
   125	                        if len(ass)>=0: # 
   126	                            outstr = outstr + str(round(data[ix]['score'], 3)) +',####'+ass+'\n'	
   127	                            f2.writelines(outstr)
   128	                f2.close()
   129	        dirn = temp_dir
   130	        lsc = [cf_th] 
   131	        fres = open('temp_all_det_cors.txt', 'r').readlines()
   132	        for isc in lsc:	
   133	            if not os.path.isdir(dirn):
   134	                os.mkdir(dirn)
   135	            for line in fres:
   136	                line = line.strip()
   137	                s = line.split(': ')
   138	                # filename = '{:07d}.txt'.format(int(s[0]))
   139	                image_id_str = s[0] # This is your basename string
   140	                filename = f'{image_id_str}.txt' # Use the basename directly
   141	                outName = os.path.join(dirn, filename)
   142	                with open(outName, 'a') as fout:
   143	                    ptr = s[1].strip().split(',####')
   144	                    score = ptr[0].split(',')[-1]
   145	                    if float(score) < isc:
   146	                        continue
   147	                    if "icdar2015" in self.dataset_name and float(score) < 0.45:
   148	                        continue
   149	                    cors = ','.join(e for e in ptr[0].split(',')[:-1])
   150	                    fout.writelines(cors+',####'+str(ptr[1])+'\n')
   151	        os.remove("temp_all_det_cors.txt")
   152	
   153	    def sort_detection(self, temp_dir):
   154	        origin_file = temp_dir
   155	        output_file = "final_"+temp_dir
   156	        output_file_full = "full_final_"+temp_dir
   157	        if not os.path.isdir(output_file_full):
   158	            os.mkdir(output_file_full)
   159	        if not os.path.isdir(output_file):
   160	            os.mkdir(output_file)
   161	        files = glob.glob(origin_file+'*.txt')
   162	        files.sort()
   163	        pairs = {}
   164	        lexicon = []
   165	        if "totaltext" in self.dataset_name:
   166	            if not self.lexicon_type == None:
   167	                lexicon_path = 'datasets/totaltext/weak_voc_new.txt'
   168	                lexicon_fid=open(lexicon_path, 'r')
   169	                pair_list = open('datasets/totaltext/weak_voc_pair_list.txt', 'r')
   170	                pairs = dict()
   171	                for line in pair_list.readlines():
   172	                    line=line.strip()
   173	                    word = line.split(' ')[0].upper()
   174	                    word_gt = line[len(word)+1:]
   175	                    pairs[word] = word_gt
   176	                lexicon_fid=open(lexicon_path, 'r')
   177	                lexicon=[]
   178	                for line in lexicon_fid.readlines():
   179	                    line=line.strip()
   180	                    lexicon.append(line)
   181	        elif "ctw1500" in self.dataset_name:
   182	            if not self.lexicon_type == None:
   183	                lexicon_path = 'datasets/CTW1500/weak_voc_new.txt'
   184	                lexicon_fid=open(lexicon_path, 'r')
   185	                pair_list = open('datasets/CTW1500/weak_voc_pair_list.txt', 'r')
   186	                pairs = dict()
   187	                lexicon_fid=open(lexicon_path, 'r')
   188	                lexicon=[]
   189	                for line in lexicon_fid.readlines():
   190	                    line=line.strip()
   191	                    lexicon.append(line)
   192	                    pairs[line.upper()] = line
   193	        elif "icdar2015" in self.dataset_name:
   194	            if self.lexicon_type==1: 
   195	                # generic lexicon
   196	                lexicon_path = 'datasets/icdar2015/GenericVocabulary_new.txt'
   197	                lexicon_fid=open(lexicon_path, 'r')
   198	                pair_list = open('datasets/icdar2015/GenericVocabulary_pair_list.txt', 'r')
   199	                pairs = dict()
   200	                for line in pair_list.readlines():
   201	                    line=line.strip()
   202	                    word = line.split(' ')[0].upper()
   203	                    word_gt = line[len(word)+1:]
   204	                    pairs[word] = word_gt
   205	                lexicon_fid=open(lexicon_path, 'r')
   206	                lexicon=[]
   207	                for line in lexicon_fid.readlines():
   208	                    line=line.strip()
   209	                    lexicon.append(line)
   210	            if self.lexicon_type==2:
   211	                # weak lexicon
   212	                lexicon_path = 'datasets/icdar2015/ch4_test_vocabulary_new.txt'
   213	                lexicon_fid=open(lexicon_path, 'r')
   214	                pair_list = open('datasets/icdar2015/ch4_test_vocabulary_pair_list.txt', 'r')
   215	                pairs = dict()
   216	                for line in pair_list.readlines():
   217	                    line=line.strip()
   218	                    word = line.split(' ')[0].upper()
   219	                    word_gt = line[len(word)+1:]
   220	                    pairs[word] = word_gt
   221	                lexicon_fid=open(lexicon_path, 'r')
   222	                lexicon=[]
   223	                for line in lexicon_fid.readlines():
   224	                    line=line.strip()
   225	                    lexicon.append(line)
   226	
   227	        # elif ("sam_text_test" in self.dataset_name or \
   228	        #       "samtext" in self.dataset_name or \
   229	        #       "real_benchmark" in self.dataset_name) and \
   230	        #      self.lexicon_type == 1: # Assuming EVAL_TYPE=1 means "Full Lexicon" for these
   231	        #     self._logger.info(f"Loading FULL lexicon for {self.dataset_name} (EVAL_TYPE: {self.lexicon_type})")
   232	        #     lexicon_path = "/media/dataset1/text_restoration/100K/images/test/sam_text_test_lexicon.txt"
   233	        #     pair_list= open("/media/dataset1/text_restoration/100K/images/test/sam_text_test_pair_list.txt", 'r')
   234	        #     pairs = dict()
   235	        #     for line in pair_list.readlines():
   236	        #         line = line.strip()
   237	        #             # might contain space in key word
   238	        #         split = line.split(' ')
   239	        #         half = len(split) // 2
   240	        #         word = ' '.join(split[:half]).upper()
   241	        #         word_gt = line[len(word)+1:]
   242	        #         pairs[word] = word_gt
   243	        #     with open(lexicon_path) as fp:
   244	        #         lexicon = []
   245	        #         for line in fp.readlines():
   246	        #             lexicon.append(line.strip())
   247	        #     pair_list.close()
   248	        elif ("sam_text_test" in self.dataset_name or \
   249	              "samtext" in self.dataset_name) and self.lexicon_type == 1:
   250	            #   "real_benchmark" in self.dataset_name) and \
   251	             
   252	            self._logger.info(f"Loading FULL lexicon for {self.dataset_name} (EVAL_TYPE: {self.lexicon_type})")
   253	            # FIXED 2026-07-15 (agentic_v2 5.1 gate follow-up): this branch used to load the
   254	            # real_benchmark (Oct) lexicon for samtext datasets (leftover hack, PORTING.md §6),
   255	            # producing junk Generic-E2E (~0.04) on samtext. Now points at the samtext lexicon.
   256	            lexicon_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/sam_text_test_lexicon.txt"
   257	            pair_list_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/sam_text_test_pair_list.txt"
   258	            
   259	            if os.path.exists(lexicon_path) and os.path.exists(pair_list_path):
   260	                # `pairs` and `lexicon` are already defined in the outer scope.
   261	                # We are now populating them.
   262	                with open(pair_list_path) as fp_pair:
   263	                    for line in fp_pair.readlines():
   264	                        line = line.strip()
   265	                        split = line.split(' ', 1) # Split only on first space for robustness
   266	                        if len(split) > 1:
   267	                            word_key = split[0].upper()
   268	                            word_gt = split[1]
   269	                            pairs[word_key] = word_gt
   270	                        elif len(split) == 1 and split[0]: # Handle lines with only one word
   271	                            word_key = split[0].upper()
   272	                            pairs[word_key] = split[0] 
   273	                with open(lexicon_path) as fp_lex:
   274	                    for line in fp_lex.readlines():
   275	                        lexicon.append(line.strip())
   276	                if lexicon: # Check if lexicon was actually populated
   277	                    lexicon_loaded_for_this_eval_type = True
   278	                    self._logger.info(f"Loaded {len(lexicon)} words and {len(pairs)} pairs for SAM/RealBenchmark.")
   279	                else:
   280	                    self._logger.warning(f"SAM lexicon file at {lexicon_path} was empty.")
   281	            else:
   282	                self._logger.warning(f"Full lexicon/pair file not found for {self.dataset_name} at {lexicon_path} or {pair_list_path}")
   283	        elif ("real_benchmark" in self.dataset_name) and \
   284	             self.lexicon_type == 1:
   285	            self._logger.info(f"Loading FULL lexicon for {self.dataset_name} (EVAL_TYPE: {self.lexicon_type})")
   286	            # FIXED 2026-07-15 (agentic_v2 5.1 gate follow-up): these paths pointed at the dead
   287	            # old machine (/home/cvlab08/...), so the lexicon silently stayed EMPTY and
   288	            # Generic-E2E == None-E2E on every real_benchmark eval run on this machine
   289	            # (find_match_word returns rec_str unchanged when lexicon is empty).
   290	            lexicon_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_oct/real_benchmark_lexicon.txt"
   291	            pair_list_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_oct/real_benchmark_pair_list.txt"
   292	            
   293	            if os.path.exists(lexicon_path) and os.path.exists(pair_list_path):
   294	                # `pairs` and `lexicon` are already defined in the outer scope.
   295	                # We are now populating them.
   296	                with open(pair_list_path) as fp_pair:
   297	                    for line in fp_pair.readlines():
   298	                        line = line.strip()
   299	                        split = line.split(' ', 1) # Split only on first space for robustness
   300	                        if len(split) > 1:
   301	                            word_key = split[0].upper()
   302	                            word_gt = split[1]
   303	                            pairs[word_key] = word_gt
   304	                        elif len(split) == 1 and split[0]: # Handle lines with only one word
   305	                            word_key = split[0].upper()
   306	                            pairs[word_key] = split[0] 
   307	                with open(lexicon_path) as fp_lex:
   308	                    for line in fp_lex.readlines():
   309	                        lexicon.append(line.strip())
   310	                if lexicon: # Check if lexicon was actually populated
   311	                    lexicon_loaded_for_this_eval_type = True
   312	                    self._logger.info(f"Loaded {len(lexicon)} words and {len(pairs)} pairs for SAM/RealBenchmark.")
   313	                else:
   314	                    self._logger.warning(f"RealBenchmark lexicon file at {lexicon_path} was empty.")
   315	            else:
   316	                self._logger.warning(f"Full lexicon/pair file not found for {self.dataset_name} at {lexicon_path} or {pair_list_path}")
   317	
   318	        def find_match_word(rec_str, pairs, lexicon=None):
   319	            if not lexicon: # If lexicon list is empty
   320	                return rec_str, 0 # Return original string, 0 distance (treat as perfect match for "lexicon" purpose)
   321	            rec_str = rec_str.upper()
   322	            dist_min = 100
   323	            dist_min_pre = 100
   324	            match_word = ''
   325	            match_dist = 100
   326	            for word in lexicon:
   327	                word = word.upper()
   328	                ed = editdistance.eval(rec_str, word)
   329	                length_dist = abs(len(word) - len(rec_str))
   330	                dist = ed
   331	                if dist<dist_min:
   332	                    dist_min = dist
   333	                    match_word = pairs[word]
   334	                    match_dist = dist
   335	            return match_word, match_dist
   336	        for i in files:
   337	            if "icdar2015" in self.dataset_name:
   338	                out = output_file + 'res_img_' + str(int(i.split('/')[-1].split('.')[0])) + '.txt'
   339	                out_full = output_file_full + 'res_img_' + str(int(i.split('/')[-1].split('.')[0])) + '.txt'
   340	                if self.lexicon_type==3:
   341	                    lexicon_path = 'datasets/icdar2015/new_strong_lexicon/new_voc_img_' + str(int(i.split('/')[-1].split('.')[0])) + '.txt'
   342	                    lexicon_fid=open(lexicon_path, 'r')
   343	                    pair_list = open('datasets/icdar2015/new_strong_lexicon/pair_voc_img_' + str(int(i.split('/')[-1].split('.')[0])) + '.txt')
   344	                    pairs = dict()
   345	                    for line in pair_list.readlines():
   346	                        line=line.strip()
   347	                        word = line.split(' ')[0].upper()
   348	                        word_gt = line[len(word)+1:]
   349	                        pairs[word] = word_gt
   350	                    lexicon_fid=open(lexicon_path, 'r')
   351	                    lexicon=[]
   352	                    for line in lexicon_fid.readlines():
   353	                        line=line.strip()
   354	                        lexicon.append(line)
   355	            else:
   356	                out = i.replace(origin_file, output_file)
   357	                out_full = i.replace(origin_file, output_file_full)
   358	            fin = open(i, 'r').readlines()
   359	            fout = open(out, 'w')
   360	            fout_full = open(out_full, 'w')
   361	            for iline, line in enumerate(fin):
   362	                ptr = line.strip().split(',####')
   363	                rec  = ptr[1]
   364	                cors = ptr[0].split(',')
   365	                assert(len(cors) %2 == 0), 'cors invalid.'
   366	                pts = [(int(cors[j]), int(cors[j+1])) for j in range(0,len(cors),2)]
   367	                try:
   368	                    pgt = Polygon(pts)
   369	                except Exception as e:
   370	                    print(e)
   371	                    print('An invalid detection in {} line {} is removed ... '.format(i, iline))
   372	                    continue
   373	                
   374	                if not pgt.is_valid:
   375	                    print('An invalid detection in {} line {} is removed ... '.format(i, iline))
   376	                    continue
   377	                    
   378	                pRing = LinearRing(pts)
   379	                if not "icdar2015" in self.dataset_name:
   380	                    if pRing.is_ccw:
   381	                        pts.reverse()
   382	                outstr = ''
   383	                for ipt in pts[:-1]:
   384	                    outstr += (str(int(ipt[0]))+','+ str(int(ipt[1]))+',')
   385	                outstr += (str(int(pts[-1][0]))+','+ str(int(pts[-1][1])))
   386	                pts = outstr
   387	                if "icdar2015" in self.dataset_name:
   388	                    outstr = outstr + ',' + rec
   389	                else:
   390	                    outstr = outstr + ',####' + rec
   391	                fout.writelines(outstr+'\n')
   392	                if self.lexicon_type is None:
   393	                    rec_full = rec
   394	                    if "icdar2015" in self.dataset_name:
   395	                         fout_full.writelines(pts + ',' + rec_full + '\n')
   396	                    else:
   397	                         fout_full.writelines(pts + ',####' + rec_full + '\n')
   398	                else:
   399	                    match_word, match_dist = find_match_word(rec,pairs,lexicon)
   400	                    # self._logger.info(f"Rec: '{rec}'  Match word: '{match_word}', Match dist: {match_dist}")
   401	                    # if match_dist<1.5:
   402	                    rec_full = match_word
   403	                    if "icdar2015" in self.dataset_name:
   404	                        pts = pts + ',' + rec_full
   405	                    else:
   406	                        pts = pts + ',####' + rec_full
   407	                    fout_full.writelines(pts+'\n')
   408	            fout.close()
   409	            fout_full.close()
   410	        def zipdir(path, ziph):
   411	            # ziph is zipfile handle
   412	            for root, dirs, files in os.walk(path):
   413	                for file in files:
   414	                    ziph.write(os.path.join(root, file))
   415	        if "icdar2015" in self.dataset_name:
   416	            os.system('zip -r -q -j '+'det.zip'+' '+output_file+'/*')
   417	            os.system('zip -r -q -j '+'det_full.zip'+' '+output_file_full+'/*')
   418	            shutil.rmtree(origin_file)
   419	            shutil.rmtree(output_file)
   420	            shutil.rmtree(output_file_full)
   421	            return "det.zip", "det_full.zip"
   422	        else:
   423	            os.chdir(output_file)
   424	            zipf = zipfile.ZipFile('../det.zip', 'w', zipfile.ZIP_DEFLATED)
   425	            zipdir('./', zipf)
   426	            zipf.close()
   427	            os.chdir("../")
   428	
   429	            os.chdir(output_file_full)
   430	            zipf_full = zipfile.ZipFile('../det_full.zip', 'w', zipfile.ZIP_DEFLATED)
   431	            zipdir('./', zipf_full)
   432	            zipf_full.close()
   433	            os.chdir("../")
   434	            # clean temp files
   435	
   436	            shutil.rmtree(origin_file)
   437	            shutil.rmtree(output_file)
   438	            shutil.rmtree(output_file_full)
   439	            return "det.zip", "det_full.zip"
   440	    
   441	    def evaluate_with_official_code(self, result_path, gt_path, details_dir_suffix=None):
   442	        """
   443	        Evaluate detection results using official evaluation code.
   444	        
   445	        Args:
   446	            result_path: Path to detection zip file
   447	            gt_path: Path to ground truth zip file
   448	            details_dir_suffix: Optional suffix to append to EVAL_DETAILS_DIR for saving details
   449	        """
   450	        # Save original EVAL_DETAILS_DIR if it exists
   451	        original_details_dir = os.environ.get("EVAL_DETAILS_DIR")
   452	        
   453	        # If details_dir_suffix is provided and EVAL_DETAILS_DIR is set, append suffix
   454	        if details_dir_suffix and original_details_dir:
   455	            os.environ["EVAL_DETAILS_DIR"] = os.path.join(original_details_dir, details_dir_suffix)
   456	        
   457	        try:
   458	            if "icdar2015" in self.dataset_name:
   459	                return text_eval_script_ic15.text_eval_main_ic15(det_file=result_path, gt_file=gt_path, is_word_spotting=self._word_spotting)
   460	            else:
   461	                return text_eval_script.text_eval_main(det_file=result_path, gt_file=gt_path, is_word_spotting=self._word_spotting)
   462	        finally:
   463	            # Restore original EVAL_DETAILS_DIR
   464	            if original_details_dir is not None:
   465	                os.environ["EVAL_DETAILS_DIR"] = original_details_dir
   466	            elif "EVAL_DETAILS_DIR" in os.environ:
   467	                del os.environ["EVAL_DETAILS_DIR"]
   468	
   469	    def evaluate(self):
   470	        if self._distributed:
   471	            comm.synchronize()
   472	            predictions = comm.gather(self._predictions, dst=0)
   473	            predictions = list(itertools.chain(*predictions))
   474	
   475	            if not comm.is_main_process():
   476	                return {}
   477	        else:
   478	            predictions = self._predictions
   479	
   480	        if len(predictions) == 0:
   481	            self._logger.warning("[COCOEvaluator] Did not receive valid predictions.")
   482	            return {}
   483	
   484	        coco_results = list(itertools.chain(*[x["instances"] for x in predictions]))
   485	        PathManager.mkdirs(self._output_dir)
   486	        file_path = os.path.join(self._output_dir, "text_results.json")
   487	        self._logger.info("Saving results to {}".format(file_path))
   488	        with PathManager.open(file_path, "w") as f:
   489	            f.write(json.dumps(coco_results))
   490	            f.flush()
   491	        self._results = OrderedDict()
   492	        # eval text
   493	        if not self._text_eval_gt_path:
   494	            return copy.deepcopy(self._results)
   495	        temp_dir = "temp_det_results/"
   496	        self.to_eval_format(file_path, temp_dir, self._text_eval_confidence)
   497	        result_path, result_path_full = self.sort_detection(temp_dir)
   498	        # Evaluate non-lexicon results (save details to non_lexicon subdirectory if SAVE_DETAILS is enabled)
   499	        text_result = self.evaluate_with_official_code(result_path, self._text_eval_gt_path, details_dir_suffix="non_lexicon")
   500	        text_result["e2e_method"] = "None-" + text_result["e2e_method"]
   501	        dict_lexicon = {"1": "Generic", "2": "Weak", "3": "Strong"}
   502	        # Evaluate lexicon results (save details to lexicon subdirectory if SAVE_DETAILS is enabled)
   503	        text_result_full = self.evaluate_with_official_code(result_path_full, self._text_eval_gt_path, details_dir_suffix="lexicon")
   504	        text_result_full["e2e_method"] = dict_lexicon[str(self.lexicon_type)] + "-" + text_result_full["e2e_method"]
   505	        os.remove(result_path)
   506	        os.remove(result_path_full)
   507	        self._logger.info("Overall Average NED (instance-level): {:.4f}".format(text_result['overall_avg_ned']))
   508	        self._logger.info("Overall Average NED (per-image-level): {:.4f}".format(text_result['overall_per_image_avg_ned']))
   509	        # parse
   510	        template = "(\S+): (\S+): (\S+), (\S+): (\S+), (\S+): (\S+)"
   511	        result = text_result["det_only_method"]
   512	        groups = re.match(template, result).groups()
   513	        self._results[groups[0]] = {groups[i*2+1]: float(groups[(i+1)*2]) for i in range(3)}
   514	        result = text_result["e2e_method"]
   515	        groups = re.match(template, result).groups()
   516	        self._results[groups[0]] = {groups[i*2+1]: float(groups[(i+1)*2]) for i in range(3)}
   517	        result = text_result_full["e2e_method"]
   518	        groups = re.match(template, result).groups()
   519	        self._results[groups[0]] = {groups[i*2+1]: float(groups[(i+1)*2]) for i in range(3)}
   520	
   521	        return copy.deepcopy(self._results)
   522	
   523	
   524	    def instances_to_coco_json(self, instances, inputs):
   525	        img_id = inputs["image_id"]
   526	        width = inputs['width']
   527	        height = inputs['height']
   528	        num_instances = len(instances)
   529	        if num_instances == 0:
   530	            return []
   531	
   532	        scores = instances.scores.tolist()
   533	        beziers = instances.beziers.numpy()
   534	        recs = instances.recs.numpy()
   535	
   536	        results = []
   537	        for bezier, rec, score in zip(beziers, recs, scores):
   538	            # convert beziers to polygons
   539	            poly = self.bezier_to_polygon(bezier)
   540	            if 'icdar2015'  in inputs['file_name']:
   541	                poly = polygon2rbox(poly, height, width)
   542	            s = self.decode(rec)
   543	            result = {
   544	                "image_id": img_id,
   545	                "category_id": 1,
   546	                "polys": poly,
   547	                "rec": s,
   548	                "score": score,
   549	            }
   550	            results.append(result)
   551	        return results
   552	
   553	
   554	    def bezier_to_polygon(self, bezier):
   555	        u = np.linspace(0, 1, 20)
   556	        bezier = bezier.reshape(2, 4, 2).transpose(0, 2, 1).reshape(4, 4)
   557	        points = np.outer((1 - u) ** 3, bezier[:, 0]) \
   558	            + np.outer(3 * u * ((1 - u) ** 2), bezier[:, 1]) \
   559	            + np.outer(3 * (u ** 2) * (1 - u), bezier[:, 2]) \
   560	            + np.outer(u ** 3, bezier[:, 3])

exec
/bin/bash -lc "nl -ba /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/tools/train_net.py | sed -n '240,340p'; nl -ba /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/tools/train_net.py | sed -n '230,330p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc 'rg -n "_PREDEFINED_SPLITS_TEXT|metadata_text|samtext_lv[123]|real_benchmark" /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/data/builtin.py /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py | tail -100' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 8ms:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1765:    "samtext_lv3_q3_agent": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1769:    "samtext_lv3_q3_policy_oracle": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1773:    "samtext_lv3_q3_always_correct": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1777:    "samtext_lv3_q3_v1_baseline": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1781:    "real_benchmark_q3_agent": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1783:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1785:    "real_benchmark_q3_policy_oracle": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1787:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1789:    "real_benchmark_q3_always_correct": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1791:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1793:    "real_benchmark_q3_v1_baseline": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1795:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1799:    "real_benchmark_q3_sup_base": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1801:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1803:    "real_benchmark_q3_sup_nohist": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1805:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1807:    "real_benchmark_q3_sup_k2": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1809:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1811:    "real_benchmark_q3_sup_k5": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1813:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1815:    "real_benchmark_q3_sup_nofull": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1817:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1819:    "real_benchmark_q3_sup_lqonly": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1821:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1823:    "real_benchmark_q3_sup_x0only": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1825:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1827:    "real_benchmark_q3_sup_nocrops": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1829:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1832:    "samtext_lv3_q3_gt_router": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1836:    "real_benchmark_q3_gt_router": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1838:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1841:    "samtext_lv3_q3_agentctx": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1845:    "real_benchmark_q3_agentctx": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1847:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1852:    "samtext_lv1_q3_agentctx": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1856:    "samtext_lv1_q3_v1_baseline": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1860:    "samtext_lv1_q3_always_accept": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1864:    "samtext_lv2_q3_agentctx": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1868:    "samtext_lv2_q3_v1_baseline": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1872:    "samtext_lv2_q3_always_accept": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1876:    "samtext_lv3_q3_ceiling_oracle": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1880:    "real_benchmark_q3_ceiling_oracle": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1882:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1885:    "samtext_lv1_q3_static": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1889:    "samtext_lv2_q3_static": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1893:    "samtext_lv3_q3_static": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1897:    "real_benchmark_q3_static": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1899:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1902:    "real_benchmark_q3_a1s43_agentctx": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1904:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1906:    "real_benchmark_q3_a1s43_vlm_global": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1908:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1911:    "real_benchmark_q3_b1rt_fullest": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1913:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1916:    "samtext_lv3_q3_b2lv3_vlm_global": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1920:    "samtext_lv3_q3_e1rlv3_agentctx": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1926:    "samtext_lv3_q3_lv3c_agentctx": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1931:    "samtext_lv3_q3_conf_threshold": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1935:    "real_benchmark_q3_conf_threshold": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1937:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1940:    "samtext_lv1_q3_conf_threshold": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1944:    "samtext_lv2_q3_conf_threshold": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1949:    "real_benchmark_q3_ic3_static": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1951:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1953:    "real_benchmark_q3_ic3_agentctx": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1955:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1958:    "real_benchmark_q3_e1r_agentctx": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1960:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1963:    "real_benchmark_q3_sched_c25": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1965:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1967:    "real_benchmark_q3_sched_c10-25": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1969:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1971:    "real_benchmark_q3_sched_c10-18-25": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1973:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1975:    "real_benchmark_q3_sched_c18": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1977:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1979:    "real_benchmark_q3_sched_c5-10-18-25": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1981:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1983:    "real_benchmark_q3_sched_c10-15-20-25": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1985:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1987:    "real_benchmark_q3_sched_c10-18-32": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1989:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1992:    "samtext_lv3_q3_vlm_global": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1996:    "real_benchmark_q3_vlm_global": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:1998:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:2001:    "real_benchmark_pho_budget": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:2003:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:2005:    "real_benchmark_pho_confidence": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:2007:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:2009:    "real_benchmark_pho_consistency": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:2011:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:2013:    "real_benchmark_pho_tsmadaptive": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:2015:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:2017:    "real_benchmark_pho_tsmgated": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:2019:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:2021:    "real_benchmark_pho_correct1020": (
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:2023:        "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:2028:metadata_text = {
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:2042:    for key, (image_root, json_file) in _PREDEFINED_SPLITS_TEXT.items():
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/builtin.py:2046:            metadata_text,

exec
/bin/bash -lc 'rg -n "dataset_name|gt_path|dataset_test.zip|real_benchmark_jul|real_benchmark_oct|samtext_lv|real_benchmark|EVAL_DETAILS_DIR|summary.csv" /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation | head -500' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 28ms:
   240	
   241	
   242	def setup(args):
   243	    """
   244	    Create configs and perform basic setups.
   245	    """
   246	    cfg = get_cfg()
   247	    cfg.merge_from_file(args.config_file)
   248	    cfg.merge_from_list(args.opts)
   249	    cfg.freeze()
   250	    default_setup(cfg, args)
   251	
   252	    rank = comm.get_rank()
   253	    setup_logger(cfg.OUTPUT_DIR, distributed_rank=rank, name="adet")
   254	
   255	    return cfg
   256	
   257	
   258	def main(args):
   259	    cfg = setup(args)
   260	
   261	    if args.eval_only:
   262	        model = Trainer.build_model(cfg)
   263	        AdetCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
   264	            cfg.MODEL.WEIGHTS, resume=args.resume
   265	        )
   266	        res = Trainer.test(cfg, model) # d2 defaults.py
   267	        if comm.is_main_process():
   268	            verify_results(cfg, res)
   269	        if cfg.TEST.AUG.ENABLED:
   270	            res.update(Trainer.test_with_TTA(cfg, model))
   271	        return res
   272	
   273	    """
   274	    If you'd like to do anything fancier than the standard training logic,
   275	    consider writing your own training loop or subclassing the trainer.
   276	    """
   277	    trainer = Trainer(cfg)
   278	    trainer.resume_or_load(resume=args.resume)
   279	    if cfg.TEST.AUG.ENABLED:
   280	        trainer.register_hooks(
   281	            [hooks.EvalHook(0, lambda: trainer.test_with_TTA(cfg, trainer.model))]
   282	        )
   283	    return trainer.train()
   284	
   285	
   286	if __name__ == "__main__":
   287	    args = default_argument_parser().parse_args()
   288	    print("Command Line Args:", args)
   289	    launch(
   290	        main,
   291	        args.num_gpus,
   292	        num_machines=args.num_machines,
   293	        machine_rank=args.machine_rank,
   294	        dist_url=args.dist_url,
   295	        args=(args,),
   296	    )
   230	        main,
   231	        args.num_gpus,
   232	        num_machines=args.num_machines,
   233	        machine_rank=args.machine_rank,
   234	        dist_url=args.dist_url,
   235	        args=(args,),
   236	    )

 succeeded in 8ms:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:33:    def __init__(self, dataset_name, cfg, distributed, output_dir=None):
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:41:        self._metadata = MetadataCatalog.get(dataset_name)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:44:                f"json_file was not found in MetaDataCatalog for '{dataset_name}'."
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:59:        self.dataset_name = dataset_name
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:60:        # use dataset_name to decide eval_gt_path
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:63:        if "totaltext" in dataset_name:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:64:            self._text_eval_gt_path = "datasets/evaluation/gt_totaltext.zip"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:66:            self.dataset_name = "totaltext"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:67:        elif "ctw1500" in dataset_name:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:68:            self._text_eval_gt_path = "datasets/evaluation/gt_ctw1500.zip"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:70:            self.dataset_name = "ctw1500"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:71:        elif "icdar2015" in dataset_name:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:72:            self._text_eval_gt_path = "datasets/evaluation/gt_icdar2015.zip"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:74:            self.dataset_name = "icdar2015"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:75:        elif "custom" in dataset_name:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:76:            self._text_eval_gt_path = "datasets/evaluation/gt_custom.zip"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:78:        elif "sam_text_test" in dataset_name:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:79:            self._text_eval_gt_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:81:        elif "real_benchmark" in dataset_name:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:82:            self._text_eval_gt_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_oct/dataset_test.zip"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:84:        elif "samtext" in dataset_name:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:85:            self._text_eval_gt_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:147:                    if "icdar2015" in self.dataset_name and float(score) < 0.45:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:165:        if "totaltext" in self.dataset_name:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:181:        elif "ctw1500" in self.dataset_name:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:193:        elif "icdar2015" in self.dataset_name:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:227:        # elif ("sam_text_test" in self.dataset_name or \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:228:        #       "samtext" in self.dataset_name or \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:229:        #       "real_benchmark" in self.dataset_name) and \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:231:        #     self._logger.info(f"Loading FULL lexicon for {self.dataset_name} (EVAL_TYPE: {self.lexicon_type})")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:248:        elif ("sam_text_test" in self.dataset_name or \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:249:              "samtext" in self.dataset_name) and self.lexicon_type == 1:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:250:            #   "real_benchmark" in self.dataset_name) and \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:252:            self._logger.info(f"Loading FULL lexicon for {self.dataset_name} (EVAL_TYPE: {self.lexicon_type})")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:254:            # real_benchmark (Oct) lexicon for samtext datasets (leftover hack, PORTING.md §6),
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:282:                self._logger.warning(f"Full lexicon/pair file not found for {self.dataset_name} at {lexicon_path} or {pair_list_path}")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:283:        elif ("real_benchmark" in self.dataset_name) and \
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:285:            self._logger.info(f"Loading FULL lexicon for {self.dataset_name} (EVAL_TYPE: {self.lexicon_type})")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:288:            # Generic-E2E == None-E2E on every real_benchmark eval run on this machine
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:290:            lexicon_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_oct/real_benchmark_lexicon.txt"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:291:            pair_list_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_oct/real_benchmark_pair_list.txt"
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:316:                self._logger.warning(f"Full lexicon/pair file not found for {self.dataset_name} at {lexicon_path} or {pair_list_path}")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:337:            if "icdar2015" in self.dataset_name:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:379:                if not "icdar2015" in self.dataset_name:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:387:                if "icdar2015" in self.dataset_name:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:394:                    if "icdar2015" in self.dataset_name:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:403:                    if "icdar2015" in self.dataset_name:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:415:        if "icdar2015" in self.dataset_name:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:441:    def evaluate_with_official_code(self, result_path, gt_path, details_dir_suffix=None):
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:447:            gt_path: Path to ground truth zip file
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:448:            details_dir_suffix: Optional suffix to append to EVAL_DETAILS_DIR for saving details
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:450:        # Save original EVAL_DETAILS_DIR if it exists
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:451:        original_details_dir = os.environ.get("EVAL_DETAILS_DIR")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:453:        # If details_dir_suffix is provided and EVAL_DETAILS_DIR is set, append suffix
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:455:            os.environ["EVAL_DETAILS_DIR"] = os.path.join(original_details_dir, details_dir_suffix)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:458:            if "icdar2015" in self.dataset_name:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:459:                return text_eval_script_ic15.text_eval_main_ic15(det_file=result_path, gt_file=gt_path, is_word_spotting=self._word_spotting)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:461:                return text_eval_script.text_eval_main(det_file=result_path, gt_file=gt_path, is_word_spotting=self._word_spotting)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:463:            # Restore original EVAL_DETAILS_DIR
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:465:                os.environ["EVAL_DETAILS_DIR"] = original_details_dir
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:466:            elif "EVAL_DETAILS_DIR" in os.environ:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:467:                del os.environ["EVAL_DETAILS_DIR"]
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:493:        if not self._text_eval_gt_path:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:499:        text_result = self.evaluate_with_official_code(result_path, self._text_eval_gt_path, details_dir_suffix="non_lexicon")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:503:        text_result_full = self.evaluate_with_official_code(result_path_full, self._text_eval_gt_path, details_dir_suffix="lexicon")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py:57:    dd = os.getenv("EVAL_DETAILS_DIR")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py:60:        # If EVAL_DETAILS_DIR is set, enable saving (unless explicitly disabled via EVAL_SAVE_DETAILS)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py:63:    # If EVAL_DETAILS_DIR is set, EVAL_SAVE_DETAILS will only override if it's explicitly False
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py:68:    # If EVAL_SAVE_DETAILS was not set but EVAL_DETAILS_DIR was, SAVE_DETAILS is already True from above
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py:640:        csv_path = os.path.join(DETAILS_DIR, "summary.csv")
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/lexicon_procesor.py:64:        self.is_full_lex_dataset = "totaltext" in dataset or "ctw1500" in dataset or "sam_text_test" in dataset or "samtext" in dataset or "real_benchmark" in dataset
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/lexicon_procesor.py:126:        elif "real_benchmark" in dataset:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/lexicon_procesor.py:128:            g_lexicon_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/real_benchmark_lexicon.txt"
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/lexicon_procesor.py:129:            g_pairlist_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/real_benchmark_pair_list.txt"
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py:57:    dd = os.getenv("EVAL_DETAILS_DIR")
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py:60:        # If EVAL_DETAILS_DIR is set, enable saving (unless explicitly disabled via EVAL_SAVE_DETAILS)
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py:63:    # If EVAL_DETAILS_DIR is set, EVAL_SAVE_DETAILS will only override if it's explicitly False
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py:68:    # If EVAL_SAVE_DETAILS was not set but EVAL_DETAILS_DIR was, SAVE_DETAILS is already True from above
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py:641:        csv_path = os.path.join(DETAILS_DIR, "summary.csv")
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_evaluation.py:35:    def __init__(self, dataset_name, cfg, distributed, output_dir=None):
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_evaluation.py:43:        self._metadata = MetadataCatalog.get(dataset_name)
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_evaluation.py:46:                f"json_file was not found in MetaDataCatalog for '{dataset_name}'."
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_evaluation.py:57:        self._lexicon_matcher = LexiconMatcher(dataset_name, cfg.TEST.LEXICON_TYPE, cfg.TEST.USE_LEXICON, 
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_evaluation.py:66:        # use dataset_name to decide eval_gt_path
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_evaluation.py:67:        if "totaltext" in dataset_name:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_evaluation.py:68:            self._text_eval_gt_path = "datasets/evaluation/gt_totaltext.zip"
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_evaluation.py:70:        elif "ctw1500" in dataset_name:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_evaluation.py:71:            self._text_eval_gt_path = "datasets/evaluation/gt_ctw1500.zip"
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_evaluation.py:73:        elif "icdar2015" in dataset_name:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_evaluation.py:74:            self._text_eval_gt_path = "datasets/evaluation/gt_icdar2015.zip"
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_evaluation.py:76:        elif "sam_text_test" in dataset_name:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_evaluation.py:77:            self._text_eval_gt_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip"
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_evaluation.py:79:        elif "real_benchmark" in dataset_name:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_evaluation.py:80:            self._text_eval_gt_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_test.zip"
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_evaluation.py:82:        elif "samtext" in dataset_name:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_evaluation.py:83:            self._text_eval_gt_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip"
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_evaluation.py:86:            self._text_eval_gt_path = ""
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_evaluation.py:209:    def evaluate_with_official_code(self, result_path, gt_path):
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_evaluation.py:210:        return text_eval_script.text_eval_main(det_file=result_path, gt_file=gt_path, is_word_spotting=self._word_spotting)
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_evaluation.py:238:        if not self._text_eval_gt_path:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_evaluation.py:244:        text_result = self.evaluate_with_official_code(result_path, self._text_eval_gt_path)

codex
The launcher’s runtime registration does select the intended GT families in both evaluator implementations, and its config/weight overrides match the documented `--eval-only` command. A more consequential area is emerging in analysis: result comparison validates some unit fields but omits other attribution data from the comparison record, while instance completeness and charset filtering are not yet demonstrated. I’m quantifying those against the actual annotations and evaluator detail format now.
exec
/bin/bash -lc "nl -ba /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py | sed -n '1,120p;240,430p;560,690p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	#!/usr/bin/env python
     2	# -*- coding: utf-8 -*-
     3	# encoding=utf8
     4	from collections import namedtuple
     5	from adet.evaluation import rrc_evaluation_funcs
     6	import importlib
     7	import sys
     8	
     9	import math 
    10	
    11	from rapidfuzz import string_metric
    12	
    13	import os, json, csv
    14	
    15	WORD_SPOTTING =True
    16	def evaluation_imports():
    17	    """
    18	    evaluation_imports: Dictionary ( key = module name , value = alias  )  with python modules used in the evaluation. 
    19	    """      
    20	    return {
    21	            'Polygon':'plg',
    22	            'numpy':'np'
    23	            }
    24	
    25	def _env_bool(name, default):
    26	    v = os.getenv(name)
    27	    if v is None: return default
    28	    return v.strip().lower() in ("1","true","yes","y","on")
    29	
    30	def default_evaluation_params():
    31	    """
    32	    default_evaluation_params: Default parameters to use for the validation and evaluation.
    33	    """
    34	    global WORD_SPOTTING          
    35	    params = {
    36	            'IOU_CONSTRAINT' :0.5,
    37	            'AREA_PRECISION_CONSTRAINT' :0.5,
    38	            'WORD_SPOTTING' :WORD_SPOTTING,
    39	            'MIN_LENGTH_CARE_WORD' :3,
    40	            # 'GT_SAMPLE_NAME_2_ID':'([0-9]+).txt',
    41	            # 'DET_SAMPLE_NAME_2_ID':'([0-9]+).txt',
    42	            # 'GT_SAMPLE_NAME_2_ID': r'(sa_\d+_crop_\d+)\.txt',
    43	            # 'DET_SAMPLE_NAME_2_ID': r'(sa_\d+_crop_\d+)\.txt',
    44	            'GT_SAMPLE_NAME_2_ID': r'(.+)\.txt',  # Captures everything before .txt
    45	            'DET_SAMPLE_NAME_2_ID': r'(.+)\.txt', # Captures everything before .txt
    46	            'LTRB':False, #LTRB:2points(left,top,right,bottom) or 4 points(x1,y1,x2,y2,x3,y3,x4,y4)
    47	            'CRLF':False, # Lines are delimited by Windows CRLF format
    48	            'CONFIDENCES':False, #Detections must include confidence value. MAP and MAR will be calculated,
    49	            'SPECIAL_CHARACTERS':str('!?.:,*"()·[]/\''),
    50	            'ONLY_REMOVE_FIRST_LAST_CHARACTER' : True,
    51	            'SAVE_DETAILS': False,
    52	            'DETAILS_DIR': "eval_details",
    53	            'INCLUDE_MATCHES_IN_OUTPUT': False,
    54	            'NEAR_MISS_MIN_IOU': 0.30,
    55	            'NEAR_MISS_TOPK': 3
    56	        }
    57	    dd = os.getenv("EVAL_DETAILS_DIR")
    58	    if dd:
    59	        params["DETAILS_DIR"] = dd
    60	        # If EVAL_DETAILS_DIR is set, enable saving (unless explicitly disabled via EVAL_SAVE_DETAILS)
    61	        params["SAVE_DETAILS"] = True
    62	    # Check EVAL_SAVE_DETAILS - it can enable saving or override the default
    63	    # If EVAL_DETAILS_DIR is set, EVAL_SAVE_DETAILS will only override if it's explicitly False
    64	    eval_save_env = os.getenv("EVAL_SAVE_DETAILS")
    65	    if eval_save_env is not None:
    66	        # EVAL_SAVE_DETAILS was explicitly set, use it
    67	        params["SAVE_DETAILS"] = _env_bool("EVAL_SAVE_DETAILS", params["SAVE_DETAILS"])
    68	    # If EVAL_SAVE_DETAILS was not set but EVAL_DETAILS_DIR was, SAVE_DETAILS is already True from above
    69	    params["INCLUDE_MATCHES_IN_OUTPUT"] = _env_bool(
    70	        "EVAL_INCLUDE_MATCHES", params["INCLUDE_MATCHES_IN_OUTPUT"]
    71	    )
    72	    v = os.getenv("EVAL_NEAR_MISS_MIN_IOU")
    73	    if v:
    74	        params["NEAR_MISS_MIN_IOU"] = float(v)
    75	    v = os.getenv("EVAL_NEAR_MISS_TOPK")
    76	    if v:
    77	        params["NEAR_MISS_TOPK"] = int(v)
    78	    return params
    79	
    80	def validate_data(gtFilePath, submFilePath, evaluationParams):
    81	    """
    82	    Method validate_data: validates that all files in the results folder are correct (have the correct name contents).
    83	                            Validates also that there are no missing files in the folder.
    84	                            If some error detected, the method raises the error
    85	    """
    86	    gt = rrc_evaluation_funcs.load_zip_file(gtFilePath, evaluationParams['GT_SAMPLE_NAME_2_ID'])
    87	    
    88	    subm = rrc_evaluation_funcs.load_zip_file(submFilePath, evaluationParams['DET_SAMPLE_NAME_2_ID'], True)
    89	
    90	    #Validate format of GroundTruth
    91	    for k in gt:
    92	        rrc_evaluation_funcs.validate_lines_in_file_gt(k,gt[k],evaluationParams['CRLF'],evaluationParams['LTRB'],True)
    93	        # pass
    94	
    95	    #Validate format of results
    96	    for k in subm:
    97	        if (k in gt) == False :
    98	            raise Exception("The sample %s not present in GT" %k)
    99	        
   100	        rrc_evaluation_funcs.validate_lines_in_file(k,subm[k],evaluationParams['CRLF'],evaluationParams['LTRB'],True,evaluationParams['CONFIDENCES'])
   101	
   102	    
   103	def evaluate_method(gtFilePath, submFilePath, evaluationParams):
   104	    """
   105	    Method evaluate_method: evaluate method and returns the results
   106	        Results. Dictionary with the following values:
   107	        - method (required)  Global method metrics. Ex: { 'Precision':0.8,'Recall':0.9 }
   108	        - samples (optional) Per sample metrics. Ex: {'sample1' : { 'Precision':0.8,'Recall':0.9 } , 'sample2' : { 'Precision':0.8,'Recall':0.9 }
   109	    """  
   110	    for module,alias in evaluation_imports().items():
   111	        globals()[alias] = importlib.import_module(module)
   112	    # breakpoint()
   113	    # config for saving
   114	    SAVE_DETAILS = evaluationParams.get('SAVE_DETAILS', False)
   115	    DETAILS_DIR = evaluationParams.get('DETAILS_DIR', None)
   116	    INCLUDE_MATCHES_IN_OUTPUT = evaluationParams.get('INCLUDE_MATCHES_IN_OUTPUT', False)
   117	    NEAR_MISS_MIN_IOU = float(evaluationParams.get('NEAR_MISS_MIN_IOU', 0.30))
   118	    IOU_THR = float(evaluationParams['IOU_CONSTRAINT'])
   119	    if SAVE_DETAILS and DETAILS_DIR:
   120	        os.makedirs(DETAILS_DIR, exist_ok=True)
   240	            transcription = transcription.replace(character,' ')
   241	        
   242	        transcription = transcription.strip()
   243	        
   244	        if len(transcription) != len(transcription.replace(" ","")) :
   245	            return False;
   246	        
   247	        if len(transcription) < evaluationParams['MIN_LENGTH_CARE_WORD']:
   248	            return False;
   249	        
   250	        notAllowed = str("×÷·");
   251	        
   252	        range1 = [ ord(u'a'), ord(u'z') ]
   253	        range2 = [ ord(u'A'), ord(u'Z') ]
   254	        range3 = [ ord(u'À'), ord(u'ƿ') ]
   255	        range4 = [ ord(u'Ǆ'), ord(u'ɿ') ]
   256	        range5 = [ ord(u'Ά'), ord(u'Ͽ') ]
   257	        range6 = [ ord(u'-'), ord(u'-') ]
   258	        
   259	        for char in transcription :
   260	            charCode = ord(char)
   261	            if(notAllowed.find(char) != -1):
   262	                return False
   263	            
   264	            valid = ( charCode>=range1[0] and charCode<=range1[1] ) or ( charCode>=range2[0] and charCode<=range2[1] ) or ( charCode>=range3[0] and charCode<=range3[1] ) or ( charCode>=range4[0] and charCode<=range4[1] ) or ( charCode>=range5[0] and charCode<=range5[1] ) or ( charCode>=range6[0] and charCode<=range6[1] )
   265	            if valid == False:
   266	                return False
   267	        
   268	        return True
   269	    
   270	    def include_in_dictionary_transcription(transcription):
   271	        """
   272	        Function applied to the Ground Truth transcriptions used in Word Spotting. It removes special characters or terminations
   273	        """
   274	        #special case 's at final
   275	        if transcription[len(transcription)-2:]=="'s" or transcription[len(transcription)-2:]=="'S":
   276	            transcription = transcription[0:len(transcription)-2]
   277	        
   278	        #hypens at init or final of the word
   279	        transcription = transcription.strip('-');            
   280	        
   281	        specialCharacters = str("'!?.:,*\"()·[]/");
   282	        for character in specialCharacters:
   283	            transcription = transcription.replace(character,' ')
   284	        
   285	        transcription = transcription.strip()
   286	        
   287	        return transcription
   288	    
   289	    perSampleMetrics = {}
   290	    
   291	    matchedSum = 0
   292	    det_only_matchedSum = 0
   293	
   294	    Rectangle = namedtuple('Rectangle', 'xmin ymin xmax ymax')
   295	    
   296	    gt = rrc_evaluation_funcs.load_zip_file(gtFilePath,evaluationParams['GT_SAMPLE_NAME_2_ID'])
   297	    subm = rrc_evaluation_funcs.load_zip_file(submFilePath,evaluationParams['DET_SAMPLE_NAME_2_ID'],True)
   298	   
   299	    numGlobalCareGt = 0;
   300	    numGlobalCareDet = 0;
   301	    det_only_numGlobalCareGt = 0;
   302	    det_only_numGlobalCareDet = 0;
   303	   
   304	    arrGlobalConfidences = [];
   305	    arrGlobalMatches = [];
   306	
   307	    # Overall lists to store per-instance and per-image NED averages
   308	    all_ned_values = []        # To store all NED values from all instances
   309	    per_image_ned_averages = []  # To store per-image average NED
   310	
   311	
   312	    for resFile in gt:
   313	        # print('resgt', resFile)
   314	        gtFile = rrc_evaluation_funcs.decode_utf8(gt[resFile])
   315	        if (gtFile is None) :
   316	            raise Exception("The file %s is not UTF-8" %resFile)        
   317	
   318	        recall = 0
   319	        precision = 0
   320	        hmean = 0    
   321	        detCorrect = 0
   322	        detOnlyCorrect = 0
   323	        iouMat = np.empty([1,1])
   324	        gtPols = []
   325	        detPols = []
   326	        gtTrans = []
   327	        detTrans = []
   328	        gtPolPoints = []
   329	        detPolPoints = []  
   330	        gtDontCarePolsNum = [] #Array of Ground Truth Polygons' keys marked as don't Care
   331	        det_only_gtDontCarePolsNum = []
   332	        detDontCarePolsNum = [] #Array of Detected Polygons' matched with a don't Care GT
   333	        det_only_detDontCarePolsNum = []
   334	        detMatchedNums = []
   335	        pairs = []
   336	        
   337	        arrSampleConfidences = []
   338	        arrSampleMatch = []
   339	        sampleAP = 0
   340	        
   341	
   342	        ned_values_per_image = []
   343	        
   344	        # New collectors for details
   345	        match_records = []         # per-pair details for IoU-qualified matches
   346	        near_miss_records = []     # optional hints for FNs
   347	        det_conf_by_idx = {}       # det index -> confidence (if provided)
   348	
   349	        pointsList,_,transcriptionsList = rrc_evaluation_funcs.get_tl_line_values_from_file_contents(gtFile,evaluationParams['CRLF'],evaluationParams['LTRB'],True,False)
   350	
   351	        for n in range(len(pointsList)):
   352	            points = pointsList[n]
   353	            transcription = transcriptionsList[n]
   354	            det_only_dontCare = dontCare = transcription == "###" # ctw1500 and total_text gt have been modified to the same format.
   355	            if evaluationParams['LTRB']:
   356	                gtRect = Rectangle(*points)
   357	                gtPol = rectangle_to_polygon(gtRect)
   358	            else:
   359	                gtPol = polygon_from_points(points)
   360	            gtPols.append(gtPol)
   361	            gtPolPoints.append(points)
   362	
   363	            #On word spotting we will filter some transcriptions with special characters
   364	            if evaluationParams['WORD_SPOTTING'] :
   365	                if dontCare == False : 
   366	                    if include_in_dictionary(transcription) == False : 
   367	                        dontCare = True
   368	                    else:
   369	                        transcription = include_in_dictionary_transcription(transcription)
   370	
   371	            gtTrans.append(transcription)
   372	            if dontCare:
   373	                gtDontCarePolsNum.append( len(gtPols)-1 ) 
   374	            if det_only_dontCare:
   375	                det_only_gtDontCarePolsNum.append( len(gtPols)-1 ) 
   376	
   377	        
   378	        if resFile in subm:
   379	            
   380	            detFile = rrc_evaluation_funcs.decode_utf8(subm[resFile]) 
   381	                    
   382	            pointsList,confidencesList,transcriptionsList = rrc_evaluation_funcs.get_tl_line_values_from_file_contents_det(detFile,evaluationParams['CRLF'],evaluationParams['LTRB'],True,evaluationParams['CONFIDENCES'])
   383	            
   384	            for n in range(len(pointsList)):
   385	                points = pointsList[n]
   386	                transcription = transcriptionsList[n]
   387	                
   388	                if evaluationParams['LTRB']:
   389	                    detRect = Rectangle(*points)
   390	                    detPol = rectangle_to_polygon(detRect)
   391	                else:                    
   392	                    detPol = polygon_from_points(points)
   393	                detPols.append(detPol)
   394	                detPolPoints.append(points)
   395	                detTrans.append(transcription)
   396	                # store confidence if present
   397	                if confidencesList is not None and len(confidencesList) > n:
   398	                    try:
   399	                        det_conf_by_idx[len(detPols)-1] = float(confidencesList[n])
   400	                    except Exception:
   401	                        det_conf_by_idx[len(detPols)-1] = None
   402	
   403	                if len(gtDontCarePolsNum)>0 :
   404	                    for dontCarePol in gtDontCarePolsNum:
   405	                        dontCarePol = gtPols[dontCarePol]
   406	                        intersected_area = get_intersection(dontCarePol,detPol)
   407	                        pdDimensions = detPol.area()
   408	                        precision = 0 if pdDimensions == 0 else intersected_area / pdDimensions
   409	                        if (precision > evaluationParams['AREA_PRECISION_CONSTRAINT'] ):
   410	                            detDontCarePolsNum.append( len(detPols)-1 )
   411	                            break
   412	
   413	                if len(det_only_gtDontCarePolsNum)>0 :
   414	                    for dontCarePol in det_only_gtDontCarePolsNum:
   415	                        dontCarePol = gtPols[dontCarePol]
   416	                        intersected_area = get_intersection(dontCarePol,detPol)
   417	                        pdDimensions = detPol.area()
   418	                        precision = 0 if pdDimensions == 0 else intersected_area / pdDimensions
   419	                        if (precision > evaluationParams['AREA_PRECISION_CONSTRAINT'] ):
   420	                            det_only_detDontCarePolsNum.append( len(detPols)-1 )
   421	                            break
   422	                                 
   423	            
   424	            if len(gtPols)>0 and len(detPols)>0:
   425	                #Calculate IoU and precision matrixs
   426	                outputShape=[len(gtPols),len(detPols)]
   427	                iouMat = np.empty(outputShape)
   428	                gtRectMat = np.zeros(len(gtPols),np.int8)
   429	                detRectMat = np.zeros(len(detPols),np.int8)
   430	                det_only_gtRectMat = np.zeros(len(gtPols),np.int8)
   560	            if (j not in detDontCarePolsNum) and (j not in matched_det_idxs)
   561	        ]
   562	        # near-miss suggestions for each FN (best IoU(s) below threshold)
   563	        if len(unmatched_gt) and len(detPols):
   564	            for u in unmatched_gt:
   565	                gi = u["gt_idx"]
   566	                ious = iouMat[gi] if iouMat.size else []
   567	                if len(ious):
   568	                    cand = [
   569	                        (int(di), float(ious[di]))
   570	                        for di in range(len(detPols))
   571	                        if di not in detDontCarePolsNum and ious[di] < IOU_THR and ious[di] >= NEAR_MISS_MIN_IOU
   572	                    ]
   573	                    cand.sort(key=lambda x: x[1], reverse=True)
   574	                    for di, iouv in cand[: int(evaluationParams.get('NEAR_MISS_TOPK', 3)) ]:
   575	                            near_miss_records.append({
   576	                                "gt_idx": gi,
   577	                                "det_idx": di,
   578	                                "iou": iouv,
   579	                                "gt_text": gtTrans[gi],
   580	                                "det_text": detTrans[di],
   581	                                "gt_points": gtPolPoints[gi],
   582	                                "det_points": detPolPoints[di],
   583	                                "det_confidence": det_conf_by_idx.get(di, None)
   584	                            })
   585	
   586	        if SAVE_DETAILS and DETAILS_DIR:
   587	            sample_detail = {
   588	                "sample_id": resFile,
   589	                "metrics": {
   590	                    "precision": precision, "recall": recall, "hmean": hmean,
   591	                    "det_only_precision": det_only_precision, "det_only_recall": det_only_recall, "det_only_hmean": det_only_hmean,
   592	                    "avg_ned": avg_ned_current_image,
   593	                    "num_gt_care": numGtCare, "num_det_care": numDetCare,
   594	                    "det_correct": detCorrect, "det_only_correct": detOnlyCorrect
   595	                },
   596	                "matches": match_records,
   597	                "unmatched_gt": unmatched_gt,
   598	                "unmatched_det": unmatched_det,
   599	                "near_misses": near_miss_records
   600	            }
   601	            base_id = os.path.splitext(os.path.basename(resFile))[0]
   602	            out_path = os.path.join(DETAILS_DIR, f"{base_id}.json")
   603	            with open(out_path, "w", encoding="utf-8") as f:
   604	                json.dump(sample_detail, f, ensure_ascii=False, indent=2)
   605	        # optionally attach matches to return blob (can be huge)
   606	        if INCLUDE_MATCHES_IN_OUTPUT:
   607	            perSampleMetrics[resFile]["matches"] = match_records
   608	            perSampleMetrics[resFile]["unmatched_gt"] = unmatched_gt
   609	            perSampleMetrics[resFile]["unmatched_det"] = unmatched_det
   610	            perSampleMetrics[resFile]["near_misses"] = near_miss_records
   611	
   612	        # add one summary row
   613	        rows_for_csv.append([resFile, precision, recall, hmean, det_only_precision, det_only_recall, det_only_hmean, avg_ned_current_image, numGtCare, numDetCare, detCorrect, detOnlyCorrect])
   614	    
   615	    methodRecall = 0 if numGlobalCareGt == 0 else float(matchedSum)/numGlobalCareGt
   616	    methodPrecision = 0 if numGlobalCareDet == 0 else float(matchedSum)/numGlobalCareDet
   617	    methodHmean = 0 if methodRecall + methodPrecision==0 else 2* methodRecall * methodPrecision / (methodRecall + methodPrecision)
   618	
   619	    det_only_methodRecall = 0 if det_only_numGlobalCareGt == 0 else float(det_only_matchedSum)/det_only_numGlobalCareGt
   620	    det_only_methodPrecision = 0 if det_only_numGlobalCareDet == 0 else float(det_only_matchedSum)/det_only_numGlobalCareDet
   621	    det_only_methodHmean = 0 if det_only_methodRecall + det_only_methodPrecision==0 else 2* det_only_methodRecall * det_only_methodPrecision / (det_only_methodRecall + det_only_methodPrecision)
   622	
   623	    
   624	    methodMetrics = r"E2E_RESULTS: precision: {}, recall: {}, hmean: {}".format(methodPrecision, methodRecall, methodHmean)
   625	    det_only_methodMetrics = r"DETECTION_ONLY_RESULTS: precision: {}, recall: {}, hmean: {}".format(det_only_methodPrecision, det_only_methodRecall, det_only_methodHmean)
   626	    
   627	    # Compute overall NED averages after processing ALL images
   628	    overall_avg_ned = (sum(all_ned_values) / len(all_ned_values)) if all_ned_values else 0.0
   629	    overall_per_image_avg_ned = (sum(per_image_ned_averages) / len(per_image_ned_averages)) if per_image_ned_averages else 0.0
   630	
   631	
   632	    resDict = {'calculated':True,'Message':'','e2e_method': methodMetrics,'det_only_method': det_only_methodMetrics,'per_sample': perSampleMetrics}
   633	
   634	    # Add the new metrics here
   635	    resDict['overall_avg_ned'] = overall_avg_ned
   636	    resDict['overall_per_image_avg_ned'] = overall_per_image_avg_ned
   637	    
   638	    if SAVE_DETAILS and DETAILS_DIR:
   639	        resDict['details_dir'] = DETAILS_DIR
   640	        # write summary CSV
   641	        csv_path = os.path.join(DETAILS_DIR, "summary.csv")
   642	        write_header = not os.path.exists(csv_path)
   643	        with open(csv_path, "w", newline="", encoding="utf-8") as cf:
   644	            w = csv.writer(cf)
   645	            if write_header:
   646	                w.writerow(["sample","precision","recall","hmean","det_only_precision","det_only_recall","det_only_hmean","avg_ned","num_gt_care","num_det_care","detCorrect","detOnlyCorrect"])
   647	            w.writerows(rows_for_csv)
   648	    
   649	    return resDict;
   650	
   651	def text_eval_main(det_file, gt_file, is_word_spotting):
   652	    global WORD_SPOTTING
   653	    WORD_SPOTTING = is_word_spotting
   654	    return rrc_evaluation_funcs.main_evaluation(None,det_file, gt_file, default_evaluation_params,validate_data,evaluate_method)

exec
/bin/bash -lc "nl -ba /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py | sed -n '1,120p;240,430p;560,690p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	#!/usr/bin/env python
     2	# -*- coding: utf-8 -*-
     3	# encoding=utf8
     4	from collections import namedtuple
     5	from adet.evaluation import rrc_evaluation_funcs
     6	import importlib
     7	import sys
     8	
     9	import math 
    10	
    11	from rapidfuzz import string_metric
    12	
    13	import os, json, csv
    14	
    15	WORD_SPOTTING =True
    16	def evaluation_imports():
    17	    """
    18	    evaluation_imports: Dictionary ( key = module name , value = alias  )  with python modules used in the evaluation. 
    19	    """      
    20	    return {
    21	            'Polygon':'plg',
    22	            'numpy':'np'
    23	            }
    24	
    25	def _env_bool(name, default):
    26	    v = os.getenv(name)
    27	    if v is None: return default
    28	    return v.strip().lower() in ("1","true","yes","y","on")
    29	
    30	def default_evaluation_params():
    31	    """
    32	    default_evaluation_params: Default parameters to use for the validation and evaluation.
    33	    """
    34	    global WORD_SPOTTING          
    35	    params = {
    36	            'IOU_CONSTRAINT' :0.5,
    37	            'AREA_PRECISION_CONSTRAINT' :0.5,
    38	            'WORD_SPOTTING' :WORD_SPOTTING,
    39	            'MIN_LENGTH_CARE_WORD' :3,
    40	            # 'GT_SAMPLE_NAME_2_ID':'([0-9]+).txt',
    41	            # 'DET_SAMPLE_NAME_2_ID':'([0-9]+).txt',
    42	            # 'GT_SAMPLE_NAME_2_ID': r'(sa_\d+_crop_\d+)\.txt',
    43	            # 'DET_SAMPLE_NAME_2_ID': r'(sa_\d+_crop_\d+)\.txt',
    44	            'GT_SAMPLE_NAME_2_ID': r'(.+)\.txt',  # Captures everything before .txt
    45	            'DET_SAMPLE_NAME_2_ID': r'(.+)\.txt', # Captures everything before .txt
    46	            'LTRB':False, #LTRB:2points(left,top,right,bottom) or 4 points(x1,y1,x2,y2,x3,y3,x4,y4)
    47	            'CRLF':False, # Lines are delimited by Windows CRLF format
    48	            'CONFIDENCES':False, #Detections must include confidence value. MAP and MAR will be calculated,
    49	            'SPECIAL_CHARACTERS':str('!?.:,*"()·[]/\''),
    50	            'ONLY_REMOVE_FIRST_LAST_CHARACTER' : True,
    51	            'SAVE_DETAILS': False,
    52	            'DETAILS_DIR': "eval_details",
    53	            'INCLUDE_MATCHES_IN_OUTPUT': False,
    54	            'NEAR_MISS_MIN_IOU': 0.30,
    55	            'NEAR_MISS_TOPK': 3
    56	        }
    57	    dd = os.getenv("EVAL_DETAILS_DIR")
    58	    if dd:
    59	        params["DETAILS_DIR"] = dd
    60	        # If EVAL_DETAILS_DIR is set, enable saving (unless explicitly disabled via EVAL_SAVE_DETAILS)
    61	        params["SAVE_DETAILS"] = True
    62	    # Check EVAL_SAVE_DETAILS - it can enable saving or override the default
    63	    # If EVAL_DETAILS_DIR is set, EVAL_SAVE_DETAILS will only override if it's explicitly False
    64	    eval_save_env = os.getenv("EVAL_SAVE_DETAILS")
    65	    if eval_save_env is not None:
    66	        # EVAL_SAVE_DETAILS was explicitly set, use it
    67	        params["SAVE_DETAILS"] = _env_bool("EVAL_SAVE_DETAILS", params["SAVE_DETAILS"])
    68	    # If EVAL_SAVE_DETAILS was not set but EVAL_DETAILS_DIR was, SAVE_DETAILS is already True from above
    69	    params["INCLUDE_MATCHES_IN_OUTPUT"] = _env_bool(
    70	        "EVAL_INCLUDE_MATCHES", params["INCLUDE_MATCHES_IN_OUTPUT"]
    71	    )
    72	    v = os.getenv("EVAL_NEAR_MISS_MIN_IOU")
    73	    if v:
    74	        params["NEAR_MISS_MIN_IOU"] = float(v)
    75	    v = os.getenv("EVAL_NEAR_MISS_TOPK")
    76	    if v:
    77	        params["NEAR_MISS_TOPK"] = int(v)
    78	    return params
    79	
    80	def validate_data(gtFilePath, submFilePath, evaluationParams):
    81	    """
    82	    Method validate_data: validates that all files in the results folder are correct (have the correct name contents).
    83	                            Validates also that there are no missing files in the folder.
    84	                            If some error detected, the method raises the error
    85	    """
    86	    gt = rrc_evaluation_funcs.load_zip_file(gtFilePath, evaluationParams['GT_SAMPLE_NAME_2_ID'])
    87	    
    88	    subm = rrc_evaluation_funcs.load_zip_file(submFilePath, evaluationParams['DET_SAMPLE_NAME_2_ID'], True)
    89	
    90	    #Validate format of GroundTruth
    91	    for k in gt:
    92	        rrc_evaluation_funcs.validate_lines_in_file_gt(k,gt[k],evaluationParams['CRLF'],evaluationParams['LTRB'],True)
    93	
    94	    #Validate format of results
    95	    for k in subm:
    96	        if (k in gt) == False :
    97	            raise Exception("The sample %s not present in GT" %k)
    98	        
    99	        rrc_evaluation_funcs.validate_lines_in_file(k,subm[k],evaluationParams['CRLF'],evaluationParams['LTRB'],True,evaluationParams['CONFIDENCES'])
   100	
   101	    
   102	def evaluate_method(gtFilePath, submFilePath, evaluationParams):
   103	    """
   104	    Method evaluate_method: evaluate method and returns the results
   105	        Results. Dictionary with the following values:
   106	        - method (required)  Global method metrics. Ex: { 'Precision':0.8,'Recall':0.9 }
   107	        - samples (optional) Per sample metrics. Ex: {'sample1' : { 'Precision':0.8,'Recall':0.9 } , 'sample2' : { 'Precision':0.8,'Recall':0.9 }
   108	    """  
   109	    for module,alias in evaluation_imports().items():
   110	        globals()[alias] = importlib.import_module(module)
   111	    # breakpoint()
   112	    # config for saving
   113	    SAVE_DETAILS = evaluationParams.get('SAVE_DETAILS', False)
   114	    DETAILS_DIR = evaluationParams.get('DETAILS_DIR', None)
   115	    INCLUDE_MATCHES_IN_OUTPUT = evaluationParams.get('INCLUDE_MATCHES_IN_OUTPUT', False)
   116	    NEAR_MISS_MIN_IOU = float(evaluationParams.get('NEAR_MISS_MIN_IOU', 0.30))
   117	    IOU_THR = float(evaluationParams['IOU_CONSTRAINT'])
   118	    if SAVE_DETAILS and DETAILS_DIR:
   119	        os.makedirs(DETAILS_DIR, exist_ok=True)
   120	    rows_for_csv = []  # (sample, precision, recall, hmean, det_only_precision, det_only_recall, det_only_hmean, avg_ned, num_gt_care, num_det_care, detCorrect, detOnlyCorrect)
   240	            transcription = transcription.replace(character,' ')
   241	        
   242	        transcription = transcription.strip()
   243	        
   244	        if len(transcription) != len(transcription.replace(" ","")) :
   245	            return False;
   246	        
   247	        if len(transcription) < evaluationParams['MIN_LENGTH_CARE_WORD']:
   248	            return False;
   249	        
   250	        notAllowed = str("×÷·");
   251	        
   252	        range1 = [ ord(u'a'), ord(u'z') ]
   253	        range2 = [ ord(u'A'), ord(u'Z') ]
   254	        range3 = [ ord(u'À'), ord(u'ƿ') ]
   255	        range4 = [ ord(u'Ǆ'), ord(u'ɿ') ]
   256	        range5 = [ ord(u'Ά'), ord(u'Ͽ') ]
   257	        range6 = [ ord(u'-'), ord(u'-') ]
   258	        
   259	        for char in transcription :
   260	            charCode = ord(char)
   261	            if(notAllowed.find(char) != -1):
   262	                return False
   263	            
   264	            valid = ( charCode>=range1[0] and charCode<=range1[1] ) or ( charCode>=range2[0] and charCode<=range2[1] ) or ( charCode>=range3[0] and charCode<=range3[1] ) or ( charCode>=range4[0] and charCode<=range4[1] ) or ( charCode>=range5[0] and charCode<=range5[1] ) or ( charCode>=range6[0] and charCode<=range6[1] )
   265	            if valid == False:
   266	                return False
   267	        
   268	        return True
   269	    
   270	    def include_in_dictionary_transcription(transcription):
   271	        """
   272	        Function applied to the Ground Truth transcriptions used in Word Spotting. It removes special characters or terminations
   273	        """
   274	        #special case 's at final
   275	        if transcription[len(transcription)-2:]=="'s" or transcription[len(transcription)-2:]=="'S":
   276	            transcription = transcription[0:len(transcription)-2]
   277	        
   278	        #hypens at init or final of the word
   279	        transcription = transcription.strip('-');            
   280	        
   281	        specialCharacters = str("'!?.:,*\"()·[]/");
   282	        for character in specialCharacters:
   283	            transcription = transcription.replace(character,' ')
   284	        
   285	        transcription = transcription.strip()
   286	        
   287	        return transcription
   288	    
   289	    perSampleMetrics = {}
   290	    
   291	    matchedSum = 0
   292	    det_only_matchedSum = 0
   293	
   294	    Rectangle = namedtuple('Rectangle', 'xmin ymin xmax ymax')
   295	    
   296	    gt = rrc_evaluation_funcs.load_zip_file(gtFilePath,evaluationParams['GT_SAMPLE_NAME_2_ID'])
   297	    subm = rrc_evaluation_funcs.load_zip_file(submFilePath,evaluationParams['DET_SAMPLE_NAME_2_ID'],True)
   298	   
   299	    numGlobalCareGt = 0;
   300	    numGlobalCareDet = 0;
   301	    det_only_numGlobalCareGt = 0;
   302	    det_only_numGlobalCareDet = 0;
   303	   
   304	    arrGlobalConfidences = [];
   305	    arrGlobalMatches = [];
   306	
   307	    # Overall lists to store per-instance and per-image NED averages
   308	    all_ned_values = []        # To store all NED values from all instances
   309	    per_image_ned_averages = []  # To store per-image average NED
   310	
   311	
   312	    for resFile in gt:
   313	        # print('resgt', resFile)
   314	        gtFile = rrc_evaluation_funcs.decode_utf8(gt[resFile])
   315	        if (gtFile is None) :
   316	            raise Exception("The file %s is not UTF-8" %resFile)        
   317	
   318	        recall = 0
   319	        precision = 0
   320	        hmean = 0    
   321	        detCorrect = 0
   322	        detOnlyCorrect = 0
   323	        iouMat = np.empty([1,1])
   324	        gtPols = []
   325	        detPols = []
   326	        gtTrans = []
   327	        detTrans = []
   328	        gtPolPoints = []
   329	        detPolPoints = []  
   330	        gtDontCarePolsNum = [] #Array of Ground Truth Polygons' keys marked as don't Care
   331	        det_only_gtDontCarePolsNum = []
   332	        detDontCarePolsNum = [] #Array of Detected Polygons' matched with a don't Care GT
   333	        det_only_detDontCarePolsNum = []
   334	        detMatchedNums = []
   335	        pairs = []
   336	        
   337	        arrSampleConfidences = [];
   338	        arrSampleMatch = [];
   339	        sampleAP = 0;
   340	
   341	        ned_values_per_image = []
   342	        
   343	        # New collectors for details
   344	        match_records = []         # per-pair details for IoU-qualified matches
   345	        near_miss_records = []     # optional hints for FNs
   346	        det_conf_by_idx = {}       # det index -> confidence (if provided)
   347	
   348	        pointsList,_,transcriptionsList = rrc_evaluation_funcs.get_tl_line_values_from_file_contents(gtFile,evaluationParams['CRLF'],evaluationParams['LTRB'],True,False)
   349	
   350	        for n in range(len(pointsList)):
   351	            points = pointsList[n]
   352	            transcription = transcriptionsList[n]
   353	            det_only_dontCare = dontCare = transcription == "###" # ctw1500 and total_text gt have been modified to the same format.
   354	            if evaluationParams['LTRB']:
   355	                gtRect = Rectangle(*points)
   356	                gtPol = rectangle_to_polygon(gtRect)
   357	            else:
   358	                gtPol = polygon_from_points(points)
   359	            gtPols.append(gtPol)
   360	            gtPolPoints.append(points)
   361	
   362	            #On word spotting we will filter some transcriptions with special characters
   363	            if evaluationParams['WORD_SPOTTING'] :
   364	                if dontCare == False : 
   365	                    if include_in_dictionary(transcription) == False : 
   366	                        dontCare = True
   367	                    else:
   368	                        transcription = include_in_dictionary_transcription(transcription)
   369	
   370	            gtTrans.append(transcription)
   371	            if dontCare:
   372	                gtDontCarePolsNum.append( len(gtPols)-1 ) 
   373	            if det_only_dontCare:
   374	                det_only_gtDontCarePolsNum.append( len(gtPols)-1 ) 
   375	
   376	        
   377	        if resFile in subm:
   378	            
   379	            detFile = rrc_evaluation_funcs.decode_utf8(subm[resFile]) 
   380	                    
   381	            pointsList,confidencesList,transcriptionsList = rrc_evaluation_funcs.get_tl_line_values_from_file_contents_det(detFile,evaluationParams['CRLF'],evaluationParams['LTRB'],True,evaluationParams['CONFIDENCES'])
   382	            
   383	            for n in range(len(pointsList)):
   384	                points = pointsList[n]
   385	                transcription = transcriptionsList[n]
   386	                
   387	                if evaluationParams['LTRB']:
   388	                    detRect = Rectangle(*points)
   389	                    detPol = rectangle_to_polygon(detRect)
   390	                else:                    
   391	                    detPol = polygon_from_points(points)
   392	                detPols.append(detPol)
   393	                detPolPoints.append(points)
   394	                detTrans.append(transcription)
   395	                # store confidence if present
   396	                if confidencesList is not None and len(confidencesList) > n:
   397	                    try:
   398	                        det_conf_by_idx[len(detPols)-1] = float(confidencesList[n])
   399	                    except Exception:
   400	                        det_conf_by_idx[len(detPols)-1] = None
   401	
   402	                if len(gtDontCarePolsNum)>0 :
   403	                    for dontCarePol in gtDontCarePolsNum:
   404	                        dontCarePol = gtPols[dontCarePol]
   405	                        intersected_area = get_intersection(dontCarePol,detPol)
   406	                        pdDimensions = detPol.area()
   407	                        precision = 0 if pdDimensions == 0 else intersected_area / pdDimensions
   408	                        if (precision > evaluationParams['AREA_PRECISION_CONSTRAINT'] ):
   409	                            detDontCarePolsNum.append( len(detPols)-1 )
   410	                            break
   411	
   412	                if len(det_only_gtDontCarePolsNum)>0 :
   413	                    for dontCarePol in det_only_gtDontCarePolsNum:
   414	                        dontCarePol = gtPols[dontCarePol]
   415	                        intersected_area = get_intersection(dontCarePol,detPol)
   416	                        pdDimensions = detPol.area()
   417	                        precision = 0 if pdDimensions == 0 else intersected_area / pdDimensions
   418	                        if (precision > evaluationParams['AREA_PRECISION_CONSTRAINT'] ):
   419	                            det_only_detDontCarePolsNum.append( len(detPols)-1 )
   420	                            break
   421	                                 
   422	            
   423	            if len(gtPols)>0 and len(detPols)>0:
   424	                #Calculate IoU and precision matrixs
   425	                outputShape=[len(gtPols),len(detPols)]
   426	                iouMat = np.empty(outputShape)
   427	                gtRectMat = np.zeros(len(gtPols),np.int8)
   428	                detRectMat = np.zeros(len(detPols),np.int8)
   429	                det_only_gtRectMat = np.zeros(len(gtPols),np.int8)
   430	                det_only_detRectMat = np.zeros(len(detPols),np.int8)
   560	        ]
   561	        # near-miss suggestions for each FN (best IoU(s) below threshold)
   562	        if len(unmatched_gt) and len(detPols):
   563	            for u in unmatched_gt:
   564	                gi = u["gt_idx"]
   565	                ious = iouMat[gi] if iouMat.size else []
   566	                if len(ious):
   567	                    cand = [
   568	                        (int(di), float(ious[di]))
   569	                        for di in range(len(detPols))
   570	                        if di not in detDontCarePolsNum and ious[di] < IOU_THR and ious[di] >= NEAR_MISS_MIN_IOU
   571	                    ]
   572	                    cand.sort(key=lambda x: x[1], reverse=True)
   573	                    for di, iouv in cand[: int(evaluationParams.get('NEAR_MISS_TOPK', 3)) ]:
   574	                            near_miss_records.append({
   575	                                "gt_idx": gi,
   576	                                "det_idx": di,
   577	                                "iou": iouv,
   578	                                "gt_text": gtTrans[gi],
   579	                                "det_text": detTrans[di],
   580	                                "gt_points": gtPolPoints[gi],
   581	                                "det_points": detPolPoints[di],
   582	                                "det_confidence": det_conf_by_idx.get(di, None)
   583	                            })
   584	
   585	        if SAVE_DETAILS and DETAILS_DIR:
   586	            sample_detail = {
   587	                "sample_id": resFile,
   588	                "metrics": {
   589	                    "precision": precision, "recall": recall, "hmean": hmean,
   590	                    "det_only_precision": det_only_precision, "det_only_recall": det_only_recall, "det_only_hmean": det_only_hmean,
   591	                    "avg_ned": avg_ned_current_image,
   592	                    "num_gt_care": numGtCare, "num_det_care": numDetCare,
   593	                    "det_correct": detCorrect, "det_only_correct": detOnlyCorrect
   594	                },
   595	                "matches": match_records,
   596	                "unmatched_gt": unmatched_gt,
   597	                "unmatched_det": unmatched_det,
   598	                "near_misses": near_miss_records
   599	            }
   600	            base_id = os.path.splitext(os.path.basename(resFile))[0]
   601	            out_path = os.path.join(DETAILS_DIR, f"{base_id}.json")
   602	            with open(out_path, "w", encoding="utf-8") as f:
   603	                json.dump(sample_detail, f, ensure_ascii=False, indent=2)
   604	        # optionally attach matches to return blob (can be huge)
   605	        if INCLUDE_MATCHES_IN_OUTPUT:
   606	            perSampleMetrics[resFile]["matches"] = match_records
   607	            perSampleMetrics[resFile]["unmatched_gt"] = unmatched_gt
   608	            perSampleMetrics[resFile]["unmatched_det"] = unmatched_det
   609	            perSampleMetrics[resFile]["near_misses"] = near_miss_records
   610	
   611	        # add one summary row
   612	        rows_for_csv.append([resFile, precision, recall, hmean, det_only_precision, det_only_recall, det_only_hmean, avg_ned_current_image, numGtCare, numDetCare, detCorrect, detOnlyCorrect])
   613	    
   614	    methodRecall = 0 if numGlobalCareGt == 0 else float(matchedSum)/numGlobalCareGt
   615	    methodPrecision = 0 if numGlobalCareDet == 0 else float(matchedSum)/numGlobalCareDet
   616	    methodHmean = 0 if methodRecall + methodPrecision==0 else 2* methodRecall * methodPrecision / (methodRecall + methodPrecision)
   617	
   618	    det_only_methodRecall = 0 if det_only_numGlobalCareGt == 0 else float(det_only_matchedSum)/det_only_numGlobalCareGt
   619	    det_only_methodPrecision = 0 if det_only_numGlobalCareDet == 0 else float(det_only_matchedSum)/det_only_numGlobalCareDet
   620	    det_only_methodHmean = 0 if det_only_methodRecall + det_only_methodPrecision==0 else 2* det_only_methodRecall * det_only_methodPrecision / (det_only_methodRecall + det_only_methodPrecision)
   621	
   622	    
   623	    methodMetrics = r"E2E_RESULTS: precision: {}, recall: {}, hmean: {}".format(methodPrecision, methodRecall, methodHmean)
   624	    det_only_methodMetrics = r"DETECTION_ONLY_RESULTS: precision: {}, recall: {}, hmean: {}".format(det_only_methodPrecision, det_only_methodRecall, det_only_methodHmean)
   625	
   626	    # Compute overall NED averages after processing ALL images
   627	    overall_avg_ned = (sum(all_ned_values) / len(all_ned_values)) if all_ned_values else 0.0
   628	    overall_per_image_avg_ned = (sum(per_image_ned_averages) / len(per_image_ned_averages)) if per_image_ned_averages else 0.0
   629	
   630	
   631	    resDict = {'calculated':True,'Message':'','e2e_method': methodMetrics,'det_only_method': det_only_methodMetrics,'per_sample': perSampleMetrics}
   632	
   633	    # Add the new metrics here
   634	    resDict['overall_avg_ned'] = overall_avg_ned
   635	    resDict['overall_per_image_avg_ned'] = overall_per_image_avg_ned
   636	    
   637	    if SAVE_DETAILS and DETAILS_DIR:
   638	        resDict['details_dir'] = DETAILS_DIR
   639	        # write summary CSV
   640	        csv_path = os.path.join(DETAILS_DIR, "summary.csv")
   641	        write_header = not os.path.exists(csv_path)
   642	        with open(csv_path, "w", newline="", encoding="utf-8") as cf:
   643	            w = csv.writer(cf)
   644	            if write_header:
   645	                w.writerow(["sample","precision","recall","hmean","det_only_precision","det_only_recall","det_only_hmean","avg_ned","num_gt_care","num_det_care","detCorrect","detOnlyCorrect"])
   646	            w.writerows(rows_for_csv)
   647	    
   648	    return resDict;
   649	
   650	def text_eval_main(det_file, gt_file, is_word_spotting):
   651	    global WORD_SPOTTING
   652	    WORD_SPOTTING = is_word_spotting
   653	    return rrc_evaluation_funcs.main_evaluation(None,det_file, gt_file, default_evaluation_params,validate_data,evaluate_method)

exec
/bin/bash -lc "python - <<'PY'
import json,collections
for ds,p in [('satext','/mnt/nvme1n1/unit_dataset/satext/test_ann.json'),('realtext','/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json')]:
 d=json.load(open(p)); rows=[]
 for stem,rec in d.items():
  for k,v in rec.items():
   if isinstance(v,dict): rows += [(stem,i,t['text'],t.get('polygon')) for i,t in enumerate(v.get('text_instances',[]))]
 bad=[r for r in rows if not all(32<=ord(c)<127 for c in r[2])]
 empty=[r for r in rows if not r[2]]
 dup=[]
 for stem,g in __import__('itertools').groupby(rows,key=lambda x:x[0]):
  xs=list(g); c=collections.Counter(x[2] for x in xs); dup += [(stem,t,n) for t,n in c.items() if n>1]
 print(ds,'images',len(d),'instances',len(rows),'nonascii',len(bad),'empty',len(empty),'same-text-within-image',len(dup))
 print('nonascii examples',[(x[0],x[1],repr(x[2])) for x in bad[:20]])
 print('dups examples',dup[:20])
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc "find /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2 -type f \\( -name 'log.txt' -o -name '*.log' \\) -size +1k -printf '%p\\n' | head -80" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc "find /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2 -type f -name summary.csv -printf '%p\\n' | head -80" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 26ms:
satext images 1000 instances 2206 nonascii 38 empty 0 same-text-within-image 84
nonascii examples [('sa_829495_crop_0', 0, "'ÖZDEMİR'"), ('sa_837889_crop_0', 8, "'Mako®'"), ('sa_838448_crop_1', 0, "'BRÜCKE'"), ('sa_840602_crop_0', 0, "'ГАЗПРОМ'"), ('sa_850870_crop_0', 1, "'Café'"), ('sa_851399_crop_0', 0, "'山公園'"), ('sa_851799_crop_0', 1, "'SÜD'"), ('sa_860423_crop_0', 0, "'ИНФОРМАЦИЯ'"), ('sa_886186_crop_1', 0, "'VERITÀ'"), ('sa_886582_crop_1', 1, "'Möbel,'"), ('sa_887804_crop_0', 1, "'Porschestraße'"), ('sa_894710_crop_0', 6, "'Weinkönigin'"), ('sa_898816_crop_0', 1, "'VABADUSSÖDA'"), ('sa_902792_crop_0', 9, "'CAFÉ'"), ('sa_908509_crop_0', 1, "'НАЦИОНАЛЬНЫЙ'"), ('sa_913150_crop_0', 2, "'Straße'"), ('sa_913150_crop_0', 3, "'Tucholskystraße'"), ('sa_915979_crop_0', 0, "'€9.00'"), ('sa_916324_crop_1', 1, "'болельщиков'"), ('sa_916324_crop_1', 4, "'Фестиваль'")]
dups examples [('sa_828876_crop_1', 'MAN', 2), ('sa_829536_crop_1', 'MARINE', 3), ('sa_829536_crop_1', 'LA', 2), ('sa_833928_crop_1', 'MICHELIN', 2), ('sa_834085_crop_0', '1945', 2), ('sa_835333_crop_0', 'RIKSTELEFON', 2), ('sa_83700_crop_0', 'COVENT', 2), ('sa_83700_crop_0', 'GARDEN', 2), ('sa_839943_crop_1', '36', 3), ('sa_846452_crop_0', 'RENTAKRAN', 2), ('sa_849543_crop_2', 'UTRECHT', 2), ('sa_850820_crop_0', 'SPIETH', 3), ('sa_852518_crop_0', 'TECHNOGYM', 3), ('sa_85544_crop_0', 'YELLOW', 2), ('sa_856561_crop_0', 'E760', 3), ('sa_858038_crop_1', 'POSTAGE', 2), ('sa_861315_crop_0', 'to', 2), ('sa_863812_crop_0', '1', 2), ('sa_865167_crop_0', '3774-8', 2), ('sa_868301_crop_0', 'Edelweiss', 4)]
realtext images 847 instances 1857 nonascii 0 empty 0 same-text-within-image 53
nonascii examples []
dups examples [('Canon_81_x4_22_crop_0', '004', 2), ('IMG_228_x4_7_crop_0', '1', 2), ('DSC_1342_x4_6_crop_0', 'the', 2), ('Canon_81_x4_47_crop_0', 'Co.,Ltd', 2), ('Canon_81_x4_47_crop_0', 'United', 2), ('Canon_81_x4_47_crop_0', 'Publishing', 2), ('Canon_81_x4_47_crop_0', 'Beijing', 2), ('P1160784_x4_24_crop_0', 'COGN', 2), ('panasonic_166_x4_35_crop_0', '3', 2), ('IMG_158_x4_32_crop_0', 'E', 3), ('sony_182_x4_13_crop_0', '1', 2), ('IMG_227_x4_0_crop_0', '16:9', 2), ('DSC_1314_x4_21_crop_0', '5', 2), ('IMG_224_x4_18_crop_0', 'CWS', 2), ('DSC_1302_x4_29_crop_0', '6', 2), ('DSC_1023_x4_19_crop_0', '40', 2), ('IMG_224_x4_29_crop_0', '2013', 3), ('IMG_224_x4_28_crop_0', '2013', 4), ('sony_64_x4_46_crop_0', 'Lipton', 2), ('sony_185_x4_18_crop_0', '1967', 3)]

 succeeded in 132ms:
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
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/agent/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/agentctx/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/e6w_w2/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/e6w_w6/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/vlm_global/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/e6a_v0/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/rv1_reverify/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/e6w_w1/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/e1rlv3_agentctx/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/rv0_freeze/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/always_correct/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/e6w_v3s/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/e6w_w8/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/e6w_w5/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/a1s43_agentctx/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/e6w_w0/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/e6b_v0/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/gt_router/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/a2ii_fullest/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/b1rt_fullest/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/policy_oracle/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/e6w_w7/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/sched_c10-18-32/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/sched_c25/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/ceiling_oracle/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/v1_baseline/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/a2i_tsmseed/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/conf_threshold/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/e1r_agentctx/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/static/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/agent/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/sched_c10-15-20-25/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/agentctx/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/sched_c5-10-18-25/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/e6w_w2/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/e6w_w6/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/vlm_global/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/e6a_v0/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/rv1_reverify/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/e6w_w1/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/sched_c18/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/sched_c10-18-25/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/rv0_freeze/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/a1s43_vlm_global/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/always_correct/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/sched_c10-25/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/e6w_v3s/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/ic3_static/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/real_benchmark/ic3_agentctx/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv1/v1_baseline/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv1/conf_threshold/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv1/static/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv1/always_accept/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv1/agentctx/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/samtext_lv2/v1_baseline/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/samtext_lv2/conf_threshold/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/samtext_lv2/static/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/samtext_lv2/always_accept/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/samtext_lv2/agentctx/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/samtext_lv3/e6w_w8/summary.csv
find: ‘standard output’: Broken pipe
find: ‘standard output’: Broken pipe
find: ‘standard output’: Broken pipe
find: ‘standard output’: Broken pipe
find: ‘standard output’: Broken pipe
find: ‘standard output’: Broken pipe
find: ‘standard output’: Broken pipe
find: ‘standard output’: Broken pipe
find: ‘standard output’: Broken pipe
find: write error

 succeeded in 239ms:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_non_lexicon/e6w_w8/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_non_lexicon/e6w_w5/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_non_lexicon/e6w_w0/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_non_lexicon/e6b_v0/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_non_lexicon/b2lv3_vlm_global/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_non_lexicon/gt_router/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_non_lexicon/a2ii_fullest/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_non_lexicon/policy_oracle/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_non_lexicon/e6w_w7/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_non_lexicon/lv3c_agentctx/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_non_lexicon/ceiling_oracle/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_non_lexicon/v1_baseline/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_non_lexicon/a2i_tsmseed/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_non_lexicon/conf_threshold/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_non_lexicon/static/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_non_lexicon/agent/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_non_lexicon/agentctx/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_non_lexicon/e6w_w2/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_non_lexicon/e6w_w6/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_non_lexicon/vlm_global/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_non_lexicon/e6a_v0/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_non_lexicon/rv1_reverify/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_non_lexicon/e6w_w1/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_non_lexicon/e1rlv3_agentctx/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_non_lexicon/rv0_freeze/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_non_lexicon/always_correct/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_non_lexicon/e6w_v3s/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv1_lexicon/v1_baseline/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv1_lexicon/conf_threshold/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv1_lexicon/static/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv1_lexicon/always_accept/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv1_lexicon/agentctx/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_lexicon/e6w_w8/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_lexicon/e6w_w5/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_lexicon/e6w_w0/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_lexicon/e6b_v0/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_lexicon/b2lv3_vlm_global/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_lexicon/gt_router/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_lexicon/a2ii_fullest/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_lexicon/policy_oracle/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_lexicon/e6w_w7/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_lexicon/lv3c_agentctx/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_lexicon/ceiling_oracle/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_lexicon/v1_baseline/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_lexicon/a2i_tsmseed/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_lexicon/conf_threshold/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_lexicon/static/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_lexicon/agent/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_lexicon/agentctx/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_lexicon/e6w_w2/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_lexicon/e6w_w6/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_lexicon/vlm_global/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_lexicon/e6a_v0/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_lexicon/rv1_reverify/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_lexicon/e6w_w1/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_lexicon/e1rlv3_agentctx/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_lexicon/rv0_freeze/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_lexicon/always_correct/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv3_lexicon/e6w_v3s/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv1_non_lexicon/v1_baseline/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv1_non_lexicon/conf_threshold/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv1_non_lexicon/static/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv1_non_lexicon/always_accept/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv1_non_lexicon/agentctx/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv2_lexicon/v1_baseline/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv2_lexicon/conf_threshold/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv2_lexicon/static/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv2_lexicon/always_accept/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv2_lexicon/agentctx/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv2_non_lexicon/v1_baseline/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv2_non_lexicon/conf_threshold/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv2_non_lexicon/static/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv2_non_lexicon/always_accept/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv2_non_lexicon/agentctx/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/real_benchmark_non_lexicon/e6w_w8/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/real_benchmark_non_lexicon/e6w_w5/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/real_benchmark_non_lexicon/a1s43_agentctx/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/real_benchmark_non_lexicon/e6w_w0/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/real_benchmark_non_lexicon/e6b_v0/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/real_benchmark_non_lexicon/gt_router/log.txt
find: ‘standard output’: Broken pipe
find: ‘standard output’: Broken pipe
find: ‘standard output’: Broken pipe
find: ‘standard output’: Broken pipe
find: ‘standard output’: Broken pipe
find: ‘standard output’: Broken pipe
find: write error

exec
/bin/bash -lc "nl -ba /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py | sed -n '420,625p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   420	                            det_only_detDontCarePolsNum.append( len(detPols)-1 )
   421	                            break
   422	                                 
   423	            
   424	            if len(gtPols)>0 and len(detPols)>0:
   425	                #Calculate IoU and precision matrixs
   426	                outputShape=[len(gtPols),len(detPols)]
   427	                iouMat = np.empty(outputShape)
   428	                gtRectMat = np.zeros(len(gtPols),np.int8)
   429	                detRectMat = np.zeros(len(detPols),np.int8)
   430	                det_only_gtRectMat = np.zeros(len(gtPols),np.int8)
   431	                det_only_detRectMat = np.zeros(len(detPols),np.int8)
   432	                for gtNum in range(len(gtPols)):
   433	                    for detNum in range(len(detPols)):
   434	                        pG = gtPols[gtNum]
   435	                        pD = detPols[detNum]
   436	                        iouMat[gtNum,detNum] = get_intersection_over_union(pD,pG)
   437	
   438	                for gtNum in range(len(gtPols)):
   439	                    for detNum in range(len(detPols)):
   440	                        if gtRectMat[gtNum] == 0 and detRectMat[detNum] == 0 and gtNum not in gtDontCarePolsNum and detNum not in detDontCarePolsNum :
   441	                            if iouMat[gtNum,detNum]>evaluationParams['IOU_CONSTRAINT']:
   442	                                gtRectMat[gtNum] = 1
   443	                                detRectMat[detNum] = 1
   444	                                #detection matched only if transcription is equal
   445	                                # det_only_correct = True
   446	                                # detOnlyCorrect += 1
   447	                                ed_distance = string_metric.levenshtein(gtTrans[gtNum].upper(), detTrans[detNum].upper())
   448	                                # Compute Normalized Edit Distance
   449	                                max_len = max(len(gtTrans[gtNum]), len(detTrans[detNum]))
   450	                                ned = 1 - (ed_distance / max_len) if max_len != 0 else 1.0
   451	
   452	                                # Save NED values
   453	                                ned_values_per_image.append(ned)  # For current image
   454	                                all_ned_values.append(ned)        # For entire dataset
   455	
   456	                                if evaluationParams['WORD_SPOTTING']:
   457	                                    # edd = string_metric.levenshtein(gtTrans[gtNum].upper(), detTrans[detNum].upper())
   458	                                    # if edd<=0: 
   459	                                    #     correct = True
   460	                                    # else:
   461	                                    #     correct = False
   462	                                    correct = ed_distance <= 0
   463	                                    # correct = gtTrans[gtNum].upper() == detTrans[detNum].upper()
   464	                                else:
   465	                                    try:
   466	                                        correct = transcription_match(gtTrans[gtNum].upper(),detTrans[detNum].upper(),evaluationParams['SPECIAL_CHARACTERS'],evaluationParams['ONLY_REMOVE_FIRST_LAST_CHARACTER'])==True
   467	                                    except: # empty
   468	                                        correct = False
   469	                                detCorrect += (1 if correct else 0)
   470	                                if correct:
   471	                                    detMatchedNums.append(detNum)
   472	                                # record this assignment
   473	                                match_records.append({
   474	                                    "gt_idx": gtNum,
   475	                                    "det_idx": detNum,
   476	                                    "iou": float(iouMat[gtNum, detNum]),
   477	                                    "gt_text": gtTrans[gtNum],
   478	                                    "det_text": detTrans[detNum],
   479	                                    "levenshtein": int(ed_distance),
   480	                                    "ned": float(ned),
   481	                                    "text_exact": bool(correct),
   482	                                    "status": "TP_E2E" if correct else "TP_DET_ONLY_TEXT_FP",
   483	                                    "gt_points": gtPolPoints[gtNum],
   484	                                    "det_points": detPolPoints[detNum],
   485	                                    "det_confidence": det_conf_by_idx.get(detNum, None)
   486	                                })
   487	                
   488	                for gtNum in range(len(gtPols)):
   489	                    for detNum in range(len(detPols)):
   490	                        if det_only_gtRectMat[gtNum] == 0 and det_only_detRectMat[detNum] == 0 and gtNum not in det_only_gtDontCarePolsNum and detNum not in det_only_detDontCarePolsNum:
   491	                            if iouMat[gtNum,detNum]>evaluationParams['IOU_CONSTRAINT']:
   492	                                det_only_gtRectMat[gtNum] = 1
   493	                                det_only_detRectMat[detNum] = 1
   494	                                #detection matched only if transcription is equal
   495	                                det_only_correct = True
   496	                                detOnlyCorrect += 1
   497	                                                              
   498	                
   499	        numGtCare = (len(gtPols) - len(gtDontCarePolsNum))
   500	        numDetCare = (len(detPols) - len(detDontCarePolsNum))
   501	        det_only_numGtCare = (len(gtPols) - len(det_only_gtDontCarePolsNum))
   502	        det_only_numDetCare = (len(detPols) - len(det_only_detDontCarePolsNum))
   503	        if numGtCare == 0:
   504	            recall = float(1)
   505	            precision = float(0) if numDetCare >0 else float(1)
   506	        else:
   507	            recall = float(detCorrect) / numGtCare
   508	            precision = 0 if numDetCare==0 else float(detCorrect) / numDetCare
   509	
   510	        if det_only_numGtCare == 0:
   511	            det_only_recall = float(1)
   512	            det_only_precision = float(0) if det_only_numDetCare >0 else float(1)
   513	        else:
   514	            det_only_recall = float(detOnlyCorrect) / det_only_numGtCare
   515	            det_only_precision = 0 if det_only_numDetCare==0 else float(detOnlyCorrect) / det_only_numDetCare
   516	
   517	        
   518	        hmean = 0 if (precision + recall)==0 else 2.0 * precision * recall / (precision + recall)
   519	        det_only_hmean = 0 if (det_only_precision + det_only_recall)==0 else 2.0 * det_only_precision * det_only_recall / (det_only_precision + det_only_recall)
   520	            
   521	        matchedSum += detCorrect
   522	        det_only_matchedSum += detOnlyCorrect
   523	        numGlobalCareGt += numGtCare
   524	        numGlobalCareDet += numDetCare
   525	        det_only_numGlobalCareGt += det_only_numGtCare
   526	        det_only_numGlobalCareDet += det_only_numDetCare
   527	
   528	        # Compute per-image average NED after processing the current image
   529	        avg_ned_current_image = (sum(ned_values_per_image) / len(ned_values_per_image)) if ned_values_per_image else 0.0
   530	
   531	        # Store this per-image average
   532	        per_image_ned_averages.append(avg_ned_current_image)
   533	
   534	        perSampleMetrics[resFile] = {
   535	                                        'precision':precision,
   536	                                        'recall':recall,
   537	                                        'hmean':hmean,
   538	                                        'iouMat':[] if len(detPols)>100 else iouMat.tolist(),
   539	                                        'gtPolPoints':gtPolPoints,
   540	                                        'detPolPoints':detPolPoints,
   541	                                        'gtTrans':gtTrans,
   542	                                        'detTrans':detTrans,
   543	                                        'gtDontCare':gtDontCarePolsNum,
   544	                                        'detDontCare':detDontCarePolsNum,
   545	                                        'evaluationParams': evaluationParams,
   546	                                        'avg_ned': avg_ned_current_image,
   547	                                    }
   548	        # === Build FP/FN lists and near-misses, then persist ===
   549	        # matched indices (care only) from our records
   550	        matched_gt_idxs = {m["gt_idx"] for m in match_records}
   551	        matched_det_idxs = {m["det_idx"] for m in match_records}
   552	        unmatched_gt = [
   553	            {"gt_idx": i, "gt_text": gtTrans[i], "gt_points": gtPolPoints[i], "status": "FN"}
   554	            for i in range(len(gtPols))
   555	            if (i not in gtDontCarePolsNum) and (i not in matched_gt_idxs)
   556	        ]
   557	        unmatched_det = [
   558	            {"det_idx": j, "det_text": detTrans[j], "det_points": detPolPoints[j], "det_confidence": det_conf_by_idx.get(j, None), "status": "FP"}
   559	            for j in range(len(detPols))
   560	            if (j not in detDontCarePolsNum) and (j not in matched_det_idxs)
   561	        ]
   562	        # near-miss suggestions for each FN (best IoU(s) below threshold)
   563	        if len(unmatched_gt) and len(detPols):
   564	            for u in unmatched_gt:
   565	                gi = u["gt_idx"]
   566	                ious = iouMat[gi] if iouMat.size else []
   567	                if len(ious):
   568	                    cand = [
   569	                        (int(di), float(ious[di]))
   570	                        for di in range(len(detPols))
   571	                        if di not in detDontCarePolsNum and ious[di] < IOU_THR and ious[di] >= NEAR_MISS_MIN_IOU
   572	                    ]
   573	                    cand.sort(key=lambda x: x[1], reverse=True)
   574	                    for di, iouv in cand[: int(evaluationParams.get('NEAR_MISS_TOPK', 3)) ]:
   575	                            near_miss_records.append({
   576	                                "gt_idx": gi,
   577	                                "det_idx": di,
   578	                                "iou": iouv,
   579	                                "gt_text": gtTrans[gi],
   580	                                "det_text": detTrans[di],
   581	                                "gt_points": gtPolPoints[gi],
   582	                                "det_points": detPolPoints[di],
   583	                                "det_confidence": det_conf_by_idx.get(di, None)
   584	                            })
   585	
   586	        if SAVE_DETAILS and DETAILS_DIR:
   587	            sample_detail = {
   588	                "sample_id": resFile,
   589	                "metrics": {
   590	                    "precision": precision, "recall": recall, "hmean": hmean,
   591	                    "det_only_precision": det_only_precision, "det_only_recall": det_only_recall, "det_only_hmean": det_only_hmean,
   592	                    "avg_ned": avg_ned_current_image,
   593	                    "num_gt_care": numGtCare, "num_det_care": numDetCare,
   594	                    "det_correct": detCorrect, "det_only_correct": detOnlyCorrect
   595	                },
   596	                "matches": match_records,
   597	                "unmatched_gt": unmatched_gt,
   598	                "unmatched_det": unmatched_det,
   599	                "near_misses": near_miss_records
   600	            }
   601	            base_id = os.path.splitext(os.path.basename(resFile))[0]
   602	            out_path = os.path.join(DETAILS_DIR, f"{base_id}.json")
   603	            with open(out_path, "w", encoding="utf-8") as f:
   604	                json.dump(sample_detail, f, ensure_ascii=False, indent=2)
   605	        # optionally attach matches to return blob (can be huge)
   606	        if INCLUDE_MATCHES_IN_OUTPUT:
   607	            perSampleMetrics[resFile]["matches"] = match_records
   608	            perSampleMetrics[resFile]["unmatched_gt"] = unmatched_gt
   609	            perSampleMetrics[resFile]["unmatched_det"] = unmatched_det
   610	            perSampleMetrics[resFile]["near_misses"] = near_miss_records
   611	
   612	        # add one summary row
   613	        rows_for_csv.append([resFile, precision, recall, hmean, det_only_precision, det_only_recall, det_only_hmean, avg_ned_current_image, numGtCare, numDetCare, detCorrect, detOnlyCorrect])
   614	    
   615	    methodRecall = 0 if numGlobalCareGt == 0 else float(matchedSum)/numGlobalCareGt
   616	    methodPrecision = 0 if numGlobalCareDet == 0 else float(matchedSum)/numGlobalCareDet
   617	    methodHmean = 0 if methodRecall + methodPrecision==0 else 2* methodRecall * methodPrecision / (methodRecall + methodPrecision)
   618	
   619	    det_only_methodRecall = 0 if det_only_numGlobalCareGt == 0 else float(det_only_matchedSum)/det_only_numGlobalCareGt
   620	    det_only_methodPrecision = 0 if det_only_numGlobalCareDet == 0 else float(det_only_matchedSum)/det_only_numGlobalCareDet
   621	    det_only_methodHmean = 0 if det_only_methodRecall + det_only_methodPrecision==0 else 2* det_only_methodRecall * det_only_methodPrecision / (det_only_methodRecall + det_only_methodPrecision)
   622	
   623	    
   624	    methodMetrics = r"E2E_RESULTS: precision: {}, recall: {}, hmean: {}".format(methodPrecision, methodRecall, methodHmean)
   625	    det_only_methodMetrics = r"DETECTION_ONLY_RESULTS: precision: {}, recall: {}, hmean: {}".format(det_only_methodPrecision, det_only_methodRecall, det_only_methodHmean)

exec
/bin/bash -lc "head -5 /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/real_benchmark/v1_baseline/summary.csv; wc -l /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/real_benchmark/v1_baseline/summary.csv; sed -n '/copypaste:/p' /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/real_benchmark_non_lexicon/v1_baseline/log.txt | tail -8" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
sample,precision,recall,hmean,det_only_precision,det_only_recall,det_only_hmean,avg_ned,num_gt_care,num_det_care,detCorrect,detOnlyCorrect
0028_crop_1,0,0.0,0,0,0.0,0,0.0,1,0,0,0
0031_crop_0,0,0.0,0,0,0.0,0,0.0,1,0,0,0
0031_crop_1,0,0.0,0,0,0.0,0,0.0,1,0,0,0
0031_crop_2,0,0.0,0,0,0.0,0,0.0,1,0,0,0
933 /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/real_benchmark/v1_baseline/summary.csv
[07/15 18:18:27] d2.evaluation.testing INFO: copypaste: Task: E2E_RESULTS
[07/15 18:18:27] d2.evaluation.testing INFO: copypaste: precision,recall,hmean
[07/15 18:18:27] d2.evaluation.testing INFO: copypaste: 0.6027,0.4670,0.5263
[07/15 18:18:27] d2.evaluation.testing INFO: copypaste: Task: DETECTION_ONLY_RESULTS
[07/15 18:18:27] d2.evaluation.testing INFO: copypaste: precision,recall,hmean
[07/15 18:18:27] d2.evaluation.testing INFO: copypaste: 0.8337,0.6460,0.7279

exec
/bin/bash -lc "head -5 /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/samtext_lv1/v1_baseline/summary.csv; wc -l /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/samtext_lv1/v1_baseline/summary.csv; sed -n '/copypaste:/p' /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv1_non_lexicon/v1_baseline/log.txt | tail -8" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
sample,precision,recall,hmean,det_only_precision,det_only_recall,det_only_hmean,avg_ned,num_gt_care,num_det_care,detCorrect,detOnlyCorrect
sa_827563_crop_0,0,0.0,0,0,0.0,0,0.0,2,0,0,0
sa_827622_crop_0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1,1,1,1
sa_827695_crop_0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1,1,1,1
sa_827929_crop_1,0.0,0.0,0,1.0,0.5,0.6666666666666666,0.6666666666666667,2,1,0,1
1001 /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/samtext_lv1/v1_baseline/summary.csv
[07/17 22:05:00] d2.evaluation.testing INFO: copypaste: Task: E2E_RESULTS
[07/17 22:05:00] d2.evaluation.testing INFO: copypaste: precision,recall,hmean
[07/17 22:05:00] d2.evaluation.testing INFO: copypaste: 0.4147,0.2965,0.3458
[07/17 22:05:00] d2.evaluation.testing INFO: copypaste: Task: DETECTION_ONLY_RESULTS
[07/17 22:05:00] d2.evaluation.testing INFO: copypaste: precision,recall,hmean
[07/17 22:05:00] d2.evaluation.testing INFO: copypaste: 0.8402,0.6006,0.7005

exec
/bin/bash -lc "python - <<'PY'
import csv
from pathlib import Path
for p in [Path('/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/samtext_lv1/v1_baseline/summary.csv'),Path('/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/real_benchmark/v1_baseline/summary.csv')]:
 rows=list(csv.DictReader(open(p))); T={k:sum(int(float(r[k])) for r in rows) for k in ['num_gt_care','num_det_care','detCorrect','detOnlyCorrect']}; print(p,len(rows),T)
 for typ,c in [('e2e',T['detCorrect']),('det',T['detOnlyCorrect'])]:
  pp=c/T['num_det_care']; rr=c/T['num_gt_care']; ff=2*pp*rr/(pp+rr); print(typ,pp,rr,ff)
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/samtext_lv1/v1_baseline/summary.csv 1000 {'num_gt_care': 2206, 'num_det_care': 1577, 'detCorrect': 654, 'detOnlyCorrect': 1325}
e2e 0.41471147748890297 0.2964641885766092 0.3457573354480571
det 0.8402029169308814 0.600634632819583 0.7005022468939994
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/real_benchmark/v1_baseline/summary.csv 932 {'num_gt_care': 2017, 'num_det_care': 1563, 'detCorrect': 942, 'detOnlyCorrect': 1303}
e2e 0.6026871401151631 0.4670302429350521 0.5262569832402235
det 0.8336532309660909 0.6460089241447695 0.7279329608938548

exec
/bin/bash -lc "python - <<'PY'
import json,zipfile,os
for fam in ['samtext','real_benchmark_jul','real_benchmark_oct']:
 p=f'/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/{fam}/dataset_test.zip'
 with zipfile.ZipFile(p) as z:
  ns=z.namelist(); print(fam,len(ns),ns[:3]); print(z.read(ns[0])[:300])
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
samtext 1000 ['sa_827563_crop_0.txt', 'sa_827622_crop_0.txt', 'sa_827695_crop_0.txt']
b'362,311,364,312,366,312,368,312,371,313,373,313,375,313,378,312,377,294,375,294,373,294,371,294,369,294,366,294,364,294,363,294,####3\n62,310,64,310,66,311,68,311,70,312,73,312,75,312,77,312,78,296,75,295,73,296,71,296,69,296,67,296,65,296,63,296,####4'
real_benchmark_jul 932 ['0028_crop_1.txt', '0031_crop_0.txt', '0031_crop_1.txt']
b'140.9053497314453,264.8818359375,171.95201110839844,270.0445861816406,203.09963989257812,273.58270263671875,232.0312042236328,278.951171875,261.4032287597656,287.9755859375,291.04254150390625,296.5419616699219,322.55792236328125,303.7045593261719,350.9754943847656,310.5931701660156,370.0785522460937'
real_benchmark_oct 847 ['P1160820_x4_42_crop_0.txt', 'panasonic_153_x4_11_crop_0.txt', 'P1160558_x4_41_crop_0.txt']
b'235.87808227539062,280.7308044433594,242.03884887695312,281.47357177734375,248.58575439453125,282.62176513671875,255.92495727539062,283.681884765625,263.3583679199219,284.39569091796875,270.6346435546875,284.723876953125,278.167236328125,285.1023254394531,284.4854736328125,285.93218994140625,291.320'

exec
/bin/bash -lc 'rg -n "def transcription_match|ONLY_REMOVE_FIRST_LAST" /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py -A45 -B5' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-45-            'DET_SAMPLE_NAME_2_ID': r'(.+)\.txt', # Captures everything before .txt
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-46-            'LTRB':False, #LTRB:2points(left,top,right,bottom) or 4 points(x1,y1,x2,y2,x3,y3,x4,y4)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-47-            'CRLF':False, # Lines are delimited by Windows CRLF format
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-48-            'CONFIDENCES':False, #Detections must include confidence value. MAP and MAR will be calculated,
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-49-            'SPECIAL_CHARACTERS':str('!?.:,*"()·[]/\''),
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py:50:            'ONLY_REMOVE_FIRST_LAST_CHARACTER' : True,
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-51-            'SAVE_DETAILS': False,
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-52-            'DETAILS_DIR': "eval_details",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-53-            'INCLUDE_MATCHES_IN_OUTPUT': False,
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-54-            'NEAR_MISS_MIN_IOU': 0.30,
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-55-            'NEAR_MISS_TOPK': 3
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-56-        }
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-57-    dd = os.getenv("EVAL_DETAILS_DIR")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-58-    if dd:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-59-        params["DETAILS_DIR"] = dd
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-60-        # If EVAL_DETAILS_DIR is set, enable saving (unless explicitly disabled via EVAL_SAVE_DETAILS)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-61-        params["SAVE_DETAILS"] = True
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-62-    # Check EVAL_SAVE_DETAILS - it can enable saving or override the default
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-63-    # If EVAL_DETAILS_DIR is set, EVAL_SAVE_DETAILS will only override if it's explicitly False
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-64-    eval_save_env = os.getenv("EVAL_SAVE_DETAILS")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-65-    if eval_save_env is not None:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-66-        # EVAL_SAVE_DETAILS was explicitly set, use it
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-67-        params["SAVE_DETAILS"] = _env_bool("EVAL_SAVE_DETAILS", params["SAVE_DETAILS"])
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-68-    # If EVAL_SAVE_DETAILS was not set but EVAL_DETAILS_DIR was, SAVE_DETAILS is already True from above
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-69-    params["INCLUDE_MATCHES_IN_OUTPUT"] = _env_bool(
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-70-        "EVAL_INCLUDE_MATCHES", params["INCLUDE_MATCHES_IN_OUTPUT"]
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-71-    )
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-72-    v = os.getenv("EVAL_NEAR_MISS_MIN_IOU")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-73-    if v:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-74-        params["NEAR_MISS_MIN_IOU"] = float(v)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-75-    v = os.getenv("EVAL_NEAR_MISS_TOPK")
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-76-    if v:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-77-        params["NEAR_MISS_TOPK"] = int(v)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-78-    return params
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-79-
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-80-def validate_data(gtFilePath, submFilePath, evaluationParams):
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-81-    """
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-82-    Method validate_data: validates that all files in the results folder are correct (have the correct name contents).
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-83-                            Validates also that there are no missing files in the folder.
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-84-                            If some error detected, the method raises the error
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-85-    """
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-86-    gt = rrc_evaluation_funcs.load_zip_file(gtFilePath, evaluationParams['GT_SAMPLE_NAME_2_ID'])
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-87-    
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-88-    subm = rrc_evaluation_funcs.load_zip_file(submFilePath, evaluationParams['DET_SAMPLE_NAME_2_ID'], True)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-89-
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-90-    #Validate format of GroundTruth
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-91-    for k in gt:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-92-        rrc_evaluation_funcs.validate_lines_in_file_gt(k,gt[k],evaluationParams['CRLF'],evaluationParams['LTRB'],True)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-93-
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-94-    #Validate format of results
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-95-    for k in subm:
--
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-186-            if numGtCare>0:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-187-                AP /= numGtCare
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-188-            
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-189-        return AP  
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-190-    
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py:191:    def transcription_match(transGt,transDet,specialCharacters=str(r'!?.:,*"()·[]/\''),onlyRemoveFirstLastCharacterGT=True):
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-192-        
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-193-        if onlyRemoveFirstLastCharacterGT:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-194-            #special characters in GT are allowed only at initial or final position
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-195-            if (transGt==transDet):
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-196-                return True        
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-197-
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-198-            if specialCharacters.find(transGt[0])>-1:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-199-                if transGt[1:]==transDet:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-200-                    return True
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-201-
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-202-            if specialCharacters.find(transGt[-1])>-1:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-203-                if transGt[0:len(transGt)-1]==transDet:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-204-                    return True
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-205-
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-206-            if specialCharacters.find(transGt[0])>-1 and specialCharacters.find(transGt[-1])>-1:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-207-                if transGt[1:len(transGt)-1]==transDet:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-208-                    return True
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-209-            return False
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-210-        else:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-211-            #Special characters are removed from the begining and the end of both Detection and GroundTruth
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-212-            while len(transGt)>0 and specialCharacters.find(transGt[0])>-1:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-213-                transGt = transGt[1:]
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-214-				
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-215-            while len(transDet)>0 and specialCharacters.find(transDet[0])>-1:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-216-                transDet = transDet[1:]
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-217-                
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-218-            while len(transGt)>0 and specialCharacters.find(transGt[-1])>-1 :
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-219-                transGt = transGt[0:len(transGt)-1]
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-220-                
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-221-            while len(transDet)>0 and specialCharacters.find(transDet[-1])>-1:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-222-                transDet = transDet[0:len(transDet)-1]
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-223-                
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-224-            return transGt == transDet
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-225-                    
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-226-    
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-227-    def include_in_dictionary(transcription):
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-228-        """
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-229-        Function used in Word Spotting that finds if the Ground Truth transcription meets the rules to enter into the dictionary. If not, the transcription will be cared as don't care
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-230-        """        
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-231-        #special case 's at final
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-232-        if transcription[len(transcription)-2:]=="'s" or transcription[len(transcription)-2:]=="'S":
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-233-            transcription = transcription[0:len(transcription)-2]
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-234-        
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-235-        #hypens at init or final of the word
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-236-        transcription = transcription.strip('-');
--
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-460-                                    #     correct = False
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-461-                                    correct = ed_distance <= 0
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-462-                                    # correct = gtTrans[gtNum].upper() == detTrans[detNum].upper()
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-463-                                else:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-464-                                    try:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py:465:                                        correct = transcription_match(gtTrans[gtNum].upper(),detTrans[detNum].upper(),evaluationParams['SPECIAL_CHARACTERS'],evaluationParams['ONLY_REMOVE_FIRST_LAST_CHARACTER'])==True
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-466-                                    except: # empty
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-467-                                        correct = False
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-468-                                detCorrect += (1 if correct else 0)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-469-                                if correct:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-470-                                    detMatchedNums.append(detNum)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-471-                                # record this assignment
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-472-                                match_records.append({
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-473-                                    "gt_idx": gtNum,
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-474-                                    "det_idx": detNum,
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-475-                                    "iou": float(iouMat[gtNum, detNum]),
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-476-                                    "gt_text": gtTrans[gtNum],
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-477-                                    "det_text": detTrans[detNum],
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-478-                                    "levenshtein": int(ed_distance),
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-479-                                    "ned": float(ned),
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-480-                                    "text_exact": bool(correct),
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-481-                                    "status": "TP_E2E" if correct else "TP_DET_ONLY_TEXT_FP",
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-482-                                    "gt_points": gtPolPoints[gtNum],
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-483-                                    "det_points": detPolPoints[detNum],
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-484-                                    "det_confidence": det_conf_by_idx.get(detNum, None)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-485-                                })
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-486-                
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-487-                for gtNum in range(len(gtPols)):
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-488-                    for detNum in range(len(detPols)):
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-489-                        if det_only_gtRectMat[gtNum] == 0 and det_only_detRectMat[detNum] == 0 and gtNum not in det_only_gtDontCarePolsNum and detNum not in det_only_detDontCarePolsNum:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-490-                            if iouMat[gtNum,detNum]>evaluationParams['IOU_CONSTRAINT']:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-491-                                det_only_gtRectMat[gtNum] = 1
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-492-                                det_only_detRectMat[detNum] = 1
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-493-                                #detection matched only if transcription is equal
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-494-                                det_only_correct = True
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-495-                                detOnlyCorrect += 1
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-496-                                                              
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-497-                
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-498-        numGtCare = (len(gtPols) - len(gtDontCarePolsNum))
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-499-        numDetCare = (len(detPols) - len(detDontCarePolsNum))
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-500-        det_only_numGtCare = (len(gtPols) - len(det_only_gtDontCarePolsNum))
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-501-        det_only_numDetCare = (len(detPols) - len(det_only_detDontCarePolsNum))
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-502-        if numGtCare == 0:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-503-            recall = float(1)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-504-            precision = float(0) if numDetCare >0 else float(1)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-505-        else:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-506-            recall = float(detCorrect) / numGtCare
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-507-            precision = 0 if numDetCare==0 else float(detCorrect) / numDetCare
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-508-
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-509-        if det_only_numGtCare == 0:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_eval_script.py-510-            det_only_recall = float(1)
--
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-45-            'DET_SAMPLE_NAME_2_ID': r'(.+)\.txt', # Captures everything before .txt
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-46-            'LTRB':False, #LTRB:2points(left,top,right,bottom) or 4 points(x1,y1,x2,y2,x3,y3,x4,y4)
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-47-            'CRLF':False, # Lines are delimited by Windows CRLF format
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-48-            'CONFIDENCES':False, #Detections must include confidence value. MAP and MAR will be calculated,
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-49-            'SPECIAL_CHARACTERS':str('!?.:,*"()·[]/\''),
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py:50:            'ONLY_REMOVE_FIRST_LAST_CHARACTER' : True,
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-51-            'SAVE_DETAILS': False,
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-52-            'DETAILS_DIR': "eval_details",
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-53-            'INCLUDE_MATCHES_IN_OUTPUT': False,
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-54-            'NEAR_MISS_MIN_IOU': 0.30,
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-55-            'NEAR_MISS_TOPK': 3
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-56-        }
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-57-    dd = os.getenv("EVAL_DETAILS_DIR")
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-58-    if dd:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-59-        params["DETAILS_DIR"] = dd
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-60-        # If EVAL_DETAILS_DIR is set, enable saving (unless explicitly disabled via EVAL_SAVE_DETAILS)
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-61-        params["SAVE_DETAILS"] = True
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-62-    # Check EVAL_SAVE_DETAILS - it can enable saving or override the default
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-63-    # If EVAL_DETAILS_DIR is set, EVAL_SAVE_DETAILS will only override if it's explicitly False
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-64-    eval_save_env = os.getenv("EVAL_SAVE_DETAILS")
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-65-    if eval_save_env is not None:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-66-        # EVAL_SAVE_DETAILS was explicitly set, use it
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-67-        params["SAVE_DETAILS"] = _env_bool("EVAL_SAVE_DETAILS", params["SAVE_DETAILS"])
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-68-    # If EVAL_SAVE_DETAILS was not set but EVAL_DETAILS_DIR was, SAVE_DETAILS is already True from above
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-69-    params["INCLUDE_MATCHES_IN_OUTPUT"] = _env_bool(
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-70-        "EVAL_INCLUDE_MATCHES", params["INCLUDE_MATCHES_IN_OUTPUT"]
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-71-    )
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-72-    v = os.getenv("EVAL_NEAR_MISS_MIN_IOU")
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-73-    if v:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-74-        params["NEAR_MISS_MIN_IOU"] = float(v)
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-75-    v = os.getenv("EVAL_NEAR_MISS_TOPK")
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-76-    if v:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-77-        params["NEAR_MISS_TOPK"] = int(v)
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-78-    return params
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-79-
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-80-def validate_data(gtFilePath, submFilePath, evaluationParams):
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-81-    """
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-82-    Method validate_data: validates that all files in the results folder are correct (have the correct name contents).
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-83-                            Validates also that there are no missing files in the folder.
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-84-                            If some error detected, the method raises the error
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-85-    """
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-86-    gt = rrc_evaluation_funcs.load_zip_file(gtFilePath, evaluationParams['GT_SAMPLE_NAME_2_ID'])
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-87-    
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-88-    subm = rrc_evaluation_funcs.load_zip_file(submFilePath, evaluationParams['DET_SAMPLE_NAME_2_ID'], True)
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-89-
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-90-    #Validate format of GroundTruth
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-91-    for k in gt:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-92-        rrc_evaluation_funcs.validate_lines_in_file_gt(k,gt[k],evaluationParams['CRLF'],evaluationParams['LTRB'],True)
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-93-        # pass
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-94-
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-95-    #Validate format of results
--
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-186-            if numGtCare>0:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-187-                AP /= numGtCare
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-188-            
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-189-        return AP  
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-190-    
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py:191:    def transcription_match(transGt,transDet,specialCharacters=str(r'!?.:,*"()·[]/\''),onlyRemoveFirstLastCharacterGT=True):
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-192-        
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-193-        if onlyRemoveFirstLastCharacterGT:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-194-            #special characters in GT are allowed only at initial or final position
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-195-            if (transGt==transDet):
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-196-                return True        
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-197-
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-198-            if specialCharacters.find(transGt[0])>-1:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-199-                if transGt[1:]==transDet:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-200-                    return True
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-201-
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-202-            if specialCharacters.find(transGt[-1])>-1:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-203-                if transGt[0:len(transGt)-1]==transDet:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-204-                    return True
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-205-
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-206-            if specialCharacters.find(transGt[0])>-1 and specialCharacters.find(transGt[-1])>-1:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-207-                if transGt[1:len(transGt)-1]==transDet:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-208-                    return True
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-209-            return False
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-210-        else:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-211-            #Special characters are removed from the begining and the end of both Detection and GroundTruth
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-212-            while len(transGt)>0 and specialCharacters.find(transGt[0])>-1:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-213-                transGt = transGt[1:]
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-214-				
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-215-            while len(transDet)>0 and specialCharacters.find(transDet[0])>-1:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-216-                transDet = transDet[1:]
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-217-                
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-218-            while len(transGt)>0 and specialCharacters.find(transGt[-1])>-1 :
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-219-                transGt = transGt[0:len(transGt)-1]
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-220-                
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-221-            while len(transDet)>0 and specialCharacters.find(transDet[-1])>-1:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-222-                transDet = transDet[0:len(transDet)-1]
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-223-                
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-224-            return transGt == transDet
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-225-                    
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-226-    
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-227-    def include_in_dictionary(transcription):
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-228-        """
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-229-        Function used in Word Spotting that finds if the Ground Truth transcription meets the rules to enter into the dictionary. If not, the transcription will be cared as don't care
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-230-        """        
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-231-        #special case 's at final
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-232-        if transcription[len(transcription)-2:]=="'s" or transcription[len(transcription)-2:]=="'S":
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-233-            transcription = transcription[0:len(transcription)-2]
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-234-        
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-235-        #hypens at init or final of the word
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-236-        transcription = transcription.strip('-');
--
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-461-                                    #     correct = False
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-462-                                    correct = ed_distance <= 0
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-463-                                    # correct = gtTrans[gtNum].upper() == detTrans[detNum].upper()
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-464-                                else:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-465-                                    try:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py:466:                                        correct = transcription_match(gtTrans[gtNum].upper(),detTrans[detNum].upper(),evaluationParams['SPECIAL_CHARACTERS'],evaluationParams['ONLY_REMOVE_FIRST_LAST_CHARACTER'])==True
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-467-                                    except: # empty
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-468-                                        correct = False
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-469-                                detCorrect += (1 if correct else 0)
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-470-                                if correct:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-471-                                    detMatchedNums.append(detNum)
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-472-                                # record this assignment
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-473-                                match_records.append({
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-474-                                    "gt_idx": gtNum,
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-475-                                    "det_idx": detNum,
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-476-                                    "iou": float(iouMat[gtNum, detNum]),
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-477-                                    "gt_text": gtTrans[gtNum],
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-478-                                    "det_text": detTrans[detNum],
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-479-                                    "levenshtein": int(ed_distance),
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-480-                                    "ned": float(ned),
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-481-                                    "text_exact": bool(correct),
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-482-                                    "status": "TP_E2E" if correct else "TP_DET_ONLY_TEXT_FP",
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-483-                                    "gt_points": gtPolPoints[gtNum],
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-484-                                    "det_points": detPolPoints[detNum],
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-485-                                    "det_confidence": det_conf_by_idx.get(detNum, None)
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-486-                                })
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-487-                
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-488-                for gtNum in range(len(gtPols)):
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-489-                    for detNum in range(len(detPols)):
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-490-                        if det_only_gtRectMat[gtNum] == 0 and det_only_detRectMat[detNum] == 0 and gtNum not in det_only_gtDontCarePolsNum and detNum not in det_only_detDontCarePolsNum:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-491-                            if iouMat[gtNum,detNum]>evaluationParams['IOU_CONSTRAINT']:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-492-                                det_only_gtRectMat[gtNum] = 1
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-493-                                det_only_detRectMat[detNum] = 1
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-494-                                #detection matched only if transcription is equal
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-495-                                det_only_correct = True
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-496-                                detOnlyCorrect += 1
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-497-                                                              
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-498-                
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-499-        numGtCare = (len(gtPols) - len(gtDontCarePolsNum))
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-500-        numDetCare = (len(detPols) - len(detDontCarePolsNum))
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-501-        det_only_numGtCare = (len(gtPols) - len(det_only_gtDontCarePolsNum))
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-502-        det_only_numDetCare = (len(detPols) - len(det_only_detDontCarePolsNum))
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-503-        if numGtCare == 0:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-504-            recall = float(1)
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-505-            precision = float(0) if numDetCare >0 else float(1)
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-506-        else:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-507-            recall = float(detCorrect) / numGtCare
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-508-            precision = 0 if numDetCare==0 else float(detCorrect) / numDetCare
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-509-
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-510-        if det_only_numGtCare == 0:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_eval_script.py-511-            det_only_recall = float(1)

exec
/bin/bash -lc "python - <<'PY'
import json,os
from PIL import Image
for ds,annp,root in [('satext','/mnt/nvme1n1/unit_dataset/satext/test_ann.json','/mnt/nvme1n1/unit_dataset/satext/test'),('real','/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json','/mnt/nvme1n1/unit_dataset/real_text/HQ')]:
 a=json.load(open(annp)); dims=collections=None; bad=[]
 fs={os.path.splitext(f)[0]:os.path.join(root,f) for f in os.listdir(root) if f.lower().endswith(('.png','.jpg','.jpeg'))}
 shapes=set()
 for s in a:
  with Image.open(fs[s]) as im: shapes.add(im.size)
 print(ds,len(a),shapes)
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc "python - <<'PY'
import json,math,numpy as np
for name,p in [('satext','/mnt/nvme1n1/unit_dataset/satext/test_ann.json'),('real','/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json')]:
 raw=json.load(open(p)); rows=[(s,i,t) for s,r in raw.items() for k,v in r.items() if isinstance(v,dict) for i,t in enumerate(v.get('text_instances',[]))]
 stats=[]; bad=[]
 for s,i,t in rows:
  p=np.asarray(t['polygon'],float); top=p[:8]; bot=p[8:][::-1]
  hs=np.linalg.norm(top-bot,axis=1); ws=.5*(np.linalg.norm(np.diff(top,axis=0),axis=1)+np.linalg.norm(np.diff(bot,axis=0),axis=1))
  cross=[]
  for j in range(7):
   q=np.array([top[j],top[j+1],bot[j+1],bot[j]])
   area=.5*abs(np.dot(q[:,0],np.roll(q[:,1],-1))-np.dot(q[:,1],np.roll(q[:,0],-1)))
   cross.append(area)
  outw=sum(max(1,round(w*32/max(.5*(hs[j]+hs[j+1]),1e-3))) for j,w in enumerate(ws))
  stats.append((hs.min(),ws.min(),min(cross),outw,hs.mean()/4))
  if hs.min()<1e-6 or min(cross)<1e-6: bad.append((s,i,t['text'],hs.min(),min(cross)))
 a=np.asarray(stats)
 print(name,'n',len(rows),'degenerate',len(bad),'min heights/segwidth/quadarea',a[:,:3].min(0),'outw max p99',a[:,3].max(),np.percentile(a[:,3],99),'heightLQ min/max',a[:,4].min(),a[:,4].max(),'bad',bad[:10])
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc "python - <<'PY'
import json,zipfile,os,re,math,collections
sets=[('satext','/mnt/nvme1n1/unit_dataset/satext/test_ann.json','/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip'),('real_jul','/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json','/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_test.zip'),('real_oct','/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json','/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_oct/dataset_test.zip')]
def anns(p):
 raw=json.load(open(p)); return {s:[t for k,v in rec.items() if isinstance(v,dict) for t in v.get('text_instances',[])] for s,rec in raw.items()}
def lines(b):
 txt=b.decode('utf8').strip('\\ufeff\\r\\n'); out=[]
 for line in txt.splitlines():
  a,t=line.split(',####',1); vals=list(map(float,a.split(','))); out.append((t,[vals[i:i+2] for i in range(0,len(vals),2)]))
 return out
for name,ap,zp in sets:
 ann=anns(ap); missing=[]; nbad=0; textbad=[]; polybad=[]; orderbad=[]; extra=[]
 with zipfile.ZipFile(zp) as z:
  zm={os.path.splitext(os.path.basename(n))[0]:lines(z.read(n)) for n in z.namelist()}
 for s,aa in ann.items():
  if s not in zm: missing.append(s); continue
  gg=zm[s]
  if len(aa)"'!=len(gg): nbad+=1; continue
  for i,(a,(gt,gp)) in enumerate(zip(aa,gg)):
   if a['"'text']"'!=gt: textbad.append((s,i,a['"'text'],gt))
   pp=a['polygon']
   if len(pp)"'!=len(gp) or max((abs(x-u) for q,r in zip(pp,gp) for x,u in zip(q,r)),default=0)>1e-4: polybad.append((s,i))
 extra=sorted(set(zm)-set(ann))
 print(name,'"'annimgs',len(ann),'zipimgs',len(zm),'missing',len(missing),'extra',len(extra),'countbad',nbad,'textbad',len(textbad),'polybad',len(polybad), 'examples',textbad[:2],extra[:3])
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 131ms:
satext 1000 {(512, 512)}
real 847 {(512, 512)}

 succeeded in 294ms:
satext annimgs 1000 zipimgs 1000 missing 0 extra 0 countbad 0 textbad 0 polybad 2206 examples [] []
real_jul annimgs 847 zipimgs 932 missing 0 extra 85 countbad 0 textbad 0 polybad 1857 examples [] ['0028_crop_1', '0031_crop_0', '0031_crop_1']
real_oct annimgs 847 zipimgs 847 missing 0 extra 0 countbad 0 textbad 0 polybad 1857 examples [] []

 succeeded in 879ms:
satext n 2206 degenerate 0 min heights/segwidth/quadarea [5.51872432 0.58852591 6.44314532] outw max p99 700.0 306.6499999999987 heightLQ min/max 1.5628272475059444 92.17974047196508 bad []
real n 1857 degenerate 0 min heights/segwidth/quadarea [7.63931697 1.05278251 2.37693076] outw max p99 421.0 221.8800000000001 heightLQ min/max 2.8007370179214495 115.60667179662707 bad []

exec
/bin/bash -lc "python - <<'PY'
import json,zipfile
for ap,zp,s in [('/mnt/nvme1n1/unit_dataset/satext/test_ann.json','/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip','sa_827563_crop_0'),('/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json','/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_test.zip','P1160820_x4_42_crop_0')]:
 r=json.load(open(ap))[s]; aa=[t for k,v in r.items() if isinstance(v,dict) for t in v.get('text_instances',[])]; line=zipfile.ZipFile(zp).read(s+'.txt').decode().splitlines()[0]; a,t=line.split(',####'); v=list(map(float,a.split(','))); gp=[v[i:i+2] for i in range(0,len(v),2)]
 print('\\n',s,aa[0]['text'],t);print('ann',aa[0]['polygon']); print('gt ',gp)
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 23ms:

 sa_827563_crop_0 3 3
ann [[362.736328125, 294.075439453125], [364.1296081542969, 294.1551513671875], [366.2107849121094, 294.13525390625], [368.6632080078125, 294.18487548828125], [370.9444580078125, 294.2352600097656], [373.1321716308594, 294.21429443359375], [375.0459289550781, 294.294921875], [377.4096374511719, 294.40777587890625], [377.8731384277344, 312.3102722167969], [375.44903564453125, 312.6214904785156], [373.2958068847656, 312.65020751953125], [370.90191650390625, 312.50457763671875], [368.42547607421875, 312.2356262207031], [366.15692138671875, 312.0008850097656], [363.8669738769531, 311.6739807128906], [362.1334533691406, 311.4988708496094]]
gt  [[362.0, 311.0], [364.0, 312.0], [366.0, 312.0], [368.0, 312.0], [371.0, 313.0], [373.0, 313.0], [375.0, 313.0], [378.0, 312.0], [377.0, 294.0], [375.0, 294.0], [373.0, 294.0], [371.0, 294.0], [369.0, 294.0], [366.0, 294.0], [364.0, 294.0], [363.0, 294.0]]

 P1160820_x4_42_crop_0 5 5
ann [[244.92723083496094, 207.13490295410156], [250.20606994628906, 207.9492645263672], [257.4146423339844, 208.1531982421875], [264.069091796875, 208.5645294189453], [271.1648864746094, 208.803466796875], [278.0154113769531, 208.84849548339844], [284.5607604980469, 208.921630859375], [291.3207702636719, 208.74400329589844], [284.4854736328125, 285.93218994140625], [278.167236328125, 285.1023254394531], [270.6346435546875, 284.723876953125], [263.3583679199219, 284.39569091796875], [255.92495727539062, 283.681884765625], [248.58575439453125, 282.62176513671875], [242.03884887695312, 281.47357177734375], [235.87808227539062, 280.7308044433594]]
gt  [[235.87808227539062, 280.7308044433594], [242.03884887695312, 281.47357177734375], [248.58575439453125, 282.62176513671875], [255.92495727539062, 283.681884765625], [263.3583679199219, 284.39569091796875], [270.6346435546875, 284.723876953125], [278.167236328125, 285.1023254394531], [284.4854736328125, 285.93218994140625], [291.3207702636719, 208.74400329589844], [284.5607604980469, 208.921630859375], [278.0154113769531, 208.84849548339844], [271.1648864746094, 208.803466796875], [264.069091796875, 208.5645294189453], [257.4146423339844, 208.1531982421875], [250.20606994628906, 207.9492645263672], [244.92723083496094, 207.13490295410156]]

exec
/bin/bash -lc "python - <<'PY'
import json,unicodedata,collections
SPECIAL='"'!?.:,*"()·[]/'"\\''
def norm(s):
 s=unicodedata.normalize('NFKC',s or '').upper().strip()
 while s and s[0] in SPECIAL:s=s[1:]
 while s and s[-1] in SPECIAL:s=s[:-1]
 return s.strip()
for p in ['/mnt/nvme1n1/unit_dataset/satext/test_ann.json','/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json']:
 d=json.load(open(p)); xs=[t['text'] for r in d.values() for k,v in r.items() if isinstance(v,dict) for t in v.get('text_instances',[])];
 a=[s for s in xs if not all(32<=ord(c)<127 for c in s)]; b=[s for s in xs if not all(32<=ord(c)<127 for c in norm(s))]
 print(len(a),len(b),[repr(s)+' -> '+repr(norm(s)) for s in a if s not in b][:20])
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 21ms:
38 34 ["'Porschestraße' -> 'PORSCHESTRASSE'", "'Straße' -> 'STRASSE'", "'Tucholskystraße' -> 'TUCHOLSKYSTRASSE'", "'straße' -> 'STRASSE'"]
0 0 []

exec
/bin/bash -lc "nl -ba /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/lexicon_procesor.py | sed -n '1,190p'; sed -n '/copypaste:/p' /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1/v1_baseline/log.txt 2>/dev/null | tail -12 || true; find /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs -type f -name log.txt | head -1" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	import editdistance
     2	import numpy as np
     3	from numba import njit
     4	from numba.core import types
     5	from numba.typed import Dict
     6	
     7	@njit
     8	def weighted_edit_distance(word1: str, word2: str, scores: np.ndarray, ct_labels_inv):
     9	    m: int = len(word1)
    10	    n: int = len(word2)
    11	    dp = np.zeros((n+1, m+1), dtype=np.float32)
    12	    dp[0, :] = np.arange(m+1)
    13	    dp[:, 0] = np.arange(n+1)
    14	    for i in range(1, n + 1):  ## word2
    15	        for j in range(1, m + 1): ## word1
    16	            delect_cost = _ed_delete_cost(j-1, i-1, word1, word2, scores, ct_labels_inv)  ## delect a[i]
    17	            insert_cost = _ed_insert_cost(j-1, i-1, word1, word2, scores, ct_labels_inv)  ## insert b[j]
    18	            if word1[j - 1] != word2[i - 1]:
    19	                replace_cost = _ed_replace_cost(j-1, i-1, word1, word2, scores, ct_labels_inv) ## replace a[i] with b[j]
    20	            else:
    21	                replace_cost = 0
    22	            dp[i][j] = min(dp[i-1][j] + insert_cost, dp[i][j-1] + delect_cost, dp[i-1][j-1] + replace_cost)
    23	
    24	    return dp[n][m]
    25	
    26	@njit
    27	def _ed_delete_cost(j, i, word1, word2, scores, ct_labels_inv):
    28	    ## delete a[i]
    29	    return _get_score(scores[j], word1[j], ct_labels_inv)
    30	
    31	@njit
    32	def _ed_insert_cost(i, j, word1, word2, scores, ct_labels_inv):
    33	    ## insert b[j]
    34	    if i < len(word1) - 1:
    35	        return (_get_score(scores[i], word1[i], ct_labels_inv) + _get_score(scores[i+1], word1[i+1], ct_labels_inv))/2
    36	    else:
    37	        return _get_score(scores[i], word1[i], ct_labels_inv)
    38	
    39	@njit
    40	def _ed_replace_cost(i, j, word1, word2, scores, ct_labels_inv):
    41	    ## replace a[i] with b[j]
    42	    # if word1 == "eeatpisaababarait".upper():
    43	    #     print(scores[c2][i]/scores[c1][i])
    44	    return max(1 - _get_score(scores[i], word2[j], ct_labels_inv)/_get_score(scores[i], word1[i], ct_labels_inv)*5, 0)
    45	
    46	@njit
    47	def _get_score(scores, char, ct_labels_inv):
    48	    upper = ct_labels_inv[char.upper()]
    49	    lower = ct_labels_inv[char.lower()]
    50	    return max(scores[upper], scores[lower])
    51	
    52	class LexiconMatcher:
    53	    def __init__(self, dataset, lexicon_type, use_lexicon, ct_labels, weighted_ed=False):
    54	        self.use_lexicon = use_lexicon
    55	        self.lexicon_type = lexicon_type
    56	        self.dataset = dataset
    57	        self.ct_labels_inv = Dict.empty(
    58	            key_type=types.string,
    59	            value_type=types.int64,
    60	        )
    61	        for i, c in enumerate(ct_labels):
    62	            self.ct_labels_inv[c] = i
    63	        # maps char to index
    64	        self.is_full_lex_dataset = "totaltext" in dataset or "ctw1500" in dataset or "sam_text_test" in dataset or "samtext" in dataset or "real_benchmark" in dataset
    65	        self._load_lexicon(dataset, lexicon_type)
    66	        self.weighted_ed = weighted_ed
    67	
    68	    def find_match_word(self, rec_str, img_id=None, scores=None):
    69	        # breakpoint()
    70	        if not self.use_lexicon:
    71	            return rec_str
    72	        rec_str = rec_str.upper()
    73	        dist_min = 100
    74	        match_word = ''
    75	        match_dist = 100
    76	
    77	        lexicons = self.lexicons if self.lexicon_type != 3 else self.lexicons[img_id]
    78	        pairs = self.pairs if self.lexicon_type != 3 else self.pairs[img_id]
    79	
    80	        # scores of shape (seq_len, n_symbols) must be provided for weighted editdistance
    81	        assert not self.weighted_ed or scores is not None
    82	
    83	        for word in lexicons:
    84	            word = word.upper()
    85	            if self.weighted_ed:
    86	                ed = weighted_edit_distance(rec_str, word, scores, self.ct_labels_inv)
    87	            else:
    88	                ed = editdistance.eval(rec_str, word)
    89	            if ed < dist_min:
    90	                dist_min = ed
    91	                match_word = pairs[word]
    92	                match_dist = ed
    93	        
    94	        if self.is_full_lex_dataset:
    95	            # always return matched results for the full lexicon (for totaltext/ctw1500)
    96	            return match_word
    97	        else:
    98	            # filter unmatched words for icdar
    99	            return match_word if match_dist < 2.5 or self.lexicon_type == 1 else None
   100	
   101	    @staticmethod
   102	    def _get_lexicon_path(dataset):
   103	        if "icdar2015" in dataset:
   104	            g_lexicon_path = "datasets/evaluation/lexicons/ic15/GenericVocabulary_new.txt"
   105	            g_pairlist_path = "datasets/evaluation/lexicons/ic15/GenericVocabulary_pair_list.txt"
   106	            w_lexicon_path = "datasets/evaluation/lexicons/ic15/ch4_test_vocabulary_new.txt"
   107	            w_pairlist_path = "datasets/evaluation/lexicons/ic15/ch4_test_vocabulary_pair_list.txt"
   108	            s_lexicon_paths = [
   109	                (str(fid+1), f"datasets/evaluation/lexicons/ic15/new_strong_lexicon/new_voc_img_{fid+1}.txt") for fid in range(500)]
   110	            s_pairlist_paths = [
   111	                (str(fid+1), f"datasets/evaluation/lexicons/ic15/new_strong_lexicon/pair_voc_img_{fid+1}.txt") for fid in range(500)]
   112	        elif "totaltext" in dataset:
   113	            s_lexicon_paths = s_pairlist_paths = None
   114	            g_lexicon_path = "datasets/evaluation/lexicons/totaltext/tt_lexicon.txt"
   115	            g_pairlist_path = "datasets/evaluation/lexicons/totaltext/tt_pair_list.txt"
   116	            w_lexicon_path = "datasets/evaluation/lexicons/totaltext/weak_voc_new.txt"
   117	            w_pairlist_path = "datasets/evaluation/lexicons/totaltext/weak_voc_pair_list.txt"
   118	        elif "ctw1500" in dataset:
   119	            s_lexicon_paths = s_pairlist_paths = w_lexicon_path = w_pairlist_path = None
   120	            g_lexicon_path = "datasets/evaluation/lexicons/ctw1500/ctw1500_lexicon.txt"
   121	            g_pairlist_path = "datasets/evaluation/lexicons/ctw1500/ctw1500_pair_list.txt"
   122	        elif "sam_text_test" in dataset or "samtext" in dataset:
   123	            s_lexicon_paths = s_pairlist_paths = w_lexicon_path = w_pairlist_path = None
   124	            g_lexicon_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/sam_text_test_lexicon.txt"
   125	            g_pairlist_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/sam_text_test_pair_list.txt"
   126	        elif "real_benchmark" in dataset:
   127	            s_lexicon_paths = s_pairlist_paths = w_lexicon_path = w_pairlist_path = None
   128	            g_lexicon_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/real_benchmark_lexicon.txt"
   129	            g_pairlist_path = "/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/real_benchmark_pair_list.txt"
   130	        return g_lexicon_path, g_pairlist_path, w_lexicon_path, w_pairlist_path, s_lexicon_paths, s_pairlist_paths
   131	
   132	    def _load_lexicon(self, dataset, lexicon_type):
   133	        if not self.use_lexicon:
   134	            return
   135	        g_lexicon_path, g_pairlist_path, w_lexicon_path, w_pairlist_path, s_lexicon_path, s_pairlist_path = self._get_lexicon_path(
   136	            dataset)
   137	        if lexicon_type in (1, 2):
   138	            # generic/weak lexicon
   139	            lexicon_path = g_lexicon_path if lexicon_type == 1 else w_lexicon_path
   140	            pairlist_path = g_pairlist_path if lexicon_type == 1 else w_pairlist_path
   141	            if lexicon_path is None or pairlist_path is None:
   142	                self.use_lexicon = False
   143	                return
   144	            with open(pairlist_path) as fp:
   145	                pairs = dict()
   146	                for line in fp.readlines():
   147	                    line = line.strip()
   148	                    if self.is_full_lex_dataset:
   149	                        # might contain space in key word
   150	                        split = line.split(' ')
   151	                        half = len(split) // 2
   152	                        word = ' '.join(split[:half]).upper()
   153	                    else:
   154	                        word = line.split(' ')[0].upper()
   155	                    word_gt = line[len(word)+1:]
   156	                    pairs[word] = word_gt
   157	            with open(lexicon_path) as fp:
   158	                lexicons = []
   159	                for line in fp.readlines():
   160	                    lexicons.append(line.strip())
   161	            self.lexicons = lexicons
   162	            self.pairs = pairs
   163	        elif lexicon_type == 3:
   164	            # strong lexicon
   165	            if s_lexicon_path is None or s_pairlist_path is None:
   166	                self.use_lexicon = False
   167	                return
   168	            lexicons, pairlists = dict(), dict()
   169	            for (fid, lexicon_path), (_, pairlist_path) in zip(s_lexicon_path, s_pairlist_path):
   170	                with open(lexicon_path) as fp:
   171	                    lexicon = []
   172	                    for line in fp.readlines():
   173	                        lexicon.append(line.strip())
   174	                with open(pairlist_path) as fp:
   175	                    pairs = dict()
   176	                    for line in fp.readlines():
   177	                        line = line.strip()
   178	                        word = line.split(' ')[0].upper()
   179	                        word_gt = line[len(word)+1:]
   180	                        pairs[word] = word_gt
   181	                lexicons[fid] = lexicon
   182	                pairlists[fid] = pairs
   183	            self.lexicons = lexicons
   184	            self.pairs = pairlists
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/real_benchmark_default/a1s43_agentctx/log.txt
find: ‘standard output’: Broken pipe
find: write error

exec
/bin/bash -lc 'for f in /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/Base-SAM_text_test-Polygon.yaml /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/Base-SAM_text_test.yaml; do echo FILE:$f; nl -ba "$f"; done; rg -n "CUSTOM_DICT|LEXICON_TYPE|WEIGHTED_EDIT_DIST|TEST:|AUG:|INPUT:|MIN_SIZE_TEST|MAX_SIZE_TEST" /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/Base-TESTR.yaml /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/Base-BAText.yaml' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
FILE:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/Base-SAM_text_test-Polygon.yaml
     1	_BASE_: "../Base-TESTR.yaml" # Inherits general TESTR settings
     2	
     3	MODEL:
     4	  TRANSFORMER:
     5	    USE_POLYGON: True
     6	    NUM_CTRL_POINTS: 16       # Matches your 16-point polygons
     7	    NUM_CHARS: 25             # Max characters per instance (default)
     8	    VOC_SIZE: 96              # Assuming len(CTLABELS) = 96. Adjust if different.
     9	                              # This should be len(your_CTLABELS) + 1
    10	    LOSS:
    11	      POINT_TEXT_WEIGHT: 4.0  # Common setting for polygon models, can be tuned
    12	
    13	
    14	DATASETS:
    15	  # TRAIN: ("my_custom_100k_train",) # Uncomment and set if you have a training set
    16	  TEST: ("sam_text_test",)   # Replace with your registered test dataset name
    17	
    18	TEST:
    19	  USE_LEXICON: False
    20	  LEXICON_TYPE: 1 # Value doesn't matter if USE_LEXICON is False
    21	  # WORD_SPOTTING is handled by your TextEvaluator modification based on dataset name
    22	
FILE:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/Base-SAM_text_test.yaml
     1	_BASE_: "../Base-BAText.yaml" # Inherits general ABCNet/BAText settings
     2	
     3	MODEL:
     4	  # VOC_SIZE and CUSTOM_DICT will be inherited from Base-BAText.yaml (VOC_SIZE: 96, no CUSTOM_DICT)
     5	  # This is ONLY correct if the MODEL.WEIGHTS you intend to use was also trained with VOC_SIZE: 96.
     6	  # If model_v2_pretrain.pth used a different VOC_SIZE, you MUST override it here:
     7	  # BATEXT:
     8	  #   VOC_SIZE: <VOC_SIZE_OF_PRETRAINED_MODEL>
     9	  #   CUSTOM_DICT: "path/to/corresponding_ctlabels.pkl" # If VOC_SIZE is not 96
    10	
    11	  FCOS:
    12	    INFERENCE_TH_TEST: 0.45 # Tune this threshold for SAM_text_test. Default in Base-BAText is 0.45
    13	
    14	DATASETS:
    15	  # TRAIN: ("sam_text_train",) # If you had a training split for SAM_text_test
    16	  TEST: ("sam_text_test",)   # Default test set is the original SAM_text_test
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/Base-BAText.yaml:17:    INFERENCE_TH_TEST: 0.45
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/Base-BAText.yaml:24:INPUT:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/Base-BAText.yaml:28:  MIN_SIZE_TEST: 1000
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/Base-BAText.yaml:29:  MAX_SIZE_TEST: 1824
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/Base-TESTR.yaml:13:    INFERENCE_TH_TEST: 0.45
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/Base-TESTR.yaml:25:INPUT:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/Base-TESTR.yaml:29:  MIN_SIZE_TEST: 1600
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/Base-TESTR.yaml:30:  MAX_SIZE_TEST: 1824
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/Base-SAM_text_test-Polygon.yaml:16:  TEST: ("sam_text_test",)   # Replace with your registered test dataset name
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/Base-SAM_text_test-Polygon.yaml:18:TEST:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/Base-SAM_text_test-Polygon.yaml:20:  LEXICON_TYPE: 1 # Value doesn't matter if USE_LEXICON is False
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText.yaml:15:    INFERENCE_TH_TEST: 0.4 # Confidence threshold for predictions, tune as needed
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText.yaml:39:TEST:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon.yaml:15:    INFERENCE_TH_TEST: 0.4 # Confidence threshold for predictions, tune as needed
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon.yaml:39:TEST:
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml:15:    INFERENCE_TH_TEST: 0.4 # Confidence threshold for predictions, tune as needed
/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml:39:TEST:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText.yaml:36:    # POOLER_RESOLUTION, NUM_CHARS, VOC_SIZE, CUSTOM_DICT are inherited from Base-SAM_text_test.yaml (and its base)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText.yaml:47:TEST:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml:38:    # POOLER_RESOLUTION, NUM_CHARS, VOC_SIZE, CUSTOM_DICT are inherited from Base-SAM_text_test.yaml (and its base)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml:49:TEST:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml:53:#     EVAL_TYPE: 1 # Align this with LEXICON_TYPE for consistency if sort_detection uses it
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml:54:#     # ... VOC_SIZE, CUSTOM_DICT as needed for the checkpoint ...
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/Base-SAM_text_test.yaml:4:  # VOC_SIZE and CUSTOM_DICT will be inherited from Base-BAText.yaml (VOC_SIZE: 96, no CUSTOM_DICT)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/Base-SAM_text_test.yaml:9:  #   CUSTOM_DICT: "path/to/corresponding_ctlabels.pkl" # If VOC_SIZE is not 96
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/Base-SAM_text_test.yaml:12:    INFERENCE_TH_TEST: 0.45 # Tune this threshold for SAM_text_test. Default in Base-BAText is 0.45
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/Base-SAM_text_test.yaml:16:  TEST: ("sam_text_test",)   # Default test set is the original SAM_text_test
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_PretrainEval.yaml:36:    # POOLER_RESOLUTION, NUM_CHARS, VOC_SIZE, CUSTOM_DICT are inherited from Base-SAM_text_test.yaml (and its base)
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_PretrainEval.yaml:47:TEST:

exec
/bin/bash -lc "git show 47611d5:looped_eval/pipeline.py | nl -ba | sed -n '1,300p'; rg -n \"color_fix|to_uint8\" <(git show 47611d5:looped_eval/pipeline.py)" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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
7:  -> colour fix (released wavelet_color_fix / adain_color_fix).
326:def to_uint8(sr_tensor):
333:def color_fix(sr_u8, input_img, mode):
338:    fn = {'wavelet': ref.wavelet_color_fix, 'adain': ref.adain_color_fix}[mode]

exec
/bin/bash -lc "git show 47611d5:looped_eval/pipeline.py | nl -ba | sed -n '296,355p'; git show 47611d5:looped_eval/metrics.py | nl -ba | sed -n '1,180p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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

exec
/bin/bash -lc 'REVIEW_TMP=$(mktemp -d /tmp/loopedvosr-47611d5.XXXXXX)
git archive 47611d5 | tar -x -C "$REVIEW_TMP"
CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_eval_ocr.py
printf '"'%s\\n' \""'$REVIEW_TMP"' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 6039ms:
................FF                                                       [100%]
=================================== FAILURES ===================================
_______________________ test_export_images_all_and_named _______________________

tmp_path = PosixPath('/tmp/pytest-of-cvlab20/pytest-40/test_export_images_all_and_nam0')
monkeypatch = <_pytest.monkeypatch.MonkeyPatch object at 0x7fd3fcd149d0>

    def test_export_images_all_and_named(tmp_path, monkeypatch):
>       import test_eval_core as TC

tests/test_eval_ocr.py:246: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/assertion/rewrite.py:184: in exec_module
    exec(co, module.__dict__)
tests/test_eval_core.py:21: in <module>
    from looped_eval import pipeline as P  # noqa: E402
looped_eval/pipeline.py:32: in <module>
    import inference_vosr_onestep as ref  # noqa: E402  (released helpers; sets a cwd-relative hub dir)
inference_vosr_onestep.py:23: in <module>
    from models.lightningdit import LightningDiT
models/lightningdit.py:24: in <module>
    from .rmsnorm import RMSNorm
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

    # Copyright (c) Meta Platforms, Inc. and affiliates.
    # This software may be used and distributed according to the terms of the Llama 2 Community License Agreement.
    
    import math
    from dataclasses import dataclass
    from typing import Optional, Tuple
    
>   import fairscale.nn.model_parallel.initialize as fs_init
E   ModuleNotFoundError: No module named 'fairscale'

models/rmsnorm.py:8: ModuleNotFoundError
_____________________ test_export_name_check_against_coco ______________________

tmp_path = PosixPath('/tmp/pytest-of-cvlab20/pytest-40/test_export_name_check_against0')
monkeypatch = <_pytest.monkeypatch.MonkeyPatch object at 0x7fd3e92329f0>

    def test_export_name_check_against_coco(tmp_path, monkeypatch):
>       import eval_looped as E

tests/test_eval_ocr.py:273: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
eval_looped.py:26: in <module>
    from looped_eval.pipeline import Pipeline, resolve_checkpoint, to_uint8, color_fix, COLOR_FIXES, backbone_check
looped_eval/pipeline.py:32: in <module>
    import inference_vosr_onestep as ref  # noqa: E402  (released helpers; sets a cwd-relative hub dir)
inference_vosr_onestep.py:23: in <module>
    from models.lightningdit import LightningDiT
models/lightningdit.py:24: in <module>
    from .rmsnorm import RMSNorm
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

    # Copyright (c) Meta Platforms, Inc. and affiliates.
    # This software may be used and distributed according to the terms of the Llama 2 Community License Agreement.
    
    import math
    from dataclasses import dataclass
    from typing import Optional, Tuple
    
>   import fairscale.nn.model_parallel.initialize as fs_init
E   ModuleNotFoundError: No module named 'fairscale'

models/rmsnorm.py:8: ModuleNotFoundError
=============================== warnings summary ===============================
../../../../../home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63
  /home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
    import pynvml  # type: ignore[import]

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
=========================== short test summary info ============================
FAILED tests/test_eval_ocr.py::test_export_images_all_and_named - ModuleNotFo...
FAILED tests/test_eval_ocr.py::test_export_name_check_against_coco - ModuleNo...
2 failed, 16 passed, 1 warning in 4.88s
/tmp/loopedvosr-47611d5.PJVJcb

codex
In the isolated commit snapshot, 16 OCR tests pass; the two export tests do not execute because the default Python lacks the project’s pre-existing `fairscale` dependency while importing `eval_looped.py`. I’ll distinguish that environment limitation from code failures and rerun under the project environment if one is identifiable.
exec
/bin/bash -lc "ls -1 /home/cvlab20/anaconda3/envs | head -100; rg -n \"conda activate|env.*VOSR|fairscale\" project configs README* *.sh tests -g '*.md' -g '*.sh' -g '*.yml' -g '*.yaml' -g '*.py' | head -200" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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
rg: *.sh: No such file or directory (os error 2)
README.md:83:conda activate vosr
project/scripts/release_gpus.sh:4:# Python environment (/mnt/sde/hyunbin/LoopedVOSR/env/bin/...), i.e. our own jobs.
project/reviews/gate2_diag_r2_out.md:1906:PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='"'' TORCHDYNAMO_DISABLE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider tests/test_eval_core.py" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_diag_r2_out.md:4022:PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='"'' TORCHDYNAMO_DISABLE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider tests/test_eval_core.py tests/test_eval_mech.py" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_eval_r2_out.md:2843:/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider --basetemp /tmp/loopedvosr-g2e-r2 tests/test_eval_core.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_eval_r2_out.md:2849:/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c \"import sys; import eval_looped as e; sys.argv=['eval_looped.py','--ckpt','x','--seeds','-1','0','--nr_extra_seed','-1']; a=e.parse(); print(a.seeds, a.nr_extra_seed, {s: e.EVERY_SEED + (e.FIRST_SEED_ONLY if s == a.nr_extra_seed else []) for s in a.seeds})\"" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_eval_r4_out.md:4062:    import fairscale.nn.model_parallel.initialize as fs_init
project/reviews/gate2_eval_r4_out.md:4063:E   ModuleNotFoundError: No module named 'fairscale'
project/reviews/gate2_eval_r4_out.md:4076:The default Python cannot collect the suite because `fairscale` is absent, so the “31 pass” claim is not reproducible in that interpreter. I’ll locate the project’s usable environment and, independently, validate the changed paths with focused static/runtime checks.
project/reviews/gate2_eval_r4_out.md:4078:/bin/bash -lc "which -a python python3 pytest; conda env list 2>/dev/null || true; rg -n \"fairscale|pytest.*test_eval_core|conda|environment\" README.md requirements.txt ../plan.md . --glob '"'!preset/**'"' --glob '"'!*.pyc'"' | head -200" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_eval_r4_out.md:4171:requirements.txt:9:fairscale==0.4.13
project/reviews/gate2_eval_r4_out.md:4174:README.md:83:conda activate vosr
project/reviews/gate2_eval_r4_out.md:4175:./models/rmsnorm.py:8:import fairscale.nn.model_parallel.initialize as fs_init
project/reviews/gate2_eval_r4_out.md:4176:./models/rmsnorm.py:11:from fairscale.nn.model_parallel.layers import (
project/reviews/gate2_eval_r4_out.md:4177:./requirements.txt:9:fairscale==0.4.13
project/reviews/gate2_eval_r4_out.md:4181:./README.md:83:conda activate vosr
project/reviews/gate2_eval_r4_out.md:4184:/bin/bash -lc 'rg -n -C 3 "pytest -q tests/test_eval_core|22 passed|31 passed|18 passed|fairscale" /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r{1,2,3}_out.md | tail -160' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_eval_r4_out.md:4218:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-3177-/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider tests/test_eval_core.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_eval_r4_out.md:4249:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-2843-/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider --basetemp /tmp/loopedvosr-g2e-r2 tests/test_eval_core.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_eval_r4_out.md:4255:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-2849-/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c \"import sys; import eval_looped as e; sys.argv=['eval_looped.py','--ckpt','x','--seeds','-1','0','--nr_extra_seed','-1']; a=e.parse(); print(a.seeds, a.nr_extra_seed, {s: e.EVERY_SEED + (e.FIRST_SEED_ONLY if s == a.nr_extra_seed else []) for s in a.seeds})\"" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_eval_r4_out.md:4284:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:5224:    import fairscale.nn.model_parallel.initialize as fs_init
project/reviews/gate2_eval_r4_out.md:4285:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:5225:E   ModuleNotFoundError: No module named 'fairscale'
project/reviews/gate2_eval_r4_out.md:4293:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:5238:/bin/bash -lc "which python; python --version; ls -1 /home/cvlab20/anaconda3/envs 2>/dev/null | sed -n '1,80p'; find /home/cvlab20/anaconda3/envs -maxdepth 3 -type d -name fairscale 2>/dev/null | sed -n '1,40p'; find /mnt/sdf/hyunbin/LoopedVOSR/eval -maxdepth 4 -type f \\( -name '*.summary.json' -o -name '*.json' \\) -print | sort | sed -n '1,160p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_eval_r4_out.md:4301:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:6089:/bin/bash -lc "find /home/cvlab20/anaconda3/envs -path '*/site-packages/pyiqa' -type d -print 2>/dev/null | sed -n '1,80p'; find /home/cvlab20/anaconda3/envs -path '*/site-packages/fairscale' -type d -print 2>/dev/null | sed -n '1,80p'; for p in /home/cvlab20/anaconda3/envs/*/bin/python; do v="'$($p -c '"'import torch,sys; print(torch.__version__)' 2>/dev/null) && [ \""'$v" = "2.5.1+cu121" ] && echo "$p $v"; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_eval_r4_out.md:4309:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:6098:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/fairscale
project/reviews/gate2_eval_r4_out.md:4310:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:6099:/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages/fairscale
project/reviews/gate2_eval_r4_out.md:4318:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:7269:     9	fairscale==0.4.13
project/reviews/gate2_eval_r4_out.md:4326:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:7307:../reviews/gate2_train_r1_out.md:6411:mods=['torch','fairscale','timm','diffusers','pyiqa','accelerate','safetensors','webdataset']
project/reviews/gate2_eval_r4_out.md:4327:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:7308:../reviews/gate2_train_r1_out.md:6418:mods=['torch','fairscale','timm','diffusers','pyiqa','accelerate','safetensors','webdataset']
project/reviews/gate2_eval_r4_out.md:4334:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-7444-../reviews/gate2_train_r1_out.md:7842:nl -ba /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py | sed -n '125,165p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_eval_r4_out.md:4335:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:7445:../reviews/gate2_train_r1_out.md:7941:/bin/bash -lc 'for d in /home/cvlab20/anaconda3/envs/*/lib/python*/site-packages; do if [ -d "$d/fairscale" ] && [ -d "$d/diffusers" ] && [ -d "$d/accelerate" ] && [ -d "$d/pyiqa" ] && [ -d "$d/webdataset" ]; then echo "$d"; fi; done
project/reviews/gate2_eval_r4_out.md:4336:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:7446:../reviews/gate2_train_r1_out.md:7942:for d in /home/cvlab20/anaconda3/envs/*/lib/python*/site-packages; do if [ -d "$d/fairscale" ]; then printf '"'%s ' \""'$d"; for p in diffusers accelerate pyiqa webdataset; do [ -e "$d/$p" ] && printf '"'%s=Y ' \""'$p" || printf '"'%s=N ' \""'$p"; done; echo; fi; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_eval_r4_out.md:4342:/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TORCHDYNAMO_DISABLE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider --basetemp /tmp/loopedvosr-g2e-r4 tests/test_eval_core.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_eval_r4_out.md:4350:/bin/bash -lc "/mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pyflakes eval_looped.py looped_eval/*.py stage0/*.py tests/test_eval_core.py 2>&1 || true; command -v ruff || true; /mnt/sde/hyunbin/LoopedVOSR/env/bin/python - <<'PY'
project/reviews/gate2_eval_r3_out.md:3113:/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider tests/test_eval_core.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_eval_r3_out.md:3177:/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider tests/test_eval_core.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_diag_r3_out.md:1918:    import fairscale.nn.model_parallel.initialize as fs_init
project/reviews/gate2_diag_r3_out.md:1919:E   ModuleNotFoundError: No module named 'fairscale'
project/reviews/gate2_diag_r3_out.md:1932:The exact-commit test checkout is clean, but its test module cannot collect under the current base interpreter because `fairscale` is absent. The committed function itself has already passed the four direct cases plus an exhaustive set-oracle check; I’m checking whether the project’s intended environment is locally available before treating the collection error as infrastructure-only.
project/reviews/gate2_diag_r3_out.md:1934:/bin/bash -lc 'which -a python python3 pytest && ls -1 /home/cvlab20/anaconda3/envs 2>/dev/null && find /home/cvlab20/anaconda3/envs -maxdepth 3 -type f -name pytest 2>/dev/null | head -30' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_diag_r3_out.md:2025:/bin/bash -lc "/home/cvlab20/anaconda3/envs/mgld-vsr/bin/python -c 'import sys, fairscale, pytest, torch; print(sys.executable); print(torch.__version__); print(pytest.__version__)'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_diag_r3_out.md:2029:ModuleNotFoundError: No module named 'fairscale'
project/reviews/gate2_diag_r3_out.md:2032:/bin/bash -lc "find /home/cvlab20/anaconda3/envs -type d -path '*/site-packages/fairscale' -print 2>/dev/null" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_diag_r3_out.md:2034:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/fairscale
project/reviews/gate2_diag_r3_out.md:2035:/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages/fairscale
project/reviews/gate2_diag_r3_out.md:2038:/bin/bash -lc "/home/cvlab20/anaconda3/envs/pho_tair/bin/python -c 'import sys,fairscale,pytest,torch,numpy; print(sys.executable, torch.__version__, pytest.__version__)' && /home/cvlab20/anaconda3/envs/vbench/bin/python -c 'import sys,fairscale,pytest,torch,numpy; print(sys.executable, torch.__version__, pytest.__version__)'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_diag_r3_out.md:2065:/bin/bash -lc "/home/cvlab20/anaconda3/envs/vbench/bin/python -c 'import fairscale,safetensors,torch; print(torch.__version__)' ; /home/cvlab20/anaconda3/envs/pho_tair/bin/python -c 'import fairscale,safetensors,torch; print(torch.__version__)'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate1_r1_out.md:7083:     9	fairscale==0.4.13
project/reviews/gate1_r1_out.md:7156:    83	conda activate vosr
project/reviews/gate2_feedback_r2_out.md:3799:    import fairscale.nn.model_parallel.initialize as fs_init
project/reviews/gate2_feedback_r2_out.md:3800:E   ModuleNotFoundError: No module named 'fairscale'
project/reviews/gate2_feedback_r2_out.md:3807:/bin/bash -lc "which -a python python3 pytest; conda env list; rg -n \"fairscale|pytest\" requirements.txt README.md configs -g '*.yml' -g '*.txt' | head -80; ls -la /mnt/sde/hyunbin/LoopedVOSR" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_feedback_r2_out.md:3899:requirements.txt:9:fairscale==0.4.13
project/reviews/gate2_feedback_r2_out.md:3919:/bin/bash -lc 'ls -l /mnt/sde/hyunbin/LoopedVOSR/env/bin/python /mnt/sde/hyunbin/LoopedVOSR/env/bin/pytest; /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c "import torch, fairscale, timm, pytest; print(torch.__version__, torch.cuda.is_available(), fairscale.__version__)"' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_feedback_r2_out.md:3968:/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c \"import torch, fairscale, timm, pytest; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'fairscale', fairscale.__version__)\" && PYTHONDONTWRITEBYTECODE=1 TORCHDYNAMO_DISABLE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/pytest -q tests/test_looped.py -k 'autocast_bf16_all_gradients_present or autocast_gradients_match_fp32_direction or loss_sets_under_autocast_train_feedback' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_feedback_r2_out.md:3970:torch 2.5.1+cu121 cuda True fairscale 0.4.13
project/reviews/gate2_feedback_r2_out.md:4750:     8	import fairscale.nn.model_parallel.initialize as fs_init
project/reviews/gate2_feedback_r2_out.md:4753:    11	from fairscale.nn.model_parallel.layers import (
project/reviews/gate2_feedback_r2_out.md:4999:/bin/bash -lc "/mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c \"\\nimport sys, torch\\nsys.path[:0] = [\\\"tests\\\", \\\".\\\"]\\nimport test_looped as T\\nnames = [\\\"x_embedder.proj.weight\\\",\\\"t_embedder.mlp.0.weight\\\",\\\"r_embedder.mlp.0.weight\\\",\\\"t_block.1.weight\\\",\\\"layer_norm.weight\\\",\\\"mlp_ca.fc1.weight\\\",\\\"blocks.0.attn.qkv.weight\\\",\\\"blocks.1.mlp.w12.weight\\\",\\\"final_layer.linear.weight\\\",\\\"loop_fuse.weight\\\",\\\"loop_embed.proj.weight\\\"]\\nfor n_loops in (1,2,3,4):\\n    torch.manual_seed(0)\\n    m=T._looped(\\\"both\\\")\\n    tea=T.LightningDiT(**{**T.KW, \\\"auxiliary_time_cond\\\": False}).requires_grad_(False)\\n    v=T._vosr(); dec,lp=T._decoder_and_lpips()\\n    lq,hq,z=torch.randn(2,4,8,8),torch.randn(2,4,8,8),[torch.randn(2,16,32)]\\n    gt=torch.rand(2,3,16,16)*2-1\\n    with T._bf16():\\n        lb,_=v.loss_fm_distill_rcgm_improved(m,lq,hq,z,model_tea=tea,n_loops=n_loops)\\n        la,_=v.loss_recon_onestep(m,lq,z,gt,lambda q: dec(q/0.18215),lp,n_loops=n_loops)\\n    try:\\n        la.float().backward()\\n        status={n:(m.get_parameter(n).grad is not None and bool(m.get_parameter(n).grad.abs().sum())) for n in names}\\n        print(\\\"n\\\",n_loops,\\\"la_requires_grad\\\",la.requires_grad,status,flush=True)\\n    except Exception as e:\\n        print(\\\"n\\\",n_loops,\\\"la_requires_grad\\\",la.requires_grad,\\\"BACKWARD_ERROR\\\",type(e).__name__,str(e),flush=True)\\n\"" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_feedback_r2_out.md:5299:/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/pytest -q tests/test_looped.py::test_autocast_gradients_with_torch_compile_cpu --disable-warnings' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_feedback_r2_out.md:5945:/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 TORCHDYNAMO_DISABLE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/pytest -q tests/test_looped.py --disable-warnings' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_train_r1_out.md:6322:    import fairscale.nn.model_parallel.initialize as fs_init
project/reviews/gate2_train_r1_out.md:6323:E   ModuleNotFoundError: No module named 'fairscale'
project/reviews/gate2_train_r1_out.md:6337:find /home/cvlab20/anaconda3/envs -maxdepth 3 -path '*/site-packages/fairscale' -type d -print 2>/dev/null
project/reviews/gate2_train_r1_out.md:6338:rg -n \"conda|environment|fairscale|python\" README.md requirements* environment* 2>/dev/null | head -100" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_train_r1_out.md:6390:requirements.txt:9:fairscale==0.4.13
project/reviews/gate2_train_r1_out.md:6394:README.md:83:conda activate vosr
project/reviews/gate2_train_r1_out.md:6403:/bin/bash -lc "find /home/cvlab20/anaconda3/envs -path '*/site-packages/fairscale' -type d -print 2>/dev/null | head -30
project/reviews/gate2_train_r1_out.md:6404:find /mnt/nvme1n1/hyunbin -path '*/site-packages/fairscale' -type d -print 2>/dev/null | head -30" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_train_r1_out.md:6406:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/fairscale
project/reviews/gate2_train_r1_out.md:6407:/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages/fairscale
project/reviews/gate2_train_r1_out.md:6411:mods=['torch','fairscale','timm','diffusers','pyiqa','accelerate','safetensors','webdataset']
project/reviews/gate2_train_r1_out.md:6418:mods=['torch','fairscale','timm','diffusers','pyiqa','accelerate','safetensors','webdataset']
project/reviews/gate2_train_r1_out.md:6430:fairscale ok 0.4.13
project/reviews/gate2_train_r1_out.md:6438:fairscale ok 0.4.4
project/reviews/gate2_train_r1_out.md:7506:rg -n \"class Metric|as_loss|lpips-vgg\" /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa -g '*.py' -g '*.yml' | head -80" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_train_r1_out.md:7581:nl -ba /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/models/archs/lpips_arch.py | sed -n '120,260p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_train_r1_out.md:7732:rg -n \"def set_random_seed\" /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa -g '*.py'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_train_r1_out.md:7842:nl -ba /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py | sed -n '125,165p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_train_r1_out.md:7941:/bin/bash -lc 'for d in /home/cvlab20/anaconda3/envs/*/lib/python*/site-packages; do if [ -d "$d/fairscale" ] && [ -d "$d/diffusers" ] && [ -d "$d/accelerate" ] && [ -d "$d/pyiqa" ] && [ -d "$d/webdataset" ]; then echo "$d"; fi; done
project/reviews/gate2_train_r1_out.md:7942:for d in /home/cvlab20/anaconda3/envs/*/lib/python*/site-packages; do if [ -d "$d/fairscale" ]; then printf '"'%s ' \""'$d"; for p in diffusers accelerate pyiqa webdataset; do [ -e "$d/$p" ] && printf '"'%s=Y ' \""'$p" || printf '"'%s=N ' \""'$p"; done; echo; fi; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_train_r1_out.md:8151:Static tracing confirms the A/C decoder scaling and image ranges are consistent with the lightweight SD2 decoder, and every B/C student call receives the same loop count while teacher calls remain unlooped. The repository’s documented test command cannot collect in the current default Python environment (missing `fairscale`, then an incompatible `diffusers` stack), so I’m separately exercising the core loop/loss tests with only the decoder dependency isolated; I’ll distinguish that from the unmodified-suite result.
project/reviews/gate2_train_r1_out.md:10140:- The core isolated loop/loss checks passed 25 tests; a real four-forward RCGM DDP smoke test also completed for loop counts 1 and 2. The repository’s unmodified pytest command could not collect in the current default shell because its installed dependency environment lacks `fairscale` and has an incompatible `diffusers` stack.
project/reviews/gate2_train_r1_out.md:10200:- The core isolated loop/loss checks passed 25 tests; a real four-forward RCGM DDP smoke test also completed for loop counts 1 and 2. The repository’s unmodified pytest command could not collect in the current default shell because its installed dependency environment lacks `fairscale` and has an incompatible `diffusers` stack.
project/reviews/gate2_eval_r1_out.md:5224:    import fairscale.nn.model_parallel.initialize as fs_init
project/reviews/gate2_eval_r1_out.md:5225:E   ModuleNotFoundError: No module named 'fairscale'
project/reviews/gate2_eval_r1_out.md:5238:/bin/bash -lc "which python; python --version; ls -1 /home/cvlab20/anaconda3/envs 2>/dev/null | sed -n '1,80p'; find /home/cvlab20/anaconda3/envs -maxdepth 3 -type d -name fairscale 2>/dev/null | sed -n '1,40p'; find /mnt/sdf/hyunbin/LoopedVOSR/eval -maxdepth 4 -type f \\( -name '*.summary.json' -o -name '*.json' \\) -print | sort | sed -n '1,160p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_eval_r1_out.md:6089:/bin/bash -lc "find /home/cvlab20/anaconda3/envs -path '*/site-packages/pyiqa' -type d -print 2>/dev/null | sed -n '1,80p'; find /home/cvlab20/anaconda3/envs -path '*/site-packages/fairscale' -type d -print 2>/dev/null | sed -n '1,80p'; for p in /home/cvlab20/anaconda3/envs/*/bin/python; do v="'$($p -c '"'import torch,sys; print(torch.__version__)' 2>/dev/null) && [ \""'$v" = "2.5.1+cu121" ] && echo "$p $v"; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_eval_r1_out.md:6098:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/fairscale
project/reviews/gate2_eval_r1_out.md:6099:/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages/fairscale
project/reviews/gate2_eval_r1_out.md:6104:/bin/bash -lc 'for e in pho_unit vbench pho_mvr pho_tair pho_dit4sr vidqual pho_fmri_eeg; do p=/home/cvlab20/anaconda3/envs/$e/bin/python; echo -n "$e "; $p -c '"'import torch,pyiqa; print(torch.__version__, getattr(pyiqa,\"__version__\",\"?\"))' 2>&1 | tail -n 1; done" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_eval_r1_out.md:6164:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:6104:/bin/bash -lc 'for e in pho_unit vbench pho_mvr pho_tair pho_dit4sr vidqual pho_fmri_eeg; do p=/home/cvlab20/anaconda3/envs/$e/bin/python; echo -n "$e "; $p -c '"'import torch,pyiqa; print(torch.__version__, getattr(pyiqa,\"__version__\",\"?\"))' 2>&1 | tail -n 1; done" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_eval_r1_out.md:6168:/bin/bash -lc "nl -ba ../logs/eval_queue2.sh | sed -n '1,160p'; rg -n '"'^PY=|pho_unit|conda'"' ../logs -g '*.sh' -g '*.log' | sed -n '1,160p'; /home/cvlab20/anaconda3/envs/pho_unit/bin/python -c 'import torch; print(torch.__version__)'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_eval_r1_out.md:6209:/bin/bash -lc 'CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider tests/test_eval_core.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_eval_r1_out.md:6215:/bin/bash -lc 'PY=/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa; rg -n "class InferenceModel|def create_metric|metric_mode|set_reduction|reduction|class PSNR|class SSIM|color_space|test_y_channel|ssimc|psnry" "$PY" | sed -n '"'1,260p'; nl -ba \""'$PY/api_helpers.py" | sed -n '"'1,260p'; rg -n \"ssimc:|psnry:|musiq:|maniqa:|lpips:\" \""'$PY/default_model_configs.py" "$PY" -g '"'*.yml' -g '*.py' | sed -n '1,200p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_eval_r1_out.md:6560:/bin/bash -lc "nl -ba /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/models/inference_model.py | sed -n '1,180p'; nl -ba /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/default_model_configs.py | sed -n '90,160p'; /mnt/sde/hyunbin/LoopedVOSR/env/bin/python - <<'PY'
project/reviews/gate2_eval_r1_out.md:7118:/bin/bash -lc "rg -n \"def forward|training|rand|crop|unfold|resize\" /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/maniqa_arch.py /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py | sed -n '1,260p'; nl -ba /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/maniqa_arch.py | sed -n '250,390p'; nl -ba /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/archs/musiq_arch.py | sed -n '350,490p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_eval_r1_out.md:7269:     9	fairscale==0.4.13
project/reviews/gate2_eval_r1_out.md:7307:../reviews/gate2_train_r1_out.md:6411:mods=['torch','fairscale','timm','diffusers','pyiqa','accelerate','safetensors','webdataset']
project/reviews/gate2_eval_r1_out.md:7308:../reviews/gate2_train_r1_out.md:6418:mods=['torch','fairscale','timm','diffusers','pyiqa','accelerate','safetensors','webdataset']
project/reviews/gate2_eval_r1_out.md:7317:../reviews/gate2_train_r1_out.md:7506:rg -n \"class Metric|as_loss|lpips-vgg\" /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa -g '*.py' -g '*.yml' | head -80" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_eval_r1_out.md:7328:../reviews/gate2_train_r1_out.md:7581:nl -ba /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/models/archs/lpips_arch.py | sed -n '120,260p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_eval_r1_out.md:7337:../reviews/gate2_train_r1_out.md:7732:rg -n \"def set_random_seed\" /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa -g '*.py'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_eval_r1_out.md:7444:../reviews/gate2_train_r1_out.md:7842:nl -ba /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py | sed -n '125,165p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_eval_r1_out.md:7445:../reviews/gate2_train_r1_out.md:7941:/bin/bash -lc 'for d in /home/cvlab20/anaconda3/envs/*/lib/python*/site-packages; do if [ -d "$d/fairscale" ] && [ -d "$d/diffusers" ] && [ -d "$d/accelerate" ] && [ -d "$d/pyiqa" ] && [ -d "$d/webdataset" ]; then echo "$d"; fi; done
project/reviews/gate2_eval_r1_out.md:7446:../reviews/gate2_train_r1_out.md:7942:for d in /home/cvlab20/anaconda3/envs/*/lib/python*/site-packages; do if [ -d "$d/fairscale" ]; then printf '"'%s ' \""'$d"; for p in diffusers accelerate pyiqa webdataset; do [ -e "$d/$p" ] && printf '"'%s=Y ' \""'$p" || printf '"'%s=N ' \""'$p"; done; echo; fi; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_feedback_r1_out.md:7475:    import fairscale.nn.model_parallel.initialize as fs_init
project/reviews/gate2_feedback_r1_out.md:7476:E   ModuleNotFoundError: No module named 'fairscale'
project/reviews/gate2_feedback_r1_out.md:7492:    import fairscale.nn.model_parallel.initialize as fs_init
project/reviews/gate2_feedback_r1_out.md:7493:E   ModuleNotFoundError: No module named 'fairscale'
project/reviews/gate2_feedback_r1_out.md:7508:conda env list' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_feedback_r1_out.md:7522:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r4_out.md:4078:/bin/bash -lc "which -a python python3 pytest; conda env list 2>/dev/null || true; rg -n \"fairscale|pytest.*test_eval_core|conda|environment\" README.md requirements.txt ../plan.md . --glob '"'!preset/**'"' --glob '"'!*.pyc'"' | head -200" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_feedback_r1_out.md:7524:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r4_out.md:4184:/bin/bash -lc 'rg -n -C 3 "pytest -q tests/test_eval_core|22 passed|31 passed|18 passed|fairscale" /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r{1,2,3}_out.md | tail -160' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_feedback_r1_out.md:7527:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r4_out.md:4218:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-3177-/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider tests/test_eval_core.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_feedback_r1_out.md:7531:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r4_out.md:4249:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-2843-/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider --basetemp /tmp/loopedvosr-g2e-r2 tests/test_eval_core.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_feedback_r1_out.md:7534:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r4_out.md:4342:/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TORCHDYNAMO_DISABLE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider --basetemp /tmp/loopedvosr-g2e-r4 tests/test_eval_core.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_feedback_r1_out.md:7535:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r4_out.md:4350:/bin/bash -lc "/mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pyflakes eval_looped.py looped_eval/*.py stage0/*.py tests/test_eval_core.py 2>&1 || true; command -v ruff || true; /mnt/sde/hyunbin/LoopedVOSR/env/bin/python - <<'PY'
project/reviews/gate2_feedback_r1_out.md:7571:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_out.md:5516:/bin/bash -lc "rg -n 'conda|activate|python .*test_looped|fairscale|VOSR' README.md plan.md reviews -g '*.md' | head -200" in /mnt/sde/hyunbin/LoopedVOSR
project/reviews/gate2_feedback_r1_out.md:7677:The first test attempt used the machine’s base Python and failed during collection because that interpreter lacks `fairscale`; this is an environment mismatch, not a code failure. The project’s dedicated environment is documented in the prior review logs, so I’m rerunning the same suites there.
project/reviews/gate2_feedback_r1_out.md:7679:/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider --basetemp /tmp/loopedvosr-g2f-r1 tests/test_looped.py tests/test_eval_core.py" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_feedback_r1_out.md:8173:nl -ba /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/timm/layers/patch_embed.py | sed -n '20,150p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_feedback_r1_out.md:8545:/mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m py_compile models/lightningdit.py train_vosr_distill.py vosr.py looped_eval/pipeline.py eval_looped.py stage0/assert_equivalence.py tests/test_looped.py tests/test_eval_core.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_feedback_r1_out.md:8694:rg -n \"autocast_handler|AutocastKwargs\" /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/accelerate/accelerator.py | head -50" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_feedback_r1_out.md:8697:/bin/bash -lc 'rg -n "AutocastKwargs|cache_enabled" /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/accelerate/utils/dataclasses.py /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/accelerate/accelerator.py /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/accelerate/utils/modeling.py | head -80
project/reviews/gate2_feedback_r1_out.md:8698:rg -n "clear_autocast_cache" /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/__init__.py /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/amp /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/cuda/amp | head -40' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_feedback_r1_out.md:8716:nl -ba /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/amp/autocast_mode.py | sed -n '340,372p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_feedback_r3_out.md:274:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:8698:rg -n "clear_autocast_cache" /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/__init__.py /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/amp /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/cuda/amp | head -40' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_feedback_r3_out.md:4920:/bin/bash -lc 'ls -ld /tmp /var/tmp /mnt/sde/hyunbin/LoopedVOSR/env/bin/python 2>&1; df -h /tmp /mnt/sde 2>&1; /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_feedback_r3_out.md:4973:/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q tests/test_looped.py -k 'set_c_each_term_trains_every_module or gradient_call_is_self_contained or unlooped_control_set_c_matches_upstream_head' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_feedback_r3_out.md:5289:/bin/bash -lc "TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q tests/test_looped.py -k 'autocast_gradients_with_torch_compile_cpu or set_c_isolated_terms_with_torch_compile_cpu' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_feedback_r3_out.md:5680:/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:tests /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c \"import torch, test_looped as T; torch.cuda.get_rng_state=lambda *a,**k:None; torch.cuda.set_rng_state=lambda *a,**k:None; [(lambda m,terms: print(mode, {term:[n for n,g in zip([x for x,_ in m.named_parameters() if not(term=='v' and x.startswith('r_embedder'))], torch.autograd.grad(terms[term].float(),[p for n,p in m.named_parameters() if not(term=='v' and n.startswith('r_embedder'))],retain_graph=True,allow_unused=True)) if g is None or g.abs().sum()==0] for term in ('A','u','v')}))(T._looped(mode,norm), None) for mode,norm in []]\"" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_feedback_r3_out.md:5867:/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q tests/test_looped.py -k 'zero_fuse_equivalence or feedback_zero_init_equivalence or default_hidden_mode_matches_previous_algorithm or default_model_bit_identical_to_upstream_head or sampler_deterministic_uniform_and_isolated' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_train_r2_out.md:195:- The core isolated loop/loss checks passed 25 tests; a real four-forward RCGM DDP smoke test also completed for loop counts 1 and 2. The repository’s unmodified pytest command could not collect in the current default shell because its installed dependency environment lacks `fairscale` and has an incompatible `diffusers` stack.
project/reviews/gate2_train_r2_out.md:255:- The core isolated loop/loss checks passed 25 tests; a real four-forward RCGM DDP smoke test also completed for loop counts 1 and 2. The repository’s unmodified pytest command could not collect in the current default shell because its installed dependency environment lacks `fairscale` and has an incompatible `diffusers` stack.
project/reviews/gate2_train_r2_out.md:5402:    import fairscale.nn.model_parallel.initialize as fs_init
project/reviews/gate2_train_r2_out.md:5403:E   ModuleNotFoundError: No module named 'fairscale'
project/reviews/gate2_train_r2_out.md:5416:The test runner reaches collection but the default Python environment lacks `fairscale`, matching the prior environment limitation; this is not a code failure. I’ll still validate the new pure helpers and syntax through targeted import stubs/static checks, and I’ll report the full-suite limitation explicitly rather than treating it as passing evidence.
project/reviews/gate2_train_r2_out.md:5418:/bin/bash -lc 'find /home/cvlab20/anaconda3/envs -maxdepth 2 -type f -name python -o -name pytest 2>/dev/null | sort | head -100' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_train_r2_out.md:5424:/bin/bash -lc 'conda env list' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_train_r2_out.md:5516:/bin/bash -lc "rg -n 'conda|activate|python .*test_looped|fairscale|VOSR' README.md plan.md reviews -g '*.md' | head -200" in /mnt/sde/hyunbin/LoopedVOSR
project/reviews/gate2_train_r2_out.md:5565:reviews/gate2_train_r2_out.md:195:- The core isolated loop/loss checks passed 25 tests; a real four-forward RCGM DDP smoke test also completed for loop counts 1 and 2. The repository’s unmodified pytest command could not collect in the current default shell because its installed dependency environment lacks `fairscale` and has an incompatible `diffusers` stack.
project/reviews/gate2_train_r2_out.md:5576:reviews/gate2_train_r2_out.md:255:- The core isolated loop/loss checks passed 25 tests; a real four-forward RCGM DDP smoke test also completed for loop counts 1 and 2. The repository’s unmodified pytest command could not collect in the current default shell because its installed dependency environment lacks `fairscale` and has an incompatible `diffusers` stack.
project/reviews/gate2_train_r2_out.md:5702:reviews/gate2_train_r2_out.md:5402:    import fairscale.nn.model_parallel.initialize as fs_init
project/reviews/gate2_train_r2_out.md:5703:reviews/gate2_train_r2_out.md:5403:E   ModuleNotFoundError: No module named 'fairscale'
project/reviews/gate2_train_r2_out.md:5706:reviews/gate2_train_r2_out.md:5416:The test runner reaches collection but the default Python environment lacks `fairscale`, matching the prior environment limitation; this is not a code failure. I’ll still validate the new pure helpers and syntax through targeted import stubs/static checks, and I’ll report the full-suite limitation explicitly rather than treating it as passing evidence.
project/reviews/gate2_train_r2_out.md:5707:reviews/gate2_train_r2_out.md:5418:/bin/bash -lc 'find /home/cvlab20/anaconda3/envs -maxdepth 2 -type f -name python -o -name pytest 2>/dev/null | sort | head -100' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_train_r2_out.md:5709:reviews/gate2_train_r2_out.md:5424:/bin/bash -lc 'conda env list' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_train_r2_out.md:5721:/bin/bash -lc 'for d in /home/cvlab20/anaconda3/envs/* /mnt/sde/hyunbin/lipforcing/env; do if [ -x "$d/bin/python" ]; then printf '"'%s ' \""'$d"; "$d/bin/python" -c '"'import importlib.util; print(bool(importlib.util.find_spec(\"fairscale\")), bool(importlib.util.find_spec(\"diffusers\")), bool(importlib.util.find_spec(\"pytest\")))' 2>/dev/null || echo error; fi; done" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_train_r2_out.md:5800:/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 /home/cvlab20/anaconda3/envs/vbench/bin/python -c "import torch,timm; from models.lightningdit import LightningDiT; print(torch.__version__, timm.__version__)"' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_train_r2_out.md:5802:/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 /home/cvlab20/anaconda3/envs/pho_tair/bin/python -c "import torch,timm; from models.lightningdit import LightningDiT; print(torch.__version__, timm.__version__)"' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_train_r2_out.md:6973:The scoped files pass AST parsing and `git diff --check`. The full CPU test file could not collect in the current interpreter because `fairscale` is absent; the GPU script was reviewed but not launched.
project/reviews/gate2_train_r2_out.md:7018:The scoped files pass AST parsing and `git diff --check`. The full CPU test file could not collect in the current interpreter because `fairscale` is absent; the GPU script was reviewed but not launched.
project/reviews/gate2_bptt_r1_out.md:4630:    import fairscale.nn.model_parallel.initialize as fs_init
project/reviews/gate2_bptt_r1_out.md:4631:ModuleNotFoundError: No module named 'fairscale'
project/reviews/gate2_bptt_r1_out.md:4634:/bin/bash -lc "rg -n \"conda|python.*pytest|fairscale|PYTHONPATH\" project/reviews/gate2_feedback_r3_out.md | tail -n 80; command -v python; ls -d /home/cvlab20/anaconda3/envs/* 2>/dev/null | sed -n '1,100p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_bptt_r1_out.md:4662:4973:/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q tests/test_looped.py -k 'set_c_each_term_trains_every_module or gradient_call_is_self_contained or unlooped_control_set_c_matches_upstream_head' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_bptt_r1_out.md:4663:5289:/bin/bash -lc "TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q tests/test_looped.py -k 'autocast_gradients_with_torch_compile_cpu or set_c_isolated_terms_with_torch_compile_cpu' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_bptt_r1_out.md:4665:5680:/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:tests /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c \"import torch, test_looped as T; torch.cuda.get_rng_state=lambda *a,**k:None; torch.cuda.set_rng_state=lambda *a,**k:None; [(lambda m,terms: print(mode, {term:[n for n,g in zip([x for x,_ in m.named_parameters() if not(term=='v' and x.startswith('r_embedder'))], torch.autograd.grad(terms[term].float(),[p for n,p in m.named_parameters() if not(term=='v' and n.startswith('r_embedder'))],retain_graph=True,allow_unused=True)) if g is None or g.abs().sum()==0] for term in ('A','u','v')}))(T._looped(mode,norm), None) for mode,norm in []]\"" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_bptt_r1_out.md:4669:5867:/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q tests/test_looped.py -k 'zero_fuse_equivalence or feedback_zero_init_equivalence or default_hidden_mode_matches_previous_algorithm or default_model_bit_identical_to_upstream_head or sampler_deterministic_uniform_and_isolated' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_bptt_r1_out.md:5217:/bin/bash -lc "TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q tests/test_looped.py -k 'grad_passes and not torch_compile' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_bptt_r1_out.md:5654:/bin/bash -lc "TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest --collect-only -q tests/test_looped.py -k 'grad_passes_match_unrolled_reference or grad_passes_bf16_match_uncached_autocast or grad_passes_bf16_extra_pass_contribution_kept or grad_passes_two_call_is_self_contained or bp2_config'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_bptt_r1_out.md:5749:/bin/bash -lc "TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q 'tests/test_looped.py::test_grad_passes_match_unrolled_reference[4-2-hidden-rms]' 'tests/test_looped.py::test_grad_passes_match_unrolled_reference[4-all-both-none]' 'tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[4-2-hq-none]' 'tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[4-all-hidden-rms]' 'tests/test_looped.py::test_grad_passes_two_call_is_self_contained[3-4-both-none]' 'tests/test_looped.py::test_grad_passes_bf16_extra_pass_contribution_kept[4-hq-none]' tests/test_looped.py::test_bp2_config --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_bptt_r1_out.md:5834:project/reviews/gate2_feedback_r3_out.md:4973:/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q tests/test_looped.py -k 'set_c_each_term_trains_every_module or gradient_call_is_self_contained or unlooped_control_set_c_matches_upstream_head' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_bptt_r1_out.md:5835:project/reviews/gate2_feedback_r3_out.md:5289:/bin/bash -lc "TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q tests/test_looped.py -k 'autocast_gradients_with_torch_compile_cpu or set_c_isolated_terms_with_torch_compile_cpu' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_bptt_r1_out.md:5852:project/reviews/gate2_feedback_r3_out.md:5867:/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q tests/test_looped.py -k 'zero_fuse_equivalence or feedback_zero_init_equivalence or default_hidden_mode_matches_previous_algorithm or default_model_bit_identical_to_upstream_head or sampler_deterministic_uniform_and_isolated' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_ocr_r1_out.md:4039:    45	   conda activate TESTR_tair       # or abcnet_tair, in ABCNetv2/
project/reviews/gate2_ocr_r1_out.md:8855:>   import fairscale.nn.model_parallel.initialize as fs_init
project/reviews/gate2_ocr_r1_out.md:8856:E   ModuleNotFoundError: No module named 'fairscale'
project/reviews/gate2_ocr_r1_out.md:8886:>   import fairscale.nn.model_parallel.initialize as fs_init
project/reviews/gate2_ocr_r1_out.md:8887:E   ModuleNotFoundError: No module named 'fairscale'
project/reviews/gate2_ocr_r1_out.md:8903:In the isolated commit snapshot, 16 OCR tests pass; the two export tests do not execute because the default Python lacks the project’s pre-existing `fairscale` dependency while importing `eval_looped.py`. I’ll distinguish that environment limitation from code failures and rerun under the project environment if one is identifiable.
project/reviews/gate2_diag_r1_out.md:7973:    import fairscale.nn.model_parallel.initialize as fs_init
project/reviews/gate2_diag_r1_out.md:7974:E   ModuleNotFoundError: No module named 'fairscale'
project/reviews/gate2_diag_r1_out.md:7987:The default Python cannot collect the suite because `fairscale` is absent, so the “31 pass” claim is not reproducible in that interpreter. I’ll locate the project’s usable environment and, independently, validate the changed paths with focused static/runtime checks.
project/reviews/gate2_diag_r1_out.md:7989:/bin/bash -lc "which -a python python3 pytest; conda env list 2>/dev/null || true; rg -n \"fairscale|pytest.*test_eval_core|conda|environment\" README.md requirements.txt ../plan.md . --glob '"'!preset/**'"' --glob '"'!*.pyc'"' | head -200" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_diag_r1_out.md:8082:requirements.txt:9:fairscale==0.4.13
project/reviews/gate2_diag_r1_out.md:8085:README.md:83:conda activate vosr
project/reviews/gate2_diag_r1_out.md:8086:./models/rmsnorm.py:8:import fairscale.nn.model_parallel.initialize as fs_init
project/reviews/gate2_diag_r1_out.md:8087:./models/rmsnorm.py:11:from fairscale.nn.model_parallel.layers import (
project/reviews/gate2_diag_r1_out.md:8088:./requirements.txt:9:fairscale==0.4.13
project/reviews/gate2_diag_r1_out.md:8092:./README.md:83:conda activate vosr
project/reviews/gate2_diag_r1_out.md:8095:/bin/bash -lc 'rg -n -C 3 "pytest -q tests/test_eval_core|22 passed|31 passed|18 passed|fairscale" /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r{1,2,3}_out.md | tail -160' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_diag_r1_out.md:8129:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-3177-/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider tests/test_eval_core.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_diag_r1_out.md:8160:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-2843-/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider --basetemp /tmp/loopedvosr-g2e-r2 tests/test_eval_core.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_diag_r1_out.md:8166:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-2849-/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c \"import sys; import eval_looped as e; sys.argv=['eval_looped.py','--ckpt','x','--seeds','-1','0','--nr_extra_seed','-1']; a=e.parse(); print(a.seeds, a.nr_extra_seed, {s: e.EVERY_SEED + (e.FIRST_SEED_ONLY if s == a.nr_extra_seed else []) for s in a.seeds})\"" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_diag_r1_out.md:8195:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:5224:    import fairscale.nn.model_parallel.initialize as fs_init
project/reviews/gate2_diag_r1_out.md:8196:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:5225:E   ModuleNotFoundError: No module named 'fairscale'
project/reviews/gate2_diag_r1_out.md:8204:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:5238:/bin/bash -lc "which python; python --version; ls -1 /home/cvlab20/anaconda3/envs 2>/dev/null | sed -n '1,80p'; find /home/cvlab20/anaconda3/envs -maxdepth 3 -type d -name fairscale 2>/dev/null | sed -n '1,40p'; find /mnt/sdf/hyunbin/LoopedVOSR/eval -maxdepth 4 -type f \\( -name '*.summary.json' -o -name '*.json' \\) -print | sort | sed -n '1,160p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_diag_r1_out.md:8212:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:6089:/bin/bash -lc "find /home/cvlab20/anaconda3/envs -path '*/site-packages/pyiqa' -type d -print 2>/dev/null | sed -n '1,80p'; find /home/cvlab20/anaconda3/envs -path '*/site-packages/fairscale' -type d -print 2>/dev/null | sed -n '1,80p'; for p in /home/cvlab20/anaconda3/envs/*/bin/python; do v="'$($p -c '"'import torch,sys; print(torch.__version__)' 2>/dev/null) && [ \""'$v" = "2.5.1+cu121" ] && echo "$p $v"; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_diag_r1_out.md:8220:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:6098:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/fairscale
project/reviews/gate2_diag_r1_out.md:8221:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:6099:/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages/fairscale
project/reviews/gate2_diag_r1_out.md:8229:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:7269:     9	fairscale==0.4.13
project/reviews/gate2_diag_r1_out.md:8237:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:7307:../reviews/gate2_train_r1_out.md:6411:mods=['torch','fairscale','timm','diffusers','pyiqa','accelerate','safetensors','webdataset']
project/reviews/gate2_diag_r1_out.md:8238:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:7308:../reviews/gate2_train_r1_out.md:6418:mods=['torch','fairscale','timm','diffusers','pyiqa','accelerate','safetensors','webdataset']
project/reviews/gate2_diag_r1_out.md:8245:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-7444-../reviews/gate2_train_r1_out.md:7842:nl -ba /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py | sed -n '125,165p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_diag_r1_out.md:8246:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:7445:../reviews/gate2_train_r1_out.md:7941:/bin/bash -lc 'for d in /home/cvlab20/anaconda3/envs/*/lib/python*/site-packages; do if [ -d "$d/fairscale" ] && [ -d "$d/diffusers" ] && [ -d "$d/accelerate" ] && [ -d "$d/pyiqa" ] && [ -d "$d/webdataset" ]; then echo "$d"; fi; done
project/reviews/gate2_diag_r1_out.md:8247:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:7446:../reviews/gate2_train_r1_out.md:7942:for d in /home/cvlab20/anaconda3/envs/*/lib/python*/site-packages; do if [ -d "$d/fairscale" ]; then printf '"'%s ' \""'$d"; for p in diffusers accelerate pyiqa webdataset; do [ -e "$d/$p" ] && printf '"'%s=Y ' \""'$p" || printf '"'%s=N ' \""'$p"; done; echo; fi; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_diag_r1_out.md:8253:/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TORCHDYNAMO_DISABLE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider --basetemp /tmp/loopedvosr-g2e-r4 tests/test_eval_core.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_diag_r1_out.md:8261:/bin/bash -lc "/mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pyflakes eval_looped.py looped_eval/*.py stage0/*.py tests/test_eval_core.py 2>&1 || true; command -v ruff || true; /mnt/sde/hyunbin/LoopedVOSR/env/bin/python - <<'PY'
project/reviews/gate2_diag_r1_out.md:8861:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:8698:rg -n "clear_autocast_cache" /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/__init__.py /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/amp /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/cuda/amp | head -40' in /mnt/sde/hyunbin/LoopedVOSR/VOSR

exec
/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TORCHDYNAMO_DISABLE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider --basetemp /tmp/loopedvosr-47611d5-pytest tests/test_eval_ocr.py' in /tmp/loopedvosr-47611d5.PJVJcb
 succeeded in 6352ms:
..................                                                       [100%]
18 passed in 5.41s

codex
The full isolated CPU suite passes under the project environment (18/18). I’ve also confirmed on a real TESTR output that summing `summary.csv` reproduces the logged protocol numbers to the four printed decimals, including the 932-image Real-Text protocol denominator. Next I’m exercising both launchers in `--check_only` mode and checking the TAIR tree’s mtime/content inventory before and after.
exec
/bin/bash -lc 'CHECK_ROOT=$(mktemp -d /tmp/tair-launch-check.XXXXXX)
find /mnt/nvme1n1/hyunbin/TAIR_eval -type f -printf '"'%p\\t%s\\t%T@\\n' | sort | sha256sum > \""'$CHECK_ROOT/before.sha"
for SPEC in '"'testr samtext_lv1 /mnt/nvme1n1/unit_dataset/satext/test /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR /home/cvlab20/anaconda3/envs/TESTR_tair/bin/python /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/totaltext_testr_R_50_polygon.pth /mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json' 'testr real_benchmark /mnt/nvme1n1/unit_dataset/real_text/HQ /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR /home/cvlab20/anaconda3/envs/TESTR_tair/bin/python /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/totaltext_testr_R_50_polygon.pth /mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json' 'abcnet samtext_lv3 /mnt/nvme1n1/unit_dataset/satext/test /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2 /home/cvlab20/anaconda3/envs/abcnet_tair/bin/python /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/model_v2_totaltext.pth /mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json' 'abcnet real_benchmark /mnt/nvme1n1/unit_dataset/real_text/HQ /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2 /home/cvlab20/anaconda3/envs/abcnet_tair/bin/python /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/model_v2_totaltext.pth /mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json'; do
  set -- "'$SPEC
  KIND=$1; NAME=$2; IMG=$3; REPO=$4; PY=$5; CFG=$6; WEIGHT=$7; COCO=$8
  mkdir -p "$CHECK_ROOT/$KIND-$NAME/work"
  (cd "$CHECK_ROOT/$KIND-$NAME/work" && "$PY" -I /tmp/loopedvosr-47611d5.PJVJcb/looped_eval/tair/launch.py --repo "$REPO" --config "$CFG" --weights "$WEIGHT" --name "${NAME}__reviewcheck" --coco_json "$COCO" --image_root "$IMG" --output_dir "$CHECK_ROOT/$KIND-$NAME/d2" --remap /mnt/dataset1/hyunbin/TAIR_eval=/mnt/nvme1n1/hyunbin/TAIR_eval --check_only) > "$CHECK_ROOT/$KIND-$NAME.log" 2>&1 || { sed -n '"'1,240p' \""'$CHECK_ROOT/$KIND-$NAME.log"; exit 1; }
  grep -E '"'TAIR_(REMAP|LAUNCH|CHECK)' \""'$CHECK_ROOT/$KIND-$NAME.log"
done
find /mnt/nvme1n1/hyunbin/TAIR_eval -type f -printf '"'%p\\t%s\\t%T@\\n' | sort | sha256sum > \""'$CHECK_ROOT/after.sha"
cmp "$CHECK_ROOT/before.sha" "$CHECK_ROOT/after.sha"
printf '"'TAIR_TREE_UNCHANGED %s\\n' \""'$CHECK_ROOT"' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 24436ms:
TAIR_LAUNCH adet=/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/__init__.py cwd=/tmp/tair-launch-check.jT3jIl/testr-samtext_lv1/work args=Namespace(config_file='/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml', dist_url='tcp://127.0.0.1:50153', eval_only=True, machine_rank=0, num_gpus=1, num_machines=1, opts=['DATASETS.TEST', "('samtext_lv1__reviewcheck',)", 'MODEL.WEIGHTS', '/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/totaltext_testr_R_50_polygon.pth', 'OUTPUT_DIR', '/tmp/tair-launch-check.jT3jIl/testr-samtext_lv1/d2'], resume=False)
TAIR_REMAP /mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/sam_text_test_pair_list.txt -> /mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/samtext/sam_text_test_pair_list.txt
TAIR_REMAP /mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/sam_text_test_lexicon.txt -> /mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/samtext/sam_text_test_lexicon.txt
TAIR_REMAP /mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip -> /mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip
TAIR_CHECK gt_zip=['/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip'] gt_files=[1000] n_images=1000 weights=/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/totaltext_testr_R_50_polygon.pth weights_exist=True
TAIR_LAUNCH adet=/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/__init__.py cwd=/tmp/tair-launch-check.jT3jIl/testr-real_benchmark/work args=Namespace(config_file='/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml', dist_url='tcp://127.0.0.1:50153', eval_only=True, machine_rank=0, num_gpus=1, num_machines=1, opts=['DATASETS.TEST', "('real_benchmark__reviewcheck',)", 'MODEL.WEIGHTS', '/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/totaltext_testr_R_50_polygon.pth', 'OUTPUT_DIR', '/tmp/tair-launch-check.jT3jIl/testr-real_benchmark/d2'], resume=False)
TAIR_REMAP /mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/real_benchmark_pair_list.txt -> /mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/real_benchmark_pair_list.txt
TAIR_REMAP /mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/real_benchmark_lexicon.txt -> /mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/real_benchmark_lexicon.txt
TAIR_REMAP /mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_test.zip -> /mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_test.zip
TAIR_CHECK gt_zip=['/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_test.zip'] gt_files=[932] n_images=847 weights=/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/totaltext_testr_R_50_polygon.pth weights_exist=True
TAIR_LAUNCH adet=/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/__init__.py cwd=/tmp/tair-launch-check.jT3jIl/abcnet-samtext_lv3/work args=Namespace(config_file='/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml', resume=False, eval_only=True, num_gpus=1, num_machines=1, machine_rank=0, dist_url='tcp://127.0.0.1:50153', opts=['DATASETS.TEST', "('samtext_lv3__reviewcheck',)", 'MODEL.WEIGHTS', '/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/model_v2_totaltext.pth', 'OUTPUT_DIR', '/tmp/tair-launch-check.jT3jIl/abcnet-samtext_lv3/d2'])
TAIR_REMAP /mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip -> /mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip
TAIR_CHECK gt_zip=['/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip'] gt_files=[1000] n_images=1000 weights=/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/model_v2_totaltext.pth weights_exist=True
TAIR_LAUNCH adet=/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/__init__.py cwd=/tmp/tair-launch-check.jT3jIl/abcnet-real_benchmark/work args=Namespace(config_file='/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml', resume=False, eval_only=True, num_gpus=1, num_machines=1, machine_rank=0, dist_url='tcp://127.0.0.1:50153', opts=['DATASETS.TEST', "('real_benchmark__reviewcheck',)", 'MODEL.WEIGHTS', '/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/model_v2_totaltext.pth', 'OUTPUT_DIR', '/tmp/tair-launch-check.jT3jIl/abcnet-real_benchmark/d2'])
TAIR_REMAP /mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_oct/dataset_test.zip -> /mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_oct/dataset_test.zip
TAIR_CHECK gt_zip=['/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_oct/dataset_test.zip'] gt_files=[847] n_images=847 weights=/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/model_v2_totaltext.pth weights_exist=True
TAIR_TREE_UNCHANGED /tmp/tair-launch-check.jT3jIl

exec
/bin/bash -lc "find /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details -type f -path '*samtext_lv1*summary.csv' | head -20; find /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs -type f -path '*samtext_lv1*log.txt' | head -20; find /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details -type f -path '*real_benchmark*summary.csv' | head -20" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 149ms:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/v1_baseline/lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/v1_baseline/non_lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/conf_threshold/lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/conf_threshold/non_lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/static/lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/static/non_lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/always_accept/lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/always_accept/non_lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/agentctx/lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/agentctx/non_lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/samtext_lv1_lexicon/wacv27_stage2__FINAL-qwen3vl-prompt__cfg1/lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/samtext_lv1_lexicon/wacv27_stage2__FINAL-qwen3vl-prompt__cfg1/non_lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/samtext_lv1/wacv27_stage2__FINAL-qwen3vl-prompt__cfg1/lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/samtext_lv1/wacv27_stage2__FINAL-qwen3vl-prompt__cfg1/non_lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/v1_baseline/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/conf_threshold/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/static/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/always_accept/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/agentctx/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/samtext_lv1_lexicon/wacv27_stage2__FINAL-qwen3vl-prompt__cfg1/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/samtext_lv1/wacv27_stage2__FINAL-qwen3vl-prompt__cfg1/log.txt
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/a1s43_agentctx/lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/a1s43_agentctx/non_lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/gt_router/lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/gt_router/non_lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/b1rt_fullest/lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/b1rt_fullest/non_lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/policy_oracle/lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/policy_oracle/non_lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/sched_c10-18-32/lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/sched_c10-18-32/non_lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/sched_c25/lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/sched_c25/non_lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/ceiling_oracle/lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/ceiling_oracle/non_lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/v1_baseline/lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/v1_baseline/non_lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/conf_threshold/lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/conf_threshold/non_lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/e1r_agentctx/lexicon/summary.csv
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/e1r_agentctx/non_lexicon/summary.csv
find: ‘standard output’: Broken pipe
find: write error

exec
/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python - <<'PY'
from looped_eval import ocr_tair as O
checks=[
('testr','satext_lv1','/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv1_non_lexicon/v1_baseline/log.txt','/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/samtext_lv1/v1_baseline/summary.csv','e2e_none'),
('testr','realtext','/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/real_benchmark_non_lexicon/v1_baseline/log.txt','/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/real_benchmark/v1_baseline/summary.csv','e2e_none'),
('abcnet','satext_lv1','/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/v1_baseline/log.txt','/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/v1_baseline/non_lexicon/summary.csv','e2e_none'),
('abcnet','satext_lv1','/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/v1_baseline/log.txt','/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/v1_baseline/lexicon/summary.csv','e2e_full')]
for sp,ds,lp,cp,mode in checks:
 log=open(lp,encoding='utf8',errors='replace').read(); prot=O.protocol_numbers(O.parse_copypaste(log),sp,False)[mode]
 rows=O.read_summary_csv(cp); stems={n.rsplit('.',1)[0] for n in O.expected_files(ds)}; rec=O.restricted(rows,stems)['e2e']
 print(sp,ds,mode,'rows',len(rows),'protocol',prot,'recomputed',rec,'rounded_equal',all(round(rec[k],4)==prot[k] for k in prot))
PY" in /tmp/loopedvosr-47611d5.PJVJcb
 succeeded in 293ms:
testr satext_lv1 e2e_none rows 1000 protocol {'precision': 0.4147, 'recall': 0.2965, 'hmean': 0.3458} recomputed {'precision': 0.41471147748890297, 'recall': 0.2964641885766092, 'hmean': 0.3457573354480571} rounded_equal True
testr realtext e2e_none rows 932 protocol {'precision': 0.6027, 'recall': 0.467, 'hmean': 0.5263} recomputed {'precision': 0.6026871401151631, 'recall': 0.5072697899838449, 'hmean': 0.5508771929824561} rounded_equal False
abcnet satext_lv1 e2e_none rows 1000 protocol {'precision': 0.3808, 'recall': 0.2933, 'hmean': 0.3314} recomputed {'precision': 0.38081224249558565, 'recall': 0.2932910244786945, 'hmean': 0.33137003841229196} rounded_equal True
abcnet satext_lv1 e2e_full rows 1000 protocol {'precision': 0.4597, 'recall': 0.354, 'hmean': 0.4} recomputed {'precision': 0.45968216597998823, 'recall': 0.3540344514959202, 'hmean': 0.39999999999999997} rounded_equal True

exec
/bin/bash -lc "git show 47611d5:looped_eval/ocr_analyze.py | nl -ba | sed -n '25,120p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
    25	STRATA = ('height_bin', 'length_bin', 'kind', 'level')
    26	
    27	
    28	def with_strata(rows, dataset):
    29	    """Adds strata fields from the annotations to TAIR instance rows; checks the GT strings agree."""
    30	    stems = sorted({r['stem'] for r in rows})
    31	    ann = dict(zip(stems, instances_for(dataset, stems)))
    32	    out = []
    33	    for r in rows:
    34	        t = ann[r['stem']][r['gt_idx']]
    35	        if t['text'] != r['gt_text']:
    36	            raise ValueError(f'{r["stem"]}#{r["gt_idx"]}: protocol GT {r["gt_text"]!r} != annotation {t["text"]!r}')
    37	        out.append({**r, **strata(t, dataset)})
    38	    return out
    39	
    40	
    41	def tables(rows_a, rows_b):
    42	    return {'all': transition_table(rows_a, rows_b)['all'],
    43	            **{by: transition_table(rows_a, rows_b, by) for by in STRATA}}
    44	
    45	
    46	def check_units(res_a, res_b, same_checkpoint=True, allow_unverified=False):
    47	    """Both runs must come from eval_looped units with a checkpoint identity, the same seed, steps and
    48	    colour fix, and (same_checkpoint) the same identity. Returns identity_verified."""
    49	    ua, ub = res_a.get('unit'), res_b.get('unit')
    50	    if not (ua and ub and ua['identity'] and ub['identity']):
    51	        if allow_unverified:
    52	            return False
    53	        raise ValueError('a run has no eval_looped unit identity; pass allow_unverified=True to compare anyway')
    54	    for k in ('seed', 'n_steps', 'color_fix', 'dataset'):
    55	        if ua[k] != ub[k]:
    56	            raise ValueError(f'runs come from units with different {k}: {ua[k]} vs {ub[k]}')
    57	    if same_checkpoint and ua['identity'] != ub['identity']:
    58	        raise ValueError('runs come from different checkpoints')
    59	    return True
    60	
    61	
    62	def compare_tair(res_a, res_b, mode='e2e_none', n_boot=10000, seed=0, same_checkpoint=True, allow_unverified=False):
    63	    for k in ('spotter', 'dataset'):
    64	        if res_a[k] != res_b[k]:
    65	            raise ValueError(f'runs differ in {k}: {res_a[k]} vs {res_b[k]}')
    66	    verified = check_units(res_a, res_b, same_checkpoint, allow_unverified)
    67	    ma, mb = res_a['modes'][mode], res_b['modes'][mode]
    68	    pa = {r['stem']: r for r in ma['per_image']}
    69	    pb = {r['stem']: r for r in mb['per_image']}
    70	    images = {os.path.splitext(n)[0] for n in expected_files(res_a['dataset'])}  # this dataset's images only
    71	    keep = sorted(s for s in pa if s in pb and s in images)
    72	    if len(keep) != len(images):
    73	        raise ValueError(f'per-image counts cover {len(keep)} of {len(images)} images')
    74	    ca = [[pa[s]['e2e_correct'], pa[s]['det_care'], pa[s]['gt_care']] for s in keep]
    75	    cb = [[pb[s]['e2e_correct'], pb[s]['det_care'], pb[s]['gt_care']] for s in keep]
    76	    ds = res_a['dataset']
    77	    ra, rb = with_strata(ma['instances'], ds), with_strata(mb['instances'], ds)
    78	    return {'spotter': res_a['spotter'], 'dataset': ds, 'mode': mode, 'identity_verified': verified,
    79	            'e2e_hmean_diff': cluster_bootstrap_prf_diff(ca, cb, [source_of(s, ds) for s in keep], n_boot, seed),
    80	            'transitions': tables(ra, rb)}
    81	
    82	
    83	def compare_region_rows(rows_a, rows_b, dataset, n_boot=10000, seed=0):
    84	    ia = {(r['stem'], r['gt_idx']): r for r in rows_a if r['correct'] is not None}
    85	    ib = {(r['stem'], r['gt_idx']): r for r in rows_b if r['correct'] is not None}
    86	    if set(ia) != set(ib):
    87	        raise ValueError('scored instance sets differ')
    88	    keys = sorted(ia)
    89	    d = np.array([float(ib[k]['correct']) - float(ia[k]['correct']) for k in keys])
    90	    return {'accuracy_diff': cluster_bootstrap(d, [source_of(k[0], dataset) for k in keys], n_boot, seed),
    91	            'transitions': tables([ia[k] for k in keys], [ib[k] for k in keys])}
    92	
    93	
    94	def main(argv=None):
    95	    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    96	    p.add_argument('--a', required=True, help='result.json of run A (e.g. 1 pass)')
    97	    p.add_argument('--b', required=True, help='result.json of run B')
    98	    p.add_argument('--mode', default='e2e_none', choices=['e2e_none', 'e2e_full'])
    99	    p.add_argument('--n_boot', type=int, default=10000)
   100	    p.add_argument('--out', default=None)
   101	    p.add_argument('--control', action='store_true', help='B is a different (control) checkpoint')
   102	    p.add_argument('--allow_unverified_identity', action='store_true')
   103	    a = p.parse_args(argv)
   104	    with open(a.a) as f:
   105	        ra = json.load(f)
   106	    with open(a.b) as f:
   107	        rb = json.load(f)
   108	    res = compare_tair(ra, rb, a.mode, a.n_boot, same_checkpoint=not a.control,
   109	                       allow_unverified=a.allow_unverified_identity)
   110	    print(json.dumps({k: res[k] for k in ('spotter', 'dataset', 'mode', 'e2e_hmean_diff')}, indent=1))
   111	    print(json.dumps(res['transitions']['all'], indent=1))
   112	    if a.out:
   113	        with open(a.out, 'w') as f:
   114	            json.dump(res, f, indent=1, allow_nan=False)
   115	    return res
   116	
   117	
   118	if __name__ == '__main__':
   119	    main()

exec
/bin/bash -lc "git show 47611d5:looped_eval/ocr_tair.py | nl -ba | sed -n '80,220p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
   100	    """Per ground-truth instance outcomes from the per-sample details JSONs."""
   101	    out = []
   102	    for path in sorted(glob.glob(os.path.join(details_dir, '*.json'))):
   103	        with open(path, encoding='utf-8') as f:
   104	            d = json.load(f)
   105	        stem = os.path.splitext(os.path.basename(d['sample_id']))[0]
   106	        for m in d['matches']:
   107	            out.append({'stem': stem, 'gt_idx': m['gt_idx'], 'gt_text': m['gt_text'],
   108	                        'outcome': 'correct' if m['text_exact'] else 'wrong_text', 'correct': bool(m['text_exact']),
   109	                        'pred': m['det_text'], 'ned': m['ned'], 'iou': m['iou']})
   110	        for u in d['unmatched_gt']:
   111	            out.append({'stem': stem, 'gt_idx': u['gt_idx'], 'gt_text': u['gt_text'], 'outcome': 'missed',
   112	                        'correct': False, 'pred': None, 'ned': None, 'iou': None})
   113	    return sorted(out, key=lambda r: (r['stem'], r['gt_idx']))
   114	
   115	
   116	def restricted(per_image, stems):
   117	    keep = [r for r in per_image if r['stem'] in stems]
   118	    tot = {k: sum(r[k] for r in keep) for k in ('gt_care', 'det_care', 'e2e_correct', 'det_correct')}
   119	    p, r, f = prf(tot['e2e_correct'], tot['det_care'], tot['gt_care'])
   120	    dp, dr, df = prf(tot['det_correct'], tot['det_care'], tot['gt_care'])
   121	    return {'n_images': len(keep), **tot, 'e2e': {'precision': p, 'recall': r, 'hmean': f},
   122	            'det': {'precision': dp, 'recall': dr, 'hmean': df}}
   123	
   124	
   125	def collect(out_dir, spotter, dataset, lexicon):
   126	    """Parse a finished run directory into the result record."""
   127	    with open(os.path.join(out_dir, 'run.log'), encoding='utf-8', errors='replace') as f:
   128	        log = f.read()
   129	    stems = {os.path.splitext(n)[0] for n in expected_files(dataset)}
   130	    # ABCNet v2 writes details per lexicon mode into sub-directories; TESTR directly.
   131	    sub = {'testr': {'e2e_full' if lexicon else 'e2e_none': ''},
   132	           'abcnet': {'e2e_none': 'non_lexicon', 'e2e_full': 'lexicon'}}[spotter]
   133	    modes = {}
   134	    for mode, d in sub.items():
   135	        ddir = os.path.join(out_dir, 'details', d)
   136	        per_image = read_summary_csv(os.path.join(ddir, 'summary.csv'))
   137	        modes[mode] = {'restricted': restricted(per_image, stems), 'per_image': per_image,
   138	                       'instances': [r for r in read_instances(ddir) if r['stem'] in stems]}
   139	    lexicon_missing = ('lexicon/pair file not found' in log) or ('lexicon file at' in log and 'was empty' in log)
   140	    m = re.search(r'Total inference time: ([0-9:.]+) \(([0-9.]+) s / (?:img|iter)', log)
   141	    return {'spotter': spotter, 'dataset': dataset, 'lexicon_run': lexicon,
   142	            'protocol': protocol_numbers(parse_copypaste(log), spotter, lexicon),
   143	            'lexicon_invalid': bool(lexicon_missing), 'sec_per_image': float(m.group(2)) if m else None,
   144	            'modes': modes}
   145	
   146	
   147	# ----------------------------------------------------------------------------- running
   148	
   149	def image_dir_fingerprint(image_dir, names):
   150	    h = hashlib.sha256()
   151	    for n in names:
   152	        h.update(n.encode())
   153	        with open(os.path.join(image_dir, n), 'rb') as f:
   154	            h.update(hashlib.sha256(f.read()).digest())
   155	    return h.hexdigest()
   156	
   157	
   158	def build_command(spotter, dataset, image_dir, out_dir, lexicon=False):
   159	    s, (prefix, family, coco) = SPOTTERS[spotter], TAIR_DATASETS[dataset]
   160	    name = f'{prefix}__lvosr_{hashlib.sha1(os.path.realpath(image_dir).encode()).hexdigest()[:12]}'
   161	    cmd = [s['python'], '-I', LAUNCH, '--repo', s['repo'], '--config', os.path.join(s['repo'], s['config']),
   162	           '--weights', os.path.join(s['repo'], s['weights']), '--name', name, '--coco_json', coco,
   163	           '--image_root', os.path.realpath(image_dir), '--output_dir', os.path.join(out_dir, 'd2')]
   164	    if spotter == 'testr':
   165	        cmd += ['--use_lexicon', 'True' if lexicon else 'False']
   166	    elif lexicon:
   167	        raise ValueError('ABCNet v2 scores with and without lexicon in one run; do not pass --lexicon')
   168	    if not os.path.isdir(OLD_ROOT):
   169	        cmd += ['--remap', f'{OLD_ROOT}={TAIR_ROOT}']
   170	    return cmd, name
   171	
   172	
   173	def unit_of(image_dir):
   174	    """The eval_looped unit an export directory belongs to (<unit>_export next to <unit>.summary.json):
   175	    its checkpoint identity and settings, or None for a directory not written by eval_looped."""
   176	    d = os.path.realpath(image_dir)
   177	    if not d.endswith('_export') or not os.path.isfile(d[:-len('_export')] + '.summary.json'):
   178	        return None
   179	    with open(d[:-len('_export')] + '.summary.json') as f:
   180	        s = json.load(f)
   181	    m = s.get('manifest') or {}
   182	    return {'tag': s.get('tag'), 'dataset': s.get('dataset'), 'seed': s.get('seed'), 'n_steps': s.get('n_steps'),
   183	            'n_loops': s.get('n_loops'), 'color_fix': s.get('color_fix'),
   184	            'identity': [m['weights_sha256'], m['args_json_sha256']] if m else None}
   185	
   186	
   187	def run(spotter, dataset, image_dir, out_dir, gpu, lexicon=False):
   188	    names = expected_files(dataset)
   189	    have = sorted(f for f in os.listdir(image_dir) if f.endswith('.png'))
   190	    if have != names:
   191	        raise SystemExit(f'{image_dir}: image names differ from {TAIR_DATASETS[dataset][2]} '
   192	                         f'({len(set(names) - set(have))} missing, {len(set(have) - set(names))} extra)')
   193	    if os.path.exists(os.path.join(out_dir, 'result.json')):
   194	        raise SystemExit(f'{out_dir}/result.json exists; use a new --out')
   195	    work = os.path.join(out_dir, 'work')
   196	    os.makedirs(work, exist_ok=False)  # a fresh private cwd per job (their scratch files live here)
   197	    cmd, name = build_command(spotter, dataset, image_dir, out_dir, lexicon)
   198	    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), EVAL_SAVE_DETAILS='1',
   199	               EVAL_DETAILS_DIR=os.path.join(out_dir, 'details'))
   200	    t0 = time.time()
   201	    with open(os.path.join(out_dir, 'run.log'), 'w') as log:
   202	        rc = subprocess.call(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
   203	    if rc != 0:
   204	        raise SystemExit(f'{spotter} on {dataset} failed (rc={rc}); see {out_dir}/run.log')
   205	    res = collect(out_dir, spotter, dataset, lexicon)
   206	    unit = unit_of(image_dir)
   207	    if unit is not None and unit['dataset'] != dataset:
   208	        raise SystemExit(f'{image_dir} belongs to a {unit["dataset"]} unit, not {dataset}')
   209	    res.update(images=os.path.realpath(image_dir), images_sha256=image_dir_fingerprint(image_dir, names), unit=unit,
   210	               registered_name=name, command=cmd, wall_seconds=time.time() - t0)
   211	    tmp = os.path.join(out_dir, 'result.json.tmp')
   212	    with open(tmp, 'w') as f:
   213	        json.dump(res, f, indent=1, allow_nan=False)
   214	    os.replace(tmp, os.path.join(out_dir, 'result.json'))
   215	    return res
   216	
   217	
   218	def main(argv=None):
   219	    p = argparse.ArgumentParser(description='TAIR spotting evaluation of one restored-image directory')
   220	    p.add_argument('--images', required=True)

exec
/bin/bash -lc "git show 47611d5:eval_looped.py | nl -ba | sed -n '55,150p;175,360p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
   126	    return True
   127	
   128	
   129	def check_finite(name, values):
   130	    bad = [v for v in values if not math.isfinite(v)]
   131	    if bad:
   132	        raise ValueError(f'non-finite {name} values {bad[:5]}: unit not recorded')
   133	
   134	
   135	def diagnostic_records(pipe, a, dataset, batch, idx, diag, hq_u8):
   136	    """Per-image loop diagnostics (looped_eval.mech) for one batch (one sampling step): rel_dh/rel_du,
   137	    latent-space correction stats vs the GT latent and feedback/anchor ratio (both with text/non-text
   138	    splits on annotated datasets) and, for images with index < --pixel_diagnostics, pixel-space
   139	    correction stats."""
   140	    B = len(batch)
   141	    z_gt = pipe.encode_hq(hq_u8)
   142	    inst = instances_for(dataset, [p[0] for p in batch])
   143	    masks = [polygon_mask(i, hq_u8[0].shape[0]) for i in inst] if inst is not None else None
   144	    assert len(diag['z_hat']) == 1, 'diagnostics are defined for one sampling step only'
   145	    cov = lat_cov = None
   146	    if masks is not None:
   147	        grid = int(round(diag['rho'][0][0].shape[1] ** 0.5))
   148	        cov = np.stack([token_coverage(m, grid).ravel() for m in masks])
   149	        lat_cov = np.stack([token_coverage(m, z_gt.shape[-1]) for m in masks])  # (B, h, w) latent cells
   150	    recs = per_image_records(diag, z_gt, cov, lat_cov)
   175	
   176	def finish_export(partial, dataset, stems):
   177	    """Checks the exported names against what the TAIR coco json lists (all of them for a full unit,
   178	    a subset with --limit), then renames the directory into place."""
   179	    have = sorted(os.listdir(partial))
   180	    assert have == sorted(s + '.png' for s in stems), f'{partial}: unexpected export contents'
   181	    if dataset in TAIR_DATASETS:
   182	        expected = expected_files(dataset)
   183	        assert set(have) <= set(expected), f'{partial}: names not in the TAIR coco json'
   184	        assert len(stems) < len(expected) or have == expected, f'{partial}: export incomplete vs coco json'
   185	    final = partial[:-len('.partial')]
   186	    os.replace(partial, final)
   187	    return final
   188	
   189	
   190	def mean(xs):
   191	    return float(np.mean(xs)) if len(xs) else None
   192	
   193	
   194	def parse():
   195	    p = argparse.ArgumentParser()
   196	    p.add_argument('--ckpt', required=True, help='released ckpt dir or a training run dir')
   197	    p.add_argument('--step', type=int, default=None, help='checkpoint step (run dirs only)')
   198	    p.add_argument('--weights', choices=['ema', 'raw'], default='ema')
   199	    p.add_argument('--tag', default=None, help='override the checkpoint tag used in output paths')
   200	    p.add_argument('--datasets', nargs='+', default=['realsr', 'screensr'], choices=sorted(DATASETS))
   201	    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
   202	    p.add_argument('--n_steps', nargs='+', type=int, default=[1])
   203	    p.add_argument('--n_loops', nargs='+', type=int, default=[1])
   204	    p.add_argument('--color_fix', nargs='+', default=['adain'], choices=COLOR_FIXES,
   205	                   help='adain is the locked protocol (plan 11.4, stage 0 item 1)')
   206	    p.add_argument('--out_dir', default='/mnt/sdf/hyunbin/LoopedVOSR/eval')
   207	    p.add_argument('--batch_size', type=int, default=8)
   208	    p.add_argument('--device', default='cuda')
   209	    p.add_argument('--save_images', type=int, default=16, help='save first N outputs per unit (seed 0 only)')
   210	    p.add_argument('--export_images', action='store_true',
   211	                   help='seed 0 only: write ALL outputs of each unit as PNG, named as the TAIR ground-truth coco '
   212	                        'json expects (<stem>.png), into <unit>_export/ (for looped_eval.ocr_tair)')
   213	    p.add_argument('--nr_extra_seed', type=int, default=None,
   214	                   help='NIQE and MANIQA are computed only for this seed; default: first of --seeds; '
   215	                        '-1: never; any other value must be in --seeds')
   216	    p.add_argument('--diagnostics', action='store_true',
   217	                   help='looped ckpts, n_loops > 1: per-pass change, latent correction stats vs the GT latent, '
   218	                        'feedback/anchor ratio (looped_eval.mech)')
   219	    p.add_argument('--pixel_diagnostics', type=int, default=0,
   220	                   help='with --diagnostics: decoded pixel-space correction stats for the first N images')
   221	    p.add_argument('--assert_same_backbone', default=None, metavar='CONTROL_CKPT',
   222	                   help='fail unless every non-feedback tensor equals this checkpoint\'s bit for bit')
   223	    p.add_argument('--backbone_step', type=int, default=None, help='step of --assert_same_backbone (run dirs)')
   224	    p.add_argument('--backbone_weights', choices=['ema', 'raw'], default='ema')
   225	    p.add_argument('--limit', type=int, default=None, help='first N images only (debug/cross-check)')
   226	    p.add_argument('--accept_legacy', action='store_true',
   227	                   help='skip finished units that have no manifest instead of failing')
   228	    a = p.parse_args()
   229	    a.backbone_check = None
   230	    if a.pixel_diagnostics and not a.diagnostics:
   231	        p.error('--pixel_diagnostics needs --diagnostics')
   232	    if a.diagnostics and any(n != 1 for n in a.n_steps):
   233	        # with r = t_next > 0 the model's output is not a clean-latent estimate, so the correction
   234	        # statistics against the GT would be mislabelled: diagnostics are one-step only
   235	        p.error('--diagnostics needs --n_steps 1')
   236	    if any(s < 0 for s in a.seeds):
   237	        p.error(f'--seeds must be >= 0, got {a.seeds}')
   238	    if a.nr_extra_seed is None:
   239	        a.nr_extra_seed = a.seeds[0]
   240	    elif a.nr_extra_seed != -1 and a.nr_extra_seed not in a.seeds:
   241	        p.error(f'--nr_extra_seed {a.nr_extra_seed} is not in --seeds {a.seeds}')
   242	    return a
   243	
   244	
   245	def run_config(pipe, metrics, a, tag, dataset, pairs, scale, seed, n_steps, n_loops, cfs, manifests):
   246	    out_base = os.path.join(a.out_dir, tag, dataset)
   247	    names = {cf: unit_name(seed, n_steps, n_loops, cf, a.limit) for cf in cfs}
   248	    metric_names = EVERY_SEED + (FIRST_SEED_ONLY if seed == a.nr_extra_seed else [])
   249	    rows = {cf: [] for cf in cfs}
   250	    diag_recs = []
   251	    export_dir = {cf: start_export(out_base, names[cf]) for cf in cfs} if (a.export_images and seed == 0) else None
   252	    t_model, t_model_warm, peak = 0.0, 0.0, 0
   253	    resident = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
   254	    for b0 in range(0, len(pairs), a.batch_size):
   255	        batch = pairs[b0:b0 + a.batch_size]
   256	        idx = list(range(b0, b0 + len(batch)))
   257	        if torch.cuda.is_available():
   258	            torch.cuda.synchronize()
   259	            torch.cuda.reset_peak_memory_stats()
   260	        t0 = time.perf_counter()
   261	        inputs = pipe.load_inputs([p[1] for p in batch], scale)
   262	        lq_latent, z_fea = pipe.encode(inputs)
   263	        noise = batch_noise(seed, idx, lq_latent.shape[1:])
   264	        latent, diag = pipe.sample(lq_latent, z_fea, noise, n_steps, n_loops, a.diagnostics)
   265	        sr_u8 = to_uint8(pipe.decode(latent))
   266	        if torch.cuda.is_available():
   267	            torch.cuda.synchronize()
   268	            peak = max(peak, torch.cuda.max_memory_allocated())
   269	        dt = time.perf_counter() - t0
   270	        t_model += dt
   271	        if b0 > 0:
   272	            t_model_warm += dt
   273	        hq_u8 = [np.asarray(Image.open(p[2]).convert('RGB')) for p in batch]
   274	        recs = diagnostic_records(pipe, a, dataset, batch, idx, diag, hq_u8) if diag else None
   275	        if recs:
   276	            diag_recs.extend(recs)
   277	        for cf in cfs:
   278	            fixed = [color_fix(sr, inp, cf) for sr, inp in zip(sr_u8, inputs)]
   279	            assert all(f.shape == h.shape for f, h in zip(fixed, hq_u8)), 'SR/HQ size mismatch'
   280	            sc = metrics(fixed, hq_u8, metric_names)
   281	            for m in metric_names:
   282	                check_finite(f'{cf}/{m}', sc[m])
   283	            for k, (stem, _, _) in enumerate(batch):
   284	                rows[cf].append({'index': idx[k], 'stem': stem, **{m: sc[m][k] for m in metric_names},
   285	                                 **(recs[k] if recs else {})})
   286	                if export_dir:
   287	                    Image.fromarray(fixed[k]).save(os.path.join(export_dir[cf], stem + '.png'))
   288	                if seed == 0 and idx[k] < a.save_images:
   289	                    d = os.path.join(out_base, names[cf] + '_images')
   290	                    os.makedirs(d, exist_ok=True)
   291	                    Image.fromarray(fixed[k]).save(os.path.join(d, stem + '.png'))
   292	        print(f'[{tag}/{dataset}/seed{seed}/steps{n_steps}/loops{n_loops}] '
   293	              f'{b0 + len(batch)}/{len(pairs)}', flush=True)
   294	
   295	    n = len(pairs)
   296	    n_warm = n - min(a.batch_size, n)
   297	    for cf in cfs:
   298	        summary = {
   299	            'tag': tag, 'dataset': dataset, 'seed': seed, 'n_steps': n_steps, 'n_loops': n_loops,
   300	            'color_fix': cf, 'n_images': n, 'limit': a.limit,
   301	            'weights': pipe.weight_path, 'model_loop_kwargs': pipe.model.loop_kwargs,
   302	            'shared_sampler': pipe.shared_sampler and not (a.diagnostics and n_loops > 1),
   303	            'metrics': {m: mean([r[m] for r in rows[cf]]) for m in metric_names},
   304	            'sec_per_image': t_model / n,
   305	            'sec_per_image_excl_first_batch': (t_model_warm / n_warm) if n_warm else None,
   306	            'peak_gpu_mem_gb': peak / 2**30, 'resident_gpu_mem_gb_before_unit': resident / 2**30,
   307	            'timing_scope': 'LQ load + resize + VAE encode + DINOv2 + sampling + decode + quantise; '
   308	                            'excludes colour fix and metrics; peak memory includes resident metric nets',
   309	            'transformer_passes_per_image': n_steps * n_loops,
   310	            'timing_includes_diagnostics': bool(diag_recs),
   311	            'batch_size': a.batch_size, 'noise': NOISE_DOC.strip(),
   312	            'torch': torch.__version__, 'manifest': manifests[cf],
   313	        }
   314	        if diag_recs:
   315	            summary['diagnostics'] = mean_structure([{k: v for k, v in r.items() if k != 'pixel'}
   316	                                                     for r in diag_recs])
   317	            pix = [r['pixel'] for r in diag_recs if 'pixel' in r]
   318	            if pix:
   319	                summary['diagnostics']['pixel'] = mean_structure(pix)
   320	        os.makedirs(out_base, exist_ok=True)
   321	        if export_dir:
   322	            summary['export_dir'] = finish_export(export_dir[cf], dataset, [p[0] for p in pairs])
   323	        atomic_write(os.path.join(out_base, names[cf] + '.jsonl'),
   324	                     ''.join(json.dumps(r, allow_nan=False) + '\n' for r in rows[cf]))
   325	        atomic_write(os.path.join(out_base, names[cf] + '.summary.json'),
   326	                     json.dumps(summary, indent=1, allow_nan=False))
   327	        print(f'DONE {tag}/{dataset}/{names[cf]}: ' +
   328	              ' '.join(f'{m}={v:.4f}' for m, v in summary['metrics'].items()), flush=True)
   329	
   330	
   331	def main():
   332	    a = parse()
   333	    weight_path, args_json, tag = resolve_checkpoint(a.ckpt, a.step, a.weights)
   334	    tag = a.tag or tag
   335	    if a.assert_same_backbone:
   336	        control_path = resolve_checkpoint(a.assert_same_backbone, a.backbone_step, a.backbone_weights)[0]
   337	        a.backbone_check = backbone_check(weight_path, control_path)  # raises on any difference
   338	        print(f'backbone identical to {control_path}: {a.backbone_check["n_tensors"]} tensors')
   339	    pipe = None
   340	    metrics = None
   341	    for dataset in a.datasets:
   342	        pairs, scale = dataset_pairs(dataset)
   343	        if a.limit:
   344	            pairs = pairs[:a.limit]
   345	        out_base = os.path.join(a.out_dir, tag, dataset)
   346	        for seed in a.seeds:
   347	            for n_steps in a.n_steps:
   348	                for n_loops in a.n_loops:
   349	                    manifests = {cf: unit_manifest(a, weight_path, args_json, dataset, pairs, scale,
   350	                                                   seed, n_steps, n_loops, cf) for cf in a.color_fix}
   351	                    cfs = [cf for cf in a.color_fix
   352	                           if not unit_done(out_base, unit_name(seed, n_steps, n_loops, cf, a.limit),
   353	                                            manifests[cf], a.accept_legacy)]
   354	                    if not cfs:
   355	                        print(f'skip (done): {tag}/{dataset} seed{seed} steps{n_steps} loops{n_loops}')
   356	                        continue
   357	                    if pipe is None:
   358	                        pipe = Pipeline(weight_path, args_json, a.device)
   359	                        pipe.weight_path = weight_path
   360	                        if any(L > 1 for L in a.n_loops) and not pipe.model.is_looped:

exec
/bin/bash -lc "git show 47611d5:looped_eval/ocr_regions.py | nl -ba | sed -n '15,90p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
    15	from looped_eval.ocr_common import cer, normalize, strata, word_correct
    16	from looped_eval.text_regions import instances_for
    17	
    18	
    19	def rectify(img, polygon, out_h=32, max_w=1024):
    20	    """Rectified crop (out_h, W, 3) uint8 of a 16-point text polygon; other point counts use the
    21	    minimum-area rectangle."""
    22	    p = np.asarray(polygon, dtype=np.float32)
    23	    if len(p) != 16:
    24	        rect = cv2.minAreaRect(p)
    25	        box = cv2.boxPoints(rect)
    26	        # order: top-left, top-right, bottom-right, bottom-left along the longer side
    27	        s, d = box.sum(1), np.diff(box, axis=1).ravel()
    28	        tl, br, tr, bl = box[np.argmin(s)], box[np.argmax(s)], box[np.argmin(d)], box[np.argmax(d)]
    29	        top, bottom = np.stack([tl, tr]), np.stack([bl, br])
    30	    else:
    31	        top, bottom = p[:8], p[8:][::-1]
    32	    strips = []
    33	    for i in range(len(top) - 1):
    34	        q = np.stack([top[i], top[i + 1], bottom[i + 1], bottom[i]]).astype(np.float32)
    35	        seg_len = 0.5 * (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]))
    36	        seg_h = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
    37	        w = max(1, int(round(seg_len * out_h / max(seg_h, 1e-3))))
    38	        dst = np.float32([[0, 0], [w, 0], [w, out_h], [0, out_h]])
    39	        M = cv2.getPerspectiveTransform(q, dst)
    40	        strips.append(cv2.warpPerspective(img, M, (w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
    41	    out = np.concatenate(strips, axis=1)
    42	    if out.shape[1] > max_w:
    43	        out = cv2.resize(out, (max_w, out_h), interpolation=cv2.INTER_AREA)
    44	    return out
    45	
    46	
    47	def region_ocr(images, dataset, recognise, batch=64, include_out_of_charset=False):
    48	    """Per-instance rows for restored images {stem: HxWx3 uint8} of an annotated dataset."""
    49	    stems = sorted(images)
    50	    inst = instances_for(dataset, stems)
    51	    if inst is None:
    52	        raise ValueError(f'{dataset} has no text annotations')
    53	    jobs = []
    54	    for stem, instances in zip(stems, inst):
    55	        for i, t in enumerate(instances):
    56	            jobs.append((stem, i, t))
    57	    preds = []
    58	    for b0 in range(0, len(jobs), batch):
    59	        crops = [rectify(images[s], t['polygon']) for s, _, t in jobs[b0:b0 + batch]]
    60	        out = recognise(crops)
    61	        assert len(out) == len(crops), 'recogniser returned a different number of results'
    62	        preds.extend(out)
    63	    rows = []
    64	    for (stem, i, t), (text, conf) in zip(jobs, preds):
    65	        st = strata(t, dataset)
    66	        scored = st['in_charset'] or include_out_of_charset
    67	        rows.append({'stem': stem, 'gt_idx': i, 'gt_text': t['text'], 'gt_norm': normalize(t['text']),
    68	                     'pred': text, 'pred_norm': normalize(text), 'confidence': float(conf),
    69	                     'correct': bool(word_correct(t['text'], text)) if scored else None,
    70	                     'cer': cer(t['text'], text) if scored else None, **st})
    71	    return rows
    72	
    73	
    74	def summarize(rows):
    75	    scored = [r for r in rows if r['correct'] is not None]
    76	    return {'n_instances': len(rows), 'n_scored': len(scored),
    77	            'n_out_of_charset': sum(1 for r in rows if not r['in_charset']),
    78	            'word_accuracy': float(np.mean([r['correct'] for r in scored])) if scored else None,
    79	            'cer': float(np.mean([r['cer'] for r in scored])) if scored else None,
    80	            'normalisation': 'NFKC, upper-case, strip surrounding whitespace and the TAIR special characters '
    81	                             '!?.:,*"()·[]/\' at both ends; inner punctuation kept; non-ASCII ground truth excluded'}

exec
/bin/bash -lc "git show 47611d5:looped_eval/ocr_common.py | nl -ba | sed -n '20,150p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
    20	LEVEL_OF = {'satext_lv1': 'lv1', 'satext_lv2': 'lv2', 'satext_lv3': 'lv3', 'realtext': 'realtext'}
    21	
    22	
    23	def normalize(s):
    24	    s = unicodedata.normalize('NFKC', s or '').upper().strip()
    25	    while s and s[0] in SPECIAL:
    26	        s = s[1:]
    27	    while s and s[-1] in SPECIAL:
    28	        s = s[:-1]
    29	    return s.strip()
    30	
    31	
    32	def in_charset(s):
    33	    return all(32 <= ord(c) < 127 for c in s)
    34	
    35	
    36	def levenshtein(a, b):
    37	    prev = list(range(len(b) + 1))
    38	    for i, ca in enumerate(a, 1):
    39	        cur = [i]
    40	        for j, cb in enumerate(b, 1):
    41	            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
    42	        prev = cur
    43	    return prev[-1]
    44	
    45	
    46	def cer(gt, pred):
    47	    """Character error rate of normalised strings: edit distance / max(1, len(gt))."""
    48	    g, p = normalize(gt), normalize(pred)
    49	    return levenshtein(g, p) / max(1, len(g))
    50	
    51	
    52	def word_correct(gt, pred):
    53	    return pred is not None and normalize(gt) == normalize(pred)
    54	
    55	
    56	def text_height(polygon):
    57	    """Height along the text of a 16-point polygon (8 top points, then 8 bottom points in reverse):
    58	    mean distance between top point i and bottom point 15 - i. Other point counts: the shorter side
    59	    of the minimum-area rectangle."""
    60	    p = np.asarray(polygon, dtype=np.float64)
    61	    if len(p) == 16:
    62	        return float(np.linalg.norm(p[:8] - p[::-1][:8], axis=1).mean())
    63	    import cv2
    64	    (_, _), (w, h), _ = cv2.minAreaRect(p.astype(np.float32))
    65	    return float(min(w, h))
    66	
    67	
    68	def _bin(v, edges, fmt):
    69	    for lo, hi in zip(edges[:-1], edges[1:]):
    70	        if lo <= v < hi:
    71	            return fmt(lo, hi)
    72	    raise ValueError(v)
    73	
    74	
    75	def strata(instance, dataset, scale=4):
    76	    """Stratification fields of one annotated instance."""
    77	    s = normalize(instance['text']).replace(' ', '')
    78	    h_lq = text_height(instance['polygon']) / scale
    79	    n = len(s)
    80	    return {
    81	        'height_lq': h_lq,
    82	        'height_bin': _bin(h_lq, HEIGHT_BINS, lambda lo, hi: f'{lo:g}-{hi:g}px' if hi != float('inf') else f'>={lo:g}px'),
    83	        'length': n,
    84	        'length_bin': _bin(max(n, 1), LENGTH_BINS,
    85	                           lambda lo, hi: f'{lo}' if hi - lo == 1 else (f'{lo}-{hi - 1}' if hi != float('inf') else f'{lo}+')),
    86	        'kind': 'numeric' if s.isdigit() else ('alphabetic' if s.isalpha() else 'mixed'),
    87	        'level': LEVEL_OF.get(dataset, dataset),
    88	        'in_charset': in_charset(instance['text']),
    89	    }
    90	
    91	
    92	def transition(a, b):
    93	    """Per-instance outcome change between two runs. a, b: {'correct': bool, 'pred': str or None}."""
    94	    if a['correct'] and b['correct']:
    95	        return 'right->right'
    96	    if b['correct']:
    97	        return 'wrong->right'
    98	    if a['correct']:
    99	        return 'right->wrong'
   100	    same = normalize(a['pred']) == normalize(b['pred']) if (a['pred'] is not None and b['pred'] is not None) \
   101	        else a['pred'] is None and b['pred'] is None
   102	    return 'wrong->same wrong' if same else 'wrong->different wrong'
   103	
   104	
   105	TRANSITIONS = ['right->right', 'wrong->right', 'right->wrong', 'wrong->same wrong', 'wrong->different wrong']
   106	
   107	
   108	def transition_table(rows_a, rows_b, by=None):
   109	    """Counts of transitions between two runs over the same instances, keyed (stem, gt_idx); optionally
   110	    split by a strata field. Rows need 'stem', 'gt_idx', 'correct', 'pred' and (for by) that field."""
   111	    ia = {(r['stem'], r['gt_idx']): r for r in rows_a}
   112	    ib = {(r['stem'], r['gt_idx']): r for r in rows_b}
   113	    if set(ia) != set(ib):
   114	        raise ValueError(f'instance sets differ: {len(set(ia) ^ set(ib))} not in both runs')
   115	    out = {}
   116	    for k in sorted(ia):
   117	        g = ia[k].get(by, 'all') if by else 'all'
   118	        t = out.setdefault(g, dict.fromkeys(TRANSITIONS, 0))
   119	        t[transition(ia[k], ib[k])] += 1
   120	    return out
   121	
   122	
   123	def prf(correct, n_det, n_gt):
   124	    p = correct / n_det if n_det else 0.0
   125	    r = correct / n_gt if n_gt else 0.0
   126	    return p, r, (2 * p * r / (p + r) if p + r else 0.0)
   127	
   128	
   129	def cluster_bootstrap_prf_diff(counts_a, counts_b, clusters, n_boot=10000, seed=0, alpha=0.05):
   130	    """Paired F (hmean) difference B - A recomputed from per-image counts of resampled source clusters.
   131	    counts_*: (N, 3) arrays of [correct, n_det, n_gt] per image in the same image order."""
   132	    ca, cb = np.asarray(counts_a, float), np.asarray(counts_b, float)
   133	    labels, inv = np.unique(np.asarray(clusters), return_inverse=True)
   134	    K = len(labels)
   135	    sa = np.stack([np.bincount(inv, weights=ca[:, j], minlength=K) for j in range(3)], 1)
   136	    sb = np.stack([np.bincount(inv, weights=cb[:, j], minlength=K) for j in range(3)], 1)
   137	    f = lambda s: prf(*s)[2]  # noqa: E731
   138	    point = f(sb.sum(0)) - f(sa.sum(0))
   139	    rng = np.random.default_rng(seed)
   140	    est = np.empty(n_boot)
   141	    for b in range(n_boot):
   142	        w = np.bincount(rng.integers(0, K, K), minlength=K).astype(float)
   143	        est[b] = f(w @ sb) - f(w @ sa)
   144	    lo, hi = np.percentile(est, [100 * alpha / 2, 100 * (1 - alpha / 2)])
   145	    return {'diff': float(point), 'lo': float(lo), 'hi': float(hi), 'n_images': int(len(ca)), 'n_clusters': int(K)}

exec
/bin/bash -lc "git show 47611d5:looped_eval/ocr_tair.py | nl -ba | sed -n '99,145p'; git show 47611d5:eval_looped.py | nl -ba | sed -n '160,190p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
    99	def read_instances(details_dir):
   100	    """Per ground-truth instance outcomes from the per-sample details JSONs."""
   101	    out = []
   102	    for path in sorted(glob.glob(os.path.join(details_dir, '*.json'))):
   103	        with open(path, encoding='utf-8') as f:
   104	            d = json.load(f)
   105	        stem = os.path.splitext(os.path.basename(d['sample_id']))[0]
   106	        for m in d['matches']:
   107	            out.append({'stem': stem, 'gt_idx': m['gt_idx'], 'gt_text': m['gt_text'],
   108	                        'outcome': 'correct' if m['text_exact'] else 'wrong_text', 'correct': bool(m['text_exact']),
   109	                        'pred': m['det_text'], 'ned': m['ned'], 'iou': m['iou']})
   110	        for u in d['unmatched_gt']:
   111	            out.append({'stem': stem, 'gt_idx': u['gt_idx'], 'gt_text': u['gt_text'], 'outcome': 'missed',
   112	                        'correct': False, 'pred': None, 'ned': None, 'iou': None})
   113	    return sorted(out, key=lambda r: (r['stem'], r['gt_idx']))
   114	
   115	
   116	def restricted(per_image, stems):
   117	    keep = [r for r in per_image if r['stem'] in stems]
   118	    tot = {k: sum(r[k] for r in keep) for k in ('gt_care', 'det_care', 'e2e_correct', 'det_correct')}
   119	    p, r, f = prf(tot['e2e_correct'], tot['det_care'], tot['gt_care'])
   120	    dp, dr, df = prf(tot['det_correct'], tot['det_care'], tot['gt_care'])
   121	    return {'n_images': len(keep), **tot, 'e2e': {'precision': p, 'recall': r, 'hmean': f},
   122	            'det': {'precision': dp, 'recall': dr, 'hmean': df}}
   123	
   124	
   125	def collect(out_dir, spotter, dataset, lexicon):
   126	    """Parse a finished run directory into the result record."""
   127	    with open(os.path.join(out_dir, 'run.log'), encoding='utf-8', errors='replace') as f:
   128	        log = f.read()
   129	    stems = {os.path.splitext(n)[0] for n in expected_files(dataset)}
   130	    # ABCNet v2 writes details per lexicon mode into sub-directories; TESTR directly.
   131	    sub = {'testr': {'e2e_full' if lexicon else 'e2e_none': ''},
   132	           'abcnet': {'e2e_none': 'non_lexicon', 'e2e_full': 'lexicon'}}[spotter]
   133	    modes = {}
   134	    for mode, d in sub.items():
   135	        ddir = os.path.join(out_dir, 'details', d)
   136	        per_image = read_summary_csv(os.path.join(ddir, 'summary.csv'))
   137	        modes[mode] = {'restricted': restricted(per_image, stems), 'per_image': per_image,
   138	                       'instances': [r for r in read_instances(ddir) if r['stem'] in stems]}
   139	    lexicon_missing = ('lexicon/pair file not found' in log) or ('lexicon file at' in log and 'was empty' in log)
   140	    m = re.search(r'Total inference time: ([0-9:.]+) \(([0-9.]+) s / (?:img|iter)', log)
   141	    return {'spotter': spotter, 'dataset': dataset, 'lexicon_run': lexicon,
   142	            'protocol': protocol_numbers(parse_copypaste(log), spotter, lexicon),
   143	            'lexicon_invalid': bool(lexicon_missing), 'sec_per_image': float(m.group(2)) if m else None,
   144	            'modes': modes}
   145	
   160	            for j, px in zip(sel, pixel_records(dec, gt, tm)):
   161	                recs[j].setdefault('pixel', []).append(px)
   162	    check_finite('diagnostic', flat_values(recs))
   163	    return recs
   164	
   165	
   166	def start_export(out_base, name):
   167	    """Export directory for a unit's full image set, written as <name>_export.partial and renamed when
   168	    complete, so an interrupted export never looks finished."""
   169	    final = os.path.join(out_base, name + '_export')
   170	    if os.path.exists(final):
   171	        raise SystemExit(f'{final} exists but its unit is not finished; move it away first')
   172	    os.makedirs(final + '.partial', exist_ok=True)
   173	    return final + '.partial'
   174	
   175	
   176	def finish_export(partial, dataset, stems):
   177	    """Checks the exported names against what the TAIR coco json lists (all of them for a full unit,
   178	    a subset with --limit), then renames the directory into place."""
   179	    have = sorted(os.listdir(partial))
   180	    assert have == sorted(s + '.png' for s in stems), f'{partial}: unexpected export contents'
   181	    if dataset in TAIR_DATASETS:
   182	        expected = expected_files(dataset)
   183	        assert set(have) <= set(expected), f'{partial}: names not in the TAIR coco json'
   184	        assert len(stems) < len(expected) or have == expected, f'{partial}: export incomplete vs coco json'
   185	    final = partial[:-len('.partial')]
   186	    os.replace(partial, final)
   187	    return final
   188	
   189	
   190	def mean(xs):

exec
/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python - <<'PY'
from looped_eval import ocr_tair as O, ocr_analyze as A
p='/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/samtext_lv1/v1_baseline'
rows=O.read_instances(p); ss={r['stem'] for r in rows}; aug=A.with_strata(rows,'satext_lv1')
print('instances',len(rows),'stems',len(ss),'out_of_charset',sum(not r['in_charset'] for r in aug))
ua={'identity':None,'seed':0,'n_steps':1,'color_fix':'adain','dataset':'satext_lv1'}
ub=dict(ua,seed=1,n_steps=2,color_fix='wavelet')
print('allow_unverified_mismatches_result',A.check_units({'unit':ua},{'unit':ub},allow_unverified=True))
PY" in /tmp/loopedvosr-47611d5.PJVJcb
 exited 1 in 796ms:
Traceback (most recent call last):
  File "<stdin>", line 1, in <module>
  File "/tmp/loopedvosr-47611d5.PJVJcb/looped_eval/ocr_analyze.py", line 23, in <module>
    from looped_eval.text_regions import instances_for
  File "/tmp/loopedvosr-47611d5.PJVJcb/looped_eval/text_regions.py", line 12, in <module>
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
FileNotFoundError: [Errno 2] No usable temporary directory found in ['/tmp', '/var/tmp', '/usr/tmp', '/tmp/loopedvosr-47611d5.PJVJcb']

exec
/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 TMPDIR=/tmp /mnt/sde/hyunbin/LoopedVOSR/env/bin/python - <<'PY'
from looped_eval import ocr_tair as O, ocr_analyze as A
p='/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/samtext_lv1/v1_baseline'
rows=O.read_instances(p); aug=A.with_strata(rows,'satext_lv1')
print('instances',len(rows),'stems',len({r['stem'] for r in rows}),'out_of_charset',sum(not r['in_charset'] for r in aug))
ua={'identity':None,'seed':0,'n_steps':1,'color_fix':'adain','dataset':'satext_lv1'}
ub=dict(ua,seed=1,n_steps=2,color_fix='wavelet')
print('allow_unverified_mismatches_result',A.check_units({'unit':ua},{'unit':ub},allow_unverified=True))
PY" in /tmp/loopedvosr-47611d5.PJVJcb
 succeeded in 2594ms:
instances 2206 stems 1000 out_of_charset 38
allow_unverified_mismatches_result False

exec
/bin/bash -lc "python - <<'PY'
import json,zipfile,os,numpy as np
sets=[('satext','/mnt/nvme1n1/unit_dataset/satext/test_ann.json','/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip'),('real_jul','/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json','/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_test.zip'),('real_oct','/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json','/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_oct/dataset_test.zip')]
for name,ap,zp in sets:
 raw=json.load(open(ap)); ann={s:[t for k,v in r.items() if isinstance(v,dict) for t in v.get('text_instances',[])] for s,r in raw.items()}; errs=[]; wrong=[]
 with zipfile.ZipFile(zp) as z:
  for s,aa in ann.items():
   ls=z.read(s+'.txt').decode().strip().splitlines()
   for i,(a,line) in enumerate(zip(aa,ls)):
    q,t=line.split(',####',1); v=np.array(list(map(float,q.split(',')))).reshape(-1,2)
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
