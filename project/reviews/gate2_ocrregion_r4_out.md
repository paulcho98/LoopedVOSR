OpenAI Codex v0.175.0
--------
workdir: /mnt/sde/hyunbin/LoopedVOSR
model: gpt-5.6-sol
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 01a268be-4620-75b3-bd03-6f75164ceed1
--------
user
You are the independent, adversarial code reviewer for the "Looped VOSR" experiment, OCR and region-recogniser review, round 4 (confirmation of the two items left open in round 3). Verify against the code; do not take the author's word for anything.

Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (git branch `looped`). Your round-3 report is `project/reviews/gate2_ocrregion_r3_out.md` (final answer near the end): OC-06, RG-02, RG-03, RG-04, RG-06 RESOLVED, no regressions, no new issues; RG-01 PARTIAL (`agreement()` did not require either input's `full_set` or compare their `expected_stems`, so a full region result checked against a limited or older spotting result could pass on a subset); RG-05 PARTIAL (a region result marked linked but with `unit.identity = None` could still enter `compare_regions()` under `--allow_unverified_identity`).

The fix is ONE commit whose subject starts with "OCR checks: agreement requires the same full image set on both sides"; find it with `git log --oneline -6` and review `git show <sha>` (files: `looped_eval/ocr_abcnet.py`, `looped_eval/ocr_analyze.py`, `tests/test_eval_abcnet.py`), reading files at that commit with `git show <sha>:<path>`. Ignore the working tree.

Author's response: `agreement()` now raises unless both the region and the spotting result have `full_set` true and a recorded `expected_stems`, and unless the two recorded sets are equal; `compare_regions()` now raises for any region result whose unit has no checkpoint identity, before pairing checks and regardless of overrides. Tests cover a spotting result with `full_set` false, missing `full_set`, missing or null `expected_stems`, a limited region result, different image sets, and an identity-less region result on either side with every override combination.

Your tasks:
1. RG-01 and RG-05: RESOLVED, PARTIAL or NOT RESOLVED, with file:line. Re-run your round-3 reproductions against the committed code, and look for any remaining way the agreement check passes on a subset or a region comparison admits an unidentified checkpoint. Also confirm that a real full spotting result produced by the current parser carries `full_set: true` and `expected_stems`, so the stricter check does not refuse legitimate full runs.
2. Regressions from this commit only.
3. New BLOCKER/MAJOR issues only.

Finish with a final line that begins with the token `G2X-R4-VERDICT-P3G9:` followed by a space and exactly one word, PASS or FINDINGS. PASS means RG-01 and RG-05 are RESOLVED and there are no new BLOCKER/MAJOR issues.

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll review only the identified commit and its committed snapshots, then rerun the round-3 reproductions against that code and report exact file:line evidence.
exec
/bin/bash -lc "git log --oneline -6
sed -n '1,260p' project/reviews/gate2_ocrregion_r3_out.md" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
eb938b3 OCR checks: agreement requires the same full image set on both sides; region comparisons require a checkpoint identity
1624b24 Region recogniser review round 1 and OCR completeness: full expected image set, strict agreement check, CPU smoke-only
6d6e49b OCR review round 1: corpus CER, export hash linkage, pairing checks, lexicon validity, provenance, instance validation
e234947 Add recognition inside ground-truth text regions with ABCNet v2's recogniser
234ad87 loop_grad_passes review round 1: diagnostic head with grad on carry passes, reject bool, legacy reference test
f3dab74 analyze: known checkpoint identities must agree even with the unverified override
OpenAI Codex v0.175.0
--------
workdir: /mnt/sde/hyunbin/LoopedVOSR
model: gpt-5.6-sol
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 01a268b5-0647-74f0-a913-fd6527ae5963
--------
user
You are the independent, adversarial code reviewer for the "Looped VOSR" experiment. This is a combined confirmation round for two reviews you ran on the secondary OCR analysis: the OCR evaluation (round 3, one residual) and the ABCNet v2 region recogniser (round 2). Verify against the code; do not take the author's word for anything.

Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (git branch `looped`). The fixes are in ONE commit whose subject starts with "Region recogniser review round 1 and OCR completeness:"; find it with `git log --oneline -6` and review `git show <sha>` together with the resulting files at that commit (`git show <sha>:<path>`). Files: `looped_eval/ocr_abcnet.py`, `looped_eval/ocr_analyze.py`, `looped_eval/ocr_common.py`, `looped_eval/ocr_regions.py`, `looped_eval/ocr_tair.py`, `looped_eval/tair/abcnet_regions.py`, `looped_eval/tair/bezier.py`, `tests/test_eval_ocr.py`, `tests/test_eval_abcnet.py`, `tests/fixtures/`. Your earlier reports: `project/reviews/gate2_ocr_r2_out.md` (OC-06 PARTIAL: whole-image omission passed validation) and `project/reviews/gate2_region_r1_out.md` (RG-01 BLOCKER, RG-02 to RG-06 MAJOR, plus your note that the worst pointwise fit deviation of 22.6 px was not guarded). Ignore the working tree. External material (read-only, not project code): `/mnt/nvme1n1/hyunbin/TAIR_eval/`.

Author's response:
- OC-06 residual and RG-04: on both paths the expected image set now comes from the dataset's coco json, never from the output. A full run must cover every expected image and every annotated instance exactly once; on the spotting path every expected image must also appear in `summary.csv`. On the region path the runner records the exact set it requested (`requested_stems`: the first N images in loader order with `--limit`, otherwise all), the child writes a manifest of the images it processed, and the two must be equal. Zero rows is an error and the child fails if it processed no image. Results record `expected_stems` and `full_set`; comparisons require identical recorded sets and report whether it is the full set. The spotting test fixtures are now explicitly limited runs.
- RG-01: `agreement()` refuses limited or non-reportable (CPU) region results; the CLI refuses `--agreement_with` together with `--limit` or CPU; every matched spotting instance must have a region row, with both counts reported.
- RG-02: a failed agreement check writes its diagnostic file and exits non-zero.
- RG-03: agreement compares raw decoded strings after `str.casefold()` only; criterion B uses the spotting protocol's own correctness for the spotter side and the project's word-correct rule for the region side; both definitions are written into the output.
- RG-05: `linked_unit()` requires a non-null checkpoint identity; unlinked input needs the explicit override and is marked; `compare_regions()` refuses unlinked region results even with overrides.
- RG-06: CPU mode requires an explicit smoke flag in both the child and the runner and marks its output `reportable: false`; the collector, the agreement check and the comparison refuse non-reportable output; documentation states that the CPU fixtures test decoding and plumbing only. The spotter's code is untouched.
- Poor-fit flag: each row records the maximum pointwise fit deviation and `poor_fit` when it exceeds 10% of text height (10 SA-Text and 5 Real-Text instances); flagged instances form a stratum and are not excluded.
- 118 CPU tests pass across the four evaluation test files.

Your tasks:
1. For OC-06 and each of RG-01..RG-06: RESOLVED, PARTIAL (say exactly what remains) or NOT RESOLVED, with file:line at the fix commit. Try to defeat each: a whole image, or a whole image's instances, still dropped silently on either path (full and limited runs); an agreement check that passes on a subset, on CPU output, or with a looser comparator; a failed agreement that does not stop a pipeline; a region result with no checkpoint identity entering a comparison; CPU output reaching any reported number; a limited run compared against a full one.
2. Regressions from this commit: the parsing of real existing TAIR outputs (re-check that a full real output directory still parses and that its recomputed scores equal the logged ones; a real full run must satisfy the new full-set rule), consistency of the changed row and result formats across every consumer at that commit, and the evaluator itself (`eval_looped.py` should be unchanged by this commit; say so).
3. New BLOCKER/MAJOR issues only. No new minors or style points.

Format: one block per finding id with status and evidence; then "Regressions" and "New issues" (say "none" where there are none); then one line stating what still cannot be verified without a GPU. Finish with a final line that begins with the token `G2X-R3-VERDICT-T1B6:` followed by a space and exactly one word, PASS or FINDINGS. PASS means OC-06 and RG-01..RG-06 are RESOLVED and there are no new BLOCKER/MAJOR issues.

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll locate the exact commit, read both prior reports, and reconstruct each data path from the committed files only. I’ll then run targeted tests plus real TAIR-output checks against that commit without using the working tree as evidence.
exec
/bin/bash -lc "sed -n '1,320p' project/reviews/gate2_region_r1_out.md" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
OpenAI Codex v0.175.0
--------
workdir: /mnt/sde/hyunbin/LoopedVOSR
model: gpt-5.6-sol
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 01a2689a-1e5c-7493-913e-769cfe2a5954
--------
user
You are the independent, adversarial code reviewer for the "Looped VOSR" experiment. This review covers ONE new commit: recognition of text inside ground-truth regions using ABCNet v2's own recogniser. It is a secondary analysis (not part of the pre-registered decision rule), but its per-instance right/wrong outcomes will be reported, so geometry or attribution errors matter. Verify everything against the code; do not take the author's word for anything.

Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (git branch `looped`). The commit under review is the one whose subject starts with "Add recognition inside ground-truth text regions with ABCNet v2's recogniser"; find it with `git log --oneline -10` and review `git show <sha>`, reading files at the commit with `git show <sha>:<path>`. Files: `looped_eval/tair/bezier.py`, `looped_eval/tair/abcnet_regions.py`, `looped_eval/ocr_abcnet.py`, `looped_eval/ocr_regions.py` (a helper factored out), `tests/test_eval_abcnet.py`, `tests/fixtures/abcnet_regions/`. It builds on the OCR commit ("Add OCR secondary evaluation ..."), which has its own review running; judge this commit's diff. Ignore the working tree.

External material you may READ but which is not project code and not under review: the ABCNet v2 checkout at `/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/` (in particular `adet/modeling/roi_heads/text_head.py`, `adet/modeling/roi_heads/attn_predictor.py`, `adet/layers/csrc/BezierAlign/`, `adet/modeling/poolers.py`, `adet/evaluation/text_evaluation_all.py`, `configs/BAText/`, `tools/train_net.py`), its conda env `abcnet_tair`, and the annotations (`/mnt/nvme1n1/unit_dataset/satext/test_ann.json` and the Real-Text annotation the code points at). Paths inside that checkout refer to `/mnt/dataset1/hyunbin/TAIR_eval`, which no longer exists; the tree is at `/mnt/nvme1n1/hyunbin/TAIR_eval`.

## What the commit claims to do
1. `looped_eval/tair/bezier.py`: converts a 16-point polygon (8 top points in reading direction, then 8 bottom points listed from the reading end back to the start) into the 8 cubic Bezier control points ABCNet v2 expects (points 0-3 the top edge in reading direction; points 4-7 the bottom edge stored from the reading end back to the start), detects and reverses counter-clockwise polygons, flags vertical text, and reports the fit residual.
2. `looped_eval/tair/abcnet_regions.py` (runs inside `abcnet_tair`, started isolated from a private working directory, no bytecode, in-process translation of the stale path prefix): builds the model from the protocol's config and checkpoint via the checkout's own `tools/train_net.py`, loads images through the protocol's own test loader (so the 512 px image is resized to 1000 px as in the protocol; the scale is taken from the loaded tensor), scales the fitted control points to the network input, feeds them to the text head as proposals, and decodes with the protocol's own `TextEvaluator.decode`. Confidence is defined as the geometric mean of the per-step maximum probability up to and including the first end token, captured by a forward hook. On CPU only it swaps SyncBatchNorm for BatchNorm2d (claimed exact in eval mode).
3. `looped_eval/ocr_abcnet.py`: runner and parser on our side; links results to the evaluation unit (checkpoint identity, seed, pass count) and an image fingerprint; checks every row's ground-truth string against our annotations and that every instance of every image is covered; writes rows in the format the OCR analysis already consumes; `agreement` compares region strings with an ABCNet v2 spotting run on instances the spotter matched and fails the integration if exact agreement is below 0.80 or if the region reader is right on fewer than 0.90 of the instances the protocol read correctly.
4. Author's evidence: a CPU run in `abcnet_tair` on 2 SA-Text HQ images read 3 of 3 instances correctly; fit residuals on all real polygons (median 0.07 px, p99 below 2 px).

## What to hunt for
- Geometry: is the claimed control-point order what `BezierAlign` and the text head actually use (read the C++/CUDA sampling code and the pooler)? Top versus bottom, reading direction, the reversed storage of the bottom edge, x/y order, and the coordinate frame (network-input pixels after the test resize, padding only bottom/right). Would a mirrored or upside-down crop still read simple strings correctly on a few examples and so hide an error (3 of 3 on easy HQ text is weak evidence)? Does the polygon convention assumed for the annotations hold for both SA-Text and Real-Text (check real annotation files)? What happens for polygons that are not 16 points?
- The Bezier fit: correctness of the least-squares fit and its parameterisation, end-point handling, degenerate or near-degenerate polygons, and whether fitting top and bottom independently can produce a self-intersecting region.
- Whether feeding ground-truth regions is really in distribution for this checkpoint (the training branch of the text head, the `USE_AET` setting), and whether anything in the inference path differs from how the protocol itself calls the text head (feature levels, pooler resolution and scale assignment by box size, batch handling of many proposals, image batching).
- Decoding and confidence: the same character set and stopping rule as the protocol's evaluator; the hook capturing the right tensor; the confidence definition computed as stated.
- Attribution: instance index to annotation mapping, image to unit linkage, mixing of datasets or levels, stale outputs being re-parsed, and whether the ground-truth and coverage checks can pass vacuously.
- The agreement check: is it comparing the same instances (matching rule, IoU threshold), the same images (fingerprint), with a sensible normalisation, and are the two failure criteria implemented as stated? Could it pass when the integration is wrong?
- Isolation: anything written into the TAIR installation; anything in the path translation that could silently point the model or evaluator at a wrong file.
- The SyncBatchNorm swap: exactness claim and whether it can leak into GPU runs.
- Tests that pass vacuously; whether the recorded fixtures exercise what is claimed.

## How to report
Quote file:line at the commit. No style or naming remarks. For each finding: id (RG-01, ...), severity (BLOCKER = wrong outcomes or an invalid comparison; MAJOR = likely to mislead or fail in a real run; MINOR = worth fixing, does not change conclusions), evidence, a concrete failure scenario, and the smallest fix. Most severe first. Under "Verified correct", one line each for the important things you checked. State explicitly what could not be verified without a GPU.

Finish with a final line that begins with the token `G2R-R1-VERDICT-L7Q4:` followed by a space and exactly one word, PASS or FINDINGS.

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll identify the target and base commits, then reconstruct the reviewed files directly from the target commit—not the working tree. I’ll cross-check the geometry and inference path against ABCNet v2’s implementation and both annotation sources, then run only commit-pinned tests or scratch analyses that cannot contaminate the checkout.
exec
/bin/bash -lc 'git log --oneline -10' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
e234947 Add recognition inside ground-truth text regions with ABCNet v2's recogniser
234ad87 loop_grad_passes review round 1: diagnostic head with grad on carry passes, reject bool, legacy reference test
f3dab74 analyze: known checkpoint identities must agree even with the unverified override
47611d5 Add OCR secondary evaluation: TAIR spotting protocol runner, image export, parsing and analysis
4a68425 Diagnostics review round 1: checkpoint identity, source clustering, one-step only, latent text split
1f8aea1 Add gradient through the last N passes (loop_grad_passes)
430994f Add per-pass correction diagnostics, measured feedback magnitude and paired-gain analysis
423bdd1 Add feedback-only training on a frozen backbone; harden gradient tests
7b07779 plan: integrate external design review (paired gains, diagnostics, frozen-control and two-pass experiments)
415c6ed plan: record repository setup and conventions

exec
/bin/bash -lc 'git show --stat --oneline --decorate --summary e234947 && git diff --name-status e234947''^ e234947 && git show --format=fuller --no-ext-diff --find-renames e234947 -- looped_eval/tair/bezier.py looped_eval/tair/abcnet_regions.py looped_eval/ocr_abcnet.py looped_eval/ocr_regions.py tests/test_eval_abcnet.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
e234947 (HEAD -> looped) Add recognition inside ground-truth text regions with ABCNet v2's recogniser
 looped_eval/ocr_abcnet.py                          | 146 +++++++++++++++
 looped_eval/ocr_regions.py                         |  21 ++-
 looped_eval/tair/abcnet_regions.py                 | 171 +++++++++++++++++
 looped_eval/tair/bezier.py                         |  82 +++++++++
 tests/fixtures/abcnet_regions/fixture.json         |   1 +
 .../abcnet_regions/regions_hq_2images.jsonl        |   3 +
 tests/test_eval_abcnet.py                          | 205 +++++++++++++++++++++
 7 files changed, 620 insertions(+), 9 deletions(-)
 create mode 100644 looped_eval/ocr_abcnet.py
 create mode 100644 looped_eval/tair/abcnet_regions.py
 create mode 100644 looped_eval/tair/bezier.py
 create mode 100644 tests/fixtures/abcnet_regions/fixture.json
 create mode 100644 tests/fixtures/abcnet_regions/regions_hq_2images.jsonl
 create mode 100644 tests/test_eval_abcnet.py
A	looped_eval/ocr_abcnet.py
M	looped_eval/ocr_regions.py
A	looped_eval/tair/abcnet_regions.py
A	looped_eval/tair/bezier.py
A	tests/fixtures/abcnet_regions/fixture.json
A	tests/fixtures/abcnet_regions/regions_hq_2images.jsonl
A	tests/test_eval_abcnet.py
commit e234947466dee55f1dd38e814916b706bb294f20
Author:     paulcho98 <paul.hyunbin@gmail.com>
AuthorDate: Sat Dec 12 13:54:12 2026 +0900
Commit:     paulcho98 <paul.hyunbin@gmail.com>
CommitDate: Sat Dec 12 13:54:12 2026 +0900

    Add recognition inside ground-truth text regions with ABCNet v2's recogniser
    
    For each annotated text instance, cubic Bezier control points are fitted
    to the 16-point polygon, scaled to the network input, and passed to
    ABCNet v2's text head as proposals; strings are decoded with the
    protocol's own decoder. Runs inside the spotter's environment through the
    same isolated launcher conventions as the spotting runner and writes the
    per-instance rows the OCR analysis already reads, so transitions and
    strata are independent of detection. Includes an agreement check against
    an ABCNet v2 spotting run on matched instances, with failure thresholds
    fixed in advance (agreement < 0.80, or correct on < 0.90 of the instances
    the protocol read correctly).
    
    Secondary analysis only. Not yet reviewed; not yet run on a GPU.

diff --git a/looped_eval/ocr_abcnet.py b/looped_eval/ocr_abcnet.py
new file mode 100644
index 0000000..d90f73e
--- /dev/null
+++ b/looped_eval/ocr_abcnet.py
@@ -0,0 +1,146 @@
+"""Recognition inside ground-truth regions with ABCNet v2's own recogniser (runner, parsing, agreement).
+
+Runs looped_eval/tair/abcnet_regions.py in the abcnet_tair env, with the same conventions as the
+spotting runner (looped_eval.ocr_tair): isolated start, private working directory under --out, path
+translation while /mnt/dataset1/hyunbin/TAIR_eval is missing, image names checked against the coco
+json, and the eval_looped unit (checkpoint identity, seed, pass count) recorded from the export dir.
+
+  python -m looped_eval.ocr_abcnet --images <unit>_export --dataset satext_lv1 --gpu 6 --out <unit>_abcnet_regions
+
+result.json: rows (one per ground-truth instance, the ocr_regions row format: stem, gt_idx, gt_text,
+pred, confidence, correct, cer, strata ... plus bezier fit info), summary (word accuracy, CER),
+unit, images_sha256. Compare two runs with looped_eval.ocr_analyze.compare_region_rows.
+
+Integration check for the first GPU session (agreement): on the instances that ABCNet v2's spotting
+run matched to a ground-truth instance (IoU > 0.5), compare the region recogniser's string with the
+string the spotter recognised from its own proposal. Pre-registered failure criteria (either fails
+the integration): (A) case-insensitive exact agreement < 0.80 over all matched instances; (B) among
+instances the spotting protocol read correctly, the region recogniser reads < 0.90 correctly.
+"""
+import argparse
+import json
+import os
+import subprocess
+import time
+
+from looped_eval.ocr_common import normalize
+from looped_eval.ocr_regions import score_row, summarize
+from looped_eval.ocr_tair import (CONDA, OLD_ROOT, SPOTTERS, TAIR_DATASETS, TAIR_ROOT, expected_files,
+                                  image_dir_fingerprint, unit_of)
+from looped_eval.text_regions import ANNOTATIONS, instances_for
+
+SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tair', 'abcnet_regions.py')
+AGREE_MIN, PROTOCOL_CORRECT_MIN = 0.80, 0.90
+
+
+def build_command(dataset, image_dir, out_dir, device='cuda', limit=None):
+    import hashlib
+    s, (prefix, _, coco) = SPOTTERS['abcnet'], TAIR_DATASETS[dataset]
+    name = f'{prefix}__lvosr_regions_{hashlib.sha1(os.path.realpath(image_dir).encode()).hexdigest()[:12]}'
+    cmd = [f'{CONDA}/abcnet_tair/bin/python', '-I', SCRIPT, '--repo', s['repo'],
+           '--config', os.path.join(s['repo'], s['config']), '--weights', os.path.join(s['repo'], s['weights']),
+           '--name', name, '--coco_json', coco, '--image_root', os.path.realpath(image_dir),
+           '--annotations', ANNOTATIONS[dataset], '--output_dir', os.path.join(out_dir, 'd2'),
+           '--out', os.path.join(out_dir, 'regions.jsonl'), '--device', device]
+    if limit:
+        cmd += ['--limit', str(limit)]
+    if not os.path.isdir(OLD_ROOT):
+        cmd += ['--remap', f'{OLD_ROOT}={TAIR_ROOT}']
+    return cmd
+
+
+def collect(regions_jsonl, dataset):
+    """Raw recogniser lines -> scored rows (checked against our annotations) and a summary."""
+    with open(regions_jsonl, encoding='utf-8') as f:
+        raw = [json.loads(line) for line in f]
+    stems = sorted({r['stem'] for r in raw})
+    ann = dict(zip(stems, instances_for(dataset, stems)))
+    rows = []
+    for r in raw:
+        t = ann[r['stem']][r['gt_idx']]
+        if t['text'] != r['gt_text']:
+            raise ValueError(f'{r["stem"]}#{r["gt_idx"]}: recogniser GT {r["gt_text"]!r} != annotation {t["text"]!r}')
+        row = score_row(r['stem'], r['gt_idx'], t, r['pred'], r['confidence'], dataset)
+        row.update(fit_rms=r['fit_rms'], vertical=r['vertical'], reversed=r['reversed'])
+        rows.append(row)
+    if sorted((r['stem'], r['gt_idx']) for r in rows) != sorted((s, i) for s in stems for i in range(len(ann[s]))):
+        raise ValueError('recogniser output does not cover every annotated instance of its images')
+    return rows, summarize(rows)
+
+
+def agreement(region_result, tair_result, mode='e2e_none'):
+    """Region recogniser vs the ABCNet v2 spotting run on the same images, on the instances the spotter
+    matched."""
+    if tair_result['spotter'] != 'abcnet':
+        raise ValueError('agreement is defined against an ABCNet v2 spotting run')
+    for k in ('dataset', 'images_sha256'):
+        if region_result[k] != tair_result[k]:
+            raise ValueError(f'region and spotting runs differ in {k}')
+    reg = {(r['stem'], r['gt_idx']): r for r in region_result['rows']}
+    matched = [i for i in tair_result['modes'][mode]['instances'] if i['outcome'] != 'missed']
+    pairs = [(i, reg[(i['stem'], i['gt_idx'])]) for i in matched if (i['stem'], i['gt_idx']) in reg]
+    if not pairs:
+        raise ValueError('no matched instance in common')
+    same = [normalize(i['pred']) == normalize(r['pred']) for i, r in pairs]
+    prot_ok = [r for i, r in pairs if i['correct']]
+    a = sum(same) / len(same)
+    b = (sum(1 for r in prot_ok if r['correct']) / len(prot_ok)) if prot_ok else None
+    return {'n_matched': len(pairs), 'agreement': a, 'n_protocol_correct': len(prot_ok),
+            'region_correct_given_protocol_correct': b,
+            'criteria': {'agreement_min': AGREE_MIN, 'region_correct_given_protocol_correct_min': PROTOCOL_CORRECT_MIN},
+            'passed': a >= AGREE_MIN and (b is None or b >= PROTOCOL_CORRECT_MIN)}
+
+
+def run(dataset, image_dir, out_dir, gpu, device='cuda', limit=None):
+    names = expected_files(dataset)
+    have = sorted(f for f in os.listdir(image_dir) if f.endswith('.png'))
+    if have != names:
+        raise SystemExit(f'{image_dir}: image names differ from {TAIR_DATASETS[dataset][2]}')
+    if os.path.exists(os.path.join(out_dir, 'result.json')):
+        raise SystemExit(f'{out_dir}/result.json exists; use a new --out')
+    unit = unit_of(image_dir)
+    if unit is not None and unit['dataset'] != dataset:
+        raise SystemExit(f'{image_dir} belongs to a {unit["dataset"]} unit, not {dataset}')
+    work = os.path.join(out_dir, 'work')
+    os.makedirs(work, exist_ok=False)
+    cmd = build_command(dataset, image_dir, out_dir, device, limit)
+    env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if device == 'cpu' else str(gpu))
+    t0 = time.time()
+    with open(os.path.join(out_dir, 'run.log'), 'w') as log:
+        rc = subprocess.call(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
+    if rc != 0:
+        raise SystemExit(f'ABCNet v2 region recognition on {dataset} failed (rc={rc}); see {out_dir}/run.log')

exec
/bin/bash -lc 'tail -n 180 project/reviews/gate2_ocrregion_r3_out.md
git show --stat --oneline --decorate --summary eb938b3
git diff --name-status eb938b3''^ eb938b3
git show --format=fuller --no-ext-diff --find-renames eb938b3 -- looped_eval/ocr_abcnet.py looped_eval/ocr_analyze.py tests/test_eval_abcnet.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
    tempdir = _get_default_tempdir()
  File "/usr/lib/python3.10/tempfile.py", line 362, in _get_default_tempdir
    raise FileNotFoundError(_errno.ENOENT,
FileNotFoundError: [Errno 2] No usable temporary directory found in ['/tmp', '/var/tmp', '/usr/tmp', '/tmp/loopedvosr-1624b24.jTCTVv']

exec
/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c \"from looped_eval.ocr_abcnet import agreement; reg={'dataset':'satext_lv1','images_sha256':'h','limit':None,'reportable':True,'full_set':True,'expected_stems':['a','b'],'rows':[{'stem':'a','gt_idx':0,'pred':'OK','correct':True}]}; spot={'spotter':'abcnet','dataset':'satext_lv1','images_sha256':'h','full_set':False,'expected_stems':['a'],'modes':{'e2e_none':{'instances':[{'stem':'a','gt_idx':0,'pred':'ok','correct':True,'outcome':'correct'}]}}}; print(agreement(reg,spot))\"" in /tmp/loopedvosr-1624b24.jTCTVv
 succeeded in 1199ms:
{'n_spotting_matched': 1, 'n_compared': 1, 'agreement': 1.0, 'n_protocol_correct': 1, 'region_correct_given_protocol_correct': 1.0, 'definitions': {'agreement': 'raw decoded strings equal after str.casefold() only', 'protocol_correct': "the spotting protocol's own match (transcription_match)", 'region_correct': 'ocr_common.word_correct (our normalisation)'}, 'criteria': {'agreement_min': 0.8, 'region_correct_given_protocol_correct_min': 0.9}, 'passed': True}

exec
/bin/bash -lc 'mkdir -p /tmp/loopedvosr-1624b24.jTCTVv/.real/testr_sa
mkdir -p /tmp/loopedvosr-1624b24.jTCTVv/.real/abcnet_sa
mkdir -p /tmp/loopedvosr-1624b24.jTCTVv/.real/testr_real
ln -s /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv1_non_lexicon/v1_baseline/log.txt /tmp/loopedvosr-1624b24.jTCTVv/.real/testr_sa/run.log
ln -s /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/samtext_lv1/v1_baseline /tmp/loopedvosr-1624b24.jTCTVv/.real/testr_sa/details
ln -s /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/v1_baseline/log.txt /tmp/loopedvosr-1624b24.jTCTVv/.real/abcnet_sa/run.log
ln -s /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/v1_baseline /tmp/loopedvosr-1624b24.jTCTVv/.real/abcnet_sa/details
ln -s /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/real_benchmark_non_lexicon/v1_baseline/log.txt /tmp/loopedvosr-1624b24.jTCTVv/.real/testr_real/run.log
ln -s /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/real_benchmark/v1_baseline /tmp/loopedvosr-1624b24.jTCTVv/.real/testr_real/details' in /tmp/loopedvosr-1624b24.jTCTVv
 succeeded in 0ms:
exec
/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c \"from looped_eval.ocr_tair import collect; cases=[('/tmp/loopedvosr-1624b24.jTCTVv/.real/testr_sa','testr','satext_lv1',False),('/tmp/loopedvosr-1624b24.jTCTVv/.real/abcnet_sa','abcnet','satext_lv1',False),('/tmp/loopedvosr-1624b24.jTCTVv/.real/testr_real','testr','realtext',False)];
for p,s,d,l in cases:
 r=collect(p,s,d,l); print(s,d,'full_set',r['full_set'],'expected',len(r['expected_stems']),'protocol',r['protocol']);
 for m,v in r['modes'].items(): print(' ',m,'summary_rows',len(v['per_image']),'instances',len(v['instances']),'restricted',v['restricted']['e2e'])\"" in /tmp/loopedvosr-1624b24.jTCTVv
 succeeded in 2394ms:
testr satext_lv1 full_set True expected 1000 protocol {'det': {'precision': 0.8402, 'recall': 0.6006, 'hmean': 0.7005}, 'e2e_none': {'precision': 0.4147, 'recall': 0.2965, 'hmean': 0.3458}}
  e2e_none summary_rows 1000 instances 2206 restricted {'precision': 0.41471147748890297, 'recall': 0.2964641885766092, 'hmean': 0.3457573354480571}
abcnet satext_lv1 full_set True expected 1000 protocol {'det': {'precision': 0.8134, 'recall': 0.6265, 'hmean': 0.7078}, 'e2e_none': {'precision': 0.3808, 'recall': 0.2933, 'hmean': 0.3314}, 'e2e_full': {'precision': 0.4597, 'recall': 0.354, 'hmean': 0.4}}
  e2e_none summary_rows 1000 instances 2206 restricted {'precision': 0.38081224249558565, 'recall': 0.2932910244786945, 'hmean': 0.33137003841229196}
  e2e_full summary_rows 1000 instances 2206 restricted {'precision': 0.45968216597998823, 'recall': 0.3540344514959202, 'hmean': 0.39999999999999997}
testr realtext full_set True expected 847 protocol {'det': {'precision': 0.8337, 'recall': 0.646, 'hmean': 0.7279}, 'e2e_none': {'precision': 0.6027, 'recall': 0.467, 'hmean': 0.5263}}
  e2e_none summary_rows 932 instances 1857 restricted {'precision': 0.6026871401151631, 'recall': 0.5072697899838449, 'hmean': 0.5508771929824561}

exec
/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c \"from looped_eval.tair.bezier import polygon_to_bezier; from looped_eval.text_regions import load_annotations;
for ds in ('satext_lv1','realtext'):
 xs=[polygon_to_bezier(t['polygon'])[1] for its in load_annotations(ds).values() for t in its]; print(ds,'n',len(xs),'poor',sum(x['poor_fit'] for x in xs),'worst_fit_max',max(x['fit_max'] for x in xs))\"" in /tmp/loopedvosr-1624b24.jTCTVv
 succeeded in 12321ms:
satext_lv1 n 2206 poor 10 worst_fit_max 22.643511396019306
realtext n 1857 poor 5 worst_fit_max 13.694623213535301

exec
/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c \"from looped_eval.ocr_analyze import compare_regions; row={'stem':'sa_827563_crop_0','gt_idx':0,'correct':True,'pred':'x','height_bin':'x','length_bin':'x','kind':'x','level':'lv1'}; u={'dataset':'satext_lv1','seed':0,'n_steps':1,'color_fix':None,'n_loops':1,'identity':None}; a={'recogniser':'abcnet_v2_gt_regions','dataset':'satext_lv1','reportable':True,'linked':True,'unit':u,'expected_stems':['sa_827563_crop_0'],'full_set':False,'rows':[row],'images_sha256':'a'}; b={**a,'unit':{**u,'n_loops':4},'images_sha256':'b'}; r=compare_regions(a,b,n_boot=10,allow_unverified=True); print(r['identity_verified'],r['pairing_verified'],r['full_set'])\"" in /tmp/loopedvosr-1624b24.jTCTVv
 succeeded in 1485ms:
False True False

codex
The real-output replay passes the new full-set rule: 1,000/2,206 SA-Text entries for both spotters and 847/1,857 included Real-Text entries, with the same logged/recomputed scores. I did find one concrete subset escape in `agreement()`: it rejects a limited region result but never requires the spotting result itself to be `full_set`, so a limited spotting record can still pass. I’m checking whether any second issue reaches BLOCKER/MAJOR severity before finalizing.
 succeeded in 183778ms:
........................................................................ [ 61%]
..............................................                           [100%]
118 passed in 182.04s (0:03:02)

exec
/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c \"from looped_eval.ocr_tair import collect; from looped_eval.ocr_common import in_charset; r=collect('/tmp/loopedvosr-1624b24.jTCTVv/.real/abcnet_sa','abcnet','satext_lv1',False); xs=r['modes']['e2e_none']['instances']; print('protocol_correct_nonascii',sum(x['correct'] and not in_charset(x['gt_text']) for x in xs),'protocol_correct',sum(x['correct'] for x in xs),'nonascii',sum(not in_charset(x['gt_text']) for x in xs))\"" in /tmp/loopedvosr-1624b24.jTCTVv
 succeeded in 1557ms:
protocol_correct_nonascii 0 protocol_correct 647 nonascii 38

exec
/bin/bash -lc 'rm -rf /tmp/loopedvosr-1624b24.jTCTVv' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
codex
### OC-06 — RESOLVED

Spotting defaults to the complete COCO-derived stem set, requires every stem in `summary.csv`, and validates every annotated instance exactly once at [ocr_tair.py:135](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_tair.py:135). Limited fixtures must supply and record their expected subset.

The region path independently records requested stems, checks the child’s processed-image manifest, rejects zero rows, and validates every instance at [ocr_abcnet.py:67](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_abcnet.py:67). The child rejects zero processed images and atomically writes its manifest at [abcnet_regions.py:172](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/tair/abcnet_regions.py:172).

Comparisons require identical recorded sets and verify per-image coverage at [ocr_analyze.py:94](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_analyze.py:94). I could not silently remove a whole expected image or all its instances on either path.

### RG-01 — PARTIAL

The region-side fixes work: limited or non-reportable results are refused, and every matched spotting instance must have a region row at [ocr_abcnet.py:113](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_abcnet.py:113). The CLI also rejects its own `--limit` or CPU mode with `--agreement_with` at [ocr_abcnet.py:185](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_abcnet.py:185).

What remains: `agreement()` never requires either input’s `full_set` or compares their `expected_stems`. I reproduced a reportable full region result against a spotting result marked `full_set: false`; its sole matching instance produced `"passed": true`. An old or explicitly limited spotting record can therefore still validate agreement on a subset. Require both results to be full-set and their recorded stem sets to match.

### RG-02 — RESOLVED

The diagnostic is written first, then failed criteria raise `SystemExit` at [ocr_abcnet.py:193](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_abcnet.py:193). The committed test confirms the nonzero path while preserving `agreement.json`.

### RG-03 — RESOLVED

Agreement uses only `(pred or '').casefold()` at [ocr_abcnet.py:128](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_abcnet.py:128); punctuation and whitespace are not normalized away. Criterion B uses the spotting row’s protocol correctness and the region row’s project-scored correctness. Both definitions are saved at [ocr_abcnet.py:132](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_abcnet.py:132).

### RG-04 — RESOLVED

Coverage is no longer output-derived. Requested stems come from the dataset COCO JSON; the processed manifest must match exactly; instance validation covers that independent set; and empty output fails at [ocr_abcnet.py:74](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_abcnet.py:74). The child independently fails if no image was processed at [abcnet_regions.py:176](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/tair/abcnet_regions.py:176).

### RG-05 — PARTIAL

New region runs are protected: `linked_unit()` rejects linked units without checkpoint identity at [ocr_tair.py:217](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_tair.py:217), and `compare_regions()` refuses explicitly unlinked results even with overrides at [ocr_analyze.py:140](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_analyze.py:140).

What remains: a result marked linked but with `unit.identity = None` still enters comparison when `--allow_unverified_identity` is used. `check_pairing()` explicitly permits that at [ocr_analyze.py:77](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_analyze.py:77). I reproduced a completed region comparison returning a numeric result with `identity_verified: false`. `compare_regions()` must independently require a non-null identity if region comparisons are never to admit unidentified checkpoints.

### RG-06 — RESOLVED

CPU requires the explicit smoke flag in both runner and child at [ocr_abcnet.py:141](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_abcnet.py:141) and [abcnet_regions.py:85](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/tair/abcnet_regions.py:85). The child marks CPU output non-reportable; default collection, agreement, and comparison reject it at [ocr_abcnet.py:82](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_abcnet.py:82) and [ocr_analyze.py:146](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_analyze.py:146). CPU smoke diagnostics cannot reach a reportable comparison.

## Regressions

None found.

- Exact-commit suite: **118 passed** across the four evaluation test files.
- Full existing TAIR outputs satisfy the new full-set rule:
  - TESTR SA-Text: 1,000 images, 2,206 instances; recomputed F `0.345757…`, logged `0.3458`.
  - ABCNet non-lexicon: recomputed F `0.331370…`, logged `0.3314`.
  - ABCNet full lexicon: recomputed F `0.400000`, logged `0.4000`.
  - TESTR Real-Text: `full_set: true` for all 847 expected images and 1,857 instances; protocol F remains `0.5263`, restricted F `0.550877…`.
- Changed row/result fields are consistent across committed consumers.
- `fit_max` and `poor_fit` propagate into rows; recomputation found 10 SA-Text and 5 Real-Text flags, with worst deviation `22.6435 px`. Flagged rows remain scored.
- `eval_looped.py` is unchanged by `1624b24`.

## New issues

None beyond the unresolved RG-01 and RG-05 cases above.

Still unverifiable without a GPU: actual CUDA region inference and BezierAlign outputs, full-run memory behavior, and whether the two agreement thresholds pass on a genuine full GPU run.

G2X-R3-VERDICT-T1B6: FINDINGS
tokens used
112,898
### OC-06 — RESOLVED

Spotting defaults to the complete COCO-derived stem set, requires every stem in `summary.csv`, and validates every annotated instance exactly once at [ocr_tair.py:135](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_tair.py:135). Limited fixtures must supply and record their expected subset.

The region path independently records requested stems, checks the child’s processed-image manifest, rejects zero rows, and validates every instance at [ocr_abcnet.py:67](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_abcnet.py:67). The child rejects zero processed images and atomically writes its manifest at [abcnet_regions.py:172](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/tair/abcnet_regions.py:172).

Comparisons require identical recorded sets and verify per-image coverage at [ocr_analyze.py:94](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_analyze.py:94). I could not silently remove a whole expected image or all its instances on either path.

### RG-01 — PARTIAL

The region-side fixes work: limited or non-reportable results are refused, and every matched spotting instance must have a region row at [ocr_abcnet.py:113](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_abcnet.py:113). The CLI also rejects its own `--limit` or CPU mode with `--agreement_with` at [ocr_abcnet.py:185](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_abcnet.py:185).

What remains: `agreement()` never requires either input’s `full_set` or compares their `expected_stems`. I reproduced a reportable full region result against a spotting result marked `full_set: false`; its sole matching instance produced `"passed": true`. An old or explicitly limited spotting record can therefore still validate agreement on a subset. Require both results to be full-set and their recorded stem sets to match.

### RG-02 — RESOLVED

The diagnostic is written first, then failed criteria raise `SystemExit` at [ocr_abcnet.py:193](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_abcnet.py:193). The committed test confirms the nonzero path while preserving `agreement.json`.

### RG-03 — RESOLVED

Agreement uses only `(pred or '').casefold()` at [ocr_abcnet.py:128](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_abcnet.py:128); punctuation and whitespace are not normalized away. Criterion B uses the spotting row’s protocol correctness and the region row’s project-scored correctness. Both definitions are saved at [ocr_abcnet.py:132](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_abcnet.py:132).

### RG-04 — RESOLVED

Coverage is no longer output-derived. Requested stems come from the dataset COCO JSON; the processed manifest must match exactly; instance validation covers that independent set; and empty output fails at [ocr_abcnet.py:74](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_abcnet.py:74). The child independently fails if no image was processed at [abcnet_regions.py:176](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/tair/abcnet_regions.py:176).

### RG-05 — PARTIAL

New region runs are protected: `linked_unit()` rejects linked units without checkpoint identity at [ocr_tair.py:217](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_tair.py:217), and `compare_regions()` refuses explicitly unlinked results even with overrides at [ocr_analyze.py:140](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_analyze.py:140).

What remains: a result marked linked but with `unit.identity = None` still enters comparison when `--allow_unverified_identity` is used. `check_pairing()` explicitly permits that at [ocr_analyze.py:77](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_analyze.py:77). I reproduced a completed region comparison returning a numeric result with `identity_verified: false`. `compare_regions()` must independently require a non-null identity if region comparisons are never to admit unidentified checkpoints.

### RG-06 — RESOLVED

CPU requires the explicit smoke flag in both runner and child at [ocr_abcnet.py:141](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_abcnet.py:141) and [abcnet_regions.py:85](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/tair/abcnet_regions.py:85). The child marks CPU output non-reportable; default collection, agreement, and comparison reject it at [ocr_abcnet.py:82](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_abcnet.py:82) and [ocr_analyze.py:146](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_analyze.py:146). CPU smoke diagnostics cannot reach a reportable comparison.

## Regressions

None found.

- Exact-commit suite: **118 passed** across the four evaluation test files.
- Full existing TAIR outputs satisfy the new full-set rule:
  - TESTR SA-Text: 1,000 images, 2,206 instances; recomputed F `0.345757…`, logged `0.3458`.
  - ABCNet non-lexicon: recomputed F `0.331370…`, logged `0.3314`.
  - ABCNet full lexicon: recomputed F `0.400000`, logged `0.4000`.
  - TESTR Real-Text: `full_set: true` for all 847 expected images and 1,857 instances; protocol F remains `0.5263`, restricted F `0.550877…`.
- Changed row/result fields are consistent across committed consumers.
- `fit_max` and `poor_fit` propagate into rows; recomputation found 10 SA-Text and 5 Real-Text flags, with worst deviation `22.6435 px`. Flagged rows remain scored.
- `eval_looped.py` is unchanged by `1624b24`.

## New issues

None beyond the unresolved RG-01 and RG-05 cases above.

Still unverifiable without a GPU: actual CUDA region inference and BezierAlign outputs, full-run memory behavior, and whether the two agreement thresholds pass on a genuine full GPU run.

G2X-R3-VERDICT-T1B6: FINDINGS
eb938b3 (HEAD -> looped) OCR checks: agreement requires the same full image set on both sides; region comparisons require a checkpoint identity
 looped_eval/ocr_abcnet.py  |  8 ++++++++
 looped_eval/ocr_analyze.py |  4 ++++
 tests/test_eval_abcnet.py  | 28 +++++++++++++++++++++++++---
 3 files changed, 37 insertions(+), 3 deletions(-)
M	looped_eval/ocr_abcnet.py
M	looped_eval/ocr_analyze.py
M	tests/test_eval_abcnet.py
commit eb938b3addb5d26bbb873d92b887f1f37cdcfb65
Author:     paulcho98 <paul.hyunbin@gmail.com>
AuthorDate: Sat Dec 12 14:33:49 2026 +0900
Commit:     paulcho98 <paul.hyunbin@gmail.com>
CommitDate: Sat Dec 12 14:33:49 2026 +0900

    OCR checks: agreement requires the same full image set on both sides; region comparisons require a checkpoint identity
    
    agreement() refuses a spotting or region result that is limited or does
    not record its image set, and requires identical recorded sets (review
    RG-01, round 2). compare_regions() refuses a region result whose unit
    has no checkpoint identity, whatever overrides are given (RG-05,
    round 2).
    
    Not yet reviewed.

diff --git a/looped_eval/ocr_abcnet.py b/looped_eval/ocr_abcnet.py
index 3eb8b5c..9c9b711 100644
--- a/looped_eval/ocr_abcnet.py
+++ b/looped_eval/ocr_abcnet.py
@@ -117,6 +117,14 @@ def agreement(region_result, tair_result, mode='e2e_none'):
         raise ValueError('agreement is defined against an ABCNet v2 spotting run')
     if region_result.get('limit') or not region_result.get('reportable'):
         raise ValueError('agreement needs a full, reportable (GPU) region run, not a limited or CPU smoke run')
+    # both sides must cover the dataset's full image set, and the same one: a limited or older spotting
+    # result would otherwise let the check pass on a subset of instances
+    for side, res in (('region', region_result), ('spotting', tair_result)):
+        if not res.get('full_set') or res.get('expected_stems') is None:
+            raise ValueError(f'agreement needs the full image set on both sides; the {side} run is limited '
+                             f'or does not record its image set')
+    if sorted(region_result['expected_stems']) != sorted(tair_result['expected_stems']):
+        raise ValueError('region and spotting runs cover different image sets')
     for k in ('dataset', 'images_sha256'):
         if region_result[k] != tair_result[k]:
             raise ValueError(f'region and spotting runs differ in {k}')
diff --git a/looped_eval/ocr_analyze.py b/looped_eval/ocr_analyze.py
index 8c2f861..f916167 100644
--- a/looped_eval/ocr_analyze.py
+++ b/looped_eval/ocr_analyze.py
@@ -148,6 +148,10 @@ def compare_regions(res_a, res_b, n_boot=10000, seed=0, same_checkpoint=True, al
             raise ValueError('a region run is not reportable (CPU smoke run)')
         if not r.get('linked'):
             raise ValueError('a region run has no linked eval_looped unit; unlinked results are not comparable')
+        if not (r.get('unit') or {}).get('identity'):
+            # no override admits this: a region comparison never includes an unidentified checkpoint
+            raise ValueError('a region run has no checkpoint identity; unidentified region results are '
+                             'not comparable')
     checks = check_pairing(res_a, res_b, same_checkpoint, allow_unverified, allow_unlinked)
     checks['full_set'] = check_stem_sets(res_a, res_b)
     return {**_header(res_a, res_b, paths, checks), 'recogniser': res_a['recogniser'], 'dataset': res_a['dataset'],
diff --git a/tests/test_eval_abcnet.py b/tests/test_eval_abcnet.py
index 5f8d93b..35a6baf 100644
--- a/tests/test_eval_abcnet.py
+++ b/tests/test_eval_abcnet.py
@@ -236,13 +236,15 @@ def test_build_command(tmp_path):
 
 
 def _region(rows, **kw):
-    return {'dataset': 'satext_lv1', 'images_sha256': 'h', 'rows': rows, 'limit': None, 'reportable': True, **kw}
+    return {'dataset': 'satext_lv1', 'images_sha256': 'h', 'rows': rows, 'limit': None, 'reportable': True,
+            'expected_stems': ['s'], 'full_set': True, **kw}
 
 
-def _tair(preds, corrects):
+def _tair(preds, corrects, **kw):
     inst = [{'stem': 's', 'gt_idx': i, 'pred': p, 'correct': c, 'outcome': 'missed' if p is None else
              ('correct' if c else 'wrong_text')} for i, (p, c) in enumerate(zip(preds, corrects))]
-    return {'spotter': 'abcnet', 'dataset': 'satext_lv1', 'images_sha256': 'h', 'modes': {'e2e_none': {'instances': inst}}}
+    return {'spotter': 'abcnet', 'dataset': 'satext_lv1', 'images_sha256': 'h', 'expected_stems': ['s'],
+            'full_set': True, 'modes': {'e2e_none': {'instances': inst}}, **kw}
 
 
 ROWS = [{'stem': 's', 'gt_idx': i, 'pred': p, 'correct': c} for i, (p, c) in
@@ -271,6 +273,18 @@ def test_agreement_refuses_partial_inputs():
         OB.agreement(_region(ROWS, reportable=False), t)
     with pytest.raises(ValueError, match='5 matched spotting instances but 4'):
         OB.agreement(_region(ROWS[:4]), t)  # a matched instance without a region row
+    # both sides must record the SAME FULL image set (review RG-01, round 2): a limited or older spotting
+    # result must not let the check pass on a subset
+    one = _tair(['abc'], [True])
+    assert OB.agreement(_region(ROWS[:1]), one)['passed']                       # baseline: would pass
+    for bad in (dict(one, full_set=False), {k: v for k, v in one.items() if k != 'full_set'},
+                {k: v for k, v in one.items() if k != 'expected_stems'}, dict(one, expected_stems=None)):
+        with pytest.raises(ValueError, match='full image set on both sides'):
+            OB.agreement(_region(ROWS[:1]), bad)
+    with pytest.raises(ValueError, match='full image set on both sides'):
+        OB.agreement(_region(ROWS[:1], full_set=False), one)
+    with pytest.raises(ValueError, match='different image sets'):
+        OB.agreement(_region(ROWS[:1]), dict(one, expected_stems=['s', 't']))
 
 
 def test_failed_agreement_exits_nonzero(tmp_path, monkeypatch):
@@ -310,6 +324,14 @@ def test_unlinked_region_results(tmp_path, monkeypatch):
         OA.compare_regions(res, linked, allow_unlinked=True, allow_unverified=True)
     with pytest.raises(ValueError, match='not reportable'):
         OA.compare_regions(dict(linked, reportable=False), dict(linked, images_sha256='x'))
+    # a linked result whose unit carries no checkpoint identity never enters a region comparison,
+    # whatever overrides are given (review RG-05, round 2)
+    noid = dict(linked, unit=dict(linked['unit'], identity=None), images_sha256='y')
+    for kw in ({}, {'allow_unverified': True}, {'allow_unverified': True, 'allow_unlinked': True}):
+        with pytest.raises(ValueError, match='no checkpoint identity'):
+            OA.compare_regions(noid, dict(linked, images_sha256='x'), **kw)
+        with pytest.raises(ValueError, match='no checkpoint identity'):
+            OA.compare_regions(dict(linked, images_sha256='x'), noid, **kw)
 
 
 def test_regions_script_parses_under_env_python():

codex
The patch adds the two stated guards. I’m now checking producer invariants and downstream call paths, because a metadata-only guard can still be bypassed if the committed parsers allow inconsistent `full_set`, stem, or identity state.
exec
/bin/bash -lc "git status --short
git show eb938b3:looped_eval/ocr_abcnet.py | nl -ba | sed -n '1,260p'
git show eb938b3:looped_eval/ocr_analyze.py | nl -ba | sed -n '1,260p'
git show eb938b3:tests/test_eval_abcnet.py | nl -ba | sed -n '220,360p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
?? project/reviews/gate2_ocrregion_r3_out.md
?? project/reviews/gate2_ocrregion_r3_prompt.md
?? project/reviews/gate2_ocrregion_r4_out.md
?? project/reviews/gate2_ocrregion_r4_prompt.md
?? project/reviews/gate2_region_r1_out.md
?? project/reviews/gate2_region_r1_prompt.md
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
    14	Integration check for the first GPU session (agreement): on EVERY instance that ABCNet v2's spotting
    15	run matched to a ground-truth instance (IoU > 0.5), compare the region recogniser's string with the
    16	string the spotter recognised from its own proposal. Only a full, reportable (GPU) region run is
    17	accepted. Pre-registered failure criteria (either fails the integration; the command then exits
    18	non-zero after writing agreement.json):
    19	  (A) agreement < 0.80, where agreement means the two raw decoded strings are equal after case
    20	      folding only (str.casefold; no other normalisation: 'WORD!' and 'WORD' disagree);
    21	  (B) among instances the spotting protocol scored correct (its own transcription_match rule), the
    22	      region recogniser is correct by OUR scoring rule (ocr_common.word_correct) in < 0.90 of them.
    23	
    24	CPU mode (--device cpu) is a smoke test only and needs --cpu_smoke: the CPU BezierAlign forward lacks
    25	the aligned -0.5 offset of the CUDA kernel, so CPU crops are shifted by half a feature pixel. Its
    26	output is marked not reportable and is refused by collect(), agreement() and comparisons unless
    27	explicitly allowed for tests. The recorded CPU fixtures under tests/fixtures/abcnet_regions test
    28	decoding and plumbing only, not geometry; the first GPU agreement run is the geometry check.
    29	"""
    30	import argparse
    31	import json
    32	import os
    33	import subprocess
    34	import time
    35	
    36	from looped_eval.ocr_common import validate_instances
    37	from looped_eval.ocr_regions import score_row, summarize
    38	from looped_eval.ocr_tair import (CONDA, OLD_ROOT, SPOTTERS, TAIR_DATASETS, TAIR_ROOT, UNLINKED_BANNER,
    39	                                  all_stems, coco_files, expected_files, linked_unit)
    40	from looped_eval.text_regions import ANNOTATIONS, instances_for
    41	
    42	SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tair', 'abcnet_regions.py')
    43	AGREE_MIN, PROTOCOL_CORRECT_MIN = 0.80, 0.90
    44	REGION_POLYGON_TOL = 1e-6  # the recogniser echoes the annotation polygon it used
    45	
    46	
    47	def build_command(dataset, image_dir, out_dir, device='cuda', limit=None, cpu_smoke=False):
    48	    import hashlib
    49	    s, (prefix, _, coco) = SPOTTERS['abcnet'], TAIR_DATASETS[dataset]
    50	    name = f'{prefix}__lvosr_regions_{hashlib.sha1(os.path.realpath(image_dir).encode()).hexdigest()[:12]}'
    51	    cmd = [f'{CONDA}/abcnet_tair/bin/python', '-I', SCRIPT, '--repo', s['repo'],
    52	           '--config', os.path.join(s['repo'], s['config']), '--weights', os.path.join(s['repo'], s['weights']),
    53	           '--name', name, '--coco_json', coco, '--image_root', os.path.realpath(image_dir),
    54	           '--annotations', ANNOTATIONS[dataset], '--output_dir', os.path.join(out_dir, 'd2'),
    55	           '--out', os.path.join(out_dir, 'regions.jsonl'), '--device', device]
    56	    if limit:
    57	        cmd += ['--limit', str(limit)]
    58	    if device == 'cpu':
    59	        if not cpu_smoke:
    60	            raise SystemExit('--device cpu is a smoke test only: pass --cpu_smoke (output not reportable)')
    61	        cmd += ['--cpu_smoke']
    62	    if not os.path.isdir(OLD_ROOT):
    63	        cmd += ['--remap', f'{OLD_ROOT}={TAIR_ROOT}']
    64	    return cmd
    65	
    66	
    67	def requested_stems(dataset, limit=None):
    68	    """The images a run is asked to process: all of the dataset, or with --limit N the first N in the
    69	    protocol loader's (coco json) order, which is the order the child visits them."""
    70	    files = coco_files(dataset)
    71	    return sorted(os.path.splitext(n)[0] for n in (files[:limit] if limit else files))
    72	
    73	
    74	def collect(regions_jsonl, dataset, expected_stems=None, allow_smoke=False):
    75	    """Raw recogniser lines -> (scored rows, summary, run info), checked against our annotations.
    76	
    77	    expected_stems: the images the run was asked to process, recorded by the runner (requested_stems),
    78	    default every image of the dataset; never inferred from the output. The child's manifest of
    79	    processed images (<regions_jsonl>.images.json) must equal it, and every annotated instance of every
    80	    expected image must appear exactly once with the annotation's string and polygon. Zero rows is an
    81	    error. A non-reportable (CPU smoke) run is refused unless allow_smoke."""
    82	    with open(regions_jsonl + '.images.json') as f:
    83	        info = json.load(f)
    84	    if not info.get('reportable') and not allow_smoke:
    85	        raise ValueError(f'{regions_jsonl}: CPU smoke output (device {info.get("device")}) is not reportable')
    86	    with open(regions_jsonl, encoding='utf-8') as f:
    87	        raw = [json.loads(line) for line in f]
    88	    if not raw:
    89	        raise ValueError(f'{regions_jsonl}: no rows')
    90	    full = all_stems(dataset)
    91	    expected = sorted(full if expected_stems is None else expected_stems)
    92	    if not expected or not set(expected) <= set(full):
    93	        raise ValueError(f'{regions_jsonl}: expected stems empty or outside {dataset}')
    94	    processed = info['images']
    95	    if len(set(processed)) != len(processed) or sorted(processed) != expected:
    96	        raise ValueError(f'{regions_jsonl}: processed {len(processed)} images, expected exactly {len(expected)} '
    97	                         f'(missing {sorted(set(expected) - set(processed))[:3]}, '
    98	                         f'extra {sorted(set(processed) - set(expected))[:3]})')
    99	    # every annotated instance of every expected image, once each, with string and polygon
   100	    validate_instances(raw, dataset, expected, 'polygon', REGION_POLYGON_TOL)
   101	    ann = dict(zip(expected, instances_for(dataset, expected)))
   102	    rows = []
   103	    for r in raw:
   104	        row = score_row(r['stem'], r['gt_idx'], ann[r['stem']][r['gt_idx']], r['pred'], r['confidence'], dataset)
   105	        row.update(fit_rms=r['fit_rms'], fit_max=r['fit_max'], poor_fit=r['poor_fit'], vertical=r['vertical'],
   106	                   reversed=r['reversed'])
   107	        rows.append(row)
   108	    return rows, summarize(rows), {'device': info['device'], 'reportable': bool(info['reportable']),
   109	                                   'limit': info.get('limit'), 'n_processed_images': len(processed),
   110	                                   'expected_stems': expected, 'full_set': expected == full}
   111	
   112	
   113	def agreement(region_result, tair_result, mode='e2e_none'):
   114	    """Region recogniser vs the ABCNet v2 spotting run on the same images, on every instance the
   115	    spotter matched (see the module docstring for the pre-registered criteria)."""
   116	    if tair_result['spotter'] != 'abcnet':
   117	        raise ValueError('agreement is defined against an ABCNet v2 spotting run')
   118	    if region_result.get('limit') or not region_result.get('reportable'):
   119	        raise ValueError('agreement needs a full, reportable (GPU) region run, not a limited or CPU smoke run')
   120	    # both sides must cover the dataset's full image set, and the same one: a limited or older spotting
   121	    # result would otherwise let the check pass on a subset of instances
   122	    for side, res in (('region', region_result), ('spotting', tair_result)):
   123	        if not res.get('full_set') or res.get('expected_stems') is None:
   124	            raise ValueError(f'agreement needs the full image set on both sides; the {side} run is limited '
   125	                             f'or does not record its image set')
   126	    if sorted(region_result['expected_stems']) != sorted(tair_result['expected_stems']):
   127	        raise ValueError('region and spotting runs cover different image sets')
   128	    for k in ('dataset', 'images_sha256'):
   129	        if region_result[k] != tair_result[k]:
   130	            raise ValueError(f'region and spotting runs differ in {k}')
   131	    reg = {(r['stem'], r['gt_idx']): r for r in region_result['rows']}
   132	    matched = [i for i in tair_result['modes'][mode]['instances'] if i['outcome'] != 'missed']
   133	    pairs = [(i, reg[(i['stem'], i['gt_idx'])]) for i in matched if (i['stem'], i['gt_idx']) in reg]
   134	    if not matched or len(pairs) != len(matched):
   135	        raise ValueError(f'{len(matched)} matched spotting instances but {len(pairs)} have a region row')
   136	    same = [(i['pred'] or '').casefold() == (r['pred'] or '').casefold() for i, r in pairs]
   137	    prot_ok = [r for i, r in pairs if i['correct'] and r['correct'] is not None]
   138	    a = sum(same) / len(same)
   139	    b = (sum(1 for r in prot_ok if r['correct']) / len(prot_ok)) if prot_ok else None
   140	    return {'n_spotting_matched': len(matched), 'n_compared': len(pairs), 'agreement': a,
   141	            'n_protocol_correct': len(prot_ok), 'region_correct_given_protocol_correct': b,
   142	            'definitions': {'agreement': 'raw decoded strings equal after str.casefold() only',
   143	                            'protocol_correct': "the spotting protocol's own match (transcription_match)",
   144	                            'region_correct': 'ocr_common.word_correct (our normalisation)'},
   145	            'criteria': {'agreement_min': AGREE_MIN, 'region_correct_given_protocol_correct_min': PROTOCOL_CORRECT_MIN},
   146	            'passed': a >= AGREE_MIN and (b is None or b >= PROTOCOL_CORRECT_MIN)}
   147	
   148	
   149	def run(dataset, image_dir, out_dir, gpu, device='cuda', limit=None, allow_unlinked=False, cpu_smoke=False):
   150	    if device == 'cpu' and not cpu_smoke:
   151	        raise SystemExit('--device cpu is a smoke test only: pass --cpu_smoke (output not reportable)')
   152	    unit, fp = linked_unit(image_dir, dataset, allow_unlinked)
   153	    names = expected_files(dataset)
   154	    if os.path.exists(os.path.join(out_dir, 'result.json')):
   155	        raise SystemExit(f'{out_dir}/result.json exists; use a new --out')
   156	    work = os.path.join(out_dir, 'work')
   157	    os.makedirs(work, exist_ok=False)
   158	    cmd = build_command(dataset, image_dir, out_dir, device, limit, cpu_smoke)
   159	    env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if device == 'cpu' else str(gpu))
   160	    t0 = time.time()
   161	    with open(os.path.join(out_dir, 'run.log'), 'w') as log:
   162	        rc = subprocess.call(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
   163	    if rc != 0:
   164	        raise SystemExit(f'ABCNet v2 region recognition on {dataset} failed (rc={rc}); see {out_dir}/run.log')
   165	    rows, summary, info = collect(os.path.join(out_dir, 'regions.jsonl'), dataset,
   166	                                  expected_stems=requested_stems(dataset, limit), allow_smoke=cpu_smoke)
   167	    res = {'recogniser': 'abcnet_v2_gt_regions', 'dataset': dataset, 'limit': limit, 'summary': summary,
   168	           'device': info['device'], 'reportable': info['reportable'], 'n_processed_images': info['n_processed_images'],
   169	           'expected_stems': info['expected_stems'], 'full_set': info['full_set'],
   170	           'rows': rows, 'unit': unit, 'linked': unit is not None, 'n_images': len(names),
   171	           'images': os.path.realpath(image_dir), 'images_sha256': fp, 'command': cmd,
   172	           'wall_seconds': time.time() - t0}
   173	    tmp = os.path.join(out_dir, 'result.json.tmp')
   174	    with open(tmp, 'w') as f:
   175	        json.dump(res, f, indent=1, allow_nan=False, ensure_ascii=False)
   176	    os.replace(tmp, os.path.join(out_dir, 'result.json'))
   177	    return res
   178	
   179	
   180	def main(argv=None):
   181	    p = argparse.ArgumentParser(description='ABCNet v2 recognition inside ground-truth regions')
   182	    p.add_argument('--images', required=True)
   183	    p.add_argument('--dataset', required=True, choices=sorted(TAIR_DATASETS))
   184	    p.add_argument('--out', required=True)
   185	    p.add_argument('--gpu', required=True)
   186	    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
   187	    p.add_argument('--cpu_smoke', action='store_true', help='required for --device cpu; output not reportable')
   188	    p.add_argument('--limit', type=int, default=None)
   189	    p.add_argument('--agreement_with', default=None, help='result.json of an ABCNet v2 spotting run on the same images')
   190	    p.add_argument('--allow_unlinked_images', action='store_true',
   191	                   help='score an image directory that is not an eval_looped export (result marked unlinked)')
   192	    a = p.parse_args(argv)
   193	    if a.agreement_with and (a.limit or a.device == 'cpu'):
   194	        p.error('--agreement_with needs a full GPU run (no --limit, no --device cpu)')
   195	    res = run(a.dataset, a.images, a.out, a.gpu, a.device, a.limit, a.allow_unlinked_images, a.cpu_smoke)
   196	    if not res['linked']:
   197	        print(UNLINKED_BANNER)
   198	    if not res['reportable']:
   199	        print('CPU SMOKE RUN: not reportable (BezierAlign CPU geometry differs from the GPU protocol)')
   200	    print(json.dumps(res['summary'], indent=1))
   201	    if a.agreement_with:
   202	        with open(a.agreement_with) as f:
   203	            ag = agreement(res, json.load(f))
   204	        print(json.dumps(ag, indent=1))
   205	        with open(os.path.join(a.out, 'agreement.json'), 'w') as f:
   206	            json.dump(ag, f, indent=1)
   207	        if not ag['passed']:
   208	            raise SystemExit(f'AGREEMENT CHECK FAILED (see {a.out}/agreement.json): integration not validated')
   209	
   210	
   211	if __name__ == '__main__':
   212	    main()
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
    24	from looped_eval.text_regions import instances_for
    25	
    26	STRATA = ('height_bin', 'length_bin', 'kind', 'level')
    27	
    28	
    29	def with_strata(rows, dataset):
    30	    """Adds strata fields from the annotations to TAIR instance rows; checks the GT strings agree."""
    31	    stems = sorted({r['stem'] for r in rows})
    32	    ann = dict(zip(stems, instances_for(dataset, stems)))
    33	    out = []
    34	    for r in rows:
    35	        t = ann[r['stem']][r['gt_idx']]
    36	        if t['text'] != r['gt_text']:
    37	            raise ValueError(f'{r["stem"]}#{r["gt_idx"]}: protocol GT {r["gt_text"]!r} != annotation {t["text"]!r}')
    38	        out.append({**r, **strata(t, dataset)})
    39	    return out
    40	
    41	
    42	def tables(rows_a, rows_b):
    43	    return {'all': transition_table(rows_a, rows_b)['all'],
    44	            **{by: transition_table(rows_a, rows_b, by) for by in STRATA}}
    45	
    46	
    47	PAIR_KEYS = ('dataset', 'seed', 'n_steps', 'color_fix')
    48	
    49	
    50	def provenance(res, path=None):
    51	    u = res.get('unit') or {}
    52	    return {'path': path, 'linked': bool(res.get('unit')), 'tag': u.get('tag'), 'identity': u.get('identity'),
    53	            'seed': u.get('seed'), 'n_steps': u.get('n_steps'), 'n_loops': u.get('n_loops'),
    54	            'color_fix': u.get('color_fix'), 'images_sha256': res.get('images_sha256'),
    55	            'scorer': res.get('spotter') or res.get('recogniser')}
    56	
    57	
    58	def check_pairing(res_a, res_b, same_checkpoint=True, allow_unverified_identity=False, allow_unlinked=False):
    59	    """Every available pairing field is checked first, in every case; overrides only relax what is
    60	    missing. Units must agree on dataset, seed, steps and colour fix; known checkpoint identities must
    61	    agree for a same-checkpoint comparison (even with the identity override), whose pass counts must
    62	    differ; a run compared with itself is an error. A run without an eval_looped unit needs
    63	    allow_unlinked; a unit without a checkpoint identity needs allow_unverified_identity.
    64	    Returns {'pairing_verified', 'identity_verified'}."""
    65	    if res_a is res_b:
    66	        raise ValueError('comparing a run with itself')
    67	    ua, ub = res_a.get('unit'), res_b.get('unit')
    68	    if res_a.get('images_sha256') and res_a.get('images_sha256') == res_b.get('images_sha256') and ua == ub:
    69	        raise ValueError('comparing a run with itself (same images and unit)')
    70	    if ua is None or ub is None:
    71	        if not allow_unlinked:
    72	            raise ValueError('a run has no eval_looped unit (no pairing metadata); pass allow_unlinked to compare it')
    73	        return {'pairing_verified': False, 'identity_verified': False}
    74	    for k in PAIR_KEYS:
    75	        if ua[k] != ub[k]:
    76	            raise ValueError(f'runs come from units with different {k}: {ua[k]} vs {ub[k]}')
    77	    ia, ib = ua.get('identity'), ub.get('identity')
    78	    if same_checkpoint:
    79	        if ia and ib and ia != ib:
    80	            raise ValueError('runs come from different checkpoints')
    81	        if ua.get('n_loops') == ub.get('n_loops'):
    82	            raise ValueError(f'same-checkpoint comparison needs distinct pass counts (both {ua["n_loops"]})')
    83	    verified = bool(ia and ib)
    84	    if not verified and not allow_unverified_identity:
    85	        raise ValueError('a run has no checkpoint identity; pass allow_unverified_identity to compare anyway')
    86	    return {'pairing_verified': True, 'identity_verified': verified}
    87	
    88	
    89	def _header(res_a, res_b, paths, checks):
    90	    return {'direction': 'A -> B (differences are B minus A)', 'a': provenance(res_a, paths[0]),
    91	            'b': provenance(res_b, paths[1]), **checks}
    92	
    93	
    94	def check_stem_sets(res_a, res_b):
    95	    """Both runs must have been asked for the same recorded image set; returns whether it is the full set."""
    96	    if res_a.get('expected_stems') is None or res_b.get('expected_stems') is None:
    97	        raise ValueError('a run has no recorded expected image set')
    98	    if res_a['expected_stems'] != res_b['expected_stems']:
    99	        raise ValueError('runs were asked for different image sets')
   100	    return bool(res_a.get('full_set') and res_b.get('full_set'))
   101	
   102	
   103	def compare_tair(res_a, res_b, mode='e2e_none', n_boot=10000, seed=0, same_checkpoint=True,
   104	                 allow_unverified=False, allow_unlinked=False, paths=(None, None)):
   105	    for k in ('spotter', 'dataset'):
   106	        if res_a[k] != res_b[k]:
   107	            raise ValueError(f'runs differ in {k}: {res_a[k]} vs {res_b[k]}')
   108	    for r in (res_a, res_b):
   109	        if mode not in r['modes'] or (mode == 'e2e_full' and r.get('lexicon_invalid')):
   110	            raise ValueError(f'{mode} is not available in a run (lexicon invalid or not scored)')
   111	    checks = check_pairing(res_a, res_b, same_checkpoint, allow_unverified, allow_unlinked)
   112	    checks['full_set'] = check_stem_sets(res_a, res_b)
   113	    ma, mb = res_a['modes'][mode], res_b['modes'][mode]
   114	    pa = {r['stem']: r for r in ma['per_image']}
   115	    pb = {r['stem']: r for r in mb['per_image']}
   116	    images = set(res_a['expected_stems'])  # the recorded image set (the whole dataset for real runs)
   117	    keep = sorted(s for s in pa if s in pb and s in images)
   118	    if len(keep) != len(images):
   119	        raise ValueError(f'per-image counts cover {len(keep)} of {len(images)} images')
   120	    ca = [[pa[s]['e2e_correct'], pa[s]['det_care'], pa[s]['gt_care']] for s in keep]
   121	    cb = [[pb[s]['e2e_correct'], pb[s]['det_care'], pb[s]['gt_care']] for s in keep]
   122	    ds = res_a['dataset']
   123	    ra, rb = with_strata(ma['instances'], ds), with_strata(mb['instances'], ds)
   124	    return {**_header(res_a, res_b, paths, checks), 'spotter': res_a['spotter'], 'dataset': ds, 'mode': mode,
   125	            'e2e_hmean_diff': cluster_bootstrap_prf_diff(ca, cb, [source_of(s, ds) for s in keep], n_boot, seed),
   126	            'transitions': tables(ra, rb)}
   127	
   128	
   129	def compare_region_rows(rows_a, rows_b, dataset, n_boot=10000, seed=0):
   130	    ia = {(r['stem'], r['gt_idx']): r for r in rows_a if r['correct'] is not None}
   131	    ib = {(r['stem'], r['gt_idx']): r for r in rows_b if r['correct'] is not None}
   132	    if set(ia) != set(ib):
   133	        raise ValueError('scored instance sets differ')
   134	    keys = sorted(ia)
   135	    d = np.array([float(ib[k]['correct']) - float(ia[k]['correct']) for k in keys])
   136	    return {'accuracy_diff': cluster_bootstrap(d, [source_of(k[0], dataset) for k in keys], n_boot, seed),
   137	            'transitions': tables([ia[k] for k in keys], [ib[k] for k in keys])}
   138	
   139	
   140	def compare_regions(res_a, res_b, n_boot=10000, seed=0, same_checkpoint=True, allow_unverified=False,
   141	                    allow_unlinked=False, paths=(None, None)):
   142	    """Two region-recognition results (looped_eval.ocr_abcnet result.json)."""
   143	    for k in ('recogniser', 'dataset'):
   144	        if res_a[k] != res_b[k]:
   145	            raise ValueError(f'runs differ in {k}: {res_a[k]} vs {res_b[k]}')
   146	    for r in (res_a, res_b):
   147	        if not r.get('reportable'):
   148	            raise ValueError('a region run is not reportable (CPU smoke run)')
   149	        if not r.get('linked'):
   150	            raise ValueError('a region run has no linked eval_looped unit; unlinked results are not comparable')
   151	        if not (r.get('unit') or {}).get('identity'):
   152	            # no override admits this: a region comparison never includes an unidentified checkpoint
   153	            raise ValueError('a region run has no checkpoint identity; unidentified region results are '
   154	                             'not comparable')
   155	    checks = check_pairing(res_a, res_b, same_checkpoint, allow_unverified, allow_unlinked)
   156	    checks['full_set'] = check_stem_sets(res_a, res_b)
   157	    return {**_header(res_a, res_b, paths, checks), 'recogniser': res_a['recogniser'], 'dataset': res_a['dataset'],
   158	            **compare_region_rows(res_a['rows'], res_b['rows'], res_a['dataset'], n_boot, seed)}
   159	
   160	
   161	def main(argv=None):
   162	    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
   163	    p.add_argument('--a', required=True, help='result.json of run A (e.g. 1 pass)')
   164	    p.add_argument('--b', required=True, help='result.json of run B')
   165	    p.add_argument('--mode', default='e2e_none', choices=['e2e_none', 'e2e_full'])
   166	    p.add_argument('--n_boot', type=int, default=10000)
   167	    p.add_argument('--out', default=None)
   168	    p.add_argument('--control', action='store_true', help='B is a different (control) checkpoint')
   169	    p.add_argument('--allow_unverified_identity', action='store_true')
   170	    p.add_argument('--allow_unlinked', action='store_true', help='runs without eval_looped units (marked)')
   171	    a = p.parse_args(argv)
   172	    if os.path.realpath(a.a) == os.path.realpath(a.b):
   173	        raise SystemExit('comparing a result with itself')
   174	    with open(a.a) as f:
   175	        ra = json.load(f)
   176	    with open(a.b) as f:
   177	        rb = json.load(f)
   178	    kw = dict(same_checkpoint=not a.control, allow_unverified=a.allow_unverified_identity,
   179	              allow_unlinked=a.allow_unlinked, paths=(os.path.realpath(a.a), os.path.realpath(a.b)))
   180	    if 'spotter' in ra:
   181	        res = compare_tair(ra, rb, a.mode, a.n_boot, **kw)
   182	        head = res['e2e_hmean_diff']
   183	    else:
   184	        res = compare_regions(ra, rb, a.n_boot, **kw)
   185	        head = res['accuracy_diff']
   186	    if not res['pairing_verified']:
   187	        print('UNLINKED RUN(S): pairing and checkpoint identity not verified')
   188	    elif not res['identity_verified']:
   189	        print('CHECKPOINT IDENTITY NOT VERIFIED')
   190	    print(json.dumps({k: res[k] for k in ('direction', 'a', 'b')}, indent=1))
   191	    print(json.dumps(head, indent=1))
   192	    print(json.dumps(res['transitions']['all'], indent=1))
   193	    if a.out:
   194	        with open(a.out, 'w') as f:
   195	            json.dump(res, f, indent=1, allow_nan=False)
   196	    return res
   197	
   198	
   199	if __name__ == '__main__':
   200	    main()
   220	    _, info_ok = B.polygon_to_bezier(_poly(lambda u: (100 + 200 * u, 50.0), lambda u: (100 + 200 * u, 80.0)))
   221	    assert not info_ok['poor_fit'] and info_ok['fit_max'] < 1e-6
   222	    n = sum(B.polygon_to_bezier(t['polygon'])[1]['poor_fit'] for inst in T.load_annotations('satext_lv1').values()
   223	            for t in inst)
   224	    assert n == 10
   225	
   226	
   227	def test_build_command(tmp_path):
   228	    with pytest.raises(SystemExit, match='cpu_smoke'):
   229	        OB.build_command('realtext', str(tmp_path), str(tmp_path / 'o'), device='cpu', limit=2)
   230	    cmd = OB.build_command('realtext', str(tmp_path), str(tmp_path / 'o'), device='cpu', limit=2, cpu_smoke=True)
   231	    assert cmd[1] == '-I' and cmd[2] == OB.SCRIPT and cmd[cmd.index('--device') + 1] == 'cpu' and '--cpu_smoke' in cmd
   232	    assert cmd[cmd.index('--annotations') + 1] == T.ANNOTATIONS['realtext']
   233	    assert cmd[cmd.index('--name') + 1].startswith('real_benchmark__lvosr_regions_')
   234	    assert ('--remap' in cmd) == (not os.path.isdir(O.OLD_ROOT))
   235	    assert '--cpu_smoke' not in OB.build_command('realtext', str(tmp_path), str(tmp_path / 'o'))
   236	
   237	
   238	def _region(rows, **kw):
   239	    return {'dataset': 'satext_lv1', 'images_sha256': 'h', 'rows': rows, 'limit': None, 'reportable': True,
   240	            'expected_stems': ['s'], 'full_set': True, **kw}
   241	
   242	
   243	def _tair(preds, corrects, **kw):
   244	    inst = [{'stem': 's', 'gt_idx': i, 'pred': p, 'correct': c, 'outcome': 'missed' if p is None else
   245	             ('correct' if c else 'wrong_text')} for i, (p, c) in enumerate(zip(preds, corrects))]
   246	    return {'spotter': 'abcnet', 'dataset': 'satext_lv1', 'images_sha256': 'h', 'expected_stems': ['s'],
   247	            'full_set': True, 'modes': {'e2e_none': {'instances': inst}}, **kw}
   248	
   249	
   250	ROWS = [{'stem': 's', 'gt_idx': i, 'pred': p, 'correct': c} for i, (p, c) in
   251	        enumerate([('ABC', True), ('XY', False), ('Q', True), ('W', True), ('Z', True)])]
   252	
   253	
   254	def test_agreement_criteria():
   255	    ok = OB.agreement(_region(ROWS), _tair(['abc', 'XY', 'Q', 'W', None], [True, False, True, True, False]))
   256	    assert ok['n_spotting_matched'] == ok['n_compared'] == 4 and ok['agreement'] == 1.0 and ok['passed']
   257	    assert 'casefold' in ok['definitions']['agreement']
   258	    bad = OB.agreement(_region(ROWS), _tair(['abc', 'XX', 'P', 'V', 'Z'], [True, False, True, True, True]))
   259	    assert bad['agreement'] == pytest.approx(2 / 5) and not bad['passed']
   260	    # case folding only: punctuation is not normalised away
   261	    rows = [dict(ROWS[0], pred='WORD!')]
   262	    assert OB.agreement(_region(rows), _tair(['word'], [False]))['agreement'] == 0.0
   263	    assert OB.agreement(_region(rows), _tair(['word!'], [False]))['agreement'] == 1.0
   264	    with pytest.raises(ValueError, match='images_sha256'):
   265	        OB.agreement(_region(ROWS, images_sha256='other'), _tair(['a'] * 5, [True] * 5))
   266	
   267	
   268	def test_agreement_refuses_partial_inputs():
   269	    t = _tair(['abc', 'XY', 'Q', 'W', 'Z'], [True, False, True, True, True])
   270	    with pytest.raises(ValueError, match='full, reportable'):
   271	        OB.agreement(_region(ROWS, limit=50), t)
   272	    with pytest.raises(ValueError, match='full, reportable'):
   273	        OB.agreement(_region(ROWS, reportable=False), t)
   274	    with pytest.raises(ValueError, match='5 matched spotting instances but 4'):
   275	        OB.agreement(_region(ROWS[:4]), t)  # a matched instance without a region row
   276	    # both sides must record the SAME FULL image set (review RG-01, round 2): a limited or older spotting
   277	    # result must not let the check pass on a subset
   278	    one = _tair(['abc'], [True])
   279	    assert OB.agreement(_region(ROWS[:1]), one)['passed']                       # baseline: would pass
   280	    for bad in (dict(one, full_set=False), {k: v for k, v in one.items() if k != 'full_set'},
   281	                {k: v for k, v in one.items() if k != 'expected_stems'}, dict(one, expected_stems=None)):
   282	        with pytest.raises(ValueError, match='full image set on both sides'):
   283	            OB.agreement(_region(ROWS[:1]), bad)
   284	    with pytest.raises(ValueError, match='full image set on both sides'):
   285	        OB.agreement(_region(ROWS[:1], full_set=False), one)
   286	    with pytest.raises(ValueError, match='different image sets'):
   287	        OB.agreement(_region(ROWS[:1]), dict(one, expected_stems=['s', 't']))
   288	
   289	
   290	def test_failed_agreement_exits_nonzero(tmp_path, monkeypatch):
   291	    region = dict(_region(ROWS), summary={}, linked=True)
   292	    monkeypatch.setattr(OB, 'run', lambda *a, **k: region)
   293	    (tmp_path / 'tair.json').write_text(json.dumps(_tair(['abc', 'XX', 'P', 'V', 'Z'], [True] * 5)))
   294	    (tmp_path / 'o').mkdir()
   295	    with pytest.raises(SystemExit, match='AGREEMENT CHECK FAILED'):
   296	        OB.main(['--images', 'x', '--dataset', 'satext_lv1', '--out', str(tmp_path / 'o'), '--gpu', '0',
   297	                 '--agreement_with', str(tmp_path / 'tair.json')])
   298	    assert json.loads((tmp_path / 'o' / 'agreement.json').read_text())['passed'] is False
   299	    with pytest.raises(SystemExit):  # limited or CPU runs cannot be combined with the agreement check
   300	        OB.main(['--images', 'x', '--dataset', 'satext_lv1', '--out', str(tmp_path / 'o'), '--gpu', '0',
   301	                 '--limit', '5', '--agreement_with', str(tmp_path / 'tair.json')])
   302	
   303	
   304	def test_unlinked_region_results(tmp_path, monkeypatch):
   305	    import shutil
   306	    sys.path.insert(0, os.path.join(ROOT, 'tests'))
   307	    import test_eval_ocr as TO
   308	    E, TC, argv, out, ex = TO._exported_unit(tmp_path, monkeypatch)
   309	    shutil.copytree(ex, tmp_path / 'ext')
   310	    with pytest.raises(SystemExit, match='no eval_looped unit'):
   311	        OB.run('toy', str(tmp_path / 'ext'), str(tmp_path / 'o1'), 0)
   312	    monkeypatch.setattr(OB.subprocess, 'call', lambda *a, **k: 0)
   313	    monkeypatch.setitem(T.ANNOTATIONS, 'toy', 'not-read-collect-is-faked')
   314	    monkeypatch.setattr(OB, 'collect', lambda *a, **k: ([], {}, {'device': 'cuda', 'reportable': True,
   315	                                                                 'limit': None, 'n_processed_images': 3,
   316	                                                                 'expected_stems': ['a', 'b', 'c'],
   317	                                                                 'full_set': True}))
   318	    res = OB.run('toy', str(tmp_path / 'ext'), str(tmp_path / 'o2'), 0, allow_unlinked=True)
   319	    assert res['linked'] is False and res['unit'] is None
   320	    linked = OB.run('toy', str(ex), str(tmp_path / 'o3'), 0)
   321	    assert linked['linked'] is True and linked['unit']['identity']
   322	    from looped_eval import ocr_analyze as OA
   323	    with pytest.raises(ValueError, match='not comparable'):
   324	        OA.compare_regions(res, linked, allow_unlinked=True, allow_unverified=True)
   325	    with pytest.raises(ValueError, match='not reportable'):
   326	        OA.compare_regions(dict(linked, reportable=False), dict(linked, images_sha256='x'))
   327	    # a linked result whose unit carries no checkpoint identity never enters a region comparison,
   328	    # whatever overrides are given (review RG-05, round 2)
   329	    noid = dict(linked, unit=dict(linked['unit'], identity=None), images_sha256='y')
   330	    for kw in ({}, {'allow_unverified': True}, {'allow_unverified': True, 'allow_unlinked': True}):
   331	        with pytest.raises(ValueError, match='no checkpoint identity'):
   332	            OA.compare_regions(noid, dict(linked, images_sha256='x'), **kw)
   333	        with pytest.raises(ValueError, match='no checkpoint identity'):
   334	            OA.compare_regions(dict(linked, images_sha256='x'), noid, **kw)
   335	
   336	
   337	def test_regions_script_parses_under_env_python():
   338	    py = f'{O.CONDA}/abcnet_tair/bin/python'
   339	    if not os.path.isfile(py):
   340	        pytest.skip('abcnet_tair not present')
   341	    for f in (OB.SCRIPT, os.path.join(os.path.dirname(OB.SCRIPT), 'bezier.py')):
   342	        r = subprocess.run([py, '-I', '-c', 'import ast,sys; ast.parse(open(sys.argv[1]).read())', f],
   343	                           capture_output=True, text=True)
   344	        assert r.returncode == 0, r.stderr

exec
/bin/bash -lc "git show eb938b3:looped_eval/ocr_tair.py | nl -ba | sed -n '1,310p'
git show eb938b3:looped_eval/ocr_common.py | nl -ba | sed -n '1,220p'
git show eb938b3:tests/test_eval_ocr.py | nl -ba | sed -n '1,420p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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
    55	    return sorted(coco_files(dataset))
    56	
    57	
    58	def coco_files(dataset):
    59	    """Image file names in coco json order (the order the protocol's test loader visits them)."""
    60	    with open(TAIR_DATASETS[dataset][2]) as f:
    61	        return [im['file_name'] for im in json.load(f)['images']]
    62	
    63	
    64	def all_stems(dataset):
    65	    return sorted(os.path.splitext(n)[0] for n in coco_files(dataset))
    66	
    67	
    68	# ----------------------------------------------------------------------------- parsing
    69	
    70	_TASK = re.compile(r'copypaste: Task: (\S+)')
    71	_VALS = re.compile(r'copypaste: ([0-9.]+),([0-9.]+),([0-9.]+)\s*$')
    72	
    73	
    74	def parse_copypaste(log_text):
    75	    """{task: {'precision','recall','hmean'}} from detectron2's copypaste blocks (last occurrence wins)."""
    76	    out, task = {}, None
    77	    for line in log_text.splitlines():
    78	        m = _TASK.search(line)
    79	        if m:
    80	            task = m.group(1)
    81	            continue
    82	        m = _VALS.search(line)
    83	        if m and task:
    84	            out[task] = dict(zip(('precision', 'recall', 'hmean'), map(float, m.groups())))
    85	            task = None
    86	    return out
    87	
    88	
    89	def protocol_numbers(tasks, spotter, lexicon):
    90	    """Map the evaluator's task names to det / e2e_none / e2e_full."""
    91	    res = {'det': tasks.get('DETECTION_ONLY_RESULTS')}
    92	    if spotter == 'testr':  # one E2E task per run; lexicon chosen by TEST.USE_LEXICON
    93	        res['e2e_full' if lexicon else 'e2e_none'] = tasks.get('E2E_RESULTS')
    94	    else:  # ABCNet v2 scores both in one run
    95	        res['e2e_none'] = tasks.get('None-E2E_RESULTS')
    96	        res['e2e_full'] = tasks.get('Generic-E2E_RESULTS')
    97	    return {k: v for k, v in res.items() if v is not None}
    98	
    99	
   100	def read_summary_csv(path):
   101	    with open(path, newline='', encoding='utf-8') as f:
   102	        rows = list(csv.DictReader(f))
   103	    assert rows and 'num_gt_care' in rows[0], f'{path}: no header or wrong format'
   104	    return [{'stem': r['sample'], 'gt_care': int(r['num_gt_care']), 'det_care': int(r['num_det_care']),
   105	             'e2e_correct': int(float(r['detCorrect'])), 'det_correct': int(float(r['detOnlyCorrect']))} for r in rows]
   106	
   107	
   108	def read_instances(details_dir):
   109	    """Per ground-truth instance outcomes from the per-sample details JSONs. `ned_similarity` is the
   110	    protocol's 1 - edit / max(len) for matched instances (a similarity, not an error rate)."""
   111	    out = []
   112	    for path in sorted(glob.glob(os.path.join(details_dir, '*.json'))):
   113	        with open(path, encoding='utf-8') as f:
   114	            d = json.load(f)
   115	        stem = os.path.splitext(os.path.basename(d['sample_id']))[0]
   116	        for m in d['matches']:
   117	            out.append({'stem': stem, 'gt_idx': m['gt_idx'], 'gt_text': m['gt_text'], 'gt_points': m['gt_points'],
   118	                        'outcome': 'correct' if m['text_exact'] else 'wrong_text', 'correct': bool(m['text_exact']),
   119	                        'pred': m['det_text'], 'ned_similarity': m['ned'], 'iou': m['iou']})
   120	        for u in d['unmatched_gt']:
   121	            out.append({'stem': stem, 'gt_idx': u['gt_idx'], 'gt_text': u['gt_text'], 'gt_points': u['gt_points'],
   122	                        'outcome': 'missed', 'correct': False, 'pred': None, 'ned_similarity': None, 'iou': None})
   123	    return sorted(out, key=lambda r: (r['stem'], r['gt_idx']))
   124	
   125	
   126	def restricted(per_image, stems):
   127	    keep = [r for r in per_image if r['stem'] in stems]
   128	    tot = {k: sum(r[k] for r in keep) for k in ('gt_care', 'det_care', 'e2e_correct', 'det_correct')}
   129	    p, r, f = prf(tot['e2e_correct'], tot['det_care'], tot['gt_care'])
   130	    dp, dr, df = prf(tot['det_correct'], tot['det_care'], tot['gt_care'])
   131	    return {'n_images': len(keep), **tot, 'e2e': {'precision': p, 'recall': r, 'hmean': f},
   132	            'det': {'precision': dp, 'recall': dr, 'hmean': df}}
   133	
   134	
   135	def collect(out_dir, spotter, dataset, lexicon, expected_stems=None):
   136	    """Parse a finished run directory into the result record.
   137	
   138	    expected_stems: the images the run was asked to score; default (and always for real runs) every
   139	    image of the dataset, taken from the coco json, not from the output. Every expected image must
   140	    appear in summary.csv and every annotated instance of every expected image exactly once in the
   141	    details. A subset is only for tests on recorded fixtures and is recorded as such (full_set false)."""
   142	    with open(os.path.join(out_dir, 'run.log'), encoding='utf-8', errors='replace') as f:
   143	        log = f.read()
   144	    full = all_stems(dataset)
   145	    stems = set(full if expected_stems is None else expected_stems)
   146	    if not stems <= set(full):
   147	        raise ValueError('expected stems outside the dataset')
   148	    # ABCNet v2 writes details per lexicon mode into sub-directories; TESTR directly.
   149	    sub = {'testr': {'e2e_full' if lexicon else 'e2e_none': ''},
   150	           'abcnet': {'e2e_none': 'non_lexicon', 'e2e_full': 'lexicon'}}[spotter]
   151	    lexicon_missing = ('lexicon/pair file not found' in log) or ('lexicon file at' in log and 'was empty' in log)
   152	    if lexicon_missing:
   153	        print(f'LEXICON INVALID in {out_dir}: missing or empty lexicon file; e2e_full omitted', flush=True)
   154	        sub.pop('e2e_full', None)
   155	    modes = {}
   156	    for mode, d in sub.items():
   157	        ddir = os.path.join(out_dir, 'details', d)
   158	        per_image = read_summary_csv(os.path.join(ddir, 'summary.csv'))
   159	        absent = sorted(stems - {r['stem'] for r in per_image})
   160	        if absent:
   161	            raise ValueError(f'{ddir}/summary.csv lacks {len(absent)} expected images (e.g. {absent[:3]})')
   162	        instances = [r for r in read_instances(ddir) if r['stem'] in stems]
   163	        # every annotated instance of every EXPECTED image, exactly once, with matching string and polygon
   164	        validate_instances(instances, dataset, stems, 'gt_points', GT_POINT_TOL)
   165	        modes[mode] = {'restricted': restricted(per_image, stems), 'per_image': per_image, 'instances': instances}
   166	    m = re.search(r'Total inference time: ([0-9:.]+) \(([0-9.]+) s / (?:img|iter)', log)
   167	    protocol = protocol_numbers(parse_copypaste(log), spotter, lexicon)
   168	    if lexicon_missing:
   169	        protocol.pop('e2e_full', None)
   170	    return {'spotter': spotter, 'dataset': dataset, 'lexicon_run': lexicon, 'protocol': protocol,
   171	            'expected_stems': sorted(stems), 'full_set': stems == set(full),
   172	            'lexicon_invalid': bool(lexicon_missing), 'sec_per_image': float(m.group(2)) if m else None,
   173	            'modes': modes}
   174	
   175	
   176	# ----------------------------------------------------------------------------- running
   177	
   178	def image_dir_fingerprint(image_dir, names):
   179	    h = hashlib.sha256()
   180	    for n in names:
   181	        h.update(n.encode())
   182	        with open(os.path.join(image_dir, n), 'rb') as f:
   183	            h.update(hashlib.sha256(f.read()).digest())
   184	    return h.hexdigest()
   185	
   186	
   187	def build_command(spotter, dataset, image_dir, out_dir, lexicon=False):
   188	    s, (prefix, family, coco) = SPOTTERS[spotter], TAIR_DATASETS[dataset]
   189	    name = f'{prefix}__lvosr_{hashlib.sha1(os.path.realpath(image_dir).encode()).hexdigest()[:12]}'
   190	    cmd = [s['python'], '-I', LAUNCH, '--repo', s['repo'], '--config', os.path.join(s['repo'], s['config']),
   191	           '--weights', os.path.join(s['repo'], s['weights']), '--name', name, '--coco_json', coco,
   192	           '--image_root', os.path.realpath(image_dir), '--output_dir', os.path.join(out_dir, 'd2')]
   193	    if spotter == 'testr':
   194	        cmd += ['--use_lexicon', 'True' if lexicon else 'False']
   195	    elif lexicon:
   196	        raise ValueError('ABCNet v2 scores with and without lexicon in one run; do not pass --lexicon')
   197	    if not os.path.isdir(OLD_ROOT):
   198	        cmd += ['--remap', f'{OLD_ROOT}={TAIR_ROOT}']
   199	    return cmd, name
   200	
   201	
   202	def unit_of(image_dir):
   203	    """The eval_looped unit an export directory belongs to (<unit>_export next to <unit>.summary.json):
   204	    its checkpoint identity and settings, or None for a directory not written by eval_looped."""
   205	    d = os.path.realpath(image_dir)
   206	    if not d.endswith('_export') or not os.path.isfile(d[:-len('_export')] + '.summary.json'):
   207	        return None
   208	    with open(d[:-len('_export')] + '.summary.json') as f:
   209	        s = json.load(f)
   210	    m = s.get('manifest') or {}
   211	    return {'tag': s.get('tag'), 'dataset': s.get('dataset'), 'seed': s.get('seed'), 'n_steps': s.get('n_steps'),
   212	            'n_loops': s.get('n_loops'), 'color_fix': s.get('color_fix'),
   213	            'identity': [m['weights_sha256'], m['args_json_sha256']] if m else None,
   214	            'export_images': bool(m.get('export_images')), 'export_sha256': (s.get('export') or {}).get('sha256')}
   215	
   216	
   217	def linked_unit(image_dir, dataset, allow_unlinked=False):
   218	    """Checks an image directory before scoring and returns (unit or None, content hash).
   219	    Refused: an unfinished export (.partial); names differing from the coco json; a directory without
   220	    an eval_looped unit (unless allow_unlinked: external images, marked unlinked); a unit that did not
   221	    export images; content whose hash differs from the one recorded in the unit summary at export time."""
   222	    d = os.path.realpath(image_dir)
   223	    if d.endswith('.partial'):
   224	        raise SystemExit(f'{image_dir}: an unfinished export (.partial) is never scored')
   225	    names = expected_files(dataset)
   226	    have = sorted(f for f in os.listdir(d) if f.endswith('.png'))
   227	    if have != names:
   228	        raise SystemExit(f'{image_dir}: image names differ from {TAIR_DATASETS[dataset][2]} '
   229	                         f'({len(set(names) - set(have))} missing, {len(set(have) - set(names))} extra)')
   230	    fp = image_dir_fingerprint(d, names)
   231	    unit = unit_of(d)
   232	    if unit is None:
   233	        if not allow_unlinked:
   234	            raise SystemExit(f'{image_dir}: no eval_looped unit next to it (<unit>_export + <unit>.summary.json); '
   235	                             f'pass --allow_unlinked_images to score external images (marked unlinked)')
   236	        return None, fp
   237	    if unit['dataset'] != dataset:
   238	        raise SystemExit(f'{image_dir} belongs to a {unit["dataset"]} unit, not {dataset}')
   239	    if not unit['identity']:
   240	        raise SystemExit(f'{image_dir}: its unit has no checkpoint identity (no manifest)')
   241	    if not unit['export_images'] or not unit['export_sha256']:
   242	        raise SystemExit(f'{image_dir}: its unit did not record an image export (manifest.export_images / hash)')
   243	    if unit['export_sha256'] != fp:
   244	        raise SystemExit(f'{image_dir}: content hash differs from the one recorded at export time')
   245	    return unit, fp
   246	
   247	
   248	UNLINKED_BANNER = 'UNLINKED IMAGE DIRECTORY: no eval_looped unit, no checkpoint identity; numbers are not attributable'
   249	
   250	
   251	def run(spotter, dataset, image_dir, out_dir, gpu, lexicon=False, allow_unlinked=False):
   252	    unit, fp = linked_unit(image_dir, dataset, allow_unlinked)
   253	    names = expected_files(dataset)
   254	    if os.path.exists(os.path.join(out_dir, 'result.json')):
   255	        raise SystemExit(f'{out_dir}/result.json exists; use a new --out')
   256	    work = os.path.join(out_dir, 'work')
   257	    os.makedirs(work, exist_ok=False)  # a fresh private cwd per job (their scratch files live here)
   258	    cmd, name = build_command(spotter, dataset, image_dir, out_dir, lexicon)
   259	    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), EVAL_SAVE_DETAILS='1',
   260	               EVAL_DETAILS_DIR=os.path.join(out_dir, 'details'))
   261	    t0 = time.time()
   262	    with open(os.path.join(out_dir, 'run.log'), 'w') as log:
   263	        rc = subprocess.call(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
   264	    if rc != 0:
   265	        raise SystemExit(f'{spotter} on {dataset} failed (rc={rc}); see {out_dir}/run.log')
   266	    res = collect(out_dir, spotter, dataset, lexicon)
   267	    res.update(images=os.path.realpath(image_dir), images_sha256=fp, unit=unit, linked=unit is not None,
   268	               n_images=len(names), registered_name=name, command=cmd, wall_seconds=time.time() - t0)
   269	    tmp = os.path.join(out_dir, 'result.json.tmp')
   270	    with open(tmp, 'w') as f:
   271	        json.dump(res, f, indent=1, allow_nan=False)
   272	    os.replace(tmp, os.path.join(out_dir, 'result.json'))
   273	    return res
   274	
   275	
   276	def main(argv=None):
   277	    p = argparse.ArgumentParser(description='TAIR spotting evaluation of one restored-image directory')
   278	    p.add_argument('--images', required=True)
   279	    p.add_argument('--dataset', required=True, choices=sorted(TAIR_DATASETS))
   280	    p.add_argument('--spotter', required=True, choices=sorted(SPOTTERS))
   281	    p.add_argument('--out', required=True)
   282	    p.add_argument('--gpu', required=True)
   283	    p.add_argument('--lexicon', action='store_true', help='TESTR only: lexicon-constrained run')
   284	    p.add_argument('--allow_unlinked_images', action='store_true',
   285	                   help='score an image directory that is not an eval_looped export (result marked unlinked)')
   286	    a = p.parse_args(argv)
   287	    res = run(a.spotter, a.dataset, a.images, a.out, a.gpu, a.lexicon, a.allow_unlinked_images)
   288	    if not res['linked']:
   289	        print(UNLINKED_BANNER)
   290	    if res['lexicon_invalid']:
   291	        print('LEXICON INVALID: e2e_full not reported')
   292	    print(json.dumps({'protocol': res['protocol'],
   293	                      'restricted': {m: v['restricted'] for m, v in res['modes'].items()}}, indent=1))
   294	
   295	
   296	if __name__ == '__main__':
   297	    main()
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
    55	    res = O.collect(_run_dir(tmp_path, 'testr_samtext_lv1'), 'testr', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
    56	    assert res['full_set'] is False and res['expected_stems'] == FIX_STEMS
    57	    assert res['protocol']['e2e_none']['hmean'] == 0.3163 and not res['lexicon_invalid']
    58	    assert res['sec_per_image'] == pytest.approx(0.088532)
    59	    m = res['modes']['e2e_none']
    60	    r = m['restricted']
    61	    assert (r['n_images'], r['gt_care'], r['det_care'], r['e2e_correct'], r['det_correct']) == (3, 4, 3, 1, 2)
    62	    assert r['e2e']['recall'] == pytest.approx(0.25) and r['e2e']['precision'] == pytest.approx(1 / 3)
    63	    out = {(i['stem'], i['gt_idx']): i['outcome'] for i in m['instances']}
    64	    assert out == {('sa_827563_crop_0', 0): 'missed', ('sa_827563_crop_0', 1): 'missed',
    65	                   ('sa_827622_crop_0', 0): 'correct', ('sa_828073_crop_1', 0): 'wrong_text'}
    66	
    67	
    68	def test_collect_abcnet_fixture_both_modes(tmp_path):
    69	    res = O.collect(_run_dir(tmp_path, 'abcnet_samtext_lv1'), 'abcnet', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
    70	    assert set(res['modes']) == {'e2e_none', 'e2e_full'}
    71	    assert all(len(m['instances']) == 4 for m in res['modes'].values())
    72	
    73	
    74	def test_protocol_instances_are_annotation_instances(tmp_path):
    75	    res = O.collect(_run_dir(tmp_path, 'testr_samtext_lv1'), 'testr', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
    76	    rows = OA.with_strata(res['modes']['e2e_none']['instances'], 'satext_lv1')
    77	    assert {r['gt_text'] for r in rows} == {t['text'] for s in FIX_STEMS for t in T.load_annotations('satext_lv1')[s]}
    78	    assert all(r['level'] == 'lv1' and r['height_bin'] for r in rows)
    79	    bad = [dict(rows[0], gt_text='different')]
    80	    with pytest.raises(ValueError, match='protocol GT'):
    81	        OA.with_strata(bad, 'satext_lv1')
    82	
    83	
    84	# --------------------------------------------------------------------------- runner plumbing
    85	
    86	def test_build_command(tmp_path):
    87	    cmd, name = O.build_command('testr', 'realtext', str(tmp_path), str(tmp_path / 'out'))
    88	    assert cmd[1] == '-I' and cmd[2] == O.LAUNCH and name.startswith('real_benchmark__lvosr_')
    89	    assert cmd[cmd.index('--use_lexicon') + 1] == 'False'
    90	    assert cmd[cmd.index('--coco_json') + 1].endswith('real_benchmark_jul/dataset_coco_png.json')
    91	    assert ('--remap' in cmd) == (not os.path.isdir(O.OLD_ROOT))
    92	    cmd, name = O.build_command('abcnet', 'satext_lv3', str(tmp_path), str(tmp_path / 'o'))
    93	    assert name.startswith('samtext_lv3__lvosr_') and '--use_lexicon' not in cmd
    94	    with pytest.raises(ValueError):
    95	        O.build_command('abcnet', 'satext_lv3', str(tmp_path), str(tmp_path / 'o'), lexicon=True)
    96	
    97	
    98	def test_expected_files_match_our_datasets():
    99	    from looped_eval.data import dataset_pairs
   100	    for ds, n in (('satext_lv1', 1000), ('realtext', 847)):
   101	        files = O.expected_files(ds)
   102	        pairs, _ = dataset_pairs(ds)
   103	        assert len(files) == n and files == sorted(p[0] + '.png' for p in pairs)
   104	
   105	
   106	def test_run_refuses_wrong_image_set(tmp_path):
   107	    (tmp_path / 'imgs').mkdir()
   108	    (tmp_path / 'imgs' / 'x.png').write_bytes(b'')
   109	    with pytest.raises(SystemExit, match='image names differ'):
   110	        O.run('testr', 'satext_lv1', str(tmp_path / 'imgs'), str(tmp_path / 'out'), gpu=0)
   111	    assert not (tmp_path / 'out').exists()
   112	
   113	
   114	@pytest.mark.parametrize('env', ['TESTR_tair', 'abcnet_tair'])
   115	def test_launcher_parses_under_env_python(env):
   116	    py = f'{O.CONDA}/{env}/bin/python'
   117	    if not os.path.isfile(py):
   118	        pytest.skip(f'{env} not present')
   119	    r = subprocess.run([py, '-I', '-c', 'import ast,sys; ast.parse(open(sys.argv[1]).read())', O.LAUNCH],
   120	                       capture_output=True, text=True)
   121	    assert r.returncode == 0, r.stderr
   122	
   123	
   124	# --------------------------------------------------------------------------- normalisation, strata, transitions
   125	
   126	def test_normalisation_and_cer():
   127	    assert C.normalize('  "Café,"  ') == 'CAFÉ'
   128	    assert C.normalize("(mike's)") == "MIKE'S"  # outer punctuation removed, inner kept
   129	    assert C.word_correct('Hotel.', 'HOTEL') and not C.word_correct('Hotel', None)
   130	    assert C.levenshtein('kitten', 'sitting') == 3
   131	    assert C.edits('ABCD', 'ABXD') == (1, 4) and C.edits('A', None) == (1, 1)
   132	    assert not C.in_charset('ГАЗПРОМ') and C.in_charset('54,462')
   133	
   134	
   135	def test_corpus_cer_is_not_a_mean_of_ratios():
   136	    # two words: 'AB' read as 'AX' (1 edit of 2), 'C' read correctly (0 of 1): corpus CER 1/3, not 1/4
   137	    rows = [R.score_row('sa_1_crop_0', i, {'text': g, 'polygon': _rect(10 * i)}, p, 1.0, 'satext_lv1')
   138	            for i, (g, p) in enumerate([('AB', 'AX'), ('C', 'C')])]
   139	    s = R.summarize(rows)
   140	    assert s['cer'] == pytest.approx(1 / 3) and s['mean_instance_ned'] == pytest.approx(0.25)
   141	    assert [(r['edits'], r['ref_len']) for r in rows] == [(1, 2), (0, 1)]
   142	    assert C.corpus_cer([]) is None
   143	
   144	
   145	def _rect(y0, x0=10, w=80, h=20):
   146	    return [[x0 + w * i / 7, y0] for i in range(8)] + [[x0 + w * i / 7, y0 + h] for i in range(8)][::-1]
   147	
   148	
   149	def test_only_16_point_polygons():
   150	    img = np.zeros((64, 64, 3), np.uint8)
   151	    good = _rect(10, w=40)
   152	    for bad in (good[:4], good[:15], good + [[1, 1]], [[float('nan'), 0]] + good[1:], [[5, 5]] * 16):
   153	        with pytest.raises(ValueError):
   154	            R.rectify(img, bad)
   155	        with pytest.raises(ValueError):
   156	            C.text_height(bad)
   157	        with pytest.raises(ValueError):
   158	            B.polygon_to_bezier(bad)
   159	
   160	
   161	def test_text_height_and_strata():
   162	    top = [[10 + 10 * i, 100] for i in range(8)]
   163	    bottom = [[10 + 10 * i, 120] for i in range(8)][::-1]
   164	    inst = {'polygon': top + bottom, 'text': '12-AB'}
   165	    assert C.text_height(inst['polygon']) == pytest.approx(20.0)
   166	    s = C.strata(inst, 'satext_lv2')
   167	    assert s['height_lq'] == pytest.approx(5.0) and s['height_bin'] == '4-8px'
   168	    assert s['length'] == 5 and s['length_bin'] == '4-6' and s['kind'] == 'mixed' and s['level'] == 'lv2'
   169	    assert C.strata({'polygon': top + bottom, 'text': '7'}, 'realtext')['length_bin'] == '1'
   170	    assert C.strata({'polygon': top + bottom, 'text': 'Exit'}, 'realtext')['kind'] == 'alphabetic'
   171	
   172	
   173	def test_transitions():
   174	    def r(stem, ok, pred, **kw):
   175	        return {'stem': stem, 'gt_idx': 0, 'correct': ok, 'pred': pred, **kw}
   176	    a = [r('a', True, 'X', h='s'), r('b', False, None, h='s'), r('c', False, 'Q', h='t'), r('d', False, 'Q', h='t'),
   177	         r('e', True, 'Y', h='t')]
   178	    b = [r('a', True, 'X'), r('b', False, None), r('c', False, 'q'), r('d', False, 'Z'), r('e', False, None)]
   179	    b = [dict(x, h=y['h']) for x, y in zip(b, a)]
   180	    t = C.transition_table(a, b)['all']
   181	    assert t == {'right->right': 1, 'wrong->right': 0, 'right->wrong': 1, 'wrong->same wrong': 2,
   182	                 'wrong->different wrong': 1}
   183	    by = C.transition_table(a, b, by='h')
   184	    assert by['s']['wrong->same wrong'] == 1 and by['t']['right->wrong'] == 1
   185	    with pytest.raises(ValueError):
   186	        C.transition_table(a, b[:-1])
   187	
   188	
   189	def test_prf_bootstrap_known_answers():
   190	    counts = [[1, 2, 2], [0, 1, 2], [2, 2, 3]]
   191	    r = C.cluster_bootstrap_prf_diff(counts, counts, ['a', 'a', 'b'], n_boot=200)
   192	    assert r['diff'] == 0 and r['lo'] == 0 and r['hi'] == 0
   193	    better = [[2, 2, 2], [2, 2, 2], [3, 3, 3]]  # B perfect
   194	    r = C.cluster_bootstrap_prf_diff(counts, better, ['a', 'b', 'c'], n_boot=500)
   195	    p, rr, f = C.prf(3, 5, 7)
   196	    assert r['diff'] == pytest.approx(1 - f) and r['lo'] <= r['diff'] <= r['hi'] and r['n_clusters'] == 3
   197	
   198	
   199	def test_compare_tair_end_to_end_synthetic():
   200	    ann = T.load_annotations('satext_lv1')
   201	    stems = [os.path.splitext(n)[0] for n in O.expected_files('satext_lv1')]
   202	
   203	    def res(flip):
   204	        per_image, inst = [], []
   205	        for k, s in enumerate(stems):
   206	            ok = [((k + i) % 3 == 0) != (flip and i == 0) for i in range(len(ann[s]))]
   207	            per_image.append({'stem': s, 'gt_care': len(ok), 'det_care': len(ok), 'e2e_correct': sum(ok),
   208	                              'det_correct': len(ok)})
   209	            inst += [{'stem': s, 'gt_idx': i, 'gt_text': t['text'], 'correct': c, 'pred': t['text'] if c else None,
   210	                      'outcome': 'correct' if c else 'missed'} for i, (t, c) in enumerate(zip(ann[s], ok))]
   211	        unit = {'seed': 0, 'n_steps': 1, 'n_loops': 1, 'color_fix': 'adain', 'dataset': 'satext_lv1',
   212	                'identity': ['w', 'j']}
   213	        return {'spotter': 'testr', 'dataset': 'satext_lv1', 'unit': unit, 'expected_stems': sorted(stems),
   214	                'full_set': True,
   215	                'modes': {'e2e_none': {'per_image': per_image, 'instances': inst}}}
   216	    a, b = res(False), res(True)
   217	    a['images_sha256'], b['images_sha256'] = 'ha', 'hb'
   218	    b['unit'] = dict(b['unit'], n_loops=4, tag='T')
   219	    out = OA.compare_tair(a, b, n_boot=200, paths=('/r/a.json', '/r/b.json'))
   220	    assert out['identity_verified'] is True and out['pairing_verified'] is True
   221	    assert out['direction'].startswith('A -> B') and out['a']['n_loops'] == 1 and out['b']['n_loops'] == 4
   222	    assert out['a']['path'] == '/r/a.json' and out['b']['images_sha256'] == 'hb' and out['b']['tag'] == 'T'
   223	    other = dict(b, unit=dict(b['unit'], identity=['w2', 'j']))
   224	    with pytest.raises(ValueError, match='different checkpoints'):
   225	        OA.compare_tair(a, other, n_boot=10)
   226	    with pytest.raises(ValueError, match='different checkpoints'):  # the identity override never admits this
   227	        OA.compare_tair(a, other, n_boot=10, allow_unverified=True)
   228	    assert OA.compare_tair(a, other, n_boot=10, same_checkpoint=False)['identity_verified'] is True
   229	    for k, v in (('seed', 1), ('n_steps', 2), ('color_fix', 'wavelet')):  # refused even with every override
   230	        with pytest.raises(ValueError, match=f'different {k}'):
   231	            OA.compare_tair(a, dict(b, unit=dict(b['unit'], **{k: v})), n_boot=10, allow_unverified=True,
   232	                            allow_unlinked=True)
   233	    with pytest.raises(ValueError, match='distinct pass counts'):
   234	        OA.compare_tair(a, dict(b, unit=dict(b['unit'], n_loops=1)), n_boot=10)
   235	    with pytest.raises(ValueError, match='itself'):
   236	        OA.compare_tair(a, a, n_boot=10)
   237	    with pytest.raises(ValueError, match='itself'):
   238	        OA.compare_tair(a, dict(a), n_boot=10)
   239	    no_id = dict(b, unit=dict(b['unit'], identity=None))
   240	    with pytest.raises(ValueError, match='no checkpoint identity'):
   241	        OA.compare_tair(a, no_id, n_boot=10)
   242	    r = OA.compare_tair(a, no_id, n_boot=10, allow_unverified=True)
   243	    assert r['identity_verified'] is False and r['pairing_verified'] is True
   244	    with pytest.raises(ValueError, match='no eval_looped unit'):
   245	        OA.compare_tair(a, dict(b, unit=None), n_boot=10, allow_unverified=True)
   246	    r = OA.compare_tair(a, dict(b, unit=None), n_boot=10, allow_unlinked=True)
   247	    assert r['pairing_verified'] is False and r['identity_verified'] is False and r['b']['linked'] is False
   248	    with pytest.raises(ValueError, match='e2e_full'):
   249	        OA.compare_tair(a, b, mode='e2e_full', n_boot=10)
   250	    assert out['full_set'] is True
   251	    with pytest.raises(ValueError, match='different image sets'):
   252	        OA.compare_tair(a, dict(b, expected_stems=sorted(stems)[1:]), n_boot=10)
   253	    t = out['transitions']['all']
   254	    assert t['wrong->right'] + t['right->wrong'] == 1000  # instance 0 of every image flipped
   255	    assert sum(t.values()) == 2206 and set(out['transitions']) == {'all', 'height_bin', 'length_bin', 'kind', 'level'}
   256	    assert out['e2e_hmean_diff']['n_clusters'] == 986
   257	
   258	
   259	# --------------------------------------------------------------------------- region recognition
   260	
   261	def test_rectify_straight_and_curved():
   262	    img = np.zeros((100, 200, 3), np.uint8)
   263	    img[40:60, 20:100] = (255, 0, 0)
   264	    img[40:60, 100:180] = (0, 0, 255)
   265	    top = [[20 + 160 * i / 7, 40] for i in range(8)]
   266	    bottom = [[20 + 160 * i / 7, 60] for i in range(8)][::-1]
   267	    crop = R.rectify(img, top + bottom, out_h=32)
   268	    assert crop.shape[0] == 32 and abs(crop.shape[1] - 256) <= 7  # 160 x 20 at height 32
   269	    assert crop[16, 10, 0] > 200 and crop[16, -10, 2] > 200       # red left, blue right: reading order kept
   270	    # an arc keeps the text band: a curved polygon still yields a 32-high strip
   271	    arc_top = [[20 + 20 * i, 40 + 0.5 * (i - 3.5) ** 2] for i in range(8)]
   272	    arc_bot = [[x, y + 20] for x, y in arc_top][::-1]
   273	    assert R.rectify(img, arc_top + arc_bot).shape[0] == 32
   274	
   275	
   276	def test_region_ocr_with_fake_recogniser(tmp_path, monkeypatch):
   277	    ann = {'sa_1_crop_0': {'0': {'text_instances': [
   278	        {'text': 'AB', 'polygon': [[10 + 4 * i, 10] for i in range(8)] + [[10 + 4 * i, 20] for i in range(8)][::-1]},
   279	        {'text': 'ГА', 'polygon': [[10 + 4 * i, 30] for i in range(8)] + [[10 + 4 * i, 40] for i in range(8)][::-1]},
   280	        {'text': '7.', 'polygon': [[10 + 4 * i, 50] for i in range(8)] + [[10 + 4 * i, 60] for i in range(8)][::-1]}]}}}
   281	    (tmp_path / 'a.json').write_text(json.dumps(ann))
   282	    monkeypatch.setitem(T.ANNOTATIONS, 'toy', str(tmp_path / 'a.json'))
   283	    seen = []
   284	
   285	    def fake(crops):
   286	        seen.extend(c.shape for c in crops)
   287	        return [('ab', 0.9), ('XX', 0.5), ('1', 0.4)]
   288	    rows = R.region_ocr({'sa_1_crop_0': np.zeros((64, 64, 3), np.uint8)}, 'toy', fake)
   289	    assert [r['correct'] for r in rows] == [True, None, False] and all(h == 32 for h, _, _ in seen)
   290	    assert rows[2]['instance_ned'] == 1.0 and rows[1]['in_charset'] is False and rows[1]['edits'] is None
   291	    s = R.summarize(rows)
   292	    assert s['n_scored'] == 2 and s['word_accuracy'] == 0.5 and s['n_out_of_charset'] == 1
   293	    other = [dict(r, correct=(not r['correct']) if r['correct'] is not None else None) for r in rows]
   294	    cmp_ = OA.compare_region_rows(rows, other, 'satext_lv1', n_boot=100)
   295	    assert cmp_['accuracy_diff']['mean'] == 0.0 and cmp_['transitions']['all']['right->wrong'] == 1
   296	
   297	
   298	# --------------------------------------------------------------------------- image export in eval_looped
   299	
   300	def test_export_images_all_and_named(tmp_path, monkeypatch):
   301	    import test_eval_core as TC
   302	    E, fake, argv = TC._fake_setup(tmp_path, monkeypatch)
   303	    coco = {'images': [{'file_name': f'{s}.png'} for s in ('a', 'b', 'c')]}
   304	    (tmp_path / 'coco.json').write_text(json.dumps(coco))
   305	    monkeypatch.setitem(O.TAIR_DATASETS, 'toy', ('samtext_lv1', 'samtext', str(tmp_path / 'coco.json')))
   306	    monkeypatch.setitem(E.TAIR_DATASETS, 'toy', ('samtext_lv1', 'samtext', str(tmp_path / 'coco.json')))
   307	    TC._run(E, monkeypatch, argv + ['--export_images'])
   308	    out = tmp_path / 'out' / 'ck_ema' / 'toy'
   309	    assert sorted(os.listdir(out / 'seed0_steps1_loops1_nofix_export')) == ['a.png', 'b.png', 'c.png']
   310	    assert not (out / 'seed1_steps1_loops1_nofix_export').exists()  # seed 0 only
   311	    s0 = json.loads((out / 'seed0_steps1_loops1_nofix.summary.json').read_text())
   312	    ex = s0['export']
   313	    assert s0['manifest']['export_images'] is True and ex['dir'].endswith('_export') and ex['n_images'] == 3
   314	    assert ex['sha256'] == O.image_dir_fingerprint(ex['dir'], ['a.png', 'b.png', 'c.png'])
   315	    unit, fp = O.linked_unit(ex['dir'], 'toy')  # the OCR runners find and verify the unit before scoring
   316	    assert unit['seed'] == 0 and unit['n_loops'] == 1 and fp == ex['sha256']
   317	    assert unit['identity'] == [s0['manifest']['weights_sha256'], s0['manifest']['args_json_sha256']]
   318	    assert O.unit_of(str(tmp_path)) is None
   319	    s1 = json.loads((out / 'seed1_steps1_loops1_nofix.summary.json').read_text())
   320	    assert s1['manifest']['export_images'] is False
   321	    # a finished unit without export, asked again with --export_images: manifest mismatch, loud
   322	    os.replace(out / 'seed0_steps1_loops1_nofix_export', tmp_path / 'moved')
   323	    s0['manifest']['export_images'] = False
   324	    (out / 'seed0_steps1_loops1_nofix.summary.json').write_text(json.dumps(s0))
   325	    with pytest.raises(SystemExit, match='export_images'):
   326	        TC._run(E, monkeypatch, argv + ['--export_images'])
   327	
   328	
   329	def test_export_name_check_against_coco(tmp_path, monkeypatch):
   330	    import eval_looped as E
   331	    (tmp_path / 'coco.json').write_text(json.dumps({'images': [{'file_name': f'{s}.png'} for s in 'abc']}))
   332	    monkeypatch.setitem(O.TAIR_DATASETS, 'toy2', ('samtext_lv1', 'samtext', str(tmp_path / 'coco.json')))
   333	    part = tmp_path / 'u_export.partial'
   334	    part.mkdir()
   335	    for s in ('a', 'z'):
   336	        (part / f'{s}.png').write_bytes(b'')
   337	    with pytest.raises(AssertionError, match='not in the TAIR coco json'):
   338	        E.check_export(str(part), 'toy2', ['a', 'z'])
   339	    with pytest.raises(AssertionError, match='unexpected export contents'):
   340	        E.check_export(str(part), 'toy2', ['a'])
   341	    os.remove(part / 'z.png')
   342	    for s in ('b', 'c'):
   343	        (part / f'{s}.png').write_bytes(s.encode())
   344	    ex = E.check_export(str(part), 'toy2', ['a', 'b', 'c'])
   345	    assert ex['dir'].endswith('u_export') and ex['n_images'] == 3
   346	    assert E.finish_export(ex) == ex['dir'] and sorted(os.listdir(ex['dir'])) == ['a.png', 'b.png', 'c.png']
   347	
   348	
   349	def _exported_unit(tmp_path, monkeypatch):
   350	    import test_eval_core as TC
   351	    E, fake, argv = TC._fake_setup(tmp_path, monkeypatch)
   352	    (tmp_path / 'coco.json').write_text(json.dumps({'images': [{'file_name': f'{s}.png'} for s in 'abc']}))
   353	    for mod in (O, E):
   354	        monkeypatch.setitem(mod.TAIR_DATASETS, 'toy', ('samtext_lv1', 'samtext', str(tmp_path / 'coco.json')))
   355	    TC._run(E, monkeypatch, argv + ['--export_images'])
   356	    out = tmp_path / 'out' / 'ck_ema' / 'toy'
   357	    return E, TC, argv, out, out / 'seed0_steps1_loops1_nofix_export'
   358	
   359	
   360	def test_runners_refuse_bad_image_dirs_before_scoring(tmp_path, monkeypatch):
   361	    from looped_eval import ocr_abcnet as OB
   362	    E, TC, argv, out, ex = _exported_unit(tmp_path, monkeypatch)
   363	    calls = []
   364	    monkeypatch.setattr(O.subprocess, 'call', lambda *a, **k: calls.append(a) or 0)
   365	    # tampered after export
   366	    (ex / 'b.png').write_bytes(b'changed')
   367	    for runner in (lambda: O.run('testr', 'toy', str(ex), str(tmp_path / 'o1'), 0),
   368	                   lambda: OB.run('toy', str(ex), str(tmp_path / 'o2'), 0)):
   369	        with pytest.raises(SystemExit, match='content hash differs'):
   370	            runner()
   371	    # re-used elsewhere (copied away from its unit): no linked unit
   372	    import shutil
   373	    shutil.copytree(ex, tmp_path / 'copy_export')
   374	    with pytest.raises(SystemExit, match='no eval_looped unit'):
   375	        O.run('testr', 'toy', str(tmp_path / 'copy_export'), str(tmp_path / 'o3'), 0)
   376	    # an unfinished export
   377	    shutil.copytree(ex, tmp_path / 'x_export.partial')
   378	    with pytest.raises(SystemExit, match='partial'):
   379	        O.run('testr', 'toy', str(tmp_path / 'x_export.partial'), str(tmp_path / 'o4'), 0, allow_unlinked=True)
   380	    assert calls == [] and not (tmp_path / 'o1').exists()
   381	
   382	
   383	def test_unlinked_override_marks_result(tmp_path, monkeypatch, capsys):
   384	    E, TC, argv, out, ex = _exported_unit(tmp_path, monkeypatch)
   385	    import shutil
   386	    shutil.copytree(ex, tmp_path / 'ext')
   387	    monkeypatch.setattr(O.subprocess, 'call', lambda *a, **k: 0)
   388	    monkeypatch.setattr(O, 'collect', lambda *a, **k: {'protocol': {}, 'modes': {}, 'lexicon_invalid': False})
   389	    O.main(['--images', str(tmp_path / 'ext'), '--dataset', 'toy', '--spotter', 'testr', '--out',
   390	            str(tmp_path / 'o'), '--gpu', '0', '--allow_unlinked_images'])
   391	    res = json.loads((tmp_path / 'o' / 'result.json').read_text())
   392	    assert res['linked'] is False and res['unit'] is None
   393	    assert O.UNLINKED_BANNER in capsys.readouterr().out
   394	    # a linked export scores as linked
   395	    O.main(['--images', str(ex), '--dataset', 'toy', '--spotter', 'testr', '--out', str(tmp_path / 'o2'), '--gpu', '0'])
   396	    assert json.loads((tmp_path / 'o2' / 'result.json').read_text())['linked'] is True
   397	
   398	
   399	def test_export_rename_happens_after_summary(tmp_path, monkeypatch):
   400	    E, TC, argv, out, ex = _exported_unit(tmp_path, monkeypatch)
   401	    # simulate a crash between the summary write and the rename: the next run finishes the rename
   402	    os.replace(ex, str(ex) + '.partial')
   403	    TC._run(E, monkeypatch, argv + ['--export_images'])
   404	    assert ex.is_dir() and not os.path.exists(str(ex) + '.partial')
   405	    # ... but only if the .partial content matches the hash recorded in the summary
   406	    os.replace(ex, str(ex) + '.partial')
   407	    (tmp_path / 'out' / 'ck_ema' / 'toy' / 'seed0_steps1_loops1_nofix_export.partial' / 'a.png').write_bytes(b'x')
   408	    with pytest.raises(SystemExit, match='no matching .partial'):
   409	        TC._run(E, monkeypatch, argv + ['--export_images'])
   410	
   411	
   412	def test_lexicon_invalid_drops_e2e_full(tmp_path):
   413	    d = _run_dir(tmp_path, 'abcnet_samtext_lv1')
   414	    with open(os.path.join(d, 'run.log'), 'a') as f:
   415	        f.write('[07/13 02:20:56] adet WARNING: Full lexicon/pair file not found for x at y or z\n')
   416	    res = O.collect(d, 'abcnet', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
   417	    assert res['lexicon_invalid'] and 'e2e_full' not in res['protocol'] and 'e2e_full' not in res['modes']
   418	    assert 'e2e_none' in res['modes']
   419	    with pytest.raises(ValueError, match='e2e_full'):
   420	        OA.compare_tair(res, dict(res, images_sha256='other'), mode='e2e_full', n_boot=10)

exec
/bin/bash -lc "rg -n \"pytest|118 passed|test_eval_\" project/reviews/gate2_ocrregion_r3_out.md | tail -n 40
git show eb938b3:tests/test_eval_abcnet.py | nl -ba | sed -n '1,220p'
git diff --check eb938b3"'^ eb938b3
git diff --stat eb938b3''^ eb938b3 -- eval_looped.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
5275:1624b24:tests/test_eval_abcnet.py:162:        OB.collect(path, 'satext_lv1', expected_stems=TWO)
5276:1624b24:tests/test_eval_abcnet.py:163:    rows, summary, info = OB.collect(path, 'satext_lv1', expected_stems=TWO, allow_smoke=True)
5277:1624b24:tests/test_eval_abcnet.py:165:    assert {'height_bin', 'length_bin', 'kind', 'level', 'fit_rms', 'fit_max', 'poor_fit'} <= set(rows[0])
5278:1624b24:tests/test_eval_abcnet.py:166:    assert info == {'device': 'cpu', 'reportable': False, 'limit': 2, 'n_processed_images': 2,
5279:1624b24:tests/test_eval_abcnet.py:167:                    'expected_stems': TWO, 'full_set': False}
5280:1624b24:tests/test_eval_abcnet.py:174:def _write(tmp_path, lines, images=None, limit=2, reportable=False):
5281:1624b24:tests/test_eval_abcnet.py:179:        {'images': images, 'limit': limit, 'device': 'cpu' if not reportable else 'cuda', 'reportable': reportable}))
5282:1624b24:tests/test_eval_abcnet.py:186:    c = lambda p, exp=TWO: OB.collect(p, 'satext_lv1', expected_stems=exp, allow_smoke=True)  # noqa: E731
5283:1624b24:tests/test_eval_abcnet.py:214:def test_poor_fit_flag():
5284:1624b24:tests/test_eval_abcnet.py:219:    assert info['poor_fit'] and info['fit_max'] > 0.1 * 30
5285:1624b24:tests/test_eval_abcnet.py:221:    assert not info_ok['poor_fit'] and info_ok['fit_max'] < 1e-6
5286:1624b24:tests/test_eval_abcnet.py:222:    n = sum(B.polygon_to_bezier(t['polygon'])[1]['poor_fit'] for inst in T.load_annotations('satext_lv1').values()
5287:1624b24:tests/test_eval_abcnet.py:239:    return {'dataset': 'satext_lv1', 'images_sha256': 'h', 'rows': rows, 'limit': None, 'reportable': True, **kw}
5288:1624b24:tests/test_eval_abcnet.py:268:    with pytest.raises(ValueError, match='full, reportable'):
5289:1624b24:tests/test_eval_abcnet.py:270:    with pytest.raises(ValueError, match='full, reportable'):
5290:1624b24:tests/test_eval_abcnet.py:271:        OB.agreement(_region(ROWS, reportable=False), t)
5291:1624b24:tests/test_eval_abcnet.py:300:    monkeypatch.setattr(OB, 'collect', lambda *a, **k: ([], {}, {'device': 'cuda', 'reportable': True,
5292:1624b24:tests/test_eval_abcnet.py:302:                                                                 'expected_stems': ['a', 'b', 'c'],
5293:1624b24:tests/test_eval_abcnet.py:311:    with pytest.raises(ValueError, match='not reportable'):
5294:1624b24:tests/test_eval_abcnet.py:312:        OA.compare_regions(dict(linked, reportable=False), dict(linked, images_sha256='x'))
5295:1624b24:tests/test_eval_ocr.py:55:    res = O.collect(_run_dir(tmp_path, 'testr_samtext_lv1'), 'testr', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
5296:1624b24:tests/test_eval_ocr.py:56:    assert res['full_set'] is False and res['expected_stems'] == FIX_STEMS
5297:1624b24:tests/test_eval_ocr.py:69:    res = O.collect(_run_dir(tmp_path, 'abcnet_samtext_lv1'), 'abcnet', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
5298:1624b24:tests/test_eval_ocr.py:75:    res = O.collect(_run_dir(tmp_path, 'testr_samtext_lv1'), 'testr', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
5299:1624b24:tests/test_eval_ocr.py:140:    assert s['cer'] == pytest.approx(1 / 3) and s['mean_instance_ned'] == pytest.approx(0.25)
5300:1624b24:tests/test_eval_ocr.py:213:        return {'spotter': 'testr', 'dataset': 'satext_lv1', 'unit': unit, 'expected_stems': sorted(stems),
5301:1624b24:tests/test_eval_ocr.py:252:        OA.compare_tair(a, dict(b, expected_stems=sorted(stems)[1:]), n_boot=10)
5302:1624b24:tests/test_eval_ocr.py:416:    res = O.collect(d, 'abcnet', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
5303:1624b24:tests/test_eval_ocr.py:448:        O.collect(d, 'testr', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
5304:1624b24:tests/test_eval_ocr.py:453:        O.collect(d, 'testr', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
5305:1624b24:tests/test_eval_ocr.py:467:        O.collect(d, 'testr', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
5318:tests/test_eval_abcnet.py
5319:tests/test_eval_core.py
5320:tests/test_eval_mech.py
5321:tests/test_eval_ocr.py
5329:PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TORCHDYNAMO_DISABLE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider --basetemp "$review_dir/.pytest_tmp" tests/test_eval_core.py tests/test_eval_mech.py tests/test_eval_ocr.py tests/test_eval_abcnet.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
5414:/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TORCHDYNAMO_DISABLE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider --basetemp /tmp/loopedvosr-1624b24.jTCTVv/.pytest_tmp tests/test_eval_core.py tests/test_eval_mech.py tests/test_eval_ocr.py tests/test_eval_abcnet.py' in /tmp/loopedvosr-1624b24.jTCTVv
5516:118 passed in 182.04s (0:03:02)
5567:- Exact-commit suite: **118 passed** across the four evaluation test files.
5626:- Exact-commit suite: **118 passed** across the four evaluation test files.
     1	"""CPU tests for ABCNet v2 recognition inside ground-truth regions (E3), everything not needing the model.
     2	
     3	tests/fixtures/abcnet_regions/ holds output recorded on CPU inside abcnet_tair (2026-12-12): the region
     4	recogniser run with --device cpu --cpu_smoke --limit 2 on two SA-Text HQ images (3 instances), its
     5	processed-image manifest, and for those instances the decoder's per-step log-probabilities, recognised
     6	indices, decoded strings and confidences. These fixtures test decoding and plumbing only, NOT geometry:
     7	the CPU BezierAlign forward omits the aligned -0.5 offset of the CUDA kernel. The first GPU agreement
     8	run is the geometry check.
     9	Run: CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_eval_abcnet.py
    10	"""
    11	import importlib.util
    12	import json
    13	import math
    14	import os
    15	import subprocess
    16	import sys
    17	
    18	import numpy as np
    19	import pytest
    20	import torch
    21	
    22	ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    23	sys.path.insert(0, ROOT)
    24	FIX = os.path.join(ROOT, 'tests', 'fixtures', 'abcnet_regions')
    25	
    26	from looped_eval.tair import bezier as B  # noqa: E402
    27	from looped_eval import ocr_abcnet as OB  # noqa: E402
    28	from looped_eval import ocr_tair as O  # noqa: E402
    29	from looped_eval import text_regions as T  # noqa: E402
    30	
    31	
    32	def _script():
    33	    spec = importlib.util.spec_from_file_location('abcnet_regions', OB.SCRIPT)
    34	    m = importlib.util.module_from_spec(spec)
    35	    spec.loader.exec_module(m)
    36	    return m
    37	
    38	
    39	def _poly(top_fn, bottom_fn, n=8):
    40	    """16-point polygon in our annotation layout: top in reading direction, then bottom reversed."""
    41	    u = np.linspace(0, 1, n)
    42	    top = np.stack([top_fn(x) for x in u])
    43	    bottom = np.stack([bottom_fn(x) for x in u])[::-1]
    44	    return np.concatenate([top, bottom]).tolist()
    45	
    46	
    47	# --------------------------------------------------------------------------- Bezier fitting
    48	
    49	def test_straight_text():
    50	    poly = _poly(lambda u: (100 + 200 * u, 50.0), lambda u: (100 + 200 * u, 80.0))
    51	    b, info = B.polygon_to_bezier(poly)
    52	    c = b.reshape(8, 2)
    53	    assert info['fit_rms'] < 1e-9 and not info['reversed'] and not info['vertical']
    54	    assert np.allclose(c[:4, 1], 50) and np.allclose(c[4:, 1], 80)
    55	    assert np.allclose(c[0], [100, 50]) and np.allclose(c[3], [300, 50])
    56	    # bottom stored from the reading END back to the start (ABCNet layout): BezierAlign reverses it
    57	    assert np.allclose(c[4], [300, 80]) and np.allclose(c[7], [100, 80])
    58	    top_u0, bot_u0 = c[0], c[7]  # what BezierAlign pairs at u = 0 (p0 with stored point 7)
    59	    assert top_u0[0] == pytest.approx(bot_u0[0]) and top_u0[1] < bot_u0[1]
    60	
    61	
    62	def test_curved_text_exact_cubic():
    63	    ctrl_t = np.array([[50, 200], [150, 100], [250, 100], [350, 200]], float)
    64	    ctrl_b = ctrl_t + [0, 40]
    65	    pts_t = B.eval_cubic(ctrl_t, np.linspace(0, 1, 8))
    66	    pts_b = B.eval_cubic(ctrl_b, np.linspace(0, 1, 8))
    67	    poly = np.concatenate([pts_t, pts_b[::-1]])
    68	    b, info = B.polygon_to_bezier(poly)
    69	    # chord-length parameters differ from the generating ones, so the least-squares fit is close, not
    70	    # exact: within 5% of the 40-px text height (ABCNet's own generator makes the same approximation)
    71	    assert info['fit_rms'] < 0.05 * 40
    72	    c = b.reshape(8, 2)
    73	    assert np.allclose(c[0], ctrl_t[0], atol=4) and np.allclose(c[3], ctrl_t[3], atol=4)
    74	    assert np.allclose(c[4], ctrl_b[3], atol=4) and np.allclose(c[7], ctrl_b[0], atol=4)
    75	    # the fitted curves pass close to every annotated point
    76	    top = B.eval_cubic(c[:4], np.linspace(0, 1, 400))
    77	    assert max(np.min(np.linalg.norm(top - p, axis=1)) for p in pts_t) < 2.0
    78	
    79	
    80	def test_reversed_orientation_detected_and_fixed():
    81	    poly = _poly(lambda u: (100 + 200 * u, 50.0 + 20 * u * u), lambda u: (100 + 200 * u, 80.0 + 20 * u * u))
    82	    b0, i0 = B.polygon_to_bezier(poly)
    83	    b1, i1 = B.polygon_to_bezier(poly[::-1])  # listed the other way round: negative area
    84	    assert B.signed_area(poly) > 0 > B.signed_area(poly[::-1])
    85	    assert i1['reversed'] and not i0['reversed'] and np.allclose(b0, b1)
    86	
    87	
    88	def test_vertical_flag_and_errors():
    89	    poly = _poly(lambda u: (100.0, 50 + 200 * u), lambda u: (70.0, 50 + 200 * u))  # reading downwards
    90	    _, info = B.polygon_to_bezier(poly)
    91	    assert info['vertical']
    92	    with pytest.raises(ValueError, match='16-point'):
    93	        B.polygon_to_bezier(poly[:10])
    94	    with pytest.raises(ValueError, match='zero area'):
    95	        B.polygon_to_bezier([[1.0, 1.0]] * 16)
    96	
    97	
    98	def test_scaling_to_network_input():
    99	    b, _ = B.polygon_to_bezier(_poly(lambda u: (10 + 100 * u, 20.0), lambda u: (10 + 100 * u, 40.0)))
   100	    s = B.scale_bezier(b, 1000 / 512, 1000 / 512).reshape(8, 2)
   101	    assert np.allclose(s, b.reshape(8, 2) * 1000 / 512)
   102	    s2 = B.scale_bezier(b, 2.0, 0.5).reshape(8, 2)
   103	    assert np.allclose(s2[:, 0], b.reshape(8, 2)[:, 0] * 2) and np.allclose(s2[:, 1], b.reshape(8, 2)[:, 1] * 0.5)
   104	
   105	
   106	def test_real_polygons_fit_well():
   107	    for ds in ('satext_lv1', 'realtext'):
   108	        rel, rev = [], 0
   109	        for inst in T.load_annotations(ds).values():
   110	            for t in inst:
   111	                _, info = B.polygon_to_bezier(t['polygon'])
   112	                q = np.asarray(t['polygon'])
   113	                rel.append(info['fit_rms'] / np.linalg.norm(q[:8] - q[::-1][:8], axis=1).mean())
   114	                rev += info['reversed']
   115	        assert rev == 0 and np.percentile(rel, 99) < 0.05 and max(rel) < 0.15
   116	
   117	
   118	# --------------------------------------------------------------------------- recorded decoder outputs
   119	
   120	def test_recorded_decoding_and_confidence():
   121	    with open(os.path.join(FIX, 'fixture.json')) as f:
   122	        fx = json.load(f)
   123	    labels, voc = fx['ctlabels'], fx['voc_size']
   124	    assert voc == 96 and len(labels) == 95
   125	    m = _script()
   126	    for it in fx['items']:
   127	        lp = np.asarray(it['logp'])  # (25 steps, 97)
   128	        assert lp.argmax(1).tolist() == it['rec']
   129	        # the protocol's decode: c < 95 -> character, 95 -> '口', 96 (end/pad) skipped, all 25 steps
   130	        s = ''.join(labels[c] if c < voc - 1 else ('口' if c == voc - 1 else '') for c in it['rec'])
   131	        assert s == it['pred']
   132	        assert m.confidence(it['logp']) == pytest.approx(it['confidence'], rel=1e-12)
   133	        k = it['rec'].index(96) + 1
   134	        assert it['confidence'] == pytest.approx(math.exp(lp.max(1)[:k].mean()), rel=1e-12)
   135	
   136	
   137	def test_confidence_definition():
   138	    m = _script()
   139	    lp = [[math.log(0.5)] + [-50.0] * 96, [-50.0] * 96 + [math.log(0.8)], [0.0] + [-50.0] * 96]
   140	    assert m.confidence(lp) == pytest.approx(math.sqrt(0.5 * 0.8))  # stops at the first end token
   141	
   142	
   143	def test_syncbn_swap_is_exact_in_eval():
   144	    m = _script()
   145	    net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1), torch.nn.SyncBatchNorm(4))
   146	    net[1].running_mean.uniform_(-1, 1)
   147	    net[1].running_var.uniform_(0.5, 2)
   148	    net[1].weight.data.uniform_(0.5, 1.5)
   149	    net.eval()
   150	    x = torch.randn(2, 3, 5, 5)
   151	    ref = torch.nn.functional.batch_norm(net[0](x), net[1].running_mean, net[1].running_var, net[1].weight,
   152	                                         net[1].bias, False, 0.0, net[1].eps)
   153	    m.syncbn_to_bn(net)
   154	    assert isinstance(net[1], torch.nn.BatchNorm2d) and torch.equal(net(x), ref)
   155	
   156	
   157	# --------------------------------------------------------------------------- runner and parsing
   158	
   159	def test_collect_recorded_rows():
   160	    path = os.path.join(FIX, 'regions_hq_2images.jsonl')  # recorded with --device cpu --cpu_smoke --limit 2
   161	    with pytest.raises(ValueError, match='not reportable'):  # CPU smoke output is refused by default
   162	        OB.collect(path, 'satext_lv1', expected_stems=TWO)
   163	    rows, summary, info = OB.collect(path, 'satext_lv1', expected_stems=TWO, allow_smoke=True)
   164	    assert len(rows) == 3 and all(r['correct'] for r in rows) and summary['word_accuracy'] == 1.0
   165	    assert {'height_bin', 'length_bin', 'kind', 'level', 'fit_rms', 'fit_max', 'poor_fit'} <= set(rows[0])
   166	    assert info == {'device': 'cpu', 'reportable': False, 'limit': 2, 'n_processed_images': 2,
   167	                    'expected_stems': TWO, 'full_set': False}
   168	    assert OB.requested_stems('satext_lv1', 2) == TWO  # what the runner records for --limit 2 (coco order)
   169	
   170	
   171	TWO = ['sa_827563_crop_0', 'sa_827622_crop_0']
   172	
   173	
   174	def _write(tmp_path, lines, images=None, limit=2, reportable=False):
   175	    bad = tmp_path / 'r.jsonl'
   176	    bad.write_text(''.join(json.dumps(r) + '\n' for r in lines))
   177	    images = images if images is not None else sorted({r['stem'] for r in lines}) or ['sa_827563_crop_0']
   178	    (tmp_path / 'r.jsonl.images.json').write_text(json.dumps(
   179	        {'images': images, 'limit': limit, 'device': 'cpu' if not reportable else 'cuda', 'reportable': reportable}))
   180	    return str(bad)
   181	
   182	
   183	def test_collect_rejects_mismatch(tmp_path):
   184	    with open(os.path.join(FIX, 'regions_hq_2images.jsonl')) as f:
   185	        lines = [json.loads(x) for x in f]
   186	    c = lambda p, exp=TWO: OB.collect(p, 'satext_lv1', expected_stems=exp, allow_smoke=True)  # noqa: E731
   187	    with pytest.raises(ValueError, match='GT text'):
   188	        c(_write(tmp_path, [dict(r, gt_text='X') if i == 0 else r for i, r in enumerate(lines)]))
   189	    # an image the run was asked for but did not process (absent from manifest and rows)
   190	    with pytest.raises(ValueError, match='expected exactly 2'):
   191	        c(_write(tmp_path, lines[:2], images=['sa_827563_crop_0']))
   192	    with pytest.raises(ValueError, match='missing'):
   193	        c(_write(tmp_path, lines[1:], images=['sa_827563_crop_0', 'sa_827622_crop_0']))
   194	    with pytest.raises(ValueError, match='duplicate'):
   195	        c(_write(tmp_path, lines + lines[:1]))
   196	    a, b = lines[0], lines[1]  # two instances of one image: swap their polygons
   197	    with pytest.raises(ValueError, match='px from annotation'):
   198	        c(_write(tmp_path, [dict(a, polygon=b['polygon']), dict(b, polygon=a['polygon'])] + lines[2:]))
   199	    # an image in the manifest without rows (instances of a processed image missing)
   200	    with pytest.raises(ValueError, match='missing'):
   201	        c(_write(tmp_path, lines[:2], images=['sa_827563_crop_0', 'sa_827622_crop_0']))
   202	    # zero rows
   203	    with pytest.raises(ValueError, match='no rows'):
   204	        c(_write(tmp_path, [], images=['sa_827563_crop_0']))
   205	    # by default the expected set is the whole dataset, not what the output contains
   206	    with pytest.raises(ValueError, match='expected exactly 1000'):
   207	        c(_write(tmp_path, lines, limit=None), exp=None)
   208	    with pytest.raises(ValueError, match='expected exactly 2'):
   209	        c(_write(tmp_path, lines, images=['sa_827563_crop_0', 'sa_827622_crop_0', 'not_an_image']))
   210	    with pytest.raises(ValueError, match='outside'):
   211	        c(_write(tmp_path, lines), exp=['not_an_image'])
   212	
   213	
   214	def test_poor_fit_flag():
   215	    ok, _ = B.polygon_to_bezier(_poly(lambda u: (100 + 200 * u, 50.0), lambda u: (100 + 200 * u, 80.0)))
   216	    kink = np.asarray(_poly(lambda u: (100 + 200 * u, 50.0), lambda u: (100 + 200 * u, 80.0)))
   217	    kink[3, 1] -= 12  # one top point 12 px off a 30-px-high word: more than 10% of the height from any cubic
   218	    _, info = B.polygon_to_bezier(kink)
   219	    assert info['poor_fit'] and info['fit_max'] > 0.1 * 30
   220	    _, info_ok = B.polygon_to_bezier(_poly(lambda u: (100 + 200 * u, 50.0), lambda u: (100 + 200 * u, 80.0)))

exec
/bin/bash -lc 'review_dir=$(mktemp -d /tmp/loopedvosr-eb938b3.XXXXXX)
git archive eb938b3 | tar -x -C "$review_dir"
echo "$review_dir"' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
/tmp/loopedvosr-eb938b3.ASvE3O

exec
/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python - <<'PY'
import itertools
from looped_eval.ocr_abcnet import agreement
from looped_eval.ocr_analyze import compare_regions

reg = {'dataset':'satext_lv1','images_sha256':'h','limit':None,'reportable':True,
       'full_set':True,'expected_stems':['a','b'],
       'rows':[{'stem':'a','gt_idx':0,'pred':'OK','correct':True}]}
spot = {'spotter':'abcnet','dataset':'satext_lv1','images_sha256':'h','full_set':False,
        'expected_stems':['a'],
        'modes':{'e2e_none':{'instances':[{'stem':'a','gt_idx':0,'pred':'ok','correct':True,'outcome':'correct'}]}}}
try:
    agreement(reg, spot)
except Exception as e:
    print('R3_RG01_REPRO', type(e).__name__, str(e))
else:
    print('R3_RG01_REPRO UNEXPECTED_PASS')

cases = {
    'spot_missing_full_set': {k:v for k,v in spot.items() if k "'!= '"'full_set'},
    'spot_missing_expected': {k:v for k,v in dict(spot, full_set=True).items() if k "'!= '"'expected_stems'},
    'spot_null_expected': dict(spot, full_set=True, expected_stems=None),
    'limited_region': dict(reg, full_set=False),
    'different_sets': dict(spot, full_set=True, expected_stems=['a']),
}
for name, bad in cases.items():
    try:
        agreement(reg, bad)
    except Exception as e:
        print(name, 'REJECT', type(e).__name__, str(e))
    else:
        print(name, 'UNEXPECTED_PASS')

# Demonstrate the trust boundary: inconsistent hand-made metadata can claim a subset is full.
subreg = dict(reg, expected_stems=['a'])
subspot = dict(spot, full_set=True, expected_stems=['a'])
print('CLAIMED_FULL_SUBSET', agreement(subreg, subspot)['passed'])

row = {'stem':'sa_827563_crop_0','gt_idx':0,'correct':True,'pred':'x',
       'height_bin':'x','length_bin':'x','kind':'x','level':'lv1'}
u = {'dataset':'satext_lv1','seed':0,'n_steps':1,'color_fix':None,'n_loops':1,'identity':['w','a']}
a = {'recogniser':'abcnet_v2_gt_regions','dataset':'satext_lv1','reportable':True,'linked':True,
     'unit':u,'expected_stems':['sa_827563_crop_0'],'full_set':False,'rows':[row],'images_sha256':'a'}
b = {**a,'unit':{**u,'n_loops':4},'images_sha256':'b'}
noid = {**a,'unit':{**u,'identity':None},'images_sha256':'noid'}
failures = 0
for side in (0,1):
    for same_checkpoint, allow_unverified, allow_unlinked in itertools.product((False,True), repeat=3):
        args = (noid,b) if side == 0 else (a,{**noid,'unit':{**noid['unit'],'n_loops':4}})
        try:
            compare_regions(*args, n_boot=1, same_checkpoint=same_checkpoint,
                            allow_unverified=allow_unverified, allow_unlinked=allow_unlinked)
        except ValueError as e:
            if 'no checkpoint identity' not in str(e):
                print('RG05_WRONG_ERROR', side, same_checkpoint, allow_unverified, allow_unlinked, e)
                failures += 1
        else:
            print('RG05_UNEXPECTED_PASS', side, same_checkpoint, allow_unverified, allow_unlinked)
            failures += 1
print('RG05_OVERRIDE_MATRIX_FAILURES', failures)
PY" in /tmp/loopedvosr-eb938b3.ASvE3O
 exited 1 in 636ms:
Traceback (most recent call last):
  File "<stdin>", line 2, in <module>
  File "/tmp/loopedvosr-eb938b3.ASvE3O/looped_eval/ocr_abcnet.py", line 37, in <module>
    from looped_eval.ocr_regions import score_row, summarize
  File "/tmp/loopedvosr-eb938b3.ASvE3O/looped_eval/ocr_regions.py", line 16, in <module>
    from looped_eval.text_regions import instances_for
  File "/tmp/loopedvosr-eb938b3.ASvE3O/looped_eval/text_regions.py", line 12, in <module>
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
FileNotFoundError: [Errno 2] No usable temporary directory found in ['/tmp', '/var/tmp', '/usr/tmp', '/tmp/loopedvosr-eb938b3.ASvE3O']

exec
/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python - <<'PY'
import itertools
from looped_eval.ocr_abcnet import agreement
from looped_eval.ocr_analyze import compare_regions

reg = {'dataset':'satext_lv1','images_sha256':'h','limit':None,'reportable':True,
       'full_set':True,'expected_stems':['a','b'],
       'rows':[{'stem':'a','gt_idx':0,'pred':'OK','correct':True}]}
spot = {'spotter':'abcnet','dataset':'satext_lv1','images_sha256':'h','full_set':False,
        'expected_stems':['a'],
        'modes':{'e2e_none':{'instances':[{'stem':'a','gt_idx':0,'pred':'ok','correct':True,'outcome':'correct'}]}}}
try:
    agreement(reg, spot)
except Exception as e:
    print('R3_RG01_REPRO', type(e).__name__, str(e))
else:
    print('R3_RG01_REPRO UNEXPECTED_PASS')

cases = {
    'spot_missing_full_set': {k:v for k,v in spot.items() if k "'!= '"'full_set'},
    'spot_missing_expected': {k:v for k,v in dict(spot, full_set=True).items() if k "'!= '"'expected_stems'},
    'spot_null_expected': dict(spot, full_set=True, expected_stems=None),
    'limited_region': dict(reg, full_set=False),
    'different_sets': dict(spot, full_set=True, expected_stems=['a']),
}
for name, bad in cases.items():
    try:
        agreement(reg, bad)
    except Exception as e:
        print(name, 'REJECT', type(e).__name__, str(e))
    else:
        print(name, 'UNEXPECTED_PASS')

subreg = dict(reg, expected_stems=['a'])
subspot = dict(spot, full_set=True, expected_stems=['a'])
print('CLAIMED_FULL_SUBSET', agreement(subreg, subspot)['passed'])

row = {'stem':'sa_827563_crop_0','gt_idx':0,'correct':True,'pred':'x',
       'height_bin':'x','length_bin':'x','kind':'x','level':'lv1'}
u = {'dataset':'satext_lv1','seed':0,'n_steps':1,'color_fix':None,'n_loops':1,'identity':['w','a']}
a = {'recogniser':'abcnet_v2_gt_regions','dataset':'satext_lv1','reportable':True,'linked':True,
     'unit':u,'expected_stems':['sa_827563_crop_0'],'full_set':False,'rows':[row],'images_sha256':'a'}
b = {**a,'unit':{**u,'n_loops':4},'images_sha256':'b'}
noid = {**a,'unit':{**u,'identity':None},'images_sha256':'noid'}
failures = 0
for side in (0,1):
    for same_checkpoint, allow_unverified, allow_unlinked in itertools.product((False,True), repeat=3):
        args = (noid,b) if side == 0 else (a,{**noid,'unit':{**noid['unit'],'n_loops':4}})
        try:
            compare_regions(*args, n_boot=1, same_checkpoint=same_checkpoint,
                            allow_unverified=allow_unverified, allow_unlinked=allow_unlinked)
        except ValueError as e:
            if 'no checkpoint identity' not in str(e):
                print('RG05_WRONG_ERROR', side, same_checkpoint, allow_unverified, allow_unlinked, e)
                failures += 1
        else:
            print('RG05_UNEXPECTED_PASS', side, same_checkpoint, allow_unverified, allow_unlinked)
            failures += 1
print('RG05_OVERRIDE_MATRIX_FAILURES', failures)
PY" in /tmp/loopedvosr-eb938b3.ASvE3O
 succeeded in 1180ms:
R3_RG01_REPRO ValueError agreement needs the full image set on both sides; the spotting run is limited or does not record its image set
spot_missing_full_set REJECT ValueError agreement needs the full image set on both sides; the spotting run is limited or does not record its image set
spot_missing_expected REJECT ValueError agreement needs the full image set on both sides; the spotting run is limited or does not record its image set
spot_null_expected REJECT ValueError agreement needs the full image set on both sides; the spotting run is limited or does not record its image set
limited_region REJECT KeyError 'spotter'
different_sets REJECT ValueError region and spotting runs cover different image sets
CLAIMED_FULL_SUBSET True
RG05_OVERRIDE_MATRIX_FAILURES 0

exec
/bin/bash -lc "mkdir -p /tmp/loopedvosr-eb938b3.ASvE3O/.real/abcnet_sa
ln -s /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/v1_baseline/log.txt /tmp/loopedvosr-eb938b3.ASvE3O/.real/abcnet_sa/run.log
ln -s /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/v1_baseline /tmp/loopedvosr-eb938b3.ASvE3O/.real/abcnet_sa/details
PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python - <<'PY'
from looped_eval.ocr_tair import all_stems, collect
r = collect('.real/abcnet_sa', 'abcnet', 'satext_lv1', False)
print('full_set', r['full_set'])
print('expected_stems', len(r['expected_stems']))
print('canonical_equal', r['expected_stems'] == all_stems('satext_lv1'))
print('protocol', r['protocol'])
for mode, v in r['modes'].items():
    print(mode, 'per_image', len(v['per_image']), 'instances', len(v['instances']), 'restricted', v['restricted']['e2e'])
PY" in /tmp/loopedvosr-eb938b3.ASvE3O
 succeeded in 1733ms:
full_set True
expected_stems 1000
canonical_equal True
protocol {'det': {'precision': 0.8134, 'recall': 0.6265, 'hmean': 0.7078}, 'e2e_none': {'precision': 0.3808, 'recall': 0.2933, 'hmean': 0.3314}, 'e2e_full': {'precision': 0.4597, 'recall': 0.354, 'hmean': 0.4}}
e2e_none per_image 1000 instances 2206 restricted {'precision': 0.38081224249558565, 'recall': 0.2932910244786945, 'hmean': 0.33137003841229196}
e2e_full per_image 1000 instances 2206 restricted {'precision': 0.45968216597998823, 'recall': 0.3540344514959202, 'hmean': 0.39999999999999997}

codex
The original RG-01 and RG-05 reproductions are now rejected, and the full ABCNet replay records the canonical 1,000 stems with `full_set: true` while reproducing its logged scores. I’m running the exact-commit evaluation suite next; afterward I’ll resolve whether the synthetic “claimed-full subset” is merely forged metadata or a producer-reachable defect.
exec
/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TORCHDYNAMO_DISABLE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider --basetemp /tmp/loopedvosr-eb938b3.ASvE3O/.pytest_tmp tests/test_eval_core.py tests/test_eval_mech.py tests/test_eval_ocr.py tests/test_eval_abcnet.py' in /tmp/loopedvosr-eb938b3.ASvE3O
exec
/bin/bash -lc "git grep -n \"weights_sha256\\|args_json_sha256\\|manifest =\\|manifest=\" eb938b3 -- eval_looped.py looped_eval tests/test_eval_core.py | head -n 120
git show eb938b3:eval_looped.py | nl -ba | sed -n '720,900p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
eb938b3:eval_looped.py:67:COMPARED = ['weights_sha256', 'args_json_sha256', 'dataset', 'pairs_sha256', 'n_images', 'scale',
eb938b3:eval_looped.py:83:        'weights': os.path.realpath(weight_path), 'weights_sha256': file_sha256(weight_path),
eb938b3:eval_looped.py:84:        'args_json': os.path.realpath(args_json), 'args_json_sha256': file_sha256(args_json),
eb938b3:looped_eval/analyze.py:13:Checkpoint identity: every side of a comparison must have ONE (weights_sha256, args_json_sha256)
eb938b3:looped_eval/analyze.py:56:    """(weights_sha256, args_json_sha256) of a unit, or None without a manifest."""
eb938b3:looped_eval/analyze.py:58:    return (m['weights_sha256'], m['args_json_sha256']) if m else None
eb938b3:looped_eval/ocr_tair.py:213:            'identity': [m['weights_sha256'], m['args_json_sha256']] if m else None,
eb938b3:tests/test_eval_core.py:263:    with pytest.raises(SystemExit, match='different manifest.*args_json_sha256'):

exec
/bin/bash -lc "git show eb938b3:eval_looped.py | nl -ba | sed -n '45,115p'
git show eb938b3:eval_looped.py | wc -l
git grep -n \"manifest\" eb938b3 -- eval_looped.py | head -n 80" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
385
eb938b3:eval_looped.py:5:  <out_dir>/<tag>/<dataset>/<unit>.summary.json  means + cost + manifest (written last = done marker)
eb938b3:eval_looped.py:6:Both are written atomically. A unit whose summary exists is skipped only if its manifest (weights
eb938b3:eval_looped.py:8:size and save_images; see COMPARED) equals the current one; any mismatch is an error. Summaries without a manifest (written before manifests
eb938b3:eval_looped.py:70:# Value assumed for a compared key that an older manifest does not have.
eb938b3:eval_looped.py:72:# 'diagnostics' in the manifest: False, or the version of the diagnostic record set. Version 1
eb938b3:eval_looped.py:79:def unit_manifest(a, weight_path, args_json, dataset, pairs, scale, seed, n_steps, n_loops, cf):
eb938b3:eval_looped.py:82:        'manifest_version': MANIFEST_VERSION,
eb938b3:eval_looped.py:100:def unit_done(out_base, name, manifest, accept_legacy=False):
eb938b3:eval_looped.py:101:    """False if not finished; True if finished with this manifest; raises on any mismatch."""
eb938b3:eval_looped.py:107:    old = summary.get('manifest')
eb938b3:eval_looped.py:110:            raise SystemExit(f'{path}: finished unit is legacy (no manifest); pass --accept_legacy '
eb938b3:eval_looped.py:112:        print(f'skip legacy unit (no manifest): {path}')
eb938b3:eval_looped.py:115:    if 'manifest_version' not in old:  # version 1 (2026-12-11 ~20:25-20:45): no batch/save keys
eb938b3:eval_looped.py:117:            raise SystemExit(f'{path}: finished unit has a version-1 manifest (save_images not '
eb938b3:eval_looped.py:122:    diff = [k for k in keys if old.get(k, MANIFEST_DEFAULTS.get(k)) != manifest.get(k)]
eb938b3:eval_looped.py:124:        raise SystemExit(f'{path}: finished unit has a different manifest for {diff}; '
eb938b3:eval_looped.py:241:                   help='skip finished units that have no manifest instead of failing')
eb938b3:eval_looped.py:259:def run_config(pipe, metrics, a, tag, dataset, pairs, scale, seed, n_steps, n_loops, cfs, manifests):
eb938b3:eval_looped.py:326:            'torch': torch.__version__, 'manifest': manifests[cf],
eb938b3:eval_looped.py:365:                    manifests = {cf: unit_manifest(a, weight_path, args_json, dataset, pairs, scale,
eb938b3:eval_looped.py:369:                                            manifests[cf], a.accept_legacy)]
eb938b3:eval_looped.py:381:                               manifests)

codex
The suite is still running cleanly. Static review also confirms checkpoint identities come from two SHA-256 values produced by `eval_looped.py`, so the new truthiness check is not excluding any identity shape emitted by the current producer.
 succeeded in 174957ms:
........................................................................ [ 61%]
..............................................                           [100%]
118 passed in 173.93s (0:02:53)

exec
/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python - <<'PY'
from looped_eval.ocr_abcnet import agreement
from looped_eval.ocr_tair import collect
spot = collect('.real/abcnet_sa', 'abcnet', 'satext_lv1', False)
spot['images_sha256'] = 'replay'
inst = spot['modes']['e2e_none']['instances']
region = {
    'dataset': spot['dataset'], 'images_sha256': 'replay', 'limit': None, 'reportable': True,
    'full_set': True, 'expected_stems': spot['expected_stems'],
    'rows': [{'stem': i['stem'], 'gt_idx': i['gt_idx'], 'pred': i['pred'], 'correct': i['correct']} for i in inst],
}
a = agreement(region, spot)
print('agreement_accepts_current_full_parser_result', a['passed'])
print('n_spotting_matched', a['n_spotting_matched'], 'n_compared', a['n_compared'])
PY" in /tmp/loopedvosr-eb938b3.ASvE3O
 succeeded in 1535ms:
agreement_accepts_current_full_parser_result True
n_spotting_matched 1382 n_compared 1382

exec
/bin/bash -lc 'rm -rf /tmp/loopedvosr-eb938b3.ASvE3O' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
codex
Reviewed commit `eb938b3` from its committed snapshot, independently of the working tree.

### RG-01 — RESOLVED

At [ocr_abcnet.py:118](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_abcnet.py:118), `agreement()` now requires both inputs to have truthy `full_set` and non-null `expected_stems`; lines 126–127 require equal recorded stem sets. The existing all-matched-instance coverage check remains at lines 131–135.

The round-3 limited-spotting reproduction now raises. Missing `full_set`, missing/null `expected_stems`, limited region output, and unequal sets are also rejected.

The current spotting parser derives these fields from the canonical dataset set at [ocr_tair.py:135](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_tair.py:135). Replaying the real full ABCNet SA-Text output produced:

- `full_set: true`
- 1,000 `expected_stems`, exactly equal to the canonical set
- 1,000 per-image records and 2,206 instances in both modes
- The same recomputed hmeans as before: `0.331370…` and `0.400000`

That real parser result passed the stricter guard with all 1,382 matched instances represented. No producer-reachable subset escape remains. A pass on a subset required manually falsifying both result files’ derived `full_set` metadata.

### RG-05 — RESOLVED

At [ocr_analyze.py:146](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_analyze.py:146), `compare_regions()` checks both inputs and rejects a missing or false checkpoint identity at lines 151–154. This happens before `check_pairing()` and is independent of every override.

I reran the identity-less reproduction with the unidentified result on either side across all combinations of:

- `same_checkpoint`
- `allow_unverified`
- `allow_unlinked`

All 16 cases raised the intended error; none entered region comparison.

### Regressions

None found.

- Exact-commit evaluation suite: **118 passed**.
- Legitimate full spotting output remains accepted.
- Current checkpoint identities are nonempty pairs of SHA-256 values, so the new guard does not reject producer-generated identities.
- `git diff --check` passed.

### New issues

None at BLOCKER or MAJOR severity.

G2X-R4-VERDICT-P3G9: PASS
tokens used
65,448
Reviewed commit `eb938b3` from its committed snapshot, independently of the working tree.

### RG-01 — RESOLVED

At [ocr_abcnet.py:118](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_abcnet.py:118), `agreement()` now requires both inputs to have truthy `full_set` and non-null `expected_stems`; lines 126–127 require equal recorded stem sets. The existing all-matched-instance coverage check remains at lines 131–135.

The round-3 limited-spotting reproduction now raises. Missing `full_set`, missing/null `expected_stems`, limited region output, and unequal sets are also rejected.

The current spotting parser derives these fields from the canonical dataset set at [ocr_tair.py:135](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_tair.py:135). Replaying the real full ABCNet SA-Text output produced:

- `full_set: true`
- 1,000 `expected_stems`, exactly equal to the canonical set
- 1,000 per-image records and 2,206 instances in both modes
- The same recomputed hmeans as before: `0.331370…` and `0.400000`

That real parser result passed the stricter guard with all 1,382 matched instances represented. No producer-reachable subset escape remains. A pass on a subset required manually falsifying both result files’ derived `full_set` metadata.

### RG-05 — RESOLVED

At [ocr_analyze.py:146](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/ocr_analyze.py:146), `compare_regions()` checks both inputs and rejects a missing or false checkpoint identity at lines 151–154. This happens before `check_pairing()` and is independent of every override.

I reran the identity-less reproduction with the unidentified result on either side across all combinations of:

- `same_checkpoint`
- `allow_unverified`
- `allow_unlinked`

All 16 cases raised the intended error; none entered region comparison.

### Regressions

None found.

- Exact-commit evaluation suite: **118 passed**.
- Legitimate full spotting output remains accepted.
- Current checkpoint identities are nonempty pairs of SHA-256 values, so the new guard does not reject producer-generated identities.
- `git diff --check` passed.

### New issues

None at BLOCKER or MAJOR severity.

G2X-R4-VERDICT-P3G9: PASS
