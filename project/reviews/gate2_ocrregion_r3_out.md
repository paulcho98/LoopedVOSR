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
+    rows, summary = collect(os.path.join(out_dir, 'regions.jsonl'), dataset)
+    res = {'recogniser': 'abcnet_v2_gt_regions', 'dataset': dataset, 'limit': limit, 'summary': summary,
+           'rows': rows, 'unit': unit, 'images': os.path.realpath(image_dir),
+           'images_sha256': image_dir_fingerprint(image_dir, names), 'command': cmd,
+           'wall_seconds': time.time() - t0}
+    tmp = os.path.join(out_dir, 'result.json.tmp')
+    with open(tmp, 'w') as f:
+        json.dump(res, f, indent=1, allow_nan=False, ensure_ascii=False)
+    os.replace(tmp, os.path.join(out_dir, 'result.json'))
+    return res
+
+
+def main(argv=None):
+    p = argparse.ArgumentParser(description='ABCNet v2 recognition inside ground-truth regions')
+    p.add_argument('--images', required=True)
+    p.add_argument('--dataset', required=True, choices=sorted(TAIR_DATASETS))
+    p.add_argument('--out', required=True)
+    p.add_argument('--gpu', required=True)
+    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
+    p.add_argument('--limit', type=int, default=None)
+    p.add_argument('--agreement_with', default=None, help='result.json of an ABCNet v2 spotting run on the same images')
+    a = p.parse_args(argv)
+    res = run(a.dataset, a.images, a.out, a.gpu, a.device, a.limit)
+    print(json.dumps(res['summary'], indent=1))
+    if a.agreement_with:
+        with open(a.agreement_with) as f:
+            ag = agreement(res, json.load(f))
+        print(json.dumps(ag, indent=1))
+        with open(os.path.join(a.out, 'agreement.json'), 'w') as f:
+            json.dump(ag, f, indent=1)
+
+
+if __name__ == '__main__':
+    main()
diff --git a/looped_eval/ocr_regions.py b/looped_eval/ocr_regions.py
index a0fce06..05c561a 100644
--- a/looped_eval/ocr_regions.py
+++ b/looped_eval/ocr_regions.py
@@ -60,15 +60,18 @@ def region_ocr(images, dataset, recognise, batch=64, include_out_of_charset=Fals
         out = recognise(crops)
         assert len(out) == len(crops), 'recogniser returned a different number of results'
         preds.extend(out)
-    rows = []
-    for (stem, i, t), (text, conf) in zip(jobs, preds):
-        st = strata(t, dataset)
-        scored = st['in_charset'] or include_out_of_charset
-        rows.append({'stem': stem, 'gt_idx': i, 'gt_text': t['text'], 'gt_norm': normalize(t['text']),
-                     'pred': text, 'pred_norm': normalize(text), 'confidence': float(conf),
-                     'correct': bool(word_correct(t['text'], text)) if scored else None,
-                     'cer': cer(t['text'], text) if scored else None, **st})
-    return rows
+    return [score_row(stem, i, t, text, conf, dataset, include_out_of_charset)
+            for (stem, i, t), (text, conf) in zip(jobs, preds)]
+
+
+def score_row(stem, gt_idx, instance, pred, conf, dataset, include_out_of_charset=False):
+    """One per-instance row (the format ocr_analyze consumes) from a ground-truth instance and a prediction."""
+    st = strata(instance, dataset)
+    scored = st['in_charset'] or include_out_of_charset
+    return {'stem': stem, 'gt_idx': gt_idx, 'gt_text': instance['text'], 'gt_norm': normalize(instance['text']),
+            'pred': pred, 'pred_norm': normalize(pred), 'confidence': float(conf),
+            'correct': bool(word_correct(instance['text'], pred)) if scored else None,
+            'cer': cer(instance['text'], pred) if scored else None, **st}
 
 
 def summarize(rows):
diff --git a/looped_eval/tair/abcnet_regions.py b/looped_eval/tair/abcnet_regions.py
new file mode 100644
index 0000000..553347b
--- /dev/null
+++ b/looped_eval/tair/abcnet_regions.py
@@ -0,0 +1,171 @@
+"""ABCNet v2's own recogniser driven by ground-truth text regions (runs INSIDE the abcnet_tair env).
+
+Started like launch.py: `<abcnet_tair python> -I abcnet_regions.py ...` from a private working directory,
+with the same process-local path translation and no bytecode. Steps:
+  1. Build the protocol's model from its config and checkpoint (their tools/train_net.py: setup,
+     Trainer.build_model, AdetCheckpointer), eval mode.
+  2. Read the exported images through the protocol's own test loader (Trainer.build_test_loader on the
+     runtime-registered dataset), so the images reach the network exactly as in the protocol:
+     detectron2 DatasetMapper(is_train=False), BGR, ResizeShortestEdge(MIN_SIZE_TEST=1000,
+     MAX_SIZE_TEST=1824) from configs/BAText/Base-BAText.yaml -> 512 x 512 becomes 1000 x 1000;
+     model.preprocess_image normalises and pads bottom/right to the backbone's size divisibility
+     (ImageList.from_tensors), which does not move coordinates.
+  3. For each ground-truth instance (our annotation file, instance i = protocol gt_idx i), fit the
+     Bezier control points (bezier.py), scale them by (input width / 512, input height / 512) taken
+     from the loaded tensor, and pass them as the proposals' `top_feat`.
+  4. Run model.backbone and model.roi_heads (TextHead.forward, inference branch: coordconv mask head,
+     BezierAlign pooler, tower, attention recogniser) with those proposals.
+  5. Decode each instance's `recs` with the protocol's own TextEvaluator.decode (96-character set,
+     index 95 -> '口', 96 = end/pad skipped, the whole 25-step sequence kept, exactly as in the
+     protocol's text_results.json; the ABCNet v2 evaluator does not strip non-ASCII).
+     Confidence: the protocol has none for a given region (its score is the detector's). We record
+     the geometric mean of the decoder's per-step max probability over the steps up to and including
+     the first end token (log-probabilities captured by a forward hook on the attention decoder).
+Writes one JSON line per instance: stem, gt_idx, gt_text, pred, confidence, rec (indices), bezier
+(network-input coordinates), fit_rms, vertical, reversed.
+Python 3.8 compatible.
+"""

exec
/bin/bash -lc 'git log --oneline -6' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
1624b24 Region recogniser review round 1 and OCR completeness: full expected image set, strict agreement check, CPU smoke-only
6d6e49b OCR review round 1: corpus CER, export hash linkage, pairing checks, lexicon validity, provenance, instance validation
e234947 Add recognition inside ground-truth text regions with ABCNet v2's recogniser
234ad87 loop_grad_passes review round 1: diagnostic head with grad on carry passes, reject bool, legacy reference test
f3dab74 analyze: known checkpoint identities must agree even with the unverified override
47611d5 Add OCR secondary evaluation: TAIR spotting protocol runner, image export, parsing and analysis

exec
/bin/bash -lc "sed -n '1,260p' project/reviews/gate2_ocr_r2_out.md" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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

exec
/bin/bash -lc 'git status --short --branch' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
## looped...origin/main [ahead 6]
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
?? project/reviews/gate2_region_r1_out.md
?? project/reviews/gate2_region_r1_prompt.md

exec
/bin/bash -lc 'tail -n 180 project/reviews/gate2_ocr_r2_out.md' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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

exec
/bin/bash -lc 'git diff --name-only 1624b24''^ 1624b24 -- eval_looped.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
exec
/bin/bash -lc 'tail -n 240 project/reviews/gate2_region_r1_out.md' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   199	    py = f'{O.CONDA}/abcnet_tair/bin/python'
   200	    if not os.path.isfile(py):
   201	        pytest.skip('abcnet_tair not present')
   202	    for f in (OB.SCRIPT, os.path.join(os.path.dirname(OB.SCRIPT), 'bezier.py')):
   203	        r = subprocess.run([py, '-I', '-c', 'import ast,sys; ast.parse(open(sys.argv[1]).read())', f],
   204	                           capture_output=True, text=True)
   205	        assert r.returncode == 0, r.stderr

exec
/bin/bash -lc 'rm -rf /tmp/loopedvosr_e234947_review_root' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
exec
/bin/bash -lc "nl -ba adet/config/defaults.py | sed -n '90,116p'; git -C /mnt/sde/hyunbin/LoopedVOSR/VOSR show e234947:looped_eval/tair/bezier.py | nl -ba | sed -n '34,82p'" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
    90	
    91	# Options: FrozenBN, GN, "SyncBN", "BN"
    92	_C.MODEL.DLA.NORM = "FrozenBN"
    93	
    94	# ---------------------------------------------------------------------------- #
    95	# BAText Options
    96	# ---------------------------------------------------------------------------- #
    97	_C.MODEL.BATEXT = CN()
    98	_C.MODEL.BATEXT.VOC_SIZE = 96
    99	_C.MODEL.BATEXT.NUM_CHARS = 25
   100	_C.MODEL.BATEXT.POOLER_RESOLUTION = (8, 32)
   101	_C.MODEL.BATEXT.IN_FEATURES = ["p2", "p3", "p4"]
   102	_C.MODEL.BATEXT.POOLER_SCALES = (0.25, 0.125, 0.0625)
   103	_C.MODEL.BATEXT.SAMPLING_RATIO = 1
   104	_C.MODEL.BATEXT.CONV_DIM = 256
   105	_C.MODEL.BATEXT.NUM_CONV = 2
   106	_C.MODEL.BATEXT.RECOGNITION_LOSS = "ctc"
   107	_C.MODEL.BATEXT.RECOGNIZER = "attn"
   108	_C.MODEL.BATEXT.CANONICAL_SIZE = 96  # largest min_size for level 3 (stride=8)
   109	_C.MODEL.BATEXT.USE_COORDCONV = False
   110	_C.MODEL.BATEXT.USE_AET = False
   111	_C.MODEL.BATEXT.EVAL_TYPE = 3 # 1: G; 2: W; 3: S
   112	_C.MODEL.BATEXT.CUSTOM_DICT = "" # Path to the class file.
   113	
   114	# ---------------------------------------------------------------------------- #
   115	# BlendMask Options
   116	# ---------------------------------------------------------------------------- #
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
    63	    if p.shape != (16, 2):
    64	        raise ValueError(f'expected a 16-point polygon, got {p.shape}')
    65	    reversed_ = signed_area(p) < 0
    66	    if reversed_:
    67	        p = p[::-1]
    68	    top, bottom = p[:8], p[8:]
    69	    (ct, tt), (cb, tb) = fit_cubic(top), fit_cubic(bottom)
    70	    res = np.concatenate([eval_cubic(ct, tt) - top, eval_cubic(cb, tb) - bottom])
    71	    chord = top[-1] - top[0]
    72	    info = {'reversed': bool(reversed_), 'fit_rms': float(np.sqrt((res ** 2).sum(1).mean())),
    73	            'vertical': bool(abs(chord[1]) > abs(chord[0]))}
    74	    return np.concatenate([ct, cb]).reshape(16), info
    75	
    76	
    77	def scale_bezier(bezier, sx, sy):
    78	    """Map control points from image coordinates to the network input (test-time resize factors)."""
    79	    b = np.asarray(bezier, dtype=np.float64).reshape(8, 2).copy()
    80	    b[:, 0] *= sx
    81	    b[:, 1] *= sy
    82	    return b.reshape(16)

codex
Reviewed commit `e234947` against parent `234ad87`. Verdict: one blocker and five major findings.

## Findings

### RG-01 — BLOCKER — Agreement silently evaluates only the intersection of instances

Evidence: `looped_eval/ocr_abcnet.py:79-83` filters matched spotting instances through `if key in reg` without requiring every matched instance to be present. The same command permits `--limit` alongside `--agreement_with` at `looped_eval/ocr_abcnet.py:131-139`, while `images_sha256` still fingerprints the full directory at `looped_eval/ocr_abcnet.py:114-117`.

Failure scenario: run region recognition with `--limit 2` against a full spotting result. Only the three easy fixture instances may be compared, all remaining matched instances are silently discarded, the full-directory fingerprint still agrees, and `passed` can be true.

Smallest fix: reject agreement for limited results and require the region key set to contain every matched spotting key; assert `len(pairs) == len(matched)` and report both counts.

### RG-02 — MAJOR — A failed agreement check does not fail integration

Evidence: `looped_eval/ocr_abcnet.py:137-142` prints and writes the agreement object but never examines `ag['passed']` or exits nonzero. This contradicts the failure behavior documented at `looped_eval/ocr_abcnet.py:14-18`.

Failure scenario: both thresholds fail, `agreement.json` records `"passed": false`, but the command exits successfully and an orchestration script treats the integration as accepted.

Smallest fix: write the diagnostic file, then raise `SystemExit` with a nonzero status when `passed` is false.

### RG-03 — MAJOR — “Case-insensitive exact” agreement uses a materially looser comparator

Evidence: `looped_eval/ocr_abcnet.py:84` calls `normalize`; `looped_eval/ocr_common.py:23-29` additionally applies NFKC, strips whitespace, and repeatedly removes leading/trailing special characters.

Failure scenario: spotting predicts `WORD!` and the region reader predicts `WORD`. These are counted as agreeing. With 79 genuinely equal pairs plus one such punctuation mismatch, the implementation reports 0.80 and passes although case-insensitive exact agreement is 0.79.

Smallest fix: compare only case-folded strings, without punctuation or whitespace removal. If the broader project normalization is intended, document and pre-register that comparator explicitly.

### RG-04 — MAJOR — Coverage validation passes vacuously when complete images are absent

Evidence: `looped_eval/ocr_abcnet.py:54-57` derives the expected stems from the output itself. The coverage comparison at `looped_eval/ocr_abcnet.py:66-67` therefore checks only images already represented. An empty JSONL produces two empty lists and passes. The child also has no nonzero-image assertion at `looped_eval/tair/abcnet_regions.py:131-167`.

Failure scenario: a shortened loader omits one or more images, or yields zero images while exiting successfully. `collect` accepts the output and writes a result whose summary covers only the surviving subset.

Smallest fix: supply the expected stem set independently from `expected_files`; for a full run require every expected image and instance exactly once. For a limited run, have the child emit an explicit processed-image manifest and validate against it. Always reject zero rows.

### RG-05 — MAJOR — Results are allowed without checkpoint/unit attribution

Evidence: `looped_eval/ocr_abcnet.py:101-103` rejects only a dataset mismatch when `unit_of` returns a unit; `None` or a unit with `identity=None` is accepted. The normal result is then written with that missing identity at `looped_eval/ocr_abcnet.py:114-117`.

Failure scenario: an arbitrary directory containing the expected filenames produces a normal-looking result with no restoration checkpoint, seed, or pass-count attribution. Its rows can still enter region comparisons.

Smallest fix: require a linked unit with a non-null identity by default. Permit unlinked input only behind an explicit smoke/debug option and mark such results ineligible for comparisons.

### RG-06 — MAJOR — CPU mode is not geometrically equivalent to the protocol’s GPU path

Evidence: CPU is a supported report-producing mode at `looped_eval/ocr_abcnet.py:107,131` and executes the same head at `looped_eval/tair/abcnet_regions.py:118-119,147`. However, in the external ABCNet checkout, `BezierAlign_cpu.cpp:57-64,168` never applies the aligned `-0.5` coordinate shift, whereas `BezierAlign_cuda.cu:126-134` does. `BezierAlign` defaults to `aligned=True`.

This is independent of SyncBatchNorm: the BN replacement itself is exact in evaluation mode.

Failure scenario: CPU crops are shifted relative to the protocol by 0.5 feature pixels—2, 4, or 8 resized-input pixels on p2, p3, or p4. Small text near a boundary can consequently receive a different per-instance prediction. The recorded CPU fixture is not evidence for GPU geometry.

Smallest fix: make CPU mode explicitly smoke-only and prevent it from producing reportable results, or correct and rebuild ABCNet’s CPU BezierAlign to match the CUDA aligned path.

## Verified correct

- ABCNet’s CPU and CUDA source both interpret controls as top 0→3 and stored bottom 7→4, with alternating `(x, y)` coordinates; the commit supplies that order.
- All 2,206 SA-Text and 1,857 Real-Text annotations are 16×2, positive-orientation polygons. Their polygon and instance order matches the COCO registrations, and their texts/order match the protocol GT zips exactly.
- Scaling uses the actual mapper tensor dimensions relative to the original 512×512 dimensions. Model padding is bottom/right and does not translate coordinates.
- `USE_AET=True` training explicitly presents the recogniser with ground-truth Beziers as well as detector proposals, so ground-truth proposals are supported by the training branch.
- Feature selection, Bezier height-based pyramid assignment, CoordConv, tower, attention head, and multi-proposal ordering follow the normal inference path.
- The hook captures the attention module’s log-softmax output. The asserted argmax matches `recs`, and confidence implements the stated geometric mean through the first EOS.
- `TextEvaluator.decode` uses the expected 95 printable labels, index 95 as `口`, and skips index 96 across all 25 steps.
- The SyncBatchNorm-to-BatchNorm2d replacement copies parameters and running buffers and is exact in evaluation mode; it is activated only for CPU.
- The author’s residual statistics reproduce: median approximately 0.07 px and p99 below 2 px for both datasets. Dense sampling found no fitted top/bottom crossings. The worst pointwise deviation was nevertheless 22.6 px, which remains visible through the recorded RMS but is not guarded.
- The isolated launcher disables bytecode, imports ABCNet from the requested checkout, writes model setup/output under the run directory, and applies stale-path translation only in-process.
- The exact commit-pinned test file passed: 14 tests passed. The temporary archive was removed afterward.

## Not verified without a GPU

No CUDA model inference was executed. Therefore I could not verify actual CUDA extension loading, numerical GPU outputs, memory behavior for the largest per-image proposal batches, or either agreement threshold on a full run. The CUDA control-point order was verified from source only; the CPU fixtures cannot substitute because of RG-06.

G2R-R1-VERDICT-L7Q4: FINDINGS
tokens used
163,085
Reviewed commit `e234947` against parent `234ad87`. Verdict: one blocker and five major findings.

## Findings

### RG-01 — BLOCKER — Agreement silently evaluates only the intersection of instances

Evidence: `looped_eval/ocr_abcnet.py:79-83` filters matched spotting instances through `if key in reg` without requiring every matched instance to be present. The same command permits `--limit` alongside `--agreement_with` at `looped_eval/ocr_abcnet.py:131-139`, while `images_sha256` still fingerprints the full directory at `looped_eval/ocr_abcnet.py:114-117`.

Failure scenario: run region recognition with `--limit 2` against a full spotting result. Only the three easy fixture instances may be compared, all remaining matched instances are silently discarded, the full-directory fingerprint still agrees, and `passed` can be true.

Smallest fix: reject agreement for limited results and require the region key set to contain every matched spotting key; assert `len(pairs) == len(matched)` and report both counts.

### RG-02 — MAJOR — A failed agreement check does not fail integration

Evidence: `looped_eval/ocr_abcnet.py:137-142` prints and writes the agreement object but never examines `ag['passed']` or exits nonzero. This contradicts the failure behavior documented at `looped_eval/ocr_abcnet.py:14-18`.

Failure scenario: both thresholds fail, `agreement.json` records `"passed": false`, but the command exits successfully and an orchestration script treats the integration as accepted.

Smallest fix: write the diagnostic file, then raise `SystemExit` with a nonzero status when `passed` is false.

### RG-03 — MAJOR — “Case-insensitive exact” agreement uses a materially looser comparator

Evidence: `looped_eval/ocr_abcnet.py:84` calls `normalize`; `looped_eval/ocr_common.py:23-29` additionally applies NFKC, strips whitespace, and repeatedly removes leading/trailing special characters.

Failure scenario: spotting predicts `WORD!` and the region reader predicts `WORD`. These are counted as agreeing. With 79 genuinely equal pairs plus one such punctuation mismatch, the implementation reports 0.80 and passes although case-insensitive exact agreement is 0.79.

Smallest fix: compare only case-folded strings, without punctuation or whitespace removal. If the broader project normalization is intended, document and pre-register that comparator explicitly.

### RG-04 — MAJOR — Coverage validation passes vacuously when complete images are absent

Evidence: `looped_eval/ocr_abcnet.py:54-57` derives the expected stems from the output itself. The coverage comparison at `looped_eval/ocr_abcnet.py:66-67` therefore checks only images already represented. An empty JSONL produces two empty lists and passes. The child also has no nonzero-image assertion at `looped_eval/tair/abcnet_regions.py:131-167`.

Failure scenario: a shortened loader omits one or more images, or yields zero images while exiting successfully. `collect` accepts the output and writes a result whose summary covers only the surviving subset.

Smallest fix: supply the expected stem set independently from `expected_files`; for a full run require every expected image and instance exactly once. For a limited run, have the child emit an explicit processed-image manifest and validate against it. Always reject zero rows.

### RG-05 — MAJOR — Results are allowed without checkpoint/unit attribution

Evidence: `looped_eval/ocr_abcnet.py:101-103` rejects only a dataset mismatch when `unit_of` returns a unit; `None` or a unit with `identity=None` is accepted. The normal result is then written with that missing identity at `looped_eval/ocr_abcnet.py:114-117`.

Failure scenario: an arbitrary directory containing the expected filenames produces a normal-looking result with no restoration checkpoint, seed, or pass-count attribution. Its rows can still enter region comparisons.

Smallest fix: require a linked unit with a non-null identity by default. Permit unlinked input only behind an explicit smoke/debug option and mark such results ineligible for comparisons.

### RG-06 — MAJOR — CPU mode is not geometrically equivalent to the protocol’s GPU path

Evidence: CPU is a supported report-producing mode at `looped_eval/ocr_abcnet.py:107,131` and executes the same head at `looped_eval/tair/abcnet_regions.py:118-119,147`. However, in the external ABCNet checkout, `BezierAlign_cpu.cpp:57-64,168` never applies the aligned `-0.5` coordinate shift, whereas `BezierAlign_cuda.cu:126-134` does. `BezierAlign` defaults to `aligned=True`.

This is independent of SyncBatchNorm: the BN replacement itself is exact in evaluation mode.

Failure scenario: CPU crops are shifted relative to the protocol by 0.5 feature pixels—2, 4, or 8 resized-input pixels on p2, p3, or p4. Small text near a boundary can consequently receive a different per-instance prediction. The recorded CPU fixture is not evidence for GPU geometry.

Smallest fix: make CPU mode explicitly smoke-only and prevent it from producing reportable results, or correct and rebuild ABCNet’s CPU BezierAlign to match the CUDA aligned path.

## Verified correct

- ABCNet’s CPU and CUDA source both interpret controls as top 0→3 and stored bottom 7→4, with alternating `(x, y)` coordinates; the commit supplies that order.
- All 2,206 SA-Text and 1,857 Real-Text annotations are 16×2, positive-orientation polygons. Their polygon and instance order matches the COCO registrations, and their texts/order match the protocol GT zips exactly.
- Scaling uses the actual mapper tensor dimensions relative to the original 512×512 dimensions. Model padding is bottom/right and does not translate coordinates.
- `USE_AET=True` training explicitly presents the recogniser with ground-truth Beziers as well as detector proposals, so ground-truth proposals are supported by the training branch.
- Feature selection, Bezier height-based pyramid assignment, CoordConv, tower, attention head, and multi-proposal ordering follow the normal inference path.
- The hook captures the attention module’s log-softmax output. The asserted argmax matches `recs`, and confidence implements the stated geometric mean through the first EOS.
- `TextEvaluator.decode` uses the expected 95 printable labels, index 95 as `口`, and skips index 96 across all 25 steps.
- The SyncBatchNorm-to-BatchNorm2d replacement copies parameters and running buffers and is exact in evaluation mode; it is activated only for CPU.
- The author’s residual statistics reproduce: median approximately 0.07 px and p99 below 2 px for both datasets. Dense sampling found no fitted top/bottom crossings. The worst pointwise deviation was nevertheless 22.6 px, which remains visible through the recorded RMS but is not guarded.
- The isolated launcher disables bytecode, imports ABCNet from the requested checkout, writes model setup/output under the run directory, and applies stale-path translation only in-process.
- The exact commit-pinned test file passed: 14 tests passed. The temporary archive was removed afterward.

## Not verified without a GPU

No CUDA model inference was executed. Therefore I could not verify actual CUDA extension loading, numerical GPU outputs, memory behavior for the largest per-image proposal batches, or either agreement threshold on a full run. The CUDA control-point order was verified from source only; the CPU fixtures cannot substitute because of RG-06.

G2R-R1-VERDICT-L7Q4: FINDINGS

exec
/bin/bash -lc 'git diff-tree --no-commit-id --name-status -r 1624b24' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
M	looped_eval/ocr_abcnet.py
M	looped_eval/ocr_analyze.py
M	looped_eval/ocr_tair.py
M	looped_eval/tair/abcnet_regions.py
M	looped_eval/tair/bezier.py
M	tests/fixtures/abcnet_regions/regions_hq_2images.jsonl
A	tests/fixtures/abcnet_regions/regions_hq_2images.jsonl.images.json
M	tests/test_eval_abcnet.py
M	tests/test_eval_ocr.py

exec
/bin/bash -lc 'git show --stat --oneline --decorate=short 1624b24' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
1624b24 (HEAD -> looped, origin/wip) Region recogniser review round 1 and OCR completeness: full expected image set, strict agreement check, CPU smoke-only
 looped_eval/ocr_abcnet.py                          | 115 ++++++++++----
 looped_eval/ocr_analyze.py                         |  19 ++-
 looped_eval/ocr_tair.py                            |  35 ++++-
 looped_eval/tair/abcnet_regions.py                 |  21 ++-
 looped_eval/tair/bezier.py                         |  13 +-
 .../abcnet_regions/regions_hq_2images.jsonl        |   6 +-
 .../regions_hq_2images.jsonl.images.json           |   1 +
 tests/test_eval_abcnet.py                          | 165 +++++++++++++++++----
 tests/test_eval_ocr.py                             |  33 ++++-
 9 files changed, 330 insertions(+), 78 deletions(-)

codex
The target is `1624b24`; it does not touch `eval_looped.py`. I’ve recovered the exact earlier findings. Next I’m checking the new coverage contracts end-to-end—runner selection, child manifest, collection, agreement, and comparison—because equal-looking metadata can still hide an omitted image if any boundary trusts output-derived state.
exec
/bin/bash -lc 'git show --format=fuller --no-ext-diff --unified=80 1624b24 -- looped_eval/ocr_tair.py looped_eval/ocr_analyze.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
commit 1624b244d62a576aeb1dbe234bf9dcc5d961dad0
Author:     paulcho98 <paul.hyunbin@gmail.com>
AuthorDate: Sat Dec 12 14:23:34 2026 +0900
Commit:     paulcho98 <paul.hyunbin@gmail.com>
CommitDate: Sat Dec 12 14:23:34 2026 +0900

    Region recogniser review round 1 and OCR completeness: full expected image set, strict agreement check, CPU smoke-only
    
    Both OCR paths validate against the dataset's complete expected image
    set (from the protocol's coco json, not from the output); limited runs
    record the exact set requested and processed, and comparisons require
    identical recorded sets. The agreement check refuses limited or CPU
    results, requires a region row for every matched spotting instance,
    compares case-folded raw strings, and exits non-zero on failure. Region
    results need a linked unit with a checkpoint identity. CPU mode is
    smoke-only and marked not reportable (the spotter's CPU BezierAlign
    omits the aligned half-pixel shift its CUDA path applies). Rows record
    the maximum pointwise fit deviation and a poor_fit flag.
    
    Not yet reviewed.

diff --git a/looped_eval/ocr_analyze.py b/looped_eval/ocr_analyze.py
index 72fa0b2..8c2f861 100644
--- a/looped_eval/ocr_analyze.py
+++ b/looped_eval/ocr_analyze.py
@@ -1,181 +1,196 @@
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
 Either kind of result.json (spotting or region recognition) is accepted; both runs must be the same
 kind. Outputs carry both sides' provenance and the direction A -> B (see check_pairing).
 """
 import argparse
 import json
 import os
 
 import numpy as np
 
 from looped_eval.analyze import cluster_bootstrap, source_of
 from looped_eval.ocr_common import cluster_bootstrap_prf_diff, strata, transition_table
-from looped_eval.ocr_tair import expected_files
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
 
 
 PAIR_KEYS = ('dataset', 'seed', 'n_steps', 'color_fix')
 
 
 def provenance(res, path=None):
     u = res.get('unit') or {}
     return {'path': path, 'linked': bool(res.get('unit')), 'tag': u.get('tag'), 'identity': u.get('identity'),
             'seed': u.get('seed'), 'n_steps': u.get('n_steps'), 'n_loops': u.get('n_loops'),
             'color_fix': u.get('color_fix'), 'images_sha256': res.get('images_sha256'),
             'scorer': res.get('spotter') or res.get('recogniser')}
 
 
 def check_pairing(res_a, res_b, same_checkpoint=True, allow_unverified_identity=False, allow_unlinked=False):
     """Every available pairing field is checked first, in every case; overrides only relax what is
     missing. Units must agree on dataset, seed, steps and colour fix; known checkpoint identities must
     agree for a same-checkpoint comparison (even with the identity override), whose pass counts must
     differ; a run compared with itself is an error. A run without an eval_looped unit needs
     allow_unlinked; a unit without a checkpoint identity needs allow_unverified_identity.
     Returns {'pairing_verified', 'identity_verified'}."""
     if res_a is res_b:
         raise ValueError('comparing a run with itself')
     ua, ub = res_a.get('unit'), res_b.get('unit')
     if res_a.get('images_sha256') and res_a.get('images_sha256') == res_b.get('images_sha256') and ua == ub:
         raise ValueError('comparing a run with itself (same images and unit)')
     if ua is None or ub is None:
         if not allow_unlinked:
             raise ValueError('a run has no eval_looped unit (no pairing metadata); pass allow_unlinked to compare it')
         return {'pairing_verified': False, 'identity_verified': False}
     for k in PAIR_KEYS:
         if ua[k] != ub[k]:
             raise ValueError(f'runs come from units with different {k}: {ua[k]} vs {ub[k]}')
     ia, ib = ua.get('identity'), ub.get('identity')
     if same_checkpoint:
         if ia and ib and ia != ib:
             raise ValueError('runs come from different checkpoints')
         if ua.get('n_loops') == ub.get('n_loops'):
             raise ValueError(f'same-checkpoint comparison needs distinct pass counts (both {ua["n_loops"]})')
     verified = bool(ia and ib)
     if not verified and not allow_unverified_identity:
         raise ValueError('a run has no checkpoint identity; pass allow_unverified_identity to compare anyway')
     return {'pairing_verified': True, 'identity_verified': verified}
 
 
 def _header(res_a, res_b, paths, checks):
     return {'direction': 'A -> B (differences are B minus A)', 'a': provenance(res_a, paths[0]),
             'b': provenance(res_b, paths[1]), **checks}
 
 
+def check_stem_sets(res_a, res_b):
+    """Both runs must have been asked for the same recorded image set; returns whether it is the full set."""
+    if res_a.get('expected_stems') is None or res_b.get('expected_stems') is None:
+        raise ValueError('a run has no recorded expected image set')
+    if res_a['expected_stems'] != res_b['expected_stems']:
+        raise ValueError('runs were asked for different image sets')
+    return bool(res_a.get('full_set') and res_b.get('full_set'))
+
+
 def compare_tair(res_a, res_b, mode='e2e_none', n_boot=10000, seed=0, same_checkpoint=True,
                  allow_unverified=False, allow_unlinked=False, paths=(None, None)):
     for k in ('spotter', 'dataset'):
         if res_a[k] != res_b[k]:
             raise ValueError(f'runs differ in {k}: {res_a[k]} vs {res_b[k]}')
     for r in (res_a, res_b):
         if mode not in r['modes'] or (mode == 'e2e_full' and r.get('lexicon_invalid')):
             raise ValueError(f'{mode} is not available in a run (lexicon invalid or not scored)')
     checks = check_pairing(res_a, res_b, same_checkpoint, allow_unverified, allow_unlinked)
+    checks['full_set'] = check_stem_sets(res_a, res_b)
     ma, mb = res_a['modes'][mode], res_b['modes'][mode]
     pa = {r['stem']: r for r in ma['per_image']}
     pb = {r['stem']: r for r in mb['per_image']}
-    images = {os.path.splitext(n)[0] for n in expected_files(res_a['dataset'])}  # this dataset's images only
+    images = set(res_a['expected_stems'])  # the recorded image set (the whole dataset for real runs)
     keep = sorted(s for s in pa if s in pb and s in images)
     if len(keep) != len(images):
         raise ValueError(f'per-image counts cover {len(keep)} of {len(images)} images')
     ca = [[pa[s]['e2e_correct'], pa[s]['det_care'], pa[s]['gt_care']] for s in keep]
     cb = [[pb[s]['e2e_correct'], pb[s]['det_care'], pb[s]['gt_care']] for s in keep]
     ds = res_a['dataset']
     ra, rb = with_strata(ma['instances'], ds), with_strata(mb['instances'], ds)
     return {**_header(res_a, res_b, paths, checks), 'spotter': res_a['spotter'], 'dataset': ds, 'mode': mode,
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
 
 
 def compare_regions(res_a, res_b, n_boot=10000, seed=0, same_checkpoint=True, allow_unverified=False,
                     allow_unlinked=False, paths=(None, None)):
     """Two region-recognition results (looped_eval.ocr_abcnet result.json)."""
     for k in ('recogniser', 'dataset'):
         if res_a[k] != res_b[k]:
             raise ValueError(f'runs differ in {k}: {res_a[k]} vs {res_b[k]}')
+    for r in (res_a, res_b):
+        if not r.get('reportable'):
+            raise ValueError('a region run is not reportable (CPU smoke run)')
+        if not r.get('linked'):
+            raise ValueError('a region run has no linked eval_looped unit; unlinked results are not comparable')
     checks = check_pairing(res_a, res_b, same_checkpoint, allow_unverified, allow_unlinked)
+    checks['full_set'] = check_stem_sets(res_a, res_b)
     return {**_header(res_a, res_b, paths, checks), 'recogniser': res_a['recogniser'], 'dataset': res_a['dataset'],
             **compare_region_rows(res_a['rows'], res_b['rows'], res_a['dataset'], n_boot, seed)}
 
 
 def main(argv=None):
     p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
     p.add_argument('--a', required=True, help='result.json of run A (e.g. 1 pass)')
     p.add_argument('--b', required=True, help='result.json of run B')
     p.add_argument('--mode', default='e2e_none', choices=['e2e_none', 'e2e_full'])
     p.add_argument('--n_boot', type=int, default=10000)
     p.add_argument('--out', default=None)
     p.add_argument('--control', action='store_true', help='B is a different (control) checkpoint')
     p.add_argument('--allow_unverified_identity', action='store_true')
     p.add_argument('--allow_unlinked', action='store_true', help='runs without eval_looped units (marked)')
     a = p.parse_args(argv)
     if os.path.realpath(a.a) == os.path.realpath(a.b):
         raise SystemExit('comparing a result with itself')
     with open(a.a) as f:
         ra = json.load(f)
     with open(a.b) as f:
         rb = json.load(f)
     kw = dict(same_checkpoint=not a.control, allow_unverified=a.allow_unverified_identity,
               allow_unlinked=a.allow_unlinked, paths=(os.path.realpath(a.a), os.path.realpath(a.b)))
     if 'spotter' in ra:
         res = compare_tair(ra, rb, a.mode, a.n_boot, **kw)
         head = res['e2e_hmean_diff']
     else:
         res = compare_regions(ra, rb, a.n_boot, **kw)
         head = res['accuracy_diff']
     if not res['pairing_verified']:
         print('UNLINKED RUN(S): pairing and checkpoint identity not verified')
     elif not res['identity_verified']:
         print('CHECKPOINT IDENTITY NOT VERIFIED')
     print(json.dumps({k: res[k] for k in ('direction', 'a', 'b')}, indent=1))
     print(json.dumps(head, indent=1))
     print(json.dumps(res['transitions']['all'], indent=1))
     if a.out:
         with open(a.out, 'w') as f:
             json.dump(res, f, indent=1, allow_nan=False)
     return res
 
 
 if __name__ == '__main__':
     main()
diff --git a/looped_eval/ocr_tair.py b/looped_eval/ocr_tair.py
index 1921692..ebce710 100644
--- a/looped_eval/ocr_tair.py
+++ b/looped_eval/ocr_tair.py
@@ -1,274 +1,297 @@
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
 
 from looped_eval.ocr_common import GT_POINT_TOL, prf, validate_instances
 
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
+    return sorted(coco_files(dataset))
+
+
+def coco_files(dataset):
+    """Image file names in coco json order (the order the protocol's test loader visits them)."""
     with open(TAIR_DATASETS[dataset][2]) as f:
-        return sorted(im['file_name'] for im in json.load(f)['images'])
+        return [im['file_name'] for im in json.load(f)['images']]
+
+
+def all_stems(dataset):
+    return sorted(os.path.splitext(n)[0] for n in coco_files(dataset))
 
 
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
     """Per ground-truth instance outcomes from the per-sample details JSONs. `ned_similarity` is the
     protocol's 1 - edit / max(len) for matched instances (a similarity, not an error rate)."""
     out = []
     for path in sorted(glob.glob(os.path.join(details_dir, '*.json'))):
         with open(path, encoding='utf-8') as f:
             d = json.load(f)
         stem = os.path.splitext(os.path.basename(d['sample_id']))[0]
         for m in d['matches']:
             out.append({'stem': stem, 'gt_idx': m['gt_idx'], 'gt_text': m['gt_text'], 'gt_points': m['gt_points'],
                         'outcome': 'correct' if m['text_exact'] else 'wrong_text', 'correct': bool(m['text_exact']),
                         'pred': m['det_text'], 'ned_similarity': m['ned'], 'iou': m['iou']})
         for u in d['unmatched_gt']:
             out.append({'stem': stem, 'gt_idx': u['gt_idx'], 'gt_text': u['gt_text'], 'gt_points': u['gt_points'],
                         'outcome': 'missed', 'correct': False, 'pred': None, 'ned_similarity': None, 'iou': None})
     return sorted(out, key=lambda r: (r['stem'], r['gt_idx']))
 
 
 def restricted(per_image, stems):
     keep = [r for r in per_image if r['stem'] in stems]
     tot = {k: sum(r[k] for r in keep) for k in ('gt_care', 'det_care', 'e2e_correct', 'det_correct')}
     p, r, f = prf(tot['e2e_correct'], tot['det_care'], tot['gt_care'])
     dp, dr, df = prf(tot['det_correct'], tot['det_care'], tot['gt_care'])
     return {'n_images': len(keep), **tot, 'e2e': {'precision': p, 'recall': r, 'hmean': f},
             'det': {'precision': dp, 'recall': dr, 'hmean': df}}
 
 
-def collect(out_dir, spotter, dataset, lexicon):
-    """Parse a finished run directory into the result record."""
+def collect(out_dir, spotter, dataset, lexicon, expected_stems=None):
+    """Parse a finished run directory into the result record.
+
+    expected_stems: the images the run was asked to score; default (and always for real runs) every
+    image of the dataset, taken from the coco json, not from the output. Every expected image must
+    appear in summary.csv and every annotated instance of every expected image exactly once in the
+    details. A subset is only for tests on recorded fixtures and is recorded as such (full_set false)."""
     with open(os.path.join(out_dir, 'run.log'), encoding='utf-8', errors='replace') as f:
         log = f.read()
-    stems = {os.path.splitext(n)[0] for n in expected_files(dataset)}
+    full = all_stems(dataset)
+    stems = set(full if expected_stems is None else expected_stems)
+    if not stems <= set(full):
+        raise ValueError('expected stems outside the dataset')
     # ABCNet v2 writes details per lexicon mode into sub-directories; TESTR directly.
     sub = {'testr': {'e2e_full' if lexicon else 'e2e_none': ''},
            'abcnet': {'e2e_none': 'non_lexicon', 'e2e_full': 'lexicon'}}[spotter]
     lexicon_missing = ('lexicon/pair file not found' in log) or ('lexicon file at' in log and 'was empty' in log)
     if lexicon_missing:
         print(f'LEXICON INVALID in {out_dir}: missing or empty lexicon file; e2e_full omitted', flush=True)
         sub.pop('e2e_full', None)
     modes = {}
     for mode, d in sub.items():
         ddir = os.path.join(out_dir, 'details', d)
         per_image = read_summary_csv(os.path.join(ddir, 'summary.csv'))
+        absent = sorted(stems - {r['stem'] for r in per_image})
+        if absent:
+            raise ValueError(f'{ddir}/summary.csv lacks {len(absent)} expected images (e.g. {absent[:3]})')
         instances = [r for r in read_instances(ddir) if r['stem'] in stems]
-        # every annotated instance of every scored image, exactly once, with matching string and polygon
-        validate_instances(instances, dataset, {r['stem'] for r in per_image} & stems, 'gt_points', GT_POINT_TOL)
+        # every annotated instance of every EXPECTED image, exactly once, with matching string and polygon
+        validate_instances(instances, dataset, stems, 'gt_points', GT_POINT_TOL)
         modes[mode] = {'restricted': restricted(per_image, stems), 'per_image': per_image, 'instances': instances}
     m = re.search(r'Total inference time: ([0-9:.]+) \(([0-9.]+) s / (?:img|iter)', log)
     protocol = protocol_numbers(parse_copypaste(log), spotter, lexicon)
     if lexicon_missing:
         protocol.pop('e2e_full', None)
     return {'spotter': spotter, 'dataset': dataset, 'lexicon_run': lexicon, 'protocol': protocol,
+            'expected_stems': sorted(stems), 'full_set': stems == set(full),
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
             'identity': [m['weights_sha256'], m['args_json_sha256']] if m else None,
             'export_images': bool(m.get('export_images')), 'export_sha256': (s.get('export') or {}).get('sha256')}
 
 
 def linked_unit(image_dir, dataset, allow_unlinked=False):
     """Checks an image directory before scoring and returns (unit or None, content hash).
     Refused: an unfinished export (.partial); names differing from the coco json; a directory without
     an eval_looped unit (unless allow_unlinked: external images, marked unlinked); a unit that did not
     export images; content whose hash differs from the one recorded in the unit summary at export time."""
     d = os.path.realpath(image_dir)
     if d.endswith('.partial'):
         raise SystemExit(f'{image_dir}: an unfinished export (.partial) is never scored')
     names = expected_files(dataset)
     have = sorted(f for f in os.listdir(d) if f.endswith('.png'))
     if have != names:
         raise SystemExit(f'{image_dir}: image names differ from {TAIR_DATASETS[dataset][2]} '
                          f'({len(set(names) - set(have))} missing, {len(set(have) - set(names))} extra)')
     fp = image_dir_fingerprint(d, names)
     unit = unit_of(d)
     if unit is None:
         if not allow_unlinked:
             raise SystemExit(f'{image_dir}: no eval_looped unit next to it (<unit>_export + <unit>.summary.json); '
                              f'pass --allow_unlinked_images to score external images (marked unlinked)')
         return None, fp
     if unit['dataset'] != dataset:
         raise SystemExit(f'{image_dir} belongs to a {unit["dataset"]} unit, not {dataset}')
+    if not unit['identity']:
+        raise SystemExit(f'{image_dir}: its unit has no checkpoint identity (no manifest)')
     if not unit['export_images'] or not unit['export_sha256']:
         raise SystemExit(f'{image_dir}: its unit did not record an image export (manifest.export_images / hash)')
     if unit['export_sha256'] != fp:
         raise SystemExit(f'{image_dir}: content hash differs from the one recorded at export time')
     return unit, fp
 
 
 UNLINKED_BANNER = 'UNLINKED IMAGE DIRECTORY: no eval_looped unit, no checkpoint identity; numbers are not attributable'
 
 
 def run(spotter, dataset, image_dir, out_dir, gpu, lexicon=False, allow_unlinked=False):
     unit, fp = linked_unit(image_dir, dataset, allow_unlinked)
     names = expected_files(dataset)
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
     res.update(images=os.path.realpath(image_dir), images_sha256=fp, unit=unit, linked=unit is not None,
                n_images=len(names), registered_name=name, command=cmd, wall_seconds=time.time() - t0)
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
     p.add_argument('--allow_unlinked_images', action='store_true',
                    help='score an image directory that is not an eval_looped export (result marked unlinked)')
     a = p.parse_args(argv)
     res = run(a.spotter, a.dataset, a.images, a.out, a.gpu, a.lexicon, a.allow_unlinked_images)
     if not res['linked']:
         print(UNLINKED_BANNER)
     if res['lexicon_invalid']:
         print('LEXICON INVALID: e2e_full not reported')
     print(json.dumps({'protocol': res['protocol'],
                       'restricted': {m: v['restricted'] for m, v in res['modes'].items()}}, indent=1))
 
 
 if __name__ == '__main__':
     main()

exec
/bin/bash -lc 'git show --format=fuller --no-ext-diff --unified=80 1624b24 -- looped_eval/tair/abcnet_regions.py looped_eval/tair/bezier.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
commit 1624b244d62a576aeb1dbe234bf9dcc5d961dad0
Author:     paulcho98 <paul.hyunbin@gmail.com>
AuthorDate: Sat Dec 12 14:23:34 2026 +0900
Commit:     paulcho98 <paul.hyunbin@gmail.com>
CommitDate: Sat Dec 12 14:23:34 2026 +0900

    Region recogniser review round 1 and OCR completeness: full expected image set, strict agreement check, CPU smoke-only
    
    Both OCR paths validate against the dataset's complete expected image
    set (from the protocol's coco json, not from the output); limited runs
    record the exact set requested and processed, and comparisons require
    identical recorded sets. The agreement check refuses limited or CPU
    results, requires a region row for every matched spotting instance,
    compares case-folded raw strings, and exits non-zero on failure. Region
    results need a linked unit with a checkpoint identity. CPU mode is
    smoke-only and marked not reportable (the spotter's CPU BezierAlign
    omits the aligned half-pixel shift its CUDA path applies). Rows record
    the maximum pointwise fit deviation and a poor_fit flag.
    
    Not yet reviewed.

diff --git a/looped_eval/tair/abcnet_regions.py b/looped_eval/tair/abcnet_regions.py
index 54c7135..6116c93 100644
--- a/looped_eval/tair/abcnet_regions.py
+++ b/looped_eval/tair/abcnet_regions.py
@@ -1,172 +1,191 @@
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
 Writes one JSON line per instance: stem, gt_idx, gt_text, polygon (as read from the annotations), pred,
-confidence, rec (indices), bezier (network-input coordinates), fit_rms, vertical, reversed.
+confidence, rec (indices), bezier (network-input coordinates), fit_rms, fit_max, poor_fit, vertical,
+reversed; and <out>.images.json: the processed images, limit, device and whether the output is
+reportable. CPU mode (--device cpu --cpu_smoke) is a smoke test of decoding and plumbing only: the CPU
+BezierAlign forward (adet/layers/csrc/BezierAlign/BezierAlign_cpu.cpp) omits the aligned -0.5 offset
+that BezierAlign_cuda.cu applies (BezierAlign defaults to aligned=True), shifting the sampled features
+by half a feature pixel, so CPU output is never reportable.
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
+    p.add_argument('--cpu_smoke', action='store_true',
+                   help='required for --device cpu: smoke test only, output marked not reportable '
+                        '(BezierAlign_cpu.cpp forward omits the aligned -0.5 shift the CUDA kernel applies)')
     p.add_argument('--limit', type=int, default=None, help='first N images only (smoke)')
     p.add_argument('--dump_fixture', default=None, help='write rec indices + per-step log-probs (tests)')
     a = p.parse_args()
+    if a.device == 'cpu' and not a.cpu_smoke:
+        p.error('--device cpu is a smoke test only: pass --cpu_smoke')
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
+    processed = []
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
                 row = {'stem': stem, 'gt_idx': i, 'gt_text': t['text'], 'polygon': t['polygon'],
                        'pred': evaluator.decode(recs[i]),
                        'confidence': confidence(lp[:, i].tolist()), 'rec': [int(c) for c in recs[i]],
                        'bezier': [float(v) for v in top[i].cpu()], 'scale': [sx, sy], **info}
                 fout.write(json.dumps(row, ensure_ascii=False) + '\n')
                 if a.dump_fixture and len(fixture) < 8:
                     fixture.append({'rec': row['rec'], 'logp': lp[:, i].tolist(), 'pred': row['pred'],
                                     'confidence': row['confidence']})
             n_img += 1
+            processed.append(stem)
             if a.limit and n_img >= a.limit:
                 break
+    if n_img == 0:
+        sys.exit('ABCNET_REGIONS_FAILED: no image was processed')
+    # manifest of what was processed: the collector validates the rows against it
+    with open(a.out + '.images.json.tmp', 'w') as f:
+        json.dump({'images': processed, 'limit': a.limit, 'device': a.device,
+                   'reportable': a.device != 'cpu'}, f)
+    os.replace(a.out + '.images.json.tmp', a.out + '.images.json')
     os.replace(a.out + '.tmp', a.out)
     if a.dump_fixture:
         with open(a.dump_fixture, 'w') as f:
             json.dump({'ctlabels': evaluator.CTLABELS, 'voc_size': evaluator.voc_size, 'items': fixture}, f)
     print('ABCNET_REGIONS_DONE images=%d out=%s' % (n_img, a.out), flush=True)
 
 
 if __name__ == '__main__':
     main()
diff --git a/looped_eval/tair/bezier.py b/looped_eval/tair/bezier.py
index 3a2442f..2ca4e5c 100644
--- a/looped_eval/tair/bezier.py
+++ b/looped_eval/tair/bezier.py
@@ -1,84 +1,91 @@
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
 
 
+POOR_FIT_REL = 0.10  # poor_fit: a polygon point lies farther than 10% of the text height from its curve
+# (flags 10 of 2206 SA-Text and 5 of 1857 Real-Text instances; worst 22.6 px on a 95-px-high word)
+
+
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
-    {'reversed': bool, 'fit_rms': rms distance of the polygon points to their fitted curves,
-     'vertical': top chord steeper than 45 degrees}."""
+    {'reversed': bool, 'fit_rms' / 'fit_max': rms / max distance of the polygon points to their fitted
+     curves, 'poor_fit': fit_max > POOR_FIT_REL x text height, 'vertical': top chord steeper than 45 degrees}."""
     p = np.asarray(polygon, dtype=np.float64)
     if p.shape != (16, 2) or not np.isfinite(p).all():
         raise ValueError(f'expected a 16-point polygon of finite coordinates, got shape {p.shape}')
     if signed_area(p) == 0:
         raise ValueError('polygon has zero area')
     reversed_ = signed_area(p) < 0
     if reversed_:
         p = p[::-1]
     top, bottom = p[:8], p[8:]
     (ct, tt), (cb, tb) = fit_cubic(top), fit_cubic(bottom)
     res = np.concatenate([eval_cubic(ct, tt) - top, eval_cubic(cb, tb) - bottom])
     chord = top[-1] - top[0]
-    info = {'reversed': bool(reversed_), 'fit_rms': float(np.sqrt((res ** 2).sum(1).mean())),
+    dev = np.sqrt((res ** 2).sum(1))
+    height = float(np.linalg.norm(p[:8] - p[::-1][:8], axis=1).mean())
+    info = {'reversed': bool(reversed_), 'fit_rms': float(np.sqrt((dev ** 2).mean())), 'fit_max': float(dev.max()),
+            'poor_fit': bool(dev.max() > POOR_FIT_REL * height),
             'vertical': bool(abs(chord[1]) > abs(chord[0]))}
     return np.concatenate([ct, cb]).reshape(16), info
 
 
 def scale_bezier(bezier, sx, sy):
     """Map control points from image coordinates to the network input (test-time resize factors)."""
     b = np.asarray(bezier, dtype=np.float64).reshape(8, 2).copy()
     b[:, 0] *= sx
     b[:, 1] *= sy
     return b.reshape(16)

exec
/bin/bash -lc 'git show --format=fuller --no-ext-diff --unified=40 1624b24 -- tests/test_eval_ocr.py tests/test_eval_abcnet.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
commit 1624b244d62a576aeb1dbe234bf9dcc5d961dad0
Author:     paulcho98 <paul.hyunbin@gmail.com>
AuthorDate: Sat Dec 12 14:23:34 2026 +0900
Commit:     paulcho98 <paul.hyunbin@gmail.com>
CommitDate: Sat Dec 12 14:23:34 2026 +0900

    Region recogniser review round 1 and OCR completeness: full expected image set, strict agreement check, CPU smoke-only
    
    Both OCR paths validate against the dataset's complete expected image
    set (from the protocol's coco json, not from the output); limited runs
    record the exact set requested and processed, and comparisons require
    identical recorded sets. The agreement check refuses limited or CPU
    results, requires a region row for every matched spotting instance,
    compares case-folded raw strings, and exits non-zero on failure. Region
    results need a linked unit with a checkpoint identity. CPU mode is
    smoke-only and marked not reportable (the spotter's CPU BezierAlign
    omits the aligned half-pixel shift its CUDA path applies). Rows record
    the maximum pointwise fit deviation and a poor_fit flag.
    
    Not yet reviewed.

diff --git a/tests/test_eval_abcnet.py b/tests/test_eval_abcnet.py
index 2f7c6d2..5f8d93b 100644
--- a/tests/test_eval_abcnet.py
+++ b/tests/test_eval_abcnet.py
@@ -1,45 +1,48 @@
 """CPU tests for ABCNet v2 recognition inside ground-truth regions (E3), everything not needing the model.
 
 tests/fixtures/abcnet_regions/ holds output recorded on CPU inside abcnet_tair (2026-12-12): the region
-recogniser run with --device cpu on two SA-Text HQ images (3 instances), and for those instances the
-decoder's per-step log-probabilities, recognised indices, decoded strings and confidences.
+recogniser run with --device cpu --cpu_smoke --limit 2 on two SA-Text HQ images (3 instances), its
+processed-image manifest, and for those instances the decoder's per-step log-probabilities, recognised
+indices, decoded strings and confidences. These fixtures test decoding and plumbing only, NOT geometry:
+the CPU BezierAlign forward omits the aligned -0.5 offset of the CUDA kernel. The first GPU agreement
+run is the geometry check.
 Run: CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_eval_abcnet.py
 """
 import importlib.util
 import json
 import math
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
 
@@ -117,99 +120,203 @@ def test_real_polygons_fit_well():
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
-    rows, summary = OB.collect(os.path.join(FIX, 'regions_hq_2images.jsonl'), 'satext_lv1')
+    path = os.path.join(FIX, 'regions_hq_2images.jsonl')  # recorded with --device cpu --cpu_smoke --limit 2
+    with pytest.raises(ValueError, match='not reportable'):  # CPU smoke output is refused by default
+        OB.collect(path, 'satext_lv1', expected_stems=TWO)
+    rows, summary, info = OB.collect(path, 'satext_lv1', expected_stems=TWO, allow_smoke=True)
     assert len(rows) == 3 and all(r['correct'] for r in rows) and summary['word_accuracy'] == 1.0
-    assert {'height_bin', 'length_bin', 'kind', 'level', 'fit_rms'} <= set(rows[0])
+    assert {'height_bin', 'length_bin', 'kind', 'level', 'fit_rms', 'fit_max', 'poor_fit'} <= set(rows[0])
+    assert info == {'device': 'cpu', 'reportable': False, 'limit': 2, 'n_processed_images': 2,
+                    'expected_stems': TWO, 'full_set': False}
+    assert OB.requested_stems('satext_lv1', 2) == TWO  # what the runner records for --limit 2 (coco order)
+
+
+TWO = ['sa_827563_crop_0', 'sa_827622_crop_0']
+
+
+def _write(tmp_path, lines, images=None, limit=2, reportable=False):
+    bad = tmp_path / 'r.jsonl'
+    bad.write_text(''.join(json.dumps(r) + '\n' for r in lines))
+    images = images if images is not None else sorted({r['stem'] for r in lines}) or ['sa_827563_crop_0']
+    (tmp_path / 'r.jsonl.images.json').write_text(json.dumps(
+        {'images': images, 'limit': limit, 'device': 'cpu' if not reportable else 'cuda', 'reportable': reportable}))
+    return str(bad)
 
 
 def test_collect_rejects_mismatch(tmp_path):
     with open(os.path.join(FIX, 'regions_hq_2images.jsonl')) as f:
         lines = [json.loads(x) for x in f]
-    bad = tmp_path / 'r.jsonl'
-    bad.write_text(''.join(json.dumps(dict(r, gt_text='X') if i == 0 else r) + '\n' for i, r in enumerate(lines)))
+    c = lambda p, exp=TWO: OB.collect(p, 'satext_lv1', expected_stems=exp, allow_smoke=True)  # noqa: E731
     with pytest.raises(ValueError, match='GT text'):
-        OB.collect(str(bad), 'satext_lv1')
-    bad.write_text(''.join(json.dumps(r) + '\n' for r in lines[1:]))
+        c(_write(tmp_path, [dict(r, gt_text='X') if i == 0 else r for i, r in enumerate(lines)]))
+    # an image the run was asked for but did not process (absent from manifest and rows)
+    with pytest.raises(ValueError, match='expected exactly 2'):
+        c(_write(tmp_path, lines[:2], images=['sa_827563_crop_0']))
     with pytest.raises(ValueError, match='missing'):
-        OB.collect(str(bad), 'satext_lv1')
-    bad.write_text(''.join(json.dumps(r) + '\n' for r in lines + lines[:1]))
+        c(_write(tmp_path, lines[1:], images=['sa_827563_crop_0', 'sa_827622_crop_0']))
     with pytest.raises(ValueError, match='duplicate'):
-        OB.collect(str(bad), 'satext_lv1')
+        c(_write(tmp_path, lines + lines[:1]))
     a, b = lines[0], lines[1]  # two instances of one image: swap their polygons
-    bad.write_text(''.join(json.dumps(r) + '\n' for r in [dict(a, polygon=b['polygon']), dict(b, polygon=a['polygon'])]
-                           + lines[2:]))
     with pytest.raises(ValueError, match='px from annotation'):
-        OB.collect(str(bad), 'satext_lv1')
+        c(_write(tmp_path, [dict(a, polygon=b['polygon']), dict(b, polygon=a['polygon'])] + lines[2:]))
+    # an image in the manifest without rows (instances of a processed image missing)
+    with pytest.raises(ValueError, match='missing'):
+        c(_write(tmp_path, lines[:2], images=['sa_827563_crop_0', 'sa_827622_crop_0']))
+    # zero rows
+    with pytest.raises(ValueError, match='no rows'):
+        c(_write(tmp_path, [], images=['sa_827563_crop_0']))
+    # by default the expected set is the whole dataset, not what the output contains
+    with pytest.raises(ValueError, match='expected exactly 1000'):
+        c(_write(tmp_path, lines, limit=None), exp=None)
+    with pytest.raises(ValueError, match='expected exactly 2'):
+        c(_write(tmp_path, lines, images=['sa_827563_crop_0', 'sa_827622_crop_0', 'not_an_image']))
+    with pytest.raises(ValueError, match='outside'):
+        c(_write(tmp_path, lines), exp=['not_an_image'])
+
+
+def test_poor_fit_flag():
+    ok, _ = B.polygon_to_bezier(_poly(lambda u: (100 + 200 * u, 50.0), lambda u: (100 + 200 * u, 80.0)))
+    kink = np.asarray(_poly(lambda u: (100 + 200 * u, 50.0), lambda u: (100 + 200 * u, 80.0)))
+    kink[3, 1] -= 12  # one top point 12 px off a 30-px-high word: more than 10% of the height from any cubic
+    _, info = B.polygon_to_bezier(kink)
+    assert info['poor_fit'] and info['fit_max'] > 0.1 * 30
+    _, info_ok = B.polygon_to_bezier(_poly(lambda u: (100 + 200 * u, 50.0), lambda u: (100 + 200 * u, 80.0)))
+    assert not info_ok['poor_fit'] and info_ok['fit_max'] < 1e-6
+    n = sum(B.polygon_to_bezier(t['polygon'])[1]['poor_fit'] for inst in T.load_annotations('satext_lv1').values()
+            for t in inst)
+    assert n == 10
 
 
 def test_build_command(tmp_path):
-    cmd = OB.build_command('realtext', str(tmp_path), str(tmp_path / 'o'), device='cpu', limit=2)
-    assert cmd[1] == '-I' and cmd[2] == OB.SCRIPT and cmd[cmd.index('--device') + 1] == 'cpu'
+    with pytest.raises(SystemExit, match='cpu_smoke'):
+        OB.build_command('realtext', str(tmp_path), str(tmp_path / 'o'), device='cpu', limit=2)
+    cmd = OB.build_command('realtext', str(tmp_path), str(tmp_path / 'o'), device='cpu', limit=2, cpu_smoke=True)
+    assert cmd[1] == '-I' and cmd[2] == OB.SCRIPT and cmd[cmd.index('--device') + 1] == 'cpu' and '--cpu_smoke' in cmd
     assert cmd[cmd.index('--annotations') + 1] == T.ANNOTATIONS['realtext']
     assert cmd[cmd.index('--name') + 1].startswith('real_benchmark__lvosr_regions_')
     assert ('--remap' in cmd) == (not os.path.isdir(O.OLD_ROOT))
+    assert '--cpu_smoke' not in OB.build_command('realtext', str(tmp_path), str(tmp_path / 'o'))
+
+
+def _region(rows, **kw):
+    return {'dataset': 'satext_lv1', 'images_sha256': 'h', 'rows': rows, 'limit': None, 'reportable': True, **kw}
+
+
+def _tair(preds, corrects):
+    inst = [{'stem': 's', 'gt_idx': i, 'pred': p, 'correct': c, 'outcome': 'missed' if p is None else
+             ('correct' if c else 'wrong_text')} for i, (p, c) in enumerate(zip(preds, corrects))]
+    return {'spotter': 'abcnet', 'dataset': 'satext_lv1', 'images_sha256': 'h', 'modes': {'e2e_none': {'instances': inst}}}
+
+
+ROWS = [{'stem': 's', 'gt_idx': i, 'pred': p, 'correct': c} for i, (p, c) in
+        enumerate([('ABC', True), ('XY', False), ('Q', True), ('W', True), ('Z', True)])]
 
 
 def test_agreement_criteria():
-    rows = [{'stem': 's', 'gt_idx': i, 'pred': p, 'correct': c} for i, (p, c) in
-            enumerate([('ABC', True), ('XY', False), ('Q', True), ('W', True), ('Z', True)])]
-    region = {'dataset': 'satext_lv1', 'images_sha256': 'h', 'rows': rows}
-
-    def tair(preds, corrects):
-        inst = [{'stem': 's', 'gt_idx': i, 'pred': p, 'correct': c, 'outcome': 'missed' if p is None else
-                 ('correct' if c else 'wrong_text')} for i, (p, c) in enumerate(zip(preds, corrects))]
-        return {'spotter': 'abcnet', 'dataset': 'satext_lv1', 'images_sha256': 'h',
-                'modes': {'e2e_none': {'instances': inst}}}
-    ok = OB.agreement(region, tair(['abc', 'XY', 'Q', 'W', None], [True, False, True, True, False]))
-    assert ok['n_matched'] == 4 and ok['agreement'] == 1.0 and ok['passed']
-    bad = OB.agreement(region, tair(['abc', 'XX', 'P', 'V', 'Z'], [True, False, True, True, True]))
+    ok = OB.agreement(_region(ROWS), _tair(['abc', 'XY', 'Q', 'W', None], [True, False, True, True, False]))
+    assert ok['n_spotting_matched'] == ok['n_compared'] == 4 and ok['agreement'] == 1.0 and ok['passed']
+    assert 'casefold' in ok['definitions']['agreement']
+    bad = OB.agreement(_region(ROWS), _tair(['abc', 'XX', 'P', 'V', 'Z'], [True, False, True, True, True]))
     assert bad['agreement'] == pytest.approx(2 / 5) and not bad['passed']
+    # case folding only: punctuation is not normalised away
+    rows = [dict(ROWS[0], pred='WORD!')]
+    assert OB.agreement(_region(rows), _tair(['word'], [False]))['agreement'] == 0.0
+    assert OB.agreement(_region(rows), _tair(['word!'], [False]))['agreement'] == 1.0
     with pytest.raises(ValueError, match='images_sha256'):
-        OB.agreement(dict(region, images_sha256='other'), tair(['a'] * 5, [True] * 5))
+        OB.agreement(_region(ROWS, images_sha256='other'), _tair(['a'] * 5, [True] * 5))
+
+
+def test_agreement_refuses_partial_inputs():
+    t = _tair(['abc', 'XY', 'Q', 'W', 'Z'], [True, False, True, True, True])
+    with pytest.raises(ValueError, match='full, reportable'):
+        OB.agreement(_region(ROWS, limit=50), t)
+    with pytest.raises(ValueError, match='full, reportable'):
+        OB.agreement(_region(ROWS, reportable=False), t)
+    with pytest.raises(ValueError, match='5 matched spotting instances but 4'):
+        OB.agreement(_region(ROWS[:4]), t)  # a matched instance without a region row
+
+
+def test_failed_agreement_exits_nonzero(tmp_path, monkeypatch):
+    region = dict(_region(ROWS), summary={}, linked=True)
+    monkeypatch.setattr(OB, 'run', lambda *a, **k: region)
+    (tmp_path / 'tair.json').write_text(json.dumps(_tair(['abc', 'XX', 'P', 'V', 'Z'], [True] * 5)))
+    (tmp_path / 'o').mkdir()
+    with pytest.raises(SystemExit, match='AGREEMENT CHECK FAILED'):
+        OB.main(['--images', 'x', '--dataset', 'satext_lv1', '--out', str(tmp_path / 'o'), '--gpu', '0',
+                 '--agreement_with', str(tmp_path / 'tair.json')])
+    assert json.loads((tmp_path / 'o' / 'agreement.json').read_text())['passed'] is False
+    with pytest.raises(SystemExit):  # limited or CPU runs cannot be combined with the agreement check
+        OB.main(['--images', 'x', '--dataset', 'satext_lv1', '--out', str(tmp_path / 'o'), '--gpu', '0',
+                 '--limit', '5', '--agreement_with', str(tmp_path / 'tair.json')])
+
+
+def test_unlinked_region_results(tmp_path, monkeypatch):
+    import shutil
+    sys.path.insert(0, os.path.join(ROOT, 'tests'))
+    import test_eval_ocr as TO
+    E, TC, argv, out, ex = TO._exported_unit(tmp_path, monkeypatch)
+    shutil.copytree(ex, tmp_path / 'ext')
+    with pytest.raises(SystemExit, match='no eval_looped unit'):
+        OB.run('toy', str(tmp_path / 'ext'), str(tmp_path / 'o1'), 0)
+    monkeypatch.setattr(OB.subprocess, 'call', lambda *a, **k: 0)
+    monkeypatch.setitem(T.ANNOTATIONS, 'toy', 'not-read-collect-is-faked')
+    monkeypatch.setattr(OB, 'collect', lambda *a, **k: ([], {}, {'device': 'cuda', 'reportable': True,
+                                                                 'limit': None, 'n_processed_images': 3,
+                                                                 'expected_stems': ['a', 'b', 'c'],
+                                                                 'full_set': True}))
+    res = OB.run('toy', str(tmp_path / 'ext'), str(tmp_path / 'o2'), 0, allow_unlinked=True)
+    assert res['linked'] is False and res['unit'] is None
+    linked = OB.run('toy', str(ex), str(tmp_path / 'o3'), 0)
+    assert linked['linked'] is True and linked['unit']['identity']
+    from looped_eval import ocr_analyze as OA
+    with pytest.raises(ValueError, match='not comparable'):
+        OA.compare_regions(res, linked, allow_unlinked=True, allow_unverified=True)
+    with pytest.raises(ValueError, match='not reportable'):
+        OA.compare_regions(dict(linked, reportable=False), dict(linked, images_sha256='x'))
 
 
 def test_regions_script_parses_under_env_python():
     py = f'{O.CONDA}/abcnet_tair/bin/python'
     if not os.path.isfile(py):
         pytest.skip('abcnet_tair not present')
     for f in (OB.SCRIPT, os.path.join(os.path.dirname(OB.SCRIPT), 'bezier.py')):
         r = subprocess.run([py, '-I', '-c', 'import ast,sys; ast.parse(open(sys.argv[1]).read())', f],
                            capture_output=True, text=True)
         assert r.returncode == 0, r.stderr
diff --git a/tests/test_eval_ocr.py b/tests/test_eval_ocr.py
index 7b1b2ea..b97abbc 100644
--- a/tests/test_eval_ocr.py
+++ b/tests/test_eval_ocr.py
@@ -15,100 +15,101 @@ import numpy as np
 import pytest
 
 ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
 sys.path.insert(0, ROOT)
 sys.path.insert(0, os.path.join(ROOT, 'tests'))
 FIX = os.path.join(ROOT, 'tests', 'fixtures', 'tair')
 
 from looped_eval import ocr_common as C  # noqa: E402
 from looped_eval import ocr_tair as O  # noqa: E402
 from looped_eval import ocr_regions as R  # noqa: E402
 from looped_eval import ocr_analyze as OA  # noqa: E402
 from looped_eval import text_regions as T  # noqa: E402
 from looped_eval.tair import bezier as B  # noqa: E402
 
 FIX_STEMS = ['sa_827563_crop_0', 'sa_827622_crop_0', 'sa_828073_crop_1']
 
 
 # --------------------------------------------------------------------------- parsing real outputs
 
 def test_parse_copypaste_real_logs():
     with open(os.path.join(FIX, 'testr_samtext_lv1', 'run.log')) as f:
         t = O.parse_copypaste(f.read())
     assert t['E2E_RESULTS'] == {'precision': 0.4244, 'recall': 0.2520, 'hmean': 0.3163}
     assert t['DETECTION_ONLY_RESULTS']['hmean'] == 0.6536
     assert O.protocol_numbers(t, 'testr', lexicon=False) == {'det': t['DETECTION_ONLY_RESULTS'],
                                                              'e2e_none': t['E2E_RESULTS']}
     assert set(O.protocol_numbers(t, 'testr', lexicon=True)) == {'det', 'e2e_full'}
     with open(os.path.join(FIX, 'abcnet_samtext_lv1', 'run.log')) as f:
         a = O.parse_copypaste(f.read())
     p = O.protocol_numbers(a, 'abcnet', lexicon=False)
     assert p['e2e_none']['hmean'] == 0.3069 and p['e2e_full']['hmean'] == 0.0595 and p['det']['hmean'] == 0.6722
 
 
 def _run_dir(tmp_path, which):
     d = tmp_path / which
     shutil.copytree(os.path.join(FIX, which), d)
     return str(d)
 
 
 def test_collect_testr_fixture(tmp_path):
-    res = O.collect(_run_dir(tmp_path, 'testr_samtext_lv1'), 'testr', 'satext_lv1', lexicon=False)
+    res = O.collect(_run_dir(tmp_path, 'testr_samtext_lv1'), 'testr', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
+    assert res['full_set'] is False and res['expected_stems'] == FIX_STEMS
     assert res['protocol']['e2e_none']['hmean'] == 0.3163 and not res['lexicon_invalid']
     assert res['sec_per_image'] == pytest.approx(0.088532)
     m = res['modes']['e2e_none']
     r = m['restricted']
     assert (r['n_images'], r['gt_care'], r['det_care'], r['e2e_correct'], r['det_correct']) == (3, 4, 3, 1, 2)
     assert r['e2e']['recall'] == pytest.approx(0.25) and r['e2e']['precision'] == pytest.approx(1 / 3)
     out = {(i['stem'], i['gt_idx']): i['outcome'] for i in m['instances']}
     assert out == {('sa_827563_crop_0', 0): 'missed', ('sa_827563_crop_0', 1): 'missed',
                    ('sa_827622_crop_0', 0): 'correct', ('sa_828073_crop_1', 0): 'wrong_text'}
 
 
 def test_collect_abcnet_fixture_both_modes(tmp_path):
-    res = O.collect(_run_dir(tmp_path, 'abcnet_samtext_lv1'), 'abcnet', 'satext_lv1', lexicon=False)
+    res = O.collect(_run_dir(tmp_path, 'abcnet_samtext_lv1'), 'abcnet', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
     assert set(res['modes']) == {'e2e_none', 'e2e_full'}
     assert all(len(m['instances']) == 4 for m in res['modes'].values())
 
 
 def test_protocol_instances_are_annotation_instances(tmp_path):
-    res = O.collect(_run_dir(tmp_path, 'testr_samtext_lv1'), 'testr', 'satext_lv1', lexicon=False)
+    res = O.collect(_run_dir(tmp_path, 'testr_samtext_lv1'), 'testr', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
     rows = OA.with_strata(res['modes']['e2e_none']['instances'], 'satext_lv1')
     assert {r['gt_text'] for r in rows} == {t['text'] for s in FIX_STEMS for t in T.load_annotations('satext_lv1')[s]}
     assert all(r['level'] == 'lv1' and r['height_bin'] for r in rows)
     bad = [dict(rows[0], gt_text='different')]
     with pytest.raises(ValueError, match='protocol GT'):
         OA.with_strata(bad, 'satext_lv1')
 
 
 # --------------------------------------------------------------------------- runner plumbing
 
 def test_build_command(tmp_path):
     cmd, name = O.build_command('testr', 'realtext', str(tmp_path), str(tmp_path / 'out'))
     assert cmd[1] == '-I' and cmd[2] == O.LAUNCH and name.startswith('real_benchmark__lvosr_')
     assert cmd[cmd.index('--use_lexicon') + 1] == 'False'
     assert cmd[cmd.index('--coco_json') + 1].endswith('real_benchmark_jul/dataset_coco_png.json')
     assert ('--remap' in cmd) == (not os.path.isdir(O.OLD_ROOT))
     cmd, name = O.build_command('abcnet', 'satext_lv3', str(tmp_path), str(tmp_path / 'o'))
     assert name.startswith('samtext_lv3__lvosr_') and '--use_lexicon' not in cmd
     with pytest.raises(ValueError):
         O.build_command('abcnet', 'satext_lv3', str(tmp_path), str(tmp_path / 'o'), lexicon=True)
 
 
 def test_expected_files_match_our_datasets():
     from looped_eval.data import dataset_pairs
     for ds, n in (('satext_lv1', 1000), ('realtext', 847)):
         files = O.expected_files(ds)
         pairs, _ = dataset_pairs(ds)
         assert len(files) == n and files == sorted(p[0] + '.png' for p in pairs)
 
 
 def test_run_refuses_wrong_image_set(tmp_path):
     (tmp_path / 'imgs').mkdir()
     (tmp_path / 'imgs' / 'x.png').write_bytes(b'')
     with pytest.raises(SystemExit, match='image names differ'):
         O.run('testr', 'satext_lv1', str(tmp_path / 'imgs'), str(tmp_path / 'out'), gpu=0)
     assert not (tmp_path / 'out').exists()
 
 
 @pytest.mark.parametrize('env', ['TESTR_tair', 'abcnet_tair'])
 def test_launcher_parses_under_env_python(env):
@@ -172,116 +173,120 @@ def test_text_height_and_strata():
 def test_transitions():
     def r(stem, ok, pred, **kw):
         return {'stem': stem, 'gt_idx': 0, 'correct': ok, 'pred': pred, **kw}
     a = [r('a', True, 'X', h='s'), r('b', False, None, h='s'), r('c', False, 'Q', h='t'), r('d', False, 'Q', h='t'),
          r('e', True, 'Y', h='t')]
     b = [r('a', True, 'X'), r('b', False, None), r('c', False, 'q'), r('d', False, 'Z'), r('e', False, None)]
     b = [dict(x, h=y['h']) for x, y in zip(b, a)]
     t = C.transition_table(a, b)['all']
     assert t == {'right->right': 1, 'wrong->right': 0, 'right->wrong': 1, 'wrong->same wrong': 2,
                  'wrong->different wrong': 1}
     by = C.transition_table(a, b, by='h')
     assert by['s']['wrong->same wrong'] == 1 and by['t']['right->wrong'] == 1
     with pytest.raises(ValueError):
         C.transition_table(a, b[:-1])
 
 
 def test_prf_bootstrap_known_answers():
     counts = [[1, 2, 2], [0, 1, 2], [2, 2, 3]]
     r = C.cluster_bootstrap_prf_diff(counts, counts, ['a', 'a', 'b'], n_boot=200)
     assert r['diff'] == 0 and r['lo'] == 0 and r['hi'] == 0
     better = [[2, 2, 2], [2, 2, 2], [3, 3, 3]]  # B perfect
     r = C.cluster_bootstrap_prf_diff(counts, better, ['a', 'b', 'c'], n_boot=500)
     p, rr, f = C.prf(3, 5, 7)
     assert r['diff'] == pytest.approx(1 - f) and r['lo'] <= r['diff'] <= r['hi'] and r['n_clusters'] == 3
 
 
 def test_compare_tair_end_to_end_synthetic():
     ann = T.load_annotations('satext_lv1')
     stems = [os.path.splitext(n)[0] for n in O.expected_files('satext_lv1')]
 
     def res(flip):
         per_image, inst = [], []
         for k, s in enumerate(stems):
             ok = [((k + i) % 3 == 0) != (flip and i == 0) for i in range(len(ann[s]))]
             per_image.append({'stem': s, 'gt_care': len(ok), 'det_care': len(ok), 'e2e_correct': sum(ok),
                               'det_correct': len(ok)})
             inst += [{'stem': s, 'gt_idx': i, 'gt_text': t['text'], 'correct': c, 'pred': t['text'] if c else None,
                       'outcome': 'correct' if c else 'missed'} for i, (t, c) in enumerate(zip(ann[s], ok))]
         unit = {'seed': 0, 'n_steps': 1, 'n_loops': 1, 'color_fix': 'adain', 'dataset': 'satext_lv1',
                 'identity': ['w', 'j']}
-        return {'spotter': 'testr', 'dataset': 'satext_lv1', 'unit': unit,
+        return {'spotter': 'testr', 'dataset': 'satext_lv1', 'unit': unit, 'expected_stems': sorted(stems),
+                'full_set': True,
                 'modes': {'e2e_none': {'per_image': per_image, 'instances': inst}}}
     a, b = res(False), res(True)
     a['images_sha256'], b['images_sha256'] = 'ha', 'hb'
     b['unit'] = dict(b['unit'], n_loops=4, tag='T')
     out = OA.compare_tair(a, b, n_boot=200, paths=('/r/a.json', '/r/b.json'))
     assert out['identity_verified'] is True and out['pairing_verified'] is True
     assert out['direction'].startswith('A -> B') and out['a']['n_loops'] == 1 and out['b']['n_loops'] == 4
     assert out['a']['path'] == '/r/a.json' and out['b']['images_sha256'] == 'hb' and out['b']['tag'] == 'T'
     other = dict(b, unit=dict(b['unit'], identity=['w2', 'j']))
     with pytest.raises(ValueError, match='different checkpoints'):
         OA.compare_tair(a, other, n_boot=10)
     with pytest.raises(ValueError, match='different checkpoints'):  # the identity override never admits this
         OA.compare_tair(a, other, n_boot=10, allow_unverified=True)
     assert OA.compare_tair(a, other, n_boot=10, same_checkpoint=False)['identity_verified'] is True
     for k, v in (('seed', 1), ('n_steps', 2), ('color_fix', 'wavelet')):  # refused even with every override
         with pytest.raises(ValueError, match=f'different {k}'):
             OA.compare_tair(a, dict(b, unit=dict(b['unit'], **{k: v})), n_boot=10, allow_unverified=True,
                             allow_unlinked=True)
     with pytest.raises(ValueError, match='distinct pass counts'):
         OA.compare_tair(a, dict(b, unit=dict(b['unit'], n_loops=1)), n_boot=10)
     with pytest.raises(ValueError, match='itself'):
         OA.compare_tair(a, a, n_boot=10)
     with pytest.raises(ValueError, match='itself'):
         OA.compare_tair(a, dict(a), n_boot=10)
     no_id = dict(b, unit=dict(b['unit'], identity=None))
     with pytest.raises(ValueError, match='no checkpoint identity'):
         OA.compare_tair(a, no_id, n_boot=10)
     r = OA.compare_tair(a, no_id, n_boot=10, allow_unverified=True)
     assert r['identity_verified'] is False and r['pairing_verified'] is True
     with pytest.raises(ValueError, match='no eval_looped unit'):
         OA.compare_tair(a, dict(b, unit=None), n_boot=10, allow_unverified=True)
     r = OA.compare_tair(a, dict(b, unit=None), n_boot=10, allow_unlinked=True)
     assert r['pairing_verified'] is False and r['identity_verified'] is False and r['b']['linked'] is False
     with pytest.raises(ValueError, match='e2e_full'):
         OA.compare_tair(a, b, mode='e2e_full', n_boot=10)
+    assert out['full_set'] is True
+    with pytest.raises(ValueError, match='different image sets'):
+        OA.compare_tair(a, dict(b, expected_stems=sorted(stems)[1:]), n_boot=10)
     t = out['transitions']['all']
     assert t['wrong->right'] + t['right->wrong'] == 1000  # instance 0 of every image flipped
     assert sum(t.values()) == 2206 and set(out['transitions']) == {'all', 'height_bin', 'length_bin', 'kind', 'level'}
     assert out['e2e_hmean_diff']['n_clusters'] == 986
 
 
 # --------------------------------------------------------------------------- region recognition
 
 def test_rectify_straight_and_curved():
     img = np.zeros((100, 200, 3), np.uint8)
     img[40:60, 20:100] = (255, 0, 0)
     img[40:60, 100:180] = (0, 0, 255)
     top = [[20 + 160 * i / 7, 40] for i in range(8)]
     bottom = [[20 + 160 * i / 7, 60] for i in range(8)][::-1]
     crop = R.rectify(img, top + bottom, out_h=32)
     assert crop.shape[0] == 32 and abs(crop.shape[1] - 256) <= 7  # 160 x 20 at height 32
     assert crop[16, 10, 0] > 200 and crop[16, -10, 2] > 200       # red left, blue right: reading order kept
     # an arc keeps the text band: a curved polygon still yields a 32-high strip
     arc_top = [[20 + 20 * i, 40 + 0.5 * (i - 3.5) ** 2] for i in range(8)]
     arc_bot = [[x, y + 20] for x, y in arc_top][::-1]
     assert R.rectify(img, arc_top + arc_bot).shape[0] == 32
 
 
 def test_region_ocr_with_fake_recogniser(tmp_path, monkeypatch):
     ann = {'sa_1_crop_0': {'0': {'text_instances': [
         {'text': 'AB', 'polygon': [[10 + 4 * i, 10] for i in range(8)] + [[10 + 4 * i, 20] for i in range(8)][::-1]},
         {'text': 'ГА', 'polygon': [[10 + 4 * i, 30] for i in range(8)] + [[10 + 4 * i, 40] for i in range(8)][::-1]},
         {'text': '7.', 'polygon': [[10 + 4 * i, 50] for i in range(8)] + [[10 + 4 * i, 60] for i in range(8)][::-1]}]}}}
     (tmp_path / 'a.json').write_text(json.dumps(ann))
     monkeypatch.setitem(T.ANNOTATIONS, 'toy', str(tmp_path / 'a.json'))
     seen = []
 
     def fake(crops):
         seen.extend(c.shape for c in crops)
         return [('ab', 0.9), ('XX', 0.5), ('1', 0.4)]
     rows = R.region_ocr({'sa_1_crop_0': np.zeros((64, 64, 3), np.uint8)}, 'toy', fake)
     assert [r['correct'] for r in rows] == [True, None, False] and all(h == 32 for h, _, _ in seen)
     assert rows[2]['instance_ned'] == 1.0 and rows[1]['in_charset'] is False and rows[1]['edits'] is None
     s = R.summarize(rows)
     assert s['n_scored'] == 2 and s['word_accuracy'] == 0.5 and s['n_out_of_charset'] == 1
@@ -371,78 +376,92 @@ def test_runners_refuse_bad_image_dirs_before_scoring(tmp_path, monkeypatch):
     # an unfinished export
     shutil.copytree(ex, tmp_path / 'x_export.partial')
     with pytest.raises(SystemExit, match='partial'):
         O.run('testr', 'toy', str(tmp_path / 'x_export.partial'), str(tmp_path / 'o4'), 0, allow_unlinked=True)
     assert calls == [] and not (tmp_path / 'o1').exists()
 
 
 def test_unlinked_override_marks_result(tmp_path, monkeypatch, capsys):
     E, TC, argv, out, ex = _exported_unit(tmp_path, monkeypatch)
     import shutil
     shutil.copytree(ex, tmp_path / 'ext')
     monkeypatch.setattr(O.subprocess, 'call', lambda *a, **k: 0)
     monkeypatch.setattr(O, 'collect', lambda *a, **k: {'protocol': {}, 'modes': {}, 'lexicon_invalid': False})
     O.main(['--images', str(tmp_path / 'ext'), '--dataset', 'toy', '--spotter', 'testr', '--out',
             str(tmp_path / 'o'), '--gpu', '0', '--allow_unlinked_images'])
     res = json.loads((tmp_path / 'o' / 'result.json').read_text())
     assert res['linked'] is False and res['unit'] is None
     assert O.UNLINKED_BANNER in capsys.readouterr().out
     # a linked export scores as linked
     O.main(['--images', str(ex), '--dataset', 'toy', '--spotter', 'testr', '--out', str(tmp_path / 'o2'), '--gpu', '0'])
     assert json.loads((tmp_path / 'o2' / 'result.json').read_text())['linked'] is True
 
 
 def test_export_rename_happens_after_summary(tmp_path, monkeypatch):
     E, TC, argv, out, ex = _exported_unit(tmp_path, monkeypatch)
     # simulate a crash between the summary write and the rename: the next run finishes the rename
     os.replace(ex, str(ex) + '.partial')
     TC._run(E, monkeypatch, argv + ['--export_images'])
     assert ex.is_dir() and not os.path.exists(str(ex) + '.partial')
     # ... but only if the .partial content matches the hash recorded in the summary
     os.replace(ex, str(ex) + '.partial')
     (tmp_path / 'out' / 'ck_ema' / 'toy' / 'seed0_steps1_loops1_nofix_export.partial' / 'a.png').write_bytes(b'x')
     with pytest.raises(SystemExit, match='no matching .partial'):
         TC._run(E, monkeypatch, argv + ['--export_images'])
 
 
 def test_lexicon_invalid_drops_e2e_full(tmp_path):
     d = _run_dir(tmp_path, 'abcnet_samtext_lv1')
     with open(os.path.join(d, 'run.log'), 'a') as f:
         f.write('[07/13 02:20:56] adet WARNING: Full lexicon/pair file not found for x at y or z\n')
-    res = O.collect(d, 'abcnet', 'satext_lv1', lexicon=False)
+    res = O.collect(d, 'abcnet', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
     assert res['lexicon_invalid'] and 'e2e_full' not in res['protocol'] and 'e2e_full' not in res['modes']
     assert 'e2e_none' in res['modes']
     with pytest.raises(ValueError, match='e2e_full'):
         OA.compare_tair(res, dict(res, images_sha256='other'), mode='e2e_full', n_boot=10)
 
 
 def test_instance_set_and_polygons_validated():
     ann = T.load_annotations('satext_lv1')
     # an image with two instances that share the same string
     stem = next(s for s, inst in ann.items() if len(inst) >= 2 and inst[0]['text'] == inst[1]['text'])
     rows = [{'stem': stem, 'gt_idx': i, 'gt_text': t['text'], 'polygon': t['polygon']} for i, t in enumerate(ann[stem])]
     C.validate_instances(rows, 'satext_lv1', [stem], 'polygon', 1e-6)
     swapped = [dict(rows[0], polygon=rows[1]['polygon']), dict(rows[1], polygon=rows[0]['polygon'])] + rows[2:]
     with pytest.raises(ValueError, match='px from annotation'):
         C.validate_instances(swapped, 'satext_lv1', [stem], 'polygon', 1e-6)
     with pytest.raises(ValueError, match='missing'):
         C.validate_instances(rows[1:], 'satext_lv1', [stem], 'polygon', 1e-6)
     with pytest.raises(ValueError, match='duplicate'):
         C.validate_instances(rows + rows[:1], 'satext_lv1', [stem], 'polygon', 1e-6)
     with pytest.raises(ValueError, match='GT text'):
         C.validate_instances([dict(rows[0], gt_text='?')] + rows[1:], 'satext_lv1', [stem], 'polygon', 1e-6)
 
 
 def test_protocol_details_validated(tmp_path):
     d = _run_dir(tmp_path, 'testr_samtext_lv1')
     p = os.path.join(d, 'details', 'sa_827563_crop_0.json')
     j = json.load(open(p))
     a, b = j['unmatched_gt']  # '3' and '4': swap their polygons
     a['gt_points'], b['gt_points'] = b['gt_points'], a['gt_points']
     json.dump(j, open(p, 'w'))
     with pytest.raises(ValueError, match='px from annotation'):
-        O.collect(d, 'testr', 'satext_lv1', lexicon=False)
+        O.collect(d, 'testr', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
     j['unmatched_gt'] = [b]  # one instance missing
     b['gt_points'] = a['gt_points']
     json.dump(j, open(p, 'w'))
     with pytest.raises(ValueError, match='missing'):
-        O.collect(d, 'testr', 'satext_lv1', lexicon=False)
+        O.collect(d, 'testr', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
+
+
+def test_whole_image_omission_is_caught(tmp_path):
+    # the default expected set is the whole dataset (from the coco json), not what the output contains
+    with pytest.raises(ValueError, match='lacks 997 expected images'):
+        O.collect(_run_dir(tmp_path, 'testr_samtext_lv1'), 'testr', 'satext_lv1', lexicon=False)
+    # an image absent from BOTH summary.csv and the details is caught against the recorded set
+    d = _run_dir(tmp_path / 'x', 'testr_samtext_lv1')
+    os.remove(os.path.join(d, 'details', 'sa_828073_crop_1.json'))
+    csv_p = os.path.join(d, 'details', 'summary.csv')
+    lines = [x for x in open(csv_p).read().splitlines() if not x.startswith('sa_828073_crop_1,')]
+    open(csv_p, 'w').write('\n'.join(lines) + '\n')
+    with pytest.raises(ValueError, match='lacks 1 expected images'):
+        O.collect(d, 'testr', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)

exec
/bin/bash -lc 'git show --format=fuller --no-ext-diff --unified=80 1624b24 -- looped_eval/ocr_abcnet.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
commit 1624b244d62a576aeb1dbe234bf9dcc5d961dad0
Author:     paulcho98 <paul.hyunbin@gmail.com>
AuthorDate: Sat Dec 12 14:23:34 2026 +0900
Commit:     paulcho98 <paul.hyunbin@gmail.com>
CommitDate: Sat Dec 12 14:23:34 2026 +0900

    Region recogniser review round 1 and OCR completeness: full expected image set, strict agreement check, CPU smoke-only
    
    Both OCR paths validate against the dataset's complete expected image
    set (from the protocol's coco json, not from the output); limited runs
    record the exact set requested and processed, and comparisons require
    identical recorded sets. The agreement check refuses limited or CPU
    results, requires a region row for every matched spotting instance,
    compares case-folded raw strings, and exits non-zero on failure. Region
    results need a linked unit with a checkpoint identity. CPU mode is
    smoke-only and marked not reportable (the spotter's CPU BezierAlign
    omits the aligned half-pixel shift its CUDA path applies). Rows record
    the maximum pointwise fit deviation and a poor_fit flag.
    
    Not yet reviewed.

diff --git a/looped_eval/ocr_abcnet.py b/looped_eval/ocr_abcnet.py
index fe94e4c..3eb8b5c 100644
--- a/looped_eval/ocr_abcnet.py
+++ b/looped_eval/ocr_abcnet.py
@@ -1,143 +1,204 @@
 """Recognition inside ground-truth regions with ABCNet v2's own recogniser (runner, parsing, agreement).
 
 Runs looped_eval/tair/abcnet_regions.py in the abcnet_tair env, with the same conventions as the
 spotting runner (looped_eval.ocr_tair): isolated start, private working directory under --out, path
 translation while /mnt/dataset1/hyunbin/TAIR_eval is missing, image names checked against the coco
 json, and the eval_looped unit (checkpoint identity, seed, pass count) recorded from the export dir.
 
   python -m looped_eval.ocr_abcnet --images <unit>_export --dataset satext_lv1 --gpu 6 --out <unit>_abcnet_regions
 
 result.json: rows (one per ground-truth instance, the ocr_regions row format: stem, gt_idx, gt_text,
 pred, confidence, correct, cer, strata ... plus bezier fit info), summary (word accuracy, CER),
 unit, images_sha256. Compare two runs with looped_eval.ocr_analyze.compare_region_rows.
 
-Integration check for the first GPU session (agreement): on the instances that ABCNet v2's spotting
+Integration check for the first GPU session (agreement): on EVERY instance that ABCNet v2's spotting
 run matched to a ground-truth instance (IoU > 0.5), compare the region recogniser's string with the
-string the spotter recognised from its own proposal. Pre-registered failure criteria (either fails
-the integration): (A) case-insensitive exact agreement < 0.80 over all matched instances; (B) among
-instances the spotting protocol read correctly, the region recogniser reads < 0.90 correctly.
+string the spotter recognised from its own proposal. Only a full, reportable (GPU) region run is
+accepted. Pre-registered failure criteria (either fails the integration; the command then exits
+non-zero after writing agreement.json):
+  (A) agreement < 0.80, where agreement means the two raw decoded strings are equal after case
+      folding only (str.casefold; no other normalisation: 'WORD!' and 'WORD' disagree);
+  (B) among instances the spotting protocol scored correct (its own transcription_match rule), the
+      region recogniser is correct by OUR scoring rule (ocr_common.word_correct) in < 0.90 of them.
+
+CPU mode (--device cpu) is a smoke test only and needs --cpu_smoke: the CPU BezierAlign forward lacks
+the aligned -0.5 offset of the CUDA kernel, so CPU crops are shifted by half a feature pixel. Its
+output is marked not reportable and is refused by collect(), agreement() and comparisons unless
+explicitly allowed for tests. The recorded CPU fixtures under tests/fixtures/abcnet_regions test
+decoding and plumbing only, not geometry; the first GPU agreement run is the geometry check.
 """
 import argparse
 import json
 import os
 import subprocess
 import time
 
-from looped_eval.ocr_common import normalize, validate_instances
+from looped_eval.ocr_common import validate_instances
 from looped_eval.ocr_regions import score_row, summarize
 from looped_eval.ocr_tair import (CONDA, OLD_ROOT, SPOTTERS, TAIR_DATASETS, TAIR_ROOT, UNLINKED_BANNER,
-                                  expected_files, linked_unit)
+                                  all_stems, coco_files, expected_files, linked_unit)
 from looped_eval.text_regions import ANNOTATIONS, instances_for
 
 SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tair', 'abcnet_regions.py')
 AGREE_MIN, PROTOCOL_CORRECT_MIN = 0.80, 0.90
 REGION_POLYGON_TOL = 1e-6  # the recogniser echoes the annotation polygon it used
 
 
-def build_command(dataset, image_dir, out_dir, device='cuda', limit=None):
+def build_command(dataset, image_dir, out_dir, device='cuda', limit=None, cpu_smoke=False):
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
+    if device == 'cpu':
+        if not cpu_smoke:
+            raise SystemExit('--device cpu is a smoke test only: pass --cpu_smoke (output not reportable)')
+        cmd += ['--cpu_smoke']
     if not os.path.isdir(OLD_ROOT):
         cmd += ['--remap', f'{OLD_ROOT}={TAIR_ROOT}']
     return cmd
 
 
-def collect(regions_jsonl, dataset):
-    """Raw recogniser lines -> scored rows (checked against our annotations) and a summary."""
+def requested_stems(dataset, limit=None):
+    """The images a run is asked to process: all of the dataset, or with --limit N the first N in the
+    protocol loader's (coco json) order, which is the order the child visits them."""
+    files = coco_files(dataset)
+    return sorted(os.path.splitext(n)[0] for n in (files[:limit] if limit else files))
+
+
+def collect(regions_jsonl, dataset, expected_stems=None, allow_smoke=False):
+    """Raw recogniser lines -> (scored rows, summary, run info), checked against our annotations.
+
+    expected_stems: the images the run was asked to process, recorded by the runner (requested_stems),
+    default every image of the dataset; never inferred from the output. The child's manifest of
+    processed images (<regions_jsonl>.images.json) must equal it, and every annotated instance of every
+    expected image must appear exactly once with the annotation's string and polygon. Zero rows is an
+    error. A non-reportable (CPU smoke) run is refused unless allow_smoke."""
+    with open(regions_jsonl + '.images.json') as f:
+        info = json.load(f)
+    if not info.get('reportable') and not allow_smoke:
+        raise ValueError(f'{regions_jsonl}: CPU smoke output (device {info.get("device")}) is not reportable')
     with open(regions_jsonl, encoding='utf-8') as f:
         raw = [json.loads(line) for line in f]
-    stems = sorted({r['stem'] for r in raw})
-    # exactly the annotated instances of these images, once each, with the annotation's string and polygon
-    validate_instances(raw, dataset, stems, 'polygon', REGION_POLYGON_TOL)
-    ann = dict(zip(stems, instances_for(dataset, stems)))
+    if not raw:
+        raise ValueError(f'{regions_jsonl}: no rows')
+    full = all_stems(dataset)
+    expected = sorted(full if expected_stems is None else expected_stems)
+    if not expected or not set(expected) <= set(full):
+        raise ValueError(f'{regions_jsonl}: expected stems empty or outside {dataset}')
+    processed = info['images']
+    if len(set(processed)) != len(processed) or sorted(processed) != expected:
+        raise ValueError(f'{regions_jsonl}: processed {len(processed)} images, expected exactly {len(expected)} '
+                         f'(missing {sorted(set(expected) - set(processed))[:3]}, '
+                         f'extra {sorted(set(processed) - set(expected))[:3]})')
+    # every annotated instance of every expected image, once each, with string and polygon
+    validate_instances(raw, dataset, expected, 'polygon', REGION_POLYGON_TOL)
+    ann = dict(zip(expected, instances_for(dataset, expected)))
     rows = []
     for r in raw:
         row = score_row(r['stem'], r['gt_idx'], ann[r['stem']][r['gt_idx']], r['pred'], r['confidence'], dataset)
-        row.update(fit_rms=r['fit_rms'], vertical=r['vertical'], reversed=r['reversed'])
+        row.update(fit_rms=r['fit_rms'], fit_max=r['fit_max'], poor_fit=r['poor_fit'], vertical=r['vertical'],
+                   reversed=r['reversed'])
         rows.append(row)
-    return rows, summarize(rows)
+    return rows, summarize(rows), {'device': info['device'], 'reportable': bool(info['reportable']),
+                                   'limit': info.get('limit'), 'n_processed_images': len(processed),
+                                   'expected_stems': expected, 'full_set': expected == full}
 
 
 def agreement(region_result, tair_result, mode='e2e_none'):
-    """Region recogniser vs the ABCNet v2 spotting run on the same images, on the instances the spotter
-    matched."""
+    """Region recogniser vs the ABCNet v2 spotting run on the same images, on every instance the
+    spotter matched (see the module docstring for the pre-registered criteria)."""
     if tair_result['spotter'] != 'abcnet':
         raise ValueError('agreement is defined against an ABCNet v2 spotting run')
+    if region_result.get('limit') or not region_result.get('reportable'):
+        raise ValueError('agreement needs a full, reportable (GPU) region run, not a limited or CPU smoke run')
     for k in ('dataset', 'images_sha256'):
         if region_result[k] != tair_result[k]:
             raise ValueError(f'region and spotting runs differ in {k}')
     reg = {(r['stem'], r['gt_idx']): r for r in region_result['rows']}
     matched = [i for i in tair_result['modes'][mode]['instances'] if i['outcome'] != 'missed']
     pairs = [(i, reg[(i['stem'], i['gt_idx'])]) for i in matched if (i['stem'], i['gt_idx']) in reg]
-    if not pairs:
-        raise ValueError('no matched instance in common')
-    same = [normalize(i['pred']) == normalize(r['pred']) for i, r in pairs]
-    prot_ok = [r for i, r in pairs if i['correct']]
+    if not matched or len(pairs) != len(matched):
+        raise ValueError(f'{len(matched)} matched spotting instances but {len(pairs)} have a region row')
+    same = [(i['pred'] or '').casefold() == (r['pred'] or '').casefold() for i, r in pairs]
+    prot_ok = [r for i, r in pairs if i['correct'] and r['correct'] is not None]
     a = sum(same) / len(same)
     b = (sum(1 for r in prot_ok if r['correct']) / len(prot_ok)) if prot_ok else None
-    return {'n_matched': len(pairs), 'agreement': a, 'n_protocol_correct': len(prot_ok),
-            'region_correct_given_protocol_correct': b,
+    return {'n_spotting_matched': len(matched), 'n_compared': len(pairs), 'agreement': a,
+            'n_protocol_correct': len(prot_ok), 'region_correct_given_protocol_correct': b,
+            'definitions': {'agreement': 'raw decoded strings equal after str.casefold() only',
+                            'protocol_correct': "the spotting protocol's own match (transcription_match)",
+                            'region_correct': 'ocr_common.word_correct (our normalisation)'},
             'criteria': {'agreement_min': AGREE_MIN, 'region_correct_given_protocol_correct_min': PROTOCOL_CORRECT_MIN},
             'passed': a >= AGREE_MIN and (b is None or b >= PROTOCOL_CORRECT_MIN)}
 
 
-def run(dataset, image_dir, out_dir, gpu, device='cuda', limit=None, allow_unlinked=False):
+def run(dataset, image_dir, out_dir, gpu, device='cuda', limit=None, allow_unlinked=False, cpu_smoke=False):
+    if device == 'cpu' and not cpu_smoke:
+        raise SystemExit('--device cpu is a smoke test only: pass --cpu_smoke (output not reportable)')
     unit, fp = linked_unit(image_dir, dataset, allow_unlinked)
     names = expected_files(dataset)
     if os.path.exists(os.path.join(out_dir, 'result.json')):
         raise SystemExit(f'{out_dir}/result.json exists; use a new --out')
     work = os.path.join(out_dir, 'work')
     os.makedirs(work, exist_ok=False)
-    cmd = build_command(dataset, image_dir, out_dir, device, limit)
+    cmd = build_command(dataset, image_dir, out_dir, device, limit, cpu_smoke)
     env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if device == 'cpu' else str(gpu))
     t0 = time.time()
     with open(os.path.join(out_dir, 'run.log'), 'w') as log:
         rc = subprocess.call(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
     if rc != 0:
         raise SystemExit(f'ABCNet v2 region recognition on {dataset} failed (rc={rc}); see {out_dir}/run.log')
-    rows, summary = collect(os.path.join(out_dir, 'regions.jsonl'), dataset)
+    rows, summary, info = collect(os.path.join(out_dir, 'regions.jsonl'), dataset,
+                                  expected_stems=requested_stems(dataset, limit), allow_smoke=cpu_smoke)
     res = {'recogniser': 'abcnet_v2_gt_regions', 'dataset': dataset, 'limit': limit, 'summary': summary,
+           'device': info['device'], 'reportable': info['reportable'], 'n_processed_images': info['n_processed_images'],
+           'expected_stems': info['expected_stems'], 'full_set': info['full_set'],
            'rows': rows, 'unit': unit, 'linked': unit is not None, 'n_images': len(names),
            'images': os.path.realpath(image_dir), 'images_sha256': fp, 'command': cmd,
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
+    p.add_argument('--cpu_smoke', action='store_true', help='required for --device cpu; output not reportable')
     p.add_argument('--limit', type=int, default=None)
     p.add_argument('--agreement_with', default=None, help='result.json of an ABCNet v2 spotting run on the same images')
     p.add_argument('--allow_unlinked_images', action='store_true',
                    help='score an image directory that is not an eval_looped export (result marked unlinked)')
     a = p.parse_args(argv)
-    res = run(a.dataset, a.images, a.out, a.gpu, a.device, a.limit, a.allow_unlinked_images)
+    if a.agreement_with and (a.limit or a.device == 'cpu'):
+        p.error('--agreement_with needs a full GPU run (no --limit, no --device cpu)')
+    res = run(a.dataset, a.images, a.out, a.gpu, a.device, a.limit, a.allow_unlinked_images, a.cpu_smoke)
     if not res['linked']:
         print(UNLINKED_BANNER)
+    if not res['reportable']:
+        print('CPU SMOKE RUN: not reportable (BezierAlign CPU geometry differs from the GPU protocol)')
     print(json.dumps(res['summary'], indent=1))
     if a.agreement_with:
         with open(a.agreement_with) as f:
             ag = agreement(res, json.load(f))
         print(json.dumps(ag, indent=1))
         with open(os.path.join(a.out, 'agreement.json'), 'w') as f:
             json.dump(ag, f, indent=1)
+        if not ag['passed']:
+            raise SystemExit(f'AGREEMENT CHECK FAILED (see {a.out}/agreement.json): integration not validated')
 
 
 if __name__ == '__main__':
     main()

exec
/bin/bash -lc 'git show 1624b24:looped_eval/ocr_abcnet.py | wc -l' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
204

exec
/bin/bash -lc 'git show 1624b24:tests/test_eval_abcnet.py | wc -l' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
322

exec
/bin/bash -lc 'git show 1624b24:looped_eval/tair/bezier.py | wc -l' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc 'git show 1624b24:looped_eval/ocr_analyze.py | wc -l' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc 'git show 1624b24:tests/test_eval_ocr.py | wc -l' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc 'git show 1624b24:looped_eval/tair/abcnet_regions.py | wc -l' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
91

 succeeded in 0ms:
196

exec
/bin/bash -lc 'git show 1624b24:looped_eval/ocr_common.py | wc -l' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc 'git show 1624b24:looped_eval/ocr_regions.py | wc -l' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc 'git show 1624b24:looped_eval/ocr_tair.py | wc -l' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
467

 succeeded in 0ms:
191

 succeeded in 0ms:
78

 succeeded in 0ms:
200

 succeeded in 0ms:
297

exec
/bin/bash -lc 'git show 1624b24:looped_eval/ocr_common.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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
/bin/bash -lc 'git show 1624b24:looped_eval/ocr_analyze.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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
   151	    checks = check_pairing(res_a, res_b, same_checkpoint, allow_unverified, allow_unlinked)
   152	    checks['full_set'] = check_stem_sets(res_a, res_b)
   153	    return {**_header(res_a, res_b, paths, checks), 'recogniser': res_a['recogniser'], 'dataset': res_a['dataset'],
   154	            **compare_region_rows(res_a['rows'], res_b['rows'], res_a['dataset'], n_boot, seed)}
   155	
   156	
   157	def main(argv=None):
   158	    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
   159	    p.add_argument('--a', required=True, help='result.json of run A (e.g. 1 pass)')
   160	    p.add_argument('--b', required=True, help='result.json of run B')
   161	    p.add_argument('--mode', default='e2e_none', choices=['e2e_none', 'e2e_full'])
   162	    p.add_argument('--n_boot', type=int, default=10000)
   163	    p.add_argument('--out', default=None)
   164	    p.add_argument('--control', action='store_true', help='B is a different (control) checkpoint')
   165	    p.add_argument('--allow_unverified_identity', action='store_true')
   166	    p.add_argument('--allow_unlinked', action='store_true', help='runs without eval_looped units (marked)')
   167	    a = p.parse_args(argv)
   168	    if os.path.realpath(a.a) == os.path.realpath(a.b):
   169	        raise SystemExit('comparing a result with itself')
   170	    with open(a.a) as f:
   171	        ra = json.load(f)
   172	    with open(a.b) as f:
   173	        rb = json.load(f)
   174	    kw = dict(same_checkpoint=not a.control, allow_unverified=a.allow_unverified_identity,
   175	              allow_unlinked=a.allow_unlinked, paths=(os.path.realpath(a.a), os.path.realpath(a.b)))
   176	    if 'spotter' in ra:
   177	        res = compare_tair(ra, rb, a.mode, a.n_boot, **kw)
   178	        head = res['e2e_hmean_diff']
   179	    else:
   180	        res = compare_regions(ra, rb, a.n_boot, **kw)
   181	        head = res['accuracy_diff']
   182	    if not res['pairing_verified']:
   183	        print('UNLINKED RUN(S): pairing and checkpoint identity not verified')
   184	    elif not res['identity_verified']:
   185	        print('CHECKPOINT IDENTITY NOT VERIFIED')
   186	    print(json.dumps({k: res[k] for k in ('direction', 'a', 'b')}, indent=1))
   187	    print(json.dumps(head, indent=1))
   188	    print(json.dumps(res['transitions']['all'], indent=1))
   189	    if a.out:
   190	        with open(a.out, 'w') as f:
   191	            json.dump(res, f, indent=1, allow_nan=False)
   192	    return res
   193	
   194	
   195	if __name__ == '__main__':
   196	    main()

exec
/bin/bash -lc 'git show 1624b24:looped_eval/ocr_regions.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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

exec
/bin/bash -lc 'git show 1624b24:looped_eval/ocr_abcnet.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
   120	    for k in ('dataset', 'images_sha256'):
   121	        if region_result[k] != tair_result[k]:
   122	            raise ValueError(f'region and spotting runs differ in {k}')
   123	    reg = {(r['stem'], r['gt_idx']): r for r in region_result['rows']}
   124	    matched = [i for i in tair_result['modes'][mode]['instances'] if i['outcome'] != 'missed']
   125	    pairs = [(i, reg[(i['stem'], i['gt_idx'])]) for i in matched if (i['stem'], i['gt_idx']) in reg]
   126	    if not matched or len(pairs) != len(matched):
   127	        raise ValueError(f'{len(matched)} matched spotting instances but {len(pairs)} have a region row')
   128	    same = [(i['pred'] or '').casefold() == (r['pred'] or '').casefold() for i, r in pairs]
   129	    prot_ok = [r for i, r in pairs if i['correct'] and r['correct'] is not None]
   130	    a = sum(same) / len(same)
   131	    b = (sum(1 for r in prot_ok if r['correct']) / len(prot_ok)) if prot_ok else None
   132	    return {'n_spotting_matched': len(matched), 'n_compared': len(pairs), 'agreement': a,
   133	            'n_protocol_correct': len(prot_ok), 'region_correct_given_protocol_correct': b,
   134	            'definitions': {'agreement': 'raw decoded strings equal after str.casefold() only',
   135	                            'protocol_correct': "the spotting protocol's own match (transcription_match)",
   136	                            'region_correct': 'ocr_common.word_correct (our normalisation)'},
   137	            'criteria': {'agreement_min': AGREE_MIN, 'region_correct_given_protocol_correct_min': PROTOCOL_CORRECT_MIN},
   138	            'passed': a >= AGREE_MIN and (b is None or b >= PROTOCOL_CORRECT_MIN)}
   139	
   140	
   141	def run(dataset, image_dir, out_dir, gpu, device='cuda', limit=None, allow_unlinked=False, cpu_smoke=False):
   142	    if device == 'cpu' and not cpu_smoke:
   143	        raise SystemExit('--device cpu is a smoke test only: pass --cpu_smoke (output not reportable)')
   144	    unit, fp = linked_unit(image_dir, dataset, allow_unlinked)
   145	    names = expected_files(dataset)
   146	    if os.path.exists(os.path.join(out_dir, 'result.json')):
   147	        raise SystemExit(f'{out_dir}/result.json exists; use a new --out')
   148	    work = os.path.join(out_dir, 'work')
   149	    os.makedirs(work, exist_ok=False)
   150	    cmd = build_command(dataset, image_dir, out_dir, device, limit, cpu_smoke)
   151	    env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if device == 'cpu' else str(gpu))
   152	    t0 = time.time()
   153	    with open(os.path.join(out_dir, 'run.log'), 'w') as log:
   154	        rc = subprocess.call(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
   155	    if rc != 0:
   156	        raise SystemExit(f'ABCNet v2 region recognition on {dataset} failed (rc={rc}); see {out_dir}/run.log')
   157	    rows, summary, info = collect(os.path.join(out_dir, 'regions.jsonl'), dataset,
   158	                                  expected_stems=requested_stems(dataset, limit), allow_smoke=cpu_smoke)
   159	    res = {'recogniser': 'abcnet_v2_gt_regions', 'dataset': dataset, 'limit': limit, 'summary': summary,
   160	           'device': info['device'], 'reportable': info['reportable'], 'n_processed_images': info['n_processed_images'],
   161	           'expected_stems': info['expected_stems'], 'full_set': info['full_set'],
   162	           'rows': rows, 'unit': unit, 'linked': unit is not None, 'n_images': len(names),
   163	           'images': os.path.realpath(image_dir), 'images_sha256': fp, 'command': cmd,
   164	           'wall_seconds': time.time() - t0}
   165	    tmp = os.path.join(out_dir, 'result.json.tmp')
   166	    with open(tmp, 'w') as f:
   167	        json.dump(res, f, indent=1, allow_nan=False, ensure_ascii=False)
   168	    os.replace(tmp, os.path.join(out_dir, 'result.json'))
   169	    return res
   170	
   171	
   172	def main(argv=None):
   173	    p = argparse.ArgumentParser(description='ABCNet v2 recognition inside ground-truth regions')
   174	    p.add_argument('--images', required=True)
   175	    p.add_argument('--dataset', required=True, choices=sorted(TAIR_DATASETS))
   176	    p.add_argument('--out', required=True)
   177	    p.add_argument('--gpu', required=True)
   178	    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
   179	    p.add_argument('--cpu_smoke', action='store_true', help='required for --device cpu; output not reportable')
   180	    p.add_argument('--limit', type=int, default=None)
   181	    p.add_argument('--agreement_with', default=None, help='result.json of an ABCNet v2 spotting run on the same images')
   182	    p.add_argument('--allow_unlinked_images', action='store_true',
   183	                   help='score an image directory that is not an eval_looped export (result marked unlinked)')
   184	    a = p.parse_args(argv)
   185	    if a.agreement_with and (a.limit or a.device == 'cpu'):
   186	        p.error('--agreement_with needs a full GPU run (no --limit, no --device cpu)')
   187	    res = run(a.dataset, a.images, a.out, a.gpu, a.device, a.limit, a.allow_unlinked_images, a.cpu_smoke)
   188	    if not res['linked']:
   189	        print(UNLINKED_BANNER)
   190	    if not res['reportable']:
   191	        print('CPU SMOKE RUN: not reportable (BezierAlign CPU geometry differs from the GPU protocol)')
   192	    print(json.dumps(res['summary'], indent=1))
   193	    if a.agreement_with:
   194	        with open(a.agreement_with) as f:
   195	            ag = agreement(res, json.load(f))
   196	        print(json.dumps(ag, indent=1))
   197	        with open(os.path.join(a.out, 'agreement.json'), 'w') as f:
   198	            json.dump(ag, f, indent=1)
   199	        if not ag['passed']:
   200	            raise SystemExit(f'AGREEMENT CHECK FAILED (see {a.out}/agreement.json): integration not validated')
   201	
   202	
   203	if __name__ == '__main__':
   204	    main()

exec
/bin/bash -lc 'git show 1624b24:looped_eval/tair/abcnet_regions.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
    25	confidence, rec (indices), bezier (network-input coordinates), fit_rms, fit_max, poor_fit, vertical,
    26	reversed; and <out>.images.json: the processed images, limit, device and whether the output is
    27	reportable. CPU mode (--device cpu --cpu_smoke) is a smoke test of decoding and plumbing only: the CPU
    28	BezierAlign forward (adet/layers/csrc/BezierAlign/BezierAlign_cpu.cpp) omits the aligned -0.5 offset
    29	that BezierAlign_cuda.cu applies (BezierAlign defaults to aligned=True), shifting the sampled features
    30	by half a feature pixel, so CPU output is never reportable.
    31	Python 3.8 compatible.
    32	"""
    33	import argparse
    34	import importlib.util
    35	import json
    36	import math
    37	import os
    38	import sys
    39	
    40	sys.dont_write_bytecode = True
    41	HERE = os.path.dirname(os.path.abspath(__file__))
    42	
    43	
    44	def _load(name):
    45	    """Our helper modules, loaded by path so nothing is added to sys.path (no shadowing)."""
    46	    spec = importlib.util.spec_from_file_location('lvosr_' + name, os.path.join(HERE, name + '.py'))
    47	    mod = importlib.util.module_from_spec(spec)
    48	    spec.loader.exec_module(mod)
    49	    return mod
    50	
    51	
    52	EOS = 96  # MODEL.BATEXT.VOC_SIZE: end/pad index of the attention decoder (output size VOC_SIZE + 1)
    53	
    54	
    55	def confidence(logp_steps, eos=EOS):
    56	    """Geometric mean of the per-step max probability up to and including the first end token.
    57	    logp_steps: list of per-step lists of log-probabilities (one vector per step)."""
    58	    tot, n = 0.0, 0
    59	    for lp in logp_steps:
    60	        k = max(range(len(lp)), key=lambda i: lp[i])
    61	        tot += lp[k]
    62	        n += 1
    63	        if k == eos:
    64	            break
    65	    return math.exp(tot / n) if n else 0.0
    66	
    67	
    68	def syncbn_to_bn(module):
    69	    """CPU only: SyncBatchNorm refuses CPU tensors even in eval mode. In eval mode both compute
    70	    batch_norm with the running statistics, so swapping in BatchNorm2d with the same parameters and
    71	    buffers leaves the outputs unchanged."""
    72	    import torch
    73	    for name, child in module.named_children():
    74	        if isinstance(child, torch.nn.SyncBatchNorm):
    75	            bn = torch.nn.BatchNorm2d(child.num_features, child.eps, child.momentum, child.affine,
    76	                                      child.track_running_stats)
    77	            bn.load_state_dict(child.state_dict())
    78	            bn.eval()
    79	            setattr(module, name, bn)
    80	        else:
    81	            syncbn_to_bn(child)
    82	    return module
    83	
    84	
    85	def main():
    86	    p = argparse.ArgumentParser()
    87	    for k in ('repo', 'config', 'weights', 'name', 'coco_json', 'image_root', 'annotations', 'output_dir', 'out'):
    88	        p.add_argument('--' + k, required=True)
    89	    p.add_argument('--remap', default=None, metavar='OLD=NEW')
    90	    p.add_argument('--device', default='cuda')
    91	    p.add_argument('--cpu_smoke', action='store_true',
    92	                   help='required for --device cpu: smoke test only, output marked not reportable '
    93	                        '(BezierAlign_cpu.cpp forward omits the aligned -0.5 shift the CUDA kernel applies)')
    94	    p.add_argument('--limit', type=int, default=None, help='first N images only (smoke)')
    95	    p.add_argument('--dump_fixture', default=None, help='write rec indices + per-step log-probs (tests)')
    96	    a = p.parse_args()
    97	    if a.device == 'cpu' and not a.cpu_smoke:
    98	        p.error('--device cpu is a smoke test only: pass --cpu_smoke')
    99	    launch = _load('launch')
   100	    bez = _load('bezier')
   101	    if a.remap:
   102	        old, new = a.remap.split('=', 1)
   103	        launch.install_remap(old, new)
   104	    sys.path.insert(0, a.repo)
   105	    assert os.path.realpath(os.getcwd()) != os.path.realpath(a.repo), 'run from a private working directory'
   106	
   107	    spec = importlib.util.spec_from_file_location('tair_train_net', os.path.join(a.repo, 'tools', 'train_net.py'))
   108	    tn = importlib.util.module_from_spec(spec)
   109	    spec.loader.exec_module(tn)
   110	    import torch
   111	    import adet
   112	    from adet.checkpoint import AdetCheckpointer
   113	    from adet.data.builtin import metadata_text
   114	    from adet.data.datasets.text import register_text_instances
   115	    from adet.evaluation.text_evaluation_all import TextEvaluator
   116	    from detectron2.engine import default_argument_parser
   117	    from detectron2.structures import Instances
   118	    assert os.path.realpath(adet.__file__).startswith(os.path.realpath(a.repo))
   119	    register_text_instances(a.name, metadata_text, a.coco_json, a.image_root)
   120	    args = default_argument_parser().parse_args(
   121	        ['--eval-only', '--config-file', a.config, 'DATASETS.TEST', "('%s',)" % a.name,
   122	         'MODEL.WEIGHTS', a.weights, 'OUTPUT_DIR', a.output_dir, 'MODEL.DEVICE', a.device])
   123	    cfg = tn.setup(args)
   124	    assert cfg.MODEL.BATEXT.VOC_SIZE == EOS and cfg.MODEL.BATEXT.USE_AET, 'unexpected recogniser config'
   125	    model = tn.Trainer.build_model(cfg)
   126	    AdetCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(cfg.MODEL.WEIGHTS, resume=False)
   127	    model.eval()
   128	    if a.device == 'cpu':
   129	        syncbn_to_bn(model)
   130	    evaluator = TextEvaluator(a.name, cfg, False, a.output_dir)  # for its decode() only
   131	
   132	    steps = []
   133	    model.roi_heads.recognizer.attention.register_forward_hook(
   134	        lambda m, inp, out: steps.append(out[0].detach().float().cpu()))
   135	
   136	    with open(a.annotations) as f:
   137	        ann = json.load(f)
   138	    loader = tn.Trainer.build_test_loader(cfg, a.name)
   139	    fixture = []
   140	    n_img = 0
   141	    processed = []
   142	    with open(a.out + '.tmp', 'w') as fout, torch.no_grad():
   143	        for batch in loader:
   144	            assert len(batch) == 1
   145	            inp = batch[0]
   146	            stem = inp['image_id']
   147	            inst = [t for k, v in ann[stem].items() if isinstance(v, dict) for t in v.get('text_instances', [])]
   148	            _, H, W = inp['image'].shape
   149	            sx, sy = W / float(inp['width']), H / float(inp['height'])
   150	            fitted = [bez.polygon_to_bezier(t['polygon']) for t in inst]
   151	            top = torch.tensor([bez.scale_bezier(b, sx, sy) for b, _ in fitted], dtype=torch.float32,
   152	                               device=model.device)
   153	            images = model.preprocess_image(batch)
   154	            features = model.backbone(images.tensor)
   155	            prop = Instances(images.image_sizes[0])
   156	            prop.top_feat = top
   157	            del steps[:]
   158	            results, _ = model.roi_heads(images, features, [prop], None)
   159	            recs = results[0].recs.cpu()
   160	            assert recs.shape[0] == len(inst) and len(steps) == recs.shape[1], (recs.shape, len(steps))
   161	            lp = torch.stack(steps, 0)  # (25 steps, N, 97)
   162	            assert torch.equal(lp.argmax(-1).t().to(recs.dtype), recs), 'hooked log-probs disagree with recs'
   163	            for i, (t, (b, info)) in enumerate(zip(inst, fitted)):
   164	                row = {'stem': stem, 'gt_idx': i, 'gt_text': t['text'], 'polygon': t['polygon'],
   165	                       'pred': evaluator.decode(recs[i]),
   166	                       'confidence': confidence(lp[:, i].tolist()), 'rec': [int(c) for c in recs[i]],
   167	                       'bezier': [float(v) for v in top[i].cpu()], 'scale': [sx, sy], **info}
   168	                fout.write(json.dumps(row, ensure_ascii=False) + '\n')
   169	                if a.dump_fixture and len(fixture) < 8:
   170	                    fixture.append({'rec': row['rec'], 'logp': lp[:, i].tolist(), 'pred': row['pred'],
   171	                                    'confidence': row['confidence']})
   172	            n_img += 1
   173	            processed.append(stem)
   174	            if a.limit and n_img >= a.limit:
   175	                break
   176	    if n_img == 0:
   177	        sys.exit('ABCNET_REGIONS_FAILED: no image was processed')
   178	    # manifest of what was processed: the collector validates the rows against it
   179	    with open(a.out + '.images.json.tmp', 'w') as f:
   180	        json.dump({'images': processed, 'limit': a.limit, 'device': a.device,
   181	                   'reportable': a.device != 'cpu'}, f)
   182	    os.replace(a.out + '.images.json.tmp', a.out + '.images.json')
   183	    os.replace(a.out + '.tmp', a.out)
   184	    if a.dump_fixture:
   185	        with open(a.dump_fixture, 'w') as f:
   186	            json.dump({'ctlabels': evaluator.CTLABELS, 'voc_size': evaluator.voc_size, 'items': fixture}, f)
   187	    print('ABCNET_REGIONS_DONE images=%d out=%s' % (n_img, a.out), flush=True)
   188	
   189	
   190	if __name__ == '__main__':
   191	    main()

exec
/bin/bash -lc "git show 1624b24:looped_eval/ocr_analyze.py | nl -ba | sed -n '89,158p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
   151	    checks = check_pairing(res_a, res_b, same_checkpoint, allow_unverified, allow_unlinked)
   152	    checks['full_set'] = check_stem_sets(res_a, res_b)
   153	    return {**_header(res_a, res_b, paths, checks), 'recogniser': res_a['recogniser'], 'dataset': res_a['dataset'],
   154	            **compare_region_rows(res_a['rows'], res_b['rows'], res_a['dataset'], n_boot, seed)}
   155	
   156	
   157	def main(argv=None):
   158	    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])

exec
/bin/bash -lc 'git show 1624b24:looped_eval/tair/bezier.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
    20	POOR_FIT_REL = 0.10  # poor_fit: a polygon point lies farther than 10% of the text height from its curve
    21	# (flags 10 of 2206 SA-Text and 5 of 1857 Real-Text instances; worst 22.6 px on a 95-px-high word)
    22	
    23	
    24	def signed_area(points):
    25	    p = np.asarray(points, dtype=np.float64)
    26	    x, y = p[:, 0], p[:, 1]
    27	    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    28	
    29	
    30	def chord_params(points):
    31	    p = np.asarray(points, dtype=np.float64)
    32	    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    33	    return d / d[-1] if d[-1] > 0 else np.linspace(0.0, 1.0, len(p))
    34	
    35	
    36	def bernstein(t):
    37	    t = np.asarray(t, dtype=np.float64)[:, None]
    38	    return np.concatenate([(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t ** 2 * (1 - t), t ** 3], axis=1)
    39	
    40	
    41	def fit_cubic(points, iters=5, grid=512):
    42	    """Least-squares cubic Bezier through ordered points: (4, 2) control points. Starts from chord-length
    43	    parameters, then re-parameterises each inner point to its nearest point on the current curve
    44	    (kept monotone; end points stay at 0 and 1) and refits, `iters` times."""
    45	    p = np.asarray(points, dtype=np.float64)
    46	    t = chord_params(p)
    47	    ctrl, _, _, _ = np.linalg.lstsq(bernstein(t), p, rcond=None)
    48	    tg = np.linspace(0.0, 1.0, grid)
    49	    for _ in range(iters):
    50	        curve = eval_cubic(ctrl, tg)
    51	        t = tg[np.argmin(np.linalg.norm(p[:, None] - curve[None], axis=2), axis=1)]
    52	        t[0], t[-1] = 0.0, 1.0
    53	        t = np.maximum.accumulate(t)
    54	        ctrl, _, _, _ = np.linalg.lstsq(bernstein(t), p, rcond=None)
    55	    return ctrl, t
    56	
    57	
    58	def eval_cubic(ctrl, t):
    59	    return bernstein(t) @ np.asarray(ctrl, dtype=np.float64)
    60	
    61	
    62	def polygon_to_bezier(polygon):
    63	    """16-point polygon -> (16,) ABCNet bezier [top p0..p3, bottom stored reading-end first], plus info:
    64	    {'reversed': bool, 'fit_rms' / 'fit_max': rms / max distance of the polygon points to their fitted
    65	     curves, 'poor_fit': fit_max > POOR_FIT_REL x text height, 'vertical': top chord steeper than 45 degrees}."""
    66	    p = np.asarray(polygon, dtype=np.float64)
    67	    if p.shape != (16, 2) or not np.isfinite(p).all():
    68	        raise ValueError(f'expected a 16-point polygon of finite coordinates, got shape {p.shape}')
    69	    if signed_area(p) == 0:
    70	        raise ValueError('polygon has zero area')
    71	    reversed_ = signed_area(p) < 0
    72	    if reversed_:
    73	        p = p[::-1]
    74	    top, bottom = p[:8], p[8:]
    75	    (ct, tt), (cb, tb) = fit_cubic(top), fit_cubic(bottom)
    76	    res = np.concatenate([eval_cubic(ct, tt) - top, eval_cubic(cb, tb) - bottom])
    77	    chord = top[-1] - top[0]
    78	    dev = np.sqrt((res ** 2).sum(1))
    79	    height = float(np.linalg.norm(p[:8] - p[::-1][:8], axis=1).mean())
    80	    info = {'reversed': bool(reversed_), 'fit_rms': float(np.sqrt((dev ** 2).mean())), 'fit_max': float(dev.max()),
    81	            'poor_fit': bool(dev.max() > POOR_FIT_REL * height),
    82	            'vertical': bool(abs(chord[1]) > abs(chord[0]))}
    83	    return np.concatenate([ct, cb]).reshape(16), info
    84	
    85	
    86	def scale_bezier(bezier, sx, sy):
    87	    """Map control points from image coordinates to the network input (test-time resize factors)."""
    88	    b = np.asarray(bezier, dtype=np.float64).reshape(8, 2).copy()
    89	    b[:, 0] *= sx
    90	    b[:, 1] *= sy
    91	    return b.reshape(16)

exec
/bin/bash -lc "git show 1624b24:looped_eval/ocr_tair.py | nl -ba | sed -n '1,180p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc "git show 1624b24:looped_eval/ocr_tair.py | nl -ba | sed -n '181,340p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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

exec
/bin/bash -lc "git show 1624b24:tests/test_eval_ocr.py | nl -ba | sed -n '280,480p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
   421	
   422	
   423	def test_instance_set_and_polygons_validated():
   424	    ann = T.load_annotations('satext_lv1')
   425	    # an image with two instances that share the same string
   426	    stem = next(s for s, inst in ann.items() if len(inst) >= 2 and inst[0]['text'] == inst[1]['text'])
   427	    rows = [{'stem': stem, 'gt_idx': i, 'gt_text': t['text'], 'polygon': t['polygon']} for i, t in enumerate(ann[stem])]
   428	    C.validate_instances(rows, 'satext_lv1', [stem], 'polygon', 1e-6)
   429	    swapped = [dict(rows[0], polygon=rows[1]['polygon']), dict(rows[1], polygon=rows[0]['polygon'])] + rows[2:]
   430	    with pytest.raises(ValueError, match='px from annotation'):
   431	        C.validate_instances(swapped, 'satext_lv1', [stem], 'polygon', 1e-6)
   432	    with pytest.raises(ValueError, match='missing'):
   433	        C.validate_instances(rows[1:], 'satext_lv1', [stem], 'polygon', 1e-6)
   434	    with pytest.raises(ValueError, match='duplicate'):
   435	        C.validate_instances(rows + rows[:1], 'satext_lv1', [stem], 'polygon', 1e-6)
   436	    with pytest.raises(ValueError, match='GT text'):
   437	        C.validate_instances([dict(rows[0], gt_text='?')] + rows[1:], 'satext_lv1', [stem], 'polygon', 1e-6)
   438	
   439	
   440	def test_protocol_details_validated(tmp_path):
   441	    d = _run_dir(tmp_path, 'testr_samtext_lv1')
   442	    p = os.path.join(d, 'details', 'sa_827563_crop_0.json')
   443	    j = json.load(open(p))
   444	    a, b = j['unmatched_gt']  # '3' and '4': swap their polygons
   445	    a['gt_points'], b['gt_points'] = b['gt_points'], a['gt_points']
   446	    json.dump(j, open(p, 'w'))
   447	    with pytest.raises(ValueError, match='px from annotation'):
   448	        O.collect(d, 'testr', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
   449	    j['unmatched_gt'] = [b]  # one instance missing
   450	    b['gt_points'] = a['gt_points']
   451	    json.dump(j, open(p, 'w'))
   452	    with pytest.raises(ValueError, match='missing'):
   453	        O.collect(d, 'testr', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
   454	
   455	
   456	def test_whole_image_omission_is_caught(tmp_path):
   457	    # the default expected set is the whole dataset (from the coco json), not what the output contains
   458	    with pytest.raises(ValueError, match='lacks 997 expected images'):
   459	        O.collect(_run_dir(tmp_path, 'testr_samtext_lv1'), 'testr', 'satext_lv1', lexicon=False)
   460	    # an image absent from BOTH summary.csv and the details is caught against the recorded set
   461	    d = _run_dir(tmp_path / 'x', 'testr_samtext_lv1')
   462	    os.remove(os.path.join(d, 'details', 'sa_828073_crop_1.json'))
   463	    csv_p = os.path.join(d, 'details', 'summary.csv')
   464	    lines = [x for x in open(csv_p).read().splitlines() if not x.startswith('sa_828073_crop_1,')]
   465	    open(csv_p, 'w').write('\n'.join(lines) + '\n')
   466	    with pytest.raises(ValueError, match='lacks 1 expected images'):
   467	        O.collect(d, 'testr', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)

exec
/bin/bash -lc 'git ls-tree -r --name-only 1624b24 tests/fixtures' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
tests/fixtures/abcnet_regions/fixture.json
tests/fixtures/abcnet_regions/regions_hq_2images.jsonl
tests/fixtures/abcnet_regions/regions_hq_2images.jsonl.images.json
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

exec
/bin/bash -lc "git show 1624b24:tests/test_eval_abcnet.py | nl -ba | sed -n '1,360p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
   239	    return {'dataset': 'satext_lv1', 'images_sha256': 'h', 'rows': rows, 'limit': None, 'reportable': True, **kw}
   240	
   241	
   242	def _tair(preds, corrects):
   243	    inst = [{'stem': 's', 'gt_idx': i, 'pred': p, 'correct': c, 'outcome': 'missed' if p is None else
   244	             ('correct' if c else 'wrong_text')} for i, (p, c) in enumerate(zip(preds, corrects))]
   245	    return {'spotter': 'abcnet', 'dataset': 'satext_lv1', 'images_sha256': 'h', 'modes': {'e2e_none': {'instances': inst}}}
   246	
   247	
   248	ROWS = [{'stem': 's', 'gt_idx': i, 'pred': p, 'correct': c} for i, (p, c) in
   249	        enumerate([('ABC', True), ('XY', False), ('Q', True), ('W', True), ('Z', True)])]
   250	
   251	
   252	def test_agreement_criteria():
   253	    ok = OB.agreement(_region(ROWS), _tair(['abc', 'XY', 'Q', 'W', None], [True, False, True, True, False]))
   254	    assert ok['n_spotting_matched'] == ok['n_compared'] == 4 and ok['agreement'] == 1.0 and ok['passed']
   255	    assert 'casefold' in ok['definitions']['agreement']
   256	    bad = OB.agreement(_region(ROWS), _tair(['abc', 'XX', 'P', 'V', 'Z'], [True, False, True, True, True]))
   257	    assert bad['agreement'] == pytest.approx(2 / 5) and not bad['passed']
   258	    # case folding only: punctuation is not normalised away
   259	    rows = [dict(ROWS[0], pred='WORD!')]
   260	    assert OB.agreement(_region(rows), _tair(['word'], [False]))['agreement'] == 0.0
   261	    assert OB.agreement(_region(rows), _tair(['word!'], [False]))['agreement'] == 1.0
   262	    with pytest.raises(ValueError, match='images_sha256'):
   263	        OB.agreement(_region(ROWS, images_sha256='other'), _tair(['a'] * 5, [True] * 5))
   264	
   265	
   266	def test_agreement_refuses_partial_inputs():
   267	    t = _tair(['abc', 'XY', 'Q', 'W', 'Z'], [True, False, True, True, True])
   268	    with pytest.raises(ValueError, match='full, reportable'):
   269	        OB.agreement(_region(ROWS, limit=50), t)
   270	    with pytest.raises(ValueError, match='full, reportable'):
   271	        OB.agreement(_region(ROWS, reportable=False), t)
   272	    with pytest.raises(ValueError, match='5 matched spotting instances but 4'):
   273	        OB.agreement(_region(ROWS[:4]), t)  # a matched instance without a region row
   274	
   275	
   276	def test_failed_agreement_exits_nonzero(tmp_path, monkeypatch):
   277	    region = dict(_region(ROWS), summary={}, linked=True)
   278	    monkeypatch.setattr(OB, 'run', lambda *a, **k: region)
   279	    (tmp_path / 'tair.json').write_text(json.dumps(_tair(['abc', 'XX', 'P', 'V', 'Z'], [True] * 5)))
   280	    (tmp_path / 'o').mkdir()
   281	    with pytest.raises(SystemExit, match='AGREEMENT CHECK FAILED'):
   282	        OB.main(['--images', 'x', '--dataset', 'satext_lv1', '--out', str(tmp_path / 'o'), '--gpu', '0',
   283	                 '--agreement_with', str(tmp_path / 'tair.json')])
   284	    assert json.loads((tmp_path / 'o' / 'agreement.json').read_text())['passed'] is False
   285	    with pytest.raises(SystemExit):  # limited or CPU runs cannot be combined with the agreement check
   286	        OB.main(['--images', 'x', '--dataset', 'satext_lv1', '--out', str(tmp_path / 'o'), '--gpu', '0',
   287	                 '--limit', '5', '--agreement_with', str(tmp_path / 'tair.json')])
   288	
   289	
   290	def test_unlinked_region_results(tmp_path, monkeypatch):
   291	    import shutil
   292	    sys.path.insert(0, os.path.join(ROOT, 'tests'))
   293	    import test_eval_ocr as TO
   294	    E, TC, argv, out, ex = TO._exported_unit(tmp_path, monkeypatch)
   295	    shutil.copytree(ex, tmp_path / 'ext')
   296	    with pytest.raises(SystemExit, match='no eval_looped unit'):
   297	        OB.run('toy', str(tmp_path / 'ext'), str(tmp_path / 'o1'), 0)
   298	    monkeypatch.setattr(OB.subprocess, 'call', lambda *a, **k: 0)
   299	    monkeypatch.setitem(T.ANNOTATIONS, 'toy', 'not-read-collect-is-faked')
   300	    monkeypatch.setattr(OB, 'collect', lambda *a, **k: ([], {}, {'device': 'cuda', 'reportable': True,
   301	                                                                 'limit': None, 'n_processed_images': 3,
   302	                                                                 'expected_stems': ['a', 'b', 'c'],
   303	                                                                 'full_set': True}))
   304	    res = OB.run('toy', str(tmp_path / 'ext'), str(tmp_path / 'o2'), 0, allow_unlinked=True)
   305	    assert res['linked'] is False and res['unit'] is None
   306	    linked = OB.run('toy', str(ex), str(tmp_path / 'o3'), 0)
   307	    assert linked['linked'] is True and linked['unit']['identity']
   308	    from looped_eval import ocr_analyze as OA
   309	    with pytest.raises(ValueError, match='not comparable'):
   310	        OA.compare_regions(res, linked, allow_unlinked=True, allow_unverified=True)
   311	    with pytest.raises(ValueError, match='not reportable'):
   312	        OA.compare_regions(dict(linked, reportable=False), dict(linked, images_sha256='x'))
   313	
   314	
   315	def test_regions_script_parses_under_env_python():
   316	    py = f'{O.CONDA}/abcnet_tair/bin/python'
   317	    if not os.path.isfile(py):
   318	        pytest.skip('abcnet_tair not present')
   319	    for f in (OB.SCRIPT, os.path.join(os.path.dirname(OB.SCRIPT), 'bezier.py')):
   320	        r = subprocess.run([py, '-I', '-c', 'import ast,sys; ast.parse(open(sys.argv[1]).read())', f],
   321	                           capture_output=True, text=True)
   322	        assert r.returncode == 0, r.stderr

exec
/bin/bash -lc "git grep -n -E \"reportable|expected_stems|full_set|fit_max|poor_fit|agreement\\(|compare_regions\\(|compare_tair\\(|collect\\(\" 1624b24 -- ':"'!tests/*'"' ':"'!project/*'"'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
1624b24:inference_vosr.py:494:    gc.collect()
1624b24:inference_vosr_onestep.py:499:    gc.collect()
1624b24:looped_eval/ocr_abcnet.py:16:string the spotter recognised from its own proposal. Only a full, reportable (GPU) region run is
1624b24:looped_eval/ocr_abcnet.py:26:output is marked not reportable and is refused by collect(), agreement() and comparisons unless
1624b24:looped_eval/ocr_abcnet.py:60:            raise SystemExit('--device cpu is a smoke test only: pass --cpu_smoke (output not reportable)')
1624b24:looped_eval/ocr_abcnet.py:74:def collect(regions_jsonl, dataset, expected_stems=None, allow_smoke=False):
1624b24:looped_eval/ocr_abcnet.py:77:    expected_stems: the images the run was asked to process, recorded by the runner (requested_stems),
1624b24:looped_eval/ocr_abcnet.py:81:    error. A non-reportable (CPU smoke) run is refused unless allow_smoke."""
1624b24:looped_eval/ocr_abcnet.py:84:    if not info.get('reportable') and not allow_smoke:
1624b24:looped_eval/ocr_abcnet.py:85:        raise ValueError(f'{regions_jsonl}: CPU smoke output (device {info.get("device")}) is not reportable')
1624b24:looped_eval/ocr_abcnet.py:91:    expected = sorted(full if expected_stems is None else expected_stems)
1624b24:looped_eval/ocr_abcnet.py:105:        row.update(fit_rms=r['fit_rms'], fit_max=r['fit_max'], poor_fit=r['poor_fit'], vertical=r['vertical'],
1624b24:looped_eval/ocr_abcnet.py:108:    return rows, summarize(rows), {'device': info['device'], 'reportable': bool(info['reportable']),
1624b24:looped_eval/ocr_abcnet.py:110:                                   'expected_stems': expected, 'full_set': expected == full}
1624b24:looped_eval/ocr_abcnet.py:113:def agreement(region_result, tair_result, mode='e2e_none'):
1624b24:looped_eval/ocr_abcnet.py:118:    if region_result.get('limit') or not region_result.get('reportable'):
1624b24:looped_eval/ocr_abcnet.py:119:        raise ValueError('agreement needs a full, reportable (GPU) region run, not a limited or CPU smoke run')
1624b24:looped_eval/ocr_abcnet.py:143:        raise SystemExit('--device cpu is a smoke test only: pass --cpu_smoke (output not reportable)')
1624b24:looped_eval/ocr_abcnet.py:157:    rows, summary, info = collect(os.path.join(out_dir, 'regions.jsonl'), dataset,
1624b24:looped_eval/ocr_abcnet.py:158:                                  expected_stems=requested_stems(dataset, limit), allow_smoke=cpu_smoke)
1624b24:looped_eval/ocr_abcnet.py:160:           'device': info['device'], 'reportable': info['reportable'], 'n_processed_images': info['n_processed_images'],
1624b24:looped_eval/ocr_abcnet.py:161:           'expected_stems': info['expected_stems'], 'full_set': info['full_set'],
1624b24:looped_eval/ocr_abcnet.py:179:    p.add_argument('--cpu_smoke', action='store_true', help='required for --device cpu; output not reportable')
1624b24:looped_eval/ocr_abcnet.py:190:    if not res['reportable']:
1624b24:looped_eval/ocr_abcnet.py:191:        print('CPU SMOKE RUN: not reportable (BezierAlign CPU geometry differs from the GPU protocol)')
1624b24:looped_eval/ocr_abcnet.py:195:            ag = agreement(res, json.load(f))
1624b24:looped_eval/ocr_analyze.py:96:    if res_a.get('expected_stems') is None or res_b.get('expected_stems') is None:
1624b24:looped_eval/ocr_analyze.py:98:    if res_a['expected_stems'] != res_b['expected_stems']:
1624b24:looped_eval/ocr_analyze.py:100:    return bool(res_a.get('full_set') and res_b.get('full_set'))
1624b24:looped_eval/ocr_analyze.py:103:def compare_tair(res_a, res_b, mode='e2e_none', n_boot=10000, seed=0, same_checkpoint=True,
1624b24:looped_eval/ocr_analyze.py:112:    checks['full_set'] = check_stem_sets(res_a, res_b)
1624b24:looped_eval/ocr_analyze.py:116:    images = set(res_a['expected_stems'])  # the recorded image set (the whole dataset for real runs)
1624b24:looped_eval/ocr_analyze.py:140:def compare_regions(res_a, res_b, n_boot=10000, seed=0, same_checkpoint=True, allow_unverified=False,
1624b24:looped_eval/ocr_analyze.py:147:        if not r.get('reportable'):
1624b24:looped_eval/ocr_analyze.py:148:            raise ValueError('a region run is not reportable (CPU smoke run)')
1624b24:looped_eval/ocr_analyze.py:152:    checks['full_set'] = check_stem_sets(res_a, res_b)
1624b24:looped_eval/ocr_analyze.py:177:        res = compare_tair(ra, rb, a.mode, a.n_boot, **kw)
1624b24:looped_eval/ocr_analyze.py:180:        res = compare_regions(ra, rb, a.n_boot, **kw)
1624b24:looped_eval/ocr_tair.py:135:def collect(out_dir, spotter, dataset, lexicon, expected_stems=None):
1624b24:looped_eval/ocr_tair.py:138:    expected_stems: the images the run was asked to score; default (and always for real runs) every
1624b24:looped_eval/ocr_tair.py:141:    details. A subset is only for tests on recorded fixtures and is recorded as such (full_set false)."""
1624b24:looped_eval/ocr_tair.py:145:    stems = set(full if expected_stems is None else expected_stems)
1624b24:looped_eval/ocr_tair.py:171:            'expected_stems': sorted(stems), 'full_set': stems == set(full),
1624b24:looped_eval/ocr_tair.py:266:    res = collect(out_dir, spotter, dataset, lexicon)
1624b24:looped_eval/tair/abcnet_regions.py:25:confidence, rec (indices), bezier (network-input coordinates), fit_rms, fit_max, poor_fit, vertical,
1624b24:looped_eval/tair/abcnet_regions.py:27:reportable. CPU mode (--device cpu --cpu_smoke) is a smoke test of decoding and plumbing only: the CPU
1624b24:looped_eval/tair/abcnet_regions.py:30:by half a feature pixel, so CPU output is never reportable.
1624b24:looped_eval/tair/abcnet_regions.py:92:                   help='required for --device cpu: smoke test only, output marked not reportable '
1624b24:looped_eval/tair/abcnet_regions.py:181:                   'reportable': a.device != 'cpu'}, f)
1624b24:looped_eval/tair/bezier.py:20:POOR_FIT_REL = 0.10  # poor_fit: a polygon point lies farther than 10% of the text height from its curve
1624b24:looped_eval/tair/bezier.py:64:    {'reversed': bool, 'fit_rms' / 'fit_max': rms / max distance of the polygon points to their fitted
1624b24:looped_eval/tair/bezier.py:65:     curves, 'poor_fit': fit_max > POOR_FIT_REL x text height, 'vertical': top chord steeper than 45 degrees}."""
1624b24:looped_eval/tair/bezier.py:80:    info = {'reversed': bool(reversed_), 'fit_rms': float(np.sqrt((dev ** 2).mean())), 'fit_max': float(dev.max()),
1624b24:looped_eval/tair/bezier.py:81:            'poor_fit': bool(dev.max() > POOR_FIT_REL * height),
1624b24:train_vosr.py:699:            gc.collect()
1624b24:train_vosr.py:752:                    gc.collect()
1624b24:train_vosr.py:883:    gc.collect()
1624b24:train_vosr_distill.py:927:            gc.collect()
1624b24:train_vosr_distill.py:1011:                    gc.collect()
1624b24:train_vosr_distill.py:1147:    gc.collect()

codex
Two edge cases need direct confirmation beyond the committed tests: whether Detectron2’s loader order really matches the COCO order used to define `--limit`, and whether agreement rejects a spotting result explicitly marked as a subset. I’m also replaying the parser on the full real TAIR directories, not just the three-image fixtures.
exec
/bin/bash -lc 'git diff 1624b24''^ 1624b24 -- eval_looped.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
exec
/bin/bash -lc "rg -n \"real output|Real-Text|TESTR|ABCNet|output_dir|result_dir|run.log|0\\.4147|0\\.3808|0\\.4597|0\\.5263\" project/reviews/gate2_ocr_r2_out.md" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
15:Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (git branch `looped`). Round 1 reviewed commit 47611d5 ("Add OCR secondary evaluation ..."); your report is `project/reviews/gate2_ocr_r1_out.md` (final answer near the end): findings OC-01 to OC-07. The fixes are in ONE commit whose subject starts with "OCR review round 1:"; find it with `git log --oneline -10` and review `git show <sha>` together with the resulting files at that commit (`git show <sha>:<path>`). Between 47611d5 and the fix commit there are other commits: two already-reviewed ones (diagnostics identity fix, training-side fix) and one with its own review in progress, "Add recognition inside ground-truth text regions with ABCNet v2's recogniser" (files `looped_eval/tair/bezier.py`, `looped_eval/tair/abcnet_regions.py`, `looped_eval/ocr_abcnet.py`). The fix commit touches those region files where the row format changed; review those hunks for consistency with the OC fixes, but the region recogniser's geometry is not under review here. Ignore the working tree. External material (read-only, not project code): `/mnt/nvme1n1/hyunbin/TAIR_eval/`.
29:2. Regressions from this commit: the evaluator's pixels and metrics, manifest and resume behaviour for units already on disk (no exported units exist yet), the parsing of real existing TAIR outputs (re-check that recomputed scores still equal the logged ones on a real output directory), and consistency between the changed row formats and every consumer in the tree at that commit.
41:e234947 Add recognition inside ground-truth text regions with ABCNet v2's recogniser
86:- The TAIR installation: `/mnt/nvme1n1/hyunbin/TAIR_eval/` (`README.md`, `TESTR/`, `ABCNetv2/`, `gt_data/`; conda envs `TESTR_tair`, `abcnet_tair`). Its code and develop-installs contain absolute paths under `/mnt/dataset1/hyunbin/TAIR_eval`, which no longer exists; the tree now lives under `/mnt/nvme1n1/hyunbin/TAIR_eval`.
87:- Benchmark data: see `project/plan.md` section 11.1; annotations at `/mnt/nvme1n1/unit_dataset/satext/test_ann.json` and the Real-Text annotation the code points at.
92:3. `looped_eval/ocr_tair.py` parses the protocol's outputs: headline scores from the log's `copypaste:` blocks; per-image counts from `summary.csv`, from which P/R/F are recomputed (including a "restricted" variant using only this dataset's images, relevant because TESTR's Real-Text ground-truth zip holds 932 samples of which 85 are not among the 847 images); per-ground-truth-instance outcomes from the details files (matched and correct, matched with wrong text, missed). It links an export directory back to its unit's checkpoint identity, seed and pass count.
100:- The launcher: does it really leave the TAIR installation unwritten (scratch files, bytecode, caches, output dirs, the working directory assumptions in the spotters' code)? Does the path translation risk translating a path it should not, or missing one, such that the evaluator silently uses a wrong or empty ground truth or lexicon? Does the registered name select the right ground truth for each level and for Real-Text in BOTH spotters? Anything that differs from what `train_net.py --eval-only` does (config, weights, test-time settings, lexicon flag) and would change scores relative to the user's documented protocol.
101:- Parsing: do the recomputed P/R/F from per-image counts reproduce the protocol's printed scores on the fixtures and on a real existing output directory under the TAIR installation (use one to check)? Is the "restricted" variant computed correctly and clearly labelled as different from the protocol's number? Per-instance mapping: is "instance i of an image in the protocol's zip equals annotation instance i" actually enforced or merely assumed, and what happens when it fails? Handling of images with no detections, no ground truth, duplicates, and of the details layout for TESTR lexicon runs (assumed, not observed).
113:I’ll anchor the review to the exact commit object and read every listed file from that tree, not the working tree. I’ll then cross-check the launcher against both TAIR spotters, replay parsing on fixtures and one real output, and run the commit’s tests in an isolated snapshot if the environment permits it.
144: tests/fixtures/tair/abcnet_samtext_lv1/run.log     |  19 ++
149: tests/fixtures/tair/testr_samtext_lv1/run.log      |  10 +
161:    (TESTR and ABCNet v2) without modifying that installation: a launcher run
387:The launcher checks selected 1,000-file SA GT and 932-file TESTR / 847-file ABCNet Real-Text GT exactly as intended, and the TAIR installation’s file inventory/mtimes were unchanged across all four checks. I’m doing the final regression run for the pre-existing evaluator and consolidating only issues that can change a reported number or attribution.
410:p='/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv1/v1_baseline'
464:Failure scenario: ABCNet can continue with an absent or empty lexicon, making “full lexicon” results effectively non-lexicon results. The code detects that condition but still permits comparison and reporting under `e2e_full`.
504:- Runtime registration selected SA GT with 1,000 files, TESTR Real-Text July GT with 932 files, and ABCNet Real-Text October GT with 847 files.
505:- Both launcher environments loaded `adet` from the intended TAIR checkout, used the documented configs/weights, and preserved level/Real-Text evaluator dispatch.
507:- Real TESTR and ABCNet outputs recomputed exactly to logged four-decimal scores. For TESTR Real-Text, the 932-image protocol gives F=0.5263 while the clearly labelled 847-image restricted result gives F=0.5509.
508:- An existing TESTR lexicon output uses the assumed direct details layout and parsed as 1,000 images/2,206 instances.
509:- Actual GT line ordering matches all 2,206 SA-Text instances and all 1,857 included Real-Text instances in both GT zips; polygons match after reversed traversal, within 0.5 px for quantized SA-Text and exactly for Real-Text.
511:- Region recognition excludes the 38 non-ASCII SA-Text instances from accuracy/CER and paired accuracy; Real-Text has none.
512:- Dataset-aware source parsing covers every stem and produces 986 SA-Text and 235 Real-Text source clusters.
522:A full TESTR/ABCNet model forward on a newly exported unit, real-model export pixel generation, end-to-end score equivalence for the new launcher, and full-inference scratch cleanup/write behavior were not executed. Launcher setup, evaluator construction, GT/lexicon remapping, and installation immutability were checked without loading a model.
574:Failure scenario: ABCNet can continue with an absent or empty lexicon, making “full lexicon” results effectively non-lexicon results. The code detects that condition but still permits comparison and reporting under `e2e_full`.
614:- Runtime registration selected SA GT with 1,000 files, TESTR Real-Text July GT with 932 files, and ABCNet Real-Text October GT with 847 files.
615:- Both launcher environments loaded `adet` from the intended TAIR checkout, used the documented configs/weights, and preserved level/Real-Text evaluator dispatch.
617:- Real TESTR and ABCNet outputs recomputed exactly to logged four-decimal scores. For TESTR Real-Text, the 932-image protocol gives F=0.5263 while the clearly labelled 847-image restricted result gives F=0.5509.
618:- An existing TESTR lexicon output uses the assumed direct details layout and parsed as 1,000 images/2,206 instances.
619:- Actual GT line ordering matches all 2,206 SA-Text instances and all 1,857 included Real-Text instances in both GT zips; polygons match after reversed traversal, within 0.5 px for quantized SA-Text and exactly for Real-Text.
621:- Region recognition excludes the 38 non-ASCII SA-Text instances from accuracy/CER and paired accuracy; Real-Text has none.
622:- Dataset-aware source parsing covers every stem and produces 986 SA-Text and 235 Real-Text source clusters.
632:A full TESTR/ABCNet model forward on a newly exported unit, real-model export pixel generation, end-to-end score equivalence for the new launcher, and full-inference scratch cleanup/write behavior were not executed. Launcher setup, evaluator construction, GT/lexicon remapping, and installation immutability were checked without loading a model.
1192: SA-Text and both Real-Text zips), so outcomes from both analyses refer to the same instance.
1369: Real-Text instances). Rectification maps each of the 7 quadrilaterals (top i, top i+1, bottom i+1,
1462: """TAIR text-spotting protocol (TESTR, ABCNet v2) on one directory of restored images, and parsing.
1472: Outputs in --out: run.log, work/ (their scratch, deleted by their code), details/, result.json:
1475:     They differ only for TESTR on real_benchmark: its July GT zip has 932 samples, 85 of which are
1499:     'testr': dict(python=f'{CONDA}/TESTR_tair/bin/python', repo=f'{TAIR_ROOT}/TESTR',
1500:                   config='configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml',
1502:     'abcnet': dict(python=f'{CONDA}/abcnet_tair/bin/python', repo=f'{TAIR_ROOT}/ABCNetv2',
1547:     else:  # ABCNet v2 scores both in one run
1595:     with open(os.path.join(out_dir, 'run.log'), encoding='utf-8', errors='replace') as f:
1598:     # ABCNet v2 writes details per lexicon mode into sub-directories; TESTR directly.
1643:            '--image_root', os.path.realpath(image_dir), '--output_dir', os.path.join(out_dir, 'd2')]
1647:         raise ValueError('ABCNet v2 scores with and without lexicon in one run; do not pass --lexicon')
1714:     with open(os.path.join(out_dir, 'run.log'), 'w') as log:
1717:         raise SystemExit(f'{spotter} on {dataset} failed (rc={rc}); see {out_dir}/run.log')
1740:     p.add_argument('--lexicon', action='store_true', help='TESTR only: lexicon-constrained run')
1951:     5	SA-Text and both Real-Text zips), so outcomes from both analyses refer to the same instance.
2156:     6	Real-Text instances). Rectification maps each of the 7 quadrilaterals (top i, top i+1, bottom i+1,
2229:     1	"""Recognition inside ground-truth regions with ABCNet v2's own recogniser (runner, parsing, agreement).
2242:    14	Integration check for the first GPU session (agreement): on the instances that ABCNet v2's spotting
2272:    44	           '--annotations', ANNOTATIONS[dataset], '--output_dir', os.path.join(out_dir, 'd2'),
2298:    70	    """Region recogniser vs the ABCNet v2 spotting run on the same images, on the instances the spotter
2301:    73	        raise ValueError('agreement is defined against an ABCNet v2 spotting run')
2330:   102	    with open(os.path.join(out_dir, 'run.log'), 'w') as log:
2333:   105	        raise SystemExit(f'ABCNet v2 region recognition on {dataset} failed (rc={rc}); see {out_dir}/run.log')
2347:   119	    p = argparse.ArgumentParser(description='ABCNet v2 recognition inside ground-truth regions')
2354:   126	    p.add_argument('--agreement_with', default=None, help='result.json of an ABCNet v2 spotting run on the same images')
2391:     1	"""TAIR text-spotting protocol (TESTR, ABCNet v2) on one directory of restored images, and parsing.
2401:    11	Outputs in --out: run.log, work/ (their scratch, deleted by their code), details/, result.json:
2404:    14	    They differ only for TESTR on real_benchmark: its July GT zip has 932 samples, 85 of which are
2427:    37	    'testr': dict(python=f'{CONDA}/TESTR_tair/bin/python', repo=f'{TAIR_ROOT}/TESTR',
2428:    38	                  config='configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml',
2430:    40	    'abcnet': dict(python=f'{CONDA}/abcnet_tair/bin/python', repo=f'{TAIR_ROOT}/ABCNetv2',
2475:    85	    else:  # ABCNet v2 scores both in one run
2518:   128	    with open(os.path.join(out_dir, 'run.log'), encoding='utf-8', errors='replace') as f:
2521:   131	    # ABCNet v2 writes details per lexicon mode into sub-directories; TESTR directly.
2561:   171	           '--image_root', os.path.realpath(image_dir), '--output_dir', os.path.join(out_dir, 'd2')]
2565:   175	        raise ValueError('ABCNet v2 scores with and without lexicon in one run; do not pass --lexicon')
2629:   239	    with open(os.path.join(out_dir, 'run.log'), 'w') as log:
2632:   242	        raise SystemExit(f'{spotter} on {dataset} failed (rc={rc}); see {out_dir}/run.log')
2650:   260	    p.add_argument('--lexicon', action='store_true', help='TESTR only: lexicon-constrained run')
2667:/bin/bash -lc 'rg -n "lexicon/pair file not found|lexicon file at|was empty|lexicon_invalid|LEXICON" /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2 | head -100' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
2669:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_agentic_v2_q3.sh:36:        TEST.USE_LEXICON ${lex}
2670:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_gpu3.sh:11:        TEST.USE_LEXICON False
2671:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference.sh:9:        TEST.USE_LEXICON True
2672:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon.sh:14:#         TEST.USE_LEXICON True
2673:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon.sh:26:        TEST.USE_LEXICON True
2674:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon.sh:38:#         TEST.USE_LEXICON True
2675:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_non_lexicon.sh:15:#             TEST.USE_LEXICON False
2676:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_non_lexicon.sh:27:        TEST.USE_LEXICON False
2677:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_non_lexicon.sh:40:#         TEST.USE_LEXICON False
2678:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:129:        # - real_benchmark: OUTPUT_DIR = outputs/real_benchmark/{model}/ with USE_LEXICON False
2679:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:130:        # - samtext_lv3: OUTPUT_DIR = outputs/samtext_lv3_lexicon/{model}/ with USE_LEXICON True
2680:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/parse_rebuttal_results.py:134:        # - Generic-E2E_RESULTS = with lexicon (if USE_LEXICON=True, otherwise same as None)
2681:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_agentic_v2_hl.sh:4:# evaluator ignores TEST.USE_LEXICON (lexicon_type = MODEL.BATEXT.EVAL_TYPE = 1)
2682:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon_gpu3.sh:12:        TEST.USE_LEXICON True
2683:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon_gpu0.sh:12:        TEST.USE_LEXICON True
2684:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:11:        TEST.USE_LEXICON False
2685:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:25:#         TEST.USE_LEXICON False
2686:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:39:#         TEST.USE_LEXICON True
2687:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:52:#         TEST.USE_LEXICON True
2688:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_inference_logging.sh:66:#         TEST.USE_LEXICON True
2689:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_gpu1.sh:11:        TEST.USE_LEXICON False
2690:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_lexicon_gpu2.sh:12:        TEST.USE_LEXICON True
2691:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/config/defaults.py:366:_C.TEST.USE_LEXICON = False
2692:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/config/defaults.py:368:_C.TEST.LEXICON_TYPE = 1
2693:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/run_agentic_v2_hl.sh:37:        TEST.USE_LEXICON ${lex}
2694:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/run_gpu2.sh:11:        TEST.USE_LEXICON False
2695:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/Base-SAM_text_test-Polygon.yaml:19:  USE_LEXICON: False
2696:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/Base-SAM_text_test-Polygon.yaml:20:  LEXICON_TYPE: 1 # Value doesn't matter if USE_LEXICON is False
2697:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml:41:  USE_LEXICON: True
2698:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/CTW1500/Base-CTW1500.yaml:13:  USE_LEXICON: False
2699:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/CTW1500/Base-CTW1500.yaml:14:  LEXICON_TYPE: 1
2700:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/TotalText/Base-TotalText-Polygon.yaml:12:  USE_LEXICON: False
2701:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/TotalText/Base-TotalText-Polygon.yaml:13:  LEXICON_TYPE: 1
2702:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/CTW1500/Base-CTW1500-Polygon.yaml:17:  USE_LEXICON: False
2703:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/CTW1500/Base-CTW1500-Polygon.yaml:18:  LEXICON_TYPE: 1
2704:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/TotalText/Base-TotalText.yaml:6:  USE_LEXICON: False
2705:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/TotalText/Base-TotalText.yaml:7:  LEXICON_TYPE: 1
2706:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:280:                    self._logger.warning(f"SAM lexicon file at {lexicon_path} was empty.")
2707:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:282:                self._logger.warning(f"Full lexicon/pair file not found for {self.dataset_name} at {lexicon_path} or {pair_list_path}")
2708:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:314:                    self._logger.warning(f"RealBenchmark lexicon file at {lexicon_path} was empty.")
2709:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/evaluation/text_evaluation_all.py:316:                self._logger.warning(f"Full lexicon/pair file not found for {self.dataset_name} at {lexicon_path} or {pair_list_path}")
2710:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/text_evaluation.py:57:        self._lexicon_matcher = LexiconMatcher(dataset_name, cfg.TEST.LEXICON_TYPE, cfg.TEST.USE_LEXICON, 
2711:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/ICDAR15/Base-ICDAR15-Polygon.yaml:12:  USE_LEXICON: True
2712:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/ICDAR15/Base-ICDAR15-Polygon.yaml:13:  LEXICON_TYPE: 3
2713:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/config/defaults.py:378:_C.TEST.USE_LEXICON = False
2714:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/config/defaults.py:381:_C.TEST.LEXICON_TYPE = 1
2715:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml:53:#     EVAL_TYPE: 1 # Align this with LEXICON_TYPE for consistency if sort_detection uses it
2723:     4	(TESTR non-lexicon and ABCNet v2 on samtext_lv1, model wacv27_stage2__FINAL-qwen3vl-prompt__cfg1):
2751:    32	# --------------------------------------------------------------------------- parsing real outputs
2754:    35	    with open(os.path.join(FIX, 'testr_samtext_lv1', 'run.log')) as f:
2761:    42	    with open(os.path.join(FIX, 'abcnet_samtext_lv1', 'run.log')) as f:
2832:   113	@pytest.mark.parametrize('env', ['TESTR_tair', 'abcnet_tair'])
3128:   409	    with open(os.path.join(d, 'run.log'), 'a') as f:
3534:     1	"""Ground-truth polygon -> ABCNet v2 Bezier proposal (pure numpy, Python 3.8; used inside abcnet_tair).
3536:     3	ABCNet v2 represents a text instance by 8 control points (16 numbers): a cubic Bezier for the top edge
3546:    13	area in image coordinates, y down) is reversed first; none of the 2206 SA-Text or 1857 Real-Text
3592:    59	    """16-point polygon -> (16,) ABCNet bezier [top p0..p3, bottom stored reading-end first], plus info:
3618:     1	"""ABCNet v2's own recogniser driven by ground-truth text regions (runs INSIDE the abcnet_tair env).
3637:    20	     protocol's text_results.json; the ABCNet v2 evaluator does not strip non-ASCII).
3699:    82	    for k in ('repo', 'config', 'weights', 'name', 'coco_json', 'image_root', 'annotations', 'output_dir', 'out'):
3729:   112	         'MODEL.WEIGHTS', a.weights, 'OUTPUT_DIR', a.output_dir, 'MODEL.DEVICE', a.device])
3737:   120	    evaluator = TextEvaluator(a.name, cfg, False, a.output_dir)  # for its decode() only
3792:/bin/bash -lc 'git diff --name-only 6d6e49b -- && git diff --cached --name-only && find /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details -name summary.csv -print | head -20 && find /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details -name summary.csv -print | head -20' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
3794:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv2/v1_baseline/summary.csv
3795:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv2/conf_threshold/summary.csv
3796:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv2/static/summary.csv
3797:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv2/always_accept/summary.csv
3798:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv2/agentctx/summary.csv
3799:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/e6w_w8/summary.csv
3800:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/e6w_w5/summary.csv
3801:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/e6w_w0/summary.csv
3802:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/e6b_v0/summary.csv
3803:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/b2lv3_vlm_global/summary.csv
3804:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/gt_router/summary.csv
3805:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/a2ii_fullest/summary.csv
3806:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/policy_oracle/summary.csv
3807:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/e6w_w7/summary.csv
3808:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/lv3c_agentctx/summary.csv
3809:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/ceiling_oracle/summary.csv
3810:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/v1_baseline/summary.csv
3811:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/a2i_tsmseed/summary.csv
3812:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/conf_threshold/summary.csv
3813:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv3/static/summary.csv
3816:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv2/v1_baseline/lexicon/summary.csv
3817:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv2/v1_baseline/non_lexicon/summary.csv
3818:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv2/conf_threshold/lexicon/summary.csv
3819:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv2/conf_threshold/non_lexicon/summary.csv
3820:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv2/static/lexicon/summary.csv
3821:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv2/static/non_lexicon/summary.csv
3822:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv2/always_accept/lexicon/summary.csv
3823:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv2/always_accept/non_lexicon/summary.csv
3824:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv2/agentctx/lexicon/summary.csv
3825:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv2/agentctx/non_lexicon/summary.csv
3826:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv3/b2lv3_vlm_global/lexicon/summary.csv
3827:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv3/b2lv3_vlm_global/non_lexicon/summary.csv
3828:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv3/gt_router/lexicon/summary.csv
3829:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv3/gt_router/non_lexicon/summary.csv
3830:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv3/policy_oracle/lexicon/summary.csv
3831:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv3/policy_oracle/non_lexicon/summary.csv
3832:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv3/lv3c_agentctx/lexicon/summary.csv
3833:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv3/lv3c_agentctx/non_lexicon/summary.csv
3834:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv3/ceiling_oracle/lexicon/summary.csv
3835:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv3/ceiling_oracle/non_lexicon/summary.csv
3840:/bin/bash -lc 'rg -n "/mnt/nvme1n1/hyunbin/TAIR_eval/(TESTR|ABCNetv2).*|recomputed|real existing" project/reviews/gate2_ocr_r1_out.md | tail -100' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
3842:8130:/bin/bash -lc "nl -ba /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/evaluation/lexicon_procesor.py | sed -n '1,190p'; sed -n '/copypaste:/p' /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1/v1_baseline/log.txt 2>/dev/null | tail -12 || true; find /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs -type f -name log.txt | head -1" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
3843:8316:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/real_benchmark_default/a1s43_agentctx/log.txt
3844:8321:/bin/bash -lc 'for f in /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/Base-SAM_text_test-Polygon.yaml /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/Base-SAM_text_test.yaml; do echo FILE:$f; nl -ba "$f"; done; rg -n "CUSTOM_DICT|LEXICON_TYPE|WEIGHTED_EDIT_DIST|TEST:|AUG:|INPUT:|MIN_SIZE_TEST|MAX_SIZE_TEST" /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/Base-TESTR.yaml /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/Base-BAText.yaml' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
3845:8323:FILE:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/Base-SAM_text_test-Polygon.yaml
3846:8346:FILE:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/Base-SAM_text_test.yaml
3847:8363:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/Base-BAText.yaml:17:    INFERENCE_TH_TEST: 0.45
3848:8364:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/Base-BAText.yaml:24:INPUT:
3849:8365:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/Base-BAText.yaml:28:  MIN_SIZE_TEST: 1000
3850:8366:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/Base-BAText.yaml:29:  MAX_SIZE_TEST: 1824
3851:8367:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/Base-TESTR.yaml:13:    INFERENCE_TH_TEST: 0.45
3852:8368:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/Base-TESTR.yaml:25:INPUT:
3853:8369:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/Base-TESTR.yaml:29:  MIN_SIZE_TEST: 1600
3854:8370:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/Base-TESTR.yaml:30:  MAX_SIZE_TEST: 1824
3855:8371:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/Base-SAM_text_test-Polygon.yaml:16:  TEST: ("sam_text_test",)   # Replace with your registered test dataset name
3856:8372:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/Base-SAM_text_test-Polygon.yaml:18:TEST:
3857:8373:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/Base-SAM_text_test-Polygon.yaml:20:  LEXICON_TYPE: 1 # Value doesn't matter if USE_LEXICON is False
3858:8374:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText.yaml:15:    INFERENCE_TH_TEST: 0.4 # Confidence threshold for predictions, tune as needed
3859:8375:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText.yaml:39:TEST:
3860:8376:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon.yaml:15:    INFERENCE_TH_TEST: 0.4 # Confidence threshold for predictions, tune as needed
3861:8377:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon.yaml:39:TEST:
3862:8378:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml:15:    INFERENCE_TH_TEST: 0.4 # Confidence threshold for predictions, tune as needed
3863:8379:/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml:39:TEST:
3864:8380:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText.yaml:36:    # POOLER_RESOLUTION, NUM_CHARS, VOC_SIZE, CUSTOM_DICT are inherited from Base-SAM_text_test.yaml (and its base)
3865:8381:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText.yaml:47:TEST:
3866:8382:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml:38:    # POOLER_RESOLUTION, NUM_CHARS, VOC_SIZE, CUSTOM_DICT are inherited from Base-SAM_text_test.yaml (and its base)
3867:8383:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml:49:TEST:
3868:8384:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml:53:#     EVAL_TYPE: 1 # Align this with LEXICON_TYPE for consistency if sort_detection uses it
3869:8385:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml:54:#     # ... VOC_SIZE, CUSTOM_DICT as needed for the checkpoint ...
3870:8386:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/Base-SAM_text_test.yaml:4:  # VOC_SIZE and CUSTOM_DICT will be inherited from Base-BAText.yaml (VOC_SIZE: 96, no CUSTOM_DICT)
3871:8387:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/Base-SAM_text_test.yaml:9:  #   CUSTOM_DICT: "path/to/corresponding_ctlabels.pkl" # If VOC_SIZE is not 96
3872:8388:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/Base-SAM_text_test.yaml:12:    INFERENCE_TH_TEST: 0.45 # Tune this threshold for SAM_text_test. Default in Base-BAText is 0.45
3873:8389:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/Base-SAM_text_test.yaml:16:  TEST: ("sam_text_test",)   # Default test set is the original SAM_text_test
3874:8390:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_PretrainEval.yaml:36:    # POOLER_RESOLUTION, NUM_CHARS, VOC_SIZE, CUSTOM_DICT are inherited from Base-SAM_text_test.yaml (and its base)
3875:8391:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_PretrainEval.yaml:47:TEST:
3876:9186:for SPEC in '"'testr samtext_lv1 /mnt/nvme1n1/unit_dataset/satext/test /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR /home/cvlab20/anaconda3/envs/TESTR_tair/bin/python /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/totaltext_testr_R_50_polygon.pth /mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json' 'testr real_benchmark /mnt/nvme1n1/unit_dataset/real_text/HQ /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR /home/cvlab20/anaconda3/envs/TESTR_tair/bin/python /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml /mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/totaltext_testr_R_50_polygon.pth /mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json' 'abcnet samtext_lv3 /mnt/nvme1n1/unit_dataset/satext/test /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2 /home/cvlab20/anaconda3/envs/abcnet_tair/bin/python /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/model_v2_totaltext.pth /mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json' 'abcnet real_benchmark /mnt/nvme1n1/unit_dataset/real_text/HQ /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2 /home/cvlab20/anaconda3/envs/abcnet_tair/bin/python /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/model_v2_totaltext.pth /mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json'; do
3877:9197:TAIR_LAUNCH adet=/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/__init__.py cwd=/tmp/tair-launch-check.jT3jIl/testr-samtext_lv1/work args=Namespace(config_file='/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml', dist_url='tcp://127.0.0.1:50153', eval_only=True, machine_rank=0, num_gpus=1, num_machines=1, opts=['DATASETS.TEST', "('samtext_lv1__reviewcheck',)", 'MODEL.WEIGHTS', '/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/totaltext_testr_R_50_polygon.pth', 'OUTPUT_DIR', '/tmp/tair-launch-check.jT3jIl/testr-samtext_lv1/d2'], resume=False)
3878:9201:TAIR_CHECK gt_zip=['/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip'] gt_files=[1000] n_images=1000 weights=/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/totaltext_testr_R_50_polygon.pth weights_exist=True
3879:9202:TAIR_LAUNCH adet=/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/adet/__init__.py cwd=/tmp/tair-launch-check.jT3jIl/testr-real_benchmark/work args=Namespace(config_file='/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml', dist_url='tcp://127.0.0.1:50153', eval_only=True, machine_rank=0, num_gpus=1, num_machines=1, opts=['DATASETS.TEST', "('real_benchmark__reviewcheck',)", 'MODEL.WEIGHTS', '/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/totaltext_testr_R_50_polygon.pth', 'OUTPUT_DIR', '/tmp/tair-launch-check.jT3jIl/testr-real_benchmark/d2'], resume=False)
3880:9206:TAIR_CHECK gt_zip=['/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_test.zip'] gt_files=[932] n_images=847 weights=/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/totaltext_testr_R_50_polygon.pth weights_exist=True
3881:9207:TAIR_LAUNCH adet=/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/__init__.py cwd=/tmp/tair-launch-check.jT3jIl/abcnet-samtext_lv3/work args=Namespace(config_file='/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml', resume=False, eval_only=True, num_gpus=1, num_machines=1, machine_rank=0, dist_url='tcp://127.0.0.1:50153', opts=['DATASETS.TEST', "('samtext_lv3__reviewcheck',)", 'MODEL.WEIGHTS', '/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/model_v2_totaltext.pth', 'OUTPUT_DIR', '/tmp/tair-launch-check.jT3jIl/abcnet-samtext_lv3/d2'])
3882:9209:TAIR_CHECK gt_zip=['/mnt/dataset1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip'] gt_files=[1000] n_images=1000 weights=/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/model_v2_totaltext.pth weights_exist=True
3883:9210:TAIR_LAUNCH adet=/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/__init__.py cwd=/tmp/tair-launch-check.jT3jIl/abcnet-real_benchmark/work args=Namespace(config_file='/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml', resume=False, eval_only=True, num_gpus=1, num_machines=1, machine_rank=0, dist_url='tcp://127.0.0.1:50153', opts=['DATASETS.TEST', "('real_benchmark__reviewcheck',)", 'MODEL.WEIGHTS', '/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/model_v2_totaltext.pth', 'OUTPUT_DIR', '/tmp/tair-launch-check.jT3jIl/abcnet-real_benchmark/d2'])
3884:9212:TAIR_CHECK gt_zip=['/mnt/dataset1/hyunbin/TAIR_eval/gt_data/real_benchmark_oct/dataset_test.zip'] gt_files=[847] n_images=847 weights=/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/model_v2_totaltext.pth weights_exist=True
3885:9216:/bin/bash -lc "find /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details -type f -path '*samtext_lv1*summary.csv' | head -20; find /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs -type f -path '*samtext_lv1*log.txt' | head -20; find /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details -type f -path '*real_benchmark*summary.csv' | head -20" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
3886:9218:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/v1_baseline/lexicon/summary.csv
3887:9219:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/v1_baseline/non_lexicon/summary.csv
3888:9220:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/conf_threshold/lexicon/summary.csv
3889:9221:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/conf_threshold/non_lexicon/summary.csv
3890:9222:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/static/lexicon/summary.csv
3891:9223:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/static/non_lexicon/summary.csv
3892:9224:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/always_accept/lexicon/summary.csv
3893:9225:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/always_accept/non_lexicon/summary.csv
3894:9226:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/agentctx/lexicon/summary.csv
3895:9227:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/agentctx/non_lexicon/summary.csv
3896:9228:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/samtext_lv1_lexicon/wacv27_stage2__FINAL-qwen3vl-prompt__cfg1/lexicon/summary.csv
3897:9229:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/samtext_lv1_lexicon/wacv27_stage2__FINAL-qwen3vl-prompt__cfg1/non_lexicon/summary.csv
3898:9230:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/samtext_lv1/wacv27_stage2__FINAL-qwen3vl-prompt__cfg1/lexicon/summary.csv
3899:9231:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/samtext_lv1/wacv27_stage2__FINAL-qwen3vl-prompt__cfg1/non_lexicon/summary.csv
3900:9232:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/v1_baseline/log.txt
3901:9233:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/conf_threshold/log.txt
3902:9234:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/static/log.txt
3903:9235:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/always_accept/log.txt
3904:9236:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/agentctx/log.txt
3905:9237:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/samtext_lv1_lexicon/wacv27_stage2__FINAL-qwen3vl-prompt__cfg1/log.txt
3906:9238:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/samtext_lv1/wacv27_stage2__FINAL-qwen3vl-prompt__cfg1/log.txt
3907:9239:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/a1s43_agentctx/lexicon/summary.csv
3908:9240:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/a1s43_agentctx/non_lexicon/summary.csv
3909:9241:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/gt_router/lexicon/summary.csv
3910:9242:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/gt_router/non_lexicon/summary.csv
3911:9243:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/b1rt_fullest/lexicon/summary.csv
3912:9244:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/b1rt_fullest/non_lexicon/summary.csv
3913:9245:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/policy_oracle/lexicon/summary.csv
3914:9246:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/policy_oracle/non_lexicon/summary.csv
3915:9247:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/sched_c10-18-32/lexicon/summary.csv
3916:9248:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/sched_c10-18-32/non_lexicon/summary.csv
3917:9249:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/sched_c25/lexicon/summary.csv
3918:9250:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/sched_c25/non_lexicon/summary.csv
3919:9251:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/ceiling_oracle/lexicon/summary.csv
3920:9252:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/ceiling_oracle/non_lexicon/summary.csv
3921:9253:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/v1_baseline/lexicon/summary.csv
3922:9254:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/v1_baseline/non_lexicon/summary.csv
3923:9255:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/conf_threshold/lexicon/summary.csv
3924:9256:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/conf_threshold/non_lexicon/summary.csv
3925:9257:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/e1r_agentctx/lexicon/summary.csv
3926:9258:/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/real_benchmark/e1r_agentctx/non_lexicon/summary.csv
3927:9266:('testr','satext_lv1','/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv1_non_lexicon/v1_baseline/log.txt','/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/samtext_lv1/v1_baseline/summary.csv','e2e_none'),
3928:9267:('testr','realtext','/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/real_benchmark_non_lexicon/v1_baseline/log.txt','/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/real_benchmark/v1_baseline/summary.csv','e2e_none'),
3929:9268:('abcnet','satext_lv1','/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/v1_baseline/log.txt','/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/v1_baseline/non_lexicon/summary.csv','e2e_none'),
3930:9269:('abcnet','satext_lv1','/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/v1_baseline/log.txt','/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/v1_baseline/lexicon/summary.csv','e2e_full')]
3932:9276:testr satext_lv1 e2e_none rows 1000 protocol {'precision': 0.4147, 'recall': 0.2965, 'hmean': 0.3458} recomputed {'precision': 0.41471147748890297, 'recall': 0.2964641885766092, 'hmean': 0.3457573354480571} rounded_equal True
3933:9277:testr realtext e2e_none rows 932 protocol {'precision': 0.6027, 'recall': 0.467, 'hmean': 0.5263} recomputed {'precision': 0.6026871401151631, 'recall': 0.5072697899838449, 'hmean': 0.5508771929824561} rounded_equal False
3934:9278:abcnet satext_lv1 e2e_none rows 1000 protocol {'precision': 0.3808, 'recall': 0.2933, 'hmean': 0.3314} recomputed {'precision': 0.38081224249558565, 'recall': 0.2932910244786945, 'hmean': 0.33137003841229196} rounded_equal True
3935:9279:abcnet satext_lv1 e2e_full rows 1000 protocol {'precision': 0.4597, 'recall': 0.354, 'hmean': 0.4} recomputed {'precision': 0.45968216597998823, 'recall': 0.3540344514959202, 'hmean': 0.39999999999999997} rounded_equal True
3937:10097:p='/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/samtext_lv1/v1_baseline'
3938:10156:p='/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/samtext_lv1/v1_baseline'
3939:10213:p='/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/lexicon/samtext_lv1/v1_baseline'
3940:10310:- Real TESTR and ABCNet outputs recomputed exactly to logged four-decimal scores. For TESTR Real-Text, the 932-image protocol gives F=0.5263 while the clearly labelled 847-image restricted result gives F=0.5509.
3941:10420:- Real TESTR and ABCNet outputs recomputed exactly to logged four-decimal scores. For TESTR Real-Text, the 932-image protocol gives F=0.5263 while the clearly labelled 847-image restricted result gives F=0.5509.
3967:     1	"""CPU tests for ABCNet v2 recognition inside ground-truth regions (E3), everything not needing the model.
4019:    53	    # bottom stored from the reading END back to the start (ABCNet layout): BezierAlign reverses it
4033:    67	    # exact: within 5% of the 40-px text height (ABCNet's own generator makes the same approximation)
4192:tests/fixtures/tair/abcnet_samtext_lv1/run.log
4197:tests/fixtures/tair/testr_samtext_lv1/run.log
4215:The long-running evaluator tests are advancing rather than hung; 54 tests have completed without failure. While they run, I’m separately checking the real protocol counts and exact four-decimal agreement, including the special 932-vs-847 Real-Text case.
4223:  Path('/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv1_non_lexicon/v1_baseline/log.txt'),
4224:  Path('/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/samtext_lv1/v1_baseline'),'e2e_none'),
4226:  Path('/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/v1_baseline/log.txt'),
4227:  Path('/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/v1_baseline/non_lexicon'),'e2e_none'),
4229:  Path('/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/v1_baseline/log.txt'),
4230:  Path('/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/v1_baseline/lexicon'),'e2e_full'),
4244:log_path = Path('/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/real_benchmark_non_lexicon/v1_baseline/log.txt')
4245:details = Path('/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/real_benchmark/v1_baseline')
4317: ('testr','satext_lv1',False,Path('/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/samtext_lv1_non_lexicon/v1_baseline/log.txt'),Path('/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/samtext_lv1/v1_baseline'),'e2e_none'),
4318: ('abcnet','satext_lv1',False,Path('/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/v1_baseline/log.txt'),Path('/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/v1_baseline/non_lexicon'),'e2e_none'),
4319: ('abcnet','satext_lv1',False,Path('/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/outputs/agentic_v2_q3/samtext_lv1_default/v1_baseline/log.txt'),Path('/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/details/agentic_v2_q3/default/samtext_lv1/v1_baseline/lexicon'),'e2e_full'),
4330:log_path=Path('/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/outputs/agentic_v2_q3/real_benchmark_non_lexicon/v1_baseline/log.txt')
4331:details=Path('/mnt/nvme1n1/hyunbin/TAIR_eval/TESTR/details/agentic_v2_q3/non_lexicon/real_benchmark/v1_baseline')
4339:testr e2e_none images 1000 instances 2206 logged {'precision': 0.4147, 'recall': 0.2965, 'hmean': 0.3458} recomputed {'precision': 0.41471147748890297, 'recall': 0.2964641885766092, 'hmean': 0.3457573354480571} rounded_equal True
4340:abcnet e2e_none images 1000 instances 2206 logged {'precision': 0.3808, 'recall': 0.2933, 'hmean': 0.3314} recomputed {'precision': 0.38081224249558565, 'recall': 0.2932910244786945, 'hmean': 0.33137003841229196} rounded_equal True
4341:abcnet e2e_full images 1000 instances 2206 logged {'precision': 0.4597, 'recall': 0.354, 'hmean': 0.4} recomputed {'precision': 0.45968216597998823, 'recall': 0.3540344514959202, 'hmean': 0.39999999999999997} rounded_equal True
4342:testr realtext protocol_images 932 restricted_images 847 instances 1857 logged_protocol {'precision': 0.6027, 'recall': 0.467, 'hmean': 0.5263} restricted {'precision': 0.6026871401151631, 'recall': 0.5072697899838449, 'hmean': 0.5508771929824561}
4352: """Recognition inside ground-truth regions with ABCNet v2's own recogniser (runner, parsing, agreement).
4365: Integration check for the first GPU session (agreement): on the instances that ABCNet v2's spotting
4398:            '--annotations', ANNOTATIONS[dataset], '--output_dir', os.path.join(out_dir, 'd2'),
4430:     """Region recogniser vs the ABCNet v2 spotting run on the same images, on the instances the spotter
4433:         raise ValueError('agreement is defined against an ABCNet v2 spotting run')
4469:     with open(os.path.join(out_dir, 'run.log'), 'w') as log:
4472:         raise SystemExit(f'ABCNet v2 region recognition on {dataset} failed (rc={rc}); see {out_dir}/run.log')
4488:     p = argparse.ArgumentParser(description='ABCNet v2 recognition inside ground-truth regions')
4495:     p.add_argument('--agreement_with', default=None, help='result.json of an ABCNet v2 spotting run on the same images')
4519: """ABCNet v2's own recogniser driven by ground-truth text regions (runs INSIDE the abcnet_tair env).
4538:      protocol's text_results.json; the ABCNet v2 evaluator does not strip non-ASCII).
4602:     for k in ('repo', 'config', 'weights', 'name', 'coco_json', 'image_root', 'annotations', 'output_dir', 'out'):
4632:          'MODEL.WEIGHTS', a.weights, 'OUTPUT_DIR', a.output_dir, 'MODEL.DEVICE', a.device])
4640:     evaluator = TextEvaluator(a.name, cfg, False, a.output_dir)  # for its decode() only
4699: """Ground-truth polygon -> ABCNet v2 Bezier proposal (pure numpy, Python 3.8; used inside abcnet_tair).
4701: ABCNet v2 represents a text instance by 8 control points (16 numbers): a cubic Bezier for the top edge
4711: area in image coordinates, y down) is reversed first; none of the 2206 SA-Text or 1857 Real-Text
4757:     """16-point polygon -> (16,) ABCNet bezier [top p0..p3, bottom stored reading-end first], plus info:
4843:     # bottom stored from the reading END back to the start (ABCNet layout): BezierAlign reverses it
4857:     # exact: within 5% of the 40-px text height (ABCNet's own generator makes the same approximation)
5334:  - TESTR non-lexicon: `0.4147 / 0.2965 / 0.3458`
5335:  - ABCNet non-lexicon: `0.3808 / 0.2933 / 0.3314`
5336:  - ABCNet full lexicon: `0.4597 / 0.3540 / 0.4000`
5337:- TESTR Real-Text retained the expected distinction: protocol F `0.5263` over 932 GT samples versus restricted F `0.550877...` over 847 images.
5397:  - TESTR non-lexicon: `0.4147 / 0.2965 / 0.3458`
5398:  - ABCNet non-lexicon: `0.3808 / 0.2933 / 0.3314`
5399:  - ABCNet full lexicon: `0.4597 / 0.3540 / 0.4000`
5400:- TESTR Real-Text retained the expected distinction: protocol F `0.5263` over 932 GT samples versus restricted F `0.550877...` over 847 images.

exec
/bin/bash -lc "rg --files /mnt/nvme1n1/hyunbin/TAIR_eval | rg '/(run\\.log|summary\\.csv)"'$'"' | head -n 200" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
exec
/bin/bash -lc "git grep -n -E \"\\['cer'\\]|\\.get\\('cer'\\)|\\['ned'\\]|\\.get\\('ned'\\)|fit_rms|fit_max|poor_fit|expected_stems|reportable\" 1624b24 -- '*.py'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
1624b24:looped_eval/ocr_abcnet.py:16:string the spotter recognised from its own proposal. Only a full, reportable (GPU) region run is
1624b24:looped_eval/ocr_abcnet.py:26:output is marked not reportable and is refused by collect(), agreement() and comparisons unless
1624b24:looped_eval/ocr_abcnet.py:60:            raise SystemExit('--device cpu is a smoke test only: pass --cpu_smoke (output not reportable)')
1624b24:looped_eval/ocr_abcnet.py:74:def collect(regions_jsonl, dataset, expected_stems=None, allow_smoke=False):
1624b24:looped_eval/ocr_abcnet.py:77:    expected_stems: the images the run was asked to process, recorded by the runner (requested_stems),
1624b24:looped_eval/ocr_abcnet.py:81:    error. A non-reportable (CPU smoke) run is refused unless allow_smoke."""
1624b24:looped_eval/ocr_abcnet.py:84:    if not info.get('reportable') and not allow_smoke:
1624b24:looped_eval/ocr_abcnet.py:85:        raise ValueError(f'{regions_jsonl}: CPU smoke output (device {info.get("device")}) is not reportable')
1624b24:looped_eval/ocr_abcnet.py:91:    expected = sorted(full if expected_stems is None else expected_stems)
1624b24:looped_eval/ocr_abcnet.py:105:        row.update(fit_rms=r['fit_rms'], fit_max=r['fit_max'], poor_fit=r['poor_fit'], vertical=r['vertical'],
1624b24:looped_eval/ocr_abcnet.py:108:    return rows, summarize(rows), {'device': info['device'], 'reportable': bool(info['reportable']),
1624b24:looped_eval/ocr_abcnet.py:110:                                   'expected_stems': expected, 'full_set': expected == full}
1624b24:looped_eval/ocr_abcnet.py:118:    if region_result.get('limit') or not region_result.get('reportable'):
1624b24:looped_eval/ocr_abcnet.py:119:        raise ValueError('agreement needs a full, reportable (GPU) region run, not a limited or CPU smoke run')
1624b24:looped_eval/ocr_abcnet.py:143:        raise SystemExit('--device cpu is a smoke test only: pass --cpu_smoke (output not reportable)')
1624b24:looped_eval/ocr_abcnet.py:158:                                  expected_stems=requested_stems(dataset, limit), allow_smoke=cpu_smoke)
1624b24:looped_eval/ocr_abcnet.py:160:           'device': info['device'], 'reportable': info['reportable'], 'n_processed_images': info['n_processed_images'],
1624b24:looped_eval/ocr_abcnet.py:161:           'expected_stems': info['expected_stems'], 'full_set': info['full_set'],
1624b24:looped_eval/ocr_abcnet.py:179:    p.add_argument('--cpu_smoke', action='store_true', help='required for --device cpu; output not reportable')
1624b24:looped_eval/ocr_abcnet.py:190:    if not res['reportable']:
1624b24:looped_eval/ocr_abcnet.py:191:        print('CPU SMOKE RUN: not reportable (BezierAlign CPU geometry differs from the GPU protocol)')
1624b24:looped_eval/ocr_analyze.py:96:    if res_a.get('expected_stems') is None or res_b.get('expected_stems') is None:
1624b24:looped_eval/ocr_analyze.py:98:    if res_a['expected_stems'] != res_b['expected_stems']:
1624b24:looped_eval/ocr_analyze.py:116:    images = set(res_a['expected_stems'])  # the recorded image set (the whole dataset for real runs)
1624b24:looped_eval/ocr_analyze.py:147:        if not r.get('reportable'):
1624b24:looped_eval/ocr_analyze.py:148:            raise ValueError('a region run is not reportable (CPU smoke run)')
1624b24:looped_eval/ocr_tair.py:119:                        'pred': m['det_text'], 'ned_similarity': m['ned'], 'iou': m['iou']})
1624b24:looped_eval/ocr_tair.py:135:def collect(out_dir, spotter, dataset, lexicon, expected_stems=None):
1624b24:looped_eval/ocr_tair.py:138:    expected_stems: the images the run was asked to score; default (and always for real runs) every
1624b24:looped_eval/ocr_tair.py:145:    stems = set(full if expected_stems is None else expected_stems)
1624b24:looped_eval/ocr_tair.py:171:            'expected_stems': sorted(stems), 'full_set': stems == set(full),
1624b24:looped_eval/tair/abcnet_regions.py:25:confidence, rec (indices), bezier (network-input coordinates), fit_rms, fit_max, poor_fit, vertical,
1624b24:looped_eval/tair/abcnet_regions.py:27:reportable. CPU mode (--device cpu --cpu_smoke) is a smoke test of decoding and plumbing only: the CPU
1624b24:looped_eval/tair/abcnet_regions.py:30:by half a feature pixel, so CPU output is never reportable.
1624b24:looped_eval/tair/abcnet_regions.py:92:                   help='required for --device cpu: smoke test only, output marked not reportable '
1624b24:looped_eval/tair/abcnet_regions.py:181:                   'reportable': a.device != 'cpu'}, f)
1624b24:looped_eval/tair/bezier.py:20:POOR_FIT_REL = 0.10  # poor_fit: a polygon point lies farther than 10% of the text height from its curve
1624b24:looped_eval/tair/bezier.py:64:    {'reversed': bool, 'fit_rms' / 'fit_max': rms / max distance of the polygon points to their fitted
1624b24:looped_eval/tair/bezier.py:65:     curves, 'poor_fit': fit_max > POOR_FIT_REL x text height, 'vertical': top chord steeper than 45 degrees}."""
1624b24:looped_eval/tair/bezier.py:80:    info = {'reversed': bool(reversed_), 'fit_rms': float(np.sqrt((dev ** 2).mean())), 'fit_max': float(dev.max()),
1624b24:looped_eval/tair/bezier.py:81:            'poor_fit': bool(dev.max() > POOR_FIT_REL * height),
1624b24:tests/test_eval_abcnet.py:53:    assert info['fit_rms'] < 1e-9 and not info['reversed'] and not info['vertical']
1624b24:tests/test_eval_abcnet.py:71:    assert info['fit_rms'] < 0.05 * 40
1624b24:tests/test_eval_abcnet.py:113:                rel.append(info['fit_rms'] / np.linalg.norm(q[:8] - q[::-1][:8], axis=1).mean())
1624b24:tests/test_eval_abcnet.py:161:    with pytest.raises(ValueError, match='not reportable'):  # CPU smoke output is refused by default
1624b24:tests/test_eval_abcnet.py:162:        OB.collect(path, 'satext_lv1', expected_stems=TWO)
1624b24:tests/test_eval_abcnet.py:163:    rows, summary, info = OB.collect(path, 'satext_lv1', expected_stems=TWO, allow_smoke=True)
1624b24:tests/test_eval_abcnet.py:165:    assert {'height_bin', 'length_bin', 'kind', 'level', 'fit_rms', 'fit_max', 'poor_fit'} <= set(rows[0])
1624b24:tests/test_eval_abcnet.py:166:    assert info == {'device': 'cpu', 'reportable': False, 'limit': 2, 'n_processed_images': 2,
1624b24:tests/test_eval_abcnet.py:167:                    'expected_stems': TWO, 'full_set': False}
1624b24:tests/test_eval_abcnet.py:174:def _write(tmp_path, lines, images=None, limit=2, reportable=False):
1624b24:tests/test_eval_abcnet.py:179:        {'images': images, 'limit': limit, 'device': 'cpu' if not reportable else 'cuda', 'reportable': reportable}))
1624b24:tests/test_eval_abcnet.py:186:    c = lambda p, exp=TWO: OB.collect(p, 'satext_lv1', expected_stems=exp, allow_smoke=True)  # noqa: E731
1624b24:tests/test_eval_abcnet.py:214:def test_poor_fit_flag():
1624b24:tests/test_eval_abcnet.py:219:    assert info['poor_fit'] and info['fit_max'] > 0.1 * 30
1624b24:tests/test_eval_abcnet.py:221:    assert not info_ok['poor_fit'] and info_ok['fit_max'] < 1e-6
1624b24:tests/test_eval_abcnet.py:222:    n = sum(B.polygon_to_bezier(t['polygon'])[1]['poor_fit'] for inst in T.load_annotations('satext_lv1').values()
1624b24:tests/test_eval_abcnet.py:239:    return {'dataset': 'satext_lv1', 'images_sha256': 'h', 'rows': rows, 'limit': None, 'reportable': True, **kw}
1624b24:tests/test_eval_abcnet.py:268:    with pytest.raises(ValueError, match='full, reportable'):
1624b24:tests/test_eval_abcnet.py:270:    with pytest.raises(ValueError, match='full, reportable'):
1624b24:tests/test_eval_abcnet.py:271:        OB.agreement(_region(ROWS, reportable=False), t)
1624b24:tests/test_eval_abcnet.py:300:    monkeypatch.setattr(OB, 'collect', lambda *a, **k: ([], {}, {'device': 'cuda', 'reportable': True,
1624b24:tests/test_eval_abcnet.py:302:                                                                 'expected_stems': ['a', 'b', 'c'],
1624b24:tests/test_eval_abcnet.py:311:    with pytest.raises(ValueError, match='not reportable'):
1624b24:tests/test_eval_abcnet.py:312:        OA.compare_regions(dict(linked, reportable=False), dict(linked, images_sha256='x'))
1624b24:tests/test_eval_ocr.py:55:    res = O.collect(_run_dir(tmp_path, 'testr_samtext_lv1'), 'testr', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
1624b24:tests/test_eval_ocr.py:56:    assert res['full_set'] is False and res['expected_stems'] == FIX_STEMS
1624b24:tests/test_eval_ocr.py:69:    res = O.collect(_run_dir(tmp_path, 'abcnet_samtext_lv1'), 'abcnet', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
1624b24:tests/test_eval_ocr.py:75:    res = O.collect(_run_dir(tmp_path, 'testr_samtext_lv1'), 'testr', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
1624b24:tests/test_eval_ocr.py:140:    assert s['cer'] == pytest.approx(1 / 3) and s['mean_instance_ned'] == pytest.approx(0.25)
1624b24:tests/test_eval_ocr.py:213:        return {'spotter': 'testr', 'dataset': 'satext_lv1', 'unit': unit, 'expected_stems': sorted(stems),
1624b24:tests/test_eval_ocr.py:252:        OA.compare_tair(a, dict(b, expected_stems=sorted(stems)[1:]), n_boot=10)
1624b24:tests/test_eval_ocr.py:416:    res = O.collect(d, 'abcnet', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
1624b24:tests/test_eval_ocr.py:448:        O.collect(d, 'testr', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
1624b24:tests/test_eval_ocr.py:453:        O.collect(d, 'testr', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
1624b24:tests/test_eval_ocr.py:467:        O.collect(d, 'testr', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)

exec
/bin/bash -lc "python -c \"import json; ps=['/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json','/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json'];
for p in ps:
 d=json.load(open(p))['images']; byid=sorted(d,key=lambda x:x['id']); print(p,len(d), [x['file_name'] for x in d[:5]], [x['file_name'] for x in byid[:5]], [x['file_name'] for x in d]==[x['file_name'] for x in byid], len({x['id'] for x in d}), len({x['file_name'] for x in d}))\"" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 53ms:
/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json 1000 ['sa_827563_crop_0.png', 'sa_827622_crop_0.png', 'sa_827695_crop_0.png', 'sa_827929_crop_1.png', 'sa_828060_crop_2.png'] ['sa_827563_crop_0.png', 'sa_827622_crop_0.png', 'sa_827695_crop_0.png', 'sa_827929_crop_1.png', 'sa_828060_crop_2.png'] False 1000 1000
/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json 847 ['Canon_001_HR_crop_1.png', 'Canon_013_HR_crop_2.png', 'Canon_027_HR_crop_0.png', 'Canon_033_HR_crop_0.png', 'Canon_085_HR_crop_0.png'] ['Canon_001_HR_crop_1.png', 'Canon_013_HR_crop_2.png', 'Canon_027_HR_crop_0.png', 'Canon_033_HR_crop_0.png', 'Canon_085_HR_crop_0.png'] True 847 847

exec
/bin/bash -lc "sed -n '4200,4270p' project/reviews/gate2_ocr_r2_out.md" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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

exec
/bin/bash -lc 'rg -n "def load_coco_json|img_ids =|loadImgs" /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2 /home/cvlab20/anaconda3/envs/abcnet_tair/lib/python3.8/site-packages/detectron2 2>/dev/null | head -n 80' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/datasets/prepare_thing_sem_from_instance.py:72:            img = coco_detection.loadImgs(int(img_id))[0]
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/datasets/text.py:100:    img_ids = sorted(coco_api.imgs.keys())
/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/data/datasets/text.py:109:    imgs = coco_api.loadImgs(img_ids)

exec
/bin/bash -lc "python -c \"import json; p='/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json'; d=json.load(open(p))['images']; a=[x['file_name'] for x in d]; b=[x['file_name'] for x in sorted(d,key=lambda x:x['id'])]; print('first mismatch',next((i,x,y,d[i]['id'],sorted(d,key=lambda x:x['id'])[i]['id']) for i,(x,y) in enumerate(zip(a,b)) if x"'!=y)); print('"'first20 coco',a[:20]); print('first20 id',b[:20]); print('set first2 equal',set(a[:2])==set(b[:2])); print('set first10 equal',set(a[:10])==set(b[:10]))\"" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
first mismatch (737, 'sa_953102_crop_1.png', 'sa_952806_crop_0.png', 'sa_953102_crop_1', 'sa_952806_crop_0')
first20 coco ['sa_827563_crop_0.png', 'sa_827622_crop_0.png', 'sa_827695_crop_0.png', 'sa_827929_crop_1.png', 'sa_828060_crop_2.png', 'sa_828073_crop_1.png', 'sa_828320_crop_0.png', 'sa_828443_crop_0.png', 'sa_828454_crop_0.png', 'sa_828618_crop_0.png', 'sa_828876_crop_1.png', 'sa_829003_crop_1.png', 'sa_829495_crop_0.png', 'sa_829536_crop_1.png', 'sa_82995_crop_0.png', 'sa_829988_crop_0.png', 'sa_830071_crop_2.png', 'sa_83011_crop_1.png', 'sa_83022_crop_1.png', 'sa_830307_crop_0.png']
first20 id ['sa_827563_crop_0.png', 'sa_827622_crop_0.png', 'sa_827695_crop_0.png', 'sa_827929_crop_1.png', 'sa_828060_crop_2.png', 'sa_828073_crop_1.png', 'sa_828320_crop_0.png', 'sa_828443_crop_0.png', 'sa_828454_crop_0.png', 'sa_828618_crop_0.png', 'sa_828876_crop_1.png', 'sa_829003_crop_1.png', 'sa_829495_crop_0.png', 'sa_829536_crop_1.png', 'sa_82995_crop_0.png', 'sa_829988_crop_0.png', 'sa_830071_crop_2.png', 'sa_83011_crop_1.png', 'sa_83022_crop_1.png', 'sa_830307_crop_0.png']
set first2 equal True
set first10 equal True

exec
/bin/bash -lc 'review_dir=$(mktemp -d /tmp/loopedvosr-1624b24.XXXXXX)
git archive 1624b24 | tar -x -C "$review_dir"
printf '"'%s\\n' \""'$review_dir"' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
/tmp/loopedvosr-1624b24.jTCTVv

exec
/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TORCHDYNAMO_DISABLE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider --basetemp /tmp/loopedvosr-1624b24.jTCTVv/.pytest_tmp tests/test_eval_core.py tests/test_eval_mech.py tests/test_eval_ocr.py tests/test_eval_abcnet.py' in /tmp/loopedvosr-1624b24.jTCTVv
exec
/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c \"from looped_eval.ocr_abcnet import agreement; reg={'dataset':'satext_lv1','images_sha256':'h','limit':None,'reportable':True,'full_set':True,'expected_stems':['a','b'],'rows':[{'stem':'a','gt_idx':0,'pred':'OK','correct':True}]}; spot={'spotter':'abcnet','dataset':'satext_lv1','images_sha256':'h','full_set':False,'expected_stems':['a'],'modes':{'e2e_none':{'instances':[{'stem':'a','gt_idx':0,'pred':'ok','correct':True,'outcome':'correct'}]}}}; print(agreement(reg,spot))\"" in /tmp/loopedvosr-1624b24.jTCTVv
 exited 1 in 731ms:
Traceback (most recent call last):
  File "<string>", line 1, in <module>
  File "/tmp/loopedvosr-1624b24.jTCTVv/looped_eval/ocr_abcnet.py", line 37, in <module>
    from looped_eval.ocr_regions import score_row, summarize
  File "/tmp/loopedvosr-1624b24.jTCTVv/looped_eval/ocr_regions.py", line 16, in <module>
    from looped_eval.text_regions import instances_for
  File "/tmp/loopedvosr-1624b24.jTCTVv/looped_eval/text_regions.py", line 12, in <module>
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
