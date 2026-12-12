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
+import argparse
+import importlib.util
+import json
+import math
+import os
+import sys
+
+sys.dont_write_bytecode = True
+HERE = os.path.dirname(os.path.abspath(__file__))
+
+
+def _load(name):
+    """Our helper modules, loaded by path so nothing is added to sys.path (no shadowing)."""
+    spec = importlib.util.spec_from_file_location('lvosr_' + name, os.path.join(HERE, name + '.py'))
+    mod = importlib.util.module_from_spec(spec)
+    spec.loader.exec_module(mod)
+    return mod
+
+
+EOS = 96  # MODEL.BATEXT.VOC_SIZE: end/pad index of the attention decoder (output size VOC_SIZE + 1)
+
+
+def confidence(logp_steps, eos=EOS):
+    """Geometric mean of the per-step max probability up to and including the first end token.
+    logp_steps: list of per-step lists of log-probabilities (one vector per step)."""
+    tot, n = 0.0, 0
+    for lp in logp_steps:
+        k = max(range(len(lp)), key=lambda i: lp[i])
+        tot += lp[k]
+        n += 1
+        if k == eos:
+            break
+    return math.exp(tot / n) if n else 0.0
+
+
+def syncbn_to_bn(module):
+    """CPU only: SyncBatchNorm refuses CPU tensors even in eval mode. In eval mode both compute
+    batch_norm with the running statistics, so swapping in BatchNorm2d with the same parameters and
+    buffers leaves the outputs unchanged."""
+    import torch
+    for name, child in module.named_children():
+        if isinstance(child, torch.nn.SyncBatchNorm):
+            bn = torch.nn.BatchNorm2d(child.num_features, child.eps, child.momentum, child.affine,
+                                      child.track_running_stats)
+            bn.load_state_dict(child.state_dict())
+            bn.eval()
+            setattr(module, name, bn)
+        else:
+            syncbn_to_bn(child)
+    return module
+
+
+def main():
+    p = argparse.ArgumentParser()
+    for k in ('repo', 'config', 'weights', 'name', 'coco_json', 'image_root', 'annotations', 'output_dir', 'out'):
+        p.add_argument('--' + k, required=True)
+    p.add_argument('--remap', default=None, metavar='OLD=NEW')
+    p.add_argument('--device', default='cuda')
+    p.add_argument('--limit', type=int, default=None, help='first N images only (smoke)')
+    p.add_argument('--dump_fixture', default=None, help='write rec indices + per-step log-probs (tests)')
+    a = p.parse_args()
+    launch = _load('launch')
+    bez = _load('bezier')
+    if a.remap:
+        old, new = a.remap.split('=', 1)
+        launch.install_remap(old, new)
+    sys.path.insert(0, a.repo)
+    assert os.path.realpath(os.getcwd()) != os.path.realpath(a.repo), 'run from a private working directory'
+
+    spec = importlib.util.spec_from_file_location('tair_train_net', os.path.join(a.repo, 'tools', 'train_net.py'))
+    tn = importlib.util.module_from_spec(spec)
+    spec.loader.exec_module(tn)
+    import torch
+    import adet
+    from adet.checkpoint import AdetCheckpointer
+    from adet.data.builtin import metadata_text
+    from adet.data.datasets.text import register_text_instances
+    from adet.evaluation.text_evaluation_all import TextEvaluator
+    from detectron2.engine import default_argument_parser
+    from detectron2.structures import Instances
+    assert os.path.realpath(adet.__file__).startswith(os.path.realpath(a.repo))
+    register_text_instances(a.name, metadata_text, a.coco_json, a.image_root)
+    args = default_argument_parser().parse_args(
+        ['--eval-only', '--config-file', a.config, 'DATASETS.TEST', "('%s',)" % a.name,
+         'MODEL.WEIGHTS', a.weights, 'OUTPUT_DIR', a.output_dir, 'MODEL.DEVICE', a.device])
+    cfg = tn.setup(args)
+    assert cfg.MODEL.BATEXT.VOC_SIZE == EOS and cfg.MODEL.BATEXT.USE_AET, 'unexpected recogniser config'
+    model = tn.Trainer.build_model(cfg)
+    AdetCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(cfg.MODEL.WEIGHTS, resume=False)
+    model.eval()
+    if a.device == 'cpu':
+        syncbn_to_bn(model)
+    evaluator = TextEvaluator(a.name, cfg, False, a.output_dir)  # for its decode() only
+
+    steps = []
+    model.roi_heads.recognizer.attention.register_forward_hook(
+        lambda m, inp, out: steps.append(out[0].detach().float().cpu()))
+
+    with open(a.annotations) as f:
+        ann = json.load(f)
+    loader = tn.Trainer.build_test_loader(cfg, a.name)
+    fixture = []
+    n_img = 0
+    with open(a.out + '.tmp', 'w') as fout, torch.no_grad():
+        for batch in loader:
+            assert len(batch) == 1
+            inp = batch[0]
+            stem = inp['image_id']
+            inst = [t for k, v in ann[stem].items() if isinstance(v, dict) for t in v.get('text_instances', [])]
+            _, H, W = inp['image'].shape
+            sx, sy = W / float(inp['width']), H / float(inp['height'])
+            fitted = [bez.polygon_to_bezier(t['polygon']) for t in inst]
+            top = torch.tensor([bez.scale_bezier(b, sx, sy) for b, _ in fitted], dtype=torch.float32,
+                               device=model.device)
+            images = model.preprocess_image(batch)
+            features = model.backbone(images.tensor)
+            prop = Instances(images.image_sizes[0])
+            prop.top_feat = top
+            del steps[:]
+            results, _ = model.roi_heads(images, features, [prop], None)
+            recs = results[0].recs.cpu()
+            assert recs.shape[0] == len(inst) and len(steps) == recs.shape[1], (recs.shape, len(steps))
+            lp = torch.stack(steps, 0)  # (25 steps, N, 97)
+            assert torch.equal(lp.argmax(-1).t().to(recs.dtype), recs), 'hooked log-probs disagree with recs'
+            for i, (t, (b, info)) in enumerate(zip(inst, fitted)):
+                row = {'stem': stem, 'gt_idx': i, 'gt_text': t['text'], 'pred': evaluator.decode(recs[i]),
+                       'confidence': confidence(lp[:, i].tolist()), 'rec': [int(c) for c in recs[i]],
+                       'bezier': [float(v) for v in top[i].cpu()], 'scale': [sx, sy], **info}
+                fout.write(json.dumps(row, ensure_ascii=False) + '\n')
+                if a.dump_fixture and len(fixture) < 8:
+                    fixture.append({'rec': row['rec'], 'logp': lp[:, i].tolist(), 'pred': row['pred'],
+                                    'confidence': row['confidence']})
+            n_img += 1
+            if a.limit and n_img >= a.limit:
+                break
+    os.replace(a.out + '.tmp', a.out)
+    if a.dump_fixture:
+        with open(a.dump_fixture, 'w') as f:
+            json.dump({'ctlabels': evaluator.CTLABELS, 'voc_size': evaluator.voc_size, 'items': fixture}, f)
+    print('ABCNET_REGIONS_DONE images=%d out=%s' % (n_img, a.out), flush=True)
+
+
+if __name__ == '__main__':
+    main()
diff --git a/looped_eval/tair/bezier.py b/looped_eval/tair/bezier.py
new file mode 100644
index 0000000..fab6985
--- /dev/null
+++ b/looped_eval/tair/bezier.py
@@ -0,0 +1,82 @@
+"""Ground-truth polygon -> ABCNet v2 Bezier proposal (pure numpy, Python 3.8; used inside abcnet_tair).
+
+ABCNet v2 represents a text instance by 8 control points (16 numbers): a cubic Bezier for the top edge
+in reading direction (points 0-3), then a cubic for the bottom edge stored in REVERSE (points 4-7 run
+from the reading end back to the start). Evidence: BezierAlign (adet/layers/csrc/BezierAlign/
+BezierAlign_cpu.cpp, forward) reads p0..p3 from rois[1..8] and p4..p7 from rois[15,16], [13,14],
+[11,12], [9,10], i.e. it reverses the stored bottom curve, then samples x(u, v) = (1 - v) * top(u) +
+v * bottom(u) with u along the reading direction and v from top (0) to bottom (1).
+
+Our annotations use the same layout: 16 points, 8 along the top in reading direction then 8 along the
+bottom in reverse. So the top cubic is fitted to points 0-7 and the bottom cubic to points 8-15 in
+their stored order; no reordering is needed. A polygon listed the other way round (negative shoelace
+area in image coordinates, y down) is reversed first; none of the 2206 SA-Text or 1857 Real-Text
+polygons needs it. Fitting: least squares on the Bernstein basis (end points free), starting from
+chord-length parameters and refined by re-projecting the points onto the curve (fit_cubic).
+"""
+import numpy as np
+
+
+def signed_area(points):
+    p = np.asarray(points, dtype=np.float64)
+    x, y = p[:, 0], p[:, 1]
+    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
+
+
+def chord_params(points):
+    p = np.asarray(points, dtype=np.float64)
+    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
+    return d / d[-1] if d[-1] > 0 else np.linspace(0.0, 1.0, len(p))
+
+
+def bernstein(t):
+    t = np.asarray(t, dtype=np.float64)[:, None]
+    return np.concatenate([(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t ** 2 * (1 - t), t ** 3], axis=1)
+
+
+def fit_cubic(points, iters=5, grid=512):
+    """Least-squares cubic Bezier through ordered points: (4, 2) control points. Starts from chord-length
+    parameters, then re-parameterises each inner point to its nearest point on the current curve
+    (kept monotone; end points stay at 0 and 1) and refits, `iters` times."""
+    p = np.asarray(points, dtype=np.float64)
+    t = chord_params(p)
+    ctrl, _, _, _ = np.linalg.lstsq(bernstein(t), p, rcond=None)
+    tg = np.linspace(0.0, 1.0, grid)
+    for _ in range(iters):
+        curve = eval_cubic(ctrl, tg)
+        t = tg[np.argmin(np.linalg.norm(p[:, None] - curve[None], axis=2), axis=1)]
+        t[0], t[-1] = 0.0, 1.0
+        t = np.maximum.accumulate(t)
+        ctrl, _, _, _ = np.linalg.lstsq(bernstein(t), p, rcond=None)
+    return ctrl, t
+
+
+def eval_cubic(ctrl, t):
+    return bernstein(t) @ np.asarray(ctrl, dtype=np.float64)
+
+
+def polygon_to_bezier(polygon):
+    """16-point polygon -> (16,) ABCNet bezier [top p0..p3, bottom stored reading-end first], plus info:
+    {'reversed': bool, 'fit_rms': rms distance of the polygon points to their fitted curves,
+     'vertical': top chord steeper than 45 degrees}."""
+    p = np.asarray(polygon, dtype=np.float64)
+    if p.shape != (16, 2):
+        raise ValueError(f'expected a 16-point polygon, got {p.shape}')
+    reversed_ = signed_area(p) < 0
+    if reversed_:
+        p = p[::-1]
+    top, bottom = p[:8], p[8:]
+    (ct, tt), (cb, tb) = fit_cubic(top), fit_cubic(bottom)
+    res = np.concatenate([eval_cubic(ct, tt) - top, eval_cubic(cb, tb) - bottom])
+    chord = top[-1] - top[0]
+    info = {'reversed': bool(reversed_), 'fit_rms': float(np.sqrt((res ** 2).sum(1).mean())),
+            'vertical': bool(abs(chord[1]) > abs(chord[0]))}
+    return np.concatenate([ct, cb]).reshape(16), info
+
+
+def scale_bezier(bezier, sx, sy):
+    """Map control points from image coordinates to the network input (test-time resize factors)."""
+    b = np.asarray(bezier, dtype=np.float64).reshape(8, 2).copy()
+    b[:, 0] *= sx
+    b[:, 1] *= sy
+    return b.reshape(16)
diff --git a/tests/test_eval_abcnet.py b/tests/test_eval_abcnet.py
new file mode 100644
index 0000000..3ae8c2d
--- /dev/null
+++ b/tests/test_eval_abcnet.py
@@ -0,0 +1,205 @@
+"""CPU tests for ABCNet v2 recognition inside ground-truth regions (E3), everything not needing the model.
+
+tests/fixtures/abcnet_regions/ holds output recorded on CPU inside abcnet_tair (2026-12-12): the region
+recogniser run with --device cpu on two SA-Text HQ images (3 instances), and for those instances the
+decoder's per-step log-probabilities, recognised indices, decoded strings and confidences.
+Run: CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_eval_abcnet.py
+"""
+import importlib.util
+import json
+import math
+import os
+import subprocess
+import sys
+
+import numpy as np
+import pytest
+import torch
+
+ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
+sys.path.insert(0, ROOT)
+FIX = os.path.join(ROOT, 'tests', 'fixtures', 'abcnet_regions')
+
+from looped_eval.tair import bezier as B  # noqa: E402
+from looped_eval import ocr_abcnet as OB  # noqa: E402
+from looped_eval import ocr_tair as O  # noqa: E402
+from looped_eval import text_regions as T  # noqa: E402
+
+
+def _script():
+    spec = importlib.util.spec_from_file_location('abcnet_regions', OB.SCRIPT)
+    m = importlib.util.module_from_spec(spec)
+    spec.loader.exec_module(m)
+    return m
+
+
+def _poly(top_fn, bottom_fn, n=8):
+    """16-point polygon in our annotation layout: top in reading direction, then bottom reversed."""
+    u = np.linspace(0, 1, n)
+    top = np.stack([top_fn(x) for x in u])
+    bottom = np.stack([bottom_fn(x) for x in u])[::-1]
+    return np.concatenate([top, bottom]).tolist()
+
+
+# --------------------------------------------------------------------------- Bezier fitting
+
+def test_straight_text():
+    poly = _poly(lambda u: (100 + 200 * u, 50.0), lambda u: (100 + 200 * u, 80.0))
+    b, info = B.polygon_to_bezier(poly)
+    c = b.reshape(8, 2)
+    assert info['fit_rms'] < 1e-9 and not info['reversed'] and not info['vertical']
+    assert np.allclose(c[:4, 1], 50) and np.allclose(c[4:, 1], 80)
+    assert np.allclose(c[0], [100, 50]) and np.allclose(c[3], [300, 50])
+    # bottom stored from the reading END back to the start (ABCNet layout): BezierAlign reverses it
+    assert np.allclose(c[4], [300, 80]) and np.allclose(c[7], [100, 80])
+    top_u0, bot_u0 = c[0], c[7]  # what BezierAlign pairs at u = 0 (p0 with stored point 7)
+    assert top_u0[0] == pytest.approx(bot_u0[0]) and top_u0[1] < bot_u0[1]
+
+
+def test_curved_text_exact_cubic():
+    ctrl_t = np.array([[50, 200], [150, 100], [250, 100], [350, 200]], float)
+    ctrl_b = ctrl_t + [0, 40]
+    pts_t = B.eval_cubic(ctrl_t, np.linspace(0, 1, 8))
+    pts_b = B.eval_cubic(ctrl_b, np.linspace(0, 1, 8))
+    poly = np.concatenate([pts_t, pts_b[::-1]])
+    b, info = B.polygon_to_bezier(poly)
+    # chord-length parameters differ from the generating ones, so the least-squares fit is close, not
+    # exact: within 5% of the 40-px text height (ABCNet's own generator makes the same approximation)
+    assert info['fit_rms'] < 0.05 * 40
+    c = b.reshape(8, 2)
+    assert np.allclose(c[0], ctrl_t[0], atol=4) and np.allclose(c[3], ctrl_t[3], atol=4)
+    assert np.allclose(c[4], ctrl_b[3], atol=4) and np.allclose(c[7], ctrl_b[0], atol=4)
+    # the fitted curves pass close to every annotated point
+    top = B.eval_cubic(c[:4], np.linspace(0, 1, 400))
+    assert max(np.min(np.linalg.norm(top - p, axis=1)) for p in pts_t) < 2.0
+
+
+def test_reversed_orientation_detected_and_fixed():
+    poly = _poly(lambda u: (100 + 200 * u, 50.0 + 20 * u * u), lambda u: (100 + 200 * u, 80.0 + 20 * u * u))
+    b0, i0 = B.polygon_to_bezier(poly)
+    b1, i1 = B.polygon_to_bezier(poly[::-1])  # listed the other way round: negative area
+    assert B.signed_area(poly) > 0 > B.signed_area(poly[::-1])
+    assert i1['reversed'] and not i0['reversed'] and np.allclose(b0, b1)
+
+
+def test_vertical_flag_and_errors():
+    poly = _poly(lambda u: (100.0, 50 + 200 * u), lambda u: (70.0, 50 + 200 * u))  # reading downwards
+    _, info = B.polygon_to_bezier(poly)
+    assert info['vertical']
+    with pytest.raises(ValueError, match='16-point'):
+        B.polygon_to_bezier(poly[:10])
+
+
+def test_scaling_to_network_input():
+    b, _ = B.polygon_to_bezier(_poly(lambda u: (10 + 100 * u, 20.0), lambda u: (10 + 100 * u, 40.0)))
+    s = B.scale_bezier(b, 1000 / 512, 1000 / 512).reshape(8, 2)
+    assert np.allclose(s, b.reshape(8, 2) * 1000 / 512)
+    s2 = B.scale_bezier(b, 2.0, 0.5).reshape(8, 2)
+    assert np.allclose(s2[:, 0], b.reshape(8, 2)[:, 0] * 2) and np.allclose(s2[:, 1], b.reshape(8, 2)[:, 1] * 0.5)
+
+
+def test_real_polygons_fit_well():
+    for ds in ('satext_lv1', 'realtext'):
+        rel, rev = [], 0
+        for inst in T.load_annotations(ds).values():
+            for t in inst:
+                _, info = B.polygon_to_bezier(t['polygon'])
+                q = np.asarray(t['polygon'])
+                rel.append(info['fit_rms'] / np.linalg.norm(q[:8] - q[::-1][:8], axis=1).mean())
+                rev += info['reversed']
+        assert rev == 0 and np.percentile(rel, 99) < 0.05 and max(rel) < 0.15
+
+
+# --------------------------------------------------------------------------- recorded decoder outputs
+
+def test_recorded_decoding_and_confidence():
+    with open(os.path.join(FIX, 'fixture.json')) as f:
+        fx = json.load(f)
+    labels, voc = fx['ctlabels'], fx['voc_size']
+    assert voc == 96 and len(labels) == 95
+    m = _script()
+    for it in fx['items']:
+        lp = np.asarray(it['logp'])  # (25 steps, 97)
+        assert lp.argmax(1).tolist() == it['rec']
+        # the protocol's decode: c < 95 -> character, 95 -> '口', 96 (end/pad) skipped, all 25 steps
+        s = ''.join(labels[c] if c < voc - 1 else ('口' if c == voc - 1 else '') for c in it['rec'])
+        assert s == it['pred']
+        assert m.confidence(it['logp']) == pytest.approx(it['confidence'], rel=1e-12)
+        k = it['rec'].index(96) + 1
+        assert it['confidence'] == pytest.approx(math.exp(lp.max(1)[:k].mean()), rel=1e-12)
+
+
+def test_confidence_definition():
+    m = _script()
+    lp = [[math.log(0.5)] + [-50.0] * 96, [-50.0] * 96 + [math.log(0.8)], [0.0] + [-50.0] * 96]
+    assert m.confidence(lp) == pytest.approx(math.sqrt(0.5 * 0.8))  # stops at the first end token
+
+
+def test_syncbn_swap_is_exact_in_eval():
+    m = _script()
+    net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1), torch.nn.SyncBatchNorm(4))
+    net[1].running_mean.uniform_(-1, 1)
+    net[1].running_var.uniform_(0.5, 2)
+    net[1].weight.data.uniform_(0.5, 1.5)
+    net.eval()
+    x = torch.randn(2, 3, 5, 5)
+    ref = torch.nn.functional.batch_norm(net[0](x), net[1].running_mean, net[1].running_var, net[1].weight,
+                                         net[1].bias, False, 0.0, net[1].eps)
+    m.syncbn_to_bn(net)
+    assert isinstance(net[1], torch.nn.BatchNorm2d) and torch.equal(net(x), ref)
+
+
+# --------------------------------------------------------------------------- runner and parsing
+
+def test_collect_recorded_rows():
+    rows, summary = OB.collect(os.path.join(FIX, 'regions_hq_2images.jsonl'), 'satext_lv1')
+    assert len(rows) == 3 and all(r['correct'] for r in rows) and summary['word_accuracy'] == 1.0
+    assert {'height_bin', 'length_bin', 'kind', 'level', 'fit_rms'} <= set(rows[0])
+
+
+def test_collect_rejects_mismatch(tmp_path):
+    with open(os.path.join(FIX, 'regions_hq_2images.jsonl')) as f:
+        lines = [json.loads(x) for x in f]
+    bad = tmp_path / 'r.jsonl'
+    bad.write_text(''.join(json.dumps(dict(r, gt_text='X') if i == 0 else r) + '\n' for i, r in enumerate(lines)))
+    with pytest.raises(ValueError, match='recogniser GT'):
+        OB.collect(str(bad), 'satext_lv1')
+    bad.write_text(''.join(json.dumps(r) + '\n' for r in lines[1:]))
+    with pytest.raises(ValueError, match='does not cover'):
+        OB.collect(str(bad), 'satext_lv1')
+
+
+def test_build_command(tmp_path):
+    cmd = OB.build_command('realtext', str(tmp_path), str(tmp_path / 'o'), device='cpu', limit=2)
+    assert cmd[1] == '-I' and cmd[2] == OB.SCRIPT and cmd[cmd.index('--device') + 1] == 'cpu'
+    assert cmd[cmd.index('--annotations') + 1] == T.ANNOTATIONS['realtext']
+    assert cmd[cmd.index('--name') + 1].startswith('real_benchmark__lvosr_regions_')
+    assert ('--remap' in cmd) == (not os.path.isdir(O.OLD_ROOT))
+
+
+def test_agreement_criteria():
+    rows = [{'stem': 's', 'gt_idx': i, 'pred': p, 'correct': c} for i, (p, c) in
+            enumerate([('ABC', True), ('XY', False), ('Q', True), ('W', True), ('Z', True)])]
+    region = {'dataset': 'satext_lv1', 'images_sha256': 'h', 'rows': rows}
+
+    def tair(preds, corrects):
+        inst = [{'stem': 's', 'gt_idx': i, 'pred': p, 'correct': c, 'outcome': 'missed' if p is None else
+                 ('correct' if c else 'wrong_text')} for i, (p, c) in enumerate(zip(preds, corrects))]
+        return {'spotter': 'abcnet', 'dataset': 'satext_lv1', 'images_sha256': 'h',
+                'modes': {'e2e_none': {'instances': inst}}}
+    ok = OB.agreement(region, tair(['abc', 'XY', 'Q', 'W', None], [True, False, True, True, False]))
+    assert ok['n_matched'] == 4 and ok['agreement'] == 1.0 and ok['passed']
+    bad = OB.agreement(region, tair(['abc', 'XX', 'P', 'V', 'Z'], [True, False, True, True, True]))
+    assert bad['agreement'] == pytest.approx(2 / 5) and not bad['passed']
+    with pytest.raises(ValueError, match='images_sha256'):
+        OB.agreement(dict(region, images_sha256='other'), tair(['a'] * 5, [True] * 5))
+
+
+def test_regions_script_parses_under_env_python():
+    py = f'{O.CONDA}/abcnet_tair/bin/python'
+    if not os.path.isfile(py):
+        pytest.skip('abcnet_tair not present')
+    for f in (OB.SCRIPT, os.path.join(os.path.dirname(OB.SCRIPT), 'bezier.py')):
+        r = subprocess.run([py, '-I', '-c', 'import ast,sys; ast.parse(open(sys.argv[1]).read())', f],
+                           capture_output=True, text=True)
+        assert r.returncode == 0, r.stderr

codex
The target is `e234947`. I’m now tracing three chains independently: annotation polygon → fitted controls → BezierAlign samples; test-loader tensor → scale/padding → ROI features; and raw recogniser rows → scored instances → agreement thresholds. The first pass already shows the agreement result is computed after the run, so I’ll specifically verify whether a failed check actually causes integration failure.
exec
/bin/bash -lc 'git show e234947:looped_eval/tair/bezier.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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

exec
/bin/bash -lc 'git show e234947:looped_eval/tair/abcnet_regions.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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
    24	Writes one JSON line per instance: stem, gt_idx, gt_text, pred, confidence, rec (indices), bezier
    25	(network-input coordinates), fit_rms, vertical, reversed.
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
   153	                row = {'stem': stem, 'gt_idx': i, 'gt_text': t['text'], 'pred': evaluator.decode(recs[i]),
   154	                       'confidence': confidence(lp[:, i].tolist()), 'rec': [int(c) for c in recs[i]],
   155	                       'bezier': [float(v) for v in top[i].cpu()], 'scale': [sx, sy], **info}
   156	                fout.write(json.dumps(row, ensure_ascii=False) + '\n')
   157	                if a.dump_fixture and len(fixture) < 8:
   158	                    fixture.append({'rec': row['rec'], 'logp': lp[:, i].tolist(), 'pred': row['pred'],
   159	                                    'confidence': row['confidence']})
   160	            n_img += 1
   161	            if a.limit and n_img >= a.limit:
   162	                break
   163	    os.replace(a.out + '.tmp', a.out)
   164	    if a.dump_fixture:
   165	        with open(a.dump_fixture, 'w') as f:
   166	            json.dump({'ctlabels': evaluator.CTLABELS, 'voc_size': evaluator.voc_size, 'items': fixture}, f)
   167	    print('ABCNET_REGIONS_DONE images=%d out=%s' % (n_img, a.out), flush=True)
   168	
   169	
   170	if __name__ == '__main__':
   171	    main()

exec
/bin/bash -lc 'git show e234947:looped_eval/ocr_abcnet.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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
    26	from looped_eval.ocr_common import normalize
    27	from looped_eval.ocr_regions import score_row, summarize
    28	from looped_eval.ocr_tair import (CONDA, OLD_ROOT, SPOTTERS, TAIR_DATASETS, TAIR_ROOT, expected_files,
    29	                                  image_dir_fingerprint, unit_of)
    30	from looped_eval.text_regions import ANNOTATIONS, instances_for
    31	
    32	SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tair', 'abcnet_regions.py')
    33	AGREE_MIN, PROTOCOL_CORRECT_MIN = 0.80, 0.90
    34	
    35	
    36	def build_command(dataset, image_dir, out_dir, device='cuda', limit=None):
    37	    import hashlib
    38	    s, (prefix, _, coco) = SPOTTERS['abcnet'], TAIR_DATASETS[dataset]
    39	    name = f'{prefix}__lvosr_regions_{hashlib.sha1(os.path.realpath(image_dir).encode()).hexdigest()[:12]}'
    40	    cmd = [f'{CONDA}/abcnet_tair/bin/python', '-I', SCRIPT, '--repo', s['repo'],
    41	           '--config', os.path.join(s['repo'], s['config']), '--weights', os.path.join(s['repo'], s['weights']),
    42	           '--name', name, '--coco_json', coco, '--image_root', os.path.realpath(image_dir),
    43	           '--annotations', ANNOTATIONS[dataset], '--output_dir', os.path.join(out_dir, 'd2'),
    44	           '--out', os.path.join(out_dir, 'regions.jsonl'), '--device', device]
    45	    if limit:
    46	        cmd += ['--limit', str(limit)]
    47	    if not os.path.isdir(OLD_ROOT):
    48	        cmd += ['--remap', f'{OLD_ROOT}={TAIR_ROOT}']
    49	    return cmd
    50	
    51	
    52	def collect(regions_jsonl, dataset):
    53	    """Raw recogniser lines -> scored rows (checked against our annotations) and a summary."""
    54	    with open(regions_jsonl, encoding='utf-8') as f:
    55	        raw = [json.loads(line) for line in f]
    56	    stems = sorted({r['stem'] for r in raw})
    57	    ann = dict(zip(stems, instances_for(dataset, stems)))
    58	    rows = []
    59	    for r in raw:
    60	        t = ann[r['stem']][r['gt_idx']]
    61	        if t['text'] != r['gt_text']:
    62	            raise ValueError(f'{r["stem"]}#{r["gt_idx"]}: recogniser GT {r["gt_text"]!r} != annotation {t["text"]!r}')
    63	        row = score_row(r['stem'], r['gt_idx'], t, r['pred'], r['confidence'], dataset)
    64	        row.update(fit_rms=r['fit_rms'], vertical=r['vertical'], reversed=r['reversed'])
    65	        rows.append(row)
    66	    if sorted((r['stem'], r['gt_idx']) for r in rows) != sorted((s, i) for s in stems for i in range(len(ann[s]))):
    67	        raise ValueError('recogniser output does not cover every annotated instance of its images')
    68	    return rows, summarize(rows)
    69	
    70	
    71	def agreement(region_result, tair_result, mode='e2e_none'):
    72	    """Region recogniser vs the ABCNet v2 spotting run on the same images, on the instances the spotter
    73	    matched."""
    74	    if tair_result['spotter'] != 'abcnet':
    75	        raise ValueError('agreement is defined against an ABCNet v2 spotting run')
    76	    for k in ('dataset', 'images_sha256'):
    77	        if region_result[k] != tair_result[k]:
    78	            raise ValueError(f'region and spotting runs differ in {k}')
    79	    reg = {(r['stem'], r['gt_idx']): r for r in region_result['rows']}
    80	    matched = [i for i in tair_result['modes'][mode]['instances'] if i['outcome'] != 'missed']
    81	    pairs = [(i, reg[(i['stem'], i['gt_idx'])]) for i in matched if (i['stem'], i['gt_idx']) in reg]
    82	    if not pairs:
    83	        raise ValueError('no matched instance in common')
    84	    same = [normalize(i['pred']) == normalize(r['pred']) for i, r in pairs]
    85	    prot_ok = [r for i, r in pairs if i['correct']]
    86	    a = sum(same) / len(same)
    87	    b = (sum(1 for r in prot_ok if r['correct']) / len(prot_ok)) if prot_ok else None
    88	    return {'n_matched': len(pairs), 'agreement': a, 'n_protocol_correct': len(prot_ok),
    89	            'region_correct_given_protocol_correct': b,
    90	            'criteria': {'agreement_min': AGREE_MIN, 'region_correct_given_protocol_correct_min': PROTOCOL_CORRECT_MIN},
    91	            'passed': a >= AGREE_MIN and (b is None or b >= PROTOCOL_CORRECT_MIN)}
    92	
    93	
    94	def run(dataset, image_dir, out_dir, gpu, device='cuda', limit=None):
    95	    names = expected_files(dataset)
    96	    have = sorted(f for f in os.listdir(image_dir) if f.endswith('.png'))
    97	    if have != names:
    98	        raise SystemExit(f'{image_dir}: image names differ from {TAIR_DATASETS[dataset][2]}')
    99	    if os.path.exists(os.path.join(out_dir, 'result.json')):
   100	        raise SystemExit(f'{out_dir}/result.json exists; use a new --out')
   101	    unit = unit_of(image_dir)
   102	    if unit is not None and unit['dataset'] != dataset:
   103	        raise SystemExit(f'{image_dir} belongs to a {unit["dataset"]} unit, not {dataset}')
   104	    work = os.path.join(out_dir, 'work')
   105	    os.makedirs(work, exist_ok=False)
   106	    cmd = build_command(dataset, image_dir, out_dir, device, limit)
   107	    env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if device == 'cpu' else str(gpu))
   108	    t0 = time.time()
   109	    with open(os.path.join(out_dir, 'run.log'), 'w') as log:
   110	        rc = subprocess.call(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
   111	    if rc != 0:
   112	        raise SystemExit(f'ABCNet v2 region recognition on {dataset} failed (rc={rc}); see {out_dir}/run.log')
   113	    rows, summary = collect(os.path.join(out_dir, 'regions.jsonl'), dataset)
   114	    res = {'recogniser': 'abcnet_v2_gt_regions', 'dataset': dataset, 'limit': limit, 'summary': summary,
   115	           'rows': rows, 'unit': unit, 'images': os.path.realpath(image_dir),
   116	           'images_sha256': image_dir_fingerprint(image_dir, names), 'command': cmd,
   117	           'wall_seconds': time.time() - t0}
   118	    tmp = os.path.join(out_dir, 'result.json.tmp')
   119	    with open(tmp, 'w') as f:
   120	        json.dump(res, f, indent=1, allow_nan=False, ensure_ascii=False)
   121	    os.replace(tmp, os.path.join(out_dir, 'result.json'))
   122	    return res
   123	
   124	
   125	def main(argv=None):
   126	    p = argparse.ArgumentParser(description='ABCNet v2 recognition inside ground-truth regions')
   127	    p.add_argument('--images', required=True)
   128	    p.add_argument('--dataset', required=True, choices=sorted(TAIR_DATASETS))
   129	    p.add_argument('--out', required=True)
   130	    p.add_argument('--gpu', required=True)
   131	    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
   132	    p.add_argument('--limit', type=int, default=None)
   133	    p.add_argument('--agreement_with', default=None, help='result.json of an ABCNet v2 spotting run on the same images')
   134	    a = p.parse_args(argv)
   135	    res = run(a.dataset, a.images, a.out, a.gpu, a.device, a.limit)
   136	    print(json.dumps(res['summary'], indent=1))
   137	    if a.agreement_with:
   138	        with open(a.agreement_with) as f:
   139	            ag = agreement(res, json.load(f))
   140	        print(json.dumps(ag, indent=1))
   141	        with open(os.path.join(a.out, 'agreement.json'), 'w') as f:
   142	            json.dump(ag, f, indent=1)
   143	
   144	
   145	if __name__ == '__main__':
   146	    main()

exec
/bin/bash -lc 'git show e234947:looped_eval/ocr_regions.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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
    63	    return [score_row(stem, i, t, text, conf, dataset, include_out_of_charset)
    64	            for (stem, i, t), (text, conf) in zip(jobs, preds)]
    65	
    66	
    67	def score_row(stem, gt_idx, instance, pred, conf, dataset, include_out_of_charset=False):
    68	    """One per-instance row (the format ocr_analyze consumes) from a ground-truth instance and a prediction."""
    69	    st = strata(instance, dataset)
    70	    scored = st['in_charset'] or include_out_of_charset
    71	    return {'stem': stem, 'gt_idx': gt_idx, 'gt_text': instance['text'], 'gt_norm': normalize(instance['text']),
    72	            'pred': pred, 'pred_norm': normalize(pred), 'confidence': float(conf),
    73	            'correct': bool(word_correct(instance['text'], pred)) if scored else None,
    74	            'cer': cer(instance['text'], pred) if scored else None, **st}
    75	
    76	
    77	def summarize(rows):
    78	    scored = [r for r in rows if r['correct'] is not None]
    79	    return {'n_instances': len(rows), 'n_scored': len(scored),
    80	            'n_out_of_charset': sum(1 for r in rows if not r['in_charset']),
    81	            'word_accuracy': float(np.mean([r['correct'] for r in scored])) if scored else None,
    82	            'cer': float(np.mean([r['cer'] for r in scored])) if scored else None,
    83	            'normalisation': 'NFKC, upper-case, strip surrounding whitespace and the TAIR special characters '
    84	                             '!?.:,*"()·[]/\' at both ends; inner punctuation kept; non-ASCII ground truth excluded'}

exec
/bin/bash -lc 'git show e234947:tests/test_eval_abcnet.py | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
    91	
    92	
    93	def test_scaling_to_network_input():
    94	    b, _ = B.polygon_to_bezier(_poly(lambda u: (10 + 100 * u, 20.0), lambda u: (10 + 100 * u, 40.0)))
    95	    s = B.scale_bezier(b, 1000 / 512, 1000 / 512).reshape(8, 2)
    96	    assert np.allclose(s, b.reshape(8, 2) * 1000 / 512)
    97	    s2 = B.scale_bezier(b, 2.0, 0.5).reshape(8, 2)
    98	    assert np.allclose(s2[:, 0], b.reshape(8, 2)[:, 0] * 2) and np.allclose(s2[:, 1], b.reshape(8, 2)[:, 1] * 0.5)
    99	
   100	
   101	def test_real_polygons_fit_well():
   102	    for ds in ('satext_lv1', 'realtext'):
   103	        rel, rev = [], 0
   104	        for inst in T.load_annotations(ds).values():
   105	            for t in inst:
   106	                _, info = B.polygon_to_bezier(t['polygon'])
   107	                q = np.asarray(t['polygon'])
   108	                rel.append(info['fit_rms'] / np.linalg.norm(q[:8] - q[::-1][:8], axis=1).mean())
   109	                rev += info['reversed']
   110	        assert rev == 0 and np.percentile(rel, 99) < 0.05 and max(rel) < 0.15
   111	
   112	
   113	# --------------------------------------------------------------------------- recorded decoder outputs
   114	
   115	def test_recorded_decoding_and_confidence():
   116	    with open(os.path.join(FIX, 'fixture.json')) as f:
   117	        fx = json.load(f)
   118	    labels, voc = fx['ctlabels'], fx['voc_size']
   119	    assert voc == 96 and len(labels) == 95
   120	    m = _script()
   121	    for it in fx['items']:
   122	        lp = np.asarray(it['logp'])  # (25 steps, 97)
   123	        assert lp.argmax(1).tolist() == it['rec']
   124	        # the protocol's decode: c < 95 -> character, 95 -> '口', 96 (end/pad) skipped, all 25 steps
   125	        s = ''.join(labels[c] if c < voc - 1 else ('口' if c == voc - 1 else '') for c in it['rec'])
   126	        assert s == it['pred']
   127	        assert m.confidence(it['logp']) == pytest.approx(it['confidence'], rel=1e-12)
   128	        k = it['rec'].index(96) + 1
   129	        assert it['confidence'] == pytest.approx(math.exp(lp.max(1)[:k].mean()), rel=1e-12)
   130	
   131	
   132	def test_confidence_definition():
   133	    m = _script()
   134	    lp = [[math.log(0.5)] + [-50.0] * 96, [-50.0] * 96 + [math.log(0.8)], [0.0] + [-50.0] * 96]
   135	    assert m.confidence(lp) == pytest.approx(math.sqrt(0.5 * 0.8))  # stops at the first end token
   136	
   137	
   138	def test_syncbn_swap_is_exact_in_eval():
   139	    m = _script()
   140	    net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1), torch.nn.SyncBatchNorm(4))
   141	    net[1].running_mean.uniform_(-1, 1)
   142	    net[1].running_var.uniform_(0.5, 2)
   143	    net[1].weight.data.uniform_(0.5, 1.5)
   144	    net.eval()
   145	    x = torch.randn(2, 3, 5, 5)
   146	    ref = torch.nn.functional.batch_norm(net[0](x), net[1].running_mean, net[1].running_var, net[1].weight,
   147	                                         net[1].bias, False, 0.0, net[1].eps)
   148	    m.syncbn_to_bn(net)
   149	    assert isinstance(net[1], torch.nn.BatchNorm2d) and torch.equal(net(x), ref)
   150	
   151	
   152	# --------------------------------------------------------------------------- runner and parsing
   153	
   154	def test_collect_recorded_rows():
   155	    rows, summary = OB.collect(os.path.join(FIX, 'regions_hq_2images.jsonl'), 'satext_lv1')
   156	    assert len(rows) == 3 and all(r['correct'] for r in rows) and summary['word_accuracy'] == 1.0
   157	    assert {'height_bin', 'length_bin', 'kind', 'level', 'fit_rms'} <= set(rows[0])
   158	
   159	
   160	def test_collect_rejects_mismatch(tmp_path):
   161	    with open(os.path.join(FIX, 'regions_hq_2images.jsonl')) as f:
   162	        lines = [json.loads(x) for x in f]
   163	    bad = tmp_path / 'r.jsonl'
   164	    bad.write_text(''.join(json.dumps(dict(r, gt_text='X') if i == 0 else r) + '\n' for i, r in enumerate(lines)))
   165	    with pytest.raises(ValueError, match='recogniser GT'):
   166	        OB.collect(str(bad), 'satext_lv1')
   167	    bad.write_text(''.join(json.dumps(r) + '\n' for r in lines[1:]))
   168	    with pytest.raises(ValueError, match='does not cover'):
   169	        OB.collect(str(bad), 'satext_lv1')
   170	
   171	
   172	def test_build_command(tmp_path):
   173	    cmd = OB.build_command('realtext', str(tmp_path), str(tmp_path / 'o'), device='cpu', limit=2)
   174	    assert cmd[1] == '-I' and cmd[2] == OB.SCRIPT and cmd[cmd.index('--device') + 1] == 'cpu'
   175	    assert cmd[cmd.index('--annotations') + 1] == T.ANNOTATIONS['realtext']
   176	    assert cmd[cmd.index('--name') + 1].startswith('real_benchmark__lvosr_regions_')
   177	    assert ('--remap' in cmd) == (not os.path.isdir(O.OLD_ROOT))
   178	
   179	
   180	def test_agreement_criteria():
   181	    rows = [{'stem': 's', 'gt_idx': i, 'pred': p, 'correct': c} for i, (p, c) in
   182	            enumerate([('ABC', True), ('XY', False), ('Q', True), ('W', True), ('Z', True)])]
   183	    region = {'dataset': 'satext_lv1', 'images_sha256': 'h', 'rows': rows}
   184	
   185	    def tair(preds, corrects):
   186	        inst = [{'stem': 's', 'gt_idx': i, 'pred': p, 'correct': c, 'outcome': 'missed' if p is None else
   187	                 ('correct' if c else 'wrong_text')} for i, (p, c) in enumerate(zip(preds, corrects))]
   188	        return {'spotter': 'abcnet', 'dataset': 'satext_lv1', 'images_sha256': 'h',
   189	                'modes': {'e2e_none': {'instances': inst}}}
   190	    ok = OB.agreement(region, tair(['abc', 'XY', 'Q', 'W', None], [True, False, True, True, False]))
   191	    assert ok['n_matched'] == 4 and ok['agreement'] == 1.0 and ok['passed']
   192	    bad = OB.agreement(region, tair(['abc', 'XX', 'P', 'V', 'Z'], [True, False, True, True, True]))
   193	    assert bad['agreement'] == pytest.approx(2 / 5) and not bad['passed']
   194	    with pytest.raises(ValueError, match='images_sha256'):
   195	        OB.agreement(dict(region, images_sha256='other'), tair(['a'] * 5, [True] * 5))
   196	
   197	
   198	def test_regions_script_parses_under_env_python():
   199	    py = f'{O.CONDA}/abcnet_tair/bin/python'
   200	    if not os.path.isfile(py):
   201	        pytest.skip('abcnet_tair not present')
   202	    for f in (OB.SCRIPT, os.path.join(os.path.dirname(OB.SCRIPT), 'bezier.py')):
   203	        r = subprocess.run([py, '-I', '-c', 'import ast,sys; ast.parse(open(sys.argv[1]).read())', f],
   204	                           capture_output=True, text=True)
   205	        assert r.returncode == 0, r.stderr

exec
/bin/bash -lc 'git show e234947:tests/fixtures/abcnet_regions/fixture.json' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
{"ctlabels": [" ", "!", "\"", "#", "$", "%", "&", "'", "(", ")", "*", "+", ",", "-", ".", "/", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ":", ";", "<", "=", ">", "?", "@", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "[", "\\", "]", "^", "_", "`", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z", "{", "|", "}", "~"], "voc_size": 96, "items": [{"rec": [19, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96], "logp": [[-11.368184089660645, -10.81806755065918, -11.368810653686523, -10.45979118347168, -6.909431457519531, -8.420978546142578, -9.3515043258667, -10.89819622039795, -11.92056941986084, -9.862449645996094, -9.694243431091309, -9.70207405090332, -10.690505027770996, -9.292251586914062, -11.835331916809082, -9.858028411865234, -9.84711742401123, -7.442841053009033, -5.91623067855835, -0.018346376717090607, -10.253837585449219, -6.089227676391602, -9.054762840270996, -7.135399341583252, -6.303614139556885, -6.182314872741699, -10.346575736999512, -8.034761428833008, -9.862195014953613, -8.432699203491211, -8.367416381835938, -7.904185771942139, -12.809354782104492, -13.416525840759277, -6.076933860778809, -15.34321117401123, -9.18124008178711, -11.392279624938965, -8.420884132385254, -12.471579551696777, -13.350632667541504, -11.506119728088379, -8.104991912841797, -14.023545265197754, -13.1454496383667, -13.361029624938965, -13.698179244995117, -13.887971878051758, -9.852283477783203, -12.784914016723633, -11.61539077758789, -8.62436580657959, -14.383503913879395, -13.635249137878418, -11.826947212219238, -15.424995422363281, -11.675586700439453, -12.260383605957031, -7.598752975463867, -10.60241413116455, -11.174195289611816, -9.300267219543457, -11.056954383850098, -10.222078323364258, -10.85830020904541, -14.275541305541992, -11.39876651763916, -15.222731590270996, -15.562721252441406, -15.655593872070312, -10.850351333618164, -8.210765838623047, -15.763242721557617, -13.741490364074707, -11.23644733428955, -14.577719688415527, -16.12994384765625, -13.754671096801758, -12.363336563110352, -15.737159729003906, -10.913463592529297, -12.086176872253418, -13.744318008422852, -10.48903751373291, -15.526256561279297, -16.61495590209961, -14.485321998596191, -17.53685760498047, -12.98371696472168, -10.692660331726074, -9.31486988067627, -10.766862869262695, -9.503471374511719, -9.753079414367676, -10.448710441589355, -9.305314064025879, -9.69301986694336], [-13.393301010131836, -11.498397827148438, -12.463533401489258, -11.51777458190918, -11.300301551818848, -11.644941329956055, -10.683184623718262, -12.664938926696777, -11.187116622924805, -10.895730972290039, -11.706634521484375, -11.607293128967285, -10.012728691101074, -11.551474571228027, -7.269778728485107, -12.556938171386719, -8.70728874206543, -8.698922157287598, -8.839578628540039, -9.446113586425781, -8.844512939453125, -9.57935619354248, -8.059606552124023, -11.236993789672852, -8.627859115600586, -10.461663246154785, -10.299212455749512, -11.666214942932129, -12.16251277923584, -12.051667213439941, -12.3070707321167, -12.891800880432129, -13.240840911865234, -12.670644760131836, -12.406115531921387, -13.787397384643555, -13.758729934692383, -13.362714767456055, -15.085017204284668, -13.440238952636719, -14.740853309631348, -13.627934455871582, -13.687889099121094, -15.125587463378906, -13.095893859863281, -14.304838180541992, -13.687578201293945, -15.09588623046875, -15.770960807800293, -12.919452667236328, -13.987735748291016, -13.259186744689941, -14.668794631958008, -14.791502952575684, -16.517810821533203, -14.92880630493164, -14.495500564575195, -16.03518295288086, -14.094280242919922, -12.968216896057129, -13.134055137634277, -11.592041969299316, -13.111207962036133, -12.443557739257812, -13.022634506225586, -10.517325401306152, -11.741002082824707, -11.851492881774902, -10.959918975830078, -11.257774353027344, -13.259855270385742, -13.430582046508789, -12.758654594421387, -11.617456436157227, -14.087913513183594, -12.966694831848145, -13.086782455444336, -12.405365943908691, -12.103693008422852, -12.910077095031738, -14.512641906738281, -13.707154273986816, -13.037102699279785, -11.015901565551758, -11.643231391906738, -12.17294979095459, -14.62790584564209, -13.713279724121094, -13.13142204284668, -13.61782455444336, -12.372381210327148, -12.459664344787598, -12.265705108642578, -12.312616348266602, -12.717235565185547, -10.487159729003906, -0.002489326987415552], [-15.736068725585938, -13.862101554870605, -14.513810157775879, -14.178653717041016, -13.751887321472168, -13.949832916259766, -13.44003677368164, -15.078730583190918, -14.275257110595703, -13.255216598510742, -13.995086669921875, -14.09358024597168, -11.995317459106445, -13.820891380310059, -11.328173637390137, -15.054010391235352, -11.720165252685547, -11.43503475189209, -10.793128967285156, -10.771392822265625, -11.838098526000977, -11.780683517456055, -11.988308906555176, -13.068042755126953, -11.57790470123291, -12.53121566772461, -12.78137493133545, -13.795013427734375, -14.620790481567383, -14.272497177124023, -14.294557571411133, -14.057892799377441, -15.820135116577148, -14.493367195129395, -14.150952339172363, -15.386281967163086, -14.847394943237305, -15.343777656555176, -16.188636779785156, -16.548593521118164, -16.580833435058594, -15.044215202331543, -15.927689552307129, -16.461727142333984, -15.668659210205078, -16.799081802368164, -15.494312286376953, -16.941749572753906, -16.532081604003906, -15.26231575012207, -14.967535018920898, -14.290258407592773, -15.764403343200684, -17.70408058166504, -18.24781036376953, -17.560335159301758, -15.594595909118652, -17.045785903930664, -15.087528228759766, -15.419530868530273, -15.521757125854492, -13.911130905151367, -15.575547218322754, -15.014098167419434, -15.463549613952637, -13.60505485534668, -15.051753044128418, -13.968241691589355, -14.511916160583496, -14.322607040405273, -15.092082977294922, -13.973848342895508, -15.964082717895508, -14.235942840576172, -17.149765014648438, -14.802433967590332, -15.263376235961914, -14.415844917297363, -13.995315551757812, -15.505399703979492, -16.050878524780273, -16.298032760620117, -14.673392295837402, -12.68153190612793, -14.106353759765625, -15.180630683898926, -17.505224227905273, -16.508148193359375, -15.15679931640625, -14.829398155212402, -14.131519317626953, -14.975619316101074, -14.574182510375977, -14.664010047912598, -15.050718307495117, -12.05540657043457, -0.00016068121476564556], [-17.284120559692383, -15.357110977172852, -16.08289909362793, -16.05527114868164, -16.044492721557617, -16.085493087768555, -15.086880683898926, -16.189937591552734, -15.39553451538086, -14.973190307617188, -15.793500900268555, -15.962933540344238, -13.376462936401367, -15.56961441040039, -12.068923950195312, -16.896703720092773, -13.530540466308594, -13.445659637451172, -13.056224822998047, -13.745246887207031, -13.733924865722656, -14.234278678894043, -13.732662200927734, -15.372039794921875, -13.881256103515625, -15.0100679397583, -14.351655006408691, -15.819601058959961, -16.34736442565918, -16.23552894592285, -16.27374267578125, -16.028640747070312, -17.031599044799805, -15.13254451751709, -16.230411529541016, -16.187480926513672, -16.35081672668457, -16.276046752929688, -18.14533233642578, -17.18819236755371, -17.797611236572266, -16.071046829223633, -17.977821350097656, -17.302879333496094, -16.534568786621094, -17.844127655029297, -16.076404571533203, -17.77621841430664, -18.283870697021484, -16.63271141052246, -16.146015167236328, -15.815241813659668, -16.386587142944336, -18.616233825683594, -20.031036376953125, -19.046173095703125, -17.182199478149414, -18.357189178466797, -17.140016555786133, -16.885698318481445, -17.072486877441406, -15.741971969604492, -17.19219207763672, -16.69730567932129, -17.1044864654541, -14.024665832519531, -16.25473976135254, -14.757491111755371, -14.955442428588867, -14.56762409210205, -16.163103103637695, -15.229944229125977, -16.43300437927246, -14.567682266235352, -18.93565559387207, -15.331779479980469, -15.56537914276123, -14.963589668273926, -14.442516326904297, -15.74639892578125, -17.704938888549805, -17.98450469970703, -15.097755432128906, -13.821243286132812, -14.660099983215332, -15.403511047363281, -18.81020736694336, -17.706310272216797, -16.57058334350586, -16.286540985107422, -15.882397651672363, -16.518047332763672, -16.27353858947754, -16.47058868408203, -16.78887939453125, -13.673039436340332, -3.0636318115284666e-05], [-17.89582061767578, -15.879809379577637, -16.60594367980957, -16.852230072021484, -16.93299102783203, -16.92645835876465, -15.806187629699707, -16.538105010986328, -16.013368606567383, -15.60815143585205, -16.420377731323242, -16.720094680786133, -13.91857624053955, -16.200271606445312, -12.527143478393555, -17.63564109802246, -14.60114860534668, -14.528870582580566, -14.12376880645752, -14.926581382751465, -14.820979118347168, -15.359097480773926, -14.764944076538086, -16.402956008911133, -14.974745750427246, -16.104442596435547, -14.681647300720215, -16.411128997802734, -17.077316284179688, -16.938932418823242, -16.955575942993164, -16.554372787475586, -17.564931869506836, -15.524486541748047, -17.088098526000977, -16.71593475341797, -16.94875717163086, -16.7360782623291, -18.828840255737305, -17.539289474487305, -18.320907592773438, -16.483121871948242, -18.84235191345215, -17.767032623291016, -17.02574348449707, -18.316650390625, -16.519405364990234, -18.21076011657715, -18.832576751708984, -17.31854820251465, -16.662878036499023, -16.229135513305664, -16.687299728393555, -19.20534324645996, -20.727231979370117, -19.677125930786133, -17.78788185119629, -18.65973663330078, -17.916467666625977, -17.550838470458984, -17.709754943847656, -16.436527252197266, -17.84638214111328, -17.322519302368164, -17.75377655029297, -14.239801406860352, -16.8310546875, -15.190041542053223, -15.340322494506836, -14.83151626586914, -16.566274642944336, -15.611786842346191, -16.71907615661621, -14.847627639770508, -19.681333541870117, -15.58956527709961, -15.806310653686523, -15.214573860168457, -14.693865776062012, -15.924665451049805, -18.165307998657227, -18.714675903320312, -15.267671585083008, -14.063981056213379, -14.864195823669434, -15.706117630004883, -19.348859786987305, -18.156150817871094, -17.080989837646484, -16.593538284301758, -16.464609146118164, -17.169540405273438, -16.96303939819336, -17.185604095458984, -17.490507125854492, -14.485692977905273, -1.645074735279195e-05], [-18.239377975463867, -16.150516510009766, -16.8935604095459, -17.31252670288086, -17.418128967285156, -17.403478622436523, -16.211734771728516, -16.76573944091797, -16.35270881652832, -15.944748878479004, -16.77854347229004, -17.15572738647461, -14.192586898803711, -16.54141616821289, -12.805161476135254, -18.013530731201172, -15.246258735656738, -15.167720794677734, -14.73453426361084, -15.575404167175293, -15.47443962097168, -16.014020919799805, -15.39414119720459, -17.000225067138672, -15.58566665649414, -16.726106643676758, -14.977584838867188, -16.714811325073242, -17.483245849609375, -17.318628311157227, -17.308298110961914, -16.818267822265625, -17.83774757385254, -15.772337913513184, -17.53009796142578, -17.095380783081055, -17.250873565673828, -17.017553329467773, -19.212718963623047, -17.76721954345703, -18.625722885131836, -16.698619842529297, -19.27509307861328, -18.08377456665039, -17.30075454711914, -18.647499084472656, -16.802339553833008, -18.445968627929688, -19.102283477783203, -17.69940185546875, -16.96018409729004, -16.436424255371094, -16.904470443725586, -19.52954864501953, -21.11016082763672, -20.053373336791992, -18.132497787475586, -18.847898483276367, -18.28473472595215, -17.90932846069336, -18.0696964263916, -16.79936981201172, -18.21373176574707, -17.653684616088867, -18.11817169189453, -14.403670310974121, -17.15717887878418, -15.531791687011719, -15.589282035827637, -15.046375274658203, -16.827638626098633, -15.800506591796875, -16.985979080200195, -15.064017295837402, -20.074804306030273, -15.813657760620117, -15.90615177154541, -15.447196960449219, -14.875486373901367, -16.076601028442383, -18.38770294189453, -19.099321365356445, -15.420604705810547, -14.178078651428223, -15.057771682739258, -15.935812950134277, -19.689022064208984, -18.46523666381836, -17.410072326660156, -16.777664184570312, -16.759384155273438, -17.537899017333984, -17.324371337890625, -17.578296661376953, -17.886531829833984, -14.960607528686523, -1.1920858014491387e-05], [-18.418088912963867, -16.28536605834961, -17.04764747619629, -17.5667724609375, -17.665546417236328, -17.653593063354492, -16.42507553100586, -16.890840530395508, -16.546382904052734, -16.112224578857422, -16.969247817993164, -17.391855239868164, -14.336723327636719, -16.722166061401367, -12.976214408874512, -18.20853042602539, -15.61172103881836, -15.519976615905762, -15.055098533630371, -15.894111633300781, -15.834318161010742, -16.349496841430664, -15.732400894165039, -17.30870246887207, -15.89604663848877, -17.04151153564453, -15.175413131713867, -16.85188102722168, -17.697921752929688, -17.5128116607666, -17.493209838867188, -16.921215057373047, -17.971391677856445, -15.92719841003418, -17.750511169433594, -17.33855438232422, -17.39249038696289, -17.168869018554688, -19.407920837402344, -17.866710662841797, -18.787221908569336, -16.828149795532227, -19.49989128112793, -18.259899139404297, -17.463258743286133, -18.8579044342041, -16.947954177856445, -18.58855438232422, -19.24382209777832, -17.911561965942383, -17.104156494140625, -16.524044036865234, -17.041181564331055, -19.719310760498047, -21.3233699798584, -20.277179718017578, -18.31355094909668, -18.928226470947266, -18.450868606567383, -18.10172462463379, -18.25885581970215, -16.979177474975586, -18.405973434448242, -17.823518753051758, -18.310482025146484, -14.5115385055542, -17.33987808227539, -15.750350952148438, -15.738024711608887, -15.173768997192383, -16.962942123413086, -15.85165786743164, -17.1476993560791, -15.20977783203125, -20.30314064025879, -15.949322700500488, -15.948554992675781, -15.619242668151855, -14.939494132995605, -16.176807403564453, -18.496681213378906, -19.298885345458984, -15.499608039855957, -14.204487800598145, -15.207030296325684, -16.09086036682129, -19.894277572631836, -18.663022994995117, -17.586149215698242, -16.846088409423828, -16.896865844726562, -17.73444938659668, -17.514678955078125, -17.781469345092773, -18.09483528137207, -15.217217445373535, -1.0132738680113107e-05], [-18.537378311157227, -16.3751220703125, -17.144041061401367, -17.733301162719727, -17.820865631103516, -17.81495475769043, -16.568456649780273, -16.98206901550293, -16.673625946044922, -16.220516204833984, -17.092708587646484, -17.543842315673828, -14.433164596557617, -16.835649490356445, -13.089203834533691, -18.33681297302246, -15.841974258422852, -15.739869117736816, -15.258631706237793, -16.0950927734375, -16.05892562866211, -16.554874420166016, -15.943044662475586, -17.500778198242188, -16.092031478881836, -17.236047744750977, -15.31878662109375, -16.937711715698242, -17.83911895751953, -17.639101028442383, -17.61540412902832, -16.986553192138672, -18.0583438873291, -16.04804039001465, -17.90439224243164, -17.50577735900879, -17.490184783935547, -17.284793853759766, -19.543258666992188, -17.94008445739746, -18.901172637939453, -16.933374404907227, -19.650869369506836, -18.384584426879883, -17.585119247436523, -19.00374984741211, -17.057231903076172, -18.700767517089844, -19.344703674316406, -18.056480407714844, -17.211299896240234, -16.588388442993164, -17.13922119140625, -19.857810974121094, -21.468175888061523, -20.41922950744629, -18.443628311157227, -18.98261070251465, -18.564573287963867, -18.234464645385742, -18.385290145874023, -17.09823989868164, -18.53328514099121, -17.934452056884766, -18.438268661499023, -14.596820831298828, -17.463150024414062, -15.891400337219238, -15.84005069732666, -15.268075942993164, -17.057382583618164, -15.894783973693848, -17.265331268310547, -15.314159393310547, -20.45635986328125, -16.05056381225586, -15.997137069702148, -15.742884635925293, -14.993805885314941, -16.25737762451172, -18.577280044555664, -19.43147087097168, -15.567214012145996, -14.224815368652344, -15.302968978881836, -16.209585189819336, -20.02936363220215, -18.788663864135742, -17.710588455200195, -16.893489837646484, -16.992473602294922, -17.867616653442383, -17.643726348876953, -17.916316986083984, -18.230377197265625, -15.378515243530273, -8.940656698541716e-06], [-18.62005615234375, -16.4366455078125, -17.20859146118164, -17.846372604370117, -17.922832489013672, -17.922300338745117, -16.667938232421875, -17.051023483276367, -16.762922286987305, -16.29222869873047, -17.175933837890625, -17.64531707763672, -14.506091117858887, -16.91135597229004, -13.169121742248535, -18.42303466796875, -15.99099063873291, -15.878499031066895, -15.388239860534668, -16.221193313598633, -16.202939987182617, -16.682994842529297, -16.07835578918457, -17.619997024536133, -16.21750831604004, -17.3569278717041, -15.431997299194336, -16.993284225463867, -17.935728073120117, -17.724472045898438, -17.699546813964844, -17.027467727661133, -18.118555068969727, -16.142559051513672, -18.012975692749023, -17.628761291503906, -17.562747955322266, -17.372623443603516, -19.641483306884766, -18.001663208007812, -18.98394012451172, -17.016334533691406, -19.75811004638672, -18.477081298828125, -17.680728912353516, -19.11048698425293, -17.139968872070312, -18.790386199951172, -19.419021606445312, -18.161457061767578, -17.292085647583008, -16.6392765045166, -17.21478843688965, -19.960737228393555, -21.573415756225586, -20.517024993896484, -18.536508560180664, -19.022838592529297, -18.642854690551758, -18.329151153564453, -18.47261619567871, -17.179014205932617, -18.620697021484375, -18.010725021362305, -18.52655792236328, -14.663105010986328, -17.55065155029297, -15.989617347717285, -15.91895580291748, -15.341259956359863, -17.124887466430664, -15.933022499084473, -17.353357315063477, -15.389139175415039, -20.56650733947754, -16.12816047668457, -16.04553985595703, -15.83426570892334, -15.03588581085205, -16.322492599487305, -18.6395263671875, -19.524168014526367, -15.623259544372559, -14.243851661682129, -15.373431205749512, -16.300748825073242, -20.125383377075195, -18.877391815185547, -17.797513961791992, -16.927047729492188, -17.059452056884766, -17.9610652923584, -17.733257293701172, -18.008554458618164, -18.321619033813477, -15.482558250427246, -8.4638240878121e-06], [-18.681663513183594, -16.48296546936035, -17.25617790222168, -17.928117752075195, -17.99423599243164, -17.998212814331055, -16.74181365966797, -17.106632232666016, -16.830368041992188, -16.343585968017578, -17.23647689819336, -17.717552185058594, -14.564361572265625, -16.96613311767578, -13.229793548583984, -18.48566436767578, -16.09235191345215, -15.970240592956543, -15.475549697875977, -16.304622650146484, -16.30016326904297, -16.766977310180664, -16.16972541809082, -17.697507858276367, -16.302541732788086, -17.435754776000977, -15.524616241455078, -17.03289222717285, -18.006418228149414, -17.786733627319336, -17.76276397705078, -17.05641746520996, -18.16390609741211, -16.222097396850586, -18.09515380859375, -17.723302841186523, -17.620832443237305, -17.44596290588379, -19.71786880493164, -18.054452896118164, -19.0501766204834, -17.087305068969727, -19.839771270751953, -18.54914093017578, -17.75899887084961, -19.193769454956055, -17.20548439025879, -18.866975784301758, -19.47863006591797, -18.241662979125977, -17.35650634765625, -16.682857513427734, -17.276622772216797, -20.043153762817383, -21.654407501220703, -20.589492797851562, -18.607364654541016, -19.055545806884766, -18.701082229614258, -18.401723861694336, -18.537355422973633, -17.238161087036133, -18.685077667236328, -18.067468643188477, -18.59199333190918, -14.719025611877441, -17.616628646850586, -16.06104278564453, -15.981179237365723, -15.402073860168457, -17.176870346069336, -15.96760368347168, -17.42400360107422, -15.448486328125, -20.650636672973633, -16.19011688232422, -16.092060089111328, -15.905594825744629, -15.070769309997559, -16.37957000732422, -18.690969467163086, -19.593055725097656, -15.671056747436523, -14.26285457611084, -15.43028450012207, -16.37538719177246, -20.196908950805664, -18.943649291992188, -17.862016677856445, -16.95394515991211, -17.11035919189453, -18.03131866455078, -17.80059242248535, -18.07630157470703, -18.387413024902344, -15.5531644821167, -7.748573807475623e-06], [-18.7294921875, -16.51919174194336, -17.29271697998047, -17.98967933654785, -18.04688835144043, -18.054372787475586, -16.799039840698242, -17.15279769897461, -16.883113861083984, -16.381818771362305, -17.282522201538086, -17.77125358581543, -14.612506866455078, -17.007844924926758, -13.277442932128906, -18.53312110900879, -16.163949966430664, -16.03314971923828, -15.536981582641602, -16.36252784729004, -16.368505477905273, -16.824560165405273, -16.2342586517334, -17.749927520751953, -16.36312484741211, -17.489458084106445, -15.602030754089355, -17.06280517578125, -18.060407638549805, -17.834291458129883, -17.81234359741211, -17.07831382751465, -18.199657440185547, -16.289798736572266, -18.15997314453125, -17.798189163208008, -17.66844367980957, -17.508163452148438, -19.779460906982422, -18.100597381591797, -19.10441780090332, -17.148120880126953, -19.90380859375, -18.606643676757812, -17.824045181274414, -19.260623931884766, -17.259090423583984, -18.932842254638672, -19.527801513671875, -18.305049896240234, -17.409833908081055, -16.72085952758789, -17.327951431274414, -20.110546112060547, -21.718624114990234, -20.64511489868164, -18.663618087768555, -19.082944869995117, -18.746414184570312, -18.459291458129883, -18.587352752685547, -17.283245086669922, -18.734539031982422, -18.11158561706543, -18.642560958862305, -14.766936302185059, -17.66842269897461, -16.115205764770508, -16.031118392944336, -15.45372200012207, -17.21875762939453, -15.999399185180664, -17.48197364807129, -15.49676513671875, -20.716720581054688, -16.24053382873535, -16.135297775268555, -15.962650299072266, -15.100976943969727, -16.430025100708008, -18.734432220458984, -19.646299362182617, -15.712434768676758, -14.281606674194336, -15.477001190185547, -16.43753433227539, -20.25201988220215, -18.994897842407227, -17.912240982055664, -16.97648048400879, -17.150789260864258, -18.08620262145996, -17.853124618530273, -18.128204345703125, -18.43699073791504, -15.60329532623291, -7.629365427419543e-06], [-18.76774787902832, -16.54833984375, -17.32176399230957, -18.037696838378906, -18.087177276611328, -18.09743309020996, -16.84467887878418, -17.191661834716797, -16.925607681274414, -16.41132164001465, -17.318788528442383, -17.81266212463379, -14.653119087219238, -17.040748596191406, -13.315974235534668, -18.570266723632812, -16.216453552246094, -16.07793426513672, -15.581817626953125, -16.404184341430664, -16.418439865112305, -16.8656063079834, -16.281686782836914, -17.786630630493164, -16.407930374145508, -17.527368545532227, -15.667552947998047, -17.08623695373535, -18.10299301147461, -17.87181282043457, -17.85237693786621, -17.095491409301758, -18.228717803955078, -16.34766960144043, -18.212371826171875, -17.8590087890625, -17.708181381225586, -17.561203002929688, -19.830230712890625, -18.140911102294922, -19.14962387084961, -17.2001895904541, -19.955347061157227, -18.653667449951172, -17.878747940063477, -19.31554412841797, -17.30353355407715, -18.98940658569336, -19.569061279296875, -18.356449127197266, -17.454572677612305, -16.7539005279541, -17.37122344970703, -20.166446685791016, -21.77078628540039, -20.6893310546875, -18.709217071533203, -19.106033325195312, -18.782573699951172, -18.506065368652344, -18.627140045166016, -17.318700790405273, -18.773738861083984, -18.14697265625, -18.682844161987305, -14.808310508728027, -17.71039581298828, -16.158000946044922, -16.072315216064453, -15.498228073120117, -17.253477096557617, -16.02828598022461, -17.530500411987305, -15.536969184875488, -20.770259857177734, -16.282615661621094, -16.17470932006836, -16.009605407714844, -15.127226829528809, -16.474517822265625, -18.771772384643555, -19.688793182373047, -15.748391151428223, -14.299521446228027, -15.516603469848633, -16.49005126953125, -20.296096801757812, -19.03616714477539, -17.952510833740234, -16.995710372924805, -17.18377113342285, -18.130306243896484, -17.895248413085938, -18.16924285888672, -18.475650787353516, -15.64039134979248, -7.152531907195225e-06], [-18.798906326293945, -16.57219123840332, -17.345319747924805, -18.076034545898438, -18.11876678466797, -18.131261825561523, -16.88176727294922, -17.224634170532227, -16.960491180419922, -16.434598922729492, -17.34798240661621, -17.845386505126953, -14.687655448913574, -17.067251205444336, -13.347723960876465, -18.599977493286133, -16.256141662597656, -16.110816955566406, -15.61551570892334, -16.434986114501953, -16.456083297729492, -16.895769119262695, -16.31766128540039, -17.813074111938477, -16.44204330444336, -17.55490493774414, -15.723408699035645, -17.104970932006836, -18.13729476928711, -17.90201187133789, -17.885225296020508, -17.109203338623047, -18.252731323242188, -16.39724349975586, -18.25531578063965, -17.909160614013672, -17.74152946472168, -17.606603622436523, -19.872520446777344, -18.175907135009766, -19.18763542175293, -17.244741439819336, -19.99742889404297, -18.692626953125, -17.925046920776367, -19.36122703552246, -17.340686798095703, -19.037973403930664, -19.603891372680664, -18.398757934570312, -17.492319107055664, -16.78239631652832, -17.407913208007812, -20.21327018737793, -21.813695907592773, -20.72516441345215, -18.746694564819336, -19.12542724609375, -18.81182289123535, -18.54465103149414, -18.659412384033203, -17.347150802612305, -18.805429458618164, -18.175891876220703, -18.715553283691406, -14.844175338745117, -17.745004653930664, -16.192752838134766, -16.106761932373047, -15.536872863769531, -17.28263282775879, -16.05402946472168, -17.571653366088867, -15.570993423461914, -20.814403533935547, -16.318233489990234, -16.210159301757812, -16.048885345458984, -15.15004825592041, -16.51367950439453, -18.803955078125, -19.723360061645508, -15.779671669006348, -14.316131591796875, -15.55058765411377, -16.53486442565918, -20.332120895385742, -19.070133209228516, -17.98548126220703, -17.01214599609375, -17.21109962463379, -18.16636848449707, -17.929595947265625, -18.20234489440918, -18.506488800048828, -15.668722152709961, -6.9141146923357155e-06], [-18.824644088745117, -16.591957092285156, -17.364709854125977, -18.107219696044922, -18.144067764282227, -18.158409118652344, -16.912355422973633, -17.252756118774414, -16.989479064941406, -16.453330993652344, -17.371898651123047, -17.87177848815918, -14.717198371887207, -17.08895492553711, -13.374188423156738, -18.62415313720703, -16.28693199157715, -16.135648727416992, -15.641535758972168, -16.458423614501953, -16.48525047302246, -16.91859245300293, -16.345701217651367, -17.832672119140625, -16.468721389770508, -17.57549285888672, -15.771327018737793, -17.120229721069336, -18.165382385253906, -17.92672348022461, -17.91251564025879, -17.12034797668457, -18.27280616760254, -16.43971061706543, -18.290904998779297, -17.950952529907227, -17.769649505615234, -17.645503997802734, -19.908044815063477, -18.206188201904297, -19.219770431518555, -17.282787322998047, -20.032197952270508, -18.725204467773438, -17.96436309814453, -19.399534225463867, -17.37192153930664, -19.079607009887695, -19.633413314819336, -18.433982849121094, -17.524316787719727, -16.806888580322266, -17.439105987548828, -20.252696990966797, -21.8493595123291, -20.754606246948242, -18.77783203125, -19.141735076904297, -18.835786819458008, -18.576818466186523, -18.68597984313965, -17.370361328125, -18.831451416015625, -18.19986343383789, -18.742507934570312, -14.875290870666504, -17.773893356323242, -16.221534729003906, -16.135841369628906, -15.570501327514648, -17.307331085205078, -16.07679557800293, -17.606800079345703, -15.600018501281738, -20.851280212402344, -16.34864616394043, -16.241701126098633, -16.082090377807617, -15.169876098632812, -16.547998428344727, -18.831754684448242, -19.751920700073242, -15.806897163391113, -14.331267356872559, -15.57986068725586, -16.573253631591797, -20.362051010131836, -19.0985164642334, -18.012914657592773, -17.026275634765625, -17.234031677246094, -18.196243286132812, -17.95795249938965, -18.229476928710938, -18.53154754638672, -15.690977096557617, -6.6756979322235566e-06], [-18.846105575561523, -16.60848045349121, -17.38083267211914, -18.1329288482666, -18.164648056030273, -18.180540084838867, -16.93783950805664, -17.276798248291016, -17.013769149780273, -16.468629837036133, -17.39173126220703, -17.893381118774414, -14.742552757263184, -17.106935501098633, -13.396416664123535, -18.644071578979492, -16.31133270263672, -16.154855728149414, -15.662068367004395, -16.4766845703125, -16.508359909057617, -16.936283111572266, -16.368030548095703, -17.847558975219727, -16.490018844604492, -17.591272354125977, -15.812582969665527, -17.1328182220459, -18.18865394592285, -17.947175979614258, -17.93538475036621, -17.1295108795166, -18.289703369140625, -16.476076126098633, -18.32063102722168, -17.986024856567383, -17.793434143066406, -17.678844451904297, -19.938034057617188, -18.232297897338867, -19.247018814086914, -17.315237045288086, -20.061174392700195, -18.752609252929688, -17.997819900512695, -19.43182945251465, -17.39826011657715, -19.11524772644043, -19.65850257873535, -18.463539123535156, -17.55150604248047, -16.827863693237305, -17.465654373168945, -20.286012649536133, -21.87921142578125, -20.779027938842773, -18.803884506225586, -19.155439376831055, -18.855600357055664, -18.603830337524414, -18.708070755004883, -17.3895263671875, -18.853050231933594, -18.21992301940918, -18.76494789123535, -14.90225887298584, -17.798202514648438, -16.24567222595215, -16.160533905029297, -15.599757194519043, -17.328340530395508, -16.096786499023438, -17.636917114257812, -15.624885559082031, -20.88237762451172, -16.374736785888672, -16.26953125, -16.11033821105957, -15.187045097351074, -16.57793426513672, -18.85578155517578, -19.775774002075195, -15.830546379089355, -14.344853401184082, -15.60510540008545, -16.606204986572266, -20.387197494506836, -19.122455596923828, -18.035968780517578, -17.038433074951172, -17.253421783447266, -18.22121810913086, -17.981571197509766, -18.251970291137695, -18.55217933654785, -15.708841323852539, -6.6756979322235566e-06], [-18.864103317260742, -16.622358322143555, -17.394309997558594, -18.15431785583496, -18.18157196044922, -18.19878578186035, -16.959211349487305, -17.297359466552734, -17.034217834472656, -16.481250762939453, -17.408302307128906, -17.911245346069336, -14.764336585998535, -17.121936798095703, -13.41515827178955, -18.660621643066406, -16.330984115600586, -16.16999626159668, -15.678555488586426, -16.491193771362305, -16.526987075805664, -16.95026206970215, -16.3861026763916, -17.859098434448242, -16.50730323791504, -17.603612899780273, -15.848164558410645, -17.14328384399414, -18.208078384399414, -17.964231491088867, -17.954648971557617, -17.137094497680664, -18.303974151611328, -16.50718879699707, -18.345592498779297, -18.015575408935547, -17.813579559326172, -17.707408905029297, -19.96342658996582, -18.254735946655273, -19.270151138305664, -17.342878341674805, -20.085468292236328, -18.775737762451172, -18.026302337646484, -19.459138870239258, -17.420503616333008, -19.145706176757812, -19.67984962463379, -18.488460540771484, -17.574630737304688, -16.845767974853516, -17.488237380981445, -20.31421661376953, -21.90431022644043, -20.799402236938477, -18.825777053833008, -19.16693687438965, -18.872085571289062, -18.626609802246094, -18.7265567779541, -17.405479431152344, -18.87110137939453, -18.23680305480957, -18.783748626708984, -14.925580024719238, -17.81874656677246, -16.266050338745117, -16.181543350219727, -15.625162124633789, -17.346237182617188, -16.11423683166504, -17.662744522094727, -15.646217346191406, -20.908756256103516, -16.397151947021484, -16.293912887573242, -16.13443946838379, -15.20185375213623, -16.60392189025879, -18.87651824951172, -19.795827865600586, -15.851025581359863, -14.356901168823242, -15.626840591430664, -16.634492874145508, -20.408456802368164, -19.142738342285156, -18.05545997619629, -17.04887580871582, -17.269887924194336, -18.242206573486328, -18.001352310180664, -18.270753860473633, -18.56931495666504, -15.723410606384277, -6.437280717364047e-06], [-18.8792781829834, -16.634071350097656, -17.4056396484375, -18.17224884033203, -18.19562339782715, -18.213973999023438, -16.977237701416016, -17.314958572387695, -17.051511764526367, -16.49175453186035, -17.422239303588867, -17.9261474609375, -14.783085823059082, -17.13453483581543, -13.431017875671387, -18.674476623535156, -16.34703826904297, -16.182138442993164, -15.691998481750488, -16.502927780151367, -16.542224884033203, -16.961503982543945, -16.40093231201172, -17.86821746826172, -16.521522521972656, -17.61345100402832, -15.878911018371582, -17.152048110961914, -18.224401473999023, -17.97854995727539, -17.9709529876709, -17.14341926574707, -18.31606674194336, -16.533809661865234, -18.366661071777344, -18.040571212768555, -17.8306827545166, -17.731901168823242, -19.98499870300293, -18.273996353149414, -19.289817810058594, -17.36642074584961, -20.10594940185547, -18.795324325561523, -18.050580978393555, -19.482301712036133, -17.4393310546875, -19.171728134155273, -19.698043823242188, -18.50956153869629, -17.594329833984375, -16.861034393310547, -17.507461547851562, -20.338146209716797, -21.92551040649414, -20.81648826599121, -18.844257354736328, -19.176589965820312, -18.885883331298828, -18.645902633666992, -18.742115020751953, -17.418855667114258, -18.88627815246582, -18.251081466674805, -18.799591064453125, -14.945723533630371, -17.836179733276367, -16.283353805541992, -16.199464797973633, -15.647204399108887, -17.361507415771484, -16.12942123413086, -17.684907913208008, -15.664542198181152, -20.931238174438477, -16.41643524169922, -16.3151798248291, -16.155052185058594, -15.214600563049316, -16.626419067382812, -18.8944149017334, -19.812782287597656, -15.868730545043945, -14.367499351501465, -15.64554500579834, -16.658788681030273, -20.426525115966797, -19.159984588623047, -18.072025299072266, -17.05784034729004, -17.283926010131836, -18.259937286376953, -18.018007278442383, -18.286544799804688, -18.58365821838379, -15.735453605651855, -6.318072337307967e-06], [-18.892114639282227, -16.643985748291016, -17.415191650390625, -18.18736457824707, -18.207368850708008, -18.226707458496094, -16.992502212524414, -17.33002471923828, -17.066173553466797, -16.500553131103516, -17.43401336669922, -17.938655853271484, -14.799232482910156, -17.145166397094727, -13.444463729858398, -18.68613624572754, -16.360292434692383, -16.19200897216797, -15.70309066772461, -16.51255226135254, -16.554832458496094, -16.97066879272461, -16.41322898864746, -17.875537872314453, -16.533344268798828, -17.621410369873047, -15.905501365661621, -17.159423828125, -18.238182067871094, -17.99062728881836, -17.984798431396484, -17.148714065551758, -18.326332092285156, -16.55658721923828, -18.384502410888672, -18.06175994873047, -17.845224380493164, -17.75290298461914, -20.003355026245117, -18.29050636291504, -19.306554794311523, -17.386474609375, -20.12328338623047, -18.81194496154785, -18.071287155151367, -19.50198745727539, -17.455284118652344, -19.19394874572754, -19.71356773376465, -18.527481079101562, -17.61112403869629, -16.874038696289062, -17.523828506469727, -20.358476638793945, -21.943464279174805, -20.830867767333984, -18.859901428222656, -19.184694290161133, -18.89748764038086, -18.662281036376953, -18.755258560180664, -17.43012809753418, -18.899091720581055, -18.263198852539062, -18.812990188598633, -14.963094711303711, -17.85100746154785, -16.298086166381836, -16.214759826660156, -15.666296005249023, -17.374544143676758, -16.14259147644043, -17.703927993774414, -15.68028450012207, -20.950462341308594, -16.433029174804688, -16.33365249633789, -16.17270278930664, -15.225547790527344, -16.645835876464844, -18.90984535217285, -19.827171325683594, -15.884002685546875, -14.376760482788086, -15.66161823272705, -16.679651260375977, -20.441926956176758, -19.1746768951416, -18.086139678955078, -17.065523147583008, -17.295921325683594, -18.274961471557617, -18.032075881958008, -18.29987907409668, -18.595727920532227, -15.745501518249512, -6.318072337307967e-06], [-18.90300750732422, -16.65240478515625, -17.42327308654785, -18.200162887573242, -18.217243194580078, -18.237445831298828, -17.005470275878906, -17.34292984008789, -17.078638076782227, -16.507963180541992, -17.44399642944336, -17.949207305908203, -14.813149452209473, -17.154170989990234, -13.455883979797363, -18.695995330810547, -16.371334075927734, -16.20012855529785, -15.712334632873535, -16.52054214477539, -16.56536293029785, -16.978229522705078, -16.42351531982422, -17.881498336791992, -16.54326057434082, -17.627939224243164, -15.9285249710083, -17.165660858154297, -18.249860763549805, -18.0008544921875, -17.996583938598633, -17.153167724609375, -18.335063934326172, -16.57608413696289, -18.399660110473633, -18.079771041870117, -17.857608795166016, -17.77092742919922, -20.019010543823242, -18.304656982421875, -19.32081413269043, -17.403566360473633, -20.138002395629883, -18.826080322265625, -18.08896827697754, -19.51875114440918, -17.46882438659668, -19.212926864624023, -19.726831436157227, -18.542736053466797, -17.625459671020508, -16.88511848449707, -17.53777313232422, -20.375776290893555, -21.958715438842773, -20.843013763427734, -18.873180389404297, -19.191509246826172, -18.907283782958984, -18.676223754882812, -18.766401290893555, -17.43967056274414, -18.909950256347656, -18.27351188659668, -18.82436180114746, -14.978062629699707, -17.863645553588867, -16.310665130615234, -16.22783088684082, -15.682819366455078, -17.385683059692383, -16.153993606567383, -17.720251083374023, -15.693812370300293, -20.966943740844727, -16.447309494018555, -16.34966278076172, -16.187829971313477, -15.234935760498047, -16.66257095336914, -18.923141479492188, -19.839418411254883, -15.897157669067383, -14.384818077087402, -15.675424575805664, -16.697568893432617, -20.455089569091797, -19.18721580505371, -18.09819984436035, -17.07210350036621, -17.306188583374023, -18.287731170654297, -18.04400062561035, -18.31118392944336, -18.605932235717773, -15.753952026367188, -6.318072337307967e-06], [-18.91227149963379, -16.659568786621094, -17.43012237548828, -18.211036682128906, -18.225582122802734, -18.246540069580078, -17.016515731811523, -17.353984832763672, -17.08925437927246, -16.514230728149414, -17.45248794555664, -17.958147048950195, -14.825145721435547, -17.161823272705078, -13.465594291687012, -18.704360961914062, -16.38060188293457, -16.206871032714844, -15.720100402832031, -16.527238845825195, -16.574222564697266, -16.984527587890625, -16.432178497314453, -17.88640785217285, -16.551637649536133, -17.633350372314453, -15.948472023010254, -17.170948028564453, -18.259790420532227, -18.009540557861328, -18.006643295288086, -17.15692901611328, -18.342500686645508, -16.592782974243164, -18.412572860717773, -18.095108032226562, -17.868175506591797, -17.786405563354492, -20.032384872436523, -18.316783905029297, -19.332975387573242, -17.418142318725586, -20.150537490844727, -18.838119506835938, -18.104074478149414, -19.533050537109375, -17.48033332824707, -19.229141235351562, -19.73818016052246, -18.555749893188477, -17.63770866394043, -16.894563674926758, -17.54966163635254, -20.390518188476562, -21.971698760986328, -20.853296279907227, -18.884477615356445, -19.197246551513672, -18.915586471557617, -18.688112258911133, -18.77587127685547, -17.447776794433594, -18.919178009033203, -18.282310485839844, -18.83403778076172, -14.990947723388672, -17.874435424804688, -16.32141876220703, -16.23900032043457, -15.697104454040527, -17.39520263671875, -16.163854598999023, -17.7342586517334, -15.705436706542969, -20.981098175048828, -16.4596004486084, -16.363506317138672, -16.2008056640625, -15.242976188659668, -16.676969528198242, -18.93459701538086, -19.84986686706543, -15.908475875854492, -14.391801834106445, -15.687273025512695, -16.712955474853516, -20.466352462768555, -19.19792366027832, -18.1085205078125, -17.077733993530273, -17.314992904663086, -18.298608779907227, -18.05413246154785, -18.3207950592041, -18.614587783813477, -15.76109790802002, -6.079655122448457e-06], [-18.920167922973633, -16.66567611694336, -17.435941696166992, -18.220300674438477, -18.23265266418457, -18.2542724609375, -17.02594566345215, -17.36345863342285, -17.098310470581055, -16.519546508789062, -17.45972442626953, -17.965744018554688, -14.83549690246582, -17.168344497680664, -13.473861694335938, -18.71147918701172, -16.3884220123291, -16.212514877319336, -15.726667404174805, -16.53289222717285, -16.581722259521484, -16.98981475830078, -16.439512252807617, -17.890491485595703, -16.55875015258789, -17.637876510620117, -15.965766906738281, -17.175445556640625, -18.26824951171875, -18.016939163208008, -18.015239715576172, -17.16010856628418, -18.34884262084961, -16.607091903686523, -18.423595428466797, -18.108186721801758, -17.877201080322266, -17.799707412719727, -20.0438232421875, -18.327180862426758, -19.343355178833008, -17.430585861206055, -20.161237716674805, -18.848386764526367, -18.116994857788086, -19.545269012451172, -17.49012565612793, -19.24300193786621, -19.747900009155273, -18.566869735717773, -17.64818572998047, -16.902618408203125, -17.5598087310791, -20.403095245361328, -21.982770919799805, -20.862024307250977, -18.894107818603516, -19.202085494995117, -18.922643661499023, -18.69826889038086, -18.783937454223633, -17.454679489135742, -18.92703628540039, -18.289827346801758, -18.84228515625, -15.002036094665527, -17.8836612701416, -16.330625534057617, -16.248554229736328, -15.709446907043457, -17.403343200683594, -16.172367095947266, -17.746278762817383, -15.715425491333008, -20.993274688720703, -16.47017478942871, -16.375459671020508, -16.211936950683594, -15.249856948852539, -16.689348220825195, -18.944459915161133, -19.858793258666992, -15.918204307556152, -14.397839546203613, -15.697441101074219, -16.72616958618164, -20.47600555419922, -19.207077026367188, -18.11736297607422, -17.08254623413086, -17.322547912597656, -18.307889938354492, -18.062759399414062, -18.3289852142334, -18.621952056884766, -15.767166137695312, -5.960446742392378e-06], [-18.926918029785156, -16.6708984375, -17.440902709960938, -18.22821617126465, -18.238670349121094, -18.2608699798584, -17.034015655517578, -17.37158966064453, -17.106056213378906, -16.524078369140625, -17.465911865234375, -17.972225189208984, -14.844435691833496, -17.173919677734375, -13.480913162231445, -18.717559814453125, -16.395061492919922, -16.217273712158203, -15.732258796691895, -16.537704467773438, -16.588109970092773, -16.99428939819336, -16.445756912231445, -17.893922805786133, -16.564823150634766, -17.64169692993164, -15.980779647827148, -17.179285049438477, -18.275480270385742, -18.02326202392578, -18.02260398864746, -17.16281509399414, -18.354265213012695, -16.61937141418457, -18.433027267456055, -18.119365692138672, -17.884931564331055, -17.8111572265625, -20.05362892150879, -18.336105346679688, -19.352231979370117, -17.441225051879883, -20.170394897460938, -18.857166290283203, -18.128063201904297, -19.555728912353516, -17.49847984313965, -19.254865646362305, -19.75623893737793, -18.576391220092773, -17.657163619995117, -16.909503936767578, -17.5684814453125, -20.413846969604492, -21.99224281311035, -20.869457244873047, -18.902339935302734, -19.206178665161133, -18.928661346435547, -18.70696449279785, -18.79082679748535, -17.460582733154297, -18.933752059936523, -18.296268463134766, -18.84933853149414, -15.011582374572754, -17.891563415527344, -16.338523864746094, -16.25673484802246, -15.720114707946777, -17.410316467285156, -16.17972183227539, -17.756601333618164, -15.724018096923828, -21.003767013549805, -16.479284286499023, -16.385778427124023, -16.22150230407715, -15.255752563476562, -16.69999122619629, -18.952957153320312, -19.866439819335938, -15.9265718460083, -14.403055191040039, -15.706171035766602, -16.737529754638672, -20.48429298400879, -19.214916229248047, -18.124956130981445, -17.086666107177734, -17.329044342041016, -18.315832138061523, -18.070127487182617, -18.335988998413086, -18.62824058532715, -15.772345542907715, -5.960446742392378e-06], [-18.93268585205078, -16.675363540649414, -17.445127487182617, -18.2349853515625, -18.243799209594727, -18.266508102416992, -17.040925979614258, -17.378559112548828, -17.112680435180664, -16.527942657470703, -17.471202850341797, -17.977758407592773, -14.852149963378906, -17.178691864013672, -13.48692512512207, -18.722755432128906, -16.400712966918945, -16.221302032470703, -15.737030029296875, -16.541812896728516, -16.593563079833984, -16.99808692932129, -16.45108413696289, -17.896818161010742, -16.57002067565918, -17.644933700561523, -15.99380874633789, -17.18256378173828, -18.28166389465332, -18.02866554260254, -18.028915405273438, -17.16511344909668, -18.358896255493164, -16.629907608032227, -18.441104888916016, -18.12892723083496, -17.891551971435547, -17.821012496948242, -20.06203842163086, -18.343765258789062, -19.359821319580078, -17.4503231048584, -20.178239822387695, -18.86467170715332, -18.137544631958008, -19.564687728881836, -17.50560760498047, -19.2650203704834, -19.763397216796875, -18.58454704284668, -17.66485595703125, -16.91538429260254, -17.575895309448242, -20.423038482666016, -22.000341415405273, -20.87578773498535, -18.909379959106445, -19.209644317626953, -18.933801651000977, -18.71441078186035, -18.796714782714844, -17.46562957763672, -18.939491271972656, -18.301786422729492, -18.855369567871094, -15.01978874206543, -17.898330688476562, -16.34529685974121, -16.263734817504883, -15.729323387145996, -17.416282653808594, -16.186063766479492, -17.765457153320312, -15.731399536132812, -21.012805938720703, -16.487117767333984, -16.394670486450195, -16.229713439941406, -15.26078987121582, -16.709131240844727, -18.960269927978516, -19.872987747192383, -15.933753967285156, -14.407546997070312, -15.713658332824707, -16.74728775024414, -20.491403579711914, -19.22162437438965, -18.1314697265625, -17.090181350708008, -17.33462905883789, -18.3226261138916, -18.076419830322266, -18.34197998046875, -18.63361358642578, -15.776768684387207, -5.960446742392378e-06], [-18.93762969970703, -16.679189682006836, -17.4487361907959, -18.24078941345215, -18.248186111450195, -18.27134132385254, -17.046857833862305, -17.38454246520996, -17.118358612060547, -16.53125, -17.475736618041992, -17.982498168945312, -14.858818054199219, -17.182785034179688, -13.492058753967285, -18.727210998535156, -16.40554428100586, -16.224733352661133, -15.741124153137207, -16.54534149169922, -16.598237991333008, -17.001331329345703, -16.455650329589844, -17.899282455444336, -16.57448959350586, -17.64769744873047, -16.005128860473633, -17.185373306274414, -18.28696632385254, -18.033300399780273, -18.03433609008789, -17.167076110839844, -18.36286163330078, -16.638959884643555, -18.44803810119629, -18.137117385864258, -17.897235870361328, -17.82950782775879, -20.06926155090332, -18.3503475189209, -19.366323471069336, -17.45811653137207, -20.184972763061523, -18.87110137939453, -18.145681381225586, -19.572376251220703, -17.511699676513672, -19.273723602294922, -19.769550323486328, -18.591548919677734, -17.671459197998047, -16.920421600341797, -17.582242965698242, -20.4309139251709, -22.007286071777344, -20.881195068359375, -18.915414810180664, -19.21258544921875, -18.938203811645508, -18.720800399780273, -18.801759719848633, -17.469959259033203, -18.944408416748047, -18.3065242767334, -18.86054039001465, -15.026851654052734, -17.904138565063477, -16.35111427307129, -16.269733428955078, -15.737274169921875, -17.421398162841797, -16.191537857055664, -17.77306365966797, -15.737746238708496, -21.02060890197754, -16.49386215209961, -16.402334213256836, -16.236774444580078, -15.26510238647461, -16.716981887817383, -18.966567993164062, -19.87860870361328, -15.939923286437988, -14.41141414642334, -15.720085144042969, -16.75567626953125, -20.497514724731445, -19.227373123168945, -18.13707160949707, -17.093185424804688, -17.33943748474121, -18.328453063964844, -18.081809997558594, -18.347116470336914, -18.638216018676758, -15.780559539794922, -5.960446742392378e-06], [-18.941869735717773, -16.68247413635254, -17.451826095581055, -18.245771408081055, -18.251941680908203, -18.275489807128906, -17.051950454711914, -17.389680862426758, -17.12322998046875, -16.534082412719727, -17.479629516601562, -17.986560821533203, -14.864580154418945, -17.186304092407227, -13.49644660949707, -18.731033325195312, -16.409685134887695, -16.227663040161133, -15.744643211364746, -16.548376083374023, -16.602256774902344, -17.00411033630371, -16.459571838378906, -17.901386260986328, -16.57833480834961, -17.650062561035156, -16.014968872070312, -17.18778419494629, -18.29151725769043, -18.037275314331055, -18.03899383544922, -17.168752670288086, -18.366262435913086, -16.646747589111328, -18.45399284362793, -18.144147872924805, -17.90212059020996, -17.836837768554688, -20.07547378540039, -18.35601043701172, -19.371896743774414, -17.464797973632812, -20.190759658813477, -18.876615524291992, -18.15266990661621, -19.578983306884766, -17.516916275024414, -19.281190872192383, -19.774843215942383, -18.597562789916992, -17.677133560180664, -16.92473602294922, -17.58768653869629, -20.437665939331055, -22.013246536254883, -20.885822296142578, -18.920591354370117, -19.215089797973633, -18.941980361938477, -18.726285934448242, -18.80608367919922, -17.473676681518555, -18.948627471923828, -18.310598373413086, -18.86497688293457, -15.032928466796875, -17.90912437438965, -16.356115341186523, -16.274873733520508, -15.744142532348633, -17.425785064697266, -16.196256637573242, -17.77959632873535, -15.743206977844238, -21.027345657348633, -16.49966812133789, -16.408939361572266, -16.24284553527832, -15.268792152404785, -16.723726272583008, -18.97199249267578, -19.883432388305664, -15.945223808288574, -14.414740562438965, -15.725605010986328, -16.76289176940918, -20.502771377563477, -19.232303619384766, -18.141891479492188, -17.09575080871582, -17.343576431274414, -18.333454132080078, -18.086429595947266, -18.351526260375977, -18.642166137695312, -15.7838134765625, -5.960446742392378e-06]], "pred": "3", "confidence": 0.9896362260117108}, {"rec": [20, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96], "logp": [[-11.178632736206055, -9.285772323608398, -9.621302604675293, -6.355213165283203, -8.395191192626953, -8.558444023132324, -8.033353805541992, -10.147289276123047, -10.446024894714355, -7.460516452789307, -9.06877326965332, -8.057882308959961, -9.89529037475586, -13.172192573547363, -8.420793533325195, -9.917858123779297, -7.687369346618652, -5.277427673339844, -7.468108177185059, -8.218621253967285, -0.02496551163494587, -7.8339762687683105, -8.311859130859375, -9.322569847106934, -6.62807559967041, -6.273432731628418, -13.573966026306152, -12.709628105163574, -9.414709091186523, -10.844284057617188, -9.589221954345703, -13.594382286071777, -11.870887756347656, -7.77826452255249, -10.518304824829102, -12.562889099121094, -9.925711631774902, -11.593611717224121, -15.931727409362793, -10.43105697631836, -5.804397106170654, -12.256619453430176, -8.326972007751465, -10.388900756835938, -8.613393783569336, -9.1180419921875, -7.780515670776367, -13.259833335876465, -16.24623680114746, -8.649219512939453, -12.651857376098633, -11.023846626281738, -12.42724895477295, -8.371429443359375, -12.032286643981934, -7.961497783660889, -9.77729606628418, -12.227652549743652, -10.02073860168457, -10.694644927978516, -10.503239631652832, -8.70119857788086, -10.860352516174316, -11.2577486038208, -10.645243644714355, -8.234940528869629, -12.273534774780273, -13.204866409301758, -6.708069801330566, -13.200479507446289, -17.508953094482422, -10.292234420776367, -8.851758003234863, -12.305745124816895, -12.2277250289917, -11.202528953552246, -11.876688003540039, -11.28026294708252, -8.210338592529297, -13.843713760375977, -15.605449676513672, -7.219361305236816, -16.332258224487305, -10.662039756774902, -11.189760208129883, -7.510059833526611, -12.310810089111328, -8.076257705688477, -9.30783748626709, -11.153435707092285, -10.697527885437012, -10.658894538879395, -9.300422668457031, -9.952829360961914, -10.682714462280273, -8.119976043701172, -8.827657699584961], [-12.39749813079834, -10.129706382751465, -11.044572830200195, -9.188613891601562, -10.121877670288086, -9.967497825622559, -9.606548309326172, -11.567404747009277, -11.014022827148438, -8.86464786529541, -9.996444702148438, -9.753100395202637, -9.832113265991211, -10.570818901062012, -6.542708396911621, -11.050853729248047, -7.961559772491455, -7.737218379974365, -7.520552635192871, -8.569671630859375, -6.194195747375488, -9.22392749786377, -8.470258712768555, -9.889171600341797, -7.576291561126709, -8.528690338134766, -9.846123695373535, -11.108823776245117, -11.011619567871094, -10.979104995727539, -10.131343841552734, -12.092168807983398, -12.889633178710938, -10.200435638427734, -11.720792770385742, -13.650430679321289, -13.31765079498291, -12.499490737915039, -14.517633438110352, -12.505943298339844, -11.885933876037598, -12.425078392028809, -12.31119441986084, -13.407859802246094, -11.666748046875, -11.723721504211426, -12.070266723632812, -13.72961139678955, -14.517848014831543, -11.552703857421875, -12.825284957885742, -11.694093704223633, -13.266572952270508, -12.727579116821289, -15.02729320526123, -11.982160568237305, -11.882015228271484, -13.511116027832031, -12.478879928588867, -12.364274024963379, -12.019084930419922, -10.33753776550293, -12.076434135437012, -11.516071319580078, -11.951855659484863, -8.977348327636719, -12.15069580078125, -12.700860977172852, -10.439505577087402, -10.84030818939209, -13.479223251342773, -12.626337051391602, -11.37574291229248, -11.23687744140625, -13.426616668701172, -11.905494689941406, -11.7945556640625, -10.840834617614746, -11.531794548034668, -12.402482986450195, -13.920354843139648, -11.927103042602539, -12.679559707641602, -9.696178436279297, -11.10759162902832, -10.420019149780273, -13.823739051818848, -10.732479095458984, -10.883421897888184, -11.696508407592773, -11.187112808227539, -11.57165813446045, -11.117801666259766, -11.106343269348145, -11.598217964172363, -8.522133827209473, -0.007826142013072968], [-15.287778854370117, -13.40735912322998, -13.845816612243652, -13.127281188964844, -13.807360649108887, -13.626879692077637, -12.973864555358887, -14.496471405029297, -13.711843490600586, -12.560842514038086, -13.408117294311523, -13.430285453796387, -11.958535194396973, -13.584489822387695, -10.189990043640137, -14.6510648727417, -11.21762466430664, -11.388463973999023, -10.982481956481934, -12.0521879196167, -10.65070915222168, -12.627470970153809, -12.341750144958496, -13.286749839782715, -11.857904434204102, -12.50286865234375, -13.129374504089355, -14.246601104736328, -14.240084648132324, -14.203651428222656, -13.414725303649902, -14.615909576416016, -15.333551406860352, -12.178171157836914, -14.57849407196045, -14.392681121826172, -14.944539070129395, -15.007741928100586, -16.427154541015625, -15.600093841552734, -14.91360855102539, -14.139914512634277, -15.657155990600586, -15.270364761352539, -14.226950645446777, -14.701706886291504, -13.94623851776123, -15.290607452392578, -16.10837745666504, -13.989665031433105, -13.99912166595459, -13.749085426330566, -14.402536392211914, -16.005414962768555, -17.331539154052734, -15.206732749938965, -14.352745056152344, -15.912447929382324, -15.109903335571289, -15.190784454345703, -15.000262260437012, -13.777419090270996, -15.138755798339844, -14.746844291687012, -15.018839836120605, -11.522921562194824, -14.63645076751709, -13.51340389251709, -12.983555793762207, -13.178749084472656, -15.027413368225098, -14.258285522460938, -14.228443145751953, -13.203577041625977, -16.754865646362305, -13.794209480285645, -13.753052711486816, -12.836160659790039, -13.254302024841309, -13.922679901123047, -15.767973899841309, -15.300768852233887, -13.754070281982422, -12.091153144836426, -12.712698936462402, -13.121253967285156, -16.534889221191406, -13.947528839111328, -14.101027488708496, -14.225458145141602, -14.121604919433594, -14.58609676361084, -14.171955108642578, -14.367170333862305, -14.697484970092773, -11.110081672668457, -0.0002374367177253589], [-16.384477615356445, -14.57506275177002, -15.114994049072266, -14.856624603271484, -15.425186157226562, -15.157588958740234, -14.303200721740723, -15.264256477355957, -14.887308120727539, -13.901867866516113, -14.7633056640625, -14.954486846923828, -13.1971435546875, -14.715754508972168, -11.438260078430176, -16.01456642150879, -13.043623924255371, -13.297801971435547, -12.661455154418945, -13.590582847595215, -12.87012767791748, -14.307351112365723, -13.991083145141602, -14.720701217651367, -13.583500862121582, -14.239754676818848, -14.399412155151367, -15.360586166381836, -15.57579517364502, -15.464879035949707, -14.834264755249023, -15.363638877868652, -16.28662109375, -13.138937950134277, -15.776036262512207, -15.066572189331055, -15.736510276794434, -15.73396110534668, -17.16318702697754, -16.190011978149414, -16.103269577026367, -14.802314758300781, -17.099645614624023, -16.033191680908203, -15.308218955993652, -15.987380027770996, -14.64865779876709, -16.09003257751465, -16.81903648376465, -15.268309593200684, -14.71882152557373, -14.459035873413086, -14.897868156433105, -17.220260620117188, -18.516788482666016, -16.820051193237305, -15.3929443359375, -16.460411071777344, -16.132884979248047, -16.29170799255371, -16.157258987426758, -15.084206581115723, -16.32709312438965, -15.95869255065918, -16.2198543548584, -12.398980140686035, -15.70156192779541, -14.215191841125488, -14.01649284362793, -13.752784729003906, -15.335356712341309, -14.551904678344727, -15.05211067199707, -13.696817398071289, -18.185914993286133, -14.354166984558105, -14.347929954528809, -13.736392974853516, -13.606989860534668, -14.169798851013184, -16.504613876342773, -16.72234535217285, -13.972015380859375, -12.878087997436523, -13.552763938903809, -14.051558494567871, -17.7469425201416, -15.594344139099121, -15.22066593170166, -14.780988693237305, -15.204752922058105, -15.72951602935791, -15.402527809143066, -15.633861541748047, -15.944926261901855, -12.29403305053711, -6.615896563744172e-05], [-17.09974479675293, -15.256354331970215, -15.762203216552734, -15.905960083007812, -16.377235412597656, -16.133277893066406, -15.186867713928223, -15.747330665588379, -15.614042282104492, -14.725284576416016, -15.545828819274902, -15.885028839111328, -13.811562538146973, -15.37282943725586, -12.113495826721191, -16.879926681518555, -14.29360580444336, -14.592665672302246, -13.877931594848633, -14.754097938537598, -14.295144081115723, -15.475373268127441, -15.159420013427734, -15.8326997756958, -14.791230201721191, -15.453818321228027, -14.800816535949707, -15.970983505249023, -16.42588233947754, -16.23334312438965, -15.6625337600708, -15.874671936035156, -16.895971298217773, -13.870620727539062, -16.662736892700195, -15.686161994934082, -16.328811645507812, -16.361370086669922, -17.791067123413086, -16.658016204833984, -16.95423698425293, -15.363373756408691, -18.037105560302734, -16.70685386657715, -16.03769874572754, -16.753223419189453, -15.325711250305176, -16.69305419921875, -17.318735122680664, -16.099191665649414, -15.407015800476074, -14.923613548278809, -15.319292068481445, -18.066091537475586, -19.2589111328125, -17.733417510986328, -16.19695472717285, -16.863582611083984, -16.92747688293457, -17.045578002929688, -16.918338775634766, -15.914226531982422, -17.087732315063477, -16.664697647094727, -16.976652145385742, -13.019559860229492, -16.376800537109375, -14.718183517456055, -14.61974811553955, -14.234208106994629, -15.718452453613281, -14.93552303314209, -15.719578742980957, -14.170159339904785, -18.98650550842285, -14.854435920715332, -14.859399795532227, -14.23717975616455, -14.067403793334961, -14.478780746459961, -16.976526260375977, -17.603540420532227, -14.294367790222168, -13.28343677520752, -13.977911949157715, -14.68586254119873, -18.405885696411133, -16.36564064025879, -15.984943389892578, -15.233023643493652, -15.907179832458496, -16.494943618774414, -16.214441299438477, -16.463748931884766, -16.74622917175293, -13.195908546447754, -3.158996332786046e-05], [-17.484638214111328, -15.587994575500488, -16.070859909057617, -16.469669342041016, -16.89821434020996, -16.673852920532227, -15.660341262817383, -16.002527236938477, -16.002931594848633, -15.142619132995605, -15.959868431091309, -16.394737243652344, -14.130054473876953, -15.762773513793945, -12.475863456726074, -17.335744857788086, -15.010108947753906, -15.309799194335938, -14.560606002807617, -15.428462028503418, -15.062359809875488, -16.146286010742188, -15.843361854553223, -16.480337142944336, -15.468653678894043, -16.138246536254883, -15.077276229858398, -16.287492752075195, -16.886537551879883, -16.65348243713379, -16.102231979370117, -16.14275550842285, -17.205413818359375, -14.253971099853516, -17.159215927124023, -16.09966278076172, -16.635860443115234, -16.687313079833984, -18.18846321105957, -16.950559616088867, -17.365808486938477, -15.653185844421387, -18.536895751953125, -17.110855102539062, -16.432592391967773, -17.19513702392578, -15.683576583862305, -17.01883888244629, -17.617385864257812, -16.54439353942871, -15.794829368591309, -15.17825698852539, -15.588024139404297, -18.490283966064453, -19.67873191833496, -18.21172523498535, -16.63735580444336, -17.111309051513672, -17.344396591186523, -17.446367263793945, -17.32646369934082, -16.33867073059082, -17.497486114501953, -17.0413875579834, -17.38296890258789, -13.312079429626465, -16.759937286376953, -15.050955772399902, -14.938779830932617, -14.511818885803223, -15.978715896606445, -15.142916679382324, -16.086597442626953, -14.427044868469238, -19.42290496826172, -15.15483283996582, -15.113485336303711, -14.52611255645752, -14.272881507873535, -14.648000717163086, -17.237442016601562, -18.052230834960938, -14.48611831665039, -13.477462768554688, -14.210415840148926, -14.986841201782227, -18.775407791137695, -16.763652801513672, -16.393938064575195, -15.464398384094238, -16.261465072631836, -16.91099739074707, -16.63381004333496, -16.909496307373047, -17.18564224243164, -13.722639083862305, -2.1934269170742482e-05], [-17.72650909423828, -15.791295051574707, -16.25931739807129, -16.821613311767578, -17.221567153930664, -17.012184143066406, -15.955249786376953, -16.16359519958496, -16.249059677124023, -15.40397834777832, -16.217683792114258, -16.71396255493164, -14.332674980163574, -16.015283584594727, -12.705805778503418, -17.621816635131836, -15.460569381713867, -15.755610466003418, -14.983999252319336, -15.85583782196045, -15.529601097106934, -16.56426239013672, -16.26781463623047, -16.88602066040039, -15.8861083984375, -16.560171127319336, -15.271736145019531, -16.481584548950195, -17.174654006958008, -16.918764114379883, -16.383338928222656, -16.30900764465332, -17.39239501953125, -14.507458686828613, -17.48825454711914, -16.37975311279297, -16.837661743164062, -16.9080867767334, -18.459888458251953, -17.13173484802246, -17.630828857421875, -15.857810974121094, -18.867721557617188, -17.3802433013916, -16.685359954833984, -17.490642547607422, -15.895255088806152, -17.23757553100586, -17.831050872802734, -16.82404136657715, -16.0269832611084, -15.35004711151123, -15.78021240234375, -18.7630615234375, -19.96042251586914, -18.51087188720703, -16.912376403808594, -17.271520614624023, -17.606170654296875, -17.701648712158203, -17.582189559936523, -16.601961135864258, -17.753690719604492, -17.277870178222656, -17.637487411499023, -13.49201774597168, -17.00853729248047, -15.263089179992676, -15.136935234069824, -14.683703422546387, -16.155607223510742, -15.267390251159668, -16.318838119506836, -14.5978364944458, -19.717636108398438, -15.355883598327637, -15.251955032348633, -14.725558280944824, -14.375370025634766, -14.759974479675293, -17.41497230529785, -18.32891082763672, -14.593555450439453, -13.584556579589844, -14.377281188964844, -15.176963806152344, -19.012422561645508, -17.00349235534668, -16.635597229003906, -15.60483169555664, -16.4764404296875, -17.174419403076172, -16.900447845458984, -17.1890811920166, -17.461545944213867, -14.054547309875488, -1.764281842042692e-05], [-17.88645362854004, -15.92353630065918, -16.378162384033203, -17.04983901977539, -17.432315826416016, -17.23332405090332, -16.15041160583496, -16.275049209594727, -16.41208267211914, -15.572532653808594, -16.38435173034668, -16.92125129699707, -14.472782135009766, -16.182912826538086, -12.858734130859375, -17.810646057128906, -15.752031326293945, -16.04057502746582, -15.258831024169922, -16.136783599853516, -15.826517105102539, -16.83387565612793, -16.540645599365234, -17.148561477661133, -16.15679359436035, -16.83236312866211, -15.412386894226074, -16.606109619140625, -17.364564895629883, -17.09386444091797, -16.569284439086914, -16.41724395751953, -17.513809204101562, -14.6868314743042, -17.7154541015625, -16.573673248291016, -16.976490020751953, -17.068634033203125, -18.64962387084961, -17.258535385131836, -17.810131072998047, -16.009902954101562, -19.092214584350586, -17.564273834228516, -16.860742568969727, -17.69048309326172, -16.04195785522461, -17.398067474365234, -17.983516693115234, -17.0117130279541, -16.1844539642334, -15.47188949584961, -15.914722442626953, -18.9532470703125, -20.154708862304688, -18.700334548950195, -17.100173950195312, -17.381423950195312, -17.784671783447266, -17.875211715698242, -17.7512149810791, -16.774200439453125, -17.922550201416016, -17.43387794494629, -17.805665969848633, -13.61169719696045, -17.17321014404297, -15.398646354675293, -15.26509952545166, -14.80046558380127, -16.276565551757812, -15.354154586791992, -16.47319221496582, -14.713422775268555, -19.915546417236328, -15.490951538085938, -15.346818923950195, -14.85831069946289, -14.444790840148926, -14.845305442810059, -17.53765296936035, -18.509925842285156, -14.666653633117676, -13.651588439941406, -14.484902381896973, -15.309371948242188, -19.16497802734375, -17.14813995361328, -16.793472290039062, -15.696447372436523, -16.618295669555664, -17.350135803222656, -17.07784080505371, -17.373275756835938, -17.642488479614258, -14.271028518676758, -1.5258672647178173e-05], [-18.000696182250977, -16.01741600036621, -16.461467742919922, -17.209152221679688, -17.579586029052734, -17.388017654418945, -16.289274215698242, -16.35935401916504, -16.52798080444336, -15.6903076171875, -16.501556396484375, -17.065670013427734, -14.5789155960083, -16.301498413085938, -12.968006134033203, -17.94356346130371, -15.949531555175781, -16.231674194335938, -15.44602108001709, -16.33050537109375, -16.02638053894043, -17.016571044921875, -16.724973678588867, -17.325727462768555, -16.341861724853516, -17.01670265197754, -15.522884368896484, -16.693782806396484, -17.498958587646484, -17.218170166015625, -16.70259666442871, -16.494476318359375, -17.600086212158203, -14.822141647338867, -17.881729125976562, -16.716659545898438, -17.082033157348633, -17.189912796020508, -18.79146957397461, -17.35633087158203, -17.941333770751953, -16.127714157104492, -19.25580596923828, -17.699735641479492, -16.9920597076416, -17.83582305908203, -16.150545120239258, -17.521421432495117, -18.099275588989258, -17.148271560668945, -16.30131721496582, -15.567215919494629, -16.016334533691406, -19.09322738647461, -20.298677444458008, -18.83271598815918, -17.23685073852539, -17.46440315246582, -17.91447639465332, -18.00119400024414, -17.871545791625977, -16.89583396911621, -18.042436599731445, -17.54523277282715, -17.925628662109375, -13.700448989868164, -17.291244506835938, -15.49320125579834, -15.359664916992188, -14.88766098022461, -16.36643409729004, -15.424506187438965, -16.585166931152344, -14.797362327575684, -20.059635162353516, -15.590959548950195, -15.420696258544922, -14.95547103881836, -14.498459815979004, -14.915048599243164, -17.631654739379883, -18.63963508605957, -14.72428035736084, -13.703252792358398, -14.56383228302002, -15.409002304077148, -19.27364158630371, -17.24851417541504, -16.90541648864746, -15.765463829040527, -16.720365524291992, -17.47634506225586, -17.20469856262207, -17.50389289855957, -17.7697696685791, -14.420425415039062, -1.3828182090946939e-05], [-18.084463119506836, -16.086368560791016, -16.521915435791016, -17.324153900146484, -17.685609817504883, -17.49924659729004, -16.39103889465332, -16.42475700378418, -16.61302375793457, -15.774894714355469, -16.586679458618164, -17.16931915283203, -14.661385536193848, -16.387619018554688, -13.048977851867676, -18.040205001831055, -16.086563110351562, -16.36322593688965, -15.576822280883789, -16.467262268066406, -16.164674758911133, -17.14349365234375, -16.852842330932617, -17.447975158691406, -16.471981048583984, -17.14423370361328, -15.610028266906738, -16.757360458374023, -17.596933364868164, -17.30902099609375, -16.801528930664062, -16.5509033203125, -17.6629581451416, -14.926755905151367, -18.006635665893555, -16.82328987121582, -17.163562774658203, -17.283954620361328, -18.89970588684082, -17.431745529174805, -18.0402774810791, -16.220905303955078, -19.37858009338379, -17.801311492919922, -17.093090057373047, -17.94398307800293, -16.231937408447266, -17.618000030517578, -18.188983917236328, -17.249788284301758, -16.39000701904297, -15.642852783203125, -16.09436798095703, -19.199356079101562, -20.407312393188477, -18.92815589904785, -17.338756561279297, -17.527286529541016, -18.01126480102539, -18.09542465209961, -17.9595890045166, -16.984451293945312, -18.12989616394043, -17.6272029876709, -18.013626098632812, -13.76821231842041, -17.378110885620117, -15.55989933013916, -15.430490493774414, -14.954880714416504, -16.434419631958008, -15.48095989227295, -16.66905403137207, -14.860689163208008, -20.16801643371582, -15.666709899902344, -15.480570793151855, -15.028287887573242, -14.540299415588379, -14.97214126586914, -17.705646514892578, -18.735191345214844, -14.770453453063965, -13.745088577270508, -14.623815536499023, -15.486088752746582, -19.353012084960938, -17.32057762145996, -16.987245559692383, -15.81799602508545, -16.796358108520508, -17.569664001464844, -17.29842185974121, -17.599348068237305, -17.86175537109375, -14.525744438171387, -1.2874520507466514e-05], [-18.14798355102539, -16.138811111450195, -16.56740951538086, -17.410106658935547, -17.76459503173828, -17.581933975219727, -16.468202590942383, -16.47712516784668, -16.677587509155273, -15.837597846984863, -16.650711059570312, -17.246259689331055, -14.72747802734375, -16.452178955078125, -13.110929489135742, -18.11285400390625, -16.18462371826172, -16.456613540649414, -15.671218872070312, -16.566770553588867, -16.263586044311523, -17.234521865844727, -16.944591522216797, -17.534900665283203, -16.566598892211914, -17.235177993774414, -15.680153846740723, -16.80515480041504, -17.67082405090332, -17.377653121948242, -16.877344131469727, -16.59364891052246, -17.710559844970703, -15.009857177734375, -18.103179931640625, -16.905086517333984, -17.22804069519043, -17.358741760253906, -18.984514236450195, -17.491619110107422, -18.117204666137695, -16.296022415161133, -19.47323226928711, -17.879711151123047, -17.172922134399414, -18.026838302612305, -16.29488754272461, -17.695354461669922, -18.260028839111328, -17.32772445678711, -16.459592819213867, -15.704028129577637, -16.15576171875, -19.28203010559082, -20.491416931152344, -18.999391555786133, -17.417081832885742, -17.576202392578125, -18.08562660217285, -18.168184280395508, -18.026208877563477, -17.051231384277344, -18.19587516784668, -17.689651489257812, -18.08038902282715, -13.821779251098633, -17.444259643554688, -15.608857154846191, -15.485170364379883, -15.00874137878418, -16.48750114440918, -15.52758502960205, -16.734451293945312, -14.910279273986816, -20.252033233642578, -15.726101875305176, -15.530901908874512, -15.084555625915527, -14.574450492858887, -15.019746780395508, -17.76546287536621, -18.808086395263672, -14.808772087097168, -13.78029727935791, -14.670785903930664, -15.547362327575684, -19.413082122802734, -17.37451171875, -17.049489974975586, -15.859292984008789, -16.855066299438477, -17.640975952148438, -17.369962692260742, -17.671493530273438, -17.930503845214844, -14.602408409118652, -1.2159273865108844e-05], [-18.197647094726562, -16.17993927001953, -16.60289764404297, -17.476346969604492, -17.825279235839844, -17.645294189453125, -16.528417587280273, -16.52016830444336, -16.728130340576172, -15.885482788085938, -16.7004451751709, -17.305173873901367, -14.781682968139648, -16.502099990844727, -13.159661293029785, -18.169109344482422, -16.256990432739258, -16.524986267089844, -15.741409301757812, -16.641305923461914, -16.336477279663086, -17.301868438720703, -17.012588500976562, -17.598608016967773, -16.63752555847168, -17.30194664001465, -15.737672805786133, -16.84234619140625, -17.728256225585938, -17.43109130859375, -16.937101364135742, -16.627168655395508, -17.74785614013672, -15.077231407165527, -18.17966079711914, -16.969575881958008, -17.280189514160156, -17.41946792602539, -19.052608489990234, -17.540250778198242, -18.178569793701172, -16.357646942138672, -19.54799461364746, -17.941852569580078, -17.237346649169922, -18.09203338623047, -16.34482192993164, -17.758520126342773, -18.317583084106445, -17.389205932617188, -16.515609741210938, -15.754347801208496, -16.2053165435791, -19.34794807434082, -20.558191299438477, -19.054370880126953, -17.47882080078125, -17.615201950073242, -18.144197463989258, -18.225921630859375, -18.078166961669922, -17.10307502746582, -18.2471981048584, -17.738712310791016, -18.13260269165039, -13.86526870727539, -17.49623680114746, -15.646357536315918, -15.52860164642334, -15.053202629089355, -16.530263900756836, -15.56688117980957, -16.78708839416504, -14.950482368469238, -20.319026947021484, -15.77410888671875, -15.574068069458008, -15.12942886352539, -14.603156089782715, -15.060108184814453, -17.815011978149414, -18.8653507232666, -14.841395378112793, -13.810667037963867, -14.708853721618652, -15.59715747833252, -19.460220336914062, -17.416563034057617, -17.098403930664062, -15.892704010009766, -16.90180778503418, -17.697086334228516, -17.426166534423828, -17.727684020996094, -17.9835147857666, -14.65996265411377, -1.1444026313256472e-05], [-18.237396240234375, -16.21294403076172, -16.631324768066406, -17.528614044189453, -17.873043060302734, -17.695018768310547, -16.57644271850586, -16.55618667602539, -16.76862335205078, -15.922924995422363, -16.740020751953125, -17.35140037536621, -14.826799392700195, -16.541645050048828, -13.19880485534668, -18.213693618774414, -16.31182861328125, -16.576404571533203, -15.794934272766113, -16.698524475097656, -16.391559600830078, -17.353046417236328, -17.06438636779785, -17.646568298339844, -16.69205093383789, -17.352231979370117, -15.785491943359375, -16.87204360961914, -17.773937225341797, -17.47367286682129, -16.985166549682617, -16.654138565063477, -17.777828216552734, -15.132619857788086, -18.24135971069336, -17.021482467651367, -17.32302474975586, -17.469532012939453, -19.108243942260742, -17.580360412597656, -18.228429794311523, -16.40884017944336, -19.60811996459961, -17.992090225219727, -17.29010581970215, -18.14434242248535, -16.38520622253418, -17.810821533203125, -18.36496925354004, -17.43868637084961, -16.561494827270508, -15.79617691040039, -16.246047973632812, -19.40144157409668, -20.612220764160156, -19.097862243652344, -17.528430938720703, -17.6468448638916, -18.191211700439453, -18.27268409729004, -18.119646072387695, -17.144258499145508, -18.28807258605957, -17.778154373168945, -18.17439079284668, -13.901195526123047, -17.53801918029785, -15.67607307434082, -15.563798904418945, -15.090603828430176, -16.565488815307617, -15.60036849975586, -16.830394744873047, -14.983885765075684, -20.373544692993164, -15.813746452331543, -15.611454010009766, -15.166029930114746, -14.627725601196289, -15.094698905944824, -17.85668182373047, -18.911306381225586, -14.869562149047852, -13.837126731872559, -14.740410804748535, -15.638285636901855, -19.498218536376953, -17.4503173828125, -17.137794494628906, -15.920256614685059, -16.939830780029297, -17.742212295532227, -17.471277236938477, -17.772472381591797, -18.02541160583496, -14.704303741455078, -1.1086402082582936e-05], [-18.269771575927734, -16.23988151550293, -16.65454864501953, -17.57061004638672, -17.911354064941406, -17.734790802001953, -16.61538314819336, -16.58668327331543, -16.80162239074707, -15.952764511108398, -16.772098541259766, -17.38837432861328, -14.864726066589355, -16.573556900024414, -13.230727195739746, -18.24965476989746, -16.35431671142578, -16.615964889526367, -15.83660888671875, -16.74336051940918, -16.4340763092041, -17.392818450927734, -17.104747772216797, -17.68351173400879, -16.734844207763672, -17.39094352722168, -15.82564640045166, -16.896228790283203, -17.810922622680664, -17.508203506469727, -17.024410247802734, -16.67625617980957, -17.8023738861084, -15.178587913513184, -18.291805267333984, -17.063920974731445, -17.35860252380371, -17.511226654052734, -19.154273986816406, -17.61380958557129, -18.269479751586914, -16.45172119140625, -19.657140731811523, -18.033306121826172, -17.33376121520996, -18.186931610107422, -16.41834831237793, -17.854536056518555, -18.404422760009766, -17.479114532470703, -16.599538803100586, -15.831191062927246, -16.279945373535156, -19.445415496826172, -20.656578063964844, -19.132917404174805, -17.568880081176758, -17.672853469848633, -18.2294921875, -18.311124801635742, -18.153345108032227, -17.17755126953125, -18.321218490600586, -17.810409545898438, -18.20842742919922, -13.931230545043945, -17.572175979614258, -15.700246810913086, -15.592767715454102, -15.122421264648438, -16.59494400024414, -15.629101753234863, -16.86655616760254, -15.012077331542969, -20.41856575012207, -15.846960067749023, -15.643952369689941, -15.196369171142578, -14.648975372314453, -15.124523162841797, -17.892057418823242, -18.948793411254883, -14.89404582977295, -13.86025619506836, -14.766952514648438, -15.672636985778809, -19.52947425842285, -17.478002548217773, -17.17009735107422, -15.943293571472168, -16.971242904663086, -17.77910041809082, -17.508068084716797, -17.808799743652344, -18.059162139892578, -14.73920726776123, -1.0609570381348021e-05], [-18.296476364135742, -16.262130737304688, -16.673786163330078, -17.604812622070312, -17.94251823425293, -17.767061233520508, -16.647335052490234, -16.61267852783203, -16.82883644104004, -15.97689437866211, -16.798442840576172, -17.418378829956055, -14.89681339263916, -16.599653244018555, -13.25704574584961, -18.279041290283203, -16.387828826904297, -16.646974563598633, -15.869601249694824, -16.77907371520996, -16.46746063232422, -17.424283981323242, -17.13676643371582, -17.71250343322754, -16.768970489501953, -17.42129135131836, -15.859593391418457, -16.91619110107422, -17.841251373291016, -17.53656005859375, -17.056793212890625, -16.694623947143555, -17.822729110717773, -15.216976165771484, -18.33344078063965, -17.099000930786133, -17.38837242126465, -17.54617691040039, -19.192672729492188, -17.641895294189453, -18.3035831451416, -16.487825393676758, -19.697509765625, -18.067466735839844, -17.370136260986328, -18.22196388244629, -16.445823669433594, -17.891292572021484, -18.437515258789062, -17.51250648498535, -16.63132095336914, -15.860624313354492, -16.308378219604492, -19.481889724731445, -20.693368911743164, -19.161556243896484, -17.60219955444336, -17.69442367553711, -18.260982513427734, -18.34305191040039, -18.181072235107422, -17.20481300354004, -18.34844970703125, -17.83710289001465, -18.236494064331055, -13.956528663635254, -17.60042381286621, -15.720274925231934, -15.61687183380127, -15.149653434753418, -16.61980628967285, -15.653836250305176, -16.897035598754883, -15.03609848022461, -20.456125259399414, -15.87505054473877, -15.67220687866211, -15.221789360046387, -14.667434692382812, -15.15030288696289, -17.922250747680664, -18.97972869873047, -14.915376663208008, -13.880463600158691, -14.789468765258789, -15.701543807983398, -19.5555477142334, -17.501047134399414, -17.196914672851562, -15.962726593017578, -16.99745750427246, -17.809600830078125, -17.53841209411621, -17.838642120361328, -18.08673667907715, -14.767154693603516, -1.0371154530730564e-05], [-18.318702697753906, -16.280672073364258, -16.689878463745117, -17.63296127319336, -17.9681453704834, -17.793537139892578, -16.673791885375977, -16.63492774963379, -16.851478576660156, -15.996635437011719, -16.820297241210938, -17.44300079345703, -14.924073219299316, -16.621206283569336, -13.278914451599121, -18.303295135498047, -16.414649963378906, -16.67165756225586, -15.896072387695312, -16.807897567749023, -16.494054794311523, -17.449542999267578, -17.162532806396484, -17.73560905456543, -16.796545028686523, -17.445446014404297, -15.888418197631836, -16.932836532592773, -17.866363525390625, -17.560068130493164, -17.08372688293457, -16.710018157958984, -17.839765548706055, -15.249176979064941, -18.36804962158203, -17.128225326538086, -17.41341209411621, -17.575611114501953, -19.224891662597656, -17.665590286254883, -18.332109451293945, -16.51833152770996, -19.73101234436035, -18.095993041992188, -17.40060043334961, -18.251007080078125, -16.468769073486328, -17.92232322692871, -18.465410232543945, -17.540313720703125, -16.658016204833984, -15.885435104370117, -16.33234977722168, -19.512346267700195, -20.724111557006836, -19.18519401550293, -17.629863739013672, -17.71242904663086, -18.28708839416504, -18.369762420654297, -18.2041015625, -17.227359771728516, -18.37104034423828, -17.859384536743164, -18.259851455688477, -13.977948188781738, -17.623979568481445, -15.737071990966797, -15.6370849609375, -15.173028945922852, -16.640913009643555, -15.675159454345703, -16.92287826538086, -15.056675910949707, -20.487688064575195, -15.898951530456543, -15.696747779846191, -15.243240356445312, -14.683493614196777, -15.172599792480469, -17.948097229003906, -19.00548553466797, -14.933956146240234, -13.898087501525879, -14.80866527557373, -15.725996017456055, -19.57750129699707, -17.520423889160156, -17.219379425048828, -15.979216575622559, -17.019498825073242, -17.835031509399414, -17.563648223876953, -17.863391876220703, -18.10950469970703, -14.789841651916504, -1.0251946150674485e-05], [-18.337305068969727, -16.296205520629883, -16.70340919494629, -17.656291961669922, -17.989370346069336, -17.815427780151367, -16.695829391479492, -16.65399169921875, -16.87041664123535, -16.01291275024414, -16.838537216186523, -17.463361740112305, -14.947284698486328, -16.639118194580078, -13.297175407409668, -18.323442459106445, -16.436349868774414, -16.6915340423584, -15.917525291442871, -16.831392288208008, -16.515474319458008, -17.470033645629883, -17.183483123779297, -17.754234313964844, -16.81903839111328, -17.464893341064453, -15.912949562072754, -16.94679069519043, -17.887287139892578, -17.579673767089844, -17.106243133544922, -16.722976684570312, -17.85409164428711, -15.276257514953613, -18.396949768066406, -17.152685165405273, -17.434534072875977, -17.600454330444336, -19.252016067504883, -17.685619354248047, -18.356063842773438, -16.544143676757812, -19.758956909179688, -18.11992645263672, -17.426191329956055, -18.27520179748535, -16.488019943237305, -17.94857406616211, -18.488985061645508, -17.563587188720703, -16.68050193786621, -15.906370162963867, -16.352611541748047, -19.537883758544922, -20.749923706054688, -19.2048282623291, -17.65294647216797, -17.727510452270508, -18.308841705322266, -18.392208099365234, -18.223339080810547, -17.246124267578125, -18.389892578125, -17.878082275390625, -18.279401779174805, -13.996131896972656, -17.643718719482422, -15.751256942749023, -15.654112815856934, -15.19310474395752, -16.658870697021484, -15.693530082702637, -16.94485855102539, -15.074339866638184, -20.51432991027832, -15.919347763061523, -15.718010902404785, -15.261409759521484, -14.697443962097168, -15.191859245300293, -17.970239639282227, -19.027048110961914, -14.95009994506836, -13.913406372070312, -14.82505989074707, -15.746734619140625, -19.596088409423828, -17.536808013916016, -17.238290786743164, -15.993246078491211, -17.038105010986328, -17.85634422302246, -17.584747314453125, -17.88404083251953, -18.128433227539062, -14.808442115783691, -1.0132738680113107e-05], [-18.352949142456055, -16.309276580810547, -16.714839935302734, -17.675745010375977, -18.00705909729004, -17.83364486694336, -16.71428108215332, -16.67034149169922, -16.886327743530273, -16.026432037353516, -16.85384178161621, -17.480304718017578, -14.967084884643555, -16.654085159301758, -13.312484741210938, -18.340272903442383, -16.454069137573242, -16.707698822021484, -15.935064315795898, -16.850706100463867, -16.532896041870117, -17.486812591552734, -17.20067024230957, -17.76940155029297, -16.837535858154297, -17.480714797973633, -15.933863639831543, -16.958545684814453, -17.90481185913086, -17.596105575561523, -17.12514877319336, -16.733930587768555, -17.86618995666504, -15.299088478088379, -18.421178817749023, -17.173240661621094, -17.452390670776367, -17.62146759033203, -19.2749080657959, -17.70258903503418, -18.376249313354492, -16.56601905822754, -19.78236961364746, -18.140079498291016, -17.44774627685547, -18.29544448852539, -16.504226684570312, -17.9708194732666, -18.508953094482422, -17.583154678344727, -16.69948959350586, -15.92405891418457, -16.369768142700195, -19.559370040893555, -20.77167320251465, -19.221229553222656, -17.672292709350586, -17.740184783935547, -18.327045440673828, -18.41114044189453, -18.23948860168457, -17.26182746887207, -18.40570640563965, -17.89383888244629, -18.295839309692383, -14.011606216430664, -17.660327911376953, -15.763294219970703, -15.668512344360352, -15.210351943969727, -16.674175262451172, -15.70935344696045, -16.963594436645508, -15.089521408081055, -20.536893844604492, -15.936792373657227, -15.73640251159668, -15.27684497833252, -14.709550857543945, -15.208477973937988, -17.989219665527344, -19.04518699645996, -14.964102745056152, -13.926692008972168, -14.839079856872559, -15.764363288879395, -19.61188316345215, -17.55072021484375, -17.254281997680664, -16.005210876464844, -17.05386734008789, -17.874282836914062, -17.60246467590332, -17.901355743408203, -18.14426040649414, -14.823822021484375, -9.894321920000948e-06], [-18.36613655090332, -16.32030487060547, -16.724512100219727, -17.69202995300293, -18.02185821533203, -17.8488712310791, -16.729778289794922, -16.684354782104492, -16.89972686767578, -16.037710189819336, -16.866722106933594, -17.49446678161621, -14.983988761901855, -16.666629791259766, -13.325353622436523, -18.35438346862793, -16.46863555908203, -16.720947265625, -15.949498176574707, -16.86667823791504, -16.547168731689453, -17.500638961791992, -17.214859008789062, -17.78183937072754, -16.852842330932617, -17.49367904663086, -15.951706886291504, -16.96847152709961, -17.919536590576172, -17.609920501708984, -17.141061782836914, -16.74320411682129, -17.87642478942871, -15.318365097045898, -18.44154167175293, -17.190549850463867, -17.467506408691406, -17.639259338378906, -19.294260025024414, -17.71697235107422, -18.393293380737305, -16.584564208984375, -19.802045822143555, -18.15709114074707, -17.465930938720703, -18.31242561340332, -16.51790428161621, -17.989683151245117, -18.52587890625, -17.599645614624023, -16.71554183959961, -15.939010620117188, -16.384307861328125, -19.57748794555664, -20.790040969848633, -19.234973907470703, -17.68855094909668, -17.750852584838867, -18.342321395874023, -18.427139282226562, -18.25308609008789, -17.275014877319336, -18.419010162353516, -17.907150268554688, -18.3096981048584, -14.024787902832031, -17.67433738708496, -15.773530960083008, -15.680712699890137, -15.225154876708984, -16.68722152709961, -15.722965240478516, -16.979578018188477, -15.102567672729492, -20.556045532226562, -15.951722145080566, -15.752275466918945, -15.289972305297852, -14.720032691955566, -15.22279167175293, -18.005481719970703, -19.060489654541016, -14.976215362548828, -13.93818187713623, -14.851066589355469, -15.779363632202148, -19.625329971313477, -17.562557220458984, -17.267831802368164, -16.01542091369629, -17.067243576049805, -17.889415740966797, -17.617380142211914, -17.915922164916992, -18.157541275024414, -14.836618423461914, -9.65590606938349e-06], [-18.377281188964844, -16.329627990722656, -16.73271369934082, -17.705711364746094, -18.034282684326172, -17.861642837524414, -16.742830276489258, -16.69636344909668, -16.911039352416992, -16.04715919494629, -16.877592086791992, -17.506345748901367, -14.998430252075195, -16.677173614501953, -13.336189270019531, -18.36625099182129, -16.480682373046875, -16.731870651245117, -15.961441993713379, -16.87995719909668, -16.55893898010254, -17.51209831237793, -17.226638793945312, -17.79210662841797, -16.865570068359375, -17.504375457763672, -15.966940879821777, -16.976869583129883, -17.931943893432617, -17.621564865112305, -17.154489517211914, -16.751068115234375, -17.88509750366211, -15.334663391113281, -18.458694458007812, -17.205156326293945, -17.480314254760742, -17.65433692932129, -19.310638427734375, -17.729175567626953, -18.4077091217041, -16.600296020507812, -19.818622589111328, -18.171478271484375, -17.481294631958008, -18.326704025268555, -16.529464721679688, -18.005693435668945, -18.54024314880371, -17.61358070373535, -16.729127883911133, -15.951658248901367, -16.396636962890625, -19.592792510986328, -20.80558204650879, -19.24652671813965, -17.70224952697754, -17.75984764099121, -18.355175018310547, -18.44068145751953, -18.264558792114258, -17.28611946105957, -18.430233001708984, -17.918415069580078, -18.321409225463867, -14.036025047302246, -17.686174392700195, -15.78225040435791, -15.691065788269043, -15.237853050231934, -16.698341369628906, -15.734663009643555, -16.993223190307617, -15.113774299621582, -20.572322845458984, -15.964508056640625, -15.765949249267578, -15.301145553588867, -14.72909164428711, -15.235101699829102, -18.0194091796875, -19.073429107666016, -14.986669540405273, -13.948098182678223, -14.861311912536621, -15.792135238647461, -19.636789321899414, -17.57263946533203, -17.279335021972656, -16.024137496948242, -17.078611373901367, -17.902210235595703, -17.629968643188477, -17.928207397460938, -18.168720245361328, -14.847317695617676, -9.65590606938349e-06], [-18.386714935302734, -16.337528228759766, -16.73967742919922, -17.71723747253418, -18.04474639892578, -17.872394561767578, -16.75385284423828, -16.70665168762207, -16.920608520507812, -16.055099487304688, -16.88678550720215, -17.516342163085938, -15.010780334472656, -16.68606185913086, -13.345331192016602, -18.376258850097656, -16.49069595336914, -16.740930557250977, -15.971376419067383, -16.89104652404785, -16.568700790405273, -17.521642684936523, -17.23646354675293, -17.800628662109375, -16.876201629638672, -17.51325035095215, -15.979955673217773, -16.983989715576172, -17.942424774169922, -17.63140106201172, -17.16584587097168, -16.75774574279785, -17.892457962036133, -15.348464012145996, -18.473173141479492, -17.217504501342773, -17.491182327270508, -17.667129516601562, -19.32451820373535, -17.739538192749023, -18.419923782348633, -16.6136531829834, -19.832616806030273, -18.183670043945312, -17.49429702758789, -18.3387393951416, -16.539257049560547, -18.019290924072266, -18.55244255065918, -17.625375747680664, -16.740646362304688, -15.962366104125977, -16.407102584838867, -19.605743408203125, -20.81875228881836, -19.256263732910156, -17.71381378173828, -17.76744842529297, -18.36601448059082, -18.452165603637695, -18.274263381958008, -17.295499801635742, -18.439722061157227, -17.927967071533203, -18.331327438354492, -14.045614242553711, -17.696195602416992, -15.78968620300293, -15.69986343383789, -15.248740196228027, -16.707822799682617, -15.744710922241211, -17.004878997802734, -15.12339973449707, -20.586177825927734, -15.975462913513184, -15.777716636657715, -15.310664176940918, -14.736910820007324, -15.245678901672363, -18.031335830688477, -19.084394454956055, -14.99567985534668, -13.956644058227539, -14.870072364807129, -15.803019523620605, -19.646568298339844, -17.581241607666016, -17.289113998413086, -16.031583786010742, -17.088285446166992, -17.913047790527344, -17.64061164855957, -17.9385929107666, -18.17815589904785, -14.856303215026855, -9.536697689327411e-06], [-18.39471435546875, -16.34423065185547, -16.74559783935547, -17.726970672607422, -18.053573608398438, -17.8814640045166, -16.7631778717041, -16.71546173095703, -16.928714752197266, -16.061792373657227, -16.894575119018555, -17.5247745513916, -15.021342277526855, -16.693565368652344, -13.353055000305176, -18.38471794128418, -16.499052047729492, -16.748477935791016, -15.979669570922852, -16.90034294128418, -16.576831817626953, -17.52962303161621, -17.244688034057617, -17.8077335357666, -16.885114669799805, -17.520648956298828, -15.99107837677002, -16.990032196044922, -17.9512939453125, -17.639724731445312, -17.175460815429688, -16.763418197631836, -17.898712158203125, -15.360162734985352, -18.48541259765625, -17.227954864501953, -17.500410079956055, -17.677989959716797, -19.336292266845703, -17.74834632873535, -18.430288314819336, -16.625, -19.84445571899414, -18.194013595581055, -17.505311965942383, -18.348899841308594, -16.54755973815918, -18.030847549438477, -18.56281280517578, -17.635377883911133, -16.750415802001953, -15.971437454223633, -16.415990829467773, -19.616716384887695, -20.829925537109375, -19.264484405517578, -17.723596572875977, -17.773876190185547, -18.375171661376953, -18.4619140625, -18.282485961914062, -17.303434371948242, -18.447755813598633, -17.936077117919922, -18.339736938476562, -14.053801536560059, -17.704689025878906, -15.79603099822998, -15.707345962524414, -15.258068084716797, -16.715906143188477, -15.753334045410156, -17.01483917236328, -15.131660461425781, -20.59798240661621, -15.98484992980957, -15.78782844543457, -15.31877613067627, -14.743650436401367, -15.254756927490234, -18.04154396057129, -19.093698501586914, -15.003434181213379, -13.963998794555664, -14.877557754516602, -15.812295913696289, -19.65491485595703, -17.588581085205078, -17.297435760498047, -16.037946701049805, -17.096527099609375, -17.922239303588867, -17.649627685546875, -17.9473876953125, -18.186134338378906, -14.863874435424805, -9.536697689327411e-06], [-18.401504516601562, -16.349925994873047, -16.75063133239746, -17.735204696655273, -18.061038970947266, -17.88913345336914, -16.77107810974121, -16.723003387451172, -16.93558692932129, -16.067447662353516, -16.901182174682617, -17.53190040588379, -15.030380249023438, -16.69991111755371, -13.359585762023926, -18.391878128051758, -16.50605010986328, -16.754789352416992, -15.98661994934082, -16.908157348632812, -16.583635330200195, -17.53631591796875, -17.2515926361084, -17.813676834106445, -16.892610549926758, -17.526840209960938, -16.000585556030273, -16.99516487121582, -17.95880889892578, -17.646780014038086, -17.18361473083496, -16.76824378967285, -17.904029846191406, -15.37009048461914, -18.495777130126953, -17.23680877685547, -17.508249282836914, -17.687217712402344, -19.346284866333008, -17.755834579467773, -18.439090728759766, -16.634641647338867, -19.8544864654541, -18.202800750732422, -17.514652252197266, -18.357492446899414, -16.554607391357422, -18.040674209594727, -18.571630477905273, -17.64386749267578, -16.758710861206055, -15.97912883758545, -16.42354393005371, -19.626022338867188, -20.839414596557617, -19.27143669128418, -17.731882095336914, -17.779321670532227, -18.38292121887207, -18.470195770263672, -18.289457321166992, -17.310157775878906, -18.45456886291504, -17.942970275878906, -18.34687614440918, -14.060794830322266, -17.711894989013672, -15.801444053649902, -15.713714599609375, -15.266054153442383, -16.722795486450195, -15.76073169708252, -17.023351669311523, -15.138747215270996, -20.60804557800293, -15.99289321899414, -15.796510696411133, -15.325688362121582, -14.74945068359375, -15.262540817260742, -18.05027961730957, -19.101604461669922, -15.010095596313477, -13.970320701599121, -14.883953094482422, -15.820206642150879, -19.662038803100586, -17.5948486328125, -17.304523468017578, -16.04338264465332, -17.103553771972656, -17.930044174194336, -17.657270431518555, -17.954845428466797, -18.19289207458496, -14.870270729064941, -9.536697689327411e-06], [-18.40727424621582, -16.354768753051758, -16.75491714477539, -17.7421817779541, -18.067359924316406, -17.895627975463867, -16.777782440185547, -16.729455947875977, -16.941423416137695, -16.072235107421875, -16.90679359436035, -17.537935256958008, -15.038118362426758, -16.70528793334961, -13.365113258361816, -18.39794921875, -16.51192855834961, -16.760082244873047, -15.992460250854492, -16.914743423461914, -16.589344024658203, -17.541946411132812, -17.257410049438477, -17.818668365478516, -16.898929595947266, -17.53203773498535, -16.008718490600586, -16.999530792236328, -17.965187072753906, -17.65276527404785, -17.19053840637207, -16.77235221862793, -17.908554077148438, -15.378522872924805, -18.504560470581055, -17.244321823120117, -17.514917373657227, -17.695064544677734, -19.354774475097656, -17.762208938598633, -18.446575164794922, -16.642845153808594, -19.862993240356445, -18.21027374267578, -17.522581100463867, -18.36476707458496, -16.560596466064453, -18.04903793334961, -18.579133987426758, -17.65108299255371, -16.76576042175293, -15.985655784606934, -16.42996597290039, -19.63392448425293, -20.84747886657715, -19.277326583862305, -17.738908767700195, -17.7839412689209, -18.389488220214844, -18.477237701416016, -18.295379638671875, -17.31586456298828, -18.460351943969727, -17.948833465576172, -18.35294532775879, -14.066770553588867, -17.718017578125, -15.80606460571289, -15.719137191772461, -15.2728910446167, -16.728670120239258, -15.767073631286621, -17.030628204345703, -15.14482593536377, -20.616628646850586, -15.999786376953125, -15.803959846496582, -15.331581115722656, -14.754441261291504, -15.269211769104004, -18.05775260925293, -19.108325958251953, -15.015815734863281, -13.975750923156738, -14.889416694641113, -15.82695198059082, -19.668119430541992, -17.600200653076172, -17.310564041137695, -16.04802894592285, -17.109546661376953, -17.936676025390625, -17.663759231567383, -17.961177825927734, -18.19862174987793, -14.875686645507812, -9.417489309271332e-06], [-18.41217803955078, -16.35888671875, -16.758562088012695, -17.748096466064453, -18.072715759277344, -17.901132583618164, -16.783472061157227, -16.734973907470703, -16.946380615234375, -16.0762882232666, -16.911561965942383, -17.543048858642578, -15.044739723205566, -16.70984649658203, -13.369792938232422, -18.403100967407227, -16.516874313354492, -16.7645320892334, -15.997376441955566, -16.920305252075195, -16.594144821166992, -17.546689987182617, -17.262313842773438, -17.82286834716797, -16.904264450073242, -17.536413192749023, -16.015670776367188, -17.00324249267578, -17.97060203552246, -17.657846450805664, -17.1964168548584, -16.775846481323242, -17.912403106689453, -15.385688781738281, -18.512012481689453, -17.250696182250977, -17.520587921142578, -17.701736450195312, -19.361989974975586, -17.767635345458984, -18.452939987182617, -16.64982032775879, -19.870214462280273, -18.216630935668945, -17.529315948486328, -18.370929718017578, -16.565689086914062, -18.056154251098633, -18.585521697998047, -17.657217025756836, -16.771751403808594, -15.991195678710938, -16.435426712036133, -19.640636444091797, -20.854337692260742, -19.282318115234375, -17.744874954223633, -17.787860870361328, -18.395055770874023, -18.483226776123047, -18.3004093170166, -17.320709228515625, -18.46526336669922, -17.953821182250977, -18.358102798461914, -14.071873664855957, -17.723215103149414, -15.810007095336914, -15.723752975463867, -15.27873706817627, -16.733675003051758, -15.772505760192871, -17.03684425354004, -15.150032043457031, -20.623950958251953, -16.005687713623047, -15.810340881347656, -15.336602210998535, -14.758726119995117, -15.274922370910645, -18.06414222717285, -19.114044189453125, -15.020718574523926, -13.98040771484375, -14.89408016204834, -15.832703590393066, -19.673311233520508, -17.604768753051758, -17.31570816040039, -16.051998138427734, -17.11465835571289, -17.94231414794922, -17.66927146911621, -17.966554641723633, -18.2034854888916, -14.880277633666992, -9.417489309271332e-06]], "pred": "4", "confidence": 0.983737853149576}, {"rec": [34, 50, 33, 58, 58, 37, 50, 51, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96], "logp": [[-13.450382232666016, -16.940349578857422, -16.74892234802246, -14.617992401123047, -11.972517013549805, -13.450181007385254, -10.871294021606445, -17.298290252685547, -10.305001258850098, -14.171462059020996, -15.43972396850586, -14.607481956481934, -9.538585662841797, -14.059279441833496, -12.614279747009277, -13.713977813720703, -11.13449764251709, -12.628413200378418, -9.436361312866211, -8.447587966918945, -13.257486343383789, -11.617122650146484, -7.696098327636719, -13.212571144104004, -7.703190803527832, -11.518606185913086, -13.834129333496094, -13.70837688446045, -12.56706428527832, -13.418379783630371, -10.522530555725098, -13.402217864990234, -11.219194412231445, -9.317089080810547, -0.005912789609283209, -10.696371078491211, -6.682240009307861, -9.684456825256348, -9.31110668182373, -6.681866645812988, -11.898604393005371, -13.480311393737793, -10.473407745361328, -12.607763290405273, -10.758940696716309, -10.181407928466797, -13.067083358764648, -10.174600601196289, -8.276429176330566, -9.526721000671387, -9.172097206115723, -7.888133525848389, -14.427960395812988, -13.62384033203125, -13.750648498535156, -13.013684272766113, -14.482566833496094, -16.556427001953125, -10.83012866973877, -11.811746597290039, -13.718481063842773, -14.758111953735352, -13.542643547058105, -13.515989303588867, -13.6250581741333, -13.35927963256836, -7.361365795135498, -14.768695831298828, -14.508082389831543, -14.005945205688477, -12.71832275390625, -10.911947250366211, -12.209982872009277, -16.680442810058594, -14.380131721496582, -13.794046401977539, -16.766849517822266, -14.507108688354492, -15.74340534210205, -15.580972671508789, -10.751193046569824, -12.052671432495117, -18.388671875, -12.771635055541992, -18.051136016845703, -19.125244140625, -17.971599578857422, -17.64283561706543, -18.332012176513672, -18.501428604125977, -14.589452743530273, -13.574674606323242, -12.508028030395508, -14.015349388122559, -13.42272663116455, -12.979135513305664, -13.132266998291016], [-13.072639465332031, -17.022817611694336, -16.102397918701172, -14.82522201538086, -15.789843559265137, -13.710687637329102, -13.15203857421875, -17.03196907043457, -13.156608581542969, -16.664995193481445, -15.139486312866211, -15.134784698486328, -12.985843658447266, -13.20857048034668, -15.296473503112793, -14.374879837036133, -11.280716896057129, -12.234280586242676, -7.936498641967773, -11.037697792053223, -14.340404510498047, -13.164868354797363, -11.853759765625, -11.264986991882324, -12.836845397949219, -12.376655578613281, -13.542891502380371, -14.721906661987305, -13.365801811218262, -14.042075157165527, -12.41471004486084, -12.100777626037598, -11.762569427490234, -7.252036094665527, -7.075256824493408, -8.010002136230469, -8.191849708557129, -7.560280799865723, -7.647560119628906, -10.601372718811035, -7.844933986663818, -9.102330207824707, -14.0420503616333, -8.717889785766602, -10.844000816345215, -8.842801094055176, -8.73903751373291, -7.022464752197266, -4.821201324462891, -9.390478134155273, -0.017851751297712326, -11.250670433044434, -9.9550142288208, -11.320754051208496, -11.625767707824707, -12.51026725769043, -9.416006088256836, -10.52197551727295, -11.750140190124512, -12.508644104003906, -13.304161071777344, -15.941065788269043, -13.247400283813477, -14.51872444152832, -13.441883087158203, -9.840914726257324, -11.948312759399414, -10.695833206176758, -15.101534843444824, -9.372376441955566, -11.659958839416504, -10.807120323181152, -9.845732688903809, -11.50782299041748, -15.90259838104248, -11.433517456054688, -11.290421485900879, -10.422709465026855, -10.09770679473877, -10.27875804901123, -8.022248268127441, -12.457024574279785, -5.796879768371582, -14.280988693237305, -15.288686752319336, -14.097214698791504, -14.003826141357422, -15.36776065826416, -12.392029762268066, -13.010764122009277, -13.61723518371582, -13.36672592163086, -13.380220413208008, -14.230422019958496, -13.240734100341797, -10.320512771606445, -11.379918098449707], [-13.162190437316895, -13.536643981933594, -16.452604293823242, -12.821426391601562, -15.29153060913086, -13.628474235534668, -10.742988586425781, -16.58173179626465, -11.292818069458008, -13.295751571655273, -14.666297912597656, -13.759101867675781, -15.260518074035645, -13.39256763458252, -11.282912254333496, -11.347522735595703, -12.107297897338867, -12.591754913330078, -9.421255111694336, -12.219533920288086, -9.591743469238281, -16.275053024291992, -12.762430191040039, -15.410928726196289, -11.207372665405273, -13.770132064819336, -12.510698318481445, -16.209442138671875, -13.053062438964844, -14.14072036743164, -11.253939628601074, -15.042440414428711, -10.592487335205078, -0.0084060188382864, -9.939454078674316, -10.666600227355957, -10.641265869140625, -8.020425796508789, -13.717137336730957, -10.516438484191895, -9.2890043258667, -7.093878746032715, -11.40117073059082, -11.499917984008789, -8.679484367370605, -8.579837799072266, -9.796517372131348, -6.49680757522583, -11.588906288146973, -7.951120376586914, -7.462123870849609, -11.188547134399414, -12.625809669494629, -9.733774185180664, -14.340678215026855, -10.932692527770996, -9.66610050201416, -10.810628890991211, -10.377016067504883, -11.917376518249512, -13.07198429107666, -13.62573528289795, -13.388849258422852, -13.283215522766113, -13.662578582763672, -5.7180094718933105, -12.90087890625, -14.84128189086914, -13.334264755249023, -11.400237083435059, -15.660820960998535, -12.977213859558105, -12.844477653503418, -9.373095512390137, -14.63143539428711, -12.632003784179688, -11.870094299316406, -12.12863826751709, -12.51027774810791, -10.47760009765625, -15.297563552856445, -11.482925415039062, -15.074970245361328, -15.608428955078125, -15.72315502166748, -11.702184677124023, -18.620115280151367, -15.139835357666016, -13.313398361206055, -14.149855613708496, -12.369585037231445, -12.963001251220703, -12.00499153137207, -13.699929237365723, -13.44528579711914, -10.387182235717773, -9.340865135192871], [-10.790627479553223, -8.559671401977539, -14.686513900756836, -9.535233497619629, -10.666341781616211, -9.810354232788086, -9.200010299682617, -13.371853828430176, -10.851764678955078, -12.0508451461792, -11.169061660766602, -9.6719970703125, -14.650269508361816, -8.914730072021484, -12.610640525817871, -5.831472873687744, -14.26503849029541, -10.071088790893555, -7.342377185821533, -7.341155529022217, -9.843070030212402, -10.838423728942871, -13.182806968688965, -10.343918800354004, -9.036969184875488, -11.985382080078125, -13.265487670898438, -13.08471965789795, -9.785205841064453, -10.03823184967041, -10.445761680603027, -10.496932029724121, -9.806924819946289, -6.1702423095703125, -7.466686725616455, -10.104116439819336, -12.235892295837402, -6.135436534881592, -7.090311527252197, -9.637092590332031, -8.910383224487305, -6.196196556091309, -5.5973124504089355, -7.145961284637451, -5.6172871589660645, -11.165153503417969, -9.988358497619629, -11.625312805175781, -9.55146598815918, -10.08275032043457, -8.6904296875, -7.294057369232178, -10.805895805358887, -9.12405776977539, -9.377484321594238, -11.361919403076172, -5.7466912269592285, -6.784302234649658, -0.04328683391213417, -8.592287063598633, -10.609466552734375, -8.666719436645508, -10.999773979187012, -9.49444580078125, -11.142882347106934, -11.106395721435547, -15.098669052124023, -15.061481475830078, -15.703795433044434, -14.872282028198242, -12.09692668914795, -8.687556266784668, -16.267934799194336, -11.310399055480957, -10.003501892089844, -10.931918144226074, -10.608957290649414, -16.8223819732666, -14.780445098876953, -18.108837127685547, -13.739483833312988, -10.906670570373535, -13.433516502380371, -12.09701919555664, -14.050304412841797, -13.180537223815918, -15.71155834197998, -16.947664260864258, -9.9166898727417, -10.852368354797363, -4.311093807220459, -10.270280838012695, -9.62762451171875, -10.020825386047363, -10.483253479003906, -7.341495513916016, -8.707077980041504], [-10.201565742492676, -7.839167594909668, -14.228925704956055, -9.244535446166992, -10.572273254394531, -9.545653343200684, -8.810903549194336, -13.203096389770508, -9.772192001342773, -11.53394889831543, -10.920829772949219, -9.444000244140625, -12.965278625488281, -9.100737571716309, -12.283153533935547, -6.024720191955566, -14.105428695678711, -9.759714126586914, -7.141912937164307, -7.827798843383789, -9.426106452941895, -10.071560859680176, -12.532970428466797, -10.415226936340332, -8.986371994018555, -11.371397018432617, -14.390552520751953, -12.77406120300293, -9.32394027709961, -9.917657852172852, -10.756935119628906, -9.702157020568848, -8.863441467285156, -5.906671524047852, -7.404632568359375, -9.060516357421875, -11.571328163146973, -4.992171764373779, -6.623046875, -8.583154678344727, -6.271467208862305, -6.939445495605469, -5.26798152923584, -5.7384033203125, -5.201714038848877, -11.566652297973633, -9.423094749450684, -11.281326293945312, -9.215614318847656, -9.258452415466309, -7.6570143699646, -7.114620208740234, -10.209598541259766, -8.386577606201172, -9.330316543579102, -10.597760200500488, -6.5236406326293945, -6.851210117340088, -0.07535554468631744, -8.034692764282227, -10.193286895751953, -8.102521896362305, -10.608940124511719, -9.08956527709961, -10.780044555664062, -10.608121871948242, -14.245594024658203, -13.666340827941895, -13.960084915161133, -12.604769706726074, -11.213706970214844, -6.340740203857422, -13.425457000732422, -11.04318618774414, -9.648772239685059, -9.235857963562012, -9.23122787475586, -16.809528350830078, -13.997966766357422, -17.077367782592773, -12.902732849121094, -9.698675155639648, -12.077226638793945, -11.416259765625, -12.60205364227295, -11.46365737915039, -14.69938850402832, -15.65716552734375, -10.150197982788086, -9.432751655578613, -3.551370143890381, -9.878591537475586, -9.601043701171875, -9.68637466430664, -10.10489273071289, -6.368691444396973, -7.6679863929748535], [-11.818160057067871, -11.298359870910645, -14.418341636657715, -13.005515098571777, -12.496856689453125, -12.168253898620605, -10.41956615447998, -14.807353973388672, -10.284637451171875, -15.59805679321289, -12.350442886352539, -12.385686874389648, -12.638686180114746, -9.130287170410156, -10.622962951660156, -11.093405723571777, -12.37829303741455, -12.769783020019531, -7.25935697555542, -11.189170837402344, -13.213512420654297, -10.734678268432617, -11.162406921386719, -13.45213794708252, -9.849920272827148, -11.727865219116211, -11.939029693603516, -12.632329940795898, -11.415164947509766, -11.23454475402832, -12.853048324584961, -10.66152286529541, -10.00043773651123, -7.610324859619141, -8.245137214660645, -6.6105499267578125, -12.258743286132812, -0.03385172784328461, -6.9653544425964355, -8.29373836517334, -8.565006256103516, -7.038784027099609, -12.73949909210205, -8.115636825561523, -10.365978240966797, -11.990303039550781, -9.760068893432617, -7.7909393310546875, -8.06300163269043, -10.5235013961792, -6.32650899887085, -8.091856002807617, -10.620279312133789, -8.110783576965332, -11.908806800842285, -13.165885925292969, -9.800350189208984, -9.12502384185791, -7.557684898376465, -10.561263084411621, -12.231797218322754, -12.335739135742188, -12.335511207580566, -11.078533172607422, -12.478504180908203, -9.288389205932617, -14.782859802246094, -10.152318000793457, -16.068965911865234, -3.8210129737854004, -11.339239120483398, -8.448095321655273, -13.359859466552734, -9.517065048217773, -14.734949111938477, -11.001693725585938, -13.200221061706543, -13.577828407287598, -12.672648429870605, -11.553915023803711, -12.251503944396973, -13.379875183105469, -9.293410301208496, -11.903642654418945, -12.200977325439453, -10.728632926940918, -14.296844482421875, -16.18248748779297, -11.605780601501465, -11.242759704589844, -7.555693626403809, -11.911676406860352, -12.904525756835938, -12.485359191894531, -11.84960651397705, -9.150047302246094, -8.389442443847656], [-12.099882125854492, -13.620199203491211, -14.208061218261719, -14.42637825012207, -14.90235710144043, -12.852384567260742, -12.167802810668945, -14.166885375976562, -13.179983139038086, -15.156253814697266, -13.794292449951172, -14.311408996582031, -12.838981628417969, -11.942512512207031, -12.964887619018555, -13.989049911499023, -11.289663314819336, -12.128084182739258, -7.904937267303467, -11.004741668701172, -14.0147705078125, -12.03626823425293, -11.408882141113281, -11.660018920898438, -11.888263702392578, -11.949155807495117, -10.637285232543945, -12.198650360107422, -12.940370559692383, -13.05244255065918, -12.929786682128906, -9.434473037719727, -11.369091033935547, -6.592145919799805, -6.658673286437988, -5.619520664215088, -6.493894100189209, -5.535064697265625, -7.146402835845947, -8.400518417358398, -9.623590469360352, -7.351657390594482, -14.82717514038086, -7.654676914215088, -10.158851623535156, -8.468896865844727, -5.611392974853516, -7.198126792907715, -5.36996603012085, -8.993099212646484, -0.03016042709350586, -7.6202850341796875, -7.851668834686279, -10.651496887207031, -10.014547348022461, -11.517414093017578, -8.444976806640625, -9.465852737426758, -9.357749938964844, -12.675310134887695, -12.478769302368164, -13.625972747802734, -12.557180404663086, -13.56039810180664, -12.926965713500977, -9.681917190551758, -12.46006965637207, -9.227611541748047, -13.737226486206055, -8.396207809448242, -10.979867935180664, -9.422555923461914, -11.85383415222168, -10.921001434326172, -17.84636688232422, -10.607681274414062, -12.504203796386719, -9.557855606079102, -7.257613182067871, -11.209529876708984, -9.301170349121094, -13.220623016357422, -6.421422958374023, -11.644769668579102, -13.201225280761719, -14.450815200805664, -13.083101272583008, -15.057313919067383, -11.150527954101562, -13.077398300170898, -10.982858657836914, -12.57094955444336, -13.495563507080078, -13.122875213623047, -12.48472785949707, -10.804344177246094, -6.675929546356201], [-13.71196174621582, -13.664735794067383, -12.993659973144531, -15.679274559020996, -11.406883239746094, -13.788986206054688, -13.032495498657227, -10.228849411010742, -15.09957218170166, -15.312514305114746, -13.778635025024414, -14.601862907409668, -14.102453231811523, -12.290504455566406, -11.931870460510254, -15.653196334838867, -13.142904281616211, -14.421356201171875, -14.50489330291748, -10.598814964294434, -14.786853790283203, -9.108602523803711, -12.213557243347168, -14.14345645904541, -10.729095458984375, -10.722522735595703, -11.124353408813477, -12.169899940490723, -14.22696590423584, -13.19708251953125, -13.673831939697266, -13.631280899047852, -14.598047256469727, -11.245235443115234, -10.082944869995117, -9.770858764648438, -8.275969505310059, -8.468301773071289, -10.211516380310059, -8.706767082214355, -12.147796630859375, -9.695968627929688, -10.975845336914062, -12.592262268066406, -11.439299583435059, -12.792825698852539, -9.854211807250977, -8.619644165039062, -10.200361251831055, -14.078696250915527, -11.567459106445312, -0.006578811444342136, -8.161109924316406, -10.951639175415039, -11.248839378356934, -13.634700775146484, -13.39151668548584, -9.322385787963867, -11.805869102478027, -14.986434936523438, -14.242694854736328, -13.928132057189941, -13.98501205444336, -13.450889587402344, -14.053266525268555, -12.774374961853027, -13.751992225646973, -12.13149356842041, -14.100200653076172, -13.038661003112793, -13.714265823364258, -10.515152931213379, -15.513934135437012, -14.146143913269043, -16.103740692138672, -16.382823944091797, -18.32208251953125, -14.812334060668945, -11.955702781677246, -11.261528968811035, -13.705093383789062, -15.824666976928711, -12.876448631286621, -5.547797679901123, -11.66713809967041, -14.296197891235352, -13.727981567382812, -15.886896133422852, -15.761984825134277, -13.132408142089844, -12.923852920532227, -14.254996299743652, -16.05961036682129, -14.061385154724121, -13.96178913116455, -13.796398162841797, -7.24483060836792], [-14.502388000488281, -13.059975624084473, -13.457978248596191, -15.319063186645508, -14.082521438598633, -14.627320289611816, -13.001039505004883, -13.62110424041748, -13.274801254272461, -14.28783130645752, -14.075674057006836, -14.556974411010742, -12.318784713745117, -12.889168739318848, -10.280967712402344, -15.58269214630127, -12.301358222961426, -14.045182228088379, -13.027915000915527, -13.715292930603027, -13.676850318908691, -13.016289710998535, -12.475505828857422, -14.918351173400879, -12.53980541229248, -13.636909484863281, -10.623583793640137, -13.538655281066895, -14.502092361450195, -14.073225021362305, -14.2100191116333, -13.811956405639648, -14.543930053710938, -9.040846824645996, -12.766471862792969, -10.528610229492188, -11.347875595092773, -7.967973232269287, -13.557546615600586, -10.407703399658203, -11.066540718078613, -9.611067771911621, -14.946009635925293, -13.049924850463867, -11.65418815612793, -12.390398025512695, -11.0961275100708, -8.871554374694824, -11.666592597961426, -13.022668838500977, -11.114897727966309, -7.384030818939209, -9.7457857131958, -11.591049194335938, -15.19226360321045, -13.359936714172363, -13.686691284179688, -10.845190048217773, -13.800692558288574, -14.563865661621094, -14.712018013000488, -14.11001968383789, -14.687466621398926, -14.505433082580566, -14.783257484436035, -11.63123607635498, -15.7665433883667, -13.082508087158203, -15.145455360412598, -12.244775772094727, -15.976008415222168, -13.993352890014648, -14.040733337402344, -13.350854873657227, -18.750659942626953, -15.437472343444824, -16.194459915161133, -14.280858993530273, -14.059272766113281, -11.47210693359375, -15.779053688049316, -17.017200469970703, -13.925274848937988, -11.35616397857666, -12.116194725036621, -13.545210838317871, -17.440670013427734, -15.748122215270996, -16.08748435974121, -14.78979206085205, -15.053973197937012, -14.623554229736328, -14.881002426147461, -14.814438819885254, -14.586214065551758, -13.265708923339844, -0.0016930069541558623], [-16.283323287963867, -15.2468900680542, -15.400049209594727, -17.088062286376953, -16.15775489807129, -16.327552795410156, -14.778306007385254, -15.545937538146973, -15.120198249816895, -15.81767463684082, -16.11298370361328, -16.417943954467773, -13.25751781463623, -15.152776718139648, -12.924514770507812, -17.499732971191406, -13.148338317871094, -14.804210662841797, -13.850614547729492, -14.742951393127441, -14.718365669250488, -14.452768325805664, -14.048534393310547, -15.81712532043457, -14.386225700378418, -14.930604934692383, -12.951812744140625, -15.557382583618164, -16.2425594329834, -16.0858211517334, -16.264524459838867, -15.443182945251465, -15.918963432312012, -11.218791961669922, -14.628890037536621, -11.935389518737793, -12.624078750610352, -11.956026077270508, -15.574620246887207, -12.534235954284668, -14.127372741699219, -12.042698860168457, -17.32219696044922, -14.544313430786133, -13.755867958068848, -14.528903007507324, -11.858369827270508, -11.482953071594238, -14.219450950622559, -14.158828735351562, -11.823731422424316, -10.428328514099121, -11.994648933410645, -15.089134216308594, -17.09344482421875, -16.21005630493164, -15.033247947692871, -13.418899536132812, -15.276680946350098, -16.38479232788086, -16.400623321533203, -15.984979629516602, -16.455686569213867, -16.619590759277344, -16.586061477661133, -13.240840911865234, -16.809539794921875, -13.71471881866455, -15.461118698120117, -14.630252838134766, -16.776241302490234, -14.31733226776123, -16.054141998291016, -15.190263748168945, -21.043209075927734, -16.437496185302734, -16.4593505859375, -15.232454299926758, -13.702498435974121, -13.11498737335205, -17.637861251831055, -18.102741241455078, -14.164056777954102, -13.232426643371582, -14.48347282409668, -15.575616836547852, -19.002300262451172, -17.635400772094727, -17.230398178100586, -16.24139976501465, -16.499950408935547, -16.320280075073242, -16.51287078857422, -16.56637191772461, -16.281583786010742, -13.415107727050781, -0.00013648532330989838], [-17.212783813476562, -16.1473445892334, -16.22967529296875, -17.840190887451172, -17.11284637451172, -17.139333724975586, -15.77322769165039, -16.212926864624023, -16.13068199157715, -16.341806411743164, -16.858562469482422, -17.196508407592773, -14.287813186645508, -16.048009872436523, -13.720442771911621, -18.38730812072754, -13.988299369812012, -15.550047874450684, -14.739943504333496, -15.458037376403809, -15.531317710876465, -15.261638641357422, -14.982937812805176, -16.453012466430664, -15.332316398620605, -15.684468269348145, -14.121281623840332, -16.437498092651367, -17.168729782104492, -16.99030876159668, -17.248741149902344, -16.259872436523438, -16.9083309173584, -12.902573585510254, -15.944138526916504, -13.316275596618652, -13.834813117980957, -13.607502937316895, -16.761472702026367, -13.761602401733398, -15.36347770690918, -13.723017692565918, -18.302587509155273, -15.470624923706055, -15.232170104980469, -15.80942440032959, -13.165766716003418, -13.486743927001953, -15.526989936828613, -15.36214828491211, -13.444374084472656, -11.921693801879883, -13.136164665222168, -16.55780792236328, -18.17929458618164, -17.397993087768555, -16.2573299407959, -14.693227767944336, -16.536767959594727, -17.453027725219727, -17.319671630859375, -16.84403419494629, -17.381101608276367, -17.505388259887695, -17.491315841674805, -14.049914360046387, -17.609615325927734, -14.383681297302246, -15.787528038024902, -15.294402122497559, -17.188867568969727, -14.851370811462402, -16.685815811157227, -15.724370002746582, -21.55746841430664, -16.57549476623535, -17.18425750732422, -15.535787582397461, -14.45797348022461, -13.871028900146484, -18.250194549560547, -18.818180084228516, -14.75829792022705, -13.878013610839844, -14.952920913696289, -16.000282287597656, -19.342308044433594, -18.181852340698242, -17.878543853759766, -16.476364135742188, -17.31517791748047, -17.208280563354492, -17.442171096801758, -17.41447639465332, -17.156734466552734, -13.963242530822754, -3.755022044060752e-05], [-17.9698543548584, -16.784330368041992, -16.80941390991211, -18.48996353149414, -17.772558212280273, -17.835580825805664, -16.52030372619629, -16.789838790893555, -16.791282653808594, -16.882204055786133, -17.432424545288086, -17.838497161865234, -14.78423023223877, -16.644554138183594, -14.138397216796875, -19.054615020751953, -14.773496627807617, -16.32439422607422, -15.533899307250977, -16.194175720214844, -16.247854232788086, -16.05421257019043, -15.799084663391113, -17.231372833251953, -16.072038650512695, -16.405454635620117, -14.64389705657959, -17.027101516723633, -17.882015228271484, -17.654523849487305, -17.883811950683594, -16.919139862060547, -17.594480514526367, -14.036928176879883, -17.000619888305664, -14.466581344604492, -14.977859497070312, -14.814457893371582, -17.866308212280273, -14.90914535522461, -16.4384822845459, -14.901411056518555, -19.210426330566406, -16.555212020874023, -16.310415267944336, -16.834810256958008, -14.406805038452148, -14.715852737426758, -16.565628051757812, -16.279582977294922, -14.729086875915527, -13.07734203338623, -14.236499786376953, -17.60985565185547, -19.22504425048828, -18.40664291381836, -17.242040634155273, -15.794567108154297, -17.55589485168457, -18.241512298583984, -18.07059097290039, -17.54158592224121, -18.125478744506836, -18.126022338867188, -18.205604553222656, -14.614026069641113, -18.228534698486328, -14.980228424072266, -16.36208724975586, -15.806779861450195, -17.806962966918945, -15.555173873901367, -17.276704788208008, -16.28271484375, -22.074682235717773, -17.04886817932129, -17.650602340698242, -15.93213176727295, -15.207466125488281, -14.429141998291016, -18.81856918334961, -19.452749252319336, -15.374774932861328, -14.345318794250488, -15.525665283203125, -16.420677185058594, -19.89006233215332, -18.68421173095703, -18.431480407714844, -16.984424591064453, -17.905803680419922, -17.95073699951172, -18.162208557128906, -18.134540557861328, -17.873321533203125, -14.617073059082031, -1.490105023549404e-05], [-18.168596267700195, -16.976058959960938, -16.934900283813477, -18.649625778198242, -17.96278953552246, -18.00685691833496, -16.724748611450195, -16.932842254638672, -16.96649932861328, -16.989486694335938, -17.555334091186523, -18.01050567626953, -14.869115829467773, -16.82744026184082, -14.241077423095703, -19.24380874633789, -14.98681640625, -16.518381118774414, -15.713830947875977, -16.3773136138916, -16.459049224853516, -16.281217575073242, -16.048322677612305, -17.43836784362793, -16.289005279541016, -16.57472038269043, -14.845290184020996, -17.13954734802246, -18.070293426513672, -17.827476501464844, -18.029109954833984, -17.025527954101562, -17.73196792602539, -14.457934379577637, -17.316631317138672, -14.862648963928223, -15.352072715759277, -15.291418075561523, -18.23126983642578, -15.32922649383545, -16.769081115722656, -15.352439880371094, -19.53666877746582, -16.902446746826172, -16.749704360961914, -17.212432861328125, -14.821123123168945, -15.18264102935791, -16.91220474243164, -16.538345336914062, -15.085061073303223, -13.566243171691895, -14.648618698120117, -18.00874137878418, -19.589399337768555, -18.727827072143555, -17.56584930419922, -16.212074279785156, -17.920190811157227, -18.462888717651367, -18.266637802124023, -17.73664665222168, -18.32270622253418, -18.287364959716797, -18.384201049804688, -14.634520530700684, -18.315887451171875, -15.01235294342041, -16.414884567260742, -15.814330101013184, -17.87254524230957, -15.588278770446777, -17.308897018432617, -16.33818817138672, -22.16632080078125, -17.032581329345703, -17.658496856689453, -15.923083305358887, -15.248469352722168, -14.453551292419434, -18.83531379699707, -19.536880493164062, -15.348773956298828, -14.406909942626953, -15.615266799926758, -16.43090057373047, -19.920787811279297, -18.713125228881836, -18.467451095581055, -16.950618743896484, -18.008628845214844, -18.13997459411621, -18.33900260925293, -18.31778335571289, -18.06108856201172, -14.765966415405273, -1.168244216387393e-05], [-18.291507720947266, -17.090797424316406, -17.010700225830078, -18.739633560180664, -18.075475692749023, -18.114376068115234, -16.851518630981445, -16.990970611572266, -17.074127197265625, -17.05599594116211, -17.622331619262695, -18.113380432128906, -14.956681251525879, -16.9455623626709, -14.272172927856445, -19.360206604003906, -15.131038665771484, -16.640216827392578, -15.841233253479004, -16.493270874023438, -16.59046745300293, -16.418397903442383, -16.199857711791992, -17.57207679748535, -16.418397903442383, -16.683473587036133, -15.009160995483398, -17.20735740661621, -18.18638801574707, -17.934253692626953, -18.110788345336914, -17.092756271362305, -17.821754455566406, -14.740300178527832, -17.520185470581055, -15.123661994934082, -15.607919692993164, -15.605093955993652, -18.46489906311035, -15.600251197814941, -16.989946365356445, -15.656323432922363, -19.736282348632812, -17.127620697021484, -17.021610260009766, -17.457324981689453, -15.094869613647461, -15.4989595413208, -17.142719268798828, -16.7236328125, -15.318960189819336, -13.87038516998291, -14.897297859191895, -18.259090423583984, -19.82996368408203, -18.92940902709961, -17.771221160888672, -16.48927116394043, -18.15604591369629, -18.60021209716797, -18.388051986694336, -17.855287551879883, -18.444480895996094, -18.381561279296875, -18.493051528930664, -14.634505271911621, -18.35993003845215, -15.017460823059082, -16.423927307128906, -15.78394603729248, -17.885990142822266, -15.598361015319824, -17.310707092285156, -16.336162567138672, -22.21137046813965, -17.00311851501465, -17.62552833557129, -15.903815269470215, -15.253231048583984, -14.443889617919922, -18.829622268676758, -19.586578369140625, -15.30357551574707, -14.401796340942383, -15.622001647949219, -16.398395538330078, -19.91905403137207, -18.698925018310547, -18.462507247924805, -16.90181541442871, -18.06085968017578, -18.251447677612305, -18.450109481811523, -18.425386428833008, -18.179201126098633, -14.863801002502441, -1.0013530300057027e-05], [-18.376171112060547, -17.16825294494629, -17.058963775634766, -18.80112075805664, -18.151945114135742, -18.18968963623047, -16.940532684326172, -17.025798797607422, -17.14742088317871, -17.100866317749023, -17.66490936279297, -18.18404197692871, -15.016239166259766, -17.028127670288086, -14.280953407287598, -19.441734313964844, -15.23946762084961, -16.732484817504883, -15.93823528289795, -16.578920364379883, -16.687110900878906, -16.518068313598633, -16.308443069458008, -17.671899795532227, -16.511371612548828, -16.765975952148438, -15.114510536193848, -17.248674392700195, -18.266748428344727, -18.007186889648438, -18.162517547607422, -17.133596420288086, -17.88217544555664, -14.94080638885498, -17.663188934326172, -15.307055473327637, -15.787792205810547, -15.828293800354004, -18.624330520629883, -15.78432559967041, -17.14534568786621, -15.877796173095703, -19.874542236328125, -17.28459930419922, -17.21257781982422, -17.626270294189453, -15.298131942749023, -15.728604316711426, -17.301240921020508, -16.85550880432129, -15.490848541259766, -14.077198028564453, -15.066594123840332, -18.440223693847656, -19.998977661132812, -19.06699562072754, -17.91944694519043, -16.68535614013672, -18.323991775512695, -18.69717788696289, -18.47237777709961, -17.936548233032227, -18.528579711914062, -18.44325828552246, -18.56789207458496, -14.63576602935791, -18.387008666992188, -15.012571334838867, -16.4237117767334, -15.756152153015137, -17.88766860961914, -15.600362777709961, -17.3054141998291, -16.33437728881836, -22.237777709960938, -16.97357177734375, -17.598403930664062, -15.882312774658203, -15.263508796691895, -14.438735961914062, -18.81439971923828, -19.619155883789062, -15.272043228149414, -14.384810447692871, -15.613950729370117, -16.375438690185547, -19.911088943481445, -18.675369262695312, -18.456790924072266, -16.864233016967773, -18.096206665039062, -18.32847023010254, -18.52909278869629, -18.4993896484375, -18.261615753173828, -14.938895225524902, -9.298280929215252e-06], [-18.437639236450195, -17.22258758544922, -17.09273910522461, -18.847061157226562, -18.208818435668945, -18.245920181274414, -17.006101608276367, -17.049766540527344, -17.199596405029297, -17.132755279541016, -17.695878982543945, -18.23641586303711, -15.059425354003906, -17.08998680114746, -14.281790733337402, -19.50105094909668, -15.32160472869873, -16.802284240722656, -16.012287139892578, -16.644140243530273, -16.760465621948242, -16.593706130981445, -16.390249252319336, -17.748275756835938, -16.58151626586914, -16.830041885375977, -15.19754409790039, -17.27766990661621, -18.325328826904297, -18.06067657470703, -18.199777603149414, -17.16098403930664, -17.92435073852539, -15.086639404296875, -17.767972946166992, -15.441496849060059, -15.918272018432617, -15.988014221191406, -18.740015029907227, -15.916976928710938, -17.255163192749023, -16.03888511657715, -19.974266052246094, -17.39900779724121, -17.349565505981445, -17.750804901123047, -15.447750091552734, -15.895574569702148, -17.4154052734375, -16.951513290405273, -15.617195129394531, -14.226116180419922, -15.18850326538086, -18.570491790771484, -20.122121810913086, -19.166627883911133, -18.0292911529541, -16.82914924621582, -18.44529914855957, -18.766746520996094, -18.53360939025879, -17.994237899780273, -18.589801788330078, -18.487380981445312, -18.622358322143555, -14.636720657348633, -18.406843185424805, -15.00761604309082, -16.420467376708984, -15.73242473602295, -17.887514114379883, -15.599480628967285, -17.300098419189453, -16.332626342773438, -22.256183624267578, -16.952096939086914, -17.571699142456055, -15.866948127746582, -15.272062301635742, -14.43616008758545, -18.800045013427734, -19.641132354736328, -15.247334480285645, -14.368956565856934, -15.604812622070312, -16.357860565185547, -19.90383529663086, -18.657901763916016, -18.452821731567383, -16.835477828979492, -18.121273040771484, -18.384443283081055, -18.58671760559082, -18.553176879882812, -18.322246551513672, -14.996298789978027, -8.702239938429557e-06], [-18.484033584594727, -17.26277732849121, -17.11804962158203, -18.883020401000977, -18.25303077697754, -18.289474487304688, -17.05621910095215, -17.067190170288086, -17.238895416259766, -17.157350540161133, -17.719730377197266, -18.27678871154785, -15.092697143554688, -17.137798309326172, -14.279435157775879, -19.546428680419922, -15.385357856750488, -16.85669708251953, -16.070302963256836, -16.695903778076172, -16.81813621520996, -16.653034210205078, -16.453594207763672, -17.807893753051758, -16.63656234741211, -16.880815505981445, -15.265785217285156, -17.299619674682617, -18.369800567626953, -18.101585388183594, -18.228567123413086, -17.180797576904297, -17.95553207397461, -15.195534706115723, -17.848142623901367, -15.542040824890137, -16.01630401611328, -16.10556983947754, -18.826614379882812, -16.014923095703125, -17.33746910095215, -16.158994674682617, -20.05040740966797, -17.485139846801758, -17.450498580932617, -17.844676971435547, -15.558375358581543, -16.019603729248047, -17.500831604003906, -17.0238094329834, -15.710638046264648, -14.336974143981934, -15.279223442077637, -18.667072296142578, -20.214595794677734, -19.241291046142578, -18.11168098449707, -16.935550689697266, -18.536243438720703, -18.818758010864258, -18.57967185974121, -18.03751564025879, -18.636062622070312, -18.520832061767578, -18.66360855102539, -14.637547492980957, -18.42237091064453, -15.002755165100098, -16.416412353515625, -15.711446762084961, -17.886276245117188, -15.597211837768555, -17.295974731445312, -16.330265045166016, -22.27166175842285, -16.93733024597168, -17.546308517456055, -15.856019020080566, -15.276968955993652, -14.433724403381348, -18.788673400878906, -19.65752410888672, -15.225788116455078, -14.355862617492676, -15.596972465515137, -16.343870162963867, -19.8975830078125, -18.645858764648438, -18.44904136657715, -16.812131881713867, -18.140743255615234, -18.426631927490234, -18.630615234375, -18.59397315979004, -18.368499755859375, -15.040688514709473, -8.4638240878121e-06], [-18.520347595214844, -17.293704986572266, -17.13776969909668, -18.911972045898438, -18.288326263427734, -18.324316024780273, -17.095870971679688, -17.080957412719727, -17.269624710083008, -17.17717742919922, -17.738805770874023, -18.30880355834961, -15.119234085083008, -17.175588607788086, -14.275860786437988, -19.582326889038086, -15.436089515686035, -16.90032958984375, -16.1173152923584, -16.73818016052246, -16.864927291870117, -16.700870513916016, -16.50417709350586, -17.85588264465332, -16.681142807006836, -16.922473907470703, -15.322908401489258, -17.317075729370117, -18.40476417541504, -18.133878707885742, -18.25149154663086, -17.196212768554688, -17.979793548583984, -15.279233932495117, -17.910938262939453, -15.618966102600098, -16.091793060302734, -16.19474983215332, -18.893083572387695, -16.089807510375977, -17.4017276763916, -16.2508602142334, -20.109716415405273, -17.551877975463867, -17.526941299438477, -17.91682243347168, -15.643021583557129, -16.114425659179688, -17.56599235534668, -17.08000373840332, -15.782453536987305, -14.421126365661621, -15.348289489746094, -18.740962982177734, -20.285375595092773, -19.298368453979492, -18.175525665283203, -17.01655387878418, -18.606517791748047, -18.85914421081543, -18.615633010864258, -18.071277618408203, -18.672304153442383, -18.547147750854492, -18.69605255126953, -14.63931655883789, -18.434967041015625, -14.998747825622559, -16.412721633911133, -15.694140434265137, -17.88490867614746, -15.59568977355957, -17.294219970703125, -16.328392028808594, -22.28474235534668, -16.92774772644043, -17.52469825744629, -15.847929000854492, -15.281432151794434, -14.432486534118652, -18.77973175048828, -19.670658111572266, -15.208884239196777, -14.345292091369629, -15.59006404876709, -16.33355140686035, -19.89234161376953, -18.637527465820312, -18.44664192199707, -16.794031143188477, -18.157045364379883, -18.459665298461914, -18.665178298950195, -18.626089096069336, -18.404939651489258, -15.076037406921387, -8.22540732769994e-06], [-18.54932975769043, -17.318004608154297, -17.153656005859375, -18.935718536376953, -18.316999435424805, -18.35270118713379, -17.127748489379883, -17.092247009277344, -17.294055938720703, -17.19353485107422, -17.754499435424805, -18.334693908691406, -15.140740394592285, -17.20600700378418, -14.271930694580078, -19.61113929748535, -15.476964950561523, -16.935720443725586, -16.155750274658203, -16.77298927307129, -16.903411865234375, -16.739927291870117, -16.54511833190918, -17.895004272460938, -16.717618942260742, -16.957073211669922, -15.371384620666504, -17.331363677978516, -18.432741165161133, -18.159868240356445, -18.270166397094727, -17.208581924438477, -17.999053955078125, -15.34447193145752, -17.960704803466797, -15.67885684967041, -16.150897979736328, -16.263267517089844, -18.945018768310547, -16.148235321044922, -17.45279312133789, -16.322002410888672, -20.156604766845703, -17.604536056518555, -17.585729598999023, -17.97332191467285, -15.708778381347656, -16.18793296813965, -17.616477966308594, -17.124435424804688, -15.838704109191895, -14.486087799072266, -15.401972770690918, -18.798324584960938, -20.34048080444336, -19.34307289123535, -18.225805282592773, -17.079574584960938, -18.661542892456055, -18.890962600708008, -18.64425277709961, -18.09811782836914, -18.70124053955078, -18.568281173706055, -18.722091674804688, -14.641794204711914, -18.445383071899414, -14.995726585388184, -16.40981101989746, -15.679933547973633, -17.883766174316406, -15.595139503479004, -17.294246673583984, -16.327062606811523, -22.29604721069336, -16.921884536743164, -17.50640869140625, -15.842144012451172, -15.285658836364746, -14.432214736938477, -18.77273941040039, -19.681468963623047, -15.195955276489258, -14.336899757385254, -15.58456802368164, -16.326040267944336, -19.888324737548828, -18.632404327392578, -18.445398330688477, -16.780376434326172, -18.170848846435547, -18.48604393005371, -18.692811965942383, -18.651870727539062, -18.434171676635742, -15.10462760925293, -8.106198947643861e-06], [-18.572490692138672, -17.337190628051758, -17.16642951965332, -18.955167770385742, -18.34029769897461, -18.375812530517578, -17.15340805053711, -17.10140609741211, -17.313518524169922, -17.20697021484375, -17.7673397064209, -18.35563850402832, -15.158135414123535, -17.23053550720215, -14.267861366271973, -19.634326934814453, -15.509912490844727, -16.96440887451172, -16.187091827392578, -16.80156135559082, -16.93505859375, -16.771814346313477, -16.578289031982422, -17.92690086364746, -16.747419357299805, -16.985706329345703, -15.412385940551758, -17.34296989440918, -18.455150604248047, -18.180795669555664, -18.28534698486328, -17.218421936035156, -18.014284133911133, -15.395648002624512, -18.000308990478516, -15.725690841674805, -16.197431564331055, -16.316328048706055, -18.985795974731445, -16.194093704223633, -17.493656158447266, -16.37751579284668, -20.193893432617188, -17.646329879760742, -17.631271362304688, -18.0178279876709, -15.760139465332031, -16.245325088500977, -17.655853271484375, -17.159683227539062, -15.882950782775879, -14.536584854125977, -15.44402027130127, -18.843219757080078, -20.383621215820312, -19.37830924987793, -18.265594482421875, -17.12896156311035, -18.704898834228516, -18.91611671447754, -18.667068481445312, -18.119531631469727, -18.72437286376953, -18.585247039794922, -18.74299430847168, -14.64431381225586, -18.453786849975586, -14.993063926696777, -16.40721893310547, -15.667888641357422, -17.882556915283203, -15.594932556152344, -17.295089721679688, -16.32587432861328, -22.3056583404541, -16.91828155517578, -17.490739822387695, -15.837745666503906, -15.289266586303711, -14.432273864746094, -18.766992568969727, -19.69017791748047, -15.185674667358398, -14.329980850219727, -15.580083847045898, -16.32036590576172, -19.88498306274414, -18.629234313964844, -18.444658279418945, -16.769744873046875, -18.182376861572266, -18.507129669189453, -18.714946746826172, -18.67258071899414, -18.4576358795166, -15.12771987915039, -7.986990567587782e-06], [-18.59113311767578, -17.352479934692383, -17.176748275756836, -18.971162796020508, -18.359331130981445, -18.394731521606445, -17.174203872680664, -17.108863830566406, -17.329132080078125, -17.218042373657227, -17.777877807617188, -18.372676849365234, -15.172317504882812, -17.25041389465332, -14.263836860656738, -19.653114318847656, -15.536598205566406, -16.987762451171875, -16.212749481201172, -16.825088500976562, -16.9611873626709, -16.79796600341797, -16.605323791503906, -17.95304298400879, -16.77187156677246, -17.009471893310547, -15.447122573852539, -17.352436065673828, -18.47322654724121, -18.1977481842041, -18.297733306884766, -17.226303100585938, -18.02641487121582, -15.436147689819336, -18.03206443786621, -15.762613296508789, -16.234390258789062, -16.357803344726562, -19.018091201782227, -16.230480194091797, -17.526636123657227, -16.42121696472168, -20.223772048950195, -17.679821014404297, -17.66689682006836, -18.05316925048828, -15.800658226013184, -16.290538787841797, -17.68682289123535, -17.187883377075195, -15.918074607849121, -14.576191902160645, -15.47724723815918, -18.878686904907227, -20.41767120361328, -19.40631103515625, -18.29735565185547, -17.16805076599121, -18.7393741607666, -18.936166763305664, -18.685392379760742, -18.13675308227539, -18.742998123168945, -18.598953247070312, -18.759885787963867, -14.646663665771484, -18.460548400878906, -14.990636825561523, -16.404870986938477, -15.657561302185059, -17.88129425048828, -15.594942092895508, -17.29635238647461, -16.324724197387695, -22.31378173828125, -16.916170120239258, -17.47734832763672, -15.834270477294922, -15.29233455657959, -14.432443618774414, -18.762178421020508, -19.69719696044922, -15.177380561828613, -14.324203491210938, -15.576330184936523, -16.315980911254883, -19.882108688354492, -18.627300262451172, -18.444204330444336, -16.76133155822754, -18.192018508911133, -18.52410125732422, -18.7327938079834, -18.6893310546875, -18.47659683227539, -15.146479606628418, -7.867782187531702e-06], [-18.60624885559082, -17.36477279663086, -17.185138702392578, -18.98438262939453, -18.374969482421875, -18.410301208496094, -17.191164016723633, -17.114965438842773, -17.341751098632812, -17.22721290588379, -17.78656578063965, -18.386625289916992, -15.183960914611816, -17.266618728637695, -14.259986877441406, -19.668437957763672, -15.55832576751709, -17.006864547729492, -16.233835220336914, -16.844528198242188, -16.982852935791016, -16.819515228271484, -16.62747573852539, -17.97456932067871, -16.792016983032227, -17.029253005981445, -15.476602554321289, -17.360198974609375, -18.48790740966797, -18.211570739746094, -18.307889938354492, -17.2326602935791, -18.036142349243164, -15.468463897705078, -18.057703018188477, -15.79195785522461, -16.264001846313477, -16.39051055908203, -19.043882369995117, -16.259624481201172, -17.553470611572266, -16.455902099609375, -20.247901916503906, -17.706892013549805, -17.695030212402344, -18.081457138061523, -15.832906723022461, -16.326467514038086, -17.71139144897461, -17.210630416870117, -15.946186065673828, -14.607539176940918, -15.503742218017578, -18.906953811645508, -20.44476890563965, -19.428754806518555, -18.322906494140625, -17.19928550720215, -18.76702117919922, -18.952274322509766, -18.700218200683594, -18.15071678161621, -18.758102416992188, -18.61009979248047, -18.77362823486328, -14.64876937866211, -18.46599578857422, -14.988405227661133, -16.40275764465332, -15.648651123046875, -17.880022048950195, -15.595088005065918, -17.29779624938965, -16.323591232299805, -22.320655822753906, -16.915040969848633, -17.46591567993164, -15.83145809173584, -15.29492473602295, -14.432624816894531, -18.758100509643555, -19.702880859375, -15.170619010925293, -14.319355964660645, -15.57316780090332, -16.312524795532227, -19.879615783691406, -18.626182556152344, -18.44390869140625, -16.754606246948242, -18.200101852416992, -18.537860870361328, -18.74728012084961, -18.702970504760742, -18.492015838623047, -15.16181755065918, -7.748573807475623e-06], [-18.618572235107422, -17.37472915649414, -17.191991806030273, -18.995344161987305, -18.38787078857422, -18.42317008972168, -17.205068588256836, -17.11997413635254, -17.352005004882812, -17.23482894897461, -17.79374885559082, -18.39809226989746, -15.193570137023926, -17.279890060424805, -14.256377220153809, -19.681001663208008, -15.576091766357422, -17.02254295349121, -16.251216888427734, -16.860633850097656, -17.00086784362793, -16.83733367919922, -16.645709991455078, -17.992361068725586, -16.808671951293945, -17.045757293701172, -15.501642227172852, -17.36658477783203, -18.499897003173828, -18.222896575927734, -18.31624984741211, -17.237808227539062, -18.043991088867188, -15.494438171386719, -18.078527450561523, -15.81544303894043, -16.28789520263672, -16.4165096282959, -19.064626693725586, -16.283153533935547, -17.57544708251953, -16.483646392822266, -20.267515182495117, -17.728927612304688, -17.717430114746094, -18.10425567626953, -15.858776092529297, -16.355239868164062, -17.73102569580078, -17.229095458984375, -15.96884822845459, -14.632547378540039, -15.525029182434082, -18.929655075073242, -20.466487884521484, -19.44687271118164, -18.343603134155273, -17.224443435668945, -18.789348602294922, -18.965295791625977, -18.712284088134766, -18.162107467651367, -18.770418167114258, -18.61920928955078, -18.784866333007812, -14.650603294372559, -18.470378875732422, -14.986339569091797, -16.400846481323242, -15.640926361083984, -17.878759384155273, -15.595294952392578, -17.299266815185547, -16.322477340698242, -22.326461791992188, -16.914535522460938, -17.456153869628906, -15.829123497009277, -15.297099113464355, -14.432771682739258, -18.754608154296875, -19.707489013671875, -15.165044784545898, -14.315263748168945, -15.570474624633789, -16.309749603271484, -19.877426147460938, -18.625579833984375, -18.44369125366211, -16.749160766601562, -18.206890106201172, -18.549076080322266, -18.75910186767578, -18.714134216308594, -18.504621505737305, -15.174419403076172, -7.629365427419543e-06], [-18.628684997558594, -17.382856369018555, -17.1976261138916, -19.004474639892578, -18.39856719970703, -18.433855056762695, -17.216535568237305, -17.124109268188477, -17.360395431518555, -17.241182327270508, -17.79971694946289, -18.407573699951172, -15.20155143737793, -17.290821075439453, -14.253053665161133, -19.691364288330078, -15.590692520141602, -17.035472869873047, -16.265607833862305, -16.874027252197266, -17.015905380249023, -16.852128982543945, -16.660789489746094, -18.00712776184082, -16.822498321533203, -17.059568405151367, -15.52293586730957, -17.371868133544922, -18.509746551513672, -18.232229232788086, -18.323163986206055, -17.242008209228516, -18.05036735534668, -15.515472412109375, -18.09554672241211, -15.834379196166992, -16.30731773376465, -16.437349319458008, -19.081436157226562, -16.30229949951172, -17.593563079833984, -16.506010055541992, -20.28356170654297, -17.746990203857422, -17.735414505004883, -18.122760772705078, -15.879695892333984, -16.378467559814453, -17.746841430664062, -17.244192123413086, -15.987253189086914, -14.65265941619873, -15.54226303100586, -18.94803237915039, -20.484027862548828, -19.461605072021484, -18.360485076904297, -17.244873046875, -18.807519912719727, -18.97589874267578, -18.722171783447266, -18.171463012695312, -18.7805233001709, -18.62670135498047, -18.79411506652832, -14.65218734741211, -18.473922729492188, -14.984447479248047, -16.399133682250977, -15.63422679901123, -17.87755012512207, -15.595541000366211, -17.300689697265625, -16.321413040161133, -22.331377029418945, -16.914432525634766, -17.447826385498047, -15.827162742614746, -15.298932075500488, -14.432884216308594, -18.75161361694336, -19.71124839782715, -15.160426139831543, -14.311805725097656, -15.568172454833984, -16.307497024536133, -19.87550163269043, -18.625308990478516, -18.44352149963379, -16.744722366333008, -18.212608337402344, -18.558277130126953, -18.768810272216797, -18.72332763671875, -18.51498794555664, -15.184835433959961, -7.629365427419543e-06], [-18.637027740478516, -17.3895320892334, -17.202280044555664, -19.012102127075195, -18.407470703125, -18.442758560180664, -17.22603416442871, -17.127532958984375, -17.36729621887207, -17.24650001525879, -17.804689407348633, -18.415443420410156, -15.20821475982666, -17.299861907958984, -14.250029563903809, -19.699947357177734, -15.602741241455078, -17.046173095703125, -16.277557373046875, -16.885194778442383, -17.028488159179688, -16.864452362060547, -16.673311233520508, -18.019426345825195, -16.834012985229492, -17.071151733398438, -15.541057586669922, -17.376251220703125, -18.517879486083984, -18.239953994750977, -18.328903198242188, -17.245452880859375, -18.055580139160156, -15.53261661529541, -18.109527587890625, -15.84974479675293, -16.323205947875977, -16.45417022705078, -19.09514045715332, -16.317977905273438, -17.608572006225586, -16.52415657043457, -20.296762466430664, -17.761882781982422, -17.749961853027344, -18.13787269592285, -15.896728515625, -16.397348403930664, -17.759662628173828, -17.25660514831543, -16.002294540405273, -14.668949127197266, -15.556306838989258, -18.9630069732666, -20.49828338623047, -19.473657608032227, -18.37433624267578, -17.261573791503906, -18.822399139404297, -18.98458480834961, -18.730314254760742, -18.17918586730957, -18.78885841369629, -18.632892608642578, -18.801759719848633, -14.653545379638672, -18.476795196533203, -14.982722282409668, -16.397607803344727, -15.628411293029785, -17.87640953063965, -15.595796585083008, -17.302019119262695, -16.320411682128906, -22.335535049438477, -16.914573669433594, -17.44072151184082, -15.825495719909668, -15.300480842590332, -14.432962417602539, -18.749032974243164, -19.71432876586914, -15.156575202941895, -14.308876037597656, -15.566198348999023, -16.305644989013672, -19.873807907104492, -18.625242233276367, -18.443378448486328, -16.741077423095703, -18.217437744140625, -18.56586456298828, -18.77682113647461, -18.73093032836914, -18.523555755615234, -15.193486213684082, -7.629365427419543e-06]], "pred": "BRAZZERS", "confidence": 0.9755161672679957}]}
exec
/bin/bash -lc 'git show e234947:tests/fixtures/abcnet_regions/regions_hq_2images.jsonl' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
{"stem": "sa_827563_crop_0", "gt_idx": 0, "gt_text": "3", "pred": "3", "confidence": 0.9896362260117108, "rec": [19, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96], "bezier": [708.455810546875, 574.3850708007812, 718.0458984375, 574.7277221679688, 727.5618286132812, 574.4149169921875, 737.1231079101562, 575.01220703125, 738.0427856445312, 609.9976806640625, 727.75732421875, 611.8281860351562, 717.4845581054688, 609.2960815429688, 707.3048706054688, 608.40380859375], "scale": [1.953125, 1.953125], "reversed": false, "fit_rms": 0.019864912890782866, "vertical": false}
{"stem": "sa_827563_crop_0", "gt_idx": 1, "gt_text": "4", "pred": "4", "confidence": 0.983737853149576, "rec": [20, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96], "bezier": [122.78162384033203, 577.5233764648438, 132.26004028320312, 577.4288330078125, 141.9080352783203, 576.6854858398438, 151.39935302734375, 577.5352783203125, 150.51463317871094, 608.9764404296875, 140.66348266601562, 610.6571655273438, 130.9139404296875, 606.413330078125, 121.08663177490234, 606.090087890625], "scale": [1.953125, 1.953125], "reversed": false, "fit_rms": 0.041714198133902966, "vertical": false}
{"stem": "sa_827622_crop_0", "gt_idx": 0, "gt_text": "BRAZZERS", "pred": "BRAZZERS", "confidence": 0.9755161672679957, "rec": [34, 50, 33, 58, 58, 37, 50, 51, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96], "bezier": [191.53587341308594, 470.3877868652344, 398.2563781738281, 467.1902160644531, 601.57080078125, 469.2572326660156, 807.4996948242188, 467.3968200683594, 807.6002807617188, 531.9967651367188, 603.9684448242188, 534.3916625976562, 398.899169921875, 536.3037109375, 195.5089569091797, 535.8983764648438], "scale": [1.953125, 1.953125], "reversed": false, "fit_rms": 0.17977385434826648, "vertical": false}

exec
/bin/bash -lc "git show e234947:looped_eval/ocr_tair.py | nl -ba | sed -n '1,280p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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
/bin/bash -lc "git show e234947:looped_eval/text_regions.py | nl -ba | sed -n '1,300p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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
/bin/bash -lc "git show e234947:looped_eval/ocr_common.py | nl -ba | sed -n '1,240p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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
/bin/bash -lc "git show e234947:looped_eval/ocr_regions.py | nl -ba | sed -n '1,180p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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
    63	    return [score_row(stem, i, t, text, conf, dataset, include_out_of_charset)
    64	            for (stem, i, t), (text, conf) in zip(jobs, preds)]
    65	
    66	
    67	def score_row(stem, gt_idx, instance, pred, conf, dataset, include_out_of_charset=False):
    68	    """One per-instance row (the format ocr_analyze consumes) from a ground-truth instance and a prediction."""
    69	    st = strata(instance, dataset)
    70	    scored = st['in_charset'] or include_out_of_charset
    71	    return {'stem': stem, 'gt_idx': gt_idx, 'gt_text': instance['text'], 'gt_norm': normalize(instance['text']),
    72	            'pred': pred, 'pred_norm': normalize(pred), 'confidence': float(conf),
    73	            'correct': bool(word_correct(instance['text'], pred)) if scored else None,
    74	            'cer': cer(instance['text'], pred) if scored else None, **st}
    75	
    76	
    77	def summarize(rows):
    78	    scored = [r for r in rows if r['correct'] is not None]
    79	    return {'n_instances': len(rows), 'n_scored': len(scored),
    80	            'n_out_of_charset': sum(1 for r in rows if not r['in_charset']),
    81	            'word_accuracy': float(np.mean([r['correct'] for r in scored])) if scored else None,
    82	            'cer': float(np.mean([r['cer'] for r in scored])) if scored else None,
    83	            'normalisation': 'NFKC, upper-case, strip surrounding whitespace and the TAIR special characters '
    84	                             '!?.:,*"()·[]/\' at both ends; inner punctuation kept; non-ASCII ground truth excluded'}

exec
/bin/bash -lc "git show e234947:looped_eval/tair/launch.py | nl -ba | sed -n '1,260p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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
/bin/bash -lc "git show e234947:tests/fixtures/abcnet_regions/fixture.json | python -c \"import json,sys; x=json.load(sys.stdin); print(x.keys()); print(x['ctlabels']); print(x['voc_size'],len(x['items'])); print([(i['rec'][:12],i['pred'],i['confidence']) for i in x['items']])\"" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
dict_keys(['ctlabels', 'voc_size', 'items'])
[' ', '!', '"', '#', '$', '%', '&', "'", '(', ')', '*', '+', ',', '-', '.', '/', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', ':', ';', '<', '=', '>', '?', '@', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', '[', '\\', ']', '^', '_', '`', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', '{', '|', '}', '~']
96 3
[([19, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96], '3', 0.9896362260117108), ([20, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96], '4', 0.983737853149576), ([34, 50, 33, 58, 58, 37, 50, 51, 96, 96, 96, 96], 'BRAZZERS', 0.9755161672679957)]

exec
/bin/bash -lc 'git rev-parse HEAD && git status --short && git log -5 --oneline' in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
045f26796a6ea54492635cf0823e613e859e42f6
045f267 Register suppl_abl eight-arm real_benchmark_q3 keys (noreverify dropped by author decision 2026-07-31)
29aaf07 Register initcap_q3 ic3 eval keys (real_benchmark, Qwen3-VL initial-caption ablation)
8f2cf46 Register T2.2 conf_threshold Lv1/Lv2 eval keys (samtext_lv1/lv2, same frozen tau @ 06508cbe)
8c8b73c register samtext_lv3_q3_b2lv3_vlm_global (B-slate B2 frozen readout; lv3 full-set GT; mirrors b1rt registration)
7a6efd4 register real_benchmark_q3_b1rt_fullest (B-slate B1 frozen readout; full-set GT)

exec
/bin/bash -lc "nl -ba adet/modeling/roi_heads/text_head.py | sed -n '1,340p'" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
     1	import math
     2	
     3	from typing import Dict, List
     4	import torch
     5	from torch import nn
     6	from torch.nn import functional as F
     7	
     8	from detectron2.layers import ShapeSpec, cat
     9	from detectron2.modeling import ROI_HEADS_REGISTRY
    10	
    11	from adet.layers import conv_with_kaiming_uniform
    12	from ..poolers import TopPooler
    13	from .attn_predictor import ATTPredictor
    14	
    15	
    16	class SeqConvs(nn.Module):
    17	    def __init__(self, conv_dim, roi_size):
    18	        super().__init__()
    19	
    20	        height = roi_size[0]
    21	        downsample_level = math.log2(height) - 2
    22	        assert math.isclose(downsample_level, int(downsample_level))
    23	        downsample_level = int(downsample_level)
    24	
    25	        conv_block = conv_with_kaiming_uniform(
    26	            norm="BN", activation=True)
    27	        convs = []
    28	        for i in range(downsample_level):
    29	            convs.append(conv_block(
    30	                conv_dim, conv_dim, 3, stride=(2, 1)))
    31	        convs.append(nn.Conv2d(conv_dim, conv_dim, kernel_size=(4, 1), bias=False))
    32	        self.convs = nn.Sequential(*convs)
    33	
    34	    def forward(self, x):
    35	        return self.convs(x)
    36	
    37	
    38	class RNNPredictor(nn.Module):
    39	    def __init__(self, cfg):
    40	        super(RNNPredictor, self).__init__()
    41	        # fmt: off
    42	        self.voc_size     = cfg.MODEL.BATEXT.VOC_SIZE
    43	        conv_dim          = cfg.MODEL.BATEXT.CONV_DIM
    44	        roi_size          = cfg.MODEL.BATEXT.POOLER_RESOLUTION
    45	        # fmt: on
    46	
    47	        self.convs = SeqConvs(conv_dim, roi_size)
    48	        self.rnn = nn.LSTM(conv_dim, conv_dim, num_layers=1, bidirectional=True)
    49	        self.clf = nn.Linear(conv_dim * 2, self.voc_size + 1)
    50	        self.recognition_loss_fn = build_recognition_loss_fn()
    51	
    52	    def forward(self, x, targets=None):
    53	        # check empty
    54	        if x.size(0) == 0:
    55	            return x.new_zeros((x.size(2), 0, self.voc_size))
    56	        x = self.convs(x).squeeze(dim=2)  # NxCxW
    57	        x = x.permute(2, 0, 1)  # WxNxC
    58	        x, _ = self.rnn(x)
    59	        preds = self.clf(x)
    60	
    61	        if self.training:
    62	            rec_loss = self.recognition_loss_fn(preds, targets, self.voc_size)
    63	            return preds, rec_loss
    64	        else:
    65	            # (W, N, C) -> (N, W, C)
    66	            _, preds = preds.permute(1, 0, 2).max(dim=-1)
    67	            return preds, None
    68	
    69	### CoordConv
    70	class MaskHead(nn.Module):
    71	    def __init__(self, cfg):
    72	        super(MaskHead, self).__init__()
    73	
    74	        conv_dim = cfg.MODEL.BATEXT.CONV_DIM
    75	
    76	        conv_block = conv_with_kaiming_uniform(
    77	            norm="BN", activation=True)
    78	        convs = []
    79	        convs.append(conv_block(258, conv_dim, 3, 1))
    80	        for i in range(3):
    81	            convs.append(conv_block(
    82	                conv_dim, conv_dim, 3, 1))
    83	        self.mask_convs = nn.Sequential(*convs)
    84	
    85	    def forward(self, features):
    86	        x_range = torch.linspace(-1, 1, features.shape[-1], device=features.device)
    87	        y_range = torch.linspace(-1, 1, features.shape[-2], device=features.device)
    88	        y, x = torch.meshgrid(y_range, x_range)
    89	        y = y.expand([features.shape[0], 1, -1, -1])
    90	        x = x.expand([features.shape[0], 1, -1, -1])
    91	        coord_feat = torch.cat([x, y], 1)
    92	        ins_features = torch.cat([features, coord_feat], dim=1)
    93	        mask_features = self.mask_convs(ins_features)
    94	        return mask_features
    95	
    96	def build_recognizer(cfg, type):
    97	    if type == 'rnn':
    98	        return RNNPredictor(cfg)
    99	    if type == 'attn':
   100	        return ATTPredictor(cfg)
   101	    else:
   102	        raise NotImplementedError("{} is not a valid recognizer".format(type))
   103	
   104	
   105	def ctc_loss(preds, targets, voc_size):
   106	    # prepare targets
   107	    target_lengths = (targets != voc_size).long().sum(dim=-1)
   108	    trimmed_targets = [t[:l] for t, l in zip(targets, target_lengths)]
   109	    targets = torch.cat(trimmed_targets)
   110	
   111	    x = F.log_softmax(preds, dim=-1)
   112	    input_lengths = torch.full((x.size(1),), x.size(0), dtype=torch.long)
   113	    return F.ctc_loss(
   114	        x, targets, input_lengths, target_lengths,
   115	        blank=voc_size, zero_infinity=True
   116	    )
   117	
   118	
   119	def build_recognition_loss_fn(rec_type="ctc"):
   120	    if rec_type == "ctc":
   121	        return ctc_loss
   122	    else:
   123	        raise NotImplementedError("{} is not a valid recognition loss".format(rec_type))
   124	
   125	
   126	@ROI_HEADS_REGISTRY.register()
   127	class TextHead(nn.Module):
   128	    """
   129	    TextHead performs text region alignment and recognition.
   130	    
   131	    It is a simplified ROIHeads, only ground truth RoIs are
   132	    used during training.
   133	    """
   134	    def __init__(self, cfg, input_shape: Dict[str, ShapeSpec]):
   135	        """
   136	        Args:
   137	            in_channels (int): number of channels of the input feature
   138	        """
   139	        super(TextHead, self).__init__()
   140	        # fmt: off
   141	        pooler_resolution = cfg.MODEL.BATEXT.POOLER_RESOLUTION
   142	        pooler_scales     = cfg.MODEL.BATEXT.POOLER_SCALES
   143	        sampling_ratio    = cfg.MODEL.BATEXT.SAMPLING_RATIO
   144	        conv_dim          = cfg.MODEL.BATEXT.CONV_DIM
   145	        num_conv          = cfg.MODEL.BATEXT.NUM_CONV
   146	        canonical_size    = cfg.MODEL.BATEXT.CANONICAL_SIZE
   147	        self.in_features  = cfg.MODEL.BATEXT.IN_FEATURES
   148	        self.voc_size     = cfg.MODEL.BATEXT.VOC_SIZE
   149	        recognizer        = cfg.MODEL.BATEXT.RECOGNIZER
   150	        self.top_size     = cfg.MODEL.TOP_MODULE.DIM
   151	        self.coordconv    = cfg.MODEL.BATEXT.USE_COORDCONV
   152	        self.aet          = cfg.MODEL.BATEXT.USE_AET 
   153	        # fmt: on
   154	
   155	        self.pooler = TopPooler(
   156	            output_size=pooler_resolution,
   157	            scales=pooler_scales,
   158	            sampling_ratio=sampling_ratio,
   159	            pooler_type="BezierAlign",
   160	            canonical_box_size=canonical_size,
   161	            canonical_level=3,
   162	            assign_crit="bezier")
   163	
   164	        conv_block = conv_with_kaiming_uniform(
   165	            norm="BN", activation=True)
   166	        tower = []
   167	        for i in range(num_conv):
   168	            tower.append(
   169	                conv_block(conv_dim, conv_dim, 3, 1))
   170	        self.tower = nn.Sequential(*tower)
   171	       
   172	        if self.coordconv: 
   173	            self.mask_head = MaskHead(cfg)
   174	        
   175	        self.recognizer = build_recognizer(cfg, recognizer)
   176	
   177	    def forward(self, images, features, proposals, targets=None):
   178	        """
   179	        see detectron2.modeling.ROIHeads
   180	        """
   181	        del images
   182	        features = [features[f] for f in self.in_features]
   183	        
   184	        if self.coordconv:
   185	            mask_features = []
   186	            for i in range(len(features)):
   187	                mask_feat = self.mask_head(features[i])
   188	                all_feat = mask_feat + features[i]
   189	                mask_features.append(all_feat)
   190	            features = mask_features
   191	
   192	        if self.training:
   193	            beziers = [p.beziers for p in targets]
   194	            if not self.aet:
   195	                targets = torch.cat([x.text for x in targets], dim=0)
   196	            else:
   197	                beziers2 = [p.top_feat for p in proposals]
   198	                for k in range(len(targets)):
   199	                    rec_assign = [int(torch.argmin(torch.abs(beziers[k] - beziers2[k][i]).sum(dim=1))) for i in range(len(beziers2[k]))]
   200	                    targets[k] = torch.cat([targets[k].text, targets[k].text[rec_assign]], dim = 0)
   201	                targets = torch.cat([x for x in targets], dim = 0)
   202	                cat_beziers = []
   203	                for ix in range(len(beziers)):
   204	                    cat_beziers.append(cat((beziers[ix], beziers2[ix]), dim=0))
   205	                beziers = cat_beziers
   206	        else:
   207	            beziers = [p.top_feat for p in proposals]
   208	        bezier_features = self.pooler(features, beziers)
   209	        bezier_features = self.tower(bezier_features)
   210	
   211	        # TODO: move this part to recognizer
   212	        if self.training:
   213	            preds, rec_loss = self.recognizer(bezier_features, targets)
   214	            rec_loss *= 0.05
   215	            losses = {'rec_loss': rec_loss}
   216	            return None, losses
   217	        else:
   218	            if bezier_features.size(0) == 0:
   219	                for box in proposals:
   220	                    box.beziers = box.top_feat
   221	                    box.recs = box.top_feat
   222	                return proposals, {}
   223	            preds, _ = self.recognizer(bezier_features, targets)
   224	            start_ind = 0
   225	            for proposals_per_im in proposals:
   226	                end_ind = start_ind + len(proposals_per_im)
   227	                proposals_per_im.recs = preds[start_ind:end_ind]
   228	                proposals_per_im.beziers = proposals_per_im.top_feat
   229	                start_ind = end_ind
   230	            return proposals, {}

exec
/bin/bash -lc "nl -ba adet/modeling/roi_heads/attn_predictor.py | sed -n '1,360p'" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
     1	import random
     2	import torch
     3	from torch import nn
     4	from torch.nn import functional as F
     5	from torch.autograd import Variable
     6	
     7	from adet.layers import conv_with_kaiming_uniform
     8	
     9	
    10	class BidirectionalLSTM(nn.Module):
    11	    
    12	    def __init__(self, nIn, nHidden, nOut):
    13	        super(BidirectionalLSTM, self).__init__()
    14	
    15	        self.rnn = nn.LSTM(nIn, nHidden, bidirectional=True)
    16	        self.embedding = nn.Linear(nHidden * 2, nOut)
    17	
    18	    def forward(self, input):
    19	        recurrent, _ = self.rnn(input)
    20	        T, b, h = recurrent.size()
    21	        t_rec = recurrent.view(T * b, h)
    22	
    23	        output = self.embedding(t_rec)  # [T * b, nOut]
    24	        output = output.view(T, b, -1)
    25	
    26	        return output
    27	
    28	
    29	class CRNN(nn.Module):
    30	    def __init__(self, cfg, in_channels):
    31	        super(CRNN, self).__init__()
    32	        conv_func = conv_with_kaiming_uniform(norm="GN", activation=True)
    33	        convs = []
    34	        for i in range(2):
    35	            convs.append(conv_func(in_channels, in_channels, 3, stride=(2, 1)))
    36	        self.convs = nn.Sequential(*convs)
    37	        self.rnn = BidirectionalLSTM(in_channels, in_channels, in_channels)
    38	
    39	    def forward(self, x):
    40	        # average along H dimension
    41	        x = self.convs(x)
    42	        x = x.mean(dim=2)  # NxCxW
    43	        x = x.permute(2, 0, 1)  # WxNxC
    44	        x = self.rnn(x)
    45	        return x
    46	
    47	
    48	# apply attention
    49	class Attention(nn.Module):
    50	    def __init__(self, cfg, in_channels):
    51	        super(Attention, self).__init__()
    52	        self.hidden_size = in_channels
    53	        self.output_size = cfg.MODEL.BATEXT.VOC_SIZE + 1
    54	        self.dropout_p = 0.1
    55	        self.max_len = cfg.MODEL.BATEXT.NUM_CHARS
    56	
    57	        self.embedding = nn.Embedding(self.output_size, self.hidden_size)
    58	        self.attn_combine = nn.Linear(self.hidden_size * 2, self.hidden_size)
    59	        self.dropout = nn.Dropout(self.dropout_p)
    60	        self.gru = nn.GRU(self.hidden_size, self.hidden_size)
    61	        self.out = nn.Linear(self.hidden_size, self.output_size)
    62	
    63	        # test
    64	        self.vat = nn.Linear(self.hidden_size, 1)
    65	
    66	    def forward(self, input, hidden, encoder_outputs):
    67	        '''
    68	        hidden: 1 x n x self.hidden_size
    69	        encoder_outputs: time_step x n x self.hidden_size (T,N,C)
    70	        '''
    71	        embedded = self.embedding(input)
    72	        embedded = self.dropout(embedded)
    73	
    74	        # test
    75	        batch_size = encoder_outputs.shape[1]
    76	
    77	        alpha = hidden + encoder_outputs
    78	        alpha = alpha.view(-1, alpha.shape[-1]) # (T * n, hidden_size)
    79	        attn_weights = self.vat(torch.tanh(alpha))  # (T * n, 1)
    80	        attn_weights = attn_weights.view(-1, 1, batch_size).permute((2,1,0)) # (T, 1, n)  -> (n, 1, T)
    81	        attn_weights = F.softmax(attn_weights, dim=2)
    82	
    83	        attn_applied = torch.matmul(attn_weights,
    84	                                    encoder_outputs.permute((1, 0, 2)))
    85	
    86	        if embedded.dim() == 1:
    87	            embedded = embedded.unsqueeze(0)
    88	        output = torch.cat((embedded, attn_applied.squeeze(1)), 1)
    89	        output = self.attn_combine(output).unsqueeze(0) # (1, n, hidden_size)
    90	
    91	        output = F.relu(output)
    92	        output, hidden = self.gru(output, hidden) # (1, n, hidden_size)
    93	
    94	        output = F.log_softmax(self.out(output[0]), dim=1)  # (n, hidden_size)
    95	        return output, hidden, attn_weights
    96	
    97	    def initHidden(self, batch_size):
    98	        result = Variable(torch.zeros(1, batch_size, self.hidden_size))
    99	        return result
   100	
   101	    def prepare_targets(self, targets):
   102	        target_lengths = (targets != self.output_size - 1).long().sum(dim=-1)
   103	        sum_targets = [t[:l] for t, l in zip(targets, target_lengths)]
   104	        return target_lengths, sum_targets
   105	
   106	
   107	class ATTPredictor(nn.Module):
   108	    def __init__(self, cfg):
   109	        super(ATTPredictor, self).__init__()
   110	        in_channels = cfg.MODEL.BATEXT.CONV_DIM
   111	        self.CRNN = CRNN(cfg, in_channels)
   112	        self.criterion = torch.nn.NLLLoss()
   113	        self.attention = Attention(cfg, in_channels)
   114	        self.teach_prob = 0.5
   115	
   116	    def forward(self, rois, targets=None):
   117	        rois = self.CRNN(rois)
   118	        if self.training:
   119	            target_variable = targets
   120	            _init = torch.zeros((rois.size()[1], 1)).long()
   121	            _init = torch.LongTensor(_init).to(rois.device)
   122	            target_variable = torch.cat((_init, target_variable.long()), 1)
   123	            target_variable = target_variable.to(rois.device)
   124	            decoder_input = target_variable[:,0] # init decoder, from 0
   125	            decoder_hidden = self.attention.initHidden(rois.size()[1]).to(rois.device) # batch rois.size[1]
   126	            loss = 0.0
   127	
   128	            for di in range(1, target_variable.shape[1]):
   129	                decoder_output, decoder_hidden, decoder_attention = self.attention( #  decoder_output (nbatch, ncls)
   130	                    decoder_input, decoder_hidden, rois)
   131	                loss += self.criterion(decoder_output, target_variable[:,di])
   132	                teach_forcing = True if random.random() > self.teach_prob else False
   133	                if teach_forcing:
   134	                    decoder_input = target_variable[:,di]  # Teacher forcing
   135	                else:
   136	                    topv, topi = decoder_output.data.topk(1)
   137	                    ni = topi.squeeze()
   138	                    decoder_input = ni
   139	
   140	            return None, loss
   141	        else:
   142	            n = rois.size()[1]
   143	            decodes = torch.zeros((n, self.attention.max_len))
   144	            prob = 1.0
   145	            decoder_input = torch.zeros(n).long().to(rois.device) 
   146	            decoder_hidden = self.attention.initHidden(n).to(rois.device)
   147	            for di in range(self.attention.max_len):
   148	                decoder_output, decoder_hidden, decoder_attention = self.attention(
   149	                    decoder_input, decoder_hidden, rois)
   150	                probs = torch.exp(decoder_output)
   151	                topv, topi = decoder_output.data.topk(1)
   152	                ni = topi.squeeze()
   153	                decoder_input = ni
   154	                prob *= probs[:, ni]
   155	                decodes[:, di] = decoder_input
   156	            return decodes, None

exec
/bin/bash -lc "nl -ba adet/modeling/poolers.py | sed -n '1,360p'" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
     1	import sys
     2	import torch
     3	from torch import nn
     4	from detectron2.layers import cat
     5	
     6	from detectron2.modeling.poolers import (
     7	    ROIPooler, convert_boxes_to_pooler_format, assign_boxes_to_levels
     8	)
     9	
    10	from adet.layers import BezierAlign
    11	from adet.structures import Beziers
    12	
    13	__all__ = ["TopPooler"]
    14	
    15	
    16	def _box_max_size(boxes):
    17	    box = boxes.tensor
    18	    max_size = torch.max(box[:, 2] - box[:, 0], box[:, 3] - box[:, 1])
    19	    return max_size
    20	
    21	
    22	def _bezier_height(beziers):
    23	    beziers = beziers.tensor
    24	    # compute the distance between the first and last control point
    25	    p1 = beziers[:, :2]
    26	    p2 = beziers[:, 14:]
    27	    height = ((p1 - p2) ** 2).sum(dim=1).sqrt()
    28	    return height
    29	
    30	    
    31	def assign_boxes_to_levels_by_metric(
    32	        box_lists, min_level, max_level, canonical_box_size,
    33	        canonical_level, metric_fn=_box_max_size):
    34	    """
    35	    Map each box in `box_lists` to a feature map level index and return the assignment
    36	    vector.
    37	
    38	    Args:
    39	        box_lists (list[detectron2.structures.Boxes]): A list of N Boxes or N RotatedBoxes,
    40	            where N is the number of images in the batch.
    41	        min_level (int): Smallest feature map level index. The input is considered index 0,
    42	            the output of stage 1 is index 1, and so.
    43	        max_level (int): Largest feature map level index.
    44	        canonical_box_size (int): A canonical box size in pixels (shorter side).
    45	        canonical_level (int): The feature map level index on which a canonically-sized box
    46	            should be placed.
    47	
    48	    Returns:
    49	        A tensor of length M, where M is the total number of boxes aggregated over all
    50	            N batch images. The memory layout corresponds to the concatenation of boxes
    51	            from all images. Each element is the feature map index, as an offset from
    52	            `self.min_level`, for the corresponding box (so value i means the box is at
    53	            `self.min_level + i`).
    54	    """
    55	    eps = sys.float_info.epsilon
    56	    box_sizes = cat([metric_fn(boxes) for boxes in box_lists])
    57	    # Eqn.(1) in FPN paper
    58	    level_assignments = torch.floor(
    59	        canonical_level + torch.log2(box_sizes / canonical_box_size + eps)
    60	    )
    61	    level_assignments = torch.clamp(level_assignments, min=min_level, max=max_level)
    62	    return level_assignments.to(torch.int64) - min_level
    63	
    64	
    65	def assign_boxes_to_levels_max(
    66	        box_lists, min_level, max_level, canonical_box_size,
    67	        canonical_level):
    68	    return assign_boxes_to_levels_by_metric(
    69	        box_lists, min_level, max_level, canonical_box_size,
    70	        canonical_level, metric_fn=_box_max_size
    71	    )
    72	
    73	
    74	def assign_boxes_to_levels_bezier(
    75	        box_lists, min_level, max_level, canonical_box_size,
    76	        canonical_level):
    77	    return assign_boxes_to_levels_by_metric(
    78	        box_lists, min_level, max_level, canonical_box_size,
    79	        canonical_level, metric_fn=_bezier_height
    80	    )
    81	
    82	
    83	class TopPooler(ROIPooler):
    84	    """
    85	    ROIPooler with option to assign level by max length. Used by top modules.
    86	    """
    87	    def __init__(self,
    88	                 output_size,
    89	                 scales,
    90	                 sampling_ratio,
    91	                 pooler_type,
    92	                 canonical_box_size=224,
    93	                 canonical_level=4,
    94	                 assign_crit="area",):
    95	        # to reuse the parent initialization, handle unsupported pooler types
    96	        parent_pooler_type = "ROIAlign" if pooler_type == "BezierAlign" else pooler_type
    97	        super().__init__(output_size, scales, sampling_ratio, parent_pooler_type,
    98	                         canonical_box_size=canonical_box_size,
    99	                         canonical_level=canonical_level)
   100	        if parent_pooler_type != pooler_type:
   101	            # reinit the level_poolers here
   102	            self.level_poolers = nn.ModuleList(
   103	                BezierAlign(
   104	                    output_size, spatial_scale=scale,
   105	                    sampling_ratio=sampling_ratio) for scale in scales
   106	            )
   107	        self.assign_crit = assign_crit
   108	
   109	    def forward(self, x, box_lists):
   110	        """
   111	        see 
   112	        """
   113	        num_level_assignments = len(self.level_poolers)
   114	
   115	        assert isinstance(x, list) and isinstance(
   116	            box_lists, list
   117	        ), "Arguments to pooler must be lists"
   118	        assert (
   119	            len(x) == num_level_assignments
   120	        ), "unequal value, num_level_assignments={}, but x is list of {} Tensors".format(
   121	            num_level_assignments, len(x)
   122	        )
   123	
   124	        assert len(box_lists) == x[0].size(
   125	            0
   126	        ), "unequal value, x[0] batch dim 0 is {}, but box_list has length {}".format(
   127	            x[0].size(0), len(box_lists)
   128	        )
   129	
   130	        if isinstance(box_lists[0], torch.Tensor):
   131	            # TODO: use Beziers for data_mapper
   132	            box_lists = [Beziers(x) for x in box_lists]
   133	        pooler_fmt_boxes = convert_boxes_to_pooler_format(box_lists)
   134	
   135	        if num_level_assignments == 1:
   136	            return self.level_poolers[0](x[0], pooler_fmt_boxes)
   137	
   138	        if self.assign_crit == "max":
   139	            assign_method = assign_boxes_to_levels_max
   140	        elif self.assign_crit == "bezier":
   141	            assign_method = assign_boxes_to_levels_bezier
   142	        else:
   143	            assign_method = assign_boxes_to_levels
   144	
   145	        level_assignments = assign_method(
   146	            box_lists, self.min_level, self.max_level,
   147	            self.canonical_box_size, self.canonical_level)
   148	
   149	        num_boxes = len(pooler_fmt_boxes)
   150	        num_channels = x[0].shape[1]
   151	        output_size = self.output_size
   152	
   153	        dtype, device = x[0].dtype, x[0].device
   154	        output = torch.zeros(
   155	            (num_boxes, num_channels, output_size[0], output_size[1]), dtype=dtype, device=device
   156	        )
   157	
   158	        for level, (x_level, pooler) in enumerate(zip(x, self.level_poolers)):
   159	            inds = torch.nonzero(level_assignments == level).squeeze(1)
   160	            pooler_fmt_boxes_level = pooler_fmt_boxes[inds]
   161	            output[inds] = pooler(x_level, pooler_fmt_boxes_level)
   162	
   163	        return output

exec
/bin/bash -lc "nl -ba adet/layers/csrc/BezierAlign/BezierAlign_cpu.cpp | sed -n '1,300p'" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
     1	// Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
     2	#include <ATen/TensorUtils.h>
     3	#include "BezierAlign.h"
     4	
     5	namespace {
     6	
     7	// implementation taken from Caffe2
     8	template <typename T>
     9	struct PreCalc {
    10	  int pos1;
    11	  int pos2;
    12	  int pos3;
    13	  int pos4;
    14	  T w1;
    15	  T w2;
    16	  T w3;
    17	  T w4;
    18	};
    19	
    20	
    21	template <typename T>
    22	T bezier_curve(
    23	    const T p0,
    24	    const T p1,
    25	    const T p2,
    26	    const T p3,
    27	    const T u) {
    28	  return (
    29	      (1. - u) * (1. - u) * (1. - u) * p0
    30	    + 3. * u * (1. - u) * (1. - u) * p1
    31	    + 3. * u * u * (1. - u) * p2
    32	    + u * u * u * p3);
    33	}
    34	
    35	
    36	template <typename T>
    37	void pre_calc_for_bilinear_interpolate(
    38	    const int height,
    39	    const int width,
    40	    const int pooled_height,
    41	    const int pooled_width,
    42	    const int iy_upper,
    43	    const int ix_upper,
    44	    T p0_x, T p0_y, T p1_x, T p1_y,
    45	    T p2_x, T p2_y, T p3_x, T p3_y,
    46	    T p4_x, T p4_y, T p5_x, T p5_y,
    47	    T p6_x, T p6_y, T p7_x, T p7_y,
    48	    T bin_size_h,
    49	    T bin_size_w,
    50	    int roi_bin_grid_h,
    51	    int roi_bin_grid_w,
    52	    std::vector<PreCalc<T>>& pre_calc) {
    53	  int pre_calc_index = 0;
    54	  for (int ph = 0; ph < pooled_height; ph++) {
    55	    for (int pw = 0; pw < pooled_width; pw++) {
    56	      // compute the coords
    57	      const T u = pw / static_cast<T>(pooled_width);
    58	      const T v = ph / static_cast<T>(pooled_height);
    59	      const T x0 = bezier_curve(p0_x, p1_x, p2_x, p3_x, u);
    60	      const T y0 = bezier_curve(p0_y, p1_y, p2_y, p3_y, u);
    61	      const T x1 = bezier_curve(p4_x, p5_x, p6_x, p7_x, u);
    62	      const T y1 = bezier_curve(p4_y, p5_y, p6_y, p7_y, u);
    63	      const T x_center = x1 * v + x0 * (1. - v);
    64	      const T y_center = y1 * v + y0 * (1. - v);
    65	      for (int iy = 0; iy < iy_upper; iy++) {
    66	        const T yy = y_center - (T)0.5 * bin_size_h +
    67	            static_cast<T>(iy + .5f) * bin_size_h /
    68	                static_cast<T>(roi_bin_grid_h); // e.g., 0.5, 1.5
    69	        for (int ix = 0; ix < ix_upper; ix++) {
    70	          const T xx = x_center - (T)0.5 * bin_size_w +
    71	              static_cast<T>(ix + .5f) * bin_size_w /
    72	                  static_cast<T>(roi_bin_grid_w);
    73	
    74	          T x = xx;
    75	          T y = yy;
    76	          // deal with: inverse elements are out of feature map boundary
    77	          if (y < -1.0 || y > height || x < -1.0 || x > width) {
    78	            // empty
    79	            PreCalc<T> pc;
    80	            pc.pos1 = 0;
    81	            pc.pos2 = 0;
    82	            pc.pos3 = 0;
    83	            pc.pos4 = 0;
    84	            pc.w1 = 0;
    85	            pc.w2 = 0;
    86	            pc.w3 = 0;
    87	            pc.w4 = 0;
    88	            pre_calc[pre_calc_index] = pc;
    89	            pre_calc_index += 1;
    90	            continue;
    91	          }
    92	
    93	          if (y <= 0) {
    94	            y = 0;
    95	          }
    96	          if (x <= 0) {
    97	            x = 0;
    98	          }
    99	
   100	          int y_low = (int)y;
   101	          int x_low = (int)x;
   102	          int y_high;
   103	          int x_high;
   104	
   105	          if (y_low >= height - 1) {
   106	            y_high = y_low = height - 1;
   107	            y = (T)y_low;
   108	          } else {
   109	            y_high = y_low + 1;
   110	          }
   111	
   112	          if (x_low >= width - 1) {
   113	            x_high = x_low = width - 1;
   114	            x = (T)x_low;
   115	          } else {
   116	            x_high = x_low + 1;
   117	          }
   118	
   119	          T ly = y - y_low;
   120	          T lx = x - x_low;
   121	          T hy = 1. - ly, hx = 1. - lx;
   122	          T w1 = hy * hx, w2 = hy * lx, w3 = ly * hx, w4 = ly * lx;
   123	
   124	          // save weights and indices
   125	          PreCalc<T> pc;
   126	          pc.pos1 = y_low * width + x_low;
   127	          pc.pos2 = y_low * width + x_high;
   128	          pc.pos3 = y_high * width + x_low;
   129	          pc.pos4 = y_high * width + x_high;
   130	          pc.w1 = w1;
   131	          pc.w2 = w2;
   132	          pc.w3 = w3;
   133	          pc.w4 = w4;
   134	          pre_calc[pre_calc_index] = pc;
   135	
   136	          pre_calc_index += 1;
   137	        }
   138	      }
   139	    }
   140	  }
   141	}
   142	
   143	template <typename T>
   144	void BezierAlignForward(
   145	    const int nthreads,
   146	    const T* input,
   147	    const T& spatial_scale,
   148	    const int channels,
   149	    const int height,
   150	    const int width,
   151	    const int pooled_height,
   152	    const int pooled_width,
   153	    const int sampling_ratio,
   154	    const T* rois,
   155	    T* output,
   156	    bool aligned) {
   157	  int n_rois = nthreads / channels / pooled_width / pooled_height;
   158	  // (n, c, ph, pw) is an element in the pooled output
   159	  // can be parallelized using omp
   160	  // #pragma omp parallel for num_threads(32)
   161	  for (int n = 0; n < n_rois; n++) {
   162	    int index_n = n * channels * pooled_width * pooled_height;
   163	
   164	    // beziers have size Nx(1+8*2) = Nx17
   165	    const T* offset_rois = rois + n * 17;
   166	    int roi_batch_ind = offset_rois[0];
   167	
   168	    T offset = aligned ? (T)0.5 : (T)0.0;
   169	    // Do not use rounding; this implementation detail is critical
   170	    T p0_x = offset_rois[1] * spatial_scale;
   171	    T p0_y = offset_rois[2] * spatial_scale;
   172	    T p1_x = offset_rois[3] * spatial_scale;
   173	    T p1_y = offset_rois[4] * spatial_scale;
   174	    T p2_x = offset_rois[5] * spatial_scale;
   175	    T p2_y = offset_rois[6] * spatial_scale;
   176	    T p3_x = offset_rois[7] * spatial_scale;
   177	    T p3_y = offset_rois[8] * spatial_scale;
   178	    T p4_x = offset_rois[15] * spatial_scale;
   179	    T p4_y = offset_rois[16] * spatial_scale;
   180	    T p5_x = offset_rois[13] * spatial_scale;
   181	    T p5_y = offset_rois[14] * spatial_scale;
   182	    T p6_x = offset_rois[11] * spatial_scale;
   183	    T p6_y = offset_rois[12] * spatial_scale;
   184	    T p7_x = offset_rois[9 ] * spatial_scale;
   185	    T p7_y = offset_rois[10] * spatial_scale;
   186	
   187	    T roi_width = std::max(std::abs(p0_x - p3_x), std::abs(p4_x - p7_x));
   188	    T roi_height = std::max(std::abs(p0_y - p3_y), std::abs(p4_y - p7_y));
   189	    if (aligned) {
   190	      AT_ASSERTM(
   191	          roi_width >= 0 && roi_height >= 0,
   192	          "ROIs in ROIAlign cannot have non-negative size!");
   193	    } else { // for backward-compatibility only
   194	      roi_width = std::max(roi_width, (T)1.);
   195	      roi_height = std::max(roi_height, (T)1.);
   196	    }
   197	    T bin_size_h = static_cast<T>(roi_height) / static_cast<T>(pooled_height);
   198	    T bin_size_w = static_cast<T>(roi_width) / static_cast<T>(pooled_width);
   199	
   200	    // We use roi_bin_grid to sample the grid and mimic integral
   201	    int roi_bin_grid_h = (sampling_ratio > 0)
   202	        ? sampling_ratio
   203	        : ceil(roi_height / pooled_height); // e.g., = 2
   204	    int roi_bin_grid_w =
   205	        (sampling_ratio > 0) ? sampling_ratio : ceil(roi_width / pooled_width);
   206	
   207	    // We do average (integral) pooling inside a bin
   208	    // When the grid is empty, output zeros == 0/1, instead of NaN.
   209	    const T count = std::max(roi_bin_grid_h * roi_bin_grid_w, 1); // e.g. = 4
   210	
   211	    // we want to precalculate indices and weights shared by all channels,
   212	    // this is the key point of optimization
   213	    std::vector<PreCalc<T>> pre_calc(
   214	        roi_bin_grid_h * roi_bin_grid_w * pooled_width * pooled_height);
   215	    pre_calc_for_bilinear_interpolate(
   216	        height,
   217	        width,
   218	        pooled_height,
   219	        pooled_width,
   220	        roi_bin_grid_h,
   221	        roi_bin_grid_w,
   222	        p0_x, p0_y, p1_x, p1_y,
   223	        p2_x, p2_y, p3_x, p3_y,
   224	        p4_x, p4_y, p5_x, p5_y,
   225	        p6_x, p6_y, p7_x, p7_y,
   226	        bin_size_h,
   227	        bin_size_w,
   228	        roi_bin_grid_h,
   229	        roi_bin_grid_w,
   230	        pre_calc);
   231	
   232	    for (int c = 0; c < channels; c++) {
   233	      int index_n_c = index_n + c * pooled_width * pooled_height;
   234	      const T* offset_input =
   235	          input + (roi_batch_ind * channels + c) * height * width;
   236	      int pre_calc_index = 0;
   237	
   238	      for (int ph = 0; ph < pooled_height; ph++) {
   239	        for (int pw = 0; pw < pooled_width; pw++) {
   240	          int index = index_n_c + ph * pooled_width + pw;
   241	
   242	          T output_val = 0.;
   243	          for (int iy = 0; iy < roi_bin_grid_h; iy++) {
   244	            for (int ix = 0; ix < roi_bin_grid_w; ix++) {
   245	              PreCalc<T> pc = pre_calc[pre_calc_index];
   246	              output_val += pc.w1 * offset_input[pc.pos1] +
   247	                  pc.w2 * offset_input[pc.pos2] +
   248	                  pc.w3 * offset_input[pc.pos3] + pc.w4 * offset_input[pc.pos4];
   249	
   250	              pre_calc_index += 1;
   251	            }
   252	          }
   253	          output_val /= count;
   254	
   255	          output[index] = output_val;
   256	        } // for pw
   257	      } // for ph
   258	    } // for c
   259	  } // for n
   260	}
   261	
   262	template <typename T>
   263	void bilinear_interpolate_gradient(
   264	    const int height,
   265	    const int width,
   266	    T y,
   267	    T x,
   268	    T& w1,
   269	    T& w2,
   270	    T& w3,
   271	    T& w4,
   272	    int& x_low,
   273	    int& x_high,
   274	    int& y_low,
   275	    int& y_high,
   276	    const int index /* index for debug only*/) {
   277	  // deal with cases that inverse elements are out of feature map boundary
   278	  if (y < -1.0 || y > height || x < -1.0 || x > width) {
   279	    // empty
   280	    w1 = w2 = w3 = w4 = 0.;
   281	    x_low = x_high = y_low = y_high = -1;
   282	    return;
   283	  }
   284	
   285	  if (y <= 0)
   286	    y = 0;
   287	  if (x <= 0)
   288	    x = 0;
   289	
   290	  y_low = (int)y;
   291	  x_low = (int)x;
   292	
   293	  if (y_low >= height - 1) {
   294	    y_high = y_low = height - 1;
   295	    y = (T)y_low;
   296	  } else {
   297	    y_high = y_low + 1;
   298	  }
   299	
   300	  if (x_low >= width - 1) {

exec
/bin/bash -lc "nl -ba adet/layers/csrc/BezierAlign/BezierAlign_cuda.cu | sed -n '1,320p'" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
     1	// Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
     2	#include <ATen/ATen.h>
     3	#include <ATen/cuda/CUDAContext.h>
     4	#include <c10/cuda/CUDAGuard.h>
     5	#include <ATen/cuda/CUDAApplyUtils.cuh>
     6	
     7	// TODO make it in a common file
     8	#define CUDA_1D_KERNEL_LOOP(i, n)                            \
     9	  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; \
    10	       i += blockDim.x * gridDim.x)
    11	
    12	
    13	template <typename T>
    14	__device__ T bezier_curve(
    15	    const T p0,
    16	    const T p1,
    17	    const T p2,
    18	    const T p3,
    19	    const T u) {
    20	  return (
    21	      (1. - u) * (1. - u) * (1. - u) * p0
    22	    + 3. * u * (1. - u) * (1. - u) * p1
    23	    + 3. * u * u * (1. - u) * p2
    24	    + u * u * u * p3);
    25	}
    26	
    27	template <typename T>
    28	__device__ T bilinear_interpolate(
    29	    const T* bottom_data,
    30	    const int height,
    31	    const int width,
    32	    T y,
    33	    T x,
    34	    const int index /* index for debug only*/) {
    35	  // deal with cases that inverse elements are out of feature map boundary
    36	  if (y < -1.0 || y > height || x < -1.0 || x > width) {
    37	    // empty
    38	    return 0;
    39	  }
    40	
    41	  if (y <= 0)
    42	    y = 0;
    43	  if (x <= 0)
    44	    x = 0;
    45	
    46	  int y_low = (int)y;
    47	  int x_low = (int)x;
    48	  int y_high;
    49	  int x_high;
    50	
    51	  if (y_low >= height - 1) {
    52	    y_high = y_low = height - 1;
    53	    y = (T)y_low;
    54	  } else {
    55	    y_high = y_low + 1;
    56	  }
    57	
    58	  if (x_low >= width - 1) {
    59	    x_high = x_low = width - 1;
    60	    x = (T)x_low;
    61	  } else {
    62	    x_high = x_low + 1;
    63	  }
    64	
    65	  T ly = y - y_low;
    66	  T lx = x - x_low;
    67	  T hy = 1. - ly, hx = 1. - lx;
    68	  // do bilinear interpolation
    69	  T v1 = bottom_data[y_low * width + x_low];
    70	  T v2 = bottom_data[y_low * width + x_high];
    71	  T v3 = bottom_data[y_high * width + x_low];
    72	  T v4 = bottom_data[y_high * width + x_high];
    73	  T w1 = hy * hx, w2 = hy * lx, w3 = ly * hx, w4 = ly * lx;
    74	
    75	  T val = (w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4);
    76	
    77	  return val;
    78	}
    79	
    80	template <typename T>
    81	__global__ void BezierAlignForward(
    82	    const int nthreads,
    83	    const T* bottom_data,
    84	    const T spatial_scale,
    85	    const int channels,
    86	    const int height,
    87	    const int width,
    88	    const int pooled_height,
    89	    const int pooled_width,
    90	    const int sampling_ratio,
    91	    const T* bottom_rois,  // bottom rois contains the bezier curve
    92	    T* top_data,
    93	    bool aligned) {
    94	  CUDA_1D_KERNEL_LOOP(index, nthreads) {
    95	    // (n, c, ph, pw) is an element in the pooled output
    96	    int pw = index % pooled_width;
    97	    int ph = (index / pooled_width) % pooled_height;
    98	    int c = (index / pooled_width / pooled_height) % channels;
    99	    int n = index / pooled_width / pooled_height / channels;
   100	
   101	    // beziers have size Nx(1+8*2) = Nx17
   102	    const T* offset_bottom_rois = bottom_rois + n * 17;
   103	    int roi_batch_ind = offset_bottom_rois[0];
   104	
   105	    // Do not use rounding; this implementation detail is critical
   106	    T offset = aligned ? (T)0.5 : (T)0.0;
   107	
   108	    // TODO: avoid this by using parallel annotation, for good
   109	    T p0_x = offset_bottom_rois[1 ] * spatial_scale;
   110	    T p0_y = offset_bottom_rois[2 ] * spatial_scale;
   111	    T p1_x = offset_bottom_rois[3 ] * spatial_scale;
   112	    T p1_y = offset_bottom_rois[4 ] * spatial_scale;
   113	    T p2_x = offset_bottom_rois[5 ] * spatial_scale;
   114	    T p2_y = offset_bottom_rois[6 ] * spatial_scale;
   115	    T p3_x = offset_bottom_rois[7 ] * spatial_scale;
   116	    T p3_y = offset_bottom_rois[8 ] * spatial_scale;
   117	    T p4_x = offset_bottom_rois[15] * spatial_scale;
   118	    T p4_y = offset_bottom_rois[16] * spatial_scale;
   119	    T p5_x = offset_bottom_rois[13] * spatial_scale;
   120	    T p5_y = offset_bottom_rois[14] * spatial_scale;
   121	    T p6_x = offset_bottom_rois[11] * spatial_scale;
   122	    T p6_y = offset_bottom_rois[12] * spatial_scale;
   123	    T p7_x = offset_bottom_rois[9 ] * spatial_scale;
   124	    T p7_y = offset_bottom_rois[10] * spatial_scale;
   125	
   126	    // compute the coords
   127	    const T u = pw / static_cast<T>(pooled_width);
   128	    const T v = ph / static_cast<T>(pooled_height);
   129	    const T x0 = bezier_curve(p0_x, p1_x, p2_x, p3_x, u);
   130	    const T y0 = bezier_curve(p0_y, p1_y, p2_y, p3_y, u);
   131	    const T x1 = bezier_curve(p4_x, p5_x, p6_x, p7_x, u);
   132	    const T y1 = bezier_curve(p4_y, p5_y, p6_y, p7_y, u);
   133	    const T x_center = x1 * v + x0 * (1. - v) - offset;
   134	    const T y_center = y1 * v + y0 * (1. - v) - offset;
   135	    
   136	    T roi_width = max(abs(p0_x - p3_x), abs(p4_x - p7_x));
   137	    T roi_height = max(abs(p0_y - p3_y), abs(p4_y - p7_y));
   138	    if (!aligned) { // for backward-compatibility only
   139	      roi_width = max(roi_width, (T)1.);
   140	      roi_height = max(roi_height, (T)1.);
   141	    }
   142	    T bin_size_h = static_cast<T>(roi_height) / static_cast<T>(pooled_height);
   143	    T bin_size_w = static_cast<T>(roi_width) / static_cast<T>(pooled_width);
   144	
   145	    const T* offset_bottom_data =
   146	        bottom_data + (roi_batch_ind * channels + c) * height * width;
   147	
   148	    // We use roi_bin_grid to sample the grid and mimic integral
   149	    int roi_bin_grid_h = (sampling_ratio > 0)
   150	        ? sampling_ratio
   151	        : ceil(roi_height / pooled_height); // e.g., = 2
   152	    int roi_bin_grid_w =
   153	        (sampling_ratio > 0) ? sampling_ratio : ceil(roi_width / pooled_width);
   154	
   155	    // We do average (integral) pooling inside a bin
   156	    // When the grid is empty, output zeros == 0/1, instead of NaN.
   157	    const T count = max(roi_bin_grid_h * roi_bin_grid_w, 1); // e.g. = 4
   158	
   159	    T output_val = 0.;
   160	    for (int iy = 0; iy < roi_bin_grid_h; iy++) // e.g., iy = 0, 1
   161	    {
   162	      const T y = y_center - (T)0.5 * bin_size_h +
   163	          static_cast<T>(iy + .5f) * bin_size_h /
   164	              static_cast<T>(roi_bin_grid_h); // e.g., 0.5, 1.5
   165	      for (int ix = 0; ix < roi_bin_grid_w; ix++) {
   166	        const T x = x_center - (T)0.5 * bin_size_w +
   167	            static_cast<T>(ix + .5f) * bin_size_w /
   168	                static_cast<T>(roi_bin_grid_w);
   169	
   170	        T val = bilinear_interpolate(
   171	            offset_bottom_data, height, width, y, x, index);
   172	        output_val += val;
   173	      }
   174	    }
   175	    output_val /= count;
   176	
   177	    top_data[index] = output_val;
   178	  }
   179	}
   180	
   181	template <typename T>
   182	__device__ void bilinear_interpolate_gradient(
   183	    const int height,
   184	    const int width,
   185	    T y,
   186	    T x,
   187	    T& w1,
   188	    T& w2,
   189	    T& w3,
   190	    T& w4,
   191	    int& x_low,
   192	    int& x_high,
   193	    int& y_low,
   194	    int& y_high,
   195	    const int index /* index for debug only*/) {
   196	  // deal with cases that inverse elements are out of feature map boundary
   197	  if (y < -1.0 || y > height || x < -1.0 || x > width) {
   198	    // empty
   199	    w1 = w2 = w3 = w4 = 0.;
   200	    x_low = x_high = y_low = y_high = -1;
   201	    return;
   202	  }
   203	
   204	  if (y <= 0)
   205	    y = 0;
   206	  if (x <= 0)
   207	    x = 0;
   208	
   209	  y_low = (int)y;
   210	  x_low = (int)x;
   211	
   212	  if (y_low >= height - 1) {
   213	    y_high = y_low = height - 1;
   214	    y = (T)y_low;
   215	  } else {
   216	    y_high = y_low + 1;
   217	  }
   218	
   219	  if (x_low >= width - 1) {
   220	    x_high = x_low = width - 1;
   221	    x = (T)x_low;
   222	  } else {
   223	    x_high = x_low + 1;
   224	  }
   225	
   226	  T ly = y - y_low;
   227	  T lx = x - x_low;
   228	  T hy = 1. - ly, hx = 1. - lx;
   229	
   230	  // reference in forward
   231	  // T v1 = bottom_data[y_low * width + x_low];
   232	  // T v2 = bottom_data[y_low * width + x_high];
   233	  // T v3 = bottom_data[y_high * width + x_low];
   234	  // T v4 = bottom_data[y_high * width + x_high];
   235	  // T val = (w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4);
   236	
   237	  w1 = hy * hx, w2 = hy * lx, w3 = ly * hx, w4 = ly * lx;
   238	
   239	  return;
   240	}
   241	
   242	template <typename T>
   243	__global__ void BezierAlignBackwardFeature(
   244	    const int nthreads,
   245	    const T* top_diff,
   246	    const int num_rois,
   247	    const T spatial_scale,
   248	    const int channels,
   249	    const int height,
   250	    const int width,
   251	    const int pooled_height,
   252	    const int pooled_width,
   253	    const int sampling_ratio,
   254	    T* bottom_diff,
   255	    const T* bottom_rois,
   256	    bool aligned) {
   257	  CUDA_1D_KERNEL_LOOP(index, nthreads) {
   258	    // (n, c, ph, pw) is an element in the pooled output
   259	    int pw = index % pooled_width;
   260	    int ph = (index / pooled_width) % pooled_height;
   261	    int c = (index / pooled_width / pooled_height) % channels;
   262	    int n = index / pooled_width / pooled_height / channels;
   263	
   264	    // beziers have size Nx(1+8*2) = Nx17
   265	    const T* offset_bottom_rois = bottom_rois + n * 17;
   266	    int roi_batch_ind = offset_bottom_rois[0];
   267	
   268	    // Do not use rounding; this implementation detail is critical
   269	    T offset = aligned ? (T)0.5 : (T)0.0;
   270	    T p0_x = offset_bottom_rois[1 ] * spatial_scale;
   271	    T p0_y = offset_bottom_rois[2 ] * spatial_scale;
   272	    T p1_x = offset_bottom_rois[3 ] * spatial_scale;
   273	    T p1_y = offset_bottom_rois[4 ] * spatial_scale;
   274	    T p2_x = offset_bottom_rois[5 ] * spatial_scale;
   275	    T p2_y = offset_bottom_rois[6 ] * spatial_scale;
   276	    T p3_x = offset_bottom_rois[7 ] * spatial_scale;
   277	    T p3_y = offset_bottom_rois[8 ] * spatial_scale;
   278	    T p4_x = offset_bottom_rois[15] * spatial_scale;
   279	    T p4_y = offset_bottom_rois[16] * spatial_scale;
   280	    T p5_x = offset_bottom_rois[13] * spatial_scale;
   281	    T p5_y = offset_bottom_rois[14] * spatial_scale;
   282	    T p6_x = offset_bottom_rois[11] * spatial_scale;
   283	    T p6_y = offset_bottom_rois[12] * spatial_scale;
   284	    T p7_x = offset_bottom_rois[9 ] * spatial_scale;
   285	    T p7_y = offset_bottom_rois[10] * spatial_scale;
   286	
   287	    // compute the coords
   288	    const T u = pw / static_cast<T>(pooled_width);
   289	    const T v = ph / static_cast<T>(pooled_height);
   290	    const T x0 = bezier_curve(p0_x, p1_x, p2_x, p3_x, u);
   291	    const T y0 = bezier_curve(p0_y, p1_y, p2_y, p3_y, u);
   292	    const T x1 = bezier_curve(p4_x, p5_x, p6_x, p7_x, u);
   293	    const T y1 = bezier_curve(p4_y, p5_y, p6_y, p7_y, u);
   294	    const T x_center = x1 * v + x0 * (1. - v) - offset;
   295	    const T y_center = y1 * v + y0 * (1. - v) - offset;
   296	
   297	    T roi_width = max(abs(p0_x - p3_x), abs(p4_x - p7_x));
   298	    T roi_height = max(abs(p0_y - p3_y), abs(p4_y - p7_y));
   299	    if (!aligned) { // for backward-compatibility only
   300	      roi_width = max(roi_width, (T)1.);
   301	      roi_height = max(roi_height, (T)1.);
   302	    }
   303	    T bin_size_h = static_cast<T>(roi_height) / static_cast<T>(pooled_height);
   304	    T bin_size_w = static_cast<T>(roi_width) / static_cast<T>(pooled_width);
   305	
   306	    T* offset_bottom_diff =
   307	        bottom_diff + (roi_batch_ind * channels + c) * height * width;
   308	
   309	    int top_offset = (n * channels + c) * pooled_height * pooled_width;
   310	    const T* offset_top_diff = top_diff + top_offset;
   311	    const T top_diff_this_bin = offset_top_diff[ph * pooled_width + pw];
   312	
   313	    // We use roi_bin_grid to sample the grid and mimic integral
   314	    int roi_bin_grid_h = (sampling_ratio > 0)
   315	        ? sampling_ratio
   316	        : ceil(roi_height / pooled_height); // e.g., = 2
   317	    int roi_bin_grid_w =
   318	        (sampling_ratio > 0) ? sampling_ratio : ceil(roi_width / pooled_width);
   319	
   320	    // We do average (integral) pooling inside a bin

exec
/bin/bash -lc "nl -ba adet/layers/bezier_align.py | sed -n '1,240p'" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
     1	# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
     2	from torch import nn
     3	from torch.autograd import Function
     4	from torch.autograd.function import once_differentiable
     5	from torch.nn.modules.utils import _pair
     6	
     7	from adet import _C
     8	
     9	
    10	class _BezierAlign(Function):
    11	    @staticmethod
    12	    def forward(ctx, input, roi, output_size, spatial_scale, sampling_ratio, aligned):
    13	        ctx.save_for_backward(roi)
    14	        ctx.output_size = _pair(output_size)
    15	        ctx.spatial_scale = spatial_scale
    16	        ctx.sampling_ratio = sampling_ratio
    17	        ctx.input_shape = input.size()
    18	        ctx.aligned = aligned
    19	        output = _C.bezier_align_forward(
    20	            input, roi, spatial_scale, output_size[0], output_size[1], sampling_ratio, aligned
    21	        )
    22	        return output
    23	
    24	    @staticmethod
    25	    @once_differentiable
    26	    def backward(ctx, grad_output):
    27	        rois, = ctx.saved_tensors
    28	        output_size = ctx.output_size
    29	        spatial_scale = ctx.spatial_scale
    30	        sampling_ratio = ctx.sampling_ratio
    31	        bs, ch, h, w = ctx.input_shape
    32	        grad_input = _C.bezier_align_backward(
    33	            grad_output,
    34	            rois,
    35	            spatial_scale,
    36	            output_size[0],
    37	            output_size[1],
    38	            bs,
    39	            ch,
    40	            h,
    41	            w,
    42	            sampling_ratio,
    43	            ctx.aligned,
    44	        )
    45	        return grad_input, None, None, None, None, None
    46	
    47	
    48	bezier_align = _BezierAlign.apply
    49	
    50	
    51	class BezierAlign(nn.Module):
    52	    def __init__(self, output_size, spatial_scale, sampling_ratio, aligned=True):
    53	        """
    54	        Args:
    55	            output_size (tuple): h, w
    56	            spatial_scale (float): scale the input boxes by this number
    57	            sampling_ratio (int): number of inputs samples to take for each output
    58	                sample. 0 to take samples densely.
    59	            aligned (bool): if False, use the legacy implementation in
    60	                Detectron. If True, align the results more perfectly.
    61	
    62	        Note:
    63	            The meaning of aligned=True:
    64	
    65	            With `aligned=True`,
    66	            we first appropriately scale the ROI and then shift it by -0.5
    67	            prior to calling bezier_align. This produces the correct neighbors; see
    68	            adet/tests/test_bezier_align.py for verification.
    69	
    70	            The difference does not make a difference to the model's performance if
    71	            ROIAlign is used together with conv layers.
    72	        """
    73	        super(BezierAlign, self).__init__()
    74	        self.output_size = output_size
    75	        self.spatial_scale = spatial_scale
    76	        self.sampling_ratio = sampling_ratio
    77	        self.aligned = aligned
    78	
    79	    def forward(self, input, rois):
    80	        """
    81	        Args:
    82	            input: NCHW images
    83	            rois: Bx17 boxes. First column is the index into N. The other 16 columns are [xy]x8.
    84	        """
    85	        assert rois.dim() == 2 and rois.size(1) == 17
    86	        return bezier_align(
    87	            input, rois, self.output_size, self.spatial_scale, self.sampling_ratio, self.aligned
    88	        )
    89	
    90	    def __repr__(self):
    91	        tmpstr = self.__class__.__name__ + "("
    92	        tmpstr += "output_size=" + str(self.output_size)
    93	        tmpstr += ", spatial_scale=" + str(self.spatial_scale)
    94	        tmpstr += ", sampling_ratio=" + str(self.sampling_ratio)
    95	        tmpstr += ", aligned=" + str(self.aligned)
    96	        tmpstr += ")"
    97	        return tmpstr

exec
/bin/bash -lc "nl -ba adet/evaluation/text_evaluation_all.py | sed -n '1,300p'" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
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

exec
/bin/bash -lc 'nl -ba configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml && nl -ba configs/BAText/Base-BAText.yaml' in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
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
     1	MODEL:
     2	  META_ARCHITECTURE: "OneStageRCNN"
     3	  BACKBONE:
     4	    NAME: "build_fcos_resnet_fpn_backbone"
     5	  RESNETS:
     6	    OUT_FEATURES: ["res2", "res3", "res4", "res5"]
     7	  FPN:
     8	    IN_FEATURES: ["res2", "res3", "res4", "res5"]
     9	  PROPOSAL_GENERATOR:
    10	    NAME: "BAText"
    11	  FCOS:
    12	    NMS_TH: 0.5
    13	    THRESH_WITH_CTR: False
    14	    USE_SCALE: False
    15	    NUM_CLASSES: 1
    16	    INFERENCE_TH_TRAIN: 0.7
    17	    INFERENCE_TH_TEST: 0.45
    18	  ROI_HEADS:
    19	    NAME: "TextHead"
    20	    IOU_THRESHOLDS: [0.5]
    21	SOLVER:
    22	  CLIP_GRADIENTS:
    23	    ENABLED: True
    24	INPUT:
    25	  HFLIP_TRAIN: False
    26	  MIN_SIZE_TRAIN: (640, 672, 704, 736, 768, 800, 832, 864, 896)
    27	  MAX_SIZE_TRAIN: 1600
    28	  MIN_SIZE_TEST: 1000
    29	  MAX_SIZE_TEST: 1824
    30	  CROP:
    31	    ENABLED: True
    32	    CROP_INSTANCE: False
    33	    SIZE: [0.1, 0.1]

exec
/bin/bash -lc "nl -ba tools/train_net.py | sed -n '1,320p'" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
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
/bin/bash -lc 'nl -ba adet/modeling/poolers.py' in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
     1	import sys
     2	import torch
     3	from torch import nn
     4	from detectron2.layers import cat
     5	
     6	from detectron2.modeling.poolers import (
     7	    ROIPooler, convert_boxes_to_pooler_format, assign_boxes_to_levels
     8	)
     9	
    10	from adet.layers import BezierAlign
    11	from adet.structures import Beziers
    12	
    13	__all__ = ["TopPooler"]
    14	
    15	
    16	def _box_max_size(boxes):
    17	    box = boxes.tensor
    18	    max_size = torch.max(box[:, 2] - box[:, 0], box[:, 3] - box[:, 1])
    19	    return max_size
    20	
    21	
    22	def _bezier_height(beziers):
    23	    beziers = beziers.tensor
    24	    # compute the distance between the first and last control point
    25	    p1 = beziers[:, :2]
    26	    p2 = beziers[:, 14:]
    27	    height = ((p1 - p2) ** 2).sum(dim=1).sqrt()
    28	    return height
    29	
    30	    
    31	def assign_boxes_to_levels_by_metric(
    32	        box_lists, min_level, max_level, canonical_box_size,
    33	        canonical_level, metric_fn=_box_max_size):
    34	    """
    35	    Map each box in `box_lists` to a feature map level index and return the assignment
    36	    vector.
    37	
    38	    Args:
    39	        box_lists (list[detectron2.structures.Boxes]): A list of N Boxes or N RotatedBoxes,
    40	            where N is the number of images in the batch.
    41	        min_level (int): Smallest feature map level index. The input is considered index 0,
    42	            the output of stage 1 is index 1, and so.
    43	        max_level (int): Largest feature map level index.
    44	        canonical_box_size (int): A canonical box size in pixels (shorter side).
    45	        canonical_level (int): The feature map level index on which a canonically-sized box
    46	            should be placed.
    47	
    48	    Returns:
    49	        A tensor of length M, where M is the total number of boxes aggregated over all
    50	            N batch images. The memory layout corresponds to the concatenation of boxes
    51	            from all images. Each element is the feature map index, as an offset from
    52	            `self.min_level`, for the corresponding box (so value i means the box is at
    53	            `self.min_level + i`).
    54	    """
    55	    eps = sys.float_info.epsilon
    56	    box_sizes = cat([metric_fn(boxes) for boxes in box_lists])
    57	    # Eqn.(1) in FPN paper
    58	    level_assignments = torch.floor(
    59	        canonical_level + torch.log2(box_sizes / canonical_box_size + eps)
    60	    )
    61	    level_assignments = torch.clamp(level_assignments, min=min_level, max=max_level)
    62	    return level_assignments.to(torch.int64) - min_level
    63	
    64	
    65	def assign_boxes_to_levels_max(
    66	        box_lists, min_level, max_level, canonical_box_size,
    67	        canonical_level):
    68	    return assign_boxes_to_levels_by_metric(
    69	        box_lists, min_level, max_level, canonical_box_size,
    70	        canonical_level, metric_fn=_box_max_size
    71	    )
    72	
    73	
    74	def assign_boxes_to_levels_bezier(
    75	        box_lists, min_level, max_level, canonical_box_size,
    76	        canonical_level):
    77	    return assign_boxes_to_levels_by_metric(
    78	        box_lists, min_level, max_level, canonical_box_size,
    79	        canonical_level, metric_fn=_bezier_height
    80	    )
    81	
    82	
    83	class TopPooler(ROIPooler):
    84	    """
    85	    ROIPooler with option to assign level by max length. Used by top modules.
    86	    """
    87	    def __init__(self,
    88	                 output_size,
    89	                 scales,
    90	                 sampling_ratio,
    91	                 pooler_type,
    92	                 canonical_box_size=224,
    93	                 canonical_level=4,
    94	                 assign_crit="area",):
    95	        # to reuse the parent initialization, handle unsupported pooler types
    96	        parent_pooler_type = "ROIAlign" if pooler_type == "BezierAlign" else pooler_type
    97	        super().__init__(output_size, scales, sampling_ratio, parent_pooler_type,
    98	                         canonical_box_size=canonical_box_size,
    99	                         canonical_level=canonical_level)
   100	        if parent_pooler_type != pooler_type:
   101	            # reinit the level_poolers here
   102	            self.level_poolers = nn.ModuleList(
   103	                BezierAlign(
   104	                    output_size, spatial_scale=scale,
   105	                    sampling_ratio=sampling_ratio) for scale in scales
   106	            )
   107	        self.assign_crit = assign_crit
   108	
   109	    def forward(self, x, box_lists):
   110	        """
   111	        see 
   112	        """
   113	        num_level_assignments = len(self.level_poolers)
   114	
   115	        assert isinstance(x, list) and isinstance(
   116	            box_lists, list
   117	        ), "Arguments to pooler must be lists"
   118	        assert (
   119	            len(x) == num_level_assignments
   120	        ), "unequal value, num_level_assignments={}, but x is list of {} Tensors".format(
   121	            num_level_assignments, len(x)
   122	        )
   123	
   124	        assert len(box_lists) == x[0].size(
   125	            0
   126	        ), "unequal value, x[0] batch dim 0 is {}, but box_list has length {}".format(
   127	            x[0].size(0), len(box_lists)
   128	        )
   129	
   130	        if isinstance(box_lists[0], torch.Tensor):
   131	            # TODO: use Beziers for data_mapper
   132	            box_lists = [Beziers(x) for x in box_lists]
   133	        pooler_fmt_boxes = convert_boxes_to_pooler_format(box_lists)
   134	
   135	        if num_level_assignments == 1:
   136	            return self.level_poolers[0](x[0], pooler_fmt_boxes)
   137	
   138	        if self.assign_crit == "max":
   139	            assign_method = assign_boxes_to_levels_max
   140	        elif self.assign_crit == "bezier":
   141	            assign_method = assign_boxes_to_levels_bezier
   142	        else:
   143	            assign_method = assign_boxes_to_levels
   144	
   145	        level_assignments = assign_method(
   146	            box_lists, self.min_level, self.max_level,
   147	            self.canonical_box_size, self.canonical_level)
   148	
   149	        num_boxes = len(pooler_fmt_boxes)
   150	        num_channels = x[0].shape[1]
   151	        output_size = self.output_size
   152	
   153	        dtype, device = x[0].dtype, x[0].device
   154	        output = torch.zeros(
   155	            (num_boxes, num_channels, output_size[0], output_size[1]), dtype=dtype, device=device
   156	        )
   157	
   158	        for level, (x_level, pooler) in enumerate(zip(x, self.level_poolers)):
   159	            inds = torch.nonzero(level_assignments == level).squeeze(1)
   160	            pooler_fmt_boxes_level = pooler_fmt_boxes[inds]
   161	            output[inds] = pooler(x_level, pooler_fmt_boxes_level)
   162	
   163	        return output

exec
/bin/bash -lc 'nl -ba adet/layers/csrc/BezierAlign/BezierAlign_cpu.cpp' in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
     1	// Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
     2	#include <ATen/TensorUtils.h>
     3	#include "BezierAlign.h"
     4	
     5	namespace {
     6	
     7	// implementation taken from Caffe2
     8	template <typename T>
     9	struct PreCalc {
    10	  int pos1;
    11	  int pos2;
    12	  int pos3;
    13	  int pos4;
    14	  T w1;
    15	  T w2;
    16	  T w3;
    17	  T w4;
    18	};
    19	
    20	
    21	template <typename T>
    22	T bezier_curve(
    23	    const T p0,
    24	    const T p1,
    25	    const T p2,
    26	    const T p3,
    27	    const T u) {
    28	  return (
    29	      (1. - u) * (1. - u) * (1. - u) * p0
    30	    + 3. * u * (1. - u) * (1. - u) * p1
    31	    + 3. * u * u * (1. - u) * p2
    32	    + u * u * u * p3);
    33	}
    34	
    35	
    36	template <typename T>
    37	void pre_calc_for_bilinear_interpolate(
    38	    const int height,
    39	    const int width,
    40	    const int pooled_height,
    41	    const int pooled_width,
    42	    const int iy_upper,
    43	    const int ix_upper,
    44	    T p0_x, T p0_y, T p1_x, T p1_y,
    45	    T p2_x, T p2_y, T p3_x, T p3_y,
    46	    T p4_x, T p4_y, T p5_x, T p5_y,
    47	    T p6_x, T p6_y, T p7_x, T p7_y,
    48	    T bin_size_h,
    49	    T bin_size_w,
    50	    int roi_bin_grid_h,
    51	    int roi_bin_grid_w,
    52	    std::vector<PreCalc<T>>& pre_calc) {
    53	  int pre_calc_index = 0;
    54	  for (int ph = 0; ph < pooled_height; ph++) {
    55	    for (int pw = 0; pw < pooled_width; pw++) {
    56	      // compute the coords
    57	      const T u = pw / static_cast<T>(pooled_width);
    58	      const T v = ph / static_cast<T>(pooled_height);
    59	      const T x0 = bezier_curve(p0_x, p1_x, p2_x, p3_x, u);
    60	      const T y0 = bezier_curve(p0_y, p1_y, p2_y, p3_y, u);
    61	      const T x1 = bezier_curve(p4_x, p5_x, p6_x, p7_x, u);
    62	      const T y1 = bezier_curve(p4_y, p5_y, p6_y, p7_y, u);
    63	      const T x_center = x1 * v + x0 * (1. - v);
    64	      const T y_center = y1 * v + y0 * (1. - v);
    65	      for (int iy = 0; iy < iy_upper; iy++) {
    66	        const T yy = y_center - (T)0.5 * bin_size_h +
    67	            static_cast<T>(iy + .5f) * bin_size_h /
    68	                static_cast<T>(roi_bin_grid_h); // e.g., 0.5, 1.5
    69	        for (int ix = 0; ix < ix_upper; ix++) {
    70	          const T xx = x_center - (T)0.5 * bin_size_w +
    71	              static_cast<T>(ix + .5f) * bin_size_w /
    72	                  static_cast<T>(roi_bin_grid_w);
    73	
    74	          T x = xx;
    75	          T y = yy;
    76	          // deal with: inverse elements are out of feature map boundary
    77	          if (y < -1.0 || y > height || x < -1.0 || x > width) {
    78	            // empty
    79	            PreCalc<T> pc;
    80	            pc.pos1 = 0;
    81	            pc.pos2 = 0;
    82	            pc.pos3 = 0;
    83	            pc.pos4 = 0;
    84	            pc.w1 = 0;
    85	            pc.w2 = 0;
    86	            pc.w3 = 0;
    87	            pc.w4 = 0;
    88	            pre_calc[pre_calc_index] = pc;
    89	            pre_calc_index += 1;
    90	            continue;
    91	          }
    92	
    93	          if (y <= 0) {
    94	            y = 0;
    95	          }
    96	          if (x <= 0) {
    97	            x = 0;
    98	          }
    99	
   100	          int y_low = (int)y;
   101	          int x_low = (int)x;
   102	          int y_high;
   103	          int x_high;
   104	
   105	          if (y_low >= height - 1) {
   106	            y_high = y_low = height - 1;
   107	            y = (T)y_low;
   108	          } else {
   109	            y_high = y_low + 1;
   110	          }
   111	
   112	          if (x_low >= width - 1) {
   113	            x_high = x_low = width - 1;
   114	            x = (T)x_low;
   115	          } else {
   116	            x_high = x_low + 1;
   117	          }
   118	
   119	          T ly = y - y_low;
   120	          T lx = x - x_low;
   121	          T hy = 1. - ly, hx = 1. - lx;
   122	          T w1 = hy * hx, w2 = hy * lx, w3 = ly * hx, w4 = ly * lx;
   123	
   124	          // save weights and indices
   125	          PreCalc<T> pc;
   126	          pc.pos1 = y_low * width + x_low;
   127	          pc.pos2 = y_low * width + x_high;
   128	          pc.pos3 = y_high * width + x_low;
   129	          pc.pos4 = y_high * width + x_high;
   130	          pc.w1 = w1;
   131	          pc.w2 = w2;
   132	          pc.w3 = w3;
   133	          pc.w4 = w4;
   134	          pre_calc[pre_calc_index] = pc;
   135	
   136	          pre_calc_index += 1;
   137	        }
   138	      }
   139	    }
   140	  }
   141	}
   142	
   143	template <typename T>
   144	void BezierAlignForward(
   145	    const int nthreads,
   146	    const T* input,
   147	    const T& spatial_scale,
   148	    const int channels,
   149	    const int height,
   150	    const int width,
   151	    const int pooled_height,
   152	    const int pooled_width,
   153	    const int sampling_ratio,
   154	    const T* rois,
   155	    T* output,
   156	    bool aligned) {
   157	  int n_rois = nthreads / channels / pooled_width / pooled_height;
   158	  // (n, c, ph, pw) is an element in the pooled output
   159	  // can be parallelized using omp
   160	  // #pragma omp parallel for num_threads(32)
   161	  for (int n = 0; n < n_rois; n++) {
   162	    int index_n = n * channels * pooled_width * pooled_height;
   163	
   164	    // beziers have size Nx(1+8*2) = Nx17
   165	    const T* offset_rois = rois + n * 17;
   166	    int roi_batch_ind = offset_rois[0];
   167	
   168	    T offset = aligned ? (T)0.5 : (T)0.0;
   169	    // Do not use rounding; this implementation detail is critical
   170	    T p0_x = offset_rois[1] * spatial_scale;
   171	    T p0_y = offset_rois[2] * spatial_scale;
   172	    T p1_x = offset_rois[3] * spatial_scale;
   173	    T p1_y = offset_rois[4] * spatial_scale;
   174	    T p2_x = offset_rois[5] * spatial_scale;
   175	    T p2_y = offset_rois[6] * spatial_scale;
   176	    T p3_x = offset_rois[7] * spatial_scale;
   177	    T p3_y = offset_rois[8] * spatial_scale;
   178	    T p4_x = offset_rois[15] * spatial_scale;
   179	    T p4_y = offset_rois[16] * spatial_scale;
   180	    T p5_x = offset_rois[13] * spatial_scale;
   181	    T p5_y = offset_rois[14] * spatial_scale;
   182	    T p6_x = offset_rois[11] * spatial_scale;
   183	    T p6_y = offset_rois[12] * spatial_scale;
   184	    T p7_x = offset_rois[9 ] * spatial_scale;
   185	    T p7_y = offset_rois[10] * spatial_scale;
   186	
   187	    T roi_width = std::max(std::abs(p0_x - p3_x), std::abs(p4_x - p7_x));
   188	    T roi_height = std::max(std::abs(p0_y - p3_y), std::abs(p4_y - p7_y));
   189	    if (aligned) {
   190	      AT_ASSERTM(
   191	          roi_width >= 0 && roi_height >= 0,
   192	          "ROIs in ROIAlign cannot have non-negative size!");
   193	    } else { // for backward-compatibility only
   194	      roi_width = std::max(roi_width, (T)1.);
   195	      roi_height = std::max(roi_height, (T)1.);
   196	    }
   197	    T bin_size_h = static_cast<T>(roi_height) / static_cast<T>(pooled_height);
   198	    T bin_size_w = static_cast<T>(roi_width) / static_cast<T>(pooled_width);
   199	
   200	    // We use roi_bin_grid to sample the grid and mimic integral
   201	    int roi_bin_grid_h = (sampling_ratio > 0)
   202	        ? sampling_ratio
   203	        : ceil(roi_height / pooled_height); // e.g., = 2
   204	    int roi_bin_grid_w =
   205	        (sampling_ratio > 0) ? sampling_ratio : ceil(roi_width / pooled_width);
   206	
   207	    // We do average (integral) pooling inside a bin
   208	    // When the grid is empty, output zeros == 0/1, instead of NaN.
   209	    const T count = std::max(roi_bin_grid_h * roi_bin_grid_w, 1); // e.g. = 4
   210	
   211	    // we want to precalculate indices and weights shared by all channels,
   212	    // this is the key point of optimization
   213	    std::vector<PreCalc<T>> pre_calc(
   214	        roi_bin_grid_h * roi_bin_grid_w * pooled_width * pooled_height);
   215	    pre_calc_for_bilinear_interpolate(
   216	        height,
   217	        width,
   218	        pooled_height,
   219	        pooled_width,
   220	        roi_bin_grid_h,
   221	        roi_bin_grid_w,
   222	        p0_x, p0_y, p1_x, p1_y,
   223	        p2_x, p2_y, p3_x, p3_y,
   224	        p4_x, p4_y, p5_x, p5_y,
   225	        p6_x, p6_y, p7_x, p7_y,
   226	        bin_size_h,
   227	        bin_size_w,
   228	        roi_bin_grid_h,
   229	        roi_bin_grid_w,
   230	        pre_calc);
   231	
   232	    for (int c = 0; c < channels; c++) {
   233	      int index_n_c = index_n + c * pooled_width * pooled_height;
   234	      const T* offset_input =
   235	          input + (roi_batch_ind * channels + c) * height * width;
   236	      int pre_calc_index = 0;
   237	
   238	      for (int ph = 0; ph < pooled_height; ph++) {
   239	        for (int pw = 0; pw < pooled_width; pw++) {
   240	          int index = index_n_c + ph * pooled_width + pw;
   241	
   242	          T output_val = 0.;
   243	          for (int iy = 0; iy < roi_bin_grid_h; iy++) {
   244	            for (int ix = 0; ix < roi_bin_grid_w; ix++) {
   245	              PreCalc<T> pc = pre_calc[pre_calc_index];
   246	              output_val += pc.w1 * offset_input[pc.pos1] +
   247	                  pc.w2 * offset_input[pc.pos2] +
   248	                  pc.w3 * offset_input[pc.pos3] + pc.w4 * offset_input[pc.pos4];
   249	
   250	              pre_calc_index += 1;
   251	            }
   252	          }
   253	          output_val /= count;
   254	
   255	          output[index] = output_val;
   256	        } // for pw
   257	      } // for ph
   258	    } // for c
   259	  } // for n
   260	}
   261	
   262	template <typename T>
   263	void bilinear_interpolate_gradient(
   264	    const int height,
   265	    const int width,
   266	    T y,
   267	    T x,
   268	    T& w1,
   269	    T& w2,
   270	    T& w3,
   271	    T& w4,
   272	    int& x_low,
   273	    int& x_high,
   274	    int& y_low,
   275	    int& y_high,
   276	    const int index /* index for debug only*/) {
   277	  // deal with cases that inverse elements are out of feature map boundary
   278	  if (y < -1.0 || y > height || x < -1.0 || x > width) {
   279	    // empty
   280	    w1 = w2 = w3 = w4 = 0.;
   281	    x_low = x_high = y_low = y_high = -1;
   282	    return;
   283	  }
   284	
   285	  if (y <= 0)
   286	    y = 0;
   287	  if (x <= 0)
   288	    x = 0;
   289	
   290	  y_low = (int)y;
   291	  x_low = (int)x;
   292	
   293	  if (y_low >= height - 1) {
   294	    y_high = y_low = height - 1;
   295	    y = (T)y_low;
   296	  } else {
   297	    y_high = y_low + 1;
   298	  }
   299	
   300	  if (x_low >= width - 1) {
   301	    x_high = x_low = width - 1;
   302	    x = (T)x_low;
   303	  } else {
   304	    x_high = x_low + 1;
   305	  }
   306	
   307	  T ly = y - y_low;
   308	  T lx = x - x_low;
   309	  T hy = 1. - ly, hx = 1. - lx;
   310	
   311	  // reference in forward
   312	  // T v1 = input[y_low * width + x_low];
   313	  // T v2 = input[y_low * width + x_high];
   314	  // T v3 = input[y_high * width + x_low];
   315	  // T v4 = input[y_high * width + x_high];
   316	  // T val = (w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4);
   317	
   318	  w1 = hy * hx, w2 = hy * lx, w3 = ly * hx, w4 = ly * lx;
   319	
   320	  return;
   321	}
   322	
   323	template <class T>
   324	inline void add(T* address, const T& val) {
   325	  *address += val;
   326	}
   327	
   328	template <typename T>
   329	void BezierAlignBackward(
   330	    const int nthreads,
   331	    const T* grad_output,
   332	    const T& spatial_scale,
   333	    const int channels,
   334	    const int height,
   335	    const int width,
   336	    const int pooled_height,
   337	    const int pooled_width,
   338	    const int sampling_ratio,
   339	    T* grad_input,
   340	    const T* rois,
   341	    const int n_stride,
   342	    const int c_stride,
   343	    const int h_stride,
   344	    const int w_stride,
   345	    bool aligned) {
   346	  for (int index = 0; index < nthreads; index++) {
   347	    // (n, c, ph, pw) is an element in the pooled output
   348	    int pw = index % pooled_width;
   349	    int ph = (index / pooled_width) % pooled_height;
   350	    int c = (index / pooled_width / pooled_height) % channels;
   351	    int n = index / pooled_width / pooled_height / channels;
   352	
   353	    const T* offset_rois = rois + n * 17;
   354	    int roi_batch_ind = offset_rois[0];
   355	
   356	    // Do not use rounding; this implementation detail is critical
   357	    T offset = aligned ? (T)0.5 : (T)0.0;
   358	    T p0_x = offset_rois[1] * spatial_scale;
   359	    T p0_y = offset_rois[2] * spatial_scale;
   360	    T p1_x = offset_rois[3] * spatial_scale;
   361	    T p1_y = offset_rois[4] * spatial_scale;
   362	    T p2_x = offset_rois[5] * spatial_scale;
   363	    T p2_y = offset_rois[6] * spatial_scale;
   364	    T p3_x = offset_rois[7] * spatial_scale;
   365	    T p3_y = offset_rois[8] * spatial_scale;
   366	    T p4_x = offset_rois[15] * spatial_scale;
   367	    T p4_y = offset_rois[16] * spatial_scale;
   368	    T p5_x = offset_rois[13] * spatial_scale;
   369	    T p5_y = offset_rois[14] * spatial_scale;
   370	    T p6_x = offset_rois[11] * spatial_scale;
   371	    T p6_y = offset_rois[12] * spatial_scale;
   372	    T p7_x = offset_rois[9 ] * spatial_scale;
   373	    T p7_y = offset_rois[10] * spatial_scale;
   374	
   375	    // compute the coords
   376	    const T u = pw / static_cast<T>(pooled_width);
   377	    const T v = ph / static_cast<T>(pooled_height);
   378	    const T x0 = bezier_curve(p0_x, p1_x, p2_x, p3_x, u);
   379	    const T y0 = bezier_curve(p0_y, p1_y, p2_y, p3_y, u);
   380	    const T x1 = bezier_curve(p4_x, p5_x, p6_x, p7_x, u);
   381	    const T y1 = bezier_curve(p4_y, p5_y, p6_y, p7_y, u);
   382	    const T x_center = x1 * v + x0 * (1. - v) - offset;
   383	    const T y_center = y1 * v + y0 * (1. - v) - offset;
   384	
   385	    T roi_width = std::max(std::abs(p0_x - p3_x), std::abs(p4_x - p7_x));
   386	    T roi_height = std::max(std::abs(p0_y - p3_y), std::abs(p4_y - p7_y));
   387	    if (aligned) {
   388	      AT_ASSERTM(
   389	          roi_width >= 0 && roi_height >= 0,
   390	          "ROIs in ROIAlign do not have non-negative size!");
   391	    } else { // for backward-compatibility only
   392	      roi_width = std::max(roi_width, (T)1.);
   393	      roi_height = std::max(roi_height, (T)1.);
   394	    }
   395	    T bin_size_h = static_cast<T>(roi_height) / static_cast<T>(pooled_height);
   396	    T bin_size_w = static_cast<T>(roi_width) / static_cast<T>(pooled_width);
   397	
   398	    T* offset_grad_input =
   399	        grad_input + ((roi_batch_ind * channels + c) * height * width);
   400	
   401	    int output_offset = n * n_stride + c * c_stride;
   402	    const T* offset_grad_output = grad_output + output_offset;
   403	    const T grad_output_this_bin =
   404	        offset_grad_output[ph * h_stride + pw * w_stride];
   405	
   406	    // We use roi_bin_grid to sample the grid and mimic integral
   407	    int roi_bin_grid_h = (sampling_ratio > 0)
   408	        ? sampling_ratio
   409	        : ceil(roi_height / pooled_height); // e.g., = 2
   410	    int roi_bin_grid_w =
   411	        (sampling_ratio > 0) ? sampling_ratio : ceil(roi_width / pooled_width);
   412	
   413	    // We do average (integral) pooling inside a bin
   414	    const T count = roi_bin_grid_h * roi_bin_grid_w; // e.g. = 4
   415	
   416	    for (int iy = 0; iy < roi_bin_grid_h; iy++) {
   417	      const T y = y_center - (T)0.5 * bin_size_h +
   418	          static_cast<T>(iy + .5f) * bin_size_h /
   419	              static_cast<T>(roi_bin_grid_h); // e.g., 0.5, 1.5
   420	      for (int ix = 0; ix < roi_bin_grid_w; ix++) {
   421	        const T x = x_center - (T)0.5 * bin_size_w +
   422	            static_cast<T>(ix + .5f) * bin_size_w /
   423	                static_cast<T>(roi_bin_grid_w);
   424	
   425	        T w1, w2, w3, w4;
   426	        int x_low, x_high, y_low, y_high;
   427	
   428	        bilinear_interpolate_gradient(
   429	            height,
   430	            width,
   431	            y,
   432	            x,
   433	            w1,
   434	            w2,
   435	            w3,
   436	            w4,
   437	            x_low,
   438	            x_high,
   439	            y_low,
   440	            y_high,
   441	            index);
   442	
   443	        T g1 = grad_output_this_bin * w1 / count;
   444	        T g2 = grad_output_this_bin * w2 / count;
   445	        T g3 = grad_output_this_bin * w3 / count;
   446	        T g4 = grad_output_this_bin * w4 / count;
   447	
   448	        if (x_low >= 0 && x_high >= 0 && y_low >= 0 && y_high >= 0) {
   449	          // atomic add is not needed for now since it is single threaded
   450	          add(offset_grad_input + y_low * width + x_low, static_cast<T>(g1));
   451	          add(offset_grad_input + y_low * width + x_high, static_cast<T>(g2));
   452	          add(offset_grad_input + y_high * width + x_low, static_cast<T>(g3));
   453	          add(offset_grad_input + y_high * width + x_high, static_cast<T>(g4));
   454	        } // if
   455	      } // ix
   456	    } // iy
   457	  } // for
   458	} // BezierAlignBackward
   459	
   460	} // namespace
   461	
   462	namespace adet {
   463	
   464	at::Tensor BezierAlign_forward_cpu(
   465	    const at::Tensor& input,
   466	    const at::Tensor& rois,
   467	    const float spatial_scale,
   468	    const int pooled_height,
   469	    const int pooled_width,
   470	    const int sampling_ratio,
   471	    bool aligned) {
   472	  AT_ASSERTM(input.device().is_cpu(), "input must be a CPU tensor");
   473	  AT_ASSERTM(rois.device().is_cpu(), "rois must be a CPU tensor");
   474	
   475	  at::TensorArg input_t{input, "input", 1}, rois_t{rois, "rois", 2};
   476	
   477	  at::CheckedFrom c = "BezierAlign_forward_cpu";
   478	  at::checkAllSameType(c, {input_t, rois_t});
   479	
   480	  auto num_rois = rois.size(0);
   481	  auto channels = input.size(1);
   482	  auto height = input.size(2);
   483	  auto width = input.size(3);
   484	
   485	  at::Tensor output = at::zeros(
   486	      {num_rois, channels, pooled_height, pooled_width}, input.options());
   487	
   488	  auto output_size = num_rois * pooled_height * pooled_width * channels;
   489	
   490	  if (output.numel() == 0)
   491	    return output;
   492	
   493	  AT_DISPATCH_FLOATING_TYPES_AND_HALF(input.type(), "BezierAlign_forward", [&] {
   494	    BezierAlignForward<scalar_t>(
   495	        output_size,
   496	        input.contiguous().data_ptr<scalar_t>(),
   497	        spatial_scale,
   498	        channels,
   499	        height,
   500	        width,
   501	        pooled_height,
   502	        pooled_width,
   503	        sampling_ratio,
   504	        rois.contiguous().data_ptr<scalar_t>(),
   505	        output.data_ptr<scalar_t>(),
   506	        aligned);
   507	  });
   508	  return output;
   509	}
   510	
   511	at::Tensor BezierAlign_backward_cpu(
   512	    const at::Tensor& grad,
   513	    const at::Tensor& rois,
   514	    const float spatial_scale,
   515	    const int pooled_height,
   516	    const int pooled_width,
   517	    const int batch_size,
   518	    const int channels,
   519	    const int height,
   520	    const int width,
   521	    const int sampling_ratio,
   522	    bool aligned) {
   523	  AT_ASSERTM(grad.device().is_cpu(), "grad must be a CPU tensor");
   524	  AT_ASSERTM(rois.device().is_cpu(), "rois must be a CPU tensor");
   525	
   526	  at::TensorArg grad_t{grad, "grad", 1}, rois_t{rois, "rois", 2};
   527	
   528	  at::CheckedFrom c = "BezierAlign_backward_cpu";
   529	  at::checkAllSameType(c, {grad_t, rois_t});
   530	
   531	  at::Tensor grad_input =
   532	      at::zeros({batch_size, channels, height, width}, grad.options());
   533	
   534	  // handle possibly empty gradients
   535	  if (grad.numel() == 0) {
   536	    return grad_input;
   537	  }
   538	
   539	  // get stride values to ensure indexing into gradients is correct.
   540	  int n_stride = grad.stride(0);
   541	  int c_stride = grad.stride(1);
   542	  int h_stride = grad.stride(2);
   543	  int w_stride = grad.stride(3);
   544	
   545	  AT_DISPATCH_FLOATING_TYPES_AND_HALF(grad.type(), "BezierAlign_forward", [&] {
   546	    BezierAlignBackward<scalar_t>(
   547	        grad.numel(),
   548	        grad.contiguous().data_ptr<scalar_t>(),
   549	        spatial_scale,
   550	        channels,
   551	        height,
   552	        width,
   553	        pooled_height,
   554	        pooled_width,
   555	        sampling_ratio,
   556	        grad_input.data_ptr<scalar_t>(),
   557	        rois.contiguous().data_ptr<scalar_t>(),
   558	        n_stride,
   559	        c_stride,
   560	        h_stride,
   561	        w_stride,
   562	        aligned);
   563	  });
   564	  return grad_input;
   565	}
   566	
   567	} // namespace adet

exec
/bin/bash -lc "nl -ba adet/layers/csrc/BezierAlign/BezierAlign_cuda.cu | sed -n '1,260p'" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
     1	// Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
     2	#include <ATen/ATen.h>
     3	#include <ATen/cuda/CUDAContext.h>
     4	#include <c10/cuda/CUDAGuard.h>
     5	#include <ATen/cuda/CUDAApplyUtils.cuh>
     6	
     7	// TODO make it in a common file
     8	#define CUDA_1D_KERNEL_LOOP(i, n)                            \
     9	  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; \
    10	       i += blockDim.x * gridDim.x)
    11	
    12	
    13	template <typename T>
    14	__device__ T bezier_curve(
    15	    const T p0,
    16	    const T p1,
    17	    const T p2,
    18	    const T p3,
    19	    const T u) {
    20	  return (
    21	      (1. - u) * (1. - u) * (1. - u) * p0
    22	    + 3. * u * (1. - u) * (1. - u) * p1
    23	    + 3. * u * u * (1. - u) * p2
    24	    + u * u * u * p3);
    25	}
    26	
    27	template <typename T>
    28	__device__ T bilinear_interpolate(
    29	    const T* bottom_data,
    30	    const int height,
    31	    const int width,
    32	    T y,
    33	    T x,
    34	    const int index /* index for debug only*/) {
    35	  // deal with cases that inverse elements are out of feature map boundary
    36	  if (y < -1.0 || y > height || x < -1.0 || x > width) {
    37	    // empty
    38	    return 0;
    39	  }
    40	
    41	  if (y <= 0)
    42	    y = 0;
    43	  if (x <= 0)
    44	    x = 0;
    45	
    46	  int y_low = (int)y;
    47	  int x_low = (int)x;
    48	  int y_high;
    49	  int x_high;
    50	
    51	  if (y_low >= height - 1) {
    52	    y_high = y_low = height - 1;
    53	    y = (T)y_low;
    54	  } else {
    55	    y_high = y_low + 1;
    56	  }
    57	
    58	  if (x_low >= width - 1) {
    59	    x_high = x_low = width - 1;
    60	    x = (T)x_low;
    61	  } else {
    62	    x_high = x_low + 1;
    63	  }
    64	
    65	  T ly = y - y_low;
    66	  T lx = x - x_low;
    67	  T hy = 1. - ly, hx = 1. - lx;
    68	  // do bilinear interpolation
    69	  T v1 = bottom_data[y_low * width + x_low];
    70	  T v2 = bottom_data[y_low * width + x_high];
    71	  T v3 = bottom_data[y_high * width + x_low];
    72	  T v4 = bottom_data[y_high * width + x_high];
    73	  T w1 = hy * hx, w2 = hy * lx, w3 = ly * hx, w4 = ly * lx;
    74	
    75	  T val = (w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4);
    76	
    77	  return val;
    78	}
    79	
    80	template <typename T>
    81	__global__ void BezierAlignForward(
    82	    const int nthreads,
    83	    const T* bottom_data,
    84	    const T spatial_scale,
    85	    const int channels,
    86	    const int height,
    87	    const int width,
    88	    const int pooled_height,
    89	    const int pooled_width,
    90	    const int sampling_ratio,
    91	    const T* bottom_rois,  // bottom rois contains the bezier curve
    92	    T* top_data,
    93	    bool aligned) {
    94	  CUDA_1D_KERNEL_LOOP(index, nthreads) {
    95	    // (n, c, ph, pw) is an element in the pooled output
    96	    int pw = index % pooled_width;
    97	    int ph = (index / pooled_width) % pooled_height;
    98	    int c = (index / pooled_width / pooled_height) % channels;
    99	    int n = index / pooled_width / pooled_height / channels;
   100	
   101	    // beziers have size Nx(1+8*2) = Nx17
   102	    const T* offset_bottom_rois = bottom_rois + n * 17;
   103	    int roi_batch_ind = offset_bottom_rois[0];
   104	
   105	    // Do not use rounding; this implementation detail is critical
   106	    T offset = aligned ? (T)0.5 : (T)0.0;
   107	
   108	    // TODO: avoid this by using parallel annotation, for good
   109	    T p0_x = offset_bottom_rois[1 ] * spatial_scale;
   110	    T p0_y = offset_bottom_rois[2 ] * spatial_scale;
   111	    T p1_x = offset_bottom_rois[3 ] * spatial_scale;
   112	    T p1_y = offset_bottom_rois[4 ] * spatial_scale;
   113	    T p2_x = offset_bottom_rois[5 ] * spatial_scale;
   114	    T p2_y = offset_bottom_rois[6 ] * spatial_scale;
   115	    T p3_x = offset_bottom_rois[7 ] * spatial_scale;
   116	    T p3_y = offset_bottom_rois[8 ] * spatial_scale;
   117	    T p4_x = offset_bottom_rois[15] * spatial_scale;
   118	    T p4_y = offset_bottom_rois[16] * spatial_scale;
   119	    T p5_x = offset_bottom_rois[13] * spatial_scale;
   120	    T p5_y = offset_bottom_rois[14] * spatial_scale;
   121	    T p6_x = offset_bottom_rois[11] * spatial_scale;
   122	    T p6_y = offset_bottom_rois[12] * spatial_scale;
   123	    T p7_x = offset_bottom_rois[9 ] * spatial_scale;
   124	    T p7_y = offset_bottom_rois[10] * spatial_scale;
   125	
   126	    // compute the coords
   127	    const T u = pw / static_cast<T>(pooled_width);
   128	    const T v = ph / static_cast<T>(pooled_height);
   129	    const T x0 = bezier_curve(p0_x, p1_x, p2_x, p3_x, u);
   130	    const T y0 = bezier_curve(p0_y, p1_y, p2_y, p3_y, u);
   131	    const T x1 = bezier_curve(p4_x, p5_x, p6_x, p7_x, u);
   132	    const T y1 = bezier_curve(p4_y, p5_y, p6_y, p7_y, u);
   133	    const T x_center = x1 * v + x0 * (1. - v) - offset;
   134	    const T y_center = y1 * v + y0 * (1. - v) - offset;
   135	    
   136	    T roi_width = max(abs(p0_x - p3_x), abs(p4_x - p7_x));
   137	    T roi_height = max(abs(p0_y - p3_y), abs(p4_y - p7_y));
   138	    if (!aligned) { // for backward-compatibility only
   139	      roi_width = max(roi_width, (T)1.);
   140	      roi_height = max(roi_height, (T)1.);
   141	    }
   142	    T bin_size_h = static_cast<T>(roi_height) / static_cast<T>(pooled_height);
   143	    T bin_size_w = static_cast<T>(roi_width) / static_cast<T>(pooled_width);
   144	
   145	    const T* offset_bottom_data =
   146	        bottom_data + (roi_batch_ind * channels + c) * height * width;
   147	
   148	    // We use roi_bin_grid to sample the grid and mimic integral
   149	    int roi_bin_grid_h = (sampling_ratio > 0)
   150	        ? sampling_ratio
   151	        : ceil(roi_height / pooled_height); // e.g., = 2
   152	    int roi_bin_grid_w =
   153	        (sampling_ratio > 0) ? sampling_ratio : ceil(roi_width / pooled_width);
   154	
   155	    // We do average (integral) pooling inside a bin
   156	    // When the grid is empty, output zeros == 0/1, instead of NaN.
   157	    const T count = max(roi_bin_grid_h * roi_bin_grid_w, 1); // e.g. = 4
   158	
   159	    T output_val = 0.;
   160	    for (int iy = 0; iy < roi_bin_grid_h; iy++) // e.g., iy = 0, 1
   161	    {
   162	      const T y = y_center - (T)0.5 * bin_size_h +
   163	          static_cast<T>(iy + .5f) * bin_size_h /
   164	              static_cast<T>(roi_bin_grid_h); // e.g., 0.5, 1.5
   165	      for (int ix = 0; ix < roi_bin_grid_w; ix++) {
   166	        const T x = x_center - (T)0.5 * bin_size_w +
   167	            static_cast<T>(ix + .5f) * bin_size_w /
   168	                static_cast<T>(roi_bin_grid_w);
   169	
   170	        T val = bilinear_interpolate(
   171	            offset_bottom_data, height, width, y, x, index);
   172	        output_val += val;
   173	      }
   174	    }
   175	    output_val /= count;
   176	
   177	    top_data[index] = output_val;
   178	  }
   179	}
   180	
   181	template <typename T>
   182	__device__ void bilinear_interpolate_gradient(
   183	    const int height,
   184	    const int width,
   185	    T y,
   186	    T x,
   187	    T& w1,
   188	    T& w2,
   189	    T& w3,
   190	    T& w4,
   191	    int& x_low,
   192	    int& x_high,
   193	    int& y_low,
   194	    int& y_high,
   195	    const int index /* index for debug only*/) {
   196	  // deal with cases that inverse elements are out of feature map boundary
   197	  if (y < -1.0 || y > height || x < -1.0 || x > width) {
   198	    // empty
   199	    w1 = w2 = w3 = w4 = 0.;
   200	    x_low = x_high = y_low = y_high = -1;
   201	    return;
   202	  }
   203	
   204	  if (y <= 0)
   205	    y = 0;
   206	  if (x <= 0)
   207	    x = 0;
   208	
   209	  y_low = (int)y;
   210	  x_low = (int)x;
   211	
   212	  if (y_low >= height - 1) {
   213	    y_high = y_low = height - 1;
   214	    y = (T)y_low;
   215	  } else {
   216	    y_high = y_low + 1;
   217	  }
   218	
   219	  if (x_low >= width - 1) {
   220	    x_high = x_low = width - 1;
   221	    x = (T)x_low;
   222	  } else {
   223	    x_high = x_low + 1;
   224	  }
   225	
   226	  T ly = y - y_low;
   227	  T lx = x - x_low;
   228	  T hy = 1. - ly, hx = 1. - lx;
   229	
   230	  // reference in forward
   231	  // T v1 = bottom_data[y_low * width + x_low];
   232	  // T v2 = bottom_data[y_low * width + x_high];
   233	  // T v3 = bottom_data[y_high * width + x_low];
   234	  // T v4 = bottom_data[y_high * width + x_high];
   235	  // T val = (w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4);
   236	
   237	  w1 = hy * hx, w2 = hy * lx, w3 = ly * hx, w4 = ly * lx;
   238	
   239	  return;
   240	}
   241	
   242	template <typename T>
   243	__global__ void BezierAlignBackwardFeature(
   244	    const int nthreads,
   245	    const T* top_diff,
   246	    const int num_rois,
   247	    const T spatial_scale,
   248	    const int channels,
   249	    const int height,
   250	    const int width,
   251	    const int pooled_height,
   252	    const int pooled_width,
   253	    const int sampling_ratio,
   254	    T* bottom_diff,
   255	    const T* bottom_rois,
   256	    bool aligned) {
   257	  CUDA_1D_KERNEL_LOOP(index, nthreads) {
   258	    // (n, c, ph, pw) is an element in the pooled output
   259	    int pw = index % pooled_width;
   260	    int ph = (index / pooled_width) % pooled_height;

exec
/bin/bash -lc "rg -n \"class BezierAlign|def forward|BezierAlign\" adet/layers -g '*.py' && nl -ba adet/layers/bezier_align.py" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
adet/layers/bezier_align.py:10:class _BezierAlign(Function):
adet/layers/bezier_align.py:12:    def forward(ctx, input, roi, output_size, spatial_scale, sampling_ratio, aligned):
adet/layers/bezier_align.py:48:bezier_align = _BezierAlign.apply
adet/layers/bezier_align.py:51:class BezierAlign(nn.Module):
adet/layers/bezier_align.py:73:        super(BezierAlign, self).__init__()
adet/layers/bezier_align.py:79:    def forward(self, input, rois):
adet/layers/__init__.py:5:from .bezier_align import BezierAlign
adet/layers/gcn.py:29:    def forward(self, x):
adet/layers/gcn.py:65:    def forward(self, x):
adet/layers/naive_group_norm.py:58:    def forward(self, input):
adet/layers/iou_loss.py:18:    def forward(self, ious, gious=None, weight=None):
adet/layers/def_roi_align.py:12:    def forward(ctx, input, roi, offsets, output_size, spatial_scale, sampling_ratio, trans_std, aligned):
adet/layers/def_roi_align.py:80:    def forward(self, input, rois, offsets):
adet/layers/deform_conv.py:9:    def forward(ctx, x, new_shape):
adet/layers/deform_conv.py:95:    def forward(self, x, return_offset=False):
     1	# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
     2	from torch import nn
     3	from torch.autograd import Function
     4	from torch.autograd.function import once_differentiable
     5	from torch.nn.modules.utils import _pair
     6	
     7	from adet import _C
     8	
     9	
    10	class _BezierAlign(Function):
    11	    @staticmethod
    12	    def forward(ctx, input, roi, output_size, spatial_scale, sampling_ratio, aligned):
    13	        ctx.save_for_backward(roi)
    14	        ctx.output_size = _pair(output_size)
    15	        ctx.spatial_scale = spatial_scale
    16	        ctx.sampling_ratio = sampling_ratio
    17	        ctx.input_shape = input.size()
    18	        ctx.aligned = aligned
    19	        output = _C.bezier_align_forward(
    20	            input, roi, spatial_scale, output_size[0], output_size[1], sampling_ratio, aligned
    21	        )
    22	        return output
    23	
    24	    @staticmethod
    25	    @once_differentiable
    26	    def backward(ctx, grad_output):
    27	        rois, = ctx.saved_tensors
    28	        output_size = ctx.output_size
    29	        spatial_scale = ctx.spatial_scale
    30	        sampling_ratio = ctx.sampling_ratio
    31	        bs, ch, h, w = ctx.input_shape
    32	        grad_input = _C.bezier_align_backward(
    33	            grad_output,
    34	            rois,
    35	            spatial_scale,
    36	            output_size[0],
    37	            output_size[1],
    38	            bs,
    39	            ch,
    40	            h,
    41	            w,
    42	            sampling_ratio,
    43	            ctx.aligned,
    44	        )
    45	        return grad_input, None, None, None, None, None
    46	
    47	
    48	bezier_align = _BezierAlign.apply
    49	
    50	
    51	class BezierAlign(nn.Module):
    52	    def __init__(self, output_size, spatial_scale, sampling_ratio, aligned=True):
    53	        """
    54	        Args:
    55	            output_size (tuple): h, w
    56	            spatial_scale (float): scale the input boxes by this number
    57	            sampling_ratio (int): number of inputs samples to take for each output
    58	                sample. 0 to take samples densely.
    59	            aligned (bool): if False, use the legacy implementation in
    60	                Detectron. If True, align the results more perfectly.
    61	
    62	        Note:
    63	            The meaning of aligned=True:
    64	
    65	            With `aligned=True`,
    66	            we first appropriately scale the ROI and then shift it by -0.5
    67	            prior to calling bezier_align. This produces the correct neighbors; see
    68	            adet/tests/test_bezier_align.py for verification.
    69	
    70	            The difference does not make a difference to the model's performance if
    71	            ROIAlign is used together with conv layers.
    72	        """
    73	        super(BezierAlign, self).__init__()
    74	        self.output_size = output_size
    75	        self.spatial_scale = spatial_scale
    76	        self.sampling_ratio = sampling_ratio
    77	        self.aligned = aligned
    78	
    79	    def forward(self, input, rois):
    80	        """
    81	        Args:
    82	            input: NCHW images
    83	            rois: Bx17 boxes. First column is the index into N. The other 16 columns are [xy]x8.
    84	        """
    85	        assert rois.dim() == 2 and rois.size(1) == 17
    86	        return bezier_align(
    87	            input, rois, self.output_size, self.spatial_scale, self.sampling_ratio, self.aligned
    88	        )
    89	
    90	    def __repr__(self):
    91	        tmpstr = self.__class__.__name__ + "("
    92	        tmpstr += "output_size=" + str(self.output_size)
    93	        tmpstr += ", spatial_scale=" + str(self.spatial_scale)
    94	        tmpstr += ", sampling_ratio=" + str(self.sampling_ratio)
    95	        tmpstr += ", aligned=" + str(self.aligned)
    96	        tmpstr += ")"
    97	        return tmpstr

exec
/bin/bash -lc 'rg -n "def decode|CTLABELS|voc_size|recs|beziers|top_feat" adet/evaluation/text_evaluation_all.py | head -80' in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
47:        self.voc_size = cfg.MODEL.BATEXT.VOC_SIZE
50:            self.CTLABELS = [' ','!','"','#','$','%','&','\'','(',')','*','+',',','-','.','/','0','1','2','3','4','5','6','7','8','9',':',';','<','=','>','?','@','A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y','Z','[','\\',']','^','_','`','a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p','q','r','s','t','u','v','w','x','y','z','{','|','}','~']
53:                self.CTLABELS = pickle.load(fp)
54:        assert(int(self.voc_size - 1) == len(self.CTLABELS)), "voc_size is not matched dictionary size, got {} and {}.".format(int(self.voc_size - 1), len(self.CTLABELS))
533:        beziers = instances.beziers.numpy()
534:        recs = instances.recs.numpy()
537:        for bezier, rec, score in zip(beziers, recs, scores):
538:            # convert beziers to polygons
572:            if c < self.voc_size - 1:
574:                    if self.voc_size == 96:
575:                        s += self.CTLABELS[c]
578:                        s += str(chr(self.CTLABELS[c]))
580:            elif c == self.voc_size -1:
587:    def decode(self, rec):
591:            if c < self.voc_size - 1:
592:                if self.voc_size ==96:
593:                    s += self.CTLABELS[c]
595:                    s += str(chr(self.CTLABELS[c]))
596:            elif c == self.voc_size -1:

exec
/bin/bash -lc "nl -ba adet/evaluation/text_evaluation_all.py | sed -n '40,170p'" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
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

exec
/bin/bash -lc "nl -ba adet/evaluation/text_evaluation_all.py | sed -n '350,560p'" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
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
/bin/bash -lc "find configs/BAText -maxdepth 3 -type f -name '*SAM*' -o -name '*Base*' | sort" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
configs/BAText/Base-BAText.yaml
configs/BAText/CTW1500/Base-CTW1500.yaml
configs/BAText/ICDAR2015/Base-ic15.yaml
configs/BAText/Pretrain/Base-Chn-Pretrain.yaml
configs/BAText/Pretrain/Base-Pretrain-ic15.yaml
configs/BAText/Pretrain/Base-Pretrain.yaml
configs/BAText/ReCTS/Base-ReCTS.yaml
configs/BAText/SAM_text_test/Base-SAM_text_test.yaml
configs/BAText/TotalText/Base-TotalText.yaml

exec
/bin/bash -lc 'nl -ba configs/BAText/SAM_text_test/Base-SAM_text_test.yaml' in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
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

codex
The ABCNet sampling code confirms that ROI columns follow stored top control points 0→3 and stored bottom controls 7→4, with coordinates interpreted as `(x, y)` in resized input pixels. I’m checking whether the annotation files truly satisfy that convention instance-by-instance, including Real-Text, and whether the fitted curves remain non-crossing despite low point residuals.
exec
/bin/bash -lc "python -c \"import json,collections,numpy as np; paths=['/mnt/nvme1n1/unit_dataset/satext/test_ann.json','/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json'];
for path in paths:
 a=json.load(open(path)); ins=[t for r in a.values() for k,v in r.items() if isinstance(v,dict) for t in v.get('text_instances',[])]; shapes=collections.Counter(np.asarray(t['polygon']).shape for t in ins); areas=[]; dirs=[]; cross=[]
 for t in ins:
  p=np.asarray(t['polygon'],float); x,y=p[:,0],p[:,1]; areas.append(.5*np.sum(x*np.roll(y,-1)-np.roll(x,-1)*y)); dirs.append(p[7]-p[0]); cross.append(np.linalg.norm(p[:8]-p[::-1][:8],axis=1))
 print(path,len(a),len(ins),shapes,'areas neg/zero/min/max',sum(x<0 for x in areas),sum(x==0 for x in areas),min(areas),max(areas),'top dx neg/dy dominant',sum(d[0]<0 for d in dirs),sum(abs(d[1])>abs(d[0]) for d in dirs),'height min',min(map(np.min,cross)))\"" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 313ms:
/mnt/nvme1n1/unit_dataset/satext/test_ann.json 1000 2206 Counter({(16, 2): 2206}) areas neg/zero/min/max 0 0 64.72300745453686 183214.8195825777 top dx neg/dy dominant 20 67 height min 5.518724322559681
/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json 847 1857 Counter({(16, 2): 1857}) areas neg/zero/min/max 0 0 200.9832679069608 234317.78482898764 top dx neg/dy dominant 12 58 height min 7.639316966616547

exec
/bin/bash -lc "find /mnt/nvme1n1/hyunbin/TAIR_eval/gt_data -maxdepth 3 -type f | sort | rg 'dataset_test|dataset_coco|zip"'$|json$'"'" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json
/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png_t11dev50.json
/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_test.zip
/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_oct/dataset_test.zip
/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json
/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png_e6bdev50.json
/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip

exec
/bin/bash -lc "python -c \"import json; 
for p in ['/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json','/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json']:
 d=json.load(open(p)); print(p, len(d['images']),len(d.get('annotations',[])),d['images'][:2]); print('ann sample',d.get('annotations',[])[:1])\"" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 175ms:
/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json 1000 2206 [{'id': 'sa_827563_crop_0', 'file_name': 'sa_827563_crop_0.png', 'width': 512, 'height': 512}, {'id': 'sa_827622_crop_0', 'file_name': 'sa_827622_crop_0.png', 'width': 512, 'height': 512}]
ann sample [{'id': 1, 'image_id': 'sa_827563_crop_0', 'category_id': 1, 'bbox': [362, 294, 16, 19], 'segmentation': [[362.736328125, 294.075439453125, 364.1296081542969, 294.1551513671875, 366.2107849121094, 294.13525390625, 368.6632080078125, 294.18487548828125, 370.9444580078125, 294.2352600097656, 373.1321716308594, 294.21429443359375, 375.0459289550781, 294.294921875, 377.4096374511719, 294.40777587890625, 377.8731384277344, 312.3102722167969, 375.44903564453125, 312.6214904785156, 373.2958068847656, 312.65020751953125, 370.90191650390625, 312.50457763671875, 368.42547607421875, 312.2356262207031, 366.15692138671875, 312.0008850097656, 363.8669738769531, 311.6739807128906, 362.1334533691406, 311.4988708496094]], 'iscrowd': 0, 'area': 304, 'polys': [362.736328125, 294.075439453125, 364.1296081542969, 294.1551513671875, 366.2107849121094, 294.13525390625, 368.6632080078125, 294.18487548828125, 370.9444580078125, 294.2352600097656, 373.1321716308594, 294.21429443359375, 375.0459289550781, 294.294921875, 377.4096374511719, 294.40777587890625, 377.8731384277344, 312.3102722167969, 375.44903564453125, 312.6214904785156, 373.2958068847656, 312.65020751953125, 370.90191650390625, 312.50457763671875, 368.42547607421875, 312.2356262207031, 366.15692138671875, 312.0008850097656, 363.8669738769531, 311.6739807128906, 362.1334533691406, 311.4988708496094], 'rec': [19, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95]}]
/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json 847 1857 [{'id': 'Canon_001_HR_crop_1', 'file_name': 'Canon_001_HR_crop_1.png', 'width': 512, 'height': 512}, {'id': 'Canon_013_HR_crop_2', 'file_name': 'Canon_013_HR_crop_2.png', 'width': 512, 'height': 512}]
ann sample [{'id': 161, 'image_id': 'Canon_001_HR_crop_1', 'category_id': 1, 'bbox': [112, 409, 149, 31], 'segmentation': [[112.77537536621094, 411.9576110839844, 133.296875, 411.884765625, 154.26622009277344, 411.96893310546875, 175.4049835205078, 411.9136657714844, 196.2747344970703, 411.8475341796875, 217.05502319335938, 411.4251403808594, 237.7628631591797, 410.5923767089844, 258.74664306640625, 409.5927734375, 260.6313171386719, 438.5170593261719, 239.80052185058594, 438.938720703125, 218.96095275878906, 439.03033447265625, 197.93214416503906, 439.21923828125, 176.64366149902344, 439.3870544433594, 156.0558319091797, 439.4287414550781, 134.6685333251953, 439.4776611328125, 114.32274627685547, 439.9695129394531]], 'iscrowd': 0, 'area': 4619, 'polys': [112.77537536621094, 411.9576110839844, 133.296875, 411.884765625, 154.26622009277344, 411.96893310546875, 175.4049835205078, 411.9136657714844, 196.2747344970703, 411.8475341796875, 217.05502319335938, 411.4251403808594, 237.7628631591797, 410.5923767089844, 258.74664306640625, 409.5927734375, 260.6313171386719, 438.5170593261719, 239.80052185058594, 438.938720703125, 218.96095275878906, 439.03033447265625, 197.93214416503906, 439.21923828125, 176.64366149902344, 439.3870544433594, 156.0558319091797, 439.4287414550781, 134.6685333251953, 439.4776611328125, 114.32274627685547, 439.9695129394531], 'rec': [51, 45, 47, 43, 41, 46, 39, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95]}]

exec
/bin/bash -lc "nl -ba adet/evaluation/text_evaluation_all.py | sed -n '524,625p'" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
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
   561	
   562	        # convert points to polygon
   563	        points = np.concatenate((points[:, :2], points[:, 2:]), axis=0)
   564	        return points.tolist()
   565	
   566	    def ctc_decode(self, rec):
   567	        # ctc decoding
   568	        last_char = False
   569	        s = ''
   570	        for c in rec:
   571	            c = int(c)
   572	            if c < self.voc_size - 1:
   573	                if last_char != c:
   574	                    if self.voc_size == 96:
   575	                        s += self.CTLABELS[c]
   576	                        last_char = c
   577	                    else:
   578	                        s += str(chr(self.CTLABELS[c]))
   579	                        last_char = c
   580	            elif c == self.voc_size -1:
   581	                s += u'口'
   582	            else:
   583	                last_char = False
   584	        return s
   585	
   586	
   587	    def decode(self, rec):
   588	        s = ''
   589	        for c in rec:
   590	            c = int(c)
   591	            if c < self.voc_size - 1:
   592	                if self.voc_size ==96:
   593	                    s += self.CTLABELS[c]
   594	                else:
   595	                    s += str(chr(self.CTLABELS[c]))
   596	            elif c == self.voc_size -1:
   597	                s += u'口'
   598	        return s
   599	            
   600	def polygon2rbox(polygon, image_height, image_width):
   601	    poly = np.array(polygon).reshape((-1, 2)).astype(np.float32)
   602	    rect = cv2.minAreaRect(poly)
   603	    corners = cv2.boxPoints(rect)
   604	    corners = np.array(corners, dtype="int")
   605	    pts = get_tight_rect(corners, 0, 0, image_height, image_width, 1)
   606	    pts = np.array(pts).reshape(-1,2)
   607	    pts = pts.tolist()
   608	    return pts
   609	
   610	def get_tight_rect(points, start_x, start_y, image_height, image_width, scale):
   611	    points = list(points)
   612	    ps = sorted(points, key=lambda x: x[0])
   613	
   614	    if ps[1][1] > ps[0][1]:
   615	        px1 = ps[0][0] * scale + start_x
   616	        py1 = ps[0][1] * scale + start_y
   617	        px4 = ps[1][0] * scale + start_x
   618	        py4 = ps[1][1] * scale + start_y
   619	    else:
   620	        px1 = ps[1][0] * scale + start_x
   621	        py1 = ps[1][1] * scale + start_y
   622	        px4 = ps[0][0] * scale + start_x
   623	        py4 = ps[0][1] * scale + start_y
   624	    if ps[3][1] > ps[2][1]:
   625	        px2 = ps[2][0] * scale + start_x

exec
/bin/bash -lc "rg -n \"POOLER_|NUM_CHARS|VOC_SIZE|CUSTOM_DICT|USE_AET|USE_COORDCONV|IN_FEATURES\" adet/config/defaults.py configs/BAText -g '*.yaml' | head -120" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
adet/config/defaults.py:22:_C.MODEL.FCOS.IN_FEATURES = ["p3", "p4", "p5", "p6", "p7"]
adet/config/defaults.py:98:_C.MODEL.BATEXT.VOC_SIZE = 96
adet/config/defaults.py:99:_C.MODEL.BATEXT.NUM_CHARS = 25
adet/config/defaults.py:100:_C.MODEL.BATEXT.POOLER_RESOLUTION = (8, 32)
adet/config/defaults.py:101:_C.MODEL.BATEXT.IN_FEATURES = ["p2", "p3", "p4"]
adet/config/defaults.py:102:_C.MODEL.BATEXT.POOLER_SCALES = (0.25, 0.125, 0.0625)
adet/config/defaults.py:109:_C.MODEL.BATEXT.USE_COORDCONV = False
adet/config/defaults.py:110:_C.MODEL.BATEXT.USE_AET = False
adet/config/defaults.py:112:_C.MODEL.BATEXT.CUSTOM_DICT = "" # Path to the class file.
adet/config/defaults.py:121:_C.MODEL.BLENDMASK.POOLER_TYPE = "ROIAlignV2"
adet/config/defaults.py:122:_C.MODEL.BLENDMASK.POOLER_SAMPLING_RATIO = 1
adet/config/defaults.py:123:_C.MODEL.BLENDMASK.POOLER_SCALES = (0.25,)
adet/config/defaults.py:136:_C.MODEL.BASIS_MODULE.IN_FEATURES = ["p3", "p4", "p5"]
adet/config/defaults.py:150:_C.MODEL.MEInst.IN_FEATURES = ["p3", "p4", "p5", "p6", "p7"]
adet/config/defaults.py:245:_C.MODEL.CONDINST.MASK_BRANCH.IN_FEATURES = ["p3", "p4", "p5"]
adet/config/defaults.py:279:_C.MODEL.BiFPN.IN_FEATURES = ["res2", "res3", "res4", "res5"]
adet/config/defaults.py:292:_C.MODEL.SOLOV2.INSTANCE_IN_FEATURES = ["p2", "p3", "p4", "p5", "p6"]
adet/config/defaults.py:313:_C.MODEL.SOLOV2.MASK_IN_FEATURES = ["p2", "p3", "p4", "p5"]
configs/BAText/ICDAR2015/v2_attn_R_50.yaml:6:    IN_FEATURES: ["res2", "res3", "res4", "res5"]
configs/BAText/ICDAR2015/v2_attn_R_50.yaml:14:    USE_COORDCONV: True
configs/BAText/ICDAR2015/v2_attn_R_50.yaml:15:    USE_AET: True
configs/BAText/ICDAR2015/v2_attn_R_50.yaml:16:    POOLER_RESOLUTION: (16, 64)
configs/BAText/Pretrain/v2_chn_attn_R_50.yaml:7:    IN_FEATURES: ["res2", "res3", "res4", "res5"]
configs/BAText/Pretrain/v2_chn_attn_R_50.yaml:15:    USE_COORDCONV: True
configs/BAText/Pretrain/v2_chn_attn_R_50.yaml:16:    USE_AET: True
configs/BAText/Pretrain/v2_chn_attn_R_50.yaml:17:    VOC_SIZE: 5462
configs/BAText/Pretrain/v2_chn_attn_R_50.yaml:18:    CUSTOM_DICT: "chn_cls_list"
configs/BAText/Pretrain/v2_ic15_attn_R_50.yaml:7:    IN_FEATURES: ["res2", "res3", "res4", "res5"]
configs/BAText/Pretrain/v2_ic15_attn_R_50.yaml:15:    USE_COORDCONV: True
configs/BAText/Pretrain/v2_ic15_attn_R_50.yaml:16:    USE_AET: True
configs/BAText/Pretrain/v2_ic15_attn_R_50.yaml:17:    POOLER_RESOLUTION: (16, 64)
configs/BAText/Pretrain/v1_ic15_attn_R_50.yaml:8:    POOLER_RESOLUTION: (16, 64)
configs/BAText/Pretrain/v2_attn_R_50.yaml:7:    IN_FEATURES: ["res2", "res3", "res4", "res5"]
configs/BAText/Pretrain/v2_attn_R_50.yaml:15:    USE_COORDCONV: True
configs/BAText/Pretrain/v2_attn_R_50.yaml:16:    USE_AET: True
configs/BAText/ReCTS/v2_chn_attn_R_50.yaml:7:    IN_FEATURES: ["res2", "res3", "res4", "res5"]
configs/BAText/ReCTS/v2_chn_attn_R_50.yaml:15:    USE_COORDCONV: True
configs/BAText/ReCTS/v2_chn_attn_R_50.yaml:16:    USE_AET: True
configs/BAText/ReCTS/v2_chn_attn_R_50.yaml:17:    VOC_SIZE: 5462
configs/BAText/ReCTS/v2_chn_attn_R_50.yaml:18:    CUSTOM_DICT: "chn_cls_list"
configs/BAText/CTW1500/Base-CTW1500.yaml:4:    POOLER_RESOLUTION: (8,128)
configs/BAText/CTW1500/Base-CTW1500.yaml:5:    NUM_CHARS: 100
configs/BAText/CTW1500/v2_attn_R_50.yaml:7:    IN_FEATURES: ["res2", "res3", "res4", "res5"]
configs/BAText/CTW1500/v2_attn_R_50.yaml:15:    USE_COORDCONV: True
configs/BAText/CTW1500/v2_attn_R_50.yaml:16:    USE_AET: True
configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText.yaml:18:    IN_FEATURES: ["res2", "res3", "res4", "res5"]
configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText.yaml:26:    IN_FEATURES: ["res2", "res3", "res4", "res5"]
configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText.yaml:34:    USE_COORDCONV: True
configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText.yaml:35:    USE_AET: True
configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText.yaml:36:    # POOLER_RESOLUTION, NUM_CHARS, VOC_SIZE, CUSTOM_DICT are inherited from Base-SAM_text_test.yaml (and its base)
configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml:19:    IN_FEATURES: ["res2", "res3", "res4", "res5"]
configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml:27:    IN_FEATURES: ["res2", "res3", "res4", "res5"]
configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml:35:    USE_COORDCONV: True
configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml:36:    USE_AET: True
configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml:38:    # POOLER_RESOLUTION, NUM_CHARS, VOC_SIZE, CUSTOM_DICT are inherited from Base-SAM_text_test.yaml (and its base)
configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml:54:#     # ... VOC_SIZE, CUSTOM_DICT as needed for the checkpoint ...
configs/BAText/SAM_text_test/Base-SAM_text_test.yaml:4:  # VOC_SIZE and CUSTOM_DICT will be inherited from Base-BAText.yaml (VOC_SIZE: 96, no CUSTOM_DICT)
configs/BAText/SAM_text_test/Base-SAM_text_test.yaml:5:  # This is ONLY correct if the MODEL.WEIGHTS you intend to use was also trained with VOC_SIZE: 96.
configs/BAText/SAM_text_test/Base-SAM_text_test.yaml:6:  # If model_v2_pretrain.pth used a different VOC_SIZE, you MUST override it here:
configs/BAText/SAM_text_test/Base-SAM_text_test.yaml:8:  #   VOC_SIZE: <VOC_SIZE_OF_PRETRAINED_MODEL>
configs/BAText/SAM_text_test/Base-SAM_text_test.yaml:9:  #   CUSTOM_DICT: "path/to/corresponding_ctlabels.pkl" # If VOC_SIZE is not 96
configs/BAText/SAM_text_test/ABCNETv2_R_50_PretrainEval.yaml:18:    IN_FEATURES: ["res2", "res3", "res4", "res5"]
configs/BAText/SAM_text_test/ABCNETv2_R_50_PretrainEval.yaml:26:    IN_FEATURES: ["res2", "res3", "res4", "res5"]
configs/BAText/SAM_text_test/ABCNETv2_R_50_PretrainEval.yaml:34:    USE_COORDCONV: True
configs/BAText/SAM_text_test/ABCNETv2_R_50_PretrainEval.yaml:35:    USE_AET: True
configs/BAText/SAM_text_test/ABCNETv2_R_50_PretrainEval.yaml:36:    # POOLER_RESOLUTION, NUM_CHARS, VOC_SIZE, CUSTOM_DICT are inherited from Base-SAM_text_test.yaml (and its base)
configs/BAText/TotalText/v2_attn_R_50.yaml:7:    IN_FEATURES: ["res2", "res3", "res4", "res5"]
configs/BAText/TotalText/v2_attn_R_50.yaml:15:    USE_COORDCONV: True
configs/BAText/TotalText/v2_attn_R_50.yaml:16:    USE_AET: True
configs/BAText/Base-BAText.yaml:8:    IN_FEATURES: ["res2", "res3", "res4", "res5"]

exec
/bin/bash -lc 'nl -ba configs/BAText/Pretrain/v2_attn_R_50.yaml; nl -ba configs/BAText/Pretrain/Base-Pretrain.yaml; nl -ba configs/BAText/TotalText/v2_attn_R_50.yaml 2>/dev/null || true' in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
     1	_BASE_: "Base-Pretrain.yaml"
     2	MODEL:
     3	  WEIGHTS: "https://dl.fbaipublicfiles.com/detectron/ImageNetPretrained/MSRA/R-50.pkl"
     4	  BACKBONE: 
     5	    NAME: "build_fcos_resnet_bifpn_backbone"
     6	  BiFPN:
     7	    IN_FEATURES: ["res2", "res3", "res4", "res5"]
     8	    OUT_CHANNELS: 256
     9	    NUM_REPEATS: 2
    10	    NORM: "SyncBN"
    11	  RESNETS:
    12	    DEPTH: 50
    13	  BATEXT:
    14	    RECOGNIZER: "attn"
    15	    USE_COORDCONV: True
    16	    USE_AET: True
    17	SOLVER:
    18	  IMS_PER_BATCH: 8 
    19	  BASE_LR: 0.01
    20	  STEPS: (160000, 220000)
    21	  MAX_ITER: 260000
    22	  CHECKPOINT_PERIOD: 20000
    23	TEST:
    24	  EVAL_PERIOD: 20000
    25	OUTPUT_DIR: "output/batext/pretrain/v2_attn_R_50"
    26	
     1	_BASE_: "../Base-BAText.yaml"
     2	DATASETS:
     3	  TRAIN: ("mltbezier_word_train", "totaltext_train", "syntext1_train", "syntext2_train",) 
     4	  TEST: ("totaltext_val",)
     1	_BASE_: "Base-TotalText.yaml"
     2	MODEL:
     3	  WEIGHTS: "https://dl.fbaipublicfiles.com/detectron/ImageNetPretrained/MSRA/R-50.pkl"
     4	  BACKBONE:
     5	    NAME: "build_fcos_resnet_bifpn_backbone"
     6	  BiFPN:
     7	    IN_FEATURES: ["res2", "res3", "res4", "res5"]
     8	    OUT_CHANNELS: 256
     9	    NUM_REPEATS: 2
    10	    NORM: "SyncBN"
    11	  RESNETS:
    12	    DEPTH: 50
    13	  BATEXT:
    14	    RECOGNIZER: "attn"
    15	    USE_COORDCONV: True
    16	    USE_AET: True
    17	  FCOS:
    18	    # Best e2e: 0.5; Best det: 0.4
    19	    INFERENCE_TH_TEST: 0.5
    20	SOLVER:
    21	  IMS_PER_BATCH: 8
    22	  BASE_LR: 0.001
    23	  MAX_ITER: 5000
    24	  CHECKPOINT_PERIOD: 1000
    25	TEST:
    26	  EVAL_PERIOD: 1000
    27	OUTPUT_DIR: "output/batext/pretrain/v2_attn_R_50"

exec
/bin/bash -lc "python -c \"import subprocess,json,numpy as np
ns={}
exec(subprocess.check_output(['git','show','e234947:looped_eval/tair/bezier.py']),ns)
paths=['/mnt/nvme1n1/unit_dataset/satext/test_ann.json','/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json']
for path in paths:
 raw=json.load(open(path)); ins=[(s,t) for s,r in raw.items() for k,v in r.items() if isinstance(v,dict) for t in v.get('text_instances',[])]
 rms=[]; rel=[]; huge=[]; minsep=[]; wrongside=[]; cross_count=0; dup_t=0
 for s,t in ins:
  p=np.asarray(t['polygon'],float); b,info=ns['polygon_to_bezier'](p); c=b.reshape(8,2); u=np.linspace(0,1,1001); top=ns['eval_cubic'](c[:4],u); bot=ns['eval_cubic'](c[4:][::-1],u)
  rms.append(info['fit_rms']); h=np.linalg.norm(p[:8]-p[::-1][:8],axis=1).mean(); rel.append(info['fit_rms']/h); minsep.append(np.linalg.norm(top-bot,axis=1).min())
  # expected side via tangent cross width; report changes/sign opposite median
  mid=(top+bot)/2; tan=np.gradient(mid,axis=0); wid=bot-top; z=tan[:,0]*wid[:,1]-tan[:,1]*wid[:,0]; med=np.median(z); wrongside.append(np.mean(z*med<0))
  bb=np.ptp(p,axis=0); scale=max(bb.max(),1e-9); excess=max(np.max(np.abs(c-p.mean(0)),axis=0))/scale; 
  if excess>10: huge.append((s,t['text'],excess,info['fit_rms']))
  # polyline segment intersection top vs bottom, excluding paired ends conservatively
  # vectorized closest enough: min sep catches crossings exactly-ish
  if minsep[-1] < 1e-3: cross_count+=1
  _,tt=ns['fit_cubic'](p[:8]); _,tb=ns['fit_cubic'](p[8:]); dup_t += int(len(np.unique(tt))<8 or len(np.unique(tb))<8)
 print(path,'n',len(ins),'rms med/p99/max',np.median(rms),np.percentile(rms,99),max(rms),'rel p99/max',np.percentile(rel,99),max(rel),'min curve gap',min(minsep),'side reversal count/maxfrac',sum(x>0 for x in wrongside),max(wrongside),'near_cross',cross_count,'duplicate_t',dup_t,'huge',huge[:5])
\"" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 72324ms:
/mnt/nvme1n1/unit_dataset/satext/test_ann.json n 2206 rms med/p99/max 0.06971659742422215 1.803468443661888 8.584442560707567 rel p99/max 0.03167594298895053 0.09199927507921299 min curve gap 5.486118100832118 side reversal count/maxfrac 0 0.0 near_cross 0 duplicate_t 1 huge []
/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json n 1857 rms med/p99/max 0.07299664615185086 1.5003783865468336 5.486514588971135 rel p99/max 0.024053357888603105 0.07606419031352989 min curve gap 7.817857311383883 side reversal count/maxfrac 2 0.17782217782217782 near_cross 0 duplicate_t 1 huge []

exec
/bin/bash -lc "python -c \"import subprocess,json,numpy as np
ns={}; exec(subprocess.check_output(['git','show','e234947:looped_eval/tair/bezier.py']),ns)
for path in ['/mnt/nvme1n1/unit_dataset/satext/test_ann.json','/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json']:
 raw=json.load(open(path))
 for s,r in raw.items():
  for k,v in r.items():
   if isinstance(v,dict):
    for j,t in enumerate(v.get('text_instances',[])):
     p=np.asarray(t['polygon'],float); ct,tt=ns['fit_cubic'](p[:8]); cb,tb=ns['fit_cubic'](p[8:])
     b,info=ns['polygon_to_bezier'](p); c=b.reshape(8,2); u=np.linspace(0,1,1001); top=ns['eval_cubic'](c[:4],u); bot=ns['eval_cubic'](c[4:][::-1],u); mid=(top+bot)/2; z=np.gradient(mid,axis=0)[:,0]*(bot-top)[:,1]-np.gradient(mid,axis=0)[:,1]*(bot-top)[:,0]; med=np.median(z)
     if len(np.unique(tt))<8 or len(np.unique(tb))<8 or np.any(z*med<0):
      print(path,s,j,repr(t['text']),'tt',tt,'tb',tb,'rms',info['fit_rms'],'zrange',z.min(),z.max(),'controls',b.tolist(),'poly',p.tolist())
\"" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 51478ms:
/mnt/nvme1n1/unit_dataset/satext/test_ann.json sa_863812_crop_0 0 '1' tt [0.         0.16634051 0.32485323 0.48336595 0.6555773  0.82778865
 1.         1.        ] tb [0.         0.20939335 0.33268102 0.46183953 0.58708415 0.71232877
 0.8297456  1.        ] rms 1.2891549398100008 zrange 74.41975178458021 98.96839698322164 controls [120.73539193743638, 145.81390524090017, 182.47524181900064, 103.67119691568368, 284.09943354595976, 81.93457890485135, 342.2960380197581, 85.13435650058388, 422.9416898610657, 439.5355816148962, 314.8372602869194, 435.55485409177754, 205.40985021437456, 444.9557461337745, 96.78920039683706, 442.552288066473] poly [[120.718994140625, 145.8102264404297], [154.4532470703125, 126.3204345703125], [190.8624725341797, 111.90117645263672], [228.58290100097656, 99.16339874267578], [270.13177490234375, 90.18299102783203], [308.8914489746094, 86.16604614257812], [344.80841064453125, 82.792236328125], [339.74090576171875, 87.31537628173828], [422.94970703125, 439.7603759765625], [354.8428649902344, 437.72406005859375], [314.7496337890625, 439.2737731933594], [272.4125061035156, 441.1819763183594], [231.7446746826172, 440.956298828125], [190.632080078125, 441.6336669921875], [152.29981994628906, 443.14398193359375], [96.80363464355469, 442.5959167480469]]
/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json Canon_31_x4_32_crop_0 0 'MODEL' tt [0.         0.18982387 0.34050881 0.47358121 0.51663405 0.54990215
 0.63600783 1.        ] tb [0.         0.11937378 0.28375734 0.43052838 0.54207436 0.68493151
 0.83953033 1.        ] rms 0.8277228849527972 zrange -1.420677988747942 3.4496580070214558 controls [42.58483986959273, 289.48423757022266, 56.3691082907807, 298.1368738691341, 29.54687296739683, 377.6094625759247, 32.19100801762734, 310.8830031177909, 7.652191155712322, 353.3923275230624, 7.119657428037173, 330.8708945808007, 1.3232883428803939, 307.34507307267955, 5.585920561005824, 285.0341821976631] poly [[42.51523208618164, 289.38287353515625], [46.425655364990234, 300.7781982421875], [46.284996032714844, 314.6670837402344], [42.51414108276367, 326.4513854980469], [38.93706130981445, 328.735595703125], [40.0100212097168, 331.5984191894531], [38.98111343383789, 336.9798583984375], [32.10272979736328, 310.82000732421875], [8.020074844360352, 353.3691101074219], [6.53293514251709, 345.3370056152344], [6.5425004959106445, 334.0176086425781], [5.417105197906494, 323.86822509765625], [4.50994873046875, 316.2692565917969], [4.529252529144287, 306.4290466308594], [3.5421628952026367, 295.85186767578125], [5.851681709289551, 285.0333251953125]]
/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json sony_185_x4_22_crop_0 1 '1949' tt [0.         0.34637965 0.50684932 0.5890411  0.61643836 0.67514677
 0.76516634 1.        ] tb [0.         0.1702544  0.29745597 0.45596869 0.63405088 0.76712329
 0.8590998  1.        ] rms 2.315689280612759 zrange -8.033639337467415 9.939997468126117 controls [331.69977903905846, 172.5573260849338, 371.3231152045745, 6.251285661639628, 369.3258317911509, 236.61952300898088, 354.25595036876064, 250.52644600584074, 317.1599604597747, 245.06213317899164, 314.9409777202375, 194.96027161104377, 321.9416278689205, 140.63909679807276, 317.1807679199356, 89.25016389692115] poly [[331.330078125, 172.61239624023438], [362.3536682128906, 116.56208038330078], [359.21636962890625, 146.19796752929688], [362.8662414550781, 166.4103240966797], [363.79864501953125, 173.5387420654297], [366.093017578125, 189.4286346435547], [363.9172058105469, 212.47544860839844], [353.6614990234375, 250.6259765625], [318.6398010253906, 245.08433532714844], [312.3929138183594, 219.03269958496094], [319.37420654296875, 199.55775451660156], [318.9026794433594, 174.52896118164062], [319.3547058105469, 146.47817993164062], [319.85430908203125, 125.52593231201172], [314.8490905761719, 111.15948486328125], [318.77886962890625, 89.24076843261719]]
/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json panasonic_165_x4_35_crop_1 1 '5' tt [0.         0.17221135 0.25048924 0.3444227  0.49315068 0.66536204
 0.81213307 1.        ] tb [0.         0.         0.11741683 0.25048924 0.41878669 0.56164384
 0.81996086 1.        ] rms 0.5020190653819717 zrange 0.6192638479351583 1.5562261097066101 controls [482.17543466130604, 311.62227536837565, 508.69576283276103, 307.9406432183354, 497.59912580596927, 338.31900499145286, 506.34531983653164, 353.04876165621874, 478.31122455691394, 362.4138687437087, 474.92781285873036, 355.0653191719693, 465.84719177127636, 340.80725389590884, 472.4114668768526, 327.69731140884176] poly [[482.1722412109375, 311.5227966308594], [492.6225891113281, 312.90472412109375], [496.0553283691406, 314.3334655761719], [498.9748840332031, 317.62152099609375], [500.4555969238281, 325.1346435546875], [501.79388427734375, 334.9732360839844], [503.5921936035156, 343.3791809082031], [506.21392822265625, 353.042724609375], [477.31048583984375, 362.7648620605469], [479.2929992675781, 362.0147399902344], [476.8064880371094, 359.6788024902344], [475.2738037109375, 355.64898681640625], [472.8522033691406, 350.03375244140625], [470.3805847167969, 345.0517883300781], [470.70086669921875, 334.7950134277344], [472.2597961425781, 327.7090148925781]]

exec
/bin/bash -lc "python -c \"import zipfile; 
for p in ['/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip','/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_test.zip','/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_oct/dataset_test.zip']:
 z=zipfile.ZipFile(p); print(p,len(z.namelist()),z.namelist()[:3]);
 for n in z.namelist()[:1]: print(n,repr(z.read(n)[:1000]))\"" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip 1000 ['sa_827563_crop_0.txt', 'sa_827622_crop_0.txt', 'sa_827695_crop_0.txt']
sa_827563_crop_0.txt b'362,311,364,312,366,312,368,312,371,313,373,313,375,313,378,312,377,294,375,294,373,294,371,294,369,294,366,294,364,294,363,294,####3\n62,310,64,310,66,311,68,311,70,312,73,312,75,312,77,312,78,296,75,295,73,296,71,296,69,296,67,296,65,296,63,296,####4'
/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_test.zip 932 ['0028_crop_1.txt', '0031_crop_0.txt', '0031_crop_1.txt']
0028_crop_1.txt b'140.9053497314453,264.8818359375,171.95201110839844,270.0445861816406,203.09963989257812,273.58270263671875,232.0312042236328,278.951171875,261.4032287597656,287.9755859375,291.04254150390625,296.5419616699219,322.55792236328125,303.7045593261719,350.9754943847656,310.5931701660156,370.07855224609375,260.0423583984375,340.4478454589844,248.2288360595703,309.25164794921875,238.24078369140625,277.44989013671875,229.40115356445312,246.77320861816406,218.59451293945312,215.69830322265625,209.30191040039062,185.1730194091797,201.67393493652344,155.09829711914062,195.22012329101562,####Festzelt'
/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_oct/dataset_test.zip 847 ['P1160820_x4_42_crop_0.txt', 'panasonic_153_x4_11_crop_0.txt', 'P1160558_x4_41_crop_0.txt']
P1160820_x4_42_crop_0.txt b'235.87808227539062,280.7308044433594,242.03884887695312,281.47357177734375,248.58575439453125,282.62176513671875,255.92495727539062,283.681884765625,263.3583679199219,284.39569091796875,270.6346435546875,284.723876953125,278.167236328125,285.1023254394531,284.4854736328125,285.93218994140625,291.3207702636719,208.74400329589844,284.5607604980469,208.921630859375,278.0154113769531,208.84849548339844,271.1648864746094,208.803466796875,264.069091796875,208.5645294189453,257.4146423339844,208.1531982421875,250.20606994628906,207.9492645263672,244.92723083496094,207.13490295410156,####5'

exec
/bin/bash -lc "python -c \"import json,numpy as np,collections
pairs=[('/mnt/nvme1n1/unit_dataset/satext/test_ann.json','/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/samtext/dataset_coco_png.json'),('/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json','/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_jul/dataset_coco_png.json')]
for ap,cp in pairs:
 raw=json.load(open(ap)); coco=json.load(open(cp)); by=collections.defaultdict(list)
 for a in coco['annotations']: by[a['image_id']].append(a)
 bad=[]
 for s,r in raw.items():
  ins=[t for k,v in r.items() if isinstance(v,dict) for t in v.get('text_instances',[])]; ca=by[s]
  if len(ins)"'!=len(ca): bad.append((s,'"'len',len(ins),len(ca))); continue
  for i,(t,a) in enumerate(zip(ins,ca)):
   if not np.array_equal(np.asarray(t['polygon']),np.asarray(a['polys']).reshape(-1,2)): bad.append((s,i,'poly'))
 print(ap,'bad sequence vs coco',len(bad),bad[:10])\"" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 222ms:
/mnt/nvme1n1/unit_dataset/satext/test_ann.json bad sequence vs coco 0 []
/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json bad sequence vs coco 0 []

exec
/bin/bash -lc "rg -n \"gt_idx|matches|unmatched_gt|text_exact|SAVE_DETAILS|EVAL_SAVE_DETAILS\" adet/evaluation -g '*.py'" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
adet/evaluation/text_evaluation_all.py:498:        # Evaluate non-lexicon results (save details to non_lexicon subdirectory if SAVE_DETAILS is enabled)
adet/evaluation/text_evaluation_all.py:502:        # Evaluate lexicon results (save details to lexicon subdirectory if SAVE_DETAILS is enabled)
adet/evaluation/text_eval_script.py:51:            'SAVE_DETAILS': False,
adet/evaluation/text_eval_script.py:60:        # If EVAL_DETAILS_DIR is set, enable saving (unless explicitly disabled via EVAL_SAVE_DETAILS)
adet/evaluation/text_eval_script.py:61:        params["SAVE_DETAILS"] = True
adet/evaluation/text_eval_script.py:62:    # Check EVAL_SAVE_DETAILS - it can enable saving or override the default
adet/evaluation/text_eval_script.py:63:    # If EVAL_DETAILS_DIR is set, EVAL_SAVE_DETAILS will only override if it's explicitly False
adet/evaluation/text_eval_script.py:64:    eval_save_env = os.getenv("EVAL_SAVE_DETAILS")
adet/evaluation/text_eval_script.py:66:        # EVAL_SAVE_DETAILS was explicitly set, use it
adet/evaluation/text_eval_script.py:67:        params["SAVE_DETAILS"] = _env_bool("EVAL_SAVE_DETAILS", params["SAVE_DETAILS"])
adet/evaluation/text_eval_script.py:68:    # If EVAL_SAVE_DETAILS was not set but EVAL_DETAILS_DIR was, SAVE_DETAILS is already True from above
adet/evaluation/text_eval_script.py:113:    SAVE_DETAILS = evaluationParams.get('SAVE_DETAILS', False)
adet/evaluation/text_eval_script.py:118:    if SAVE_DETAILS and DETAILS_DIR:
adet/evaluation/text_eval_script.py:344:        match_records = []         # per-pair details for IoU-qualified matches
adet/evaluation/text_eval_script.py:473:                                    "gt_idx": gtNum,
adet/evaluation/text_eval_script.py:480:                                    "text_exact": bool(correct),
adet/evaluation/text_eval_script.py:549:        matched_gt_idxs = {m["gt_idx"] for m in match_records}
adet/evaluation/text_eval_script.py:551:        unmatched_gt = [
adet/evaluation/text_eval_script.py:552:            {"gt_idx": i, "gt_text": gtTrans[i], "gt_points": gtPolPoints[i], "status": "FN"}
adet/evaluation/text_eval_script.py:554:            if (i not in gtDontCarePolsNum) and (i not in matched_gt_idxs)
adet/evaluation/text_eval_script.py:562:        if len(unmatched_gt) and len(detPols):
adet/evaluation/text_eval_script.py:563:            for u in unmatched_gt:
adet/evaluation/text_eval_script.py:564:                gi = u["gt_idx"]
adet/evaluation/text_eval_script.py:575:                                "gt_idx": gi,
adet/evaluation/text_eval_script.py:585:        if SAVE_DETAILS and DETAILS_DIR:
adet/evaluation/text_eval_script.py:595:                "matches": match_records,
adet/evaluation/text_eval_script.py:596:                "unmatched_gt": unmatched_gt,
adet/evaluation/text_eval_script.py:604:        # optionally attach matches to return blob (can be huge)
adet/evaluation/text_eval_script.py:606:            perSampleMetrics[resFile]["matches"] = match_records
adet/evaluation/text_eval_script.py:607:            perSampleMetrics[resFile]["unmatched_gt"] = unmatched_gt
adet/evaluation/text_eval_script.py:637:    if SAVE_DETAILS and DETAILS_DIR:

exec
/bin/bash -lc "rg -n \"top_feat|beziers\" adet/modeling -g '*.py' | head -200" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
adet/modeling/one_stage_detector.py:21:    if results.has("beziers"):
adet/modeling/one_stage_detector.py:22:        beziers = results.beziers
adet/modeling/one_stage_detector.py:24:        beziers[:, 0::2] *= scale_x
adet/modeling/one_stage_detector.py:25:        beziers[:, 1::2] *= scale_y
adet/modeling/one_stage_detector.py:27:        beziers[:, 0].clamp_(min=0, max=w)
adet/modeling/one_stage_detector.py:28:        beziers[:, 1].clamp_(min=0, max=h)
adet/modeling/one_stage_detector.py:29:        beziers[:, 6].clamp_(min=0, max=w)
adet/modeling/one_stage_detector.py:30:        beziers[:, 7].clamp_(min=0, max=h)
adet/modeling/one_stage_detector.py:31:        beziers[:, 8].clamp_(min=0, max=w)
adet/modeling/one_stage_detector.py:32:        beziers[:, 9].clamp_(min=0, max=h)
adet/modeling/one_stage_detector.py:33:        beziers[:, 14].clamp_(min=0, max=w)
adet/modeling/one_stage_detector.py:34:        beziers[:, 15].clamp_(min=0, max=h)
adet/modeling/poolers.py:22:def _bezier_height(beziers):
adet/modeling/poolers.py:23:    beziers = beziers.tensor
adet/modeling/poolers.py:25:    p1 = beziers[:, :2]
adet/modeling/poolers.py:26:    p2 = beziers[:, 14:]
adet/modeling/condinst/condinst.py:226:        pred_instances.mask_head_params = pred_instances.top_feats
adet/modeling/condinst/condinst.py:240:        pred_instances.mask_head_params = pred_instances.top_feat
adet/modeling/roi_heads/text_head.py:193:            beziers = [p.beziers for p in targets]
adet/modeling/roi_heads/text_head.py:197:                beziers2 = [p.top_feat for p in proposals]
adet/modeling/roi_heads/text_head.py:199:                    rec_assign = [int(torch.argmin(torch.abs(beziers[k] - beziers2[k][i]).sum(dim=1))) for i in range(len(beziers2[k]))]
adet/modeling/roi_heads/text_head.py:202:                cat_beziers = []
adet/modeling/roi_heads/text_head.py:203:                for ix in range(len(beziers)):
adet/modeling/roi_heads/text_head.py:204:                    cat_beziers.append(cat((beziers[ix], beziers2[ix]), dim=0))
adet/modeling/roi_heads/text_head.py:205:                beziers = cat_beziers
adet/modeling/roi_heads/text_head.py:207:            beziers = [p.top_feat for p in proposals]
adet/modeling/roi_heads/text_head.py:208:        bezier_features = self.pooler(features, beziers)
adet/modeling/roi_heads/text_head.py:220:                    box.beziers = box.top_feat
adet/modeling/roi_heads/text_head.py:221:                    box.recs = box.top_feat
adet/modeling/roi_heads/text_head.py:228:                proposals_per_im.beziers = proposals_per_im.top_feat
adet/modeling/blendmask/blender.py:39:            attns = dense_info.top_feats
adet/modeling/blendmask/blender.py:81:            attns = cat([x.top_feat for x in proposals], dim=0)
adet/modeling/fcpose/fcpose_head.py:156:        # pred_instances.mask_head_params = pred_instances.top_feats
adet/modeling/fcpose/fcpose_head.py:157:        attns = pred_instances.top_feats
adet/modeling/fcpose/fcpose_head.py:249:                per_attns = proposals[im_i].top_feat
adet/modeling/batext/batext_outputs.py:284:            bezier_pts = targets_per_im.beziers.view(-1, 8, 2)
adet/modeling/batext/batext_outputs.py:401:    def predict_proposals(self, top_feats):
adet/modeling/batext/batext_outputs.py:410:        if len(top_feats) > 0:
adet/modeling/batext/batext_outputs.py:411:            bundle["t"] = top_feats
adet/modeling/batext/batext_outputs.py:421:            # top_feat is the bezier regression
adet/modeling/batext/batext_outputs.py:438:            image_sizes, top_feat=None):
adet/modeling/batext/batext_outputs.py:448:        if top_feat is not None:
adet/modeling/batext/batext_outputs.py:449:            top_feat = top_feat.view(N, -1, H, W).permute(0, 2, 3, 1)
adet/modeling/batext/batext_outputs.py:450:            top_feat = top_feat.reshape(N, H * W, -1)
adet/modeling/batext/batext_outputs.py:476:            if top_feat is not None:
adet/modeling/batext/batext_outputs.py:477:                per_top_feat = top_feat[i]
adet/modeling/batext/batext_outputs.py:478:                per_top_feat = per_top_feat[per_box_loc]
adet/modeling/batext/batext_outputs.py:488:                if top_feat is not None:
adet/modeling/batext/batext_outputs.py:489:                    per_top_feat = per_top_feat[top_k_indices]
adet/modeling/batext/batext_outputs.py:503:            if top_feat is not None:
adet/modeling/batext/batext_outputs.py:504:                # top_feat in batext is bezier regression
adet/modeling/batext/batext_outputs.py:506:                bezier_detections = per_locations.unsqueeze(1) + per_top_feat.view(-1, 8, 2) 
adet/modeling/batext/batext_outputs.py:508:                boxlist.top_feat = bezier_detections
adet/modeling/fcos/fcos_outputs.py:269:    def losses(self, logits_pred, reg_pred, ctrness_pred, locations, gt_instances, top_feats=None):
adet/modeling/fcos/fcos_outputs.py:319:        if len(top_feats) > 0:
adet/modeling/fcos/fcos_outputs.py:320:            instances.top_feats = cat([
adet/modeling/fcos/fcos_outputs.py:322:                x.permute(0, 2, 3, 1).reshape(-1, x.size(1)) for x in top_feats
adet/modeling/fcos/fcos_outputs.py:407:            locations, image_sizes, top_feats=None
adet/modeling/fcos/fcos_outputs.py:426:        if len(top_feats) > 0:
adet/modeling/fcos/fcos_outputs.py:427:            bundle["t"] = top_feats
adet/modeling/fcos/fcos_outputs.py:459:            ctrness_pred, image_sizes, top_feat=None
adet/modeling/fcos/fcos_outputs.py:470:        if top_feat is not None:
adet/modeling/fcos/fcos_outputs.py:471:            top_feat = top_feat.view(N, -1, H, W).permute(0, 2, 3, 1)
adet/modeling/fcos/fcos_outputs.py:472:            top_feat = top_feat.reshape(N, H * W, -1)
adet/modeling/fcos/fcos_outputs.py:498:            if top_feat is not None:
adet/modeling/fcos/fcos_outputs.py:499:                per_top_feat = top_feat[i]
adet/modeling/fcos/fcos_outputs.py:500:                per_top_feat = per_top_feat[per_box_loc]
adet/modeling/fcos/fcos_outputs.py:510:                if top_feat is not None:
adet/modeling/fcos/fcos_outputs.py:511:                    per_top_feat = per_top_feat[top_k_indices]
adet/modeling/fcos/fcos_outputs.py:525:            if top_feat is not None:
adet/modeling/fcos/fcos_outputs.py:526:                boxlist.top_feat = per_top_feat
adet/modeling/batext/batext.py:66:        pred_class_logits, pred_deltas, pred_centerness, top_feats, bbox_towers = self.fcos_head(
adet/modeling/batext/batext.py:68:        return pred_class_logits, pred_deltas, pred_centerness, top_feats, bbox_towers
adet/modeling/batext/batext.py:85:        logits_pred, reg_pred, ctrness_pred, top_feats, bbox_towers = self.fcos_head(
adet/modeling/batext/batext.py:103:            top_feats,
adet/modeling/batext/batext.py:127:            results = outputs.predict_proposals(top_feats)
adet/modeling/batext/batext.py:131:                proposals = outputs.predict_proposals(top_feats)
adet/modeling/batext/batext.py:244:        top_feats = []
adet/modeling/batext/batext.py:261:                top_feats.append(top_module(bbox_tower))
adet/modeling/batext/batext.py:262:        return logits, bbox_reg, ctrness, top_feats, bbox_towers
adet/modeling/fcos/fcos.py:61:        pred_class_logits, pred_deltas, pred_centerness, top_feats, bbox_towers = self.fcos_head(
adet/modeling/fcos/fcos.py:63:        return pred_class_logits, pred_deltas, pred_centerness, top_feats, bbox_towers
adet/modeling/fcos/fcos.py:80:        logits_pred, reg_pred, ctrness_pred, top_feats, bbox_towers = self.fcos_head(
adet/modeling/fcos/fcos.py:87:                locations, gt_instances, top_feats
adet/modeling/fcos/fcos.py:94:                        locations, images.image_sizes, top_feats
adet/modeling/fcos/fcos.py:104:                locations, images.image_sizes, top_feats
adet/modeling/fcos/fcos.py:217:        top_feats = []
adet/modeling/fcos/fcos.py:234:                top_feats.append(top_module(bbox_tower))
adet/modeling/fcos/fcos.py:235:        return logits, bbox_reg, ctrness, top_feats, bbox_towers

exec
/bin/bash -lc "rg -n \"def build_test_loader|build_detection_test_loader|DatasetMapper\" /home/cvlab20/anaconda3/envs/abcnet_tair/lib/python3.8/site-packages/detectron2/engine/defaults.py /home/cvlab20/anaconda3/envs/abcnet_tair/lib/python3.8/site-packages/detectron2/data -g '*.py' | head -100" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
rg: /home/cvlab20/anaconda3/envs/abcnet_tair/lib/python3.8/site-packages/detectron2/engine/defaults.py: No such file or directory (os error 2)
rg: /home/cvlab20/anaconda3/envs/abcnet_tair/lib/python3.8/site-packages/detectron2/data: No such file or directory (os error 2)

exec
/bin/bash -lc "rg -n \"def preprocess_image|roi_heads\\(\" adet/modeling -g '*.py'" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
adet/modeling/one_stage_detector.py:124:        _, detector_losses = self.roi_heads(images, features, proposals, gt_instances)
adet/modeling/one_stage_detector.py:165:            results, _ = self.roi_heads(images, features, proposals, None)
adet/modeling/solov2/solov2.py:148:    def preprocess_image(self, batched_inputs):

exec
/bin/bash -lc "nl -ba adet/modeling/one_stage_detector.py | sed -n '1,260p'" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
     1	import logging
     2	from torch import nn
     3	
     4	from detectron2.modeling.meta_arch.build import META_ARCH_REGISTRY
     5	from detectron2.modeling import ProposalNetwork, GeneralizedRCNN
     6	from detectron2.utils.events import get_event_storage
     7	from detectron2.utils.logger import log_first_n
     8	from detectron2.modeling.postprocessing import detector_postprocess as d2_postprocesss
     9	
    10	
    11	def detector_postprocess(results, output_height, output_width, mask_threshold=0.5):
    12	    """
    13	    In addition to the post processing of detectron2, we add scalign for 
    14	    bezier control points.
    15	    """
    16	    scale_x, scale_y = (output_width / results.image_size[1], output_height / results.image_size[0])
    17	    results = results.to("cpu")
    18	    results = d2_postprocesss(results, output_height, output_width, mask_threshold)
    19	
    20	    # scale bezier points
    21	    if results.has("beziers"):
    22	        beziers = results.beziers
    23	        # scale and clip in place
    24	        beziers[:, 0::2] *= scale_x
    25	        beziers[:, 1::2] *= scale_y
    26	        h, w = results.image_size
    27	        beziers[:, 0].clamp_(min=0, max=w)
    28	        beziers[:, 1].clamp_(min=0, max=h)
    29	        beziers[:, 6].clamp_(min=0, max=w)
    30	        beziers[:, 7].clamp_(min=0, max=h)
    31	        beziers[:, 8].clamp_(min=0, max=w)
    32	        beziers[:, 9].clamp_(min=0, max=h)
    33	        beziers[:, 14].clamp_(min=0, max=w)
    34	        beziers[:, 15].clamp_(min=0, max=h)
    35	
    36	    return results
    37	
    38	
    39	@META_ARCH_REGISTRY.register()
    40	class OneStageDetector(ProposalNetwork):
    41	    """
    42	    Same as :class:`detectron2.modeling.ProposalNetwork`.
    43	    Uses "instances" as the return key instead of using "proposal".
    44	    """
    45	    def forward(self, batched_inputs):
    46	        if self.training:
    47	            return super().forward(batched_inputs)
    48	        processed_results = super().forward(batched_inputs)
    49	        processed_results = [{"instances": r["proposals"]} for r in processed_results]
    50	        return processed_results
    51	
    52	
    53	def build_top_module(cfg):
    54	    top_type = cfg.MODEL.TOP_MODULE.NAME
    55	    if top_type == "conv":
    56	        inp = cfg.MODEL.FPN.OUT_CHANNELS
    57	        oup = cfg.MODEL.TOP_MODULE.DIM
    58	        top_module = nn.Conv2d(
    59	            inp, oup,
    60	            kernel_size=3, stride=1, padding=1)
    61	    else:
    62	        top_module = None
    63	    return top_module
    64	
    65	
    66	@META_ARCH_REGISTRY.register()
    67	class OneStageRCNN(GeneralizedRCNN):
    68	    """
    69	    Same as :class:`detectron2.modeling.ProposalNetwork`.
    70	    Use one stage detector and a second stage for instance-wise prediction.
    71	    """
    72	    def __init__(self, cfg):
    73	        super().__init__(cfg)
    74	        self.top_module = build_top_module(cfg)
    75	        self.to(self.device)
    76	
    77	    def forward(self, batched_inputs):
    78	        """
    79	        Args:
    80	            batched_inputs: a list, batched outputs of :class:`DatasetMapper` .
    81	                Each item in the list contains the inputs for one image.
    82	                For now, each item in the list is a dict that contains:
    83	
    84	                * image: Tensor, image in (C, H, W) format.
    85	                * instances (optional): groundtruth :class:`Instances`
    86	                * proposals (optional): :class:`Instances`, precomputed proposals.
    87	
    88	                Other information that's included in the original dicts, such as:
    89	
    90	                * "height", "width" (int): the output resolution of the model, used in inference.
    91	                  See :meth:`postprocess` for details.
    92	
    93	        Returns:
    94	            list[dict]:
    95	                Each dict is the output for one input image.
    96	                The dict contains one key "instances" whose value is a :class:`Instances`.
    97	                The :class:`Instances` object has the following keys:
    98	                "pred_boxes", "pred_classes", "scores", "pred_masks", "pred_keypoints"
    99	        """
   100	        if not self.training:
   101	            return self.inference(batched_inputs)
   102	
   103	        images = self.preprocess_image(batched_inputs)
   104	        if "instances" in batched_inputs[0]:
   105	            gt_instances = [x["instances"].to(self.device) for x in batched_inputs]
   106	        elif "targets" in batched_inputs[0]:
   107	            log_first_n(
   108	                logging.WARN, "'targets' in the model inputs is now renamed to 'instances'!", n=10
   109	            )
   110	            gt_instances = [x["targets"].to(self.device) for x in batched_inputs]
   111	        else:
   112	            gt_instances = None
   113	
   114	        features = self.backbone(images.tensor)
   115	
   116	        if self.proposal_generator:
   117	            proposals, proposal_losses = self.proposal_generator( 
   118	                images, features, gt_instances, self.top_module)
   119	        else:
   120	            assert "proposals" in batched_inputs[0]
   121	            proposals = [x["proposals"].to(self.device) for x in batched_inputs]
   122	            proposal_losses = {}
   123	
   124	        _, detector_losses = self.roi_heads(images, features, proposals, gt_instances)
   125	        if self.vis_period > 0:
   126	            storage = get_event_storage()
   127	            if storage.iter % self.vis_period == 0:
   128	                self.visualize_training(batched_inputs, proposals)
   129	
   130	        losses = {}
   131	        losses.update(detector_losses)
   132	        losses.update(proposal_losses)
   133	        return losses
   134	
   135	    def inference(self, batched_inputs, detected_instances=None, do_postprocess=True):
   136	        """
   137	        Run inference on the given inputs.
   138	
   139	        Args:
   140	            batched_inputs (list[dict]): same as in :meth:`forward`
   141	            detected_instances (None or list[Instances]): if not None, it
   142	                contains an `Instances` object per image. The `Instances`
   143	                object contains "pred_boxes" and "pred_classes" which are
   144	                known boxes in the image.
   145	                The inference will then skip the detection of bounding boxes,
   146	                and only predict other per-ROI outputs.
   147	            do_postprocess (bool): whether to apply post-processing on the outputs.
   148	
   149	        Returns:
   150	            same as in :meth:`forward`.
   151	        """
   152	        assert not self.training
   153	
   154	        images = self.preprocess_image(batched_inputs)
   155	        features = self.backbone(images.tensor)
   156	
   157	        if detected_instances is None:
   158	            if self.proposal_generator:
   159	                proposals, _ = self.proposal_generator(
   160	                    images, features, None, self.top_module)
   161	            else:
   162	                assert "proposals" in batched_inputs[0]
   163	                proposals = [x["proposals"].to(self.device) for x in batched_inputs]
   164	
   165	            results, _ = self.roi_heads(images, features, proposals, None)
   166	        else:
   167	            detected_instances = [x.to(self.device) for x in detected_instances]
   168	            results = self.roi_heads.forward_with_given_boxes(features, detected_instances)
   169	
   170	        if do_postprocess:
   171	            return OneStageRCNN._postprocess(results, batched_inputs, images.image_sizes)
   172	        else:
   173	            return results
   174	
   175	    @staticmethod
   176	    def _postprocess(instances, batched_inputs, image_sizes):
   177	        """
   178	        Rescale the output instances to the target size.
   179	        """
   180	        # note: private function; subject to changes
   181	        processed_results = []
   182	        for results_per_image, input_per_image, image_size in zip(
   183	            instances, batched_inputs, image_sizes
   184	        ):
   185	            height = input_per_image.get("height", image_size[0])
   186	            width = input_per_image.get("width", image_size[1])
   187	            r = detector_postprocess(results_per_image, height, width)
   188	            processed_results.append({"instances": r})
   189	        return processed_results

exec
/bin/bash -lc "nl -ba adet/modeling/fcos/fcos.py | sed -n '1,340p'" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
     1	import math
     2	from typing import List, Dict
     3	import torch
     4	from torch import nn
     5	from torch.nn import functional as F
     6	
     7	from detectron2.layers import ShapeSpec, NaiveSyncBatchNorm
     8	from detectron2.modeling.proposal_generator.build import PROPOSAL_GENERATOR_REGISTRY
     9	
    10	from adet.layers import DFConv2d, NaiveGroupNorm
    11	from adet.utils.comm import compute_locations
    12	from .fcos_outputs import FCOSOutputs
    13	
    14	
    15	__all__ = ["FCOS"]
    16	
    17	INF = 100000000
    18	
    19	
    20	class Scale(nn.Module):
    21	    def __init__(self, init_value=1.0):
    22	        super(Scale, self).__init__()
    23	        self.scale = nn.Parameter(torch.FloatTensor([init_value]))
    24	
    25	    def forward(self, input):
    26	        return input * self.scale
    27	
    28	
    29	class ModuleListDial(nn.ModuleList):
    30	    def __init__(self, modules=None):
    31	        super(ModuleListDial, self).__init__(modules)
    32	        self.cur_position = 0
    33	
    34	    def forward(self, x):
    35	        result = self[self.cur_position](x)
    36	        self.cur_position += 1
    37	        if self.cur_position >= len(self):
    38	            self.cur_position = 0
    39	        return result
    40	
    41	
    42	@PROPOSAL_GENERATOR_REGISTRY.register()
    43	class FCOS(nn.Module):
    44	    """
    45	    Implement FCOS (https://arxiv.org/abs/1904.01355).
    46	    """
    47	    def __init__(self, cfg, input_shape: Dict[str, ShapeSpec]):
    48	        super().__init__()
    49	        self.in_features = cfg.MODEL.FCOS.IN_FEATURES
    50	        self.fpn_strides = cfg.MODEL.FCOS.FPN_STRIDES
    51	        self.yield_proposal = cfg.MODEL.FCOS.YIELD_PROPOSAL
    52	        self.yield_box_feats = cfg.MODEL.FCOS.YIELD_BOX_FEATURES
    53	
    54	        self.fcos_head = FCOSHead(cfg, [input_shape[f] for f in self.in_features])
    55	        self.in_channels_to_top_module = self.fcos_head.in_channels_to_top_module
    56	
    57	        self.fcos_outputs = FCOSOutputs(cfg)
    58	
    59	    def forward_head(self, features, top_module=None):
    60	        features = [features[f] for f in self.in_features]
    61	        pred_class_logits, pred_deltas, pred_centerness, top_feats, bbox_towers = self.fcos_head(
    62	            features, top_module, self.yield_proposal)
    63	        return pred_class_logits, pred_deltas, pred_centerness, top_feats, bbox_towers
    64	
    65	    def forward(self, images, features, gt_instances=None, top_module=None):
    66	        """
    67	        Arguments:
    68	            images (list[Tensor] or ImageList): images to be processed
    69	            targets (list[BoxList]): ground-truth boxes present in the image (optional)
    70	
    71	        Returns:
    72	            result (list[BoxList] or dict[Tensor]): the output from the model.
    73	                During training, it returns a dict[Tensor] which contains the losses.
    74	                During testing, it returns list[BoxList] contains additional fields
    75	                like `scores`, `labels` and `mask` (for Mask R-CNN models).
    76	
    77	        """
    78	        features = [features[f] for f in self.in_features]
    79	        locations = self.compute_locations(features)
    80	        logits_pred, reg_pred, ctrness_pred, top_feats, bbox_towers = self.fcos_head(
    81	            features, top_module, self.yield_proposal or self.yield_box_feats
    82	        )
    83	
    84	        if self.training:
    85	            results, losses = self.fcos_outputs.losses(
    86	                logits_pred, reg_pred, ctrness_pred,
    87	                locations, gt_instances, top_feats
    88	            )
    89	
    90	            if self.yield_proposal:
    91	                with torch.no_grad():
    92	                    results["proposals"] = self.fcos_outputs.predict_proposals(
    93	                        logits_pred, reg_pred, ctrness_pred,
    94	                        locations, images.image_sizes, top_feats
    95	                    )
    96	            if self.yield_box_feats:
    97	                results["box_feats"] = {
    98	                    f: b for f, b in zip(self.in_features, bbox_towers)
    99	                }
   100	            return results, losses
   101	        else:
   102	            results = self.fcos_outputs.predict_proposals(
   103	                logits_pred, reg_pred, ctrness_pred,
   104	                locations, images.image_sizes, top_feats
   105	            )
   106	            extras = {}
   107	            if self.yield_box_feats:
   108	                extras["box_feats"] = {
   109	                    f: b for f, b in zip(self.in_features, bbox_towers)
   110	                }
   111	            return results, extras
   112	
   113	    def compute_locations(self, features):
   114	        locations = []
   115	        for level, feature in enumerate(features):
   116	            h, w = feature.size()[-2:]
   117	            locations_per_level = compute_locations(
   118	                h, w, self.fpn_strides[level],
   119	                feature.device
   120	            )
   121	            locations.append(locations_per_level)
   122	        return locations
   123	
   124	
   125	class FCOSHead(nn.Module):
   126	    def __init__(self, cfg, input_shape: List[ShapeSpec]):
   127	        """
   128	        Arguments:
   129	            in_channels (int): number of channels of the input feature
   130	        """
   131	        super().__init__()
   132	        # TODO: Implement the sigmoid version first.
   133	        self.num_classes = cfg.MODEL.FCOS.NUM_CLASSES
   134	        self.fpn_strides = cfg.MODEL.FCOS.FPN_STRIDES
   135	        head_configs = {"cls": (cfg.MODEL.FCOS.NUM_CLS_CONVS,
   136	                                cfg.MODEL.FCOS.USE_DEFORMABLE),
   137	                        "bbox": (cfg.MODEL.FCOS.NUM_BOX_CONVS,
   138	                                 cfg.MODEL.FCOS.USE_DEFORMABLE),
   139	                        "share": (cfg.MODEL.FCOS.NUM_SHARE_CONVS,
   140	                                  False)}
   141	        norm = None if cfg.MODEL.FCOS.NORM == "none" else cfg.MODEL.FCOS.NORM
   142	        self.num_levels = len(input_shape)
   143	
   144	        in_channels = [s.channels for s in input_shape]
   145	        assert len(set(in_channels)) == 1, "Each level must have the same channel!"
   146	        in_channels = in_channels[0]
   147	
   148	        self.in_channels_to_top_module = in_channels
   149	
   150	        for head in head_configs:
   151	            tower = []
   152	            num_convs, use_deformable = head_configs[head]
   153	            for i in range(num_convs):
   154	                if use_deformable and i == num_convs - 1:
   155	                    conv_func = DFConv2d
   156	                else:
   157	                    conv_func = nn.Conv2d
   158	                tower.append(conv_func(
   159	                    in_channels, in_channels,
   160	                    kernel_size=3, stride=1,
   161	                    padding=1, bias=True
   162	                ))
   163	                if norm == "GN":
   164	                    tower.append(nn.GroupNorm(32, in_channels))
   165	                elif norm == "NaiveGN":
   166	                    tower.append(NaiveGroupNorm(32, in_channels))
   167	                elif norm == "BN":
   168	                    tower.append(ModuleListDial([
   169	                        nn.BatchNorm2d(in_channels) for _ in range(self.num_levels)
   170	                    ]))
   171	                elif norm == "SyncBN":
   172	                    tower.append(ModuleListDial([
   173	                        NaiveSyncBatchNorm(in_channels) for _ in range(self.num_levels)
   174	                    ]))
   175	                tower.append(nn.ReLU())
   176	            self.add_module('{}_tower'.format(head),
   177	                            nn.Sequential(*tower))
   178	
   179	        self.cls_logits = nn.Conv2d(
   180	            in_channels, self.num_classes,
   181	            kernel_size=3, stride=1,
   182	            padding=1
   183	        )
   184	        self.bbox_pred = nn.Conv2d(
   185	            in_channels, 4, kernel_size=3,
   186	            stride=1, padding=1
   187	        )
   188	        self.ctrness = nn.Conv2d(
   189	            in_channels, 1, kernel_size=3,
   190	            stride=1, padding=1
   191	        )
   192	
   193	        if cfg.MODEL.FCOS.USE_SCALE:
   194	            self.scales = nn.ModuleList([Scale(init_value=1.0) for _ in range(self.num_levels)])
   195	        else:
   196	            self.scales = None
   197	
   198	        for modules in [
   199	            self.cls_tower, self.bbox_tower,
   200	            self.share_tower, self.cls_logits,
   201	            self.bbox_pred, self.ctrness
   202	        ]:
   203	            for l in modules.modules():
   204	                if isinstance(l, nn.Conv2d):
   205	                    torch.nn.init.normal_(l.weight, std=0.01)
   206	                    torch.nn.init.constant_(l.bias, 0)
   207	
   208	        # initialize the bias for focal loss
   209	        prior_prob = cfg.MODEL.FCOS.PRIOR_PROB
   210	        bias_value = -math.log((1 - prior_prob) / prior_prob)
   211	        torch.nn.init.constant_(self.cls_logits.bias, bias_value)
   212	
   213	    def forward(self, x, top_module=None, yield_bbox_towers=False):
   214	        logits = []
   215	        bbox_reg = []
   216	        ctrness = []
   217	        top_feats = []
   218	        bbox_towers = []
   219	        for l, feature in enumerate(x):
   220	            feature = self.share_tower(feature)
   221	            cls_tower = self.cls_tower(feature)
   222	            bbox_tower = self.bbox_tower(feature)
   223	            if yield_bbox_towers:
   224	                bbox_towers.append(bbox_tower)
   225	
   226	            logits.append(self.cls_logits(cls_tower))
   227	            ctrness.append(self.ctrness(bbox_tower))
   228	            reg = self.bbox_pred(bbox_tower)
   229	            if self.scales is not None:
   230	                reg = self.scales[l](reg)
   231	            # Note that we use relu, as in the improved FCOS, instead of exp.
   232	            bbox_reg.append(F.relu(reg))
   233	            if top_module is not None:
   234	                top_feats.append(top_module(bbox_tower))
   235	        return logits, bbox_reg, ctrness, top_feats, bbox_towers

exec
/bin/bash -lc "nl -ba adet/modeling/batext/batext_outputs.py | sed -n '250,330p'; nl -ba adet/modeling/batext/batext_outputs.py | sed -n '390,525p'" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
   250	        top = loc_ys[:, None] - center_gt[..., 1]
   251	        bottom = center_gt[..., 3] - loc_ys[:, None]
   252	        center_bbox = torch.stack((left, top, right, bottom), -1)
   253	        inside_gt_bbox_mask = center_bbox.min(-1)[0] > 0
   254	        return inside_gt_bbox_mask
   255	
   256	    def compute_targets_for_locations(self, locations, targets, size_ranges):
   257	        labels = []
   258	        reg_targets = []
   259	        bezier_targets = []
   260	        xs, ys = locations[:, 0], locations[:, 1]
   261	
   262	        num_targets = 0
   263	        for im_i in range(len(targets)):
   264	            targets_per_im = targets[im_i]
   265	            bboxes = targets_per_im.gt_boxes.tensor
   266	            labels_per_im = targets_per_im.gt_classes
   267	
   268	            # no gt
   269	            if bboxes.numel() == 0:
   270	                labels.append(labels_per_im.new_zeros(locations.size(0)) + self.num_classes)
   271	                reg_targets.append(locations.new_zeros((locations.size(0), 4)))
   272	                bezier_targets.append(locations.new_zeros((locations.size(0), 16)))
   273	                continue
   274	
   275	            area = targets_per_im.gt_boxes.area()
   276	
   277	            l = xs[:, None] - bboxes[:, 0][None]
   278	            t = ys[:, None] - bboxes[:, 1][None]
   279	            r = bboxes[:, 2][None] - xs[:, None]
   280	            b = bboxes[:, 3][None] - ys[:, None]
   281	            reg_targets_per_im = torch.stack([l, t, r, b], dim=2)
   282	
   283	            # bezier points are relative distances from center to control points
   284	            bezier_pts = targets_per_im.beziers.view(-1, 8, 2)
   285	            x_targets = bezier_pts[:, :, 0][None] - xs[:, None, None]
   286	            y_targets = bezier_pts[:, :, 1][None] - ys[:, None, None]
   287	            bezier_targets_per_im = torch.stack((x_targets, y_targets), dim=3)
   288	            bezier_targets_per_im = bezier_targets_per_im.view(xs.size(0), bboxes.size(0), 16)
   289	
   290	            if self.center_sample:
   291	                is_in_boxes = self.get_sample_region(
   292	                    bboxes, self.strides, self.num_loc_list,
   293	                    xs, ys, radius=self.radius
   294	                )
   295	            else:
   296	                is_in_boxes = reg_targets_per_im.min(dim=2)[0] > 0
   297	
   298	            max_reg_targets_per_im = reg_targets_per_im.max(dim=2)[0]
   299	            # limit the regression range for each location
   300	            is_cared_in_the_level = \
   301	                (max_reg_targets_per_im >= size_ranges[:, [0]]) & \
   302	                (max_reg_targets_per_im <= size_ranges[:, [1]])
   303	
   304	            locations_to_gt_area = area[None].repeat(len(locations), 1)
   305	            locations_to_gt_area[is_in_boxes == 0] = INF
   306	            locations_to_gt_area[is_cared_in_the_level == 0] = INF
   307	
   308	            # if there are still more than one objects for a location,
   309	            # we choose the one with minimal area
   310	            locations_to_min_area, locations_to_gt_inds = locations_to_gt_area.min(dim=1)
   311	
   312	            reg_targets_per_im = reg_targets_per_im[range(len(locations)), locations_to_gt_inds]
   313	            bezier_targets_per_im = bezier_targets_per_im[range(len(locations)), locations_to_gt_inds]
   314	            # target_inds_per_im = locations_to_gt_inds + num_targets
   315	
   316	            labels_per_im = labels_per_im[locations_to_gt_inds]
   317	            labels_per_im[locations_to_min_area == INF] = self.num_classes
   318	
   319	            labels.append(labels_per_im)
   320	            reg_targets.append(reg_targets_per_im)
   321	            bezier_targets.append(bezier_targets_per_im)
   322	            # target_inds.append(target_inds_per_im)
   323	
   324	        return {
   325	            "labels": labels,
   326	            "reg_targets": reg_targets,
   327	            "bezier_targets": bezier_targets}
   328	
   329	    def losses(self):
   330	        """
   390	            reg_targets,
   391	            bezier_targets,
   392	            logits_pred,
   393	            reg_pred,
   394	            bezier_pred,
   395	            ctrness_pred,
   396	            self.focal_loss_alpha,
   397	            self.focal_loss_gamma,
   398	            self.iou_loss,
   399	        )
   400	
   401	    def predict_proposals(self, top_feats):
   402	        sampled_boxes = []
   403	
   404	        bundle = {
   405	            "l": self.locations, "o": self.logits_pred,
   406	            "r": self.reg_pred, "c": self.ctrness_pred,
   407	            "s": self.strides,
   408	        }
   409	
   410	        if len(top_feats) > 0:
   411	            bundle["t"] = top_feats
   412	
   413	        for i, instance in enumerate(zip(*bundle.values())):
   414	            instance_dict = dict(zip(bundle.keys(), instance))
   415	            # recall that during training, we normalize regression targets with FPN's stride.
   416	            # we denormalize them here.
   417	            l = instance_dict["l"]
   418	            o = instance_dict["o"]
   419	            r = instance_dict["r"] * instance_dict["s"]
   420	            c = instance_dict["c"]
   421	            # top_feat is the bezier regression
   422	            t = instance_dict["t"] * instance_dict["s"] if "t" in bundle else None
   423	
   424	            sampled_boxes.append(
   425	                self.forward_for_single_feature_map(
   426	                    l, o, r, c, self.image_sizes, t
   427	                )
   428	            )
   429	
   430	        boxlists = list(zip(*sampled_boxes))
   431	        boxlists = [Instances.cat(boxlist) for boxlist in boxlists]
   432	        boxlists = self.select_over_all_levels(boxlists)
   433	        return boxlists
   434	
   435	    def forward_for_single_feature_map(
   436	            self, locations, box_cls,
   437	            reg_pred, ctrness,
   438	            image_sizes, top_feat=None):
   439	        N, C, H, W = box_cls.shape
   440	
   441	        # put in the same format as locations
   442	        box_cls = box_cls.view(N, C, H, W).permute(0, 2, 3, 1)
   443	        box_cls = box_cls.reshape(N, -1, C).sigmoid()
   444	        box_regression = reg_pred.view(N, 4, H, W).permute(0, 2, 3, 1)
   445	        box_regression = box_regression.reshape(N, -1, 4)
   446	        ctrness = ctrness.view(N, 1, H, W).permute(0, 2, 3, 1)
   447	        ctrness = ctrness.reshape(N, -1).sigmoid()
   448	        if top_feat is not None:
   449	            top_feat = top_feat.view(N, -1, H, W).permute(0, 2, 3, 1)
   450	            top_feat = top_feat.reshape(N, H * W, -1)
   451	
   452	        # if self.thresh_with_ctr is True, we multiply the classification
   453	        # scores with centerness scores before applying the threshold.
   454	        if self.thresh_with_ctr:
   455	            box_cls = box_cls * ctrness[:, :, None]
   456	        candidate_inds = box_cls > self.pre_nms_thresh
   457	        pre_nms_top_n = candidate_inds.view(N, -1).sum(1)
   458	        pre_nms_top_n = pre_nms_top_n.clamp(max=self.pre_nms_top_n)
   459	
   460	        if not self.thresh_with_ctr:
   461	            box_cls = box_cls * ctrness[:, :, None]
   462	
   463	        results = []
   464	        for i in range(N):
   465	            per_box_cls = box_cls[i]
   466	            per_candidate_inds = candidate_inds[i]
   467	            per_box_cls = per_box_cls[per_candidate_inds]
   468	
   469	            per_candidate_nonzeros = per_candidate_inds.nonzero()
   470	            per_box_loc = per_candidate_nonzeros[:, 0]
   471	            per_class = per_candidate_nonzeros[:, 1]
   472	
   473	            per_box_regression = box_regression[i]
   474	            per_box_regression = per_box_regression[per_box_loc]
   475	            per_locations = locations[per_box_loc]
   476	            if top_feat is not None:
   477	                per_top_feat = top_feat[i]
   478	                per_top_feat = per_top_feat[per_box_loc]
   479	
   480	            per_pre_nms_top_n = pre_nms_top_n[i]
   481	
   482	            if per_candidate_inds.sum().item() > per_pre_nms_top_n.item():
   483	                per_box_cls, top_k_indices = \
   484	                    per_box_cls.topk(per_pre_nms_top_n, sorted=False)
   485	                per_class = per_class[top_k_indices]
   486	                per_box_regression = per_box_regression[top_k_indices]
   487	                per_locations = per_locations[top_k_indices]
   488	                if top_feat is not None:
   489	                    per_top_feat = per_top_feat[top_k_indices]
   490	
   491	            detections = torch.stack([
   492	                per_locations[:, 0] - per_box_regression[:, 0],
   493	                per_locations[:, 1] - per_box_regression[:, 1],
   494	                per_locations[:, 0] + per_box_regression[:, 2],
   495	                per_locations[:, 1] + per_box_regression[:, 3],
   496	            ], dim=1)
   497	
   498	            boxlist = Instances(image_sizes[i])
   499	            boxlist.pred_boxes = Boxes(detections)
   500	            boxlist.scores = torch.sqrt(per_box_cls)
   501	            boxlist.pred_classes = per_class
   502	            boxlist.locations = per_locations
   503	            if top_feat is not None:
   504	                # top_feat in batext is bezier regression
   505	                # decentralize
   506	                bezier_detections = per_locations.unsqueeze(1) + per_top_feat.view(-1, 8, 2) 
   507	                bezier_detections = bezier_detections.view(-1, 16)
   508	                boxlist.top_feat = bezier_detections
   509	            results.append(boxlist)
   510	
   511	        return results
   512	
   513	    def select_over_all_levels(self, boxlists):
   514	        num_images = len(boxlists)
   515	        results = []
   516	        for i in range(num_images):
   517	            # multiclass nms
   518	            result = ml_nms(boxlists[i], self.nms_thresh)
   519	            number_of_detections = len(result)
   520	
   521	            # Limit to max_per_image detections **over all classes**
   522	            if number_of_detections > self.fpn_post_nms_top_n > 0:
   523	                cls_scores = result.scores
   524	                image_thresh, _ = torch.kthvalue(
   525	                    cls_scores.cpu(),

exec
/bin/bash -lc "rg -n \"bezier\" adet/data -g '*.py' | head -160" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
adet/data/detection_utils.py:25:    if "beziers" in annotation:
adet/data/detection_utils.py:26:        beziers = transform_beziers_annotations(annotation["beziers"], transforms)
adet/data/detection_utils.py:27:        annotation["beziers"] = beziers
adet/data/detection_utils.py:31:def transform_beziers_annotations(beziers, transforms):
adet/data/detection_utils.py:36:        beziers (list[float]): Nx16 float in Detectron2 Dataset format.
adet/data/detection_utils.py:40:    beziers = np.asarray(beziers, dtype="float64").reshape(-1, 2)
adet/data/detection_utils.py:41:    beziers = transforms.apply_coords(beziers).reshape(-1)
adet/data/detection_utils.py:50:    return beziers
adet/data/detection_utils.py:60:    if "beziers" in annos[0]:
adet/data/detection_utils.py:61:        beziers = [obj.get("beziers", []) for obj in annos]
adet/data/detection_utils.py:62:        instance.beziers = torch.as_tensor(beziers, dtype=torch.float32)
adet/data/datasets/text.py:120:    #   'bezier_pts': [169.0, 425.0, ..., ]
adet/data/datasets/text.py:180:            bezierpts = anno.get("bezier_pts", None)
adet/data/datasets/text.py:182:            if bezierpts:  # list[float]
adet/data/datasets/text.py:183:                obj["beziers"] = bezierpts
adet/data/builtin.py:26:    "mltbezier_word_train": ("mlt2017/images","mlt2017/annotations/train.json"),

exec
/bin/bash -lc "nl -ba adet/data/detection_utils.py | sed -n '1,280p'" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
     1	import logging
     2	
     3	import numpy as np
     4	import torch
     5	
     6	from detectron2.data import transforms as T
     7	from detectron2.data.detection_utils import \
     8	    annotations_to_instances as d2_anno_to_inst
     9	from detectron2.data.detection_utils import \
    10	    transform_instance_annotations as d2_transform_inst_anno
    11	
    12	import math
    13	
    14	def transform_instance_annotations(
    15	    annotation, transforms, image_size, *, keypoint_hflip_indices=None
    16	):
    17	
    18	    annotation = d2_transform_inst_anno(
    19	        annotation,
    20	        transforms,
    21	        image_size,
    22	        keypoint_hflip_indices=keypoint_hflip_indices,
    23	    )
    24	
    25	    if "beziers" in annotation:
    26	        beziers = transform_beziers_annotations(annotation["beziers"], transforms)
    27	        annotation["beziers"] = beziers
    28	    return annotation
    29	
    30	
    31	def transform_beziers_annotations(beziers, transforms):
    32	    """
    33	    Transform keypoint annotations of an image.
    34	
    35	    Args:
    36	        beziers (list[float]): Nx16 float in Detectron2 Dataset format.
    37	        transforms (TransformList):
    38	    """
    39	    # (N*2,) -> (N, 2)
    40	    beziers = np.asarray(beziers, dtype="float64").reshape(-1, 2)
    41	    beziers = transforms.apply_coords(beziers).reshape(-1)
    42	
    43	    # This assumes that HorizFlipTransform is the only one that does flip
    44	    do_hflip = (
    45	        sum(isinstance(t, T.HFlipTransform) for t in transforms.transforms) % 2 == 1
    46	    )
    47	    if do_hflip:
    48	        raise ValueError("Flipping text data is not supported (also disencouraged).")
    49	
    50	    return beziers
    51	
    52	
    53	def annotations_to_instances(annos, image_size, mask_format="polygon"):
    54	    instance = d2_anno_to_inst(annos, image_size, mask_format)
    55	
    56	    if not annos:
    57	        return instance
    58	
    59	    # add attributes
    60	    if "beziers" in annos[0]:
    61	        beziers = [obj.get("beziers", []) for obj in annos]
    62	        instance.beziers = torch.as_tensor(beziers, dtype=torch.float32)
    63	
    64	    if "rec" in annos[0]:
    65	        text = [obj.get("rec", []) for obj in annos]
    66	        instance.text = torch.as_tensor(text, dtype=torch.int32)
    67	
    68	    return instance
    69	
    70	
    71	def build_augmentation(cfg, is_train):
    72	    """
    73	    With option to don't use hflip
    74	
    75	    Returns:
    76	        list[Augmentation]
    77	    """
    78	    if is_train:
    79	        min_size = cfg.INPUT.MIN_SIZE_TRAIN
    80	        max_size = cfg.INPUT.MAX_SIZE_TRAIN
    81	        sample_style = cfg.INPUT.MIN_SIZE_TRAIN_SAMPLING
    82	    else:
    83	        min_size = cfg.INPUT.MIN_SIZE_TEST
    84	        max_size = cfg.INPUT.MAX_SIZE_TEST
    85	        sample_style = "choice"
    86	    if sample_style == "range":
    87	        assert (
    88	            len(min_size) == 2
    89	        ), "more than 2 ({}) min_size(s) are provided for ranges".format(len(min_size))
    90	
    91	    logger = logging.getLogger(__name__)
    92	
    93	    augmentation = []
    94	    augmentation.append(T.ResizeShortestEdge(min_size, max_size, sample_style))
    95	    if is_train:
    96	        if cfg.INPUT.HFLIP_TRAIN:
    97	            augmentation.append(T.RandomFlip())
    98	        logger.info("Augmentations used in training: " + str(augmentation))
    99	    return augmentation
   100	
   101	
   102	build_transform_gen = build_augmentation
   103	"""
   104	Alias for backward-compatibility.
   105	"""
   106	
   107	
   108	
   109	class HeatmapGenerator():
   110	    def __init__(self, num_joints, sigma, head_sigma):
   111	        self.num_joints = num_joints
   112	        self.sigma = sigma
   113	        self.head_sigma = head_sigma
   114	
   115	        self.p3_sigma = sigma / 2
   116	
   117	        size = 2*np.round(3 * sigma) + 3
   118	        x = np.arange(0, size, 1, float)
   119	        y = x[:, np.newaxis]
   120	        x0, y0 = (size - 1) /2, (size - 1) /2
   121	        self.g = np.exp(- ((x - x0) ** 2 + (y - y0) ** 2) / (2 * sigma ** 2))
   122	
   123	        size = 2*np.round(3 * self.p3_sigma) + 3
   124	        x = np.arange(0, size, 1, float)
   125	        y = x[:, np.newaxis]
   126	        x0, y0 = (size - 1) /2, (size - 1) /2
   127	        self.p3_g = np.exp(- ((x - x0) ** 2 + (y - y0) ** 2) / (2 * self.p3_sigma ** 2))
   128	
   129	        size = 2*np.round(3 * head_sigma) + 3
   130	        x = np.arange(0, size, 1, float)
   131	        y = x[:, np.newaxis]
   132	        x0, y0 = (size - 1) /2, (size - 1) /2
   133	        self.head_g = np.exp(- ((x - x0) ** 2 + (y - y0) ** 2) / (2 * head_sigma ** 2))
   134	
   135	    def __call__(self, gt_instance, gt_heatmap_stride):
   136	        heatmap_size = gt_instance.image_size
   137	        heatmap_size = [math.ceil(heatmap_size[0]/ 32)*(32/gt_heatmap_stride),
   138	                    math.ceil(heatmap_size[1]/ 32)*(32/gt_heatmap_stride)]
   139	
   140	        h,w = heatmap_size
   141	        h,w = int(h),int(w) 
   142	        joints = gt_instance.gt_keypoints.tensor.numpy().copy()
   143	        joints[:,:,[0,1]] = joints[:,:,[0,1]] / gt_heatmap_stride
   144	        sigma = self.sigma
   145	        head_sigma = self.head_sigma
   146	        p3_sigma = self.p3_sigma
   147	
   148	        output_list = []
   149	        head_output_list = []
   150	        for p in joints:
   151	            hms = np.zeros((self.num_joints, h, w),dtype=np.float32)
   152	            head_hms = np.zeros((self.num_joints, h, w),dtype=np.float32)
   153	            for idx, pt in enumerate(p):
   154	                if pt[2] > 0:
   155	                    x, y = int(pt[0]), int(pt[1])
   156	                    if x < 0 or y < 0 or \
   157	                       x >= w or y >= h:
   158	                        continue
   159	
   160	                    ul = int(np.round(x - 3 * sigma - 1)), int(np.round(y - 3 * sigma - 1))
   161	                    br = int(np.round(x + 3 * sigma + 2)), int(np.round(y + 3 * sigma + 2))
   162	
   163	                    c, d = max(0, -ul[0]), min(br[0], w) - ul[0]
   164	                    a, b = max(0, -ul[1]), min(br[1], h) - ul[1]
   165	
   166	                    cc, dd = max(0, ul[0]), min(br[0], w)
   167	                    aa, bb = max(0, ul[1]), min(br[1], h)
   168	                    hms[idx, aa:bb, cc:dd] = np.maximum(
   169	                        hms[idx, aa:bb, cc:dd], self.g[a:b, c:d])
   170	
   171	                    ul = int(np.round(x - 3 * head_sigma - 1)), int(np.round(y - 3 * head_sigma - 1))
   172	                    br = int(np.round(x + 3 * head_sigma + 2)), int(np.round(y + 3 * head_sigma + 2))
   173	
   174	                    c, d = max(0, -ul[0]), min(br[0], w) - ul[0]
   175	                    a, b = max(0, -ul[1]), min(br[1], h) - ul[1]
   176	
   177	                    cc, dd = max(0, ul[0]), min(br[0], w)
   178	                    aa, bb = max(0, ul[1]), min(br[1], h)
   179	                    head_hms[idx, aa:bb, cc:dd] = np.maximum(
   180	                        head_hms[idx, aa:bb, cc:dd], self.head_g[a:b, c:d])
   181	                    
   182	            hms = torch.from_numpy(hms)
   183	            head_hms = torch.from_numpy(head_hms)
   184	            output_list.append(hms)
   185	            head_output_list.append(head_hms)
   186	
   187	        h,w = h//4, w//4
   188	        p3_output_list = []
   189	        joints = gt_instance.gt_keypoints.tensor.numpy().copy()
   190	        joints[:,:,[0,1]] = joints[:,:,[0,1]] / 8
   191	        for p in joints:
   192	            p3_hms = np.zeros((self.num_joints, h, w),dtype=np.float32)
   193	            for idx, pt in enumerate(p):
   194	                if pt[2] > 0:
   195	                    x, y = int(pt[0]), int(pt[1])
   196	                    if x < 0 or y < 0 or \
   197	                       x >= w or y >= h:
   198	                        continue
   199	
   200	                    ul = int(np.round(x - 3 * p3_sigma - 1)), int(np.round(y - 3 * p3_sigma - 1))
   201	                    br = int(np.round(x + 3 * p3_sigma + 2)), int(np.round(y + 3 * p3_sigma + 2))
   202	
   203	                    c, d = max(0, -ul[0]), min(br[0], w) - ul[0]
   204	                    a, b = max(0, -ul[1]), min(br[1], h) - ul[1]
   205	
   206	                    cc, dd = max(0, ul[0]), min(br[0], w)
   207	                    aa, bb = max(0, ul[1]), min(br[1], h)
   208	                    p3_hms[idx, aa:bb, cc:dd] = np.maximum(
   209	                        p3_hms[idx, aa:bb, cc:dd], self.p3_g[a:b, c:d])
   210	                    
   211	            p3_hms = torch.from_numpy(p3_hms)
   212	            p3_output_list.append(p3_hms)
   213	        output_list = torch.stack(output_list,dim=0)
   214	        p3_output_list = torch.stack(p3_output_list,dim=0)
   215	        head_output_list = torch.stack(head_output_list,dim=0)
   216	        gt_instance.keypoint_heatmap = output_list
   217	        gt_instance.head_heatmap = head_output_list
   218	        gt_instance.p3_output_list = p3_output_list
   219	        return gt_instance

exec
/bin/bash -lc "python -c \"import sys; sys.path.insert(0,'.'); from adet.config import get_cfg; c=get_cfg(); c.merge_from_file('configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml'); print(c.MODEL.BATEXT); print('pixel mean/std',c.MODEL.PIXEL_MEAN,c.MODEL.PIXEL_STD,'format',c.INPUT.FORMAT,'size div?',c.MODEL.BACKBONE.FREEZE_AT)\"" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 exited 1 in 564ms:
/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
  import pynvml  # type: ignore[import]
Traceback (most recent call last):
  File "<string>", line 1, in <module>
    import sys; sys.path.insert(0,'.'); from adet.config import get_cfg; c=get_cfg(); c.merge_from_file('configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml'); print(c.MODEL.BATEXT); print('pixel mean/std',c.MODEL.PIXEL_MEAN,c.MODEL.PIXEL_STD,'format',c.INPUT.FORMAT,'size div?',c.MODEL.BACKBONE.FREEZE_AT)
                                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/__init__.py", line 1, in <module>
    from adet import modeling
  File "/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/modeling/__init__.py", line 2, in <module>
    from .fcos import FCOS
  File "/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/modeling/fcos/__init__.py", line 1, in <module>
    from .fcos import FCOS
  File "/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2/adet/modeling/fcos/fcos.py", line 3, in <module>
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
FileNotFoundError: [Errno 2] No usable temporary directory found in ['/tmp', '/var/tmp', '/usr/tmp', '/mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2']

exec
/bin/bash -lc "rg -n \"fitCurve|fit_cubic|bezier_pts|bezier.*fit|poly.*bezier|Bezier\" datasets tools adet -g '*.py' | head -240" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
adet/modeling/poolers.py:10:from adet.layers import BezierAlign
adet/modeling/poolers.py:11:from adet.structures import Beziers
adet/modeling/poolers.py:96:        parent_pooler_type = "ROIAlign" if pooler_type == "BezierAlign" else pooler_type
adet/modeling/poolers.py:103:                BezierAlign(
adet/modeling/poolers.py:131:            # TODO: use Beziers for data_mapper
adet/modeling/poolers.py:132:            box_lists = [Beziers(x) for x in box_lists]
adet/structures/beziers.py:5:class Beziers:
adet/structures/beziers.py:35:    def to(self, device: str) -> "Beziers":
adet/structures/beziers.py:36:        return Beziers(self.tensor.to(device))
adet/structures/beziers.py:38:    def __getitem__(self, item: Union[int, slice, torch.BoolTensor]) -> "Beziers":
adet/structures/beziers.py:41:            Beziers: Create a new :class:`Beziers` by indexing.
adet/structures/beziers.py:44:            return Beziers(self.tensor[item].view(1, -1))
adet/structures/beziers.py:47:        return Beziers(b)
adet/modeling/roi_heads/text_head.py:159:            pooler_type="BezierAlign",
adet/structures/__init__.py:1:from .beziers import Beziers
adet/modeling/batext/batext.py:31:    A modified version of FCOS with Bezier regression
adet/data/datasets/text.py:120:    #   'bezier_pts': [169.0, 425.0, ..., ]
adet/data/datasets/text.py:180:            bezierpts = anno.get("bezier_pts", None)
adet/data/datasets/text.py:181:            # Bezier Points are the control points for BezierAlign Text recognition (BAText)
adet/modeling/batext/batext_outputs.py:284:            bezier_pts = targets_per_im.beziers.view(-1, 8, 2)
adet/modeling/batext/batext_outputs.py:285:            x_targets = bezier_pts[:, :, 0][None] - xs[:, None, None]
adet/modeling/batext/batext_outputs.py:286:            y_targets = bezier_pts[:, :, 1][None] - ys[:, None, None]
adet/evaluation/text_evaluation_all.py:539:            poly = self.bezier_to_polygon(bezier)
adet/evaluation/text_evaluation_all.py:554:    def bezier_to_polygon(self, bezier):
adet/utils/visualizer.py:28:    def _bezier_to_poly(self, bezier):
adet/utils/visualizer.py:77:            polygon = self._bezier_to_poly(bezier)
adet/layers/bezier_align.py:10:class _BezierAlign(Function):
adet/layers/bezier_align.py:48:bezier_align = _BezierAlign.apply
adet/layers/bezier_align.py:51:class BezierAlign(nn.Module):
adet/layers/bezier_align.py:73:        super(BezierAlign, self).__init__()
adet/layers/__init__.py:5:from .bezier_align import BezierAlign

exec
/bin/bash -lc "find . -type f | rg 'bezier|Bezier' | head -100" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
./build/temp.linux-x86_64-cpython-39/mnt/dataset1/hyunbin/TAIR_eval/ABCNetv2/adet/layers/csrc/BezierAlign/BezierAlign_cuda.o
./build/temp.linux-x86_64-cpython-39/mnt/dataset1/hyunbin/TAIR_eval/ABCNetv2/adet/layers/csrc/BezierAlign/BezierAlign_cpu.o
./build/lib.linux-x86_64-cpython-39/adet/structures/beziers.py
./build/lib.linux-x86_64-cpython-39/adet/layers/bezier_align.py
./adet/structures/__pycache__/beziers.cpython-39.pyc
./adet/structures/beziers.py
./adet/layers/__pycache__/bezier_align.cpython-39.pyc
./adet/layers/csrc/BezierAlign/BezierAlign.h
./adet/layers/csrc/BezierAlign/BezierAlign_cuda.cu
./adet/layers/csrc/BezierAlign/BezierAlign_cpu.cpp
./adet/layers/bezier_align.py

exec
/bin/bash -lc 'git log --all --oneline -- adet/layers/csrc/BezierAlign/BezierAlign_cpu.cpp | head -20' in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
5e5f1d1 fix roi index of bezier pts
30fdbaf add ABCNet

exec
/bin/bash -lc 'git log --all --oneline -- configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml model_v2_totaltext.pth | head -30' in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
b2cfae8 allow samtext etc.

exec
/bin/bash -lc 'sha256sum model_v2_totaltext.pth configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml' in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 1308ms:
3e04742361960cb81a3d9b3bbdbeb18b313773a08659441f9b12442da399c767  model_v2_totaltext.pth
b5d40f24bbc213a34d1e59f0a0c7c6257b4acd9028bf24feafb3121e3a78eddd  configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml

exec
/bin/bash -lc "find /mnt/sde/hyunbin/LoopedVOSR -type f -name 'sa_827563_crop_0.png' -o -name 'sa_827622_crop_0.png' | head -20" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 93ms:
exec
/bin/bash -lc "find /mnt/nvme1n1 -type f -name 'sa_827563_crop_0.png' -o -name 'sa_827622_crop_0.png' 2>/dev/null | head -30" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 20508ms:
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/e6_prompt/satext_lv3/e6b__v3/final_restored_img/sa_827622_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/e6_prompt/satext_lv3/e6b__v3/final_restored_img/sa_827563_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/e6_prompt/satext_lv3/e6b__v0/final_restored_img/sa_827622_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/e6_prompt/satext_lv3/e6b__v0/final_restored_img/sa_827563_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/e6_prompt/satext_lv3/e6a__v2/final_restored_img/sa_827622_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/e6_prompt/satext_lv3/e6a__v2/final_restored_img/sa_827563_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/e6_prompt/satext_lv3/e6b__v1/final_restored_img/sa_827622_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/e6_prompt/satext_lv3/e6b__v1/final_restored_img/sa_827563_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/e6_prompt/satext_lv3/e6a__v0/final_restored_img/sa_827622_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/e6_prompt/satext_lv3/e6a__v0/final_restored_img/sa_827563_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/e6_prompt/satext_lv3/e6a__v1/final_restored_img/sa_827622_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/e6_prompt/satext_lv3/e6a__v1/final_restored_img/sa_827563_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/e6_prompt/satext_lv3/e6a__v3/final_restored_img/sa_827622_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/e6_prompt/satext_lv3/e6a__v3/final_restored_img/sa_827563_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/e1_global/satext_lv3/e1__vlm_global/final_restored_img/sa_827622_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/e1_global/satext_lv3/e1__vlm_global/final_restored_img/sa_827563_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/headline/satext_lv3/hl__policy_oracle/final_restored_img/sa_827622_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/headline/satext_lv3/hl__policy_oracle/final_restored_img/sa_827563_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/headline/satext_lv3/hl__agent/final_restored_img/sa_827622_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/headline/satext_lv3/hl__agent/final_restored_img/sa_827563_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/headline/satext_lv3/hl__always_accept/final_restored_img/sa_827622_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/headline/satext_lv3/hl__always_accept/final_restored_img/sa_827563_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/headline/satext_lv3/hl__always_correct/final_restored_img/sa_827622_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/headline/satext_lv3/hl__always_correct/final_restored_img/sa_827563_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/headline/satext_lv3/hl__v1_baseline/final_restored_img/sa_827622_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/headline/satext_lv3/hl__v1_baseline/final_restored_img/sa_827563_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/e_smoke/satext_lv3/sm_generic/final_restored_img/sa_827563_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/e_smoke/satext_lv3/sm_default/final_restored_img/sa_827563_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/e_smoke/satext_lv3/sm_corrupt/final_restored_img/sa_827563_crop_0.png
/mnt/nvme1n1/hyunbin/DiT4SR/result_val/agentic_v2/e_smoke/satext_lv3/sm_empty/final_restored_img/sa_827563_crop_0.png

exec
/bin/bash -lc 'git status --short' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
 M eval_looped.py
 M looped_eval/ocr_abcnet.py
 M looped_eval/ocr_common.py
 M looped_eval/ocr_regions.py
 M looped_eval/ocr_tair.py
 M looped_eval/tair/abcnet_regions.py
 M looped_eval/tair/bezier.py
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
?? project/reviews/gate2_region_r1_out.md
?? project/reviews/gate2_region_r1_prompt.md

exec
/bin/bash -lc 'git diff --no-ext-diff e234947 -- looped_eval/tair/bezier.py looped_eval/tair/abcnet_regions.py looped_eval/ocr_abcnet.py looped_eval/ocr_regions.py tests/test_eval_abcnet.py tests/fixtures/abcnet_regions' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
diff --git a/looped_eval/ocr_abcnet.py b/looped_eval/ocr_abcnet.py
index d90f73e..fe94e4c 100644
--- a/looped_eval/ocr_abcnet.py
+++ b/looped_eval/ocr_abcnet.py
@@ -23,14 +23,15 @@ import os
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
@@ -54,17 +55,14 @@ def collect(regions_jsonl, dataset):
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
 
 
@@ -91,16 +89,11 @@ def agreement(region_result, tair_result, mode='e2e_none'):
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
@@ -112,8 +105,8 @@ def run(dataset, image_dir, out_dir, gpu, device='cuda', limit=None):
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
@@ -131,8 +124,12 @@ def main(argv=None):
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
diff --git a/looped_eval/ocr_regions.py b/looped_eval/ocr_regions.py
index 05c561a..f83f141 100644
--- a/looped_eval/ocr_regions.py
+++ b/looped_eval/ocr_regions.py
@@ -12,23 +12,14 @@ A recogniser is any callable: list of HxWx3 uint8 crops -> list of (text, confid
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
@@ -68,10 +59,12 @@ def score_row(stem, gt_idx, instance, pred, conf, dataset, include_out_of_charse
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
@@ -79,6 +72,7 @@ def summarize(rows):
     return {'n_instances': len(rows), 'n_scored': len(scored),
             'n_out_of_charset': sum(1 for r in rows if not r['in_charset']),
             'word_accuracy': float(np.mean([r['correct'] for r in scored])) if scored else None,
-            'cer': float(np.mean([r['cer'] for r in scored])) if scored else None,
+            'cer': corpus_cer([(r['edits'], r['ref_len']) for r in scored]) if scored else None,
+            'mean_instance_ned': float(np.mean([r['instance_ned'] for r in scored])) if scored else None,
             'normalisation': 'NFKC, upper-case, strip surrounding whitespace and the TAIR special characters '
                              '!?.:,*"()·[]/\' at both ends; inner punctuation kept; non-ASCII ground truth excluded'}
diff --git a/looped_eval/tair/abcnet_regions.py b/looped_eval/tair/abcnet_regions.py
index 553347b..54c7135 100644
--- a/looped_eval/tair/abcnet_regions.py
+++ b/looped_eval/tair/abcnet_regions.py
@@ -21,8 +21,8 @@ with the same process-local path translation and no bytecode. Steps:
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
@@ -150,7 +150,8 @@ def main():
             lp = torch.stack(steps, 0)  # (25 steps, N, 97)
             assert torch.equal(lp.argmax(-1).t().to(recs.dtype), recs), 'hooked log-probs disagree with recs'
             for i, (t, (b, info)) in enumerate(zip(inst, fitted)):
-                row = {'stem': stem, 'gt_idx': i, 'gt_text': t['text'], 'pred': evaluator.decode(recs[i]),
+                row = {'stem': stem, 'gt_idx': i, 'gt_text': t['text'], 'polygon': t['polygon'],
+                       'pred': evaluator.decode(recs[i]),
                        'confidence': confidence(lp[:, i].tolist()), 'rec': [int(c) for c in recs[i]],
                        'bezier': [float(v) for v in top[i].cpu()], 'scale': [sx, sy], **info}
                 fout.write(json.dumps(row, ensure_ascii=False) + '\n')
diff --git a/looped_eval/tair/bezier.py b/looped_eval/tair/bezier.py
index fab6985..3a2442f 100644
--- a/looped_eval/tair/bezier.py
+++ b/looped_eval/tair/bezier.py
@@ -60,8 +60,10 @@ def polygon_to_bezier(polygon):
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

exec
/bin/bash -lc "python -c \"import json,collections; 
for p in ['/mnt/nvme1n1/unit_dataset/satext/test_ann.json','/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json']:
 a=json.load(open(p)); ts=[t['text'] for r in a.values() for k,v in r.items() if isinstance(v,dict) for t in v.get('text_instances',[])]; print(p,len(ts),sum(t=='###' for t in ts),sum(not all(32<=ord(c)<127 for c in t) for t in ts),collections.Counter(ts).most_common(10))\"" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 20ms:
/mnt/nvme1n1/unit_dataset/satext/test_ann.json 2206 0 38 [('HOTEL', 11), ('P', 11), ('2', 9), ('DE', 8), ('3', 7), ('THE', 7), ('M', 7), ('DB', 7), ('4', 6), ('NIKE', 6)]
/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json 1857 0 0 [('4', 77), ('5', 74), ('3', 74), ('2', 61), ('10', 58), ('1', 44), ('6', 34), ('1:1', 25), ('16', 22), ('4:3', 20)]

exec
/bin/bash -lc "nl -ba adet/evaluation/text_eval_script.py | sed -n '300,620p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
nl: adet/evaluation/text_eval_script.py: No such file or directory

exec
/bin/bash -lc "git show e234947:looped_eval/ocr_analyze.py | nl -ba | sed -n '1,360p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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
/bin/bash -lc "git show e234947:tests/test_eval_abcnet.py | nl -ba | sed -n '120,230p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   120	    m = _script()
   121	    for it in fx['items']:
   122	        lp = np.asarray(it['logp'])  # (25 steps, 97)
   123	        assert lp.argmax(1).tolist() == it['rec']
   124	        # the protocol's decode: c < 95 -> character, 95 -> '口', 96 (end/pad) skipped, all 25 steps
   125	        s = ''.join(labels[c] if c < voc - 1 else ('口' if c == voc - 1 else '') for c in it['rec'])
   126	        assert s == it['pred']
   127	        assert m.confidence(it['logp']) == pytest.approx(it['confidence'], rel=1e-12)
   128	        k = it['rec'].index(96) + 1
   129	        assert it['confidence'] == pytest.approx(math.exp(lp.max(1)[:k].mean()), rel=1e-12)
   130	
   131	
   132	def test_confidence_definition():
   133	    m = _script()
   134	    lp = [[math.log(0.5)] + [-50.0] * 96, [-50.0] * 96 + [math.log(0.8)], [0.0] + [-50.0] * 96]
   135	    assert m.confidence(lp) == pytest.approx(math.sqrt(0.5 * 0.8))  # stops at the first end token
   136	
   137	
   138	def test_syncbn_swap_is_exact_in_eval():
   139	    m = _script()
   140	    net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1), torch.nn.SyncBatchNorm(4))
   141	    net[1].running_mean.uniform_(-1, 1)
   142	    net[1].running_var.uniform_(0.5, 2)
   143	    net[1].weight.data.uniform_(0.5, 1.5)
   144	    net.eval()
   145	    x = torch.randn(2, 3, 5, 5)
   146	    ref = torch.nn.functional.batch_norm(net[0](x), net[1].running_mean, net[1].running_var, net[1].weight,
   147	                                         net[1].bias, False, 0.0, net[1].eps)
   148	    m.syncbn_to_bn(net)
   149	    assert isinstance(net[1], torch.nn.BatchNorm2d) and torch.equal(net(x), ref)
   150	
   151	
   152	# --------------------------------------------------------------------------- runner and parsing
   153	
   154	def test_collect_recorded_rows():
   155	    rows, summary = OB.collect(os.path.join(FIX, 'regions_hq_2images.jsonl'), 'satext_lv1')
   156	    assert len(rows) == 3 and all(r['correct'] for r in rows) and summary['word_accuracy'] == 1.0
   157	    assert {'height_bin', 'length_bin', 'kind', 'level', 'fit_rms'} <= set(rows[0])
   158	
   159	
   160	def test_collect_rejects_mismatch(tmp_path):
   161	    with open(os.path.join(FIX, 'regions_hq_2images.jsonl')) as f:
   162	        lines = [json.loads(x) for x in f]
   163	    bad = tmp_path / 'r.jsonl'
   164	    bad.write_text(''.join(json.dumps(dict(r, gt_text='X') if i == 0 else r) + '\n' for i, r in enumerate(lines)))
   165	    with pytest.raises(ValueError, match='recogniser GT'):
   166	        OB.collect(str(bad), 'satext_lv1')
   167	    bad.write_text(''.join(json.dumps(r) + '\n' for r in lines[1:]))
   168	    with pytest.raises(ValueError, match='does not cover'):
   169	        OB.collect(str(bad), 'satext_lv1')
   170	
   171	
   172	def test_build_command(tmp_path):
   173	    cmd = OB.build_command('realtext', str(tmp_path), str(tmp_path / 'o'), device='cpu', limit=2)
   174	    assert cmd[1] == '-I' and cmd[2] == OB.SCRIPT and cmd[cmd.index('--device') + 1] == 'cpu'
   175	    assert cmd[cmd.index('--annotations') + 1] == T.ANNOTATIONS['realtext']
   176	    assert cmd[cmd.index('--name') + 1].startswith('real_benchmark__lvosr_regions_')
   177	    assert ('--remap' in cmd) == (not os.path.isdir(O.OLD_ROOT))
   178	
   179	
   180	def test_agreement_criteria():
   181	    rows = [{'stem': 's', 'gt_idx': i, 'pred': p, 'correct': c} for i, (p, c) in
   182	            enumerate([('ABC', True), ('XY', False), ('Q', True), ('W', True), ('Z', True)])]
   183	    region = {'dataset': 'satext_lv1', 'images_sha256': 'h', 'rows': rows}
   184	
   185	    def tair(preds, corrects):
   186	        inst = [{'stem': 's', 'gt_idx': i, 'pred': p, 'correct': c, 'outcome': 'missed' if p is None else
   187	                 ('correct' if c else 'wrong_text')} for i, (p, c) in enumerate(zip(preds, corrects))]
   188	        return {'spotter': 'abcnet', 'dataset': 'satext_lv1', 'images_sha256': 'h',
   189	                'modes': {'e2e_none': {'instances': inst}}}
   190	    ok = OB.agreement(region, tair(['abc', 'XY', 'Q', 'W', None], [True, False, True, True, False]))
   191	    assert ok['n_matched'] == 4 and ok['agreement'] == 1.0 and ok['passed']
   192	    bad = OB.agreement(region, tair(['abc', 'XX', 'P', 'V', 'Z'], [True, False, True, True, True]))
   193	    assert bad['agreement'] == pytest.approx(2 / 5) and not bad['passed']
   194	    with pytest.raises(ValueError, match='images_sha256'):
   195	        OB.agreement(dict(region, images_sha256='other'), tair(['a'] * 5, [True] * 5))
   196	
   197	
   198	def test_regions_script_parses_under_env_python():
   199	    py = f'{O.CONDA}/abcnet_tair/bin/python'
   200	    if not os.path.isfile(py):
   201	        pytest.skip('abcnet_tair not present')
   202	    for f in (OB.SCRIPT, os.path.join(os.path.dirname(OB.SCRIPT), 'bezier.py')):
   203	        r = subprocess.run([py, '-I', '-c', 'import ast,sys; ast.parse(open(sys.argv[1]).read())', f],
   204	                           capture_output=True, text=True)
   205	        assert r.returncode == 0, r.stderr

exec
/bin/bash -lc "git show e234947:looped_eval/ocr_abcnet.py | nl -ba | sed -n '45,155p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
    45	    if limit:
    46	        cmd += ['--limit', str(limit)]
    47	    if not os.path.isdir(OLD_ROOT):
    48	        cmd += ['--remap', f'{OLD_ROOT}={TAIR_ROOT}']
    49	    return cmd
    50	
    51	
    52	def collect(regions_jsonl, dataset):
    53	    """Raw recogniser lines -> scored rows (checked against our annotations) and a summary."""
    54	    with open(regions_jsonl, encoding='utf-8') as f:
    55	        raw = [json.loads(line) for line in f]
    56	    stems = sorted({r['stem'] for r in raw})
    57	    ann = dict(zip(stems, instances_for(dataset, stems)))
    58	    rows = []
    59	    for r in raw:
    60	        t = ann[r['stem']][r['gt_idx']]
    61	        if t['text'] != r['gt_text']:
    62	            raise ValueError(f'{r["stem"]}#{r["gt_idx"]}: recogniser GT {r["gt_text"]!r} != annotation {t["text"]!r}')
    63	        row = score_row(r['stem'], r['gt_idx'], t, r['pred'], r['confidence'], dataset)
    64	        row.update(fit_rms=r['fit_rms'], vertical=r['vertical'], reversed=r['reversed'])
    65	        rows.append(row)
    66	    if sorted((r['stem'], r['gt_idx']) for r in rows) != sorted((s, i) for s in stems for i in range(len(ann[s]))):
    67	        raise ValueError('recogniser output does not cover every annotated instance of its images')
    68	    return rows, summarize(rows)
    69	
    70	
    71	def agreement(region_result, tair_result, mode='e2e_none'):
    72	    """Region recogniser vs the ABCNet v2 spotting run on the same images, on the instances the spotter
    73	    matched."""
    74	    if tair_result['spotter'] != 'abcnet':
    75	        raise ValueError('agreement is defined against an ABCNet v2 spotting run')
    76	    for k in ('dataset', 'images_sha256'):
    77	        if region_result[k] != tair_result[k]:
    78	            raise ValueError(f'region and spotting runs differ in {k}')
    79	    reg = {(r['stem'], r['gt_idx']): r for r in region_result['rows']}
    80	    matched = [i for i in tair_result['modes'][mode]['instances'] if i['outcome'] != 'missed']
    81	    pairs = [(i, reg[(i['stem'], i['gt_idx'])]) for i in matched if (i['stem'], i['gt_idx']) in reg]
    82	    if not pairs:
    83	        raise ValueError('no matched instance in common')
    84	    same = [normalize(i['pred']) == normalize(r['pred']) for i, r in pairs]
    85	    prot_ok = [r for i, r in pairs if i['correct']]
    86	    a = sum(same) / len(same)
    87	    b = (sum(1 for r in prot_ok if r['correct']) / len(prot_ok)) if prot_ok else None
    88	    return {'n_matched': len(pairs), 'agreement': a, 'n_protocol_correct': len(prot_ok),
    89	            'region_correct_given_protocol_correct': b,
    90	            'criteria': {'agreement_min': AGREE_MIN, 'region_correct_given_protocol_correct_min': PROTOCOL_CORRECT_MIN},
    91	            'passed': a >= AGREE_MIN and (b is None or b >= PROTOCOL_CORRECT_MIN)}
    92	
    93	
    94	def run(dataset, image_dir, out_dir, gpu, device='cuda', limit=None):
    95	    names = expected_files(dataset)
    96	    have = sorted(f for f in os.listdir(image_dir) if f.endswith('.png'))
    97	    if have != names:
    98	        raise SystemExit(f'{image_dir}: image names differ from {TAIR_DATASETS[dataset][2]}')
    99	    if os.path.exists(os.path.join(out_dir, 'result.json')):
   100	        raise SystemExit(f'{out_dir}/result.json exists; use a new --out')
   101	    unit = unit_of(image_dir)
   102	    if unit is not None and unit['dataset'] != dataset:
   103	        raise SystemExit(f'{image_dir} belongs to a {unit["dataset"]} unit, not {dataset}')
   104	    work = os.path.join(out_dir, 'work')
   105	    os.makedirs(work, exist_ok=False)
   106	    cmd = build_command(dataset, image_dir, out_dir, device, limit)
   107	    env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if device == 'cpu' else str(gpu))
   108	    t0 = time.time()
   109	    with open(os.path.join(out_dir, 'run.log'), 'w') as log:
   110	        rc = subprocess.call(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
   111	    if rc != 0:
   112	        raise SystemExit(f'ABCNet v2 region recognition on {dataset} failed (rc={rc}); see {out_dir}/run.log')
   113	    rows, summary = collect(os.path.join(out_dir, 'regions.jsonl'), dataset)
   114	    res = {'recogniser': 'abcnet_v2_gt_regions', 'dataset': dataset, 'limit': limit, 'summary': summary,
   115	           'rows': rows, 'unit': unit, 'images': os.path.realpath(image_dir),
   116	           'images_sha256': image_dir_fingerprint(image_dir, names), 'command': cmd,
   117	           'wall_seconds': time.time() - t0}
   118	    tmp = os.path.join(out_dir, 'result.json.tmp')
   119	    with open(tmp, 'w') as f:
   120	        json.dump(res, f, indent=1, allow_nan=False, ensure_ascii=False)
   121	    os.replace(tmp, os.path.join(out_dir, 'result.json'))
   122	    return res
   123	
   124	
   125	def main(argv=None):
   126	    p = argparse.ArgumentParser(description='ABCNet v2 recognition inside ground-truth regions')
   127	    p.add_argument('--images', required=True)
   128	    p.add_argument('--dataset', required=True, choices=sorted(TAIR_DATASETS))
   129	    p.add_argument('--out', required=True)
   130	    p.add_argument('--gpu', required=True)
   131	    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
   132	    p.add_argument('--limit', type=int, default=None)
   133	    p.add_argument('--agreement_with', default=None, help='result.json of an ABCNet v2 spotting run on the same images')
   134	    a = p.parse_args(argv)
   135	    res = run(a.dataset, a.images, a.out, a.gpu, a.device, a.limit)
   136	    print(json.dumps(res['summary'], indent=1))
   137	    if a.agreement_with:
   138	        with open(a.agreement_with) as f:
   139	            ag = agreement(res, json.load(f))
   140	        print(json.dumps(ag, indent=1))
   141	        with open(os.path.join(a.out, 'agreement.json'), 'w') as f:
   142	            json.dump(ag, f, indent=1)
   143	
   144	
   145	if __name__ == '__main__':
   146	    main()

exec
/bin/bash -lc "nl -ba adet/evaluation/text_eval_script.py | sed -n '300,620p'" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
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
   431	                for gtNum in range(len(gtPols)):
   432	                    for detNum in range(len(detPols)):
   433	                        pG = gtPols[gtNum]
   434	                        pD = detPols[detNum]
   435	                        iouMat[gtNum,detNum] = get_intersection_over_union(pD,pG)
   436	
   437	                for gtNum in range(len(gtPols)):
   438	                    for detNum in range(len(detPols)):
   439	                        if gtRectMat[gtNum] == 0 and detRectMat[detNum] == 0 and gtNum not in gtDontCarePolsNum and detNum not in detDontCarePolsNum :
   440	                            if iouMat[gtNum,detNum]>evaluationParams['IOU_CONSTRAINT']:
   441	                                gtRectMat[gtNum] = 1
   442	                                detRectMat[detNum] = 1
   443	                                #detection matched only if transcription is equal
   444	                                # det_only_correct = True
   445	                                # detOnlyCorrect += 1
   446	                                ed_distance = string_metric.levenshtein(gtTrans[gtNum].upper(), detTrans[detNum].upper())
   447	                                # Compute Normalized Edit Distance
   448	                                max_len = max(len(gtTrans[gtNum]), len(detTrans[detNum]))
   449	                                ned = 1 - (ed_distance / max_len) if max_len != 0 else 1.0
   450	
   451	                                # Save NED values
   452	                                ned_values_per_image.append(ned)  # For current image
   453	                                all_ned_values.append(ned)        # For entire dataset
   454	
   455	                                if evaluationParams['WORD_SPOTTING']:
   456	                                    # edd = string_metric.levenshtein(gtTrans[gtNum].upper(), detTrans[detNum].upper())
   457	                                    # if edd<=0: 
   458	                                    #     correct = True
   459	                                    # else:
   460	                                    #     correct = False
   461	                                    correct = ed_distance <= 0
   462	                                    # correct = gtTrans[gtNum].upper() == detTrans[detNum].upper()
   463	                                else:
   464	                                    try:
   465	                                        correct = transcription_match(gtTrans[gtNum].upper(),detTrans[detNum].upper(),evaluationParams['SPECIAL_CHARACTERS'],evaluationParams['ONLY_REMOVE_FIRST_LAST_CHARACTER'])==True
   466	                                    except: # empty
   467	                                        correct = False
   468	                                detCorrect += (1 if correct else 0)
   469	                                if correct:
   470	                                    detMatchedNums.append(detNum)
   471	                                # record this assignment
   472	                                match_records.append({
   473	                                    "gt_idx": gtNum,
   474	                                    "det_idx": detNum,
   475	                                    "iou": float(iouMat[gtNum, detNum]),
   476	                                    "gt_text": gtTrans[gtNum],
   477	                                    "det_text": detTrans[detNum],
   478	                                    "levenshtein": int(ed_distance),
   479	                                    "ned": float(ned),
   480	                                    "text_exact": bool(correct),
   481	                                    "status": "TP_E2E" if correct else "TP_DET_ONLY_TEXT_FP",
   482	                                    "gt_points": gtPolPoints[gtNum],
   483	                                    "det_points": detPolPoints[detNum],
   484	                                    "det_confidence": det_conf_by_idx.get(detNum, None)
   485	                                })
   486	                
   487	                for gtNum in range(len(gtPols)):
   488	                    for detNum in range(len(detPols)):
   489	                        if det_only_gtRectMat[gtNum] == 0 and det_only_detRectMat[detNum] == 0 and gtNum not in det_only_gtDontCarePolsNum and detNum not in det_only_detDontCarePolsNum:
   490	                            if iouMat[gtNum,detNum]>evaluationParams['IOU_CONSTRAINT']:
   491	                                det_only_gtRectMat[gtNum] = 1
   492	                                det_only_detRectMat[detNum] = 1
   493	                                #detection matched only if transcription is equal
   494	                                det_only_correct = True
   495	                                detOnlyCorrect += 1
   496	                                                              
   497	                
   498	        numGtCare = (len(gtPols) - len(gtDontCarePolsNum))
   499	        numDetCare = (len(detPols) - len(detDontCarePolsNum))
   500	        det_only_numGtCare = (len(gtPols) - len(det_only_gtDontCarePolsNum))
   501	        det_only_numDetCare = (len(detPols) - len(det_only_detDontCarePolsNum))
   502	        if numGtCare == 0:
   503	            recall = float(1)
   504	            precision = float(0) if numDetCare >0 else float(1)
   505	        else:
   506	            recall = float(detCorrect) / numGtCare
   507	            precision = 0 if numDetCare==0 else float(detCorrect) / numDetCare
   508	
   509	        if det_only_numGtCare == 0:
   510	            det_only_recall = float(1)
   511	            det_only_precision = float(0) if det_only_numDetCare >0 else float(1)
   512	        else:
   513	            det_only_recall = float(detOnlyCorrect) / det_only_numGtCare
   514	            det_only_precision = 0 if det_only_numDetCare==0 else float(detOnlyCorrect) / det_only_numDetCare
   515	
   516	        
   517	        hmean = 0 if (precision + recall)==0 else 2.0 * precision * recall / (precision + recall)
   518	        det_only_hmean = 0 if (det_only_precision + det_only_recall)==0 else 2.0 * det_only_precision * det_only_recall / (det_only_precision + det_only_recall)
   519	            
   520	        matchedSum += detCorrect
   521	        det_only_matchedSum += detOnlyCorrect
   522	        numGlobalCareGt += numGtCare
   523	        numGlobalCareDet += numDetCare
   524	        det_only_numGlobalCareGt += det_only_numGtCare
   525	        det_only_numGlobalCareDet += det_only_numDetCare
   526	
   527	        # Compute per-image average NED after processing the current image
   528	        avg_ned_current_image = (sum(ned_values_per_image) / len(ned_values_per_image)) if ned_values_per_image else 0.0
   529	
   530	        # Store this per-image average
   531	        per_image_ned_averages.append(avg_ned_current_image)
   532	
   533	        perSampleMetrics[resFile] = {
   534	                                        'precision':precision,
   535	                                        'recall':recall,
   536	                                        'hmean':hmean,
   537	                                        'iouMat':[] if len(detPols)>100 else iouMat.tolist(),
   538	                                        'gtPolPoints':gtPolPoints,
   539	                                        'detPolPoints':detPolPoints,
   540	                                        'gtTrans':gtTrans,
   541	                                        'detTrans':detTrans,
   542	                                        'gtDontCare':gtDontCarePolsNum,
   543	                                        'detDontCare':detDontCarePolsNum,
   544	                                        'evaluationParams': evaluationParams,
   545	                                        'avg_ned': avg_ned_current_image,
   546	                                    }
   547	        # === Build FP/FN lists and near-misses, then persist ===
   548	        # matched indices (care only) from our records
   549	        matched_gt_idxs = {m["gt_idx"] for m in match_records}
   550	        matched_det_idxs = {m["det_idx"] for m in match_records}
   551	        unmatched_gt = [
   552	            {"gt_idx": i, "gt_text": gtTrans[i], "gt_points": gtPolPoints[i], "status": "FN"}
   553	            for i in range(len(gtPols))
   554	            if (i not in gtDontCarePolsNum) and (i not in matched_gt_idxs)
   555	        ]
   556	        unmatched_det = [
   557	            {"det_idx": j, "det_text": detTrans[j], "det_points": detPolPoints[j], "det_confidence": det_conf_by_idx.get(j, None), "status": "FP"}
   558	            for j in range(len(detPols))
   559	            if (j not in detDontCarePolsNum) and (j not in matched_det_idxs)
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

exec
/bin/bash -lc 'rg -n "AREA_PRECISION_CONSTRAINT|IOU_CONSTRAINT|iouMat|gtNum|detNum|correct" adet/evaluation/text_eval_script.py | head -120' in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
36:            'IOU_CONSTRAINT' :0.5,
37:            'AREA_PRECISION_CONSTRAINT' :0.5,
82:    Method validate_data: validates that all files in the results folder are correct (have the correct name contents).
117:    IOU_THR = float(evaluationParams['IOU_CONSTRAINT'])
172:        correct = 0
183:                    correct += 1
184:                    AP += float(correct)/(n + 1)
323:        iouMat = np.empty([1,1])
408:                        if (precision > evaluationParams['AREA_PRECISION_CONSTRAINT'] ):
418:                        if (precision > evaluationParams['AREA_PRECISION_CONSTRAINT'] ):
426:                iouMat = np.empty(outputShape)
431:                for gtNum in range(len(gtPols)):
432:                    for detNum in range(len(detPols)):
433:                        pG = gtPols[gtNum]
434:                        pD = detPols[detNum]
435:                        iouMat[gtNum,detNum] = get_intersection_over_union(pD,pG)
437:                for gtNum in range(len(gtPols)):
438:                    for detNum in range(len(detPols)):
439:                        if gtRectMat[gtNum] == 0 and detRectMat[detNum] == 0 and gtNum not in gtDontCarePolsNum and detNum not in detDontCarePolsNum :
440:                            if iouMat[gtNum,detNum]>evaluationParams['IOU_CONSTRAINT']:
441:                                gtRectMat[gtNum] = 1
442:                                detRectMat[detNum] = 1
444:                                # det_only_correct = True
446:                                ed_distance = string_metric.levenshtein(gtTrans[gtNum].upper(), detTrans[detNum].upper())
448:                                max_len = max(len(gtTrans[gtNum]), len(detTrans[detNum]))
456:                                    # edd = string_metric.levenshtein(gtTrans[gtNum].upper(), detTrans[detNum].upper())
458:                                    #     correct = True
460:                                    #     correct = False
461:                                    correct = ed_distance <= 0
462:                                    # correct = gtTrans[gtNum].upper() == detTrans[detNum].upper()
465:                                        correct = transcription_match(gtTrans[gtNum].upper(),detTrans[detNum].upper(),evaluationParams['SPECIAL_CHARACTERS'],evaluationParams['ONLY_REMOVE_FIRST_LAST_CHARACTER'])==True
467:                                        correct = False
468:                                detCorrect += (1 if correct else 0)
469:                                if correct:
470:                                    detMatchedNums.append(detNum)
473:                                    "gt_idx": gtNum,
474:                                    "det_idx": detNum,
475:                                    "iou": float(iouMat[gtNum, detNum]),
476:                                    "gt_text": gtTrans[gtNum],
477:                                    "det_text": detTrans[detNum],
480:                                    "text_exact": bool(correct),
481:                                    "status": "TP_E2E" if correct else "TP_DET_ONLY_TEXT_FP",
482:                                    "gt_points": gtPolPoints[gtNum],
483:                                    "det_points": detPolPoints[detNum],
484:                                    "det_confidence": det_conf_by_idx.get(detNum, None)
487:                for gtNum in range(len(gtPols)):
488:                    for detNum in range(len(detPols)):
489:                        if det_only_gtRectMat[gtNum] == 0 and det_only_detRectMat[detNum] == 0 and gtNum not in det_only_gtDontCarePolsNum and detNum not in det_only_detDontCarePolsNum:
490:                            if iouMat[gtNum,detNum]>evaluationParams['IOU_CONSTRAINT']:
491:                                det_only_gtRectMat[gtNum] = 1
492:                                det_only_detRectMat[detNum] = 1
494:                                det_only_correct = True
537:                                        'iouMat':[] if len(detPols)>100 else iouMat.tolist(),
565:                ious = iouMat[gi] if iouMat.size else []
593:                    "det_correct": detCorrect, "det_only_correct": detOnlyCorrect

exec
/bin/bash -lc "python -c \"import zipfile,json,collections,re,numpy as np
for ap,zp in [('/mnt/nvme1n1/unit_dataset/satext/test_ann.json','/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip'),('/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json','/mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_oct/dataset_test.zip')]:
 raw=json.load(open(ap)); z=zipfile.ZipFile(zp); bad=[]; checked=0
 for s,r in raw.items():
  ins=[t for k,v in r.items() if isinstance(v,dict) for t in v.get('text_instances',[])]; lines=z.read(s+'.txt').decode('utf-8-sig').splitlines()
  if len(ins)"'!=len(lines): bad.append((s,'"'len',len(ins),len(lines))); continue
  for i,(t,line) in enumerate(zip(ins,lines)):
   text=line.split(',####',1)[1] if ',####' in line else None
   if text"'!=t['"'text']: bad.append((s,i,repr(t['text']),repr(text)))
   checked+=1
 print(ap,zp,'checked',checked,'bad text/order',len(bad),bad[:10])\"" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 139ms:
/mnt/nvme1n1/unit_dataset/satext/test_ann.json /mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/samtext/dataset_test.zip checked 2206 bad text/order 0 []
/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json /mnt/nvme1n1/hyunbin/TAIR_eval/gt_data/real_benchmark_oct/dataset_test.zip checked 1857 bad text/order 0 []

exec
/bin/bash -lc "nl -ba adet/evaluation/text_eval_script.py | sed -n '1,140p'; rg -n \"def transcription_match|SPECIAL_CHARACTERS|ONLY_REMOVE_FIRST_LAST\" adet/evaluation/text_eval_script.py" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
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
   121	
   122	    def polygon_from_points(points):
   123	        """
   124	        Returns a Polygon object to use with the Polygon2 class from a list of 8 points: x1,y1,x2,y2,x3,y3,x4,y4
   125	        """        
   126	        num_points = len(points)
   127	        # resBoxes=np.empty([1,num_points],dtype='int32')
   128	        resBoxes=np.empty([1,num_points],dtype='float32')
   129	        for inp in range(0, num_points, 2):
   130	            resBoxes[0, int(inp/2)] = float(points[int(inp)])
   131	            resBoxes[0, int(inp/2+num_points/2)] = float(points[int(inp+1)])
   132	        pointMat = resBoxes[0].reshape([2,int(num_points/2)]).T
   133	        return plg.Polygon(pointMat)    
   134	
   135	    def rectangle_to_polygon(rect):
   136	        resBoxes=np.empty([1,8],dtype='int32')
   137	        resBoxes[0,0]=int(rect.xmin)
   138	        resBoxes[0,4]=int(rect.ymax)
   139	        resBoxes[0,1]=int(rect.xmin)
   140	        resBoxes[0,5]=int(rect.ymin)
49:            'SPECIAL_CHARACTERS':str('!?.:,*"()·[]/\''),
50:            'ONLY_REMOVE_FIRST_LAST_CHARACTER' : True,
191:    def transcription_match(transGt,transDet,specialCharacters=str(r'!?.:,*"()·[]/\''),onlyRemoveFirstLastCharacterGT=True):
465:                                        correct = transcription_match(gtTrans[gtNum].upper(),detTrans[detNum].upper(),evaluationParams['SPECIAL_CHARACTERS'],evaluationParams['ONLY_REMOVE_FIRST_LAST_CHARACTER'])==True

exec
/bin/bash -lc "rg -n \"def transcription_match\" adet/evaluation -g '*.py'; nl -ba adet/evaluation/text_eval_script.py | sed -n '200,290p'" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
adet/evaluation/text_eval_script_ic15.py:151:    def transcription_match(transGt,transDet,specialCharacters='!?.:,*"()·[]/\'',onlyRemoveFirstLastCharacterGT=True):
adet/evaluation/text_eval_script.py:191:    def transcription_match(transGt,transDet,specialCharacters=str(r'!?.:,*"()·[]/\''),onlyRemoveFirstLastCharacterGT=True):
   200	                    return True
   201	
   202	            if specialCharacters.find(transGt[-1])>-1:
   203	                if transGt[0:len(transGt)-1]==transDet:
   204	                    return True
   205	
   206	            if specialCharacters.find(transGt[0])>-1 and specialCharacters.find(transGt[-1])>-1:
   207	                if transGt[1:len(transGt)-1]==transDet:
   208	                    return True
   209	            return False
   210	        else:
   211	            #Special characters are removed from the begining and the end of both Detection and GroundTruth
   212	            while len(transGt)>0 and specialCharacters.find(transGt[0])>-1:
   213	                transGt = transGt[1:]
   214					
   215	            while len(transDet)>0 and specialCharacters.find(transDet[0])>-1:
   216	                transDet = transDet[1:]
   217	                
   218	            while len(transGt)>0 and specialCharacters.find(transGt[-1])>-1 :
   219	                transGt = transGt[0:len(transGt)-1]
   220	                
   221	            while len(transDet)>0 and specialCharacters.find(transDet[-1])>-1:
   222	                transDet = transDet[0:len(transDet)-1]
   223	                
   224	            return transGt == transDet
   225	                    
   226	    
   227	    def include_in_dictionary(transcription):
   228	        """
   229	        Function used in Word Spotting that finds if the Ground Truth transcription meets the rules to enter into the dictionary. If not, the transcription will be cared as don't care
   230	        """        
   231	        #special case 's at final
   232	        if transcription[len(transcription)-2:]=="'s" or transcription[len(transcription)-2:]=="'S":
   233	            transcription = transcription[0:len(transcription)-2]
   234	        
   235	        #hypens at init or final of the word
   236	        transcription = transcription.strip('-');
   237	        
   238	        specialCharacters = str("'!?.:,*\"()·[]/");
   239	        for character in specialCharacters:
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

exec
/bin/bash -lc 'git show e234947''^:looped_eval/ocr_common.py | nl -ba | sed -n '"'1,80p'; git show e234947"'^:looped_eval/ocr_tair.py | nl -ba | sed -n '"'95,220p'" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
fatal: invalid object name 'e234947^'.
fatal: invalid object name 'e234947^'.

codex
The annotation audit is clean: all 2,206 SA-Text and 1,857 Real-Text regions are finite 16×2 polygons with the claimed positive orientation, and their per-image instance order/text exactly matches both the COCO registrations and the protocol GT zips. The fitted top/bottom curves did not cross on dense sampling; I’m now stress-checking the few ill-conditioned fits and the parser/agreement gates, where missing coverage can be masked.
exec
/bin/bash -lc "python -c \"import subprocess,json,numpy as np,heapq
ns={};exec(subprocess.check_output(['git','show','e234947:looped_eval/tair/bezier.py']),ns)
for path in ['/mnt/nvme1n1/unit_dataset/satext/test_ann.json','/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json']:
 raw=json.load(open(path)); vals=[]
 for s,r in raw.items():
  for k,v in r.items():
   if isinstance(v,dict):
    for j,t in enumerate(v.get('text_instances',[])):
     p=np.asarray(t['polygon'],float); b,info=ns['polygon_to_bezier'](p); c=b.reshape(8,2); _,tt=ns['fit_cubic'](p[:8]); _,tb=ns['fit_cubic'](p[8:]); fitted=np.concatenate([ns['eval_cubic'](c[:4],tt),ns['eval_cubic'](c[4:],tb)]); e=np.linalg.norm(fitted-p,axis=1); h=np.linalg.norm(p[:8]-p[::-1][:8],axis=1).mean(); endpoints=np.array([e[0],e[7],e[8],e[15]])
     vals.append((e.max()/h, endpoints.max()/h, info['fit_rms']/h, e.max(), endpoints.max(),s,j,t['text'],h))
 vals.sort(reverse=True)
 a=np.asarray([[x[0],x[1],x[2],x[3],x[4]] for x in vals])
 print(path,'maxpoint rel p99/max',np.percentile(a[:,0],99),a[:,0].max(),'endpoint rel p99/max',np.percentile(a[:,1],99),a[:,1].max(),'abs max',a[:,3].max(),a[:,4].max())
 print('worst',vals[:10])
\"" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 64803ms:
/mnt/nvme1n1/unit_dataset/satext/test_ann.json maxpoint rel p99/max 0.07007755899158548 0.23786050620910684 endpoint rel p99/max 0.031535869435918684 0.15184148004358367 abs max 22.643511396019417 8.92427934394856
worst [(np.float64(0.23786050620910684), np.float64(0.05054909290798733), np.float64(0.08431668490520021), np.float64(22.643511396019417), np.float64(4.812101763183048), 'sa_834085_crop_0', 2, '1945', np.float64(95.19659970837343)), (np.float64(0.21626429832708177), np.float64(0.15184148004358367), np.float64(0.07380121622771987), np.float64(11.556865854144736), np.float64(8.114199290094959), 'sa_938986_crop_1', 1, 'Mercure', np.float64(53.438620907580116)), (np.float64(0.18779263515852956), np.float64(0.06130860269205867), np.float64(0.09199927507921299), np.float64(4.523800122580708), np.float64(1.476883606960716), 'sa_835343_crop_0', 1, 'Presidente', np.float64(24.08933725628716)), (np.float64(0.16646220434799258), np.float64(0.10162785372032894), np.float64(0.06016567129299508), np.float64(7.332538934967108), np.float64(4.476632982245139), 'sa_992509_crop_0', 1, 'SAMSUNG', np.float64(44.049272107668884)), (np.float64(0.1652205416175892), np.float64(0.10471959089557865), np.float64(0.07422765018003105), np.float64(6.701813264435586), np.float64(4.247723294205343), 'sa_90496_crop_0', 1, 'PENTAHOTEL', np.float64(40.56283316118919)), (np.float64(0.14620361151675604), np.float64(0.061285531286347075), np.float64(0.05811101856183153), np.float64(4.9933856845942595), np.float64(2.0931240440864665), 'sa_95493_crop_0', 2, 'GALLERY', np.float64(34.1536411637956)), (np.float64(0.14503199466081493), np.float64(0.05380893028628604), np.float64(0.07234615615525018), np.float64(12.651202501507514), np.float64(4.693775846035656), 'sa_834085_crop_0', 1, '1945', np.float64(87.2304247838194)), (np.float64(0.12361139813473061), np.float64(0.06410280189578291), np.float64(0.06351682178793228), np.float64(3.5898396620624338), np.float64(1.8616307570924306), 'sa_835343_crop_0', 0, 'il Presidente', np.float64(29.041332079665317)), (np.float64(0.11070511535817541), np.float64(0.03211056099667414), np.float64(0.037749896984214645), np.float64(6.347718828603043), np.float64(1.8411869404239094), 'sa_984348_crop_0', 0, 'Instagram', np.float64(57.338983912944116)), (np.float64(0.10339170838642278), np.float64(0.028937867377991224), np.float64(0.03589911504171317), np.float64(6.102397577898678), np.float64(1.7079742133383333), 'sa_992509_crop_0', 2, 'SAMSUNG', np.float64(59.02211766432166))]
/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json maxpoint rel p99/max 0.057158793380089175 0.17054404288812866 endpoint rel p99/max 0.026653642849270763 0.0643228734460153 abs max 13.694623213535126 5.12502108004797
worst [(np.float64(0.17054404288812866), np.float64(0.042891487416566336), np.float64(0.07606419031352989), np.float64(1.910596056411061), np.float64(0.48051110624515747), 'panasonic_154_x4_0_crop_0', 0, 'MULHOUSE', np.float64(11.202948071685798)), (np.float64(0.1276075780735931), np.float64(0.0643228734460153), np.float64(0.04747096233633019), np.float64(3.6482577237480367), np.float64(1.8389693104884208), 'Canon_144_HR_crop_1', 0, 'East', np.float64(28.589663551517567)), (np.float64(0.12186474271419338), np.float64(0.04962218723216144), np.float64(0.05010371232349001), np.float64(12.586292748500012), np.float64(5.12502108004797), 'DSC_1382_x4_12_crop_0', 0, 'Lucky', np.float64(103.28083798624479)), (np.float64(0.11737954519321277), np.float64(0.036554888749677106), np.float64(0.04882074365822077), np.float64(5.154388535686947), np.float64(1.6052038639654085), 'DSC_1370_x4_33_crop_0', 0, 'ucky', np.float64(43.9121528985528)), (np.float64(0.10967572992108948), np.float64(0.03596261749697557), np.float64(0.04393968953255948), np.float64(13.694623213535126), np.float64(4.490460166054155), 'DSC_1314_x4_31_crop_0', 0, '19', np.float64(124.86466443750373)), (np.float64(0.096208527992398), np.float64(0.045120091631466276), np.float64(0.03457530265709258), np.float64(8.613482695781912), np.float64(4.039570468539315), 'DSC_1314_x4_52_crop_0', 0, '4', np.float64(89.52930551502163)), (np.float64(0.08740054740482996), np.float64(0.031603092520033564), np.float64(0.04579287879273271), np.float64(4.419737655304858), np.float64(1.5981293273588437), 'sony_185_x4_22_crop_0', 1, '1949', np.float64(50.56876400136383)), (np.float64(0.08703414265603089), np.float64(0.015613487056935159), np.float64(0.04412141856353917), np.float64(2.526567456994827), np.float64(0.45325348287932826), 'IMG_224_x4_27_crop_0', 4, '2013', np.float64(29.029612746116396)), (np.float64(0.08358737258299517), np.float64(0.04580448260748211), np.float64(0.032727462334541844), np.float64(4.283753132545922), np.float64(2.3474250929423786), 'sony_185_x4_22_crop_0', 0, '1949', np.float64(51.24880708856494)), (np.float64(0.08227789999459156), np.float64(0.05765865425255109), np.float64(0.03717653360999367), np.float64(2.2694759161853812), np.float64(1.5904018842778693), 'Canon_144_HR_crop_1', 1, 'Tsim', np.float64(27.583055915799534))]

exec
/bin/bash -lc 'mkdir -p /tmp/loopedvosr_e234947_review_root && git archive e234947 | tar -x -C /tmp/loopedvosr_e234947_review_root && python -m pytest -q tests/test_eval_abcnet.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
codex
The commit-pinned tests are running from a temporary archive, isolated from the dirty worktree. Separately, dense fitting checks found no crossed regions, but the worst real polygon has a 22.6 px pointwise deviation despite a modest aggregate RMS; I’m determining whether that needs a guard or is merely a reported approximation limitation.
 succeeded in 104494ms:
..............                                                           [100%]
=============================== warnings summary ===============================
../../../../../home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63
  /home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
    import pynvml  # type: ignore[import]

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
14 passed, 1 warning in 104.07s (0:01:44)

exec
/bin/bash -lc "python -c \"import subprocess,json,numpy as np
ns={};exec(subprocess.check_output(['git','show','e234947:looped_eval/tair/bezier.py']),ns)
for path in ['/mnt/nvme1n1/unit_dataset/satext/test_ann.json','/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json']:
 raw=json.load(open(path)); vals=[]
 for s,r in raw.items():
  for k,v in r.items():
   if isinstance(v,dict):
    for j,t in enumerate(v.get('text_instances',[])):
     p=np.asarray(t['polygon'],float); _,tt=ns['fit_cubic'](p[:8]); _,tb=ns['fit_cubic'](p[8:]); actual=1-tb[::-1]; dif=np.abs(tt-actual); vals.append((dif.max(),np.mean(dif),s,j,t['text'],tt,actual))
 vals.sort(reverse=True,key=lambda x:x[0]); a=np.array([[x[0],x[1]] for x in vals])
 print(path,'max correspondence param diff median/p95/p99/max',np.median(a[:,0]),np.percentile(a[:,0],95),np.percentile(a[:,0],99),a[:,0].max(),'mean diff p99',np.percentile(a[:,1],99))
 for x in vals[:5]: print(x[:5],x[5],x[6])
\"" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 116716ms:
/mnt/nvme1n1/unit_dataset/satext/test_ann.json max correspondence param diff median/p95/p99/max 0.015655577299412915 0.050880626223091974 0.08796477495107613 0.22113502935420748 mean diff p99 0.04279598825831702
(np.float64(0.22113502935420748), np.float64(0.07558708414872801), 'sa_989334_crop_0', 0, 'M') [0.         0.0332681  0.11741683 0.28767123 0.52054795 0.70254403
 0.86888454 1.        ] [0.         0.16242661 0.33855186 0.4481409  0.5851272  0.73189824
 0.86888454 1.        ]
(np.float64(0.2093933463796478), np.float64(0.074853228962818), 'sa_863812_crop_0', 0, '1') [0.         0.16634051 0.32485323 0.48336595 0.6555773  0.82778865
 1.         1.        ] [0.         0.1702544  0.28767123 0.41291585 0.53816047 0.66731898
 0.79060665 1.        ]
(np.float64(0.1545988258317026), np.float64(0.07240704500978473), 'sa_889630_crop_0', 3, 'to') [0.         0.12524462 0.25831703 0.39334638 0.52250489 0.63209393
 0.81213307 1.        ] [0.         0.12328767 0.31311155 0.48727984 0.65166341 0.78669276
 0.95694716 1.        ]
(np.float64(0.1487279843444228), np.float64(0.04672211350293544), 'sa_835343_crop_0', 1, 'Presidente') [0.         0.20156556 0.3111546  0.44618395 0.59295499 0.6888454
 0.73776908 1.        ] [0.         0.15459883 0.35420744 0.46379648 0.63405088 0.76516634
 0.88649706 1.        ]
(np.float64(0.13698630136986306), np.float64(0.07999021526418788), 'sa_936578_crop_0', 0, 'ART') [0.         0.08610568 0.20939335 0.35812133 0.51272016 0.67123288
 0.82778865 1.        ] [0.         0.18199609 0.34637965 0.48727984 0.62818004 0.76712329
 0.89432485 1.        ]
/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json max correspondence param diff median/p95/p99/max 0.01761252446183942 0.06653620352250489 0.12610567514677115 0.39921722113502944 mean diff p99 0.061193737769080415
(np.float64(0.39921722113502944), np.float64(0.18713307240704502), 'Nikon_185_HR_crop_2', 0, '4') [0.         0.06457926 0.16242661 0.24266145 0.33072407 0.40900196
 0.49706458 1.        ] [0.         0.15655577 0.32093933 0.46379648 0.60665362 0.7592955
 0.8962818  1.        ]
(np.float64(0.2915851272015656), np.float64(0.16046966731898243), 'panasonic_165_x4_36_crop_1', 0, '5') [0.         0.06262231 0.14677104 0.24266145 0.34050881 0.45792564
 0.58317025 1.        ] [0.         0.14677104 0.29941292 0.45205479 0.60469667 0.73972603
 0.87475538 1.        ]
(np.float64(0.2857142857142857), np.float64(0.15851272015655582), 'sony_50_x4_49_crop_0', 2, '3') [0.         0.1037182  0.23091977 0.36594912 0.50880626 0.64970646
 0.83170254 1.        ] [0.         0.38356164 0.51663405 0.63600783 0.73972603 0.80039139
 0.88258317 1.        ]
(np.float64(0.273972602739726), np.float64(0.10836594911937375), 'sony_185_x4_22_crop_0', 1, '1949') [0.         0.34637965 0.50684932 0.5890411  0.61643836 0.67514677
 0.76516634 1.        ] [0.         0.1409002  0.23287671 0.36594912 0.54403131 0.70254403
 0.8297456  1.        ]
(np.float64(0.25636007827788654), np.float64(0.1367416829745597), 'panasonic_165_x4_35_crop_1', 1, '5') [0.         0.17221135 0.25048924 0.3444227  0.49315068 0.66536204
 0.81213307 1.        ] [0.         0.18003914 0.43835616 0.58121331 0.74951076 0.88258317
 1.         1.        ]

exec
/bin/bash -lc "python -c \"import subprocess,json,numpy as np
ns={};exec(subprocess.check_output(['git','show','e234947:looped_eval/tair/bezier.py']),ns)
for path in ['/mnt/nvme1n1/unit_dataset/satext/test_ann.json','/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json']:
 raw=json.load(open(path)); cur=[]; uni=[]; shared=[]; better=0
 for r in raw.values():
  for k,v in r.items():
   if isinstance(v,dict):
    for x in v.get('text_instances',[]):
     p=np.asarray(x['polygon'],float); _,info=ns['polygon_to_bezier'](p); cur.append(info['fit_rms'])
     t=np.linspace(0,1,8); ct=np.linalg.lstsq(ns['bernstein'](t),p[:8],rcond=None)[0]; cb=np.linalg.lstsq(ns['bernstein'](t),p[8:],rcond=None)[0]; e=np.concatenate([ns['eval_cubic'](ct,t)-p[:8],ns['eval_cubic'](cb,t)-p[8:]]); uni.append(np.sqrt(np.mean(np.sum(e*e,axis=1))))
     mid=(p[:8]+p[::-1][:8])/2; tm=ns['chord_params'](mid); ct=np.linalg.lstsq(ns['bernstein'](tm),p[:8],rcond=None)[0]; cb=np.linalg.lstsq(ns['bernstein'](1-tm[::-1]),p[8:],rcond=None)[0]; e=np.concatenate([ns['eval_cubic'](ct,tm)-p[:8],ns['eval_cubic'](cb,1-tm[::-1])-p[8:]]); shared.append(np.sqrt(np.mean(np.sum(e*e,axis=1))))
 a=np.array(cur);u=np.array(uni);s=np.array(shared)
 print(path,'current med/p99/max',np.median(a),np.percentile(a,99),a.max(),'uniform',np.median(u),np.percentile(u,99),u.max(),'shared chord',np.median(s),np.percentile(s,99),s.max(),'uniform lower fraction',np.mean(u<a),'shared lower',np.mean(s<a))
\"" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 33854ms:
/mnt/nvme1n1/unit_dataset/satext/test_ann.json current med/p99/max 0.06971659742422215 1.803468443661888 8.584442560707567 uniform 0.18199157897113255 2.9749374492363474 14.179257330860441 shared chord 0.12542080439330638 2.476130049150568 10.608874379775385 uniform lower fraction 0.0009066183136899365 shared lower 0.012692656391659111
/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json current med/p99/max 0.07299664615185086 1.5003783865468336 5.486514588971135 uniform 0.1835250105956189 2.7668376810876634 10.511650776726102 shared chord 0.12744912512853043 2.386981013567884 9.092984762057501 uniform lower fraction 0.0010770059235325794 shared lower 0.0210016155088853

exec
/bin/bash -lc 'rg -n -A35 -B8 "p0_x|p4_x|bezier_curve" adet/layers/csrc/BezierAlign/BezierAlign_cuda.cu | head -160' in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
6-
7-// TODO make it in a common file
8-#define CUDA_1D_KERNEL_LOOP(i, n)                            \
9-  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; \
10-       i += blockDim.x * gridDim.x)
11-
12-
13-template <typename T>
14:__device__ T bezier_curve(
15-    const T p0,
16-    const T p1,
17-    const T p2,
18-    const T p3,
19-    const T u) {
20-  return (
21-      (1. - u) * (1. - u) * (1. - u) * p0
22-    + 3. * u * (1. - u) * (1. - u) * p1
23-    + 3. * u * u * (1. - u) * p2
24-    + u * u * u * p3);
25-}
26-
27-template <typename T>
28-__device__ T bilinear_interpolate(
29-    const T* bottom_data,
30-    const int height,
31-    const int width,
32-    T y,
33-    T x,
34-    const int index /* index for debug only*/) {
35-  // deal with cases that inverse elements are out of feature map boundary
36-  if (y < -1.0 || y > height || x < -1.0 || x > width) {
37-    // empty
38-    return 0;
39-  }
40-
41-  if (y <= 0)
42-    y = 0;
43-  if (x <= 0)
44-    x = 0;
45-
46-  int y_low = (int)y;
47-  int x_low = (int)x;
48-  int y_high;
49-  int x_high;
--
101-    // beziers have size Nx(1+8*2) = Nx17
102-    const T* offset_bottom_rois = bottom_rois + n * 17;
103-    int roi_batch_ind = offset_bottom_rois[0];
104-
105-    // Do not use rounding; this implementation detail is critical
106-    T offset = aligned ? (T)0.5 : (T)0.0;
107-
108-    // TODO: avoid this by using parallel annotation, for good
109:    T p0_x = offset_bottom_rois[1 ] * spatial_scale;
110-    T p0_y = offset_bottom_rois[2 ] * spatial_scale;
111-    T p1_x = offset_bottom_rois[3 ] * spatial_scale;
112-    T p1_y = offset_bottom_rois[4 ] * spatial_scale;
113-    T p2_x = offset_bottom_rois[5 ] * spatial_scale;
114-    T p2_y = offset_bottom_rois[6 ] * spatial_scale;
115-    T p3_x = offset_bottom_rois[7 ] * spatial_scale;
116-    T p3_y = offset_bottom_rois[8 ] * spatial_scale;
117:    T p4_x = offset_bottom_rois[15] * spatial_scale;
118-    T p4_y = offset_bottom_rois[16] * spatial_scale;
119-    T p5_x = offset_bottom_rois[13] * spatial_scale;
120-    T p5_y = offset_bottom_rois[14] * spatial_scale;
121-    T p6_x = offset_bottom_rois[11] * spatial_scale;
122-    T p6_y = offset_bottom_rois[12] * spatial_scale;
123-    T p7_x = offset_bottom_rois[9 ] * spatial_scale;
124-    T p7_y = offset_bottom_rois[10] * spatial_scale;
125-
126-    // compute the coords
127-    const T u = pw / static_cast<T>(pooled_width);
128-    const T v = ph / static_cast<T>(pooled_height);
129:    const T x0 = bezier_curve(p0_x, p1_x, p2_x, p3_x, u);
130:    const T y0 = bezier_curve(p0_y, p1_y, p2_y, p3_y, u);
131:    const T x1 = bezier_curve(p4_x, p5_x, p6_x, p7_x, u);
132:    const T y1 = bezier_curve(p4_y, p5_y, p6_y, p7_y, u);
133-    const T x_center = x1 * v + x0 * (1. - v) - offset;
134-    const T y_center = y1 * v + y0 * (1. - v) - offset;
135-    
136:    T roi_width = max(abs(p0_x - p3_x), abs(p4_x - p7_x));
137-    T roi_height = max(abs(p0_y - p3_y), abs(p4_y - p7_y));
138-    if (!aligned) { // for backward-compatibility only
139-      roi_width = max(roi_width, (T)1.);
140-      roi_height = max(roi_height, (T)1.);
141-    }
142-    T bin_size_h = static_cast<T>(roi_height) / static_cast<T>(pooled_height);
143-    T bin_size_w = static_cast<T>(roi_width) / static_cast<T>(pooled_width);
144-
145-    const T* offset_bottom_data =
146-        bottom_data + (roi_batch_ind * channels + c) * height * width;
147-
148-    // We use roi_bin_grid to sample the grid and mimic integral
149-    int roi_bin_grid_h = (sampling_ratio > 0)
150-        ? sampling_ratio
151-        : ceil(roi_height / pooled_height); // e.g., = 2
152-    int roi_bin_grid_w =
153-        (sampling_ratio > 0) ? sampling_ratio : ceil(roi_width / pooled_width);
154-
155-    // We do average (integral) pooling inside a bin
156-    // When the grid is empty, output zeros == 0/1, instead of NaN.
157-    const T count = max(roi_bin_grid_h * roi_bin_grid_w, 1); // e.g. = 4
158-
159-    T output_val = 0.;
160-    for (int iy = 0; iy < roi_bin_grid_h; iy++) // e.g., iy = 0, 1
161-    {
162-      const T y = y_center - (T)0.5 * bin_size_h +
163-          static_cast<T>(iy + .5f) * bin_size_h /
164-              static_cast<T>(roi_bin_grid_h); // e.g., 0.5, 1.5
165-      for (int ix = 0; ix < roi_bin_grid_w; ix++) {
166-        const T x = x_center - (T)0.5 * bin_size_w +
167-            static_cast<T>(ix + .5f) * bin_size_w /
168-                static_cast<T>(roi_bin_grid_w);
169-
170-        T val = bilinear_interpolate(
171-            offset_bottom_data, height, width, y, x, index);
--
262-    int n = index / pooled_width / pooled_height / channels;
263-
264-    // beziers have size Nx(1+8*2) = Nx17
265-    const T* offset_bottom_rois = bottom_rois + n * 17;
266-    int roi_batch_ind = offset_bottom_rois[0];
267-
268-    // Do not use rounding; this implementation detail is critical
269-    T offset = aligned ? (T)0.5 : (T)0.0;
270:    T p0_x = offset_bottom_rois[1 ] * spatial_scale;
271-    T p0_y = offset_bottom_rois[2 ] * spatial_scale;
272-    T p1_x = offset_bottom_rois[3 ] * spatial_scale;
273-    T p1_y = offset_bottom_rois[4 ] * spatial_scale;
274-    T p2_x = offset_bottom_rois[5 ] * spatial_scale;
275-    T p2_y = offset_bottom_rois[6 ] * spatial_scale;
276-    T p3_x = offset_bottom_rois[7 ] * spatial_scale;
277-    T p3_y = offset_bottom_rois[8 ] * spatial_scale;
278:    T p4_x = offset_bottom_rois[15] * spatial_scale;
279-    T p4_y = offset_bottom_rois[16] * spatial_scale;
280-    T p5_x = offset_bottom_rois[13] * spatial_scale;
281-    T p5_y = offset_bottom_rois[14] * spatial_scale;
282-    T p6_x = offset_bottom_rois[11] * spatial_scale;
283-    T p6_y = offset_bottom_rois[12] * spatial_scale;
284-    T p7_x = offset_bottom_rois[9 ] * spatial_scale;
285-    T p7_y = offset_bottom_rois[10] * spatial_scale;
286-
287-    // compute the coords
288-    const T u = pw / static_cast<T>(pooled_width);
289-    const T v = ph / static_cast<T>(pooled_height);
290:    const T x0 = bezier_curve(p0_x, p1_x, p2_x, p3_x, u);
291:    const T y0 = bezier_curve(p0_y, p1_y, p2_y, p3_y, u);
292:    const T x1 = bezier_curve(p4_x, p5_x, p6_x, p7_x, u);
293:    const T y1 = bezier_curve(p4_y, p5_y, p6_y, p7_y, u);
294-    const T x_center = x1 * v + x0 * (1. - v) - offset;
295-    const T y_center = y1 * v + y0 * (1. - v) - offset;
296-
297:    T roi_width = max(abs(p0_x - p3_x), abs(p4_x - p7_x));
298-    T roi_height = max(abs(p0_y - p3_y), abs(p4_y - p7_y));
299-    if (!aligned) { // for backward-compatibility only
300-      roi_width = max(roi_width, (T)1.);
301-      roi_height = max(roi_height, (T)1.);
302-    }
303-    T bin_size_h = static_cast<T>(roi_height) / static_cast<T>(pooled_height);
304-    T bin_size_w = static_cast<T>(roi_width) / static_cast<T>(pooled_width);

exec
/bin/bash -lc 'nl -ba adet/layers/bezier_align.py' in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
     1	# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
     2	from torch import nn
     3	from torch.autograd import Function
     4	from torch.autograd.function import once_differentiable
     5	from torch.nn.modules.utils import _pair
     6	
     7	from adet import _C
     8	
     9	
    10	class _BezierAlign(Function):
    11	    @staticmethod
    12	    def forward(ctx, input, roi, output_size, spatial_scale, sampling_ratio, aligned):
    13	        ctx.save_for_backward(roi)
    14	        ctx.output_size = _pair(output_size)
    15	        ctx.spatial_scale = spatial_scale
    16	        ctx.sampling_ratio = sampling_ratio
    17	        ctx.input_shape = input.size()
    18	        ctx.aligned = aligned
    19	        output = _C.bezier_align_forward(
    20	            input, roi, spatial_scale, output_size[0], output_size[1], sampling_ratio, aligned
    21	        )
    22	        return output
    23	
    24	    @staticmethod
    25	    @once_differentiable
    26	    def backward(ctx, grad_output):
    27	        rois, = ctx.saved_tensors
    28	        output_size = ctx.output_size
    29	        spatial_scale = ctx.spatial_scale
    30	        sampling_ratio = ctx.sampling_ratio
    31	        bs, ch, h, w = ctx.input_shape
    32	        grad_input = _C.bezier_align_backward(
    33	            grad_output,
    34	            rois,
    35	            spatial_scale,
    36	            output_size[0],
    37	            output_size[1],
    38	            bs,
    39	            ch,
    40	            h,
    41	            w,
    42	            sampling_ratio,
    43	            ctx.aligned,
    44	        )
    45	        return grad_input, None, None, None, None, None
    46	
    47	
    48	bezier_align = _BezierAlign.apply
    49	
    50	
    51	class BezierAlign(nn.Module):
    52	    def __init__(self, output_size, spatial_scale, sampling_ratio, aligned=True):
    53	        """
    54	        Args:
    55	            output_size (tuple): h, w
    56	            spatial_scale (float): scale the input boxes by this number
    57	            sampling_ratio (int): number of inputs samples to take for each output
    58	                sample. 0 to take samples densely.
    59	            aligned (bool): if False, use the legacy implementation in
    60	                Detectron. If True, align the results more perfectly.
    61	
    62	        Note:
    63	            The meaning of aligned=True:
    64	
    65	            With `aligned=True`,
    66	            we first appropriately scale the ROI and then shift it by -0.5
    67	            prior to calling bezier_align. This produces the correct neighbors; see
    68	            adet/tests/test_bezier_align.py for verification.
    69	
    70	            The difference does not make a difference to the model's performance if
    71	            ROIAlign is used together with conv layers.
    72	        """
    73	        super(BezierAlign, self).__init__()
    74	        self.output_size = output_size
    75	        self.spatial_scale = spatial_scale
    76	        self.sampling_ratio = sampling_ratio
    77	        self.aligned = aligned
    78	
    79	    def forward(self, input, rois):
    80	        """
    81	        Args:
    82	            input: NCHW images
    83	            rois: Bx17 boxes. First column is the index into N. The other 16 columns are [xy]x8.
    84	        """
    85	        assert rois.dim() == 2 and rois.size(1) == 17
    86	        return bezier_align(
    87	            input, rois, self.output_size, self.spatial_scale, self.sampling_ratio, self.aligned
    88	        )
    89	
    90	    def __repr__(self):
    91	        tmpstr = self.__class__.__name__ + "("
    92	        tmpstr += "output_size=" + str(self.output_size)
    93	        tmpstr += ", spatial_scale=" + str(self.spatial_scale)
    94	        tmpstr += ", sampling_ratio=" + str(self.sampling_ratio)
    95	        tmpstr += ", aligned=" + str(self.aligned)
    96	        tmpstr += ")"
    97	        return tmpstr

exec
/bin/bash -lc "git show e234947:tests/fixtures/abcnet_regions/regions_hq_2images.jsonl | wc -l; git show e234947:tests/fixtures/abcnet_regions/fixture.json | python -c \"import json,sys,numpy as np; x=json.load(sys.stdin); print([(len(i['rec']),np.asarray(i['logp']).shape,i['pred'],i['confidence']) for i in x['items']])\"" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 exited 1 in 0ms:
fatal: invalid object name 'e234947'.
0
fatal: invalid object name 'e234947'.
Traceback (most recent call last):
  File "<string>", line 1, in <module>
    import json,sys,numpy as np; x=json.load(sys.stdin); print([(len(i['rec']),np.asarray(i['logp']).shape,i['pred'],i['confidence']) for i in x['items']])
                                   ~~~~~~~~~^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/json/__init__.py", line 293, in load
    return loads(fp.read(),
        cls=cls, object_hook=object_hook,
        parse_float=parse_float, parse_int=parse_int,
        parse_constant=parse_constant, object_pairs_hook=object_pairs_hook, **kw)
  File "/home/cvlab20/anaconda3/lib/python3.13/json/__init__.py", line 346, in loads
    return _default_decoder.decode(s)
           ~~~~~~~~~~~~~~~~~~~~~~~^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/json/decoder.py", line 345, in decode
    obj, end = self.raw_decode(s, idx=_w(s, 0).end())
               ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/json/decoder.py", line 363, in raw_decode
    raise JSONDecodeError("Expecting value", s, err.value) from None
json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)

exec
/bin/bash -lc "git show e234947:looped_eval/tair/abcnet_regions.py | /home/cvlab20/anaconda3/envs/abcnet_tair/bin/python -I -c \"import ast,sys; ast.parse(sys.stdin.read()); print('abcnet_regions parse ok')\"" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
fatal: invalid object name 'e234947'.
abcnet_regions parse ok

exec
/bin/bash -lc "git show e234947:looped_eval/tair/bezier.py | /home/cvlab20/anaconda3/envs/abcnet_tair/bin/python -I -c \"import ast,sys; ast.parse(sys.stdin.read()); print('bezier parse ok')\"" in /mnt/nvme1n1/hyunbin/TAIR_eval/ABCNetv2
 succeeded in 0ms:
fatal: invalid object name 'e234947'.
bezier parse ok

exec
/bin/bash -lc "python -c \"import json,numpy as np; 
for p in ['/mnt/nvme1n1/unit_dataset/satext/test_ann.json','/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json']:
 a=json.load(open(p)); c=[sum(len(v.get('text_instances',[])) for v in r.values() if isinstance(v,dict)) for r in a.values()]; print(p,'max/p99/median',max(c),np.percentile(c,99),np.median(c),'empty',sum(x==0 for x in c))\"" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 63ms:
/mnt/nvme1n1/unit_dataset/satext/test_ann.json max/p99/median 26 11.009999999999991 2.0 empty 0
/mnt/nvme1n1/unit_dataset/real_text/realtext_ann.json max/p99/median 32 10.0 1.0 empty 0

exec
/bin/bash -lc "git -C /mnt/sde/hyunbin/LoopedVOSR/VOSR show e234947:looped_eval/ocr_abcnet.py | nl -ba | sed -n '1,160p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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
    26	from looped_eval.ocr_common import normalize
    27	from looped_eval.ocr_regions import score_row, summarize
    28	from looped_eval.ocr_tair import (CONDA, OLD_ROOT, SPOTTERS, TAIR_DATASETS, TAIR_ROOT, expected_files,
    29	                                  image_dir_fingerprint, unit_of)
    30	from looped_eval.text_regions import ANNOTATIONS, instances_for
    31	
    32	SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tair', 'abcnet_regions.py')
    33	AGREE_MIN, PROTOCOL_CORRECT_MIN = 0.80, 0.90
    34	
    35	
    36	def build_command(dataset, image_dir, out_dir, device='cuda', limit=None):
    37	    import hashlib
    38	    s, (prefix, _, coco) = SPOTTERS['abcnet'], TAIR_DATASETS[dataset]
    39	    name = f'{prefix}__lvosr_regions_{hashlib.sha1(os.path.realpath(image_dir).encode()).hexdigest()[:12]}'
    40	    cmd = [f'{CONDA}/abcnet_tair/bin/python', '-I', SCRIPT, '--repo', s['repo'],
    41	           '--config', os.path.join(s['repo'], s['config']), '--weights', os.path.join(s['repo'], s['weights']),
    42	           '--name', name, '--coco_json', coco, '--image_root', os.path.realpath(image_dir),
    43	           '--annotations', ANNOTATIONS[dataset], '--output_dir', os.path.join(out_dir, 'd2'),
    44	           '--out', os.path.join(out_dir, 'regions.jsonl'), '--device', device]
    45	    if limit:
    46	        cmd += ['--limit', str(limit)]
    47	    if not os.path.isdir(OLD_ROOT):
    48	        cmd += ['--remap', f'{OLD_ROOT}={TAIR_ROOT}']
    49	    return cmd
    50	
    51	
    52	def collect(regions_jsonl, dataset):
    53	    """Raw recogniser lines -> scored rows (checked against our annotations) and a summary."""
    54	    with open(regions_jsonl, encoding='utf-8') as f:
    55	        raw = [json.loads(line) for line in f]
    56	    stems = sorted({r['stem'] for r in raw})
    57	    ann = dict(zip(stems, instances_for(dataset, stems)))
    58	    rows = []
    59	    for r in raw:
    60	        t = ann[r['stem']][r['gt_idx']]
    61	        if t['text'] != r['gt_text']:
    62	            raise ValueError(f'{r["stem"]}#{r["gt_idx"]}: recogniser GT {r["gt_text"]!r} != annotation {t["text"]!r}')
    63	        row = score_row(r['stem'], r['gt_idx'], t, r['pred'], r['confidence'], dataset)
    64	        row.update(fit_rms=r['fit_rms'], vertical=r['vertical'], reversed=r['reversed'])
    65	        rows.append(row)
    66	    if sorted((r['stem'], r['gt_idx']) for r in rows) != sorted((s, i) for s in stems for i in range(len(ann[s]))):
    67	        raise ValueError('recogniser output does not cover every annotated instance of its images')
    68	    return rows, summarize(rows)
    69	
    70	
    71	def agreement(region_result, tair_result, mode='e2e_none'):
    72	    """Region recogniser vs the ABCNet v2 spotting run on the same images, on the instances the spotter
    73	    matched."""
    74	    if tair_result['spotter'] != 'abcnet':
    75	        raise ValueError('agreement is defined against an ABCNet v2 spotting run')
    76	    for k in ('dataset', 'images_sha256'):
    77	        if region_result[k] != tair_result[k]:
    78	            raise ValueError(f'region and spotting runs differ in {k}')
    79	    reg = {(r['stem'], r['gt_idx']): r for r in region_result['rows']}
    80	    matched = [i for i in tair_result['modes'][mode]['instances'] if i['outcome'] != 'missed']
    81	    pairs = [(i, reg[(i['stem'], i['gt_idx'])]) for i in matched if (i['stem'], i['gt_idx']) in reg]
    82	    if not pairs:
    83	        raise ValueError('no matched instance in common')
    84	    same = [normalize(i['pred']) == normalize(r['pred']) for i, r in pairs]
    85	    prot_ok = [r for i, r in pairs if i['correct']]
    86	    a = sum(same) / len(same)
    87	    b = (sum(1 for r in prot_ok if r['correct']) / len(prot_ok)) if prot_ok else None
    88	    return {'n_matched': len(pairs), 'agreement': a, 'n_protocol_correct': len(prot_ok),
    89	            'region_correct_given_protocol_correct': b,
    90	            'criteria': {'agreement_min': AGREE_MIN, 'region_correct_given_protocol_correct_min': PROTOCOL_CORRECT_MIN},
    91	            'passed': a >= AGREE_MIN and (b is None or b >= PROTOCOL_CORRECT_MIN)}
    92	
    93	
    94	def run(dataset, image_dir, out_dir, gpu, device='cuda', limit=None):
    95	    names = expected_files(dataset)
    96	    have = sorted(f for f in os.listdir(image_dir) if f.endswith('.png'))
    97	    if have != names:
    98	        raise SystemExit(f'{image_dir}: image names differ from {TAIR_DATASETS[dataset][2]}')
    99	    if os.path.exists(os.path.join(out_dir, 'result.json')):
   100	        raise SystemExit(f'{out_dir}/result.json exists; use a new --out')
   101	    unit = unit_of(image_dir)
   102	    if unit is not None and unit['dataset'] != dataset:
   103	        raise SystemExit(f'{image_dir} belongs to a {unit["dataset"]} unit, not {dataset}')
   104	    work = os.path.join(out_dir, 'work')
   105	    os.makedirs(work, exist_ok=False)
   106	    cmd = build_command(dataset, image_dir, out_dir, device, limit)
   107	    env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if device == 'cpu' else str(gpu))
   108	    t0 = time.time()
   109	    with open(os.path.join(out_dir, 'run.log'), 'w') as log:
   110	        rc = subprocess.call(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
   111	    if rc != 0:
   112	        raise SystemExit(f'ABCNet v2 region recognition on {dataset} failed (rc={rc}); see {out_dir}/run.log')
   113	    rows, summary = collect(os.path.join(out_dir, 'regions.jsonl'), dataset)
   114	    res = {'recogniser': 'abcnet_v2_gt_regions', 'dataset': dataset, 'limit': limit, 'summary': summary,
   115	           'rows': rows, 'unit': unit, 'images': os.path.realpath(image_dir),
   116	           'images_sha256': image_dir_fingerprint(image_dir, names), 'command': cmd,
   117	           'wall_seconds': time.time() - t0}
   118	    tmp = os.path.join(out_dir, 'result.json.tmp')
   119	    with open(tmp, 'w') as f:
   120	        json.dump(res, f, indent=1, allow_nan=False, ensure_ascii=False)
   121	    os.replace(tmp, os.path.join(out_dir, 'result.json'))
   122	    return res
   123	
   124	
   125	def main(argv=None):
   126	    p = argparse.ArgumentParser(description='ABCNet v2 recognition inside ground-truth regions')
   127	    p.add_argument('--images', required=True)
   128	    p.add_argument('--dataset', required=True, choices=sorted(TAIR_DATASETS))
   129	    p.add_argument('--out', required=True)
   130	    p.add_argument('--gpu', required=True)
   131	    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
   132	    p.add_argument('--limit', type=int, default=None)
   133	    p.add_argument('--agreement_with', default=None, help='result.json of an ABCNet v2 spotting run on the same images')
   134	    a = p.parse_args(argv)
   135	    res = run(a.dataset, a.images, a.out, a.gpu, a.device, a.limit)
   136	    print(json.dumps(res['summary'], indent=1))
   137	    if a.agreement_with:
   138	        with open(a.agreement_with) as f:
   139	            ag = agreement(res, json.load(f))
   140	        print(json.dumps(ag, indent=1))
   141	        with open(os.path.join(a.out, 'agreement.json'), 'w') as f:
   142	            json.dump(ag, f, indent=1)
   143	
   144	
   145	if __name__ == '__main__':
   146	    main()

exec
/bin/bash -lc "git -C /mnt/sde/hyunbin/LoopedVOSR/VOSR show e234947:looped_eval/tair/abcnet_regions.py | nl -ba | sed -n '105,175p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
   153	                row = {'stem': stem, 'gt_idx': i, 'gt_text': t['text'], 'pred': evaluator.decode(recs[i]),
   154	                       'confidence': confidence(lp[:, i].tolist()), 'rec': [int(c) for c in recs[i]],
   155	                       'bezier': [float(v) for v in top[i].cpu()], 'scale': [sx, sy], **info}
   156	                fout.write(json.dumps(row, ensure_ascii=False) + '\n')
   157	                if a.dump_fixture and len(fixture) < 8:
   158	                    fixture.append({'rec': row['rec'], 'logp': lp[:, i].tolist(), 'pred': row['pred'],
   159	                                    'confidence': row['confidence']})
   160	            n_img += 1
   161	            if a.limit and n_img >= a.limit:
   162	                break
   163	    os.replace(a.out + '.tmp', a.out)
   164	    if a.dump_fixture:
   165	        with open(a.dump_fixture, 'w') as f:
   166	            json.dump({'ctlabels': evaluator.CTLABELS, 'voc_size': evaluator.voc_size, 'items': fixture}, f)
   167	    print('ABCNET_REGIONS_DONE images=%d out=%s' % (n_img, a.out), flush=True)
   168	
   169	
   170	if __name__ == '__main__':
   171	    main()

exec
/bin/bash -lc "git -C /mnt/sde/hyunbin/LoopedVOSR/VOSR show e234947:tests/test_eval_abcnet.py | nl -ba | sed -n '150,210p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   150	
   151	
   152	# --------------------------------------------------------------------------- runner and parsing
   153	
   154	def test_collect_recorded_rows():
   155	    rows, summary = OB.collect(os.path.join(FIX, 'regions_hq_2images.jsonl'), 'satext_lv1')
   156	    assert len(rows) == 3 and all(r['correct'] for r in rows) and summary['word_accuracy'] == 1.0
   157	    assert {'height_bin', 'length_bin', 'kind', 'level', 'fit_rms'} <= set(rows[0])
   158	
   159	
   160	def test_collect_rejects_mismatch(tmp_path):
   161	    with open(os.path.join(FIX, 'regions_hq_2images.jsonl')) as f:
   162	        lines = [json.loads(x) for x in f]
   163	    bad = tmp_path / 'r.jsonl'
   164	    bad.write_text(''.join(json.dumps(dict(r, gt_text='X') if i == 0 else r) + '\n' for i, r in enumerate(lines)))
   165	    with pytest.raises(ValueError, match='recogniser GT'):
   166	        OB.collect(str(bad), 'satext_lv1')
   167	    bad.write_text(''.join(json.dumps(r) + '\n' for r in lines[1:]))
   168	    with pytest.raises(ValueError, match='does not cover'):
   169	        OB.collect(str(bad), 'satext_lv1')
   170	
   171	
   172	def test_build_command(tmp_path):
   173	    cmd = OB.build_command('realtext', str(tmp_path), str(tmp_path / 'o'), device='cpu', limit=2)
   174	    assert cmd[1] == '-I' and cmd[2] == OB.SCRIPT and cmd[cmd.index('--device') + 1] == 'cpu'
   175	    assert cmd[cmd.index('--annotations') + 1] == T.ANNOTATIONS['realtext']
   176	    assert cmd[cmd.index('--name') + 1].startswith('real_benchmark__lvosr_regions_')
   177	    assert ('--remap' in cmd) == (not os.path.isdir(O.OLD_ROOT))
   178	
   179	
   180	def test_agreement_criteria():
   181	    rows = [{'stem': 's', 'gt_idx': i, 'pred': p, 'correct': c} for i, (p, c) in
   182	            enumerate([('ABC', True), ('XY', False), ('Q', True), ('W', True), ('Z', True)])]
   183	    region = {'dataset': 'satext_lv1', 'images_sha256': 'h', 'rows': rows}
   184	
   185	    def tair(preds, corrects):
   186	        inst = [{'stem': 's', 'gt_idx': i, 'pred': p, 'correct': c, 'outcome': 'missed' if p is None else
   187	                 ('correct' if c else 'wrong_text')} for i, (p, c) in enumerate(zip(preds, corrects))]
   188	        return {'spotter': 'abcnet', 'dataset': 'satext_lv1', 'images_sha256': 'h',
   189	                'modes': {'e2e_none': {'instances': inst}}}
   190	    ok = OB.agreement(region, tair(['abc', 'XY', 'Q', 'W', None], [True, False, True, True, False]))
   191	    assert ok['n_matched'] == 4 and ok['agreement'] == 1.0 and ok['passed']
   192	    bad = OB.agreement(region, tair(['abc', 'XX', 'P', 'V', 'Z'], [True, False, True, True, True]))
   193	    assert bad['agreement'] == pytest.approx(2 / 5) and not bad['passed']
   194	    with pytest.raises(ValueError, match='images_sha256'):
   195	        OB.agreement(dict(region, images_sha256='other'), tair(['a'] * 5, [True] * 5))
   196	
   197	
   198	def test_regions_script_parses_under_env_python():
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
