OpenAI Codex v0.175.0
--------
workdir: /mnt/sde/hyunbin/LoopedVOSR
model: gpt-5.6-sol
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 01a264ec-815d-72c3-9133-da1414c93e6f
--------
user
You are the independent, adversarial code reviewer for the EVALUATION side of the "Looped VOSR" experiment, round 4 (confirmation of the two items left open in round 3). Verify against the code on disk; do not take the author's word for anything.

Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (upstream = HEAD 516f292, nothing committed on top). Scope (new files): `eval_looped.py`, `looped_eval/*.py`, `stage0/*.py`, `tests/test_eval_core.py`. Your earlier reports: /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md, gate2_eval_r2_out.md, gate2_eval_r3_out.md (final answers near the end of each). After round 3: EV-02, EV-03, EV-04, EV-05 RESOLVED; EV-01 PARTIAL (version-1 manifest path dropped `save_images` and returned done); EV-06 PARTIAL plus new EV-R3-01 (a local named `passes` in `stage0/assert_equivalence.py` main shadowed the helper, so every normal run crashed).

Author's response:
- EV-R3-01 / EV-06: the local in `stage0/assert_equivalence.py` main is renamed to `per_pass`. Two new tests drive `main()` end to end on a tiny CPU LightningDiT with mocked checkpoint/pipeline loading: a PASS case (identical weights: exit 0, written JSON has pass = true, n_images = 2, all diffs 0 for loops 1/2/4) and a FAIL case (one block weight perturbed: exit 1, pass = false, every diff > 0).
- EV-01: a version-1 manifest now exits with a message naming the unit and the reason unless `--accept_legacy` is passed; with the flag the comparable keys (including batch_size taken from the summary) are still compared and must match. Version 2 is unchanged.
- Added parametrised `--help` smoke tests for `eval_looped.py` and every `stage0/*.py` script. 31 tests pass.

Your tasks:
1. EV-01, EV-06 and EV-R3-01: is each now fixed, correctly and completely? Quote file:line. Mark each RESOLVED, PARTIAL (say exactly what remains) or NOT RESOLVED. Check in particular that the end-to-end tests really execute the verdict path of `main()` (not a mocked-out verdict), and that no other script in scope has the same kind of name-shadowing or never-executed-main defect that would crash or mis-report on first real use (read each `main` for obvious runtime errors: undefined names, wrong argument names, shadowed helpers).
2. Regressions from this round only (pixels, metric values, resume behaviour).
3. New BLOCKER/MAJOR issues only. No new minors or style points; do not re-open items already RESOLVED unless this round broke them.

Format: one block per item with status and evidence; then "Regressions" and "New issues" (say "none" if none). Finish with a final line that begins with the token `G2E-R4-VERDICT-Q9L2:` followed by a space and exactly one word, PASS or FINDINGS. PASS means EV-01, EV-06 and EV-R3-01 are RESOLVED and there are no new BLOCKER/MAJOR issues.

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll verify the round-3 findings against the current files and diffs, then trace the new tests through the real `main()` verdict path and smoke-review every in-scope entrypoint.
exec
/bin/bash -lc 'git status --short && git rev-parse HEAD && git diff --stat && git diff -- eval_looped.py looped_eval stage0 tests/test_eval_core.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
 A configs/looped/A_c1.yml
 A configs/looped/A_loop.yml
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
?? configs/looped/A_loop_rms.yml
516f292b99cf23c76fdc33351e86dc4f97711fe8
 configs/looped/A_c1.yml                 | 117 +++++++
 configs/looped/A_loop.yml               | 117 +++++++
 configs/looped/B_c1.yml                 | 117 +++++++
 configs/looped/B_loop.yml               | 117 +++++++
 configs/looped/C_c1.yml                 | 117 +++++++
 configs/looped/C_loop.yml               | 117 +++++++
 configs/looped/satext_train_dataset.txt |   1 +
 eval_looped.py                          | 270 ++++++++++++++++
 looped_eval/__init__.py                 |   1 +
 looped_eval/data.py                     |  49 +++
 looped_eval/metrics.py                  |  69 +++++
 looped_eval/noise.py                    |  21 ++
 looped_eval/pipeline.py                 | 253 +++++++++++++++
 looped_eval/summarize.py                |  26 ++
 models/lightningdit.py                  |  91 ++++--
 stage0/assert_equivalence.py            |  79 +++++
 stage0/block_probe.py                   |  75 +++++
 stage0/common.py                        |  99 ++++++
 stage0/crosscheck_upstream.py           |  76 +++++
 stage0/repeat_skip.py                   |  74 +++++
 stage0/repro_variants.py                |  65 ++++
 stage0/teacher_gap.py                   | 103 +++++++
 tests/gpu_zero_fuse_equiv.py            |  52 ++++
 tests/test_eval_core.py                 | 444 ++++++++++++++++++++++++++
 tests/test_looped.py                    | 530 ++++++++++++++++++++++++++++++++
 tools/make_satext_list.py               |  22 ++
 train_vosr_distill.py                   | 162 +++++++++-
 vosr.py                                 |  59 +++-
 28 files changed, 3270 insertions(+), 53 deletions(-)
diff --git a/eval_looped.py b/eval_looped.py
new file mode 100644
index 0000000..4147567
--- /dev/null
+++ b/eval_looped.py
@@ -0,0 +1,270 @@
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
+                        if any(L > 1 for L in a.n_loops) and not pipe.model.has_loop_fuse:
+                            raise SystemExit(f'n_loops > 1 requested but {weight_path} has no loop_fuse')
+                        metrics = Metrics(EVERY_SEED + FIRST_SEED_ONLY, a.device)
+                    run_config(pipe, metrics, a, tag, dataset, pairs, scale, seed, n_steps, n_loops, cfs,
+                               manifests)
+
+
+if __name__ == '__main__':
+    main()
diff --git a/looped_eval/__init__.py b/looped_eval/__init__.py
new file mode 100644
index 0000000..911228d
--- /dev/null
+++ b/looped_eval/__init__.py
@@ -0,0 +1 @@
+"""Evaluation helpers for the Looped VOSR experiment (see eval_looped.py)."""
diff --git a/looped_eval/data.py b/looped_eval/data.py
new file mode 100644
index 0000000..7003bd4
--- /dev/null
+++ b/looped_eval/data.py
@@ -0,0 +1,49 @@
+"""Benchmark definitions and LQ/HQ pairing.
+
+Each dataset is (LQ dir, HQ dir, upscale factor applied to the LQ image, expected pair count).
+Pairs are matched by filename stem; the pair list is sorted by stem, and the position in that
+sorted list is the image index used for noise (looped_eval.noise).
+"""
+import os
+
+IMG_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}
+
+_NV = '/mnt/nvme1n1/unit_dataset'
+DATASETS = {
+    'satext_lv1': (f'{_NV}/satext_test_level_deg/lv1', f'{_NV}/satext/test', 4, 1000),
+    'satext_lv2': (f'{_NV}/satext_test_level_deg/lv2', f'{_NV}/satext/test', 4, 1000),
+    'satext_lv3': (f'{_NV}/satext_test_level_deg/lv3', f'{_NV}/satext/test', 4, 1000),
+    'realtext': (f'{_NV}/real_text/LQ', f'{_NV}/real_text/HQ', 4, 847),
+    'realsr': ('/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_LR',
+               '/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR', 4, 100),
+    # ScreenSR ships LR already at 512x512 (same size as HR), so the upscale factor is 1.
+    'screensr': ('/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/LR_512',
+                 '/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512', 1, 130),
+}
+
+
+def _stem_map(folder):
+    out = {}
+    for f in os.listdir(folder):
+        stem, ext = os.path.splitext(f)
+        if ext.lower() in IMG_EXTENSIONS:
+            assert stem not in out, f'duplicate stem {stem!r} in {folder}'
+            out[stem] = os.path.join(folder, f)
+    return out
+
+
+def list_pairs(lq_dir, hq_dir, expected=None):
+    """Return [(stem, lq_path, hq_path)] sorted by stem. Asserts a full 1:1 pairing."""
+    lq, hq = _stem_map(lq_dir), _stem_map(hq_dir)
+    only_lq, only_hq = sorted(set(lq) - set(hq)), sorted(set(hq) - set(lq))
+    assert not only_lq and not only_hq, (
+        f'unpaired files: {len(only_lq)} LQ-only (e.g. {only_lq[:3]}), '
+        f'{len(only_hq)} HQ-only (e.g. {only_hq[:3]}) in {lq_dir} vs {hq_dir}')
+    if expected is not None:
+        assert len(lq) == expected, f'{lq_dir}: expected {expected} pairs, found {len(lq)}'
+    return [(s, lq[s], hq[s]) for s in sorted(lq)]
+
+
+def dataset_pairs(name):
+    lq_dir, hq_dir, scale, n = DATASETS[name]
+    return list_pairs(lq_dir, hq_dir, n), scale
diff --git a/looped_eval/metrics.py b/looped_eval/metrics.py
new file mode 100644
index 0000000..871763a
--- /dev/null
+++ b/looped_eval/metrics.py
@@ -0,0 +1,69 @@
+"""Image metrics through pyiqa, computed on 8-bit images (what a saved PNG holds).
+
+Import looped_eval.pipeline first so torch.hub points at preset/ckpts/torch_cache; pyiqa then
+caches its weights under preset/ckpts/torch_cache/pyiqa.
+
+Names -> pyiqa constructor (pyiqa 0.1.15):
+  psnr_rgb   create_metric('psnr', test_y_channel=False)                      RGB, data range 1
+  psnr_y     create_metric('psnr', test_y_channel=True, color_space='ycbcr')   BT.601 Y (BasicSR/Matlab)
+  psnr_yiq   create_metric('psnry')            pyiqa default Y: YIQ luma, the package default
+  ssim_rgb   create_metric('ssimc')
+  ssim_y     create_metric('ssim', test_y_channel=True, color_space='ycbcr')
+  ssim_yiq   create_metric('ssim')             pyiqa default Y (YIQ)
+  lpips      create_metric('lpips')            AlexNet, v0.1
+  dists, musiq (koniq10k), niqe, maniqa (koniq): pyiqa defaults.
+MANIQA takes fixed uniform crops in eval mode; it is still called one image at a time so that
+its score cannot depend on batch composition.
+"""
+import numpy as np
+import torch
+
+import pyiqa
+
+SPECS = {
+    'psnr_rgb': ('psnr', dict(test_y_channel=False)),
+    'psnr_y': ('psnr', dict(test_y_channel=True, color_space='ycbcr')),
+    'psnr_yiq': ('psnry', {}),
+    'ssim_rgb': ('ssimc', {}),
+    'ssim_y': ('ssim', dict(test_y_channel=True, color_space='ycbcr')),
+    'ssim_yiq': ('ssim', {}),
+    'lpips': ('lpips', {}),
+    'dists': ('dists', {}),
+    'musiq': ('musiq', {}),
+    'niqe': ('niqe', {}),
+    'maniqa': ('maniqa', {}),
+}
+EVERY_SEED = ['psnr_rgb', 'psnr_y', 'psnr_yiq', 'ssim_rgb', 'ssim_y', 'ssim_yiq',
+              'lpips', 'dists', 'musiq']
+FIRST_SEED_ONLY = ['niqe', 'maniqa']
+PER_IMAGE = {'maniqa'}
+
+
+def u8_to_tensor(imgs, device):
+    """list of HxWx3 uint8 -> float (N,3,H,W) in [0,1]."""
+    a = np.stack(imgs).astype(np.float32) / 255.0
+    return torch.from_numpy(a).permute(0, 3, 1, 2).contiguous().to(device)
+
+
+class Metrics:
+    def __init__(self, names, device):
+        self.device = device
+        self.m = {n: pyiqa.create_metric(SPECS[n][0], device=device, **SPECS[n][1]) for n in names}
+
+    @torch.no_grad()
+    def __call__(self, sr_u8, hq_u8, names=None):
+        """Per-image scores {name: [float]*N} for the requested names."""
+        sr = u8_to_tensor(sr_u8, self.device)
+        hq = u8_to_tensor(hq_u8, self.device)
+        out = {}
+        for n in (names or self.m):
+            m = self.m[n]
+            if n in PER_IMAGE:
+                s = torch.cat([m(sr[i:i + 1]).flatten() for i in range(sr.shape[0])])
+            elif m.metric_mode == 'FR':
+                s = m(sr, hq).flatten()
+            else:
+                s = m(sr).flatten()
+            assert s.numel() == sr.shape[0], (n, s.shape)
+            out[n] = [float(v) for v in s.cpu()]
+        return out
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
diff --git a/looped_eval/pipeline.py b/looped_eval/pipeline.py
new file mode 100644
index 0000000..d5b4922
--- /dev/null
+++ b/looped_eval/pipeline.py
@@ -0,0 +1,253 @@
+"""Released one-step inference path (inference_vosr_onestep.py, non-tiled branch) with fixed noise.
+
+Mirrors the released script step by step:
+  PIL bicubic resize of the LQ image by `scale` -> to_tensor*2-1 -> encode_dispatch (posterior mode,
+  no VAE tiling) -> DINOv2 features (released get_venc_features) -> one-step flow sampling ->
+  decode_dispatch with the light decoder -> ToPILImage quantisation (truncating, x*255 -> uint8)
+  -> colour fix (released wavelet_color_fix / adain_color_fix).
+The only change is that the initial noise is supplied (looped_eval.noise) instead of
+torch.randn_like on the global CUDA generator.
+"""
+import argparse
+import glob
+import inspect
+import json
+import os
+import sys
+
+import numpy as np
+import torch
+from PIL import Image
+from safetensors.torch import load_file
+from torchvision import transforms
+
+VOSR_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
+CKPT_ROOT = os.path.join(VOSR_ROOT, 'preset', 'ckpts')
+TORCH_CACHE = os.path.join(CKPT_ROOT, 'torch_cache')
+if VOSR_ROOT not in sys.path:
+    sys.path.insert(0, VOSR_ROOT)
+
+import inference_vosr_onestep as ref  # noqa: E402  (released helpers; sets a cwd-relative hub dir)
+from models.lightningdit import LightningDiT  # noqa: E402
+from models.light_decoder import LightDecoder  # noqa: E402
+from tiled_vae import encode_dispatch, decode_dispatch  # noqa: E402
+from vosr import VOSR  # noqa: E402
+
+# The released script calls torch.hub.set_dir('preset/ckpts/torch_cache') relative to its cwd
+# (VOSR/). Point it at the same directory absolutely so DINOv2 and pyiqa weights resolve there
+# from any cwd. pyiqa reads torch.hub.get_dir() at import, so import pyiqa after this module.
+torch.hub.set_dir(TORCH_CACHE)
+
+COLOR_FIXES = ('wavelet', 'adain', 'nofix')
+
+
+# ----------------------------------------------------------------------------- checkpoints
+
+def resolve_checkpoint(ckpt, step=None, weights='ema'):
+    """Return (weight_path, args_json_path, tag).
+
+    Released dir: <ckpt>/checkpoints/ema_model.safetensors (+ <ckpt>/args.json); `step` must be None.
+    Run dir: <ckpt>/checkpoints/checkpoint-<step>/clean_weights/{ema_model|model}.safetensors, as
+    train_vosr_distill.py saves it (the older <ckpt>/checkpoint-<step>/ is also accepted), with
+    <ckpt>/args.json. <step> is matched numerically (any zero padding).
+    Default tag: released '<dir>_<weights>'; run '<parent of ckpt>_step<step>_<weights>'. Two config
+    dirs under one run name would share a tag; eval_looped's unit manifest then fails loudly.
+    """
+    ckpt = os.path.abspath(ckpt)
+    fname = {'ema': 'ema_model.safetensors', 'raw': 'model.safetensors'}[weights]
+    args_json = os.path.join(ckpt, 'args.json')
+    assert os.path.isfile(args_json), f'missing {args_json}'
+    if step is None:
+        path = os.path.join(ckpt, 'checkpoints', fname)
+        tag = f'{os.path.basename(ckpt)}_{weights}'
+    else:
+        # the training script saves under <run>/checkpoints/checkpoint-XXXXXXXX/
+        cands = glob.glob(os.path.join(ckpt, 'checkpoints', 'checkpoint-*')) + glob.glob(os.path.join(ckpt, 'checkpoint-*'))
+        hits = [d for d in cands
+                if d.rsplit('-', 1)[-1].isdigit() and int(d.rsplit('-', 1)[-1]) == step]
+        assert len(hits) == 1, f'expected one checkpoint-* dir for step {step} in {ckpt}, got {hits}'
+        path = os.path.join(hits[0], 'clean_weights', fname)
+        # <ckpt> is the training script's auto-named config dir (ldit_distill_...), identical across
+        # runs; the run name is its parent (e.g. runs/A_loop_rms/ldit_.../ -> A_loop_rms).
+        tag = f'{os.path.basename(os.path.dirname(ckpt))}_step{step}_{weights}'
+    assert os.path.isfile(path), f'missing weights {path}'
+    return path, args_json, tag
+
+
+def load_run_args(args_json):
+    """args.json as a Namespace, with the released script's inference defaults filled in."""
+    with open(args_json) as f:
+        a = argparse.Namespace(**json.load(f))
+    if getattr(a, 'auxiliary_time_cond', None) is None:  # released onestep script default
+        a.auxiliary_time_cond = True
+    a.auxiliary_time_cond = bool(a.auxiliary_time_cond)
+    a.posterior_mode = True  # released CLI default (--posterior_mode, BooleanOptionalAction, True)
+    a.vae_tile_size = 0      # released default: full-image VAE
+    a.ae_path = os.path.join(VOSR_ROOT, getattr(a, 'ae_path', 'preset/ckpts/stable-diffusion-2-1-base'))
+    return a
+
+
+def model_kwargs(args, auxiliary_time_cond=None, **extra):
+    """LightningDiT constructor arguments exactly as the released scripts pass them."""
+    base = 4 if args.ae_type == 'sd2' else 16
+    return dict(
+        input_size=args.resolution // 8, patch_size=args.patch_size,
+        in_channels=2 * base, out_channels=base, hidden_size=args.dim, depth=args.depth,
+        num_heads=args.num_heads, mlp_ratio=args.mlp_ratio, z_dims=args.enc_dim,
+        encdim_ratio=args.encdim_ratio,
+        auxiliary_time_cond=args.auxiliary_time_cond if auxiliary_time_cond is None else auxiliary_time_cond,
+        use_qknorm=args.use_qknorm, use_swiglu=args.use_swiglu, use_rope=args.use_rope,
+        use_rmsnorm=args.use_rmsnorm, wo_shift=args.wo_shift,
+        num_fused_layers=len(args.layer_dinov2b_list), **extra)
+
+
+# args.json keys containing 'loop': those that change the model -> LightningDiT ctor argument,
+# and those that only affect training. Any other 'loop' key is an error (it may change the model).
+LOOP_CTOR_KEYS = {'loop': 'loop_fuse', 'loop_state_norm': 'loop_state_norm'}
+LOOP_TRAIN_ONLY_KEYS = {'loop_max_depth', 'loop_fuse_lr_mult', 'inloop_eval'}
+
+
+def loop_kwargs(args, has_loop_weights):
+    """Loop-related LightningDiT kwargs from args.json, checked against the weights.
+
+    loop_fuse: args.json `loop` if recorded (must agree with loop_fuse.* in the weights), else
+    whether the weights contain loop_fuse.* (released checkpoints). Other ctor keys are passed
+    through only when recorded. Unknown 'loop' keys raise."""
+    rec = vars(args)
+    unknown = sorted(k for k in rec if 'loop' in k and k not in LOOP_CTOR_KEYS and k not in LOOP_TRAIN_ONLY_KEYS)
+    if unknown:
+        raise ValueError(f'unrecognised loop-related args.json keys {unknown}: '
+                         f'add them to LOOP_CTOR_KEYS or LOOP_TRAIN_ONLY_KEYS in looped_eval/pipeline.py')
+    if 'loop' in rec and bool(rec['loop']) != has_loop_weights:
+        raise ValueError(f'args.json loop={rec["loop"]} but weights '
+                         f'{"contain" if has_loop_weights else "lack"} loop_fuse.*')
+    kw = {'loop_fuse': True} if has_loop_weights else {}
+    kw.update({LOOP_CTOR_KEYS[k]: rec[k] for k in LOOP_CTOR_KEYS if k in rec and k != 'loop'})
+    params = inspect.signature(LightningDiT.__init__).parameters
+    missing = [k for k in kw if k not in params]
+    if missing:
+        raise ValueError(f'checkpoint needs LightningDiT arguments {missing} that this code lacks')
+    return kw
+
+
+def build_model(args, state_dict, auxiliary_time_cond=None):
+    """LightningDiT as the released script builds it, plus the loop options (loop_kwargs).
+    Loads strictly: any missing or unexpected key is an error."""
+    has_loop = any(k.startswith('loop_fuse.') for k in state_dict)
+    kw = loop_kwargs(args, has_loop)
+    model = LightningDiT(**model_kwargs(args, auxiliary_time_cond, **kw))
+    model.load_state_dict(state_dict, strict=True)
+    model.has_loop_fuse = has_loop
+    model.loop_kwargs = kw
+    return model
+
+
+# ----------------------------------------------------------------------------- pipeline
+
+class Pipeline:
+    def __init__(self, weight_path, args_json, device='cuda', auxiliary_time_cond=None):
+        self.device = device
+        self.args = args = load_run_args(args_json)
+        assert args.ae_type == 'sd2', 'only the sd2 / light-decoder models are supported'
+        from diffusers import AutoencoderKL
+        self.vae = AutoencoderKL.from_pretrained(args.ae_path, subfolder='vae').to(device).eval()
+        ck = torch.load(os.path.join(CKPT_ROOT, 'sd21_lwdecoder.pth'), map_location='cpu')
+        cfg = ck['config']
+        self.light_decoder = LightDecoder(
+            in_channels=cfg['in_channels'], out_channels=cfg['out_channels'],
+            block_out_channels=tuple(cfg['block_out_channels']),
+            layers_per_block=cfg['layers_per_block'])
+        self.light_decoder.load_state_dict(ck['model_state_dict'])
+        self.light_decoder.to(device).eval()
+        self.venc = ref.load_dinov2(args, device)
+        self.model = build_model(args, load_file(weight_path), auxiliary_time_cond).to(device).eval()
+        self.model.forward = self.model.forward_flexible  # as the released script
+        stub = argparse.Namespace(device=torch.device(device))
+        self.vosr = VOSR(time_dist=args.time_dist, cfg_ratio=args.cfg_ratio,
+                         cfg_scale=getattr(args, 'cfg_scale', 0.0), interp_type=args.interp_type,
+                         accelerator=stub, t_start=getattr(args, 't_start', 0.0),
+                         t_end=getattr(args, 't_end', 1.0), args=args)
+        params = inspect.signature(self.vosr.sample_onestep).parameters
+        self.shared_sampler = 'noise' in params and 'n_loops' in params
+
+    # --- input side
+    @staticmethod
+    def load_inputs(lq_paths, scale):
+        """Released preprocessing: PIL RGB, bicubic resize by `scale`. Returns PIL images."""
+        out = []
+        for p in lq_paths:
+            raw = Image.open(p).convert('RGB')
+            w, h = raw.size
+            out.append(raw.resize((w * scale, h * scale), Image.BICUBIC))
+        return out
+
+    @torch.no_grad()
+    def encode(self, input_imgs):
+        lq = torch.stack([transforms.ToTensor()(im) for im in input_imgs]).to(self.device) * 2.0 - 1.0
+        lq_latent, _, _ = encode_dispatch(self.vae, lq, self.args, self.device)
+        z_fea = ref.get_venc_features(self.venc, lq, self.args)
+        return lq_latent, z_fea
+
+    # --- sampling
+    @torch.no_grad()
+    def sample(self, lq_latent, z_fea, noise, n_steps=1, n_loops=1, diagnostics=False):
+        """One-step-model flow sampling from the given noise. Returns (latent, diag or None).
+
+        diag (n_loops > 1 only): {'rel_dh': [n_steps][B][K-1], 'rel_du': ...}, the relative change
+        ||x_k - x_{k-1}|| / ||x_{k-1}|| of the hidden state / output between consecutive passes."""
+        assert n_loops == 1 or self.model.has_loop_fuse, \
+            f'n_loops={n_loops} needs a checkpoint with loop_fuse weights'
+        noise = noise.to(lq_latent.device, lq_latent.dtype)
+        assert noise.shape == lq_latent.shape
+        diagnostics = diagnostics and n_loops > 1
+        if self.shared_sampler and not diagnostics:
+            return self.vosr.sample_onestep(self.model, lq_latent, venc_fea=z_fea, n_steps=n_steps,
+                                            n_loops=n_loops, noise=noise), None
+        # Local mirror of VOSR.sample_onestep (linear schedule) with supplied noise.
+        B = lq_latent.size(0)
+        t_seq = torch.linspace(1., 0., n_steps + 1, device=lq_latent.device)
+        z = noise
+        diag = {'rel_dh': [], 'rel_du': []} if diagnostics else None
+        for i in range(n_steps):
+            t_cur, t_next = t_seq[i], t_seq[i + 1]
+            inp = torch.cat([lq_latent, z], dim=1)
+            if n_loops == 1:
+                u = self.model(inp, t_cur.repeat(B), t_next.repeat(B), z_fea)
+            elif not diagnostics:
+                u = self.model(inp, t_cur.repeat(B), t_next.repeat(B), z_fea, n_loops=n_loops)
+            else:
+                u, passes = self.model(inp, t_cur.repeat(B), t_next.repeat(B), z_fea,
+                                       n_loops=n_loops, return_passes=True)
+                diag['rel_dh'].append(rel_changes(passes['hidden']))
+                diag['rel_du'].append(rel_changes(passes['outputs']))
+            z = z - (t_cur - t_next) * u
+        return z, diag
+
+    @torch.no_grad()
+    def decode(self, latent):
+        return decode_dispatch(self.vae, latent, self.args, None, None, self.light_decoder)
+
+
+def rel_changes(xs):
+    """[B][K-1] list: ||x_k - x_{k-1}|| / ||x_{k-1}|| per sample, per consecutive pass pair."""
+    out = []
+    for a, b in zip(xs[:-1], xs[1:]):
+        a, b = a.float().flatten(1), b.float().flatten(1)
+        out.append(((b - a).norm(dim=1) / a.norm(dim=1).clamp_min(1e-12)).cpu())
+    return torch.stack(out, 1).tolist() if out else []
+
+
+def to_uint8(sr_tensor):
+    """Released quantisation: ToPILImage()(x[0].cpu()*0.5+0.5), i.e. mul(255).byte() (truncation).
+    sr_tensor is already clamped to [-1, 1] by decode_latent. Returns list of HxWx3 uint8 arrays."""
+    x = sr_tensor.cpu() * 0.5 + 0.5
+    return [np.asarray(transforms.ToPILImage()(x[i])) for i in range(x.shape[0])]
+
+
+def color_fix(sr_u8, input_img, mode):
+    """Released colour fix applied to the quantised output; returns HxWx3 uint8."""
+    if mode == 'nofix':
+        return sr_u8
+    sr = Image.fromarray(sr_u8)
+    fn = {'wavelet': ref.wavelet_color_fix, 'adain': ref.adain_color_fix}[mode]
+    return np.asarray(fn(sr, input_img))
diff --git a/looped_eval/summarize.py b/looped_eval/summarize.py
new file mode 100644
index 0000000..2c1d004
--- /dev/null
+++ b/looped_eval/summarize.py
@@ -0,0 +1,26 @@
+"""Print every finished unit under an eval dir as one table row (mean metrics).
+
+  python -m looped_eval.summarize /mnt/sdf/hyunbin/LoopedVOSR/eval [--metrics psnr_y ssim_y lpips ...]
+"""
+import argparse
+import glob
+import json
+import os
+
+
+def main():
+    p = argparse.ArgumentParser()
+    p.add_argument('root')
+    p.add_argument('--metrics', nargs='+',
+                   default=['psnr_y', 'psnr_rgb', 'ssim_y', 'ssim_rgb', 'lpips', 'dists', 'musiq', 'niqe', 'maniqa'])
+    a = p.parse_args()
+    print('tag dataset seed steps loops fix n ' + ' '.join(a.metrics) + ' sec/img')
+    for f in sorted(glob.glob(os.path.join(a.root, '*', '*', '*.summary.json'))):
+        s = json.load(open(f))
+        vals = [s['metrics'].get(m) for m in a.metrics]
+        print(s['tag'], s['dataset'], s['seed'], s['n_steps'], s['n_loops'], s['color_fix'], s['n_images'],
+              ' '.join('-' if v is None else f'{v:.4f}' for v in vals), f"{s['sec_per_image']:.3f}")
+
+
+if __name__ == '__main__':
+    main()
diff --git a/stage0/assert_equivalence.py b/stage0/assert_equivalence.py
new file mode 100644
index 0000000..6af5ea8
--- /dev/null
+++ b/stage0/assert_equivalence.py
@@ -0,0 +1,79 @@
+"""A looped model loaded from the released student (only loop_fuse.* missing, zero-initialised)
+must give the same output as the un-looped model for every n_loops, on real inputs.
+
+Loads the student twice: plain (strict), and with loop_fuse=True (strict except exactly the two
+loop_fuse keys, which keep their zero init). Compares the one-step latent for n_loops in
+{1,2,4,8} with the plain model's, and also each pass's hidden state with the plain pass.
+Exits non-zero on any mismatch above --tol (default 0: bit-exact).
+
+  CUDA_VISIBLE_DEVICES=6 python stage0/assert_equivalence.py --data realsr:16
+"""
+import math
+import sys
+
+import torch
+from safetensors.torch import load_file
+
+from common import base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs, write_json
+from looped_eval.pipeline import LightningDiT, model_kwargs
+
+
+def max_abs_diff(a, b):
+    """max |a - b|, or inf if either tensor has a non-finite value (so NaN can never pass)."""
+    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
+        return float('inf')
+    return float((a - b).abs().max())
+
+
+def passes(diffs, tol):
+    """Every difference finite and within tol (a non-finite difference fails for any tol)."""
+    return all(math.isfinite(d) and d <= tol for d in diffs)
+
+
+def main():
+    p = base_parser('/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/assert_equivalence.json')
+    p.add_argument('--loops', type=int, nargs='+', default=[1, 2, 4, 8])
+    p.add_argument('--tol', type=float, default=0.0)
+    p.set_defaults(data=['realsr:16'])
+    a = p.parse_args()
+    if not (math.isfinite(a.tol) and a.tol >= 0):
+        p.error(f'--tol must be finite and >= 0, got {a.tol}')
+    w, j, tag = resolve_checkpoint(a.ckpt)
+    pipe = Pipeline(w, j, a.device)  # plain student (strict load)
+    assert not pipe.model.has_loop_fuse
+    sd = load_file(w)
+    # Looped model from released weights: only loop_fuse.* may be missing (kept at zero init).
+    looped = LightningDiT(**model_kwargs(pipe.args, loop_fuse=True))
+    res = looped.load_state_dict(sd, strict=False)
+    assert sorted(res.missing_keys) == ['loop_fuse.bias', 'loop_fuse.weight'], res.missing_keys
+    assert not res.unexpected_keys, res.unexpected_keys
+    assert float(looped.loop_fuse.weight.abs().max()) == 0 and float(looped.loop_fuse.bias.abs().max()) == 0
+    looped = looped.to(a.device).eval()
+    looped.forward = looped.forward_flexible
+    worst = {L: 0.0 for L in a.loops}
+    worst_hidden = {L: 0.0 for L in a.loops}
+    n = 0
+    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
+        _, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
+        B = lq_latent.shape[0]
+        inp = torch.cat([lq_latent, noise], 1)
+        t, r = torch.ones(B, device=a.device), torch.zeros(B, device=a.device)
+        with torch.no_grad():
+            ref = pipe.model(inp, t, r, z_fea)
+            ref_h = pipe.model(inp, t, r, z_fea, return_passes=True)[1]['hidden'][0]
+            for L in a.loops:
+                out, per_pass = looped(inp, t, r, z_fea, n_loops=L, return_passes=True)
+                worst[L] = max(worst[L], max_abs_diff(out, ref))
+                worst_hidden[L] = max(worst_hidden[L], max(max_abs_diff(h, ref_h) for h in per_pass['hidden']))
+        n += B
+        print(ds, idx[-1] + 1, worst, flush=True)
+    ok = passes(list(worst.values()) + list(worst_hidden.values()), a.tol) and n > 0
+    fin = lambda d: {L: (v if v != float('inf') else 'non-finite') for L, v in d.items()}  # noqa: E731
+    write_json(a.out, {'tag': tag, 'n_images': n, 'data': a.data, 'tol': a.tol, 'pass': ok,
+                       'max_abs_out_diff': fin(worst), 'max_abs_hidden_diff_any_pass': fin(worst_hidden)})
+    print('EQUIVALENCE', 'PASS' if ok else 'FAIL')
+    sys.exit(0 if ok else 1)
+
+
+if __name__ == '__main__':
+    main()
diff --git a/stage0/block_probe.py b/stage0/block_probe.py
new file mode 100644
index 0000000..b9b183c
--- /dev/null
+++ b/stage0/block_probe.py
@@ -0,0 +1,75 @@
+"""Stage 0 item 3: block probe of the released one-step student (no training).
+
+For each of the `depth` blocks, apply final_layer + unpatchify to the hidden state after that block,
+form the HQ latent estimate z_hat_i = noise - u_i (one step, t=1 -> r=0), and report per block:
+  rel_to_final_i = ||z_hat_i - z_hat_final|| / ||z_hat_final||
+  rel_to_gt_i    = ||z_hat_i - z_gt|| / ||z_gt||     (z_gt = VAE posterior-mode latent of HQ)
+and, for the first --decode_n images of each dataset, decoded PSNR(Y, ycbcr)/LPIPS vs HQ after
+the colour fix. The last block's estimate is checked against the shared sampler's output.
+
+  CUDA_VISIBLE_DEVICES=6 python stage0/block_probe.py --out /mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/block_probe.json
+"""
+import numpy as np
+import torch
+
+from common import (base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs, prelude,
+                    head, rel, hq_latent, load_hq_u8, to_uint8, color_fix, write_json)
+
+
+def main():
+    p = base_parser('/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/block_probe.json')
+    p.add_argument('--decode_n', type=int, default=16)
+    a = p.parse_args()
+    w, j, tag = resolve_checkpoint(a.ckpt)
+    pipe = Pipeline(w, j, a.device)
+    from looped_eval.metrics import Metrics
+    metrics = Metrics(['psnr_y', 'lpips'], a.device)
+    m = pipe.model
+    acc = {}
+    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
+        r = acc.setdefault(ds, {'to_final': [], 'to_gt': [], 'dec_psnr_y': [], 'dec_lpips': [],
+                                'final_vs_sampler_max_abs': 0.0})
+        inputs, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
+        B = lq_latent.shape[0]
+        t, rr = torch.ones(B, device=a.device), torch.zeros(B, device=a.device)
+        with torch.no_grad():
+            x0, c0, c, z = prelude(m, torch.cat([lq_latent, noise], 1), t, rr, z_fea)
+            x, est = x0, []
+            for blk in m.blocks:
+                x = blk(x, c0, z, m.feat_rope)
+                est.append(noise - head(m, x, c))
+            ref, _ = pipe.sample(lq_latent, z_fea, noise, 1, 1)
+            zgt = hq_latent(pipe, [q[2] for q in batch])
+        r['final_vs_sampler_max_abs'] = max(r['final_vs_sampler_max_abs'],
+                                            float((est[-1] - ref).abs().max()))
+        r['to_final'].append(np.stack([rel(e, est[-1]) for e in est], 1))  # (B, depth)
+        r['to_gt'].append(np.stack([rel(e, zgt) for e in est], 1))
+        dec = [k for k, i in enumerate(idx) if i < a.decode_n]
+        if dec:
+            hq = load_hq_u8([batch[k][2] for k in dec])
+            ps, lp = [], []
+            for e in est:
+                outs = to_uint8(pipe.decode(e[dec]))
+                fixed = [color_fix(o, inputs[k], a.color_fix) for o, k in zip(outs, dec)]
+                s = metrics(fixed, hq)
+                ps.append(s['psnr_y'])
+                lp.append(s['lpips'])
+            r['dec_psnr_y'].append(np.array(ps).T)  # (n_dec, depth)
+            r['dec_lpips'].append(np.array(lp).T)
+        print(ds, idx[-1] + 1, flush=True)
+    out = {'tag': tag, 'seed': a.seed, 'color_fix': a.color_fix, 'data': a.data, 'per_dataset': {}}
+    for ds, r in acc.items():
+        out['per_dataset'][ds] = {
+            'n_images': int(sum(x.shape[0] for x in r['to_final'])),
+            'final_vs_sampler_max_abs': r['final_vs_sampler_max_abs'],
+            'rel_to_final_per_block': np.concatenate(r['to_final']).mean(0).tolist(),
+            'rel_to_gt_per_block': np.concatenate(r['to_gt']).mean(0).tolist(),
+            'decoded_n': int(sum(x.shape[0] for x in r['dec_psnr_y'])),
+            'decoded_psnr_y_per_block': np.concatenate(r['dec_psnr_y']).mean(0).tolist(),
+            'decoded_lpips_per_block': np.concatenate(r['dec_lpips']).mean(0).tolist(),
+        }
+    write_json(a.out, out)
+
+
+if __name__ == '__main__':
+    main()
diff --git a/stage0/common.py b/stage0/common.py
new file mode 100644
index 0000000..8dff784
--- /dev/null
+++ b/stage0/common.py
@@ -0,0 +1,99 @@
+"""Shared helpers for the stage 0 diagnostics (no training).
+
+Data: by default the first 200 pairs of satext_lv2 plus all of realsr, seed 0, with the same
+per-image noise as eval_looped.py. Every script writes one JSON to --out.
+"""
+import argparse
+import json
+import os
+import sys
+
+import numpy as np
+import torch
+from PIL import Image
+
+sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
+from looped_eval.pipeline import Pipeline, resolve_checkpoint, to_uint8, color_fix  # noqa: E402,F401
+from looped_eval.data import dataset_pairs  # noqa: E402
+from looped_eval.noise import batch_noise  # noqa: E402
+
+DEFAULT_DATA = ['satext_lv2:200', 'realsr']
+
+
+def base_parser(out_default):
+    p = argparse.ArgumentParser()
+    p.add_argument('--ckpt', default='preset/ckpts/VOSR_0.5B_os')
+    p.add_argument('--data', nargs='+', default=DEFAULT_DATA, help='name or name:first_n')
+    p.add_argument('--seed', type=int, default=0)
+    p.add_argument('--batch_size', type=int, default=8)
+    p.add_argument('--color_fix', default='adain')  # locked protocol
+    p.add_argument('--device', default='cuda')
+    p.add_argument('--out', default=out_default)
+    return p
+
+
+def iter_data(specs, batch_size):
+    """Yields (dataset, indices, pairs_batch, scale)."""
+    for spec in specs:
+        name, _, n = spec.partition(':')
+        pairs, scale = dataset_pairs(name)
+        if n:
+            pairs = pairs[:int(n)]
+        for b0 in range(0, len(pairs), batch_size):
+            batch = pairs[b0:b0 + batch_size]
+            yield name, list(range(b0, b0 + len(batch))), batch, scale
+
+
+@torch.no_grad()
+def hq_latent(pipe, hq_paths):
+    """Ground-truth latent: HQ image through the same VAE encode (posterior mode, scaled)."""
+    from looped_eval.pipeline import encode_dispatch
+    from torchvision import transforms
+    hq = torch.stack([transforms.ToTensor()(Image.open(p).convert('RGB')) for p in hq_paths])
+    hq = hq.to(pipe.device) * 2.0 - 1.0
+    return encode_dispatch(pipe.vae, hq, pipe.args, pipe.device)[0]
+
+
+def load_hq_u8(paths):
+    return [np.asarray(Image.open(p).convert('RGB')) for p in paths]
+
+
+@torch.no_grad()
+def prelude(model, x, t, r, z):
+    """Everything forward_flexible does before the block stack (512x512 input -> stored RoPE)."""
+    assert x.shape[-1] // model.patch_size == model.x_embedder.img_size[0] // model.patch_size
+    x0 = model.x_embedder(x)
+    te = model.t_embedder(t)
+    re = model.r_embedder(r) * (t - r).unsqueeze(-1) if model.r_embedder is not None else 0
+    c = te + re
+    c0 = model.t_block(c)
+    if model.z_dims is not None and z is not None:
+        z = model.mlp_ca(model.layer_norm(z[0]))
+    return x0, c0, c, z
+
+
+@torch.no_grad()
+def head(model, h, c):
+    return model.unpatchify(model.final_layer(h, c))
+
+
+def rel(a, b):
+    """Per-sample ||a - b|| / ||b||."""
+    a, b = a.float().flatten(1), b.float().flatten(1)
+    return ((a - b).norm(dim=1) / b.norm(dim=1).clamp_min(1e-12)).cpu().numpy()
+
+
+def onestep_inputs(pipe, batch, idx, scale, seed):
+    inputs = pipe.load_inputs([p[1] for p in batch], scale)
+    lq_latent, z_fea = pipe.encode(inputs)
+    noise = batch_noise(seed, idx, lq_latent.shape[1:], pipe.device)
+    return inputs, lq_latent, z_fea, noise
+
+
+def write_json(path, obj):
+    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
+    tmp = path + '.tmp'
+    with open(tmp, 'w') as f:
+        json.dump(obj, f, indent=1, allow_nan=False)
+    os.replace(tmp, path)
+    print('wrote', path)
diff --git a/stage0/crosscheck_upstream.py b/stage0/crosscheck_upstream.py
new file mode 100644
index 0000000..90d78b4
--- /dev/null
+++ b/stage0/crosscheck_upstream.py
@@ -0,0 +1,76 @@
+"""Cross-check looped_eval's pipeline against PNGs written by the unmodified released script.
+
+The released script seeds torch (manual_seed(seed)) once and draws torch.randn_like(lq_latent)
+on CUDA for each image in sorted order; no other CUDA random draw happens in between (VAE uses
+posterior mode, the model has no dropout). This script replays those draws, feeds them to
+looped_eval as the noise, and compares the resulting uint8 images with the released PNGs.
+
+  python stage0/crosscheck_upstream.py --lq_dir DIR --upstream_dir DIR --scale 4 --seed 42 \
+      --color_fix wavelet
+Exits 0 only if at least one image was compared and every image is bit-identical (max|diff| == 0).
+"""
+import argparse
+import os
+import sys
+
+import numpy as np
+import torch
+from PIL import Image
+
+sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
+from looped_eval.pipeline import Pipeline, resolve_checkpoint, to_uint8, color_fix  # noqa: E402
+from looped_eval.data import IMG_EXTENSIONS  # noqa: E402
+
+
+def image_diff(mine, up):
+    """(max, mean, fraction of differing values) of |mine - up| for two uint8 HxWx3 arrays."""
+    assert mine.shape == up.shape, (mine.shape, up.shape)
+    d = np.abs(mine.astype(np.int16) - up.astype(np.int16))
+    return int(d.max()), float(d.mean()), float((d > 0).mean())
+
+
+def verdict(max_diffs):
+    """Pass only if something was compared and every image matched exactly."""
+    return len(max_diffs) > 0 and all(m == 0 for m in max_diffs)
+
+
+def main():
+    p = argparse.ArgumentParser()
+    p.add_argument('--ckpt', default='preset/ckpts/VOSR_0.5B_os')
+    p.add_argument('--lq_dir', required=True)
+    p.add_argument('--upstream_dir', required=True)
+    p.add_argument('--scale', type=int, default=4)
+    p.add_argument('--seed', type=int, default=42)
+    p.add_argument('--color_fix', required=True, choices=['wavelet', 'adain', 'nofix'],
+                   help='must equal the --align_method the upstream PNGs were made with')
+    p.add_argument('--batch_size', type=int, default=1)
+    a = p.parse_args()
+    w, j, _ = resolve_checkpoint(a.ckpt)
+    pipe = Pipeline(w, j, 'cuda')
+    files = [f for f in sorted(os.listdir(a.lq_dir)) if os.path.splitext(f)[1].lower() in IMG_EXTENSIONS]
+    if not files:
+        sys.exit(f'no images in {a.lq_dir}')
+    inputs = pipe.load_inputs([os.path.join(a.lq_dir, f) for f in files], a.scale)
+    lat = [pipe.encode([im])[0] for im in inputs]
+    torch.manual_seed(a.seed)
+    torch.cuda.manual_seed_all(a.seed)
+    noises = [torch.randn_like(x) for x in lat]  # same order and device as the released loop
+    max_diffs = []
+    for b0 in range(0, len(files), a.batch_size):
+        sl = slice(b0, b0 + a.batch_size)
+        lq_latent, z_fea = pipe.encode(inputs[sl])
+        z, _ = pipe.sample(lq_latent, z_fea, torch.cat(noises[sl]), 1, 1)
+        outs = to_uint8(pipe.decode(z))
+        for f, inp, o in zip(files[sl], inputs[sl], outs):
+            mine = color_fix(o, inp, a.color_fix)
+            up = np.asarray(Image.open(os.path.join(a.upstream_dir, os.path.splitext(f)[0] + '.png')).convert('RGB'))
+            mx, mn, frac = image_diff(mine, up)
+            max_diffs.append(mx)
+            print(f'{f}: max|diff|={mx} mean|diff|={mn:.5f} frac_px_diff={frac:.5f}', flush=True)
+    ok = verdict(max_diffs)
+    print(f'CROSSCHECK {"PASS" if ok else "FAIL"}: {len(max_diffs)} images, worst max|diff|={max(max_diffs)}')
+    sys.exit(0 if ok else 1)
+
+
+if __name__ == '__main__':
+    main()
diff --git a/stage0/repeat_skip.py b/stage0/repeat_skip.py
new file mode 100644
index 0000000..acc9994
--- /dev/null
+++ b/stage0/repeat_skip.py
@@ -0,0 +1,74 @@
+"""Stage 0 item 4: repeat or skip a block span of the released student with no training.
+
+Variants of the block order (default span 8..19 inclusive):
+  normal: 0..27      repeat: 0..19, 8..19, 20..27      skip: 0..7, 20..27
+For each variant: latent change vs normal (||z - z_normal|| / ||z_normal||), latent distance to the
+ground-truth HQ latent, and decoded metrics vs HQ after the colour fix (PSNR/SSIM Y and RGB,
+LPIPS, DISTS, MUSIQ).
+
+  CUDA_VISIBLE_DEVICES=6 python stage0/repeat_skip.py --out /mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/repeat_skip.json
+"""
+import numpy as np
+import torch
+
+from common import (base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs, prelude,
+                    head, rel, hq_latent, load_hq_u8, to_uint8, color_fix, write_json)
+
+METRICS = ['psnr_y', 'psnr_rgb', 'ssim_y', 'ssim_rgb', 'lpips', 'dists', 'musiq']
+
+
+def orders(depth, lo, hi):
+    span = list(range(lo, hi + 1))
+    return {
+        'normal': list(range(depth)),
+        'repeat': list(range(hi + 1)) + span + list(range(hi + 1, depth)),
+        'skip': list(range(lo)) + list(range(hi + 1, depth)),
+    }
+
+
+def main():
+    p = base_parser('/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/repeat_skip.json')
+    p.add_argument('--span', type=int, nargs=2, default=[8, 19])
+    a = p.parse_args()
+    w, j, tag = resolve_checkpoint(a.ckpt)
+    pipe = Pipeline(w, j, a.device)
+    from looped_eval.metrics import Metrics
+    metrics = Metrics(METRICS, a.device)
+    m = pipe.model
+    ords = orders(len(m.blocks), *a.span)
+    acc = {}
+    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
+        inputs, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
+        B = lq_latent.shape[0]
+        t, rr = torch.ones(B, device=a.device), torch.zeros(B, device=a.device)
+        hq = load_hq_u8([q[2] for q in batch])
+        with torch.no_grad():
+            x0, c0, c, z = prelude(m, torch.cat([lq_latent, noise], 1), t, rr, z_fea)
+            zgt = hq_latent(pipe, [q[2] for q in batch])
+            est = {}
+            for name, order in ords.items():
+                x = x0
+                for i in order:
+                    x = m.blocks[i](x, c0, z, m.feat_rope)
+                est[name] = noise - head(m, x, c)
+        for name, e in est.items():
+            r = acc.setdefault(ds, {}).setdefault(name, {'rel_to_normal': [], 'rel_to_gt': [],
+                                                          **{k: [] for k in METRICS}})
+            r['rel_to_normal'].append(rel(e, est['normal']))
+            r['rel_to_gt'].append(rel(e, zgt))
+            outs = to_uint8(pipe.decode(e))
+            fixed = [color_fix(o, inp, a.color_fix) for o, inp in zip(outs, inputs)]
+            s = metrics(fixed, hq)
+            for k in METRICS:
+                r[k].extend(s[k])
+        print(ds, idx[-1] + 1, flush=True)
+    out = {'tag': tag, 'seed': a.seed, 'color_fix': a.color_fix, 'data': a.data, 'span': a.span,
+           'orders': ords, 'per_dataset': {
+               ds: {name: {k: float(np.mean(np.concatenate(v) if k.startswith('rel') else v))
+                           for k, v in r.items()} for name, r in d.items()}
+               for ds, d in acc.items()}}
+    write_json(a.out, out)
+
+
+if __name__ == '__main__':
+    main()
diff --git a/stage0/repro_variants.py b/stage0/repro_variants.py
new file mode 100644
index 0000000..28fbd7b
--- /dev/null
+++ b/stage0/repro_variants.py
@@ -0,0 +1,65 @@
+"""Stage 0 item 1 follow-up: which released-pipeline choice could explain a reproduction gap?
+
+Runs the released student (seed 0, one step) under pipeline variants and reports PSNR/SSIM
+(Y ycbcr and RGB), LPIPS, DISTS, MUSIQ per variant and colour fix:
+  base          released path (posterior mode, light decoder)
+  stock_decoder SD2 VAE decoder instead of the light decoder
+  post_sample   VAE posterior .sample() instead of .mode() (CPU generator, seed 0 + image index)
+
+  CUDA_VISIBLE_DEVICES=6 python stage0/repro_variants.py --data realsr screensr
+"""
+import numpy as np
+import torch
+
+from common import (base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs,
+                    load_hq_u8, to_uint8, color_fix, write_json)
+from looped_eval.noise import image_noise
+
+METRICS = ['psnr_y', 'psnr_rgb', 'ssim_y', 'ssim_rgb', 'lpips', 'dists', 'musiq']
+FIXES = ['wavelet', 'adain', 'nofix']
+
+
+@torch.no_grad()
+def encode_sample(pipe, inputs, idx):
+    from torchvision import transforms
+    lq = torch.stack([transforms.ToTensor()(im) for im in inputs]).to(pipe.device) * 2.0 - 1.0
+    post = pipe.vae.encode(lq).latent_dist
+    eps = torch.stack([image_noise(10_000 + 0, i, post.mean.shape[1:]) for i in idx]).to(pipe.device)
+    return (post.mean + post.std * eps) * pipe.vae.config.scaling_factor
+
+
+def main():
+    p = base_parser('/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/repro_variants.json')
+    p.set_defaults(data=['realsr', 'screensr'])
+    a = p.parse_args()
+    w, j, tag = resolve_checkpoint(a.ckpt)
+    pipe = Pipeline(w, j, a.device)
+    from looped_eval.metrics import Metrics
+    metrics = Metrics(METRICS, a.device)
+    sf = pipe.vae.config.scaling_factor
+    acc = {}
+    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
+        inputs, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
+        hq = load_hq_u8([q[2] for q in batch])
+        with torch.no_grad():
+            z, _ = pipe.sample(lq_latent, z_fea, noise, 1, 1)
+            zs, _ = pipe.sample(encode_sample(pipe, inputs, idx), z_fea, noise, 1, 1)
+            px = {'base': pipe.decode(z),
+                  'stock_decoder': pipe.vae.decode(z / sf).sample.clamp(-1, 1),
+                  'post_sample': pipe.decode(zs)}
+        for var, x in px.items():
+            outs = to_uint8(x)
+            for cf in FIXES:
+                fixed = [color_fix(o, inp, cf) for o, inp in zip(outs, inputs)]
+                s = metrics(fixed, hq)
+                r = acc.setdefault(ds, {}).setdefault(f'{var}/{cf}', {k: [] for k in METRICS})
+                for k in METRICS:
+                    r[k].extend(s[k])
+        print(ds, idx[-1] + 1, flush=True)
+    out = {'tag': tag, 'seed': a.seed, 'per_dataset': {
+        ds: {v: {k: float(np.mean(x)) for k, x in r.items()} for v, r in d.items()} for ds, d in acc.items()}}
+    write_json(a.out, out)
+
+
+if __name__ == '__main__':
+    main()
diff --git a/stage0/teacher_gap.py b/stage0/teacher_gap.py
new file mode 100644
index 0000000..12cdde8
--- /dev/null
+++ b/stage0/teacher_gap.py
@@ -0,0 +1,103 @@
+"""Stage 0 item 5: teacher (VOSR_0.5B_ms, multi-step CFG) vs one-step student from the same noise/LQ.
+
+Teacher sampling is the shared VOSR.sample_multistep_fm, as inference_vosr.py calls it, with the
+teacher built with auxiliary_time_cond=False (as inference_vosr.py does).
+
+Which teacher: the one the student was distilled toward, because the gap is meant to measure loss
+set B's headroom. The released distillation target (vosr.py _teacher_target with
+_prepare_cfg_conditions_distill) uses the STUDENT's config: guidance omega = student cfg_scale (0.5)
+and weak-condition strength = student weak_cond_strength_aelq (0.1). Defaults here follow that:
+--cfg_scale 0.5 and --weak_strength = the student's weak_cond_strength_aelq.
+Differences from the released code, for the record:
+  * inference_vosr.py's own effective cfg_scale is 2.0 (CLI default; teacher args.json also 2.0);
+    the README's benchmark presets are -0.5 (RealSR) and 0.5 (ScreenSR). Sensitivity pass:
+    --cfg_scale 2.0 and --cfg_scale -0.5 (output file names carry cfg and weak strength).
+  * sample_multistep_fm ignores --weak_cond_strength_aelq and uses the mean of
+    weak_cond_strength_aelq_list = 0.15; --weak_strength W sets that list to [W, W], i.e. a fixed W.
+  * The distillation target's conditional branch sees a lightly noised LQ latent (lq_noised);
+    sample_multistep_fm's sees the clean LQ latent. Not changed here (shared sampler).
+The guidance scale and weak strength used are recorded in the output JSON.
+Reports, per dataset: metrics vs HQ for teacher and student, and teacher-student distance
+(latent relative L2, PSNR-Y and LPIPS between the two decoded+colour-fixed outputs).
+
+  CUDA_VISIBLE_DEVICES=6 python stage0/teacher_gap.py            # cfg 0.5, weak = student's (0.1)
+  CUDA_VISIBLE_DEVICES=6 python stage0/teacher_gap.py --cfg_scale 2.0
+"""
+import argparse
+
+import numpy as np
+import torch
+from safetensors.torch import load_file
+
+from common import (base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs, rel,
+                    load_hq_u8, to_uint8, color_fix, write_json)
+from looped_eval.pipeline import build_model, load_run_args, VOSR
+
+METRICS = ['psnr_y', 'psnr_rgb', 'ssim_y', 'ssim_rgb', 'lpips', 'dists', 'musiq']
+
+
+def main():
+    p = base_parser(None)
+    p.add_argument('--teacher', default='preset/ckpts/VOSR_0.5B_ms')
+    p.add_argument('--teacher_steps', type=int, default=25)
+    p.add_argument('--cfg_scale', type=float, default=0.5)
+    p.add_argument('--weak_strength', type=float, default=None,
+                   help="default: the student's weak_cond_strength_aelq (distillation target)")
+    a = p.parse_args()
+    w, j, tag = resolve_checkpoint(a.ckpt)
+    pipe = Pipeline(w, j, a.device)
+    if a.weak_strength is None:
+        a.weak_strength = float(pipe.args.weak_cond_strength_aelq)
+    if a.out is None:
+        a.out = (f'/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/'
+                 f'teacher_gap_cfg{a.cfg_scale:g}_weak{a.weak_strength:g}.json')
+    tw, tj, ttag = resolve_checkpoint(a.teacher)
+    targs = load_run_args(tj)
+    targs.weak_cond_strength_aelq_list = [a.weak_strength, a.weak_strength]  # sampler uses their mean
+    teacher = build_model(targs, load_file(tw), auxiliary_time_cond=False).to(a.device).eval()
+    teacher.forward = teacher.forward_flexible
+    tvosr = VOSR(time_dist=targs.time_dist, cfg_ratio=targs.cfg_ratio, cfg_scale=a.cfg_scale,
+                 interp_type=targs.interp_type, accelerator=argparse.Namespace(device=torch.device(a.device)),
+                 t_start=getattr(targs, 't_start', 0.0), t_end=getattr(targs, 't_end', 1.0), args=targs)
+    from looped_eval.metrics import Metrics
+    metrics = Metrics(METRICS, a.device)
+    acc = {}
+    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
+        inputs, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
+        hq = load_hq_u8([q[2] for q in batch])
+        with torch.no_grad():
+            zs, _ = pipe.sample(lq_latent, z_fea, noise, 1, 1)
+            zt = tvosr.sample_multistep_fm(teacher, lq_latent, venc_fea=z_fea,
+                                           n_steps=a.teacher_steps, noise=noise)
+        imgs = {}
+        for name, zz in (('student', zs), ('teacher', zt)):
+            outs = to_uint8(pipe.decode(zz))
+            imgs[name] = [color_fix(o, inp, a.color_fix) for o, inp in zip(outs, inputs)]
+        r = acc.setdefault(ds, {'student': {k: [] for k in METRICS}, 'teacher': {k: [] for k in METRICS},
+                                'latent_rel_student_to_teacher': [], 'psnr_y_student_vs_teacher': [],
+                                'lpips_student_vs_teacher': []})
+        for name in ('student', 'teacher'):
+            s = metrics(imgs[name], hq)
+            for k in METRICS:
+                r[name][k].extend(s[k])
+        st = metrics(imgs['student'], imgs['teacher'], ['psnr_y', 'lpips'])
+        r['psnr_y_student_vs_teacher'].extend(st['psnr_y'])
+        r['lpips_student_vs_teacher'].extend(st['lpips'])
+        r['latent_rel_student_to_teacher'].extend(rel(zs, zt).tolist())
+        print(ds, idx[-1] + 1, flush=True)
+    out = {'student': tag, 'teacher': ttag, 'teacher_steps': a.teacher_steps, 'cfg_scale': a.cfg_scale,
+           'weak_cond_strength_effective': float(np.mean(targs.weak_cond_strength_aelq_list)),
+           'seed': a.seed, 'color_fix': a.color_fix, 'data': a.data, 'per_dataset': {}}
+    for ds, r in acc.items():
+        out['per_dataset'][ds] = {
+            'n_images': len(r['latent_rel_student_to_teacher']),
+            'student': {k: float(np.mean(v)) for k, v in r['student'].items()},
+            'teacher': {k: float(np.mean(v)) for k, v in r['teacher'].items()},
+            **{k: float(np.mean(r[k])) for k in ('latent_rel_student_to_teacher',
+                                                 'psnr_y_student_vs_teacher', 'lpips_student_vs_teacher')},
+        }
+    write_json(a.out, out)
+
+
+if __name__ == '__main__':
+    main()
diff --git a/tests/test_eval_core.py b/tests/test_eval_core.py
new file mode 100644
index 0000000..0952492
--- /dev/null
+++ b/tests/test_eval_core.py
@@ -0,0 +1,444 @@
+"""CPU unit tests for looped_eval (noise, pairing, resume, metrics, strict loading).
+
+Run: CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_eval_core.py
+"""
+import argparse
+import inspect
+import json
+import os
+import sys
+
+import numpy as np
+import pytest
+import torch
+from PIL import Image
+
+ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
+sys.path.insert(0, ROOT)
+
+from looped_eval import noise as N  # noqa: E402
+from looped_eval import data as D  # noqa: E402
+from looped_eval import pipeline as P  # noqa: E402
+
+
+# --------------------------------------------------------------------------- noise
+
+def test_noise_independent_of_batch_and_order():
+    shape = (4, 8, 8)
+    full = N.batch_noise(0, list(range(10)), shape)
+    for bs in (1, 3, 7):
+        parts = torch.cat([N.batch_noise(0, list(range(i, min(i + bs, 10))), shape)
+                           for i in range(0, 10, bs)])
+        assert torch.equal(parts, full)
+    rev = N.batch_noise(0, list(range(9, -1, -1)), shape)
+    assert torch.equal(rev.flip(0), full)
+    # global RNG state must not matter
+    torch.manual_seed(123)
+    assert torch.equal(N.image_noise(0, 4, shape), full[4])
+
+
+def test_noise_differs_across_seeds_and_indices():
+    shape = (4, 8, 8)
+    a = N.image_noise(0, 0, shape)
+    assert not torch.equal(a, N.image_noise(0, 1, shape))
+    assert not torch.equal(a, N.image_noise(1, 0, shape))
+    assert not torch.equal(N.image_noise(1, 0, shape), N.image_noise(0, N.SEED_STRIDE - 1, shape))
+
+
+# --------------------------------------------------------------------------- pairing
+
+def _img(path, size=8):
+    Image.fromarray(np.zeros((size, size, 3), np.uint8)).save(path)
+
+
+def test_pairing_ok_and_sorted(tmp_path):
+    lq, hq = tmp_path / 'lq', tmp_path / 'hq'
+    lq.mkdir(), hq.mkdir()
+    for s in ('b', 'a', 'c'):
+        _img(lq / f'{s}.png')
+        _img(hq / f'{s}.jpg')
+    pairs = D.list_pairs(str(lq), str(hq), expected=3)
+    assert [p[0] for p in pairs] == ['a', 'b', 'c']
+
+
+def test_pairing_asserts_fire(tmp_path):
+    lq, hq = tmp_path / 'lq', tmp_path / 'hq'
+    lq.mkdir(), hq.mkdir()
+    for s in ('a', 'b'):
+        _img(lq / f'{s}.png')
+    _img(hq / 'a.png')
+    _img(hq / 'z.png')
+    with pytest.raises(AssertionError, match='unpaired'):
+        D.list_pairs(str(lq), str(hq))
+    os.remove(hq / 'z.png')
+    _img(hq / 'b.png')
+    with pytest.raises(AssertionError, match='expected 5'):
+        D.list_pairs(str(lq), str(hq), expected=5)
+
+
+# --------------------------------------------------------------------------- metrics
+
+def test_psnr_matches_hand_computation():
+    from looped_eval.metrics import Metrics
+    rng = np.random.default_rng(0)
+    a = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
+    b = np.clip(a.astype(int) + rng.integers(-20, 21, a.shape), 0, 255).astype(np.uint8)
+    m = Metrics(['psnr_rgb', 'psnr_y'], 'cpu')
+    s = m([a], [b])
+    af, bf = a / 255.0, b / 255.0
+    rgb = 10 * np.log10(1.0 / np.mean((af - bf) ** 2))
+    w = np.array([65.481, 128.553, 24.966]) / 255.0  # BT.601 Y, [0,1] scale (+16/255 cancels)
+    y = 10 * np.log10(1.0 / np.mean(((af - bf) @ w) ** 2))
+    assert s['psnr_rgb'][0] == pytest.approx(rgb, abs=1e-3)
+    assert s['psnr_y'][0] == pytest.approx(y, abs=1e-3)
+
+
+# --------------------------------------------------------------------------- strict loading
+
+def _tiny_args():
+    return argparse.Namespace(
+        resolution=32, patch_size=2, dim=64, depth=2, num_heads=4, mlp_ratio=4, enc_dim=16,
+        encdim_ratio=3, auxiliary_time_cond=True, use_qknorm=True, use_swiglu=True, use_rope=True,
+        use_rmsnorm=True, wo_shift=False, layer_dinov2b_list=[0], ae_type='sd2')
+
+
+def test_strict_loading_rejects_unexpected_and_missing():
+    sd = P.LightningDiT(**_tiny_kwargs()).state_dict()
+    P.build_model(_tiny_args(), sd)  # exact key set loads
+    bad = dict(sd, extra_key=torch.zeros(1))
+    with pytest.raises(RuntimeError, match='Unexpected'):
+        P.build_model(_tiny_args(), bad)
+    missing = dict(sd)
+    missing.pop(next(iter(missing)))
+    with pytest.raises(RuntimeError, match='Missing'):
+        P.build_model(_tiny_args(), missing)
+
+
+def _tiny_kwargs(**extra):
+    return P.model_kwargs(_tiny_args(), **extra)
+
+
+def test_loop_fuse_built_only_when_present():
+    LightningDiT = P.LightningDiT
+    plain = LightningDiT(**_tiny_kwargs()).state_dict()
+    m = P.build_model(_tiny_args(), plain)
+    assert not m.has_loop_fuse and not any(k.startswith('loop_fuse') for k in m.state_dict())
+    if 'loop_fuse' not in inspect.signature(LightningDiT.__init__).parameters:
+        sd = dict(plain, **{'loop_fuse.weight': torch.zeros(64, 64), 'loop_fuse.bias': torch.zeros(64)})
+        with pytest.raises(AssertionError, match='no loop_fuse argument'):
+            P.build_model(_tiny_args(), sd)
+        pytest.skip('LightningDiT has no loop_fuse yet; only the refusal path is tested')
+    looped = LightningDiT(**_tiny_kwargs(loop_fuse=True)).state_dict()
+    m = P.build_model(_tiny_args(), looped)
+    assert m.has_loop_fuse and 'loop_fuse.weight' in m.state_dict()
+
+
+def test_loop_args_from_args_json():
+    plain = P.LightningDiT(**_tiny_kwargs()).state_dict()
+    looped = P.LightningDiT(**_tiny_kwargs(loop_fuse=True)).state_dict()
+    # loop_state_norm recorded in args.json reaches the model
+    a = _tiny_args()
+    a.loop, a.loop_state_norm, a.loop_max_depth, a.loop_fuse_lr_mult = True, 'rms', 4, 1.0
+    m = P.build_model(a, looped)
+    assert m.loop_state_norm == 'rms' and m.loop_kwargs == {'loop_fuse': True, 'loop_state_norm': 'rms'}
+    # absent -> ctor default
+    assert P.build_model(_tiny_args(), looped).loop_state_norm == 'none'
+    # unknown loop-related key -> loud failure
+    b = _tiny_args()
+    b.loop_feedback = 'hq'
+    with pytest.raises(ValueError, match='unrecognised loop-related'):
+        P.build_model(b, plain)
+    # args.json loop flag disagreeing with the weights -> failure
+    c = _tiny_args()
+    c.loop = True
+    with pytest.raises(ValueError, match='lack loop_fuse'):
+        P.build_model(c, plain)
+    c.loop = False
+    with pytest.raises(ValueError, match='contain loop_fuse'):
+        P.build_model(c, looped)
+
+
+def test_resolve_checkpoint_run_layout(tmp_path):
+    run = tmp_path / 'A_loop_rms' / 'ldit_distill_bs032_x'
+    w = run / 'checkpoints' / 'checkpoint-00000500' / 'clean_weights'
+    w.mkdir(parents=True)
+    (run / 'args.json').write_text('{}')
+    for f in ('ema_model.safetensors', 'model.safetensors'):
+        (w / f).write_bytes(b'')
+    path, args_json, tag = P.resolve_checkpoint(str(run), 500, 'raw')
+    assert path == str(w / 'model.safetensors')
+    assert tag == 'A_loop_rms_step500_raw'  # run name, not the shared ldit_distill_... dir name
+    assert P.resolve_checkpoint(str(run), 500, 'ema')[0] == str(w / 'ema_model.safetensors')
+    with pytest.raises(AssertionError):
+        P.resolve_checkpoint(str(run), 1000)
+
+
+# --------------------------------------------------------------------------- resume
+
+class _FakePipe:
+    shared_sampler = False
+
+    def __init__(self):
+        self.calls = 0
+        self.model = argparse.Namespace(has_loop_fuse=False, loop_kwargs={})
+
+    load_inputs = staticmethod(P.Pipeline.load_inputs)
+
+    def encode(self, imgs):
+        return torch.zeros(len(imgs), 4, 4, 4), None
+
+    def sample(self, lq_latent, z_fea, noise, n_steps, n_loops, diagnostics):
+        self.calls += 1
+        return noise, None
+
+    def decode(self, z):
+        return torch.zeros(z.shape[0], 3, 32, 32)
+
+
+class _FakeMetrics:
+    value = 1.0
+
+    def __call__(self, sr, hq, names):
+        return {n: [self.value] * len(sr) for n in names}
+
+
+def _fake_setup(tmp_path, monkeypatch):
+    import eval_looped as E
+    lq, hq = tmp_path / 'lq', tmp_path / 'hq'
+    lq.mkdir(), hq.mkdir()
+    for s in ('a', 'b', 'c'):
+        _img(lq / f'{s}.png', 8)
+        _img(hq / f'{s}.png', 32)
+    monkeypatch.setitem(D.DATASETS, 'toy', (str(lq), str(hq), 4, 3))
+    monkeypatch.setitem(E.DATASETS, 'toy', (str(lq), str(hq), 4, 3))
+    ck = tmp_path / 'ck'
+    (ck / 'checkpoints').mkdir(parents=True)
+    (ck / 'args.json').write_text(json.dumps({}))
+    (ck / 'checkpoints' / 'ema_model.safetensors').write_bytes(b'')
+    fake = _FakePipe()
+    fake.metrics = _FakeMetrics()
+    monkeypatch.setattr(E, 'Pipeline', lambda *a, **k: fake)
+    monkeypatch.setattr(E, 'Metrics', lambda *a, **k: fake.metrics)
+    argv = ['eval_looped.py', '--ckpt', str(ck), '--datasets', 'toy', '--seeds', '0', '1',
+            '--color_fix', 'nofix', '--out_dir', str(tmp_path / 'out'), '--batch_size', '2',
+            '--save_images', '0', '--device', 'cpu']
+    return E, fake, argv
+
+
+def test_resume_skips_finished_units(tmp_path, monkeypatch):
+    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
+    monkeypatch.setattr(sys, 'argv', argv)
+    E.main()
+    assert fake.calls == 4  # 2 seeds x 2 batches
+    out = tmp_path / 'out' / 'ck_ema' / 'toy'
+    assert (out / 'seed0_steps1_loops1_nofix.summary.json').exists()
+    assert len((out / 'seed1_steps1_loops1_nofix.jsonl').read_text().splitlines()) == 3
+    E.main()
+    assert fake.calls == 4  # everything done: no new sampling
+    os.remove(out / 'seed1_steps1_loops1_nofix.summary.json')
+    E.main()
+    assert fake.calls == 6  # only seed 1 rerun
+
+
+def test_refuses_loops_without_loop_fuse(tmp_path, monkeypatch):
+    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
+    monkeypatch.setattr(sys, 'argv', argv + ['--n_loops', '1', '2'])
+    with pytest.raises(SystemExit):
+        E.main()
+
+
+def _run(E, monkeypatch, argv):
+    monkeypatch.setattr(sys, 'argv', argv)
+    E.main()
+
+
+def test_manifest_mismatch_fails_loudly(tmp_path, monkeypatch):
+    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
+    _run(E, monkeypatch, argv)
+    out = tmp_path / 'out' / 'ck_ema' / 'toy'
+    assert json.loads((out / 'seed0_steps1_loops1_nofix.summary.json').read_text())['manifest']['seed'] == 0
+    # different weights / config under the same tag: must not be skipped silently
+    (tmp_path / 'ck' / 'args.json').write_text(json.dumps({'loop': False}))
+    with pytest.raises(SystemExit, match='different manifest.*args_json_sha256'):
+        _run(E, monkeypatch, argv)
+    (tmp_path / 'ck' / 'args.json').write_text(json.dumps({}))
+    # different metric set (NIQE/MANIQA off) for an existing unit: also a mismatch
+    with pytest.raises(SystemExit, match='different manifest.*metrics'):
+        _run(E, monkeypatch, argv + ['--nr_extra_seed', '-1'])
+    assert fake.calls == 4
+
+
+def test_legacy_units_need_flag(tmp_path, monkeypatch):
+    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
+    out = tmp_path / 'out' / 'ck_ema' / 'toy'
+    out.mkdir(parents=True)
+    for s in (0, 1):
+        (out / f'seed{s}_steps1_loops1_nofix.summary.json').write_text(json.dumps({'metrics': {}}))
+    with pytest.raises(SystemExit, match='legacy'):
+        _run(E, monkeypatch, argv)
+    _run(E, monkeypatch, argv + ['--accept_legacy'])
+    assert fake.calls == 0
+
+
+def test_nonfinite_metric_rejected(tmp_path, monkeypatch):
+    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
+    fake.metrics.value = float('nan')
+    with pytest.raises(ValueError, match='non-finite'):
+        _run(E, monkeypatch, argv)
+    assert not list((tmp_path / 'out').rglob('*.summary.json'))
+    assert not list((tmp_path / 'out').rglob('*.jsonl'))
+
+
+def test_nr_metric_seed_selection(tmp_path, monkeypatch):
+    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
+    base = [x for x in argv]
+    i = base.index('--seeds')
+    base[i + 1:i + 3] = ['1', '2']  # seeds 1 2
+    with pytest.raises(SystemExit):  # explicit NR seed not among --seeds
+        _run(E, monkeypatch, base + ['--nr_extra_seed', '0'])
+    _run(E, monkeypatch, base)  # default: first requested seed
+    out = tmp_path / 'out' / 'ck_ema' / 'toy'
+    m1 = json.loads((out / 'seed1_steps1_loops1_nofix.summary.json').read_text())['metrics']
+    m2 = json.loads((out / 'seed2_steps1_loops1_nofix.summary.json').read_text())['metrics']
+    assert 'niqe' in m1 and 'maniqa' in m1 and 'niqe' not in m2 and 'maniqa' not in m2
+
+
+def test_default_protocol(monkeypatch):
+    import eval_looped as E
+    monkeypatch.setattr(sys, 'argv', ['eval_looped.py', '--ckpt', 'x'])
+    a = E.parse()
+    assert a.color_fix == ['adain'] and a.seeds == [0, 1, 2] and a.nr_extra_seed == 0
+
+
+def test_crosscheck_verdict():
+    sys.path.insert(0, os.path.join(ROOT, 'stage0'))
+    import crosscheck_upstream as X
+    a = np.zeros((4, 4, 3), np.uint8)
+    b = a.copy()
+    b[0, 0, 0] = 1
+    assert X.image_diff(a, a)[0] == 0 and X.image_diff(a, b)[0] == 1
+    assert X.verdict([0, 0]) and not X.verdict([0, 1]) and not X.verdict([])
+
+
+def test_equivalence_diff_rejects_nan():
+    sys.path.insert(0, os.path.join(ROOT, 'stage0'))
+    import assert_equivalence as AE
+    x = torch.zeros(3)
+    assert AE.max_abs_diff(x, x) == 0.0
+    assert AE.max_abs_diff(torch.tensor([0., float('nan'), 0.]), x) == float('inf')
+    assert max(0.0, AE.max_abs_diff(x, torch.tensor([float('inf'), 0., 0.]))) > 0
+
+
+def test_manifest_content_not_path_and_cost_options(tmp_path, monkeypatch):
+    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
+    _run(E, monkeypatch, argv)
+    # same content through a symlinked checkpoint dir: accepted (skipped)
+    os.symlink(tmp_path / 'ck', tmp_path / 'ck_link')
+    i = argv.index('--ckpt')
+    linked = argv[:i + 1] + [str(tmp_path / 'ck_link')] + argv[i + 2:] + ['--tag', 'ck_ema']
+    _run(E, monkeypatch, linked)
+    assert fake.calls == 4
+    with pytest.raises(SystemExit, match='batch_size'):
+        _run(E, monkeypatch, argv + ['--batch_size', '3'])
+    with pytest.raises(SystemExit, match='save_images'):  # seed-0 unit
+        _run(E, monkeypatch, argv + ['--save_images', '2'])
+    assert fake.calls == 4
+
+
+def test_version1_manifest_needs_accept_legacy(tmp_path, monkeypatch):
+    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
+    _run(E, monkeypatch, argv)
+    out = tmp_path / 'out' / 'ck_ema' / 'toy'
+    for f in out.glob('*.summary.json'):  # rewrite as a round-1 (version 1) manifest
+        d = json.loads(f.read_text())
+        for k in ('manifest_version', 'batch_size', 'save_images'):
+            d['manifest'].pop(k)
+        f.write_text(json.dumps(d))
+    with pytest.raises(SystemExit, match='version-1'):  # never skipped without the flag
+        _run(E, monkeypatch, argv)
+    _run(E, monkeypatch, argv + ['--accept_legacy'])
+    assert fake.calls == 4
+    with pytest.raises(SystemExit, match='batch_size'):  # still compared, from the summary
+        _run(E, monkeypatch, argv + ['--accept_legacy', '--batch_size', '3'])
+
+
+def test_negative_seed_rejected(monkeypatch):
+    import eval_looped as E
+    monkeypatch.setattr(sys, 'argv', ['eval_looped.py', '--ckpt', 'x', '--seeds', '-1', '0',
+                                      '--nr_extra_seed', '-1'])
+    with pytest.raises(SystemExit):
+        E.parse()
+
+
+def test_equivalence_tolerance_rules(monkeypatch):
+    sys.path.insert(0, os.path.join(ROOT, 'stage0'))
+    import assert_equivalence as AE
+    for tol in ('inf', 'nan', '-1'):
+        monkeypatch.setattr(sys, 'argv', ['assert_equivalence.py', '--tol', tol])
+        with pytest.raises(SystemExit):
+            AE.main()  # rejected at parse time, before any model is loaded
+    assert AE.passes([0.0, 0.0], 0.0) and not AE.passes([0.0, 1e-6], 0.0)
+    assert not AE.passes([float('inf')], 1e30) and not AE.passes([float('nan')], 1e30)
+
+
+# --------------------------------------------------------------------------- script mains
+
+def _equivalence_setup(monkeypatch, tmp_path, perturb):
+    """Drive stage0/assert_equivalence.main on a tiny CPU model (pipeline loading mocked)."""
+    sys.path.insert(0, os.path.join(ROOT, 'stage0'))
+    import assert_equivalence as AE
+    a = _tiny_args()
+    a.resolution, a.enc_dim = 64, 16  # 8x8 latent
+    torch.manual_seed(0)
+    plain = P.LightningDiT(**P.model_kwargs(a))
+    for prm in plain.final_layer.parameters():  # zero-init head would make every output 0
+        torch.nn.init.normal_(prm, std=0.1)
+    plain.eval()
+    plain.forward = plain.forward_flexible
+    plain.has_loop_fuse = False
+    sd = {k: v.clone() for k, v in plain.state_dict().items()}
+    if perturb:
+        k = sorted(k for k in sd if k.startswith('blocks.1.') and k.endswith('weight'))[0]
+        sd[k] += 0.05  # the 'released' weights differ from the reference model
+    g = torch.Generator().manual_seed(1)
+    lq, noise = torch.randn(2, 4, 8, 8, generator=g), torch.randn(2, 4, 8, 8, generator=g)
+    z = [torch.randn(2, 16, 16, generator=g)]
+    monkeypatch.setattr(AE, 'resolve_checkpoint', lambda ck: ('w', 'j', 'tiny'))
+    monkeypatch.setattr(AE, 'Pipeline', lambda *x, **k: argparse.Namespace(model=plain, args=a))
+    monkeypatch.setattr(AE, 'load_file', lambda w: sd)
+    monkeypatch.setattr(AE, 'iter_data', lambda specs, bs: iter([('toy', [0, 1], [None, None], 1)]))
+    monkeypatch.setattr(AE, 'onestep_inputs', lambda *x: (None, lq, z, noise))
+    out = tmp_path / 'eq.json'
+    monkeypatch.setattr(sys, 'argv', ['assert_equivalence.py', '--device', 'cpu', '--loops', '1', '2', '4',
+                                      '--out', str(out)])
+    return AE, out
+
+
+def test_assert_equivalence_main_pass(monkeypatch, tmp_path):
+    AE, out = _equivalence_setup(monkeypatch, tmp_path, perturb=False)
+    with torch._dynamo.config.patch(disable=True), pytest.raises(SystemExit) as e:  # no compile on CPU
+        AE.main()
+    assert e.value.code == 0
+    r = json.loads(out.read_text())
+    assert r['pass'] is True and r['n_images'] == 2
+    assert all(v == 0.0 for v in r['max_abs_out_diff'].values())
+
+
+def test_assert_equivalence_main_fail(monkeypatch, tmp_path):
+    AE, out = _equivalence_setup(monkeypatch, tmp_path, perturb=True)
+    with torch._dynamo.config.patch(disable=True), pytest.raises(SystemExit) as e:
+        AE.main()
+    assert e.value.code == 1
+    r = json.loads(out.read_text())
+    assert r['pass'] is False and all(v > 0 for v in r['max_abs_out_diff'].values())
+
+
+@pytest.mark.parametrize('script', ['eval_looped.py', 'stage0/assert_equivalence.py', 'stage0/block_probe.py',
+                                    'stage0/repeat_skip.py', 'stage0/teacher_gap.py',
+                                    'stage0/crosscheck_upstream.py', 'stage0/repro_variants.py'])
+def test_script_help_runs(script):
+    import subprocess
+    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', TORCHDYNAMO_DISABLE='1')
+    r = subprocess.run([sys.executable, script, '--help'], cwd=ROOT, env=env, capture_output=True,
+                       text=True, timeout=300)
+    assert r.returncode == 0 and 'usage' in r.stdout, r.stderr[-2000:]

exec
/bin/bash -lc "sed -n '1,260p' /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md && sed -n '1,300p' /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md && sed -n '1,360p' /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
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
session id: 01a264cf-af7f-7fd2-af0e-9f6e6e76b4ba
--------
user
You are the independent, adversarial code reviewer for the EVALUATION side of an experiment ("Looped VOSR"). The code was written by a different model family. Every number the experiment's conclusions rest on is produced by this code, so a silent evaluation bug corrupts everything. Be skeptical and concrete. Do not rubber-stamp.

## What to review
Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (clone of github.com/cswry/VOSR; upstream = HEAD 516f292; nothing committed on top).
Scope (all new files): `eval_looped.py`, `looped_eval/*.py`, `stage0/*.py`, `tests/test_eval_core.py`.
Context you should read but not review (already reviewed and passed): `models/lightningdit.py`, `vosr.py` (working tree; `git diff HEAD` shows the changes), and the released reference pipeline `git show HEAD:inference_vosr_onestep.py`, `git show HEAD:inference_vosr.py`, `git show HEAD:tiled_vae.py`.
Specification: /mnt/sde/hyunbin/LoopedVOSR/plan.md, sections 5.3, 6 (stage 0), 7 and 11 (section 11 overrides earlier sections; 11.4 fixes the evaluation rules; 11.7 records the locked settings: adain colour fix, light decoder, PSNR/SSIM on the Y channel of BT.601 YCbCr).
Data: SA-Text test lv1-3 (`/mnt/nvme1n1/unit_dataset/satext_test_level_deg/lv{1,2,3}` 128px LQ vs `/mnt/nvme1n1/unit_dataset/satext/test` 512px HQ, 1000 pairs each), Real-Text (`/mnt/nvme1n1/unit_dataset/real_text/{LQ,HQ}`, 847 pairs), RealSR (`/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/{test_LR,test_HR}`, 100 pairs), ScreenSR (`/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/{LR_512,HR_512}`, 130 pairs, LR already 512px so scale 1). Existing outputs you may inspect: `/mnt/sdf/hyunbin/LoopedVOSR/eval/`.

## What the code is supposed to do
1. `eval_looped.py`: for a checkpoint (released dir, or a training run dir + step + ema|raw), run the released one-step inference path exactly (LQ bicubic-upscaled to 512 as the released script does, VAE encode in posterior mode, DINOv2 features, `VOSR.sample_onestep`, light-decoder decode, colour fix), with explicit per-image noise and a chosen number of loop passes (`n_loops`) and sampling steps (`n_steps`); compute metrics in memory on the final 8-bit image; write per-image rows and a per-unit summary; skip finished units on rerun.
2. Noise: per image from a CPU generator seeded by (seed, image index in the sorted pair list); identical across models, loop counts, step counts, batch sizes and processing order.
3. Model construction: `loop_fuse` iff the weights contain `loop_fuse.*`; every loop-related constructor option recorded in the run's `args.json` (e.g. `loop_state_norm`) must reach the model; strict loading; `n_loops > 1` refused without `loop_fuse`.
4. Metrics via pyiqa 0.1.15: PSNR and SSIM on Y of BT.601 YCbCr (also RGB and YIQ variants recorded), LPIPS (AlexNet), DISTS, MUSIQ on every seed; NIQE and MANIQA on one seed only.
5. Stage 0 scripts: `block_probe.py` (apply the model's own head to the hidden state after each block and form the HQ latent estimate), `repeat_skip.py` (repeat or skip blocks 8-19 without training), `teacher_gap.py` (25-step teacher vs one-step student from the same noise and LQ), `assert_equivalence.py` (zero-fuse looped model equals the plain model), `repro_variants.py`, `crosscheck_upstream.py`.

## What to hunt for (not exhaustive)
- Any difference from the released inference path that changes pixels: preprocessing/resampling, value ranges, VAE scaling, encode mode, decoder choice, autocast/precision, tiling defaults, `forward` vs `forward_flexible`, model.eval(), 8-bit quantisation (floor vs round), colour-fix source image and order of operations.
- Noise: dependence on batch size, order, device, dtype, dataset length, `--limit`, shards; collisions between seeds and indices (seed*1e6+index); the same noise reused across datasets is fine, but mismatched noise between two models being compared is a blocker.
- Pairing: LQ/HQ mismatch by stem, silent drops, sort order differing between LQ and HQ lists, case/extension handling, `--limit` taking different subsets for different models.
- Metrics: wrong Y definition, wrong data range or channel order, metrics computed on the wrong tensor (pre-colour-fix, float instead of uint8, HQ vs LQ swapped), per-batch vs per-image averaging errors, the last partial batch weighted wrongly, NaN handling, metric networks in train mode, a metric silently computed on resized inputs.
- Unit identity and resume: can a finished unit be skipped when it was produced with different settings (weights ema vs raw, different checkpoint with the same tag, different limit, colour fix, batch size)? Can a crashed unit be mistaken for done? Is the summary computed from all rows?
- Checkpoint resolution and loading: ema/raw mix-up, picking the wrong step, a stale or wrong `args.json`, loop options not reaching the model (evaluating an `rms`-trained checkpoint without normalisation would give silently wrong numbers), strictness.
- `n_loops`/`n_steps` plumbing: passes not applied, applied on only some sampling steps, the local sampler mirror differing from `VOSR.sample_onestep`, `--diagnostics` changing the output.
- Stage 0 scripts: wrong formulas (e.g. the HQ estimate is `noise - u` at t=1, r=0), wrong block indices (off-by-one in "after block k", in the 8-19 span), teacher guidance not matching what the released multi-step script actually does, comparisons that are not from the same noise, an equivalence assert that cannot fail.
- Tests that pass vacuously.

## How to report
Verify every claim against the code on disk; quote file:line. Do not report style, naming, or refactoring suggestions. For each finding give: id (EV-01, ...), severity (BLOCKER = wrong numbers or an invalid comparison; MAJOR = likely to mislead or fail in a real run; MINOR = worth fixing, does not change conclusions), evidence (file:line and what the code does), a concrete failure scenario (inputs/state -> wrong result), and the smallest fix. Most severe first. Under "Verified correct" list, one line each, the important things you checked and found right.

Finish with a final line that begins with the token `G2E-R1-VERDICT-T6W1:` followed by a space and exactly one word, PASS or FINDINGS.

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll trace the evaluation code against the locked spec and released inference scripts, then exercise the tests and targeted edge cases where feasible. I’ll report only reproducible correctness issues with exact line references and minimal fixes.
exec
/bin/bash -lc "pwd && rg --files VOSR | sed -n '1,240p'" in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 0ms:
/mnt/sde/hyunbin/LoopedVOSR
VOSR/LICENSE
VOSR/train_vosr_distill.py
VOSR/README.md
VOSR/inference_vosr_onestep.py
VOSR/assets/overview.jpg
VOSR/assets/vis_comp.jpg
VOSR/assets/logo.png
VOSR/assets/vosr_comparison_figure.png
VOSR/assets/montage_13x10_256px.jpg
VOSR/vosr.py
VOSR/configs/train_txt/train_dataset_tar.txt
VOSR/configs/train_txt/train_dataset_txt.txt
VOSR/configs/train_yml/one_step/VOSR_0.5B.yml
VOSR/configs/train_yml/one_step/VOSR_1.4B.yml
VOSR/configs/train_yml/multi_step/VOSR_0.5B.yml
VOSR/configs/train_yml/multi_step/VOSR_1.4B.yml
VOSR/dataloaders/params_realsr.yml
VOSR/dataloaders/realesrgan_gpu.py
VOSR/dataloaders/realsr_dataset.py
VOSR/configs/looped/satext_train_dataset.txt
VOSR/configs/looped/C_c1.yml
VOSR/configs/looped/A_loop_rms.yml
VOSR/configs/looped/C_loop.yml
VOSR/configs/looped/A_c1.yml
VOSR/configs/looped/A_loop.yml
VOSR/configs/looped/B_c1.yml
VOSR/configs/looped/B_loop.yml
VOSR/models/qwenimage_vae2d.py
VOSR/models/swiglu_ffn.py
VOSR/models/rmsnorm.py
VOSR/models/pos_embed.py
VOSR/models/light_decoder.py
VOSR/models/__init__.py
VOSR/models/lightningdit.py
VOSR/looped_eval/metrics.py
VOSR/looped_eval/data.py
VOSR/looped_eval/__init__.py
VOSR/looped_eval/pipeline.py
VOSR/looped_eval/noise.py
VOSR/looped_eval/summarize.py
VOSR/stage0/repro_variants.py
VOSR/stage0/crosscheck_upstream.py
VOSR/tools/make_satext_list.py
VOSR/requirements.txt
VOSR/eval_looped.py
VOSR/inference_vosr.py
VOSR/train_vosr.py
VOSR/tiled_vae.py
VOSR/stage0/assert_equivalence.py
VOSR/stage0/block_probe.py
VOSR/stage0/common.py
VOSR/stage0/teacher_gap.py
VOSR/stage0/repeat_skip.py
VOSR/tests/gpu_zero_fuse_equiv.py
VOSR/tests/test_looped.py
VOSR/tests/test_eval_core.py
VOSR/preset/datasets/inp_data/Nikon_024_LR4.png

exec
/bin/bash -lc "git status --short && git rev-parse HEAD && rg -n '"'^#{1,4} +(5'"\\.3|6\\b|7\\b|11\\b|11\\.4|11\\.7)' ../plan.md && wc -l ../plan.md eval_looped.py looped_eval/*.py stage0/*.py tests/test_eval_core.py inference_vosr_onestep.py inference_vosr.py tiled_vae.py vosr.py models/lightningdit.py" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
 A configs/looped/A_c1.yml
 A configs/looped/A_loop.yml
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
?? configs/looped/A_loop_rms.yml
516f292b99cf23c76fdc33351e86dc4f97711fe8
113:### 5.3 Noise and determinism
145:## 6. Stages
166:## 7. Evaluation
203:## 11. Decisions and verification, 2026-12-11
207:### 11.1 User decisions
215:### 11.2 Section 9, checked against VOSR commit `516f292` (2026-09-08)
227:### 11.3 Corrections to section 5
235:### 11.4 Evaluation rules fixed before any run [mine]
245:### 11.5 Coordination with the lipforcing session (agreed 2026-12-11 18:30 KST)
255:### 11.6 Plan sanity review (Codex, round 1 of at most 2, 2026-12-11)
262:### 11.7 Stage 0 item 1: reproduction and locked evaluation settings (2026-12-11)
280:### 11.8 Memory and speed on 48 GB cards (measured 2026-12-11)
286:### 11.9 Code review log (Codex `gpt-5.6-sol`, xhigh)
   299 ../plan.md
   175 eval_looped.py
     1 looped_eval/__init__.py
    49 looped_eval/data.py
    69 looped_eval/metrics.py
    21 looped_eval/noise.py
   249 looped_eval/pipeline.py
    26 looped_eval/summarize.py
    64 stage0/assert_equivalence.py
    75 stage0/block_probe.py
    99 stage0/common.py
    57 stage0/crosscheck_upstream.py
    74 stage0/repeat_skip.py
    65 stage0/repro_variants.py
    88 stage0/teacher_gap.py
   243 tests/test_eval_core.py
   506 inference_vosr_onestep.py
   501 inference_vosr.py
   206 tiled_vae.py
   389 vosr.py
   725 models/lightningdit.py
  3981 total

exec
/bin/bash -lc "nl -ba ../plan.md | sed -n '90,300p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
OpenAI Codex v0.175.0
--------
workdir: /mnt/sde/hyunbin/LoopedVOSR
model: gpt-5.6-sol
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 01a264dc-ebb9-7080-b1fe-6ddca28ac892
--------
user
You are the independent, adversarial code reviewer for the EVALUATION side of the "Looped VOSR" experiment, round 2 (confirmation of fixes). You reviewed this code in round 1; the author (a different model family) has responded to your six findings. Verify the fixes against the code on disk. Do not take the author's word for anything.

Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (upstream = HEAD 516f292, nothing committed on top). Scope (new files): `eval_looped.py`, `looped_eval/*.py`, `stage0/*.py`, `tests/test_eval_core.py`. Specification: /mnt/sde/hyunbin/LoopedVOSR/plan.md sections 5.3, 6, 7, 11 (11.4 evaluation rules, 11.7 locked settings). Your round-1 report: /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md (final answer near the end of the file).

Author's response to round 1:
- EV-01 (unit aliasing across checkpoints): (a) default tag for run directories is now `<run name>_step<N>_<weights>`, the run name being the parent of the directory that holds args.json; (b) every summary carries a manifest (weights path and SHA-256, args.json path and SHA-256, dataset name and a hash of scale plus the [stem, lq, hq] pair list, n_images, scale, limit, seed, n_steps, n_loops, colour fix, metric list, effective diagnostics, the noise formula; batch size recorded but not compared); before skipping a finished unit the manifests are compared and any mismatch exits naming the differing keys, with nothing skipped or overwritten; (c) a finished unit without a manifest exits as "legacy (no manifest)" unless `--accept_legacy` is passed; `--diagnostics` requested on a finished unit that has none is a manifest mismatch.
- EV-02 (defaults contradicted the locked protocol): `eval_looped.py` defaults are now `--color_fix adain` and `--seeds 0 1 2`; `stage0/common.py` defaults to adain; `crosscheck_upstream.py` requires `--color_fix` explicitly.
- EV-03 (teacher-gap guidance): PARTLY REBUTTED by the project lead. The student was distilled toward the teacher target at omega = 0.5 (the student config's `cfg_scale`, used by `_teacher_target` in vosr.py) with weak-condition strength 0.1 (`_prepare_cfg_conditions_distill` uses `args.weak_cond_strength_aelq`), so that is the teacher whose gap measures the distillation loss's headroom; the released teacher's own default of 2.0 is not what the student was trained to match. Therefore `--cfg_scale` keeps the default 0.5; `--weak_strength` now defaults to the student's 0.1 (implemented by setting the teacher's `weak_cond_strength_aelq_list` to [w, w] because the sampler uses the list mean); the docstring states the reasoning and the remaining difference (the distillation target's conditional branch sees a lightly noised LQ latent, the sampler's sees the clean one); the output JSON records the guidance scale and effective weak strength; the output file name includes both so sensitivity runs at 2.0 or -0.5 do not overwrite each other. Judge whether this reasoning is consistent with vosr.py and whether the implementation does what it says; if you still think 2.0 must be the default, say exactly why with code evidence.
- EV-04 (NIQE/MANIQA seed): `--nr_extra_seed` defaults to the first of `--seeds`; an explicit value not in `--seeds` is a parser error; -1 disables.
- EV-05 (cross-check could not fail): `crosscheck_upstream.py` errors on an empty folder and exits non-zero unless every image has max|diff| == 0.
- EV-06 (non-finite values): every metric and diagnostic value is checked finite before a row is recorded (a non-finite value raises and writes neither rows nor summary); all JSON is written with `allow_nan=False`; `assert_equivalence.py` uses a max-abs-diff helper that returns inf for non-finite tensors and requires n > 0.

Your tasks:
1. For each of EV-01..EV-06: is the fix present, correct and complete? Quote file:line. Mark each RESOLVED, PARTIAL (say what remains) or NOT RESOLVED. For EV-03, judge the rebuttal on its merits.
2. Regressions: did any fix change the pixels or metric values the evaluator produces for the same inputs, break resume for legitimately finished units, or make the manifest comparison fail spuriously (e.g. on absolute-vs-relative paths, symlinked checkpoint paths, mtime changes, key ordering, float formatting)? Can the manifest check be bypassed silently?
3. Anything NEW and material (BLOCKER/MAJOR only; no new minors, no style).

Format: one block per finding id with status and evidence; then "Regressions" and "New issues" (say "none" if none). Finish with a final line that begins with the token `G2E-R2-VERDICT-H3N7:` followed by a space and exactly one word, PASS or FINDINGS. PASS means every round-1 item is RESOLVED (EV-03 either resolved or the rebuttal accepted) and there are no new BLOCKER/MAJOR issues.

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll verify each claim directly against the scoped files and the specified plan sections, then run focused, non-mutating checks where feasible. I’ll also trace the EV-03 teacher/student guidance paths in `vosr.py` rather than relying on the response summary.
exec
/bin/bash -lc 'pwd && git status --short && git rev-parse HEAD && rg --files eval_looped.py looped_eval stage0 tests | sort' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
/mnt/sde/hyunbin/LoopedVOSR/VOSR
 A configs/looped/A_c1.yml
 A configs/looped/A_loop.yml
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
?? configs/looped/A_loop_rms.yml
516f292b99cf23c76fdc33351e86dc4f97711fe8
eval_looped.py
looped_eval/__init__.py
looped_eval/data.py
looped_eval/metrics.py
looped_eval/noise.py
looped_eval/pipeline.py
looped_eval/summarize.py
stage0/assert_equivalence.py
stage0/block_probe.py
stage0/common.py
stage0/crosscheck_upstream.py
stage0/repeat_skip.py
stage0/repro_variants.py
stage0/teacher_gap.py
tests/gpu_zero_fuse_equiv.py
tests/test_eval_core.py
tests/test_looped.py

exec
/bin/bash -lc "rg -n '"'^#{1,4} (5'"\\.3|6\\b|7\\b|11\\b|11\\.4|11\\.7)|"'^##? 5'"\\.3|"'^##? 6 |''^##? 7 |''^##? 11'"' plan.md && nl -ba reviews/gate2_eval_r1_out.md | tail -n 240" in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 0ms:
113:### 5.3 Noise and determinism
145:## 6. Stages
166:## 7. Evaluation
203:## 11. Decisions and verification, 2026-12-11
207:### 11.1 User decisions
215:### 11.2 Section 9, checked against VOSR commit `516f292` (2026-09-08)
227:### 11.3 Corrections to section 5
235:### 11.4 Evaluation rules fixed before any run [mine]
245:### 11.5 Coordination with the lipforcing session (agreed 2026-12-11 18:30 KST)
255:### 11.6 Plan sanity review (Codex, round 1 of at most 2, 2026-12-11)
262:### 11.7 Stage 0 item 1: reproduction and locked evaluation settings (2026-12-11)
280:### 11.8 Memory and speed on 48 GB cards (measured 2026-12-11)
286:### 11.9 Code review log (Codex `gpt-5.6-sol`, xhigh)
  7691	         RCGM_N = getattr(self.args, 'rcgm_n_steps', 2)
  7692	@@ -263,22 +269,53 @@ class VOSR(nn.Module):
  7693	         v = self._teacher_target(model, model_tea, t, t_, lq_noised, lq_weak, z_t, z_noised, z_weak, z_mixed, v_target)
  7694	 
  7695	         rng_state = torch.cuda.get_rng_state()
  7696	-        v_current = model(inp_mixed, t=t, r=t, z=z_mixed)
  7697	+        v_current = model(inp_mixed, t=t, r=t, z=z_mixed, n_loops=n_loops)
  7698	         v_loss = ((v_current - v) ** 2).mean()
  7699	 
  7700	-        u_loss = self._rcgm_consistency(model, rng_state, inp_mixed, lq_mixed, z_t, z_mixed, t, r, t_, r_, v, DELTA_T, RCGM_N)
  7701	+        u_loss = self._rcgm_consistency(model, rng_state, inp_mixed, lq_mixed, z_t, z_mixed, t, r, t_, r_, v, DELTA_T, RCGM_N, n_loops=n_loops)
  7702	 
  7703	         loss = v_loss + self.u_weight * u_loss
  7704	+        if return_terms:
  7705	+            return loss, loss, {"v_loss": v_loss.detach(), "u_loss": u_loss.detach()}
  7706	         return loss, loss
  7707	 
  7708	+    def loss_recon_onestep(self, model, lq, z, gt_pix, decode_fn, lpips_fn, n_loops=1, lpips_weight=2.0):
  7709	+        """Loss set A: one-step sample at (t=1, r=0) from the clean LQ latent and full DINOv2
  7710	+        features (as at inference), decoded by the frozen decoder; pixel MSE + lpips_weight * LPIPS.
  7711	+        decode_fn: latent (model scale) -> pixels in [-1, 1]; gt_pix in [-1, 1];
  7712	+        lpips_fn takes two images in [0, 1]."""
  7713	+        B, device = lq.size(0), lq.device
  7714	+        eps = torch.randn_like(lq)
  7715	+        t = torch.ones(B, device=device)
  7716	+        r = torch.zeros(B, device=device)
  7717	+        u = model(torch.cat([lq, eps], dim=1), t=t, r=r, z=z, n_loops=n_loops)
  7718	+        z_hat = eps - u                                   # = sample_onestep with n_steps=1
  7719	+        with torch.autocast(device_type=device.type, enabled=False):
  7720	+            pred = decode_fn(z_hat.float())               # [-1, 1], not clamped (keeps gradient)
  7721	+            gt = gt_pix.float()
  7722	+            mse = ((pred - gt) ** 2).mean()
  7723	+            lp = lpips_fn(((pred + 1) / 2).clamp(0, 1), ((gt + 1) / 2).clamp(0, 1)).mean()
  7724	+        loss = mse + lpips_weight * lp
  7725	+        return loss, {"recon_mse": mse.detach(), "recon_lpips": lp.detach()}
  7726	+
  7727	+    def loss_set_c(self, model, lq, hq, z, model_tea, gt_pix, decode_fn, lpips_fn, n_loops=1, lambda_recon=0.5):
  7728	+        """Loss set C: released RCGM distillation loss (set B) + lambda_recon * set A, the A term
  7729	+        from one extra student call at (1, 0) with the same n_loops."""
  7730	+        loss_b, _, terms = self.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea, n_loops=n_loops, return_terms=True)
  7731	+        loss_a, terms_a = self.loss_recon_onestep(model, lq, z, gt_pix, decode_fn, lpips_fn, n_loops=n_loops)
  7732	+        loss = loss_b + lambda_recon * loss_a
  7733	+        terms.update(terms_a)
  7734	+        terms.update({"loss_b": loss_b.detach(), "loss_a": loss_a.detach()})
  7735	+        return loss, loss, terms
  7736	+
  7737	     
  7738	 
  7739	     # ──────────────────── Sampling ──────────────────── #
  7740	 
  7741	     @torch.no_grad()
  7742	-    def sample_onestep(self, model, lq, venc_fea=None, n_steps: int = 8, schedule: str = "linear"):
  7743	+    def sample_onestep(self, model, lq, venc_fea=None, n_steps: int = 8, schedule: str = "linear", n_loops: int = 1, noise=None):
  7744	         B, device = lq.size(0), lq.device
  7745	-        z = torch.randn_like(lq)
  7746	+        z = torch.randn_like(lq) if noise is None else noise.to(device=lq.device, dtype=lq.dtype)
  7747	 
  7748	         if schedule == "linear":
  7749	             t_seq = torch.linspace(1., 0., n_steps + 1, device=device)
  7750	@@ -290,7 +327,7 @@ class VOSR(nn.Module):
  7751	         for i in range(n_steps):
  7752	             t_cur, t_next = t_seq[i], t_seq[i + 1]
  7753	             inp = torch.cat([lq, z], dim=1)
  7754	-            u = model(inp, t_cur.repeat(B), t_next.repeat(B), venc_fea)
  7755	+            u = model(inp, t_cur.repeat(B), t_next.repeat(B), venc_fea, n_loops=n_loops)
  7756	             z = z - (t_cur - t_next) * u
  7757	 
  7758	         return z
  7759	@@ -298,10 +335,10 @@ class VOSR(nn.Module):
  7760	     
  7761	 
  7762	     @torch.no_grad()
  7763	-    def sample_multistep_fm(self, model, lq, venc_fea=None, n_steps: int = 25, schedule: str = "linear"):
  7764	+    def sample_multistep_fm(self, model, lq, venc_fea=None, n_steps: int = 25, schedule: str = "linear", noise=None):
  7765	         B, device = lq.size(0), lq.device
  7766	 
  7767	-        eps = torch.randn_like(lq)
  7768	+        eps = torch.randn_like(lq) if noise is None else noise.to(device=lq.device, dtype=lq.dtype)
  7769	 
  7770	         # CFG condition preparation (cfg_ratio > 0 always)
  7771	         weak_cond_strength_aelq = (self.args.weak_cond_strength_aelq_list[0] + self.args.weak_cond_strength_aelq_list[1]) / 2.
  7772	
  7773	exec
  7774	/bin/bash -lc "TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python - <<'PY'
  7775	import numpy as np
  7776	from looped_eval.pipeline import TORCH_CACHE
  7777	from looped_eval.metrics import Metrics
  7778	for name in ['niqe']:
  7779	 m=Metrics([name], 'cpu')
  7780	 for v in [0, 128, 255]:
  7781	  a=np.full((512,512,3),v,np.uint8)
  7782	  try: print(name,v,m([a],[a],[name]))
  7783	  except Exception as e: print(name,v,type(e).__name__,e)
  7784	PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
  7785	 succeeded in 24277ms:
  7786	/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/matlab_utils/functions.py:173: UserWarning: cov(): degrees of freedom is <= 0. Correction should be strictly less than the number of observations. (Triggered internally at ../aten/src/ATen/native/Correlation.cpp:116.)
  7787	  return torch.cov(tensor, correction=correction)
  7788	niqe 0 _LinAlgError linalg.svd: (Batch element 0): The algorithm failed to converge because the input matrix contained non-finite values.
  7789	niqe 128 _LinAlgError linalg.svd: (Batch element 0): The algorithm failed to converge because the input matrix contained non-finite values.
  7790	niqe 255 _LinAlgError linalg.svd: (Batch element 0): The algorithm failed to converge because the input matrix contained non-finite values.
  7791	
  7792	codex
  7793	## Findings
  7794	
  7795	### EV-01 — BLOCKER: completed units can alias a different checkpoint
  7796	
  7797	**Evidence:** [`eval_looped.py:27`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:27) identifies a unit only by seed, steps, loops, colour fix and limit. [`eval_looped.py:38`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:38) considers any existing summary finished, and [`eval_looped.py:160`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:160) skips it before loading the checkpoint or validating its metadata. Checkpoint tags come only from the directory basename or unrestricted `--tag` override at [`looped_eval/pipeline.py:60`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/pipeline.py:60) and [`eval_looped.py:149`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:149).
  7798	
  7799	**Failure scenario:** evaluate `/runs/a/experiment` step 500, then `/runs/b/experiment` step 500 into the same output directory. Both default to `experiment_step500_ema`; the second model is silently skipped and the first model’s metrics are attributed to it. Reusing a manual tag has the same effect. Likewise, rerunning an existing unit with `--diagnostics` skips it and produces no diagnostics because that flag is absent from the identity.
  7800	
  7801	**Smallest fix:** store a unit manifest containing at least the checkpoint SHA-256, `args.json` hash, canonical pair-list fingerprint and all output-affecting options. Before skipping, compare the manifest and refuse or rerun on any mismatch. Include diagnostics, batch size and save-image requirements where they alter requested output or cost reporting.
  7802	
  7803	### EV-02 — BLOCKER: CLI defaults violate the locked evaluation protocol
  7804	
  7805	**Evidence:** [`eval_looped.py:53`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:53) defaults to only seed 0, despite the required three-seed evaluation. [`eval_looped.py:56`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:56) defaults to wavelet, although section 11.7 locks AdaIN. Stage-0 diagnostics inherit the same stale wavelet default from [`stage0/common.py:29`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/common.py:29).
  7806	
  7807	**Failure scenario:** a normal invocation that relies on defaults produces wavelet-based numbers and only one seed. Its metrics are incompatible with the locked table, and the seed standard deviation required by the decision rule cannot be computed. The existing block-probe result was in fact produced with wavelet.
  7808	
  7809	**Smallest fix:** default to AdaIN and three seeds such as `0 1 2`. Alternatively, require these arguments explicitly and reject fewer than three distinct seeds outside a clearly designated stage-0 reproduction mode. Change the stage-0 diagnostic default to AdaIN while leaving the dedicated upstream cross-check explicitly wavelet-capable.
  7810	
  7811	### EV-03 — BLOCKER: teacher-gap evaluation uses the wrong guidance by default
  7812	
  7813	**Evidence:** the script explicitly acknowledges that released inference and the checkpoint use `cfg_scale=2.0` at [`stage0/teacher_gap.py:6`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:6), but hard-codes `default=0.5` at [`stage0/teacher_gap.py:33`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:33) and passes it into the sampler at [`stage0/teacher_gap.py:44`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:44). It also applies that single value to RealSR, whose published benchmark preset is `-0.5`, not `0.5`.
  7814	
  7815	**Failure scenario:** running the documented command compares the student against a different teacher sampling configuration from both the released default and the RealSR benchmark preset. The resulting “teacher headroom” can therefore support the wrong stage-0 conclusion.
  7816	
  7817	**Smallest fix:** make the CLI default `None` and use `targs.cfg_scale`—2.0 for the released teacher—unless explicitly overridden. If benchmark presets are desired instead, select them per dataset and record that protocol clearly.
  7818	
  7819	### EV-04 — MAJOR: NIQE and MANIQA are tied to seed value 0, not the first requested seed
  7820	
  7821	**Evidence:** [`eval_looped.py:61`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:61) defaults `nr_extra_seed` to numeric seed 0, while [`eval_looped.py:71`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:71) includes NIQE/MANIQA only when the current seed equals it.
  7822	
  7823	**Failure scenario:** `--seeds 17 18 19` silently computes neither NIQE nor MANIQA, although the protocol requires them on one seed. All three summaries simply omit the metrics.
  7824	
  7825	**Smallest fix:** have the default select `a.seeds[0]`; validate that any explicit nonnegative selection is present in `--seeds`. Retain `-1` only as an explicit disable option.
  7826	
  7827	### EV-05 — MAJOR: the upstream pixel cross-check never fails
  7828	
  7829	**Evidence:** [`stage0/crosscheck_upstream.py:36`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:36) permits an empty input list, and [`stage0/crosscheck_upstream.py:51`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:51) merely prints differences. The script reaches the end at [`stage0/crosscheck_upstream.py:57`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:57) with exit status zero regardless of the differences.
  7830	
  7831	**Failure scenario:** every compared output can differ by 255, or the LQ directory can be empty, and automation still records a successful command. This makes the claimed pixel-equivalence gate dependent on manually noticing stdout.
  7832	
  7833	**Smallest fix:** require at least one input, aggregate maximum/mean differences, write a result artifact and exit nonzero unless the required tolerance—zero for the claimed pixel-identical check—is met.
  7834	
  7835	### EV-06 — MAJOR: non-finite results can become successful done markers or equivalence passes
  7836	
  7837	**Evidence:** [`looped_eval/metrics.py:67`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/metrics.py:67) checks only the number of metric outputs, then converts them to floats without a finiteness check. [`eval_looped.py:42`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:42) averages them unconditionally, and [`eval_looped.py:141`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:141) writes that summary as the done marker. Python’s JSON encoder permits `NaN` by default. Separately, [`stage0/assert_equivalence.py:51`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:51) updates errors with `max(old, float(diff))`; if `diff` is NaN, Python retains `old`, potentially zero, and [`stage0/assert_equivalence.py:56`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:56) reports PASS.
  7838	
  7839	**Failure scenario:** a metric emits NaN after numerical instability; the unit receives a summary containing NaN and is skipped forever on rerun. A loop-path regression producing NaNs can similarly be reported as zero error by the equivalence script.
  7840	
  7841	**Smallest fix:** reject non-finite metric and diagnostic values before recording rows, use `json.dumps(..., allow_nan=False)`, and explicitly require finite tensors in equivalence checks before computing maximum errors.
  7842	
  7843	## Verified correct
  7844	
  7845	- LQ/HQ pairing is by exact stem, rejects missing or duplicate pairs, sorts deterministically, and the six configured datasets have the expected counts and dimensions.
  7846	- Per-image CPU noise is independent of batch grouping and processing order for the intended dataset sizes; `--limit` preserves the full-list indices.
  7847	- Preprocessing, posterior-mode VAE scaling, DINOv2 features, light-decoder decoding, uint8 truncation and post-quantization colour fixing match the released non-tiled path.
  7848	- AdaIN uses the bicubic-upscaled LQ image as its source, and metrics consume the final colour-fixed uint8 image.
  7849	- The evaluator uses strict model loading, infers `loop_fuse` from weight keys, propagates `loop_state_norm`, and refuses multiple loops for plain weights.
  7850	- `n_steps` and `n_loops` reach every sampling step; the diagnostics mirror applies loops at every step and retains the same final output computation.
  7851	- PSNR/SSIM Y use pyiqa’s BT.601 YCbCr setting; RGB and YIQ variants are also recorded. LPIPS is the AlexNet default.
  7852	- Metric networks themselves are placed in evaluation mode. Per-image rows make the final partial batch correctly weighted.
  7853	- JSONL is written before the summary, so a crash before the summary does not masquerade as completion.
  7854	- Block-probe latent formula is `noise - u`; its block indexing and final-head comparison are correct.
  7855	- Repeat/skip orders correctly implement the inclusive 8–19 span.
  7856	- Teacher and student receive the same LQ latent, DINO features and explicit noise; teacher construction correctly disables auxiliary time conditioning and uses the shared 25-step sampler.
  7857	- The finite-value equivalence path genuinely compares outputs and every pass’s hidden state.
  7858	- The scoped CPU suite passes in the project environment: 11 tests passed.
  7859	
  7860	G2E-R1-VERDICT-T6W1: FINDINGS
  7861	tokens used
  7862	156,297
  7863	## Findings
  7864	
  7865	### EV-01 — BLOCKER: completed units can alias a different checkpoint
  7866	
  7867	**Evidence:** [`eval_looped.py:27`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:27) identifies a unit only by seed, steps, loops, colour fix and limit. [`eval_looped.py:38`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:38) considers any existing summary finished, and [`eval_looped.py:160`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:160) skips it before loading the checkpoint or validating its metadata. Checkpoint tags come only from the directory basename or unrestricted `--tag` override at [`looped_eval/pipeline.py:60`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/pipeline.py:60) and [`eval_looped.py:149`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:149).
  7868	
  7869	**Failure scenario:** evaluate `/runs/a/experiment` step 500, then `/runs/b/experiment` step 500 into the same output directory. Both default to `experiment_step500_ema`; the second model is silently skipped and the first model’s metrics are attributed to it. Reusing a manual tag has the same effect. Likewise, rerunning an existing unit with `--diagnostics` skips it and produces no diagnostics because that flag is absent from the identity.
  7870	
  7871	**Smallest fix:** store a unit manifest containing at least the checkpoint SHA-256, `args.json` hash, canonical pair-list fingerprint and all output-affecting options. Before skipping, compare the manifest and refuse or rerun on any mismatch. Include diagnostics, batch size and save-image requirements where they alter requested output or cost reporting.
  7872	
  7873	### EV-02 — BLOCKER: CLI defaults violate the locked evaluation protocol
  7874	
  7875	**Evidence:** [`eval_looped.py:53`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:53) defaults to only seed 0, despite the required three-seed evaluation. [`eval_looped.py:56`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:56) defaults to wavelet, although section 11.7 locks AdaIN. Stage-0 diagnostics inherit the same stale wavelet default from [`stage0/common.py:29`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/common.py:29).
  7876	
  7877	**Failure scenario:** a normal invocation that relies on defaults produces wavelet-based numbers and only one seed. Its metrics are incompatible with the locked table, and the seed standard deviation required by the decision rule cannot be computed. The existing block-probe result was in fact produced with wavelet.
  7878	
  7879	**Smallest fix:** default to AdaIN and three seeds such as `0 1 2`. Alternatively, require these arguments explicitly and reject fewer than three distinct seeds outside a clearly designated stage-0 reproduction mode. Change the stage-0 diagnostic default to AdaIN while leaving the dedicated upstream cross-check explicitly wavelet-capable.
  7880	
  7881	### EV-03 — BLOCKER: teacher-gap evaluation uses the wrong guidance by default
  7882	
  7883	**Evidence:** the script explicitly acknowledges that released inference and the checkpoint use `cfg_scale=2.0` at [`stage0/teacher_gap.py:6`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:6), but hard-codes `default=0.5` at [`stage0/teacher_gap.py:33`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:33) and passes it into the sampler at [`stage0/teacher_gap.py:44`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:44). It also applies that single value to RealSR, whose published benchmark preset is `-0.5`, not `0.5`.
  7884	
  7885	**Failure scenario:** running the documented command compares the student against a different teacher sampling configuration from both the released default and the RealSR benchmark preset. The resulting “teacher headroom” can therefore support the wrong stage-0 conclusion.
  7886	
  7887	**Smallest fix:** make the CLI default `None` and use `targs.cfg_scale`—2.0 for the released teacher—unless explicitly overridden. If benchmark presets are desired instead, select them per dataset and record that protocol clearly.
  7888	
OpenAI Codex v0.175.0
--------
workdir: /mnt/sde/hyunbin/LoopedVOSR
model: gpt-5.6-sol
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 01a264e4-620e-7243-ae38-e5039646ba10
--------
user
You are the independent, adversarial code reviewer for the EVALUATION side of the "Looped VOSR" experiment, round 3 (confirmation of the residual fixes from round 2). Verify against the code on disk; do not take the author's word for anything.

Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (upstream = HEAD 516f292, nothing committed on top). Scope (new files): `eval_looped.py`, `looped_eval/*.py`, `stage0/*.py`, `tests/test_eval_core.py`. Your earlier reports: /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md and gate2_eval_r2_out.md (final answers near the end of each file). In round 2 you marked EV-02, EV-03 and EV-05 RESOLVED and EV-01, EV-04, EV-06 PARTIAL.

Author's response to the round-2 residuals:
- EV-01: manifests now carry `manifest_version` 2. The skip check compares only a COMPARED key list: the content hashes (`weights_sha256`, `args_json_sha256`, `pairs_sha256`), dataset, n_images, scale, limit, seed, n_steps, n_loops, color_fix, metrics, diagnostics, noise, and now also `batch_size` and `save_images`. The `weights` and `args_json` paths are stored as realpaths for information and are NOT compared, so the same checkpoint reached through a symlink or after relocation is accepted. `save_images` is stored as its effective value (0 for seeds other than 0, because images are saved for seed 0 only). A manifest without `manifest_version` is read as version 1: `batch_size` is taken from the summary's top-level field and compared; `save_images` was never recorded in version 1 so it is not compared and a note is printed; every other compared key has the same meaning. A unit with no manifest at all still requires `--accept_legacy`.
- EV-04: any negative value in `--seeds` is a parser error.
- EV-06: `assert_equivalence.py --tol` must be finite and >= 0 (parser error otherwise), and the pass check is all(isfinite(d) and d <= tol), so a non-finite difference fails at any tolerance.
- Tests: 22 pass, including symlinked-path acceptance, batch-size and save-images mismatch failures, version-1 manifest handling, negative-seed rejection, and the tolerance rules.

Your tasks:
1. For EV-01, EV-04 and EV-06: is each residual fixed, correctly and completely? Quote file:line. Mark each RESOLVED, PARTIAL (say exactly what remains) or NOT RESOLVED.
2. Regressions from this round only: any change to pixels or metric values for the same inputs; any way a legitimately finished unit is now refused spuriously; any way a unit produced from a DIFFERENT checkpoint, dataset list or output-affecting option is now accepted (the version-1 path deserves particular attention: can a version-1 or manifest-less summary be mistaken for a match?).
3. New BLOCKER/MAJOR issues only. Do not raise new minors or style points; do not re-open items you marked RESOLVED in round 2 unless this round's changes broke them.

Format: one block per finding id with status and evidence; then "Regressions" and "New issues" (say "none" if none). Finish with a final line that begins with the token `G2E-R3-VERDICT-B2K5:` followed by a space and exactly one word, PASS or FINDINGS. PASS means EV-01, EV-04 and EV-06 are RESOLVED and there are no new BLOCKER/MAJOR issues.

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll verify the prior residuals against the actual diff and tests, then trace the compatibility/skip paths—especially version-1 manifests and manifest-less summaries—before issuing the required verdict.
exec
/bin/bash -lc "pwd && git status --short && git rev-parse HEAD && git diff --stat && git diff -- eval_looped.py looped_eval stage0 tests/test_eval_core.py && sed -n '1,260p' /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 8ms:
/mnt/sde/hyunbin/LoopedVOSR/VOSR
 A configs/looped/A_c1.yml
 A configs/looped/A_loop.yml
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
?? configs/looped/A_loop_rms.yml
516f292b99cf23c76fdc33351e86dc4f97711fe8
 configs/looped/A_c1.yml                 | 117 +++++++
 configs/looped/A_loop.yml               | 117 +++++++
 configs/looped/B_c1.yml                 | 117 +++++++
 configs/looped/B_loop.yml               | 117 +++++++
 configs/looped/C_c1.yml                 | 117 +++++++
 configs/looped/C_loop.yml               | 117 +++++++
 configs/looped/satext_train_dataset.txt |   1 +
 eval_looped.py                          | 267 ++++++++++++++++
 looped_eval/__init__.py                 |   1 +
 looped_eval/data.py                     |  49 +++
 looped_eval/metrics.py                  |  69 +++++
 looped_eval/noise.py                    |  21 ++
 looped_eval/pipeline.py                 | 253 +++++++++++++++
 looped_eval/summarize.py                |  26 ++
 models/lightningdit.py                  |  91 ++++--
 stage0/assert_equivalence.py            |  79 +++++
 stage0/block_probe.py                   |  75 +++++
 stage0/common.py                        |  99 ++++++
 stage0/crosscheck_upstream.py           |  76 +++++
 stage0/repeat_skip.py                   |  74 +++++
 stage0/repro_variants.py                |  65 ++++
 stage0/teacher_gap.py                   | 103 +++++++
 tests/gpu_zero_fuse_equiv.py            |  52 ++++
 tests/test_eval_core.py                 | 379 +++++++++++++++++++++++
 tests/test_looped.py                    | 530 ++++++++++++++++++++++++++++++++
 tools/make_satext_list.py               |  22 ++
 train_vosr_distill.py                   | 162 +++++++++-
 vosr.py                                 |  59 +++-
 28 files changed, 3202 insertions(+), 53 deletions(-)
diff --git a/eval_looped.py b/eval_looped.py
new file mode 100644
index 0000000..21acb11
--- /dev/null
+++ b/eval_looped.py
@@ -0,0 +1,267 @@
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
+        old = dict(old, batch_size=summary.get('batch_size'))
+        keys = [k for k in COMPARED if k != 'save_images']
+        print(f'version-1 manifest (save_images not recorded, not compared): {path}')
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
+                        if any(L > 1 for L in a.n_loops) and not pipe.model.has_loop_fuse:

exec
/bin/bash -lc 'for f in /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r{1,2,3}_out.md; do echo "$f"; rg -n "''^EV-|''^Regressions|''^New issues|''^G2E-|''^## Final|RESOLVED|PARTIAL|NOT RESOLVED" "$f" | tail -80; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 3ms:
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md
7860:G2E-R1-VERDICT-T6W1: FINDINGS
7930:G2E-R1-VERDICT-T6W1: FINDINGS
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md
26:1. For each of EV-01..EV-06: is the fix present, correct and complete? Quote file:line. Mark each RESOLVED, PARTIAL (say what remains) or NOT RESOLVED. For EV-03, judge the rebuttal on its merits.
30:Format: one block per finding id with status and evidence; then "Regressions" and "New issues" (say "none" if none). Finish with a final line that begins with the token `G2E-R2-VERDICT-H3N7:` followed by a space and exactly one word, PASS or FINDINGS. PASS means every round-1 item is RESOLVED (EV-03 either resolved or the rebuttal accepted) and there are no new BLOCKER/MAJOR issues.
2933:### EV-01 — PARTIAL
2948:### EV-02 — RESOLVED
2956:### EV-03 — RESOLVED
2971:### EV-04 — PARTIAL
2983:### EV-05 — RESOLVED
2991:### EV-06 — PARTIAL
3011:G2E-R2-VERDICT-H3N7: FINDINGS
3014:### EV-01 — PARTIAL
3029:### EV-02 — RESOLVED
3037:### EV-03 — RESOLVED
3052:### EV-04 — PARTIAL
3064:### EV-05 — RESOLVED
3072:### EV-06 — PARTIAL
3092:G2E-R2-VERDICT-H3N7: FINDINGS
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md
15:Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (upstream = HEAD 516f292, nothing committed on top). Scope (new files): `eval_looped.py`, `looped_eval/*.py`, `stage0/*.py`, `tests/test_eval_core.py`. Your earlier reports: /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md and gate2_eval_r2_out.md (final answers near the end of each file). In round 2 you marked EV-02, EV-03 and EV-05 RESOLVED and EV-01, EV-04, EV-06 PARTIAL.
24:1. For EV-01, EV-04 and EV-06: is each residual fixed, correctly and completely? Quote file:line. Mark each RESOLVED, PARTIAL (say exactly what remains) or NOT RESOLVED.
26:3. New BLOCKER/MAJOR issues only. Do not raise new minors or style points; do not re-open items you marked RESOLVED in round 2 unless this round's changes broke them.
28:Format: one block per finding id with status and evidence; then "Regressions" and "New issues" (say "none" if none). Finish with a final line that begins with the token `G2E-R3-VERDICT-B2K5:` followed by a space and exactly one word, PASS or FINDINGS. PASS means EV-01, EV-04 and EV-06 are RESOLVED and there are no new BLOCKER/MAJOR issues.
1847:1. For each of EV-01..EV-06: is the fix present, correct and complete? Quote file:line. Mark each RESOLVED, PARTIAL (say what remains) or NOT RESOLVED. For EV-03, judge the rebuttal on its merits.
1851:Format: one block per finding id with status and evidence; then "Regressions" and "New issues" (say "none" if none). Finish with a final line that begins with the token `G2E-R2-VERDICT-H3N7:` followed by a space and exactly one word, PASS or FINDINGS. PASS means every round-1 item is RESOLVED (EV-03 either resolved or the rebuttal accepted) and there are no new BLOCKER/MAJOR issues.
2106:### EV-01 — PARTIAL
2121:### EV-02 — RESOLVED
2129:### EV-03 — RESOLVED
2144:### EV-04 — PARTIAL
2156:### EV-05 — RESOLVED
2164:### EV-06 — PARTIAL
2184:G2E-R2-VERDICT-H3N7: FINDINGS
2187:### EV-01 — PARTIAL
2202:### EV-02 — RESOLVED
2210:### EV-03 — RESOLVED
2225:### EV-04 — PARTIAL
2237:### EV-05 — RESOLVED
2245:### EV-06 — PARTIAL
2265:G2E-R2-VERDICT-H3N7: FINDINGS
2268:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md:30:Format: one block per finding id with status and evidence; then "Regressions" and "New issues" (say "none" if none). Finish with a final line that begins with the token `G2E-R2-VERDICT-H3N7:` followed by a space and exactly one word, PASS or FINDINGS. PASS means every round-1 item is RESOLVED (EV-03 either resolved or the rebuttal accepted) and there are no new BLOCKER/MAJOR issues.
2271:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md:2933:### EV-01 — PARTIAL
2272:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md:2948:### EV-02 — RESOLVED
2273:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md:2956:### EV-03 — RESOLVED
2274:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md:2971:### EV-04 — PARTIAL
2275:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md:2983:### EV-05 — RESOLVED
2276:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md:2991:### EV-06 — PARTIAL
2278:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md:3014:### EV-01 — PARTIAL
2279:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md:3029:### EV-02 — RESOLVED
2280:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md:3037:### EV-03 — RESOLVED
2281:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md:3052:### EV-04 — PARTIAL
2282:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md:3064:### EV-05 — RESOLVED
2283:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md:3072:### EV-06 — PARTIAL
3420:### EV-01 — PARTIAL
3434:### EV-04 — RESOLVED
3438:### EV-06 — PARTIAL
3466:G2E-R3-VERDICT-B2K5: FINDINGS
3469:### EV-01 — PARTIAL
3483:### EV-04 — RESOLVED
3487:### EV-06 — PARTIAL
3515:G2E-R3-VERDICT-B2K5: FINDINGS

exec
/bin/bash -lc "sed -n '3390,3520p' /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md && sed -n '2910,3100p' /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
641-    89	
642-    90	
643-    91	def check_finite(name, values):
644-    92	    bad = [v for v in values if not math.isfinite(v)]
645-    93	    if bad:
646-    94	        raise ValueError(f'non-finite {name} values {bad[:5]}: unit not recorded')
647-    95	
648-    96	
649-    97	def mean(xs):
650-    98	    return float(np.mean(xs)) if len(xs) else None
651-    99	
652-   100	
653-   101	def parse():
654-   102	    p = argparse.ArgumentParser()
655-   103	    p.add_argument('--ckpt', required=True, help='released ckpt dir or a training run dir')
656-   104	    p.add_argument('--step', type=int, default=None, help='checkpoint step (run dirs only)')
657-   105	    p.add_argument('--weights', choices=['ema', 'raw'], default='ema')
658-   106	    p.add_argument('--tag', default=None, help='override the checkpoint tag used in output paths')
659-   107	    p.add_argument('--datasets', nargs='+', default=['realsr', 'screensr'], choices=sorted(DATASETS))
660-   108	    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
661-   109	    p.add_argument('--n_steps', nargs='+', type=int, default=[1])
662-   110	    p.add_argument('--n_loops', nargs='+', type=int, default=[1])
663-   111	    p.add_argument('--color_fix', nargs='+', default=['adain'], choices=COLOR_FIXES,
664-   112	                   help='adain is the locked protocol (plan 11.4, stage 0 item 1)')
665-   113	    p.add_argument('--out_dir', default='/mnt/sdf/hyunbin/LoopedVOSR/eval')
666-   114	    p.add_argument('--batch_size', type=int, default=8)
667-   115	    p.add_argument('--device', default='cuda')
668-   116	    p.add_argument('--save_images', type=int, default=16, help='save first N outputs per unit (seed 0 only)')

codex
### EV-01 — PARTIAL

Version-2 handling is correct: content hashes and evaluation options—including `batch_size` and `save_images`—are compared at [eval_looped.py:59](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:59)-[66](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:66). Informational paths are excluded from comparison, so symlinked or relocated identical checkpoints are accepted.

The version-1 path remains unsafe. It explicitly removes `save_images` from comparison:

> `keys = [k for k in COMPARED if k != 'save_images']`

at [eval_looped.py:98](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:98)-[101](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:101), then returns done at [eval_looped.py:102](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:102)-[106](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:106).

Consequently, a seed-0 version-1 unit created with `--save_images 0` is accepted when rerun with `--save_images 16`; it is skipped and the requested images remain absent. Printing a note does not make this unverifiable match safe. Version-1 acceptance should require an explicit legacy override or refuse when image requirements cannot be established.

Checkpoint hashes, dataset fingerprints, and batch size remain compared for version 1. Manifest-less summaries require explicit `--accept_legacy` at [eval_looped.py:91](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:91)-[96](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:96).

### EV-04 — RESOLVED

Every negative evaluation seed is rejected at [eval_looped.py:143](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:143)-[144](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:144). Therefore `--nr_extra_seed -1` cannot equal an evaluation seed and correctly disables NIQE/MANIQA through the equality checks at [eval_looped.py:77](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:77) and [155](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:155). Other explicit values must belong to `--seeds` at [eval_looped.py:145](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:145)-[148](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:148).

### EV-06 — PARTIAL

Tolerance validation is correct at [assert_equivalence.py:38](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:38)-[40](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:40), and the helper correctly requires every difference to be finite and within tolerance at [assert_equivalence.py:28](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:28)-[30](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:30).

However, the helper is unusable from `main`: [assert_equivalence.py:65](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:65) assigns the model diagnostics dictionary to the local variable `passes`, shadowing the helper. The call at [assert_equivalence.py:70](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:70) therefore raises:

```text
TypeError: 'dict' object is not callable
```

A mocked one-batch execution reproduced this failure. Thus non-finite differences cannot falsely pass, but neither can any valid comparison produce a verdict.

### Regressions

No round-3 change affects freshly computed pixels or metric values.

Version-2 resume accepts symlinked/relocated identical checkpoint content and rejects changed checkpoint hashes, dataset lists, batch sizes, and image requirements. Manifest-less acceptance remains an explicit unsafe override. The version-1 `save_images` acceptance described under EV-01 is the remaining output-option bypass.

The new `passes` name collision is a round-3 regression that prevents every normal `assert_equivalence.py` execution from completing.

### New issues

#### EV-R3-01 — MAJOR

`assert_equivalence.py` can no longer emit its equivalence artifact or PASS/FAIL verdict because of the `passes` shadowing at [assert_equivalence.py:65](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:65) and subsequent call at [70](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:70).

The claimed suite does pass—`22 passed`—but [test_eval_core.py:371](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_eval_core.py:371)-[379](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_eval_core.py:379) only exercises invalid-tolerance early exits and calls the helper directly; it never runs a valid `main()` path through the final verdict.

G2E-R3-VERDICT-B2K5: FINDINGS
tokens used
49,933
### EV-01 — PARTIAL

Version-2 handling is correct: content hashes and evaluation options—including `batch_size` and `save_images`—are compared at [eval_looped.py:59](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:59)-[66](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:66). Informational paths are excluded from comparison, so symlinked or relocated identical checkpoints are accepted.

The version-1 path remains unsafe. It explicitly removes `save_images` from comparison:

> `keys = [k for k in COMPARED if k != 'save_images']`

at [eval_looped.py:98](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:98)-[101](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:101), then returns done at [eval_looped.py:102](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:102)-[106](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:106).

Consequently, a seed-0 version-1 unit created with `--save_images 0` is accepted when rerun with `--save_images 16`; it is skipped and the requested images remain absent. Printing a note does not make this unverifiable match safe. Version-1 acceptance should require an explicit legacy override or refuse when image requirements cannot be established.

Checkpoint hashes, dataset fingerprints, and batch size remain compared for version 1. Manifest-less summaries require explicit `--accept_legacy` at [eval_looped.py:91](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:91)-[96](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:96).

### EV-04 — RESOLVED

Every negative evaluation seed is rejected at [eval_looped.py:143](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:143)-[144](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:144). Therefore `--nr_extra_seed -1` cannot equal an evaluation seed and correctly disables NIQE/MANIQA through the equality checks at [eval_looped.py:77](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:77) and [155](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:155). Other explicit values must belong to `--seeds` at [eval_looped.py:145](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:145)-[148](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:148).

### EV-06 — PARTIAL

Tolerance validation is correct at [assert_equivalence.py:38](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:38)-[40](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:40), and the helper correctly requires every difference to be finite and within tolerance at [assert_equivalence.py:28](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:28)-[30](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:30).

However, the helper is unusable from `main`: [assert_equivalence.py:65](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:65) assigns the model diagnostics dictionary to the local variable `passes`, shadowing the helper. The call at [assert_equivalence.py:70](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:70) therefore raises:

```text
TypeError: 'dict' object is not callable
```

A mocked one-batch execution reproduced this failure. Thus non-finite differences cannot falsely pass, but neither can any valid comparison produce a verdict.

### Regressions

No round-3 change affects freshly computed pixels or metric values.

Version-2 resume accepts symlinked/relocated identical checkpoint content and rejects changed checkpoint hashes, dataset lists, batch sizes, and image requirements. Manifest-less acceptance remains an explicit unsafe override. The version-1 `save_images` acceptance described under EV-01 is the remaining output-option bypass.

The new `passes` name collision is a round-3 regression that prevents every normal `assert_equivalence.py` execution from completing.

### New issues

#### EV-R3-01 — MAJOR

`assert_equivalence.py` can no longer emit its equivalence artifact or PASS/FAIL verdict because of the `passes` shadowing at [assert_equivalence.py:65](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:65) and subsequent call at [70](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:70).

The claimed suite does pass—`22 passed`—but [test_eval_core.py:371](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_eval_core.py:371)-[379](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_eval_core.py:379) only exercises invalid-tolerance early exits and calls the helper directly; it never runs a valid `main()` path through the final verdict.

G2E-R3-VERDICT-B2K5: FINDINGS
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
?? configs/looped/A_loop_rms.yml

codex
### EV-01 — PARTIAL

The core checkpoint-aliasing fix is present:

- Run tags now use the parent run name at [pipeline.py:70](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/pipeline.py:70).
- Checkpoint/config hashes and evaluation settings enter the manifest at [eval_looped.py:59](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:59).
- Existing manifests are compared before skipping at [eval_looped.py:71](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:71), including effective diagnostics.
- Legacy summaries fail unless explicitly accepted at [eval_looped.py:78](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:78).

It remains incomplete:

- `batch_size` is absent from the compared manifest, even though the summary reports batch-dependent latency and peak memory at [eval_looped.py:189](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:189). Rerunning with another batch size silently skips and returns stale cost measurements.
- `save_images` is also absent. It controls artifacts at [eval_looped.py:173](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:173), so increasing it on a completed unit silently produces no additional images.
- Paths use `abspath`, not `realpath`, at [eval_looped.py:62](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:62). The same checkpoint reached through a symlink fails comparison despite identical hashes.

### EV-02 — RESOLVED

The locked defaults are correctly implemented:

- Seeds default to `0 1 2` and colour fix to AdaIN at [eval_looped.py:108](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:108).
- Stage-0 defaults to AdaIN at [common.py:29](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/common.py:29).
- The upstream cross-check requires an explicit colour fix at [crosscheck_upstream.py:44](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:44).

### EV-03 — RESOLVED

The rebuttal is accepted.

The student’s distillation `VOSR` is built from the student arguments at [train_vosr_distill.py:712](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:712). The released student records `cfg_scale=0.5` and scalar weak strength `0.1` at [args.json:17](/mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/VOSR_0.5B_os/args.json:17) and [args.json:25](/mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/VOSR_0.5B_os/args.json:25). The loss actually uses that scalar weak strength at [vosr.py:109](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:109) and `self.cfg_scale` for the teacher target at [vosr.py:129](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:129). Thus the teacher checkpoint’s independent inference default of `2.0` does not define the target used to train the student.

The diagnostic implements the intended proxy:

- Defaults are `0.5` and the student’s scalar weak strength at [teacher_gap.py:43](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:43).
- `[w,w]` is assigned at [teacher_gap.py:56](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:56), matching the sampler’s list-mean calculation at [vosr.py:344](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:344).
- Guidance is passed into the sampler and both values are recorded at [teacher_gap.py:59](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:59) and [teacher_gap.py:88](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:88).
- The clean-versus-lightly-noised conditional-LQ limitation is accurately disclosed at [teacher_gap.py:17](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:17).

There is no code basis for requiring `2.0` as the default for this loss-headroom question.

### EV-04 — PARTIAL

Normal nonnegative seed selection is fixed: `None` becomes the first requested seed and an explicit nonnegative value outside `--seeds` is rejected at [eval_looped.py:125](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:125).

However, `-1` is not unconditionally disabling. Negative evaluation seeds are not rejected, and metric selection tests only equality at [eval_looped.py:135](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:135). Therefore:

```text
--seeds -1 0 --nr_extra_seed -1
```

computes NIQE/MANIQA for seed `-1`, contradicting the “-1: never” contract at [eval_looped.py:117](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:117).

### EV-05 — RESOLVED

The cross-check now:

- Exits nonzero for an empty folder at [crosscheck_upstream.py:50](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:50).
- Requires a nonempty set of exact matches at [crosscheck_upstream.py:32](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:32).
- Exits according to that verdict at [crosscheck_upstream.py:70](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:70).

### EV-06 — PARTIAL

Metric and diagnostic values are checked before rows are appended at [eval_looped.py:91](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:91), [eval_looped.py:159](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:159), and [eval_looped.py:168](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:168). JSONL, summaries, and stage-0 JSON use `allow_nan=False` at [eval_looped.py:206](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:206) and [common.py:93](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/common.py:93).

Equivalence also requires `n > 0`, and its helper returns infinity for non-finite tensors at [assert_equivalence.py:20](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:20).

One bypass remains: `--tol` accepts arbitrary floats at [assert_equivalence.py:30](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:30). With `--tol inf`, a non-finite tensor produces an error of `inf`, but `inf <= inf` passes the condition at [assert_equivalence.py:62](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:62). This contradicts the helper’s claim that non-finite tensors can never pass.

## Regressions

- No unintended pixel or metric computation change was found when all numerical settings are held explicit. Default invocations intentionally change to three seeds/AdaIN, and teacher-gap defaults intentionally change from effective weak strength `0.15` to `0.1`.
- Fresh summaries with identical manifests resume correctly; the scoped suite passes: `18 passed`.
- Legacy summaries now require `--accept_legacy`, as designed. Previous run-checkpoint outputs also are not automatically found under the changed default tag; they require the old `--tag` plus `--accept_legacy`.
- Relative-versus-absolute checkpoint paths normalize correctly. Symlinked or relocated identical checkpoints fail spuriously because paths themselves are compared. Mtime-only changes do not mismatch; key ordering and ordinary JSON float formatting do not affect comparison.
- The manifest can be bypassed silently through omitted `batch_size` and `save_images`. `--accept_legacy` is not silent because it is explicit and prints a warning.

## New issues

None beyond the incomplete round-1 fixes above.

G2E-R2-VERDICT-H3N7: FINDINGS
tokens used
75,656
### EV-01 — PARTIAL

The core checkpoint-aliasing fix is present:

- Run tags now use the parent run name at [pipeline.py:70](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/pipeline.py:70).
- Checkpoint/config hashes and evaluation settings enter the manifest at [eval_looped.py:59](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:59).
- Existing manifests are compared before skipping at [eval_looped.py:71](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:71), including effective diagnostics.
- Legacy summaries fail unless explicitly accepted at [eval_looped.py:78](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:78).

It remains incomplete:

- `batch_size` is absent from the compared manifest, even though the summary reports batch-dependent latency and peak memory at [eval_looped.py:189](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:189). Rerunning with another batch size silently skips and returns stale cost measurements.
- `save_images` is also absent. It controls artifacts at [eval_looped.py:173](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:173), so increasing it on a completed unit silently produces no additional images.
- Paths use `abspath`, not `realpath`, at [eval_looped.py:62](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:62). The same checkpoint reached through a symlink fails comparison despite identical hashes.

### EV-02 — RESOLVED

The locked defaults are correctly implemented:

- Seeds default to `0 1 2` and colour fix to AdaIN at [eval_looped.py:108](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:108).
- Stage-0 defaults to AdaIN at [common.py:29](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/common.py:29).
- The upstream cross-check requires an explicit colour fix at [crosscheck_upstream.py:44](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:44).

### EV-03 — RESOLVED

The rebuttal is accepted.

The student’s distillation `VOSR` is built from the student arguments at [train_vosr_distill.py:712](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:712). The released student records `cfg_scale=0.5` and scalar weak strength `0.1` at [args.json:17](/mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/VOSR_0.5B_os/args.json:17) and [args.json:25](/mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/VOSR_0.5B_os/args.json:25). The loss actually uses that scalar weak strength at [vosr.py:109](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:109) and `self.cfg_scale` for the teacher target at [vosr.py:129](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:129). Thus the teacher checkpoint’s independent inference default of `2.0` does not define the target used to train the student.

The diagnostic implements the intended proxy:

- Defaults are `0.5` and the student’s scalar weak strength at [teacher_gap.py:43](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:43).
- `[w,w]` is assigned at [teacher_gap.py:56](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:56), matching the sampler’s list-mean calculation at [vosr.py:344](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:344).
- Guidance is passed into the sampler and both values are recorded at [teacher_gap.py:59](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:59) and [teacher_gap.py:88](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:88).
- The clean-versus-lightly-noised conditional-LQ limitation is accurately disclosed at [teacher_gap.py:17](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:17).

There is no code basis for requiring `2.0` as the default for this loss-headroom question.

### EV-04 — PARTIAL

Normal nonnegative seed selection is fixed: `None` becomes the first requested seed and an explicit nonnegative value outside `--seeds` is rejected at [eval_looped.py:125](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:125).

However, `-1` is not unconditionally disabling. Negative evaluation seeds are not rejected, and metric selection tests only equality at [eval_looped.py:135](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:135). Therefore:

```text
--seeds -1 0 --nr_extra_seed -1
```

computes NIQE/MANIQA for seed `-1`, contradicting the “-1: never” contract at [eval_looped.py:117](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:117).

### EV-05 — RESOLVED

The cross-check now:

- Exits nonzero for an empty folder at [crosscheck_upstream.py:50](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:50).
- Requires a nonempty set of exact matches at [crosscheck_upstream.py:32](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:32).
- Exits according to that verdict at [crosscheck_upstream.py:70](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:70).

### EV-06 — PARTIAL

Metric and diagnostic values are checked before rows are appended at [eval_looped.py:91](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:91), [eval_looped.py:159](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:159), and [eval_looped.py:168](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:168). JSONL, summaries, and stage-0 JSON use `allow_nan=False` at [eval_looped.py:206](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:206) and [common.py:93](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/common.py:93).

Equivalence also requires `n > 0`, and its helper returns infinity for non-finite tensors at [assert_equivalence.py:20](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:20).

One bypass remains: `--tol` accepts arbitrary floats at [assert_equivalence.py:30](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:30). With `--tol inf`, a non-finite tensor produces an error of `inf`, but `inf <= inf` passes the condition at [assert_equivalence.py:62](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:62). This contradicts the helper’s claim that non-finite tensors can never pass.

## Regressions

- No unintended pixel or metric computation change was found when all numerical settings are held explicit. Default invocations intentionally change to three seeds/AdaIN, and teacher-gap defaults intentionally change from effective weak strength `0.15` to `0.1`.
- Fresh summaries with identical manifests resume correctly; the scoped suite passes: `18 passed`.
- Legacy summaries now require `--accept_legacy`, as designed. Previous run-checkpoint outputs also are not automatically found under the changed default tag; they require the old `--tag` plus `--accept_legacy`.
- Relative-versus-absolute checkpoint paths normalize correctly. Symlinked or relocated identical checkpoints fail spuriously because paths themselves are compared. Mtime-only changes do not mismatch; key ordering and ordinary JSON float formatting do not affect comparison.
- The manifest can be bypassed silently through omitted `batch_size` and `save_images`. `--accept_legacy` is not silent because it is explicit and prints a warning.

## New issues

None beyond the incomplete round-1 fixes above.

G2E-R2-VERDICT-H3N7: FINDINGS

codex
The targeted edits are small: the version-1 branch now gates on `--accept_legacy`, and the equivalence local has been renamed. I’m now checking whether those fixes preserve all comparisons and whether the added tests exercise the actual write-and-exit verdict rather than substituting it.
exec
/bin/bash -lc "nl -ba eval_looped.py | sed -n '45,125p'; nl -ba stage0/assert_equivalence.py; nl -ba tests/test_eval_core.py | sed -n '290,460p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
    45	    key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)  # hash each file version once
    46	    if key not in _cache:
    47	        h = hashlib.sha256()
    48	        with open(path, 'rb') as f:
    49	            for chunk in iter(lambda: f.read(1 << 24), b''):
    50	                h.update(chunk)
    51	        _cache[key] = h.hexdigest()
    52	    return _cache[key]
    53	
    54	
    55	def pairs_fingerprint(pairs, scale):
    56	    return hashlib.sha256(json.dumps([scale, pairs]).encode()).hexdigest()
    57	
    58	
    59	MANIFEST_VERSION = 2
    60	# Compared before a finished unit is skipped. Content hashes, not paths, identify the checkpoint,
    61	# args.json and pair list (paths are recorded as realpaths for information only). batch_size is
    62	# compared because the summary's latency/peak memory depend on it; save_images because raising
    63	# it on a finished unit would otherwise silently save nothing.
    64	COMPARED = ['weights_sha256', 'args_json_sha256', 'dataset', 'pairs_sha256', 'n_images', 'scale',
    65	            'limit', 'seed', 'n_steps', 'n_loops', 'color_fix', 'metrics', 'diagnostics', 'noise',
    66	            'batch_size', 'save_images']
    67	
    68	
    69	def unit_manifest(a, weight_path, args_json, dataset, pairs, scale, seed, n_steps, n_loops, cf):
    70	    """Everything that determines a unit's recorded numbers and outputs."""
    71	    return {
    72	        'manifest_version': MANIFEST_VERSION,
    73	        'weights': os.path.realpath(weight_path), 'weights_sha256': file_sha256(weight_path),
    74	        'args_json': os.path.realpath(args_json), 'args_json_sha256': file_sha256(args_json),
    75	        'dataset': dataset, 'pairs_sha256': pairs_fingerprint(pairs, scale), 'n_images': len(pairs),
    76	        'scale': scale, 'limit': a.limit, 'seed': seed, 'n_steps': n_steps, 'n_loops': n_loops,
    77	        'color_fix': cf, 'metrics': EVERY_SEED + (FIRST_SEED_ONLY if seed == a.nr_extra_seed else []),
    78	        'diagnostics': bool(a.diagnostics and n_loops > 1), 'noise': NOISE_DOC.strip(),
    79	        'batch_size': a.batch_size, 'save_images': a.save_images if seed == 0 else 0,
    80	    }
    81	
    82	
    83	def unit_done(out_base, name, manifest, accept_legacy=False):
    84	    """False if not finished; True if finished with this manifest; raises on any mismatch."""
    85	    path = os.path.join(out_base, name + '.summary.json')
    86	    if not os.path.isfile(path):
    87	        return False
    88	    with open(path) as f:
    89	        summary = json.load(f)
    90	    old = summary.get('manifest')
    91	    if old is None:
    92	        if not accept_legacy:
    93	            raise SystemExit(f'{path}: finished unit is legacy (no manifest); pass --accept_legacy '
    94	                             f'to skip it, or use another --tag/--out_dir')
    95	        print(f'skip legacy unit (no manifest): {path}')
    96	        return True
    97	    keys = COMPARED
    98	    if 'manifest_version' not in old:  # version 1 (2026-12-11 ~20:25-20:45): no batch/save keys
    99	        if not accept_legacy:
   100	            raise SystemExit(f'{path}: finished unit has a version-1 manifest (save_images not '
   101	                             f'recorded); pass --accept_legacy to skip it, or use another --tag/--out_dir')
   102	        old = dict(old, batch_size=summary.get('batch_size'))
   103	        keys = [k for k in COMPARED if k != 'save_images']
   104	        print(f'skip version-1 unit (--accept_legacy; save_images not compared): {path}')
   105	    diff = [k for k in keys if old.get(k) != manifest.get(k)]
   106	    if diff:
   107	        raise SystemExit(f'{path}: finished unit has a different manifest for {diff}; '
   108	                         f'use another --tag/--out_dir (nothing was skipped or overwritten)')
   109	    return True
   110	
   111	
   112	def check_finite(name, values):
   113	    bad = [v for v in values if not math.isfinite(v)]
   114	    if bad:
   115	        raise ValueError(f'non-finite {name} values {bad[:5]}: unit not recorded')
   116	
   117	
   118	def mean(xs):
   119	    return float(np.mean(xs)) if len(xs) else None
   120	
   121	
   122	def parse():
   123	    p = argparse.ArgumentParser()
   124	    p.add_argument('--ckpt', required=True, help='released ckpt dir or a training run dir')
   125	    p.add_argument('--step', type=int, default=None, help='checkpoint step (run dirs only)')
     1	"""A looped model loaded from the released student (only loop_fuse.* missing, zero-initialised)
     2	must give the same output as the un-looped model for every n_loops, on real inputs.
     3	
     4	Loads the student twice: plain (strict), and with loop_fuse=True (strict except exactly the two
     5	loop_fuse keys, which keep their zero init). Compares the one-step latent for n_loops in
     6	{1,2,4,8} with the plain model's, and also each pass's hidden state with the plain pass.
     7	Exits non-zero on any mismatch above --tol (default 0: bit-exact).
     8	
     9	  CUDA_VISIBLE_DEVICES=6 python stage0/assert_equivalence.py --data realsr:16
    10	"""
    11	import math
    12	import sys
    13	
    14	import torch
    15	from safetensors.torch import load_file
    16	
    17	from common import base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs, write_json
    18	from looped_eval.pipeline import LightningDiT, model_kwargs
    19	
    20	
    21	def max_abs_diff(a, b):
    22	    """max |a - b|, or inf if either tensor has a non-finite value (so NaN can never pass)."""
    23	    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
    24	        return float('inf')
    25	    return float((a - b).abs().max())
    26	
    27	
    28	def passes(diffs, tol):
    29	    """Every difference finite and within tol (a non-finite difference fails for any tol)."""
    30	    return all(math.isfinite(d) and d <= tol for d in diffs)
    31	
    32	
    33	def main():
    34	    p = base_parser('/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/assert_equivalence.json')
    35	    p.add_argument('--loops', type=int, nargs='+', default=[1, 2, 4, 8])
    36	    p.add_argument('--tol', type=float, default=0.0)
    37	    p.set_defaults(data=['realsr:16'])
    38	    a = p.parse_args()
    39	    if not (math.isfinite(a.tol) and a.tol >= 0):
    40	        p.error(f'--tol must be finite and >= 0, got {a.tol}')
    41	    w, j, tag = resolve_checkpoint(a.ckpt)
    42	    pipe = Pipeline(w, j, a.device)  # plain student (strict load)
    43	    assert not pipe.model.has_loop_fuse
    44	    sd = load_file(w)
    45	    # Looped model from released weights: only loop_fuse.* may be missing (kept at zero init).
    46	    looped = LightningDiT(**model_kwargs(pipe.args, loop_fuse=True))
    47	    res = looped.load_state_dict(sd, strict=False)
    48	    assert sorted(res.missing_keys) == ['loop_fuse.bias', 'loop_fuse.weight'], res.missing_keys
    49	    assert not res.unexpected_keys, res.unexpected_keys
    50	    assert float(looped.loop_fuse.weight.abs().max()) == 0 and float(looped.loop_fuse.bias.abs().max()) == 0
    51	    looped = looped.to(a.device).eval()
    52	    looped.forward = looped.forward_flexible
    53	    worst = {L: 0.0 for L in a.loops}
    54	    worst_hidden = {L: 0.0 for L in a.loops}
    55	    n = 0
    56	    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
    57	        _, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
    58	        B = lq_latent.shape[0]
    59	        inp = torch.cat([lq_latent, noise], 1)
    60	        t, r = torch.ones(B, device=a.device), torch.zeros(B, device=a.device)
    61	        with torch.no_grad():
    62	            ref = pipe.model(inp, t, r, z_fea)
    63	            ref_h = pipe.model(inp, t, r, z_fea, return_passes=True)[1]['hidden'][0]
    64	            for L in a.loops:
    65	                out, per_pass = looped(inp, t, r, z_fea, n_loops=L, return_passes=True)
    66	                worst[L] = max(worst[L], max_abs_diff(out, ref))
    67	                worst_hidden[L] = max(worst_hidden[L], max(max_abs_diff(h, ref_h) for h in per_pass['hidden']))
    68	        n += B
    69	        print(ds, idx[-1] + 1, worst, flush=True)
    70	    ok = passes(list(worst.values()) + list(worst_hidden.values()), a.tol) and n > 0
    71	    fin = lambda d: {L: (v if v != float('inf') else 'non-finite') for L, v in d.items()}  # noqa: E731
    72	    write_json(a.out, {'tag': tag, 'n_images': n, 'data': a.data, 'tol': a.tol, 'pass': ok,
    73	                       'max_abs_out_diff': fin(worst), 'max_abs_hidden_diff_any_pass': fin(worst_hidden)})
    74	    print('EQUIVALENCE', 'PASS' if ok else 'FAIL')
    75	    sys.exit(0 if ok else 1)
    76	
    77	
    78	if __name__ == '__main__':
    79	    main()
   290	
   291	
   292	def test_nr_metric_seed_selection(tmp_path, monkeypatch):
   293	    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
   294	    base = [x for x in argv]
   295	    i = base.index('--seeds')
   296	    base[i + 1:i + 3] = ['1', '2']  # seeds 1 2
   297	    with pytest.raises(SystemExit):  # explicit NR seed not among --seeds
   298	        _run(E, monkeypatch, base + ['--nr_extra_seed', '0'])
   299	    _run(E, monkeypatch, base)  # default: first requested seed
   300	    out = tmp_path / 'out' / 'ck_ema' / 'toy'
   301	    m1 = json.loads((out / 'seed1_steps1_loops1_nofix.summary.json').read_text())['metrics']
   302	    m2 = json.loads((out / 'seed2_steps1_loops1_nofix.summary.json').read_text())['metrics']
   303	    assert 'niqe' in m1 and 'maniqa' in m1 and 'niqe' not in m2 and 'maniqa' not in m2
   304	
   305	
   306	def test_default_protocol(monkeypatch):
   307	    import eval_looped as E
   308	    monkeypatch.setattr(sys, 'argv', ['eval_looped.py', '--ckpt', 'x'])
   309	    a = E.parse()
   310	    assert a.color_fix == ['adain'] and a.seeds == [0, 1, 2] and a.nr_extra_seed == 0
   311	
   312	
   313	def test_crosscheck_verdict():
   314	    sys.path.insert(0, os.path.join(ROOT, 'stage0'))
   315	    import crosscheck_upstream as X
   316	    a = np.zeros((4, 4, 3), np.uint8)
   317	    b = a.copy()
   318	    b[0, 0, 0] = 1
   319	    assert X.image_diff(a, a)[0] == 0 and X.image_diff(a, b)[0] == 1
   320	    assert X.verdict([0, 0]) and not X.verdict([0, 1]) and not X.verdict([])
   321	
   322	
   323	def test_equivalence_diff_rejects_nan():
   324	    sys.path.insert(0, os.path.join(ROOT, 'stage0'))
   325	    import assert_equivalence as AE
   326	    x = torch.zeros(3)
   327	    assert AE.max_abs_diff(x, x) == 0.0
   328	    assert AE.max_abs_diff(torch.tensor([0., float('nan'), 0.]), x) == float('inf')
   329	    assert max(0.0, AE.max_abs_diff(x, torch.tensor([float('inf'), 0., 0.]))) > 0
   330	
   331	
   332	def test_manifest_content_not_path_and_cost_options(tmp_path, monkeypatch):
   333	    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
   334	    _run(E, monkeypatch, argv)
   335	    # same content through a symlinked checkpoint dir: accepted (skipped)
   336	    os.symlink(tmp_path / 'ck', tmp_path / 'ck_link')
   337	    i = argv.index('--ckpt')
   338	    linked = argv[:i + 1] + [str(tmp_path / 'ck_link')] + argv[i + 2:] + ['--tag', 'ck_ema']
   339	    _run(E, monkeypatch, linked)
   340	    assert fake.calls == 4
   341	    with pytest.raises(SystemExit, match='batch_size'):
   342	        _run(E, monkeypatch, argv + ['--batch_size', '3'])
   343	    with pytest.raises(SystemExit, match='save_images'):  # seed-0 unit
   344	        _run(E, monkeypatch, argv + ['--save_images', '2'])
   345	    assert fake.calls == 4
   346	
   347	
   348	def test_version1_manifest_needs_accept_legacy(tmp_path, monkeypatch):
   349	    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
   350	    _run(E, monkeypatch, argv)
   351	    out = tmp_path / 'out' / 'ck_ema' / 'toy'
   352	    for f in out.glob('*.summary.json'):  # rewrite as a round-1 (version 1) manifest
   353	        d = json.loads(f.read_text())
   354	        for k in ('manifest_version', 'batch_size', 'save_images'):
   355	            d['manifest'].pop(k)
   356	        f.write_text(json.dumps(d))
   357	    with pytest.raises(SystemExit, match='version-1'):  # never skipped without the flag
   358	        _run(E, monkeypatch, argv)
   359	    _run(E, monkeypatch, argv + ['--accept_legacy'])
   360	    assert fake.calls == 4
   361	    with pytest.raises(SystemExit, match='batch_size'):  # still compared, from the summary
   362	        _run(E, monkeypatch, argv + ['--accept_legacy', '--batch_size', '3'])
   363	
   364	
   365	def test_negative_seed_rejected(monkeypatch):
   366	    import eval_looped as E
   367	    monkeypatch.setattr(sys, 'argv', ['eval_looped.py', '--ckpt', 'x', '--seeds', '-1', '0',
   368	                                      '--nr_extra_seed', '-1'])
   369	    with pytest.raises(SystemExit):
   370	        E.parse()
   371	
   372	
   373	def test_equivalence_tolerance_rules(monkeypatch):
   374	    sys.path.insert(0, os.path.join(ROOT, 'stage0'))
   375	    import assert_equivalence as AE
   376	    for tol in ('inf', 'nan', '-1'):
   377	        monkeypatch.setattr(sys, 'argv', ['assert_equivalence.py', '--tol', tol])
   378	        with pytest.raises(SystemExit):
   379	            AE.main()  # rejected at parse time, before any model is loaded
   380	    assert AE.passes([0.0, 0.0], 0.0) and not AE.passes([0.0, 1e-6], 0.0)
   381	    assert not AE.passes([float('inf')], 1e30) and not AE.passes([float('nan')], 1e30)
   382	
   383	
   384	# --------------------------------------------------------------------------- script mains
   385	
   386	def _equivalence_setup(monkeypatch, tmp_path, perturb):
   387	    """Drive stage0/assert_equivalence.main on a tiny CPU model (pipeline loading mocked)."""
   388	    sys.path.insert(0, os.path.join(ROOT, 'stage0'))
   389	    import assert_equivalence as AE
   390	    a = _tiny_args()
   391	    a.resolution, a.enc_dim = 64, 16  # 8x8 latent
   392	    torch.manual_seed(0)
   393	    plain = P.LightningDiT(**P.model_kwargs(a))
   394	    for prm in plain.final_layer.parameters():  # zero-init head would make every output 0
   395	        torch.nn.init.normal_(prm, std=0.1)
   396	    plain.eval()
   397	    plain.forward = plain.forward_flexible
   398	    plain.has_loop_fuse = False
   399	    sd = {k: v.clone() for k, v in plain.state_dict().items()}
   400	    if perturb:
   401	        k = sorted(k for k in sd if k.startswith('blocks.1.') and k.endswith('weight'))[0]
   402	        sd[k] += 0.05  # the 'released' weights differ from the reference model
   403	    g = torch.Generator().manual_seed(1)
   404	    lq, noise = torch.randn(2, 4, 8, 8, generator=g), torch.randn(2, 4, 8, 8, generator=g)
   405	    z = [torch.randn(2, 16, 16, generator=g)]
   406	    monkeypatch.setattr(AE, 'resolve_checkpoint', lambda ck: ('w', 'j', 'tiny'))
   407	    monkeypatch.setattr(AE, 'Pipeline', lambda *x, **k: argparse.Namespace(model=plain, args=a))
   408	    monkeypatch.setattr(AE, 'load_file', lambda w: sd)
   409	    monkeypatch.setattr(AE, 'iter_data', lambda specs, bs: iter([('toy', [0, 1], [None, None], 1)]))
   410	    monkeypatch.setattr(AE, 'onestep_inputs', lambda *x: (None, lq, z, noise))
   411	    out = tmp_path / 'eq.json'
   412	    monkeypatch.setattr(sys, 'argv', ['assert_equivalence.py', '--device', 'cpu', '--loops', '1', '2', '4',
   413	                                      '--out', str(out)])
   414	    return AE, out
   415	
   416	
   417	def test_assert_equivalence_main_pass(monkeypatch, tmp_path):
   418	    AE, out = _equivalence_setup(monkeypatch, tmp_path, perturb=False)
   419	    with torch._dynamo.config.patch(disable=True), pytest.raises(SystemExit) as e:  # no compile on CPU
   420	        AE.main()
   421	    assert e.value.code == 0
   422	    r = json.loads(out.read_text())
   423	    assert r['pass'] is True and r['n_images'] == 2
   424	    assert all(v == 0.0 for v in r['max_abs_out_diff'].values())
   425	
   426	
   427	def test_assert_equivalence_main_fail(monkeypatch, tmp_path):
   428	    AE, out = _equivalence_setup(monkeypatch, tmp_path, perturb=True)
   429	    with torch._dynamo.config.patch(disable=True), pytest.raises(SystemExit) as e:
   430	        AE.main()
   431	    assert e.value.code == 1
   432	    r = json.loads(out.read_text())
   433	    assert r['pass'] is False and all(v > 0 for v in r['max_abs_out_diff'].values())
   434	
   435	
   436	@pytest.mark.parametrize('script', ['eval_looped.py', 'stage0/assert_equivalence.py', 'stage0/block_probe.py',
   437	                                    'stage0/repeat_skip.py', 'stage0/teacher_gap.py',
   438	                                    'stage0/crosscheck_upstream.py', 'stage0/repro_variants.py'])
   439	def test_script_help_runs(script):
   440	    import subprocess
   441	    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', TORCHDYNAMO_DISABLE='1')
   442	    r = subprocess.run([sys.executable, script, '--help'], cwd=ROOT, env=env, capture_output=True,
   443	                       text=True, timeout=300)
   444	    assert r.returncode == 0 and 'usage' in r.stdout, r.stderr[-2000:]

exec
/bin/bash -lc 'for f in stage0/common.py stage0/block_probe.py stage0/repeat_skip.py stage0/teacher_gap.py stage0/crosscheck_upstream.py stage0/repro_variants.py looped_eval/summarize.py; do echo "===== $f ====="; nl -ba "$f"; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
===== stage0/common.py =====
     1	"""Shared helpers for the stage 0 diagnostics (no training).
     2	
     3	Data: by default the first 200 pairs of satext_lv2 plus all of realsr, seed 0, with the same
     4	per-image noise as eval_looped.py. Every script writes one JSON to --out.
     5	"""
     6	import argparse
     7	import json
     8	import os
     9	import sys
    10	
    11	import numpy as np
    12	import torch
    13	from PIL import Image
    14	
    15	sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    16	from looped_eval.pipeline import Pipeline, resolve_checkpoint, to_uint8, color_fix  # noqa: E402,F401
    17	from looped_eval.data import dataset_pairs  # noqa: E402
    18	from looped_eval.noise import batch_noise  # noqa: E402
    19	
    20	DEFAULT_DATA = ['satext_lv2:200', 'realsr']
    21	
    22	
    23	def base_parser(out_default):
    24	    p = argparse.ArgumentParser()
    25	    p.add_argument('--ckpt', default='preset/ckpts/VOSR_0.5B_os')
    26	    p.add_argument('--data', nargs='+', default=DEFAULT_DATA, help='name or name:first_n')
    27	    p.add_argument('--seed', type=int, default=0)
    28	    p.add_argument('--batch_size', type=int, default=8)
    29	    p.add_argument('--color_fix', default='adain')  # locked protocol
    30	    p.add_argument('--device', default='cuda')
    31	    p.add_argument('--out', default=out_default)
    32	    return p
    33	
    34	
    35	def iter_data(specs, batch_size):
    36	    """Yields (dataset, indices, pairs_batch, scale)."""
    37	    for spec in specs:
    38	        name, _, n = spec.partition(':')
    39	        pairs, scale = dataset_pairs(name)
    40	        if n:
    41	            pairs = pairs[:int(n)]
    42	        for b0 in range(0, len(pairs), batch_size):
    43	            batch = pairs[b0:b0 + batch_size]
    44	            yield name, list(range(b0, b0 + len(batch))), batch, scale
    45	
    46	
    47	@torch.no_grad()
    48	def hq_latent(pipe, hq_paths):
    49	    """Ground-truth latent: HQ image through the same VAE encode (posterior mode, scaled)."""
    50	    from looped_eval.pipeline import encode_dispatch
    51	    from torchvision import transforms
    52	    hq = torch.stack([transforms.ToTensor()(Image.open(p).convert('RGB')) for p in hq_paths])
    53	    hq = hq.to(pipe.device) * 2.0 - 1.0
    54	    return encode_dispatch(pipe.vae, hq, pipe.args, pipe.device)[0]
    55	
    56	
    57	def load_hq_u8(paths):
    58	    return [np.asarray(Image.open(p).convert('RGB')) for p in paths]
    59	
    60	
    61	@torch.no_grad()
    62	def prelude(model, x, t, r, z):
    63	    """Everything forward_flexible does before the block stack (512x512 input -> stored RoPE)."""
    64	    assert x.shape[-1] // model.patch_size == model.x_embedder.img_size[0] // model.patch_size
    65	    x0 = model.x_embedder(x)
    66	    te = model.t_embedder(t)
    67	    re = model.r_embedder(r) * (t - r).unsqueeze(-1) if model.r_embedder is not None else 0
    68	    c = te + re
    69	    c0 = model.t_block(c)
    70	    if model.z_dims is not None and z is not None:
    71	        z = model.mlp_ca(model.layer_norm(z[0]))
    72	    return x0, c0, c, z
    73	
    74	
    75	@torch.no_grad()
    76	def head(model, h, c):
    77	    return model.unpatchify(model.final_layer(h, c))
    78	
    79	
    80	def rel(a, b):
    81	    """Per-sample ||a - b|| / ||b||."""
    82	    a, b = a.float().flatten(1), b.float().flatten(1)
    83	    return ((a - b).norm(dim=1) / b.norm(dim=1).clamp_min(1e-12)).cpu().numpy()
    84	
    85	
    86	def onestep_inputs(pipe, batch, idx, scale, seed):
    87	    inputs = pipe.load_inputs([p[1] for p in batch], scale)
    88	    lq_latent, z_fea = pipe.encode(inputs)
    89	    noise = batch_noise(seed, idx, lq_latent.shape[1:], pipe.device)
    90	    return inputs, lq_latent, z_fea, noise
    91	
    92	
    93	def write_json(path, obj):
    94	    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    95	    tmp = path + '.tmp'
    96	    with open(tmp, 'w') as f:
    97	        json.dump(obj, f, indent=1, allow_nan=False)
    98	    os.replace(tmp, path)
    99	    print('wrote', path)
===== stage0/block_probe.py =====
     1	"""Stage 0 item 3: block probe of the released one-step student (no training).
     2	
     3	For each of the `depth` blocks, apply final_layer + unpatchify to the hidden state after that block,
     4	form the HQ latent estimate z_hat_i = noise - u_i (one step, t=1 -> r=0), and report per block:
     5	  rel_to_final_i = ||z_hat_i - z_hat_final|| / ||z_hat_final||
     6	  rel_to_gt_i    = ||z_hat_i - z_gt|| / ||z_gt||     (z_gt = VAE posterior-mode latent of HQ)
     7	and, for the first --decode_n images of each dataset, decoded PSNR(Y, ycbcr)/LPIPS vs HQ after
     8	the colour fix. The last block's estimate is checked against the shared sampler's output.
     9	
    10	  CUDA_VISIBLE_DEVICES=6 python stage0/block_probe.py --out /mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/block_probe.json
    11	"""
    12	import numpy as np
    13	import torch
    14	
    15	from common import (base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs, prelude,
    16	                    head, rel, hq_latent, load_hq_u8, to_uint8, color_fix, write_json)
    17	
    18	
    19	def main():
    20	    p = base_parser('/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/block_probe.json')
    21	    p.add_argument('--decode_n', type=int, default=16)
    22	    a = p.parse_args()
    23	    w, j, tag = resolve_checkpoint(a.ckpt)
    24	    pipe = Pipeline(w, j, a.device)
    25	    from looped_eval.metrics import Metrics
    26	    metrics = Metrics(['psnr_y', 'lpips'], a.device)
    27	    m = pipe.model
    28	    acc = {}
    29	    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
    30	        r = acc.setdefault(ds, {'to_final': [], 'to_gt': [], 'dec_psnr_y': [], 'dec_lpips': [],
    31	                                'final_vs_sampler_max_abs': 0.0})
    32	        inputs, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
    33	        B = lq_latent.shape[0]
    34	        t, rr = torch.ones(B, device=a.device), torch.zeros(B, device=a.device)
    35	        with torch.no_grad():
    36	            x0, c0, c, z = prelude(m, torch.cat([lq_latent, noise], 1), t, rr, z_fea)
    37	            x, est = x0, []
    38	            for blk in m.blocks:
    39	                x = blk(x, c0, z, m.feat_rope)
    40	                est.append(noise - head(m, x, c))
    41	            ref, _ = pipe.sample(lq_latent, z_fea, noise, 1, 1)
    42	            zgt = hq_latent(pipe, [q[2] for q in batch])
    43	        r['final_vs_sampler_max_abs'] = max(r['final_vs_sampler_max_abs'],
    44	                                            float((est[-1] - ref).abs().max()))
    45	        r['to_final'].append(np.stack([rel(e, est[-1]) for e in est], 1))  # (B, depth)
    46	        r['to_gt'].append(np.stack([rel(e, zgt) for e in est], 1))
    47	        dec = [k for k, i in enumerate(idx) if i < a.decode_n]
    48	        if dec:
    49	            hq = load_hq_u8([batch[k][2] for k in dec])
    50	            ps, lp = [], []
    51	            for e in est:
    52	                outs = to_uint8(pipe.decode(e[dec]))
    53	                fixed = [color_fix(o, inputs[k], a.color_fix) for o, k in zip(outs, dec)]
    54	                s = metrics(fixed, hq)
    55	                ps.append(s['psnr_y'])
    56	                lp.append(s['lpips'])
    57	            r['dec_psnr_y'].append(np.array(ps).T)  # (n_dec, depth)
    58	            r['dec_lpips'].append(np.array(lp).T)
    59	        print(ds, idx[-1] + 1, flush=True)
    60	    out = {'tag': tag, 'seed': a.seed, 'color_fix': a.color_fix, 'data': a.data, 'per_dataset': {}}
    61	    for ds, r in acc.items():
    62	        out['per_dataset'][ds] = {
    63	            'n_images': int(sum(x.shape[0] for x in r['to_final'])),
    64	            'final_vs_sampler_max_abs': r['final_vs_sampler_max_abs'],
    65	            'rel_to_final_per_block': np.concatenate(r['to_final']).mean(0).tolist(),
    66	            'rel_to_gt_per_block': np.concatenate(r['to_gt']).mean(0).tolist(),
    67	            'decoded_n': int(sum(x.shape[0] for x in r['dec_psnr_y'])),
    68	            'decoded_psnr_y_per_block': np.concatenate(r['dec_psnr_y']).mean(0).tolist(),
    69	            'decoded_lpips_per_block': np.concatenate(r['dec_lpips']).mean(0).tolist(),
    70	        }
    71	    write_json(a.out, out)
    72	
    73	
    74	if __name__ == '__main__':
    75	    main()
===== stage0/repeat_skip.py =====
     1	"""Stage 0 item 4: repeat or skip a block span of the released student with no training.
     2	
     3	Variants of the block order (default span 8..19 inclusive):
     4	  normal: 0..27      repeat: 0..19, 8..19, 20..27      skip: 0..7, 20..27
     5	For each variant: latent change vs normal (||z - z_normal|| / ||z_normal||), latent distance to the
     6	ground-truth HQ latent, and decoded metrics vs HQ after the colour fix (PSNR/SSIM Y and RGB,
     7	LPIPS, DISTS, MUSIQ).
     8	
     9	  CUDA_VISIBLE_DEVICES=6 python stage0/repeat_skip.py --out /mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/repeat_skip.json
    10	"""
    11	import numpy as np
    12	import torch
    13	
    14	from common import (base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs, prelude,
    15	                    head, rel, hq_latent, load_hq_u8, to_uint8, color_fix, write_json)
    16	
    17	METRICS = ['psnr_y', 'psnr_rgb', 'ssim_y', 'ssim_rgb', 'lpips', 'dists', 'musiq']
    18	
    19	
    20	def orders(depth, lo, hi):
    21	    span = list(range(lo, hi + 1))
    22	    return {
    23	        'normal': list(range(depth)),
    24	        'repeat': list(range(hi + 1)) + span + list(range(hi + 1, depth)),
    25	        'skip': list(range(lo)) + list(range(hi + 1, depth)),
    26	    }
    27	
    28	
    29	def main():
    30	    p = base_parser('/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/repeat_skip.json')
    31	    p.add_argument('--span', type=int, nargs=2, default=[8, 19])
    32	    a = p.parse_args()
    33	    w, j, tag = resolve_checkpoint(a.ckpt)
    34	    pipe = Pipeline(w, j, a.device)
    35	    from looped_eval.metrics import Metrics
    36	    metrics = Metrics(METRICS, a.device)
    37	    m = pipe.model
    38	    ords = orders(len(m.blocks), *a.span)
    39	    acc = {}
    40	    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
    41	        inputs, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
    42	        B = lq_latent.shape[0]
    43	        t, rr = torch.ones(B, device=a.device), torch.zeros(B, device=a.device)
    44	        hq = load_hq_u8([q[2] for q in batch])
    45	        with torch.no_grad():
    46	            x0, c0, c, z = prelude(m, torch.cat([lq_latent, noise], 1), t, rr, z_fea)
    47	            zgt = hq_latent(pipe, [q[2] for q in batch])
    48	            est = {}
    49	            for name, order in ords.items():
    50	                x = x0
    51	                for i in order:
    52	                    x = m.blocks[i](x, c0, z, m.feat_rope)
    53	                est[name] = noise - head(m, x, c)
    54	        for name, e in est.items():
    55	            r = acc.setdefault(ds, {}).setdefault(name, {'rel_to_normal': [], 'rel_to_gt': [],
    56	                                                          **{k: [] for k in METRICS}})
    57	            r['rel_to_normal'].append(rel(e, est['normal']))
    58	            r['rel_to_gt'].append(rel(e, zgt))
    59	            outs = to_uint8(pipe.decode(e))
    60	            fixed = [color_fix(o, inp, a.color_fix) for o, inp in zip(outs, inputs)]
    61	            s = metrics(fixed, hq)
    62	            for k in METRICS:
    63	                r[k].extend(s[k])
    64	        print(ds, idx[-1] + 1, flush=True)
    65	    out = {'tag': tag, 'seed': a.seed, 'color_fix': a.color_fix, 'data': a.data, 'span': a.span,
    66	           'orders': ords, 'per_dataset': {
    67	               ds: {name: {k: float(np.mean(np.concatenate(v) if k.startswith('rel') else v))
    68	                           for k, v in r.items()} for name, r in d.items()}
    69	               for ds, d in acc.items()}}
    70	    write_json(a.out, out)
    71	
    72	
    73	if __name__ == '__main__':
    74	    main()
===== stage0/teacher_gap.py =====
     1	"""Stage 0 item 5: teacher (VOSR_0.5B_ms, multi-step CFG) vs one-step student from the same noise/LQ.
     2	
     3	Teacher sampling is the shared VOSR.sample_multistep_fm, as inference_vosr.py calls it, with the
     4	teacher built with auxiliary_time_cond=False (as inference_vosr.py does).
     5	
     6	Which teacher: the one the student was distilled toward, because the gap is meant to measure loss
     7	set B's headroom. The released distillation target (vosr.py _teacher_target with
     8	_prepare_cfg_conditions_distill) uses the STUDENT's config: guidance omega = student cfg_scale (0.5)
     9	and weak-condition strength = student weak_cond_strength_aelq (0.1). Defaults here follow that:
    10	--cfg_scale 0.5 and --weak_strength = the student's weak_cond_strength_aelq.
    11	Differences from the released code, for the record:
    12	  * inference_vosr.py's own effective cfg_scale is 2.0 (CLI default; teacher args.json also 2.0);
    13	    the README's benchmark presets are -0.5 (RealSR) and 0.5 (ScreenSR). Sensitivity pass:
    14	    --cfg_scale 2.0 and --cfg_scale -0.5 (output file names carry cfg and weak strength).
    15	  * sample_multistep_fm ignores --weak_cond_strength_aelq and uses the mean of
    16	    weak_cond_strength_aelq_list = 0.15; --weak_strength W sets that list to [W, W], i.e. a fixed W.
    17	  * The distillation target's conditional branch sees a lightly noised LQ latent (lq_noised);
    18	    sample_multistep_fm's sees the clean LQ latent. Not changed here (shared sampler).
    19	The guidance scale and weak strength used are recorded in the output JSON.
    20	Reports, per dataset: metrics vs HQ for teacher and student, and teacher-student distance
    21	(latent relative L2, PSNR-Y and LPIPS between the two decoded+colour-fixed outputs).
    22	
    23	  CUDA_VISIBLE_DEVICES=6 python stage0/teacher_gap.py            # cfg 0.5, weak = student's (0.1)
    24	  CUDA_VISIBLE_DEVICES=6 python stage0/teacher_gap.py --cfg_scale 2.0
    25	"""
    26	import argparse
    27	
    28	import numpy as np
    29	import torch
    30	from safetensors.torch import load_file
    31	
    32	from common import (base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs, rel,
    33	                    load_hq_u8, to_uint8, color_fix, write_json)
    34	from looped_eval.pipeline import build_model, load_run_args, VOSR
    35	
    36	METRICS = ['psnr_y', 'psnr_rgb', 'ssim_y', 'ssim_rgb', 'lpips', 'dists', 'musiq']
    37	
    38	
    39	def main():
    40	    p = base_parser(None)
    41	    p.add_argument('--teacher', default='preset/ckpts/VOSR_0.5B_ms')
    42	    p.add_argument('--teacher_steps', type=int, default=25)
    43	    p.add_argument('--cfg_scale', type=float, default=0.5)
    44	    p.add_argument('--weak_strength', type=float, default=None,
    45	                   help="default: the student's weak_cond_strength_aelq (distillation target)")
    46	    a = p.parse_args()
    47	    w, j, tag = resolve_checkpoint(a.ckpt)
    48	    pipe = Pipeline(w, j, a.device)
    49	    if a.weak_strength is None:
    50	        a.weak_strength = float(pipe.args.weak_cond_strength_aelq)
    51	    if a.out is None:
    52	        a.out = (f'/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/'
    53	                 f'teacher_gap_cfg{a.cfg_scale:g}_weak{a.weak_strength:g}.json')
    54	    tw, tj, ttag = resolve_checkpoint(a.teacher)
    55	    targs = load_run_args(tj)
    56	    targs.weak_cond_strength_aelq_list = [a.weak_strength, a.weak_strength]  # sampler uses their mean
    57	    teacher = build_model(targs, load_file(tw), auxiliary_time_cond=False).to(a.device).eval()
    58	    teacher.forward = teacher.forward_flexible
    59	    tvosr = VOSR(time_dist=targs.time_dist, cfg_ratio=targs.cfg_ratio, cfg_scale=a.cfg_scale,
    60	                 interp_type=targs.interp_type, accelerator=argparse.Namespace(device=torch.device(a.device)),
    61	                 t_start=getattr(targs, 't_start', 0.0), t_end=getattr(targs, 't_end', 1.0), args=targs)
    62	    from looped_eval.metrics import Metrics
    63	    metrics = Metrics(METRICS, a.device)
    64	    acc = {}
    65	    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
    66	        inputs, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
    67	        hq = load_hq_u8([q[2] for q in batch])
    68	        with torch.no_grad():
    69	            zs, _ = pipe.sample(lq_latent, z_fea, noise, 1, 1)
    70	            zt = tvosr.sample_multistep_fm(teacher, lq_latent, venc_fea=z_fea,
    71	                                           n_steps=a.teacher_steps, noise=noise)
    72	        imgs = {}
    73	        for name, zz in (('student', zs), ('teacher', zt)):
    74	            outs = to_uint8(pipe.decode(zz))
    75	            imgs[name] = [color_fix(o, inp, a.color_fix) for o, inp in zip(outs, inputs)]
    76	        r = acc.setdefault(ds, {'student': {k: [] for k in METRICS}, 'teacher': {k: [] for k in METRICS},
    77	                                'latent_rel_student_to_teacher': [], 'psnr_y_student_vs_teacher': [],
    78	                                'lpips_student_vs_teacher': []})
    79	        for name in ('student', 'teacher'):
    80	            s = metrics(imgs[name], hq)
    81	            for k in METRICS:
    82	                r[name][k].extend(s[k])
    83	        st = metrics(imgs['student'], imgs['teacher'], ['psnr_y', 'lpips'])
    84	        r['psnr_y_student_vs_teacher'].extend(st['psnr_y'])
    85	        r['lpips_student_vs_teacher'].extend(st['lpips'])
    86	        r['latent_rel_student_to_teacher'].extend(rel(zs, zt).tolist())
    87	        print(ds, idx[-1] + 1, flush=True)
    88	    out = {'student': tag, 'teacher': ttag, 'teacher_steps': a.teacher_steps, 'cfg_scale': a.cfg_scale,
    89	           'weak_cond_strength_effective': float(np.mean(targs.weak_cond_strength_aelq_list)),
    90	           'seed': a.seed, 'color_fix': a.color_fix, 'data': a.data, 'per_dataset': {}}
    91	    for ds, r in acc.items():
    92	        out['per_dataset'][ds] = {
    93	            'n_images': len(r['latent_rel_student_to_teacher']),
    94	            'student': {k: float(np.mean(v)) for k, v in r['student'].items()},
    95	            'teacher': {k: float(np.mean(v)) for k, v in r['teacher'].items()},
    96	            **{k: float(np.mean(r[k])) for k in ('latent_rel_student_to_teacher',
    97	                                                 'psnr_y_student_vs_teacher', 'lpips_student_vs_teacher')},
    98	        }
    99	    write_json(a.out, out)
   100	
   101	
   102	if __name__ == '__main__':
   103	    main()
===== stage0/crosscheck_upstream.py =====
     1	"""Cross-check looped_eval's pipeline against PNGs written by the unmodified released script.
     2	
     3	The released script seeds torch (manual_seed(seed)) once and draws torch.randn_like(lq_latent)
     4	on CUDA for each image in sorted order; no other CUDA random draw happens in between (VAE uses
     5	posterior mode, the model has no dropout). This script replays those draws, feeds them to
     6	looped_eval as the noise, and compares the resulting uint8 images with the released PNGs.
     7	
     8	  python stage0/crosscheck_upstream.py --lq_dir DIR --upstream_dir DIR --scale 4 --seed 42 \
     9	      --color_fix wavelet
    10	Exits 0 only if at least one image was compared and every image is bit-identical (max|diff| == 0).
    11	"""
    12	import argparse
    13	import os
    14	import sys
    15	
    16	import numpy as np
    17	import torch
    18	from PIL import Image
    19	
    20	sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    21	from looped_eval.pipeline import Pipeline, resolve_checkpoint, to_uint8, color_fix  # noqa: E402
    22	from looped_eval.data import IMG_EXTENSIONS  # noqa: E402
    23	
    24	
    25	def image_diff(mine, up):
    26	    """(max, mean, fraction of differing values) of |mine - up| for two uint8 HxWx3 arrays."""
    27	    assert mine.shape == up.shape, (mine.shape, up.shape)
    28	    d = np.abs(mine.astype(np.int16) - up.astype(np.int16))
    29	    return int(d.max()), float(d.mean()), float((d > 0).mean())
    30	
    31	
    32	def verdict(max_diffs):
    33	    """Pass only if something was compared and every image matched exactly."""
    34	    return len(max_diffs) > 0 and all(m == 0 for m in max_diffs)
    35	
    36	
    37	def main():
    38	    p = argparse.ArgumentParser()
    39	    p.add_argument('--ckpt', default='preset/ckpts/VOSR_0.5B_os')
    40	    p.add_argument('--lq_dir', required=True)
    41	    p.add_argument('--upstream_dir', required=True)
    42	    p.add_argument('--scale', type=int, default=4)
    43	    p.add_argument('--seed', type=int, default=42)
    44	    p.add_argument('--color_fix', required=True, choices=['wavelet', 'adain', 'nofix'],
    45	                   help='must equal the --align_method the upstream PNGs were made with')
    46	    p.add_argument('--batch_size', type=int, default=1)
    47	    a = p.parse_args()
    48	    w, j, _ = resolve_checkpoint(a.ckpt)
    49	    pipe = Pipeline(w, j, 'cuda')
    50	    files = [f for f in sorted(os.listdir(a.lq_dir)) if os.path.splitext(f)[1].lower() in IMG_EXTENSIONS]
    51	    if not files:
    52	        sys.exit(f'no images in {a.lq_dir}')
    53	    inputs = pipe.load_inputs([os.path.join(a.lq_dir, f) for f in files], a.scale)
    54	    lat = [pipe.encode([im])[0] for im in inputs]
    55	    torch.manual_seed(a.seed)
    56	    torch.cuda.manual_seed_all(a.seed)
    57	    noises = [torch.randn_like(x) for x in lat]  # same order and device as the released loop
    58	    max_diffs = []
    59	    for b0 in range(0, len(files), a.batch_size):
    60	        sl = slice(b0, b0 + a.batch_size)
    61	        lq_latent, z_fea = pipe.encode(inputs[sl])
    62	        z, _ = pipe.sample(lq_latent, z_fea, torch.cat(noises[sl]), 1, 1)
    63	        outs = to_uint8(pipe.decode(z))
    64	        for f, inp, o in zip(files[sl], inputs[sl], outs):
    65	            mine = color_fix(o, inp, a.color_fix)
    66	            up = np.asarray(Image.open(os.path.join(a.upstream_dir, os.path.splitext(f)[0] + '.png')).convert('RGB'))
    67	            mx, mn, frac = image_diff(mine, up)
    68	            max_diffs.append(mx)
    69	            print(f'{f}: max|diff|={mx} mean|diff|={mn:.5f} frac_px_diff={frac:.5f}', flush=True)
    70	    ok = verdict(max_diffs)
    71	    print(f'CROSSCHECK {"PASS" if ok else "FAIL"}: {len(max_diffs)} images, worst max|diff|={max(max_diffs)}')
    72	    sys.exit(0 if ok else 1)
    73	
    74	
    75	if __name__ == '__main__':
    76	    main()
===== stage0/repro_variants.py =====
     1	"""Stage 0 item 1 follow-up: which released-pipeline choice could explain a reproduction gap?
     2	
     3	Runs the released student (seed 0, one step) under pipeline variants and reports PSNR/SSIM
     4	(Y ycbcr and RGB), LPIPS, DISTS, MUSIQ per variant and colour fix:
     5	  base          released path (posterior mode, light decoder)
     6	  stock_decoder SD2 VAE decoder instead of the light decoder
     7	  post_sample   VAE posterior .sample() instead of .mode() (CPU generator, seed 0 + image index)
     8	
     9	  CUDA_VISIBLE_DEVICES=6 python stage0/repro_variants.py --data realsr screensr
    10	"""
    11	import numpy as np
    12	import torch
    13	
    14	from common import (base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs,
    15	                    load_hq_u8, to_uint8, color_fix, write_json)
    16	from looped_eval.noise import image_noise
    17	
    18	METRICS = ['psnr_y', 'psnr_rgb', 'ssim_y', 'ssim_rgb', 'lpips', 'dists', 'musiq']
    19	FIXES = ['wavelet', 'adain', 'nofix']
    20	
    21	
    22	@torch.no_grad()
    23	def encode_sample(pipe, inputs, idx):
    24	    from torchvision import transforms
    25	    lq = torch.stack([transforms.ToTensor()(im) for im in inputs]).to(pipe.device) * 2.0 - 1.0
    26	    post = pipe.vae.encode(lq).latent_dist
    27	    eps = torch.stack([image_noise(10_000 + 0, i, post.mean.shape[1:]) for i in idx]).to(pipe.device)
    28	    return (post.mean + post.std * eps) * pipe.vae.config.scaling_factor
    29	
    30	
    31	def main():
    32	    p = base_parser('/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/repro_variants.json')
    33	    p.set_defaults(data=['realsr', 'screensr'])
    34	    a = p.parse_args()
    35	    w, j, tag = resolve_checkpoint(a.ckpt)
    36	    pipe = Pipeline(w, j, a.device)
    37	    from looped_eval.metrics import Metrics
    38	    metrics = Metrics(METRICS, a.device)
    39	    sf = pipe.vae.config.scaling_factor
    40	    acc = {}
    41	    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
    42	        inputs, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
    43	        hq = load_hq_u8([q[2] for q in batch])
    44	        with torch.no_grad():
    45	            z, _ = pipe.sample(lq_latent, z_fea, noise, 1, 1)
    46	            zs, _ = pipe.sample(encode_sample(pipe, inputs, idx), z_fea, noise, 1, 1)
    47	            px = {'base': pipe.decode(z),
    48	                  'stock_decoder': pipe.vae.decode(z / sf).sample.clamp(-1, 1),
    49	                  'post_sample': pipe.decode(zs)}
    50	        for var, x in px.items():
    51	            outs = to_uint8(x)
    52	            for cf in FIXES:
    53	                fixed = [color_fix(o, inp, cf) for o, inp in zip(outs, inputs)]
    54	                s = metrics(fixed, hq)
    55	                r = acc.setdefault(ds, {}).setdefault(f'{var}/{cf}', {k: [] for k in METRICS})
    56	                for k in METRICS:
    57	                    r[k].extend(s[k])
    58	        print(ds, idx[-1] + 1, flush=True)
    59	    out = {'tag': tag, 'seed': a.seed, 'per_dataset': {
    60	        ds: {v: {k: float(np.mean(x)) for k, x in r.items()} for v, r in d.items()} for ds, d in acc.items()}}
    61	    write_json(a.out, out)
    62	
    63	
    64	if __name__ == '__main__':
    65	    main()
===== looped_eval/summarize.py =====
     1	"""Print every finished unit under an eval dir as one table row (mean metrics).
     2	
     3	  python -m looped_eval.summarize /mnt/sdf/hyunbin/LoopedVOSR/eval [--metrics psnr_y ssim_y lpips ...]
     4	"""
     5	import argparse
     6	import glob
     7	import json
     8	import os
     9	
    10	
    11	def main():
    12	    p = argparse.ArgumentParser()
    13	    p.add_argument('root')
    14	    p.add_argument('--metrics', nargs='+',
    15	                   default=['psnr_y', 'psnr_rgb', 'ssim_y', 'ssim_rgb', 'lpips', 'dists', 'musiq', 'niqe', 'maniqa'])
    16	    a = p.parse_args()
    17	    print('tag dataset seed steps loops fix n ' + ' '.join(a.metrics) + ' sec/img')
    18	    for f in sorted(glob.glob(os.path.join(a.root, '*', '*', '*.summary.json'))):
    19	        s = json.load(open(f))
    20	        vals = [s['metrics'].get(m) for m in a.metrics]
    21	        print(s['tag'], s['dataset'], s['seed'], s['n_steps'], s['n_loops'], s['color_fix'], s['n_images'],
    22	              ' '.join('-' if v is None else f'{v:.4f}' for v in vals), f"{s['sec_per_image']:.3f}")
    23	
    24	
    25	if __name__ == '__main__':
    26	    main()

exec
/bin/bash -lc 'CUDA_VISIBLE_DEVICES= TORCHDYNAMO_DISABLE=1 python -m pytest -q tests/test_eval_core.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 2 in 4486ms:

==================================== ERRORS ====================================
___________________ ERROR collecting tests/test_eval_core.py ___________________
ImportError while importing test module '/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_eval_core.py'.
Hint: make sure your test modules/packages have valid Python names.
Traceback:
/home/cvlab20/anaconda3/lib/python3.13/importlib/__init__.py:88: in import_module
    return _bootstrap._gcd_import(name[level:], package, level)
tests/test_eval_core.py:21: in <module>
    from looped_eval import pipeline as P  # noqa: E402
looped_eval/pipeline.py:30: in <module>
    import inference_vosr_onestep as ref  # noqa: E402  (released helpers; sets a cwd-relative hub dir)
inference_vosr_onestep.py:23: in <module>
    from models.lightningdit import LightningDiT
models/lightningdit.py:24: in <module>
    from .rmsnorm import RMSNorm
models/rmsnorm.py:8: in <module>
    import fairscale.nn.model_parallel.initialize as fs_init
E   ModuleNotFoundError: No module named 'fairscale'
=============================== warnings summary ===============================
../../../../../home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63
  /home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
    import pynvml  # type: ignore[import]

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
=========================== short test summary info ============================
ERROR tests/test_eval_core.py
!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
1 warning, 1 error in 3.34s

codex
The default Python cannot collect the suite because `fairscale` is absent, so the “31 pass” claim is not reproducible in that interpreter. I’ll locate the project’s usable environment and, independently, validate the changed paths with focused static/runtime checks.
exec
/bin/bash -lc "which -a python python3 pytest; conda env list 2>/dev/null || true; rg -n \"fairscale|pytest.*test_eval_core|conda|environment\" README.md requirements.txt ../plan.md . --glob '"'!preset/**'"' --glob '"'!*.pyc'"' | head -200" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 965ms:
/home/cvlab20/anaconda3/bin/python
/home/cvlab20/anaconda3/bin/python3
/usr/bin/python3
/bin/python3
/home/cvlab20/anaconda3/bin/pytest

# conda environments:
#
base                 * /home/cvlab20/anaconda3
4dgt_eb                /home/cvlab20/anaconda3/envs/4dgt_eb
NEF                    /home/cvlab20/anaconda3/envs/NEF
TESTR_tair             /home/cvlab20/anaconda3/envs/TESTR_tair
VideoReward            /home/cvlab20/anaconda3/envs/VideoReward
abcnet_tair            /home/cvlab20/anaconda3/envs/abcnet_tair
ai504                  /home/cvlab20/anaconda3/envs/ai504
anyflow_sf             /home/cvlab20/anaconda3/envs/anyflow_sf
c4g_eb                 /home/cvlab20/anaconda3/envs/c4g_eb
cl_BCI                 /home/cvlab20/anaconda3/envs/cl_BCI
cl_easi3r              /home/cvlab20/anaconda3/envs/cl_easi3r
cl_multinerf           /home/cvlab20/anaconda3/envs/cl_multinerf
cl_mvinpainter         /home/cvlab20/anaconda3/envs/cl_mvinpainter
cl_restormer           /home/cvlab20/anaconda3/envs/cl_restormer
cl_spotless            /home/cvlab20/anaconda3/envs/cl_spotless
cl_vgtw                /home/cvlab20/anaconda3/envs/cl_vgtw
cotracker3             /home/cvlab20/anaconda3/envs/cotracker3
cvr-eval               /home/cvlab20/anaconda3/envs/cvr-eval
cvr-gen                /home/cvlab20/anaconda3/envs/cvr-gen
da3                    /home/cvlab20/anaconda3/envs/da3
depthcues              /home/cvlab20/anaconda3/envs/depthcues
desplat                /home/cvlab20/anaconda3/envs/desplat
dynpose_v2d            /home/cvlab20/anaconda3/envs/dynpose_v2d
fmri_py311             /home/cvlab20/anaconda3/envs/fmri_py311
gam-libero             /home/cvlab20/anaconda3/envs/gam-libero
gard-dfrecon           /home/cvlab20/anaconda3/envs/gard-dfrecon
gaussian_splatting     /home/cvlab20/anaconda3/envs/gaussian_splatting
gr00t_n17              /home/cvlab20/anaconda3/envs/gr00t_n17
hb_ar                  /home/cvlab20/anaconda3/envs/hb_ar
je_cosmos              /home/cvlab20/anaconda3/envs/je_cosmos
kubric                 /home/cvlab20/anaconda3/envs/kubric
lagernvs               /home/cvlab20/anaconda3/envs/lagernvs
lagernvs_eb            /home/cvlab20/anaconda3/envs/lagernvs_eb
mgld-vsr               /home/cvlab20/anaconda3/envs/mgld-vsr
movies_eb              /home/cvlab20/anaconda3/envs/movies_eb
mvgenmaster_yeji       /home/cvlab20/anaconda3/envs/mvgenmaster_yeji
mvr                    /home/cvlab20/anaconda3/envs/mvr
neoverse_eb            /home/cvlab20/anaconda3/envs/neoverse_eb
nopo4d_eb              /home/cvlab20/anaconda3/envs/nopo4d_eb
pho_cosmos             /home/cvlab20/anaconda3/envs/pho_cosmos
pho_dit4sr             /home/cvlab20/anaconda3/envs/pho_dit4sr
pho_fmri_eeg           /home/cvlab20/anaconda3/envs/pho_fmri_eeg
pho_mvr                /home/cvlab20/anaconda3/envs/pho_mvr
pho_robocasa           /home/cvlab20/anaconda3/envs/pho_robocasa
pho_tair               /home/cvlab20/anaconda3/envs/pho_tair
pho_unit               /home/cvlab20/anaconda3/envs/pho_unit
re10k                  /home/cvlab20/anaconda3/envs/re10k
reflex                 /home/cvlab20/anaconda3/envs/reflex
robocasa_bench         /home/cvlab20/anaconda3/envs/robocasa_bench
robotwin_bench         /home/cvlab20/anaconda3/envs/robotwin_bench
robust_vggt            /home/cvlab20/anaconda3/envs/robust_vggt
self_forcing           /home/cvlab20/anaconda3/envs/self_forcing
som                    /home/cvlab20/anaconda3/envs/som
sonjooho               /home/cvlab20/anaconda3/envs/sonjooho
synth_distractor_bproc   /home/cvlab20/anaconda3/envs/synth_distractor_bproc
trackcraft3r           /home/cvlab20/anaconda3/envs/trackcraft3r
vbench                 /home/cvlab20/anaconda3/envs/vbench
vggt                   /home/cvlab20/anaconda3/envs/vggt
vggt4d                 /home/cvlab20/anaconda3/envs/vggt4d
vggt_yeji              /home/cvlab20/anaconda3/envs/vggt_yeji
vggt_yeji_facescape    /home/cvlab20/anaconda3/envs/vggt_yeji_facescape
videophy               /home/cvlab20/anaconda3/envs/videophy
vidqual                /home/cvlab20/anaconda3/envs/vidqual
waft                   /home/cvlab20/anaconda3/envs/waft
                       /mnt/sde/eunbeen/envs/neoverse_eb
                       /mnt/sde/hyuna_data/envs/monst3r
                       /mnt/sde/hyunbin/lipforcing/env
                       /mnt/sde/m_jaewon/iclr27/envs/cosmos-robocasa
                       /mnt/sde/seokyeong/conda_envs/da3
                       /mnt/sde/seokyeong/conda_envs/delta
                       /mnt/sde/seokyeong/conda_envs/delta_training
                       /mnt/sde/seokyeong/conda_envs/kdgap
                       /mnt/sde/seokyeong/conda_envs/kdgap4d
                       /mnt/sde/seokyeong/conda_envs/moge3
                       /mnt/sde/seokyeong/conda_envs/promo3d
                       /mnt/sde/seokyeong/conda_envs/sam3
                       /mnt/sde/seokyeong/conda_envs/slides
                       /mnt/sde/seokyeong/conda_envs/tapip3d
                       /mnt/sde/seokyeong/conda_envs/tfo
                       /mnt/sde/sonjooho/envs/mosca
                       /mnt/sde/sonjooho/envs/mosca310

../plan.md:211:- **Secondary benchmarks:** RealSR (`/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128`) and ScreenSR (`data/ScreenSR`). LSDIR-val is dropped: it is not on this machine.
requirements.txt:9:fairscale==0.4.13
README.md:81:# create an environment with python >= 3.8
README.md:82:conda create -n vosr python=3.8
README.md:83:conda activate vosr
./models/rmsnorm.py:8:import fairscale.nn.model_parallel.initialize as fs_init
./models/rmsnorm.py:11:from fairscale.nn.model_parallel.layers import (
./requirements.txt:9:fairscale==0.4.13
./tests/test_eval_core.py:3:Run: CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_eval_core.py
./README.md:81:# create an environment with python >= 3.8
./README.md:82:conda create -n vosr python=3.8
./README.md:83:conda activate vosr

exec
/bin/bash -lc 'rg -n -C 3 "pytest -q tests/test_eval_core|22 passed|31 passed|18 passed|fairscale" /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r{1,2,3}_out.md | tail -160' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-1442-@@ -0,0 +1,379 @@
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-1443-+"""CPU unit tests for looped_eval (noise, pairing, resume, metrics, strict loading).
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-1444-+
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md:1445:+Run: CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_eval_core.py
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-1446-+"""
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-1447-+import argparse
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-1448-+import inspect
--
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-2172-## Regressions
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-2173-
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-2174-- No unintended pixel or metric computation change was found when all numerical settings are held explicit. Default invocations intentionally change to three seeds/AdaIN, and teacher-gap defaults intentionally change from effective weak strength `0.15` to `0.1`.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md:2175:- Fresh summaries with identical manifests resume correctly; the scoped suite passes: `18 passed`.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-2176-- Legacy summaries now require `--accept_legacy`, as designed. Previous run-checkpoint outputs also are not automatically found under the changed default tag; they require the old `--tag` plus `--accept_legacy`.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-2177-- Relative-versus-absolute checkpoint paths normalize correctly. Symlinked or relocated identical checkpoints fail spuriously because paths themselves are compared. Mtime-only changes do not mismatch; key ordering and ordinary JSON float formatting do not affect comparison.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-2178-- The manifest can be bypassed silently through omitted `batch_size` and `save_images`. `--accept_legacy` is not silent because it is explicit and prints a warning.
--
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-2253-## Regressions
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-2254-
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-2255-- No unintended pixel or metric computation change was found when all numerical settings are held explicit. Default invocations intentionally change to three seeds/AdaIN, and teacher-gap defaults intentionally change from effective weak strength `0.15` to `0.1`.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md:2256:- Fresh summaries with identical manifests resume correctly; the scoped suite passes: `18 passed`.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-2257-- Legacy summaries now require `--accept_legacy`, as designed. Previous run-checkpoint outputs also are not automatically found under the changed default tag; they require the old `--tag` plus `--accept_legacy`.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-2258-- Relative-versus-absolute checkpoint paths normalize correctly. Symlinked or relocated identical checkpoints fail spuriously because paths themselves are compared. Mtime-only changes do not mismatch; key ordering and ordinary JSON float formatting do not affect comparison.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-2259-- The manifest can be bypassed silently through omitted `batch_size` and `save_images`. `--accept_legacy` is not silent because it is explicit and prints a warning.
--
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-2659---- focused tests ---
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-2660-     1	"""CPU unit tests for looped_eval (noise, pairing, resume, metrics, strict loading).
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-2661-     2	
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md:2662:     3	Run: CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_eval_core.py
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-2663-     4	"""
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-2664-     5	import argparse
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-2665-     6	import inspect
--
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-3177-/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider tests/test_eval_core.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-3178- succeeded in 7611ms:
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-3179-......................                                                   [100%]
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md:3180:22 passed in 6.45s
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-3181-
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-3182-exec
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-3183-/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python - <<'PY'
--
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-3461-
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-3462-`assert_equivalence.py` can no longer emit its equivalence artifact or PASS/FAIL verdict because of the `passes` shadowing at [assert_equivalence.py:65](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:65) and subsequent call at [70](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:70).
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-3463-
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md:3464:The claimed suite does pass—`22 passed`—but [test_eval_core.py:371](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_eval_core.py:371)-[379](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_eval_core.py:379) only exercises invalid-tolerance early exits and calls the helper directly; it never runs a valid `main()` path through the final verdict.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-3465-
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-3466-G2E-R3-VERDICT-B2K5: FINDINGS
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-3467-tokens used
--
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-3510-
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-3511-`assert_equivalence.py` can no longer emit its equivalence artifact or PASS/FAIL verdict because of the `passes` shadowing at [assert_equivalence.py:65](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:65) and subsequent call at [70](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:70).
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-3512-
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md:3513:The claimed suite does pass—`22 passed`—but [test_eval_core.py:371](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_eval_core.py:371)-[379](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_eval_core.py:379) only exercises invalid-tolerance early exits and calls the helper directly; it never runs a valid `main()` path through the final verdict.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-3514-
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md-3515-G2E-R3-VERDICT-B2K5: FINDINGS
--
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-1221-    26	    main()
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-1222-     1	"""CPU unit tests for looped_eval (noise, pairing, resume, metrics, strict loading).
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-1223-     2	
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md:1224:     3	Run: CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_eval_core.py
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-1225-     4	"""
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-1226-     5	import argparse
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-1227-     6	import inspect
--
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-2843-/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider --basetemp /tmp/loopedvosr-g2e-r2 tests/test_eval_core.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-2844- succeeded in 7891ms:
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-2845-..................                                                       [100%]
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md:2846:18 passed in 6.45s
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-2847-
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-2848-exec
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-2849-/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c \"import sys; import eval_looped as e; sys.argv=['eval_looped.py','--ckpt','x','--seeds','-1','0','--nr_extra_seed','-1']; a=e.parse(); print(a.seeds, a.nr_extra_seed, {s: e.EVERY_SEED + (e.FIRST_SEED_ONLY if s == a.nr_extra_seed else []) for s in a.seeds})\"" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
--
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-2999-## Regressions
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-3000-
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-3001-- No unintended pixel or metric computation change was found when all numerical settings are held explicit. Default invocations intentionally change to three seeds/AdaIN, and teacher-gap defaults intentionally change from effective weak strength `0.15` to `0.1`.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md:3002:- Fresh summaries with identical manifests resume correctly; the scoped suite passes: `18 passed`.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-3003-- Legacy summaries now require `--accept_legacy`, as designed. Previous run-checkpoint outputs also are not automatically found under the changed default tag; they require the old `--tag` plus `--accept_legacy`.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-3004-- Relative-versus-absolute checkpoint paths normalize correctly. Symlinked or relocated identical checkpoints fail spuriously because paths themselves are compared. Mtime-only changes do not mismatch; key ordering and ordinary JSON float formatting do not affect comparison.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-3005-- The manifest can be bypassed silently through omitted `batch_size` and `save_images`. `--accept_legacy` is not silent because it is explicit and prints a warning.
--
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-3080-## Regressions
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-3081-
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-3082-- No unintended pixel or metric computation change was found when all numerical settings are held explicit. Default invocations intentionally change to three seeds/AdaIN, and teacher-gap defaults intentionally change from effective weak strength `0.15` to `0.1`.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md:3083:- Fresh summaries with identical manifests resume correctly; the scoped suite passes: `18 passed`.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-3084-- Legacy summaries now require `--accept_legacy`, as designed. Previous run-checkpoint outputs also are not automatically found under the changed default tag; they require the old `--tag` plus `--accept_legacy`.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-3085-- Relative-versus-absolute checkpoint paths normalize correctly. Symlinked or relocated identical checkpoints fail spuriously because paths themselves are compared. Mtime-only changes do not mismatch; key ordering and ordinary JSON float formatting do not affect comparison.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md-3086-- The manifest can be bypassed silently through omitted `batch_size` and `save_images`. `--accept_legacy` is not silent because it is explicit and prints a warning.
--
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-1520-===== tests/test_eval_core.py =====
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-1521-     1	"""CPU unit tests for looped_eval (noise, pairing, resume, metrics, strict loading).
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-1522-     2	
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:1523:     3	Run: CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_eval_core.py
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-1524-     4	"""
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-1525-     5	import argparse
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-1526-     6	import inspect
--
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-5221-models/lightningdit.py:24: in <module>
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-5222-    from .rmsnorm import RMSNorm
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-5223-models/rmsnorm.py:8: in <module>
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:5224:    import fairscale.nn.model_parallel.initialize as fs_init
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:5225:E   ModuleNotFoundError: No module named 'fairscale'
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-5226-=============================== warnings summary ===============================
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-5227-../../../../../home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-5228-  /home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
--
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-5235-1 warning, 1 error in 4.48s
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-5236-
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-5237-exec
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:5238:/bin/bash -lc "which python; python --version; ls -1 /home/cvlab20/anaconda3/envs 2>/dev/null | sed -n '1,80p'; find /home/cvlab20/anaconda3/envs -maxdepth 3 -type d -name fairscale 2>/dev/null | sed -n '1,40p'; find /mnt/sdf/hyunbin/LoopedVOSR/eval -maxdepth 4 -type f \\( -name '*.summary.json' -o -name '*.json' \\) -print | sort | sed -n '1,160p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-5239- succeeded in 40ms:
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-5240-/home/cvlab20/anaconda3/bin/python
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-5241-Python 3.13.5
--
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-6086- }
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-6087-}
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-6088-exec
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:6089:/bin/bash -lc "find /home/cvlab20/anaconda3/envs -path '*/site-packages/pyiqa' -type d -print 2>/dev/null | sed -n '1,80p'; find /home/cvlab20/anaconda3/envs -path '*/site-packages/fairscale' -type d -print 2>/dev/null | sed -n '1,80p'; for p in /home/cvlab20/anaconda3/envs/*/bin/python; do v="'$($p -c '"'import torch,sys; print(torch.__version__)' 2>/dev/null) && [ \""'$v" = "2.5.1+cu121" ] && echo "$p $v"; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-6090- exited 130 in 65879ms:
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-6091-/home/cvlab20/anaconda3/envs/pho_unit/lib/python3.9/site-packages/pyiqa
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-6092-/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa
--
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-6095-/home/cvlab20/anaconda3/envs/pho_dit4sr/lib/python3.9/site-packages/pyiqa
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-6096-/home/cvlab20/anaconda3/envs/vidqual/lib/python3.10/site-packages/pyiqa
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-6097-/home/cvlab20/anaconda3/envs/pho_fmri_eeg/lib/python3.10/site-packages/pyiqa
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:6098:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/fairscale
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:6099:/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages/fairscale
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-6100-/home/cvlab20/anaconda3/envs/cl_restormer/bin/python 2.5.1+cu121
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-6101-/home/cvlab20/anaconda3/envs/movies_eb/bin/python 2.5.1+cu121
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-6102-
--
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-7266-     6	datasets==3.1.0
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-7267-     7	diffusers==0.35.0
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-7268-     8	einops==0.8.0
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:7269:     9	fairscale==0.4.13
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-7270-    10	loguru==0.7.3
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-7271-    11	numpy==1.26.4
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-7272-    12	opencv-python-headless==4.10.0.84
--
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-7304-../reviews/gate2_train_r1_out.md:3870:   451	        iqa_musiq = pyiqa.create_metric('musiq', device='cuda')
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-7305-../reviews/gate2_train_r1_out.md:3974:   555	        lpips_loss_fn = pyiqa.create_metric('lpips-vgg', device=accelerator.device, as_loss=True)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-7306-../reviews/gate2_train_r1_out.md:5970:   229	    def lpips_fn(a, b):  # differentiable stand-in for pyiqa lpips-vgg (inputs in [0, 1])
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:7307:../reviews/gate2_train_r1_out.md:6411:mods=['torch','fairscale','timm','diffusers','pyiqa','accelerate','safetensors','webdataset']
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:7308:../reviews/gate2_train_r1_out.md:6418:mods=['torch','fairscale','timm','diffusers','pyiqa','accelerate','safetensors','webdataset']
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-7309-../reviews/gate2_train_r1_out.md:6433:pyiqa ok 0.1.10
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-7310-../reviews/gate2_train_r1_out.md:6441:pyiqa ERR ModuleNotFoundError("No module named 'sympy'")
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-7311-../reviews/gate2_train_r1_out.md:6559:   422	        iqa_lpips = pyiqa.create_metric('lpips', device='cuda')
--
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-7442-../reviews/gate2_train_r1_out.md:7838:/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/utils/misc.py:12:def set_random_seed(seed=123):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-7443-../reviews/gate2_train_r1_out.md:7841:/bin/bash -lc "nl -ba /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/utils/misc.py | sed -n '1,35p'
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-7444-../reviews/gate2_train_r1_out.md:7842:nl -ba /home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/pyiqa/archs/lpips_arch.py | sed -n '125,165p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:7445:../reviews/gate2_train_r1_out.md:7941:/bin/bash -lc 'for d in /home/cvlab20/anaconda3/envs/*/lib/python*/site-packages; do if [ -d "$d/fairscale" ] && [ -d "$d/diffusers" ] && [ -d "$d/accelerate" ] && [ -d "$d/pyiqa" ] && [ -d "$d/webdataset" ]; then echo "$d"; fi; done
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:7446:../reviews/gate2_train_r1_out.md:7942:for d in /home/cvlab20/anaconda3/envs/*/lib/python*/site-packages; do if [ -d "$d/fairscale" ]; then printf '"'%s ' \""'$d"; for p in diffusers accelerate pyiqa webdataset; do [ -e "$d/$p" ] && printf '"'%s=Y ' \""'$p" || printf '"'%s=N ' \""'$p"; done; echo; fi; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-7447-../reviews/gate2_train_r1_out.md:7944:/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.1/site-packages diffusers=N accelerate=Y pyiqa=Y webdataset=N 
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-7448-../reviews/gate2_train_r1_out.md:7945:/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages diffusers=N accelerate=Y pyiqa=Y webdataset=N 
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md-7449-../reviews/gate2_train_r1_out.md:7946:/home/cvlab20/anaconda3/envs/vbench/lib/python3.1/site-packages diffusers=N accelerate=N pyiqa=Y webdataset=N 

exec
/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TORCHDYNAMO_DISABLE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider --basetemp /tmp/loopedvosr-g2e-r4 tests/test_eval_core.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
codex
The project environment is available and the 31-test run is in progress; the new end-to-end equivalence tests are materially heavier than the earlier unit suite. Static tracing confirms they leave `passes`, JSON writing, and `sys.exit` unmocked.
 succeeded in 57798ms:
...............................                                          [100%]
31 passed in 56.71s

exec
/bin/bash -lc "/mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pyflakes eval_looped.py looped_eval/*.py stage0/*.py tests/test_eval_core.py 2>&1 || true; command -v ruff || true; /mnt/sde/hyunbin/LoopedVOSR/env/bin/python - <<'PY'
import ast, glob
for path in ['eval_looped.py', *sorted(glob.glob('looped_eval/*.py')), *sorted(glob.glob('stage0/*.py'))]:
    tree=ast.parse(open(path).read(), path)
    funcs={n.name for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
    mains=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main']
    guards=[]
    for n in tree.body:
        if isinstance(n,ast.If) and any(isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id=='main' for x in ast.walk(n)):
            guards.append(n.lineno)
    if mains:
        m=mains[0]
        locals_={x.id for x in ast.walk(m) if isinstance(x,(ast.Store,ast.Param))}
        called={x.func.id for x in ast.walk(m) if isinstance(x,ast.Call) and isinstance(x.func,ast.Name)}
        print(path, 'main',m.lineno,'guards',guards,'helper-shadow',sorted(funcs & locals_),'called-shadow',sorted(funcs & locals_ & called))
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 15ms:
/mnt/sde/hyunbin/LoopedVOSR/env/bin/python: No module named pyflakes
Traceback (most recent call last):
  File "<stdin>", line 12, in <module>
  File "<stdin>", line 12, in <setcomp>
AttributeError: 'Store' object has no attribute 'id'

exec
/bin/bash -lc "/mnt/sde/hyunbin/LoopedVOSR/env/bin/python - <<'PY'
import ast, glob
for path in ['eval_looped.py', *sorted(glob.glob('looped_eval/*.py')), *sorted(glob.glob('stage0/*.py'))]:
    tree=ast.parse(open(path).read(), path)
    funcs={n.name for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
    mains=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main']
    guards=[]
    for n in tree.body:
        if isinstance(n,ast.If) and any(isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id=='main' for x in ast.walk(n)):
            guards.append(n.lineno)
    if mains:
        m=mains[0]
        locals_={x.id for x in ast.walk(m) if isinstance(x,ast.Name) and isinstance(x.ctx,ast.Store)}
        locals_.update(a.arg for a in m.args.args)
        called={x.func.id for x in ast.walk(m) if isinstance(x,ast.Call) and isinstance(x.func,ast.Name)}
        print(path, 'main',m.lineno,'guard',guards,'helper-shadow',sorted(funcs & locals_),'called-helper-shadow',sorted(funcs & locals_ & called))
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 41ms:
eval_looped.py main 237 guard [269] helper-shadow [] called-helper-shadow []
looped_eval/summarize.py main 11 guard [25] helper-shadow [] called-helper-shadow []
stage0/assert_equivalence.py main 33 guard [78] helper-shadow [] called-helper-shadow []
stage0/block_probe.py main 19 guard [74] helper-shadow [] called-helper-shadow []
stage0/crosscheck_upstream.py main 37 guard [75] helper-shadow [] called-helper-shadow []
stage0/repeat_skip.py main 29 guard [73] helper-shadow [] called-helper-shadow []
stage0/repro_variants.py main 31 guard [64] helper-shadow [] called-helper-shadow []
stage0/teacher_gap.py main 39 guard [102] helper-shadow [] called-helper-shadow []

exec
/bin/bash -lc 'rg -n "''^diff --git a/(eval_looped.py|looped_eval/|stage0/|tests/test_eval_core.py)|''^index [0-9a-f]+'"\\.\\.[0-9a-f]+\" /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md | head -120; for f in eval_looped.py looped_eval/*.py stage0/*.py tests/test_eval_core.py; do printf '%s ' \""'$f"; git hash-object "$f"; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
96:diff --git a/eval_looped.py b/eval_looped.py
98:index 0000000..21acb11
369:diff --git a/looped_eval/__init__.py b/looped_eval/__init__.py
371:index 0000000..911228d
376:diff --git a/looped_eval/data.py b/looped_eval/data.py
378:index 0000000..7003bd4
431:diff --git a/looped_eval/metrics.py b/looped_eval/metrics.py
433:index 0000000..871763a
506:diff --git a/looped_eval/noise.py b/looped_eval/noise.py
508:index 0000000..9ee295e
533:diff --git a/looped_eval/pipeline.py b/looped_eval/pipeline.py
535:index 0000000..d5b4922
792:diff --git a/looped_eval/summarize.py b/looped_eval/summarize.py
794:index 0000000..2c1d004
824:diff --git a/stage0/assert_equivalence.py b/stage0/assert_equivalence.py
826:index 0000000..90e2542
909:diff --git a/stage0/block_probe.py b/stage0/block_probe.py
911:index 0000000..b9b183c
990:diff --git a/stage0/common.py b/stage0/common.py
992:index 0000000..8dff784
1095:diff --git a/stage0/crosscheck_upstream.py b/stage0/crosscheck_upstream.py
1097:index 0000000..90d78b4
1177:diff --git a/stage0/repeat_skip.py b/stage0/repeat_skip.py
1179:index 0000000..acc9994
1257:diff --git a/stage0/repro_variants.py b/stage0/repro_variants.py
1259:index 0000000..28fbd7b
1328:diff --git a/stage0/teacher_gap.py b/stage0/teacher_gap.py
1330:index 0000000..12cdde8
1437:diff --git a/tests/test_eval_core.py b/tests/test_eval_core.py
1439:index 0000000..50e36bf
eval_looped.py 4147567042016a9a137b6a88b4d68e1da2b04cae
looped_eval/__init__.py 911228d5cded84462198556651e2ea1756a9ebc7
looped_eval/data.py 7003bd4b8f03cc63871c4a35bc036fc14bc45048
looped_eval/metrics.py 871763a4b913098252c57979151102d136953414
looped_eval/noise.py 9ee295eba5c7ba852e195394f12160b259c01918
looped_eval/pipeline.py d5b49225a5d6269703cf6773ee35c796837721dc
looped_eval/summarize.py 2c1d0044f500852afa11ecf22a1d4a42266a0323
stage0/assert_equivalence.py 6af5ea8695765117a0fb557567c2e64209d4cb73
stage0/block_probe.py b9b183ccda33ee476114409f1290671025b8a266
stage0/common.py 8dff784c8e0f835220dd514d8e8ffe015cade5dd
stage0/crosscheck_upstream.py 90d78b486acefe949c9f61d040c27fbbe6ca1d00
stage0/repeat_skip.py acc9994d5bf35661c9b2ad18762488074dcad2e3
stage0/repro_variants.py 28fbd7b70a6d7e3bec74934fbac3378e51b58a43
stage0/teacher_gap.py 12cdde890062cd8598bbebce33b7163c8997aecd
tests/test_eval_core.py 0952492d45df80e6d44af6d4d073625e518440a6

exec
/bin/bash -lc 'for h in 21acb11 90e2542 50e36bf; do git cat-file -e "$h" 2>/dev/null && echo "$h present" || echo "$h absent"; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
21acb11 absent
90e2542 absent
50e36bf absent

exec
/bin/bash -lc "for spec in 'eval_looped.py:96:369' 'stage0/assert_equivalence.py:824:909' 'tests/test_eval_core.py:1437:1840'; do f="'${spec%%:*}; rest=${spec#*:}; start=${rest%%:*}; end=${rest##*:}; echo "===== $f round3 -> current ====="; diff -u <(sed -n "$((start+5)),$((end-1))p" /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md | sed '"'s/"'^+//'"') \""'$f" || true; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
===== eval_looped.py round3 -> current =====
--- /dev/fd/63	2026-12-11 20:48:51.585530335 +0900
+++ eval_looped.py	2026-12-11 20:42:45.631073107 +0900
@@ -1,4 +1,3 @@
-@@ -0,0 +1,267 @@
 """Looped VOSR evaluation: fixed-noise inference + in-memory metrics, resumable per unit.
 
 A unit is (checkpoint tag, dataset, seed, n_steps, n_loops, colour fix). Each finished unit has
@@ -97,9 +96,12 @@
         return True
     keys = COMPARED
     if 'manifest_version' not in old:  # version 1 (2026-12-11 ~20:25-20:45): no batch/save keys
+        if not accept_legacy:
+            raise SystemExit(f'{path}: finished unit has a version-1 manifest (save_images not '
+                             f'recorded); pass --accept_legacy to skip it, or use another --tag/--out_dir')
         old = dict(old, batch_size=summary.get('batch_size'))
         keys = [k for k in COMPARED if k != 'save_images']
-        print(f'version-1 manifest (save_images not recorded, not compared): {path}')
+        print(f'skip version-1 unit (--accept_legacy; save_images not compared): {path}')
     diff = [k for k in keys if old.get(k) != manifest.get(k)]
     if diff:
         raise SystemExit(f'{path}: finished unit has a different manifest for {diff}; '
===== stage0/assert_equivalence.py round3 -> current =====
--- /dev/fd/63	2026-12-11 20:48:51.589530370 +0900
+++ stage0/assert_equivalence.py	2026-12-11 20:42:45.631073107 +0900
@@ -1,4 +1,3 @@
-@@ -0,0 +1,79 @@
 """A looped model loaded from the released student (only loop_fuse.* missing, zero-initialised)
 must give the same output as the un-looped model for every n_loops, on real inputs.
 
@@ -63,9 +62,9 @@
             ref = pipe.model(inp, t, r, z_fea)
             ref_h = pipe.model(inp, t, r, z_fea, return_passes=True)[1]['hidden'][0]
             for L in a.loops:
-                out, passes = looped(inp, t, r, z_fea, n_loops=L, return_passes=True)
+                out, per_pass = looped(inp, t, r, z_fea, n_loops=L, return_passes=True)
                 worst[L] = max(worst[L], max_abs_diff(out, ref))
-                worst_hidden[L] = max(worst_hidden[L], max(max_abs_diff(h, ref_h) for h in passes['hidden']))
+                worst_hidden[L] = max(worst_hidden[L], max(max_abs_diff(h, ref_h) for h in per_pass['hidden']))
         n += B
         print(ds, idx[-1] + 1, worst, flush=True)
     ok = passes(list(worst.values()) + list(worst_hidden.values()), a.tol) and n > 0
===== tests/test_eval_core.py round3 -> current =====
--- /dev/fd/63	2026-12-11 20:48:51.593530405 +0900
+++ tests/test_eval_core.py	2026-12-11 20:43:51.347135204 +0900
@@ -1,4 +1,3 @@
-@@ -0,0 +1,379 @@
 """CPU unit tests for looped_eval (noise, pairing, resume, metrics, strict loading).
 
 Run: CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_eval_core.py
@@ -346,7 +345,7 @@
     assert fake.calls == 4
 
 
-def test_version1_manifest_accepted_without_save_images(tmp_path, monkeypatch):
+def test_version1_manifest_needs_accept_legacy(tmp_path, monkeypatch):
     E, fake, argv = _fake_setup(tmp_path, monkeypatch)
     _run(E, monkeypatch, argv)
     out = tmp_path / 'out' / 'ck_ema' / 'toy'
@@ -355,10 +354,12 @@
         for k in ('manifest_version', 'batch_size', 'save_images'):
             d['manifest'].pop(k)
         f.write_text(json.dumps(d))
-    _run(E, monkeypatch, argv)
+    with pytest.raises(SystemExit, match='version-1'):  # never skipped without the flag
+        _run(E, monkeypatch, argv)
+    _run(E, monkeypatch, argv + ['--accept_legacy'])
     assert fake.calls == 4
-    with pytest.raises(SystemExit, match='batch_size'):  # taken from the summary's batch_size
-        _run(E, monkeypatch, argv + ['--batch_size', '3'])
+    with pytest.raises(SystemExit, match='batch_size'):  # still compared, from the summary
+        _run(E, monkeypatch, argv + ['--accept_legacy', '--batch_size', '3'])
 
 
 def test_negative_seed_rejected(monkeypatch):
@@ -378,21 +379,66 @@
             AE.main()  # rejected at parse time, before any model is loaded
     assert AE.passes([0.0, 0.0], 0.0) and not AE.passes([0.0, 1e-6], 0.0)
     assert not AE.passes([float('inf')], 1e30) and not AE.passes([float('nan')], 1e30)
-OpenAI Codex v0.175.0
---------
-workdir: /mnt/sde/hyunbin/LoopedVOSR
-model: gpt-5.6-sol
-provider: openai
-approval: on-request
-sandbox: read-only
-reasoning effort: xhigh
-reasoning summaries: none
-session id: 01a264dc-ebb9-7080-b1fe-6ddca28ac892
---------
-user
-You are the independent, adversarial code reviewer for the EVALUATION side of the "Looped VOSR" experiment, round 2 (confirmation of fixes). You reviewed this code in round 1; the author (a different model family) has responded to your six findings. Verify the fixes against the code on disk. Do not take the author's word for anything.
 
-Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (upstream = HEAD 516f292, nothing committed on top). Scope (new files): `eval_looped.py`, `looped_eval/*.py`, `stage0/*.py`, `tests/test_eval_core.py`. Specification: /mnt/sde/hyunbin/LoopedVOSR/plan.md sections 5.3, 6, 7, 11 (11.4 evaluation rules, 11.7 locked settings). Your round-1 report: /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md (final answer near the end of the file).
 
-Author's response to round 1:
-- EV-01 (unit aliasing across checkpoints): (a) default tag for run directories is now `<run name>_step<N>_<weights>`, the run name being the parent of the directory that holds args.json; (b) every summary carries a manifest (weights path and SHA-256, args.json path and SHA-256, dataset name and a hash of scale plus the [stem, lq, hq] pair list, n_images, scale, limit, seed, n_steps, n_loops, colour fix, metric list, effective diagnostics, the noise formula; batch size recorded but not compared); before skipping a finished unit the manifests are compared and any mismatch exits naming the differing keys, with nothing skipped or overwritten; (c) a finished unit without a manifest exits as "legacy (no manifest)" unless `--accept_legacy` is passed; `--diagnostics` requested on a finished unit that has none is a manifest mismatch.
+# --------------------------------------------------------------------------- script mains
+
+def _equivalence_setup(monkeypatch, tmp_path, perturb):
+    """Drive stage0/assert_equivalence.main on a tiny CPU model (pipeline loading mocked)."""
+    sys.path.insert(0, os.path.join(ROOT, 'stage0'))
+    import assert_equivalence as AE
+    a = _tiny_args()
+    a.resolution, a.enc_dim = 64, 16  # 8x8 latent
+    torch.manual_seed(0)
+    plain = P.LightningDiT(**P.model_kwargs(a))
+    for prm in plain.final_layer.parameters():  # zero-init head would make every output 0
+        torch.nn.init.normal_(prm, std=0.1)
+    plain.eval()
+    plain.forward = plain.forward_flexible
+    plain.has_loop_fuse = False
+    sd = {k: v.clone() for k, v in plain.state_dict().items()}
+    if perturb:
+        k = sorted(k for k in sd if k.startswith('blocks.1.') and k.endswith('weight'))[0]
+        sd[k] += 0.05  # the 'released' weights differ from the reference model
+    g = torch.Generator().manual_seed(1)
+    lq, noise = torch.randn(2, 4, 8, 8, generator=g), torch.randn(2, 4, 8, 8, generator=g)
+    z = [torch.randn(2, 16, 16, generator=g)]
+    monkeypatch.setattr(AE, 'resolve_checkpoint', lambda ck: ('w', 'j', 'tiny'))
+    monkeypatch.setattr(AE, 'Pipeline', lambda *x, **k: argparse.Namespace(model=plain, args=a))
+    monkeypatch.setattr(AE, 'load_file', lambda w: sd)
+    monkeypatch.setattr(AE, 'iter_data', lambda specs, bs: iter([('toy', [0, 1], [None, None], 1)]))
+    monkeypatch.setattr(AE, 'onestep_inputs', lambda *x: (None, lq, z, noise))
+    out = tmp_path / 'eq.json'
+    monkeypatch.setattr(sys, 'argv', ['assert_equivalence.py', '--device', 'cpu', '--loops', '1', '2', '4',
+                                      '--out', str(out)])
+    return AE, out
+
+
+def test_assert_equivalence_main_pass(monkeypatch, tmp_path):
+    AE, out = _equivalence_setup(monkeypatch, tmp_path, perturb=False)
+    with torch._dynamo.config.patch(disable=True), pytest.raises(SystemExit) as e:  # no compile on CPU
+        AE.main()
+    assert e.value.code == 0
+    r = json.loads(out.read_text())
+    assert r['pass'] is True and r['n_images'] == 2
+    assert all(v == 0.0 for v in r['max_abs_out_diff'].values())
+
+
+def test_assert_equivalence_main_fail(monkeypatch, tmp_path):
+    AE, out = _equivalence_setup(monkeypatch, tmp_path, perturb=True)
+    with torch._dynamo.config.patch(disable=True), pytest.raises(SystemExit) as e:
+        AE.main()
+    assert e.value.code == 1
+    r = json.loads(out.read_text())
+    assert r['pass'] is False and all(v > 0 for v in r['max_abs_out_diff'].values())
+
+
+@pytest.mark.parametrize('script', ['eval_looped.py', 'stage0/assert_equivalence.py', 'stage0/block_probe.py',
+                                    'stage0/repeat_skip.py', 'stage0/teacher_gap.py',
+                                    'stage0/crosscheck_upstream.py', 'stage0/repro_variants.py'])
+def test_script_help_runs(script):
+    import subprocess
+    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', TORCHDYNAMO_DISABLE='1')
+    r = subprocess.run([sys.executable, script, '--help'], cwd=ROOT, env=env, capture_output=True,
+                       text=True, timeout=300)
+    assert r.returncode == 0 and 'usage' in r.stdout, r.stderr[-2000:]

codex
### EV-01 — RESOLVED

Version-1 manifests now fail without explicit consent, naming the summary and missing `save_images` provenance at [eval_looped.py:98](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:98). With `--accept_legacy`, `batch_size` is recovered from the summary and every comparable key is checked; only the historically unavailable `save_images` field is excluded at [eval_looped.py:102](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:102). Mismatches still exit nonzero at [eval_looped.py:105](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:105).

The test reconstructs version-1 summaries, verifies refusal without the flag, acceptance with it, and rejection of a mismatched summary-level batch size at [test_eval_core.py:348](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_eval_core.py:348). Version-2 comparison remains unchanged and includes both `batch_size` and `save_images` at [eval_looped.py:64](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:64).

### EV-06 — RESOLVED

Tolerance remains restricted to finite, nonnegative values at [assert_equivalence.py:38](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:38), while `passes()` rejects every non-finite or over-tolerance difference at [assert_equivalence.py:28](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:28). The helper now reaches the real verdict, JSON write, and process exit at [assert_equivalence.py:70](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:70).

The new PASS and FAIL tests invoke `AE.main()` directly and validate its real exit code and written JSON at [test_eval_core.py:417](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_eval_core.py:417) and [test_eval_core.py:427](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_eval_core.py:427). Only checkpoint, pipeline, and input loading are mocked at [test_eval_core.py:406](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_eval_core.py:406); the verdict helper, writer, and exit path are not mocked. The PASS verdict also establishes that hidden-state differences are zero, because they participate in `passes()`.

### EV-R3-01 — RESOLVED

The diagnostic dictionary is now named `per_pass` at [assert_equivalence.py:65](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:65), leaving the `passes()` helper callable at line 70. The formerly unconditional `TypeError` is removed.

I also reviewed every scoped `main()` and its execution guard. No other top-level helper is shadowed by a local in `main`, and all executable entrypoints call `main()`. The parametrized smoke test covers `eval_looped.py` and all six executable `stage0` scripts at [test_eval_core.py:436](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_eval_core.py:436). The scoped suite completed with `31 passed`.

### Regressions

None. The only round-4 production changes are the version-1 resume gate and the `per_pass` rename; neither changes generated pixels or metric values. Version-2 resume behavior is unchanged, while version-1 acceptance now requires explicit `--accept_legacy` and still enforces all comparable fields.

### New issues

None.

G2E-R4-VERDICT-Q9L2: PASS
tokens used
77,652
### EV-01 — RESOLVED

Version-1 manifests now fail without explicit consent, naming the summary and missing `save_images` provenance at [eval_looped.py:98](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:98). With `--accept_legacy`, `batch_size` is recovered from the summary and every comparable key is checked; only the historically unavailable `save_images` field is excluded at [eval_looped.py:102](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:102). Mismatches still exit nonzero at [eval_looped.py:105](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:105).

The test reconstructs version-1 summaries, verifies refusal without the flag, acceptance with it, and rejection of a mismatched summary-level batch size at [test_eval_core.py:348](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_eval_core.py:348). Version-2 comparison remains unchanged and includes both `batch_size` and `save_images` at [eval_looped.py:64](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:64).

### EV-06 — RESOLVED

Tolerance remains restricted to finite, nonnegative values at [assert_equivalence.py:38](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:38), while `passes()` rejects every non-finite or over-tolerance difference at [assert_equivalence.py:28](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:28). The helper now reaches the real verdict, JSON write, and process exit at [assert_equivalence.py:70](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:70).

The new PASS and FAIL tests invoke `AE.main()` directly and validate its real exit code and written JSON at [test_eval_core.py:417](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_eval_core.py:417) and [test_eval_core.py:427](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_eval_core.py:427). Only checkpoint, pipeline, and input loading are mocked at [test_eval_core.py:406](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_eval_core.py:406); the verdict helper, writer, and exit path are not mocked. The PASS verdict also establishes that hidden-state differences are zero, because they participate in `passes()`.

### EV-R3-01 — RESOLVED

The diagnostic dictionary is now named `per_pass` at [assert_equivalence.py:65](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:65), leaving the `passes()` helper callable at line 70. The formerly unconditional `TypeError` is removed.

I also reviewed every scoped `main()` and its execution guard. No other top-level helper is shadowed by a local in `main`, and all executable entrypoints call `main()`. The parametrized smoke test covers `eval_looped.py` and all six executable `stage0` scripts at [test_eval_core.py:436](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_eval_core.py:436). The scoped suite completed with `31 passed`.

### Regressions

None. The only round-4 production changes are the version-1 resume gate and the `per_pass` rename; neither changes generated pixels or metric values. Version-2 resume behavior is unchanged, while version-1 acceptance now requires explicit `--accept_legacy` and still enforces all comparable fields.

### New issues

None.

G2E-R4-VERDICT-Q9L2: PASS
