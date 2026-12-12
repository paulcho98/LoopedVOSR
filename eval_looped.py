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
from looped_eval.ocr_tair import TAIR_DATASETS, expected_files, image_dir_fingerprint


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
    ex = summary.get('export')
    if ex and not os.path.isdir(ex['dir']):  # died between the summary write and the rename
        part = ex['dir'] + '.partial'
        if not (os.path.isdir(part) and image_dir_fingerprint(part, sorted(os.listdir(part))) == ex['sha256']):
            raise SystemExit(f'{path}: its export {ex["dir"]} is missing and no matching .partial exists')
        finish_export(ex)
        print(f'finished interrupted export: {ex["dir"]}')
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


def check_export(partial, dataset, stems):
    """Checks the exported names against what the TAIR coco json lists (all of them for a full unit,
    a subset with --limit) and returns the export record stored in the unit summary: final directory,
    image count and content hash (looped_eval.ocr_tair.image_dir_fingerprint). The OCR runners verify
    this hash before scoring."""
    have = sorted(os.listdir(partial))
    assert have == sorted(s + '.png' for s in stems), f'{partial}: unexpected export contents'
    if dataset in TAIR_DATASETS:
        expected = expected_files(dataset)
        assert set(have) <= set(expected), f'{partial}: names not in the TAIR coco json'
        assert len(stems) < len(expected) or have == expected, f'{partial}: export incomplete vs coco json'
    return {'dir': partial[:-len('.partial')], 'n_images': len(have), 'sha256': image_dir_fingerprint(partial, have)}


def finish_export(export):
    """Renames <dir>.partial into place: done AFTER the unit summary (with the hash) is written. If the
    process dies in between, the next run finishes the rename (see unit_done)."""
    os.replace(export['dir'] + '.partial', export['dir'])
    return export['dir']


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
    export_dir = {cf: start_export(out_base, names[cf]) for cf in cfs} if (a.export_images and seed == 0) else None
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
            summary['export'] = check_export(export_dir[cf], dataset, [p[0] for p in pairs])
        atomic_write(os.path.join(out_base, names[cf] + '.jsonl'),
                     ''.join(json.dumps(r, allow_nan=False) + '\n' for r in rows[cf]))
        atomic_write(os.path.join(out_base, names[cf] + '.summary.json'),
                     json.dumps(summary, indent=1, allow_nan=False))
        if export_dir:
            finish_export(summary['export'])  # last: a finished export always has its summary and hash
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
