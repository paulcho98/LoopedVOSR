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


def check_units(res_a, res_b, same_checkpoint=True, allow_unverified=False):
    """Both runs must come from eval_looped units with a checkpoint identity, the same seed, steps and
    colour fix, and (same_checkpoint) the same identity. Returns identity_verified."""
    ua, ub = res_a.get('unit'), res_b.get('unit')
    if not (ua and ub and ua['identity'] and ub['identity']):
        if allow_unverified:
            return False
        raise ValueError('a run has no eval_looped unit identity; pass allow_unverified=True to compare anyway')
    for k in ('seed', 'n_steps', 'color_fix', 'dataset'):
        if ua[k] != ub[k]:
            raise ValueError(f'runs come from units with different {k}: {ua[k]} vs {ub[k]}')
    if same_checkpoint and ua['identity'] != ub['identity']:
        raise ValueError('runs come from different checkpoints')
    return True


def compare_tair(res_a, res_b, mode='e2e_none', n_boot=10000, seed=0, same_checkpoint=True, allow_unverified=False):
    for k in ('spotter', 'dataset'):
        if res_a[k] != res_b[k]:
            raise ValueError(f'runs differ in {k}: {res_a[k]} vs {res_b[k]}')
    verified = check_units(res_a, res_b, same_checkpoint, allow_unverified)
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
    return {'spotter': res_a['spotter'], 'dataset': ds, 'mode': mode, 'identity_verified': verified,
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


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--a', required=True, help='result.json of run A (e.g. 1 pass)')
    p.add_argument('--b', required=True, help='result.json of run B')
    p.add_argument('--mode', default='e2e_none', choices=['e2e_none', 'e2e_full'])
    p.add_argument('--n_boot', type=int, default=10000)
    p.add_argument('--out', default=None)
    p.add_argument('--control', action='store_true', help='B is a different (control) checkpoint')
    p.add_argument('--allow_unverified_identity', action='store_true')
    a = p.parse_args(argv)
    with open(a.a) as f:
        ra = json.load(f)
    with open(a.b) as f:
        rb = json.load(f)
    res = compare_tair(ra, rb, a.mode, a.n_boot, same_checkpoint=not a.control,
                       allow_unverified=a.allow_unverified_identity)
    print(json.dumps({k: res[k] for k in ('spotter', 'dataset', 'mode', 'e2e_hmean_diff')}, indent=1))
    print(json.dumps(res['transitions']['all'], indent=1))
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(res, f, indent=1, allow_nan=False)
    return res


if __name__ == '__main__':
    main()
