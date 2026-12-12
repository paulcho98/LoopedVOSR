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


def check_stem_sets(res_a, res_b):
    """Both runs must have been asked for the same recorded image set; returns whether it is the full set."""
    if res_a.get('expected_stems') is None or res_b.get('expected_stems') is None:
        raise ValueError('a run has no recorded expected image set')
    if res_a['expected_stems'] != res_b['expected_stems']:
        raise ValueError('runs were asked for different image sets')
    return bool(res_a.get('full_set') and res_b.get('full_set'))


def compare_tair(res_a, res_b, mode='e2e_none', n_boot=10000, seed=0, same_checkpoint=True,
                 allow_unverified=False, allow_unlinked=False, paths=(None, None)):
    for k in ('spotter', 'dataset'):
        if res_a[k] != res_b[k]:
            raise ValueError(f'runs differ in {k}: {res_a[k]} vs {res_b[k]}')
    for r in (res_a, res_b):
        if mode not in r['modes'] or (mode == 'e2e_full' and r.get('lexicon_invalid')):
            raise ValueError(f'{mode} is not available in a run (lexicon invalid or not scored)')
    checks = check_pairing(res_a, res_b, same_checkpoint, allow_unverified, allow_unlinked)
    checks['full_set'] = check_stem_sets(res_a, res_b)
    ma, mb = res_a['modes'][mode], res_b['modes'][mode]
    pa = {r['stem']: r for r in ma['per_image']}
    pb = {r['stem']: r for r in mb['per_image']}
    images = set(res_a['expected_stems'])  # the recorded image set (the whole dataset for real runs)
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
    for r in (res_a, res_b):
        if not r.get('reportable'):
            raise ValueError('a region run is not reportable (CPU smoke run)')
        if not r.get('linked'):
            raise ValueError('a region run has no linked eval_looped unit; unlinked results are not comparable')
        if not (r.get('unit') or {}).get('identity'):
            # no override admits this: a region comparison never includes an unidentified checkpoint
            raise ValueError('a region run has no checkpoint identity; unidentified region results are '
                             'not comparable')
    checks = check_pairing(res_a, res_b, same_checkpoint, allow_unverified, allow_unlinked)
    checks['full_set'] = check_stem_sets(res_a, res_b)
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
