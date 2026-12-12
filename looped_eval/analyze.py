"""Paired gains between finished evaluation units, with a cluster bootstrap over source images.

For a metric Q oriented so that higher is better (LPIPS, DISTS, NIQE are negated), image i and seed s:
  d_{i,s} = Q(B) - Q(A)
where (A, B) is either a pass-count transition on the same checkpoint (default 1->2, 2->4, 4->8,
8->16, 1->4) or "looped checkpoint at K passes" versus "control checkpoint at 1 pass". The same
image and seed means the same input and noise. d_i = mean over seeds; the estimate is the mean of
d_i over images; its 95% interval is a percentile bootstrap that resamples SOURCE images (clusters,
see source_of: SA-Text 986 sources, Real-Text 235 source photos, RealSR 100, ScreenSR 130).
'satext_all' pools the SA-Text levels given: its units are (level, image) and a resampled source
brings all its crops at all levels. Units are paired only if dataset, seed, steps, colour fix, limit,
image count, pair-list hash (when both have manifests) and the (index, stem) row lists agree.
Checkpoint identity: every side of a comparison must have ONE (weights_sha256, args_json_sha256)
across all its seeds and datasets, and the two pass counts of a same-checkpoint transition must have
the same identity. Units without a manifest carry no identity and are refused unless
--allow_unverified_identity is given; results then say identity_verified: false.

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


# Source image of a crop, by dataset. A stem matching no known form is an error.
SOURCE_PATTERNS = {
    'satext': re.compile(r'^(sa_\d+)_crop_\d+$'),                          # sa_<id>_crop_<n>
    'realtext': re.compile(r'^(.+?)_(?:x4(?:_\d+)?|HR)_crop_\d+$'),         # <cam>_<id>_{x4[_<tile>]|HR}_crop_<n>
    'realsr': re.compile(r'^((?:Canon|Nikon)_\d+)_LR4$'),                    # one crop per photo
    'screensr': re.compile(r'^(\d{3})$'),                                    # one image per pair
}


def source_of(stem, dataset):
    family = 'satext' if dataset.startswith('satext') else dataset
    m = SOURCE_PATTERNS[family].match(stem)
    if m is None:
        raise ValueError(f'{dataset}: stem {stem!r} matches no known source form')
    return m.group(1)


def identity(summary):
    """(weights_sha256, args_json_sha256) of a unit, or None without a manifest."""
    m = summary.get('manifest')
    return (m['weights_sha256'], m['args_json_sha256']) if m else None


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
    """side = (tag, n_loops). Returns (stems, {metric: (n_images,) seed-averaged d_i}, seeds_used,
    identities of side A, identities of side B) or None if either side has no finished unit for any
    seed. Raises PairingError on disagreement."""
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
    ids_a = {identity(units[s][0][0]) for s in seeds}
    ids_b = {identity(units[s][1][0]) for s in seeds}
    # average over the seeds where the metric exists (NIQE/MANIQA: first seed only)
    return stems, {m: np.mean(v, axis=0) for m, v in d.items()}, {m: len(v) for m, v in d.items()}, ids_a, ids_b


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


def check_identities(name, side_a, side_b, ids_a, ids_b, allow_unverified):
    """One identity per side; equal identities for a same-tag transition. Returns identity_verified.

    The identities that ARE known must be consistent in every case, with or without the override:
    --allow_unverified_identity only admits units that carry no identity (None); it never lets two
    known, different checkpoints be averaged or compared as one."""
    known_a, known_b = ids_a - {None}, ids_b - {None}
    if len(known_a) > 1 or len(known_b) > 1:
        raise PairingError(f'{name}: a side mixes checkpoints across seeds/datasets '
                           f'({len(known_a)} and {len(known_b)} known identities)')
    if side_a[0] == side_b[0] and known_a and known_b and known_a != known_b:
        raise PairingError(f'{name}: the two pass counts of tag {side_a[0]} come from different checkpoints')
    if None in ids_a or None in ids_b:
        if not allow_unverified:
            raise PairingError(f'{name}: units without a manifest (no checkpoint identity); '
                               f'pass --allow_unverified_identity to compare them anyway')
        return False
    return True


def analyze(a):
    results = []
    for name, side_a, side_b in comparisons(a.tag, a.control, a.transitions, a.control_loops):
        pooled = {}  # satext_all: metric -> (values, clusters)
        got_all = {}
        for ds in a.datasets:
            got = paired_diffs(a.root, side_a, side_b, ds, a.seeds, a.n_steps, a.color_fix, a.limit, a.metrics)
            if got is not None:
                got_all[ds] = got
        if not got_all:
            continue
        verified = check_identities(name, side_a, side_b, set().union(*(g[3] for g in got_all.values())),
                                    set().union(*(g[4] for g in got_all.values())), a.allow_unverified_identity)
        for ds, (stems, d, nseeds, _, _) in got_all.items():
            clusters = [source_of(s, ds) for s in stems]
            for m in a.metrics:
                if m not in d:
                    continue
                r = cluster_bootstrap(d[m], clusters, a.n_boot, a.boot_seed)
                results.append({'comparison': name, 'dataset': ds, 'metric': m, 'n_seeds': nseeds[m],
                                'identity_verified': verified, **r})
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
                                    'n_seeds': None, 'identity_verified': verified, **r})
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
    p.add_argument('--allow_unverified_identity', action='store_true',
                   help='compare units without manifests (no checkpoint identity); marked in the output')
    return p.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    results = analyze(a)
    print(f'{"comparison":40s} {"dataset":11s} {"metric":7s} {"mean":>9s} {"95% CI":>21s} {"imgs":>5s} {"srcs":>5s}')
    for r in results:
        print(f'{r["comparison"]:40s} {r["dataset"]:11s} {r["metric"]:7s} {r["mean"]:+9.4f} '
              f'[{r["lo"]:+9.4f}, {r["hi"]:+9.4f}] {r["n_units"]:5d} {r["n_clusters"]:5d}'
              + ('' if r['identity_verified'] else '  IDENTITY NOT VERIFIED'))
    if a.out:
        with open(a.out, 'w') as f:
            json.dump({'args': vars(a), 'oriented': 'higher is better (lpips, dists, niqe negated)',
                       'results': results}, f, indent=1, allow_nan=False)
    return results


if __name__ == '__main__':
    main()
