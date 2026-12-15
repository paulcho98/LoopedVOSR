"""Recurrent-only paired analysis of finished asr.eval_asr units (no control arm).

For every evaluation set (a unit root <out_dir>/<tag>/<protocol> plus its protocol manifest), family and
scale, with one checkpoint and one noise seed:

* raw means of each metric at every exit K (source-weighted: crops averaged within a source, then sources
  averaged with equal weight; the metric's own units, unsigned);
* paired gains between exits (default 1->2, 2->4, 1->4), oriented so that POSITIVE = BETTER
  (lpips, dists, niqe are negated), formed per crop first; reported as the source-weighted mean with a
  95% percentile bootstrap over SOURCES (default 10,000 resamples, fixed seed; one resample matrix per
  source list, i.e. shared by every cell, metric and contrast of a set), plus the median over crops, the
  share of crops that improve (gain > 0) and the number of ties (gain == 0);
* the scale interaction: per crop, gain at scale s minus gain at the reference scale (default x4), same
  family, same crop, same bootstrap.

Refusals (errors, nothing written): a unit that fails asr.eval_asr.load_unit; units of more than one
checkpoint identity (weights SHA-256, args.json SHA-256, readout step, weight kind) anywhere in the
analysis; a set whose units differ in evaluation settings (protocol fingerprint, geometry, noise rule,
tiles, step count, colour fix, evaluator code, batch size); a unit evaluated on another protocol manifest;
rows that are not exactly the protocol cell's pairs (membership and identity); pair sets that differ
across K; a crop whose identity differs between scales in an interaction.

Partial grids are fine: a (family, scale) cell is analysed when all requested exits are present, every
other protocol cell is listed under 'missing' with the absent exits; an interaction needs both cells.

    PYTHONPATH=<clone> python analyze_recurrent.py \
        --set satext100 <eval>/satext100/<tag>/controlled <protocols>/satext100/protocol.json \
        [--set ...] [--seed 0] [--exits 1 2 4] [--metrics psnr_y ssim_y lpips dists musiq] \
        [--bootstrap 10000] [--boot_seed 0] [--ref_scale x4] --out_json a.json --out_txt a.txt

    PYTHONPATH=<clone> python analyze_recurrent.py --self_test      # CPU, synthetic units under $TMPDIR
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

LOWER_IS_BETTER = {'lpips', 'dists', 'niqe'}
DEFAULT_METRICS = ('psnr_y', 'ssim_y', 'lpips', 'dists', 'musiq')
IDENTITY_KEYS = ('weights_sha256', 'args_json_sha256', 'readout_step', 'weights_kind')
SET_SETTINGS = ('eval_version', 'protocol', 'protocol_version', 'protocol_fingerprint', 'geometry', 'noise', 'tiles',
                'n_steps', 'color_fix', 'evaluator_code_sha256', 'batch_size', 'model_role')
GLOBAL_SETTINGS = ('eval_version', 'geometry', 'noise', 'tiles', 'n_steps', 'color_fix', 'evaluator_code_sha256',
                   'model_role')


class AnalysisError(ValueError):
    pass


def sign(metric):
    return -1.0 if metric in LOWER_IS_BETTER else 1.0


def contrasts(exits):
    """[(name, a, b)]: adjacent exits and first->last (gain of going from K=a to K=b)."""
    ex = sorted(exits)
    out = [(f'{a}->{b}', a, b) for a, b in zip(ex[:-1], ex[1:])]
    if len(ex) > 2:
        out.append((f'{ex[0]}->{ex[-1]}', ex[0], ex[-1]))
    return out


def _single(values, what):
    vals = {json.dumps(v, sort_keys=True) for v in values}
    if len(vals) != 1:
        raise AnalysisError(f'{what}: expected one value, found {sorted(vals)[:4]}')
    return json.loads(vals.pop())


# ----------------------------------------------------------------------------- loading and validation

def load_set(label, root, protocol_path, seed, exits, color_fix):
    """Discovers (asr.analyze_asr.load_units) and validates (asr.eval_asr.load_unit) the units of one set.
    Returns dict(label, protocol, units {(family, scale, K): (manifest, rows)}, complete cells, missing,
    ignored)."""
    from asr.analyze_asr import load_units, AnalysisError as AE
    from asr.eval_asr import load_unit, UnitError
    from asr.protocol import load_protocol
    try:
        protocol = load_protocol(protocol_path, verify_files=False)
    except ValueError as e:
        raise AnalysisError(f'{label}: protocol manifest refused: {e}')
    try:
        paths, ignored = load_units(root, color_fix)
    except AE as e:
        raise AnalysisError(f'{label}: {e}')
    units = {}
    for (fam, sid, sd, K), sm in sorted(paths.items()):
        if sd != seed or K not in exits:
            ignored.append(os.path.relpath(sm, root))
            continue
        try:
            man, rows = load_unit(sm)
        except (UnitError, ValueError) as e:
            raise AnalysisError(f'{label}: {e}')
        if (man['family'], man['scale_id'], man['seed'], man['K']) != (fam, sid, sd, K):
            raise AnalysisError(f'{sm}: path and manifest disagree')
        units[(fam, sid, K)] = (man, rows)
    if not units:
        raise AnalysisError(f'{label}: no finished unit for seed {seed}, exits {exits} under {root}')
    mans = [m for m, _ in units.values()]
    settings = {k: _single([m.get(k) for m in mans], f'{label}: evaluation setting {k}') for k in SET_SETTINGS}
    if settings['protocol_fingerprint'] != protocol['fingerprint']:
        raise AnalysisError(f'{label}: the units were evaluated on another protocol manifest (fingerprint differs)')
    proto_cells = sorted({(p['family'], p['scale_id']) for p in protocol['pairs']})
    unknown = sorted({(f, s) for (f, s, _) in units} - set(proto_cells))
    if unknown:
        raise AnalysisError(f'{label}: units for cells the protocol does not have: {unknown}')
    complete, missing, not_run = [], [], []
    for c in proto_cells:
        absent = [K for K in exits if (c[0], c[1], K) not in units]
        if len(absent) == len(exits):
            not_run.append(f'{c[0]}/{c[1]}')          # no unit at any requested K
        elif absent:
            missing.append({'cell': f'{c[0]}/{c[1]}', 'missing_K': absent})   # started, incomplete
        else:
            complete.append(c)
    return {'label': label, 'root': os.path.abspath(root), 'protocol': protocol, 'protocol_path': os.path.abspath(protocol_path),
            'units': units, 'settings': settings, 'complete': complete, 'missing': missing, 'not_evaluated': not_run,
            'ignored': sorted(ignored)}


def check_identity(sets):
    """One checkpoint identity and one set of global settings over every loaded unit of every set."""
    mans = [m for st in sets for m, _ in st['units'].values()]
    ident = {k: _single([m.get(k) for m in mans], f'checkpoint identity {k}') for k in IDENTITY_KEYS}
    glob = {k: _single([m.get(k) for m in mans], f'evaluation setting {k}') for k in GLOBAL_SETTINGS}
    return ident, glob


def cell_table(st, cell, exits, metrics):
    """{(source, crop, draw): {'id': identity, K: {metric: value}}} for one complete cell, after the
    membership / identity / pair-set checks. Returns (table, metrics available in every exit)."""
    from asr.analyze_asr import protocol_pairs
    from asr.eval_asr import PAIR_IDENTITY
    try:
        expected = protocol_pairs(st['protocol'], [cell])[cell]
    except Exception as e:
        raise AnalysisError(f'{st["label"]} {cell}: {e}')
    table, pid_sets = {}, {}
    avail = None
    for K in exits:
        man, rows = st['units'][(cell[0], cell[1], K)]
        avail = set(man['metrics']) if avail is None else avail & set(man['metrics'])
        pids = set()
        for r in rows:
            ident = tuple(json.dumps(r[k]) for k in PAIR_IDENTITY)
            if expected.get(r['pair_id']) != ident:
                raise AnalysisError(f'{st["label"]} {cell[0]}/{cell[1]} K={K}: row {r["pair_id"]} is not that protocol '
                                    f'pair (membership or identity differs)')
            if r['pair_id'] in pids:
                raise AnalysisError(f'{st["label"]} {cell[0]}/{cell[1]} K={K}: duplicated row {r["pair_id"]}')
            pids.add(r['pair_id'])
            key = (r['source_id'], r['crop_id'], r['draw'])
            ent = table.setdefault(key, {'id': ident})
            if ent['id'] != ident:
                raise AnalysisError(f'{st["label"]} {cell[0]}/{cell[1]}: crop {key} has another identity at K={K}')
            if K in ent:
                raise AnalysisError(f'{st["label"]} {cell[0]}/{cell[1]} K={K}: two rows for {key}')
            ent[K] = {m: float(r[m]) for m in man['metrics']}
        pid_sets[K] = frozenset(pids)
        if man['pairs_sha256'] != st['units'][(cell[0], cell[1], exits[0])][0]['pairs_sha256']:
            raise AnalysisError(f'{st["label"]} {cell[0]}/{cell[1]}: pair digest differs between K={exits[0]} and K={K}')
    if len(set(pid_sets.values())) != 1:
        raise AnalysisError(f'{st["label"]} {cell[0]}/{cell[1]}: the pair sets differ across K')
    if next(iter(pid_sets.values())) != set(expected):
        raise AnalysisError(f'{st["label"]} {cell[0]}/{cell[1]}: the units do not cover exactly the protocol cell')
    for key, ent in table.items():
        if any(K not in ent for K in exits):
            raise AnalysisError(f'{st["label"]} {cell[0]}/{cell[1]}: crop {key} lacks an exit')
    use = [m for m in metrics if m in avail]
    return table, use


# ----------------------------------------------------------------------------- statistics

def per_source(values, sources):
    """{(source, crop, draw): v} -> array over `sources` (mean over crops and draws within a source)."""
    by = defaultdict(list)
    for (src, _, _), v in values.items():
        by[src].append(v)
    missing = [s for s in sources if s not in by]
    if missing or len(by) != len(sources):
        raise AnalysisError(f'source sets differ (missing {missing[:3]})')
    return np.array([np.mean(by[s]) for s in sources], dtype=np.float64)


def boot_index(n_sources, n_boot, boot_seed):
    """Source resample matrix (n_boot, n_sources) from the clone's keyed bootstrap stream (as asr.analyze_asr)."""
    from asr import streams as S
    return S.np_gen('bootstrap', boot_seed, n_sources).integers(0, n_sources, size=(n_boot, n_sources))


def summarize(per_crop, sources, idx):
    """per_crop {(source, crop, draw): oriented gain} -> mean (source-weighted), 95% CI, median, shares."""
    ps = per_source(per_crop, sources)
    boots = ps[idx].mean(axis=1)
    v = np.array(list(per_crop.values()), dtype=np.float64)
    return {'mean': float(ps.mean()), 'lo95': float(np.percentile(boots, 2.5)), 'hi95': float(np.percentile(boots, 97.5)),
            'median_crop': float(np.median(v)), 'share_improve': float(np.mean(v > 0)), 'n_ties': int(np.sum(v == 0)),
            'n_crops': int(v.size), 'n_sources': len(sources)}


def analyze(sets_spec, seed=0, exits=(1, 2, 4), metrics=DEFAULT_METRICS, n_boot=10000, boot_seed=0, ref_scale='x4',
            color_fix='adain'):
    """sets_spec: [(label, unit_root, protocol_json)]. Returns the result dict."""
    exits = sorted(exits)
    if len(exits) < 2 or len(set(exits)) != len(exits) or any(not isinstance(k, int) or k < 1 for k in exits):
        raise AnalysisError(f'exits must be >= 2 distinct positive ints, got {exits}')
    labels = [s[0] for s in sets_spec]
    if len(labels) != len(set(labels)):
        raise AnalysisError(f'duplicated set labels {labels}')
    sets = [load_set(lb, root, proto, seed, exits, color_fix) for lb, root, proto in sets_spec]
    ident, glob = check_identity(sets)
    con = contrasts(exits)
    res = {'kind': 'zeroshot_recurrent_analysis', 'seed': seed, 'exits': exits, 'contrasts': [c[0] for c in con],
           'orientation': 'gain = sign * (metric at K=b - metric at K=a), sign = -1 for ' + ', '.join(sorted(LOWER_IS_BETTER)),
           'aggregation': 'crops (and draws) averaged within source, sources weighted equally',
           'bootstrap': {'resamples': n_boot, 'seed': boot_seed, 'unit': 'source', 'interval': 'percentile 95%',
                         'stream': "asr.streams.np_gen('bootstrap', seed, n_sources)"},
           'reference_scale': ref_scale, 'checkpoint': ident, 'settings': glob, 'sets': {}}
    for st in sets:
        out = {'unit_root': st['root'], 'protocol': st['protocol_path'], 'protocol_fingerprint': st['protocol']['fingerprint'],
               'batch_size': st['settings']['batch_size'], 'missing': st['missing'],
               'not_evaluated': st['not_evaluated'], 'ignored_units': st['ignored'],
               'cells': {}, 'interactions': {}}
        tables = {}
        for cell in st['complete']:
            table, use = cell_table(st, cell, exits, metrics)
            tables[cell] = (table, use)
        for x in st['missing']:   # incomplete cell: its available exits must still pass every check (R1 ZS-03)
            fam, sid = x['cell'].split('/', 1)
            cell_table(st, (fam, sid), [K for K in exits if K not in x['missing_K']], metrics)
        idx_cache = {}
        for cell, (table, use) in tables.items():
            sources = sorted({k[0] for k in table})
            idx = idx_cache.setdefault(len(sources), boot_index(len(sources), n_boot, boot_seed))
            raw = {m: {str(K): float(per_source({k: e[K][m] for k, e in table.items()}, sources).mean()) for K in exits}
                   for m in use}
            gains = {m: {name: summarize({k: sign(m) * (e[b][m] - e[a][m]) for k, e in table.items()}, sources, idx)
                         for name, a, b in con} for m in use}
            out['cells'][f'{cell[0]}/{cell[1]}'] = {'n_crops': len(table), 'n_sources': len(sources), 'metrics': use,
                                                    'raw_means': raw, 'gains': gains}
        for (fam, sid), (table, use) in sorted(tables.items()):
            if sid == ref_scale or (fam, ref_scale) not in tables:
                continue
            ref_table, ref_use = tables[(fam, ref_scale)]
            if set(table) != set(ref_table):
                raise AnalysisError(f'{st["label"]} {fam}: crops at {sid} differ from {ref_scale}')
            for k in table:   # same crop identity (source, crop, draw, HR, noise index) at both scales
                a, b = json.loads(table[k]['id'][5]), json.loads(ref_table[k]['id'][5])
                na, nb = json.loads(table[k]['id'][6]), json.loads(ref_table[k]['id'][6])
                if a != b or na != nb:
                    raise AnalysisError(f'{st["label"]} {fam}: crop {k} has another HR or noise index at {sid} and {ref_scale}')
            sources = sorted({k[0] for k in table})
            idx = idx_cache.setdefault(len(sources), boot_index(len(sources), n_boot, boot_seed))
            inter = {}
            for m in [m for m in use if m in ref_use]:
                s = sign(m)
                inter[m] = {name: summarize({k: s * (table[k][b][m] - table[k][a][m]) - s * (ref_table[k][b][m] - ref_table[k][a][m])
                                             for k in table}, sources, idx) for name, a, b in con}
            out['interactions'][f'{fam}/{sid}-{ref_scale}'] = inter
        if not tables:
            out['note'] = 'no complete cell'
        res['sets'][st['label']] = out
    return res


# ----------------------------------------------------------------------------- text table

def _scale_key(cellname):
    fam, sid = cellname.split('/', 1)
    try:
        return fam, float(sid.lstrip('x'))
    except ValueError:
        return fam, float('inf')


def fmt_table(res):
    L = [f'Recurrent-only zero-shot analysis: seed {res["seed"]}, exits {res["exits"]}; gains oriented positive = better '
         f'(lpips/dists negated); mean = source-weighted, [95% bootstrap over sources, {res["bootstrap"]["resamples"]}], '
         f'med = median over crops, imp = share of crops with gain > 0',
         f'checkpoint: weights {res["checkpoint"]["weights_sha256"][:12]} args {res["checkpoint"]["args_json_sha256"][:12]} '
         f'step {res["checkpoint"]["readout_step"]} {res["checkpoint"]["weights_kind"]}; colour fix {res["settings"]["color_fix"]}']
    cn = res['contrasts']

    def g(d, m):
        q = 3 if m in ('psnr_y', 'psnr_rgb', 'psnr_yiq', 'musiq') else 5
        return (f'{d["mean"]:+.{q}f} [{d["lo95"]:+.{q}f},{d["hi95"]:+.{q}f}] med {d["median_crop"]:+.{q}f} '
                f'imp {d["share_improve"]:.2f}')
    for label, st in res['sets'].items():
        L.append('')
        L.append(f'=== {label}  ({st["protocol"]})')
        for cell in sorted(st['cells'], key=_scale_key):
            c = st['cells'][cell]
            if not c['metrics']:
                L.append(f'--- {cell}: none of the requested metrics in its units')
                continue
            L.append(f'--- {cell}: {c["n_crops"]} crops, {c["n_sources"]} sources')
            L.append(f'  {"metric":<7} ' + ' '.join(f'{"K=" + k:>9}' for k in c['raw_means'][c['metrics'][0]]) + '  | '
                     + ' | '.join(f'gain {n}' for n in cn))
            for m in c['metrics']:
                L.append(f'  {m:<7} ' + ' '.join(f'{v:9.4f}' for v in c['raw_means'][m].values()) + '  | '
                         + ' | '.join(g(c['gains'][m][n], m) for n in cn))
        if st['interactions']:
            L.append(f'--- scale interaction: per crop gain at s minus gain at {res["reference_scale"]} (positive = more benefit at s)')
            for name in sorted(st['interactions'], key=lambda n: _scale_key(n.split('-')[0])):
                for m, d in st['interactions'][name].items():
                    L.append(f'  {name:<18} {m:<7} ' + ' | '.join(f'{n}: ' + g(d[n], m) for n in cn))
        if st['missing']:
            L.append('--- INCOMPLETE (not analysed): ' + ', '.join(f'{x["cell"]} K{x["missing_K"]}' for x in st['missing']))
        if st['not_evaluated']:
            L.append('--- not evaluated (no unit at any K): ' + ', '.join(st['not_evaluated']))
    return '\n'.join(L) + '\n'


# ----------------------------------------------------------------------------- self-test

def _write_unit(root, protocol, fam, sid, seed, K, rows_vals, weight_info, metrics, batch_size=8, shuffle=False):
    """A finished unit exactly as asr.eval_asr.evaluate publishes it (manifest from unit_manifest, rows in
    run_unit's format, JSONL SHA-256 in the summary). shuffle: rows in a (K, scale)-dependent order (rotated by
    an amount depending on K, reversed at x8), so positional pairing across units would mismatch crops."""
    from asr.eval_asr import unit_manifest, unit_paths, _norm, _sha256_bytes
    pairs = [p for p in protocol['pairs'] if p['family'] == fam and p['scale_id'] == sid]
    man = _norm(unit_manifest(protocol, fam, sid, pairs, seed, K, 'adain', metrics, weight_info, batch_size,
                              'recurrent', 'c' * 64))
    rows = []
    for p in pairs:
        r = {k: p[k] for k in ('pair_id', 'source_id', 'crop_id', 'draw', 'noise_index', 'family', 'scale_id', 'lr_hw',
                               'hr_hw', 'lr_sha256', 'hr_sha256')}
        r.update(seed=seed, K=K, canvas_hw=[512, 512], **rows_vals(p, K))
        rows.append(r)
    if shuffle and rows:
        r0 = {1: 1, 2: 2, 4: 3}.get(K, K) % len(rows)
        rows = rows[r0:] + rows[:r0]
        if sid == 'x8':
            rows = rows[::-1]
    d, jl, sm = unit_paths(root, 'tag', protocol['protocol'], fam, sid, seed, K, 'adain')
    os.makedirs(d, exist_ok=True)
    text = ''.join(json.dumps(r) + '\n' for r in rows)
    with open(jl, 'w') as f:
        f.write(text)
    with open(sm, 'w') as f:
        json.dump({'manifest': man, 'n_rows': len(rows), 'jsonl_sha256': _sha256_bytes(text.encode()),
                   'metrics': {m: float(np.mean([r[m] for r in rows])) for m in metrics}}, f)
    return sm


def _cleanup(base):
    """Removes what the self-test wrote under its own temporary folder, file by file (known names only:
    protocol.json, unit .jsonl/.summary.json), then the then-empty folders; anything else stays."""
    for d, _, files in sorted(os.walk(base), key=lambda t: -len(t[0])):
        for f in files:
            if f == 'protocol.json' or f.endswith(('.jsonl', '.summary.json')):
                os.remove(os.path.join(d, f))
        try:
            os.rmdir(d)
        except OSError:
            print(f'left in place (not empty): {d}')


def self_test(n_boot=2000):
    """Synthetic units with known gains (CPU, under $TMPDIR). Raises AssertionError on failure."""
    import hashlib
    import tempfile
    from asr.protocol import finalize, PROTOCOL_VERSION
    from asr import streams as S

    def h(s):
        return hashlib.sha256(s.encode()).hexdigest()
    crops = [('sA', 'sA_c0'), ('sA', 'sA_c1'), ('sB', 'sB_c0'), ('sC', 'sC_c0')]
    pairs = []
    for fam in ('bicubic', 'complex'):
        for sid, s in (('x4', 4.0), ('x8', 8.0)):
            for i, (src, crop) in enumerate(crops):
                lr = 512 // int(s)
                pairs.append({'pair_id': f'{fam}/{sid}/d0/{crop}', 'source_id': src, 'crop_id': crop, 'noise_index': i,
                              'scale_id': sid, 'nominal_scale': s, 'family': fam, 'draw': 0, 'lr_path': f'/x/{crop}_{sid}.png',
                              'hr_path': f'/x/{crop}.png', 'lr_hw': [lr, lr], 'hr_hw': [512, 512], 'realized': [s, s],
                              'lr_sha256': h(f'{fam}{sid}{crop}'), 'hr_sha256': h(crop), 'degradation': None})
    proto = finalize({'kind': 'asr_eval_protocol', 'protocol_version': PROTOCOL_VERSION, 'protocol': 'controlled',
                      'stream_version': S.STREAM_VERSION, 'generator': {'precomputed': True, 'note': 'self-test'},
                      'pairs': pairs, 'missing': []})
    # known values. psnr_y(K) = 20 + (g_crop + e_crop at x8) * step(K), step(1,2,4) = (0, 1, 2);
    # lpips(K) = 0.30 - 0.01 * step(K) for every crop (lower is better: gains must come out POSITIVE).
    # Rows are written in a different order in every unit (shuffle=True): only pairing by identity gives these.
    g = {'sA_c0': 1.0, 'sA_c1': 3.0, 'sB_c0': 4.0, 'sC_c0': -1.0}
    ext = {'sA_c0': 0.5, 'sA_c1': 1.0, 'sB_c0': -0.5, 'sC_c0': 2.0}
    step = {1: 0, 2: 1, 4: 2}
    import functools
    _wu = functools.partial(_write_unit, shuffle=True)

    def vals(p, K):
        extra = ext[p['crop_id']] if p['scale_id'] == 'x8' else 0.0
        return {'psnr_y': 20.0 + (g[p['crop_id']] + extra) * step[K], 'lpips': 0.30 - 0.01 * step[K],
                'dists': 0.20 + 0.02 * step[K]}
    wi = {'weights_sha256': 'a' * 64, 'args_json_sha256': 'b' * 64, 'weights_kind': 'ema', 'readout_step': 15000}
    metrics = ['psnr_y', 'lpips', 'dists']
    base = tempfile.mkdtemp(prefix='zeroshot_selftest_', dir=os.environ.get('TMPDIR'))
    try:
        ppath = os.path.join(base, 'protocol.json')
        with open(ppath, 'w') as f:
            json.dump(proto, f)
        root = os.path.join(base, 'units')
        for fam in ('bicubic', 'complex'):
            for sid in ('x4', 'x8'):
                for K in (1, 2, 4):
                    if (fam, sid, K) == ('complex', 'x8', 4):
                        continue   # partial grid: complex/x8 lacks K=4
                    _wu(root, proto, fam, sid, 0, K, vals, wi, metrics)
        uroot = os.path.join(root, 'tag', 'controlled')
        res = analyze([('syn', uroot, ppath)], n_boot=n_boot)
        st = res['sets']['syn']
        c = st['cells']['bicubic/x4']['gains']
        # source-weighted: sA mean of (1, 3) = 2, sB 4, sC -1 -> (2 + 4 - 1) / 3 = 5/3 per step
        assert abs(c['psnr_y']['1->2']['mean'] - 5 / 3) < 1e-9, c['psnr_y']['1->2']
        assert abs(c['psnr_y']['2->4']['mean'] - 5 / 3) < 1e-9
        assert abs(c['psnr_y']['1->4']['mean'] - 10 / 3) < 1e-9
        assert abs(c['psnr_y']['1->4']['median_crop'] - 4.0) < 1e-9          # crops: 2, 6, 8, -2 -> median 4
        assert abs(c['psnr_y']['1->4']['share_improve'] - 0.75) < 1e-12
        assert c['psnr_y']['1->4']['lo95'] <= 10 / 3 <= c['psnr_y']['1->4']['hi95']
        assert c['psnr_y']['1->4']['lo95'] < c['psnr_y']['1->4']['hi95']
        # sign: lpips falls by 0.01 per step -> gain +0.01; dists rises by 0.02 -> gain -0.02
        assert abs(c['lpips']['1->2']['mean'] - 0.01) < 1e-9 and c['lpips']['1->2']['share_improve'] == 1.0
        assert abs(c['lpips']['1->4']['mean'] - 0.02) < 1e-9
        assert abs(c['dists']['2->4']['mean'] + 0.02) < 1e-9 and c['dists']['2->4']['share_improve'] == 0.0
        raw = st['cells']['bicubic/x4']['raw_means']
        assert abs(raw['lpips']['1'] - 0.30) < 1e-12 and abs(raw['lpips']['4'] - 0.28) < 1e-12   # raw, unsigned
        # interaction x8 - x4: e_crop per step in psnr_y (crop-dependent), 0 for lpips. Per crop 1->2: 0.5, 1, -0.5, 2
        # -> source-weighted (0.75 - 0.5 + 2) / 3 = 0.75, median 0.75, share 0.75; 1->4 doubles
        it = st['interactions']['bicubic/x8-x4']
        assert abs(it['psnr_y']['1->2']['mean'] - 0.75) < 1e-9 and abs(it['psnr_y']['1->4']['mean'] - 1.5) < 1e-9
        assert abs(it['psnr_y']['1->2']['median_crop'] - 0.75) < 1e-9 and abs(it['psnr_y']['1->4']['median_crop'] - 1.5) < 1e-9
        assert abs(it['psnr_y']['1->4']['share_improve'] - 0.75) < 1e-12
        assert abs(it['lpips']['1->4']['mean']) < 1e-12
        # the fixtures really are in different row orders (K and scale)
        def order(fam, sid, K):
            with open(os.path.join(uroot, fam, sid, f'seed0_K{K}_adain.jsonl')) as f:
                return [json.loads(l)['crop_id'] for l in f if l.strip()]
        assert len({tuple(order('bicubic', sd, K)) for sd in ('x4', 'x8') for K in (1, 2, 4)}) == 6
        # partial grid: complex/x8 missing K=4, complex/x4 analysed, no complex interaction
        assert st['missing'] == [{'cell': 'complex/x8', 'missing_K': [4]}], st['missing']
        assert st['not_evaluated'] == [], st['not_evaluated']
        assert 'complex/x4' in st['cells'] and 'complex/x8' not in st['cells']
        assert 'complex/x8-x4' not in st['interactions']
        fmt_table(res)
        # refusal 0 (ZS-03): an incomplete cell whose available exits have different pair sets
        short0 = dict(proto, pairs=[p for p in proto['pairs'] if p['crop_id'] != 'sC_c0'])
        _wu(root, short0, 'complex', 'x8', 0, 2, vals, wi, metrics)
        try:
            analyze([('syn', uroot, ppath)], n_boot=50)
            raise AssertionError('an incomplete cell with differing pair sets was accepted')
        except AnalysisError as ex:
            assert 'pair' in str(ex), ex
        _wu(root, proto, 'complex', 'x8', 0, 2, vals, wi, metrics)
        # refusal 1: another checkpoint identity in one unit
        _wu(root, proto, 'complex', 'x8', 0, 4, vals, dict(wi, weights_sha256='d' * 64), metrics)
        try:
            analyze([('syn', uroot, ppath)], n_boot=50)
            raise AssertionError('a unit of another checkpoint was accepted')
        except AnalysisError as e:
            assert 'weights_sha256' in str(e), e
        _wu(root, proto, 'complex', 'x8', 0, 4, vals, dict(wi, readout_step=10000), metrics)
        try:
            analyze([('syn', uroot, ppath)], n_boot=50)
            raise AssertionError('a unit of another readout step was accepted')
        except AnalysisError as e:
            assert 'readout_step' in str(e), e
        _wu(root, proto, 'complex', 'x8', 0, 4, vals, wi, metrics)      # repaired
        analyze([('syn', uroot, ppath)], n_boot=50)
        # refusal 2: pair set differs across K (a K=2 unit over a one-crop-short subset of the protocol cell)
        short = dict(proto, pairs=[p for p in proto['pairs'] if p['crop_id'] != 'sC_c0'])
        _wu(root, short, 'bicubic', 'x4', 0, 2, vals, wi, metrics)
        try:
            analyze([('syn', uroot, ppath)], n_boot=50)
            raise AssertionError('a unit with another pair set was accepted')
        except AnalysisError as e:
            assert 'pair' in str(e), e
        _wu(root, proto, 'bicubic', 'x4', 0, 2, vals, wi, metrics)
        # refusal 3: a row whose identity differs from the protocol (noise index changed)
        bad = json.loads(json.dumps(proto))
        for p in bad['pairs']:
            if p['crop_id'] == 'sB_c0':
                p['noise_index'] = 99
        _wu(root, bad, 'bicubic', 'x8', 0, 1, vals, wi, metrics)
        try:
            analyze([('syn', uroot, ppath)], n_boot=50)
            raise AssertionError('a row with another identity was accepted')
        except AnalysisError as e:
            assert 'not that protocol pair' in str(e), e
        _wu(root, proto, 'bicubic', 'x8', 0, 1, vals, wi, metrics)
        # refusal 4: damaged unit (JSONL edited after publication)
        d = os.path.join(uroot, 'bicubic', 'x8')
        jl = os.path.join(d, 'seed0_K2_adain.jsonl')
        with open(jl, 'a') as f:
            f.write('\n')
        try:
            analyze([('syn', uroot, ppath)], n_boot=50)
            raise AssertionError('a damaged unit was accepted')
        except AnalysisError as e:
            assert 'SHA-256' in str(e), e
        _wu(root, proto, 'bicubic', 'x8', 0, 2, vals, wi, metrics)
        final = analyze([('syn', uroot, ppath)], n_boot=n_boot)
        assert 'complex/x8' in final['sets']['syn']['cells'] and not final['sets']['syn']['missing']
        print(fmt_table(final))
    finally:
        _cleanup(base)
    print('SELF-TEST PASSED')
    return True


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--set', nargs=3, action='append', metavar=('LABEL', 'UNIT_ROOT', 'PROTOCOL_JSON'), default=[],
                   help='UNIT_ROOT = <out_dir>/<tag>/<protocol> as asr.eval_asr writes it')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--exits', nargs='+', type=int, default=[1, 2, 4])
    p.add_argument('--metrics', nargs='+', default=list(DEFAULT_METRICS))
    p.add_argument('--bootstrap', type=int, default=10000)
    p.add_argument('--boot_seed', type=int, default=0)
    p.add_argument('--ref_scale', default='x4')
    p.add_argument('--color_fix', default='adain')
    p.add_argument('--out_json', default=None)
    p.add_argument('--out_txt', default=None)
    p.add_argument('--self_test', action='store_true')
    a = p.parse_args(argv)
    if a.self_test:
        self_test()
        return 0
    if not a.set:
        p.error('give at least one --set')
    for path in (a.out_json, a.out_txt):
        if path and os.path.exists(path):
            raise SystemExit(f'{path} exists')
    try:
        res = analyze([tuple(s) for s in a.set], a.seed, a.exits, a.metrics, a.bootstrap, a.boot_seed, a.ref_scale,
                      a.color_fix)
    except AnalysisError as e:
        raise SystemExit(f'REFUSED: {e}')
    text = fmt_table(res)
    if a.out_json:
        with open(a.out_json, 'w') as f:
            json.dump(res, f, indent=1)
    if a.out_txt:
        with open(a.out_txt, 'w') as f:
            f.write(text)
    print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
