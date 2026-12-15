"""Parity gate: asr.eval_asr units on the SA-Text lv2 first-N benchmark manifest vs the main evaluator's rows.

Structure (any violation is a refusal, exit 2, no verdict):
* the ASR units exist for exactly K = 1, 2, 4; each unit manifest has that K, seed 0, colour fix adain,
  family satext_lv2, scale x4, and the parity protocol's fingerprint; N = the protocol's pair count (100);
* the ASR crop IDs are exactly the first N stems of the main rows in main order (main 'index' = position),
  and every ASR noise_index equals the main index of its stem;
* metric sets are identical on both sides and contain psnr_y, ssim_y, lpips, dists, musiq;
* both sides carry the same checkpoint (weights and args.json SHA-256); main units: n_steps 1, n_loops = K,
  seed 0, adain.

Criterion (per metric). The main evaluator is itself not bit-reproducible: two runs of it on identical
inputs (``--reference_pair``: two finished main-evaluator dataset folders of the same checkpoint and
pair list, e.g. satext_lv3 under tags A_loop_rms_step15000_ema and A_loop_rms_step15000_ema_img) differ per
image. For each metric, ref_max = the largest |run A - run B| over all images and K. Then
  per-image tolerance  tol_m      = 2 x ref_max_m            (override: --tol METRIC=VALUE)
  mean tolerance       mean_tol_m = 0.1 x tol_m, applied to |mean ASR - mean main| per metric and K.
Verdicts: PARITY EXACT (every per-image difference is 0), PARITY WITHIN REPRODUCIBILITY (every per-image
difference <= tol_m and every mean difference <= mean_tol_m), PARITY FAIL.

What the thresholds are: empirical acceptance margins derived from the per-image variation between two
main-evaluator runs; the factor 2 and the mean fraction 0.1 are heuristic choices. The reference itself is a
proxy: its two lv3 runs used different sampling paths at K = 2 and 4 (run A with --diagnostics), and it is
another dataset (lv3) than the one compared (lv2). The verdict string 'WITHIN REPRODUCIBILITY' means 'within
these margins'; it does not demonstrate that the ASR-vs-main difference is the main evaluator's
reproducibility (e.g. the largest lpips mean discrepancy ASR-vs-main is several times the reference pair's
mean discrepancy), nor does it explain why the outputs are not bit-exact (GPU kernel or compile choices,
batch composition, the main K>1 runs' diagnostic sampling path). The mean check is what bounds a systematic
shift.

    PYTHONPATH=<clone> python parity_check.py --units <out_dir>/<tag>/benchmark_satext_lv2 \
        --reference_pair <eval>/A_loop_rms_step15000_ema/satext_lv3 <eval>/A_loop_rms_step15000_ema_img/satext_lv3 \
        [--manifest <parity protocol.json>] [--main_dir <eval>/A_loop_rms_step15000_ema/satext_lv2] \
        [--tol lpips=2e-4 ...] [--out_json <file>]
"""
import argparse
import json
import os
import sys

EVAL = '/mnt/sdf/hyunbin/LoopedVOSR/eval'
MAIN_DIR = f'{EVAL}/A_loop_rms_step15000_ema/satext_lv2'
MANIFEST = f'{EVAL}/zeroshot_scale/parity/satext_lv2_first100/protocol.json'
REQUIRED_K = (1, 2, 4)
REQUIRED_METRICS = ('psnr_y', 'ssim_y', 'lpips', 'dists', 'musiq')
MEAN_FRACTION = 0.1
TOL_FACTOR = 2.0
MAIN_DATASET, MAIN_SCALE = 'satext_lv2', 4   # the comparison main units must be the parity set's


class Refused(SystemExit):
    def __init__(self, msg):
        print(f'PARITY REFUSED: {msg}', file=sys.stderr)
        super().__init__(2)


def load_main(main_dir, K, limit=300):
    """(summary manifest, rows in main order) of a main-evaluator unit; rows' index must be their position."""
    base = os.path.join(main_dir, f'seed0_steps1_loops{K}_adain_first{limit}')
    for ext in ('.summary.json', '.jsonl'):
        if not os.path.isfile(base + ext):
            raise Refused(f'main unit missing: {base + ext}')
    with open(base + '.summary.json') as f:
        man = json.load(f)['manifest']
    rows = [json.loads(l) for l in open(base + '.jsonl') if l.strip()]
    if [r['index'] for r in rows] != list(range(len(rows))) or len(rows) != man['n_images']:
        raise Refused(f'{base}: rows are not indexed 0..n-1 in order ({len(rows)} rows, n_images {man["n_images"]})')
    if (man['n_steps'], man['n_loops'], man['seed'], man['color_fix']) != (1, K, 0, 'adain'):
        raise Refused(f'{base}: unit settings {(man["n_steps"], man["n_loops"], man["seed"], man["color_fix"])}')
    return man, rows


def reproducibility(dir_a, dir_b, ks=REQUIRED_K):
    """Per metric: max |A - B| over all images and K, and per K the mean difference, for two main runs."""
    out, per_k = {}, {}
    for K in ks:
        ma, ra = load_main(dir_a, K)
        mb, rb = load_main(dir_b, K)
        for k in ('weights_sha256', 'args_json_sha256', 'dataset', 'pairs_sha256', 'n_images', 'scale', 'limit'):
            if ma.get(k) != mb.get(k):
                raise Refused(f'reference pair K={K}: {k} differs ({ma.get(k)} vs {mb.get(k)})')
        if set(ma['metrics']) != set(mb['metrics']):
            raise Refused(f'reference pair K={K}: metric sets differ')
        if [r['stem'] for r in ra] != [r['stem'] for r in rb]:
            raise Refused(f'reference pair K={K}: stems differ')
        per_k[K] = {}
        for m in ma['metrics']:
            d = [abs(float(a[m]) - float(b[m])) for a, b in zip(ra, rb)]
            out[m] = max(out.get(m, 0.0), max(d))
            per_k[K][m] = abs(sum(float(a[m]) for a in ra) / len(ra) - sum(float(b[m]) for b in rb) / len(rb))
    return {'dirs': [os.path.abspath(dir_a), os.path.abspath(dir_b)], 'n_images': len(ra), 'max_abs': out,
            'mean_abs_diff_per_K': {str(k): v for k, v in per_k.items()}}


def discover_units(units_root, family='satext_lv2', scale='x4'):
    """The unit set must be exactly seed 0, adain, K = 1, 2, 4: any extra or missing unit is a refusal."""
    from asr.analyze_asr import UNIT_RE
    d = os.path.join(units_root, family, scale)
    if not os.path.isdir(d):
        raise Refused(f'no unit folder {d}')
    found, other = set(), []
    for name in sorted(os.listdir(d)):
        if not name.endswith('.summary.json'):
            continue
        mt = UNIT_RE.fullmatch(name)
        if mt and int(mt.group(1)) == 0 and mt.group(3) == 'adain':
            found.add(int(mt.group(2)))
        else:
            other.append(name)
    if found != set(REQUIRED_K) or other:
        raise Refused(f'{d}: units for K {sorted(found)} plus {other}; exactly seed 0, adain, K = {list(REQUIRED_K)} '
                      f'is required')
    return sorted(found)


def compare(units_root, manifest_path=MANIFEST, main_dir=MAIN_DIR, family='satext_lv2', scale='x4'):
    """Per K and metric: per-image |ASR - main| (max overall, batch-aligned and tail), equal counts, means."""
    from asr.eval_asr import load_unit
    from asr.protocol import load_protocol
    discover_units(units_root, family, scale)
    proto = load_protocol(manifest_path, verify_files=False)
    n = len(proto['pairs'])
    out = {}
    metric_set = None
    for K in REQUIRED_K:
        sm = os.path.join(units_root, family, scale, f'seed0_K{K}_adain.summary.json')
        if not os.path.isfile(sm):
            raise Refused(f'ASR unit K={K} missing: {sm}')
        try:
            man, rows = load_unit(sm)
        except ValueError as e:
            raise Refused(f'ASR unit K={K} invalid: {e}')
        got = (man['K'], man['seed'], man['color_fix'], man['family'], man['scale_id'], man['protocol_fingerprint'])
        if got != (K, 0, 'adain', family, scale, proto['fingerprint']):
            raise Refused(f'ASR unit K={K}: manifest (K, seed, colour fix, family, scale, protocol) = {got[:5]}, '
                          f'protocol match {got[5] == proto["fingerprint"]}')
        if len(rows) != n:
            raise Refused(f'ASR unit K={K}: {len(rows)} rows, the manifest has {n} pairs')
        mman, mrows = load_main(main_dir, K)
        if (mman.get('dataset'), mman.get('scale')) != (MAIN_DATASET, MAIN_SCALE):
            raise Refused(f'main unit K={K} is dataset {mman.get("dataset")!r} scale {mman.get("scale")!r}; '
                          f'the parity set is {MAIN_DATASET!r} x{MAIN_SCALE}')
        for k in ('weights_sha256', 'args_json_sha256'):
            if man[k] != mman[k]:
                raise Refused(f'K={K}: {k} differs between the ASR and the main unit (another checkpoint)')
        if set(man['metrics']) != set(mman['metrics']):
            raise Refused(f'K={K}: metric sets differ: ASR {sorted(man["metrics"])}, main {sorted(mman["metrics"])}')
        miss = [m for m in REQUIRED_METRICS if m not in man['metrics']]
        if miss:
            raise Refused(f'K={K}: required metrics missing: {miss}')
        if metric_set is None:
            metric_set = list(man['metrics'])
        elif set(metric_set) != set(man['metrics']):
            raise Refused(f'K={K}: the metric set differs from K={REQUIRED_K[0]}')
        expected = mrows[:n]
        asr_by = {r['crop_id']: r for r in rows}
        if len(asr_by) != n or set(asr_by) != {r['stem'] for r in expected}:
            raise Refused(f'K={K}: the ASR images are not exactly the first {n} main stems')
        ab, mb, n_main = man['batch_size'], mman['batch_size'], len(mrows)
        res = {m: {'max_abs': 0.0, 'max_abs_aligned': 0.0, 'max_abs_tail': 0.0, 'n_equal': 0, 'worst': None}
               for m in metric_set}
        n_aligned = 0
        for pos, mr in enumerate(expected):   # main order = protocol order (both stem-sorted)
            r = asr_by[mr['stem']]
            if r['noise_index'] != mr['index'] or proto['pairs'][pos]['crop_id'] != mr['stem']:
                raise Refused(f'K={K}: {mr["stem"]}: main index {mr["index"]}, ASR noise_index {r["noise_index"]}, '
                              f'protocol position {pos}')
            a0, m0 = (pos // ab) * ab, (mr['index'] // mb) * mb
            aligned = (a0, min(a0 + ab, n)) == (m0, min(m0 + mb, n_main))   # identical batch composition
            n_aligned += aligned
            for m in metric_set:
                d = abs(float(r[m]) - float(mr[m]))
                e = res[m]
                e['n_equal'] += d == 0.0
                if d > e['max_abs']:
                    e['max_abs'], e['worst'] = d, r['crop_id']
                key = 'max_abs_aligned' if aligned else 'max_abs_tail'
                e[key] = max(e[key], d)
        for m in metric_set:
            ma_ = sum(float(asr_by[r['stem']][m]) for r in expected) / n
            mm_ = sum(float(r[m]) for r in expected) / n
            res[m].update(mean_asr=ma_, mean_main=mm_, mean_abs_diff=abs(ma_ - mm_))
        out[K] = {'n': n, 'n_batch_aligned': n_aligned, 'metrics': res}
    return out, metric_set


def judge(cmp_res, metric_set, ref, overrides):
    """Per-metric tolerances from the reference (or overrides) and the verdict."""
    tol, missing = {}, []
    for m in metric_set:
        if m in overrides:
            tol[m] = overrides[m]
        elif ref is not None and m in ref['max_abs']:
            tol[m] = TOL_FACTOR * ref['max_abs'][m]
        else:
            missing.append(m)
    if missing:
        raise Refused(f'no tolerance for {missing}: give --reference_pair (covering them) or --tol METRIC=VALUE')
    exact, within, rows = True, True, {}
    for m in metric_set:
        worst = max(cmp_res[K]['metrics'][m]['max_abs'] for K in cmp_res)
        worst_mean = max(cmp_res[K]['metrics'][m]['mean_abs_diff'] for K in cmp_res)
        mt = MEAN_FRACTION * tol[m]
        ok = worst <= tol[m] and worst_mean <= mt
        exact &= worst == 0.0
        within &= ok
        rows[m] = {'asr_vs_main_max': worst, 'reference_max': None if ref is None else ref['max_abs'].get(m),
                   'tol': tol[m], 'tol_source': 'override' if m in overrides else f'{TOL_FACTOR} x reference max',
                   'ratio_to_reference': (worst / ref['max_abs'][m]) if ref and ref['max_abs'].get(m) else None,
                   'asr_vs_main_mean_max': worst_mean, 'mean_tol': mt, 'ok': ok}
    verdict = 'PARITY EXACT' if exact else ('PARITY WITHIN REPRODUCIBILITY' if within else 'PARITY FAIL')
    return verdict, rows


def _overrides(items):
    out = {}
    for it in items or []:
        k, _, v = it.partition('=')
        try:
            out[k] = float(v)
        except ValueError:
            raise Refused(f'bad --tol {it!r} (METRIC=VALUE)')
    return out


def self_test():
    """CPU: ASR units synthesised from the main rows (exact copies) through the real unit format; checks the
    EXACT verdict, a WITHIN verdict, a FAIL, and the refusals (missing metric, no common metric, 96 images,
    missing K, a unit in another K's slot, a wrong noise index)."""
    import tempfile
    from analyze_recurrent import _write_unit, _cleanup
    from asr.protocol import load_protocol
    proto = load_protocol(MANIFEST, verify_files=False)
    mains = {K: load_main(MAIN_DIR, K) for K in REQUIRED_K}
    wi = {'weights_sha256': mains[1][0]['weights_sha256'], 'args_json_sha256': mains[1][0]['args_json_sha256'],
          'weights_kind': 'ema', 'readout_step': 15000}
    allm = list(mains[1][0]['metrics'])
    base = tempfile.mkdtemp(prefix='parity_selftest_', dir=os.environ.get('TMPDIR'))
    root = os.path.join(base, 'tag', 'benchmark_satext_lv2')

    def write(K, metrics=allm, protocol=proto, bump=0.0, as_K=None):
        by = {r['stem']: r for r in mains[K][1]}
        return _write_unit(base, protocol, 'satext_lv2', 'x4', 0, as_K or K,
                           lambda p, _k: {m: by[p['crop_id']].get(m, 0.5) + (bump if m == 'lpips' else 0.0) for m in metrics},
                           wi, metrics)

    def expect_refusal(what, needle):
        try:
            compare(root)
        except Refused:
            print(f'  refused as expected: {what}')
            return
        raise AssertionError(f'not refused: {what}')
    try:
        for K in REQUIRED_K:
            write(K)
        res, ms = compare(root)
        v, _ = judge(res, ms, None, {m: 1e-9 for m in ms})
        assert v == 'PARITY EXACT', v
        write(4, bump=1e-4)
        res, ms = compare(root)
        assert judge(res, ms, None, {m: 2e-4 for m in ms})[0] == 'PARITY FAIL'      # mean shift 1e-4 > 0.1 x 2e-4
        assert judge(res, ms, None, {m: 2e-3 for m in ms})[0] == 'PARITY WITHIN REPRODUCIBILITY'
        write(4)
        write(2, metrics=[m for m in allm if m != 'lpips'])
        expect_refusal('lpips missing on the ASR side', 'metric')
        write(2, metrics=['niqe'])
        expect_refusal('no common metric', 'metric')
        write(2)
        short = dict(proto, pairs=proto['pairs'][:96])
        write(1, protocol=short)
        expect_refusal('96 images', 'rows')
        write(1)
        os.replace(os.path.join(root, 'satext_lv2', 'x4', 'seed0_K4_adain.summary.json'),
                   os.path.join(base, 'k4_away.summary.json'))
        expect_refusal('K=4 missing', 'missing')
        os.replace(os.path.join(base, 'k4_away.summary.json'), os.path.join(root, 'satext_lv2', 'x4', 'seed0_K4_adain.summary.json'))
        d = os.path.join(root, 'satext_lv2', 'x4')
        for ext in ('.jsonl', '.summary.json'):   # the K=2 unit placed in the K=4 slot
            os.replace(os.path.join(d, 'seed0_K4_adain' + ext), os.path.join(base, 'k4' + ext))
            with open(os.path.join(d, 'seed0_K2_adain' + ext)) as f, open(os.path.join(d, 'seed0_K4_adain' + ext), 'w') as g:
                g.write(f.read())
        expect_refusal('K=2 unit in the K=4 slot', 'manifest')
        for ext in ('.jsonl', '.summary.json'):
            os.replace(os.path.join(base, 'k4' + ext), os.path.join(d, 'seed0_K4_adain' + ext))
        compare(root)
        bad = json.loads(json.dumps(proto))
        bad['pairs'][5]['noise_index'] = 777
        write(1, protocol=bad)
        expect_refusal('wrong noise index', 'index')
        write(1)
        compare(root)
        # ZS-07: a main folder of another dataset (lv3) is refused before any number is compared
        try:
            compare(root, main_dir=f'{EVAL}/A_loop_rms_step15000_ema/satext_lv3')
            raise AssertionError('an lv3 main folder was accepted')
        except Refused:
            print('  refused as expected: lv3 as --main_dir')
        # ZS-06: an extra valid unit (K=3) is refused, also through main(); so is a missing K=1 with --reference_pair
        sm3 = write(2, as_K=3)
        expect_refusal('extra K=3 unit', 'K')
        ref_args = ['--units', root, '--reference_pair', f'{EVAL}/A_loop_rms_step15000_ema/satext_lv3',
                    f'{EVAL}/A_loop_rms_step15000_ema_img/satext_lv3']
        for what in ('extra K=3 unit (main)', 'missing K=1 (main, with --reference_pair)'):
            try:
                main(ref_args)
                raise AssertionError(f'not refused: {what}')
            except Refused as ex:
                assert ex.code == 2
                print(f'  refused as expected (exit 2): {what}')
            if what.startswith('extra'):
                os.remove(sm3)
                os.remove(sm3[:-len('.summary.json')] + '.jsonl')
                os.replace(os.path.join(root, 'satext_lv2', 'x4', 'seed0_K1_adain.summary.json'),
                           os.path.join(base, 'k1_away.summary.json'))
        os.replace(os.path.join(base, 'k1_away.summary.json'), os.path.join(root, 'satext_lv2', 'x4', 'seed0_K1_adain.summary.json'))
        compare(root)
    finally:
        _cleanup(base)
    print('SELF-TEST PASSED')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--units', help='<out_dir>/<tag>/benchmark_satext_lv2')
    p.add_argument('--manifest', default=MANIFEST, help='the parity protocol manifest (defines N and the order)')
    p.add_argument('--main_dir', default=MAIN_DIR)
    p.add_argument('--reference_pair', nargs=2, metavar=('RUN_A_DIR', 'RUN_B_DIR'), default=None,
                   help='two main-evaluator dataset folders (same checkpoint, same pairs) for the reproducibility bound')
    p.add_argument('--tol', nargs='*', default=[], metavar='METRIC=VALUE', help='per-image tolerance override')
    p.add_argument('--out_json', default=None)
    p.add_argument('--self_test', action='store_true')
    a = p.parse_args(argv)
    if a.self_test:
        self_test()
        return 0
    if not a.units:
        p.error('--units is required')
    if a.out_json and os.path.exists(a.out_json):
        raise Refused(f'{a.out_json} exists')
    overrides = _overrides(a.tol)
    discover_units(a.units)   # exact unit set first, before anything else is read
    ref = reproducibility(*a.reference_pair) if a.reference_pair else None
    if ref is not None:
        units_ck = json.load(open(os.path.join(a.units, 'satext_lv2', 'x4', 'seed0_K1_adain.summary.json')))['manifest']
        ref_ck = load_main(a.reference_pair[0], 1)[0]
        if (units_ck['weights_sha256'], units_ck['args_json_sha256']) != (ref_ck['weights_sha256'], ref_ck['args_json_sha256']):
            raise Refused('the reference pair is another checkpoint')
    res, metric_set = compare(a.units, a.manifest, a.main_dir)
    verdict, rows = judge(res, metric_set, ref, overrides)
    for K, r in res.items():
        print(f'K={K}: {r["n"]} images ({r["n_batch_aligned"]} in identical batches)   per-image max |ASR - main| '
              f'all / batch-aligned / other, exact-equal count, |mean diff|')
        for m, e in r['metrics'].items():
            print(f'  {m:<9} {e["max_abs"]:.3e} / {e["max_abs_aligned"]:.3e} / {e["max_abs_tail"]:.3e}   '
                  f'equal {e["n_equal"]}/{r["n"]}   |mean diff| {e["mean_abs_diff"]:.2e}   worst {e["worst"]}')
    print(f'criterion: per-image tol = {TOL_FACTOR} x main-vs-main max (or override); mean tol = {MEAN_FRACTION} x tol')
    print(f'  {"metric":<9} {"ASR-vs-main max":>16} {"main-vs-main max":>17} {"ratio":>6} {"tol":>10} '
          f'{"max|mean diff|":>15} {"mean tol":>10}  ok')
    for m, r in rows.items():
        ratio = f'{r["ratio_to_reference"]:.2f}' if r['ratio_to_reference'] is not None else '-'
        refm = f'{r["reference_max"]:.3e}' if r['reference_max'] is not None else '-'
        print(f'  {m:<9} {r["asr_vs_main_max"]:16.3e} {refm:>17} {ratio:>6} {r["tol"]:10.3e} '
              f'{r["asr_vs_main_mean_max"]:15.3e} {r["mean_tol"]:10.3e}  {"yes" if r["ok"] else "NO"}'
              + ('  (override)' if r['tol_source'] == 'override' else ''))
    if a.out_json:
        with open(a.out_json, 'w') as f:
            json.dump({'verdict': verdict, 'criterion': {'tol_factor': TOL_FACTOR, 'mean_fraction': MEAN_FRACTION,
                                                         'overrides': overrides},
                       'reference': ref, 'per_metric': rows, 'per_K': {str(k): v for k, v in res.items()}}, f, indent=1)
    print(verdict)
    return 1 if verdict == 'PARITY FAIL' else 0


if __name__ == '__main__':
    sys.exit(main())
