"""Parity gate: asr.eval_asr units on the SA-Text lv2 first-100 benchmark manifest vs the main evaluator's rows.

Loads the ASR units (asr.eval_asr.load_unit, validated) for every K and the main tree's
<main_dir>/seed0_steps1_loops<K>_adain_first300.jsonl (+ .summary.json), matches rows by stem (= crop_id)
and checks: same checkpoint (weights and args.json SHA-256 of both manifests), same noise index (main 'index'
= ASR noise_index), same metric list; then prints, per K and metric, the max absolute difference, the number
of exactly equal images, and the same split into images whose main-evaluator batch had the same composition
(positions 0..95 with batch 8: identical batches) and the rest (96..99: the ASR batch holds 4 images, the
main batch 8 because the main unit ran 300 images).

Verdict: PARITY EXACT (every difference 0), PARITY WITHIN TOL (max <= --tol for every metric), PARITY FAIL.

    PYTHONPATH=<clone> python parity_check.py --units <out_dir>/<tag>/benchmark_satext_lv2 \
        [--main_dir /mnt/sdf/hyunbin/LoopedVOSR/eval/A_loop_rms_step15000_ema/satext_lv2] [--K 1 2 4] [--tol 0]
"""
import argparse
import json
import os
import sys

MAIN_DIR = '/mnt/sdf/hyunbin/LoopedVOSR/eval/A_loop_rms_step15000_ema/satext_lv2'


def load_main(main_dir, K, limit=300):
    base = os.path.join(main_dir, f'seed0_steps1_loops{K}_adain_first{limit}')
    with open(base + '.summary.json') as f:
        summ = json.load(f)
    rows = [json.loads(l) for l in open(base + '.jsonl') if l.strip()]
    return summ, {r['stem']: r for r in rows}


def compare(units_root, main_dir=MAIN_DIR, ks=(1, 2, 4), batch=8, family='satext_lv2', scale='x4', tol=0.0):
    from asr.eval_asr import load_unit
    out, ok_exact, ok_tol = {}, True, True
    for K in ks:
        man, rows = load_unit(os.path.join(units_root, family, scale, f'seed0_K{K}_adain.summary.json'))
        summ, main = load_main(main_dir, K)
        mm = summ['manifest']
        for k in ('weights_sha256', 'args_json_sha256'):
            if man[k] != mm[k]:
                raise SystemExit(f'K={K}: {k} differs between the ASR unit and the main unit (another checkpoint)')
        if mm['n_steps'] != 1 or mm['n_loops'] != K or mm['color_fix'] != man['color_fix'] or mm['seed'] != man['seed']:
            raise SystemExit(f'K={K}: main unit settings differ: {mm["n_steps"]}, {mm["n_loops"]}, {mm["color_fix"]}, {mm["seed"]}')
        metrics = [m for m in man['metrics'] if m in mm['metrics']]
        res = {m: {'max_abs': 0.0, 'max_abs_aligned': 0.0, 'max_abs_tail': 0.0, 'n_equal': 0, 'worst': None} for m in metrics}
        for r in rows:
            mr = main.get(r['crop_id'])
            if mr is None:
                raise SystemExit(f'K={K}: {r["crop_id"]} has no main row')
            if mr['index'] != r['noise_index']:
                raise SystemExit(f'K={K}: {r["crop_id"]}: main index {mr["index"]} != ASR noise_index {r["noise_index"]}')
            aligned = (mr['index'] // batch + 1) * batch <= len(rows)   # its main batch lies inside the first len(rows)
            for m in metrics:
                d = abs(float(r[m]) - float(mr[m]))
                e = res[m]
                e['n_equal'] += d == 0.0
                if d > e['max_abs']:
                    e['max_abs'], e['worst'] = d, r['crop_id']
                key = 'max_abs_aligned' if aligned else 'max_abs_tail'
                e[key] = max(e[key], d)
                ok_exact &= d == 0.0
                ok_tol &= d <= tol
        out[K] = {'n': len(rows), 'metrics': res,
                  'mean_asr': {m: sum(float(r[m]) for r in rows) / len(rows) for m in metrics},
                  'mean_main_same_images': {m: sum(float(main[r['crop_id']][m]) for r in rows) / len(rows) for m in metrics}}
    verdict = 'PARITY EXACT' if ok_exact else ('PARITY WITHIN TOL' if ok_tol else 'PARITY FAIL')
    return out, verdict


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--units', required=True, help='<out_dir>/<tag>/benchmark_satext_lv2')
    p.add_argument('--main_dir', default=MAIN_DIR)
    p.add_argument('--K', nargs='+', type=int, default=[1, 2, 4])
    p.add_argument('--batch', type=int, default=8, help='batch size of the main units (for the aligned/tail split)')
    p.add_argument('--tol', type=float, default=0.0)
    p.add_argument('--out_json', default=None)
    a = p.parse_args(argv)
    res, verdict = compare(a.units, a.main_dir, a.K, a.batch, tol=a.tol)
    for K, r in res.items():
        print(f'K={K} ({r["n"]} images)   max|ASR - main| over all / batch-aligned 0..95 / tail 96..99, exact-equal count')
        for m, e in r['metrics'].items():
            print(f'  {m:<9} {e["max_abs"]:.3e} / {e["max_abs_aligned"]:.3e} / {e["max_abs_tail"]:.3e}   '
                  f'equal {e["n_equal"]}/{r["n"]}   worst {e["worst"]}   mean ASR {r["mean_asr"][m]:.5f} main {r["mean_main_same_images"][m]:.5f}')
    if a.out_json:
        with open(a.out_json, 'w') as f:
            json.dump({'verdict': verdict, 'tol': a.tol, 'per_K': res}, f, indent=1)
    print(verdict)
    return 0 if verdict != 'PARITY FAIL' else 1


if __name__ == '__main__':
    sys.exit(main())
