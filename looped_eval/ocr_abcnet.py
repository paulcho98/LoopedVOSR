"""Recognition inside ground-truth regions with ABCNet v2's own recogniser (runner, parsing, agreement).

Runs looped_eval/tair/abcnet_regions.py in the abcnet_tair env, with the same conventions as the
spotting runner (looped_eval.ocr_tair): isolated start, private working directory under --out, path
translation while /mnt/dataset1/hyunbin/TAIR_eval is missing, image names checked against the coco
json, and the eval_looped unit (checkpoint identity, seed, pass count) recorded from the export dir.

  python -m looped_eval.ocr_abcnet --images <unit>_export --dataset satext_lv1 --gpu 6 --out <unit>_abcnet_regions

result.json: rows (one per ground-truth instance, the ocr_regions row format: stem, gt_idx, gt_text,
pred, confidence, correct, cer, strata ... plus bezier fit info), summary (word accuracy, CER),
unit, images_sha256. Compare two runs with looped_eval.ocr_analyze.compare_region_rows.

Integration check for the first GPU session (agreement): on EVERY instance that ABCNet v2's spotting
run matched to a ground-truth instance (IoU > 0.5), compare the region recogniser's string with the
string the spotter recognised from its own proposal. Only a full, reportable (GPU) region run is
accepted. Pre-registered failure criteria (either fails the integration; the command then exits
non-zero after writing agreement.json):
  (A) agreement < 0.80, where agreement means the two raw decoded strings are equal after case
      folding only (str.casefold; no other normalisation: 'WORD!' and 'WORD' disagree);
  (B) among instances the spotting protocol scored correct (its own transcription_match rule), the
      region recogniser is correct by OUR scoring rule (ocr_common.word_correct) in < 0.90 of them.

CPU mode (--device cpu) is a smoke test only and needs --cpu_smoke: the CPU BezierAlign forward lacks
the aligned -0.5 offset of the CUDA kernel, so CPU crops are shifted by half a feature pixel. Its
output is marked not reportable and is refused by collect(), agreement() and comparisons unless
explicitly allowed for tests. The recorded CPU fixtures under tests/fixtures/abcnet_regions test
decoding and plumbing only, not geometry; the first GPU agreement run is the geometry check.
"""
import argparse
import json
import os
import subprocess
import time

from looped_eval.ocr_common import validate_instances
from looped_eval.ocr_regions import score_row, summarize
from looped_eval.ocr_tair import (CONDA, OLD_ROOT, SPOTTERS, TAIR_DATASETS, TAIR_ROOT, UNLINKED_BANNER,
                                  all_stems, coco_files, expected_files, linked_unit)
from looped_eval.text_regions import ANNOTATIONS, instances_for

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tair', 'abcnet_regions.py')
AGREE_MIN, PROTOCOL_CORRECT_MIN = 0.80, 0.90
REGION_POLYGON_TOL = 1e-6  # the recogniser echoes the annotation polygon it used


def build_command(dataset, image_dir, out_dir, device='cuda', limit=None, cpu_smoke=False):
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
    if device == 'cpu':
        if not cpu_smoke:
            raise SystemExit('--device cpu is a smoke test only: pass --cpu_smoke (output not reportable)')
        cmd += ['--cpu_smoke']
    if not os.path.isdir(OLD_ROOT):
        cmd += ['--remap', f'{OLD_ROOT}={TAIR_ROOT}']
    return cmd


def requested_stems(dataset, limit=None):
    """The images a run is asked to process: all of the dataset, or with --limit N the first N in the
    protocol loader's (coco json) order, which is the order the child visits them."""
    files = coco_files(dataset)
    return sorted(os.path.splitext(n)[0] for n in (files[:limit] if limit else files))


def collect(regions_jsonl, dataset, expected_stems=None, allow_smoke=False):
    """Raw recogniser lines -> (scored rows, summary, run info), checked against our annotations.

    expected_stems: the images the run was asked to process, recorded by the runner (requested_stems),
    default every image of the dataset; never inferred from the output. The child's manifest of
    processed images (<regions_jsonl>.images.json) must equal it, and every annotated instance of every
    expected image must appear exactly once with the annotation's string and polygon. Zero rows is an
    error. A non-reportable (CPU smoke) run is refused unless allow_smoke."""
    with open(regions_jsonl + '.images.json') as f:
        info = json.load(f)
    if not info.get('reportable') and not allow_smoke:
        raise ValueError(f'{regions_jsonl}: CPU smoke output (device {info.get("device")}) is not reportable')
    with open(regions_jsonl, encoding='utf-8') as f:
        raw = [json.loads(line) for line in f]
    if not raw:
        raise ValueError(f'{regions_jsonl}: no rows')
    full = all_stems(dataset)
    expected = sorted(full if expected_stems is None else expected_stems)
    if not expected or not set(expected) <= set(full):
        raise ValueError(f'{regions_jsonl}: expected stems empty or outside {dataset}')
    processed = info['images']
    if len(set(processed)) != len(processed) or sorted(processed) != expected:
        raise ValueError(f'{regions_jsonl}: processed {len(processed)} images, expected exactly {len(expected)} '
                         f'(missing {sorted(set(expected) - set(processed))[:3]}, '
                         f'extra {sorted(set(processed) - set(expected))[:3]})')
    # every annotated instance of every expected image, once each, with string and polygon
    validate_instances(raw, dataset, expected, 'polygon', REGION_POLYGON_TOL)
    ann = dict(zip(expected, instances_for(dataset, expected)))
    rows = []
    for r in raw:
        row = score_row(r['stem'], r['gt_idx'], ann[r['stem']][r['gt_idx']], r['pred'], r['confidence'], dataset)
        row.update(fit_rms=r['fit_rms'], fit_max=r['fit_max'], poor_fit=r['poor_fit'], vertical=r['vertical'],
                   reversed=r['reversed'])
        rows.append(row)
    return rows, summarize(rows), {'device': info['device'], 'reportable': bool(info['reportable']),
                                   'limit': info.get('limit'), 'n_processed_images': len(processed),
                                   'expected_stems': expected, 'full_set': expected == full}


def agreement(region_result, tair_result, mode='e2e_none'):
    """Region recogniser vs the ABCNet v2 spotting run on the same images, on every instance the
    spotter matched (see the module docstring for the pre-registered criteria)."""
    if tair_result['spotter'] != 'abcnet':
        raise ValueError('agreement is defined against an ABCNet v2 spotting run')
    if region_result.get('limit') or not region_result.get('reportable'):
        raise ValueError('agreement needs a full, reportable (GPU) region run, not a limited or CPU smoke run')
    # both sides must cover the dataset's full image set, and the same one: a limited or older spotting
    # result would otherwise let the check pass on a subset of instances
    for side, res in (('region', region_result), ('spotting', tair_result)):
        if not res.get('full_set') or res.get('expected_stems') is None:
            raise ValueError(f'agreement needs the full image set on both sides; the {side} run is limited '
                             f'or does not record its image set')
    if sorted(region_result['expected_stems']) != sorted(tair_result['expected_stems']):
        raise ValueError('region and spotting runs cover different image sets')
    for k in ('dataset', 'images_sha256'):
        if region_result[k] != tair_result[k]:
            raise ValueError(f'region and spotting runs differ in {k}')
    reg = {(r['stem'], r['gt_idx']): r for r in region_result['rows']}
    matched = [i for i in tair_result['modes'][mode]['instances'] if i['outcome'] != 'missed']
    pairs = [(i, reg[(i['stem'], i['gt_idx'])]) for i in matched if (i['stem'], i['gt_idx']) in reg]
    if not matched or len(pairs) != len(matched):
        raise ValueError(f'{len(matched)} matched spotting instances but {len(pairs)} have a region row')
    same = [(i['pred'] or '').casefold() == (r['pred'] or '').casefold() for i, r in pairs]
    prot_ok = [r for i, r in pairs if i['correct'] and r['correct'] is not None]
    a = sum(same) / len(same)
    b = (sum(1 for r in prot_ok if r['correct']) / len(prot_ok)) if prot_ok else None
    return {'n_spotting_matched': len(matched), 'n_compared': len(pairs), 'agreement': a,
            'n_protocol_correct': len(prot_ok), 'region_correct_given_protocol_correct': b,
            'definitions': {'agreement': 'raw decoded strings equal after str.casefold() only',
                            'protocol_correct': "the spotting protocol's own match (transcription_match)",
                            'region_correct': 'ocr_common.word_correct (our normalisation)'},
            'criteria': {'agreement_min': AGREE_MIN, 'region_correct_given_protocol_correct_min': PROTOCOL_CORRECT_MIN},
            'passed': a >= AGREE_MIN and (b is None or b >= PROTOCOL_CORRECT_MIN)}


def run(dataset, image_dir, out_dir, gpu, device='cuda', limit=None, allow_unlinked=False, cpu_smoke=False):
    if device == 'cpu' and not cpu_smoke:
        raise SystemExit('--device cpu is a smoke test only: pass --cpu_smoke (output not reportable)')
    unit, fp = linked_unit(image_dir, dataset, allow_unlinked)
    names = expected_files(dataset)
    if os.path.exists(os.path.join(out_dir, 'result.json')):
        raise SystemExit(f'{out_dir}/result.json exists; use a new --out')
    work = os.path.join(out_dir, 'work')
    os.makedirs(work, exist_ok=False)
    cmd = build_command(dataset, image_dir, out_dir, device, limit, cpu_smoke)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if device == 'cpu' else str(gpu))
    t0 = time.time()
    with open(os.path.join(out_dir, 'run.log'), 'w') as log:
        rc = subprocess.call(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
    if rc != 0:
        raise SystemExit(f'ABCNet v2 region recognition on {dataset} failed (rc={rc}); see {out_dir}/run.log')
    rows, summary, info = collect(os.path.join(out_dir, 'regions.jsonl'), dataset,
                                  expected_stems=requested_stems(dataset, limit), allow_smoke=cpu_smoke)
    res = {'recogniser': 'abcnet_v2_gt_regions', 'dataset': dataset, 'limit': limit, 'summary': summary,
           'device': info['device'], 'reportable': info['reportable'], 'n_processed_images': info['n_processed_images'],
           'expected_stems': info['expected_stems'], 'full_set': info['full_set'],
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
    p.add_argument('--cpu_smoke', action='store_true', help='required for --device cpu; output not reportable')
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--agreement_with', default=None, help='result.json of an ABCNet v2 spotting run on the same images')
    p.add_argument('--allow_unlinked_images', action='store_true',
                   help='score an image directory that is not an eval_looped export (result marked unlinked)')
    a = p.parse_args(argv)
    if a.agreement_with and (a.limit or a.device == 'cpu'):
        p.error('--agreement_with needs a full GPU run (no --limit, no --device cpu)')
    res = run(a.dataset, a.images, a.out, a.gpu, a.device, a.limit, a.allow_unlinked_images, a.cpu_smoke)
    if not res['linked']:
        print(UNLINKED_BANNER)
    if not res['reportable']:
        print('CPU SMOKE RUN: not reportable (BezierAlign CPU geometry differs from the GPU protocol)')
    print(json.dumps(res['summary'], indent=1))
    if a.agreement_with:
        with open(a.agreement_with) as f:
            ag = agreement(res, json.load(f))
        print(json.dumps(ag, indent=1))
        with open(os.path.join(a.out, 'agreement.json'), 'w') as f:
            json.dump(ag, f, indent=1)
        if not ag['passed']:
            raise SystemExit(f'AGREEMENT CHECK FAILED (see {a.out}/agreement.json): integration not validated')


if __name__ == '__main__':
    main()
