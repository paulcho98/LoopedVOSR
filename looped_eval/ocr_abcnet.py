"""Recognition inside ground-truth regions with ABCNet v2's own recogniser (runner, parsing, agreement).

Runs looped_eval/tair/abcnet_regions.py in the abcnet_tair env, with the same conventions as the
spotting runner (looped_eval.ocr_tair): isolated start, private working directory under --out, path
translation while /mnt/dataset1/hyunbin/TAIR_eval is missing, image names checked against the coco
json, and the eval_looped unit (checkpoint identity, seed, pass count) recorded from the export dir.

  python -m looped_eval.ocr_abcnet --images <unit>_export --dataset satext_lv1 --gpu 6 --out <unit>_abcnet_regions

result.json: rows (one per ground-truth instance, the ocr_regions row format: stem, gt_idx, gt_text,
pred, confidence, correct, cer, strata ... plus bezier fit info), summary (word accuracy, CER),
unit, images_sha256. Compare two runs with looped_eval.ocr_analyze.compare_region_rows.

Integration check for the first GPU session (agreement): on the instances that ABCNet v2's spotting
run matched to a ground-truth instance (IoU > 0.5), compare the region recogniser's string with the
string the spotter recognised from its own proposal. Pre-registered failure criteria (either fails
the integration): (A) case-insensitive exact agreement < 0.80 over all matched instances; (B) among
instances the spotting protocol read correctly, the region recogniser reads < 0.90 correctly.
"""
import argparse
import json
import os
import subprocess
import time

from looped_eval.ocr_common import normalize
from looped_eval.ocr_regions import score_row, summarize
from looped_eval.ocr_tair import (CONDA, OLD_ROOT, SPOTTERS, TAIR_DATASETS, TAIR_ROOT, expected_files,
                                  image_dir_fingerprint, unit_of)
from looped_eval.text_regions import ANNOTATIONS, instances_for

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tair', 'abcnet_regions.py')
AGREE_MIN, PROTOCOL_CORRECT_MIN = 0.80, 0.90


def build_command(dataset, image_dir, out_dir, device='cuda', limit=None):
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
    if not os.path.isdir(OLD_ROOT):
        cmd += ['--remap', f'{OLD_ROOT}={TAIR_ROOT}']
    return cmd


def collect(regions_jsonl, dataset):
    """Raw recogniser lines -> scored rows (checked against our annotations) and a summary."""
    with open(regions_jsonl, encoding='utf-8') as f:
        raw = [json.loads(line) for line in f]
    stems = sorted({r['stem'] for r in raw})
    ann = dict(zip(stems, instances_for(dataset, stems)))
    rows = []
    for r in raw:
        t = ann[r['stem']][r['gt_idx']]
        if t['text'] != r['gt_text']:
            raise ValueError(f'{r["stem"]}#{r["gt_idx"]}: recogniser GT {r["gt_text"]!r} != annotation {t["text"]!r}')
        row = score_row(r['stem'], r['gt_idx'], t, r['pred'], r['confidence'], dataset)
        row.update(fit_rms=r['fit_rms'], vertical=r['vertical'], reversed=r['reversed'])
        rows.append(row)
    if sorted((r['stem'], r['gt_idx']) for r in rows) != sorted((s, i) for s in stems for i in range(len(ann[s]))):
        raise ValueError('recogniser output does not cover every annotated instance of its images')
    return rows, summarize(rows)


def agreement(region_result, tair_result, mode='e2e_none'):
    """Region recogniser vs the ABCNet v2 spotting run on the same images, on the instances the spotter
    matched."""
    if tair_result['spotter'] != 'abcnet':
        raise ValueError('agreement is defined against an ABCNet v2 spotting run')
    for k in ('dataset', 'images_sha256'):
        if region_result[k] != tair_result[k]:
            raise ValueError(f'region and spotting runs differ in {k}')
    reg = {(r['stem'], r['gt_idx']): r for r in region_result['rows']}
    matched = [i for i in tair_result['modes'][mode]['instances'] if i['outcome'] != 'missed']
    pairs = [(i, reg[(i['stem'], i['gt_idx'])]) for i in matched if (i['stem'], i['gt_idx']) in reg]
    if not pairs:
        raise ValueError('no matched instance in common')
    same = [normalize(i['pred']) == normalize(r['pred']) for i, r in pairs]
    prot_ok = [r for i, r in pairs if i['correct']]
    a = sum(same) / len(same)
    b = (sum(1 for r in prot_ok if r['correct']) / len(prot_ok)) if prot_ok else None
    return {'n_matched': len(pairs), 'agreement': a, 'n_protocol_correct': len(prot_ok),
            'region_correct_given_protocol_correct': b,
            'criteria': {'agreement_min': AGREE_MIN, 'region_correct_given_protocol_correct_min': PROTOCOL_CORRECT_MIN},
            'passed': a >= AGREE_MIN and (b is None or b >= PROTOCOL_CORRECT_MIN)}


def run(dataset, image_dir, out_dir, gpu, device='cuda', limit=None):
    names = expected_files(dataset)
    have = sorted(f for f in os.listdir(image_dir) if f.endswith('.png'))
    if have != names:
        raise SystemExit(f'{image_dir}: image names differ from {TAIR_DATASETS[dataset][2]}')
    if os.path.exists(os.path.join(out_dir, 'result.json')):
        raise SystemExit(f'{out_dir}/result.json exists; use a new --out')
    unit = unit_of(image_dir)
    if unit is not None and unit['dataset'] != dataset:
        raise SystemExit(f'{image_dir} belongs to a {unit["dataset"]} unit, not {dataset}')
    work = os.path.join(out_dir, 'work')
    os.makedirs(work, exist_ok=False)
    cmd = build_command(dataset, image_dir, out_dir, device, limit)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if device == 'cpu' else str(gpu))
    t0 = time.time()
    with open(os.path.join(out_dir, 'run.log'), 'w') as log:
        rc = subprocess.call(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
    if rc != 0:
        raise SystemExit(f'ABCNet v2 region recognition on {dataset} failed (rc={rc}); see {out_dir}/run.log')
    rows, summary = collect(os.path.join(out_dir, 'regions.jsonl'), dataset)
    res = {'recogniser': 'abcnet_v2_gt_regions', 'dataset': dataset, 'limit': limit, 'summary': summary,
           'rows': rows, 'unit': unit, 'images': os.path.realpath(image_dir),
           'images_sha256': image_dir_fingerprint(image_dir, names), 'command': cmd,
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
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--agreement_with', default=None, help='result.json of an ABCNet v2 spotting run on the same images')
    a = p.parse_args(argv)
    res = run(a.dataset, a.images, a.out, a.gpu, a.device, a.limit)
    print(json.dumps(res['summary'], indent=1))
    if a.agreement_with:
        with open(a.agreement_with) as f:
            ag = agreement(res, json.load(f))
        print(json.dumps(ag, indent=1))
        with open(os.path.join(a.out, 'agreement.json'), 'w') as f:
            json.dump(ag, f, indent=1)


if __name__ == '__main__':
    main()
