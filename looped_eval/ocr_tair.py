"""TAIR text-spotting protocol (TESTR, ABCNet v2) on one directory of restored images, and parsing.

Runner: `looped_eval/tair/launch.py` is started with the spotter's conda-env python (`-I`) from a
private working directory under the job's output directory, with EVAL_SAVE_DETAILS=1 and
EVAL_DETAILS_DIR=<out>/details. Nothing under /mnt/nvme1n1/hyunbin/TAIR_eval is written. See the
launcher's docstring for how registration, scratch files and the path remap work.

  python -m looped_eval.ocr_tair --images <unit>_export --dataset satext_lv1 --spotter testr \
      --gpu 6 --out <unit>_tair_testr [--lexicon]

Outputs in --out: run.log, work/ (their scratch, deleted by their code), details/, result.json:
  protocol: the evaluator's own numbers (copypaste blocks): det, e2e_none, e2e_full (when run).
  restricted: the same recomputed from per-image counts over the images of this dataset only.
    They differ only for TESTR on real_benchmark: its July GT zip has 932 samples, 85 of which are
    not among the 847 images, and the protocol counts their 160 instances as missed.
  per_image: [{stem, gt_care, det_care, e2e_correct, det_correct}] (from details/summary.csv)
  instances: [{stem, gt_idx, gt_text, outcome: correct|wrong_text|missed, correct, pred, ned, iou}]
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import re
import subprocess
import time

from looped_eval.ocr_common import GT_POINT_TOL, prf, validate_instances

TAIR_ROOT = '/mnt/nvme1n1/hyunbin/TAIR_eval'
OLD_ROOT = '/mnt/dataset1/hyunbin/TAIR_eval'  # hardcoded in their code and develop installs
CONDA = '/home/cvlab20/anaconda3/envs'
LAUNCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tair', 'launch.py')

SPOTTERS = {
    'testr': dict(python=f'{CONDA}/TESTR_tair/bin/python', repo=f'{TAIR_ROOT}/TESTR',
                  config='configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml',
                  weights='totaltext_testr_R_50_polygon.pth', gt={'samtext': 'samtext', 'real_benchmark': 'real_benchmark_jul'}),
    'abcnet': dict(python=f'{CONDA}/abcnet_tair/bin/python', repo=f'{TAIR_ROOT}/ABCNetv2',
                   config='configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml',
                   weights='model_v2_totaltext.pth', gt={'samtext': 'samtext', 'real_benchmark': 'real_benchmark_oct'}),
}
# our dataset -> (TAIR name prefix, ground-truth family, coco json listing the images)
TAIR_DATASETS = {
    'satext_lv1': ('samtext_lv1', 'samtext', f'{TAIR_ROOT}/gt_data/samtext/dataset_coco_png.json'),
    'satext_lv2': ('samtext_lv2', 'samtext', f'{TAIR_ROOT}/gt_data/samtext/dataset_coco_png.json'),
    'satext_lv3': ('samtext_lv3', 'samtext', f'{TAIR_ROOT}/gt_data/samtext/dataset_coco_png.json'),
    'realtext': ('real_benchmark', 'real_benchmark', f'{TAIR_ROOT}/gt_data/real_benchmark_jul/dataset_coco_png.json'),
}


def expected_files(dataset):
    """Sorted image file names the coco json (and so the protocol's data loader) expects."""
    return sorted(coco_files(dataset))


def coco_files(dataset):
    """Image file names in coco json order (the order the protocol's test loader visits them)."""
    with open(TAIR_DATASETS[dataset][2]) as f:
        return [im['file_name'] for im in json.load(f)['images']]


def all_stems(dataset):
    return sorted(os.path.splitext(n)[0] for n in coco_files(dataset))


# ----------------------------------------------------------------------------- parsing

_TASK = re.compile(r'copypaste: Task: (\S+)')
_VALS = re.compile(r'copypaste: ([0-9.]+),([0-9.]+),([0-9.]+)\s*$')


def parse_copypaste(log_text):
    """{task: {'precision','recall','hmean'}} from detectron2's copypaste blocks (last occurrence wins)."""
    out, task = {}, None
    for line in log_text.splitlines():
        m = _TASK.search(line)
        if m:
            task = m.group(1)
            continue
        m = _VALS.search(line)
        if m and task:
            out[task] = dict(zip(('precision', 'recall', 'hmean'), map(float, m.groups())))
            task = None
    return out


def protocol_numbers(tasks, spotter, lexicon):
    """Map the evaluator's task names to det / e2e_none / e2e_full."""
    res = {'det': tasks.get('DETECTION_ONLY_RESULTS')}
    if spotter == 'testr':  # one E2E task per run; lexicon chosen by TEST.USE_LEXICON
        res['e2e_full' if lexicon else 'e2e_none'] = tasks.get('E2E_RESULTS')
    else:  # ABCNet v2 scores both in one run
        res['e2e_none'] = tasks.get('None-E2E_RESULTS')
        res['e2e_full'] = tasks.get('Generic-E2E_RESULTS')
    return {k: v for k, v in res.items() if v is not None}


def read_summary_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    assert rows and 'num_gt_care' in rows[0], f'{path}: no header or wrong format'
    return [{'stem': r['sample'], 'gt_care': int(r['num_gt_care']), 'det_care': int(r['num_det_care']),
             'e2e_correct': int(float(r['detCorrect'])), 'det_correct': int(float(r['detOnlyCorrect']))} for r in rows]


def read_instances(details_dir):
    """Per ground-truth instance outcomes from the per-sample details JSONs. `ned_similarity` is the
    protocol's 1 - edit / max(len) for matched instances (a similarity, not an error rate)."""
    out = []
    for path in sorted(glob.glob(os.path.join(details_dir, '*.json'))):
        with open(path, encoding='utf-8') as f:
            d = json.load(f)
        stem = os.path.splitext(os.path.basename(d['sample_id']))[0]
        for m in d['matches']:
            out.append({'stem': stem, 'gt_idx': m['gt_idx'], 'gt_text': m['gt_text'], 'gt_points': m['gt_points'],
                        'outcome': 'correct' if m['text_exact'] else 'wrong_text', 'correct': bool(m['text_exact']),
                        'pred': m['det_text'], 'ned_similarity': m['ned'], 'iou': m['iou']})
        for u in d['unmatched_gt']:
            out.append({'stem': stem, 'gt_idx': u['gt_idx'], 'gt_text': u['gt_text'], 'gt_points': u['gt_points'],
                        'outcome': 'missed', 'correct': False, 'pred': None, 'ned_similarity': None, 'iou': None})
    return sorted(out, key=lambda r: (r['stem'], r['gt_idx']))


def restricted(per_image, stems):
    keep = [r for r in per_image if r['stem'] in stems]
    tot = {k: sum(r[k] for r in keep) for k in ('gt_care', 'det_care', 'e2e_correct', 'det_correct')}
    p, r, f = prf(tot['e2e_correct'], tot['det_care'], tot['gt_care'])
    dp, dr, df = prf(tot['det_correct'], tot['det_care'], tot['gt_care'])
    return {'n_images': len(keep), **tot, 'e2e': {'precision': p, 'recall': r, 'hmean': f},
            'det': {'precision': dp, 'recall': dr, 'hmean': df}}


def collect(out_dir, spotter, dataset, lexicon, expected_stems=None):
    """Parse a finished run directory into the result record.

    expected_stems: the images the run was asked to score; default (and always for real runs) every
    image of the dataset, taken from the coco json, not from the output. Every expected image must
    appear in summary.csv and every annotated instance of every expected image exactly once in the
    details. A subset is only for tests on recorded fixtures and is recorded as such (full_set false)."""
    with open(os.path.join(out_dir, 'run.log'), encoding='utf-8', errors='replace') as f:
        log = f.read()
    full = all_stems(dataset)
    stems = set(full if expected_stems is None else expected_stems)
    if not stems <= set(full):
        raise ValueError('expected stems outside the dataset')
    # ABCNet v2 writes details per lexicon mode into sub-directories; TESTR directly.
    sub = {'testr': {'e2e_full' if lexicon else 'e2e_none': ''},
           'abcnet': {'e2e_none': 'non_lexicon', 'e2e_full': 'lexicon'}}[spotter]
    lexicon_missing = ('lexicon/pair file not found' in log) or ('lexicon file at' in log and 'was empty' in log)
    if lexicon_missing:
        print(f'LEXICON INVALID in {out_dir}: missing or empty lexicon file; e2e_full omitted', flush=True)
        sub.pop('e2e_full', None)
    modes = {}
    for mode, d in sub.items():
        ddir = os.path.join(out_dir, 'details', d)
        per_image = read_summary_csv(os.path.join(ddir, 'summary.csv'))
        absent = sorted(stems - {r['stem'] for r in per_image})
        if absent:
            raise ValueError(f'{ddir}/summary.csv lacks {len(absent)} expected images (e.g. {absent[:3]})')
        instances = [r for r in read_instances(ddir) if r['stem'] in stems]
        # every annotated instance of every EXPECTED image, exactly once, with matching string and polygon
        validate_instances(instances, dataset, stems, 'gt_points', GT_POINT_TOL)
        modes[mode] = {'restricted': restricted(per_image, stems), 'per_image': per_image, 'instances': instances}
    m = re.search(r'Total inference time: ([0-9:.]+) \(([0-9.]+) s / (?:img|iter)', log)
    protocol = protocol_numbers(parse_copypaste(log), spotter, lexicon)
    if lexicon_missing:
        protocol.pop('e2e_full', None)
    return {'spotter': spotter, 'dataset': dataset, 'lexicon_run': lexicon, 'protocol': protocol,
            'expected_stems': sorted(stems), 'full_set': stems == set(full),
            'lexicon_invalid': bool(lexicon_missing), 'sec_per_image': float(m.group(2)) if m else None,
            'modes': modes}


# ----------------------------------------------------------------------------- running

def image_dir_fingerprint(image_dir, names):
    h = hashlib.sha256()
    for n in names:
        h.update(n.encode())
        with open(os.path.join(image_dir, n), 'rb') as f:
            h.update(hashlib.sha256(f.read()).digest())
    return h.hexdigest()


def build_command(spotter, dataset, image_dir, out_dir, lexicon=False):
    s, (prefix, family, coco) = SPOTTERS[spotter], TAIR_DATASETS[dataset]
    name = f'{prefix}__lvosr_{hashlib.sha1(os.path.realpath(image_dir).encode()).hexdigest()[:12]}'
    cmd = [s['python'], '-I', LAUNCH, '--repo', s['repo'], '--config', os.path.join(s['repo'], s['config']),
           '--weights', os.path.join(s['repo'], s['weights']), '--name', name, '--coco_json', coco,
           '--image_root', os.path.realpath(image_dir), '--output_dir', os.path.join(out_dir, 'd2')]
    if spotter == 'testr':
        cmd += ['--use_lexicon', 'True' if lexicon else 'False']
    elif lexicon:
        raise ValueError('ABCNet v2 scores with and without lexicon in one run; do not pass --lexicon')
    if not os.path.isdir(OLD_ROOT):
        cmd += ['--remap', f'{OLD_ROOT}={TAIR_ROOT}']
    return cmd, name


def unit_of(image_dir):
    """The eval_looped unit an export directory belongs to (<unit>_export next to <unit>.summary.json):
    its checkpoint identity and settings, or None for a directory not written by eval_looped."""
    d = os.path.realpath(image_dir)
    if not d.endswith('_export') or not os.path.isfile(d[:-len('_export')] + '.summary.json'):
        return None
    with open(d[:-len('_export')] + '.summary.json') as f:
        s = json.load(f)
    m = s.get('manifest') or {}
    return {'tag': s.get('tag'), 'dataset': s.get('dataset'), 'seed': s.get('seed'), 'n_steps': s.get('n_steps'),
            'n_loops': s.get('n_loops'), 'color_fix': s.get('color_fix'),
            'identity': [m['weights_sha256'], m['args_json_sha256']] if m else None,
            'export_images': bool(m.get('export_images')), 'export_sha256': (s.get('export') or {}).get('sha256')}


def linked_unit(image_dir, dataset, allow_unlinked=False):
    """Checks an image directory before scoring and returns (unit or None, content hash).
    Refused: an unfinished export (.partial); names differing from the coco json; a directory without
    an eval_looped unit (unless allow_unlinked: external images, marked unlinked); a unit that did not
    export images; content whose hash differs from the one recorded in the unit summary at export time."""
    d = os.path.realpath(image_dir)
    if d.endswith('.partial'):
        raise SystemExit(f'{image_dir}: an unfinished export (.partial) is never scored')
    names = expected_files(dataset)
    have = sorted(f for f in os.listdir(d) if f.endswith('.png'))
    if have != names:
        raise SystemExit(f'{image_dir}: image names differ from {TAIR_DATASETS[dataset][2]} '
                         f'({len(set(names) - set(have))} missing, {len(set(have) - set(names))} extra)')
    fp = image_dir_fingerprint(d, names)
    unit = unit_of(d)
    if unit is None:
        if not allow_unlinked:
            raise SystemExit(f'{image_dir}: no eval_looped unit next to it (<unit>_export + <unit>.summary.json); '
                             f'pass --allow_unlinked_images to score external images (marked unlinked)')
        return None, fp
    if unit['dataset'] != dataset:
        raise SystemExit(f'{image_dir} belongs to a {unit["dataset"]} unit, not {dataset}')
    if not unit['identity']:
        raise SystemExit(f'{image_dir}: its unit has no checkpoint identity (no manifest)')
    if not unit['export_images'] or not unit['export_sha256']:
        raise SystemExit(f'{image_dir}: its unit did not record an image export (manifest.export_images / hash)')
    if unit['export_sha256'] != fp:
        raise SystemExit(f'{image_dir}: content hash differs from the one recorded at export time')
    return unit, fp


UNLINKED_BANNER = 'UNLINKED IMAGE DIRECTORY: no eval_looped unit, no checkpoint identity; numbers are not attributable'


def run(spotter, dataset, image_dir, out_dir, gpu, lexicon=False, allow_unlinked=False):
    unit, fp = linked_unit(image_dir, dataset, allow_unlinked)
    names = expected_files(dataset)
    if os.path.exists(os.path.join(out_dir, 'result.json')):
        raise SystemExit(f'{out_dir}/result.json exists; use a new --out')
    work = os.path.join(out_dir, 'work')
    os.makedirs(work, exist_ok=False)  # a fresh private cwd per job (their scratch files live here)
    cmd, name = build_command(spotter, dataset, image_dir, out_dir, lexicon)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), EVAL_SAVE_DETAILS='1',
               EVAL_DETAILS_DIR=os.path.join(out_dir, 'details'))
    t0 = time.time()
    with open(os.path.join(out_dir, 'run.log'), 'w') as log:
        rc = subprocess.call(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
    if rc != 0:
        raise SystemExit(f'{spotter} on {dataset} failed (rc={rc}); see {out_dir}/run.log')
    res = collect(out_dir, spotter, dataset, lexicon)
    res.update(images=os.path.realpath(image_dir), images_sha256=fp, unit=unit, linked=unit is not None,
               n_images=len(names), registered_name=name, command=cmd, wall_seconds=time.time() - t0)
    tmp = os.path.join(out_dir, 'result.json.tmp')
    with open(tmp, 'w') as f:
        json.dump(res, f, indent=1, allow_nan=False)
    os.replace(tmp, os.path.join(out_dir, 'result.json'))
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description='TAIR spotting evaluation of one restored-image directory')
    p.add_argument('--images', required=True)
    p.add_argument('--dataset', required=True, choices=sorted(TAIR_DATASETS))
    p.add_argument('--spotter', required=True, choices=sorted(SPOTTERS))
    p.add_argument('--out', required=True)
    p.add_argument('--gpu', required=True)
    p.add_argument('--lexicon', action='store_true', help='TESTR only: lexicon-constrained run')
    p.add_argument('--allow_unlinked_images', action='store_true',
                   help='score an image directory that is not an eval_looped export (result marked unlinked)')
    a = p.parse_args(argv)
    res = run(a.spotter, a.dataset, a.images, a.out, a.gpu, a.lexicon, a.allow_unlinked_images)
    if not res['linked']:
        print(UNLINKED_BANNER)
    if res['lexicon_invalid']:
        print('LEXICON INVALID: e2e_full not reported')
    print(json.dumps({'protocol': res['protocol'],
                      'restricted': {m: v['restricted'] for m, v in res['modes'].items()}}, indent=1))


if __name__ == '__main__':
    main()
