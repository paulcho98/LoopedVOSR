"""CPU tests for the OCR side (E2): TAIR runner plumbing and parsing, region recognition, analysis.

Fixtures in tests/fixtures/tair are three samples of the user's own July 2026 TAIR results
(TESTR non-lexicon and ABCNet v2 on samtext_lv1, model wacv27_stage2__FINAL-qwen3vl-prompt__cfg1):
log lines with the copypaste blocks, three per-sample details JSONs and the matching summary.csv rows.
Run: CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_eval_ocr.py
"""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))
FIX = os.path.join(ROOT, 'tests', 'fixtures', 'tair')

from looped_eval import ocr_common as C  # noqa: E402
from looped_eval import ocr_tair as O  # noqa: E402
from looped_eval import ocr_regions as R  # noqa: E402
from looped_eval import ocr_analyze as OA  # noqa: E402
from looped_eval import text_regions as T  # noqa: E402
from looped_eval.tair import bezier as B  # noqa: E402

FIX_STEMS = ['sa_827563_crop_0', 'sa_827622_crop_0', 'sa_828073_crop_1']


# --------------------------------------------------------------------------- parsing real outputs

def test_parse_copypaste_real_logs():
    with open(os.path.join(FIX, 'testr_samtext_lv1', 'run.log')) as f:
        t = O.parse_copypaste(f.read())
    assert t['E2E_RESULTS'] == {'precision': 0.4244, 'recall': 0.2520, 'hmean': 0.3163}
    assert t['DETECTION_ONLY_RESULTS']['hmean'] == 0.6536
    assert O.protocol_numbers(t, 'testr', lexicon=False) == {'det': t['DETECTION_ONLY_RESULTS'],
                                                             'e2e_none': t['E2E_RESULTS']}
    assert set(O.protocol_numbers(t, 'testr', lexicon=True)) == {'det', 'e2e_full'}
    with open(os.path.join(FIX, 'abcnet_samtext_lv1', 'run.log')) as f:
        a = O.parse_copypaste(f.read())
    p = O.protocol_numbers(a, 'abcnet', lexicon=False)
    assert p['e2e_none']['hmean'] == 0.3069 and p['e2e_full']['hmean'] == 0.0595 and p['det']['hmean'] == 0.6722


def _run_dir(tmp_path, which):
    d = tmp_path / which
    shutil.copytree(os.path.join(FIX, which), d)
    return str(d)


def test_collect_testr_fixture(tmp_path):
    res = O.collect(_run_dir(tmp_path, 'testr_samtext_lv1'), 'testr', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
    assert res['full_set'] is False and res['expected_stems'] == FIX_STEMS
    assert res['protocol']['e2e_none']['hmean'] == 0.3163 and not res['lexicon_invalid']
    assert res['sec_per_image'] == pytest.approx(0.088532)
    m = res['modes']['e2e_none']
    r = m['restricted']
    assert (r['n_images'], r['gt_care'], r['det_care'], r['e2e_correct'], r['det_correct']) == (3, 4, 3, 1, 2)
    assert r['e2e']['recall'] == pytest.approx(0.25) and r['e2e']['precision'] == pytest.approx(1 / 3)
    out = {(i['stem'], i['gt_idx']): i['outcome'] for i in m['instances']}
    assert out == {('sa_827563_crop_0', 0): 'missed', ('sa_827563_crop_0', 1): 'missed',
                   ('sa_827622_crop_0', 0): 'correct', ('sa_828073_crop_1', 0): 'wrong_text'}


def test_collect_abcnet_fixture_both_modes(tmp_path):
    res = O.collect(_run_dir(tmp_path, 'abcnet_samtext_lv1'), 'abcnet', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
    assert set(res['modes']) == {'e2e_none', 'e2e_full'}
    assert all(len(m['instances']) == 4 for m in res['modes'].values())


def test_protocol_instances_are_annotation_instances(tmp_path):
    res = O.collect(_run_dir(tmp_path, 'testr_samtext_lv1'), 'testr', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
    rows = OA.with_strata(res['modes']['e2e_none']['instances'], 'satext_lv1')
    assert {r['gt_text'] for r in rows} == {t['text'] for s in FIX_STEMS for t in T.load_annotations('satext_lv1')[s]}
    assert all(r['level'] == 'lv1' and r['height_bin'] for r in rows)
    bad = [dict(rows[0], gt_text='different')]
    with pytest.raises(ValueError, match='protocol GT'):
        OA.with_strata(bad, 'satext_lv1')


# --------------------------------------------------------------------------- runner plumbing

def test_build_command(tmp_path):
    cmd, name = O.build_command('testr', 'realtext', str(tmp_path), str(tmp_path / 'out'))
    assert cmd[1] == '-I' and cmd[2] == O.LAUNCH and name.startswith('real_benchmark__lvosr_')
    assert cmd[cmd.index('--use_lexicon') + 1] == 'False'
    assert cmd[cmd.index('--coco_json') + 1].endswith('real_benchmark_jul/dataset_coco_png.json')
    assert ('--remap' in cmd) == (not os.path.isdir(O.OLD_ROOT))
    cmd, name = O.build_command('abcnet', 'satext_lv3', str(tmp_path), str(tmp_path / 'o'))
    assert name.startswith('samtext_lv3__lvosr_') and '--use_lexicon' not in cmd
    with pytest.raises(ValueError):
        O.build_command('abcnet', 'satext_lv3', str(tmp_path), str(tmp_path / 'o'), lexicon=True)


def test_expected_files_match_our_datasets():
    from looped_eval.data import dataset_pairs
    for ds, n in (('satext_lv1', 1000), ('realtext', 847)):
        files = O.expected_files(ds)
        pairs, _ = dataset_pairs(ds)
        assert len(files) == n and files == sorted(p[0] + '.png' for p in pairs)


def test_run_refuses_wrong_image_set(tmp_path):
    (tmp_path / 'imgs').mkdir()
    (tmp_path / 'imgs' / 'x.png').write_bytes(b'')
    with pytest.raises(SystemExit, match='image names differ'):
        O.run('testr', 'satext_lv1', str(tmp_path / 'imgs'), str(tmp_path / 'out'), gpu=0)
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('env', ['TESTR_tair', 'abcnet_tair'])
def test_launcher_parses_under_env_python(env):
    py = f'{O.CONDA}/{env}/bin/python'
    if not os.path.isfile(py):
        pytest.skip(f'{env} not present')
    r = subprocess.run([py, '-I', '-c', 'import ast,sys; ast.parse(open(sys.argv[1]).read())', O.LAUNCH],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# --------------------------------------------------------------------------- normalisation, strata, transitions

def test_normalisation_and_cer():
    assert C.normalize('  "Café,"  ') == 'CAFÉ'
    assert C.normalize("(mike's)") == "MIKE'S"  # outer punctuation removed, inner kept
    assert C.word_correct('Hotel.', 'HOTEL') and not C.word_correct('Hotel', None)
    assert C.levenshtein('kitten', 'sitting') == 3
    assert C.edits('ABCD', 'ABXD') == (1, 4) and C.edits('A', None) == (1, 1)
    assert not C.in_charset('ГАЗПРОМ') and C.in_charset('54,462')


def test_corpus_cer_is_not_a_mean_of_ratios():
    # two words: 'AB' read as 'AX' (1 edit of 2), 'C' read correctly (0 of 1): corpus CER 1/3, not 1/4
    rows = [R.score_row('sa_1_crop_0', i, {'text': g, 'polygon': _rect(10 * i)}, p, 1.0, 'satext_lv1')
            for i, (g, p) in enumerate([('AB', 'AX'), ('C', 'C')])]
    s = R.summarize(rows)
    assert s['cer'] == pytest.approx(1 / 3) and s['mean_instance_ned'] == pytest.approx(0.25)
    assert [(r['edits'], r['ref_len']) for r in rows] == [(1, 2), (0, 1)]
    assert C.corpus_cer([]) is None


def _rect(y0, x0=10, w=80, h=20):
    return [[x0 + w * i / 7, y0] for i in range(8)] + [[x0 + w * i / 7, y0 + h] for i in range(8)][::-1]


def test_only_16_point_polygons():
    img = np.zeros((64, 64, 3), np.uint8)
    good = _rect(10, w=40)
    for bad in (good[:4], good[:15], good + [[1, 1]], [[float('nan'), 0]] + good[1:], [[5, 5]] * 16):
        with pytest.raises(ValueError):
            R.rectify(img, bad)
        with pytest.raises(ValueError):
            C.text_height(bad)
        with pytest.raises(ValueError):
            B.polygon_to_bezier(bad)


def test_text_height_and_strata():
    top = [[10 + 10 * i, 100] for i in range(8)]
    bottom = [[10 + 10 * i, 120] for i in range(8)][::-1]
    inst = {'polygon': top + bottom, 'text': '12-AB'}
    assert C.text_height(inst['polygon']) == pytest.approx(20.0)
    s = C.strata(inst, 'satext_lv2')
    assert s['height_lq'] == pytest.approx(5.0) and s['height_bin'] == '4-8px'
    assert s['length'] == 5 and s['length_bin'] == '4-6' and s['kind'] == 'mixed' and s['level'] == 'lv2'
    assert C.strata({'polygon': top + bottom, 'text': '7'}, 'realtext')['length_bin'] == '1'
    assert C.strata({'polygon': top + bottom, 'text': 'Exit'}, 'realtext')['kind'] == 'alphabetic'


def test_transitions():
    def r(stem, ok, pred, **kw):
        return {'stem': stem, 'gt_idx': 0, 'correct': ok, 'pred': pred, **kw}
    a = [r('a', True, 'X', h='s'), r('b', False, None, h='s'), r('c', False, 'Q', h='t'), r('d', False, 'Q', h='t'),
         r('e', True, 'Y', h='t')]
    b = [r('a', True, 'X'), r('b', False, None), r('c', False, 'q'), r('d', False, 'Z'), r('e', False, None)]
    b = [dict(x, h=y['h']) for x, y in zip(b, a)]
    t = C.transition_table(a, b)['all']
    assert t == {'right->right': 1, 'wrong->right': 0, 'right->wrong': 1, 'wrong->same wrong': 2,
                 'wrong->different wrong': 1}
    by = C.transition_table(a, b, by='h')
    assert by['s']['wrong->same wrong'] == 1 and by['t']['right->wrong'] == 1
    with pytest.raises(ValueError):
        C.transition_table(a, b[:-1])


def test_prf_bootstrap_known_answers():
    counts = [[1, 2, 2], [0, 1, 2], [2, 2, 3]]
    r = C.cluster_bootstrap_prf_diff(counts, counts, ['a', 'a', 'b'], n_boot=200)
    assert r['diff'] == 0 and r['lo'] == 0 and r['hi'] == 0
    better = [[2, 2, 2], [2, 2, 2], [3, 3, 3]]  # B perfect
    r = C.cluster_bootstrap_prf_diff(counts, better, ['a', 'b', 'c'], n_boot=500)
    p, rr, f = C.prf(3, 5, 7)
    assert r['diff'] == pytest.approx(1 - f) and r['lo'] <= r['diff'] <= r['hi'] and r['n_clusters'] == 3


def test_compare_tair_end_to_end_synthetic():
    ann = T.load_annotations('satext_lv1')
    stems = [os.path.splitext(n)[0] for n in O.expected_files('satext_lv1')]

    def res(flip):
        per_image, inst = [], []
        for k, s in enumerate(stems):
            ok = [((k + i) % 3 == 0) != (flip and i == 0) for i in range(len(ann[s]))]
            per_image.append({'stem': s, 'gt_care': len(ok), 'det_care': len(ok), 'e2e_correct': sum(ok),
                              'det_correct': len(ok)})
            inst += [{'stem': s, 'gt_idx': i, 'gt_text': t['text'], 'correct': c, 'pred': t['text'] if c else None,
                      'outcome': 'correct' if c else 'missed'} for i, (t, c) in enumerate(zip(ann[s], ok))]
        unit = {'seed': 0, 'n_steps': 1, 'n_loops': 1, 'color_fix': 'adain', 'dataset': 'satext_lv1',
                'identity': ['w', 'j']}
        return {'spotter': 'testr', 'dataset': 'satext_lv1', 'unit': unit, 'expected_stems': sorted(stems),
                'full_set': True,
                'modes': {'e2e_none': {'per_image': per_image, 'instances': inst}}}
    a, b = res(False), res(True)
    a['images_sha256'], b['images_sha256'] = 'ha', 'hb'
    b['unit'] = dict(b['unit'], n_loops=4, tag='T')
    out = OA.compare_tair(a, b, n_boot=200, paths=('/r/a.json', '/r/b.json'))
    assert out['identity_verified'] is True and out['pairing_verified'] is True
    assert out['direction'].startswith('A -> B') and out['a']['n_loops'] == 1 and out['b']['n_loops'] == 4
    assert out['a']['path'] == '/r/a.json' and out['b']['images_sha256'] == 'hb' and out['b']['tag'] == 'T'
    other = dict(b, unit=dict(b['unit'], identity=['w2', 'j']))
    with pytest.raises(ValueError, match='different checkpoints'):
        OA.compare_tair(a, other, n_boot=10)
    with pytest.raises(ValueError, match='different checkpoints'):  # the identity override never admits this
        OA.compare_tair(a, other, n_boot=10, allow_unverified=True)
    assert OA.compare_tair(a, other, n_boot=10, same_checkpoint=False)['identity_verified'] is True
    for k, v in (('seed', 1), ('n_steps', 2), ('color_fix', 'wavelet')):  # refused even with every override
        with pytest.raises(ValueError, match=f'different {k}'):
            OA.compare_tair(a, dict(b, unit=dict(b['unit'], **{k: v})), n_boot=10, allow_unverified=True,
                            allow_unlinked=True)
    with pytest.raises(ValueError, match='distinct pass counts'):
        OA.compare_tair(a, dict(b, unit=dict(b['unit'], n_loops=1)), n_boot=10)
    with pytest.raises(ValueError, match='itself'):
        OA.compare_tair(a, a, n_boot=10)
    with pytest.raises(ValueError, match='itself'):
        OA.compare_tair(a, dict(a), n_boot=10)
    no_id = dict(b, unit=dict(b['unit'], identity=None))
    with pytest.raises(ValueError, match='no checkpoint identity'):
        OA.compare_tair(a, no_id, n_boot=10)
    r = OA.compare_tair(a, no_id, n_boot=10, allow_unverified=True)
    assert r['identity_verified'] is False and r['pairing_verified'] is True
    with pytest.raises(ValueError, match='no eval_looped unit'):
        OA.compare_tair(a, dict(b, unit=None), n_boot=10, allow_unverified=True)
    r = OA.compare_tair(a, dict(b, unit=None), n_boot=10, allow_unlinked=True)
    assert r['pairing_verified'] is False and r['identity_verified'] is False and r['b']['linked'] is False
    with pytest.raises(ValueError, match='e2e_full'):
        OA.compare_tair(a, b, mode='e2e_full', n_boot=10)
    assert out['full_set'] is True
    with pytest.raises(ValueError, match='different image sets'):
        OA.compare_tair(a, dict(b, expected_stems=sorted(stems)[1:]), n_boot=10)
    t = out['transitions']['all']
    assert t['wrong->right'] + t['right->wrong'] == 1000  # instance 0 of every image flipped
    assert sum(t.values()) == 2206 and set(out['transitions']) == {'all', 'height_bin', 'length_bin', 'kind', 'level'}
    assert out['e2e_hmean_diff']['n_clusters'] == 986


# --------------------------------------------------------------------------- region recognition

def test_rectify_straight_and_curved():
    img = np.zeros((100, 200, 3), np.uint8)
    img[40:60, 20:100] = (255, 0, 0)
    img[40:60, 100:180] = (0, 0, 255)
    top = [[20 + 160 * i / 7, 40] for i in range(8)]
    bottom = [[20 + 160 * i / 7, 60] for i in range(8)][::-1]
    crop = R.rectify(img, top + bottom, out_h=32)
    assert crop.shape[0] == 32 and abs(crop.shape[1] - 256) <= 7  # 160 x 20 at height 32
    assert crop[16, 10, 0] > 200 and crop[16, -10, 2] > 200       # red left, blue right: reading order kept
    # an arc keeps the text band: a curved polygon still yields a 32-high strip
    arc_top = [[20 + 20 * i, 40 + 0.5 * (i - 3.5) ** 2] for i in range(8)]
    arc_bot = [[x, y + 20] for x, y in arc_top][::-1]
    assert R.rectify(img, arc_top + arc_bot).shape[0] == 32


def test_region_ocr_with_fake_recogniser(tmp_path, monkeypatch):
    ann = {'sa_1_crop_0': {'0': {'text_instances': [
        {'text': 'AB', 'polygon': [[10 + 4 * i, 10] for i in range(8)] + [[10 + 4 * i, 20] for i in range(8)][::-1]},
        {'text': 'ГА', 'polygon': [[10 + 4 * i, 30] for i in range(8)] + [[10 + 4 * i, 40] for i in range(8)][::-1]},
        {'text': '7.', 'polygon': [[10 + 4 * i, 50] for i in range(8)] + [[10 + 4 * i, 60] for i in range(8)][::-1]}]}}}
    (tmp_path / 'a.json').write_text(json.dumps(ann))
    monkeypatch.setitem(T.ANNOTATIONS, 'toy', str(tmp_path / 'a.json'))
    seen = []

    def fake(crops):
        seen.extend(c.shape for c in crops)
        return [('ab', 0.9), ('XX', 0.5), ('1', 0.4)]
    rows = R.region_ocr({'sa_1_crop_0': np.zeros((64, 64, 3), np.uint8)}, 'toy', fake)
    assert [r['correct'] for r in rows] == [True, None, False] and all(h == 32 for h, _, _ in seen)
    assert rows[2]['instance_ned'] == 1.0 and rows[1]['in_charset'] is False and rows[1]['edits'] is None
    s = R.summarize(rows)
    assert s['n_scored'] == 2 and s['word_accuracy'] == 0.5 and s['n_out_of_charset'] == 1
    other = [dict(r, correct=(not r['correct']) if r['correct'] is not None else None) for r in rows]
    cmp_ = OA.compare_region_rows(rows, other, 'satext_lv1', n_boot=100)
    assert cmp_['accuracy_diff']['mean'] == 0.0 and cmp_['transitions']['all']['right->wrong'] == 1


# --------------------------------------------------------------------------- image export in eval_looped

def test_export_images_all_and_named(tmp_path, monkeypatch):
    import test_eval_core as TC
    E, fake, argv = TC._fake_setup(tmp_path, monkeypatch)
    coco = {'images': [{'file_name': f'{s}.png'} for s in ('a', 'b', 'c')]}
    (tmp_path / 'coco.json').write_text(json.dumps(coco))
    monkeypatch.setitem(O.TAIR_DATASETS, 'toy', ('samtext_lv1', 'samtext', str(tmp_path / 'coco.json')))
    monkeypatch.setitem(E.TAIR_DATASETS, 'toy', ('samtext_lv1', 'samtext', str(tmp_path / 'coco.json')))
    TC._run(E, monkeypatch, argv + ['--export_images'])
    out = tmp_path / 'out' / 'ck_ema' / 'toy'
    assert sorted(os.listdir(out / 'seed0_steps1_loops1_nofix_export')) == ['a.png', 'b.png', 'c.png']
    assert not (out / 'seed1_steps1_loops1_nofix_export').exists()  # seed 0 only
    s0 = json.loads((out / 'seed0_steps1_loops1_nofix.summary.json').read_text())
    ex = s0['export']
    assert s0['manifest']['export_images'] is True and ex['dir'].endswith('_export') and ex['n_images'] == 3
    assert ex['sha256'] == O.image_dir_fingerprint(ex['dir'], ['a.png', 'b.png', 'c.png'])
    unit, fp = O.linked_unit(ex['dir'], 'toy')  # the OCR runners find and verify the unit before scoring
    assert unit['seed'] == 0 and unit['n_loops'] == 1 and fp == ex['sha256']
    assert unit['identity'] == [s0['manifest']['weights_sha256'], s0['manifest']['args_json_sha256']]
    assert O.unit_of(str(tmp_path)) is None
    s1 = json.loads((out / 'seed1_steps1_loops1_nofix.summary.json').read_text())
    assert s1['manifest']['export_images'] is False
    # a finished unit without export, asked again with --export_images: manifest mismatch, loud
    os.replace(out / 'seed0_steps1_loops1_nofix_export', tmp_path / 'moved')
    s0['manifest']['export_images'] = False
    (out / 'seed0_steps1_loops1_nofix.summary.json').write_text(json.dumps(s0))
    with pytest.raises(SystemExit, match='export_images'):
        TC._run(E, monkeypatch, argv + ['--export_images'])


def test_export_name_check_against_coco(tmp_path, monkeypatch):
    import eval_looped as E
    (tmp_path / 'coco.json').write_text(json.dumps({'images': [{'file_name': f'{s}.png'} for s in 'abc']}))
    monkeypatch.setitem(O.TAIR_DATASETS, 'toy2', ('samtext_lv1', 'samtext', str(tmp_path / 'coco.json')))
    part = tmp_path / 'u_export.partial'
    part.mkdir()
    for s in ('a', 'z'):
        (part / f'{s}.png').write_bytes(b'')
    with pytest.raises(AssertionError, match='not in the TAIR coco json'):
        E.check_export(str(part), 'toy2', ['a', 'z'])
    with pytest.raises(AssertionError, match='unexpected export contents'):
        E.check_export(str(part), 'toy2', ['a'])
    os.remove(part / 'z.png')
    for s in ('b', 'c'):
        (part / f'{s}.png').write_bytes(s.encode())
    ex = E.check_export(str(part), 'toy2', ['a', 'b', 'c'])
    assert ex['dir'].endswith('u_export') and ex['n_images'] == 3
    assert E.finish_export(ex) == ex['dir'] and sorted(os.listdir(ex['dir'])) == ['a.png', 'b.png', 'c.png']


def _exported_unit(tmp_path, monkeypatch):
    import test_eval_core as TC
    E, fake, argv = TC._fake_setup(tmp_path, monkeypatch)
    (tmp_path / 'coco.json').write_text(json.dumps({'images': [{'file_name': f'{s}.png'} for s in 'abc']}))
    for mod in (O, E):
        monkeypatch.setitem(mod.TAIR_DATASETS, 'toy', ('samtext_lv1', 'samtext', str(tmp_path / 'coco.json')))
    TC._run(E, monkeypatch, argv + ['--export_images'])
    out = tmp_path / 'out' / 'ck_ema' / 'toy'
    return E, TC, argv, out, out / 'seed0_steps1_loops1_nofix_export'


def test_runners_refuse_bad_image_dirs_before_scoring(tmp_path, monkeypatch):
    from looped_eval import ocr_abcnet as OB
    E, TC, argv, out, ex = _exported_unit(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(O.subprocess, 'call', lambda *a, **k: calls.append(a) or 0)
    # tampered after export
    (ex / 'b.png').write_bytes(b'changed')
    for runner in (lambda: O.run('testr', 'toy', str(ex), str(tmp_path / 'o1'), 0),
                   lambda: OB.run('toy', str(ex), str(tmp_path / 'o2'), 0)):
        with pytest.raises(SystemExit, match='content hash differs'):
            runner()
    # re-used elsewhere (copied away from its unit): no linked unit
    import shutil
    shutil.copytree(ex, tmp_path / 'copy_export')
    with pytest.raises(SystemExit, match='no eval_looped unit'):
        O.run('testr', 'toy', str(tmp_path / 'copy_export'), str(tmp_path / 'o3'), 0)
    # an unfinished export
    shutil.copytree(ex, tmp_path / 'x_export.partial')
    with pytest.raises(SystemExit, match='partial'):
        O.run('testr', 'toy', str(tmp_path / 'x_export.partial'), str(tmp_path / 'o4'), 0, allow_unlinked=True)
    assert calls == [] and not (tmp_path / 'o1').exists()


def test_unlinked_override_marks_result(tmp_path, monkeypatch, capsys):
    E, TC, argv, out, ex = _exported_unit(tmp_path, monkeypatch)
    import shutil
    shutil.copytree(ex, tmp_path / 'ext')
    monkeypatch.setattr(O.subprocess, 'call', lambda *a, **k: 0)
    monkeypatch.setattr(O, 'collect', lambda *a, **k: {'protocol': {}, 'modes': {}, 'lexicon_invalid': False})
    O.main(['--images', str(tmp_path / 'ext'), '--dataset', 'toy', '--spotter', 'testr', '--out',
            str(tmp_path / 'o'), '--gpu', '0', '--allow_unlinked_images'])
    res = json.loads((tmp_path / 'o' / 'result.json').read_text())
    assert res['linked'] is False and res['unit'] is None
    assert O.UNLINKED_BANNER in capsys.readouterr().out
    # a linked export scores as linked
    O.main(['--images', str(ex), '--dataset', 'toy', '--spotter', 'testr', '--out', str(tmp_path / 'o2'), '--gpu', '0'])
    assert json.loads((tmp_path / 'o2' / 'result.json').read_text())['linked'] is True


def test_export_rename_happens_after_summary(tmp_path, monkeypatch):
    E, TC, argv, out, ex = _exported_unit(tmp_path, monkeypatch)
    # simulate a crash between the summary write and the rename: the next run finishes the rename
    os.replace(ex, str(ex) + '.partial')
    TC._run(E, monkeypatch, argv + ['--export_images'])
    assert ex.is_dir() and not os.path.exists(str(ex) + '.partial')
    # ... but only if the .partial content matches the hash recorded in the summary
    os.replace(ex, str(ex) + '.partial')
    (tmp_path / 'out' / 'ck_ema' / 'toy' / 'seed0_steps1_loops1_nofix_export.partial' / 'a.png').write_bytes(b'x')
    with pytest.raises(SystemExit, match='no matching .partial'):
        TC._run(E, monkeypatch, argv + ['--export_images'])


def test_lexicon_invalid_drops_e2e_full(tmp_path):
    d = _run_dir(tmp_path, 'abcnet_samtext_lv1')
    with open(os.path.join(d, 'run.log'), 'a') as f:
        f.write('[07/13 02:20:56] adet WARNING: Full lexicon/pair file not found for x at y or z\n')
    res = O.collect(d, 'abcnet', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
    assert res['lexicon_invalid'] and 'e2e_full' not in res['protocol'] and 'e2e_full' not in res['modes']
    assert 'e2e_none' in res['modes']
    with pytest.raises(ValueError, match='e2e_full'):
        OA.compare_tair(res, dict(res, images_sha256='other'), mode='e2e_full', n_boot=10)


def test_instance_set_and_polygons_validated():
    ann = T.load_annotations('satext_lv1')
    # an image with two instances that share the same string
    stem = next(s for s, inst in ann.items() if len(inst) >= 2 and inst[0]['text'] == inst[1]['text'])
    rows = [{'stem': stem, 'gt_idx': i, 'gt_text': t['text'], 'polygon': t['polygon']} for i, t in enumerate(ann[stem])]
    C.validate_instances(rows, 'satext_lv1', [stem], 'polygon', 1e-6)
    swapped = [dict(rows[0], polygon=rows[1]['polygon']), dict(rows[1], polygon=rows[0]['polygon'])] + rows[2:]
    with pytest.raises(ValueError, match='px from annotation'):
        C.validate_instances(swapped, 'satext_lv1', [stem], 'polygon', 1e-6)
    with pytest.raises(ValueError, match='missing'):
        C.validate_instances(rows[1:], 'satext_lv1', [stem], 'polygon', 1e-6)
    with pytest.raises(ValueError, match='duplicate'):
        C.validate_instances(rows + rows[:1], 'satext_lv1', [stem], 'polygon', 1e-6)
    with pytest.raises(ValueError, match='GT text'):
        C.validate_instances([dict(rows[0], gt_text='?')] + rows[1:], 'satext_lv1', [stem], 'polygon', 1e-6)


def test_protocol_details_validated(tmp_path):
    d = _run_dir(tmp_path, 'testr_samtext_lv1')
    p = os.path.join(d, 'details', 'sa_827563_crop_0.json')
    j = json.load(open(p))
    a, b = j['unmatched_gt']  # '3' and '4': swap their polygons
    a['gt_points'], b['gt_points'] = b['gt_points'], a['gt_points']
    json.dump(j, open(p, 'w'))
    with pytest.raises(ValueError, match='px from annotation'):
        O.collect(d, 'testr', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
    j['unmatched_gt'] = [b]  # one instance missing
    b['gt_points'] = a['gt_points']
    json.dump(j, open(p, 'w'))
    with pytest.raises(ValueError, match='missing'):
        O.collect(d, 'testr', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)


def test_whole_image_omission_is_caught(tmp_path):
    # the default expected set is the whole dataset (from the coco json), not what the output contains
    with pytest.raises(ValueError, match='lacks 997 expected images'):
        O.collect(_run_dir(tmp_path, 'testr_samtext_lv1'), 'testr', 'satext_lv1', lexicon=False)
    # an image absent from BOTH summary.csv and the details is caught against the recorded set
    d = _run_dir(tmp_path / 'x', 'testr_samtext_lv1')
    os.remove(os.path.join(d, 'details', 'sa_828073_crop_1.json'))
    csv_p = os.path.join(d, 'details', 'summary.csv')
    lines = [x for x in open(csv_p).read().splitlines() if not x.startswith('sa_828073_crop_1,')]
    open(csv_p, 'w').write('\n'.join(lines) + '\n')
    with pytest.raises(ValueError, match='lacks 1 expected images'):
        O.collect(d, 'testr', 'satext_lv1', lexicon=False, expected_stems=FIX_STEMS)
