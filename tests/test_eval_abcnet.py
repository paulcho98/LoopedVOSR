"""CPU tests for ABCNet v2 recognition inside ground-truth regions (E3), everything not needing the model.

tests/fixtures/abcnet_regions/ holds output recorded on CPU inside abcnet_tair (2026-12-12): the region
recogniser run with --device cpu --cpu_smoke --limit 2 on two SA-Text HQ images (3 instances), its
processed-image manifest, and for those instances the decoder's per-step log-probabilities, recognised
indices, decoded strings and confidences. These fixtures test decoding and plumbing only, NOT geometry:
the CPU BezierAlign forward omits the aligned -0.5 offset of the CUDA kernel. The first GPU agreement
run is the geometry check.
Run: CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_eval_abcnet.py
"""
import importlib.util
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
FIX = os.path.join(ROOT, 'tests', 'fixtures', 'abcnet_regions')

from looped_eval.tair import bezier as B  # noqa: E402
from looped_eval import ocr_abcnet as OB  # noqa: E402
from looped_eval import ocr_tair as O  # noqa: E402
from looped_eval import text_regions as T  # noqa: E402


def _script():
    spec = importlib.util.spec_from_file_location('abcnet_regions', OB.SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _poly(top_fn, bottom_fn, n=8):
    """16-point polygon in our annotation layout: top in reading direction, then bottom reversed."""
    u = np.linspace(0, 1, n)
    top = np.stack([top_fn(x) for x in u])
    bottom = np.stack([bottom_fn(x) for x in u])[::-1]
    return np.concatenate([top, bottom]).tolist()


# --------------------------------------------------------------------------- Bezier fitting

def test_straight_text():
    poly = _poly(lambda u: (100 + 200 * u, 50.0), lambda u: (100 + 200 * u, 80.0))
    b, info = B.polygon_to_bezier(poly)
    c = b.reshape(8, 2)
    assert info['fit_rms'] < 1e-9 and not info['reversed'] and not info['vertical']
    assert np.allclose(c[:4, 1], 50) and np.allclose(c[4:, 1], 80)
    assert np.allclose(c[0], [100, 50]) and np.allclose(c[3], [300, 50])
    # bottom stored from the reading END back to the start (ABCNet layout): BezierAlign reverses it
    assert np.allclose(c[4], [300, 80]) and np.allclose(c[7], [100, 80])
    top_u0, bot_u0 = c[0], c[7]  # what BezierAlign pairs at u = 0 (p0 with stored point 7)
    assert top_u0[0] == pytest.approx(bot_u0[0]) and top_u0[1] < bot_u0[1]


def test_curved_text_exact_cubic():
    ctrl_t = np.array([[50, 200], [150, 100], [250, 100], [350, 200]], float)
    ctrl_b = ctrl_t + [0, 40]
    pts_t = B.eval_cubic(ctrl_t, np.linspace(0, 1, 8))
    pts_b = B.eval_cubic(ctrl_b, np.linspace(0, 1, 8))
    poly = np.concatenate([pts_t, pts_b[::-1]])
    b, info = B.polygon_to_bezier(poly)
    # chord-length parameters differ from the generating ones, so the least-squares fit is close, not
    # exact: within 5% of the 40-px text height (ABCNet's own generator makes the same approximation)
    assert info['fit_rms'] < 0.05 * 40
    c = b.reshape(8, 2)
    assert np.allclose(c[0], ctrl_t[0], atol=4) and np.allclose(c[3], ctrl_t[3], atol=4)
    assert np.allclose(c[4], ctrl_b[3], atol=4) and np.allclose(c[7], ctrl_b[0], atol=4)
    # the fitted curves pass close to every annotated point
    top = B.eval_cubic(c[:4], np.linspace(0, 1, 400))
    assert max(np.min(np.linalg.norm(top - p, axis=1)) for p in pts_t) < 2.0


def test_reversed_orientation_detected_and_fixed():
    poly = _poly(lambda u: (100 + 200 * u, 50.0 + 20 * u * u), lambda u: (100 + 200 * u, 80.0 + 20 * u * u))
    b0, i0 = B.polygon_to_bezier(poly)
    b1, i1 = B.polygon_to_bezier(poly[::-1])  # listed the other way round: negative area
    assert B.signed_area(poly) > 0 > B.signed_area(poly[::-1])
    assert i1['reversed'] and not i0['reversed'] and np.allclose(b0, b1)


def test_vertical_flag_and_errors():
    poly = _poly(lambda u: (100.0, 50 + 200 * u), lambda u: (70.0, 50 + 200 * u))  # reading downwards
    _, info = B.polygon_to_bezier(poly)
    assert info['vertical']
    with pytest.raises(ValueError, match='16-point'):
        B.polygon_to_bezier(poly[:10])
    with pytest.raises(ValueError, match='zero area'):
        B.polygon_to_bezier([[1.0, 1.0]] * 16)


def test_scaling_to_network_input():
    b, _ = B.polygon_to_bezier(_poly(lambda u: (10 + 100 * u, 20.0), lambda u: (10 + 100 * u, 40.0)))
    s = B.scale_bezier(b, 1000 / 512, 1000 / 512).reshape(8, 2)
    assert np.allclose(s, b.reshape(8, 2) * 1000 / 512)
    s2 = B.scale_bezier(b, 2.0, 0.5).reshape(8, 2)
    assert np.allclose(s2[:, 0], b.reshape(8, 2)[:, 0] * 2) and np.allclose(s2[:, 1], b.reshape(8, 2)[:, 1] * 0.5)


def test_real_polygons_fit_well():
    for ds in ('satext_lv1', 'realtext'):
        rel, rev = [], 0
        for inst in T.load_annotations(ds).values():
            for t in inst:
                _, info = B.polygon_to_bezier(t['polygon'])
                q = np.asarray(t['polygon'])
                rel.append(info['fit_rms'] / np.linalg.norm(q[:8] - q[::-1][:8], axis=1).mean())
                rev += info['reversed']
        assert rev == 0 and np.percentile(rel, 99) < 0.05 and max(rel) < 0.15


# --------------------------------------------------------------------------- recorded decoder outputs

def test_recorded_decoding_and_confidence():
    with open(os.path.join(FIX, 'fixture.json')) as f:
        fx = json.load(f)
    labels, voc = fx['ctlabels'], fx['voc_size']
    assert voc == 96 and len(labels) == 95
    m = _script()
    for it in fx['items']:
        lp = np.asarray(it['logp'])  # (25 steps, 97)
        assert lp.argmax(1).tolist() == it['rec']
        # the protocol's decode: c < 95 -> character, 95 -> '口', 96 (end/pad) skipped, all 25 steps
        s = ''.join(labels[c] if c < voc - 1 else ('口' if c == voc - 1 else '') for c in it['rec'])
        assert s == it['pred']
        assert m.confidence(it['logp']) == pytest.approx(it['confidence'], rel=1e-12)
        k = it['rec'].index(96) + 1
        assert it['confidence'] == pytest.approx(math.exp(lp.max(1)[:k].mean()), rel=1e-12)


def test_confidence_definition():
    m = _script()
    lp = [[math.log(0.5)] + [-50.0] * 96, [-50.0] * 96 + [math.log(0.8)], [0.0] + [-50.0] * 96]
    assert m.confidence(lp) == pytest.approx(math.sqrt(0.5 * 0.8))  # stops at the first end token


def test_syncbn_swap_is_exact_in_eval():
    m = _script()
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1), torch.nn.SyncBatchNorm(4))
    net[1].running_mean.uniform_(-1, 1)
    net[1].running_var.uniform_(0.5, 2)
    net[1].weight.data.uniform_(0.5, 1.5)
    net.eval()
    x = torch.randn(2, 3, 5, 5)
    ref = torch.nn.functional.batch_norm(net[0](x), net[1].running_mean, net[1].running_var, net[1].weight,
                                         net[1].bias, False, 0.0, net[1].eps)
    m.syncbn_to_bn(net)
    assert isinstance(net[1], torch.nn.BatchNorm2d) and torch.equal(net(x), ref)


# --------------------------------------------------------------------------- runner and parsing

def test_collect_recorded_rows():
    path = os.path.join(FIX, 'regions_hq_2images.jsonl')  # recorded with --device cpu --cpu_smoke --limit 2
    with pytest.raises(ValueError, match='not reportable'):  # CPU smoke output is refused by default
        OB.collect(path, 'satext_lv1', expected_stems=TWO)
    rows, summary, info = OB.collect(path, 'satext_lv1', expected_stems=TWO, allow_smoke=True)
    assert len(rows) == 3 and all(r['correct'] for r in rows) and summary['word_accuracy'] == 1.0
    assert {'height_bin', 'length_bin', 'kind', 'level', 'fit_rms', 'fit_max', 'poor_fit'} <= set(rows[0])
    assert info == {'device': 'cpu', 'reportable': False, 'limit': 2, 'n_processed_images': 2,
                    'expected_stems': TWO, 'full_set': False}
    assert OB.requested_stems('satext_lv1', 2) == TWO  # what the runner records for --limit 2 (coco order)


TWO = ['sa_827563_crop_0', 'sa_827622_crop_0']


def _write(tmp_path, lines, images=None, limit=2, reportable=False):
    bad = tmp_path / 'r.jsonl'
    bad.write_text(''.join(json.dumps(r) + '\n' for r in lines))
    images = images if images is not None else sorted({r['stem'] for r in lines}) or ['sa_827563_crop_0']
    (tmp_path / 'r.jsonl.images.json').write_text(json.dumps(
        {'images': images, 'limit': limit, 'device': 'cpu' if not reportable else 'cuda', 'reportable': reportable}))
    return str(bad)


def test_collect_rejects_mismatch(tmp_path):
    with open(os.path.join(FIX, 'regions_hq_2images.jsonl')) as f:
        lines = [json.loads(x) for x in f]
    c = lambda p, exp=TWO: OB.collect(p, 'satext_lv1', expected_stems=exp, allow_smoke=True)  # noqa: E731
    with pytest.raises(ValueError, match='GT text'):
        c(_write(tmp_path, [dict(r, gt_text='X') if i == 0 else r for i, r in enumerate(lines)]))
    # an image the run was asked for but did not process (absent from manifest and rows)
    with pytest.raises(ValueError, match='expected exactly 2'):
        c(_write(tmp_path, lines[:2], images=['sa_827563_crop_0']))
    with pytest.raises(ValueError, match='missing'):
        c(_write(tmp_path, lines[1:], images=['sa_827563_crop_0', 'sa_827622_crop_0']))
    with pytest.raises(ValueError, match='duplicate'):
        c(_write(tmp_path, lines + lines[:1]))
    a, b = lines[0], lines[1]  # two instances of one image: swap their polygons
    with pytest.raises(ValueError, match='px from annotation'):
        c(_write(tmp_path, [dict(a, polygon=b['polygon']), dict(b, polygon=a['polygon'])] + lines[2:]))
    # an image in the manifest without rows (instances of a processed image missing)
    with pytest.raises(ValueError, match='missing'):
        c(_write(tmp_path, lines[:2], images=['sa_827563_crop_0', 'sa_827622_crop_0']))
    # zero rows
    with pytest.raises(ValueError, match='no rows'):
        c(_write(tmp_path, [], images=['sa_827563_crop_0']))
    # by default the expected set is the whole dataset, not what the output contains
    with pytest.raises(ValueError, match='expected exactly 1000'):
        c(_write(tmp_path, lines, limit=None), exp=None)
    with pytest.raises(ValueError, match='expected exactly 2'):
        c(_write(tmp_path, lines, images=['sa_827563_crop_0', 'sa_827622_crop_0', 'not_an_image']))
    with pytest.raises(ValueError, match='outside'):
        c(_write(tmp_path, lines), exp=['not_an_image'])


def test_poor_fit_flag():
    ok, _ = B.polygon_to_bezier(_poly(lambda u: (100 + 200 * u, 50.0), lambda u: (100 + 200 * u, 80.0)))
    kink = np.asarray(_poly(lambda u: (100 + 200 * u, 50.0), lambda u: (100 + 200 * u, 80.0)))
    kink[3, 1] -= 12  # one top point 12 px off a 30-px-high word: more than 10% of the height from any cubic
    _, info = B.polygon_to_bezier(kink)
    assert info['poor_fit'] and info['fit_max'] > 0.1 * 30
    _, info_ok = B.polygon_to_bezier(_poly(lambda u: (100 + 200 * u, 50.0), lambda u: (100 + 200 * u, 80.0)))
    assert not info_ok['poor_fit'] and info_ok['fit_max'] < 1e-6
    n = sum(B.polygon_to_bezier(t['polygon'])[1]['poor_fit'] for inst in T.load_annotations('satext_lv1').values()
            for t in inst)
    assert n == 10


def test_build_command(tmp_path):
    with pytest.raises(SystemExit, match='cpu_smoke'):
        OB.build_command('realtext', str(tmp_path), str(tmp_path / 'o'), device='cpu', limit=2)
    cmd = OB.build_command('realtext', str(tmp_path), str(tmp_path / 'o'), device='cpu', limit=2, cpu_smoke=True)
    assert cmd[1] == '-I' and cmd[2] == OB.SCRIPT and cmd[cmd.index('--device') + 1] == 'cpu' and '--cpu_smoke' in cmd
    assert cmd[cmd.index('--annotations') + 1] == T.ANNOTATIONS['realtext']
    assert cmd[cmd.index('--name') + 1].startswith('real_benchmark__lvosr_regions_')
    assert ('--remap' in cmd) == (not os.path.isdir(O.OLD_ROOT))
    assert '--cpu_smoke' not in OB.build_command('realtext', str(tmp_path), str(tmp_path / 'o'))


def _region(rows, **kw):
    return {'dataset': 'satext_lv1', 'images_sha256': 'h', 'rows': rows, 'limit': None, 'reportable': True,
            'expected_stems': ['s'], 'full_set': True, **kw}


def _tair(preds, corrects, **kw):
    inst = [{'stem': 's', 'gt_idx': i, 'pred': p, 'correct': c, 'outcome': 'missed' if p is None else
             ('correct' if c else 'wrong_text')} for i, (p, c) in enumerate(zip(preds, corrects))]
    return {'spotter': 'abcnet', 'dataset': 'satext_lv1', 'images_sha256': 'h', 'expected_stems': ['s'],
            'full_set': True, 'modes': {'e2e_none': {'instances': inst}}, **kw}


ROWS = [{'stem': 's', 'gt_idx': i, 'pred': p, 'correct': c} for i, (p, c) in
        enumerate([('ABC', True), ('XY', False), ('Q', True), ('W', True), ('Z', True)])]


def test_agreement_criteria():
    ok = OB.agreement(_region(ROWS), _tair(['abc', 'XY', 'Q', 'W', None], [True, False, True, True, False]))
    assert ok['n_spotting_matched'] == ok['n_compared'] == 4 and ok['agreement'] == 1.0 and ok['passed']
    assert 'casefold' in ok['definitions']['agreement']
    bad = OB.agreement(_region(ROWS), _tair(['abc', 'XX', 'P', 'V', 'Z'], [True, False, True, True, True]))
    assert bad['agreement'] == pytest.approx(2 / 5) and not bad['passed']
    # case folding only: punctuation is not normalised away
    rows = [dict(ROWS[0], pred='WORD!')]
    assert OB.agreement(_region(rows), _tair(['word'], [False]))['agreement'] == 0.0
    assert OB.agreement(_region(rows), _tair(['word!'], [False]))['agreement'] == 1.0
    with pytest.raises(ValueError, match='images_sha256'):
        OB.agreement(_region(ROWS, images_sha256='other'), _tair(['a'] * 5, [True] * 5))


def test_agreement_refuses_partial_inputs():
    t = _tair(['abc', 'XY', 'Q', 'W', 'Z'], [True, False, True, True, True])
    with pytest.raises(ValueError, match='full, reportable'):
        OB.agreement(_region(ROWS, limit=50), t)
    with pytest.raises(ValueError, match='full, reportable'):
        OB.agreement(_region(ROWS, reportable=False), t)
    with pytest.raises(ValueError, match='5 matched spotting instances but 4'):
        OB.agreement(_region(ROWS[:4]), t)  # a matched instance without a region row
    # both sides must record the SAME FULL image set (review RG-01, round 2): a limited or older spotting
    # result must not let the check pass on a subset
    one = _tair(['abc'], [True])
    assert OB.agreement(_region(ROWS[:1]), one)['passed']                       # baseline: would pass
    for bad in (dict(one, full_set=False), {k: v for k, v in one.items() if k != 'full_set'},
                {k: v for k, v in one.items() if k != 'expected_stems'}, dict(one, expected_stems=None)):
        with pytest.raises(ValueError, match='full image set on both sides'):
            OB.agreement(_region(ROWS[:1]), bad)
    with pytest.raises(ValueError, match='full image set on both sides'):
        OB.agreement(_region(ROWS[:1], full_set=False), one)
    with pytest.raises(ValueError, match='different image sets'):
        OB.agreement(_region(ROWS[:1]), dict(one, expected_stems=['s', 't']))


def test_failed_agreement_exits_nonzero(tmp_path, monkeypatch):
    region = dict(_region(ROWS), summary={}, linked=True)
    monkeypatch.setattr(OB, 'run', lambda *a, **k: region)
    (tmp_path / 'tair.json').write_text(json.dumps(_tair(['abc', 'XX', 'P', 'V', 'Z'], [True] * 5)))
    (tmp_path / 'o').mkdir()
    with pytest.raises(SystemExit, match='AGREEMENT CHECK FAILED'):
        OB.main(['--images', 'x', '--dataset', 'satext_lv1', '--out', str(tmp_path / 'o'), '--gpu', '0',
                 '--agreement_with', str(tmp_path / 'tair.json')])
    assert json.loads((tmp_path / 'o' / 'agreement.json').read_text())['passed'] is False
    with pytest.raises(SystemExit):  # limited or CPU runs cannot be combined with the agreement check
        OB.main(['--images', 'x', '--dataset', 'satext_lv1', '--out', str(tmp_path / 'o'), '--gpu', '0',
                 '--limit', '5', '--agreement_with', str(tmp_path / 'tair.json')])


def test_unlinked_region_results(tmp_path, monkeypatch):
    import shutil
    sys.path.insert(0, os.path.join(ROOT, 'tests'))
    import test_eval_ocr as TO
    E, TC, argv, out, ex = TO._exported_unit(tmp_path, monkeypatch)
    shutil.copytree(ex, tmp_path / 'ext')
    with pytest.raises(SystemExit, match='no eval_looped unit'):
        OB.run('toy', str(tmp_path / 'ext'), str(tmp_path / 'o1'), 0)
    monkeypatch.setattr(OB.subprocess, 'call', lambda *a, **k: 0)
    monkeypatch.setitem(T.ANNOTATIONS, 'toy', 'not-read-collect-is-faked')
    monkeypatch.setattr(OB, 'collect', lambda *a, **k: ([], {}, {'device': 'cuda', 'reportable': True,
                                                                 'limit': None, 'n_processed_images': 3,
                                                                 'expected_stems': ['a', 'b', 'c'],
                                                                 'full_set': True}))
    res = OB.run('toy', str(tmp_path / 'ext'), str(tmp_path / 'o2'), 0, allow_unlinked=True)
    assert res['linked'] is False and res['unit'] is None
    linked = OB.run('toy', str(ex), str(tmp_path / 'o3'), 0)
    assert linked['linked'] is True and linked['unit']['identity']
    from looped_eval import ocr_analyze as OA
    with pytest.raises(ValueError, match='not comparable'):
        OA.compare_regions(res, linked, allow_unlinked=True, allow_unverified=True)
    with pytest.raises(ValueError, match='not reportable'):
        OA.compare_regions(dict(linked, reportable=False), dict(linked, images_sha256='x'))
    # a linked result whose unit carries no checkpoint identity never enters a region comparison,
    # whatever overrides are given (review RG-05, round 2)
    noid = dict(linked, unit=dict(linked['unit'], identity=None), images_sha256='y')
    for kw in ({}, {'allow_unverified': True}, {'allow_unverified': True, 'allow_unlinked': True}):
        with pytest.raises(ValueError, match='no checkpoint identity'):
            OA.compare_regions(noid, dict(linked, images_sha256='x'), **kw)
        with pytest.raises(ValueError, match='no checkpoint identity'):
            OA.compare_regions(dict(linked, images_sha256='x'), noid, **kw)


def test_regions_script_parses_under_env_python():
    py = f'{O.CONDA}/abcnet_tair/bin/python'
    if not os.path.isfile(py):
        pytest.skip('abcnet_tair not present')
    for f in (OB.SCRIPT, os.path.join(os.path.dirname(OB.SCRIPT), 'bezier.py')):
        r = subprocess.run([py, '-I', '-c', 'import ast,sys; ast.parse(open(sys.argv[1]).read())', f],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
