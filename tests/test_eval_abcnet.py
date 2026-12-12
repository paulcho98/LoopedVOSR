"""CPU tests for ABCNet v2 recognition inside ground-truth regions (E3), everything not needing the model.

tests/fixtures/abcnet_regions/ holds output recorded on CPU inside abcnet_tair (2026-12-12): the region
recogniser run with --device cpu on two SA-Text HQ images (3 instances), and for those instances the
decoder's per-step log-probabilities, recognised indices, decoded strings and confidences.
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
    rows, summary = OB.collect(os.path.join(FIX, 'regions_hq_2images.jsonl'), 'satext_lv1')
    assert len(rows) == 3 and all(r['correct'] for r in rows) and summary['word_accuracy'] == 1.0
    assert {'height_bin', 'length_bin', 'kind', 'level', 'fit_rms'} <= set(rows[0])


def test_collect_rejects_mismatch(tmp_path):
    with open(os.path.join(FIX, 'regions_hq_2images.jsonl')) as f:
        lines = [json.loads(x) for x in f]
    bad = tmp_path / 'r.jsonl'
    bad.write_text(''.join(json.dumps(dict(r, gt_text='X') if i == 0 else r) + '\n' for i, r in enumerate(lines)))
    with pytest.raises(ValueError, match='GT text'):
        OB.collect(str(bad), 'satext_lv1')
    bad.write_text(''.join(json.dumps(r) + '\n' for r in lines[1:]))
    with pytest.raises(ValueError, match='missing'):
        OB.collect(str(bad), 'satext_lv1')
    bad.write_text(''.join(json.dumps(r) + '\n' for r in lines + lines[:1]))
    with pytest.raises(ValueError, match='duplicate'):
        OB.collect(str(bad), 'satext_lv1')
    a, b = lines[0], lines[1]  # two instances of one image: swap their polygons
    bad.write_text(''.join(json.dumps(r) + '\n' for r in [dict(a, polygon=b['polygon']), dict(b, polygon=a['polygon'])]
                           + lines[2:]))
    with pytest.raises(ValueError, match='px from annotation'):
        OB.collect(str(bad), 'satext_lv1')


def test_build_command(tmp_path):
    cmd = OB.build_command('realtext', str(tmp_path), str(tmp_path / 'o'), device='cpu', limit=2)
    assert cmd[1] == '-I' and cmd[2] == OB.SCRIPT and cmd[cmd.index('--device') + 1] == 'cpu'
    assert cmd[cmd.index('--annotations') + 1] == T.ANNOTATIONS['realtext']
    assert cmd[cmd.index('--name') + 1].startswith('real_benchmark__lvosr_regions_')
    assert ('--remap' in cmd) == (not os.path.isdir(O.OLD_ROOT))


def test_agreement_criteria():
    rows = [{'stem': 's', 'gt_idx': i, 'pred': p, 'correct': c} for i, (p, c) in
            enumerate([('ABC', True), ('XY', False), ('Q', True), ('W', True), ('Z', True)])]
    region = {'dataset': 'satext_lv1', 'images_sha256': 'h', 'rows': rows}

    def tair(preds, corrects):
        inst = [{'stem': 's', 'gt_idx': i, 'pred': p, 'correct': c, 'outcome': 'missed' if p is None else
                 ('correct' if c else 'wrong_text')} for i, (p, c) in enumerate(zip(preds, corrects))]
        return {'spotter': 'abcnet', 'dataset': 'satext_lv1', 'images_sha256': 'h',
                'modes': {'e2e_none': {'instances': inst}}}
    ok = OB.agreement(region, tair(['abc', 'XY', 'Q', 'W', None], [True, False, True, True, False]))
    assert ok['n_matched'] == 4 and ok['agreement'] == 1.0 and ok['passed']
    bad = OB.agreement(region, tair(['abc', 'XX', 'P', 'V', 'Z'], [True, False, True, True, True]))
    assert bad['agreement'] == pytest.approx(2 / 5) and not bad['passed']
    with pytest.raises(ValueError, match='images_sha256'):
        OB.agreement(dict(region, images_sha256='other'), tair(['a'] * 5, [True] * 5))


def test_regions_script_parses_under_env_python():
    py = f'{O.CONDA}/abcnet_tair/bin/python'
    if not os.path.isfile(py):
        pytest.skip('abcnet_tair not present')
    for f in (OB.SCRIPT, os.path.join(os.path.dirname(OB.SCRIPT), 'bezier.py')):
        r = subprocess.run([py, '-I', '-c', 'import ast,sys; ast.parse(open(sys.argv[1]).read())', f],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
