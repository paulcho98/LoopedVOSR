"""CPU tests for the mechanistic loop diagnostics, the backbone check and the paired analysis (E1).

Run: CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_eval_mech.py
"""
import argparse
import json
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import save_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from looped_eval import mech as M  # noqa: E402
from looped_eval import pipeline as P  # noqa: E402
from looped_eval import text_regions as T  # noqa: E402
from looped_eval import analyze as A  # noqa: E402
from looped_eval import data as D  # noqa: E402


def _args(**rec):
    a = argparse.Namespace(resolution=64, patch_size=2, dim=64, depth=2, num_heads=4, mlp_ratio=4, enc_dim=16,
                           encdim_ratio=3, auxiliary_time_cond=True, use_qknorm=True, use_swiglu=True,
                           use_rope=True, use_rmsnorm=True, wo_shift=False, layer_dinov2b_list=[0], ae_type='sd2')
    for k, v in rec.items():
        setattr(a, k, v)
    return a


def _model(mode=None, state_norm='none', seed=0):
    """Tiny LightningDiT with non-zero head and (if looped) non-zero random feedback weights."""
    torch.manual_seed(seed)
    kw = {} if mode is None else dict(loop_fuse=True, loop_feedback=mode, loop_state_norm=state_norm)
    m = P.LightningDiT(**P.model_kwargs(_args(), **kw))
    for prm in m.final_layer.parameters():
        torch.nn.init.normal_(prm, std=0.1)
    for mod in (m.loop_fuse, m.loop_embed):
        if mod is not None:
            for prm in mod.parameters():
                torch.nn.init.normal_(prm, std=0.05)
    m.eval()
    m.forward = m.forward_flexible
    return m


def _inputs(B=2, seed=1):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(B, 8, 8, 8, generator=g), torch.ones(B), torch.zeros(B),
            [torch.randn(B, 16, 16, generator=g)])


# --------------------------------------------------------------------------- correction statistics

def test_gain_identity_and_definitions():
    g = torch.Generator().manual_seed(0)
    target = torch.randn(3, 4, 8, 8, generator=g, dtype=torch.float64)
    est = [torch.randn(3, 4, 8, 8, generator=g, dtype=torch.float64) for _ in range(4)]
    cs = M.correction_stats(target, est)
    for b in range(3):
        for k in range(3):
            e = (target[b] - est[k][b]).flatten()
            e1 = (target[b] - est[k + 1][b]).flatten()
            dd = (est[k + 1][b] - est[k][b]).flatten()
            # |e_k|^2 - |e_{k+1}|^2 = 2<e_k, D_k> - |D_k|^2, so G_k is the relative squared-error reduction
            assert float(e.norm() ** 2 - e1.norm() ** 2) == pytest.approx(float(2 * e @ dd - dd.norm() ** 2), rel=1e-9)
            assert cs['G'][b][k] == pytest.approx(float((e.norm() ** 2 - e1.norm() ** 2) / e.norm() ** 2), rel=1e-9)
            assert cs['r'][b][k] == pytest.approx(float(dd.norm() / e.norm()), rel=1e-12)
            assert cs['a'][b][k] == pytest.approx(float(e @ dd / (e.norm() * dd.norm())), rel=1e-12)


def test_degenerate_cases_are_explicit():
    t = torch.zeros(1, 4)
    x = torch.ones(1, 4)
    cs = M.correction_stats(t, [x, x])  # zero update
    assert (cs['r'][0], cs['a'][0], cs['G'][0]) == ([0.0], [0.0], [0.0])
    cs = M.correction_stats(t, [t, x])  # zero error, non-zero update: undefined
    assert (cs['r'][0], cs['a'][0], cs['G'][0]) == ([None], [None], [None])
    assert M.flat_values(cs) == []
    assert M.mean_structure([{'r': [None]}, {'r': [2.0]}]) == {'r': [{'mean': 2.0, 'n': 1}]}


def test_masked_stats_only_use_masked_elements():
    g = torch.Generator().manual_seed(0)
    tgt = torch.randn(1, 3, 4, 4, generator=g, dtype=torch.float64)
    est = [torch.randn(1, 3, 4, 4, generator=g, dtype=torch.float64) for _ in range(2)]
    mask = torch.zeros(1, 1, 4, 4, dtype=torch.float64)
    mask[..., :2, :] = 1
    full = M.correction_stats(tgt[..., :2, :], [e[..., :2, :] for e in est])
    assert M.masked_correction_stats(tgt, est, mask)['G'][0][0] == pytest.approx(full['G'][0][0], rel=1e-12)


# --------------------------------------------------------------------------- replay

@pytest.mark.parametrize('mode,norm', [('hidden', 'none'), ('hidden', 'rms'), ('hq', 'none'), ('both', 'rms')])
def test_replay_reproduces_model_exactly(mode, norm):
    m = _model(mode, norm)
    x, t, r, z = _inputs()
    with torch._dynamo.config.patch(disable=True), torch.no_grad():
        out, passes = m(x, t, r, z, n_loops=4, return_passes=True)
        rep = M.replay_passes(m, x, t, r, z, 4)
        assert torch.equal(rep['outputs'][-1], out)
        assert all(torch.equal(a, b) for a, b in zip(rep['hidden'], passes['hidden']))
        assert all(torch.equal(a, b) for a, b in zip(rep['outputs'], passes['outputs']))
        assert len(rep['feedback']) == 3 and all(float(f.abs().max()) > 0 for f in rep['feedback'])
        # the recomputed pass input x0 + f_k, run through the blocks, gives the model's next pass
        x0, c0, c, zz, rope = M._prelude(m, x, t, r, z)
        h = x0 + rep['feedback'][0]
        for blk in m.blocks:
            h = blk(h, c0, zz, rope)
        assert torch.equal(h, passes['hidden'][1])


def test_feedback_ratio_and_text_split():
    f = torch.tensor([[[3.0, 4.0], [0.0, 0.0]]])   # token norms 5, 0
    x0 = torch.tensor([[[0.0, 10.0], [1.0, 0.0]]])  # token norms 10, 1
    rho = M.feedback_ratio(f, x0)
    assert rho.tolist() == [[0.5, 0.0]]
    s = M.ratio_summary(rho, coverage=np.array([[1.0, 0.0]]))
    assert s['mean'] == [0.25] and s['text'] == [0.5] and s['nontext'] == [0.0]
    with pytest.raises(AssertionError):
        M.feedback_ratio(f, torch.zeros_like(x0))


# --------------------------------------------------------------------------- text regions

def test_polygon_mask_and_token_coverage():
    inst = [{'polygon': [[0, 0], [15.5, 0], [15.5, 15.5], [0, 15.5]], 'text': 'A', 'bbox': [0, 0, 16, 16]}]
    m = T.polygon_mask(inst, 32)
    assert m[:16, :16].all() and m.sum() == 256
    cov = T.token_coverage(m, 4)
    assert cov[0, 0] == 1.0 and cov[0, 1] == 1.0 and cov[1, 1] == 1.0 and cov[2:, :].sum() == 0


def test_real_annotation_files():
    sa = T.load_annotations('satext_lv2')
    rt = T.load_annotations('realtext')
    assert len(sa) == 1000 and sum(map(len, sa.values())) == 2206
    assert len(rt) == 847 and sum(map(len, rt.values())) == 1857
    pairs, _ = D.dataset_pairs('realtext')
    assert len(T.instances_for('realtext', [p[0] for p in pairs])) == 847
    assert T.load_annotations('realsr') is None
    with pytest.raises(AssertionError, match='no annotation'):
        T.instances_for('realtext', ['not_a_stem'])


# --------------------------------------------------------------------------- end to end (tiny pipeline)

def _tiny_pipeline(mode):
    pipe = object.__new__(P.Pipeline)
    # non-zero head and feedback weights (from _model), loaded through the real strict loader
    pipe.model = P.build_model(_args(loop=True, loop_feedback=mode), _model(mode).state_dict()).eval()
    pipe.model.forward = pipe.model.forward_flexible
    pipe.shared_sampler, pipe.device, pipe.weight_path = False, 'cpu', 'tiny'
    g = torch.Generator().manual_seed(3)
    proj = torch.randn(4, 3, generator=g)

    def encode(imgs):
        x = torch.stack([torch.from_numpy(np.asarray(i, dtype=np.float32) / 255.0).permute(2, 0, 1) for i in imgs])
        lat = torch.einsum('cd,bdhw->bchw', proj, F.avg_pool2d(x, 4))
        return lat, [torch.randn(len(imgs), 16, 16, generator=torch.Generator().manual_seed(4))]
    pipe.encode = encode
    pipe.encode_hq = lambda hq: torch.einsum('cd,bdhw->bchw', proj, F.avg_pool2d(
        torch.from_numpy(np.stack(hq)).permute(0, 3, 1, 2).float() / 255.0, 4))
    pipe.decode = lambda z: torch.tanh(F.interpolate(z[:, :3], scale_factor=4))
    return pipe


@pytest.fixture
def toy(tmp_path, monkeypatch):
    import eval_looped as E
    lq, hq = tmp_path / 'lq', tmp_path / 'hq'
    lq.mkdir(), hq.mkdir()
    rng = np.random.default_rng(0)
    for s in ('sa_1_crop_0', 'sa_1_crop_1', 'sa_2_crop_0'):
        Image.fromarray(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)).save(lq / f'{s}.png')
        Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(hq / f'{s}.png')
    for mod in (D, E):
        monkeypatch.setitem(mod.DATASETS, 'toy', (str(lq), str(hq), 4, 3))
    ann = {s: {'blur_category': 'x', '0': {'text_instances': [
        {'bbox': [0, 0, 16, 8], 'text': 'AB', 'polygon': [[0, 0], [15.5, 0], [15.5, 7.5], [0, 7.5]]}]}}
        for s in ('sa_1_crop_0', 'sa_1_crop_1', 'sa_2_crop_0')}
    (tmp_path / 'ann.json').write_text(json.dumps(ann))
    monkeypatch.setitem(T.ANNOTATIONS, 'toy', str(tmp_path / 'ann.json'))
    ck = tmp_path / 'ck'
    (ck / 'checkpoints').mkdir(parents=True)
    (ck / 'args.json').write_text('{}')
    (ck / 'checkpoints' / 'ema_model.safetensors').write_bytes(b'')

    class FakeMetrics:
        def __call__(self, sr, hq, names):
            return {n: [float(np.mean(s)) / 255 for s in sr] for n in names}
    monkeypatch.setattr(E, 'Metrics', lambda *x, **k: FakeMetrics())
    argv = ['eval_looped.py', '--ckpt', str(ck), '--datasets', 'toy', '--seeds', '0', '--color_fix', 'nofix',
            '--out_dir', str(tmp_path / 'out'), '--batch_size', '2', '--save_images', '0', '--device', 'cpu']
    return E, argv, tmp_path / 'out' / 'ck_ema' / 'toy'


@pytest.mark.parametrize('mode', ['hidden', 'hq', 'both'])
def test_eval_diagnostics_end_to_end_to_16_passes(toy, monkeypatch, mode):
    E, argv, out = toy
    monkeypatch.setattr(E, 'Pipeline', lambda *x, **k: _tiny_pipeline(mode))
    loops = ['1', '8', '16'] if mode == 'hq' else ['1', '16']
    monkeypatch.setattr(sys, 'argv', argv + ['--n_loops', *loops, '--diagnostics', '--pixel_diagnostics', '2'])
    with torch._dynamo.config.patch(disable=True):
        E.main()
    s1 = json.loads((out / 'seed0_steps1_loops1_nofix.summary.json').read_text())
    assert 'diagnostics' not in s1 and s1['transformer_passes_per_image'] == 1
    s = json.loads((out / 'seed0_steps1_loops16_nofix.summary.json').read_text())
    assert s['transformer_passes_per_image'] == 16 and s['timing_includes_diagnostics'] is True
    assert s['sec_per_image'] > 0 and 'peak_gpu_mem_gb' in s
    assert s['manifest']['diagnostics'] == 2 and s['manifest']['pixel_diagnostics'] == 2
    rows = [json.loads(x) for x in (out / 'seed0_steps1_loops16_nofix.jsonl').read_text().splitlines()]
    for i, r in enumerate(rows):
        lat = r['latent']
        assert len(lat['G']) == 1 and len(lat['G'][0]) == 15  # one step, 15 transitions
        assert set(r['rho']) == {'mean', 'p95', 'text', 'nontext'} and len(r['rho']['mean'][0]) == 15
        assert ('pixel' in r) == (i < 2)
        if 'pixel' in r:
            assert set(r['pixel'][0]) == {'all', 'text', 'nontext'} and len(r['pixel'][0]['all']['G']) == 15
    d = s['diagnostics']
    assert len(d['latent']['r'][0]) == 15 and d['pixel'][0]['all']['G'][0]['n'] == 2  # [step][region][k]


def test_backbone_check(tmp_path, toy, monkeypatch):
    base = {'a.weight': torch.randn(3, 3), 'b.bias': torch.randn(3).to(torch.bfloat16)}
    run = dict(base, **{'loop_fuse.weight': torch.randn(3, 3), 'loop_embed.proj.bias': torch.randn(3)})
    save_file(base, str(tmp_path / 'ctl.safetensors'))
    save_file(run, str(tmp_path / 'run.safetensors'))
    rec = P.backbone_check(str(tmp_path / 'run.safetensors'), str(tmp_path / 'ctl.safetensors'))
    assert rec['identical'] and rec['n_tensors'] == 2
    bad = dict(run, **{'a.weight': base['a.weight'].clone()})
    bad['a.weight'][0, 0] += 1e-6
    save_file(bad, str(tmp_path / 'bad.safetensors'))
    with pytest.raises(SystemExit, match='1 tensors differ'):
        P.backbone_check(str(tmp_path / 'bad.safetensors'), str(tmp_path / 'ctl.safetensors'))
    save_file(dict(run, extra=torch.zeros(1)), str(tmp_path / 'extra.safetensors'))
    with pytest.raises(SystemExit, match='only in run'):
        P.backbone_check(str(tmp_path / 'extra.safetensors'), str(tmp_path / 'ctl.safetensors'))
    # recorded in the unit manifest through eval_looped
    E, argv, out = toy
    ck = tmp_path / 'ck'
    os.replace(tmp_path / 'run.safetensors', ck / 'checkpoints' / 'ema_model.safetensors')
    cdir = tmp_path / 'ctl_dir'
    (cdir / 'checkpoints').mkdir(parents=True)
    (cdir / 'args.json').write_text('{}')
    os.replace(tmp_path / 'ctl.safetensors', cdir / 'checkpoints' / 'ema_model.safetensors')
    monkeypatch.setattr(E, 'Pipeline', lambda *x, **k: _tiny_pipeline('hq'))
    monkeypatch.setattr(sys, 'argv', argv + ['--assert_same_backbone', str(cdir)])
    with torch._dynamo.config.patch(disable=True):
        E.main()
    m = json.loads((out / 'seed0_steps1_loops1_nofix.summary.json').read_text())['manifest']
    assert m['backbone_check']['identical'] and m['backbone_check']['n_tensors'] == 2


def test_pixel_diagnostics_requires_diagnostics(monkeypatch):
    import eval_looped as E
    monkeypatch.setattr(sys, 'argv', ['eval_looped.py', '--ckpt', 'x', '--pixel_diagnostics', '2'])
    with pytest.raises(SystemExit):
        E.parse()


def test_old_diagnostics_unit_fails_loudly(toy, monkeypatch):
    E, argv, out = toy
    monkeypatch.setattr(E, 'Pipeline', lambda *x, **k: _tiny_pipeline('hq'))
    monkeypatch.setattr(sys, 'argv', argv + ['--n_loops', '2', '--diagnostics'])
    with torch._dynamo.config.patch(disable=True):
        E.main()
    f = out / 'seed0_steps1_loops2_nofix.summary.json'
    d = json.loads(f.read_text())
    d['manifest']['diagnostics'] = True  # as written by the round-4 code (rel_dh/rel_du only)
    d['manifest'].pop('pixel_diagnostics')
    f.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="'diagnostics'"):
        E.main()


# --------------------------------------------------------------------------- analyze

def test_cluster_bootstrap_known_answers():
    # two equal-size clusters with constant values 0 and 1: replicates are 0, 0.5 or 1
    r = A.cluster_bootstrap([0, 0, 1, 1], ['a', 'a', 'b', 'b'], n_boot=4000)
    assert r['mean'] == 0.5 and r['lo'] == 0.0 and r['hi'] == 1.0 and r['n_clusters'] == 2
    # constant data: degenerate interval
    r = A.cluster_bootstrap([0.3] * 10, list('aabbccddee'), n_boot=500)
    assert r['lo'] == pytest.approx(0.3) and r['hi'] == pytest.approx(0.3)
    # K equal-size clusters constant within: bootstrap SD of the mean = pop. SD of cluster values / sqrt(K)
    rng = np.random.default_rng(0)
    c = rng.normal(size=200)
    vals = np.repeat(c, 5)
    labels = np.repeat(np.arange(200), 5)
    r = A.cluster_bootstrap(vals, labels, n_boot=20000, seed=1)
    half = (r['hi'] - r['lo']) / 2
    assert half == pytest.approx(1.96 * c.std() / np.sqrt(200), rel=0.06)
    # ignoring the clusters (each crop its own cluster) would understate the interval by about sqrt(5)
    r_iid = A.cluster_bootstrap(vals, np.arange(1000), n_boot=20000, seed=1)
    assert (r_iid['hi'] - r_iid['lo']) < 0.6 * (r['hi'] - r['lo'])


def test_source_clusters():
    assert A.source_of('sa_827563_crop_2') == 'sa_827563'
    assert A.source_of('Canon_001_HR_crop_1') == 'Canon_001_HR'
    assert A.source_of('Canon_001_LR4') == 'Canon_001_LR4'


def _write_unit(root, tag, ds, seed, loops, rows, cf='adain', limit=None, steps=1, pairs_sha='p'):
    d = root / tag / ds
    d.mkdir(parents=True, exist_ok=True)
    name = A.unit_name(seed, steps, loops, cf, limit)
    (d / f'{name}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (d / f'{name}.summary.json').write_text(json.dumps({
        'dataset': ds, 'seed': seed, 'n_steps': steps, 'color_fix': cf, 'limit': limit, 'n_images': len(rows),
        'manifest': {'pairs_sha256': pairs_sha}}))


def _rows(stems, psnr, lpips):
    return [{'index': i, 'stem': s, 'psnr_y': p, 'lpips': l} for i, (s, p, l) in enumerate(zip(stems, psnr, lpips))]


def test_analyze_paired_gains(tmp_path):
    stems = ['sa_1_crop_0', 'sa_1_crop_1', 'sa_2_crop_0']
    for ds in ('satext_lv1', 'satext_lv2'):
        for seed in (0, 1):
            _write_unit(tmp_path, 'L', ds, seed, 1, _rows(stems, [20, 20, 20], [0.3, 0.3, 0.3]))
            # 2 passes: +1 dB on seed 0, +3 dB on seed 1 (mean +2); LPIPS lower by 0.1 (better)
            _write_unit(tmp_path, 'L', ds, seed, 2, _rows(stems, [21 + 2 * seed] * 3, [0.2] * 3))
            _write_unit(tmp_path, 'C', ds, seed, 1, _rows(stems, [19, 19, 19], [0.3, 0.3, 0.3]))
    res = A.main(['--root', str(tmp_path), '--tag', 'L', '--control', 'C', '--control_loops', '2',
                  '--datasets', 'satext_lv1', 'satext_lv2', '--seeds', '0', '1', '--transitions', '1-2', '1-4',
                  '--metrics', 'psnr_y', 'lpips', '--n_boot', '200', '--out', str(tmp_path / 'g.json')])
    get = {(r['comparison'], r['dataset'], r['metric']): r for r in res}
    r = get[('L: 1->2 passes', 'satext_lv1', 'psnr_y')]
    assert r['mean'] == pytest.approx(2.0) and r['n_units'] == 3 and r['n_clusters'] == 2 and r['n_seeds'] == 2
    assert get[('L: 1->2 passes', 'satext_lv1', 'lpips')]['mean'] == pytest.approx(0.1)  # oriented
    pooled = get[('L: 1->2 passes', 'satext_all', 'psnr_y')]
    assert pooled['n_units'] == 6 and pooled['n_clusters'] == 2  # levels share source images
    assert get[('L@2 vs C@1', 'satext_lv2', 'psnr_y')]['mean'] == pytest.approx(3.0)
    assert not any(k[0] == 'L: 1->4 passes' for k in get)  # no 4-pass units: skipped
    assert json.loads((tmp_path / 'g.json').read_text())['results']


@pytest.mark.parametrize('break_how', ['color_fix', 'rows', 'pairs', 'seed'])
def test_analyze_refuses_mismatched_units(tmp_path, break_how):
    stems = ['a_crop_0', 'b_crop_0']
    _write_unit(tmp_path, 'L', 'realtext', 0, 1, _rows(stems, [1, 1], [0, 0]))
    _write_unit(tmp_path, 'L', 'realtext', 1, 1, _rows(stems, [1, 1], [0, 0]))
    _write_unit(tmp_path, 'L', 'realtext', 0, 2, _rows(stems, [2, 2], [0, 0]))
    if break_how != 'seed':
        _write_unit(tmp_path, 'L', 'realtext', 1, 2, _rows(stems, [2, 2], [0, 0]))
    s = json.loads((tmp_path / 'L' / 'realtext' / 'seed0_steps1_loops2_adain.summary.json').read_text())
    if break_how == 'color_fix':
        s['color_fix'] = 'wavelet'
    elif break_how == 'pairs':
        s['manifest']['pairs_sha256'] = 'other'
    (tmp_path / 'L' / 'realtext' / 'seed0_steps1_loops2_adain.summary.json').write_text(json.dumps(s))
    if break_how == 'rows':
        (tmp_path / 'L' / 'realtext' / 'seed0_steps1_loops2_adain.jsonl').write_text(
            ''.join(json.dumps(r) + '\n' for r in _rows(['b_crop_0', 'a_crop_0'], [2, 2], [0, 0])))
    with pytest.raises(A.PairingError):
        A.main(['--root', str(tmp_path), '--tag', 'L', '--datasets', 'realtext', '--seeds', '0', '1',
                '--transitions', '1-2', '--metrics', 'psnr_y', '--n_boot', '50'])


def test_unit_name_matches_eval_looped():
    import eval_looped as E
    assert A.unit_name(1, 2, 4, 'adain', 50) == E.unit_name(1, 2, 4, 'adain', 50)
    assert A.unit_name(0, 1, 1, 'adain') == E.unit_name(0, 1, 1, 'adain')


def test_training_only_loop_keys_accepted():
    a = _args(loop=True, loop_feedback='hq', loop_min_depth=2, loop_max_depth=4, train_feedback_only=True)
    m = P.build_model(a, _model('hq').state_dict())
    assert m.loop_kwargs == {'loop_fuse': True, 'loop_feedback': 'hq'}
