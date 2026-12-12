"""CPU unit tests for looped_eval (noise, pairing, resume, metrics, strict loading).

Run: CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_eval_core.py
"""
import argparse
import inspect
import json
import os
import sys

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from looped_eval import noise as N  # noqa: E402
from looped_eval import data as D  # noqa: E402
from looped_eval import pipeline as P  # noqa: E402


# --------------------------------------------------------------------------- noise

def test_noise_independent_of_batch_and_order():
    shape = (4, 8, 8)
    full = N.batch_noise(0, list(range(10)), shape)
    for bs in (1, 3, 7):
        parts = torch.cat([N.batch_noise(0, list(range(i, min(i + bs, 10))), shape)
                           for i in range(0, 10, bs)])
        assert torch.equal(parts, full)
    rev = N.batch_noise(0, list(range(9, -1, -1)), shape)
    assert torch.equal(rev.flip(0), full)
    # global RNG state must not matter
    torch.manual_seed(123)
    assert torch.equal(N.image_noise(0, 4, shape), full[4])


def test_noise_differs_across_seeds_and_indices():
    shape = (4, 8, 8)
    a = N.image_noise(0, 0, shape)
    assert not torch.equal(a, N.image_noise(0, 1, shape))
    assert not torch.equal(a, N.image_noise(1, 0, shape))
    assert not torch.equal(N.image_noise(1, 0, shape), N.image_noise(0, N.SEED_STRIDE - 1, shape))


# --------------------------------------------------------------------------- pairing

def _img(path, size=8):
    Image.fromarray(np.zeros((size, size, 3), np.uint8)).save(path)


def test_pairing_ok_and_sorted(tmp_path):
    lq, hq = tmp_path / 'lq', tmp_path / 'hq'
    lq.mkdir(), hq.mkdir()
    for s in ('b', 'a', 'c'):
        _img(lq / f'{s}.png')
        _img(hq / f'{s}.jpg')
    pairs = D.list_pairs(str(lq), str(hq), expected=3)
    assert [p[0] for p in pairs] == ['a', 'b', 'c']


def test_pairing_asserts_fire(tmp_path):
    lq, hq = tmp_path / 'lq', tmp_path / 'hq'
    lq.mkdir(), hq.mkdir()
    for s in ('a', 'b'):
        _img(lq / f'{s}.png')
    _img(hq / 'a.png')
    _img(hq / 'z.png')
    with pytest.raises(AssertionError, match='unpaired'):
        D.list_pairs(str(lq), str(hq))
    os.remove(hq / 'z.png')
    _img(hq / 'b.png')
    with pytest.raises(AssertionError, match='expected 5'):
        D.list_pairs(str(lq), str(hq), expected=5)


# --------------------------------------------------------------------------- metrics

def test_psnr_matches_hand_computation():
    from looped_eval.metrics import Metrics
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
    b = np.clip(a.astype(int) + rng.integers(-20, 21, a.shape), 0, 255).astype(np.uint8)
    m = Metrics(['psnr_rgb', 'psnr_y'], 'cpu')
    s = m([a], [b])
    af, bf = a / 255.0, b / 255.0
    rgb = 10 * np.log10(1.0 / np.mean((af - bf) ** 2))
    w = np.array([65.481, 128.553, 24.966]) / 255.0  # BT.601 Y, [0,1] scale (+16/255 cancels)
    y = 10 * np.log10(1.0 / np.mean(((af - bf) @ w) ** 2))
    assert s['psnr_rgb'][0] == pytest.approx(rgb, abs=1e-3)
    assert s['psnr_y'][0] == pytest.approx(y, abs=1e-3)


# --------------------------------------------------------------------------- strict loading

def _tiny_args():
    return argparse.Namespace(
        resolution=32, patch_size=2, dim=64, depth=2, num_heads=4, mlp_ratio=4, enc_dim=16,
        encdim_ratio=3, auxiliary_time_cond=True, use_qknorm=True, use_swiglu=True, use_rope=True,
        use_rmsnorm=True, wo_shift=False, layer_dinov2b_list=[0], ae_type='sd2')


def test_strict_loading_rejects_unexpected_and_missing():
    sd = P.LightningDiT(**_tiny_kwargs()).state_dict()
    P.build_model(_tiny_args(), sd)  # exact key set loads
    bad = dict(sd, extra_key=torch.zeros(1))
    with pytest.raises(RuntimeError, match='Unexpected'):
        P.build_model(_tiny_args(), bad)
    missing = dict(sd)
    missing.pop(next(iter(missing)))
    with pytest.raises(RuntimeError, match='Missing'):
        P.build_model(_tiny_args(), missing)


def _tiny_kwargs(**extra):
    return P.model_kwargs(_tiny_args(), **extra)


def test_loop_fuse_built_only_when_present():
    LightningDiT = P.LightningDiT
    plain = LightningDiT(**_tiny_kwargs()).state_dict()
    m = P.build_model(_tiny_args(), plain)
    assert not m.is_looped and not any(k.startswith('loop_') for k in m.state_dict())
    if 'loop_fuse' not in inspect.signature(LightningDiT.__init__).parameters:
        sd = dict(plain, **{'loop_fuse.weight': torch.zeros(64, 64), 'loop_fuse.bias': torch.zeros(64)})
        with pytest.raises(AssertionError, match='no loop_fuse argument'):
            P.build_model(_tiny_args(), sd)
        pytest.skip('LightningDiT has no loop_fuse yet; only the refusal path is tested')
    looped = LightningDiT(**_tiny_kwargs(loop_fuse=True)).state_dict()
    m = P.build_model(_tiny_args(), looped)
    assert m.is_looped and 'loop_fuse.weight' in m.state_dict()


def test_loop_args_from_args_json():
    plain = P.LightningDiT(**_tiny_kwargs()).state_dict()
    looped = P.LightningDiT(**_tiny_kwargs(loop_fuse=True)).state_dict()
    # loop_state_norm recorded in args.json reaches the model
    a = _tiny_args()
    a.loop, a.loop_state_norm, a.loop_max_depth, a.loop_fuse_lr_mult = True, 'rms', 4, 1.0
    m = P.build_model(a, looped)
    assert m.loop_state_norm == 'rms'
    assert m.loop_kwargs == {'loop_fuse': True, 'loop_feedback': 'hidden', 'loop_state_norm': 'rms'}
    # absent -> ctor default
    assert P.build_model(_tiny_args(), looped).loop_state_norm == 'none'
    # unknown loop-related key -> loud failure
    b = _tiny_args()
    b.loop_gate = 'sigmoid'  # a loop key this loader does not know
    with pytest.raises(ValueError, match='unrecognised loop-related'):
        P.build_model(b, plain)
    # args.json loop flag disagreeing with the weights -> failure
    c = _tiny_args()
    c.loop = True
    with pytest.raises(ValueError, match='lack a loop feedback module'):
        P.build_model(c, plain)
    c.loop = False
    with pytest.raises(ValueError, match='contain a loop feedback module'):
        P.build_model(c, looped)


def test_resolve_checkpoint_run_layout(tmp_path):
    run = tmp_path / 'A_loop_rms' / 'ldit_distill_bs032_x'
    w = run / 'checkpoints' / 'checkpoint-00000500' / 'clean_weights'
    w.mkdir(parents=True)
    (run / 'args.json').write_text('{}')
    for f in ('ema_model.safetensors', 'model.safetensors'):
        (w / f).write_bytes(b'')
    path, args_json, tag = P.resolve_checkpoint(str(run), 500, 'raw')
    assert path == str(w / 'model.safetensors')
    assert tag == 'A_loop_rms_step500_raw'  # run name, not the shared ldit_distill_... dir name
    assert P.resolve_checkpoint(str(run), 500, 'ema')[0] == str(w / 'ema_model.safetensors')
    with pytest.raises(AssertionError):
        P.resolve_checkpoint(str(run), 1000)


# --------------------------------------------------------------------------- resume

class _FakePipe:
    shared_sampler = False

    def __init__(self):
        self.calls = 0
        self.model = argparse.Namespace(is_looped=False, loop_kwargs={})

    load_inputs = staticmethod(P.Pipeline.load_inputs)

    def encode(self, imgs):
        return torch.zeros(len(imgs), 4, 4, 4), None

    def sample(self, lq_latent, z_fea, noise, n_steps, n_loops, diagnostics):
        self.calls += 1
        return noise, None

    def decode(self, z):
        return torch.zeros(z.shape[0], 3, 32, 32)


class _FakeMetrics:
    value = 1.0

    def __call__(self, sr, hq, names):
        return {n: [self.value] * len(sr) for n in names}


def _fake_setup(tmp_path, monkeypatch):
    import eval_looped as E
    lq, hq = tmp_path / 'lq', tmp_path / 'hq'
    lq.mkdir(), hq.mkdir()
    for s in ('a', 'b', 'c'):
        _img(lq / f'{s}.png', 8)
        _img(hq / f'{s}.png', 32)
    monkeypatch.setitem(D.DATASETS, 'toy', (str(lq), str(hq), 4, 3))
    monkeypatch.setitem(E.DATASETS, 'toy', (str(lq), str(hq), 4, 3))
    ck = tmp_path / 'ck'
    (ck / 'checkpoints').mkdir(parents=True)
    (ck / 'args.json').write_text(json.dumps({}))
    (ck / 'checkpoints' / 'ema_model.safetensors').write_bytes(b'')
    fake = _FakePipe()
    fake.metrics = _FakeMetrics()
    monkeypatch.setattr(E, 'Pipeline', lambda *a, **k: fake)
    monkeypatch.setattr(E, 'Metrics', lambda *a, **k: fake.metrics)
    argv = ['eval_looped.py', '--ckpt', str(ck), '--datasets', 'toy', '--seeds', '0', '1',
            '--color_fix', 'nofix', '--out_dir', str(tmp_path / 'out'), '--batch_size', '2',
            '--save_images', '0', '--device', 'cpu']
    return E, fake, argv


def test_resume_skips_finished_units(tmp_path, monkeypatch):
    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, 'argv', argv)
    E.main()
    assert fake.calls == 4  # 2 seeds x 2 batches
    out = tmp_path / 'out' / 'ck_ema' / 'toy'
    assert (out / 'seed0_steps1_loops1_nofix.summary.json').exists()
    assert len((out / 'seed1_steps1_loops1_nofix.jsonl').read_text().splitlines()) == 3
    E.main()
    assert fake.calls == 4  # everything done: no new sampling
    os.remove(out / 'seed1_steps1_loops1_nofix.summary.json')
    E.main()
    assert fake.calls == 6  # only seed 1 rerun


def test_refuses_loops_without_loop_fuse(tmp_path, monkeypatch):
    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, 'argv', argv + ['--n_loops', '1', '2'])
    with pytest.raises(SystemExit):
        E.main()


def _run(E, monkeypatch, argv):
    monkeypatch.setattr(sys, 'argv', argv)
    E.main()


def test_manifest_mismatch_fails_loudly(tmp_path, monkeypatch):
    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
    _run(E, monkeypatch, argv)
    out = tmp_path / 'out' / 'ck_ema' / 'toy'
    assert json.loads((out / 'seed0_steps1_loops1_nofix.summary.json').read_text())['manifest']['seed'] == 0
    # different weights / config under the same tag: must not be skipped silently
    (tmp_path / 'ck' / 'args.json').write_text(json.dumps({'loop': False}))
    with pytest.raises(SystemExit, match='different manifest.*args_json_sha256'):
        _run(E, monkeypatch, argv)
    (tmp_path / 'ck' / 'args.json').write_text(json.dumps({}))
    # different metric set (NIQE/MANIQA off) for an existing unit: also a mismatch
    with pytest.raises(SystemExit, match='different manifest.*metrics'):
        _run(E, monkeypatch, argv + ['--nr_extra_seed', '-1'])
    assert fake.calls == 4


def test_legacy_units_need_flag(tmp_path, monkeypatch):
    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
    out = tmp_path / 'out' / 'ck_ema' / 'toy'
    out.mkdir(parents=True)
    for s in (0, 1):
        (out / f'seed{s}_steps1_loops1_nofix.summary.json').write_text(json.dumps({'metrics': {}}))
    with pytest.raises(SystemExit, match='legacy'):
        _run(E, monkeypatch, argv)
    _run(E, monkeypatch, argv + ['--accept_legacy'])
    assert fake.calls == 0


def test_nonfinite_metric_rejected(tmp_path, monkeypatch):
    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
    fake.metrics.value = float('nan')
    with pytest.raises(ValueError, match='non-finite'):
        _run(E, monkeypatch, argv)
    assert not list((tmp_path / 'out').rglob('*.summary.json'))
    assert not list((tmp_path / 'out').rglob('*.jsonl'))


def test_nr_metric_seed_selection(tmp_path, monkeypatch):
    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
    base = [x for x in argv]
    i = base.index('--seeds')
    base[i + 1:i + 3] = ['1', '2']  # seeds 1 2
    with pytest.raises(SystemExit):  # explicit NR seed not among --seeds
        _run(E, monkeypatch, base + ['--nr_extra_seed', '0'])
    _run(E, monkeypatch, base)  # default: first requested seed
    out = tmp_path / 'out' / 'ck_ema' / 'toy'
    m1 = json.loads((out / 'seed1_steps1_loops1_nofix.summary.json').read_text())['metrics']
    m2 = json.loads((out / 'seed2_steps1_loops1_nofix.summary.json').read_text())['metrics']
    assert 'niqe' in m1 and 'maniqa' in m1 and 'niqe' not in m2 and 'maniqa' not in m2


def test_default_protocol(monkeypatch):
    import eval_looped as E
    monkeypatch.setattr(sys, 'argv', ['eval_looped.py', '--ckpt', 'x'])
    a = E.parse()
    assert a.color_fix == ['adain'] and a.seeds == [0, 1, 2] and a.nr_extra_seed == 0


def test_crosscheck_verdict():
    sys.path.insert(0, os.path.join(ROOT, 'stage0'))
    import crosscheck_upstream as X
    a = np.zeros((4, 4, 3), np.uint8)
    b = a.copy()
    b[0, 0, 0] = 1
    assert X.image_diff(a, a)[0] == 0 and X.image_diff(a, b)[0] == 1
    assert X.verdict([0, 0]) and not X.verdict([0, 1]) and not X.verdict([])


def test_equivalence_diff_rejects_nan():
    sys.path.insert(0, os.path.join(ROOT, 'stage0'))
    import assert_equivalence as AE
    x = torch.zeros(3)
    assert AE.max_abs_diff(x, x) == 0.0
    assert AE.max_abs_diff(torch.tensor([0., float('nan'), 0.]), x) == float('inf')
    assert max(0.0, AE.max_abs_diff(x, torch.tensor([float('inf'), 0., 0.]))) > 0


def test_manifest_content_not_path_and_cost_options(tmp_path, monkeypatch):
    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
    _run(E, monkeypatch, argv)
    # same content through a symlinked checkpoint dir: accepted (skipped)
    os.symlink(tmp_path / 'ck', tmp_path / 'ck_link')
    i = argv.index('--ckpt')
    linked = argv[:i + 1] + [str(tmp_path / 'ck_link')] + argv[i + 2:] + ['--tag', 'ck_ema']
    _run(E, monkeypatch, linked)
    assert fake.calls == 4
    with pytest.raises(SystemExit, match='batch_size'):
        _run(E, monkeypatch, argv + ['--batch_size', '3'])
    with pytest.raises(SystemExit, match='save_images'):  # seed-0 unit
        _run(E, monkeypatch, argv + ['--save_images', '2'])
    assert fake.calls == 4


def test_version1_manifest_needs_accept_legacy(tmp_path, monkeypatch):
    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
    _run(E, monkeypatch, argv)
    out = tmp_path / 'out' / 'ck_ema' / 'toy'
    for f in out.glob('*.summary.json'):  # rewrite as a round-1 (version 1) manifest
        d = json.loads(f.read_text())
        for k in ('manifest_version', 'batch_size', 'save_images'):
            d['manifest'].pop(k)
        f.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match='version-1'):  # never skipped without the flag
        _run(E, monkeypatch, argv)
    _run(E, monkeypatch, argv + ['--accept_legacy'])
    assert fake.calls == 4
    with pytest.raises(SystemExit, match='batch_size'):  # still compared, from the summary
        _run(E, monkeypatch, argv + ['--accept_legacy', '--batch_size', '3'])


def test_negative_seed_rejected(monkeypatch):
    import eval_looped as E
    monkeypatch.setattr(sys, 'argv', ['eval_looped.py', '--ckpt', 'x', '--seeds', '-1', '0',
                                      '--nr_extra_seed', '-1'])
    with pytest.raises(SystemExit):
        E.parse()


def test_equivalence_tolerance_rules(monkeypatch):
    sys.path.insert(0, os.path.join(ROOT, 'stage0'))
    import assert_equivalence as AE
    for tol in ('inf', 'nan', '-1'):
        monkeypatch.setattr(sys, 'argv', ['assert_equivalence.py', '--tol', tol])
        with pytest.raises(SystemExit):
            AE.main()  # rejected at parse time, before any model is loaded
    assert AE.passes([0.0, 0.0], 0.0) and not AE.passes([0.0, 1e-6], 0.0)
    assert not AE.passes([float('inf')], 1e30) and not AE.passes([float('nan')], 1e30)


# --------------------------------------------------------------------------- script mains

def _equivalence_setup(monkeypatch, tmp_path, perturb, mode='hidden'):
    """Drive stage0/assert_equivalence.main on a tiny CPU model (pipeline loading mocked)."""
    sys.path.insert(0, os.path.join(ROOT, 'stage0'))
    import assert_equivalence as AE
    a = _tiny_args()
    a.resolution, a.enc_dim = 64, 16  # 8x8 latent
    torch.manual_seed(0)
    plain = P.LightningDiT(**P.model_kwargs(a))
    for prm in plain.final_layer.parameters():  # zero-init head would make every output 0
        torch.nn.init.normal_(prm, std=0.1)
    plain.eval()
    plain.forward = plain.forward_flexible
    plain.is_looped = False
    sd = {k: v.clone() for k, v in plain.state_dict().items()}
    if perturb:
        k = sorted(k for k in sd if k.startswith('blocks.1.') and k.endswith('weight'))[0]
        sd[k] += 0.05  # the 'released' weights differ from the reference model
    g = torch.Generator().manual_seed(1)
    lq, noise = torch.randn(2, 4, 8, 8, generator=g), torch.randn(2, 4, 8, 8, generator=g)
    z = [torch.randn(2, 16, 16, generator=g)]
    monkeypatch.setattr(AE, 'resolve_checkpoint', lambda ck: ('w', 'j', 'tiny'))
    monkeypatch.setattr(AE, 'Pipeline', lambda *x, **k: argparse.Namespace(model=plain, args=a))
    monkeypatch.setattr(AE, 'load_file', lambda w: sd)
    monkeypatch.setattr(AE, 'iter_data', lambda specs, bs: iter([('toy', [0, 1], [None, None], 1)]))
    monkeypatch.setattr(AE, 'onestep_inputs', lambda *x: (None, lq, z, noise))
    out = tmp_path / 'eq.json'
    monkeypatch.setattr(sys, 'argv', ['assert_equivalence.py', '--device', 'cpu', '--loops', '1', '2', '4',
                                      '--out', str(out), '--loop_feedback', mode])
    return AE, out


def test_assert_equivalence_main_pass(monkeypatch, tmp_path):
    AE, out = _equivalence_setup(monkeypatch, tmp_path, perturb=False)
    with torch._dynamo.config.patch(disable=True), pytest.raises(SystemExit) as e:  # no compile on CPU
        AE.main()
    assert e.value.code == 0
    r = json.loads(out.read_text())
    assert r['pass'] is True and r['n_images'] == 2
    assert all(v == 0.0 for v in r['max_abs_out_diff'].values())


def test_assert_equivalence_main_fail(monkeypatch, tmp_path):
    AE, out = _equivalence_setup(monkeypatch, tmp_path, perturb=True)
    with torch._dynamo.config.patch(disable=True), pytest.raises(SystemExit) as e:
        AE.main()
    assert e.value.code == 1
    r = json.loads(out.read_text())
    assert r['pass'] is False and all(v > 0 for v in r['max_abs_out_diff'].values())


@pytest.mark.parametrize('script', ['eval_looped.py', 'stage0/assert_equivalence.py', 'stage0/block_probe.py',
                                    'stage0/repeat_skip.py', 'stage0/teacher_gap.py',
                                    'stage0/crosscheck_upstream.py', 'stage0/repro_variants.py'])
def test_script_help_runs(script):
    import subprocess
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', TORCHDYNAMO_DISABLE='1')
    r = subprocess.run([sys.executable, script, '--help'], cwd=ROOT, env=env, capture_output=True,
                       text=True, timeout=300)
    assert r.returncode == 0 and 'usage' in r.stdout, r.stderr[-2000:]


# --------------------------------------------------------------------------- loop_feedback modes

def _mode_args(**rec):
    a = _tiny_args()
    a.resolution, a.enc_dim = 64, 16
    for k, v in rec.items():
        setattr(a, k, v)
    return a


def _mode_sd(mode):
    a = _mode_args()
    if mode is None:
        return P.LightningDiT(**P.model_kwargs(a)).state_dict()
    return P.LightningDiT(**P.model_kwargs(a, loop_fuse=True, loop_feedback=mode)).state_dict()


@pytest.mark.parametrize('mode', ['hidden', 'hq', 'both'])
def test_each_feedback_mode_builds_and_loads_strictly(mode):
    sd = _mode_sd(mode)
    m = P.build_model(_mode_args(loop=True, loop_feedback=mode), sd)
    assert m.is_looped and m.loop_feedback == mode
    assert (m.loop_fuse is not None) == (mode in ('hidden', 'both'))
    assert (m.loop_embed is not None) == (mode in ('hq', 'both'))
    assert set(m.state_dict()) == set(sd)  # strict: same key set as the file
    assert m.loop_kwargs == {'loop_fuse': True, 'loop_feedback': mode}
    assert P.feedback_mode_from_keys(sd) == mode


def test_hidden_mode_without_record_is_accepted():
    m = P.build_model(_mode_args(loop=True), _mode_sd('hidden'))  # runs from before loop_feedback
    assert m.loop_feedback == 'hidden' and m.loop_fuse is not None and m.loop_embed is None


@pytest.mark.parametrize('mode', ['hq', 'both'])
def test_feedback_record_missing_or_wrong_fails(mode):
    sd = _mode_sd(mode)
    with pytest.raises(ValueError, match='records no loop_feedback'):
        P.build_model(_mode_args(loop=True), sd)
    for wrong in {'hidden', 'hq', 'both'} - {mode}:
        with pytest.raises(ValueError, match='weights imply'):
            P.build_model(_mode_args(loop=True, loop_feedback=wrong), sd)
    with pytest.raises(ValueError, match='lack|contain'):
        P.build_model(_mode_args(loop=False, loop_feedback=mode), sd)
    with pytest.raises(ValueError, match='no feedback module'):  # plain weights, args say hq/both
        P.build_model(_mode_args(loop_feedback=mode), _mode_sd(None))


def _bare_pipeline(model):
    pipe = object.__new__(P.Pipeline)  # no VAE/DINOv2: only sample() is used
    pipe.model, pipe.shared_sampler = model, False
    return pipe


def test_n_loops_allowed_for_hq_refused_for_plain():
    g = torch.Generator().manual_seed(0)
    lq, noise = torch.randn(2, 4, 8, 8, generator=g), torch.randn(2, 4, 8, 8, generator=g)
    z = [torch.randn(2, 16, 16, generator=g)]
    hq_model = P.build_model(_mode_args(loop=True, loop_feedback='hq'), _mode_sd('hq')).eval()
    hq_model.forward = hq_model.forward_flexible
    with torch._dynamo.config.patch(disable=True):
        out, diag = _bare_pipeline(hq_model).sample(lq, z, noise, 1, 3, diagnostics=True)
        assert out.shape == lq.shape and len(diag['rel_dh'][0][0]) == 2
        plain = P.build_model(_mode_args(), _mode_sd(None)).eval()
        plain.forward = plain.forward_flexible
        with pytest.raises(AssertionError, match='looped checkpoint'):
            _bare_pipeline(plain).sample(lq, z, noise, 1, 2)


def test_eval_main_allows_loops_for_looped_model(tmp_path, monkeypatch):
    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
    fake.model.is_looped = True
    _run(E, monkeypatch, argv + ['--n_loops', '1', '2'])
    assert fake.calls == 8  # 2 seeds x 2 loop counts x 2 batches


@pytest.mark.parametrize('mode', ['hq', 'both'])
def test_assert_equivalence_main_feedback_modes(monkeypatch, tmp_path, mode):
    AE, out = _equivalence_setup(monkeypatch, tmp_path, perturb=False, mode=mode)
    with torch._dynamo.config.patch(disable=True), pytest.raises(SystemExit) as e:
        AE.main()
    assert e.value.code == 0
    r = json.loads(out.read_text())
    assert r['pass'] is True and r['loop_feedback'] == mode
