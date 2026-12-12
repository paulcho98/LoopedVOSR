"""CPU unit tests for the looped LightningDiT, the loop-aware losses and the loop-count sampler.
Run from the VOSR dir:
  CUDA_VISIBLE_DEVICES="" TORCHDYNAMO_DISABLE=1 PYTHONPATH=. python -m pytest -q tests/test_looped.py
"""
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from models.lightningdit import LightningDiT
from models.light_decoder import LightDecoder
from vosr import VOSR, sample_n_loops

KW = dict(input_size=8, patch_size=2, in_channels=8, out_channels=4, hidden_size=64, depth=2, num_heads=4,
          z_dims=32, encdim_ratio=1, auxiliary_time_cond=True, use_qknorm=True, use_swiglu=True,
          use_rope=True, use_rmsnorm=True)


def grad_ok(g):
    """A gradient is present: not None, every value finite, and not all zero (NaN/inf fail)."""
    return g is not None and bool(torch.isfinite(g).all()) and bool(g.abs().sum() > 0)


@pytest.fixture(autouse=True)
def _no_cuda_rng(monkeypatch):
    # the RCGM loss saves/restores the CUDA RNG state; make that a no-op on CPU
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda *a, **k: None)


def _models(seed=0):
    torch.manual_seed(seed)
    m0 = LightningDiT(**KW)
    # give the zero-initialised head non-zero weights so outputs depend on the blocks
    for p in m0.final_layer.parameters():
        nn.init.normal_(p, std=0.1)
    m1 = LightningDiT(**KW, loop_fuse=True)
    m1.load_state_dict(m0.state_dict(), strict=False)
    return m0, m1


def _inputs(B=2, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, 8, 8, 8, generator=g)
    t = torch.rand(B, generator=g)
    r = torch.rand(B, generator=g) * t
    z = [torch.randn(B, 16, 32, generator=g)]
    return x, t, r, z


def test_default_model_has_no_loop_fuse_and_upstream_keys():
    m0, m1 = _models()
    assert m0.loop_fuse is None
    assert not any(k.startswith("loop_fuse") for k in m0.state_dict())
    assert set(m1.state_dict()) - set(m0.state_dict()) == {"loop_fuse.weight", "loop_fuse.bias"}
    assert torch.count_nonzero(m1.loop_fuse.weight) == 0 and torch.count_nonzero(m1.loop_fuse.bias) == 0


def test_upstream_state_dict_load_missing_keys():
    m0, _ = _models()
    looped = LightningDiT(**KW, loop_fuse=True)
    msg = looped.load_state_dict(m0.state_dict(), strict=False)
    assert sorted(msg.missing_keys) == ["loop_fuse.bias", "loop_fuse.weight"] and not msg.unexpected_keys
    plain = LightningDiT(**KW)
    msg = plain.load_state_dict(m0.state_dict(), strict=False)
    assert not msg.missing_keys and not msg.unexpected_keys


@pytest.mark.parametrize("flexible", [False, True])
def test_zero_fuse_equivalence(flexible):
    m0, m1 = _models()
    m0.eval(), m1.eval()
    x, t, r, z = _inputs()
    with torch.no_grad():
        f0 = m0.forward_flexible if flexible else m0.forward
        f1 = m1.forward_flexible if flexible else m1.forward
        ref = f0(x, t, r, z)
        for n in (1, 2, 3, 4, 8):
            assert torch.equal(f1(x, t, r, z, n_loops=n), ref)


@pytest.mark.parametrize("flexible", [False, True])
def test_nonzero_fuse_changes_output_only_for_two_or_more_loops(flexible):
    m0, m1 = _models()
    nn.init.normal_(m1.loop_fuse.weight, std=0.1)
    nn.init.normal_(m1.loop_fuse.bias, std=0.1)
    x, t, r, z = _inputs()
    with torch.no_grad():
        f1 = m1.forward_flexible if flexible else m1.forward
        ref = m0(x, t, r, z)
        assert torch.equal(f1(x, t, r, z, n_loops=1), ref)
        for n in (2, 3):
            assert (f1(x, t, r, z, n_loops=n) - ref).abs().max() > 1e-4


def test_n_loops_without_loop_fuse_raises():
    m0, _ = _models()
    x, t, r, z = _inputs()
    with pytest.raises(ValueError):
        m0(x, t, r, z, n_loops=2)
    with pytest.raises(ValueError):
        m0.forward_flexible(x, t, r, z, n_loops=2)


def _record_block_grad_mode(model):
    seen = []
    blk = model.blocks[0]
    orig = blk.forward

    def wrapped(*a, **k):
        seen.append(torch.is_grad_enabled())
        return orig(*a, **k)
    blk.forward = wrapped
    return seen


@pytest.mark.parametrize("use_checkpoint", [False, True])
def test_gradient_only_through_last_pass(use_checkpoint):
    _, m1 = _models()
    m1.use_checkpoint = use_checkpoint
    nn.init.normal_(m1.loop_fuse.weight, std=0.1)
    seen = _record_block_grad_mode(m1)
    x, t, r, z = _inputs()
    out = m1(x, t, r, z, n_loops=3)
    # checkpoint(use_reentrant=True) runs the block forward under no_grad, then re-runs it in backward
    if not use_checkpoint:
        assert seen == [False, False, True]
    else:
        assert seen == [False, False, False]
    out.square().mean().backward()
    if use_checkpoint:
        assert seen[-1] is True  # recomputation in backward happens for the last pass only
        assert len(seen) == 4
    assert grad_ok(m1.loop_fuse.weight.grad)
    assert grad_ok(m1.x_embedder.proj.weight.grad)

    # the gradient equals that of a manual "previous passes detached" computation
    g_loop = {n: p.grad.clone() for n, p in m1.named_parameters() if p.grad is not None}
    m1.zero_grad(set_to_none=True)
    with torch.no_grad():
        _, passes = m1(x, t, r, z, n_loops=2, return_passes=True)
    h_prev = passes["hidden"][-1]
    orig_fuse = m1.loop_fuse.forward
    calls = []

    def fuse_from_fixed_h(h):
        calls.append(1)
        return orig_fuse(h_prev)
    m1.loop_fuse.forward = fuse_from_fixed_h
    out2 = m1(x, t, r, z, n_loops=2)  # pass 2 input = x0 + loop_fuse(h_prev of the 3-loop run)
    m1.loop_fuse.forward = orig_fuse
    torch.testing.assert_close(out2, out.detach(), rtol=0, atol=1e-6)
    out2.square().mean().backward()
    for n, g in g_loop.items():
        torch.testing.assert_close(m1.get_parameter(n).grad, g, rtol=1e-5, atol=1e-7)


def test_no_grad_respected():
    _, m1 = _models()
    seen = _record_block_grad_mode(m1)
    x, t, r, z = _inputs()
    with torch.no_grad():
        out = m1(x, t, r, z, n_loops=3)
    assert seen == [False, False, False] and not out.requires_grad


def test_return_passes():
    _, m1 = _models()
    nn.init.normal_(m1.loop_fuse.weight, std=0.1)
    x, t, r, z = _inputs()
    out, passes = m1(x, t, r, z, n_loops=3, return_passes=True)
    assert len(passes["hidden"]) == 3 and len(passes["outputs"]) == 3
    assert all(not h.requires_grad for h in passes["hidden"] + passes["outputs"])
    assert out.requires_grad
    torch.testing.assert_close(passes["outputs"][-1], out.detach())
    with torch.no_grad():
        for k in (1, 2):
            torch.testing.assert_close(passes["outputs"][k - 1], m1(x, t, r, z, n_loops=k))


def test_sample_onestep_explicit_noise_and_n_loops():
    _, m1 = _models()
    calls = []

    class Rec(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, *a, **k):
            calls.append(k.get("n_loops"))
            return self.m(*a, **k)
    vosr = _vosr()
    lq = torch.randn(2, 4, 8, 8)
    z = [torch.randn(2, 16, 32)]
    noise = torch.randn(2, 4, 8, 8)
    a = vosr.sample_onestep(Rec(m1), lq, venc_fea=z, n_steps=2, n_loops=3, noise=noise)
    b = vosr.sample_onestep(Rec(m1), lq, venc_fea=z, n_steps=2, n_loops=3, noise=noise.clone())
    assert torch.equal(a, b) and calls == [3, 3, 3, 3]
    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False})
    vosr.args.weak_cond_strength_aelq_list = [0.05, 0.25]
    c = vosr.sample_multistep_fm(tea, lq, venc_fea=z, n_steps=2, noise=noise)
    d = vosr.sample_multistep_fm(tea, lq, venc_fea=z, n_steps=2, noise=noise)
    assert torch.equal(c, d)


# ---------------- losses ----------------

def _vosr():
    args = SimpleNamespace(cond_strength_aelq_list=[5, 1], weak_cond_strength_aelq=0.1,
                           weak_cond_strength_aelq_list=[0.05, 0.25])
    return VOSR(u_weight=1.0, time_dist=["uniform", 0, 1.0], cfg_ratio=0.1, cfg_scale=0.5, interp_type="lin",
                accelerator=SimpleNamespace(device=torch.device("cpu")), args=args)


class Recorder(nn.Module):
    def __init__(self, m, log):
        super().__init__()
        self.m, self.log = m, log

    def forward(self, *a, **k):
        self.log.append(k.get("n_loops", "absent"))
        return self.m(*a, **k)


def _decoder_and_lpips():
    dec = LightDecoder(block_out_channels=(32, 32), layers_per_block=1)
    dec.eval().requires_grad_(False)
    feat = nn.Conv2d(3, 8, 3, padding=1).requires_grad_(False)

    def lpips_fn(a, b):  # differentiable stand-in for pyiqa lpips-vgg (inputs in [0, 1])
        assert a.dtype == torch.float32 and b.dtype == torch.float32
        return (feat(a) - feat(b)).abs().mean(dim=(1, 2, 3))
    return dec, lpips_fn


@pytest.mark.parametrize("loss_set", ["A", "B", "C"])
@pytest.mark.parametrize("n_loops", [1, 3])
def test_loss_sets_forward_backward_and_n_loops(loss_set, n_loops):
    torch.manual_seed(0)
    _, student = _models()
    nn.init.normal_(student.loop_fuse.weight, std=0.01)
    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
    s_log, t_log = [], []
    s, te = Recorder(student, s_log), Recorder(tea, t_log)
    vosr = _vosr()
    dec, lpips_fn = _decoder_and_lpips()
    B = 2
    lq, hq = torch.randn(B, 4, 8, 8), torch.randn(B, 4, 8, 8)
    z = [torch.randn(B, 16, 32)]
    gt = torch.rand(B, 3, 16, 16) * 2 - 1          # decoder upsamples 2x in this tiny config
    decode_fn = lambda zl: dec(zl / 0.18215)
    if loss_set == "A":
        loss, terms = vosr.loss_recon_onestep(s, lq, z, gt, decode_fn, lpips_fn, n_loops=n_loops)
        assert set(terms) == {"recon_mse", "recon_lpips"}
        assert len(s_log) == 1 and not t_log
    elif loss_set == "B":
        loss, _, terms = vosr.loss_fm_distill_rcgm_improved(s, lq, hq, z, model_tea=te, n_loops=n_loops, return_terms=True)
        assert set(terms) == {"v_loss", "u_loss"}
        assert len(s_log) == 4  # v call, u call, 2 rollout calls
    else:
        loss, _, terms = vosr.loss_set_c(s, lq, hq, z, te, gt, decode_fn, lpips_fn, n_loops=n_loops, lambda_recon=0.5)
        assert {"v_loss", "u_loss", "recon_mse", "recon_lpips", "loss_a", "loss_b"} <= set(terms)
        torch.testing.assert_close(loss.detach(), terms["loss_b"] + 0.5 * terms["loss_a"])
        assert len(s_log) == 5
    assert s_log == [n_loops] * len(s_log)
    assert all(v == "absent" for v in t_log)        # teacher never gets n_loops
    assert torch.isfinite(loss)
    loss.backward()
    assert grad_ok(student.x_embedder.proj.weight.grad)
    if n_loops > 1:
        assert grad_ok(student.loop_fuse.weight.grad)
    assert all(p.grad is None for p in tea.parameters())
    assert all(p.grad is None for p in dec.parameters())


def test_rcgm_default_call_unchanged_signature():
    # upstream call shape still works and returns (loss, loss)
    _, student = _models()
    vosr = _vosr()
    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
    out = vosr.loss_fm_distill_rcgm_improved(student, torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8),
                                             [torch.randn(2, 16, 32)], model_tea=tea)
    assert len(out) == 2 and out[0] is out[1]


def test_set_a_gradient_reaches_student_not_decoder():
    torch.manual_seed(0)
    _, student = _models()
    dec, lpips_fn = _decoder_and_lpips()
    vosr = _vosr()
    lq = torch.randn(2, 4, 8, 8)
    loss, _ = vosr.loss_recon_onestep(student, lq, [torch.randn(2, 16, 32)], torch.rand(2, 3, 16, 16) * 2 - 1,
                                      lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=1)
    loss.backward()
    assert grad_ok(student.final_layer.linear.weight.grad)
    assert grad_ok(student.blocks[0].attn.qkv.weight.grad)
    assert all(p.grad is None for p in dec.parameters())
    assert student.loop_fuse.weight.grad is None   # unused at n_loops == 1


# ---------------- loop-count sampler ----------------

def test_sampler_deterministic_uniform_and_isolated():
    st = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    a = [sample_n_loops(42, s, 4) for s in range(4000)]
    b = [sample_n_loops(42, s, 4) for s in range(4000)]
    assert a == b
    assert random.getstate() == st[0]
    assert all(np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y
               for x, y in zip(np.random.get_state(), st[1]))
    assert torch.equal(torch.get_rng_state(), st[2])
    assert set(a) == {1, 2, 3, 4}
    counts = np.bincount(a, minlength=5)[1:]
    assert np.all(np.abs(counts / len(a) - 0.25) < 0.03), counts
    assert [sample_n_loops(43, s, 4) for s in range(200)] != a[:200]
    assert all(sample_n_loops(42, s, 1) == 1 for s in range(50))



# ---------------- DDP: loop_fuse unused on n_loops == 1 steps ----------------

def _ddp_worker(rank, world, port, find_unused, q):
    import os
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        torch.manual_seed(0)
        m = DDP(LightningDiT(**KW, loop_fuse=True), find_unused_parameters=find_unused)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        x, t, r, z = _inputs(seed=10 + rank)
        for step in range(4):
            n = sample_n_loops(42, step, 2)  # same on every rank
            opt.zero_grad(set_to_none=True)
            m(x, t, r, z, n_loops=n).square().mean().backward()
            opt.step()
        w = m.module.loop_fuse.weight.detach().clone()
        dist.all_reduce(w)
        q.put((rank, "ok", torch.allclose(w / world, m.module.loop_fuse.weight)))
    except Exception as e:  # noqa
        q.put((rank, "err", repr(e)[:200]))
    finally:
        dist.destroy_process_group()


def test_ddp_unused_loop_fuse_with_find_unused_parameters():
    import torch.multiprocessing as mp
    seq = [sample_n_loops(42, s, 2) for s in range(4)]
    assert 1 in seq and 2 in seq  # the run exercises both an unused and a used loop_fuse step
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_ddp_worker, args=(r, 2, 29511, True, q)) for r in range(2)]
    [p.start() for p in procs]
    [p.join(120) for p in procs]
    res = sorted(q.get(timeout=10) for _ in procs)
    assert all(s == "ok" and same for _, s, same in res), res


# ---------------- loop_state_norm / loop_fuse_lr_mult ----------------

def _models_rms(seed=0):
    m0, _ = _models(seed)
    m_rms = LightningDiT(**KW, loop_fuse=True, loop_state_norm="rms")
    m_rms.load_state_dict(m0.state_dict(), strict=False)
    return m0, m_rms


@pytest.mark.parametrize("flexible", [False, True])
def test_rms_zero_fuse_equivalence(flexible):
    m0, m_rms = _models_rms()
    x, t, r, z = _inputs()
    with torch.no_grad():
        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
        f = m_rms.forward_flexible if flexible else m_rms
        for n in (1, 2, 4):
            assert torch.equal(f(x, t, r, z, n_loops=n), ref)


def test_rms_changes_output_only_with_nonzero_fuse_and_two_or_more_loops():
    _, m_none = _models()
    _, m_rms = _models_rms()
    for m in (m_none, m_rms):
        torch.manual_seed(5)
        nn.init.normal_(m.loop_fuse.weight, std=0.1)
        nn.init.normal_(m.loop_fuse.bias, std=0.1)
    x, t, r, z = _inputs()
    with torch.no_grad():
        assert torch.equal(m_rms(x, t, r, z, n_loops=1), m_none(x, t, r, z, n_loops=1))
        for n in (2, 3):
            assert (m_rms(x, t, r, z, n_loops=n) - m_none(x, t, r, z, n_loops=n)).abs().max() > 1e-4
        # the fused input is the RMS-normalised state
        _, p = m_rms(x, t, r, z, n_loops=2, return_passes=True)
        h = p["hidden"][0]
        hn = m_rms._loop_state(h)
        torch.testing.assert_close(hn.pow(2).mean(-1), torch.ones_like(hn[..., 0]), rtol=1e-4, atol=1e-4)
        assert torch.equal(m_none._loop_state(h), h)
    with pytest.raises(AssertionError):
        LightningDiT(**KW, loop_fuse=True, loop_state_norm="layer")


def test_rms_gradient_only_last_pass():
    _, m = _models_rms()
    nn.init.normal_(m.loop_fuse.weight, std=0.1)
    seen = _record_block_grad_mode(m)
    x, t, r, z = _inputs()
    m(x, t, r, z, n_loops=3).square().mean().backward()
    assert seen == [False, False, True]
    assert grad_ok(m.loop_fuse.weight.grad)


def test_optimizer_param_groups():
    from train_vosr_distill import optimizer_params
    _, m = _models()
    # default: exactly model.parameters() -> one group, as upstream
    opt = torch.optim.AdamW(optimizer_params(m, 2e-5, 1.0), lr=2e-5)
    assert len(opt.param_groups) == 1 and len(opt.param_groups[0]["params"]) == len(list(m.parameters()))
    opt = torch.optim.AdamW(optimizer_params(m, 2e-5, 0.1), lr=2e-5)
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["lr"] == 2e-5 and opt.param_groups[1]["lr"] == pytest.approx(2e-6)
    ids = {id(p) for p in opt.param_groups[1]["params"]}
    assert ids == {id(m.loop_fuse.weight), id(m.loop_fuse.bias)}
    assert len(opt.param_groups[0]["params"]) + 2 == len(list(m.parameters()))
    # the scheduler scales each group from its own base lr
    from diffusers.optimization import get_scheduler
    sch = get_scheduler("constant_with_warmup", optimizer=opt, num_warmup_steps=0, num_training_steps=10)
    sch.step()
    assert sch.get_last_lr() == pytest.approx([2e-5, 2e-6])
    m0, _ = _models()
    with pytest.raises(AssertionError):
        optimizer_params(m0, 2e-5, 0.1)


# ---------------- review round 1: strict_init, resume guard/event, reduced step log ----------------

def _train_mod():
    import train_vosr_distill
    return train_vosr_distill


def test_strict_init_both_ways():
    T = _train_mod()
    rope = ["feat_rope.freqs_cos", "feat_rope.freqs_sin"]
    fuse = ["loop_fuse.weight", "loop_fuse.bias"]
    T.check_strict_init(rope + fuse, [], [], loop=True)          # looped: exactly loop_fuse.* missing
    T.check_strict_init(rope, [], [], loop=False)                # control: nothing missing
    rembed = ["r_embedder.mlp.0.weight", "r_embedder.mlp.0.bias", "r_embedder.mlp.2.weight", "r_embedder.mlp.2.bias"]
    for missing, unexpected, skipped, loop in [
            (rope, [], [], True),                    # looped but loop_fuse came from the checkpoint
            (rope + fuse, [], [], False),            # control missing loop_fuse
            (rope + rembed, [], [], False),          # upstream config: ms weights into the student
            (rope + fuse + rembed, [], [], True),
            (rope, ["x"], [], False), (rope, [], ["teacher_only.w"], False)]:
        with pytest.raises(ValueError):
            T.check_strict_init(missing, unexpected, skipped, loop)
    # default (strict_init false) is upstream's permissive load: the check is not called at all
    assert T.LOOPED_DEFAULTS["strict_init"] is False


def test_strict_init_against_real_state_dicts():
    T = _train_mod()
    m0, _ = _models()
    sd = m0.state_dict()
    for loop in (False, True):
        target = LightningDiT(**KW, loop_fuse=loop)
        msg = target.load_state_dict({k: v for k, v in sd.items() if "rope" not in k}, strict=False)
        T.check_strict_init(msg.missing_keys, msg.unexpected_keys, [], loop)


def test_resume_guard():
    T = _train_mod()
    ns = SimpleNamespace
    T.check_resume_ckpt(ns(strict_init=True, resume_ckpt=None))           # our configs: auto-resume
    T.check_resume_ckpt(ns(strict_init=False, resume_ckpt="x/ckpt"))      # upstream behaviour untouched
    T.check_resume_ckpt(ns(strict_init=False, resume_ckpt=""))
    for v in ("", "/some/checkpoint-00002500"):
        with pytest.raises(ValueError, match="rerun the identical command"):
            T.check_resume_ckpt(ns(strict_init=True, resume_ckpt=v))


def test_resume_event_record():
    import json
    T = _train_mod()
    args = SimpleNamespace(train_batch_size=32, gradient_accumulation_steps=1)
    rec = T.resume_event(2500, "/r/checkpoints/checkpoint-00002500", 4, 8, args)
    json.dumps(rec)
    assert rec["resumed_from_step"] == 2500 and rec["num_processes"] == 4 and rec["local_batch_size"] == 8
    assert rec["global_batch_per_optimizer_step"] == 32 and rec["train_batch_size"] == 32
    assert "unix_time" in rec and rec["resume_path"].endswith("checkpoint-00002500")


def test_step_log_terms_single_process():
    T = _train_mod()
    terms = [{"loss": torch.tensor(1.0, requires_grad=True) * 1, "v_loss": torch.tensor(0.5)},
             {"loss": torch.tensor(3.0), "v_loss": torch.tensor(1.5)}]
    st = (torch.get_rng_state(), random.getstate())
    out = T.step_log_terms(terms, lambda t: t.clone())
    assert out == {"loss": 2.0, "v_loss": 1.0}
    assert torch.equal(torch.get_rng_state(), st[0]) and random.getstate() == st[1]


def _reduce_worker(rank, world, port, q):
    import os
    import torch.distributed as dist
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        T = _train_mod()
        # rank r, two accumulation micro-batches: loss = r + {0, 2} -> local mean r + 1
        terms = [{"loss": torch.tensor(float(rank)), "u": torch.tensor(10.0 * rank)},
                 {"loss": torch.tensor(float(rank) + 2), "u": torch.tensor(10.0 * rank)}]

        def reduce_mean(t):
            t = t.clone()
            dist.all_reduce(t)
            return t / world
        q.put((rank, T.step_log_terms(terms, reduce_mean)))
    finally:
        dist.destroy_process_group()


def test_step_log_terms_reduced_across_ranks():
    import torch.multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_reduce_worker, args=(r, 2, 29513, q)) for r in range(2)]
    [p.start() for p in procs]
    [p.join(180) for p in procs]
    res = dict(q.get(timeout=10) for _ in procs)
    # global mean of local means: ((0+1) + (1+1)) / 2 = 1.5 ; u: (0 + 10) / 2 = 5
    assert res[0] == res[1] == {"loss": 1.5, "u": 5.0}


# ---------------- loop_feedback: 'hidden' (default) / 'hq' / 'both' ----------------

def _models_fb(mode, seed=0):
    m0, _ = _models(seed)
    m = LightningDiT(**KW, loop_fuse=True, loop_feedback=mode)
    msg = m.load_state_dict(m0.state_dict(), strict=False)
    return m0, m, msg


def _inputs_t(B=3, seed=2):
    x, _, _, z = _inputs(B=B, seed=seed)
    t = torch.tensor([1.0, 0.6, 0.25])[:B]          # different t per sample
    r = torch.tensor([0.0, 0.3, 0.25])[:B]          # incl. r > 0 and r == t
    return x, t, r, z


def test_feedback_modules_and_keys_per_mode():
    expect = {"hidden": {"loop_fuse.weight", "loop_fuse.bias"},
              "hq": {"loop_embed.proj.weight", "loop_embed.proj.bias"},
              "both": {"loop_fuse.weight", "loop_fuse.bias", "loop_embed.proj.weight", "loop_embed.proj.bias"}}
    for mode, keys in expect.items():
        m0, m, msg = _models_fb(mode)
        assert set(m.state_dict()) - set(m0.state_dict()) == keys
        assert set(msg.missing_keys) == keys and not msg.unexpected_keys
        assert all(torch.count_nonzero(m.get_parameter(k)) == 0 for k in keys)
        assert (m.loop_fuse is None) == (mode == "hq") and (m.loop_embed is None) == (mode == "hidden")
    # default ctor == 'hidden'; non-looped model has no feedback modules
    assert set(LightningDiT(**KW, loop_fuse=True).state_dict()) == set(_models_fb("hidden")[1].state_dict())
    plain = LightningDiT(**KW)
    assert plain.loop_fuse is None and plain.loop_embed is None
    with pytest.raises(AssertionError):
        LightningDiT(**KW, loop_feedback="hq")       # feedback mode without looping
    with pytest.raises(AssertionError):
        LightningDiT(**KW, loop_fuse=True, loop_feedback="pixels")


@pytest.mark.parametrize("mode", ["hq", "both"])
@pytest.mark.parametrize("flexible", [False, True])
def test_feedback_zero_init_equivalence(mode, flexible):
    m0, m, _ = _models_fb(mode)
    x, t, r, z = _inputs_t()
    with torch.no_grad():
        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
        f = m.forward_flexible if flexible else m
        for n in (1, 2, 3, 4):
            assert torch.equal(f(x, t, r, z, n_loops=n), ref)


@pytest.mark.parametrize("flexible", [False, True])
def test_hq_nonzero_embed_changes_output_only_for_two_or_more_loops(flexible):
    m0, m, _ = _models_fb("hq")
    nn.init.normal_(m.loop_embed.proj.weight, std=0.1)
    nn.init.normal_(m.loop_embed.proj.bias, std=0.1)
    x, t, r, z = _inputs_t()
    with torch.no_grad():
        f = m.forward_flexible if flexible else m
        ref = m0(x, t, r, z)
        assert torch.equal(f(x, t, r, z, n_loops=1), ref)
        for n in (2, 3):
            assert (f(x, t, r, z, n_loops=n) - ref).abs().max() > 1e-4


def test_hq_fed_back_tensor_is_clean_latent_estimate():
    _, m, _ = _models_fb("both")
    for p in (m.loop_embed.proj.weight, m.loop_fuse.weight):
        nn.init.normal_(p, std=0.05)
    seen = []
    m.loop_embed.register_forward_pre_hook(lambda mod, inp: seen.append(inp[0].detach().clone()))
    x, t, r, z = _inputs_t()
    with torch.no_grad():
        _, passes = m(x, t, r, z, n_loops=3, return_passes=True)
    assert len(seen) == 2                                # passes 2 and 3
    z_t = x[:, -4:]
    for k in (0, 1):
        expected = z_t - t.view(-1, 1, 1, 1) * passes["outputs"][k]
        torch.testing.assert_close(seen[k], expected, rtol=0, atol=1e-6)


def test_feedback_gradient_only_through_last_pass():
    _, m, _ = _models_fb("both")
    for p in (m.loop_embed.proj.weight, m.loop_embed.proj.bias, m.loop_fuse.weight):
        nn.init.normal_(p, std=0.05)
    seen = _record_block_grad_mode(m)
    x, t, r, z = _inputs_t()
    out = m(x, t, r, z, n_loops=3)
    assert seen == [False, False, True]
    out.square().mean().backward()
    assert grad_ok(m.loop_embed.proj.weight.grad) and grad_ok(m.loop_fuse.weight.grad)
    g_loop = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    # same as feeding pass 3 a fixed (detached) pass-2 state: nothing flows into earlier passes
    m.zero_grad(set_to_none=True)
    with torch.no_grad():
        _, passes = m(x, t, r, z, n_loops=2, return_passes=True)
    h2, u2 = passes["hidden"][-1], passes["outputs"][-1]
    orig = m._feedback
    m._feedback = lambda h, u, x_in, t_raw: orig(h2, u2, x_in, t_raw)
    out2 = m(x, t, r, z, n_loops=2)
    del m._feedback
    torch.testing.assert_close(out2, out.detach(), rtol=0, atol=1e-6)
    out2.square().mean().backward()
    for n, g in g_loop.items():
        torch.testing.assert_close(m.get_parameter(n).grad, g, rtol=1e-5, atol=1e-7)


def test_feedback_no_grad_respected_and_return_passes():
    _, m, _ = _models_fb("hq")
    nn.init.normal_(m.loop_embed.proj.weight, std=0.05)
    seen = _record_block_grad_mode(m)
    x, t, r, z = _inputs_t()
    with torch.no_grad():
        out = m(x, t, r, z, n_loops=3)
    assert seen == [False, False, False] and not out.requires_grad
    out, passes = m(x, t, r, z, n_loops=3, return_passes=True)
    assert len(passes["hidden"]) == 3 and len(passes["outputs"]) == 3
    assert all(not v.requires_grad for v in passes["hidden"] + passes["outputs"])
    torch.testing.assert_close(passes["outputs"][-1], out.detach())
    with torch.no_grad():
        for k in (1, 2):
            torch.testing.assert_close(passes["outputs"][k - 1], m(x, t, r, z, n_loops=k))


def _reference_hidden_loop(m, x, t, r, z, n_loops):
    """The pre-loop_feedback algorithm, written out: x0 + loop_fuse(state(h)) on every later pass."""
    x0 = m.x_embedder(x)
    c = m.t_embedder(t) + m.r_embedder(r) * (t - r).unsqueeze(-1)
    c0 = m.t_block(c)
    zz = m.mlp_ca(m.layer_norm(z[0]))
    h = None
    for _ in range(n_loops):
        a = x0 if h is None else x0 + m.loop_fuse(m._loop_state(h))
        for blk in m.blocks:
            a = blk(a, c0, zz, m.feat_rope)
        h = a
    return m.unpatchify(m.final_layer(h, c))


@pytest.mark.parametrize("norm", ["none", "rms"])
def test_default_hidden_mode_matches_previous_algorithm(norm):
    m0, _ = _models()
    m = LightningDiT(**KW, loop_fuse=True, loop_state_norm=norm)   # loop_feedback defaults to 'hidden'
    m.load_state_dict(m0.state_dict(), strict=False)
    nn.init.normal_(m.loop_fuse.weight, std=0.05)
    x, t, r, z = _inputs_t()
    with torch.no_grad():
        for n in (1, 2, 3):
            assert torch.equal(m(x, t, r, z, n_loops=n), _reference_hidden_loop(m, x, t, r, z, n))


def test_default_model_bit_identical_to_upstream_head(tmp_path):
    import importlib
    import shutil
    import subprocess
    import sys
    try:
        src = subprocess.run(["git", "show", "HEAD:models/lightningdit.py"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip("git HEAD not available")
    pkg = tmp_path / "upstream_models"
    shutil.copytree("models", pkg)
    (pkg / "lightningdit.py").write_text(src)
    sys.path.insert(0, str(tmp_path))
    try:
        up = importlib.import_module("upstream_models.lightningdit")
    finally:
        sys.path.pop(0)
    torch.manual_seed(0)
    mu = up.LightningDiT(**KW)
    for p in mu.final_layer.parameters():
        nn.init.normal_(p, std=0.1)
    m = LightningDiT(**KW)
    m.load_state_dict(mu.state_dict(), strict=True)
    assert list(m.state_dict()) == list(mu.state_dict())
    x, t, r, z = _inputs_t()
    with torch.no_grad():
        assert torch.equal(m(x, t, r, z), mu(x, t, r, z))
        assert torch.equal(m.forward_flexible(x, t, r, z), mu.forward_flexible(x, t, r, z))


def test_strict_init_per_feedback_mode():
    T = _train_mod()
    m0, _ = _models()
    sd = {k: v for k, v in m0.state_dict().items() if "rope" not in k}
    for mode in ("hidden", "hq", "both"):
        m = LightningDiT(**KW, loop_fuse=True, loop_feedback=mode)
        msg = m.load_state_dict(sd, strict=False)
        T.check_strict_init(msg.missing_keys, msg.unexpected_keys, [], True, mode)
        assert T.feedback_keys(True, mode) == {k for k in m.state_dict() if k.startswith(T.FEEDBACK_PREFIXES)}
        for other in {"hidden", "hq", "both"} - {mode}:
            with pytest.raises(ValueError):
                T.check_strict_init(msg.missing_keys, msg.unexpected_keys, [], True, other)
        with pytest.raises(ValueError):
            T.check_strict_init(msg.missing_keys, msg.unexpected_keys, [], False, mode)
    assert T.feedback_keys(False, "hq") == set()


@pytest.mark.parametrize("mode", ["hq", "both"])
def test_lr_mult_group_contains_loop_embed(mode):
    T = _train_mod()
    _, m, _ = _models_fb(mode)
    opt = torch.optim.AdamW(T.optimizer_params(m, 2e-5, 3.0), lr=2e-5)
    assert len(opt.param_groups) == 2 and opt.param_groups[1]["lr"] == pytest.approx(6e-5)
    fb = {id(p) for n, p in m.named_parameters() if n.startswith(("loop_fuse.", "loop_embed."))}
    assert {id(p) for p in opt.param_groups[1]["params"]} == fb
    assert {id(m.loop_embed.proj.weight), id(m.loop_embed.proj.bias)} <= fb
    assert len(opt.param_groups[0]["params"]) + len(fb) == len(list(m.parameters()))


def test_loss_set_b_with_hq_feedback_runs():
    torch.manual_seed(0)
    _, m, _ = _models_fb("hq")
    nn.init.normal_(m.loop_embed.proj.weight, std=0.01)
    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
    log = []
    loss, _, _ = _vosr().loss_fm_distill_rcgm_improved(Recorder(m, log), torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8),
                                                       [torch.randn(2, 16, 32)], model_tea=tea, n_loops=3, return_terms=True)
    loss.backward()
    assert log == [3, 3, 3, 3] and torch.isfinite(loss)
    assert grad_ok(m.loop_embed.proj.weight.grad)


def test_all_configs_parse_with_new_default():
    import glob
    import yaml
    T = _train_mod()
    for f in sorted(glob.glob("configs/looped/*.yml")):
        cfg = yaml.safe_load(open(f))
        for k, v in T.LOOPED_DEFAULTS.items():
            cfg.setdefault(k, v)
        assert cfg["loop_feedback"] in ("hidden", "hq", "both"), f
        assert cfg["loop"] or cfg["loop_feedback"] == "hidden", f
        assert cfg["strict_init"] is True, f
        assert cfg["output_dir"].startswith("/mnt/sdf/hyunbin/LoopedVOSR/runs/"), f
        if cfg["loop_fuse_lr_mult"] != 1.0:
            assert cfg["loop"], f
    outs = [yaml.safe_load(open(f))["output_dir"] for f in glob.glob("configs/looped/*.yml")]
    assert len(outs) == len(set(outs))


# ---------------- FB-01: bf16 autocast weight-cast cache vs. no-grad earlier passes ----------------

def _bf16():
    return torch.autocast("cpu", dtype=torch.bfloat16)


_GRAD_CHECK = ["blocks.0.attn.qkv.weight", "blocks.1.mlp.w12.weight", "x_embedder.proj.weight",
               "t_embedder.mlp.0.weight", "r_embedder.mlp.0.weight", "t_block.1.weight", "final_layer.linear.weight"]


def _feedback_names(m):
    return [n for n, _ in m.named_parameters() if n.startswith(("loop_fuse.", "loop_embed."))]


def _looped(mode, norm="none"):
    m0, _ = _models()
    m = LightningDiT(**KW, loop_fuse=True, loop_feedback=mode, loop_state_norm=norm)
    m.load_state_dict(m0.state_dict(), strict=False)
    return m


@pytest.mark.parametrize("mode,norm", [("hidden", "none"), ("hidden", "rms"), ("hq", "none"), ("both", "none")])
@pytest.mark.parametrize("n_loops", [2, 3, 4])
def test_autocast_bf16_all_gradients_present(mode, norm, n_loops):
    m = _looped(mode, norm)
    x, t, r, z = _inputs_t()
    with _bf16():
        out = m(x, t, r, z, n_loops=n_loops)
    out.float().square().mean().backward()
    for n in _feedback_names(m) + _GRAD_CHECK:
        if n.endswith("bias") and n.startswith("loop_fuse"):
            continue  # bias grad is a plain sum; checked through the weight
        g = m.get_parameter(n).grad
        assert grad_ok(g), (mode, norm, n_loops, n)


def _cos(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return float(a @ b / (a.norm() * b.norm()))


@pytest.mark.parametrize("n_loops", [3, 4])
def test_autocast_gradients_match_fp32_direction(n_loops):
    grads = {}
    for amp in (False, True):
        m = _looped("both")
        torch.manual_seed(7)
        for p in (m.loop_fuse.weight, m.loop_embed.proj.weight):
            nn.init.normal_(p, std=0.02)
        x, t, r, z = _inputs_t()
        if amp:
            with _bf16():
                out = m(x, t, r, z, n_loops=n_loops)
        else:
            out = m(x, t, r, z, n_loops=n_loops)
        out.float().square().mean().backward()
        grads[amp] = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    assert set(grads[True]) == set(grads[False])
    for n in ["loop_fuse.weight", "loop_embed.proj.weight", "blocks.1.mlp.w12.weight", "final_layer.linear.weight"]:
        assert _cos(grads[True][n], grads[False][n]) > 0.98, (n, _cos(grads[True][n], grads[False][n]))


@pytest.mark.parametrize("loss_set", ["A", "B", "C"])
@pytest.mark.parametrize("n_loops", [3, 4])
def test_loss_sets_under_autocast_train_feedback(loss_set, n_loops):
    torch.manual_seed(0)
    m = _looped("both")
    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
    vosr = _vosr()
    dec, lpips_fn = _decoder_and_lpips()
    lq, hq, z = torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8), [torch.randn(2, 16, 32)]
    gt = torch.rand(2, 3, 16, 16) * 2 - 1
    decode_fn = lambda zl: dec(zl / 0.18215)
    with _bf16():  # one autocast context per micro-batch, as accelerator.autocast() in the training loop
        if loss_set == "A":
            loss, _ = vosr.loss_recon_onestep(m, lq, z, gt, decode_fn, lpips_fn, n_loops=n_loops)
        elif loss_set == "B":
            loss, _ = vosr.loss_fm_distill_rcgm_improved(m, lq, hq, z, model_tea=tea, n_loops=n_loops)
        else:
            loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, decode_fn, lpips_fn, n_loops=n_loops)
    loss.float().backward()
    for n in ["loop_fuse.weight", "loop_embed.proj.weight", "blocks.1.mlp.w12.weight", "final_layer.linear.weight"]:
        g = m.get_parameter(n).grad
        assert grad_ok(g), (loss_set, n_loops, n)


_COMPILED_PROBE = r'''
import sys, torch
sys.path[:0] = ["tests", "."]
import test_looped as T
bad = []
for mode, norm in [("hidden", "none"), ("hidden", "rms"), ("hq", "none"), ("both", "none")]:
    for n_loops in (2, 3, 4):
        m = T._looped(mode, norm)
        x, t, r, z = T._inputs_t()
        with T._bf16():
            out = m(x, t, r, z, n_loops=n_loops)
        out.float().square().mean().backward()
        for n in [k for k in T._feedback_names(m) if k.endswith("weight")] + T._GRAD_CHECK:
            g = m.get_parameter(n).grad
            if not T.grad_ok(g):
                bad.append((mode, norm, n_loops, n))
print("BAD", bad)
sys.exit(1 if bad else 0)
'''


def test_autocast_gradients_with_torch_compile_cpu(tmp_path):
    """Same as test_autocast_bf16_all_gradients_present, with the model's @torch.compile active
    (inductor CPU backend; needs a C++ compiler). Runs in a subprocess without TORCHDYNAMO_DISABLE."""
    import os
    import shutil
    import subprocess
    import sys
    if shutil.which("g++") is None:
        pytest.skip("no C++ compiler for the inductor CPU backend")
    env = {k: v for k, v in os.environ.items() if k != "TORCHDYNAMO_DISABLE"}
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    p = subprocess.run([sys.executable, "-c", _COMPILED_PROBE], env=env, capture_output=True, text=True, timeout=1500)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]


# ---------------- FB-01 round 2: every gradient call self-contained (entry clear) ----------------

PREFIX = ["x_embedder.proj.weight", "x_embedder.proj.bias", "t_embedder.mlp.0.weight", "t_embedder.mlp.2.weight",
          "r_embedder.mlp.0.weight", "r_embedder.mlp.2.weight", "t_block.1.weight", "mlp_ca.fc1.weight", "mlp_ca.fc2.weight"]
CORE = ["blocks.1.mlp.w12.weight", "blocks.0.attn.qkv.weight", "final_layer.linear.weight"]
MODES = [("hidden", "none"), ("hidden", "rms"), ("hq", "none"), ("both", "none")]


def _set_c_terms(m, n_loops, seed=0, tea_seed=1):
    """Run set C through the real vosr.loss_set_c inside one bf16 autocast context; return the graph-
    bearing terms: A (reconstruction), u (RCGM consistency), v (velocity) and the total."""
    torch.manual_seed(tea_seed)
    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
    vosr = _vosr()
    dec, lpips_fn = _decoder_and_lpips()
    g = torch.Generator().manual_seed(seed)
    lq, hq = torch.randn(2, 4, 8, 8, generator=g), torch.randn(2, 4, 8, 8, generator=g)
    z, gt = [torch.randn(2, 16, 32, generator=g)], torch.rand(2, 3, 16, 16, generator=g) * 2 - 1
    cap = {}
    orig_a, orig_u = vosr.loss_recon_onestep, vosr._rcgm_consistency

    def cap_a(*a, **k):
        out = orig_a(*a, **k)
        cap["A"] = out[0]
        return out

    def cap_u(*a, **k):
        cap["u"] = orig_u(*a, **k)
        return cap["u"]
    vosr.loss_recon_onestep, vosr._rcgm_consistency = cap_a, cap_u
    torch.manual_seed(seed)
    with _bf16():
        loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=n_loops,
                                     lambda_recon=0.5)
    loss_b = loss - 0.5 * cap["A"]
    return {"A": cap["A"], "u": cap["u"], "v": loss_b - cap["u"], "total": loss}  # u_weight = 1


def _grads(term, m, names):
    params = [m.get_parameter(n) for n in names]
    gs = torch.autograd.grad(term.float(), params, retain_graph=True, allow_unused=True)
    return dict(zip(names, gs))


def _missing(gd):
    return sorted(n for n, g in gd.items() if not grad_ok(g))


def _set_c_isolated_missing(mode, norm, n_loops):
    m = _looped(mode, norm)
    names = PREFIX + CORE + [n for n, _ in m.named_parameters() if n.startswith(("loop_fuse.", "loop_embed."))]
    terms = _set_c_terms(m, n_loops)
    bad = {}
    for term in ("A", "u", "v"):
        # velocity call has r = t, so r_embedder(r) * (t - r) contributes exactly zero there
        nm = [n for n in names if not (term == "v" and n.startswith("r_embedder"))]
        miss = _missing(_grads(terms[term], m, nm))
        if miss:
            bad[term] = miss
    return bad


@pytest.mark.parametrize("mode,norm", MODES)
@pytest.mark.parametrize("n_loops", [2, 3, 4])
def test_set_c_each_term_trains_every_module(mode, norm, n_loops):
    bad = _set_c_isolated_missing(mode, norm, n_loops)
    assert not bad, bad


@pytest.mark.parametrize("mode,norm", MODES)
@pytest.mark.parametrize("n_loops", [1, 2, 3, 4])
@pytest.mark.parametrize("pre", [None, 1, 3])
def test_gradient_call_is_self_contained(mode, norm, n_loops, pre):
    """A gradient call after arbitrary no-grad use of the model in the same autocast context gives the
    same gradients as that call alone in a fresh context."""
    m = _looped(mode, norm)
    torch.manual_seed(3)
    for n, p in m.named_parameters():
        if n.startswith(("loop_fuse.", "loop_embed.")):
            nn.init.normal_(p, std=0.02)
    x, t, r, z = _inputs_t()
    x2, t2, r2, z2 = _inputs_t(seed=9)
    names = [n for n, _ in m.named_parameters()]

    def run(pre_n):
        with _bf16():
            if pre_n is not None:
                with torch.no_grad():
                    m(x2, t2, r2, z2, n_loops=pre_n)
                    m.forward_flexible(x2, t2, r2, z2, n_loops=1)
            out = m(x, t, r, z, n_loops=n_loops)
        return _grads(out.float().square().mean(), m, names)
    alone, after = run(None), run(pre)
    for n in names:
        a, b = alone[n], after[n]
        assert (a is None) == (b is None), n
        if a is not None:
            assert torch.equal(a, b), n
    assert not _missing({n: alone[n] for n in PREFIX + CORE})


def test_unlooped_control_set_c_matches_upstream_head(tmp_path):
    """The un-looped control (no feedback module, so no cache clearing) gives the same set-C gradients as
    the unmodified upstream LightningDiT, and its reconstruction term reaches every prefix module."""
    import importlib
    import shutil
    import subprocess
    import sys
    try:
        src = subprocess.run(["git", "show", "HEAD:models/lightningdit.py"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip("git HEAD not available")
    pkg = tmp_path / "upstream_models_c"
    shutil.copytree("models", pkg)
    (pkg / "lightningdit.py").write_text(src)
    sys.path.insert(0, str(tmp_path))
    try:
        up = importlib.import_module("upstream_models_c.lightningdit")
    finally:
        sys.path.pop(0)

    class NoLoops(nn.Module):  # upstream forward has no n_loops argument
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, *a, n_loops=1, **k):
            assert n_loops == 1
            return self.m(*a, **k)

    m0, _ = _models()
    mu = up.LightningDiT(**KW)
    mu.load_state_dict(m0.state_dict(), strict=True)
    names = [n for n, _ in m0.named_parameters()]
    ours = _set_c_terms(m0, 1)
    theirs = _set_c_terms(NoLoops(mu), 1)
    for term in ("A", "u", "v", "total"):
        torch.testing.assert_close(ours[term].detach(), theirs[term].detach(), rtol=0, atol=0)
        go = _grads(ours[term], m0, names)
        gu = dict(zip(names, torch.autograd.grad(theirs[term].float(), [mu.get_parameter(n) for n in names],
                                                 retain_graph=True, allow_unused=True)))
        for n in names:
            assert (go[n] is None) == (gu[n] is None), (term, n)
            if go[n] is not None:
                assert torch.equal(go[n], gu[n]), (term, n)
    assert not _missing(_grads(ours["A"], m0, PREFIX + CORE))


_COMPILED_SET_C_PROBE = r'''
import sys, torch
sys.path[:0] = ["tests", "."]
import test_looped as T
torch.cuda.get_rng_state = lambda *a, **k: None   # as the _no_cuda_rng fixture (CPU only)
torch.cuda.set_rng_state = lambda *a, **k: None
bad = {}
for mode, norm in T.MODES:
    for n_loops in (2, 3, 4):
        b = T._set_c_isolated_missing(mode, norm, n_loops)
        if b:
            bad[(mode, norm, n_loops)] = b
print("BAD", bad)
sys.exit(1 if bad else 0)
'''


def test_set_c_isolated_terms_with_torch_compile_cpu(tmp_path):
    import os
    import shutil
    import subprocess
    import sys
    if shutil.which("g++") is None:
        pytest.skip("no C++ compiler for the inductor CPU backend")
    env = {k: v for k, v in os.environ.items() if k != "TORCHDYNAMO_DISABLE"}
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    p = subprocess.run([sys.executable, "-c", _COMPILED_SET_C_PROBE], env=env, capture_output=True, text=True,
                       timeout=2400)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]


def test_grad_ok_helper_rejects_none_nonfinite_and_zero():
    assert grad_ok(torch.tensor([0.0, 1e-8]))
    for bad in (None, torch.zeros(3), torch.tensor([1.0, float("nan")]), torch.tensor([float("nan")] * 2),
                torch.tensor([1.0, float("inf")]), torch.tensor([-float("inf")])):
        assert not grad_ok(bad), bad
    # a NaN gradient from a real backward is rejected (the old "None or sum == 0" check let it pass)
    _, m = _models()
    x, t, r, z = _inputs()
    out = m(x, t, r, z)
    (out.square().mean() * float("nan")).backward()
    g = m.x_embedder.proj.weight.grad
    assert g is not None and not bool(g.abs().sum() == 0) and not grad_ok(g)


# ---------------- T2: feedback-only training on a frozen backbone ----------------

def test_sample_n_loops_min_depth():
    base = [sample_n_loops(42, s, 4) for s in range(2000)]
    # default unchanged: same as min_depth=1 and as the original formula integers(1, max + 1)
    assert base == [sample_n_loops(42, s, 4, 1) for s in range(2000)]
    assert base == [int(np.random.default_rng([42, s]).integers(1, 5)) for s in range(2000)]
    m2 = [sample_n_loops(42, s, 4, 2) for s in range(2000)]
    assert m2 == [sample_n_loops(42, s, 4, 2) for s in range(2000)] and set(m2) == {2, 3, 4}
    counts = np.bincount(m2, minlength=5)[2:]
    assert np.all(np.abs(counts / len(m2) - 1 / 3) < 0.04), counts
    assert all(sample_n_loops(7, s, 3, 3) == 3 for s in range(20))


def _cfg(**kw):
    T = _train_mod()
    d = dict(T.LOOPED_DEFAULTS)
    d.update(pretrained_ckpt="preset/x.safetensors")
    d.update(kw)
    return SimpleNamespace(**d)


def test_check_loop_config_fails_loudly():
    T = _train_mod()
    for ok in (_cfg(), _cfg(loop=True), _cfg(loop=True, loop_min_depth=2),
               _cfg(loop=True, train_feedback_only=True, loop_min_depth=2),
               _cfg(loop=True, train_feedback_only=True, loop_min_depth=4)):
        T.check_loop_config(ok)
    for bad in (_cfg(loop=True, train_feedback_only=True),                       # min depth 1
                _cfg(loop=False, train_feedback_only=True, loop_min_depth=2),    # not looped
                _cfg(loop=True, loop_min_depth=5),                               # min > max
                _cfg(loop=True, loop_min_depth=0),
                _cfg(loop=False, loop_min_depth=2),
                _cfg(loop=True, pretrained_ckpt=T.PRETRAINED_PLACEHOLDER)):
        with pytest.raises(ValueError):
            T.check_loop_config(bad)


def _frozen_setup(mode, norm="none", lr_mult=1.0):
    """Looped student initialised from an un-looped 'control', frozen except the feedback modules,
    with the optimizer and EMA exactly as train_vosr_distill.main builds them."""
    import copy
    T = _train_mod()
    m0, _ = _models()
    m = LightningDiT(**KW, loop_fuse=True, loop_feedback=mode, loop_state_norm=norm)
    msg = m.load_state_dict(m0.state_dict(), strict=False)
    T.check_strict_init(msg.missing_keys, msg.unexpected_keys, [], True, mode)
    T.freeze_all_but_feedback(m)
    opt = torch.optim.AdamW(T.optimizer_params(m, 1e-3, lr_mult, feedback_only=True), lr=1e-3,
                            betas=(0.9, 0.95), weight_decay=1e-2)
    ema = copy.deepcopy(m)
    T.requires_grad(ema, False)
    return T, m, opt, ema


def _train_steps(T, m, opt, ema, loss_set, steps=4, amp=True):
    vosr = _vosr()
    dec, lpips_fn = _decoder_and_lpips()
    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
    used = []
    for step in range(steps):
        n = sample_n_loops(42, step, 4, 2)
        used.append(n)
        g = torch.Generator().manual_seed(step)
        lq, hq = torch.randn(2, 4, 8, 8, generator=g), torch.randn(2, 4, 8, 8, generator=g)
        z, gt = [torch.randn(2, 16, 32, generator=g)], torch.rand(2, 3, 16, 16, generator=g) * 2 - 1
        ctx = _bf16() if amp else torch.autocast("cpu", enabled=False)
        with ctx:
            if loss_set == "A":
                loss, _ = vosr.loss_recon_onestep(m, lq, z, gt, lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=n)
            else:
                loss, _ = vosr.loss_fm_distill_rcgm_improved(m, lq, hq, z, model_tea=tea, n_loops=n)
        loss.float().backward()
        fb_grads = {k: p.grad for k, p in m.named_parameters() if k.startswith(T.FEEDBACK_PREFIXES)}
        assert all(grad_ok(g_) for g_ in fb_grads.values()), {k: g_ is None for k, g_ in fb_grads.items()}
        assert all(p.grad is None for k, p in m.named_parameters() if not k.startswith(T.FEEDBACK_PREFIXES))
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        T.update_ema(ema, m, 0.9)
    return used


@pytest.mark.parametrize("mode,norm", [("hidden", "rms"), ("hq", "none"), ("both", "none")])
@pytest.mark.parametrize("loss_set", ["A", "B"])
def test_train_feedback_only_keeps_backbone_bit_identical(mode, norm, loss_set):
    T, m, opt, ema = _frozen_setup(mode, norm)
    fb = lambda k: k.startswith(T.FEEDBACK_PREFIXES)
    # optimizer holds the feedback parameters only
    opt_ids = {id(p) for gr in opt.param_groups for p in gr["params"]}
    assert opt_ids == {id(p) for k, p in m.named_parameters() if fb(k)}
    raw0 = {k: v.clone() for k, v in m.state_dict().items()}
    ema0 = {k: v.clone() for k, v in ema.state_dict().items()}
    x, t, r, z = _inputs_t()
    with torch.no_grad():
        out1_fp32 = m(x, t, r, z, n_loops=1)
        with _bf16():
            out1_bf16 = m(x, t, r, z, n_loops=1)
    used = _train_steps(T, m, opt, ema, loss_set)
    assert set(used) <= {2, 3, 4}
    for name, sd0, sd in (("raw", raw0, m.state_dict()), ("ema", ema0, ema.state_dict())):
        for k, v in sd.items():
            if fb(k):
                assert not torch.equal(v, sd0[k]), (name, k)     # feedback trained
            else:
                assert torch.equal(v, sd0[k]), (name, k)         # backbone bit-identical
    with torch.no_grad():
        assert torch.equal(m(x, t, r, z, n_loops=1), out1_fp32)
        with _bf16():
            assert torch.equal(m(x, t, r, z, n_loops=1), out1_bf16)
        assert not torch.equal(m(x, t, r, z, n_loops=2), out1_fp32)


def test_train_feedback_only_lr_mult_and_requires_grad():
    T, m, opt, ema = _frozen_setup("both", lr_mult=3.0)
    assert len(opt.param_groups) == 1 and opt.param_groups[0]["lr"] == pytest.approx(3e-3)
    assert {k for k, p in m.named_parameters() if p.requires_grad} == \
        {"loop_fuse.weight", "loop_fuse.bias", "loop_embed.proj.weight", "loop_embed.proj.bias"}
    with pytest.raises(AssertionError):
        T.optimizer_params(_models()[0], 1e-3, 1.0, feedback_only=True)   # un-looped model


@pytest.mark.parametrize("mode", ["hidden", "hq", "both"])
@pytest.mark.parametrize("n_loops", [2, 3, 4])
@pytest.mark.parametrize("amp", [False, True])
def test_frozen_backbone_gradient_reaches_feedback(mode, n_loops, amp):
    T, m, _, _ = _frozen_setup(mode)
    x, t, r, z = _inputs_t()
    ctx = _bf16() if amp else torch.autocast("cpu", enabled=False)
    with ctx:
        out = m(x, t, r, z, n_loops=n_loops)
    out.float().square().mean().backward()
    for k, p in m.named_parameters():
        if k.startswith(T.FEEDBACK_PREFIXES):
            assert grad_ok(p.grad), k
        else:
            assert p.grad is None, k


def test_frozen_one_pass_step_has_no_trainable_graph():
    """Why train_feedback_only requires loop_min_depth >= 2: a 1-pass call has nothing to backprop into."""
    T, m, _, _ = _frozen_setup("hidden")
    x, t, r, z = _inputs_t()
    out = m(x, t, r, z, n_loops=1)
    assert not out.requires_grad
    with pytest.raises(RuntimeError):
        out.square().mean().backward()


def _ddp_frozen_worker(rank, world, port, q):
    import os
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        T, m, _, _ = _frozen_setup("both")
        ddp = DDP(m, find_unused_parameters=True)
        opt = torch.optim.AdamW(T.optimizer_params(ddp.module, 1e-3, 1.0, feedback_only=True), lr=1e-3)
        sd0 = {k: v.clone() for k, v in m.state_dict().items()}
        x, t, r, z = _inputs_t(seed=20 + rank)
        for step in range(3):
            opt.zero_grad(set_to_none=True)
            ddp(x, t, r, z, n_loops=sample_n_loops(42, step, 4, 2)).square().mean().backward()
            torch.nn.utils.clip_grad_norm_(ddp.parameters(), 1.0)
            opt.step()
        frozen_same = all(torch.equal(v, sd0[k]) for k, v in m.state_dict().items()
                          if not k.startswith(T.FEEDBACK_PREFIXES))
        w = m.loop_fuse.weight.detach().clone()
        dist.all_reduce(w)
        q.put((rank, frozen_same, torch.allclose(w / world, m.loop_fuse.weight), not torch.equal(w / world, sd0["loop_fuse.weight"])))
    except Exception as e:  # noqa
        q.put((rank, "err", repr(e)[:300], None))
    finally:
        dist.destroy_process_group()


def test_ddp_train_feedback_only():
    import torch.multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_ddp_frozen_worker, args=(r, 2, 29514, q)) for r in range(2)]
    [p.start() for p in procs]
    [p.join(180) for p in procs]
    res = sorted(q.get(timeout=10) for _ in procs)
    assert all(r[1] is True and r[2] is True and r[3] is True for r in res), res


def test_frozen_configs_need_pretrained_override():
    import yaml
    T = _train_mod()
    for f in ("configs/looped/A_fb_rms_frozen.yml", "configs/looped/A_fb_hq_frozen.yml"):
        cfg = yaml.safe_load(open(f))
        for k, v in T.LOOPED_DEFAULTS.items():
            cfg.setdefault(k, v)
        assert cfg["train_feedback_only"] is True and cfg["loop_min_depth"] == 2 and cfg["loop"] is True
        with pytest.raises(ValueError, match="placeholder"):
            T.check_loop_config(SimpleNamespace(**cfg))
        cfg["pretrained_ckpt"] = "/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/x/clean_weights/ema_model.safetensors"
        T.check_loop_config(SimpleNamespace(**cfg))
    assert yaml.safe_load(open("configs/looped/A_fb_hq_frozen.yml"))["loop_feedback"] == "hq"
    rms = yaml.safe_load(open("configs/looped/A_fb_rms_frozen.yml"))
    assert rms.get("loop_feedback", "hidden") == "hidden" and rms["loop_state_norm"] == "rms"


# ---------------- T3: gradient through the last N passes (loop_grad_passes) ----------------

FB_MODES = [("hidden", "none"), ("hidden", "rms"), ("hq", "none"), ("both", "none")]


def _looped_n(mode, norm="none", n_grad=1, seed_fb=3):
    m0, _ = _models()
    m = LightningDiT(**KW, loop_fuse=True, loop_feedback=mode, loop_state_norm=norm, loop_grad_passes=n_grad)
    m.load_state_dict(m0.state_dict(), strict=False)
    if seed_fb is not None:
        torch.manual_seed(seed_fb)
        for k, p in m.named_parameters():
            if k.startswith(("loop_fuse.", "loop_embed.")):
                nn.init.normal_(p, std=0.05)
    return m


def _unrolled_reference(m, x, t, r, z, n_loops, n_grad):
    """Hand-written unrolled loop: passes before the last n_grad run without gradient on detached inputs;
    the last n_grad passes run with gradient and pass hidden state / head output on undetached."""
    x0 = m.x_embedder(x)
    c = m.t_embedder(t) + m.r_embedder(r) * (t - r).unsqueeze(-1)
    c0 = m.t_block(c)
    zz = m.mlp_ca(m.layer_norm(z[0]))
    first = n_loops - (n_loops if n_grad == "all" else min(n_grad, n_loops))
    z_t = x[:, -4:]
    h = u = None
    for k in range(n_loops):
        g = k >= first
        with torch.set_grad_enabled(g):
            xa, ca, za = (x0, c0, zz) if g else (x0.detach(), c0.detach(), zz.detach())
            a = xa
            if h is not None:
                if m.loop_fuse is not None:
                    a = a + m.loop_fuse(m._loop_state(h))
                if m.loop_embed is not None:
                    a = a + m.loop_embed(z_t - t.view(-1, 1, 1, 1) * u)
            for blk in m.blocks:
                a = blk(a, ca, za, m.feat_rope)
            h = a
            if k < n_loops - 1 and m.loop_embed is not None:
                u = m.unpatchify(m.final_layer(h, c if g else c.detach()))
                if not g:
                    u = u.detach()
    return m.unpatchify(m.final_layer(h, c))


def _all_grads(m, out):
    names = [n for n, _ in m.named_parameters()]
    return dict(zip(names, torch.autograd.grad(out.float().square().mean(), [m.get_parameter(n) for n in names],
                                               allow_unused=True)))


@pytest.mark.parametrize("mode,norm", FB_MODES)
@pytest.mark.parametrize("n_grad", [2, "all"])
@pytest.mark.parametrize("n_loops", [2, 3, 4])
def test_grad_passes_match_unrolled_reference(mode, norm, n_grad, n_loops):
    m = _looped_n(mode, norm, n_grad)
    x, t, r, z = _inputs_t()
    out = m(x, t, r, z, n_loops=n_loops)
    ref = _unrolled_reference(m, x, t, r, z, n_loops, n_grad)
    torch.testing.assert_close(out, ref, rtol=0, atol=1e-6)
    g, gr = _all_grads(m, out), _all_grads(m, ref)
    for n in g:
        assert (g[n] is None) == (gr[n] is None), n
        if g[n] is not None:
            torch.testing.assert_close(g[n], gr[n], rtol=1e-5, atol=1e-7, msg=n)
    # more than one pass really carries gradient: differs from the last-pass-only gradient
    if n_loops >= 2:
        g1 = _all_grads(m, _unrolled_reference(m, x, t, r, z, n_loops, 1))
        fb = [n for n in g if n.startswith(("loop_fuse.", "loop_embed.")) and n.endswith("weight")]
        assert any(not torch.allclose(g[n], g1[n]) for n in fb + ["blocks.1.mlp.w12.weight"])


LEGACY_REV = "423bdd1"   # reviewed implementation before loop_grad_passes (parent of 1f8aea1)


@pytest.fixture(scope="module")
def legacy_lightningdit(tmp_path_factory):
    """models/lightningdit.py as reviewed at LEGACY_REV, loaded as an independent module."""
    import importlib
    import shutil
    import subprocess
    import sys
    try:
        src = subprocess.run(["git", "show", f"{LEGACY_REV}:models/lightningdit.py"], capture_output=True,
                             text=True, check=True).stdout
    except Exception:
        pytest.skip(f"git revision {LEGACY_REV} not available")
    root = tmp_path_factory.mktemp("legacy")
    shutil.copytree("models", root / "legacy_models")
    (root / "legacy_models" / "lightningdit.py").write_text(src)
    sys.path.insert(0, str(root))
    try:
        mod = importlib.import_module("legacy_models.lightningdit")
    finally:
        sys.path.pop(0)
    assert "loop_grad_passes" not in src
    return mod


def _count_heads(m):
    calls = []
    m.final_layer.register_forward_pre_hook(lambda mod, inp: calls.append(1))
    return calls


@pytest.mark.parametrize("mode,norm", FB_MODES)
@pytest.mark.parametrize("n_loops", [1, 2, 3, 4])
@pytest.mark.parametrize("explicit", [False, True])
def test_grad_passes_one_matches_legacy_implementation(legacy_lightningdit, mode, norm, n_loops, explicit):
    """N = 1 (default, or passed explicitly) against the previously reviewed implementation: outputs and
    every parameter gradient in fp32 and bf16 (with and without return_passes), number of head
    evaluations, RNG state, and the bf16 gradient call after a prior no-grad use."""
    new = _looped_n(mode, norm, 1) if explicit else _looped_n(mode, norm)
    old = legacy_lightningdit.LightningDiT(**KW, loop_fuse=True, loop_feedback=mode, loop_state_norm=norm)
    old.load_state_dict(new.state_dict(), strict=True)
    heads = {"new": _count_heads(new), "old": _count_heads(old)}
    x, t, r, z = _inputs_t()
    x2, t2, r2, z2 = _inputs_t(seed=9)
    names = [n for n, _ in new.named_parameters()]

    def run(m, amp, rp, pre):
        ctx = _bf16() if amp else torch.autocast("cpu", enabled=False)
        rng0 = torch.get_rng_state()
        with ctx:
            if pre:
                with torch.no_grad():
                    m(x2, t2, r2, z2, n_loops=3)
            res = m(x, t, r, z, n_loops=n_loops, return_passes=rp)
        out = res[0] if rp else res
        assert torch.equal(torch.get_rng_state(), rng0)
        g = dict(zip(names, torch.autograd.grad(out.float().square().mean(), [m.get_parameter(n) for n in names],
                                                allow_unused=True)))
        return out, (res[1] if rp else None), g

    for amp, rp, pre in [(False, False, False), (True, False, False), (False, True, False), (True, True, False),
                         (True, False, True)]:
        for k in heads:
            heads[k].clear()
        o_new, p_new, g_new = run(new, amp, rp, pre)
        o_old, p_old, g_old = run(old, amp, rp, pre)
        assert torch.equal(o_new, o_old), (amp, rp, pre)
        assert len(heads["new"]) == len(heads["old"]), (amp, rp, pre, len(heads["new"]), len(heads["old"]))
        if rp:
            for key in ("hidden", "outputs"):
                assert all(torch.equal(a, b) for a, b in zip(p_new[key], p_old[key])), key
        for n in names:
            a, b = g_new[n], g_old[n]
            assert (a is None) == (b is None), (amp, rp, pre, n)
            if a is not None:
                assert torch.equal(a, b), (amp, rp, pre, n)


def test_loop_grad_passes_rejects_bool():
    T = _train_mod()
    for b in (True, False):
        with pytest.raises(AssertionError):
            LightningDiT(**KW, loop_fuse=True, loop_grad_passes=b)
        with pytest.raises(ValueError, match="loop_grad_passes"):
            T.check_loop_config(_cfg(loop=True, loop_grad_passes=b))
    for bad in (0, -2, 2.0, "some", None):
        with pytest.raises(ValueError):
            T.check_loop_config(_cfg(loop=True, loop_grad_passes=bad))
    with pytest.raises(ValueError):
        T.check_loop_config(_cfg(loop=False, loop_grad_passes=2))
    for ok in (1, 2, 7, "all"):
        T.check_loop_config(_cfg(loop=True, loop_grad_passes=ok))
    T.check_loop_config(_cfg(loop=False, loop_grad_passes=1))


@pytest.mark.parametrize("mode,norm", FB_MODES)
@pytest.mark.parametrize("n_grad", [2, "all"])
@pytest.mark.parametrize("n_loops", [2, 3, 4])
def test_grad_passes_bf16_match_uncached_autocast(mode, norm, n_grad, n_loops):
    """Under bf16 autocast the gradients match those computed with the autocast cache disabled (every use
    casts afresh, so no graph-less cast can be reused), are finite and non-zero, and point like fp32.
    Not bit-equal: with the cache, passes share one bf16 weight cast, so their gradient contributions are
    summed in bf16 before the fp32 cast; a lost pass would be an O(1) relative error, not O(1e-3)."""
    m = _looped_n(mode, norm, n_grad)
    x, t, r, z = _inputs_t()
    with _bf16():
        out = m(x, t, r, z, n_loops=n_loops)
    g = _all_grads(m, out)
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        out_nc = m(x, t, r, z, n_loops=n_loops)
    gnc = _all_grads(m, out_nc)
    assert torch.equal(out, out_nc)
    for n in g:
        assert (g[n] is None) == (gnc[n] is None), n
        if g[n] is not None and gnc[n].norm() > 0:
            rel = float((g[n] - gnc[n]).norm() / gnc[n].norm())
            assert rel < 0.02, (n, rel)
    check = PREFIX + CORE + [n for n in g if n.startswith(("loop_fuse.", "loop_embed."))]
    assert not _missing({n: g[n] for n in check})
    g32 = _all_grads(m, m(x, t, r, z, n_loops=n_loops))
    for n in CORE + [n for n in g if n.startswith(("loop_fuse.", "loop_embed.")) and n.endswith("weight")]:
        assert _cos(g[n], g32[n]) > 0.98, (n, _cos(g[n], g32[n]))


@pytest.mark.parametrize("mode", ["hidden", "hq", "both"])
@pytest.mark.parametrize("n_grad", [2, "all"])
def test_grad_passes_zero_init_equivalence(mode, n_grad):
    m0, _ = _models()
    m = _looped_n(mode, n_grad=n_grad, seed_fb=None)
    x, t, r, z = _inputs_t()
    with torch.no_grad():
        ref, ref_f = m0(x, t, r, z), m0.forward_flexible(x, t, r, z)
        for n in (1, 2, 3, 4):
            assert torch.equal(m(x, t, r, z, n_loops=n), ref)
            assert torch.equal(m.forward_flexible(x, t, r, z, n_loops=n), ref_f)
    out = m(x, t, r, z, n_loops=3)                     # with grad: same value too
    assert torch.equal(out.detach(), ref)


@pytest.mark.parametrize("n_grad,expect", [(1, [False, False, True]), (2, [False, True, True]),
                                           ("all", [True, True, True]), (5, [True, True, True])])
def test_grad_passes_grad_mode_per_pass_and_no_grad(n_grad, expect):
    m = _looped_n("both", n_grad=n_grad)
    seen = _record_block_grad_mode(m)
    x, t, r, z = _inputs_t()
    m(x, t, r, z, n_loops=3)
    assert seen == expect
    seen.clear()
    with torch.no_grad():
        out = m(x, t, r, z, n_loops=3)
    assert seen == [False] * 3 and not out.requires_grad
    _, passes = m(x, t, r, z, n_loops=3, return_passes=True)
    assert all(not v.requires_grad for v in passes["hidden"] + passes["outputs"])


def test_grad_passes_ctor_validation():
    for bad in (0, -1, "some", 2.0):
        with pytest.raises(AssertionError):
            LightningDiT(**KW, loop_fuse=True, loop_grad_passes=bad)
    with pytest.raises(AssertionError):
        LightningDiT(**KW, loop_grad_passes=2)          # not looped
    assert LightningDiT(**KW, loop_fuse=True, loop_grad_passes="all").loop_grad_passes == "all"


def _set_c_isolated_missing_n(mode, norm, n_loops, n_grad):
    m = _looped_n(mode, norm, n_grad, seed_fb=None)
    names = PREFIX + CORE + [n for n, _ in m.named_parameters() if n.startswith(("loop_fuse.", "loop_embed."))]
    terms = _set_c_terms(m, n_loops)
    bad = {}
    for term in ("A", "u", "v"):
        nm = [n for n in names if not (term == "v" and n.startswith("r_embedder"))]
        miss = _missing(_grads(terms[term], m, nm))
        if miss:
            bad[term] = miss
    return bad


@pytest.mark.parametrize("mode,norm", FB_MODES)
@pytest.mark.parametrize("n_loops", [2, 3, 4])
def test_grad_passes_two_set_c_each_term_trains_every_module(mode, norm, n_loops):
    bad = _set_c_isolated_missing_n(mode, norm, n_loops, 2)
    assert not bad, bad


@pytest.mark.parametrize("mode,norm", FB_MODES)
@pytest.mark.parametrize("n_loops", [1, 2, 3, 4])
@pytest.mark.parametrize("pre", [1, 3])
def test_grad_passes_two_call_is_self_contained(mode, norm, n_loops, pre):
    m = _looped_n(mode, norm, 2)
    x, t, r, z = _inputs_t()
    x2, t2, r2, z2 = _inputs_t(seed=9)
    names = [n for n, _ in m.named_parameters()]

    def run(pre_n):
        with _bf16():
            if pre_n is not None:
                with torch.no_grad():
                    m(x2, t2, r2, z2, n_loops=pre_n)
            out = m(x, t, r, z, n_loops=n_loops)
        return _grads(out.float().square().mean(), m, names)
    alone, after = run(None), run(pre)
    for n in names:
        assert (alone[n] is None) == (after[n] is None), n
        if alone[n] is not None:
            assert torch.equal(alone[n], after[n]), n


@pytest.mark.parametrize("loss_set", ["A", "B", "C"])
@pytest.mark.parametrize("n_grad", [2, "all"])
def test_grad_passes_loss_sets_run(loss_set, n_grad):
    m = _looped_n("both", n_grad=n_grad)
    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
    vosr = _vosr()
    dec, lpips_fn = _decoder_and_lpips()
    lq, hq, z = torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8), [torch.randn(2, 16, 32)]
    gt = torch.rand(2, 3, 16, 16) * 2 - 1
    with _bf16():
        if loss_set == "A":
            loss, _ = vosr.loss_recon_onestep(m, lq, z, gt, lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=4)
        elif loss_set == "B":
            loss, _ = vosr.loss_fm_distill_rcgm_improved(m, lq, hq, z, model_tea=tea, n_loops=4)
        else:
            loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=4)
    loss.float().backward()
    assert torch.isfinite(loss)
    for n in ["loop_fuse.weight", "loop_fuse.bias", "loop_embed.proj.weight", "loop_embed.proj.bias"] + PREFIX[:1] + CORE:
        assert grad_ok(m.get_parameter(n).grad), n


@pytest.mark.parametrize("mode,norm", FB_MODES)
@pytest.mark.parametrize("n_loops", [3, 4])
def test_grad_passes_bf16_extra_pass_contribution_kept(mode, norm, n_loops):
    """The extra gradient that N = 2 adds over N = 1 (the earlier gradient-carrying pass) survives bf16
    autocast: it matches the cache-disabled computation (relative error ~0.005-0.2 from bf16 summation).
    If the cache clear sat before the last pass instead of the first gradient pass, this part would be
    lost entirely (relative error 1.0)."""
    deltas = {}
    for cache in (True, False):
        gs = {}
        for ng in (2, 1):
            m = _looped_n(mode, norm, ng)
            x, t, r, z = _inputs_t()
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=cache):
                o = m(x, t, r, z, n_loops=n_loops)
            gs[ng] = _all_grads(m, o)
        deltas[cache] = {n: gs[2][n] - gs[1][n] for n in ["blocks.0.attn.qkv.weight", "blocks.1.mlp.w12.weight",
                                                          "final_layer.linear.weight"]}
    for n, du in deltas[False].items():
        dc = deltas[True][n]
        if du.norm() == 0:
            assert dc.norm() == 0, n
            continue
        rel = float((dc - du).norm() / du.norm())
        assert rel < 0.5, (n, rel)


_COMPILED_SET_C_N2_PROBE = r'''
import sys, torch
sys.path[:0] = ["tests", "."]
import test_looped as T
torch.cuda.get_rng_state = lambda *a, **k: None
torch.cuda.set_rng_state = lambda *a, **k: None
bad = {}
for mode, norm in T.FB_MODES:
    for n_loops in (2, 3, 4):
        b = T._set_c_isolated_missing_n(mode, norm, n_loops, 2)
        if b:
            bad[(mode, norm, n_loops)] = b
print("BAD", bad)
sys.exit(1 if bad else 0)
'''


def test_grad_passes_two_set_c_with_torch_compile_cpu(tmp_path):
    import os
    import shutil
    import subprocess
    import sys
    if shutil.which("g++") is None:
        pytest.skip("no C++ compiler for the inductor CPU backend")
    env = {k: v for k, v in os.environ.items() if k != "TORCHDYNAMO_DISABLE"}
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    p = subprocess.run([sys.executable, "-c", _COMPILED_SET_C_N2_PROBE], env=env, capture_output=True, text=True,
                       timeout=2400)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]


def test_bp2_config():
    import yaml
    T = _train_mod()
    cfg = yaml.safe_load(open("configs/looped/A_loop_rms_bp2.yml"))
    base = yaml.safe_load(open("configs/looped/A_loop_rms.yml"))
    assert cfg["loop_grad_passes"] == 2 and cfg["loop_state_norm"] == "rms" and cfg["loop"] is True
    assert cfg["train_batch_size"] * cfg["gradient_accumulation_steps"] == 32
    assert cfg["train_batch_size"] * 2 == base["train_batch_size"]
    assert T.LOOPED_DEFAULTS["loop_grad_passes"] == 1
    for k in set(base) - {"train_batch_size", "gradient_accumulation_steps", "output_dir"}:
        assert cfg[k] == base[k], k


# ---------------- BP-01: return_passes diagnostics must not break gradients (eager bf16) ----------------

@pytest.mark.parametrize("mode,norm", FB_MODES)
@pytest.mark.parametrize("n_grad", [1, 2, "all"])
@pytest.mark.parametrize("n_loops", [2, 3, 4])
def test_return_passes_keeps_gradients_bf16(mode, norm, n_grad, n_loops):
    """A gradient call with return_passes=True under bf16 autocast (eager) gives every head, block, prefix
    and feedback parameter a finite non-zero gradient equal to the same call without return_passes."""
    m = _looped_n(mode, norm, n_grad)
    x, t, r, z = _inputs_t()
    names = [n for n, _ in m.named_parameters()]
    grads = {}
    for rp in (False, True):
        with _bf16():
            res = m(x, t, r, z, n_loops=n_loops, return_passes=rp)
        out = res[0] if rp else res
        grads[rp] = _grads(out.float().square().mean(), m, names)
        if rp:
            assert len(res[1]["outputs"]) == n_loops and all(not v.requires_grad for v in res[1]["outputs"])
    heads = [n for n in names if n.startswith("final_layer.")]
    must = heads + PREFIX + CORE + [n for n in names if n.startswith(("loop_fuse.", "loop_embed."))]
    for n in must:
        assert grad_ok(grads[True][n]), n
    for n in names:
        a, b = grads[False][n], grads[True][n]
        assert (a is None) == (b is None), n
        if a is not None:
            assert torch.equal(a, b), n
