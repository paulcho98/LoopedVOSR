"""GPU check for FB-01 (not collected by pytest; run first when GPUs return). Also covers the un-looped
control (n_loops = 1) through the same loss terms.

The released VOSR_0.5B_os student, looped in each feedback mode, trained through the REAL loss functions
of sets A, B and C (vosr.py, the same call order as train_vosr_distill.py) inside one bf16 autocast context
per loss call, with the model's torch.compile ON (do not set TORCHDYNAMO_DISABLE), at n_loops 2, 3, 4.
Each loss term is isolated (A: reconstruction; B/C: velocity v and RCGM consistency u) with
torch.autograd.grad, and must give a non-zero gradient to every prefix module (x_embedder, t_embedder,
r_embedder, t_block, mlp_ca), a mid-stack block, the head and every feedback parameter (weights and
biases). r_embedder is exempt for the velocity term (r = t there, so r_embedder(r) * (t - r) == 0).
Exits non-zero on any missing gradient. Inputs are random (latents, DINO features, ground-truth pixels).

Run from the VOSR dir:
  PYTHONPATH=. TORCH_HOME=$PWD/preset/ckpts/torch_cache CUDA_VISIBLE_DEVICES=<one free GPU> \
      python tests/gpu_feedback_grad_check.py
"""
import os
import sys
from types import SimpleNamespace

import torch
import yaml
from argparse import Namespace
from safetensors.torch import load_file

torch.hub.set_dir('preset/ckpts/torch_cache')
import pyiqa  # noqa: E402
from models.lightningdit import LightningDiT  # noqa: E402
from models.light_decoder import LightDecoder  # noqa: E402
from vosr import VOSR  # noqa: E402

assert os.environ.get('TORCHDYNAMO_DISABLE', '0') in ('', '0'), 'run with torch.compile enabled'
dev = torch.device('cuda')
args = Namespace(**yaml.safe_load(open('configs/looped/C_loop.yml')))

PREFIX = ['x_embedder.proj.weight', 'x_embedder.proj.bias', 't_embedder.mlp.0.weight', 't_embedder.mlp.2.weight',
          'r_embedder.mlp.0.weight', 'r_embedder.mlp.2.weight', 't_block.1.weight', 'mlp_ca.fc1.weight',
          'mlp_ca.fc2.weight']
CORE = ['blocks.14.attn.qkv.weight', 'blocks.14.mlp.w12.weight', 'final_layer.linear.weight']


def build(aux, ckpt, **loop_kw):
    m = LightningDiT(input_size=args.resolution // 8, patch_size=args.patch_size, in_channels=8, out_channels=4,
                     hidden_size=args.dim, depth=args.depth, num_heads=args.num_heads, mlp_ratio=args.mlp_ratio,
                     z_dims=args.enc_dim, encdim_ratio=args.encdim_ratio, auxiliary_time_cond=aux,
                     use_qknorm=args.use_qknorm, use_swiglu=args.use_swiglu, use_rope=args.use_rope,
                     use_rmsnorm=args.use_rmsnorm, wo_shift=args.wo_shift,
                     num_fused_layers=len(args.layer_dinov2b_list), **loop_kw)
    m.load_state_dict(load_file(ckpt), strict=False)
    return m.to(dev)


tea = build(False, args.teacher_ckpt).eval().requires_grad_(False)
lw = torch.load(args.lwdecoder_path, map_location='cpu')
dec = LightDecoder(in_channels=lw['config']['in_channels'], out_channels=lw['config']['out_channels'],
                   block_out_channels=tuple(lw['config']['block_out_channels']),
                   layers_per_block=lw['config']['layers_per_block'])
dec.load_state_dict(lw['model_state_dict'])
dec = dec.to(dev).eval().requires_grad_(False)
decode_fn = lambda zl: dec(zl / 0.18215)  # SD2 VAE scaling factor
lpips_fn = pyiqa.create_metric('lpips-vgg', device=dev, as_loss=True).eval().requires_grad_(False)
vosr = VOSR(u_weight=args.u_weight, time_dist=args.time_dist, cfg_ratio=args.cfg_ratio, cfg_scale=args.cfg_scale,
            interp_type=args.interp_type, a=args.a, b=args.b, accelerator=SimpleNamespace(device=dev),
            t_start=args.t_start, t_end=args.t_end, args=args)

g = torch.Generator(device=dev).manual_seed(0)
B = 2
lq = torch.randn(B, 4, 64, 64, device=dev, generator=g)
hq = torch.randn(B, 4, 64, 64, device=dev, generator=g)
z = [torch.randn(B, 1024, 768, device=dev, generator=g)]
gt = torch.rand(B, 3, 512, 512, device=dev, generator=g) * 2 - 1

cap = {}
orig_a, orig_u = vosr.loss_recon_onestep, vosr._rcgm_consistency


def cap_a(*a, **k):
    out = orig_a(*a, **k)
    cap['A'] = out[0]
    return out


def cap_u(*a, **k):
    cap['u'] = orig_u(*a, **k)
    return cap['u']


vosr.loss_recon_onestep, vosr._rcgm_consistency = cap_a, cap_u


def terms_for(loss_set, m, n_loops):
    cap.clear()
    with torch.autocast('cuda', dtype=torch.bfloat16):  # one context per micro-batch, as accelerator.autocast()
        if loss_set == 'A':
            vosr.loss_recon_onestep(m, lq, z, gt, decode_fn, lpips_fn, n_loops=n_loops)
            return {'A': cap['A']}
        if loss_set == 'B':
            loss, _ = vosr.loss_fm_distill_rcgm_improved(m, lq, hq, z, model_tea=tea, n_loops=n_loops)
            return {'u': cap['u'], 'v': loss - args.u_weight * cap['u']}
        loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, decode_fn, lpips_fn, n_loops=n_loops,
                                     lambda_recon=args.lambda_recon)
        loss_b = loss - args.lambda_recon * cap['A']
        return {'A': cap['A'], 'u': cap['u'], 'v': loss_b - args.u_weight * cap['u']}


def grad_ok(g):
    """Present: not None, every value finite, not all zero (a NaN or inf gradient fails)."""
    return g is not None and bool(torch.isfinite(g).all()) and g.abs().sum().item() > 0


def check(m, label, n_loops_list, extra_names):
    out = []
    for loss_set in ('A', 'B', 'C'):
        for n_loops in n_loops_list:
            terms = terms_for(loss_set, m, n_loops)
            for term, val in terms.items():
                names = [n for n in PREFIX + CORE + extra_names if not (term == 'v' and n.startswith('r_embedder'))]
                gs = torch.autograd.grad(val.float(), [m.get_parameter(n) for n in names], retain_graph=True,
                                         allow_unused=True)
                miss = [n for n, gr in zip(names, gs) if not grad_ok(gr)]
                print(f'{label} set {loss_set} n_loops={n_loops} term {term}: '
                      f'{"OK" if not miss else "MISSING/NON-FINITE " + str(miss)}', flush=True)
                out += [(label, loss_set, n_loops, term, n) for n in miss]
                del gs
            del terms, val  # `val` would otherwise keep this case's graph alive during the next case (OOM)
            torch.cuda.empty_cache()
    return out


bad = []
# Un-looped control (never clears the autocast cache, by design): n_loops = 1 only.
m = build(True, args.pretrained_ckpt).train()
bad += check(m, 'control', (1,), [])
del m
torch.cuda.empty_cache()
for mode, norm in [('hidden', 'none'), ('hidden', 'rms'), ('hq', 'none'), ('both', 'none')]:
    m = build(True, args.pretrained_ckpt, loop_fuse=True, loop_feedback=mode, loop_state_norm=norm).train()
    fb = [n for n, _ in m.named_parameters() if n.startswith(('loop_fuse.', 'loop_embed.'))]
    bad += check(m, f'{mode}/{norm}', (2, 3, 4), fb)
    del m
    torch.cuda.empty_cache()
if bad:
    sys.exit(f'FAIL: {len(bad)} missing/zero/non-finite gradients, e.g. {bad[:10]}')
print('PASS: every term of sets A/B/C gives finite non-zero gradients to every prefix module, the mid block and '
      'the head (control, n_loops 1) and also to all feedback parameters (looped, every mode, n_loops 2-4), '
      'under bf16 autocast + torch.compile')
