"""GPU check (not collected by pytest): a looped student (loop_feedback hidden / hq / both) loaded from the
released VOSR_0.5B_os checkpoint (feedback modules stay zero) reproduces the un-looped model exactly for
n_loops in {1,2,4,8}, through forward and forward_flexible, fp32 and bf16 autocast. Exits non-zero on failure.
Run from the VOSR dir: PYTHONPATH=. python tests/gpu_zero_fuse_equiv.py"""
import sys

import torch
import yaml
from argparse import Namespace
from safetensors.torch import load_file
from models.lightningdit import LightningDiT

args = Namespace(**yaml.safe_load(open('configs/looped/B_loop.yml')))
sd = load_file(args.pretrained_ckpt)


FEEDBACK_KEYS = {'hidden': ['loop_fuse.bias', 'loop_fuse.weight'],
                 'hq': ['loop_embed.proj.bias', 'loop_embed.proj.weight'],
                 'both': ['loop_embed.proj.bias', 'loop_embed.proj.weight', 'loop_fuse.bias', 'loop_fuse.weight']}


def build(loop_fuse, loop_feedback='hidden'):
    m = LightningDiT(input_size=args.resolution // 8, patch_size=args.patch_size, in_channels=8, out_channels=4,
                     hidden_size=args.dim, depth=args.depth, num_heads=args.num_heads, mlp_ratio=args.mlp_ratio,
                     z_dims=args.enc_dim, encdim_ratio=args.encdim_ratio, auxiliary_time_cond=True,
                     use_qknorm=args.use_qknorm, use_swiglu=args.use_swiglu, use_rope=args.use_rope,
                     use_rmsnorm=args.use_rmsnorm, wo_shift=args.wo_shift,
                     num_fused_layers=len(args.layer_dinov2b_list), loop_fuse=loop_fuse, loop_feedback=loop_feedback)
    msg = m.load_state_dict(sd, strict=False)
    print(f'loop_fuse={loop_fuse} loop_feedback={loop_feedback}: missing={msg.missing_keys} unexpected={msg.unexpected_keys}')
    expected = FEEDBACK_KEYS[loop_feedback] if loop_fuse else []
    if sorted(msg.missing_keys) != expected or msg.unexpected_keys:
        sys.exit(f'FAIL load keys: missing={msg.missing_keys} unexpected={msg.unexpected_keys}')
    return m.cuda().eval()


m0 = build(False)
g = torch.Generator(device='cuda').manual_seed(0)
B = 2
x = torch.randn(B, 8, 64, 64, device='cuda', generator=g)
z = [torch.randn(B, 1024, 768, device='cuda', generator=g)]
t = torch.tensor([1.0, 0.5], device='cuda')   # per-sample t (exercises the hq feedback's z_t - t*u)
r = torch.tensor([0.0, 0.25], device='cuda')
failures = []
for mode in ('hidden', 'hq', 'both'):
    m1 = build(True, mode)
    with torch.no_grad():
        for dtype_name, ctx in [('fp32', torch.autocast('cuda', enabled=False)),
                                ('bf16-autocast', torch.autocast('cuda', dtype=torch.bfloat16))]:
            with ctx:
                ref = m0(x, t, r, z).float()
                ref_flex = m0.forward_flexible(x, t, r, z).float()
                for n in (1, 2, 4, 8):
                    d = (m1(x, t, r, z, n_loops=n).float() - ref).abs().max().item()
                    df = (m1.forward_flexible(x, t, r, z, n_loops=n).float() - ref_flex).abs().max().item()
                    print(f'{mode} {dtype_name} n_loops={n}: max|diff| forward={d:.3e} forward_flexible={df:.3e} (|ref| max {ref.abs().max().item():.3f})')
                    failures += [f'{mode} {dtype_name} n_loops={n} {name} max|diff|={v:.3e}'
                                 for name, v in (('forward', d), ('forward_flexible', df)) if v != 0]
    del m1
    torch.cuda.empty_cache()
if failures:
    sys.exit('FAIL zero-fuse equivalence (exact equality expected):\n' + '\n'.join(failures))
print('PASS: zero-fuse equivalence exact for every mode, n_loops, both forward paths, fp32 and bf16')
