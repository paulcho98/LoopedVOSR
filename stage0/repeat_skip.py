"""Stage 0 item 4: repeat or skip a block span of the released student with no training.

Variants of the block order (default span 8..19 inclusive):
  normal: 0..27      repeat: 0..19, 8..19, 20..27      skip: 0..7, 20..27
For each variant: latent change vs normal (||z - z_normal|| / ||z_normal||), latent distance to the
ground-truth HQ latent, and decoded metrics vs HQ after the colour fix (PSNR/SSIM Y and RGB,
LPIPS, DISTS, MUSIQ).

  CUDA_VISIBLE_DEVICES=6 python stage0/repeat_skip.py --out /mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/repeat_skip.json
"""
import numpy as np
import torch

from common import (base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs, prelude,
                    head, rel, hq_latent, load_hq_u8, to_uint8, color_fix, write_json)

METRICS = ['psnr_y', 'psnr_rgb', 'ssim_y', 'ssim_rgb', 'lpips', 'dists', 'musiq']


def orders(depth, lo, hi):
    span = list(range(lo, hi + 1))
    return {
        'normal': list(range(depth)),
        'repeat': list(range(hi + 1)) + span + list(range(hi + 1, depth)),
        'skip': list(range(lo)) + list(range(hi + 1, depth)),
    }


def main():
    p = base_parser('/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/repeat_skip.json')
    p.add_argument('--span', type=int, nargs=2, default=[8, 19])
    a = p.parse_args()
    w, j, tag = resolve_checkpoint(a.ckpt)
    pipe = Pipeline(w, j, a.device)
    from looped_eval.metrics import Metrics
    metrics = Metrics(METRICS, a.device)
    m = pipe.model
    ords = orders(len(m.blocks), *a.span)
    acc = {}
    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
        inputs, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
        B = lq_latent.shape[0]
        t, rr = torch.ones(B, device=a.device), torch.zeros(B, device=a.device)
        hq = load_hq_u8([q[2] for q in batch])
        with torch.no_grad():
            x0, c0, c, z = prelude(m, torch.cat([lq_latent, noise], 1), t, rr, z_fea)
            zgt = hq_latent(pipe, [q[2] for q in batch])
            est = {}
            for name, order in ords.items():
                x = x0
                for i in order:
                    x = m.blocks[i](x, c0, z, m.feat_rope)
                est[name] = noise - head(m, x, c)
        for name, e in est.items():
            r = acc.setdefault(ds, {}).setdefault(name, {'rel_to_normal': [], 'rel_to_gt': [],
                                                          **{k: [] for k in METRICS}})
            r['rel_to_normal'].append(rel(e, est['normal']))
            r['rel_to_gt'].append(rel(e, zgt))
            outs = to_uint8(pipe.decode(e))
            fixed = [color_fix(o, inp, a.color_fix) for o, inp in zip(outs, inputs)]
            s = metrics(fixed, hq)
            for k in METRICS:
                r[k].extend(s[k])
        print(ds, idx[-1] + 1, flush=True)
    out = {'tag': tag, 'seed': a.seed, 'color_fix': a.color_fix, 'data': a.data, 'span': a.span,
           'orders': ords, 'per_dataset': {
               ds: {name: {k: float(np.mean(np.concatenate(v) if k.startswith('rel') else v))
                           for k, v in r.items()} for name, r in d.items()}
               for ds, d in acc.items()}}
    write_json(a.out, out)


if __name__ == '__main__':
    main()
