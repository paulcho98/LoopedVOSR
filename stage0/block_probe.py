"""Stage 0 item 3: block probe of the released one-step student (no training).

For each of the `depth` blocks, apply final_layer + unpatchify to the hidden state after that block,
form the HQ latent estimate z_hat_i = noise - u_i (one step, t=1 -> r=0), and report per block:
  rel_to_final_i = ||z_hat_i - z_hat_final|| / ||z_hat_final||
  rel_to_gt_i    = ||z_hat_i - z_gt|| / ||z_gt||     (z_gt = VAE posterior-mode latent of HQ)
and, for the first --decode_n images of each dataset, decoded PSNR(Y, ycbcr)/LPIPS vs HQ after
the colour fix. The last block's estimate is checked against the shared sampler's output.

  CUDA_VISIBLE_DEVICES=6 python stage0/block_probe.py --out /mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/block_probe.json
"""
import numpy as np
import torch

from common import (base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs, prelude,
                    head, rel, hq_latent, load_hq_u8, to_uint8, color_fix, write_json)


def main():
    p = base_parser('/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/block_probe.json')
    p.add_argument('--decode_n', type=int, default=16)
    a = p.parse_args()
    w, j, tag = resolve_checkpoint(a.ckpt)
    pipe = Pipeline(w, j, a.device)
    from looped_eval.metrics import Metrics
    metrics = Metrics(['psnr_y', 'lpips'], a.device)
    m = pipe.model
    acc = {}
    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
        r = acc.setdefault(ds, {'to_final': [], 'to_gt': [], 'dec_psnr_y': [], 'dec_lpips': [],
                                'final_vs_sampler_max_abs': 0.0})
        inputs, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
        B = lq_latent.shape[0]
        t, rr = torch.ones(B, device=a.device), torch.zeros(B, device=a.device)
        with torch.no_grad():
            x0, c0, c, z = prelude(m, torch.cat([lq_latent, noise], 1), t, rr, z_fea)
            x, est = x0, []
            for blk in m.blocks:
                x = blk(x, c0, z, m.feat_rope)
                est.append(noise - head(m, x, c))
            ref, _ = pipe.sample(lq_latent, z_fea, noise, 1, 1)
            zgt = hq_latent(pipe, [q[2] for q in batch])
        r['final_vs_sampler_max_abs'] = max(r['final_vs_sampler_max_abs'],
                                            float((est[-1] - ref).abs().max()))
        r['to_final'].append(np.stack([rel(e, est[-1]) for e in est], 1))  # (B, depth)
        r['to_gt'].append(np.stack([rel(e, zgt) for e in est], 1))
        dec = [k for k, i in enumerate(idx) if i < a.decode_n]
        if dec:
            hq = load_hq_u8([batch[k][2] for k in dec])
            ps, lp = [], []
            for e in est:
                outs = to_uint8(pipe.decode(e[dec]))
                fixed = [color_fix(o, inputs[k], a.color_fix) for o, k in zip(outs, dec)]
                s = metrics(fixed, hq)
                ps.append(s['psnr_y'])
                lp.append(s['lpips'])
            r['dec_psnr_y'].append(np.array(ps).T)  # (n_dec, depth)
            r['dec_lpips'].append(np.array(lp).T)
        print(ds, idx[-1] + 1, flush=True)
    out = {'tag': tag, 'seed': a.seed, 'color_fix': a.color_fix, 'data': a.data, 'per_dataset': {}}
    for ds, r in acc.items():
        out['per_dataset'][ds] = {
            'n_images': int(sum(x.shape[0] for x in r['to_final'])),
            'final_vs_sampler_max_abs': r['final_vs_sampler_max_abs'],
            'rel_to_final_per_block': np.concatenate(r['to_final']).mean(0).tolist(),
            'rel_to_gt_per_block': np.concatenate(r['to_gt']).mean(0).tolist(),
            'decoded_n': int(sum(x.shape[0] for x in r['dec_psnr_y'])),
            'decoded_psnr_y_per_block': np.concatenate(r['dec_psnr_y']).mean(0).tolist(),
            'decoded_lpips_per_block': np.concatenate(r['dec_lpips']).mean(0).tolist(),
        }
    write_json(a.out, out)


if __name__ == '__main__':
    main()
