"""Stage 0 item 1 follow-up: which released-pipeline choice could explain a reproduction gap?

Runs the released student (seed 0, one step) under pipeline variants and reports PSNR/SSIM
(Y ycbcr and RGB), LPIPS, DISTS, MUSIQ per variant and colour fix:
  base          released path (posterior mode, light decoder)
  stock_decoder SD2 VAE decoder instead of the light decoder
  post_sample   VAE posterior .sample() instead of .mode() (CPU generator, seed 0 + image index)

  CUDA_VISIBLE_DEVICES=6 python stage0/repro_variants.py --data realsr screensr
"""
import numpy as np
import torch

from common import (base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs,
                    load_hq_u8, to_uint8, color_fix, write_json)
from looped_eval.noise import image_noise

METRICS = ['psnr_y', 'psnr_rgb', 'ssim_y', 'ssim_rgb', 'lpips', 'dists', 'musiq']
FIXES = ['wavelet', 'adain', 'nofix']


@torch.no_grad()
def encode_sample(pipe, inputs, idx):
    from torchvision import transforms
    lq = torch.stack([transforms.ToTensor()(im) for im in inputs]).to(pipe.device) * 2.0 - 1.0
    post = pipe.vae.encode(lq).latent_dist
    eps = torch.stack([image_noise(10_000 + 0, i, post.mean.shape[1:]) for i in idx]).to(pipe.device)
    return (post.mean + post.std * eps) * pipe.vae.config.scaling_factor


def main():
    p = base_parser('/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/repro_variants.json')
    p.set_defaults(data=['realsr', 'screensr'])
    a = p.parse_args()
    w, j, tag = resolve_checkpoint(a.ckpt)
    pipe = Pipeline(w, j, a.device)
    from looped_eval.metrics import Metrics
    metrics = Metrics(METRICS, a.device)
    sf = pipe.vae.config.scaling_factor
    acc = {}
    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
        inputs, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
        hq = load_hq_u8([q[2] for q in batch])
        with torch.no_grad():
            z, _ = pipe.sample(lq_latent, z_fea, noise, 1, 1)
            zs, _ = pipe.sample(encode_sample(pipe, inputs, idx), z_fea, noise, 1, 1)
            px = {'base': pipe.decode(z),
                  'stock_decoder': pipe.vae.decode(z / sf).sample.clamp(-1, 1),
                  'post_sample': pipe.decode(zs)}
        for var, x in px.items():
            outs = to_uint8(x)
            for cf in FIXES:
                fixed = [color_fix(o, inp, cf) for o, inp in zip(outs, inputs)]
                s = metrics(fixed, hq)
                r = acc.setdefault(ds, {}).setdefault(f'{var}/{cf}', {k: [] for k in METRICS})
                for k in METRICS:
                    r[k].extend(s[k])
        print(ds, idx[-1] + 1, flush=True)
    out = {'tag': tag, 'seed': a.seed, 'per_dataset': {
        ds: {v: {k: float(np.mean(x)) for k, x in r.items()} for v, r in d.items()} for ds, d in acc.items()}}
    write_json(a.out, out)


if __name__ == '__main__':
    main()
