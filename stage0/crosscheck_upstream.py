"""Cross-check looped_eval's pipeline against PNGs written by the unmodified released script.

The released script seeds torch (manual_seed(seed)) once and draws torch.randn_like(lq_latent)
on CUDA for each image in sorted order; no other CUDA random draw happens in between (VAE uses
posterior mode, the model has no dropout). This script replays those draws, feeds them to
looped_eval as the noise, and compares the resulting uint8 images with the released PNGs.

  python stage0/crosscheck_upstream.py --lq_dir DIR --upstream_dir DIR --scale 4 --seed 42 \
      --color_fix wavelet
Exits 0 only if at least one image was compared and every image is bit-identical (max|diff| == 0).
"""
import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from looped_eval.pipeline import Pipeline, resolve_checkpoint, to_uint8, color_fix  # noqa: E402
from looped_eval.data import IMG_EXTENSIONS  # noqa: E402


def image_diff(mine, up):
    """(max, mean, fraction of differing values) of |mine - up| for two uint8 HxWx3 arrays."""
    assert mine.shape == up.shape, (mine.shape, up.shape)
    d = np.abs(mine.astype(np.int16) - up.astype(np.int16))
    return int(d.max()), float(d.mean()), float((d > 0).mean())


def verdict(max_diffs):
    """Pass only if something was compared and every image matched exactly."""
    return len(max_diffs) > 0 and all(m == 0 for m in max_diffs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', default='preset/ckpts/VOSR_0.5B_os')
    p.add_argument('--lq_dir', required=True)
    p.add_argument('--upstream_dir', required=True)
    p.add_argument('--scale', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--color_fix', required=True, choices=['wavelet', 'adain', 'nofix'],
                   help='must equal the --align_method the upstream PNGs were made with')
    p.add_argument('--batch_size', type=int, default=1)
    a = p.parse_args()
    w, j, _ = resolve_checkpoint(a.ckpt)
    pipe = Pipeline(w, j, 'cuda')
    files = [f for f in sorted(os.listdir(a.lq_dir)) if os.path.splitext(f)[1].lower() in IMG_EXTENSIONS]
    if not files:
        sys.exit(f'no images in {a.lq_dir}')
    inputs = pipe.load_inputs([os.path.join(a.lq_dir, f) for f in files], a.scale)
    lat = [pipe.encode([im])[0] for im in inputs]
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    noises = [torch.randn_like(x) for x in lat]  # same order and device as the released loop
    max_diffs = []
    for b0 in range(0, len(files), a.batch_size):
        sl = slice(b0, b0 + a.batch_size)
        lq_latent, z_fea = pipe.encode(inputs[sl])
        z, _ = pipe.sample(lq_latent, z_fea, torch.cat(noises[sl]), 1, 1)
        outs = to_uint8(pipe.decode(z))
        for f, inp, o in zip(files[sl], inputs[sl], outs):
            mine = color_fix(o, inp, a.color_fix)
            up = np.asarray(Image.open(os.path.join(a.upstream_dir, os.path.splitext(f)[0] + '.png')).convert('RGB'))
            mx, mn, frac = image_diff(mine, up)
            max_diffs.append(mx)
            print(f'{f}: max|diff|={mx} mean|diff|={mn:.5f} frac_px_diff={frac:.5f}', flush=True)
    ok = verdict(max_diffs)
    print(f'CROSSCHECK {"PASS" if ok else "FAIL"}: {len(max_diffs)} images, worst max|diff|={max(max_diffs)}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
