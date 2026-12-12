"""Shared helpers for the stage 0 diagnostics (no training).

Data: by default the first 200 pairs of satext_lv2 plus all of realsr, seed 0, with the same
per-image noise as eval_looped.py. Every script writes one JSON to --out.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from looped_eval.pipeline import Pipeline, resolve_checkpoint, to_uint8, color_fix  # noqa: E402,F401
from looped_eval.data import dataset_pairs  # noqa: E402
from looped_eval.noise import batch_noise  # noqa: E402

DEFAULT_DATA = ['satext_lv2:200', 'realsr']


def base_parser(out_default):
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', default='preset/ckpts/VOSR_0.5B_os')
    p.add_argument('--data', nargs='+', default=DEFAULT_DATA, help='name or name:first_n')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--color_fix', default='adain')  # locked protocol
    p.add_argument('--device', default='cuda')
    p.add_argument('--out', default=out_default)
    return p


def iter_data(specs, batch_size):
    """Yields (dataset, indices, pairs_batch, scale)."""
    for spec in specs:
        name, _, n = spec.partition(':')
        pairs, scale = dataset_pairs(name)
        if n:
            pairs = pairs[:int(n)]
        for b0 in range(0, len(pairs), batch_size):
            batch = pairs[b0:b0 + batch_size]
            yield name, list(range(b0, b0 + len(batch))), batch, scale


@torch.no_grad()
def hq_latent(pipe, hq_paths):
    """Ground-truth latent: HQ image through the same VAE encode (posterior mode, scaled)."""
    from looped_eval.pipeline import encode_dispatch
    from torchvision import transforms
    hq = torch.stack([transforms.ToTensor()(Image.open(p).convert('RGB')) for p in hq_paths])
    hq = hq.to(pipe.device) * 2.0 - 1.0
    return encode_dispatch(pipe.vae, hq, pipe.args, pipe.device)[0]


def load_hq_u8(paths):
    return [np.asarray(Image.open(p).convert('RGB')) for p in paths]


@torch.no_grad()
def prelude(model, x, t, r, z):
    """Everything forward_flexible does before the block stack (512x512 input -> stored RoPE)."""
    assert x.shape[-1] // model.patch_size == model.x_embedder.img_size[0] // model.patch_size
    x0 = model.x_embedder(x)
    te = model.t_embedder(t)
    re = model.r_embedder(r) * (t - r).unsqueeze(-1) if model.r_embedder is not None else 0
    c = te + re
    c0 = model.t_block(c)
    if model.z_dims is not None and z is not None:
        z = model.mlp_ca(model.layer_norm(z[0]))
    return x0, c0, c, z


@torch.no_grad()
def head(model, h, c):
    return model.unpatchify(model.final_layer(h, c))


def rel(a, b):
    """Per-sample ||a - b|| / ||b||."""
    a, b = a.float().flatten(1), b.float().flatten(1)
    return ((a - b).norm(dim=1) / b.norm(dim=1).clamp_min(1e-12)).cpu().numpy()


def onestep_inputs(pipe, batch, idx, scale, seed):
    inputs = pipe.load_inputs([p[1] for p in batch], scale)
    lq_latent, z_fea = pipe.encode(inputs)
    noise = batch_noise(seed, idx, lq_latent.shape[1:], pipe.device)
    return inputs, lq_latent, z_fea, noise


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1, allow_nan=False)
    os.replace(tmp, path)
    print('wrote', path)
