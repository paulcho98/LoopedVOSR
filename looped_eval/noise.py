"""Per-image sampling noise, independent of model, loop count, step count, batch size and order.

Formula: noise for image `index` (position in the stem-sorted pair list) under `seed` is
    g = torch.Generator('cpu').manual_seed(seed * 1_000_000 + index)
    torch.randn(shape, generator=g, dtype=torch.float32)
with shape = latent shape of one image, (4, H/8, W/8) = (4, 64, 64) for 512x512 output.
It is drawn on the CPU and moved to the device afterwards.
"""
import torch

SEED_STRIDE = 1_000_000


def image_noise(seed, index, shape):
    assert 0 <= index < SEED_STRIDE
    g = torch.Generator('cpu').manual_seed(seed * SEED_STRIDE + index)
    return torch.randn(tuple(shape), generator=g, dtype=torch.float32)


def batch_noise(seed, indices, shape, device='cpu'):
    return torch.stack([image_noise(seed, i, shape) for i in indices]).to(device)
