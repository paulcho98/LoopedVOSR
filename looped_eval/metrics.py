"""Image metrics through pyiqa, computed on 8-bit images (what a saved PNG holds).

Import looped_eval.pipeline first so torch.hub points at preset/ckpts/torch_cache; pyiqa then
caches its weights under preset/ckpts/torch_cache/pyiqa.

Names -> pyiqa constructor (pyiqa 0.1.15):
  psnr_rgb   create_metric('psnr', test_y_channel=False)                      RGB, data range 1
  psnr_y     create_metric('psnr', test_y_channel=True, color_space='ycbcr')   BT.601 Y (BasicSR/Matlab)
  psnr_yiq   create_metric('psnry')            pyiqa default Y: YIQ luma, the package default
  ssim_rgb   create_metric('ssimc')
  ssim_y     create_metric('ssim', test_y_channel=True, color_space='ycbcr')
  ssim_yiq   create_metric('ssim')             pyiqa default Y (YIQ)
  lpips      create_metric('lpips')            AlexNet, v0.1
  dists, musiq (koniq10k), niqe, maniqa (koniq): pyiqa defaults.
MANIQA takes fixed uniform crops in eval mode; it is still called one image at a time so that
its score cannot depend on batch composition.
"""
import numpy as np
import torch

import pyiqa

SPECS = {
    'psnr_rgb': ('psnr', dict(test_y_channel=False)),
    'psnr_y': ('psnr', dict(test_y_channel=True, color_space='ycbcr')),
    'psnr_yiq': ('psnry', {}),
    'ssim_rgb': ('ssimc', {}),
    'ssim_y': ('ssim', dict(test_y_channel=True, color_space='ycbcr')),
    'ssim_yiq': ('ssim', {}),
    'lpips': ('lpips', {}),
    'dists': ('dists', {}),
    'musiq': ('musiq', {}),
    'niqe': ('niqe', {}),
    'maniqa': ('maniqa', {}),
}
EVERY_SEED = ['psnr_rgb', 'psnr_y', 'psnr_yiq', 'ssim_rgb', 'ssim_y', 'ssim_yiq',
              'lpips', 'dists', 'musiq']
FIRST_SEED_ONLY = ['niqe', 'maniqa']
PER_IMAGE = {'maniqa'}


def u8_to_tensor(imgs, device):
    """list of HxWx3 uint8 -> float (N,3,H,W) in [0,1]."""
    a = np.stack(imgs).astype(np.float32) / 255.0
    return torch.from_numpy(a).permute(0, 3, 1, 2).contiguous().to(device)


class Metrics:
    def __init__(self, names, device):
        self.device = device
        self.m = {n: pyiqa.create_metric(SPECS[n][0], device=device, **SPECS[n][1]) for n in names}

    @torch.no_grad()
    def __call__(self, sr_u8, hq_u8, names=None):
        """Per-image scores {name: [float]*N} for the requested names."""
        sr = u8_to_tensor(sr_u8, self.device)
        hq = u8_to_tensor(hq_u8, self.device)
        out = {}
        for n in (names or self.m):
            m = self.m[n]
            if n in PER_IMAGE:
                s = torch.cat([m(sr[i:i + 1]).flatten() for i in range(sr.shape[0])])
            elif m.metric_mode == 'FR':
                s = m(sr, hq).flatten()
            else:
                s = m(sr).flatten()
            assert s.numel() == sr.shape[0], (n, s.shape)
            out[n] = [float(v) for v in s.cpu()]
        return out
