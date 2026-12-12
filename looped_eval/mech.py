"""Mechanistic loop diagnostics: replay of the looped forward pass and per-pass statistics.

replay_passes re-runs LightningDiT.forward_flexible from the model's own modules (x_embedder,
t/r embedders, t_block, layer_norm/mlp_ca, blocks, final_layer, loop_fuse, loop_embed) without
changing the model, exposing what return_passes does not: the anchor tokens x0 and the feedback
term f_k added to the anchor on pass k+1. Pipeline.sample checks at run time that the replayed
output equals the model's own output bit for bit.

Correction statistics for one transition k -> k+1, with GT target g and estimates x_k, x_{k+1}:
  e_k = g - x_k,  D_k = x_{k+1} - x_k
  r_k = |D_k| / |e_k|,  a_k = cos(e_k, D_k),  G_k = 2 r_k a_k - r_k^2
G_k = (|e_k|^2 - |e_{k+1}|^2) / |e_k|^2 exactly, since |e_{k+1}|^2 = |e_k|^2 - 2<e_k, D_k> + |D_k|^2.
Degenerate cases are explicit, never NaN, and checked in this order: |e_k| = 0 (estimate already
exact, or an empty region) -> r, a, G are None (undefined) and counted as degenerate; otherwise
|D_k| = 0 -> r = a = G = 0 (nothing changed).
Text/non-text splits weight errors and updates by sqrt(c) and sqrt(1 - c), c = text coverage of
each latent cell (8x8 pixel block) or pixel, so squared norms are coverage-weighted.
"""
import numpy as np
import torch

RMS_EPS = 1e-6  # models/lightningdit.py LightningDiT._loop_state


def _prelude(model, x, t, r, z):
    x0 = model.x_embedder(x)
    te = model.t_embedder(t)
    re = model.r_embedder(r) * (t - r).unsqueeze(-1) if model.r_embedder is not None else 0
    c = te + re
    c0 = model.t_block(c)
    if model.z_dims is not None and z is not None:
        z = model.mlp_ca(model.layer_norm(z[0]))
    rope = None
    if model.use_rope:
        hw = x.shape[-1] // model.patch_size
        train_hw = model.x_embedder.img_size[0] // model.patch_size
        rope = model.feat_rope if hw == train_hw else model._get_dynamic_rope(hw, x.device, x0.dtype)
    return x0, c0, c, z, rope


def feedback(model, h, u_prev, x_in, t):
    """The term added to the anchor on the next pass, recomputed from the model's modules."""
    f = None
    if model.loop_fuse is not None:
        s = h
        if model.loop_state_norm == 'rms':
            hf = h.float()
            s = (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)).to(h.dtype)
        f = model.loop_fuse(s)
    if model.loop_embed is not None:
        z_t = x_in[:, -model.out_channels:]
        e = model.loop_embed(z_t - t.reshape(-1, 1, 1, 1).to(z_t.dtype) * u_prev)
        f = e if f is None else f + e
    return f


@torch.no_grad()
def replay_passes(model, x, t, r, z, n_loops):
    """Returns {'x0', 'hidden': [h_k], 'outputs': [u_k], 'feedback': [f_k for k < K]}; outputs[-1] is
    the model's output for (x, t, r, z, n_loops)."""
    assert x.shape[-1] == x.shape[-2]
    x0, c0, c, zz, rope = _prelude(model, x, t, r, z)
    hidden, outputs, fbs = [], [], []
    h = u = None
    for k in range(n_loops):
        if h is None:
            xk = x0
        else:
            f = feedback(model, h, u, x, t)
            fbs.append(f)
            xk = x0 + f
        for block in model.blocks:
            xk = block(xk, c0, zz, rope)
        h = xk
        u = model.unpatchify(model.final_layer(h, c))
        hidden.append(h)
        outputs.append(u)
    return {'x0': x0, 'hidden': hidden, 'outputs': outputs, 'feedback': fbs}


def correction_stats(target, est):
    """Per sample and transition: lists r, a, G (float or None) for estimates est[0..K-1] (B, ...)."""
    B = target.shape[0]
    g = target.double().flatten(1)
    xs = [e.double().flatten(1) for e in est]
    out = {'r': [[] for _ in range(B)], 'a': [[] for _ in range(B)], 'G': [[] for _ in range(B)]}
    for xk, xk1 in zip(xs[:-1], xs[1:]):
        e, d = g - xk, xk1 - xk
        ne, nd, dot = e.norm(dim=1), d.norm(dim=1), (e * d).sum(dim=1)
        for b in range(B):
            if ne[b] == 0:  # estimate already exact (or empty region): undefined, also with no update
                vals = (None, None, None)
            elif nd[b] == 0:
                vals = (0.0, 0.0, 0.0)
            else:
                rr = float(nd[b] / ne[b])
                aa = float(dot[b] / (ne[b] * nd[b]))
                vals = (rr, aa, 2 * rr * aa - rr * rr)
            for key, v in zip(('r', 'a', 'G'), vals):
                out[key][b].append(v)
    return out


def weighted_correction_stats(target, est, weight):
    """correction_stats on a region given by per-element weights in [0, 1] (broadcastable): errors and
    updates are multiplied by sqrt(weight), so squared norms are weight-weighted sums. A 0/1 mask
    restricts to the masked elements exactly."""
    w = weight.double().clamp(0, 1).sqrt()
    return correction_stats(target.double() * w, [e.double() * w for e in est])


def feedback_ratio(f, x0):
    """Per token ||f|| / ||x0||: (B, T) float64. A zero-norm anchor token is an error."""
    nx = x0.double().norm(dim=-1)
    assert bool((nx > 0).all()), 'anchor token with zero norm'
    return f.double().norm(dim=-1) / nx


def ratio_summary(rho, coverage=None):
    """Per sample: mean and 95th percentile over tokens; with a token text-coverage map (T,) per sample
    (B, T), coverage-weighted means inside (weight c) and outside (weight 1 - c) text."""
    rho = rho.cpu().numpy()
    out = {'mean': rho.mean(1).tolist(), 'p95': np.percentile(rho, 95, axis=1).tolist()}
    if coverage is not None:
        cov = np.asarray(coverage, dtype=np.float64)
        win, wout = cov.sum(1), (1 - cov).sum(1)
        out['text'] = [float((rho[b] * cov[b]).sum() / win[b]) if win[b] > 0 else None for b in range(len(rho))]
        out['nontext'] = [float((rho[b] * (1 - cov[b])).sum() / wout[b]) if wout[b] > 0 else None
                          for b in range(len(rho))]
    return out


def per_image_records(diag, z_gt, coverage=None, latent_coverage=None):
    """Per-image diagnostic records from Pipeline.sample's diag for one batch.

    Returns a list (B) of {'latent': {region: {'r','a','G'}: [n_steps][K-1]}, 'rho': {'mean','p95'
    [,'text','nontext']}: [n_steps][K-1]}, region in all [, text, nontext]. z_gt: (B, C, h, w) ground-truth
    latent; coverage: (B, T) token text coverage; latent_coverage: (B, h, w) latent-cell text coverage."""
    B = z_gt.shape[0]
    regions = {'all': None}
    if latent_coverage is not None:
        c = torch.as_tensor(np.asarray(latent_coverage), dtype=torch.float64)[:, None]
        regions.update(text=c, nontext=1 - c)
    recs = [{'latent': {g: {'r': [], 'a': [], 'G': []} for g in regions}, 'rho': {}} for _ in range(B)]
    for z_hat, rho in zip(diag['z_hat'], diag['rho']):
        for g, w in regions.items():
            cs = correction_stats(z_gt.cpu(), z_hat) if w is None else weighted_correction_stats(z_gt.cpu(), z_hat, w)
            for b in range(B):
                for key in ('r', 'a', 'G'):
                    recs[b]['latent'][g][key].append(cs[key][b])
        rs = [ratio_summary(x, coverage) for x in rho]  # one per transition
        for b in range(B):
            for key in rs[0]:
                recs[b]['rho'].setdefault(key, []).append([s[key][b] for s in rs])
    return recs


def pixel_records(decoded, gt, text_mask=None):
    """Pixel-space r, a, G over the whole image and, with a (B, 1, H, W) text mask, inside/outside it.
    decoded: [K] tensors (B, 3, H, W) in [0, 1]; gt: (B, 3, H, W) in [0, 1]."""
    out = {'all': correction_stats(gt, decoded)}
    if text_mask is not None:
        out['text'] = weighted_correction_stats(gt, decoded, text_mask)
        out['nontext'] = weighted_correction_stats(gt, decoded, 1 - text_mask)
    B = gt.shape[0]
    return [{region: {k: v[b] for k, v in st.items()} for region, st in out.items()} for b in range(B)]


def flat_values(obj):
    """All numbers in a nested dict/list structure (None skipped)."""
    if isinstance(obj, dict):
        return [v for x in obj.values() for v in flat_values(x)]
    if isinstance(obj, (list, tuple)):
        return [v for x in obj for v in flat_values(x)]
    return [] if obj is None else [float(obj)]


def mean_structure(items):
    """Element-wise mean over a list of identically shaped nested structures, ignoring None.
    Leaves become {'mean': float or None, 'n': count of non-None values}."""
    first = items[0]
    if isinstance(first, dict):
        return {k: mean_structure([it[k] for it in items]) for k in first}
    if isinstance(first, (list, tuple)):
        return [mean_structure([it[i] for it in items]) for i in range(len(first))]
    vals = [v for v in items if v is not None]
    return {'mean': float(np.mean(vals)) if vals else None, 'n': len(vals)}
