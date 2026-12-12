"""A looped model loaded from the released student (only its feedback module missing, zero-initialised)
must give the same output as the un-looped model for every n_loops, on real inputs.

Loads the student twice: plain (strict), and looped with --loop_feedback hidden|hq|both (strict
except exactly that mode's feedback keys: loop_fuse.{weight,bias} for hidden, loop_embed.proj.
{weight,bias} for hq, all four for both, which keep their zero init). Compares the one-step latent
for n_loops in {1,2,4,8} with the plain model's, and also each pass's hidden state with the plain
pass. Exits non-zero on any mismatch above --tol (default 0: bit-exact).

  CUDA_VISIBLE_DEVICES=6 python stage0/assert_equivalence.py --data realsr:16 --loop_feedback hq
"""
import math
import sys

import torch
from safetensors.torch import load_file

from common import base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs, write_json
from looped_eval.pipeline import LightningDiT, model_kwargs

FEEDBACK_KEYS = {
    'hidden': ['loop_fuse.bias', 'loop_fuse.weight'],
    'hq': ['loop_embed.proj.bias', 'loop_embed.proj.weight'],
    'both': ['loop_embed.proj.bias', 'loop_embed.proj.weight', 'loop_fuse.bias', 'loop_fuse.weight'],
}


def max_abs_diff(a, b):
    """max |a - b|, or inf if either tensor has a non-finite value (so NaN can never pass)."""
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        return float('inf')
    return float((a - b).abs().max())


def passes(diffs, tol):
    """Every difference finite and within tol (a non-finite difference fails for any tol)."""
    return all(math.isfinite(d) and d <= tol for d in diffs)


def main():
    p = base_parser(None)  # default --out: .../stage0/assert_equivalence_<loop_feedback>.json
    p.add_argument('--loops', type=int, nargs='+', default=[1, 2, 4, 8])
    p.add_argument('--tol', type=float, default=0.0)
    p.add_argument('--loop_feedback', choices=sorted(FEEDBACK_KEYS), default='hidden')
    p.set_defaults(data=['realsr:16'])
    a = p.parse_args()
    if not (math.isfinite(a.tol) and a.tol >= 0):
        p.error(f'--tol must be finite and >= 0, got {a.tol}')
    a.out = a.out or f'/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/assert_equivalence_{a.loop_feedback}.json'
    w, j, tag = resolve_checkpoint(a.ckpt)
    pipe = Pipeline(w, j, a.device)  # plain student (strict load)
    assert not pipe.model.is_looped
    sd = load_file(w)
    # Looped model from released weights: only this mode's feedback keys may be missing (zero init).
    looped = LightningDiT(**model_kwargs(pipe.args, loop_fuse=True, loop_feedback=a.loop_feedback))
    res = looped.load_state_dict(sd, strict=False)
    assert sorted(res.missing_keys) == FEEDBACK_KEYS[a.loop_feedback], res.missing_keys
    assert not res.unexpected_keys, res.unexpected_keys
    params = dict(looped.named_parameters())
    assert all(float(params[k].abs().max()) == 0 for k in res.missing_keys)
    looped = looped.to(a.device).eval()
    looped.forward = looped.forward_flexible
    worst = {L: 0.0 for L in a.loops}
    worst_hidden = {L: 0.0 for L in a.loops}
    n = 0
    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
        _, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
        B = lq_latent.shape[0]
        inp = torch.cat([lq_latent, noise], 1)
        t, r = torch.ones(B, device=a.device), torch.zeros(B, device=a.device)
        with torch.no_grad():
            ref = pipe.model(inp, t, r, z_fea)
            ref_h = pipe.model(inp, t, r, z_fea, return_passes=True)[1]['hidden'][0]
            for L in a.loops:
                out, per_pass = looped(inp, t, r, z_fea, n_loops=L, return_passes=True)
                worst[L] = max(worst[L], max_abs_diff(out, ref))
                worst_hidden[L] = max(worst_hidden[L], max(max_abs_diff(h, ref_h) for h in per_pass['hidden']))
        n += B
        print(ds, idx[-1] + 1, worst, flush=True)
    ok = passes(list(worst.values()) + list(worst_hidden.values()), a.tol) and n > 0
    fin = lambda d: {L: (v if v != float('inf') else 'non-finite') for L, v in d.items()}  # noqa: E731
    write_json(a.out, {'tag': tag, 'n_images': n, 'data': a.data, 'tol': a.tol, 'pass': ok,
                       'loop_feedback': a.loop_feedback,
                       'max_abs_out_diff': fin(worst), 'max_abs_hidden_diff_any_pass': fin(worst_hidden)})
    print('EQUIVALENCE', 'PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
