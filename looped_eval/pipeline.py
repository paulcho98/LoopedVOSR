"""Released one-step inference path (inference_vosr_onestep.py, non-tiled branch) with fixed noise.

Mirrors the released script step by step:
  PIL bicubic resize of the LQ image by `scale` -> to_tensor*2-1 -> encode_dispatch (posterior mode,
  no VAE tiling) -> DINOv2 features (released get_venc_features) -> one-step flow sampling ->
  decode_dispatch with the light decoder -> ToPILImage quantisation (truncating, x*255 -> uint8)
  -> colour fix (released wavelet_color_fix / adain_color_fix).
The only change is that the initial noise is supplied (looped_eval.noise) instead of
torch.randn_like on the global CUDA generator.
"""
import argparse
import glob
import hashlib
import inspect
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
from torchvision import transforms

VOSR_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_ROOT = os.path.join(VOSR_ROOT, 'preset', 'ckpts')
TORCH_CACHE = os.path.join(CKPT_ROOT, 'torch_cache')
if VOSR_ROOT not in sys.path:
    sys.path.insert(0, VOSR_ROOT)

import inference_vosr_onestep as ref  # noqa: E402  (released helpers; sets a cwd-relative hub dir)
from models.lightningdit import LightningDiT  # noqa: E402
from models.light_decoder import LightDecoder  # noqa: E402
from tiled_vae import encode_dispatch, decode_dispatch  # noqa: E402
from vosr import VOSR  # noqa: E402
from looped_eval.mech import replay_passes, feedback_ratio  # noqa: E402

# The released script calls torch.hub.set_dir('preset/ckpts/torch_cache') relative to its cwd
# (VOSR/). Point it at the same directory absolutely so DINOv2 and pyiqa weights resolve there
# from any cwd. pyiqa reads torch.hub.get_dir() at import, so import pyiqa after this module.
torch.hub.set_dir(TORCH_CACHE)

COLOR_FIXES = ('wavelet', 'adain', 'nofix')


# ----------------------------------------------------------------------------- checkpoints

def resolve_checkpoint(ckpt, step=None, weights='ema'):
    """Return (weight_path, args_json_path, tag).

    Released dir: <ckpt>/checkpoints/ema_model.safetensors (+ <ckpt>/args.json); `step` must be None.
    Run dir: <ckpt>/checkpoints/checkpoint-<step>/clean_weights/{ema_model|model}.safetensors, as
    train_vosr_distill.py saves it (the older <ckpt>/checkpoint-<step>/ is also accepted), with
    <ckpt>/args.json. <step> is matched numerically (any zero padding).
    Default tag: released '<dir>_<weights>'; run '<parent of ckpt>_step<step>_<weights>'. Two config
    dirs under one run name would share a tag; eval_looped's unit manifest then fails loudly.
    """
    ckpt = os.path.abspath(ckpt)
    fname = {'ema': 'ema_model.safetensors', 'raw': 'model.safetensors'}[weights]
    args_json = os.path.join(ckpt, 'args.json')
    assert os.path.isfile(args_json), f'missing {args_json}'
    if step is None:
        path = os.path.join(ckpt, 'checkpoints', fname)
        tag = f'{os.path.basename(ckpt)}_{weights}'
    else:
        # the training script saves under <run>/checkpoints/checkpoint-XXXXXXXX/
        cands = glob.glob(os.path.join(ckpt, 'checkpoints', 'checkpoint-*')) + glob.glob(os.path.join(ckpt, 'checkpoint-*'))
        hits = [d for d in cands
                if d.rsplit('-', 1)[-1].isdigit() and int(d.rsplit('-', 1)[-1]) == step]
        assert len(hits) == 1, f'expected one checkpoint-* dir for step {step} in {ckpt}, got {hits}'
        path = os.path.join(hits[0], 'clean_weights', fname)
        # <ckpt> is the training script's auto-named config dir (ldit_distill_...), identical across
        # runs; the run name is its parent (e.g. runs/A_loop_rms/ldit_.../ -> A_loop_rms).
        tag = f'{os.path.basename(os.path.dirname(ckpt))}_step{step}_{weights}'
    assert os.path.isfile(path), f'missing weights {path}'
    return path, args_json, tag


def load_run_args(args_json):
    """args.json as a Namespace, with the released script's inference defaults filled in."""
    with open(args_json) as f:
        a = argparse.Namespace(**json.load(f))
    if getattr(a, 'auxiliary_time_cond', None) is None:  # released onestep script default
        a.auxiliary_time_cond = True
    a.auxiliary_time_cond = bool(a.auxiliary_time_cond)
    a.posterior_mode = True  # released CLI default (--posterior_mode, BooleanOptionalAction, True)
    a.vae_tile_size = 0      # released default: full-image VAE
    a.ae_path = os.path.join(VOSR_ROOT, getattr(a, 'ae_path', 'preset/ckpts/stable-diffusion-2-1-base'))
    return a


def model_kwargs(args, auxiliary_time_cond=None, **extra):
    """LightningDiT constructor arguments exactly as the released scripts pass them."""
    base = 4 if args.ae_type == 'sd2' else 16
    return dict(
        input_size=args.resolution // 8, patch_size=args.patch_size,
        in_channels=2 * base, out_channels=base, hidden_size=args.dim, depth=args.depth,
        num_heads=args.num_heads, mlp_ratio=args.mlp_ratio, z_dims=args.enc_dim,
        encdim_ratio=args.encdim_ratio,
        auxiliary_time_cond=args.auxiliary_time_cond if auxiliary_time_cond is None else auxiliary_time_cond,
        use_qknorm=args.use_qknorm, use_swiglu=args.use_swiglu, use_rope=args.use_rope,
        use_rmsnorm=args.use_rmsnorm, wo_shift=args.wo_shift,
        num_fused_layers=len(args.layer_dinov2b_list), **extra)


# args.json keys containing 'loop': those that change the model -> LightningDiT ctor argument,
# and those that only affect training. Any other 'loop' key is an error (it may change the model).
LOOP_CTOR_KEYS = {'loop': 'loop_fuse', 'loop_state_norm': 'loop_state_norm', 'loop_feedback': 'loop_feedback'}
LOOP_TRAIN_ONLY_KEYS = {'loop_max_depth', 'loop_min_depth', 'loop_grad_passes', 'loop_fuse_lr_mult', 'inloop_eval'}
# Feedback modules a looped checkpoint carries, by loop_feedback mode (models/lightningdit.py).
FEEDBACK_PREFIXES = {'hidden': {'loop_fuse.'}, 'hq': {'loop_embed.'}, 'both': {'loop_fuse.', 'loop_embed.'}}


def feedback_mode_from_keys(state_dict):
    """'hidden' | 'hq' | 'both' from the feedback-module keys present, or None if un-looped."""
    present = {p for p in ('loop_fuse.', 'loop_embed.') if any(k.startswith(p) for k in state_dict)}
    for mode, prefixes in FEEDBACK_PREFIXES.items():
        if present == prefixes:
            return mode
    return None


def loop_kwargs(args, weight_mode):
    """Loop-related LightningDiT kwargs from args.json, checked against the weights' feedback mode.

    Looping is enabled (loop_fuse=True) iff the weights carry a feedback module (loop_fuse.* and/or
    loop_embed.*). args.json `loop`, if recorded, must agree. loop_feedback: the recorded value must
    equal the mode the keys imply; a missing record is accepted only for 'hidden' (runs from before
    the option existed). loop_state_norm passes through when recorded. Unknown 'loop' keys raise."""
    rec = vars(args)
    unknown = sorted(k for k in rec if 'loop' in k and k not in LOOP_CTOR_KEYS and k not in LOOP_TRAIN_ONLY_KEYS)
    if unknown:
        raise ValueError(f'unrecognised loop-related args.json keys {unknown}: '
                         f'add them to LOOP_CTOR_KEYS or LOOP_TRAIN_ONLY_KEYS in looped_eval/pipeline.py')
    looped = weight_mode is not None
    if 'loop' in rec and bool(rec['loop']) != looped:
        raise ValueError(f'args.json loop={rec["loop"]} but weights '
                         f'{"contain" if looped else "lack"} a loop feedback module (loop_fuse.*/loop_embed.*)')
    recorded = rec.get('loop_feedback')
    if looped and recorded is None and weight_mode != 'hidden':
        raise ValueError(f'weights imply loop_feedback={weight_mode!r} but args.json records no loop_feedback')
    if looped and recorded is not None and recorded != weight_mode:
        raise ValueError(f'args.json loop_feedback={recorded!r} but the weights imply {weight_mode!r}')
    if not looped and recorded not in (None, 'hidden'):
        raise ValueError(f'args.json loop_feedback={recorded!r} but the weights have no feedback module')
    kw = {'loop_fuse': True, 'loop_feedback': weight_mode} if looped else {}
    kw.update({LOOP_CTOR_KEYS[k]: rec[k] for k in ('loop_state_norm',) if k in rec})
    params = inspect.signature(LightningDiT.__init__).parameters
    missing = [k for k in kw if k not in params]
    if missing:
        raise ValueError(f'checkpoint needs LightningDiT arguments {missing} that this code lacks')
    return kw


def build_model(args, state_dict, auxiliary_time_cond=None):
    """LightningDiT as the released script builds it, plus the loop options (loop_kwargs).
    Loads strictly: any missing or unexpected key is an error, for every feedback mode."""
    mode = feedback_mode_from_keys(state_dict)
    present = {p for p in ('loop_fuse.', 'loop_embed.') if any(k.startswith(p) for k in state_dict)}
    if present and mode is None:
        raise ValueError(f'unrecognised combination of feedback-module keys {sorted(present)}')
    kw = loop_kwargs(args, mode)
    model = LightningDiT(**model_kwargs(args, auxiliary_time_cond, **kw))
    model.load_state_dict(state_dict, strict=True)
    model.is_looped = mode is not None
    model.loop_kwargs = kw
    return model


FEEDBACK_KEY_PREFIXES = ('loop_fuse.', 'loop_embed.')


def tensor_sha256(t):
    """SHA-256 over dtype, shape and raw bytes of a tensor."""
    h = hashlib.sha256(f'{t.dtype}|{tuple(t.shape)}|'.encode())
    h.update(t.contiguous().flatten().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def backbone_check(weight_path, control_path):
    """Every non-feedback tensor of `weight_path` must be bit-identical to `control_path`'s, with the
    same key set (feedback keys: loop_fuse.*, loop_embed.*). Raises SystemExit otherwise; returns the
    record stored in the unit manifest."""
    def hashes(path):
        with safe_open(path, 'pt') as f:
            return {k: tensor_sha256(f.get_tensor(k)) for k in f.keys() if not k.startswith(FEEDBACK_KEY_PREFIXES)}
    run, ctl = hashes(weight_path), hashes(control_path)
    only_run, only_ctl = sorted(set(run) - set(ctl)), sorted(set(ctl) - set(run))
    differ = sorted(k for k in set(run) & set(ctl) if run[k] != ctl[k])
    if only_run or only_ctl or differ:
        raise SystemExit(f'backbone check failed against {control_path}: {len(differ)} tensors differ '
                         f'(e.g. {differ[:3]}), only in run {only_run[:3]}, only in control {only_ctl[:3]}')
    joint = hashlib.sha256(''.join(f'{k}={run[k]};' for k in sorted(run)).encode()).hexdigest()
    return {'control_weights': os.path.realpath(control_path), 'identical': True, 'n_tensors': len(run),
            'backbone_sha256': joint}


# ----------------------------------------------------------------------------- pipeline

class Pipeline:
    def __init__(self, weight_path, args_json, device='cuda', auxiliary_time_cond=None):
        self.device = device
        self.args = args = load_run_args(args_json)
        assert args.ae_type == 'sd2', 'only the sd2 / light-decoder models are supported'
        from diffusers import AutoencoderKL
        self.vae = AutoencoderKL.from_pretrained(args.ae_path, subfolder='vae').to(device).eval()
        ck = torch.load(os.path.join(CKPT_ROOT, 'sd21_lwdecoder.pth'), map_location='cpu')
        cfg = ck['config']
        self.light_decoder = LightDecoder(
            in_channels=cfg['in_channels'], out_channels=cfg['out_channels'],
            block_out_channels=tuple(cfg['block_out_channels']),
            layers_per_block=cfg['layers_per_block'])
        self.light_decoder.load_state_dict(ck['model_state_dict'])
        self.light_decoder.to(device).eval()
        self.venc = ref.load_dinov2(args, device)
        self.model = build_model(args, load_file(weight_path), auxiliary_time_cond).to(device).eval()
        self.model.forward = self.model.forward_flexible  # as the released script
        stub = argparse.Namespace(device=torch.device(device))
        self.vosr = VOSR(time_dist=args.time_dist, cfg_ratio=args.cfg_ratio,
                         cfg_scale=getattr(args, 'cfg_scale', 0.0), interp_type=args.interp_type,
                         accelerator=stub, t_start=getattr(args, 't_start', 0.0),
                         t_end=getattr(args, 't_end', 1.0), args=args)
        params = inspect.signature(self.vosr.sample_onestep).parameters
        self.shared_sampler = 'noise' in params and 'n_loops' in params

    # --- input side
    @staticmethod
    def load_inputs(lq_paths, scale):
        """Released preprocessing: PIL RGB, bicubic resize by `scale`. Returns PIL images."""
        out = []
        for p in lq_paths:
            raw = Image.open(p).convert('RGB')
            w, h = raw.size
            out.append(raw.resize((w * scale, h * scale), Image.BICUBIC))
        return out

    @torch.no_grad()
    def encode(self, input_imgs):
        lq = torch.stack([transforms.ToTensor()(im) for im in input_imgs]).to(self.device) * 2.0 - 1.0
        lq_latent, _, _ = encode_dispatch(self.vae, lq, self.args, self.device)
        z_fea = ref.get_venc_features(self.venc, lq, self.args)
        return lq_latent, z_fea

    # --- sampling
    @torch.no_grad()
    def sample(self, lq_latent, z_fea, noise, n_steps=1, n_loops=1, diagnostics=False):
        """One-step-model flow sampling from the given noise. Returns (latent, diag or None).

        diag (n_loops > 1 only), one entry per sampling step:
          'rel_dh', 'rel_du': [n_steps][B][K-1], ||x_k - x_{k-1}|| / ||x_{k-1}|| of hidden state / output;
          'z_hat': [n_steps][K] CPU tensors (B, C, h, w), clean-latent estimate z_t - t * u_k of pass k
                   (the model's own convention for the hq feedback; = z - (t - r) u_k at t=1, r=0);
          'rho':   [n_steps][K-1] CPU tensors (B, T), per token ||feedback_k|| / ||anchor x0||.
        The diagnostic forward is replayed from the model's modules (looped_eval.mech) and must equal
        the model's own return_passes output bit for bit; otherwise this raises."""
        assert n_loops == 1 or self.model.is_looped, \
            f'n_loops={n_loops} needs a looped checkpoint (loop_fuse.* or loop_embed.* weights)'
        noise = noise.to(lq_latent.device, lq_latent.dtype)
        assert noise.shape == lq_latent.shape
        diagnostics = diagnostics and n_loops > 1
        if self.shared_sampler and not diagnostics:
            return self.vosr.sample_onestep(self.model, lq_latent, venc_fea=z_fea, n_steps=n_steps,
                                            n_loops=n_loops, noise=noise), None
        # Local mirror of VOSR.sample_onestep (linear schedule) with supplied noise.
        B = lq_latent.size(0)
        t_seq = torch.linspace(1., 0., n_steps + 1, device=lq_latent.device)
        z = noise
        diag = {'rel_dh': [], 'rel_du': [], 'z_hat': [], 'rho': []} if diagnostics else None
        for i in range(n_steps):
            t_cur, t_next = t_seq[i], t_seq[i + 1]
            inp = torch.cat([lq_latent, z], dim=1)
            t, r = t_cur.repeat(B), t_next.repeat(B)
            if n_loops == 1:
                u = self.model(inp, t, r, z_fea)
            elif not diagnostics:
                u = self.model(inp, t, r, z_fea, n_loops=n_loops)
            else:
                u, passes = self.model(inp, t, r, z_fea, n_loops=n_loops, return_passes=True)
                rep = replay_passes(self.model, inp, t, r, z_fea, n_loops)
                check_replay(rep, passes, u, n_loops)
                diag['rel_dh'].append(rel_changes(passes['hidden']))
                diag['rel_du'].append(rel_changes(passes['outputs']))
                diag['z_hat'].append([(z - t_cur * uk).cpu() for uk in passes['outputs']])
                diag['rho'].append([feedback_ratio(f, rep['x0']).cpu() for f in rep['feedback']])
            z = z - (t_cur - t_next) * u
        return z, diag

    @torch.no_grad()
    def encode_hq(self, hq_u8):
        """Ground-truth latent: HQ uint8 images through the same VAE path and mode as the LQ input."""
        hq = torch.stack([torch.from_numpy(np.ascontiguousarray(h)).permute(2, 0, 1) for h in hq_u8])
        hq = hq.to(self.device, torch.float32) / 255.0 * 2.0 - 1.0
        return encode_dispatch(self.vae, hq, self.args, self.device)[0]

    @torch.no_grad()
    def decode(self, latent):
        return decode_dispatch(self.vae, latent, self.args, None, None, self.light_decoder)


def check_replay(rep, passes, u, n_loops):
    """The replay must reproduce the model's return_passes exactly: n_loops entries in every list,
    each equal, and the sampled output u equal to the last output."""
    for name in ('hidden', 'outputs'):
        if not (len(rep[name]) == len(passes[name]) == n_loops):
            raise RuntimeError(f'{name}: {len(rep[name])} replayed and {len(passes[name])} returned passes, '
                               f'expected {n_loops}')
        for k, (a, b) in enumerate(zip(rep[name], passes[name])):
            if not torch.equal(a, b):
                raise RuntimeError(f'replayed {name}[{k}] differs from the model: update looped_eval/mech.py')
    if not (torch.equal(u, passes['outputs'][-1]) and torch.equal(u, rep['outputs'][-1])):
        raise RuntimeError('sampled output differs from the last returned/replayed output')
    if len(rep['feedback']) != n_loops - 1:
        raise RuntimeError(f'{len(rep["feedback"])} feedback terms for {n_loops} passes')


def rel_changes(xs):
    """[B][K-1] list: ||x_k - x_{k-1}|| / ||x_{k-1}|| per sample, per consecutive pass pair."""
    out = []
    for a, b in zip(xs[:-1], xs[1:]):
        a, b = a.float().flatten(1), b.float().flatten(1)
        out.append(((b - a).norm(dim=1) / a.norm(dim=1).clamp_min(1e-12)).cpu())
    return torch.stack(out, 1).tolist() if out else []


def to_uint8(sr_tensor):
    """Released quantisation: ToPILImage()(x[0].cpu()*0.5+0.5), i.e. mul(255).byte() (truncation).
    sr_tensor is already clamped to [-1, 1] by decode_latent. Returns list of HxWx3 uint8 arrays."""
    x = sr_tensor.cpu() * 0.5 + 0.5
    return [np.asarray(transforms.ToPILImage()(x[i])) for i in range(x.shape[0])]


def color_fix(sr_u8, input_img, mode):
    """Released colour fix applied to the quantised output; returns HxWx3 uint8."""
    if mode == 'nofix':
        return sr_u8
    sr = Image.fromarray(sr_u8)
    fn = {'wavelet': ref.wavelet_color_fix, 'adain': ref.adain_color_fix}[mode]
    return np.asarray(fn(sr, input_img))
