"""Stage 0 item 5: teacher (VOSR_0.5B_ms, multi-step CFG) vs one-step student from the same noise/LQ.

Teacher sampling is the shared VOSR.sample_multistep_fm, as inference_vosr.py calls it, with the
teacher built with auxiliary_time_cond=False (as inference_vosr.py does).

Which teacher: the one the student was distilled toward, because the gap is meant to measure loss
set B's headroom. The released distillation target (vosr.py _teacher_target with
_prepare_cfg_conditions_distill) uses the STUDENT's config: guidance omega = student cfg_scale (0.5)
and weak-condition strength = student weak_cond_strength_aelq (0.1). Defaults here follow that:
--cfg_scale 0.5 and --weak_strength = the student's weak_cond_strength_aelq.
Differences from the released code, for the record:
  * inference_vosr.py's own effective cfg_scale is 2.0 (CLI default; teacher args.json also 2.0);
    the README's benchmark presets are -0.5 (RealSR) and 0.5 (ScreenSR). Sensitivity pass:
    --cfg_scale 2.0 and --cfg_scale -0.5 (output file names carry cfg and weak strength).
  * sample_multistep_fm ignores --weak_cond_strength_aelq and uses the mean of
    weak_cond_strength_aelq_list = 0.15; --weak_strength W sets that list to [W, W], i.e. a fixed W.
  * The distillation target's conditional branch sees a lightly noised LQ latent (lq_noised);
    sample_multistep_fm's sees the clean LQ latent. Not changed here (shared sampler).
The guidance scale and weak strength used are recorded in the output JSON.
Reports, per dataset: metrics vs HQ for teacher and student, and teacher-student distance
(latent relative L2, PSNR-Y and LPIPS between the two decoded+colour-fixed outputs).

  CUDA_VISIBLE_DEVICES=6 python stage0/teacher_gap.py            # cfg 0.5, weak = student's (0.1)
  CUDA_VISIBLE_DEVICES=6 python stage0/teacher_gap.py --cfg_scale 2.0
"""
import argparse

import numpy as np
import torch
from safetensors.torch import load_file

from common import (base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs, rel,
                    load_hq_u8, to_uint8, color_fix, write_json)
from looped_eval.pipeline import build_model, load_run_args, VOSR

METRICS = ['psnr_y', 'psnr_rgb', 'ssim_y', 'ssim_rgb', 'lpips', 'dists', 'musiq']


def main():
    p = base_parser(None)
    p.add_argument('--teacher', default='preset/ckpts/VOSR_0.5B_ms')
    p.add_argument('--teacher_steps', type=int, default=25)
    p.add_argument('--cfg_scale', type=float, default=0.5)
    p.add_argument('--weak_strength', type=float, default=None,
                   help="default: the student's weak_cond_strength_aelq (distillation target)")
    a = p.parse_args()
    w, j, tag = resolve_checkpoint(a.ckpt)
    pipe = Pipeline(w, j, a.device)
    if a.weak_strength is None:
        a.weak_strength = float(pipe.args.weak_cond_strength_aelq)
    if a.out is None:
        a.out = (f'/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/'
                 f'teacher_gap_cfg{a.cfg_scale:g}_weak{a.weak_strength:g}.json')
    tw, tj, ttag = resolve_checkpoint(a.teacher)
    targs = load_run_args(tj)
    targs.weak_cond_strength_aelq_list = [a.weak_strength, a.weak_strength]  # sampler uses their mean
    teacher = build_model(targs, load_file(tw), auxiliary_time_cond=False).to(a.device).eval()
    teacher.forward = teacher.forward_flexible
    tvosr = VOSR(time_dist=targs.time_dist, cfg_ratio=targs.cfg_ratio, cfg_scale=a.cfg_scale,
                 interp_type=targs.interp_type, accelerator=argparse.Namespace(device=torch.device(a.device)),
                 t_start=getattr(targs, 't_start', 0.0), t_end=getattr(targs, 't_end', 1.0), args=targs)
    from looped_eval.metrics import Metrics
    metrics = Metrics(METRICS, a.device)
    acc = {}
    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
        inputs, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
        hq = load_hq_u8([q[2] for q in batch])
        with torch.no_grad():
            zs, _ = pipe.sample(lq_latent, z_fea, noise, 1, 1)
            zt = tvosr.sample_multistep_fm(teacher, lq_latent, venc_fea=z_fea,
                                           n_steps=a.teacher_steps, noise=noise)
        imgs = {}
        for name, zz in (('student', zs), ('teacher', zt)):
            outs = to_uint8(pipe.decode(zz))
            imgs[name] = [color_fix(o, inp, a.color_fix) for o, inp in zip(outs, inputs)]
        r = acc.setdefault(ds, {'student': {k: [] for k in METRICS}, 'teacher': {k: [] for k in METRICS},
                                'latent_rel_student_to_teacher': [], 'psnr_y_student_vs_teacher': [],
                                'lpips_student_vs_teacher': []})
        for name in ('student', 'teacher'):
            s = metrics(imgs[name], hq)
            for k in METRICS:
                r[name][k].extend(s[k])
        st = metrics(imgs['student'], imgs['teacher'], ['psnr_y', 'lpips'])
        r['psnr_y_student_vs_teacher'].extend(st['psnr_y'])
        r['lpips_student_vs_teacher'].extend(st['lpips'])
        r['latent_rel_student_to_teacher'].extend(rel(zs, zt).tolist())
        print(ds, idx[-1] + 1, flush=True)
    out = {'student': tag, 'teacher': ttag, 'teacher_steps': a.teacher_steps, 'cfg_scale': a.cfg_scale,
           'weak_cond_strength_effective': float(np.mean(targs.weak_cond_strength_aelq_list)),
           'seed': a.seed, 'color_fix': a.color_fix, 'data': a.data, 'per_dataset': {}}
    for ds, r in acc.items():
        out['per_dataset'][ds] = {
            'n_images': len(r['latent_rel_student_to_teacher']),
            'student': {k: float(np.mean(v)) for k, v in r['student'].items()},
            'teacher': {k: float(np.mean(v)) for k, v in r['teacher'].items()},
            **{k: float(np.mean(r[k])) for k in ('latent_rel_student_to_teacher',
                                                 'psnr_y_student_vs_teacher', 'lpips_student_vs_teacher')},
        }
    write_json(a.out, out)


if __name__ == '__main__':
    main()
