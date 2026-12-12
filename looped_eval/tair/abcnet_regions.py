"""ABCNet v2's own recogniser driven by ground-truth text regions (runs INSIDE the abcnet_tair env).

Started like launch.py: `<abcnet_tair python> -I abcnet_regions.py ...` from a private working directory,
with the same process-local path translation and no bytecode. Steps:
  1. Build the protocol's model from its config and checkpoint (their tools/train_net.py: setup,
     Trainer.build_model, AdetCheckpointer), eval mode.
  2. Read the exported images through the protocol's own test loader (Trainer.build_test_loader on the
     runtime-registered dataset), so the images reach the network exactly as in the protocol:
     detectron2 DatasetMapper(is_train=False), BGR, ResizeShortestEdge(MIN_SIZE_TEST=1000,
     MAX_SIZE_TEST=1824) from configs/BAText/Base-BAText.yaml -> 512 x 512 becomes 1000 x 1000;
     model.preprocess_image normalises and pads bottom/right to the backbone's size divisibility
     (ImageList.from_tensors), which does not move coordinates.
  3. For each ground-truth instance (our annotation file, instance i = protocol gt_idx i), fit the
     Bezier control points (bezier.py), scale them by (input width / 512, input height / 512) taken
     from the loaded tensor, and pass them as the proposals' `top_feat`.
  4. Run model.backbone and model.roi_heads (TextHead.forward, inference branch: coordconv mask head,
     BezierAlign pooler, tower, attention recogniser) with those proposals.
  5. Decode each instance's `recs` with the protocol's own TextEvaluator.decode (96-character set,
     index 95 -> '口', 96 = end/pad skipped, the whole 25-step sequence kept, exactly as in the
     protocol's text_results.json; the ABCNet v2 evaluator does not strip non-ASCII).
     Confidence: the protocol has none for a given region (its score is the detector's). We record
     the geometric mean of the decoder's per-step max probability over the steps up to and including
     the first end token (log-probabilities captured by a forward hook on the attention decoder).
Writes one JSON line per instance: stem, gt_idx, gt_text, polygon (as read from the annotations), pred,
confidence, rec (indices), bezier (network-input coordinates), fit_rms, fit_max, poor_fit, vertical,
reversed; and <out>.images.json: the processed images, limit, device and whether the output is
reportable. CPU mode (--device cpu --cpu_smoke) is a smoke test of decoding and plumbing only: the CPU
BezierAlign forward (adet/layers/csrc/BezierAlign/BezierAlign_cpu.cpp) omits the aligned -0.5 offset
that BezierAlign_cuda.cu applies (BezierAlign defaults to aligned=True), shifting the sampled features
by half a feature pixel, so CPU output is never reportable.
Python 3.8 compatible.
"""
import argparse
import importlib.util
import json
import math
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    """Our helper modules, loaded by path so nothing is added to sys.path (no shadowing)."""
    spec = importlib.util.spec_from_file_location('lvosr_' + name, os.path.join(HERE, name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EOS = 96  # MODEL.BATEXT.VOC_SIZE: end/pad index of the attention decoder (output size VOC_SIZE + 1)


def confidence(logp_steps, eos=EOS):
    """Geometric mean of the per-step max probability up to and including the first end token.
    logp_steps: list of per-step lists of log-probabilities (one vector per step)."""
    tot, n = 0.0, 0
    for lp in logp_steps:
        k = max(range(len(lp)), key=lambda i: lp[i])
        tot += lp[k]
        n += 1
        if k == eos:
            break
    return math.exp(tot / n) if n else 0.0


def syncbn_to_bn(module):
    """CPU only: SyncBatchNorm refuses CPU tensors even in eval mode. In eval mode both compute
    batch_norm with the running statistics, so swapping in BatchNorm2d with the same parameters and
    buffers leaves the outputs unchanged."""
    import torch
    for name, child in module.named_children():
        if isinstance(child, torch.nn.SyncBatchNorm):
            bn = torch.nn.BatchNorm2d(child.num_features, child.eps, child.momentum, child.affine,
                                      child.track_running_stats)
            bn.load_state_dict(child.state_dict())
            bn.eval()
            setattr(module, name, bn)
        else:
            syncbn_to_bn(child)
    return module


def main():
    p = argparse.ArgumentParser()
    for k in ('repo', 'config', 'weights', 'name', 'coco_json', 'image_root', 'annotations', 'output_dir', 'out'):
        p.add_argument('--' + k, required=True)
    p.add_argument('--remap', default=None, metavar='OLD=NEW')
    p.add_argument('--device', default='cuda')
    p.add_argument('--cpu_smoke', action='store_true',
                   help='required for --device cpu: smoke test only, output marked not reportable '
                        '(BezierAlign_cpu.cpp forward omits the aligned -0.5 shift the CUDA kernel applies)')
    p.add_argument('--limit', type=int, default=None, help='first N images only (smoke)')
    p.add_argument('--dump_fixture', default=None, help='write rec indices + per-step log-probs (tests)')
    a = p.parse_args()
    if a.device == 'cpu' and not a.cpu_smoke:
        p.error('--device cpu is a smoke test only: pass --cpu_smoke')
    launch = _load('launch')
    bez = _load('bezier')
    if a.remap:
        old, new = a.remap.split('=', 1)
        launch.install_remap(old, new)
    sys.path.insert(0, a.repo)
    assert os.path.realpath(os.getcwd()) != os.path.realpath(a.repo), 'run from a private working directory'

    spec = importlib.util.spec_from_file_location('tair_train_net', os.path.join(a.repo, 'tools', 'train_net.py'))
    tn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tn)
    import torch
    import adet
    from adet.checkpoint import AdetCheckpointer
    from adet.data.builtin import metadata_text
    from adet.data.datasets.text import register_text_instances
    from adet.evaluation.text_evaluation_all import TextEvaluator
    from detectron2.engine import default_argument_parser
    from detectron2.structures import Instances
    assert os.path.realpath(adet.__file__).startswith(os.path.realpath(a.repo))
    register_text_instances(a.name, metadata_text, a.coco_json, a.image_root)
    args = default_argument_parser().parse_args(
        ['--eval-only', '--config-file', a.config, 'DATASETS.TEST', "('%s',)" % a.name,
         'MODEL.WEIGHTS', a.weights, 'OUTPUT_DIR', a.output_dir, 'MODEL.DEVICE', a.device])
    cfg = tn.setup(args)
    assert cfg.MODEL.BATEXT.VOC_SIZE == EOS and cfg.MODEL.BATEXT.USE_AET, 'unexpected recogniser config'
    model = tn.Trainer.build_model(cfg)
    AdetCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(cfg.MODEL.WEIGHTS, resume=False)
    model.eval()
    if a.device == 'cpu':
        syncbn_to_bn(model)
    evaluator = TextEvaluator(a.name, cfg, False, a.output_dir)  # for its decode() only

    steps = []
    model.roi_heads.recognizer.attention.register_forward_hook(
        lambda m, inp, out: steps.append(out[0].detach().float().cpu()))

    with open(a.annotations) as f:
        ann = json.load(f)
    loader = tn.Trainer.build_test_loader(cfg, a.name)
    fixture = []
    n_img = 0
    processed = []
    with open(a.out + '.tmp', 'w') as fout, torch.no_grad():
        for batch in loader:
            assert len(batch) == 1
            inp = batch[0]
            stem = inp['image_id']
            inst = [t for k, v in ann[stem].items() if isinstance(v, dict) for t in v.get('text_instances', [])]
            _, H, W = inp['image'].shape
            sx, sy = W / float(inp['width']), H / float(inp['height'])
            fitted = [bez.polygon_to_bezier(t['polygon']) for t in inst]
            top = torch.tensor([bez.scale_bezier(b, sx, sy) for b, _ in fitted], dtype=torch.float32,
                               device=model.device)
            images = model.preprocess_image(batch)
            features = model.backbone(images.tensor)
            prop = Instances(images.image_sizes[0])
            prop.top_feat = top
            del steps[:]
            results, _ = model.roi_heads(images, features, [prop], None)
            recs = results[0].recs.cpu()
            assert recs.shape[0] == len(inst) and len(steps) == recs.shape[1], (recs.shape, len(steps))
            lp = torch.stack(steps, 0)  # (25 steps, N, 97)
            assert torch.equal(lp.argmax(-1).t().to(recs.dtype), recs), 'hooked log-probs disagree with recs'
            for i, (t, (b, info)) in enumerate(zip(inst, fitted)):
                row = {'stem': stem, 'gt_idx': i, 'gt_text': t['text'], 'polygon': t['polygon'],
                       'pred': evaluator.decode(recs[i]),
                       'confidence': confidence(lp[:, i].tolist()), 'rec': [int(c) for c in recs[i]],
                       'bezier': [float(v) for v in top[i].cpu()], 'scale': [sx, sy], **info}
                fout.write(json.dumps(row, ensure_ascii=False) + '\n')
                if a.dump_fixture and len(fixture) < 8:
                    fixture.append({'rec': row['rec'], 'logp': lp[:, i].tolist(), 'pred': row['pred'],
                                    'confidence': row['confidence']})
            n_img += 1
            processed.append(stem)
            if a.limit and n_img >= a.limit:
                break
    if n_img == 0:
        sys.exit('ABCNET_REGIONS_FAILED: no image was processed')
    # manifest of what was processed: the collector validates the rows against it
    with open(a.out + '.images.json.tmp', 'w') as f:
        json.dump({'images': processed, 'limit': a.limit, 'device': a.device,
                   'reportable': a.device != 'cpu'}, f)
    os.replace(a.out + '.images.json.tmp', a.out + '.images.json')
    os.replace(a.out + '.tmp', a.out)
    if a.dump_fixture:
        with open(a.dump_fixture, 'w') as f:
            json.dump({'ctlabels': evaluator.CTLABELS, 'voc_size': evaluator.voc_size, 'items': fixture}, f)
    print('ABCNET_REGIONS_DONE images=%d out=%s' % (n_img, a.out), flush=True)


if __name__ == '__main__':
    main()
