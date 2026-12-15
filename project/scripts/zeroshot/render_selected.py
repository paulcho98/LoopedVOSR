"""Re-render selected pairs of finished asr.eval_asr units at several K and write contact sheets (GPU).

Processing is the evaluator's own: the selected pairs go through asr.eval_asr.run_unit (LR load and single
resize, canvas, encode, noise from the stored noise_index via looped_eval.noise.batch_noise, one step at K,
decode, crop, colour fix, metrics) with the same Pipeline / PipelineAdapter / Metrics the evaluator builds.
The only addition is a colour-fix wrapper that keeps a copy of each fixed image it returns. Nothing is
re-implemented.

Checks before rendering: the units exist for every requested K and validate (load_unit); the checkpoint
resolves to the units' weights and args.json SHA-256, weight kind and readout step; the protocol manifest
is the units' (fingerprint); the current evaluator code hash equals the units' (else refused unless
--allow_code_change). After rendering: |regenerated lpips - stored lpips| <= --tol (default 2e-3) for every
pair and K (also reported for psnr_y); the batch composition differs from the evaluation run, so tiny GPU
differences are possible; a larger difference means the regeneration is not the evaluated output.

Selection: --pair_ids, and/or --top_gains N / --top_losses N by the lpips gain from K=min to K=max of --K
(gain = lpips(Kmin) - lpips(Kmax), positive = better), read from the units.

Outputs under --out_dir/<family>/<scale>/: <pair>/lr_to_target.png (the model input before padding),
<pair>/K<k>.png (colour-fixed output, the scored image), <pair>/gt.png, <pair>/sheet.png
(LR resized to the target | K=... | GT, each tile --tile pixels, 0 = the target size), and render_report.json.

    cd <clone> && PYTHONPATH=. python <scripts>/render_selected.py --manifest <protocol.json> \
        --units <out_dir>/<tag>/<protocol> --family bicubic --scale x8 --top_gains 4 --top_losses 4 \
        --ckpt <run dir> --step 15000 --weights ema --seed 0 --K 1 2 4 --out_dir <dir> [--tile 512] [--batch_size 4]

    PYTHONPATH=<clone> python render_selected.py --self_test     # CPU, stub model, under $TMPDIR
"""
import argparse
import json
import os
import sys

import numpy as np


def unit_summary(units_root, family, scale, seed, K, cf):
    return os.path.join(units_root, family, scale, f'seed{seed}_K{K}_{cf}.summary.json')


def load_units(units_root, family, scale, seed, ks, cf):
    from asr.eval_asr import load_unit
    out = {}
    for K in ks:
        man, rows = load_unit(unit_summary(units_root, family, scale, seed, K, cf))
        got = {'K': man['K'], 'seed': man['seed'], 'color_fix': man['color_fix'], 'family': man['family'],
               'scale_id': man['scale_id']}
        want = {'K': K, 'seed': seed, 'color_fix': cf, 'family': family, 'scale_id': scale}
        if got != want:   # a valid unit in the wrong slot (R1 ZS-05)
            raise SystemExit(f'unit in the K={K} slot of {family}/{scale} is {got}, expected {want}')
        out[K] = (man, {r['pair_id']: r for r in rows})
    ident = {k: {json.dumps(out[K][0][k]) for K in ks} for k in
             ('weights_sha256', 'args_json_sha256', 'weights_kind', 'readout_step', 'protocol_fingerprint',
              'evaluator_code_sha256', 'pairs_sha256', 'color_fix', 'seed')}
    bad = [k for k, v in ident.items() if len(v) != 1]
    if bad:
        raise SystemExit(f'units differ across K in {bad}')
    return out


def select(units, ks, pair_ids=(), top_gains=0, top_losses=0):
    """Ordered list of pair IDs: explicit IDs first, then the largest and the smallest lpips gains Kmin->Kmax."""
    k0, k1 = min(ks), max(ks)
    rows0, rows1 = units[k0][1], units[k1][1]
    for pid in pair_ids:
        if pid not in rows0:
            raise SystemExit(f'{pid} is not in the units')
    gains = sorted(((rows0[p]['lpips'] - rows1[p]['lpips'], p) for p in rows0), key=lambda t: (-t[0], t[1]))
    sel = list(pair_ids)
    for _, p in gains[:top_gains]:
        if p not in sel:
            sel.append(p)
    for _, p in gains[::-1][:top_losses]:
        if p not in sel:
            sel.append(p)
    if not sel:
        raise SystemExit('nothing selected (give --pair_ids, --top_gains or --top_losses)')
    return sel, {p: g for g, p in gains}


def regenerate(adapter, metrics, pairs, seed, ks, cf, metric_names, batch_size):
    """{K: (rows, {pair_id: fixed uint8 image})} through asr.eval_asr.run_unit, unchanged."""
    from asr.eval_asr import run_unit
    from looped_eval.noise import batch_noise
    from looped_eval.pipeline import color_fix
    if len({tuple(p['hr_hw']) for p in pairs}) != 1:
        raise SystemExit('selected pairs must share one target size (one family/scale cell)')
    noise_fn = lambda s, idx, shape: batch_noise(s, idx, shape)   # as asr.eval_asr.evaluate's default
    out = {}
    for K in ks:
        kept = []

        def keep(sr, inp, mode):
            f = color_fix(sr, inp, mode)
            kept.append(np.array(f, copy=True))
            return f
        rows = run_unit(adapter, metrics, pairs, seed, K, cf, metric_names, batch_size, keep, noise_fn)
        if len(kept) != len(pairs):
            raise RuntimeError(f'{len(kept)} images kept for {len(pairs)} pairs')
        # one target size -> run_unit processes the pairs in the given order, batch after batch
        out[K] = (rows, {p['pair_id']: im for p, im in zip(pairs, kept)})
    return out


def _font(size):
    from PIL import ImageFont
    for path in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', '/usr/share/fonts/dejavu/DejaVuSans.ttf'):
        if os.path.isfile(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def contact_sheet(tiles, labels, title, tile):
    """tiles: HxWx3 uint8 arrays (all the target size); labels: one string per tile; tile 0 = target size."""
    from PIL import Image, ImageDraw
    h, w = tiles[0].shape[:2]
    tw, th = (w, h) if tile <= 0 else (tile, round(h * tile / w))
    fs = max(12, tw // 28)
    lab_h, tit_h = int(fs * 2.6), int(fs * 1.8)
    sheet = Image.new('RGB', (tw * len(tiles), th + lab_h + tit_h), 'white')
    d = ImageDraw.Draw(sheet)
    d.text((6, 3), title, fill='black', font=_font(fs))
    for i, (t, lab) in enumerate(zip(tiles, labels)):
        im = Image.fromarray(t)
        if (tw, th) != (w, h):
            im = im.resize((tw, th), Image.LANCZOS)
        sheet.paste(im, (i * tw, tit_h + lab_h))
        for j, line in enumerate(lab.split('\n')):
            d.text((i * tw + 4, tit_h + j * int(fs * 1.25)), line, fill='black', font=_font(fs))
    return sheet


def write_outputs(out_dir, pairs, regen, units, ks, gains, tile, tol, family, scale):
    from PIL import Image
    from asr.eval_asr import load_to_target, safe
    base = os.path.join(out_dir, family, scale)
    os.makedirs(base, exist_ok=True)
    report, worst = [], 0.0
    for p in pairs:
        pid = p['pair_id']
        d = os.path.join(base, safe(pid).replace('#', '_'))
        os.makedirs(d, exist_ok=True)
        lr = np.asarray(load_to_target(p['lr_path'], p['hr_hw']))
        with Image.open(p['hr_path']) as im:
            gt = np.asarray(im.convert('RGB'))
        Image.fromarray(lr).save(os.path.join(d, 'lr_to_target.png'))
        Image.fromarray(gt).save(os.path.join(d, 'gt.png'))
        rec = {'pair_id': pid, 'crop_id': p['crop_id'], 'noise_index': p['noise_index'], 'lpips_gain': gains.get(pid), 'K': {}}
        tiles, labels = [lr], [f'LR {p["lr_hw"][0]}x{p["lr_hw"][1]} -> {p["hr_hw"][0]} (bicubic)']
        for K in ks:
            rows, imgs = regen[K]
            row = next(r for r in rows if r['pair_id'] == pid)
            stored = units[K][1][pid]
            dl, dp = abs(row['lpips'] - stored['lpips']), abs(row['psnr_y'] - stored['psnr_y'])
            worst = max(worst, dl)
            rec['K'][str(K)] = {'lpips': row['lpips'], 'lpips_stored': stored['lpips'], 'lpips_absdiff': dl,
                                'psnr_y': row['psnr_y'], 'psnr_y_stored': stored['psnr_y'], 'psnr_y_absdiff': dp}
            Image.fromarray(imgs[pid]).save(os.path.join(d, f'K{K}.png'))
            tiles.append(imgs[pid])
            labels.append(f'K={K}  lpips {stored["lpips"]:.4f}\npsnr_y {stored["psnr_y"]:.2f}')
        tiles.append(gt)
        labels.append('ground truth')
        title = f'{pid}   (noise index {p["noise_index"]}; lpips gain K{min(ks)}->K{max(ks)} {rec["lpips_gain"]:+.4f})'
        contact_sheet(tiles, labels, title, tile).save(os.path.join(d, 'sheet.png'))
        report.append(rec)
    ok = worst <= tol
    with open(os.path.join(base, 'render_report.json'), 'w') as f:
        json.dump({'ok': ok, 'tol_lpips': tol, 'max_lpips_absdiff': worst, 'pairs': report}, f, indent=1)
    return ok, worst, base


def run(a, adapter=None, metrics=None):
    from asr.protocol import load_protocol
    from asr.eval_asr import evaluator_code_sha256, resolve_checkpoint_literal
    ks = sorted(set(a.K))
    units = load_units(a.units, a.family, a.scale, a.seed, ks, a.color_fix)
    man = units[ks[0]][0]
    protocol = load_protocol(a.manifest)
    if protocol['fingerprint'] != man['protocol_fingerprint']:
        raise SystemExit('the units were evaluated on another protocol manifest')
    if evaluator_code_sha256() != man['evaluator_code_sha256'] and not a.allow_code_change:
        raise SystemExit('the evaluator code changed since the units were written (pass --allow_code_change to render anyway)')
    sel, gains = select(units, ks, a.pair_ids or (), a.top_gains, a.top_losses)
    cell = [p for p in protocol['pairs'] if p['family'] == a.family and p['scale_id'] == a.scale]
    from asr.eval_asr import pairs_sha256
    if not cell or pairs_sha256(cell) != man['pairs_sha256']:
        raise SystemExit(f'the units\' pair digest is not that of protocol cell {a.family}/{a.scale}')
    by_id = {p['pair_id']: p for p in cell}
    pairs = [by_id[pid] for pid in sel]
    if adapter is None:
        from asr.provenance import file_sha256
        from looped_eval.pipeline import Pipeline
        from looped_eval.metrics import Metrics
        from asr.eval_asr import PipelineAdapter
        weight_path, args_json, _ = resolve_checkpoint_literal(a.ckpt, a.step, a.weights)
        got = {'weights_sha256': file_sha256(weight_path), 'args_json_sha256': file_sha256(args_json),
               'weights_kind': a.weights, 'readout_step': a.step if a.step is not None else 'released'}
        diff = [k for k, v in got.items() if man[k] != v]
        if diff:
            raise SystemExit(f'checkpoint differs from the units in {diff}')
        adapter = PipelineAdapter(Pipeline(weight_path, args_json, a.device))
        metrics = Metrics(['lpips', 'psnr_y'], a.device)
    print(f'rendering {len(pairs)} pairs of {a.family}/{a.scale} at K={ks}: {sel}', flush=True)
    regen = regenerate(adapter, metrics, pairs, a.seed, ks, a.color_fix, ['lpips', 'psnr_y'], a.batch_size)
    ok, worst, base = write_outputs(a.out_dir, pairs, regen, units, ks, gains, a.tile, a.tol, a.family, a.scale)
    print(f'max |lpips regenerated - stored| = {worst:.2e} (tol {a.tol}); outputs in {base}')
    if not ok:
        raise SystemExit('RENDER MISMATCH: regenerated lpips differs from the stored value beyond the tolerance')
    print('RENDER OK')
    return base


def _cleanup(base):
    """Removes the self-test's own files by suffix (.png .json .jsonl .lock), then its empty folders."""
    for d, _, files in sorted(os.walk(base), key=lambda t: -len(t[0])):
        for f in files:
            if f.endswith(('.png', '.json', '.jsonl', '.lock')):
                os.remove(os.path.join(d, f))
        try:
            os.rmdir(d)
        except OSError:
            print(f'left in place (not empty): {d}')


def self_test(keep=False):
    """CPU: stub model through the real asr.eval_asr.evaluate (writes units) and then this renderer on the
    one-crop 1024 protocol; regenerated metrics must equal the stored ones exactly; sheet at tile 512."""
    import tempfile
    import torch
    import torch.nn.functional as F
    from asr.eval_asr import evaluate
    from asr.protocol import load_protocol
    from looped_eval.pipeline import color_fix   # noqa: F401  (imports must work on CPU)

    class Model:
        is_looped = True

    class Stub:
        model = Model()

        def encode_tensor(self, lq):
            lat = F.avg_pool2d(lq, 8)
            return torch.cat([lat, lat.mean(1, keepdim=True)], 1), [torch.zeros(lq.shape[0], 4, 8)]

        def sample(self, lat, z, noise, n_steps, n_loops):
            return lat + 0.01 * n_loops + 0.05 * noise, None

        def decode(self, latent):
            return F.interpolate(latent[:, :3], scale_factor=8, mode='nearest').clamp(-1, 1)

    def stub_metrics(sr, hq, names):
        return {n: [float(np.abs(s.astype(float) - h.astype(float)).mean() / 255.0 + (10 if n == 'psnr_y' else 0))
                    for s, h in zip(sr, hq)] for n in names}
    proto_path = '/mnt/sdf/hyunbin/LoopedVOSR/eval/zeroshot_scale/protocols/realce1_1024/protocol.json'
    protocol = load_protocol(proto_path)
    base = tempfile.mkdtemp(prefix='render_selftest_', dir=os.environ.get('TMPDIR'))
    info = {'weights_sha256': 'a' * 64, 'args_json_sha256': 'b' * 64, 'weights_kind': 'ema', 'readout_step': 15000}
    evaluate(protocol, Stub(), stub_metrics, os.path.join(base, 'eval'), 'tag', [0], [1, 2, 4], ['adain'], info,
             lambda s: ['lpips', 'psnr_y'], 2, ['bicubic'], ['x4', 'x8'])
    a = argparse.Namespace(manifest=proto_path, units=os.path.join(base, 'eval', 'tag', 'controlled'), family='bicubic',
                           scale='x8', seed=0, K=[1, 2, 4], color_fix='adain', pair_ids=None, top_gains=1, top_losses=1,
                           allow_code_change=False, batch_size=2, out_dir=os.path.join(base, 'render'), tile=512, tol=0.0)
    out = run(a, adapter=Stub(), metrics=stub_metrics)
    rep = json.load(open(os.path.join(out, 'render_report.json')))
    assert rep['ok'] and rep['max_lpips_absdiff'] == 0.0 and len(rep['pairs']) == 1, rep
    from PIL import Image
    from asr.eval_asr import safe
    d = os.path.join(out, safe(rep['pairs'][0]['pair_id']).replace('#', '_'))
    with Image.open(os.path.join(d, 'sheet.png')) as sheet:
        assert sheet.size[0] == 512 * 5, sheet.size
    k4 = np.asarray(Image.open(os.path.join(d, 'K4.png')))
    assert k4.shape == (1024, 1024, 3)
    # misplaced units must be refused (ZS-05): the K=4 unit in the K=2 slot, then the x4 unit in the x8 slot
    udir = os.path.join(a.units, 'bicubic')

    def misplace(src, dst):
        saved = {}
        for ext in ('.jsonl', '.summary.json'):
            with open(dst + ext) as f:
                saved[ext] = f.read()
            with open(src + ext) as f, open(dst + ext, 'w') as g:
                g.write(f.read())
        try:
            run(a, adapter=Stub(), metrics=stub_metrics)
            raise AssertionError(f'a misplaced unit {src} -> {dst} was accepted')
        except SystemExit as e:
            print(f'  refused as expected: {e}')
        for ext, text in saved.items():
            with open(dst + ext, 'w') as g:
                g.write(text)
    misplace(os.path.join(udir, 'x8', 'seed0_K4_adain'), os.path.join(udir, 'x8', 'seed0_K2_adain'))
    misplace(os.path.join(udir, 'x4', 'seed0_K1_adain'), os.path.join(udir, 'x8', 'seed0_K1_adain'))
    run(a, adapter=Stub(), metrics=stub_metrics)   # restored: accepted again (re-renders into the same folder)
    if keep:
        print(f'outputs left in {base}')
    else:
        _cleanup(base)
    print('SELF-TEST PASSED')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--manifest')
    p.add_argument('--units', help='<out_dir>/<tag>/<protocol> as asr.eval_asr writes it')
    p.add_argument('--family')
    p.add_argument('--scale')
    p.add_argument('--pair_ids', nargs='*', default=None)
    p.add_argument('--top_gains', type=int, default=0)
    p.add_argument('--top_losses', type=int, default=0)
    p.add_argument('--ckpt')
    p.add_argument('--step', type=int, default=None)
    p.add_argument('--weights', choices=['ema', 'raw'], default='ema')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--K', nargs='+', type=int, default=[1, 2, 4])
    p.add_argument('--color_fix', default='adain')
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--tile', type=int, default=0, help='sheet tile side in pixels; 0 = target size')
    p.add_argument('--tol', type=float, default=2e-3)
    p.add_argument('--allow_code_change', action='store_true')
    p.add_argument('--device', default='cuda')
    p.add_argument('--out_dir')
    p.add_argument('--self_test', action='store_true')
    p.add_argument('--keep', action='store_true', help='self-test: keep its outputs for inspection')
    a = p.parse_args(argv)
    if a.self_test:
        self_test(a.keep)
        return 0
    for k in ('manifest', 'units', 'family', 'scale', 'ckpt', 'out_dir'):
        if getattr(a, k) is None:
            p.error(f'--{k} is required')
    run(a)
    return 0


if __name__ == '__main__':
    sys.exit(main())
