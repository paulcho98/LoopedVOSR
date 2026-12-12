"""Print every finished unit under an eval dir as one table row (mean metrics).

  python -m looped_eval.summarize /mnt/sdf/hyunbin/LoopedVOSR/eval [--metrics psnr_y ssim_y lpips ...]
"""
import argparse
import glob
import json
import os


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root')
    p.add_argument('--metrics', nargs='+',
                   default=['psnr_y', 'psnr_rgb', 'ssim_y', 'ssim_rgb', 'lpips', 'dists', 'musiq', 'niqe', 'maniqa'])
    a = p.parse_args()
    print('tag dataset seed steps loops fix n ' + ' '.join(a.metrics) + ' sec/img')
    for f in sorted(glob.glob(os.path.join(a.root, '*', '*', '*.summary.json'))):
        s = json.load(open(f))
        vals = [s['metrics'].get(m) for m in a.metrics]
        print(s['tag'], s['dataset'], s['seed'], s['n_steps'], s['n_loops'], s['color_fix'], s['n_images'],
              ' '.join('-' if v is None else f'{v:.4f}' for v in vals), f"{s['sec_per_image']:.3f}")


if __name__ == '__main__':
    main()
