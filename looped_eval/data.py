"""Benchmark definitions and LQ/HQ pairing.

Each dataset is (LQ dir, HQ dir, upscale factor applied to the LQ image, expected pair count).
Pairs are matched by filename stem; the pair list is sorted by stem, and the position in that
sorted list is the image index used for noise (looped_eval.noise).
"""
import os

IMG_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}

_NV = '/mnt/nvme1n1/unit_dataset'
DATASETS = {
    'satext_lv1': (f'{_NV}/satext_test_level_deg/lv1', f'{_NV}/satext/test', 4, 1000),
    'satext_lv2': (f'{_NV}/satext_test_level_deg/lv2', f'{_NV}/satext/test', 4, 1000),
    'satext_lv3': (f'{_NV}/satext_test_level_deg/lv3', f'{_NV}/satext/test', 4, 1000),
    'realtext': (f'{_NV}/real_text/LQ', f'{_NV}/real_text/HQ', 4, 847),
    'realsr': ('/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_LR',
               '/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR', 4, 100),
    # ScreenSR ships LR already at 512x512 (same size as HR), so the upscale factor is 1.
    'screensr': ('/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/LR_512',
                 '/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512', 1, 130),
}


def _stem_map(folder):
    out = {}
    for f in os.listdir(folder):
        stem, ext = os.path.splitext(f)
        if ext.lower() in IMG_EXTENSIONS:
            assert stem not in out, f'duplicate stem {stem!r} in {folder}'
            out[stem] = os.path.join(folder, f)
    return out


def list_pairs(lq_dir, hq_dir, expected=None):
    """Return [(stem, lq_path, hq_path)] sorted by stem. Asserts a full 1:1 pairing."""
    lq, hq = _stem_map(lq_dir), _stem_map(hq_dir)
    only_lq, only_hq = sorted(set(lq) - set(hq)), sorted(set(hq) - set(lq))
    assert not only_lq and not only_hq, (
        f'unpaired files: {len(only_lq)} LQ-only (e.g. {only_lq[:3]}), '
        f'{len(only_hq)} HQ-only (e.g. {only_hq[:3]}) in {lq_dir} vs {hq_dir}')
    if expected is not None:
        assert len(lq) == expected, f'{lq_dir}: expected {expected} pairs, found {len(lq)}'
    return [(s, lq[s], hq[s]) for s in sorted(lq)]


def dataset_pairs(name):
    lq_dir, hq_dir, scale, n = DATASETS[name]
    return list_pairs(lq_dir, hq_dir, n), scale
