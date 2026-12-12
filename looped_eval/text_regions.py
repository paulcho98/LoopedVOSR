"""Ground-truth text regions (polygons) for the text benchmarks, as masks.

Annotation format (both files): {stem: {"blur_category": str, "0": {"text_instances": [
    {"bbox": [x0, y0, x1, y1], "text": str, "polygon": [[x, y], ...]}, ...]}}}
in HQ (512x512) pixel coordinates. SA-Text test: 1000 crops, 2206 instances; Real-Text: 847 crops,
1857 instances; every crop has at least one instance.
"""
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

_NV = '/mnt/nvme1n1/unit_dataset'
ANNOTATIONS = {
    'satext_lv1': f'{_NV}/satext/test_ann.json',
    'satext_lv2': f'{_NV}/satext/test_ann.json',
    'satext_lv3': f'{_NV}/satext/test_ann.json',
    'realtext': f'{_NV}/real_text/realtext_ann.json',
}
_CACHE = {}


def load_annotations(dataset):
    """{stem: [instance dict, ...]} or None for datasets without text annotations."""
    path = ANNOTATIONS.get(dataset)
    if path is None:
        return None
    if path not in _CACHE:
        with open(path) as f:
            raw = json.load(f)
        _CACHE[path] = {stem: [t for k, v in rec.items() if isinstance(v, dict)
                               for t in v.get('text_instances', [])] for stem, rec in raw.items()}
    return _CACHE[path]


def instances_for(dataset, stems):
    """Per stem, the annotated instances; asserts every stem is annotated."""
    ann = load_annotations(dataset)
    if ann is None:
        return None
    missing = [s for s in stems if s not in ann]
    assert not missing, f'{dataset}: no annotation for {missing[:3]} ({os.path.basename(ANNOTATIONS[dataset])})'
    return [ann[s] for s in stems]


def polygon_mask(instances, size=512):
    """float32 (size, size) array, 1 inside any instance polygon (PIL polygon fill, outline included)."""
    img = Image.new('L', (size, size), 0)
    draw = ImageDraw.Draw(img)
    for t in instances:
        pts = [(float(x), float(y)) for x, y in t['polygon']]
        if len(pts) >= 3:
            draw.polygon(pts, fill=1)
    return np.asarray(img, dtype=np.float32)


def token_coverage(pixel_mask, grid=32):
    """Fraction of each token's pixel block covered by text: (grid, grid) array in [0, 1]."""
    size = pixel_mask.shape[0]
    assert pixel_mask.shape == (size, size) and size % grid == 0, pixel_mask.shape
    m = torch.from_numpy(pixel_mask)[None, None]
    return F.avg_pool2d(m, size // grid)[0, 0].numpy()
