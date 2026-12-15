"""Crop lists (asr_eval_crops format) for the zero-shot scale study of the x4-trained looped checkpoint.

The format is the one asr.manifest.eval_crops writes and asr.protocol.make_controlled reads
({kind, manifest_version, split, seed, crop, crops_per_scene, source_manifest_fingerprint, crops, fingerprint},
crop = {crop_id, source_id, path, yx, size, noise_index}). The clone's own helpers are used for the
fingerprint (asr.manifest.canonical_sha256) and the noise-index check (asr.manifest.check_noise_indices).

make_controlled reads only ``crops`` and ``fingerprint``; nothing in the clone reads
``source_manifest_fingerprint`` (it names the DF2K source manifest there). Here it is the canonical SHA-256
of the scanned source list (folder, every candidate file with its byte size and height/width, the
selection rule), so it still identifies what the crops were selected from.

Lists (one crop per image, noise_index = position in the list, crop_id = file stem):
  satext100      first 100 files (sorted names) of SA-Text test; whole 512x512 image; source = stem
                 without the trailing _crop_<n>
  div2k92        StableSR DIV2K_V2_val gt: per scene (<scene>_pch_<n>.png), the file at the lower-median
                 position (index (n-1)//2) of the scene's sorted list; whole 512x512 patch; source = scene
  realce50       RealCE val/52mm: in sorted order, the first 50 images with both sides >= 1024; centre
                 512x512 crop; source = stem
  realce50_1024  the same 50 images, centre 1024x1024 crop (Part B, native 1024 target)
  realce1_1024   the first crop of realce50_1024 only (same noise index 0): Part B one-image smoke test

    PYTHONPATH=<clone> python make_crops.py --list satext100 --out <crops.json>
"""
import argparse
import json
import os
import re
import sys

SATEXT = '/mnt/nvme1n1/unit_dataset/satext/test'
DIV2K = '/mnt/sdb/text_restoration/StableSR_testsets/DIV2K_V2_val/gt'
REALCE = '/mnt/sdb/text_restoration/RealCE/val/52mm'
IMG_EXT = {'.png', '.jpg', '.jpeg'}
LISTS = ('satext100', 'div2k92', 'realce50', 'realce50_1024', 'realce1_1024')


def _scan(folder):
    """[(name, abs path, bytes, (h, w))] of the images directly in folder, sorted by name."""
    from PIL import Image
    out = []
    for f in sorted(os.listdir(folder)):
        if os.path.splitext(f)[1].lower() not in IMG_EXT:
            continue
        p = os.path.join(folder, f)
        with Image.open(p) as im:  # header only
            w, h = im.size
        out.append((f, os.path.abspath(p), os.path.getsize(p), (h, w)))
    return out


def _stem(name):
    return os.path.splitext(name)[0]


def _crop(name, path, hw, size, source_id, centre):
    h, w = hw
    if h < size or w < size:
        raise ValueError(f'{path}: {h}x{w} smaller than the {size} crop')
    if not centre and (h, w) != (size, size):
        raise ValueError(f'{path}: whole-image crop needs {size}x{size}, got {h}x{w}')
    y, x = ((h - size) // 2, (w - size) // 2) if centre else (0, 0)
    return {'crop_id': _stem(name), 'source_id': source_id, 'path': path, 'yx': [int(y), int(x)], 'size': size}


def satext100(scan):
    out = []
    for name, path, _, hw in scan[:100]:
        m = re.fullmatch(r'(.+)_crop_\d+', _stem(name))
        if not m:
            raise ValueError(f'{name}: no trailing _crop_<n>')
        out.append(_crop(name, path, hw, 512, m.group(1), centre=False))
    if len(out) != 100:
        raise ValueError(f'satext: {len(out)} files')
    return out, 'first 100 files in sorted name order; whole 512x512 image; source = stem without _crop_<n>'


def div2k92(scan):
    scenes = {}
    for rec in scan:
        m = re.fullmatch(r'(.+)_pch_(\d+)', _stem(rec[0]))
        if not m:
            raise ValueError(f'{rec[0]}: not <scene>_pch_<n>')
        scenes.setdefault(m.group(1), []).append(rec)
    out = []
    for sc in sorted(scenes):
        files = sorted(scenes[sc], key=lambda r: r[0])
        name, path, _, hw = files[(len(files) - 1) // 2]
        out.append(_crop(name, path, hw, 512, sc, centre=False))
    if len(out) != 92:
        raise ValueError(f'div2k: {len(out)} scenes, expected 92')
    return out, 'per scene, the file at index (n-1)//2 of its sorted file list (lower median); whole 512x512 patch'


def realce(scan, size, n=50):
    big = [r for r in scan if min(r[3]) >= 1024][:n]
    if len(big) != n:
        raise ValueError(f'realce: only {len(big)} images with both sides >= 1024')
    out = [_crop(name, path, hw, size, _stem(name), centre=True) for name, path, _, hw in big]
    return out, f'first {n} images (sorted names) with both sides >= 1024; centre {size}x{size} crop'


def build(list_name):
    """Returns the asr_eval_crops body for one list."""
    from asr.manifest import canonical_sha256, check_noise_indices, MANIFEST_VERSION
    folder = {'satext100': SATEXT, 'div2k92': DIV2K}.get(list_name, REALCE)
    scan = _scan(folder)
    if list_name == 'satext100':
        crops, rule = satext100(scan)
    elif list_name == 'div2k92':
        crops, rule = div2k92(scan)
    elif list_name == 'realce50':
        crops, rule = realce(scan, 512)
    elif list_name == 'realce50_1024':
        crops, rule = realce(scan, 1024)
    elif list_name == 'realce1_1024':
        crops, rule = realce(scan, 1024)
        crops, rule = crops[:1], rule + '; first crop only (smoke test)'
    else:
        raise ValueError(list_name)
    for i, c in enumerate(crops):
        c['noise_index'] = i
    ids = [c['crop_id'] for c in crops]
    if len(ids) != len(set(ids)):
        raise ValueError(f'{list_name}: duplicated crop IDs')
    check_noise_indices(crops)
    size = crops[0]['size']
    src = {'kind': 'zeroshot_source_list', 'folder': os.path.abspath(folder), 'rule': rule,
           'files': [[r[0], r[2], list(r[3])] for r in scan]}
    body = {'kind': 'asr_eval_crops', 'manifest_version': MANIFEST_VERSION, 'split': 'test', 'seed': 0, 'crop': size,
            'crops_per_scene': 1, 'source_manifest_fingerprint': canonical_sha256(src), 'crops': crops,
            'list_name': list_name, 'selection_rule': rule, 'source_folder': os.path.abspath(folder),
            'note': 'zero-shot scale study; crops are deterministic (no random draw), seed unused'}
    body['fingerprint'] = canonical_sha256({k: v for k, v in body.items() if k != 'fingerprint'})
    return body


def verify(body):
    """Re-checks a written list: fingerprint, noise indices, crop inside the image, one source per crop."""
    from PIL import Image
    from asr.manifest import canonical_sha256, check_noise_indices
    if body.get('kind') != 'asr_eval_crops':
        raise ValueError('not an asr_eval_crops body')
    if canonical_sha256({k: v for k, v in body.items() if k != 'fingerprint'}) != body['fingerprint']:
        raise ValueError('fingerprint mismatch')
    check_noise_indices(body['crops'])
    if [c['noise_index'] for c in body['crops']] != list(range(len(body['crops']))):
        raise ValueError('noise_index is not the list position')
    for c in body['crops']:
        with Image.open(c['path']) as im:
            w, h = im.size
        y, x = c['yx']
        if not (0 <= y and 0 <= x and y + c['size'] <= h and x + c['size'] <= w):
            raise ValueError(f'{c["crop_id"]}: crop outside {h}x{w}')
    return True


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--list', required=True, choices=LISTS)
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    if os.path.exists(a.out):
        raise SystemExit(f'{a.out} exists')
    body = build(a.list)
    verify(body)
    with open(a.out, 'w') as f:
        json.dump(body, f, indent=1)
    print(json.dumps({'list': a.list, 'crops': len(body['crops']),
                      'sources': len({c['source_id'] for c in body['crops']}), 'fingerprint': body['fingerprint']}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
