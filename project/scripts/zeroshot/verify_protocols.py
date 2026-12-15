"""Checks the controlled protocols built by asr.protocol for the zero-shot scale study (CPU).

Per protocol: asr.protocol.load_protocol with verify_files=True (fingerprint, schema, one noise index and one
HR per crop, every LR/HR file re-hashed); pair count = crops x scales x families x draws; every
(family, scale) cell holds every crop once; LR size = asr.geometry.lr_size(HR, nominal scale); the crop's
noise index and source come from the crop list; the HR PNG equals the crop of the source image pixel for
pixel; total size on disk. With --same_as, the pairs of a sub-protocol (e.g. the one-crop smoke test) must
have the same LR/HR checksums as the matching pairs of the full protocol.

    PYTHONPATH=<clone> python verify_protocols.py --protocol <dir> --crops <crops.json> [--same_as <full dir>]
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np


def dir_bytes(d):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs)


def verify(protocol_dir, crops_path, same_as=None, check_hr_pixels=True):
    from PIL import Image
    from asr.protocol import load_protocol
    from asr import geometry as G
    m = load_protocol(os.path.join(protocol_dir, 'protocol.json'), verify_files=True)
    crops = json.load(open(crops_path))
    if m['generator']['crop_manifest_fingerprint'] != crops['fingerprint']:
        raise AssertionError('protocol was built from another crop list')
    by_crop = {c['crop_id']: c for c in crops['crops']}
    fams = m['generator']['families']
    draws = m['generator']['draws']
    rows = m['generator']['scales']
    n_expect = len(by_crop) * len(rows) * (('bicubic' in fams) + draws * ('complex' in fams))
    if len(m['pairs']) != n_expect:
        raise AssertionError(f'{len(m["pairs"])} pairs, expected {n_expect}')
    cells = Counter()
    lr_sizes = {}
    for p in m['pairs']:
        c = by_crop[p['crop_id']]
        if (p['noise_index'], p['source_id']) != (c['noise_index'], c['source_id']):
            raise AssertionError(f'{p["pair_id"]}: noise index / source differ from the crop list')
        if p['hr_hw'] != [c['size'], c['size']]:
            raise AssertionError(f'{p["pair_id"]}: HR {p["hr_hw"]}')
        if list(G.lr_size(tuple(p['hr_hw']), p['nominal_scale'])) != p['lr_hw']:
            raise AssertionError(f'{p["pair_id"]}: LR {p["lr_hw"]}')
        with Image.open(p['lr_path']) as im:
            if [im.size[1], im.size[0]] != p['lr_hw']:
                raise AssertionError(f'{p["lr_path"]}: file size {im.size}')
        cells[(p['family'], p['scale_id'], p['draw'])] += 1
        lr_sizes[p['scale_id']] = tuple(p['lr_hw'])
    if set(cells.values()) != {len(by_crop)}:
        raise AssertionError(f'cells are not complete: {cells}')
    if check_hr_pixels:
        for c in crops['crops']:
            hr = next(p['hr_path'] for p in m['pairs'] if p['crop_id'] == c['crop_id'])
            y, x = c['yx']
            with Image.open(c['path']) as im:
                src = np.asarray(im.convert('RGB').crop((x, y, x + c['size'], y + c['size'])))
            with Image.open(hr) as im:
                if not np.array_equal(np.asarray(im.convert('RGB')), src):
                    raise AssertionError(f'{hr}: HR differs from the source crop')
    same = None
    if same_as:
        full = load_protocol(os.path.join(same_as, 'protocol.json'), verify_files=False)
        ref = {p['pair_id']: (p['lr_sha256'], p['hr_sha256'], p['noise_index']) for p in full['pairs']}
        bad = [p['pair_id'] for p in m['pairs'] if ref.get(p['pair_id']) != (p['lr_sha256'], p['hr_sha256'], p['noise_index'])]
        if bad:
            raise AssertionError(f'pairs differ from {same_as}: {bad[:3]}')
        same = f'all {len(m["pairs"])} pairs identical (LR, HR, noise index) to {same_as}'
    return {'protocol': protocol_dir, 'fingerprint': m['fingerprint'], 'pairs': len(m['pairs']), 'crops': len(by_crop),
            'sources': len({c['source_id'] for c in crops['crops']}), 'families': fams, 'draws': draws,
            'cells': len(cells), 'lr_sizes': {k: list(v) for k, v in lr_sizes.items()},
            'hr_size': crops['crops'][0]['size'], 'bytes': dir_bytes(protocol_dir), 'same_as': same}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--protocol', required=True)
    p.add_argument('--crops', required=True)
    p.add_argument('--same_as', default=None)
    a = p.parse_args(argv)
    r = verify(a.protocol, a.crops, a.same_as)
    print(json.dumps(r))
    print('VERIFY OK')
    return 0


if __name__ == '__main__':
    sys.exit(main())
