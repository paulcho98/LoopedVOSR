"""Inputs for asr.protocol benchmark manifests (folders with exactly the wanted pairs, and a shared index map).

parity      first N pairs of SA-Text lv2 (stem-sorted, as looped_eval.data.list_pairs orders the main
            evaluator's satext_lv2 list), as symlink folders <out>/lr and <out>/hr, plus
            <out>/index_map.json {stem: position in the FULL stem-sorted pair list}: the main evaluator's
            per-image noise index (eval_looped.run_config: idx = position, also under --limit, which keeps
            the first N of the same list).
realce1024  index map for benchmark manifests over the frozen LR/HR files of a controlled protocol
            (default protocols/realce50_1024): {file stem: the crop's noise_index}; one map for every scale
            and family, so a crop has one noise index everywhere. The LR folders are the protocol's own
            lr/<family>/<scale>/d0 and the HR folder its hr/ (identical stems), so no copies are needed.

    PYTHONPATH=<clone> python make_benchmark_inputs.py parity --out <dir> [--n 100]
    PYTHONPATH=<clone> python make_benchmark_inputs.py realce1024 --protocol <dir> --out <index_map.json>
"""
import argparse
import json
import os
import sys

LV2 = '/mnt/nvme1n1/unit_dataset/satext_test_level_deg/lv2'
HQ = '/mnt/nvme1n1/unit_dataset/satext/test'


def parity_inputs(out, n=100, lq_dir=LV2, hq_dir=HQ, expected=1000):
    from looped_eval.data import list_pairs   # identical to the main tree's looped_eval/data.py
    pairs = list_pairs(lq_dir, hq_dir, expected)
    if os.path.exists(out):
        raise SystemExit(f'{out} exists')
    os.makedirs(os.path.join(out, 'lr'))
    os.makedirs(os.path.join(out, 'hr'))
    imap = {}
    for i, (stem, lq, hq) in enumerate(pairs[:n]):
        os.symlink(lq, os.path.join(out, 'lr', os.path.basename(lq)))
        os.symlink(hq, os.path.join(out, 'hr', os.path.basename(hq)))
        imap[stem] = i
    with open(os.path.join(out, 'index_map.json'), 'w') as f:
        json.dump(imap, f, indent=1)
    with open(os.path.join(out, 'source.json'), 'w') as f:
        json.dump({'lq_dir': lq_dir, 'hq_dir': hq_dir, 'n_full': len(pairs), 'n': n,
                   'rule': 'first n of looped_eval.data.list_pairs (stem-sorted); index = position in the full list',
                   'stems': [p[0] for p in pairs[:n]]}, f, indent=1)
    return imap


def realce_index_map(protocol_dir, out):
    from asr.protocol import load_protocol, _safe
    m = load_protocol(os.path.join(protocol_dir, 'protocol.json'), verify_files=False)
    imap = {}
    for p in m['pairs']:
        stem = os.path.splitext(os.path.basename(p['hr_path']))[0]
        if stem != _safe(p['crop_id']) or imap.setdefault(stem, p['noise_index']) != p['noise_index']:
            raise ValueError(f'{p["pair_id"]}: file stem / noise index mismatch')
    if os.path.exists(out):
        raise SystemExit(f'{out} exists')
    with open(out, 'w') as f:
        json.dump(imap, f, indent=1)
    return imap


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    a1 = sub.add_parser('parity')
    a1.add_argument('--out', required=True)
    a1.add_argument('--n', type=int, default=100)
    a2 = sub.add_parser('realce1024')
    a2.add_argument('--protocol', required=True)
    a2.add_argument('--out', required=True)
    a = p.parse_args(argv)
    if a.cmd == 'parity':
        imap = parity_inputs(a.out, a.n)
    else:
        imap = realce_index_map(a.protocol, a.out)
    print(json.dumps({'entries': len(imap), 'first': next(iter(imap.items()))}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
