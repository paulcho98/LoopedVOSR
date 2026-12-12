"""Recogniser-independent OCR analysis: string normalisation, CER, instance strata, transitions.

Instances are the annotated ground-truth text instances (looped_eval.text_regions); instance i of
an image is gt_idx i in the TAIR protocol's ground-truth zip (same order and polygons, verified for
SA-Text and both Real-Text zips), so outcomes from both analyses refer to the same instance.

Normalisation (word accuracy and CER): Unicode NFKC, upper-case, surrounding whitespace removed,
then leading and trailing characters from the TAIR protocol's special set !?.:,*"()·[]/' removed
(repeatedly) from both strings; inner punctuation and spaces are kept. A ground truth with a
character outside printable ASCII is "out of charset" (the recognisers and the TAIR protocol emit
ASCII only); such instances are recorded but excluded from accuracy and CER by default.

CER is a corpus rate: sum of edit distances / sum of reference lengths (normalised strings). The
per-instance ratio edit / max(1, reference length) is kept as `instance_ned`; its mean is reported
as `mean_instance_ned`, never as CER.

Polygons: every annotation is a 16-point polygon (8 top points in reading direction, then 8 bottom
points in reverse); anything else is an error (check_polygon).
"""
import unicodedata

import numpy as np

SPECIAL = '!?.:,*"()·[]/\''
HEIGHT_BINS = [0, 4, 8, 16, float('inf')]    # text height in the LQ image, pixels
LENGTH_BINS = [1, 2, 4, 7, float('inf')]     # characters: 1 | 2-3 | 4-6 | 7+
LEVEL_OF = {'satext_lv1': 'lv1', 'satext_lv2': 'lv2', 'satext_lv3': 'lv3', 'realtext': 'realtext'}


def normalize(s):
    s = unicodedata.normalize('NFKC', s or '').upper().strip()
    while s and s[0] in SPECIAL:
        s = s[1:]
    while s and s[-1] in SPECIAL:
        s = s[:-1]
    return s.strip()


def in_charset(s):
    return all(32 <= ord(c) < 127 for c in s)


def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def edits(gt, pred):
    """(edit distance, reference length) of the normalised strings; a missing prediction is ''."""
    g, p = normalize(gt), normalize(pred)
    return levenshtein(g, p), len(g)


def corpus_cer(pairs):
    """Corpus character error rate from (edits, reference length) pairs: sum(edits) / sum(lengths)."""
    e = sum(x for x, _ in pairs)
    n = sum(y for _, y in pairs)
    return e / n if n else None


def check_polygon(polygon):
    """A 16-point polygon of finite coordinates with non-zero area, as float64 (16, 2)."""
    p = np.asarray(polygon, dtype=np.float64)
    if p.shape != (16, 2) or not np.isfinite(p).all():
        raise ValueError(f'expected 16 finite (x, y) points, got shape {p.shape}')
    x, y = p[:, 0], p[:, 1]
    if abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)) == 0:
        raise ValueError('polygon has zero area')
    return p


def polygon_distance(points, polygon):
    """Symmetric max nearest-point distance between two point sets (e.g. protocol GT points, which are
    rounded to integers, and an annotation polygon)."""
    a = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    b = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    d = np.linalg.norm(a[:, None] - b[None], axis=2)
    return float(max(d.min(1).max(), d.min(0).max()))


def word_correct(gt, pred):
    return pred is not None and normalize(gt) == normalize(pred)


GT_POINT_TOL = 1.0  # px: the protocol's GT zip rounds polygon points to integers (max 0.7 px measured)


def validate_instances(rows, dataset, stems, points_key, tol):
    """Per-instance rows must be exactly the annotated instances of `stems`: no duplicates, none missing
    or extra, and each row's ground-truth string and polygon (rows[points_key], within `tol` px) must
    match annotation instance gt_idx of its image (strings alone repeat within 84 SA-Text images)."""
    from looped_eval.text_regions import instances_for
    stems = sorted(stems)
    ann = dict(zip(stems, instances_for(dataset, stems)))
    keys = [(r['stem'], r['gt_idx']) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError(f'duplicate instances: {sorted(k for k in set(keys) if keys.count(k) > 1)[:3]}')
    expected = {(st, i) for st in stems for i in range(len(ann[st]))}
    missing, extra = sorted(expected - set(keys)), sorted(set(keys) - expected)
    if missing or extra:
        raise ValueError(f'instance set differs from the annotations: missing {missing[:3]}, extra {extra[:3]}')
    for r in rows:
        t = ann[r['stem']][r['gt_idx']]
        if t['text'] != r['gt_text']:
            raise ValueError(f'{r["stem"]}#{r["gt_idx"]}: GT text {r["gt_text"]!r} != annotation {t["text"]!r}')
        d = polygon_distance(r[points_key], t['polygon'])
        if d > tol:
            raise ValueError(f'{r["stem"]}#{r["gt_idx"]}: GT polygon is {d:.2f} px from annotation instance {r["gt_idx"]}')


def text_height(polygon):
    """Height along the text of a 16-point polygon (8 top points, then 8 bottom points in reverse):
    mean distance between top point i and bottom point 15 - i."""
    p = check_polygon(polygon)
    return float(np.linalg.norm(p[:8] - p[::-1][:8], axis=1).mean())


def _bin(v, edges, fmt):
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo <= v < hi:
            return fmt(lo, hi)
    raise ValueError(v)


def strata(instance, dataset, scale=4):
    """Stratification fields of one annotated instance."""
    s = normalize(instance['text']).replace(' ', '')
    h_lq = text_height(instance['polygon']) / scale
    n = len(s)
    return {
        'height_lq': h_lq,
        'height_bin': _bin(h_lq, HEIGHT_BINS, lambda lo, hi: f'{lo:g}-{hi:g}px' if hi != float('inf') else f'>={lo:g}px'),
        'length': n,
        'length_bin': _bin(max(n, 1), LENGTH_BINS,
                           lambda lo, hi: f'{lo}' if hi - lo == 1 else (f'{lo}-{hi - 1}' if hi != float('inf') else f'{lo}+')),
        'kind': 'numeric' if s.isdigit() else ('alphabetic' if s.isalpha() else 'mixed'),
        'level': LEVEL_OF.get(dataset, dataset),
        'in_charset': in_charset(instance['text']),
    }


def transition(a, b):
    """Per-instance outcome change between two runs. a, b: {'correct': bool, 'pred': str or None}."""
    if a['correct'] and b['correct']:
        return 'right->right'
    if b['correct']:
        return 'wrong->right'
    if a['correct']:
        return 'right->wrong'
    same = normalize(a['pred']) == normalize(b['pred']) if (a['pred'] is not None and b['pred'] is not None) \
        else a['pred'] is None and b['pred'] is None
    return 'wrong->same wrong' if same else 'wrong->different wrong'


TRANSITIONS = ['right->right', 'wrong->right', 'right->wrong', 'wrong->same wrong', 'wrong->different wrong']


def transition_table(rows_a, rows_b, by=None):
    """Counts of transitions between two runs over the same instances, keyed (stem, gt_idx); optionally
    split by a strata field. Rows need 'stem', 'gt_idx', 'correct', 'pred' and (for by) that field."""
    ia = {(r['stem'], r['gt_idx']): r for r in rows_a}
    ib = {(r['stem'], r['gt_idx']): r for r in rows_b}
    if set(ia) != set(ib):
        raise ValueError(f'instance sets differ: {len(set(ia) ^ set(ib))} not in both runs')
    out = {}
    for k in sorted(ia):
        g = ia[k].get(by, 'all') if by else 'all'
        t = out.setdefault(g, dict.fromkeys(TRANSITIONS, 0))
        t[transition(ia[k], ib[k])] += 1
    return out


def prf(correct, n_det, n_gt):
    p = correct / n_det if n_det else 0.0
    r = correct / n_gt if n_gt else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def cluster_bootstrap_prf_diff(counts_a, counts_b, clusters, n_boot=10000, seed=0, alpha=0.05):
    """Paired F (hmean) difference B - A recomputed from per-image counts of resampled source clusters.
    counts_*: (N, 3) arrays of [correct, n_det, n_gt] per image in the same image order."""
    ca, cb = np.asarray(counts_a, float), np.asarray(counts_b, float)
    labels, inv = np.unique(np.asarray(clusters), return_inverse=True)
    K = len(labels)
    sa = np.stack([np.bincount(inv, weights=ca[:, j], minlength=K) for j in range(3)], 1)
    sb = np.stack([np.bincount(inv, weights=cb[:, j], minlength=K) for j in range(3)], 1)
    f = lambda s: prf(*s)[2]  # noqa: E731
    point = f(sb.sum(0)) - f(sa.sum(0))
    rng = np.random.default_rng(seed)
    est = np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, K, K), minlength=K).astype(float)
        est[b] = f(w @ sb) - f(w @ sa)
    lo, hi = np.percentile(est, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {'diff': float(point), 'lo': float(lo), 'hi': float(hi), 'n_images': int(len(ca)), 'n_clusters': int(K)}
