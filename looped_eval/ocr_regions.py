"""Recognition restricted to ground-truth text regions (recogniser-independent part).

Each annotated instance is cut out of the restored image and rectified, then passed to a recogniser;
the outcome per instance does not depend on detection. Polygons have 16 points: 8 along the top edge
(reading direction), then 8 along the bottom edge in reverse (verified on all 2206 SA-Text and 1857
Real-Text instances). Rectification maps each of the 7 quadrilaterals (top i, top i+1, bottom i+1,
bottom i) to a strip of height `out_h` and width proportional to its mean edge length, with a
perspective warp per strip, and concatenates the strips: curved text becomes a straight line.

A recogniser is any callable: list of HxWx3 uint8 crops -> list of (text, confidence).
"""
import cv2
import numpy as np

from looped_eval.ocr_common import cer, normalize, strata, word_correct
from looped_eval.text_regions import instances_for


def rectify(img, polygon, out_h=32, max_w=1024):
    """Rectified crop (out_h, W, 3) uint8 of a 16-point text polygon; other point counts use the
    minimum-area rectangle."""
    p = np.asarray(polygon, dtype=np.float32)
    if len(p) != 16:
        rect = cv2.minAreaRect(p)
        box = cv2.boxPoints(rect)
        # order: top-left, top-right, bottom-right, bottom-left along the longer side
        s, d = box.sum(1), np.diff(box, axis=1).ravel()
        tl, br, tr, bl = box[np.argmin(s)], box[np.argmax(s)], box[np.argmin(d)], box[np.argmax(d)]
        top, bottom = np.stack([tl, tr]), np.stack([bl, br])
    else:
        top, bottom = p[:8], p[8:][::-1]
    strips = []
    for i in range(len(top) - 1):
        q = np.stack([top[i], top[i + 1], bottom[i + 1], bottom[i]]).astype(np.float32)
        seg_len = 0.5 * (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]))
        seg_h = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
        w = max(1, int(round(seg_len * out_h / max(seg_h, 1e-3))))
        dst = np.float32([[0, 0], [w, 0], [w, out_h], [0, out_h]])
        M = cv2.getPerspectiveTransform(q, dst)
        strips.append(cv2.warpPerspective(img, M, (w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
    out = np.concatenate(strips, axis=1)
    if out.shape[1] > max_w:
        out = cv2.resize(out, (max_w, out_h), interpolation=cv2.INTER_AREA)
    return out


def region_ocr(images, dataset, recognise, batch=64, include_out_of_charset=False):
    """Per-instance rows for restored images {stem: HxWx3 uint8} of an annotated dataset."""
    stems = sorted(images)
    inst = instances_for(dataset, stems)
    if inst is None:
        raise ValueError(f'{dataset} has no text annotations')
    jobs = []
    for stem, instances in zip(stems, inst):
        for i, t in enumerate(instances):
            jobs.append((stem, i, t))
    preds = []
    for b0 in range(0, len(jobs), batch):
        crops = [rectify(images[s], t['polygon']) for s, _, t in jobs[b0:b0 + batch]]
        out = recognise(crops)
        assert len(out) == len(crops), 'recogniser returned a different number of results'
        preds.extend(out)
    return [score_row(stem, i, t, text, conf, dataset, include_out_of_charset)
            for (stem, i, t), (text, conf) in zip(jobs, preds)]


def score_row(stem, gt_idx, instance, pred, conf, dataset, include_out_of_charset=False):
    """One per-instance row (the format ocr_analyze consumes) from a ground-truth instance and a prediction."""
    st = strata(instance, dataset)
    scored = st['in_charset'] or include_out_of_charset
    return {'stem': stem, 'gt_idx': gt_idx, 'gt_text': instance['text'], 'gt_norm': normalize(instance['text']),
            'pred': pred, 'pred_norm': normalize(pred), 'confidence': float(conf),
            'correct': bool(word_correct(instance['text'], pred)) if scored else None,
            'cer': cer(instance['text'], pred) if scored else None, **st}


def summarize(rows):
    scored = [r for r in rows if r['correct'] is not None]
    return {'n_instances': len(rows), 'n_scored': len(scored),
            'n_out_of_charset': sum(1 for r in rows if not r['in_charset']),
            'word_accuracy': float(np.mean([r['correct'] for r in scored])) if scored else None,
            'cer': float(np.mean([r['cer'] for r in scored])) if scored else None,
            'normalisation': 'NFKC, upper-case, strip surrounding whitespace and the TAIR special characters '
                             '!?.:,*"()·[]/\' at both ends; inner punctuation kept; non-ASCII ground truth excluded'}
