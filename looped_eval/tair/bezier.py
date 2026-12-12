"""Ground-truth polygon -> ABCNet v2 Bezier proposal (pure numpy, Python 3.8; used inside abcnet_tair).

ABCNet v2 represents a text instance by 8 control points (16 numbers): a cubic Bezier for the top edge
in reading direction (points 0-3), then a cubic for the bottom edge stored in REVERSE (points 4-7 run
from the reading end back to the start). Evidence: BezierAlign (adet/layers/csrc/BezierAlign/
BezierAlign_cpu.cpp, forward) reads p0..p3 from rois[1..8] and p4..p7 from rois[15,16], [13,14],
[11,12], [9,10], i.e. it reverses the stored bottom curve, then samples x(u, v) = (1 - v) * top(u) +
v * bottom(u) with u along the reading direction and v from top (0) to bottom (1).

Our annotations use the same layout: 16 points, 8 along the top in reading direction then 8 along the
bottom in reverse. So the top cubic is fitted to points 0-7 and the bottom cubic to points 8-15 in
their stored order; no reordering is needed. A polygon listed the other way round (negative shoelace
area in image coordinates, y down) is reversed first; none of the 2206 SA-Text or 1857 Real-Text
polygons needs it. Fitting: least squares on the Bernstein basis (end points free), starting from
chord-length parameters and refined by re-projecting the points onto the curve (fit_cubic).
"""
import numpy as np


def signed_area(points):
    p = np.asarray(points, dtype=np.float64)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def chord_params(points):
    p = np.asarray(points, dtype=np.float64)
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    return d / d[-1] if d[-1] > 0 else np.linspace(0.0, 1.0, len(p))


def bernstein(t):
    t = np.asarray(t, dtype=np.float64)[:, None]
    return np.concatenate([(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t ** 2 * (1 - t), t ** 3], axis=1)


def fit_cubic(points, iters=5, grid=512):
    """Least-squares cubic Bezier through ordered points: (4, 2) control points. Starts from chord-length
    parameters, then re-parameterises each inner point to its nearest point on the current curve
    (kept monotone; end points stay at 0 and 1) and refits, `iters` times."""
    p = np.asarray(points, dtype=np.float64)
    t = chord_params(p)
    ctrl, _, _, _ = np.linalg.lstsq(bernstein(t), p, rcond=None)
    tg = np.linspace(0.0, 1.0, grid)
    for _ in range(iters):
        curve = eval_cubic(ctrl, tg)
        t = tg[np.argmin(np.linalg.norm(p[:, None] - curve[None], axis=2), axis=1)]
        t[0], t[-1] = 0.0, 1.0
        t = np.maximum.accumulate(t)
        ctrl, _, _, _ = np.linalg.lstsq(bernstein(t), p, rcond=None)
    return ctrl, t


def eval_cubic(ctrl, t):
    return bernstein(t) @ np.asarray(ctrl, dtype=np.float64)


def polygon_to_bezier(polygon):
    """16-point polygon -> (16,) ABCNet bezier [top p0..p3, bottom stored reading-end first], plus info:
    {'reversed': bool, 'fit_rms': rms distance of the polygon points to their fitted curves,
     'vertical': top chord steeper than 45 degrees}."""
    p = np.asarray(polygon, dtype=np.float64)
    if p.shape != (16, 2) or not np.isfinite(p).all():
        raise ValueError(f'expected a 16-point polygon of finite coordinates, got shape {p.shape}')
    if signed_area(p) == 0:
        raise ValueError('polygon has zero area')
    reversed_ = signed_area(p) < 0
    if reversed_:
        p = p[::-1]
    top, bottom = p[:8], p[8:]
    (ct, tt), (cb, tb) = fit_cubic(top), fit_cubic(bottom)
    res = np.concatenate([eval_cubic(ct, tt) - top, eval_cubic(cb, tb) - bottom])
    chord = top[-1] - top[0]
    info = {'reversed': bool(reversed_), 'fit_rms': float(np.sqrt((res ** 2).sum(1).mean())),
            'vertical': bool(abs(chord[1]) > abs(chord[0]))}
    return np.concatenate([ct, cb]).reshape(16), info


def scale_bezier(bezier, sx, sy):
    """Map control points from image coordinates to the network input (test-time resize factors)."""
    b = np.asarray(bezier, dtype=np.float64).reshape(8, 2).copy()
    b[:, 0] *= sx
    b[:, 1] *= sy
    return b.reshape(16)
