"""Grade the mean rgb2hed DAB signal inside each predicted nucleus."""
from bisect import bisect_right
from collections import Counter

import numpy as np
from skimage.color import rgb2hed

from .masks import candidate_masks, exclusive_masks, pixel_indices


GRADES = ('0', '1+', '2+', '3+')
COLORS = ((37, 120, 255), (0, 195, 125), (255, 161, 0), (232, 30, 58))  # RGB


def check_thresholds(values):
    if len(values) != 3 or not np.isfinite(values).all() or not 0 < values[0] < values[1] < values[2]:
        raise ValueError('Expected three increasing, positive, finite DAB cutoffs')
    return tuple(float(t) for t in values)


def grade_nuclei(rgb, polygons, confidences, thresholds, *, mask_iou=.5, stats=None):
    """Measure DAB on the exclusive masks and place a marker inside each nucleus."""
    thresholds = check_thresholds(thresholds)
    skipped = Counter()
    if stats is None:
        stats = Counter()
    candidates = candidate_masks(polygons, confidences, np.shape(rgb)[:2], mask_iou, skipped, stats)
    return grade_candidates(rgb, candidates, thresholds, skipped, stats), skipped


def grade_candidates(rgb, candidates, thresholds, skipped, stats, lost=None):
    if not candidates:
        return []
    dab = rgb2hed(np.asarray(rgb))[:, :, 2].copy()
    nuclei = []
    masks = exclusive_masks(candidates, dab.shape, skipped, stats, lost)
    for confidence, contour, holes, indices, original in masks:
        score = float(dab.ravel()[indices].mean())
        if not np.isfinite(score):
            skipped['invalid_dab'] += 1
            continue
        grade = bisect_right(thresholds, score)
        if len(indices) != len(original):
            raw_grade = bisect_right(thresholds, float(dab.ravel()[original].mean()))
            stats['changed_grades'] += int(raw_grade != grade)
        ys, xs = np.divmod(indices, dab.shape[1])
        cx, cy = float(xs.mean()), float(ys.mean())
        point = np.argmin((xs - cx) ** 2 + (ys - cy) ** 2)
        nuclei.append({'nucleus_id': len(nuclei), 'confidence': confidence,
                       'center_x': cx, 'center_y': cy,
                       'point_x': int(xs[point]), 'point_y': int(ys[point]),
                       'x0': int(xs.min()), 'y0': int(ys.min()), 'x1': int(xs.max()) + 1,
                       'y1': int(ys.max()) + 1, 'nucleus_pixels': len(indices),
                       'dab_mean_rgb2hed': score, 'grade': grade,
                       'polygon': contour, 'holes': holes})
    return nuclei


def summarize(counts):
    total = sum(counts)
    positive = total - counts[0]
    return {'nuclei': total, **{f'grade_{i}': count for i, count in enumerate(counts)},
            'positive': positive, 'positive_percent': 100 * positive / total if total else None,
            'h_score': 100 * sum(i * n for i, n in enumerate(counts)) / total if total else None}
