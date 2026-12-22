"""Measure DAB agreement on one-to-one overlaps with the source pseudo labels."""
import csv
import gzip

import numpy as np

from .masks import mask_matrix, pixel_indices


def reference(data, split, sample, shape):
    labels = data / 'cells_yolo/labels' / split / f'{sample}.txt'
    scores = data / 'cells_yolo/scores' / split / f'{sample}.csv.gz'
    contours, values = [], []
    with labels.open() as f, gzip.open(scores, 'rt', newline='') as g:
        for i, (line, row) in enumerate(zip(f, csv.DictReader(g), strict=True)):
            cls, coords = line.split(' ', 1)
            if int(row['label_row']) != i or row['class_id'] != cls:
                raise ValueError(f'Label and score misaligned at {sample} row {i}')
            points = np.fromstring(coords, sep=' ').reshape(-1, 2) * shape[::-1]
            contours.append(np.rint(points).astype(np.int32))
            values.append(float(row['dab_mean_rgb2hed']))
    return contours, np.asarray(values)


def sparse_masks(contours, shape, holes=None):
    if holes is None:
        holes = [()] * len(contours)
    return mask_matrix([pixel_indices(p, shape, h) for p, h in zip(contours, holes, strict=True)], shape)


def match_masks(truth, predictions, shape, holes=None):
    """Greedy one-to-one matching by decreasing full-resolution mask IoU."""
    if not truth or not predictions:
        return []
    a = sparse_masks(truth, shape)
    b = sparse_masks(predictions, shape, holes)
    overlap = (a @ b.T).tocoo()
    union = np.diff(a.indptr)[overlap.row] + np.diff(b.indptr)[overlap.col] - overlap.data
    iou = overlap.data / union
    seen_a, seen_b, pairs = set(), set(), []
    for k in np.argsort(-iou, kind='stable'):
        if iou[k] < .5:
            break
        i, j = overlap.row[k], overlap.col[k]
        if i not in seen_a and j not in seen_b:
            pairs.append((i, j, float(iou[k])))
            seen_a.add(i)
            seen_b.add(j)
    return pairs


class Agreement:
    def __init__(self):
        self.confusion = np.zeros((4, 4), dtype=int)
        self.truth = self.predicted = 0
        self.absolute_error = self.iou = 0.

    def add(self, truth, scores, nuclei, shape, thresholds):
        self.truth += len(truth)
        self.predicted += len(nuclei)
        grades = np.digitize(scores, thresholds)
        matches = match_masks(truth, [n['polygon'] for n in nuclei], shape, [n.get('holes', ()) for n in nuclei])
        for i, j, iou in matches:
            self.confusion[grades[i], nuclei[j]['grade']] += 1
            self.absolute_error += abs(float(scores[i]) - nuclei[j]['dab_mean_rgb2hed'])
            self.iou += iou
        return matches

    def merge(self, other):
        self.truth += other.truth
        self.predicted += other.predicted
        self.iou += other.iou
        self.absolute_error += other.absolute_error
        self.confusion += other.confusion

    def report(self):
        n = int(self.confusion.sum())
        positive = int(self.confusion[1:, :].sum())
        true_positive = int(self.confusion[1:, 1:].sum())
        return {'reference_nuclei': self.truth, 'predicted_nuclei': self.predicted, 'matched': n,
                'unmatched_reference': self.truth - n, 'unmatched_prediction': self.predicted - n,
                'matched_mean_mask_iou': self.iou / n if n else None,
                'matched_dab_mae': self.absolute_error / n if n else None,
                'matched_grade_agreement': int(self.confusion.trace()) / n if n else None,
                'matched_positive_recall': true_positive / positive if positive else None,
                'matched_confusion_reference_by_prediction': self.confusion.tolist()}
