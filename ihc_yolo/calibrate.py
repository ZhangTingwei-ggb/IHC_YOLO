"""Estimate experimental DAB intensity cutoffs from training nuclei only."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from ihc_pipeline.common import DATA, read_manifest, save_json
from . import THRESHOLDS


def calibrate(data):
    params = json.loads((data / 'metadata/build_parameters.json').read_text())
    threshold = float(params['dab_threshold'])
    positives = []
    total = 0
    for row in read_manifest(data, 'cell'):
        if row['split'] != 'train':
            continue
        path = data / 'cells_yolo/scores/train' / (row['sample_id'] + '.csv.gz')
        with gzip.open(path, 'rt', newline='') as f:
            reader = csv.reader(f)
            column = next(reader).index('dab_mean_rgb2hed')
            values = np.fromiter((float(record[column]) for record in reader), dtype=np.float64)
        positive = values[values >= threshold]
        if (not np.isfinite(values).all() or len(positive) != int(row['positive_nuclei'])
                or len(values) - len(positive) != int(row['negative_nuclei'])):
            raise ValueError(f'DAB values disagree with manifest for {path}')
        positives.append(positive)
        total += len(values)
    if not positives or not any(len(values) for values in positives):
        raise ValueError('No positive training nuclei available for DAB calibration')
    values = np.concatenate(positives)
    medium, strong = np.quantile(values, [1 / 3, 2 / 3])
    if not 0 < threshold < medium < strong:
        raise ValueError('Training scores do not separate four DAB intensity levels')
    return {'thresholds': [threshold, float(medium), float(strong)],
            'method': 'dataset positivity cutoff, then tertiles of positive training nuclei pooled across stains',
            'score': 'dab_mean_rgb2hed', 'data': str(data.resolve()), 'split': 'train',
            'patches': len(positives), 'nuclei': total, 'positive_nuclei': len(values),
            'doctor_validated': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--output', type=Path, default=THRESHOLDS)
    args = parser.parse_args()
    result = calibrate(args.data)
    save_json(args.output, result)
    print(args.output, result)


if __name__ == '__main__':
    main()
