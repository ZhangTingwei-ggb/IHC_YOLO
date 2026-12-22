"""Stream a finished WSI export and check masks, point coordinates, grades and counts."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing, nullcontext
import csv
import gzip
import json
import math
from pathlib import Path

import cv2
import numpy as np
from skimage.color import rgb2hed

from ihc_pipeline.common import save_json
from .dab import GRADES, summarize
from .slide import Grid, WSIReader


def features(path):
    # The slide writer emits one point feature per line, so a large GeoJSON need
    # never be parsed into a list of millions of Python objects.
    with path.open() as f:
        if f.readline().strip() != '{"type":"FeatureCollection","features":[':
            raise ValueError('Expected an IHC slide point collection')
        for line in f:
            line = line.strip()
            if line == ']}':
                return
            if line:
                yield json.loads(line.removesuffix(','))
    raise ValueError('Incomplete GeoJSON')


def validate(run, recompute_dab=False):
    summary = json.loads((run / 'summary.json').read_text())
    if summary.get('mode') != 'wsi':
        raise ValueError('Expected the output of predict --wsi')
    grid = Grid(**summary['grid'])
    size, margin = summary['tile_size'], summary['margin']
    step = size - 2 * margin
    cols, rows = math.ceil(grid.nx / step), math.ceil(grid.ny / step)
    thresholds = summary['calibration']['thresholds']
    by_tile, total = defaultdict(Counter), Counter()
    # The next tile row can share only the last two margins with the previous row.
    occupied = np.zeros((size, grid.nx), dtype=bool)
    stripe_y, last, checked, max_error = -margin, -1, 0, 0.
    override = summary['mpp'][0] if summary['mpp_source'] == 'explicit_override' else None
    source = closing(WSIReader(summary['wsi'], override)) if recompute_dab else nullcontext()
    with source as reader, gzip.open(run / 'nuclei.csv.gz', 'rt', newline='') as f:
        pairs = zip(csv.DictReader(f), features(run / 'points.geojson'), strict=True)
        for index, (record, feature) in enumerate(pairs):
            col, row = int(record['tile_col']), int(record['tile_row'])
            tile = row * cols + col
            if not (0 <= col < cols and 0 <= row < rows and tile >= last):
                raise ValueError(f'Invalid tile order at nucleus {index}')
            left, top = col * step - margin, row * step - margin
            if top != stripe_y:
                shift = top - stripe_y
                if shift < size:
                    occupied[:-shift] = occupied[shift:]
                occupied[max(0, size-shift):] = False
                stripe_y = top
            if reader is not None and last != tile:
                dab = rgb2hed(grid.read(reader, left, top, size))[:, :, 2].copy()
            last = tile
            shape = np.array(json.loads(record['polygon_grid']), dtype=np.int32)
            holes = [np.array(h, dtype=np.int32) for h in json.loads(record['holes_grid'])]
            x, y, w, h = cv2.boundingRect(shape)
            if not (max(0, left) <= x < x+w <= min(grid.nx, left+size) and
                    max(0, top) <= y < y+h <= min(grid.ny, top+size)):
                raise ValueError(f'Out-of-range contour at nucleus {index}')
            mask = np.zeros((h, w), np.uint8)
            cv2.fillPoly(mask, [shape, *holes], 1, offset=(-x, -y))
            keep = mask.astype(bool)
            region = occupied[y-top:y-top+h, x:x+w]
            if region[keep].any() or int(keep.sum()) != int(record['nucleus_pixels']):
                raise ValueError(f'Overlapping masks or inconsistent area at nucleus {index}')
            region[keep] = True
            u, v = int(record['grid_x']), int(record['grid_y'])
            if not (x <= u < x+w and y <= v < y+h and keep[v-y, u-x]):
                raise ValueError(f'Point outside nucleus {index}')
            point = [float(record['point_x_level0']), float(record['point_y_level0'])]
            if point != list(grid.level0(u, v)) or feature['geometry'] != {'type': 'Point', 'coordinates': point}:
                raise ValueError(f'Level-0 coordinate mismatch at nucleus {index}')
            grade, score, conf = int(record['grade']), float(record['dab_mean_rgb2hed']), float(record['confidence'])
            props = feature['properties']
            if (int(record['nucleus_id']) != index or props['name'] != str(index) or not math.isfinite(score)
                    or not 0 <= conf <= 1 or grade != bisect_right(thresholds, score)
                    or props['classification']['color'] != summary['grade_colors_rgb'][GRADES[grade]]
                    or props['measurements'] != {'DAB': score, 'confidence': conf, 'grade': grade}):
                raise ValueError(f'ID, score or grade mismatch at nucleus {index}')
            if reader is not None:
                value = float(dab[y-top:y-top+h, x-left:x-left+w][keep].mean())
                max_error = max(max_error, abs(value - score))
                if max_error > 1e-12:
                    raise ValueError(f'DAB mismatch at nucleus {index}')
                checked += 1
            by_tile[tile][grade] += 1
            total[grade] += 1
    with (run / 'tiles.csv').open() as f:
        for tile, record in zip(range(rows*cols), csv.DictReader(f), strict=True):
            row, col = divmod(tile, cols)
            counts = by_tile[tile]
            if (record['tile'] != f'c{col:04}_r{row:04}' or int(record['nuclei']) != sum(counts.values())
                    or any(int(record[f'grade_{g}']) != counts[g] for g in range(4))):
                raise ValueError(f'Inconsistent counts for {record["tile"]}')
    expected = summarize([total[i] for i in range(4)])
    if (summary['tiles'] != rows * cols or any(summary[k] != v for k, v in expected.items())
            or summary['stats'].get('detections', 0) != expected['nuclei'] + sum(summary['skipped'].values())):
        raise ValueError('Slide totals disagree with individual detections')
    return {'passed': True, 'tiles': rows * cols, 'points': expected['nuclei'], 'shared_pixels': 0,
            'recomputed_dab': checked, 'max_dab_abs_difference': max_error if checked else None,
            'tiles_at_detection_limit': len(summary['hit_max_det'])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--recompute-dab', action='store_true', help='Read original WSI and rescore each mask')
    args = parser.parse_args()
    report = validate(args.run, args.recompute_dab)
    save_json(args.run / 'validation.json', report)
    print(report)


if __name__ == '__main__':
    main()
