"""Export a low-resolution overview and on-demand fields for an offline WSI report."""
from collections import defaultdict
from contextlib import closing
import csv
import gzip
from itertools import groupby
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from .slide import Grid, WSIReader


def slide_views(run, summary, settings):
    grid = Grid(**summary['grid'])
    step = summary['tile_size'] - 2 * summary['margin']
    cols, rows = math.ceil(grid.nx/step), math.ceil(grid.ny/step)
    settings['slide'] = {**summary['grid'], 'step': step, 'cols': cols, 'whole': summary['whole_slide_processed']}
    fields = run / 'fields'
    fields.mkdir(exist_ok=True)
    colors = settings['colors']
    sample = Path(summary['wsi'])
    counts = [summary[f'grade_{i}'] for i in range(4)]
    views = [{'name': sample.name, 'stain': summary['stain'], 'counts': counts, 'image': 'fields/map.jpg'}]
    with closing(WSIReader(sample, summary['mpp'][0] if summary['mpp_source']=='explicit_override' else None)) as reader:
        if [reader.width, reader.height] != summary['slide_size_level0']:
            raise ValueError('WSI dimensions differ from the prediction run')
        if summary['whole_slide_processed']:
            overview = reader.thumbnail(2500)
        else:
            # Sample only the requested rectangle and bound even a very large ROI.
            factor = min(1., 2500 / max(grid.nx, grid.ny))
            overview = Image.new('RGB', (max(1, round(grid.nx*factor)), max(1, round(grid.ny*factor))))
        layers = [np.zeros((overview.height, overview.width), np.uint8) for _ in colors]
        buckets = defaultdict(list)
        observed = [0] * 4

        def write_field(k):
            cy, cx = divmod(k, cols)
            x, y = cx * step, cy * step
            nuclei = buckets.pop(k, [])
            filename = f'fields/{k:05}'
            rgb = grid.read(reader, x, y, step)[:grid.ny-y, :grid.nx-x]
            tile = Image.fromarray(rgb)
            tile.save(run / (filename + '.jpg'), quality=94, subsampling=0)
            if not summary['whole_slide_processed']:
                x0, x1 = [round(u * overview.width / grid.nx) for u in (x, x+tile.width)]
                y0, y1 = [round(v * overview.height / grid.ny) for v in (y, y+tile.height)]
                if x1 > x0 and y1 > y0:
                    overview.paste(tile.resize((x1-x0, y1-y0)), (x0, y0))
            if nuclei:
                data = json.dumps(nuclei, separators=(',', ':'), allow_nan=False)
                (run / (filename + '.js')).write_text(f'window.loadField({k+1},{data});\n')
            views.append({'name': f'c{cx:04}_r{cy:04}', 'stain': summary['stain'], 'image': filename + '.jpg',
                          'data': filename + '.js' if nuclei else None, 'origin': [x,y], 'n': len(nuclei)})

        # A nucleus may move to a neighbouring core after pixel arbitration. Group its
        # contour by the final center, flushing complete rows to bound host memory.
        cursor = 0
        with gzip.open(run / 'nuclei.csv.gz', 'rt') as f:
            for row, records in groupby(csv.DictReader(f), key=lambda r: int(r['tile_row'])):
                for n in records:
                    x, y, g = int(n['grid_x']), int(n['grid_y']), int(n['grade'])
                    key = (y // step)*cols + x // step
                    origin_x, origin_y = (key % cols) * step, (key // cols) * step
                    polygon = json.loads(n['polygon_grid'])
                    holes = json.loads(n['holes_grid'])
                    local_polygon = [[px - origin_x, py - origin_y] for px, py in polygon]
                    local_holes = [[[px - origin_x, py - origin_y] for px, py in hole] for hole in holes]
                    buckets[key].append([
                        x % step, y % step, g, float(n['dab_mean_rgb2hed']),
                        float(n['confidence']), int(n['nucleus_id']), local_polygon, local_holes,
                    ])
                    layers[g][int((y+.5)*overview.height/grid.ny), int((x+.5)*overview.width/grid.nx)] = 255
                    observed[g] += 1
                while cursor < row * cols:
                    write_field(cursor)
                    cursor += 1
        for k in range(cursor, rows * cols):
            write_field(k)
        if observed != counts or buckets:
            raise ValueError('WSI viewer nucleus counts disagree with exported predictions')
        overview.save(fields / 'map.jpg', quality=94, subsampling=0)
        for i, alpha in enumerate(layers):
            layer = Image.new('RGBA', overview.size, tuple(colors[i]))
            layer.putalpha(Image.fromarray(alpha))
            layer.save(fields / f'grade_{i}.png')
    return views
