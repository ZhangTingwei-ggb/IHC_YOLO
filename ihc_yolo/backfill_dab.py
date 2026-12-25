"""Add dab.bin to a compact PathoAlign WSI run without running the detector again."""
import argparse
from bisect import bisect_right
from contextlib import ExitStack, closing
import csv
import gzip
import json
import math
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryFile

import numpy as np
from openslide import OpenSlideError
from skimage.color import rgb2hed

from .dab import check_thresholds
from .masks import pixel_indices
from .slide import (
    CONTOUR_FEATURE_HEADER, CONTOUR_HEADER, CONTOUR_MAGIC, CONTOUR_RING_HEADER,
    DAB_FILE, DabWriter, Grid, MPP, POINTS_DTYPE, POINTS_HEADER, POINTS_MAGIC, WSIReader,
)
from .validate_slide import features


def read_contours(data, width, height):
    """Decode one indexed contours.bin tile, including interior rings."""
    magic, count, size = CONTOUR_HEADER.unpack_from(data)
    if magic != CONTOUR_MAGIC or size not in (2, 4) or not count:
        raise ValueError('Invalid contour tile header')
    offset = CONTOUR_HEADER.size
    for _ in range(count):
        grade, number = CONTOUR_FEATURE_HEADER.unpack_from(data, offset)
        offset += CONTOUR_FEATURE_HEADER.size
        if grade > 3 or not number:
            raise ValueError('Invalid contour grade or ring count')
        rings = []
        for _ in range(number):
            length, = CONTOUR_RING_HEADER.unpack_from(data, offset)
            offset += CONTOUR_RING_HEADER.size
            if length < 3 or offset + 2 * length * size > len(data):
                raise ValueError('Invalid contour ring length')
            points = np.frombuffer(data, dtype=f'<u{size}', count=2 * length, offset=offset)
            ring = points.reshape(-1, 2)
            if np.any(ring[:, 0] >= width) or np.any(ring[:, 1] >= height):
                raise ValueError('Contour outside its tile')
            rings.append(ring.astype(np.int32))
            offset += 2 * length * size
        yield grade, rings
    if offset != len(data):
        raise ValueError('Unexpected trailing contour bytes')


def csv_scores(stream):
    for row in csv.DictReader(stream):
        yield (int(row['nucleus_id']), int(row['grid_x']), int(row['grid_y']),
               int(row['grade']), float(row['dab_mean_rgb2hed']))


def geo_scores(path, grid):
    for feature in features(path):
        props = feature['properties']
        measurements = props['measurements']
        x, y = feature['geometry']['coordinates']
        # Invert Grid.level0 with the original rounded grid, including nonzero ROIs.
        gx = (x - grid.x) * grid.nx / grid.width - .5
        gy = (y - grid.y) * grid.ny / grid.height - .5
        if abs(gx - round(gx)) > 1e-7 or abs(gy - round(gy)) > 1e-7:
            raise ValueError('GeoJSON coordinates do not match the prediction grid')
        yield int(props['name']), round(gx), round(gy), int(measurements['grade']), float(measurements['DAB'])


def read_summary(run, manifest):
    path = run / 'summary.json'
    if not path.is_file():
        return {}
    summary = json.loads(path.read_text())
    original_name = Path((summary.get('wsi') or '').replace('\\', '/')).name
    if (summary.get('mode') != 'wsi' or
            (original_name and manifest.get('slide_name') and original_name != manifest['slide_name']) or
            any(summary[k] != manifest[k] for k in ('stain', 'whole_slide_processed', 'target_mpp')
                if k in summary and k in manifest) or
            ('mpp' in summary and summary['mpp'] != manifest['level0_mpp'])):
        raise ValueError('summary.json does not match this WSI manifest')
    return summary


def original_grid(stack, path, manifest, summary):
    if not path or not Path(path).is_file():
        raise FileNotFoundError('Original WSI unavailable; specify --wsi /path/to/original')
    mpp = manifest['level0_mpp']
    override = mpp[0] if summary.get('mpp_source') == 'explicit_override' else None
    if not summary:
        if not manifest.get('whole_slide_processed'):
            raise ValueError('Rescoring an ROI requires the exact level-0 rectangle in summary.json')
        # Whole-slide exports can recover the unrounded dimensions from the source.
        override = mpp[0] if mpp[0] == mpp[1] else None
    reader = stack.enter_context(closing(WSIReader(path, override)))
    grid = Grid(**summary['grid']) if summary else Grid.from_slide(reader, None)
    if ((summary and [reader.width, reader.height] != summary['slide_size_level0']) or
            [reader.mpp_x, reader.mpp_y] != mpp or manifest['target_mpp'] != MPP or
            Grid.from_slide(reader, (grid.x, grid.y, grid.width, grid.height)) != grid):
        raise ValueError('Original WSI dimensions or physical resolution differ from the run')
    return reader, grid


def backfill(run, wsi=None):
    run = Path(run)
    manifest = json.loads((run / 'image_view_wsi.json').read_text())
    if manifest.get('format') != 'pathoalign-wsi' or manifest.get('version') != 2:
        raise ValueError('Expected a compact v2 run. For v1 with DAB in points.geojson, open the folder directly.')
    output = run / DAB_FILE
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    tiles = manifest['prediction_tiles']
    csv_path, geo_path = run / 'nuclei.csv.gz', run / 'points.geojson'
    use_csv = wsi is None and csv_path.is_file()
    # CSV grid coordinates need no conversion; retain support for runs whose
    # summary was not kept. Older manifests may instead store calibration there.
    summary = {} if use_csv and manifest.get('grade_thresholds') else read_summary(run, manifest)
    cutoffs = manifest.get('grade_thresholds') or summary.get('calibration', {}).get('thresholds', ())
    thresholds = check_thresholds(cutoffs)
    point_path = run / manifest['points_file']
    contour_name = manifest['contour_file']
    with ExitStack() as stack:
        points = stack.enter_context(point_path.open('rb'))
        contours = stack.enter_context((run / contour_name).open('rb'))
        magic, count = POINTS_HEADER.unpack(points.read(POINTS_HEADER.size))
        if magic != POINTS_MAGIC or point_path.stat().st_size != POINTS_HEADER.size + count * POINTS_DTYPE.itemsize:
            raise ValueError('Invalid points.bin header or record count')

        reader = None
        if use_csv:
            source = csv_path.name
            scores = csv_scores(stack.enter_context(gzip.open(csv_path, 'rt', newline='')))
        else:
            if wsi is None and geo_path.is_file() and summary:
                source = geo_path.name
                grid = Grid(**summary['grid'])
                scores = stack.enter_context(closing(geo_scores(geo_path, grid)))
            else:
                source = 'original WSI'
                reader, grid = original_grid(stack, wsi or summary.get('wsi'), manifest, summary)
            if ([grid.x, grid.y] != manifest['grid_origin_level0'] or
                    (grid.nx, grid.ny) != (manifest['image']['width'], manifest['image']['height'])):
                raise ValueError('Prediction grid does not match the WSI manifest')

        # Only publish a file once all IDs, positions, masks and original grades agree.
        temp = stack.enter_context(TemporaryFile(dir=run))
        writer = DabWriter(temp)
        index = 0
        print(f'Reading {source}: {count} nuclei in {len(tiles)} tiles')
        for tile_index, tile in enumerate(tiles):
            if (tile['file'] != contour_name or tile['offset'] != contours.tell() or
                    tile['length'] < CONTOUR_HEADER.size):
                raise ValueError(f'Unexpected contour order at tile {tile_index}')
            data = contours.read(tile['length'])
            if len(data) != tile['length']:
                raise ValueError(f'Truncated contours at tile {tile_index}')
            left, top = tile['origin_grid']
            width, height = tile['width'], tile['height']
            if (min(left, top) < 0 or min(width, height) < 1 or
                    left + width > manifest['image']['width'] or top + height > manifest['image']['height']):
                raise ValueError(f'Contour tile {tile_index} outside prediction grid')
            if reader is not None:
                rgb = grid.read(reader, left, top, max(width, height))[:height, :width]
                dab = rgb2hed(rgb)[:, :, 2].copy()
            values = []
            for grade, rings in read_contours(data, width, height):
                record = points.read(POINTS_DTYPE.itemsize)
                if len(record) != POINTS_DTYPE.itemsize:
                    raise ValueError('More contours than point records')
                x, y, point_grade = np.frombuffer(record, dtype=POINTS_DTYPE)[0].tolist()
                if point_grade != grade or not (left <= x < left + width and top <= y < top + height):
                    raise ValueError(f'Contour/point mismatch at nucleus {index}')
                if reader is None:
                    row = next(scores, None)
                    if row is None or row[:4] != (index, x, y, grade):
                        raise ValueError(f'Analysis/point mismatch at nucleus {index}')
                    value = row[4]
                else:
                    pixels = pixel_indices(rings[0], dab.shape, rings[1:])
                    if (y - top) * width + (x - left) not in pixels:
                        raise ValueError(f'Point outside contour at nucleus {index}')
                    value = float(dab.ravel()[pixels].mean())
                if not math.isfinite(value) or value < 0 or bisect_right(thresholds, value) != grade:
                    raise ValueError(f'DAB disagrees with the original grade at nucleus {index}')
                values.append(value)
                index += 1
            writer.write_tile(values)
            if (tile_index + 1) % 100 == 0:
                print(f'{tile_index + 1}/{len(tiles)} tiles, {index}/{count} nuclei')
        if contours.read(1) or (reader is None and next(scores, None) is not None):
            raise ValueError('Extra contours or analysis records')
        writer.finish(count, len(tiles))
        temp.seek(0)
        destination = output.open('xb')
        try:
            with destination:
                shutil.copyfileobj(temp, destination)
        except BaseException:
            output.unlink(missing_ok=True)
            raise
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='Existing compact WSI prediction directory')
    parser.add_argument('--wsi', type=Path, help='Rescore saved masks on the original WSI instead of using analysis files')
    args = parser.parse_args()
    try:
        print(backfill(args.run, args.wsi))
    except (OSError, EOFError, ValueError, KeyError, csv.Error, struct.error, OpenSlideError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
