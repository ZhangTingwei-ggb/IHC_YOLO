"""Stream IHC slides on a common physical grid and reconcile nuclei across tile seams."""
from collections import Counter, defaultdict, deque
from contextlib import ExitStack, closing
from io import BytesIO
import csv
from dataclasses import dataclass, field
import gzip
import json
import math
import struct
import time
import warnings

import cv2
import numpy as np
from PIL import Image

from ihc_pipeline.common import save_json
from ihc_pipeline.wsi import WSIReader, valid_tissue_pixels
from .dab import COLORS, GRADES, grade_candidates, summarize
from .masks import candidate_masks
from .preview import contour_overlay


MPP = .5
POINTS_MAGIC = b'PAWSPT01'
POINTS_HEADER = struct.Struct('<8sI')
POINTS_DTYPE = np.dtype([('grid_x', '<u4'), ('grid_y', '<u4'), ('grade', 'u1')])
CONTOUR_MAGIC = b'PAWSCN01'
CONTOUR_HEADER = struct.Struct('<8sIB3x')
CONTOUR_FEATURE_HEADER = struct.Struct('<BH')
CONTOUR_RING_HEADER = struct.Struct('<I')
DAB_FILE = 'dab.bin'
DAB_MAGIC = b'PAWSDAB1'
DAB_HEADER = struct.Struct('<8sII')


class DabWriter:
    """Keep the original point and contour formats; both use this same nucleus order."""

    def __init__(self, stream):
        self.stream = stream
        self.starts = [0]
        stream.write(DAB_HEADER.pack(DAB_MAGIC, 0, 0))

    def write_tile(self, scores):
        # Preserve the score used by bisect_right, even at an exact calibration boundary.
        values = np.fromiter(scores, dtype='<f8')
        if not len(values) or not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError('Expected one finite non-negative DAB value per nucleus')
        self.stream.write(values.tobytes())
        self.starts.append(self.starts[-1] + len(values))

    def finish(self, point_count, tile_count):
        if self.starts[-1] != point_count or len(self.starts) != tile_count + 1:
            raise ValueError('DAB counts do not match the point and contour archives')
        # The last offset is a sentinel. Put the index last so slides stream in one pass.
        self.stream.write(np.asarray(self.starts, dtype='<u4').tobytes())
        self.stream.seek(0)
        self.stream.write(DAB_HEADER.pack(DAB_MAGIC, point_count, tile_count))


@dataclass
class Grid:
    x: int
    y: int
    width: int
    height: int
    nx: int
    ny: int

    @classmethod
    def from_slide(cls, reader, roi):
        x, y, w, h = roi or (0, 0, reader.width, reader.height)
        if min(x, y) < 0 or min(w, h) < 1 or x+w > reader.width or y+h > reader.height:
            raise ValueError('ROI must be a positive rectangle within the level-0 slide')
        return cls(x, y, w, h, math.ceil(w * reader.mpp_x / MPP), math.ceil(h * reader.mpp_y / MPP))

    def level0(self, x, y):
        return (self.x + (x + .5) * self.width / self.nx,
                self.y + (y + .5) * self.height / self.ny)

    def read(self, reader, left, top, size, scale=1):
        if scale != 1:
            return reader.read_um(
                self.x * reader.mpp_x + left * MPP,
                self.y * reader.mpp_y + top * MPP,
                size,
                size,
                MPP * scale,
            )

        # Anchor the sampling grid to the whole ROI so adjacent tiles use identical RGB
        # at every shared grid pixel, even at fractional level-0 downsampling ratios.
        positions = (np.arange(size) + .5) * scale - .5
        x, y = self.level0(positions + left, positions + top)
        x0, y0 = max(self.x, math.floor(x[0] - .5)), max(self.y, math.floor(y[0] - .5))
        x1 = min(self.x + self.width, math.ceil(x[-1] - .5) + 1)
        y1 = min(self.y + self.height, math.ceil(y[-1] - .5) + 1)
        rgba = reader.slide.read_region((x0, y0), 0, (x1-x0, y1-y0))
        white = Image.new('RGB', rgba.size, 'white')
        white.paste(rgba, mask=rgba.getchannel('A'))
        # Quantize in level-0 space before converting to tile-local float32. OpenCV
        # uses 1/32-pixel interpolation bins, and rounding locally can flip a bin.
        mx, my = np.meshgrid((np.rint((x - .5)*32)/32 - x0).astype('f'),
                             (np.rint((y - .5)*32)/32 - y0).astype('f'))
        return cv2.remap(np.asarray(white), mx, my, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))


@dataclass(eq=False)
class Tile:
    col: int
    row: int
    left: int
    top: int
    rgb: np.ndarray | None
    candidates: list
    removed: set = field(default_factory=set)
    links: list = field(default_factory=list)
    lost: dict = field(default_factory=lambda: defaultdict(list))

    def __post_init__(self):
        boxes = np.array([cv2.boundingRect(c[1]) for c in self.candidates], dtype=np.int32).reshape(-1, 4)
        boxes[:, :2] += [self.left, self.top]
        boxes[:, 2:] += boxes[:, :2]
        self.boxes = boxes

    def coordinates(self, i):
        ys, xs = np.divmod(self.candidates[i][2], self.rgb.shape[1])
        return xs + self.left, ys + self.top

    def connect(self, other, threshold):
        """Record mask conflicts with a later neighbour, including diagonal seams."""
        if not self.candidates or not other.candidates:
            return
        a, b = self.boxes, other.boxes
        near = ((a[:, 0] < other.left + other.rgb.shape[1]) & (a[:, 2] > other.left) &
                (a[:, 1] < other.top + other.rgb.shape[0]) & (a[:, 3] > other.top))
        for i in np.flatnonzero(near):
            if i in self.removed:
                continue
            x0, y0, x1, y1 = a[i]
            adjacent = (b[:, 0] < x1) & (b[:, 2] > x0) & (b[:, 1] < y1) & (b[:, 3] > y0)
            if not adjacent.any():
                continue
            ax, ay = self.coordinates(i)
            for j in np.flatnonzero(adjacent):
                if j in other.removed:
                    continue
                bx, by = other.coordinates(j)
                # Encode both coordinates without wrapping a row at a tile boundary.
                _, ia, ib = np.intersect1d((ay.astype(np.int64) << 32) + ax,
                                           (by.astype(np.int64) << 32) + bx,
                                           assume_unique=True, return_indices=True)
                if not len(ia):
                    continue
                if len(ia) >= threshold * (len(ax) + len(bx) - len(ia)):
                    if self.candidates[i][0] >= other.candidates[j][0]:
                        other.removed.add(j)
                    else:
                        self.removed.add(i)
                        break
                else:
                    self.links.append((i, other, j, ia, ib))

    def finish(self, thresholds, skipped, stats):
        # By now all the neighbours of both participants have gone through mask NMS.
        for i, other, j, ia, ib in self.links:
            if i in self.removed or j in other.removed:
                continue
            ax, ay = self.coordinates(i)
            bx, by = other.coordinates(j)
            da = (ax[ia]-ax.mean())**2 + (ay[ia]-ay.mean())**2
            db = (bx[ib]-bx.mean())**2 + (by[ib]-by.mean())**2
            a_wins = (da < db) | ((da == db) & (self.candidates[i][0] >= other.candidates[j][0]))
            self.lost[i].extend(self.candidates[i][2][ia[~a_wins]])
            other.lost[j].extend(other.candidates[j][2][ib[a_wins]])
            stats['cross_tile_pairs_split'] += 1
        skipped['cross_tile_mask_nms'] += len(self.removed)
        kept, lost = [], {}
        for i, candidate in enumerate(self.candidates):
            if i not in self.removed:
                if self.lost.get(i):
                    lost[len(kept)] = np.unique(self.lost[i])
                kept.append(candidate)
        return grade_candidates(self.rgb, kept, thresholds, skipped, stats, lost)


def infer_tiles(reader, grid, detect, args, thresholds, skipped, stats, truncated):
    size, margin = args.tile_size, args.margin
    step = size - 2 * margin
    if size < 1 or margin < 0 or 2 * margin > step:
        raise ValueError('Choose a positive tile size and a margin between 0 and one quarter of it')
    cols, rows = math.ceil(grid.nx / step), math.ceil(grid.ny / step)
    window = deque()
    for row in range(rows):
        current = []
        for col in range(cols):
            left, top = col * step - margin, row * step - margin
            rgb = grid.read(reader, left, top, size)
            w, h = min(step, grid.nx-col*step), min(step, grid.ny-row*step)
            candidates = []
            if valid_tissue_pixels(rgb[margin:margin+h, margin:margin+w]).any():
                result = detect(rgb)
                stats['inferred_tiles'] += 1
                stats['detections'] += len(result.boxes)
                if len(result.boxes) >= args.max_det:
                    truncated.append([col, row])
                # Exclude white padding from all measurements at the four slide/ROI edges.
                x0, y0 = max(0, -left), max(0, -top)
                x1, y1 = min(size, grid.nx-left), min(size, grid.ny-top)
                rgb = rgb[y0:y1, x0:x1]
                left, top = left+x0, top+y0
                core = (margin-x0, margin-y0, margin-x0+w, margin-y0+h)
                polygons = (p - [x0, y0] for p in result.polygons)
                candidates = candidate_masks(polygons, result.boxes.conf.tolist(), rgb.shape[:2],
                                             args.mask_iou, skipped, stats, core=core)
            else:
                stats['blank_tiles'] += 1
                left, top = max(0, left), max(0, top)
            tile = Tile(col, row, left, top, rgb if candidates else None, candidates)
            if current:
                current[-1].connect(tile, args.mask_iou)
            if window:
                for neighbour in window[-1][max(0, col-1):col+2]:
                    neighbour.connect(tile, args.mask_iou)
            current.append(tile)
        window.append(current)
        print(f'WSI row {row+1}/{rows}  detected={stats["detections"]}  blank tiles={stats["blank_tiles"]}')
        if len(window) == 3:
            for tile in window.popleft():
                yield tile, tile.finish(thresholds, skipped, stats)
    for line in window:
        for tile in line:
            yield tile, tile.finish(thresholds, skipped, stats)


def predict_slide(args, load_predictor):
    started = time.monotonic()
    timings = {}
    if args.mpp is not None and not .05 <= args.mpp <= 5:
        raise ValueError('Invalid level-0 MPP override')
    if not args.wsi.is_file():
        raise FileNotFoundError(args.wsi)
    phase_started = time.monotonic()
    with closing(WSIReader(args.wsi, args.mpp)) as reader:
        timings['slide_open_seconds'] = time.monotonic() - phase_started
        phase_started = time.monotonic()
        grid = Grid.from_slide(reader, args.roi)
        timings['grid_setup_seconds'] = time.monotonic() - phase_started
        phase_started = time.monotonic()
        detect, thresholds, metadata = load_predictor(args)
        timings['model_setup_seconds'] = time.monotonic() - phase_started
        timings['model_prediction_seconds'] = 0.0

        def timed_detect(rgb):
            phase = time.monotonic()
            result = detect(rgb)
            timings['model_prediction_seconds'] += time.monotonic() - phase
            return result

        write_slide(reader, grid, args, timed_detect, thresholds, metadata, started, timings)


def write_packed_points(stream, tile, nuclei):
    """Write exact grid-pixel centers and grades for the PathoAlign viewport index."""
    records = np.empty(len(nuclei), dtype=POINTS_DTYPE)
    records['grid_x'] = np.fromiter(
        (tile.left + int(nucleus['point_x']) for nucleus in nuclei),
        dtype=np.uint32, count=len(nuclei),
    )
    records['grid_y'] = np.fromiter(
        (tile.top + int(nucleus['point_y']) for nucleus in nuclei),
        dtype=np.uint32, count=len(nuclei),
    )
    records['grade'] = np.fromiter(
        (int(nucleus['grade']) for nucleus in nuclei),
        dtype=np.uint8, count=len(nuclei),
    )
    stream.write(records.tobytes())
    return len(records)


def write_packed_contours(stream, nuclei, width, height):
    """Write local nucleus rings as a compact, range-readable PathoAlign tile."""
    coordinate_width = 2 if max(width, height) <= 65536 else 4
    coordinate_dtype = '<u2' if coordinate_width == 2 else '<u4'
    payload = bytearray(CONTOUR_HEADER.pack(CONTOUR_MAGIC, len(nuclei), coordinate_width))
    for nucleus in nuclei:
        rings = [nucleus['polygon'], *nucleus['holes']]
        if len(rings) > 65535:
            raise ValueError('Too many rings in a nucleus contour')
        payload.extend(CONTOUR_FEATURE_HEADER.pack(int(nucleus['grade']), len(rings)))
        for ring in rings:
            points = np.asarray(ring).reshape(-1, 2)
            if len(points) < 3 or np.any(points < 0) or np.any(points[:, 0] >= width) or np.any(points[:, 1] >= height):
                raise ValueError('Nucleus contour lies outside its image tile')
            payload.extend(CONTOUR_RING_HEADER.pack(len(points)))
            payload.extend(points.astype(coordinate_dtype, copy=False).tobytes())
    stream.write(payload)
    return len(payload)


def write_image_pyramid(reader, grid, output, tile_size=256, quality=88):
    """Write a streamable, single-file deep-zoom image pyramid for image_view."""
    max_level = max(
        0,
        math.ceil(math.log2(max(grid.nx, grid.ny) / tile_size)),
    )
    archive_path = output / 'wsi_pyramid.bin'
    tile_index = {}

    with archive_path.open('wb') as archive:
        for level in range(max_level + 1):
            scale = 2 ** (max_level - level)
            level_width = math.ceil(grid.nx / scale)
            level_height = math.ceil(grid.ny / scale)
            columns = math.ceil(level_width / tile_size)
            rows = math.ceil(level_height / tile_size)
            for row in range(rows):
                for column in range(columns):
                    left = column * tile_size * scale
                    top = row * tile_size * scale
                    rgb = grid.read(reader, left, top, tile_size, scale)
                    buffer = BytesIO()
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore', UserWarning)
                        Image.fromarray(rgb).save(
                            buffer,
                            format='JPEG',
                            quality=quality,
                            subsampling=0,
                        )
                    encoded = buffer.getvalue()
                    key = f'{level}/{column}_{row}.jpg'
                    tile_index[key] = [archive.tell(), len(encoded)]
                    archive.write(encoded)

    return {
        'file': archive_path.name,
        'tile_size': tile_size,
        'max_level': max_level,
        'quality': quality,
        'tiles': tile_index,
    }


def write_analysis_images(output, pyramid, grid, point_count, examples, contour_width):
    """Build review images from the pyramid already written for PathoAlign."""
    max_level = pyramid['max_level']
    tile_size = pyramid['tile_size']
    level = 0
    for candidate in range(max_level, -1, -1):
        scale = 2 ** (max_level - candidate)
        if max(math.ceil(grid.nx / scale), math.ceil(grid.ny / scale)) <= 3200:
            level = candidate
            break

    scale = 2 ** (max_level - level)
    width = math.ceil(grid.nx / scale)
    height = math.ceil(grid.ny / scale)
    thumbnail = np.full((height, width, 3), 255, dtype=np.uint8)
    archive_path = output / pyramid['file']
    with archive_path.open('rb') as archive:
        columns = math.ceil(width / tile_size)
        rows = math.ceil(height / tile_size)
        for row in range(rows):
            for column in range(columns):
                key = f'{level}/{column}_{row}.jpg'
                start, length = pyramid['tiles'][key]
                archive.seek(start)
                with Image.open(BytesIO(archive.read(length))) as tile_image:
                    tile = np.asarray(tile_image.convert('RGB'))
                left, top = column * tile_size, row * tile_size
                copy_width = min(tile_size, width - left, tile.shape[1])
                copy_height = min(tile_size, height - top, tile.shape[0])
                thumbnail[top:top + copy_height, left:left + copy_width] = tile[:copy_height, :copy_width]

    Image.fromarray(thumbnail).save(output / 'thumbnail.jpg', quality=94)
    overview = thumbnail.copy()
    records = np.fromfile(output / 'points.bin', dtype=POINTS_DTYPE, offset=POINTS_HEADER.size)
    if len(records) != point_count:
        raise RuntimeError(f'Packed point count mismatch while making overview: {len(records)} != {point_count}')
    if point_count:
        x = np.minimum(((records['grid_x'].astype(np.float64) + .5) * width / grid.nx).astype(np.intp), width - 1)
        y = np.minimum(((records['grid_y'].astype(np.float64) + .5) * height / grid.ny).astype(np.intp), height - 1)
        grades = records['grade']
        for grade, color in enumerate(COLORS):
            selected = grades == grade
            overview[y[selected], x[selected]] = color
    Image.fromarray(overview).save(output / 'overview.png')

    if examples:
        overlay_dir = output / 'overlays'
        overlay_dir.mkdir(exist_ok=True)
        for _, tile_id, rgb, nuclei in examples:
            overlay = contour_overlay(rgb, nuclei, contour_width)
            Image.fromarray(overlay).save(overlay_dir / f'{tile_id}.png')
        _, _, rgb, nuclei = examples[-1]
        Image.fromarray(np.hstack([rgb, contour_overlay(rgb, nuclei, contour_width)])).save(
            output / 'preview.png')


def write_slide(reader, grid, args, detect, thresholds, metadata, started=None, timings=None):
    if started is None:
        started = time.monotonic()
    if timings is None:
        timings = {}
    output = args.output
    keep_analysis = bool(getattr(args, 'keep_analysis', False))
    contour_path = output / 'contours.bin'
    stats, skipped, counts = Counter(), Counter(), Counter()
    truncated, tile_rows, examples, prediction_tiles = [], [], [], []
    total = tile_count = point_count = contour_count = 0
    point_binary_seconds = contour_binary_seconds = analysis_rows_seconds = 0.0
    visual_seconds = 0.0

    csv_fields = ['nucleus_id', 'tile_col', 'tile_row', 'point_x_level0', 'point_y_level0', 'grid_x', 'grid_y',
                  'confidence', 'nucleus_pixels', 'dab_mean_rgb2hed', 'grade', 'polygon_grid', 'holes_grid']
    point_path = output / 'points.bin'
    with ExitStack() as stack:
        point_file = stack.enter_context(point_path.open('wb+'))
        point_file.write(POINTS_HEADER.pack(POINTS_MAGIC, 0))
        contour_file = stack.enter_context(contour_path.open('wb'))
        dab_writer = DabWriter(stack.enter_context((output / DAB_FILE).open('wb')))
        csv_writer = geo = None
        if keep_analysis:
            csv_file = stack.enter_context(gzip.open(output / 'nuclei.csv.gz', 'wt', compresslevel=3, newline=''))
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow(csv_fields)
            geo = stack.enter_context((output / 'points.geojson').open('w', encoding='utf-8'))
            geo.write('{"type":"FeatureCollection","features":[\n')

        pipeline_started = time.monotonic()
        for tile, nuclei in infer_tiles(reader, grid, detect, args, thresholds, skipped, stats, truncated):
            tile_count += 1
            grades = Counter(n['grade'] for n in nuclei)
            counts.update(grades)
            tile_id = f'c{tile.col:04}_r{tile.row:04}'
            if keep_analysis:
                tile_rows.append({'tile': tile_id, 'grid_left': tile.left, 'grid_top': tile.top,
                                  **summarize([grades[i] for i in range(4)])})
                if nuclei and args.overlays:
                    if len(examples) < args.overlays or len(nuclei) > examples[0][0]:
                        examples.append((len(nuclei), tile_id, tile.rgb, nuclei))
                        examples.sort(key=lambda item: item[0])
                        if len(examples) > args.overlays:
                            examples.pop(0)

            if nuclei:
                contour_started = time.monotonic()
                contour_offset = contour_file.tell()
                contour_length = write_packed_contours(
                    contour_file, nuclei, int(tile.rgb.shape[1]), int(tile.rgb.shape[0]))
                contour_binary_seconds += time.monotonic() - contour_started
                prediction_tiles.append({
                    'file': contour_path.name,
                    'offset': contour_offset,
                    'length': contour_length,
                    'origin_grid': [tile.left, tile.top],
                    'width': int(tile.rgb.shape[1]),
                    'height': int(tile.rgb.shape[0]),
                })
                contour_count += 1

                point_started = time.monotonic()
                point_count += write_packed_points(point_file, tile, nuclei)
                dab_writer.write_tile(n['dab_mean_rgb2hed'] for n in nuclei)
                point_binary_seconds += time.monotonic() - point_started

            if keep_analysis:
                row_started = time.monotonic()
                for nucleus in nuclei:
                    gx = tile.left + nucleus['point_x']
                    gy = tile.top + nucleus['point_y']
                    x, y = grid.level0(gx, gy)
                    grade, dab, confidence = nucleus['grade'], nucleus['dab_mean_rgb2hed'], nucleus['confidence']
                    if csv_writer:
                        offset = [tile.left, tile.top]
                        csv_writer.writerow([
                            total, tile.col, tile.row, x, y, gx, gy, confidence,
                            nucleus['nucleus_pixels'], dab, grade,
                            json.dumps((nucleus['polygon'] + offset).tolist(), separators=(',', ':')),
                            json.dumps([(hole + offset).tolist() for hole in nucleus['holes']],
                                       separators=(',', ':')),
                        ])
                    if geo:
                        feature = {
                            'type': 'Feature', 'geometry': {'type': 'Point', 'coordinates': [x, y]},
                            'properties': {
                                'objectType': 'detection', 'name': str(total),
                                'classification': {'name': 'DAB ' + GRADES[grade], 'color': COLORS[grade]},
                                'measurements': {'DAB': dab, 'confidence': confidence, 'grade': grade},
                            },
                        }
                        if total:
                            geo.write(',\n')
                        geo.write(json.dumps(feature, separators=(',', ':'), allow_nan=False))
                    total += 1
                analysis_rows_seconds += time.monotonic() - row_started
            else:
                total += len(nuclei)

        pipeline_seconds = time.monotonic() - pipeline_started
        if geo:
            geo.write('\n]}\n')
        point_file.seek(0)
        point_file.write(POINTS_HEADER.pack(POINTS_MAGIC, point_count))
        dab_writer.finish(point_count, len(prediction_tiles))

    if point_count != total:
        raise RuntimeError(f'Packed point count mismatch: {point_count} != {total}')
    if total + sum(skipped.values()) != stats['detections']:
        raise RuntimeError('WSI nucleus accounting mismatch')

    if keep_analysis and tile_rows:
        with (output / 'tiles.csv').open('w', newline='') as tile_file:
            writer = csv.DictWriter(tile_file, fieldnames=tile_rows[0])
            writer.writeheader()
            writer.writerows(tile_rows)

    pyramid_started = time.monotonic()
    pyramid = write_image_pyramid(
        reader,
        grid,
        output,
        tile_size=args.pyramid_tile_size,
        quality=args.pyramid_quality,
    )
    pyramid_seconds = time.monotonic() - pyramid_started
    if keep_analysis:
        visual_started = time.monotonic()
        write_analysis_images(
            output, pyramid, grid, point_count, examples, args.contour_width)
        visual_seconds = time.monotonic() - visual_started

    elapsed = round(time.monotonic() - started, 2)
    timing_report = {
        **{key: round(value, 2) for key, value in timings.items()},
        'tile_pipeline_seconds': round(pipeline_seconds, 2),
        'point_binary_write_seconds': round(point_binary_seconds, 2),
        'contour_binary_write_seconds': round(contour_binary_seconds, 2),
        'analysis_row_export_seconds': round(analysis_rows_seconds, 2),
        'diagnostic_image_seconds': round(visual_seconds, 2),
        'pyramid_seconds': round(pyramid_seconds, 2),
        'total_seconds': elapsed,
    }
    image_view_export = {
        'contour_file': contour_path.name,
        'points_file': point_path.name,
        'points_format': 'pathoalign-packed-v1',
        'contour_format': 'pathoalign-contours-v1',
        'dab_file': DAB_FILE,
        'dab_format': 'pathoalign-dab-v1',
    }
    save_json(output / 'summary.json', {
        **metadata, 'mode': 'wsi', 'wsi': str(args.wsi.resolve()), 'stain': args.stain,
        'scope': 'all evaluable IHC nuclei in ROI' if args.roi else 'all evaluable IHC nuclei in whole slide',
        'whole_slide_processed': not args.roi, 'slide_size_level0': [reader.width, reader.height],
        'mpp': [reader.mpp_x, reader.mpp_y], 'mpp_source': reader.mpp_source, 'target_mpp': MPP,
        'grid': vars(grid), 'tile_size': args.tile_size, 'margin': args.margin, 'tiles': tile_count,
        'mask_iou': args.mask_iou, 'stats': dict(stats), 'skipped': dict(skipped), 'hit_max_det': truncated,
        'image_view_export': {**image_view_export, 'contour_tiles': contour_count, 'pyramid_archive': pyramid['file']},
        'analysis_exports': keep_analysis,
        'timings_seconds': timing_report, 'elapsed_seconds': elapsed,
        **summarize([counts[i] for i in range(4)])})
    save_json(output / 'image_view_wsi.json', {
        'format': 'pathoalign-wsi',
        'version': 2,
        'slide_name': args.wsi.name,
        'stain': args.stain,
        'image': {
            'file': pyramid['file'],
            'width': grid.nx,
            'height': grid.ny,
            'tile_size': pyramid['tile_size'],
            'max_level': pyramid['max_level'],
            'tiles': pyramid['tiles'],
        },
        **image_view_export,
        'grid_origin_level0': [grid.x, grid.y],
        'level0_mpp': [reader.mpp_x, reader.mpp_y],
        'target_mpp': MPP,
        'prediction_tiles': prediction_tiles,
        'grade_colors_rgb': dict(zip(GRADES, COLORS)),
        'grade_thresholds': thresholds,
        'whole_slide_processed': not args.roi,
    })
    print(f'WSI prediction complete: {total} nuclei in {elapsed:.2f} s')
    print(f'PathoAlign export: {contour_count} contour tiles, {point_count} packed points')
    print(f'Timings: {json.dumps(timing_report, ensure_ascii=False)}')
    print(output / 'summary.json')
