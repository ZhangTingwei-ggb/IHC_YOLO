"""Detect and grade nuclei in IHC patches or a whole-slide image."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from ihc_pipeline.common import DATA, configure_runtime, read_manifest, save_json, select_rows, sha256_file
from . import ROOT, THRESHOLDS
from .agreement import Agreement, reference
from .dab import COLORS, GRADES, check_thresholds, grade_nuclei, summarize
from .model import predict_nuclei
from .train import BINARY_CLASSES


FIELDS = ('sample_id', 'stain', 'nucleus_id', 'confidence', 'center_x', 'center_y', 'point_x', 'point_y',
          'x0', 'y0', 'x1', 'y1', 'nucleus_pixels', 'dab_mean_rgb2hed', 'grade', 'polygon', 'holes')
MASK_STATS = ('overlap_pixels_before_mask_nms', 'contested_pixels', 'reshaped_nuclei', 'changed_grades')
SPLITS = ('train', 'val', 'test')


def inputs(args):
    if args.source:
        source = args.source
        files = sorted(source.iterdir()) if source.is_dir() else [source]
        paths = [p for p in files if p.is_file() and p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.tif', '.tiff'}]
        return [(p, args.stain) for p in paths[:args.limit or None]]
    # Reproduce the split-specific sampling used by the training entry point.
    rows = select_rows(read_manifest(args.data, 'cell'), args.split,
                       12 if args.limit is None else args.limit, args.seed + SPLITS.index(args.split))
    return [(args.data / 'cells_yolo/images' / args.split / (row['sample_id'] + '.png'), row['stain'])
            for row in rows]


def load_predictor(args):
    from ultralytics import YOLO
    from .dense_segmentation import NucleusPredictor
    if not args.weights.is_file():
        raise FileNotFoundError(args.weights)
    calibration = ({'thresholds': args.thresholds, 'method': 'manual'} if args.thresholds
                   else json.loads(args.threshold_file.read_text()))
    thresholds = check_thresholds(calibration['thresholds'])
    output = args.output
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Choose a new --output directory for these predictions: {output}')
    device = configure_runtime(args.seed, memory_fraction=.5)
    cv2.setNumThreads(1)
    model = YOLO(str(args.weights))
    if model.task != 'segment' or list(model.names.values()) not in (['nucleus'], BINARY_CLASSES):
        raise ValueError('Expected IHC YOLO nucleus segmentation weights')
    options = dict(imgsz=args.image_size, conf=args.conf, iou=args.box_iou, max_det=args.max_det,
                   retina_masks=args.retina_masks,
                   agnostic_nms=True, device=0 if device.type == 'cuda' else 'cpu', verbose=False, save=False)
    predictor = NucleusPredictor(overrides=options)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {'weights': str(args.weights.resolve()), 'weights_sha256': sha256_file(args.weights),
                'model_classes': model.names, 'prediction': options, 'contour_width': args.contour_width,
                'calibration': calibration, 'grade_colors_rgb': dict(zip(GRADES, COLORS)),
                'doctor_validated': False,
                'dab_method': 'skimage.color.rgb2hed(RGB)[:,:,2] mean inside exclusive nucleus mask'}

    def detect(rgb):
        return predict_nuclei(model, rgb, predictor=predictor, **options)

    return detect, thresholds, metadata


def predict(args):
    from .preview import contour_overlay, review_patch, save_preview

    started = time.monotonic()
    samples = inputs(args)
    if not samples:
        raise ValueError('No IHC patches found')
    if len({path.stem for path, _ in samples}) != len(samples):
        raise ValueError('Patch filenames must have unique stems')
    output = args.output
    detect, thresholds, metadata = load_predictor(args)
    by_stain = defaultdict(Counter)
    agreements = defaultdict(Agreement)
    skipped, previews, patches = Counter(), {}, []
    with gzip.open(output / 'nuclei.csv.gz', 'wt', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for index, (path, stain) in enumerate(samples):
            with Image.open(path) as image:
                rgb = np.asarray(image.convert('RGB'))
            result = detect(rgb)
            stats = Counter()
            nuclei, rejected = grade_nuclei(rgb, result.polygons, result.boxes.conf.tolist(), thresholds,
                                           mask_iou=args.mask_iou, stats=stats)
            if args.evaluate:
                truth, scores = reference(args.data, args.split, path.stem, rgb.shape[:2])
                matches = agreements[stain].add(truth, scores, nuclei, rgb.shape[:2], thresholds)
                if index < args.overlays:
                    review_patch(output / 'review' / stain, path.stem, rgb, nuclei, truth, scores, matches, thresholds)
            skipped.update(rejected)
            counts = Counter(n['grade'] for n in nuclei)
            by_stain[stain].update(counts)
            for nucleus in nuclei:
                writer.writerow({**nucleus, 'sample_id': path.stem, 'stain': stain,
                                 'polygon': json.dumps(nucleus['polygon'].tolist(), separators=(',', ':')),
                                 'holes': json.dumps([h.tolist() for h in nucleus['holes']], separators=(',', ':'))})
            if index < args.overlays:
                overlay = contour_overlay(rgb, nuclei, args.contour_width)
                (output / 'overlays').mkdir(exist_ok=True)
                Image.fromarray(overlay).save(output / 'overlays' / f'{path.stem}.png')
                if stain not in previews:
                    previews[stain] = (path.stem, rgb, overlay)
            detected = len(result.boxes)
            patches.append({'sample_id': path.stem, 'stain': stain, 'image': str(path.absolute()),
                            'detections': detected, 'skipped': sum(rejected.values()),
                            'mask_nms_removed': rejected['mask_nms'] + rejected['duplicate_mask'],
                            **{key: stats[key] for key in MASK_STATS},
                            'hit_max_det': detected >= args.max_det,
                            **summarize([counts[i] for i in range(4)])})
            print(f'[{index + 1}/{len(samples)}] {path.name}  graded={len(nuclei)}  skipped={sum(rejected.values())}')
    with (output / 'patches.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=patches[0])
        writer.writeheader()
        writer.writerows(patches)
    if previews:
        save_preview(previews, output / 'preview.png')
    if args.evaluate:
        total = Agreement()
        for agreement in agreements.values():
            total.merge(agreement)
        save_json(output / 'agreement.json', {
            'reference': 'automatic nucleus masks and stored single-nucleus DAB scores',
            'doctor_validated': False, 'split': args.split, 'thresholds': thresholds,
            'matching': 'one-to-one by descending full-resolution mask IoU >= 0.50',
            'grade_order': GRADES, 'all': total.report(),
            'by_stain': {stain: agreement.report() for stain, agreement in agreements.items()},
        })
    elapsed = round(time.monotonic() - started, 2)
    save_json(output / 'summary.json', {
        **metadata, 'mode': 'patch', 'split': None if args.source else args.split,
        'elapsed_seconds': elapsed,
        'patches': len(samples), 'nuclei': sum(row['nuclei'] for row in patches),
        'skipped': dict(skipped), 'hit_max_det': [p['sample_id'] for p in patches if p['hit_max_det']],
        'scope': 'all evaluable nuclei per patch',
        'mask_processing': {'mask_iou': args.mask_iou, 'ownership': 'nearest nucleus centroid, confidence tiebreak',
                            **{key: sum(p[key] for p in patches) for key in MASK_STATS}},
        'preview_samples': {k: v[0] for k, v in previews.items()},
        'by_stain': {s: summarize([counts[i] for i in range(4)]) for s, counts in by_stain.items()},
    })
    print(f'Patch prediction complete: {len(samples)} patches, '
          f'{sum(row["nuclei"] for row in patches)} nuclei in {elapsed:.2f} s')
    print(output / 'summary.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, default=ROOT / 'runs/expanded_v1/weights/best.pt')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=DATA)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--source', type=Path, help='IHC patch, patch directory or SVS/NDPI/MRXS slide')
    source.add_argument('--wsi', type=Path, help='Whole slide supported by OpenSlide, including pyramidal TIFF')
    parser.add_argument('--stain', choices=['ER', 'PR', 'KI67', 'unknown'], default='unknown')
    parser.add_argument('--mpp', type=float, help='Override WSI level-0 microns per pixel')
    parser.add_argument('--roi', type=int, nargs=4, metavar=('X','Y','WIDTH','HEIGHT'), help='Level-0 WSI region')
    parser.add_argument('--tile-size', type=int, default=1000, help='WSI tile size at 0.5 microns/pixel')
    parser.add_argument('--margin', type=int, default=64, help='Extra context on each side of a WSI core')
    parser.add_argument('--pyramid-tile-size', type=int, choices=(128, 256, 512), default=256,
                        help='IHC viewer deep-zoom tile edge in pixels')
    parser.add_argument('--pyramid-quality', type=int, default=88,
                        help='JPEG quality for the image_view whole-slide pyramid')
    parser.add_argument('--split', choices=SPLITS, default='test')
    parser.add_argument('--limit', type=int, help='Default 12 dataset patches or all --source images, 0 for all')
    parser.add_argument('--seed', type=int, default=20261211)
    parser.add_argument('--overlays', type=int, default=12,
                        help='Number of patch overlays, or WSI overlays when --keep-analysis is enabled')
    parser.add_argument('--keep-analysis', action='store_true',
                        help='For WSI only, also export nuclei.csv.gz, points.geojson, tiles.csv and preview images')
    parser.add_argument('--contour-width', '--point-radius', dest='contour_width', type=int, default=2,
                        help='Contour line width in original pixels (--point-radius is a compatibility alias)')
    parser.add_argument('--evaluate', action='store_true', help='Compare to dataset masks and DAB scores')
    parser.add_argument('--retina-masks', action=argparse.BooleanOptionalAction, default=True,
                        help='Crop masks at original image resolution')
    parser.add_argument('--image-size', type=int, default=1024)
    parser.add_argument('--conf', type=float, default=.25)
    parser.add_argument('--box-iou', type=float, default=.5, help='YOLO box NMS cutoff')
    parser.add_argument('--mask-iou', type=float, default=.5, help='Nucleus mask NMS cutoff')
    parser.add_argument('--max-det', type=int, default=8192)
    grading = parser.add_mutually_exclusive_group()
    grading.add_argument('--threshold-file', type=Path, default=THRESHOLDS)
    grading.add_argument('--thresholds', type=float, nargs=3, metavar=('WEAK', 'MEDIUM', 'STRONG'))
    args = parser.parse_args()
    if args.source and args.source.is_file() and args.source.suffix.lower() in {'.svs', '.ndpi', '.mrxs', '.scn', '.vms', '.vmu', '.bif'}:
        args.wsi, args.source = args.source, None
    if args.evaluate and (args.source or args.wsi):
        parser.error('--evaluate requires a dataset split with reference polygons and scores')
    if args.keep_analysis and not args.wsi:
        parser.error('--keep-analysis requires --wsi')
    if not args.wsi and (args.roi or args.mpp is not None):
        parser.error('--roi and --mpp require --wsi')
    if args.wsi and args.limit is not None:
        parser.error('For part of a slide use --roi X Y WIDTH HEIGHT')
    if (
        args.contour_width < 1
        or not 0 < args.mask_iou <= 1
        or not 0 < args.box_iou <= 1
        or not 1 <= args.pyramid_quality <= 95
    ):
        parser.error('Use a positive contour width and IoU thresholds in (0, 1]')
    if min(args.limit or 0, args.overlays) < 0 or min(args.image_size, args.max_det) <= 0 or not 0 <= args.conf <= 1:
        parser.error('Invalid sample limit, overlay count, image size, detection limit or confidence')
    if args.wsi:
        from .slide import predict_slide
        predict_slide(args, load_predictor)
    else:
        predict(args)


if __name__ == '__main__':
    main()
