"""Train YOLO11s-seg on IHC nucleus contours and evaluate the held-out patches."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import re
import time
import urllib.request

from ihc_pipeline.common import (DATA, PROJECT, configure_runtime, read_manifest, relative_symlink,
                                 save_json, select_rows, sha256_file)

PRETRAINED = PROJECT / 'weights/pretrained/yolo11s-seg.pt'
BINARY_CLASSES = ['negative_nucleus', 'positive_nucleus']


def ensure_weights(path):
    if not path.is_file():
        if path != PRETRAINED:
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        url = 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s-seg.pt'
        tmp = path.with_suffix('.download')
        urllib.request.urlretrieve(url, tmp)
        if tmp.stat().st_size < 1024 * 1024:
            raise RuntimeError('Unexpectedly small YOLO checkpoint download')
        tmp.replace(path)
        save_json(path.with_suffix('.source.json'), {'url': url, 'sha256': sha256_file(path)})
    return path


def make_subset(data, output, limits, seed, *, nuclei_only=True):
    rows = read_manifest(data, 'cell')
    names = ['nucleus'] if nuclei_only else BINARY_CLASSES
    selections = {}
    for i, (split, limit) in enumerate(limits.items()):
        selected = select_rows(rows, split, limit, seed + i)
        if not selected:
            raise RuntimeError(f'No cell samples in {split}')
        selections[split] = selected
        for row in selected:
            sample = row['sample_id']
            image = Path('images') / split / f'{sample}.png'
            label = Path('labels') / split / f'{sample}.txt'
            source = data / 'cells_yolo'
            if not (source / image).is_file() or not (source / label).is_file():
                raise FileNotFoundError(f'Missing IHC patch or label for {sample}')
            relative_symlink(source / image, output / image)
            if nuclei_only:
                # Ultralytics 8.3 verifies class IDs before its single_cls conversion.
                # Give it a true one-class dataset, preserving every polygon coordinate.
                text, count = re.subn(rb'^[01] ', b'0 ', (source / label).read_bytes(), flags=re.M)
                if count != int(row['positive_nuclei']) + int(row['negative_nuclei']):
                    raise ValueError(f'Nucleus label count differs from manifest for {sample}')
                (output / label).parent.mkdir(parents=True, exist_ok=True)
                with (output / label).open('xb') as f:
                    f.write(text)
            else:
                relative_symlink(source / label, output / label)
    save_json(output / 'dataset.yaml', {'path': str(output), 'train': 'images/train',
                                       'val': 'images/val', 'test': 'images/test',
                                       'names': dict(enumerate(names))})
    save_json(output / 'selected_samples.json', {
        s: {'sample_ids': [r['sample_id'] for r in rs], 'stain_counts': dict(Counter(r['stain'] for r in rs)),
            'groups': sorted({r['group_id'] for r in rs})} for s, rs in selections.items()})
    return selections


def train(args, *, nuclei_only=True):
    from ultralytics import YOLO
    from .dense_segmentation import DenseSegmentationTrainer, DenseSegmentationValidator
    device = configure_runtime(args.seed, args.memory_fraction)
    args.output = args.output.resolve()
    run = args.output if nuclei_only else args.output.parent
    if nuclei_only and run.exists() and any(run.iterdir()):
        raise FileExistsError(f'Choose a new --output directory for this training run: {run}')
    names = ['nucleus'] if nuclei_only else BINARY_CLASSES
    subset = run / 'cells_subset'
    selections = make_subset(args.data, subset, {'train': args.train_limit, 'val': args.val_limit,
                                               'test': args.test_limit}, args.seed, nuclei_only=nuclei_only)
    weights = ensure_weights(args.weights)
    model = YOLO(str(weights))
    if model.task != 'segment':
        raise ValueError('Expected YOLO segmentation weights for nucleus masks')
    start = time.monotonic()
    model.train(trainer=DenseSegmentationTrainer, data=str(subset / 'dataset.yaml'),
                epochs=args.epochs, imgsz=args.image_size, batch=1, workers=args.workers,
                device=0 if device.type == 'cuda' else 'cpu',
                project=str(args.output.parent), name=args.output.name, exist_ok=True,
                pretrained=True, optimizer='AdamW', lr0=1e-3, lrf=.1, nbs=1,
                warmup_epochs=0., amp=not args.no_amp, seed=args.seed, deterministic=True,
                mask_ratio=args.mask_ratio, overlap_mask=True, max_det=args.max_det, conf=.05,
                mosaic=0., close_mosaic=0, mixup=0., copy_paste=0.,
                hsv_h=0., hsv_s=0., hsv_v=0., scale=0., translate=0.,
                degrees=0., fliplr=.5, flipud=.5, cache=False, plots=False,
                save=True, val=True, verbose=False)
    # Ultralytics 8.3 keeps its repeating loaders alive on the trainer. Release them
    # before opening the four independent test-set validators.
    if args.workers:
        model.trainer.validator.dataloader = None
        model.trainer.train_loader = model.trainer.test_loader = None
    del model
    best = args.output / 'weights/best.pt'
    if not best.is_file():
        raise RuntimeError('YOLO did not save best checkpoint')

    def evaluate(data, name):
        return YOLO(str(best)).val(validator=DenseSegmentationValidator,
                                   data=str(data), split='test', imgsz=args.image_size, batch=1, workers=0,
                                   device=0 if device.type == 'cuda' else 'cpu',
                                   max_det=args.max_det, conf=.05, mask_ratio=args.mask_ratio,
                                   overlap_mask=True, plots=False, save_json=False,
                                   project=str(run), name=name, exist_ok=True)

    test = evaluate(subset / 'dataset.yaml', 'cells_test')
    by_stain = {}
    for stain in ('ER', 'PR', 'KI67'):
        selected = [r for r in selections['test'] if r['stain'] == stain]
        if not selected:
            continue
        image_list = subset / f'test_{stain}.txt'
        image_list.write_text(''.join(str(subset / 'images/test' / f'{r["sample_id"]}.png') + '\n' for r in selected))
        per_stain_data = subset / f'dataset_{stain}.yaml'
        save_json(per_stain_data, {'path': str(subset), 'train': 'images/train', 'val': 'images/val',
                                   'test': str(image_list),
                                   'names': dict(enumerate(names))})
        metrics = evaluate(per_stain_data, f'cells_test_{stain}')
        by_stain[stain] = {k: float(v) for k, v in metrics.results_dict.items()}
    save_json(args.output / 'result.json', {
        'model': 'YOLO11s-seg', 'training_mode': 'subset' if args.train_limit else 'full_dataset',
        'epochs': args.epochs, 'samples': {s: len(v) for s, v in selections.items()},
        'classes': names, 'confirmed_tumor_identity': False,
        'test_class_metrics_against_pseudo_labels': {
            names[int(class_id)]: {name: float(value) for name, value in zip(
                ['box_precision', 'box_recall', 'box_mAP50', 'box_mAP50_95',
                 'mask_precision', 'mask_recall', 'mask_mAP50', 'mask_mAP50_95'], test.class_result(index))}
            for index, class_id in enumerate(test.ap_class_index)
        },
        'test_metrics_against_pseudo_labels': {k: float(v) for k, v in test.results_dict.items()},
        'test_metrics_by_stain_against_pseudo_labels': by_stain,
        'validation_confidence_threshold': .05, 'max_det': args.max_det,
        'mask_ratio': args.mask_ratio,
        'optimizer_nominal_batch_size': 1,
        'amp_requested': not args.no_amp,
        'best_checkpoint': str(best), 'elapsed_seconds': round(time.monotonic() - start, 1),
        'doctor_validated': False, 'device': str(device),
        'mask_validation': 'chunked exact stock one-hot/bilinear IoU, bounding peak memory',
    })


def main(*, nuclei_only=True):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--weights', type=Path, default=PRETRAINED)
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--train-limit', type=int, default=96)
    p.add_argument('--val-limit', type=int, default=12 if nuclei_only else 32)
    p.add_argument('--test-limit', type=int, default=12 if nuclei_only else 32)
    p.add_argument('--image-size', type=int, default=1024)
    p.add_argument('--workers', type=int, default=0, help='CPU workers for loading dense polygon labels')
    p.add_argument('--max-det', type=int, default=8192)
    p.add_argument('--mask-ratio', type=int, default=4)
    precision = p.add_mutually_exclusive_group()
    precision.add_argument('--amp', action='store_false', dest='no_amp')
    precision.add_argument('--no-amp', action='store_true')
    # In dense patches the early validation losses can overflow in float16.
    p.set_defaults(no_amp=nuclei_only)
    p.add_argument('--seed', type=int, default=20261211)
    p.add_argument('--memory-fraction', type=float, default=.65 if nuclei_only else .35)
    args = p.parse_args()
    if min(args.train_limit, args.val_limit, args.test_limit, args.workers) < 0 or args.epochs < 1:
        p.error('Use positive epochs, nonnegative workers and split limits (0 selects the entire split)')
    train(args, nuclei_only=nuclei_only)


if __name__ == '__main__':
    main()
