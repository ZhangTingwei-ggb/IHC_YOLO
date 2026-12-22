from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import random

PROJECT = Path(__file__).resolve().parents[1]
DATA = Path('/media/linjiatai/086399513677BED71/zhang/dataset/20260924_gd_he_ihc/train')


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def read_manifest(data, kind):
    with (Path(data) / 'metadata' / f'{kind}_manifest.csv').open() as f:
        return list(csv.DictReader(f))


def select_rows(rows, split, limit, seed):
    """Round robin across groups/stains/source types; retain the established split."""
    selected = [r for r in rows if r['split'] == split]
    if not limit or limit >= len(selected):
        return selected
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for row in selected:
        buckets[(row['group_id'], row['stain'], row['source_version'])].append(row)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    keys = list(buckets)
    rng.shuffle(keys)
    result = []
    while len(result) < limit and keys:
        for key in list(keys):
            result.append(buckets[key].pop())
            if not buckets[key]:
                keys.remove(key)
            if len(result) == limit:
                break
    return result


def configure_runtime(seed=20261211, memory_fraction=.35):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(memory_fraction, 0)
        torch.cuda.manual_seed_all(seed)
        device = torch.device('cuda:0')
    else:
        device = torch.device('cpu')
    return device


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def relative_symlink(target, path):
    target, path = Path(target).resolve(), Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        if path.resolve() != target:
            raise RuntimeError(f'Link already points elsewhere: {path}')
    elif path.exists():
        raise RuntimeError(f'Refusing to replace existing file: {path}')
    else:
        path.symlink_to(os.path.relpath(target, path.parent))


def fraction_report(positive, negative):
    total = int(positive) + int(negative)
    return {'positive_nuclei': int(positive), 'negative_nuclei': int(negative),
            'evaluable_nuclei': total, 'positive_fraction': positive / total if total else None,
            'positive_percent': 100 * positive / total if total else None,
            'status': 'evaluable_candidate_region_nuclei' if total else 'not_evaluable'}
