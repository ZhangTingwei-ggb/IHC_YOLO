"""Make an offline nucleus-contour viewer from completed IHC predictions."""
import argparse
import base64
import csv
import gzip
from io import BytesIO
import json
from pathlib import Path

from PIL import Image


def patch_views(run, limit):
    with (run / 'patches.csv').open() as f:
        patches = list(csv.DictReader(f))[:limit]
    nuclei = {row['sample_id']: [] for row in patches}
    with gzip.open(run / 'nuclei.csv.gz', 'rt') as f:
        for n in csv.DictReader(f):
            if n['sample_id'] in nuclei:
                nuclei[n['sample_id']].append([
                    int(n['point_x']), int(n['point_y']), int(n['grade']),
                    float(n['dab_mean_rgb2hed']), float(n['confidence']), int(n['nucleus_id']),
                    json.loads(n['polygon']), json.loads(n['holes']),
                ])
    external = len(patches) > 12
    if external:
        (run / 'originals').mkdir(exist_ok=True)
    for index, row in enumerate(patches):
        sample = row['sample_id']
        if len(nuclei[sample]) != int(row['nuclei']):
            raise ValueError(f'Point count mismatch in {sample}')
        with Image.open(row['image']) as image:
            if external:
                src = f'originals/{index:04}.png'
                image.convert('RGB').save(run / src, compress_level=2)
            else:
                buffer = BytesIO()
                image.convert('RGB').save(buffer, 'PNG', compress_level=2)
                src = 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')
        yield {'name': sample, 'stain': row['stain'], 'nuclei': nuclei[sample], 'image': src}


def export_viewer(run, limit):
    summary = json.loads((run / 'summary.json').read_text())
    colors = summary['grade_colors_rgb']
    settings = {'colors': [colors[key] for key in ('0', '1+', '2+', '3+')],
                'contourWidth': summary.get('contour_width', 2),
                'thresholds': summary['calibration']['thresholds']}
    if summary.get('mode') == 'wsi':
        from .slide_viewer import slide_views
        views = slide_views(run, summary, settings)
    else:
        views = patch_views(run, limit)
    page = Path(__file__).with_name('viewer.html').read_text()
    before, after = page.replace('__SETTINGS__', json.dumps(settings).replace('<', r'\u003c')).split('__PATCHES__')
    output = run / 'points.html'
    with output.open('w', encoding='utf-8') as f:
        f.write(before)
        for index, data in enumerate(views):
            if index:
                f.write(',\n')
            f.write(json.dumps(data, separators=(',', ':')).replace('<', r'\u003c'))
        f.write(after)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='Prediction folder containing summary.json')
    parser.add_argument('--limit', type=int, default=12, help='Patch count for patch reports. WSI includes all tiles.')
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('Use a positive viewer patch count')
    print(export_viewer(args.run, args.limit))


if __name__ == '__main__':
    main()
