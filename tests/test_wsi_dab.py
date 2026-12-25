"""Exercise the real grid, masks, WSI exporter and backfill without model weights."""
from contextlib import closing
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import cv2
import numpy as np
import tifffile

from ihc_yolo.backfill_dab import backfill
from ihc_yolo.slide import Grid, WSIReader, write_slide


class Boxes(list):
    @property
    def conf(self):
        return np.full(len(self), .9)


def detect(rgb):
    mask = np.uint8(rgb.min(axis=2) < 210)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return SimpleNamespace(boxes=Boxes(contours), polygons=[c.reshape(-1, 2) for c in contours])


def make_run(root, keep_analysis=True, roi=(32, 16, 448, 336), mpp=.5):
    path = root / 'sample.tiff'
    image = np.full((384, 512, 3), [249, 243, 235], np.uint8)
    colors = [(153, 150, 204), (248, 224, 194), (240, 206, 174), (234, 185, 150)]
    for j in range(10):
        for i in range(14):
            cv2.ellipse(image, (48 + 32 * i, 32 + 32 * j), (10, 7), 13 * (i - j), 0, 360,
                        colors[(i + j) % len(colors)], -1)
    tifffile.imwrite(path, image, tile=(128, 128), photometric='rgb', metadata=None)
    output = root / 'run'
    output.mkdir()
    args = SimpleNamespace(wsi=path, output=output, roi=roi, stain='ER', tile_size=160,
                           margin=16, max_det=512, mask_iou=.5, overlays=0, contour_width=1,
                           pyramid_tile_size=128, pyramid_quality=88, keep_analysis=keep_analysis)
    thresholds = [.02, .0317977159464, .048373654968]
    with closing(WSIReader(path, mpp)) as reader:
        grid = Grid.from_slide(reader, args.roi)
        write_slide(reader, grid, args, detect, thresholds, {'calibration': {'thresholds': thresholds}})
    return output


class TestWsiDab(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_compact_output_and_rescore(self):
        run = make_run(self.root, keep_analysis=False)
        manifest = json.loads((run / 'image_view_wsi.json').read_text())
        self.assertEqual(manifest['version'], 2)
        self.assertEqual(manifest['dab_format'], 'pathoalign-dab-v1')
        self.assertFalse((run / 'points.geojson').exists())
        original = {p.name: p.read_bytes() for p in run.iterdir()}
        data = original[manifest['dab_file']]
        self.assertEqual(data[:8], b'PAWSDAB1')
        count, tiles = np.frombuffer(data, '<u4', 2, 8)
        self.assertEqual(count, 140)
        self.assertEqual(tiles, len(manifest['prediction_tiles']))
        starts = np.frombuffer(data, '<u4', offset=16 + count * 8)
        self.assertEqual(len(starts), tiles + 1)
        self.assertEqual(starts[0], 0)
        self.assertEqual(starts[-1], count)
        scores = np.frombuffer(data, '<f8', count, 16)
        grades = list(original['points.bin'][20::9])
        self.assertEqual(set(grades), {0, 1, 2, 3})
        np.testing.assert_array_equal(np.searchsorted(manifest['grade_thresholds'], scores, side='right'), grades)
        for i, tile in enumerate(manifest['prediction_tiles']):
            n = np.frombuffer(original['contours.bin'], '<u4', 1, tile['offset'] + 8)[0]
            self.assertEqual(starts[i + 1] - starts[i], n)
        with self.assertRaises(FileExistsError):
            backfill(run)
        (run / 'dab.bin').unlink()
        self.assertEqual(backfill(run).read_bytes(), data)
        self.assertEqual({p.name: p.read_bytes() for p in run.iterdir()}, original)

    def test_analysis_backfill_does_not_need_the_slide(self):
        run = make_run(self.root)
        (self.root / 'sample.tiff').unlink()
        dab = run / 'dab.bin'
        expected = dab.read_bytes()
        dab.unlink()
        summary = run / 'summary.json'
        saved = summary.read_bytes()
        summary.unlink()
        self.assertEqual(backfill(run).read_bytes(), expected)
        dab.unlink()
        summary.write_bytes(saved)
        (run / 'nuclei.csv.gz').unlink()
        self.assertEqual(backfill(run).read_bytes(), expected)
        dab.unlink()
        points = run / 'points.geojson'
        points.write_text(points.read_text().replace('"name":"0"', '"name":"99"', 1))
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            backfill(run)
        self.assertFalse(dab.exists())

    def test_fractional_grid_and_summary_calibration(self):
        run = make_run(self.root, roi=(5, 13, 499, 361), mpp=.26264)
        manifest_path = run / 'image_view_wsi.json'
        manifest = json.loads(manifest_path.read_text())
        for key in ('dab_file', 'dab_format', 'grade_thresholds'):
            del manifest[key]
        manifest_path.write_text(json.dumps(manifest))
        dab = run / 'dab.bin'
        expected = dab.read_bytes()
        dab.unlink()
        (run / 'nuclei.csv.gz').unlink()
        self.assertEqual(backfill(run).read_bytes(), expected)
        dab.unlink()
        self.assertEqual(backfill(run, self.root / 'sample.tiff').read_bytes(), expected)
        dab.unlink()
        summary_path = run / 'summary.json'
        summary = json.loads(summary_path.read_text())
        summary['stain'] = 'PR'
        summary_path.write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, 'summary.json'):
            backfill(run)
        self.assertFalse(dab.exists())

    def test_empty_region_and_incomplete_archives(self):
        empty = self.root / 'empty'
        empty.mkdir()
        run = make_run(empty, keep_analysis=False, roi=(0, 0, 20, 20))
        dab = run / 'dab.bin'
        expected = b'PAWSDAB1' + bytes(12)
        self.assertEqual(dab.read_bytes(), expected)
        dab.unlink()
        self.assertEqual(backfill(run).read_bytes(), expected)
        run = make_run(self.root, keep_analysis=False)
        (run / 'dab.bin').unlink()
        for name in ('points.bin', 'contours.bin'):
            archive = run / name
            saved = archive.read_bytes()
            archive.write_bytes(saved[:-1])
            with self.assertRaisesRegex(ValueError, 'points.bin|Truncated contours'):
                backfill(run)
            self.assertFalse((run / 'dab.bin').exists())
            self.assertEqual(archive.read_bytes(), saved[:-1])
            archive.write_bytes(saved)

    def test_mismatched_original_is_rejected(self):
        run = make_run(self.root, keep_analysis=False)
        (run / 'dab.bin').unlink()
        wrong = self.root / 'wrong.tiff'
        tifffile.imwrite(wrong, np.full((384, 512, 3), 255, np.uint8), tile=(128, 128), metadata=None)
        with self.assertRaisesRegex(ValueError, 'original grade'):
            backfill(run, wrong)
        self.assertFalse((run / 'dab.bin').exists())

    def test_original_without_summary_only_reconstructs_whole_slides(self):
        for name, roi in [('whole', None), ('roi', (32, 16, 448, 336))]:
            folder = self.root / name
            folder.mkdir()
            run = make_run(folder, keep_analysis=False, roi=roi)
            dab = run / 'dab.bin'
            expected = dab.read_bytes()
            dab.unlink()
            (run / 'summary.json').unlink()
            if roi:
                with self.assertRaisesRegex(ValueError, 'ROI'):
                    backfill(run, folder / 'sample.tiff')
                self.assertFalse(dab.exists())
            else:
                self.assertEqual(backfill(run, folder / 'sample.tiff').read_bytes(), expected)


if __name__ == '__main__':
    unittest.main()
