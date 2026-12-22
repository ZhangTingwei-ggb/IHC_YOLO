from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import openslide
from PIL import Image


class WSIReader:
    def __init__(self, path, mpp_override=None):
        self.path = Path(path)
        self.slide = openslide.OpenSlide(str(path))
        self.width, self.height = self.slide.dimensions
        props = self.slide.properties
        try:
            self.mpp_x = float(mpp_override or props.get('openslide.mpp-x', 0))
            self.mpp_y = float(mpp_override or props.get('openslide.mpp-y', self.mpp_x))
        except (ValueError, TypeError):
            self.close()
            raise ValueError('WSI has invalid physical resolution; specify --mpp explicitly')
        if not all(math.isfinite(v) and .05 <= v <= 5 for v in (self.mpp_x, self.mpp_y)):
            self.close()
            raise ValueError('WSI physical resolution missing/out of range; specify --mpp explicitly')
        self.width_um, self.height_um = self.width * self.mpp_x, self.height * self.mpp_y
        self.mpp_source = 'explicit_override' if mpp_override else 'openslide_metadata'

    def read_um(self, x_um, y_um, width, height, out_mpp):
        level = self.slide.get_best_level_for_downsample(out_mpp / max(self.mpp_x, self.mpp_y))
        down = self.slide.level_downsamples[level]
        location = (round(x_um / self.mpp_x), round(y_um / self.mpp_y))
        size = (max(1, math.ceil(width * out_mpp / self.mpp_x / down)),
                max(1, math.ceil(height * out_mpp / self.mpp_y / down)))
        rgba = self.slide.read_region(location, level, size)
        white = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(white, rgba).convert('RGB')
        if rgb.size != (width, height):
            rgb = rgb.resize((width, height), Image.Resampling.BILINEAR)
        return np.asarray(rgb)

    def thumbnail(self, maximum=4000):
        return self.slide.get_thumbnail((maximum, maximum)).convert('RGB')

    def close(self):
        self.slide.close()


def iter_cores(width_um, height_um, core_um):
    for gy in range(math.ceil(height_um / core_um)):
        for gx in range(math.ceil(width_um / core_um)):
            x0, y0 = gx * core_um, gy * core_um
            yield gx, gy, x0, y0, min(core_um, width_um - x0), min(core_um, height_um - y0)


def belongs_to_core(x_um, y_um, x0, y0, width, height):
    # Half-open ownership assigns an ideal boundary instance to one core only.
    return x0 <= x_um < x0 + width and y0 <= y_um < y0 + height


def valid_tissue_pixels(rgb):
    return (rgb.min(axis=2) < 235) & (rgb.max(axis=2) > 30)


def mask_roi(mask, x_um, y_um, width_um, height_um, mask_mpp):
    x0, y0 = max(0, math.floor(x_um / mask_mpp)), max(0, math.floor(y_um / mask_mpp))
    x1 = min(mask.shape[1], math.ceil((x_um + width_um) / mask_mpp))
    y1 = min(mask.shape[0], math.ceil((y_um + height_um) / mask_mpp))
    return mask[y0:y1, x0:x1]


def polygon_center(points):
    moments = cv2.moments(np.asarray(points, np.float32))
    if moments['m00']:
        return moments['m10'] / moments['m00'], moments['m01'] / moments['m00']
    center = np.asarray(points).mean(0)
    return float(center[0]), float(center[1])
