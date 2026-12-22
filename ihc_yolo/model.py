"""Use the same image colors for IHC patches and WSI nucleus inference."""
import cv2
import numpy as np


def predict_nuclei(model, rgb, **kwargs):
    # Ultralytics interprets ndarray sources as BGR, unlike PIL RGB sources.
    bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    return model.predict(bgr, **kwargs)[0]


def nucleus_polygons(result, chunk_size=32):
    """Match Ultralytics contours without expanding every mask to GPU int32."""
    from ultralytics.engine.results import Masks
    import torch
    masks = result.masks
    for start in range(0, len(masks.data), chunk_size):
        chunk = masks.data[start:start + chunk_size].to(device='cpu', dtype=torch.uint8)
        yield from Masks(chunk, masks.orig_shape).xy
