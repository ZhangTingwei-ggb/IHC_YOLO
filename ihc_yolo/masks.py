"""Suppress duplicate nuclei and give each image pixel at most one owner."""
import cv2
import numpy as np
from scipy.sparse import csr_matrix, triu


def pixel_indices(contour, shape, holes=()):
    """Rasterize a nucleus locally, returning flat indices in the original patch."""
    height, width = shape
    x, y, w, h = cv2.boundingRect(contour)
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, width), min(y + h, height)
    if x0 >= x1 or y0 >= y1 or cv2.contourArea(contour) == 0:
        return np.empty(0, dtype=np.int32)
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillPoly(mask, [contour, *holes], 1, offset=(-x0, -y0))
    ys, xs = np.nonzero(mask)
    return ((ys + y0) * width + xs + x0).astype(np.int32)


def mask_matrix(pixels, shape):
    """One sparse row per instance, even for patches with thousands of nuclei."""
    offsets = np.cumsum([0] + [len(p) for p in pixels])
    indices = np.concatenate(pixels) if pixels else np.empty(0, dtype=np.int32)
    return csr_matrix((np.ones(len(indices), np.int32), indices, offsets),
                      shape=(len(pixels), shape[0] * shape[1]))


def suppress_duplicates(candidates, shape, threshold, rejected, stats):
    # Keep the most confident surviving mask. A discarded candidate cannot suppress others.
    candidates.sort(key=lambda c: -c[0])
    matrix = mask_matrix([c[2] for c in candidates], shape)
    counts = np.bincount(matrix.indices)
    stats['overlap_pixels_before_mask_nms'] += int(np.count_nonzero(counts > 1))
    overlap = triu(matrix @ matrix.T, k=1, format='csr')
    areas = np.diff(matrix.indptr)
    removed = np.zeros(len(candidates), dtype=bool)
    for i in range(len(candidates)):
        if removed[i]:
            continue
        start, end = overlap.indptr[i:i + 2]
        for j, intersection in zip(overlap.indices[start:end], overlap.data[start:end]):
            union = areas[i] + areas[j] - intersection
            if not removed[j] and intersection >= threshold * union:
                removed[j] = True
                rejected['duplicate_mask' if intersection == union else 'mask_nms'] += 1
    return [c for i, c in enumerate(candidates) if not removed[i]]


def largest_component(pixels, shape):
    """Trace the retained component including any holes left by neighbouring nuclei."""
    ys, xs = np.divmod(pixels, shape[1])
    x, y = int(xs.min()), int(ys.min())
    mask = np.zeros((int(ys.max()) - y + 1, int(xs.max()) - x + 1), np.uint8)
    mask[ys - y, xs - x] = 1
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE, offset=(x, y))
    parents = hierarchy[0, :, 3]
    main = max(np.flatnonzero(parents == -1), key=lambda i: cv2.contourArea(contours[i]))
    contour = contours[main].reshape(-1, 2)
    holes = [contours[i].reshape(-1, 2) for i in np.flatnonzero(parents == main)]
    return contour, holes, pixel_indices(contour, shape, holes)


def candidate_masks(polygons, confidences, shape, threshold, rejected, stats, core=None):
    if not 0 < threshold <= 1:
        raise ValueError('Mask IoU cutoff must be in (0, 1]')
    candidates = []
    for points, confidence in zip(polygons, confidences, strict=True):
        if len(points) < 3 or not np.isfinite(points).all() or not np.isfinite(confidence):
            rejected['invalid_polygon'] += 1
            continue
        contour = np.rint(points).astype(np.int32)
        indices = pixel_indices(contour, shape)
        if len(indices) < 3:
            rejected['degenerate_polygon'] += 1
            continue
        if core is not None:
            x0, y0, x1, y1 = core
            ys, xs = np.divmod(indices, shape[1])
            if not (x0 <= xs.mean() < x1 and y0 <= ys.mean() < y1):
                rejected['margin'] += 1
                continue
        candidates.append((float(confidence), contour, indices))
    return suppress_duplicates(candidates, shape, threshold, rejected, stats)


def exclusive_masks(kept, shape, rejected, stats, lost=None):
    # Compete only at pixels already inside the candidate. The closest centroid wins,
    # with stable confidence order breaking ties. All assignments use the original centroids.
    owner = np.full(shape[0] * shape[1], -1, dtype=np.int32)
    distance = np.full(owner.size, np.inf)
    contested = np.zeros(owner.size, dtype=bool)
    for i, (_, _, indices) in enumerate(kept):
        ys, xs = np.divmod(indices, shape[1])
        d2 = (xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2
        contested[indices] |= owner[indices] >= 0
        closer = d2 < distance[indices]
        owner[indices[closer]] = i
        distance[indices[closer]] = d2[closer]
    stats['contested_pixels'] += int(np.count_nonzero(contested))

    for i, (confidence, contour, indices) in enumerate(kept):
        pixels = indices[owner[indices] == i]
        if lost and i in lost:
            pixels = np.setdiff1d(pixels, lost[i], assume_unique=True)
        holes = []
        x, y, w, h = cv2.boundingRect(contour)
        clipped = x < 0 or y < 0 or x+w > shape[1] or y+h > shape[0]
        if len(pixels) and (clipped or len(pixels) < len(indices)):
            contour, holes, pixels = largest_component(pixels, shape)
        if len(pixels) < 3:
            rejected['no_valid_component'] += 1
            continue
        if not np.all(owner[pixels] == i):
            raise RuntimeError('The exported contour includes pixels outside its assigned mask')
        if len(pixels) != len(indices):
            stats['reshaped_nuclei'] += 1
        yield confidence, contour, holes, pixels, indices
