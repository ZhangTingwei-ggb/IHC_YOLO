"""Show predicted nucleus contours on the original IHC patch."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

from .dab import COLORS, GRADES


def dot_overlay(rgb, nuclei, radius):
    """Keep the previous point renderer available for existing callers."""
    overlay = rgb.copy()
    if not nuclei:
        return overlay
    points = np.array([(n['point_x'], n['point_y']) for n in nuclei])
    nearest = cKDTree(points).query(points, k=2)[0][:, 1]
    for nucleus, point, distance in zip(nuclei, points, nearest):
        center = tuple(point)
        size = int(min(radius, max(0, (distance - 1) // 2)))
        if distance >= 2 * size + 4:
            cv2.circle(overlay, center, size + 1, (255, 255, 255), -1, cv2.LINE_AA)
        color = COLORS[nucleus['grade']]
        if size > 0:
            cv2.circle(overlay, center, size, color, -1, cv2.LINE_AA)
        overlay[point[1], point[0]] = color
    return overlay


def contour_overlay(rgb, nuclei, line_width=2):
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    for nucleus in nuclei:
        color = COLORS[nucleus['grade']]
        contours = [nucleus['polygon'], *nucleus['holes']]
        for contour in contours:
            if len(contour) < 3:
                continue
            points = [tuple(np.rint(point).astype(int)) for point in contour]
            draw.line(points + [points[0]], fill=color, width=max(1, int(line_width)), joint='curve')
    return np.asarray(image)


def fonts():
    try:
        return ImageFont.truetype('DejaVuSans-Bold.ttf', 22), ImageFont.truetype('DejaVuSans.ttf', 17)
    except OSError:
        return ImageFont.load_default(), ImageFont.load_default()


def save_preview(samples, path):
    stains = sorted(samples, key=lambda name: (name == 'KI67', name))
    side, gap = 440, 16
    width = (side + gap) * len(stains) + gap
    board = Image.new('RGB', (width, 2 * side + 142), '#f3f6fa')
    draw = ImageDraw.Draw(board)
    title, font = fonts()
    draw.text((gap, 12), 'IHC    /    Nucleus DAB grades', font=title, fill='#132743')
    for i, (grade, color) in enumerate(zip(GRADES, COLORS)):
        x = gap + 96 * i
        draw.ellipse((x, 51, x + 16, 67), fill=color)
        draw.text((x + 23, 48), grade, font=font, fill='#273e55')
    for column, stain in enumerate(stains):
        x = gap + column * (side + gap)
        name = {'KI67': 'Ki-67', 'unknown': 'IHC'}.get(stain, stain)
        draw.text((x, 81), f'{name}   /   Original', font=font, fill='#273e55')
        draw.text((x, 111 + side), f'{name}   /   Predicted nucleus contours', font=font, fill='#273e55')
        for y, array in zip((105, 135 + side), samples[stain][1:]):
            image = Image.fromarray(array)
            size = min(*image.size, side)
            left, top = (image.width - size) // 2, (image.height - size) // 2
            crop = image.crop((left, top, left + size, top + size))
            board.paste(crop.resize((side, side)), (x, y))
    board.save(path)


def review_patch(directory, sample, rgb, nuclei, truth, scores, matches, thresholds):
    """Save a row for every grade disagreement, keyed to the predictions and source scores."""
    grades = np.digitize(scores, thresholds)
    rows = [(i, j, iou) for i, j, iou in matches if grades[i] != nuclei[j]['grade']]
    if not rows:
        return
    directory.mkdir(parents=True, exist_ok=True)
    title, font = fonts()
    source = Image.fromarray(rgb)
    # Limit the page height for dense fields. Rows stay in decreasing IoU order.
    for start in range(0, len(rows), 8):
        group = rows[start:start + 8]
        page = Image.new('RGB', (990, 60 + len(group) * 216), '#f3f6fa')
        draw = ImageDraw.Draw(page)
        for x, heading in ((16, 'Patch pixels'), (323, 'IHC'), (546, 'Pseudo label'), (767, 'YOLO contour + DAB')):
            draw.text((x, 14), heading, font=title, fill='#132743')
        for k, (i, j, iou) in enumerate(group):
            n = nuclei[j]
            cx, cy = n['point_x'], n['point_y']
            left, top = cx - 25, cy - 25
            crop = source.crop((left, top, left + 50, top + 50)).resize((200, 200), Image.Resampling.NEAREST)
            y = 58 + 216 * k
            for x in (323, 546, 767):
                page.paste(crop, (x, y))
            m = cv2.moments(truth[i])
            rx, ry = m['m10'] / m['m00'], m['m01'] / m['m00']
            dx, dy = 546 + 4 * (rx - left) + 2, y + 4 * (ry - top) + 2
            draw.ellipse((dx - 8, dy - 8, dx + 8, dy + 8), fill=COLORS[grades[i]], outline='white', width=2)
            contour = [(round(767 + 4 * (px - left)), round(y + 4 * (py - top)))
                       for px, py in n['polygon']]
            if len(contour) >= 3:
                draw.line(contour + [contour[0]], fill=COLORS[n['grade']], width=3, joint='curve')
            lines = [f'Nucleus  ({cx}, {cy})', f'Label row {i}    /    Nucleus {j}', f'Mask IoU  {iou:.3f}',
                     f'Pseudo label    {scores[i]:.5f}    {GRADES[grades[i]]}',
                     f'YOLO + DAB    {n["dab_mean_rgb2hed"]:.5f}    {GRADES[n["grade"]]}']
            draw.multiline_text((16, y + 24), '\n'.join(lines), font=font, spacing=11, fill='#273e55')
        page.save(directory / f'{sample}_{start // 8 + 1:03}.png')
