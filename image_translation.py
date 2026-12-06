"""Replace recognized glyphs while retaining the original screenshot."""

from dataclasses import dataclass
from functools import lru_cache
from math import atan2, ceil, cos, degrees, floor, radians, sin
from pathlib import Path
import os
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont


Box = tuple[int, int, int, int]
OrientedBox = tuple[float, float, float, float, float]
ANGLE_TOLERANCE = 2.0
INPAINT_RADIUS = 3
FLAT_BG_NOISE = 6.0
BULLET_START = re.compile(r"^\s*(?:[-•·▪▫◦*+]\s*|\(?\d+[.)、]\s*|\(?[a-zA-Z][.)]\s+)")
CJK_CHAR = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]")
CJK_JOIN = re.compile(r"[\u3001-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af\uff01-\uff65]")
NO_LINE_START = frozenset("，。、；：！？）》】”’,.!?;:)]}")


@dataclass(frozen=True)
class TextBlock:
    text: str
    bounds: Box
    words: tuple[Box, ...]
    angle: float = 0.0
    oriented_bounds: OrientedBox | None = None
    oriented_words: tuple[OrientedBox, ...] = ()


@dataclass(frozen=True)
class _WordAnalysis:
    bounds: Box
    region: Box
    mask: np.ndarray
    protected: np.ndarray
    color: tuple[int, int, int]
    background: tuple[int, int, int]
    noise: float
    line_height: int | None = None


@lru_cache(maxsize=64)
def image_font(size):
    fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for name in ("msyh.ttc", "segoeui.ttf", "YuGothM.ttc", "malgun.ttf"):
        try:
            return ImageFont.truetype(str(fonts / name), size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def horizontal_strokes(foreground, length):
    # Bridge narrow seams in rules, then check the density of the original pixels.
    joined = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
    transitions = np.diff(np.pad(joined.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    rows, starts = np.nonzero(transitions == 1)
    _, ends = np.nonzero(transitions == -1)
    protected = np.zeros_like(foreground)
    long_runs = ends - starts >= length
    for row, start, end in zip(rows[long_runs], starts[long_runs], ends[long_runs]):
        if foreground[row, start:end].sum() >= (end - start) * 0.94:
            protected[row, start:end] = 1
    return protected


def _has_divider_between(pixels, upper, lower):
    """Return True if a horizontal separator rule lies between two vertical blocks."""
    top, bottom = upper[3], lower[1]
    if bottom - top < 2:
        return False
    left = max(0, min(upper[0], lower[0]))
    right = min(pixels.shape[1], max(upper[2], lower[2]))
    width = right - left
    if width < 24:
        return False
    band = pixels[max(0, top - 1):min(pixels.shape[0], bottom + 1), left:right].astype(np.int16)
    if band.shape[0] < 2:
        return False
    background = np.median(band.reshape(-1, 3), axis=0)
    foreground = (np.max(np.abs(band - background), axis=2) >= 22).astype(np.uint8)
    strokes = horizontal_strokes(foreground, max(24, int(width * 0.55)))
    return bool(strokes.any())


def join_block_texts(first, second, *, dehyphenate=True):
    left = first.rstrip()
    right = second.lstrip()
    if not left or not right:
        return left or right
    if dehyphenate and left.endswith("-") and len(left) >= 2 and left[-2].isalpha() and right[0].isalpha():
        return left[:-1] + right
    if CJK_JOIN.match(left[-1]) and CJK_JOIN.match(right[0]):
        return left + right
    return f"{left} {right}"


_join_block_texts = join_block_texts


def _boxes_overlap(first, second, margin=0):
    return (first[0] < second[2] + margin and second[0] < first[2] + margin
            and first[1] < second[3] + margin and second[1] < first[3] + margin)


def _overlap_area(first, second):
    width = min(first[2], second[2]) - max(first[0], second[0])
    height = min(first[3], second[3]) - max(first[1], second[1])
    return width * height if width > 0 and height > 0 else 0


def _union_box(first, second):
    return (
        min(first[0], second[0]),
        min(first[1], second[1]),
        max(first[2], second[2]),
        max(first[3], second[3]),
    )


def normalize_angle(angle):
    """Normalize clockwise degrees into (-180, 180]."""
    value = ((float(angle) + 180.0) % 360.0) - 180.0
    return 180.0 if value == -180.0 else value


def _angle_diff(first, second):
    return abs(normalize_angle(first - second))


def is_rotated_angle(angle):
    return abs(normalize_angle(angle)) > ANGLE_TOLERANCE


def oriented_from_aabb(box):
    return (
        (box[0] + box[2]) / 2.0,
        (box[1] + box[3]) / 2.0,
        float(max(0, box[2] - box[0])),
        float(max(0, box[3] - box[1])),
        0.0,
    )


def oriented_box_points(obox):
    """Return the 4 corner points (TL, TR, BR, BL) of an OrientedBox in image coordinates."""
    cx, cy, w, h, angle = obox
    rad = radians(angle)
    ux, uy = cos(rad), sin(rad)
    vx, vy = -uy, ux
    hw, hh = w / 2.0, h / 2.0
    return np.array([
        [cx - hw * ux - hh * vx, cy - hw * uy - hh * vy],
        [cx + hw * ux - hh * vx, cy + hw * uy - hh * vy],
        [cx + hw * ux + hh * vx, cy + hw * uy + hh * vy],
        [cx - hw * ux + hh * vx, cy - hw * uy + hh * vy],
    ], dtype=np.float32)


def oriented_box_aabb(obox, img_size=None):
    pts = oriented_box_points(obox)
    x0, y0 = floor(float(pts[:, 0].min())), floor(float(pts[:, 1].min()))
    x1, y1 = ceil(float(pts[:, 0].max())), ceil(float(pts[:, 1].max()))
    if img_size is not None:
        img_h, img_w = img_size
        x0, y0 = max(0, min(img_w, x0)), max(0, min(img_h, y0))
        x1, y1 = max(0, min(img_w, x1)), max(0, min(img_h, y1))
    return (x0, y0, x1, y1)


def block_oriented_bounds(block):
    if block.oriented_bounds is not None:
        return block.oriented_bounds
    return oriented_from_aabb(block.bounds)


def block_oriented_words(block):
    if block.oriented_words:
        return block.oriented_words
    if block.oriented_bounds is not None:
        return (block.oriented_bounds,)
    return tuple(oriented_from_aabb(word) for word in block.words)


def oriented_overlap_area(first, second):
    """Exact intersection area of two OrientedBoxes."""
    if first[2] <= 0 or first[3] <= 0 or second[2] <= 0 or second[3] <= 0:
        return 0.0
    if not is_rotated_angle(first[4]) and not is_rotated_angle(second[4]):
        return float(_overlap_area(oriented_box_aabb(first), oriented_box_aabb(second)))
    if not _boxes_overlap(oriented_box_aabb(first), oriented_box_aabb(second)):
        return 0.0
    ret, pts = cv2.rotatedRectangleIntersection(
        ((float(first[0]), float(first[1])), (float(first[2]), float(first[3])), float(first[4])),
        ((float(second[0]), float(second[1])), (float(second[2]), float(second[3])), float(second[4])),
    )
    if ret == cv2.INTERSECT_NONE or pts is None or len(pts) < 3:
        return 0.0
    return float(cv2.contourArea(cv2.convexHull(pts)))


def union_oriented_boxes(oboxes, angle):
    """Build the tightest OrientedBox at `angle` enclosing all `oboxes`."""
    rad = radians(angle)
    cos_a, sin_a = cos(rad), sin(rad)
    all_pts = np.vstack([oriented_box_points(ob) for ob in oboxes])
    s = all_pts[:, 0] * cos_a + all_pts[:, 1] * sin_a
    t = -all_pts[:, 0] * sin_a + all_pts[:, 1] * cos_a
    s_min, s_max = float(s.min()), float(s.max())
    t_min, t_max = float(t.min()), float(t.max())
    s_mid, t_mid = (s_min + s_max) / 2.0, (t_min + t_max) / 2.0
    cx = s_mid * cos_a - t_mid * sin_a
    cy = s_mid * sin_a + t_mid * cos_a
    return (cx, cy, max(1.0, s_max - s_min), max(1.0, t_max - t_min), normalize_angle(angle))


def deskew_crop(pixels, obox, *, pad_x=2, pad_y=2, border_value=None):
    """Warp an OrientedBox from `pixels` into a horizontal local crop.

    Returns (crop, M_orig_to_crop, local_inner_box).
    """
    cx, cy, w, h, angle = obox
    w_int = max(1, int(ceil(w)))
    h_int = max(1, int(ceil(h)))
    crop_w = w_int + 2 * pad_x
    crop_h = h_int + 2 * pad_y
    matrix = cv2.getRotationMatrix2D((float(cx), float(cy)), float(angle), 1.0)
    matrix[0, 2] += crop_w / 2.0 - cx
    matrix[1, 2] += crop_h / 2.0 - cy
    if border_value is None:
        crop = cv2.warpAffine(pixels, matrix, (crop_w, crop_h),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    else:
        crop = cv2.warpAffine(pixels, matrix, (crop_w, crop_h),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=border_value)
    return crop, matrix, (pad_x, pad_y, pad_x + w_int, pad_y + h_int)


def map_local_box_to_oriented(box, inv_matrix, angle):
    """Map a horizontal box in a deskewed crop back to an OrientedBox in original coordinates."""
    lx0, ly0, lx1, ly1 = box
    lcx, lcy = (lx0 + lx1) / 2.0, (ly0 + ly1) / 2.0
    ocx = float(inv_matrix[0, 0] * lcx + inv_matrix[0, 1] * lcy + inv_matrix[0, 2])
    ocy = float(inv_matrix[1, 0] * lcx + inv_matrix[1, 1] * lcy + inv_matrix[1, 2])
    return (ocx, ocy, float(max(1, lx1 - lx0)), float(max(1, ly1 - ly0)), normalize_angle(angle))


def mask_blocks(mask, blocks, pad=2):
    """Clear pixels covered by existing horizontal or oriented TextBlocks."""
    img_h, img_w = mask.shape[:2]
    for block in blocks:
        if block.oriented_bounds is not None and is_rotated_angle(block.angle):
            cx, cy, w, h, angle = block.oriented_bounds
            pts = np.round(oriented_box_points((cx, cy, w + 2 * pad, h + 2 * pad, angle))).astype(np.int32)
            cv2.fillPoly(mask, [pts], 0)
        else:
            left, top, right, bottom = block.bounds
            mask[max(0, top - pad):min(img_h, bottom + pad),
                 max(0, left - pad):min(img_w, right + pad)] = 0


def expand_rotate_gray(gray_pixels, angle):
    """Rotate a grayscale array CCW by `angle` into an expanded canvas without clipping corners."""
    img_h, img_w = gray_pixels.shape[:2]
    matrix = cv2.getRotationMatrix2D((img_w / 2.0, img_h / 2.0), float(angle), 1.0)
    cos_a, sin_a = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w = max(1, int(ceil(img_w * cos_a + img_h * sin_a)))
    new_h = max(1, int(ceil(img_w * sin_a + img_h * cos_a)))
    matrix[0, 2] += new_w / 2.0 - img_w / 2.0
    matrix[1, 2] += new_h / 2.0 - img_h / 2.0
    bg = int(round(float(np.median(gray_pixels))))
    rotated = cv2.warpAffine(gray_pixels, matrix, (new_w, new_h),
                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=bg)
    return rotated, matrix


def map_deskewed_blocks(local_blocks, matrix, angle, img_shape, *, crop_shape=None, residual_angle=0.0):
    """Map horizontal TextBlocks recognized in a deskewed view back to original-image TextBlocks."""
    total_angle = normalize_angle(angle)
    combined = matrix
    if crop_shape is not None and is_rotated_angle(residual_angle):
        crop_h, crop_w = crop_shape
        m_res = cv2.getRotationMatrix2D((crop_w / 2.0, crop_h / 2.0), float(residual_angle), 1.0)
        m1 = np.vstack([matrix, [0.0, 0.0, 1.0]])
        m2 = np.vstack([m_res, [0.0, 0.0, 1.0]])
        combined = (m2 @ m1)[:2]
        total_angle = normalize_angle(angle + residual_angle)

    inv_matrix = cv2.invertAffineTransform(combined)
    img_h, img_w = img_shape
    mapped = []
    for block in local_blocks:
        owords = []
        for word in block.words:
            ow = map_local_box_to_oriented(word, inv_matrix, total_angle)
            aabb = oriented_box_aabb(ow, img_shape)
            if aabb[0] < aabb[2] and aabb[1] < aabb[3]:
                owords.append(ow)
        if not owords:
            continue
        obox = union_oriented_boxes(owords, total_angle)
        aabb = oriented_box_aabb(obox, img_shape)
        if aabb[0] >= aabb[2] or aabb[1] >= aabb[3]:
            continue
        if not (0 <= obox[0] <= img_w and 0 <= obox[1] <= img_h):
            continue
        word_aabbs = tuple(oriented_box_aabb(ow, img_shape) for ow in owords)
        if is_rotated_angle(total_angle):
            mapped.append(TextBlock(block.text, aabb, word_aabbs, angle=total_angle,
                                    oriented_bounds=obox, oriented_words=tuple(owords)))
        else:
            mapped.append(TextBlock(block.text, aabb, word_aabbs))
    return mapped


def _axis_angle_diff(first, second):
    diff = abs((first - second) % 180.0)
    return min(diff, 180.0 - diff)


def _norm_min_area_rect(contour):
    (cx, cy), (w, h), ang = cv2.minAreaRect(contour)
    if w < h:
        w, h = h, w
        ang += 90.0
    ang = normalize_angle(ang)
    if ang > 90.0:
        ang -= 180.0
    elif ang <= -90.0:
        ang += 180.0
    return (float(cx), float(cy), float(w), float(h), float(ang))


def _merge_collinear_oriented_contours(items):
    """Merge collinear word contours along the same slanted or vertical line before OCR."""
    merged = []
    for obox, contours in items:
        while True:
            absorbed = False
            remaining = []
            for m_obox, m_contours in merged:
                if (_axis_angle_diff(obox[4], m_obox[4]) <= 10.0
                        and 0.60 <= obox[3] / max(1.0, m_obox[3]) <= 1.67):
                    sx = obox[2] * cos(radians(2.0 * obox[4])) + m_obox[2] * cos(radians(2.0 * m_obox[4]))
                    sy = obox[2] * sin(radians(2.0 * obox[4])) + m_obox[2] * sin(radians(2.0 * m_obox[4]))
                    axis = 0.5 * degrees(atan2(sy, sx))
                    rad = radians(axis)
                    ca, sa = cos(rad), sin(rad)
                    p1 = oriented_box_points(obox)
                    p2 = oriented_box_points(m_obox)
                    s1, t1 = p1[:, 0] * ca + p1[:, 1] * sa, -p1[:, 0] * sa + p1[:, 1] * ca
                    s2, t2 = p2[:, 0] * ca + p2[:, 1] * sa, -p2[:, 0] * sa + p2[:, 1] * ca
                    t_off = abs((float(t1.min() + t1.max()) - float(t2.min() + t2.max())) / 2.0)
                    gap = max(float(s1.min() - s2.max()), float(s2.min() - s1.max()))
                    max_h = max(obox[3], m_obox[3])
                    min_h = min(obox[3], m_obox[3])
                    if t_off <= 0.45 * max_h and -0.5 * min_h <= gap <= max(18.0, 1.8 * max_h):
                        contours = contours + m_contours
                        obox = _norm_min_area_rect(np.vstack(contours))
                        absorbed = True
                        continue
                remaining.append((m_obox, m_contours))
            merged = remaining
            if not absorbed:
                break
        merged.append((obox, contours))
    return merged


def unrecovered_oriented_regions(gray_pixels, blocks):
    """Detect slanted or vertical text-like strips not covered by existing OCR blocks."""
    img_h, img_w = gray_pixels.shape[:2]
    if img_h < 12 or img_w < 12:
        return []
    arr = gray_pixels.astype(np.int16)
    gx = np.abs(np.diff(arr, axis=1, prepend=arr[:, :1]))
    gy = np.abs(np.diff(arr, axis=0, prepend=arr[:1, :]))
    edges = ((gx >= 28) | (gy >= 28)).astype(np.uint8)
    mask_blocks(edges, blocks, pad=2)
    if not edges.any():
        return []
    # Strip long thin horizontal/vertical chart axes or box borders before grouping letters.
    if img_w >= 48:
        h_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, np.ones((1, 48), np.uint8))
        edges[h_lines != 0] = 0
    if img_h >= 48:
        v_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, np.ones((48, 1), np.uint8))
        edges[v_lines != 0] = 0
    if not edges.any():
        return []

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    max_h = max(96, img_h // 2)
    raw_items = []
    for contour in contours:
        obox = _norm_min_area_rect(contour)
        _, _, w, h, ang = obox
        if abs(ang) <= 8.0:
            continue
        min_h = 8.0 if abs(ang) > 85.0 else 6.0
        if not (min_h <= h <= max_h) or w < max(16.0, h * 1.4):
            continue
        raw_items.append((obox, [contour]))

    regions = []
    for obox, _ in _merge_collinear_oriented_contours(raw_items):
        cx, cy, w, h, ang = obox
        if abs(ang) <= 8.0:
            continue
        if abs(abs(ang) - 90.0) <= 2.5:
            ang = 90.0
        if not (6.0 <= h <= max_h) or w < max(16.0, h * 1.4):
            continue
        obox = (cx, cy, w, h, ang)
        pts = np.round(oriented_box_points(obox)).astype(np.int32)
        aabb = oriented_box_aabb(obox, (img_h, img_w))
        if aabb[0] >= aabb[2] or aabb[1] >= aabb[3]:
            continue
        sub = edges[aabb[1]:aabb[3], aabb[0]:aabb[2]]
        poly_mask = np.zeros(sub.shape, dtype=np.uint8)
        cv2.fillPoly(poly_mask, [pts - np.array([[aabb[0], aabb[1]]], dtype=np.int32)], 1)
        edge_count = int((sub & poly_mask).sum())
        if edge_count < max(16, int(2 * h)):
            continue
        if edge_count / max(1.0, w * h) > 0.55 and w <= 48:
            continue
        regions.append(obox)
    regions.sort(key=lambda item: -(item[2] * item[3]))
    return regions


def _strip_thick_bands(mask, max_thickness):
    """Remove any horizontal component thicker than max_thickness (including rounded pill caps)."""
    if not mask.any():
        return mask
    thick = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, np.ones((max_thickness + 1, 1), np.uint8),
        borderType=cv2.BORDER_CONSTANT, borderValue=0,
    )
    if not thick.any():
        return mask
    _, labels = cv2.connectedComponents(mask)
    bad = np.unique(labels[thick != 0])
    bad = bad[bad != 0]
    if not bad.size:
        return mask
    return np.where(np.isin(labels, bad), np.uint8(0), mask)


def _thin_horizontal_rules(foreground, min_length, max_thickness):
    """Keep thin horizontal lines (underlines / rules) while rejecting filled highlight bands."""
    strokes = horizontal_strokes(foreground, min_length)
    return _strip_thick_bands(strokes, max_thickness)


def _merge_same_row(blocks, pixels=None, colors=None):
    """Join horizontally adjacent fragments on the same line (e.g. from split or recovered OCR)."""
    if colors is None:
        pairs = [(b, _block_ink_color(pixels, b) if pixels is not None else None) for b in blocks]
    else:
        pairs = list(zip(blocks, colors, strict=True))
    ordered = sorted(pairs, key=lambda item: ((item[0].bounds[1] + item[0].bounds[3]) // 2, item[0].bounds[0]))
    merged = []
    merged_colors = []
    for block, b_color in ordered:
        b_left, b_top, b_right, b_bottom = block.bounds
        b_height = b_bottom - b_top
        best_index = None
        best_gap = None
        for index, existing in enumerate(merged):
            e_left, e_top, e_right, e_bottom = existing.bounds
            e_height = e_bottom - e_top
            if e_height <= 0 or b_height <= 0:
                continue
            v_overlap = min(e_bottom, b_bottom) - max(e_top, b_top)
            if v_overlap < 0.45 * min(e_height, b_height):
                continue
            if not 0.65 <= b_height / e_height <= 1.55:
                continue
            b_area = max(1, (b_right - b_left) * b_height)
            e_area = max(1, (e_right - e_left) * e_height)
            if _overlap_area(block.bounds, existing.bounds) >= 0.35 * min(b_area, e_area):
                # Duplicate OCR fragment on the same row: keep the wider block and drop the duplicate.
                if (b_right - b_left) > (e_right - e_left):
                    merged[index] = block
                    merged_colors[index] = b_color
                best_index = -1
                break
            e_color = merged_colors[index]
            if b_color is not None and e_color is not None:
                if max(abs(a - b) for a, b in zip(b_color, e_color)) > 45:
                    continue
            gap = max(b_left - e_right, e_left - b_right)
            if gap > max(18, int(2.0 * max(e_height, b_height))):
                continue
            if best_gap is None or gap < best_gap:
                best_index = index
                best_gap = gap
        if best_index == -1:
            continue
        if best_index is None:
            merged.append(block)
            merged_colors.append(b_color)
        else:
            existing = merged[best_index]
            if b_left >= existing.bounds[0]:
                text = join_block_texts(existing.text, block.text, dehyphenate=False)
                words = existing.words + block.words
                owords = existing.oriented_words + block.oriented_words
            else:
                text = join_block_texts(block.text, existing.text, dehyphenate=False)
                words = block.words + existing.words
                owords = block.oriented_words + existing.oriented_words
            merged[best_index] = TextBlock(text, _union_box(existing.bounds, block.bounds), words,
                                           angle=existing.angle, oriented_words=owords)
            if merged_colors[best_index] is None:
                merged_colors[best_index] = b_color
    paired = sorted(zip(merged, merged_colors), key=lambda item: (item[0].bounds[1], item[0].bounds[0]))
    return [item[0] for item in paired], [item[1] for item in paired]


def _rebuild_block(lines):
    ordered = sorted(lines, key=lambda item: (item.bounds[1], item.bounds[0]))
    text = ordered[0].text
    bounds = ordered[0].bounds
    words = list(ordered[0].words)
    owords = list(ordered[0].oriented_words)
    for item in ordered[1:]:
        text = _join_block_texts(text, item.text)
        bounds = _union_box(bounds, item.bounds)
        words.extend(item.words)
        owords.extend(item.oriented_words)
    return TextBlock(text, bounds, tuple(words), angle=ordered[0].angle, oriented_words=tuple(owords))


def _resolve_overlapping_groups(groups):
    """Ensure no two output paragraph blocks have overlapping bounds."""
    resolved = []
    for lines in groups:
        block = _rebuild_block(lines)
        absorbed = False
        for index, existing_lines in enumerate(resolved):
            existing = _rebuild_block(existing_lines)
            if not _boxes_overlap(block.bounds, existing.bounds):
                continue
            smaller_area = min(
                (block.bounds[2] - block.bounds[0]) * (block.bounds[3] - block.bounds[1]),
                (existing.bounds[2] - existing.bounds[0]) * (existing.bounds[3] - existing.bounds[1]),
            )
            if smaller_area <= 0 or _overlap_area(block.bounds, existing.bounds) < 0.15 * smaller_area:
                continue
            # Check whether this block is a duplicate OCR fragment of already-covered words.
            duplicate_words = sum(
                1 for w in block.words
                if any(_overlap_area(w, ew) >= 0.35 * ((w[2] - w[0]) * (w[3] - w[1])) for ew in existing.words)
            )
            if duplicate_words * 2 < len(block.words):
                # Missed non-duplicate fragment inside the paragraph box: fold into reading order.
                resolved[index] = existing_lines + lines
            absorbed = True
            break
        if not absorbed:
            resolved.append(lines)
    return [_rebuild_block(lines) for lines in resolved]


def _block_ink_color(pixels, block):
    """Estimate the dominant foreground RGB color of a block for style-change detection."""
    x0, y0, x1, y1 = block.bounds
    img_h, img_w = pixels.shape[:2]
    left, top = max(0, x0 - 2), max(0, y0 - 2)
    right, bottom = min(img_w, x1 + 2), min(img_h, y1 + 2)
    patch = pixels[top:bottom, left:right].astype(np.int16)
    if not patch.size:
        return None
    x, y = x0 - left, y0 - top
    w, h = x1 - x0, y1 - y0
    inside = np.s_[y:y + h, x:x + w]
    border = np.ones(patch.shape[:2], dtype=bool)
    border[inside] = False
    bg = np.median(patch[border], axis=0) if border.any() else np.median(patch.reshape(-1, 3), axis=0)
    dist = np.max(np.abs(patch[inside] - bg), axis=2)
    ink = dist >= 18
    if not ink.any():
        return None
    strong = patch[inside][ink][dist[ink] >= np.percentile(dist[ink], 60)]
    return tuple(int(round(c)) for c in np.median(strong, axis=0))


def _first_word_width(block):
    if not block.words:
        return block.bounds[2] - block.bounds[0]
    first = min(block.words, key=lambda w: (w[0], w[1]))
    return max(1, first[2] - first[0])


def _oriented_block_ink_color(pixels, block):
    obox = block_oriented_bounds(block)
    crop, _, local_box = deskew_crop(pixels, obox, pad_x=2, pad_y=2)
    return _block_ink_color(crop, TextBlock(block.text, local_box, (local_box,)))


def _has_left_bullet(pixels, block):
    """Return True if an uncaptured bullet dot or marker sits in the left margin of `block`."""
    b_left, b_top, _, b_bottom = block.bounds
    h = b_bottom - b_top
    if h < 8 or b_left < 8:
        return False
    img_h, img_w = pixels.shape[:2]
    x0 = max(0, b_left - max(24, int(2.2 * h)))
    x1 = min(img_w, max(x0, b_left - 4))
    y0 = max(0, b_top + int(0.10 * h))
    y1 = min(img_h, b_bottom - int(0.10 * h))
    if x1 - x0 < 6 or y1 - y0 < 6:
        return False
    ctx = pixels[max(0, b_top - 2):min(img_h, b_bottom + 2), x0:x1].astype(np.int16)
    if not ctx.size:
        return False
    bg = np.median(ctx.reshape(-1, 3), axis=0)
    strip = pixels[y0:y1, x0:x1].astype(np.int16)
    ink = (np.max(np.abs(strip - bg), axis=2) >= 35).astype(np.uint8)
    if not ink.any():
        return False
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(ink)
    max_mark = max(16, int(0.65 * h))
    strip_h = y1 - y0
    for label in range(1, num_labels):
        cw = int(stats[label, cv2.CC_STAT_WIDTH])
        ch = int(stats[label, cv2.CC_STAT_HEIGHT])
        area = int(stats[label, cv2.CC_STAT_AREA])
        cy = float(centroids[label][1])
        if (4 <= cw <= max_mark and 3 <= ch <= max_mark
                and area >= 12 and area / max(1, cw * ch) >= 0.35
                and 0.10 * strip_h <= cy <= 0.90 * strip_h):
            return True
    return False


def _merge_horizontal_paragraphs(blocks, pixels=None, colors=None):
    """Merge consecutive aligned horizontal lines belonging to the same paragraph."""
    if len(blocks) <= 1:
        return list(blocks)

    rows, row_colors = _merge_same_row(blocks, pixels=pixels, colors=colors)
    if pixels is not None and colors is None:
        row_colors = [_block_ink_color(pixels, block) for block in rows]
    groups = []
    group_colors = []
    for block, color in zip(rows, row_colors):
        b_left, b_top, b_right, b_bottom = block.bounds
        b_width = b_right - b_left
        b_height = b_bottom - b_top
        merged_index = None

        is_bullet = bool(BULLET_START.match(block.text)) or (
            pixels is not None and _has_left_bullet(pixels, block)
        )
        if not is_bullet:
            for index in range(len(groups) - 1, -1, -1):
                prev_lines = groups[index]
                last_text = prev_lines[-1].text.rstrip()
                # A line ending with a colon introduces a list or subsection rather than wrapping.
                if last_text.endswith((":", "：")):
                    continue
                last_line = prev_lines[-1].bounds
                p_left, p_top, p_right, p_bottom = last_line
                p_width = p_right - p_left
                p_height = p_bottom - p_top
                if p_height <= 0 or b_height <= 0:
                    continue
                gap = b_top - p_bottom
                max_h = max(p_height, b_height)
                min_h = min(p_height, b_height)
                if gap < -int(0.25 * min_h) or gap > max(8, int(0.60 * max_h)):
                    continue
                ratio = b_height / p_height
                if not 0.78 <= ratio <= 1.28:
                    continue
                # Different ink colors indicate distinct styled elements (e.g. colored list items).
                prev_color = group_colors[index]
                if prev_color is not None and color is not None:
                    if max(abs(a - b) for a, b in zip(prev_color, color)) > 45:
                        continue
                # Must overlap horizontally (same column) and keep tight left alignment
                # (allow outward first-line paragraph indent, never inward sub-item indentation).
                overlap = min(p_right, b_right) - max(p_left, b_left)
                if overlap <= 0:
                    continue
                tol = max(10, int(0.45 * p_height))
                left_aligned = abs(b_left - p_left) <= tol
                ends_sentence = last_text.endswith((".", "。", "!", "！", "?", "？"))
                first_line_indent = (len(prev_lines) == 1
                                     and not ends_sentence
                                     and 0 < p_left - b_left <= max(36, int(2.2 * p_height))
                                     and abs(p_right - b_right) <= max(40, int(2.5 * p_height)))
                center_aligned = (abs((b_left + b_right) - (p_left + p_right)) <= tol
                                  and overlap >= 0.55 * min(p_width, b_width))
                if not (left_aligned or first_line_indent or center_aligned):
                    continue
                # Avoid merging a short heading/label into a much wider line below it.
                prev_word_count = sum(len(item.words) for item in prev_lines)
                if p_width < 0.55 * b_width and prev_word_count <= 4:
                    continue
                # If the next line's first word would easily fit at the end of the previous line,
                # the previous line did not wrap (it is a standalone item or end of paragraph).
                group_max_right = max(item.bounds[2] for item in prev_lines)
                margin_right = max(group_max_right, b_right)
                first_w = _first_word_width(block)
                if first_w < (margin_right - p_right) - max(24, int(1.8 * p_height)):
                    continue
                if ends_sentence and p_right < group_max_right - max(56, 3 * p_height):
                    continue
                if pixels is not None and _has_divider_between(pixels, last_line, block.bounds):
                    continue
                merged_index = index
                break

        if merged_index is None:
            groups.append([block])
            group_colors.append(color)
        else:
            groups[merged_index].append(block)
            if group_colors[merged_index] is None:
                group_colors[merged_index] = color

    return _resolve_overlapping_groups(groups)


def _merge_oriented_bucket(bucket_blocks, pixels=None):
    """Merge blocks sharing a similar tilt angle inside their deskewed coordinate frame."""
    if len(bucket_blocks) <= 1:
        return list(bucket_blocks)
    sx = sum(max(1.0, block_oriented_bounds(b)[2]) * cos(radians(b.angle)) for b in bucket_blocks)
    sy = sum(max(1.0, block_oriented_bounds(b)[2]) * sin(radians(b.angle)) for b in bucket_blocks)
    bucket_angle = normalize_angle(degrees(atan2(sy, sx)))
    rad = radians(bucket_angle)
    cos_a, sin_a = cos(rad), sin(rad)

    def project(obox):
        pts = oriented_box_points(obox)
        s = pts[:, 0] * cos_a + pts[:, 1] * sin_a
        t = -pts[:, 0] * sin_a + pts[:, 1] * cos_a
        return float(s.min()), float(t.min()), float(s.max()), float(t.max())

    proj_bounds = [project(block_oriented_bounds(b)) for b in bucket_blocks]
    proj_words = [[project(ow) for ow in block_oriented_words(b)] for b in bucket_blocks]
    min_s = min(item[0] for item in proj_bounds)
    min_t = min(item[1] for item in proj_bounds)

    def to_int_box(rect):
        x0, y0 = floor(rect[0] - min_s), floor(rect[1] - min_t)
        x1, y1 = max(x0 + 1, ceil(rect[2] - min_s)), max(y0 + 1, ceil(rect[3] - min_t))
        return (x0, y0, x1, y1)

    local_blocks = [
        TextBlock(
            block.text,
            to_int_box(p_bounds),
            tuple(to_int_box(pw) for pw in p_words),
            angle=bucket_angle,
            oriented_words=block_oriented_words(block),
        )
        for block, p_bounds, p_words in zip(bucket_blocks, proj_bounds, proj_words)
    ]
    colors = ([_oriented_block_ink_color(pixels, block) for block in bucket_blocks]
              if pixels is not None else [None] * len(bucket_blocks))
    merged_local = _merge_horizontal_paragraphs(local_blocks, pixels=None, colors=colors)
    img_size = pixels.shape[:2] if pixels is not None else None
    result = []
    for item in merged_local:
        owords = item.oriented_words
        obox = union_oriented_boxes(owords, bucket_angle)
        result.append(TextBlock(
            item.text,
            oriented_box_aabb(obox, img_size),
            tuple(oriented_box_aabb(ow, img_size) for ow in owords),
            angle=bucket_angle,
            oriented_bounds=obox,
            oriented_words=owords,
        ))
    return result


def merge_paragraphs(blocks, pixels=None):
    """Merge consecutive aligned lines belonging to the same paragraph into one TextBlock."""
    if len(blocks) <= 1:
        return list(blocks)

    horizontal = [block for block in blocks if not is_rotated_angle(block.angle)]
    rotated = [block for block in blocks if is_rotated_angle(block.angle)]
    merged_horizontal = _merge_horizontal_paragraphs(horizontal, pixels=pixels)
    if not rotated:
        return merged_horizontal

    buckets = []
    for block in rotated:
        placed = False
        for bucket in buckets:
            if _angle_diff(block.angle, bucket[0].angle) <= 6.0:
                bucket.append(block)
                placed = True
                break
        if not placed:
            buckets.append([block])

    merged_rotated = []
    for bucket in buckets:
        merged_rotated.extend(_merge_oriented_bucket(bucket, pixels=pixels))

    # Deduplicate overlapping blocks across orientations using exact OBB intersection.
    combined = list(merged_horizontal)
    for candidate in sorted(merged_rotated,
                            key=lambda b: -(block_oriented_bounds(b)[2] * block_oriented_bounds(b)[3])):
        c_obox = block_oriented_bounds(candidate)
        c_area = max(1.0, c_obox[2] * c_obox[3])
        duplicate = False
        for existing in combined:
            e_obox = block_oriented_bounds(existing)
            e_area = max(1.0, e_obox[2] * e_obox[3])
            if oriented_overlap_area(c_obox, e_obox) >= 0.35 * min(c_area, e_area):
                duplicate = True
                break
        if not duplicate:
            combined.append(candidate)
    return sorted(combined, key=lambda b: (b.bounds[1], b.bounds[0]))


def protect_block_rules(pixels, bounds, structure):
    left, top, right, bottom = bounds
    box_h = max(1, bottom - top)
    max_thick = max(3, min(5, box_h // 6))
    length = max(16, 3 * box_h // 2)
    height, width = structure.shape
    # Pad vertically beyond max_thick so exterior background transitions are rejected as thick bands.
    pad_y = max(10, max_thick + 6)
    y0, y1 = max(0, top - pad_y), min(height, bottom + pad_y)
    x0, x1 = max(0, left - INPAINT_RADIUS), min(width, right + INPAINT_RADIUS)
    region = pixels[y0:y1, x0:x1].astype(np.int16)
    if length > region.shape[1] or region.shape[0] < 3:
        return
    background = np.median(region.reshape(-1, 3), axis=0)
    foreground = (np.max(np.abs(region - background), axis=2) >= 24).astype(np.uint8)
    strokes = _thin_horizontal_rules(foreground, length, max_thick)
    # A single row of joined-up serifs can look like a rule. Require neighboring
    # rows for broken strokes and still accept solid one-pixel rules.
    adjacent = np.zeros_like(strokes)
    adjacent[1:] |= strokes[:-1]
    adjacent[:-1] |= strokes[1:]
    kernel_width = length if length % 2 else length + 1
    solid = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, np.ones((1, kernel_width), np.uint8),
                             borderType=cv2.BORDER_CONSTANT, borderValue=0)
    solid = _strip_thick_bands(solid, max_thick)
    rules = (strokes & adjacent) | solid
    # Copy only the slice around the block into the global structure mask.
    keep_y0 = max(0, top - INPAINT_RADIUS)
    keep_y1 = min(height, bottom + INPAINT_RADIUS)
    structure[keep_y0:keep_y1, x0:x1] |= rules[keep_y0 - y0:keep_y1 - y0]


def _interior_background(inside_patch):
    """Estimate a clean dominant background inside a word box using RGB mode clustering."""
    flat = inside_patch.reshape(-1, 3)
    if flat.shape[0] < 16:
        return None
    bins = np.clip(flat, 0, 255) >> 4
    keys = (bins[:, 0].astype(np.int32) << 8) | (bins[:, 1].astype(np.int32) << 4) | bins[:, 2].astype(np.int32)
    uniq, counts = np.unique(keys, return_counts=True)
    top_key = uniq[int(np.argmax(counts))]
    seed = np.median(flat[keys == top_key], axis=0)
    devs = np.max(np.abs(flat - seed), axis=1)
    bg_pixels = flat[devs <= 22]
    if bg_pixels.shape[0] < flat.shape[0] * 0.30:
        return None
    bg = np.median(bg_pixels, axis=0)
    noise = float(np.percentile(np.max(np.abs(bg_pixels - bg), axis=1), 75))
    if noise > 22:
        return None
    return bg, noise


def _segment_distance(patch, bg1, bg2):
    """Per-pixel max-channel distance to the RGB line segment connecting bg1 and bg2."""
    p = patch.astype(np.float32)
    a = bg1.astype(np.float32)
    u = bg2.astype(np.float32) - a
    uu = float(np.dot(u, u))
    if uu < 1.0:
        return np.max(np.abs(p - a), axis=2)
    t = np.clip(np.sum((p - a) * u, axis=2) / uu, 0.0, 1.0)
    proj = a + t[..., None] * u
    return np.max(np.abs(p - proj), axis=2)


def _analyze_word(pixels, bounds):
    x0, y0, x1, y1 = bounds
    height, width = pixels.shape[:2]
    left, top = max(0, x0 - 2), max(0, y0 - 2)
    right, bottom = min(width, x1 + 2), min(height, y1 + 2)
    patch = pixels[top:bottom, left:right].astype(np.int16)
    x, y = x0 - left, y0 - top
    w, h = x1 - x0, y1 - y0
    inside = np.s_[y:y + h, x:x + w]
    border = np.ones(patch.shape[:2], dtype=bool)
    border[inside] = False
    if not border.any():
        return None
    background = np.median(patch[border], axis=0)
    high_contrast = (np.max(np.abs(patch - background), axis=2) >= 12).astype(np.uint8)

    # Detect genuine thin table rules / underlines without confusing exterior highlight edges or letter stems.
    max_h_thick = max(3, min(5, h // 6))
    max_v_thick = max(3, min(5, w // 6))
    protected = np.zeros_like(high_contrast)
    ctx_hc = None
    ctx_y_offset = 0
    if (x and right > x1) or w >= 12:
        # Check horizontal rule thickness with extra vertical context so exterior background isn't mistaken for a rule.
        ctx_pad = max(8, max_h_thick + 4)
        cy0, cy1 = max(0, y0 - ctx_pad), min(height, y1 + ctx_pad)
        ctx = pixels[cy0:cy1, left:right].astype(np.int16)
        ctx_hc = (np.max(np.abs(ctx - background), axis=2) >= 12).astype(np.uint8)
        ctx_y_offset = top - cy0
    if x and right > x1 and ctx_hc is not None:
        h_rules = _thin_horizontal_rules(ctx_hc, w + 2, max_h_thick)
        protected |= h_rules[ctx_y_offset:ctx_y_offset + patch.shape[0]]
    if y and bottom > y1:
        v_rules = cv2.morphologyEx(high_contrast, cv2.MORPH_OPEN,
                                   np.ones((h + 2, 1), np.uint8),
                                   borderType=cv2.BORDER_CONSTANT, borderValue=0)
        thick_v = cv2.morphologyEx(v_rules, cv2.MORPH_OPEN,
                                   np.ones((1, max_v_thick + 1), np.uint8),
                                   borderType=cv2.BORDER_CONSTANT, borderValue=0)
        if thick_v.any():
            v_rules = v_rules & (cv2.dilate(thick_v, np.ones((1, 3), np.uint8)) == 0)
        # A real vertical rule has uniform color top-to-bottom (not grey border + black letter stem + grey border).
        for col in np.flatnonzero(v_rules.any(axis=0)):
            rows = np.flatnonzero(v_rules[:, col])
            col_pixels = patch[rows, col]
            col_median = np.median(col_pixels, axis=0)
            if (np.max(np.abs(col_pixels[0] - col_median)) > 35
                    or np.max(np.abs(col_pixels[-1] - col_median)) > 35
                    or np.percentile(np.max(np.abs(col_pixels - col_median), axis=1), 90) > 28):
                v_rules[:, col] = 0
        protected |= v_rules
    border &= protected == 0
    if w >= 12 and ctx_hc is not None:
        # An underline can end near the last letter and still cover the sampling rows.
        rules = _thin_horizontal_rules(ctx_hc, w * 9 // 10, max_h_thick)[ctx_y_offset:ctx_y_offset + patch.shape[0]]
        border[:y] &= rules[:y] == 0
        border[y + h:] &= rules[y + h:] == 0
    edge = patch[border]
    if edge.size:
        background = np.median(edge, axis=0)
        noise = float(np.percentile(np.max(np.abs(edge - background), axis=1), 75))
    else:
        noise = 999.0

    # Handle boxes straddling a two-color background edge (e.g. text on a highlighter pill).
    straddling = False
    interior_only = False
    bg_pair = None
    interior = _interior_background(patch[inside])
    bg_candidates = []
    if edge.size:
        edge_cluster = _interior_background(edge)
        if edge_cluster is not None:
            e_bg1, e_noise1 = edge_cluster
            other_edge = edge[np.max(np.abs(edge - e_bg1), axis=1) >= 20]
            if other_edge.shape[0] >= max(4, int(edge.shape[0] * 0.10)):
                e_bg2 = np.median(other_edge, axis=0)
                if np.max(np.abs(e_bg2 - e_bg1)) >= 20:
                    bg_candidates.append((e_bg1, e_bg2, e_noise1))
        if interior is not None:
            int_bg, int_noise = interior
            if np.max(np.abs(background - int_bg)) >= 20:
                bg_candidates.append((int_bg, background, int_noise))

    for cand_bg1, cand_bg2, cand_noise in bg_candidates:
        seg_dist = _segment_distance(patch, cand_bg1, cand_bg2)
        seg_thresh = max(14.0, cand_noise + 8.0)
        seg_ink = (seg_dist[inside] >= seg_thresh) & (protected[inside] == 0)
        if (seg_ink.sum() >= max(6, int(w * h * 0.015))
                and float(seg_dist[inside][seg_ink].max()) >= 40.0):
            straddling = True
            non_ink = patch[inside][~seg_ink]
            if non_ink.size:
                d1 = np.max(np.abs(non_ink - cand_bg1), axis=1)
                d2 = np.max(np.abs(non_ink - cand_bg2), axis=1)
                c1_count = int((d1 <= 22).sum())
                c2_count = int((d2 <= 22).sum())
                primary_bg, secondary_bg = (cand_bg1, cand_bg2) if c1_count >= c2_count else (cand_bg2, cand_bg1)
                both_inside = (c1_count > 0) and (c2_count > 0)
            else:
                primary_bg, secondary_bg = cand_bg1, cand_bg2
                both_inside = True
            background = primary_bg
            bg_pair = (primary_bg, secondary_bg)
            distance = seg_dist
            threshold = seg_thresh
            noise = max(cand_noise, FLAT_BG_NOISE + 1.0) if both_inside else cand_noise
            protected &= (seg_dist >= seg_thresh).astype(np.uint8)
            break

    if not straddling:
        if noise > 55:
            # Border may straddle a badge/card edge (e.g. white text on dark pill on white slide).
            if interior is None:
                return None
            background, noise = interior
            interior_only = True
            protected = np.zeros_like(protected)
        distance = np.max(np.abs(patch - background), axis=2)
        threshold = max(12, noise + 8)

    foreground = distance >= threshold
    ink_inside = (foreground[inside] != 0) & (protected[inside] == 0)
    if not ink_inside.any():
        return None
    contrasts = distance[inside][ink_inside]
    ink_pixels = patch[inside][ink_inside][contrasts >= np.percentile(contrasts, 60)]
    color = tuple(int(round(channel)) for channel in np.median(ink_pixels, axis=0))
    bg_color = tuple(int(round(channel)) for channel in background)

    # Expand ink into the 2px border where actual anti-aliased stroke pixels touch the word box.
    halo_ink = np.zeros(patch.shape[:2], dtype=bool)
    if not interior_only:
        full_ink = np.zeros(patch.shape[:2], dtype=np.uint8)
        full_ink[inside] = ink_inside.astype(np.uint8)
        touching = cv2.dilate(full_ink, np.ones((5, 5), np.uint8)) > 0
        ink_arr = np.array(color, dtype=np.float32)
        if bg_pair is not None:
            on_ink_ramp = (
                (_segment_distance(patch, bg_pair[0], ink_arr) <= 35.0)
                | (_segment_distance(patch, bg_pair[1], ink_arr) <= 35.0)
            )
        else:
            on_ink_ramp = _segment_distance(patch, background, ink_arr) <= 35.0
        halo_ink = border & touching & (foreground != 0) & on_ink_ramp & (protected == 0)

    kernel_size = 5 if h >= 26 else 3
    dilated_inside = cv2.dilate(ink_inside.astype(np.uint8), np.ones((kernel_size, kernel_size), np.uint8))
    full_mask = np.zeros(patch.shape[:2], dtype=np.uint8)
    full_mask[inside] = dilated_inside & (protected[inside] == 0)
    if halo_ink.any():
        full_mask |= halo_ink.astype(np.uint8)
    return _WordAnalysis(
        bounds=bounds,
        region=(left, top, right, bottom),
        mask=full_mask,
        protected=protected,
        color=color,
        background=bg_color,
        noise=noise,
    )


def _fallback_word(pixels, bounds, color, background, noise):
    """Synthesize a word mask from sibling ink color while respecting the word's own background."""
    x0, y0, x1, y1 = bounds
    patch = pixels[y0:y1, x0:x1].astype(np.int16)
    if not patch.size:
        return None
    local = _interior_background(patch)
    if local is not None:
        local_bg_arr, local_noise = local
        bg = local_bg_arr.astype(np.int16)
        bg_color = tuple(int(round(c)) for c in local_bg_arr)
        word_noise = local_noise
    else:
        bg = np.array(background, dtype=np.int16)
        bg_color = background
        word_noise = max(noise, FLAT_BG_NOISE + 1.0)
    fg = np.array(color, dtype=np.int16)
    dist_bg = np.max(np.abs(patch - bg), axis=2)
    dist_fg = np.max(np.abs(patch - fg), axis=2)
    ink = (dist_bg >= max(12, word_noise + 8)) & (dist_fg <= dist_bg)
    if not ink.any():
        ink = dist_bg >= max(18, word_noise + 12)
    if not ink.any():
        return None
    kernel_size = 5 if (y1 - y0) >= 26 else 3
    mask = cv2.dilate(ink.astype(np.uint8), np.ones((kernel_size, kernel_size), np.uint8))
    return _WordAnalysis(
        bounds=bounds,
        region=bounds,
        mask=mask,
        protected=np.zeros_like(mask),
        color=color,
        background=bg_color,
        noise=word_noise,
    )


def word_mask(pixels, bounds):
    analysis = _analyze_word(pixels, bounds)
    if analysis is None:
        return None
    x0, y0, x1, y1 = bounds
    left, top, _, _ = analysis.region
    inside = np.s_[y0 - top:y1 - top, x0 - left:x1 - left]
    return analysis.mask[inside], analysis.protected[inside], analysis.color


def wrap_text(text, font, width, max_lines):
    lines = []
    for paragraph in text.splitlines():
        remaining = paragraph.strip()
        while remaining and len(lines) < max_lines:
            if font.getlength(remaining) <= width:
                lines.append(remaining)
                remaining = ""
                break
            lower, upper = 1, len(remaining)
            while lower < upper:
                middle = (lower + upper) // 2
                if font.getlength(remaining[:middle]) <= width:
                    lower = middle + 1
                else:
                    upper = middle
            end = lower - 1
            if end == 0:
                return None
            split = remaining.rfind(" ", 0, end + 1)
            if split > 0:
                end = split
            elif end < len(remaining) and remaining[end] in NO_LINE_START and end > 1:
                end -= 1
            lines.append(remaining[:end].rstrip())
            remaining = remaining[end:].lstrip()
        if remaining:
            return None
    return lines


def _original_layout_metrics(block):
    """Estimate original line height, multi-line flag, and inter-line spacing from word boxes."""
    if block.oriented_bounds is not None and is_rotated_angle(block.angle):
        owords = block_oriented_words(block)
        heights = [ow[3] for ow in owords if ow[3] > 0]
        if not heights:
            return max(1, int(round(block.oriented_bounds[3]))), False, None
        line_h = max(1, int(round(float(np.median(heights)))))
        block_h = block.oriented_bounds[3]
        if block_h <= line_h * 1.6:
            return line_h, False, None
        rad = radians(block.angle)
        cos_a, sin_a = cos(rad), sin(rad)
        ordered = sorted(owords, key=lambda ow: (-ow[0] * sin_a + ow[1] * cos_a,
                                                 ow[0] * cos_a + ow[1] * sin_a))
        row_spans = []
        for ow in ordered:
            t_center = -ow[0] * sin_a + ow[1] * cos_a
            t0, t1 = t_center - ow[3] / 2.0, t_center + ow[3] / 2.0
            if row_spans and row_spans[-1][0] - line_h * 0.35 <= t_center <= row_spans[-1][1] + line_h * 0.35:
                row_spans[-1] = (min(row_spans[-1][0], t0), max(row_spans[-1][1], t1))
            else:
                row_spans.append((t0, t1))
        if len(row_spans) < 2:
            return line_h, False, None
        gaps = [max(1.0, row_spans[i + 1][0] - row_spans[i][1]) for i in range(len(row_spans) - 1)]
        return line_h, True, max(2, int(round(float(np.median(gaps)))))

    heights = [w[3] - w[1] for w in block.words if w[3] > w[1]]
    if not heights:
        line_h = max(1, block.bounds[3] - block.bounds[1])
        return line_h, False, None
    line_h = max(1, int(round(float(np.median(heights)))))
    block_h = block.bounds[3] - block.bounds[1]
    if block_h <= line_h * 1.6:
        return line_h, False, None
    ordered = sorted(block.words, key=lambda w: ((w[1] + w[3]) // 2, w[0]))
    row_spans = []
    for w in ordered:
        center = (w[1] + w[3]) // 2
        if row_spans and row_spans[-1][0] - line_h * 0.35 <= center <= row_spans[-1][1] + line_h * 0.35:
            row_spans[-1] = (min(row_spans[-1][0], w[1]), max(row_spans[-1][1], w[3]))
        else:
            row_spans.append((w[1], w[3]))
    if len(row_spans) < 2:
        return line_h, False, None
    gaps = [max(1, row_spans[i + 1][0] - row_spans[i][1]) for i in range(len(row_spans) - 1)]
    return line_h, True, max(2, int(round(float(np.median(gaps)))))


def _render_at_size(text, size, color, points, *, line_spacing=None, valign="center", halign="left"):
    width, height = size
    font = image_font(points)
    spacing = max(1, points // 8) if line_spacing is None else max(1, line_spacing)
    line_step = max(1, points + spacing)
    max_lines = max(1, (height + spacing) // line_step + 1)
    lines = wrap_text(text, font, width, max_lines)
    if not lines:
        return None
    layer = Image.new("RGBA", size)
    draw = ImageDraw.Draw(layer)
    layout = "\n".join(lines)
    x0, y0, x1, y1 = draw.multiline_textbbox((0, 0), layout, font=font, spacing=spacing)
    if x1 - x0 <= width and y1 - y0 <= height:
        offset_x = (width - (x1 - x0)) // 2 - x0 if halign == "center" else -x0
        offset_y = -y0 if valign == "top" else (height - (y1 - y0)) // 2 - y0
        draw.multiline_text((offset_x, offset_y), layout, fill=(*color, 255), font=font, spacing=spacing)
        return layer
    return None


def render_block(text, size, color, *, max_points=None, line_spacing=None, valign="center", halign="left"):
    width, height = size
    if width <= 0 or height <= 0:
        return None
    smallest = min(7, max(1, height // 2))
    largest = min(height + 2, 120)
    if max_points is not None:
        largest = min(largest, max(smallest, max_points))
    if smallest > largest:
        return None
    best = None
    low, high = smallest, largest
    while low <= high:
        mid = (low + high) // 2
        spacing = line_spacing if (line_spacing is not None and mid == largest) else None
        layer = _render_at_size(text, size, color, mid, line_spacing=spacing, valign=valign, halign=halign)
        if layer is None and spacing is not None:
            layer = _render_at_size(text, size, color, mid, line_spacing=None, valign=valign, halign=halign)
        if layer is not None:
            best = layer
            low = mid + 1
        else:
            high = mid - 1
    return best


def _expanded_bounds(pixels, block_index, blocks, background):
    """Expand a tight box slightly to the right over clean matching background without colliding."""
    left, top, right, bottom = blocks[block_index].bounds
    img_h, img_w = pixels.shape[:2]
    max_right = min(img_w, right + max(right - left, 140))
    for idx, other in enumerate(blocks):
        if idx == block_index:
            continue
        o_left, o_top, o_right, o_bottom = other.bounds
        if o_top < bottom and top < o_bottom and o_left >= right:
            max_right = min(max_right, max(right, o_left - 4))
    if max_right <= right + 4:
        return None
    bg = np.array(background, dtype=np.int16)
    strip = pixels[top:bottom, right:max_right].astype(np.int16)
    if not strip.size:
        return None
    col_diff = np.percentile(np.max(np.abs(strip - bg), axis=2), 85, axis=0)
    bad = np.flatnonzero(col_diff > 18)
    usable = int(bad[0]) if bad.size else strip.shape[1]
    if usable < 6:
        return None
    return (left, top, right + usable, bottom)


def _render_pill_fallback(pixels, bounds, text, *, max_points=None, occupied=()):
    """Render a compact translucent pill when text overflows or background is too noisy to erase."""
    img_h, img_w = pixels.shape[:2]
    left, top, right, bottom = bounds
    region = pixels[max(0, top):min(img_h, bottom), max(0, left):min(img_w, right)]
    luminance = float(region.mean()) if region.size else 255.0
    if luminance >= 128:
        fill = (24, 38, 56, 232)
        outline = (184, 200, 220, 220)
        ink = (255, 255, 255)
    else:
        fill = (248, 250, 252, 236)
        outline = (100, 116, 139, 220)
        ink = (24, 38, 56)

    min_left = 0
    for o_left, o_top, o_right, o_bottom in occupied:
        if o_top < bottom and top < o_bottom and o_right <= left:
            min_left = max(min_left, min(left, o_right + 2))
    avail_w = max(right - left, img_w - min_left)

    pad_x, pad_y = 6, 3
    box_w = max(right - left, min(avail_w, max(120, (right - left) * 2)))
    box_h = max(bottom - top, min(img_h, max(24, (bottom - top) + 12)))
    inner_w = max(1, box_w - 2 * pad_x)
    inner_h = max(1, box_h - 2 * pad_y)
    text_layer = render_block(text, (inner_w, inner_h), ink, max_points=max_points)
    if text_layer is None:
        box_w = max(1, avail_w)
        box_h = max(1, min(img_h, max(box_h * 2, 48)))
        inner_w = max(1, box_w - 2 * pad_x)
        inner_h = max(1, box_h - 2 * pad_y)
        text_layer = render_block(text, (inner_w, inner_h), ink, max_points=max_points)
    if text_layer is None:
        return None

    alpha_box = text_layer.getbbox()
    if alpha_box is None:
        return None
    content_w = min(inner_w, alpha_box[2] - alpha_box[0])
    content_h = min(inner_h, alpha_box[3] - alpha_box[1])
    pill_w = min(avail_w, max(right - left, content_w + 2 * pad_x))
    pill_h = min(img_h, max(bottom - top, content_h + 2 * pad_y))
    pill_left = max(min_left, min(left, img_w - pill_w))
    pill_top = max(0, min(top, img_h - pill_h))
    pill = Image.new("RGBA", (pill_w, pill_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(pill)
    radius = min(6, pill_h // 3, pill_w // 3)
    draw.rounded_rectangle((0, 0, pill_w - 1, pill_h - 1), radius=radius, fill=fill, outline=outline, width=1)
    cropped = text_layer.crop(alpha_box)
    offset_x = (pill_w - cropped.width) // 2
    offset_y = (pill_h - cropped.height) // 2
    pill.alpha_composite(cropped, (offset_x, offset_y))
    return pill, (pill_left, pill_top, pill_left + pill_w, pill_top + pill_h)


def render_loading_overlay(image, message="正在识别并翻译…"):
    """Dim the captured region and draw a centered status badge while OCR/translation runs."""
    base = ImageEnhance.Brightness(image.convert("RGB")).enhance(0.68).convert("RGBA")
    width, height = base.size
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font_size = max(11, min(16, min(width // 12, height // 3)))
    font = image_font(font_size)
    x0, y0, x1, y1 = draw.textbbox((0, 0), message, font=font)
    text_w, text_h = x1 - x0, y1 - y0
    pad_x, pad_y = 14, 7
    pill_w = min(width - 8, text_w + 2 * pad_x)
    pill_h = min(height - 8, text_h + 2 * pad_y)
    if pill_w >= 24 and pill_h >= 16:
        px = (width - pill_w) // 2
        py = (height - pill_h) // 2
        draw.rounded_rectangle(
            (px, py, px + pill_w, py + pill_h),
            radius=min(8, pill_h // 2),
            fill=(24, 38, 56, 224),
            outline=(184, 200, 220, 190),
            width=1,
        )
        if text_w <= pill_w - 8 and text_h <= pill_h - 4:
            tx = px + (pill_w - text_w) // 2 - x0
            ty = py + (pill_h - text_h) // 2 - y0
            draw.text((tx, ty), message, fill=(255, 255, 255, 255), font=font)
    return Image.alpha_composite(base, overlay).convert("RGB")


def _inpaint_clusters(inpaint_words, shape):
    """Group textured word regions into disjoint padded ROIs so inpainting stays localized."""
    img_h, img_w = shape
    clusters = []
    for item in inpaint_words:
        word_h = item.line_height or max(1, item.bounds[3] - item.bounds[1])
        radius = max(INPAINT_RADIUS, min(7, word_h // 6))
        pad = max(12, radius * 4)
        rx0, ry0, rx1, ry1 = item.region
        roi = (max(0, rx0 - pad), max(0, ry0 - pad), min(img_w, rx1 + pad), min(img_h, ry1 + pad))
        heights = [word_h]
        while True:
            merged = []
            absorbed = False
            for c_roi, c_heights in clusters:
                if _boxes_overlap(roi, c_roi):
                    roi = _union_box(roi, c_roi)
                    heights.extend(c_heights)
                    absorbed = True
                else:
                    merged.append((c_roi, c_heights))
            clusters = merged
            if not absorbed:
                break
        clusters.append((roi, heights))
    return clusters


def _warp_analysis_to_image(analysis, matrix, obox, img_shape):
    """Map a word analysis from a deskewed local crop back into original image coordinates."""
    inv_matrix = cv2.invertAffineTransform(matrix)
    region = oriented_box_aabb((obox[0], obox[1], obox[2] + 8.0, obox[3] + 8.0, obox[4]), img_shape)
    ax0, ay0, ax1, ay1 = region
    if ax1 <= ax0 or ay1 <= ay0:
        return None
    rl, rt, _, _ = analysis.region
    m_out = inv_matrix.copy()
    m_out[:, 2] += inv_matrix[:, 0] * rl + inv_matrix[:, 1] * rt - np.array([ax0, ay0])
    out_size = (ax1 - ax0, ay1 - ay0)
    warped_mask = (cv2.warpAffine(analysis.mask, m_out, out_size,
                                  flags=cv2.INTER_LINEAR, borderValue=0) > 0).astype(np.uint8)
    if not warped_mask.any():
        return None
    warped_protected = cv2.warpAffine(analysis.protected, m_out, out_size,
                                      flags=cv2.INTER_NEAREST, borderValue=0)
    return _WordAnalysis(
        bounds=oriented_box_aabb(obox, img_shape),
        region=region,
        mask=warped_mask,
        protected=warped_protected,
        color=analysis.color,
        background=analysis.background,
        noise=analysis.noise,
        line_height=max(1, int(round(obox[3]))),
    )


def _analyze_oriented_block_words(pixels, block):
    """Analyze every oriented word in a rotated block by deskewing each word locally."""
    img_shape = pixels.shape[:2]
    owords = block_oriented_words(block)
    crops = []
    analyzed = []
    for obox in owords:
        crop, matrix, local_box = deskew_crop(pixels, obox, pad_x=4, pad_y=4)
        crops.append((obox, crop, matrix, local_box))
        analyzed.append(_analyze_word(crop, local_box))
    valid = [item for item in analyzed if item is not None]
    if not valid:
        return [], None, None
    block_color = tuple(int(round(c)) for c in np.median([item.color for item in valid], axis=0))
    block_bg = tuple(int(round(c)) for c in np.median([item.background for item in valid], axis=0))
    block_noise = float(np.median([item.noise for item in valid]))
    words = []
    for (obox, crop, matrix, local_box), item in zip(crops, analyzed):
        if item is None:
            item = _fallback_word(crop, local_box, block_color, block_bg, block_noise)
        if item is not None:
            mapped = _warp_analysis_to_image(item, matrix, obox, img_shape)
            if mapped is not None:
                words.append(mapped)
    return words, block_color, block_bg


def _expanded_oriented_bounds(pixels, block_index, blocks, occupied, background):
    """Expand a tight rotated box along its reading axis over clean matching background."""
    obox = block_oriented_bounds(blocks[block_index])
    cx, cy, w, h, angle = obox
    img_h, img_w = pixels.shape[:2]
    max_extra = max(int(round(w)), 140)
    rad = radians(angle)
    ux, uy = cos(rad), sin(rad)
    strip_obox = (cx + (w + max_extra) / 2.0 * ux, cy + (w + max_extra) / 2.0 * uy,
                  float(max_extra), max(1.0, h), angle)
    strip, matrix, _ = deskew_crop(pixels, strip_obox, pad_x=0, pad_y=0, border_value=(0, 0, 0))
    if not strip.size:
        return None
    valid = cv2.warpAffine(np.ones((img_h, img_w), np.uint8), matrix, (strip.shape[1], strip.shape[0]),
                           flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    in_bounds = valid.all(axis=0)
    bg = np.array(background, dtype=np.int16)
    col_diff = np.percentile(np.max(np.abs(strip.astype(np.int16) - bg), axis=2), 85, axis=0)
    bad = np.flatnonzero((col_diff > 18) | (~in_bounds))
    usable = int(bad[0]) if bad.size else strip.shape[1]
    if usable < 6:
        return None
    # Shrink if the extended box collides with any other block or already-placed box.
    blockers = [block_oriented_bounds(other) for idx, other in enumerate(blocks) if idx != block_index]
    blockers.extend(occupied)
    while usable >= 6:
        candidate = (cx + (usable / 2.0) * ux, cy + (usable / 2.0) * uy, w + usable, h, angle)
        if not any(oriented_overlap_area(candidate, other) > 0 for other in blockers):
            return candidate
        usable -= max(4, usable // 3)
    return None


def _render_oriented_layer(text, obox, color, *, max_points, line_spacing, valign, halign, img_shape):
    """Render translated text horizontally at 2x supersampling, then rotate its alpha cleanly."""
    cx, cy, w, h, angle = obox
    rw, rh = max(1, int(round(w))), max(1, int(round(h)))
    scale = 2 if max(rw, rh) <= 600 else 1
    scaled_spacing = line_spacing * scale if line_spacing is not None else None
    hi_layer = render_block(text, (rw * scale, rh * scale), color,
                            max_points=max_points * scale, line_spacing=scaled_spacing,
                            valign=valign, halign=halign)
    if hi_layer is None:
        return None
    alpha_hi = hi_layer.getchannel("A")
    rotated_alpha = alpha_hi.rotate(-angle, resample=Image.Resampling.BICUBIC, expand=True)
    if scale > 1:
        out_w = max(1, int(round(rotated_alpha.width / scale)))
        out_h = max(1, int(round(rotated_alpha.height / scale)))
        alpha = rotated_alpha.resize((out_w, out_h), Image.Resampling.LANCZOS)
    else:
        alpha = rotated_alpha
    img_h, img_w = img_shape
    left = int(round(cx - alpha.width / 2.0))
    top = int(round(cy - alpha.height / 2.0))
    right, bottom = left + alpha.width, top + alpha.height
    cl, ct = max(0, left), max(0, top)
    cr, cb = min(img_w, right), min(img_h, bottom)
    if cl >= cr or ct >= cb:
        return None
    if (cl, ct, cr, cb) != (left, top, right, bottom):
        alpha = alpha.crop((cl - left, ct - top, cr - left, cb - top))
    layer = Image.new("RGBA", alpha.size, (*color, 0))
    layer.putalpha(alpha)
    return layer, (cl, ct, cr, cb)


def compose_translation(image, blocks, translations):
    pixels = np.asarray(image.convert("RGB"))
    img_shape = pixels.shape[:2]
    repaired = pixels.copy()
    inpaint_mask = np.zeros(img_shape, np.uint8)
    structure = np.zeros_like(inpaint_mask)
    solid_fills = []
    layers = []
    pill_layers = []
    occupied = []
    inpaint_words = []

    for index, (block, translation) in enumerate(zip(blocks, translations, strict=True)):
        if translation == block.text:
            continue
        block_obox = block_oriented_bounds(block)
        if any(oriented_overlap_area(block_obox, placed) > 0 for placed in occupied):
            continue
        rotated = block.oriented_bounds is not None and is_rotated_angle(block.angle)
        if rotated:
            words, block_color, block_bg = _analyze_oriented_block_words(pixels, block)
        else:
            analyzed = [_analyze_word(pixels, bounds) for bounds in block.words]
            valid = [item for item in analyzed if item is not None]
            if valid:
                block_color = tuple(int(round(c)) for c in np.median([item.color for item in valid], axis=0))
                block_bg = tuple(int(round(c)) for c in np.median([item.background for item in valid], axis=0))
                block_noise = float(np.median([item.noise for item in valid]))
                words = []
                for bounds, item in zip(block.words, analyzed):
                    if item is not None:
                        words.append(item)
                    else:
                        fallback = _fallback_word(pixels, bounds, block_color, block_bg, block_noise)
                        if fallback is not None:
                            words.append(fallback)
            else:
                words, block_color, block_bg = [], None, None

        line_h, is_multiline, orig_spacing = _original_layout_metrics(block)
        max_points = max(8, round(line_h * 1.15))
        valign = "top" if is_multiline else "center"
        occupied_aabbs = [oriented_box_aabb(placed, img_shape) for placed in occupied]

        if not words:
            pill = _render_pill_fallback(pixels, block.bounds, translation,
                                         max_points=max_points, occupied=occupied_aabbs)
            if pill is not None and not any(oriented_overlap_area(oriented_from_aabb(pill[1]), placed) > 0
                                            for placed in occupied):
                pill_layers.append(pill)
                occupied.append(oriented_from_aabb(pill[1]))
            continue

        if rotated:
            halign = "left" if is_multiline else "center"
            draw_obox = block_obox
            rendered = _render_oriented_layer(translation, draw_obox, block_color,
                                              max_points=max_points, line_spacing=orig_spacing,
                                              valign=valign, halign=halign, img_shape=img_shape)
            if rendered is None:
                expanded_obox = _expanded_oriented_bounds(pixels, index, blocks, occupied, block_bg)
                if expanded_obox is not None:
                    rendered = _render_oriented_layer(translation, expanded_obox, block_color,
                                                      max_points=max_points, line_spacing=orig_spacing,
                                                      valign=valign, halign=halign, img_shape=img_shape)
                    if rendered is not None:
                        draw_obox = expanded_obox
            if rendered is None:
                pill = _render_pill_fallback(pixels, block.bounds, translation,
                                             max_points=max_points, occupied=occupied_aabbs)
                if pill is not None and not any(oriented_overlap_area(oriented_from_aabb(pill[1]), placed) > 0
                                                for placed in occupied):
                    pill_layers.append(pill)
                    occupied.append(oriented_from_aabb(pill[1]))
                continue
            layer, paste_bounds = rendered
            layers.append((layer, paste_bounds))
            occupied.append(draw_obox)
        else:
            left, top, right, bottom = block.bounds
            draw_bounds = block.bounds
            layer = render_block(translation, (right - left, bottom - top), block_color,
                                 max_points=max_points, line_spacing=orig_spacing, valign=valign)
            if layer is None:
                expanded = _expanded_bounds(pixels, index, blocks, block_bg)
                if expanded is not None and not any(oriented_overlap_area(oriented_from_aabb(expanded), placed) > 0
                                                    for placed in occupied):
                    e_left, e_top, e_right, e_bottom = expanded
                    layer = render_block(translation, (e_right - e_left, e_bottom - e_top), block_color,
                                         max_points=max_points, line_spacing=orig_spacing, valign=valign)
                    if layer is not None:
                        draw_bounds = expanded
            if layer is None:
                pill = _render_pill_fallback(pixels, block.bounds, translation,
                                             max_points=max_points, occupied=occupied_aabbs)
                if pill is not None and not any(oriented_overlap_area(oriented_from_aabb(pill[1]), placed) > 0
                                                for placed in occupied):
                    pill_layers.append(pill)
                    occupied.append(oriented_from_aabb(pill[1]))
                continue
            layers.append((layer, draw_bounds))
            occupied.append(oriented_from_aabb(draw_bounds))
            protect_block_rules(pixels, block.bounds, structure)

        for item in words:
            rx0, ry0, rx1, ry1 = item.region
            structure[ry0:ry1, rx0:rx1] |= item.protected
            if item.noise <= FLAT_BG_NOISE:
                solid_fills.append((item.region, item.mask, item.background))
            else:
                inpaint_mask[ry0:ry1, rx0:rx1] |= item.mask
                inpaint_words.append(item)

    if not layers and not pill_layers:
        return image.copy()

    # 1. Flat-background words: direct pixel fill (zero blur, zero halo bleeding).
    for (rx0, ry0, rx1, ry1), word_m, bg in solid_fills:
        fill_pixels = (word_m != 0) & (structure[ry0:ry1, rx0:rx1] == 0)
        repaired[ry0:ry1, rx0:rx1][fill_pixels] = bg

    # 2. Textured/gradient-background words: per-cluster localized inpainting with adaptive radius.
    inpaint_mask[structure != 0] = 0
    if inpaint_words and inpaint_mask.any():
        for (x0, y0, x1, y1), heights in _inpaint_clusters(inpaint_words, img_shape):
            sub_inpaint = inpaint_mask[y0:y1, x0:x1]
            if not sub_inpaint.any():
                continue
            radius = max(INPAINT_RADIUS, min(7, int(np.median(heights)) // 6))
            sub_structure = structure[y0:y1, x0:x1]
            sub_img = repaired[y0:y1, x0:x1]
            sub_mask = sub_inpaint | sub_structure
            sub_repaired = cv2.inpaint(sub_img, sub_mask, radius, cv2.INPAINT_TELEA)
            if sub_structure.any():
                sub_repaired[sub_structure != 0] = pixels[y0:y1, x0:x1][sub_structure != 0]
            repaired[y0:y1, x0:x1] = sub_repaired

    result = Image.fromarray(repaired)
    for layer, (left, top, right, bottom) in layers:
        alpha = np.asarray(layer.getchannel("A")).copy()
        alpha[structure[top:bottom, left:right] != 0] = 0
        result.paste(layer, (left, top), Image.fromarray(alpha))
    for pill, (left, top, _, _) in pill_layers:
        result.paste(pill, (left, top), pill)
    return result
