"""Replace recognized glyphs while retaining the original screenshot."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import os
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont


Box = tuple[int, int, int, int]
INPAINT_RADIUS = 3
FLAT_BG_NOISE = 6.0
BULLET_START = re.compile(r"^\s*(?:[-•·▪▫◦*+]\s*|\(?\d+[.)、]\s*|\(?[a-zA-Z][.)]\s+)")
CJK_CHAR = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]")
NO_LINE_START = frozenset("，。、；：！？）》】”’,.!?;:)]}")


@dataclass(frozen=True)
class TextBlock:
    text: str
    bounds: Box
    words: tuple[Box, ...]


@dataclass(frozen=True)
class _WordAnalysis:
    bounds: Box
    region: Box
    mask: np.ndarray
    protected: np.ndarray
    color: tuple[int, int, int]
    background: tuple[int, int, int]
    noise: float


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


def _join_block_texts(first, second):
    left = first.rstrip()
    right = second.lstrip()
    if not left or not right:
        return left or right
    if left.endswith("-") and len(left) >= 2 and left[-2].isalpha() and right[0].isalpha():
        return left[:-1] + right
    if CJK_CHAR.match(left[-1]) and CJK_CHAR.match(right[0]):
        return left + right
    return f"{left} {right}"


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


def _merge_same_row(blocks, pixels=None):
    """Join horizontally adjacent fragments on the same line (e.g. from split or recovered OCR)."""
    ordered = sorted(blocks, key=lambda b: ((b.bounds[1] + b.bounds[3]) // 2, b.bounds[0]))
    merged = []
    merged_colors = []
    for block in ordered:
        b_left, b_top, b_right, b_bottom = block.bounds
        b_height = b_bottom - b_top
        b_color = _block_ink_color(pixels, block) if pixels is not None else None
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
                text = _join_block_texts(existing.text, block.text)
                words = existing.words + block.words
            else:
                text = _join_block_texts(block.text, existing.text)
                words = block.words + existing.words
            merged[best_index] = TextBlock(text, _union_box(existing.bounds, block.bounds), words)
            if merged_colors[best_index] is None:
                merged_colors[best_index] = b_color
    return sorted(merged, key=lambda b: (b.bounds[1], b.bounds[0]))


def _rebuild_block(lines):
    ordered = sorted(lines, key=lambda item: (item.bounds[1], item.bounds[0]))
    text = ordered[0].text
    bounds = ordered[0].bounds
    words = list(ordered[0].words)
    for item in ordered[1:]:
        text = _join_block_texts(text, item.text)
        bounds = _union_box(bounds, item.bounds)
        words.extend(item.words)
    return TextBlock(text, bounds, tuple(words))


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


def merge_paragraphs(blocks, pixels=None):
    """Merge consecutive aligned lines belonging to the same paragraph into one TextBlock."""
    if len(blocks) <= 1:
        return list(blocks)

    rows = _merge_same_row(blocks, pixels=pixels)
    colors = ([_block_ink_color(pixels, block) for block in rows]
              if pixels is not None else [None] * len(rows))
    groups = []
    group_colors = []
    for block, color in zip(rows, colors):
        b_left, b_top, b_right, b_bottom = block.bounds
        b_width = b_right - b_left
        b_height = b_bottom - b_top
        merged_index = None

        if not BULLET_START.match(block.text):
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
                first_line_indent = (len(prev_lines) == 1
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
                if (last_text.endswith((".", "。", "!", "！", "?", "？"))
                        and p_right < group_max_right - max(56, 3 * p_height)):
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


def _render_at_size(text, size, color, points, *, line_spacing=None, valign="center"):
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
        offset_y = -y0 if valign == "top" else (height - (y1 - y0)) // 2 - y0
        draw.multiline_text((-x0, offset_y), layout, fill=(*color, 255), font=font, spacing=spacing)
        return layer
    return None


def render_block(text, size, color, *, max_points=None, line_spacing=None, valign="center"):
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
        layer = _render_at_size(text, size, color, mid, line_spacing=spacing, valign=valign)
        if layer is None and spacing is not None:
            layer = _render_at_size(text, size, color, mid, line_spacing=None, valign=valign)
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


def _render_pill_fallback(pixels, bounds, text, *, max_points=None):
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

    pad_x, pad_y = 6, 3
    box_w = max(right - left, min(img_w - left, max(120, (right - left) * 2)))
    box_h = max(bottom - top, min(img_h - top, max(24, (bottom - top) + 12)))
    inner_w = max(1, box_w - 2 * pad_x)
    inner_h = max(1, box_h - 2 * pad_y)
    text_layer = render_block(text, (inner_w, inner_h), ink, max_points=max_points)
    if text_layer is None:
        box_w = max(1, img_w - left)
        box_h = max(1, min(img_h - top, max(box_h * 2, 48)))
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
    pill_w = min(img_w - left, max(right - left, content_w + 2 * pad_x))
    pill_h = min(img_h - top, max(bottom - top, content_h + 2 * pad_y))
    pill = Image.new("RGBA", (pill_w, pill_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(pill)
    radius = min(6, pill_h // 3, pill_w // 3)
    draw.rounded_rectangle((0, 0, pill_w - 1, pill_h - 1), radius=radius, fill=fill, outline=outline, width=1)
    cropped = text_layer.crop(alpha_box)
    offset_x = (pill_w - cropped.width) // 2
    offset_y = (pill_h - cropped.height) // 2
    pill.alpha_composite(cropped, (offset_x, offset_y))
    return pill, (left, top, left + pill_w, top + pill_h)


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


def compose_translation(image, blocks, translations):
    pixels = np.asarray(image.convert("RGB"))
    repaired = pixels.copy()
    inpaint_mask = np.zeros(pixels.shape[:2], np.uint8)
    structure = np.zeros_like(inpaint_mask)
    solid_fills = []
    layers = []
    pill_layers = []
    occupied = []
    inpaint_heights = []

    for index, (block, translation) in enumerate(zip(blocks, translations, strict=True)):
        if translation == block.text:
            continue
        if any(_boxes_overlap(block.bounds, placed) for placed in occupied):
            continue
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
            words = []

        line_h, is_multiline, orig_spacing = _original_layout_metrics(block)
        max_points = max(8, round(line_h * 1.15))
        valign = "top" if is_multiline else "center"

        if not words:
            pill = _render_pill_fallback(pixels, block.bounds, translation, max_points=max_points)
            if pill is not None and not any(_boxes_overlap(pill[1], placed) for placed in occupied):
                pill_layers.append(pill)
                occupied.append(pill[1])
            continue

        left, top, right, bottom = block.bounds
        draw_bounds = block.bounds
        layer = render_block(translation, (right - left, bottom - top), block_color,
                             max_points=max_points, line_spacing=orig_spacing, valign=valign)
        if layer is None:
            expanded = _expanded_bounds(pixels, index, blocks, block_bg)
            if expanded is not None and not any(_boxes_overlap(expanded, placed) for placed in occupied):
                e_left, e_top, e_right, e_bottom = expanded
                layer = render_block(translation, (e_right - e_left, e_bottom - e_top), block_color,
                                     max_points=max_points, line_spacing=orig_spacing, valign=valign)
                if layer is not None:
                    draw_bounds = expanded
        if layer is None:
            pill = _render_pill_fallback(pixels, block.bounds, translation, max_points=max_points)
            if pill is not None and not any(_boxes_overlap(pill[1], placed) for placed in occupied):
                pill_layers.append(pill)
                occupied.append(pill[1])
            continue

        layers.append((layer, draw_bounds))
        occupied.append(draw_bounds)
        protect_block_rules(pixels, block.bounds, structure)
        for item in words:
            rx0, ry0, rx1, ry1 = item.region
            structure[ry0:ry1, rx0:rx1] |= item.protected
            if item.noise <= FLAT_BG_NOISE:
                solid_fills.append((item.region, item.mask, item.background))
            else:
                inpaint_mask[ry0:ry1, rx0:rx1] |= item.mask
                inpaint_heights.append(item.bounds[3] - item.bounds[1])

    if not layers and not pill_layers:
        return image.copy()

    # 1. Flat-background words: direct pixel fill (zero blur, zero halo bleeding).
    for (rx0, ry0, rx1, ry1), word_m, bg in solid_fills:
        fill_pixels = (word_m != 0) & (structure[ry0:ry1, rx0:rx1] == 0)
        repaired[ry0:ry1, rx0:rx1][fill_pixels] = bg

    # 2. Textured/gradient-background words: localized inpainting with adaptive radius.
    inpaint_mask[structure != 0] = 0
    if inpaint_mask.any():
        ys, xs = np.nonzero(inpaint_mask)
        radius = (max(INPAINT_RADIUS, min(7, int(np.median(inpaint_heights)) // 6))
                  if inpaint_heights else INPAINT_RADIUS)
        pad = max(12, radius * 4)
        y0, y1 = max(0, int(ys.min()) - pad), min(pixels.shape[0], int(ys.max()) + pad + 1)
        x0, x1 = max(0, int(xs.min()) - pad), min(pixels.shape[1], int(xs.max()) + pad + 1)
        sub_img = repaired[y0:y1, x0:x1]
        sub_mask = (inpaint_mask[y0:y1, x0:x1] | structure[y0:y1, x0:x1])
        sub_repaired = cv2.inpaint(sub_img, sub_mask, radius, cv2.INPAINT_TELEA)
        repaired[y0:y1, x0:x1] = sub_repaired
        repaired[structure != 0] = pixels[structure != 0]

    result = Image.fromarray(repaired)
    for layer, (left, top, right, bottom) in layers:
        alpha = np.asarray(layer.getchannel("A")).copy()
        alpha[structure[top:bottom, left:right] != 0] = 0
        result.paste(layer, (left, top), Image.fromarray(alpha))
    for pill, (left, top, _, _) in pill_layers:
        result.paste(pill, (left, top), pill)
    return result
