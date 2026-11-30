"""Replace recognized glyphs while retaining the original screenshot."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


Box = tuple[int, int, int, int]
INPAINT_RADIUS = 3


@dataclass(frozen=True)
class TextBlock:
    text: str
    bounds: Box
    words: tuple[Box, ...]


@lru_cache(maxsize=48)
def image_font(size):
    fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for name in ("msyh.ttc", "segoeui.ttf"):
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


def protect_block_rules(pixels, bounds, structure):
    left, top, right, bottom = bounds
    length = max(16, 3 * (bottom - top) // 2)
    height, width = structure.shape
    area = np.s_[max(0, top - INPAINT_RADIUS):min(height, bottom + INPAINT_RADIUS),
                 max(0, left - INPAINT_RADIUS):min(width, right + INPAINT_RADIUS)]
    region = pixels[area].astype(np.int16)
    if length > region.shape[1]:
        return
    background = np.median(region.reshape(-1, 3), axis=0)
    foreground = (np.max(np.abs(region - background), axis=2) >= 24).astype(np.uint8)
    strokes = horizontal_strokes(foreground, length)
    # A single row of joined-up serifs can look like a rule. Require neighboring
    # rows for broken strokes and still accept solid one-pixel rules.
    adjacent = np.zeros_like(strokes)
    adjacent[1:] |= strokes[:-1]
    adjacent[:-1] |= strokes[1:]
    kernel_width = length if length % 2 else length + 1
    solid = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, np.ones((1, kernel_width), np.uint8),
                             borderType=cv2.BORDER_CONSTANT, borderValue=0)
    structure[area] |= (strokes & adjacent) | solid


def find_underline(pixels, bounds):
    left, top, right, bottom = bounds
    height = bottom - top
    tolerance = max(2, height // 4)
    min_length = max(7, height, (right - left) * 3 // 4)
    x0 = max(0, left - tolerance - 2)
    x1 = min(pixels.shape[1], right + tolerance + 2)
    y0 = max(top, bottom - max(2, height // 3))
    y1 = min(pixels.shape[0], bottom + tolerance + 1)
    if x1 - x0 < min_length:
        return None

    patch = pixels[y0:y1, x0:x1].astype(np.int16)
    background = np.median(pixels[top:y1, x0:x1].reshape(-1, 3), axis=0)
    foreground = (np.max(np.abs(patch - background), axis=2) >= 16).astype(np.uint8)
    strokes = horizontal_strokes(foreground, min_length)
    _, _, components, _ = cv2.connectedComponentsWithStats(strokes, connectivity=8)
    candidates = []
    for x, y, width, thickness, _ in components[1:]:
        start, end = x0 + int(x), x0 + int(x + width)
        # Separators usually extend past the endpoints of the text they sit near.
        if abs(start - left) > tolerance or abs(end - right) > tolerance:
            continue
        if thickness > max(2, height // 5):
            continue
        line_top = y0 + int(y)
        line_bottom = line_top + int(thickness)
        line = pixels[line_top:line_bottom, start:end]
        color = tuple(int(channel) for channel in np.median(line.reshape(-1, 3), axis=0))
        alignment = abs(start - left) + abs(end - right)
        candidates.append((alignment, abs(line_top - bottom), (start, line_top, end, line_bottom), color))
    if candidates:
        _, _, box, color = min(candidates)
        return box, color
    return None


def word_mask(pixels, bounds):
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

    # A straight stroke continuing outside both sides of a word can be a table rule.
    protected = np.zeros_like(high_contrast)
    if x and right > x1:
        protected |= horizontal_strokes(high_contrast, w + 2)
    if y and bottom > y1:
        protected |= cv2.morphologyEx(high_contrast, cv2.MORPH_OPEN,
                                     np.ones((h + 2, 1), np.uint8),
                                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
    border &= protected == 0
    if w >= 12:
        # An underline can end near the last letter and still cover the sampling rows.
        rules = horizontal_strokes(high_contrast, w * 9 // 10)
        border[:y] &= rules[:y] == 0
        border[y + h:] &= rules[y + h:] == 0
    edge = patch[border]
    if not edge.size:
        return None
    background = np.median(edge, axis=0)
    noise = np.percentile(np.max(np.abs(edge - background), axis=1), 75)
    if noise > 55:
        return None
    distance = np.max(np.abs(patch - background), axis=2)
    foreground = distance >= max(12, noise + 8)
    ink = (foreground[inside] != 0) & (protected[inside] == 0)
    if not ink.any():
        return None
    contrasts = distance[inside][ink]
    ink_pixels = patch[inside][ink][contrasts >= np.percentile(contrasts, 60)]
    color = tuple(int(round(channel)) for channel in np.median(ink_pixels, axis=0))
    mask = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8))
    return mask & (protected[inside] == 0), protected[inside], color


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
            end = split if split > 0 else end
            lines.append(remaining[:end].rstrip())
            remaining = remaining[end:].lstrip()
        if remaining:
            return None
    return lines


def draw_underlined(layer, lines, font, color, spacing, underline):
    draw = ImageDraw.Draw(layer)
    thickness, line_color = underline
    gap = 1
    boxes = [draw.textbbox((0, 0), line, font=font) for line in lines]
    total_height = sum(y1 - y0 + gap + thickness for _, y0, _, y1 in boxes) + spacing * (len(lines) - 1)
    if total_height > layer.height or any(x1 - x0 > layer.width for x0, _, x1, _ in boxes):
        return False

    y = (layer.height - total_height) // 2
    for line, (x0, y0, _, y1) in zip(lines, boxes):
        height = y1 - y0
        draw.text((-x0, y - y0), line, fill=(*color, 255), font=font)
        ink = layer.crop((0, y, layer.width, y + height)).getbbox()
        if ink:
            left, _, right, bottom = ink
            rule_top = y + bottom + gap
            draw.rectangle((left, rule_top, right - 1, rule_top + thickness - 1), fill=(*line_color, 255))
        y += height + gap + thickness + spacing
    return True


def render_block(text, size, color, underline=None):
    width, height = size
    layer = Image.new("RGBA", size)
    draw = ImageDraw.Draw(layer)
    smallest = min(7, max(1, height // 2))
    largest = min(height + 2, 120)
    for points in range(largest, smallest - 1, -1):
        font = image_font(points)
        spacing = max(1, points // 8)
        lines = wrap_text(text, font, width, max(1, height // max(1, points - spacing)))
        if not lines:
            continue
        if underline is not None:
            if draw_underlined(layer, lines, font, color, spacing, underline):
                return layer
            continue
        layout = "\n".join(lines)
        x0, y0, x1, y1 = draw.multiline_textbbox((0, 0), layout, font=font, spacing=spacing)
        if x1 - x0 <= width and y1 - y0 <= height:
            draw.multiline_text((-x0, (height - (y1 - y0)) // 2 - y0), layout,
                                fill=(*color, 255), font=font, spacing=spacing)
            return layer
    return None


def compose_translation(image, blocks, translations):
    pixels = np.asarray(image.convert("RGB"))
    mask = np.zeros(pixels.shape[:2], np.uint8)
    structure = np.zeros_like(mask)
    layers = []
    underlines = []
    for block, translation in zip(blocks, translations, strict=True):
        if translation == block.text:
            continue
        words = [word_mask(pixels, bounds) for bounds in block.words]
        if any(word is None for word in words):
            continue
        color = tuple(int(channel) for channel in np.median([word[2] for word in words], axis=0))
        left, top, right, bottom = block.bounds
        underline = find_underline(pixels, block.bounds)
        style = None
        if underline is not None:
            line_bounds, line_color = underline
            bottom = max(bottom, line_bounds[3])
            style = (line_bounds[3] - line_bounds[1], line_color)
        layer = render_block(translation, (right - left, bottom - top), color, style)
        if layer is None:
            continue
        layers.append((layer, (left, top, right, bottom)))
        if underline is not None:
            underlines.append(line_bounds)
        protect_block_rules(pixels, block.bounds, structure)
        for (x0, y0, x1, y1), (ink, protected, _) in zip(block.words, words):
            mask[y0:y1, x0:x1] |= ink
            structure[y0:y1, x0:x1] |= protected
    if not layers:
        return image.copy()

    for left, top, right, bottom in underlines:
        # A detected underline can also be present in the rule protection mask.
        mask[top:bottom, left:right] = 1
        structure[top:bottom, left:right] = 0
    mask[structure != 0] = 0
    # Hide the rules from inpainting so their color does not bleed into erased text.
    repaired = cv2.inpaint(pixels, mask | structure, INPAINT_RADIUS, cv2.INPAINT_TELEA)
    repaired[structure != 0] = pixels[structure != 0]
    result = Image.fromarray(repaired)
    for layer, (left, top, right, bottom) in layers:
        alpha = np.asarray(layer.getchannel("A")).copy()
        alpha[structure[top:bottom, left:right] != 0] = 0
        result.paste(layer, (left, top), Image.fromarray(alpha))
    return result
