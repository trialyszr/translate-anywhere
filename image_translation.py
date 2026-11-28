"""Replace recognized glyphs while retaining the original screenshot."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


Box = tuple[int, int, int, int]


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


def word_mask(pixels, bounds):
    x0, y0, x1, y1 = bounds
    height, width = pixels.shape[:2]
    left, top = max(0, x0 - 2), max(0, y0 - 2)
    right, bottom = min(width, x1 + 2), min(height, y1 + 2)
    patch = pixels[top:bottom, left:right].astype(np.int16)
    x, y = x0 - left, y0 - top
    w, h = x1 - x0, y1 - y0
    edge = np.concatenate((patch[:y].reshape(-1, 3), patch[y + h:].reshape(-1, 3),
                           patch[y:y + h, :x].reshape(-1, 3),
                           patch[y:y + h, x + w:].reshape(-1, 3)))
    if not edge.size:
        return None
    background = np.median(edge, axis=0)
    noise = np.percentile(np.max(np.abs(edge - background), axis=1), 75)
    if noise > 55:
        return None
    distance = np.max(np.abs(patch - background), axis=2)
    foreground = (distance >= max(12, noise + 8)).astype(np.uint8)

    # A straight stroke continuing outside both sides of a word can be a table rule.
    protected = np.zeros_like(foreground)
    if x and right > x1:
        protected |= cv2.morphologyEx(foreground, cv2.MORPH_OPEN,
                                     np.ones((1, w + 2), np.uint8),
                                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
    if y and bottom > y1:
        protected |= cv2.morphologyEx(foreground, cv2.MORPH_OPEN,
                                     np.ones((h + 2, 1), np.uint8),
                                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
    inside = np.s_[y:y + h, x:x + w]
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


def render_block(text, size, color):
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
    for block, translation in zip(blocks, translations, strict=True):
        if translation == block.text:
            continue
        words = [word_mask(pixels, bounds) for bounds in block.words]
        if any(word is None for word in words):
            continue
        color = tuple(int(channel) for channel in np.median([word[2] for word in words], axis=0))
        left, top, right, bottom = block.bounds
        layer = render_block(translation, (right - left, bottom - top), color)
        if layer is None:
            continue
        layers.append((layer, block.bounds))
        for (x0, y0, x1, y1), (ink, protected, _) in zip(block.words, words):
            mask[y0:y1, x0:x1] |= ink
            structure[y0:y1, x0:x1] |= protected
    if not layers:
        return image.copy()

    mask[structure != 0] = 0
    repaired = cv2.inpaint(pixels, mask, 3, cv2.INPAINT_TELEA)
    result = Image.fromarray(repaired)
    for layer, (left, top, right, bottom) in layers:
        alpha = np.asarray(layer.getchannel("A")).copy()
        alpha[structure[top:bottom, left:right] != 0] = 0
        result.paste(layer, (left, top), Image.fromarray(alpha))
    return result
