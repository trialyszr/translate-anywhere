"""Read words and selections without changing the target application."""

import asyncio
from dataclasses import dataclass
from functools import partial
from math import ceil, floor
import os
import unicodedata

import numpy as np
from PIL import Image, ImageGrab
import uiautomation as automation
from comtypes import COMError
from winrt.windows.globalization import Language
from winrt.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap
from winrt.windows.media.ocr import OcrEngine

from clipboard import ClipboardError, copy_selection
from image_translation import TextBlock, merge_paragraphs
from translator import TEXT_LIMIT
from windows import (classic_edit_selection, control_at, foreground_window, is_window, monitor_rect,
                     password_edit_at, root_window, window_at, window_process)


class CaptureError(Exception):
    pass


class PasswordField(Exception):
    pass


@dataclass(frozen=True)
class Target:
    point: tuple[int, int]
    window: int
    start: tuple[int, int] | None = None


@dataclass(frozen=True)
class Selection:
    target: Target
    text: str
    uses_clipboard: bool = False


def ocr_languages():
    return [language.language_tag for language in OcrEngine.available_recognizer_languages]


def clean_word(value):
    value = value.strip()
    while value and unicodedata.category(value[0]).startswith(("P", "S")):
        value = value[1:]
    while value and unicodedata.category(value[-1]).startswith(("P", "S")):
        value = value[:-1]
    return value if 0 < len(value) <= 80 and not any(c.isspace() for c in value) else ""


def ancestors(control):
    for _ in range(16):
        if not control or control.ProcessId == os.getpid():
            break
        if control.IsPassword:
            raise PasswordField
        yield control
        control = control.GetParentControl()


def contains(rect, point, margin=0):
    x, y = point
    return rect.left - margin <= x <= rect.right + margin and rect.top - margin <= y <= rect.bottom + margin


def nearby(rect, start, end, margin=12):
    return (
        rect.left <= max(start[0], end[0]) + margin
        and rect.right >= min(start[0], end[0]) - margin
        and rect.top <= max(start[1], end[1]) + margin
        and rect.bottom >= min(start[1], end[1]) - margin
    )


def accessible_word(controls, point):
    for control in controls:
        pattern = control.GetPattern(automation.PatternId.TextPattern)
        if pattern is None:
            continue
        word_range = pattern.RangeFromPoint(*point)
        if word_range is None:
            continue
        word_range.ExpandToEnclosingUnit(automation.TextUnit.Word, waitTime=0)
        if any(contains(rect, point, 2) for rect in word_range.GetBoundingRectangles()):
            word = clean_word(word_range.GetText(81))
            if word:
                return word

    if controls:
        leaf = controls[0]
        if leaf.ControlType == automation.ControlType.TextControl and contains(leaf.BoundingRectangle, point):
            return clean_word(leaf.Name)
    return ""


def text_pattern_selection(pattern, target=None):
    selections = []
    for text_range in pattern.GetSelection():
        text = text_range.GetText(TEXT_LIMIT + 1).strip()
        if text and (target is None or any(nearby(rect, target.start, target.point)
                                           for rect in text_range.GetBoundingRectangles())):
            selections.append(text)
    return "\n".join(selections)


def selection_provider(controls, target=None):
    for control in controls:
        try:
            pattern = control.GetPattern(automation.PatternId.TextPattern)
            if pattern is not None:
                text = text_pattern_selection(pattern, target)
                if text:
                    return text, partial(text_pattern_selection, pattern)
        except COMError:
            # One provider disappearing should not prevent another from reading the selection.
            continue
    return None


def find_selection(target):
    if target.start is not None:
        controls = []
        for point in dict.fromkeys((target.point, target.start)):
            if window_at(point) == target.window:
                try:
                    controls.extend(ancestors(automation.ControlFromPoint(*point)))
                except COMError:
                    continue
        result = selection_provider(controls, target)
        if result is not None:
            return result
        hwnd = control_at(target.point)
        if hwnd and hwnd == control_at(target.start) and root_window(hwnd) == target.window:
            read = partial(classic_edit_selection, hwnd, TEXT_LIMIT)
            text = read()
            if text:
                return text, read

    focused = list(ancestors(automation.GetFocusedControl()))
    source_process = window_process(target.window)
    if not any(root_window(control.NativeWindowHandle) == target.window or
               control.ProcessId == source_process for control in focused):
        return None
    result = selection_provider(focused)
    if result is not None:
        return result
    for control in focused:
        hwnd = control.NativeWindowHandle
        if hwnd and root_window(hwnd) == target.window:
            read = partial(classic_edit_selection, hwnd, TEXT_LIMIT)
            text = read()
            if text:
                return text, read
    return None


class SelectionReader:
    """Keep the source provider on the background thread that created it."""

    context = automation.UIAutomationInitializerInThread

    def __init__(self):
        self.target = None
        self.read_source = None

    def update(self, target, allow_copy, recheck_clipboard, clipboard_window, is_current):
        if target is not None and foreground_window() != target.window:
            target = None
        if target is not None:
            try:
                if target.start is not None and any(password_edit_at(point) for point in (target.start, target.point)):
                    raise PasswordField
                result = find_selection(target)
                if result is not None and is_current() and foreground_window() == target.window:
                    text, self.read_source = result
                    self.target = target
                    return Selection(target, text)
            except PasswordField:
                allow_copy = recheck_clipboard = False
            except COMError:
                pass

        clipboard_source = (self.target is not None and self.read_source is None
                            and target is not None and self.target.window == target.window)
        if target is not None and (allow_copy or (clipboard_source and recheck_clipboard)):
            try:
                text = copy_selection(target.window, clipboard_window, is_current, TEXT_LIMIT)
            except ClipboardError as error:
                raise CaptureError(str(error)) from error
            if text and is_current():
                self.target = target
                self.read_source = None
                return Selection(target, text, uses_clipboard=True)
            if text == "" and clipboard_source:
                return self.read_existing(is_current, clipboard_empty=True)

        return self.read_existing(is_current)

    def read_existing(self, is_current, *, clipboard_empty=False):
        target = self.target
        if target is None or not is_current():
            return None
        if clipboard_empty or not is_window(target.window):
            text = ""
        elif self.read_source is None:
            return None
        else:
            try:
                text = self.read_source()
            except COMError as error:
                # The provider can disappear when its document or control is replaced.
                text = "" if error.hresult & 0xFFFFFFFF == 0x80040201 else None
        if text is None or not is_current():
            return None
        if not text:
            self.target = self.read_source = None
        return Selection(target, text)

    def read_once(self, target, clipboard_window, is_current, *, wait_keys=()):
        """Read the current foreground selection on demand and track it for dismissal."""
        if target is None or foreground_window() != target.window or not is_current():
            return None
        try:
            if password_edit_at(target.point):
                return None
            result = find_selection(target)
            if result is not None and is_current() and foreground_window() == target.window:
                text, self.read_source = result
                self.target = target
                return Selection(target, text)
        except PasswordField:
            return None
        except COMError:
            pass
        if not is_current() or foreground_window() != target.window:
            return None
        try:
            text = copy_selection(target.window, clipboard_window, is_current, TEXT_LIMIT,
                                  wait_for_release=1.0, wait_keys=wait_keys)
        except ClipboardError as error:
            raise CaptureError(str(error)) from error
        if text and is_current():
            self.target = target
            self.read_source = None
            return Selection(target, text, uses_clipboard=True)
        return None

    def check_active(self, target, recheck_clipboard, clipboard_window, is_current):
        """Check whether the currently tracked selection still exists."""
        if self.target is None or not is_current():
            return None
        if self.read_source is not None:
            return self.read_existing(is_current)
        if not is_window(self.target.window):
            return self.read_existing(is_current, clipboard_empty=True)
        if (recheck_clipboard and target is not None
                and target.window == self.target.window
                and foreground_window() == target.window):
            try:
                text = copy_selection(target.window, clipboard_window, is_current, TEXT_LIMIT)
            except ClipboardError as error:
                raise CaptureError(str(error)) from error
            if text == "":
                return self.read_existing(is_current, clipboard_empty=True)
        return None


def create_ocr_engine(language):
    engine = OcrEngine.try_create_from_language(Language(language)) if language else (
        OcrEngine.try_create_from_user_profile_languages()
    )
    if not engine:
        raise CaptureError("请安装 Windows OCR 语言包，或在设置中选择已安装的语言。")
    return engine


async def recognize(image, language, engine=None):
    if engine is None:
        engine = create_ocr_engine(language)
    with SoftwareBitmap.create_copy_from_buffer(image.tobytes(), BitmapPixelFormat.GRAY8, *image.size) as bitmap:
        return await engine.recognize_async(bitmap)


async def recognize_at(image, point, language):
    result = await recognize(image, language)
    x, y = point
    for line in result.lines:
        for word in line.words:
            rect = word.bounding_rect
            if rect.x <= x <= rect.x + rect.width and rect.y <= y <= rect.y + rect.height:
                return clean_word(word.text)
    return ""


def screen_word(point, language):
    x, y = point
    left, top, right, bottom = monitor_rect(point)
    crop = max(left, x - 325), max(top, y - 88), min(right, x + 325), min(bottom, y + 88)
    # Upscale small desktop fonts before passing the crop to OCR.
    image = ImageGrab.grab(bbox=crop, all_screens=True).convert("L")
    image = image.resize((image.width * 2, image.height * 2))
    return asyncio.run(recognize_at(image, ((x - crop[0]) * 2, (y - crop[1]) * 2), language))


async def screenshot_ocr(image, language, top=0, left=0, engine=None):
    maximum = OcrEngine.max_image_dimension
    scale = min(2.0, maximum / max(image.size))
    size = tuple(max(1, round(side * scale)) for side in image.size)
    grayscale = image.resize(size, Image.Resampling.LANCZOS) if size != image.size else image
    result = await recognize(grayscale, language, engine=engine)
    scale_x, scale_y = image.width / size[0], image.height / size[1]
    blocks = []
    for line in result.lines:
        groups = []
        for word in line.words:
            rect = word.bounding_rect
            box = (left + max(0, floor(rect.x * scale_x)), top + max(0, floor(rect.y * scale_y)),
                   left + min(image.width, ceil((rect.x + rect.width) * scale_x)),
                   top + min(image.height, ceil((rect.y + rect.height) * scale_y)))
            if not word.text.strip() or box[0] >= box[2] or box[1] >= box[3]:
                continue
            if not groups:
                groups.append([])
            if groups[-1]:
                previous = groups[-1][-1][1]
                gap = max(box[0] - previous[2], previous[0] - box[2])
                # OCR can combine distant labels on the same row into one line.
                if gap > 1.8 * max(box[3] - box[1], previous[3] - previous[1]):
                    groups.append([])
            groups[-1].append((word.text, box))
        for group in groups:
            words = tuple(box for _, box in group)
            bounds = (min(box[0] for box in words), min(box[1] for box in words),
                      max(box[2] for box in words), max(box[3] for box in words))
            text = line.text.strip() if len(groups) == 1 else " ".join(word for word, _ in group)
            if text:
                blocks.append(TextBlock(text, bounds, words))
    return blocks


def unrecovered_bands(image, blocks):
    # Horizontal contrast picks up letter strokes without treating a horizontal rule as a line of text.
    pixels = np.asarray(image, dtype=np.int16)
    edges = np.abs(np.diff(pixels, axis=1)) >= 30
    for block in blocks:
        left, top, right, bottom = block.bounds
        edges[max(0, top - 2):bottom + 2, max(0, left - 2):right + 2] = False
    rows = np.flatnonzero(edges.sum(axis=1) >= 4)
    if not rows.size:
        return
    for band in np.split(rows, np.flatnonzero(np.diff(rows) > 4) + 1):
        top, bottom = int(band[0]), int(band[-1]) + 1
        height = bottom - top
        if not (6 <= height <= max(96, image.height // 4)):
            continue
        band_edges = edges[top:bottom]
        edge_count = int(band_edges.sum())
        if edge_count < max(16, 2 * height):
            continue
        cols = np.flatnonzero(band_edges.any(axis=0))
        if not cols.size:
            continue
        col_left, col_right = int(cols[0]), int(cols[-1]) + 2
        span_width = max(1, col_right - col_left)
        # Skip extremely dense photo/icon noise blocks.
        if edge_count / (height * span_width) > 0.55 and span_width <= 48:
            continue
        yield col_left, top, min(image.width, col_right), bottom


def overlaps(first, second):
    return (first[0] < second[2] and second[0] < first[2]
            and first[1] < second[3] and second[1] < first[3])


async def recognize_screenshot(image, language):
    engine = create_ocr_engine(language)
    blocks = await screenshot_ocr(image, language, engine=engine)
    # Limit the extra OCR on dense screenshots or busy backgrounds.
    for col_left, top, col_right, bottom in list(unrecovered_bands(image, blocks))[:24]:
        pad_y = max(4, (bottom - top) // 4)
        pad_x = max(8, (bottom - top) // 2)
        x_start, x_end = max(0, col_left - pad_x), min(image.width, col_right + pad_x)
        y_start, y_end = max(0, top - pad_y), min(image.height, bottom + pad_y)
        for block in blocks:
            b_left, b_top, b_right, b_bottom = block.bounds
            if b_left < x_end and x_start < b_right:
                if b_bottom <= top:
                    y_start = max(y_start, b_bottom)
                elif b_top >= bottom:
                    y_end = min(y_end, b_top)
        if x_end - x_start < 4 or y_end - y_start < 4:
            continue
        crop = image.crop((x_start, y_start, x_end, y_end))
        candidates = await screenshot_ocr(crop, language, top=y_start, left=x_start, engine=engine)
        for candidate in candidates:
            center_y = (candidate.bounds[1] + candidate.bounds[3]) // 2
            if (top <= center_y < bottom and any(char.isalnum() for char in candidate.text)
                    and not any(overlaps(candidate.bounds, block.bounds) for block in blocks)
                    and not any(overlaps(cw, bw) for cw in candidate.words
                                for block in blocks for bw in block.words)):
                index = next((i for i, block in enumerate(blocks) if block.bounds[1] > center_y), len(blocks))
                blocks.insert(index, candidate)
    return blocks


def screenshot_blocks(image, language):
    rgb = np.asarray(image.convert("RGB"))
    blocks = asyncio.run(recognize_screenshot(image.convert("L"), language))
    if not blocks:
        raise CaptureError("截图里没有识别到文字。请重新框选，或检查 OCR 语言。")
    blocks = merge_paragraphs(blocks, pixels=rgb)
    if sum(len(block.text) for block in blocks) > TEXT_LIMIT:
        raise CaptureError(f"截图文字超过 {TEXT_LIMIT} 字，请缩小选区。")
    return blocks


def capture(target, settings):
    point = target.point
    if window_at(point) != target.window:
        return ""
    try:
        with automation.UIAutomationInitializerInThread():
            controls = list(ancestors(automation.ControlFromPoint(*point)))
            text = accessible_word(controls, point)
    except PasswordField:
        return ""
    except COMError:
        text = ""
    if not text and settings.ocr and window_at(point) == target.window:
        text = screen_word(point, settings.ocr_language)
    return text
