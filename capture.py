"""Read words and selections without changing the target application."""

import asyncio
from dataclasses import dataclass
from math import ceil, floor
import os
from time import sleep
import unicodedata

from PIL import Image, ImageGrab
import uiautomation as automation
from comtypes import COMError
from winrt.windows.globalization import Language
from winrt.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap
from winrt.windows.media.ocr import OcrEngine

from clipboard import ClipboardError, copy_selection
from image_translation import TextBlock
from translator import TEXT_LIMIT
from windows import (classic_edit_selection, foreground_window, monitor_rect, password_edit_at,
                     root_window, window_at, window_process)


class CaptureError(Exception):
    pass


class PasswordField(Exception):
    pass


@dataclass(frozen=True)
class Target:
    point: tuple[int, int]
    window: int
    start: tuple[int, int] | None = None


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


def accessible_selection(controls, target):
    for control in controls:
        try:
            pattern = control.GetPattern(automation.PatternId.TextPattern)
            if pattern is None:
                continue
            selections = []
            for text_range in pattern.GetSelection():
                value = text_range.GetText(TEXT_LIMIT + 1).strip()
                if value and any(nearby(rect, target.start, target.point)
                                 for rect in text_range.GetBoundingRectangles()):
                    selections.append(value)
            if selections:
                return "\n".join(selections)
        except COMError:
            # One provider disappearing should not prevent another from reading the selection.
            continue
    return ""


def selection_from_accessibility(target):
    controls = []
    for point in (target.point, target.start):
        try:
            if window_at(point) == target.window:
                controls.extend(ancestors(automation.ControlFromPoint(*point)))
        except COMError:
            continue
    text = accessible_selection(controls, target)
    if text or foreground_window() != target.window:
        return text

    focused = list(ancestors(automation.GetFocusedControl()))
    source_process = window_process(target.window)
    if any(root_window(control.NativeWindowHandle) == target.window or
           control.ProcessId == source_process for control in focused):
        return accessible_selection(focused, target)
    return ""


def selection_text(target, clipboard_window, still_active):
    if password_edit_at(target.point) or password_edit_at(target.start):
        return ""
    try:
        with automation.UIAutomationInitializerInThread():
            text = selection_from_accessibility(target)
            if not text and clipboard_window and still_active() and foreground_window() == target.window:
                sleep(0.06)
                if still_active() and foreground_window() == target.window:
                    text = selection_from_accessibility(target)
    except PasswordField:
        return ""
    except COMError:
        text = ""

    if not text and still_active() and window_at(target.point) == target.window:
        text = classic_edit_selection(target.start, target.point, TEXT_LIMIT)
    if not text and clipboard_window and still_active():
        try:
            text = copy_selection(target.window, clipboard_window, still_active, TEXT_LIMIT)
        except ClipboardError as error:
            raise CaptureError(str(error)) from error
    return text


async def recognize(image, language):
    engine = OcrEngine.try_create_from_language(Language(language)) if language else (
        OcrEngine.try_create_from_user_profile_languages()
    )
    if not engine:
        raise CaptureError("请安装 Windows OCR 语言包，或在设置中选择已安装的语言。")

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


def screenshot_blocks(image, language):
    maximum = OcrEngine.max_image_dimension
    scale = min(2.0, maximum / max(image.size))
    size = tuple(max(1, round(side * scale)) for side in image.size)
    grayscale = image.convert("L")
    if size != image.size:
        grayscale = grayscale.resize(size, Image.Resampling.LANCZOS)
    result = asyncio.run(recognize(grayscale, language))
    scale_x, scale_y = image.width / size[0], image.height / size[1]
    blocks = []
    for line in result.lines:
        groups = []
        for word in line.words:
            rect = word.bounding_rect
            box = (max(0, floor(rect.x * scale_x)), max(0, floor(rect.y * scale_y)),
                   min(image.width, ceil((rect.x + rect.width) * scale_x)),
                   min(image.height, ceil((rect.y + rect.height) * scale_y)))
            if not word.text.strip() or box[0] >= box[2] or box[1] >= box[3]:
                continue
            if not groups:
                groups.append([])
            if groups[-1]:
                previous = groups[-1][-1][1]
                gap = max(box[0] - previous[2], previous[0] - box[2])
                # OCR can combine distant labels on the same row into one line.
                if gap > 1.5 * max(box[3] - box[1], previous[3] - previous[1]):
                    groups.append([])
            groups[-1].append((word.text, box))
        for group in groups:
            words = tuple(box for _, box in group)
            bounds = (min(box[0] for box in words), min(box[1] for box in words),
                      max(box[2] for box in words), max(box[3] for box in words))
            text = line.text.strip() if len(groups) == 1 else " ".join(word for word, _ in group)
            if text:
                blocks.append(TextBlock(text, bounds, words))
    if not blocks:
        raise CaptureError("截图里没有识别到文字。请重新框选，或检查 OCR 语言。")
    if sum(len(block.text) for block in blocks) > TEXT_LIMIT:
        raise CaptureError(f"截图文字超过 {TEXT_LIMIT} 字，请缩小选区。")
    return blocks


def capture(target, settings, clipboard_window=None, still_active=lambda: True):
    point = target.point
    if target.start is not None:
        if window_at(point) != target.window and foreground_window() != target.window:
            return ""
        text = selection_text(target, clipboard_window, still_active)
        if len(text) > TEXT_LIMIT:
            raise CaptureError(f"选中文字超过 {TEXT_LIMIT} 字，请缩小选区。")
        return text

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
