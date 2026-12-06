"""Temporarily copy a selection while preserving existing Windows clipboard data."""

from contextlib import contextmanager
import ctypes as C
from ctypes import wintypes as W
import io
from time import monotonic, sleep

import windows

_ole32 = C.WinDLL("ole32")
_gdi32 = C.WinDLL("gdi32")
_declare = windows.declare
_open = _declare(windows.user32, "OpenClipboard", W.BOOL, W.HWND)
_close = _declare(windows.user32, "CloseClipboard", W.BOOL)
_empty = _declare(windows.user32, "EmptyClipboard", W.BOOL)
_owner = _declare(windows.user32, "GetClipboardOwner", W.HWND)
_sequence = _declare(windows.user32, "GetClipboardSequenceNumber", W.DWORD)
_enum = _declare(windows.user32, "EnumClipboardFormats", W.UINT, W.UINT)
_get = _declare(windows.user32, "GetClipboardData", W.HANDLE, W.UINT)
_set = _declare(windows.user32, "SetClipboardData", W.HANDLE, W.UINT, W.HANDLE)
_duplicate = _declare(_ole32, "OleDuplicateData", W.HANDLE, W.HANDLE, W.WORD, W.UINT)
_size = _declare(windows.kernel32, "GlobalSize", C.c_size_t, W.HANDLE)
_alloc = _declare(windows.kernel32, "GlobalAlloc", W.HANDLE, W.UINT, C.c_size_t)
_lock = _declare(windows.kernel32, "GlobalLock", C.c_void_p, W.HANDLE)
_unlock = _declare(windows.kernel32, "GlobalUnlock", W.BOOL, W.HANDLE)
_free = _declare(windows.kernel32, "GlobalFree", W.HANDLE, W.HANDLE)
_delete_gdi = _declare(_gdi32, "DeleteObject", W.BOOL, W.HANDLE)
_copy_metafile = _declare(_gdi32, "CopyEnhMetaFileW", W.HANDLE, W.HANDLE, W.LPCWSTR)
_delete_metafile = _declare(_gdi32, "DeleteEnhMetaFile", W.BOOL, W.HANDLE)
_delete_metafile_pict = _declare(_gdi32, "DeleteMetaFile", W.BOOL, W.HANDLE)


class MetaFilePict(C.Structure):
    _fields_ = [("mm", W.LONG), ("xExt", W.LONG), ("yExt", W.LONG), ("hMF", W.HANDLE)]


CF_DIB = 8
UNICODE_TEXT = 13
GMEM_MOVEABLE = 0x0002
GDI_FORMATS = {2: 2, 9: 9, 0x82: 2}  # CF_BITMAP, CF_PALETTE, CF_DSPBITMAP
METAFILEPICT_FORMATS = {3: 3, 0x83: 3}  # CF_METAFILEPICT, CF_DSPMETAFILEPICT
ENHANCED_METAFILES = {14, 0x8E}
SKIP_FORMATS = {0x80}  # CF_OWNERDISPLAY
REGISTERED_FORMAT_MIN = 0xC000
BACKUP_LIMIT = 64 * 1024 * 1024
COPY_TIMEOUT = 0.80
EMPTY_SETTLE_TIMEOUT = 0.15
MODIFIERS_OR_BUTTONS = (0x01, 0x02, 0x04, 0x10, 0x11, 0x12, 0x5B, 0x5C, ord("C"))


class ClipboardError(Exception):
    pass


@contextmanager
def opened_clipboard(hwnd, timeout=0.10):
    deadline = monotonic() + timeout
    while not _open(hwnd):
        if monotonic() >= deadline:
            yield False
            return
        sleep(0.01)
    try:
        yield True
    finally:
        _close()


def duplicate_formats(formats):
    total = 0
    kind = 0
    while True:
        C.set_last_error(0)
        kind = _enum(kind)
        if not kind:
            return C.get_last_error() == 0
        if kind in SKIP_FORMATS or 0x200 <= kind <= 0x3FF:
            continue
        handle = _get(kind)
        if not handle:
            continue
        if kind in ENHANCED_METAFILES:
            copy = _copy_metafile(handle, None)
        elif kind in GDI_FORMATS:
            copy = _duplicate(handle, GDI_FORMATS[kind], GMEM_MOVEABLE)
        elif kind in METAFILEPICT_FORMATS:
            copy = _duplicate(handle, METAFILEPICT_FORMATS[kind], GMEM_MOVEABLE)
        else:
            size = _size(handle)
            if not size:
                continue
            if total + size > BACKUP_LIMIT:
                if kind >= REGISTERED_FORMAT_MIN:
                    continue
                return False
            copy = _duplicate(handle, kind, GMEM_MOVEABLE)
            if copy:
                total += size
        if copy:
            formats[kind] = copy


def free_formats(formats):
    for kind, handle in formats.items():
        if kind in ENHANCED_METAFILES:
            _delete_metafile(handle)
        elif kind in GDI_FORMATS:
            _delete_gdi(handle)
        elif kind in METAFILEPICT_FORMATS:
            pointer = _lock(handle)
            if pointer:
                try:
                    pict = MetaFilePict.from_address(pointer)
                    if pict.hMF:
                        _delete_metafile_pict(pict.hMF)
                finally:
                    _unlock(handle)
            _free(handle)
        else:
            _free(handle)


def unicode_text(limit):
    handle = _get(UNICODE_TEXT)
    if not handle:
        return ""
    pointer = _lock(handle)
    if not pointer:
        return ""
    try:
        size = min(_size(handle), (limit * 2 + 2) * 2)
        value = C.string_at(pointer, size - size % 2).decode("utf-16-le", errors="replace")
        return value.partition("\0")[0].strip()
    finally:
        _unlock(handle)


def restore_formats(formats):
    if not _empty():
        raise ClipboardError("未能恢复原剪贴板，请检查剪贴板内容。")
    for kind, handle in tuple(formats.items()):
        if _set(kind, handle):
            del formats[kind]
    if formats:
        raise ClipboardError("剪贴板中有部分内容未能恢复。")


def copy_selection(window, clipboard_window, still_active, limit, *, wait_for_release=0.0, wait_keys=()):
    """Return copied text, an empty selection, or None if the check could not finish."""
    blocked_keys = (*MODIFIERS_OR_BUTTONS, *wait_keys)

    def can_copy():
        return (still_active() and windows.foreground_window() == window
                and not any(windows.key_down(key) for key in blocked_keys))

    if wait_for_release > 0:
        release_deadline = monotonic() + wait_for_release
        while not can_copy():
            if not still_active() or windows.foreground_window() != window or monotonic() >= release_deadline:
                return None
            sleep(0.02)
    elif not can_copy():
        return None
    if not windows.window_process(window):
        return None
    formats = {}
    try:
        with opened_clipboard(clipboard_window) as opened:
            if not opened or not duplicate_formats(formats):
                return None
            before, old_owner = _sequence(), _owner()
        if not can_copy() or _sequence() != before or not windows.send_copy():
            return None

        deadline = monotonic() + COPY_TIMEOUT
        changed_at = None
        last_sequence = before
        while monotonic() < deadline:
            sequence = _sequence()
            owner = _owner()
            if sequence == before and owner == old_owner:
                if not still_active() or windows.foreground_window() != window:
                    return None
                sleep(0.02)
                continue
            if windows.foreground_window() != window:
                return None
            if owner == clipboard_window:
                sleep(0.02)
                continue
            now = monotonic()
            if changed_at is None:
                changed_at = now
            elif sequence == last_sequence and still_active() and now - changed_at < EMPTY_SETTLE_TIMEOUT:
                sleep(0.02)
                continue
            with opened_clipboard(clipboard_window, timeout=0) as opened:
                if opened:
                    owner = _owner()
                    sequence = _sequence()
                    if (sequence != before or owner != old_owner) and owner != clipboard_window:
                        if windows.foreground_window() != window:
                            return None
                        active = still_active()
                        text = unicode_text(limit) if active else ""
                        if not active or text or monotonic() - changed_at >= EMPTY_SETTLE_TIMEOUT:
                            restore_formats(formats)
                            return text if active and still_active() and windows.foreground_window() == window else None
                        last_sequence = sequence
            sleep(0.02)

        if changed_at is not None and windows.foreground_window() == window:
            remaining = EMPTY_SETTLE_TIMEOUT - (monotonic() - changed_at)
            if remaining > 0 and still_active():
                sleep(min(remaining, 0.10))
            with opened_clipboard(clipboard_window) as opened:
                if opened:
                    active = still_active() and windows.foreground_window() == window
                    try:
                        text = unicode_text(limit) if active else ""
                    finally:
                        restore_formats(formats)
                    return text if active and still_active() and windows.foreground_window() == window else None
            return None
        # Some controls ignore Copy when the caret is collapsed.
        return "" if can_copy() and _sequence() == before and _owner() == old_owner else None
    finally:
        free_formats(formats)


def copy_image(image, clipboard_window):
    """Place a PIL Image onto the Windows clipboard as CF_DIB."""
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="BMP")
    dib = buffer.getvalue()[14:]
    handle = _alloc(GMEM_MOVEABLE, len(dib))
    if not handle:
        raise ClipboardError("无法分配剪贴板内存。")
    pointer = _lock(handle)
    if not pointer:
        _free(handle)
        raise ClipboardError("无法写入剪贴板图像。")
    try:
        C.memmove(pointer, dib, len(dib))
    finally:
        _unlock(handle)
    with opened_clipboard(clipboard_window) as opened:
        if not opened or not _empty() or not _set(CF_DIB, handle):
            _free(handle)
            raise ClipboardError("无法复制译图到剪贴板。")
