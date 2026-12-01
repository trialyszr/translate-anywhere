"""Windows coordinates, global hotkey, and per-user secret storage."""

import base64
from concurrent.futures import Future, TimeoutError
import ctypes as C
from ctypes import wintypes as W
import queue
import threading

from shortcuts import DEFAULT_SHORTCUTS, MODIFIERS, Shortcut

user32 = C.WinDLL("user32", use_last_error=True)
gdi32 = C.WinDLL("gdi32", use_last_error=True)
crypt32 = C.WinDLL("crypt32", use_last_error=True)
kernel32 = C.WinDLL("kernel32", use_last_error=True)
APP_NAME = "Translate Anywhere"
GA_ROOT = 2
WM_HOTKEY = 0x0312
WM_REBIND_HOTKEYS = 0x8001
HOTKEY_ID = Shortcut.parse(DEFAULT_SHORTCUTS["clipboard_hotkey"]).registration_id
SCREENSHOT_HOTKEY_ID = Shortcut.parse(DEFAULT_SHORTCUTS["screenshot_hotkey"]).registration_id
VK_LEFT, VK_ALT, VK_ESCAPE = 0x01, 0x12, 0x1B


class MonitorInfo(C.Structure):
    _fields_ = [("size", W.DWORD), ("monitor", W.RECT), ("work", W.RECT), ("flags", W.DWORD)]


class DataBlob(C.Structure):
    _fields_ = [("size", W.DWORD), ("data", C.POINTER(C.c_ubyte))]


class KeyboardInput(C.Structure):
    _fields_ = [("key", W.WORD), ("scan", W.WORD), ("flags", W.DWORD), ("time", W.DWORD),
                ("extra", C.c_size_t)]


class MouseInput(C.Structure):
    _fields_ = [("x", W.LONG), ("y", W.LONG), ("data", W.DWORD), ("flags", W.DWORD),
                ("time", W.DWORD), ("extra", C.c_size_t)]


class InputValue(C.Union):
    _fields_ = [("keyboard", KeyboardInput), ("mouse", MouseInput)]


class Input(C.Structure):
    _fields_ = [("kind", W.DWORD), ("value", InputValue)]


def declare(dll, name, returns, *args):
    function = getattr(dll, name)
    function.restype, function.argtypes = returns, args
    return function


get_cursor = declare(user32, "GetCursorPos", W.BOOL, C.POINTER(W.POINT))
get_ancestor = declare(user32, "GetAncestor", W.HWND, W.HWND, W.UINT)
window_from_point = declare(user32, "WindowFromPoint", W.HWND, W.POINT)
foreground_window = declare(user32, "GetForegroundWindow", W.HWND)
is_window = declare(user32, "IsWindow", W.BOOL, W.HWND)
_window_thread = declare(user32, "GetWindowThreadProcessId", W.DWORD, W.HWND, C.POINTER(W.DWORD))
_send_input = declare(user32, "SendInput", W.UINT, W.UINT, C.POINTER(Input), C.c_int)
key_state = declare(user32, "GetAsyncKeyState", W.SHORT, C.c_int)
monitor_from_point = declare(user32, "MonitorFromPoint", W.HMONITOR, W.POINT, W.DWORD)
monitor_info = declare(user32, "GetMonitorInfoW", W.BOOL, W.HMONITOR, C.POINTER(MonitorInfo))
_system_metric = declare(user32, "GetSystemMetrics", C.c_int, C.c_int)
_window_dpi = (declare(user32, "GetDpiForWindow", W.UINT, W.HWND)
               if hasattr(user32, "GetDpiForWindow") else None)
set_position = declare(user32, "SetWindowPos", W.BOOL, W.HWND, W.HWND, C.c_int, C.c_int,
                       C.c_int, C.c_int, W.UINT)
_window_rect = declare(user32, "GetWindowRect", W.BOOL, W.HWND, C.POINTER(W.RECT))
_create_window = declare(user32, "CreateWindowExW", W.HWND, W.DWORD, W.LPCWSTR, W.LPCWSTR, W.DWORD,
                         C.c_int, C.c_int, C.c_int, C.c_int, W.HWND, W.HMENU, W.HINSTANCE, C.c_void_p)
destroy_window = declare(user32, "DestroyWindow", W.BOOL, W.HWND)
_set_window_pointer = declare(user32, "SetWindowLongPtrW" if C.sizeof(C.c_void_p) == 8 else "SetWindowLongW",
                              C.c_ssize_t, W.HWND, C.c_int, C.c_ssize_t)
_set_window_region = declare(user32, "SetWindowRgn", C.c_int, W.HWND, W.HANDLE, W.BOOL)
_rounded_region = declare(gdi32, "CreateRoundRectRgn", W.HANDLE,
                          C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int)
_delete_gdi_object = declare(gdi32, "DeleteObject", W.BOOL, W.HANDLE)
_get_style = declare(user32, "GetWindowLongW", W.LONG, W.HWND, C.c_int)
_set_style = declare(user32, "SetWindowLongW", W.LONG, W.HWND, C.c_int, W.LONG)
_register = declare(user32, "RegisterHotKey", W.BOOL, W.HWND, C.c_int, W.UINT, W.UINT)
_unregister = declare(user32, "UnregisterHotKey", W.BOOL, W.HWND, C.c_int)
_peek = declare(user32, "PeekMessageW", W.BOOL, C.POINTER(W.MSG), W.HWND, W.UINT, W.UINT, W.UINT)
_get_message = declare(user32, "GetMessageW", C.c_int, C.POINTER(W.MSG), W.HWND, W.UINT, W.UINT)
_post_thread_message = declare(user32, "PostThreadMessageW", W.BOOL,
                               W.DWORD, W.UINT, W.WPARAM, W.LPARAM)
_thread_id = declare(kernel32, "GetCurrentThreadId", W.DWORD)
_create_event = declare(kernel32, "CreateEventW", W.HANDLE, C.c_void_p, W.BOOL, W.BOOL, W.LPCWSTR)
_set_event = declare(kernel32, "SetEvent", W.BOOL, W.HANDLE)
_wait_object = declare(kernel32, "WaitForSingleObject", W.DWORD, W.HANDLE, W.DWORD)
_close_handle = declare(kernel32, "CloseHandle", W.BOOL, W.HANDLE)
_open_process = declare(kernel32, "OpenProcess", W.HANDLE, W.DWORD, W.BOOL, W.DWORD)
_process_image = declare(kernel32, "QueryFullProcessImageNameW", W.BOOL, W.HANDLE, W.DWORD,
                         W.LPWSTR, C.POINTER(W.DWORD))
_class_name = declare(user32, "GetClassNameW", C.c_int, W.HWND, W.LPWSTR, C.c_int)
_send_message = declare(user32, "SendMessageTimeoutW", W.LPARAM, W.HWND, W.UINT, W.WPARAM,
                        W.LPARAM, W.UINT, W.UINT, C.POINTER(C.c_size_t))
_free = declare(kernel32, "LocalFree", C.c_void_p, C.c_void_p)
_blob_pointer = C.POINTER(DataBlob)
_encrypt = declare(crypt32, "CryptProtectData", W.BOOL, _blob_pointer, W.LPCWSTR,
                   _blob_pointer, C.c_void_p, C.c_void_p, W.DWORD, _blob_pointer)
_decrypt = declare(crypt32, "CryptUnprotectData", W.BOOL, _blob_pointer, C.c_void_p,
                   _blob_pointer, C.c_void_p, C.c_void_p, W.DWORD, _blob_pointer)


def enable_dpi_awareness():
    if hasattr(user32, "SetProcessDpiAwarenessContext"):
        set_context = declare(user32, "SetProcessDpiAwarenessContext", W.BOOL, C.c_void_p)
        if set_context(C.c_void_p(-4)):
            return
    declare(user32, "SetProcessDPIAware", W.BOOL)()


def cursor():
    point = W.POINT()
    return (point.x, point.y) if get_cursor(C.byref(point)) else None


def key_down(code):
    return bool(key_state(code) & 0x8000)


def modifiers_down():
    return sum(flag for flag, keys in MODIFIERS.values() if any(key_down(key) for key in keys))


def window_process(hwnd):
    pid = W.DWORD()
    _window_thread(hwnd, C.byref(pid))
    return pid.value


def process_image(pid):
    handle = _open_process(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return ""
    try:
        name = C.create_unicode_buffer(32768)
        length = W.DWORD(len(name))
        return name.value.casefold() if _process_image(handle, 0, name, C.byref(length)) else ""
    finally:
        _close_handle(handle)


def send_copy():
    control, copy, release = 0x11, ord("C"), 0x0002
    def event(key, flags=0):
        return Input(1, InputValue(keyboard=KeyboardInput(key=key, flags=flags)))

    events = (Input * 4)(event(control), event(copy), event(copy, release), event(control, release))
    count = _send_input(len(events), events, C.sizeof(Input))
    if 0 < count < len(events):
        releases = (Input * 2)(event(copy, release), event(control, release))
        _send_input(len(releases), releases, C.sizeof(Input))
    return count >= 2


def root_window(hwnd):
    return get_ancestor(hwnd, GA_ROOT) or hwnd


def window_at(point):
    return root_window(control_at(point))


def control_at(point):
    return window_from_point(W.POINT(*point))


def _edit_message(hwnd, message, wparam=0, lparam=0):
    result = C.c_size_t()
    if _send_message(hwnd, message, wparam, lparam, 0x0002, 200, C.byref(result)):
        return result.value
    return None


def is_classic_edit(hwnd):
    name = C.create_unicode_buffer(32)
    return bool(hwnd and _class_name(hwnd, name, len(name)) and name.value.lower() == "edit")


def password_edit_at(point):
    hwnd = control_at(point)
    return is_classic_edit(hwnd) and bool(_get_style(hwnd, -16) & 0x20)  # ES_PASSWORD


def classic_edit_selection(hwnd, text_limit):
    if not is_window(hwnd):
        return ""
    if not is_classic_edit(hwnd) or _get_style(hwnd, -16) & 0x20:  # ES_PASSWORD
        return None
    result = _edit_message(hwnd, 0x00B0)  # EM_GETSEL
    if result is None or (result & 0xFFFFFFFF) == 0xFFFFFFFF:
        return None
    first, last = result & 0xFFFF, (result >> 16) & 0xFFFF
    if last <= first:
        return ""
    # Windows indices count UTF-16 code units. Use the native buffer for slicing.
    count = min(last, first + 2 * text_limit + 2)
    buffer = C.create_unicode_buffer(count + 1)
    copied = _edit_message(hwnd, 0x000D, count + 1, C.addressof(buffer))  # WM_GETTEXT
    if copied is None or copied < first:
        return None
    return C.string_at(C.addressof(buffer) + 2 * first, 2 * (copied - first)).decode(
        "utf-16-le", errors="ignore").strip()


def monitor_rect(point, work_area=False):
    monitor = monitor_from_point(W.POINT(*point), 2)
    info = MonitorInfo(size=C.sizeof(MonitorInfo))
    if not monitor_info(monitor, C.byref(info)):
        raise C.WinError(C.get_last_error())
    rect = info.work if work_area else info.monitor
    return rect.left, rect.top, rect.right, rect.bottom


def virtual_screen_origin():
    return _system_metric(76), _system_metric(77)  # SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN


def settings_window_owner(hwnd):
    # A hidden owner keeps the standard caption window out of the taskbar.
    owner = _create_window(0x80, "Static", "", 0x80000000, 0, 0, 0, 0, None, None, None, None)
    if not owner:
        raise C.WinError(C.get_last_error())
    C.set_last_error(0)
    _set_window_pointer(hwnd, -8, owner)  # GWLP_HWNDPARENT sets the owner of a top-level window.
    error = C.get_last_error()
    if error:
        destroy_window(owner)
        raise C.WinError(error)
    _set_style(hwnd, -16, _get_style(hwnd, -16) & ~0x30000)  # Remove minimize and maximize buttons.
    set_position(hwnd, None, 0, 0, 0, 0, 0x0037)  # Refresh the caption without moving or activating.
    return owner


def center_window(hwnd, point):
    left, top, right, bottom = monitor_rect(point)
    rect = W.RECT()
    for _ in range(2):
        if not _window_rect(hwnd, C.byref(rect)):
            return False
        x = left + max(0, right - left - (rect.right - rect.left)) // 2
        y = top + max(0, bottom - top - (rect.bottom - rect.top)) // 2
        if (x, y) == (rect.left, rect.top):
            return True
        if not set_position(hwnd, None, x, y, 0, 0, 0x0015):  # Keep size, stacking order and focus.
            return False
    return True


def nonactivating_popup(hwnd):
    _set_style(hwnd, -20, _get_style(hwnd, -20) | 0x08000080)  # NOACTIVATE | TOOLWINDOW


def show_popup(hwnd, x, y, width, height):
    set_position(hwnd, W.HWND(-1), x, y, width, height, 0x0010 | 0x0040)


def window_dpi(hwnd):
    return _window_dpi(hwnd) if _window_dpi else 0


def round_window(hwnd, width, height, radius):
    diameter = min(2 * radius, width, height)
    region = _rounded_region(0, 0, width + 1, height + 1, diameter, diameter)
    if region and not _set_window_region(hwnd, region, True):
        _delete_gdi_object(region)


def clear_window_region(hwnd):
    _set_window_region(hwnd, None, True)


class AppInstance:
    """Signal the running app to reopen settings when launched again."""

    def __init__(self):
        C.set_last_error(0)
        self.handle = _create_event(None, False, False, r"Local\Translater.OpenSettings")
        error = C.get_last_error()
        if not self.handle:
            raise C.WinError(error)
        self.already_running = error == 183  # ERROR_ALREADY_EXISTS

    def request_settings(self):
        _set_event(self.handle)

    def settings_requested(self):
        return _wait_object(self.handle, 0) == 0  # WAIT_OBJECT_0

    def close(self):
        _close_handle(self.handle)


class GlobalHotkeys:
    def __init__(self, callback):
        self.thread_id = None
        self.ready = threading.Event()
        self.changes = queue.SimpleQueue()
        self.thread = threading.Thread(target=self.listen, args=(callback,), daemon=True)
        self.thread.start()

    def configure(self, bindings, *, allowed_conflicts=(), commit=None):
        error = "无法更新全局快捷键，请重启程序后再试。"
        if not self.ready.wait(2):
            raise OSError(error)
        response = Future()
        self.changes.put((bindings, allowed_conflicts, commit, response))
        if not _post_thread_message(self.thread_id, WM_REBIND_HOTKEYS, 0, 0):
            response.cancel()
            raise OSError(error)
        while True:
            try:
                return response.result(timeout=0.2)
            except TimeoutError:
                if response.done():
                    return response.result()
                if not self.thread.is_alive():
                    raise OSError(error) from None

    @staticmethod
    def rebind(registered, bindings, allowed_conflicts, commit):
        requested = {}
        conflicts = []
        for action, shortcut in bindings.items():
            identifier = shortcut.registration_id
            if identifier in registered or _register(None, identifier, 0x4000 | shortcut.modifiers, shortcut.key):
                requested[identifier] = action
            else:
                conflicts.append(action)
        added = requested.keys() - registered.keys()
        try:
            if set(conflicts).issubset(allowed_conflicts):
                # Keep the old keys reserved until the proposed settings are safely saved.
                if commit is not None:
                    commit()
                for identifier in registered.keys() - requested.keys():
                    _unregister(None, identifier)
                registered.clear()
                registered.update(requested)
        finally:
            for identifier in added - registered.keys():
                _unregister(None, identifier)
        return tuple(conflicts)

    def listen(self, callback):
        message = W.MSG()
        _peek(C.byref(message), None, 0, 0, 0)
        self.thread_id = _thread_id()
        self.ready.set()
        registered = {}
        try:
            while _get_message(C.byref(message), None, 0, 0) > 0:
                if message.message == WM_HOTKEY and message.wParam in registered:
                    callback(registered[message.wParam])
                elif message.message == WM_REBIND_HOTKEYS:
                    while not self.changes.empty():
                        bindings, allowed_conflicts, commit, response = self.changes.get_nowait()
                        if response.set_running_or_notify_cancel():
                            try:
                                response.set_result(self.rebind(registered, bindings, allowed_conflicts, commit))
                            except Exception as error:
                                response.set_exception(error)
        finally:
            for identifier in registered:
                _unregister(None, identifier)

    def close(self):
        if self.ready.wait(2) and self.thread.is_alive():
            _post_thread_message(self.thread_id, 0x0012, 0, 0)  # WM_QUIT
            self.thread.join(timeout=1)


def _protect(value, function):
    buffer = (C.c_ubyte * len(value)).from_buffer_copy(value)
    source = DataBlob(len(value), buffer)
    result = DataBlob()
    if not function(C.byref(source), None, None, None, None, 1, C.byref(result)):
        raise C.WinError(C.get_last_error())
    try:
        return C.string_at(result.data, result.size)
    finally:
        _free(result.data)


def encrypt_key(key):
    return base64.b64encode(_protect(key.encode("utf-8"), _encrypt)).decode("ascii")


def decrypt_key(key):
    return _protect(base64.b64decode(key, validate=True), _decrypt).decode("utf-8")
