"""Windows desktop word and selection translator."""

from dataclasses import dataclass, replace
import queue
import threading
from time import monotonic
import tkinter as tk

import windows
from capture import CaptureError, Target, capture, ocr_languages, screenshot_text
from screenshot import ScreenPicker
from translator import Settings, TranslationError, translate
from tray import Tray
from ui import Popup, SettingsView

POLL_MS = 20
HOVER_DELAY = 0.48
HOVER_RADIUS = 5
DRAG_RADIUS = 9
PENDING_RESULT_RADIUS = 55
TITLES = {"hover": "取词翻译", "selection": "划词翻译", "clipboard": "剪贴板翻译", "screenshot": "截图翻译"}
CAPTURE_MODES = {"hover_enabled": ("hover", "取词"), "selection": ("selection", "划词")}


def distance(first, second):
    return max(abs(first[0] - second[0]), abs(first[1] - second[1]))


class Worker:
    """Allow one running job and replace an older job that is still queued."""

    def __init__(self):
        self.jobs = queue.Queue(maxsize=1)
        threading.Thread(target=self.run, daemon=True).start()

    def submit(self, work):
        try:
            self.jobs.get_nowait()
        except queue.Empty:
            pass
        self.jobs.put_nowait(work)

    def run(self):
        while True:
            self.jobs.get()()


@dataclass(frozen=True)
class Request:
    mode: str
    target: Target
    settings: Settings


class App:
    def __init__(self, root, instance=None):
        self.root = root
        self.instance = instance
        self.running = True
        self.tray_failed = False
        root.withdraw()
        self.events = queue.SimpleQueue()
        self.capture_worker = Worker()
        self.translation_worker = Worker()
        self.active = None
        self.waiting_for_translation = False
        self.screen_picker = None
        self.screenshot_timer = None
        self.left_down = windows.key_down(windows.VK_LEFT)
        self.escape_down = False
        self.drag = None
        self.pending_drag = None
        self.dragged = False
        self.stationary = None
        self.stationary_since = 0
        self.hover_attempted = False
        self.hotkey = windows.GlobalHotkeys(
            lambda action: self.events.put((action,)),
            lambda action, registered: self.events.put(("hotkey_status", action, registered)),
        )
        error = ""
        try:
            self.settings = Settings.load()
        except (ValueError, OSError, TypeError):
            self.settings = Settings()
            error = "无法读取已保存的设置，请重新填写后保存。"
        self.settings_load_failed = bool(error)
        try:
            languages = ocr_languages()
        except OSError:
            languages = []
        self.view = SettingsView(root, self.settings, languages, self.save, self.test, self.clipboard)
        self.view.status.set(error or ("翻译功能已开启。" if self.settings.api_url
                                       else "填写 API 地址和模型，保存后即可使用。"))
        self.popup = Popup(root)
        self.hwnd = windows.root_window(root.winfo_id())
        self.tray = Tray(self.events.put, self.settings)
        root.protocol("WM_DELETE_WINDOW", self.hide_settings)
        if error or not (self.settings.api_url and self.settings.model):
            self.show_settings()
        root.after(POLL_MS, self.poll)

    def show_settings(self):
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()
        self.hwnd = windows.root_window(self.root.winfo_id())

    def hide_settings(self):
        if self.tray_failed:
            self.close()
        else:
            self.root.withdraw()

    def dismiss(self):
        self.active = None
        self.waiting_for_translation = False
        self.pending_drag = None
        self.popup.hide()

    def save(self):
        try:
            settings = self.view.settings()
            settings.save()
        except (ValueError, OSError) as error:
            self.view.status.set(str(error))
            return
        self.dismiss()
        self.settings = settings
        self.settings_load_failed = False
        self.drag = None
        self.dragged = False
        self.tray.update_settings(settings)
        self.reset_hover()
        self.view.status.set("设置已保存。")

    def toggle_capture(self, option):
        mode, label = CAPTURE_MODES[option]
        if self.settings_load_failed:
            self.show_settings()
            self.view.status.set("请先修复并保存设置，再从托盘切换。")
            return

        enabled = not getattr(self.settings, option)
        settings = replace(self.settings, **{option: enabled})
        try:
            settings.save()
        except (ValueError, OSError) as error:
            self.show_settings()
            self.view.status.set(f"无法切换{label}。{error}")
            return

        self.settings = settings
        if not enabled and self.active and self.active.mode == mode:
            self.dismiss()
        if mode == "hover":
            self.reset_hover()
        else:
            self.drag = None
            self.pending_drag = None
            self.dragged = False
        self.view.values[option].set(enabled)
        self.tray.update_settings(settings)
        self.view.status.set(f"{label}已{'开启' if enabled else '关闭'}。")

    def test(self):
        try:
            settings = self.view.settings()
        except ValueError as error:
            self.view.status.set(str(error))
            return
        self.view.status.set("正在测试 API…")
        self.view.test_button.state(["disabled"])
        # A separate job keeps a settings test independent of desktop gestures.
        threading.Thread(target=self.lookup, args=(None, "Hello", settings), daemon=True).start()

    def clipboard(self):
        if self.screenshot_timer or self.screen_picker:
            return
        self.dismiss()
        point = windows.cursor()
        if point is None:
            return
        request = Request("clipboard", Target(point, 0), self.settings)
        self.active = request
        try:
            text = self.root.clipboard_get().strip()
        except tk.TclError:
            text = ""
        if not text:
            self.popup.present(point, TITLES["clipboard"], text="请先复制要翻译的文字。")
            return
        self.request_translation(request, text)

    def start_screenshot(self):
        if self.screenshot_timer or self.screen_picker:
            return
        if not self.settings.api_url or not self.settings.model:
            self.show_settings()
            self.view.status.set("请先配置翻译 API，再使用截图翻译。")
            return
        self.dismiss()
        self.drag = None
        self.reset_hover()
        # Give the tray menu and any previous result time to clear from the screen.
        self.screenshot_timer = self.root.after(80, self.open_screen_picker)

    def open_screen_picker(self):
        self.screenshot_timer = None
        try:
            self.screen_picker = ScreenPicker(self.root, self.screenshot_selected)
        except (OSError, tk.TclError):
            self.show_settings()
            self.view.status.set("无法截取屏幕，请重新尝试。")

    def cancel_screenshot(self):
        if self.screenshot_timer:
            self.root.after_cancel(self.screenshot_timer)
            self.screenshot_timer = None
        if self.screen_picker:
            self.screen_picker.cancel()

    def screenshot_selected(self, selection):
        self.screen_picker = None
        self.left_down = windows.key_down(windows.VK_LEFT)
        if selection:
            self.read_capture("screenshot", Target(selection.anchor, 0),
                              lambda request: screenshot_text(selection.image, request.settings.ocr_language))

    def lookup(self, request, text, settings):
        try:
            annotate_pos = request is not None and request.mode in {"hover", "selection"}
            answer = translate(text, settings, annotate_pos=annotate_pos)
            error = ""
        except TranslationError as failure:
            error, answer = str(failure), ""
        except Exception:
            error, answer = "翻译请求失败，请检查 API 设置。", ""
        self.events.put(("translated", request, text, answer, error))

    def request_translation(self, request, text):
        self.waiting_for_translation = True

        def work():
            if request is self.active:
                self.lookup(request, text, request.settings)

        self.translation_worker.submit(work)

    def begin_capture(self, mode, target):
        self.read_capture(mode, target, lambda request: capture(
            target, request.settings, self.hwnd, lambda: request is self.active))

    def read_capture(self, mode, target, reader):
        self.dismiss()
        request = Request(mode, target, self.settings)
        self.active = request

        def work():
            if request is not self.active:
                return
            try:
                text, error = reader(request), ""
            except CaptureError as failure:
                text, error = "", str(failure)
            except Exception:
                text, error = "", "读取屏幕文字失败。"
            self.events.put(("captured", request, text, error))

        self.capture_worker.submit(work)

    def process_events(self):
        while not self.events.empty():
            event, *values = self.events.get_nowait()
            if event == "clipboard":
                self.clipboard()
            elif event == "screenshot":
                self.start_screenshot()
            elif event == "tray_settings":
                self.show_settings()
            elif event == "tray_toggle":
                self.toggle_capture(values[0])
            elif event == "tray_exit":
                self.close()
                return
            elif event == "tray_error":
                self.tray_failed = True
                self.show_settings()
                self.view.status.set("托盘图标启动失败。关闭窗口将退出随译。")
            elif event == "hotkey_status":
                action, registered = values
                if not registered and action == "clipboard":
                    self.view.hotkey_hint.set("剪贴板快捷键不可用，可点击「翻译剪贴板」。")
                elif not registered and action == "screenshot":
                    self.view.screenshot_hint.set("截图快捷键不可用，可从托盘菜单启动。")
            elif event == "captured":
                request, text, error = values
                if request is not self.active:
                    continue
                if error or (not text and request.mode == "selection"):
                    self.popup.present(request.target.point, TITLES[request.mode], text=(
                        error or "当前控件未返回可复制的选区。可手动复制，再按 Ctrl + Shift + Y 翻译。"
                    ))
                elif text:
                    self.request_translation(request, text)
            elif event == "translated":
                request, text, answer, error = values
                if request is None:
                    self.view.test_button.state(["!disabled"])
                    self.view.status.set(error or f"连接成功。测试译文：{answer[:120]}")
                elif request is self.active:
                    self.waiting_for_translation = False
                    self.popup.present(request.target.point, TITLES[request.mode], text, error, answer)

    def reset_hover(self):
        self.stationary = None
        self.hover_attempted = False

    def update_gestures(self, point):
        left_down = windows.key_down(windows.VK_LEFT)
        escape_down = windows.key_down(windows.VK_ESCAPE)
        if escape_down and not self.escape_down:
            if self.screenshot_timer or self.screen_picker:
                self.cancel_screenshot()
            elif self.active is not None:
                self.dismiss()
                self.hover_attempted = True
        self.escape_down = escape_down
        button_changed = left_down != self.left_down
        self.left_down = left_down
        if self.screenshot_timer or self.screen_picker:
            return
        screenshot = self.active is not None and self.active.mode == "screenshot"
        if screenshot and not self.popup.bounds:
            return
        if self.popup.bounds:
            if not screenshot and not self.popup.near(point):
                self.dismiss()
            elif windows.window_at(point) == self.popup.hwnd:
                self.reset_hover()
                if not left_down:
                    self.drag = None
                return

        if button_changed and left_down:
            self.dismiss()
            self.reset_hover()
            hwnd = windows.window_at(point)
            self.drag = Target(point, hwnd) if self.settings.selection and hwnd and hwnd != self.hwnd else None
            self.dragged = False
        if self.drag and distance(self.drag.point, point) >= DRAG_RADIUS:
            self.dragged = True
        if left_down:
            return
        if self.drag:
            start = self.drag
            self.drag = None
            if self.dragged and windows.window_at(point) == start.window:
                target = Target(point, start.window, start.point)
                self.pending_drag = target
                self.hover_attempted = True
                self.stationary = point
                self.root.after(100, self.finish_drag, target)
                return
        if self.waiting_for_translation:
            if distance(self.active.target.point, point) <= PENDING_RESULT_RADIUS:
                return
            self.dismiss()
        if self.popup.bounds or not self.settings.hover_enabled or not self.settings.api_url:
            return
        if (self.active and self.active.mode == "hover"
                and distance(self.active.target.point, point) > HOVER_RADIUS):
            self.dismiss()
        alt_down = windows.key_down(windows.VK_ALT)
        if self.settings.hover == "alt" and not alt_down:
            self.reset_hover()
            return
        if self.stationary is None or distance(self.stationary, point) > HOVER_RADIUS:
            self.stationary, self.stationary_since = point, monotonic()
            self.hover_attempted = False
        if not self.hover_attempted and monotonic() - self.stationary_since >= HOVER_DELAY:
            self.hover_attempted = True
            hwnd = windows.window_at(point)
            if hwnd and hwnd != self.hwnd:
                self.begin_capture("hover", Target(point, hwnd))

    def finish_drag(self, target):
        if target is not self.pending_drag:
            return
        self.pending_drag = None
        if (self.settings.api_url and self.settings.selection and not self.left_down
                and windows.foreground_window() == target.window):
            self.begin_capture("selection", target)

    def poll(self):
        if self.instance and self.instance.settings_requested():
            self.show_settings()
        point = windows.cursor()
        if point is not None:
            self.update_gestures(point)
        self.process_events()
        if self.running:
            self.root.after(POLL_MS, self.poll)

    def close(self):
        self.running = False
        self.active = None
        self.cancel_screenshot()
        self.hotkey.close()
        self.tray.close()
        self.root.destroy()


def main():
    instance = windows.AppInstance()
    try:
        if instance.already_running:
            instance.request_settings()
            return
        windows.enable_dpi_awareness()
        root = tk.Tk()
        App(root, instance)
        root.mainloop()
    finally:
        instance.close()


if __name__ == "__main__":
    main()
