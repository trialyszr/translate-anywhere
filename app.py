"""Windows desktop word and selection translator."""

from contextlib import nullcontext
from dataclasses import dataclass, replace
import os
import queue
import sys
import threading
from time import monotonic
import tkinter as tk

import windows
from capture import CaptureError, SelectionReader, Target, capture, ocr_languages, screenshot_blocks
from dictionary import (DictionaryError, default_dictionary, dictionary_summary,
                        download_ecdict, import_dictionary)
from image_translation import compose_translation, render_loading_overlay
from screenshot import ScreenPicker
from shortcuts import KEYS
from translator import TEXT_LIMIT, Settings, TranslationError, translate, translate_blocks
from tray import Tray
from ui import Popup, SettingsView

POLL_MS = 20
HOVER_DELAY = 0.48
HOVER_RADIUS = 5
DRAG_RADIUS = 5
DOUBLE_CLICK_TIME = 0.50
DOUBLE_CLICK_RADIUS = 8
PENDING_RESULT_RADIUS = 55
SELECTION_INTERVAL = 0.25
SELECTION_INPUT_DELAY = 0.08
SELECTION_TAP_MAX = 0.45
SELECTION_NAV_KEYS = tuple(range(0x21, 0x29))
SELECTION_DISMISS_KEYS = (0x08, 0x09, 0x0D, 0x1B, 0x2E)
SELECTION_TAP_BLOCKERS = (0x01, 0x02, 0x04, 0x05, 0x06, *KEYS.values())
TITLES = {"hover": "取词翻译", "selection": "选中文本翻译", "clipboard": "剪贴板翻译", "screenshot": "截图翻译"}
CAPTURE_MODES = {"hover_enabled": ("hover", "取词"), "selection": ("selection", "选中文本翻译")}


def distance(first, second):
    return max(abs(first[0] - second[0]), abs(first[1] - second[1]))


class Worker:
    """Allow one running job and replace an older job that is still queued."""

    def __init__(self, context=nullcontext):
        self.jobs = queue.Queue(maxsize=1)
        self.context = context
        threading.Thread(target=self.run, daemon=True).start()

    def submit(self, work):
        try:
            self.jobs.get_nowait()
        except queue.Empty:
            pass
        self.jobs.put_nowait(work)

    def run(self):
        with self.context():
            while True:
                self.jobs.get()()


@dataclass(frozen=True)
class Request:
    mode: str
    target: Target
    settings: Settings
    screen_bounds: tuple[int, int, int, int] | None = None
    live_selection: bool = False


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
        self.selection_reader = SelectionReader()
        self.selection_worker = Worker(self.selection_reader.context)
        self.active = None
        self.waiting_for_translation = False
        self.screen_picker = None
        self.screenshot_timer = None
        self.left_down = windows.key_down(windows.VK_LEFT)
        self.dismiss_down = False
        self.selection_hotkey_down = False
        self.selection_tap_armed = False
        self.selection_tap_since = 0.0
        self.selection_tap_disqualified = False
        self.drag = None
        self.dragged = False
        self.double_clicked = False
        self.last_click = None
        self.selected = None
        self.selection_click = None
        self.selection_due = 0
        self.selection_checking = False
        self.selection_revision = 0
        self.selection_hotkey_token = 0
        self.stationary = None
        self.stationary_since = 0
        self.hover_attempted = False
        error = ""
        try:
            self.settings = Settings.load()
        except (ValueError, OSError, TypeError):
            self.settings = Settings()
            error = "无法读取已保存的设置，请重新填写后保存。"
        self.settings_load_failed = bool(error)
        self.dismiss_shortcut = self.settings.dismissal()
        self.hover_shortcut = self.settings.hover_shortcut()
        self.selection_shortcut = self.settings.selection_shortcut()
        self.reset_selection_hotkey()
        self.hotkey = windows.GlobalHotkeys(lambda action: self.events.put(("hotkey", action)))
        bindings = self.settings.global_shortcuts()
        try:
            self.hotkey_conflicts = self.hotkey.configure(bindings, allowed_conflicts=bindings)
        except OSError:
            self.hotkey_conflicts = tuple(bindings)
        try:
            languages = ocr_languages()
        except OSError:
            languages = []
        self.view = SettingsView(root, self.settings, languages, self.save, self.test, self.clipboard,
                                 self.import_dict, self.download_dict)
        self.dict_busy = False
        dict_ready, dict_count, dict_path = dictionary_summary(self.settings.offline_dict_path)
        self.dict_ready = dict_ready
        self.view.update_dict_status(dict_ready, dict_count, dict_path)
        self.view.update_shortcut_hints(bindings, self.hotkey_conflicts,
                                        self.settings.selection_mode, self.selection_shortcut.label)
        has_api = bool(self.settings.api_url and self.settings.model)
        has_dict = self.settings.offline_dict and self.dict_ready
        self.view.status.set(error or (
            "翻译功能已开启。" if has_api else
            "离线词典已开启（支持英文取词与单词选译）。配置翻译 API 后可使用整句、截图与回退翻译。" if has_dict else
            "下载或导入离线词典即可使用英文取词与单词选译，填写 API 地址和模型后可使用全部翻译功能。"
        ))
        self.popup = Popup(root)
        self.hwnd = windows.root_window(root.winfo_id())
        self.settings_centered = False
        try:
            self.settings_owner = windows.settings_window_owner(self.hwnd)
        except OSError:
            self.settings_owner = None
            root.attributes("-toolwindow", True)
            self.hwnd = windows.root_window(root.winfo_id())
        self.tray = Tray(self.events.put, self.settings)
        root.protocol("WM_DELETE_WINDOW", self.hide_settings)
        if error or not (has_api or has_dict):
            self.show_settings()
        root.after(POLL_MS, self.poll)

    def show_settings(self):
        if not self.settings_centered:
            self.root.update_idletasks()
            self.settings_centered = windows.center_window(self.hwnd, windows.cursor() or (0, 0))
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
        self.popup.hide()

    def reset_selection_input(self, *, clear_click_history=False):
        self.selection_revision += 1
        self.selection_hotkey_token += 1
        self.drag = None
        self.dragged = False
        self.double_clicked = False
        if clear_click_history:
            self.last_click = None
        self.selection_click = None

    def save(self):
        recorder = self.view.shortcut_recorder
        if recorder is not None:
            recorder.stop()
        try:
            settings = self.view.settings()
            bindings = settings.global_shortcuts()
            current = self.settings.global_shortcuts()
            allowed = {action for action in self.hotkey_conflicts if bindings[action] == current[action]}
            conflicts = self.hotkey.configure(bindings, allowed_conflicts=allowed, commit=settings.save)
        except (ValueError, OSError) as error:
            self.view.status.set(str(error))
            return
        rejected = [f"{TITLES[action]}（{bindings[action].label}）" for action in conflicts if action not in allowed]
        if rejected:
            self.view.status.set("以下快捷键已被占用或由系统保留：" + "、".join(rejected) + "。")
            return
        dict_ready, dict_count, dict_path = dictionary_summary(settings.offline_dict_path)
        auto_selection_enabled = (settings.selection and settings.selection_mode == "auto"
                                  and self.word_lookup_ready(settings, dict_ready))
        if not (auto_selection_enabled and self.active and self.active.live_selection):
            self.dismiss()
        self.settings = settings
        self.settings_load_failed = False
        self.dismiss_shortcut = settings.dismissal()
        self.hover_shortcut = settings.hover_shortcut()
        self.selection_shortcut = settings.selection_shortcut()
        self.dismiss_down = (windows.modifiers_down() == self.dismiss_shortcut.modifiers
                             and windows.key_down(self.dismiss_shortcut.key))
        self.reset_selection_hotkey()
        self.hotkey_conflicts = conflicts
        self.view.update_shortcut_hints(bindings, conflicts,
                                        settings.selection_mode, self.selection_shortcut.label)
        self.reset_selection_input(clear_click_history=True)
        if not auto_selection_enabled:
            self.selected = None
        self.tray.update_settings(settings)
        self.reset_hover()
        self.dict_ready = dict_ready
        self.view.update_dict_status(dict_ready, dict_count, dict_path)
        if settings.offline_dict_path and not dict_ready:
            self.view.status.set("设置已保存，但指定的离线词典文件无效或不存在。")
        else:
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
            self.reset_selection_input(clear_click_history=True)
            if not enabled:
                self.selected = None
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

    def import_dict(self, path):
        if self.dict_busy:
            return
        self.dict_busy = True
        self.view.set_dict_busy(True)
        self.view.status.set("正在导入离线词典…")

        def work():
            try:
                _, count, custom = import_dictionary(
                    path, progress=lambda message: self.events.put(("dict_progress", message))
                )
            except DictionaryError as failure:
                self.events.put(("dict_done", "", 0, str(failure)))
            except Exception:
                self.events.put(("dict_done", "", 0, "导入离线词典失败。"))
            else:
                self.events.put(("dict_done", custom, count, ""))

        threading.Thread(target=work, daemon=True).start()

    def download_dict(self):
        if self.dict_busy:
            return
        self.dict_busy = True
        self.view.set_dict_busy(True)
        self.view.status.set("正在准备下载 ECDICT 词典…")

        def work():
            try:
                _, count = download_ecdict(
                    progress=lambda message: self.events.put(("dict_progress", message))
                )
            except DictionaryError as failure:
                self.events.put(("dict_done", "", 0, str(failure)))
            except Exception:
                self.events.put(("dict_done", "", 0, "下载离线词典失败。"))
            else:
                self.events.put(("dict_done", "", count, ""))

        threading.Thread(target=work, daemon=True).start()

    def clipboard(self):
        if self.screenshot_timer or self.screen_picker:
            return
        self.reset_selection_input(clear_click_history=True)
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

    def word_lookup_ready(self, settings=None, dict_ready=None):
        current = self.settings if settings is None else settings
        ready = self.dict_ready if dict_ready is None else dict_ready
        return bool(current.api_url and current.model) or (current.offline_dict and ready)

    def trigger_selection(self):
        if (self.screenshot_timer or self.screen_picker or not self.settings.selection
                or (self.active is not None and self.active.mode == "screenshot")):
            return
        point = windows.cursor()
        if point is None:
            return
        window = windows.foreground_window()
        if not window or window in (self.hwnd, self.popup.hwnd):
            return
        self.selection_hotkey_token += 1
        token = self.selection_hotkey_token
        target = Target(point, window)
        wait_keys = ((self.selection_shortcut.mouse_button,)
                     if self.selection_shortcut.mouse_button is not None else ())

        def is_current():
            return (self.running and token == self.selection_hotkey_token
                    and not self.screenshot_timer and not self.screen_picker)

        def work():
            selection, error = None, ""
            if is_current():
                try:
                    selection = self.selection_reader.read_once(target, self.hwnd, is_current, wait_keys=wait_keys)
                except CaptureError as failure:
                    error = str(failure)
                except Exception:
                    error = "读取选中文字失败。"
            self.events.put(("selection_hotkey_read", token, target, selection, error))

        self.selection_worker.submit(work)

    def start_screenshot(self):
        if self.screenshot_timer or self.screen_picker:
            return
        if not self.settings.api_url or not self.settings.model:
            self.show_settings()
            self.view.status.set("请先配置翻译 API，再使用截图翻译。")
            return
        self.dismiss()
        self.reset_selection_input(clear_click_history=True)
        self.reset_hover()
        # Give the tray menu and any previous result time to clear from the screen.
        self.screenshot_timer = self.root.after(80, self.open_screen_picker)

    def open_screen_picker(self):
        self.screenshot_timer = None
        try:
            self.screen_picker = ScreenPicker(self.root, self.screenshot_selected, self.dismiss_shortcut)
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
        if selection is None:
            return
        self.dismiss()
        request = Request("screenshot", Target(selection.bounds[:2], 0), self.settings, selection.bounds)
        self.active = request
        self.waiting_for_translation = True
        loading = render_loading_overlay(selection.image, f"正在识别并翻译…  {self.dismiss_shortcut.label} 取消")
        self.popup.present_screenshot(selection.bounds, loading, "")

        def work():
            still_active = lambda: self.running and request is self.active
            if not still_active():
                return
            try:
                blocks = screenshot_blocks(selection.image, request.settings.ocr_language,
                                           still_active=still_active)
                if blocks is None or not still_active():
                    return
                translations = translate_blocks((block.text for block in blocks), request.settings,
                                                still_active=still_active)
                if translations is None or not still_active():
                    return
                image = compose_translation(selection.image, blocks, translations)
            except (CaptureError, TranslationError) as error:
                self.events.put(("screenshot_result", request, None, None, "", str(error)))
            except Exception:
                self.events.put(("screenshot_result", request, None, None, "", "无法生成截图译图，请重新截图。"))
            else:
                self.events.put(("screenshot_result", request, image, selection.image, "\n".join(translations), ""))

        self.translation_worker.submit(work)

    def lookup(self, request, text, settings):
        try:
            mode = request.mode if request is not None else None
            answer = translate(text, settings, annotate_pos=mode in {"hover", "selection"},
                               auto_zh_en=mode == "selection", use_cache=request is not None,
                               prefer_offline_dict=mode in {"hover", "selection"})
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
        self.dismiss()
        request = Request(mode, target, self.settings)
        self.active = request

        def work():
            if request is not self.active:
                return
            try:
                text, error = capture(target, request.settings), ""
            except CaptureError as failure:
                text, error = "", str(failure)
            except Exception:
                text, error = "", "读取屏幕文字失败。"
            self.events.put(("captured", request, text, error))

        self.capture_worker.submit(work)

    def process_events(self):
        while not self.events.empty():
            event, *values = self.events.get_nowait()
            if event == "hotkey":
                event = values[0]
                recorder = self.view.shortcut_recorder
                if recorder is not None:
                    shortcut = self.settings.global_shortcuts()[event]
                    recorder.record_key(shortcut.key, shortcut.modifiers)
                    continue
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
                self.view.status.set("托盘图标启动失败。关闭窗口将退出程序。")
            elif event == "captured":
                request, text, error = values
                if request is not self.active:
                    continue
                if error:
                    self.popup.present(request.target.point, TITLES[request.mode], text=error)
                elif text:
                    self.request_translation(request, text)
            elif event == "selection_checked":
                revision, selection, error = values
                self.selection_checking = False
                if revision == self.selection_revision:
                    if error:
                        self.view.status.set(error)
                    self.apply_selection(selection)
            elif event == "selection_hotkey_read":
                token, target, selection, error = values
                if (token != self.selection_hotkey_token or self.screenshot_timer or self.screen_picker
                        or (self.active is not None and self.active.mode == "screenshot")):
                    continue
                if error:
                    self.view.status.set(error)
                    continue
                if selection is None or not selection.text:
                    continue
                if not self.word_lookup_ready():
                    self.show_settings()
                    self.view.status.set("请先下载或导入离线词典，或配置翻译 API，再使用选中文本翻译。")
                    continue
                self.reset_selection_input(clear_click_history=True)
                self.dismiss()
                self.reset_hover()
                request = Request("selection", target, self.settings, live_selection=True)
                self.active = request
                self.selected = selection
                if len(selection.text) > TEXT_LIMIT:
                    self.popup.present(target.point, TITLES["selection"],
                                       text=f"选中文字超过 {TEXT_LIMIT} 字，请缩小选区。")
                else:
                    self.request_translation(request, selection.text)
            elif event == "translated":
                request, text, answer, error = values
                if request is None:
                    self.view.test_button.state(["!disabled"])
                    self.view.status.set(error or f"连接成功。测试译文：{answer[:120]}")
                elif request is self.active:
                    self.waiting_for_translation = False
                    self.popup.present(request.target.point, TITLES[request.mode], text, error, answer)
            elif event == "dict_progress":
                self.view.status.set(values[0])
            elif event == "dict_done":
                custom_path, count, error = values
                self.dict_busy = False
                self.view.set_dict_busy(False)
                if error:
                    self.view.status.set(error)
                else:
                    self.view.values["offline_dict"].set(True)
                    self.view.values["offline_dict_path"].set(custom_path)
                    if not self.settings_load_failed:
                        updated = replace(self.settings, offline_dict=True, offline_dict_path=custom_path)
                        try:
                            updated.save()
                        except (ValueError, OSError):
                            pass
                        else:
                            self.settings = updated
                    dict_ready, dict_count, dict_path = dictionary_summary(custom_path)
                    self.dict_ready = dict_ready
                    self.view.update_dict_status(dict_ready, dict_count, dict_path)
                    self.view.status.set(f"离线词典已就绪，共 {count:,} 词条。")
            elif event == "screenshot_result":
                request, image, original, answer, error = values
                if request is self.active:
                    self.waiting_for_translation = False
                    if image is not None:
                        self.popup.present_screenshot(request.screen_bounds, image, answer, original_image=original)
                    else:
                        self.popup.present(request.target.point, TITLES["screenshot"], text=error)

    def reset_hover(self):
        self.stationary = None
        self.hover_attempted = False

    def apply_selection(self, selection):
        if selection is None:
            return
        if not selection.text:
            self.selected = None
            if self.active and self.active.mode == "selection":
                self.dismiss()
                self.reset_hover()
            return
        if self.settings.selection_mode != "auto":
            return
        previous = self.selected
        self.selected = selection
        if previous and previous.target.window == selection.target.window and previous.text == selection.text:
            return
        replacing = self.active and self.active.mode == "selection" and self.popup.bounds
        if not replacing:
            self.dismiss()
        self.waiting_for_translation = False
        self.reset_hover()
        request = Request("selection", selection.target, self.settings, live_selection=True)
        self.active = request
        if len(selection.text) > TEXT_LIMIT:
            self.popup.present(selection.target.point, TITLES["selection"],
                               text=f"选中文字超过 {TEXT_LIMIT} 字，请缩小选区。")
        else:
            if replacing:
                self.popup.present(selection.target.point, TITLES["selection"], selection.text, "正在翻译…")
            self.request_translation(request, selection.text)

    def check_selection(self, point):
        auto_mode = self.settings.selection_mode == "auto"
        watch_active = (self.settings.selection_mode == "hotkey"
                        and self.active is not None and self.active.live_selection
                        and self.selected is not None)
        if (not self.settings.selection or (not auto_mode and not watch_active)
                or not self.word_lookup_ready()
                or self.view.shortcut_recorder is not None or self.screenshot_timer or self.screen_picker
                or (self.active and self.active.mode == "screenshot")):
            return
        now = monotonic()
        if self.selection_checking or self.left_down or now < self.selection_due:
            return
        self.selection_due = now + SELECTION_INTERVAL
        window = windows.foreground_window()
        target = Target(point, window) if window and window not in (self.hwnd, self.popup.hwnd) else None
        click, dragged = self.selection_click or (None, False)
        if click is not None and window == click.window:
            target = click
        else:
            dragged = False
        self.selection_click = None
        if target is None and self.selected is None:
            return

        self.selection_checking = True
        revision = self.selection_revision

        def is_current():
            return self.running and revision == self.selection_revision

        def work():
            selection, error = None, ""
            if is_current():
                try:
                    if auto_mode:
                        selection = self.selection_reader.update(target, dragged, self.hwnd, is_current)
                    else:
                        selection = self.selection_reader.check_active(is_current)
                except CaptureError as failure:
                    error = str(failure)
                except Exception:
                    error = "读取选中文字失败。"
            self.events.put(("selection_checked", revision, selection, error))

        self.selection_worker.submit(work)

    def reset_selection_hotkey(self, modifiers=None):
        if modifiers is None:
            modifiers = windows.modifiers_down()
        shortcut = self.selection_shortcut
        self.selection_hotkey_down = (
            shortcut.mouse_button is not None
            and modifiers == 0
            and windows.key_down(shortcut.mouse_button)
        )
        self.selection_tap_armed = False
        self.selection_tap_since = 0.0
        self.selection_tap_disqualified = modifiers != 0

    def poll_selection_hotkey(self, modifiers):
        if not (self.settings.selection and self.settings.selection_mode == "hotkey"):
            self.reset_selection_hotkey(modifiers)
            return False
        shortcut = self.selection_shortcut
        if shortcut.mouse_button is not None:
            down = modifiers == 0 and windows.key_down(shortcut.mouse_button)
            pressed = down and not self.selection_hotkey_down
            self.selection_hotkey_down = down
            return pressed
        if modifiers == 0:
            triggered = (
                self.selection_tap_armed
                and not self.selection_tap_disqualified
                and monotonic() - self.selection_tap_since < SELECTION_TAP_MAX
            )
            self.selection_tap_armed = False
            self.selection_tap_disqualified = False
            return triggered
        if (modifiers & ~shortcut.modifiers
                or any(windows.key_down(key) for key in SELECTION_TAP_BLOCKERS)):
            self.selection_tap_armed = False
            self.selection_tap_disqualified = True
            return False
        if not self.selection_tap_disqualified and modifiers == shortcut.modifiers and not self.selection_tap_armed:
            self.selection_tap_armed = True
            self.selection_tap_since = monotonic()
        elif self.selection_tap_armed and monotonic() - self.selection_tap_since >= SELECTION_TAP_MAX:
            self.selection_tap_armed = False
            self.selection_tap_disqualified = True
        return False

    @staticmethod
    def clipboard_dismiss_key_down(modifiers):
        if any(windows.key_down(key) for key in SELECTION_DISMISS_KEYS):
            return True
        if not (modifiers & 0x0004) and any(windows.key_down(key) for key in SELECTION_NAV_KEYS):
            return True
        return modifiers == 0x0002 and (windows.key_down(ord("X")) or windows.key_down(ord("V")))

    def update_gestures(self, point):
        left_down = windows.key_down(windows.VK_LEFT)
        modifiers = windows.modifiers_down()
        dismiss_down = modifiers == self.dismiss_shortcut.modifiers and windows.key_down(self.dismiss_shortcut.key)
        recorder = self.view.shortcut_recorder
        if recorder is not None:
            recorder.poll_mouse_buttons()
            self.left_down = left_down
            self.dismiss_down = dismiss_down
            self.reset_selection_hotkey(modifiers)
            return
        if dismiss_down and not self.dismiss_down:
            self.selection_hotkey_token += 1
            if self.screenshot_timer or self.screen_picker:
                self.cancel_screenshot()
            elif self.active is not None:
                if (self.settings.selection_mode == "hotkey"
                        or (self.selected is not None and self.selected.uses_clipboard)):
                    self.selected = None
                    self.reset_selection_input(clear_click_history=True)
                self.dismiss()
                self.hover_attempted = True
        self.dismiss_down = dismiss_down
        button_changed = left_down != self.left_down
        self.left_down = left_down
        if self.screenshot_timer or self.screen_picker or self.popup.menu_open:
            self.reset_selection_hotkey(modifiers)
            return
        if self.poll_selection_hotkey(modifiers):
            self.trigger_selection()
            return
        screenshot = self.active is not None and self.active.mode == "screenshot"
        selection = self.active is not None and self.active.live_selection
        if (selection and self.selected is not None and self.selected.uses_clipboard
                and self.clipboard_dismiss_key_down(modifiers)):
            self.selected = None
            self.reset_selection_input(clear_click_history=True)
            self.dismiss()
            selection = False
        if screenshot and not self.popup.bounds:
            return
        if self.popup.bounds:
            hovered_hwnd = windows.window_at(point)
            over_popup = (hovered_hwnd == self.popup.hwnd
                          or (hovered_hwnd and hovered_hwnd != self.hwnd
                              and windows.window_process(hovered_hwnd) == os.getpid()))
            if not screenshot and not selection and not self.popup.near(point):
                self.dismiss()
            elif self.drag is None and over_popup:
                self.reset_hover()
                return

        if button_changed and left_down:
            clipboard_selection = bool(selection and self.selected is not None and self.selected.uses_clipboard)
            if not selection or clipboard_selection:
                if clipboard_selection:
                    self.selected = None
                self.dismiss()
            self.reset_hover()
            self.reset_selection_input()
            hwnd = windows.window_at(point)
            track_drag = self.settings.selection and self.settings.selection_mode == "auto"
            if track_drag and hwnd and hwnd != self.hwnd:
                self.drag = Target(point, hwnd)
                now = monotonic()
                if (self.settings.selection_mode == "auto" and self.last_click is not None
                        and self.last_click[2] == hwnd
                        and now - self.last_click[0] <= DOUBLE_CLICK_TIME
                        and distance(self.last_click[1], point) <= DOUBLE_CLICK_RADIUS):
                    self.double_clicked = True
                self.last_click = (now, point, hwnd)
            else:
                self.drag = None
                self.last_click = None
        if self.drag and distance(self.drag.point, point) >= DRAG_RADIUS:
            self.dragged = True
        if left_down:
            return
        if self.drag:
            start = self.drag
            self.drag = None
            allow_copy = self.dragged or self.double_clicked
            foreground = windows.foreground_window()
            end_window = windows.window_at(point)
            target_window = None
            if foreground == start.window:
                target_window = start.window
            elif (foreground and foreground not in (self.hwnd, self.popup.hwnd)
                  and windows.window_process(foreground) == windows.window_process(start.window)):
                target_window = foreground
            elif end_window == start.window:
                target_window = start.window
            if target_window is not None:
                target = Target(point, target_window, start.point)
                self.selection_click = (target, allow_copy)
                self.selection_due = monotonic() + SELECTION_INPUT_DELAY
        if screenshot or selection or self.selection_click is not None:
            return
        if self.waiting_for_translation:
            if distance(self.active.target.point, point) <= PENDING_RESULT_RADIUS:
                return
            self.dismiss()
        if self.popup.bounds or not self.settings.hover_enabled or not self.word_lookup_ready():
            return
        if (self.active and self.active.mode == "hover"
                and distance(self.active.target.point, point) > HOVER_RADIUS):
            self.dismiss()
        if self.settings.hover == "alt":
            shortcut = self.hover_shortcut
            if (modifiers & shortcut.modifiers != shortcut.modifiers
                    or (shortcut.mouse_button is not None and not windows.key_down(shortcut.mouse_button))):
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

    def poll(self):
        if self.instance and self.instance.settings_requested():
            self.show_settings()
        point = windows.cursor()
        if point is not None:
            self.update_gestures(point)
            self.check_selection(point)
        self.process_events()
        if self.running:
            self.root.after(POLL_MS, self.poll)

    def close(self):
        self.running = False
        self.active = None
        self.cancel_screenshot()
        self.hotkey.close()
        self.tray.close()
        default_dictionary.close()
        self.root.destroy()
        if self.settings_owner:
            windows.destroy_window(self.settings_owner)


def smoke_test():
    """Verify core runtime modules load cleanly inside a packaged executable."""
    from dictionary import resolve_dict_path

    Settings().validate()
    resolve_dict_path()
    try:
        ocr_languages()
    except OSError:
        pass


def main():
    if "--smoke-test" in sys.argv[1:]:
        try:
            smoke_test()
        except BaseException as error:
            sys.stderr.write(f"Smoke test failed: {error}\n")
            raise SystemExit(1) from None
        return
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
