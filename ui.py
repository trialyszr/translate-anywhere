"""The settings window and the non-activating translation card."""

from dataclasses import asdict
import re
import tkinter as tk
from tkinter import filedialog, font, ttk

from PIL import ImageTk

import windows
from clipboard import ClipboardError, copy_image
from shortcuts import DEFAULT_SHORTCUTS, HOVER_MOUSE_BUTTONS, KEY_MODIFIERS, MODIFIERS, Shortcut, modifier_label
from translator import PART_OF_SPEECH, Settings

BACKGROUND = "#f4f6fa"
INK = "#182638"
MUTED = "#55667c"
ACCENT = "#175bb5"
BORDER = "#b8c8dc"
FONT = "Microsoft YaHei UI"
HEADWORD_FONT = "Georgia"
HOVER_MODES = {"按住快捷键悬停": "alt", "直接悬停": "always"}
SELECTION_MODES = {"选中后自动翻译": "auto", "选中后按快捷键翻译": "hotkey"}
CJK_TEXT = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
SHORTCUT_HINT = "点击后直接按键。悬停取词和选中文本翻译也支持录入鼠标侧键。"
# Tk reports these modifiers in the state of each Windows key event.
TK_MODIFIER_MASKS = {"Shift": 0x0001, "Ctrl": 0x0004, "Alt": 0x20000}
WIN_MODIFIER, WIN_KEYS = MODIFIERS["Win"]


class ShortcutRecorder(ttk.Button):
    def __init__(self, parent, value, hint, *, hover=False, global_key=False):
        super().__init__(parent, textvariable=value, command=self.start)
        self.value = value
        self.hint = hint
        self.hover = hover
        self.global_key = global_key
        self.recording = False
        self.held_modifiers = 0
        self.win_keys_down = set()
        self.mouse_buttons_down = set()
        self.bind("<KeyPress>", self.press)
        self.bind("<KeyRelease>", self.release)
        self.bind("<FocusOut>", lambda _event: self.stop())
        self.bind("<Unmap>", lambda _event: self.stop())

    def start(self):
        if self.recording:
            self.stop()
            return
        self.focus_set()
        self.recording = True
        self.held_modifiers = 0
        self.win_keys_down.clear()
        if self.hover:
            self.mouse_buttons_down = {key for key in HOVER_MOUSE_BUTTONS.values() if windows.key_down(key)}
        self.configure(textvariable="", text="请按下快捷键…")
        self.hint.set(SHORTCUT_HINT)

    def stop(self):
        if self.recording:
            self.recording = False
            self.configure(textvariable=self.value)
            self.hint.set(SHORTCUT_HINT)

    def poll_mouse_buttons(self):
        if not self.hover:
            return
        for label, key in HOVER_MOUSE_BUTTONS.items():
            if not windows.key_down(key):
                self.mouse_buttons_down.discard(key)
            elif key not in self.mouse_buttons_down:
                self.complete(label)
                return

    def press(self, event):
        if not self.recording:
            return
        key = event.keycode
        if key in WIN_KEYS:
            self.win_keys_down.add(key)
        modifier = KEY_MODIFIERS.get(key, 0)
        flags = modifier | sum(MODIFIERS[name][0] for name, mask in TK_MODIFIER_MASKS.items()
                               if event.state & mask)
        if self.win_keys_down:
            flags |= WIN_MODIFIER
        if modifier:
            self.held_modifiers = flags
            label = modifier_label(flags)
            self.configure(text=label if self.hover else f"{label} + …")
        else:
            self.record_key(key, flags)
        return "break"

    def release(self, event):
        if not self.recording:
            return
        self.win_keys_down.discard(event.keycode)
        if self.hover and self.held_modifiers and event.keycode in KEY_MODIFIERS:
            self.complete(modifier_label(self.held_modifiers))
        return "break"

    def record_key(self, key, flags):
        if self.hover:
            self.held_modifiers = 0
            self.configure(text="请按下快捷键…")
            self.hint.set("可使用 Ctrl、Alt、Shift、Win 的组合，或单独使用鼠标侧键。")
            return
        try:
            label = Shortcut.from_keys(key, flags, global_key=self.global_key).label
        except ValueError as error:
            self.hint.set(str(error))
        else:
            self.complete(label)

    def complete(self, label):
        self.value.set(label)
        self.stop()


class SettingsView:
    def __init__(self, root, settings, languages, save, test, clipboard,
                 import_dict=None, download_dict=None):
        self.root = root
        self._import_dict = import_dict
        root.title(f"{windows.APP_NAME} · 设置")
        root.configure(background=BACKGROUND)
        default_font = font.nametofont("TkDefaultFont")
        default_font.configure(family=FONT, size=10)
        font.nametofont("TkTextFont").configure(family=FONT, size=10)
        wrap_length = default_font.measure("0" * 40)
        style = ttk.Style(root)
        style.configure("Primary.TButton", font=(FONT, 10, "bold"), padding=(12, 5))

        page = ttk.Frame(root, padding=(14, 12))
        page.grid(sticky="nsew")
        root.rowconfigure(0, weight=1)
        root.columnconfigure(0, weight=1)
        page.rowconfigure(0, weight=1)
        page.columnconfigure(0, weight=1)

        tabs = ttk.Notebook(page)
        tabs.grid(sticky="nsew", pady=(0, 10))
        api = ttk.Frame(tabs, padding=(12, 10))
        input_box = ttk.Frame(tabs, padding=(12, 10))
        shortcut_page = ttk.Frame(tabs, padding=(12, 10))
        for tab, label in ((api, "翻译 API"), (input_box, "触发方式"), (shortcut_page, "快捷键")):
            tab.columnconfigure(1, weight=1)
            tabs.add(tab, text=label)

        self.values = {name: (tk.BooleanVar(value=value) if isinstance(value, bool)
                              else tk.StringVar(value=value))
                       for name, value in asdict(settings).items()}
        for row, (label, name) in enumerate((("API 地址", "api_url"), ("模型", "model"),
                                              ("API 密钥", "api_key"), ("目标语言", "target"))):
            ttk.Label(api, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=3)
            ttk.Entry(api, textvariable=self.values[name], show="●" if name == "api_key" else "",
                      width=30).grid(row=row, column=1, sticky="ew", pady=3)
        ttk.Label(api, text="支持 OpenAI 兼容接口。密钥可留空。", foreground=MUTED).grid(
            row=4, column=1, sticky="w", pady=(3, 0))

        self.hover_label = tk.StringVar(value=next(k for k, v in HOVER_MODES.items() if v == settings.hover))
        self.selection_mode_label = tk.StringVar(
            value=next(k for k, v in SELECTION_MODES.items() if v == settings.selection_mode)
        )
        self.ocr_label = tk.StringVar(value=settings.ocr_language or "自动")
        toggles = ttk.Frame(input_box)
        toggles.grid(row=0, column=0, columnspan=2, sticky="w", pady=3)
        ttk.Checkbutton(toggles, text="开启取词", variable=self.values["hover_enabled"]).pack(side="left")
        ttk.Checkbutton(toggles, text="翻译选中文本", variable=self.values["selection"]).pack(side="left", padx=(18, 0))
        ttk.Label(input_box, text="取词方式").grid(row=1, column=0, sticky="w", padx=(0, 12), pady=3)
        ttk.Combobox(input_box, textvariable=self.hover_label, values=list(HOVER_MODES),
                     state="readonly", width=20).grid(row=1, column=1, sticky="w", pady=3)
        ttk.Label(input_box, text="选中文本方式").grid(row=2, column=0, sticky="w", padx=(0, 12), pady=3)
        ttk.Combobox(input_box, textvariable=self.selection_mode_label, values=list(SELECTION_MODES),
                     state="readonly", width=20).grid(row=2, column=1, sticky="w", pady=3)
        ttk.Checkbutton(input_box, text="取不到文字时使用本地 OCR", variable=self.values["ocr"]).grid(
            row=3, column=0, columnspan=2, sticky="w", pady=3)
        ttk.Label(input_box, text="OCR 语言").grid(row=4, column=0, sticky="w", padx=(0, 12), pady=3)
        ttk.Combobox(input_box, textvariable=self.ocr_label, values=["自动", *languages],
                     state="readonly", width=20).grid(row=4, column=1, sticky="w", pady=3)
        ttk.Separator(input_box, orient="horizontal").grid(
            row=5, column=0, columnspan=2, sticky="ew", pady=(8, 6))
        ttk.Checkbutton(input_box, text="取词和选中英文单词优先使用本地离线词典",
                        variable=self.values["offline_dict"]).grid(
            row=6, column=0, columnspan=2, sticky="w", pady=3)
        ttk.Label(input_box, text="词典文件").grid(row=7, column=0, sticky="w", padx=(0, 12), pady=3)
        dict_row = ttk.Frame(input_box)
        dict_row.grid(row=7, column=1, sticky="ew", pady=3)
        ttk.Entry(dict_row, textvariable=self.values["offline_dict_path"]).pack(
            side="left", fill="x", expand=True)
        self.import_dict_button = ttk.Button(dict_row, text="导入…", command=self.choose_dict)
        self.import_dict_button.pack(side="left", padx=(6, 0))
        self.download_dict_button = ttk.Button(dict_row, text="下载 ECDICT", command=download_dict)
        self.download_dict_button.pack(side="left", padx=(6, 0))
        self.dict_status = tk.StringVar()
        ttk.Label(input_box, textvariable=self.dict_status, foreground=MUTED,
                  wraplength=wrap_length).grid(row=8, column=0, columnspan=2, sticky="w", pady=(2, 0))

        self.shortcut_inputs = []
        shortcut_hint = tk.StringVar(value=SHORTCUT_HINT)
        for row, (label, name) in enumerate((
                ("截图翻译", "screenshot_hotkey"),
                ("剪贴板翻译", "clipboard_hotkey"),
                ("选中文本翻译", "selection_hotkey"),
                ("悬停取词", "hover_modifier"),
                ("取消 / 收起", "dismiss_hotkey"))):
            ttk.Label(shortcut_page, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=3)
            recorder = ShortcutRecorder(
                shortcut_page, self.values[name], shortcut_hint,
                hover=name in {"hover_modifier", "selection_hotkey"},
                global_key=name in {"screenshot_hotkey", "clipboard_hotkey"},
            )
            recorder.grid(row=row, column=1, sticky="ew", pady=3)
            self.shortcut_inputs.append(recorder)
        ttk.Label(shortcut_page, textvariable=shortcut_hint,
                  foreground=MUTED, wraplength=wrap_length).grid(
            row=5, columnspan=2, sticky="w", pady=(6, 8))
        ttk.Button(shortcut_page, text="恢复默认快捷键", command=self.reset_shortcuts).grid(
            row=6, columnspan=2, sticky="w")

        commands = ttk.Frame(page)
        commands.grid(sticky="ew")
        ttk.Button(commands, text="保存设置", style="Primary.TButton", command=save).pack(side="left")
        self.test_button = ttk.Button(commands, text="测试连接", command=test)
        self.test_button.pack(side="left", padx=8)
        ttk.Button(commands, text="翻译剪贴板", command=clipboard).pack(side="right")
        self.status = tk.StringVar()
        self.hotkey_hint = tk.StringVar()
        self.screenshot_hint = tk.StringVar()
        self.selection_hint = tk.StringVar()
        ttk.Label(page, textvariable=self.status, foreground=ACCENT, wraplength=wrap_length).grid(
            sticky="w", pady=(9, 4))
        ttk.Label(page, textvariable=self.hotkey_hint, foreground=MUTED, wraplength=wrap_length).grid(sticky="w")
        ttk.Label(page, textvariable=self.screenshot_hint, foreground=MUTED, wraplength=wrap_length).grid(sticky="w")
        ttk.Label(page, textvariable=self.selection_hint, foreground=MUTED, wraplength=wrap_length).grid(sticky="w")
        ttk.Label(page, text="关闭窗口后，程序会在托盘继续运行。", foreground=MUTED).grid(
            sticky="w", pady=(3, 0))
        root.update_idletasks()
        root.minsize(page.winfo_reqwidth(), page.winfo_reqheight())

    @property
    def shortcut_recorder(self):
        return next((recorder for recorder in self.shortcut_inputs if recorder.recording), None)

    def reset_shortcuts(self):
        for recorder in self.shortcut_inputs:
            recorder.stop()
        for name, value in DEFAULT_SHORTCUTS.items():
            self.values[name].set(value)

    def choose_dict(self):
        if self._import_dict is None:
            return
        selected = filedialog.askopenfilename(
            parent=self.root,
            title="选择 ECDICT 词典文件",
            filetypes=[("ECDICT 词典", "*.db *.sqlite *.sqlite3 *.csv *.zip"), ("所有文件", "*.*")],
        )
        if selected:
            self._import_dict(selected)

    def set_dict_busy(self, busy):
        state = ["disabled"] if busy else ["!disabled"]
        self.import_dict_button.state(state)
        self.download_dict_button.state(state)

    def update_dict_status(self, ready, count, path):
        if ready:
            self.dict_status.set(f"离线词典已就绪（{count:,} 词条，留空路径使用默认位置；未收录时回退 API）。")
        else:
            self.dict_status.set(f"未安装离线词典（默认路径：{path}）。可下载 ECDICT 或导入本地文件。")

    def update_shortcut_hints(self, bindings, conflicts, selection_mode="auto", selection_label=""):
        clipboard = bindings["clipboard"].label
        screenshot = bindings["screenshot"].label
        self.hotkey_hint.set(f"剪贴板快捷键 {clipboard} 不可用，可点击「翻译剪贴板」。"
                             if "clipboard" in conflicts else f"复制后按 {clipboard} 可翻译剪贴板。")
        self.screenshot_hint.set(f"截图快捷键 {screenshot} 不可用，可从托盘菜单启动。"
                                 if "screenshot" in conflicts else f"截图翻译：{screenshot}，或从托盘菜单启动。")
        if selection_mode == "hotkey" and selection_label:
            self.selection_hint.set(f"选中文字后按 {selection_label} 翻译。")
        else:
            self.selection_hint.set("选中文字后自动翻译（可在「触发方式」中改为按键触发）。")

    def settings(self):
        values = {name: var.get().strip() if isinstance(var, tk.StringVar) else var.get()
                  for name, var in self.values.items()}
        values["hover"] = HOVER_MODES[self.hover_label.get()]
        values["selection_mode"] = SELECTION_MODES[self.selection_mode_label.get()]
        language = self.ocr_label.get()
        values["ocr_language"] = "" if language == "自动" else language
        result = Settings(**values)
        result.validate()
        return result


class Popup:
    PANEL_PADDING = 18
    BODY_COLUMNS = 40
    MAX_BODY_ROWS = 11
    CORNER_RADIUS = 8

    def __init__(self, root):
        self.window = tk.Toplevel(root)
        self.window.title(f"{windows.APP_NAME} · 翻译结果")
        self.window.withdraw()
        self.window.overrideredirect(True)
        self.window.configure(background=BORDER, highlightthickness=0)
        self.window.attributes("-topmost", True)
        self.window.geometry("+0+0")
        self.window.update_idletasks()
        self.hwnd = windows.root_window(self.window.winfo_id())
        windows.nonactivating_popup(self.hwnd)
        self.bounds = None
        self.answer = ""
        self.anchor = None
        self.screenshot = False
        self.screenshot_photo = None
        self.original_photo = None
        self.screenshot_image = None
        self.menu_open = False
        self.screenshot_menu = tk.Menu(self.window, tearoff=False)
        self.screenshot_label = tk.Label(self.window, borderwidth=0, highlightthickness=0, padx=0, pady=0)
        self.screenshot_label.bind("<ButtonPress-1>", self.show_original_screenshot)
        self.screenshot_label.bind("<ButtonRelease-1>", self.show_translated_screenshot)
        self.screenshot_label.bind("<Leave>", self.show_translated_screenshot)
        self.dpi = 96
        self.panel = tk.Frame(self.window, bg="white")
        self.panel.pack(fill="both", expand=True)

        self.title = tk.Label(self.panel, bg="white", fg=INK, padx=0, pady=0,
                              justify="left", anchor="w")
        self.title.pack(fill="x")
        self.rule = tk.Frame(self.panel, bg=BORDER)
        self.rule.pack(fill="x")

        self.body_frame = tk.Frame(self.panel, bg="white")
        self.body_frame.pack(fill="both", expand=True)
        self.body_font = font.Font(root=self.window, family=FONT)
        self.label_font = font.Font(root=self.window, family=FONT, weight="bold")
        self.body = tk.Text(self.body_frame, width=self.BODY_COLUMNS, height=1,
                            font=self.body_font, fg=INK, bg="white",
                            borderwidth=0, highlightthickness=0, padx=0, pady=0,
                            wrap="word", cursor="arrow", takefocus=0)
        self.body.pack(side="left", fill="both", expand=True)
        self.body.tag_configure("part_of_speech", foreground=ACCENT, font=self.label_font)
        self.body.tag_configure("phonetic", foreground=MUTED)
        self.scroll = ttk.Scrollbar(self.body_frame, orient="vertical", command=self.body.yview)
        self.body.configure(yscrollcommand=self.scroll.set)

        self.footer = tk.Frame(self.panel, bg="white")
        self.copy_button = tk.Button(self.footer, text="复制译文", bg=BACKGROUND, fg=ACCENT,
                                     activebackground=BORDER, activeforeground=ACCENT,
                                     bd=0, cursor="hand2", command=self.copy)
        self.copy_button.pack(side="right")
        self.window.bind("<Button-3>", self.open_screenshot_menu)
        self.screenshot_label.bind("<Button-3>", self.open_screenshot_menu)

    def scaled(self, pixels):
        return max(1, round(pixels * self.dpi / 96))

    def font_size(self, points):
        # Negative Tk font sizes are device pixels, independent of global Tk scaling.
        return -max(1, round(points * self.dpi / 72))

    def prepare(self, x, y, width, height, geometry=""):
        # Move the transparent window to the target monitor before measuring its content.
        self.window.attributes("-alpha", 0.0)
        windows.nonactivating_popup(self.hwnd)
        self.window.geometry(geometry)
        self.window.deiconify()
        windows.show_popup(self.hwnd, x, y, width, height)
        self.window.update_idletasks()
        self.dpi = windows.window_dpi(self.hwnd) or round(self.window.winfo_fpixels("1i")) or 96

    def set_body(self, content, columns):
        self.body.configure(state="normal", width=columns, height=1, spacing2=self.scaled(3),
                            wrap="char" if CJK_TEXT.search(content) else "word")
        self.body.delete("1.0", "end")
        self.body.insert("1.0", content)
        self.body.configure(state="disabled")

    def configure_copy(self):
        self.copy_button.configure(text="复制译文", font=(FONT, self.font_size(9), "bold"),
                                   padx=self.scaled(9), pady=self.scaled(3))

    def present(self, anchor, title, source="", text="", answer=""):
        self.answer = answer
        self.screenshot = False
        self.screenshot_label.pack_forget()
        self.panel.pack(fill="both", expand=True)
        left, top, right, bottom = windows.monitor_rect(anchor, work_area=True)
        self.prepare(left, top, min(64, right - left), min(64, bottom - top))
        self.title.pack(fill="x", before=self.body_frame)
        self.rule.pack(fill="x", before=self.body_frame)

        border = self.scaled(1)
        padding = self.scaled(self.PANEL_PADDING)
        self.panel.pack_configure(padx=border, pady=border)
        self.panel.configure(padx=padding, pady=self.scaled(12))
        self.rule.configure(height=border)
        self.rule.pack_configure(pady=(self.scaled(9), self.scaled(10)))
        self.body_font.configure(size=self.font_size(11))
        self.label_font.configure(size=self.font_size(10))
        character_width = self.body_font.measure("0")
        available_width = right - left - 2 * (padding + border) - self.scroll.winfo_reqwidth()
        columns = max(1, min(self.BODY_COLUMNS, available_width // character_width))
        preview = " ".join(source.split())
        headline = preview if len(preview) <= 140 else preview[:140] + "…"
        compact_headword = bool(preview) and len(preview) <= 26
        headline_family = HEADWORD_FONT if compact_headword and preview.isascii() else FONT
        secondary_source = bool(preview) and not compact_headword
        self.title.configure(text=headline or title, wraplength=columns * character_width,
                             fg=MUTED if secondary_source else INK,
                             font=(headline_family, self.font_size(19 if compact_headword else 11),
                                   "normal" if secondary_source else "bold"))
        if answer:
            self.configure_copy()
            self.footer.pack(side="top", fill="x", pady=(self.scaled(9), 0))
        else:
            self.footer.pack_forget()

        self.set_body(answer or text, columns)
        indent = 0
        for number, line in enumerate(answer.splitlines(), 1):
            if number == 1 and "/" in line and line.rstrip().endswith("/"):
                self.body.tag_add("phonetic", "1.0", "1.end")
                continue
            prefix = PART_OF_SPEECH.match(line)
            if prefix:
                self.body.tag_add("part_of_speech", f"{number}.0", f"{number}.{prefix.end()}")
                self.body.tag_add("definition", f"{number}.0", f"{number}.end")
                indent = max(indent, self.label_font.measure(prefix.group()))
        self.body.tag_configure("definition", lmargin2=indent, spacing3=self.scaled(7), wrap="char")
        self.scroll.pack_forget()
        self.window.update_idletasks()
        # The text widget must have its full measuring width before counting wrapped rows.
        windows.show_popup(self.hwnd, left, top, self.window.winfo_reqwidth(),
                           self.window.winfo_reqheight())
        self.window.update_idletasks()
        line_height = self.body_font.metrics("linespace")
        pixels = self.body.count("1.0", "end", "update", "ypixels") or 0
        lines = max(1, (pixels + line_height - 1) // line_height)
        fixed_height = self.window.winfo_reqheight() - self.body.winfo_reqheight()
        row_limit = max(1, min(self.MAX_BODY_ROWS, (bottom - top - fixed_height) // line_height))
        self.body.configure(height=min(row_limit, lines))
        if lines > row_limit:
            self.scroll.pack(side="right", fill="y")
        self.window.update_idletasks()
        width, height = self.window.winfo_reqwidth(), self.window.winfo_reqheight()
        x = min(max(anchor[0] + self.scaled(14), left), max(left, right - width))
        y = max(top, anchor[1] + self.scaled(20))
        if y + height > bottom:
            y = max(top, anchor[1] - height - self.scaled(12))
        windows.show_popup(self.hwnd, x, y, width, height)
        radius = self.scaled(self.CORNER_RADIUS)
        windows.round_window(self.hwnd, width, height, radius)
        # The inset panel needs its own curve to leave the border visible at the corners.
        windows.round_window(self.panel.winfo_id(), width - 2 * border, height - 2 * border,
                             radius - border)
        self.window.attributes("-alpha", 1.0)
        self.bounds = (x, y, x + width, y + height)
        self.anchor = anchor
        self.body.yview_moveto(0)

    def present_screenshot(self, bounds, image, answer, original_image=None):
        self.answer = answer
        self.screenshot = True
        self.screenshot_image = image if original_image is not None else None
        left, top, right, bottom = bounds
        width, height = right - left, bottom - top
        self.prepare(left, top, width, height, f"{width}x{height}")
        windows.clear_window_region(self.hwnd)
        self.panel.pack_forget()
        self.screenshot_photo = ImageTk.PhotoImage(image, master=self.window)
        self.original_photo = (ImageTk.PhotoImage(original_image, master=self.window)
                               if original_image is not None else None)
        self.screenshot_label.configure(image=self.screenshot_photo)
        self.screenshot_label.pack(fill="both", expand=True)
        self.window.update_idletasks()
        windows.show_popup(self.hwnd, left, top, width, height)
        self.bounds = bounds
        self.anchor = (left, top)
        self.window.attributes("-alpha", 1.0)

    def near(self, point):
        if self.bounds is None:
            return False
        x, y = point
        left, top, right, bottom = self.bounds
        ax, ay = self.anchor
        return (min(left, ax) - 45 <= x <= max(right, ax) + 45
                and min(top, ay) - 55 <= y <= max(bottom, ay) + 55)

    def hide(self):
        self.window.withdraw()
        if self.screenshot_photo is not None or self.original_photo is not None:
            self.screenshot_label.configure(image="")
            self.screenshot_photo = None
            self.original_photo = None
        self.screenshot_image = None
        self.menu_open = False
        self.bounds = None
        self.anchor = None
        self.answer = ""

    def copy(self):
        if self.answer:
            self.window.clipboard_clear()
            self.window.clipboard_append(self.answer)
            self.copy_button.configure(text="已复制")

    def show_original_screenshot(self, _event):
        if self.screenshot and self.original_photo is not None and not self.menu_open:
            self.screenshot_label.configure(image=self.original_photo)

    def show_translated_screenshot(self, _event):
        if self.screenshot and self.screenshot_photo is not None:
            self.screenshot_label.configure(image=self.screenshot_photo)

    def copy_screenshot_image(self):
        if self.screenshot_image is None:
            return
        try:
            copy_image(self.screenshot_image, self.hwnd)
        except ClipboardError:
            pass

    def save_screenshot_image(self):
        image = self.screenshot_image
        if image is None:
            return
        self.menu_open = True
        try:
            path = filedialog.asksaveasfilename(
                parent=self.window,
                title="保存截图译图",
                defaultextension=".png",
                initialfile="translation.png",
                filetypes=[("PNG 图片", "*.png"), ("JPEG 图片", "*.jpg;*.jpeg"), ("所有文件", "*.*")],
            )
            if path:
                image.save(path)
        except OSError:
            pass
        finally:
            self.window.after(80, self._clear_menu_open)

    def _clear_menu_open(self):
        self.menu_open = False

    def open_screenshot_menu(self, event):
        if not self.screenshot or (not self.answer and self.screenshot_image is None):
            return
        self.show_translated_screenshot(None)
        self.screenshot_menu.delete(0, "end")
        if self.answer:
            self.screenshot_menu.add_command(label="复制译文", command=self.copy)
        if self.screenshot_image is not None:
            self.screenshot_menu.add_command(label="复制译图", command=self.copy_screenshot_image)
            self.screenshot_menu.add_command(label="保存译图…", command=self.save_screenshot_image)
        if self.original_photo is not None:
            self.screenshot_menu.add_separator()
            self.screenshot_menu.add_command(label="按住左键可对照原图", state="disabled")
        self.menu_open = True
        try:
            self.screenshot_menu.tk_popup(event.x_root, event.y_root)
        finally:
            self.screenshot_menu.grab_release()
            self.window.after(80, self._clear_menu_open)
        return "break"
