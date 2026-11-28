"""The settings window and the non-activating translation card."""

from dataclasses import asdict
import re
import tkinter as tk
from tkinter import font, ttk

import windows
from translator import Settings

BACKGROUND = "#f4f6fa"
INK = "#182638"
MUTED = "#55667c"
ACCENT = "#175bb5"
BORDER = "#b8c8dc"
FONT = "Microsoft YaHei UI"
HEADWORD_FONT = "Georgia"
HOVER_MODES = {"按住 Alt 悬停": "alt", "直接悬停": "always"}
PART_OF_SPEECH = re.compile(
    r"^(?:adj|adv|aux|art|conj|det|interj|num|pron|prep|n|v|vi|vt)\.[ \t]+", re.IGNORECASE
)
CJK_TEXT = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


class SettingsView:
    def __init__(self, root, settings, languages, save, test, clipboard):
        self.root = root
        root.title("随译 · 取词与划词")
        root.attributes("-toolwindow", True)
        root.configure(background=BACKGROUND)
        root.minsize(490, 460)
        font.nametofont("TkDefaultFont").configure(family=FONT, size=10)
        font.nametofont("TkTextFont").configure(family=FONT, size=10)
        style = ttk.Style(root)
        style.configure("Primary.TButton", font=(FONT, 10, "bold"), padding=(14, 6))

        page = ttk.Frame(root, padding=(26, 20, 26, 20))
        page.grid(sticky="nsew")
        root.rowconfigure(0, weight=1)
        root.columnconfigure(0, weight=1)
        page.columnconfigure(0, weight=1)
        ttk.Label(page, text="随译", font=(FONT, 22, "bold"), foreground=INK).grid(sticky="w")

        api = ttk.LabelFrame(page, text="翻译 API", padding=(12, 10))
        api.grid(sticky="ew", pady=(14, 10))
        api.columnconfigure(1, weight=1)
        self.values = {name: (tk.BooleanVar(value=value) if isinstance(value, bool)
                              else tk.StringVar(value=value))
                       for name, value in asdict(settings).items()}
        for row, (label, name) in enumerate((("API 地址", "api_url"), ("模型", "model"),
                                              ("API 密钥", "api_key"), ("目标语言", "target"))):
            ttk.Label(api, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=4)
            ttk.Entry(api, textvariable=self.values[name], show="●" if name == "api_key" else "",
                      width=37).grid(row=row, column=1, sticky="ew", pady=4)
        ttk.Label(api, text="支持 OpenAI 兼容接口。密钥可留空。", foreground=MUTED).grid(
            row=4, column=1, sticky="w", pady=(3, 0))

        input_box = ttk.LabelFrame(page, text="触发方式", padding=(12, 10))
        input_box.grid(sticky="ew", pady=(0, 10))
        input_box.columnconfigure(1, weight=1)
        self.hover_label = tk.StringVar(value=next((k for k, v in HOVER_MODES.items()
                                                   if v == settings.hover), "按住 Alt 悬停"))
        self.ocr_label = tk.StringVar(value=settings.ocr_language or "自动")
        toggles = ttk.Frame(input_box)
        toggles.grid(row=0, column=0, columnspan=2, sticky="w", pady=4)
        ttk.Checkbutton(toggles, text="开启取词", variable=self.values["hover_enabled"]).pack(side="left")
        ttk.Checkbutton(toggles, text="开启划词", variable=self.values["selection"]).pack(side="left", padx=(18, 0))
        ttk.Label(input_box, text="取词方式").grid(row=1, column=0, sticky="w", padx=(0, 12), pady=4)
        ttk.Combobox(input_box, textvariable=self.hover_label, values=list(HOVER_MODES),
                     state="readonly", width=18).grid(row=1, column=1, sticky="w", pady=4)
        ttk.Checkbutton(input_box, text="取不到文字时使用本地 OCR", variable=self.values["ocr"]).grid(
            row=2, column=0, columnspan=2, sticky="w", pady=4)
        ttk.Label(input_box, text="OCR 语言").grid(row=3, column=0, sticky="w", pady=4)
        ttk.Combobox(input_box, textvariable=self.ocr_label, values=["自动", *languages],
                     state="readonly", width=18).grid(row=3, column=1, sticky="w", pady=4)

        commands = ttk.Frame(page)
        commands.grid(sticky="ew")
        ttk.Button(commands, text="保存设置", style="Primary.TButton", command=save).pack(side="left")
        self.test_button = ttk.Button(commands, text="测试连接", command=test)
        self.test_button.pack(side="left", padx=8)
        ttk.Button(commands, text="翻译剪贴板", command=clipboard).pack(side="right")
        self.status = tk.StringVar()
        self.hotkey_hint = tk.StringVar(value="复制后按 Ctrl + Shift + Y 可翻译剪贴板。")
        self.screenshot_hint = tk.StringVar(value="截图翻译：Ctrl + Alt + D，或从托盘菜单启动。")
        ttk.Label(page, textvariable=self.status, foreground=ACCENT, wraplength=440).grid(
            sticky="w", pady=(9, 4))
        ttk.Label(page, textvariable=self.hotkey_hint, foreground=MUTED, wraplength=440).grid(sticky="w")
        ttk.Label(page, textvariable=self.screenshot_hint, foreground=MUTED, wraplength=440).grid(sticky="w")
        ttk.Label(page, text="关闭窗口后，随译会在托盘继续运行。", foreground=MUTED).grid(
            sticky="w", pady=(3, 0))

    def settings(self):
        values = {name: var.get().strip() if isinstance(var, tk.StringVar) else var.get()
                  for name, var in self.values.items()}
        values["hover"] = HOVER_MODES[self.hover_label.get()]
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
        self.window.title("随译 · 翻译结果")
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
        self.scroll = ttk.Scrollbar(self.body_frame, orient="vertical", command=self.body.yview)
        self.body.configure(yscrollcommand=self.scroll.set)

        self.footer = tk.Frame(self.panel, bg="white")
        self.copy_button = tk.Button(self.footer, text="复制译文", bg=BACKGROUND, fg=ACCENT,
                                     activebackground=BORDER, activeforeground=ACCENT,
                                     bd=0, cursor="hand2", command=self.copy)
        self.copy_button.pack(side="right")

    def scaled(self, pixels):
        return max(1, round(pixels * self.dpi / 96))

    def font_size(self, points):
        # Negative Tk font sizes are device pixels, independent of global Tk scaling.
        return -max(1, round(points * self.dpi / 72))

    def present(self, anchor, title, source="", text="", answer=""):
        self.answer = answer
        left, top, right, bottom = windows.monitor_rect(anchor, work_area=True)
        # Move the transparent window to the target monitor before measuring its content.
        self.window.attributes("-alpha", 0.0)
        windows.nonactivating_popup(self.hwnd)
        self.window.deiconify()
        windows.show_popup(self.hwnd, left, top, min(64, right - left), min(64, bottom - top))
        self.window.update_idletasks()
        self.dpi = windows.window_dpi(self.hwnd) or round(self.window.winfo_fpixels("1i")) or 96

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
            self.copy_button.configure(text="复制译文", font=(FONT, self.font_size(9), "bold"),
                                       padx=self.scaled(9), pady=self.scaled(3))
            self.footer.pack(fill="x", pady=(self.scaled(9), 0))
        else:
            self.footer.pack_forget()

        content = answer or text
        self.body.configure(state="normal", width=columns, height=1, spacing2=self.scaled(3),
                            wrap="char" if CJK_TEXT.search(content) else "word")
        self.body.delete("1.0", "end")
        self.body.insert("1.0", content)
        indent = 0
        for number, line in enumerate(answer.splitlines(), 1):
            prefix = PART_OF_SPEECH.match(line)
            if prefix:
                self.body.tag_add("part_of_speech", f"{number}.0", f"{number}.{prefix.end()}")
                self.body.tag_add("definition", f"{number}.0", f"{number}.end")
                indent = max(indent, self.label_font.measure(prefix.group()))
        self.body.tag_configure("definition", lmargin2=indent, spacing3=self.scaled(7), wrap="char")
        self.body.configure(state="disabled")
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
        self.bounds = None
        self.anchor = None
        self.answer = ""

    def copy(self):
        if self.answer:
            self.window.clipboard_clear()
            self.window.clipboard_append(self.answer)
            self.copy_button.configure(text="已复制")
