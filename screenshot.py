"""Select a rectangle from a frozen image of the Windows desktop."""

from dataclasses import dataclass
import tkinter as tk

from PIL import Image, ImageEnhance, ImageGrab, ImageTk

import windows


@dataclass(frozen=True)
class ScreenSelection:
    image: Image.Image
    bounds: tuple[int, int, int, int]


class ScreenPicker:
    def __init__(self, root, done, dismiss_shortcut):
        self.done = done
        self.dismiss_shortcut = dismiss_shortcut
        self.left, self.top = windows.virtual_screen_origin()
        self.image = ImageGrab.grab(all_screens=True)
        self.width, self.height = self.image.size
        self.start = None
        self.preview_timer = None
        self.selection_photo = None

        self.window = tk.Toplevel(root)
        self.window.withdraw()
        self.window.title(f"{windows.APP_NAME} · 截图选区")
        self.window.overrideredirect(True)
        self.window.attributes("-toolwindow", True)
        self.window.attributes("-topmost", True)
        self.window.geometry(f"{self.width}x{self.height}+0+0")
        self.canvas = tk.Canvas(self.window, highlightthickness=0, borderwidth=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        dimmed = ImageEnhance.Brightness(self.image).enhance(0.58)
        self.photo = ImageTk.PhotoImage(dimmed, master=self.window)
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        self.reveal = self.canvas.create_image(0, 0, anchor="nw")
        self.outline = self.canvas.create_rectangle(0, 0, 0, 0, outline="#3896ff", width=2, state="hidden")

        point = windows.cursor() or (self.left, self.top)
        left, top, right, _ = windows.monitor_rect(point)
        hint_x, hint_y = (left + right) // 2 - self.left, top - self.top + 26
        hint = self.canvas.create_text(hint_x, hint_y,
                                       text=f"拖动框选要翻译的区域    {dismiss_shortcut.label} 取消",
                                       fill="white", font=("Microsoft YaHei UI", 12))
        x0, y0, x1, y1 = self.canvas.bbox(hint)
        background = self.canvas.create_rectangle(x0 - 13, y0 - 6, x1 + 13, y1 + 6,
                                                  fill="#182638", width=0)
        self.canvas.tag_lower(background, hint)
        self.hint = (hint, background)

        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.release)
        self.window.bind("<KeyPress>", self.key_pressed)
        self.window.bind("<Button-3>", lambda _event: self.cancel())
        self.window.update_idletasks()
        self.window.deiconify()
        hwnd = windows.root_window(self.window.winfo_id())
        windows.show_popup(hwnd, self.left, self.top, self.width, self.height)
        self.canvas.focus_force()

    def key_pressed(self, event):
        if (event.keycode == self.dismiss_shortcut.key
                and windows.modifiers_down() == self.dismiss_shortcut.modifiers):
            self.cancel()
            return "break"

    def point(self, event):
        x = min(max(event.x, 0), self.width)
        y = min(max(event.y, 0), self.height)
        return x, y

    def bounds(self, point):
        x0, y0 = self.start
        x1, y1 = point
        return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)

    def draw_selection(self, x0, y0, x1, y1):
        if x1 == x0 or y1 == y0:
            self.canvas.itemconfigure(self.reveal, image="")
            self.canvas.itemconfigure(self.outline, state="hidden")
            self.selection_photo = None
            return
        region = self.image.crop((x0, y0, x1, y1))
        self.selection_photo = ImageTk.PhotoImage(region, master=self.window)
        self.canvas.coords(self.reveal, x0, y0)
        self.canvas.itemconfigure(self.reveal, image=self.selection_photo)
        self.canvas.coords(self.outline, x0, y0, x1, y1)
        self.canvas.itemconfigure(self.outline, state="normal")

    def press(self, event):
        self.start = self.point(event)
        for item in self.hint:
            self.canvas.itemconfigure(item, state="hidden")
        self.drag(event)

    def drag(self, event):
        if self.start is not None:
            self.preview_point = self.point(event)
            if self.preview_timer is None:
                self.preview_timer = self.canvas.after(16, self.paint_preview)

    def paint_preview(self):
        self.preview_timer = None
        if self.start is not None:
            self.draw_selection(*self.bounds(self.preview_point))

    def release(self, event):
        if self.start is None:
            return
        point = self.point(event)
        x0, y0, x1, y1 = self.bounds(point)
        self.start = None
        if x1 - x0 < 8 or y1 - y0 < 8:
            self.draw_selection(0, 0, 0, 0)
            for item in self.hint:
                self.canvas.itemconfigure(item, state="normal")
            return
        selection = ScreenSelection(self.image.crop((x0, y0, x1, y1)),
                                    (self.left + x0, self.top + y0, self.left + x1, self.top + y1))
        self.finish(selection)

    def cancel(self):
        self.finish(None)

    def finish(self, selection):
        if self.preview_timer is not None:
            self.canvas.after_cancel(self.preview_timer)
        self.window.destroy()
        self.done(selection)
