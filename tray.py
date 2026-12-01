"""The Windows notification icon and its menu."""

import threading

from PIL import Image, ImageDraw
from pystray import Icon, Menu, MenuItem

from windows import APP_NAME


def tray_image():
    image = Image.new("RGBA", (64, 64))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((2, 2, 61, 61), radius=14, fill="#175bb5")
    draw.rounded_rectangle((13, 14, 51, 42), radius=7, fill="white")
    draw.polygon([(20, 38), (20, 50), (32, 40)], fill="white")
    for x, y, width in ((20, 22, 24), (20, 30, 18)):
        draw.rounded_rectangle((x, y, x + width, y + 3), radius=2, fill="#175bb5")
    return image


class TrayIcon(Icon):
    def __init__(self, *args, **kwargs):
        self.menu_lock = threading.Lock()
        super().__init__(*args, **kwargs)

    def update_menu(self):
        with self.menu_lock:
            super().update_menu()


class Tray:
    def __init__(self, post, settings):
        self.post = post
        self.settings = settings
        self.stopping = threading.Event()
        self.icon = TrayIcon("Translater", tray_image(), APP_NAME, Menu(
            MenuItem("打开设置", lambda _icon, _item: post(("tray_settings",)), default=True),
            Menu.SEPARATOR,
            MenuItem("取词", lambda _icon, _item: post(("tray_toggle", "hover_enabled")),
                     checked=lambda _item: self.settings.hover_enabled),
            MenuItem("选中文本翻译", lambda _icon, _item: post(("tray_toggle", "selection")),
                     checked=lambda _item: self.settings.selection),
            MenuItem("截图翻译", lambda _icon, _item: post(("screenshot",))),
            Menu.SEPARATOR,
            MenuItem(f"退出 {APP_NAME}", lambda _icon, _item: post(("tray_exit",))),
        ))
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        try:
            self.icon.run(setup=self.show)
        finally:
            if not self.stopping.is_set():
                self.post(("tray_error",))

    def show(self, icon):
        if self.stopping.is_set():
            icon.stop()
            return
        try:
            icon.visible = True
        except Exception:
            icon.stop()

    def update_settings(self, settings):
        self.settings = settings
        self.icon.update_menu()

    def close(self):
        self.stopping.set()
        self.icon.stop()
        self.thread.join(timeout=1)
