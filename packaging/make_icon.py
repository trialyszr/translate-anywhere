"""Generate the multi-resolution Windows application icon (.ico)."""

from pathlib import Path
import sys

from PIL import Image, ImageDraw

ICON_SIZES = [(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)]


def render_app_icon(size=256):
    scale = size / 64.0
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    def s(value):
        return round(value * scale)

    draw.rounded_rectangle((s(2), s(2), s(61), s(61)), radius=s(14), fill="#175bb5")
    draw.rounded_rectangle((s(13), s(14), s(51), s(42)), radius=s(7), fill="white")
    draw.polygon([(s(20), s(38)), (s(20), s(50)), (s(32), s(40))], fill="white")
    for x, y, width in ((20, 22, 24), (20, 30, 18)):
        draw.rounded_rectangle((s(x), s(y), s(x + width), s(y + 3)), radius=max(1, s(2)), fill="#175bb5")
    return image


def save_icon(output_path):
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    base = render_app_icon(256)
    base.save(target, format="ICO", sizes=ICON_SIZES)
    return target


if __name__ == "__main__":
    destination = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build/app.ico")
    print(save_icon(destination))
