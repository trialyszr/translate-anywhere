import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

import image_translation as it


def draw_word(text, *, rule=None, underline=False):
    """Draw black text on white; return the image and the word's bounding box."""
    image = Image.new("RGB", (300, 80), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=20)
    draw.text((20, 20), text, fill="black", font=font)
    left, top, right, bottom = draw.textbbox((20, 20), text, font=font)
    if underline:
        draw.line((left, bottom, right, bottom), fill=(0, 0, 200), width=1)
        bottom += 1
    if rule is not None:
        draw.line((0, rule, image.width - 1, rule), fill=(200, 0, 0), width=2)
    return image, (left, top, right, bottom)


def changed_pixels(before, after):
    return np.argwhere((np.asarray(before) != np.asarray(after)).any(axis=2))


@pytest.fixture
def font():
    return it.image_font(14)


def test_image_font_falls_back_without_windows_fonts(font):
    assert isinstance(font, ImageFont.FreeTypeFont)


def test_wrap_text_breaks_on_spaces(font):
    width = int(max(font.getlength(word) for word in ("hello", "world", "foo"))) + 2
    assert width < font.getlength("world foo")
    assert it.wrap_text("hello world foo", font, width, 5) == ["hello", "world", "foo"]
    assert it.wrap_text("line one\nline two", font, 500, 5) == ["line one", "line two"]


@pytest.mark.parametrize(("text", "width", "max_lines"), [
    ("hello", 1, 5),            # Not even one character fits.
    ("a b c d e f", 10, 2),     # Needs more lines than allowed.
])
def test_wrap_text_reports_overflow(font, text, width, max_lines):
    assert it.wrap_text(text, font, width, max_lines) is None


def test_render_block_fits_text_or_gives_up():
    layer = it.render_block("translated", (120, 24), (10, 20, 30))
    assert layer.mode == "RGBA" and layer.size == (120, 24)
    alpha = np.asarray(layer.getchannel("A"))
    assert alpha.any()
    assert set(map(tuple, np.asarray(layer)[alpha == 255][:, :3])) == {(10, 20, 30)}
    assert it.render_block("long text here", (2, 2), (0, 0, 0)) is None


def test_word_mask_finds_ink_colour_and_rejects_noise():
    image, bounds = draw_word("Hello")
    mask, protected, color = it.word_mask(np.asarray(image), bounds)
    left, top, right, bottom = bounds
    assert mask.shape == protected.shape == (bottom - top, right - left)
    assert mask.any() and color == (0, 0, 0)

    noisy = np.random.default_rng(0).integers(0, 256, (80, 300, 3), dtype=np.uint8)
    assert it.word_mask(noisy, bounds) is None


def test_compose_translation_only_changes_the_text_region():
    image, bounds = draw_word("Hello", rule=60)
    result = it.compose_translation(image, [it.TextBlock("Hello", bounds, (bounds,))], ["Hi"])
    changed = changed_pixels(image, result)
    assert len(changed)
    left, top, right, bottom = bounds
    (min_y, min_x), (max_y, max_x) = changed.min(axis=0), changed.max(axis=0)
    assert left <= min_x and max_x < right and top <= min_y and max_y < bottom
    # The separator rule below the text survives untouched.
    assert (np.asarray(image)[60:62] == np.asarray(result)[60:62]).all()


def test_compose_translation_keeps_underlines():
    image, bounds = draw_word("Underlined", underline=True)
    result = it.compose_translation(image, [it.TextBlock("Underlined", bounds, (bounds,))], ["XY"])
    left, _, right, bottom = bounds
    underline = np.s_[bottom - 1, left:right]
    assert len(changed_pixels(image, result))
    assert (np.asarray(image)[underline] == np.asarray(result)[underline]).all()


def test_compose_translation_skips_unchanged_text_and_returns_a_copy():
    image, bounds = draw_word("Hello")
    result = it.compose_translation(image, [it.TextBlock("Hello", bounds, (bounds,))], ["Hello"])
    assert result is not image
    assert not len(changed_pixels(image, result))


def test_compose_translation_requires_one_translation_per_block():
    image, bounds = draw_word("Hello")
    with pytest.raises(ValueError):
        it.compose_translation(image, [it.TextBlock("Hello", bounds, (bounds,))], [])
