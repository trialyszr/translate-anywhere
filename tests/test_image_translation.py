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


def test_compose_translation_flat_bg_erases_cleanly_without_smearing():
    # Blue text on solid off-white background; erasing must restore the exact flat background.
    bg = (240, 244, 248)
    image = Image.new("RGB", (300, 80), bg)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=22)
    draw.text((20, 20), "HelloWorld", fill=(20, 60, 140), font=font)
    bounds = draw.textbbox((20, 20), "HelloWorld", font=font)
    result = it.compose_translation(image, [it.TextBlock("HelloWorld", bounds, (bounds,))], ["Hi"])
    # Right half of original word (where "World" was) should be cleanly restored to exact bg.
    arr = np.asarray(result)
    mid_x = (bounds[0] + bounds[2]) // 2 + 12
    erased_region = arr[bounds[1]:bounds[3], mid_x:bounds[2]]
    assert (erased_region == np.array(bg, dtype=np.uint8)).all()


def test_compose_translation_gradient_bg_uses_localized_inpaint():
    grad = np.zeros((80, 300, 3), dtype=np.uint8)
    grad[:, :, 0] = np.linspace(180, 250, 300, dtype=np.uint8)[None, :]
    grad[:, :, 1] = np.linspace(190, 240, 300, dtype=np.uint8)[None, :]
    grad[:, :, 2] = 230
    image = Image.fromarray(grad)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=20)
    draw.text((20, 20), "Gradient", fill=(10, 10, 10), font=font)
    bounds = draw.textbbox((20, 20), "Gradient", font=font)
    result = it.compose_translation(image, [it.TextBlock("Gradient", bounds, (bounds,))], ["Hi"])
    assert len(changed_pixels(image, result))
    # Far corner of the gradient stays untouched.
    assert (np.asarray(image)[60:, 200:] == np.asarray(result)[60:, 200:]).all()


def test_compose_translation_recovers_line_when_one_word_has_noisy_border():
    image = Image.new("RGB", (320, 80), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=20)
    draw.text((20, 20), "Clean", fill="black", font=font)
    b1 = draw.textbbox((20, 20), "Clean", font=font)
    # Put high-contrast noise right around the border of the second word.
    rng = np.random.default_rng(7)
    arr = np.asarray(image).copy()
    arr[15:46, 115:195] = rng.integers(0, 256, (31, 80, 3), dtype=np.uint8)
    image = Image.fromarray(arr)
    draw = ImageDraw.Draw(image)
    draw.text((120, 20), "Noisy", fill="black", font=font)
    b2 = draw.textbbox((120, 20), "Noisy", font=font)
    block = it.TextBlock("Clean Noisy", (b1[0], min(b1[1], b2[1]), b2[2], max(b1[3], b2[3])), (b1, b2))
    result = it.compose_translation(image, [block], ["OK"])
    assert len(changed_pixels(image, result))


def test_compose_translation_expands_into_clean_space_for_longer_text():
    image = Image.new("RGB", (300, 80), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=18)
    draw.text((20, 25), "OK", fill="black", font=font)
    bounds = draw.textbbox((20, 25), "OK", font=font)
    # "Configuration Settings" is far wider than "OK", so it must expand cleanly to the right.
    result = it.compose_translation(image, [it.TextBlock("OK", bounds, (bounds,))], ["Configuration"])
    changed = changed_pixels(image, result)
    assert len(changed)
    assert changed[:, 1].max() > bounds[2]


def test_compose_translation_uses_pill_fallback_on_noisy_background():
    rng = np.random.default_rng(42)
    noisy = Image.fromarray(rng.integers(0, 256, (100, 300, 3), dtype=np.uint8))
    bounds = (20, 20, 90, 42)
    result = it.compose_translation(noisy, [it.TextBlock("Title", bounds, (bounds,))], ["标题翻译"])
    assert len(changed_pixels(noisy, result))


def test_merge_paragraphs_joins_aligned_lines_and_respects_boundaries():
    b1 = it.TextBlock("This is the first", (20, 10, 220, 28), ((20, 10, 220, 28),))
    b2 = it.TextBlock("line of a para-", (20, 34, 210, 52), ((20, 34, 210, 52),))
    b3 = it.TextBlock("graph here.", (20, 58, 120, 76), ((20, 58, 120, 76),))
    merged = it.merge_paragraphs([b1, b2, b3])
    assert len(merged) == 1
    assert merged[0].text == "This is the first line of a paragraph here."
    assert merged[0].bounds == (20, 10, 220, 76)
    assert len(merged[0].words) == 3

    # CJK lines join without extra spaces.
    c1 = it.TextBlock("这是第一行中文", (20, 10, 180, 28), ((20, 10, 180, 28),))
    c2 = it.TextBlock("第二行紧接其后", (20, 34, 180, 52), ((20, 34, 180, 52),))
    assert it.merge_paragraphs([c1, c2])[0].text == "这是第一行中文第二行紧接其后"

    # Bullet items and separate columns are not merged.
    bullet1 = it.TextBlock("- First item", (20, 10, 150, 28), ((20, 10, 150, 28),))
    bullet2 = it.TextBlock("- Second item", (20, 32, 160, 50), ((20, 32, 160, 50),))
    assert len(it.merge_paragraphs([bullet1, bullet2])) == 2

    col_left = it.TextBlock("Left column text", (20, 10, 140, 28), ((20, 10, 140, 28),))
    col_right = it.TextBlock("Right column text", (260, 10, 390, 28), ((260, 10, 390, 28),))
    assert len(it.merge_paragraphs([col_left, col_right])) == 2

    # Horizontal divider line prevents merging across sections.
    img = np.full((90, 260, 3), 255, dtype=np.uint8)
    img[32:34, 10:250] = 0
    s1 = it.TextBlock("Section one text", (20, 10, 220, 28), ((20, 10, 220, 28),))
    s2 = it.TextBlock("Section two text", (20, 38, 220, 56), ((20, 38, 220, 56),))
    assert len(it.merge_paragraphs([s1, s2], pixels=img)) == 2


def test_render_loading_overlay_preserves_size_and_dims_image():
    base = Image.new("RGB", (320, 120), "white")
    overlay = it.render_loading_overlay(base, "正在识别并翻译…")
    assert overlay.size == base.size and overlay.mode == "RGB"
    assert np.asarray(overlay).mean() < np.asarray(base).mean()
    # Very small screenshots should not crash.
    tiny = Image.new("RGB", (16, 12), "white")
    assert it.render_loading_overlay(tiny).size == tiny.size


def test_merge_paragraphs_rejoins_split_row_and_drops_overlapping_duplicates():
    # Reproduce the MIT License scenario: line 2 split into left and right fragments
    # plus a duplicate cropped fragment overlapping line 3's right side.
    line1 = it.TextBlock("THE SOFTWARE IS PROVIDED AS IS", (20, 10, 420, 28), ((20, 10, 420, 28),))
    line2_left = it.TextBlock("FITNESS AND NONINFRINGEMENT.", (20, 34, 280, 52), ((20, 34, 280, 52),))
    line2_right = it.TextBlock("IN NO EVENT SHALL", (305, 34, 420, 52), ((305, 34, 420, 52),))
    line3 = it.TextBlock("AUTHORS BE LIABLE FOR DAMAGES", (20, 58, 420, 76), ((20, 58, 420, 76),))
    dup = it.TextBlock("DAPA GES", (340, 59, 418, 75), ((340, 59, 418, 75),))

    merged = it.merge_paragraphs([line1, line2_left, line2_right, line3, dup])
    assert len(merged) == 1
    assert "NONINFRINGEMENT. IN NO EVENT SHALL" in merged[0].text
    assert "DAPA GES" not in merged[0].text


def test_compose_translation_never_draws_overlapping_blocks():
    image = Image.new("RGB", (300, 100), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=18)
    draw.text((20, 20), "Outer block text", fill="black", font=font)
    outer = draw.textbbox((20, 20), "Outer block text", font=font)
    inner = (outer[0] + 40, outer[1], outer[2], outer[3])
    blocks = [
        it.TextBlock("Outer block text", outer, (outer,)),
        it.TextBlock("Duplicate inner", inner, (inner,)),
    ]
    single = it.compose_translation(image, [blocks[0]], ["外层译文"])
    both = it.compose_translation(image, blocks, ["外层译文", "不应重叠绘制"])
    assert (np.asarray(single) == np.asarray(both)).all()


def test_wrap_text_avoids_leading_closing_punctuation(font):
    text = "测试文档文件（本软件）副本"
    width = int(font.getlength("测试文档文件（本软件")) + 1
    lines = it.wrap_text(text, font, width, 4)
    assert lines is not None and len(lines) >= 2
    assert not lines[1].startswith("）")


def test_multiline_paragraph_keeps_original_font_scale_and_top_alignment():
    # A 4-line paragraph with 14px original words translated into a short single line
    # must stay near 14px height and top-aligned rather than inflating to fill 90px height.
    image = Image.new("RGB", (320, 130), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=14)
    words = []
    for row in range(4):
        y = 15 + row * 22
        draw.text((20, y), "original english line", fill="black", font=font)
        words.append(draw.textbbox((20, y), "original english line", font=font))
    bounds = (min(w[0] for w in words), min(w[1] for w in words),
              max(w[2] for w in words), max(w[3] for w in words))
    block = it.TextBlock("original english text", bounds, tuple(words))

    result = it.compose_translation(image, [block], ["简短译文"])
    arr = np.asarray(result)
    dark = np.argwhere(arr.min(axis=2) < 120)
    assert len(dark)
    # Rendered text stays near the top of the paragraph and does not inflate into the bottom half.
    assert dark[:, 0].min() <= bounds[1] + 6
    assert dark[:, 0].max() < bounds[1] + 35


def test_merge_paragraphs_splits_after_short_sentence_ending_line():
    # Paragraph 1 ends with a short line finishing with a period; Paragraph 2 starts right below.
    p1_l1 = it.TextBlock("This is the full first line of paragraph one", (20, 10, 320, 26), ((20, 10, 320, 26),))
    p1_l2 = it.TextBlock("ending here.", (20, 30, 110, 46), ((20, 30, 110, 46),))
    p2_l1 = it.TextBlock("Second paragraph starts right below.", (20, 52, 310, 68), ((20, 52, 310, 68),))
    merged = it.merge_paragraphs([p1_l1, p1_l2, p2_l1])
    assert len(merged) == 2
    assert merged[0].text == "This is the full first line of paragraph one ending here."
    assert merged[1].text == "Second paragraph starts right below."


def test_merge_paragraphs_preserves_colored_indented_and_colon_lists():
    image = Image.new("RGB", (400, 180), (225, 225, 225))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=22)
    items = [
        ("Three stages:", (20, 15), (30, 30, 30)),
        ("Recovery", (55, 50), (0, 50, 220)),
        ("Recrystallization", (55, 85), (200, 50, 0)),
        ("Grain Growth", (55, 120), (170, 0, 0)),
    ]
    blocks = []
    for text, pos, color in items:
        draw.text(pos, text, fill=color, font=font)
        box = draw.textbbox(pos, text, font=font)
        blocks.append(it.TextBlock(text, box, (box,)))
    merged = it.merge_paragraphs(blocks, pixels=np.asarray(image))
    assert [block.text for block in merged] == [text for text, _, _ in items]
