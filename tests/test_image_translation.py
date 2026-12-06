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


def test_protect_block_rules_ignores_yellow_highlight_pill():
    image = Image.new("RGB", (420, 90), (224, 224, 224))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((110, 24, 300, 62), radius=10, fill=(239, 208, 131))
    font = ImageFont.load_default(size=24)
    draw.text((30, 26), "the covalent bonds are", fill=(0, 0, 0), font=font)
    pixels = np.asarray(image)
    structure = np.zeros(pixels.shape[:2], dtype=np.uint8)
    it.protect_block_rules(pixels, (30, 22, 380, 60), structure)
    assert structure.sum() == 0


def test_highlighted_line_erases_cleanly_without_grey_smudge_or_ghost_stems(monkeypatch):
    grey = (224, 224, 224)
    yellow = (239, 208, 131)
    teal = (0, 140, 140)
    image = Image.new("RGB", (520, 140), grey)
    draw = ImageDraw.Draw(image)
    # Teal frame around the highlighted line (like a slide callout box)
    draw.rectangle((14, 14, 504, 108), outline=teal, width=3)
    # Yellow highlighter bar slightly lower than ascender tops so top 2px of capitals poke into grey
    draw.rounded_rectangle((120, 44, 385, 84), radius=10, fill=yellow)
    font = ImageFont.load_default(size=26)
    word_specs = [
        ("1.", (36, 40)),
        ("the", (72, 40)),
        ("limited", (130, 40)),
        ("bonds", (255, 40)),
        ("strong", (400, 40)),
    ]
    word_boxes = []
    for word, pos in word_specs:
        draw.text(pos, word, fill=(0, 0, 0), font=font)
        word_boxes.append(draw.textbbox(pos, word, font=font))
    bounds = (
        min(b[0] for b in word_boxes),
        min(b[1] for b in word_boxes),
        max(b[2] for b in word_boxes),
        max(b[3] for b in word_boxes),
    )
    block = it.TextBlock("1. the limited bonds strong", bounds, tuple(word_boxes))

    # Inspect pure erasure before text pasting.
    monkeypatch.setattr(it, "render_block", lambda text, size, color, **kw: Image.new("RGBA", size, (0, 0, 0, 0)))
    erased = np.asarray(it.compose_translation(image, [block], ["翻译结果"]))

    for box in word_boxes:
        patch = erased[box[1]:box[3], box[0]:box[2]]
        assert int((patch.max(axis=2) < 120).sum()) == 0
    # Yellow pill interior stays yellow (not painted grey).
    pill_mid = erased[52:76, 135:370]
    assert np.median(pill_mid, axis=(0, 1))[2] < 165
    # Grey background under 'the' stays grey (not painted yellow).
    grey_word = erased[48:72, 74:112]
    assert np.max(np.abs(np.median(grey_word, axis=(0, 1)) - np.array(grey))) < 10
    # Teal border remains untouched.
    orig = np.asarray(image)
    teal_mask = (orig[:, :, 0] < 30) & (orig[:, :, 1] > 120) & (orig[:, :, 2] > 120)
    assert np.array_equal(erased[teal_mask], orig[teal_mask])


def test_same_row_blocks_with_different_ink_colors_do_not_merge():
    image = Image.new("RGB", (520, 80), (224, 224, 224))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((14, 18, 230, 56), radius=10, fill=(239, 208, 131))
    font = ImageFont.load_default(size=22)
    draw.text((22, 22), "Crystalline", fill=(0, 0, 0), font=font)
    b1 = draw.textbbox((22, 22), "Crystalline", font=font)
    draw.text((260, 22), "Plastic occurs", fill=(180, 0, 0), font=font)
    b2 = draw.textbbox((260, 22), "Plastic occurs", font=font)
    blocks = [
        it.TextBlock("Crystalline", b1, (b1,)),
        it.TextBlock("Plastic occurs", b2, (b2,)),
    ]
    merged = it.merge_paragraphs(blocks, pixels=np.asarray(image))
    assert [block.text for block in merged] == ["Crystalline", "Plastic occurs"]


def test_white_text_on_dark_badge_erases_cleanly(monkeypatch):
    badge = (24, 52, 92)
    image = Image.new("RGB", (260, 80), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((20, 20, 170, 58), radius=8, fill=badge)
    font = ImageFont.load_default(size=22)
    draw.text((34, 26), "Status", fill=(255, 255, 255), font=font)
    box = draw.textbbox((34, 26), "Status", font=font)
    block = it.TextBlock("Status", box, (box,))

    monkeypatch.setattr(it, "render_block", lambda text, size, color, **kw: Image.new("RGBA", size, (0, 0, 0, 0)))
    erased = np.asarray(it.compose_translation(image, [block], ["状态"]))
    inside = erased[box[1]:box[3], box[0]:box[2]]
    assert int((inside.min(axis=2) > 180).sum()) == 0
    assert np.max(np.abs(np.median(inside, axis=(0, 1)) - np.array(badge))) < 10
    # Outer white margin outside the badge stays white.
    assert np.all(erased[5:15, 20:170] == 255)


def test_join_block_texts_handles_cjk_punctuation_and_dehyphenate():
    assert it.join_block_texts("第一句。", "第二句") == "第一句。第二句"
    assert it.join_block_texts("测试", "（说明）") == "测试（说明）"
    assert it.join_block_texts("para-", "graph") == "paragraph"
    assert it.join_block_texts("foo-", "bar", dehyphenate=False) == "foo- bar"
    assert it.join_block_texts("使用", "Python") == "使用 Python"


def test_inpaint_clusters_keeps_distant_regions_separate_and_disjoint(monkeypatch):
    grad = np.zeros((220, 460, 3), dtype=np.uint8)
    grad[:, :, 0] = np.linspace(140, 240, 460, dtype=np.uint8)[None, :]
    grad[:, :, 1] = np.linspace(160, 230, 220, dtype=np.uint8)[:, None]
    grad[:, :, 2] = 210
    image = Image.fromarray(grad)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=20)
    draw.text((16, 16), "TopLeft", fill=(10, 10, 10), font=font)
    b1 = draw.textbbox((16, 16), "TopLeft", font=font)
    draw.text((340, 170), "BotRight", fill=(10, 10, 10), font=font)
    b2 = draw.textbbox((340, 170), "BotRight", font=font)
    blocks = [it.TextBlock("TopLeft", b1, (b1,)), it.TextBlock("BotRight", b2, (b2,))]

    inpaint_shapes = []
    real_inpaint = it.cv2.inpaint

    def spy_inpaint(src, mask, radius, flags):
        inpaint_shapes.append(src.shape[:2])
        return real_inpaint(src, mask, radius, flags)

    monkeypatch.setattr(it.cv2, "inpaint", spy_inpaint)
    result = it.compose_translation(image, blocks, ["左上", "右下"])
    assert len(changed_pixels(image, result))
    assert len(inpaint_shapes) == 2
    assert all(h < 120 and w < 220 for h, w in inpaint_shapes)

    # Verify transitive bounding-box merging produces strictly pairwise-disjoint clusters.
    dummy = lambda box: it._WordAnalysis(box, box, np.ones((1, 1), np.uint8),
                                         np.zeros((1, 1), np.uint8), (0, 0, 0), (255, 255, 255), 20.0)
    clusters = it._inpaint_clusters([
        dummy((10, 60, 40, 80)),
        dummy((50, 10, 90, 30)),
        dummy((65, 35, 85, 65)),
    ], (120, 120))
    rois = [roi for roi, _ in clusters]
    for i, first in enumerate(rois):
        for second in rois[i + 1:]:
            assert not it._boxes_overlap(first, second)


def test_pill_fallback_shifts_inward_near_edges_and_respects_occupied():
    rng = np.random.default_rng(123)
    noisy = Image.fromarray(rng.integers(0, 256, (100, 300, 3), dtype=np.uint8))
    pixels = np.asarray(noisy)
    # Near bottom-right corner with very narrow remaining width.
    bounds = (260, 82, 296, 98)
    pill, box = it._render_pill_fallback(pixels, bounds, "配置参数设置", max_points=16)
    assert pill is not None
    assert box[0] < bounds[0] and box[2] <= 300
    assert box[1] <= bounds[1] and box[3] <= 100
    assert box[0] <= bounds[0] and box[2] >= bounds[2]

    # Respect an occupied block on the same row to the left.
    occupied = [(10, 80, 200, 98)]
    pill2, box2 = it._render_pill_fallback(pixels, bounds, "配置参数设置", max_points=16, occupied=occupied)
    assert pill2 is not None
    assert not it._boxes_overlap(box2, occupied[0])
    assert box2[0] >= 202 and box2[2] <= 300


def draw_rotated_text(image, text, center, angle, *, fill="black", font_size=22):
    """Draw text rotated clockwise by `angle` degrees centered at `center`; return its OrientedBox."""
    font = ImageFont.load_default(size=font_size)
    scratch = Image.new("RGBA", (1, 1))
    x0, y0, x1, y1 = ImageDraw.Draw(scratch).textbbox((0, 0), text, font=font)
    w, h = max(1, x1 - x0), max(1, y1 - y0)
    pad = 2
    layer = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    ImageDraw.Draw(layer).text((pad - x0, pad - y0), text, fill=fill, font=font)
    rotated = layer.rotate(-angle, resample=Image.Resampling.BICUBIC, expand=True)
    left = int(round(center[0] - rotated.width / 2.0))
    top = int(round(center[1] - rotated.height / 2.0))
    image.paste(rotated, (left, top), rotated)
    return (float(center[0]), float(center[1]), float(w + 2 * pad), float(h + 2 * pad), float(angle))


def test_expand_rotate_and_map_deskewed_blocks_round_trip():
    image = Image.new("RGB", (600, 180), (226, 226, 226))
    o_left = draw_rotated_text(image, "Recovery", (110, 80), 30.0, fill=(0, 40, 220))
    o_right = draw_rotated_text(image, "Growth", (490, 80), 30.0, fill=(180, 0, 0))
    gray = np.asarray(image.convert("L"))
    deskewed, matrix = it.expand_rotate_gray(gray, 30.0)
    assert deskewed.shape[0] > gray.shape[0]

    # Map original centers forward through `matrix`, create horizontal local boxes, then map back.
    local_blocks = []
    for label, obox in (("Recovery", o_left), ("Growth", o_right)):
        cx, cy, w, h, _ = obox
        lx = matrix[0, 0] * cx + matrix[0, 1] * cy + matrix[0, 2]
        ly = matrix[1, 0] * cx + matrix[1, 1] * cy + matrix[1, 2]
        box = (int(round(lx - w / 2)), int(round(ly - h / 2)),
               int(round(lx + w / 2)), int(round(ly + h / 2)))
        assert 0 <= box[0] < box[2] <= deskewed.shape[1]
        assert 0 <= box[1] < box[3] <= deskewed.shape[0]
        local_blocks.append(it.TextBlock(label, box, (box,)))

    mapped = it.map_deskewed_blocks(local_blocks, matrix, 30.0, gray.shape)
    assert len(mapped) == 2
    for expected, actual in zip((o_left, o_right), mapped):
        assert actual.oriented_bounds is not None
        assert abs(actual.angle - 30.0) < 0.1
        assert abs(actual.oriented_bounds[0] - expected[0]) <= 1.5
        assert abs(actual.oriented_bounds[1] - expected[1]) <= 1.5
        assert abs(actual.oriented_bounds[2] - expected[2]) <= 2.0
        assert abs(actual.oriented_bounds[3] - expected[3]) <= 2.0


def test_unrecovered_oriented_regions_detects_slanted_and_vertical_text():
    image = Image.new("RGB", (520, 260), (235, 235, 235))
    draw = ImageDraw.Draw(image)
    # Thin horizontal and vertical chart axes that must be ignored.
    draw.line((40, 220, 480, 220), fill=(40, 40, 40), width=2)
    draw.line((60, 20, 60, 220), fill=(40, 40, 40), width=2)
    # Already-recognized horizontal title.
    font = ImageFont.load_default(size=22)
    draw.text((160, 16), "Horizontal Title", fill=(20, 20, 20), font=font)
    h_box = draw.textbbox((160, 16), "Horizontal Title", font=font)
    existing = [it.TextBlock("Horizontal Title", h_box, (h_box,))]

    # Unrecovered slanted and vertical labels.
    draw_rotated_text(image, "SlantedLabel", (280, 130), 30.0, fill=(200, 50, 0), font_size=24)
    draw_rotated_text(image, "VerticalAxis", (26, 120), -90.0, fill=(0, 50, 180), font_size=22)

    regions = it.unrecovered_oriented_regions(np.asarray(image.convert("L")), existing)
    assert len(regions) == 2
    angles = sorted(abs(r[4]) for r in regions)
    assert 20.0 <= angles[0] <= 40.0
    assert angles[1] >= 80.0


def test_merge_paragraphs_and_compose_slanted_colored_labels(monkeypatch):
    bg = (224, 224, 224)
    image = Image.new("RGB", (680, 200), bg)
    o_rec = draw_rotated_text(image, "Recovery", (120, 82), 30.0, fill=(0, 50, 220), font_size=26)
    o_rcr = draw_rotated_text(image, "Recrystallization", (360, 108), 30.0, fill=(200, 60, 0), font_size=26)
    o_g1 = draw_rotated_text(image, "Grain", (505, 62), 30.0, fill=(170, 0, 0), font_size=26)
    o_g2 = draw_rotated_text(image, "Growth", (600, 117), 30.0, fill=(170, 0, 0), font_size=26)

    rgb = np.asarray(image)
    raw = []
    for text, obox in (("Recovery", o_rec), ("Recrystallization", o_rcr), ("Grain", o_g1), ("Growth", o_g2)):
        aabb = it.oriented_box_aabb(obox, rgb.shape[:2])
        raw.append(it.TextBlock(text, aabb, (aabb,), angle=30.0, oriented_bounds=obox, oriented_words=(obox,)))

    merged = it.merge_paragraphs(raw, pixels=rgb)
    assert sorted(b.text for b in merged) == ["Grain Growth", "Recovery", "Recrystallization"]
    assert all(abs(b.angle - 30.0) < 0.5 for b in merged)

    # Pure erasure leaves zero colored/dark ink behind.
    real_render = it.render_block
    monkeypatch.setattr(it, "render_block", lambda text, size, color, **kw: Image.new("RGBA", size, (0, 0, 0, 0)))
    erased = np.asarray(it.compose_translation(image, merged, ["X"] * len(merged)))
    residual = int((np.max(np.abs(erased.astype(np.int16) - np.array(bg, dtype=np.int16)), axis=2) > 20).sum())
    assert residual == 0

    # Full rotated rendering preserves all 3 distinct ink colors along the slanted labels.
    monkeypatch.setattr(it, "render_block", real_render)
    mapping = {"Recovery": "Recover", "Recrystallization": "Recryst", "Grain Growth": "Grains"}
    rendered = np.asarray(it.compose_translation(image, merged, [mapping[b.text] for b in merged]))
    # Blue ink exists on the left, orange in the middle, dark red on the right.
    assert ((rendered[:, :230, 2] > 160) & (rendered[:, :230, 0] < 80)).any()
    assert ((rendered[:, 230:470, 0] > 160) & (rendered[:, 230:470, 2] < 80)).any()
    assert ((rendered[:, 470:, 0] > 130) & (rendered[:, 470:, 1] < 60)).any()


def test_compose_translation_handles_vertical_90_deg_text_on_gradient():
    grad = np.zeros((240, 140, 3), dtype=np.uint8)
    grad[:, :, 0] = np.linspace(190, 240, 240, dtype=np.uint8)[:, None]
    grad[:, :, 1] = np.linspace(200, 245, 140, dtype=np.uint8)[None, :]
    grad[:, :, 2] = 230
    image = Image.fromarray(grad)
    obox = draw_rotated_text(image, "Temperature", (65, 120), -90.0, fill=(20, 20, 20), font_size=22)
    aabb = it.oriented_box_aabb(obox, grad.shape[:2])
    block = it.TextBlock("Temperature", aabb, (aabb,), angle=-90.0, oriented_bounds=obox, oriented_words=(obox,))

    result = it.compose_translation(image, [block], ["Temp"])
    changed = changed_pixels(image, result)
    assert len(changed)
    # Far right side of gradient stays completely untouched.
    assert np.array_equal(np.asarray(image)[:, 115:], np.asarray(result)[:, 115:])


def test_compose_translation_mixed_horizontal_and_slanted_with_overlapping_aabbs():
    image = Image.new("RGB", (360, 180), (245, 245, 245))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=20)
    draw.text((20, 20), "Header", fill=(10, 10, 10), font=font)
    h_box = draw.textbbox((20, 20), "Header", font=font)
    h_block = it.TextBlock("Header", h_box, (h_box,))

    # Place slanted text so its AABB overlaps h_box's corner while its tight OBB does NOT.
    s_obox = draw_rotated_text(image, "DiagonalText", (150, 88), 35.0, fill=(0, 80, 200), font_size=22)
    s_aabb = it.oriented_box_aabb(s_obox, (180, 360))
    assert it._boxes_overlap(h_box, s_aabb)
    assert it.oriented_overlap_area(it.oriented_from_aabb(h_box), s_obox) == 0.0
    s_block = it.TextBlock("DiagonalText", s_aabb, (s_aabb,), angle=35.0,
                           oriented_bounds=s_obox, oriented_words=(s_obox,))

    result = it.compose_translation(image, [h_block, s_block], ["Top", "Diag"])
    arr = np.asarray(result)
    # Both blocks must be rendered (dark header text + blue diagonal text).
    assert (arr[15:48, 15:110].max(axis=2) < 100).any()
    assert ((arr[50:140, 80:240, 2] > 140) & (arr[50:140, 80:240, 0] < 80)).any()


def test_unrecovered_oriented_regions_merges_collinear_multiword_strips():
    image = Image.new("RGB", (600, 340), (230, 230, 230))
    # Multi-word vertical label along the left edge and multi-word slanted label on the right.
    draw_rotated_text(image, "tensile strength (MPa)", (45, 170), -90.0, fill=(0, 50, 160), font_size=24)
    draw_rotated_text(image, "Grain Growth", (360, 170), 30.0, fill=(170, 0, 0), font_size=26)

    regions = it.unrecovered_oriented_regions(np.asarray(image.convert("L")), [])
    assert len(regions) == 2
    angles = sorted(abs(r[4]) for r in regions)
    assert 25.0 <= angles[0] <= 35.0
    assert angles[1] == 90.0
    # Both multi-word phrases are merged into full-length single strips rather than separate words.
    assert min(r[2] for r in regions) >= 130.0


def test_merge_paragraphs_preserves_item_with_uncaptured_left_bullet():
    image = Image.new("RGB", (700, 160), (226, 226, 226))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=24)
    # Line 1: bullet + text; Line 2: indented continuation ending with period; Line 3: bullet + outdented item.
    draw.ellipse((20, 26, 30, 36), fill=(10, 10, 10))
    draw.text((62, 16), "1 hour treatment at Tanneal...", fill=(10, 10, 10), font=font)
    b1 = draw.textbbox((62, 16), "1 hour treatment at Tanneal...", font=font)

    draw.text((104, 58), "decreases TS and increases %EL.", fill=(10, 10, 10), font=font)
    b2 = draw.textbbox((104, 58), "decreases TS and increases %EL.", font=font)

    draw.ellipse((20, 110, 30, 120), fill=(10, 10, 10))
    draw.text((62, 100), "Effects of cold work are nullified!", fill=(10, 10, 10), font=font)
    b3 = draw.textbbox((62, 100), "Effects of cold work are nullified!", font=font)

    rgb = np.asarray(image)
    blocks = [
        it.TextBlock("1 hour treatment at Tanneal...", b1, (b1,)),
        it.TextBlock("decreases TS and increases %EL.", b2, (b2,)),
        it.TextBlock("Effects of cold work are nullified!", b3, (b3,)),
    ]
    assert it._has_left_bullet(rgb, blocks[0]) is True
    assert it._has_left_bullet(rgb, blocks[1]) is False
    assert it._has_left_bullet(rgb, blocks[2]) is True

    merged = it.merge_paragraphs(blocks, pixels=rgb)
    assert [b.text for b in merged] == [
        "1 hour treatment at Tanneal...",
        "decreases TS and increases %EL.",
        "Effects of cold work are nullified!",
    ]
