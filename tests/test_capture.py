"""Pure helpers in capture.py. The module needs UI Automation and WinRT, so this runs on Windows only."""

from types import SimpleNamespace

import pytest

pytest.importorskip("uiautomation", reason="capture.py depends on Windows UI Automation")
capture = pytest.importorskip("capture")


@pytest.mark.parametrize(("value", "expected"), [
    ("  hello  ", "hello"),
    ("“quoted,”", "quoted"),
    ("(don't)", "don't"),
    ("two words", ""),
    ("...", ""),
    ("x" * 81, ""),
])
def test_clean_word(value, expected):
    assert capture.clean_word(value) == expected


def test_rect_helpers():
    rect = SimpleNamespace(left=10, top=10, right=20, bottom=20)
    assert capture.contains(rect, (15, 15)) and not capture.contains(rect, (22, 15))
    assert capture.contains(rect, (22, 15), margin=2)
    assert capture.nearby(rect, (0, 0), (5, 5)) and not capture.nearby(rect, (0, 0), (5, 5), margin=0)
    assert capture.overlaps((0, 0, 10, 10), (5, 5, 15, 15))
    assert not capture.overlaps((0, 0, 10, 10), (10, 0, 20, 10))


def test_screenshot_blocks_returns_none_when_cancelled():
    from PIL import Image

    image = Image.new("RGB", (60, 30), "white")
    assert capture.screenshot_blocks(image, "", still_active=lambda: False) is None
