import pytest

from shortcuts import DEFAULT_SHORTCUTS, KEYS, HoverShortcut, Shortcut

CTRL, ALT, SHIFT, WIN = 0x0002, 0x0001, 0x0004, 0x0008


@pytest.mark.parametrize("text", ["Ctrl + Alt + D", "ctrl+alt+d", "Control + Alt + D", "Ctrl＋Alt＋D"])
def test_parse_accepts_spelling_variants(text):
    assert Shortcut.parse(text) == Shortcut(CTRL | ALT, ord("D"))


def test_label_uses_canonical_modifier_order():
    assert Shortcut.parse("Shift + Win + Alt + Ctrl + F8").label == "Ctrl + Alt + Shift + Win + F8"
    assert Shortcut.parse("escape").label == "Esc"


@pytest.mark.parametrize("text", ["Ctrl + Ctrl + D", "Hyper + D", "Ctrl + NoSuchKey", ""])
def test_parse_rejects_invalid_shortcuts(text):
    with pytest.raises(ValueError):
        Shortcut.parse(text)


def test_global_shortcuts_need_a_modifier_or_function_key():
    assert Shortcut.parse("F8", global_key=True) == Shortcut(0, KEYS["F8"])
    with pytest.raises(ValueError):
        Shortcut.parse("A", global_key=True)
    with pytest.raises(ValueError, match="F12"):
        Shortcut.parse("Ctrl + F12", global_key=True)
    # Local shortcuts such as dismissal may use a single key.
    assert Shortcut.parse("Esc") == Shortcut(0, KEYS["Esc"])


def test_registration_ids_are_distinct_for_defaults():
    ids = {Shortcut.parse(DEFAULT_SHORTCUTS[name]).registration_id
           for name in ("screenshot_hotkey", "clipboard_hotkey", "dismiss_hotkey")}
    assert len(ids) == 3
    assert HoverShortcut.parse(DEFAULT_SHORTCUTS["selection_hotkey"]) == HoverShortcut(CTRL | ALT)


@pytest.mark.parametrize(("text", "expected", "label"), [
    ("Alt", HoverShortcut(ALT), "Alt"),
    ("Ctrl + Shift", HoverShortcut(CTRL | SHIFT), "Ctrl + Shift"),
    ("Shift + Ctrl", HoverShortcut(CTRL | SHIFT), "Ctrl + Shift"),
    ("Mouse4", HoverShortcut(0, 0x05), "Mouse4"),
    ("mouse5", HoverShortcut(0, 0x06), "Mouse5"),
])
def test_hover_shortcut_parse(text, expected, label):
    shortcut = HoverShortcut.parse(text)
    assert shortcut == expected
    assert shortcut.label == label


@pytest.mark.parametrize("text", ["Q", "Mouse4 + Alt", "Alt + Alt"])
def test_hover_shortcut_rejects_keys_and_mixed_buttons(text):
    with pytest.raises(ValueError):
        HoverShortcut.parse(text)
