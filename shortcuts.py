"""Shortcut names and Windows virtual-key codes."""

from dataclasses import dataclass

MODIFIERS = {
    "Ctrl": (0x0002, (0x11,)),
    "Alt": (0x0001, (0x12,)),
    "Shift": (0x0004, (0x10,)),
    "Win": (0x0008, (0x5B, 0x5C)),
}
MODIFIER_NAMES = {name.lower(): flag for name, (flag, _) in MODIFIERS.items()}
MODIFIER_NAMES["control"] = MODIFIER_NAMES["ctrl"]
KEY_MODIFIERS = {key: flag for flag, keys in MODIFIERS.values() for key in keys}
KEY_MODIFIERS.update({0xA0: 0x0004, 0xA1: 0x0004, 0xA2: 0x0002, 0xA3: 0x0002,
                      0xA4: 0x0001, 0xA5: 0x0001})

HOVER_MOUSE_BUTTONS = {"Mouse4": 0x05, "Mouse5": 0x06}
MOUSE_BUTTON_NAMES = {key: name for name, key in HOVER_MOUSE_BUTTONS.items()}
HOVER_MOUSE_CODES = {name.lower(): key for name, key in HOVER_MOUSE_BUTTONS.items()}

KEYS = {
    **{chr(key): key for key in range(ord("0"), ord("9") + 1)},
    **{chr(key): key for key in range(ord("A"), ord("Z") + 1)},
    **{f"F{number}": 0x6F + number for number in range(1, 25)},
    "Backspace": 0x08, "Tab": 0x09, "Enter": 0x0D, "Pause": 0x13, "Esc": 0x1B,
    "Space": 0x20, "PageUp": 0x21, "PageDown": 0x22, "End": 0x23, "Home": 0x24,
    "Left": 0x25, "Up": 0x26, "Right": 0x27, "Down": 0x28, "PrintScreen": 0x2C,
    "Insert": 0x2D, "Delete": 0x2E,
    **{f"Num{number}": 0x60 + number for number in range(10)},
    "NumMultiply": 0x6A, "NumPlus": 0x6B, "NumMinus": 0x6D, "NumDecimal": 0x6E, "NumDivide": 0x6F,
    "Plus": 0xBB, ",": 0xBC, "-": 0xBD, ".": 0xBE, "/": 0xBF, ";": 0xBA,
    "`": 0xC0, "[": 0xDB, "\\": 0xDC, "]": 0xDD, "'": 0xDE,
}
KEY_NAMES = {key: name for name, key in KEYS.items()}
KEY_CODES = {name.lower(): key for name, key in KEYS.items()}
KEY_CODES.update({"escape": KEYS["Esc"], "return": KEYS["Enter"],
                  "del": KEYS["Delete"], "=": KEYS["Plus"]})

DEFAULT_SHORTCUTS = {
    "screenshot_hotkey": "Ctrl + Alt + D",
    "clipboard_hotkey": "Ctrl + Shift + Y",
    "selection_hotkey": "Ctrl + Alt",
    "hover_modifier": "Alt",
    "dismiss_hotkey": "Esc",
}


def parts(text):
    return [part.strip().lower() for part in text.replace("＋", "+").split("+")]


def modifier_flags(names):
    flags = 0
    for name in names:
        flag = MODIFIER_NAMES.get(name, 0)
        if not flag or flags & flag:
            raise ValueError("请使用 Ctrl、Alt、Shift 或 Win，每个修饰键只能填写一次。")
        flags |= flag
    return flags


def modifier_label(flags):
    return " + ".join(name for name, (flag, _) in MODIFIERS.items() if flags & flag)


@dataclass(frozen=True)
class HoverShortcut:
    modifiers: int
    mouse_button: int | None = None

    @classmethod
    def parse(cls, text):
        names = parts(text)
        if len(names) == 1 and names[0] in HOVER_MOUSE_CODES:
            return cls(0, HOVER_MOUSE_CODES[names[0]])
        try:
            return cls(modifier_flags(names))
        except ValueError:
            raise ValueError("请使用 Ctrl、Alt、Shift、Win 的组合，或单独使用鼠标侧键。") from None

    @property
    def label(self):
        if self.mouse_button is not None:
            return MOUSE_BUTTON_NAMES[self.mouse_button]
        return modifier_label(self.modifiers)


@dataclass(frozen=True)
class Shortcut:
    modifiers: int
    key: int

    @classmethod
    def parse(cls, text, *, global_key=False):
        *names, key_name = parts(text)
        return cls.from_keys(KEY_CODES.get(key_name), modifier_flags(names), global_key=global_key)

    @classmethod
    def from_keys(cls, key, flags, *, global_key=False):
        if key not in KEY_NAMES:
            raise ValueError("无法识别此按键，请试试 Ctrl + Alt + D 或 F8。")
        if global_key and key == KEYS["F12"]:
            raise ValueError("F12 由 Windows 保留，请选择其他按键。")
        if global_key and not flags and not KEYS["F1"] <= key <= KEYS["F24"]:
            raise ValueError("请使用带修饰键的组合，或单独使用功能键（如 F8）。")
        return cls(flags, key)

    @property
    def label(self):
        key = KEY_NAMES[self.key]
        return f"{modifier_label(self.modifiers)} + {key}" if self.modifiers else key

    @property
    def registration_id(self):
        return self.key * 16 + self.modifiers
