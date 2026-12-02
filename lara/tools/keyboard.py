"""Typing text and pressing key combinations.

Lara already synthesises keystrokes for the browser, but that is scoped to a
fixed set of navigation actions. This module lets the model type arbitrary
text and press arbitrary key combinations into whatever window is focused --
filling forms, entering commands, pressing Enter, and anything else a
keyboard can do.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Final

from lara.core.protocols import ToolResult
from lara.input import win32
from lara.tools.registry import Tool

logger = logging.getLogger(__name__)

# Pause between keystrokes so applications can keep up.
KEYSTROKE_GAP: Final = 0.02

# Named keys the model can ask for.
KEY_MAP: Final[dict[str, int]] = {
    "enter": win32.VK_RETURN,
    "return": win32.VK_RETURN,
    "tab": win32.VK_TAB,
    "escape": win32.VK_ESCAPE,
    "esc": win32.VK_ESCAPE,
    "backspace": win32.VK_BACK,
    "space": win32.VK_SPACE,
    "up": win32.VK_UP,
    "down": win32.VK_DOWN,
    "left": win32.VK_LEFT,
    "right": win32.VK_RIGHT,
    "home": win32.VK_HOME,
    "end": win32.VK_END,
    "pageup": win32.VK_PRIOR,
    "pagedown": win32.VK_NEXT,
    "f5": win32.VK_F5,
    "ctrl": win32.VK_CONTROL,
    "alt": win32.VK_MENU,
    "shift": win32.VK_LSHIFT,
}


def _type_text(text: str) -> bool:
    """Type a string into the focused window using SendInput.

    Uses Unicode events so any character can be typed regardless of keyboard
    layout.
    """
    import ctypes
    from ctypes import wintypes as wt

    events: list[win32.INPUT] = []
    for char in text:
        code = ord(char)
        # Key down
        event_down = win32.INPUT(type=win32.INPUT_KEYBOARD)
        event_down.ki = win32.KEYBDINPUT(
            wVk=0, wScan=code, dwFlags=0x0004, time=0, dwExtraInfo=0  # KEYEVENTF_UNICODE
        )
        events.append(event_down)
        # Key up
        event_up = win32.INPUT(type=win32.INPUT_KEYBOARD)
        event_up.ki = win32.KEYBDINPUT(
            wVk=0, wScan=code,
            dwFlags=0x0004 | win32.KEYEVENTF_KEYUP,  # KEYEVENTF_UNICODE | KEYEVENTF_KEYUP
            time=0, dwExtraInfo=0,
        )
        events.append(event_up)

    if not events:
        return True

    array = (win32.INPUT * len(events))(*events)
    sent = win32.user32.SendInput(len(events), array, ctypes.sizeof(win32.INPUT))
    return sent == len(events)


def _run_type(arguments: dict[str, Any]) -> ToolResult:
    """Type text into the currently focused window."""
    text = str(arguments.get("text", ""))
    if not text:
        return ToolResult("No text provided to type.")

    logger.info("Typing %d characters", len(text))

    if _type_text(text):
        preview = text[:80] + ("..." if len(text) > 80 else "")
        return ToolResult(f"Typed: {preview}")
    return ToolResult(
        "Windows would not accept the input. The focused window may be "
        "running as administrator."
    )


def _run_press_keys(arguments: dict[str, Any]) -> ToolResult:
    """Press a key combination like ctrl+c, alt+f4, etc."""
    combo = str(arguments.get("keys", "")).strip().lower()
    if not combo:
        return ToolResult("No key combination provided.")

    parts = [p.strip() for p in combo.replace("+", " ").split() if p.strip()]
    codes: list[int] = []

    for part in parts:
        if part in KEY_MAP:
            codes.append(KEY_MAP[part])
        elif len(part) == 1 and part.isalpha():
            codes.append(ord(part.upper()))
        elif len(part) == 1 and part.isdigit():
            codes.append(ord(part))
        else:
            return ToolResult(
                f"Unknown key {part!r}. I know: {', '.join(sorted(KEY_MAP))} "
                "and single letters/digits."
            )

    logger.info("Pressing keys: %s", combo)

    if win32.send_keys(*codes):
        return ToolResult(f"Pressed {combo}.")
    return ToolResult(
        "Windows would not accept the keystroke. The focused window may be "
        "running as administrator."
    )


def type_text_tool() -> Tool:
    """Type text into whatever window is focused."""
    return Tool(
        name="type_text",
        description=(
            "Type text into the currently focused window, as if the user were "
            "typing on the keyboard. Use for filling in forms, search boxes, "
            "entering commands in a terminal, writing text, or any situation "
            "where text needs to be typed. Acts on whatever window is in front."
        ),
        parameters={
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "The text to type.",
                }
            },
            "required": ["text"],
        },
        run=_run_type,
    )


def press_keys_tool() -> Tool:
    """Press a keyboard shortcut or special key."""
    return Tool(
        name="press_keys",
        description=(
            "Press a key combination or special key. Use for keyboard shortcuts "
            "like ctrl+c, ctrl+v, alt+f4, ctrl+s, ctrl+z, ctrl+shift+t, or "
            "pressing enter, escape, tab, arrow keys, etc. Separate keys with "
            "+ signs. Acts on whatever window is in front."
        ),
        parameters={
            "type": "object",
            "properties": {
                "keys": {
                    "type": "string",
                    "description": (
                        "The key combination, e.g. 'ctrl+c', 'alt+f4', 'enter', "
                        "'ctrl+shift+t'."
                    ),
                }
            },
            "required": ["keys"],
        },
        run=_run_press_keys,
    )
