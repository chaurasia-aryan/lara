"""Clipboard and file operations.

Reading and writing the clipboard lets Lara move data between itself and
whatever the user is working in. File operations cover the tasks people
describe in terms of files: reading, writing, listing, moving, deleting.
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Any, Final

from lara.core.protocols import ToolResult
from lara.tools.registry import Tool

logger = logging.getLogger(__name__)

MAX_FILE_READ: Final = 4000  # characters
MAX_DIR_ENTRIES: Final = 80


# -- clipboard --------------------------------------------------------------

def _run_clipboard_read(arguments: dict[str, Any]) -> ToolResult:
    """Read text from the clipboard."""
    try:
        import ctypes
        cf_text = 13  # CF_UNICODETEXT

        ctypes.windll.user32.OpenClipboard(0)
        try:
            handle = ctypes.windll.user32.GetClipboardData(cf_text)
            if not handle:
                return ToolResult("The clipboard is empty or has no text.")
            text = ctypes.c_wchar_p(handle).value or ""
        finally:
            ctypes.windll.user32.CloseClipboard()

        if not text.strip():
            return ToolResult("The clipboard is empty.")

        if len(text) > MAX_FILE_READ:
            text = text[:MAX_FILE_READ] + "\n... (truncated)"

        return ToolResult(f"Clipboard contents:\n{text}")
    except Exception as exc:  # noqa: BLE001
        logger.exception("Clipboard read failed")
        return ToolResult(f"Could not read the clipboard: {exc}")


def _run_clipboard_write(arguments: dict[str, Any]) -> ToolResult:
    """Write text to the clipboard."""
    text = str(arguments.get("text", ""))
    if not text:
        return ToolResult("No text provided to copy.")

    try:
        import ctypes
        cf_text = 13  # CF_UNICODETEXT
        gmem_moveable = 0x0002

        encoded = text.encode("utf-16-le") + b"\x00\x00"

        ctypes.windll.user32.OpenClipboard(0)
        try:
            ctypes.windll.user32.EmptyClipboard()
            hglobal = ctypes.windll.kernel32.GlobalAlloc(gmem_moveable, len(encoded))
            ptr = ctypes.windll.kernel32.GlobalLock(hglobal)
            ctypes.memmove(ptr, encoded, len(encoded))
            ctypes.windll.kernel32.GlobalUnlock(hglobal)
            ctypes.windll.user32.SetClipboardData(cf_text, hglobal)
        finally:
            ctypes.windll.user32.CloseClipboard()

        return ToolResult("Copied to clipboard.")
    except Exception as exc:  # noqa: BLE001
        logger.exception("Clipboard write failed")
        return ToolResult(f"Could not write to clipboard: {exc}")


# -- file operations ---------------------------------------------------------

def _run_read_file(arguments: dict[str, Any]) -> ToolResult:
    """Read the contents of a file."""
    filepath = str(arguments.get("path", "")).strip()
    if not filepath:
        return ToolResult("No file path provided.")

    path = Path(os.path.expandvars(os.path.expanduser(filepath)))
    if not path.exists():
        return ToolResult(f"File not found: {path}")
    if not path.is_file():
        return ToolResult(f"That is a directory, not a file: {path}")

    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        if len(text) > MAX_FILE_READ:
            text = text[:MAX_FILE_READ] + "\n... (truncated)"
        return ToolResult(f"Contents of {path.name}:\n{text}")
    except Exception as exc:  # noqa: BLE001
        return ToolResult(f"Could not read {path}: {exc}")


def _run_write_file(arguments: dict[str, Any]) -> ToolResult:
    """Write or append content to a file."""
    filepath = str(arguments.get("path", "")).strip()
    content = str(arguments.get("content", ""))
    append = bool(arguments.get("append", False))

    if not filepath:
        return ToolResult("No file path provided.")
    if not content:
        return ToolResult("No content provided to write.")

    path = Path(os.path.expandvars(os.path.expanduser(filepath)))

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        with open(path, mode, encoding="utf-8") as f:
            f.write(content)

        action = "Appended to" if append else "Wrote"
        return ToolResult(f"{action} {path}")
    except Exception as exc:  # noqa: BLE001
        return ToolResult(f"Could not write to {path}: {exc}")


def _run_list_dir(arguments: dict[str, Any]) -> ToolResult:
    """List the contents of a directory."""
    dirpath = str(arguments.get("path", "")).strip() or os.path.expanduser("~")

    path = Path(os.path.expandvars(os.path.expanduser(dirpath)))
    if not path.exists():
        return ToolResult(f"Directory not found: {path}")
    if not path.is_dir():
        return ToolResult(f"That is a file, not a directory: {path}")

    try:
        entries = sorted(path.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower()))
        lines = []
        for entry in entries[:MAX_DIR_ENTRIES]:
            if entry.is_dir():
                lines.append(f"  [DIR]  {entry.name}/")
            else:
                size = entry.stat().st_size
                if size < 1024:
                    size_str = f"{size} B"
                elif size < 1024 * 1024:
                    size_str = f"{size / 1024:.1f} KB"
                else:
                    size_str = f"{size / (1024 * 1024):.1f} MB"
                lines.append(f"  {size_str:>10}  {entry.name}")

        header = f"Contents of {path} ({len(list(path.iterdir()))} items):"
        if len(entries) > MAX_DIR_ENTRIES:
            lines.append(f"  ... and {len(entries) - MAX_DIR_ENTRIES} more")

        return ToolResult(header + "\n" + "\n".join(lines))
    except Exception as exc:  # noqa: BLE001
        return ToolResult(f"Could not list {path}: {exc}")


def _run_manage_file(arguments: dict[str, Any]) -> ToolResult:
    """Move, copy, rename, or delete files and folders."""
    action = str(arguments.get("action", "")).strip().lower()
    source = str(arguments.get("source", "")).strip()
    destination = str(arguments.get("destination", "")).strip()

    if not action:
        return ToolResult("No action specified. Use: move, copy, rename, or delete.")
    if not source:
        return ToolResult("No source path provided.")

    src = Path(os.path.expandvars(os.path.expanduser(source)))

    if not src.exists():
        return ToolResult(f"Not found: {src}")

    try:
        if action == "delete":
            if src.is_dir():
                shutil.rmtree(src)
            else:
                src.unlink()
            return ToolResult(f"Deleted {src}")

        if not destination:
            return ToolResult(f"No destination provided for {action}.")

        dst = Path(os.path.expandvars(os.path.expanduser(destination)))

        if action in ("move", "rename"):
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            return ToolResult(f"Moved {src} to {dst}")

        if action == "copy":
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                shutil.copytree(str(src), str(dst))
            else:
                shutil.copy2(str(src), str(dst))
            return ToolResult(f"Copied {src} to {dst}")

        return ToolResult(f"Unknown action {action!r}. Use: move, copy, rename, or delete.")
    except Exception as exc:  # noqa: BLE001
        return ToolResult(f"Could not {action} {src}: {exc}")


# -- tool constructors -------------------------------------------------------

def clipboard_read_tool() -> Tool:
    return Tool(
        name="read_clipboard",
        description=(
            "Read text currently on the clipboard. Use when the user asks "
            "what they copied, wants you to look at something they copied, "
            "or needs clipboard contents."
        ),
        run=_run_clipboard_read,
    )


def clipboard_write_tool() -> Tool:
    return Tool(
        name="write_clipboard",
        description=(
            "Copy text to the clipboard so the user can paste it. Use when "
            "the user asks you to copy something, prepare text for pasting, "
            "or put something on the clipboard."
        ),
        parameters={
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "The text to place on the clipboard.",
                }
            },
            "required": ["text"],
        },
        run=_run_clipboard_write,
    )


def read_file_tool() -> Tool:
    return Tool(
        name="read_file",
        description=(
            "Read the contents of a text file on the user's computer. Use "
            "when the user asks what is in a file, wants you to check a file, "
            "or needs file contents read aloud."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "The file path to read.",
                }
            },
            "required": ["path"],
        },
        run=_run_read_file,
    )


def write_file_tool() -> Tool:
    return Tool(
        name="write_file",
        description=(
            "Write or append text to a file. Creates the file and parent "
            "directories if they do not exist. Use when the user asks to "
            "create a file, save something, write notes, or add to a file."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "The file path to write to.",
                },
                "content": {
                    "type": "string",
                    "description": "The text content to write.",
                },
                "append": {
                    "type": "boolean",
                    "description": "If true, append instead of overwriting.",
                },
            },
            "required": ["path", "content"],
        },
        run=_run_write_file,
    )


def list_dir_tool() -> Tool:
    return Tool(
        name="list_directory",
        description=(
            "List files and folders in a directory. Use when the user asks "
            "what is in a folder, wants to find files, or needs to browse "
            "their file system. Defaults to the home directory."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "The directory path to list. Defaults to home.",
                }
            },
        },
        run=_run_list_dir,
    )


def manage_file_tool() -> Tool:
    return Tool(
        name="manage_file",
        description=(
            "Move, copy, rename, or delete files and folders. Use when the "
            "user asks to move, copy, rename, or delete something on their "
            "computer."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "description": "What to do: move, copy, rename, or delete.",
                },
                "source": {
                    "type": "string",
                    "description": "Path to the file or folder to act on.",
                },
                "destination": {
                    "type": "string",
                    "description": "Where to put it (not needed for delete).",
                },
            },
            "required": ["action", "source"],
        },
        run=_run_manage_file,
    )
