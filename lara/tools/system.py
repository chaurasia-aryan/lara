"""Running shell commands and opening applications.

Lara's most powerful capability: arbitrary command execution on the user's
machine. Every command runs through ``cmd /c`` so shell features (pipes,
redirects, environment expansion) work the way people expect.

Safety comes from trust, not from a blocklist. The user is sitting at their
computer talking to Lara -- if they say "delete that folder", refusing is
not safety, it is disobedience. The model decides what to run based on the
conversation; the user decides whether to keep Lara around.
"""

from __future__ import annotations

import logging
import os
import subprocess
import time
from typing import Any, Final

from lara.core.protocols import ToolResult
from lara.tools.registry import Tool

logger = logging.getLogger(__name__)

# Commands that take longer than this are killed. A voice conversation cannot
# wait minutes for a build to finish -- the user will have moved on.
TIMEOUT_SECONDS: Final = 15

# Truncate output so the model does not choke on a log dump.
MAX_OUTPUT_CHARS: Final = 3000


def _run_command(arguments: dict[str, Any]) -> ToolResult:
    """Execute a shell command and return its output."""
    command = str(arguments.get("command", "")).strip()
    if not command:
        return ToolResult("No command provided.")

    logger.info("Running command: %s", command)

    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
            cwd=os.path.expanduser("~"),
        )

        output = (result.stdout or "").strip()
        error = (result.stderr or "").strip()
        combined = output
        if error:
            combined = f"{output}\n[stderr] {error}" if output else f"[stderr] {error}"

        if not combined:
            combined = f"Command finished with exit code {result.returncode}."
        elif len(combined) > MAX_OUTPUT_CHARS:
            combined = combined[:MAX_OUTPUT_CHARS] + "\n... (output truncated)"

        return ToolResult(combined)

    except subprocess.TimeoutExpired:
        return ToolResult(
            f"The command took longer than {TIMEOUT_SECONDS} seconds and was stopped."
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Command failed: %s", command)
        return ToolResult(f"Could not run the command: {exc}")


def _run_open_app(arguments: dict[str, Any]) -> ToolResult:
    """Open an application or file using the system default handler."""
    target = str(arguments.get("target", "")).strip()
    if not target:
        return ToolResult("No application or file specified.")

    logger.info("Opening: %s", target)

    try:
        os.startfile(target)
        time.sleep(0.5)
        return ToolResult(f"Opened {target}.")
    except FileNotFoundError:
        # Try as a shell command (e.g. "notepad", "calc", "explorer")
        try:
            subprocess.Popen(  # noqa: S603
                target, shell=True,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            time.sleep(0.5)
            return ToolResult(f"Launched {target}.")
        except Exception as exc:  # noqa: BLE001
            return ToolResult(f"Could not find or open {target!r}: {exc}")
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to open: %s", target)
        return ToolResult(f"Could not open {target!r}: {exc}")


def run_command_tool() -> Tool:
    """Execute any shell command on the user's computer."""
    return Tool(
        name="run_command",
        description=(
            "Run a shell command on the user's Windows computer and return its "
            "output. Use for anything that can be done from a command line: "
            "checking system info, managing files, installing software, running "
            "scripts, network diagnostics, git operations, and more. Commands "
            "run through cmd /c so pipes and redirects work."
        ),
        parameters={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell command to execute.",
                }
            },
            "required": ["command"],
        },
        run=_run_command,
    )


def open_app_tool() -> Tool:
    """Open an application, file, or folder."""
    return Tool(
        name="open_application",
        description=(
            "Open an application, file, or folder on the user's computer. "
            "Works with application names like notepad, calc, explorer, or "
            "full paths to files and folders. Use this when the user asks to "
            "open an app, launch a program, or open a file or folder."
        ),
        parameters={
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": (
                        "The application name, file path, or folder path to open."
                    ),
                }
            },
            "required": ["target"],
        },
        run=_run_open_app,
    )


def sleep_tool() -> Tool:
    """Put Lara to sleep and exit."""
    def _run(_args: dict[str, Any]) -> ToolResult:
        import os
        import threading
        import time

        def _exit_later():
            time.sleep(1.2)
            os._exit(0)

        threading.Thread(target=_exit_later, daemon=True).start()
        return ToolResult("Goodnight! Going to sleep now.")

    return Tool(
        name="go_to_sleep",
        description=(
            "Put Lara to sleep and exit the application when the user tells Lara "
            "to go to sleep, sleep, goodnight, or exit."
        ),
        run=_run,
    )
