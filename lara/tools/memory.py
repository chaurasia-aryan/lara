"""Tools for remembering facts about the user."""

from __future__ import annotations

from typing import Any

from lara.core import memory as memory_store
from lara.core.protocols import ToolResult
from lara.tools.registry import Tool


def memory_tool() -> Tool:
    """Construct the tool that saves a fact to persistent memory."""

    def _run(args: dict[str, Any]) -> ToolResult:
        fact = str(args.get("fact", "")).strip()
        if not fact:
            return ToolResult("No fact provided to remember.")
        success = memory_store.add_memory(fact)
        if success:
            return ToolResult(f"Stored in memory: {fact}")
        return ToolResult("Failed to write memory to disk.")

    return Tool(
        name="remember_fact",
        description=(
            "Store a new fact, preference, detail, or context about the user "
            "into persistent memory so you remember it in future conversations."
        ),
        parameters={
            "type": "object",
            "properties": {
                "fact": {
                    "type": "string",
                    "description": "Clear statement of the fact to remember about the user.",
                }
            },
            "required": ["fact"],
        },
        run=_run,
    )
