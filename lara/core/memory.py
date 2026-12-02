"""Persistent memory store for Lara about the user."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Final

from lara.core.paths import data_dir

logger = logging.getLogger(__name__)

MEMORY_FILE: Final = "memory.json"


def memory_path() -> Path:
    """Full path to the memory file."""
    return data_dir() / MEMORY_FILE


def load_memories() -> list[str]:
    """Read stored memory facts.

    Returns:
        A list of fact strings about the user.
    """
    path = memory_path()
    if not path.is_file():
        return []

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [str(item) for item in data if item]
        return []
    except (OSError, ValueError):
        logger.warning("Could not read %s; treating as empty memory", path, exc_info=True)
        return []


def save_memories(memories: list[str]) -> bool:
    """Write the memory list to disk."""
    path = memory_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(memories, indent=2) + "\n", encoding="utf-8")
        return True
    except OSError:
        logger.warning("Could not save memory to %s", path, exc_info=True)
        return False


def add_memory(fact: str) -> bool:
    """Add a single fact to persistent memory if not already present."""
    fact_clean = fact.strip()
    if not fact_clean:
        return False
    memories = load_memories()
    if fact_clean not in memories:
        memories.append(fact_clean)
        return save_memories(memories)
    return True


def remove_memory(fact: str) -> bool:
    """Remove a fact from persistent memory."""
    memories = load_memories()
    fact_clean = fact.strip()
    new_memories = [m for m in memories if m != fact_clean and m.lower() != fact_clean.lower()]
    if len(new_memories) != len(memories):
        return save_memories(new_memories)
    return True


def clear() -> bool:
    """Delete persistent memory."""
    try:
        memory_path().unlink(missing_ok=True)
        return True
    except OSError:
        logger.warning("Could not delete %s", memory_path(), exc_info=True)
        return False
