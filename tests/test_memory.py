import json
from pathlib import Path
import pytest

from lara.core import memory as memory_store
from lara.llm.prompt import build_system_prompt
from lara.tools.memory import memory_tool


@pytest.fixture
def temp_memory_file(tmp_path, monkeypatch):
    mem_file = tmp_path / "memory.json"
    monkeypatch.setattr(memory_store, "memory_path", lambda: mem_file)
    return mem_file


def test_load_memories_empty(temp_memory_file):
    assert memory_store.load_memories() == []


def test_add_and_load_memory(temp_memory_file):
    assert memory_store.add_memory("Lara's friend loves space exploration") is True
    assert memory_store.load_memories() == ["Lara's friend loves space exploration"]

    # Prevent duplicate
    memory_store.add_memory("Lara's friend loves space exploration")
    assert memory_store.load_memories() == ["Lara's friend loves space exploration"]


def test_remove_memory(temp_memory_file):
    memory_store.add_memory("Fact 1")
    memory_store.add_memory("Fact 2")
    memory_store.remove_memory("Fact 1")
    assert memory_store.load_memories() == ["Fact 2"]


def test_clear_memory(temp_memory_file):
    memory_store.add_memory("Fact 1")
    memory_store.clear()
    assert memory_store.load_memories() == []


def test_memory_tool(temp_memory_file):
    tool = memory_tool()
    result = tool.run({"fact": "User is building a Python AI assistant."})
    assert "Stored in memory" in result.content
    assert memory_store.load_memories() == ["User is building a Python AI assistant."]


def test_build_system_prompt_with_memories(temp_memory_file):
    memory_store.add_memory("User prefers dark theme.")
    prompt = build_system_prompt(name="Alex")
    assert "What you remember about them from past conversations:" in prompt
    assert "- User prefers dark theme." in prompt
    assert "The person you are talking to is called Alex." in prompt


def test_pipeline_auto_save_memory(temp_memory_file, monkeypatch):
    from lara.pipeline import Pipeline
    from unittest.mock import MagicMock

    pipeline = Pipeline(
        recorder=MagicMock(),
        transcriber=MagicMock(),
        provider=MagicMock(),
        voice=MagicMock(),
        conversation=MagicMock(),
    )
    pipeline._auto_save_memory_if_requested("remember that my favorite drink is iced coffee")
    assert memory_store.load_memories() == ["my favorite drink is iced coffee"]

