"""Offline unit tests for the bounded agent orchestrator (Section 35)."""
import asyncio
import json

import pytest

from app.db import connect, initialize
from app.model import Completion
from app.orchestrator import parse_model_action, run_agent_turn, truncate_json
from app.tools.local_search import ingest_bytes


class ScriptedModel:
    def __init__(self, outputs: list[str]) -> None:
        self.outputs = list(outputs)
        self.index = 0

    async def complete(self, messages, *, temperature: float = 0.2) -> Completion:
        if self.index >= len(self.outputs):
            return Completion(text=self.outputs[-1])
        text = self.outputs[self.index]
        self.index += 1
        return Completion(text=text)


def _setup_conv(db_path, conv_id="c1"):
    initialize(db_path)
    with connect(db_path) as conn:
        conn.execute("INSERT INTO conversations (id, title) VALUES (?, ?)", (conv_id, "Test"))


def test_parse_model_action_strictness():
    assert parse_model_action('{"type":"final","text":"ok"}').type == "final"
    with pytest.raises(ValueError):
        parse_model_action("```json\n{\"type\":\"final\",\"text\":\"ok\"}\n```")
    with pytest.raises(ValueError):
        parse_model_action('{"type":"unknown","text":"nope"}')
    with pytest.raises(ValueError):
        parse_model_action('{"type":"final","text":"ok","extra":"bad"}')


def test_truncate_json():
    big = {"data": "x" * 1000}
    out = truncate_json(big, limit=120)
    assert len(out) <= 120
    assert out.endswith("...[truncated]")


def test_orchestrator_runs_calculator_and_recovers_from_invalid_json(tmp_path):
    db_path = tmp_path / "orch.sqlite3"
    _setup_conv(db_path)
    model = ScriptedModel(
        [
            "not valid json!",
            json.dumps({"type": "tool", "name": "calculator", "arguments": {"expression": "19 * 23"}}),
            json.dumps({"type": "final", "text": "The answer is 437."}),
        ]
    )
    turn = asyncio.run(
        run_agent_turn(
            conversation_id="c1",
            history=[],
            user_text="What is 19 * 23?",
            model=model,
            db_path=db_path,
            files_dir=tmp_path / "files",
        )
    )
    assert turn.status == "completed"
    assert "437" in turn.answer
    assert turn.tool_calls_used == 1


def test_orchestrator_rejects_unknown_tool_and_stops_at_max_steps(tmp_path):
    db_path = tmp_path / "loop.sqlite3"
    _setup_conv(db_path)
    model = ScriptedModel(
        [json.dumps({"type": "tool", "name": "shell_exec", "arguments": {"cmd": "ls"}})]
    )
    turn = asyncio.run(
        run_agent_turn(
            conversation_id="c1",
            history=[],
            user_text="Run ls",
            model=model,
            db_path=db_path,
            files_dir=tmp_path / "files",
            max_steps=3,
        )
    )
    assert turn.status == "budget_reached"
    assert turn.steps_used == 3
    assert all(e["status"] == "rejected_unknown_tool" for e in turn.tool_events)


def test_orchestrator_pauses_for_confirmation_on_save_note(tmp_path):
    db_path = tmp_path / "conf.sqlite3"
    _setup_conv(db_path)
    model = ScriptedModel(
        [json.dumps({"type": "tool", "name": "save_note", "arguments": {"title": "OKR", "content": "Ship v1"}})]
    )
    turn = asyncio.run(
        run_agent_turn(
            conversation_id="c1",
            history=[],
            user_text="Save a note",
            model=model,
            db_path=db_path,
            files_dir=tmp_path / "files",
        )
    )
    assert turn.status == "waiting_confirmation"
    assert turn.pending_action is not None
    assert turn.pending_action["tool_name"] == "save_note"
    assert len(turn.pending_action["payload_sha256"]) == 64


def test_orchestrator_searches_local_doc(tmp_path):
    db_path = tmp_path / "doc.sqlite3"
    files_dir = tmp_path / "files"
    _setup_conv(db_path)
    ingest_bytes(
        filename="syllabus.md",
        content=b"# Week 1\nTopic is linear algebra.",
        db_path=db_path,
        files_dir=files_dir,
    )
    model = ScriptedModel(
        [
            json.dumps({"type": "tool", "name": "local_search", "arguments": {"query": "linear algebra"}}),
            json.dumps({"type": "final", "text": "Week 1 covers linear algebra [syllabus.md §1: Week 1]."}),
        ]
    )
    turn = asyncio.run(
        run_agent_turn(
            conversation_id="c1",
            history=[],
            user_text="What is week 1?",
            model=model,
            db_path=db_path,
            files_dir=files_dir,
        )
    )
    assert turn.status == "completed"
    assert "syllabus.md" in turn.answer
