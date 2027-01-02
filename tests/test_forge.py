"""Unit and adversarial security tests for Forge Phase 1."""
import asyncio
import json

import pytest

from app.forge.controller import (
    get_forge_diff,
    get_forge_events,
    get_forge_task,
    run_forge_build_task,
)
from app.forge.state import (
    create_forge_approval,
    init_forge_db,
    replay_task_state,
    resolve_forge_approval,
    transition_state,
)
from app.forge.verify import verify_html_content, verify_workspace
from app.forge.workspace import ForgeWorkspace, WorkspaceError
from app.model import Completion


class MockCodeModel:
    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.i = 0

    async def complete(self, messages, *, temperature: float = 0.0) -> Completion:
        text = self.replies[min(self.i, len(self.replies) - 1)]
        self.i += 1
        return Completion(text=text)


def test_workspace_blocks_path_traversal_and_tracks_diff(tmp_path):
    ws = ForgeWorkspace(tmp_path / "ws")
    with pytest.raises(WorkspaceError):
        ws.write_file("../escape.txt", "nope")
    with pytest.raises(WorkspaceError):
        ws.read_range("../../Windows/win.ini")

    info = ws.write_file("index.html", "<!DOCTYPE html><html><body><h1>Hi</h1></body></html>")
    assert info["content_hash"].startswith("sha256:")
    assert "index.html" in ws.list_files()
    hits = ws.search("<h1>Hi")
    assert len(hits) == 1
    assert hits[0]["trust"] == "untrusted_repository_data"

    diff = ws.diff()
    assert "+<!DOCTYPE html>" in diff


def test_html_verifier_catches_truncated_blank_page():
    # Exact failure mode from screenshot: stops inside <style>, no <body>
    broken = '<!DOCTYPE html><html><head><style>body { color: #333;'
    checks = verify_html_content(broken, "index.html")
    by_name = {c["name"]: c["status"] for c in checks}
    assert by_name["html.document_structure"] == "fail"
    assert by_name["html.non_empty_body"] == "fail"
    assert by_name["html.balanced_style"] == "fail"

    valid = "<!DOCTYPE html><html><head><style>body{margin:0}</style></head><body><h1>EduPulse</h1></body></html>"
    ok_checks = verify_html_content(valid, "index.html")
    ok_map = {c["name"]: c["status"] for c in ok_checks}
    assert ok_map["html.document_structure"] == "pass"
    assert ok_map["html.non_empty_body"] == "pass"
    assert ok_map["html.balanced_style"] == "pass"
    assert ok_map["js.syntax_check"] == "not_run"


def test_verify_workspace_catches_secrets(tmp_path):
    ws = ForgeWorkspace(tmp_path / "sec")
    ws.write_file("config.json", json.dumps({"key": "AKIA1234567890ABCDEF"}))
    report = verify_workspace(ws.root)
    assert report["overall"] == "failed"
    assert any(c["name"] == "security.secret_scan" and c["status"] == "fail" for c in report["checks"])


def test_forge_approval_is_one_use_and_hash_bound(tmp_path):
    db_path = tmp_path / "forge.sqlite3"
    init_forge_db(db_path)
    from app.db import connect

    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO forge_tasks (task_id, title, request_text, workspace_dir, status, created_at, updated_at)
            VALUES ('t1', 'Test', 'Build', '/tmp/ws', 'CREATED', '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00')
            """
        )

    ap = create_forge_approval(
        task_id="t1",
        tool_name="publish.release",
        arguments={"target": "staging"},
        summary="Publish staging",
        db_path=db_path,
    )
    # Wrong hash rejected
    with pytest.raises(ValueError):
        resolve_forge_approval(
            task_id="t1",
            approval_id=ap["approval_id"],
            decision="approve",
            expected_payload_hash="sha256:bad",
            db_path=db_path,
        )
    # Valid one-use approval succeeds
    res = resolve_forge_approval(
        task_id="t1",
        approval_id=ap["approval_id"],
        decision="approve",
        expected_payload_hash=ap["payload_hash"],
        db_path=db_path,
    )
    assert res["decision"] == "approve"
    # Second use blocked
    with pytest.raises(ValueError):
        resolve_forge_approval(
            task_id="t1",
            approval_id=ap["approval_id"],
            decision="approve",
            expected_payload_hash=ap["payload_hash"],
            db_path=db_path,
        )


def test_forge_repair_loop_and_event_replay(tmp_path):
    db_path = tmp_path / "forge.sqlite3"
    data_dir = tmp_path / "data"
    broken_html = "```html\n<!DOCTYPE html><html><head><style>body{color:red"
    fixed_html = (
        "```html\n<!DOCTYPE html><html><head><style>body{color:#202623}</style></head>"
        "<body><h1>Noodle Fixed</h1></body></html>\n```"
    )
    model = MockCodeModel([broken_html, fixed_html])
    task = asyncio.run(
        run_forge_build_task(
            request_text="Build a tiny page",
            model=model,
            max_repair_attempts=1,
            db_path=db_path,
            data_dir=data_dir,
        )
    )
    assert task["status"] == "COMPLETED"
    assert task["verification"]["overall"] == "passed"
    assert model.i == 2  # proved repair loop ran after first check failed

    events = get_forge_events(task["task_id"], db_path=db_path)
    assert len(events) >= 6
    replay = replay_task_state(task["task_id"], db_path=db_path)
    assert replay["replayed_status"] == "COMPLETED"

    diff = get_forge_diff(task["task_id"], db_path=db_path)
    assert "Noodle Fixed" in diff

    # Completion gate invariant: cannot skip verification
    with pytest.raises(ValueError):
        transition_state(task["task_id"], "COMPLETED", db_path=db_path)


def test_forge_fails_honestly_when_repair_exhausted(tmp_path):
    db_path = tmp_path / "forge_fail.sqlite3"
    data_dir = tmp_path / "data"
    model = MockCodeModel(["```html\n<html><head><style>body{"])
    task = asyncio.run(
        run_forge_build_task(
            request_text="Build broken",
            model=model,
            max_repair_attempts=0,
            db_path=db_path,
            data_dir=data_dir,
        )
    )
    assert task["status"] == "FAILED"
    assert task["verification"]["overall"] == "failed"
    assert task["verification"]["failed"] >= 2
