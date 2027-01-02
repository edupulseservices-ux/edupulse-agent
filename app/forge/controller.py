"""Forge Phase 1 task controller (strictly local EduPulse Inference, zero APIs)."""
from __future__ import annotations

import json
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from app.config import DATA_DIR, DB_PATH
from app.db import connect
from app.forge.state import (
    append_event,
    init_forge_db,
    record_artifact,
    record_tool_call,
    transition_state,
)
from app.forge.verify import verify_workspace
from app.forge.workspace import ForgeWorkspace
from app.model import ModelClient


def _extract_html_from_reply(text: str) -> Optional[str]:
    """Extract HTML artifact from a fenced block or raw HTML document."""
    raw = text.strip()
    # Unwrap {"type":"final","text":"..."} if model returned action JSON
    if raw.startswith("{") and raw.endswith("}"):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and isinstance(obj.get("text"), str):
                raw = obj["text"]
        except json.JSONDecodeError:
            pass

    fenced = re.search(r"```(?:html|htm)?\s*\n([\s\S]*?)(?:```|$)", raw, re.I)
    if fenced and ("<html" in fenced.group(1).lower() or "<body" in fenced.group(1).lower() or "<style" in fenced.group(1).lower()):
        return fenced.group(1).strip()

    doc = re.search(r"(<!doctype\s+html[\s\S]*|<html[\s\S]*)", raw, re.I)
    if doc:
        return doc.group(1).strip()
    return None


def _build_forge_root(data_dir: Optional[Path] = None) -> Path:
    root = Path(data_dir or DATA_DIR) / "forge_workspaces"
    root.mkdir(parents=True, exist_ok=True)
    return root


def list_forge_tasks(db_path: Optional[Path] = None) -> list[dict[str, Any]]:
    init_forge_db(db_path)
    with connect(db_path or DB_PATH) as conn:
        rows = conn.execute(
            "SELECT task_id, title, status, summary, verification_json, created_at, updated_at "
            "FROM forge_tasks ORDER BY created_at DESC LIMIT 50"
        ).fetchall()
    out = []
    for r in rows:
        item = dict(r)
        item["verification"] = json.loads(item.pop("verification_json") or "{}")
        out.append(item)
    return out


def get_forge_task(task_id: str, db_path: Optional[Path] = None) -> Optional[dict[str, Any]]:
    init_forge_db(db_path)
    with connect(db_path or DB_PATH) as conn:
        row = conn.execute("SELECT * FROM forge_tasks WHERE task_id = ?", (task_id,)).fetchone()
        if row is None:
            return None
        artifacts = conn.execute(
            "SELECT * FROM forge_artifacts WHERE task_id = ? ORDER BY created_at ASC", (task_id,)
        ).fetchall()
        tool_calls = conn.execute(
            "SELECT * FROM forge_tool_calls WHERE task_id = ? ORDER BY started_at ASC", (task_id,)
        ).fetchall()
        approvals = conn.execute(
            "SELECT * FROM forge_approvals WHERE task_id = ? ORDER BY created_at DESC", (task_id,)
        ).fetchall()

    data = dict(row)
    data["config"] = json.loads(data.pop("config_json") or "{}")
    data["plan"] = json.loads(data.pop("plan_json") or "[]")
    data["verification"] = json.loads(data.pop("verification_json") or "{}")
    data["artifacts"] = [dict(a) for a in artifacts]
    data["tool_calls"] = [dict(t) for t in tool_calls]
    data["approvals"] = [dict(ap) for ap in approvals]
    return data


def get_forge_events(task_id: str, db_path: Optional[Path] = None) -> list[dict[str, Any]]:
    init_forge_db(db_path)
    with connect(db_path or DB_PATH) as conn:
        rows = conn.execute(
            "SELECT * FROM forge_events WHERE task_id = ? ORDER BY sequence ASC", (task_id,)
        ).fetchall()
    out = []
    for r in rows:
        item = dict(r)
        item["payload"] = json.loads(item.pop("payload_json") or "{}")
        out.append(item)
    return out


def get_forge_diff(task_id: str, db_path: Optional[Path] = None) -> str:
    task = get_forge_task(task_id, db_path=db_path)
    if task is None:
        raise LookupError("Forge task not found")
    ws = ForgeWorkspace(Path(task["workspace_dir"]))
    return ws.diff()


def read_forge_artifact(
    task_id: str, artifact_id: str, db_path: Optional[Path] = None
) -> Optional[dict[str, Any]]:
    init_forge_db(db_path)
    with connect(db_path or DB_PATH) as conn:
        task_row = conn.execute(
            "SELECT workspace_dir FROM forge_tasks WHERE task_id = ?", (task_id,)
        ).fetchone()
        art_row = conn.execute(
            "SELECT * FROM forge_artifacts WHERE artifact_id = ? AND task_id = ?",
            (artifact_id, task_id),
        ).fetchone()
    if task_row is None or art_row is None:
        return None
    ws = ForgeWorkspace(Path(task_row["workspace_dir"]))
    content = ws.read_range(art_row["path"], 1, 2000)["content"]
    return {**dict(art_row), "content": content}


async def run_forge_build_task(
    *,
    request_text: str,
    model: ModelClient,
    title: Optional[str] = None,
    max_repair_attempts: int = 1,
    db_path: Optional[Path] = None,
    data_dir: Optional[Path] = None,
    cancel_check=None,
) -> dict[str, Any]:
    """Execute a complete Forge Phase 1 local build-and-verify loop."""
    init_forge_db(db_path)
    task_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    ws_dir = _build_forge_root(data_dir) / task_id
    ws = ForgeWorkspace(ws_dir)
    task_title = (title or request_text.strip()[:56] or "Forge build task").strip()

    with connect(db_path or DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO forge_tasks
                (task_id, title, request_text, workspace_dir, status, config_json, plan_json, verification_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, 'CREATED', ?, '[]', '{}', ?, ?)
            """,
            (
                task_id,
                task_title,
                request_text,
                str(ws.root),
                json.dumps({"max_repair_attempts": max_repair_attempts, "profile": "local"}),
                now,
                now,
            ),
        )

    append_event(
        task_id=task_id,
        event_type="task_created",
        actor="user",
        state_after="CREATED",
        payload={"title": task_title},
        db_path=db_path,
    )

    # 1. DISCOVERING
    transition_state(task_id, "DISCOVERING", db_path=db_path)
    t0 = time.perf_counter()
    existing = ws.list_files()
    record_tool_call(
        task_id=task_id,
        tool_name="workspace.list",
        arguments={},
        status="ok",
        summary=f"Discovered {len(existing)} file(s) in isolated workspace.",
        duration_ms=int((time.perf_counter() - t0) * 1000),
        db_path=db_path,
    )

    if cancel_check and cancel_check(task_id):
        transition_state(task_id, "CANCELLED", db_path=db_path)
        return get_forge_task(task_id, db_path=db_path)

    # 2. PLANNING
    transition_state(task_id, "PLANNING", db_path=db_path)
    plan = [
        "Generate a compact self-contained HTML5 artifact inside isolated workspace",
        "Write index.html and capture SHA-256 hash + unified diff",
        "Run deterministic HTML, balance, JS syntax, and secret verification checks",
        "Report exact pass/fail/skipped evidence without hiding failures",
    ]
    with connect(db_path or DB_PATH) as conn:
        conn.execute(
            "UPDATE forge_tasks SET plan_json = ?, updated_at = ? WHERE task_id = ?",
            (json.dumps(plan), datetime.now(timezone.utc).isoformat(), task_id),
        )

    # 3. EXECUTING <-> VERIFYING bounded loop
    transition_state(task_id, "EXECUTING", db_path=db_path)
    verification: dict[str, Any] = {}
    feedback = ""
    attempts = 0

    while attempts <= max_repair_attempts:
        attempts += 1
        if cancel_check and cancel_check(task_id):
            transition_state(task_id, "CANCELLED", db_path=db_path)
            return get_forge_task(task_id, db_path=db_path)

        prompt = (
            f"Build this as ONE short, complete, self-contained HTML5 page (keep CSS/JS compact so it finishes cleanly "
            f"with <!DOCTYPE html>, <html>, <head>, <style>, <body>, </body>, </html>):\n\n{request_text}"
        )
        if feedback:
            prompt += f"\n\nPrevious verification FAILED with these concrete errors — fix them all:\n{feedback}"

        t_gen = time.perf_counter()
        completion = await model.complete(
            [{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        gen_ms = int((time.perf_counter() - t_gen) * 1000)

        html_content = _extract_html_from_reply(completion.text) or completion.text
        w_info = ws.write_file("index.html", html_content)
        art = record_artifact(
            task_id=task_id,
            kind="html_app",
            path="index.html",
            content=html_content,
            db_path=db_path,
        )
        record_tool_call(
            task_id=task_id,
            tool_name="workspace.write",
            arguments={"path": "index.html", "attempt": attempts},
            status="ok",
            summary=f"Wrote index.html ({w_info['size_bytes']} bytes, attempt {attempts})",
            artifact_ref=art["uri"],
            duration_ms=gen_ms,
            db_path=db_path,
        )

        # Transition to VERIFYING
        transition_state(task_id, "VERIFYING", db_path=db_path)
        t_ver = time.perf_counter()
        verification = verify_workspace(ws.root)
        ver_ms = int((time.perf_counter() - t_ver) * 1000)
        with connect(db_path or DB_PATH) as conn:
            conn.execute(
                "UPDATE forge_tasks SET verification_json = ?, updated_at = ? WHERE task_id = ?",
                (json.dumps(verification), datetime.now(timezone.utc).isoformat(), task_id),
            )
        record_tool_call(
            task_id=task_id,
            tool_name="workspace.verify",
            arguments={"attempt": attempts},
            status="ok" if verification["overall"] == "passed" else "error",
            summary=(
                f"pass={verification['passed']} fail={verification['failed']} "
                f"skipped={verification['skipped']} not_run={verification['not_run']}"
            ),
            exit_code=0 if verification["overall"] == "passed" else 1,
            duration_ms=ver_ms,
            db_path=db_path,
        )

        if verification["overall"] == "passed":
            break

        if attempts <= max_repair_attempts:
            failed_msgs = [
                f"- {c['name']}: {c['detail']}"
                for c in verification["checks"]
                if c["status"] == "fail"
            ]
            feedback = "\n".join(failed_msgs)
            transition_state(
                task_id,
                "EXECUTING",
                payload={"reason": "repair_attempt", "failed_checks": failed_msgs},
                db_path=db_path,
            )

    # 4. FINAL_REVIEW -> COMPLETED (or FAILED honestly if checks failed!)
    transition_state(task_id, "FINAL_REVIEW", db_path=db_path)
    summary = (
        f"Verification {verification.get('overall', 'failed')}: "
        f"{verification.get('passed', 0)} passed, {verification.get('failed', 0)} failed, "
        f"{verification.get('skipped', 0)} skipped, {verification.get('not_run', 0)} not_run."
    )
    final_state = "COMPLETED" if verification.get("overall") == "passed" else "FAILED"
    with connect(db_path or DB_PATH) as conn:
        conn.execute(
            "UPDATE forge_tasks SET summary = ?, updated_at = ? WHERE task_id = ?",
            (summary, datetime.now(timezone.utc).isoformat(), task_id),
        )
    transition_state(task_id, final_state, payload={"summary": summary}, db_path=db_path)
    return get_forge_task(task_id, db_path=db_path)
