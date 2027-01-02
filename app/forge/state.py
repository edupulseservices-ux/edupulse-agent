"""Canonical Forge task state machine, append-only event log, and DB schema."""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from app.config import DB_PATH
from app.db import connect

VALID_STATES = (
    "CREATED",
    "DISCOVERING",
    "PLANNING",
    "EXECUTING",
    "VERIFYING",
    "NEEDS_USER",
    "FINAL_REVIEW",
    "COMPLETED",
    "FAILED",
    "CANCELLED",
    "BUDGET_EXHAUSTED",
)

TERMINAL_STATES = {"COMPLETED", "FAILED", "CANCELLED", "BUDGET_EXHAUSTED"}

ALLOWED_TRANSITIONS: dict[str, set[str]] = {
    "CREATED": {"DISCOVERING", "CANCELLED", "FAILED"},
    "DISCOVERING": {"PLANNING", "NEEDS_USER", "CANCELLED", "FAILED", "BUDGET_EXHAUSTED"},
    "PLANNING": {"EXECUTING", "NEEDS_USER", "CANCELLED", "FAILED", "BUDGET_EXHAUSTED"},
    "EXECUTING": {"VERIFYING", "NEEDS_USER", "CANCELLED", "FAILED", "BUDGET_EXHAUSTED"},
    "VERIFYING": {"EXECUTING", "FINAL_REVIEW", "NEEDS_USER", "CANCELLED", "FAILED", "BUDGET_EXHAUSTED"},
    "NEEDS_USER": {"PLANNING", "EXECUTING", "VERIFYING", "FINAL_REVIEW", "CANCELLED", "FAILED"},
    "FINAL_REVIEW": {"COMPLETED", "EXECUTING", "FAILED", "CANCELLED"},
    "COMPLETED": set(),
    "FAILED": set(),
    "CANCELLED": set(),
    "BUDGET_EXHAUSTED": set(),
}

FORGE_SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS forge_tasks (
    task_id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL DEFAULT 'local-user',
    title TEXT NOT NULL,
    request_text TEXT NOT NULL,
    workspace_dir TEXT NOT NULL,
    status TEXT NOT NULL,
    config_json TEXT NOT NULL DEFAULT '{}',
    plan_json TEXT NOT NULL DEFAULT '[]',
    verification_json TEXT NOT NULL DEFAULT '{}',
    summary TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS forge_events (
    event_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES forge_tasks(task_id) ON DELETE CASCADE,
    sequence INTEGER NOT NULL,
    type TEXT NOT NULL,
    actor TEXT NOT NULL,
    state_before TEXT,
    state_after TEXT,
    payload_json TEXT NOT NULL DEFAULT '{}',
    timestamp TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_forge_events_seq
    ON forge_events(task_id, sequence);

CREATE TABLE IF NOT EXISTS forge_tool_calls (
    call_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES forge_tasks(task_id) ON DELETE CASCADE,
    tool_name TEXT NOT NULL,
    version TEXT NOT NULL DEFAULT '1.0',
    arguments_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    summary TEXT NOT NULL,
    artifact_ref TEXT,
    exit_code INTEGER,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    truncated INTEGER NOT NULL DEFAULT 0,
    started_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS forge_artifacts (
    artifact_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES forge_tasks(task_id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    path TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    retention_class TEXT NOT NULL DEFAULT 'task',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS forge_approvals (
    approval_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES forge_tasks(task_id) ON DELETE CASCADE,
    tool_name TEXT NOT NULL,
    tool_version TEXT NOT NULL DEFAULT '1.0',
    payload_hash TEXT NOT NULL,
    args_json TEXT NOT NULL,
    summary TEXT NOT NULL,
    scope TEXT NOT NULL DEFAULT 'workspace_high_impact',
    expires_at TEXT NOT NULL,
    consumed_at TEXT,
    decision TEXT,
    created_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_approval_hash(
    *,
    task_id: str,
    tool_name: str,
    tool_version: str,
    arguments: dict[str, Any],
    scope: str,
    expires_at: str,
) -> str:
    canonical = json.dumps(
        {
            "task_id": task_id,
            "tool_name": tool_name,
            "tool_version": tool_version,
            "arguments": arguments,
            "scope": scope,
            "expires_at": expires_at,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def init_forge_db(db_path: Optional[Path] = None) -> None:
    with connect(db_path or DB_PATH) as conn:
        conn.executescript(FORGE_SCHEMA)


def append_event(
    *,
    task_id: str,
    event_type: str,
    actor: str,
    state_before: Optional[str] = None,
    state_after: Optional[str] = None,
    payload: Optional[dict[str, Any]] = None,
    db_path: Optional[Path] = None,
) -> dict[str, Any]:
    event_id = str(uuid.uuid4())
    ts = _now()
    payload_str = json.dumps(payload or {}, ensure_ascii=False, default=str)[:8000]
    with connect(db_path or DB_PATH) as conn:
        row = conn.execute(
            "SELECT COALESCE(MAX(sequence), 0) + 1 AS next_seq FROM forge_events WHERE task_id = ?",
            (task_id,),
        ).fetchone()
        seq = int(row["next_seq"])
        conn.execute(
            """
            INSERT INTO forge_events
                (event_id, task_id, sequence, type, actor, state_before, state_after, payload_json, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (event_id, task_id, seq, event_type, actor, state_before, state_after, payload_str, ts),
        )
    return {
        "event_id": event_id,
        "task_id": task_id,
        "sequence": seq,
        "type": event_type,
        "actor": actor,
        "state_before": state_before,
        "state_after": state_after,
        "payload": json.loads(payload_str),
        "timestamp": ts,
    }


def transition_state(
    task_id: str,
    new_state: str,
    *,
    actor: str = "controller",
    payload: Optional[dict[str, Any]] = None,
    db_path: Optional[Path] = None,
) -> str:
    """Transition task state strictly enforcing the Forge lifecycle invariants."""
    if new_state not in VALID_STATES:
        raise ValueError(f"Unknown Forge state: {new_state}")
    with connect(db_path or DB_PATH) as conn:
        row = conn.execute(
            "SELECT status, verification_json FROM forge_tasks WHERE task_id = ?",
            (task_id,),
        ).fetchone()
        if row is None:
            raise LookupError(f"Forge task not found: {task_id}")
        current = row["status"]
        if new_state not in ALLOWED_TRANSITIONS.get(current, set()):
            raise ValueError(f"Invalid transition: {current} -> {new_state}")

        # Invariant #4: block COMPLETED unless verification evidence has been recorded
        if new_state == "COMPLETED":
            ver = json.loads(row["verification_json"] or "{}")
            checks = ver.get("checks") or []
            if not checks:
                raise ValueError(
                    "Completion gate blocked: no verification checks have been recorded."
                )

        now = _now()
        conn.execute(
            "UPDATE forge_tasks SET status = ?, updated_at = ? WHERE task_id = ?",
            (new_state, now, task_id),
        )

    append_event(
        task_id=task_id,
        event_type="state_transition",
        actor=actor,
        state_before=current,
        state_after=new_state,
        payload=payload,
        db_path=db_path,
    )
    return new_state


def replay_task_state(task_id: str, db_path: Optional[Path] = None) -> dict[str, Any]:
    """Deterministically reconstruct task status from the append-only event log."""
    with connect(db_path or DB_PATH) as conn:
        events = conn.execute(
            "SELECT * FROM forge_events WHERE task_id = ? ORDER BY sequence ASC",
            (task_id,),
        ).fetchall()
    if not events:
        raise LookupError(f"No events for task: {task_id}")
    status = "CREATED"
    transitions = 0
    for ev in events:
        if ev["type"] == "state_transition" and ev["state_after"]:
            status = ev["state_after"]
            transitions += 1
    return {
        "task_id": task_id,
        "replayed_status": status,
        "event_count": len(events),
        "transition_count": transitions,
    }


def record_tool_call(
    *,
    task_id: str,
    tool_name: str,
    arguments: dict[str, Any],
    status: str,
    summary: str,
    duration_ms: int = 0,
    exit_code: Optional[int] = None,
    artifact_ref: Optional[str] = None,
    truncated: bool = False,
    version: str = "1.0",
    db_path: Optional[Path] = None,
) -> dict[str, Any]:
    call_id = str(uuid.uuid4())
    started_at = _now()
    args_hash = sha256_text(json.dumps(arguments, sort_keys=True, ensure_ascii=False, default=str))
    with connect(db_path or DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO forge_tool_calls
                (call_id, task_id, tool_name, version, arguments_hash, status, summary,
                 artifact_ref, exit_code, duration_ms, truncated, started_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                call_id, task_id, tool_name, version, args_hash, status, summary[:1000],
                artifact_ref, exit_code, int(duration_ms), int(truncated), started_at,
            ),
        )
    return {
        "tool_call_id": call_id,
        "status": status,
        "started_at": started_at,
        "duration_ms": int(duration_ms),
        "summary": summary[:1000],
        "artifact_ref": artifact_ref,
        "exit_code": exit_code,
        "truncated": bool(truncated),
    }


def record_artifact(
    *,
    task_id: str,
    kind: str,
    path: str,
    content: str,
    retention_class: str = "task",
    db_path: Optional[Path] = None,
) -> dict[str, Any]:
    artifact_id = str(uuid.uuid4())
    content_bytes = content.encode("utf-8")
    digest = sha256_text(content)
    created_at = _now()
    with connect(db_path or DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO forge_artifacts
                (artifact_id, task_id, kind, path, content_hash, size_bytes, retention_class, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (artifact_id, task_id, kind, path, digest, len(content_bytes), retention_class, created_at),
        )
    return {
        "artifact_id": artifact_id,
        "task_id": task_id,
        "kind": kind,
        "path": path,
        "content_hash": digest,
        "size_bytes": len(content_bytes),
        "uri": f"artifact://{task_id}/{artifact_id}",
    }


def create_forge_approval(
    *,
    task_id: str,
    tool_name: str,
    arguments: dict[str, Any],
    summary: str,
    scope: str = "workspace_high_impact",
    tool_version: str = "1.0",
    ttl_seconds: int = 900,
    db_path: Optional[Path] = None,
) -> dict[str, Any]:
    approval_id = str(uuid.uuid4())
    created = datetime.now(timezone.utc)
    expires_at = (created + timedelta(seconds=ttl_seconds)).isoformat()
    digest = canonical_approval_hash(
        task_id=task_id,
        tool_name=tool_name,
        tool_version=tool_version,
        arguments=arguments,
        scope=scope,
        expires_at=expires_at,
    )
    args_json = json.dumps(arguments, sort_keys=True, ensure_ascii=False)
    with connect(db_path or DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO forge_approvals
                (approval_id, task_id, tool_name, tool_version, payload_hash, args_json,
                 summary, scope, expires_at, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                approval_id, task_id, tool_name, tool_version, digest, args_json,
                summary, scope, expires_at, created.isoformat(),
            ),
        )
    return {
        "approval_id": approval_id,
        "task_id": task_id,
        "tool_name": tool_name,
        "tool_version": tool_version,
        "arguments": arguments,
        "payload_hash": digest,
        "summary": summary,
        "scope": scope,
        "expires_at": expires_at,
    }


def resolve_forge_approval(
    *,
    task_id: str,
    approval_id: str,
    decision: str,
    expected_payload_hash: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> dict[str, Any]:
    if decision not in ("approve", "reject"):
        raise ValueError("decision must be 'approve' or 'reject'")
    now = datetime.now(timezone.utc)
    with connect(db_path or DB_PATH) as conn:
        row = conn.execute(
            "SELECT * FROM forge_approvals WHERE approval_id = ? AND task_id = ?",
            (approval_id, task_id),
        ).fetchone()
        if row is None:
            raise LookupError("Approval request not found")
        if row["consumed_at"] is not None:
            raise ValueError("Approval token has already been consumed (one-use only)")
        expires = datetime.fromisoformat(row["expires_at"])
        if expires <= now:
            raise ValueError("Approval token has expired")
        if decision == "approve":
            if not expected_payload_hash or expected_payload_hash != row["payload_hash"]:
                raise ValueError("Payload hash mismatch — approval invalidated")
        conn.execute(
            "UPDATE forge_approvals SET consumed_at = ?, decision = ? WHERE approval_id = ?",
            (now.isoformat(), decision, approval_id),
        )
        updated = conn.execute(
            "SELECT * FROM forge_approvals WHERE approval_id = ?", (approval_id,)
        ).fetchone()
    return dict(updated)
