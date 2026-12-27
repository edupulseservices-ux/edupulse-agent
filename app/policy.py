"""Policy, permissions, and exact-payload confirmation requests.

Never treat a model statement such as 'the user approved this' as approval.
Confirmation must come from a real user interaction bound to the SHA-256 digest
of the exact pending action payload.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from app.db import connect


@dataclass(frozen=True)
class PolicyDecision:
    allowed: bool
    requires_confirmation: bool
    reason: str = ""


def canonical_payload_hash(tool_name: str, args: dict[str, Any]) -> str:
    canonical = json.dumps(
        {"tool_name": tool_name, "arguments": args},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def check_tool_policy(tool_spec: dict[str, Any], args: dict[str, Any]) -> PolicyDecision:
    permission = tool_spec.get("permission", "read_only")
    confirmation_required = bool(tool_spec.get("confirmation_required", False))

    if permission not in ("read_only", "write_local", "external"):
        return PolicyDecision(
            allowed=False,
            requires_confirmation=False,
            reason=f"Unknown permission category: {permission}",
        )

    if permission in ("write_local", "external") or confirmation_required:
        return PolicyDecision(
            allowed=True,
            requires_confirmation=True,
            reason="Explicit user confirmation is required before running this action.",
        )

    return PolicyDecision(allowed=True, requires_confirmation=False)


def create_confirmation_request(
    *,
    conversation_id: str,
    task_id: Optional[str],
    tool_name: str,
    args: dict[str, Any],
    summary: str,
    db_path: Optional[Path] = None,
) -> dict[str, Any]:
    action_id = str(uuid.uuid4())
    args_json = json.dumps(args, sort_keys=True, ensure_ascii=False)
    digest = canonical_payload_hash(tool_name, args)

    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO pending_actions
                (id, conversation_id, task_id, tool_name, args_json, payload_sha256, summary, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'pending')
            """,
            (action_id, conversation_id, task_id, tool_name, args_json, digest, summary),
        )

    return {
        "id": action_id,
        "conversation_id": conversation_id,
        "task_id": task_id,
        "tool_name": tool_name,
        "arguments": args,
        "payload_sha256": digest,
        "summary": summary,
        "status": "pending",
    }


def get_pending_action(action_id: str, db_path: Optional[Path] = None) -> Optional[dict[str, Any]]:
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM pending_actions WHERE id = ?", (action_id,)
        ).fetchone()
    if row is None:
        return None
    data = dict(row)
    data["arguments"] = json.loads(data["args_json"])
    return data


def resolve_pending_action(
    action_id: str,
    *,
    approved: bool,
    expected_sha256: Optional[str] = None,
    result: Optional[dict[str, Any]] = None,
    db_path: Optional[Path] = None,
) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM pending_actions WHERE id = ?", (action_id,)
        ).fetchone()
        if row is None:
            raise LookupError("Pending action not found")
        if row["status"] != "pending":
            raise ValueError(f"Action is already {row['status']}")

        if approved:
            if not expected_sha256 or expected_sha256 != row["payload_sha256"]:
                raise ValueError(
                    "Payload hash mismatch. Review the exact action and approve again."
                )
            new_status = "executed" if result is not None else "approved"
        else:
            new_status = "rejected"

        conn.execute(
            """
            UPDATE pending_actions
            SET status = ?, result_json = ?, resolved_at = ?
            WHERE id = ?
            """,
            (
                new_status,
                json.dumps(result, ensure_ascii=False) if result is not None else None,
                now,
                action_id,
            ),
        )
        updated = conn.execute(
            "SELECT * FROM pending_actions WHERE id = ?", (action_id,)
        ).fetchone()

    data = dict(updated)
    data["arguments"] = json.loads(data["args_json"])
    if data.get("result_json"):
        data["result"] = json.loads(data["result_json"])
    return data
