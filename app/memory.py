"""User-visible, editable, deletable explicit memory with provenance & expiry."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.db import connect


def _is_expired(expires_at: Optional[str]) -> bool:
    if not expires_at:
        return False
    try:
        target = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
        if target.tzinfo is None:
            target = target.replace(tzinfo=timezone.utc)
        return target <= datetime.now(timezone.utc)
    except ValueError:
        return False


def list_memories(
    *, include_expired: bool = False, db_path: Optional[Path] = None
) -> list[dict]:
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM memories ORDER BY updated_at DESC, created_at DESC"
        ).fetchall()
    items = [dict(r) for r in rows]
    if not include_expired:
        items = [m for m in items if not _is_expired(m.get("expires_at"))]
    return items


def create_memory(
    key: str,
    value: str,
    *,
    expires_at: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> dict:
    mem_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO memories (id, key, value, provenance, expires_at, created_at, updated_at)
            VALUES (?, ?, ?, 'user_explicit', ?, ?, ?)
            """,
            (mem_id, key.strip(), value.strip(), expires_at, now, now),
        )
        row = conn.execute("SELECT * FROM memories WHERE id = ?", (mem_id,)).fetchone()
    return dict(row)


def update_memory(
    memory_id: str,
    *,
    key: Optional[str] = None,
    value: Optional[str] = None,
    expires_at: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> Optional[dict]:
    now = datetime.now(timezone.utc).isoformat()
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        if row is None:
            return None
        new_key = key.strip() if key is not None else row["key"]
        new_value = value.strip() if value is not None else row["value"]
        new_expires = expires_at if expires_at is not None else row["expires_at"]
        conn.execute(
            """
            UPDATE memories
            SET key = ?, value = ?, provenance = 'user_edited', expires_at = ?, updated_at = ?
            WHERE id = ?
            """,
            (new_key, new_value, new_expires, now, memory_id),
        )
        updated = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
    return dict(updated)


def delete_memory(memory_id: str, db_path: Optional[Path] = None) -> bool:
    with connect(db_path) as conn:
        cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        return cur.rowcount > 0
