"""SQLite persistence layer with FTS5 full-text search and safe backups.

Single trusted local user schema. For multi-user deployments, add authentication,
user_id ownership columns, and per-user authorization checks to every query.
"""
from __future__ import annotations

import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.config import BACKUPS_DIR, DB_PATH, FILES_DIR

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT 'New conversation',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    seq INTEGER NOT NULL DEFAULT 0,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK(role IN ('user', 'assistant', 'tool')),
    content TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_messages_conversation
    ON messages(conversation_id, seq, created_at);

CREATE TABLE IF NOT EXISTS tool_runs (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    task_id TEXT,
    tool_name TEXT NOT NULL,
    status TEXT NOT NULL,
    input_json TEXT NOT NULL,
    output_json TEXT,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_tool_runs_conversation
    ON tool_runs(conversation_id, created_at);

CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    objective TEXT NOT NULL,
    steps_json TEXT NOT NULL DEFAULT '[]',
    current_step INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL CHECK(status IN ('running', 'waiting_confirmation', 'completed', 'cancelled', 'failed', 'budget_reached')),
    tool_calls INTEGER NOT NULL DEFAULT 0,
    result_text TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS pending_actions (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    task_id TEXT REFERENCES tasks(id) ON DELETE CASCADE,
    tool_name TEXT NOT NULL,
    args_json TEXT NOT NULL,
    payload_sha256 TEXT NOT NULL,
    summary TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('pending', 'approved', 'rejected', 'executed', 'expired')),
    result_json TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    resolved_at TEXT
);

CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    provenance TEXT NOT NULL CHECK(provenance IN ('user_explicit', 'user_edited')),
    expires_at TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_memories_key ON memories(key);

CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    conversation_id TEXT REFERENCES conversations(id) ON DELETE CASCADE,
    original_filename TEXT NOT NULL,
    stored_filename TEXT NOT NULL,
    content_type TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE VIRTUAL TABLE IF NOT EXISTS document_chunks
USING fts5(
    file_id UNINDEXED,
    filename UNINDEXED,
    section UNINDEXED,
    chunk_index UNINDEXED,
    chunk_text
);
"""


class _ClosingConnection(sqlite3.Connection):
    """SQLite connection whose context manager commits/rolls back AND closes."""

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            return super().__exit__(exc_type, exc_val, exc_tb)
        finally:
            self.close()


def connect(db_path: Optional[Path] = None) -> sqlite3.Connection:
    target = Path(db_path or DB_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=10, factory=_ClosingConnection)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def has_fts5(db_path: Optional[Path] = None) -> bool:
    try:
        with connect(db_path) as conn:
            conn.execute("SELECT 1 FROM document_chunks LIMIT 1").fetchall()
        return True
    except sqlite3.Error:
        return False


def initialize(db_path: Optional[Path] = None) -> None:
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)
        # Safe in-place migration for existing DBs created before conversation_id scoping
        cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(documents)").fetchall()
        }
        if "conversation_id" not in cols:
            conn.execute(
                "ALTER TABLE documents ADD COLUMN conversation_id TEXT "
                "REFERENCES conversations(id) ON DELETE CASCADE"
            )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_documents_conversation "
            "ON documents(conversation_id)"
        )


def next_message_seq(conn: sqlite3.Connection, conversation_id: str) -> int:
    row = conn.execute(
        "SELECT COALESCE(MAX(seq), 0) + 1 AS next_seq FROM messages WHERE conversation_id = ?",
        (conversation_id,),
    ).fetchone()
    return int(row["next_seq"])


def backup_data(
    db_path: Optional[Path] = None,
    files_dir: Optional[Path] = None,
    backups_dir: Optional[Path] = None,
) -> Path:
    """Create a consistent SQLite snapshot + copy of local uploaded files."""
    src_db = Path(db_path or DB_PATH)
    src_files = Path(files_dir or FILES_DIR)
    dst_root = Path(backups_dir or BACKUPS_DIR)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    snapshot_dir = dst_root / f"backup-{stamp}"
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    # Use SQLite online backup API so snapshots are consistent even while running
    dst_db = snapshot_dir / "agent.sqlite3"
    with connect(src_db) as source:
        target = sqlite3.connect(str(dst_db))
        try:
            source.backup(target)
        finally:
            target.close()

    if src_files.exists():
        shutil.copytree(src_files, snapshot_dir / "files", dirs_exist_ok=True)

    return snapshot_dir
