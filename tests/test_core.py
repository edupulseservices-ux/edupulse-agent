"""Offline unit tests for config loopback enforcement, DB persistence, FTS5 search, memory, and policy."""
import pytest

from app.config import assert_loopback_url, is_loopback_url
from app.db import backup_data, connect, initialize, next_message_seq
from app.memory import create_memory, delete_memory, list_memories, update_memory
from app.policy import (
    create_confirmation_request,
    resolve_pending_action,
)
from app.tools.local_search import (
    DocumentError,
    delete_document,
    ingest_bytes,
    list_documents,
    search_documents,
)


def test_loopback_url_enforcement():
    assert is_loopback_url("http://127.0.0.1:11434")
    assert is_loopback_url("http://localhost:8000")
    assert is_loopback_url("http://[::1]:11435")
    assert not is_loopback_url("https://api.openai.com/v1")
    assert not is_loopback_url("http://192.168.1.5:11434")
    assert not is_loopback_url("ftp://127.0.0.1:21")
    with pytest.raises(ValueError):
        assert_loopback_url("https://example.com")


def test_db_ordering_and_cascade_delete(tmp_path):
    db_path = tmp_path / "test.sqlite3"
    initialize(db_path)
    with connect(db_path) as conn:
        conn.execute("INSERT INTO conversations (id, title) VALUES ('c1', 'Test')")
        s1 = next_message_seq(conn, "c1")
        conn.execute(
            "INSERT INTO messages (id, seq, conversation_id, role, content) VALUES ('m1', ?, 'c1', 'user', 'Hi')",
            (s1,),
        )
        s2 = next_message_seq(conn, "c1")
        conn.execute(
            "INSERT INTO messages (id, seq, conversation_id, role, content) VALUES ('m2', ?, 'c1', 'assistant', 'Hello')",
            (s2,),
        )
        rows = conn.execute(
            "SELECT content FROM messages WHERE conversation_id = 'c1' ORDER BY seq ASC"
        ).fetchall()
        assert [r["content"] for r in rows] == ["Hi", "Hello"]

        conn.execute("DELETE FROM conversations WHERE id = 'c1'")
        remaining = conn.execute("SELECT COUNT(*) AS n FROM messages").fetchone()["n"]
        assert remaining == 0


def test_db_migrates_legacy_documents_table(tmp_path):
    db_path = tmp_path / "legacy.sqlite3"
    with connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE documents (
                id TEXT PRIMARY KEY,
                original_filename TEXT NOT NULL,
                stored_filename TEXT NOT NULL,
                content_type TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
    initialize(db_path)
    with connect(db_path) as conn:
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(documents)").fetchall()}
        assert "conversation_id" in cols


def test_document_ingestion_fts5_search_and_delete(tmp_path):
    db_path = tmp_path / "docs.sqlite3"
    files_dir = tmp_path / "files"
    initialize(db_path)

    content = b"# Pricing\nEduPulse offers a free local starter tier.\n# Support\nEmail support replies within 24 hours."
    doc = ingest_bytes(
        filename="guide.md",
        content=content,
        db_path=db_path,
        files_dir=files_dir,
    )
    assert doc["chunk_count"] >= 2
    assert len(list_documents(db_path=db_path)) == 1

    hits = search_documents("starter tier", db_path=db_path)
    assert len(hits) >= 1
    assert hits[0]["filename"] == "guide.md"
    assert "Pricing" in hits[0]["section"]

    assert delete_document(doc["id"], db_path=db_path, files_dir=files_dir)
    assert search_documents("starter tier", db_path=db_path) == []
    assert list(files_dir.iterdir()) == []


def test_document_rejects_bad_extension_and_oversize(tmp_path):
    db_path = tmp_path / "docs.sqlite3"
    files_dir = tmp_path / "files"
    initialize(db_path)

    with pytest.raises(DocumentError):
        ingest_bytes(filename="malware.exe", content=b"nope", db_path=db_path, files_dir=files_dir)
    with pytest.raises(DocumentError):
        ingest_bytes(
            filename="big.txt",
            content=b"a" * 2048,
            db_path=db_path,
            files_dir=files_dir,
            max_bytes=1024,
        )


def test_memory_crud_and_expiry(tmp_path):
    db_path = tmp_path / "mem.sqlite3"
    initialize(db_path)

    item = create_memory("tone", "concise", db_path=db_path)
    expired = create_memory("old", "temp", expires_at="2020-01-01T00:00:00+00:00", db_path=db_path)
    assert [m["id"] for m in list_memories(db_path=db_path)] == [item["id"]]
    assert len(list_memories(include_expired=True, db_path=db_path)) == 2

    updated = update_memory(item["id"], value="detailed", db_path=db_path)
    assert updated["value"] == "detailed"
    assert updated["provenance"] == "user_edited"

    assert delete_memory(item["id"], db_path=db_path)
    assert delete_memory(expired["id"], db_path=db_path)


def test_confirmation_hash_binding(tmp_path):
    db_path = tmp_path / "pol.sqlite3"
    initialize(db_path)
    with connect(db_path) as conn:
        conn.execute("INSERT INTO conversations (id, title) VALUES ('c1', 'T')")

    pending = create_confirmation_request(
        conversation_id="c1",
        task_id=None,
        tool_name="save_note",
        args={"title": "Plan", "content": "Hello"},
        summary="Save note",
        db_path=db_path,
    )
    with pytest.raises(ValueError):
        resolve_pending_action(
            pending["id"], approved=True, expected_sha256="0" * 64, db_path=db_path
        )
    resolved = resolve_pending_action(
        pending["id"],
        approved=True,
        expected_sha256=pending["payload_sha256"],
        result={"saved": True},
        db_path=db_path,
    )
    assert resolved["status"] == "executed"


def test_backup_creates_snapshot(tmp_path):
    db_path = tmp_path / "data" / "agent.sqlite3"
    files_dir = tmp_path / "data" / "files"
    backups_dir = tmp_path / "backups"
    initialize(db_path)
    ingest_bytes(filename="note.txt", content=b"hello backup", db_path=db_path, files_dir=files_dir)

    snap = backup_data(db_path=db_path, files_dir=files_dir, backups_dir=backups_dir)
    assert (snap / "agent.sqlite3").is_file()
    assert (snap / "files").is_dir()
