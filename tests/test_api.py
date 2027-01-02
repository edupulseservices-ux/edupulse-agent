"""FastAPI endpoint integration tests (offline using EduPulse demo client)."""
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.model import EduPulseInProcessClient


def _make_client(tmp_path):
    cfg = Settings(
        data_dir=tmp_path / "data",
        files_dir=tmp_path / "data" / "files",
        backups_dir=tmp_path / "data" / "backups",
        db_path=tmp_path / "data" / "agent.sqlite3",
        model_backend="edupulse_local",
        model_base_url="http://127.0.0.1:11434",
        model_name="demo",
        model_timeout_seconds=10.0,
        edupulse_model_path="",
        max_agent_steps=6,
        max_tool_calls=8,
        max_context_chars=16000,
        max_history_messages=12,
        max_tool_output_chars=4000,
        max_upload_bytes=1024 * 1024,
        app_host="127.0.0.1",
        app_port=8000,
    )
    app = create_app(cfg=cfg, model_client=EduPulseInProcessClient())
    return TestClient(app)


def test_api_health_chat_memory_and_docs(tmp_path):
    with _make_client(tmp_path) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["fts5"] is True

        # Create conversation & send calculator prompt
        conv = client.post("/api/conversations", json={"title": "Demo"}).json()
        resp = client.post(
            f"/api/conversations/{conv['id']}/messages",
            json={"text": "calculate 19 * 23"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "completed"
        assert "437" in data["answer"]

        # Upload & search doc
        up = client.post(
            "/api/documents",
            files={"file": ("notes.md", b"# Policy\nZero paid APIs.", "text/markdown")},
        )
        assert up.status_code == 200
        doc_id = up.json()["id"]
        sr = client.get("/api/documents/search", params={"q": "Zero paid"}).json()
        assert len(sr["passages"]) == 1
        assert client.delete(f"/api/documents/{doc_id}").status_code == 200

        # Memory CRUD
        mem = client.post("/api/memory", json={"key": "role", "value": "CEO"}).json()
        assert client.get("/api/memory").json()["memories"][0]["id"] == mem["id"]
        assert client.delete(f"/api/memory/{mem['id']}").status_code == 200

        # Delete conversation cascades
        assert client.delete(f"/api/conversations/{conv['id']}").status_code == 200
        assert client.get(f"/api/conversations/{conv['id']}").status_code == 404


def test_per_chat_file_isolation(tmp_path):
    with _make_client(tmp_path) as client:
        c1 = client.post("/api/conversations", json={"title": "Chat A"}).json()["id"]
        c2 = client.post("/api/conversations", json={"title": "Chat B"}).json()["id"]

        # Attach a secret file strictly to Chat A
        up = client.post(
            f"/api/conversations/{c1}/documents",
            files={"file": ("secret_a.txt", b"Project Alpha budget is 42000 dollars.", "text/plain")},
        )
        assert up.status_code == 200
        doc_id = up.json()["id"]

        # Chat A sees its own attachment; Chat B and global library do NOT
        assert len(client.get(f"/api/conversations/{c1}/documents").json()["documents"]) == 1
        assert client.get(f"/api/conversations/{c2}/documents").json()["documents"] == []
        assert client.get("/api/documents").json()["documents"] == []
        assert client.get("/api/documents/search", params={"q": "Alpha 42000"}).json()["passages"] == []

        # Searching inside Chat A finds it
        from app.tools.local_search import get_conversation_passages
        db_path = tmp_path / "data" / "agent.sqlite3"
        hits_a = get_conversation_passages(c1, query="Alpha", db_path=db_path)
        hits_b = get_conversation_passages(c2, query="Alpha", db_path=db_path)
        assert len(hits_a) == 1
        assert "42000" in hits_a[0]["chunk_text"]
        assert hits_b == []

        # Deleting Chat A deletes its private attachment cleanly
        assert client.delete(f"/api/conversations/{c1}").status_code == 200
        assert client.delete(f"/api/documents/{doc_id}").status_code == 404
