"""Local-only FastAPI server for EduPulse Agent (bound to 127.0.0.1)."""
from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import ROOT, Settings, load_settings
from app.db import backup_data, connect, has_fts5, initialize, next_message_seq
from app.memory import create_memory, delete_memory, list_memories, update_memory
from app.model import LocalModelError, ModelClient, build_model_client
from app.orchestrator import run_agent_turn
from app.policy import get_pending_action, resolve_pending_action
from app.schemas import (
    ActionApprovalRequest,
    ConversationCreate,
    MemoryCreate,
    MemoryUpdate,
    UserMessage,
)
from app.tools.local_search import (
    DocumentError,
    delete_document,
    ingest_bytes,
    list_documents,
    search_documents,
)
from app.tools.registry import build_tool_registry

FRONTEND_DIR = ROOT / "frontend"


def create_app(
    cfg: Optional[Settings] = None,
    model_client: Optional[ModelClient] = None,
) -> FastAPI:
    active_cfg = cfg or load_settings()
    active_cfg.ensure_dirs()
    client = model_client or build_model_client(active_cfg)
    active_tasks: dict[str, bool] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        initialize(active_cfg.db_path)
        yield

    app = FastAPI(
        title="EduPulse Agent",
        description="Local-first agentic AI built by EduPulse Technologies (zero paid APIs).",
        version="0.1.0",
        lifespan=lifespan,
    )

    if FRONTEND_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    async def index():
        index_file = FRONTEND_DIR / "index.html"
        if index_file.is_file():
            return FileResponse(str(index_file))
        return JSONResponse({"service": "EduPulse Agent", "status": "ok"})

    @app.get("/noodle")
    @app.get("/landing")
    async def noodle_landing():
        landing_file = FRONTEND_DIR / "landing.html"
        if landing_file.is_file():
            return FileResponse(str(landing_file))
        return JSONResponse({"service": "Noodle AI", "status": "ok"})

    @app.get("/api/health")
    async def health():
        model_status = {"reachable": False, "backend": active_cfg.model_backend}
        if hasattr(client, "health"):
            model_status = await client.health()
        return {
            "status": "ok",
            "data_dir": str(active_cfg.data_dir),
            "fts5": has_fts5(active_cfg.db_path),
            "model_backend": active_cfg.model_backend,
            "model_name": active_cfg.model_name,
            "model": model_status,
            "budgets": {
                "max_agent_steps": active_cfg.max_agent_steps,
                "max_tool_calls": active_cfg.max_tool_calls,
                "max_context_chars": active_cfg.max_context_chars,
            },
        }

    # --- Conversations ---
    @app.get("/api/conversations")
    async def list_conversations():
        with connect(active_cfg.db_path) as conn:
            rows = conn.execute(
                "SELECT id, title, created_at, updated_at FROM conversations ORDER BY updated_at DESC"
            ).fetchall()
        return {"conversations": [dict(r) for r in rows]}

    @app.post("/api/conversations")
    async def create_conversation(body: ConversationCreate | None = None):
        conv_id = str(uuid.uuid4())
        title = (body.title if body and body.title else "New conversation").strip()
        with connect(active_cfg.db_path) as conn:
            conn.execute(
                "INSERT INTO conversations (id, title) VALUES (?, ?)", (conv_id, title)
            )
            row = conn.execute(
                "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ?",
                (conv_id,),
            ).fetchone()
        return dict(row)

    @app.get("/api/conversations/{conversation_id}")
    async def get_conversation(conversation_id: str):
        with connect(active_cfg.db_path) as conn:
            conv = conn.execute(
                "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
            if conv is None:
                raise HTTPException(status_code=404, detail="Conversation not found")
            messages = conn.execute(
                """
                SELECT id, seq, role, content, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY seq ASC, created_at ASC
                """,
                (conversation_id,),
            ).fetchall()
            tool_runs = conn.execute(
                """
                SELECT id, task_id, tool_name, status, input_json, output_json, duration_ms, created_at
                FROM tool_runs
                WHERE conversation_id = ?
                ORDER BY created_at DESC
                LIMIT 50
                """,
                (conversation_id,),
            ).fetchall()
            pending = conn.execute(
                """
                SELECT id, task_id, tool_name, args_json, payload_sha256, summary, status, created_at
                FROM pending_actions
                WHERE conversation_id = ? AND status = 'pending'
                ORDER BY created_at DESC
                """,
                (conversation_id,),
            ).fetchall()

        pending_items = []
        for p in pending:
            item = dict(p)
            item["arguments"] = json.loads(item["args_json"])
            pending_items.append(item)

        return {
            "conversation": dict(conv),
            "messages": [dict(m) for m in messages],
            "tool_runs": [dict(t) for t in tool_runs],
            "pending_actions": pending_items,
        }

    @app.delete("/api/conversations/{conversation_id}")
    async def delete_conversation(conversation_id: str):
        with connect(active_cfg.db_path) as conn:
            cur = conn.execute(
                "DELETE FROM conversations WHERE id = ?", (conversation_id,)
            )
            if cur.rowcount == 0:
                raise HTTPException(status_code=404, detail="Conversation not found")
        return {"deleted": True, "conversation_id": conversation_id}

    async def _handle_message(conversation_id: str, user_text: str) -> dict:
        with connect(active_cfg.db_path) as conn:
            exists = conn.execute(
                "SELECT id, title FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            if exists is None:
                title = user_text.strip()[:48] or "New conversation"
                conn.execute(
                    "INSERT INTO conversations (id, title) VALUES (?, ?)",
                    (conversation_id, title),
                )
            elif exists["title"] == "New conversation":
                conn.execute(
                    "UPDATE conversations SET title = ? WHERE id = ?",
                    (user_text.strip()[:48] or "New conversation", conversation_id),
                )

            rows = conn.execute(
                """
                SELECT role, content FROM messages
                WHERE conversation_id = ?
                ORDER BY seq DESC, created_at DESC
                LIMIT ?
                """,
                (conversation_id, active_cfg.max_history_messages),
            ).fetchall()
            history = [dict(r) for r in reversed(rows)]

        flag_key = conversation_id
        active_tasks[flag_key] = False
        try:
            turn = await run_agent_turn(
                conversation_id=conversation_id,
                history=history,
                user_text=user_text,
                model=client,
                db_path=active_cfg.db_path,
                files_dir=active_cfg.files_dir,
                max_steps=active_cfg.max_agent_steps,
                max_tool_calls=active_cfg.max_tool_calls,
                max_context_chars=active_cfg.max_context_chars,
                max_history_messages=active_cfg.max_history_messages,
                max_tool_output_chars=active_cfg.max_tool_output_chars,
                cancel_check=lambda: active_tasks.get(flag_key, False),
            )
        except LocalModelError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        finally:
            active_tasks.pop(flag_key, None)

        with connect(active_cfg.db_path) as conn:
            seq1 = next_message_seq(conn, conversation_id)
            conn.execute(
                "INSERT INTO messages (id, seq, conversation_id, role, content) VALUES (?, ?, ?, 'user', ?)",
                (str(uuid.uuid4()), seq1, conversation_id, user_text),
            )
            conn.execute(
                "INSERT INTO messages (id, seq, conversation_id, role, content) VALUES (?, ?, ?, 'assistant', ?)",
                (str(uuid.uuid4()), seq1 + 1, conversation_id, turn.answer),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (conversation_id,),
            )

        return {
            "conversation_id": conversation_id,
            "task_id": turn.task_id,
            "status": turn.status,
            "answer": turn.answer,
            "steps_used": turn.steps_used,
            "tool_calls_used": turn.tool_calls_used,
            "tool_events": turn.tool_events,
            "plan": turn.plan,
            "pending_action": turn.pending_action,
        }

    @app.post("/api/conversations/{conversation_id}/messages")
    async def post_message(conversation_id: str, body: UserMessage):
        return await _handle_message(conversation_id, body.text)

    @app.post("/api/conversations/{conversation_id}/cancel")
    async def cancel_conversation_run(conversation_id: str):
        active_tasks[conversation_id] = True
        return {"cancel_requested": True, "conversation_id": conversation_id}

    # Convenience compatibility endpoint matching Section 28
    @app.post("/chat")
    async def chat_endpoint(body: UserMessage):
        conv_id = body.conversation_id or str(uuid.uuid4())
        return await _handle_message(conv_id, body.text)

    # --- Pending Action Approvals ---
    @app.post("/api/actions/{action_id}/approve")
    async def approve_action(action_id: str, body: ActionApprovalRequest):
        pending = get_pending_action(action_id, db_path=active_cfg.db_path)
        if pending is None:
            raise HTTPException(status_code=404, detail="Pending action not found")
        if pending["status"] != "pending":
            raise HTTPException(status_code=409, detail=f"Action is already {pending['status']}")
        if body.payload_sha256 != pending["payload_sha256"]:
            raise HTTPException(
                status_code=400,
                detail="Payload hash mismatch. Review the exact action before approving.",
            )

        registry = build_tool_registry(
            db_path=active_cfg.db_path, files_dir=active_cfg.files_dir
        )
        spec = registry.get(pending["tool_name"])
        if spec is None:
            raise HTTPException(status_code=400, detail="Registered tool no longer exists")

        validated = spec["schema"].model_validate(pending["arguments"])
        result = await spec["handler"](validated)
        resolved = resolve_pending_action(
            action_id,
            approved=True,
            expected_sha256=body.payload_sha256,
            result=result,
            db_path=active_cfg.db_path,
        )

        # Log the executed confirmation in the conversation history
        with connect(active_cfg.db_path) as conn:
            seq = next_message_seq(conn, pending["conversation_id"])
            conn.execute(
                "INSERT INTO messages (id, seq, conversation_id, role, content) VALUES (?, ?, ?, 'assistant', ?)",
                (
                    str(uuid.uuid4()),
                    seq,
                    pending["conversation_id"],
                    f"Approved action '{pending['tool_name']}' completed successfully.",
                ),
            )
            if pending.get("task_id"):
                conn.execute(
                    "UPDATE tasks SET status = 'completed', updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                    (pending["task_id"],),
                )

        return {"action": resolved, "result": result}

    @app.post("/api/actions/{action_id}/reject")
    async def reject_action(action_id: str):
        try:
            resolved = resolve_pending_action(
                action_id, approved=False, db_path=active_cfg.db_path
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        if resolved.get("task_id"):
            with connect(active_cfg.db_path) as conn:
                conn.execute(
                    "UPDATE tasks SET status = 'cancelled', updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                    (resolved["task_id"],),
                )
        return {"action": resolved}

    # --- Tasks ---
    @app.get("/api/tasks/{task_id}")
    async def get_task(task_id: str):
        with connect(active_cfg.db_path) as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Task not found")
        data = dict(row)
        data["steps"] = json.loads(data.get("steps_json") or "[]")
        return data

    # --- Memory ---
    @app.get("/api/memory")
    async def api_list_memory(include_expired: bool = False):
        return {
            "memories": list_memories(
                include_expired=include_expired, db_path=active_cfg.db_path
            )
        }

    @app.post("/api/memory")
    async def api_create_memory(body: MemoryCreate):
        item = create_memory(
            body.key, body.value, expires_at=body.expires_at, db_path=active_cfg.db_path
        )
        return item

    @app.patch("/api/memory/{memory_id}")
    async def api_update_memory(memory_id: str, body: MemoryUpdate):
        item = update_memory(
            memory_id,
            key=body.key,
            value=body.value,
            expires_at=body.expires_at,
            db_path=active_cfg.db_path,
        )
        if item is None:
            raise HTTPException(status_code=404, detail="Memory item not found")
        return item

    @app.delete("/api/memory/{memory_id}")
    async def api_delete_memory(memory_id: str):
        if not delete_memory(memory_id, db_path=active_cfg.db_path):
            raise HTTPException(status_code=404, detail="Memory item not found")
        return {"deleted": True, "memory_id": memory_id}

    # --- Local Documents ---
    @app.get("/api/documents")
    async def api_list_documents():
        return {"documents": list_documents(db_path=active_cfg.db_path)}

    @app.post("/api/documents")
    async def api_upload_document(file: UploadFile = File(...)):
        content = await file.read(active_cfg.max_upload_bytes + 1)
        try:
            doc = ingest_bytes(
                filename=file.filename or "upload.txt",
                content=content,
                content_type=file.content_type or "application/octet-stream",
                db_path=active_cfg.db_path,
                files_dir=active_cfg.files_dir,
                max_bytes=active_cfg.max_upload_bytes,
            )
        except DocumentError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return doc

    @app.get("/api/documents/search")
    async def api_search_documents(q: str, limit: int = 4):
        return {
            "query": q,
            "passages": search_documents(q, limit=limit, db_path=active_cfg.db_path),
        }

    @app.delete("/api/documents/{file_id}")
    async def api_delete_document(file_id: str):
        if not delete_document(
            file_id, db_path=active_cfg.db_path, files_dir=active_cfg.files_dir
        ):
            raise HTTPException(status_code=404, detail="Document not found")
        return {"deleted": True, "file_id": file_id}

    # --- Backup ---
    @app.post("/api/backup")
    async def api_backup():
        snapshot = backup_data(
            db_path=active_cfg.db_path,
            files_dir=active_cfg.files_dir,
            backups_dir=active_cfg.backups_dir,
        )
        return {"backup_path": str(snapshot)}

    return app


app = create_app()
