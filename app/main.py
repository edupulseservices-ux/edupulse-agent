"""Local-only FastAPI server for EduPulse Agent (bound to 127.0.0.1)."""
from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.config import ROOT, Settings, load_settings
from app.context import assemble_messages
from app.db import backup_data, connect, has_fts5, initialize, next_message_seq
from app.memory import create_memory, delete_memory, list_memories, update_memory
from app.model import LocalModelError, ModelClient, build_model_client
from app.orchestrator import TaskState, _upsert_task, run_agent_turn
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
    delete_conversation_documents,
    delete_document,
    get_conversation_passages,
    ingest_bytes,
    list_documents,
    search_documents,
)
from app.tools.registry import build_tool_registry, describe_tools

FRONTEND_DIR = ROOT / "frontend"


def create_app(
    cfg: Optional[Settings] = None,
    model_client: Optional[ModelClient] = None,
) -> FastAPI:
    active_cfg = cfg or load_settings()
    active_cfg.ensure_dirs()
    client = model_client or build_model_client(active_cfg)
    active_tasks: dict[str, bool] = {}
    active_stop_events: dict[str, threading.Event] = {}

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
            "documents": list_documents(
                conversation_id=conversation_id, db_path=active_cfg.db_path
            ),
        }

    @app.delete("/api/conversations/{conversation_id}")
    async def delete_conversation(conversation_id: str):
        # Delete attached files & FTS5 chunks before cascading conversation row
        delete_conversation_documents(
            conversation_id, db_path=active_cfg.db_path, files_dir=active_cfg.files_dir
        )
        with connect(active_cfg.db_path) as conn:
            cur = conn.execute(
                "DELETE FROM conversations WHERE id = ?", (conversation_id,)
            )
            if cur.rowcount == 0:
                raise HTTPException(status_code=404, detail="Conversation not found")
        return {"deleted": True, "conversation_id": conversation_id}

    @app.get("/api/conversations/{conversation_id}/documents")
    async def api_list_conversation_documents(conversation_id: str):
        return {
            "conversation_id": conversation_id,
            "documents": list_documents(
                conversation_id=conversation_id, db_path=active_cfg.db_path
            ),
        }

    @app.post("/api/conversations/{conversation_id}/documents")
    async def api_upload_conversation_document(
        conversation_id: str, file: UploadFile = File(...)
    ):
        with connect(active_cfg.db_path) as conn:
            exists = conn.execute(
                "SELECT id FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            if exists is None:
                conn.execute(
                    "INSERT INTO conversations (id, title) VALUES (?, ?)",
                    (conversation_id, "New conversation"),
                )
        content = await file.read(active_cfg.max_upload_bytes + 1)
        try:
            doc = ingest_bytes(
                filename=file.filename or "upload.txt",
                content=content,
                content_type=file.content_type or "application/octet-stream",
                conversation_id=conversation_id,
                db_path=active_cfg.db_path,
                files_dir=active_cfg.files_dir,
                max_bytes=active_cfg.max_upload_bytes,
            )
        except DocumentError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return doc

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

    def _sse_event(event: str, payload: dict) -> str:
        return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

    @app.post("/api/conversations/{conversation_id}/stream")
    async def stream_message(conversation_id: str, body: UserMessage):
        """Live token-by-token SSE endpoint with instant cancellation & tool fallback."""
        user_text = body.text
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

        stop_event = threading.Event()
        active_tasks[conversation_id] = False
        active_stop_events[conversation_id] = stop_event

        async def event_gen():
            t0 = time.perf_counter()
            try:
                engine = getattr(client, "engine", None)
                if engine is not None and hasattr(engine, "can_stream_direct"):
                    yield _sse_event("status", {"phase": "retrieving", "mode": getattr(engine, "mode", "")})
                    memories = list_memories(db_path=active_cfg.db_path)
                    passages = []
                    try:
                        chat_attachments = list_documents(
                            conversation_id=conversation_id, db_path=active_cfg.db_path
                        )
                        if chat_attachments:
                            passages = get_conversation_passages(
                                conversation_id, query=user_text, limit=4, db_path=active_cfg.db_path
                            )
                        else:
                            # Only auto-query global library when user references docs/notes
                            # (prevents unrelated PDFs from bloating prompt prefill & polluting answers).
                            lower_q = user_text.lower()
                            if any(
                                kw in lower_q
                                for kw in ("document", "pdf", "note", "notes", "library", "meeting", "according to", "saved")
                            ):
                                passages = search_documents(
                                    user_text,
                                    limit=2,
                                    conversation_id=None,
                                    include_global=False,
                                    db_path=active_cfg.db_path,
                                )
                    except Exception:
                        passages = []

                    registry = build_tool_registry(
                        db_path=active_cfg.db_path,
                        files_dir=active_cfg.files_dir,
                        conversation_id=conversation_id,
                    )
                    messages = assemble_messages(
                        tool_descriptions=describe_tools(registry),
                        history=history,
                        user_text=user_text,
                        memories=memories,
                        retrieved_passages=passages,
                        max_history_messages=active_cfg.max_history_messages,
                        max_context_chars=active_cfg.max_context_chars,
                    )

                    if engine.can_stream_direct(messages):
                        from edupulse_inference.safetensors_engine import clean_latex_to_text

                        task = TaskState(task_id=str(uuid.uuid4()), objective=user_text, current_step=1)
                        _upsert_task(task, conversation_id, db_path=active_cfg.db_path)
                        citations = [
                            {"filename": p.get("filename", ""), "section": p.get("section", "")}
                            for p in passages
                        ]
                        yield _sse_event("status", {
                            "phase": "thinking",
                            "mode": getattr(engine, "mode", ""),
                            "citations": citations,
                        })

                        loop = asyncio.get_running_loop()
                        queue: asyncio.Queue = asyncio.Queue()

                        def worker() -> None:
                            try:
                                for delta in engine.chat_stream(
                                    messages, temperature=0.2, stop_event=stop_event
                                ):
                                    loop.call_soon_threadsafe(queue.put_nowait, ("token", delta))
                                loop.call_soon_threadsafe(queue.put_nowait, ("eof", None))
                            except Exception as exc:
                                loop.call_soon_threadsafe(queue.put_nowait, ("err", str(exc)))

                        t_worker = threading.Thread(target=worker, daemon=True)
                        t_worker.start()

                        chunks: list[str] = []
                        n_chunks = 0
                        t_first: Optional[float] = None
                        while True:
                            kind, payload = await queue.get()
                            if kind == "eof":
                                break
                            if kind == "err":
                                raise RuntimeError(payload)
                            if t_first is None:
                                t_first = time.perf_counter()
                                yield _sse_event("status", {"phase": "generating", "mode": getattr(engine, "mode", "")})
                            chunks.append(payload)
                            n_chunks += 1
                            yield _sse_event("token", {"delta": payload})

                        raw_answer = "".join(chunks).strip()
                        answer = clean_latex_to_text(raw_answer) or ("(stopped)" if stop_event.is_set() else "(no output generated)")
                        status = "cancelled" if stop_event.is_set() else "completed"
                        task.status = status
                        _upsert_task(task, conversation_id, result_text=answer, db_path=active_cfg.db_path)

                        with connect(active_cfg.db_path) as conn:
                            seq1 = next_message_seq(conn, conversation_id)
                            conn.execute(
                                "INSERT INTO messages (id, seq, conversation_id, role, content) VALUES (?, ?, ?, 'user', ?)",
                                (str(uuid.uuid4()), seq1, conversation_id, user_text),
                            )
                            conn.execute(
                                "INSERT INTO messages (id, seq, conversation_id, role, content) VALUES (?, ?, ?, 'assistant', ?)",
                                (str(uuid.uuid4()), seq1 + 1, conversation_id, answer),
                            )
                            conn.execute(
                                "UPDATE conversations SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                                (conversation_id,),
                            )

                        elapsed = time.perf_counter() - t0
                        decode_s = max(0.001, time.perf_counter() - (t_first or t0))
                        yield _sse_event("done", {
                            "conversation_id": conversation_id,
                            "task_id": task.task_id,
                            "status": status,
                            "answer": answer,
                            "steps_used": 1,
                            "tool_calls_used": 0,
                            "tool_events": [],
                            "plan": [],
                            "pending_action": None,
                            "citations": citations,
                            "mode": getattr(engine, "mode", ""),
                            "elapsed_s": round(elapsed, 2),
                            "tokens": n_chunks,
                            "tok_per_s": round(n_chunks / decode_s, 2) if n_chunks else 0.0,
                        })
                        return

                # Fallback for tool commands (calculator/search/save_note) or HTTP backends
                yield _sse_event("status", {"phase": "thinking"})
                res = await _handle_message(conversation_id, user_text)
                res["elapsed_s"] = round(time.perf_counter() - t0, 2)
                yield _sse_event("done", res)
            except Exception as exc:
                yield _sse_event("error", {"error": str(exc)})
            finally:
                stop_event.set()
                active_stop_events.pop(conversation_id, None)
                active_tasks.pop(conversation_id, None)

        return StreamingResponse(
            event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/conversations/{conversation_id}/cancel")
    async def cancel_conversation_run(conversation_id: str):
        active_tasks[conversation_id] = True
        ev = active_stop_events.get(conversation_id)
        if ev is not None:
            ev.set()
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

    # --- Forge Phase 1 API (Section 13.2) ---
    from pydantic import BaseModel, Field
    from app.forge.controller import (
        get_forge_diff,
        get_forge_events,
        get_forge_task,
        list_forge_tasks,
        read_forge_artifact,
        run_forge_build_task,
    )
    from app.forge.state import (
        init_forge_db,
        replay_task_state,
        resolve_forge_approval,
        transition_state,
    )

    init_forge_db(active_cfg.db_path)
    forge_cancels: dict[str, bool] = {}

    class ForgeTaskRequest(BaseModel):
        request: str = Field(min_length=3, max_length=6000)
        title: Optional[str] = Field(default=None, max_length=120)
        max_repair_attempts: int = Field(default=1, ge=0, le=2)

    class ForgeApprovalDecision(BaseModel):
        approval_id: str = Field(min_length=1, max_length=100)
        decision: str = Field(pattern="^(approve|reject)$")
        payload_hash: Optional[str] = Field(default=None, max_length=128)

    @app.get("/v1/tasks")
    async def v1_list_tasks():
        return {"tasks": list_forge_tasks(db_path=active_cfg.db_path)}

    @app.post("/v1/tasks")
    async def v1_create_task(body: ForgeTaskRequest):
        task = await run_forge_build_task(
            request_text=body.request,
            title=body.title,
            model=client,
            max_repair_attempts=body.max_repair_attempts,
            db_path=active_cfg.db_path,
            data_dir=active_cfg.data_dir,
            cancel_check=lambda tid: forge_cancels.get(tid, False),
        )
        return task

    @app.get("/v1/tasks/{task_id}")
    async def v1_get_task(task_id: str):
        task = get_forge_task(task_id, db_path=active_cfg.db_path)
        if task is None:
            raise HTTPException(status_code=404, detail="Forge task not found")
        return task

    @app.get("/v1/tasks/{task_id}/events")
    async def v1_get_task_events(task_id: str):
        task = get_forge_task(task_id, db_path=active_cfg.db_path)
        if task is None:
            raise HTTPException(status_code=404, detail="Forge task not found")
        return {
            "task_id": task_id,
            "events": get_forge_events(task_id, db_path=active_cfg.db_path),
            "replay": replay_task_state(task_id, db_path=active_cfg.db_path),
        }

    @app.post("/v1/tasks/{task_id}/cancel")
    async def v1_cancel_task(task_id: str):
        forge_cancels[task_id] = True
        task = get_forge_task(task_id, db_path=active_cfg.db_path)
        if task is None:
            raise HTTPException(status_code=404, detail="Forge task not found")
        if task["status"] not in ("COMPLETED", "FAILED", "CANCELLED", "BUDGET_EXHAUSTED"):
            transition_state(task_id, "CANCELLED", actor="user", db_path=active_cfg.db_path)
        return {"cancel_requested": True, "task_id": task_id}

    @app.get("/v1/tasks/{task_id}/diff")
    async def v1_get_task_diff(task_id: str):
        try:
            diff_text = get_forge_diff(task_id, db_path=active_cfg.db_path)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"task_id": task_id, "diff": diff_text}

    @app.get("/v1/tasks/{task_id}/artifacts/{artifact_id}")
    async def v1_get_task_artifact(task_id: str, artifact_id: str):
        art = read_forge_artifact(task_id, artifact_id, db_path=active_cfg.db_path)
        if art is None:
            raise HTTPException(status_code=404, detail="Artifact not found")
        return art

    @app.post("/v1/tasks/{task_id}/approvals")
    async def v1_resolve_approval(task_id: str, body: ForgeApprovalDecision):
        try:
            resolved = resolve_forge_approval(
                task_id=task_id,
                approval_id=body.approval_id,
                decision=body.decision,
                expected_payload_hash=body.payload_hash,
                db_path=active_cfg.db_path,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"approval": resolved}

    return app


app = create_app()
