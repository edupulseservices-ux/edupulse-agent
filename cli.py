"""Simple local terminal client for EduPulse Agent (Stage A / CLI workflow)."""
from __future__ import annotations

import asyncio
import uuid

from app.config import load_settings
from app.db import connect, initialize, next_message_seq
from app.model import build_model_client
from app.orchestrator import run_agent_turn


async def main() -> None:
    cfg = load_settings()
    initialize(cfg.db_path)
    model = build_model_client(cfg)
    conversation_id = str(uuid.uuid4())

    with connect(cfg.db_path) as conn:
        conn.execute(
            "INSERT INTO conversations (id, title) VALUES (?, ?)",
            (conversation_id, "CLI session"),
        )

    print("EduPulse Agent CLI (local-only, type 'exit' to quit)")
    print(f"Backend: {cfg.model_backend} | Data dir: {cfg.data_dir}\n")

    history: list[dict[str, str]] = []
    while True:
        try:
            user_text = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if not user_text:
            continue
        if user_text.lower() in ("exit", "quit"):
            break

        turn = await run_agent_turn(
            conversation_id=conversation_id,
            history=history[-cfg.max_history_messages :],
            user_text=user_text,
            model=model,
            db_path=cfg.db_path,
            files_dir=cfg.files_dir,
            max_steps=cfg.max_agent_steps,
            max_tool_calls=cfg.max_tool_calls,
            max_context_chars=cfg.max_context_chars,
        )
        print(f"Agent [{turn.status}]> {turn.answer}\n")
        if turn.tool_events:
            print("  Tools:", ", ".join(f"{e['tool']}={e['status']}" for e in turn.tool_events), "\n")

        with connect(cfg.db_path) as conn:
            seq = next_message_seq(conn, conversation_id)
            conn.execute(
                "INSERT INTO messages (id, seq, conversation_id, role, content) VALUES (?, ?, ?, 'user', ?)",
                (str(uuid.uuid4()), seq, conversation_id, user_text),
            )
            conn.execute(
                "INSERT INTO messages (id, seq, conversation_id, role, content) VALUES (?, ?, ?, 'assistant', ?)",
                (str(uuid.uuid4()), seq + 1, conversation_id, turn.answer),
            )
        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": turn.answer})


if __name__ == "__main__":
    asyncio.run(main())
