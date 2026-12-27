"""Loopback-only OpenAI-compatible server for EduPulse Inference.

Run with:
    python -m edupulse_inference.server
Then point EduPulse Agent's .env at:
    MODEL_BACKEND=http
    MODEL_BASE_URL=http://127.0.0.1:11435
    MODEL_NAME=edupulse-inference-v0
"""
from __future__ import annotations

import os
import time
import uuid

from fastapi import FastAPI
from pydantic import BaseModel, Field

from edupulse_inference.engine import EduPulseInferenceEngine

MODEL_PATH = os.environ.get("EDUPULSE_MODEL_PATH", "").strip()
engine = EduPulseInferenceEngine.from_checkpoint_or_demo(MODEL_PATH or None)

app = FastAPI(title="EduPulse Inference Server", version="0.1.0")


class ChatRequest(BaseModel):
    model: str = "edupulse-inference-v0"
    messages: list[dict[str, str]]
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    stream: bool = False


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "EduPulse Inference",
        "mode": engine.mode,
        "checkpoint_loaded": engine.model is not None,
    }


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": "edupulse-inference-v0",
                "object": "model",
                "owned_by": "EduPulse Technologies",
                "mode": engine.mode,
            }
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(body: ChatRequest):
    reply = engine.chat(body.messages, temperature=body.temperature)
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": reply},
                "finish_reason": "stop",
            }
        ],
        "edupulse_mode": engine.mode,
    }


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("EDUPULSE_INFERENCE_HOST", "127.0.0.1")
    port = int(os.environ.get("EDUPULSE_INFERENCE_PORT", "11435"))
    uvicorn.run(app, host=host, port=port)
