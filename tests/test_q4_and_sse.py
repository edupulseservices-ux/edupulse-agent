"""Tests for EduPulse AVX2 Q4 kernels, FastKVCache, and SSE streaming endpoint."""
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.model import Completion
from edupulse_inference.q4_engine import FastKVCache
from edupulse_inference.quantize import pack_q4_blocks
from edupulse_inference.quantized_kernel import QuantizedKernel, load_kernel


def test_avx2_q4_matmul_swiglu_and_dequant():
    if load_kernel(auto_compile=False) is None:
        pytest.skip("Native AVX2 kernel DLL not compiled yet")
    kern = QuantizedKernel()
    rng = np.random.default_rng(77)

    w = rng.normal(0.0, 0.25, size=(128, 256)).astype(np.float32)
    b = rng.normal(0.0, 0.05, size=(128,)).astype(np.float32)
    x_seq = rng.normal(0.0, 1.0, size=(7, 256)).astype(np.float32)

    q4, sc = pack_q4_blocks(w)
    y_ref = (x_seq @ w.T) + b
    y_mm = kern.linear_q4(x_seq, q4, sc, b)
    assert y_mm.shape == (7, 128)
    cos_mm = float(np.sum(y_mm * y_ref) / (np.linalg.norm(y_mm) * np.linalg.norm(y_ref)))
    assert cos_mm > 0.985

    # Single-row matvec matches row 0 of matmul closely
    y_mv = kern.matvec_q4(x_seq[0], q4, sc, 128, 256, b)
    assert np.max(np.abs(y_mv - y_mm[0])) < 1e-4

    # Dequant rows matches original embedding rows
    rows = kern.dequant_rows_q4(q4, sc, [0, 5, 12])
    ref_rows = w[[0, 5, 12]]
    cos_emb = float(np.sum(rows * ref_rows) / (np.linalg.norm(rows) * np.linalg.norm(ref_rows)))
    assert cos_emb > 0.985

    # Fused Q4 SwiGLU matches float32 reference
    wg = rng.normal(0.0, 0.2, size=(96, 128)).astype(np.float32)
    wu = rng.normal(0.0, 0.2, size=(96, 128)).astype(np.float32)
    wd = rng.normal(0.0, 0.2, size=(128, 96)).astype(np.float32)
    x = rng.normal(0.0, 1.0, size=(128,)).astype(np.float32)
    gq, gs = pack_q4_blocks(wg)
    uq, us = pack_q4_blocks(wu)
    dq, ds = pack_q4_blocks(wd)
    out = np.empty(128, dtype=np.float32)
    sg = np.empty(96, dtype=np.float32)
    su = np.empty(96, dtype=np.float32)
    y_sw = kern.swiglu_q4(x, gq, gs, uq, us, dq, ds, out, sg, su)
    g = wg @ x
    g = g / (1.0 + np.exp(-g))
    y_sw_ref = wd @ (g * (wu @ x))
    cos_sw = float(np.dot(y_sw, y_sw_ref) / (np.linalg.norm(y_sw) * np.linalg.norm(y_sw_ref)))
    assert cos_sw > 0.975


def test_fast_kv_cache_matches_concat():
    cache = FastKVCache(n_layers=2, max_seq_len=16, n_kv_heads=2, head_dim=4)
    rng = np.random.default_rng(1)
    k0 = rng.normal(size=(5, 2, 4)).astype(np.float32)
    v0 = rng.normal(size=(5, 2, 4)).astype(np.float32)
    k_out, v_out = cache.update(0, k0, v0)
    assert k_out.shape == (5, 2, 4)
    assert np.allclose(k_out, k0)
    k1 = rng.normal(size=(1, 2, 4)).astype(np.float32)
    v1 = rng.normal(size=(1, 2, 4)).astype(np.float32)
    k_out2, v_out2 = cache.update(0, k1, v1)
    assert k_out2.shape == (6, 2, 4)
    assert np.allclose(k_out2, np.concatenate([k0, k1], axis=0))
    assert np.allclose(v_out2, np.concatenate([v0, v1], axis=0))


class _FakeStreamingEngine:
    mode = "q4_avx2_c"

    def can_stream_direct(self, messages):
        return True

    def chat_stream(self, messages, *, temperature=0.2, stop_event=None):
        for piece in ["Hello ", "from ", "Noodle ", "Q4!"]:
            if stop_event is not None and stop_event.is_set():
                break
            yield piece


class _FakeStreamingClient:
    def __init__(self):
        self.engine = _FakeStreamingEngine()

    async def complete(self, messages, *, temperature=0.2):
        return Completion(text=json.dumps({"type": "final", "text": "fallback"}))

    async def health(self):
        return {"reachable": True, "backend": "edupulse_local", "mode": "q4_avx2_c"}


def test_sse_stream_endpoint_emits_tokens_and_persists(tmp_path: Path):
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
        max_upload_bytes=5_242_880,
        app_host="127.0.0.1",
        app_port=8000,
    )
    app = create_app(cfg=cfg, model_client=_FakeStreamingClient())
    with TestClient(app) as client:
        conv = client.post("/api/conversations", json={"title": "Stream Test"}).json()
        cid = conv["id"]
        with client.stream(
            "POST", f"/api/conversations/{cid}/stream", json={"text": "say hi"}
        ) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            raw = resp.read().decode("utf-8")

        events = []
        for frame in raw.strip().split("\n\n"):
            ev, data = "", ""
            for line in frame.splitlines():
                if line.startswith("event:"):
                    ev = line[6:].strip()
                elif line.startswith("data:"):
                    data = line[5:].strip()
            if ev and data:
                events.append((ev, json.loads(data)))

        tokens = [d["delta"] for e, d in events if e == "token"]
        assert tokens == ["Hello ", "from ", "Noodle ", "Q4!"]
        done_payloads = [d for e, d in events if e == "done"]
        assert len(done_payloads) == 1
        assert done_payloads[0]["answer"] == "Hello from Noodle Q4!"
        assert done_payloads[0]["mode"] == "q4_avx2_c"

        # Verify persisted in SQLite conversation history
        convo = client.get(f"/api/conversations/{cid}").json()
        assert [m["content"] for m in convo["messages"]] == ["say hi", "Hello from Noodle Q4!"]
