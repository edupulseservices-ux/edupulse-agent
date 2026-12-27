# EduPulse Agent & EduPulse Inference

Local-first, zero-paid-API agentic AI starter built for **EduPulse Technologies**, implementing the architecture from *Building a Complete Agentic AI with Free Software* (Parts I & II) plus a clean from-scratch **EduPulse Inference** engine starter.

## Project Layout

```text
edupulse-agent/
├── app/
│   ├── main.py              # Local-only FastAPI server (127.0.0.1:8000) + static web UI
│   ├── config.py            # Environment config + strict loopback URL enforcement
│   ├── db.py                # SQLite schema + FTS5 index + online backup API
│   ├── schemas.py           # Strict Pydantic v2 action & API schemas (extra="forbid")
│   ├── policy.py            # Permissions + SHA-256-bound confirmation workflow
│   ├── context.py           # 6-part bounded context builder + untrusted-data tags
│   ├── memory.py            # Explicit user-visible, editable, deletable preferences
│   ├── model.py             # Loopback HTTP client (Ollama/llama.cpp/EduPulse) + in-process adapter
│   ├── orchestrator.py      # Bounded agent loop (steps, tool budget, timeouts, logs)
│   └── tools/
│       ├── registry.py      # Explicit tool registry
│       ├── calculator.py    # Safe AST allowlist calculator (no eval())
│       ├── local_search.py  # UUID file ingestion + SQLite FTS5 search + safe delete
│       └── files.py         # Bounded list/read + confirmation-gated save_note
├── edupulse_inference/
│   ├── tokenizer.py         # From-scratch byte-level BPE tokenizer + chat tokens
│   ├── transformer.py       # Pure NumPy decoder-only Transformer (RMSNorm, RoPE, KV cache, SwiGLU, INT8)
│   ├── engine.py            # Sampling (temp/top-k/top-p), streaming, checkpoint & honest demo mode
│   ├── server.py            # Loopback OpenAI-compatible server (127.0.0.1:11435)
│   ├── train.py             # JSONL license/schema validator, BPE trainer, PyTorch starter
│   ├── sample_sft.jsonl     # Example EduPulse tool-call SFT rows
│   └── TRAINING_ROADMAP.md  # Honest CEO guide on training data, GitHub vs datasets, licenses
├── frontend/
│   └── index.html           # Safe local web UI (textContent only, no raw HTML injection)
├── evals/
│   ├── eval_set.json        # 9-category evaluation suite (Section 15)
│   └── run_evals.py         # Repeatable evaluation runner
├── tests/                   # Offline pytest suite
├── cli.py                   # Terminal chat client
├── requirements.txt
├── .env.example
└── .gitignore
```

## Quick Start (Windows PowerShell)

```powershell
cd C:\Users\Friends\.gemini\antigravity\scratch\edupulse-agent
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

### Option 1: Test the full stack immediately with EduPulse Inference (demo mode)
In `.env`, set `MODEL_BACKEND=edupulse_local` (no network or weights needed to test chat, calculator, FTS5 search, memory, and approvals).

Or run EduPulse Inference as its own loopback server:
```powershell
python -m edupulse_inference.server
```

### Option 2: Connect a real local model via Ollama (recommended for real answers)
Make sure Ollama has a small instruct model pulled locally (check its license before commercial use!), then set in `.env`:
```env
MODEL_BACKEND=http
MODEL_BASE_URL=http://127.0.0.1:11434
MODEL_NAME=<your-installed-model-name>
```

### Start the EduPulse Agent API & Web UI
```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser, or run `python cli.py` for terminal chat.

## Verify Offline

```powershell
pytest -v
python -m evals.run_evals --dry-run
python -m edupulse_inference.train validate --data edupulse_inference/sample_sft.jsonl
```

## Honest Limits & Security Notes

- **Zero-service boundary:** `MODEL_BASE_URL` rejects non-loopback hosts. Keep `APP_HOST=127.0.0.1` unless you add authentication, TLS, and a security review.
- **No live internet:** Without web tools, knowledge stops at the local model's training cutoff and your uploaded files.
- **No shell / arbitrary code execution:** All tools are narrow, schema-validated, timeout-bounded, and logged without secrets.
- **Exact confirmation:** `save_note` pauses until the user approves the exact SHA-256 payload hash.
- **Data & backups:** Everything lives under `./data/` (excluded from Git). Use `POST /api/backup` (or the Backup button) to create a consistent SQLite online backup + file copy. Deleted conversations cascade-delete messages and tool logs (note: historical backup snapshots retain data until rotated/deleted).
- **Training from scratch:** See [TRAINING_ROADMAP.md](edupulse_inference/TRAINING_ROADMAP.md) before downloading data or starting training runs.
