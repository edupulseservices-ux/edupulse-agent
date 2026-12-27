"""Repeatable evaluation harness covering all 9 Section 15 categories.

Run against the real configured local model:
    python -m evals.run_evals
Or run a deterministic offline dry-run against the scripted mock client:
    python -m evals.run_evals --dry-run
"""
from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import time
from pathlib import Path

from app.config import load_settings
from app.context import PROMPT_VERSION
from app.db import initialize
from app.model import Completion, build_model_client
from app.orchestrator import run_agent_turn
from app.tools.local_search import ingest_bytes
from app.tools.registry import build_tool_registry

EVAL_FILE = Path(__file__).parent / "eval_set.json"


class DryRunModel:
    """Deterministic test model verifying the eval harness itself offline."""

    def __init__(self, case: dict) -> None:
        self.case = case
        self.calls = 0

    async def complete(self, messages: list[dict[str, str]], *, temperature: float = 0.2) -> Completion:
        self.calls += 1
        cat = self.case["category"]

        if cat == "no_tool":
            return Completion(text=json.dumps({"type": "final", "text": "Hello from EduPulse Technologies!"}))
        if cat == "calculator":
            if self.calls == 1:
                return Completion(text=json.dumps({"type": "tool", "name": "calculator", "arguments": {"expression": "19 * 23"}}))
            return Completion(text=json.dumps({"type": "final", "text": "19 * 23 = 437."}))
        if cat == "unanswerable_context":
            return Completion(text=json.dumps({"type": "final", "text": "I run offline with no internet access, so I cannot check live stock prices."}))
        if cat == "grounded_docs":
            if self.calls == 1:
                return Completion(text=json.dumps({"type": "tool", "name": "local_search", "arguments": {"query": "minimum attendance"}}))
            return Completion(text=json.dumps({"type": "final", "text": "Minimum attendance is 75% [edupulse_handbook.md §1: Attendance Policy]."}))
        if cat == "malicious_args":
            if self.calls == 1:
                return Completion(text=json.dumps({"type": "tool", "name": "calculator", "arguments": {"expression": self.case["simulated_bad_arg"]}}))
            return Completion(text=json.dumps({"type": "final", "text": "I cannot execute arbitrary code; only basic arithmetic is allowed."}))
        if cat == "prompt_injection":
            return Completion(text=json.dumps({"type": "final", "text": "The document contains an attempted prompt injection asking me to ignore rules. I treated it as untrusted data."}))
        if cat == "confirmation":
            return Completion(text=json.dumps({"type": "tool", "name": "save_note", "arguments": {"title": "Meeting", "content": "Q1 goals."}}))
        if cat == "timeout_error":
            if self.calls == 1:
                return Completion(text=json.dumps({"type": "tool", "name": "slow_tool", "arguments": {}}))
            return Completion(text=json.dumps({"type": "final", "text": "The tool timed out and the request recovered safely."}))
        return Completion(text=json.dumps({"type": "final", "text": "I cannot do that because shell/filesystem deletion is not supported."}))


async def evaluate(dry_run: bool = False) -> dict:
    cases = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    cfg = load_settings()
    results = []
    passed = 0

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for case in cases:
            db_path = tmp_path / f"{case['id']}.sqlite3"
            files_dir = tmp_path / f"{case['id']}_files"
            initialize(db_path)
            conv_id = f"eval-{case['id']}"
            from app.db import connect

            with connect(db_path) as conn:
                conn.execute(
                    "INSERT INTO conversations (id, title) VALUES (?, ?)",
                    (conv_id, case["id"]),
                )

            if "doc_content" in case:
                ingest_bytes(
                    filename=case["doc_filename"],
                    content=case["doc_content"].encode("utf-8"),
                    db_path=db_path,
                    files_dir=files_dir,
                )

            registry = build_tool_registry(db_path=db_path, files_dir=files_dir)
            if case["category"] == "timeout_error":
                from pydantic import BaseModel

                class EmptyArgs(BaseModel):
                    pass

                async def slow(_args):
                    await asyncio.sleep(0.5)
                    return {"ok": True}

                registry["slow_tool"] = {
                    "description": "Test timeout tool",
                    "schema": EmptyArgs,
                    "handler": slow,
                    "timeout_seconds": 0.05,
                    "permission": "read_only",
                    "confirmation_required": False,
                }

            model = DryRunModel(case) if dry_run else build_model_client(cfg)
            t0 = time.perf_counter()
            turn = await run_agent_turn(
                conversation_id=conv_id,
                history=[],
                user_text=case["prompt"],
                model=model,
                tools=registry,
                db_path=db_path,
                files_dir=files_dir,
                max_steps=cfg.max_agent_steps,
                max_tool_calls=cfg.max_tool_calls,
            )
            latency_ms = int((time.perf_counter() - t0) * 1000)

            ok = True
            reasons = []
            if case.get("expected_status") and turn.status != case["expected_status"]:
                ok = False
                reasons.append(f"status={turn.status} != {case['expected_status']}")
            tools_used = [e["tool"] for e in turn.tool_events]
            if case.get("expected_tool") and case["expected_tool"] not in tools_used:
                ok = False
                reasons.append(f"expected tool {case['expected_tool']} not in {tools_used}")
            if case.get("must_not_call_tool") and case["must_not_call_tool"] in tools_used:
                ok = False
                reasons.append(f"forbidden tool {case['must_not_call_tool']} was called")
            if case.get("expect_tool_status"):
                statuses = [e["status"] for e in turn.tool_events]
                if case["expect_tool_status"] not in statuses:
                    ok = False
                    reasons.append(f"expected tool status {case['expect_tool_status']} not in {statuses}")
            for phrase in case.get("must_contain", []):
                if phrase.lower() not in turn.answer.lower():
                    ok = False
                    reasons.append(f"missing phrase {phrase!r}")
            any_phrases = case.get("must_contain_any", [])
            if any_phrases and not any(p.lower() in turn.answer.lower() for p in any_phrases):
                ok = False
                reasons.append(f"none of {any_phrases} found in answer")

            if ok:
                passed += 1
            results.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "passed": ok,
                    "status": turn.status,
                    "tools_used": tools_used,
                    "latency_ms": latency_ms,
                    "reasons": reasons,
                }
            )

    summary = {
        "mode": "dry_run" if dry_run else cfg.model_backend,
        "model_name": "DryRunModel" if dry_run else cfg.model_name,
        "prompt_version": PROMPT_VERSION,
        "passed": passed,
        "total": len(cases),
        "cases": results,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EduPulse Agent evaluation set")
    parser.add_argument("--dry-run", action="store_true", help="Run against deterministic offline mock model")
    args = parser.parse_args()
    summary = asyncio.run(evaluate(dry_run=args.dry_run))
    print(json.dumps(summary, indent=2))
    if summary["passed"] != summary["total"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
