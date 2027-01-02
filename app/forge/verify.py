"""Evidence-based verification ladder for Forge workspace artifacts (Section 9.1).

Strictly distinguishes:
  - pass
  - fail
  - skipped (e.g. optional node binary unavailable)
  - not_run
Never reports a missing check as passing.
"""
from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

SECRET_PATTERNS = [
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
]


def verify_html_content(html: str, path: str = "index.html") -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    lower = html.lower()

    def add(name: str, status: str, detail: str, duration_ms: int = 0) -> None:
        checks.append(
            {
                "name": name,
                "path": path,
                "status": status,
                "exit_code": 0 if status == "pass" else (1 if status == "fail" else None),
                "duration_ms": duration_ms,
                "detail": detail,
            }
        )

    t0 = time.perf_counter()
    has_root = "<html" in lower and "</html>" in lower
    add(
        "html.document_structure",
        "pass" if has_root else "fail",
        "Complete <html>...</html> document present." if has_root else "Missing opening <html> or closing </html> tag (output may be truncated).",
        int((time.perf_counter() - t0) * 1000),
    )

    body_match = re.search(r"<body[^>]*>([\s\S]*?)</body>", html, re.I)
    if body_match:
        stripped = re.sub(r"<script[\s\S]*?</script>", "", body_match.group(1), flags=re.I)
        stripped = re.sub(r"<style[\s\S]*?</style>", "", stripped, flags=re.I)
        visible = re.sub(r"<[^>]+>", " ", stripped).strip()
        ok_body = len(visible) > 0 or "<canvas" in body_match.group(1).lower() or "<svg" in body_match.group(1).lower()
        add(
            "html.non_empty_body",
            "pass" if ok_body else "fail",
            f"Visible body content detected ({len(visible)} chars)." if ok_body else "<body> exists but contains no visible content.",
        )
    else:
        add(
            "html.non_empty_body",
            "fail",
            "Missing complete <body>...</body> — preview would render blank white.",
        )

    # Check paired <style> and <script> tags
    style_open = len(re.findall(r"<style\b", lower))
    style_close = len(re.findall(r"</style\s*>", lower))
    add(
        "html.balanced_style",
        "pass" if style_open == style_close else "fail",
        f"<style> tags balanced ({style_open}/{style_close})."
        if style_open == style_close
        else f"Unclosed <style> tag ({style_open} opened, {style_close} closed).",
    )

    script_open = len(re.findall(r"<script\b", lower))
    script_close = len(re.findall(r"</script\s*>", lower))
    add(
        "html.balanced_script",
        "pass" if script_open == script_close else "fail",
        f"<script> tags balanced ({script_open}/{script_close})."
        if script_open == script_close
        else f"Unclosed <script> tag ({script_open} opened, {script_close} closed).",
    )

    # Validate inline JS syntax via local node if installed (honestly skip otherwise)
    inline_scripts = re.findall(r"<script(?:\s[^>]*)?>([\s\S]*?)</script\s*>", html, re.I)
    if inline_scripts:
        node_bin = shutil.which("node")
        if not node_bin:
            add("js.syntax_check", "skipped", "Local 'node' binary not found; JS syntax check skipped.")
        else:
            t1 = time.perf_counter()
            joined = "\n;\n".join(inline_scripts)
            with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
                tf.write(joined)
                tmp_path = Path(tf.name)
            try:
                proc = subprocess.run(
                    [node_bin, "--check", str(tmp_path)],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                add(
                    "js.syntax_check",
                    "pass" if proc.returncode == 0 else "fail",
                    "Inline JavaScript syntax valid." if proc.returncode == 0 else (proc.stderr or proc.stdout).strip()[:300],
                    int((time.perf_counter() - t1) * 1000),
                )
            except subprocess.TimeoutExpired:
                add("js.syntax_check", "fail", "node --check timed out after 5s.")
            finally:
                tmp_path.unlink(missing_ok=True)
    else:
        add("js.syntax_check", "not_run", "No inline <script> blocks found.")

    return checks


def scan_secrets(text: str, path: str = "workspace") -> dict[str, Any]:
    found = [label for label, pat in SECRET_PATTERNS if pat.search(text)]
    return {
        "name": "security.secret_scan",
        "path": path,
        "status": "fail" if found else "pass",
        "exit_code": 1 if found else 0,
        "duration_ms": 0,
        "detail": f"Potential secrets detected: {', '.join(found)}" if found else "No secret patterns detected.",
    }


def verify_workspace(workspace_root: Path) -> dict[str, Any]:
    """Run all applicable deterministic checks across files in a Forge workspace."""
    all_checks: list[dict[str, Any]] = []
    files = sorted(p for p in workspace_root.rglob("*") if p.is_file())
    if not files:
        return {
            "overall": "failed",
            "passed": 0,
            "failed": 1,
            "skipped": 0,
            "not_run": 0,
            "checks": [
                {
                    "name": "workspace.artifacts_present",
                    "path": ".",
                    "status": "fail",
                    "exit_code": 1,
                    "duration_ms": 0,
                    "detail": "Workspace contains no generated files.",
                }
            ],
        }

    for p in files:
        rel = p.relative_to(workspace_root).as_posix()
        text = p.read_text(encoding="utf-8", errors="replace")
        ext = p.suffix.lower()
        if ext in (".html", ".htm"):
            all_checks.extend(verify_html_content(text, path=rel))
        elif ext == ".py":
            t0 = time.perf_counter()
            try:
                ast.parse(text, filename=rel)
                all_checks.append(
                    {
                        "name": "python.ast_parse",
                        "path": rel,
                        "status": "pass",
                        "exit_code": 0,
                        "duration_ms": int((time.perf_counter() - t0) * 1000),
                        "detail": "Valid Python syntax.",
                    }
                )
            except SyntaxError as exc:
                all_checks.append(
                    {
                        "name": "python.ast_parse",
                        "path": rel,
                        "status": "fail",
                        "exit_code": 1,
                        "duration_ms": int((time.perf_counter() - t0) * 1000),
                        "detail": f"SyntaxError line {exc.lineno}: {exc.msg}",
                    }
                )
        elif ext == ".json":
            try:
                json.loads(text)
                all_checks.append(
                    {
                        "name": "json.parse",
                        "path": rel,
                        "status": "pass",
                        "exit_code": 0,
                        "duration_ms": 0,
                        "detail": "Valid JSON.",
                    }
                )
            except json.JSONDecodeError as exc:
                all_checks.append(
                    {
                        "name": "json.parse",
                        "path": rel,
                        "status": "fail",
                        "exit_code": 1,
                        "duration_ms": 0,
                        "detail": f"JSON error: {exc.msg}",
                    }
                )
        all_checks.append(scan_secrets(text, path=rel))

    passed = sum(1 for c in all_checks if c["status"] == "pass")
    failed = sum(1 for c in all_checks if c["status"] == "fail")
    skipped = sum(1 for c in all_checks if c["status"] == "skipped")
    not_run = sum(1 for c in all_checks if c["status"] == "not_run")
    overall = "passed" if failed == 0 and passed > 0 else "failed"

    return {
        "overall": overall,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "not_run": not_run,
        "checks": all_checks,
    }
