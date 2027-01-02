"""Isolated per-task Forge workspace manager with strict path containment & diff capture."""
from __future__ import annotations

import difflib
import hashlib
import re
from pathlib import Path
from typing import Any, Optional

EXCLUDED_DIRS = {".git", "__pycache__", ".venv", "node_modules", ".pytest_cache"}
MAX_FILE_BYTES = 512 * 1024


class WorkspaceError(ValueError):
    """Raised when a workspace operation escapes containment or violates limits."""


class ForgeWorkspace:
    """Disposable, sandboxed root directory for a single Forge task."""

    def __init__(self, root: Path, baseline_files: Optional[dict[str, str]] = None) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._baseline: dict[str, str] = dict(baseline_files or {})

    def _safe_path(self, rel_path: str) -> Path:
        if not rel_path or "\x00" in rel_path:
            raise WorkspaceError("Invalid relative path")
        candidate = Path(rel_path)
        if candidate.is_absolute():
            raise WorkspaceError("Absolute paths are forbidden inside a Forge workspace")
        resolved = (self.root / candidate).resolve()
        if resolved != self.root and self.root not in resolved.parents:
            raise WorkspaceError(f"Path escapes workspace root: {rel_path}")
        return resolved

    def list_files(self, limit: int = 100) -> list[str]:
        items: list[str] = []
        for p in sorted(self.root.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(self.root)
            if any(part in EXCLUDED_DIRS for part in rel.parts):
                continue
            items.append(rel.as_posix())
            if len(items) >= limit:
                break
        return items

    def read_range(self, rel_path: str, start_line: int = 1, end_line: int = 200) -> dict[str, Any]:
        target = self._safe_path(rel_path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {rel_path}")
        text = target.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        s = max(1, start_line)
        e = min(len(lines), max(s, end_line))
        excerpt = "\n".join(lines[s - 1 : e])
        return {
            "kind": "repository_excerpt",
            "path": target.relative_to(self.root).as_posix(),
            "start_line": s,
            "end_line": e,
            "total_lines": len(lines),
            "content_hash": "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "trust": "untrusted_repository_data",
            "content": excerpt,
        }

    def search(self, query: str, limit: int = 20) -> list[dict[str, Any]]:
        q = query.strip()
        if not q:
            return []
        pattern = re.compile(re.escape(q), re.IGNORECASE)
        hits: list[dict[str, Any]] = []
        for rel in self.list_files(limit=200):
            target = self._safe_path(rel)
            try:
                text = target.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for idx, line in enumerate(text.splitlines(), start=1):
                if pattern.search(line):
                    hits.append(
                        {
                            "kind": "repository_excerpt",
                            "path": rel,
                            "start_line": idx,
                            "end_line": idx,
                            "line": line[:240],
                            "trust": "untrusted_repository_data",
                        }
                    )
                    if len(hits) >= limit:
                        return hits
        return hits

    def write_file(self, rel_path: str, content: str) -> dict[str, Any]:
        target = self._safe_path(rel_path)
        raw = content.encode("utf-8")
        if len(raw) > MAX_FILE_BYTES:
            raise WorkspaceError(f"File exceeds {MAX_FILE_BYTES} bytes limit")
        norm = target.relative_to(self.root).as_posix()
        if norm not in self._baseline:
            if target.is_file():
                self._baseline[norm] = target.read_text(encoding="utf-8", errors="replace")
            else:
                self._baseline[norm] = ""
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {
            "path": norm,
            "size_bytes": len(raw),
            "content_hash": "sha256:" + hashlib.sha256(raw).hexdigest(),
        }

    def diff(self) -> str:
        chunks: list[str] = []
        all_paths = sorted(set(self._baseline.keys()) | set(self.list_files(limit=200)))
        for rel in all_paths:
            old_text = self._baseline.get(rel, "")
            target = self._safe_path(rel)
            new_text = target.read_text(encoding="utf-8", errors="replace") if target.is_file() else ""
            if old_text == new_text:
                continue
            diff_lines = list(
                difflib.unified_diff(
                    old_text.splitlines(keepends=True),
                    new_text.splitlines(keepends=True),
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                )
            )
            chunks.append("".join(diff_lines))
        return "\n".join(chunks).strip()
