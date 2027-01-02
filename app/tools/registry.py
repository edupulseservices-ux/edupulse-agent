"""Explicit tool registry with strict schemas, timeouts, and permission categories."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from app.schemas import (
    CalculatorArgs,
    ListDocumentsArgs,
    LocalSearchArgs,
    ReadDocumentArgs,
    SaveNoteArgs,
)
from app.tools.calculator import calculator_tool
from app.tools.files import (
    make_list_documents_handler,
    make_read_document_handler,
    make_save_note_handler,
)
from app.tools.local_search import make_local_search_handler


def build_tool_registry(
    *,
    db_path: Optional[Path] = None,
    files_dir: Optional[Path] = None,
    conversation_id: Optional[str] = None,
) -> dict[str, dict[str, Any]]:
    return {
        "calculator": {
            "description": "Evaluate basic arithmetic safely (+, -, *, /, //, %, **, parentheses). No variables or code.",
            "schema": CalculatorArgs,
            "handler": calculator_tool,
            "timeout_seconds": 2.0,
            "permission": "read_only",
            "confirmation_required": False,
        },
        "local_search": {
            "description": "Search this chat's attached documents and the local library using SQLite FTS5 keyword search.",
            "schema": LocalSearchArgs,
            "handler": make_local_search_handler(db_path=db_path, conversation_id=conversation_id),
            "timeout_seconds": 5.0,
            "permission": "read_only",
            "confirmation_required": False,
        },
        "list_documents": {
            "description": "List files attached to this chat and global library documents.",
            "schema": ListDocumentsArgs,
            "handler": make_list_documents_handler(db_path=db_path, conversation_id=conversation_id),
            "timeout_seconds": 3.0,
            "permission": "read_only",
            "confirmation_required": False,
        },
        "read_document": {
            "description": "Read a bounded excerpt of a document by its file_id (isolated to this chat or global library).",
            "schema": ReadDocumentArgs,
            "handler": make_read_document_handler(db_path=db_path, conversation_id=conversation_id),
            "timeout_seconds": 3.0,
            "permission": "read_only",
            "confirmation_required": False,
        },
        "save_note": {
            "description": "Save a new Markdown note into the local document store (requires explicit user confirmation).",
            "schema": SaveNoteArgs,
            "handler": make_save_note_handler(db_path=db_path, files_dir=files_dir),
            "timeout_seconds": 5.0,
            "permission": "write_local",
            "confirmation_required": True,
        },
    }


def describe_tools(registry: dict[str, dict[str, Any]]) -> str:
    lines: list[str] = []
    for name, spec in registry.items():
        schema_props = spec["schema"].model_json_schema().get("properties", {})
        simple_args = {
            k: v.get("type", "any") for k, v in schema_props.items()
        }
        confirm_note = " [requires confirmation]" if spec.get("confirmation_required") else ""
        lines.append(
            f"- {name}{confirm_note}: {spec['description']} "
            f"Arguments: {json.dumps(simple_args)}"
        )
    return "\n".join(lines)
