"""Zero-dependency binary weight format readers for EduPulse Inference.

Supports inspecting real open-weights model files directly on disk without
Ollama or any third-party inference daemon:
  - SafeTensors (.safetensors) header & tensor metadata reader
  - GGUF (.gguf) magic/version/KV-count/tensor-count header reader

These readers are the foundation for loading real Llama/Qwen/SmolLM weights
directly into EduPulse Inference.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any


class WeightFormatError(ValueError):
    """Raised when a model file header is invalid or unsupported."""


def read_safetensors_header(path: str | Path) -> dict[str, Any]:
    """Read the JSON tensor index of a .safetensors file (no full file load)."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Model file not found: {target}")

    with target.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise WeightFormatError("File is too small to be a valid SafeTensors file")
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len == 0 or header_len > 100 * 1024 * 1024:
            raise WeightFormatError(f"Suspicious SafeTensors header size: {header_len}")
        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise WeightFormatError("Truncated SafeTensors header")

    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise WeightFormatError(f"Invalid SafeTensors JSON header: {exc}") from exc

    metadata = header.pop("__metadata__", {})
    return {
        "format": "safetensors",
        "path": str(target),
        "tensor_count": len(header),
        "metadata": metadata,
        "tensors": {
            name: {"dtype": info.get("dtype"), "shape": info.get("shape")}
            for name, info in list(header.items())[:50]
        },
        "data_offset_bytes": 8 + header_len,
    }


def read_gguf_header(path: str | Path) -> dict[str, Any]:
    """Read the magic header, version, tensor count, and metadata KV count of a .gguf file."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Model file not found: {target}")

    with target.open("rb") as f:
        head = f.read(24)
        if len(head) < 24:
            raise WeightFormatError("File is too small to be a valid GGUF file")
        magic, version, tensor_count, kv_count = struct.unpack("<4sIQQ", head)
        if magic != b"GGUF":
            raise WeightFormatError(f"Invalid GGUF magic bytes: {magic!r}")
        if version not in (2, 3):
            raise WeightFormatError(f"Unsupported GGUF version: {version}")

    return {
        "format": "gguf",
        "path": str(target),
        "version": version,
        "tensor_count": tensor_count,
        "metadata_kv_count": kv_count,
    }


def inspect_model_file(path: str | Path) -> dict[str, Any]:
    """Detect and inspect a local model checkpoint or weight file."""
    target = Path(path)
    if target.is_dir() and (target / "config.json").is_file() and (target / "weights.npz").is_file():
        cfg = json.loads((target / "config.json").read_text(encoding="utf-8"))
        return {"format": "edupulse_npz", "path": str(target), "config": cfg}
    suffix = target.suffix.lower()
    if suffix == ".safetensors":
        return read_safetensors_header(target)
    if suffix == ".gguf":
        return read_gguf_header(target)
    raise WeightFormatError(f"Unsupported model file format: {target.name}")
