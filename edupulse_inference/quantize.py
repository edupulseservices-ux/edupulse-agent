"""EduPulse Quantizer (.epq format) — converts HF SafeTensors to compact Q8/Q4 weights.

Binary format EPQ1:
  - 4 bytes magic: b"EPQ1"
  - 8 bytes little-endian uint64: JSON header length
  - N bytes UTF-8 JSON index: {name: {dtype, shape, offset, nbytes}}
  - Raw contiguous aligned tensor payloads (int8 weights + float32 row scales + float32 norms/biases)

Usage:
  python -m edupulse_inference.quantize --build-kernel
  python -m edupulse_inference.quantize --model ./models/Qwen2.5-0.5B-Instruct
"""
from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

from edupulse_inference.quantized_kernel import compile_kernel
from edupulse_inference.safetensors_engine import _decode_tensor

EPQ_MAGIC = b"EPQ1"
EPQ4_MAGIC = b"EPQ4"


def quantize_row_int8(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row symmetric INT8 quantization: W[out, in] -> (q: int8[out, in], scales: f32[out])."""
    wf = np.ascontiguousarray(w, dtype=np.float32)
    max_abs = np.max(np.abs(wf), axis=1)
    scales = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
    inv = np.where(max_abs > 0.0, 127.0 / max_abs, 0.0).astype(np.float32)
    q = np.clip(np.rint(wf * inv[:, None]), -127, 127).astype(np.int8)
    return np.ascontiguousarray(q), np.ascontiguousarray(scales)


def pack_q4_blocks(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Block-32 symmetric 4-bit quantization: W[out, in] -> (packed uint8, f32 scales)."""
    out_dim, in_dim = w.shape
    if in_dim % 32 != 0:
        raise ValueError(f"Q4 packing requires in_dim divisible by 32 (got {in_dim})")
    n_blocks = in_dim // 32
    wb = np.ascontiguousarray(w, dtype=np.float32).reshape(out_dim, n_blocks, 32)
    max_abs = np.max(np.abs(wb), axis=2)
    scales = np.where(max_abs > 0.0, max_abs / 7.0, 1.0).astype(np.float32)
    inv = np.where(max_abs > 0.0, 7.0 / max_abs, 0.0).astype(np.float32)
    q = np.clip(np.rint(wb * inv[:, :, None]), -8, 7).astype(np.int32) + 8
    lo = q[:, :, :16].astype(np.uint8)
    hi = (q[:, :, 16:].astype(np.uint8)) << 4
    packed = (lo | hi).reshape(out_dim, n_blocks * 16)
    return np.ascontiguousarray(packed), np.ascontiguousarray(scales)


def quantize_safetensors_to_epq(model_dir: str | Path, out_name: str = "model_q8.epq") -> Path:
    """Stream-quantize model.safetensors into compact Q8 .epq format."""
    mdir = Path(model_dir)
    src = mdir / "model.safetensors"
    if not src.is_file():
        raise FileNotFoundError(f"Missing {src}")
    dst = mdir / out_name

    t0 = time.perf_counter()
    entries: dict[str, dict[str, Any]] = {}
    blobs: list[bytes] = []
    offset = 0

    def add_array(name: str, arr: np.ndarray, dtype_tag: str) -> None:
        nonlocal offset
        c_arr = np.ascontiguousarray(arr)
        raw = c_arr.tobytes()
        entries[name] = {
            "dtype": dtype_tag,
            "shape": list(c_arr.shape),
            "offset": offset,
            "nbytes": len(raw),
        }
        blobs.append(raw)
        offset += len(raw)

    # Stream one tensor at a time from model.safetensors so peak RAM stays tiny
    with src.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_start = 8 + header_len

        for name, meta in header.items():
            if name == "__metadata__":
                continue
            start, end = meta["data_offsets"]
            f.seek(data_start + start)
            raw = f.read(end - start)
            arr = _decode_tensor(raw, meta["dtype"], meta["shape"])

            # Quantize all 2D linear/embedding matrices to symmetric per-row INT8
            if arr.ndim == 2 and name.endswith(".weight"):
                q, scales = quantize_row_int8(arr)
                add_array(name + ".q8", q, "I8")
                add_array(name + ".s", scales, "F32")
            else:
                add_array(name, arr.astype(np.float32), "F32")

    header_bytes = json.dumps(entries, separators=(",", ":")).encode("utf-8")
    tmp = dst.with_suffix(".epq.tmp")
    with tmp.open("wb") as out_f:
        out_f.write(EPQ_MAGIC)
        out_f.write(struct.pack("<Q", len(header_bytes)))
        out_f.write(header_bytes)
        for b in blobs:
            out_f.write(b)
    tmp.replace(dst)

    dt = time.perf_counter() - t0
    print(f"Quantized {src.name} -> {dst.name} ({dst.stat().st_size / (1024**2):.1f} MB) in {dt:.1f}s")
    return dst


def quantize_safetensors_to_epq4(model_dir: str | Path, out_name: str = "model_q4.epq") -> Path:
    """Stream-quantize model.safetensors into compact block-32 Q4 .epq format (~280 MB for 0.5B).

    Supports single-file model.safetensors OR sharded model-00001-of-*.safetensors!
    """
    mdir = Path(model_dir)
    single = mdir / "model.safetensors"
    if single.is_file():
        shards = [single]
    else:
        shards = sorted(mdir.glob("model-*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No SafeTensors files found in {mdir}")
    dst = mdir / out_name

    t0 = time.perf_counter()
    entries: dict[str, dict[str, Any]] = {}
    blobs: list[bytes] = []
    offset = 0

    def add_array(name: str, arr: np.ndarray, dtype_tag: str) -> None:
        nonlocal offset
        c_arr = np.ascontiguousarray(arr)
        raw = c_arr.tobytes()
        entries[name] = {
            "dtype": dtype_tag,
            "shape": list(c_arr.shape),
            "offset": offset,
            "nbytes": len(raw),
        }
        blobs.append(raw)
        offset += len(raw)

    for shard in shards:
        with shard.open("rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_len).decode("utf-8"))
            data_start = 8 + header_len
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                start, end = meta["data_offsets"]
                f.seek(data_start + start)
                raw = f.read(end - start)
                arr = _decode_tensor(raw, meta["dtype"], meta["shape"])
                if arr.ndim == 2 and name.endswith(".weight") and arr.shape[1] % 32 == 0:
                    q4, scales = pack_q4_blocks(arr)
                    add_array(name + ".q4", q4, "U8")
                    add_array(name + ".s", scales, "F32")
                else:
                    add_array(name, arr.astype(np.float32), "F32")

    header_bytes = json.dumps(entries, separators=(",", ":")).encode("utf-8")
    tmp = dst.with_suffix(".epq.tmp")
    with tmp.open("wb") as out_f:
        out_f.write(EPQ4_MAGIC)
        out_f.write(struct.pack("<Q", len(header_bytes)))
        out_f.write(header_bytes)
        for b in blobs:
            out_f.write(b)
    tmp.replace(dst)

    dt = time.perf_counter() - t0
    print(f"Quantized Q4 -> {dst.name} ({dst.stat().st_size / (1024**2):.1f} MB) in {dt:.1f}s")
    return dst


def load_epq_tensors(path: str | Path) -> dict[str, np.ndarray]:
    """Load an EPQ1 (Q8) or EPQ4 (Q4) quantized model file into zero-copy NumPy arrays."""
    target = Path(path)
    buf = np.fromfile(str(target), dtype=np.uint8)
    if buf.size < 12 or bytes(buf[:4].tobytes()) not in (EPQ_MAGIC, EPQ4_MAGIC):
        raise ValueError(f"Invalid EPQ file magic: {target}")
    header_len = int(struct.unpack("<Q", buf[4:12].tobytes())[0])
    header_end = 12 + header_len
    index = json.loads(buf[12:header_end].tobytes().decode("utf-8"))
    payload = buf[header_end:]

    tensors: dict[str, np.ndarray] = {}
    for name, meta in index.items():
        s = int(meta["offset"])
        e = s + int(meta["nbytes"])
        tag = meta["dtype"]
        dt = np.int8 if tag == "I8" else (np.uint8 if tag == "U8" else np.float32)
        arr = np.frombuffer(payload[s:e], dtype=dt).reshape(meta["shape"])
        tensors[name] = arr
    return tensors


def main() -> None:
    parser = argparse.ArgumentParser(description="EduPulse Q8/Q4 quantizer & native AVX2 kernel builder")
    parser.add_argument("--build-kernel", action="store_true", help="Compile edupulse_q8.c to native DLL/SO")
    parser.add_argument("--force", action="store_true", help="Force recompile native kernel")
    parser.add_argument("--model", type=str, default="", help="Model directory containing SafeTensors")
    parser.add_argument("--q4", action="store_true", help="Quantize to compact block-32 Q4 (EPQ4) instead of Q8")
    args = parser.parse_args()

    if args.build_kernel:
        out = compile_kernel(force=args.force)
        print(f"Built native AVX2 kernel: {out}")
    if args.model:
        if args.q4:
            quantize_safetensors_to_epq4(args.model)
        else:
            quantize_safetensors_to_epq(args.model)


if __name__ == "__main__":
    main()
