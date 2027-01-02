"""Python ctypes loader & compiler for EduPulse native AVX2 INT8/Q4 C kernel."""
from __future__ import annotations

import ctypes
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Optional

import numpy as np

KERNEL_DIR = Path(__file__).resolve().parent / "kernels"
C_SOURCE = KERNEL_DIR / "edupulse_q8.c"
LIB_NAME = "edupulse_q8.dll" if platform.system() == "Windows" else "libedupulse_q8.so"
LIB_PATH = KERNEL_DIR / LIB_NAME

_CACHED_LIB: Optional[ctypes.CDLL] = None
_CPU_COUNT = os.cpu_count() or 2
# On dual-core HT laptops (<=4 logical CPUs), single-thread AVX2 beats thread-pool wakeups
# and avoids OS scheduler stalls. Larger CPUs (>=6 logical) scale cleanly up to 4 threads.
_DEFAULT_THREADS = 1 if _CPU_COUNT <= 4 else min(_CPU_COUNT // 2, 4)


def compile_kernel(force: bool = False) -> Path:
    """Compile edupulse_q8.c into a native AVX2 shared library using ziglang cc."""
    if LIB_PATH.is_file() and not force:
        if LIB_PATH.stat().st_mtime >= C_SOURCE.stat().st_mtime:
            return LIB_PATH

    if not C_SOURCE.is_file():
        raise FileNotFoundError(f"Kernel C source not found: {C_SOURCE}")

    cmd = [
        sys.executable,
        "-m",
        "ziglang",
        "cc",
        "-O3",
        "-shared",
        "-mavx2",
        "-mfma",
        "-ffast-math",
        "-fno-sanitize=undefined",
        str(C_SOURCE),
        "-o",
        str(LIB_PATH),
    ]
    if platform.system() != "Windows":
        cmd.extend(["-fPIC", "-lm", "-pthread"])

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed to compile EduPulse AVX2 kernel:\n{proc.stderr or proc.stdout}"
        )
    return LIB_PATH


def _bind_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_i8_p = ctypes.POINTER(ctypes.c_int8)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_i32 = ctypes.c_int32

    lib.ep_has_avx2.restype = ctypes.c_int
    lib.ep_has_avx2.argtypes = []

    lib.ep_quantize_row_f32_to_i8.restype = None
    lib.ep_quantize_row_f32_to_i8.argtypes = [c_f32_p, c_i32, c_i8_p, c_f32_p]

    lib.ep_q8_matvec.restype = None
    lib.ep_q8_matvec.argtypes = [
        c_f32_p, c_i8_p, c_f32_p, c_f32_p, c_i32, c_i32, c_i32, c_f32_p
    ]

    lib.ep_q8_matmul.restype = None
    lib.ep_q8_matmul.argtypes = [
        c_f32_p, c_i32, c_i8_p, c_f32_p, c_f32_p, c_i32, c_i32, c_i32, c_f32_p
    ]

    lib.ep_q8_swiglu_matvec.restype = None
    lib.ep_q8_swiglu_matvec.argtypes = [
        c_f32_p,
        c_i8_p, c_f32_p,
        c_i8_p, c_f32_p,
        c_i8_p, c_f32_p,
        c_i32, c_i32, c_i32,
        c_f32_p, c_f32_p, c_f32_p,
    ]

    lib.ep_q4_matvec.restype = None
    lib.ep_q4_matvec.argtypes = [
        c_f32_p, c_u8_p, c_f32_p, c_f32_p, c_i32, c_i32, c_f32_p
    ]

    lib.ep_q4_matvec_mt.restype = None
    lib.ep_q4_matvec_mt.argtypes = [
        c_f32_p, c_u8_p, c_f32_p, c_f32_p, c_i32, c_i32, c_i32, c_f32_p
    ]

    lib.ep_q4_matmul.restype = None
    lib.ep_q4_matmul.argtypes = [
        c_f32_p, c_i32, c_u8_p, c_f32_p, c_f32_p, c_i32, c_i32, c_i32, c_f32_p
    ]

    lib.ep_q4_swiglu_matvec.restype = None
    lib.ep_q4_swiglu_matvec.argtypes = [
        c_f32_p,
        c_u8_p, c_f32_p,
        c_u8_p, c_f32_p,
        c_u8_p, c_f32_p,
        c_i32, c_i32, c_i32,
        c_f32_p, c_f32_p, c_f32_p,
    ]

    lib.ep_q4_dequant_rows.restype = None
    lib.ep_q4_dequant_rows.argtypes = [
        c_u8_p, c_f32_p, ctypes.POINTER(c_i32), c_i32, c_i32, c_f32_p
    ]
    return lib


def load_kernel(*, auto_compile: bool = False) -> Optional[ctypes.CDLL]:
    """Load the native AVX2 kernel DLL if available (returns None cleanly otherwise)."""
    global _CACHED_LIB
    if _CACHED_LIB is not None:
        return _CACHED_LIB

    if not LIB_PATH.is_file():
        if not auto_compile:
            return None
        try:
            compile_kernel()
        except Exception:
            return None

    try:
        lib = ctypes.CDLL(str(LIB_PATH))
        _CACHED_LIB = _bind_signatures(lib)
        return _CACHED_LIB
    except OSError:
        return None


class QuantizedKernel:
    """Ergonomic NumPy wrapper around EduPulse's compiled AVX2 C kernel."""

    def __init__(self, n_threads: Optional[int] = None, auto_compile: bool = False) -> None:
        lib = load_kernel(auto_compile=auto_compile)
        if lib is None:
            raise RuntimeError(
                f"EduPulse AVX2 kernel not built yet ({LIB_PATH}). "
                "Run: python -m edupulse_inference.quantize --build-kernel"
            )
        self.lib = lib
        self.has_avx2 = bool(lib.ep_has_avx2())
        self.n_threads = n_threads or int(os.environ.get("EDUPULSE_THREADS", _DEFAULT_THREADS))

    def matvec_q8(
        self,
        x: np.ndarray,
        w_q: np.ndarray,
        w_scales: np.ndarray,
        bias: Optional[np.ndarray] = None,
        out: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute y = W_q8 @ x + bias in native AVX2."""
        x_c = np.ascontiguousarray(x, dtype=np.float32)
        out_dim, in_dim = w_q.shape
        y = out if out is not None else np.empty(out_dim, dtype=np.float32)
        b_ptr = (
            bias.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if bias is not None
            else ctypes.POINTER(ctypes.c_float)()
        )
        self.lib.ep_q8_matvec(
            x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            w_q.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            w_scales.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b_ptr,
            out_dim,
            in_dim,
            self.n_threads,
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return y

    def linear_q8(
        self,
        x: np.ndarray,
        w_q: np.ndarray,
        w_scales: np.ndarray,
        bias: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute Y[seq, out_dim] = X[seq, in_dim] @ W_q8^T + bias."""
        out_dim, in_dim = w_q.shape
        if x.ndim == 1:
            return self.matvec_q8(x, w_q, w_scales, bias)
        x_c = np.ascontiguousarray(x, dtype=np.float32)
        seq_len = x_c.shape[0]
        if seq_len == 1:
            y = np.empty((1, out_dim), dtype=np.float32)
            self.matvec_q8(x_c[0], w_q, w_scales, bias, out=y[0])
            return y
        y = np.empty((seq_len, out_dim), dtype=np.float32)
        b_ptr = (
            bias.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if bias is not None
            else ctypes.POINTER(ctypes.c_float)()
        )
        self.lib.ep_q8_matmul(
            x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            seq_len,
            w_q.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            w_scales.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b_ptr,
            out_dim,
            in_dim,
            self.n_threads,
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return y

    def swiglu_q8(
        self,
        x: np.ndarray,
        w_gate_q: np.ndarray,
        s_gate: np.ndarray,
        w_up_q: np.ndarray,
        s_up: np.ndarray,
        w_down_q: np.ndarray,
        s_down: np.ndarray,
        out: np.ndarray,
        scratch_gate: np.ndarray,
        scratch_up: np.ndarray,
    ) -> np.ndarray:
        """Fused single-token SwiGLU MLP step in native AVX2."""
        inter_dim, hidden_dim = w_gate_q.shape
        self.lib.ep_q8_swiglu_matvec(
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            w_gate_q.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            s_gate.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            w_up_q.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            s_up.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            w_down_q.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            s_down.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            hidden_dim,
            inter_dim,
            self.n_threads,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            scratch_gate.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            scratch_up.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out

    def matvec_q4(
        self,
        x: np.ndarray,
        w_q4: np.ndarray,
        w_scales: np.ndarray,
        out_dim: int,
        in_dim: int,
        bias: Optional[np.ndarray] = None,
        out: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute y = W_q4 @ x + bias using 4-bit block-quantized weights (AVX2)."""
        x_c = np.ascontiguousarray(x, dtype=np.float32)
        y = out if out is not None else np.empty(out_dim, dtype=np.float32)
        b_ptr = (
            bias.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if bias is not None
            else ctypes.POINTER(ctypes.c_float)()
        )
        self.lib.ep_q4_matvec_mt(
            x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            w_q4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w_scales.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b_ptr,
            out_dim,
            in_dim,
            self.n_threads,
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return y

    def linear_q4(
        self,
        x: np.ndarray,
        w_q4: np.ndarray,
        w_scales: np.ndarray,
        bias: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute Y[seq, out_dim] = X[seq, in_dim] @ W_q4^T + bias (AVX2)."""
        out_dim = w_q4.shape[0]
        in_dim = w_q4.shape[1] * 2
        if x.ndim == 1:
            return self.matvec_q4(x, w_q4, w_scales, out_dim, in_dim, bias)
        x_c = np.ascontiguousarray(x, dtype=np.float32)
        seq_len = x_c.shape[0]
        if seq_len == 1:
            y = np.empty((1, out_dim), dtype=np.float32)
            self.matvec_q4(x_c[0], w_q4, w_scales, out_dim, in_dim, bias, out=y[0])
            return y
        y = np.empty((seq_len, out_dim), dtype=np.float32)
        b_ptr = (
            bias.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if bias is not None
            else ctypes.POINTER(ctypes.c_float)()
        )
        self.lib.ep_q4_matmul(
            x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            seq_len,
            w_q4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w_scales.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b_ptr,
            out_dim,
            in_dim,
            self.n_threads,
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return y

    def swiglu_q4(
        self,
        x: np.ndarray,
        w_gate_q4: np.ndarray,
        s_gate: np.ndarray,
        w_up_q4: np.ndarray,
        s_up: np.ndarray,
        w_down_q4: np.ndarray,
        s_down: np.ndarray,
        out: np.ndarray,
        scratch_gate: np.ndarray,
        scratch_up: np.ndarray,
    ) -> np.ndarray:
        """Fused single-token SwiGLU MLP step in native AVX2 Q4."""
        inter_dim = w_gate_q4.shape[0]
        hidden_dim = w_gate_q4.shape[1] * 2
        self.lib.ep_q4_swiglu_matvec(
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            w_gate_q4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            s_gate.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            w_up_q4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            s_up.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            w_down_q4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            s_down.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            hidden_dim,
            inter_dim,
            self.n_threads,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            scratch_gate.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            scratch_up.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out

    def dequant_rows_q4(
        self,
        w_q4: np.ndarray,
        w_scales: np.ndarray,
        token_ids: list[int],
    ) -> np.ndarray:
        """Dequantize selected Q4 embedding rows into float32 (seq, in_dim)."""
        in_dim = w_q4.shape[1] * 2
        idx = np.ascontiguousarray(token_ids, dtype=np.int32)
        out = np.empty((len(token_ids), in_dim), dtype=np.float32)
        self.lib.ep_q4_dequant_rows(
            w_q4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w_scales.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(token_ids),
            in_dim,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out
