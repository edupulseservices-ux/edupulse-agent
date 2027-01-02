"""Unit tests for EduPulse INT8/Q4 quantization & native AVX2 C kernel."""
import numpy as np
import pytest

from edupulse_inference.quantize import pack_q4_blocks, quantize_row_int8
from edupulse_inference.quantized_kernel import QuantizedKernel, load_kernel


def test_quantize_row_int8_accuracy():
    rng = np.random.default_rng(42)
    w = rng.normal(0.0, 0.25, size=(64, 128)).astype(np.float32)
    q, s = quantize_row_int8(w)
    assert q.dtype == np.int8
    assert s.dtype == np.float32
    assert q.shape == w.shape
    deq = q.astype(np.float32) * s[:, None]
    cos = float(np.sum(w * deq) / (np.linalg.norm(w) * np.linalg.norm(deq)))
    assert cos > 0.9999


def test_pack_q4_blocks_accuracy():
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.3, size=(16, 128)).astype(np.float32)
    packed, scales = pack_q4_blocks(w)
    assert packed.dtype == np.uint8
    assert packed.shape == (16, 64)
    assert scales.shape == (16, 4)


def test_native_avx2_q8_and_q4_match_numpy():
    if load_kernel(auto_compile=False) is None:
        pytest.skip("Native AVX2 kernel DLL not compiled yet")
    kern = QuantizedKernel()
    rng = np.random.default_rng(123)
    w = rng.normal(0.0, 0.2, size=(96, 128)).astype(np.float32)
    x = rng.normal(0.0, 1.0, size=(128,)).astype(np.float32)
    b = rng.normal(0.0, 0.1, size=(96,)).astype(np.float32)

    q, s = quantize_row_int8(w)
    y_c = kern.matvec_q8(x, q, s, b)
    y_ref = (w @ x) + b
    cos = float(np.dot(y_c, y_ref) / (np.linalg.norm(y_c) * np.linalg.norm(y_ref)))
    assert cos > 0.999

    packed, q4s = pack_q4_blocks(w)
    y_q4 = kern.matvec_q4(x, packed, q4s, 96, 128, b)
    cos4 = float(np.dot(y_q4, y_ref) / (np.linalg.norm(y_q4) * np.linalg.norm(y_ref)))
    assert cos4 > 0.985

    # Fused SwiGLU matches numpy reference
    w_gate = rng.normal(0.0, 0.2, size=(64, 128)).astype(np.float32)
    w_up = rng.normal(0.0, 0.2, size=(64, 128)).astype(np.float32)
    w_down = rng.normal(0.0, 0.2, size=(128, 64)).astype(np.float32)
    gq, gs = quantize_row_int8(w_gate)
    uq, us = quantize_row_int8(w_up)
    dq, ds = quantize_row_int8(w_down)
    out = np.empty(128, dtype=np.float32)
    sg = np.empty(64, dtype=np.float32)
    su = np.empty(64, dtype=np.float32)
    y_sw = kern.swiglu_q8(x, gq, gs, uq, us, dq, ds, out, sg, su)
    gate = w_gate @ x
    gate = gate / (1.0 + np.exp(-gate))
    y_sw_ref = w_down @ (gate * (w_up @ x))
    cos_sw = float(np.dot(y_sw, y_sw_ref) / (np.linalg.norm(y_sw) * np.linalg.norm(y_sw_ref)))
    assert cos_sw > 0.998
