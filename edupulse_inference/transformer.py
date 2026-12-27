"""Decoder-only Transformer built from scratch in pure NumPy.

Architecture matches modern open-weight SLMs (Llama/Qwen family style):
  - RMSNorm
  - Rotary Positional Embeddings (RoPE)
  - Causal Multi-Head Self-Attention with KV Cache
  - SwiGLU MLP
  - Optional INT8 symmetric weight quantization helper
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class TransformerConfig:
    vocab_size: int = 512
    dim: int = 128
    n_layers: int = 2
    n_heads: int = 4
    hidden_dim: int = 384
    max_seq_len: int = 256
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0

    @property
    def head_dim(self) -> int:
        if self.dim % self.n_heads != 0:
            raise ValueError("dim must be divisible by n_heads")
        return self.dim // self.n_heads


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    variance = np.mean(x * x, axis=-1, keepdims=True)
    return x * (1.0 / np.sqrt(variance + eps)) * weight


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def build_rope_cache(max_seq_len: int, head_dim: int, theta: float = 10000.0) -> tuple[np.ndarray, np.ndarray]:
    freqs = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    positions = np.arange(max_seq_len, dtype=np.float32)
    angles = np.outer(positions, freqs)
    return np.cos(angles), np.sin(angles)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Apply rotary embeddings to tensor of shape (seq, n_heads, head_dim)."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    c = cos[:, None, :]
    s = sin[:, None, :]
    out = np.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out


def quantize_int8_symmetric(w: np.ndarray) -> tuple[np.ndarray, float]:
    """Simple symmetric INT8 quantization for inspecting model compression."""
    max_abs = float(np.max(np.abs(w)))
    scale = max_abs / 127.0 if max_abs > 0 else 1.0
    q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    return q, scale


def dequantize_int8_symmetric(q: np.ndarray, scale: float) -> np.ndarray:
    return q.astype(np.float32) * np.float32(scale)


class KVCache:
    """Stores past Key/Value tensors per layer for fast autoregressive decoding."""

    def __init__(self, n_layers: int) -> None:
        self.keys: list[Optional[np.ndarray]] = [None] * n_layers
        self.values: list[Optional[np.ndarray]] = [None] * n_layers

    def reset(self) -> None:
        for i in range(len(self.keys)):
            self.keys[i] = None
            self.values[i] = None

    def update(self, layer_idx: int, k: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.keys[layer_idx] is None:
            self.keys[layer_idx] = k
            self.values[layer_idx] = v
        else:
            self.keys[layer_idx] = np.concatenate([self.keys[layer_idx], k], axis=0)
            self.values[layer_idx] = np.concatenate([self.values[layer_idx], v], axis=0)
        return self.keys[layer_idx], self.values[layer_idx]


class EduPulseTransformer:
    """Lightweight decoder-only Transformer inference model in pure NumPy."""

    def __init__(self, config: TransformerConfig, weights: dict[str, np.ndarray]) -> None:
        self.config = config
        self.weights = weights
        self.cos, self.sin = build_rope_cache(
            config.max_seq_len, config.head_dim, config.rope_theta
        )

    @classmethod
    def random_init(cls, config: TransformerConfig, seed: int = 42) -> "EduPulseTransformer":
        """Create an untrained randomly initialized model for architecture testing."""
        rng = np.random.default_rng(seed)
        scale = 0.02
        w: dict[str, np.ndarray] = {
            "tok_emb": (rng.standard_normal((config.vocab_size, config.dim)) * scale).astype(np.float32),
            "norm_f": np.ones(config.dim, dtype=np.float32),
            "lm_head": (rng.standard_normal((config.dim, config.vocab_size)) * scale).astype(np.float32),
        }
        for i in range(config.n_layers):
            p = f"layer.{i}."
            w[p + "attn_norm"] = np.ones(config.dim, dtype=np.float32)
            w[p + "wq"] = (rng.standard_normal((config.dim, config.dim)) * scale).astype(np.float32)
            w[p + "wk"] = (rng.standard_normal((config.dim, config.dim)) * scale).astype(np.float32)
            w[p + "wv"] = (rng.standard_normal((config.dim, config.dim)) * scale).astype(np.float32)
            w[p + "wo"] = (rng.standard_normal((config.dim, config.dim)) * scale).astype(np.float32)
            w[p + "ffn_norm"] = np.ones(config.dim, dtype=np.float32)
            w[p + "w_gate"] = (rng.standard_normal((config.dim, config.hidden_dim)) * scale).astype(np.float32)
            w[p + "w_up"] = (rng.standard_normal((config.dim, config.hidden_dim)) * scale).astype(np.float32)
            w[p + "w_down"] = (rng.standard_normal((config.hidden_dim, config.dim)) * scale).astype(np.float32)
        return cls(config, w)

    def parameter_count(self) -> int:
        return int(sum(arr.size for arr in self.weights.values()))

    def forward(
        self,
        token_ids: list[int],
        *,
        start_pos: int = 0,
        kv_cache: Optional[KVCache] = None,
    ) -> np.ndarray:
        """Run one forward pass and return logits for the final token position."""
        cfg = self.config
        if not token_ids:
            raise ValueError("token_ids cannot be empty")
        seq_len = len(token_ids)
        if start_pos + seq_len > cfg.max_seq_len:
            raise ValueError(
                f"Sequence exceeds max_seq_len ({start_pos + seq_len} > {cfg.max_seq_len})"
            )

        ids = np.array(token_ids, dtype=np.int64) % cfg.vocab_size
        x = self.weights["tok_emb"][ids]  # (seq, dim)
        cos = self.cos[start_pos : start_pos + seq_len]
        sin = self.sin[start_pos : start_pos + seq_len]
        inv_sqrt_d = np.float32(1.0 / np.sqrt(cfg.head_dim))

        for i in range(cfg.n_layers):
            p = f"layer.{i}."
            h = rms_norm(x, self.weights[p + "attn_norm"], cfg.rms_norm_eps)

            q = (h @ self.weights[p + "wq"]).reshape(seq_len, cfg.n_heads, cfg.head_dim)
            k = (h @ self.weights[p + "wk"]).reshape(seq_len, cfg.n_heads, cfg.head_dim)
            v = (h @ self.weights[p + "wv"]).reshape(seq_len, cfg.n_heads, cfg.head_dim)

            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

            if kv_cache is not None:
                k, v = kv_cache.update(i, k, v)

            total_k = k.shape[0]
            # Transpose to (n_heads, seq, head_dim)
            qh = np.transpose(q, (1, 0, 2))
            kh = np.transpose(k, (1, 0, 2))
            vh = np.transpose(v, (1, 0, 2))

            scores = np.matmul(qh, np.transpose(kh, (0, 2, 1))) * inv_sqrt_d

            # Causal mask for positions [start_pos .. start_pos+seq_len-1] vs [0 .. total_k-1]
            if seq_len > 1:
                q_pos = np.arange(start_pos, start_pos + seq_len)[:, None]
                k_pos = np.arange(total_k)[None, :]
                mask = k_pos > q_pos
                scores = np.where(mask[None, :, :], -1e9, scores)

            attn = softmax(scores, axis=-1)
            out = np.matmul(attn, vh)  # (n_heads, seq, head_dim)
            out = np.transpose(out, (1, 0, 2)).reshape(seq_len, cfg.dim)
            x = x + (out @ self.weights[p + "wo"])

            # SwiGLU feed-forward block
            hn = rms_norm(x, self.weights[p + "ffn_norm"], cfg.rms_norm_eps)
            gate = silu(hn @ self.weights[p + "w_gate"])
            up = hn @ self.weights[p + "w_up"]
            x = x + ((gate * up) @ self.weights[p + "w_down"])

        x = rms_norm(x, self.weights["norm_f"], cfg.rms_norm_eps)
        logits = x[-1] @ self.weights["lm_head"]
        return logits

    def save(self, directory: str | Path) -> None:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(asdict(self.config), indent=2), encoding="utf-8")
        np.savez(str(out / "weights.npz"), **self.weights)

    @classmethod
    def load(cls, directory: str | Path) -> "EduPulseTransformer":
        src = Path(directory)
        cfg = TransformerConfig(**json.loads((src / "config.json").read_text(encoding="utf-8")))
        data = np.load(str(src / "weights.npz"))
        weights = {k: data[k].astype(np.float32) for k in data.files}
        return cls(cfg, weights)
