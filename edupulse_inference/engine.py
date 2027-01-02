"""EduPulse Inference runtime: sampling, KV-cache generation, and honest fallback."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

from edupulse_inference.tokenizer import EduPulseTokenizer
from edupulse_inference.transformer import EduPulseTransformer, KVCache, TransformerConfig, softmax


def sample_next_token(
    logits: np.ndarray,
    *,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    rng: Optional[np.random.Generator] = None,
) -> int:
    """Sample one token ID with temperature, top-k, and nucleus (top-p) filtering."""
    if temperature <= 0.0:
        return int(np.argmax(logits))

    scaled = logits.astype(np.float64) / float(temperature)
    if 0 < top_k < scaled.size:
        threshold = np.partition(scaled, -top_k)[-top_k]
        scaled = np.where(scaled >= threshold, scaled, -1e18)

    probs = softmax(scaled)
    if 0.0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        sorted_probs = probs[order]
        cumulative = np.cumsum(sorted_probs)
        cutoff = np.searchsorted(cumulative, top_p) + 1
        keep_idx = order[:cutoff]
        mask = np.zeros_like(probs, dtype=bool)
        mask[keep_idx] = True
        probs = np.where(mask, probs, 0.0)
        total = probs.sum()
        if total > 0:
            probs = probs / total
        else:
            return int(np.argmax(logits))

    generator = rng or np.random.default_rng()
    return int(generator.choice(probs.size, p=probs))


class EduPulseInferenceEngine:
    """Runs either real trained EduPulse weights or an honest local test mode."""

    def __init__(
        self,
        *,
        mode: str,
        model: Optional[EduPulseTransformer] = None,
        tokenizer: Optional[EduPulseTokenizer] = None,
        hf_engine: Optional[object] = None,
    ) -> None:
        self.mode = mode  # "safetensors_numpy", "checkpoint", or "demo_untrained_router"
        self.model = model
        self.tokenizer = tokenizer
        self.hf_engine = hf_engine

    @classmethod
    def from_checkpoint_or_demo(cls, model_dir: Optional[str | Path] = None) -> "EduPulseInferenceEngine":
        if model_dir:
            path = Path(model_dir)
            if not path.is_absolute():
                path = Path(__file__).resolve().parents[1] / path
            prefer_quant = os.environ.get("EDUPULSE_QUANT", "q4").strip().lower()
            has_meta = (path / "config.json").is_file() and (path / "tokenizer.json").is_file()
            if has_meta:
                from edupulse_inference.quantized_kernel import load_kernel

                if load_kernel(auto_compile=False) is not None:
                    # Prefer ultra-compact Q4 AVX2 (~280 MB for 0.5B, ~900 MB for 1.5B) unless EDUPULSE_QUANT=q8
                    if prefer_quant != "q8" and (path / "model_q4.epq").is_file():
                        from edupulse_inference.q4_engine import EduPulseQ4Engine

                        q4_engine = EduPulseQ4Engine(path)
                        return cls(mode=q4_engine.mode, hf_engine=q4_engine)
                    if (path / "model_q8.epq").is_file():
                        from edupulse_inference.q8_engine import EduPulseQ8Engine

                        q8_engine = EduPulseQ8Engine(path)
                        return cls(mode=q8_engine.mode, hf_engine=q8_engine)
            if (path / "model.safetensors").is_file() and (path / "config.json").is_file() and (path / "tokenizer.json").is_file():
                from edupulse_inference.safetensors_engine import EduPulseSafeTensorsEngine

                hf_engine = EduPulseSafeTensorsEngine(path)
                return cls(mode="safetensors_numpy", hf_engine=hf_engine)
            if (path / "config.json").is_file() and (path / "weights.npz").is_file():
                model = EduPulseTransformer.load(path)
                tok_path = path / "tokenizer.json"
                tokenizer = EduPulseTokenizer.load(tok_path) if tok_path.is_file() else EduPulseTokenizer()
                return cls(mode="checkpoint", model=model, tokenizer=tokenizer)
        return cls(mode="demo_untrained_router")

    @classmethod
    def create_tiny_test_engine(cls, seed: int = 42) -> "EduPulseInferenceEngine":
        tok = EduPulseTokenizer()
        cfg = TransformerConfig(
            vocab_size=tok.vocab_size,
            dim=64,
            n_layers=2,
            n_heads=4,
            hidden_dim=128,
            max_seq_len=128,
        )
        model = EduPulseTransformer.random_init(cfg, seed=seed)
        return cls(mode="checkpoint", model=model, tokenizer=tok)

    def generate_stream(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        seed: Optional[int] = None,
    ) -> Iterator[str]:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("No trained checkpoint loaded for raw token generation.")
        rng = np.random.default_rng(seed)
        token_ids = self.tokenizer.encode(prompt, add_bos=False)
        max_prompt = max(1, self.model.config.max_seq_len - max_new_tokens - 1)
        token_ids = token_ids[-max_prompt:]

        cache = KVCache(self.model.config.n_layers)
        logits = self.model.forward(token_ids, start_pos=0, kv_cache=cache)
        pos = len(token_ids)

        for _ in range(max_new_tokens):
            if pos >= self.model.config.max_seq_len:
                break
            next_id = sample_next_token(
                logits, temperature=temperature, top_k=top_k, top_p=top_p, rng=rng
            )
            if next_id in (self.tokenizer.eos_id, self.tokenizer.end_id):
                break
            yield self.tokenizer.decode([next_id], skip_special=True)
            logits = self.model.forward([next_id], start_pos=pos, kv_cache=cache)
            pos += 1

    def generate(self, prompt: str, **kwargs) -> str:
        return "".join(self.generate_stream(prompt, **kwargs))

    def _route_explicit_tool(self, last_user: str) -> Optional[str]:
        """Return JSON tool/final action string for deterministic commands, else None."""
        if last_user.startswith("Tool result"):
            snippet = last_user.split(":", 1)[1].strip() if ":" in last_user else last_user
            return json.dumps({"type": "final", "text": f"Tool result:\n{snippet[:1500]}"})

        lower = last_user.lower()
        calc_match = re.search(
            r"(?:calculate|compute|what\s+is|solve|math)\s*[:=]?\s*([0-9+\-*/().%\s]+)",
            last_user,
            re.I,
        )
        if calc_match:
            expr = calc_match.group(1).strip().rstrip("?.!")
            if expr and any(op in expr for op in "+-*/%"):
                return json.dumps({"type": "tool", "name": "calculator", "arguments": {"expression": expr}})

        if lower.startswith(("search ", "find ")):
            query = last_user.split(" ", 1)[1].strip()
            return json.dumps({"type": "tool", "name": "local_search", "arguments": {"query": query, "limit": 4}})

        if lower in ("list docs", "list documents", "show documents", "show docs"):
            return json.dumps({"type": "tool", "name": "list_documents", "arguments": {}})

        note_match = re.match(r"save\s+note\s+([^:]+):\s*(.+)", last_user, re.I | re.S)
        if note_match:
            return json.dumps(
                {
                    "type": "tool",
                    "name": "save_note",
                    "arguments": {
                        "title": note_match.group(1).strip()[:100],
                        "content": note_match.group(2).strip()[:3000],
                    },
                }
            )
        return None

    def can_stream_direct(self, messages: list[dict[str, str]]) -> bool:
        """True when this request goes straight to our neural streaming engine."""
        if self.mode not in ("safetensors_numpy", "q8_avx2_c", "q8_c", "q4_avx2_c", "q4_c"):
            return False
        if self.hf_engine is None or not hasattr(self.hf_engine, "chat_stream"):
            return False
        last_user = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                last_user = msg.get("content", "").strip()
                break
        return self._route_explicit_tool(last_user) is None

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        stop_event=None,
    ) -> Iterator[str]:
        """Yield live text deltas from our native Q4/Q8 engine."""
        yield from self.hf_engine.chat_stream(
            messages, temperature=temperature, max_new_tokens=256, stop_event=stop_event
        )

    def chat(self, messages: list[dict[str, str]], *, temperature: float = 0.2) -> str:
        if self.mode in ("safetensors_numpy", "q8_avx2_c", "q8_c", "q4_avx2_c", "q4_c") and self.hf_engine is not None:
            last_user = ""
            for msg in reversed(messages):
                if msg.get("role") == "user":
                    last_user = msg.get("content", "").strip()
                    break

            routed = self._route_explicit_tool(last_user)
            if routed is not None:
                return routed

            answer = self.hf_engine.chat(messages, temperature=temperature, max_new_tokens=256)
            return json.dumps({"type": "final", "text": answer or "(no output generated)"})

        if self.mode == "checkpoint" and self.model is not None and self.tokenizer is not None:
            formatted = self.tokenizer.format_chat(messages)
            return self.generate(formatted, max_new_tokens=96, temperature=temperature)

        # Honest local pipeline-test mode: produces valid protocol JSON so the team
        # can test the agent UI, calculator, FTS5 search, and approvals before loading weights.
        last_user = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                last_user = msg.get("content", "").strip()
                break

        if last_user.startswith("Tool result"):
            # Parse JSON payload from tool result cleanly for readable output
            snippet = last_user.split(":", 1)[1].strip() if ":" in last_user else last_user
            return json.dumps(
                {
                    "type": "final",
                    "text": (
                        "[EduPulse Inference — own runtime, no Ollama] "
                        f"Tool result:\n{snippet[:1200]}"
                    ),
                }
            )

        lower = last_user.lower()
        calc_match = re.search(
            r"(?:calculate|compute|what\s+is|solve|math)\s*[:=]?\s*([0-9+\-*/().%\s]+)",
            last_user,
            re.I,
        )
        if calc_match:
            expr = calc_match.group(1).strip().rstrip("?.!")
            if expr and any(op in expr for op in "+-*/%"):
                return json.dumps({"type": "tool", "name": "calculator", "arguments": {"expression": expr}})

        if lower.startswith(("search ", "find ")):
            query = last_user.split(" ", 1)[1].strip()
            return json.dumps({"type": "tool", "name": "local_search", "arguments": {"query": query, "limit": 4}})

        if lower in ("list docs", "list documents", "show documents", "show docs"):
            return json.dumps({"type": "tool", "name": "list_documents", "arguments": {}})

        note_match = re.match(r"save\s+note\s+([^:]+):\s*(.+)", last_user, re.I | re.S)
        if note_match:
            return json.dumps(
                {
                    "type": "tool",
                    "name": "save_note",
                    "arguments": {
                        "title": note_match.group(1).strip()[:100],
                        "content": note_match.group(2).strip()[:3000],
                    },
                }
            )

        return json.dumps(
            {
                "type": "final",
                "text": (
                    "[EduPulse Inference v0.1 — running on YOUR own runtime, zero Ollama]\n"
                    "No trained neural weights are loaded yet (set EDUPULSE_MODEL_PATH to a checkpoint). "
                    "Right now you can test every agent tool directly:\n"
                    "• calculate 19 * 23\n"
                    "• search <keyword>  (searches your uploaded FTS5 docs)\n"
                    "• list docs\n"
                    "• save note Title: your note content  (triggers SHA-256 approval!)\n\n"
                    "Next step for real AI answers without Ollama: load open-weights (.safetensors / .gguf) "
                    "or your own trained EduPulse weights directly into edupulse_inference."
                ),
            }
        )
