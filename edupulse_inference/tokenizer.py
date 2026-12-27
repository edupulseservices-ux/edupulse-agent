"""From-scratch Byte/BPE tokenizer with chat & special token support."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Optional

SPECIAL_TOKENS = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|tool|>",
    "<|end|>",
]


class EduPulseTokenizer:
    """Compact byte-level BPE tokenizer suitable for teaching & custom SLMs."""

    def __init__(
        self,
        merges: Optional[list[tuple[int, int]]] = None,
        special_tokens: Optional[list[str]] = None,
    ) -> None:
        self.special_tokens = list(special_tokens or SPECIAL_TOKENS)
        self.merges: list[tuple[int, int]] = list(merges or [])
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.merge_map: dict[tuple[int, int], int] = {}

        next_id = 256
        for pair in self.merges:
            self.vocab[next_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            self.merge_map[pair] = next_id
            next_id += 1

        self.special_to_id: dict[str, int] = {}
        self.id_to_special: dict[int, str] = {}
        for tok in self.special_tokens:
            self.special_to_id[tok] = next_id
            self.id_to_special[next_id] = tok
            next_id += 1

        self.special_pattern = re.compile(
            "(" + "|".join(re.escape(t) for t in self.special_tokens) + ")"
        )

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special_tokens)

    @property
    def bos_id(self) -> int:
        return self.special_to_id["<|bos|>"]

    @property
    def eos_id(self) -> int:
        return self.special_to_id["<|eos|>"]

    @property
    def end_id(self) -> int:
        return self.special_to_id["<|end|>"]

    @staticmethod
    def _pair_counts(ids: list[int]) -> Counter[tuple[int, int]]:
        return Counter(zip(ids, ids[1:]))

    @staticmethod
    def _apply_merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        out: list[int] = []
        i = 0
        n = len(ids)
        a, b = pair
        while i < n:
            if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    @classmethod
    def train(cls, text: str, target_vocab_size: int = 512) -> "EduPulseTokenizer":
        """Train BPE merges on a local text corpus."""
        max_merges = max(0, target_vocab_size - 256 - len(SPECIAL_TOKENS))
        ids = list(text.encode("utf-8"))
        merges: list[tuple[int, int]] = []
        for i in range(max_merges):
            counts = cls._pair_counts(ids)
            if not counts:
                break
            best_pair, freq = counts.most_common(1)[0]
            if freq < 2:
                break
            new_id = 256 + i
            ids = cls._apply_merge(ids, best_pair, new_id)
            merges.append(best_pair)
        return cls(merges=merges)

    def encode(self, text: str, add_bos: bool = False) -> list[int]:
        ids: list[int] = [self.bos_id] if add_bos else []
        parts = self.special_pattern.split(text)
        for part in parts:
            if not part:
                continue
            if part in self.special_to_id:
                ids.append(self.special_to_id[part])
                continue
            chunk = list(part.encode("utf-8"))
            while len(chunk) >= 2:
                counts = self._pair_counts(chunk)
                # Merge earliest learned pair present in chunk
                candidate = min(
                    counts.keys(),
                    key=lambda p: self.merge_map.get(p, float("inf")),
                )
                if candidate not in self.merge_map:
                    break
                chunk = self._apply_merge(chunk, candidate, self.merge_map[candidate])
            ids.extend(chunk)
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        buf = bytearray()
        chunks: list[str] = []
        for token_id in ids:
            if token_id in self.id_to_special:
                if buf:
                    chunks.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                if not skip_special:
                    chunks.append(self.id_to_special[token_id])
            elif token_id in self.vocab:
                buf.extend(self.vocab[token_id])
        if buf:
            chunks.append(buf.decode("utf-8", errors="replace"))
        return "".join(chunks)

    def format_chat(self, messages: list[dict[str, str]]) -> str:
        parts = ["<|bos|>"]
        for m in messages:
            role = m.get("role", "user")
            tag = {"system": "<|system|>", "user": "<|user|>", "assistant": "<|assistant|>", "tool": "<|tool|>"}.get(
                role, "<|user|>"
            )
            parts.append(f"{tag}\n{m.get('content', '')}\n<|end|>\n")
        parts.append("<|assistant|>\n")
        return "".join(parts)

    def save(self, path: str | Path) -> None:
        data = {
            "special_tokens": self.special_tokens,
            "merges": [[a, b] for a, b in self.merges],
        }
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "EduPulseTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        merges = [(int(a), int(b)) for a, b in data.get("merges", [])]
        return cls(merges=merges, special_tokens=data.get("special_tokens"))
