"""Dataset validator & tiny-model training starter for EduPulse Inference.

Usage:
  1. Validate a JSONL training dataset (checks schema & license metadata):
       python -m edupulse_inference.train validate --data data/sft_sample.jsonl
  2. Train a BPE tokenizer from your corpus:
       python -m edupulse_inference.train tokenizer --corpus my_corpus.txt --out models/ep-tiny --vocab 512
  3. Optional PyTorch SFT / pretraining starter (requires `pip install torch`):
       python -m edupulse_inference.train pretrain --corpus my_corpus.txt --out models/ep-tiny --steps 200
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from edupulse_inference.tokenizer import EduPulseTokenizer


def validate_jsonl_dataset(path: str | Path) -> dict:
    """Validate chat/tool JSONL rows before any fine-tuning run."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Dataset file not found: {target}")

    valid = 0
    errors: list[str] = []
    seen_licenses: set[str] = set()

    for line_no, raw in enumerate(target.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {line_no}: invalid JSON ({exc.msg})")
            continue
        msgs = row.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            errors.append(f"Line {line_no}: 'messages' must be a list of >=2 turns")
            continue
        if not all(isinstance(m, dict) and m.get("role") in ("system", "user", "assistant", "tool") and isinstance(m.get("content"), str) for m in msgs):
            errors.append(f"Line {line_no}: malformed message turn")
            continue
        lic = row.get("license", "MISSING")
        seen_licenses.add(str(lic))
        if lic in ("MISSING", "", None):
            errors.append(f"Line {line_no}: missing 'license' provenance field")
            continue
        valid += 1

    return {
        "file": str(target),
        "valid_rows": valid,
        "error_count": len(errors),
        "errors": errors[:20],
        "licenses_found": sorted(seen_licenses),
    }


def train_tokenizer_cmd(corpus_path: Path, out_dir: Path, vocab_size: int) -> None:
    text = corpus_path.read_text(encoding="utf-8", errors="replace")
    tok = EduPulseTokenizer.train(text, target_vocab_size=vocab_size)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok.save(out_dir / "tokenizer.json")
    print(f"Saved BPE tokenizer ({tok.vocab_size} tokens) to {out_dir / 'tokenizer.json'}")


def pretrain_pytorch_starter(corpus_path: Path, out_dir: Path, steps: int, lr: float) -> None:
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError:
        print(
            "PyTorch is not installed in this environment.\n"
            "For EduPulse Inference pretraining/fine-tuning on your GPU/CPU:\n"
            "  pip install torch\n"
            "Or for production SFT/LoRA of an open-weights base model (recommended!),\n"
            "see edupulse_inference/TRAINING_ROADMAP.md."
        )
        return

    import numpy as np
    from edupulse_inference.transformer import EduPulseTransformer, TransformerConfig

    out_dir.mkdir(parents=True, exist_ok=True)
    text = corpus_path.read_text(encoding="utf-8", errors="replace")
    tok = EduPulseTokenizer.train(text, target_vocab_size=512)
    tok.save(out_dir / "tokenizer.json")

    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    if len(ids) < 32:
        raise ValueError("Corpus is too small; provide at least a few paragraphs of text.")

    cfg = TransformerConfig(vocab_size=tok.vocab_size, dim=64, n_layers=2, n_heads=4, hidden_dim=128, max_seq_len=64)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    class TinyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(cfg.dim)
            self.attn = nn.MultiheadAttention(cfg.dim, cfg.n_heads, batch_first=True)
            self.norm2 = nn.LayerNorm(cfg.dim)
            self.ff = nn.Sequential(nn.Linear(cfg.dim, cfg.hidden_dim), nn.SiLU(), nn.Linear(cfg.hidden_dim, cfg.dim))

        def forward(self, x):
            seq = x.size(1)
            mask = torch.triu(torch.ones(seq, seq, device=x.device, dtype=torch.bool), diagonal=1)
            h = self.norm1(x)
            a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
            x = x + a
            return x + self.ff(self.norm2(x))

    class TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(cfg.vocab_size, cfg.dim)
            self.pos = nn.Embedding(cfg.max_seq_len, cfg.dim)
            self.blocks = nn.ModuleList([TinyBlock() for _ in range(cfg.n_layers)])
            self.norm_f = nn.LayerNorm(cfg.dim)
            self.head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)

        def forward(self, idx):
            b, t = idx.shape
            pos = torch.arange(t, device=idx.device)
            x = self.emb(idx) + self.pos(pos)
            for blk in self.blocks:
                x = blk(x)
            return self.head(self.norm_f(x))

    model = TinyLM().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    block = min(cfg.max_seq_len - 1, len(ids) - 2)

    for step in range(1, steps + 1):
        starts = torch.randint(0, len(ids) - block - 1, (8,))
        x = torch.stack([ids[s : s + block] for s in starts]).to(device)
        y = torch.stack([ids[s + 1 : s + block + 1] for s in starts]).to(device)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, cfg.vocab_size), y.view(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == 1 or step % 25 == 0 or step == steps:
            print(f"step {step:4d}/{steps} | loss={loss.item():.4f} | device={device}")

    ckpt_path = out_dir / "tiny_pytorch_model.pt"
    torch.save({"config": cfg.__dict__, "state_dict": model.state_dict()}, ckpt_path)
    print(f"Saved PyTorch tiny checkpoint to {ckpt_path}")
    print("Note: tiny demo checkpoints are for learning — see TRAINING_ROADMAP.md for real product models.")


def main() -> None:
    parser = argparse.ArgumentParser(description="EduPulse Inference training & dataset tools")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate", help="Validate a JSONL chat/tool dataset")
    p_val.add_argument("--data", required=True)

    p_tok = sub.add_parser("tokenizer", help="Train a BPE tokenizer from text")
    p_tok.add_argument("--corpus", required=True)
    p_tok.add_argument("--out", required=True)
    p_tok.add_argument("--vocab", type=int, default=512)

    p_pre = sub.add_parser("pretrain", help="Run optional PyTorch tiny LM starter")
    p_pre.add_argument("--corpus", required=True)
    p_pre.add_argument("--out", required=True)
    p_pre.add_argument("--steps", type=int, default=100)
    p_pre.add_argument("--lr", type=float, default=3e-3)

    args = parser.parse_args()
    if args.cmd == "validate":
        report = validate_jsonl_dataset(args.data)
        print(json.dumps(report, indent=2))
    elif args.cmd == "tokenizer":
        train_tokenizer_cmd(Path(args.corpus), Path(args.out), args.vocab)
    elif args.cmd == "pretrain":
        pretrain_pytorch_starter(Path(args.corpus), Path(args.out), args.steps, args.lr)


if __name__ == "__main__":
    main()
