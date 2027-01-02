"""Offline unit tests for EduPulse Inference (from-scratch NumPy engine)."""
import numpy as np

from edupulse_inference.engine import EduPulseInferenceEngine, sample_next_token
from edupulse_inference.loaders import WeightFormatError, read_gguf_header, read_safetensors_header
from edupulse_inference.safetensors_engine import clean_latex_to_text
from edupulse_inference.tokenizer import EduPulseTokenizer
from edupulse_inference.train import validate_jsonl_dataset
from edupulse_inference.transformer import (
    EduPulseTransformer,
    KVCache,
    TransformerConfig,
    dequantize_int8_symmetric,
    quantize_int8_symmetric,
)


def test_bpe_tokenizer_roundtrip_and_persistence(tmp_path):
    corpus = "EduPulse builds local AI. EduPulse teaches students. Local AI runs offline."
    tok = EduPulseTokenizer.train(corpus, target_vocab_size=300)
    ids = tok.encode("EduPulse local AI<|end|>")
    assert tok.end_id in ids
    assert tok.decode(ids, skip_special=True) == "EduPulse local AI"

    path = tmp_path / "tokenizer.json"
    tok.save(path)
    loaded = EduPulseTokenizer.load(path)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.encode("EduPulse") == tok.encode("EduPulse")


def test_transformer_forward_kv_cache_equivalence_and_save_load(tmp_path):
    cfg = TransformerConfig(
        vocab_size=280, dim=32, n_layers=2, n_heads=4, hidden_dim=64, max_seq_len=32
    )
    model = EduPulseTransformer.random_init(cfg, seed=7)
    assert model.parameter_count() > 0

    prompt = [10, 20, 30, 40]
    full_logits = model.forward(prompt)

    cache = KVCache(cfg.n_layers)
    model.forward(prompt[:3], start_pos=0, kv_cache=cache)
    cached_logits = model.forward([prompt[3]], start_pos=3, kv_cache=cache)
    np.testing.assert_allclose(full_logits, cached_logits, atol=1e-4)

    ckpt_dir = tmp_path / "ep_ckpt"
    model.save(ckpt_dir)
    reloaded = EduPulseTransformer.load(ckpt_dir)
    np.testing.assert_allclose(full_logits, reloaded.forward(prompt), atol=1e-5)


def test_int8_quantization_roundtrip():
    rng = np.random.default_rng(0)
    w = rng.normal(size=(32, 32)).astype(np.float32)
    q, scale = quantize_int8_symmetric(w)
    assert q.dtype == np.int8
    deq = dequantize_int8_symmetric(q, scale)
    max_err = float(np.max(np.abs(w - deq)))
    assert max_err < scale


def test_engine_demo_mode_and_tiny_checkpoint_generation():
    demo = EduPulseInferenceEngine.from_checkpoint_or_demo()
    assert demo.mode == "demo_untrained_router"
    reply = demo.chat([{"role": "user", "content": "calculate 19 * 23"}])
    assert '"calculator"' in reply

    tiny = EduPulseInferenceEngine.create_tiny_test_engine(seed=1)
    text = tiny.generate("EduPulse", max_new_tokens=6, temperature=0.0)
    assert isinstance(text, str)

    logits = np.array([1.0, 5.0, 2.0], dtype=np.float32)
    assert sample_next_token(logits, temperature=0.0) == 1


def test_dataset_validator(tmp_path):
    ds = tmp_path / "sample.jsonl"
    ds.write_text(
        '{"license":"edupulse-internal","messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"}]}\n'
        '{"messages":[{"role":"user","content":"No license"},{"role":"assistant","content":"Fail"}]}\n',
        encoding="utf-8",
    )
    report = validate_jsonl_dataset(ds)
    assert report["valid_rows"] == 1
    assert report["error_count"] == 1


def test_safetensors_and_gguf_header_readers(tmp_path):
    import json
    import struct
    import pytest

    # Synthetic SafeTensors header
    header = json.dumps(
        {
            "__metadata__": {"format": "pt"},
            "tok_emb.weight": {"dtype": "F32", "shape": [32, 16], "data_offsets": [0, 2048]},
        }
    ).encode("utf-8")
    st_file = tmp_path / "model.safetensors"
    st_file.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 16)
    st_info = read_safetensors_header(st_file)
    assert st_info["format"] == "safetensors"
    assert st_info["tensor_count"] == 1
    assert st_info["tensors"]["tok_emb.weight"]["shape"] == [32, 16]

    # Synthetic GGUF v3 header
    gguf_file = tmp_path / "model.gguf"
    gguf_file.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 128, 22))
    g_info = read_gguf_header(gguf_file)
    assert g_info["format"] == "gguf"
    assert g_info["version"] == 3
    assert g_info["tensor_count"] == 128

    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"NOPE" + b"\x00" * 24)
    with pytest.raises(WeightFormatError):
        read_gguf_header(bad)


def test_clean_latex_to_text():
    raw = (
        r"\[ I = \frac{1000 \text{ W}}{220 \text{ V}} \approx 4.54 \text{ A} \]"
    )
    cleaned = clean_latex_to_text(raw)
    assert "\\" not in cleaned
    assert "1000 W / 220 V" in cleaned
    assert "≈ 4.54 A" in cleaned

    chem = r"\text{Acid} + \text{Alcohol} \xrightarrow{\text{Conc. H}_2\text{SO}_4} \text{Ester} + \text{Water}"
    chem_clean = clean_latex_to_text(chem)
    assert "\\" not in chem_clean
    assert "H₂SO₄" in chem_clean
    assert "Acid + Alcohol" in chem_clean
    assert "Ester + Water" in chem_clean

    # Plain text passes through unchanged
    plain = "Narendra Modi is the Prime Minister of India."
    assert clean_latex_to_text(plain) == plain

    # Fenced code blocks are preserved verbatim
    code = "Result:\n```html\n<script>const p = /\\d+/;</script>\n```"
    assert clean_latex_to_text(code) == code

