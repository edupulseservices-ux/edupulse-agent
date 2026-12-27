# EduPulse Inference — Training & Data Roadmap (CEO Guide)

## Honest answer about training from GitHub

You **can** use GitHub to learn **how** to build inference engines and training pipelines — repos like `llama.cpp`, `nanoGPT`, `vLLM`, and `transformers` are awesome references for **code and engineering recipes**.

However, you should **not** scrape random GitHub repositories to train a general-purpose AI model from scratch:

1. **Compute & cost reality:** Training a genuinely capable general-purpose LLM from random weights requires trillions of curated tokens, large GPU clusters, and huge budgets (millions of dollars).
2. **Licensing & legal risk:** Random code/text scraped from GitHub mixes MIT, Apache, GPL, and copyrighted/unlicensed content. Shipping a commercial product trained on unchecked data creates real legal risk.
3. **Quality gap:** Raw GitHub repos are noisy compared to properly filtered, deduplicated, benchmarked datasets.

---

## The Smart Path for EduPulse Technologies

| Phase | Goal | What to Use | Cost / Hardware |
|---|---|---|---|
| **Phase 1 (Now)** | Own your **Agent + Inference stack** | This repo (`app/` + `edupulse_inference/`). Connect a small permissively licensed local model via Ollama or llama.cpp for immediate real quality. | Free / your existing PC |
| **Phase 2** | **Specialize** for EduPulse | Fine-tune (LoRA / QLoRA / SFT) a commercial-friendly small open-weights base model (check Apache 2.0 / MIT license terms!) on **EduPulse's own educational Q&A + tool-call JSON examples**. | Modest rented GPU (e.g., \$10–\$100 per experiment) or Google Colab/Kaggle free tier |
| **Phase 3** | **Scale EduPulse Inference** | Add quantized GGUF / safetensors weight loaders, batching, KV-cache optimization, and strict JSON grammar-constrained decoding in `edupulse_inference/`. | Team engineering |
| **Phase 4** | **Continuous Evaluation** | Run `evals/run_evals.py` after every prompt, model, or fine-tune change. Never ship on demos alone. | Automated / offline |

---

## Where to actually find training materials (legally & cleanly)

- **GitHub = code & recipes:** Use GitHub for training frameworks, inference kernels, eval harnesses, and architecture examples (e.g., `ggml-org/llama.cpp`, `karpathy/nanoGPT`, `huggingface/trl`, `huggingface/peft`).
- **Hugging Face Datasets = documented datasets:** Prefer datasets with explicit **model/dataset cards** and **commercial-friendly licenses** (Apache 2.0, MIT, CC-BY-4.0) — always verify the exact license card before commercial use!
- **Your best moat = proprietary EduPulse data:** Clean, teacher-reviewed Q&A pairs, curriculum-grounded citations, and exact JSON tool-call trajectories (`{"type":"tool",...}` → `{"type":"final",...}`) beat generic internet data for your specific product.

## Dataset format check

Every row in your training JSONL should carry a `license` provenance field:

```json
{"license": "edupulse-internal", "messages": [{"role": "user", "content": "What is 19 * 23?"}, {"role": "assistant", "content": "{\"type\":\"tool\",\"name\":\"calculator\",\"arguments\":{\"expression\":\"19 * 23\"}}"}]}
```

Validate any dataset before training:

```bash
python -m edupulse_inference.train validate --data path/to/dataset.jsonl
```
