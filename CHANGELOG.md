# Changelog

## v2.0.0 — 2026-12-20
- Name: NetSathi v2.0 · Develop and design: Shiboshree Roy
- Llama-style from-scratch architecture (RoPE, RMSNorm, SwiGLU, GQA, no linear biases, tied embeddings)
- **micro preset ~1.05M params is the primary deliverable** (user decision): ultra-lightweight, ~1 MB Q8_0 GGUF, runs anywhere; limited diagnosis quality vs larger presets (honest positioning in README)
- Real GGUF v3 writer/reader implemented from scratch (F32/F16/Q8_0), llama arch metadata + tokenizer merges, Q/K RoPE permutation for llama.cpp
- Dataset v2: 60,000 examples, 32 fault classes, incident chains, multi-turn, negatives, real-format MikroTik logs, metrics thresholds, 500 identity examples
- Production hardening: config schema validation, structured rotating logs, dashboard login + /health + /metrics, Docker/compose, systemd units, backup/restore, graceful shutdown, retry/backoff, inference backend abstraction (GGUF / PyTorch / rules, honestly labelled)
- Kaggle notebook defaults to micro training + GGUF export; kaggle preset (~81.8M) kept as optional later scaling

## v1.0.0 — 2026-12-20
- GPT-style scratch transformer (27.8M), 40k dataset, autonomous agent + dashboard (separate folder netsathi-isp-ai/)
