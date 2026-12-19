# NetSathi v2.0 — ISP Server Management AI

**Develop and design: Shiboshree Roy** (Qodora, Dhaka, Bangladesh)

NetSathi is an autonomous operations AI for Internet Service Providers: it
monitors the network, identifies faults itself, applies guarded fixes itself,
and re-checks that the fix worked. The model is built **from scratch** — own
Llama-style transformer, own BPE tokenizer, own GGUF writer. No pretrained
base model, no adapter, no fine-tune of anyone else's model.

> **Name:** NetSathi v2.0
> **Develop and design:** Shiboshree Roy

## Honest status (read this first)

- The primary deliverable is the **micro preset: 1,049,728 parameters**.
  It is ultra-lightweight (Q8_0 GGUF ≈ 1.2 MB) and runs anywhere, including
  low-end hardware — but at 1M parameters its diagnosis quality is **limited**.
  It is a specialist format learner, not a general chatbot and not a frontier
  model.
- The GGUF files produced so far come from a **CPU smoke train**
  (250 steps on a 6,000-example subset, loss 5.23 → 0.069). That proves the
  full pipeline — data → train → GGUF export — it is **not** a fully trained
  model. Full training on Kaggle (60,000 examples) is the next step.
- GGUF export is verified by our own GGUF reader round-trip (metadata,
  tensors, quantization error bounds). A llama.cpp/Ollama load test has not
  been run yet, so Ollama compatibility is **designed-for, not yet proven**.
- Larger presets are in the code for later scaling: `kaggle` ≈ 81.8M params.
  Parameter count must match data — that is why v2.0 ships micro first.

## Architecture

```
Monitors (ping/TCP/HTTP/DNS, metrics, SSH, RouterOS API :8728)
        │
        ▼
Diagnosis ── model (GGUF / PyTorch) or rules fallback (honestly labelled)
        │
        ▼
Playbook executor ── dry-run (default) / approval / auto
        │              command allowlist + hard blacklist (destructive = rejected)
        ▼
Verify ── re-check after fix, audit JSONL, SQLite incident lifecycle
        detected → diagnosed → fixing → verified → closed
```

**Model** (`model/`): pure PyTorch decoder-only transformer, Llama-style —
RoPE, RMSNorm, SwiGLU, grouped-query attention, no linear biases, tied
embeddings. Own byte-level BPE tokenizer (Bangla round-trip exact).

**Dataset** (`data/`): 60,000 generated ISP-operations examples
(57k train / 3k val), 32 fault classes — MikroTik PPPoE/DHCP/NAT/queues/
hotspot/RADIUS/BGP/OSPF/VLAN/MTU, Linux nginx/apache/MySQL/disk/load,
Wi-Fi interference/weak-signal/client-storm — in English (50%), Banglish
(30%) and Bangla (20%). Includes incident chains, multi-turn follow-ups,
ambiguous symptoms, healthy-state negatives, real-format MikroTik logs,
metrics thresholds, and 500 identity examples. Output format:
`FAULT / ROOT_CAUSE / FIX (exact RouterOS+Linux commands) / VERIFY / EXPLANATION`.
Zero destructive commands in the corpus. Bulk `train.jsonl`/`val.jsonl` are
not in this repo — regenerate them (below); a 200-row `sample.jsonl` is included.

**GGUF export** (`export/`): GGUF v3 writer/reader implemented from scratch
(F32/F16/Q8_0 quantization included), llama-architecture metadata and tensor
names, tokenizer tokens+merges, Q/K RoPE permutation for llama.cpp.
Metadata: `general.name = NetSathi v2.0`, `general.author = Shiboshree Roy`.

**Agent + dashboard** (`agent/`, `dashboard/`): monitors, diagnosis,
guarded playbook, incident store, scheduler loop; Flask dashboard with login,
`/health`, `/metrics`, mode toggle and a diagnose box. Inference backend
abstraction: GGUF / PyTorch / rules — always honestly labelled.

**Deploy** (`deploy/`): Docker + docker-compose, systemd units,
backup/restore, config validation, structured rotating logs.

## Quickstart

```bash
pip install -r requirements.txt

# 1. Regenerate the dataset (60k examples)
python data/generate_dataset.py

# 2. Train (micro preset; use the Kaggle notebook for GPU)
python -m model.train --help

# 3. Export GGUF
python -m export.export_gguf --help

# 4. Run agent + dashboard (dry-run by default — nothing executes)
python -m dashboard.app
```

Windows: double-click `run.bat` (creates venv, installs requirements,
starts dashboard).

Kaggle: import `netsathi-v2-train-kaggle.ipynb`, attach the project as a
dataset, select GPU, Run All — it trains micro and exports GGUF in-notebook.

## GGUF / Ollama usage

Once a trained GGUF exists (see honest status above):

```text
# Modelfile
FROM ./netsathi-v2.0-micro-q8_0.gguf
```

```bash
ollama create netsathi -f Modelfile
ollama run netsathi
```

This is the intended path; it will be marked verified only after an actual
llama.cpp/Ollama load test passes.

## Safety model

- Default mode is **dry-run**: the agent diagnoses and proposes, executes nothing.
- `approval` mode requires a human OK per fix; `auto` mode runs only
  allowlisted playbook commands.
- Destructive commands (reset, delete-all, format…) are hard-blacklisted and
  always rejected, in every mode.
- Every action is audit-logged; every fix is re-verified before the incident closes.

## Tests

```bash
python -m pytest tests/
```

Covers dataset schema, tokenizer Bangla round-trip, model shapes/param
counts, GGUF write→read round-trip, playbook safety, dashboard auth/routes,
config validation.

## License

MIT — see [LICENSE](LICENSE).

---

*NetSathi v2.0 · Develop and design: Shiboshree Roy · Qodora, Dhaka, Bangladesh*
