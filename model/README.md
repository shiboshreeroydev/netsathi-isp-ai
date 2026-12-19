# NetSathi v2.0 — model / export fragment

NetSathi v2.0 is an ISP server management AI **developed and designed by
Shiboshree Roy**. This fragment covers only `model/`, `export/`,
`tests/test_model_gguf.py` and `scripts/smoke_train.py`; the top-level
README is maintained separately.

## Architecture (from scratch, pure PyTorch)

Decoder-only Llama-style transformer — RoPE, RMSNorm, SwiGLU,
grouped-query attention, **no linear biases**, **tied embeddings**
(LM head reuses the token embedding; saves 6.3M params on the kaggle
preset and regularises training on ~60k examples; on GGUF export no
`output.weight` is written, which llama.cpp's llama arch accepts).
No pretrained weights anywhere. Requires `torch>=2.2`, `numpy`
(export/tests); `pytest` for tests.

| preset | params (exact) | ctx | layers | d_model | heads Q/KV | ffn | vocab | use |
|---|---|---|---|---|---|---|---|---|
| **`micro`** | **1,049,728** | 512 | 4 | 128 | 4/2 | 384 | 2048 | **primary deliverable** |
| `tiny` | 5,245,184 | 512 | 4 | 256 | 8/4 | 768 | 8192 | CPU dev / pipeline tests |
| `kaggle` | 81,808,128 | 1024 | 12 | 768 | 12/4 | 2048 | 8192 | optional later scaling |

**Micro is the primary deliverable** (user decision): an
ultra-lightweight ~1M-parameter model, ~1.1 MB as Q8_0 GGUF, that runs
anywhere — router-adjacent box, old laptop, phone-class CPU — with no
GPU and no cloud. Dims were solved under two constraints: (1) the
vocab×d_model embedding dominates at this scale (8192×256 alone is
2.1M), so vocab 2048 × d_model 128 with tied embeddings = 262,144
params (25%), plus 4 layers × 196,864; (2) every innermost dimension
is a multiple of 32 so Q8_0 quantisation covers all matrices.
**Honest positioning:** at 1M params quality is limited. It can learn
the FAULT/ROOT_CAUSE/FIX/VERIFY format, the identity answers and
common fault patterns, but expect shallow reasoning, repetition and
sometimes wrong commands on hard/ambiguous cases. The agent's rule
engine stays as the safety net; `tiny`/`kaggle` are the quality path
if/when a bigger model is wanted (kaggle: ~82M params for ~12–18M
tokens/epoch, dropout 0.1 + val early stopping, AdamW states ≈1.3 GB
so a Kaggle T4 fits it easily).

## Tokenizer (`model/tokenizer.py`)

Own byte-level BPE trained from scratch (vocab 2048 for micro,
8192 for tiny/kaggle).
GPT-2-style: 256 byte tokens (GPT-2 byte→unicode alphabet), GPT-2
pre-tokenisation, specials `<|pad|>=0 <|bos|>=1 <|eos|>=2 <|unk|>=3`,
merges from id 260. Bangla (and any UTF-8) round-trips exactly.
Trade-off: GPT-2 pre-tokenisation splits Bangla vowel signs/virama
(Unicode category M) from base consonants — accepted because it makes
llama.cpp segment prompts exactly as training did. Save/load is JSON
(`tokens` + `merges` + specials), which is also what GGUF export uses.
Train standalone: `python -m model.tokenizer --corpus data --out tokenizer.json`

## Train / generate

```bash
python -m model.train --data-dir data --preset micro --steps 6000 \
    --batch 32 --out-dir checkpoints/micro
python -m model.train --data-dir data --preset micro --steps 6000 \
    --batch 32 --out-dir checkpoints/micro \
    --resume checkpoints/micro/resume.pt    # after a session restart
python -m model.generate --checkpoint checkpoints/micro \
    --prompt "OLT port down, 32 ONU offline"
python scripts/smoke_train.py               # CPU micro smoke + GGUF
```

Training format: `<bos>INPUT: {input}\nOUTPUT:\n{output}<eos>`, loss
masked to the output span. Identity rows (`type="identity"`, only
~468/57k) are oversampled ×12 by default for micro
(`--identity-repeat N`; `--type-weight TYPE=N` generalises this to any
row type) so a 1M model actually learns who it is. AdamW (β 0.9/0.95,
wd 0.1 on matrices),
cosine LR + warmup, grad-clip 1.0, AMP on CUDA (bf16 else fp16).
Bundle = `config.json` + `tokenizer.json` + `checkpoint.pt`
(+ `resume.pt` with optimizer/scheduler/RNG for exact resume).
`model.generate.load_bundle` / `generate_text(bundle, prompt)` is the
API `agent/inference.py` calls; generation has no KV cache (small
model, full re-forward per token — the GGUF path is the fast one).

## GGUF export (`export/`)

Own GGUF **v3** writer/reader, no gguf-py. Supports F32/F16/Q8_0
(own Q8_0 block quantiser: 32 values/block, fp16 scale + int8 codes;
1-D RMSNorm weights always stay F32). Alignment 32.

```bash
python -m export.export_gguf --checkpoint checkpoints/micro \
    --out checkpoints/netsathi-v2 --quant both   # -f16.gguf + -q8_0.gguf
```

Metadata: `general.architecture="llama"`,
`general.name="NetSathi v2.0"`, `general.author="Shiboshree Roy"`,
`general.description` (ISP server management AI developed and designed
by Shiboshree Roy), full `llama.*` hyper-parameters, and
`tokenizer.ggml.model="gpt2"` + `tokenizer.ggml.pre="gpt-2"` — the
honest label for byte-level BPE with merges, and what llama.cpp
expects for it — plus tokens/token_type/merges/bos/eos/pad/unk ids.
Tensor names are the llama.cpp ones (`token_embd.weight`,
`blk.N.attn_q/k/v/output.weight`, `blk.N.ffn_gate/up/down.weight`, …).

**RoPE permutation:** the PyTorch model uses HF-Llama rotate-half RoPE
(pair *i* = (x[i], x[i+hd/2])); llama.cpp's llama arch rotates adjacent
pairs (x[2i], x[2i+1]) with the same angles. The exporter permutes Q/K
rows within each head to `[0, hd/2, 1, hd/2+1, …]` (same permutation as
llama.cpp's `convert_hf_to_gguf.py`); V/output are not permuted.
`tests/test_model_gguf.py` proves attention logits are unchanged.

Ollama: `FROM ./netsathi-v2-q8_0.gguf` in a Modelfile, with a template
that emits `INPUT: {{ .Prompt }}\nOUTPUT:\n` to match training
(do not force a `FAULT:` prefix — identity answers do not start
with it; fault answers learn to emit it themselves).

## Tests

```bash
python -m pytest tests/test_model_gguf.py -q
```

Covers Bangla round-trip, exact param counts, RoPE properties, the
Q/K permutation vs adjacent-pair RoPE, Q8_0 error bounds, and GGUF
write→read round-trips (metadata incl. identity defaults, tensor
names/shapes/alignment/values) for F16 and Q8_0.
