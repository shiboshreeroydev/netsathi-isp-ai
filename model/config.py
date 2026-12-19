"""Model configuration for NetSathi v2.0 (Llama-style, from scratch).

NetSathi v2.0 -- ISP server management AI, developed and designed by
Shiboshree Roy.

Pure dataclass + presets; no torch import, so this module is cheap to
import from agent/dashboard/data tooling.

Architecture (see transformer.py): decoder-only, RoPE, RMSNorm, SwiGLU,
grouped-query attention (GQA), no linear biases anywhere, and *tied*
input/output embeddings (the LM head reuses ``token_embd.weight``; on
GGUF export no ``output.weight`` tensor is written, which llama.cpp's
llama architecture accepts -- it falls back to the token embedding).
Tying is chosen because the vocabulary is small (8192): it saves
8192 * n_embd parameters (6.3M on the kaggle preset) that are better
spent on depth, and it regularises a model trained on ~60k examples.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, Union


@dataclass
class ModelConfig:
    """Hyper-parameters for the Llama-style decoder.

    Defaults match the "micro" preset (the primary deliverable).
    """

    vocab_size: int = 2048
    context_length: int = 512
    n_layer: int = 4
    n_head: int = 4
    n_head_kv: int = 2
    n_embd: int = 128
    ffn_dim: int = 384
    rope_theta: float = 10000.0
    rms_eps: float = 1e-5
    dropout: float = 0.0
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        for name in ("vocab_size", "context_length", "n_layer", "n_head",
                     "n_head_kv", "n_embd", "ffn_dim"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})")
        if self.n_head % self.n_head_kv != 0:
            raise ValueError(
                f"n_head ({self.n_head}) must be divisible by "
                f"n_head_kv ({self.n_head_kv}) for GQA")
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")
        if self.rope_theta <= 0:
            raise ValueError(f"rope_theta must be positive, got {self.rope_theta}")
        if self.rms_eps <= 0:
            raise ValueError(f"rms_eps must be positive, got {self.rms_eps}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelConfig":
        fields = {"vocab_size", "context_length", "n_layer", "n_head",
                  "n_head_kv", "n_embd", "ffn_dim", "rope_theta", "rms_eps",
                  "dropout", "tie_embeddings"}
        return cls(**{k: v for k, v in data.items() if k in fields})

    def copy(self, **overrides: Any) -> "ModelConfig":
        return replace(self, **overrides)


# Presets (exact counts via count_params below, asserted in tests):
#
#   micro:  1,049,728 params, ctx 512 -- PRIMARY deliverable (user
#           decision): ultra-lightweight ~1M model, ~1.1 MB as Q8_0
#           GGUF, runs anywhere (router-adjacent box, old laptop,
#           phone-class CPU). Dims solved under two constraints:
#           (1) vocab x d_model embedding dominates at this scale
#           (8192 x 256 alone would be 2.1M), so vocab is 2048 and
#           d_model 128 with tied embeddings: embedding 262,144
#           (25% of params), 4 layers x 196,864 = 787,456, final
#           norm 128. (2) Every innermost dimension is a multiple of
#           32 so Q8_0 block quantisation applies to all matrices.
#           Heads 4Q/2KV (head_dim 32), SwiGLU ffn 384 (3x d_model).
#           Honest positioning: at 1M params quality is limited --
#           it can learn the FAULT/ROOT_CAUSE/FIX/VERIFY format, the
#           identity answers and common fault patterns, but expect
#           shallow reasoning, repetition and wrong commands on
#           hard/ambiguous cases. The agent's rule engine remains
#           the safety net; larger presets below are the quality path.
#
#   tiny:   5,245,184 params, ctx 512 -- CPU dev / pipeline tests.
#
#   kaggle: 81,808,128 params, ctx 1024 -- OPTIONAL later scaling
#           preset (not the primary deliverable).
#           Sizing rationale: the v2 dataset is ~60k examples; at roughly
#           200-300 BPE tokens per INPUT/OUTPUT example that is ~12-18M
#           tokens per epoch, so a few epochs is ~50M tokens. ~82M params
#           is deliberately on the large side for that token budget (the
#           task is narrow, templated fault diagnosis, and capacity helps
#           memorise the 32 fault playbooks / command syntax), with
#           dropout + early stopping on val loss as the guard against
#           overfitting; do not train it to zero train loss. On a Kaggle
#           T4 (16 GB), AdamW + fp32 master weights/grads/moments cost
#           ~16 bytes/param ~= 1.3 GB, leaving ample room for AMP
#           activations at batch 16-32 x ctx 1024 (GQA with 4 KV heads
#           keeps the KV cache / attention small). GQA 12Q/4KV and
#           ffn_dim 2048 (~2.67x n_embd, the usual SwiGLU ratio) follow
#           Llama proportions at this scale. Context 1024 covers the
#           longest multi-turn / log-excerpt examples with headroom.
PRESETS: Dict[str, ModelConfig] = {
    "micro": ModelConfig(
        vocab_size=2048, context_length=512, n_layer=4, n_head=4,
        n_head_kv=2, n_embd=128, ffn_dim=384, dropout=0.0,
    ),
    "tiny": ModelConfig(
        vocab_size=8192, context_length=512, n_layer=4, n_head=8,
        n_head_kv=4, n_embd=256, ffn_dim=768, dropout=0.0,
    ),
    "kaggle": ModelConfig(
        vocab_size=8192, context_length=1024, n_layer=12, n_head=12,
        n_head_kv=4, n_embd=768, ffn_dim=2048, dropout=0.1,
    ),
}


def get_preset(name: str) -> ModelConfig:
    """Return a fresh copy of a named preset (safe to mutate)."""
    try:
        return PRESETS[name].copy()
    except KeyError:
        raise ValueError(
            f"Unknown preset {name!r}; available: {sorted(PRESETS)}") from None


def count_params(config_or_model: Union[ModelConfig, Any]) -> int:
    """Exact parameter count for a ModelConfig or an nn.Module.

    Analytic count (d=n_embd, hd=head_dim, f=ffn_dim), no biases anywhere:
        token embedding ........ vocab_size * d   (LM head tied: +0,
                                                   untied: +vocab_size*d)
        per layer:
            attn_norm + ffn_norm  2d
            q ................... d * (n_head * hd)    = d^2
            k, v ................ 2 * d * (n_head_kv * hd)
            o ................... d^2
            SwiGLU gate/up/down . 3 * d * f
        final RMSNorm ........... d
    RoPE has no parameters (cos/sin are buffers, not counted by
    ``Module.parameters()`` either). This matches
    ``sum(p.numel() for p in NetSathiLM(config).parameters())`` exactly;
    tests assert it for both presets and an untied variant.
    """
    if isinstance(config_or_model, ModelConfig):
        c = config_or_model
        d, hd, f = c.n_embd, c.head_dim, c.ffn_dim
        per_layer = (
            2 * d
            + d * (c.n_head * hd)        # q
            + 2 * d * (c.n_head_kv * hd)  # k, v
            + d * d                      # o
            + 3 * d * f                  # gate, up, down
        )
        total = c.vocab_size * d + c.n_layer * per_layer + d
        if not c.tie_embeddings:
            total += c.vocab_size * d
        return total
    params = getattr(config_or_model, "parameters", None)
    if callable(params):
        return sum(p.numel() for p in params())
    raise TypeError(
        f"count_params expects a ModelConfig or nn.Module, "
        f"got {type(config_or_model)!r}")
