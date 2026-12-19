"""Llama-style decoder-only transformer for NetSathi v2.0, from scratch.

NetSathi v2.0 -- ISP server management AI, developed and designed by
Shiboshree Roy.

Pure PyTorch, no pretrained weights, no HF code: RoPE, RMSNorm, SwiGLU,
grouped-query attention, no linear biases, tied embeddings by default
(see config.py for the rationale).

RoPE convention (important for GGUF export): this module uses the
HuggingFace Llama convention -- a head vector ``x`` of width ``hd`` is
split into halves, pair ``i`` is ``(x[i], x[i + hd/2])`` and is rotated
by angle ``pos * theta_i`` with ``theta_i = rope_theta ** (-2i / hd)``
for ``i`` in ``[0, hd/2)`` (``rotate_half`` formulation). llama.cpp's
llama architecture instead rotates adjacent pairs ``(x[2i], x[2i+1])``
with the same angles, so the GGUF exporter permutes the Q/K projection
rows (``export.gguf_writer.permute_qk``) to convert between the two.
``tests/test_model_gguf.py`` proves numerically that attention logits
are unchanged by that permutation + adjacent-pair RoPE.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x32 * self.weight.float()).to(dtype)


def rope_cos_sin(seq_len: int, head_dim: int, theta: float,
                 device=None, dtype=torch.float32
                 ) -> Tuple[torch.Tensor, torch.Tensor]:
    """cos/sin tables of shape (seq_len, head_dim), HF-Llama style:
    column i and column i + head_dim/2 share angle pos * theta_i."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device,
                                              dtype=torch.float32) / head_dim))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)          # (T, hd/2)
    emb = torch.cat([angles, angles], dim=-1)          # (T, hd)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor,
               sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to x of shape (B, n_head, T, head_dim);
    cos/sin are (T, head_dim)."""
    cos = cos.unsqueeze(0).unsqueeze(0).to(x.dtype)
    sin = sin.unsqueeze(0).unsqueeze(0).to(x.dtype)
    return x * cos + _rotate_half(x) * sin


class Attention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.n_head_kv = config.n_head_kv
        self.head_dim = config.head_dim
        d = config.n_embd
        self.q_proj = nn.Linear(d, config.n_head * config.head_dim, bias=False)
        self.k_proj = nn.Linear(d, config.n_head_kv * config.head_dim, bias=False)
        self.v_proj = nn.Linear(d, config.n_head_kv * config.head_dim, bias=False)
        self.o_proj = nn.Linear(config.n_head * config.head_dim, d, bias=False)
        self.dropout_p = config.dropout

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_head_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_head_kv, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if self.n_head != self.n_head_kv:  # GQA: broadcast KV heads
            group = self.n_head // self.n_head_kv
            k = k.repeat_interleave(group, dim=1)
            v = v.repeat_interleave(group, dim=1)
        if attention_mask is None:
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True,
                dropout_p=self.dropout_p if self.training else 0.0)
        else:
            # attention_mask: (B, T) with 1 = real token, 0 = padding.
            allowed = attention_mask[:, None, None, :].bool()
            causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            attn_mask = allowed & causal[None, None]
            # SDPA with a bool mask: True = attend. Fully-masked rows
            # (padding positions) yield NaN in some backends; they are
            # never read (labels are -100 there), but NaNs would poison
            # gradients, so allow padding queries to attend to position 0.
            attn_mask = attn_mask.clone()
            attn_mask[:, :, :, 0] = True
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask,
                dropout_p=self.dropout_p if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, self.n_head * self.head_dim)
        return self.o_proj(y)


class SwiGLU(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.n_embd, config.ffn_dim, bias=False)
        self.up_proj = nn.Linear(config.n_embd, config.ffn_dim, bias=False)
        self.down_proj = nn.Linear(config.ffn_dim, config.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.n_embd, config.rms_eps)
        self.attn = Attention(config)
        self.ffn_norm = RMSNorm(config.n_embd, config.rms_eps)
        self.ffn = SwiGLU(config)
        self.drop = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()

    def forward(self, x, cos, sin, attention_mask=None):
        x = x + self.drop(self.attn(self.attn_norm(x), cos, sin, attention_mask))
        x = x + self.drop(self.ffn(self.ffn_norm(x)))
        return x


class NetSathiLM(nn.Module):
    """Decoder-only Llama-style LM. ``forward(idx, targets=None,
    attention_mask=None) -> (logits, loss_or_None)``."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layer))
        self.final_norm = RMSNorm(config.n_embd, config.rms_eps)
        if config.tie_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        cos, sin = rope_cos_sin(config.context_length, config.head_dim,
                                config.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)
        # GPT-2 style scaled init for residual projections.
        for name, p in self.named_parameters():
            if name.endswith(("o_proj.weight", "down_proj.weight")):
                nn.init.normal_(p, mean=0.0,
                                std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor,
                targets: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T = idx.shape
        if T > self.config.context_length:
            raise ValueError(
                f"sequence length {T} exceeds context_length "
                f"{self.config.context_length}")
        x = self.token_embedding(idx)
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        for block in self.blocks:
            x = block(x, cos, sin, attention_mask)
        x = self.final_norm(x)
        if self.lm_head is None:
            logits = F.linear(x, self.token_embedding.weight)
        else:
            logits = self.lm_head(x)
        loss = None
        if targets is not None:
            # Next-token prediction: logits at position i score the
            # token at i+1. (Unshifted loss would teach copying the
            # current token -- loss collapses, generation loops.)
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)).float(),
                targets[:, 1:].reshape(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate_ids(self, idx: torch.Tensor, max_new_tokens: int,
                     temperature: float = 0.7, top_k: int = 40,
                     eos_id: Optional[int] = None) -> torch.Tensor:
        """Sample continuation ids for a (1, T) prompt. No KV cache:
        each step re-runs the (small) model on the full context, which
        is simple and correct; the GGUF/llama.cpp path is the fast one.
        ``temperature=0`` means greedy."""
        self.eval()
        for _ in range(max_new_tokens):
            window = idx[:, -self.config.context_length:]
            logits, _ = self(window)
            next_logits = logits[0, -1].float()
            if temperature <= 0:
                next_id = int(torch.argmax(next_logits))
            else:
                probs_logits = next_logits / temperature
                if top_k and top_k > 0:
                    k = min(top_k, probs_logits.numel())
                    threshold = torch.topk(probs_logits, k).values[-1]
                    probs_logits = probs_logits.masked_fill(
                        probs_logits < threshold, float("-inf"))
                probs = F.softmax(probs_logits, dim=-1)
                next_id = int(torch.multinomial(probs, 1))
            idx = torch.cat(
                [idx, torch.tensor([[next_id]], device=idx.device)], dim=1)
            if eos_id is not None and next_id == eos_id:
                break
        return idx
