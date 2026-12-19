"""Tests for NetSathi v2.0 model + tokenizer + GGUF export.

NetSathi v2.0 -- ISP server management AI, developed and designed by
Shiboshree Roy.

Run: python -m pytest tests/test_model_gguf.py -q   (needs torch, numpy)
"""

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from export.gguf_reader import read_gguf                      # noqa: E402
from export.gguf_writer import (dequantize_q8_0, export_llama_gguf,  # noqa: E402
                                permute_qk, quantize_q8_0)
from model.config import count_params, get_preset            # noqa: E402
from model.tokenizer import BPETokenizer, pretokenize        # noqa: E402
from model.transformer import NetSathiLM, apply_rope, rope_cos_sin  # noqa: E402

CORPUS = [
    "INPUT: Router reboots every few days, memory leak suspected\n"
    "OUTPUT:\nFAULT: router_memory_exhaustion\nROOT_CAUSE: conntrack table huge\n"
    "FIX:\n- /ip firewall connection tracking print\n"
    "VERIFY: /system resource monitor once\n"
    "EXPLANATION: RAM steadily falling indicates a leak.",
    "INPUT: সমস্যাটা কী? 10.36.93.25 তে পিং হচ্ছে না যদিও লিংক আপ\n"
    "OUTPUT:\nFAULT: arp_issue\nROOT_CAUSE: ARP broadcast blocked\n"
    "FIX:\n- /ip arp print\nVERIFY: /ping 10.36.93.25 count=10\n"
    "EXPLANATION: স্ট্যাটিক এন্ট্রি ছাড়া reply-only ARP নতুন গ্রাহক আটকে দেয়।",
    "INPUT: net ashe jay, IP conflict hocche Tangail e\n"
    "OUTPUT:\nFAULT: ip_conflict\nROOT_CAUSE: rogue DHCP server\n"
    "FIX:\n- /ip dhcp-server print\nVERIFY: /ip dhcp-server lease print\n"
    "EXPLANATION: duplicate IP hole packet loss hoy.",
] * 30


@pytest.fixture(scope="module")
def tokenizer():
    return BPETokenizer.train(CORPUS, vocab_size=768)


@pytest.fixture(scope="module")
def small_config(tokenizer):
    return get_preset("tiny").copy(
        vocab_size=tokenizer.vocab_size, context_length=128, n_layer=2,
        n_head=4, n_head_kv=2, n_embd=128, ffn_dim=256)


# ---------------------------------------------------------------- tokenizer
def test_tokenizer_bangla_round_trip(tokenizer):
    samples = [
        "সমস্যাটা কী? পিং হচ্ছে না, লিংক আপ আছে।",
        "স্ট্যাটিক এন্ট্রি ছাড়া reply-only ARP নতুন গ্রাহক আটকে দেয়।",
        "INPUT: OLT port down\nOUTPUT:\nFAULT: olt_port_down",
        "mixed বাংলা English banglish 12345 !@#$%^&*() \t tabs\n\nnewlines",
        "emoji 🛜📡 and ünïcödé — dashes…",
        "",
        " ",
    ]
    for text in samples:
        ids = tokenizer.encode(text)
        assert tokenizer.decode(ids, errors="strict") == text
    # Pretokenisation is lossless too.
    for text in samples:
        assert "".join(pretokenize(text)) == text


def test_tokenizer_specials_and_save_load(tokenizer, tmp_path):
    ids = tokenizer.encode("hello", add_bos=True, add_eos=True)
    assert ids[0] == tokenizer.bos_id and ids[-1] == tokenizer.eos_id
    assert tokenizer.decode(ids, skip_special=True) == "hello"
    assert tokenizer.encode("<|eos|>") == [tokenizer.eos_id]
    path = str(tmp_path / "tokenizer.json")
    tokenizer.save(path)
    loaded = BPETokenizer.load(path)
    assert loaded.tokens == tokenizer.tokens
    assert loaded.merges == tokenizer.merges
    text = "সমস্যা router down"
    assert loaded.encode(text) == tokenizer.encode(text)
    assert loaded.token_types()[tokenizer.bos_id] == 3   # CONTROL
    assert loaded.token_types()[tokenizer.unk_id] == 2   # UNKNOWN


# ------------------------------------------------------------------- model
def test_param_counts_exact():
    micro, tiny, kaggle = (get_preset("micro"), get_preset("tiny"),
                           get_preset("kaggle"))
    assert count_params(micro) == 1_049_728  # primary ~1M deliverable
    assert count_params(tiny) == 5_245_184
    assert count_params(kaggle) == 81_808_128
    for cfg in (micro, tiny, kaggle):
        model = NetSathiLM(cfg)
        assert count_params(model) == count_params(cfg)
        # No linear biases anywhere (Llama-style).
        assert not any(name.endswith(".bias")
                       for name, _ in model.named_parameters())
    untied = tiny.copy(tie_embeddings=False)
    assert count_params(NetSathiLM(untied)) == count_params(untied)
    assert count_params(untied) - count_params(tiny) == tiny.vocab_size * tiny.n_embd


def test_forward_shapes_and_loss(small_config):
    model = NetSathiLM(small_config)
    x = torch.randint(0, small_config.vocab_size, (2, 24))
    logits, loss = model(x, targets=x)
    assert logits.shape == (2, 24, small_config.vocab_size)
    assert torch.isfinite(loss)
    mask = torch.ones(2, 24, dtype=torch.long)
    mask[0, 20:] = 0
    logits2, loss2 = model(x, targets=x, attention_mask=mask)
    assert torch.isfinite(loss2)
    out = model.generate_ids(x[:1, :4], 6, temperature=0)
    assert out.shape == (1, 10)


def test_forward_loss_is_next_token_shifted(small_config):
    torch.manual_seed(0)
    model = NetSathiLM(small_config)
    x = torch.randint(0, small_config.vocab_size, (2, 16))
    logits, loss = model(x, targets=x)
    manual = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, small_config.vocab_size), x[:, 1:].reshape(-1))
    assert torch.allclose(loss, manual, atol=1e-6)


def test_rope_spot_checks():
    head_dim, theta = 32, 10000.0
    cos, sin = rope_cos_sin(16, head_dim, theta)
    x = torch.randn(1, 1, 16, head_dim)
    rotated = apply_rope(x, cos, sin)
    # Position 0 is the identity rotation.
    assert torch.allclose(rotated[0, 0, 0], x[0, 0, 0], atol=1e-6)
    # Rotation preserves per-position norms.
    assert torch.allclose(rotated.norm(dim=-1), x.norm(dim=-1), atol=1e-5)
    # Relative-position property: <R_m q, R_n k> depends only on m - n.
    q = torch.randn(1, 1, 1, head_dim).expand(1, 1, 16, head_dim).contiguous()
    k = torch.randn(1, 1, 1, head_dim).expand(1, 1, 16, head_dim).contiguous()
    rq, rk = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    dot_5_2 = (rq[0, 0, 5] * rk[0, 0, 2]).sum()
    dot_3_0 = (rq[0, 0, 3] * rk[0, 0, 0]).sum()
    assert torch.allclose(dot_5_2, dot_3_0, atol=1e-5)


def _adjacent_pair_rope(x: torch.Tensor, theta: float) -> torch.Tensor:
    """llama.cpp-style RoPE: pair i = (x[2i], x[2i+1]), angle
    pos * theta**(-2i/head_dim). x: (T, head_dim)."""
    T, hd = x.shape
    inv_freq = theta ** (-torch.arange(0, hd, 2, dtype=torch.float32) / hd)
    angles = torch.outer(torch.arange(T, dtype=torch.float32), inv_freq)
    cos, sin = angles.cos(), angles.sin()
    pairs = x.view(T, hd // 2, 2)
    rotated = torch.stack([
        pairs[..., 0] * cos - pairs[..., 1] * sin,
        pairs[..., 0] * sin + pairs[..., 1] * cos,
    ], dim=-1)
    return rotated.reshape(T, hd)


def test_qk_permutation_preserves_attention_logits():
    """HF rotate-half RoPE on original Q/K must give the same attention
    logits as llama.cpp adjacent-pair RoPE on permuted Q/K."""
    torch.manual_seed(0)
    n_head, n_head_kv, head_dim, d_in, T = 4, 2, 32, 64, 12
    theta = 10000.0
    x = torch.randn(T, d_in)
    wq = torch.randn(n_head * head_dim, d_in) * 0.1
    wk = torch.randn(n_head_kv * head_dim, d_in) * 0.1

    cos, sin = rope_cos_sin(T, head_dim, theta)
    q = (x @ wq.T).view(1, T, n_head, head_dim).transpose(1, 2)
    k = (x @ wk.T).view(1, T, n_head_kv, head_dim).transpose(1, 2)
    q_hf = apply_rope(q, cos, sin)
    k_hf = apply_rope(k, cos, sin)
    # GQA broadcast KV head h//2, then logits per query head.
    logits_hf = torch.einsum(
        "bhtd,bhsd->bhts", q_hf,
        k_hf.repeat_interleave(n_head // n_head_kv, dim=1))

    wq_perm = torch.from_numpy(permute_qk(wq.numpy(), n_head))
    wk_perm = torch.from_numpy(permute_qk(wk.numpy(), n_head_kv))
    q_perm = (x @ wq_perm.T).view(T, n_head, head_dim)
    k_perm = (x @ wk_perm.T).view(T, n_head_kv, head_dim)
    q_llama = torch.stack([_adjacent_pair_rope(q_perm[:, h], theta)
                           for h in range(n_head)], dim=1)   # (T, H, hd)
    k_llama = torch.stack([_adjacent_pair_rope(k_perm[:, h], theta)
                           for h in range(n_head_kv)], dim=1)
    k_llama = k_llama.repeat_interleave(n_head // n_head_kv, dim=1)
    logits_llama = torch.einsum("thd,shd->hts", q_llama, k_llama)
    assert torch.allclose(logits_hf[0], logits_llama, atol=1e-5), \
        (logits_hf[0] - logits_llama).abs().max()


# -------------------------------------------------------------------- GGUF
def test_q8_0_error_bounds():
    rng = np.random.default_rng(0)
    for shape in [(64, 128), (33, 32), (256,)]:
        arr = (rng.standard_normal(shape) * 0.05).astype(np.float32)
        if arr.size > 64:
            arr.flat[:32] = 0.0  # an all-zero block must survive
        back = dequantize_q8_0(quantize_q8_0(arr), shape)
        # Per-block bound: |err| <= scale/2, scale = max|x|/127 (plus
        # fp16 rounding of the scale itself).
        blocks = arr.reshape(-1, 32)
        # 1.15 covers fp16 rounding of the stored scale:
        # err <= d/2 + 127*|d - fp16(d)|, |d-fp16(d)|/d <= 2^-11.
        bound = (np.abs(blocks).max(axis=1) / 127.0 / 2 * 1.15 + 1e-8)
        err = np.abs(back - arr).reshape(-1, 32).max(axis=1)
        assert np.all(err <= bound), (err - bound).max()
        assert np.abs(back - arr).max() < 0.001


def _expected_gguf_names(config):
    names = {"token_embd.weight", "output_norm.weight"}
    for i in range(config.n_layer):
        for suffix in ("attn_norm", "attn_q", "attn_k", "attn_v",
                       "attn_output", "ffn_norm", "ffn_gate", "ffn_up",
                       "ffn_down"):
            names.add(f"blk.{i}.{suffix}.weight")
    return names


@pytest.mark.parametrize("quant", ["f16", "q8_0"])
def test_gguf_write_read_round_trip(tokenizer, small_config, tmp_path, quant):
    torch.manual_seed(1)
    model = NetSathiLM(small_config)
    path = str(tmp_path / f"netsathi-{quant}.gguf")
    report = export_llama_gguf(model.state_dict(), small_config, tokenizer,
                               path, quant=quant)
    assert report["bytes"] == os.path.getsize(path)

    gguf = read_gguf(path)
    assert gguf.version == 3
    meta = gguf.metadata
    # Identity defaults (explicit user request).
    assert meta["general.name"] == "NetSathi v2.0"
    assert meta["general.author"] == "Shiboshree Roy"
    assert "Shiboshree Roy" in meta["general.description"]
    assert "ISP" in meta["general.description"]
    # Architecture metadata.
    assert meta["general.architecture"] == "llama"
    assert meta["general.alignment"] == 32
    assert meta["llama.context_length"] == small_config.context_length
    assert meta["llama.embedding_length"] == small_config.n_embd
    assert meta["llama.block_count"] == small_config.n_layer
    assert meta["llama.feed_forward_length"] == small_config.ffn_dim
    assert meta["llama.attention.head_count"] == small_config.n_head
    assert meta["llama.attention.head_count_kv"] == small_config.n_head_kv
    assert meta["llama.attention.layer_norm_rms_epsilon"] == \
        pytest.approx(small_config.rms_eps)
    assert meta["llama.rope.freq_base"] == pytest.approx(small_config.rope_theta)
    assert meta["llama.vocab_size"] == tokenizer.vocab_size
    # Tokenizer metadata.
    assert meta["tokenizer.ggml.model"] == "gpt2"
    assert meta["tokenizer.ggml.tokens"] == tokenizer.tokens
    assert meta["tokenizer.ggml.token_type"] == tokenizer.token_types()
    assert meta["tokenizer.ggml.merges"] == \
        [f"{a} {b}" for a, b in tokenizer.merges]
    assert meta["tokenizer.ggml.bos_token_id"] == tokenizer.bos_id
    assert meta["tokenizer.ggml.eos_token_id"] == tokenizer.eos_id

    # Tensors: names, shapes, alignment, values.
    assert {info.name for info in gguf.tensor_infos} == \
        _expected_gguf_names(small_config)  # tied: no output.weight
    for info in gguf.tensor_infos:
        assert info.offset % 32 == 0
    state = model.state_dict()
    checks = {
        "token_embd.weight": state["token_embedding.weight"].numpy(),
        "blk.0.attn_q.weight": permute_qk(
            state["blocks.0.attn.q_proj.weight"].numpy(), small_config.n_head),
        "blk.0.attn_k.weight": permute_qk(
            state["blocks.0.attn.k_proj.weight"].numpy(), small_config.n_head_kv),
        "blk.1.ffn_down.weight": state["blocks.1.ffn.down_proj.weight"].numpy(),
        "output_norm.weight": state["final_norm.weight"].numpy(),
    }
    for name, expected in checks.items():
        got = gguf.tensors[name]
        assert got.shape == expected.shape, name
        if quant == "f16":
            atol = 1e-3 if expected.ndim >= 2 else 0.0  # norms stay F32
            assert np.allclose(got, expected, atol=atol), name
        else:
            if expected.ndim >= 2:
                bound = np.abs(expected).max() / 127.0 / 2 * 1.15 + 1e-8
                assert np.abs(got - expected).max() <= bound, name
            else:
                assert np.array_equal(got, expected), name  # norms F32 exact
