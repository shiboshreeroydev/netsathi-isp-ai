"""GGUF v3 writer for NetSathi v2.0, implemented from scratch.

NetSathi v2.0 -- ISP server management AI, developed and designed by
Shiboshree Roy.

No gguf-py / llama.cpp code is used: this module writes the GGUF v3
binary format directly (spec: ggml-org/ggml ``docs/gguf.md``):

    header      magic "GGUF", version u32=3, tensor_count u64,
                metadata_kv_count u64          (all little-endian)
    metadata    key (u64 len + utf8 bytes), value_type u32, value
    tensor info name, n_dims u32, dims u64[n_dims] (innermost first,
                i.e. reversed vs PyTorch shape), type u32, offset u64
                (relative to the start of the tensor-data section)
    padding     to ``general.alignment`` (32)
    tensor data each tensor at its aligned offset

Supported tensor types: F32 (0), F16 (1), Q8_0 (8). Q8_0 is our own
block quantiser: blocks of 32 values along the innermost dimension,
one fp16 scale ``d = max|x| / 127`` + 32 int8 codes per block
(34 bytes / 32 values).

Llama-architecture mapping (what llama.cpp / Ollama expect):
``general.architecture="llama"``, ``llama.*`` hyper-parameters,
``tokenizer.ggml.model="gpt2"`` (byte-level BPE with merges -- the
honest label for our tokenizer; ``tokenizer.ggml.pre="gpt-2"`` pins
the GPT-2 pre-tokeniser), and tensor names ``token_embd.weight``,
``blk.N.attn_norm.weight``, ``blk.N.attn_q/k/v/output.weight``,
``blk.N.ffn_norm.weight``, ``blk.N.ffn_gate/up/down.weight``,
``output_norm.weight`` and ``output.weight`` only when embeddings are
untied (tied: llama.cpp falls back to ``token_embd.weight``).

RoPE permutation: our PyTorch model uses HF-Llama rotate-half RoPE
(pair i = (x[i], x[i+hd/2])); llama.cpp's llama arch rotates adjacent
pairs (x[2i], x[2i+1]) with the same angles theta_i =
rope_theta**(-2i/hd). ``permute_qk`` therefore reorders Q/K rows
within each head to [0, hd/2, 1, hd/2+1, 2, hd/2+2, ...] so that
llama.cpp's adjacent-pair rotation reproduces our rotated Q/K exactly
(up to the same permutation on both, which leaves Q.K logits
invariant). V and the output projection are NOT permuted. This is the
same permutation llama.cpp's convert_hf_to_gguf.py applies to HF Llama
Q/K weights; tests/test_model_gguf.py verifies it numerically.
"""

from __future__ import annotations

import os
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Identity defaults (explicit user request): every exported GGUF carries
# these unless the caller overrides them.
DEFAULT_NAME = "NetSathi v2.0"
DEFAULT_AUTHOR = "Shiboshree Roy"
DEFAULT_DESCRIPTION = (
    "NetSathi v2.0 is an ISP server management AI developed and designed "
    "by Shiboshree Roy. Llama-style transformer trained from scratch on "
    "synthetic ISP fault-diagnosis data (MikroTik, Linux, Wi-Fi; English, "
    "Bangla and Banglish).")

# GGUF metadata value types.
GGUF_UINT8, GGUF_INT8, GGUF_UINT16, GGUF_INT16 = 0, 1, 2, 3
GGUF_UINT32, GGUF_INT32, GGUF_FLOAT32, GGUF_BOOL = 4, 5, 6, 7
GGUF_STRING, GGUF_ARRAY, GGUF_UINT64, GGUF_INT64, GGUF_FLOAT64 = 8, 9, 10, 11, 12

# ggml tensor types.
GGML_F32, GGML_F16, GGML_Q8_0 = 0, 1, 8
_TYPE_NAMES = {GGML_F32: "F32", GGML_F16: "F16", GGML_Q8_0: "Q8_0"}
# llama_ftype values for general.file_type.
_FILE_TYPE = {GGML_F32: 0, GGML_F16: 1, GGML_Q8_0: 7}

Q8_0_BLOCK = 32
Q8_0_BLOCK_BYTES = 34  # fp16 scale + 32 int8 codes


def quantize_q8_0(array: np.ndarray) -> bytes:
    """Quantise a float array to Q8_0 bytes (blocks of 32 along the
    flattened innermost dimension; the last axis must be a multiple
    of 32)."""
    arr = np.ascontiguousarray(array, dtype=np.float32)
    if arr.shape[-1] % Q8_0_BLOCK != 0:
        raise ValueError(
            f"Q8_0 needs innermost dim multiple of {Q8_0_BLOCK}, "
            f"got shape {arr.shape}")
    blocks = arr.reshape(-1, Q8_0_BLOCK)
    max_abs = np.abs(blocks).max(axis=1)
    scales = (max_abs / 127.0).astype(np.float32)
    # Avoid div-by-zero on all-zero blocks; codes are 0 either way.
    safe = np.where(scales > 0, scales, 1.0)
    codes = np.clip(np.rint(blocks / safe[:, None]), -127, 127).astype(np.int8)
    out = np.empty((blocks.shape[0], Q8_0_BLOCK_BYTES), dtype=np.uint8)
    out[:, :2] = scales.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = codes.view(np.uint8)
    return out.tobytes()


def dequantize_q8_0(data: bytes, shape: Sequence[int]) -> np.ndarray:
    """Inverse of quantize_q8_0; returns float32 array of ``shape``
    (PyTorch order)."""
    count = int(np.prod(shape)) if shape else 1
    if count % Q8_0_BLOCK != 0:
        raise ValueError(f"Q8_0 element count {count} not multiple of 32")
    raw = np.frombuffer(data, dtype=np.uint8)
    expected = (count // Q8_0_BLOCK) * Q8_0_BLOCK_BYTES
    if raw.size != expected:
        raise ValueError(f"Q8_0 data is {raw.size} bytes, expected {expected}")
    blocks = raw.reshape(-1, Q8_0_BLOCK_BYTES)
    scales = blocks[:, :2].copy().view(np.float16).reshape(-1).astype(np.float32)
    codes = blocks[:, 2:].copy().view(np.int8).astype(np.float32)
    return (codes * scales[:, None]).reshape(shape)


def permute_qk(weight: np.ndarray, n_head: int) -> np.ndarray:
    """Reorder Q/K projection rows from HF rotate-half RoPE layout to
    llama.cpp adjacent-pair layout (see module docstring).

    ``weight`` shape (n_head * head_dim, in_features); within each head
    the new row order is [0, hd/2, 1, hd/2+1, ..., hd/2-1, hd-1].
    """
    if weight.ndim != 2 or weight.shape[0] % n_head != 0:
        raise ValueError(f"cannot permute shape {weight.shape} for {n_head} heads")
    head_dim = weight.shape[0] // n_head
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim {head_dim} must be even")
    w = weight.reshape(n_head, 2, head_dim // 2, weight.shape[1])
    w = w.transpose(0, 2, 1, 3)
    return np.ascontiguousarray(w.reshape(weight.shape))


def _pack_string(s: str) -> bytes:
    encoded = s.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


_SCALAR_FORMATS = {
    GGUF_UINT8: "<B", GGUF_INT8: "<b", GGUF_UINT16: "<H", GGUF_INT16: "<h",
    GGUF_UINT32: "<I", GGUF_INT32: "<i", GGUF_FLOAT32: "<f", GGUF_BOOL: "<?",
    GGUF_UINT64: "<Q", GGUF_INT64: "<q", GGUF_FLOAT64: "<d",
}


def _infer_type(value: Any) -> int:
    if isinstance(value, bool):
        return GGUF_BOOL
    if isinstance(value, str):
        return GGUF_STRING
    if isinstance(value, int):
        return GGUF_INT32 if -(2 ** 31) <= value < 2 ** 31 else GGUF_INT64
    if isinstance(value, float):
        return GGUF_FLOAT32
    if isinstance(value, (list, tuple)):
        return GGUF_ARRAY
    raise TypeError(f"unsupported GGUF metadata value {value!r}")


def _pack_value(value: Any, gguf_type: int) -> bytes:
    if gguf_type == GGUF_STRING:
        return _pack_string(str(value))
    if gguf_type == GGUF_ARRAY:
        items = list(value)
        elem_type = _infer_type(items[0]) if items else GGUF_STRING
        if elem_type == GGUF_ARRAY:
            raise TypeError("nested GGUF arrays are not supported")
        out = [struct.pack("<IQ", elem_type, len(items))]
        out += [_pack_value(item, elem_type) for item in items]
        return b"".join(out)
    return struct.pack(_SCALAR_FORMATS[gguf_type], value)


class _TensorEntry:
    __slots__ = ("name", "gguf_dims", "ggml_type", "data", "offset")

    def __init__(self, name, gguf_dims, ggml_type, data):
        self.name, self.gguf_dims = name, gguf_dims
        self.ggml_type, self.data, self.offset = ggml_type, data, 0


class GGUFWriter:
    """Minimal GGUF v3 writer: add metadata + tensors, then write()."""

    def __init__(self, alignment: int = 32) -> None:
        if alignment <= 0 or alignment & (alignment - 1):
            raise ValueError("alignment must be a power of two")
        self.alignment = alignment
        self._metadata: List[Tuple[str, Any, int]] = []
        self._tensors: List[_TensorEntry] = []
        self._names = set()

    def add_metadata(self, key: str, value: Any,
                     gguf_type: Optional[int] = None) -> None:
        if any(k == key for k, _, _ in self._metadata):
            raise ValueError(f"duplicate metadata key {key!r}")
        self._metadata.append(
            (key, value, gguf_type if gguf_type is not None else _infer_type(value)))

    def add_tensor(self, name: str, array: np.ndarray,
                   ggml_type: int = GGML_F32) -> None:
        """Add a tensor given in PyTorch shape order; dims are stored
        reversed (innermost first) as GGUF requires, data row-major."""
        if name in self._names:
            raise ValueError(f"duplicate tensor {name!r}")
        arr = np.ascontiguousarray(array, dtype=np.float32)
        if ggml_type == GGML_F32:
            data = arr.tobytes()
        elif ggml_type == GGML_F16:
            data = arr.astype(np.float16).tobytes()
        elif ggml_type == GGML_Q8_0:
            data = quantize_q8_0(arr)
        else:
            raise ValueError(f"unsupported ggml type {ggml_type}")
        self._names.add(name)
        self._tensors.append(
            _TensorEntry(name, list(reversed(arr.shape)), ggml_type, data))

    def write(self, path: str) -> int:
        """Write the file; returns its size in bytes."""
        # Assign aligned offsets within the tensor-data section.
        offset = 0
        for tensor in self._tensors:
            offset = -(-offset // self.alignment) * self.alignment
            tensor.offset = offset
            offset += len(tensor.data)

        header = [struct.pack("<IIQQ", 0x46554747, 3,
                              len(self._tensors), len(self._metadata))]
        for key, value, gguf_type in self._metadata:
            header.append(_pack_string(key))
            header.append(struct.pack("<I", gguf_type))
            header.append(_pack_value(value, gguf_type))
        for tensor in self._tensors:
            header.append(_pack_string(tensor.name))
            header.append(struct.pack("<I", len(tensor.gguf_dims)))
            for dim in tensor.gguf_dims:
                header.append(struct.pack("<Q", dim))
            header.append(struct.pack("<IQ", tensor.ggml_type, tensor.offset))
        header_bytes = b"".join(header)
        data_start = -(-len(header_bytes) // self.alignment) * self.alignment

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(header_bytes)
            fh.write(b"\x00" * (data_start - len(header_bytes)))
            written = 0
            for tensor in self._tensors:
                if tensor.offset > written:
                    fh.write(b"\x00" * (tensor.offset - written))
                    written = tensor.offset
                fh.write(tensor.data)
                written += len(tensor.data)
        return data_start + written


def _as_numpy(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value.astype(np.float32, copy=False)
    detach = getattr(value, "detach", None)  # torch tensor, duck-typed
    if callable(detach):
        return value.detach().cpu().numpy().astype(np.float32, copy=False)
    return np.asarray(value, dtype=np.float32)


def export_llama_gguf(state_dict: Dict[str, Any], config: Any, tokenizer: Any,
                      out_path: str, quant: str = "f16",
                      name: str = DEFAULT_NAME, author: str = DEFAULT_AUTHOR,
                      description: str = DEFAULT_DESCRIPTION) -> Dict[str, Any]:
    """Export a NetSathiLM state_dict + ModelConfig + BPETokenizer to a
    llama-architecture GGUF file. ``quant`` is "f32", "f16" or "q8_0"
    (2-D weights use it; 1-D RMSNorm weights always stay F32, matching
    llama.cpp conversion practice). Returns a small report dict."""
    quant = quant.lower()
    weight_type = {"f32": GGML_F32, "f16": GGML_F16,
                   "q8_0": GGML_Q8_0}.get(quant)
    if weight_type is None:
        raise ValueError(f"quant must be f32/f16/q8_0, got {quant!r}")
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError(
            f"tokenizer vocab {tokenizer.vocab_size} != config vocab "
            f"{config.vocab_size}")

    writer = GGUFWriter(alignment=32)
    writer.add_metadata("general.architecture", "llama")
    writer.add_metadata("general.name", name)
    writer.add_metadata("general.author", author)
    writer.add_metadata("general.description", description)
    writer.add_metadata("general.file_type", _FILE_TYPE[weight_type], GGUF_UINT32)
    if weight_type == GGML_Q8_0:
        writer.add_metadata("general.quantization_version", 2, GGUF_UINT32)
    writer.add_metadata("general.alignment", 32, GGUF_UINT32)

    writer.add_metadata("llama.context_length", config.context_length, GGUF_UINT32)
    writer.add_metadata("llama.embedding_length", config.n_embd, GGUF_UINT32)
    writer.add_metadata("llama.block_count", config.n_layer, GGUF_UINT32)
    writer.add_metadata("llama.feed_forward_length", config.ffn_dim, GGUF_UINT32)
    writer.add_metadata("llama.attention.head_count", config.n_head, GGUF_UINT32)
    writer.add_metadata("llama.attention.head_count_kv", config.n_head_kv,
                        GGUF_UINT32)
    writer.add_metadata("llama.attention.layer_norm_rms_epsilon",
                        float(config.rms_eps), GGUF_FLOAT32)
    writer.add_metadata("llama.rope.freq_base", float(config.rope_theta),
                        GGUF_FLOAT32)
    writer.add_metadata("llama.rope.dimension_count", config.head_dim, GGUF_UINT32)
    writer.add_metadata("llama.vocab_size", config.vocab_size, GGUF_UINT32)

    writer.add_metadata("tokenizer.ggml.model", "gpt2")
    writer.add_metadata("tokenizer.ggml.pre", "gpt-2")
    writer.add_metadata("tokenizer.ggml.tokens", list(tokenizer.tokens))
    writer.add_metadata("tokenizer.ggml.token_type",
                        [int(t) for t in tokenizer.token_types()])
    writer.add_metadata("tokenizer.ggml.merges",
                        [f"{a} {b}" for a, b in tokenizer.merges])
    writer.add_metadata("tokenizer.ggml.bos_token_id", tokenizer.bos_id, GGUF_UINT32)
    writer.add_metadata("tokenizer.ggml.eos_token_id", tokenizer.eos_id, GGUF_UINT32)
    writer.add_metadata("tokenizer.ggml.padding_token_id", tokenizer.pad_id,
                        GGUF_UINT32)
    writer.add_metadata("tokenizer.ggml.unknown_token_id", tokenizer.unk_id,
                        GGUF_UINT32)
    writer.add_metadata("tokenizer.ggml.add_bos_token", True)
    writer.add_metadata("tokenizer.ggml.add_eos_token", False)

    def add(gguf_name: str, torch_key: str, n_head: Optional[int] = None) -> None:
        if torch_key not in state_dict:
            raise KeyError(f"state_dict is missing {torch_key!r}")
        arr = _as_numpy(state_dict[torch_key])
        if n_head is not None:
            arr = permute_qk(arr, n_head)
        ggml_type = weight_type if arr.ndim >= 2 else GGML_F32
        writer.add_tensor(gguf_name, arr, ggml_type)

    add("token_embd.weight", "token_embedding.weight")
    for i in range(config.n_layer):
        p, g = f"blocks.{i}", f"blk.{i}"
        add(f"{g}.attn_norm.weight", f"{p}.attn_norm.weight")
        add(f"{g}.attn_q.weight", f"{p}.attn.q_proj.weight", n_head=config.n_head)
        add(f"{g}.attn_k.weight", f"{p}.attn.k_proj.weight",
            n_head=config.n_head_kv)
        add(f"{g}.attn_v.weight", f"{p}.attn.v_proj.weight")
        add(f"{g}.attn_output.weight", f"{p}.attn.o_proj.weight")
        add(f"{g}.ffn_norm.weight", f"{p}.ffn_norm.weight")
        add(f"{g}.ffn_gate.weight", f"{p}.ffn.gate_proj.weight")
        add(f"{g}.ffn_up.weight", f"{p}.ffn.up_proj.weight")
        add(f"{g}.ffn_down.weight", f"{p}.ffn.down_proj.weight")
    add("output_norm.weight", "final_norm.weight")
    if not config.tie_embeddings:
        add("output.weight", "lm_head.weight")

    size = writer.write(out_path)
    return {"path": out_path, "bytes": size, "quant": quant,
            "tensors": len(writer._tensors),
            "metadata_keys": len(writer._metadata)}
