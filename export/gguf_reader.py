"""GGUF v3 reader for NetSathi v2.0 (verification / round-trip tool).

NetSathi v2.0 -- ISP server management AI, developed and designed by
Shiboshree Roy.

Parses the format written by ``gguf_writer.py`` (and any GGUF v2/v3
file using the metadata/tensor types we support): header, metadata
key-values of every GGUF type, tensor infos, and tensor data
dequantised to float32 numpy arrays in PyTorch shape order
(GGUF stores dims innermost-first; we reverse them back).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence

import numpy as np

try:
    from .gguf_writer import (GGML_F16, GGML_F32, GGML_Q8_0, Q8_0_BLOCK,
                              Q8_0_BLOCK_BYTES, dequantize_q8_0)
except ImportError:  # run as a loose module
    from gguf_writer import (GGML_F16, GGML_F32, GGML_Q8_0, Q8_0_BLOCK,
                             Q8_0_BLOCK_BYTES, dequantize_q8_0)

_TYPE_FORMATS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
                 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_TYPE_SIZES = {t: struct.calcsize(f) for t, f in _TYPE_FORMATS.items()}


@dataclass
class TensorInfo:
    name: str
    gguf_dims: List[int]      # as stored: innermost first
    ggml_type: int
    offset: int               # relative to tensor-data section start

    @property
    def shape(self) -> List[int]:
        """Shape in PyTorch order."""
        return list(reversed(self.gguf_dims))

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.gguf_dims:
            n *= d
        return n

    @property
    def n_bytes(self) -> int:
        if self.ggml_type == GGML_F32:
            return 4 * self.n_elements
        if self.ggml_type == GGML_F16:
            return 2 * self.n_elements
        if self.ggml_type == GGML_Q8_0:
            return (self.n_elements // Q8_0_BLOCK) * Q8_0_BLOCK_BYTES
        raise ValueError(f"unsupported ggml tensor type {self.ggml_type}")


@dataclass
class GGUFFile:
    version: int
    metadata: Dict[str, Any]
    tensor_infos: List[TensorInfo]
    tensors: Dict[str, np.ndarray] = field(default_factory=dict)
    alignment: int = 32
    data_start: int = 0


class _Cursor:
    def __init__(self, data: bytes) -> None:
        self.data, self.pos = data, 0

    def take(self, fmt: str) -> tuple:
        size = struct.calcsize(fmt)
        values = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += size
        return values

    def string(self) -> str:
        (length,) = self.take("<Q")
        raw = self.data[self.pos:self.pos + length]
        if len(raw) != length:
            raise ValueError("truncated GGUF string")
        self.pos += length
        return raw.decode("utf-8")

    def value(self, gguf_type: int) -> Any:
        if gguf_type == 8:  # STRING
            return self.string()
        if gguf_type == 9:  # ARRAY
            elem_type, count = self.take("<IQ")
            return [self.value(elem_type) for _ in range(count)]
        fmt = _TYPE_FORMATS.get(gguf_type)
        if fmt is None:
            raise ValueError(f"unsupported GGUF metadata type {gguf_type}")
        return self.take(fmt)[0]


def read_gguf(path: str, load_tensors: bool = True) -> GGUFFile:
    """Parse a GGUF file. With ``load_tensors`` (default) every tensor
    is dequantised to a float32 numpy array in ``.tensors`` keyed by
    name; otherwise only metadata + tensor infos are returned."""
    with open(path, "rb") as fh:
        data = fh.read()
    cur = _Cursor(data)
    magic, version, tensor_count, kv_count = cur.take("<IIQQ")
    if magic != 0x46554747:
        raise ValueError(f"bad GGUF magic {magic:#x} in {path}")
    if version not in (2, 3):
        raise ValueError(f"unsupported GGUF version {version} in {path}")

    metadata: Dict[str, Any] = {}
    for _ in range(kv_count):
        key = cur.string()
        (gguf_type,) = cur.take("<I")
        metadata[key] = cur.value(gguf_type)

    infos: List[TensorInfo] = []
    for _ in range(tensor_count):
        name = cur.string()
        (n_dims,) = cur.take("<I")
        dims = [cur.take("<Q")[0] for _ in range(n_dims)]
        ggml_type, offset = cur.take("<IQ")
        infos.append(TensorInfo(name, dims, ggml_type, offset))

    alignment = int(metadata.get("general.alignment", 32))
    data_start = -(-cur.pos // alignment) * alignment

    tensors: Dict[str, np.ndarray] = {}
    if load_tensors:
        for info in infos:
            start = data_start + info.offset
            raw = data[start:start + info.n_bytes]
            if len(raw) != info.n_bytes:
                raise ValueError(f"truncated tensor {info.name!r} in {path}")
            if info.ggml_type == GGML_F32:
                arr = np.frombuffer(raw, dtype=np.float32).reshape(info.shape)
            elif info.ggml_type == GGML_F16:
                arr = (np.frombuffer(raw, dtype=np.float16)
                       .astype(np.float32).reshape(info.shape))
            elif info.ggml_type == GGML_Q8_0:
                arr = dequantize_q8_0(raw, info.shape)
            else:
                raise ValueError(
                    f"unsupported ggml tensor type {info.ggml_type} "
                    f"for {info.name!r}")
            tensors[info.name] = np.array(arr, dtype=np.float32)
    return GGUFFile(version=version, metadata=metadata, tensor_infos=infos,
                    tensors=tensors, alignment=alignment,
                    data_start=data_start)
