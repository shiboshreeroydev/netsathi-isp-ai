"""Export a NetSathi v2.0 checkpoint bundle to GGUF (F16 / Q8_0).

NetSathi v2.0 -- ISP server management AI, developed and designed by
Shiboshree Roy.

    python -m export.export_gguf --checkpoint checkpoints/kaggle \
        --out checkpoints/netsathi-v2 --quant both
writes netsathi-v2-f16.gguf and netsathi-v2-q8_0.gguf, loadable by
llama.cpp / Ollama (``ollama create netsathi -f Modelfile`` with
``FROM ./netsathi-v2-q8_0.gguf``). Identity metadata defaults to
general.name="NetSathi v2.0", general.author="Shiboshree Roy".
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from export.gguf_writer import (DEFAULT_AUTHOR, DEFAULT_DESCRIPTION,  # noqa: E402
                                DEFAULT_NAME, export_llama_gguf)
from model.config import ModelConfig  # noqa: E402
from model.tokenizer import BPETokenizer  # noqa: E402


def load_checkpoint(checkpoint: str):
    """Return (state_dict, config, tokenizer) from a bundle dir or a
    checkpoint.pt with config.json/tokenizer.json siblings."""
    if os.path.isdir(checkpoint):
        bundle_dir = checkpoint
        ckpt_path = os.path.join(checkpoint, "checkpoint.pt")
    else:
        bundle_dir = os.path.dirname(os.path.abspath(checkpoint))
        ckpt_path = checkpoint
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config_data = state.get("config")
    if config_data is None:
        with open(os.path.join(bundle_dir, "config.json"),
                  encoding="utf-8") as fh:
            config_data = json.load(fh)
    config = ModelConfig.from_dict(config_data)
    tokenizer = BPETokenizer.load(os.path.join(bundle_dir, "tokenizer.json"))
    return state["model"], config, tokenizer


def export_checkpoint(checkpoint: str, out: str, quant: str = "both",
                      name: str = DEFAULT_NAME, author: str = DEFAULT_AUTHOR,
                      description: str = DEFAULT_DESCRIPTION) -> List[Dict]:
    state_dict, config, tokenizer = load_checkpoint(checkpoint)
    quants = ["f16", "q8_0"] if quant == "both" else [quant]
    reports = []
    for q in quants:
        if quant == "both":
            base = out[:-5] if out.endswith(".gguf") else out
            path = f"{base}-{q}.gguf"
        else:
            path = out
        report = export_llama_gguf(state_dict, config, tokenizer, path,
                                   quant=q, name=name, author=author,
                                   description=description)
        print(f"wrote {report['path']} ({report['bytes']:,} bytes, "
              f"{report['tensors']} tensors, quant={q})")
        reports.append(report)
    return reports


def main() -> None:
    p = argparse.ArgumentParser(description="Export NetSathi v2.0 to GGUF")
    p.add_argument("--checkpoint", required=True,
                   help="bundle dir or checkpoint.pt")
    p.add_argument("--out", required=True,
                   help="output .gguf path (with --quant both, a base "
                        "path; -f16.gguf / -q8_0.gguf are appended)")
    p.add_argument("--quant", default="both",
                   choices=["f32", "f16", "q8_0", "both"])
    p.add_argument("--name", default=DEFAULT_NAME)
    p.add_argument("--author", default=DEFAULT_AUTHOR)
    p.add_argument("--description", default=DEFAULT_DESCRIPTION)
    args = p.parse_args()
    export_checkpoint(args.checkpoint, args.out, quant=args.quant,
                      name=args.name, author=args.author,
                      description=args.description)


if __name__ == "__main__":
    main()
