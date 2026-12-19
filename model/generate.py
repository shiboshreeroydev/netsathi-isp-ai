"""Load a NetSathi v2.0 bundle and generate diagnoses.

NetSathi v2.0 -- ISP server management AI, developed and designed by
Shiboshree Roy.

Public API (also used duck-typed by agent/inference.py):
    bundle = load_bundle("checkpoints/kaggle")       # or checkpoint.pt
    text = generate_text(bundle, "router reboot hocche, CPU 100%")
``generate_text`` wraps a raw report in the training prompt format
(``INPUT: ...\\nOUTPUT:\\n``) and returns the completion (fault
answers start with ``FAULT:`` because training data does; identity
answers do not, so no prefix is forced). Pass ``raw=True`` (or a prompt already
starting with ``INPUT:``) to use the prompt verbatim and get only the
completion.

CLI:
    python -m model.generate --checkpoint checkpoints/kaggle \
        --prompt "OLT port down, 32 ONU offline" --temperature 0.2
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from typing import Optional

import torch

try:
    from .config import ModelConfig
    from .tokenizer import BPETokenizer
    from .train import format_prompt
    from .transformer import NetSathiLM
except ImportError:  # run as a loose script
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from model.config import ModelConfig
    from model.tokenizer import BPETokenizer
    from model.train import format_prompt
    from model.transformer import NetSathiLM


@dataclass
class Bundle:
    model: NetSathiLM
    tokenizer: BPETokenizer
    config: ModelConfig
    device: torch.device
    step: int = 0


def load_bundle(path: str, device: Optional[str] = None) -> Bundle:
    """Load a bundle directory (config.json + tokenizer.json +
    checkpoint.pt) or a checkpoint.pt file with those siblings."""
    if os.path.isdir(path):
        bundle_dir, ckpt_path = path, os.path.join(path, "checkpoint.pt")
    else:
        bundle_dir, ckpt_path = os.path.dirname(os.path.abspath(path)), path
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    state = torch.load(ckpt_path, map_location=dev, weights_only=False)
    config_data = state.get("config")
    if config_data is None:
        with open(os.path.join(bundle_dir, "config.json"),
                  encoding="utf-8") as fh:
            config_data = json.load(fh)
    config = ModelConfig.from_dict(config_data)
    tokenizer = BPETokenizer.load(os.path.join(bundle_dir, "tokenizer.json"))
    model = NetSathiLM(config).to(dev)
    model.load_state_dict(state["model"])
    model.eval()
    return Bundle(model=model, tokenizer=tokenizer, config=config,
                  device=dev, step=int(state.get("step", 0)))


def generate_text(bundle: Bundle, prompt: str, max_new_tokens: int = 256,
                  temperature: float = 0.2, top_k: int = 40,
                  raw: bool = False) -> str:
    """Generate a diagnosis for ``prompt`` (see module docstring)."""
    wrapped = not raw and not prompt.startswith("INPUT:")
    full_prompt = format_prompt(prompt) if wrapped else prompt
    ids = [bundle.tokenizer.bos_id] + bundle.tokenizer.encode(full_prompt)
    # Keep the tail if the prompt alone exceeds the context.
    ids = ids[-bundle.config.context_length:]
    idx = torch.tensor([ids], dtype=torch.long, device=bundle.device)
    out = bundle.model.generate_ids(
        idx, max_new_tokens=max_new_tokens, temperature=temperature,
        top_k=top_k, eos_id=bundle.tokenizer.eos_id)
    completion_ids = out[0, len(ids):].tolist()
    completion = bundle.tokenizer.decode(completion_ids, skip_special=True)
    return completion


# Alias some callers look for.
generate = generate_text


def main() -> None:
    p = argparse.ArgumentParser(description="Generate with NetSathi v2.0")
    p.add_argument("--checkpoint", required=True,
                   help="bundle dir or checkpoint.pt")
    p.add_argument("--prompt", required=True)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--raw", action="store_true",
                   help="use prompt verbatim, print only the completion")
    p.add_argument("--device", default=None)
    args = p.parse_args()
    bundle = load_bundle(args.checkpoint, device=args.device)
    print(generate_text(bundle, args.prompt,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature, top_k=args.top_k,
                        raw=args.raw))


if __name__ == "__main__":
    main()
