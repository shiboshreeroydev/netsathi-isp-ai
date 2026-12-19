#!/usr/bin/env python3
"""CPU smoke train for NetSathi v2.0: MICRO preset (~1M params,
the primary deliverable), data subset, then
generate a sample and export + verify GGUF F16 and Q8_0.

NetSathi v2.0 -- ISP server management AI, developed and designed by
Shiboshree Roy.

    python scripts/smoke_train.py            # defaults: 700 steps
Outputs land in checkpoints/smoke/ (bundle + .gguf files +
smoke_report.json). This proves the pipeline end to end on CPU; it is
a fully trained model -- the real run trains micro on all 60k
examples (identity rows oversampled x12); kaggle preset is an
optional larger scaling path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from export.export_gguf import export_checkpoint          # noqa: E402
from export.gguf_reader import read_gguf                  # noqa: E402
from model.generate import generate_text, load_bundle     # noqa: E402
from model.train import train                             # noqa: E402


def default_data_file() -> str:
    v2 = os.path.join(ROOT, "data", "train.jsonl")
    if os.path.exists(v2):
        return v2
    return os.path.join(os.path.dirname(ROOT), "netsathi-isp-ai",
                        "data", "sample.jsonl")


def main() -> None:
    p = argparse.ArgumentParser(description="NetSathi v2.0 CPU smoke train")
    p.add_argument("--data-file", default=None)
    p.add_argument("--examples", type=int, default=8000)
    p.add_argument("--steps", type=int, default=700)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--vocab-size", type=int, default=2048)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out-dir", default=os.path.join(ROOT, "checkpoints", "smoke"))
    p.add_argument("--deliver-dir",
                   default=os.path.expanduser(
                       "~/workspace/your_files/netsathi-isp-ai-v2"),
                   help="also copy the .gguf files here for hand-off")
    args = p.parse_args()

    data_file = args.data_file or default_data_file()
    print(f"smoke data: {data_file} (first {args.examples} examples)")
    started = time.time()
    result = train(train_file=data_file, preset="micro", steps=args.steps,
                   batch_size=args.batch, out_dir=args.out_dir,
                   vocab_size=args.vocab_size, lr=args.lr, warmup_steps=20,
                   log_every=10, eval_every=0, save_every=100,
                   max_examples=args.examples, device="cpu")
    history = result["history"]
    first_loss = history[0][1] if history else None
    last_loss = history[-1][1] if history else None
    print(f"loss first_logged={first_loss:.4f} last_logged={last_loss:.4f} "
          f"train_seconds={time.time() - started:.1f}")

    bundle = load_bundle(args.out_dir, device="cpu")
    prompts = [
        "What is your name?",
        "tomar nam ki?",
        "Who developed you?",
        "Router reboots every few days, CPU 100%, memory leak suspected",
    ]
    samples = {}
    for prompt in prompts:
        sample = generate_text(bundle, prompt, max_new_tokens=110,
                               temperature=0.0)
        samples[prompt] = sample
        print(f"--- sample (greedy) for: {prompt!r}\n{sample}\n---")
    prompt, sample = prompts[-1], samples[prompts[-1]]

    reports = export_checkpoint(
        args.out_dir, os.path.join(args.out_dir, "netsathi-v2.0-micro"),
        quant="both")
    verification = {}
    for report in reports:
        gguf = read_gguf(report["path"])
        meta = gguf.metadata
        assert meta["general.name"] == "NetSathi v2.0"
        assert meta["general.author"] == "Shiboshree Roy"
        assert meta["general.architecture"] == "llama"
        assert meta["tokenizer.ggml.model"] == "gpt2"
        with open(report["path"], "rb") as fh:
            sha256 = hashlib.sha256(fh.read()).hexdigest()
        verification[report["quant"]] = {
            "path": report["path"], "bytes": report["bytes"],
            "sha256": sha256,
            "tensors": len(gguf.tensor_infos),
            "vocab": len(meta["tokenizer.ggml.tokens"]),
            "merges": len(meta["tokenizer.ggml.merges"]),
            "general.name": meta["general.name"],
            "general.author": meta["general.author"],
        }
        print(f"verified {report['path']}: {len(gguf.tensor_infos)} tensors, "
              f"vocab={verification[report['quant']]['vocab']}, "
              f"name={meta['general.name']!r} author={meta['general.author']!r}")

    summary = {
        "data_file": data_file, "examples": args.examples,
        "steps": args.steps, "batch": args.batch,
        "vocab_size": result["vocab_size"], "params": result["params"],
        "first_logged_loss": first_loss, "last_logged_loss": last_loss,
        "history": history, "samples": samples,
        "gguf": verification,
        "note": "CPU smoke only -- pipeline proof, not a trained model.",
    }
    report_path = os.path.join(args.out_dir, "smoke_report.json")
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(f"smoke report -> {report_path}")
    if args.deliver_dir:
        os.makedirs(args.deliver_dir, exist_ok=True)
        for report in reports:
            dest = os.path.join(args.deliver_dir,
                                os.path.basename(report["path"]))
            shutil.copyfile(report["path"], dest)
            print(f"delivered copy -> {dest}")
        shutil.copyfile(report_path,
                        os.path.join(args.deliver_dir, "smoke_report.json"))


if __name__ == "__main__":
    main()
