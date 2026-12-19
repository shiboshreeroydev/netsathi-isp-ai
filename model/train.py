"""Training loop for NetSathi v2.0 (from scratch, pure PyTorch).

NetSathi v2.0 -- ISP server management AI, developed and designed by
Shiboshree Roy.

AdamW + cosine LR with warmup, gradient clipping, AMP on CUDA
(bf16 when available, else fp16 + GradScaler), periodic val eval,
checkpoint + resume (model/optimizer/scheduler/RNG/step).

Data: a directory with train.jsonl / val.jsonl (rows
{"input": ..., "output": ...}) or explicit files. Each example is
tokenised as ``<bos>INPUT: {input}\\nOUTPUT:\\n{output}<eos>`` and the
loss is masked to the output span only, so the model learns to answer
given the prompt format the agent / GGUF backend also uses
(``INPUT: ...\\nOUTPUT:\\n``).

Kaggle notebook usage:
    !python -m model.train --data-dir data --preset micro \
        --steps 6000 --batch 32 --out-dir checkpoints/micro
Resume after a session restart:
    !python -m model.train --data-dir data --preset micro \
        --steps 6000 --batch 32 --out-dir checkpoints/micro \
        --resume checkpoints/micro/resume.pt
(the kaggle preset remains available as an optional scaling path)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

try:
    from .config import ModelConfig, count_params, get_preset
    from .tokenizer import BPETokenizer
    from .transformer import NetSathiLM
except ImportError:  # run as a loose script
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from model.config import ModelConfig, count_params, get_preset
    from model.tokenizer import BPETokenizer
    from model.transformer import NetSathiLM

PROMPT_TEMPLATE = "INPUT: {input}\nOUTPUT:\n"


def format_prompt(text: str) -> str:
    """Wrap a raw operator report in the training prompt format.
    No ``FAULT:`` prefix is forced: fault answers learn to start with
    it, identity answers (type="identity") do not."""
    return PROMPT_TEMPLATE.format(input=text)


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def encode_example(row: Dict[str, Any], tokenizer: BPETokenizer,
                   context_length: int) -> Optional[Tuple[List[int], List[int]]]:
    """Return (input_ids, labels) or None if the example exceeds the
    context (skipped rather than truncated mid-answer)."""
    if row.get("input") is not None and row.get("output") is not None:
        prompt_ids = [tokenizer.bos_id] + tokenizer.encode(
            PROMPT_TEMPLATE.format(input=row["input"]))
        output_ids = tokenizer.encode(row["output"]) + [tokenizer.eos_id]
        ids = prompt_ids + output_ids
        labels = [-100] * len(prompt_ids) + output_ids
    elif row.get("text"):
        ids = [tokenizer.bos_id] + tokenizer.encode(row["text"]) + [tokenizer.eos_id]
        labels = list(ids)
    else:
        return None
    if len(ids) > context_length or len(ids) < 2:
        return None
    return ids, labels


def encode_dataset(rows: Sequence[Dict[str, Any]], tokenizer: BPETokenizer,
                   context_length: int, return_types: bool = False):
    encoded, types, skipped = [], [], 0
    for row in rows:
        item = encode_example(row, tokenizer, context_length)
        if item is None:
            skipped += 1
        else:
            encoded.append(item)
            types.append(row.get("type") or row.get("fault") or "")
    if skipped:
        print(f"skipped {skipped}/{len(rows)} examples "
              f"(empty or longer than context {context_length})")
    if not encoded:
        raise ValueError("no usable training examples")
    return (encoded, types) if return_types else encoded


def make_batch(items: Sequence[Tuple[List[int], List[int]]], pad_id: int,
               device: torch.device):
    max_len = max(len(ids) for ids, _ in items)
    input_ids = torch.full((len(items), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(items), max_len), -100, dtype=torch.long)
    mask = torch.zeros((len(items), max_len), dtype=torch.long)
    for i, (ids, lab) in enumerate(items):
        input_ids[i, :len(ids)] = torch.tensor(ids)
        labels[i, :len(lab)] = torch.tensor(lab)
        mask[i, :len(ids)] = 1
    return (input_ids.to(device), labels.to(device), mask.to(device))


def save_bundle(out_dir: str, model: NetSathiLM, config: ModelConfig,
                tokenizer: BPETokenizer, step: int,
                val_loss: Optional[float] = None) -> None:
    """Write a loadable bundle: config.json + tokenizer.json +
    checkpoint.pt (model weights only)."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(config.to_dict(), fh, indent=2)
    tokenizer.save(os.path.join(out_dir, "tokenizer.json"))
    torch.save({"model": model.state_dict(), "config": config.to_dict(),
                "step": step, "val_loss": val_loss},
               os.path.join(out_dir, "checkpoint.pt"))


def save_resume(path: str, model, optimizer, scheduler, step, rng,
                config: ModelConfig) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "step": step, "rng_state": rng.getstate(),
                "config": config.to_dict(),
                "torch_rng_state": torch.get_rng_state()}, path)


@torch.no_grad()
def evaluate(model, data, batch_size, pad_id, device, max_batches=50) -> float:
    model.eval()
    losses, seen = 0.0, 0
    for start in range(0, min(len(data), max_batches * batch_size), batch_size):
        items = data[start:start + batch_size]
        input_ids, labels, mask = make_batch(items, pad_id, device)
        _, loss = model(input_ids, targets=labels, attention_mask=mask)
        losses += float(loss) * len(items)
        seen += len(items)
    model.train()
    return losses / max(seen, 1)


def train(data_dir: Optional[str] = None, preset: str = "micro",
          steps: int = 6000, batch_size: int = 32, out_dir: str = "checkpoints/micro",
          train_file: Optional[str] = None, val_file: Optional[str] = None,
          tokenizer_path: Optional[str] = None, vocab_size: Optional[int] = None,
          lr: float = 3e-4, min_lr_ratio: float = 0.1, warmup_steps: int = 200,
          weight_decay: float = 0.1, grad_clip: float = 1.0, seed: int = 42,
          device: Optional[str] = None, log_every: int = 20,
          eval_every: int = 500, save_every: int = 500,
          resume: Optional[str] = None,
          config_overrides: Optional[Dict[str, Any]] = None,
          max_examples: Optional[int] = None,
          identity_repeat: Optional[int] = None,
          type_weights: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    # identity_repeat=None means: 12 for the micro preset (identity is
    # only ~468/57000 rows; a 1M model will not learn "who are you"
    # at natural frequency), 1 otherwise. type_weights maps a row
    # "type" (or fault slug) to an oversampling repeat count, e.g.
    # {"identity": 12, "symptom": 2}; identity_repeat is shorthand
    # for the identity entry.
    """Train and return a history dict. Usable from CLI, notebook, smoke."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    if train_file is None:
        if not data_dir:
            raise ValueError("pass data_dir or train_file")
        train_file = os.path.join(data_dir, "train.jsonl")
    if val_file is None and data_dir:
        candidate = os.path.join(data_dir, "val.jsonl")
        val_file = candidate if os.path.exists(candidate) else None
    train_rows = read_jsonl(train_file)
    if max_examples:
        train_rows = train_rows[:max_examples]
    val_rows = read_jsonl(val_file) if val_file else []
    print(f"train rows={len(train_rows)} val rows={len(val_rows)} device={dev}")

    # Tokenizer: explicit path > existing bundle tokenizer > train fresh
    # on the training corpus (input+output text).
    existing_tok = os.path.join(out_dir, "tokenizer.json")
    if tokenizer_path:
        tokenizer = BPETokenizer.load(tokenizer_path)
    elif os.path.exists(existing_tok):
        tokenizer = BPETokenizer.load(existing_tok)
    else:
        if vocab_size is None:
            vocab_size = get_preset(preset).vocab_size
        print(f"training BPE tokenizer (target vocab {vocab_size}) ...")
        texts = [PROMPT_TEMPLATE.format(input=r["input"]) + r["output"]
                 if r.get("input") and r.get("output") else r.get("text", "")
                 for r in train_rows]
        tokenizer = BPETokenizer.train(texts, vocab_size=vocab_size)
    print(f"tokenizer vocab={tokenizer.vocab_size} merges={len(tokenizer.merges)}")

    config = get_preset(preset)
    config = config.copy(vocab_size=tokenizer.vocab_size,
                         **(config_overrides or {}))
    print(f"preset={preset} params={count_params(config):,} "
          f"ctx={config.context_length} layers={config.n_layer} "
          f"d={config.n_embd} heads={config.n_head}/{config.n_head_kv} "
          f"ffn={config.ffn_dim}")

    train_data, train_types = encode_dataset(
        train_rows, tokenizer, config.context_length, return_types=True)
    weights = dict(type_weights or {})
    if identity_repeat is None:
        identity_repeat = 12 if preset == "micro" else 1
    if identity_repeat and identity_repeat > 1:
        weights.setdefault("identity", identity_repeat)
    if any(w > 1 for w in weights.values()):
        before = len(train_data)
        pool, pool_types = [], []
        for item, typ in zip(train_data, train_types):
            repeat = max(1, int(weights.get(typ, 1)))
            pool.extend([item] * repeat)
            pool_types.extend([typ] * repeat)
        train_data, train_types = pool, pool_types
        from collections import Counter
        print(f"oversampling weights={weights}: pool {before} -> "
              f"{len(train_data)} (identity in pool: "
              f"{Counter(train_types)['identity']})")
    val_data = (encode_dataset(val_rows, tokenizer, config.context_length)
                if val_rows else [])
    avg_len = sum(len(ids) for ids, _ in train_data) / len(train_data)
    print(f"encoded train={len(train_data)} val={len(val_data)} "
          f"avg_len={avg_len:.1f} tokens")

    os.makedirs(out_dir, exist_ok=True)
    tokenizer.save(os.path.join(out_dir, "tokenizer.json"))
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(config.to_dict(), fh, indent=2)
    model = NetSathiLM(config).to(dev)
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95))

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(steps - warmup_steps, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_at)
    use_amp = dev.type == "cuda"
    amp_dtype = (torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported()
                 else torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    start_step = 0
    if resume:
        resume_path = (os.path.join(resume, "resume.pt")
                       if os.path.isdir(resume) else resume)
        state = torch.load(resume_path, map_location=dev, weights_only=False)
        model.load_state_dict(state["model"])
        if "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            rng.setstate(state["rng_state"])
        start_step = int(state.get("step", 0))
        print(f"resumed from {resume_path} at step {start_step}")

    history: List[Tuple[int, float]] = []
    running, running_n, tokens_seen = 0.0, 0, 0
    started = time.time()
    model.train()
    def batch_stream():
        while True:
            order = list(range(len(train_data)))
            rng.shuffle(order)
            batches = []
            window = batch_size * 50
            for start in range(0, len(order), window):
                chunk = sorted(order[start:start + window],
                               key=lambda i: len(train_data[i][0]))
                batches.extend(chunk[i:i + batch_size]
                               for i in range(0, len(chunk), batch_size))
            rng.shuffle(batches)
            for batch_idx in batches:
                if len(batch_idx) == batch_size:
                    yield [train_data[i] for i in batch_idx]

    stream = batch_stream()
    for step in range(start_step, steps):
        items = next(stream)
        input_ids, labels, mask = make_batch(items, tokenizer.pad_id, dev)
        tokens_seen += int(mask.sum())
        with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
            _, loss = model(input_ids, targets=labels, attention_mask=mask)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        running += float(loss.detach())
        running_n += 1

        done = step + 1
        if done % log_every == 0 or done == steps:
            avg = running / max(running_n, 1)
            history.append((done, avg))
            elapsed = time.time() - started
            print(f"step {done}/{steps} loss {avg:.4f} "
                  f"lr {optimizer.param_groups[0]['lr']:.2e} "
                  f"{tokens_seen / max(elapsed, 1e-9):,.0f} tok/s")
            running, running_n = 0.0, 0
        if val_data and eval_every and done % eval_every == 0:
            val_loss = evaluate(model, val_data, batch_size,
                                tokenizer.pad_id, dev)
            print(f"step {done} val_loss {val_loss:.4f}")
        if save_every and done % save_every == 0 and done < steps:
            save_bundle(out_dir, model, config, tokenizer, done)
            save_resume(os.path.join(out_dir, "resume.pt"), model, optimizer,
                        scheduler, done, rng, config)
            print(f"checkpoint saved at step {done} -> {out_dir}")

    val_loss = (evaluate(model, val_data, batch_size, tokenizer.pad_id, dev)
                if val_data else None)
    save_bundle(out_dir, model, config, tokenizer, steps, val_loss)
    save_resume(os.path.join(out_dir, "resume.pt"), model, optimizer,
                scheduler, steps, rng, config)
    print(f"done steps={steps} val_loss={val_loss} bundle -> {out_dir}")
    return {"history": history, "val_loss": val_loss, "steps": steps,
            "out_dir": out_dir, "config": config.to_dict(),
            "vocab_size": tokenizer.vocab_size,
            "params": count_params(config)}


def main() -> None:
    p = argparse.ArgumentParser(description="Train NetSathi v2.0 from scratch")
    p.add_argument("--data-dir", default=None,
                   help="dir with train.jsonl/val.jsonl")
    p.add_argument("--train-file", default=None)
    p.add_argument("--val-file", default=None)
    p.add_argument("--preset", default="micro",
                   choices=["micro", "tiny", "kaggle"])
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--out-dir", default="checkpoints/micro")
    p.add_argument("--tokenizer", default=None, help="existing tokenizer.json")
    p.add_argument("--vocab-size", type=int, default=None,
                   help="tokenizer vocab (default: preset vocab)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--resume", default=None,
                   help="resume.pt file or bundle dir containing it")
    p.add_argument("--max-examples", type=int, default=None)
    p.add_argument("--identity-repeat", type=int, default=None,
                   help="oversample type=identity rows this many times "
                        "(default: 12 for micro, 1 otherwise)")
    p.add_argument("--type-weight", action="append", default=[],
                   metavar="TYPE=N",
                   help="oversample rows of this type N times; repeatable, "
                        "e.g. --type-weight symptom=2")
    args = p.parse_args()
    train(data_dir=args.data_dir, preset=args.preset, steps=args.steps,
          batch_size=args.batch, out_dir=args.out_dir,
          train_file=args.train_file, val_file=args.val_file,
          tokenizer_path=args.tokenizer, vocab_size=args.vocab_size,
          lr=args.lr, warmup_steps=args.warmup_steps,
          weight_decay=args.weight_decay, grad_clip=args.grad_clip,
          seed=args.seed, device=args.device, log_every=args.log_every,
          eval_every=args.eval_every, save_every=args.save_every,
          resume=args.resume, max_examples=args.max_examples,
          identity_repeat=args.identity_repeat,
          type_weights={k: int(v) for k, v in
                        (item.split("=", 1) for item in args.type_weight)})


if __name__ == "__main__":
    main()
