#!/usr/bin/env python3
"""Train the small DSM Transformer for one delay and save a checkpoint directory."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hello_dsm.model import DSMTransformer  # noqa: E402


def load_examples(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def make_batches(examples, batch_size, pad_in, pad_out, shuffle=True, seed=0):
    idx = list(range(len(examples)))
    if shuffle:
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(len(examples), generator=g).tolist()
    batches = []
    for i in range(0, len(idx), batch_size):
        chunk = [examples[j] for j in idx[i:i + batch_size]]
        max_len = max(ex["length"] for ex in chunk)
        inp = torch.full((len(chunk), max_len), pad_in, dtype=torch.long)
        out = torch.full((len(chunk), max_len), pad_out, dtype=torch.long)
        prev = torch.full((len(chunk), max_len), pad_out, dtype=torch.long)
        for b, ex in enumerate(chunk):
            L = ex["length"]
            inp[b, :L] = torch.tensor(ex["input"], dtype=torch.long)
            out[b, :L] = torch.tensor(ex["output"], dtype=torch.long)
            if L > 1:
                # prev output W_{t-1}; position 0 gets BOS passed separately
                prev[b, 1:L] = torch.tensor(ex["output"][:-1], dtype=torch.long)
        batches.append((inp, out, prev))
    return batches


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delay", type=int, required=True)
    ap.add_argument("--delay-prefix", default="delay", help="dataset subdir prefix: delay_{d} or start_{s}")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "checkpoints")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--d-ff", type=int, default=1024)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    delay_dir = args.data_dir / f"{args.delay_prefix}_{args.delay}"
    vocab = json.loads((args.data_dir / "vocab.json").read_text(encoding="utf-8"))
    train_ex = load_examples(delay_dir / "train.json")
    valid_ex = load_examples(delay_dir / "valid.json")

    pad_in = vocab["pad_in"]
    pad_out = vocab["pad_out"]
    bos_out = vocab["bos_out"]

    model = DSMTransformer(
        input_vocab_size=len(vocab["input"]),
        output_vocab_size=len(vocab["output"]),
        d_model=args.d_model,
        n_layers=args.layers,
        n_heads=args.heads,
        d_ff=args.d_ff,
        max_len=args.max_len,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    steps_per_epoch = math.ceil(len(train_ex) / args.batch_size)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: min(1.0, (step + 1) / max(1, 5 * steps_per_epoch)) * (
            0.5 * (1 + math.cos(math.pi * min(1.0, step / max(1, args.epochs * steps_per_epoch))))
        )
    )

    def evaluate_valid():
        model.eval()
        total_loss = 0.0
        total_tokens = 0
        with torch.no_grad():
            for inp, out, prev in make_batches(valid_ex, args.batch_size, pad_in, pad_out, shuffle=False):
                inp, out, prev = inp.to(device), out.to(device), prev.to(device)
                prev[:, 0] = bos_out
                logits = model(inp, prev)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), out.reshape(-1), reduction="sum")
                total_loss += loss.item()
                total_tokens += out.numel()
        model.train()
        return total_loss / max(1, total_tokens)

    history = []
    t0 = time.time()
    best_valid = float("inf")
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        running_tokens = 0
        for inp, out, prev in make_batches(
            train_ex, args.batch_size, pad_in, pad_out, shuffle=True, seed=args.seed + epoch
        ):
            inp, out, prev = inp.to(device), out.to(device), prev.to(device)
            prev[:, 0] = bos_out
            opt.zero_grad()
            logits = model(inp, prev)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), out.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            scheduler.step()
            running += loss.item() * out.numel()
            running_tokens += out.numel()
        train_loss = running / max(1, running_tokens)
        valid_loss = evaluate_valid()
        if valid_loss < best_valid:
            best_valid = valid_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append({"epoch": epoch, "train_loss": train_loss, "valid_loss": valid_loss})
        print(f"epoch {epoch:3d} train {train_loss:.4f} valid {valid_loss:.4f} elapsed {time.time()-t0:.1f}s", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    elapsed = time.time() - t0

    ckpt = args.out_dir / f"{args.delay_prefix}_{args.delay}"
    ckpt.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, ckpt / "model.pt")
    config = {
        "delay": args.delay,
        "delay_prefix": args.delay_prefix,
        "input_vocab_size": len(vocab["input"]),
        "output_vocab_size": len(vocab["output"]),
        "d_model": args.d_model,
        "n_layers": args.layers,
        "n_heads": args.heads,
        "d_ff": args.d_ff,
        "max_len": args.max_len,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "device": device,
    }
    (ckpt / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    (ckpt / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    (ckpt / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    log = {
        "delay": args.delay,
        "delay_prefix": args.delay_prefix,
        "device": device,
        "torch": torch.__version__,
        "platform": sys.platform,
        "elapsed_seconds": round(elapsed, 2),
        "train_sentences": len(train_ex),
        "valid_sentences": len(valid_ex),
        "best_valid_loss": best_valid,
        "final_train_loss": history[-1]["train_loss"],
        "history": history,
    }
    (ckpt / "train_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {ckpt} elapsed {elapsed:.1f}s best_valid {best_valid:.4f}")


if __name__ == "__main__":
    main()
