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


PAD_LOSS_MODES = ("all", "batch-only-ignore", "ignore")


def make_batches(examples, batch_size, pad_in, pad_out, shuffle=True, seed=0):
    """Build batches. The 4th element is a bool mask of in-range positions.

    ``in_range[b, t]`` is True for positions that belong to the original
    example (t < length). Positions after ``length`` are batch trailing PAD
    added only to make the batch rectangular.
    """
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
        in_range = torch.zeros((len(chunk), max_len), dtype=torch.bool)
        for b, ex in enumerate(chunk):
            L = ex["length"]
            inp[b, :L] = torch.tensor(ex["input"], dtype=torch.long)
            out[b, :L] = torch.tensor(ex["output"], dtype=torch.long)
            in_range[b, :L] = True
            if L > 1:
                # prev output W_{t-1}; position 0 gets BOS passed separately
                prev[b, 1:L] = torch.tensor(ex["output"][:-1], dtype=torch.long)
        batches.append((inp, out, prev, in_range))
    return batches


def loss_mask(out: torch.Tensor, in_range: torch.Tensor, pad_loss: str, pad_out: int) -> torch.Tensor:
    """Boolean mask of positions included in the training loss.

    - all: every position (output-stream PAD and batch trailing PAD included)
    - batch-only-ignore: only positions inside the original example (trailing PAD out)
    - ignore: positions inside the example whose target is not PAD (characters and EOS only)
    """
    if pad_loss == "all":
        return torch.ones_like(out, dtype=torch.bool)
    if pad_loss == "batch-only-ignore":
        return in_range
    if pad_loss == "ignore":
        return in_range & (out != pad_out)
    raise ValueError(f"unknown pad_loss: {pad_loss}")


def masked_cross_entropy(logits: torch.Tensor, out: torch.Tensor, mask: torch.Tensor):
    """Sum of CE over mask divided by the number of selected tokens."""
    ce = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), out.reshape(-1), reduction="none"
    ).view_as(out)
    count = int(mask.sum().item())
    if count == 0:
        return ce.sum() * 0.0, 0
    return (ce * mask).sum() / count, count


def main(argv: list[str] | None = None) -> None:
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
    ap.add_argument(
        "--pad-loss",
        choices=PAD_LOSS_MODES,
        default="all",
        help="loss over PAD positions: all (current), batch-only-ignore, ignore (characters and EOS only)",
    )
    args = ap.parse_args(argv)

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
        sums = {"cond": 0.0, "char": 0.0, "pad": 0.0, "trailing": 0.0}
        counts = {"cond": 0, "char": 0, "pad": 0, "trailing": 0}
        model.eval()
        with torch.no_grad():
            for inp, out, prev, in_range in make_batches(
                valid_ex, args.batch_size, pad_in, pad_out, shuffle=False
            ):
                inp, out, prev, in_range = (
                    inp.to(device), out.to(device), prev.to(device), in_range.to(device)
                )
                prev[:, 0] = bos_out
                logits = model(inp, prev)
                ce = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), out.reshape(-1), reduction="none"
                ).view_as(out)
                masks = {
                    "cond": loss_mask(out, in_range, args.pad_loss, pad_out),
                    "char": in_range & (out != pad_out),
                    "pad": in_range & (out == pad_out),
                    "trailing": ~in_range,
                }
                for key, mask in masks.items():
                    n = int(mask.sum().item())
                    sums[key] += float((ce * mask).sum().item())
                    counts[key] += n
        model.train()
        return {
            "loss": sums["cond"] / max(1, counts["cond"]),
            "tokens": counts["cond"],
            "char_loss": sums["char"] / counts["char"] if counts["char"] else None,
            "char_tokens": counts["char"],
            "pad_loss": sums["pad"] / counts["pad"] if counts["pad"] else None,
            "pad_tokens": counts["pad"],
            "trailing_loss": sums["trailing"] / counts["trailing"] if counts["trailing"] else None,
            "trailing_tokens": counts["trailing"],
        }

    history = []
    t0 = time.time()
    best_valid = float("inf")
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        running_tokens = 0
        for inp, out, prev, in_range in make_batches(
            train_ex, args.batch_size, pad_in, pad_out, shuffle=True, seed=args.seed + epoch
        ):
            inp, out, prev, in_range = (
                inp.to(device), out.to(device), prev.to(device), in_range.to(device)
            )
            prev[:, 0] = bos_out
            opt.zero_grad()
            logits = model(inp, prev)
            mask = loss_mask(out, in_range, args.pad_loss, pad_out)
            loss, n_tokens = masked_cross_entropy(logits, out, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            scheduler.step()
            running += loss.item() * n_tokens
            running_tokens += n_tokens
        train_loss = running / max(1, running_tokens)
        valid_metrics = evaluate_valid()
        valid_loss = valid_metrics["loss"]
        if valid_loss < best_valid:
            best_valid = valid_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "valid_loss": valid_loss,
            "valid_loss_tokens": valid_metrics["tokens"],
            "valid_char_loss": valid_metrics["char_loss"],
            "valid_char_tokens": valid_metrics["char_tokens"],
            "valid_pad_loss": valid_metrics["pad_loss"],
            "valid_pad_tokens": valid_metrics["pad_tokens"],
            "valid_trailing_pad_loss": valid_metrics["trailing_loss"],
            "valid_trailing_pad_tokens": valid_metrics["trailing_tokens"],
        })
        print(
            f"epoch {epoch:3d} train {train_loss:.4f} valid {valid_loss:.4f} "
            f"(char {valid_metrics['char_loss']:.4f} pad {valid_metrics['pad_loss']:.4f}) "
            f"elapsed {time.time()-t0:.1f}s",
            flush=True,
        )

    if best_state is not None:
        model.load_state_dict(best_state)
    elapsed = time.time() - t0

    ckpt = args.out_dir / f"{args.delay_prefix}_{args.delay}"
    ckpt.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, ckpt / "model.pt")
    config = {
        "delay": args.delay,
        "delay_prefix": args.delay_prefix,
        "pad_loss": args.pad_loss,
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
        "pad_loss": args.pad_loss,
        "device": device,
        "torch": torch.__version__,
        "platform": sys.platform,
        "elapsed_seconds": round(elapsed, 2),
        "train_sentences": len(train_ex),
        "valid_sentences": len(valid_ex),
        "best_valid_loss": best_valid,
        "final_train_loss": history[-1]["train_loss"],
        "final_valid_char_loss": history[-1]["valid_char_loss"],
        "final_valid_pad_loss": history[-1]["valid_pad_loss"],
        "history": history,
    }
    (ckpt / "train_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {ckpt} elapsed {elapsed:.1f}s best_valid {best_valid:.4f}")


if __name__ == "__main__":
    main()
