#!/usr/bin/env python3
"""Count output tokens, PAD and batch trailing PAD for the reverse task.

Counts are measured for the reverse (reading) task, per split and delay, before
any training. Batch trailing PAD uses the same batch size (64) and batch order
as ``scripts/train.py``'s ``make_batches``. For train (shuffled) the reported
representative is epoch 1 (seed 20261228 + 1 = 20261229); the mean over epochs
1..15 is also recorded because the shuffle depends on the epoch.

Writes results/pad_loss_counts.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train import make_batches, load_examples  # noqa: E402

DELAYS = [0, 1, 2, 4, 8]
BATCH_SIZE = 64
SEED = 20261228
EPOCHS = 15


def stream_counts(examples, vocab):
    pad_out = vocab["pad_out"]
    epad_out = vocab["epad_out"]
    eos_out = vocab["eos_out"]
    total_len = sum(ex["length"] for ex in examples)
    pad = 0
    epad = 0
    eos = 0
    chars = 0
    for ex in examples:
        for t in ex["output"]:
            if t == pad_out:
                pad += 1
            elif t == epad_out:
                epad += 1
            elif t == eos_out:
                eos += 1
            else:
                chars += 1
    return {
        "sentences": len(examples),
        "avg_length": total_len / len(examples),
        "total_output_tokens": total_len,
        "pad_tokens": pad,
        "pad_ratio": pad / total_len if total_len else 0.0,
        "epad_tokens": epad,
        "char_tokens": chars,
        "char_ratio": chars / total_len if total_len else 0.0,
        "eos_tokens": eos,
    }


def batch_counts(examples, vocab, seed, shuffle):
    pad_out = vocab["pad_out"]
    batches = make_batches(
        examples, BATCH_SIZE, vocab["pad_in"], pad_out, shuffle=shuffle, seed=seed
    )
    total_positions = 0
    trailing_pad = 0
    for batch in batches:
        out = batch[1]
        total_positions += out.numel()
        trailing_pad += int((out == pad_out).sum().item())
    stream_pad = sum(
        sum(1 for t in ex["output"] if t == pad_out) for ex in examples
    )
    return {
        "batches": len(batches),
        "total_batch_positions": total_positions,
        "trailing_pad_tokens": trailing_pad - stream_pad,
        "trailing_pad_ratio": (trailing_pad - stream_pad) / total_positions
        if total_positions
        else 0.0,
        "total_pad_tokens_in_batches": trailing_pad,
        "total_pad_ratio_in_batches": trailing_pad / total_positions
        if total_positions
        else 0.0,
    }


def main() -> None:
    data_dir = ROOT / "data" / "reverse"
    vocab = json.loads((data_dir / "vocab.json").read_text(encoding="utf-8"))
    result = {
        "task": "reverse (braille cells -> reading)",
        "data_dir": "data/reverse",
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "epochs": EPOCHS,
        "delays": {},
    }
    for d in DELAYS:
        entry = {
            "splits": {},
            "batch_trailing_pad": {},
        }
        for split in ("train", "valid", "test"):
            examples = load_examples(data_dir / f"delay_{d}" / f"{split}.json")
            entry["splits"][split] = stream_counts(examples, vocab)
        test_examples = load_examples(data_dir / f"delay_{d}" / "test.json")
        valid_examples = load_examples(data_dir / f"delay_{d}" / "valid.json")
        train_examples = load_examples(data_dir / f"delay_{d}" / "train.json")
        entry["batch_trailing_pad"]["test"] = batch_counts(
            test_examples, vocab, SEED, shuffle=False
        )
        entry["batch_trailing_pad"]["valid"] = batch_counts(
            valid_examples, vocab, SEED, shuffle=False
        )
        epoch1 = batch_counts(train_examples, vocab, SEED + 1, shuffle=True)
        per_epoch = [
            batch_counts(train_examples, vocab, SEED + e, shuffle=True)
            for e in range(1, EPOCHS + 1)
        ]
        entry["batch_trailing_pad"]["train"] = {
            "shuffle": True,
            "representative_epoch": 1,
            "representative_seed": SEED + 1,
            "representative": epoch1,
            "mean_over_epochs_1_to_15": {
                "trailing_pad_tokens": sum(x["trailing_pad_tokens"] for x in per_epoch)
                / len(per_epoch),
                "trailing_pad_ratio": sum(x["trailing_pad_ratio"] for x in per_epoch)
                / len(per_epoch),
                "total_batch_positions": sum(
                    x["total_batch_positions"] for x in per_epoch
                )
                / len(per_epoch),
            },
        }
        result["delays"][str(d)] = entry
        s = entry["splits"]
        t = entry["batch_trailing_pad"]
        print(
            f"delay {d}: train pad {s['train']['pad_tokens']}/{s['train']['total_output_tokens']} "
            f"({s['train']['pad_ratio']:.3f}), test pad {s['test']['pad_tokens']}/{s['test']['total_output_tokens']} "
            f"({s['test']['pad_ratio']:.3f}), "
            f"test trailing pad {t['test']['trailing_pad_tokens']}/{t['test']['total_batch_positions']} "
            f"({t['test']['trailing_pad_ratio']:.3f})",
            flush=True,
        )

    out = ROOT / "results" / "pad_loss_counts.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote results/pad_loss_counts.json")


if __name__ == "__main__":
    main()
