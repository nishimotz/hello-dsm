#!/usr/bin/env python3
"""Run the PAD-loss ablation: 3 conditions x 5 delays, then evaluate on test.

Conditions (train.py --pad-loss):
- all: output-stream PAD and batch trailing PAD both in the loss (current)
- batch-only-ignore: only batch trailing PAD (outside each example) excluded
- ignore: every PAD excluded (characters and EOS only)

Checkpoints go to separate directories so existing checkpoints_reverse is not
overwritten. Writes results/pad_loss_ablation_summary.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

DELAYS = [0, 1, 2, 4, 8]
CONDITIONS = [
    ("A", "all", ROOT / "checkpoints_reverse_pad_all"),
    ("B", "batch-only-ignore", ROOT / "checkpoints_reverse_pad_batch_ignore"),
    ("C", "ignore", ROOT / "checkpoints_reverse_pad_ignore"),
]


def run_train(mode: str, out_dir: Path, delay: int, device: str, epochs: int = 15, batch_size: int = 64, seed: int = 20261228):
    cmd = [
        PY, str(ROOT / "scripts" / "train.py"),
        "--delay", str(delay),
        "--data-dir", str(ROOT / "data" / "reverse"),
        "--out-dir", str(out_dir),
        "--epochs", str(epochs),
        "--batch-size", str(batch_size),
        "--seed", str(seed),
        "--device", device,
        "--pad-loss", mode,
    ]
    t0 = time.time()
    subprocess.run(cmd, check=True)
    return time.time() - t0


def run_eval(out_dir: Path, out_json: Path, out_md: Path, device: str):
    cmd = [
        PY, str(ROOT / "scripts" / "evaluate_reverse.py"),
        "--checkpoint-dir", str(out_dir),
        "--out-json", str(out_json),
        "--out-md", str(out_md),
        "--device", device,
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "task": "reverse",
        "data": "data/reverse",
        "split": "test",
        "test_sentences": 1072,
        "epochs": 15,
        "batch_size": 64,
        "lr": 0.001,
        "seed": 20261228,
        "device": args.device,
        "delays": DELAYS,
        "conditions": {},
    }
    for label, mode, out_dir in CONDITIONS:
        summary["conditions"][label] = {
            "pad_loss": mode,
            "checkpoint_dir": str(out_dir.relative_to(ROOT)),
            "delays": {},
        }
        for d in DELAYS:
            ckpt = out_dir / f"delay_{d}"
            if not args.skip_train or not (ckpt / "config.json").exists():
                print(f"=== train condition {label} ({mode}) delay {d} ===", flush=True)
                wall = run_train(mode, out_dir, d, args.device)
                print(f"wall {wall:.1f}s", flush=True)
            if not (ckpt / "config.json").exists():
                raise SystemExit(f"missing checkpoint {ckpt}")
            log = json.loads((ckpt / "train_log.json").read_text(encoding="utf-8"))
            config = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
            summary["conditions"][label]["delays"][str(d)] = {
                "elapsed_seconds": log["elapsed_seconds"],
                "best_valid_loss": log["best_valid_loss"],
                "final_train_loss": log["final_train_loss"],
                "history_last": log["history"][-1],
                "config": {k: config[k] for k in ("epochs", "batch_size", "lr", "seed", "device", "pad_loss")},
            }
        out_json = results_dir / f"pad_loss_eval_{mode}.json"
        out_md = results_dir / f"pad_loss_eval_{mode}.md"
        run_eval(out_dir, out_json, out_md, args.device)
        rows = json.loads(out_json.read_text(encoding="utf-8"))
        summary["conditions"][label]["eval"] = rows

    out = results_dir / "pad_loss_ablation_summary.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
