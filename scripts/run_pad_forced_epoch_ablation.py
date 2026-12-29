#!/usr/bin/env python3
"""Run two follow-up experiments for the reverse (reading) task.

Experiment 1: forced PAD tick generation (diagnostic; uses the gold output
schedule). Existing condition A and C checkpoints are evaluated with both the
normal generation and ``--force-pad-schedule``. No retraining.

Experiment 2: epoch increase (15 -> 30 -> 60) with condition A (--pad-loss all)
at delays 1 and 8. New checkpoints go to separate directories.

Writes results/pad_forced_epoch_summary.json.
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
PAD_CONDITIONS = [
    ("A", "checkpoints_reverse_pad_all"),
    ("C", "checkpoints_reverse_pad_ignore"),
]
EPOCH_DELAYS = [1, 8]
EPOCHS = [30, 60]
TRAIN_SEED = 20261228
TRAIN_BATCH = 64
TRAIN_LR = 0.001


def run_eval(checkpoint_dir: Path, out_json: Path, out_md: Path, device: str, force: bool):
    cmd = [
        PY, str(ROOT / "scripts" / "evaluate_reverse.py"),
        "--checkpoint-dir", str(checkpoint_dir),
        "--out-json", str(out_json),
        "--out-md", str(out_md),
        "--device", device,
    ]
    if force:
        cmd.append("--force-pad-schedule")
    subprocess.run(cmd, check=True)


def run_train(delay: int, epochs: int, out_dir: Path, device: str):
    cmd = [
        PY, str(ROOT / "scripts" / "train.py"),
        "--delay", str(delay),
        "--data-dir", str(ROOT / "data" / "reverse"),
        "--out-dir", str(out_dir),
        "--epochs", str(epochs),
        "--batch-size", str(TRAIN_BATCH),
        "--lr", str(TRAIN_LR),
        "--seed", str(TRAIN_SEED),
        "--device", device,
        "--pad-loss", "all",
    ]
    t0 = time.time()
    subprocess.run(cmd, check=True)
    return time.time() - t0


def best_epoch(history: list[dict]) -> tuple[int, float]:
    best = min(history, key=lambda h: h["valid_loss"])
    return best["epoch"], best["valid_loss"]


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
        "device": args.device,
        "experiment1_forced_pad": {},
        "experiment2_epochs": {},
    }

    print("=== Experiment 1: normal vs forced PAD tick (conditions A and C) ===", flush=True)
    for label, dirname in PAD_CONDITIONS:
        ckpt_dir = ROOT / dirname
        entry = {}
        for force in (False, True):
            key = "forced" if force else "normal"
            out_json = results_dir / f"pad_forced_eval_{label}_{key}.json"
            out_md = results_dir / f"pad_forced_eval_{label}_{key}.md"
            run_eval(ckpt_dir, out_json, out_md, args.device, force=force)
            entry[key] = json.loads(out_json.read_text(encoding="utf-8"))
        summary["experiment1_forced_pad"][label] = {
            "checkpoint_dir": dirname,
            "normal": entry["normal"],
            "forced": entry["forced"],
        }

    print("=== Experiment 2: epochs 30 and 60 (condition A, delays 1 and 8) ===", flush=True)
    # Epoch 15 reference: existing condition A checkpoints (same seed/batch/lr).
    for delay in EPOCH_DELAYS:
        entry = {"15": {}}
        ckpt = ROOT / "checkpoints_reverse_pad_all" / f"delay_{delay}"
        log = json.loads((ckpt / "train_log.json").read_text(encoding="utf-8"))
        config = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
        assert config["epochs"] == 15, config
        epoch_best, best_loss = best_epoch(log["history"])
        rows = json.loads((results_dir / "pad_loss_eval_all.json").read_text(encoding="utf-8"))
        eval_row = next(r for r in rows if r["delay"] == delay)
        entry["15"] = {
            "checkpoint_dir": f"checkpoints_reverse_pad_all/delay_{delay}",
            "epochs": 15,
            "elapsed_seconds": log["elapsed_seconds"],
            "best_epoch": epoch_best,
            "best_valid_loss": best_loss,
            "final_valid_char_loss": log["history"][-1]["valid_char_loss"],
            "final_valid_pad_loss": log["history"][-1]["valid_pad_loss"],
            "history": log["history"],
            "eval": eval_row,
        }
        summary["experiment2_epochs"][str(delay)] = entry

    for epochs in EPOCHS:
        out_dir = ROOT / f"checkpoints_reverse_epoch{epochs}"
        for delay in EPOCH_DELAYS:
            ckpt = out_dir / f"delay_{delay}"
            if not args.skip_train or not (ckpt / "config.json").exists():
                print(f"=== train delay {delay} epochs {epochs} ===", flush=True)
                wall = run_train(delay, epochs, out_dir, args.device)
                print(f"wall {wall:.1f}s", flush=True)
            log = json.loads((ckpt / "train_log.json").read_text(encoding="utf-8"))
            config = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
            assert config["epochs"] == epochs, config
            epoch_best, best_loss = best_epoch(log["history"])
            out_json = results_dir / f"pad_epoch{epochs}_eval.json"
            out_md = results_dir / f"pad_epoch{epochs}_eval.md"
            run_eval(out_dir, out_json, out_md, args.device, force=False)
            rows = json.loads(out_json.read_text(encoding="utf-8"))
            eval_row = next(r for r in rows if r["delay"] == delay)
            summary["experiment2_epochs"][str(delay)][str(epochs)] = {
                "checkpoint_dir": f"checkpoints_reverse_epoch{epochs}/delay_{delay}",
                "epochs": epochs,
                "elapsed_seconds": log["elapsed_seconds"],
                "best_epoch": epoch_best,
                "best_valid_loss": best_loss,
                "final_valid_char_loss": log["history"][-1]["valid_char_loss"],
                "final_valid_pad_loss": log["history"][-1]["valid_pad_loss"],
                "history": log["history"],
                "eval": eval_row,
            }

    out = results_dir / "pad_forced_epoch_summary.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
