#!/usr/bin/env python3
"""Build intermediate corpus files and per-delay datasets reproducibly."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hello_dsm.corpus import SENTENCES  # noqa: E402
from hello_dsm.corpus_templates import generate as generate_templates  # noqa: E402
from hello_dsm.dataset import (  # noqa: E402
    DEFAULT_SEED,
    build_intermediate,
    build_vocab,
    encode_split,
    split_corpus,
)
from hello_dsm.streams import build_record  # noqa: E402

DELAYS = [0, 1, 2, 4, 8]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--max-ticks", type=int, default=256)
    ap.add_argument("--template-limit", type=int, default=10000)
    args = ap.parse_args()

    templates = generate_templates(limit=args.template_limit, seed=args.seed)
    split = split_corpus(SENTENCES + templates, seed=args.seed)
    split_records = {name: [build_record(s) for s in texts] for name, texts in split.items()}

    data_dir = ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    intermediate = {
        "seed": args.seed,
        "source": "AI-generated in src/hello_dsm/corpus.py (no scraping)",
        "splits": {
            name: {
                "count": len(recs),
                "records": recs,
            }
            for name, recs in split_records.items()
        },
    }
    (data_dir / "intermediate.json").write_text(
        json.dumps(intermediate, ensure_ascii=False), encoding="utf-8"
    )

    # Duplicate check across splits
    keys = {name: {r["text"] for r in recs} for name, recs in split_records.items()}
    overlap = (
        keys["train"] & keys["valid"]
        | keys["train"] & keys["test"]
        | keys["valid"] & keys["test"]
    )
    if overlap:
        raise SystemExit(f"duplicate sentences across splits: {len(overlap)}")

    train_records = split_records["train"] + split_records["valid"]
    vocab = build_vocab(train_records)
    (data_dir / "vocab.json").write_text(
        json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    for delay in DELAYS:
        for name in ("train", "valid", "test"):
            examples = encode_split(split_records[name], delay, vocab, max_ticks=args.max_ticks)
            out = data_dir / f"delay_{delay}" / f"{name}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(examples, ensure_ascii=False), encoding="utf-8")

    summary = {
        "seed": args.seed,
        "splits": {k: len(v) for k, v in split_records.items()},
        "vocab": {"input": len(vocab["input"]), "output": len(vocab["output"])},
        "delays": DELAYS,
        "max_ticks": args.max_ticks,
        "overlap": len(overlap),
    }
    (data_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
