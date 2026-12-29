#!/usr/bin/env python3
"""Build shiritori-dialogue datasets (braille word -> shiritori reply word).

The lexicon is the bundled katakana noun list (src/hello_dsm/shiritori_lexicon.txt).
Words are split by word with a fixed seed, stratified so every ending mora that
appears in valid/test also appears in train. Every (input word, reply word) pair
where the reply starts with the input's last mora is a training example.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hello_dsm.dataset import DEFAULT_SEED  # noqa: E402
from hello_dsm.shiritori import (  # noqa: E402
    build_record,
    build_vocab,
    encode_example,
    last_mora,
    load_lexicon,
    reply_candidates,
)

DELAYS = [0, 1, 2, 4, 8]


def split_words(words: list[str], seed: int = DEFAULT_SEED) -> dict[str, list[str]]:
    rng = random.Random(seed)
    order = list(words)
    rng.shuffle(order)
    n = len(order)
    n_train = int(n * 0.8)
    n_valid = int(n * 0.1)
    train = order[:n_train]
    valid = order[n_train:n_train + n_valid]
    test = order[n_train + n_valid:]
    train_end = Counter(last_mora(w) for w in train)
    for arr in (valid, test):
        for w in list(arr):
            if train_end[last_mora(w)] == 0:
                arr.remove(w)
                train.append(w)
                train_end[last_mora(w)] += 1
    return {"train": train, "valid": valid, "test": test}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--max-ticks", type=int, default=64)
    args = ap.parse_args()

    lexicon = list(load_lexicon())
    split = split_words(lexicon, seed=args.seed)

    split_records = {}
    for name, words in split.items():
        recs = []
        for w in words:
            for reply in reply_candidates(w, lexicon):
                recs.append(build_record(w, reply))
        split_records[name] = recs

    data_dir = ROOT / "data" / "shiritori"
    data_dir.mkdir(parents=True, exist_ok=True)
    intermediate = {
        "seed": args.seed,
        "task": "shiritori: braille word cells -> shiritori reply word (katakana)",
        "source": "bundled katakana noun lexicon (src/hello_dsm/shiritori_lexicon.txt), verified with libkuraji-jtalk-dic; no scraping",
        "lexicon": {
            "words": len(lexicon),
            "split_words": {k: len(v) for k, v in split.items()},
        },
        "splits": {name: {"count": len(recs), "records": recs} for name, recs in split_records.items()},
    }
    (data_dir / "intermediate.json").write_text(json.dumps(intermediate, ensure_ascii=False), encoding="utf-8")

    word_sets = {name: set(words) for name, words in split.items()}
    overlap = (word_sets["train"] & word_sets["valid"]) | (word_sets["train"] & word_sets["test"]) | (
        word_sets["valid"] & word_sets["test"]
    )
    if overlap:
        raise SystemExit(f"duplicate words across splits: {len(overlap)}")

    vocab = build_vocab(split_records["train"])
    (data_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")

    for delay in DELAYS:
        for name in ("train", "valid", "test"):
            examples = [encode_example(r, delay, vocab, max_ticks=args.max_ticks) for r in split_records[name]]
            out = data_dir / f"delay_{delay}" / f"{name}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(examples, ensure_ascii=False), encoding="utf-8")

    summary = {
        "seed": args.seed,
        "splits": {k: len(v) for k, v in split_records.items()},
        "words": {k: len(v) for k, v in split.items()},
        "vocab": {"input": len(vocab["input"]), "output": len(vocab["output"])},
        "delays": DELAYS,
        "max_ticks": args.max_ticks,
        "overlap": len(overlap),
    }
    (data_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
