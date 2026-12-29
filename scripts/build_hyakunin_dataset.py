#!/usr/bin/env python3
"""Build Hyakunin Isshu datasets (upper-line braille cells -> lower line).

All 100 poems are used for both training and evaluation (closed-world recall).
No train/valid/test split is made: valid.json and test.json are copies of
train.json so that scripts/train.py can use the same layout. Validation loss is
therefore training loss and must not be read as generalisation.

Writes:
- data/hyakunin/intermediate.json (poems, readings, cells, inpos)
- data/hyakunin/vocab.json
- data/hyakunin/start_{0,1,2,4,8,12,16}/{train,valid,test}.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hello_dsm.hyakunin import (  # noqa: E402
    START_DELAYS,
    all_records,
    build_vocab,
    encode_example,
)
from hello_dsm.reverse import _ensure_initialized  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-ticks", type=int, default=128)
    args = ap.parse_args()

    records = all_records()
    libkuraji = _ensure_initialized()
    for r in records:
        cells, inpos = libkuraji.translate_with_pos(r["kami_yomi"])
        if "".join(cells) != r["cells"]:
            raise SystemExit(f"cells mismatch for poem {r['number']}")
        r["inpos"] = [int(x) for x in inpos]

    data_dir = ROOT / "data" / "hyakunin"
    data_dir.mkdir(parents=True, exist_ok=True)
    intermediate = {
        "task": "hyakunin: braille cells of upper line -> lower line (kanji-kana text)",
        "source": "src/hello_dsm/hyakunin_poems.tsv (Ogura Hyakunin Isshu, public domain; readings normalised to pronunciation)",
        "start_delay_meaning": "tick at which the first lower-line character is emitted (absolute tick, not a relative delay d)",
        "split": "all 100 poems in train, valid and test (closed-world recall; no generalisation split)",
        "libkuraji": {"function": "translate_with_pos", "version": _libkuraji_version()},
        "records": records,
    }
    (data_dir / "intermediate.json").write_text(
        json.dumps(intermediate, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    vocab = build_vocab(records)
    (data_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")

    for s in START_DELAYS:
        examples = [encode_example(r, s, vocab, max_ticks=args.max_ticks) for r in records]
        out_dir = data_dir / f"start_{s}"
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in ("train", "valid", "test"):
            (out_dir / f"{name}.json").write_text(
                json.dumps(examples, ensure_ascii=False), encoding="utf-8"
            )

    summary = {
        "poems": len(records),
        "vocab": {"input": len(vocab["input"]), "output": len(vocab["output"])},
        "start_delays": START_DELAYS,
        "max_ticks": args.max_ticks,
        "split": "train=valid=test=all 100 poems (closed-world recall)",
        "cell_len": {
            "min": min(len(r["cells"]) for r in records),
            "max": max(len(r["cells"]) for r in records),
        },
    }
    (data_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _libkuraji_version() -> dict:
    from hello_dsm.libkuraji_adapter import libkuraji_version_info

    info = libkuraji_version_info()
    info.pop("source_root", None)
    return info


if __name__ == "__main__":
    main()
