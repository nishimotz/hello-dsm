#!/usr/bin/env python3
"""Per-tick CLI demo of delay and rewrite behavior."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hello_dsm.demo import (  # noqa: E402
    run_baseline_demo,
    run_model_demo,
    run_reverse_demo,
    run_reverse_kanji_demo,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?", default="私は点字を読みます。")
    ap.add_argument("--delay", type=int, default=2)
    ap.add_argument("--predictor", choices=["baseline", "model", "reference"], default="baseline")
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--task", choices=["forward", "reverse", "reverse_kanji"], default="forward")
    ap.add_argument("--cells", default=None, help="6-dot braille cell string for the reverse task")
    args = ap.parse_args()
    if args.task == "reverse_kanji":
        if args.cells is not None:
            from hello_dsm.reverse_kanji import decode_cells
            print(f"# cells  : {args.cells}")
            print(f"# decoded: {decode_cells(args.cells, checkpoint=args.checkpoint, delay=args.delay)}")
            return
        ckpt = args.checkpoint or (ROOT / "checkpoints_reverse_kanji" / f"delay_{args.delay}")
        predictor = "model" if args.predictor == "model" else "reference"
        run_reverse_kanji_demo(args.text, args.delay, predictor=predictor, checkpoint=ckpt if predictor == "model" else None)
        return
    if args.task == "reverse":
        if args.cells is not None:
            from hello_dsm.reverse import decode_cells
            print(f"# cells  : {args.cells}")
            print(f"# decoded: {decode_cells(args.cells, checkpoint=args.checkpoint, delay=args.delay)}")
            return
        ckpt = args.checkpoint or (ROOT / "checkpoints_reverse" / f"delay_{args.delay}")
        predictor = "model" if args.predictor == "model" else "reference"
        run_reverse_demo(args.text, args.delay, predictor=predictor, checkpoint=ckpt if predictor == "model" else None)
        return
    if args.predictor == "model":
        ckpt = args.checkpoint or (ROOT / "checkpoints" / f"delay_{args.delay}")
        run_model_demo(args.text, args.delay, ckpt)
    else:
        run_baseline_demo(args.text, args.delay)


if __name__ == "__main__":
    main()
