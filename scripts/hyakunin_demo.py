#!/usr/bin/env python3
"""CLI for the interactive Hyakunin Isshu demo."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hello_dsm.interactive_hyakunin import run_interactive  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(
        description="百人一首デモ: 上の句の点字セル列を1セルずつ入力し、下の句を1文字ずつ出力する"
    )
    ap.add_argument("--delay", "--start-delay", dest="start_delay", type=int, default=2,
                    help="開始遅延 s: 下の句1文字目を出すtick (0,1,2,4,8,12,16)")
    ap.add_argument("--predictor", choices=["baseline", "model"], default="baseline",
                    help="baseline=接頭辞参照（学習なし） / model=学習済みDSM")
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--poem", default=None,
                    help="歌番号 / 上の句の漢字仮名交じり / 読み（ひらがな・カタカナ）")
    args = ap.parse_args()
    run_interactive(
        start_delay=args.start_delay,
        predictor=args.predictor,
        checkpoint=args.checkpoint,
        poem=args.poem,
    )


if __name__ == "__main__":
    main()
