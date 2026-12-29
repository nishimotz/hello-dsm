#!/usr/bin/env python3
"""Show libkuraji cells and position maps (inpos / outpos) for a sentence."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hello_dsm.libkuraji_adapter import translate_sentence  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?", default="私は点字を読みます。")
    args = ap.parse_args()
    cells, inpos, outpos = translate_sentence(args.text)
    print(f"原文 ({len(args.text)}文字): {args.text}")
    print(f"cells ({len(cells)}セル): {cells}")
    print(f"inpos (セル{len(inpos)}個): {list(inpos)}")
    print(f"outpos (文字{len(outpos)}個): {list(outpos)}")
    print()
    print("セルごとの対応 (inpos[j] が指す原文文字):")
    for j, (c, p) in enumerate(zip(cells, inpos)):
        print(f"  cell[{j:02d}]={c} inpos={p:02d} -> 原文[{p}]={args.text[p]!r}")
    print()
    print("文字ごとのセル群:")
    for k, ch in enumerate(args.text):
        idx = [j for j, p in enumerate(inpos) if p == k]
        group = "".join(cells[j] for j in idx)
        print(f"  char[{k:02d}]={ch!r} -> cells {group!r} at {idx}")


if __name__ == "__main__":
    main()
