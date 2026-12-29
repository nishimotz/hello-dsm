"""Backwards-compatible re-export of the interactive reverse decoder."""
from __future__ import annotations

from pathlib import Path

from .interactive_reverse import (
    KanjiReverseDecoder,
    ReverseDecoder,
    resolve_checkpoint,
    run_interactive,
)


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Interactive 6-dot input -> kanji-kana text demo")
    ap.add_argument("--delay", type=int, default=2)
    ap.add_argument("--checkpoint", type=Path, default=None)
    args = ap.parse_args(argv)
    run_interactive(mode="kanji", delay=args.delay, checkpoint=args.checkpoint)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
