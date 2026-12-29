"""Thin wrapper around libkuraji that records the diagnosis-relevant facts."""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Iterable

from .constants import BOS, EOS, PAD, UNK


def _ensure_initialized():
    os.environ.setdefault("LIBKURAJI_INTEGRATION", "1")
    import libkuraji
    from libkuraji import translator2

    if not translator2.mecab_initialized:
        libkuraji.initialize()
    return libkuraji


@lru_cache(maxsize=4096)
def translate_sentence(text: str) -> tuple[str, tuple[int, ...], tuple[int, ...]]:
    """Return (cells, inpos, outpos) for a non-empty sentence using Unicode braille."""
    if not text:
        return "", (), ()
    libkuraji = _ensure_initialized()
    cells, inpos, outpos, _cursor = libkuraji.translate_kanji(text, unicodeIO=True)
    return cells, tuple(int(x) for x in inpos), tuple(int(x) for x in outpos)


def cells_to_cell_chars(cells: str) -> list[str]:
    return list(cells)


def libkuraji_version_info() -> dict:
    import importlib.metadata as md
    import subprocess
    from pathlib import Path

    info = {"distribution_version": md.version("libkuraji")}
    mod = _ensure_initialized()
    root = Path(mod.__file__).resolve().parents[2]
    try:
        rev = subprocess.check_output(
            ["git", "-C", str(root), "describe", "--tags", "--always"], text=True
        ).strip()
        head = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()
        info.update({"git_describe": rev, "git_head": head, "source_root": str(root)})
    except Exception:
        pass
    return info


def corpus_to_dataset(texts: Iterable[str]) -> list[dict]:
    from .streams import build_record

    return [build_record(t) for t in texts]


__all__ = [
    "translate_sentence",
    "libkuraji_version_info",
    "corpus_to_dataset",
    "BOS",
    "EOS",
    "PAD",
    "UNK",
]
