"""Reverse task with kanji-kana mixed text as the output (点字→漢字仮名交じり文).

Input stream U_t: one braille cell per tick (6-dot cell, space cell included),
EOS after the last cell, then PAD.
Output stream W_t: one character of the original kanji-kana mixed text per
tick, PAD, EOS.

The cell stream is identical to the reading task (the same braille cells), but
the target is the original text from libkuraji.translate_kanji, whose char->
last-cell-tick alignment comes from libkuraji inpos. Compared with the reading
task, the target is ambiguous at the cell-group level (many kanji share one
braille group), so context is required to resolve characters. A larger output
vocabulary (all characters seen in the training corpus) is used.
"""
from __future__ import annotations

import os
from functools import lru_cache

from .constants import BOS, EOS, PAD, UNK


def _ensure_initialized():
    os.environ.setdefault("LIBKURAJI_INTEGRATION", "1")
    import libkuraji
    from libkuraji import translator2

    if not translator2.mecab_initialized:
        libkuraji.initialize()
    return libkuraji


@lru_cache(maxsize=4096)
def reverse_kanji_record(text: str) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Return (cells, inpos) where cells[j] belongs to text[inpos[j]]."""
    libkuraji = _ensure_initialized()
    cells, inpos, _outpos, _cursor = libkuraji.translate_kanji(text, unicodeIO=True)
    return tuple(cells), tuple(int(x) for x in inpos)


def build_record(text: str) -> dict:
    if not text:
        raise ValueError("empty sentence")
    cells, inpos = reverse_kanji_record(text)
    return {
        "text": text,
        "cells": "".join(cells),
        "inpos": list(inpos),
    }


def _last_cell_tick_by_char(cells: str, inpos: list[int] | tuple[int, ...], n_chars: int) -> list[int]:
    last = [-1] * n_chars
    for j, p in enumerate(inpos):
        if p >= n_chars:
            raise ValueError("inpos out of range")
        last[p] = j
    return last


def schedule_chars(cells: str, inpos: list[int] | tuple[int, ...], n_chars: int, delay: int) -> list[int]:
    """Output tick for each text char: last cell tick of its group + delay."""
    last = _last_cell_tick_by_char(cells, inpos, n_chars)
    ticks: list[int] = []
    prev = -1
    for j in range(n_chars):
        base = last[j] if last[j] >= 0 else max(prev, 0)
        t = max(base + delay, prev + 1)
        ticks.append(t)
        prev = t
    return ticks


def input_stream(record: dict, max_ticks: int | None = None) -> list[str]:
    cells = list(record["cells"]) + [EOS]
    if max_ticks is not None:
        if len(cells) > max_ticks:
            raise ValueError("cells exceed max_ticks")
        cells = cells + [PAD] * (max_ticks - len(cells))
    return cells


def output_stream_for_delay(record: dict, delay: int, max_ticks: int | None = None) -> list[str]:
    text = record["text"]
    cells = record["cells"]
    inpos = record["inpos"]
    ticks = schedule_chars(cells, inpos, len(text), delay)
    last_tick = ticks[-1] if ticks else -1
    eos_tick = max(last_tick + 1, len(cells))
    end = max_ticks if max_ticks is not None else eos_tick + 1
    if eos_tick >= end:
        raise ValueError("output exceeds max_ticks")
    out = [PAD] * end
    for ch, t in zip(text, ticks):
        if t >= end:
            raise ValueError("char beyond max_ticks")
        out[t] = ch
    out[eos_tick] = EOS
    return out


def build_vocab(train_records: list[dict]) -> dict:
    from .constants import EPAD

    in_cells = sorted({c for r in train_records for c in r["cells"]})
    out_chars = sorted({c for r in train_records for c in r["text"]})
    input_vocab = [BOS, UNK] + in_cells + [EOS, PAD]
    output_vocab = [EPAD, BOS] + out_chars + [EOS, PAD]
    return {
        "input": input_vocab,
        "output": output_vocab,
        "input_to_id": {t: i for i, t in enumerate(input_vocab)},
        "output_to_id": {t: i for i, t in enumerate(output_vocab)},
        "pad_in": input_vocab.index(PAD),
        "unk_in": input_vocab.index(UNK),
        "bos_in": input_vocab.index(BOS),
        "eos_in": input_vocab.index(EOS),
        "epad_out": output_vocab.index(EPAD),
        "bos_out": output_vocab.index(BOS),
        "eos_out": output_vocab.index(EOS),
        "pad_out": output_vocab.index(PAD),
    }


def encode_example(record: dict, delay: int, v: dict, max_ticks: int = 256) -> dict:
    in_m = v["input_to_id"]
    out_m = v["output_to_id"]
    cells = [in_m.get(c, v["unk_in"]) for c in record["cells"]] + [v["eos_in"]]
    out_tokens = output_stream_for_delay(record, delay, max_ticks=max_ticks)
    eos_tick = out_tokens.index(EOS)
    length = eos_tick + 1
    inp = cells[:length] + [v["pad_in"]] * max(0, length - len(cells))
    out = [out_m.get(t, v["epad_out"]) for t in out_tokens[:length]]
    return {"input": inp, "output": out, "length": length}


def model_display_trace(model, record: dict, vocab: dict) -> list[tuple[int, str, str]]:
    """Return (tick, input_token, display) for the kanji-kana reverse task."""
    import torch

    in_m = vocab["input_to_id"]
    out_vocab = vocab["output"]
    pad_in = vocab["pad_in"]
    bos_out = vocab["bos_out"]
    unk_in = vocab["unk_in"]

    input_ids = [in_m.get(c, unk_in) for c in record["cells"]] + [vocab["eos_in"]]
    t_limit = min(model.max_len, len(input_ids) + 24)
    padded = input_ids + [pad_in] * max(0, t_limit - len(input_ids))
    device = next(model.parameters()).device
    inp_tensor = torch.tensor([padded], dtype=torch.long, device=device)
    prev_history: list[int] = [bos_out]
    generated: list[str] = []
    trace: list[tuple[int, str, str]] = []
    for t in range(t_limit):
        with torch.no_grad():
            prev_tensor = torch.tensor([prev_history], dtype=torch.long, device=device)
            logits = model(inp_tensor[:, : t + 1], prev_tensor)[:, -1, :]
            next_id = int(logits.argmax(dim=-1).item())
        tok = out_vocab[next_id]
        if tok not in (EOS, PAD):
            generated.append(tok)
        in_tok = record["cells"][t] if t < len(record["cells"]) else (EOS if t == len(record["cells"]) else PAD)
        trace.append((t, in_tok, "".join(generated)))
        prev_history.append(next_id)
        if tok == EOS:
            break
    return trace


def reference_trace(record: dict, delay: int) -> list[tuple[int, str, str]]:
    """Exact text scheduled with delay (no learning, upper reference)."""
    text = record["text"]
    cells = record["cells"]
    ticks = schedule_chars(cells, record["inpos"], len(text), delay)
    by_tick = {t: ch for ch, t in zip(text, ticks)}
    eos_tick = max((max(ticks) if ticks else -1) + 1, len(cells))
    display = ""
    trace = []
    for t in range(eos_tick + 1):
        if t in by_tick:
            display += by_tick[t]
        in_tok = cells[t] if t < len(cells) else (EOS if t == len(cells) else PAD)
        trace.append((t, in_tok, display))
    return trace


def decode_cells(cells: str, checkpoint: str | Path | None = None, delay: int = 1) -> str:
    """Decode a 6-dot braille cell string into kanji-kana text using the trained model."""
    from pathlib import Path

    from .checkpoint import load_checkpoint

    if checkpoint is None:
        checkpoint = Path(__file__).resolve().parents[2] / "checkpoints_reverse_kanji" / f"delay_{delay}"
    model, config, vocab = load_checkpoint(Path(checkpoint))
    record = {"cells": "".join(cells.split("\n")), "text": ""}
    trace = model_display_trace(model, record, vocab)
    return trace[-1][2] if trace else ""
