"""Hyakunin Isshu task: braille cells of the upper line (上の句) -> lower line (下の句).

Input stream U_t: one braille cell per tick (spaces between the three phrases
of the upper line are kept as blank cells and counted as one tick each), EOS
after the last cell, then PAD.
Output stream W_t: one character of the lower line in kanji-kana mixed text per
tick, PAD, EOS.

Start delay ``s``: the tick at which the first character of the lower line is
emitted. Unlike the other tasks' delay ``d`` (which is measured from the
arrival of a matching input position), ``s`` is an absolute tick counted from
tick 0. ``s`` is applied only by placing the target output stream; the model
never receives ``s`` as an input.

Candidates: poems whose upper-line cell stream starts with the cells received
so far. The prefix narrows as cells arrive and collapses to one poem at the
kimariji. With 100 poems there is no generalisation split: all 100 poems are
used for both training and evaluation (closed-world recall).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from .constants import BOS, EPAD, EOS, PAD, UNK

POEMS_PATH = Path(__file__).with_name("hyakunin_poems.tsv")
START_DELAYS = [0, 1, 2, 4, 8, 12, 16]


@lru_cache(maxsize=1)
def load_poems() -> tuple[dict, ...]:
    """Load the 100 poems as dicts (number, author, kami_kanji, kami_yomi, shimo_kanji, shimo_yomi)."""
    lines = POEMS_PATH.read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    poems = []
    for line in lines[1:]:
        if not line.strip():
            continue
        values = line.split("\t")
        row = dict(zip(header, values))
        row["number"] = int(row["number"])
        poems.append(row)
    return tuple(poems)


@lru_cache(maxsize=1)
def poem_by_number() -> dict[int, dict]:
    return {p["number"]: p for p in load_poems()}


@lru_cache(maxsize=1024)
def braille_cells(reading: str) -> str:
    """Convert a katakana reading (with spaces) to Unicode braille via libkuraji."""
    from .reverse import _ensure_initialized

    libkuraji = _ensure_initialized()
    cells, _inpos = libkuraji.translate_with_pos(reading)
    return "".join(cells)


def build_record(poem: dict, start_delay: int | None = None) -> dict:
    """Build a task record: upper-line cells and lower-line text/reading."""
    if start_delay is not None and start_delay not in START_DELAYS:
        raise ValueError(f"start delay not in {START_DELAYS}: {start_delay}")
    cells = braille_cells(poem["kami_yomi"])
    record = {
        "number": poem["number"],
        "author": poem["author"],
        "kami_kanji": poem["kami_kanji"],
        "kami_yomi": poem["kami_yomi"],
        "shimo_kanji": poem["shimo_kanji"],
        "shimo_yomi": poem["shimo_yomi"],
        "cells": cells,
    }
    return record


def all_records() -> list[dict]:
    return [build_record(p) for p in load_poems()]


def candidates_for_prefix(prefix: str, records: list[dict]) -> list[dict]:
    """Poems whose upper-line cell stream starts with ``prefix``."""
    return [r for r in records if r["cells"].startswith(prefix)]


def prefix_for_tick(record: dict, tick: int) -> str:
    """Cell prefix received by the end of ``tick``: U_0..U_tick (spaces included)."""
    if tick < 0:
        return ""
    return record["cells"][: min(tick + 1, len(record["cells"]))]


def candidates_at_tick(record: dict, tick: int, records: list[dict]) -> list[dict]:
    """Candidates when the cells for ticks 0..tick have arrived."""
    return candidates_for_prefix(prefix_for_tick(record, tick), records)


def first_unique_tick(record: dict, records: list[dict]) -> int | None:
    """0-based index of the cell at which the poem becomes the only candidate."""
    for k in range(1, len(record["cells"]) + 1):
        if len(candidates_for_prefix(record["cells"][:k], records)) == 1:
            return k - 1
    return None


def candidate_counts_by_tick(record: dict, records: list[dict]) -> list[int]:
    """Number of candidates remaining after cells 0..k (k = 0..len(cells)-1)."""
    cells = record["cells"]
    return [len(candidates_for_prefix(cells[: k + 1], records)) for k in range(len(cells))]


def input_stream(record: dict, max_ticks: int | None = None) -> list[str]:
    cells = list(record["cells"]) + [EOS]
    if max_ticks is not None:
        if len(cells) > max_ticks:
            raise ValueError("cells exceed max_ticks")
        cells = cells + [PAD] * (max_ticks - len(cells))
    return cells


def output_ticks(start_delay: int, shimo_len: int) -> list[int]:
    """Output tick for each lower-line character: start_delay + character index."""
    return [start_delay + k for k in range(shimo_len)]


def output_stream_for_start(record: dict, start_delay: int, max_ticks: int | None = None) -> list[str]:
    """Target W_t: PAD before start_delay, lower-line chars from start_delay, then EOS."""
    text = record["shimo_kanji"]
    ticks = output_ticks(start_delay, len(text))
    eos_tick = start_delay + len(text)
    end = max_ticks if max_ticks is not None else eos_tick + 1
    if eos_tick >= end:
        raise ValueError("output exceeds max_ticks")
    out = [PAD] * end
    for ch, t in zip(text, ticks):
        out[t] = ch
    out[eos_tick] = EOS
    return out


def build_vocab(records: list[dict]) -> dict:
    """Vocab from the 100 poems (input cells, lower-line characters)."""
    in_cells = sorted({c for r in records for c in r["cells"]})
    out_chars = sorted({c for r in records for c in r["shimo_kanji"]})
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


def encode_example(record: dict, start_delay: int, v: dict, max_ticks: int = 256) -> dict:
    """Encode one poem for training.

    Input and output streams share the horizon
    ``max(len(cells) + 1, start_delay + len(shimo) + 1)`` so that the upper-line
    cells after the output start are still fed to the model. After the output
    EOS the target is PAD, which is also learned (existing convention).
    """
    in_m = v["input_to_id"]
    out_m = v["output_to_id"]
    in_cells = [in_m.get(c, v["unk_in"]) for c in record["cells"]] + [v["eos_in"]]
    eos_tick = start_delay + len(record["shimo_kanji"])
    length = max(len(in_cells), eos_tick + 1)
    if length > max_ticks:
        raise ValueError("example exceeds max_ticks")
    inp = in_cells + [v["pad_in"]] * (length - len(in_cells))
    out_tokens = output_stream_for_start(record, start_delay, max_ticks=length)
    out = [out_m.get(t, v["epad_out"]) for t in out_tokens]
    return {"input": inp, "output": out, "length": length}


def baseline_reply(record: dict, prefix_len: int, records: list[dict]) -> dict:
    """Learning-free prefix lookup at the tick the output starts.

    Candidates are the poems whose cells start with the prefix received by the
    start tick. If several remain, the poem with the smallest number is used.
    """
    prefix = record["cells"][: max(0, min(prefix_len, len(record["cells"])))]
    cands = candidates_for_prefix(prefix, records)
    if not cands:
        raise ValueError(f"no candidate for prefix {prefix!r}")
    chosen = min(cands, key=lambda r: r["number"])
    return {
        "reply": chosen["shimo_kanji"],
        "candidates": [r["number"] for r in cands],
        "exact": chosen["number"] == record["number"],
    }


def model_generate(model, record: dict, vocab: dict, max_ticks: int = 64) -> dict:
    """Autoregressive generation for one poem.

    Returns tick_tokens (PAD ticks included, EOS included if emitted),
    generated text (non-PAD characters), ended_with_eos, start_tick (tick of the
    first non-PAD character, None if none), and eos_tick.
    """
    import torch

    in_m = vocab["input_to_id"]
    out_vocab = vocab["output"]
    pad_in = vocab["pad_in"]
    bos_out = vocab["bos_out"]
    unk_in = vocab["unk_in"]
    eos_in = vocab["eos_in"]

    input_ids = [in_m.get(c, unk_in) for c in record["cells"]] + [eos_in]
    t_limit = min(model.max_len, max_ticks)
    padded = input_ids + [pad_in] * max(0, t_limit - len(input_ids))
    device = next(model.parameters()).device
    inp = torch.tensor([padded[:t_limit]], dtype=torch.long, device=device)
    prev_history: list[int] = [bos_out]
    tick_tokens: list[str] = []
    ended_with_eos = False
    eos_tick = None
    model.eval()
    for t in range(t_limit):
        with torch.no_grad():
            prev = torch.tensor([prev_history], dtype=torch.long, device=device)
            logits = model(inp[:, : t + 1], prev)[:, -1, :]
            nid = int(logits.argmax(dim=-1).item())
        tok = out_vocab[nid]
        tick_tokens.append(tok)
        prev_history.append(nid)
        if tok == EOS:
            ended_with_eos = True
            eos_tick = t
            break
    generated = "".join(t for t in tick_tokens if t not in (PAD, EPAD, EOS))
    start_tick = next(
        (i for i, t in enumerate(tick_tokens) if t not in (PAD, EPAD, EOS)), None
    )
    return {
        "tick_tokens": tick_tokens,
        "generated": generated,
        "ended_with_eos": ended_with_eos,
        "start_tick": start_tick,
        "eos_tick": eos_tick,
    }
