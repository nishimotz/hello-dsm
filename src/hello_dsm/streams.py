"""Stream schedule definitions: inputs U_t and outputs W_t on a common tick axis.

Tick convention (documented in docs/streams.md):
- Tick 0 is the arrival of the first input character. Character k arrives at tick k.
- Input stream: text[0..n-1], EOS at tick n, PAD afterwards.
- Output stream: a braille cell at a tick, PAD or EOS.
- Delay d: cell j may first be emitted at tick inpos[j] + d. Since at most one
  cell is emitted per tick, the schedule pushes cells later while preserving order.
- BOS is the initial previous-output token (W_{-1}) and is reserved in both vocabularies.
"""
from __future__ import annotations

from .constants import BOS, EOS, PAD
from .libkuraji_adapter import translate_sentence


def schedule_cells(inpos: list[int] | tuple[int, ...], delay: int) -> list[int]:
    """Return the output tick for each cell, preserving order and <=1 cell/tick."""
    ticks: list[int] = []
    prev = -1
    for p in inpos:
        t = max(int(p) + delay, prev + 1)
        ticks.append(t)
        prev = t
    return ticks


def build_record(text: str) -> dict:
    """Record source text, braille cells and position maps for one sentence."""
    if not text:
        raise ValueError("empty sentence cannot be translated by libkuraji")
    cells, inpos, outpos = translate_sentence(text)
    return {
        "text": text,
        "cells": cells,
        "inpos": list(inpos),
        "outpos": list(outpos),
    }


def input_stream(text: str, max_ticks: int | None = None) -> list[str]:
    """U_t: characters at ticks 0..n-1, EOS at tick n, then PAD."""
    stream = list(text) + [EOS]
    if max_ticks is not None:
        if len(stream) > max_ticks:
            raise ValueError(f"sentence needs {len(stream)} ticks > max_ticks {max_ticks}")
        stream = stream + [PAD] * (max_ticks - len(stream))
    return stream


def output_stream_for_delay(
    record: dict, delay: int, max_ticks: int | None = None
) -> list[str]:
    """W_t: scheduled cells, EOS after the input EOS, then PAD."""
    text = record["text"]
    cells = record["cells"]
    ticks = schedule_cells(record["inpos"], delay)
    last_cell_tick = ticks[-1] if ticks else -1
    eos_tick = max(last_cell_tick + 1, len(text))
    end = max_ticks if max_ticks is not None else eos_tick + 1
    if eos_tick >= end:
        raise ValueError(f"sentence needs tick {eos_tick} >= max_ticks {end}")
    out = [PAD] * end
    for ch, t in zip(cells, ticks):
        if t >= end:
            raise ValueError("cell beyond max_ticks")
        out[t] = ch
    out[eos_tick] = EOS
    return out


def previous_output_stream(outputs: list[str]) -> list[str]:
    """Shift W_t right by one tick, filling W_{-1} with BOS."""
    return [BOS] + outputs[:-1] if outputs else []
