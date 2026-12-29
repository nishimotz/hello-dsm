"""Pre-learning baseline: libkuraji partial conversion with an explicit delay.

Definitions used consistently in the baseline table and model evaluation:

- At tick t, the baseline sees the input prefix text[:t+1] (or the full text
  after the last character) and converts it with libkuraji.
- Each cell j of that partial conversion is eligible at tick inpos[j] + d and
  is placed at most one cell per tick, order-preserving (``schedule_cells``).
- Rewriteable display (書き換え可能表示): the eligible cells at tick t. Because
  the partial conversion is recomputed every tick, cells already shown can
  change or disappear when later characters arrive. We count the number of
  cell positions that change or disappear between t-1 and t.
- Irreversible output (取り消し不能出力): a cell is committed the first time it
  becomes eligible and is never revised. We count edit distance between the
  committed string and the full-sentence libkuraji result at the end.
- Confirmation lag (確定までの遅れ): ticks after the last input character
  (tick n-1) until the rewriteable display first equals the final result.
"""
from __future__ import annotations

from .libkuraji_adapter import translate_sentence
from .metrics import levenshtein
from .streams import schedule_cells


def baseline_trace(text: str, delay: int, extra_ticks: int = 4) -> dict:
    n = len(text)
    final_cells, final_inpos, _ = translate_sentence(text)
    final = list(final_cells)
    final_ticks = schedule_cells(final_inpos, delay)
    last_tick = max(max(final_ticks, default=0), n - 1 + delay) + extra_ticks

    prev: list[str] = []
    committed: list[str] = []
    rewrite_events = 0
    rewritten_positions: set[int] = set()
    removed_cells = 0
    confirm_tick: int | None = None
    committed_len = 0
    per_tick: list[str] = []

    for t in range(last_tick + 1):
        if t < n:
            prefix = text[: t + 1]
            cells, inpos, _ = translate_sentence(prefix)
        else:
            cells, inpos = final_cells, final_inpos
        ticks = schedule_cells(inpos, delay)
        display = [cells[j] for j, tk in enumerate(ticks) if tk <= t]

        if len(display) > committed_len:
            committed.extend(display[committed_len:])
            committed_len = len(display)

        common = min(len(prev), len(display))
        for p in range(common):
            if prev[p] != display[p]:
                rewrite_events += 1
                rewritten_positions.add(p)
        if len(prev) > len(display):
            removed = len(prev) - len(display)
            removed_cells += removed
            rewrite_events += removed
            for p in range(len(display), len(prev)):
                rewritten_positions.add(p)

        if confirm_tick is None and display == final:
            confirm_tick = t
        per_tick.append("".join(display))
        prev = display

    committed_str = "".join(committed)
    return {
        "text": text,
        "delay": delay,
        "final_cells": final_cells,
        "final_len": len(final),
        "rewrite_events": rewrite_events,
        "rewritten_positions": len(rewritten_positions),
        "removed_cells": removed_cells,
        "committed": committed_str,
        "committed_len": committed_len,
        "irreversible_wrong": levenshtein(committed_str, final_cells),
        "irreversible_exact": committed_str == final_cells,
        "confirm_tick": confirm_tick,
        "confirm_lag": None if confirm_tick is None else max(0, confirm_tick - (n - 1)),
        "trial_ticks": (confirm_tick + 1) if confirm_tick is not None else len(per_tick),
        "per_tick": per_tick,
    }


def aggregate_baseline(records: list[dict], delays: list[int]) -> list[dict]:
    rows = []
    for d in delays:
        traces = [baseline_trace(r["text"], d) for r in records]
        total = len(traces)
        rows.append({
            "delay": d,
            "sentences": total,
            "avg_rewrite_events": sum(x["rewrite_events"] for x in traces) / total,
            "avg_rewritten_positions": sum(x["rewritten_positions"] for x in traces) / total,
            "avg_removed_cells": sum(x["removed_cells"] for x in traces) / total,
            "avg_irreversible_wrong": sum(x["irreversible_wrong"] for x in traces) / total,
            "irreversible_exact_rate": sum(x["irreversible_exact"] for x in traces) / total,
            "avg_confirm_lag": (
                sum(x["confirm_lag"] for x in traces if x["confirm_lag"] is not None) /
                sum(1 for x in traces if x["confirm_lag"] is not None)
                if any(x["confirm_lag"] is not None for x in traces) else None
            ),
            "confirmed_sentences": sum(1 for x in traces if x["confirm_tick"] is not None),
            "avg_trial_ticks": sum(x["trial_ticks"] for x in traces) / total,
            "cost_per_exact": (
                sum(x["trial_ticks"] for x in traces) /
                sum(1 for x in traces if x["irreversible_exact"])
                if any(x["irreversible_exact"] for x in traces) else None
            ),
            "avg_cells": sum(x["final_len"] for x in traces) / total,
        })
    return rows
