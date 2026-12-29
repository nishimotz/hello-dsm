#!/usr/bin/env python3
"""Measure how the candidate set narrows as upper-line braille cells arrive.

For each poem and each tick, count the poems whose upper-line cell stream
starts with the prefix received so far (U_0..U_tick). The tick at which the
count becomes 1 is the cell position of the kimariji.

Writes docs/hyakunin_prefix_table.md and results/hyakunin_prefix_summary.json.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hello_dsm.hyakunin import (  # noqa: E402
    START_DELAYS,
    all_records,
    candidate_counts_by_tick,
    candidates_at_tick,
    first_unique_tick,
    load_poems,
)


def main() -> None:
    records = all_records()
    poems = load_poems()
    ticks = sorted({t for r in records for t in range(len(r["cells"]))})
    max_tick = max(ticks)

    unique_tick = [first_unique_tick(r, records) for r in records]

    per_tick_avg = []
    for t in range(max_tick + 1):
        counts = []
        for r in records:
            if t < len(r["cells"]):
                counts.append(len(candidates_at_tick(r, t, records)))
        per_tick_avg.append({
            "tick": t,
            "poems_measured": len(counts),
            "avg_candidates": sum(counts) / len(counts),
            "unique_rate": sum(1 for c in counts if c == 1) / len(counts),
            "max_candidates": max(counts),
        })

    by_start = []
    for s in START_DELAYS:
        counts = [len(candidates_at_tick(r, s, records)) for r in records]
        by_start.append({
            "start_delay": s,
            "prefix_cells": s + 1,
            "avg_candidates": sum(counts) / len(counts),
            "max_candidates": max(counts),
            "unique_rate": sum(1 for c in counts if c == 1) / len(counts),
        })

    dist = Counter(unique_tick)
    summary = {
        "poems": len(records),
        "cell_len": {
            "min": min(len(r["cells"]) for r in records),
            "max": max(len(r["cells"]) for r in records),
            "avg": sum(len(r["cells"]) for r in records) / len(records),
        },
        "unique_tick_distribution": {str(k): v for k, v in sorted(dist.items())},
        "unique_tick_mean": sum(unique_tick) / len(unique_tick) if all(x is not None for x in unique_tick) else None,
        "never_unique": [r["number"] for r, u in zip(records, unique_tick) if u is None],
        "by_start_delay": by_start,
        "by_tick": per_tick_avg,
        "per_poem": [
            {
                "number": r["number"],
                "cells": r["cells"],
                "cell_len": len(r["cells"]),
                "unique_tick": u,
                "candidates_by_tick": candidate_counts_by_tick(r, records),
            }
            for r, u in zip(records, unique_tick)
        ],
    }

    out_json = ROOT / "results" / "hyakunin_prefix_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 百人一首 接頭辞の候補数測定（学習前）",
        "",
        f"- 対象: 小倉百人一首 {len(records)} 首（全首。閉じた世界）",
        "- 入力: 上の句の読み（カタカナ）を libkuraji `translate_with_pos` で点字化したセル列。句の間の空白セルも1セルとして数える",
        "- 候補: 上の句のセル列が「tick t までに届いたセル列（U_0..U_t）」で始まる歌",
        "- 決まり字のセル位置: 候補が1首になる最初のセル位置（0始まりのtick）",
        "- 開始遅延 s: 下の句の1文字目を出すtick。tick s までに届くのは U_0..U_s の s+1 セル",
        "- スクリプト: `scripts/measure_hyakunin_prefix.py`",
        "",
        "## 開始遅延ごとの候補数と一意確定率",
        "",
        "| 開始遅延 s | 読んだセル数 | 平均候補数 | 最大候補数 | 一意確定率 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in by_start:
        lines.append(
            f"| {row['start_delay']} | {row['prefix_cells']} | {row['avg_candidates']:.2f} | "
            f"{row['max_candidates']} | {row['unique_rate']:.4f} |"
        )
    lines += [
        "",
        "## 決まり字のセル位置の分布",
        "",
        "| 決まり字のセル位置（0始まりのtick） | 歌数 |",
        "|---:|---:|",
    ]
    for k, v in sorted(dist.items()):
        lines.append(f"| {k} | {v} |")
    lines += [
        "",
        f"- 平均決まり字セル位置: {summary['unique_tick_mean']:.2f}（セル数 {summary['cell_len']['min']}〜{summary['cell_len']['max']}、平均 {summary['cell_len']['avg']:.2f}）",
        f"- 候補が1首に絞れない歌: {len(summary['never_unique'])} 首",
        "",
        "## tick ごとの候補数（全100首）",
        "",
        "| tick | 測定歌数 | 平均候補数 | 最大候補数 | 一意確定率 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in per_tick_avg:
        lines.append(
            f"| {row['tick']} | {row['poems_measured']} | {row['avg_candidates']:.2f} | "
            f"{row['max_candidates']} | {row['unique_rate']:.4f} |"
        )
    lines += [
        "",
        "注: tick は入力セルの到着時刻。`unique_rate` は、その tick までに候補が1首に絞れている歌の割合。",
        "注: 空白セルも1tickとして数える（上の句は3句なので2個の空白セルを含む）。",
        "",
    ]
    out_md = ROOT / "docs" / "hyakunin_prefix_table.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"poems {len(records)}, never_unique {len(summary['never_unique'])}")
    for row in by_start:
        print(f"s={row['start_delay']:2d} avg={row['avg_candidates']:.2f} max={row['max_candidates']} unique={row['unique_rate']:.4f}")
    print("wrote docs/hyakunin_prefix_table.md and results/hyakunin_prefix_summary.json")


if __name__ == "__main__":
    main()
