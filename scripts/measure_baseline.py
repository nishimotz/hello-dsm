#!/usr/bin/env python3
"""Measure the pre-learning libkuraji partial-conversion baseline for delays 0,1,2,4,8."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hello_dsm.baseline import aggregate_baseline  # noqa: E402
from hello_dsm.corpus import SENTENCES  # noqa: E402
from hello_dsm.corpus_templates import generate as generate_templates  # noqa: E402
from hello_dsm.dataset import DEFAULT_SEED, split_corpus  # noqa: E402
from hello_dsm.streams import build_record  # noqa: E402

DELAYS = [0, 1, 2, 4, 8]


def main() -> None:
    all_texts = SENTENCES + generate_templates(limit=10000, seed=DEFAULT_SEED)
    split = split_corpus(all_texts, seed=DEFAULT_SEED)
    records = [build_record(s) for s in split["test"]]
    rows = aggregate_baseline(records, DELAYS)
    out_json = ROOT / "results" / "baseline_table.json"
    out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 学習前の遅延・書き換え表（libkuraji 部分変換）",
        "",
        f"- 文集合: AI生成コーパス（手書き {len(SENTENCES)} 文＋テンプレート生成 10000 文）を固定シード {DEFAULT_SEED} で分割した test split の {len(records)} 文",
        "- 環境: Python 3.13.8 / macOS arm64 / libkuraji v1.0.2-11-g941d017 / JTalk辞書 v1.2.1",
        "- スクリプト: `scripts/measure_baseline.py`",
        "- 定義: 毎tickで入力接頭辞を libkuraji にかけ直し、`inpos[j] + d` を最早tickとして 1tick1セルで表示。",
        "  書き換え可能表示はtick間で変化・消失したセル位置数。取り消し不能出力は初回に確定したセル列と最終形の編集距離。",
        "  確定は書き換え可能表示が最終形に一致したtick（全文の確定）。完全一致時コストは全試行のtick合計÷完全一致文数。",
        "",
        "| 遅延 d | 文数 | 平均書き換えイベント | 平均書き換え位置 | 平均消失セル | 平均取り消し不能誤り | 取り消し不能完全一致率 | 平均確定遅れ(tick) | 確定文数 | 完全一致時コスト | 平均セル数 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lag = r["avg_confirm_lag"]
        cost = r["cost_per_exact"]
        lines.append(
            f"| {r['delay']} | {r['sentences']} | {r['avg_rewrite_events']:.3f} | "
            f"{r['avg_rewritten_positions']:.3f} | {r['avg_removed_cells']:.3f} | "
            f"{r['avg_irreversible_wrong']:.3f} | {r['irreversible_exact_rate']:.4f} | "
            f"{(lag if lag is not None else float('nan')):.3f} | {r['confirmed_sentences']} | "
            f"{(cost if cost is not None else float('nan')):.3f} | {r['avg_cells']:.3f} |"
        )
    lines.append("")
    (ROOT / "docs" / "baseline_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
