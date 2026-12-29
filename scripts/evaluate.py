#!/usr/bin/env python3
"""Evaluate trained checkpoints for each delay and compare with the pre-learning baseline."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hello_dsm.baseline import aggregate_baseline  # noqa: E402
from hello_dsm.evaluate import evaluate_checkpoint, load_eval_records  # noqa: E402

DELAYS = [0, 1, 2, 4, 8]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints")
    ap.add_argument("--split", default="test")
    ap.add_argument("--delay", type=int, action="append")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    delays = args.delay or DELAYS

    records_test = load_eval_records(args.data_dir, args.split)
    baseline = {r["delay"]: r for r in aggregate_baseline(records_test, delays)}

    rows = []
    for d in delays:
        ckpt = args.checkpoint_dir / f"delay_{d}"
        if not (ckpt / "config.json").exists():
            print(f"skip delay {d}: no checkpoint at {ckpt}")
            continue
        res = evaluate_checkpoint(ckpt, args.data_dir, split=args.split, device=args.device)
        b = baseline[d]
        row = {
            "delay": d,
            "split": args.split,
            "sentences": res["sentences"],
            "model": {
                "completion_rate": res["completion_rate"],
                "avg_edit_distance": res["avg_edit_distance"],
                "avg_rewrites": res["avg_rewrites"],
                "avg_rewritten_positions": res["avg_rewritten_positions"],
                "avg_confirm_lag": res["avg_confirm_lag"],
                "confirmed_sentences": res["confirmed_sentences"],
                "cost_per_exact": res["cost_per_exact"],
                "avg_display_ticks": res["avg_display_ticks"],
                "avg_trial_ticks": res["avg_trial_ticks"],
                "avg_output_latency_cells": res["avg_output_latency_cells"],
            },
            "baseline": b,
        }
        rows.append(row)
        out_dir = ROOT / "results" / "eval"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"delay_{d}.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"delay {d}: completion {res['completion_rate']:.3f} edit {res['avg_edit_distance']:.2f} "
              f"rewrites {res['avg_rewrites']:.2f} confirm_lag {res['avg_confirm_lag']} "
              f"cost {res['cost_per_exact']}")

    (ROOT / "results" / "eval_summary.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# 評価表（遅延ごと・自己回帰生成）",
        "",
        f"- 評価文集合: {args.split} split、{len(records_test)} 文（AI生成コーパス、固定シード分割）",
        "- モデル: 小さいTransformer（d_model=256, 6層, 8ヘッド, d_ff=1024, 系列長上限256tick）を遅延ごとに学習",
        "- 評価: 自己回帰生成。入力は各tickでU_t（因果マスク）、前tick出力は生成結果",
        "- スクリプト: `scripts/evaluate.py`",
        "",
        "| 遅延 d | 文数 | 完了率 | 平均編集距離 | 平均書き換えイベント | 平均書き換え位置 | 平均確定遅れ(tick) | 確定文数 | 完全一致時コスト | 学習前 完了率 | 学習前 平均編集距離 | 学習前 平均書き換えイベント | 学習前 平均確定遅れ | 学習前 確定文数 | 学習前 完全一致時コスト |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        m, b = r["model"], r["baseline"]
        lines.append(
            f"| {r['delay']} | {r['sentences']} | {m['completion_rate']:.4f} | {m['avg_edit_distance']:.3f} | "
            f"{m['avg_rewrites']:.3f} | {m['avg_rewritten_positions']:.3f} | "
            f"{(m['avg_confirm_lag'] if m['avg_confirm_lag'] is not None else float('nan')):.3f} | "
            f"{m['confirmed_sentences']} | "
            f"{(m['cost_per_exact'] if m['cost_per_exact'] is not None else float('nan')):.3f} | "
            f"{b['irreversible_exact_rate']:.4f} | {b['avg_irreversible_wrong']:.3f} | "
            f"{b['avg_rewrite_events']:.3f} | {b['avg_confirm_lag']:.3f} | "
            f"{b['confirmed_sentences']} | "
            f"{(b['cost_per_exact'] if b['cost_per_exact'] is not None else float('nan')):.3f} |"
        )
    lines.append("")
    lines.append("注: 学習前の「完了率」は取り消し不能出力の完全一致率、「平均編集距離」は取り消し不能出力と最終形の編集距離。")
    lines.append("学習前の書き換えは書き換え可能表示のtick間変化数。モデルの書き換えは生成途中表示のtick間変化数。")
    lines.append("モデルは各tickで1トークンを出し、生成したセルを後から削除しない（出力の書き換えは起きない）ため、書き換え回数は構造上0。")
    lines.append("平均確定遅れは確定した文のみの平均。確定文数は最終形に一致した文の数。完全一致時コストは全試行のtick合計÷完全一致文数。")
    lines.append("学習前の完了率は取り消し不能出力の完全一致率。学習前の確定は書き換え可能表示が最終形に一致したtickで、全文で確定する。")
    (ROOT / "docs" / "eval_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote docs/eval_table.md")


if __name__ == "__main__":
    main()
