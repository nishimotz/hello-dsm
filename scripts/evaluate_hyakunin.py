#!/usr/bin/env python3
"""Evaluate the Hyakunin Isshu task: prefix baseline and trained DSM per start delay.

Closed-world recall: all 100 poems are evaluated (they are also the training
set). Do not read these numbers as accuracy on unseen data.

Writes docs/hyakunin_eval_table.md and results/hyakunin_eval_summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hello_dsm.checkpoint import load_checkpoint  # noqa: E402
from hello_dsm.hyakunin import (  # noqa: E402
    START_DELAYS,
    all_records,
    baseline_reply,
    candidates_at_tick,
    first_unique_tick,
    model_generate,
)
from hello_dsm.metrics import levenshtein  # noqa: E402

MAX_TICKS = 64


def poem_metrics(generated: str, started: bool, ended_eos: bool, start_tick, record, s, records):
    target = record["shimo_kanji"]
    # Candidates at the tick where the output actually starts (for a model that
    # follows the start delay this equals s; if it starts late/early, use the
    # actual tick). Falls back to s when no character was emitted.
    cand_tick = s if start_tick is None else start_tick
    cands = candidates_at_tick(record, cand_tick, records)
    unique_tick = first_unique_tick(record, records)
    nearest = min(
        records,
        key=lambda r: (levenshtein(generated, r["shimo_kanji"]), r["number"]),
    )["number"]
    exact = generated == target
    return {
        "number": record["number"],
        "generated": generated,
        "target": target,
        "exact": exact,
        "edit_distance": levenshtein(generated, target),
        "first_char_correct": bool(generated) and generated[0] == target[0],
        "candidates_at_start": [r["number"] for r in cands],
        "candidate_count": len(cands),
        "unique_at_start": len(cands) == 1,
        "unique_tick": unique_tick,
        "start_tick": start_tick,
        "start_tick_minus_unique": (None if (start_tick is None or unique_tick is None) else start_tick - unique_tick),
        "ended_with_eos": ended_eos,
        "nearest_number": nearest,
    }


def aggregate(rows):
    n = len(rows)
    lags = [r["start_tick_minus_unique"] for r in rows if r["start_tick_minus_unique"] is not None]
    return {
        "poems": n,
        "exact_rate": sum(r["exact"] for r in rows) / n,
        "avg_edit_distance": sum(r["edit_distance"] for r in rows) / n,
        "first_char_accuracy": sum(r["first_char_correct"] for r in rows) / n,
        "avg_candidates_at_start": sum(r["candidate_count"] for r in rows) / n,
        "unique_rate_at_start": sum(r["unique_at_start"] for r in rows) / n,
        "avg_start_minus_unique": sum(lags) / len(lags) if lags else None,
        "eos_rate": sum(r["ended_with_eos"] for r in rows) / n,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints_hyakunin")
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()

    records = all_records()
    summary = {"poems": len(records), "closed_world_recall": True, "start_delays": [], "baseline": []}

    for s in START_DELAYS:
        base_rows = []
        for r in records:
            b = baseline_reply(r, s + 1, records)
            row = poem_metrics(b["reply"], True, True, s, r, s, records)
            row["baseline_candidates"] = b["candidates"]
            base_rows.append(row)
        base_agg = aggregate(base_rows)
        base_agg.update({"predictor": "prefix baseline (no learning)", "start_delay": s})
        summary["baseline"].append({"metrics": base_agg, "per_poem": base_rows})

        ckpt = args.checkpoint_dir / f"start_{s}"
        if not (ckpt / "config.json").exists():
            print(f"skip start {s}: no checkpoint at {ckpt}")
            continue
        model, config, vocab = load_checkpoint(ckpt, device=args.device)
        model_rows = []
        for r in records:
            gen = model_generate(model, r, vocab, max_ticks=MAX_TICKS)
            row = poem_metrics(
                gen["generated"],
                gen["start_tick"] is not None,
                gen["ended_with_eos"],
                gen["start_tick"],
                r,
                s,
                records,
            )
            row["tick_tokens"] = gen["tick_tokens"]
            model_rows.append(row)
        model_agg = aggregate(model_rows)
        model_agg.update({"predictor": f"trained DSM (start {s})", "start_delay": s})
        summary["start_delays"].append({
            "start_delay": s,
            "metrics": model_agg,
            "per_poem": model_rows,
        })
        print(
            f"s={s:2d} baseline exact {base_agg['exact_rate']:.2f} | model exact {model_agg['exact_rate']:.2f} "
            f"edit {model_agg['avg_edit_distance']:.2f} first {model_agg['first_char_accuracy']:.2f} "
            f"eos {model_agg['eos_rate']:.2f} unique {model_agg['unique_rate_at_start']:.2f}",
            flush=True,
        )

    out = ROOT / "results" / "hyakunin_eval_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    lines = [
        "# 百人一首タスク（上の句の点字セル列→下の句）の評価",
        "",
        "- 対象: 小倉百人一首 100 首すべて（閉じた世界の想起。学習にも同じ100首を使う。未知データへの精度ではない）",
        "- 入力: 上の句の読み（カタカナ）を libkuraji `translate_with_pos` で点字化したセル列、1セル/tick、末尾にEOS、あとはPAD",
        "- 出力: 下の句の漢字仮名交じり文、1文字/tick、PAD、EOS",
        "- 開始遅延 s: 下の句1文字目を出すtick（絶対tick）。s時点で届いているのは U_0..U_s（s+1セル）",
        "- 予測器: 接頭辞参照ベースライン（学習なし。接頭辞に一致する候補が複数なら歌番号最小を返す）と、sごとに学習した小さいDSM Transformer",
        "- 生成: 自己回帰。最大64tick。評価は100首すべてを1首ずつ生成",
        "- スクリプト: `scripts/evaluate_hyakunin.py`",
        "",
        "## 開始遅延ごとの評価",
        "",
        "| 予測器 | s | 完全一致率 | 平均編集距離 | 1文字目正解率 | 開始時平均候補数 | 開始時一意確定率 | 開始tick−一意tick平均 | EOS終了率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def row_line(agg, predictor, s):
        lag = agg["avg_start_minus_unique"]
        return (
            f"| {predictor} | {s} | {agg['exact_rate']:.4f} | {agg['avg_edit_distance']:.3f} | "
            f"{agg['first_char_accuracy']:.4f} | {agg['avg_candidates_at_start']:.2f} | "
            f"{agg['unique_rate_at_start']:.4f} | "
            f"{(lag if lag is not None else float('nan')):.3f} | {agg['eos_rate']:.4f} |"
        )

    by_s_base = {b["metrics"]["start_delay"]: b["metrics"] for b in summary["baseline"]}
    for s in START_DELAYS:
        lines.append(row_line(by_s_base[s], "接頭辞参照ベースライン（学習なし）", s))
        m = next((x for x in summary["start_delays"] if x["start_delay"] == s), None)
        if m:
            lines.append(row_line(m["metrics"], f"学習済みDSM（s={s}）", s))
    lines += [
        "",
        "注: ベースラインは接頭辞に一致する候補の下の句をそのまま返す。決まり字以降の s では常に正解する（完全一致率 1）。",
        "注: 開始時平均候補数・開始時一意確定率は、その予測器が実際に出力を始めたtick（最初の非PAD文字を出したtick）で数えた候補集合の値。モデルが開始遅延どおりに始めた場合は s 時点と同じ値になる。",
        "注: モデルが開始遅延どおりに最初の文字を出さなかった歌（s=4の第94首はtick 6、s=12の第76首はtick 13）は、実際の開始tickで候補数を数えているため、ベースライン行と値がわずかに異なる。",
        "注: モデルの平均編集距離は、下の句（平均 12.8 文字）に対する編集距離。",
        "",
        "## 間違えた歌の詳細（モデル）",
        "",
        "| s | 歌番号 | 正解の下の句 | モデル出力 | 最近傍の歌番号 | 開始時候補の歌番号 |",
        "|---:|---:|---|---|---:|---|",
    ]
    for entry in summary["start_delays"]:
        s = entry["start_delay"]
        for row in entry["per_poem"]:
            if row["exact"]:
                continue
            cands = ",".join(str(n) for n in row["candidates_at_start"])
            lines.append(
                f"| {s} | {row['number']} | {row['target']} | {row['generated'] or '（空）'} | "
                f"{row['nearest_number']} | {cands} |"
            )
    lines.append("")
    (ROOT / "docs" / "hyakunin_eval_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote docs/hyakunin_eval_table.md")


if __name__ == "__main__":
    main()
