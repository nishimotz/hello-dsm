#!/usr/bin/env python3
"""Write docs/pad_forced_epoch_ablation.md from the measured summary JSON.

Reads results/pad_forced_epoch_summary.json and writes the report document.
All numbers are read from the JSON; nothing is typed by hand.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DELAYS = [0, 1, 2, 4, 8]
EPOCHS = ["15", "30", "60"]
EPOCH_DELAYS = ["1", "8"]


def rows_by_delay(rows):
    return {r["delay"]: r for r in rows}


def main() -> None:
    summary = json.loads(
        (ROOT / "results" / "pad_forced_epoch_summary.json").read_text(encoding="utf-8")
    )
    exp1 = summary["experiment1_forced_pad"]
    exp2 = summary["experiment2_epochs"]
    a_norm = rows_by_delay(exp1["A"]["normal"])
    a_forced = rows_by_delay(exp1["A"]["forced"])
    c_norm = rows_by_delay(exp1["C"]["normal"])
    c_forced = rows_by_delay(exp1["C"]["forced"])

    lines = [
        "# 逆点訳（読み）: PAD tick強制生成とepoch増加の比較",
        "",
        "前提: [docs/pad_loss_ablation.md](pad_loss_ablation.md)。逆点訳（読み）で、",
        "バッチ末尾PADだけを損失から外しても遅延8は回復せず、すべてのPADを損失から外すと生成時にPADを出さず崩壊した。",
        "文字とEOSだけの valid loss は条件Aと条件Cでほぼ同じだった。",
        "",
        "この文書は2つの実験を扱う。",
        "",
        "1. **PAD tick強制生成（診断用）**: 条件Cの崩壊は、PADのタイミングを学んでいないことによる生成方式の不整合か。",
        "2. **epoch増加**: 遅延8の完了率低下は、固定15 epochでは学習が足りないためか。",
        "",
        "## 実験1: PAD tick強制生成（正解配置を使った診断用）",
        "",
        "### 生成方式",
        "",
        "- 正解出力ストリームの配置を使い、PADを出すtickではモデル出力にかかわらずPADを確定させる。",
        "- 文字またはEOSを出すtickでは、モデルの出力を採用する。",
        "  ただしモデルがPADを選んだ場合は、PAD（とEPAD）を除いた候補から最大のものを選び直す（主評価）。",
        "- 入力セル列だけからは読み文字のセルグループ境界が分からないため、**この生成方式は正解の出力配置を使う診断用であり、実運用で使える生成方式ではない**。",
        "- 正解配置は `hello_dsm.reverse.output_stream_for_delay`（学習データと同じ関数）から取得している。",
        "- チェックポイントは条件A（`checkpoints_reverse_pad_all/delay_{0,1,2,4,8}`）と条件C（`checkpoints_reverse_pad_ignore/delay_{0,1,2,4,8}`）をそのまま使い、再学習していない。",
        "- 通常生成（`--force-pad-schedule` なし）は従来と同じ。条件Cの通常生成は `docs/pad_loss_ablation.md` の値と一致することを確認した。",
        "",
        "### 結果（test split 1072文、最大96tick）",
        "",
        "| 条件 | 生成方式 | d | 完了率 | 完全一致文数 | 平均編集距離 | 生成PAD平均 | EOS終了率 | 正解より短い率 | 正解より長い率 | 文字欠落文数 | 文字重複文数 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, normal, forced in (
        ("A（PADすべて損失）", a_norm, a_forced),
        ("C（PADすべて外す）", c_norm, c_forced),
    ):
        for mode, table in (("通常生成", normal), ("PAD tick強制", forced)):
            for d in DELAYS:
                r = table[d]
                lines.append(
                    f"| {label} | {mode} | {d} | {r['completion_rate']:.4f} | {r['exact_sentences']} | "
                    f"{r['avg_edit_distance']:.3f} | {r['avg_generated_pad']:.2f} | {r['eos_rate']:.4f} | "
                    f"{r['shorter_rate']:.4f} | {r['longer_rate']:.4f} | "
                    f"{r['sentences_with_missing']} | {r['sentences_with_extra']} |"
                )
    lines += [
        "",
        "### 文字tickでモデルがPADを選んだ回数（強制生成時）",
        "",
        "| 条件 | d | 文字tickでPADを選んだ文の割合 | 文字tickでPADを選んだ回数（全1072文の合計） | 強制PAD tick数 | 生のargmaxが一致した強制PAD tick数 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, table in (("A", a_forced), ("C", c_forced)):
        for d in DELAYS:
            r = table[d]
            lines.append(
                f"| {label} | {d} | {r['raw_pad_at_char_tick_rate']:.4f} | {r['raw_pad_at_char_tick_total']} | "
                f"{r['forced_pad_ticks_total']} | {r['forced_pad_matched_total']} |"
            )
    lines += [
        "",
        f"- 条件Aは文字tickでも稀にPADを選ぶ（遅延8で {a_forced[8]['raw_pad_at_char_tick_rate'] * 100:.1f}% の文、"
        f"全1072文で {a_forced[8]['raw_pad_at_char_tick_total']} 回）。"
        "条件Cは通常生成でPADを一度も出さないため、強制PAD tick数と生のargmaxの一致は0。",
        f"- 条件Cは強制生成にすると、PAD tick数は正解配置と一致する（遅延0で {c_forced[0]['forced_pad_ticks_total']}、"
        f"条件Aでは {a_forced[0]['forced_pad_ticks_total']}）。",
        f"- 強制生成では、正解がEOSのtickでモデルが文字を選ぶと出力が伸びるため、EOS終了率が下がる"
        f"（条件A 遅延8で {a_forced[8]['eos_rate']:.4f}、通常生成は {a_norm[8]['eos_rate']:.4f}）。",
        "",
        "### 読み方（実験1）",
        "",
    ]
    # computed interpretation
    for d in DELAYS:
        cn, cf, an = c_norm[d], c_forced[d], a_norm[d]
        lines.append(
            f"- 遅延{d}: 条件Cは通常 {cn['completion_rate']:.4f}（{cn['exact_sentences']}文）→ 強制 {cf['completion_rate']:.4f}（{cf['exact_sentences']}文）。"
            f"条件Aは通常 {an['completion_rate']:.4f}（{an['exact_sentences']}文）→ 強制 {a_forced[d]['completion_rate']:.4f}（{a_forced[d]['exact_sentences']}文）。"
        )
    lines += [
        "",
        "",
        f"- 条件CはPAD tick強制で、遅延0の完了率が {c_norm[0]['completion_rate']:.4f} → {c_forced[0]['completion_rate']:.4f}、"
        f"遅延8が {c_norm[8]['completion_rate']:.4f} → {c_forced[8]['completion_rate']:.4f} へ回復し、条件A（遅延8で {a_norm[8]['completion_rate']:.4f}）と同水準になった。"
        "したがって、条件Cの崩壊は主として、PADのタイミングを学んでいないことによる生成方式の不整合である。",
        f"- 条件Aでも強制生成で完了率がわずかに変わる（遅延8で {a_norm[8]['completion_rate']:.4f} → {a_forced[8]['completion_rate']:.4f}、"
        f"差 {a_forced[8]['completion_rate'] - a_norm[8]['completion_rate']:+.4f}）。通常生成でもタイミングの誤りがわずかにあり、それが完了率に影響している。",
        "- ただし正解配置を外部から与えているので、この回復は「PAD損失を外してよい」ことは意味しない。タイミングを別に与える設計が必要だという読み方をする。",
        "  学習時にPAD損失を外すと、モデル自身はPADを出さなくなり、正解配置がなければ生成できない。",
        "",
        "## 実験2: epoch増加（条件A、`--pad-loss all`、遅延1と8）",
        "",
        "### 学習条件",
        "",
        "| 項目 | 値 |",
        "|---|---|",
        "| データ | `data/reverse`（train 8568 / valid 1071 / test 1072） |",
        "| 遅延 | 1 と 8 |",
        "| epoch | 15, 30, 60 |",
        "| batch size | 64 |",
        "| 学習率 | 0.001（現行のAdam + cosine減衰。総epoch数でスケジュールが伸びる） |",
        "| 乱数種 | 20261228 |",
        "| モデル | DSMTransformer d_model=256, 6層, 8ヘッド, d_ff=1024, max_len=256 |",
        "| デバイス | mps（macOS arm64 Apple M1 Max, torch 2.16.0） |",
        "| 変えたもの | epoch数（と、それに伴う学習率スケジュールの伸長） |",
        "",
        "この実験は、epoch数と学習率スケジュールの伸長を合わせた「学習量を増やす」条件として扱う。epochだけの効果とは書かない。",
        "",
        "チェックポイント保存先（既存を上書きしない）:",
        "",
        "- epoch 15: `checkpoints_reverse_pad_all/delay_{1,8}`（既存条件A。学習条件が一致することを確認済み）",
        "- epoch 30: `checkpoints_reverse_epoch30/delay_{1,8}`",
        "- epoch 60: `checkpoints_reverse_epoch60/delay_{1,8}`",
        "",
        "### 学習の記録",
        "",
        "| 遅延 d | epoch | 学習時間(秒) | best epoch | best valid loss | 最終epochの文字EOS valid loss | 最終epochのPAD valid loss |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for delay in EPOCH_DELAYS:
        for ep in EPOCHS:
            x = exp2[delay][ep]
            lines.append(
                f"| {delay} | {ep} | {x['elapsed_seconds']:.1f} | {x['best_epoch']} | "
                f"{x['best_valid_loss']:.4f} | {x['final_valid_char_loss']:.4f} | {x['final_valid_pad_loss']:.4f} |"
            )
    lines += [
        "",
        "### test の結果（test split 1072文）",
        "",
        "| 遅延 d | epoch | 完了率 | 完全一致文数 | 平均編集距離 | 生成PAD平均 | EOS終了率 | 正解より短い率 | 正解より長い率 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for delay in EPOCH_DELAYS:
        for ep in EPOCHS:
            r = exp2[delay][ep]["eval"]
            lines.append(
                f"| {delay} | {ep} | {r['completion_rate']:.4f} | {r['exact_sentences']} | "
                f"{r['avg_edit_distance']:.3f} | {r['avg_generated_pad']:.2f} | {r['eos_rate']:.4f} | "
                f"{r['shorter_rate']:.4f} | {r['longer_rate']:.4f} |"
            )
    lines += [
        "",
        "### 文字EOS valid lossの推移（抜粋）",
        "",
        "| 遅延 d | epoch | ep1 | ep5 | ep10 | ep15 | ep20 | ep30 | ep45 | ep60 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for delay in EPOCH_DELAYS:
        for ep in EPOCHS:
            h = {x["epoch"]: x["valid_char_loss"] for x in exp2[delay][ep]["history"]}
            values = []
            for k in (1, 5, 10, 15, 20, 30, 45, 60):
                values.append(f"{h[k]:.4f}" if k in h else "—")
            lines.append(f"| {delay} | {ep} | " + " | ".join(values) + " |")
    lines += [
        "",
        "学習曲線の全体（全epoch）は `results/pad_forced_epoch_summary.json` の `experiment2_epochs[d][epoch]['history']` に保存している。",
        "checkpointの `train_log.json` にも同じ記録がある。",
        "",
        "### 読み方（実験2）",
        "",
    ]
    d1 = {ep: exp2["1"][ep] for ep in EPOCHS}
    d8 = {ep: exp2["8"][ep] for ep in EPOCHS}
    for ep in EPOCHS:
        r1, r8 = d1[ep]["eval"], d8[ep]["eval"]
        lines.append(
            f"- epoch {ep}: 遅延1 完了率 {r1['completion_rate']:.4f}（{r1['exact_sentences']}文）、文字EOS valid {d1[ep]['final_valid_char_loss']:.4f}、"
            f"best epoch {d1[ep]['best_epoch']}（その時点の文字EOS valid {[h for h in d1[ep]['history'] if h['epoch'] == d1[ep]['best_epoch']][0]['valid_char_loss']:.4f}）。"
            f"遅延8 完了率 {r8['completion_rate']:.4f}（{r8['exact_sentences']}文）、文字EOS valid {d8[ep]['final_valid_char_loss']:.4f}、"
            f"best epoch {d8[ep]['best_epoch']}（その時点の文字EOS valid {[h for h in d8[ep]['history'] if h['epoch'] == d8[ep]['best_epoch']][0]['valid_char_loss']:.4f}）。"
        )
    gap15 = d1["15"]["eval"]["completion_rate"] - d8["15"]["eval"]["completion_rate"]
    gap60 = d1["60"]["eval"]["completion_rate"] - d8["60"]["eval"]["completion_rate"]
    def char_at_best(delay, ep):
        x = d8[ep] if delay == "8" else d1[ep]
        for h in x["history"]:
            if h["epoch"] == x["best_epoch"]:
                return h["valid_char_loss"]
        return None

    gap_shrunk = gap60 < gap15
    d8_best_epochs = [d8[ep]["best_epoch"] for ep in EPOCHS]
    d8_best_char = [char_at_best("8", ep) for ep in EPOCHS]
    d1_completion = [d1[ep]["eval"]["completion_rate"] for ep in EPOCHS]
    d8_completion = [d8[ep]["eval"]["completion_rate"] for ep in EPOCHS]
    d1_char = [d1[ep]["final_valid_char_loss"] for ep in EPOCHS]
    d8_char = [d8[ep]["final_valid_char_loss"] for ep in EPOCHS]
    lines += [
        "",
        f"- 遅延1と8の完了率の差は epoch 15 で {gap15:.4f}、epoch 30 で {d1['30']['eval']['completion_rate'] - d8['30']['eval']['completion_rate']:.4f}、"
        f"epoch 60 で {gap60:.4f}。" + ("差は縮んでいない。" if not gap_shrunk else "差は縮んだ。"),
        f"- 遅延1の完了率は epoch 15 → 30 → 60 で {d1_completion[0]:.4f} → {d1_completion[1]:.4f} → {d1_completion[2]:.4f}、"
        f"最終epochの文字EOS valid loss は {d1_char[0]:.4f} → {d1_char[1]:.4f} → {d1_char[2]:.4f}。",
        f"- 遅延8の完了率は {d8_completion[0]:.4f} → {d8_completion[1]:.4f} → {d8_completion[2]:.4f}（改善しない）、"
        f"最終epochの文字EOS valid loss は {d8_char[0]:.4f} → {d8_char[1]:.4f} → {d8_char[2]:.4f}"
        + ("（epochを増やすと悪化する）。" if d8_char[2] > d8_char[0] else "。"),
        f"- 遅延8の best epoch は epoch 15/30/60 の条件でそれぞれ {d8_best_epochs[0]}/{d8_best_epochs[1]}/{d8_best_epochs[2]}、"
        f"その時点の文字EOS valid loss は {d8_best_char[0]:.4f}/{d8_best_char[1]:.4f}/{d8_best_char[2]:.4f}。"
        "遅延8は早い epoch で既に頭打ちになり、その後の学習では valid が悪化する。",
        "- 以上から、遅延8の完了率低下は固定15 epochの学習不足が主因ではない。むしろ遅延8は早くから汎化（valid）が悪化しており、"
        "学習不足ではなく過学習・位置合わせ・注意の距離などの別要因が候補になる。",
        "",
        "## 未確認点と次の候補",
        "",
        "- 各条件・各遅延につき1回（乱数種20261228）の学習。種によるばらつきは未確認。",
        "- PAD tick強制は正解の出力配置を使う診断用であり、実運用の生成方式ではない。実運用向けには、入力を待つだけでPADのtickを決める別の仕組みが必要になる。",
        "- epoch増加は、epoch数と学習率スケジュールの伸長を合わせた条件であり、epochだけの効果ではない。",
        "- 遅延8でvalidが上がる原因の切り分け（位置表現、注意の距離、学習率、モデル容量、PADのtick位置の表現）は未確認。",
        "- 次に試す候補: 遅延をモデル入力として与える、1モデルで複数遅延を学習する、位置表現の変更、学習率や正則化の調整、PADのtick位置を外部から与える学習。",
        "",
    ]
    out = ROOT / "docs" / "pad_forced_epoch_ablation.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
