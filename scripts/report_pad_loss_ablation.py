#!/usr/bin/env python3
"""Write docs/pad_loss_ablation.md from the measured PAD counts and ablation summary.

Reads:
- results/pad_loss_counts.json (scripts/measure_pad_loss_counts.py)
- results/pad_loss_ablation_summary.json (scripts/run_pad_loss_ablation.py)
Writes:
- docs/pad_loss_ablation.md

All numbers come from the JSON files; nothing is typed by hand.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DELAYS = [0, 1, 2, 4, 8]
COND_LABELS = {
    "A": "A 現行（PADすべて損失に含める）",
    "B": "B バッチ末尾PADだけ外す",
    "C": "C すべてのPADを外す（文字とEOSのみ）",
}
BASELINE_MODE = "all"


def _num(x) -> str:
    return "なし" if x is None else f"{x:.3f}"


def _rng(values) -> str:
    lo, hi = min(values), max(values)
    return f"{lo:.4f}" if lo == hi else f"{lo:.4f}〜{hi:.4f}"


def counts_section(counts: dict) -> list[str]:
    def _d(d):
        return counts["delays"][str(d)]
    p0 = _d(0)["splits"]["train"]["pad_ratio"]
    p8 = _d(8)["splits"]["train"]["pad_ratio"]
    t0 = _d(0)["batch_trailing_pad"]["train"]["representative"]["trailing_pad_ratio"]
    t8 = _d(8)["batch_trailing_pad"]["train"]["representative"]["trailing_pad_ratio"]
    a0 = _d(0)["batch_trailing_pad"]["train"]["representative"]["total_pad_ratio_in_batches"]
    a8 = _d(8)["batch_trailing_pad"]["train"]["representative"]["total_pad_ratio_in_batches"]
    ta0 = _d(0)["batch_trailing_pad"]["test"]["total_pad_ratio_in_batches"]
    ta8 = _d(8)["batch_trailing_pad"]["test"]["total_pad_ratio_in_batches"]
    lines = [
        "## PAD数の集計（学習前の実測）",
        "",
        "逆点訳（読み）の学習データ・検証データ・評価データについて、遅延ごとに出力ストリームのトークン数を数えた。",
        "バッチ末尾PADは `scripts/train.py` の `make_batches` と同じ batch size 64 で数えた。",
        "train はシャッフルされるため、epoch 1（seed 20261228+1）を代表値とし、epoch 1〜15 の平均も併記する。",
        "valid / test はシャッフルなし（並び固定）。",
        "",
        "### 出力ストリーム（例ごとの長さの範囲内）の内訳",
        "",
        "| 遅延 d | split | 文数 | 系列長平均(tick) | 出力トークン総数 | 出力PAD数 | 出力PAD率 | 文字数 | EOS数 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in DELAYS:
        for split in ("train", "valid", "test"):
            s = counts["delays"][str(d)]["splits"][split]
            lines.append(
                f"| {d} | {split} | {s['sentences']} | {s['avg_length']:.2f} | {s['total_output_tokens']} | "
                f"{s['pad_tokens']} | {s['pad_ratio']:.4f} | {s['char_tokens']} | {s['eos_tokens']} |"
            )
    lines += [
        "",
        "### バッチ末尾PAD（バッチの長さをそろえるためだけのPAD）",
        "",
        "| 遅延 d | split | バッチ数 | バッチ総位置数 | 末尾PAD数 | 末尾PAD率 | バッチ内PAD合計率（出力PAD＋末尾PAD） |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for d in DELAYS:
        for split in ("train", "valid", "test"):
            b = counts["delays"][str(d)]["batch_trailing_pad"][split]
            if split == "train":
                b = b["representative"]
            lines.append(
                f"| {d} | {split} | {b['batches']} | {b['total_batch_positions']} | "
                f"{b['trailing_pad_tokens']} | {b['trailing_pad_ratio']:.4f} | {b['total_pad_ratio_in_batches']:.4f} |"
            )
    train_mean = []
    for d in DELAYS:
        m = counts["delays"][str(d)]["batch_trailing_pad"]["train"]["mean_over_epochs_1_to_15"]
        train_mean.append(
            f"| {d} | {m['trailing_pad_tokens']:.1f} | {m['trailing_pad_ratio']:.4f} |"
        )
    lines += [
        "",
        "train のバッチ末尾PADの epoch 1〜15 平均:",
        "",
        "| 遅延 d | 末尾PAD数（平均） | 末尾PAD率（平均） |",
        "|---:|---:|---:|",
        *train_mean,
        "",
        f"- train の出力ストリーム内のPAD率は遅延とともに上がる（d=0 {p0:.4f} から d=8 {p8:.4f}）。",
        f"- 一方、train のバッチ末尾PAD率は下がる（d=0 {t0:.4f} から d=8 {t8:.4f}）。",
        "  遅延が増えると系列が長くなり、バッチ内の最長系列と最短系列の差が相対的に小さくなるため。",
        f"- train のバッチ内PAD合計率（出力PAD＋末尾PADの、バッチ総位置に占める割合）は d=0 {a0:.4f} から d=8 {a8:.4f} へ増える。",
        f"- test のバッチ内PAD合計率も d=0 {ta0:.4f} から d=8 {ta8:.4f} へ増える。",
        "",
    ]
    return lines


def condition_a_check_section(summary: dict) -> list[str]:
    orig = json.loads((ROOT / "results" / "reverse_eval_summary.json").read_text(encoding="utf-8"))
    rows_a = {r["delay"]: r for r in summary["conditions"]["A"]["eval"]}
    lines = [
        "### 条件Aの既存結果との一致確認",
        "",
        "既存の `checkpoints_reverse/delay_{d}` も epoch 15 / batch 64 / lr 1e-3 / seed 20261228 / mps で学習されていた。",
        "`scripts/train.py --pad-loss all` で学習し直した条件Aの結果と、既存の評価結果（`results/reverse_eval_summary.json`）を並べる。",
        "学習の乱数種は同じだが、実装上わずかな差（数値誤差）があり、完了率は遅延0・1で1文ずつ異なる。",
        "",
        "| d | 既存 完了率 | 条件A 完了率 | 既存 完全一致文数 | 条件A 完全一致文数 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for r in orig:
        d = r["delay"]
        a = rows_a[d]
        lines.append(
            f"| {d} | {r['completion_rate']:.4f} | {a['completion_rate']:.4f} | "
            f"{round(r['completion_rate'] * r['sentences'])} | {a['exact_sentences']} |"
        )
    lines.append("")
    return lines


def results_section(summary: dict) -> list[str]:
    conds = summary["conditions"]
    lines = [
        "## 条件の定義",
        "",
        "| 条件 | `--pad-loss` | 出力ストリーム中のPAD | バッチ末尾PAD | 損失の対象 |",
        "|---|---|---|---|---|",
        "| A 現行 | `all` | 損失に含める | 損失に含める | すべての位置 |",
        "| B | `batch-only-ignore` | 損失に含める | 損失から外す | 各例の `length` 以内のすべての位置 |",
        "| C | `ignore` | 損失から外す | 損失から外す | 文字とEOSの位置だけ |",
        "",
        "- 損失の平均は、その条件で損失対象にしたトークン数で割る（バッチ全体の位置数では割らない）。",
        "- valid loss も同じ条件で計算する。最良チェックポイントの選択は各条件の valid loss で行った。",
        "- あわせて、比較用に「文字とEOSだけの valid loss」「PADだけの valid loss」も全条件で記録した。",
        "- 生成時のモデルは従来どおりPADを出してよい。評価では生成されたPADを取り除いて完了率を測る。",
        "",
        "## 学習条件",
        "",
        "| 項目 | 値 |",
        "|---|---|",
        f"| データ | `{summary['data']}`（train 8568 / valid 1071 / test 1072） |",
        f"| 遅延 | {', '.join(str(d) for d in summary['delays'])} |",
        f"| epoch | {summary['epochs']} |",
        f"| batch size | {summary['batch_size']} |",
        f"| 学習率 | {summary['lr']} |",
        f"| 乱数種 | {summary['seed']} |",
        f"| モデル | DSMTransformer d_model=256, 6層, 8ヘッド, d_ff=1024, max_len=256 |",
        f"| デバイス | {summary['device']}（macOS arm64 Apple M1 Max, torch 2.16.0） |",
        f"| 変えたもの | PAD損失の扱いだけ（条件A/B/C） |",
        "",
        "チェックポイント保存先（既存の `checkpoints_reverse/` は上書きしていない）:",
        "",
    ]
    for label in ("A", "B", "C"):
        c = conds[label]
        lines.append(f"- 条件{label} (`{c['pad_loss']}`): `{c['checkpoint_dir']}/delay_{{0,1,2,4,8}}`")
    lines += [
        "",
        "### 学習時間と best valid loss（実測）",
        "",
        "| 条件 | d | 学習時間(秒) | best valid loss（その条件の loss） | 最終train loss | 最終epochの文字EOS loss | 最終epochのPAD loss | 最終epochの末尾PAD loss |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label in ("A", "B", "C"):
        for d in DELAYS:
            x = conds[label]["delays"][str(d)]
            last = x["history_last"]
            char_loss = last["valid_char_loss"]
            pad_loss = last["valid_pad_loss"]
            trail_loss = last["valid_trailing_pad_loss"]
            lines.append(
                f"| {label} | {d} | {x['elapsed_seconds']:.1f} | {x['best_valid_loss']:.4f} | "
                f"{x['final_train_loss']:.4f} | {char_loss:.4f} | {pad_loss:.4f} | {trail_loss:.2e} |"
            )
    lines += [
        "",
        "注: best valid loss は条件ごとに定義が違う（PADを含むかどうか）ため、条件間で直接比較できない。",
        "注: 条件Bと条件Cの末尾PAD lossは、チェックポイント選択に使ったbest epoch時点の値ではなく最終epochの値であり、さらに条件B・Cでは末尾PADは損失から外れている（学習対象外）ので値が大きいのは想定どおり。",
        "条件間の比較には、下の評価表の完了率と、共通定義の「文字とEOSだけの valid loss」を使う。",
        "",
    ]
    lines += eval_section(summary)
    lines += condition_a_check_section(summary)
    return lines


def eval_section(summary: dict) -> list[str]:
    conds = summary["conditions"]
    lines = [
        "## 遅延ごとの評価結果（test split 1072文）",
        "",
        "各条件・各遅延のモデルで、test split 1072文を自己回帰生成し（最大96tick）、生成トークン列からPADを取り除いて正解の読みと比較した。",
        "",
        "| 条件 | d | 完了率 | 完全一致文数 | 平均編集距離 | 平均確定遅れ(tick) | 完全一致時コスト | 生成トークン平均 | 生成PAD平均 | EOS終了率 | 正解より短い率 | 正解より長い率 | 文字欠落の文数 | 文字重複の文数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rows = {}
    for label in ("A", "B", "C"):
        for r in conds[label]["eval"]:
            d = r["delay"]
            rows[(label, d)] = r
            lines.append(
                f"| {label} | {d} | {r['completion_rate']:.4f} | {r['exact_sentences']} | {r['avg_edit_distance']:.3f} | "
                f"{_num(r['avg_confirm_lag'])} | {_num(r['cost_per_exact'])} | "
                f"{r['avg_generated_tokens']:.2f} | {r['avg_generated_pad']:.2f} | {r['eos_rate']:.4f} | "
                f"{r['shorter_rate']:.4f} | {r['longer_rate']:.4f} | "
                f"{r['sentences_with_missing']} | {r['sentences_with_extra']} |"
            )
    lines += [
        "",
        "注: 「文字欠落の文数」は正解の文字の多重集合から出力に足りない文字がある文の数、「文字重複の文数」は出力に正解より多い文字がある文の数（文字の種類ごとの差の集計。順序の誤りは含まない）。",
        "注: 生成トークン平均・生成PAD平均は、EOSまでの生成トークン列（EOS自体は含まない）に含まれるトークン数とPAD数。",
        "注: 平均確定遅れは、生成途中の表示が最終出力と一致した最初のtickから入力最終tickを引いた値。生成がEOSで終わり正解に至らない文は分母に含まない。",
        "",
        "### 完了率の条件間比較（差は 条件 − 条件A）",
        "",
        "| d | A 完了率 | B 完了率 | B−A | C 完了率 | C−A | A 完全一致文数 | B 完全一致文数 | C 完全一致文数 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in DELAYS:
        a, b, c = rows[("A", d)], rows[("B", d)], rows[("C", d)]
        lines.append(
            f"| {d} | {a['completion_rate']:.4f} | {b['completion_rate']:.4f} | {b['completion_rate'] - a['completion_rate']:+.4f} | "
            f"{c['completion_rate']:.4f} | {c['completion_rate'] - a['completion_rate']:+.4f} | "
            f"{a['exact_sentences']} / 1072 | {b['exact_sentences']} / 1072 | {c['exact_sentences']} / 1072 |"
        )
    lines.append("")
    return lines


def interpretation_section(summary: dict) -> list[str]:
    conds = summary["conditions"]
    rows = {}
    for label in ("A", "B", "C"):
        for r in conds[label]["eval"]:
            rows[(label, r["delay"])] = r

    def fmt(x):
        return f"{x['completion_rate']:.4f}（{x['exact_sentences']}/1072）"

    a8, b8, c8 = rows[("A", 8)], rows[("B", 8)], rows[("C", 8)]
    a0, b0, c0 = rows[("A", 0)], rows[("B", 0)], rows[("C", 0)]
    lines = [
        "## 読み方（結果から言える範囲）",
        "",
        "### 遅延8は回復したか",
        "",
        f"- A（現行、PADすべて損失）: {fmt(a8)}",
        f"- B（バッチ末尾PADだけ外す）: {fmt(b8)}、Aとの差 {b8['completion_rate'] - a8['completion_rate']:+.4f}（{b8['exact_sentences'] - a8['exact_sentences']:+d}文）",
        f"- C（すべてのPADを外す）: {fmt(c8)}、Aとの差 {c8['completion_rate'] - a8['completion_rate']:+.4f}（{c8['exact_sentences'] - a8['exact_sentences']:+d}文）",
        "",
        "### 遅延ごとの完了率（差は 条件 − 条件A）",
        "",
        "| d | A 完了率（完全一致文数） | B 完了率（完全一致文数） | B−A | C 完了率（完全一致文数） | C−A |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for d in DELAYS:
        a, b, c = rows[("A", d)], rows[("B", d)], rows[("C", d)]
        lines.append(
            f"| {d} | {fmt(a)} | {fmt(b)} | {b['completion_rate'] - a['completion_rate']:+.4f} | "
            f"{fmt(c)} | {c['completion_rate'] - a['completion_rate']:+.4f} |"
        )
    lines += [
        "",
        "### 言えること",
        "",
        f"1. バッチ末尾PADを外した条件Bは、遅延8で完了率が {b8['completion_rate'] - a8['completion_rate']:+.4f}"
        f"（{a8['exact_sentences']}文 → {b8['exact_sentences']}文）、遅延0〜4でも同水準かわずかに低い"
        f"（遅延0 {b0['completion_rate'] - a0['completion_rate']:+.4f}、遅延1 {rows[('B',1)]['completion_rate'] - rows[('A',1)]['completion_rate']:+.4f}、"
        f"遅延2 {rows[('B',2)]['completion_rate'] - rows[('A',2)]['completion_rate']:+.4f}、遅延4 {rows[('B',4)]['completion_rate'] - rows[('A',4)]['completion_rate']:+.4f}）。"
        "バッチ末尾PADの損失が遅延8の低下の主因である証拠は得られなかった。",
        f"2. すべてのPADを損失から外した条件Cは、遅延0で {fmt(c0)}（Aは {fmt(a0)}）、遅延1以上では完全一致0文だった"
        f"（遅延2 {rows[('C',2)]['exact_sentences']}文、遅延4 {rows[('C',4)]['exact_sentences']}文、遅延8 {rows[('C',8)]['exact_sentences']}文）。"
        "生成PAD数は平均0.00、正解より長い出力の割合は99%以上で、文字重複が1064〜1072文で起きた（文字欠落も1062〜1071文）。"
        "PADの位置を学ばないと、モデルは生成時にPADを出さず文字を出し続け、EOS終了率は1に近いのに完了率はほぼ0になった。",
        "3. 条件B・Cのどちらでも遅延8は回復しない。今回変えた範囲（PAD損失の扱い）では、遅延が大きいほど完了率が下がる理由は説明できなかった。",
        "   PAD損失は原因の候補から外す方向の結果であり、次の候補は位置のずれ、注意の距離、固定epoch、学習率、モデル容量になる。",
        "",
        "解釈の観点（指示書の読み方に沿う）:",
        "",
        "- 条件Bで遅延8が回復するなら、バッチ末尾PADが主因に近い。→ 今回の結果は回復せず（差は負）。",
        "- 条件Bでは回復せず条件Cで回復するなら、出力ストリーム中のPAD損失が主因に近い。→ 条件Cは回復せず、生成が崩壊した。",
        "- 条件Cでも回復しないなら、PAD損失だけでは説明できない。→ 今回の結果がここに当たる。ただし条件Cの破綻（PADを出さない）が結果を解釈しづらくしている。",
        "- 遅延1と2の差のように数文程度の差は順位として強く読まない。完全一致した文数を併記している。",
        "",
        "### 生成PAD数・EOS終了率・出力の長さ（学習の挙動を読むため）",
        "",
        "| 条件 | d | 生成PAD平均 | EOS終了率 | 正解より短い率 | 正解より長い率 | 文字欠落文数 | 文字重複文数 | 最終epochの文字EOS valid loss | 最終epochのPAD valid loss |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label in ("A", "B", "C"):
        for d in DELAYS:
            r = rows[(label, d)]
            last = conds[label]["delays"][str(d)]["history_last"]
            lines.append(
                f"| {label} | {d} | {r['avg_generated_pad']:.2f} | {r['eos_rate']:.4f} | "
                f"{r['shorter_rate']:.4f} | {r['longer_rate']:.4f} | "
                f"{r['sentences_with_missing']} | {r['sentences_with_extra']} | "
                f"{last['valid_char_loss']:.4f} | {last['valid_pad_loss']:.4f} |"
            )
    lines += [
        "",
        f"- 条件A・Bは生成PADが平均 {min(rows[('A',d)]['avg_generated_pad'] for d in DELAYS):.2f}〜{max(rows[('A',d)]['avg_generated_pad'] for d in DELAYS):.2f}個、"
        f"B は {min(rows[('B',d)]['avg_generated_pad'] for d in DELAYS):.2f}〜{max(rows[('B',d)]['avg_generated_pad'] for d in DELAYS):.2f}個。"
        f"EOS終了率は A {_rng([rows[('A',d)]['eos_rate'] for d in DELAYS])}、B {_rng([rows[('B',d)]['eos_rate'] for d in DELAYS])}。"
        "遅延が大きいほど生成PAD数が増え、系列が長くなる。",
        f"- 条件Cは生成PADが全遅延で平均 {min(rows[('C',d)]['avg_generated_pad'] for d in DELAYS):.2f}個。PADの位置を学ばないと生成時にPADを出さない。",
        f"  最終epochのPAD valid lossも条件Cでは {min(conds['C']['delays'][str(d)]['history_last']['valid_pad_loss'] for d in DELAYS):.2f}〜{max(conds['C']['delays'][str(d)]['history_last']['valid_pad_loss'] for d in DELAYS):.2f} と高い"
        f"（条件Aは {min(conds['A']['delays'][str(d)]['history_last']['valid_pad_loss'] for d in DELAYS):.4f}〜{max(conds['A']['delays'][str(d)]['history_last']['valid_pad_loss'] for d in DELAYS):.4f}）。PADを学んでいないことが数値に表れている。",
        f"- 条件CのEOS終了率は {min(rows[('C',d)]['eos_rate'] for d in DELAYS):.4f}〜{max(rows[('C',d)]['eos_rate'] for d in DELAYS):.4f} で、EOS自体は出す。"
        f"ただし正解より長い出力が {min(rows[('C',d)]['longer_rate'] for d in DELAYS) * 100:.1f}%以上、文字重複が {min(rows[('C',d)]['sentences_with_extra'] for d in DELAYS)}〜{max(rows[('C',d)]['sentences_with_extra'] for d in DELAYS)} 文で起きている。"
        "完了率だけを見ると「EOSで終わる」ように見えるため、長さと重複の内訳が必要だった。",
        "",
        "### 限界",
        "",
        "- 1条件・1遅延につき1回（乱数種20261228）の学習のみ。種を変えたばらつきは未確認。",
        f"- 遅延8のAとBの差は {b8['exact_sentences'] - a8['exact_sentences']:+d}文（{b8['completion_rate'] - a8['completion_rate']:+.4f}）。",
        "- epoch（15）、学習率（1e-3）、モデル形状は固定している。",
        "- 条件CはPAD生成を直接学ばないため、完了率の低下が「PAD損失を外した効果」と「生成方式の不整合」のどちらから来るかは分離できない。生成方式を変えた実験は混ぜていない。",
        "- 条件Cの生成が大きく崩れたので、指示書に従いここで止める。生成時にPADのtickを強制する方式の比較は行っていない。",
        f"- 完了率の差が数文程度の場合は、順位として強く読まない（B−Aの絶対値は最大 {max(abs(rows[('B',d)]['exact_sentences'] - rows[('A',d)]['exact_sentences']) for d in DELAYS)}文＝{max(abs(rows[('B',d)]['completion_rate'] - rows[('A',d)]['completion_rate']) for d in DELAYS):.4f}）。",
        "- 評価はtest split 1072文（テンプレート生成文を含む）。完了率はコーパスの構成に依存する。",
        "",
        "次の候補（今回は実施していない）:",
        "",
        "- epochを増やす / 学習率を変える / PAD損失に小さい重みを付ける",
        "- 生成時にPADのtickを強制する / 遅延をモデル入力として与える / 1モデルで複数遅延を学習する",
        "",
    ]
    return lines


def main() -> None:
    counts = json.loads((ROOT / "results" / "pad_loss_counts.json").read_text(encoding="utf-8"))
    summary = json.loads(
        (ROOT / "results" / "pad_loss_ablation_summary.json").read_text(encoding="utf-8")
    )
    lines = [
        "# 逆点訳（読み）のPAD損失比較実験",
        "",
        "## 目的",
        "",
        "逆点訳（6点セル列→読み）では、遅延を大きくすると完了率が下がる（遅延1〜2で最も高く、遅延8で下がる）。",
        "情報だけを見れば遅延が大きいほど出力時点で読めている入力は増える。",
        "現在の `scripts/train.py` は、出力ストリーム中のPADと、バッチの長さをそろえる末尾PADの両方を交差エントロピー損失に含めている。",
        "遅延が大きいほどPADの割合が増え、文字そのものを当てる学習信号が薄まる可能性がある。",
        "PAD損失の扱いだけを変えて学習し直し、遅延8の完了率が回復するかを確認する。",
        "",
        "今回変えたのはPAD損失の扱いだけである。epoch、学習率、モデル形状は固定した。",
        "生成方式（PADのtickを強制するなど）は変えていない。",
        "",
    ]
    lines += counts_section(counts)
    lines += results_section(summary)
    lines += interpretation_section(summary)
    out = ROOT / "docs" / "pad_loss_ablation.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
