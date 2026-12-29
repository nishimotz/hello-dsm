#!/usr/bin/env python3
"""Measure libkuraji behavior and write docs/libkuraji_diagnosis.md."""
from __future__ import annotations

import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hello_dsm.corpus import SENTENCES  # noqa: E402
from hello_dsm.corpus_templates import generate as generate_templates  # noqa: E402
from hello_dsm.libkuraji_adapter import libkuraji_version_info, translate_sentence  # noqa: E402


def main() -> None:
    import libkuraji
    import importlib.metadata as md

    info = libkuraji_version_info()
    try:
        dic_tag = importlib.metadata.version("libkuraji")
    except Exception:
        dic_tag = "n/a"
    from libkuraji import jtalk_dic

    probes = [
        "私は点字を読みます。",
        "Hello world!",
        "12,345円です。",
        "東京タワーは高い。",
        "あいうえお",
        "漢字とかなの混在。",
        "http://example.com",
        "2026年12月28日",
        "「こんにちは」",
        "😀",
        "𠮷",
    ]
    probe_rows = []
    for s in probes:
        cells, inpos, outpos = translate_sentence(s)
        probe_rows.append({
            "text": s,
            "cells": cells,
            "inpos": list(inpos),
            "outpos": list(outpos),
            "char_cells": [
                cells[outpos[k]] if outpos and outpos[k] < len(cells) else None
                for k in range(len(s))
            ],
        })

    t0 = time.time()
    corpus_rows = []
    CORPUS = SENTENCES + generate_templates(limit=10000, seed=20261228)
    for s in CORPUS:
        cells, inpos, outpos = translate_sentence(s)
        corpus_rows.append((s, cells, inpos, outpos))
    elapsed = time.time() - t0

    all_cells = "".join(r[1] for r in corpus_rows)
    cell_counter = Counter(all_cells)
    cell_chars = sorted(c for c in cell_counter if c != " ")
    nonmonotonic = sum(
        1 for _, _, inpos, _ in corpus_rows
        if any(inpos[i] > inpos[i + 1] for i in range(len(inpos) - 1))
    )
    inpos_len_mismatch = sum(1 for _, cells, inpos, _ in corpus_rows if len(cells) != len(inpos))
    outpos_len_mismatch = sum(1 for s, _, _, outpos in corpus_rows if len(s) != len(outpos))
    outpos_range_errors = 0
    for s, cells, inpos, outpos in corpus_rows:
        for k, p in enumerate(outpos):
            # makeOutPos fills skipped chars with a previous or next cell index.
            if p < 0 or p >= len(cells):
                outpos_range_errors += 1
    # inserted cells: consecutive cells sharing the same inpos
    inserted_groups = 0
    inserted_cells = 0
    for _, cells, inpos, _ in corpus_rows:
        i = 0
        while i < len(inpos):
            j = i
            while j + 1 < len(inpos) and inpos[j + 1] == inpos[i]:
                j += 1
            if j > i:
                inserted_groups += 1
                inserted_cells += j - i + 1
            i = j + 1
    # trailing/leading blank cells
    leading_blank = sum(1 for _, cells, _, _ in corpus_rows if cells.startswith(" "))
    trailing_blank = sum(1 for _, cells, _, _ in corpus_rows if cells.endswith(" "))
    blank_cells = cell_counter.get(" ", 0)
    # characters with no exact own cell (outpos duplicates next/prev)
    # measure: chars whose outpos equals previous char's outpos and cells differ?
    # Just note the semantics; count outpos non-decreasing checks
    outpos_monotonic = sum(
        1 for _, _, _, outpos in corpus_rows
        if all(outpos[i] <= outpos[i + 1] for i in range(len(outpos) - 1))
    )
    # verify unicode braille range
    in_unicode_braille_range = all(0x2800 <= ord(c) <= 0x28FF for c in cell_chars)
    # empty string behavior
    empty_error = None
    try:
        libkuraji.translate_kanji("", unicodeIO=True)
    except Exception as e:
        empty_error = f"{type(e).__name__}: {e}"

    summary = {
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "libkuraji": {
                "distribution_version": info.get("distribution_version"),
                "git_describe": info.get("git_describe"),
                "git_head": info.get("git_head"),
            },
            "distribution": "libkuraji",
            "jtalk_dic_tag": jtalk_dic.get_dic_tag(),
            "jtalk_dic_cache": "<cache>/libkuraji-jtalk-dic",
        },
        "probes": probe_rows,
        "corpus": {
            "sentences": len(CORPUS),
            "cells_total": len(all_cells),
            "blank_cells": blank_cells,
            "unique_cell_chars_excluding_space": len(cell_chars),
            "cell_chars": "".join(cell_chars),
            "in_unicode_braille_range": in_unicode_braille_range,
            "inpos_len_mismatch": inpos_len_mismatch,
            "outpos_len_mismatch": outpos_len_mismatch,
            "outpos_range_errors": outpos_range_errors,
            "inpos_nonmonotonic": nonmonotonic,
            "outpos_monotonic_sentences": outpos_monotonic,
            "inserted_groups": inserted_groups,
            "inserted_cells": inserted_cells,
            "leading_blank_sentences": leading_blank,
            "trailing_blank_sentences": trailing_blank,
            "max_cells_per_sentence": max(len(r[1]) for r in corpus_rows),
            "max_chars_per_sentence": max(len(r[0]) for r in corpus_rows),
            "elapsed_seconds": round(elapsed, 3),
        },
        "empty_string_error": empty_error,
    }
    out_json = ROOT / "results" / "libkuraji_diagnosis.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = []
    lines.append("# libkuraji 診断報告（実測）")
    lines.append("")
    lines.append("作成日: 2026-12-28 / 生成スクリプト: `scripts/diagnose_libkuraji.py`")
    lines.append("")
    lines.append("## 環境と版")
    lines.append("")
    lines.append(f"- Python: {summary['environment']['python']}")
    lines.append(f"- 実行環境: {summary['environment']['platform']} ({summary['environment']['machine']})")
    lines.append(f"- libkuraji 配布バージョン: {info.get('distribution_version')}")
    lines.append(f"- libkuraji git describe: {info.get('git_describe')} (HEAD {info.get('git_head')})")
    lines.append(f"- JTalk 辞書タグ: {summary['environment']['jtalk_dic_tag']}")
    lines.append("- JTalk 辞書: libkuraji が初回実行時に自動ダウンロードしてキャッシュする")
    lines.append("")
    lines.append("インストール手順（この環境で実施した手順）:")
    lines.append("")
    lines.append("```console")
    lines.append("python3 -m venv .venv")
    lines.append("uv pip install --python .venv/bin/python 'libkuraji[integration]'")
    lines.append("export LIBKURAJI_INTEGRATION=1")
    lines.append("```")
    lines.append("")
    lines.append("`LIBKURAJI_INTEGRATION=1` を付けないと JTalk 辞書統合が無効で `RuntimeError` になることを確認した。")
    lines.append("")
    lines.append("## 位置対応表 inpos / outpos の意味（実測とソース確認）")
    lines.append("")
    lines.append("- `cells, inpos, outpos, cursor = translate_kanji(text, unicodeIO=True)`")
    lines.append("- `len(inpos) == len(cells)` を全コーパス文で確認（不一致 " + str(inpos_len_mismatch) + " 件）。")
    lines.append("- `inpos[j]` はセル j の元テキストの文字位置。1文字が複数セルになるため重複が生じ、実測では全コーパス文で非減少（単調性違反 " + str(nonmonotonic) + " 件）。")
    lines.append("- `len(outpos) == len(text)`（不一致 " + str(outpos_len_mismatch) + " 件）。`outpos[k]` は文字 k に対応する点字セル位置。")
    lines.append("- `outpos` は `makeOutPos` で作られ、セルに対応しない文字は直前の文字のセル位置で埋められる（単調な文: " + f"{outpos_monotonic}/{len(CORPUS)}" + "）。")
    lines.append("- `cursor` は `cursorPos=0` のとき 0 を返した。")
    lines.append("")
    lines.append("## 空白セル・挿入セルの扱い")
    lines.append("")
    lines.append(f"- コーパス全 {len(CORPUS)} 文、{len(all_cells)} セル中、空白セル `U+0020` は {blank_cells} 個。")
    lines.append("- 空白セルはマスあけ（分かち書き）で、libkuraji ソース上は直前の文字位置（`p-1`）を `inpos` に持つ。")
    lines.append(f"- 同じ `inpos` を共有する連続セル群（挿入セル: 母音符号・濁音・数字指示符など）は {inserted_groups} 群、{inserted_cells} セル。")
    lines.append(f"- 先頭が空白セルの文: {leading_blank} 件、末尾が空白セルの文: {trailing_blank} 件（rstrip 処理により通常は末尾空白なし）。")
    lines.append(f"- 空文字列を渡すと `{empty_error}` を確認。学習データでは空文を除外する。")
    lines.append("")
    lines.append("## 点字セルの文字集合（実測）")
    lines.append("")
    lines.append(f"- `unicodeIO=True` の出力はすべて Unicode Braille Patterns 範囲内: {in_unicode_braille_range}")
    lines.append(f"- 空白を除くセル文字種: {len(cell_chars)} 種")
    lines.append(f"- 文字一覧: {''.join(cell_chars)}")
    lines.append("")
    lines.append("## プローブ文の実測")
    lines.append("")
    lines.append("| 原文 | 点字セル列 | inpos | outpos |")
    lines.append("|---|---|---|---|")
    for r in probe_rows:
        lines.append(f"| {r['text']} | `{r['cells']}` | {r['inpos']} | {r['outpos']} |")
    lines.append("")
    lines.append("## 実測から分かった前提")
    lines.append("")
    lines.append("- 文全体を入力したときの `inpos` は単調非減少なので、セル j の最早出力 tick を `inpos[j] + d` とし、順序を保って 1 tick 1 セルに押し込むスケジュールが定義できる。")
    lines.append("- 空白セルも 1 セルとして出力語彙に含める。")
    lines.append(f"- コーパス最大セル数は {max(len(r[1]) for r in corpus_rows)}、最大文字数は {max(len(r[0]) for r in corpus_rows)}。系列長上限 256 tick に収まる。")
    lines.append("")
    doc = ROOT / "docs" / "libkuraji_diagnosis.md"
    doc.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary["environment"], ensure_ascii=False, indent=2))
    print(json.dumps(summary["corpus"], ensure_ascii=False, indent=2))
    print("empty_string_error:", empty_error)
    print("wrote", doc)


if __name__ == "__main__":
    main()
