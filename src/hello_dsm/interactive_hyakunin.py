"""Interactive Hyakunin Isshu demo: upper-line braille cells in, lower line out.

The user picks a poem by number, by upper-line text (kanji-kana), or by
reading (hiragana/katakana), then chooses the start delay ``s`` (the tick at
which the first lower-line character is emitted). For each tick the demo shows
the arriving cell, the remaining candidate count (how many poems still match
the cells received so far), and the predictor output. The tick at which the
candidate narrows to one poem is marked.

Predictors:
- ``baseline``: learning-free prefix lookup. At tick ``s`` (cells U_0..U_s)
  it picks the candidates; if several remain, the poem with the smallest
  number is used, and its lower line is emitted one character per tick.
- ``model``: trained DSM Transformer checkpoint for start delay ``s``
  (``checkpoints_hyakunin/start_{s}``), autoregressive.
"""
from __future__ import annotations

import sys
from pathlib import Path

from .hyakunin import (
    START_DELAYS,
    all_records,
    baseline_reply,
    candidates_at_tick,
    first_unique_tick,
    model_generate,
)

_EPAD = "<EPAD>"
_PAD = "<PAD>"
_EOS = "<EOS>"


def to_katakana(text: str) -> str:
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in text)


def normalize_reading(text: str) -> str:
    return "".join(to_katakana(text).split())


def resolve_poem(query: str, records: list[dict] | None = None) -> dict:
    """Resolve a poem by number, upper-line kanji, or reading (full or prefix)."""
    records = records or all_records()
    q = query.strip()
    if not q:
        raise ValueError("空の指定")
    if q.isdigit():
        number = int(q)
        for r in records:
            if r["number"] == number:
                return r
        raise ValueError(f"歌番号 {number} は存在しません（1〜100）")

    q_kanji = "".join(q.split())
    q_reading = normalize_reading(q)

    def matches(r):
        return (
            "".join(r["kami_kanji"].split()) == q_kanji
            or normalize_reading(r["kami_yomi"]) == q_reading
        )

    exact = [r for r in records if matches(r)]
    if len(exact) >= 1:
        return exact[0]

    def prefix_matches(r):
        return (
            "".join(r["kami_kanji"].split()).startswith(q_kanji)
            or normalize_reading(r["kami_yomi"]).startswith(q_reading)
        )

    partial = [r for r in records if prefix_matches(r)]
    if len(partial) == 1:
        return partial[0]
    if len(partial) > 1:
        nums = ", ".join(f"{r['number']}「{r['kami_kanji']}」" for r in partial[:8])
        raise ValueError(f"候補が複数あります: {nums}（歌番号か上の句全体で指定してください）")
    raise ValueError(f"該当する歌がありません: {q!r}")


def checkpoint_for(start_delay: int, checkpoint: Path | None = None) -> Path:
    if checkpoint is not None:
        return checkpoint
    root = Path(__file__).resolve().parents[2]
    return root / "checkpoints_hyakunin" / f"start_{start_delay}"


def build_trace(
    record: dict,
    start_delay: int,
    predictor: str,
    records: list[dict] | None = None,
    checkpoint: Path | None = None,
    max_ticks: int = 64,
) -> dict:
    """Build tick rows for the demo.

    Each row: tick, input (cell / EOS / PAD), candidates (when input arrives),
    unique_here (the candidate count became 1 at this tick), output_char,
    display.
    """
    records = records or all_records()
    cells = record["cells"]
    unique_tick = first_unique_tick(record, records)

    if predictor == "model":
        ckpt = checkpoint_for(start_delay, checkpoint)
        if not (ckpt / "config.json").exists():
            raise FileNotFoundError(
                f"チェックポイントがありません: {ckpt}\n"
                "  学習: .venv/bin/python scripts/train.py --delay "
                f"{start_delay} --delay-prefix start --data-dir data/hyakunin "
                "--out-dir checkpoints_hyakunin --epochs 200 --seed 20261229\n"
                "  データ: LIBKURAJI_INTEGRATION=1 .venv/bin/python scripts/build_hyakunin_dataset.py"
            )
        from .checkpoint import load_checkpoint

        model, config, vocab = load_checkpoint(ckpt)
        gen = model_generate(model, record, vocab, max_ticks=max_ticks)
        tick_tokens = gen["tick_tokens"]
        predicted = gen["generated"]
        generated_ticks = {t: tok for t, tok in enumerate(tick_tokens)}
        eos_tick = gen["eos_tick"]
    else:
        b = baseline_reply(record, start_delay + 1, records)
        predicted = b["reply"]
        generated_ticks = {start_delay + k: ch for k, ch in enumerate(predicted)}
        eos_tick = start_delay + len(predicted)
        tick_tokens = []

    last_tick = max(len(cells), eos_tick + 1 if eos_tick is not None else 0)
    display = ""
    rows = []
    for t in range(last_tick):
        if t < len(cells):
            in_tok, arriving = cells[t], True
        elif t == len(cells):
            in_tok, arriving = _EOS, False
        else:
            in_tok, arriving = _PAD, False

        cands = len(candidates_at_tick(record, t, records)) if arriving else None

        out_tok = tick_tokens[t] if t < len(tick_tokens) else None
        if predictor == "model":
            ch = out_tok
        else:
            ch = generated_ticks.get(t)
            if t == eos_tick:
                ch = _EOS

        output_char = ""
        if ch is not None and ch not in (_PAD, _EPAD, _EOS):
            output_char = ch
            display += ch

        rows.append({
            "tick": t,
            "input": in_tok,
            "candidates": cands,
            "unique_here": arriving and unique_tick is not None and t == unique_tick,
            "output_char": output_char,
            "output_token": ch if ch in (_EOS, _PAD) else output_char,
            "display": display,
        })

    return {
        "number": record["number"],
        "kami_kanji": record["kami_kanji"],
        "kami_yomi": record["kami_yomi"],
        "shimo_kanji": record["shimo_kanji"],
        "cells": cells,
        "start_delay": start_delay,
        "unique_tick": unique_tick,
        "candidates_at_start": [r["number"] for r in candidates_at_tick(record, start_delay, records)],
        "predicted": predicted,
        "exact": predicted == record["shimo_kanji"],
        "rows": rows,
        "predictor": predictor,
    }


def format_trace(trace: dict) -> list[str]:
    lines = []
    predictor_label = {
        "baseline": "接頭辞参照ベースライン（学習なし。複数候補は歌番号最小）",
        "model": "学習済みDSM Transformer（開始遅延ごとに個別学習）",
    }[trace["predictor"]]
    lines.append(f"歌番号 {trace['number']}: {trace['kami_kanji']}（読み: {trace['kami_yomi']}）")
    lines.append(f"上の句のセル列: {trace['cells']}（{len(trace['cells'])}セル）")
    lines.append(f"開始遅延 s={trace['start_delay']} / 予測器: {predictor_label}")
    lines.append(f"下の句（正解）: {trace['shimo_kanji']}")
    lines.append(
        f"決まり字のセル位置: tick {trace['unique_tick']}"
        if trace["unique_tick"] is not None
        else "決まり字のセル位置: なし（絞れない）"
    )
    lines.append(f"出力開始 tick の候補: {trace['candidates_at_start']}（{len(trace['candidates_at_start'])}首）")
    lines.append("tick  入力   候補数  出力  表示")
    for row in trace["rows"]:
        cands = "-" if row["candidates"] is None else str(row["candidates"])
        unique = " ←1首に絞れた" if row["unique_here"] else ""
        out = row["output_char"] or ("<EOS>" if row["output_token"] == _EOS else "")
        lines.append(f"{row['tick']:4d}  {row['input']:<5} {cands:>5}  {out:<4} {row['display']}{unique}")
    lines.append(f"予測結果: {trace['predicted'] or '（空）'} / {'一致' if trace['exact'] else '不一致'}")
    return lines


def run_interactive(
    start_delay: int = 2,
    predictor: str = "baseline",
    checkpoint: Path | None = None,
    stdin=None,
    stdout=None,
    poem: str | None = None,
) -> None:
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    records = all_records()
    if start_delay not in START_DELAYS:
        print(f"開始遅延は {START_DELAYS} のいずれか: {start_delay}", file=stdout)
        return
    print(
        f"百人一首デモ（{predictor}、開始遅延 s={start_delay}）",
        file=stdout,
    )
    print(
        "  上の句を 歌番号 / 漢字仮名交じり / 読み（ひらがな・カタカナ）のいずれかで指定します。",
        file=stdout,
    )
    print("  'list'=一覧 / 's N'=開始遅延を変える / 'quit'=終了", file=stdout)

    def show(query: str):
        try:
            record = resolve_poem(query, records)
        except ValueError as exc:
            print(f"（{exc}）", file=stdout)
            return
        try:
            trace = build_trace(
                record, start_delay, predictor, records, checkpoint=checkpoint
            )
        except FileNotFoundError as exc:
            print(f"（{exc}）", file=stdout)
            return
        print("", file=stdout)
        for line in format_trace(trace):
            print(line, file=stdout)
        print("", file=stdout)

    if poem:
        show(poem)
        if stdin is None:
            return

    while True:
        print("上の句（歌番号/本文/読み）> ", end="", file=stdout)
        stdout.flush()
        try:
            line = stdin.readline()
        except KeyboardInterrupt:
            break
        if not line:
            break
        raw = line.strip()
        if raw in ("quit", "exit", "q"):
            break
        if raw == "list":
            for r in records:
                print(f"  {r['number']:3d} {r['kami_kanji']} / {r['kami_yomi']}", file=stdout)
            continue
        if raw.startswith("s "):
            try:
                s = int(raw.split(None, 1)[1])
            except ValueError:
                print(f"（開始遅延は {START_DELAYS}）", file=stdout)
                continue
            if s not in START_DELAYS:
                print(f"（開始遅延は {START_DELAYS}）", file=stdout)
                continue
            start_delay = s
            print(f"（開始遅延を s={s} に変更）", file=stdout)
            continue
        if not raw:
            continue
        show(raw)
    print("", file=stdout)


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        description="Interactive Hyakunin Isshu demo (upper-line braille cells in, lower-line kanji-kana text out)"
    )
    ap.add_argument("--delay", "--start-delay", dest="start_delay", type=int, default=2,
                    help="start delay s: tick at which the first lower-line character is emitted")
    ap.add_argument("--predictor", choices=["baseline", "model"], default="baseline")
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--poem", default=None, help="poem number, upper-line text, or reading")
    args = ap.parse_args(argv)
    run_interactive(
        start_delay=args.start_delay,
        predictor=args.predictor,
        checkpoint=args.checkpoint,
        poem=args.poem,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
