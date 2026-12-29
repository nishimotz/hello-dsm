#!/usr/bin/env python3
"""Evaluate shiritori-dialogue checkpoints per delay (batched, per input word).

For each test input word the model reads its braille cells and generates one
reply word autoregressively. A reply is *valid* when it is in the bundled
lexicon, starts with the last mora of the input word, and differs from the
input word. The canonical reply is the shortest candidate (ties broken by
lexicographic order); the learning-free baseline is the lexicon lookup of that
canonical reply.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hello_dsm.checkpoint import load_checkpoint  # noqa: E402
from hello_dsm.metrics import levenshtein  # noqa: E402
from hello_dsm.shiritori import (  # noqa: E402
    canonical_reply,
    first_mora,
    is_valid_reply,
    last_mora,
    load_lexicon,
    reply_candidates,
)

DELAYS = [0, 1, 2, 4, 8]


def _encode_inputs(records, vocab):
    in_m = vocab["input_to_id"]
    unk = vocab["unk_in"]
    return [[in_m.get(c, unk) for c in r["cells"]] + [vocab["eos_in"]] for r in records]


def generate_batch(model, records, vocab, max_new: int = 32, batch_size: int = 256):
    """Return (final_reply, displays) for a list of records."""
    pad_in = vocab["pad_in"]
    bos_out = vocab["bos_out"]
    out_vocab = vocab["output"]
    device = next(model.parameters()).device
    enc = _encode_inputs(records, vocab)
    results = []
    model.eval()
    for start in range(0, len(records), batch_size):
        chunk = enc[start:start + batch_size]
        b = len(chunk)
        t_limit = min(model.max_len, max_new)
        inp = torch.full((b, t_limit), pad_in, dtype=torch.long)
        for i, ids in enumerate(chunk):
            n = min(len(ids), t_limit)
            inp[i, :n] = torch.tensor(ids[:n], dtype=torch.long)
        inp = inp.to(device)
        prev = torch.full((b, 1), bos_out, dtype=torch.long, device=device)
        generated: list[list[str]] = [[] for _ in range(b)]
        displays: list[list[str]] = [[] for _ in range(b)]
        finished = torch.zeros(b, dtype=torch.bool, device=device)
        for t in range(t_limit):
            with torch.no_grad():
                logits = model(inp[:, : t + 1], prev)[:, -1, :]
                nid = logits.argmax(dim=-1)
            toks = [out_vocab[int(x)] for x in nid.tolist()]
            for i, tok in enumerate(toks):
                if finished[i].item():
                    continue
                if tok == "<EOS>":
                    finished[i] = True
                    continue
                generated[i].append(tok)
                displays[i].append("".join(x for x in generated[i] if x not in ("<PAD>", "<EPAD>")))
            prev = torch.cat([prev, nid.unsqueeze(1)], dim=1)
            if finished.all():
                break
        for i in range(b):
            final = "".join(generated[i]).replace("<PAD>", "").replace("<EPAD>", "")
            results.append((final, displays[i]))
    return results


def eval_all(model, records, vocab, lexicon):
    gens = generate_batch(model, records, vocab)
    out = []
    for record, (final, display) in zip(records, gens):
        word = record["word"]
        canon = canonical_reply(word, lexicon)
        cands = reply_candidates(word, lexicon)
        valid = is_valid_reply(final, word, lexicon)
        nearest = min((levenshtein(final, c) for c in cands), default=len(final))
        rewrites = 0
        for t in range(1, len(display)):
            a, b = display[t - 1], display[t]
            common = min(len(a), len(b))
            for p in range(common):
                if a[p] != b[p]:
                    rewrites += 1
            if len(a) > len(b):
                rewrites += len(a) - len(b)
        confirm_tick = None
        for t, d in enumerate(display):
            if d == final:
                confirm_tick = t
                break
        last_input_tick = len(record["cells"]) - 1
        confirm_lag = None if confirm_tick is None else max(0, confirm_tick - last_input_tick)
        out.append({
            "word": word,
            "reply": final,
            "valid": valid,
            "exact_canonical": final == canon,
            "edit_distance_canonical": levenshtein(final, canon),
            "edit_distance_nearest": nearest,
            "rewrites": rewrites,
            "confirm_lag": confirm_lag,
            "trial_ticks": (confirm_tick + 1) if confirm_tick is not None else len(display),
            "starts_with_last_mora": first_mora(final) == last_mora(word) if final else False,
        })
    return out


def baseline_rows(records, lexicon):
    out = []
    for record in records:
        word = record["word"]
        canon = canonical_reply(word, lexicon)
        out.append({
            "word": word,
            "reply": canon,
            "valid": True,
            "exact_canonical": True,
            "edit_distance_canonical": 0,
            "edit_distance_nearest": 0,
            "rewrites": 0,
            "trial_ticks": len(record["cells"]) + len(canon),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "shiritori")
    ap.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints_shiritori")
    ap.add_argument("--split", default="test")
    ap.add_argument("--delay", type=int, action="append")
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()
    delays = args.delay or DELAYS

    inter = json.loads((args.data_dir / "intermediate.json").read_text(encoding="utf-8"))
    lexicon = load_lexicon()
    pairs = inter["splits"][args.split]["records"]
    # one record per input word (the model outputs one reply per word)
    by_word: dict[str, dict] = {}
    for r in pairs:
        by_word.setdefault(r["word"], {"word": r["word"], "cells": r["cells"], "reply": r["reply"]})
    records = [by_word[w] for w in sorted(by_word)]

    baseline = baseline_rows(records, lexicon)
    total = len(baseline)
    rows = [{
        "delay": None,
        "split": args.split,
        "words": total,
        "valid_rate": sum(r["valid"] for r in baseline) / total,
        "canonical_match_rate": sum(r["exact_canonical"] for r in baseline) / total,
        "avg_edit_distance_nearest": sum(r["edit_distance_nearest"] for r in baseline) / total,
        "avg_rewrites": 0.0,
        "avg_confirm_lag": None,
        "cost_per_valid": sum(r["trial_ticks"] for r in baseline) / total,
        "predictor": "lexicon lookup (no learning)",
    }]

    for d in delays:
        ckpt = args.checkpoint_dir / f"delay_{d}"
        if not (ckpt / "config.json").exists():
            print(f"skip delay {d}: no checkpoint at {ckpt}")
            continue
        model, config, vocab = load_checkpoint(ckpt, device=args.device)
        results = eval_all(model, records, vocab, lexicon)
        valid = sum(r["valid"] for r in results)
        lags = [r["confirm_lag"] for r in results if r["confirm_lag"] is not None]
        row = {
            "delay": d,
            "split": args.split,
            "words": len(results),
            "valid_rate": valid / len(results),
            "canonical_match_rate": sum(r["exact_canonical"] for r in results) / len(results),
            "avg_edit_distance_nearest": sum(r["edit_distance_nearest"] for r in results) / len(results),
            "avg_rewrites": sum(r["rewrites"] for r in results) / len(results),
            "avg_confirm_lag": sum(lags) / len(lags) if lags else None,
            "cost_per_valid": sum(r["trial_ticks"] for r in results) / valid if valid else None,
            "predictor": f"trained DSM (delay {d})",
        }
        rows.append(row)
        print(f"delay {d}: valid {row['valid_rate']:.3f} canonical {row['canonical_match_rate']:.3f} "
              f"edit_nearest {row['avg_edit_distance_nearest']:.2f} lag {row['avg_confirm_lag']}", flush=True)
        sample = [(r["word"], r["reply"], r["valid"]) for r in results[:5]]
        print("  sample:", sample)

    out = ROOT / "results" / "shiritori_eval_summary.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# しりとり対話タスク（点字セル列→しりとりの返答語）の評価",
        "",
        f"- 評価単位: {args.split} split の入力語 {total} 語（1語につきモデルの返答1語）",
        "- 入力: 語の点字セル列（1セル/tick）、末尾にEOS、あとはPAD",
        "- 出力: しりとりの返答語（カタカナ1文字/tick）、EOSで終了",
        "- 返答語の条件: 同梱のしりとり語彙に含まれ、入力語の末尾モーラで始まり、入力語と異なる",
        "- 正準返答: 候補のうち最も短い語（同長は辞書順）。学習なしベースラインは語彙参照でこれを返す",
        "- 遅延 d: 入力語の最終セルtick + d が返答の1文字目の最早tick（単位: セル）",
        "- スクリプト: `scripts/evaluate_shiritori.py`",
        "",
        "| 予測器 | 遅延 d(セル) | 語数 | 有効返答率 | 正準一致率 | 最短候補への編集距離 | 平均書き換え | 平均確定遅れ(tick) | 有効1語あたりコスト |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        d = "なし" if r["delay"] is None else str(r["delay"])
        lag = r["avg_confirm_lag"]
        cost = r["cost_per_valid"]
        lines.append(
            f"| {r['predictor']} | {d} | {r['words']} | {r['valid_rate']:.4f} | {r['canonical_match_rate']:.4f} | "
            f"{r['avg_edit_distance_nearest']:.3f} | {r['avg_rewrites']:.3f} | "
            f"{(lag if lag is not None else 0.0):.3f} | {(cost if cost is not None else float('nan')):.3f} |"
        )
    lines.append("")
    lines.append("注: 学習なしベースラインは語彙参照（学習なし）で、点字セルを読まずに入力語の読みから正準返答を返す。")
    lines.append("注: しりとり対話の「対話」は1ターン=入力語→返答語の連鎖であり、モデルは履歴を保持しない（各ターン独立に1語を入力して1語を返す）。")
    lines.append("注: 正準一致率が低くても、語彙の別の候補を選んでいれば有効返答率は1に近い。有効返答率が主指標。")
    lines.append("")
    (ROOT / "docs" / "shiritori_eval_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote docs/shiritori_eval_table.md")


if __name__ == "__main__":
    main()
