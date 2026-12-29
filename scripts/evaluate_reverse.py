#!/usr/bin/env python3
"""Evaluate reverse-task (braille cells -> reading) checkpoints per delay, batched."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from collections import Counter  # noqa: E402

from hello_dsm.checkpoint import load_checkpoint  # noqa: E402
from hello_dsm.metrics import levenshtein  # noqa: E402

DELAYS = [0, 1, 2, 4, 8]


def _encode_inputs(records, vocab):
    in_m = vocab["input_to_id"]
    unk = vocab["unk_in"]
    return [[in_m.get(c, unk) for c in r["cells"]] + [vocab["eos_in"]] for r in records]


def generate_batch_with_stats(model, records, vocab, max_new: int = 96, batch_size: int = 256):
    """Return per-record generation results with token statistics.

    Each result: final (PAD removed), display, n_tokens (tokens emitted before
    EOS, PAD included), n_pad, char_count, ended_with_eos.
    """
    pad_in = vocab["pad_in"]
    bos_out = vocab["bos_out"]
    pad_out = vocab["pad_out"]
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
                displays[i].append("".join(x for x in generated[i] if x != "<PAD>"))
            prev = torch.cat([prev, nid.unsqueeze(1)], dim=1)
            if finished.all():
                break
        for i in range(b):
            final = "".join(generated[i]).replace("<PAD>", "")
            results.append({
                "final": final,
                "display": displays[i],
                "n_tokens": len(generated[i]),
                "n_pad": sum(1 for t in generated[i] if t == "<PAD>"),
                "char_count": len(final),
                "ended_with_eos": bool(finished[i].item()),
            })
    return results


def generate_batch(model, records, vocab, max_new: int = 96, batch_size: int = 256):
    """Return (final_readings, displays) for a list of records."""
    results = generate_batch_with_stats(model, records, vocab, max_new=max_new, batch_size=batch_size)
    return [(r["final"], r["display"]) for r in results]


def eval_all(model, records, vocab):
    gens = generate_batch_with_stats(model, records, vocab)
    out = []
    for record, gen in zip(records, gens):
        final = gen["final"]
        display = gen["display"]
        reading = record["reading"]
        missing = sum((Counter(reading) - Counter(final)).values())
        extra = sum((Counter(final) - Counter(reading)).values())
        length_diff = len(final) - len(reading)
        rewrites = 0
        rewrite_positions: set[int] = set()
        for t in range(1, len(display)):
            a, b = display[t - 1], display[t]
            common = min(len(a), len(b))
            for p in range(common):
                if a[p] != b[p]:
                    rewrites += 1
                    rewrite_positions.add(p)
            if len(a) > len(b):
                rewrites += len(a) - len(b)
                for p in range(len(b), len(a)):
                    rewrite_positions.add(p)
        confirm_tick = None
        for t, d in enumerate(display):
            if d == reading:
                confirm_tick = t
                break
        last_input_tick = len(record["cells"]) - 1
        confirm_lag = None if confirm_tick is None else max(0, confirm_tick - last_input_tick)
        out.append({
            "exact": final == reading,
            "edit_distance": levenshtein(final, reading),
            "rewrites": rewrites,
            "rewritten_positions": len(rewrite_positions),
            "confirm_lag": confirm_lag,
            "trial_ticks": (confirm_tick + 1) if confirm_tick is not None else len(display),
            "n_tokens": gen["n_tokens"],
            "n_pad": gen["n_pad"],
            "char_count": gen["char_count"],
            "ended_with_eos": gen["ended_with_eos"],
            "shorter_than_target": length_diff < 0,
            "longer_than_target": length_diff > 0,
            "missing_chars": missing,
            "extra_chars": extra,
            "has_missing": missing > 0,
            "has_extra": extra > 0,
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "reverse")
    ap.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints_reverse")
    ap.add_argument("--split", default="test")
    ap.add_argument("--delay", type=int, action="append")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out-json", type=Path, default=ROOT / "results" / "reverse_eval_summary.json")
    ap.add_argument("--out-md", type=Path, default=ROOT / "docs" / "reverse_eval_table.md")
    ap.add_argument("--no-write", action="store_true", help="print summary only; do not write files")
    args = ap.parse_args()
    delays = args.delay or DELAYS

    inter = json.loads((args.data_dir / "intermediate.json").read_text(encoding="utf-8"))
    records = inter["splits"][args.split]["records"]

    rows = []
    for d in delays:
        ckpt = args.checkpoint_dir / f"delay_{d}"
        if not (ckpt / "config.json").exists():
            print(f"skip delay {d}: no checkpoint at {ckpt}")
            continue
        model, config, vocab = load_checkpoint(ckpt, device=args.device)
        results = eval_all(model, records, vocab)
        total = len(results)
        exact = sum(r["exact"] for r in results)
        lags = [r["confirm_lag"] for r in results if r["confirm_lag"] is not None]
        row = {
            "delay": d,
            "split": args.split,
            "sentences": total,
            "completion_rate": exact / total,
            "avg_edit_distance": sum(r["edit_distance"] for r in results) / total,
            "avg_rewrites": sum(r["rewrites"] for r in results) / total,
            "avg_confirm_lag": sum(lags) / len(lags) if lags else None,
            "confirmed_sentences": len(lags),
            "cost_per_exact": sum(r["trial_ticks"] for r in results) / exact if exact else None,
            "pad_loss": config.get("pad_loss", "all"),
            "exact_sentences": exact,
            "avg_generated_tokens": sum(r["n_tokens"] for r in results) / total,
            "avg_generated_pad": sum(r["n_pad"] for r in results) / total,
            "avg_generated_chars": sum(r["char_count"] for r in results) / total,
            "eos_rate": sum(r["ended_with_eos"] for r in results) / total,
            "shorter_rate": sum(r["shorter_than_target"] for r in results) / total,
            "longer_rate": sum(r["longer_than_target"] for r in results) / total,
            "sentences_with_missing": sum(r["has_missing"] for r in results),
            "sentences_with_extra": sum(r["has_extra"] for r in results),
        }
        rows.append(row)
        print(f"delay {d}: completion {row['completion_rate']:.3f} edit {row['avg_edit_distance']:.2f} "
              f"rewrites {row['avg_rewrites']:.2f} lag {row['avg_confirm_lag']} "
              f"pad {row['avg_generated_pad']:.2f} eos {row['eos_rate']:.3f}", flush=True)

    if args.no_write:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 逆点訳タスク（6点セル列→読み）の評価",
        "",
        f"- 文集合: {args.split} split {len(records)} 文",
        "- 入力: 点字セル1つ/tick（空白セルも1セル）、出力: カタカナ読み1文字/tick",
        "- モデル: 順方向と同じ小さいTransformer（d_model=256, 6層, 8ヘッド, d_ff=1024）",
        "- 遅延 d: 読み文字のセルグループが終わったtick + d を最早出力tickとする（単位: セル）",
        "- スクリプト: `scripts/evaluate_reverse.py`",
        "",
        "| 遅延 d(セル) | 文数 | 完了率 | 平均編集距離 | 平均書き換えイベント | 平均確定遅れ(tick) | 確定文数 | 完全一致時コスト |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lag = r["avg_confirm_lag"]
        cost = r["cost_per_exact"]
        lines.append(
            f"| {r['delay']} | {r['sentences']} | {r['completion_rate']:.4f} | {r['avg_edit_distance']:.3f} | "
            f"{r['avg_rewrites']:.3f} | {(lag if lag is not None else float('nan')):.3f} | {r['confirmed_sentences']} | "
            f"{(cost if cost is not None else float('nan')):.3f} |"
        )
    lines.append("")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out_md}")


if __name__ == "__main__":
    main()
