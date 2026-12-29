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
from hello_dsm.reverse import output_stream_for_delay  # noqa: E402

DELAYS = [0, 1, 2, 4, 8]


def _encode_inputs(records, vocab):
    in_m = vocab["input_to_id"]
    unk = vocab["unk_in"]
    return [[in_m.get(c, unk) for c in r["cells"]] + [vocab["eos_in"]] for r in records]


def generate_batch_with_stats(
    model,
    records,
    vocab,
    max_new: int = 96,
    batch_size: int = 256,
    delay: int | None = None,
    force_pad_schedule: bool = False,
):
    """Return per-record generation results with token statistics.

    Each result: final (PAD removed), display, n_tokens (tokens emitted before
    EOS, PAD included), n_pad, char_count, ended_with_eos.

    With ``force_pad_schedule=True`` (diagnostic only: uses the gold output
    schedule), ticks where the gold output stream has PAD are forced to PAD;
    at ticks where the gold output has a character or EOS, the model picks the
    best non-PAD token (re-selecting if the model's raw argmax was PAD).
    """
    pad_in = vocab["pad_in"]
    bos_out = vocab["bos_out"]
    pad_out = vocab["pad_out"]
    epad_out = vocab["epad_out"]
    out_vocab = vocab["output"]
    device = next(model.parameters()).device
    enc = _encode_inputs(records, vocab)
    target_streams = None
    if force_pad_schedule:
        if delay is None:
            raise ValueError("force_pad_schedule requires delay")
        target_streams = [
            output_stream_for_delay(r, delay, max_ticks=max_new) for r in records
        ]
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
        tick_tokens: list[list[str]] = [[] for _ in range(b)]
        finished = torch.zeros(b, dtype=torch.bool, device=device)
        raw_pad_at_char_tick = [0] * b
        forced_pad_ticks = [0] * b
        forced_pad_matched = [0] * b
        for t in range(t_limit):
            with torch.no_grad():
                logits = model(inp[:, : t + 1], prev)[:, -1, :]
                raw_nid = logits.argmax(dim=-1)
                if force_pad_schedule:
                    nid = raw_nid.clone()
                    for i in range(b):
                        target = target_streams[start + i][t]
                        if finished[i].item():
                            continue
                        if target == "<PAD>":
                            forced_pad_ticks[i] += 1
                            if int(raw_nid[i].item()) == pad_out:
                                forced_pad_matched[i] += 1
                            nid[i] = pad_out
                        else:
                            if int(raw_nid[i].item()) in (pad_out, epad_out):
                                raw_pad_at_char_tick[i] += 1
                                masked = logits[i].clone()
                                masked[pad_out] = float("-inf")
                                masked[epad_out] = float("-inf")
                                nid[i] = int(masked.argmax().item())
                            else:
                                nid[i] = raw_nid[i]
                else:
                    nid = raw_nid
            toks = [out_vocab[int(x)] for x in nid.tolist()]
            for i, tok in enumerate(toks):
                if finished[i].item():
                    continue
                tick_tokens[i].append(tok)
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
                "tick_tokens": tick_tokens[i],
                "n_tokens": len(generated[i]),
                "n_pad": sum(1 for t in generated[i] if t == "<PAD>"),
                "char_count": len(final),
                "ended_with_eos": bool(finished[i].item()),
                "raw_pad_at_char_tick": raw_pad_at_char_tick[i],
                "forced_pad_ticks": forced_pad_ticks[i],
                "forced_pad_matched": forced_pad_matched[i],
            })
    return results


def generate_batch(model, records, vocab, max_new: int = 96, batch_size: int = 256):
    """Return (final_readings, displays) for a list of records."""
    results = generate_batch_with_stats(model, records, vocab, max_new=max_new, batch_size=batch_size)
    return [(r["final"], r["display"]) for r in results]


def eval_all(model, records, vocab, delay: int | None = None, force_pad_schedule: bool = False):
    gens = generate_batch_with_stats(
        model, records, vocab, delay=delay, force_pad_schedule=force_pad_schedule
    )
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
            "raw_pad_at_char_tick": gen["raw_pad_at_char_tick"],
            "forced_pad_ticks": gen["forced_pad_ticks"],
            "forced_pad_matched": gen["forced_pad_matched"],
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
    ap.add_argument(
        "--force-pad-schedule",
        action="store_true",
        help="diagnostic generation: force PAD at ticks where the gold output stream has PAD",
    )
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
        results = eval_all(
            model, records, vocab, delay=d, force_pad_schedule=args.force_pad_schedule
        )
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
            "force_pad_schedule": bool(args.force_pad_schedule),
            "raw_pad_at_char_tick_total": sum(r["raw_pad_at_char_tick"] for r in results),
            "raw_pad_at_char_tick_rate": sum(1 for r in results if r["raw_pad_at_char_tick"] > 0) / total,
            "forced_pad_ticks_total": sum(r["forced_pad_ticks"] for r in results),
            "forced_pad_matched_total": sum(r["forced_pad_matched"] for r in results),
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
