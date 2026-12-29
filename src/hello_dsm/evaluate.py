"""Evaluation of trained DSM models per delay, including rewrite metrics.

The model's generation produces a sequence of output tick tokens W_0..W_T
(from BOS as W_{-1}), including PAD at ticks before the first eligible cell.
The same counting definitions as the baseline table are used:

- Rewriteable display: at tick t, the displayed cells are the non-PAD, non-EOS
  tokens generated in ticks 0..t. Rewrites count cell positions that change or
  disappear between t-1 and t.
- Irreversible output: tokens are committed when first emitted and never
  removed; the edit distance between committed cells and the final truth is
  the irreversible error.
- Confirmation lag: ticks after the last input character until the display
  equals the final cells. None if it never equals.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .checkpoint import load_checkpoint
from .constants import BOS, EOS, PAD
from .metrics import levenshtein


def _generate_tick_tokens(
    model, delay: int, text: str, vocab: dict, max_new_tokens: int = 256
) -> list[str]:
    """Return output tokens for ticks 0..T, including PAD ticks, excluding EOS."""
    in_m = vocab["input_to_id"]
    out_vocab = vocab["output"]
    unk_in = vocab["unk_in"]
    bos_out = vocab["bos_out"]
    eos_out = vocab["eos_out"]
    pad_in = vocab["pad_in"]

    input_ids = [in_m.get(c, unk_in) for c in text] + [vocab["eos_in"]]
    t_limit = min(model.max_len, max_new_tokens)
    padded = input_ids + [pad_in] * max(0, t_limit - len(input_ids))
    device = next(model.parameters()).device
    inp_tensor = torch.tensor([padded], dtype=torch.long, device=device)
    prev_history: list[int] = [bos_out]
    tokens: list[str] = []
    for t in range(t_limit):
        with torch.no_grad():
            prev_tensor = torch.tensor([prev_history], dtype=torch.long, device=device)
            logits = model(inp_tensor[:, : t + 1], prev_tensor)[:, -1, :]
            next_id = int(logits.argmax(dim=-1).item())
        tok = out_vocab[next_id]
        if tok == EOS:
            break
        tokens.append(tok)
        prev_history.append(next_id)
    return tokens


def _display_from_ticks(tick_tokens: list[str]) -> list[str]:
    display: list[str] = []
    out: list[str] = []
    prefix = []
    for tok in tick_tokens:
        if tok not in (PAD, EOS):
            prefix.append(tok)
        display.append("".join(prefix))
    return display


def _decode_generation(model, delay: int, text: str, vocab: dict, max_new_tokens: int = 256):
    """Return (generated cell tokens, per_tick_display)."""
    tick_tokens = _generate_tick_tokens(model, delay, text, vocab, max_new_tokens)
    generated = [t for t in tick_tokens if t not in (PAD, EOS)]
    return generated, _display_from_ticks(tick_tokens)


def eval_sentence(model, record: dict, delay: int, vocab: dict, max_new_tokens: int = 256) -> dict:
    text = record["text"]
    final_cells = record["cells"]
    tick_tokens = _generate_tick_tokens(model, delay, text, vocab, max_new_tokens)
    per_tick = _display_from_ticks(tick_tokens)

    rewrites = 0
    rewrite_positions: set[int] = set()
    for t in range(1, len(per_tick)):
        a, b = per_tick[t - 1], per_tick[t]
        common = min(len(a), len(b))
        for p in range(common):
            if a[p] != b[p]:
                rewrites += 1
                rewrite_positions.add(p)
        if len(a) > len(b):
            rewrites += len(a) - len(b)
            for p in range(len(b), len(a)):
                rewrite_positions.add(p)

    # Committed cells: cells at the tick they were first emitted
    # (tokens are never removed). Wrongness vs final truth.
    committed = "".join(per_tick[-1]) if per_tick else ""
    wrong = levenshtein(committed, final_cells)
    confirm_tick = None
    for t, disp in enumerate(per_tick):
        if disp == final_cells:
            confirm_tick = t
            break
    last_input_tick = len(text) - 1
    confirm_lag = None if confirm_tick is None else max(0, confirm_tick - last_input_tick)
    trial_ticks = (confirm_tick + 1) if confirm_tick is not None else len(per_tick)

    # Per-cell latency: tick at which each emitted non-PAD cell appeared
    cell_ticks = [t for t, tok in enumerate(tick_tokens) if tok not in (PAD, EOS)]
    return {
        "text": text,
        "delay": delay,
        "exact": committed == final_cells,
        "edit_distance": wrong,
        "generated_len": len(committed),
        "final_len": len(final_cells),
        "rewrites": rewrites,
        "rewritten_positions": len(rewrite_positions),
        "confirm_tick": confirm_tick,
        "confirm_lag": confirm_lag,
        "trial_ticks": trial_ticks,
        "display_len": len(per_tick),
        "committed": committed,
        "cell_ticks": cell_ticks,
    }


def load_eval_records(data_dir: Path, split: str = "test") -> list[dict]:
    inter = json.loads((data_dir / "intermediate.json").read_text(encoding="utf-8"))
    return inter["splits"][split]["records"]


def evaluate_checkpoint(ckpt_dir: Path, data_dir: Path, split: str = "test", device: str = "cpu") -> dict:
    model, config, vocab = load_checkpoint(ckpt_dir, device=device)
    records = load_eval_records(data_dir, split)
    results = [eval_sentence(model, r, config["delay"], vocab) for r in records]
    total = len(results)
    exact = sum(r["exact"] for r in results)
    confirm_lags = [r["confirm_lag"] for r in results if r["confirm_lag"] is not None]
    return {
        "delay": config["delay"],
        "checkpoint": f"checkpoints/{Path(ckpt_dir).name}",
        "split": split,
        "sentences": total,
        "completion_rate": exact / total,
        "avg_edit_distance": sum(r["edit_distance"] for r in results) / total,
        "avg_rewrites": sum(r["rewrites"] for r in results) / total,
        "avg_rewritten_positions": sum(r["rewritten_positions"] for r in results) / total,
        "avg_confirm_lag": sum(confirm_lags) / len(confirm_lags) if confirm_lags else None,
        "confirmed_sentences": len(confirm_lags),
        "cost_per_exact": sum(r["trial_ticks"] for r in results) / exact if exact else None,
        "avg_trial_ticks": sum(r["trial_ticks"] for r in results) / total,
        "avg_display_ticks": sum(r["display_len"] for r in results) / total,
        "avg_output_latency_cells": (
            sum(sum(r["cell_ticks"]) for r in results) /
            max(1, sum(len(r["cell_ticks"]) for r in results))
        ),
        "results": results,
    }


def model_display_trace(model, text: str, delay: int, vocab: dict) -> list[tuple[int, str, str]]:
    """Return (tick, input_token, display) for the CLI demo."""
    in_m = vocab["input_to_id"]
    unk_in = vocab["unk_in"]
    bos_out = vocab["bos_out"]
    out_vocab = vocab["output"]
    eos_out = vocab["eos_out"]
    pad_in = vocab["pad_in"]
    input_ids = [in_m.get(c, unk_in) for c in text] + [vocab["eos_in"]]
    t_limit = min(model.max_len, len(input_ids) + delay + 24)
    padded = input_ids + [pad_in] * max(0, t_limit - len(input_ids))
    device = next(model.parameters()).device
    inp_tensor = torch.tensor([padded], dtype=torch.long, device=device)
    prev_history: list[int] = [bos_out]
    generated: list[str] = []
    trace = []
    for t in range(t_limit):
        with torch.no_grad():
            prev_tensor = torch.tensor([prev_history], dtype=torch.long, device=device)
            logits = model(inp_tensor[:, : t + 1], prev_tensor)[:, -1, :]
            next_id = int(logits.argmax(dim=-1).item())
        tok = out_vocab[next_id]
        if tok not in (EOS, PAD):
            generated.append(tok)
        in_tok = text[t] if t < len(text) else (EOS if t == len(text) else PAD)
        trace.append((t, in_tok, "".join(generated)))
        prev_history.append(next_id)
        if tok == EOS:
            break
    return trace
