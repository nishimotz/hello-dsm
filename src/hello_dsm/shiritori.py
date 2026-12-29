"""Shiritori dialogue task: 6-dot braille word input -> shiritori reply word.

Input stream U_t: one braille cell per tick (the word spelled in 6-dot
braille), EOS after the last cell, then PAD.
Output stream W_t: one katakana character of the reply word per tick, PAD, EOS.
The reply starts with the last mora of the input word and is drawn from the
bundled shiritori lexicon (no word ends in ン or ー).

The reply may start at tick (last input cell tick + delay). With delay 0 the
model must produce the first reply character on the same tick the last input
cell arrives; with delay >= 1 it has seen the input EOS before answering.
This is the "dialogue" task: one turn is a braille word in, one shiritori
word out, and turns can be chained by re-encoding the reply as braille.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from .constants import BOS, EPAD, EOS, PAD, UNK

LEXICON_PATH = Path(__file__).with_name("shiritori_lexicon.txt")
SMALL_KANA = set("ァィゥェォャュョ")
KATAKANA = set(chr(c) for c in range(0x30A1, 0x30F7)) | {"ー"}


@lru_cache(maxsize=1)
def load_lexicon() -> tuple[str, ...]:
    words = [w.strip() for w in LEXICON_PATH.read_text(encoding="utf-8").splitlines() if w.strip()]
    return tuple(dict.fromkeys(words))


def split_moras(word: str) -> list[str]:
    out: list[str] = []
    for ch in word:
        if ch in SMALL_KANA and out:
            out[-1] += ch
        else:
            out.append(ch)
    return out


def first_mora(word: str) -> str:
    return split_moras(word)[0]


def last_mora(word: str) -> str:
    return split_moras(word)[-1]


def is_katakana(word: str) -> bool:
    return bool(word) and all(c in KATAKANA for c in word)


def to_katakana(word: str) -> str:
    """Convert hiragana/kanji input to its katakana reading via libkuraji."""
    if is_katakana(word):
        return word
    from .reverse import _ensure_initialized

    _ensure_initialized()
    from libkuraji import translator2

    reading, _braille = translator2.getReadingAndBraille(word)
    return reading


def reply_candidates(word: str, lexicon: tuple[str, ...] | list[str] | None = None) -> list[str]:
    """Return all lexicon words that continue the chain from ``word``, deterministically sorted."""
    lexicon = tuple(lexicon) if lexicon is not None else load_lexicon()
    target = last_mora(word)
    cands = [w for w in lexicon if w != word and first_mora(w) == target]
    return sorted(cands, key=lambda w: (len(w), w))


def canonical_reply(word: str, lexicon: tuple[str, ...] | list[str] | None = None) -> str:
    cands = reply_candidates(word, lexicon)
    return cands[0] if cands else ""


def reply_pairs(lexicon: tuple[str, ...] | list[str] | None = None) -> list[tuple[str, str]]:
    """All (input word, reply word) training pairs, ordered by input word."""
    lexicon = tuple(lexicon) if lexicon is not None else load_lexicon()
    pairs: list[tuple[str, str]] = []
    for w in lexicon:
        for reply in reply_candidates(w, lexicon):
            pairs.append((w, reply))
    return pairs


def is_valid_reply(reply: str, input_word: str, lexicon: tuple[str, ...] | list[str] | None = None) -> bool:
    """True if ``reply`` is a proper shiritori answer to ``input_word``."""
    lexicon = tuple(lexicon) if lexicon is not None else load_lexicon()
    if not reply or reply not in lexicon:
        return False
    return first_mora(reply) == last_mora(input_word)


@lru_cache(maxsize=4096)
def braille_of_word(word: str) -> str:
    from .reverse import _ensure_initialized

    libkuraji = _ensure_initialized()
    cells, _inpos = libkuraji.translate_with_pos(word)
    return "".join(cells)


def build_word_record(word: str) -> dict:
    word = to_katakana(word)
    if word not in load_lexicon():
        raise ValueError(f"not in shiritori lexicon: {word}")
    return {
        "word": word,
        "cells": braille_of_word(word),
        "moras": split_moras(word),
    }


def build_record(word: str, reply: str) -> dict:
    word = to_katakana(word)
    rec = build_word_record(word)
    rec["reply"] = reply
    return rec


def reply_ticks(cells_len: int, reply_len: int, delay: int) -> list[int]:
    """Output tick for each reply character: last cell tick + delay, one char per tick."""
    start = (cells_len - 1) + delay
    return [start + k for k in range(reply_len)]


def input_stream(record: dict, max_ticks: int | None = None) -> list[str]:
    cells = list(record["cells"]) + [EOS]
    if max_ticks is not None:
        if len(cells) > max_ticks:
            raise ValueError("cells exceed max_ticks")
        cells = cells + [PAD] * (max_ticks - len(cells))
    return cells


def output_stream_for_delay(record: dict, delay: int, max_ticks: int | None = None) -> list[str]:
    cells = record["cells"]
    reply = record["reply"]
    ticks = reply_ticks(len(cells), len(reply), delay)
    eos_tick = (ticks[-1] + 1) if ticks else len(cells) - 1 + delay
    end = max_ticks if max_ticks is not None else eos_tick + 1
    if eos_tick >= end:
        raise ValueError("output exceeds max_ticks")
    out = [PAD] * end
    for ch, t in zip(reply, ticks):
        if t < 0 or t >= end:
            raise ValueError("reply char beyond max_ticks")
        out[t] = ch
    out[eos_tick] = EOS
    return out


def build_vocab(records: list[dict]) -> dict:
    """Build vocab from training records (input cells, reply characters)."""
    in_cells = sorted({c for r in records for c in r["cells"]})
    out_chars = sorted({c for r in records for c in r["reply"]})
    input_vocab = [BOS, UNK] + in_cells + [EOS, PAD]
    output_vocab = [EPAD, BOS] + out_chars + [EOS, PAD]
    return {
        "input": input_vocab,
        "output": output_vocab,
        "input_to_id": {t: i for i, t in enumerate(input_vocab)},
        "output_to_id": {t: i for i, t in enumerate(output_vocab)},
        "pad_in": input_vocab.index(PAD),
        "unk_in": input_vocab.index(UNK),
        "bos_in": input_vocab.index(BOS),
        "eos_in": input_vocab.index(EOS),
        "epad_out": output_vocab.index(EPAD),
        "bos_out": output_vocab.index(BOS),
        "eos_out": output_vocab.index(EOS),
        "pad_out": output_vocab.index(PAD),
    }


def encode_example(record: dict, delay: int, v: dict, max_ticks: int = 128) -> dict:
    in_m = v["input_to_id"]
    out_m = v["output_to_id"]
    cells = [in_m.get(c, v["unk_in"]) for c in record["cells"]] + [v["eos_in"]]
    out_tokens = output_stream_for_delay(record, delay, max_ticks=max_ticks)
    eos_tick = out_tokens.index(EOS)
    length = eos_tick + 1
    inp = cells[:length] + [v["pad_in"]] * max(0, length - len(cells))
    out = [out_m.get(t, v["epad_out"]) for t in out_tokens[:length]]
    return {"input": inp, "output": out, "length": length}


def model_display_trace(model, record: dict, vocab: dict, max_new: int = 32) -> list[tuple[int, str, str]]:
    """Return (tick, input_token, display) for the shiritori task."""
    import torch

    in_m = vocab["input_to_id"]
    out_vocab = vocab["output"]
    pad_in = vocab["pad_in"]
    bos_out = vocab["bos_out"]
    eos_out = vocab["eos_out"]
    unk_in = vocab["unk_in"]

    input_ids = [in_m.get(c, unk_in) for c in record["cells"]] + [vocab["eos_in"]]
    t_limit = min(model.max_len, max_new)
    padded = input_ids + [pad_in] * max(0, t_limit - len(input_ids))
    device = next(model.parameters()).device
    inp_tensor = torch.tensor([padded[:t_limit]], dtype=torch.long, device=device)
    t_limit = inp_tensor.size(1)
    prev_history: list[int] = [bos_out]
    generated: list[str] = []
    trace: list[tuple[int, str, str]] = []
    for t in range(t_limit):
        with torch.no_grad():
            prev_tensor = torch.tensor([prev_history], dtype=torch.long, device=device)
            logits = model(inp_tensor[:, : t + 1], prev_tensor)[:, -1, :]
            next_id = int(logits.argmax(dim=-1).item())
        tok = out_vocab[next_id]
        if tok not in (EOS, PAD, EPAD):
            generated.append(tok)
        in_tok = record["cells"][t] if t < len(record["cells"]) else (EOS if t == len(record["cells"]) else PAD)
        trace.append((t, in_tok, "".join(generated)))
        prev_history.append(next_id)
        if tok == EOS:
            break
    return trace


def reference_trace(record: dict, delay: int) -> list[tuple[int, str, str]]:
    """Exact reply scheduled with delay (no learning, upper reference)."""
    reply = record["reply"]
    cells = record["cells"]
    ticks = reply_ticks(len(cells), len(reply), delay)
    by_tick = {t: ch for ch, t in zip(reply, ticks)}
    eos_tick = (ticks[-1] + 1) if ticks else len(cells) - 1 + delay
    display = ""
    trace = []
    for t in range(eos_tick + 1):
        if t in by_tick:
            display += by_tick[t]
        in_tok = cells[t] if t < len(cells) else (EOS if t == len(cells) else PAD)
        trace.append((t, in_tok, display))
    return trace


def decode_cells(cells: str, checkpoint: str | Path | None = None, delay: int = 2) -> str:
    """Decode a braille word (cell string) into the model's shiritori reply."""
    from .checkpoint import load_checkpoint

    if checkpoint is None:
        checkpoint = Path(__file__).resolve().parents[2] / "checkpoints_shiritori" / f"delay_{delay}"
    model, config, vocab = load_checkpoint(Path(checkpoint))
    record = {"cells": "".join(cells.split("\n")), "word": "", "reply": ""}
    trace = model_display_trace(model, record, vocab)
    return trace[-1][2] if trace else ""


def decode_word(word: str, checkpoint: str | Path | None = None, delay: int = 2) -> str:
    return decode_cells(braille_of_word(to_katakana(word)), checkpoint=checkpoint, delay=delay)


def lexicon_stats(lexicon: tuple[str, ...] | list[str] | None = None) -> dict:
    lexicon = tuple(lexicon) if lexicon is not None else load_lexicon()
    starts = Counter(first_mora(w) for w in lexicon)
    ends = Counter(last_mora(w) for w in lexicon)
    return {
        "words": len(lexicon),
        "pairs": len(reply_pairs(lexicon)),
        "start_moras": len(starts),
        "end_moras": len(ends),
        "uncovered_end_moras": sorted(m for m in ends if m not in starts),
    }
