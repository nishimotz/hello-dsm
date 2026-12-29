"""Dataset preparation: split, intermediate records and model stream tensors."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

DEFAULT_SEED = 20261228
SPLIT_RATIOS = {"train": 0.8, "valid": 0.1, "test": 0.1}


def _normalize(text: str) -> str:
    return "".join(text.split())


def split_corpus(texts: list[str], seed: int = DEFAULT_SEED) -> dict[str, list[str]]:
    """Deduplicate by normalized text and split by sentence with a fixed seed."""
    seen = set()
    unique = []
    for t in texts:
        key = _normalize(t)
        if key in seen:
            continue
        seen.add(key)
        unique.append(t)
    rng = random.Random(seed)
    order = list(range(len(unique)))
    rng.shuffle(order)
    n = len(unique)
    n_train = int(n * SPLIT_RATIOS["train"])
    n_valid = int(n * SPLIT_RATIOS["valid"])
    split = {"train": [], "valid": [], "test": []}
    for pos, idx in enumerate(order):
        if pos < n_train:
            split["train"].append(unique[idx])
        elif pos < n_train + n_valid:
            split["valid"].append(unique[idx])
        else:
            split["test"].append(unique[idx])
    return split


def build_intermediate(records: list[dict]) -> dict:
    """Records saved for recounting: text, cells, inpos, outpos."""
    return {"schema": 1, "records": records}


def build_vocab(train_records: list[dict]) -> dict:
    from .constants import BOS, EPAD, EOS, PAD, UNK

    in_chars = sorted({c for r in train_records for c in r["text"]})
    out_cells = sorted({c for r in train_records for c in r["cells"]})
    input_vocab = [BOS, UNK] + in_chars + [EOS, PAD]
    output_vocab = [EPAD, BOS] + out_cells + [EOS, PAD]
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


def _encode_text(text: str, v: dict) -> list[int]:
    m = v["input_to_id"]
    unk = v["unk_in"]
    return [m.get(c, unk) for c in text]


def encode_example(record: dict, delay: int, v: dict, max_ticks: int = 256) -> dict:
    from .streams import output_stream_for_delay

    inp = _encode_text(record["text"], v) + [v["eos_in"]]
    out_tokens = output_stream_for_delay(record, delay, max_ticks=max_ticks)
    out_m = v["output_to_id"]
    pad_out = v["pad_out"]
    unk_out = v["epad_out"]
    out = [out_m.get(t, unk_out) for t in out_tokens]
    # crop stream to eos + 1 for uniform tensors
    eos_tick = out_tokens.index("<EOS>") if "<EOS>" in out_tokens else len(out) - 1
    length = eos_tick + 1
    return {
        "input": inp[:length] + [v["pad_in"]] * (length - len(inp)),
        "output": out[:length],
        "length": length,
    }


def encode_split(records: list[dict], delay: int, v: dict, max_ticks: int = 256) -> list[dict]:
    return [encode_example(r, delay, v, max_ticks=max_ticks) for r in records]


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()
