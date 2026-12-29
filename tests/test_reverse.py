from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hello_dsm.constants import EOS, PAD  # noqa: E402
from hello_dsm.reverse import (  # noqa: E402
    build_record,
    encode_example,
    output_stream_for_delay,
    schedule_chars,
)


def test_reverse_record_and_streams():
    rec = build_record("私は点字を読みます。")
    assert rec["reading"] == "ワタシワ テンジヲ ヨミマス。"
    assert len(rec["inpos"]) == len(rec["cells"])
    out = output_stream_for_delay(rec, 2)
    assert out.count(EOS) == 1
    chars = [c for c in out if c not in (PAD, EOS)]
    assert "".join(chars) == rec["reading"]


def test_reverse_schedule_one_char_per_tick():
    rec = build_record("東京タワーは高い。")
    ticks = schedule_chars(rec["cells"], rec["inpos"], len(rec["reading"]), 1)
    assert all(ticks[i + 1] > ticks[i] for i in range(len(ticks) - 1))


def test_reverse_encode_example_has_eos_inside_length():
    rec = build_record("東京タワーは高い。")
    vocab = {
        "input": ["<BOS>", "<UNK>"] + sorted(set(rec["cells"])) + ["<EOS>", "<PAD>"],
        "output": ["<EPAD>", "<BOS>"] + sorted(set(rec["reading"])) + ["<EOS>", "<PAD>"],
    }
    vocab["input_to_id"] = {t: i for i, t in enumerate(vocab["input"])}
    vocab["output_to_id"] = {t: i for i, t in enumerate(vocab["output"])}
    vocab.update({
        "pad_in": vocab["input"].index("<PAD>"),
        "unk_in": vocab["input"].index("<UNK>"),
        "bos_in": 0,
        "eos_in": vocab["input"].index("<EOS>"),
        "epad_out": 0,
        "bos_out": 1,
        "eos_out": vocab["output"].index("<EOS>"),
        "pad_out": vocab["output"].index("<PAD>"),
    })
    ex = encode_example(rec, 2, vocab)
    # input must contain the EOS token at the tick where the input stream ends
    eos_id = vocab["eos_in"]
    assert eos_id in ex["input"]
    assert ex["input"].index(eos_id) == len(rec["cells"])
    assert ex["length"] == len(ex["input"])
