from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pytest  # noqa: E402

from hello_dsm.hyakunin import (  # noqa: E402
    START_DELAYS,
    all_records,
    baseline_reply,
    braille_cells,
    candidate_counts_by_tick,
    candidates_at_tick,
    encode_example,
    first_unique_tick,
    load_poems,
    output_stream_for_start,
)


def _records():
    try:
        return all_records()
    except Exception as exc:  # libkuraji not available
        pytest.skip(f"libkuraji unavailable: {exc}")


def test_poems_load_and_fields():
    poems = load_poems()
    assert len(poems) == 100
    assert sorted(p["number"] for p in poems) == list(range(1, 101))
    for p in poems:
        for key in ("author", "kami_kanji", "kami_yomi", "shimo_kanji", "shimo_yomi"):
            assert p[key].strip(), f"poem {p['number']} has empty {key}"


def test_all_poems_braille():
    records = _records()
    assert len(records) == 100
    for r in records:
        assert len(r["cells"]) >= 10
        assert "□" not in r["cells"]
    assert braille_cells("アキノタノ") == records[0]["cells"][:5]


def test_candidate_counts_are_monotone():
    records = _records()
    for r, counts in zip(records, [candidate_counts_by_tick(r, records) for r in records]):
        assert counts[0] >= 1
        assert all(counts[i + 1] <= counts[i] for i in range(len(counts) - 1))
        assert counts[-1] == 1, f"poem {r['number']} still ambiguous after all cells"


def test_kimariji_ticks_within_cell_length():
    records = _records()
    for r in records:
        tick = first_unique_tick(r, records)
        assert tick is not None and 0 <= tick < len(r["cells"])
        assert len(candidates_at_tick(r, tick, records)) == 1


def test_output_stream_start_delay_and_lengths():
    records = _records()
    v = _build_vocab(records)
    assert START_DELAYS == [0, 1, 2, 4, 8, 12, 16]
    for s in START_DELAYS:
        for r in records[:5]:
            stream = output_stream_for_start(r, s, max_ticks=128)
            assert stream[s] == r["shimo_kanji"][0]
            assert stream[s:s + len(r["shimo_kanji"])] == list(r["shimo_kanji"])
            assert stream[s + len(r["shimo_kanji"])] == "<EOS>"
            assert all(t == "<PAD>" for t in stream[:s])
            ex = encode_example(r, s, v, max_ticks=128)
            assert len(ex["input"]) == len(ex["output"]) == ex["length"]
            first_out = next(
                i for i, t in enumerate(ex["output"])
                if v["output"][t] not in ("<PAD>", "<EPAD>", "<EOS>")
            )
            assert first_out == s


def _build_vocab(records):
    from hello_dsm.hyakunin import build_vocab

    return build_vocab(records)


def test_baseline_correct_after_kimariji():
    records = _records()
    for r in records:
        unique = first_unique_tick(r, records)
        for s in START_DELAYS:
            b = baseline_reply(r, s + 1, records)
            assert b["candidates"], f"poem {r['number']} s={s} has no candidates"
            if s >= unique:
                assert b["reply"] == r["shimo_kanji"]
            else:
                expected = next(
                    c for c in sorted(records, key=lambda c: c["number"])
                    if c["number"] in b["candidates"]
                )
                assert b["reply"] == expected["shimo_kanji"]


def test_scene7_and_demo_output(capsys):
    _records()
    from hello_dsm import tui

    assert tui.main(["--plain", "--scene", "7", "--delay", "2", "--predictor", "baseline"]) == 0
    out = capsys.readouterr().out
    assert "場面7" in out and "百人一首" in out and "決まり字" in out
    assert "1首に絞れた" in out

    from hello_dsm.interactive_hyakunin import build_trace, resolve_poem

    record = resolve_poem("アキノタノ カリオノイオノ トマヲアラミ")
    assert record["number"] == 1
    assert resolve_poem("秋の田の かりほの庵の 苫をあらみ")["number"] == 1
    trace = build_trace(record, 2, "baseline")
    assert trace["predicted"] == record["shimo_kanji"]
    assert trace["rows"][2]["unique_here"] is True
