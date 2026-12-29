from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hello_dsm.constants import EOS, PAD  # noqa: E402
from hello_dsm.streams import (  # noqa: E402
    build_record,
    input_stream,
    output_stream_for_delay,
    schedule_cells,
)


def test_schedule_one_cell_per_tick_and_order():
    inpos = [0, 0, 0, 1, 1, 2, 2]
    for d in [0, 1, 2, 4, 8]:
        ticks = schedule_cells(inpos, d)
        assert all(t >= p + d for t, p in zip(ticks, inpos))
        assert all(ticks[i + 1] > ticks[i] for i in range(len(ticks) - 1))


def test_input_and_output_stream_alignment():
    rec = build_record("私は点字を読みます。")
    inp = input_stream(rec["text"])
    assert inp[0] == "私" and inp[-1] == EOS
    out = output_stream_for_delay(rec, delay=2)
    assert out.count(EOS) == 1
    cells = [c for c in out if c not in (PAD, EOS)]
    assert "".join(cells) == rec["cells"]


def test_position_maps_consistent():
    rec = build_record("私は点字を読みます。")
    assert len(rec["cells"]) == len(rec["inpos"])
    assert len(rec["text"]) == len(rec["outpos"])
