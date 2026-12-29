from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hello_dsm.constants import EOS, PAD  # noqa: E402
from hello_dsm.reverse_kanji import (  # noqa: E402
    build_record,
    output_stream_for_delay,
)


def test_kanji_reverse_record_and_stream():
    rec = build_record("学生は冬、町の中心で花を眺めた。")
    assert len(rec["inpos"]) == len(rec["cells"])
    out = output_stream_for_delay(rec, 2)
    assert out.count(EOS) == 1
    chars = [c for c in out if c not in (PAD, EOS)]
    assert "".join(chars) == rec["text"]


def test_kanji_reverse_kanji_text_same_cells_as_reading():
    from hello_dsm.reverse import build_record as reading_record

    text = "東京タワーは高い。"
    a = build_record(text)
    b = reading_record(text)
    assert a["cells"] == b["cells"]
    assert len(a["inpos"]) == len(a["cells"])
    # inpos is per cell: the kanji-target mapping differs even though cells match
    assert a["inpos"] != b["inpos"]
