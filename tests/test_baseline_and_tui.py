from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hello_dsm.baseline import baseline_trace  # noqa: E402
from hello_dsm.metrics import levenshtein  # noqa: E402


def test_levenshtein_basic():
    assert levenshtein("abc", "abc") == 0
    assert levenshtein("abc", "axc") == 1
    assert levenshtein("", "ab") == 2


def test_baseline_eventually_confirms():
    trace = baseline_trace("私は点字を読みます。", 2)
    assert trace["confirm_tick"] is not None
    assert trace["per_tick"][-1] == trace["final_cells"]


def test_tui_selftest_scenes_and_plain(capsys):
    from hello_dsm import tui

    assert tui.run_selftest() == 0
    for scene in [1, 2, 3, 4]:
        assert tui.main(["--plain", "--scene", str(scene), "--delay", "2"]) == 0
        out = capsys.readouterr().out
        assert f"場面{scene}" in out
    assert tui.main(["--plain", "--scene", "4", "--predictor", "baseline"]) == 0
    out = capsys.readouterr().out
    assert "libkuraji" in out


def test_interactive_decoder_provisional_and_final(capsys):
    import io
    from hello_dsm.interactive_reverse_kanji import run_interactive

    ckpt = ROOT / "checkpoints_reverse_kanji_long" / "delay_2"
    if not (ckpt / "config.json").exists():
        return
    stdin = io.StringIO("⠞⠒⠈⠪⠒ ⠕⠄⠒⠄ ⠕⠡⠃⠲\nend\nquit\n")
    stdout = io.StringIO()
    run_interactive(delay=2, checkpoint=ckpt, stdin=stdin, stdout=stdout)
    out = stdout.getvalue()
    assert "途中:" in out
    assert "確定:" in out
    assert "東京タワーは高" in out
