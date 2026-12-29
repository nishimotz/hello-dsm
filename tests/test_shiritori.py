from __future__ import annotations

import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hello_dsm.constants import EOS, PAD  # noqa: E402
from hello_dsm.shiritori import (  # noqa: E402
    build_record,
    build_vocab,
    encode_example,
    first_mora,
    is_valid_reply,
    last_mora,
    load_lexicon,
    reply_candidates,
    reply_ticks,
    output_stream_for_delay,
    to_katakana,
)


def test_lexicon_words_are_valid_shiritori_starts():
    lexicon = load_lexicon()
    assert len(lexicon) > 500
    for word in lexicon:
        assert len(word) >= 2
        assert last_mora(word) != "ン"
        assert not word.endswith("ー")
    # every word has at least one reply candidate
    for word in lexicon:
        assert reply_candidates(word, lexicon)


def test_shiritori_example_ringo_gorira():
    lexicon = load_lexicon()
    assert to_katakana("りんご") == "リンゴ"
    cands = reply_candidates("リンゴ", lexicon)
    assert "ゴリラ" in cands
    assert all(first_mora(c) == "ゴ" for c in cands)
    assert is_valid_reply("ゴリラ", "リンゴ", lexicon)
    assert not is_valid_reply("リンゴ", "リンゴ", lexicon)
    assert not is_valid_reply("ライオン", "リンゴ", lexicon)


def test_shiritori_stream_alignment_and_order():
    rec = build_record("リンゴ", "ゴリラ")
    assert rec["cells"] == "⠓⠴⠐⠪"
    for d in (0, 1, 2, 4, 8):
        out = output_stream_for_delay(rec, d, max_ticks=64)
        assert out.count(EOS) == 1
        chars = [c for c in out if c not in (PAD, EOS)]
        assert "".join(chars) == "ゴリラ"
    ticks = reply_ticks(len(rec["cells"]), len("ゴリラ"), 2)
    # last input cell tick is 3 (4 cells), so first reply at 3 + 2 = 5
    assert ticks == [5, 6, 7]


def test_shiritori_encode_example_and_vocab():
    rec = build_record("リンゴ", "ゴリラ")
    vocab = build_vocab([rec])
    ex = encode_example(rec, 2, vocab, max_ticks=64)
    assert ex["length"] == len(ex["input"]) == len(ex["output"])
    assert vocab["eos_in"] in ex["input"]
    assert vocab["eos_in"] == ex["input"][len(rec["cells"])]


def test_tui_scene6_plain_and_model(capsys):
    from hello_dsm import tui

    assert tui.main(["--plain", "--scene", "6", "--predictor", "baseline", "--delay", "2", "--text", "リンゴ"]) == 0
    out = capsys.readouterr().out
    assert "場面6" in out and "しりとり" in out
    ckpt = ROOT / "checkpoints_shiritori" / "delay_2"
    if (ckpt / "config.json").exists():
        assert tui.main(["--plain", "--scene", "6", "--predictor", "model", "--delay", "2", "--text", "リンゴ"]) == 0
        out = capsys.readouterr().out
        assert "学習済みしりとりDSM" in out
        assert "しりとりとして有効" in out


def test_interactive_shiritori_chains_turns():
    from hello_dsm.interactive_shiritori import run_interactive

    ckpt = ROOT / "checkpoints_shiritori" / "delay_2"
    if not (ckpt / "config.json").exists():
        return
    stdin = io.StringIO("りんご\ncheck\nauto 2\nquit\n")
    stdout = io.StringIO()
    run_interactive(delay=2, checkpoint=ckpt, stdin=stdin, stdout=stdout)
    out = stdout.getvalue()
    assert "リンゴ →" in out
    assert "しりとりとして有効" in out
    assert out.count("→") >= 3
