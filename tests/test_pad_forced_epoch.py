from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hello_dsm.model import DSMTransformer  # noqa: E402
from hello_dsm.reverse import build_record, build_vocab, output_stream_for_delay  # noqa: E402


class _StubModel(torch.nn.Module):
    """Always prefers a PAD token (to check forced PAD ticks) or a char token."""

    def __init__(self, output_vocab_size: int, prefer_pad: bool, pad_out: int, char_out: int, max_len: int = 64):
        super().__init__()
        self.max_len = max_len
        self.prefer_pad = prefer_pad
        self.pad_out = pad_out
        self.char_out = char_out
        self.output_vocab_size = output_vocab_size
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    @property
    def device(self):
        return self.dummy.device

    def forward(self, input_ids, prev_output_ids):
        b, t = input_ids.shape
        logits = torch.zeros(b, t, self.output_vocab_size, device=self.device)
        preferred = self.pad_out if self.prefer_pad else self.char_out
        logits[:, :, preferred] = 10.0
        return logits


def _setup():
    records = [build_record("私は点字を読みます。"), build_record("東京タワーは高い。")]
    vocab = build_vocab(records)
    torch.manual_seed(0)
    model = DSMTransformer(
        input_vocab_size=len(vocab["input"]),
        output_vocab_size=len(vocab["output"]),
        d_model=16,
        n_layers=1,
        n_heads=2,
        d_ff=32,
        max_len=64,
        dropout=0.0,
    )
    return records, vocab, model


def test_forced_pad_schedule_matches_gold_pad_positions():
    from evaluate_reverse import generate_batch_with_stats

    records, vocab, _ = _setup()
    # A stub that always prefers a character: without forcing it would never
    # emit PAD; with forcing, PAD positions must equal the gold stream exactly.
    model = _StubModel(
        len(vocab["output"]), prefer_pad=False,
        pad_out=vocab["pad_out"], char_out=vocab["output_to_id"]["イ"],
    )
    delay = 2
    gens = generate_batch_with_stats(
        model, records, vocab, max_new=64, delay=delay, force_pad_schedule=True
    )
    for record, gen in zip(records, gens):
        gold = output_stream_for_delay(record, delay, max_ticks=64)
        tokens = gen["tick_tokens"]
        eos_tick = gold.index("<EOS>")
        for t in range(len(tokens)):
            if gold[t] == "<PAD>":
                assert tokens[t] == "<PAD>", (t, gold[t], tokens[t])
            else:
                assert tokens[t] not in ("<PAD>", "<EPAD>"), (t, gold[t], tokens[t])
        # With this stub the model never emits EOS, so it runs to max_new and
        # every tick after the gold EOS is also a PAD tick in the gold stream.
        assert gen["forced_pad_ticks"] == sum(
            1 for t in range(len(tokens)) if gold[t] == "<PAD>"
        )
        assert gen["forced_pad_matched"] == 0  # raw argmax was a char everywhere


def test_forced_pad_never_picks_pad_at_char_tick():
    from evaluate_reverse import generate_batch_with_stats

    records, vocab, _ = _setup()
    # A stub that always prefers PAD: at character ticks, PAD must be excluded
    # and the next-best token selected.
    model = _StubModel(
        len(vocab["output"]), prefer_pad=True,
        pad_out=vocab["pad_out"], char_out=vocab["output_to_id"]["イ"],
    )
    delay = 0
    gens = generate_batch_with_stats(
        model, records, vocab, max_new=64, delay=delay, force_pad_schedule=True
    )
    for record, gen in zip(records, gens):
        gold = output_stream_for_delay(record, delay, max_ticks=64)
        for t, tok in enumerate(gen["tick_tokens"]):
            if gold[t] != "<PAD>":
                assert tok not in ("<PAD>", "<EPAD>"), (t, gold[t], tok)
        assert gen["raw_pad_at_char_tick"] > 0


def test_normal_generation_unchanged_by_forced_option():
    from evaluate_reverse import generate_batch, generate_batch_with_stats

    records, vocab, model = _setup()
    old = generate_batch(model, records, vocab, max_new=64)
    new = generate_batch_with_stats(model, records, vocab, max_new=64)
    assert [(g[0], g[1]) for g in old] == [(g["final"], g["display"]) for g in new]
    # force_pad_schedule off equals default off
    off = generate_batch_with_stats(
        model, records, vocab, max_new=64, delay=0, force_pad_schedule=False
    )
    assert [(g["final"], g["display"]) for g in off] == [(g["final"], g["display"]) for g in new]


def test_forced_pad_requires_delay():
    from evaluate_reverse import generate_batch_with_stats

    records, vocab, model = _setup()
    try:
        generate_batch_with_stats(model, records, vocab, force_pad_schedule=True)
    except ValueError:
        return
    raise AssertionError("expected ValueError when delay is missing")


def test_epochs_recorded_in_checkpoint_config(tmp_path):
    from train import main as train_main

    pad_out, eos_out, bos_out = 0, 1, 2
    vocab = {
        "input": ["<BOS>", "<UNK>", "a", "<EOS>", "<PAD>"],
        "output": ["<PAD>", "<EOS>", "<BOS>", "あ", "い"],
        "input_to_id": {"<BOS>": 0, "<UNK>": 1, "a": 2, "<EOS>": 3, "<PAD>": 4},
        "output_to_id": {"<PAD>": 0, "<EOS>": 1, "<BOS>": 2, "あ": 3, "い": 4},
        "pad_in": 4, "unk_in": 1, "bos_in": 0, "eos_in": 3,
        "epad_out": 0, "bos_out": bos_out, "eos_out": eos_out, "pad_out": pad_out,
    }
    ex = [
        {"length": 4, "input": [2, 2, 2, 3], "output": [3, pad_out, 4, 1]},
        {"length": 3, "input": [2, 2, 3], "output": [4, 3, 1]},
        {"length": 5, "input": [2, 2, 2, 2, 3], "output": [3, 4, 3, 4, 1]},
        {"length": 2, "input": [2, 3], "output": [3, 1]},
    ]
    data_dir = tmp_path / "data"
    for split in ("train", "valid"):
        p = data_dir / "delay_1" / f"{split}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(ex), encoding="utf-8")
    (data_dir / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    for epochs in (30, 60):
        out_dir = tmp_path / f"ckpt_{epochs}"
        train_main([
            "--delay", "1", "--data-dir", str(data_dir), "--out-dir", str(out_dir),
            "--epochs", str(epochs), "--batch-size", "2", "--d-model", "8", "--layers", "1",
            "--heads", "2", "--d-ff", "16", "--max-len", "8", "--device", "cpu",
            "--pad-loss", "all",
        ])
        config = json.loads((out_dir / "delay_1" / "config.json").read_text(encoding="utf-8"))
        log = json.loads((out_dir / "delay_1" / "train_log.json").read_text(encoding="utf-8"))
        assert config["epochs"] == epochs
        assert log["history"][-1]["epoch"] == epochs
