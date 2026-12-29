from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train import (  # noqa: E402
    PAD_LOSS_MODES,
    load_examples,
    loss_mask,
    make_batches,
    masked_cross_entropy,
)


def _synthetic():
    # 3 examples: lengths 4, 2, 3. Output tokens: chars plus PAD inside the
    # example (example 1, tick 1) and EOS at the end.
    pad_out = 0
    examples = [
        {"length": 4, "input": [1, 2, 3, 4], "output": [5, pad_out, 6, 7]},
        {"length": 2, "input": [1, 2], "output": [8, 9]},
        {"length": 3, "input": [1, 2, 3], "output": [10, 11, pad_out]},
    ]
    return examples, pad_out


def test_make_batches_in_range_mask_matches_lengths():
    examples, _ = _synthetic()
    batches = make_batches(examples, 2, pad_in=0, pad_out=0, shuffle=False)
    # deterministic order (no shuffle): chunks [[0,1],[2]]
    first = batches[0]
    assert len(first) == 4
    inp, out, prev, in_range = first
    assert inp.shape == out.shape == prev.shape == in_range.shape == (2, 4)
    assert in_range.tolist() == [[True, True, True, True], [True, True, False, False]]
    # trailing positions filled with pad_out
    assert out[1, 2:].tolist() == [0, 0]


def test_mask_modes_select_expected_positions():
    examples, pad_out = _synthetic()
    batches = make_batches(examples, 3, pad_in=0, pad_out=pad_out, shuffle=False)
    inp, out, prev, in_range = batches[0]
    assert out.tolist() == [[5, 0, 6, 7], [8, 9, 0, 0], [10, 11, 0, 0]]
    assert in_range.tolist() == [
        [True, True, True, True],
        [True, True, False, False],
        [True, True, True, False],
    ]
    mask_all = loss_mask(out, in_range, "all", pad_out)
    assert mask_all.tolist() == [[True] * 4, [True] * 4, [True] * 4]
    mask_batch = loss_mask(out, in_range, "batch-only-ignore", pad_out)
    assert mask_batch.tolist() == in_range.tolist()
    mask_ignore = loss_mask(out, in_range, "ignore", pad_out)
    assert mask_ignore.tolist() == [
        [True, False, True, True],  # in-example PAD at tick 1 excluded
        [True, True, False, False],
        [True, True, False, False],  # in-example PAD at tick 2 excluded, trailing excluded
    ]


def test_masked_cross_entropy_matches_reference_for_all():
    torch.manual_seed(0)
    logits = torch.randn(3, 4, 12)
    target = torch.tensor([[5, 0, 6, 7], [8, 9, 0, 0], [10, 11, 0, 0]])
    in_range = torch.tensor([
        [True, True, True, True],
        [True, True, False, False],
        [True, True, True, False],
    ])
    mask_all = loss_mask(target, in_range, "all", pad_out=0)
    loss, n = masked_cross_entropy(logits, target, mask_all)
    ref = F.cross_entropy(logits.reshape(-1, 12), target.reshape(-1))
    assert torch.allclose(loss, ref)
    assert n == 12


def test_masked_cross_entropy_divides_by_selected_tokens():
    torch.manual_seed(0)
    logits = torch.randn(3, 4, 12)
    target = torch.tensor([[5, 0, 6, 7], [8, 9, 0, 0], [10, 11, 0, 0]])
    in_range = torch.tensor([
        [True, True, True, True],
        [True, True, False, False],
        [True, True, True, False],
    ])
    for mode in PAD_LOSS_MODES:
        mask = loss_mask(target, in_range, mode, pad_out=0)
        loss, n = masked_cross_entropy(logits, target, mask)
        assert n == int(mask.sum().item())
        assert n > 0
        ce = F.cross_entropy(logits.reshape(-1, 12), target.reshape(-1), reduction="none")
        expected = (ce * mask.reshape(-1)).sum() / n
        assert torch.allclose(loss, expected)


def test_valid_loss_breakdown_is_recorded(tmp_path):
    # Tiny real training run: check the config keeps pad_loss and that the
    # training log records the per-mode and char/pad breakdowns.
    from train import main as train_main

    pad_out = 0
    eos_out = 1
    bos_out = 2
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
        p = data_dir / "delay_0" / f"{split}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(ex), encoding="utf-8")
    (data_dir / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    out_dir = tmp_path / "ckpt"
    train_main([
        "--delay", "0", "--data-dir", str(data_dir), "--out-dir", str(out_dir),
        "--epochs", "1", "--batch-size", "2", "--d-model", "8", "--layers", "1",
        "--heads", "2", "--d-ff", "16", "--max-len", "8", "--device", "cpu",
        "--pad-loss", "ignore",
    ])
    ckpt = out_dir / "delay_0"
    config = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    assert config["pad_loss"] == "ignore"
    log = json.loads((ckpt / "train_log.json").read_text(encoding="utf-8"))
    assert log["pad_loss"] == "ignore"
    epoch = log["history"][0]
    assert epoch["valid_char_tokens"] > 0
    assert epoch["valid_pad_tokens"] > 0
    assert epoch["valid_trailing_pad_tokens"] > 0
    assert epoch["valid_loss_tokens"] == epoch["valid_char_tokens"]
    assert epoch["valid_char_loss"] is not None
    assert epoch["valid_pad_loss"] is not None
    assert epoch["valid_trailing_pad_loss"] is not None


def test_make_batches_keeps_legacy_positions():
    """The first three tuple elements must be unchanged from the current implementation."""
    examples, pad_out = _synthetic()
    inp, out, prev, in_range = make_batches(examples, 3, pad_in=0, pad_out=0, shuffle=False)[0]
    assert inp.tolist() == [[1, 2, 3, 4], [1, 2, 0, 0], [1, 2, 3, 0]]
    assert out.tolist() == [[5, 0, 6, 7], [8, 9, 0, 0], [10, 11, 0, 0]]
    assert prev.tolist() == [[0, 5, 0, 6], [0, 8, 0, 0], [0, 10, 11, 0]]
    assert in_range.sum().item() == 4 + 2 + 3
