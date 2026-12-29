from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hello_dsm.model import DSMTransformer  # noqa: E402


def _tiny_checkpoint(tmp_path: Path):
    config = {
        "delay": 2,
        "input_vocab_size": 10,
        "output_vocab_size": 6,
        "d_model": 16,
        "n_layers": 1,
        "n_heads": 2,
        "d_ff": 32,
        "max_len": 8,
        "seed": 0,
        "epochs": 1,
        "batch_size": 1,
        "lr": 1e-3,
        "device": "cpu",
    }
    vocab = {
        "input": ["<BOS>", "<UNK>", "あ", "<EOS>", "<PAD>", "a", "b", "c", "d", "e"],
        "output": ["<EPAD>", "<BOS>", "⠁", "⠃", "<EOS>", "<PAD>"],
        "input_to_id": {t: i for i, t in enumerate(["<BOS>", "<UNK>", "あ", "<EOS>", "<PAD>", "a", "b", "c", "d", "e"])},
        "output_to_id": {t: i for i, t in enumerate(["<EPAD>", "<BOS>", "⠁", "⠃", "<EOS>", "<PAD>"])},
        "pad_in": 4, "unk_in": 1, "bos_in": 0, "eos_in": 3,
        "epad_out": 0, "bos_out": 1, "eos_out": 4, "pad_out": 5,
    }
    torch.manual_seed(0)
    model = DSMTransformer(
        config["input_vocab_size"], config["output_vocab_size"],
        d_model=config["d_model"], n_layers=config["n_layers"], n_heads=config["n_heads"],
        d_ff=config["d_ff"], max_len=config["max_len"],
    )
    ckpt = tmp_path / "delay_2"
    ckpt.mkdir()
    torch.save(model.state_dict(), ckpt / "model.pt")
    (ckpt / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (ckpt / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    return ckpt


def test_save_reload_same_generation(tmp_path):
    from hello_dsm.checkpoint import load_checkpoint
    from hello_dsm.evaluate import _decode_generation

    ckpt = _tiny_checkpoint(tmp_path)
    model_a, config, vocab = load_checkpoint(ckpt)
    model_b, _, _ = load_checkpoint(ckpt)
    gen_a, _ = _decode_generation(model_a, config["delay"], "あa", vocab, max_new_tokens=8)
    gen_b, _ = _decode_generation(model_b, config["delay"], "あa", vocab, max_new_tokens=8)
    assert gen_a == gen_b
