"""Save/load checkpoint directory: weights, vocabulary and config together."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .model import DSMTransformer


def load_checkpoint(directory: Path, device: str = "cpu") -> tuple[DSMTransformer, dict, dict]:
    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    vocab = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
    model = DSMTransformer(
        input_vocab_size=config["input_vocab_size"],
        output_vocab_size=config["output_vocab_size"],
        d_model=config["d_model"],
        n_layers=config["n_layers"],
        n_heads=config["n_heads"],
        d_ff=config["d_ff"],
        max_len=config["max_len"],
    )
    state = torch.load(directory / "model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, config, vocab
