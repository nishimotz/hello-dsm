"""Small causal Transformer for Delayed Streams Modeling."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 256):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class DSMTransformer(nn.Module):
    """At tick t: emb(U_t) + emb(W_{t-1}) -> predict W_t, with a causal mask."""

    def __init__(
        self,
        input_vocab_size: int,
        output_vocab_size: int,
        d_model: int = 256,
        n_layers: int = 6,
        n_heads: int = 8,
        d_ff: int = 1024,
        max_len: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.input_emb = nn.Embedding(input_vocab_size, d_model)
        self.output_emb = nn.Embedding(output_vocab_size, d_model)
        self.pos = PositionalEncoding(d_model, max_len)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, output_vocab_size)

    def forward(self, input_ids: torch.Tensor, prev_output_ids: torch.Tensor) -> torch.Tensor:
        x = self.input_emb(input_ids) + self.output_emb(prev_output_ids)
        x = self.pos(x * math.sqrt(self.d_model))
        t = input_ids.size(1)
        mask = torch.triu(torch.ones(t, t, dtype=torch.bool, device=input_ids.device), diagonal=1)
        x = self.encoder(x, mask=mask)
        return self.head(self.norm(x))

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, bos_out: int, eos_out: int, max_new_tokens: int, pad_out: int | None = None):
        """Autoregressive generation for a batch of input token streams.

        Returns (generated_ids [B, T], lengths [B]).
        """
        self.eval()
        device = input_ids.device
        b, t_in = input_ids.shape
        prev = torch.full((b, 1), bos_out, dtype=torch.long, device=device)
        generated = []
        finished = torch.zeros(b, dtype=torch.bool, device=device)
        length = torch.zeros(b, dtype=torch.long, device=device)
        t_limit = min(self.max_len, max(t_in, max_new_tokens + 1))
        # extend input with PAD id (same as input_vocab pad id? caller passes padded input
        # already up to t_limit; if shorter, pad with last token)
        if input_ids.size(1) < t_limit:
            pad = input_ids[:, -1:].expand(-1, t_limit - input_ids.size(1))
            input_ids = torch.cat([input_ids, pad], dim=1)
        for t in range(t_limit):
            inp = input_ids[:, : t + 1]
            prev_in = prev[:, : t + 1]
            logits = self.forward(inp, prev_in)[:, -1, :]
            next_id = logits.argmax(dim=-1)
            generated.append(next_id)
            newly_finished = (~finished) & (next_id == eos_out)
            length = torch.where((~finished) & (~newly_finished), length + 1, length)
            finished = finished | newly_finished
            prev = torch.cat([prev, next_id.unsqueeze(1)], dim=1)
            if finished.all():
                break
        if generated:
            gen = torch.stack(generated, dim=1)
        else:
            gen = torch.empty((b, 0), dtype=torch.long, device=device)
        return gen, length
