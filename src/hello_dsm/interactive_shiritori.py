"""Interactive shiritori dialogue demo: one braille word in, one reply out.

The user types a word (katakana or hiragana; hiragana is converted to its
katakana reading with libkuraji). The trained shiritori DSM reads the word's
braille cells and generates a shiritori reply word autoregressively.

Commands:
- Enter on a word: take a turn (input -> model reply -> next turn's input)
- 'auto N': play N turns automatically from the last word
- 'check': show whether the last reply was a valid shiritori answer
- 'reset' / 'quit'
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

from .checkpoint import load_checkpoint
from .shiritori import (
    canonical_reply,
    first_mora,
    last_mora,
    reply_candidates,
    to_katakana,
)


class ShiritoriDecoder:
    """Autoregressive decoder for the shiritori dialogue task."""

    def __init__(self, checkpoint: Path, max_new: int = 16):
        self.model, self.config, self.vocab = load_checkpoint(checkpoint)
        self.max_new = max_new
        v = self.vocab
        self.in_m = v["input_to_id"]
        self.out_vocab = v["output"]
        self.pad_in = v["pad_in"]
        self.bos_out = v["bos_out"]
        self.eos_id = v["eos_out"]
        self.unk_in = v["unk_in"]
        self.eos_in = v["eos_in"]
        self.device = next(self.model.parameters()).device

    def reply(self, cells: str) -> str:
        ids = [self.in_m.get(c, self.unk_in) for c in cells] + [self.eos_in]
        t_limit = min(self.model.max_len, len(ids) + self.max_new)
        ids = ids + [self.pad_in] * max(0, t_limit - len(ids))
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        history = [self.bos_out]
        out: list[str] = []
        self.model.eval()
        for t in range(t_limit):
            with torch.no_grad():
                prev = torch.tensor([history], dtype=torch.long, device=self.device)
                logits = self.model(inp[:, : t + 1], prev)[:, -1, :]
                nid = int(logits.argmax(dim=-1).item())
            tok = self.out_vocab[nid]
            if tok == "<EOS>":
                break
            if tok not in ("<PAD>", "<EPAD>"):
                out.append(tok)
            history.append(nid)
        return "".join(out)


def resolve_checkpoint(root: Path, delay: int, checkpoint: Path | None) -> Path:
    if checkpoint is not None:
        return checkpoint
    return root / "checkpoints_shiritori" / f"delay_{delay}"


def braille_of_word(word: str) -> str:
    from .shiritori import braille_of_word as _braille

    return _braille(word)


def run_interactive(
    delay: int = 2,
    checkpoint: Path | None = None,
    stdin=None,
    stdout=None,
    start_word: str | None = None,
) -> None:
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    root = Path(__file__).resolve().parents[2]
    ckpt = resolve_checkpoint(root, delay, checkpoint)
    decoder = ShiritoriDecoder(ckpt)
    print(f"しりとり対話デモ（学習済みDSM、{ckpt.parent.name}/{ckpt.name}、遅延 d={delay}）", file=stdout)
    print("  語（カタカナ/ひらがな）を入力すると、モデルがしりとりの返答を1語返します。", file=stdout)
    print("  'check'=直前の返答の判定 / 'auto N'=Nターン自動で続ける / 'reset' / 'quit'", file=stdout)

    word: str | None = None
    last_input = ""
    last_reply = ""
    if start_word:
        word = to_katakana(start_word.strip())
        print(f"開始語: {word}", file=stdout)

    while True:
        prompt = f"語を入力（{word if word else '最初の語'} のしりとり）> "
        print(prompt, end="", file=stdout)
        stdout.flush()
        try:
            line = stdin.readline()
        except KeyboardInterrupt:
            break
        if not line:
            break
        raw = line.strip()
        if raw in ("quit", "exit", "q"):
            break
        if raw == "reset":
            word = None
            last_input = ""
            last_reply = ""
            print("（リセット）", file=stdout)
            continue
        if raw == "check":
            if not last_reply:
                print("（まだ返答がない）", file=stdout)
            elif not last_input:
                print(f"（直前の返答: {last_reply}）", file=stdout)
            else:
                ok = last_reply in reply_candidates(last_input)
                print(f"（{last_input} → {last_reply}: "
                      f"{'しりとりとして有効' if ok else 'しりとりとして無効'}、"
                      f"末尾モーラ={last_mora(last_input)} / 返答の先頭={first_mora(last_reply) if last_reply else '-'}）",
                      file=stdout)
            continue
        if raw.startswith("auto "):
            try:
                n = int(raw.split(None, 1)[1])
            except ValueError:
                print("（auto の後に回数を指定: 例 auto 5）", file=stdout)
                continue
            cur = word
            if not cur:
                print("（最初の語を先に入力してください）", file=stdout)
                continue
            for _ in range(n):
                last_input = cur
                cells = braille_of_word(cur)
                last_reply = decoder.reply(cells)
                print(f"  {cur} → {last_reply}", file=stdout)
                if not last_reply:
                    break
                cur = last_reply
            word = cur
            continue
        if not raw:
            continue
        try:
            word = to_katakana(raw)
        except Exception as exc:  # pragma: no cover - defensive
            print(f"（変換できない: {exc}）", file=stdout)
            continue
        last_input = word
        cells = braille_of_word(word)
        last_reply = decoder.reply(cells)
        print(f"  セル列: {cells}", file=stdout)
        print(f"  {word} → {last_reply}", file=stdout)
        print(f"  （参考: 語彙の正準返答は {canonical_reply(word)}）", file=stdout)
        word = last_reply
    print("", file=stdout)


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Interactive shiritori dialogue demo (6-dot braille word in, reply word out)")
    ap.add_argument("--delay", type=int, default=2)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--start", default=None, help="first word to start the chain with")
    args = ap.parse_args(argv)
    run_interactive(delay=args.delay, checkpoint=args.checkpoint, start_word=args.start)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
