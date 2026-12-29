"""Interactive dialogue demo: type 6-dot braille cells and get text back.

Two output modes:
- kanji: kanji-kana mixed text (original text) via the kanji-kana reverse model
- kana: reading in katakana via the reading reverse model

Both decode a cell prefix provisionally (no EOS) on Enter and finally with EOS
when the user types 'end'.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

from .checkpoint import load_checkpoint


class ReverseDecoder:
    """Generic autoregressive decoder for reverse-task checkpoints."""

    def __init__(self, checkpoint: Path, max_new: int = 64):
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

    def decode(self, cells: str, final: bool = False) -> str:
        ids = [self.in_m.get(c, self.unk_in) for c in cells]
        if final:
            ids.append(self.eos_in)
        t_limit = min(self.model.max_len, len(ids) + self.max_new)
        ids = ids + [self.pad_in] * max(0, t_limit - len(ids))
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        prev_history = [self.bos_out]
        out: list[str] = []
        self.model.eval()
        for t in range(t_limit):
            with torch.no_grad():
                prev = torch.tensor([prev_history], dtype=torch.long, device=self.device)
                logits = self.model(inp[:, : t + 1], prev)[:, -1, :]
                nid = int(logits.argmax(dim=-1).item())
            if nid == self.eos_id and final:
                break
            tok = self.out_vocab[nid]
            if tok not in ("<PAD>", "<EOS>"):
                out.append(tok)
            prev_history.append(nid)
            if tok == "<EOS>":
                break
        return "".join(out)


# backwards-compatible name
KanjiReverseDecoder = ReverseDecoder


def resolve_checkpoint(root: Path, mode: str, delay: int, checkpoint: Path | None) -> Path:
    if checkpoint is not None:
        return checkpoint
    if mode == "kana":
        return root / "checkpoints_reverse" / f"delay_{delay}"
    long_ckpt = root / "checkpoints_reverse_kanji_long" / f"delay_{delay}"
    if (long_ckpt / "config.json").exists():
        return long_ckpt
    return root / "checkpoints_reverse_kanji" / f"delay_{delay}"


def run_interactive(
    mode: str = "kanji",
    delay: int = 2,
    checkpoint: Path | None = None,
    stdin=None,
    stdout=None,
) -> None:
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    root = Path(__file__).resolve().parents[2]
    ckpt = resolve_checkpoint(root, mode, delay, checkpoint)
    decoder = ReverseDecoder(ckpt)
    label = {
        "kana": "読み（カタカナ）",
        "kanji": "漢字仮名交じり文",
    }[mode]
    prompt = "点字セルを入力（Enter=途中確定 / 'end'=文末確定 / 'reset' / 'quit'）> "
    pending = ""
    print(f"6点入力→{label} 対話デモ（学習済み逆点訳DSM、{ckpt.parent.name}/{ckpt.name}）", file=stdout)
    print(f"  Enterを押すと、そこまでのセルで確定できる{label}を表示します。", file=stdout)
    print("  'end' で文末(EOS)として最終形を表示します。", file=stdout)
    print("  'mode kana' / 'mode kanji' で出力を切替（両モデルを順に試せます）。", file=stdout)
    while True:
        print(prompt, end="", file=stdout)
        stdout.flush()
        try:
            line = stdin.readline()
        except KeyboardInterrupt:
            break
        if not line:
            break
        raw = line.rstrip("\n")
        cmd = raw.strip()
        if cmd in ("quit", "exit", "q"):
            break
        if cmd == "reset":
            pending = ""
            print("（リセット）", file=stdout)
            continue
        if cmd.startswith("mode "):
            new_mode = cmd.split(None, 1)[1].strip()
            if new_mode in ("kana", "kanji"):
                mode = new_mode
                ckpt = resolve_checkpoint(root, mode, delay, None)
                decoder = ReverseDecoder(ckpt)
                label = {"kana": "読み（カタカナ）", "kanji": "漢字仮名交じり文"}[mode]
                print(f"（出力を {label} に切替: {ckpt.parent.name}/{ckpt.name}）", file=stdout)
            else:
                print("（mode kana / mode kanji のどちらかを指定）", file=stdout)
            continue
        if cmd == "end" or raw == ".":
            final = decoder.decode(pending, final=True)
            print(f"確定: {final}", file=stdout)
            pending = ""
            continue
        if raw.strip() == "":
            if pending:
                print(f"途中: {decoder.decode(pending, final=False)}", file=stdout)
            else:
                print("（入力なし）", file=stdout)
            continue
        pending += raw
        print(f"セル: {pending}", file=stdout)
        print(f"途中: {decoder.decode(pending, final=False)}", file=stdout)
    print("", file=stdout)


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Interactive 6-dot input -> text demo (kana or kanji output)")
    ap.add_argument("--mode", choices=["kana", "kanji"], default="kanji")
    ap.add_argument("--delay", type=int, default=2)
    ap.add_argument("--checkpoint", type=Path, default=None)
    args = ap.parse_args(argv)
    run_interactive(mode=args.mode, delay=args.delay, checkpoint=args.checkpoint)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
