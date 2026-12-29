"""CLI demo: feed a sentence one character per tick and show input/output/rewrites."""
from __future__ import annotations

from pathlib import Path

from .baseline import baseline_trace
from .evaluate import model_display_trace
from .libkuraji_adapter import translate_sentence


def _rewrite_marks(prev: str, cur: str) -> str:
    """Return a marker string aligned to cur: '*' changed, '-' removed, ' ' same/new."""
    if not prev:
        return " " * len(cur)
    marks = []
    common = min(len(prev), len(cur))
    for p in range(len(cur)):
        if p < common:
            marks.append(" " if prev[p] == cur[p] else "*")
        else:
            marks.append("+")
    return "".join(marks)


def run_baseline_demo(text: str, delay: int) -> None:
    final_cells, _, _ = translate_sentence(text)
    trace = baseline_trace(text, delay, extra_ticks=2)
    print(f"# baseline: libkuraji partial conversion + delay d={delay}")
    print(f"# final: {final_cells}")
    prev = ""
    for t, line in enumerate(trace["per_tick"]):
        inp = text[t] if t < len(text) else ("<EOS>" if t == len(text) else "<PAD>")
        marks = _rewrite_marks(prev, line)
        print(f"t={t:02d} in={inp} out={line} diff={marks}")
        prev = line
    print(f"rewrites={trace['rewrite_events']} confirm_tick={trace['confirm_tick']} "
          f"irreversible_wrong={trace['irreversible_wrong']}")


def run_model_demo(text: str, delay: int, checkpoint: Path) -> None:
    from .checkpoint import load_checkpoint

    model, config, vocab = load_checkpoint(checkpoint)
    trace = model_display_trace(model, text, delay, vocab)
    final_cells, _, _ = translate_sentence(text)
    print(f"# model: trained DSM Transformer d={delay} from {checkpoint}")
    print(f"# final: {final_cells}")
    prev = ""
    for t, in_tok, line in trace:
        marks = _rewrite_marks(prev, line)
        print(f"t={t:02d} in={in_tok} out={line} diff={marks}")
        prev = line
    print(f"generated: {trace[-1][2] if trace else ''}")


def run_reverse_demo(text: str, delay: int, predictor: str = "reference", checkpoint: Path | None = None) -> None:
    from .reverse import build_record, model_display_trace, reference_trace

    record = build_record(text)
    print(f"# reverse: braille cells -> reading (6-dot input), d={delay} cells, predictor={predictor}")
    print(f"# reading: {record['reading']}")
    print(f"# cells  : {record['cells']}")
    if predictor == "model":
        from .checkpoint import load_checkpoint

        ckpt = checkpoint or (Path(__file__).resolve().parents[1] / "checkpoints_reverse" / f"delay_{delay}")
        model, config, vocab = load_checkpoint(ckpt)
        trace = model_display_trace(model, record, vocab)
    else:
        trace = reference_trace(record, delay)
    prev = ""
    for t, in_tok, line in trace:
        marks = _rewrite_marks(prev, line)
        print(f"t={t:02d} in={in_tok} out={line} diff={marks}")
        prev = line
    print(f"generated: {trace[-1][2] if trace else ''}")


def run_reverse_kanji_demo(text: str, delay: int, predictor: str = "reference", checkpoint: Path | None = None) -> None:
    from .reverse_kanji import build_record, model_display_trace, reference_trace

    record = build_record(text)
    print(f"# reverse-kanji: braille cells -> kanji-kana text (6-dot input), d={delay} cells, predictor={predictor}")
    print(f"# text  : {record['text']}")
    print(f"# cells : {record['cells']}")
    if predictor == "model":
        from .checkpoint import load_checkpoint

        ckpt = checkpoint or (Path(__file__).resolve().parents[1] / "checkpoints_reverse_kanji" / f"delay_{delay}")
        model, config, vocab = load_checkpoint(ckpt)
        trace = model_display_trace(model, record, vocab)
    else:
        trace = reference_trace(record, delay)
    prev = ""
    for t, in_tok, line in trace:
        marks = _rewrite_marks(prev, line)
        print(f"t={t:02d} in={in_tok} out={line} diff={marks}")
        prev = line
    print(f"generated: {trace[-1][2] if trace else ''}")
