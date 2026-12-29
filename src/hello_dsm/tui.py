"""Teaching TUI: scenes 1-7, with --plain and --selftest.

Scenes 1-3 are compact teaching scenes that work without third-party TUI
libraries. Scene 4 is "点字変換（遅延と書き換え）", scene 5 is reverse
(braille -> reading/kanji text), scene 6 is shiritori dialogue, scene 7 is
Hyakunin Isshu (upper-line braille cells -> lower line in kanji-kana text,
start delay = tick of the first lower-line character).
The predictor kind (baseline libkuraji partial conversion / trained DSM model)
is always shown in the scene 4 header and notes.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .baseline import baseline_trace
from .evaluate import model_display_trace
from .libkuraji_adapter import translate_sentence
from .streams import schedule_cells

SCENES = [
    ("1", "入力ストリームとtick"),
    ("2", "遅延を置く"),
    ("3", "書き換え可能表示と確定"),
    ("4", "点字変換（遅延と書き換え）"),
    ("5", "逆点訳（6点入力→読み／漢字仮名交じり文）"),
    ("6", "しりとり対話（点字の語→しりとりの返答）"),
    ("7", "百人一首（上の句の点字セル列→下の句）"),
]

DEFAULT_SCENE4_TEXT = "私は点字を読みます。"
DEFAULT_SCENE5_TEXT = "東京タワーは高い。"
DEFAULT_SCENE6_TEXT = "リンゴ"
DEFAULT_SCENE7_TEXT = "秋の田の かりほの庵の 苫をあらみ"


def scene1_lines(text: str) -> list[str]:
    lines = [f"場面1 {SCENES[0][1]}", "tick: 入力1文字が到着する間隔"]
    for t, ch in enumerate(list(text) + ["<EOS>"]):
        lines.append(f"  t={t:02d} U_t={ch}")
    lines.append("  （tickは実時間ではなく、1文字の到着間隔）")
    return lines


def scene2_lines(text: str, delay: int = 2) -> list[str]:
    cells, inpos, _ = translate_sentence(text)
    ticks = schedule_cells(inpos, delay)
    lines = [f"場面2 {SCENES[1][1]} (d={delay})",
             "libkuraji の inpos[j] はセルjが指す原文の文字位置（1文字が複数セルなら重複）。",
             "セルjの最早tick = inpos[j] + d、1tickに1セルまで順序を保って後ろへずらす"]
    for j, (c, p, tk) in enumerate(zip(cells, inpos, ticks)):
        lines.append(f"  cell[{j:02d}]={c} inpos={p:02d} -> tick={tk:02d}")
    return lines


def scene3_lines(text: str, delay: int = 2) -> list[str]:
    trace = baseline_trace(text, delay, extra_ticks=1)
    lines = [f"場面3 {SCENES[2][1]} (d={delay})",
             "書き換え可能表示は毎tickで変化しうる。取り消し不能出力は初回確定で固定。"]
    lines.append(f"  最終形: {trace['final_cells']}")
    lines.append(f"  書き換えイベント={trace['rewrite_events']} 取り消し不能誤り={trace['irreversible_wrong']} "
                 f"確定tick={trace['confirm_tick']}")
    return lines


def scene4_lines(text: str, delay: int, predictor: str, checkpoint: Path | None = None) -> list[str]:
    lines = [f"場面4 {SCENES[3][1]}"]
    if predictor == "model":
        ckpt = checkpoint or (Path(__file__).resolve().parents[2] / "checkpoints" / f"delay_{delay}")
        if not (ckpt / "config.json").exists():
            lines.append(f"予測器: 学習済みDSM（チェックポイント未作成: {ckpt}）")
            lines.append("  → scripts/train.py で作成するか、--predictor baseline を使ってください。")
            return lines
        from .checkpoint import load_checkpoint

        model, config, vocab = load_checkpoint(ckpt)
        trace = model_display_trace(model, text, delay, vocab)
        lines.append(f"予測器: 学習済みDSM Transformer（d={delay}、checkpoint={ckpt}）")
        final_cells, _, _ = translate_sentence(text)
        lines.append(f"最終形: {final_cells}")
        prev = ""
        rewrites = 0
        for t, in_tok, disp in trace:
            changed = 0
            common = min(len(prev), len(disp))
            for p in range(common):
                if prev[p] != disp[p]:
                    changed += 1
            if len(prev) > len(disp):
                changed += len(prev) - len(disp)
            rewrites += changed
            lines.append(f"  t={t:02d} in={in_tok} out={disp} rewrite={changed}")
            prev = disp
        lines.append(f"生成結果: {trace[-1][2] if trace else ''}")
        lines.append(f"書き換え合計={rewrites}")
        lines.append("注: 予測器の中身は学習済みDSM（既存LLMのLoRAではない）")
        return lines
    # baseline predictor (libkuraji partial conversion + delay)
    trace = baseline_trace(text, delay, extra_ticks=1)
    lines.append(f"予測器: libkuraji部分変換＋遅延表示（学習前ベースライン、d={delay}）")
    lines.append(f"最終形: {trace['final_cells']}")
    prev = ""
    for t, disp in enumerate(trace["per_tick"]):
        changed = 0
        common = min(len(prev), len(disp))
        for p in range(common):
            if prev[p] != disp[p]:
                changed += 1
        if len(prev) > len(disp):
            changed += len(prev) - len(disp)
        in_tok = text[t] if t < len(text) else ("<EOS>" if t == len(text) else "<PAD>")
        lines.append(f"  t={t:02d} in={in_tok} out={disp} rewrite={changed}")
        prev = disp
    lines.append(f"書き換えイベント={trace['rewrite_events']} 取り消し不能誤り={trace['irreversible_wrong']}")
    lines.append("注: 予測器の中身はlibkuraji部分変換（学習なし）。n-gramではない。")
    return lines


def scene5_lines(
    text: str,
    delay: int,
    predictor: str,
    checkpoint: Path | None = None,
    mode: str = "kana",
) -> list[str]:
    if mode == "kanji":
        return _scene5_kanji_lines(text, delay, predictor, checkpoint)
    from .reverse import build_record, model_display_trace, reference_trace

    record = build_record(text)
    lines = [f"場面5 逆点訳（6点入力→読み）"]
    lines.append("6点入力: 1 tickに点字セル1つ。出力: 読み1文字/tick。")
    lines.append(f"読み（正解）: {record['reading']}")
    lines.append(f"セル列: {record['cells']}")
    if predictor == "model":
        ckpt = checkpoint or (Path(__file__).resolve().parents[2] / "checkpoints_reverse" / f"delay_{delay}")
        if not (ckpt / "config.json").exists():
            lines.append(f"予測器: 学習済み逆点訳DSM（チェックポイント未作成: {ckpt}）")
            return lines
        from .checkpoint import load_checkpoint

        model, config, vocab = load_checkpoint(ckpt)
        trace = model_display_trace(model, record, vocab)
        lines.append(f"予測器: 学習済み逆点訳DSM Transformer（d={delay}、checkpoint={ckpt.parent.name}/{ckpt.name}）")
        prev = ""
        for t, in_tok, disp in trace:
            changed = _count_changes(prev, disp)
            lines.append(f"  t={t:02d} in={in_tok} out={disp} rewrite={changed}")
            prev = disp
        lines.append(f"生成結果: {trace[-1][2] if trace else ''}")
        lines.append("注: 予測器の中身は学習済みDSM（逆点訳）。既存LLMのLoRAではない。")
        return lines
    trace = reference_trace(record, delay)
    lines.append(f"予測器: 遅延付き正解参照（学習なし、d={delay}セル）")
    prev = ""
    for t, in_tok, disp in trace:
        changed = _count_changes(prev, disp)
        lines.append(f"  t={t:02d} in={in_tok} out={disp} rewrite={changed}")
        prev = disp
    lines.append("注: 予測器の中身は正解参照（学習なし）。モデルは --predictor model。")
    return lines


def _scene5_kanji_lines(text: str, delay: int, predictor: str, checkpoint: Path | None = None) -> list[str]:
    from .reverse_kanji import build_record, model_display_trace, reference_trace

    record = build_record(text)
    lines = [f"場面5 逆点訳（6点入力→漢字仮名交じり文）"]
    lines.append("6点入力: 1 tickに点字セル1つ。出力: 漢字仮名交じり文1文字/tick。")
    lines.append(f"原文（正解）: {record['text']}")
    lines.append(f"セル列: {record['cells']}")
    if predictor == "model":
        root = Path(__file__).resolve().parents[2]
        long_ckpt = root / "checkpoints_reverse_kanji_long" / f"delay_{delay}"
        default_ckpt = root / "checkpoints_reverse_kanji" / f"delay_{delay}"
        ckpt = checkpoint or (long_ckpt if (long_ckpt / "config.json").exists() else default_ckpt)
        if not (ckpt / "config.json").exists():
            lines.append(f"予測器: 学習済み逆点訳DSM（チェックポイント未作成: {ckpt}）")
            return lines
        from .checkpoint import load_checkpoint

        model, config, vocab = load_checkpoint(ckpt)
        trace = model_display_trace(model, record, vocab)
        lines.append(f"予測器: 学習済み逆点訳DSM Transformer（漢字出力、d={delay}、checkpoint={ckpt.parent.name}/{ckpt.name}）")
        prev = ""
        for t, in_tok, disp in trace:
            changed = _count_changes(prev, disp)
            lines.append(f"  t={t:02d} in={in_tok} out={disp} rewrite={changed}")
            prev = disp
        lines.append(f"生成結果: {trace[-1][2] if trace else ''}")
        lines.append("注: 予測器の中身は学習済みDSM（逆点訳・漢字仮名交じり文）。既存LLMのLoRAではない。")
        return lines
    trace = reference_trace(record, delay)
    lines.append(f"予測器: 遅延付き正解参照（学習なし、d={delay}セル、漢字仮名交じり文）")
    prev = ""
    for t, in_tok, disp in trace:
        changed = _count_changes(prev, disp)
        lines.append(f"  t={t:02d} in={in_tok} out={disp} rewrite={changed}")
        prev = disp
    lines.append("注: 予測器の中身は正解参照（学習なし）。モデルは --predictor model。")
    return lines


def _count_changes(prev: str, cur: str) -> int:
    changed = 0
    common = min(len(prev), len(cur))
    for p in range(common):
        if prev[p] != cur[p]:
            changed += 1
    if len(prev) > len(cur):
        changed += len(prev) - len(cur)
    return changed


def scene6_lines(word: str, delay: int, predictor: str, checkpoint: Path | None = None) -> list[str]:
    from .shiritori import (
        braille_of_word,
        build_record,
        canonical_reply,
        is_valid_reply,
        model_display_trace,
        reference_trace,
        reply_candidates,
        reply_ticks,
        load_lexicon,
        to_katakana,
    )

    lexicon = load_lexicon()
    try:
        word = to_katakana(word.strip())
    except Exception:
        word = word.strip()
    cells = braille_of_word(word)
    reply = canonical_reply(word, lexicon)
    record = build_record(word, reply)
    lines = [f"場面6 {SCENES[5][1]}"]
    lines.append("6点入力: 語の点字セル列（1セル/tick）、最後にEOS。出力: しりとりの返答語（1文字/tick）。")
    lines.append(f"入力語: {word} / セル列: {cells}")
    lines.append(f"語彙の候補: {', '.join(reply_candidates(word, lexicon)[:6])}（ほか{max(0, len(reply_candidates(word, lexicon)) - 6)}語）")
    lines.append(f"語彙の正準返答（最短）: {reply}")
    if predictor == "model":
        root = Path(__file__).resolve().parents[2]
        ckpt = checkpoint or (root / "checkpoints_shiritori" / f"delay_{delay}")
        if not (ckpt / "config.json").exists():
            lines.append(f"予測器: 学習済みしりとりDSM（チェックポイント未作成: {ckpt}）")
            lines.append("  → scripts/build_shiritori_dataset.py と scripts/train.py で作成してください。")
            return lines
        from .checkpoint import load_checkpoint

        model, config, vocab = load_checkpoint(ckpt)
        trace = model_display_trace(model, record, vocab)
        lines.append(f"予測器: 学習済みしりとりDSM Transformer（d={delay}、checkpoint={ckpt.parent.name}/{ckpt.name}）")
        prev = ""
        for t, in_tok, disp in trace:
            changed = _count_changes(prev, disp)
            lines.append(f"  t={t:02d} in={in_tok} out={disp} rewrite={changed}")
            prev = disp
        final = trace[-1][2] if trace else ""
        verdict = "しりとりとして有効" if is_valid_reply(final, word, lexicon) else "しりとりとして無効"
        lines.append(f"生成結果: {final}（{verdict}）")
        lines.append("注: 予測器の中身は学習済みDSM（しりとり対話）。既存LLMのLoRAではない。")
        return lines

    trace = reference_trace(record, delay)
    lines.append(f"予測器: 遅延付き正解参照（学習なし、d={delay}セル）")
    prev = ""
    for t, in_tok, disp in trace:
        changed = _count_changes(prev, disp)
        lines.append(f"  t={t:02d} in={in_tok} out={disp} rewrite={changed}")
        prev = disp
    lines.append("注: 予測器の中身は語彙参照の正解（学習なし）。モデルは --predictor model / 対話は scripts/shiritori_demo.py。")
    return lines



def scene7_lines(text: str, start_delay: int, predictor: str, checkpoint: Path | None = None) -> list[str]:
    from .interactive_hyakunin import build_trace, format_trace, resolve_poem
    from .hyakunin import START_DELAYS

    if start_delay not in START_DELAYS:
        return [
            f"場面7 {SCENES[6][1]}",
            f"開始遅延は {START_DELAYS} のいずれか（指定: {start_delay}）",
        ]
    try:
        record = resolve_poem(text)
    except ValueError as exc:
        return [f"場面7 {SCENES[6][1]}", f"上の句を特定できません: {exc}"]
    lines = [f"場面7 {SCENES[6][1]}"]
    try:
        trace = build_trace(
            record, start_delay, predictor, checkpoint=checkpoint
        )
    except FileNotFoundError as exc:
        lines.append(f"予測器: 学習済み百人一首DSM（チェックポイント未作成: {checkpoint_for_message(start_delay)}）")
        lines.append(str(exc))
        return lines
    lines.extend(format_trace(trace))
    if predictor == "model":
        lines.append("注: 予測器の中身は学習済みDSM（百人一首の閉じた世界の想起）。既存LLMのLoRAではない。")
    else:
        lines.append("注: 予測器の中身は接頭辞参照ベースライン（学習なし。複数候補は歌番号最小）。")
    lines.append("注: 100首すべてが学習対象かつ評価対象。未知データへの汎化を測る場面ではない。")
    return lines


def checkpoint_for_message(start_delay: int) -> Path:
    return Path(__file__).resolve().parents[2] / "checkpoints_hyakunin" / f"start_{start_delay}"


def render_scene(index: int, text: str, delay: int, predictor: str, checkpoint: Path | None, mode: str = "kana") -> list[str]:
    if index == 1:
        return scene1_lines(text)
    if index == 2:
        return scene2_lines(text, delay)
    if index == 3:
        return scene3_lines(text, delay)
    if index == 4:
        return scene4_lines(text, delay, predictor, checkpoint)
    if index == 6:
        return scene6_lines(text, delay, predictor, checkpoint)
    if index == 7:
        return scene7_lines(text, delay, predictor, checkpoint)
    return scene5_lines(text, delay, predictor, checkpoint, mode=mode)


def run_selftest() -> int:
    failures = []

    def check(cond: bool, name: str):
        if not cond:
            failures.append(name)

    for i in range(1, 8):
        text = scene_default_text(i)
        lines = render_scene(i, text, 2, "baseline", None)
        check(bool(lines), f"scene{i} produces output")
        check(len(lines) > 1, f"scene{i} has body")
    s1 = "\n".join(scene1_lines(DEFAULT_SCENE4_TEXT))
    check("U_t" in s1, "scene1 uses U_t")
    s2 = "\n".join(scene2_lines(DEFAULT_SCENE4_TEXT, 2))
    check("inpos" in s2 and "tick" in s2, "scene2 shows inpos and tick")
    s3 = "\n".join(scene3_lines(DEFAULT_SCENE4_TEXT, 2))
    check("書き換え" in s3 and "取り消し不能" in s3, "scene3 separates rewriteable and irreversible")
    s4 = "\n".join(scene4_lines(DEFAULT_SCENE4_TEXT, 2, "baseline", None))
    check("場面4" in s4 and "libkuraji" in s4 and "学習前" in s4, "scene4 labels baseline predictor")
    check("点字変換（遅延と書き換え）" in s4, "scene4 title")
    # delay scheduling property: ticks strictly increasing and >= inpos+d
    cells, inpos, _ = translate_sentence(DEFAULT_SCENE4_TEXT)
    ticks = schedule_cells(inpos, 2)
    check(all(ticks[j + 1] > ticks[j] for j in range(len(ticks) - 1)), "one cell per tick order")
    check(all(ticks[j] >= inpos[j] + 2 for j in range(len(ticks))), "tick >= inpos+d")
    s5 = "\n".join(scene5_lines(DEFAULT_SCENE5_TEXT, 2, "baseline", None))
    check("場面5" in s5 and "逆点訳" in s5, "scene5 title")
    check("学習なし" in s5, "scene5 labels reference predictor")
    check("6点入力" in s5, "scene5 mentions 6-dot input")
    s5k = "\n".join(scene5_lines(DEFAULT_SCENE5_TEXT, 2, "baseline", None, mode="kanji"))
    check("漢字仮名交じり文" in s5k and "学習なし" in s5k, "scene5 kanji mode labels")
    s6 = "\n".join(scene6_lines(DEFAULT_SCENE6_TEXT, 2, "baseline", None))
    check("場面6" in s6 and "しりとり" in s6, "scene6 title")
    check("学習なし" in s6, "scene6 labels reference predictor")
    check("語彙の正準返答" in s6, "scene6 shows lexicon canonical reply")
    s7 = "\n".join(scene7_lines(DEFAULT_SCENE7_TEXT, 2, "baseline", None))
    check("場面7" in s7 and "百人一首" in s7, "scene7 title")
    check("学習なし" in s7, "scene7 labels baseline predictor")
    check("決まり字" in s7 and "候補" in s7, "scene7 shows candidates and kimariji tick")
    check("1首に絞れた" in s7, "scene7 marks the tick where candidates collapse to one")
    # all scenes should be plain text lines (no escape sequences)
    for i in range(1, 8):
        text = scene_default_text(i)
        joined = "\n".join(render_scene(i, text, 2, "baseline", None))
        check("\x1b" not in joined, f"scene{i} has no ANSI escapes in plain mode")
    if failures:
        print("SELFTEST FAILED:")
        for f in failures:
            print(" -", f)
        return 1
    print("SELFTEST OK (scenes 1-7, plain, reference/model predictors)")
    return 0


def scene_default_text(index: int) -> str:
    return {
        5: DEFAULT_SCENE5_TEXT,
        6: DEFAULT_SCENE6_TEXT,
        7: DEFAULT_SCENE7_TEXT,
    }.get(index, DEFAULT_SCENE4_TEXT)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="hello-dsm teaching TUI")
    ap.add_argument("--scene", type=int, choices=[1, 2, 3, 4, 5, 6, 7], default=4)
    ap.add_argument("--text", default=None)
    ap.add_argument("--delay", type=int, default=2)
    ap.add_argument("--predictor", choices=["baseline", "model"], default="baseline")
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--mode", choices=["kana", "kanji"], default="kana", help="scene 5 output: reading or kanji-kana text")
    ap.add_argument("--plain", action="store_true", help="print plain text without interactive screen")
    ap.add_argument("--selftest", action="store_true", help="run self test and exit")
    args = ap.parse_args(argv)

    if args.selftest:
        return run_selftest()
    if args.text is None:
        args.text = scene_default_text(args.scene)

    lines = render_scene(args.scene, args.text, args.delay, args.predictor, args.checkpoint, mode=args.mode)
    if args.plain:
        print("\n".join(lines))
        return 0

    # Non-plain mode: still prints the scene header and content, then offers
    # a simple line prompt. Kept intentionally tiny and dependency-free.
    print(f"hello-dsm TUI 場面{args.scene}: {SCENES[args.scene - 1][1]}")
    print("\n".join(lines))
    if sys.stdin.isatty():
        try:
            while True:
                cmd = input("\n[Enter]=再表示 / 数字=場面切替 / q=終了 > ").strip()
                if cmd in ("q", "quit", "exit"):
                    break
                if cmd in ("1", "2", "3", "4", "5", "6", "7"):
                    args.scene = int(cmd)
                    if args.text == DEFAULT_SCENE4_TEXT and args.scene == 5:
                        args.text = DEFAULT_SCENE5_TEXT
                    elif args.text == DEFAULT_SCENE5_TEXT and args.scene == 6:
                        args.text = DEFAULT_SCENE6_TEXT
                    elif args.text == DEFAULT_SCENE6_TEXT and args.scene == 7:
                        args.text = DEFAULT_SCENE7_TEXT
                    lines = render_scene(args.scene, args.text, args.delay, args.predictor, args.checkpoint, mode=args.mode)
                    print(f"\nhello-dsm TUI 場面{args.scene}: {SCENES[args.scene - 1][1]}")
                print("\n".join(lines))
        except EOFError:
            return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
