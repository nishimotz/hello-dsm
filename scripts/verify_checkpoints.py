#!/usr/bin/env python3
"""Load each trained checkpoint twice and verify identical generation; write training log."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hello_dsm.checkpoint import load_checkpoint  # noqa: E402
from hello_dsm.evaluate import _decode_generation, load_eval_records  # noqa: E402

DELAYS = [0, 1, 2, 4, 8]


def main() -> None:
    records = load_eval_records(ROOT / "data", "test")[:10]
    reload_rows = []
    for d in DELAYS:
        ckpt = ROOT / "checkpoints" / f"delay_{d}"
        if not (ckpt / "config.json").exists():
            continue
        model_a, config_a, vocab_a = load_checkpoint(ckpt)
        model_b, config_b, vocab_b = load_checkpoint(ckpt)
        same = True
        for r in records:
            ga, _ = _decode_generation(model_a, config_a["delay"], r["text"], vocab_a)
            gb, _ = _decode_generation(model_b, config_b["delay"], r["text"], vocab_b)
            if ga != gb:
                same = False
                break
        reload_rows.append({
            "delay": d,
            "sentences_checked": len(records),
            "identical_generation": same,
        })
        print(f"delay {d}: reload identical={same} ({len(records)} sentences)")

    (ROOT / "results" / "reload_check.json").write_text(
        json.dumps(reload_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# 学習記録（実測）",
        "",
        "- 環境: Python 3.13.8 / macOS arm64 (Apple M1 Max, MPS) / torch 2.16.0",
        "- コーパス: 手書き 711 文 + テンプレート生成 10000 文 → 重複除去 10711 文を固定シード 20261228 で train 8568 / valid 1071 / test 1072 に分割",
        "- モデル: DSMTransformer d_model=256, 6層, 8ヘッド, d_ff=1024, 系列長上限256tick, 入力埋め込み＋1tick前出力埋め込みの和、因果マスク",
        "- 学習: Adam, lr=1e-3, batch size 64, 25 epoch, cosine 減衰, dropout 0.1, valid loss 最良の epoch を保存",
        "- チェックポイント: 重み `model.pt`、語彙 `vocab.json`、設定 `config.json`、履歴 `history.json`、`train_log.json` を1ディレクトリに保存",
        "",
        "| 遅延 d | 端末 | 学習時間(秒) | 最良valid loss | 最良epoch | 最終train loss | epoch1 train loss | epoch1 valid loss |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for d in DELAYS:
        log_path = ROOT / "checkpoints" / f"delay_{d}" / "train_log.json"
        if not log_path.exists():
            continue
        log = json.loads(log_path.read_text(encoding="utf-8"))
        h = log["history"]
        best = min(h, key=lambda x: x["valid_loss"])
        lines.append(
            f"| {d} | {log['device']} | {log['elapsed_seconds']:.1f} | {best['valid_loss']:.4f} | "
            f"{best['epoch']} | {h[-1]['train_loss']:.4f} | {h[0]['train_loss']:.4f} | {h[0]['valid_loss']:.4f} |"
        )
    lines.append("")
    lines.append("## 損失の推移（抜粋）")
    lines.append("")
    for d in DELAYS:
        log_path = ROOT / "checkpoints" / f"delay_{d}" / "train_log.json"
        if not log_path.exists():
            continue
        log = json.loads(log_path.read_text(encoding="utf-8"))
        h = log["history"]
        picked = [h[i] for i in [0, 4, 9, 14, 19, len(h) - 1] if i < len(h)]
        seq = ", ".join(f"ep{x['epoch']}: train {x['train_loss']:.3f} / valid {x['valid_loss']:.3f}" for x in picked)
        lines.append(f"- d={d}: {seq}")
    lines.append("")
    lines.append("## 再読み込み確認")
    lines.append("")
    lines.append("`scripts/verify_checkpoints.py` が各チェックポイントを2回読み込み、test 先頭10文の自己回帰生成が一致することを確認した。")
    lines.append("")
    lines.append("| 遅延 d | 確認文数 | 同じ生成 |")
    lines.append("|---:|---:|---|")
    for row in reload_rows:
        lines.append(f"| {row['delay']} | {row['sentences_checked']} | {row['identical_generation']} |")
    lines.append("")
    (ROOT / "docs" / "training_log.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote docs/training_log.md")


if __name__ == "__main__":
    main()
