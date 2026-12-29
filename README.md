# hello-dsm

libkuraji の点字変換を正解として、日本語テキストが1文字ずつ入ってくる間に点字セルを少し遅れて1セルずつ出す小さい Delayed Streams Modeling（DSM）の教材実装です。

本プロジェクトは BSD 3-Clause License で公開できます。正解データ生成に [libkuraji](https://github.com/nishimotz/libkuraji)（BSD 3-Clause）と、libkuraji が実行時に取得する [libkuraji-jtalk-dic](https://github.com/nishimotz/libkuraji-jtalk-dic)（BSD 3-Clause）を利用します。第三者ライセンスの扱いは [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)、ライセンス全文は [LICENSE](LICENSE) を参照してください。

2026-12-28 版。libkuraji診断から学習・評価・デモ・TUI場面6までを一巡させた記録を含みます。学習済みモデルは LLM ではありません。

**逆点訳（6点入力→日本語文）のタスク**を本線として追加しています。出力を「読み（カタカナ）」にする版（`src/hello_dsm/reverse.py`, `docs/reverse_eval_table.md`）と、「漢字仮名交じり文」（原文そのもの）にする版（`src/hello_dsm/reverse_kanji.py`, `docs/reverse_kanji_eval_table.md`）の両方があります。2時間勉強会用の教材は `docs/workshop.md`（冒頭に libkuraji のポジションマッピング inpos / outpos の説明を置いています）、コピペで試せる6点入力の入出力サンプルは `docs/samples.md` です。

さらに、**しりとり対話タスク**（点字の語を入力すると、しりとりの返答語を返し、その返答語を次の入力につなげられる）を追加しています（`src/hello_dsm/shiritori.py`, `docs/shiritori.md`, `docs/shiritori_eval_table.md`）。

## 何が実装されていて、何が骨格・代替物か

| 項目 | 状態 | 実体 |
|---|---|---|
| libkuraji 診断 | 実装・実測済み | `scripts/diagnose_libkuraji.py` → `docs/libkuraji_diagnosis.md`（`results/libkuraji_diagnosis.json` は実行時生成） |
| 位置対応表の表示 | 実装済み | `scripts/show_positions.py`（1文の cells / inpos / outpos を表示） |
| 学習前の遅延・書き換え表 | 実装・実測済み | `scripts/measure_baseline.py` → `docs/baseline_table.md`（`results/baseline_table.json` は実行時生成） |
| コーパス | 実装済み | 手書きのAI生成文 711 文（`src/hello_dsm/corpus.py`）＋テンプレート生成 10000 文（`src/hello_dsm/corpus_templates.py`）。スクレイピングなし |
| 中間ファイルと学習データ | 実装・生成済み | `scripts/build_dataset.py` → `data/intermediate.json`（原文・セル列・inpos・outpos）と `data/delay_{0,1,2,4,8}/{train,valid,test}.json` |
| 小さい DSM Transformer | 実装・学習済み | `src/hello_dsm/model.py`、`scripts/train.py`、`scripts/verify_checkpoints.py` |
| チェックポイント保存・再読み込み | 実装・確認済み | `checkpoints/delay_{d}/model.pt`, `config.json`, `vocab.json`, `history.json`, `train_log.json` |
| 評価（遅延ごと・自己回帰） | 実装・実測済み | `scripts/evaluate.py` → `docs/eval_table.md`（`results/eval_summary.json`・`results/eval/delay_*.json` は実行時生成） |
| CLI デモ | 実装済み | `scripts/demo.py`（baseline / model、tickごとの入力・出力・差分表示） |
| 逆点訳（6点入力→読み）データ | 実装・生成済み | `scripts/build_reverse_dataset.py` → `data/reverse/intermediate.json` と `data/reverse/delay_{0,1,2,4,8}/{train,valid,test}.json`。入力62、出力94語彙 |
| 逆点訳モデル | 実装・学習済み | 順方向と同じ `DSMTransformer` を `scripts/train.py --data-dir data/reverse --out-dir checkpoints_reverse` で学習 |
| 逆点訳評価（読み） | 実装・実測済み | `scripts/evaluate_reverse.py` → `docs/reverse_eval_table.md`（`results/reverse_eval_summary.json` は実行時生成） |
| 逆点訳（6点入力→漢字仮名交じり文）データ | 実装・生成済み | `scripts/build_reverse_kanji_dataset.py` → `data/reverse_kanji/`。入力62、出力853語彙 |
| 逆点訳モデル（漢字仮名交じり文） | 実装・学習済み | `scripts/train.py --data-dir data/reverse_kanji --out-dir checkpoints_reverse_kanji`。出力語彙853 |
| 逆点訳評価（漢字仮名交じり文） | 実装・実測済み | `scripts/evaluate_reverse_kanji.py` → `docs/reverse_kanji_eval_table.md`（`results/reverse_kanji_eval_summary.json` は実行時生成） |
| TUI 場面1〜6、`--plain`、`--selftest` | 実装済み | `scripts/tui.py`（依存なしの簡易テキストTUI。場面5=逆点訳、場面6=しりとり対話） |
| 2時間勉強会教材 | 実装済み | `docs/workshop.md`（進行案、説明要点、演習、FAQ） |
| 6点入力の入出力サンプル | 実装済み | `docs/samples.md`（コピペ可のセル列→読み、`scripts/demo.py --task reverse --cells "..."`） |
| 対話デモ（6点入力→漢字仮名交じり文） | 実装済み | `scripts/interactive_demo.py`（1行ごとEnterで途中確定、`end`で文末確定） |
| しりとり対話タスク | 実装・学習済み | `src/hello_dsm/shiritori.py`（語彙751語、`src/hello_dsm/shiritori_lexicon.txt`）、`scripts/build_shiritori_dataset.py` → `data/shiritori/`、`scripts/train.py --data-dir data/shiritori --out-dir checkpoints_shiritori` |
| しりとり対話の評価 | 実装・実測済み | `scripts/evaluate_shiritori.py` → `docs/shiritori_eval_table.md`（`results/shiritori_eval_summary.json` は実行時生成） |
| しりとり対話デモ | 実装済み | `scripts/shiritori_demo.py`（入力語→モデルの返答語→次のターンへ連鎖、`auto N`、`check`） |
| TUI 場面6 | 実装済み | `scripts/tui.py --plain --scene 6 [--predictor baseline|model]` |
| 既存LLMの LoRA 比較 | 未着手（後段） | 比較実験として後段に置く。実装していない |
| 予測器の区別表示 | 実装済み | 場面4のヘッダと注記に「libkuraji部分変換＋遅延表示（学習前ベースライン）」「学習済みDSM Transformer」、場面5に「遅延付き正解参照（学習なし）」「学習済み逆点訳DSM Transformer」を明示。n-gram は実装していない |

## ライセンスと公開時の注意

- 本リポジトリのコードと文書は BSD 3-Clause License（`LICENSE`）で公開できます。
- 正解データ生成に使う libkuraji（BSD 3-Clause）と、libkuraji が実行時に取得する libkuraji-jtalk-dic（BSD 3-Clause）の第三者ライセンスは `THIRD_PARTY_NOTICES.md` に記載しています。ソースコードの同梱はなく、いずれも依存パッケージまたは実行時ダウンロードとして利用します。
- 生成物（アーティファクト）は `.gitignore` で除外しており、公開リポジトリには含めません。
  - `data/`（中間ファイル・学習データ）、`checkpoints*/`（`checkpoints/`・`checkpoints_reverse/`・`checkpoints_reverse_kanji/`・`checkpoints_reverse_kanji_long/`・`checkpoints_shiritori/`、モデル重み `*.pt`）
  - `results/`（`results/*.json` の要約7ファイル計約19KBと、`results/eval/delay_*.json` の生評価ダンプ5ファイル計約4.4MB）
  - リポジトリに含める実測の記録は `docs/*_table.md`・`docs/training_log.md`・`docs/libkuraji_diagnosis.md` で、`results/` は各スクリプトが実行時に生成します。
  - 再生成は README の実行手順（手順1〜11）で行えます。モデル重みを公開する場合は別途、配布物としてのライセンスとサイズ（1遅延あたり約19MB、5遅延で約95MB）を確認してください。
- コーパスはスクレイピングではなく、このプロジェクト用に生成した文（手書き711文＋テンプレート生成10000文）です。しりとり語彙（`src/hello_dsm/shiritori_lexicon.txt`, 751語）は、libkuraji が使う JTalk 拡張辞書（BSD 3-Clause、`THIRD_PARTY_NOTICES.md` 参照）で名詞・カタカナ読みを確認して選定した語を同梱しています（辞書本体は含めません）。

## 環境と版（実測）

- Python 3.13.8（`.venv` は Python 3.13）
- macOS 27.3.1 arm64（Apple M1 Max、MPS 利用可）
- torch 2.16.0、numpy 2.5.5
- libkuraji 配布版 1.0.2（git describe `v1.0.2-11-g941d017`, HEAD `941d01707a01a2c23e6c6743974f9f0913d47baa`）
- JTalk 拡張辞書タグ v1.2.1（libkuraji が初回実行時に自動ダウンロードしてキャッシュ）
- 環境変数 `LIBKURAJI_INTEGRATION=1` が必要（未設定だと `RuntimeError`）

### セットアップ

```console
cd hello-dsm
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python torch numpy pytest
uv pip install --python .venv/bin/python 'libkuraji[integration]'
export LIBKURAJI_INTEGRATION=1
```

## 実行手順

```console
export LIBKURAJI_INTEGRATION=1

# 1. libkuraji 診断（docs/libkuraji_diagnosis.md を生成）
.venv/bin/python scripts/diagnose_libkuraji.py

# 1b. 位置対応表 inpos / outpos を1文で表示
.venv/bin/python scripts/show_positions.py "私は点字を読みます。"

# 2. 学習前の遅延・書き換え表（test split 1072文、docs/baseline_table.md）
.venv/bin/python scripts/measure_baseline.py

# 3. コーパスから中間ファイルと学習データを作る（乱数種 20261228 固定）
.venv/bin/python scripts/build_dataset.py

# 4. 遅延ごとに学習（MPS。CPU では --device cpu）
for d in 0 1 2 4 8; do
  .venv/bin/python scripts/train.py --delay $d --epochs 25 --batch-size 64
done

# 4b. チェックポイントの再読み込み確認と学習記録の生成（docs/training_log.md）
.venv/bin/python scripts/verify_checkpoints.py

# 5. 評価と学習前比較（docs/eval_table.md）
.venv/bin/python scripts/evaluate.py --device mps

# 6. デモ（tickごとの入力・出力・差分）
.venv/bin/python scripts/demo.py "私は点字を読みます。" --delay 2 --predictor baseline
.venv/bin/python scripts/demo.py "私は点字を読みます。" --delay 2 --predictor model
# 逆点訳デモ
.venv/bin/python scripts/demo.py "東京タワーは高い。" --delay 1 --task reverse --predictor reference
.venv/bin/python scripts/demo.py "東京タワーは高い。" --delay 1 --task reverse --predictor model

# 7. TUI 場面1〜6
.venv/bin/python scripts/tui.py --selftest
.venv/bin/python scripts/tui.py --plain --scene 4 --predictor baseline --delay 2
.venv/bin/python scripts/tui.py --plain --scene 4 --predictor model --delay 2
.venv/bin/python scripts/tui.py --plain --scene 5 --predictor baseline --delay 1

# 8. 逆点訳（6点入力→読み）の一巡
.venv/bin/python scripts/build_reverse_dataset.py
for d in 0 1 2 4 8; do
  .venv/bin/python scripts/train.py --data-dir data/reverse --out-dir checkpoints_reverse --delay $d --epochs 15 --batch-size 64
done
.venv/bin/python scripts/evaluate_reverse.py --device mps

# 9. 逆点訳（6点入力→漢字仮名交じり文）の一巡
.venv/bin/python scripts/build_reverse_kanji_dataset.py
for d in 0 1 2 4 8; do
  .venv/bin/python scripts/train.py --data-dir data/reverse_kanji --out-dir checkpoints_reverse_kanji --delay $d --epochs 15 --batch-size 64
done
.venv/bin/python scripts/evaluate_reverse_kanji.py --device mps

# 9b. 対話デモ用の長めのチェックポイント（60 epoch）
.venv/bin/python scripts/train.py --data-dir data/reverse_kanji --out-dir checkpoints_reverse_kanji_long --delay 2 --epochs 60 --batch-size 64

# 10. 対話デモ（6点入力→漢字仮名交じり文）
.venv/bin/python scripts/interactive_demo.py --delay 2

# 11. しりとり対話（データ生成・学習・評価・対話デモ）
.venv/bin/python scripts/build_shiritori_dataset.py
for d in 0 1 2 4 8; do
  .venv/bin/python scripts/train.py --data-dir data/shiritori --out-dir checkpoints_shiritori --delay $d --epochs 15 --batch-size 64
done
.venv/bin/python scripts/evaluate_shiritori.py --device mps
.venv/bin/python scripts/shiritori_demo.py --delay 2
.venv/bin/python scripts/tui.py --plain --scene 6 --predictor baseline --delay 2
.venv/bin/python scripts/tui.py --plain --scene 6 --predictor model --delay 2

# テスト
.venv/bin/python -m pytest -q
```

## 結果（実測の要約）

公開用のライセンスと第三者ライセンスは `LICENSE` と `THIRD_PARTY_NOTICES.md` を参照。データ・チェックポイント・`results/` は `.gitignore` で除外しており、スクリプトで再生成できる。

数字の詳細と定義は `docs/baseline_table.md`、`docs/eval_table.md`、`docs/training_log.md`、`docs/libkuraji_diagnosis.md` を参照。すべて test split 1072 文、上記環境で実測。

- libkuraji 診断: 全 10711 文で `inpos` は単調非減少、`len(cells)==len(inpos)`、`len(text)==len(outpos)`。空白セルは全 332355 セル中 49242 個。点字セル文字種は空白を除き 57 種。空文字列は `IndexError`。
- 学習前ベースライン（libkuraji 部分変換＋遅延表示）: d=0 で平均書き換えイベント 0.229、取り消し不能完全一致率 0.8517、平均確定遅れ 14.012 tick。d=1 で 0.041 / 0.9590 / 15.012。d=2,4,8 はこのコーパスでは書き換え 0、完全一致率 1.0000、確定遅れ 16.012 / 18.012 / 22.012。
- 学習済みDSM（各遅延を個別に学習、自己回帰生成）: 完了率は d=0 0.8302、d=1 0.8181、d=2 0.8218、d=4 0.8293、d=8 0.8759。平均編集距離 2.012〜2.501。確定文数 877〜939。平均確定遅れ 14.308〜22.165 tick。完全一致時コスト 37.190〜45.005。
- 学習時間: 1遅延あたり約 156〜178 秒（MPS、25 epoch、batch 64）。最良 valid loss は d=0 0.1446 から d=8 0.1184。
- 比較の結論（事実）: この規模・このコーパスでは、学習済みDSMは libkuraji 部分変換ベースラインの完了率・編集距離・確定遅れに勝てていない。モデルは生成したセルを後から書き換えないため書き換え回数は構造上 0、ベースラインは d=0,1 で小さな書き換えが起きる。差の要因はモデル容量・学習量・コーパスのテンプレート性を含むため、因果は未確認。

## 逆点訳（6点入力→読み）の結果（実測）

test split 1072文、入力=点字セル1つ/tick、出力=読み1文字/tick、小さいTransformer、15 epoch。詳細は `docs/reverse_eval_table.md`。

| 遅延 d(セル) | 完了率 | 平均編集距離 | 平均確定遅れ(tick) | 完全一致時コスト |
|---:|---:|---:|---:|---:|
| 0 | 0.8507 | 0.235 | 0 | 36.522 |
| 1 | 0.9599 | 0.102 | 1 | 33.411 |
| 2 | 0.9338 | 0.410 | 2 | 35.417 |
| 4 | 0.8974 | 1.354 | 4 | 39.086 |
| 8 | 0.8190 | 2.327 | 8 | 47.636 |

- この条件では d=1 が最良。確定遅れはほぼ d と一致し、遅延と精度・応答速度のトレードオフが表に出る。
- 入力セル列の語彙は62（特殊トークン込み）、出力読みの語彙は94。読み→点字はコーパス上で1:1。
- モデルの書き換え回数は構造上0（生成済みトークンを消さない）。
- 6点入力からの文字確定の難しさは `docs/workshop.md` の「6点入力からの文字確定はなぜ難しいか（実測）」を参照（セルグループだけでは25.0%が曖昧、次の1セルで5.1%、2セルで1.7%）。

## 逆点訳（6点入力→漢字仮名交じり文）の結果（実測）

test split 1072文、入力=点字セル1つ/tick、出力=漢字仮名交じり文1文字/tick、小さいTransformer、15 epoch。詳細は `docs/reverse_kanji_eval_table.md`。

| 遅延 d(セル) | 完了率 | 平均編集距離 | 平均確定遅れ(tick) | 完全一致時コスト |
|---:|---:|---:|---:|---:|
| 0 | 0.7425 | 0.990 | 0 | 41.844 |
| 1 | 0.9291 | 0.579 | 1 | 34.518 |
| 2 | 0.9310 | 0.688 | 2 | 35.523 |
| 4 | 0.8965 | 1.035 | 4 | 39.096 |
| 8 | 0.8172 | 1.495 | 8 | 47.787 |

- 出力が漢字仮名交じり文（原文そのもの）でも学習・評価できる。完了率は d=2 で 0.931、d=1 でも 0.929。
- 読み版（d=1 で 0.960）より少し低い。同じ点字グループから漢字を選ぶ曖昧さ（点字グループだけでは test の55.1%が複数候補）を文脈で解く必要があるため。
- 出力語彙は train の文字853（特殊込み）。読み版の94より大きい。
- ただし点字→原文は本質的に一意でない（`は`/`わ`、`学生は…` と `がくせいは…` が同じ点字列になるなど）。評価は「元の文を正解とする」条件での完了率であり、別の正しい表記を出力しても不正解になる。

## しりとり対話タスクの結果（実測）

6点入力の語（例: リンゴ）を点字セル列で読み、しりとりの返答語（例: ゴリラ）を返すタスク。test 75語、15 epoch、小さいTransformer。詳細は `docs/shiritori.md` と `docs/shiritori_eval_table.md`。

| 遅延 d(セル) | 有効返答率 | 正準一致率 | 最短候補への編集距離 |
|---:|---:|---:|---:|
| 0 | 0.4000 | 0.0400 | 0.973 |
| 1 | 0.9067 | 0.0400 | 0.213 |
| 2 | 0.9333 | 0.0533 | 0.160 |
| 4 | 0.9467 | 0.0000 | 0.160 |
| 8 | 0.8400 | 0.0400 | 0.360 |

- しりとり語彙は751語（末尾が「ン」「ー」の語を除き、全語に返答候補がある）。候補ペアは10,735。
- d=2〜4 で有効返答率 0.93〜0.95。モデルは語彙の正準返答（最短）とは違う候補を選ぶことが多いが、しりとりとしては有効な返答を返す。
- d=0 は 0.40 と低い。入力語の最終セルが届く前に返答を始めるため、末尾モーラが決まらない。
- 学習時間は1遅延あたり 46〜54 秒（MPS、15 epoch、batch 64）。

## 未確認点・注意

- TUI 場面1〜6はこのリポジトリ内の `src/hello_dsm/tui.py` に実装している。
- 評価は test split 1072 文中、テンプレート生成文 60 文を含む。テンプレート文は元の手書きコーパスより規則的なので、完了率はコーパス構成に依存する。
- モデルの入力語彙は train split の文字のみから作ったため、test split に未知文字（32 文字、1.8%）がある。UNK の扱いは単純に単一 UNK トークンで、文字種ごとの区別はない。
- しりとり対話の「対話」は、1ターンが「入力語→返答語」の連鎖であり、モデルが履歴全体を保持する対話ではない。各ターンは独立に1語を入力して1語を返す（返答語を次の入力につなげるのはデモの側）。
- しりとりモデルの「正準一致率」は低いが、これは語彙の最短返答と完全一致するかを見ているだけで、しりとりとして有効な別の候補を返していれば成功。有効返答率で見る。
- しりとり語彙は同梱の751語に限定しており、語彙に無い語は返答できない（学習データに無い語は出ない）。
- モデルの「書き換え可能表示」は生成済みセルの接頭辞であり、モデルはセルを削除・変更しない。したがってモデルの書き換え回数は 0 が構造的に固定で、ベースラインとの比較で書き換え量を測る設計としては不完全（両者で書き換えの意味が揃っていない）。
- 学習済みDSMの自己回帰評価は入力全文を各tickの入力として与える（入力は文字ごとに前から見える）。未来の入力文字をモデルが直接参照するわけではないが、tick t の入力トークンは元テキスト t 文字目であり、遅延の定義はデータ配置（出力tick）だけで入れている。
- 学習は 5 遅延を別々のモデルとして学習した。1モデルで遅延を切り替える実装ではない。
- GPU/Colab での学習時間、CPU のみでの学習時間は未計測。MPS（Apple M1 Max）のみ実測。
- スクレイピングは行っていない。コーパスはこのプロジェクト用に生成した文とテンプレート組み合わせで、利用条件の記録対象はない。
