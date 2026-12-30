# hello-dsm

日本語の6点点字のセル列と漢字仮名交じり文を同じ時間軸（tick）に並べ、小さいTransformerで「何tick待てば出し始めてよいか」を測るDelayed Streams Modeling（DSM）の教材実験です。音声を外し、音声対話の割り込みや音切れを、まずテキストで測れる形にしました。

点字セルは離散的で数えやすく、正解データを点字変換ライブラリ[libkuraji](https://github.com/nishimotz/libkuraji)で作れます。入力が1つずつ届く間に少し遅れて出力を1つずつ出し、遅れを大きくすると判断材料が増える代わりに応答が遅くなる関係を測ります。学習済みモデルはLLMではありません。正解データはlibkurajiと、その実行時に取得するJTalk辞書で作ります。

## 4つのタスク

| タスク | 入力 | 出力 | 何を見るか |
| --- | --- | --- | --- |
| 点訳 | 漢字仮名交じり文 | 点字セル列 | 入力1文字に対して複数セルを出し、先読みできない難しさ |
| 逆点訳 | 6点点字セル列 | 読み、または漢字仮名交じり文 | 次のセルを待つと文字が決まる様子 |
| しりとり | 点字の語 | しりとりの返答語 | 末尾のセルとEOSを待たずに返答を始める難しさ |
| 百人一首 | 上の句の点字セル列 | 下の句の漢字仮名交じり文 | 出力開始を遅らせるほど候補が絞れること |

遅延の基準はタスクごとに違います。

- **点訳**: 入力文字に対応するセル群の位置を基準に、出力セルを遅らせます（セル j の最早tick = inpos[j] + d）。
- **逆点訳（読み・漢字仮名交じり文）**: 出力文字に対応するセル群が終わったtickを基準に、出力文字を遅らせます（読み版は読み文字、漢字版は原文文字のセル群）。
- **しりとり**: 入力語の最終セルtickを基準に、返答1文字目の最早tickを決めます（最終セルtick + d）。遅延0では入力語の末尾EOSを見る前に返答を始めます。
- **百人一首**: 開始遅延 s は下の句1文字目を出す絶対tickで、ほかのタスクの遅延 d とは定義が違います。

正確な定義は[docs/streams.md](docs/streams.md)、[docs/shiritori.md](docs/shiritori.md)、[docs/hyakunin.md](docs/hyakunin.md)にあります。ここでは誤読を避けるための要約にとどめます。

本線は逆点訳です。6点入力を1セルずつ受け取り、遅延を置いて読みや漢字仮名交じり文を出します。

たとえば、次の点字セル列を入力します。

```text
⠄⠕⠳⠄ ⠟⠴⠐⠳⠔ ⠜⠷⠵⠹⠲
```

読みは「ワタシワ テンジヲ ヨミマス。」です。原文は「私は点字を読みます。」です。ほかの入出力例は[docs/samples.md](docs/samples.md)にあります。

## 分かったこと

各タスクを同じ小さいTransformerで学習し、遅延を変えて測りました。逆点訳・点訳はtest split 1072文、しりとりはtestの75語、百人一首は100首すべてです。逆点訳と点訳の指標は完了率（出力が正解と完全に一致した文の割合）、しりとりの指標は有効返答率（語彙にあり、入力語の末尾の音で始まる返答の割合）です。

結果を読むときの注意:

- test split 1072文のうち999文（93.2%）はテンプレート生成文です。完了率はコーパスの構成に依存します。
- 点字から元の表記は一意ではありません。「は」と「わ」のように同じ点字列になる表記があり、別の正しい表記でも不一致になります。
- 百人一首は同じ100首で学習と評価をしています（閉じた世界の想起であり、汎化評価ではありません）。
- PAD tick強制は正解の出力配置を使う診断用で、実運用の生成方式ではありません。

### しりとり（点字の語 → 返答語、test 75語）

- 有効返答率は遅延0で0.400（30/75語）、遅延2で0.933（70/75語）、遅延4で0.947（71/75語）。遅延2と4の差は1語だけで、順位として強く読みません。
- 遅延0は入力語の最終セルと同じtickが返答1文字目の最早tickなので、入力語の終わりを示すEOSを見る前に返答を始めます。75語中45語が「インド→ール」のような無効な返答になりました。
- しりとりの「対話」は1ターン=入力語→返答語の連鎖で、モデルは会話履歴を保持しません。

### 逆点訳（6点セル列 → 読み / 漢字仮名交じり文、test 1072文）

- 読みは遅延1で完了率0.9599（1029/1072文）、遅延8で0.8190（878/1072文）。
- 漢字仮名交じり文は遅延1で0.9291（996/1072文）、遅延2で0.9310（998/1072文）。差は2文なので、どちらが最良とは言い切りません。
- 6点入力の読み文字は、そのセルグループだけでは25.0%が複数候補になり、次の1セルを待つと5.1%まで下がります。遅延1〜2が良いのはこのためです。

### 点訳（漢字仮名交じり文 → 点字セル列、test 1072文）

- この規模とコーパスでは、学習済みモデルがlibkurajiの部分変換ベースラインに勝てませんでした。

### 百人一首（上の句の点字セル列 → 下の句、100首）

- 候補が1首に絞れる位置（決まり字）の平均は1.95セルで、セルを読むにつれて候補は単調に減ります。
- 完全一致率は開始遅延 s=0 で0.31、s=1 で0.72、s=2 で0.88、s=4 で0.96、s=8 で1.00（モデル、epoch 200、100首）。
- 学習なしの接頭辞参照ベースラインも同じ s で0.27〜1.00です。100首の閉じた世界の想起であり、汎化評価ではありません。

### PADと学習量の切り分け（逆点訳・読み）

遅延8で完了率が下がる理由を切り分けるため、PAD損失とepochを変えて学習し直しました。

- PAD損失の条件を3つ（PADすべて含める / バッチ末尾PADだけ外す / すべてのPADを外す）変えても、遅延8は回復しませんでした（test 1072文、条件Aが0.819、バッチ末尾だけ外すと0.799）。
- すべてのPADを損失から外すと、生成時にPADを出さず文字を重複して崩壊しました（完了率ほぼ0）。
- 正解配置でPADのtickだけを強制する診断用の生成にすると、そのモデルは遅延8で0.8368まで回復し、条件Aと同水準になりました。PADは出力タイミングを担うトークンです。
- epochを15から30、60へ増やしても遅延8は回復せず、遅延1は伸びました（遅延1: 0.958→0.975、遅延8: 0.819→0.812）。
- 位置合わせ、注意の距離、汎化の問題が残ります。

数字の定義と全結果は、各評価表にあります。

- [点訳の評価](docs/eval_table.md)
- [逆点訳（読み）の評価](docs/reverse_eval_table.md)
- [逆点訳（漢字仮名交じり文）の評価](docs/reverse_kanji_eval_table.md)
- [しりとりの評価](docs/shiritori_eval_table.md)
- [百人一首の評価](docs/hyakunin_eval_table.md)
- [百人一首の候補数測定（学習前）](docs/hyakunin_prefix_table.md)
- [逆点訳のPAD損失比較実験](docs/pad_loss_ablation.md)
- [逆点訳のPAD tick強制とepoch増加の比較](docs/pad_forced_epoch_ablation.md)

## まず試す

Python 3.13と[uv](https://docs.astral.sh/uv/)を使います。実測環境はmacOS 27.3.1 arm64、Apple M1 Max、torch 2.16.0、numpy 2.5.5、libkuraji 1.0.2です。

```sh
cd hello-dsm
uv sync                       # 初回は依存関係を取得する（Python 3.13、.python-version で固定）
export LIBKURAJI_INTEGRATION=1
```

`LIBKURAJI_INTEGRATION=1` がないと libkuraji の JTalk 辞書統合が無効になり、点字変換に失敗します。

学習なしで実行できるコマンドです。

```sh
uv run python scripts/tui.py --selftest
uv run python scripts/demo.py "私は点字を読みます。" --delay 2 --predictor baseline
uv run python scripts/demo.py "東京タワーは高い。" --delay 1 --task reverse --predictor reference
uv run python scripts/hyakunin_demo.py --delay 2 --predictor baseline --poem 1
```

- `tui.py --selftest` はTUI場面1〜7の自己テストです（チェックポイント不要）。
- `demo.py ... --predictor baseline` は点訳（libkurajiの部分変換＋遅延表示）のtickごとの入力と出力を表示します。
- `demo.py ... --task reverse --predictor reference` は逆点訳（遅延付き正解参照）の表示です。
- `hyakunin_demo.py ... --predictor baseline` は百人一首（接頭辞参照ベースライン）のtickごとの入力セル・残り候補数・出力を表示します。

モデルを使うデモは、データ生成と学習の後に実行します。チェックポイントはリポジトリに含まれていません。

## 学習と評価

逆点訳（読み）を一巡させる手順です。

```sh
export LIBKURAJI_INTEGRATION=1
uv run python scripts/build_reverse_dataset.py
for d in 0 1 2 4 8; do
  uv run python scripts/train.py \
    --data-dir data/reverse \
    --out-dir checkpoints_reverse \
    --delay $d --epochs 15 --batch-size 64
done
uv run python scripts/evaluate_reverse.py --device mps
uv run python scripts/demo.py "東京タワーは高い。" --delay 1 --task reverse --predictor model
```

CPUで学習する場合は、`scripts/train.py`に`--device cpu`を付けます。評価も`--device cpu`に変えてください。

### Windowsで実行する場合の補足

Windows 11、Python 3.13（uv導入）、torch 2.16.0+cpu、numpy 2.6.0、libkuraji 1.0.2で、学習前のコマンド、データ生成、1 epochの学習、評価、pytest 37件が動くことを確認しています。注意点は次の3つです。

- **コンソールの文字化け・エラー**: 既定のcp932では点字セルを出力できず、`demo.py`や`show_positions.py`が`UnicodeEncodeError`で止まります。PowerShellで先に`$env:PYTHONUTF8 = "1"`を設定するか、`chcp 65001`でUTF-8にしてください。同じように環境変数の設定は`export`ではなく`$env:LIBKURAJI_INTEGRATION = "1"`と書きます。
- **評価スクリプトの`--device`**: `evaluate_reverse.py`、`evaluate_reverse_kanji.py`、`evaluate_shiritori.py`、`evaluate_hyakunin.py`、`run_pad_loss_ablation.py`、`run_pad_forced_epoch_ablation.py`の既定は`mps`（macOS向け）で、Windowsでは`RuntimeError: Storage device not recognized: mps`になります。`--device cpu`を付けてください。下の全手順で`--device mps`を書いている箇所も`--device cpu`に読み替えます。
- **`results/`ディレクトリ**: リポジトリには含まれない（`.gitignore`対象）ため、初回は`New-Item -ItemType Directory results`（macOS/Linuxは`mkdir results`）で作ってください。`diagnose_libkuraji.py`や`measure_baseline.py`が無いと`FileNotFoundError`になります。

この環境（CPU 10スレッド）では学習が遅く、逆点訳の1 epochに約100秒かかります。READMEの全手順（15〜200 epoch × 遅延の数）をCPUで回すと数時間以上になるため、まずは`--delay 1`や少ないepochで試してください。

### 全手順（点訳・逆点訳・しりとり・百人一首）

```sh
export LIBKURAJI_INTEGRATION=1

# 1. libkuraji 診断（docs/libkuraji_diagnosis.md と results/libkuraji_diagnosis.json を生成）
uv run python scripts/diagnose_libkuraji.py
uv run python scripts/show_positions.py "私は点字を読みます。"

# 2. 学習前の遅延・書き換え表（docs/baseline_table.md）
uv run python scripts/measure_baseline.py

# 3. 点訳のデータ生成・学習・再読み込み確認・評価
uv run python scripts/build_dataset.py
for d in 0 1 2 4 8; do
  uv run python scripts/train.py --delay $d --epochs 25 --batch-size 64
done
uv run python scripts/verify_checkpoints.py
uv run python scripts/evaluate.py --device mps

# 4. 逆点訳（読み）のデータ生成・学習・評価
uv run python scripts/build_reverse_dataset.py
for d in 0 1 2 4 8; do
  uv run python scripts/train.py --data-dir data/reverse --out-dir checkpoints_reverse --delay $d --epochs 15 --batch-size 64
done
uv run python scripts/evaluate_reverse.py --device mps

# 5. 逆点訳（漢字仮名交じり文）のデータ生成・学習・評価
uv run python scripts/build_reverse_kanji_dataset.py
for d in 0 1 2 4 8; do
  uv run python scripts/train.py --data-dir data/reverse_kanji --out-dir checkpoints_reverse_kanji --delay $d --epochs 15 --batch-size 64
done
uv run python scripts/evaluate_reverse_kanji.py --device mps

# 5b. 対話デモ用の長めのチェックポイント（60 epoch）
uv run python scripts/train.py --data-dir data/reverse_kanji --out-dir checkpoints_reverse_kanji_long --delay 2 --epochs 60 --batch-size 64

# 6. しりとり対話のデータ生成・学習・評価
uv run python scripts/build_shiritori_dataset.py
for d in 0 1 2 4 8; do
  uv run python scripts/train.py --data-dir data/shiritori --out-dir checkpoints_shiritori --delay $d --epochs 15 --batch-size 64
done
uv run python scripts/evaluate_shiritori.py --device mps

# 6b. 百人一首のデータ生成・候補数測定・学習・評価
uv run python scripts/build_hyakunin_dataset.py
uv run python scripts/measure_hyakunin_prefix.py
for s in 0 1 2 4 8 12 16; do
  uv run python scripts/train.py --delay $s --delay-prefix start \
    --data-dir data/hyakunin --out-dir checkpoints_hyakunin \
    --epochs 200 --batch-size 32 --seed 20261229
done
uv run python scripts/evaluate_hyakunin.py --device mps

# 7. デモとTUI（場面1〜7）
uv run python scripts/demo.py "私は点字を読みます。" --delay 2 --predictor model
uv run python scripts/demo.py "東京タワーは高い。" --delay 1 --task reverse --predictor model
uv run python scripts/demo.py "東京タワーは高い。" --delay 1 --task reverse_kanji --predictor model
uv run python scripts/tui.py --selftest
uv run python scripts/tui.py --plain --scene 4 --predictor baseline --delay 2
uv run python scripts/tui.py --plain --scene 5 --predictor baseline --delay 1
uv run python scripts/tui.py --plain --scene 5 --mode kanji --predictor baseline --delay 2
uv run python scripts/tui.py --plain --scene 6 --predictor model --delay 2
uv run python scripts/tui.py --plain --scene 7 --predictor baseline --delay 2
uv run python scripts/tui.py --plain --scene 7 --predictor model --delay 2

# 8. 対話デモ
uv run python scripts/interactive_demo.py --delay 2
uv run python scripts/interactive_demo.py --mode kana --delay 1
uv run python scripts/shiritori_demo.py --delay 2
uv run python scripts/hyakunin_demo.py --delay 2 --predictor baseline --poem 1
uv run python scripts/hyakunin_demo.py --delay 2 --predictor model --poem 1

# 8b. 逆点訳のPAD損失比較実験（docs/pad_loss_ablation.md）
uv run python scripts/measure_pad_loss_counts.py
uv run python scripts/run_pad_loss_ablation.py --device mps
uv run python scripts/report_pad_loss_ablation.py

# 8c. 逆点訳のPAD tick強制とepoch増加の比較（docs/pad_forced_epoch_ablation.md）
uv run python scripts/run_pad_forced_epoch_ablation.py --device mps
uv run python scripts/report_pad_forced_epoch.py

# 9. テスト
uv run python -m pytest -q
```

2時間勉強会の進行案と演習は [docs/workshop.md](docs/workshop.md) を参照してください。

## 読み方

- [docs/workshop.md](docs/workshop.md): 2時間勉強会の教材。点字、tick、遅延、libkurajiの位置対応表から説明します。
- [docs/streams.md](docs/streams.md): 入力ストリーム、出力ストリーム、遅延、PADとEOSの定義。
- [docs/samples.md](docs/samples.md): コピーして試せる6点入力と出力の例。
- [docs/shiritori.md](docs/shiritori.md): しりとりタスクの定義と評価方法。
- [docs/hyakunin.md](docs/hyakunin.md): 百人一首タスクの定義・出典・表記の判断・限界・実行手順。
- [docs/hyakunin_prefix_table.md](docs/hyakunin_prefix_table.md): 百人一首の接頭辞候補数と決まり字位置の実測表（学習前）。
- [docs/hyakunin_eval_table.md](docs/hyakunin_eval_table.md): 百人一首の開始遅延ごとの評価表（ベースラインとモデル）。
- [docs/libkuraji_diagnosis.md](docs/libkuraji_diagnosis.md): libkurajiの位置対応表を実測した記録。
- [docs/baseline_table.md](docs/baseline_table.md): 学習前の部分変換と遅延・書き換えの測定。
- [docs/training_log.md](docs/training_log.md): 学習条件と記録。
- [docs/pad_loss_ablation.md](docs/pad_loss_ablation.md): 逆点訳のPAD損失比較実験のPAD数集計、3条件の定義、結果表、読み方。
- [docs/pad_forced_epoch_ablation.md](docs/pad_forced_epoch_ablation.md): 逆点訳のPAD tick強制生成（診断用）とepoch増加（15/30/60）の比較結果。

## 実装の範囲

実装済みです。

- libkurajiの診断と位置対応表の表示
- AI生成文711文とテンプレート生成10000文のコーパス
- 遅延0、1、2、4、8の学習データ生成
- 小さいDSM Transformerの学習、チェックポイント保存と再読み込み
- 点訳、逆点訳、しりとり、百人一首の評価
- 百人一首の候補数測定（学習前）と、開始遅延ごとの評価
- 逆点訳のPAD損失比較実験（`scripts/train.py --pad-loss all|batch-only-ignore|ignore`、結果は[docs/pad_loss_ablation.md](docs/pad_loss_ablation.md)）
- 逆点訳のPAD tick強制生成（診断用、`scripts/evaluate_reverse.py --force-pad-schedule`）とepoch増加の比較（結果は[docs/pad_forced_epoch_ablation.md](docs/pad_forced_epoch_ablation.md)）
- CLIデモ、対話デモ、TUI場面1〜7

未着手・骨格です。

- 既存LLMのLoRAとの比較: 未着手（比較実験として後段に置く）
- n-gram予測器: 実装していない
- 学習は遅延ごとに別々のモデルとして行う（点訳・逆点訳・しりとりは5遅延、百人一首は7開始遅延）。1モデルで遅延を切り替える実装ではない
- 百人一首は100首の閉じた世界の想起であり、未知の歌への汎化は測っていない。学習にも評価にも同じ100首を使う

予測器の区別:

- 学習済みDSM Transformer: このリポジトリでゼロから学習した約500万パラメータの小さいTransformer（LLMではない）
- 学習前ベースライン: libkurajiの部分変換＋遅延表示。モデルの比較基準であり、学習済みモデルの代替物ではない
- 逆点訳の「遅延付き正解参照」: 正解の文字列を遅延スケジュールに沿って表示するだけの参照（学習なし）
- しりとりの「語彙参照」: 入力語の読みから正準返答を引く学習なしベースライン
- 百人一首の「接頭辞参照ベースライン」: 開始遅延までに届いたセル列に一致する歌の下の句を返す学習なしベースライン（複数候補なら歌番号最小）

生成物である`data/`、`checkpoints*/`、`results/`はリポジトリに含めていません。スクリプトで再生成できます。

## 注意

- 評価コーパスにはテンプレート生成文が含まれます。test split 1072文のうち999文（93.2%）がテンプレート生成文です。完了率はコーパスの構成に依存します。
- 点字から漢字仮名交じり文への変換は一意ではありません。「は」と「わ」のように、同じ点字列になる表記があります。評価では元の文だけを正解にしています。
- しりとりの「対話」は、入力語と返答語の連鎖です。モデルが会話履歴全体を保持するわけではありません。
- しりとり語彙は同梱した751語に限ります。
- 百人一首は100首の閉じた世界の想起であり、汎化評価ではありません。数字はすべて同じ100首で学習・評価した値です。
- 百人一首の下の句の漢字表記と読みは採用したデータ出典に依存します。読みは発音どおりの現代仮名（カタカナ）で、歴史的仮名遣いや競技かるたの読みではありません。
- モデルは生成済みトークンを書き換えません。書き換え回数が0なのは構造上の性質です。
- 逆点訳（読み）のPAD損失比較実験では、遅延が大きいほど完了率が下がる理由はPAD損失の扱いだけでは説明できませんでした（[docs/pad_loss_ablation.md](docs/pad_loss_ablation.md)）。条件C（すべてのPADを損失から外す）はPADを生成しなくなり、完了率がほぼ0に崩壊しました。
- PAD tick強制生成は正解の出力配置を使う診断用であり、実運用で使える生成方式ではありません（[docs/pad_forced_epoch_ablation.md](docs/pad_forced_epoch_ablation.md)）。

## 未確認点

- GPU/Colabでの学習時間と、CPUのみでの学習時間は未計測です。実測はMPS（Apple M1 Max）のみ。
- 百人一首の学習は開始遅延ごとに乱数種1つで1回だけ回しています。種を変えたばらつきは未確認です。
- 点訳で学習済みモデルがベースラインに負けた要因（モデル容量・学習量・コーパスのテンプレート性）の切り分けは未確認です。
- 逆点訳（読み）で遅延が大きいほど完了率が下がる原因は未確認です。PAD損失の扱いと固定15 epochの学習不足（epoch増加では遅延1と8の差が縮まなかった）は原因の候補から外れる方向の結果で、次の候補は位置のずれ、注意の距離、学習率、モデル容量です。
- 書き換え量はモデルでは構造上0で、libkuraji部分変換ベースラインの書き換え量と意味が揃っていません。
- 点訳のtest splitでは、学習データ（train+valid）の文字語彙にない文字が17文（1.6%）に22種・24回（全文字18,287字の0.13%）含まれます。単一のUNKトークンとして扱い、文字種の違いは区別しません。
- 1遅延あたりのチェックポイントは約19MB（5遅延で約95MB）。モデル重みを公開リポジトリに含めるか、別配布にするか、その場合のライセンスは未確認です。

## ライセンス

BSD 3-Clause Licenseです。詳細は[LICENSE](LICENSE)を参照してください。

正解データ生成にはlibkurajiと、libkurajiが実行時に取得するlibkuraji-jtalk-dicを使います。第三者ライセンスは[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)に記載しています。
