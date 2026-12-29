# hello-dsm

日本語点字を題材に、Delayed Streams Modeling（DSM）を小さいTransformerで学習・評価する教材プロジェクトです。

入力が1つずつ届く間に、少し遅れて出力を1つずつ出します。遅れを大きくすると判断材料が増えますが、応答は遅くなります。この遅延と精度の関係を、点字変換で測ります。

学習済みモデルはLLMではありません。正解データは、点字変換ライブラリ[libkuraji](https://github.com/nishimotz/libkuraji)で作ります。

## 4つのタスク

| タスク | 入力 | 出力 | 何を見るか |
| --- | --- | --- | --- |
| 点訳 | 漢字仮名交じり文 | 点字セル列 | 入力1文字に対して複数セルを出し、先読みできない難しさ |
| 逆点訳 | 6点点字セル列 | 読み、または漢字仮名交じり文 | 次のセルを待つと文字が決まる様子 |
| しりとり | 点字の語 | しりとりの返答語 | 末尾のセルとEOSを待たずに返答を始める難しさ |
| 百人一首 | 上の句の点字セル列 | 下の句の漢字仮名交じり文 | 出力開始を遅らせるほど候補が絞れること |

本線は逆点訳です。6点入力を1セルずつ受け取り、遅延を置いて読みや漢字仮名交じり文を出します。

たとえば、次の点字セル列を入力します。

```text
⠄⠕⠳⠄ ⠟⠴⠐⠳⠔ ⠜⠷⠵⠹⠲
```

読みは「ワタシワ テンジヲ ヨミマス。」です。原文は「私は点字を読みます。」です。ほかの入出力例は[docs/samples.md](docs/samples.md)にあります。

## 分かったこと

遅延を0、1、2、4、8と変えて測りました。逆点訳と点訳はtest split 1072文、しりとりはtestの75語です。逆点訳と点訳の指標は完了率（出力が正解と完全に一致した文の割合）、しりとりの指標は有効返答率（語彙にあり、入力語の末尾の音で始まる返答の割合）です。

- 逆点訳（読み）では、遅延1セルの完了率が0.960で最も高かった。
- 逆点訳（読み）で遅延8の完了率が下がる原因をPAD損失の扱いで切り分ける比較実験をしました。PAD損失の条件を3つ（現行のすべて含める / バッチ末尾PADだけ外す / すべてのPADを外す）変えて遅延0、1、2、4、8を学習し直しましたが、遅延8は回復しませんでした（test split 1072文、条件Aが0.819、Bが0.799、Cは0.000で生成が崩壊）。PAD損失だけでは遅延8の低下を説明できません。詳細は[docs/pad_loss_ablation.md](docs/pad_loss_ablation.md)。
- その続きの比較実験をしました。条件Cは正解配置を使ったPAD tick強制（診断用）にすると遅延8の完了率が0.000から0.837へ回復し、条件Aと同水準になりました。条件Cの崩壊はPADのタイミングを学んでいないことによる生成方式の不整合が主です。条件Aでepochを15→30→60と増やしても、遅延8の完了率は0.819→0.821→0.812で改善せず、遅延1は0.958→0.967→0.975と上がるため、遅延8の低下は固定15 epochの学習不足では説明できません。詳細は[docs/pad_forced_epoch_ablation.md](docs/pad_forced_epoch_ablation.md)。
- 逆点訳（漢字仮名交じり文）では、遅延2セルの完了率が0.931、遅延1セルでも0.929だった。
- しりとりでは、遅延0の有効返答率が0.400、遅延2〜4では0.933〜0.947だった。遅延0は入力語の最終セルと同じtickが返答の1文字目の最早のtickなので、入力語の終わりを示すEOSを見る前に返答を始める。75語中45語が「インド→ール」のような無効な返答になった。
- 点訳では、この規模とコーパスでは学習済みモデルがlibkurajiの部分変換ベースラインに勝てなかった。
- 百人一首では、上の句の点字セル列の先頭が届くほど下の句の候補が絞れる。100首の閉じた世界の想起であり、汎化評価ではない。開始遅延 s=0,1,2,4,8,12,16 で、候補が16首残る s=0 の完全一致率は0.31、候補が1首に絞れる s=8 以降は0.99〜1.00（モデル、epoch 200）。学習なしの接頭辞参照ベースラインは同じ s で0.27〜1.00。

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
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python torch numpy pytest
uv pip install --python .venv/bin/python 'libkuraji[integration]'
export LIBKURAJI_INTEGRATION=1
```

学習なしで実行できるコマンドです。

```sh
.venv/bin/python scripts/tui.py --selftest
.venv/bin/python scripts/demo.py "私は点字を読みます。" --delay 2 --predictor baseline
.venv/bin/python scripts/demo.py "東京タワーは高い。" --delay 1 --task reverse --predictor reference
.venv/bin/python scripts/hyakunin_demo.py --delay 2 --predictor baseline --poem 1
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
.venv/bin/python scripts/build_reverse_dataset.py
for d in 0 1 2 4 8; do
  .venv/bin/python scripts/train.py \
    --data-dir data/reverse \
    --out-dir checkpoints_reverse \
    --delay $d --epochs 15 --batch-size 64
done
.venv/bin/python scripts/evaluate_reverse.py --device mps
.venv/bin/python scripts/demo.py "東京タワーは高い。" --delay 1 --task reverse --predictor model
```

CPUで学習する場合は、`scripts/train.py`に`--device cpu`を付けます。評価も`--device cpu`に変えてください。

### 全手順（点訳・逆点訳・しりとり・百人一首）

```sh
export LIBKURAJI_INTEGRATION=1

# 1. libkuraji 診断（docs/libkuraji_diagnosis.md と results/libkuraji_diagnosis.json を生成）
.venv/bin/python scripts/diagnose_libkuraji.py
.venv/bin/python scripts/show_positions.py "私は点字を読みます。"

# 2. 学習前の遅延・書き換え表（docs/baseline_table.md）
.venv/bin/python scripts/measure_baseline.py

# 3. 点訳のデータ生成・学習・再読み込み確認・評価
.venv/bin/python scripts/build_dataset.py
for d in 0 1 2 4 8; do
  .venv/bin/python scripts/train.py --delay $d --epochs 25 --batch-size 64
done
.venv/bin/python scripts/verify_checkpoints.py
.venv/bin/python scripts/evaluate.py --device mps

# 4. 逆点訳（読み）のデータ生成・学習・評価
.venv/bin/python scripts/build_reverse_dataset.py
for d in 0 1 2 4 8; do
  .venv/bin/python scripts/train.py --data-dir data/reverse --out-dir checkpoints_reverse --delay $d --epochs 15 --batch-size 64
done
.venv/bin/python scripts/evaluate_reverse.py --device mps

# 5. 逆点訳（漢字仮名交じり文）のデータ生成・学習・評価
.venv/bin/python scripts/build_reverse_kanji_dataset.py
for d in 0 1 2 4 8; do
  .venv/bin/python scripts/train.py --data-dir data/reverse_kanji --out-dir checkpoints_reverse_kanji --delay $d --epochs 15 --batch-size 64
done
.venv/bin/python scripts/evaluate_reverse_kanji.py --device mps

# 5b. 対話デモ用の長めのチェックポイント（60 epoch）
.venv/bin/python scripts/train.py --data-dir data/reverse_kanji --out-dir checkpoints_reverse_kanji_long --delay 2 --epochs 60 --batch-size 64

# 6. しりとり対話のデータ生成・学習・評価
.venv/bin/python scripts/build_shiritori_dataset.py
for d in 0 1 2 4 8; do
  .venv/bin/python scripts/train.py --data-dir data/shiritori --out-dir checkpoints_shiritori --delay $d --epochs 15 --batch-size 64
done
.venv/bin/python scripts/evaluate_shiritori.py --device mps

# 6b. 百人一首のデータ生成・候補数測定・学習・評価
.venv/bin/python scripts/build_hyakunin_dataset.py
.venv/bin/python scripts/measure_hyakunin_prefix.py
for s in 0 1 2 4 8 12 16; do
  .venv/bin/python scripts/train.py --delay $s --delay-prefix start \
    --data-dir data/hyakunin --out-dir checkpoints_hyakunin \
    --epochs 200 --batch-size 32 --seed 20261229
done
.venv/bin/python scripts/evaluate_hyakunin.py --device mps

# 7. デモとTUI（場面1〜7）
.venv/bin/python scripts/demo.py "私は点字を読みます。" --delay 2 --predictor model
.venv/bin/python scripts/demo.py "東京タワーは高い。" --delay 1 --task reverse --predictor model
.venv/bin/python scripts/demo.py "東京タワーは高い。" --delay 1 --task reverse_kanji --predictor model
.venv/bin/python scripts/tui.py --selftest
.venv/bin/python scripts/tui.py --plain --scene 4 --predictor baseline --delay 2
.venv/bin/python scripts/tui.py --plain --scene 5 --predictor baseline --delay 1
.venv/bin/python scripts/tui.py --plain --scene 5 --mode kanji --predictor baseline --delay 2
.venv/bin/python scripts/tui.py --plain --scene 6 --predictor model --delay 2
.venv/bin/python scripts/tui.py --plain --scene 7 --predictor baseline --delay 2
.venv/bin/python scripts/tui.py --plain --scene 7 --predictor model --delay 2

# 8. 対話デモ
.venv/bin/python scripts/interactive_demo.py --delay 2
.venv/bin/python scripts/interactive_demo.py --mode kana --delay 1
.venv/bin/python scripts/shiritori_demo.py --delay 2
.venv/bin/python scripts/hyakunin_demo.py --delay 2 --predictor baseline --poem 1
.venv/bin/python scripts/hyakunin_demo.py --delay 2 --predictor model --poem 1

# 8b. 逆点訳のPAD損失比較実験（docs/pad_loss_ablation.md）
.venv/bin/python scripts/measure_pad_loss_counts.py
.venv/bin/python scripts/run_pad_loss_ablation.py --device mps
.venv/bin/python scripts/report_pad_loss_ablation.py

# 8c. 逆点訳のPAD tick強制とepoch増加の比較（docs/pad_forced_epoch_ablation.md）
.venv/bin/python scripts/run_pad_forced_epoch_ablation.py --device mps
.venv/bin/python scripts/report_pad_forced_epoch.py

# 9. テスト
.venv/bin/python -m pytest -q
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
