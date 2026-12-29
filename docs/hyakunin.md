# 百人一首タスク（上の句の点字セル列 → 下の句の漢字仮名交じり文）

小倉百人一首の上の句の読みを libkuraji で点字化し、そのセル列を1セルずつ入力して、下の句を漢字仮名交じり文で1文字ずつ出力するタスクです。

100首の閉じた世界を暗記する実験です。**未知の歌への汎化を測る実験ではありません。** 学習にも評価にも同じ100首を使います。評価の数字を「未知データへの精度」と読まないでください。

## しりとりタスクとの違い

| | しりとり | 百人一首 |
| --- | --- | --- |
| 出力が決まる条件 | 入力語の**末尾**が決まるまで返答の先頭が決まらない | 上の句の**途中**から候補が絞れ始め、決まり字の位置で1首に確定する |
| 候補の構造 | しりとり語彙751語の末尾モーラで決まる（候補多数） | 100首の上の句の接頭辞で決まる（候補は単調に減る） |
| 遅れを置く意味 | 末尾セルとEOSを待つ | 上の句の情報が増えるのを待つ。出力開始後も入力は続く |
| 学習なしベースライン | 語彙参照で正準返答（最短候補）を返す | 接頭辞参照。候補が複数なら歌番号最小を返す |
| 主指標 | 有効返答率（語彙にあり末尾の音で始まる） | 下の句の完全一致率 |

しりとりの遅延 `d` は「入力語の最終セル tick + d が返答1文字目の最早 tick」です。百人一首の**開始遅延 `s`** は「下の句1文字目を出す絶対 tick」で、定義が違うため名前も分けています。

## タスク定義

- 入力 `U_t`: 上の句の読みを libkuraji で点字化したセル列。1セルを1tickで入力する。句の間の空白セルも1セルとして数える。セル列の後に EOS、その後は PAD。
- 出力 `W_t`: 下の句の漢字仮名交じり文。1文字を1tickで出力する。文末に EOS。空白も1文字として出力する（下の句は2句なので句の間に1個の空白がある）。
- 開始遅延 `s`: 下の句の1文字目を出す tick。`s = 0, 1, 2, 4, 8, 12, 16` を評価する。
  tick `s` までに届く入力は `U_0..U_s` の `s+1` セル。
  上の句のセル数は19〜25セル（平均21.1）なので、`s = 16` でも出力は入力の途中で始まる。
- モデルは既存の `DSMTransformer`。毎tickの入力は `emb(U_t) + emb(W_{t-1})`、因果マスク付き。開始遅延は正解出力ストリームの配置だけで入れ、モデル入力に `s` は渡さない。
- PADも正解として学習する（既存方式）。
- 開始遅延ごとに別モデルを学習する。
- 学習例の長さは `max(len(cells) + 1, s + len(shimo) + 1)`。出力 EOS の後は PAD を正解として学習する。入力と出力の系列長はそろえる。

## データ

### 収録項目

`src/hello_dsm/hyakunin_poems.tsv`（ヘッダ + 100行、タブ区切り）:

| 列 | 内容 |
| --- | --- |
| `number` | 歌番号 1〜100 |
| `author` | 作者 |
| `kami_kanji` | 上の句（漢字仮名交じり、3句をスペース区切り） |
| `kami_yomi` | 上の句の読み（カタカナ、3句をスペース区切り。点字化の入力） |
| `shimo_kanji` | 下の句（漢字仮名交じり、2句をスペース区切り） |
| `shimo_yomi` | 下の句の読み（カタカナ、2句をスペース区切り。評価と表示の補助） |

### 出典と表記の判断

- 出典: [StoneLabs/hyakuninissyu-csv](https://github.com/StoneLabs/hyakuninissyu-csv)（Unlicense、commit `67191d6498f3e079a38f1897431a7e34aa813792`）の `data.csv`。
  同リポジトリの README には、読み（`_yomi` 列）が全日本かるた協会『競技かるた読手テキスト』改訂版（2025-04-01）準拠、本文は近江神宮「小倉百人一首一覧」・小倉山荘「百人一首講座」・かるたらいふ「取り札一覧」等で確認したとの記載がある。
- 本文（漢字仮名交じり）: `verse_i_kanji` を採用。百人一首の本文は古典で著作権の保護期間を過ぎているが、現代語表記・句の分け方・漢字の当て方は底本で異なる。Wikisource 版と比べると88首分の表記差があった。採用した CSV 版の表記を正とする。
- 読み: `verse_i_hiragana_yomi`（発音どおりの現代仮名、歴史的仮名遣いなし）をカタカナ化して採用した。点字化に使う読みを正とする。
  例: 第1首「あきのたのかりおのいおのとまをあらみ」。歴史的仮名遣いの「あきのたの かりほのいほの とまをあらみ」は使わない。
  助詞は発音どおり（「は」→「ワ」、「へ」→「エ」、「を」→「ヲ」）。
  同 CSV の `_yomi` 列（競技かるたの読み）は採用していない。`kyougi_yomi_*` と `_yomi` の差（第89首・第92首の「よわり」「かわく」を一般的な歴史的仮名遣いどおりにした、等）は CSV 側の README に記載があるが、本プロジェクトでは発音どおりの読みを一貫して使うことを優先した。
- 独自に表記を直した箇所はない。CSV の値をそのまま使っている。
- 読みのカタカナ化は、ひらがなを機械的にカタカナへ写しただけ（句の間のスペースは保持）。

### 点字化

- 上の句の読み（カタカナ）を libkuraji の `translate_with_pos` で点字セル列へ変換する。
- 句の間の空白は libkuraji が1セル（`' '`）として返すので、**空白セルを保持し、1tickとして数える**（全歌で統一）。
- 変換結果・セル数・位置対応（`inpos`）と、libkuraji の版・関数名は `data/hyakunin/intermediate.json` に保存する。
  実測: libkuraji 1.0.2（git describe `v1.0.2-11-g941d017`）、JTalk辞書 v1.2.1。
- 100首すべて変換成功。`□`（未対応文字）は0個。セル長は最小19・最大25・平均21.10。

### 生成物

`.gitignore` で除外し、スクリプトで再生成できます。

- `data/hyakunin/intermediate.json`: 歌情報・セル列・`inpos`
- `data/hyakunin/vocab.json`: 入力語彙53（点字セル49 + 空白セル1 + BOS/UNK/EOS/PAD）、出力語彙230（下の句の文字226 + EPAD/BOS/EOS/PAD）
- `data/hyakunin/start_{0,1,2,4,8,12,16}/{train,valid,test}.json`: 学習例。**すべて同じ100首**が入る（閉じた世界の想起のため、train/valid/test の分割をしない）。

再生成:

```sh
LIBKURAJI_INTEGRATION=1 .venv/bin/python scripts/build_hyakunin_dataset.py
```

## 学習と評価の分け方

100首しかないため、通常の train/valid/test 分割で汎化を測る設計にしていません。

- 100首すべてを学習対象にする。
- 評価も同じ100首で行う。
- 開始遅延ごとの完全一致率を、その開始遅延で候補が絞れている速さと並べて読む。
- **結果を「未知データへの精度」と書かない。**
- `scripts/train.py` は `train.json` と `valid.json` を読むので、`valid.json` は `train.json` の複製にしている。したがって `valid_loss` は学習データの損失であり、学習曲線の記録としてだけ扱う。停止判断（best state の選択）に使っていること自体も、汎化性能の指標ではない。

学習条件:

- epoch: 100（初期値）→ 実測を踏まえて 200 を採用（下記）
- batch size: 32
- 開始遅延ごとに個別学習（7モデル）
- 乱数種: 20261229
- 環境: macOS arm64（Apple M1 Max）、MPS、torch 2.16.0、Python 3.13.8

### 学習記録（実測）

`scripts/train.py --delay $s --delay-prefix start --data-dir data/hyakunin --out-dir checkpoints_hyakunin --epochs 200 --batch-size 32 --seed 20261229 --device mps`

| 開始遅延 s | 所要時間（200 epoch） | 最初のtrain loss | 最後のtrain loss | best valid loss（※学習データ） |
|---:|---:|---:|---:|---:|
| 0 | 26.9s | 5.371 | 0.0676 | 0.0658 |
| 1 | 26.7s | 5.379 | 0.0221 | 0.0204 |
| 2 | 26.3s | 5.362 | 0.0124 | 0.0104 |
| 4 | 26.1s | 5.335 | 0.0081 | 0.0062 |
| 8 | 26.2s | 5.357 | 0.0056 | 0.0038 |
| 12 | 25.2s | 5.305 | 0.0072 | 0.0053 |
| 16 | 26.1s | 5.272 | 0.0085 | 0.0055 |

epoch 100 と 200 の比較（同じ種、同じデータ、評価は100首すべて）:

| s | epoch 100 完全一致率 | epoch 200 完全一致率 |
|---:|---:|---:|
| 0 | 0.31 | 0.31 |
| 1 | 0.69 | 0.72 |
| 2 | 0.87 | 0.88 |
| 4 | 0.95 | 0.96 |
| 8 | 0.98 | 1.00 |
| 12 | 0.97 | 0.99 |
| 16 | 0.92 | 0.99 |

epoch 100 では s=16 の完全一致率が 0.92 と s=12（0.97）より低く、学習不足と読める差が出た。epoch 200 では s=16 が 0.99 になり、遅延差は残った。開始遅延の差（s=0 の 0.31 から s=8 の 1.00）は200 epochでも消えていないので、200 epoch を採用した。100 epoch の評価結果は `results/hyakunin_eval_summary_epochs100.json` に残している（gitignore 対象）。

## 学習前の候補数測定

詳細表は [docs/hyakunin_prefix_table.md](hyakunin_prefix_table.md)、集計JSONは `results/hyakunin_prefix_summary.json`。
再実行: `LIBKURAJI_INTEGRATION=1 .venv/bin/python scripts/measure_hyakunin_prefix.py`

実測の要点（100首）:

- 候補数はセルを読むにつれて増えない（単調非増加）。
- 全セルを読んだ時点で、100首すべてが1首に絞れる（絞れない歌は0首）。
- 決まり字（候補が1首になる最初のセル位置、0始まりのtick）の分布: 0:7首、1:42首、2:26首、3:15首、4:4首、6:2首、7:4首。平均1.95セル。
- 開始遅延ごとの候補数と一意確定率:

| s | 読んだセル数 | 平均候補数 | 最大候補数 | 一意確定率 |
|---:|---:|---:|---:|---:|
| 0 | 1 | 6.42 | 16 | 0.0700 |
| 1 | 2 | 1.68 | 4 | 0.4900 |
| 2 | 3 | 1.28 | 3 | 0.7500 |
| 4 | 5 | 1.06 | 2 | 0.9400 |
| 8 | 9 | 1.00 | 1 | 1.0000 |
| 12 | 13 | 1.00 | 1 | 1.0000 |
| 16 | 17 | 1.00 | 1 | 1.0000 |

## ベースライン

学習なしの接頭辞参照ベースライン（`hyakunin.baseline_reply`）:

- 開始遅延 `s` で届いているセル列 `U_0..U_s` と一致する上の句を持つ歌を候補にする。
- 候補が1首なら、その歌の下の句を返す。
- 候補が複数なら、**歌番号が最も小さい候補**を返す（決定的な規則）。
- 候補が0首になる入力は評価データでは起きない（実測でも0件）。起きた場合は `ValueError` にする。
- 下の句は `s` tick目から1文字ずつ出す。

ベースラインは決まり字まで読めば必ず正解する（完全一致率1）。モデルにベースラインを超えることを目標にせず、候補の絞れ方に沿って出力を始められるかを見る。

## 評価

詳細表は [docs/hyakunin_eval_table.md](hyakunin_eval_table.md)、集計JSONは `results/hyakunin_eval_summary.json`。
再実行: `LIBKURAJI_INTEGRATION=1 .venv/bin/python scripts/evaluate_hyakunin.py`

評価指標（開始遅延ごと、100首すべて、自己回帰生成、最大64tick）:

- 下の句の完全一致率
- 平均編集距離（下の句の文字単位）
- 下の句1文字目の正解率
- 出力開始時点の平均候補数（実際に最初の文字を出したtickで数える）
- 出力開始時点の一意確定率
- 出力開始tickと、候補が1首に絞れるセル位置との差の平均
- 生成がEOSで終わった割合

実測の要点（epoch 200）:

- 完全一致率はベースラインが 0.27 / 0.72 / 0.87 / 0.97 / 1.00 / 1.00 / 1.00（s=0,1,2,4,8,12,16）。
- モデルは 0.31 / 0.72 / 0.88 / 0.96 / 1.00 / 0.99 / 0.99。
- 候補が16首残る s=0 では、モデルはベースライン（歌番号最小の1首を返すので完全一致率0.27）より高い0.31。ただし s=0 の1文字目正解率も0.31で、完全一致率と同水準。候補が16首残る時点では、残り3割は1文字目から外れている。
- 候補が1首に絞れる s=8 以降は、モデルもほぼ正解するが、完璧ではない（s=12・16 で各1首の誤り）。
- 候補が複数残る s=0〜4 では、完全一致率は候補数と一意確定率の水準に沿って下がる。この差を「情報不足」と「暗記・生成の誤り」に分けるため、間違えた歌の詳細表に、正解歌番号・モデル出力・最も近い下の句の歌番号・出力開始時点の候補歌番号を出している。
- 開始遅延どおりに始めなかった歌が2件あった（s=4 の第94首は tick 6 開始、s=12 の第76首は tick 13 開始）。この2首は開始遅延の学習が不十分だった事例として扱い、候補数は実際の開始tickで数えた。

## 対話デモ

```sh
# ベースライン（学習なし）
LIBKURAJI_INTEGRATION=1 .venv/bin/python scripts/hyakunin_demo.py --delay 2 --predictor baseline --poem 1
# 学習済みモデル
LIBKURAJI_INTEGRATION=1 .venv/bin/python scripts/hyakunin_demo.py --delay 2 --predictor model --poem 1
```

対話モードでは、上の句を歌番号（`1`）、漢字仮名交じり（`秋の田の かりほの庵の 苫をあらみ`）、読み（`アキノタノ カリオノイオノ トマヲアラミ`、ひらがなも可）のいずれかで指定します。
`list` で一覧、`s N` で開始遅延の変更、`quit` で終了です。

表示はtickごとに、入力セル、そのtickまでに届いたセル列で残る候補数、出力文字、そこまでの表示を出します。候補が1首に絞れたtickには `←1首に絞れた` を付けます。最後に正解の下の句と予測結果を並べて出します。

`--predictor model` でチェックポイントがない場合は、学習手順を示すエラー文を表示します。

## TUI 場面7

`src/hello_dsm/tui.py` に場面7を追加しました。既存の場面1〜6の番号と動作は変えていません。

```sh
LIBKURAJI_INTEGRATION=1 .venv/bin/python scripts/tui.py --plain --scene 7 --delay 2 --predictor baseline
LIBKURAJI_INTEGRATION=1 .venv/bin/python scripts/tui.py --plain --scene 7 --delay 2 --predictor model
LIBKURAJI_INTEGRATION=1 .venv/bin/python scripts/tui.py --plain --scene 7 --delay 2 --predictor model --text "衣干すてふ 天の香具山"
.venv/bin/python scripts/tui.py --selftest
```

- `--predictor baseline`: 接頭辞参照ベースライン
- `--predictor model`: 学習済み百人一首DSM（`checkpoints_hyakunin/start_{s}`）
- `--delay` は場面7では開始遅延 `s` として働く（`0,1,2,4,8,12,16` のいずれか）。
- `--text` は歌番号・上の句の本文・読みのいずれか。
- 画面または注記で、予測器の中身（接頭辞参照ベースライン / 学習済みDSM）を区別する。
- チェックポイントがない状態で `--predictor model` を指定した場合は、学習手順を示すエラーを出す。

## 実行手順（一巡）

```sh
export LIBKURAJI_INTEGRATION=1

.venv/bin/python scripts/build_hyakunin_dataset.py
.venv/bin/python scripts/measure_hyakunin_prefix.py
for s in 0 1 2 4 8 12 16; do
  .venv/bin/python scripts/train.py --delay $s --delay-prefix start \
    --data-dir data/hyakunin --out-dir checkpoints_hyakunin \
    --epochs 200 --batch-size 32 --seed 20261229
done
.venv/bin/python scripts/evaluate_hyakunin.py
.venv/bin/python scripts/hyakunin_demo.py --delay 2 --predictor model --poem 1
.venv/bin/python scripts/tui.py --plain --scene 7 --delay 2 --predictor model
.venv/bin/python -m pytest -q
```

CPUで学習する場合は `--device cpu` を付けてください。

## ファイル一覧

- `src/hello_dsm/hyakunin_poems.tsv`: 100首の本文と読み
- `src/hello_dsm/hyakunin.py`: 歌データ読み込み、点字化、候補数計算、ストリーム生成、語彙、エンコード、ベースライン、自己回帰生成
- `src/hello_dsm/interactive_hyakunin.py`: 対話デモ本体
- `scripts/build_hyakunin_dataset.py`: 中間ファイルと学習データ生成
- `scripts/measure_hyakunin_prefix.py`: 候補数と決まり字位置の測定
- `scripts/evaluate_hyakunin.py`: ベースラインとモデルの評価、表生成
- `scripts/hyakunin_demo.py`: 対話デモCLI
- `docs/hyakunin.md`: この文書
- `docs/hyakunin_prefix_table.md`: 候補数測定の実測表
- `docs/hyakunin_eval_table.md`: 評価の実測表
- `tests/test_hyakunin.py`: データとストリームのテスト

## 未確認点と限界

- 100首の閉じた世界の想起であり、未知の歌への汎化は測っていない。学習に使った100首で評価している。
- 評価の数字は100首が母数なので、1首の差が完全一致率0.01に相当する。差の解釈は慎重に。
- 学習は1開始遅延につき1回（乱数種1つ）しか回していない。種を変えたばらつきは未確認。
- 上の句の読みは発音どおりの現代仮名で、歴史的仮名遣いや競技かるたの読みではない。別の読みを採用すると、点字セル列と決まり字の位置が変わる。
- 下の句の漢字表記は採用した CSV 版に依存する。別の底本では表記が異なる。
- 下の句は上の句のセル列がすべて届く前に出力し始める（`s` は 0〜16 で、上の句のセル数は最小19）。開始遅延を大きくすると、出力の途中で入力が終わる歌が多くなる。
- libkuraji の版と辞書版が変わると点字化結果が変わる可能性がある。
