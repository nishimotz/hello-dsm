# 学習記録（実測）

- 環境: Python 3.13.8 / macOS arm64 (Apple M1 Max, MPS) / torch 2.16.0
- コーパス: 手書き 711 文 + テンプレート生成 10000 文 → 重複除去 10711 文を固定シード 20261228 で train 8568 / valid 1071 / test 1072 に分割
- モデル: DSMTransformer d_model=256, 6層, 8ヘッド, d_ff=1024, 系列長上限256tick, 入力埋め込み＋1tick前出力埋め込みの和、因果マスク
- 学習: Adam, lr=1e-3, batch size 64, 25 epoch, cosine 減衰, dropout 0.1, valid loss 最良の epoch を保存
- チェックポイント: 重み `model.pt`、語彙 `vocab.json`、設定 `config.json`、履歴 `history.json`、`train_log.json` を1ディレクトリに保存

| 遅延 d | 端末 | 学習時間(秒) | 最良valid loss | 最良epoch | 最終train loss | epoch1 train loss | epoch1 valid loss |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | mps | 156.6 | 0.1446 | 8 | 0.0053 | 2.8081 | 1.6064 |
| 1 | mps | 160.2 | 0.1422 | 9 | 0.0085 | 2.8325 | 1.5944 |
| 2 | mps | 164.7 | 0.1369 | 9 | 0.0119 | 2.8065 | 1.5692 |
| 4 | mps | 170.2 | 0.1332 | 9 | 0.0154 | 2.7501 | 1.5321 |
| 8 | mps | 178.2 | 0.1184 | 12 | 0.0263 | 2.6552 | 1.4337 |

## 損失の推移（抜粋）

- d=0: ep1: train 2.808 / valid 1.606, ep5: train 0.173 / valid 0.172, ep10: train 0.053 / valid 0.151, ep15: train 0.017 / valid 0.174, ep20: train 0.007 / valid 0.189, ep25: train 0.005 / valid 0.190
- d=1: ep1: train 2.832 / valid 1.594, ep5: train 0.196 / valid 0.180, ep10: train 0.067 / valid 0.145, ep15: train 0.027 / valid 0.165, ep20: train 0.011 / valid 0.181, ep25: train 0.008 / valid 0.183
- d=2: ep1: train 2.807 / valid 1.569, ep5: train 0.208 / valid 0.182, ep10: train 0.075 / valid 0.137, ep15: train 0.034 / valid 0.151, ep20: train 0.016 / valid 0.169, ep25: train 0.012 / valid 0.174
- d=4: ep1: train 2.750 / valid 1.532, ep5: train 0.229 / valid 0.189, ep10: train 0.078 / valid 0.134, ep15: train 0.038 / valid 0.149, ep20: train 0.020 / valid 0.162, ep25: train 0.015 / valid 0.165
- d=8: ep1: train 2.655 / valid 1.434, ep5: train 0.218 / valid 0.179, ep10: train 0.087 / valid 0.122, ep15: train 0.051 / valid 0.123, ep20: train 0.032 / valid 0.137, ep25: train 0.026 / valid 0.139

## 再読み込み確認

`scripts/verify_checkpoints.py` が各チェックポイントを2回読み込み、test 先頭10文の自己回帰生成が一致することを確認した。

| 遅延 d | 確認文数 | 同じ生成 |
|---:|---:|---|
| 0 | 10 | True |
| 1 | 10 | True |
| 2 | 10 | True |
| 4 | 10 | True |
| 8 | 10 | True |

