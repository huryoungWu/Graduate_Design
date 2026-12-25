# wuhan 积分量通道剔除后的 H=60 结果汇总（合并脚本自动生成）

- 剔除通道（16）：wuhan 的 3 个累计流量 + LJflowtotal + 5 个 KWH + 6 个泵电度 + 用电量；有效通道 105 → 89。
- 模型输入仍保留这 16 个通道，仅从 MAE/RMSE/MAPE/P95-APE/ER5 中剔除。

## 1. wuhan 单项指标（test）

| 模式 | 模型 | MAE 旧 | MAE 新 | RMSE 旧 | RMSE 新 | MAPE 旧 | MAPE 新 |
|---|---|---:|---:|---:|---:|---:|---:|
| direct | itransformer | 9737.90 | 9.96 | 15209.50 | 42.17 | 0.85 | 0.85 |
| direct | itransformer_s_revin_res | 9719.53 | 6.67 | 15217.73 | 41.57 | 0.77 | 0.76 |
| direct | itransformer_s_revin_res_ar_channel | 9719.50 | 6.67 | 15216.80 | 41.54 | 0.77 | 0.76 |
| direct | itransformer_s_revin_res_ar_input | 9719.52 | 6.81 | 15222.38 | 41.49 | 0.77 | 0.76 |
| direct | itransformer_s_revin_res_ar_scalar | 9719.47 | 6.66 | 15215.86 | 41.50 | 0.77 | 0.76 |
| direct | itransformer_s_revin_res_ffn_bottleneck | 9719.29 | 6.76 | 15212.04 | 42.59 | 0.77 | 0.76 |
| direct | itransformer_s_revin_res_ffn_glu | 9719.54 | 6.69 | 15207.45 | 41.84 | 0.76 | 0.75 |
| direct | itransformer_s_revin_res_ffn_shared | 9719.36 | 6.65 | 15208.92 | 42.04 | 0.77 | 0.76 |
| direct | itransformer_s_revin_res_gnn | 9719.67 | 6.63 | 15217.99 | 41.55 | 0.76 | 0.74 |
| direct | itransformer_s_revin_res_gnn_control | 9719.71 | 6.64 | 15224.73 | 41.57 | 0.76 | 0.74 |
| direct | itransformer_s_revin_res_gnn_only | 9719.91 | 6.93 | 15246.21 | 43.04 | 0.78 | 0.77 |
| direct | itransformer_s_revin_res_tcn | 9720.68 | 7.05 | 15220.57 | 41.92 | 0.78 | 0.77 |
| direct | lstm | 12810.18 | 72.73 | 17695.03 | 103.67 | 5.04 | 5.75 |
| direct | micn | 13722.07 | 105.36 | 18431.90 | 134.61 | 7.89 | 9.10 |
| direct | rnn | 11289.19 | 81.81 | 16470.98 | 107.92 | 4.03 | 4.59 |
| direct | seq2seq_lstm | 15816.32 | 112.35 | 20398.87 | 238.49 | 9.42 | 10.87 |
| direct | tcn | 16815.35 | 92.07 | 21100.36 | 137.66 | 9.40 | 10.84 |
| direct | timesnet | 13915.21 | 139.09 | 18532.07 | 176.95 | 6.77 | 7.78 |
| direct | transformer | 10714.89 | 40.94 | 16023.64 | 60.89 | 2.89 | 3.25 |
| rolling | itransformer | 8728.83 | 36.39 | 14708.40 | 122.43 | 2.51 | 2.82 |
| rolling | itransformer_s_revin_res | 9741.72 | 31.86 | 15265.33 | 128.43 | 2.11 | 2.34 |
| rolling | itransformer_s_revin_res_ar_channel | 9742.11 | 31.88 | 15281.15 | 128.33 | 2.10 | 2.33 |
| rolling | itransformer_s_revin_res_ar_input | 9724.08 | 10.18 | 15308.14 | 58.05 | 0.98 | 1.00 |
| rolling | itransformer_s_revin_res_ar_scalar | 9742.38 | 31.75 | 15293.58 | 132.47 | 2.14 | 2.37 |
| rolling | itransformer_s_revin_res_ffn_bottleneck | 9740.28 | 28.11 | 15324.25 | 146.90 | 1.47 | 1.59 |
| rolling | itransformer_s_revin_res_ffn_glu | 9723.34 | 8.57 | 15283.77 | 58.72 | 0.85 | 0.85 |
| rolling | itransformer_s_revin_res_ffn_shared | 16803.78 | 7190.80 | 249379.94 | 154558.48 | 611.81 | 721.63 |
| rolling | itransformer_s_revin_res_gnn | 9722.00 | 8.90 | 15291.68 | 54.86 | 0.90 | 0.91 |
| rolling | itransformer_s_revin_res_gnn_control | 9726.24 | 12.61 | 15317.26 | 58.42 | 1.12 | 1.17 |
| rolling | itransformer_s_revin_res_gnn_only | 9721.47 | 7.18 | 15264.81 | 45.23 | 0.85 | 0.85 |
| rolling | itransformer_s_revin_res_tcn | 9725.18 | 8.14 | 15282.42 | 46.23 | 0.87 | 0.88 |
| rolling | lstm | 14353.49 | 142.48 | 19671.27 | 190.98 | 10.13 | 11.73 |
| rolling | micn | 21531.06 | 583.95 | 26552.78 | 1528.41 | 33.50 | 39.20 |
| rolling | rnn | 13959.10 | 159.70 | 18899.49 | 317.36 | 9.62 | 11.13 |
| rolling | seq2seq_lstm | 14424.02 | 134.49 | 19094.87 | 228.89 | 8.32 | 9.61 |
| rolling | tcn | 16812.89 | 84.23 | 20960.51 | 133.33 | 10.85 | 12.55 |
| rolling | timesnet | 76908.94 | 6560.32 | 236117.76 | 24895.03 | 608.89 | 717.16 |
| rolling | transformer | 10981.20 | 43.28 | 16183.83 | 74.19 | 3.60 | 4.08 |

## 2. 12 数据集均值（旧 → 新，MAPE 为更新口径）

| 模式 | 模型 | MAE 旧 | MAE 新 | RMSE 旧 | RMSE 新 | MAPE 旧 | MAPE 新 |
|---|---|---:|---:|---:|---:|---:|---:|
| direct | itransformer | 823.71 | 13.05 | 1285.30 | 21.36 | 15.47 | 15.47 |
| direct | itransformer_s_revin_res | 820.60 | 11.19 | 1285.31 | 20.63 | 14.21 | 14.21 |
| direct | itransformer_s_revin_res_ar_channel | 820.59 | 11.19 | 1285.23 | 20.63 | 14.21 | 14.21 |
| direct | itransformer_s_revin_res_ar_input | 820.33 | 10.94 | 1285.36 | 20.29 | 14.14 | 14.14 |
| direct | itransformer_s_revin_res_ar_scalar | 820.59 | 11.19 | 1285.16 | 20.63 | 14.21 | 14.20 |
| direct | itransformer_s_revin_res_ffn_bottleneck | 820.12 | 10.74 | 1284.17 | 20.05 | 14.32 | 14.32 |
| direct | itransformer_s_revin_res_ffn_glu | 820.18 | 10.78 | 1283.90 | 20.10 | 14.24 | 14.24 |
| direct | itransformer_s_revin_res_ffn_shared | 820.35 | 10.96 | 1284.25 | 20.35 | 14.22 | 14.22 |
| direct | itransformer_s_revin_res_gnn | 820.33 | 10.91 | 1284.83 | 20.13 | 14.26 | 14.25 |
| direct | itransformer_s_revin_res_gnn_control | 820.31 | 10.89 | 1285.37 | 20.11 | 14.16 | 14.16 |
| direct | itransformer_s_revin_res_gnn_only | 821.95 | 12.53 | 1289.03 | 22.10 | 14.91 | 14.90 |
| direct | itransformer_s_revin_res_tcn | 820.91 | 11.44 | 1285.46 | 20.57 | 14.82 | 14.82 |
| direct | lstm | 1094.57 | 33.12 | 1511.19 | 45.24 | 25.69 | 25.75 |
| direct | micn | 1183.37 | 48.65 | 1590.16 | 65.39 | 28.55 | 28.66 |
| direct | rnn | 965.92 | 31.97 | 1406.22 | 42.63 | 23.35 | 23.40 |
| direct | seq2seq_lstm | 1341.70 | 33.03 | 1734.74 | 54.71 | 24.70 | 24.82 |
| direct | tcn | 1430.90 | 37.29 | 1796.89 | 49.99 | 27.82 | 27.94 |
| direct | timesnet | 1187.63 | 39.62 | 1582.66 | 53.06 | 25.85 | 25.93 |
| direct | transformer | 919.88 | 30.38 | 1371.09 | 40.86 | 23.68 | 23.71 |
| rolling | itransformer | 744.43 | 20.06 | 1254.50 | 39.00 | 31.75 | 31.78 |
| rolling | itransformer_s_revin_res | 822.23 | 13.07 | 1289.30 | 27.89 | 15.17 | 15.19 |
| rolling | itransformer_s_revin_res_ar_channel | 822.26 | 13.07 | 1290.61 | 27.88 | 15.17 | 15.18 |
| rolling | itransformer_s_revin_res_ar_input | 820.98 | 11.49 | 1293.14 | 22.30 | 15.50 | 15.51 |
| rolling | itransformer_s_revin_res_ar_scalar | 822.28 | 13.06 | 1291.65 | 28.23 | 15.17 | 15.19 |
| rolling | itransformer_s_revin_res_ffn_bottleneck | 822.34 | 13.00 | 1294.42 | 29.64 | 14.98 | 14.99 |
| rolling | itransformer_s_revin_res_ffn_glu | 821.07 | 11.51 | 1291.32 | 22.57 | 15.95 | 15.95 |
| rolling | itransformer_s_revin_res_ffn_shared | 1410.90 | 609.82 | 20798.99 | 12897.20 | 65.96 | 75.12 |
| rolling | itransformer_s_revin_res_gnn | 820.35 | 10.93 | 1291.43 | 21.70 | 15.10 | 15.10 |
| rolling | itransformer_s_revin_res_gnn_control | 820.74 | 11.27 | 1293.60 | 22.03 | 14.91 | 14.92 |
| rolling | itransformer_s_revin_res_gnn_only | 821.70 | 12.17 | 1290.57 | 22.27 | 15.39 | 15.39 |
| rolling | itransformer_s_revin_res_tcn | 820.84 | 11.09 | 1290.45 | 20.77 | 16.34 | 16.34 |
| rolling | lstm | 1223.63 | 39.38 | 1676.90 | 53.55 | 29.08 | 29.22 |
| rolling | micn | 1863.03 | 117.43 | 2424.97 | 339.61 | 77.16 | 77.63 |
| rolling | rnn | 1195.93 | 45.98 | 1618.77 | 70.26 | 29.86 | 29.99 |
| rolling | seq2seq_lstm | 1231.59 | 40.79 | 1631.43 | 59.26 | 26.68 | 26.79 |
| rolling | tcn | 1428.53 | 34.47 | 1783.93 | 48.33 | 27.29 | 27.43 |
| rolling | timesnet | 6455.88 | 593.49 | 19746.26 | 2144.36 | 107.14 | 116.17 |
| rolling | transformer | 943.96 | 32.47 | 1385.64 | 43.17 | 26.82 | 26.86 |
