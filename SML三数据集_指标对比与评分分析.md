# SML 三数据集（H=60）指标对比与评分分析

- 数据集：`sml_machine-1-1`、`sml_machine-1-2`、`sml_machine-2-1`；模型 19 个；预测步长 H=60；MAPE 使用 M5 更新口径。
- 指标与评分口径与 `H60_模型改进汇报_7数据集.md` 完全一致：
  - **精度评分**：仅 5 个基础误差指标（MAE、RMSE、MAPE、P95-APE、ER5%）的熵权加权比值和；
  - **宏观评分**：3 个宏观指标（泛化性、鲁棒性、跨领域稳定性）的熵权加权比值和；
  - **综合评分**：9 个指标（5 基础 + 泛化性 + 鲁棒性 + 跨领域稳定性 + 实时性/延迟，无参数量）的熵权加权比值和；
  - 所有评分均为**越小越好**；名次在 19 个模型内按升序排列。

> 方法校验：用同一实现计算 7 数据集口径下 `itransformer_s_revin_res` 的 direct 评分为 精度 1.0113（第4）、综合 1.0360（第1）、宏观 1.0395（第5），与 `H60_模型改进汇报_7数据集.md` 完全一致。

## direct 模式：指标与三类评分（19 模型，SML 三数据集）

| 名次 | 模型 | MAE | RMSE | MAPE(%) | P95-APE | ER5% | 泛化性 | 鲁棒性 | 跨领域稳定性 | 延迟(ms) | 精度评分(名次) | 综合评分(名次) | 宏观评分(名次) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | itransformer_s_revin_res_gnn_only | 0.02871 | 0.05095 | 35.01 | 157.97 | 80.70 | 1.022 | 1.020 | 1.033 | 0.427 | 1.0183（10） | 1.0193（1） | 1.0249（10） |
| 2 | itransformer_s_revin_res | 0.0284 | 0.05054 | 34.29 | 155.13 | 80.59 | 1.009 | 1.006 | 1.017 | 0.583 | 1.0073（4） | 1.0290（2） | 1.0105（6） |
| 3 | itransformer_s_revin_res_ffn_bottleneck | 0.02854 | 0.05062 | 34.57 | 156.99 | 80.75 | 1.015 | 1.019 | 1.022 | 0.665 | 1.0125（9） | 1.0458（3） | 1.0185（9） |
| 4 | itransformer_s_revin_res_ar_channel | 0.02839 | 0.05054 | 34.28 | 155.04 | 80.58 | 1.009 | 1.006 | 1.017 | 0.730 | 1.0071（3） | 1.0487（4） | 1.0103（4） |
| 5 | itransformer_s_revin_res_gnn_control | 0.02829 | 0.05042 | 34.22 | 153.97 | 80.48 | 1.006 | 1.003 | 1.012 | 0.755 | 1.0044（1） | 1.0492（5） | 1.0066（1） |
| 6 | itransformer_s_revin_res_ar_scalar | 0.02839 | 0.05054 | 34.28 | 155.05 | 80.58 | 1.009 | 1.006 | 1.017 | 0.744 | 1.0071（2） | 1.0505（6） | 1.0102（3） |
| 7 | itransformer_s_revin_res_ffn_glu | 0.02845 | 0.05053 | 34.41 | 156.28 | 80.62 | 1.011 | 1.009 | 1.020 | 0.766 | 1.0092（8） | 1.0557（7） | 1.0130（8） |
| 8 | itransformer_s_revin_res_ffn_shared | 0.02839 | 0.05053 | 34.37 | 156.65 | 80.60 | 1.011 | 1.007 | 1.021 | 0.780 | 1.0089（7） | 1.0573（8） | 1.0127（7） |
| 9 | itransformer_s_revin_res_gnn | 0.02836 | 0.0505 | 34.46 | 156.32 | 80.52 | 1.010 | 1.002 | 1.018 | 0.847 | 1.0082（6） | 1.0650（9） | 1.0099（2） |
| 10 | itransformer_s_revin_res_ar_input | 0.02839 | 0.05049 | 34.23 | 155.48 | 80.58 | 1.009 | 1.006 | 1.017 | 0.863 | 1.0073（5） | 1.0668（10） | 1.0105（5） |
| 11 | itransformer | 0.02918 | 0.05043 | 34.19 | 177.05 | 83.77 | 1.046 | 1.045 | 1.080 | 0.689 | 1.0486（12） | 1.0835（11） | 1.0564（12） |
| 12 | itransformer_s_revin_res_tcn | 0.02864 | 0.05094 | 35.53 | 166.00 | 80.68 | 1.029 | 1.024 | 1.051 | 0.893 | 1.0241（11） | 1.0888（12） | 1.0342（11） |
| 13 | timesnet | 0.0371 | 0.05692 | 44.14 | 223.16 | 89.21 | 1.312 | 1.346 | 1.475 | 0.435 | 1.2785（14） | 1.2937（13） | 1.3758（15） |
| 14 | micn | 0.03559 | 0.05509 | 44.20 | 224.50 | 88.35 | 1.319 | 1.278 | 1.551 | 0.443 | 1.2847（16） | 1.2996（14） | 1.3791（16） |
| 15 | tcn | 0.03781 | 0.05817 | 44.29 | 226.13 | 89.24 | 1.326 | 1.348 | 1.494 | 0.589 | 1.2894（17） | 1.3249（15） | 1.3875（17） |
| 16 | transformer | 0.03589 | 0.05694 | 43.18 | 222.72 | 87.93 | 1.284 | 1.282 | 1.413 | 0.931 | 1.2532（13） | 1.3287（16） | 1.3244（13） |
| 17 | rnn | 0.03554 | 0.05606 | 43.97 | 231.17 | 88.20 | 1.313 | 1.273 | 1.501 | 0.801 | 1.2792（15） | 1.3384（17） | 1.3590（14） |
| 18 | lstm | 0.03824 | 0.05988 | 46.06 | 236.01 | 88.65 | 1.388 | 1.370 | 1.646 | 0.568 | 1.3395（18） | 1.3777（18） | 1.4642（18） |
| 19 | seq2seq_lstm | 0.04144 | 0.0629 | 52.69 | 260.88 | 89.51 | 1.519 | 1.497 | 1.848 | 8.163 | 1.4446（19） | 2.5188（19） | 1.6165（19） |

## rolling 模式：指标与三类评分（19 模型，SML 三数据集）

| 名次 | 模型 | MAE | RMSE | MAPE(%) | P95-APE | ER5% | 泛化性 | 鲁棒性 | 跨领域稳定性 | 延迟(ms) | 精度评分(名次) | 综合评分(名次) | 宏观评分(名次) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | rnn | 0.04243 | 0.0658 | 49.12 | 242.59 | 89.76 | 1.354 | 1.457 | 1.450 | 0.188 | 1.3435（15） | 1.3006（1） | 1.4239（15） |
| 2 | itransformer_s_revin_res_gnn_only | 0.02971 | 0.05172 | 37.58 | 188.99 | 81.76 | 1.042 | 1.031 | 1.078 | 0.487 | 1.0392（9） | 1.3388（2） | 1.0443（9） |
| 3 | micn | 0.04019 | 0.06035 | 48.96 | 286.30 | 88.58 | 1.329 | 1.372 | 1.445 | 0.336 | 1.3114（14） | 1.4205（3） | 1.3740（14） |
| 4 | timesnet | 0.0448 | 0.06651 | 53.22 | 295.04 | 89.91 | 1.425 | 1.632 | 1.502 | 0.347 | 1.4033（16） | 1.5279（4） | 1.5409（16） |
| 5 | itransformer_s_revin_res_ffn_bottleneck | 0.02911 | 0.05124 | 36.65 | 177.20 | 80.73 | 1.014 | 1.006 | 1.027 | 0.750 | 1.0121（1） | 1.5849（5） | 1.0130（1） |
| 6 | itransformer_s_revin_res_ar_channel | 0.0295 | 0.05153 | 37.48 | 193.95 | 81.17 | 1.035 | 1.015 | 1.063 | 0.756 | 1.0297（5） | 1.6059（6） | 1.0310（6） |
| 7 | tcn | 0.03743 | 0.05796 | 43.22 | 221.48 | 88.19 | 1.220 | 1.285 | 1.291 | 0.629 | 1.2175（12） | 1.6414（7） | 1.2663（12） |
| 8 | seq2seq_lstm | 0.04043 | 0.06399 | 46.79 | 232.65 | 88.21 | 1.308 | 1.390 | 1.427 | 0.572 | 1.2969（13） | 1.6539（8） | 1.3723（13） |
| 9 | lstm | 0.04191 | 0.06336 | 54.70 | 268.91 | 89.12 | 1.482 | 1.484 | 1.789 | 0.458 | 1.4496（17） | 1.6674（9） | 1.5473（17） |
| 10 | itransformer_s_revin_res_ffn_glu | 0.0298 | 0.05217 | 37.84 | 194.03 | 81.06 | 1.042 | 1.030 | 1.077 | 0.825 | 1.0363（8） | 1.6831（10） | 1.0432（8） |
| 11 | itransformer_s_revin_res_gnn_control | 0.02944 | 0.05158 | 37.28 | 186.92 | 80.95 | 1.026 | 1.005 | 1.045 | 0.863 | 1.0224（2） | 1.7084（11） | 1.0202（2） |
| 12 | itransformer_s_revin_res_ffn_shared | 0.0294 | 0.05147 | 37.25 | 189.61 | 81.33 | 1.033 | 1.015 | 1.048 | 0.960 | 1.0283（3） | 1.8125（12） | 1.0273（3） |
| 13 | itransformer_s_revin_res_ar_input | 0.0302 | 0.0521 | 39.41 | 217.37 | 81.57 | 1.071 | 1.043 | 1.133 | 0.947 | 1.0608（10） | 1.8288（13） | 1.0708（10） |
| 14 | itransformer_s_revin_res_ar_scalar | 0.0295 | 0.05153 | 37.47 | 193.78 | 81.16 | 1.035 | 1.014 | 1.062 | 1.019 | 1.0295（4） | 1.8750（14） | 1.0307（5） |
| 15 | itransformer_s_revin_res_gnn | 0.02965 | 0.05164 | 37.79 | 192.37 | 81.20 | 1.036 | 1.010 | 1.059 | 1.057 | 1.0309（7） | 1.9129（15） | 1.0280（4） |
| 16 | itransformer_s_revin_res | 0.02951 | 0.05153 | 37.49 | 193.99 | 81.17 | 1.035 | 1.015 | 1.063 | 1.076 | 1.0299（6） | 1.9336（16） | 1.0311（7） |
| 17 | itransformer_s_revin_res_tcn | 0.03113 | 0.05278 | 42.54 | 253.28 | 82.09 | 1.128 | 1.056 | 1.249 | 1.104 | 1.1095（11） | 2.0284（17） | 1.1186（11） |
| 18 | itransformer | 0.04423 | 0.07983 | 63.02 | 441.65 | 86.94 | 1.623 | 1.580 | 2.207 | 0.763 | 1.5467（19） | 2.0816（18） | 1.7241（19） |
| 19 | transformer | 0.04593 | 0.06844 | 56.99 | 328.92 | 90.89 | 1.497 | 1.613 | 1.677 | 0.895 | 1.4723（18） | 2.1391（19） | 1.5907（18） |

## 相对两个基准模型的评分提升分析

### direct 模式：相对基准 `itransformer` 的评分提升

- 基准 `itransformer`：精度评分 1.0486（第12）、宏观评分 1.0564（第12）、综合评分 1.0835（第11）。
- 提升百分比 = (基准评分 − 模型评分) / 基准评分 × 100%；正值表示提升（评分更低），"—" 表示未优于基准。

| 模型 | 精度评分 | 精度提升 | 宏观评分 | 宏观提升 | 综合评分 | 综合提升 |
|---|---:|---:|---:|---:|---:|---:|
| itransformer_s_revin_res_gnn_only | 1.0183 | +2.88% | 1.0249 | +2.98% | 1.0193 | +5.93% |
| itransformer_s_revin_res | 1.0073 | +3.94% | 1.0105 | +4.34% | 1.0290 | +5.03% |
| itransformer_s_revin_res_ffn_bottleneck | 1.0125 | +3.44% | 1.0185 | +3.58% | 1.0458 | +3.48% |
| itransformer_s_revin_res_ar_channel | 1.0071 | +3.96% | 1.0103 | +4.36% | 1.0487 | +3.22% |
| itransformer_s_revin_res_gnn_control | 1.0044 | +4.21% | 1.0066 | +4.71% | 1.0492 | +3.17% |
| itransformer_s_revin_res_ar_scalar | 1.0071 | +3.96% | 1.0102 | +4.37% | 1.0505 | +3.05% |
| itransformer_s_revin_res_ffn_glu | 1.0092 | +3.76% | 1.0130 | +4.11% | 1.0557 | +2.57% |
| itransformer_s_revin_res_ffn_shared | 1.0089 | +3.78% | 1.0127 | +4.14% | 1.0573 | +2.42% |
| itransformer_s_revin_res_gnn | 1.0082 | +3.85% | 1.0099 | +4.40% | 1.0650 | +1.71% |
| itransformer_s_revin_res_ar_input | 1.0073 | +3.94% | 1.0105 | +4.34% | 1.0668 | +1.54% |
| itransformer_s_revin_res_tcn | 1.0241 | +2.33% | 1.0342 | +2.10% | 1.0888 | — |

- 精度评分较基准提升：11 个模型（itransformer_s_revin_res_gnn_control、itransformer_s_revin_res_ar_scalar、itransformer_s_revin_res_ar_channel、itransformer_s_revin_res、itransformer_s_revin_res_ar_input、itransformer_s_revin_res_gnn、itransformer_s_revin_res_ffn_shared、itransformer_s_revin_res_ffn_glu、itransformer_s_revin_res_ffn_bottleneck、itransformer_s_revin_res_gnn_only、itransformer_s_revin_res_tcn）
- 宏观评分较基准提升：11 个模型（itransformer_s_revin_res_gnn_control、itransformer_s_revin_res_gnn、itransformer_s_revin_res_ar_scalar、itransformer_s_revin_res_ar_channel、itransformer_s_revin_res_ar_input、itransformer_s_revin_res、itransformer_s_revin_res_ffn_shared、itransformer_s_revin_res_ffn_glu、itransformer_s_revin_res_ffn_bottleneck、itransformer_s_revin_res_gnn_only、itransformer_s_revin_res_tcn）
- 综合评分较基准提升：10 个模型（itransformer_s_revin_res_gnn_only、itransformer_s_revin_res、itransformer_s_revin_res_ffn_bottleneck、itransformer_s_revin_res_ar_channel、itransformer_s_revin_res_gnn_control、itransformer_s_revin_res_ar_scalar、itransformer_s_revin_res_ffn_glu、itransformer_s_revin_res_ffn_shared、itransformer_s_revin_res_gnn、itransformer_s_revin_res_ar_input）

### direct 模式：相对基准 `itransformer_s_revin_res` 的评分提升

- 基准 `itransformer_s_revin_res`：精度评分 1.0073（第4）、宏观评分 1.0105（第6）、综合评分 1.0290（第2）。
- 提升百分比 = (基准评分 − 模型评分) / 基准评分 × 100%；正值表示提升（评分更低），"—" 表示未优于基准。

| 模型 | 精度评分 | 精度提升 | 宏观评分 | 宏观提升 | 综合评分 | 综合提升 |
|---|---:|---:|---:|---:|---:|---:|
| itransformer_s_revin_res_gnn_only | 1.0183 | — | 1.0249 | — | 1.0193 | +0.94% |
| itransformer_s_revin_res_ar_channel | 1.0071 | +0.02% | 1.0103 | +0.02% | 1.0487 | — |
| itransformer_s_revin_res_gnn_control | 1.0044 | +0.29% | 1.0066 | +0.39% | 1.0492 | — |
| itransformer_s_revin_res_ar_scalar | 1.0071 | +0.02% | 1.0102 | +0.03% | 1.0505 | — |
| itransformer_s_revin_res_gnn | 1.0082 | — | 1.0099 | +0.07% | 1.0650 | — |
| itransformer_s_revin_res_ar_input | 1.0073 | — | 1.0105 | +0.00% | 1.0668 | — |

- 精度评分较基准提升：3 个模型（itransformer_s_revin_res_gnn_control、itransformer_s_revin_res_ar_scalar、itransformer_s_revin_res_ar_channel）
- 宏观评分较基准提升：5 个模型（itransformer_s_revin_res_gnn_control、itransformer_s_revin_res_gnn、itransformer_s_revin_res_ar_scalar、itransformer_s_revin_res_ar_channel、itransformer_s_revin_res_ar_input）
- 综合评分较基准提升：1 个模型（itransformer_s_revin_res_gnn_only）

### rolling 模式：相对基准 `itransformer` 的评分提升

- 基准 `itransformer`：精度评分 1.5467（第19）、宏观评分 1.7241（第19）、综合评分 2.0816（第18）。
- 提升百分比 = (基准评分 − 模型评分) / 基准评分 × 100%；正值表示提升（评分更低），"—" 表示未优于基准。

| 模型 | 精度评分 | 精度提升 | 宏观评分 | 宏观提升 | 综合评分 | 综合提升 |
|---|---:|---:|---:|---:|---:|---:|
| rnn | 1.3435 | +13.14% | 1.4239 | +17.41% | 1.3006 | +37.52% |
| itransformer_s_revin_res_gnn_only | 1.0392 | +32.81% | 1.0443 | +39.43% | 1.3388 | +35.68% |
| micn | 1.3114 | +15.21% | 1.3740 | +20.31% | 1.4205 | +31.76% |
| timesnet | 1.4033 | +9.27% | 1.5409 | +10.63% | 1.5279 | +26.60% |
| itransformer_s_revin_res_ffn_bottleneck | 1.0121 | +34.56% | 1.0130 | +41.25% | 1.5849 | +23.86% |
| itransformer_s_revin_res_ar_channel | 1.0297 | +33.42% | 1.0310 | +40.20% | 1.6059 | +22.85% |
| tcn | 1.2175 | +21.28% | 1.2663 | +26.55% | 1.6414 | +21.15% |
| seq2seq_lstm | 1.2969 | +16.15% | 1.3723 | +20.40% | 1.6539 | +20.55% |
| lstm | 1.4496 | +6.28% | 1.5473 | +10.26% | 1.6674 | +19.90% |
| itransformer_s_revin_res_ffn_glu | 1.0363 | +33.00% | 1.0432 | +39.49% | 1.6831 | +19.15% |
| itransformer_s_revin_res_gnn_control | 1.0224 | +33.89% | 1.0202 | +40.83% | 1.7084 | +17.93% |
| itransformer_s_revin_res_ffn_shared | 1.0283 | +33.51% | 1.0273 | +40.41% | 1.8125 | +12.93% |
| itransformer_s_revin_res_ar_input | 1.0608 | +31.42% | 1.0708 | +37.89% | 1.8288 | +12.14% |
| itransformer_s_revin_res_ar_scalar | 1.0295 | +33.43% | 1.0307 | +40.22% | 1.8750 | +9.93% |
| itransformer_s_revin_res_gnn | 1.0309 | +33.35% | 1.0280 | +40.37% | 1.9129 | +8.10% |
| itransformer_s_revin_res | 1.0299 | +33.41% | 1.0311 | +40.20% | 1.9336 | +7.11% |
| itransformer_s_revin_res_tcn | 1.1095 | +28.27% | 1.1186 | +35.12% | 2.0284 | +2.55% |
| transformer | 1.4723 | +4.81% | 1.5907 | +7.74% | 2.1391 | — |

- 精度评分较基准提升：18 个模型（itransformer_s_revin_res_ffn_bottleneck、itransformer_s_revin_res_gnn_control、itransformer_s_revin_res_ffn_shared、itransformer_s_revin_res_ar_scalar、itransformer_s_revin_res_ar_channel、itransformer_s_revin_res、itransformer_s_revin_res_gnn、itransformer_s_revin_res_ffn_glu、itransformer_s_revin_res_gnn_only、itransformer_s_revin_res_ar_input、itransformer_s_revin_res_tcn、tcn、seq2seq_lstm、micn、rnn、timesnet、lstm、transformer）
- 宏观评分较基准提升：18 个模型（itransformer_s_revin_res_ffn_bottleneck、itransformer_s_revin_res_gnn_control、itransformer_s_revin_res_ffn_shared、itransformer_s_revin_res_gnn、itransformer_s_revin_res_ar_scalar、itransformer_s_revin_res_ar_channel、itransformer_s_revin_res、itransformer_s_revin_res_ffn_glu、itransformer_s_revin_res_gnn_only、itransformer_s_revin_res_ar_input、itransformer_s_revin_res_tcn、tcn、seq2seq_lstm、micn、rnn、timesnet、lstm、transformer）
- 综合评分较基准提升：17 个模型（rnn、itransformer_s_revin_res_gnn_only、micn、timesnet、itransformer_s_revin_res_ffn_bottleneck、itransformer_s_revin_res_ar_channel、tcn、seq2seq_lstm、lstm、itransformer_s_revin_res_ffn_glu、itransformer_s_revin_res_gnn_control、itransformer_s_revin_res_ffn_shared、itransformer_s_revin_res_ar_input、itransformer_s_revin_res_ar_scalar、itransformer_s_revin_res_gnn、itransformer_s_revin_res、itransformer_s_revin_res_tcn）

### rolling 模式：相对基准 `itransformer_s_revin_res` 的评分提升

- 基准 `itransformer_s_revin_res`：精度评分 1.0299（第6）、宏观评分 1.0311（第7）、综合评分 1.9336（第16）。
- 提升百分比 = (基准评分 − 模型评分) / 基准评分 × 100%；正值表示提升（评分更低），"—" 表示未优于基准。

| 模型 | 精度评分 | 精度提升 | 宏观评分 | 宏观提升 | 综合评分 | 综合提升 |
|---|---:|---:|---:|---:|---:|---:|
| rnn | 1.3435 | — | 1.4239 | — | 1.3006 | +32.73% |
| itransformer_s_revin_res_gnn_only | 1.0392 | — | 1.0443 | — | 1.3388 | +30.76% |
| micn | 1.3114 | — | 1.3740 | — | 1.4205 | +26.54% |
| timesnet | 1.4033 | — | 1.5409 | — | 1.5279 | +20.98% |
| itransformer_s_revin_res_ffn_bottleneck | 1.0121 | +1.73% | 1.0130 | +1.76% | 1.5849 | +18.03% |
| itransformer_s_revin_res_ar_channel | 1.0297 | +0.02% | 1.0310 | +0.01% | 1.6059 | +16.95% |
| tcn | 1.2175 | — | 1.2663 | — | 1.6414 | +15.11% |
| seq2seq_lstm | 1.2969 | — | 1.3723 | — | 1.6539 | +14.47% |
| lstm | 1.4496 | — | 1.5473 | — | 1.6674 | +13.76% |
| itransformer_s_revin_res_ffn_glu | 1.0363 | — | 1.0432 | — | 1.6831 | +12.96% |
| itransformer_s_revin_res_gnn_control | 1.0224 | +0.72% | 1.0202 | +1.06% | 1.7084 | +11.64% |
| itransformer_s_revin_res_ffn_shared | 1.0283 | +0.15% | 1.0273 | +0.36% | 1.8125 | +6.26% |
| itransformer_s_revin_res_ar_input | 1.0608 | — | 1.0708 | — | 1.8288 | +5.42% |
| itransformer_s_revin_res_ar_scalar | 1.0295 | +0.03% | 1.0307 | +0.04% | 1.8750 | +3.03% |
| itransformer_s_revin_res_gnn | 1.0309 | — | 1.0280 | +0.29% | 1.9129 | +1.07% |

- 精度评分较基准提升：5 个模型（itransformer_s_revin_res_ffn_bottleneck、itransformer_s_revin_res_gnn_control、itransformer_s_revin_res_ffn_shared、itransformer_s_revin_res_ar_scalar、itransformer_s_revin_res_ar_channel）
- 宏观评分较基准提升：6 个模型（itransformer_s_revin_res_ffn_bottleneck、itransformer_s_revin_res_gnn_control、itransformer_s_revin_res_ffn_shared、itransformer_s_revin_res_gnn、itransformer_s_revin_res_ar_scalar、itransformer_s_revin_res_ar_channel）
- 综合评分较基准提升：15 个模型（rnn、itransformer_s_revin_res_gnn_only、micn、timesnet、itransformer_s_revin_res_ffn_bottleneck、itransformer_s_revin_res_ar_channel、tcn、seq2seq_lstm、lstm、itransformer_s_revin_res_ffn_glu、itransformer_s_revin_res_gnn_control、itransformer_s_revin_res_ffn_shared、itransformer_s_revin_res_ar_input、itransformer_s_revin_res_ar_scalar、itransformer_s_revin_res_gnn）
---

## 附录：SML 三数据集逐数据集表 A / 表 B（摘自 `H60_模型改进汇报.md` 5.7–5.9 节）

#### 5.7 `sml_machine-1-1`

**表 A：基础指标（原始值）**

| 模式 | 模型 | MAE | RMSE | MAPE | P95-APE | ER5% |
|---|---|---:|---:|---:|---:|---:|
| direct | itransformer_s_revin_res_gnn_control | 0.01974 | 0.03887 | 19.11 | 59.16 | 70.7 |
| direct | itransformer_s_revin_res_ar_scalar | 0.01975 | 0.03885 | 19.11 | 59.23 | 70.78 |
| direct | itransformer_s_revin_res_ar_channel | 0.01975 | 0.03885 | 19.11 | 59.23 | 70.78 |
| direct | itransformer_s_revin_res | 0.01976 | 0.03885 | 19.12 | 59.25 | 70.79 |
| direct | itransformer_s_revin_res_ffn_shared | 0.01975 | 0.0388 | 19.14 | 59.23 | 70.88 |
| direct | itransformer_s_revin_res_gnn | 0.01976 | 0.03891 | 19.13 | 59.27 | 70.76 |
| direct | itransformer_s_revin_res_ffn_glu | 0.01976 | 0.03885 | 19.14 | 59.39 | 70.76 |
| direct | itransformer_s_revin_res_ar_input | 0.01981 | 0.0389 | 19.13 | 59.4 | 70.74 |
| direct | itransformer_s_revin_res_tcn | 0.01982 | 0.03886 | 19.25 | 59.13 | 71.07 |
| direct | itransformer_s_revin_res_ffn_bottleneck | 0.01996 | 0.03902 | 19.33 | 59.87 | 71.1 |
| direct | itransformer_s_revin_res_gnn_only | 0.0203 | 0.03947 | 19.79 | 61.13 | 71.58 |
| direct | itransformer | 0.02123 | 0.04099 | 19.85 | 60.41 | 74.17 |
| direct | transformer | 0.02858 | 0.0484 | 29.64 | 112.3 | 81.52 |
| direct | timesnet | 0.02963 | 0.04666 | 33.34 | 119.9 | 83.89 |
| direct | tcn | 0.03068 | 0.0506 | 33.35 | 116.7 | 83.42 |
| direct | rnn | 0.02973 | 0.04749 | 33.53 | 129.8 | 83.27 |
| direct | micn | 0.03064 | 0.04677 | 36.13 | 140.6 | 83.6 |
| direct | lstm | 0.03406 | 0.05364 | 37.84 | 145.6 | 83.61 |
| direct | seq2seq_lstm | 0.03937 | 0.05752 | 46.8 | 162.3 | 85.4 |
| rolling | itransformer_s_revin_res_gnn_control | 0.01981 | 0.03889 | 19.67 | 62.76 | 70.78 |
| rolling | itransformer_s_revin_res_gnn | 0.01991 | 0.03891 | 19.79 | 62.85 | 71.21 |
| rolling | itransformer_s_revin_res_ar_channel | 0.01993 | 0.03902 | 19.8 | 63.33 | 71.1 |
| rolling | itransformer_s_revin_res_ar_scalar | 0.01993 | 0.03902 | 19.8 | 63.34 | 71.09 |
| rolling | itransformer_s_revin_res | 0.01994 | 0.03902 | 19.81 | 63.37 | 71.1 |
| rolling | itransformer_s_revin_res_ar_input | 0.02001 | 0.03908 | 19.9 | 63.69 | 71.31 |
| rolling | itransformer_s_revin_res_ffn_glu | 0.02015 | 0.03914 | 20.01 | 63.83 | 71.17 |
| rolling | itransformer_s_revin_res_ffn_bottleneck | 0.02009 | 0.03898 | 20.04 | 64.24 | 71.41 |
| rolling | itransformer_s_revin_res_tcn | 0.02039 | 0.03927 | 20.21 | 63.97 | 71.94 |
| rolling | itransformer_s_revin_res_ffn_shared | 0.02025 | 0.03913 | 20.37 | 65.4 | 71.69 |
| rolling | itransformer_s_revin_res_gnn_only | 0.02115 | 0.03988 | 21.44 | 67.46 | 73.36 |
| rolling | tcn | 0.02641 | 0.04499 | 28.22 | 87.96 | 81.16 |
| rolling | micn | 0.02641 | 0.04531 | 27.36 | 90.74 | 80.72 |
| rolling | itransformer | 0.02946 | 0.05547 | 26.52 | 79.14 | 79.65 |
| rolling | timesnet | 0.02895 | 0.0497 | 29.69 | 95.08 | 82.59 |
| rolling | seq2seq_lstm | 0.02979 | 0.05269 | 29 | 103 | 80.57 |
| rolling | rnn | 0.03173 | 0.05166 | 30.56 | 102.2 | 84.71 |
| rolling | transformer | 0.0363 | 0.05624 | 30.28 | 91.46 | 88 |
| rolling | lstm | 0.03651 | 0.05484 | 43.99 | 173.5 | 83.81 |

**表 B：泛化性 / 鲁棒性 / 延迟**

| 模式 | 模型 | 泛化性 | 鲁棒性 | 延迟(ms) |
|---|---|---:|---:|---:|
| direct | itransformer_s_revin_res_gnn_control | 1.000 | 1.006 | 0.759 |
| direct | itransformer_s_revin_res_ar_scalar | 1.001 | 1.006 | 0.879 |
| direct | itransformer_s_revin_res_ar_channel | 1.001 | 1.006 | 0.721 |
| direct | itransformer_s_revin_res | 1.001 | 1.007 | 0.581 |
| direct | itransformer_s_revin_res_ffn_shared | 1.001 | 1.007 | 0.910 |
| direct | itransformer_s_revin_res_gnn | 1.002 | 1.001 | 0.823 |
| direct | itransformer_s_revin_res_ffn_glu | 1.002 | 1.005 | 0.737 |
| direct | itransformer_s_revin_res_ar_input | 1.003 | 1.006 | 0.871 |
| direct | itransformer_s_revin_res_tcn | 1.004 | 1.023 | 0.892 |
| direct | itransformer_s_revin_res_ffn_bottleneck | 1.009 | 1.020 | 0.644 |
| direct | itransformer_s_revin_res_gnn_only | 1.026 | 1.029 | 0.428 |
| direct | itransformer | 1.048 | 1.086 | 0.700 |
| direct | transformer | 1.460 | 1.424 | 0.697 |
| direct | timesnet | 1.533 | 1.494 | 0.420 |
| direct | tcn | 1.552 | 1.498 | 0.537 |
| direct | rnn | 1.572 | 1.454 | 0.767 |
| direct | micn | 1.642 | 1.490 | 0.435 |
| direct | lstm | 1.747 | 1.659 | 0.695 |
| direct | seq2seq_lstm | 1.976 | 1.887 | 7.935 |
| rolling | itransformer_s_revin_res_gnn_control | 1.000 | 1.000 | 0.882 |
| rolling | itransformer_s_revin_res_gnn | 1.004 | 1.007 | 1.017 |
| rolling | itransformer_s_revin_res_ar_channel | 1.006 | 1.006 | 0.716 |
| rolling | itransformer_s_revin_res_ar_scalar | 1.006 | 1.006 | 1.567 |
| rolling | itransformer_s_revin_res | 1.006 | 1.006 | 0.968 |
| rolling | itransformer_s_revin_res_ar_input | 1.010 | 1.015 | 0.937 |
| rolling | itransformer_s_revin_res_ffn_glu | 1.013 | 1.011 | 0.818 |
| rolling | itransformer_s_revin_res_ffn_bottleneck | 1.014 | 1.013 | 0.729 |
| rolling | itransformer_s_revin_res_tcn | 1.020 | 1.018 | 1.129 |
| rolling | itransformer_s_revin_res_ffn_shared | 1.024 | 1.016 | 1.416 |
| rolling | itransformer_s_revin_res_gnn_only | 1.059 | 1.043 | 0.536 |
| rolling | tcn | 1.295 | 1.277 | 0.595 |
| rolling | micn | 1.295 | 1.271 | 0.332 |
| rolling | itransformer | 1.330 | 1.459 | 0.743 |
| rolling | timesnet | 1.386 | 1.634 | 0.340 |
| rolling | seq2seq_lstm | 1.422 | 1.427 | 0.565 |
| rolling | rnn | 1.462 | 1.516 | 0.190 |
| rolling | transformer | 1.504 | 1.767 | 0.694 |
| rolling | lstm | 1.888 | 1.745 | 0.439 |

#### 5.8 `sml_machine-1-2`

**表 A：基础指标（原始值）**

| 模式 | 模型 | MAE | RMSE | MAPE | P95-APE | ER5% |
|---|---|---:|---:|---:|---:|---:|
| direct | itransformer_s_revin_res_gnn_control | 0.02718 | 0.05242 | 41.33 | 228.2 | 84.48 |
| direct | itransformer_s_revin_res_ar_channel | 0.02754 | 0.05274 | 41.43 | 229.6 | 84.77 |
| direct | itransformer_s_revin_res_ar_scalar | 0.02753 | 0.05274 | 41.43 | 229.7 | 84.77 |
| direct | itransformer_s_revin_res_gnn | 0.02725 | 0.05251 | 41.73 | 232.2 | 84.46 |
| direct | itransformer_s_revin_res | 0.02754 | 0.05274 | 41.45 | 229.9 | 84.77 |
| direct | itransformer_s_revin_res_ar_input | 0.02747 | 0.05262 | 41.42 | 231.3 | 84.8 |
| direct | itransformer_s_revin_res_ffn_glu | 0.02756 | 0.05268 | 41.63 | 232.6 | 84.8 |
| direct | itransformer_s_revin_res_ffn_shared | 0.02753 | 0.05275 | 41.61 | 233.1 | 84.74 |
| direct | itransformer_s_revin_res_ffn_bottleneck | 0.02756 | 0.05275 | 41.69 | 233.8 | 84.78 |
| direct | itransformer_s_revin_res_gnn_only | 0.0275 | 0.05308 | 42.37 | 236.2 | 84.04 |
| direct | itransformer_s_revin_res_tcn | 0.0279 | 0.05333 | 43.84 | 252.1 | 84.52 |
| direct | itransformer | 0.02746 | 0.05088 | 40.05 | 283.2 | 88.04 |
| direct | micn | 0.03212 | 0.0541 | 44.95 | 331.6 | 90.57 |
| direct | rnn | 0.03211 | 0.05462 | 45.73 | 349.6 | 90.38 |
| direct | transformer | 0.03347 | 0.05604 | 46.4 | 334.3 | 91.25 |
| direct | timesnet | 0.03401 | 0.0556 | 45.94 | 340.4 | 92.07 |
| direct | lstm | 0.03331 | 0.05603 | 47.19 | 348.7 | 90.67 |
| direct | tcn | 0.03571 | 0.05725 | 45.68 | 350.2 | 93.02 |
| direct | seq2seq_lstm | 0.03766 | 0.06102 | 56.38 | 390.2 | 92.08 |
| rolling | itransformer_s_revin_res_ffn_bottleneck | 0.02687 | 0.0533 | 40.99 | 251.7 | 83.3 |
| rolling | itransformer_s_revin_res_gnn_control | 0.02755 | 0.05359 | 42.75 | 280.5 | 84.45 |
| rolling | itransformer_s_revin_res_ffn_shared | 0.02757 | 0.05363 | 43.07 | 293.1 | 84.65 |
| rolling | itransformer_s_revin_res_gnn | 0.02773 | 0.05353 | 43.38 | 293.7 | 84.66 |
| rolling | itransformer_s_revin_res_gnn_only | 0.02786 | 0.05355 | 44.19 | 302.3 | 84.77 |
| rolling | itransformer_s_revin_res_ar_scalar | 0.02809 | 0.05384 | 44.08 | 304.5 | 84.87 |
| rolling | itransformer_s_revin_res_ar_channel | 0.02809 | 0.05384 | 44.11 | 305 | 84.87 |
| rolling | itransformer_s_revin_res | 0.0281 | 0.05385 | 44.11 | 305 | 84.88 |
| rolling | itransformer_s_revin_res_ffn_glu | 0.02868 | 0.05551 | 45.16 | 308.1 | 84.75 |
| rolling | itransformer_s_revin_res_ar_input | 0.02936 | 0.05494 | 48.04 | 366.8 | 85.61 |
| rolling | tcn | 0.03642 | 0.05872 | 45.95 | 346.2 | 91.91 |
| rolling | itransformer_s_revin_res_tcn | 0.0318 | 0.05679 | 56.05 | 459.5 | 86.42 |
| rolling | seq2seq_lstm | 0.0407 | 0.06526 | 56.24 | 385.7 | 92.46 |
| rolling | rnn | 0.04045 | 0.0664 | 57.89 | 384.6 | 92.81 |
| rolling | lstm | 0.04157 | 0.0666 | 63.64 | 391.9 | 92.38 |
| rolling | timesnet | 0.04522 | 0.0678 | 55.03 | 444.8 | 94.15 |
| rolling | micn | 0.04196 | 0.06305 | 60.99 | 512.8 | 92.76 |
| rolling | transformer | 0.04437 | 0.06947 | 73.83 | 599 | 92.97 |
| rolling | itransformer | 0.05747 | 0.1155 | 110.8 | 1013 | 90.8 |

**表 B：泛化性 / 鲁棒性 / 延迟**

| 模式 | 模型 | 泛化性 | 鲁棒性 | 延迟(ms) |
|---|---|---:|---:|---:|
| direct | itransformer_s_revin_res_gnn_control | 1.013 | 1.000 | 0.764 |
| direct | itransformer_s_revin_res_ar_channel | 1.020 | 1.011 | 0.713 |
| direct | itransformer_s_revin_res_ar_scalar | 1.020 | 1.011 | 0.696 |
| direct | itransformer_s_revin_res_gnn | 1.020 | 1.001 | 0.876 |
| direct | itransformer_s_revin_res | 1.020 | 1.011 | 0.587 |
| direct | itransformer_s_revin_res_ar_input | 1.020 | 1.013 | 0.847 |
| direct | itransformer_s_revin_res_ffn_glu | 1.023 | 1.017 | 0.828 |
| direct | itransformer_s_revin_res_ffn_shared | 1.024 | 1.014 | 0.692 |
| direct | itransformer_s_revin_res_ffn_bottleneck | 1.025 | 1.028 | 0.691 |
| direct | itransformer_s_revin_res_gnn_only | 1.030 | 1.020 | 0.408 |
| direct | itransformer_s_revin_res_tcn | 1.056 | 1.034 | 0.924 |
| direct | itransformer | 1.060 | 1.020 | 0.680 |
| direct | micn | 1.180 | 1.188 | 0.388 |
| direct | rnn | 1.201 | 1.186 | 0.901 |
| direct | transformer | 1.208 | 1.236 | 1.382 |
| direct | timesnet | 1.216 | 1.272 | 0.442 |
| direct | lstm | 1.222 | 1.221 | 0.507 |
| direct | tcn | 1.244 | 1.311 | 0.546 |
| direct | seq2seq_lstm | 1.360 | 1.370 | 7.959 |
| rolling | itransformer_s_revin_res_ffn_bottleneck | 1.000 | 1.003 | 0.728 |
| rolling | itransformer_s_revin_res_gnn_control | 1.040 | 1.001 | 0.858 |
| rolling | itransformer_s_revin_res_ffn_shared | 1.053 | 1.008 | 0.731 |
| rolling | itransformer_s_revin_res_gnn | 1.055 | 1.004 | 0.968 |
| rolling | itransformer_s_revin_res_gnn_only | 1.068 | 1.047 | 0.458 |
| rolling | itransformer_s_revin_res_ar_scalar | 1.072 | 1.016 | 0.750 |
| rolling | itransformer_s_revin_res_ar_channel | 1.072 | 1.016 | 0.801 |
| rolling | itransformer_s_revin_res | 1.072 | 1.016 | 1.266 |
| rolling | itransformer_s_revin_res_ffn_glu | 1.090 | 1.052 | 0.804 |
| rolling | itransformer_s_revin_res_ar_input | 1.156 | 1.080 | 0.962 |
| rolling | tcn | 1.211 | 1.347 | 0.643 |
| rolling | itransformer_s_revin_res_tcn | 1.296 | 1.112 | 1.150 |
| rolling | seq2seq_lstm | 1.351 | 1.490 | 0.571 |
| rolling | rnn | 1.361 | 1.501 | 0.188 |
| rolling | lstm | 1.403 | 1.531 | 0.447 |
| rolling | timesnet | 1.439 | 1.717 | 0.314 |
| rolling | micn | 1.476 | 1.545 | 0.335 |
| rolling | transformer | 1.650 | 1.630 | 1.284 |
| rolling | itransformer | 2.425 | 2.162 | 0.830 |

#### 5.9 `sml_machine-2-1`

**表 A：基础指标（原始值）**

| 模式 | 模型 | MAE | RMSE | MAPE | P95-APE | ER5% |
|---|---|---:|---:|---:|---:|---:|
| direct | itransformer_s_revin_res_gnn_control | 0.03796 | 0.05999 | 42.22 | 174.6 | 86.27 |
| direct | itransformer_s_revin_res_ar_input | 0.03788 | 0.05996 | 42.16 | 175.8 | 86.19 |
| direct | itransformer_s_revin_res_ar_scalar | 0.03788 | 0.06002 | 42.28 | 176.2 | 86.21 |
| direct | itransformer_s_revin_res_ar_channel | 0.03788 | 0.06002 | 42.29 | 176.3 | 86.21 |
| direct | itransformer_s_revin_res | 0.03789 | 0.06003 | 42.31 | 176.3 | 86.21 |
| direct | itransformer_s_revin_res_ffn_shared | 0.03787 | 0.06005 | 42.35 | 177.6 | 86.19 |
| direct | itransformer_s_revin_res_ffn_glu | 0.03803 | 0.06006 | 42.48 | 176.8 | 86.31 |
| direct | itransformer_s_revin_res_gnn | 0.03806 | 0.06006 | 42.5 | 177.4 | 86.33 |
| direct | itransformer_s_revin_res_ffn_bottleneck | 0.03811 | 0.0601 | 42.67 | 177.3 | 86.36 |
| direct | itransformer_s_revin_res_gnn_only | 0.03833 | 0.06031 | 42.87 | 176.6 | 86.47 |
| direct | itransformer_s_revin_res_tcn | 0.03819 | 0.06061 | 43.48 | 186.8 | 86.45 |
| direct | itransformer | 0.03886 | 0.05941 | 42.65 | 187.5 | 89.1 |
| direct | micn | 0.044 | 0.06438 | 51.51 | 201.2 | 90.87 |
| direct | rnn | 0.04479 | 0.06607 | 52.64 | 214 | 90.96 |
| direct | tcn | 0.04705 | 0.06666 | 53.84 | 211.5 | 91.27 |
| direct | transformer | 0.04561 | 0.06638 | 53.49 | 221.6 | 91.02 |
| direct | timesnet | 0.04767 | 0.0685 | 53.13 | 209.2 | 91.65 |
| direct | lstm | 0.04735 | 0.06997 | 53.15 | 213.8 | 91.66 |
| direct | seq2seq_lstm | 0.04728 | 0.07017 | 54.89 | 230.2 | 91.05 |
| rolling | itransformer_s_revin_res_gnn_only | 0.04012 | 0.06173 | 47.13 | 197.2 | 87.16 |
| rolling | itransformer_s_revin_res_ffn_shared | 0.04038 | 0.06165 | 48.3 | 210.3 | 87.66 |
| rolling | itransformer_s_revin_res_ffn_glu | 0.04057 | 0.06187 | 48.35 | 210.2 | 87.26 |
| rolling | itransformer_s_revin_res_ar_scalar | 0.04048 | 0.06174 | 48.51 | 213.5 | 87.54 |
| rolling | itransformer_s_revin_res_ar_channel | 0.04047 | 0.06173 | 48.52 | 213.6 | 87.54 |
| rolling | itransformer_s_revin_res | 0.04048 | 0.06173 | 48.53 | 213.6 | 87.54 |
| rolling | itransformer_s_revin_res_ffn_bottleneck | 0.04036 | 0.06144 | 48.92 | 215.6 | 87.5 |
| rolling | itransformer_s_revin_res_gnn_control | 0.04097 | 0.06228 | 49.42 | 217.5 | 87.6 |
| rolling | itransformer_s_revin_res_gnn | 0.0413 | 0.06249 | 50.21 | 220.6 | 87.74 |
| rolling | itransformer_s_revin_res_ar_input | 0.04122 | 0.06228 | 50.3 | 221.6 | 87.78 |
| rolling | itransformer_s_revin_res_tcn | 0.04121 | 0.06227 | 51.36 | 236.4 | 87.9 |
| rolling | itransformer | 0.04574 | 0.06857 | 51.74 | 232.5 | 90.36 |
| rolling | seq2seq_lstm | 0.0508 | 0.07403 | 55.13 | 209.3 | 91.6 |
| rolling | tcn | 0.04946 | 0.07018 | 55.49 | 230.3 | 91.49 |
| rolling | lstm | 0.04766 | 0.06864 | 56.46 | 241.3 | 91.17 |
| rolling | micn | 0.05221 | 0.07268 | 58.53 | 255.4 | 92.25 |
| rolling | rnn | 0.0551 | 0.07933 | 58.91 | 240.9 | 91.74 |
| rolling | transformer | 0.05713 | 0.0796 | 66.86 | 296.3 | 91.7 |
| rolling | timesnet | 0.06022 | 0.08205 | 74.94 | 345.3 | 93 |

**表 B：泛化性 / 鲁棒性 / 延迟**

| 模式 | 模型 | 泛化性 | 鲁棒性 | 延迟(ms) |
|---|---|---:|---:|---:|
| direct | itransformer_s_revin_res_gnn_control | 1.003 | 1.003 | 0.743 |
| direct | itransformer_s_revin_res_ar_input | 1.003 | 1.000 | 0.871 |
| direct | itransformer_s_revin_res_ar_scalar | 1.005 | 1.000 | 0.657 |
| direct | itransformer_s_revin_res_ar_channel | 1.005 | 1.000 | 0.758 |
| direct | itransformer_s_revin_res | 1.005 | 1.000 | 0.582 |
| direct | itransformer_s_revin_res_ffn_shared | 1.007 | 1.001 | 0.738 |
| direct | itransformer_s_revin_res_ffn_glu | 1.007 | 1.003 | 0.735 |
| direct | itransformer_s_revin_res_gnn | 1.008 | 1.005 | 0.842 |
| direct | itransformer_s_revin_res_ffn_bottleneck | 1.010 | 1.009 | 0.660 |
| direct | itransformer_s_revin_res_gnn_only | 1.012 | 1.011 | 0.445 |
| direct | itransformer_s_revin_res_tcn | 1.027 | 1.015 | 0.862 |
| direct | itransformer | 1.029 | 1.029 | 0.685 |
| direct | micn | 1.135 | 1.156 | 0.505 |
| direct | rnn | 1.165 | 1.178 | 0.735 |
| direct | tcn | 1.182 | 1.235 | 0.683 |
| direct | transformer | 1.183 | 1.185 | 0.714 |
| direct | timesnet | 1.187 | 1.271 | 0.442 |
| direct | lstm | 1.195 | 1.229 | 0.504 |
| direct | seq2seq_lstm | 1.221 | 1.233 | 8.595 |
| rolling | itransformer_s_revin_res_gnn_only | 1.001 | 1.004 | 0.466 |
| rolling | itransformer_s_revin_res_ffn_shared | 1.021 | 1.021 | 0.733 |
| rolling | itransformer_s_revin_res_ffn_glu | 1.022 | 1.025 | 0.854 |
| rolling | itransformer_s_revin_res_ar_scalar | 1.026 | 1.021 | 0.741 |
| rolling | itransformer_s_revin_res_ar_channel | 1.026 | 1.022 | 0.752 |
| rolling | itransformer_s_revin_res | 1.026 | 1.022 | 0.995 |
| rolling | itransformer_s_revin_res_ffn_bottleneck | 1.028 | 1.002 | 0.793 |
| rolling | itransformer_s_revin_res_gnn_control | 1.038 | 1.016 | 0.850 |
| rolling | itransformer_s_revin_res_gnn | 1.047 | 1.018 | 1.185 |
| rolling | itransformer_s_revin_res_ar_input | 1.048 | 1.035 | 0.943 |
| rolling | itransformer_s_revin_res_tcn | 1.068 | 1.038 | 1.033 |
| rolling | itransformer | 1.114 | 1.118 | 0.717 |
| rolling | seq2seq_lstm | 1.151 | 1.253 | 0.578 |
| rolling | tcn | 1.154 | 1.231 | 0.650 |
| rolling | lstm | 1.155 | 1.177 | 0.488 |
| rolling | micn | 1.216 | 1.299 | 0.341 |
| rolling | rnn | 1.238 | 1.355 | 0.187 |
| rolling | transformer | 1.339 | 1.441 | 0.707 |
| rolling | timesnet | 1.449 | 1.546 | 0.387 |
