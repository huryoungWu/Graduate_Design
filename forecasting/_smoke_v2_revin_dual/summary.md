# iTransformer 变体离线运行结果汇总

| 模式 | 模型 | 数据集 | MAE | RMSE | MAPE | P95-APE | ER5% | 延迟(ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| direct | revin_dual | psm | 0.01623 | 0.02462 | 7.091 | 21.86 | 33.52 | 1.123 |
| direct | revin_dual_mstcn | psm | 0.01621 | 0.02459 | 7.103 | 21.9 | 33.47 | 1.346 |
| direct | revin_dual_multiscale | psm | 0.01619 | 0.02456 | 7.131 | 22.15 | 33.58 | 1.329 |
| direct | revin_dual_delta | psm | 0.01623 | 0.02462 | 7.089 | 21.84 | 33.51 | 1.110 |
| direct | revin_dual_local_global | psm | 0.01615 | 0.02451 | 7.077 | 22.04 | 33.53 | 1.226 |
| direct | revin_dual_graph | psm | 0.01621 | 0.02459 | 7.087 | 21.85 | 33.5 | 1.290 |
| direct | revin_dual_hybrid_loss | psm | 0.01622 | 0.0246 | 7.086 | 21.83 | 33.5 | 1.106 |
| direct | revin_dual_freq | psm | 0.0162 | 0.02458 | 7.086 | 21.92 | 33.45 | 1.184 |
| direct | revin_dual_hgate | psm | 0.01624 | 0.02464 | 7.117 | 22.05 | 33.54 | 1.107 |
