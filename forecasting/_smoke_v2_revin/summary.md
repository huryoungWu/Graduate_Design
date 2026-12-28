# iTransformer 变体离线运行结果汇总

| 模式 | 模型 | 数据集 | MAE | RMSE | MAPE | P95-APE | ER5% | 延迟(ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| direct | itransformer_revin | psm | 0.01751 | 0.02626 | 7.572 | 24.67 | 36.32 | 0.867 |
| direct | revin_mstcn | psm | 0.01748 | 0.02623 | 7.55 | 24.65 | 36.25 | 1.136 |
| direct | revin_multiscale | psm | 0.01746 | 0.02616 | 7.656 | 25.23 | 36.43 | 1.137 |
| direct | revin_delta | psm | 0.01751 | 0.02626 | 7.568 | 24.65 | 36.34 | 0.850 |
| direct | revin_local_global | psm | 0.01768 | 0.02653 | 7.643 | 24.74 | 36.78 | 1.115 |
| direct | revin_graph | psm | 0.01747 | 0.02622 | 7.553 | 24.64 | 36.24 | 1.048 |
| direct | revin_hybrid_loss | psm | 0.0175 | 0.02625 | 7.564 | 24.67 | 36.3 | 0.862 |
| direct | revin_freq | psm | 0.01748 | 0.02622 | 7.551 | 24.66 | 36.3 | 0.961 |
