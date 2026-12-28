# iTransformer 变体离线运行结果汇总

| 模式 | 模型 | 数据集 | MAE | RMSE | MAPE | P95-APE | ER5% | 延迟(ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| direct | revin_weighted | mianyang | 3.324 | 15.42 | 1.767 | 3.949 | 3.249 | 0.881 |
| direct | revin_robust | mianyang | nan | nan | nan | nan | 0 | 1.227 |
| direct | revin_scale_recovery | mianyang | 3.308 | 15.43 | 1.766 | 3.928 | 3.242 | 0.984 |
| direct | revin_last | mianyang | 3.322 | 15.47 | 1.765 | 3.946 | 3.273 | 0.842 |
| direct | revin_adaptive | mianyang | 3.319 | 15.47 | 1.762 | 3.959 | 3.288 | 1.307 |
