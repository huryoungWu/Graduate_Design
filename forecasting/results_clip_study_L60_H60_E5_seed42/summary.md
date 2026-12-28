# iTransformer 变体离线运行结果汇总

| 模式 | 模型 | 数据集 | MAE | RMSE | MAPE | P95-APE | ER5% | 延迟(ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| direct | revin_dual_hybrid_loss | psm | 0.01466 | 0.0234 | 6.3 | 19.46 | 29.64 | 1.114 |
| direct | revin_dual_hybrid_loss | swat | 2.259 | 4.005 | 2.856 | 4.28 | 5.795 | 1.405 |
| direct | revin_dual_hybrid_loss | mianyang | 3.273 | 15.23 | 1.772 | 3.913 | 3.217 | 1.445 |
| direct | revin_dual_hybrid_loss | wadi | 7.895 | 12.48 | 8.158 | 27.3 | 9.031 | 1.146 |
| direct | revin_dual_hybrid_loss | wuhan | 6.395 | 40.82 | 0.6039 | 1.097 | 0.6226 | 1.145 |
| direct | revin_dual_train_clip_only | psm | 0.01164 | 0.01794 | 6.253 | 18.23 | 28.6 | 1.081 |
| direct | revin_dual_train_clip_only | swat | 0.3267 | 1.512 | 1.961 | 2.849 | 2.349 | 1.006 |
| direct | revin_dual_train_clip_only | mianyang | 2.263 | 11.12 | 1.752 | 3.862 | 3.211 | 1.046 |
| direct | revin_dual_train_clip_only | wadi | 7.866 | 12.38 | 8.168 | 27.3 | 8.964 | 1.611 |
| direct | revin_dual_train_clip_only | wuhan | 6.349 | 40.55 | 0.5818 | 0.9047 | 0.5729 | 1.988 |
| direct | revin_dual_drift_recovery | psm | 0.01153 | 0.01765 | 5.976 | 17.89 | 28.31 | 1.257 |
| direct | revin_dual_drift_recovery | swat | 0.3254 | 1.456 | 1.849 | 1.978 | 2.036 | 1.226 |
| direct | revin_dual_drift_recovery | mianyang | 2.257 | 11.11 | 1.75 | 3.857 | 3.203 | 1.677 |
| direct | revin_dual_drift_recovery | wadi | 7.861 | 12.28 | 8.169 | 27.24 | 8.954 | 1.195 |
| direct | revin_dual_drift_recovery | wuhan | 6.322 | 40.69 | 0.5755 | 0.899 | 0.56 | 1.291 |
| direct | revin_dual_no_clip | psm | 0.0116 | 0.01776 | 6.068 | 17.9 | 28.51 | 1.241 |
| direct | revin_dual_no_clip | swat | 0.2942 | 1.496 | 1.956 | 2.841 | 2.362 | 1.122 |
| direct | revin_dual_no_clip | mianyang | 2.264 | 11.12 | 1.752 | 3.867 | 3.218 | 1.516 |
| direct | revin_dual_no_clip | wadi | 7.877 | 12.29 | 8.195 | 27.4 | 9.104 | 1.075 |
| direct | revin_dual_no_clip | wuhan | 7.077 | 45.23 | 0.6053 | 0.9829 | 0.6656 | 1.102 |
