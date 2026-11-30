# anomaly_detection —— 异常检测包

独立实现，不 import `forecasting/` 或仓库旧代码。严格 3 个代码文件：

| 文件 | 作用 |
|---|---|
| `data.py` | 10 个 clean 数据集预处理、缓存、12 步对齐、tail_z |
| `models.py` | 22 个检测器 + 训练/推理 + CLI |
| `thresholds.py` | 0=静态 Normal99，1..6=动态方案；评估与汇总 |

## 分类（结果目录，不放代码）

```text
statistical/pointwise_density/{copod_raw,ecod,hbos}/<dataset>/
traditional_ml/pointwise_isolation/{isolation_forest,lof,ocsvm}/<dataset>/
deep_learning/prediction_based/{transformer,lstm,tcn,micn,moderntcn,itransformer}_forecast/<dataset>/
deep_learning/reconstruction_based/{ae,vae,usad}/<dataset>/
deep_learning/association_based/{anomaly_transformer,dcdetector,sbt}/<dataset>/
hybrid/multi_evidence/{copod_tcn_whiten,copod_micn_whiten,copod_setcn_whiten,copod_moderntcn_whiten}/<dataset>/
```

## 阈值模式

| mode | 方案 |
|---:|---|
| 0 | 静态 Normal99（默认） |
| 1 | raw rolling quantile |
| 2 | freeze |
| 3 | normal buffer |
| 4 | clip |
| 5 | hysteresis（状态机告警） |
| 6 | fallback |

`window_h ∈ {1,6,24}`；动态阈值只使用 t-1 及之前分数，热身回退 Normal99。
`W = round(window_h * 3600 / sampling_seconds)`，`min_periods = max(2, min(60, W//10))`。

## 指标

- 检测：P / R / F1 / PA-F1 / AUC / FPR（严格 `>`）；static、val-selected、oracle 三口径。
- 鲁棒性：18 个动态方案（1..6 × 1/6/24h）F1 的 min/max/std、F1@FPR≤5%、val-oracle 差。
- 跨数据集稳定性：mean/std/min F1、mean rank/rank std/worst rank。
- 参数量、模型大小、单次推理延迟（训练设备）。pyod 的 COPOD/ECOD
  每次 `decision_function` 都会重新计算训练集 ECDF，因此单样本延迟包含
  这一固定开销（数秒）；HBOS/IF/LOF/OCSVM 不受影响。

## 运行

```bash
python -I anomaly_detection/data.py --datasets all --force
python -I anomaly_detection/models.py --datasets swat --models all --mode 0
python -I anomaly_detection/models.py --datasets all --models all
python -I anomaly_detection/models.py --summary
```

## SWaT 参考指标（旧论文表，用于验收）

| model | P | R | F1 | PA-F1 | AUC |
|---|---:|---:|---:|---:|---:|
| DCdetector | 0.866965 | 0.751689 | 0.805223 | 0.895341 | 0.871883 |
| COPOD+MICN-whiten | 0.971673 | 0.674718 | 0.796415 | 0.887787 | 0.883966 |
| COPOD+SE-TCN-whiten | 0.966290 | 0.672808 | 0.793275 | 0.883310 | 0.886546 |
| COPOD+ModernTCN-whiten | 0.975763 | 0.666392 | 0.791936 | 0.902635 | 0.896403 |
| COPOD+TCN-whiten | 0.965982 | 0.668222 | 0.789976 | 0.885921 | 0.887307 |
| Transformer (H=40) | 0.865222 | 0.724336 | 0.788536 | 0.874778 | 0.871787 |
| LSTM (H=30) | 0.811598 | 0.724839 | 0.765769 | 0.880065 | 0.881322 |
| AnomalyTransformer | 0.840256 | 0.698552 | 0.762880 | 0.868528 | 0.852918 |
| TCN (H=60) | 0.823809 | 0.701911 | 0.757990 | 0.876851 | 0.877730 |
| IsolationForest | 0.838148 | 0.690949 | 0.757464 | 0.849566 | 0.871320 |
| MICN (H=60) | 0.814843 | 0.698713 | 0.752323 | 0.884088 | 0.881967 |
| VAE | 0.769287 | 0.734413 | 0.751446 | 0.881042 | 0.880239 |
| ModernTCN (H=20) | 0.776970 | 0.713274 | 0.743761 | 0.854071 | 0.879030 |
| AE | 0.739806 | 0.737812 | 0.738807 | 0.869996 | 0.884462 |
| USAD | 0.701808 | 0.672265 | 0.686719 | 0.808936 | 0.865822 |
| iTransformer (H=20) | 0.377321 | 0.045374 | 0.081007 | 0.881279 | 0.826884 |
| SBT | 0.376795 | 0.013194 | 0.025495 | 0.154659 | 0.799228 |

验收容差：F1 ±0.02–0.03、AUC ±0.01；GPU/库版本/SBT 随机性导致无法逐位复现。

注：AnomalyTransformer 表头写 "recon-error only"，旧代码实际是 recon+association
融合分；本包保留融合分并在 `metrics.json` 记录 `score_mode`。预测残差默认用旧协议
`lag=59`；`--alignment-lag 60` 为修正版。
