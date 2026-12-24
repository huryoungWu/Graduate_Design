# 工业时序预测 / 异常检测（重构版）

仓库现在分为两个互不依赖的包，各自只保留 3 个代码文件：

```text
forecasting/
  data.py        # 10 个 clean 数据集预处理 + 缓存 + 滑窗
  models.py      # 10 个预测架构 + 训练/推理/规模/延迟
  run.py         # CLI + 鲁棒性 + 指标 + SUMMARY
  README.md

anomaly_detection/
  data.py        # 独立预处理（不 import forecasting）
  models.py      # 22 个检测器 + 训练/推理 + CLI + SUMMARY
  thresholds.py  # mode 0 静态 + mode 1..6 动态阈值
  README.md
```

两个包都不 import 旧 `models/`、`repro_anomaly_transformer/`、`_scripts/`，也互不 import。
旧三个目录已在 SWaT 验收通过后删除；根目录的一次性脚本仍引用旧代码，已停用。

## 数据集（12 个 clean 多元数据集）

PSM、SML machine-1-1 / 1-2 / 2-1、BATADAL、LeakDB hanoi500 / hanoi1000 / net1、SWaT、WADI、Wuhan、Mianyang。
预处理协议：训练段只含正常；验证集取测试段正例段的前 20%；StandardScaler 只在训练段拟合；
SWaT/WADI 按 `period` 切分且保留全部列，其余数据集删除训练段恒定列。

缓存由两份 `data.py` 从原始数据重建到各自 `cache/`，删除 `runs/` 不影响复现：

```bash
python -I forecasting/data.py --datasets all --force
python -I anomaly_detection/data.py --datasets all --force
```

## 时序预测

10 个架构：TCN、ModernTCN、MICN、LSTM、Transformer、iTransformer、TimesNet、
Seq2Seq-LSTM、RNN、GraphWaveNet（统一相关系数图）。

指标：物理量纲 MAE / RMSE / MAPE / P95-APE / ER5%；训练输入按训练段 0.1%/99.9% 裁剪，
评估目标保持原始尺度；参数量、模型大小、单次推理延迟；
噪声/缺失鲁棒性；10 数据集稳定性。

```bash
python -I forecasting/run.py --datasets swat --models all
python -I forecasting/run.py --datasets all --models all
python -I forecasting/run.py --summary
```

结果：`forecasting/direct/<model>/<dataset>/{metrics.json,predictions.npz}`；
滚动递推结果：`forecasting/rolling/<model>/<dataset>/H<H>/metrics.json`；
汇总：`forecasting/SUMMARY.csv`、`forecasting/SUMMARY.md`。

多步预测（可选 H 列表、直接窗口/滚动递推模式、数据集列表、模型列表）：

```bash
python -I forecasting/run_horizon_sweep.py \
  --horizons "[1,10,20]" \
  --datasets "[batadal,sml_machine-1-1]" \
  --models "[itransformer,transformer,s_revin_res,tcn]"
```

`--mode` 默认为 `both`，即同时运行 `direct`（直接窗口）与 `rolling`（滚动递推）；
也可用 `--mode direct` 或 `--mode rolling` 只跑单种模式。

运行结果保存到：[forecasting/HORIZON_RUN_RESULTS.md](forecasting/HORIZON_RUN_RESULTS.md)。

## 异常检测

| 大类 | 子类 | 模型 |
|---|---|---|
| statistical | pointwise_density | COPOD(raw)、ECOD、HBOS |
| traditional_ml | pointwise_isolation | IsolationForest、LOF、OCSVM |
| deep_learning | prediction_based | Transformer/LSTM/TCN/MICN/ModernTCN/iTransformer forecast-error |
| deep_learning | reconstruction_based | AE、VAE、USAD |
| deep_learning | association_based | AnomalyTransformer、DCdetector、SBT |
| hybrid | multi_evidence | COPOD(raw)+COPOD(TCN/MICN/SE-TCN/ModernTCN-latentWhiten)[maxZ] |

阈值：`mode=0` 静态 Normal99（默认）；`mode=1..6` 为 raw rolling / freeze / normal buffer /
clip / hysteresis / fallback，窗口 1/6/24 h 由数据集采样率换算。所有动态方案只使用
t-1 及之前分数，验证集选方案，测试集只做最终评估。

指标：P / R / F1 / PA-F1 / AUC / FPR；静态、验证集选方案、oracle 三口径；18 个动态方案的
鲁棒性；10 数据集稳定性；参数量、模型大小、单次推理延迟。

```bash
python -I anomaly_detection/models.py --datasets swat --models all
python -I anomaly_detection/models.py --datasets all --models all
python -I anomaly_detection/models.py --summary
```

结果：`anomaly_detection/<category>/<subcategory>/<model>/<dataset>/{metrics.json,scores.npz}`；
汇总：`anomaly_detection/SUMMARY.csv`、`SUMMARY_DYNAMIC.csv`、`SUMMARY.md`。

## 指标口径说明

- 预测 MAPE / P95-APE / ER5% 的主口径只统计 `|y| > 1% * P99(|y|)` 的点（与旧报告一致），
  并排除 P99(|y|)<=1e-8 或有效点 <max(30,20%) 的近常量/稀疏通道；
  `metrics.json` 另存 `mape_floor`（分母 `max(|y|, 1% train_std)`）作为辅助。
- MAE / RMSE / MAPE 先逐通道再宏平均；pooled 值见 `metrics.json`。
- 延迟为 batch=1 的中位数，在训练设备上测量；模型大小为参数+buffer 字节数，
  经典模型另计 `fitted_state_bytes`。
- 预测残差分支默认沿用旧协议的 `alignment_lag=59`；`--alignment-lag 60` 可切换为修正对齐。

## 生成物

旧 `runs/`、`logs/`、图表、`__pycache__`、旧报告以及旧 `models/`、`repro_anomaly_transformer/`、`_scripts/`
均已删除；新缓存和结果全部由上述命令重建。`test.py` 是独立单文件实现，可继续使用；
根目录其余一次性脚本已停用。


## 当前结果状态

- 数据：12 个 clean 数据集缓存已重建（`forecasting/cache/` 与 `anomaly_detection/cache/`，逐字节一致）。
- 时序预测：10 模型 × 10 数据集 = 100 个结果；汇总见 `forecasting/SUMMARY.csv/.md`。
- 异常检测：22 模型 × 10 数据集 = 220 个结果；汇总见
  `anomaly_detection/SUMMARY.csv/.md`、`SUMMARY_WIDE.csv`、`SUMMARY_DYNAMIC.csv`。
- SWaT 论文表复现：17/17 模型命中，static F1 最大偏差 0.0005（`anomaly_detection/SUMMARY.md`
  的“SWaT 复现核对”）。
- 旧 `models/`、`repro_anomaly_transformer/`、`_scripts/` 已删除；新包从零可运行：
  `python -I forecasting/run.py --summary` 与 `python -I anomaly_detection/models.py --summary`。
