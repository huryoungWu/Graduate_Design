# forecasting —— 时序预测包

独立的时序预测实现，不 import 仓库其它代码。4 个代码文件：

| 文件 | 作用 |
|---|---|
| `data.py` | 12 个 clean 数据集预处理、缓存、滑窗、物理量纲反变换 |
| `models.py` | 10 个预测架构 + iTransformer 变体 + 训练/推理/规模/延迟 |
| `run.py` | CLI、鲁棒性扰动、指标、SUMMARY |
| `seed_study.py` | 多种子复核（同协议重复训练，结果写入 `seed_study_swat.json`） |
| `stability_analysis.py` | 跨数据集的鲁棒性/泛化性/稳定性汇总 |
| `ranking_stability_report.py` | 逐数据集模型排名表 + 模型泛化性/鲁棒性/稳定性报告 |
| `run_horizon_sweep.py` | 多步预测 H=10…60 批量评测（断点续跑，H>1 等间距抽样评估） |
| `horizon_report.py` | 多步预测性能汇总报告生成 |
| `paper_variants_report.py` | 三篇论文 iTransformer 变体对比报告生成 |

## 数据集（12 个 clean 多元数据集）

| dataset | C | train / val / test | 采样 |
|---|---:|---:|---:|
| psm | 25 | 129,784 / 10,464 / 77,377 | 60 s |
| sml_machine-1-1 | 30 | 28,479 / 17,517 / 10,962 | 60 s |
| sml_machine-1-2 | 33 | 23,694 / 5,491 / 18,203 | 60 s |
| sml_machine-2-1 | 33 | 23,693 / 9,386 / 14,308 | 60 s |
| batadal | 36 | 8,761 / 1,773 / 2,404 | 3600 s |
| leakdb_hanoi500 | 97 | 17,520 / 17,219 / 301 | 1800 s |
| leakdb_hanoi1000 | 97 | 17,520 / 15,289 / 2,231 | 1800 s |
| leakdb_net1 | 33 | 17,520 / 9,198 / 8,322 | 1800 s |
| swat | 45 | 495,000 / 89,983 / 359,936 | 1 s |
| wadi | 98 | 784,571 / 34,560 / 138,241 | 1 s |
| wuhan | 114 | 2,125,702 / 182,203 / 728,813 | 1 s |
| mianyang | 58 | 1,698,267 / 145,566 / 582,264 | 2 s |

预处理：训练段只含正常；验证集取测试段正例段的前 20%；StandardScaler 只在训练段拟合；
非 SWaT/WADI 删除训练段恒定列，SWaT/WADI 保留全部列。缓存写入 `forecasting/cache/`。
`wuhan` / `mianyang` 为无标签真实水厂数据（val/test 标签全 0）：Wuhan 截断到第一个
连续缺失段之前（2026-06-11~2026-07-16），孤立缺失与极端坏值（超出列鲁棒界 1000 倍）
前向填充；按 70%/6%/24% 时间顺序切分（验证/测试取后 30% 的 20%/80%）。

## 模型（10 个）

TCN、ModernTCN、MICN、LSTM、Transformer、iTransformer、TimesNet、Seq2Seq-LSTM、RNN、
GraphWaveNet。默认 `L=60, H=1`，MSE、Adam 1e-4、batch 256、10 epochs × 800 batches、seed 42。
另含三篇论文的 iTransformer 变体（`itransformer_ffc` / `sst_itransformer` /
`mm_itransformer`，见仓库根目录 `iTransformer_三篇论文模型复现方案.md`），
实现与工程适配说明见 `models.py` 注释，对比结果见
`ITRANSFORMER_THREE_PAPER_VARIANTS_COMPARISON.md`。
训练输入按训练段 0.1%/99.9% 分位裁剪（与旧 benchmark 一致），评估目标保持原始尺度。

## 指标

- 物理量纲 MAE / RMSE / MAPE / P95-APE / ER5%；主口径只统计
  `|y| > 1% * P99(|y|)` 的点，并排除 `P99(|y|)<=1e-8` 或有效点 <30 的
  近常量/稀疏通道（有效点 < max(30, 20%)，数量见 `valid_channels`/`excluded_channels`）。
- 参数量、模型大小（参数+buffer 字节数）、单次推理延迟（训练设备，batch=1 中位数）。
- 泛化性：测试集指标与 10 数据集平均；鲁棒性：σ=0.01/0.05 噪声、5%/10% 缺失；
  跨数据集稳定性：mean/std/min、rank 统计。

## 运行

```bash
python -I forecasting/data.py --datasets all --force
python -I forecasting/run.py --datasets swat --models all
python -I forecasting/run.py --datasets all --models all
python -I forecasting/run.py --summary
# 逐数据集排名 + 泛化性/鲁棒性/稳定性报告（H=1）
python -I forecasting/ranking_stability_report.py
# 多步预测 H=10..60（独立重训、断点续跑）与报告
python -I forecasting/run_horizon_sweep.py --datasets all --models all \
    --horizons 10 20 30 40 50 60
python -I forecasting/horizon_report.py
```

每个模型/数据集的结果在 `forecasting/<model>/<dataset>/`；汇总在
`forecasting/SUMMARY.csv` 与 `forecasting/SUMMARY.md`。
