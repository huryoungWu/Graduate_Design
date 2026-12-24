# forecasting —— 时序预测包

独立的时序预测实现，不 import 仓库其它代码。4 个代码文件：

| 文件 | 作用 |
|---|---|
| `data.py` | 12 个数据集统一清洗（clean_v2）、缓存、滑窗、物理量纲反变换、清洗报告 |
| `models.py` | 10 个预测架构 + iTransformer 变体 + 训练/推理/规模/延迟 |
| `run.py` | CLI、鲁棒性扰动、指标、SUMMARY |
| `seed_study.py` | 多种子复核（同协议重复训练，结果写入 `seed_study_swat.json`） |
| `stability_analysis.py` | 跨数据集的鲁棒性/泛化性/稳定性汇总 |
| `ranking_stability_report.py` | 逐数据集模型排名表 + 模型泛化性/鲁棒性/稳定性报告 |
| `run_horizon_sweep.py` | 多步预测 H=10…60 批量评测（断点续跑，H>1 等间距抽样评估；默认含鲁棒性扰动评测，`--no-robustness` 可关；`--use-clean True/False` 切换清洗后/前缓存） |
| `entropy_ranking.py` | 由结果 metrics.json 计算泛化性/鲁棒性/跨领域稳定性/参数量/实时性（`x/min` 无量纲比值），软缩尾后熵权法求权重，综合评分 = `Σ 权重×比值`（越小越好），只输出 `entropy_ranking.csv`（离线） |
| `run_clean_vs_raw_compare.py` | 清洗前后一键对比（调用 run_horizon_sweep.py 跑 old/new 缓存，并自动生成熵权排名与对比报告） |
| `horizon_report.py` | 多步预测性能汇总报告生成 |
| `paper_variants_report.py` | 三篇论文 iTransformer 变体对比报告生成 |

## 数据集（12 个 clean_v2 多元数据集）

| dataset | C | train / val / test | 采样 |
|---|---:|---:|---:|
| psm | 25 | 132,481 / 10,464 / 77,377 | 60 s |
| sml_machine-1-1 | 30 | 28,479 / 17,517 / 10,962 | 60 s |
| sml_machine-1-2 | 33 | 23,694 / 5,491 / 18,203 | 60 s |
| sml_machine-2-1 | 33 | 23,693 / 9,386 / 14,308 | 60 s |
| batadal | 36 | 8,761 / 1,773 / 2,404 | 3600 s |
| leakdb_hanoi500 | 97 | 17,520 / 17,219 / 301 | 1800 s |
| leakdb_hanoi1000 | 97 | 17,520 / 15,289 / 2,231 | 1800 s |
| leakdb_net1 | 33 | 17,520 / 9,198 / 8,322 | 1800 s |
| swat | 40 | 495,000 / 89,983 / 359,936 | 1 s |
| wadi | 93 | 784,571 / 34,560 / 138,241 | 1 s |
| wuhan | 115 | 2,125,702 / 182,203 / 728,813 | 1 s |
| mianyang | 58 | 1,698,267 / 145,566 / 582,264 | 2 s |

预处理（clean_v2，所有 12 个数据集统一，详见 `cache_clean/CLEANING_REPORT.md`）：
训练段只含正常；验证集取测试段正例段的前 20%（SWaT/WADI 按 first attack 切分，
Wuhan/Mianyang 按 70%/6%/24% 时间切分）。清洗规则：① 有时间戳的序列检测时间空档
（Δt > 1.5×采样周期）并记录到 meta，滑窗训练/评估自动跳过跨空档窗口；② NaN/±inf
按列前向填充（前导用训练段中位数），不删行（修复 PSM 旧版 dropna 删行问题）；
③ 删除训练段恒定列与近恒定列（std <= 1e-6·|mean|），SWaT/WADI 同样适用；
④ 坏值仅用训练段统计检测（连续通道 median ± 1000·max(q99.9-q0.1, 0.1|median|, 1e-6)，
稀疏/二值通道用训练观测范围 ± 10·range 保护泵启停等事件），前向填充；
⑤ StandardScaler 只在训练段拟合。新缓存写入 `forecasting/cache_clean/`，
旧 `forecasting/cache/` 与原始数据保留不覆盖。
`wuhan` / `mianyang` 为无标签真实水厂数据（val/test 标签全 0）：Wuhan 截断到第一个
连续缺失段之前（2026-06-11~2026-07-16），采用同一套流式清洗流程。

## 模型（10 个）

TCN、ModernTCN、MICN、LSTM、Transformer、iTransformer、TimesNet、Seq2Seq-LSTM、RNN、
GraphWaveNet。默认 `L=60, H=1`，MSE、Adam 1e-4、batch 256、10 epochs × 800 batches、seed 42。
另含三篇论文的 iTransformer 变体（`itransformer_ffc` / `sst_itransformer` /
`mm_itransformer`，见仓库根目录 `iTransformer_三篇论文模型复现方案.md`），
实现与工程适配说明见 `models.py` 注释，对比结果见
`ITRANSFORMER_THREE_PAPER_VARIANTS_COMPARISON.md`。
训练输入按训练段 0.1%/99.9% 分位裁剪（与旧 benchmark 一致），评估目标保持原始尺度。

## 指标

- 物理量纲 MAE / RMSE / MAPE / P95-APE / ER5%；MAE/RMSE 与 MAPE 类指标统一只在
  有效通道上宏平均（排除 `P99(|y|)<=1e-8`、有效点 < max(30, 20% 总点数) 的通道，
  数量见 `valid_channels`/`excluded_channels`；另保留 `*_all_channels` 辅助字段）。
  MAPE/P95-APE/ER5 主口径只统计 `|y| > 1% * P99(|y|)` 的点。
- 参数量、模型大小（参数+buffer 字节数）、单次推理延迟（训练设备，batch=1 中位数）。
- 泛化性：测试集指标与 10 数据集平均；鲁棒性：σ=0.01/0.05 噪声、5%/10% 缺失；
  跨数据集稳定性：mean/std/min、rank 统计。

## 运行

```bash
python -I forecasting/data.py --datasets all --force   # 构建 cache_clean 并生成清洗报告
python -I forecasting/data.py --verify
python -I forecasting/data.py --report
python -I forecasting/run.py --datasets swat --models all
python -I forecasting/run.py --datasets all --models all
python -I forecasting/run.py --summary
# 逐数据集排名 + 泛化性/鲁棒性/稳定性报告（H=1）
python -I forecasting/ranking_stability_report.py
# 多步预测（列表选项；--mode 默认 both=直接窗口 direct + 滚动递推 rolling 同时运行）
python -I forecasting/run_horizon_sweep.py \
    --horizons "[1,10,20]" \
    --datasets "[batadal,sml_machine-1-1]" \
    --models "[itransformer,transformer,s_revin_res,tcn]"
python -I forecasting/horizon_report.py
# 输入裁剪敏感性分析：加 --no-input-clip 关闭训练段 0.1%/99.9% 裁剪
python -I forecasting/run.py --datasets swat --models tcn --no-input-clip
```

每个模型/数据集的结果在 `forecasting/direct/<model>/<dataset>/`；汇总在
`forecasting/SUMMARY.csv` 与 `forecasting/SUMMARY.md`。

- `SUMMARY.csv` / `SUMMARY.md` 含 `mode` 列，同时汇总 `direct` 与 `rolling`
  两套结果。

多步预测结果：
- 直接窗口：`forecasting/direct/<model>/<dataset>/[H<H>/]metrics.json`
- 滚动递推：`forecasting/rolling/<model>/<dataset>/H<H>/metrics.json`
- md 报告：`HORIZON_RUN_RESULTS_<YYYYMMDD_HHMMSS>.md`（带本次运行时间戳），
  同时更新最新副本 [HORIZON_RUN_RESULTS.md](HORIZON_RUN_RESULTS.md)；
  `SUMMARY_<YYYYMMDD_HHMMSS>.csv/.md` 同理（`--out-root <dir>` 可隔离写到测试目录）
