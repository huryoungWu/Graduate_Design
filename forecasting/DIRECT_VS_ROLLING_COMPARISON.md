# Direct vs Rolling 对比分析（同数据集、同模型、同 H）

数据来源：`forecasting/direct/` 与 `forecasting/rolling/` 下的 `metrics.json`（测试集，12 数据集 × 4 模型 × H∈{1,10,20}，评估窗口数两边完全一致）。

## 1. 总体结论

- **H=1：两者等价**（都是 1 步模型，最大相对差异 6.7e-5，可视为相同）。
- **H=10 / H=20：总体上 direct 更好**，尤其是 Transformer 类模型（iTransformer、Transformer），以及基线 s_revin_res 和 TCN 在误差指标上也大体持平或 direct 略优。
- rolling 只在个别数据集上占优（典型如 `batadal`、`wuhan`），在波动大 / 非平稳的数据集上容易因为**误差累积**显著变差（`mianyang`、`leakdb_net1`、`leakdb_hanoi500`、`leakdb_hanoi1000`、`wadi` 的 MAPE）。
- 模型综合排名在两种模式下不变：`基线 s_revin_res > iTransformer > Transformer > TCN`。

## 2. 胜场统计（12 数据集 × 5 指标 = 60 项，rolling 指标更低的次数）

| 模型 | H=10 rolling 胜 | H=20 rolling 胜 |
|---|---:|---:|
| iTransformer | 10/60 | 10/60 |
| Transformer | 22/60 | 17/60 |
| 基线 s_revin_res | 24/60 | 22/60 |
| TCN | 37/60 | 31/60 |

## 3. 相对误差几何平均（rolling / direct，<1 表示 rolling 更好）

| 模型 | H | MAE | RMSE | MAPE | P95-APE | ER5 |
|---|---:|---:|---:|---:|---:|---:|
| iTransformer | 10 | 1.158 | 1.093 | 1.283 | 1.311 | 1.260 |
| iTransformer | 20 | 1.227 | 1.133 | 1.420 | 1.479 | 1.521 |
| Transformer | 10 | 1.049 | 1.022 | 1.080 | 1.101 | 1.072 |
| Transformer | 20 | 1.121 | 1.085 | 1.170 | 1.140 | 1.115 |
| 基线 s_revin_res | 10 | 0.990 | 1.013 | 1.004 | 1.023 | 1.001 |
| 基线 s_revin_res | 20 | 0.980 | 1.002 | 1.014 | 1.035 | 1.008 |
| TCN | 10 | 1.004 | 1.052 | 0.973 | 0.992 | 0.959 |
| TCN | 20 | 1.222* | 1.546* | 1.182* | 1.196* | 0.936* |

\* TCN H=20 的几何平均被 `leakdb_hanoi1000` 的极端发散值拉高（rolling MAE 2573 vs direct 299，RMS 9354 vs 356）；中位数 ratio 约为 1.01，说明多数数据集上两者接近，但 rolling 风险明显更大。

## 4. 逐数据集倾向

- **direct 明显更好**：
  - `mianyang`：0/4 模型 rolling 胜（H=20 iTransformer MAE 8.69 vs 2.71，约 3.21×；H=10 约 2.04×）
  - `leakdb_net1`：H=10/H=20 仅 1/4 模型 rolling 胜（iTransformer 1.70× / 1.94×）
  - `swat`、`sml_machine-1-1`：iTransformer rolling 也差 1.12–1.28×
  - `wadi`：MAE 接近，但 rolling 的 MAPE/P95/ER5 显著膨胀（H=20 iTransformer MAPE 16.1% vs 8.6%，Transformer 35.4% vs 17.3%）
- **rolling 略好**：
  - `batadal`：3/4 模型 rolling MAE 更低（s_revin_res H=20 4.24 vs 5.03，约 -16%）
  - `wuhan`：iTransformer / Transformer rolling MAE 略低，但 MAPE 反而更高（iTransformer H=20 1.95% vs 0.63%）
  - `leakdb_hanoi500 / hanoi1000`：Transformer 与 s_revin_res 部分指标 rolling 更好，但 TCN 在 H=20 发散

## 5. 推荐

- 若追求精度（multi-step forecasting 的主结果）：**用 direct**，尤其 iTransformer / Transformer 在 H=10、20 上优势稳定。
- rolling 的优势在于**训练成本**：每个 (模型, 数据集) 只训练 1 个一步模型，所有 H 复用；在 s_revin_res 这类简单基线上精度损失很小，`batadal` 等数据集甚至更好。若作为对比实验/效率补充，可保留 rolling，但不应替代 direct 作为主结果。
