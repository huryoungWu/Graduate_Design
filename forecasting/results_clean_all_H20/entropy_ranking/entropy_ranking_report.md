# 模型泛化性 / 鲁棒性 / 跨领域稳定性 与熵权法综合评分排名（无量纲数值口径）

- 生成时间：2026-12-20 22:57:13
- 结果根目录：`C:\Users\ASUS\Documents\GraduateDesign_Processed_Dataset\forecasting\results_clean_all_H20`；预测步长 H=20；mode=both
- 模型：结果目录中全部模型
- 数据集：结果目录中全部数据集
- 说明：本脚本只读取 `metrics.json`，离线运行；基础指标先在每个数据集内做相对最优值无量纲化（cost 型：`x/min`，1=最优），所有指标均按**越小越好（cost）** 处理，熵权法内部再对指标矩阵做极差正向化求权重。综合评分 = `Σ(权重 × 无量纲比值)`（如 `1.016×MAE权重 + 1.020×RMSE权重 + …`），为加权比值和，**越小越好**，不再使用排名。

## 1. 指标定义

1. **基础测试指标 MAE / RMSE / MAPE / P95-APE / ER5%**：每个数据集（或 mode×数据集 任务）内按该指标对模型做相对最优值无量纲化 `r=x/min(x)`（1=该数据集最优，越大越差；若所有模型相同则记 1），再跨数据集取平均，得到无量纲比值。
2. **泛化性**：五个基础指标无量纲比值的均值（越小表示在未见测试段/跨数据集上平均表现越好）。
3. **鲁棒性**：输入扰动（σ=0.01/0.05 高斯噪声、随机置零 5%/10%）下 MAE 在每个（数据集, 扰动条件）内做相对最优值无量纲化（`x/min`），再跨条件与数据集取均值（越小越鲁棒）。
4. **跨领域稳定性**：五指标无量纲比值均值 + 五指标跨数据集无量纲比值标准差均值（越小越好；兼顾水平与波动，避免“稳定地最差”被误判为最稳定）。
5. **参数量**：`metrics.training.params`（可训练张量元素数）在全部数据集上的均值，再换算为相对最优比值 `params/min(params)`（越小越轻量）。
6. **实时性**：`metrics.latency.median_ms`（batch=1、GPU 上预热 20 次后重复 200 次的中位单步推断延迟）在全部数据集上的均值，再换算为相对最优比值 `latency/min(latency)`（越小越实时）。
7. **熵权法**：先对每个指标列做**稳健缩尾**（soft winsorization）：取四分位距 `IQR=Q3-Q1`，围栏 `[Q1-1.5·IQR, Q3+1.5·IQR]`，围栏外按 `w = fence ± 0.25·IQR·ln(1+|x-fence|/(0.25·IQR))` 做对数软截断，压缩 Transformer 等极端基线对极差的拉大效应且保持严格可区分；再做极差标准化（cost 型：`y=(max-w)/(max-w-min-w)`）→ 计算比重 `p=y/Σy` → 熵值 `e=-(1/ln n)Σ p ln p` → 差异系数 `d=1-e` → 权重 `w=d/Σd`；综合评分 `score=Σ w·r`（r 为表 2.1 中的相对最优比值，如 `1.016×MAE权重 + 1.020×RMSE权重 + …`，参数量/实时性用各自的 `x/min` 比值；**越小越好**），按 score 升序排名。

> 提示：相对最优值比值 `x/min` 对“最优模型误差接近 0”的数据集较敏感；评分前的软缩尾已把 Transformer/iTransformer 等极端值压缩到围栏附近，避免其余模型得分被挤在 100 附近，同时保留它们与其它模型之间的序关系。如需完全剔除某个基线，可用 `--models` 显式指定参与排名的模型。

## 2. 分组：`direct`

- 任务（domain）：`direct/batadal`, `direct/leakdb_hanoi1000`, `direct/leakdb_hanoi500`, `direct/leakdb_net1`, `direct/mianyang`, `direct/psm`, `direct/sml_machine-1-1`, `direct/sml_machine-1-2`, `direct/sml_machine-2-1`, `direct/swat`, `direct/wadi`, `direct/wuhan`
- 鲁棒性口径：`perturbation`（扰动实测）

### 2.1 各模型指标值（无量纲比值，越小越好）

| 模型 | MAE | RMSE | MAPE | P95-APE | ER5% | 泛化性 | 鲁棒性 | 跨领域稳定性 | 参数量 | 延迟(ms) | 鲁棒性相对退化 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| itransformer_s_revin_res_gnn_only | 1.093 | 1.077 | 1.102 | 1.128 | 1.054 | 1.091 | 1.106 | 1.200 | 17,717 | 0.489 | +32.09% |
| itransformer_s_revin_res_ffn_bottleneck | 1.037 | 1.027 | 1.048 | 1.053 | 1.026 | 1.038 | 1.059 | 1.093 | 51,188 | 0.776 | +35.17% |
| itransformer_s_revin_res_ffn_shared | 1.020 | 1.015 | 1.029 | 1.031 | 1.016 | 1.022 | 1.035 | 1.070 | 59,380 | 0.811 | +32.08% |
| itransformer_s_revin_res_ffn_glu | 1.027 | 1.019 | 1.037 | 1.042 | 1.018 | 1.029 | 1.048 | 1.084 | 67,764 | 0.851 | +33.78% |
| itransformer_s_revin_res | 1.020 | 1.015 | 1.029 | 1.030 | 1.015 | 1.022 | 1.043 | 1.071 | 75,956 | 0.727 | +34.88% |
| itransformer_s_revin_res_ar_scalar | 1.020 | 1.014 | 1.028 | 1.030 | 1.014 | 1.021 | 1.042 | 1.070 | 75,960 | 0.740 | +34.78% |
| itransformer_s_revin_res_ar_channel | 1.020 | 1.015 | 1.028 | 1.030 | 1.014 | 1.021 | 1.042 | 1.070 | 76,212 | 0.755 | +34.82% |
| itransformer_s_revin_res_gnn_control | 1.028 | 1.022 | 1.039 | 1.046 | 1.016 | 1.030 | 1.053 | 1.086 | 84,661 | 0.857 | +35.13% |
| itransformer_s_revin_res_tcn | 1.057 | 1.040 | 1.070 | 1.084 | 1.034 | 1.057 | 1.066 | 1.133 | 76,876 | 1.001 | +29.22% |
| itransformer_s_revin_res_ar_input | 1.020 | 1.016 | 1.027 | 1.030 | 1.015 | 1.021 | 1.039 | 1.071 | 82,388 | 1.058 | +33.13% |
| itransformer_s_revin_res_gnn | 1.038 | 1.028 | 1.046 | 1.055 | 1.022 | 1.038 | 1.057 | 1.096 | 84,661 | 1.064 | +33.98% |
| itransformer | 1.113 | 1.110 | 1.214 | 1.243 | 1.204 | 1.177 | 1.116 | 1.387 | 415,444 | 0.773 | +35.64% |
| transformer | 2.284 | 1.910 | 3.034 | 4.563 | 4.540 | 3.266 | 1.980 | 7.063 | 561,214 | 0.724 | +6.01% |

> 前五列为跨数据集平均相对最优比值（每个数据集内 `x/min`，1=该数据集最优，越大越差）；泛化性/鲁棒性/跨领域稳定性均为“越小越好”；参数量为 `training.params` 跨数据集均值（元素数），延迟为 `latency.median_ms`（batch=1）跨数据集均值，二者在熵权评分中同样按 `x/min` 换算为相对最优比值；鲁棒性相对退化 = 扰动（或代理）相对 MAE 变化，百分比仅作辅助，可正可负。

### 2.2 熵权法权重：10 指标（5 基础 + 泛化/鲁棒/稳定 + 参数量/实时性）

| 指标 | 方向 | 熵值 e | 差异系数 d | 权重 w |
|---|---|---:|---:|---:|
| MAE | cost | 0.9533 | 0.0467 | 0.0804 |
| RMSE | cost | 0.9439 | 0.0561 | 0.0966 |
| MAPE | cost | 0.9490 | 0.0510 | 0.0877 |
| P95-APE | cost | 0.9509 | 0.0491 | 0.0846 |
| ER5% | cost | 0.9482 | 0.0518 | 0.0891 |
| 泛化性 | cost | 0.9492 | 0.0508 | 0.0874 |
| 鲁棒性 | cost | 0.9441 | 0.0559 | 0.0963 |
| 跨领域稳定性 | cost | 0.9492 | 0.0508 | 0.0874 |
| 参数量 | cost | 0.9279 | 0.0721 | 0.1241 |
| 实时性 | cost | 0.9033 | 0.0967 | 0.1664 |

### 2.3 熵权法权重：3 个新增宏观指标

| 指标 | 方向 | 熵值 e | 差异系数 d | 权重 w |
|---|---|---:|---:|---:|
| 泛化性 | cost | 0.9492 | 0.0508 | 0.3225 |
| 鲁棒性 | cost | 0.9441 | 0.0559 | 0.3553 |
| 跨领域稳定性 | cost | 0.9492 | 0.0508 | 0.3223 |

### 2.4 熵权法综合评分与排名（加权比值和，越小越好）

| 名次 | 模型 | 10指标加权比值和 | 3宏观指标加权比值和 | 3宏观名次 |
|---:|---|---:|---:|---:|
| 1 | itransformer_s_revin_res_gnn_only | 1.0752 | 1.1314 | 11 |
| 2 | itransformer_s_revin_res_ffn_bottleneck | 1.3660 | 1.0632 | 8 |
| 3 | itransformer_s_revin_res_ffn_shared | 1.4226 | 1.0424 | 1 |
| 4 | itransformer_s_revin_res_ffn_glu | 1.5010 | 1.0537 | 6 |
| 5 | s_revin_res | 1.5107 | 1.0450 | 5 |
| 6 | itransformer_s_revin_res_ar_scalar | 1.5146 | 1.0443 | 3 |
| 7 | itransformer_s_revin_res_ar_channel | 1.5217 | 1.0446 | 4 |
| 8 | itransformer_s_revin_res_gnn_control | 1.6226 | 1.0563 | 7 |
| 9 | itransformer_s_revin_res_tcn | 1.6364 | 1.0849 | 10 |
| 10 | itransformer_s_revin_res_ar_input | 1.6679 | 1.0434 | 2 |
| 11 | itransformer_s_revin_res_gnn | 1.6982 | 1.0634 | 9 |
| 12 | iTransformer | 4.0207 | 1.2230 | 12 |
| 13 | Transformer | 6.6956 | 4.0328 | 13 |

> 综合排名第 1：`itransformer_s_revin_res_gnn_only`（10 指标加权比值和 1.0752；3 宏观指标加权比值和 1.1314，宏观名次 11）。

## 3. 分组：`rolling`

- 任务（domain）：`rolling/batadal`, `rolling/leakdb_hanoi1000`, `rolling/leakdb_hanoi500`, `rolling/leakdb_net1`, `rolling/mianyang`, `rolling/psm`, `rolling/sml_machine-1-1`, `rolling/sml_machine-1-2`, `rolling/sml_machine-2-1`, `rolling/swat`, `rolling/wadi`, `rolling/wuhan`
- 鲁棒性口径：`perturbation`（扰动实测）

### 3.1 各模型指标值（无量纲比值，越小越好）

| 模型 | MAE | RMSE | MAPE | P95-APE | ER5% | 泛化性 | 鲁棒性 | 跨领域稳定性 | 参数量 | 延迟(ms) | 鲁棒性相对退化 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| itransformer_s_revin_res_gnn_only | 1.081 | 1.055 | 1.052 | 1.060 | 1.054 | 1.060 | 1.103 | 1.126 | 16,482 | 0.480 | +35.40% |
| itransformer_s_revin_res_ffn_shared | 1.034 | 1.018 | 1.061 | 1.069 | 1.048 | 1.046 | 1.074 | 1.090 | 58,145 | 0.894 | +34.95% |
| itransformer_s_revin_res_ffn_bottleneck | 1.033 | 1.021 | 1.199 | 1.202 | 1.205 | 1.132 | 1.039 | 1.463 | 49,953 | 0.932 | +27.50% |
| itransformer_s_revin_res | 1.035 | 1.025 | 1.103 | 1.122 | 1.072 | 1.072 | 1.049 | 1.168 | 74,721 | 0.662 | +29.72% |
| itransformer_s_revin_res_ffn_glu | 1.046 | 1.031 | 1.048 | 1.065 | 1.048 | 1.048 | 1.059 | 1.087 | 66,529 | 0.948 | +30.26% |
| itransformer_s_revin_res_ar_channel | 1.035 | 1.025 | 1.103 | 1.122 | 1.072 | 1.071 | 1.048 | 1.169 | 74,977 | 0.785 | +29.53% |
| itransformer_s_revin_res_ar_scalar | 1.035 | 1.025 | 1.104 | 1.123 | 1.073 | 1.072 | 1.049 | 1.170 | 74,725 | 0.829 | +29.74% |
| itransformer_s_revin_res_ar_input | 1.030 | 1.020 | 1.042 | 1.050 | 1.034 | 1.035 | 1.049 | 1.071 | 81,153 | 0.961 | +30.46% |
| itransformer_s_revin_res_gnn_control | 1.025 | 1.020 | 1.088 | 1.113 | 1.058 | 1.061 | 1.049 | 1.153 | 83,426 | 0.844 | +30.37% |
| itransformer_s_revin_res_gnn | 1.030 | 1.022 | 1.077 | 1.093 | 1.044 | 1.053 | 1.057 | 1.107 | 83,426 | 0.936 | +31.30% |
| itransformer_s_revin_res_tcn | 1.100 | 1.057 | 1.146 | 1.195 | 1.065 | 1.113 | 1.123 | 1.231 | 75,641 | 1.031 | +30.93% |
| itransformer | 1.579 | 1.326 | 2.032 | 2.237 | 2.580 | 1.951 | 1.523 | 3.180 | 412,993 | 0.737 | +23.74% |
| transformer | 2.719 | 2.138 | 3.471 | 4.788 | 4.682 | 3.560 | 2.357 | 7.088 | 420,282 | 0.711 | +3.91% |

> 前五列为跨数据集平均相对最优比值（每个数据集内 `x/min`，1=该数据集最优，越大越差）；泛化性/鲁棒性/跨领域稳定性均为“越小越好”；参数量为 `training.params` 跨数据集均值（元素数），延迟为 `latency.median_ms`（batch=1）跨数据集均值，二者在熵权评分中同样按 `x/min` 换算为相对最优比值；鲁棒性相对退化 = 扰动（或代理）相对 MAE 变化，百分比仅作辅助，可正可负。

### 3.2 熵权法权重：10 指标（5 基础 + 泛化/鲁棒/稳定 + 参数量/实时性）

| 指标 | 方向 | 熵值 e | 差异系数 d | 权重 w |
|---|---|---:|---:|---:|
| MAE | cost | 0.9419 | 0.0581 | 0.0868 |
| RMSE | cost | 0.9446 | 0.0554 | 0.0827 |
| MAPE | cost | 0.9395 | 0.0605 | 0.0903 |
| P95-APE | cost | 0.9440 | 0.0560 | 0.0837 |
| ER5% | cost | 0.9247 | 0.0753 | 0.1125 |
| 泛化性 | cost | 0.9412 | 0.0588 | 0.0877 |
| 鲁棒性 | cost | 0.9418 | 0.0582 | 0.0869 |
| 跨领域稳定性 | cost | 0.9314 | 0.0686 | 0.1025 |
| 参数量 | cost | 0.9233 | 0.0767 | 0.1146 |
| 实时性 | cost | 0.8981 | 0.1019 | 0.1522 |

### 3.3 熵权法权重：3 个新增宏观指标

| 指标 | 方向 | 熵值 e | 差异系数 d | 权重 w |
|---|---|---:|---:|---:|
| 泛化性 | cost | 0.9412 | 0.0588 | 0.3166 |
| 鲁棒性 | cost | 0.9418 | 0.0582 | 0.3137 |
| 跨领域稳定性 | cost | 0.9314 | 0.0686 | 0.3697 |

### 3.4 熵权法综合评分与排名（加权比值和，越小越好）

| 名次 | 模型 | 10指标加权比值和 | 3宏观指标加权比值和 | 3宏观名次 |
|---:|---|---:|---:|---:|
| 1 | itransformer_s_revin_res_gnn_only | 1.0546 | 1.0981 | 6 |
| 2 | itransformer_s_revin_res_ffn_shared | 1.4614 | 1.0711 | 3 |
| 3 | itransformer_s_revin_res_ffn_bottleneck | 1.5009 | 1.2255 | 11 |
| 4 | s_revin_res | 1.5229 | 1.1002 | 8 |
| 5 | itransformer_s_revin_res_ffn_glu | 1.5360 | 1.0659 | 2 |
| 6 | itransformer_s_revin_res_ar_channel | 1.5638 | 1.1002 | 7 |
| 7 | itransformer_s_revin_res_ar_scalar | 1.5763 | 1.1010 | 9 |
| 8 | itransformer_s_revin_res_ar_input | 1.6325 | 1.0528 | 1 |
| 9 | itransformer_s_revin_res_gnn_control | 1.6335 | 1.0911 | 5 |
| 10 | itransformer_s_revin_res_gnn | 1.6544 | 1.0744 | 4 |
| 11 | itransformer_s_revin_res_tcn | 1.6803 | 1.1594 | 10 |
| 12 | iTransformer | 4.6419 | 2.2709 | 12 |
| 13 | Transformer | 6.0445 | 4.4870 | 13 |

> 综合排名第 1：`itransformer_s_revin_res_gnn_only`（10 指标加权比值和 1.0546；3 宏观指标加权比值和 1.0981，宏观名次 6）。

## 4. 分组：`combined`

- 任务（domain）：`direct/batadal`, `direct/leakdb_hanoi1000`, `direct/leakdb_hanoi500`, `direct/leakdb_net1`, `direct/mianyang`, `direct/psm`, `direct/sml_machine-1-1`, `direct/sml_machine-1-2`, `direct/sml_machine-2-1`, `direct/swat`, `direct/wadi`, `direct/wuhan`, `rolling/batadal`, `rolling/leakdb_hanoi1000`, `rolling/leakdb_hanoi500`, `rolling/leakdb_net1`, `rolling/mianyang`, `rolling/psm`, `rolling/sml_machine-1-1`, `rolling/sml_machine-1-2`, `rolling/sml_machine-2-1`, `rolling/swat`, `rolling/wadi`, `rolling/wuhan`
- 鲁棒性口径：`perturbation`（扰动实测）

### 4.1 各模型指标值（无量纲比值，越小越好）

| 模型 | MAE | RMSE | MAPE | P95-APE | ER5% | 泛化性 | 鲁棒性 | 跨领域稳定性 | 参数量 | 延迟(ms) | 鲁棒性相对退化 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| itransformer_s_revin_res_gnn_only | 1.087 | 1.066 | 1.077 | 1.094 | 1.054 | 1.076 | 1.105 | 1.169 | 17,100 | 0.485 | +33.74% |
| itransformer_s_revin_res_ffn_bottleneck | 1.035 | 1.024 | 1.123 | 1.127 | 1.115 | 1.085 | 1.049 | 1.334 | 50,570 | 0.854 | +31.34% |
| itransformer_s_revin_res_ffn_shared | 1.027 | 1.016 | 1.045 | 1.050 | 1.032 | 1.034 | 1.055 | 1.082 | 58,762 | 0.852 | +33.51% |
| itransformer_s_revin_res | 1.028 | 1.020 | 1.066 | 1.076 | 1.044 | 1.047 | 1.046 | 1.130 | 75,338 | 0.694 | +32.30% |
| itransformer_s_revin_res_ffn_glu | 1.037 | 1.025 | 1.043 | 1.054 | 1.033 | 1.038 | 1.054 | 1.088 | 67,146 | 0.899 | +32.02% |
| itransformer_s_revin_res_ar_channel | 1.027 | 1.020 | 1.066 | 1.076 | 1.043 | 1.046 | 1.045 | 1.131 | 75,594 | 0.770 | +32.18% |
| itransformer_s_revin_res_ar_scalar | 1.027 | 1.020 | 1.066 | 1.076 | 1.044 | 1.047 | 1.046 | 1.131 | 75,342 | 0.784 | +32.26% |
| itransformer_s_revin_res_gnn_control | 1.026 | 1.021 | 1.063 | 1.079 | 1.037 | 1.045 | 1.051 | 1.127 | 84,044 | 0.850 | +32.75% |
| itransformer_s_revin_res_ar_input | 1.025 | 1.018 | 1.034 | 1.040 | 1.024 | 1.028 | 1.044 | 1.073 | 81,770 | 1.010 | +31.79% |
| itransformer_s_revin_res_tcn | 1.078 | 1.048 | 1.108 | 1.139 | 1.050 | 1.085 | 1.094 | 1.189 | 76,258 | 1.016 | +30.08% |
| itransformer_s_revin_res_gnn | 1.034 | 1.025 | 1.061 | 1.074 | 1.033 | 1.045 | 1.057 | 1.105 | 84,044 | 1.000 | +32.64% |
| itransformer | 1.346 | 1.218 | 1.623 | 1.740 | 1.892 | 1.564 | 1.320 | 2.529 | 414,218 | 0.755 | +29.69% |
| transformer | 2.501 | 2.024 | 3.252 | 4.675 | 4.611 | 3.413 | 2.168 | 7.093 | 490,748 | 0.717 | +4.96% |

> 前五列为跨数据集平均相对最优比值（每个数据集内 `x/min`，1=该数据集最优，越大越差）；泛化性/鲁棒性/跨领域稳定性均为“越小越好”；参数量为 `training.params` 跨数据集均值（元素数），延迟为 `latency.median_ms`（batch=1）跨数据集均值，二者在熵权评分中同样按 `x/min` 换算为相对最优比值；鲁棒性相对退化 = 扰动（或代理）相对 MAE 变化，百分比仅作辅助，可正可负。

### 4.2 熵权法权重：10 指标（5 基础 + 泛化/鲁棒/稳定 + 参数量/实时性）

| 指标 | 方向 | 熵值 e | 差异系数 d | 权重 w |
|---|---|---:|---:|---:|
| MAE | cost | 0.9464 | 0.0536 | 0.0812 |
| RMSE | cost | 0.9447 | 0.0553 | 0.0837 |
| MAPE | cost | 0.9423 | 0.0577 | 0.0874 |
| P95-APE | cost | 0.9440 | 0.0560 | 0.0847 |
| ER5% | cost | 0.9326 | 0.0674 | 0.1020 |
| 泛化性 | cost | 0.9441 | 0.0559 | 0.0846 |
| 鲁棒性 | cost | 0.9461 | 0.0539 | 0.0816 |
| 跨领域稳定性 | cost | 0.9347 | 0.0653 | 0.0988 |
| 参数量 | cost | 0.9261 | 0.0739 | 0.1119 |
| 实时性 | cost | 0.8785 | 0.1215 | 0.1840 |

### 4.3 熵权法权重：3 个新增宏观指标

| 指标 | 方向 | 熵值 e | 差异系数 d | 权重 w |
|---|---|---:|---:|---:|
| 泛化性 | cost | 0.9441 | 0.0559 | 0.3193 |
| 鲁棒性 | cost | 0.9461 | 0.0539 | 0.3079 |
| 跨领域稳定性 | cost | 0.9347 | 0.0653 | 0.3727 |

### 4.4 熵权法综合评分与排名（加权比值和，越小越好）

| 名次 | 模型 | 10指标加权比值和 | 3宏观指标加权比值和 | 3宏观名次 |
|---:|---|---:|---:|---:|
| 1 | itransformer_s_revin_res_gnn_only | 1.0645 | 1.1195 | 9 |
| 2 | itransformer_s_revin_res_ffn_bottleneck | 1.4418 | 1.1668 | 11 |
| 3 | itransformer_s_revin_res_ffn_shared | 1.4427 | 1.0585 | 2 |
| 4 | s_revin_res | 1.5019 | 1.0776 | 7 |
| 5 | itransformer_s_revin_res_ffn_glu | 1.5181 | 1.0617 | 3 |
| 6 | itransformer_s_revin_res_ar_channel | 1.5323 | 1.0775 | 5 |
| 7 | itransformer_s_revin_res_ar_scalar | 1.5362 | 1.0778 | 8 |
| 8 | itransformer_s_revin_res_gnn_control | 1.6175 | 1.0776 | 6 |
| 9 | itransformer_s_revin_res_ar_input | 1.6481 | 1.0496 | 1 |
| 10 | itransformer_s_revin_res_tcn | 1.6593 | 1.1266 | 10 |
| 11 | itransformer_s_revin_res_gnn | 1.6724 | 1.0710 | 4 |
| 12 | iTransformer | 4.1812 | 1.8483 | 12 |
| 13 | Transformer | 6.1742 | 4.4015 | 13 |

> 综合排名第 1：`itransformer_s_revin_res_gnn_only`（10 指标加权比值和 1.0645；3 宏观指标加权比值和 1.1195，宏观名次 9）。

