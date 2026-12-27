# `itransformer_residual` 模型说明

> 对应代码文件：`run_itransformer_variants_offline.py`
>
> 说明：`itransformer_residual` 是独立离线脚本中的优化变体，不在原 `forecasting/models.py` 中；原 `forecasting/models.py` 仅保留经典模型定义。

---

## 1. 模型定位

`itransformer_residual` 对应优化方案中的 **R1 残差预测结构**：

- 基线：经典 `itransformer`；
- 改进：不改变 iTransformer 倒置主干，只在输出端增加残差预测；
- 预测目标由“未来 H 步绝对值”改为“相对输入窗口最后一步的增量”。

公式：

\[
\hat Y = g_\theta(X)
\]

改为：

\[
\hat Y_{t+h} = X_t + g_\theta(X_{t-L+1:t})_h
\]

其中：

- $X_{t-L+1:t}$ 为输入窗口，长度 $L=60$；
- $X_t$ 为窗口最后一个时间步；
- $H=60$ 为预测步长；
- $g_\theta$ 为 iTransformer 编码器 + 线性预测头。

---

## 2. 代码位置

文件：`run_itransformer_variants_offline.py`

| 内容 | 位置 |
|---|---|
| 变体配置注册 | 第 102 行 |
| 模型类 `OptimizedITransformer` | 第 223~375 行 |
| 残差开关 `self.residual` | 第 241 行 |
| iTransformer 主干（输入投影 / 变量嵌入 / Encoder / LayerNorm） | 第 244~250 行 |
| 预测头定义 | 第 304~308 行 |
| `forward` 中残差加分 | 第 371~374 行 |
| 变体构建入口 `build_variant_model()` | 第 378 行起 |

### 2.1 变体配置（第 102 行）

```python
"itransformer_residual": {"residual": True},
```

只开启 `residual=True`，其余参数沿用基线配置。

### 2.2 模型初始化（第 223~308 行）

主干结构与基线完全一致：

```python
self.residual = bool(residual)                                      # 第 241 行

self.input_proj = nn.Linear(seq_len, d_model)                       # 第 244 行
self.var_emb = nn.Parameter(torch.randn(1, n_channels, d_model) * 0.02)  # 第 245 行
layer = nn.TransformerEncoderLayer(
    d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
    dropout=dropout, batch_first=True, activation="gelu")
self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)  # 第 249 行
self.norm = nn.LayerNorm(d_model)                                   # 第 250 行
```

预测头：

```python
if head_type == "mlp":
    self.head = nn.Sequential(
        nn.Linear(d_model, head_hidden), nn.GELU(),
        nn.Dropout(dropout), nn.Linear(head_hidden, pred_len))
else:
    self.head = nn.Linear(d_model, pred_len)                        # 第 308 行
```

### 2.3 残差预测核心代码（第 371~374 行）

```python
h = self.encoder(h)
out = self.head(self.norm(h)).transpose(1, 2)  # [B, H, C]
if self.residual:
    out = out + x[:, -1:, :]
return out
```

其中：

- `out`：预测头输出的残差，形状 `[B, H, C]`；
- `x[:, -1:, :]`：输入窗口最后一步，形状 `[B, 1, C]`；
- 相加时沿预测步维度广播；
- 不增加可学习参数，只增加一个逐元素加法。

---

## 3. 与基线 `itransformer` 的相同点

| 项目 | 基线 `itransformer` | `itransformer_residual` |
|---|---|---|
| `d_model` | 128 | 128 |
| `nhead` | 8 | 8 |
| `num_layers` | 3 | 3 |
| `dim_ff` | 256 | 256 |
| `dropout` | 0.1 | 0.1 |
| 输入投影 | `Linear(60 → 128)` | 相同 |
| 变量嵌入 | 可学习 `[1, C, 128]` | 相同 |
| Encoder | 3 层 TransformerEncoderLayer，GELU | 相同 |
| 输出归一化 | `LayerNorm(128)` | 相同 |
| 预测头 | `Linear(128 → 60)` | 相同 |
| 参数量 | 随通道数 C 变化 | **与基线完全一致，无额外参数** |
| 训练配置 | MSE、Adam、CosineLR、50 epoch | 相同 |

## 4. 与基线 `itransformer` 的不同点

唯一区别在输出端：

```text
基线 itransformer：
X → input_proj + var_emb → 3层 Transformer Encoder
  → LayerNorm → Linear Head → Ŷ

itransformer_residual：
X → input_proj + var_emb → 3层 Transformer Encoder
  → LayerNorm → Linear Head → ΔŶ
                                 │
                      x_last ────┼─ 加法 → Ŷ = x_last + ΔŶ
```

---

## 5. 为什么这样改能提升

1. **利用时间序列短时惯性**：工业流量、压力、液位等信号通常具有持续性，未来值往往接近当前值。
2. **降低学习难度**：网络只需学习相对最后观测值的修正量，不必同时学习基准水平和未来变化。
3. **改善多步预测稳定性**：为每一步提供持续性基线，尤其有利于短期误差和相对误差指标。
4. **不增加结构复杂度**：只做一次加法，不改变倒置 Transformer 主干，不引入明显过拟合风险。

---

## 6. 7 数据集 direct 结果（已完成）

在 7 数据集口径下与基线 `itransformer` 的平均对比：

| 指标 | itransformer | itransformer_residual | 提升 |
|---|---:|---:|---:|
| MAE | 9.390 | **8.604** | **+8.37%** |
| RMSE | 19.549 | **18.757** | **+4.05%** |
| MAPE | 7.183 | **6.536** | **+9.01%** |
| P95-APE | 19.407 | **18.318** | **+5.61%** |
| ER5% | 22.803 | **21.578** | **+5.37%** |

- 精度评分、综合评分、宏观评分均排第 1；
- 泛化性 1.012、鲁棒性 1.037、跨领域稳定性 1.034，均优于基线；
- 35 项“模型×数据集×指标”中有 31 项优于基线；
- 7 个数据集中 5 个 MAE 最优，仅 `psm` 上 MAE 略差（-3.11%）。

分数据集 MAE 变化：

| 数据集 | MAE 相对基线变化 |
|---|---:|
| leakdb_hanoi1000 | +6.58% |
| leakdb_net1 | +14.01% |
| mianyang | +3.01% |
| psm | -3.11% |
| swat | +6.21% |
| wadi | +2.77% |
| wuhan | +19.16% |

---

## 7. 复现命令

```bat
D:\Python\python.exe -X utf8 run_itransformer_variants_offline.py --datasets "[leakdb_hanoi1000,leakdb_net1,mianyang,psm,swat,wadi,wuhan]" --models "[itransformer_residual]" --mode direct --out-root "forecasting\results_itransformer_opt_H60"
```
