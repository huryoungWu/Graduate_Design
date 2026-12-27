# 基于 `itransformer_residual` 的进一步优化实施方案

> 用途：作为现有 `itransformer_residual` 模型的后续算法优化与实验实施文档。  
> 基准代码：`run_itransformer_variants_offline.py`  
> 基准模型：`itransformer_residual`  
> 输入长度：`seq_len=60`；预测长度：`pred_len=60`  
> 数据集：`leakdb_hanoi1000`、`leakdb_net1`、`mianyang`、`psm`、`swat`、`wadi`、`wuhan`

---

## 0. 文档目标与执行原则

当前 `itransformer_residual` 在七个数据集上的平均指标优于经典 iTransformer：

| 指标 | itransformer | itransformer_residual | 相对改善 |
|---|---:|---:|---:|
| MAE | 9.390 | **8.604** | **8.37%** |
| RMSE | 19.549 | **18.757** | **4.05%** |
| MAPE | 7.183 | **6.536** | **9.01%** |
| P95-APE | 19.407 | **18.318** | **5.61%** |
| ER5% | 22.803 | **21.578** | **5.37%** |

35 项“模型×数据集×指标”比较中，31 项优于基线；7 个数据集中有 5 个 MAE 最优。PSM 的 MAE 相对基线退化 3.11%，其余六个数据集的 MAE 均有改善。

本方案不以堆叠复杂模块为目标，而是围绕当前残差预测结构开展可解释、低成本、可消融的优化。

### 核心原则

1. 保留原始 iTransformer 倒置主干，先优化预测基准和残差学习方式。
2. 每轮实验优先只改变一个因素，确保能够定位性能变化的来源。
3. 所有归一化统计量、门控参数和模型选择规则只能由训练集或验证集确定，不能使用测试集标签调参。
4. 七个数据集分别报告指标，不以平均值掩盖个别数据集退化。
5. 同时考察精度、跨数据集稳定性、参数量和推理时延。
6. 所有新增结构都必须与当前 R0 在相同数据划分、训练配置和随机种子下公平比较。

---

# 1. 当前基准模型 R0

## 1.1 模型定位

当前 `itransformer_residual` 只在预测输出端增加残差基准，不改变 iTransformer 主干。

经典 iTransformer：

\[
\hat{Y}=g_\theta(X)
\]

当前残差模型：

\[
\boxed{\hat{Y}_{t+h}=X_t+g_\theta(X_{t-L+1:t})_h}
\]

其中：

- \(X\in\mathbb{R}^{B\times L\times C}\)：输入窗口；
- \(L=60\)：输入长度；
- \(H=60\)：预测长度；
- \(C\)：变量数量；
- \(X_t\)：输入窗口最后一个时间点；
- \(g_\theta\)：iTransformer 编码器和预测头；
- \(g_\theta(X)_h\)：第 \(h\) 个预测步长的残差输出。

现有核心代码：

```python
h = self.encoder(h)
out = self.head(self.norm(h)).transpose(1, 2)  # [B, H, C]

if self.residual:
    out = out + x[:, -1:, :]

return out
```

## 1.2 R0 必须保留的实验配置

| 配置 | 当前设置 |
|---|---|
| `d_model` | 128 |
| `nhead` | 8 |
| `num_layers` | 3 |
| `dim_ff` | 256 |
| `dropout` | 0.1 |
| 输入长度 | 60 |
| 预测长度 | 60 |
| 预测头 | Linear(128 → 60) |
| 优化器 | Adam |
| 损失函数 | MSE |
| 学习率策略 | CosineLR |
| 训练轮数 | 50 epoch |

除非某项实验明确研究训练策略，否则不要同时修改上述配置。

---

# 2. 优化方向总览

| 编号 | 优化方向 | 主要解决的问题 | 参数增量 | 优先级 |
|---|---|---|---:|---|
| R1 | 趋势基准残差预测 | 当前值无法表达持续趋势 | 0（趋势计算本身） | 最高 |
| R2 | 自适应基准残差预测 | 不同工况需要不同基准 | 少量 | 高 |
| R3 | 预测步长感知残差 | 不同步长需要不同修正幅度 | 60 或 60×C | 高 |
| R4 | 双分支残差预测 | 趋势变化与快速波动混合 | 少量至中等 | 中 |
| R5 | 残差尺度归一化 | 不同变量、数据集残差尺度不同 | 通常很少 | 高 |
| R6 | 损失函数优化 | 大误差点影响训练、指标目标不一致 | 0 | 高 |
| R7 | 训练数据增强 | 提高噪声环境与跨工况泛化 | 0 | 中 |
| R8 | 模型集成 | 利用不同基准模型的互补性 | 多模型开销 | 后期 |

建议先完成 R1、R3、R2，再研究 R5、R6。R4、R7、R8 放在后续阶段。

---

# 3. R1：趋势基准残差预测（Trend Residual）

**优先级：最高。建议作为第一个新变体实现。**

## 3.1 设计动机

当前所有预测步长都使用输入窗口最后一个观测值作为基准：

\[
B_h=X_t
\]

这相当于假设未来序列围绕当前值进行变化。如果历史流量或压力存在持续上升、下降趋势，恒定基准可能产生系统性偏差。

例如历史序列：

```text
100 → 103 → 106 → 109 → 112
```

当前值基准：

```text
112 → 112 → 112 → 112 → 112
```

线性趋势基准：

```text
115 → 118 → 121 → 124 → 127
```

趋势基准不一定始终更好，但它提供了一个值得验证的替代预测起点。

## 3.2 数学定义

对每个样本、每个变量，使用输入窗口拟合一阶线性趋势：

\[
k_c=
\frac{\sum_{i=1}^{L}(i-\bar{i})(x_{i,c}-\bar{x}_c)}
{\sum_{i=1}^{L}(i-\bar{i})^2+\epsilon}
\]

趋势基准：

\[
B_{trend,h,c}=X_{t,c}+h k_c
\]

最终预测：

\[
\boxed{
\hat{Y}_{t+h,c}=B_{trend,h,c}+g_\theta(X)_{h,c}
}
\]

这里的趋势斜率只由当前输入窗口计算，不使用未来真实值。

## 3.3 PyTorch 实现

```python
def trend_baseline(x, pred_len, eps=1e-8):
    # x: [B, L, C]
    # return: [B, H, C]
    B, L, C = x.shape

    t = torch.arange(
        L, device=x.device, dtype=x.dtype
    )
    t = t - t.mean()

    x_mean = x.mean(dim=1, keepdim=True)

    numerator = (
        (x - x_mean) * t.view(1, L, 1)
    ).sum(dim=1, keepdim=True)

    denominator = t.square().sum().clamp_min(eps)
    slope = numerator / denominator

    future_t = torch.arange(
        1, pred_len + 1,
        device=x.device, dtype=x.dtype
    ).view(1, pred_len, 1)

    baseline = x[:, -1:, :] + slope * future_t
    return baseline
```

将当前前向传播改为：

```python
h = self.encoder(h)
residual = self.head(self.norm(h)).transpose(1, 2)

baseline = trend_baseline(x, self.pred_len)
out = baseline + residual

return out
```

注意：上述代码假设 `x`、残差输出和预测目标处于相同数值空间。如果模型内部使用标准化或 RevIN，必须先明确其所在空间，不能混用归一化前后的数值。

## 3.4 必做消融

| 实验编号 | 趋势拟合窗口 | 基准 |
|---|---:|---|
| R0 | — | 最后一个值 |
| R1-10 | 最近 10 点 | 线性趋势 |
| R1-20 | 最近 20 点 | 线性趋势 |
| R1-30 | 最近 30 点 | 线性趋势 |
| R1-60 | 最近 60 点 | 线性趋势 |

建议先完成 R0、R1-20、R1-60 三组，再决定是否补齐其他窗口。

## 3.5 风险与判断

- 持续趋势可能受益于趋势外推。
- 工况切换、突变和周期变化可能导致线性外推过度。
- 输入窗口长度和趋势拟合窗口不必相同。
- 需要比较趋势基准自身的 MAE、RMSE，以及最终模型误差，判断改善究竟来自基准还是残差网络。

---

# 4. R2：自适应基准残差预测（Adaptive Baseline）

**优先级：高。建议在 R1 完成后实现。**

## 4.1 设计动机

固定使用最后值或线性趋势，都隐含了单一假设：

- 稳定工况可能更适合最后值基准；
- 持续变化工况可能更适合趋势基准；
- 突变工况下趋势外推可能不可靠。

因此，使用门控机制融合两种基准。

## 4.2 数学定义

\[
B_h=\alpha B_{trend,h}+(1-\alpha)B_{last}
\]

其中：

\[
B_{last}=X_t,\qquad \alpha=\sigma(MLP(z))
\]

\(z\) 为从历史窗口计算的统计特征，例如每个变量的均值、标准差和斜率。

最终：

\[
\boxed{\hat{Y}_h=B_h+g_\theta(X)_h}
\]

初版采用每个变量一个门控权重，避免一开始引入过多参数。

## 4.3 代码示例

初始化：

```python
self.baseline_gate = nn.Sequential(
    nn.Linear(n_channels * 3, 64),
    nn.GELU(),
    nn.Linear(64, n_channels),
    nn.Sigmoid()
)
```

前向传播示例：

```python
last = x[:, -1:, :]
trend = trend_baseline(x, self.pred_len)

mean = x.mean(dim=1)
std = x.std(dim=1, unbiased=False)
slope = compute_slope(x).squeeze(1)

features = torch.cat(
    [mean, std, slope], dim=-1
)

alpha = self.baseline_gate(features).unsqueeze(1)
baseline = alpha * trend + (1.0 - alpha) * last

out = baseline + residual
```

`compute_slope` 可以复用 R1 中的斜率计算逻辑。实际实现时应确保特征维度与 `n_channels * 3` 一致。

## 4.4 消融实验

| 实验 | 基准方式 |
|---|---|
| R2-A | 固定最后值 |
| R2-B | 固定趋势 |
| R2-C | 学习门控融合 |
| R2-D | 门控融合 + 不同变量独立权重 |

第一版不建议使用每个预测步长独立的门控权重；先确认每变量一个权重是否有效。

## 4.5 诊断门控是否真正有效

训练完成后保存每个数据集、每个变量的门控权重分布。

- \(\alpha\) 接近 0：模型倾向于最后值基准。
- \(\alpha\) 接近 1：模型倾向于趋势基准。
- \(\alpha\) 处于中间区域：模型使用两种基准融合。

如果所有样本的门控都接近同一个常数，说明门控可能退化为固定加权，未真正学习到工况差异。

---

# 5. R3：预测步长感知残差（Horizon-aware Residual）

**优先级：高。低成本，建议与 R1 分开验证后再组合。**

## 5.1 设计动机

当前模型虽然输出 H 个独立残差，但没有显式的残差幅度调节参数。可以为不同预测步长引入可学习缩放系数。

## 5.2 数学定义

\[
\hat{Y}_h=B_h+\beta_h\Delta Y_h
\]

\[
\beta_h=1+\gamma\tanh(a_h)
\]

其中：

- \(B_h\)：当前值基准或趋势基准；
- \(\Delta Y_h\)：原预测头输出；
- \(a_h\)：可学习参数；
- \(\gamma\)：限制缩放幅度的常数，初始可取 0.5。

## 5.3 代码实现

每个预测步长共享变量缩放：

```python
self.horizon_scale = nn.Parameter(
    torch.zeros(1, pred_len, 1)
)
```

前向传播：

```python
scale = 1.0 + 0.5 * torch.tanh(
    self.horizon_scale
)

out = baseline + scale * residual
```

每个预测步长、每个变量独立缩放：

```python
self.horizon_scale = nn.Parameter(
    torch.zeros(1, pred_len, n_channels)
)
```

第二种方式参数更多，应作为后续消融，不要一开始就使用。

## 5.4 必做实验

| 实验 | 缩放方式 |
|---|---|
| R3-A | 不缩放，原始残差 |
| R3-B | 每个预测步长共享变量缩放 |
| R3-C | 每步、每变量独立缩放 |
| R3-D | Trend Baseline + Horizon Scale |

报告 H=1、12、24、36、48、60 的 MAE 和 RMSE，观察改善是否集中在某些预测区间。

---

# 6. R4：双分支残差预测（Multi-scale Residual）

**优先级：中。作为结构扩展实验。**

## 6.1 设计动机

当前单个预测头需要同时拟合缓慢变化和快速波动。可以将残差预测拆成两个分支：

- Trend Head：预测较平滑的残差分量；
- Variation Head：预测快速变化的残差分量。

## 6.2 数学定义

\[
\Delta Y=\Delta Y_{trend}+\Delta Y_{variation}
\]

\[
\hat{Y}=B+\Delta Y_{trend}+\Delta Y_{variation}
\]

可选地对趋势分支增加平滑约束：

\[
L_{smooth}=
\frac{1}{H-1}
\sum_{h=1}^{H-1}
(\Delta Y_{trend,h+1}-\Delta Y_{trend,h})^2
\]

总损失：

\[
L=L_{forecast}+\lambda L_{smooth}
\]

## 6.3 代码示例

```python
self.trend_head = nn.Linear(
    d_model, pred_len
)

self.variation_head = nn.Sequential(
    nn.Linear(d_model, head_hidden),
    nn.GELU(),
    nn.Dropout(dropout),
    nn.Linear(head_hidden, pred_len)
)
```

前向传播：

```python
z = self.norm(h)

trend_residual = self.trend_head(
    z
).transpose(1, 2)

variation_residual = self.variation_head(
    z
).transpose(1, 2)

residual = trend_residual + variation_residual
out = baseline + residual
```

训练损失：

```python
forecast_loss = criterion(pred, target)

smooth_loss = (
    trend_residual[:, 1:, :]
    - trend_residual[:, :-1, :]
).square().mean()

loss = forecast_loss + lambda_smooth * smooth_loss
```

注意：确认张量形状始终为 `[B, H, C]`，上述差分沿预测步长维度进行。

## 6.4 消融

1. 单头残差。
2. 双头残差，不加平滑约束。
3. 双头残差，加平滑约束。
4. 不同 `lambda_smooth`。

先验证双头本身是否有效，再加入平滑约束。

---

# 7. R5：残差尺度归一化（Residual Scale Normalization）

**优先级：高。尤其值得研究跨数据集泛化。**

## 7.1 设计动机

不同数据集、不同变量的数值范围和波动幅度可能差异很大。直接预测原始残差，会让模型同时学习变化模式和残差尺度。

可以使用输入窗口统计量对残差进行尺度归一化。

## 7.2 数学定义

计算输入窗口统计量：

\[
\mu_c=\operatorname{Mean}(X_c),\quad
\sigma_c=\operatorname{Std}(X_c)+\epsilon
\]

模型预测归一化残差：

\[
\Delta Y_{norm}=g_\theta(X_{norm})
\]

恢复残差尺度：

\[
\Delta Y=\sigma\Delta Y_{norm}
\]

最终：

\[
\boxed{\hat Y=X_t+\sigma\Delta Y_{norm}}
\]

## 7.3 代码示例

```python
mean = x.mean(dim=1, keepdim=True)

std = x.std(
    dim=1,
    keepdim=True,
    unbiased=False
).clamp_min(1e-5)

x_norm = (x - mean) / std

# 将 x_norm 输入 iTransformer 主干
residual_norm = model_backbone(x_norm)

residual = residual_norm * std
out = x[:, -1:, :] + residual
```

## 7.4 与 RevIN 的关系

RevIN 对输入进行实例级归一化，并对预测结果进行反归一化。残差尺度归一化强调模型预测的是相对于历史波动尺度的增量。

两者可以组合，但必须统一数学定义和张量所在空间，避免重复归一化、重复反归一化。

## 7.5 消融实验

| 实验 | 归一化方式 |
|---|---|
| R5-A | 原始 residual |
| R5-B | 输入 RevIN |
| R5-C | 残差尺度归一化 |
| R5-D | RevIN + 残差尺度归一化 |

必须使用训练阶段确定的全局标准化参数，或只使用当前输入窗口可计算的实例统计量。不得从测试目标窗口计算归一化统计量。

---

# 8. R6：损失函数优化（Loss Optimization）

**优先级：高。无需改变模型结构。**

## 8.1 MSE

\[
L_{MSE}=\frac{1}{N}\sum_i(y_i-\hat y_i)^2
\]

优点是对大误差敏感；缺点是少数大误差点可能主导梯度。

## 8.2 Huber Loss

\[
L_\delta(e)=
\begin{cases}
\frac{1}{2}e^2,& |e|\leq\delta\\
\delta(|e|-\frac{1}{2}\delta),& |e|>\delta
\end{cases}
\]

代码：

```python
criterion = torch.nn.HuberLoss(delta=1.0)
loss = criterion(pred, target)
```

`delta` 应结合训练数据归一化尺度确定。

## 8.3 MSE + MAE

\[
L=\lambda L_{MSE}+(1-\lambda)L_{MAE}
\]

代码：

```python
loss = (
    0.7 * F.mse_loss(pred, target)
    + 0.3 * F.l1_loss(pred, target)
)
```

建议测试：

- 0.8 MSE + 0.2 MAE；
- 0.7 MSE + 0.3 MAE；
- 0.5 MSE + 0.5 MAE。

## 8.4 预测步长加权损失

\[
L=\frac{1}{H}\sum_{h=1}^{H}w_h L_h
\]

建议对比：

1. 所有步长等权；
2. 短期步长权重更高；
3. 长期步长权重更高。

权重必须在实验前定义，或仅通过验证集选择。不要根据测试集误差设计权重。

## 8.5 必做消融

| 实验 | 损失函数 |
|---|---|
| R6-A | MSE |
| R6-B | Huber |
| R6-C | 0.8 MSE + 0.2 MAE |
| R6-D | 0.7 MSE + 0.3 MAE |
| R6-E | 预测步长加权 MSE |

除了 MAE、RMSE、MAPE，还应关注 P95-APE 和 ER5%，判断损失调整是否改善尾部误差。

---

# 9. R7：训练数据增强（Training Augmentation）

**优先级：中。目标是提升噪声环境和跨工况泛化。**

所有数据增强只能用于训练集。验证集和测试集必须保持原始分布。

## 9.1 随机缩放

\[
X'=aX
\]

例如：

```python
scale = torch.empty(
    x.size(0), 1, 1, device=x.device
).uniform_(0.95, 1.05)

x_aug = x * scale
```

注意：多变量工业数据可能存在物理耦合，不能不加区分地对所有变量独立缩放。应优先采用整条样本共享缩放，或只对物理上允许变化的变量增强。

## 9.2 随机噪声

\[
X'=X+\epsilon,\quad
\epsilon\sim N(0,\sigma^2)
\]

代码：

```python
noise = torch.randn_like(x) * noise_std
x_aug = x + noise
```

`noise_std` 建议按训练集变量标准差设定，例如使用标准差的 0.5%、1%、2% 作为候选强度。

## 9.3 时间遮挡

随机选取一小段历史窗口，用局部均值或适当插值替换，模拟短时数据缺失。避免遮挡过长区间或关键工况切换点。

## 9.4 消融

| 实验 | 增强方式 |
|---|---|
| R7-A | 不增强 |
| R7-B | 随机缩放 |
| R7-C | 随机噪声 |
| R7-D | 时间遮挡 |
| R7-E | 缩放 + 噪声 |

---

# 10. R8：模型集成（Ensemble）

**优先级：后期。主要用于进一步提高稳定性。**

可以组合不同预测基准的模型：

- 模型 A：Last Value Residual；
- 模型 B：Trend Residual；
- 模型 C：Adaptive Baseline Residual。

\[
\hat Y=w_1\hat Y_A+w_2\hat Y_B+w_3\hat Y_C
\]

满足：

\[
w_i\geq0,\quad \sum_i w_i=1
\]

先在验证集上确定固定权重，再评估测试集。不要根据测试集真实误差动态选择模型。

集成需要额外推理计算，应同时报告精度收益、参数量、显存和推理时延。

---

# 11. 七个数据集的专项实验建议

根据当前提供的 MAE 相对改善结果，建议优先关注以下方向。这里是实验假设，不代表某项方法必然有效。

| 数据集 | 当前 MAE 相对基线变化 | 优先尝试 |
|---|---:|---|
| leakdb_hanoi1000 | +6.58% | Trend Residual、Horizon Scale |
| leakdb_net1 | +14.01% | Trend Residual、Horizon Scale |
| mianyang | +3.01% | Adaptive Baseline |
| psm | -3.11% | Adaptive Baseline、Huber |
| swat | +6.21% | Residual Normalization |
| wadi | +2.77% | Huber、Residual Normalization |
| wuhan | +19.16% | Trend Residual、Horizon Scale |

## 11.1 PSM 专项诊断

PSM 是当前唯一出现 MAE 退化的数据集。不要直接堆叠模块，先比较三种基准自身的预测误差：

1. Last Value Baseline；
2. Trend Baseline；
3. Adaptive Baseline。

进一步按预测步长计算基准误差，判断趋势外推是否在长预测区间产生过度偏移。

如果趋势基准明显差于最后值基准，应优先测试自适应融合，而不是强制使用趋势外推。

---

# 12. 实验执行计划

## 阶段一：低成本结构优化

| 实验编号 | 变体 | 目的 |
|---|---|---|
| E0 | R0：当前 residual | 基准 |
| E1 | Trend Residual | 验证趋势基准 |
| E2 | Horizon Scale | 验证步长缩放 |
| E3 | Trend + Horizon Scale | 验证组合效果 |
| E4 | Adaptive Baseline | 验证自适应基准 |

阶段一结束后，选出表现最好的结构作为新基线。

## 阶段二：归一化与双分支

| 实验编号 | 变体 | 目的 |
|---|---|---|
| E5 | 双分支残差 | 趋势和波动分离 |
| E6 | 残差尺度归一化 | 跨尺度适应 |
| E7 | RevIN | 非平稳性适应 |
| E8 | 双分支 + 平滑约束 | 趋势分支稳定性 |

## 阶段三：训练策略

| 实验编号 | 变体 | 目的 |
|---|---|---|
| E9 | Huber Loss | 大误差鲁棒性 |
| E10 | MSE + MAE | 综合误差优化 |
| E11 | Horizon Weighted Loss | 预测步长优化 |
| E12 | 数据增强 | 泛化能力 |
| E13 | 模型集成 | 预测稳定性 |

---

# 13. 评价指标与实验记录规范

## 13.1 必须报告的指标

- MAE；
- RMSE；
- MAPE；
- P95-APE；
- ER5%；
- 参数量；
- 单批次推理时间；
- 峰值显存（条件允许时）。

同时记录每个数据集的结果和七个数据集的宏观平均结果。

## 13.2 按预测步长报告

至少拆分：

- H=1；
- H=12；
- H=24；
- H=36；
- H=48；
- H=60。

建议绘制预测步长—MAE 曲线和预测步长—MAPE 曲线，判断模型是否只改善短期预测，或真正改善整个预测区间。

## 13.3 多随机种子

最终候选模型至少使用多个随机种子重复实验，报告均值和标准差。若计算资源有限，先用固定种子筛选，再对最终候选模型做多种子复验。

## 13.4 实验记录模板

每次实验记录：

| 字段 | 内容 |
|---|---|
| Experiment ID | 实验编号 |
| Model Variant | 模型变体 |
| Dataset | 数据集 |
| Seed | 随机种子 |
| Seq Len | 60 |
| Pred Len | 60 |
| Loss | 损失函数 |
| Normalization | 归一化方式 |
| Augmentation | 数据增强方式 |
| MAE | 结果 |
| RMSE | 结果 |
| MAPE | 结果 |
| P95-APE | 结果 |
| ER5% | 结果 |
| Parameters | 参数量 |
| Inference Time | 推理时延 |
| Notes | 其他观察 |

---

# 14. 代码实现与版本管理建议

建议不要直接覆盖现有 `itransformer_residual`，而是为每个变体注册独立配置，保证旧实验可以复现。

示意配置：

```python
VARIANT_CONFIGS = {
    "itransformer_residual": {
        "residual": True,
        "baseline_type": "last",
        "horizon_scale": False,
        "adaptive_baseline": False,
        "dual_residual_head": False,
        "residual_normalization": False,
    },

    "itransformer_trend_residual": {
        "residual": True,
        "baseline_type": "trend",
        "horizon_scale": False,
    },

    "itransformer_trend_horizon": {
        "residual": True,
        "baseline_type": "trend",
        "horizon_scale": True,
    },

    "itransformer_adaptive_residual": {
        "residual": True,
        "baseline_type": "adaptive",
        "horizon_scale": True,
    },
}
```

以上为配置设计示例，实际字段名需要与你的 `OptimizedITransformer` 和 `build_variant_model()` 接口保持一致。

建议增加以下模块：

```text
models/
    itransformer_backbone.py
    residual_baseline.py
    trend_baseline.py
    adaptive_baseline.py
    residual_heads.py
    normalization.py
    losses.py
```

如果当前工程是单文件离线脚本，也可以先在该脚本内实现，确认实验有效后再拆分模块。

---

# 15. 关键实现检查清单

每次新增变体后逐项检查：

- [ ] 输出张量形状为 `[B, H, C]`。
- [ ] 基准张量形状为 `[B, H, C]`。
- [ ] 残差张量形状为 `[B, H, C]`。
- [ ] 输入与输出的变量顺序一致。
- [ ] 残差与基准处于相同数值空间。
- [ ] 没有使用未来真实值计算趋势、门控或归一化统计量。
- [ ] 验证集和测试集没有参与训练数据增强。
- [ ] 变体参数量和配置已记录。
- [ ] 原始 R0 的代码和配置没有被覆盖。
- [ ] 使用相同数据划分和训练口径进行比较。
- [ ] 检查 NaN、Inf 和标准差接近零的情况。
- [ ] 记录各预测步长的误差。

---

# 16. 最终推荐路线

如果时间和算力有限，按以下顺序执行：

1. **R1 Trend Residual：** 首先测试最近 20 点和完整 60 点趋势基准。
2. **R3 Horizon Scale：** 测试每个预测步长共享变量的缩放参数。
3. **R1 + R3：** 组合趋势基准与预测步长缩放。
4. **R2 Adaptive Baseline：** 在最后值与趋势基准之间学习门控权重。
5. **R5 Residual Normalization：** 验证跨数据集尺度适应能力。
6. **R6 Huber Loss：** 研究噪声和大误差点对模型训练的影响。
7. **R4 Dual Residual Head：** 最后再引入双分支结构。
8. **R7/R8：** 研究增强和集成，作为后期实验。

## 最终建议

下一代模型优先命名为：

```text
itransformer_trend_horizon
```

其核心结构为：

\[
\boxed{
\hat Y_{t+h}
=
X_t+h k+
\left(1+\gamma\tanh(a_h)\right)
g_\theta(X)_h
}
\]

它只在当前模型基础上增加趋势基准和预测步长缩放，不改变 iTransformer Encoder。该结构参数增量极小，容易实现、复现和消融。

但它目前只是优先验证的候选方案，不应预先认定一定优于 R0。只有在七个数据集上完成同口径实验，并且多随机种子复验后，才能确定是否将其升级为新的主基线。
