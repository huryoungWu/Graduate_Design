# 基于 `itransformer_revin` 的进一步优化实施方案

> 基准代码：`run_itransformer_residual_opt_offline.py` 中的独立变体 `itransformer_revin`。  
> 基准结构：经典 iTransformer 倒置主干 + 输入窗口级 RevIN + Direct Forecasting。  
> 目标：提高预测精度、改善跨数据集泛化，并降低推理延迟。  
> 说明：以下均为待验证的实验方案，不代表必然提升。先做单项消融，再组合有效模块。

## 目录

1. 当前基线与核心判断
2. 统一实验约定
3. RevIN 归一化优化
4. 预测基准与输出结构优化
5. Encoder 结构优化
6. 输入特征与多尺度优化
7. 损失函数与训练策略
8. 推理加速与轻量化
9. 推荐组合模型
10. 实验矩阵与执行顺序
11. 数据集专项假设
12. 评估与防泄漏检查
13. 最终执行清单

---

# 1. 当前基线与核心判断

## 1.1 当前模型结构

输入 `x` 已经过训练集拟合的全局标准化，形状 `[B,L,C]`。模型对每个样本、每个通道沿时间维计算窗口统计量：

\[
\mu=\operatorname{Mean}(X,dim=time),\quad
\sigma=\operatorname{Std}(X,dim=time)
\]

\[
\tilde X=(X-\mu)/\max(\sigma,10^{-5})
\]

随后经过倒置嵌入、Transformer Encoder 和预测头：

```text
X [B,L,C]
  ↓ 窗口级 mean/std
RevIN：(X-μ)/σ
  ↓ transpose
[B,C,L]
  ↓ Linear(60→128) + Variable Embedding
[B,C,128]
  ↓ Transformer Encoder × 3
(d_model=128, nhead=8, FFN=256)
  ↓ LayerNorm
  ↓ Linear(128→60)
  ↓ transpose [B,60,C]
反归一化：Y_hat = μ + σ × Y_norm
```

核心公式：

\[
\boxed{\hat Y=\mu^{(w)}+\sigma^{(w)}
g_\theta\left((X-\mu^{(w)})/\sigma^{(w)}\right)}
\]

当前模型没有最后值残差基准。代码中的 `residual` 变量只是预测头输出，不代表执行了 `x[:, -1:, :] + ...`。

## 1.2 当前阶段性结果

你提供的五个数据集结果（RevIN 当前为 10 epochs）：

| 模型 | MAE | RMSE | MAPE | P95-APE | ER5% | 延迟(ms) |
|---|---:|---:|---:|---:|---:|---:|
| `itransformer_residual` | 8.793 | 15.55 | 7.038 | 18.72 | 26.95 | 0.813 |
| `itransformer_revin` | **6.809** | **13.98** | **5.440** | **13.67** | **23.49** | 0.856 |
| `itransformer_residual_scale` | 7.190 | 14.18 | 5.655 | 14.44 | 24.43 | 0.854 |
| `itransformer_adaptive_revin` | 7.111 | 14.03 | 5.642 | 14.42 | 24.36 | 1.428 |
| `itransformer_adaptive` | 8.503 | 15.24 | 6.947 | 18.28 | 26.70 | 1.288 |

相对 `itransformer_residual`，当前 RevIN 的 MAE 改善约 22.57%、MAPE 改善约 22.70%、P95-APE 改善约 26.96%、ER5% 改善约 12.83%；延迟增加约 5.3%。

**判断：** 当前 RevIN 应作为新主基线。后续重点是优化窗口统计量、预测基准、未来尺度恢复，并寻找 Encoder 压缩空间。当前结果仅覆盖五个数据集且训练 10 epochs；正式比较前要统一训练配置并补齐 WADI、Wuhan。

---

# 2. 统一实验约定

## 2.1 基线配置

| 项目 | 设置 |
|---|---|
| 输入长度 L / 预测长度 H | 60 / 60 |
| d_model / nhead | 128 / 8 |
| Encoder 层数 | 3 |
| FFN | 256 |
| dropout / activation | 0.1 / GELU |
| 预测头 | Linear(128→60) |
| 归一化 | 当前窗口级 mean/std RevIN |
| 损失 | MSE |
| 数据集 | LeakDB Hanoi1000、LeakDB Net1、Mianyang、PSM、SWaT、WADI、Wuhan |

## 2.2 公平比较原则

所有模型统一数据划分、样本窗口、输入输出长度、目标通道、全局标准化、batch size、优化器、学习率策略、训练预算、随机种子、checkpoint 选择规则和指标计算空间。先用固定种子快速筛选，再对候选模型至少使用 3 个随机种子复验，报告均值和标准差。

建议新增变体命名：`revin_affine`、`revin_weighted`、`revin_robust`、`revin_trend`、`revin_trend_residual`、`revin_dual`、`revin_horizon`、`revin_layer2`、`revin_d64`。

---

# 3. RevIN 归一化优化

## R1. Learnable Affine RevIN（可学习仿射参数）

**目的：** 让模型学习不同变量适合的归一化尺度和偏移。

\[
\tilde X=\gamma\odot\frac{X-\mu}{\sigma}+\beta
\]

反归一化必须严格使用逆变换：

\[
\hat Y=\left(\frac{\hat Y_{norm}-\beta}{\gamma}\right)\sigma+\mu
\]

实现示意：

```python
self.revin_gamma = nn.Parameter(torch.ones(1, 1, n_channels))
self.revin_beta = nn.Parameter(torch.zeros(1, 1, n_channels))

x_norm = (x - mean) / std
x_norm = x_norm * self.revin_gamma + self.revin_beta

# pred_norm 是 affine-normalized 空间中的预测
pred_base = (pred_norm - self.revin_beta) / self.revin_gamma
out = mean + std * pred_base
```

建议 `gamma` 使用正值参数化（例如 `softplus(raw_gamma)+eps`），避免接近零导致反变换不稳定。初始化 gamma=1、beta=0。消融：只学 gamma、只学 beta、两者都学。

## R2. Robust RevIN（鲁棒统计归一化）

**目的：** 减少输入窗口极端值对均值和标准差的影响。

\[
m=\operatorname{Median}(X),\quad s=Q_{75}(X)-Q_{25}(X)
\]

\[
\tilde X=(X-m)/\max(s,\epsilon),\quad
\hat Y=m+s\hat Y_{norm}
\]

```python
median = x.median(dim=1, keepdim=True).values
q25 = torch.quantile(x, 0.25, dim=1, keepdim=True)
q75 = torch.quantile(x, 0.75, dim=1, keepdim=True)
scale = (q75 - q25).clamp_min(1e-5)
x_norm = (x - median) / scale
# out = median + scale * pred_norm
```

可比较 Median+IQR、Median+MAD、截尾均值+标准差。分位数计算可能增加推理开销，因此必须实测；如果延迟明显上升，可仅保留为鲁棒精度版本。

## R3. Weighted RevIN（时间加权统计）

**目的：** 提高近期观测对窗口统计量的贡献。

\[
w_i=\frac{\exp[-\lambda(L-i)]}{\sum_j\exp[-\lambda(L-j)]}
\]

\[
\mu_w=\sum_iw_iX_i,\quad
\sigma_w^2=\sum_iw_i(X_i-\mu_w)^2
\]

\[
\tilde X=(X-\mu_w)/(\sigma_w+\epsilon)
\]

先比较均匀权重、弱/中/强固定指数衰减；有效后再尝试可学习 `lambda`。近期权重过高可能放大最后几个点的噪声。

## R4. Detrended RevIN（趋势分离归一化）

**目的：** 将慢变化趋势和短期波动分开处理。

\[
X=T+R,\quad R=X-T
\]

对残差做 RevIN：

\[
\tilde R=(R-\mu_R)/(\sigma_R+\epsilon)
\]

模型预测未来残差，再与仅由历史窗口估计的趋势外推相加：

\[
\hat Y=\hat T+\mu_R+\sigma_Rg_\theta(\tilde R)
\]

第一版比较移动平均、线性拟合和指数平滑。所有趋势只能由输入历史窗口计算。工况突变时趋势外推可能失效，因此必须与 Direct RevIN 对照。

## R5. Dynamic Scale Recovery（动态未来尺度恢复）

**目的：** 检验历史窗口标准差能否代表未来波动尺度。

\[
\hat Y=\mu+\sigma s_\theta(X)\hat Y_{norm}
\]

第一版让 `scale_factor` 每变量一个值 `[B,1,C]`，避免自由度过高：

```python
self.scale_head = nn.Sequential(
    nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 1)
)
# 假设 z 为 [B,C,d_model]
scale = 1.0 + 0.5 * torch.tanh(self.scale_head(z))  # [B,C,1]
scale = scale.transpose(1, 2)                       # [B,1,C]
out = mean + std * scale * pred_norm
```

需核对真实代码中的 `z` 维度。限制尺度范围，监控尺度分布，避免模型通过无限放大尺度拟合训练集。

## R6. Learnable Statistics（统计量校正）

\[
\mu'=\mu+\Delta\mu_\theta,\quad
\sigma'=\sigma\exp(\Delta s_\theta)
\]

校正量只能由当前输入窗口特征产生。该方向与 R5 有重叠，建议先完成 R5，再判断是否需要额外校正。

---

# 4. 预测基准与输出结构优化

## R7. RevIN + Last Residual

比较窗口均值基准与最后观测值基准：

\[
Y_{direct}=\mu+\sigma g_\theta(\tilde X)
\]

\[
Y_{last}=X_{last}+\sigma g_\theta(\tilde X)
\]

这与已有 `itransformer_residual_scale` 思路接近。先核对实现是否完全一致，将其作为对照，不要重复实现相同模型。

## R8. Direct + Residual 双分支融合

**目的：** 检验 Direct 和 Last Residual 是否互补。

\[
Y_d=\mu+\sigma g_d(\tilde X),\quad
Y_r=X_{last}+\sigma g_r(\tilde X)
\]

\[
\hat Y=\alpha Y_d+(1-\alpha)Y_r,\quad
\alpha=\operatorname{Sigmoid}(MLP(c))
\]

第一版 `alpha` 为每变量一个门控值 `[B,1,C]`，输入特征可用 last、mean、std。先共享 Encoder，分别使用 Direct Head 和 Residual Head，再融合。记录门控分布，确认两个分支是否都被使用。

```text
X → RevIN → iTransformer Encoder
                  ├─ Direct Head → μ + σ × Direct
                  └─ Residual Head → X_last + σ × Residual
                                  ↓
                              Adaptive Gate
                                  ↓
                                输出
```

## R9. Trend Residual（趋势基准残差）

**目的：** 用历史趋势外推作为预测基准，让网络学习趋势之外的修正。

\[
B_h=X_{last}+hk
\]

\[
\hat Y_h=B_h+\sigma g_\theta(\tilde X)_h
\]

`k` 由历史窗口最小二乘拟合。比较最近 15、30、60 点拟合。趋势只使用输入窗口；突变工况可能导致过度外推。

## R10. Horizon-aware Output（预测步长感知输出）

方案 A：步长缩放：

\[
\hat Y_h=\mu+\sigma\beta_hg_\theta(\tilde X)_h,\quad
\beta_h=1+\gamma\tanh(a_h)
\]

```python
self.horizon_scale = nn.Parameter(torch.zeros(1, pred_len, 1))
beta = 1.0 + 0.5 * torch.tanh(self.horizon_scale)
out = mean + std * beta * pred_norm
```

方案 B：步长偏置 `out = μ + σ * (pred_norm + bias_h)`。方案 C：给每个 horizon 增加可学习 embedding。优先测试 A，参数少且易解释。

## R11. MLP Forecasting Head

将 `Linear(d_model, pred_len)` 替换为：

```python
self.head = nn.Sequential(
    nn.Linear(d_model, 128),
    nn.GELU(),
    nn.Dropout(0.1),
    nn.Linear(128, pred_len)
)
```

比较 Linear、两层 MLP、瓶颈 MLP。MLP 会增加参数和时延，数据不足时可能过拟合，不默认它一定更好。

## R12. Multi-scale Forecasting Head

分短、中、长期预测头，例如 1～12、13～36、37～60 步：

\[
\hat Y_h=w_{s,h}Y_{s,h}+w_{m,h}Y_{m,h}+w_{l,h}Y_{l,h}
\]

每个预测步长必须有有效输出。第一版共享 Encoder，只增加轻量输出头，避免复制多套 Transformer。

---

# 5. Encoder 结构优化

## R13. 减少 Encoder 层数

| 变体 | d_model | nhead | layers | FFN |
|---|---:|---:|---:|---:|
| Base | 128 | 8 | 3 | 256 |
| Layer2 | 128 | 8 | 2 | 256 |
| Layer1 | 128 | 8 | 1 | 256 |
| Small | 64 | 4 | 2 | 128 |
| Tiny | 32 | 4 | 2 | 64 |

先单独测试 3→2→1 层，不要同时改变隐藏维度。

## R14. 缩小 FFN

当前 FFN 为 `128→256→128`，比较隐藏维度 192、128、64。保持其他配置不变，确认 FFN 是否为计算瓶颈。

## R15. 降低 d_model

比较 128/8 heads、96/4 heads、64/4 heads、32/4 heads。`d_model` 必须能被 `nhead` 整除。绘制精度—延迟折中曲线。

## R16. Sparse Variable Attention

研究变量间是否存在稀疏依赖：

\[
A=\operatorname{Softmax}(QK^T/\sqrt d)
\]

可尝试 Top-k 变量关系或结构化稀疏注意力。但普通 Top-k 如果仍先计算完整注意力矩阵，不一定减少计算量；真正加速需要稀疏算子。优先作为精度/可解释性研究。

## R17. Shared Encoder Layer

多次复用同一个 Transformer 层可以减少参数量：

```python
for _ in range(num_layers):
    h = self.shared_layer(h)
```

但计算次数不变，不保证降低推理延迟，且可能降低表达能力。主要用于参数存储压缩研究。

---

# 6. 输入特征与多尺度优化

## R18. 历史统计特征增强

从当前输入窗口计算 mean、std、max、min、last、线性趋势斜率、一阶差分均值和标准差：

\[
S=[\mu,\sigma,\max,\min,x_{last},k,\mu_{\Delta x},\sigma_{\Delta x}]
\]

\[
z'=z+MLP(S)
\]

第一版只加入 last、mean、std、slope 四种特征。所有特征只从当前历史窗口计算。

## R19. Differential Input（差分输入分支）

\[
\Delta X_t=X_t-X_{t-1}
\]

```text
X  → iTransformer 主分支 ──┐
                           ├─ 融合 → Forecast Head
ΔX → 轻量差分分支 ─────────┘
```

先测试一阶差分。差分分支应保持变量对应关系，避免引入未来信息。

## R20. Multi-scale Historical Input

同时使用最近 15、30、60 个点：

```text
最近15点 → Projection ─┐
最近30点 → Projection ─┼→ Fusion → Encoder/Head
最近60点 → Projection ─┘
```

优先共享 Encoder 或使用轻量投影，不要直接复制三套完整 Encoder。比较精度增益是否值得额外延迟。

## R21. Temporal Conv Frontend

在 Transformer 前增加轻量一维卷积：

\[
X_{conv}=Conv1D(X)
\]

比较 kernel=3、kernel=5、两层轻量卷积和深度可分离卷积。保持时间长度和变量对应关系。

---

# 7. 损失函数与训练策略

## R22. Huber Loss

\[
L_\delta(e)=
\begin{cases}
\frac12e^2,&|e|\leq\delta\\
\delta(|e|-\frac12\delta),&|e|>\delta
\end{cases}
\]

```python
criterion = torch.nn.HuberLoss(delta=1.0)
loss = criterion(pred, target)
```

`delta` 按训练目标所在尺度选择。比较 MAE、RMSE、P95-APE，不能只看单一指标。

## R23. MSE + MAE 混合损失

\[
L=\lambda L_{MSE}+(1-\lambda)L_{MAE}
\]

```python
loss = (
    0.7 * F.mse_loss(pred, target)
    + 0.3 * F.l1_loss(pred, target)
)
```

比较 0.8/0.2、0.7/0.3、0.5/0.5，权重只通过验证集选择。

## R24. Horizon-weighted Loss

\[
L=\frac1H\sum_{h=1}^{H}w_hL_h
\]

比较等权、短期权重较高、长期权重较高。若最终指标是完整 60 步平均误差，不要过度偏向少数步长。报告 H=1、12、24、36、48、60 的分段误差。

## R25. 训练轮数与学习率策略

当前 RevIN 为 10 epochs，而部分 residual 实验为 50 epochs，必须统一训练预算。建议比较 10、20、30、50 epochs，按验证集保存最佳 checkpoint。学习率可比较当前 CosineLR、OneCycleLR、Warmup+CosineLR、ReduceLROnPlateau。不要只凭训练损失选模型。

---

# 8. 推理加速与轻量化

## L1. 减少 Encoder 层数

优先比较 3、2、1 层，记录精度、参数量和延迟。

## L2. 降低 d_model

比较 128、96、64、32，并同步设置合法的 attention heads。

## L3. 缩小 FFN

比较 256、192、128、64。建议在确定层数后再单独搜索。

## L4. 保持轻量 Linear Head

当前预测头已经较轻。若 MLP Head 没有稳定收益，低延迟版本保留 Linear。

## L5. 混合精度推理

```python
model.eval()
with torch.inference_mode():
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        pred = model(x)
```

也可比较 BF16。检查数值误差、NaN、指标变化和实际延迟。CPU 需单独评估支持情况。

## L6. `torch.compile`

```python
model = torch.compile(model)
```

固定输入形状时可测试。预热后测稳定延迟，首次编译耗时另行记录。小模型不保证更快。

## L7. SDPA / Flash Attention

确认当前 PyTorch、GPU 和 Transformer 实现是否已经自动使用高效 attention kernel。用 profiler 和实测验证，避免重复优化。

## L8. 分段计时

分别测量输入准备/数据搬运、RevIN、Embedding、Encoder、Head、反归一化和端到端时间。

```python
torch.cuda.synchronize()
start = time.perf_counter()
with torch.inference_mode():
    pred = model(x)
torch.cuda.synchronize()
elapsed = time.perf_counter() - start
```

预热后重复多轮，报告 median 和 P95。固定设备、batch size、dtype、输入形状和线程数。

---

# 9. 推荐组合模型

## A. RevIN + Trend Residual（优先级高）

\[
B_h=X_{last}+hk,\quad
\hat Y_h=B_h+\sigma g_\theta(\tilde X)_h
\]

改动小、参数少，适合优先验证。突变工况可能导致趋势外推失效。

## B. RevIN + Adaptive Baseline

\[
B_h=\alpha X_{last}+(1-\alpha)(X_{last}+hk)
\]

\[
\hat Y_h=B_h+\sigma g_\theta(\tilde X)_h
\]

第一版每变量一个门控权重，研究不同变量是否需要不同预测基准。

## C. RevIN + Direct/Residual Dual Head

\[
Y_d=\mu+\sigma g_d(\tilde X),\quad
Y_r=X_{last}+\sigma g_r(\tilde X)
\]

\[
\hat Y=\alpha Y_d+(1-\alpha)Y_r
\]

先共享 Encoder，避免两套 Encoder 增加延迟。重点验证两种预测范式是否互补。

## D. RevIN + Multi-scale + Horizon Head

\[
Z=Fusion(Z_{15},Z_{30},Z_{60}),\quad
\hat Y_h=\mu+\sigma Head(Z,e_h)
\]

表达能力较强但结构复杂，放到后期研究。

## E. Lightweight RevIN-iTransformer

| 配置 | d_model | heads | layers | FFN |
|---|---:|---:|---:|---:|
| Base | 128 | 8 | 3 | 256 |
| Light-A | 128 | 8 | 2 | 128 |
| Light-B | 64 | 4 | 2 | 128 |
| Light-C | 64 | 4 | 1 | 128 |
| Tiny | 32 | 4 | 2 | 64 |

保留 RevIN 和 Linear Head，逐级压缩。按精度—延迟 Pareto 前沿选择模型。

---

# 10. 实验矩阵与执行顺序

## 第一轮：归一化机制

| ID | 变体 | 改动 |
|---|---|---|
| E00 | `itransformer_revin` | 当前基线 |
| E01 | `revin_affine` | Gamma + Beta |
| E02 | `revin_weighted` | 加权均值/方差 |
| E03 | `revin_robust` | Median + IQR |
| E04 | `revin_trend` | 趋势分离归一化 |
| E05 | `revin_scale_recovery` | 动态未来尺度 |

## 第二轮：预测基准与输出头

| ID | 变体 | 改动 |
|---|---|---|
| E06 | `revin_last` | 最后值残差 |
| E07 | `revin_trend_residual` | 线性趋势残差 |
| E08 | `revin_adaptive` | Last/Trend 门控 |
| E09 | `revin_dual` | Direct + Residual 双头 |
| E10 | `revin_horizon` | Horizon scale |
| E11 | `revin_mlp_head` | MLP 预测头 |
| E12 | `revin_multiscale_head` | 多尺度预测头 |

## 第三轮：特征提取

| ID | 变体 | 改动 |
|---|---|---|
| E13 | `revin_stats` | 历史统计特征 |
| E14 | `revin_diff` | 一阶差分分支 |
| E15 | `revin_multiscale` | 15/30/60 多尺度输入 |
| E16 | `revin_conv` | 时间卷积前端 |
| E17 | `revin_sparse_attention` | 稀疏变量关系 |

## 第四轮：轻量化与训练

| ID | 变体 | 改动 |
|---|---|---|
| E18 | `revin_layer2` | Encoder 3→2 |
| E19 | `revin_layer1` | Encoder 3→1 |
| E20 | `revin_d64` | d_model=64 |
| E21 | `revin_ffn128` | FFN=128 |
| E22 | `revin_huber` | Huber |
| E23 | `revin_mse_mae` | 混合损失 |
| E24 | `revin_horizon_loss` | 步长加权损失 |
| E25 | `revin_amp` | 混合精度推理 |
| E26 | `revin_compile` | torch.compile |

每轮先做单项筛选，只对有效候选做组合。无需机械地把所有实验全部跑完。

---

# 11. 数据集专项假设

以下是待验证假设，不是已确认结论：

| 数据集 | 优先测试 | 待验证问题 |
|---|---|---|
| LeakDB Hanoi1000 | Trend Residual、Weighted RevIN | 趋势和近期统计是否有帮助 |
| LeakDB Net1 | Trend Residual、Multi-scale | 不同时间尺度是否互补 |
| Mianyang | Adaptive Baseline、Direct/Residual 融合 | 工况变化下预测基准是否互补 |
| PSM | Robust RevIN、Huber、Adaptive Baseline | 异常波动和尺度变化的影响 |
| SWaT | Robust RevIN、Dynamic Scale Recovery | 异常值和未来波动尺度的影响 |
| WADI | 先跑基线，再按误差特征选方向 | 不预设改进方向 |
| Wuhan | 先跑基线，再按误差特征选方向 | 不预设改进方向 |

## 建议增加的诊断实验

对每个数据集测量：

1. 历史窗口均值与未来窗口均值的差；
2. 历史窗口标准差与未来窗口标准差的差；
3. 最后值到未来第 1、12、24、60 步的误差；
4. 历史趋势外推到未来各步的误差；
5. Direct、Last、Trend 三种基准在各预测步长的误差。

这样可以判断误差来自统计量恢复、预测基准还是预测头，而不是盲目增加网络模块。

---

# 12. 评估与防泄漏检查

## 12.1 指标

精度：MAE、RMSE、MAPE、P95-APE、ER5%。  
效率：参数量、FLOPs/MACs（可可靠测量时）、模型前向延迟、端到端延迟、吞吐量、峰值显存。  
稳定性：至少 3 个随机种子的均值和标准差、逐数据集指标、分预测步长指标、最差数据集表现。

## 12.2 延迟报告

注明设备、batch size、dtype、是否包含数据搬运、RevIN 和反归一化、预热次数、重复次数。报告 median 和 P95，避免只给单次时间。

## 12.3 防泄漏检查

- 全局标准化参数只由训练集拟合；
- RevIN mean/std 只从当前输入历史窗口计算；
- 趋势斜率只从当前输入窗口计算；
- 不使用未来目标窗口的均值、标准差、分位数或趋势；
- 不根据测试集指标选择权重或超参数；
- 验证集用于模型选择，测试集只做最终评估；
- 同时报告逐数据集结果和跨数据集宏平均。

## 12.4 实验记录模板

| 字段 | 记录内容 |
|---|---|
| experiment_id / model_name | 实验编号和模型名 |
| code_version | 代码版本或 commit |
| dataset / seed | 数据集、随机种子 |
| epochs / best_epoch | 训练轮数、最佳轮数 |
| MAE/RMSE/MAPE | 精度 |
| P95-APE/ER5% | 尾部误差 |
| params | 参数量 |
| latency_median/P95 | 延迟 |
| peak_memory | 峰值显存 |
| notes | 关键观察 |

---

# 13. 最终执行清单

## 第一阶段：先跑这 6 个实验

| 顺序 | 实验 | 目的 |
|---:|---|---|
| 1 | `revin_affine` | 验证可学习归一化参数 |
| 2 | `revin_trend_residual` | 验证趋势预测基准 |
| 3 | `revin_horizon` | 验证预测步长修正 |
| 4 | `revin_dual` | 验证 Direct/Residual 互补性 |
| 5 | `revin_layer2` | 验证减少 Encoder 层数 |
| 6 | `revin_d64` | 验证降低隐藏维度 |

## 第二阶段：按结果组合

- `revin_affine` 稳定有效：与最佳趋势/输出头方案组合；
- `revin_trend_residual` 有收益：再测试 Adaptive Baseline；
- `revin_dual` 有收益：分析门控值和不同 horizon 的贡献；
- `revin_horizon` 有收益：与最佳预测基准组合；
- `revin_layer2` 或 `revin_d64` 精度损失很小：保留为轻量化候选；
- Robust RevIN 提升鲁棒性但延迟较高：可保留为精度版本，不强行用于低延迟版本。

## 第三阶段：形成两条路线

### 精度优先

```text
RevIN（经验证的统计机制）
        ↓
iTransformer Encoder
        ↓
Direct / Residual / Trend 预测头
        ↓
经验证的融合门控
        ↓
Horizon-aware 输出
```

只保留有独立消融证据的模块。

### 低延迟优先

```text
RevIN
  ↓
Linear Embedding
  ↓
2-layer 或更小 iTransformer
  ↓
Linear Forecast Head
  ↓
Prediction
```

用精度—延迟 Pareto 前沿选择模型，而不是只看最低 MAE 或最低延迟。

---

## 总结

当前 `itransformer_revin` 已经是有竞争力的主基线。最值得优先验证的方向是：

1. 归一化机制：Affine RevIN、Weighted RevIN；
2. 预测基准：Trend Residual、Direct/Residual 双分支；
3. 预测步长：Horizon-aware Output；
4. 轻量化：Encoder 3 层降到 2 层、d_model 128 降到 64；
5. 训练目标：Huber、MSE+MAE。

**核心原则：单项验证、统一训练条件、验证集选型、测试集只做最终评估。** 不要一开始把所有模块堆叠在一起，否则即使精度提高，也无法确认是哪项改进带来的收益。
