## 一、评价指标定义

### 1.1 基础误差指标

设第 $d$ 个数据集上某模型对通道 $c$、预测步 $h$、测试窗口 $t$ 的物理量纲预测为 $\hat y_{t,h,c}$，真实值为 $y_{t,h,c}$；模型共有 $C$ 个通道，每个通道有 $N_c$ 个测试点（$NH$ 个 $(t,h)$ 组合）。逐通道先计算 $s_c=P_{99}(|y_{\cdot,\cdot,c}|)$；若 $s_c\le 10^{-8}$ 或掩码点数不足 $\max(30,0.2NH)$，该通道视为无效（excluded），其余为有效通道集合 $\mathcal C_{valid}$。另：`wuhan` 的 16 个累计流量/累计电度积分量通道在评估时从有效通道中剔除（见 `data.py` 的 `INTEGRAL_CHANNELS`），有效通道 105→89。

逐通道基准掩码（M0，默认）：$M_c^{(1)}$ 为满足 $|y_{t,h,c}|>0.01\cdot s_c$ 的测试点 $(t,h)$ 集合。

**MAE（平均绝对误差，原始物理量纲，越小越好）**：

$$\mathrm{MAE}=\frac{1}{|\mathcal C_{valid}|}\sum_{c\in\mathcal C_{valid}}\frac{1}{NH}\sum_{t,h}|\hat y_{t,h,c}-y_{t,h,c}|$$

**RMSE（均方根误差，先逐通道再对有效通道宏平均，越小越好）**：

$$\mathrm{RMSE}=\frac{1}{|\mathcal C_{valid}|}\sum_{c\in\mathcal C_{valid}}\sqrt{\frac{1}{NH}\sum_{t,h}(\hat y_{t,h,c}-y_{t,h,c})^2}$$

**MAPE（平均绝对百分比误差，越小越好）**：对有效通道 $c$ 与掩码点计算

$$\mathrm{APE}_{t,h,c}=100\cdot\frac{|\hat y_{t,h,c}-y_{t,h,c}|}{|y_{t,h,c}|},\qquad \mathrm{MAPE}=\frac{1}{|\mathcal C_{valid}|}\sum_{c\in\mathcal C_{valid}}\frac{1}{|M_c|}\sum_{(t,h)\in M_c}\mathrm{APE}_{t,h,c}$$

其中 $M_c$ 默认取 $M_c^{(1)}$（1%×P99）。针对近零值导致的 MAPE 异常，本次对四个数据集采用更新口径：

- `psm`（AMP）：只保留幅值足够通道，即满足 $\mathrm{median}(|y_c|)\ge 0.10\cdot s_c$ 且 $\mathrm{median}(|y_c|)\ge 0.10\cdot\mathrm{median}_k \mathrm{median}(|y_k|)$ 的通道集合 $\mathcal C_{amp}$；在 $\mathcal C_{amp}$ 上沿用 $M_c^{(1)}$ 掩码计算 MAPE；
- `sml_machine-1-1`、`sml_machine-1-2`、`sml_machine-2-1`（M5）：点掩码阈值提高到 5%×P99，$M_c^{(5)}$ 为满足 $|y_{t,h,c}|>0.05\cdot s_c$ 的测试点 $(t,h)$ 集合；在 $M_c^{(5)}$ 上计算 APE 后对有效通道平均。

**P95-APE（95% 分位绝对百分比误差，越小越好）**：

$$\text{P95-APE}=\frac{1}{|\mathcal C_{valid}|}\sum_{c\in\mathcal C_{valid}}P_{95}\left(\mathrm{APE}_{c}\right)$$

其中 $P_{95}(\mathrm{APE}_{c})$ 表示通道 $c$ 在掩码点 $(t,h)\in M_c$ 上的 APE 的 95% 分位数。

**ER5%（绝对百分比误差超过 5% 的点占比，%）**：

$$\mathrm{ER5}=\frac{100}{|\mathcal C_{valid}|}\sum_{c\in\mathcal C_{valid}}\frac{1}{|M_c|}\sum_{(t,h)\in M_c}\mathbf{1}\left(\mathrm{APE}_{t,h,c}>5\right)$$

### 1.2 泛化性、鲁棒性、跨领域稳定性

先定义每个数据集（或 mode×dataset 任务）上的**相对最优比值**：对模型 $i$、指标 $m$、任务 $d$（$d\in\mathcal D$ 为 12 个数据集，跨 mode 分别计算），

$$r_{i,m,d}=\frac{x_{i,m,d}}{\min_{k}x_{k,m,d}}$$

其中 $x_{i,m,d}$ 为原始指标值（越小越好），因此 $r\ge 1$，$1$ 表示该任务最优，越大越差。

**泛化性（Generalization，越小越好）**：五个基础指标（记为集合 $\mathcal M$，含 MAE、RMSE、MAPE、P95-APE、ER5）相对最优比值的均值：

$$G_i=\frac{1}{5}\sum_{m\in\mathcal M}\frac{1}{|\mathcal D|}\sum_{d\in\mathcal D}r_{i,m,d}$$

**鲁棒性（Robustness，越小越好）**：对 4 种输入扰动条件 $\mathcal K$（高斯噪声 $\sigma=0.01$、$\sigma=0.05$，随机缺失 $0.05$、$0.10$），在每个（数据集, 扰动条件）下计算扰动后 MAE 的相对最优比值，再对条件与数据集平均：

$$R_i=\frac{1}{4}\sum_{k\in\mathcal K}\frac{1}{|\mathcal D|}\sum_{d\in\mathcal D}\frac{\mathrm{MAE}_{i,d}^{\mathrm{pert}(k)}}{\min_{q}\mathrm{MAE}_{q,d}^{\mathrm{pert}(k)}}$$

若旧结果不含扰动字段，则回退到时间段代理 $rel=(\mathrm{test\ MAE}-\mathrm{val\ MAE})/|\mathrm{val\ MAE}|$；本汇报的 H=60 结果均有实测扰动，使用上式定义。

**跨领域稳定性（Cross-domain Stability，越小越好）**：同时惩罚平均相对表现差和跨数据集波动大：

$$S_i=G_i+\frac{1}{5}\sum_{m}\sqrt{\frac{1}{|\mathcal D|}\sum_{d\in\mathcal D}\left(r_{i,m,d}-\bar r_{i,m}\right)^2}$$

其中 $\bar r_{i,m}=\frac{1}{|\mathcal D|}\sum_d r_{i,m,d}$；第一项为泛化性水平，第二项为 5 个指标跨数据集比值的总体标准差均值。该定义避免“稳定地最差（std=0）”模型获得高分。

**实时性（Latency）**：

- 实时性 $L_i=\frac{1}{|\mathcal D|}\sum_{d} \ell_{i,d}$，其中 $\ell_{i,d}$ 为 `latency.median_ms`（batch=1、GPU 上预热 20 次、重复 200 次的中位单步前向延迟，ms，越小越实时）；
- 在熵权评分中按 $r=L/\min L$ 转为相对最优比值参与计算。

### 1.3 稳健缩尾、熵权法与综合评分

对每个指标列（9 个指标）先做 **Tukey 围栏 + 对数软截断**（避免极端离群值拉大极差）：令 $Q_1,Q_3$ 为列的四分位数，$IQR=Q_3-Q_1$，围栏为 $[Q_1-1.5IQR,\ Q_3+1.5IQR]$，对围栏外的值：

$$w=\text{fence}\pm k\ln\left(1+\frac{|x-\text{fence}|}{k}\right),\qquad k=0.25\cdot IQR$$

再做 cost 型极差正向化（越大越好）：

$$y_{ij}=\frac{\max_i w_{ij}-w_{ij}}{\max_i w_{ij}-\min_i w_{ij}}\in[0,1]$$

计算比重、熵值、差异系数与权重：

$$p_{ij}=\frac{y_{ij}}{\sum_i y_{ij}},\qquad e_j=-\frac{1}{\ln n}\sum_i p_{ij}\ln p_{ij},\qquad d_j=1-e_j,\qquad w_j=\frac{d_j}{\sum_k d_k}$$

最终综合评分直接使用各指标相对最优比值 $r_{ij}$ 的加权和（越小越好）：

$$\mathrm{Score}_i=\sum_j w_j r_{ij}$$

按 Score 升序排名。另对三个宏观指标（泛化性、鲁棒性、跨领域稳定性）单独做一次同样的熵权，得到**宏观评分**。
说明：$y_{ij}$ 只用于计算熵值和权重；$\mathrm{Score}_i$ 中与权重相乘的是无量纲比值 $r_{ij}$（如 $1.016\times w_{MAE}+1.020\times w_{RMSE}+\cdots$）。

### 1.4 direct 与 rolling 的定义与公式

设历史输入窗口长度 $L=60$，预测步长 $H=60$，多元序列窗口 $X_{t-L+1:t}\in\mathbb R^{C\times L}$，未来目标 $Y_{t+1:t+H}\in\mathbb R^{C\times H}$。

**direct（直接多步预测）**：对每个 $H$ 单独训练一个直接输出 $H$ 步的模型：

$$\hat Y_{t+1:t+H}=f_\theta^{\mathrm{direct}}(X_{t-L+1:t}),\qquad \min_\theta\frac{1}{N_{tr}}\sum_{t}\left\|f_\theta^{\mathrm{direct}}(X_{t-L+1:t})-Y_{t+1:t+H}\right\|_F^2$$

- 一次前向即可得到全部 $H=60$ 步预测；
- 每个数据集/模型/H 独立训练一个模型，预测头输出维度为 $H$；
- 训练配置：MSE、Adam（lr=1e-4）、batch=256、epochs=50、max_batches=800、cosine 学习率、梯度裁剪 1.0、seed=42、输入按训练段 0.1%/99.9% 分位裁剪；H>1 时每个 split 等间距抽取最多 5000 个有效窗口评估。

**rolling（滚动递推预测）**：每个模型/数据集只训练一个一步预测模型 $f_\theta^{\mathrm{roll}}:\mathbb R^{C\times L}\to\mathbb R^C$，然后对每个测试窗口递推 $H$ 次：

$$\hat x_{t+h}=f_\theta^{\mathrm{roll}}\left(\hat x_{t+h-L},\ldots,\hat x_{t+h-1}\right),\quad h=1,\ldots,H,\qquad \hat x_{t-L+1:t}=x_{t-L+1:t}\ (\text{initial true history})$$

即第 1 步用真实历史预测 $\hat x_{t+1}$，此后把预测值追加到历史窗口末尾并丢弃最老一步，递归前向 $H=60$ 次；评估指标对 $t+1,\ldots,t+H$ 共 $H$ 步输出取平均：

$$\mathrm{MAE}^{\mathrm{roll}}=\frac{1}{|\mathcal C_{valid}|}\sum_c\frac{1}{NH}\sum_{t}\sum_{h=1}^{H}|\hat x_{t+h,c}-x_{t+h,c}|$$

其余指标同理在各递推步上计算。注意：记录在表 B 中的滚动延迟是**单步前向延迟**（pred_len=1），不是 $H=60$ 次递推的总延迟；实际部署时 rolling 完成 $H=60$ 步需要 60 次串行前向推理。

### 1.5 表 A / 表 B 的读法

- **表 A（基础指标，原始值）**：MAE、RMSE、MAPE、P95-APE、ER5%，均为跨 12 个数据集的均值（原始物理量纲），越小越好；
- **表 B（综合/效率指标）**：泛化性、鲁棒性、跨领域稳定性为无量纲比值（1=最优，越小越好）；延迟(ms)为跨数据集均值；综合评分为 9 指标熵权加权比值和（越小越好），综合名次为 19 个模型联合排名。

---