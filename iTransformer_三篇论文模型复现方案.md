# 三篇 iTransformer 改进模型复现方案

本文面向 PyTorch 实现，分别给出
iTransformer-FFC、SST-iTransformer、MM-iTransformer
的结构拆解、实现顺序、数据处理、训练方式和消融实验。全文区分"论文明确描述"与"工程复现建议"。论文没有公开或当前可核验材料未明确的参数，不伪造为原论文配置。

## 1. 论文与模型概览

  ---------------------------------------------------------------------------------------------------------------------------------------------------------------------
  模型                    论文                                                   核心新增结构
  ----------------------- ------------------------------------------------------ --------------------------------------------------------------------------------------
  iTransformer-FFC        [Electronics                                           FFC
                          2025](https://www.mdpi.com/2079-9292/14/12/2378)       频域/局部双分支、FU/LFU、TimesBlock、多尺度卷积、因子化注意力、蒸馏、Encoder-Decoder

  SST-iTransformer        [arXiv:2509.04362](https://arxiv.org/abs/2509.04362)   K-means 停车区域聚类、多源交通数据、掩码重建自监督、Series Attention、Channel
                                                                                 Attention

  MM-iTransformer         [Applied Sciences                                      FinBERT 文本嵌入、文本作为额外变量 Token、数值-文本多头注意力融合
                          2025](https://www.mdpi.com/2076-3417/15/3/1241)        
  ---------------------------------------------------------------------------------------------------------------------------------------------------------------------

原始基线：[iTransformer
论文](https://arxiv.org/abs/2310.06625)；[官方代码](https://github.com/thuml/iTransformer)。

## 2. 统一复现原则

1.  先跑通原始 iTransformer，再逐一增加论文模块。
2.  统一数据划分、输入窗口、预测长度、目标变量和指标。
3.  标准化器仅在训练集拟合；验证/测试集只 transform。
4.  时间序列按时间顺序划分，禁止随机拆分相邻滑窗造成泄漏。
5.  所有多源/文本输入必须在预测时点真实可获得，不能使用未来信息。
6.  先做 forward shape test，再正式训练。
7.  统一记录 MAE、MSE、RMSE、MAPE、参数量、FLOPs、显存和推理延迟。

建议目录：

``` text
itransformer_variants/
├── models/
│   ├── itransformer_base.py
│   ├── itransformer_ffc.py
│   ├── sst_itransformer.py
│   └── mm_itransformer.py
├── layers/
│   ├── ffc.py
│   ├── spectral_transform.py
│   ├── times_block.py
│   ├── factorized_attention.py
│   ├── masking.py
│   ├── finbert_encoder.py
│   └── multimodal_fusion.py
├── data_provider/
├── exp/
├── configs/
└── scripts/
```

统一数值预测接口建议为
`x:[B,L,C] -> pred:[B,H,C_out]`。若现有训练循环要求
`forward(src, target_len, ...)`，用 Adapter 兼容，不要因此改变论文结构。

------------------------------------------------------------------------

# 3. iTransformer-FFC 复现

## 3.1 论文信息

-   题目：*iTransformer-FFC: A Frequency-Aware Transformer Framework for
    Multi-Scale Time Series Forecasting*
-   作者：Yongli Tang、Zhongqi Cai
-   Electronics, 2025, 14(12), 2378
-   [论文全文](https://www.mdpi.com/2079-9292/14/12/2378)
-   [DOI](https://doi.org/10.3390/electronics14122378)

## 3.2 论文明确描述的结构

论文提出的关键模块包括：

-   **FFC**：将输入通道拆成 Local 和 Global 两部分。
-   **Local path**：标准 1D 卷积，提取短期局部依赖。
-   **Global path**：FFT 进入频域、可学习频域变换、IFFT
    回到时域，提取全局周期/趋势信息。
-   **Cross-path fusion**：局部与全局两条路径双向传递信息，再拼接。
-   **Spectral Transformer**：通道压缩的 1×1 Conv、Fourier
    Unit（FU）、Local Fourier Unit（LFU）、通道恢复的 1×1
    Conv，以及残差连接。
-   **TimesBlock**：轻量 Factorized Attention 与 Inception
    风格多核卷积。
-   **Distillation**：逐步压缩编码器中间表示长度。
-   **Encoder-Decoder**：编码器堆叠 TimesBlock，解码器采用考虑 label
    length 的 masked decoder。
-   支持 channel-independent 和 channel-mixing 两种模式。
-   论文称模型不使用传统固定位置编码。

## 3.3 总体结构示意

``` text
输入 x [B,L,C]
     │
     ▼
输入映射 / 时序特征表示
     │
     ▼
    FFC
     ├── Local：Conv1d，提取局部模式
     └── Global：FFT → Spectral Transform → IFFT
     │
     ▼
局部/全局双向融合
     │
     ▼
TimesBlock × N
     ├── Factorized Attention
     └── Inception 多尺度卷积
     │
     ▼
Distillation（压缩中间序列表示）
     │
     ▼
Masked Decoder（label-length-aware）
     │
     ▼
Projection → 预测 [B,H,C_out]
```

这是依据论文文字整理的工程流程图。输入轴排列、FFC
的准确插入位置、TimesBlock 的张量轴和 Decoder 细节，应进一步对照论文
Figure 3 与具体公式核验。

## 3.4 FFC 模块实现

假设输入采用 `x:[B,C,L]`。按通道比例拆分：

-   `x_local: [B,(1-alpha_in)*C,L]`
-   `x_global: [B,alpha_in*C,L]`

论文 Figure 1 示例给出
`alpha_in=alpha_out=0.5`。实现时将比例设为配置项，并检查通道整除问题。

Local path：

``` text
x_local → Conv1d → Norm → Activation → local_feature
```

Global path：

``` text
x_global → FFT(time axis) → learnable spectral transform → IFFT
```

跨分支融合的核心关系：

``` text
y_local  = f_local(x_local) + f_global_to_local(x_global)
y_global = f_global(x_global) + f_local_to_global(x_local)
y        = concat(y_local, y_global)
```

Spectral Transformer 建议按论文描述实现：

``` text
1×1 Conv 降维
   → Fourier Unit（FU）
   → Local Fourier Unit（LFU）
   → 1×1 Conv 恢复通道
   → Residual
```

实现检查点：

-   FFT 必须沿时间轴执行。
-   普通 Conv1d 不能直接接收 complex
    tensor；需要按论文设计处理实部/虚部。
-   IFFT 后恢复原始长度，测试奇数、偶数长度。
-   确保两分支时间长度相同，融合通道数匹配。
-   测试 `alpha=0` 和 `alpha=1` 的边界情况。

## 3.5 TimesBlock、注意力和蒸馏

TimesBlock 由 Factorized Attention 和 Inception
风格多尺度卷积组成。建议开发顺序：

1.  先实现多核并行 Conv1d 分支。
2.  按论文结构融合各尺度输出。
3.  单独实现 Factorized Attention，确认分解轴与论文公式一致。
4.  将注意力与多尺度卷积组合成 TimesBlock。
5.  堆叠 TimesBlock，并按论文图示加入残差。
6.  实现 Distillation，记录每层序列长度变化。
7.  实现带 label length 的 masked
    decoder，确保预测时不能读取未来真实值。

不要将 Factorized Attention 擅自等同于普通
MultiheadAttention。若论文没有明确给出某个实现细节，应将实现标记为工程近似，而不是声称完全逐行复现。

## 3.6 FFC 消融实验

  实验    改动                                验证目的
  ------- ----------------------------------- ------------------
  FFC-0   原始 iTransformer                   基线
  FFC-1   完整 iTransformer-FFC               完整结构
  FFC-2   移除 FFC                            频域模块贡献
  FFC-3   Factorized Attention 换标准注意力   因子化注意力贡献
  FFC-4   多尺度卷积改单尺度                  多尺度贡献
  FFC-5   移除 Distillation                   序列压缩贡献
  FFC-6   仅 channel-independent              变量独立模式
  FFC-7   仅 channel-mixing                   变量混合模式

论文明确讨论了移除
FFC、标准注意力替代因子化注意力、关闭多尺度融合等消融；Distillation 和
channel 模式消融属于建议补充。

------------------------------------------------------------------------

# 4. SST-iTransformer 复现

## 4.1 论文信息

-   题目：*Parking Availability Prediction via Fusing Multi-Source Data
    with A Self-Supervised Learning Enhanced Spatio-Temporal Inverted
    Transformer*
-   作者：Yin Huang、Yongqi Dong、Youhua Tang、Li Li
-   [arXiv 摘要](https://arxiv.org/abs/2509.04362)
-   [PDF](https://arxiv.org/pdf/2509.04362)

## 4.2 论文明确描述的核心设计

根据论文公开摘要，SST-iTransformer 包含：

1.  **K-means Parking Cluster
    Zones（PCZ）**：聚类形成停车区域，提取相关区域交通需求特征。
2.  **多源交通数据**：停车、地铁、公交、网约车、出租车等。
3.  **Masking-Reconstruction 自监督任务**：通过掩码重建学习时空表示。
4.  **Series Attention**：通过 patching 捕获长期时间依赖。
5.  **Channel Attention**：通过 inverted dimensions 建模跨变量交互。

注意：摘要不足以确认 patch size、mask ratio、层数、hidden
dimension、损失权重、分支融合顺序等精确参数。正式复现前必须从 PDF
方法章节、图示和实验表中提取，不能自行编造为论文参数。

## 4.3 总体结构示意

``` text
多源原始数据
 ├── 目标停车场历史可用车位
 ├── 周边停车场数据
 ├── 地铁客流
 ├── 公交客流
 ├── 网约车需求
 └── 出租车需求
          │
          ▼
时间对齐、缺失处理、特征构造
          │
          ▼
K-means → Parking Cluster Zones（PCZ）
          │
          ▼
构建多源时空输入
          │
          ▼
Masking / Reconstruction 自监督预训练
          │
          ▼
SST-iTransformer
   ├── Series Attention（Patch-based）
   └── Channel Attention（Inverted）
          │
          ▼
时空表示融合 → 预测头
          │
          ▼
未来停车可用性
```

双分支的准确先后顺序、是否并行、融合位置，应按论文 Figure
和正文核对；上图只表达摘要可确认的模块关系。

## 4.4 数据构造与 PCZ

先把不同来源的数据对齐到同一时间粒度。字段可包含：

``` text
timestamp
parking_id
available_spaces / occupancy
metro_flow
bus_flow
ride_hailing_demand
taxi_demand
```

不同来源应保留缺失掩码，不能把所有缺失直接填 0，因为 0
可能代表真实无需求。

PCZ 实现流程：

1.  按论文定义构建停车场空间/需求特征。
2.  在训练阶段拟合 K-means。
3.  保存聚类中心和 `parking_id -> PCZ_id` 映射。
4.  验证/测试只应用训练阶段的聚类中心。
5.  按 PCZ 聚合或选取关联区域的交通需求特征，聚合函数以论文为准。

不能在测试集重新拟合 K-means。聚类输入、K
值选择、距离度量和聚合函数若无法从论文确认，应明确记为复现者选择。

## 4.5 自监督掩码重建

建议拆分为预训练与下游预测两个阶段：

``` text
原始多源输入 x
    │
    ▼
按设定策略生成 mask
    │
    ▼
遮蔽输入 → SST 编码器
    │
    ▼
Reconstruction Head
    │
    ▼
重建被遮蔽部分
    │
    ▼
预训练编码器权重迁移到预测任务
```

伪代码接口：

``` python
recon = model.reconstruct(x_masked, mask)
loss_recon = masked_reconstruction_loss(
    pred=recon,
    target=x_original,
    mask=mask
)
```

mask 的时间/通道/patch
形式、比例、重建目标和损失权重必须以论文为准。上面是工程接口示意，不是论文未披露参数的替代品。

## 4.6 Series Attention 与 Channel Attention

**Series Attention：**

1.  明确 patch 长度 `P` 和 stride `S`。
2.  沿时间轴切分 patch。
3.  将 patch 投影到隐藏维度。
4.  在 Series Attention 分支中建模时间依赖。

**Channel Attention：**

1.  将变量/通道转换为 inverted tokens。
2.  在变量 Token 之间计算注意力。
3.  输出跨变量交互表示。

需要从论文核对两分支是否并行、是否共享
embedding、融合方式和残差连接位置。

## 4.7 下游预测和消融

输出形式必须遵循论文标签定义：若预测可用车位数量则回归；若预测等级则分类，不能擅自改变任务。

  实验     改动                     验证目的
  -------- ------------------------ -----------------------
  SST-0    原始 iTransformer        基线
  SST-1    完整 SST-iTransformer    完整结构
  SST-2    去掉自监督预训练         掩码重建贡献
  SST-3    去掉 Series Attention    时间 patch 注意力贡献
  SST-4    去掉 Channel Attention   变量注意力贡献
  SST-5    去掉 PCZ                 空间区域贡献
  SST-6    去掉地铁数据             地铁数据贡献
  SST-7    去掉公交数据             公交数据贡献
  SST-8    去掉网约车数据           网约车数据贡献
  SST-9    去掉出租车数据           出租车数据贡献
  SST-10   仅目标停车场历史数据     多源输入总体贡献

论文摘要报告网约车数据带来的收益最大，其次为出租车，公交/地铁固定线路数据增益较小；移除
PCZ
内相关停车场历史数据会明显降低性能。应在复现实验中验证这些结论，而不是预设一定成立。

------------------------------------------------------------------------

# 5. MM-iTransformer 复现

## 5.1 论文信息

-   题目：*MM-iTransformer: A Multimodal Approach to Economic Time
    Series Forecasting with Textual Data*
-   作者：Shangyang Mou、Qiang Xue、Jinhui Chen、Tetsuya
    Takiguchi、Yasuo Ariki
-   Applied Sciences, 2025, 15(3), 1241
-   [论文全文](https://www.mdpi.com/2076-3417/15/3/1241)
-   [DOI](https://doi.org/10.3390/app15031241)

## 5.2 论文明确描述的结构

1.  数值历史序列经 Inverted Embedding 转成变量 Tokens。
2.  新闻文本输入 FinBERT。
3.  提取 FinBERT 最后一层 `[CLS]` 隐状态。
4.  通过 Linear 将文本嵌入映射到可融合维度。
5.  将文本表示作为额外变量 Token。
6.  数值 Tokens 与文本 Token 沿变量维度拼接。
7.  使用多头注意力/iTransformer 建模跨模态关联。
8.  输出未来数值变量，不预测文本 Token。

论文强调只采用最近一天的新闻作为文本输入，以避免文本维度/信息量过大而压过数值模态。

## 5.3 总体结构示意

``` text
数值历史序列 [B,L,C]
       │
       ▼
Inverted Embedding
       │
       └──────── 数值 Tokens [B,C,D]
                              │
最近一天新闻文本               │
       │                      │
       ▼                      │
     FinBERT                  │
       │                      │
取最后一层 [CLS]              │
       │                      │
       ▼                      │
Linear：文本维度映射           │
       │                      │
       ▼                      │
文本 Token [B,1,D]            │
       │                      │
       └── concat(variable axis)
                    │
                    ▼
             [B,C+1,D]
                    │
                    ▼
         多头注意力 / iTransformer
                    │
                    ▼
          数值变量预测 Projection
                    │
                    ▼
              [B,H,C_out]
```

## 5.4 数值序列支路

输入：

``` python
x_num.shape == [B, L, C]
x_var = x_num.transpose(1, 2)       # [B,C,L]
num_tokens = inverted_embedding(x_var)  # [B,C,D]
```

Inverted Embedding 应与原始 iTransformer 实现对齐，不要误用普通时间步
embedding。

## 5.5 文本支路：FinBERT

论文采用 FinBERT 提取文本语义，并使用 `[CLS]` 的最后一层隐状态：

``` python
outputs = finbert(
    input_ids=input_ids,
    attention_mask=attention_mask
)
text_vec = outputs.last_hidden_state[:, 0, :]  # [B,d]
text_token = text_projection(text_vec)        # [B,D]
text_token = text_token.unsqueeze(1)          # [B,1,D]
```

工程注意：

-   使用金融领域 FinBERT checkpoint。
-   文本时间戳必须不晚于预测时点。
-   同日多篇新闻如何合并，按论文数据规则处理；不明确时记录工程选择。
-   无新闻日期按论文采用 `"no news"` 占位。
-   冻结 FinBERT 或微调 FinBERT
    可以做对比，但冻结策略不能擅自称为论文原始配置。

## 5.6 多模态融合与输出

论文将数值 Token 和文本 Token 沿变量轴拼接：

``` python
combined_tokens = torch.cat(
    [num_tokens, text_token],
    dim=1
)  # [B,C+1,D]
```

随后送入多层注意力和
FFN，学习数值变量之间以及文本与数值变量之间的关系。实现时要按 Figure
3、公式和 Algorithm 1 对齐，不要擅自再堆一个额外 Cross-Attention
网络而改变原结构。

预测头只保留数值变量对应的输出，不预测文本 Token：

``` python
num_hidden = fused_hidden[:, :C, :]  # [B,C,D]
pred = prediction_head(num_hidden)  # 具体投影维度按预测长度实现
```

## 5.7 论文实验设置

论文明确给出：

-   优化器：Adam
-   初始学习率：`1e-4`
-   损失：MSE
-   历史窗口：96 天
-   预测长度比较：4、8、12、24、36、48、60、96 天
-   论文选择 12 天作为兼顾精度与实用性的预测长度
-   文本输入：最近一天新闻
-   数据：Gold-price 与 Forex
-   Gold 数据集：1352 个样本
-   Forex 数据集：2347 个样本
-   无经济事件的日期填充 `"no news"`

论文将经济事件整理为自然语言描述，并与价格时间序列按日期对齐。

## 5.8 MM-iTransformer 消融

  实验   改动                               验证目的
  ------ ---------------------------------- --------------------
  MM-0   原始 iTransformer，仅数值          数值基线
  MM-1   完整 MM-iTransformer               多模态效果
  MM-2   去掉文本                           文本模态贡献
  MM-3   简单文本拼接 vs 论文融合           融合机制贡献
  MM-4   最近一天文本 vs 多天文本           文本时间范围影响
  MM-5   冻结 vs 微调 FinBERT               文本编码器训练策略
  MM-6   不同文本映射维度                   模态维度平衡
  MM-7   no-news 占位 vs 可学习空文本向量   无新闻处理方式

论文明确比较了 MM-iTransformer 与仅使用数值序列的
iTransformer；其余为建议补充消融。

------------------------------------------------------------------------

# 6. 迁移到工业流量预测

你的工业数据可包含流量、压力、泵组状态、运行泵数量、变频器频率、时间特征和滞后统计特征。

  --------------------------------------------------------------------------------------------------------------------------------------------
  模型                    可迁移部分                                  工业数据对应方式
  ----------------------- ------------------------------------------- ------------------------------------------------------------------------
  iTransformer-FFC        FFC、TimesBlock、多尺度卷积、因子化注意力   处理流量周期、局部波动、频域特征和噪声

  SST-iTransformer        自监督掩码重建、Series/Channel Attention    利用大量无标签运行数据预训练；以泵组/供水分区/水力拓扑关系替代停车区域

  MM-iTransformer         文本编码、文本 Token、跨模态融合            接入设备启停日志、维修记录、调度记录、天气预警和运行班报
  --------------------------------------------------------------------------------------------------------------------------------------------

### 6.1 FFC 工业迁移

``` text
工业多变量输入
    ↓
FFC（局部卷积 + 频域全局分支）
    ↓
多尺度 TimesBlock
    ↓
变量间注意力
    ↓
预测头
```

重点验证周期波动、泵组切换、异常波动和不同季节下的误差变化，同时比较参数量和推理延迟。

### 6.2 SST 工业迁移

可将 PCZ 的空间分区思想迁移为设备/管网关联分组：

-   同一泵组；
-   同一供水分区；
-   上下游关联测点；
-   同一压力分区。

掩码重建可用于未标注工业数据预训练。停车场 K-means
不能原样照搬到水厂，应结合水力拓扑和设备关系重新定义分组。

### 6.3 MM 工业迁移

文本来源可包括设备启停日志、维修记录、故障记录、调度操作记录、人工班报和天气/突发事件信息。必须确保文本在预测时点之前已经产生。无日志时段要设计明确的空文本表示。

------------------------------------------------------------------------

# 7. 统一实验流程

## 7.1 开发顺序

1.  先跑通原始 iTransformer 基线。
2.  实现 MM-iTransformer 的 FinBERT 特征缓存、文本 Token 和融合。
3.  实现 iTransformer-FFC 的 FFC，再实现 TimesBlock、蒸馏和 Decoder。
4.  实现 SST-iTransformer 的多源数据、PCZ、自监督预训练和双分支注意力。
5.  每个模型独立做消融，最后进行统一对比。

这是工程开发顺序建议，不代表论文重要性排序。

## 7.2 初始配置示例

``` yaml
seed: 42
seq_len: 96
pred_len: 24
batch_size: 32
learning_rate: 0.0001
train_epochs: 100
patience: 15

model:
  d_model: 64
  n_heads: 4
  e_layers: 2
  dropout: 0.1

data:
  scaling: standard
  chronological_split: true
  fit_scaler_on_train_only: true
```

以上仅为可运行的初始工程配置，不是三篇论文的原始超参数。正式复现应分别建立论文配置文件。

## 7.3 评价指标

统一报告：

-   MAE
-   MSE
-   RMSE
-   MAPE（目标值接近 0 时谨慎使用）
-   参数量
-   FLOPs
-   单批推理延迟
-   峰值显存

建议至少 3
个随机种子，报告均值和标准差。工业任务还应按泵组工况、流量区间、季节和时段分组分析。

## 7.4 复现验收清单

-   [ ] 核心模块按论文图示和公式实现。
-   [ ] 未披露参数均明确标记为工程选择。
-   [ ] 输入输出维度正确。
-   [ ] 前向传播无 NaN/Inf。
-   [ ] 一个 batch 能完成前向、反向和参数更新。
-   [ ] 数据划分无时间泄漏。
-   [ ] 保存最优验证集 checkpoint。
-   [ ] 独立推理脚本可运行。
-   [ ] 输出预测曲线和误差指标。
-   [ ] 完成核心模块消融。
-   [ ] 记录参数量、延迟和显存。

------------------------------------------------------------------------

# 8. 正式编码前必须核对的论文细节

  --------------------------------------------------------------------------------------------------------------------------------------------------------------------------
  模型                    已确认                                                       仍需从全文/图表核对
  ----------------------- ------------------------------------------------------------ -------------------------------------------------------------------------------------
  iTransformer-FFC        FFC 双分支、FU/LFU、TimesBlock、Factorized                   各模块精确层数/通道数、FFT 实现、FU/LFU 算子、Factorized Attention 公式、TimesBlock
                          Attention、多尺度卷积、Distillation、Encoder-Decoder、两种   顺序、蒸馏层数、Decoder mask、全部超参数
                          channel 模式                                                 

  SST-iTransformer        K-means PCZ、多源交通数据、掩码重建、Series                  聚类特征和 K 值、patch 参数、mask
                          Attention、Channel Attention                                 策略/比例、双分支融合顺序、网络层数/维度、损失权重、训练配置

  MM-iTransformer         FinBERT `[CLS]`、文本线性映射、文本 Token 与数值 Token       FinBERT
                          拼接、多头注意力、MSE/Adam                                   checkpoint、数值嵌入配置、注意力层数/头数、文本映射维度、完整预测头和数据预处理细节
  --------------------------------------------------------------------------------------------------------------------------------------------------------------------------

**严谨性要求：**
论文没有提供的参数，不得写成"论文默认值"。将其放在配置文件中并标记为
`reproduction_choice`，通过验证集和敏感性实验确定。

------------------------------------------------------------------------

# 9. 参考论文

1.  iTransformer-FFC: https://www.mdpi.com/2079-9292/14/12/2378
2.  SST-iTransformer: https://arxiv.org/abs/2509.04362
3.  MM-iTransformer: https://www.mdpi.com/2076-3417/15/3/1241
4.  原始 iTransformer: https://arxiv.org/abs/2310.06625
5.  原始 iTransformer 官方代码: https://github.com/thuml/iTransformer

## 结论

建议严格区分"论文结构复现"和"面向工业数据的二次改造"。先实现论文原始结构并完成消融，再把泵组拓扑、工业日志或水厂工况等信息接入扩展版本。这样才能判断性能提升究竟来自论文模块，还是来自数据处理、额外输入或训练配置变化。
