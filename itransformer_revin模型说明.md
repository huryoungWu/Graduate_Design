# `itransformer_revin` 绝对基准模型说明

> 代码文件：`run_itransformer_residual_opt_offline.py`
>
> 当前状态：已清理其他改进变体，只保留 `itransformer_revin` 作为绝对基准模型。

---

## 1. 模型定义

`itransformer_revin` = **经典 iTransformer 倒置主干 + 输入窗口级 RevIN**。

公式：

\[
\mu_c^{(w)}=\operatorname{mean}(X_{1:L,c}),\qquad
\sigma_c^{(w)}=\operatorname{std}(X_{1:L,c})
\]

\[
\tilde X_{t,c}=\frac{X_{t,c}-\mu_c^{(w)}}{\sigma_c^{(w)}}
\]

\[
\hat Y_{t+h,c}=\mu_c^{(w)}+\sigma_c^{(w)}g_\theta(\tilde X)_{h,c}
\]

其中：

- `L=60`，`H=60`；
- `d_model=128`，`nhead=8`，`num_layers=3`，`dim_ff=256`，`dropout=0.1`；
- 无最后值残差分支；
- 无自适应趋势门控；
- 无其他改进模块。

---

## 2. 代码位置

文件：`run_itransformer_residual_opt_offline.py`

| 内容 | 位置 |
|---|---|
| 变体配置 `VARIANTS["itransformer_revin"]` | 第 51 行 |
| `ALL_MODELS` / 别名 | 第 47~50 行 |
| 模型类 `RevINITransformer` | 第 170 行起 |
| `__init__`（输入投影、变量嵌入、Encoder、Norm、Head） | 第 173~187 行 |
| `forward`（窗口统计 + RevIN + 预测 + 反归一化） | 第 189~197 行 |
| `build_variant_model` | 第 200~204 行 |
| 训练循环 `train_one` | 第 210 行起 |
| CLI 主函数 `main` | 第 447 行起 |
| 默认输出根目录 | 第 468 行 |

### 2.1 配置（第 51 行）

```python
VARIANTS = {
    "itransformer_revin": {"revin": True},
}
```

### 2.2 模型类（第 170~197 行）

```python
class RevINITransformer(nn.Module):
    def __init__(self, n_channels, seq_len, pred_len=1,
                 d_model=128, nhead=8, num_layers=3, dim_ff=256, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(seq_len, d_model)
        self.var_emb = nn.Parameter(torch.randn(1, n_channels, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, pred_len)

    def forward(self, x):
        # x: [B, L, C]
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-5)
        x_in = (x - mean) / std
        h = self.input_proj(x_in.transpose(1, 2)) + self.var_emb[:, :x.size(2), :]
        h = self.encoder(h)
        out = self.head(self.norm(h)).transpose(1, 2)  # [B, H, C]
        return mean + std * out
```

### 2.3 构建入口（第 200~204 行）

```python
def build_variant_model(model_name, dataset, n_channels, seq_len, pred_len,
                        train_X, args):
    if model_name != "itransformer_revin":
        raise ValueError(f"只保留绝对基准 itransformer_revin，收到: {model_name}")
    return RevINITransformer(n_channels, seq_len, pred_len, **BASE_CFG)
```

---

## 3. 完整结构流程

```text
X [B, L=60, C]
  │
  ├─ 窗口级统计：
  │     mean = X.mean(dim=time)             # [B, 1, C]
  │     std  = X.std(dim=time, unbiased=False).clamp_min(1e-5)
  │
  ├─ RevIN 归一化：
  │     X_in = (X - mean) / std             # [B, 60, C]
  │
  ├─ 转置：X_in^T → [B, C, 60]
  ├─ input_proj: Linear(60 → 128)
  │     h = input_proj(X_in^T) + var_emb   # [B, C, 128]
  │
  ├─ TransformerEncoder(
  │       d_model=128, nhead=8, dim_feedforward=256,
  │       num_layers=3, dropout=0.1, activation="gelu")
  │
  ├─ LayerNorm(128)
  ├─ Linear 预测头：128 → 60
  │     out_norm = head(norm(h)).transpose(1,2)  # [B, 60, C]
  │
  └─ 反归一化：
        Y_hat = mean + std * out_norm       # [B, 60, C]
```

---

## 4. 当前保留的基准模型与文件

当前只保留：

- 代码：`run_itransformer_residual_opt_offline.py`
- 结果根目录：`forecasting/results_itransformer_residual_opt_H60/`
- 模型结果：`direct/itransformer_revin/`（已清理其他改进模型）

注意：当前 `itransformer_revin` 已完成 5 个数据集结果（`leakdb_hanoi1000`、`leakdb_net1`、`mianyang`、`psm`、`swat`，epoch=10），`wadi`、`wuhan` 尚未跑完。

---

## 5. 可改进的关注位置

如果需要基于此基准继续做新改进，可以重点查看：

1. **`__init__`（第 173~187 行）**
   - 可调 `d_model/nhead/num_layers/dim_ff/dropout`；
   - 可增加轻量化/剪枝结构。
2. **`forward`（第 189~197 行）**
   - 当前为窗口 mean/std + 反归一化；
   - 可尝试可学习 RevIN affine、robust 统计、残差/门控输出结构、MLP 预测头等。
3. **`train_one`（第 210 行起）**
   - 当前损失为 MSE、Adam + CosineLR；
   - 可尝试 Huber/MAE 组合损失、学习率策略、早停。
4. **评估/指标路径**
   - 可基于七数据集统一评估结果，与后续新基线比较。

---

## 6. 运行命令

```text
D:\Python\python.exe -X utf8 run_itransformer_residual_opt_offline.py --datasets "[leakdb_hanoi1000,leakdb_net1,mianyang,psm,swat,wadi,wuhan]" --models "[itransformer_revin]" --mode direct --epochs 10 --out-root "forecasting\results_itransformer_residual_opt_H60"
```
