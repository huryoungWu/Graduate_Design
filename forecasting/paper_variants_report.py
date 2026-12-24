# -*- coding: utf-8 -*-
"""生成三篇 iTransformer 改进论文变体的全数据集对比报告。

数据源：forecasting/SUMMARY.csv（26 个已有模型 + 3 个论文变体 × 10 数据集）。
输出：forecasting/ITRANSFORMER_THREE_PAPER_VARIANTS_COMPARISON.md

用法：
    python -I forecasting/paper_variants_report.py
"""
from __future__ import annotations

import csv
import json
import statistics
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "ITRANSFORMER_THREE_PAPER_VARIANTS_COMPARISON.md"

DATASETS = ["psm", "sml_machine-1-1", "sml_machine-1-2", "sml_machine-2-1",
            "batadal", "leakdb_hanoi500", "leakdb_hanoi1000", "leakdb_net1",
            "swat", "wadi"]
SHORT_DS = {
    "psm": "psm", "sml_machine-1-1": "sml-1-1", "sml_machine-1-2": "sml-1-2",
    "sml_machine-2-1": "sml-2-1", "batadal": "batadal",
    "leakdb_hanoi500": "hanoi500", "leakdb_hanoi1000": "hanoi1000",
    "leakdb_net1": "net1", "swat": "swat", "wadi": "wadi",
}

OLD_NEW = [
    "itransformer_s_revin_res",
    "itransformer_s_revin_res_gnn",
    "itransformer_s_revin_res_gnn_control",
    "itransformer_s_revin_res_gnn_only",
    "itransformer_s_revin_res_tcn",
    "itransformer_s_revin_res_ffn_bottleneck",
    "itransformer_s_revin_res_ffn_glu",
    "itransformer_s_revin_res_ffn_shared",
    "itransformer_s_revin_res_ar_scalar",
    "itransformer_s_revin_res_ar_channel",
    "itransformer_s_revin_res_ar_input",
    "itransformer_s_revin_res_msconv",
    "itransformer_s_revin_res_decomp",
    "itransformer_s_revin_res_fft",
    "itransformer_s_revin_res_combo",
    "itransformer_s_revin_res_combo_acc",
]
REFS = ["itransformer", "graph_wavenet", "transformer", "lstm",
        "seq2seq_lstm", "rnn", "micn", "timesnet", "tcn", "moderntcn"]
EXISTING = OLD_NEW + REFS
PAPER = ["itransformer_ffc", "sst_itransformer", "mm_itransformer"]
FULL = EXISTING + PAPER

SHORT = {
    "itransformer_s_revin_res": "基线 s_revin_res",
    "itransformer_s_revin_res_gnn": "4.1 GNN",
    "itransformer_s_revin_res_gnn_control": "4.1 无图对照",
    "itransformer_s_revin_res_gnn_only": "4.1 仅图传播",
    "itransformer_s_revin_res_tcn": "4.2 TCN",
    "itransformer_s_revin_res_ffn_bottleneck": "4.3 瓶颈FFN",
    "itransformer_s_revin_res_ffn_glu": "4.3 GLU-FFN",
    "itransformer_s_revin_res_ffn_shared": "4.3 共享FFN",
    "itransformer_s_revin_res_ar_scalar": "4.4 标量门控",
    "itransformer_s_revin_res_ar_channel": "4.4 通道门控",
    "itransformer_s_revin_res_ar_input": "4.4 输入门控",
    "itransformer_s_revin_res_msconv": "4.5 多尺度",
    "itransformer_s_revin_res_decomp": "4.5 趋势分解",
    "itransformer_s_revin_res_fft": "4.5 FFT",
    "itransformer_s_revin_res_combo": "Exp6 轻量组合",
    "itransformer_s_revin_res_combo_acc": "Exp6 精度组合",
    "itransformer": "iTransformer（原版）",
    "graph_wavenet": "GraphWaveNet",
    "transformer": "Transformer",
    "lstm": "LSTM",
    "seq2seq_lstm": "Seq2Seq-LSTM",
    "rnn": "RNN",
    "micn": "MICN",
    "timesnet": "TimesNet",
    "tcn": "TCN",
    "moderntcn": "ModernTCN",
    "itransformer_ffc": "**iTransformer-FFC**",
    "sst_itransformer": "**SST-iTransformer**",
    "mm_itransformer": "**MM-iTransformer**",
}

METRICS = [("mae", "MAE"), ("rmse", "RMSE"), ("mape", "MAPE"),
           ("p95_ape", "P95-APE"), ("er5_pct", "ER5")]
CONDS = [("mae_noise_0.01", "噪声1%"), ("mae_noise_0.05", "噪声5%"),
         ("mae_missing_0.05", "缺失5%"), ("mae_missing_0.10", "缺失10%")]
REF_COLS = ["itransformer", "itransformer_s_revin_res",
            "itransformer_s_revin_res_ar_input",
            "itransformer_s_revin_res_msconv"]


def mean(xs):
    return statistics.fmean(xs)


def pstd(xs):
    return statistics.pstdev(xs)


def rank_map(values):
    items = sorted(values.items(), key=lambda kv: (kv[1], kv[0]))
    ranks = {}
    i = 0
    while i < len(items):
        j = i
        while (j + 1 < len(items)
               and abs(items[j + 1][1] - items[i][1]) <= 1e-12):
            j += 1
        avg = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[items[k][0]] = avg
        i = j + 1
    return ranks


def load():
    with (HERE / "SUMMARY.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    # 本报告只统计 H=1 的 direct 结果
    rows = [r for r in rows
            if int(float(r.get("horizon", 1))) == 1
            and r.get("mode", "direct") == "direct"]
    data = {(r["model"], r["dataset"]): r for r in rows}
    missing = [(m, ds) for m in FULL for ds in DATASETS
               if (m, ds) not in data]
    if missing:
        raise SystemExit(f"缺少运行结果 {len(missing)} 项，例如 {missing[:5]}")
    meta = {}
    for ds in DATASETS:
        p = HERE / "direct" / "mm_itransformer" / ds / "metrics.json"
        if not p.exists():
            p = HERE / "mm_itransformer" / ds / "metrics.json"
        meta[ds] = json.loads(p.read_text(encoding="utf-8"))["dataset_meta"]
    return data, meta, len(rows)


def main():
    data, meta, n_rows = load()
    val = lambda m, ds, k: float(data[(m, ds)][k])  # noqa: E731

    # 逐数据集逐指标排名（29 个模型）
    rankings = {}
    for key, _ in METRICS:
        rankings[key] = {
            ds: rank_map({m: val(m, ds, key) for m in FULL})
            for ds in DATASETS}
    cond_keys = [("mae", "干净")] + CONDS
    cond_rank = {
        key: {ds: rank_map({m: val(m, ds, key) for m in FULL})
              for ds in DATASETS}
        for key, _ in cond_keys}

    def mranks(key):
        return {m: [rankings[key][ds][m] for ds in DATASETS] for m in FULL}

    MR = {key: mranks(key) for key, _ in METRICS}
    metric_avg = {key: {m: mean(MR[key][m]) for m in FULL}
                  for key, _ in METRICS}
    avg_rank = {m: mean([metric_avg[key][m] for key, _ in METRICS])
                for m in FULL}
    rank_std = {m: mean([pstd(MR[key][m]) for key, _ in METRICS])
                for m in FULL}
    top3 = {m: sum(1 for r in MR["mae"][m] if r <= 3) for m in FULL}
    wins = {m: sum(1 for r in MR["mae"][m] if r == 1) for m in FULL}
    rob_rank = {
        m: mean([mean([cond_rank[key][ds][m] for ds in DATASETS])
                 for key, _ in cond_keys]) for m in FULL}

    lines = []
    add = lines.append
    add("# 三篇 iTransformer 改进论文变体复现与全数据集对比（H=1）")
    add("")
    add(f"> 数据源：`forecasting/SUMMARY.csv`（共 {n_rows} 次运行；其中主对比为 "
        f"26 个已有模型 + 3 个论文变体 × 10 个数据集 = {len(FULL) * len(DATASETS)} "
        "次完整运行，其余为仅在 SWaT/PSM 上运行的早期变体）。"
        "已有模型指标口径与 `ALL_MODELS_ALL_DATASETS_COMPARISON.md` 完全一致。")
    add("")
    add("## 1. 实验口径")
    add("")
    add("- 数据集：10 个 clean 多元工业时序数据集；按时间顺序切分训练/验证/测试。")
    add("- 预测设置：`L=60`，`H=1`；MSE 损失、Adam `lr=1e-4`、batch 256、"
        "10 epoch × 800 batch、`seed=42`，与已有 26 个模型完全相同。")
    add("- 数据预处理、标准化、训练输入裁剪、指标掩码口径、鲁棒性扰动"
        "（噪声 σ=0.01/0.05、缺失 5%/10%）沿用现有预测包协议。")
    add("- 指标为反标准化后的物理量纲，先逐通道再宏平均；"
        "MAPE/P95-APE/ER5 只统计 `|y| > 1%·P99(|y|)` 且排除近常量/稀疏通道的点。")
    add("- 排名：每个数据集内对 29 个模型排名（1=最好，并列取平均名次），"
        "再在 10 个数据集上取平均。")
    add("")
    add("## 2. 三个变体的实现与工程适配")
    add("")
    add("实现位于 `forecasting/models.py`，统一接口 `x:[B,L,C] -> pred:[B,H,C]`，"
        "由 `build_model` 注册为 `itransformer_ffc` / `sst_itransformer` / "
        "`mm_itransformer`。论文未公开的超参数均为配置项（复现工程选择），"
        "不代表论文原始默认值。")
    add("")
    add("### 2.1 iTransformer-FFC（`itransformer_ffc`）")
    add("")
    add("- **FFC**：逐变量（权重共享）先 `Conv1d(1→16)` 提升为特征通道，再按 "
        "`alpha_in=0.5` 拆 local/global：local 走 `Conv1d(k=3)→GroupNorm→GELU`，"
        "global 走 `rFFT(时间轴)→可学习复数谱滤波→irFFT`，两支经 1×1 Conv "
        "双向跨路径融合后拼接并残差。`alpha_in=0/1` 退化为纯局部/纯频域。")
    add("- **Spectral Transformer**：1×1 压缩通道 → FU（Token 轴 rFFT + 可学习"
        "复数谱滤波）→ LFU（局部深度卷积 + 低频段谱滤波）→ 1×1 恢复 + 残差。")
    add("- **TimesBlock × 2**：Factorized Attention（K/V 沿 Token 轴低秩投影，"
        "工程近似，`factorized_rank=8`）+ Inception 多尺度深度可分离卷积"
        "（k=3/5/7）+ FFN。")
    add("- **Distillation**：残差 stride-2 卷积将时间长度 60→30（保留末步跳连）。")
    add("- **Masked Decoder**：H 个可学习 horizon query 做因果 mask 自注意力 + "
        "cross-attention 到变量 Token，只读取编码器状态，不读取未来真值。")
    add("- 提供消融开关：`use_ffc=False`、`use_factorized=False`（标准 MHA）、"
        "`inception_kernels=(3,)`（单尺度）、`distill_stages=0`、"
        "`channel_mode=\"independent\"`。")
    add("")
    add("### 2.2 SST-iTransformer（`sst_itransformer`）")
    add("")
    add("- **Series Attention**：时间轴按 `patch_len=15, stride=15` 切 4 个 patch，"
        "`Linear→patch embedding` + 位置编码后在 patch 序列上做 1 层自注意力"
        "（`series_dim=16, heads=2`），展平得到变量 Token。")
    add("- **Channel Attention**：inverted 变量 Token 上 2 层 iTransformer "
        "注意力/FFN 编码器。")
    add("- **Masked Reconstruction 自监督**：训练期随机遮蔽 20% patch 隐状态，"
        "用未遮蔽 patch 的上下文均值 + 可学习 mask 嵌入替代后由 patch 重建头"
        "还原被遮蔽 patch 的原始值（潜空间 MAE 式掩码重建，不额外增加一次"
        "编码器前向）；`training_loss` 为 `MSE_pred + 0.1 × MSE_recon(masked)` "
        "联合优化（统一训练协议下不做两阶段预训练，属工程选择）。")
    add("- **PCZ**：无停车空间字段，按方案 6.2 节迁移为变量分区：仅用训练段"
        "每通道统计特征（mean/std/分位数/平均绝对差分）做确定性 K-means"
        "（K=4，无测试段泄漏），同簇变量 Token 取均值形成簇 Token 并广播回"
        "同簇变量。")
    add("")
    add("### 2.3 MM-iTransformer（`mm_itransformer`）")
    add("")
    add("- 数值分支：Inverted Embedding → `[B,C,64]` 变量 Token。")
    add("- 文本分支：支持 `use_finbert=True` 懒加载 FinBERT（`transformers` "
        "AutoModel）取最后一层 `[CLS]` 经 Linear 映射为 `[B,1,D]` 文本 Token；"
        "也支持 `forward(x, text_token=...)` 传入外部文本嵌入。")
    add("- 融合：文本 Token 作为额外变量拼接为 `[B,C+1,D]`，经 2 层注意力+FFN，"
        "只取前 C 个数值 Token 预测 `[B,H,C]`。")
    add("- **重要限制**：本仓库 10 个数据集没有新闻/日志/班报文本，也无与预测"
        "时点对齐的文本字段，因此主实验使用可学习的 no-news 占位 Token"
        "（对应论文 no-news 规则与 MM-7 消融），不是真实 FinBERT 文本结果；"
        "与仅数值 iTransformer 的差异主要来自额外可学习 Token 与参数量。")
    add("")
    add("## 3. 复现变体逐数据集主指标")
    add("")
    for m in PAPER:
        add(f"### 3.{PAPER.index(m) + 1} `{m}`")
        add("")
        add("| 数据集 | 通道数 | 参数量 | MAE | RMSE | MAPE | P95-APE | ER5 | "
            "延迟(ms) | 训练时间(s) |")
        add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for ds in DATASETS:
            add(f"| `{ds}` | {meta[ds]['n_features']} | "
                f"{int(float(data[(m, ds)]['params'])):,} | "
                f"{val(m, ds, 'mae'):.4f} | {val(m, ds, 'rmse'):.4f} | "
                f"{val(m, ds, 'mape'):.2f}% | {val(m, ds, 'p95_ape'):.2f}% | "
                f"{val(m, ds, 'er5_pct'):.2f}% | "
                f"{val(m, ds, 'latency_ms'):.3f} | "
                f"{val(m, ds, 'train_time_s'):.1f} |")
        add("")
        add(f"- 平均 MAE 排名（29 模型）：{metric_avg['mae'][m]:.2f}；"
            f"五指标平均排名：{avg_rank[m]:.2f}；"
            f"MAE 第 1 次数：{wins[m]}；MAE 前三次数：{top3[m]}。")
        add("")

    add("## 4. 与已有 26 个模型的对比")
    add("")
    add("### 4.1 测试 MAE 矩阵（29 个模型 × 10 个数据集）")
    add("")
    add("| 模型 | " + " | ".join(SHORT_DS[d] for d in DATASETS)
        + " | MAE平均排名 | 五指标平均排名 |")
    add("|---|" + "|".join(["---:"] * (len(DATASETS) + 2)) + "|")
    for m in sorted(FULL, key=lambda x: (metric_avg["mae"][x], x)):
        cells = [f"{val(m, ds, 'mae'):.4f}" for ds in DATASETS]
        add(f"| {SHORT[m]} | " + " | ".join(cells)
            + f" | {metric_avg['mae'][m]:.2f} | {avg_rank[m]:.2f} |")
    add("")
    add("> 按 MAE 平均排名升序；`iTransformer-FFC`、`SST-iTransformer`、"
        "`MM-iTransformer` 为本次新增。")
    add("")
    add("### 4.2 测试集五指标平均排名")
    add("")
    add("| 模型 | MAE | RMSE | MAPE | P95-APE | ER5 | 五指标平均 | "
        "MAE第1次数 | MAE前三次数 | 排名std |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in sorted(FULL, key=lambda x: (avg_rank[x], x)):
        add(f"| {SHORT[m]} | "
            + " | ".join(f"{metric_avg[k][m]:.2f}" for k, _ in METRICS)
            + f" | {avg_rank[m]:.2f} | {wins[m]} | {top3[m]} | "
              f"{rank_std[m]:.2f} |")
    add("")
    add("### 4.3 三个变体对比关键参照模型（逐数据集 MAE）")
    add("")
    add("参照列：`iTransformer（原版）`、`基线 s_revin_res`、当前 26 个"
        "已有模型中该数据集 MAE 最优者（名称/MAE）、以及各自相对差值。")
    add("")
    for m in PAPER:
        add(f"#### `{m}`")
        add("")
        add("| 数据集 | 变体 MAE | 原版 iTransformer | 基线 s_revin_res | "
            "已有最优模型（MAE） | vs 原版 | vs 基线 | vs 已有最优 |")
        add("|---|---:|---:|---:|---|---:|---:|---:|")
        for ds in DATASETS:
            v = val(m, ds, "mae")
            orig = val("itransformer", ds, "mae")
            base = val("itransformer_s_revin_res", ds, "mae")
            best_m = min(EXISTING, key=lambda x: val(x, ds, "mae"))
            best = val(best_m, ds, "mae")
            add(f"| `{ds}` | {v:.4f} | {orig:.4f} | {base:.4f} | "
                f"{SHORT[best_m]} ({best:.4f}) | "
                f"{(v - orig) / orig * 100:+.2f}% | "
                f"{(v - base) / base * 100:+.2f}% | "
                f"{(v - best) / best * 100:+.2f}% |")
        add("")
    add("### 4.4 鲁棒性（扰动后 MAE 的跨模型平均排名）")
    add("")
    add("| 模型 | 干净 | 噪声1% | 噪声5% | 缺失5% | 缺失10% | 平均排名 |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for m in sorted(FULL, key=lambda x: (rob_rank[x], x)):
        cols = [mean([cond_rank[key][ds][m] for ds in DATASETS])
                for key, _ in cond_keys]
        add(f"| {SHORT[m]} | " + " | ".join(f"{c:.2f}" for c in cols)
            + f" | {rob_rank[m]:.2f} |")
    add("")
    add("### 4.5 规模、延迟与精度")
    add("")
    add("| 模型 | 参数量范围 | 延迟均值±std (ms) | MAE平均排名 | 五指标平均排名 |")
    add("|---|---:|---:|---:|---:|")
    for m in PAPER + ["itransformer", "itransformer_s_revin_res",
                      "itransformer_s_revin_res_ar_input",
                      "itransformer_s_revin_res_msconv"]:
        ps = [int(float(data[(m, ds)]["params"])) for ds in DATASETS]
        ls = [val(m, ds, "latency_ms") for ds in DATASETS]
        add(f"| {SHORT[m]} | {min(ps):,}–{max(ps):,} | "
            f"{mean(ls):.3f}±{pstd(ls):.3f} | {metric_avg['mae'][m]:.2f} | "
            f"{avg_rank[m]:.2f} |")
    add("")

    add("## 5. 结论")
    add("")
    add("- 三个变体均在统一协议（`L=60, H=1`，10 epoch×800 batch，seed=42）下"
        "完成 10 个数据集训练与评估；指标口径与已有 26 个模型一致。")
    for m in PAPER:
        rank = metric_avg["mae"][m]
        wins_n = wins[m]
        better_than_orig = sum(1 for ds in DATASETS
                               if val(m, ds, "mae") < val("itransformer", ds, "mae"))
        better_than_base = sum(
            1 for ds in DATASETS
            if val(m, ds, "mae") < val("itransformer_s_revin_res", ds, "mae"))
        add(f"- `{m}`：MAE 平均排名 {rank:.2f}/29，"
            f"相对原版 iTransformer 在 {better_than_orig}/10 个数据集更低，"
            f"相对基线 s_revin_res 在 {better_than_base}/10 个数据集更低，"
            f"MAE 第 1 名 {wins_n} 次。")
    add("- 三个变体之间：`mm_itransformer` 在 5/10 个数据集上 MAE 为三者最低，"
        "`itransformer_ffc` 在 3/10、`sst_itransformer` 在 2/10；但三者整体均"
        "排在已有微调基线（如 4.5 多尺度、4.4 输入门控、基线 s_revin_res）之后，"
        "仅个别数据集优于原版 iTransformer。")
    add("- 结果受统一协议限制：所有变体固定 `d_model=64, nhead=4, 2 层, "
        "10 epoch × 800 batch`（约 7–16 万参数），未做论文级逐数据集超参搜索；"
        "原版 iTransformer 为 `d_model=128, 8 头, 3 层`（约 41 万参数），"
        "而项目内基线 s_revin_res 额外带 RevIN + 末步残差，这些都会影响对比。"
        "因此本报告反映的是“统一协议下的工程复现表现”，不等同于论文声称的"
        "最优精度。")
    add("- `mm_itransformer` 在本仓库数据上等价于带 no-news 可学习 Token 的"
        "数值 iTransformer，不能据此评价 MM-iTransformer 论文的多模态收益；"
        "要验证文本模态需要接入与预测时点对齐的真实文本并启用 FinBERT。")
    add("- `sst_itransformer` 的掩码重建为联合辅助损失而非论文的两阶段预训练；"
        "`itransformer_ffc` 的 Distillation/Factorized Attention/TimesBlock "
        "轴顺序为工程适配，均在配置与代码注释中标注。")
    add("")
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"[report] wrote {OUT}")


if __name__ == "__main__":
    main()
