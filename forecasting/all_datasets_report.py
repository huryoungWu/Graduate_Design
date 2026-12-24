# -*- coding: utf-8 -*-
"""生成全模型 × 全数据集对比报告。

数据源：forecasting/SUMMARY.csv（276 次运行）与各模型 metrics.json。
只使用标准库，避免环境中 numpy/torch 版本差异。

用法：
    python -I forecasting/all_datasets_report.py
"""
from __future__ import annotations

import csv
import json
import statistics
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "ALL_MODELS_ALL_DATASETS_COMPARISON.md"

DATASETS = ["psm", "sml_machine-1-1", "sml_machine-1-2", "sml_machine-2-1",
            "batadal", "leakdb_hanoi500", "leakdb_hanoi1000", "leakdb_net1",
            "swat", "wadi", "wuhan", "mianyang"]
SHORT_DS = {
    "psm": "psm",
    "sml_machine-1-1": "sml-1-1",
    "sml_machine-1-2": "sml-1-2",
    "sml_machine-2-1": "sml-2-1",
    "batadal": "batadal",
    "leakdb_hanoi500": "hanoi500",
    "leakdb_hanoi1000": "hanoi1000",
    "leakdb_net1": "net1",
    "swat": "swat",
    "wadi": "wadi",
    "wuhan": "wuhan",
    "mianyang": "mianyang",
}

NEW = [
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
FULL = NEW + REFS
PAPER_MODELS = {"itransformer_ffc", "sst_itransformer", "mm_itransformer"}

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
}
TYPE = {m: "新方案" for m in NEW}
TYPE["itransformer_s_revin_res"] = "基线"
TYPE["itransformer"] = "原始 iTransformer"
for m in REFS:
    if m != "itransformer":
        TYPE[m] = "参考架构"

METRICS = [("mae", "MAE"), ("rmse", "RMSE"), ("mape", "MAPE"),
           ("p95_ape", "P95-APE"), ("er5_pct", "ER5")]
CONDS = [("mae_noise_0.01", "噪声1%"), ("mae_noise_0.05", "噪声5%"),
         ("mae_missing_0.05", "缺失5%"), ("mae_missing_0.10", "缺失10%")]


def f4(v: float) -> str:
    return f"{v:.4f}"


def f3(v: float) -> str:
    return f"{v:.3f}"


def f2(v: float) -> str:
    return f"{v:.2f}"


def pct(v: float, nd: int = 2, sign: bool = False) -> str:
    return f"{v * 100:+.{nd}f}%" if sign else f"{v * 100:.{nd}f}%"


def praw(v: float) -> str:
    """CSV 中的 mape/p95_ape/er5_pct 已经是百分数，不再乘 100。"""
    return f"{v:.2f}%"


def mean(xs):
    return statistics.fmean(xs)


def pstd(xs):
    return statistics.pstdev(xs)


def rank_map(values: dict[str, float]) -> dict[str, float]:
    """升序排名，并列取平均名次。"""
    items = sorted(values.items(), key=lambda kv: (kv[1], kv[0]))
    ranks: dict[str, float] = {}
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
    # 本报告只统计 H=1 的 direct 结果；rolling 与多步结果见其它报告
    rows = [r for r in rows
            if int(float(r.get("horizon", 1))) == 1
            and r.get("mode", "direct") == "direct"]
    data = {(r["model"], r["dataset"]): r for r in rows}
    missing = [(m, ds) for m in FULL for ds in DATASETS
               if (m, ds) not in data]
    if missing:
        raise SystemExit(f"缺少运行结果：{missing[:5]} ...")
    partial = sorted({r["model"] for r in rows} - set(FULL) - PAPER_MODELS)
    partial_rows = [r for r in rows if r["model"] in partial]
    meta = {}
    for ds in DATASETS:
        p = HERE / "direct" / "itransformer_s_revin_res" / ds / "metrics.json"
        if not p.exists():
            p = HERE / "itransformer_s_revin_res" / ds / "metrics.json"
        meta[ds] = json.loads(p.read_text(encoding="utf-8"))["dataset_meta"]
    normal = json.loads((HERE / "normal_mae_cache.json").read_text(
        encoding="utf-8"))
    return data, partial_rows, meta, normal, len(rows)


def main():
    data, partial_rows, meta, normal, n_rows = load()
    val = lambda m, ds, k: float(data[(m, ds)][k])  # noqa: E731

    # 逐数据集逐指标排名
    rk = {}
    for key, _ in METRICS:
        rk[key] = {ds: rank_map({m: val(m, ds, key) for m in FULL})
                   for ds in DATASETS}
    cond_rank = {}
    for key, _ in [("mae", "干净")] + CONDS:
        cond_rank[key] = {ds: rank_map({m: val(m, ds, key) for m in FULL})
                          for ds in DATASETS}

    def mranks(key):
        return {m: [rk[key][ds][m] for ds in DATASETS] for m in FULL}

    MR = {key: mranks(key) for key, _ in METRICS}
    avg_rank = {m: mean([mean(MR[key][m]) for key, _ in METRICS])
                for m in FULL}
    rank_std = {m: mean([pstd(MR[key][m]) for key, _ in METRICS])
                for m in FULL}
    metric_std = {m: pstd([mean(MR[key][m]) for key, _ in METRICS])
                  for m in FULL}
    level_order = sorted(FULL, key=lambda m: (avg_rank[m], m))
    fluct_order = sorted(FULL, key=lambda m: (rank_std[m], m))
    level_pos = {m: i for i, m in enumerate(level_order, 1)}
    fluct_pos = {m: i for i, m in enumerate(fluct_order, 1)}

    mae_rank = MR["mae"]
    worst_rank = {m: max(mae_rank[m]) for m in FULL}
    worst_ds = {m: DATASETS[mae_rank[m].index(worst_rank[m])] for m in FULL}
    top3 = {m: sum(1 for r in mae_rank[m] if r <= 3) for m in FULL}
    wins = {m: sum(1 for r in mae_rank[m] if r == 1) for m in FULL}

    cvs = {}
    for m in FULL:
        vals = []
        for key, _ in METRICS:
            arr = [val(m, ds, key) for ds in DATASETS]
            mu = mean(arr)
            vals.append(pstd(arr) / mu if mu > 1e-12 else float("nan"))
        cvs[m] = mean(vals)

    # 鲁棒性
    deg_ds = {m: {} for m in FULL}
    for m in FULL:
        for ds in DATASETS:
            clean = val(m, ds, "mae")
            deg_ds[m][ds] = mean([(val(m, ds, key) - clean) / clean
                                  for key, _ in CONDS])
    deg_mean = {m: mean(list(deg_ds[m].values())) for m in FULL}
    deg_std = {m: pstd(list(deg_ds[m].values())) for m in FULL}
    deg_worst_ds = {m: max(deg_ds[m], key=lambda ds: deg_ds[m][ds])
                    for m in FULL}
    overall_cond = {
        key: mean([(val(m, ds, key) - val(m, ds, "mae")) / val(m, ds, "mae")
                   for m in FULL for ds in DATASETS])
        for key, _ in CONDS}
    rob_rank = {}
    for m in FULL:
        vals = []
        for key, _ in [("mae", "干净")] + CONDS:
            vals.append(mean([cond_rank[key][ds][m] for ds in DATASETS]))
        rob_rank[m] = mean(vals)
    rob_order = sorted(FULL, key=lambda m: (rob_rank[m], m))
    win_count = Counter(min(FULL, key=lambda m: val(m, ds, "mae"))
                        for ds in DATASETS)

    # 时间段漂移：仅正常点的 val→test MAE 比值
    drift = {}
    for m in FULL:
        ratios = []
        for ds in DATASETS:
            rec = normal[f"{m}|{ds}"]
            ratios.append(rec["test"] / rec["val"])
        drift[m] = ratios

    def prange(m):
        ps = [int(float(data[(m, ds)]["params"])) for ds in DATASETS]
        return f"{min(ps):,}" if min(ps) == max(ps) else f"{min(ps):,}–{max(ps):,}"

    def lat_stats(m):
        ls = [val(m, ds, "latency_ms") for ds in DATASETS]
        return f"{mean(ls):.3f}±{pstd(ls):.3f}"

    def krange(m):
        ps = [int(float(data[(m, ds)]["params"])) for ds in DATASETS]
        return f"{min(ps)/1000:.0f}–{max(ps)/1000:.0f}k"

    def latm(m):
        return f"{mean([val(m, ds, 'latency_ms') for ds in DATASETS]):.2f} ms"

    def mm(m):
        return f"{avg_rank[m]:.2f}±{rank_std[m]:.2f}"

    L = []
    add = L.append

    add("# 全模型 × 全数据集时序预测对比（H=1）")
    add("")
    n_ds = len(DATASETS)
    n_model = len(FULL)
    n_partial_models = len({r["model"] for r in partial_rows})
    add(f"> 数据源：`forecasting/SUMMARY.csv`（{n_rows} 次运行，{n_ds} 个数据集）。"
        f"主表覆盖 {n_model} 个在全部 {n_ds} 个数据集上都有完整结果的模型；"
        f"只在 SWaT/PSM 上运行的 {n_partial_models} 个早期变体见附录 A。"
        "三篇论文的 iTransformer 变体（FFC/SST/MM）因单独在 "
        "`ITRANSFORMER_THREE_PAPER_VARIANTS_COMPARISON.md` 中对比，不参与本表排名。")
    add("")
    add("## 1. 实验口径")
    add("")
    add(f"- 数据集：{n_ds} 个 clean 多元工业时序数据集（{n_ds - 2} 个公开基准 + 2 个"
        "无标签真实水厂数据集 `wuhan` / `mianyang`）；每个数据集按时间顺序"
        "切分训练/验证/测试。")
    add("- 预测设置：`L=60`，`H=1`；MSE 损失、Adam `lr=1e-4`、batch 256、"
        "10 epoch × 800 batch、`seed=42`。")
    add("- 所有模型在每个数据集上独立训练，使用同一结构/超参，不做数据集特定调参。"
        "因此本文的“泛化性”指**同架构跨数据集重训 + 未见测试段**，"
        "不是 zero-shot 跨领域迁移。")
    add("- 指标在反标准化后的物理量纲上计算，先逐通道再宏平均；"
        "MAPE/P95-APE/ER5 只统计 `|y| > 1%·P99(|y|)` 的点，"
        "并排除 P99≤1e-8 或有效点 <max(30, 20%) 的近常量/稀疏通道。")
    add("- 参数量只统计可训练张量；延迟为 batch=1 的中位数，训练 GPU 上测量 200 次。")
    add(f"- 排名：每个数据集内对 {n_model} 个模型排名，1=最好；并列取平均名次。"
        f"“平均排名”先对每个数据集排名、再对 {n_ds} 个数据集取平均；"
        f"“排名std”为这 {n_ds} 个名次的标准差。")
    add("- 鲁棒性：测试输入加 σ=0.01/0.05 高斯噪声，或随机置零 5%/10%；"
        "相对退化 = (扰动后 MAE − 干净 MAE) / 干净 MAE。")
    add("- “跨领域稳定性”按项目定义文档统一指**跨数据集稳定性**，"
        f"即同一模型在 {n_ds} 个数据集上重新训练后的性能水平与排名波动，"
        "不是 zero-shot 迁移。")
    add("- `wuhan` / `mianyang` 为无标签真实水厂数据（验证/测试标签全 0，"
        "不参与异常标签相关口径）：Wuhan 截断到第一个连续缺失段之前"
        "（2026-06-11~2026-07-16，1 s，114 通道），Mianyang 全段"
        "（2026-04-14~2026-06-09，2 s，58 通道）；孤立缺失与极端坏值"
        "（超出列鲁棒界 1000 倍，如 -6e23 哨兵值）用前向填充替换；"
        "删除训练段恒定列；按 70%/6%/24% 时间顺序切分（验证/测试段取"
        "后 30% 的 20%/80%，与 SWaT/WADI 切分规则一致）。")
    add("")

    add("## 2. 数据集与模型")
    add("")
    add("### 2.1 数据集")
    add("")
    add("| 数据集 | 通道数 | 训练 / 验证 / 测试 | 采样间隔 | MAE 最优模型 |")
    add("|---|---:|---:|---:|---|")
    for ds in DATASETS:
        m = meta[ds]
        best = min(FULL, key=lambda x: val(x, ds, "mae"))
        add(f"| `{ds}` | {m['n_features']} | "
            f"{m['n_train']:,} / {m['n_val']:,} / {m['n_test']:,} | "
            f"{m['sampling_seconds']} s | {SHORT[best]} |")
    add("")
    add("### 2.2 模型代号对照")
    add("")
    add("| 显示名 | 代码名 | 类型 | 参数量范围 | 延迟均值±std (ms) |")
    add("|---|---|---|---:|---:|")
    for m in FULL:
        add(f"| {SHORT[m]} | `{m}` | {TYPE[m]} | {prange(m)} | {lat_stats(m)} |")
    add("")
    add("> 参数量随输入通道数变化（输入投影/变量嵌入维度），同一模型在不同数据集上不同；"
        f"表中为 {n_ds} 个数据集的范围。延迟为 {n_ds} 个数据集上的均值±std，"
        "亚毫秒波动较大，只作量级参考。")
    add("")

    add("## 3. 每个模型在每个数据集上的主指标")
    add("")
    add("每张表按 MAE 升序，**加粗**为该数据集 MAE 最优模型。"
        "MAPE/P95-APE/ER5 为百分比数值。PSM/SML 的 MAE 量级较小"
        "（约 0.009–0.03），4 位小数下部分数值显示相同，"
        "排序与加粗按未舍入值计算。")
    add("")
    for i, ds in enumerate(DATASETS, 1):
        m = meta[ds]
        add(f"### 3.{i} `{ds}`（C={m['n_features']}，测试 {m['n_test']:,} 点）")
        add("")
        add("| 模型 | 参数量 | MAE | RMSE | MAPE | P95-APE | ER5 | 延迟(ms) |")
        add("|---|---:|---:|---:|---:|---:|---:|---:|")
        order = sorted(FULL, key=lambda x: (val(x, ds, "mae"), x))
        best = order[0]
        for x in order:
            name = f"**{SHORT[x]}**" if x == best else SHORT[x]
            add(f"| {name} | {int(float(data[(x, ds)]['params'])):,} | "
                f"{f4(val(x, ds, 'mae'))} | {f4(val(x, ds, 'rmse'))} | "
                f"{praw(val(x, ds, 'mape'))} | {praw(val(x, ds, 'p95_ape'))} | "
                f"{praw(val(x, ds, 'er5_pct'))} | {f3(val(x, ds, 'latency_ms'))} |")
        add("")

    add("## 4. 泛化性")
    add("")
    add("### 4.1 测试 MAE 矩阵")
    add("")
    add("| 模型 | " + " | ".join(SHORT_DS[ds] for ds in DATASETS)
        + " | MAE平均排名 | 五指标平均排名 |")
    add("|---|" + "|".join(["---:"] * (len(DATASETS) + 2)) + "|")
    for x in sorted(FULL, key=lambda m: (mean(mae_rank[m]), m)):
        cells = [f4(val(x, ds, "mae")) for ds in DATASETS]
        add(f"| {SHORT[x]} | " + " | ".join(cells)
            + f" | {f2(mean(mae_rank[x]))} | {f2(avg_rank[x])} |")
    add("")
    add("> 按 MAE 平均排名升序。缩写：`sml-1-1/1-2/2-1` = "
        "`sml_machine-1-1/1-2/2-1`；`hanoi500/1000` = `leakdb_hanoi500/1000`；"
        "`net1` = `leakdb_net1`。MAE 量纲随数据集变化，跨数据集比较看平均排名。")
    add("")

    add("### 4.2 泛化水平（测试集五指标平均排名）")
    add("")
    add("| 模型 | MAE | RMSE | MAPE | P95-APE | ER5 | 五指标平均 | MAE 第1次数 | MAE 前三次数 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for x in level_order:
        add(f"| {SHORT[x]} | {f2(mean(MR['mae'][x]))} | "
            f"{f2(mean(MR['rmse'][x]))} | {f2(mean(MR['mape'][x]))} | "
            f"{f2(mean(MR['p95_ape'][x]))} | {f2(mean(MR['er5_pct'][x]))} | "
            f"{f2(avg_rank[x])} | {wins[x]} | {top3[x]} |")
    add("")
    add(f"> 每个单元格是该指标在 {n_ds} 个数据集上的平均排名（1=最好）。"
        "五指标平均排名用于衡量跨数据集泛化水平；最后两列只统计 MAE。")
    add("")

    add("### 4.3 各数据集 MAE 前三名")
    add("")
    add("| 数据集 | 第 1 | MAE | 第 2 | MAE | 第 3 | MAE |")
    add("|---|---|---:|---|---:|---|---:|")
    for ds in DATASETS:
        order = sorted(FULL, key=lambda x: (val(x, ds, "mae"), x))[:3]
        cells = []
        for x in order:
            cells += [SHORT[x], f4(val(x, ds, "mae"))]
        add(f"| `{ds}` | " + " | ".join(cells) + " |")
    add("")
    win_txt = "、".join(f"{SHORT[m]} {n} 次" for m, n in win_count.most_common())
    add(f"> {n_ds} 个数据集各自的第一名：{win_txt}。"
        "没有模型在所有数据集上第一，说明数据集间差异实质存在。")
    add("")

    add("### 4.4 时间段泛化（仅正常点的 val→test MAE 比值）")
    add("")
    add("| 模型 | 比值中位数 | 最小 | 最大 | 最大所在数据集 |")
    add("|---|---:|---:|---:|---|")
    for x in sorted(FULL, key=lambda m: (statistics.median(drift[m]), m)):
        ratios = drift[x]
        mx = max(ratios)
        add(f"| {SHORT[x]} | {statistics.median(ratios):.2f} | {min(ratios):.2f} | "
            f"{mx:.2f} | `{DATASETS[ratios.index(mx)]}` |")
    add("")
    med_all = [statistics.median(drift[m]) for m in FULL]
    max_ds_count = Counter(DATASETS[r.index(max(r))] for r in drift.values())
    max_txt = "、".join(f"`{ds}`（{n} 次）" for ds, n in max_ds_count.most_common(4))
    add("> 比值 = 测试段正常点 MAE / 验证段正常点 MAE，衡量同一数据集内"
        "验证段→测试段的时间漂移放大倍数。"
        f"{n_model} 个模型的中位数集中在 "
        f"{min(med_all):.2f}–{max(med_all):.2f}；"
        f"各模型最大比值所在数据集分布：{max_txt}。"
        "WADI/SWaT 的工况差异本身很大，`wuhan`/`mianyang` 无异常标签且验证/"
        "测试段为连续时间段，比值更接近 1。该比值受数据集主导，"
        "**不能单独用来给模型泛化性排序**，应与 4.1/4.2 的测试 MAE 排名结合阅读。")
    add("")

    add("## 5. 鲁棒性")
    add("")
    add("### 5.1 扰动后 MAE 的跨模型平均排名（主口径）")
    add("")
    add("| 模型 | 干净 | 噪声1% | 噪声5% | 缺失5% | 缺失10% | 平均排名 |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for x in rob_order:
        cells = [f2(mean([cond_rank[key][ds][x] for ds in DATASETS]))
                 for key, _ in [("mae", "干净")] + CONDS]
        add(f"| {SHORT[x]} | " + " | ".join(cells) + f" | {f2(rob_rank[x])} |")
    add("")
    add(f"> 每个数据集内按扰动后 MAE 对 {n_model} 个模型排名，再对 {n_ds} 个数据集平均。"
        "该口径避免了“本身误差大所以相对退化小”的假象，是跨架构鲁棒性的主口径。")
    add("")

    add("### 5.2 相对干净 MAE 的退化（辅助口径）")
    add("")
    add("| 模型 | 噪声1% | 噪声5% | 缺失5% | 缺失10% | 平均退化 | 退化std | 最差数据集 |")
    add("|---|---:|---:|---:|---:|---:|---:|---|")
    for x in sorted(FULL, key=lambda m: (deg_mean[m], m)):
        cond_means = [mean([(val(x, ds, key) - val(x, ds, "mae"))
                            / val(x, ds, "mae") for ds in DATASETS])
                      for key, _ in CONDS]
        add(f"| {SHORT[x]} | " + " | ".join(pct(v) for v in cond_means)
            + f" | {pct(deg_mean[x])} | {pct(deg_std[x])} | "
            f"`{deg_worst_ds[x]}` ({pct(deg_ds[x][deg_worst_ds[x]])}) |")
    add("")
    add("> 负值表示扰动后 MAE 反而下降；退化值越小不代表模型越鲁棒——"
        "本身 MAE 很高的模型（如 Seq2Seq-LSTM）相对退化可以很小，但扰动后的绝对误差仍很大。"
        "因此该表只作辅助，鲁棒性结论以 5.1 的排名为准。")
    add("")

    add("### 5.3 逐数据集鲁棒性：四种扰动下的平均相对退化")
    add("")
    add("| 模型 | " + " | ".join(SHORT_DS[ds] for ds in DATASETS) + " | 平均 |")
    add("|---|" + "|".join(["---:"] * (len(DATASETS) + 1)) + "|")
    ds_min = {ds: min(FULL, key=lambda m: deg_ds[m][ds]) for ds in DATASETS}
    for x in level_order:
        cells = []
        for ds in DATASETS:
            v = pct(deg_ds[x][ds], nd=1, sign=True)
            cells.append(f"**{v}**" if x == ds_min[ds] else v)
        add(f"| {SHORT[x]} | " + " | ".join(cells)
            + f" | {pct(deg_mean[x], nd=2, sign=True)} |")
    add("")
    ds_deg = {ds: mean([deg_ds[m][ds] for m in FULL]) for ds in DATASETS}
    worst_ds_deg = sorted(DATASETS, key=lambda ds: ds_deg[ds], reverse=True)[:3]
    best_ds_deg = sorted(DATASETS, key=lambda ds: ds_deg[ds])[:2]
    add("> 每个单元格 = 该模型在该数据集上四种扰动相对退化的平均；加粗为该数据集退化最小。"
        "负值表示扰动后反而更好。跨数据集看，"
        + "、".join(f"`{ds}`（{ds_deg[ds]*100:.1f}%）" for ds in worst_ds_deg)
        + " 的退化最大；"
        + "、".join(f"`{ds}`（{ds_deg[ds]*100:.1f}%）" for ds in best_ds_deg)
        + " 最小。")
    add("")

    add("## 6. 跨数据集（跨领域）稳定性")
    add("")
    add("### 6.1 各指标的平均排名与排名波动")
    add("")
    add("| 模型 | MAE | RMSE | MAPE | P95-APE | ER5 | 五指标平均 | 平均排名std |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    for x in level_order:
        cells = []
        for key, _ in METRICS:
            a = MR[key][x]
            cells.append(f"{mean(a):.2f}±{pstd(a):.2f}")
        add(f"| {SHORT[x]} | " + " | ".join(cells)
            + f" | {f2(avg_rank[x])} | {f2(rank_std[x])} |")
    add("")
    add(f"> 每格为“{n_ds} 个数据集平均排名 ± 排名std”。"
        "平均排名反映水平，排名std反映跨数据集波动；"
        "排名std小也可能是“稳定地差”，需与平均排名一起看。")
    add("")

    add("### 6.2 每个模型的跨领域稳定性总表")
    add("")
    add("| 水平名次 | 波动名次 | 模型 | 五指标平均排名 | 排名std | MAE最差名次 | 最差数据集 | MAE前三次数 | 平均CV | 鲁棒性平均排名 | 鲁棒性平均退化 |")
    add("|---:|---:|---|---:|---:|---:|---|---:|---:|---:|---:|")
    for x in level_order:
        add(f"| {level_pos[x]} | {fluct_pos[x]} | {SHORT[x]} | "
            f"{f2(avg_rank[x])} | {f2(rank_std[x])} | {worst_rank[x]:.0f} | "
            f"`{worst_ds[x]}` | {top3[x]} | {pct(cvs[x], nd=1)} | "
            f"{f2(rob_rank[x])} | {pct(deg_mean[x])} |")
    add("")
    add("> 水平名次按五指标平均排名升序；波动名次按平均排名std升序；两者独立。"
        "鲁棒性平均排名来自 5.1（1=最好）。平均CV = 五项指标跨数据集 CV 的平均，"
        "受数据集量纲/难度影响，只作辅助。")
    add("")

    add("### 6.3 规模、延迟与精度的权衡")
    add("")
    add("| 模型 | 参数量范围 | 延迟均值±std (ms) | 延迟范围 (ms) | 五指标平均排名 |")
    add("|---|---:|---:|---:|---:|")
    for x in level_order:
        lat = [val(x, ds, "latency_ms") for ds in DATASETS]
        add(f"| {SHORT[x]} | {prange(x)} | {lat_stats(x)} | "
            f"{min(lat):.3f}–{max(lat):.3f} | {f2(avg_rank[x])} |")
    add("")

    # 结论：全部由上面的统计量生成
    top5 = level_order[:5]
    best_ref = min(REFS, key=lambda m: avg_rank[m])
    best_classic = min([m for m in REFS if m != "itransformer"],
                       key=lambda m: avg_rank[m])
    rob_top5 = rob_order[:5]
    n_new_top16 = sum(m in NEW for m in level_order[:16])
    n_new_rob16 = sum(m in NEW for m in rob_order[:16])
    best_rob = rob_order[0]
    lowest_deg = min(FULL, key=lambda m: deg_mean[m])
    competitive = [m for m in FULL if avg_rank[m] <= 10]
    stable_comp = min(competitive, key=lambda m: rank_std[m])
    best_level = level_order[0]
    best_fluct = fluct_order[0]
    fastest = min(FULL, key=lambda m: mean([val(m, ds, "latency_ms")
                                            for ds in DATASETS]))
    smallest = min(FULL, key=lambda m: min(int(float(data[(m, ds)]["params"]))
                                           for ds in DATASETS))
    new_degs = [deg_mean[m] for m in NEW]
    fft = "itransformer_s_revin_res_fft"
    scalar = "itransformer_s_revin_res_ar_scalar"
    base = "itransformer_s_revin_res"
    msconv = "itransformer_s_revin_res_msconv"
    inputg = "itransformer_s_revin_res_ar_input"
    gnn_only = "itransformer_s_revin_res_gnn_only"
    bottleneck = "itransformer_s_revin_res_ffn_bottleneck"

    add("## 7. 结论")
    add("")
    new_top16_txt = ("16 个新方案全部进入前 16 名"
                     if n_new_top16 == len(NEW)
                     else f"前 16 名中有 {n_new_top16} 个新方案")
    new_rob16_txt = ("16 个新方案同样占据前 16 名"
                     if n_new_rob16 == len(NEW)
                     else f"前 16 名中有 {n_new_rob16} 个新方案")
    add(f"1. **泛化水平**：五指标平均排名前五为 "
        + "、".join(f"`{SHORT[m]}`（{avg_rank[m]:.2f}）" for m in top5)
        + f"。{new_top16_txt}；最好的参考模型是 "
        f"`{SHORT[best_ref]}`（{avg_rank[best_ref]:.2f}），"
        f"经典架构中最好的是 `{SHORT[best_classic]}`"
        f"（{avg_rank[best_classic]:.2f}）。")
    add(f"2. **数据集差异**：{n_ds} 个数据集的第一名分散在 "
        + "、".join(f"`{SHORT[m]}`（{n} 次）" for m, n in win_count.most_common())
        + "。`Transformer` 在 BATADAL 上 MAE 最低，但在 LeakDB 上明显退化，"
        "平均排名仍靠后；这说明单数据集第一名不能代表跨领域稳定性。")
    add(f"3. **鲁棒性（主口径）**：扰动后 MAE 平均排名前五为 "
        + "、".join(f"`{SHORT[m]}`（{rob_rank[m]:.2f}）" for m in rob_top5)
        + f"；{new_rob16_txt}。"
        f"鲁棒性最好的是 `{SHORT[best_rob]}`。")
    add(f"4. **相对退化（辅助口径）**：新方案的 {n_ds} 数据集平均退化在 "
        f"{min(new_degs)*100:.2f}%–{max(new_degs)*100:.2f}%；"
        f"`{SHORT[lowest_deg]}` 的相对退化最低（{deg_mean[lowest_deg]*100:.2f}%），"
        f"但其五指标平均排名为 {avg_rank[lowest_deg]:.2f}，"
        "说明“相对退化小”只是因为干净 MAE 本身高，不能据此判定更鲁棒。"
        f"全体 {n_model}×{n_ds} 组合上，缺失 10% 的平均退化"
        f"（{overall_cond['mae_missing_0.10']*100:.2f}%）远大于噪声 5%"
        f"（{overall_cond['mae_noise_0.05']*100:.2f}%），缺失比噪声更难恢复。")
    add(f"5. **跨领域稳定性**：平均排名最好的 `{SHORT[best_level]}`"
        f"（{avg_rank[best_level]:.2f}，排名std {rank_std[best_level]:.2f}）；"
        f"全体中排名波动最小的是 `{SHORT[best_fluct]}`"
        f"（std {rank_std[best_fluct]:.2f}），但其平均排名为 "
        f"{avg_rank[best_fluct]:.2f}，属于“稳定地靠后”。"
        f"在平均排名 ≤10 的竞争模型中，波动最小的是 `{SHORT[stable_comp]}`"
        f"（{avg_rank[stable_comp]:.2f}±{rank_std[stable_comp]:.2f}）；"
        f"`{SHORT[fft]}`（{mm(fft)}）、`{SHORT[scalar]}`（{mm(scalar)}）和 "
        f"`{SHORT[base]}`（{mm(base)}）在水平与波动之间也较均衡"
        "（见 6.1/6.2）。")
    if smallest == fastest:
        add(f"6. **规模/延迟**：`{SHORT[smallest]}` 同时是最小参数量"
            f"（{prange(smallest)}）和最快（{lat_stats(fastest)} ms）的模型，"
            f"但五指标平均排名为 {avg_rank[smallest]:.2f}，精度代价明显。"
            f"精度与效率较均衡的是 `{SHORT[fft]}`（{krange(fft)} 参数、"
            f"{latm(fft)}、平均排名 {avg_rank[fft]:.2f}）、"
            f"`{SHORT[msconv]}`（{krange(msconv)}、{latm(msconv)}、"
            f"{avg_rank[msconv]:.2f}）和 `{SHORT[inputg]}`"
            f"（{krange(inputg)}、{latm(inputg)}、{avg_rank[inputg]:.2f}）；"
            f"`{SHORT[base]}` 更轻（{krange(base)}、{latm(base)}）"
            f"但平均排名 {avg_rank[base]:.2f}。")
    else:
        add(f"6. **规模/延迟**：最小参数量模型是 `{SHORT[smallest]}`"
            f"（{prange(smallest)}），最快是 `{SHORT[fastest]}`"
            f"（{lat_stats(fastest)} ms），五指标平均排名分别为 "
            f"{avg_rank[smallest]:.2f} 和 {avg_rank[fastest]:.2f}，精度代价明显。"
            f"精度与效率较均衡的是 `{SHORT[fft]}`（{krange(fft)} 参数、"
            f"{latm(fft)}、平均排名 {avg_rank[fft]:.2f}）、"
            f"`{SHORT[msconv]}`（{krange(msconv)}、{latm(msconv)}、"
            f"{avg_rank[msconv]:.2f}）和 `{SHORT[inputg]}`"
            f"（{krange(inputg)}、{latm(inputg)}、{avg_rank[inputg]:.2f}）；"
            f"`{SHORT[base]}` 更轻（{krange(base)}、{latm(base)}）"
            f"但平均排名 {avg_rank[base]:.2f}。")
    add(f"7. **时间漂移**：{n_model} 个模型的正常点 val→test 比值中位数都在 "
        f"{min(med_all):.2f}–{max(med_all):.2f}，"
        "差异远小于数据集之间的差异；最大值主要出现在 WADI/SWaT。"
        "因此跨时间段泛化主要由数据集工况决定，模型结构不是主导因素。")
    add(f"8. **使用建议**：若只看平均精度，选 `{SHORT[best_level]}`；"
        f"若更看重跨数据集波动，选 `{SHORT[fft]}` 或 `{SHORT[scalar]}`；"
        f"若参数/延迟优先，选 `{SHORT[gnn_only]}`（{krange(gnn_only)} 参数，"
        f"平均排名 {avg_rank[gnn_only]:.2f}）或 `{SHORT[bottleneck]}`"
        f"（{krange(bottleneck)}，{avg_rank[bottleneck]:.2f}）。"
        "单 seed 结果存在训练噪声，论文中建议补充 3 seed 的均值±标准差。")
    add("")

    add("## 附录 A. 仅在 SWaT/PSM 上运行的早期变体")
    add("")
    add(f"这些变体没有跑满 {n_ds} 个数据集，不参与上面的 {n_model} 模型排名；"
        "列出已有结果供消融参考。")
    add("")
    add("| 模型 | 数据集 | 参数量 | MAE | RMSE | MAPE | P95-APE | ER5 | 延迟(ms) |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in sorted(partial_rows, key=lambda r: (r["model"], r["dataset"])):
        add(f"| `{r['model']}` | `{r['dataset']}` | "
            f"{int(float(r['params'])):,} | {f4(float(r['mae']))} | "
            f"{f4(float(r['rmse']))} | {praw(float(r['mape']))} | "
            f"{praw(float(r['p95_ape']))} | {praw(float(r['er5_pct']))} | "
            f"{f3(float(r['latency_ms']))} |")
    add("")
    add("## 附录 B. 指标与统计口径")
    add("")
    add("| 指标 | 定义 | 越小越好 |")
    add("|---|---|---|")
    add("| MAE | 逐通道平均绝对误差，再对通道宏平均（物理量纲） | 是 |")
    add("| RMSE | 逐通道均方根误差，再宏平均 | 是 |")
    add("| MAPE | 逐通道平均绝对百分比误差，排除近零点和近常量/稀疏通道 | 是 |")
    add("| P95-APE | 绝对百分比误差的 95% 分位，逐通道再宏平均 | 是 |")
    add("| ER5 | 绝对百分比误差超过 5% 的比例 | 是 |")
    add("| 参数量 | 可训练张量元素数 | 视场景 |")
    add("| 延迟 | batch=1 单次前向中位数，200 次重复 | 视场景 |")
    add("| 鲁棒性退化 | (扰动后 MAE − 干净 MAE)/干净 MAE，四种扰动平均 | 是 |")
    add(f"| 平均排名 | 每个数据集内排名后，对 {n_ds} 个数据集平均 | 是 |")
    add(f"| 排名std | {n_ds} 个数据集名次的标准差，衡量跨数据集波动 | 是 |")
    add("| 平均CV | 五项指标跨数据集 std/mean 的平均，仅辅助 | 是 |")
    add("")
    add("> 复现：`python -I forecasting/all_datasets_report.py`。"
        "原始逐模型结果在 `forecasting/direct/<model>/<dataset>/metrics.json`，"
        "汇总在 `forecasting/SUMMARY.csv`；鲁棒性/漂移的专项分析见 "
        "`forecasting/STABILITY_ANALYSIS.md`。")
    add("")

    OUT.write_text("\n".join(L), encoding="utf-8")
    print(f"[report] wrote {OUT} ({len(L)} lines)")


if __name__ == "__main__":
    main()
