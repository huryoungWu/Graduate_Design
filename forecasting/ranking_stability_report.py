# -*- coding: utf-8 -*-
"""生成「各数据集模型排名 + 模型泛化性/鲁棒性/跨数据集稳定性」报告。

数据源：forecasting/SUMMARY.csv（H=1, 26 个主模型 × 12 个数据集）
与各模型 metrics.json / normal_mae_cache.json。只使用标准库。

输出：forecasting/RANKING_AND_STABILITY_REPORT.md

用法：
    python -I forecasting/ranking_stability_report.py
"""
from __future__ import annotations

import csv
import json
import statistics
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "RANKING_AND_STABILITY_REPORT.md"

DATASETS = [
    "psm", "sml_machine-1-1", "sml_machine-1-2", "sml_machine-2-1",
    "batadal", "leakdb_hanoi500", "leakdb_hanoi1000", "leakdb_net1",
    "swat", "wadi", "wuhan", "mianyang",
]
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
UNLABELED = {"wuhan", "mianyang"}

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
MAIN = NEW + REFS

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
CONDS = [("mae", "干净"), ("mae_noise_0.01", "噪声1%"),
         ("mae_noise_0.05", "噪声5%"), ("mae_missing_0.05", "缺失5%"),
         ("mae_missing_0.10", "缺失10%")]
PERTURB = CONDS[1:]


def mean(xs):
    return statistics.fmean(xs)


def pstd(xs):
    return statistics.pstdev(xs)


def rank_map(values: dict[str, float]) -> dict[str, float]:
    """升序排名（越小越好），并列取平均名次。"""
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


def f4(v):
    return f"{v:.4f}"


def f2(v):
    return f"{v:.2f}"


def praw(v):
    return f"{v:.2f}%"


def pct(v, nd=2, sign=False):
    return f"{v * 100:+.{nd}f}%" if sign else f"{v * 100:.{nd}f}%"


def result_path(model, dataset, filename="metrics.json"):
    """直接预测结果优先从 direct/<model>/<dataset>/ 读取，兼容旧路径。"""
    for base in (HERE / "direct", HERE):
        p = base / model / dataset / filename
        if p.exists():
            return p
    return HERE / "direct" / model / dataset / filename


def load():
    with (HERE / "SUMMARY.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    data = {}
    for r in rows:
        if int(float(r["horizon"])) != 1:
            continue
        if r.get("mode", "direct") != "direct":
            continue
        if r["model"] in MAIN and r["dataset"] in DATASETS:
            data[(r["model"], r["dataset"])] = r
    missing = [(m, ds) for m in MAIN for ds in DATASETS
               if (m, ds) not in data]
    if missing:
        raise SystemExit(
            f"缺少 H=1 主模型结果 {len(missing)} 个，例如：{missing[:6]}")
    meta = {}
    for ds in DATASETS:
        p = result_path("itransformer_s_revin_res", ds)
        meta[ds] = json.loads(p.read_text(encoding="utf-8"))["dataset_meta"]
    return data, meta


def val(data, m, ds, key):
    return float(data[(m, ds)][key])


def normal_drift(data):
    """仅正常点的 val→test MAE 比值（时间段泛化辅助指标）。"""
    cache = {}
    p = HERE / "normal_mae_cache.json"
    if p.exists():
        cache = json.loads(p.read_text(encoding="utf-8"))
    ratios = {m: {} for m in MAIN}
    for m in MAIN:
        for ds in DATASETS:
            rec = cache.get(f"{m}|{ds}")
            if rec and rec.get("val"):
                ratios[m][ds] = rec["test"] / rec["val"]
            elif ds in UNLABELED:
                r = json.loads(
                    result_path(m, ds).read_text(encoding="utf-8"))
                v = r["metrics"]["val"]["mae_pooled"]
                t = r["metrics"]["test"]["mae_pooled"]
                ratios[m][ds] = t / v
    return ratios


def main():
    data, meta = load()
    L = []
    add = L.append

    # ---------------- 基础排名 ----------------
    rk = {key: {ds: rank_map({m: val(data, m, ds, key) for m in MAIN})
                for ds in DATASETS}
          for key, _ in METRICS}
    cond_rank = {key: {ds: rank_map({m: val(data, m, ds, key) for m in MAIN})
                       for ds in DATASETS}
                 for key, _ in CONDS}

    mr = {key: {m: [rk[key][ds][m] for ds in DATASETS] for m in MAIN}
          for key, _ in METRICS}
    avg_rank = {m: mean([mean(mr[key][m]) for key, _ in METRICS])
                for m in MAIN}
    rank_std = {m: mean([pstd(mr[key][m]) for key, _ in METRICS])
                for m in MAIN}
    mae_rank = mr["mae"]
    worst_rank = {m: max(mae_rank[m]) for m in MAIN}
    worst_ds = {m: DATASETS[mae_rank[m].index(worst_rank[m])] for m in MAIN}
    wins = {m: sum(1 for r in mae_rank[m] if r == 1) for m in MAIN}
    top3 = {m: sum(1 for r in mae_rank[m] if r <= 3) for m in MAIN}

    cvs = {}
    for m in MAIN:
        vals = []
        for key, _ in METRICS:
            arr = [val(data, m, ds, key) for ds in DATASETS]
            mu = mean(arr)
            vals.append(pstd(arr) / mu if mu > 1e-12 else float("nan"))
        cvs[m] = mean(vals)

    # ---------------- 鲁棒性 ----------------
    deg_ds = {m: {} for m in MAIN}
    for m in MAIN:
        for ds in DATASETS:
            clean = val(data, m, ds, "mae")
            deg_ds[m][ds] = mean(
                [(val(data, m, ds, key) - clean) / clean
                 for key, _ in PERTURB])
    deg_mean = {m: mean(list(deg_ds[m].values())) for m in MAIN}
    deg_std = {m: pstd(list(deg_ds[m].values())) for m in MAIN}
    deg_worst_ds = {m: max(deg_ds[m], key=lambda ds: deg_ds[m][ds])
                    for m in MAIN}
    cond_rel = {
        key: {m: mean([(val(data, m, ds, key) - val(data, m, ds, "mae"))
                       / val(data, m, ds, "mae") for ds in DATASETS])
              for m in MAIN}
        for key, _ in PERTURB}
    rob_rank = {m: mean([mean([cond_rank[key][ds][m] for ds in DATASETS])
                         for key, _ in CONDS]) for m in MAIN}

    # ---------------- 名次 ----------------
    gen_order = sorted(MAIN, key=lambda m: (avg_rank[m], m))
    rob_order = sorted(MAIN, key=lambda m: (rob_rank[m], m))
    stab_order = sorted(MAIN, key=lambda m: (rank_std[m], m))
    gen_pos = {m: i for i, m in enumerate(gen_order, 1)}
    rob_pos = {m: i for i, m in enumerate(rob_order, 1)}
    stab_pos = {m: i for i, m in enumerate(stab_order, 1)}
    overall = {m: (gen_pos[m] + rob_pos[m] + stab_pos[m]) / 3.0
               for m in MAIN}
    overall_order = sorted(MAIN, key=lambda m: (overall[m], m))
    overall_pos = {m: i for i, m in enumerate(overall_order, 1)}

    drift = normal_drift(data)
    drift_med = {m: statistics.median(list(v.values()))
                 for m, v in drift.items() if v}

    # ---------------- 报告 ----------------
    add("# 各数据集模型排名与模型泛化性 / 鲁棒性 / 跨数据集稳定性")
    add("")
    add(f"> 数据源：`forecasting/SUMMARY.csv`（H=1，L=60）与各模型 "
        "`metrics.json`。覆盖 12 个数据集 × 26 个主模型 = 312 次完整运行。"
        "早期仅在 SWaT/PSM 上运行的变体、以及只覆盖 10 个公开数据集的"
        "三篇论文变体（FFC/SST/MM）不计入本表统一排名，分别见 "
        "`ALL_MODELS_ALL_DATASETS_COMPARISON.md` 附录 A 与 "
        "`ITRANSFORMER_THREE_PAPER_VARIANTS_COMPARISON.md`。")
    add("")
    add("## 0. 口径说明")
    add("")
    add("- **预测设置**：输入窗口 `L=60`，预测步长 `H=1`；MSE 损失、Adam "
        "`lr=1e-4`、batch 256、10 epoch × 800 batch、`seed=42`；每个数据集"
        "独立训练，所有模型使用同一结构与超参，不做数据集特定调参。")
    add("- **指标**：在反标准化后的物理量纲上计算，先逐通道再宏平均。"
        "MAPE/P95-APE/ER5 只统计 `|y| > 1%·P99(|y|)` 的点，并排除 "
        "`P99≤1e-8` 或有效点 `<max(30, 20%)` 的近常量/稀疏通道。"
        "五项指标均为**越小越好**。")
    add("- **排名**：每个数据集内对 26 个模型按指标升序排名，1=最好，"
        "并列取平均名次。单指标“平均排名”= 12 个数据集名次的均值；"
        "“五指标平均排名”= 五项指标平均排名的均值。")
    add("- **泛化性**：训练段训练、在未见过的测试段上的平均表现，"
        "主指标为五指标平均排名（越小越好）；另给出各数据集 MAE 第 1/前三"
        "次数，以及仅正常点 val→test MAE 比值（时间段漂移，辅助口径）。")
    add("- **鲁棒性**：测试输入加 σ=0.01/0.05 高斯噪声，或随机置零 5%/10%；"
        "主指标为五种条件（干净+四种扰动）下扰动后 MAE 在 12 个数据集上的"
        "平均排名（越小越鲁棒）；辅助指标为相对退化 "
        "`(扰动后 MAE − 干净 MAE)/干净 MAE` 的四条件、12 数据集平均。")
    add("- **跨数据集稳定性**：同一模型在 12 个数据集上重新训练后，"
        "五指标排名与波动（排名std、最差名次、CV）的离散程度；"
        "这里的“跨领域稳定性”统一指**跨数据集稳定性**，不是 zero-shot 迁移。")
    add("- `wuhan` / `mianyang` 为无标签真实水厂数据（val/test 标签全 0），"
        "不影响 MAE/RMSE/MAPE 等预测误差指标；本报告的排名、鲁棒性与稳定性"
        "均基于预测误差，不使用异常标签。")
    add("")

    # ---------- 1. 每个数据集一个排名表 ----------
    add("## 1. 各数据集模型表现排名（每个数据集一张表）")
    add("")
    add("每张表按 **MAE 升序（第 1 名 = 该数据集表现最好）** 排列，"
        "加粗为 MAE 最优模型；最后一列“五指标均名”是在该数据集内综合 "
        "MAE/RMSE/MAPE/P95-APE/ER5 五项排名的均值（越小越好），"
        "两者可能不完全一致。")
    add("")
    add("### 1.0 各数据集最优模型总览")
    add("")
    add("| 数据集 | 通道数 | 测试点数 | 采样间隔 | 最优模型 | MAE | RMSE | MAPE | P95-APE | ER5 |")
    add("|---|---:|---:|---:|---|---:|---:|---:|---:|---:|")
    for ds in DATASETS:
        m0 = meta[ds]
        best = min(MAIN, key=lambda x: (val(data, x, ds, "mae"), x))
        add(f"| `{ds}` | {m0['n_features']} | {m0['n_test']:,} | "
            f"{m0['sampling_seconds']} s | {SHORT[best]} | "
            f"{f4(val(data, best, ds, 'mae'))} | "
            f"{f4(val(data, best, ds, 'rmse'))} | "
            f"{praw(val(data, best, ds, 'mape'))} | "
            f"{praw(val(data, best, ds, 'p95_ape'))} | "
            f"{praw(val(data, best, ds, 'er5_pct'))} |")
    add("")
    win_count = Counter(min(MAIN, key=lambda x: (val(data, x, ds, "mae"), x))
                        for ds in DATASETS)
    add("> 12 个数据集各自 MAE 第 1 名分布："
        + "、".join(f"{SHORT[m]}（{n} 次）"
                    for m, n in win_count.most_common())
        + "。没有模型在所有数据集上第一，说明数据集间差异实质存在。")
    add("")

    for i, ds in enumerate(DATASETS, 1):
        m0 = meta[ds]
        add(f"### 1.{i} `{ds}`（C={m0['n_features']}，"
            f"训练/验证/测试 = {m0['n_train']:,} / {m0['n_val']:,} / "
            f"{m0['n_test']:,}，采样 {m0['sampling_seconds']} s）")
        add("")
        add("| 名次 | 模型 | 类型 | MAE | RMSE | MAPE | P95-APE | ER5 | 五指标均名 | 参数量 | 延迟(ms) |")
        add("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        order = sorted(MAIN, key=lambda x: (val(data, x, ds, "mae"), x))
        for rank_i, x in enumerate(order, 1):
            comp = mean([rk[k][ds][x] for k, _ in METRICS])
            name = SHORT[x]
            if rank_i == 1:
                name = f"**{name}**"
            add(f"| {rank_i} | {name} | {TYPE[x]} | "
                f"{f4(val(data, x, ds, 'mae'))} | "
                f"{f4(val(data, x, ds, 'rmse'))} | "
                f"{praw(val(data, x, ds, 'mape'))} | "
                f"{praw(val(data, x, ds, 'p95_ape'))} | "
                f"{praw(val(data, x, ds, 'er5_pct'))} | "
                f"{f2(comp)} | "
                f"{int(float(data[(x, ds)]['params'])):,} | "
                f"{float(data[(x, ds)]['latency_ms']):.3f} |")
        add("")

    # ---------- 2. 模型泛化性 / 鲁棒性 / 稳定性 ----------
    add("## 2. 模型泛化性、鲁棒性与跨数据集稳定性")
    add("")

    # 2.1 泛化性
    add("### 2.1 泛化性（Generalization）")
    add("")
    add("#### 2.1.1 五项测试指标的平均排名（越小越好）")
    add("")
    add("| 模型 | MAE | RMSE | MAPE | P95-APE | ER5 | 五指标平均排名 | MAE平均排名 | MAE第1次数 | MAE前三次数 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for x in gen_order:
        add(f"| {SHORT[x]} | {f2(mean(mr['mae'][x]))} | "
            f"{f2(mean(mr['rmse'][x]))} | {f2(mean(mr['mape'][x]))} | "
            f"{f2(mean(mr['p95_ape'][x]))} | {f2(mean(mr['er5_pct'][x]))} | "
            f"{f2(avg_rank[x])} | {f2(mean(mr['mae'][x]))} | "
            f"{wins[x]} | {top3[x]} |")
    add("")
    add("> 每格为 12 个数据集上的平均排名（1=最好）。"
        "“五指标平均排名”综合 MAE/RMSE/MAPE/P95-APE/ER5，用于衡量跨数据集"
        "泛化水平；最后两列只统计 MAE。")
    add("")

    add("#### 2.1.2 时间段泛化（仅正常点 val→test MAE 比值，辅助口径）")
    add("")
    add("| 模型 | 比值中位数 | 最小 | 最大 | 最大所在数据集 |")
    add("|---|---:|---:|---:|---|")
    for x in sorted(MAIN, key=lambda m: (drift_med[m], m)):
        rs = drift[x]
        mx = max(rs.values())
        mx_ds = max(rs, key=lambda d: rs[d])
        add(f"| {SHORT[x]} | {drift_med[x]:.2f} | "
            f"{min(rs.values()):.2f} | {mx:.2f} | `{mx_ds}` |")
    add("")
    add("> 比值 = 测试段正常点 MAE / 验证段正常点 MAE，衡量同一数据集内"
        "验证段→测试段的时间漂移放大倍数；越小说明时间段泛化越稳定。"
        "该比值主要由数据集工况差异决定，模型间差异较小，只作辅助参考。")
    add("")

    # 2.2 鲁棒性
    add("### 2.2 鲁棒性（Robustness）")
    add("")
    add("#### 2.2.1 扰动后 MAE 的跨数据集平均排名（主口径）")
    add("")
    add("| 模型 | 干净 | 噪声1% | 噪声5% | 缺失5% | 缺失10% | 鲁棒性平均排名 | 平均相对退化 | 退化std | 最差数据集（退化） |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for x in rob_order:
        cells = [f2(mean([cond_rank[key][ds][x] for ds in DATASETS]))
                 for key, _ in CONDS]
        wd = deg_worst_ds[x]
        add(f"| {SHORT[x]} | " + " | ".join(cells)
            + f" | {f2(rob_rank[x])} | {pct(deg_mean[x])} | "
            f"{pct(deg_std[x])} | `{wd}` ({pct(deg_ds[x][wd], sign=True)}) |")
    add("")
    add("> 每个数据集内按扰动后 MAE 对 26 个模型排名，再对 12 个数据集平均"
        "（1=最好）；“鲁棒性平均排名”为干净+四种扰动共五列的平均。"
        "该口径避免“本身误差大所以相对退化小”的假象，是跨架构鲁棒性的主口径；"
        "“平均相对退化”为辅助口径。注意 `mianyang` 的输入标准化后幅度较小、"
        "σ=0.05/缺失扰动的相对退化远大于其它数据集，会显著拉高平均相对退化，"
        "但排名口径是在数据集内部比较，不受该量级差异影响。")
    add("")

    add("#### 2.2.2 各扰动条件下的平均相对退化（辅助口径）")
    add("")
    add("| 模型 | 噪声1% | 噪声5% | 缺失5% | 缺失10% | 四条件平均 |")
    add("|---|---:|---:|---:|---:|---:|")
    for x in sorted(MAIN, key=lambda m: (deg_mean[m], m)):
        add(f"| {SHORT[x]} | "
            + " | ".join(pct(cond_rel[key][x]) for key, _ in PERTURB)
            + f" | {pct(deg_mean[x])} |")
    add("")
    add("> 退化 = `(扰动后 MAE − 干净 MAE) / 干净 MAE`，12 个数据集平均。"
        "负值表示扰动后 MAE 反而下降；退化越小不代表模型越鲁棒——"
        "本身误差高的模型相对退化可以很小但绝对误差仍很大，"
        "因此结论以 2.2.1 排名为准。")
    add("")

    # 2.3 跨数据集稳定性
    add("### 2.3 跨数据集稳定性（Cross-dataset Stability）")
    add("")
    add("#### 2.3.1 各指标跨数据集的平均排名 ± 排名std")
    add("")
    add("| 模型 | MAE | RMSE | MAPE | P95-APE | ER5 | 五指标平均排名 | 平均排名std |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    for x in gen_order:
        cells = []
        for key, _ in METRICS:
            a = mr[key][x]
            cells.append(f"{mean(a):.2f}±{pstd(a):.2f}")
        add(f"| {SHORT[x]} | " + " | ".join(cells)
            + f" | {f2(avg_rank[x])} | {f2(rank_std[x])} |")
    add("")
    add("> 每格为“12 个数据集平均排名 ± 排名std”。平均排名反映水平，"
        "排名std 反映跨数据集波动；排名std 小也可能是“稳定地差”，"
        "需与平均排名一起看。")
    add("")

    add("#### 2.3.2 跨数据集稳定性汇总")
    add("")
    add("| 稳定性名次 | 模型 | 五指标平均排名 | 平均排名std | MAE最差名次 | 最差数据集 | MAE第1次数 | MAE前三次数 | 平均CV |")
    add("|---:|---|---:|---:|---:|---|---:|---:|---:|")
    for x in stab_order:
        add(f"| {stab_pos[x]} | {SHORT[x]} | {f2(avg_rank[x])} | "
            f"{f2(rank_std[x])} | {worst_rank[x]:.0f} | `{worst_ds[x]}` | "
            f"{wins[x]} | {top3[x]} | {pct(cvs[x], nd=1)} |")
    add("")
    add("> 稳定性名次按“平均排名std”升序（越小越稳定）。"
        "MAE最差名次/最差数据集给出最坏情况表现；平均CV 为五项指标"
        "跨数据集 std/mean 的均值，受数据集量纲/难度影响，只作辅助。")
    add("")

    # 2.4 综合
    add("### 2.4 泛化性—鲁棒性—稳定性综合对比")
    add("")
    add("| 综合名次 | 模型 | 泛化名次 | 鲁棒性名次 | 稳定性名次 | 三项均名 | 类型 |")
    add("|---:|---|---:|---:|---:|---:|---|")
    for x in overall_order:
        add(f"| {overall_pos[x]} | {SHORT[x]} | {gen_pos[x]} | "
            f"{rob_pos[x]} | {stab_pos[x]} | {f2(overall[x])} | {TYPE[x]} |")
    add("")
    add("> 泛化名次按 2.1 五指标平均排名排序；鲁棒性名次按 2.2.1 鲁棒性"
        "平均排名排序；稳定性名次按 2.3 平均排名std 排序；"
        "综合名次为三者名次的均值（越小越均衡）。")
    add("")

    # 2.5 自动结论
    add("### 2.5 主要结论")
    add("")
    b_gen = gen_order[0]
    b_rob = rob_order[0]
    b_stab = stab_order[0]
    b_all = overall_order[0]
    # 兼顾水平与波动的模型（泛化前 10 中排名std 最小）
    comp_pool = [m for m in MAIN if gen_pos[m] <= 10]
    b_bal = min(comp_pool, key=lambda m: (rank_std[m], m))
    best_ref = min(REFS, key=lambda m: (avg_rank[m], m))
    add(f"1. **每个数据集最优模型**：12 个数据集的第一名分散在 "
        + "、".join(f"`{SHORT[m]}`（{n} 次）"
                    for m, n in win_count.most_common())
        + "；单数据集第一名不能代表跨数据集稳定性。")
    add(f"2. **泛化性最好**：`{SHORT[b_gen]}`，五指标平均排名 "
        f"{avg_rank[b_gen]:.2f}，MAE 平均排名 {mean(mr['mae'][b_gen]):.2f}，"
        f"在 {wins[b_gen]} 个数据集上 MAE 第一、{top3[b_gen]} 个数据集进入前三。"
        f"最好的参考架构是 `{SHORT[best_ref]}`（{avg_rank[best_ref]:.2f}）。")
    add(f"3. **鲁棒性最好（主口径）**：`{SHORT[b_rob]}`，扰动后 MAE 平均排名 "
        f"{rob_rank[b_rob]:.2f}，平均相对退化 {pct(deg_mean[b_rob])}；"
        f"平均相对退化最低的是 `{SHORT[min(MAIN, key=lambda m: deg_mean[m])]}`"
        f"（{pct(min(deg_mean.values()))}，只能作辅助解读）。")
    add(f"4. **跨数据集最稳定**：`{SHORT[b_stab]}`，平均排名std "
        f"{rank_std[b_stab]:.2f}（五指标平均排名 {avg_rank[b_stab]:.2f}）；"
        f"在泛化前 10 名中波动最小的是 `{SHORT[b_bal]}`"
        f"（平均排名 {avg_rank[b_bal]:.2f} ± {rank_std[b_bal]:.2f}）。")
    add(f"5. **三项综合最均衡**：`{SHORT[b_all]}`（泛化第 {gen_pos[b_all]}、"
        f"鲁棒性第 {rob_pos[b_all]}、稳定性第 {stab_pos[b_all]}，"
        f"三项均名 {overall[b_all]:.2f}）。")
    all_conds = {}
    for key, _ in PERTURB:
        all_conds[key] = mean([(val(data, m, ds, key) - val(data, m, ds, "mae"))
                               / val(data, m, ds, "mae")
                               for m in MAIN for ds in DATASETS])
    add("6. **扰动类型差异**：全体 26×12 组合上，缺失 10% 的平均退化 "
        f"（{pct(all_conds['mae_missing_0.10'])}）明显大于噪声 5% "
        f"（{pct(all_conds['mae_noise_0.05'])}）；"
        "缺失 5%/10% 比噪声扰动更难恢复（平均值受 `mianyang` 相对退化极值影响，"
        "跨模型比较仍以 2.2.1 的逐数据集排名为准）。")
    add("7. **注意**：以上为单 seed（42）结果；模型间排名差距较小时"
        "（如第 5–10 名）不宜过度解读，论文中建议补充多种子均值±标准差。")
    add("")

    OUT.write_text("\n".join(L), encoding="utf-8")
    print(f"[report] wrote {OUT} ({len(L)} lines)")


if __name__ == "__main__":
    main()
