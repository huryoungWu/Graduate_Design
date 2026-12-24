# -*- coding: utf-8 -*-
"""汇总多步预测（H=10,20,...,60）性能指标并生成报告。

读取 forecasting/direct/<model>/<dataset>/metrics.json（H=1）与
forecasting/direct/<model>/<dataset>/H<H>/metrics.json（H>1）。
（兼容旧的 forecasting/<model>/<dataset>/... 路径）只使用标准库。

输出：
    forecasting/HORIZON_SWEEP.csv     全部 model×dataset×H 指标长表
    forecasting/HORIZON_SWEEP_REPORT.md

用法：
    python -I forecasting/horizon_report.py
    python -I forecasting/horizon_report.py --models m1 m2 --datasets ds1 ds2
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent

DATASETS = [
    "psm", "sml_machine-1-1", "sml_machine-1-2", "sml_machine-2-1",
    "batadal", "leakdb_hanoi500", "leakdb_hanoi1000", "leakdb_net1",
    "swat", "wadi", "wuhan", "mianyang",
]
SHORT_DS = {
    "psm": "psm", "sml_machine-1-1": "sml-1-1",
    "sml_machine-1-2": "sml-1-2", "sml_machine-2-1": "sml-2-1",
    "batadal": "batadal", "leakdb_hanoi500": "hanoi500",
    "leakdb_hanoi1000": "hanoi1000", "leakdb_net1": "net1",
    "swat": "swat", "wadi": "wadi", "wuhan": "wuhan", "mianyang": "mianyang",
}
UNLABELED = {"wuhan", "mianyang"}
MAIN_MODELS = [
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
    "itransformer", "graph_wavenet", "transformer", "lstm",
    "seq2seq_lstm", "rnn", "micn", "timesnet", "tcn", "moderntcn",
]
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
METRICS = [("mae", "MAE"), ("rmse", "RMSE"), ("mape", "MAPE"),
           ("p95_ape", "P95-APE"), ("er5_pct", "ER5")]
HORIZONS = [1, 10, 20, 30, 40, 50, 60]


def mean(xs):
    return statistics.fmean(xs)


def pstd(xs):
    return statistics.pstdev(xs)


def rank_map(values: dict[str, float]) -> dict[str, float]:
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


def metrics_path(model, dataset, horizon):
    if horizon == 1:
        rel = Path(model) / dataset / "metrics.json"
    else:
        rel = Path(model) / dataset / f"H{horizon}" / "metrics.json"
    new = HERE / "direct" / rel
    if new.exists():
        return new
    old = HERE / rel
    if old.exists():
        return old
    return new


def load_scope(models, datasets):
    out = {}
    for m in models:
        for ds in datasets:
            for H in HORIZONS:
                p = metrics_path(m, ds, H)
                if not p.exists():
                    continue
                r = json.loads(p.read_text(encoding="utf-8"))
                if r.get("status") != "ok" or int(r.get("horizon", H)) != H:
                    continue
                out[(m, ds, H)] = r
    return out


def discover(args):
    models = list(args.models) if args.models else list(MAIN_MODELS)
    datasets = list(args.datasets) if args.datasets else list(DATASETS)
    # 只保留至少有一个 H>1 结果的模型/数据集
    avail_models = []
    for m in models:
        if any(metrics_path(m, ds, H).exists()
               for ds in datasets for H in HORIZONS if H > 1):
            avail_models.append(m)
    avail_ds = []
    for ds in datasets:
        if any(metrics_path(m, ds, H).exists()
               for m in avail_models for H in HORIZONS if H > 1):
            avail_ds.append(ds)
    return avail_models, avail_ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--out", default=str(HERE / "HORIZON_SWEEP_REPORT.md"))
    args = ap.parse_args()
    models, datasets = discover(args)
    if not models or not datasets:
        raise SystemExit("没有找到任何 H>1 的多步预测结果（metrics.json）")
    data = load_scope(models, datasets)
    # 已完成 H>1 的 horizon 列表
    hs_multi = sorted({H for (_, _, H) in data if H > 1})
    horizons = [H for H in HORIZONS if H == 1 or H in hs_multi]
    # 每个 horizon 实际参与的模型/数据集（可能部分完成）
    def scope_for(H):
        ms = [m for m in models if any((m, ds, H) in data for ds in datasets)]
        ds_ = [d for d in datasets if any((m, d, H) in data for m in ms)]
        return ms, ds_

    # 写 CSV
    csv_rows = []
    for (m, ds, H), r in sorted(data.items(),
                                key=lambda kv: (kv[0][2], kv[0][1], kv[0][0])):
        mt = r["metrics"]["test"]
        vt = r["metrics"].get("val", {})
        cfg = r.get("config", {})
        ev = r.get("eval_windows", {})
        n_eval = ev.get("test")
        if n_eval is None:
            dmeta = r.get("dataset_meta", {})
            n_eval = max(0, int(dmeta.get("n_test", 0))
                         - int(cfg.get("seq_len", 60)) - H + 1)
        csv_rows.append({
            "model": m, "dataset": ds, "horizon": H,
            "mae": mt["mae"], "rmse": mt["rmse"], "mape": mt["mape"],
            "p95_ape": mt["p95_ape"], "er5_pct": mt["er5_pct"],
            "val_mae": vt.get("mae", ""), "val_rmse": vt.get("rmse", ""),
            "params": r["training"]["params"],
            "latency_ms": r["latency"]["median_ms"],
            "train_time_s": r["training"]["train_time_s"],
            "n_features": r.get("dataset_meta", {}).get("n_features", ""),
            "n_eval_test": int(n_eval),
            "eval_max_windows": cfg.get("eval_max_windows", "full"),
        })
    csv_path = HERE / "HORIZON_SWEEP.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    # 预计算排名
    rk_metric = {}   # (H, key, ds) -> {m: rank}
    avg_rank = {}    # (H, m) -> 五指标平均排名
    mae_wins = {}    # (H, m)
    for H in horizons:
        ms, ds_ = scope_for(H)
        for key, _ in METRICS:
            for ds in ds_:
                vals = {m: float(data[(m, ds, H)]["metrics"]["test"][key])
                        for m in ms if (m, ds, H) in data}
                rk_metric[(H, key, ds)] = rank_map(vals)
        for m in ms:
            means = []
            for key, _ in METRICS:
                rr = [rk_metric[(H, key, ds)][m] for ds in ds_
                      if m in rk_metric[(H, key, ds)]]
                means.append(mean(rr))
            avg_rank[(H, m)] = mean(means)
            mae_wins[(H, m)] = sum(
                1 for ds in ds_
                if m in rk_metric[(H, "mae", ds)]
                and rk_metric[(H, "mae", ds)][m] == 1)

    def val(m, ds, H, key):
        return float(data[(m, ds, H)]["metrics"]["test"][key])

    def mean_rank(H, m, key, ds_list):
        return mean([rk_metric[(H, key, ds)][m] for ds in ds_list
                     if m in rk_metric[(H, key, ds)]])

    def rel_growth(m, ds, H):
        base = val(m, ds, 1, "mae")
        return val(m, ds, H, "mae") / base if base > 1e-12 else float("nan")

    L = []
    add = L.append
    add("# 多步时序预测性能汇总（H=1 与 H=10–60）")
    add("")
    add(f"> 数据源：`forecasting/direct/<model>/<dataset>/[H<h>/]metrics.json`。"
        f"覆盖 {len(models)} 个代表模型 × {len(datasets)} 个数据集 × "
        f"预测步长 {hs_multi}；同时列出同一模型/数据集子集的 H=1 结果作为参照。"
        f"长表见 `{csv_path.name}`，H=1 全量 26 模型的排名与稳定性分析见 "
        "`RANKING_AND_STABILITY_REPORT.md`。")
    add("")
    add("## 1. 实验口径")
    add("")
    add("- **模型**：" + "、".join(SHORT[m] for m in models) + "。")
    add("- **数据集**：" + "、".join(f"`{d}`" for d in datasets) + "。")
    add("- **训练**：每个 (模型, 数据集, H) 独立训练；`L=60`，MSE 损失，"
        "Adam `lr=1e-4`，batch 256，10 epoch × 800 batch，`seed=42`，"
        "训练输入按训练段 0.1%/99.9% 裁剪；与 H=1 全量实验协议一致。")
    add("- **评估**：H>1 时 `[N,H,C]` 全量数组在长测试段上会超过内存，"
        "因此在验证/测试段上**等间距抽取最多 5000 个窗口**评估（实际窗口数"
        "见下表；若自然窗口数不超过 5000 则用全量）。H=1 仍为全量窗口。"
        "H>1 只评测干净输入（未做噪声/缺失扰动）。")
    add("- **指标**：预测长度为 H 时模型一次输出 t+1…t+H 共 H 步，"
        "**测试指标对这 H 步全部输出取平均**；反标准化后的物理量纲，"
        "先逐通道再宏平均；MAPE/P95-APE/ER5 只统计 `|y| > 1%·P99(|y|)` 的点，"
        "并排除近常量/稀疏通道。五项指标均为越小越好。")
    add("- **排名**：每个 H、每个数据集内仅在本次参与的代表模型之间按指标升序"
        "排名（1=最好，并列取平均名次），再对数据集取平均；"
        "“五指标平均排名”为 MAE/RMSE/MAPE/P95-APE/ER5 五项平均排名的均值。")
    if any(ds in UNLABELED for ds in datasets):
        add("- `wuhan`/`mianyang` 为无标签真实水厂数据，预测误差指标不受"
            "val/test 标签全 0 影响。")
    missing_ds = [d for d in DATASETS if d not in datasets]
    if missing_ds:
        add("- **代表子集说明**：受本机 GPU 算力限制，本次多步逐 H 独立重训采用"
            f"代表模型子集（{len(models)} 个模型）与代表数据集子集"
            f"（{len(datasets)} 个数据集）；未纳入本报告的数据集："
            + "、".join(f"`{d}`" for d in missing_ds)
            + "（它们仍保留 H=1 全量结果，见 `RANKING_AND_STABILITY_REPORT.md`）。"
            "如需扩展到更多数据集，直接重跑 `run_horizon_sweep.py`"
            "（已完成的 (model,dataset,H) 会自动跳过）并重新生成本报告。")
    add("")

    # 覆盖与评估窗口
    add("### 1.1 数据集与评估窗口")
    add("")
    add("| 数据集 | 通道数 | 训练/验证/测试 | H=1 测试窗口 | H=10..60 评估窗口（每个 split 上限） |")
    add("|---|---:|---:|---:|---:|")
    for ds in datasets:
        # 取任意有结果的记录
        rec = None
        for H in horizons:
            for m in models:
                if (m, ds, H) in data:
                    rec = data[(m, ds, H)]
                    break
            if rec:
                break
        dm = rec["dataset_meta"]
        m_any = next(m for m in models if (m, ds, H) in data)
        n1 = max(0, int(dm["n_test"]) - 60 - 1 + 1)
        rec_multi = None
        for H in horizons:
            if H > 1 and (m_any, ds, H) in data:
                rec_multi = data[(m_any, ds, H)]
                break
        if rec_multi:
            ev = rec_multi.get("eval_windows", {})
            cap = rec_multi.get("config", {}).get("eval_max_windows")
            n_multi = ev.get("test", "—")
            multi_txt = f"{n_multi}（上限 {cap}）"
        else:
            multi_txt = "—"
        add(f"| `{ds}` | {dm['n_features']} | {dm['n_train']:,} / "
            f"{dm['n_val']:,} / {dm['n_test']:,} | {n1:,} | {multi_txt} |")
    add("")
    add("### 1.2 完成度")
    add("")
    add("| 预测步长 H | 模型数 | 数据集数 | 运行数 |")
    add("|---:|---:|---:|---:|")
    for H in horizons:
        ms, ds_ = scope_for(H)
        n_run = sum(1 for m in ms for ds in ds_ if (m, ds, H) in data)
        add(f"| {H} | {len(ms)} | {len(ds_)} | {n_run} |")
    add("")

    # 2. 各 horizon 综合排名
    add("## 2. 各预测步长的模型综合排名")
    add("")
    add("每张表按该 H 的“五指标平均排名”升序排列；指标列为该指标在 "
        f"{len(datasets)} 个数据集上的平均排名（1=最好）。")
    add("")
    for hi, H in enumerate(horizons, 1):
        ms, ds_ = scope_for(H)
        add(f"### 2.{hi} H={H}")
        add("")
        add("| 模型 | MAE | RMSE | MAPE | P95-APE | ER5 | 五指标平均排名 | MAE第1次数 |")
        add("|---|---:|---:|---:|---:|---:|---:|---:|")
        order = sorted(ms, key=lambda m: (avg_rank[(H, m)], m))
        for m in order:
            cells = [f"{mean_rank(H, m, k, ds_):.2f}" for k, _ in METRICS]
            add(f"| {SHORT[m]} | " + " | ".join(cells)
                + f" | {avg_rank[(H, m)]:.2f} | {mae_wins[(H, m)]} |")
        add("")

    # 3. 逐 H MAE 矩阵
    add("## 3. 各预测步长逐数据集 MAE")
    add("")
    add("每张表是一个 H 下各模型在各数据集上的测试 MAE（物理量纲）；"
        "最后一列为 MAE 平均排名。")
    add("")
    for hi, H in enumerate(horizons, 1):
        ms, ds_ = scope_for(H)
        add(f"### 3.{hi} H={H}")
        add("")
        add("| 模型 | " + " | ".join(SHORT_DS[d] for d in ds_)
            + " | MAE平均排名 | 五指标平均排名 |")
        add("|---|" + "|".join(["---:"] * (len(ds_) + 2)) + "|")
        for m in sorted(ms, key=lambda x: (avg_rank[(H, x)], x)):
            cells = []
            for ds in ds_:
                if (m, ds, H) in data:
                    cells.append(f"{val(m, ds, H, 'mae'):.4f}")
                else:
                    cells.append("—")
            mae_ar = mean([rk_metric[(H, "mae", ds)][m] for ds in ds_
                           if m in rk_metric[(H, "mae", ds)]])
            add(f"| {SHORT[m]} | " + " | ".join(cells)
                + f" | {mae_ar:.2f} | {avg_rank[(H, m)]:.2f} |")
        add("")

    # 4. 随 H 变化
    add("## 4. 多步误差随预测步长的变化")
    add("")
    add("### 4.1 各模型的五指标平均排名随 H 变化（越小越好）")
    add("")
    add("| 模型 | " + " | ".join(f"H={H}" for H in horizons)
        + " | H=10..60 平均 |")
    add("|---|" + "|".join(["---:"] * (len(horizons) + 1)) + "|")
    multi_hs = [H for H in horizons if H > 1]

    def multi_mean_rank(m):
        vals = [avg_rank[(H, m)] for H in multi_hs if (H, m) in avg_rank]
        return mean(vals) if vals else 1e9

    for m in sorted(models, key=lambda x: (multi_mean_rank(x), x)):
        cells = []
        vals = []
        for H in horizons:
            if (H, m) in avg_rank:
                cells.append(f"{avg_rank[(H, m)]:.2f}")
                if H > 1:
                    vals.append(avg_rank[(H, m)])
            else:
                cells.append("—")
        row = f"| {SHORT[m]} | " + " | ".join(cells)
        row += f" | {mean(vals):.2f} |" if vals else " | — |"
        add(row)
    add("")
    add("### 4.2 相对 H=1 的 MAE 增幅（各数据集 MAE_H / MAE_1 的平均）")
    add("")
    add("| 模型 | " + " | ".join(f"H={H}" for H in horizons)
        + " |")
    add("|---|" + "|".join(["---:"] * len(horizons)) + "|")
    for m in models:
        cells = []
        for H in horizons:
            ratios = [rel_growth(m, ds, H) for ds in datasets
                      if (m, ds, 1) in data and (m, ds, H) in data]
            cells.append(f"{mean(ratios):.2f}×" if ratios else "—")
        add(f"| {SHORT[m]} | " + " | ".join(cells) + " |")
    add("")
    add("> 每格先对每个数据集计算 `MAE_H / MAE_1`，再对数据集平均。"
        "H=1 恒为 1.00×；数值越大说明误差随步长增长越明显。")
    add("")

    # 5. H=1 与 H=60 最优模型对比
    if 60 in horizons:
        add("## 5. H=1 与 H=60 各数据集最优模型对比")
        add("")
        add("| 数据集 | H=1 最优（MAE） | H=1 MAE | H=60 最优（MAE） | H=60 MAE | "
            "H=1→60 最优模型 MAE 增幅 |")
        add("|---|---|---:|---|---:|---:|")
        for ds in datasets:
            if not all((m, ds, 1) in data for m in models):
                continue
            if not all((m, ds, 60) in data for m in models):
                continue
            b1 = min(models, key=lambda m: (val(m, ds, 1, "mae"), m))
            b60 = min(models, key=lambda m: (val(m, ds, 60, "mae"), m))
            base = val(b60, ds, 1, "mae")
            g = val(b60, ds, 60, "mae") / base \
                if base > 1e-12 else float("nan")
            add(f"| `{ds}` | {SHORT[b1]} | {val(b1, ds, 1, 'mae'):.4f} | "
                f"{SHORT[b60]} | {val(b60, ds, 60, 'mae'):.4f} | "
                f"{g:.2f}× |")
        add("")
        add("> 最后列 = H=60 最优模型在 H=60 的 MAE 除以它自己 H=1 的 MAE，"
            "反映同一模型从单步到 60 步的误差放大倍数。")
        add("")

    # 6. 逐数据集完整指标
    add("## 6. 逐数据集完整指标（测试集）")
    add("")
    add("每张表列出该数据集上各模型在每个 H 下的五项测试指标；"
        "同一模型内部按 H 升序排列。")
    add("")
    for di, ds in enumerate(datasets, 1):
        add(f"### 6.{di} `{ds}`")
        add("")
        add("| 模型 | H | MAE | RMSE | MAPE | P95-APE | ER5 |")
        add("|---|---:|---:|---:|---:|---:|---:|")
        for m in models:
            for H in horizons:
                if (m, ds, H) not in data:
                    continue
                mt = data[(m, ds, H)]["metrics"]["test"]
                add(f"| {SHORT[m]} | {H} | {mt['mae']:.4f} | "
                    f"{mt['rmse']:.4f} | {mt['mape']:.2f}% | "
                    f"{mt['p95_ape']:.2f}% | {mt['er5_pct']:.2f}% |")
        add("")

    # 7. 结论
    add("## 7. 主要结论")
    add("")
    for i, H in enumerate(multi_hs, 1):
        ms, ds_ = scope_for(H)
        order = sorted(ms, key=lambda m: (avg_rank[(H, m)], m))
        b = order[0]
        add(f"{i}. **H={H}**：综合五指标平均排名第 1 为 `{SHORT[b]}`"
            f"（{avg_rank[(H, b)]:.2f}）；按 MAE 排名第 1 为 "
            f"`{SHORT[min(ms, key=lambda m: mean([rk_metric[(H, 'mae', ds)][m] for ds in ds_]))]}`。")
    # 误差增长最大/最小
    if 60 in horizons:
        grows = {}
        for m in models:
            ratios = [rel_growth(m, ds, 60) for ds in datasets
                      if (m, ds, 1) in data and (m, ds, 60) in data]
            if ratios:
                grows[m] = mean(ratios)
        if grows:
            lo_m = min(grows, key=lambda m: grows[m])
            hi_m = max(grows, key=lambda m: grows[m])
            add(f"{len(multi_hs) + 1}. **H=1→60 误差放大**："
                f"`{SHORT[lo_m]}` 平均 MAE 增幅最小（{grows[lo_m]:.2f}×），"
                f"`{SHORT[hi_m]}` 最大（{grows[hi_m]:.2f}×）。")
    add(f"{len(multi_hs) + 2}. **口径提示**：H>1 使用最多 5000 个等间距测试窗口"
        "评估且未做扰动鲁棒性；单 seed（42）结果存在训练噪声。若论文需要"
        "严格的逐 H 全量测试集与多种子置信区间，应补跑完整 26 模型 × 12 数据集"
        " × 6 个 H。")
    add("")

    Path(args.out).write_text("\n".join(L), encoding="utf-8")
    print(f"[horizon-report] wrote {args.out} and {csv_path} "
          f"({len(csv_rows)} rows, models={len(models)}, "
          f"datasets={len(datasets)}, horizons={horizons})")


if __name__ == "__main__":
    main()
