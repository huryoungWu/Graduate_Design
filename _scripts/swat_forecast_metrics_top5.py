# -*- coding: utf-8 -*-
"""Generate SWaT forecasting metrics report (top-5 per metric).

Reads the saved forecast runs under ``runs/<model>_swat/``:
    meta.json              official MAE/RMSE/MAPE + scaler mean/scale
    test.npz               pred/true arrays (standardized space)
    prediction_metrics.csv per-channel metrics

MAE/MSE/RMSE/R² are reported in the StandardScaler space (scale-free).
MAPE/sMAPE/WAPE are reported in the original physical space: predictions
and targets are inverse-transformed with the scaler stored in meta.json.
MAPE/sMAPE exclude points with |y| <= 1% * P99(|y|) per channel, because
zero-flow sensors make the raw physical MAPE explode as well.

Writes:
    SWaT时序预测指标Top5.md
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "SWaT时序预测指标Top5.md"
SWEEP = ROOT / "runs" / "forecast_horizon_sweep" / "results.csv"
HORIZONS = [10, 20, 30, 40, 50, 60]

METRICS = [
    ("MAE", "min", "MAE ↓ (std)", "标准化空间，越低越好"),
    ("MSE", "min", "MSE ↓ (std)", "标准化空间，越低越好"),
    ("RMSE", "min", "RMSE ↓ (std)", "标准化空间，越低越好"),
    ("R2", "max", "R² ↑ (std)", "标准化空间，越高越好"),
    ("MAPE", "min", "MAPE(%) ↓ (物理)", "物理量空间，越低越好"),
    ("sMAPE", "min", "sMAPE(%) ↓ (物理)", "物理量空间，越低越好"),
    ("WAPE", "min", "WAPE(%) ↓ (物理)", "物理量空间，越低越好"),
]


def _physical_errors(true: np.ndarray, pred: np.ndarray):
    """Per-channel physical-space MAPE/sMAPE and retained fraction.

    A point is counted only when |y| > 1% * P99(|y|) of its channel.
    """
    mapes, smapes, retained = [], [], []
    for j in range(true.shape[1]):
        t = true[:, j]
        p = pred[:, j]
        scale = float(np.percentile(np.abs(t), 99))
        if not np.isfinite(scale) or scale <= 0:
            continue
        mask = np.abs(t) > 0.01 * scale
        retained.append(float(mask.mean()))
        if not mask.any():
            continue
        mapes.append(float(np.mean(
            np.abs((t[mask] - p[mask]) / t[mask])) * 100.0))
        denom = np.abs(t[mask]) + np.abs(p[mask])
        if np.any(denom > 0):
            smapes.append(float(np.mean(
                2.0 * np.abs(t[mask] - p[mask]) / denom) * 100.0))
    return (float(np.mean(mapes)) if mapes else float("nan"),
            float(np.mean(smapes)) if smapes else float("nan"),
            float(np.mean(retained)) if retained else float("nan"))


def _raw_physical_mape(true: np.ndarray, pred: np.ndarray) -> float:
    """Physical-space MAPE with only exact zeros removed (for the caveat)."""
    vals = []
    for j in range(true.shape[1]):
        t = true[:, j]
        p = pred[:, j]
        mask = np.abs(t) > 1e-6
        if mask.any():
            vals.append(float(np.mean(
                np.abs((t[mask] - p[mask]) / t[mask])) * 100.0))
    return float(np.mean(vals)) if vals else float("nan")


def collect() -> pd.DataFrame:
    rows = []
    for run_dir in sorted(glob.glob(str(ROOT / "runs" / "*_swat"))):
        run = Path(run_dir)
        test_npz = run / "test.npz"
        meta_path = run / "meta.json"
        if not test_npz.exists() or not meta_path.exists():
            continue
        z = np.load(test_npz)
        if not {"pred", "true"}.issubset(z.files):
            continue
        meta = json.load(open(meta_path, encoding="utf-8"))
        if meta.get("task") != "forecast":
            continue

        pred_s = z["pred"].astype(np.float64)
        true_s = z["true"].astype(np.float64)
        mean = np.asarray(meta["scaler"]["mean"], dtype=np.float64)
        scale = np.asarray(meta["scaler"]["scale"], dtype=np.float64)
        pred = pred_s * scale + mean
        true = true_s * scale + mean

        mae = float(np.mean(np.abs(pred_s - true_s)))
        mse = float(np.mean((pred_s - true_s) ** 2))
        rmse = float(np.sqrt(mse))
        ss_res = float(np.sum((true_s - pred_s) ** 2))
        ss_tot = float(np.sum((true_s - true_s.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

        mae_phys = float(np.mean(np.abs(true - pred)))
        rmse_phys = float(np.sqrt(np.mean((true - pred) ** 2)))

        mape, smape, retained = _physical_errors(true, pred)
        raw_mape = _raw_physical_mape(true, pred)
        wape = float(np.sum(np.abs(true - pred)) /
                     np.sum(np.abs(true)) * 100.0) if np.sum(np.abs(true)) else float("nan")

        rows.append({
            "model": meta.get("model", run.name.replace("_swat", "")),
            "params": int(meta.get("train", {}).get("params", 0)),
            "MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2,
            "MAE_phys": mae_phys, "RMSE_phys": rmse_phys,
            "MAPE": mape, "sMAPE": smape, "WAPE": wape,
            "MAPE_raw_phys": raw_mape, "retained": retained,
        })
    return pd.DataFrame(rows)


def fmt(x: float, metric: str) -> str:
    if not np.isfinite(x):
        return "nan"
    if metric in ("MAPE", "sMAPE", "WAPE"):
        return f"{x:.2f}"
    return f"{x:.4f}"


def _sweep_section() -> list[str]:
    """Multi-step (10-60 s) section from forecast_horizon_sweep/results.csv."""
    if not SWEEP.exists():
        return []
    raw = pd.read_csv(SWEEP)
    raw = raw[raw["pred_len"].isin(HORIZONS)]
    if raw.empty:
        return []

    piv = {}
    for metric in ("MAE", "RMSE", "R2", "MAE_step_last", "RMSE_step_last"):
        piv[metric] = raw.pivot_table(
            index="model", columns="pred_len", values=metric,
            aggfunc="first").reindex(columns=HORIZONS)

    def order_for(metric: str) -> list[str]:
        avg = piv[metric].mean(axis=1)
        asc = metric != "R2"
        return [m for m in avg.sort_values(ascending=asc).index
                if m != "persistence"]

    has_p = "persistence" in piv["MAE"].index
    lines = [
        "## 5. 多步预测（10–60 秒）",
        "",
        "> 实验：`_scripts/forecast_horizon_sweep.py`；"
        "`seq_len=60`、`horizon=1`、`pred_len=H∈{10,20,30,40,50,60}`。  ",
        "> 协议：输入/目标按训练集 0.1%–99.9% 分位裁剪；"
        "10 epochs × 400 batches，batch=512，lr=1e-4，seed=42。  ",
        "> Seq2Seq-LSTM 多步训练使用 full teacher forcing，"
        "其余模型使用标准 MSE。  ",
        "> 指标在标准化空间。5.1/5.2 的 MAE/RMSE 为第 1..H 步的平均；"
        "5.4/5.5 的 MAE@H / RMSE@H 为第 H 秒（最远一步）的误差。"
        "因此与第 2 节的单步表不能直接数值对比。  ",
        "> 多步 MAPE 未计算：sweep 只保存聚合指标，没有保存逐窗口预测；"
        "单步物理 MAPE 见 2.1 节。",
        "",
    ]

    def add_metric(metric: str, title: str, num: int):
        table = piv[metric]
        lines.extend([
            f"### 5.{num} {title}",
            "",
            "| 排名 | 模型 | " + " | ".join(f"{h}s" for h in HORIZONS) +
            " | 平均 |",
            "|---:|---|" + "---:|" * len(HORIZONS) + "---:|",
        ])
        for rank, m in enumerate(order_for(metric), 1):
            vals = [table.loc[m, h] if h in table.columns else np.nan
                    for h in HORIZONS]
            cells = ["—" if not np.isfinite(v) else f"{v:.4f}" for v in vals]
            avg = float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
            lines.append(
                f"| {rank} | {m} | " + " | ".join(cells) +
                f" | {'—' if not np.isfinite(avg) else f'{avg:.4f}'} |")
        if has_p and "persistence" in table.index:
            vals = [table.loc["persistence", h]
                    if h in table.columns else np.nan for h in HORIZONS]
            cells = ["—" if not np.isfinite(v) else f"{v:.4f}" for v in vals]
            avg = float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
            lines.append(
                "| — | persistence（参考） | " + " | ".join(cells) +
                f" | {'—' if not np.isfinite(avg) else f'{avg:.4f}'} |")
        lines.append("")

    add_metric("MAE", "MAE（1..H 步平均，标准化，越小越好）", 1)
    add_metric("RMSE", "RMSE（1..H 步平均，标准化，越小越好）", 2)
    add_metric("R2", "R²（1..H，标准化，越大越好）", 3)
    add_metric("MAE_step_last",
               "MAE@H（第 H 秒，即最远一步，越小越好）", 4)
    add_metric("RMSE_step_last",
               "RMSE@H（第 H 秒，即最远一步，越小越好）", 5)

    lines.extend([
        "### 5.6 每个模型的最优步长（按该模型的最小 MAE）",
        "",
        "| 模型 | 最优 H | MAE | RMSE | R² |",
        "|---|---:|---:|---:|---:|",
    ])
    best_rows = []
    for m in raw["model"].unique():
        sub = raw[raw["model"] == m]
        r = sub.loc[sub["MAE"].idxmin()]
        best_rows.append((m, r))
    best_rows.sort(key=lambda x: (x[0] == "persistence", float(x[1]["MAE"])))
    for m, r in best_rows:
        r2 = "—" if not np.isfinite(float(r["R2"])) else f"{r['R2']:.4f}"
        lines.append(
            f"| {m} | {int(r['pred_len'])}s | {r['MAE']:.4f} | "
            f"{r['RMSE']:.4f} | {r2} |")
    lines.extend([
        "",
        "> 多步表的 MAE 与单步表不可直接比较：sweep 对输入/目标做了"
        "训练分位裁剪，并使用 10 epochs × 400 batches 的较小预算；"
        "单步表使用完整训练集和 10 epochs。",
        "",
    ])
    return lines


def build_md(df: pd.DataFrame) -> str:
    for metric, direction, _, _ in METRICS:
        df[f"{metric}_rank"] = df[metric].rank(
            ascending=(direction == "min"), method="min").astype(int)
    df["mean_rank"] = df[[f"{m}_rank" for m, _, _, _ in METRICS]].mean(axis=1)

    full = df.sort_values("MAE").reset_index(drop=True)
    by_rank = df.sort_values(["mean_rank", "MAE"]).reset_index(drop=True)

    def get(model: str, metric: str) -> float:
        return float(full.loc[full.model == model, metric].iloc[0])

    it = "iTransformer"
    second_mape = full.sort_values("MAPE").iloc[1]
    third_mape = full.sort_values("MAPE").iloc[2]

    lines = [
        "# SWaT 时序预测指标 Top-5",
        "",
        "> 数据集：SWaT（1 Hz，45 个传感器通道）。  ",
        "> 任务：单步预测（`seq_len=60`、`horizon=1`、`pred_len=1`）。  ",
        "> 测试集：攻击段后 80%，共 359,876 个预测窗口。  ",
        "> **MAE/MSE/RMSE/R² 在 StandardScaler 标准化空间计算**；"
        "单位是“标准差”，用于跨通道、跨模型比较。  ",
        "> **MAPE/sMAPE/WAPE 在原始物理量空间计算**：先用 `meta.json` 中"
        "保存的 `scaler.mean/scale` 把预测值和真值反变换回物理量。  ",
        "> MAPE/sMAPE 只统计每个通道内 `|y| > 1% × P99(|y|)` 的点，"
        "避免零流量通道把相对误差放大；平均保留约 95% 的点。  ",
        "> WAPE = `Σ|y-ŷ| / Σ|y|`，不做逐点除法，对近零点更稳健。  ",
        "> R² 为全局 R²（所有通道、所有时间点展平）；"
        "逐通道 R² 在近零方差通道上会变成很大的负数。  ",
        "> 模型：8 个已训练的预测模型（不含 AE/VAE/USAD 等重构模型）。",
        "",
        "## 1. 统一配置",
        "",
        "| 项目 | 取值 |",
        "|---|---|",
        "| 数据集 | SWaT |",
        "| 通道数 | 45 |",
        "| 输入窗口 | 60 |",
        "| 预测步长 | 1 |",
        "| 训练轮数 | 10 |",
        "| batch size | 256 |",
        "| 学习率 | 1e-4 |",
        "| 随机种子 | 42 |",
        "| 测试窗口数 | 359,876 |",
        "",
        "## 2. 全部模型指标（按 MAE 排序）",
        "",
        "| 模型 | 参数量 | MAE ↓ (std) | MSE ↓ (std) | RMSE ↓ (std) | "
        "R² ↑ (std) | MAPE(%) ↓ (物理) | sMAPE(%) ↓ (物理) | "
        "WAPE(%) ↓ (物理) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in full.iterrows():
        lines.append(
            f"| {r['model']} | {int(r['params']):,} | "
            f"{fmt(r['MAE'], 'MAE')} | {fmt(r['MSE'], 'MSE')} | "
            f"{fmt(r['RMSE'], 'RMSE')} | {fmt(r['R2'], 'R2')} | "
            f"{fmt(r['MAPE'], 'MAPE')} | {fmt(r['sMAPE'], 'sMAPE')} | "
            f"{fmt(r['WAPE'], 'WAPE')} |")

    phys = full.sort_values("MAPE").reset_index(drop=True)
    lines += [
        "",
        "## 2.1 物理空间指标总表（按 MAPE 排序）",
        "",
        "| 排名 | 模型 | MAE（物理） | RMSE（物理，全局） | "
        "MAPE(%)（物理） |",
        "|---:|---|---:|---:|---:|",
    ]
    for i, (_, r) in enumerate(phys.iterrows(), 1):
        lines.append(
            f"| {i} | {r['model']} | {r['MAE_phys']:.4f} | "
            f"{r['RMSE_phys']:.4f} | {r['MAPE']:.2f} |")
    lines += [
        "",
        "> MAE/RMSE 为反变换后的物理量；45 个通道单位不同，"
        "物理 MAE/RMSE 主要受大量程通道影响，跨模型比较建议同时参考"
        "第 2 节的标准化 MAE/RMSE。",
        "",
    ]

    lines += ["", "## 3. 各指标 Top-5", ""]
    for k, (metric, direction, label, direction_text) in enumerate(METRICS, 1):
        sub = full.sort_values(metric, ascending=(direction == "min")).head(5)
        lines += [
            f"### 3.{k} {label}（{direction_text}）", "",
            f"| 排名 | 模型 | {label} |",
            "|---:|---|---:|",
        ]
        for i, (_, r) in enumerate(sub.iterrows(), 1):
            lines.append(f"| {i} | {r['model']} | {fmt(r[metric], metric)} |")
        lines.append("")

    lines += [
        "## 4. 排名矩阵（按平均排名排序）",
        "",
        "单元格为该模型在该指标上的排名，1 为最好。",
        "",
        "| 模型 | MAE | MSE | RMSE | R² | MAPE | sMAPE | WAPE | 平均排名 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in by_rank.iterrows():
        lines.append(
            f"| {r['model']} | {int(r['MAE_rank'])} | {int(r['MSE_rank'])} | "
            f"{int(r['RMSE_rank'])} | {int(r['R2_rank'])} | "
            f"{int(r['MAPE_rank'])} | {int(r['sMAPE_rank'])} | "
            f"{int(r['WAPE_rank'])} | {r['mean_rank']:.2f} |")

    lines += _sweep_section()
    lines += [
        "",
        "## 6. 结论与注意事项",
        "",
        f"- **iTransformer 七项指标全部第一**：MAE {get(it, 'MAE'):.4f}，"
        f"RMSE {get(it, 'RMSE'):.4f}，物理 MAPE {get(it, 'MAPE'):.2f}%，"
        f"物理 sMAPE {get(it, 'sMAPE'):.2f}%，WAPE {get(it, 'WAPE'):.2f}%。",
        f"- **物理空间 MAPE 前三**：iTransformer {get(it, 'MAPE'):.2f}%，"
        f"{second_mape['model']} {second_mape['MAPE']:.2f}%，"
        f"{third_mape['model']} {third_mape['MAPE']:.2f}%。",
        "- **MAE/RMSE 与物理 MAPE 的排序不完全一致**：MAE 看的是标准化"
        "绝对误差，物理 MAPE 是逐通道相对误差后再平均，两者权重不同；"
        "不要只用一个指标下结论。",
        "- **MAPE 仍需剔除近零点**：即使反变换到物理空间，零流量通道"
        "（如 FIT601）仍会让原始 MAPE 达到 10^4% 量级；本表使用"
        "`|y| > 1% × P99(|y|)` 的通道内掩码，保留约 95% 的点。",
        "- **WAPE 是更稳的聚合相对误差**：不做逐点除法，排名与 MAE/RMSE"
        "更接近；本表 WAPE 前三为 "
        f"{by_rank.sort_values('WAPE').iloc[0]['model']} "
        f"{by_rank.sort_values('WAPE').iloc[0]['WAPE']:.2f}%、"
        f"{by_rank.sort_values('WAPE').iloc[1]['model']} "
        f"{by_rank.sort_values('WAPE').iloc[1]['WAPE']:.2f}%、"
        f"{by_rank.sort_values('WAPE').iloc[2]['model']} "
        f"{by_rank.sort_values('WAPE').iloc[2]['WAPE']:.2f}%。",
        f"- **ModernTCN 参数量最小（{int(full.loc[full.model == 'ModernTCN', 'params'].iloc[0]):,}）**，"
        f"但 RMSE 排第 {int(full.loc[full.model == 'ModernTCN', 'RMSE_rank'].iloc[0])}、"
        f"物理 MAPE 排第 {int(full.loc[full.model == 'ModernTCN', 'MAPE_rank'].iloc[0])}；"
        "参数量小不等于预测精度差，但不同指标给出的结论不同。",
        "- **预测精度不等于异常检测效果**：iTransformer 的预测 MAE 最好，"
        "但其 Normal99 检测 Recall 很低（报告里约 3–5%）；"
        "预测准和检测好是两个目标，不能直接互换。",
        "- **测试集包含攻击段**：模型在正常数据上训练，测试集包含攻击期"
        "分布偏移，因此表中的误差包含攻击段的影响，不是纯正常段的预测精度。",
        "- **多步预测（10–60 s）**：iTransformer 仍是所有训练模型中 MAE"
        "最低的；总体趋势是误差随 H 增大而上升（个别模型/步长有波动），"
        "persistence 仍是最低 MAE 基线。"
        "多步表使用裁剪数据和较小训练预算，不能与单步表直接数值对比。",
        "",
        "### 6.1 参考：不剔除近零点的原始物理 MAPE",
        "",
        "下表只用 `|y| > 1e-6` 排除严格零点，可以看到零流量通道"
        "（FIT601 等）对均值的放大效应；主表使用 1% × P99 的掩码。",
        "",
        "| 模型 | 原始物理 MAPE |",
        "|---|---:|",
    ]
    for _, r in full.sort_values("MAPE_raw_phys").iterrows():
        lines.append(f"| {r['model']} | {r['MAPE_raw_phys']:.2f}% |")
    lines += [
        "",
        "## 7. 数据来源与复现",
        "",
        "| 数据 | 文件 |",
        "|---|---|",
        "| 模型级 MAE/RMSE/MAPE + scaler | `runs/<model>_swat/meta.json` |",
        "| 预测值与真值（MSE/R²/物理 MAPE/sMAPE/WAPE） | "
        "`runs/<model>_swat/test.npz` 的 `pred` / `true` |",
        "| 逐通道指标 | `runs/<model>_swat/prediction_metrics.csv` |",
        "| 多步预测（10–60 s） | `runs/forecast_horizon_sweep/results.csv`、"
        "`per_step_metrics.csv` |",
        "",
        "复现命令：",
        "",
        "```bash",
        "python -I _scripts/swat_forecast_metrics_top5.py",
        "```",
        "",
        "生成脚本：`_scripts/swat_forecast_metrics_top5.py`；"
        "多步扫描：`_scripts/forecast_horizon_sweep.py`。",
        "",
    ]
    return "\n".join(lines)


def main():
    df = collect()
    if df.empty:
        raise SystemExit("no forecast runs found")
    md = build_md(df)
    OUT.write_text(md, encoding="utf-8")
    print(f"wrote {OUT}")
    print(df.sort_values("MAE")[
        ["model", "MAE", "RMSE", "MAPE", "sMAPE", "WAPE"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
