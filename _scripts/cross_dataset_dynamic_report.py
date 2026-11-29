# -*- coding: utf-8 -*-
"""Cross-dataset stability of the SWaT models under dynamic thresholds.

Reads the score caches built by ``cross_dataset_dynamic_scores.py`` and
evaluates, for every dataset x model:

- static Normal99 baseline
- oracle best dynamic scheme (chosen on test F1; upper bound)
- validation-selected dynamic scheme (no test labels; deployable)
- best dynamic scheme with FPR <= 5%

Dynamic windows are relative to the test length (1% / 5% / 20%, minimum 60
points), because the datasets have very different sampling rates and test
lengths.  For SWaT these are close to the original 1 h / 5 h / 20 h windows.

Outputs (runs/cross_dataset_dynamic/):
    CROSS_DATASET_DYNAMIC.csv       long table: dataset x model x scheme
    CROSS_DATASET_SUMMARY.csv       dataset x model static/oracle/val
    CROSS_DATASET_STABILITY.csv     model x protocol stability metrics
    CROSS_DATASET_DYNAMIC.md        report
"""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "_scripts"))

import dynamic_threshold_swat_all_models as sw  # noqa: E402
from cross_dataset_dynamic_scores import (  # noqa: E402
    DATASETS, load_scores, score_path,
)

OUT = ROOT / "runs" / "cross_dataset_dynamic"
OUT_LONG = OUT / "CROSS_DATASET_DYNAMIC.csv"
OUT_SUM = OUT / "CROSS_DATASET_SUMMARY.csv"
OUT_STAB = OUT / "CROSS_DATASET_STABILITY.csv"
OUT_MD = OUT / "CROSS_DATASET_DYNAMIC.md"
MODELS = sw.MODELS


def windows_for(n: int):
    ws = []
    for frac in (0.01, 0.05, 0.20):
        w = max(60, int(round(frac * n)))
        if w not in ws:
            ws.append(w)
    return ws


def thresholds(s, sn, burn, windows):
    """Causal rolling schemes, same as the SWaT study but with given windows."""
    out = {"static_Normal99": np.full_like(s, burn)}
    for W in windows:
        q = 0.99
        tag = f"w{W}"
        base = sw.rolling_base(s, W, q, burn)
        out[f"raw_rolling_{tag}"] = base

        thr_a = base.copy()
        alarm_prev = bool(s[0] > thr_a[0])
        for t in range(1, len(s)):
            if alarm_prev or s[t - 1] > burn:
                thr_a[t] = thr_a[t - 1]
            alarm_prev = bool(s[t] > thr_a[t])
        out[f"A_freeze_{tag}"] = thr_a

        buf = deque(np.asarray(sn[-W:]).tolist(), maxlen=W)
        thr_b = np.full_like(s, burn)
        cur = burn
        for t in range(len(s)):
            if t % 60 == 0:
                cur = float(np.quantile(buf, q))
            thr_b[t] = cur
            if s[t] < 0.5 * cur:
                buf.append(float(s[t]))
        out[f"B_normal_buffer_{tag}"] = thr_b

        out[f"C_clip_{tag}"] = np.clip(base, 0.8 * burn, 2.0 * burn)
        out[f"E_fallback_{tag}"] = np.where(base > 2.0 * burn, burn, base)
    return out


def eval_rows(spec, ds, d):
    y, s, sn = d["yt"], d["st"], d["sn"]
    sv, yv = d["sv"], d["yv"]
    burn = float(np.percentile(sn, 99))
    windows = windows_for(len(s))
    thr_val_f1, _ = sw.select_threshold(sv, yv)
    thr_val_fpr, _ = sw.select_threshold_fpr(sv, yv, 0.01)
    thrs = thresholds(s, sn, burn, windows)
    thrs["static_ValFPR1"] = np.full_like(s, thr_val_fpr)
    thrs["static_ValBestF1"] = np.full_like(s, thr_val_f1)

    rows = []
    for name, thr in thrs.items():
        met = sw.metrics(y, s, s > thr)
        rows.append(dict(
            dataset=ds, model=spec["label"], slug=spec["slug"],
            source=spec["source"], scheme=name,
            kind=("static" if name.startswith("static") else "dynamic"),
            thr_median=float(np.median(thr)),
            **met))
    for W in windows:
        high = sw.rolling_base(s, W, 0.99, burn)
        met = sw.metrics(y, s, sw.hysteresis_alarms(s, high))
        rows.append(dict(
            dataset=ds, model=spec["label"], slug=spec["slug"],
            source=spec["source"], scheme=f"D_hysteresis_w{W}",
            kind="dynamic", thr_median=float(np.median(high)), **met))
    out = pd.DataFrame(rows)
    out["thr_ratio"] = out["thr_median"] / burn
    base = out.loc[out.scheme == "static_Normal99"].iloc[0]
    for col in ("P", "R", "F1", "PA_F1", "FPR", "AUC"):
        out[f"d{col}"] = out[col] - base[col]
    return out, burn, windows


def select_val(d, windows):
    sv, yv, sn = d["sv"], d["yv"], d["sn"]
    burn = float(np.percentile(sn, 99))
    thrs = thresholds(sv, sn, burn, windows)
    best = None
    for name, thr in thrs.items():
        if name.startswith("static"):
            continue
        met = sw.metrics(yv, sv, sv > thr)
        cand = (met["F1"], met["PA_F1"], name)
        if best is None or cand > best:
            best = cand
    for W in windows:
        high = sw.rolling_base(sv, W, 0.99, burn)
        met = sw.metrics(yv, sv, sw.hysteresis_alarms(sv, high))
        cand = (met["F1"], met["PA_F1"], f"D_hysteresis_w{W}")
        if best is None or cand > best:
            best = cand
    return best[2]


def summarize_frame(df):
    base = df[df.scheme == "static_Normal99"].iloc[0]
    dyn = df[df.kind == "dynamic"]
    best = dyn.loc[dyn.F1.idxmax()]
    dep = dyn[dyn.FPR <= 0.05]
    best_dep = dep.loc[dep.F1.idxmax()] if len(dep) else None
    return dict(
        n_test=len(df) and None,  # filled by caller
        static_P=base.P, static_R=base.R, static_F1=base.F1,
        static_PA=base.PA_F1, static_FPR=base.FPR, static_AUC=base.AUC,
        oracle_scheme=best.scheme, oracle_F1=best.F1,
        oracle_P=best.P, oracle_R=best.R, oracle_PA=best.PA_F1,
        oracle_FPR=best.FPR, oracle_AUC=best.AUC,
        oracle_dF1=best.F1 - base.F1,
        oracle_dPA=best.PA_F1 - base.PA_F1,
        dep_scheme=(best_dep.scheme if best_dep is not None else ""),
        dep_F1=(best_dep.F1 if best_dep is not None else np.nan),
        dep_FPR=(best_dep.FPR if best_dep is not None else np.nan),
        dep_dF1=(best_dep.F1 - base.F1 if best_dep is not None else np.nan),
    )


def stability(summary, protocol):
    """Rank models per dataset and aggregate mean/std/worst rank."""
    col = f"{protocol}_F1"
    pcol, rcol = f"{protocol}_P", f"{protocol}_R"
    pacol, aucol = f"{protocol}_PA", f"{protocol}_AUC"
    fprcol = f"{protocol}_FPR"
    s = summary.dropna(subset=[col]).copy()
    s["rank"] = s.groupby("dataset")[col].rank(ascending=False, method="min")
    rows = []
    for slug, g in s.groupby("slug"):
        f = g[col]
        rows.append(dict(
            protocol=protocol, slug=slug, model=g.model.iloc[0],
            n=g.dataset.nunique(),
            mean_F1=f.mean(), median_F1=f.median(), std_F1=f.std(ddof=0),
            min_F1=f.min(), max_F1=f.max(),
            mean_rank=g["rank"].mean(), rank_std=g["rank"].std(ddof=0),
            worst_rank=g["rank"].max(),
            top3=int((g["rank"] <= 3).sum()),
            wins=int((g["rank"] == 1).sum()),
            mean_P=g[pcol].mean(), mean_R=g[rcol].mean(),
            mean_PA=g[pacol].mean(), mean_AUC=g[aucol].mean(),
            mean_FPR=g[fprcol].mean(),
        ))
    return pd.DataFrame(rows)


def _fmt(v, n=4):
    return "nan" if pd.isna(v) else f"{v:.{n}f}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    long_rows, summary_rows = [], []
    for ds in DATASETS:
        for spec in MODELS:
            p = score_path(ds, spec["slug"])
            if not p.exists() and not (ds == "swat"):
                continue
            try:
                d = load_scores(ds, spec["slug"])
            except FileNotFoundError:
                continue
            df, burn, windows = eval_rows(spec, ds, d)
            long_rows.append(df)
            s = summarize_frame(df)
            vs = select_val(d, windows)
            vr = df[(df.scheme == vs) & (df.kind == "dynamic")]
            if not len(vr):
                vr = df[(df.scheme == vs)]
            vr = vr.iloc[0]
            s.update(dict(
                dataset=ds, model=spec["label"], slug=spec["slug"],
                n_test=len(d["st"]), burn=burn,
                windows=";".join(str(w) for w in windows),
                val_scheme=vs, val_F1=vr.F1, val_P=vr.P, val_R=vr.R,
                val_PA=vr.PA_F1, val_FPR=vr.FPR, val_AUC=vr.AUC,
                val_dF1=vr.F1 - s["static_F1"],
                val_dPA=vr.PA_F1 - s["static_PA"],
            ))
            summary_rows.append(s)
            print(f"[eval] {ds:18s} {spec['slug']:18s} "
                  f"static={s['static_F1']:.4f} oracle={s['oracle_F1']:.4f} "
                  f"val={s['val_F1']:.4f}", flush=True)

    if not long_rows:
        raise SystemExit("no score caches")
    long_df = pd.concat(long_rows, ignore_index=True)
    summary = pd.DataFrame(summary_rows)
    long_df.to_csv(OUT_LONG, index=False, encoding="utf-8-sig")
    summary.to_csv(OUT_SUM, index=False, encoding="utf-8-sig")

    # Stability metrics for each protocol (columns are protocol-prefixed).
    stab = pd.concat([stability(summary, "static"),
                      stability(summary, "oracle"),
                      stability(summary, "val")], ignore_index=True)
    stab.to_csv(OUT_STAB, index=False, encoding="utf-8-sig")

    # ---------- Markdown ----------
    lines = [
        "# 跨数据集稳定性：SWaT 表中的 16 个模型",
        "",
        f"- 数据集：{len(DATASETS)} 个 clean 多元数据集（含 WADI）。",
        "- 模型配置固定为 SWaT 表的选择：Transformer H=40、LSTM H=30、"
        "TCN H=60、MICN H=60、ModernTCN H=20、iTransformer H=20；"
        "其余模型沿用各自 benchmark recipe。",
        "- 动态阈值窗口按测试长度取 1% / 5% / 20%（最少 60 点），"
        "以适配不同采样率和测试长度；SWaT 上约等于 1 h / 5 h / 20 h。",
        "- 三个口径：`static` = Normal99；`oracle` = 逐数据集按测试 F1 "
        "挑动态方案（上界）；`val` = 在验证集选方案后测测试集（可部署）。",
        "- 稳定性主指标：各数据集 F1 的均值、标准差、最差 F1，以及模型在"
        "每个数据集内的平均排名 / 排名标准差 / 最差排名。",
        "",
    ]

    # coverage
    cov = summary.pivot_table(index="model", columns="dataset",
                              values="static_F1", aggfunc="count").fillna(0)
    lines += ["## 0. 覆盖矩阵（模型 × 数据集，1=有结果）", "",
              "| model | " + " | ".join(DATASETS) + " | n |",
              "|---|" + "|".join(["---:"] * len(DATASETS)) + "|---:|"]
    for m, r in cov.iterrows():
        lines.append(f"| {m} | " + " | ".join(
            str(int(r.get(ds, 0))) for ds in DATASETS)
            + f" | {int(r.sum())} |")
    lines.append("")

    # primary stability tables
    for proto, title in [("val", "验证集选方案（可部署，主结论）"),
                         ("static", "Normal99 静态基线"),
                         ("oracle", "oracle 动态上界")]:
        sub = stab[stab.protocol == proto].sort_values(
            ["mean_rank", "mean_F1"], ascending=[True, False])
        lines += [f"## {title}：跨数据集稳定性", "",
                  "| rank | model | n | mean F1 | median F1 | std F1 | "
                  "min F1 | mean rank | rank std | worst rank | top-3 | "
                  "wins | mean ΔF1 vs static | 提升数据集数 |",
                  "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for i, (_, r) in enumerate(sub.iterrows(), 1):
            g = summary[summary.slug == r.slug]
            d = g["val_dF1"].mean() if proto == "val" else (
                g["oracle_dF1"].mean() if proto == "oracle" else 0.0)
            nimp = int((g[f"{proto}_dF1" if proto != "static" else "static_dF1"]
                        > 1e-9).sum()) if proto != "static" else 0
            lines.append(
                f"| {i} | {r.model} | {int(r.n)} | {_fmt(r.mean_F1)} | "
                f"{_fmt(r.median_F1)} | {_fmt(r.std_F1)} | {_fmt(r.min_F1)} | "
                f"{r.mean_rank:.2f} | {r.rank_std:.2f} | "
                f"{int(r.worst_rank)} | {int(r.top3)} | {int(r.wins)} | "
                f"{d:+.4f} | {nimp} |")
        lines.append("")

    # conclusions
    val_tab = stab[stab.protocol == "val"].sort_values(
        ["mean_rank", "mean_F1"], ascending=[True, False])
    stat_tab = stab[stab.protocol == "static"].sort_values(
        ["mean_rank", "mean_F1"], ascending=[True, False])
    orc_tab = stab[stab.protocol == "oracle"].sort_values(
        ["mean_rank", "mean_F1"], ascending=[True, False])
    max_n = int(stab.n.max())
    val_full = val_tab[val_tab.n == max_n]
    stat_full = stat_tab[stat_tab.n == max_n]
    orc_full = orc_tab[orc_tab.n == max_n]
    lines += ["## 结论：跨数据集最优", "",
              f"以下结论只使用覆盖 {max_n}/{len(DATASETS)} 个数据集的模型，"
              "避免不同覆盖数造成的平均排名偏差。",
              "",
              f"- **可部署口径（验证集选方案）平均排名第一："
              f"{val_full.iloc[0].model}**（mean rank "
              f"{val_full.iloc[0].mean_rank:.2f}，mean F1 "
              f"{val_full.iloc[0].mean_F1:.4f}，std "
              f"{val_full.iloc[0].std_F1:.4f}）。",
              f"- 静态 Normal99 平均排名第一：{stat_full.iloc[0].model}"
              f"（mean rank {stat_full.iloc[0].mean_rank:.2f}）。",
              f"- oracle 动态平均排名第一：{orc_full.iloc[0].model}"
              f"（mean rank {orc_full.iloc[0].mean_rank:.2f}）。",
              f"- 可部署口径 mean F1 第一："
              f"{val_full.sort_values('mean_F1', ascending=False).iloc[0].model}"
              f"（{val_full.sort_values('mean_F1', ascending=False).iloc[0].mean_F1:.4f}）。",
              f"- 可部署口径最稳定（rank std 最小，且 mean rank 前 50%）：",
              "", ]
    half = val_full[val_full.mean_rank <= val_full.mean_rank.median()]
    stable = half.sort_values("rank_std").iloc[0]
    lines[-1] += f"**{stable.model}**（rank std {stable.rank_std:.2f}）。"
    lines.append("")

    # sensitivity: exclude very short test splits (leakdb_hanoi500 has 301 pts)
    short = summary[summary.n_test >= 500]
    if short.dataset.nunique() >= 3:
        ss = stability(short, "val").sort_values(
            ["mean_rank", "mean_F1"], ascending=[True, False])
        lines += ["", "## 敏感性：排除极短测试集（<500 点）", "",
                  "| rank | model | n | mean rank | mean F1 | std F1 | "
                  "worst rank |", "|---:|---|---:|---:|---:|---:|---:|"]
        for i, (_, r) in enumerate(ss.iterrows(), 1):
            lines.append(f"| {i} | {r.model} | {int(r.n)} | "
                         f"{r.mean_rank:.2f} | {_fmt(r.mean_F1)} | "
                         f"{_fmt(r.std_F1)} | {int(r.worst_rank)} |")
        lines.append("")

    # per-dataset winners and win counts (val protocol)
    lines += ["## 各数据集最优模型（验证集选方案）", "",
              "| dataset | best model | val F1 | static F1 | ΔF1 | "
              "val FPR | val scheme |",
              "|---|---|---:|---:|---:|---:|---|"]
    win_rows = []
    for ds in DATASETS:
        sub = summary[summary.dataset == ds]
        if sub.empty:
            continue
        r = sub.loc[sub.val_F1.idxmax()]
        win_rows.append(r)
        lines.append(
            f"| {ds} | {r.model} | {_fmt(r.val_F1)} | "
            f"{_fmt(r.static_F1)} | {r.val_dF1:+.4f} | "
            f"{_fmt(r.val_FPR)} | {r.val_scheme} |")
    lines.append("")
    if win_rows:
        wc = pd.Series([r.model for r in win_rows]).value_counts()
        lines += ["### 各模型获胜数据集数（val 协议）", "",
                  "| model | datasets won |", "|---|---:|"]
        for m, c in wc.items():
            lines.append(f"| {m} | {int(c)} |")
        lines.append("")

    # per-metric cross-dataset means (val protocol)
    vtab = stab[stab.protocol == "val"]
    lines += ["## 各指标跨数据集均值（验证集选方案）", "",
              "对每个模型先在各数据集上按验证集选方案，再对测试集指标取"
              "跨数据集均值；每张表按该指标从优到劣排序。"]
    for col, title, asc in [("P", "Precision", False),
                            ("R", "Recall", False),
                            ("F1", "F1", False),
                            ("PA", "PA-F1", False),
                            ("AUC", "AUC", False),
                            ("FPR", "FPR（越低越好）", True)]:
        sub = vtab.sort_values(f"mean_{col}", ascending=asc)
        lines += ["", f"### {title}", "",
                  f"| rank | model | mean {col} | mean rank | rank std |",
                  "|---:|---|---:|---:|---:|"]
        for i, (_, r) in enumerate(sub.iterrows(), 1):
            lines.append(
                f"| {i} | {r.model} | {_fmt(r[f'mean_{col}'])} | "
                f"{r.mean_rank:.2f} | {r.rank_std:.2f} |")
    lines.append("")

    # per-dataset tables (val protocol)
    lines += ["## 每个数据集：验证集选方案后的测试 F1", "",
              "表内同时给出 static Normal99 和 oracle 上界，便于看动态阈值"
              "在该数据集是否有效。"]
    for ds in DATASETS:
        sub = summary[summary.dataset == ds].copy()
        if sub.empty:
            continue
        sub = sub.sort_values("val_F1", ascending=False)
        lines += ["", f"### {ds}", "",
                  "| model | static F1 | val scheme | val F1 | ΔF1 | "
                  "val FPR | oracle F1 | oracle scheme |",
                  "|---|---:|---|---:|---:|---:|---:|---|"]
        for _, r in sub.iterrows():
            lines.append(
                f"| {r.model} | {_fmt(r.static_F1)} | {r.val_scheme} | "
                f"{_fmt(r.val_F1)} | {r.val_dF1:+.4f} | "
                f"{_fmt(r.val_FPR)} | {_fmt(r.oracle_F1)} | "
                f"{r.oracle_scheme} |")
        lines.append("")

    lines += ["## 说明", "",
              "- `oracle` 使用测试集 F1 选方案，是上界；`val` 只用验证集选"
              "方案，是本文推荐的可部署口径。",
              "- 固定使用 SWaT 表选定的 forecast horizon，未在每个数据集"
              "重新调 H；因此同一模型在不同数据集上是同一配置。",
              "- 短序列数据集（如 leakdb_hanoi500，测试 301 点）的动态窗口"
              "被压到最少 60 点，结果波动较大，解读时需谨慎。",
              "- 逐方案明细见 `CROSS_DATASET_DYNAMIC.csv`；"
              "汇总见 `CROSS_DATASET_SUMMARY.csv`；"
              "稳定性指标见 `CROSS_DATASET_STABILITY.csv`。", ""]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT_MD}")
    print(f"wrote {OUT_LONG}")
    print(f"wrote {OUT_SUM}")
    print(f"wrote {OUT_STAB}")
    print(stab.sort_values(["protocol", "mean_rank"]).round(3).to_string(
        index=False))


if __name__ == "__main__":
    main()
