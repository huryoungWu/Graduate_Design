# -*- coding: utf-8 -*-
"""SWaT Transformer：静态阈值 vs 动态阈值逐日对比图。

数据来自 SWaT 动态阈值实验缓存：
    runs/dynamic_threshold_swat/scores/transformer_fc.npz
分数为 Transformer 预测误差（window-smoothed），动态方案采用该模型
测试集 F1 最优的 ``D_hysteresis_24h``：
    静态 Normal99   F1=0.7885  FPR=1.81%
    动态 D_hysteresis_24h  F1=0.8117  FPR=0.56%

每天一张图（固定 24 h 分块，与项目现有 daily_plots 口径一致），
图中同时给出当天指标和静态/动态告警刻度。

Outputs:
    runs/dynamic_threshold_swat/daily_plots/transformer/day_001.png ...
    runs/dynamic_threshold_swat/daily_plots/transformer/overall_comparison.png
    runs/dynamic_threshold_swat/daily_plots/transformer/daily_metrics.csv

Usage:
    python -I _scripts/plot_swat_transformer_dynamic_daily.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "_scripts"))

import dynamic_threshold_swat_all_models as sw  # noqa: E402

SCORES = ROOT / "runs" / "dynamic_threshold_swat" / "scores" / "transformer_fc.npz"
DATA_CSV = ROOT / "08_SWaT" / "SWaT_all_1s.csv"
OUT = ROOT / "runs" / "dynamic_threshold_swat" / "daily_plots" / "transformer"

SCHEME = "D_hysteresis_24h"
WINDOW = 86400          # SWaT 1 Hz -> 24 h
DAY = 86400             # points per daily panel
HIST_OFFSET = 60        # score index 0 <-> test row 60 (verified against yt)

# ---------------------------------------------------------------- fonts
font_candidates = ["Microsoft YaHei", "SimHei", "PingFang SC",
                   "Noto Sans CJK SC", "WenQuanYi Zen Hei",
                   "Arial Unicode MS"]
available_fonts = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
for font in font_candidates:
    if font in available_fonts:
        plt.rcParams["font.sans-serif"] = [font]
        break
plt.rcParams["axes.unicode_minus"] = False

C_SCORE = "#1f4e79"
C_STATIC = "#7f7f7f"
C_DYN = "#d95f02"
C_BAND = "#fdb863"
C_ANOM = "#d62728"
C_GRID = "#c9d3df"


def load_data():
    z = np.load(SCORES)
    s = z["st"].astype(np.float64)
    y = z["yt"].astype(np.int64)
    sn = z["sn"].astype(np.float64)
    n = min(len(s), len(y))
    s, y = s[:n], y[:n]

    burn = float(np.percentile(sn, 99))
    static_thr = np.full(n, burn, dtype=np.float64)
    static_alarm = s > static_thr

    high = sw.rolling_base(s, WINDOW, 0.99, burn)
    low = 0.8 * high
    dyn_alarm = sw.hysteresis_alarms(s, high)

    # timestamps: test starts after Normal + 20% of Attack
    meta = pd.read_csv(DATA_CSV, usecols=["timestamp", "period"])
    period = meta["period"].astype(str).str.lower().to_numpy()
    attack = np.flatnonzero(period == "attack")
    split = int(attack[0]) if len(attack) else int(len(meta) * 0.7)
    val_end = split + int((len(meta) - split) * 0.20)
    start = pd.Timestamp(meta["timestamp"].iloc[val_end])
    ts = start + pd.to_timedelta(HIST_OFFSET + np.arange(n), unit="s")

    return dict(s=s, y=y, sn=sn, burn=burn, static_thr=static_thr,
                static_alarm=static_alarm, high=high, low=low,
                dyn_alarm=dyn_alarm, ts=ts)


def shade_anomalies(ax, ts, y):
    padded = np.r_[0, np.asarray(y, dtype=int), 0]
    d = np.diff(padded)
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    for a, b in zip(starts, ends):
        if b <= a:
            continue
        ax.axvspan(ts[a], ts[min(b - 1, len(ts) - 1)],
                   color=C_ANOM, alpha=0.14, lw=0, zorder=0)


def alarm_marks(ax, ts, alarm, yfrac, color):
    idx = np.flatnonzero(alarm)
    if len(idx) == 0:
        return
    if len(idx) > 2000:
        idx = idx[::int(np.ceil(len(idx) / 2000.0))]
    ax.scatter(ts[idx], np.full(len(idx), yfrac),
               transform=ax.get_xaxis_transform(), marker="|", s=34,
               color=color, alpha=0.85, linewidths=0.8, clip_on=False,
               zorder=6)


def score_limits(s, thresholds):
    finite = s[np.isfinite(s)]
    lo = float(np.percentile(finite, 0.2)) if len(finite) else 1e-9
    hi = float(np.percentile(finite, 99.9)) if len(finite) else 1.0
    for t in thresholds:
        t = np.asarray(t, dtype=np.float64)
        t = t[np.isfinite(t)]
        if len(t):
            lo = min(lo, float(np.percentile(t, 0.2)))
            hi = max(hi, float(np.percentile(t, 99.9)))
    lo = max(lo, 1e-12)
    log = hi / lo > 100.0
    if log:
        return lo * 0.5, hi * 2.0, True
    pad = 0.08 * (hi - lo) if hi > lo else 0.1
    return lo - pad, hi + pad, False


def fmt_delta(v, nd=3):
    return f"{v:+.{nd}f}"


def plot_day(day, a, b, data, ndays, out_path):
    s = data["s"][a:b]
    y = data["y"][a:b]
    ts = data["ts"][a:b]
    static_thr = data["static_thr"][a:b]
    high = data["high"][a:b]
    low = data["low"][a:b]
    static_alarm = data["static_alarm"][a:b]
    dyn_alarm = data["dyn_alarm"][a:b]

    ms = sw.metrics(y, s, static_alarm)
    md = sw.metrics(y, s, dyn_alarm)
    d_f1 = md["F1"] - ms["F1"]
    d_pa = md["PA_F1"] - ms["PA_F1"]
    d_p = md["P"] - ms["P"]
    d_r = md["R"] - ms["R"]
    d_fpr = (md["FPR"] - ms["FPR"]) * 100.0

    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.7, 1.0],
                          left=0.055, right=0.985, top=0.785, bottom=0.075,
                          hspace=0.34, wspace=0.18)
    ax = fig.add_subplot(gs[0, :])
    axb1 = fig.add_subplot(gs[1, 0])
    axb2 = fig.add_subplot(gs[1, 1])

    shade_anomalies(ax, ts, y)
    ax.fill_between(ts, low, high, color=C_BAND, alpha=0.18, lw=0,
                    zorder=1, label="迟滞带 [low, high]")
    ax.plot(ts, s, color=C_SCORE, lw=0.55, alpha=0.9, zorder=3,
            label="异常分数（Transformer 预测误差）")
    ax.plot(ts, static_thr, color=C_STATIC, lw=1.4, ls="--", zorder=4,
            label=f"静态阈值 Normal99 = {data['burn']:.4f}")
    ax.plot(ts, high, color=C_DYN, lw=1.7, zorder=4,
            label="动态阈值 high（24h 滚动 q99）")
    ax.plot(ts, low, color=C_DYN, lw=1.0, ls=":", alpha=0.85, zorder=4,
            label="动态阈值 low = 0.8 × high")

    alarm_marks(ax, ts, static_alarm, 0.018, C_STATIC)
    alarm_marks(ax, ts, dyn_alarm, 0.055, C_DYN)

    lo, hi, log = score_limits(s, [static_thr, high, low])
    if log:
        ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    ax.set_xlim(ts[0], ts[-1])
    ax.grid(axis="y", color=C_GRID, alpha=0.35, lw=0.6)
    ax.grid(axis="x", color=C_GRID, alpha=0.18, lw=0.5)
    ax.tick_params(labelsize=8.5)
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_ylabel("异常分数", fontsize=9.5)

    midnight = pd.Timestamp(ts[0].date()) + pd.Timedelta(days=1)
    if ts[0] < midnight < ts[-1]:
        ax.axvline(midnight, color="#b0b8c4", lw=0.8, ls=":", zorder=2)

    t0, t1 = ts[0], ts[-1]
    partial = ""
    if len(ts) < DAY:
        partial = f" · 部分日（{len(ts) / 3600.0:.1f} h）"
    fig.suptitle(
        f"SWaT · Transformer 预测误差 · Day {day + 1:02d}/{ndays:02d}"
        f"（{t0:%Y-%m-%d %H:%M} – {t1:%Y-%m-%d %H:%M}）{partial}",
        y=0.98, fontsize=14.5, fontweight="bold", color="#20384f")
    fig.text(0.5, 0.932,
             "静态 Normal99 vs 动态阈值 D_hysteresis_24h（24 h 滚动 q99 + 迟滞）"
             " · 红色阴影 = 真实异常 · 底部刻度 = 告警",
             ha="center", fontsize=9.5, color="#5a6b7b")

    metrics_line = (
        f"当天指标（静态 → 动态）  "
        f"F1 {ms['F1']:.3f}→{md['F1']:.3f} ({d_f1:+.3f})  |  "
        f"P {ms['P']:.3f}→{md['P']:.3f} ({d_p:+.3f})  |  "
        f"R {ms['R']:.3f}→{md['R']:.3f} ({d_r:+.3f})  |  "
        f"PA-F1 {ms['PA_F1']:.3f}→{md['PA_F1']:.3f} ({d_pa:+.3f})  |  "
        f"FPR {ms['FPR'] * 100:.2f}%→{md['FPR'] * 100:.2f}% "
        f"({d_fpr:+.2f} pp)")
    fig.text(0.5, 0.845, metrics_line, ha="center", fontsize=8.4,
             color="#243b53")

    handles = [
        Line2D([0], [0], color=C_SCORE, lw=1.2,
               label="异常分数（Transformer 预测误差）"),
        Line2D([0], [0], color=C_STATIC, lw=1.2, ls="--",
               label="静态阈值 Normal99"),
        Line2D([0], [0], color=C_DYN, lw=1.5,
               label="动态阈值 high（24h 滚动 q99）"),
        Line2D([0], [0], color=C_DYN, lw=1.0, ls=":",
               label="动态阈值 low（0.8×high）"),
        Patch(facecolor=C_ANOM, alpha=0.14, label="真实异常"),
        Line2D([0], [0], color=C_STATIC, marker="|", ls="",
               label="静态告警"),
        Line2D([0], [0], color=C_DYN, marker="|", ls="",
               label="动态告警"),
    ]
    fig.legend(handles=handles, loc="upper center",
               bbox_to_anchor=(0.5, 0.905), ncol=7, fontsize=8.2,
               frameon=False)

    # bottom bars: F1 / Precision and FPR
    def grouped(ax, labels, sv, dv, fmt, ylabel, title, ymax=None,
                legend_loc="upper right"):
        x = np.arange(len(labels))
        w = 0.36
        b1 = ax.bar(x - w / 2, sv, w, color=C_STATIC, zorder=3,
                    label="静态 Normal99")
        b2 = ax.bar(x + w / 2, dv, w, color=C_DYN, zorder=3,
                    label="动态阈值")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2,
                        h + (ymax or 1.0) * 0.015, fmt(h),
                        ha="center", va="bottom", fontsize=8.2)
        ax.set_xticks(x, labels)
        ax.set_ylim(0, ymax if ymax else max(sv + dv) * 1.22)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(title, fontsize=10, pad=6)
        ax.grid(axis="y", color=C_GRID, alpha=0.35, lw=0.6)
        ax.legend(fontsize=8, frameon=False, loc=legend_loc)

    grouped(axb1, ["F1", "Precision"], [ms["F1"], ms["P"]],
            [md["F1"], md["P"]], lambda v: f"{v:.3f}",
            "指标值", "当天 F1 与 Precision", ymax=1.05,
            legend_loc="upper left")
    fpr_title = ("当天误报率（"
                 f"{'↓' if d_fpr < 0 else '↑'}{abs(d_fpr):.2f} pp）")
    grouped(axb2, ["FPR"], [ms["FPR"] * 100], [md["FPR"] * 100],
            lambda v: f"{v:.2f}%", "误报率（%）", fpr_title,
            ymax=max(ms["FPR"], md["FPR"]) * 100 * 1.35 + 0.05)

    fig.text(
        0.5, 0.016,
        "数据：SWaT Transformer forecast-error；动态方案 D_hysteresis_24h "
        "（Transformer 测试集 F1 最优动态方案，上界展示）；阈值只使用历史分数。"
        "可部署的验证集方案 E_fallback_1h 提升仅 +0.0001。",
        ha="center", fontsize=7.6, color="#65758b")

    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)
    return ms, md


def plot_overall(y, s, static_alarm, dyn_alarm, out_path):
    ms = sw.metrics(y, s, static_alarm)
    md = sw.metrics(y, s, dyn_alarm)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8),
                             gridspec_kw={"width_ratios": [1.55, 1.0],
                                          "wspace": 0.22})
    ax = axes[0]
    labels = ["P", "R", "F1", "PA-F1"]
    sv = [ms["P"], ms["R"], ms["F1"], ms["PA_F1"]]
    dv = [md["P"], md["R"], md["F1"], md["PA_F1"]]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, sv, w, color=C_STATIC, label="静态 Normal99",
                zorder=3)
    b2 = ax.bar(x + w / 2, dv, w, color=C_DYN,
                label="动态 D_hysteresis_24h", zorder=3)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.018,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("指标值", fontsize=9.5)
    ax.set_title("全测试集检测指标", fontsize=11, pad=8)
    ax.grid(axis="y", color=C_GRID, alpha=0.35, lw=0.6)

    ax2 = axes[1]
    sv2 = [ms["FPR"] * 100]
    dv2 = [md["FPR"] * 100]
    b1 = ax2.bar([0 - w / 2], sv2, w, color=C_STATIC,
                 label="静态 Normal99", zorder=3)
    b2 = ax2.bar([0 + w / 2], dv2, w, color=C_DYN,
                 label="动态 D_hysteresis_24h", zorder=3)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.03,
                     f"{h:.2f}%", ha="center", va="bottom", fontsize=9)
    ax2.set_xticks([0], ["FPR"])
    ax2.set_ylim(0, max(sv2 + dv2) * 1.35 + 0.05)
    ax2.set_ylabel("误报率（%）", fontsize=9.5)
    ax2.set_title("全测试集误报率", fontsize=11, pad=8)
    ax2.grid(axis="y", color=C_GRID, alpha=0.35, lw=0.6)
    handles = [Patch(facecolor=C_STATIC, label="静态 Normal99"),
               Patch(facecolor=C_DYN, label="动态 D_hysteresis_24h")]
    ax2.legend(handles=handles, fontsize=8.5, frameon=False,
               loc="upper left")

    fig.suptitle(
        "SWaT Transformer：静态 Normal99 vs 动态阈值 D_hysteresis_24h",
        fontsize=14, fontweight="bold", y=0.98, color="#20384f")
    fig.text(
        0.5, 0.055,
        f"ΔF1 {md['F1'] - ms['F1']:+.4f} · ΔP {md['P'] - ms['P']:+.4f} · "
        f"ΔR {md['R'] - ms['R']:+.4f} · "
        f"ΔPA-F1 {md['PA_F1'] - ms['PA_F1']:+.4f} · "
        f"ΔFPR {(md['FPR'] - ms['FPR']) * 100:+.2f} pp · "
        f"AUC {ms['AUC']:.4f}（两阈值相同）",
        ha="center", fontsize=8.5, color="#34495e")
    fig.text(
        0.5, 0.018,
        "注：D_hysteresis_24h 为该模型测试集 F1 最优动态方案（上界展示）；"
        "验证集可部署方案 E_fallback_1h 的 F1 提升仅 +0.0001。",
        ha="center", fontsize=7.6, color="#65758b")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.22)
    fig.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)
    return ms, md


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_data()
    s, y, ts = data["s"], data["y"], data["ts"]
    n = len(s)
    ndays = int(np.ceil(n / DAY))
    print(f"[data] n={n}, days={ndays}, burn={data['burn']:.4f}, "
          f"{ts[0]} -> {ts[-1]}")

    rows = []
    for day in range(ndays):
        a, b = day * DAY, min(n, (day + 1) * DAY)
        out_path = OUT / f"day_{day + 1:03d}.png"
        ms, md = plot_day(day, a, b, data, ndays, out_path)
        rows.append(dict(
            day=day + 1, start=ts[a], end=ts[b - 1], n_points=b - a,
            n_anomalies=int(y[a:b].sum()),
            static_P=ms["P"], static_R=ms["R"], static_F1=ms["F1"],
            static_PA_F1=ms["PA_F1"], static_FPR=ms["FPR"],
            dynamic_P=md["P"], dynamic_R=md["R"], dynamic_F1=md["F1"],
            dynamic_PA_F1=md["PA_F1"], dynamic_FPR=md["FPR"],
            dP=md["P"] - ms["P"], dR=md["R"] - ms["R"],
            dF1=md["F1"] - ms["F1"],
            dPA_F1=md["PA_F1"] - ms["PA_F1"],
            dFPR_pp=(md["FPR"] - ms["FPR"]) * 100.0,
        ))
        print(f"  day {day + 1}/{ndays}: F1 {ms['F1']:.4f} -> "
              f"{md['F1']:.4f} ({md['F1'] - ms['F1']:+.4f}), "
              f"FPR {ms['FPR'] * 100:.2f}% -> {md['FPR'] * 100:.2f}%")

    daily = pd.DataFrame(rows)
    daily.to_csv(OUT / "daily_metrics.csv", index=False,
                 encoding="utf-8-sig")

    ms, md = plot_overall(y, s, data["static_alarm"], data["dyn_alarm"],
                          OUT / "overall_comparison.png")
    print(f"[overall] static F1={ms['F1']:.4f} FPR={ms['FPR'] * 100:.2f}% "
          f"| dynamic F1={md['F1']:.4f} FPR={md['FPR'] * 100:.2f}%")
    print(f"[done] -> {OUT}")


if __name__ == "__main__":
    main()
