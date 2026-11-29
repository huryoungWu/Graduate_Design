# -*- coding: utf-8 -*-
"""SWaT Transformer：对比最明显的一天，静态 vs 动态阈值（简化版）。

只画 Day 3（2015-12-31 11:00 – 2016-01-01 11:00）：
    静态 Normal99     F1 0.291  FPR 2.40%
    动态 D_hysteresis_24h  F1 0.422  FPR 0.14%

图里只保留：
- Transformer 预测误差分数
- 静态阈值、动态阈值两条线
- 真实异常阴影
- 底部两行告警刻度（静态 / 动态）
- 一段正常数据上的“静态误报、动态未报”标注

Outputs:
    transformer_static_vs_dynamic_day3.png
    runs/dynamic_threshold_swat/daily_plots/transformer/day_003_simple.png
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

import plot_swat_transformer_dynamic_daily as daily  # noqa: E402

OUT_DIR = ROOT / "runs" / "dynamic_threshold_swat" / "daily_plots" / "transformer"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_ROOT = ROOT / "transformer_static_vs_dynamic_day3.png"
OUT_ROOT_PDF = ROOT / "transformer_static_vs_dynamic_day3.pdf"
OUT_DAILY = OUT_DIR / "day_003_simple.png"

DAY_INDEX = 2  # Day 3


def intervals(mask):
    padded = np.r_[0, np.asarray(mask, dtype=int), 0]
    d = np.diff(padded)
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return list(zip(starts, ends))


def row_marks(ax, ts, alarm, y, color):
    idx = np.flatnonzero(alarm)
    if len(idx) == 0:
        return
    if len(idx) > 3000:
        idx = idx[::int(np.ceil(len(idx) / 3000.0))]
    ax.scatter(ts[idx], np.full(len(idx), y), marker="|", s=55,
               color=color, alpha=0.9, linewidths=0.9, zorder=4)


def main():
    data = daily.load_data()
    s, y, ts = data["s"], data["y"], data["ts"]
    a = DAY_INDEX * daily.DAY
    b = min(len(s), (DAY_INDEX + 1) * daily.DAY)

    ss, ys, tts = s[a:b], y[a:b], ts[a:b]
    static_alarm = data["static_alarm"][a:b]
    dyn_alarm = data["dyn_alarm"][a:b]
    static_thr = data["static_thr"][a:b]
    high = data["high"][a:b]

    ms = daily.sw.metrics(ys, ss, static_alarm)
    md = daily.sw.metrics(ys, ss, dyn_alarm)

    # 最长的一段“静态报警、动态不报警、且真实为正常”的区间
    mask = static_alarm & ~dyn_alarm & (ys == 0)
    n_static_only_false = int(mask.sum())
    ivs = intervals(mask)
    x0, x1 = max(ivs, key=lambda t: t[1] - t[0])
    span0, span1 = tts[x0], tts[min(x1, len(tts) - 1)]

    fig = plt.figure(figsize=(16, 8.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.7, 0.9],
                          left=0.105, right=0.985, top=0.80, bottom=0.095,
                          hspace=0.10)
    ax = fig.add_subplot(gs[0])
    axa = fig.add_subplot(gs[1], sharex=ax)

    # ---------- main panel ----------
    daily.shade_anomalies(ax, tts, ys)
    for ix0, ix1 in intervals(mask):
        ax.axvspan(tts[ix0], tts[min(ix1 - 1, len(tts) - 1)],
                   color="#9ecae1", alpha=0.25, lw=0, zorder=1)
    ax.plot(tts, ss, color=daily.C_SCORE, lw=0.65, alpha=0.9, zorder=3)
    ax.plot(tts, static_thr, color=daily.C_STATIC, lw=1.6, ls="--",
            zorder=4)
    ax.plot(tts, high, color=daily.C_DYN, lw=2.0, zorder=5)

    lo, hi, log = daily.score_limits(ss, [static_thr, high])
    if log:
        ax.set_yscale("log")
    ax.set_ylim(max(lo, 0.008), max(hi, 20))
    ax.set_xlim(tts[0], tts[-1])
    ax.set_ylabel("异常分数", fontsize=11)
    ax.grid(axis="y", color=daily.C_GRID, alpha=0.35, lw=0.6)
    ax.grid(axis="x", color=daily.C_GRID, alpha=0.18, lw=0.5)
    ax.tick_params(axis="x", labelbottom=False)
    ax.tick_params(labelsize=10)

    midnight = pd.Timestamp(tts[0].date()) + pd.Timedelta(days=1)
    if tts[0] < midnight < tts[-1]:
        ax.axvline(midnight, color="#b0b8c4", lw=0.8, ls=":", zorder=2)
        axa.axvline(midnight, color="#b0b8c4", lw=0.8, ls=":", zorder=2)

    # highlight the false-alarm-only segment
    mid = (span0 + (span1 - span0) / 2)
    y_arrow = float(np.percentile(ss[x0:x1], 95))
    ax.annotate(
        f"正常数据段（{span0:%H:%M}–{span1:%H:%M}）：\n"
        f"静态连续误报 {x1 - x0:,} 点，动态 0 点",
        xy=(mid, y_arrow),
        xytext=(span0 + pd.Timedelta(minutes=50), 1.6),
        fontsize=10, color="#2c4a6b", ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color="#4a6fa5", lw=1.6),
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#9ecae1",
                  alpha=0.95), zorder=10)

    # ---------- alarm strip ----------
    for x_start, x_end in intervals(ys):
        n = x_end - x_start
        axa.fill_between(tts[x_start:x_end], np.full(n, 2.25),
                         np.full(n, 2.95), color=daily.C_ANOM,
                         alpha=0.35, lw=0, zorder=2)
    row_marks(axa, tts, static_alarm, 1.55, daily.C_STATIC)
    row_marks(axa, tts, dyn_alarm, 0.65, daily.C_DYN)
    axa.set_ylim(0, 3.15)
    axa.set_yticks([0.65, 1.55, 2.6])
    axa.set_yticklabels([
        f"动态告警（{int(dyn_alarm.sum()):,} 点）",
        f"静态告警（{int(static_alarm.sum()):,} 点）",
        f"真实异常（{int(ys.sum()):,} 点）",
    ], fontsize=9.5)
    axa.grid(axis="x", color=daily.C_GRID, alpha=0.2, lw=0.5)
    axa.tick_params(axis="x", labelsize=9.5)
    axa.xaxis.set_major_locator(mdates.HourLocator(interval=2))
    axa.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axa.set_xlabel("时间", fontsize=10)
    for spine in ("top", "right", "left"):
        axa.spines[spine].set_visible(False)

    # ---------- header ----------
    fig.suptitle(
        "SWaT Transformer：静态阈值 vs 动态阈值（2015-12-31，对比最明显的一天）",
        y=0.975, fontsize=16, fontweight="bold", color="#20384f")
    fig.text(
        0.5, 0.928,
        f"静态 Normal99：F1 {ms['F1']:.3f}，FPR {ms['FPR'] * 100:.2f}%"
        f"      →      动态 D_hysteresis_24h：F1 {md['F1']:.3f}，"
        f"FPR {md['FPR'] * 100:.2f}%",
        ha="center", fontsize=11.5, color="#34495e")
    fig.text(
        0.5, 0.892,
        f"误报率下降 {(ms['FPR'] - md['FPR']) * 100:.2f} 个百分点"
        f"，F1 提升 {md['F1'] - ms['F1']:.3f}",
        ha="center", fontsize=12.5, fontweight="bold",
        color=daily.C_DYN)

    handles = [
        Line2D([0], [0], color=daily.C_SCORE, lw=1.4,
               label="异常分数（Transformer 预测误差）"),
        Line2D([0], [0], color=daily.C_STATIC, lw=1.5, ls="--",
               label=f"静态阈值 Normal99 = {data['burn']:.3f}"),
        Line2D([0], [0], color=daily.C_DYN, lw=1.8,
               label="动态阈值 D_hysteresis_24h"),
        Patch(facecolor=daily.C_ANOM, alpha=0.30, label="真实异常"),
        Patch(facecolor="#9ecae1", alpha=0.45,
              label=f"静态误报、动态未报（{n_static_only_false:,} 点）"),
    ]
    fig.legend(handles=handles, loc="upper center",
               bbox_to_anchor=(0.5, 0.858), ncol=5, fontsize=9.5,
               frameon=False)

    fig.text(
        0.5, 0.018,
        "动态阈值 = 24 h 滚动 q99 + 迟滞（D 方案），只使用历史分数；"
        "红色阴影/色块 = 真实异常；D 为迟滞状态机，告警可跨时段延续。"
        "D 为 Transformer 测试集 F1 最优动态方案（上界展示）。",
        ha="center", fontsize=8.3, color="#65758b")

    for path in (OUT_ROOT, OUT_ROOT_PDF, OUT_DAILY):
        fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)
    print(f"[day 3] static F1={ms['F1']:.4f} FPR={ms['FPR'] * 100:.2f}% "
          f"| dynamic F1={md['F1']:.4f} FPR={md['FPR'] * 100:.2f}%")
    print(f"saved: {OUT_ROOT}")
    print(f"saved: {OUT_ROOT_PDF}")
    print(f"saved: {OUT_DAILY}")


if __name__ == "__main__":
    main()
