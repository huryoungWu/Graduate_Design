# -*- coding: utf-8 -*-
"""SWaT Transformer：静态阈值 vs 动态阈值，全部天的简化对比图。

每个子图一天，只画：
- 异常分数
- 静态 Normal99
- 动态 D_hysteresis_24h（24h 滚动 q99 + 迟滞）
- 真实异常阴影
- 当天静态/动态的 F1 与 FPR

Outputs:
    transformer_static_vs_dynamic_all_days.png
    transformer_static_vs_dynamic_all_days.pdf
    runs/dynamic_threshold_swat/daily_plots/transformer/all_days_simple.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "_scripts"))

import plot_swat_transformer_dynamic_daily as daily  # noqa: E402

OUT_PNG = ROOT / "transformer_static_vs_dynamic_all_days.png"
OUT_PDF = ROOT / "transformer_static_vs_dynamic_all_days.pdf"
OUT_COPY = (ROOT / "runs" / "dynamic_threshold_swat" / "daily_plots" /
            "transformer" / "all_days_simple.png")


def main():
    data = daily.load_data()
    s = data["s"]
    y = data["y"]
    ts = data["ts"]
    static_thr = data["static_thr"]
    high = data["high"]
    static_alarm = data["static_alarm"]
    dyn_alarm = data["dyn_alarm"]

    n = len(s)
    n_days = int(np.ceil(n / daily.DAY))
    fig, axes = plt.subplots(n_days, 1, figsize=(14, 11),
                             sharey=True)
    if n_days == 1:
        axes = [axes]

    for k, ax in enumerate(axes):
        a = k * daily.DAY
        b = min(n, (k + 1) * daily.DAY)
        ss = s[a:b]
        ys = y[a:b]
        tts = ts[a:b]
        x = np.arange(b - a) / 3600.0

        daily.shade_anomalies(ax, x, ys)
        ax.plot(x, ss, color=daily.C_SCORE, lw=0.55, alpha=0.9, zorder=3)
        ax.plot(x, static_thr[a:b], color=daily.C_STATIC, lw=1.4,
                ls="--", zorder=4)
        ax.plot(x, high[a:b], color=daily.C_DYN, lw=1.8, zorder=5)

        ms = daily.sw.metrics(ys, ss, static_alarm[a:b])
        md = daily.sw.metrics(ys, ss, dyn_alarm[a:b])
        d_f1 = md["F1"] - ms["F1"]
        d_fpr = (md["FPR"] - ms["FPR"]) * 100.0

        ax.set_yscale("log")
        ax.set_ylim(0.008, 20)
        ax.set_xlim(0, max(1.0, (b - a) / 3600.0))
        ax.grid(axis="y", color=daily.C_GRID, alpha=0.35, lw=0.6)
        ax.grid(axis="x", color=daily.C_GRID, alpha=0.15, lw=0.5)
        ax.tick_params(labelsize=9)
        if k == len(axes) - 1:
            ax.set_xlabel("当天时间（小时）", fontsize=9.5)
        if k == 0:
            ax.set_ylabel("异常分数（log）", fontsize=9.5)

        t0, t1 = tts[0], tts[-1]
        title = (f"Day {k + 1}/{n_days}（{t0:%m-%d %H:%M} – "
                 f"{t1:%m-%d %H:%M}）")
        txt = (f"静态 F1 {ms['F1']:.3f} / FPR {ms['FPR'] * 100:.2f}%"
               f"   →   动态 F1 {md['F1']:.3f} / FPR {md['FPR'] * 100:.2f}%"
               f"    （ΔF1 {d_f1:+.3f}，ΔFPR {d_fpr:+.2f} pp）")
        ax.set_title(f"{title}\n{txt}", fontsize=9.5, loc="left", pad=3)

    fig.suptitle(
        "SWaT Transformer：静态阈值 vs 动态阈值（全部天）",
        y=0.99, fontsize=15, fontweight="bold", color="#20384f")
    fig.text(
        0.5, 0.955,
        "动态阈值 = D_hysteresis_24h（24 h 滚动 q99 + 迟滞；"
        "Transformer 测试集 F1 最优，上界展示）",
        ha="center", fontsize=9.5, color="#5a6b7b")

    handles = [
        Line2D([0], [0], color=daily.C_SCORE, lw=1.3,
               label="异常分数（Transformer 预测误差）"),
        Line2D([0], [0], color=daily.C_STATIC, lw=1.3, ls="--",
               label=f"静态阈值 Normal99 = {data['burn']:.3f}"),
        Line2D([0], [0], color=daily.C_DYN, lw=1.6,
               label="动态阈值 D_hysteresis_24h"),
        Patch(facecolor=daily.C_ANOM, alpha=0.20, label="真实异常"),
    ]
    fig.legend(handles=handles, loc="upper center",
               bbox_to_anchor=(0.5, 0.925), ncol=4, fontsize=8.8,
               frameon=False)

    fig.text(
        0.5, 0.012,
        "红色阴影 = 真实异常；阈值只使用历史分数。"
        "动态阈值是 Transformer 测试集 F1 最优方案（oracle 上界），"
        "验证集可部署方案 E_fallback_1h 的提升很小。",
        ha="center", fontsize=7.8, color="#65758b")

    fig.subplots_adjust(left=0.065, right=0.99, top=0.845, bottom=0.055,
                        hspace=0.62)
    for path in (OUT_PNG, OUT_PDF, OUT_COPY):
        fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"saved: {OUT_PNG}")
    print(f"saved: {OUT_PDF}")
    print(f"saved: {OUT_COPY}")


if __name__ == "__main__":
    main()
