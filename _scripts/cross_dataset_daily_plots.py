# -*- coding: utf-8 -*-
"""Daily before/after dynamic-threshold plots for every model x dataset.

Each figure covers one calendar day (inferred from the dataset's sampling
interval) and contains 16 model panels.  Every panel shows:

- anomaly score
- static Normal99 threshold (gray dashed)
- validation-selected dynamic threshold (green)
- oracle dynamic threshold (orange)
- ground-truth anomaly regions (red shading)
- alarm marks at the bottom (gray / green / orange rows)

Outputs:
    runs/cross_dataset_dynamic/daily_plots/<dataset>/day_XXX.png
    runs/cross_dataset_dynamic/daily_plots/PLOT_MANIFEST.csv

Usage:
    python -I _scripts/cross_dataset_daily_plots.py --datasets swat
    python -I _scripts/cross_dataset_daily_plots.py --datasets all
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "_scripts"))

import dynamic_threshold_swat_all_models as sw  # noqa: E402
import cross_dataset_dynamic_report as rep  # noqa: E402
from cross_dataset_dynamic_scores import (  # noqa: E402
    DATASETS, load_scores, score_path,
)
from repro_anomaly_transformer.robust_dfa_fusion import (  # noqa: E402
    SAMPLING_SECONDS,
)

OUT = ROOT / "runs" / "cross_dataset_dynamic" / "daily_plots"
SUM_PATH = ROOT / "runs" / "cross_dataset_dynamic" / "CROSS_DATASET_SUMMARY.csv"

DISPLAY = {
    "batadal": "BATADAL",
    "leakdb_hanoi1000": "LeakDB Hanoi1000",
    "leakdb_hanoi500": "LeakDB Hanoi500",
    "leakdb_net1": "LeakDB Net1",
    "psm": "PSM",
    "sml_machine-1-1": "SML machine-1-1",
    "sml_machine-1-2": "SML machine-1-2",
    "sml_machine-2-1": "SML machine-2-1",
    "swat": "SWaT",
    "wadi": "WADI",
}
SHORT = {
    "dcdetector": "DCdetector",
    "copod_micn": "COPOD-MICN",
    "copod_setcn": "COPOD-SE-TCN",
    "copod_moderntcn": "COPOD-ModernTCN",
    "copod_tcn": "COPOD-TCN",
    "transformer_fc": "Transformer",
    "lstm_fc": "LSTM",
    "anomalytransformer": "AnomalyTransformer",
    "tcn_fc": "TCN",
    "micn_fc": "MICN",
    "vae_recon": "VAE",
    "moderntcn_fc": "ModernTCN",
    "ae_recon": "AE",
    "usad_recon": "USAD",
    "itransformer_fc": "iTransformer",
    "sbt": "SBT",
}

C_SCORE = "#1f4e79"
C_STATIC = "#7f7f7f"
C_VAL = "#2ca02c"
C_ORACLE = "#ff7f0e"
C_ANOM = "#d62728"
C_ALARM_STATIC = "#7f7f7f"
C_ALARM_VAL = "#2ca02c"
C_ALARM_ORACLE = "#ff7f0e"


def day_size(ds: str) -> int:
    sec = SAMPLING_SECONDS.get(ds, 1)
    return max(1, int(round(86400.0 / float(sec))))


def build_model_arrays(ds: str, spec: dict, summary: pd.DataFrame):
    slug = spec["slug"]
    d = load_scores(ds, slug)
    s = np.asarray(d["st"], dtype=np.float64)
    y = np.asarray(d["yt"], dtype=np.int64)
    n = min(len(s), len(y))
    s, y = s[:n], y[:n]
    sn = np.asarray(d["sn"], dtype=np.float64)
    burn = float(np.percentile(sn, 99))
    windows = rep.windows_for(len(s))
    thr_map = rep.thresholds(s, sn, burn, windows)
    for W in windows:
        thr_map[f"D_hysteresis_w{W}"] = sw.rolling_base(s, W, 0.99, burn)

    row = summary[(summary.dataset == ds) & (summary.slug == slug)]
    if len(row):
        row = row.iloc[0]
        val_scheme = row.val_scheme
        oracle_scheme = row.oracle_scheme
        val_f1 = float(row.val_F1)
        oracle_f1 = float(row.oracle_F1)
        static_f1 = float(row.static_F1)
    else:
        val_scheme = oracle_scheme = "static_Normal99"
        val_f1 = oracle_f1 = static_f1 = float("nan")

    def alarms_for(scheme):
        if scheme.startswith("D_hysteresis"):
            thr = thr_map[scheme]
            return thr, sw.hysteresis_alarms(s, thr)
        if scheme == "static_Normal99":
            thr = np.full(n, burn)
            return thr, s > thr
        thr = thr_map[scheme]
        return thr, s > thr

    val_thr, val_alarm = alarms_for(val_scheme)
    orc_thr, orc_alarm = alarms_for(oracle_scheme)
    return dict(
        slug=slug, s=s, y=y, burn=burn,
        static_thr=np.full(n, burn), static_alarm=s > burn,
        val_thr=np.asarray(val_thr, dtype=np.float64), val_alarm=val_alarm,
        orc_thr=np.asarray(orc_thr, dtype=np.float64), orc_alarm=orc_alarm,
        val_scheme=val_scheme, oracle_scheme=oracle_scheme,
        static_f1=static_f1, val_f1=val_f1, oracle_f1=oracle_f1,
    )


def shade_anomalies(ax, x, y):
    if len(y) == 0:
        return
    padded = np.r_[0, y.astype(int), 0]
    d = np.diff(padded)
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    dx = ((x[-1] - x[0]) / (len(x) - 1)) if len(x) > 1 else 1.0
    for a, b in zip(starts, ends):
        if b <= a:
            continue
        xa = x[min(a, len(x) - 1)] - 0.5 * dx
        xb = x[min(max(b - 1, a), len(x) - 1)] + 0.5 * dx
        ax.axvspan(xa, xb, color=C_ANOM, alpha=0.16, lw=0, zorder=0)


def alarm_marks(ax, x, alarm, yfrac, color):
    idx = np.flatnonzero(alarm)
    if len(idx) == 0:
        return
    if len(idx) > 1500:
        step = int(math.ceil(len(idx) / 1500.0))
        idx = idx[::step]
    ax.scatter(x[idx], np.full(len(idx), yfrac),
               transform=ax.get_xaxis_transform(), marker="|", s=18,
               color=color, alpha=0.8, linewidths=0.7,
               clip_on=False, zorder=6)


def robust_ylim(score, thr_arrays):
    finite = score[np.isfinite(score)]
    if len(finite) == 0:
        return 0.0, 1.0, False
    lo = float(np.percentile(finite, 0.2))
    hi = float(np.percentile(finite, 99.5))
    for t in thr_arrays:
        t = np.asarray(t, dtype=np.float64)
        t = t[np.isfinite(t)]
        if len(t):
            lo = min(lo, float(np.percentile(t, 0.2)))
            hi = max(hi, float(np.percentile(t, 99.5)))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = 0.0, 1.0
    log = (lo > 0) and (hi / max(lo, 1e-12) > 100.0)
    if log:
        return max(lo * 0.8, 1e-12), hi * 1.25, True
    pad = 0.08 * (hi - lo)
    return lo - pad, hi + pad, False


def plot_panel(ax, arr, x, ds):
    s = arr["s"]
    y = arr["y"]
    shade_anomalies(ax, x, y)
    ax.plot(x, s, color=C_SCORE, lw=0.6, alpha=0.95, zorder=3)
    ax.plot(x, arr["static_thr"], color=C_STATIC, lw=1.0,
            ls="--", alpha=0.95, zorder=4)
    ax.plot(x, arr["val_thr"], color=C_VAL, lw=1.0, alpha=0.95, zorder=4)
    ax.plot(x, arr["orc_thr"], color=C_ORACLE, lw=1.0, alpha=0.95,
            zorder=4)
    alarm_marks(ax, x, arr["static_alarm"], 0.018, C_ALARM_STATIC)
    alarm_marks(ax, x, arr["val_alarm"], 0.045, C_ALARM_VAL)
    alarm_marks(ax, x, arr["orc_alarm"], 0.072, C_ALARM_ORACLE)
    lo, hi, log = robust_ylim(s, [arr["static_thr"], arr["val_thr"],
                                  arr["orc_thr"]])
    if log:
        ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    ax.set_xlim(float(x[0]), float(x[-1]) if len(x) > 1 else float(x[0]) + 1)
    ax.grid(alpha=0.18, lw=0.5)
    ax.tick_params(labelsize=6, length=2, pad=1)
    ax.set_title(SHORT.get(arr["slug"], arr["slug"]), fontsize=8.5,
                 pad=2)
    txt = (f"N99 {arr['static_f1']:.2f} | val {arr['val_f1']:.2f} | "
           f"orc {arr['oracle_f1']:.2f}")
    ax.text(0.008, 0.985, txt, transform=ax.transAxes, va="top",
            ha="left", fontsize=5.8,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none",
                      alpha=0.72), zorder=7)
    ax.set_ylabel("score", fontsize=6, labelpad=1)


def make_figure(ds, day, ndays, arrays, x, ppd, n_global, out_path):
    fig, axes = plt.subplots(4, 4, figsize=(22, 15), sharex=False)
    fig.subplots_adjust(top=0.905, bottom=0.055, left=0.045, right=0.995,
                        hspace=0.42, wspace=0.16)
    for ax, spec in zip(axes.ravel(), sw.MODELS):
        arr = arrays.get(spec["slug"])
        if arr is None:
            ax.set_axis_off()
            ax.set_title(SHORT.get(spec["slug"], spec["slug"]),
                         fontsize=8.5)
            ax.text(0.5, 0.5, "no score", ha="center", va="center",
                    transform=ax.transAxes, fontsize=8)
            continue
        a, b = day * ppd, min(n_global, (day + 1) * ppd)
        panel = {
            "slug": arr["slug"], "s": arr["s"][a:b], "y": arr["y"][a:b],
            "static_thr": arr["static_thr"][a:b],
            "val_thr": arr["val_thr"][a:b],
            "orc_thr": arr["orc_thr"][a:b],
            "static_alarm": arr["static_alarm"][a:b],
            "val_alarm": arr["val_alarm"][a:b],
            "orc_alarm": arr["orc_alarm"][a:b],
            "static_f1": arr["static_f1"], "val_f1": arr["val_f1"],
            "oracle_f1": arr["oracle_f1"],
        }
        plot_panel(ax, panel, x, ds)
    hours = len(x) * SAMPLING_SECONDS.get(ds, 1) / 3600.0
    fig.suptitle(
        f"{DISPLAY.get(ds, ds)} — Day {day + 1:03d}/{ndays:03d} "
        f"(0–{hours:.1f} h, {len(x)} pts) — static N99 vs dynamic "
        f"thresholds (val / oracle); red = ground-truth anomalies",
        fontsize=14, y=0.975)
    handles = [
        Line2D([0], [0], color=C_SCORE, lw=1.2, label="score"),
        Line2D([0], [0], color=C_STATIC, lw=1.2, ls="--",
               label="static Normal99"),
        Line2D([0], [0], color=C_VAL, lw=1.2, label="dynamic: val-selected"),
        Line2D([0], [0], color=C_ORACLE, lw=1.2,
               label="dynamic: oracle"),
        Patch(facecolor=C_ANOM, alpha=0.15, label="ground-truth anomaly"),
        Line2D([0], [0], color=C_ALARM_STATIC, marker="|", ls="",
               label="alarm row: static"),
        Line2D([0], [0], color=C_ALARM_VAL, marker="|", ls="",
               label="alarm row: val"),
        Line2D([0], [0], color=C_ALARM_ORACLE, marker="|", ls="",
               label="alarm row: oracle"),
    ]
    fig.legend(handles=handles, loc="upper center",
               bbox_to_anchor=(0.5, 0.945), ncol=8, fontsize=8.5,
               frameon=False)
    fig.savefig(out_path, dpi=100, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["all"])
    ap.add_argument("--max-days", type=int, default=None)
    args = ap.parse_args()
    datasets = DATASETS if args.datasets == ["all"] else args.datasets
    summary = pd.read_csv(SUM_PATH)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for ds in datasets:
        if ds not in DATASETS:
            print(f"[skip] unknown dataset {ds}")
            continue
        print(f"\n[plot] {ds}", flush=True)
        arrays = {}
        for spec in sw.MODELS:
            if not score_path(ds, spec["slug"]).exists() and ds != "swat":
                continue
            try:
                arrays[spec["slug"]] = build_model_arrays(ds, spec, summary)
            except Exception as exc:  # noqa: BLE001
                print(f"  [fail] {spec['slug']}: {type(exc).__name__}: "
                      f"{exc}", flush=True)
        if not arrays:
            print("  [skip] no scores")
            continue
        n = min(len(a["s"]) for a in arrays.values())
        ppd = day_size(ds)
        ndays = int(math.ceil(n / ppd))
        if args.max_days:
            ndays = min(ndays, args.max_days)
        out_dir = OUT / ds
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"  days={ndays} points/day={ppd}", flush=True)
        for day in range(ndays):
            a, b = day * ppd, min(n, (day + 1) * ppd)
            x = np.arange(b - a, dtype=np.float64) * \
                SAMPLING_SECONDS.get(ds, 1) / 3600.0
            out_path = out_dir / f"day_{day + 1:03d}.png"
            make_figure(ds, day, ndays, arrays, x, ppd, n, out_path)
            first_arr = arrays[next(iter(arrays))]
            manifest.append(dict(
                dataset=ds, day=day + 1, n_days=ndays,
                n_points=b - a,
                anomalies=int(first_arr["y"][a:b].sum()),
                path=str(out_path.relative_to(ROOT))))
            if (day + 1) % 10 == 0 or day + 1 == ndays:
                print(f"    day {day + 1}/{ndays}", flush=True)
    if manifest:
        pd.DataFrame(manifest).to_csv(
            OUT / "PLOT_MANIFEST.csv", index=False, encoding="utf-8-sig")
    print(f"\n[done] figures -> {OUT}")


if __name__ == "__main__":
    main()
