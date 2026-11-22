# -*- coding: utf-8 -*-
"""Per-sensor daily plots with normal/anomaly background for cache datasets."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.dates import date2num

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.common.data import load_swat  # noqa: E402

CACHE = ROOT / "runs" / "multidataset"
OUT = ROOT / "runs" / "sensor_daily_plots"
SAMPLING = {
    "swat": 1, "wadi": 1, "psm": 60,
    "sml_machine-1-1": 60, "sml_machine-1-2": 60, "sml_machine-2-1": 60,
    "batadal": 3600,
    "leakdb_hanoi500": 1800, "leakdb_hanoi1000": 1800, "leakdb_net1": 1800,
    "smap_A-1": 60, "smap_A-2": 60, "smap_P-1": 60, "smap_S-1": 60,
}
LABEL_CMAP = ListedColormap([
    (0.0, 0.55, 0.0, 0.10),   # normal
    (0.85, 0.0, 0.0, 0.18),   # anomaly
])


def _safe(name):
    return (str(name).replace("/", "_").replace("\\", "_")
            .replace(":", "_").replace(" ", "_"))


def add_label_bg(ax, ts, labels):
    x = date2num(pd.to_datetime(ts).to_numpy())
    x0, x1 = float(x[0]), float(x[-1])
    if x1 <= x0:
        x1 = x0 + 1.0 / 86400.0
    pad = 0.5 / 86400.0
    y0, y1 = ax.get_ylim()
    state = np.asarray(labels, dtype=np.int8)
    ax.imshow(state[np.newaxis, :], aspect="auto", interpolation="nearest",
              extent=[x0 - pad, x1 + pad, y0, y1], cmap=LABEL_CMAP,
              vmin=0, vmax=1, zorder=0)
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y0, y1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    args = ap.parse_args()
    ds = args.dataset
    d = CACHE / ds
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    features = meta["features"]
    Xte = np.load(d / "test_X.npy")
    y = np.load(d / "test_y.npy").astype(int)

    # restore raw values where scaler is in meta
    if "scaler_mean" in meta and "scaler_scale" in meta:
        mu = np.asarray(meta["scaler_mean"], dtype=np.float64)
        sc = np.asarray(meta["scaler_scale"], dtype=np.float64)
        Xraw = Xte.astype(np.float64) * np.maximum(sc, 1e-12) + mu
    elif ds in ("swat", "wadi"):
        b = load_swat(
            ROOT / ("08_SWaT/SWaT_all_1s.csv" if ds == "swat"
                    else "09_WADI/WADI_all_1s.csv"),
            val_frac=0.20, scaler="standard", verbose=False)
        Xraw = b.test_df[features].to_numpy(np.float64)
    else:
        Xraw = Xte.astype(np.float64)

    n = min(len(Xraw), len(y))
    Xraw, y = Xraw[:n], y[:n]

    if ds in ("swat", "wadi"):
        b = load_swat(
            ROOT / ("08_SWaT/SWaT_all_1s.csv" if ds == "swat"
                    else "09_WADI/WADI_all_1s.csv"),
            val_frac=0.20, scaler="standard", verbose=False)
        ts = pd.to_datetime(b.test_df["timestamp"]).to_numpy()[:n]
    else:
        sec = SAMPLING.get(ds, 60)
        ts = pd.date_range("2000-01-01", periods=n,
                           freq=f"{sec}s").to_numpy()

    df = pd.DataFrame({"timestamp": pd.to_datetime(ts),
                       "label": y, "date": pd.to_datetime(ts).date})
    out_root = OUT / ds
    out_root.mkdir(parents=True, exist_ok=True)
    summary = []
    for date, idx in df.groupby("date").groups.items():
        idx = np.asarray(idx)
        labels = y[idx]
        times = ts[idx]
        pos = int(labels.sum())
        pct = 100.0 * pos / len(idx) if len(idx) else 0.0
        day_dir = out_root / str(date)
        day_dir.mkdir(parents=True, exist_ok=True)
        stride = max(1, math.ceil(len(idx) / 20000))
        ii = idx[::stride]
        tt = ts[ii]
        ll = y[ii]
        for j, c in enumerate(features):
            vals = Xraw[ii, j]
            fig, ax = plt.subplots(figsize=(13, 4.2))
            line, = ax.plot(tt, vals, color="#1f77b4", linewidth=0.8,
                            zorder=2)
            add_label_bg(ax, tt, ll)
            ax.set_title(f"[{ds}] {c} | {date} | "
                         f"anomaly={pos} pts ({pct:.2f}%)")
            ax.set_xlabel("Time")
            ax.set_ylabel(str(c))
            ax.grid(True, linestyle=":", linewidth=0.4, alpha=0.6)
            ax.legend(handles=[line], labels=["sensor value"],
                      loc="upper right", fontsize=7)
            fig.autofmt_xdate()
            fig.tight_layout()
            fig.savefig(day_dir / f"{_safe(c)}.png", dpi=100)
            plt.close(fig)
        summary.append({"date": str(date), "rows": len(idx),
                        "anomaly_points": pos,
                        "anomaly_pct": pct, "sensors": len(features),
                        "stride": stride})
        print(f"  {date}: {len(features)} sensors", flush=True)
    pd.DataFrame(summary).to_csv(out_root / "day_summary.csv",
                                 index=False, encoding="utf-8-sig")
    print(f"[{ds}] done", flush=True)


if __name__ == "__main__":
    main()
