# -*- coding: utf-8 -*-
"""Plot the actual telemetry `value` channel per day for SMAP caches."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.dates import date2num

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.common.plots import _STATE_CMAP  # noqa: E402  (reuse colors)

BASE = ROOT / "05_SMAP_MSL/telemanom/data"
OUT = ROOT / "runs" / "sensor_daily_plots_raw"
CHANNELS = ["A-1", "A-2", "P-1", "S-1"]
CMAP = plt.matplotlib.colors.ListedColormap([
    (0.0, 0.55, 0.0, 0.10), (0.85, 0.0, 0.0, 0.18)])


def add_bg(ax, ts, y):
    x = date2num(pd.to_datetime(ts).to_numpy())
    x0, x1 = float(x[0]), float(x[-1])
    if x1 <= x0:
        x1 = x0 + 1 / 86400
    pad = 0.5 / 86400
    y0, y1 = ax.get_ylim()
    ax.imshow(np.asarray(y, np.int8)[None, :], aspect="auto",
              interpolation="nearest", extent=[x0 - pad, x1 + pad, y0, y1],
              cmap=CMAP, vmin=0, vmax=1, zorder=0)
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y0, y1)


def main():
    lab = pd.read_parquet(BASE / "labeled_anomalies.parquet").set_index("chan_id")
    for ch in CHANNELS:
        df = pd.read_parquet(BASE / "test" / f"{ch}.parquet")
        y = np.zeros(len(df), dtype=np.int8)
        seqs = lab.loc[ch, "anomaly_sequences"]
        if isinstance(seqs, str):
            seqs = ast.literal_eval(seqs)
        seqs = list(seqs) if not isinstance(seqs, np.ndarray) else seqs
        if len(seqs) == 2 and np.isscalar(seqs[0]):
            seqs = [seqs]
        for a, b in seqs:
            y[int(a):min(int(b) + 1, len(df))] = 1
        ts = pd.date_range("2000-01-01", periods=len(df), freq="60s").to_numpy()
        dates = pd.to_datetime(ts).date
        root = OUT / ch / "value"
        root.mkdir(parents=True, exist_ok=True)
        for d in sorted(pd.unique(dates)):
            idx = np.flatnonzero(dates == d)
            if not len(idx):
                continue
            fig, ax = plt.subplots(figsize=(13, 4.2))
            line, = ax.plot(ts[idx], df["value"].to_numpy()[idx],
                            color="#1f77b4", linewidth=0.8, zorder=2)
            add_bg(ax, ts[idx], y[idx])
            pos = int(y[idx].sum())
            ax.set_title(f"[{ch}] value | {d} | anomaly={pos} pts")
            ax.set_xlabel("Time")
            ax.set_ylabel("value")
            ax.grid(True, linestyle=":", linewidth=0.4, alpha=0.6)
            ax.legend(handles=[line], labels=["value"], loc="upper right",
                      fontsize=7)
            fig.autofmt_xdate()
            fig.tight_layout()
            fig.savefig(root / f"{d}.png", dpi=100)
            plt.close(fig)
        print(f"{ch}: {len(pd.unique(dates))} days")


if __name__ == "__main__":
    main()
