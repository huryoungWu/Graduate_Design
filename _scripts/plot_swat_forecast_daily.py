# -*- coding: utf-8 -*-
"""Forecasting detectors on SWaT: daily true-vs-prediction curves.

For every saved forecasting model (TCN / ModernTCN / MICN / LSTM /
Transformer / iTransformer), run one-step-ahead inference over the full
SWaT series and
draw one PNG per channel per calendar day.  Plot style follows
``plot_swat_daily_channels.py``: green/red label background, 5 s stride for
continuous channels, 1 s step for discrete channels, hourly x-axis.

Output::

    SWaT_Forecast_Daily_Plots/
        TCN/
            2015-12-22/
                FIT101.png
                ...
                day_summary.csv
        ModernTCN/
        ...
        forecast_daily_metrics.csv
        forecast_model_daily_summary.csv
        forecast_model_split_summary.csv
        README.txt

Run:
    python -I _scripts/plot_swat_forecast_daily.py
    python -I _scripts/plot_swat_forecast_daily.py --models MICN --days 2015-12-29
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.common.config import resolve_device  # noqa: E402
from models.forecasting.itransformer import (  # noqa: E402
    build_model as build_itransformer,
)
from models.forecasting.lstm import build_model as build_lstm  # noqa: E402
from models.forecasting.micn import build_model as build_micn  # noqa: E402
from models.forecasting.moderntcn import (  # noqa: E402
    build_model as build_moderntcn,
)
from models.forecasting.tcn import build_model as build_tcn  # noqa: E402
from models.forecasting.transformer import (  # noqa: E402
    build_model as build_transformer,
)
from plot_swat_daily_channels import (  # noqa: E402
    CONTINUOUS_STRIDE,
    add_label_background,
    format_period_title,
    is_discrete_channel,
)

CSV_PATH = ROOT / "08_SWaT" / "SWaT_all_1s.csv"
RUN_ROOT = ROOT / "runs"
OUT_ROOT = ROOT / "SWaT_Forecast_Daily_Plots"
DPI = 120
FIGSIZE = (13, 4.8)
plt.rcParams["agg.path.chunksize"] = 10000

MODELS = {
    "TCN": ("tcn_swat", build_tcn),
    "ModernTCN": ("moderntcn_swat", build_moderntcn),
    "MICN": ("micn_swat", build_micn),
    "LSTM": ("lstm_swat", build_lstm),
    "Transformer": ("transformer_swat", build_transformer),
    "iTransformer": ("itransformer_swat", build_itransformer),
}
MODEL_ORDER = ["TCN", "ModernTCN", "MICN", "LSTM", "Transformer",
               "iTransformer"]


def load_series():
    """Load the full SWaT series and the shared forecast preprocessing."""
    meta = json.loads(
        (RUN_ROOT / "tcn_swat" / "meta.json").read_text(encoding="utf-8"))
    cols = list(meta["channels"])
    seq_len = int(meta["seq_len"])
    pred_len = int(meta["pred_len"])
    split_idx = int(meta["split"]["split_idx"])
    val_end = int(meta["split"]["val_end"])

    df = pd.read_csv(CSV_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"missing channels in CSV: {missing}")

    df[cols] = df[cols].ffill().fillna(0)
    x_raw = df[cols].to_numpy(np.float32)
    labels = df["label"].to_numpy(np.int64)
    periods = df["period"].astype(str).str.strip().str.lower().to_numpy()
    timestamps = df["timestamp"].to_numpy()

    mean = np.asarray(meta["scaler"]["mean"], dtype=np.float64)
    scale = np.asarray(meta["scaler"]["scale"], dtype=np.float64)
    x = ((x_raw.astype(np.float64) - mean) / scale).astype(np.float32)
    return {
        "meta": meta, "cols": cols, "seq_len": seq_len,
        "pred_len": pred_len, "split_idx": split_idx, "val_end": val_end,
        "x": x, "x_raw": x_raw, "labels": labels,
        "periods": periods, "timestamps": timestamps, "mean": mean,
        "scale": scale,
    }


@torch.inference_mode()
def predict_full(model, x, seq_len, device, batch=4096, name=""):
    """One-step predictions for every target row (target index = start+seq_len)."""
    n = len(x) - seq_len
    view = np.lib.stride_tricks.sliding_window_view(x, seq_len, axis=0)
    view = view[:n].transpose(0, 2, 1)          # (n, seq_len, C)
    out = np.empty((n, x.shape[1]), dtype=np.float32)
    t0 = time.time()
    for s in range(0, n, batch):
        e = min(s + batch, n)
        xb = torch.from_numpy(
            np.ascontiguousarray(view[s:e])).to(device)
        out[s:e] = model(xb)[:, 0, :].cpu().numpy()
        if s and s % (batch * 50) == 0:
            print(f"    {name}: {e:,}/{n:,} windows "
                  f"({time.time() - t0:.1f}s)", flush=True)
    print(f"    {name}: {n:,} windows in {time.time() - t0:.1f}s",
          flush=True)
    return out


def split_label(indexes, split_idx, val_end):
    parts = []
    if (indexes < split_idx).any():
        parts.append("train")
    if ((indexes >= split_idx) & (indexes < val_end)).any():
        parts.append("val")
    if (indexes >= val_end).any():
        parts.append("test")
    return "+".join(parts)


def plot_channel(path, ts, y_true, y_pred, labels, period, model, date,
                 channel, split, mae, rmse):
    discrete = is_discrete_channel(pd.Series(y_true))
    stride = 1 if discrete else CONTINUOUS_STRIDE
    drawstyle = "steps-post" if discrete else "default"

    t = ts[::stride]
    yt = y_true[::stride]
    yp = y_pred[::stride]

    fig, ax = plt.subplots(figsize=FIGSIZE)
    line_true, = ax.plot(
        t, yt, color="#1f77b4", linewidth=0.9, drawstyle=drawstyle,
        label="true", zorder=3)
    line_pred, = ax.plot(
        t, yp, color="#ff7f0e", linewidth=0.9, linestyle="--",
        drawstyle=drawstyle, alpha=0.95, label="pred (t+1)", zorder=4)

    ax.set_xlim(ts[0], ts[-1])
    add_label_background(ax, ts, labels)

    n1 = int(labels.sum())
    pct = 100.0 * n1 / len(labels) if len(labels) else 0.0
    split_txt = split + (" (in-sample)" if split == "train" else "")
    ax.set_title(
        f"SWaT {date} | {model} | {channel} | "
        f"MAE={mae:.4g} RMSE={rmse:.4g} | "
        f"anomaly={n1}s ({pct:.1f}%) | {format_period_title(period)} | "
        f"{split_txt}", fontsize=9.5, pad=6)
    ax.set_ylabel(channel, fontsize=9)
    ax.set_xlabel("time of day", fontsize=9)
    ax.grid(alpha=0.22)
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.tick_params(axis="x", labelsize=8)

    handles = [
        line_true, line_pred,
        Patch(facecolor=(0.0, 0.55, 0.0, 0.30), edgecolor="none",
              label="normal (label=0)"),
        Patch(facecolor=(0.85, 0.0, 0.0, 0.35), edgecolor="none",
              label="anomaly (label=1)"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=7,
              ncol=2, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=MODEL_ORDER,
                    choices=MODEL_ORDER)
    ap.add_argument("--days", nargs="*", default=None,
                    help="dates to plot, e.g. 2015-12-29 2016-01-01")
    ap.add_argument("--channels", nargs="*", default=None,
                    help="channel names to plot (default: all)")
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--out-dir", default=str(OUT_ROOT))
    args = ap.parse_args()

    data = load_series()
    cols = data["cols"]
    seq_len = data["seq_len"]
    split_idx, val_end = data["split_idx"], data["val_end"]
    x, x_raw = data["x"], data["x_raw"]
    labels_all = data["labels"][seq_len:]
    periods_all = data["periods"][seq_len:]
    ts_all = data["timestamps"][seq_len:]
    true_all = x_raw[seq_len:]
    target_index = np.arange(seq_len, len(x))
    dates_all = pd.to_datetime(ts_all).date

    days = sorted(pd.unique(dates_all))
    if args.days:
        wanted = {str(pd.Timestamp(d).date()) for d in args.days}
        days = [d for d in days if str(d) in wanted]
        missing = wanted - {str(d) for d in days}
        if missing:
            raise SystemExit(f"days not found: {sorted(missing)}")

    channels = list(cols)
    if args.channels:
        missing = [c for c in args.channels if c not in cols]
        if missing:
            raise SystemExit(f"channels not found: {missing}")
        channels = list(args.channels)

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    device = resolve_device("auto")
    print(f"device={device} | rows={len(x):,} | seq_len={seq_len} | "
          f"days={len(days)} | channels={len(channels)}", flush=True)

    all_rows = []
    for model_name in args.models:
        prefix, builder = MODELS[model_name]
        meta = json.loads(
            (RUN_ROOT / prefix / "meta.json").read_text(encoding="utf-8"))
        if list(meta["channels"]) != cols:
            raise ValueError(f"{model_name}: channel order differs")
        model = builder(len(cols), seq_len, data["pred_len"]).to(device)
        model.load_state_dict(torch.load(
            RUN_ROOT / prefix / "model.pt", map_location=device))
        model.eval()
        print(f"[{model_name}] {prefix} loaded", flush=True)

        pred_std = predict_full(
            model, x, seq_len, device, batch=args.batch, name=model_name)
        pred_raw = pred_std.astype(np.float64) * data["scale"] + data["mean"]
        del model, pred_std
        if device.type == "cuda":
            torch.cuda.empty_cache()

        model_rows = []
        for day in days:
            day_mask = dates_all == day
            idx = np.flatnonzero(day_mask)
            day_ts = ts_all[idx]
            day_true = true_all[idx].astype(np.float64)
            day_pred = pred_raw[idx]
            day_labels = labels_all[idx]
            day_periods = periods_all[idx]
            day_split = split_label(target_index[idx], split_idx, val_end)

            day_dir = out_root / model_name / str(day)
            day_dir.mkdir(parents=True, exist_ok=True)
            print(f"  [{model_name}] {day} | {len(idx)}s | "
                  f"{day_split} | {len(channels)} channels", flush=True)

            rows = []
            for j, ch in enumerate(channels):
                jj = cols.index(ch)
                yt = day_true[:, jj]
                yp = day_pred[:, jj]
                err = yp - yt
                mae = float(np.mean(np.abs(err)))
                rmse = float(np.sqrt(np.mean(err ** 2)))
                rng = float(yt.max() - yt.min())
                nmae = mae / rng if rng > 1e-12 else float("nan")
                mask = np.abs(yt) > 1e-8
                mape = (float(np.mean(np.abs(err[mask]) / np.abs(yt[mask])) * 100)
                        if mask.any() else float("nan"))
                plot_channel(
                    day_dir / f"{ch}.png", day_ts, yt, yp, day_labels,
                    day_periods, model_name, day, ch, day_split, mae, rmse)
                rows.append({
                    "model": model_name, "date": str(day), "channel": ch,
                    "rows": len(idx), "split": day_split,
                    "label1_seconds": int(day_labels.sum()),
                    "label1_pct": 100.0 * float(day_labels.mean()),
                    "MAE": mae, "RMSE": rmse, "nMAE": nmae,
                    "MAPE_pct": mape,
                })
            df_day = pd.DataFrame(rows)
            df_day.to_csv(day_dir / "day_summary.csv", index=False,
                          encoding="utf-8-sig")
            model_rows.append(df_day)

        df_model = pd.concat(model_rows, ignore_index=True)
        df_model.to_csv(out_root / f"{model_name}_daily_metrics.csv",
                        index=False, encoding="utf-8-sig")
        all_rows.append(df_model)

    # Rebuild the combined tables from every per-model CSV already on disk,
    # so that re-running a subset of models does not drop the others.
    frames = []
    for name in MODEL_ORDER:
        p = out_root / f"{name}_daily_metrics.csv"
        if p.exists():
            frames.append(pd.read_csv(p))
    if not frames:
        frames = all_rows
    df_all = pd.concat(frames, ignore_index=True)
    df_all.to_csv(out_root / "forecast_daily_metrics.csv", index=False,
                  encoding="utf-8-sig")

    daily = (df_all.groupby(["model", "date", "split"], as_index=False)
             .agg(rows=("rows", "max"),
                  label1_seconds=("label1_seconds", "max"),
                  mean_MAE=("MAE", "mean"),
                  mean_RMSE=("RMSE", "mean"),
                  median_nMAE=("nMAE", "median")))
    daily.to_csv(out_root / "forecast_model_daily_summary.csv",
                 index=False, encoding="utf-8-sig")

    by_split = (df_all.groupby(["model", "split"], as_index=False)
                .agg(days=("date", "nunique"),
                     channels=("channel", "nunique"),
                     mean_MAE=("MAE", "mean"),
                     mean_RMSE=("RMSE", "mean"),
                     median_nMAE=("nMAE", "median")))
    by_split.to_csv(out_root / "forecast_model_split_summary.csv",
                    index=False, encoding="utf-8-sig")

    readme = """SWaT forecasting detectors: daily true-vs-prediction curves
=================================================================

Structure:
    <model>/<date>/<channel>.png       one plot per model/day/channel
    <model>/<date>/day_summary.csv     MAE/RMSE/nMAE/MAPE per channel
    forecast_daily_metrics.csv         all model/day/channel rows
    forecast_model_daily_summary.csv   daily mean MAE/RMSE + median nMAE
    forecast_model_split_summary.csv   same, grouped by train/val/test

Models: TCN, ModernTCN, MICN, LSTM, Transformer, iTransformer (one-step
forecast, seq_len=60, checkpoints from runs/<model>_swat/model.pt).

Curves:
    solid blue  = true value
    dashed orange = one-step prediction (t+1)
    green background = label 0 (normal)
    red background   = label 1 (anomaly)

Notes:
    - Continuous channels are drawn every 5 s; discrete channels keep the
      1 s step, matching plot_swat_daily_channels.py.
    - Predictions are produced for the full series, so days before
      2015-12-28 10:00 are in-sample ("train"); val/test days are
      out-of-sample. The split is shown in each title and CSV.
    - MAE/RMSE are in original sensor units; nMAE divides MAE by the daily
      true range; MAPE is NaN when the true value is all zero.
"""
    (out_root / "README.txt").write_text(readme, encoding="utf-8")
    print(f"\nDone. Output: {out_root}")
    print(f"  {len(df_all)} model/day/channel rows")
    test = df_all[df_all["split"] == "test"]
    print(test.groupby("model")[["MAE", "nMAE"]]
          .agg(["mean", "median"]).round(4).to_string())


if __name__ == "__main__":
    main()
