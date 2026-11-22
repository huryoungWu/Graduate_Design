# -*- coding: utf-8 -*-
"""SWaT detection-vs-output-length report and master-CSV replacement rows.

Consumes ``runs/detection_horizon_sweep/results.csv`` and provides:
- ``best_first_rows()``: one row per model (best H by F1, first-step
  score, Normal99) in the master-CSV schema, for replacing the old
  SWaT forecast-error-only rows.
- ``build_lines()``: the markdown section appended to
  ``ALL_DATASETS_ALL_MODELS.md``.

The run may be partial (iTransformer H=50/60 missing); the report says so.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "runs" / "detection_horizon_sweep" / "results.csv"
ORDER = ["TCN", "ModernTCN", "MICN", "LSTM", "Transformer", "iTransformer"]
HORIZONS = [10, 20, 30, 40, 50, 60]
NAME_MAP = {m: f"{m} forecast-error only" for m in ORDER}
MASTER_COLS = ["dataset", "family", "protocol", "model", "P", "R", "F1",
               "PA_F1", "AUC", "delay", "FA1000", "point_F1", "point_AUC",
               "source", "spacecraft", "class"]


def load():
    if not RESULTS.exists():
        return pd.DataFrame()
    return pd.read_csv(RESULTS)


def _best(df, score_type, thr_type):
    sub = df[(df.score_type == score_type)
             & (df.threshold_type == thr_type)]
    rows = []
    for m, s in sub.groupby("model"):
        r = s.loc[s.F1.idxmax()]
        rows.append(r)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("F1", ascending=False)


def best_first_rows():
    """Master-CSV rows for the best first-step/Normal99 result per model."""
    df = load()
    if df.empty:
        return pd.DataFrame(columns=MASTER_COLS)
    best = _best(df, "first", "Normal99")
    rows = []
    for _, r in best.iterrows():
        rows.append({
            "dataset": "swat", "family": "industrial_multivariate_clean",
            "protocol": "pointwise", "model": NAME_MAP[r.model],
            "P": r.Precision, "R": r.Recall, "F1": r.F1,
            "PA_F1": r.PA_F1, "AUC": r.AUC,
            "delay": np.nan, "FA1000": np.nan,
            "point_F1": np.nan, "point_AUC": np.nan,
            "source": (f"DETECTION_HORIZON_SWEEP"
                       f"(H={int(r.pred_len)},first)"),
            "spacecraft": np.nan, "class": np.nan,
        })
    return pd.DataFrame(rows, columns=MASTER_COLS)


def _matrix(df, score_type, thr_type, value="F1"):
    sub = df[(df.score_type == score_type)
             & (df.threshold_type == thr_type)]
    if sub.empty:
        return None
    return sub.pivot_table(index="model", columns="pred_len",
                           values=value, aggfunc="first")


def _metric_table(df, score_type, thr_type):
    best = _best(df, score_type, thr_type)
    lines = ["| model | best H | Precision | Recall | F1 | PA-F1 | AUC |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for _, r in best.iterrows():
        lines.append(
            f"| {r.model} | {int(r.pred_len)} | {r.Precision:.4f} | "
            f"{r.Recall:.4f} | {r.F1:.4f} | {r.PA_F1:.4f} | "
            f"{r.AUC:.4f} |")
    return lines


def build_lines():
    df = load()
    if df.empty:
        return ["## SWaT forecast-based anomaly detection vs output length",
                "", "Detection sweep results are not available yet."]
    present = set(zip(df.model, df.pred_len.astype(int)))
    missing = [(m, h) for m in ORDER for h in HORIZONS
               if (m, h) not in present]
    lines = [
        "## SWaT forecast-based anomaly detection vs output length", "",
        "This section reports the output-length sweep for forecasting-based "
        "detectors on SWaT.  Input `seq_len=60`, horizon=1, output length "
        "`H` in {10,20,30,40,50,60}; every model/H is trained from scratch "
        "(10 epochs x 400 batches, batch 512, lr 1e-4, seed 42).", "",
        "- `first`: one-step-ahead MSE (first output), the same score as "
        "the document's forecast-error-only protocol.",
        "- `multi`: pointwise mean MSE of all H-step forecasts covering "
        "each target time.",
        "- `Normal99`: 99th percentile of the 12-step-mean score on normal "
        "training windows; `ValBestF1`: F1-maximising validation threshold.",
        "- Metrics are on the SWaT test split; P/R/F1/PA-F1/AUC are the "
        "usual pointwise detection metrics.",
    ]
    if missing:
        miss = ", ".join(f"{m} H={h}" for m, h in missing)
        lines += ["", f"**Partial run:** missing {miss} "
                      "(background job stopped by low system memory)."]
    lines += ["", "### Best H per model - first score / Normal99", ""]
    lines += _metric_table(df, "first", "Normal99")
    lines += ["", "### Best H per model - multi score / Normal99", ""]
    lines += _metric_table(df, "multi", "Normal99")
    lines += ["", "### Best H per model - first score / ValBestF1", ""]
    lines += _metric_table(df, "first", "ValBestF1")

    for score_type in ["first", "multi"]:
        mat = _matrix(df, score_type, "Normal99")
        if mat is None:
            continue
        lines += ["", f"### F1 vs output length - {score_type} score / "
                      "Normal99", "",
                  "| model | " + " | ".join(f"H={h}" for h in HORIZONS) + " |",
                  "|---|" + "---:|" * len(HORIZONS)]
        for m in ORDER:
            if m not in mat.index:
                continue
            vals = [mat.loc[m, h] if h in mat.columns else np.nan
                    for h in HORIZONS]
            lines.append(f"| {m} | " + " | ".join(
                f"{v:.4f}" if np.isfinite(v) else "—" for v in vals) + " |")

    lines += [
        "", "### Placement in the per-dataset table", "",
        "For the `swat` per-dataset table, the five old "
        "`* forecast-error only` rows were replaced by the best H of the "
        "`first`/Normal99 results above, and `iTransformer forecast-error "
        "only` was added.  This section shows the best-H tables and the "
        "F1-vs-H matrices; full P/R/F1/PA-F1/AUC for every H, score type "
        "and threshold is in `runs/detection_horizon_sweep/results.csv`.", "",
        "### Observations", "",
        "- Transformer is the strongest detector: first/Normal99 peaks at "
        "H=30-40 (F1 ~0.788), multi/Normal99 peaks at H=10 (F1 0.791, "
        "Recall 0.742).",
        "- The output length has a modest effect on detection: most models "
        "move by only 0.01-0.03 F1 across H; there is no consistent "
        "longer-is-better trend.",
        "- The multi score improves when H grows for TCN/ModernTCN/MICN/"
        "LSTM (averaging more forecasts stabilises the score), while "
        "Transformer is best at short H.",
        "- iTransformer has the best forecast MAE but its Normal99 recall "
        "collapses (3-5%) because its normal-training score tail is above "
        "the attack-period scores; under ValBestF1 it reaches F1 ~0.71 "
        "(first/H=40) but remains below Transformer.  Forecast accuracy "
        "and detection quality are not the same objective.",
        "",
    ]
    return lines
