# -*- coding: utf-8 -*-
"""Plot SWaT DCdetector daily anomaly-score images with four-color background."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score,
                             precision_recall_fscore_support,
                             roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.common.data import load_swat  # noqa: E402
from models.common.plots import plot_score_daily  # noqa: E402
from models.reconstruction.usad_extended_metrics import point_adjust  # noqa: E402

DATA = ROOT / "runs" / "swat_fusion" / "swat_fusion_data.npz"
OUT = ROOT / "runs" / "swat_fusion" / "dc_daily_plots"


def main():
    z = np.load(DATA)
    score = z["dc_t"].astype(np.float64)
    y = z["y_test"].astype(int)
    b = load_swat(ROOT / "08_SWaT/SWaT_all_1s.csv", val_frac=0.20,
                  scaler="standard", verbose=False)
    ts = pd.to_datetime(b.test_df["timestamp"]).to_numpy()[71:]
    n = min(len(ts), len(score), len(y))
    ts, score, y = ts[:n], score[:n], y[:n]

    thr = float(np.percentile(z["dc_n"], 99))
    pred = (score > thr).astype(int)
    tp = (pred == 1) & (y == 1)
    fp = (pred == 1) & (y == 0)
    fn = (pred == 0) & (y == 1)
    tn = (pred == 0) & (y == 0)

    p, r, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0)
    pa = point_adjust(y, pred)
    _, _, paf1, _ = precision_recall_fscore_support(
        y, pa, average="binary", zero_division=0)
    print(f"DCdetector Normal99: P={p:.4f} R={r:.4f} F1={f1:.4f} "
          f"PA-F1={paf1:.4f} AUC={roc_auc_score(y, score):.4f}")

    plot_score_daily(
        timestamps=ts, score=score, labels=y,
        tp=tp, fp=fp, fn=fn, threshold=thr,
        out_dir=str(OUT), model_name="DCdetector",
        score_name="DC contrastive score (Normal99)", tn=tn)
    print("saved daily plots to", OUT)

    # daily summary
    df = pd.DataFrame({"timestamp": ts, "label": y, "score": score,
                       "pred": pred, "tp": tp, "fp": fp, "fn": fn,
                       "tn": tn})
    df["date"] = df["timestamp"].dt.date
    rows = []
    for d, g in df.groupby("date"):
        yy, pp = g["label"].to_numpy(), g["pred"].to_numpy()
        p_, r_, f_, _ = precision_recall_fscore_support(
            yy, pp, average="binary", zero_division=0)
        rows.append({"date": str(d), "rows": len(g),
                     "positives": int(yy.sum()),
                     "TP": int(g.tp.sum()), "FP": int(g.fp.sum()),
                     "FN": int(g.fn.sum()), "TN": int(g.tn.sum()),
                     "P": p_, "R": r_, "F1": f_})
    pd.DataFrame(rows).to_csv(OUT / "daily_summary.csv",
                              index=False, encoding="utf-8-sig")
    print("saved daily_summary.csv")


if __name__ == "__main__":
    main()
