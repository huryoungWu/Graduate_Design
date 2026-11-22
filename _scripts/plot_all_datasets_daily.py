# -*- coding: utf-8 -*-
"""Plot daily four-color anomaly-score images for four models on one dataset."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (precision_recall_fscore_support,
                             roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.common.data import load_swat  # noqa: E402
from models.common.plots import plot_score_daily  # noqa: E402
from models.reconstruction.usad_extended_metrics import point_adjust  # noqa: E402
from repro_anomaly_transformer.robust_dfa_fusion import _tail_z  # noqa: E402

SCORES = ROOT / "runs" / "all_daily_scores"
OLD = ROOT / "runs" / "dfa_fusion_scores"
OUT = ROOT / "runs" / "all_daily_plots"
SAMPLING = {
    "swat": 1, "wadi": 1, "psm": 60,
    "sml_machine-1-1": 60, "sml_machine-1-2": 60, "sml_machine-2-1": 60,
    "batadal": 3600,
    "battledim_2018": 300, "battledim_2019": 300,
    "leakdb_hanoi500": 1800, "leakdb_hanoi1000": 1800, "leakdb_net1": 1800,
    "smap_A-1": 60, "smap_A-2": 60, "smap_P-1": 60, "smap_S-1": 60,
}


def timestamps_for(ds, n):
    if ds in ("swat", "wadi"):
        b = load_swat(ROOT / f"0{8 if ds == 'swat' else 9}_{ds.upper() if ds != 'swat' else 'SWaT'}/"
                      f"{'SWaT' if ds == 'swat' else 'WADI'}_all_1s.csv",
                      val_frac=0.20, scaler="standard", verbose=False)
        ts = pd.to_datetime(b.test_df["timestamp"]).to_numpy()[71:]
        if len(ts) >= n:
            return ts[:n]
    sec = SAMPLING.get(ds, 60)
    return pd.date_range("2000-01-01", periods=n, freq=f"{sec}s").to_numpy()


def met(y, s, thr):
    pred = (s > thr).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0)
    neg = y == 0
    pa = point_adjust(y, pred)
    _, _, paf1, _ = precision_recall_fscore_support(
        y, pa, average="binary", zero_division=0)
    return {"P": float(p), "R": float(r), "F1": float(f1),
            "PA": float(paf1),
            "FPR": float(pred[neg].sum() / max(neg.sum(), 1)),
            "AUC": float(roc_auc_score(y, s)) if len(np.unique(y)) > 1
            else float("nan"),
            "tp": (pred == 1) & (y == 1),
            "fp": (pred == 1) & (y == 0),
            "fn": (pred == 0) & (y == 1),
            "tn": (pred == 0) & (y == 0), "pred": pred}


def save_summary(out_dir, ts, y, m):
    df = pd.DataFrame({"date": pd.to_datetime(ts).date, "label": y,
                       "pred": m["pred"], "tp": m["tp"], "fp": m["fp"],
                       "fn": m["fn"], "tn": m["tn"]})
    rows = []
    for d, g in df.groupby("date"):
        yy, pp = g.label.to_numpy(), g.pred.to_numpy()
        p_, r_, f_, _ = precision_recall_fscore_support(
            yy, pp, average="binary", zero_division=0)
        rows.append({"date": str(d), "rows": len(g),
                     "positives": int(yy.sum()),
                     "TP": int(g.tp.sum()), "FP": int(g.fp.sum()),
                     "FN": int(g.fn.sum()), "TN": int(g.tn.sum()),
                     "P": p_, "R": r_, "F1": f_})
    pd.DataFrame(rows).to_csv(out_dir / "daily_summary.csv",
                              index=False, encoding="utf-8-sig")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    args = ap.parse_args()
    ds = args.dataset
    z = np.load(SCORES / f"{ds}.npz")
    y = z["y_test"].astype(int)
    n = len(y)
    ts = timestamps_for(ds, n)[:n]

    rn = _tail_z(z["raw_n"], z["raw_n"])
    rt = _tail_z(z["raw_t"], z["raw_n"])
    mn = _tail_z(z["micnw_n"], z["micnw_n"])
    mt = _tail_z(z["micnw_t"], z["micnw_n"])
    sn = _tail_z(z["setcnw_n"], z["setcnw_n"])
    st = _tail_z(z["setcnw_t"], z["setcnw_n"])
    models = {
        "DCdetector": (z["dc_n"], z["dc_t"]),
        "MICN-whiten-fusion": (np.maximum(rn, mn), np.maximum(rt, mt)),
        "SE-TCN-whiten-fusion": (np.maximum(rn, sn), np.maximum(rt, st)),
    }
    # OLD-DFA from saved old fusion score
    p = OLD / f"{ds}__tcn_whiten_max_z.npz"
    if p.exists():
        old = np.load(p)
        no = min(len(old["test"]), n)
        models["OLD-DFA-TCNwhiten"] = (old["normal"], old["test"][:no])
    for name, (sn_, st_) in models.items():
        m = min(len(st_), len(y), len(ts))
        s_t, y_t, t_t = st_[:m], y[:m], ts[:m]
        thr = float(np.percentile(sn_, 99))
        mm = met(y_t, s_t, thr)
        out_dir = OUT / ds / name
        out_dir.mkdir(parents=True, exist_ok=True)
        plot_score_daily(
            timestamps=t_t, score=s_t, labels=y_t,
            tp=mm["tp"], fp=mm["fp"], fn=mm["fn"], threshold=thr,
            out_dir=str(out_dir), model_name=f"{ds} {name}",
            score_name="anomaly score (Normal99)", tn=mm["tn"])
        save_summary(out_dir, t_t, y_t, mm)
        print(f"{ds} {name}: P={mm['P']:.3f} R={mm['R']:.3f} "
              f"F1={mm['F1']:.3f} PA={mm['PA']:.3f} FPR={mm['FPR']:.3f}",
              flush=True)


if __name__ == "__main__":
    main()
