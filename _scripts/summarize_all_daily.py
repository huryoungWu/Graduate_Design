# -*- coding: utf-8 -*-
"""Summarize overall metrics and image counts for all daily plots."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (precision_recall_fscore_support,
                             roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "runs" / "all_daily_scores"
PLOTS = ROOT / "runs" / "all_daily_plots"
OLD = ROOT / "runs" / "dfa_fusion_scores"
OUT = PLOTS / "OVERALL_METRICS.csv"

import sys
sys.path.insert(0, str(ROOT))
from models.reconstruction.usad_extended_metrics import point_adjust  # noqa: E402
from repro_anomaly_transformer.robust_dfa_fusion import _tail_z  # noqa: E402

DATASETS = ["smap_A-1", "smap_A-2", "smap_P-1", "smap_S-1", "batadal",
            "battledim_2018", "battledim_2019", "leakdb_hanoi500",
            "leakdb_hanoi1000", "leakdb_net1", "psm", "sml_machine-1-1",
            "sml_machine-1-2", "sml_machine-2-1", "swat", "wadi"]
MODELS = ["DCdetector", "MICN-whiten-fusion", "SE-TCN-whiten-fusion",
          "OLD-DFA-TCNwhiten"]


def met(y, s, thr):
    pred = (s > thr).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0)
    neg = y == 0
    pa = point_adjust(y, pred)
    _, _, paf1, _ = precision_recall_fscore_support(
        y, pa, average="binary", zero_division=0)
    auc = (float(roc_auc_score(y, s)) if len(np.unique(y)) > 1
           else float("nan"))
    return p, r, f1, paf1, float(pred[neg].sum() / max(neg.sum(), 1)), auc


def main():
    rows = []
    for ds in DATASETS:
        p = SCORES / f"{ds}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        y = z["y_test"].astype(int)
        rn = _tail_z(z["raw_n"], z["raw_n"])
        rt = _tail_z(z["raw_t"], z["raw_n"])
        mn = _tail_z(z["micnw_n"], z["micnw_n"])
        mt = _tail_z(z["micnw_t"], z["micnw_n"])
        sn = _tail_z(z["setcnw_n"], z["setcnw_n"])
        st = _tail_z(z["setcnw_t"], z["setcnw_n"])
        scores = {
            "DCdetector": (z["dc_n"], z["dc_t"]),
            "MICN-whiten-fusion": (np.maximum(rn, mn), np.maximum(rt, mt)),
            "SE-TCN-whiten-fusion": (np.maximum(rn, sn), np.maximum(rt, st)),
        }
        oldp = OLD / f"{ds}__tcn_whiten_max_z.npz"
        if oldp.exists():
            o = np.load(oldp)
            scores["OLD-DFA-TCNwhiten"] = (o["normal"], o["test"])
        for m in MODELS:
            if m not in scores:
                continue
            sn_, st_ = scores[m]
            n = min(len(st_), len(y))
            s, yy = st_[:n], y[:n]
            thr = float(np.percentile(sn_, 99))
            p_, r_, f1_, pa_, fpr_, auc_ = met(yy, s, thr)
            d = PLOTS / ds / m
            nimg = len(list(d.glob("*_anomaly_score.png"))) if d.exists() else 0
            rows.append({"dataset": ds, "model": m, "threshold": thr,
                         "P": p_, "R": r_, "F1": f1_, "PA_F1": pa_,
                         "FPR": fpr_, "AUC": auc_, "images": nimg})
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(out.round(3).to_string(index=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
