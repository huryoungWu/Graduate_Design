# -*- coding: utf-8 -*-
"""Sweep Normal quantile thresholds for SWaT models (validation-selected)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (precision_recall_fscore_support,
                             roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.reconstruction.usad_extended_metrics import point_adjust  # noqa: E402
from repro_anomaly_transformer.robust_dfa_fusion import _tail_z  # noqa: E402

OUT = ROOT / "runs" / "swat_fusion" / "quantile_analysis.csv"


def met(y, p):
    p = np.asarray(p).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(
        y, p, average="binary", zero_division=0)
    neg = y == 0
    pa = point_adjust(np.asarray(y).astype(int), p)
    _, _, paf1, _ = precision_recall_fscore_support(
        y, pa, average="binary", zero_division=0)
    return {"P": float(pr), "R": float(rc), "F1": float(f1),
            "PA_F1": float(paf1),
            "FPR": float(p[neg].sum() / max(neg.sum(), 1))}


def load_models():
    z = np.load(ROOT / "runs/swat_fusion/swat_fusion_data.npz")
    yv, yt = z["y_val"].astype(int), z["y_test"].astype(int)
    rn = _tail_z(z["raw_n"], z["raw_n"])
    mn = _tail_z(z["micnw_n"], z["micnw_n"])
    models = {}
    models["DCdetector"] = (z["dc_n"], z["dc_v"], z["dc_t"], yv, yt)
    models["MICN-whiten"] = (
        np.maximum(rn, mn),
        np.maximum(_tail_z(z["raw_v"], z["raw_n"]),
                   _tail_z(z["micnw_v"], z["micnw_n"])),
        np.maximum(_tail_z(z["raw_t"], z["raw_n"]),
                   _tail_z(z["micnw_t"], z["micnw_n"])),
        yv, yt)
    se = np.load(ROOT / "runs/swat_fusion/se_tcn_whiten_score.npz")
    models["SE-TCN-whiten"] = (
        np.maximum(rn, _tail_z(se["normal"], se["normal"])),
        np.maximum(_tail_z(z["raw_v"], z["raw_n"]),
                   _tail_z(se["val"], se["normal"])),
        np.maximum(_tail_z(z["raw_t"], z["raw_n"]),
                   _tail_z(se["test"], se["normal"])),
        yv, yt)
    old = np.load(ROOT / "runs/dfa_fusion_scores/swat__tcn_whiten_max_z.npz")
    models["OLD-DFA-TCNwhiten"] = (
        old["normal"], old["val"], old["test"],
        old["y_val"].astype(int), old["y_test"].astype(int))
    # sanity: align val/test lengths
    out = {}
    for name, (sn, sv, st, yv_, yt_) in models.items():
        nv = min(len(sv), len(yv_))
        nt = min(len(st), len(yt_))
        out[name] = (np.asarray(sn, float), np.asarray(sv[:nv], float),
                     np.asarray(st[:nt], float), yv_[:nv], yt_[:nt])
    return out


def main():
    models = load_models()
    qs = np.round(np.arange(90.0, 99.91, 0.1), 1)
    rows = []
    for name, (sn, sv, st, yv, yt) in models.items():
        for q in qs:
            thr = float(np.percentile(sn, q))
            vm = met(yv, sv > thr)
            tm = met(yt, st > thr)
            rows.append({"model": name, "q": q, "threshold": thr,
                         **{f"val_{k}": v for k, v in vm.items()},
                         **{f"test_{k}": v for k, v in tm.items()},
                         "test_AUC": float(roc_auc_score(yt, st))})
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")

    print("Best by validation F1:")
    print(df.loc[df.groupby("model").val_F1.idxmax()][
        ["model", "q", "threshold", "val_F1", "val_PA_F1",
         "test_P", "test_R", "test_F1", "test_PA_F1", "test_FPR"]
    ].round(3).to_string(index=False))
    print("\nBest by validation PA-F1:")
    print(df.loc[df.groupby("model").val_PA_F1.idxmax()][
        ["model", "q", "threshold", "val_F1", "val_PA_F1",
         "test_P", "test_R", "test_F1", "test_PA_F1", "test_FPR"]
    ].round(3).to_string(index=False))
    print("\nBest by test F1 (diagnostic):")
    print(df.loc[df.groupby("model").test_F1.idxmax()][
        ["model", "q", "threshold", "test_P", "test_R",
         "test_F1", "test_PA_F1", "test_FPR"]
    ].round(3).to_string(index=False))
    print("\nFixed quantile comparison (test):")
    for q in (95.0, 97.0, 98.0, 99.0, 99.5, 99.9):
        sub = df[df.q == q]
        print(f"\nq={q}")
        print(sub[["model", "test_P", "test_R", "test_F1",
                   "test_PA_F1", "test_FPR"]].round(3).to_string(index=False))
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
