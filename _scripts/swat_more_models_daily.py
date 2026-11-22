# -*- coding: utf-8 -*-
"""Run the five requested SWaT DFA/MICN/SE-TCN models and daily plots."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import (precision_recall_fscore_support,
                             roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.common.config import resolve_device  # noqa: E402
from models.common.data import load_swat  # noqa: E402
from models.common.plots import plot_score_daily  # noqa: E402
from models.reconstruction.usad_extended_metrics import point_adjust  # noqa: E402
from repro_anomaly_transformer.backbone_compare import (  # noqa: E402
    extract_latent, train_model,
)
from repro_anomaly_transformer.robust_dfa_fusion import (  # noqa: E402
    FIT_N, _clip_train, _copod_scores, _fit_copod, _prep_tcn,
    _prep_tcn_normal, _tail_z,
)

CACHE = ROOT / "runs" / "multidataset" / "swat"
FUSION = ROOT / "runs" / "swat_fusion" / "swat_fusion_data.npz"
OLD = ROOT / "runs" / "dfa_fusion_scores" / "swat__tcn_whiten_max_z.npz"
SE = ROOT / "runs" / "swat_fusion" / "se_tcn_whiten_score.npz"
OUT = ROOT / "runs" / "swat_fusion" / "daily_plots"


def ensure_se_tcn(device):
    if SE.exists():
        return np.load(SE)
    Xtr = np.load(CACHE / "train_X.npy")
    Xv = np.load(CACHE / "val_X.npy")
    Xt = np.load(CACHE / "test_X.npy")
    Xtr_c, Xv_c, Xt_c = _clip_train(Xtr, Xv, Xt)
    model, _ = train_model("SE-TCN", Xtr_c, device, epochs=10,
                           max_batches=800)
    Ftr = extract_latent("SE-TCN", model, Xtr_c, device)
    Fv = extract_latent("SE-TCN", model, Xv_c, device)
    Ft = extract_latent("SE-TCN", model, Xt_c, device)
    del model
    torch.cuda.empty_cache() if device.type == "cuda" else None
    idx = np.random.RandomState(42).choice(
        len(Ftr), min(FIT_N, len(Ftr)), replace=False)
    pca = PCA(n_components=32, whiten=True, random_state=42).fit(Ftr[idx])
    Fw, Fvw, Ftw = pca.transform(Ftr), pca.transform(Fv), pca.transform(Ft)
    lo = np.quantile(Fw, 0.001, axis=0)
    hi = np.quantile(Fw, 0.999, axis=0)
    Fw, Fvw, Ftw = np.clip(Fw, lo, hi), np.clip(Fvw, lo, hi), np.clip(Ftw, lo, hi)
    m, _ = _fit_copod(Fw)
    sn = _copod_scores(m, Fw)
    sv = _copod_scores(m, Fvw)
    st = _copod_scores(m, Ftw)
    out = {
        "normal": _prep_tcn_normal(sn),
        "val": _prep_tcn(sv, np.load(CACHE / "val_y.npy"))[0],
        "test": _prep_tcn(st, np.load(CACHE / "test_y.npy"))[0],
    }
    np.savez_compressed(SE, **out)
    return np.load(SE)


def fused_metrics(score_n, score_t, y, name):
    thr = float(np.percentile(score_n, 99))
    pred = (score_t > thr).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0)
    pa = point_adjust(y, pred)
    _, _, paf1, _ = precision_recall_fscore_support(
        y, pa, average="binary", zero_division=0)
    m = {"P": float(p), "R": float(r), "F1": float(f1),
         "PA_F1": float(paf1), "AUC": float(roc_auc_score(y, score_t)),
         "thr": thr}
    print(f"{name}: P={p:.4f} R={r:.4f} F1={f1:.4f} "
          f"PA={paf1:.4f} AUC={m['AUC']:.4f} thr={thr:.4f}")
    return m, pred


def plot(name, ts, score, y, pred, thr):
    tp = (pred == 1) & (y == 1)
    fp = (pred == 1) & (y == 0)
    fn = (pred == 0) & (y == 1)
    tn = (pred == 0) & (y == 0)
    out_dir = OUT / name
    plot_score_daily(
        timestamps=ts, score=score, labels=y,
        tp=tp, fp=fp, fn=fn, threshold=thr,
        out_dir=str(out_dir), model_name=name,
        score_name="anomaly score (Normal99)", tn=tn)
    df = pd.DataFrame({"date": pd.to_datetime(ts).date,
                       "label": y, "pred": pred,
                       "tp": tp, "fp": fp, "fn": fn, "tn": tn})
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
    device = resolve_device("auto")
    b = load_swat(ROOT / "08_SWaT/SWaT_all_1s.csv", val_frac=0.20,
                  scaler="standard", verbose=False)
    ts = pd.to_datetime(b.test_df["timestamp"]).to_numpy()[71:]
    z = np.load(FUSION)
    y = z["y_test"].astype(int)
    n = min(len(ts), len(y))
    ts, y = ts[:n], y[:n]

    # 1) OLD-DFA-TCNwhiten
    old = np.load(OLD)
    n_old = min(len(old["normal"]), len(old["test"]))
    # old test score/labels use their own alignment; timestamps match 359865
    old_t = old["test"][:min(len(old["test"]), len(ts))]
    old_y = old["y_test"][:len(old_t)].astype(int)
    old_ts = ts[:len(old_t)]
    # Normal99 on old raw scores (normal array length is longer; use tail)
    m, pred = fused_metrics(old["normal"], old_t, old_y, "OLD-DFA-TCNwhiten")
    plot("OLD-DFA-TCNwhiten", old_ts, old_t, old_y, pred, m["thr"])

    # 2) MICN-whiten fusion (DFA-MICN / DFA-policy-MICN / COPOD+MICN)
    rn = _tail_z(z["raw_n"], z["raw_n"])
    rv = _tail_z(z["raw_v"], z["raw_n"])
    rt = _tail_z(z["raw_t"], z["raw_n"])
    mn = _tail_z(z["micnw_n"], z["micnw_n"])
    mv = _tail_z(z["micnw_v"], z["micnw_n"])
    mt = _tail_z(z["micnw_t"], z["micnw_n"])
    cn = np.maximum(rn, mn)
    ct = np.maximum(rt, mt)
    m, pred = fused_metrics(cn, ct, y, "MICN-whiten-fusion")
    plot("MICN-whiten-fusion", ts, ct, y, pred, m["thr"])

    # 3) SE-TCN-whiten fusion
    se = ensure_se_tcn(device)
    sn = _tail_z(se["normal"], se["normal"])
    st = _tail_z(se["test"], se["normal"])
    fn_ = np.maximum(rn, sn)
    ft = np.maximum(rt, st)
    m, pred = fused_metrics(fn_, ft, y, "SE-TCN-whiten-fusion")
    plot("SE-TCN-whiten-fusion", ts, ft, y, pred, m["thr"])


if __name__ == "__main__":
    main()
