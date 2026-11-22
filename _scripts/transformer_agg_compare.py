# -*- coding: utf-8 -*-
"""Compare channel-aggregation schemes for Transformer forecast residuals."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (precision_recall_fscore_support,
                             roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.common.config import resolve_device  # noqa: E402
from models.reconstruction.usad_extended_metrics import point_adjust  # noqa: E402
from repro_anomaly_transformer.forecast_recon_benchmark import train_model  # noqa: E402
from repro_anomaly_transformer.robust_dfa_fusion import (  # noqa: E402
    L, _clip_train, _prep_tcn, _prep_tcn_normal,
)

CACHE = ROOT / "runs" / "multidataset" / "swat"
OUT = ROOT / "runs" / "transformer_agg"
PREDS = OUT / "preds.npz"


@torch.no_grad()
def predict_true(model, X, device, batch=512):
    view = np.lib.stride_tricks.sliding_window_view(X, L + 1, axis=0)
    ps, ts = [], []
    for s in range(0, len(view), batch):
        w = view[s:s + batch].transpose(0, 2, 1)
        x = torch.from_numpy(np.ascontiguousarray(w[:, :-1, :])).float().to(device)
        y = torch.from_numpy(np.ascontiguousarray(w[:, -1, :])).float().to(device)
        ps.append(model(x)[:, 0, :].cpu().numpy())
        ts.append(y.cpu().numpy())
    return np.concatenate(ps), np.concatenate(ts)


def metrics(y, s, thr):
    pred = (s > thr).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0)
    pa = point_adjust(y, pred)
    _, _, paf1, _ = precision_recall_fscore_support(
        y, pa, average="binary", zero_division=0)
    neg = y == 0
    auc = (float(roc_auc_score(y, s)) if len(np.unique(y)) > 1
           else float("nan"))
    return p, r, f1, paf1, float(pred[neg].sum() / max(neg.sum(), 1)), auc


def topk_mean(R, k):
    k = min(k, R.shape[1])
    return np.sort(R, axis=1)[:, -k:].mean(1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = resolve_device("auto")
    if PREDS.exists():
        z = np.load(PREDS)
        ptr, ttr, pv, tv, pt, tt = (z[k] for k in
                                    ("ptr", "ttr", "pv", "tv", "pt", "tt"))
        print("loaded cached predictions", flush=True)
    else:
        Xtr = np.load(CACHE / "train_X.npy")
        Xv = np.load(CACHE / "val_X.npy")
        Xt = np.load(CACHE / "test_X.npy")
        Xtr_c, Xv_c, Xt_c = _clip_train(Xtr, Xv, Xt)
        model, fit_s = train_model("Transformer", Xtr_c, device,
                                   epochs=10, max_batches=800)
        print(f"trained {fit_s:.1f}s", flush=True)
        ptr, ttr = predict_true(model, Xtr_c, device)
        pv, tv = predict_true(model, Xv_c, device)
        pt, tt = predict_true(model, Xt_c, device)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        np.savez(PREDS, ptr=ptr, ttr=ttr, pv=pv, tv=tv, pt=pt, tt=tt)

    yv = np.load(CACHE / "val_y.npy").astype(int)
    yt = np.load(CACHE / "test_y.npy").astype(int)

    # residual energy per channel [N,C]
    Rtr = (ptr - ttr) ** 2
    Rv = (pv - tv) ** 2
    Rt = (pt - tt) ** 2
    del ptr, ttr, pv, tv, pt, tt

    # per-channel normal scale from train normal
    q = np.quantile(Rtr, 0.99, axis=0)
    q = np.maximum(q, 1e-6)
    Ntr, Nv, Nt = Rtr / q, Rv / q, Rt / q

    # validation per-channel AUC weights (no test labels)
    yvn = yv[L:]
    aucs = np.array([
        roc_auc_score(yvn, Rv[:, j]) if len(np.unique(yvn)) > 1 else 0.5
        for j in range(Rv.shape[1])])
    w = np.clip(aucs - 0.5, 0.0, None)
    if w.sum() <= 1e-12:
        w = np.ones_like(w)
    w = w / w.sum()
    print("weights top:", np.round(np.sort(w)[-5:], 3), flush=True)

    schemes = {
        "mean": Rtr.mean(1), "max": Rtr.max(1),
        "top3_mean": topk_mean(Rtr, 3), "top5_mean": topk_mean(Rtr, 5),
        "chnorm_mean": Ntr.mean(1), "chnorm_max": Ntr.max(1),
        "chnorm_top3": topk_mean(Ntr, 3),
        "weighted_val_auc": Rtr @ w,
    }
    test_schemes = {
        "mean": Rt.mean(1), "max": Rt.max(1),
        "top3_mean": topk_mean(Rt, 3), "top5_mean": topk_mean(Rt, 5),
        "chnorm_mean": Nt.mean(1), "chnorm_max": Nt.max(1),
        "chnorm_top3": topk_mean(Nt, 3),
        "weighted_val_auc": Rt @ w,
    }
    val_schemes = {
        "mean": Rv.mean(1), "max": Rv.max(1),
        "top3_mean": topk_mean(Rv, 3), "top5_mean": topk_mean(Rv, 5),
        "chnorm_mean": Nv.mean(1), "chnorm_max": Nv.max(1),
        "chnorm_top3": topk_mean(Nv, 3),
        "weighted_val_auc": Rv @ w,
    }

    rows = []
    for name in schemes:
        sn = _prep_tcn_normal(schemes[name])
        sv, yv2 = _prep_tcn(val_schemes[name], yv)
        st, yt2 = _prep_tcn(test_schemes[name], yt)
        nv = min(len(sv), len(yv2)); nt = min(len(st), len(yt2))
        sv, yv2 = sv[:nv], yv2[:nv]
        st, yt2 = st[:nt], yt2[:nt]
        thr = float(np.percentile(sn, 99))
        p, r, f1, pa, fpr, auc = metrics(yt2, st, thr)
        rows.append({"scheme": name, "threshold": thr,
                     "P": p, "R": r, "F1": f1, "PA_F1": pa,
                     "FPR": fpr, "AUC": auc})

    # per-channel threshold vote: count channels above their normal-99
    vote_tr = (Rtr > q).sum(1)
    vote_v = (Rv > q).sum(1)
    vote_t = (Rt > q).sum(1)
    vn = _prep_tcn_normal(vote_tr)
    vv, yv2 = _prep_tcn(vote_v, yv)
    vt, yt2 = _prep_tcn(vote_t, yt)
    nv = min(len(vv), len(yv2)); nt = min(len(vt), len(yt2))
    vv, yv2 = vv[:nv], yv2[:nv]
    vt, yt2 = vt[:nt], yt2[:nt]
    best = None
    for k in range(1, 6):
        pred = (vv >= k).astype(int)
        _, _, vf1, _ = precision_recall_fscore_support(
            yv2, pred, average="binary", zero_division=0)
        if best is None or vf1 > best[1]:
            best = (k, vf1)
    k = best[0]
    p, r, f1, pa, fpr, auc = metrics(yt2, vt, k - 1e-12)
    rows.append({"scheme": f"vote_top{k}", "threshold": float(k),
                 "P": p, "R": r, "F1": f1, "PA_F1": pa,
                 "FPR": fpr, "AUC": auc})

    # multivariate residual models on channel-normalized residuals
    rng = np.random.default_rng(42)
    idx = rng.choice(len(Ntr), size=min(50000, len(Ntr)), replace=False)
    fit = Ntr[idx]
    try:
        from pyod.models.copod import COPOD
        cop = COPOD(contamination=0.01, n_jobs=1).fit(fit)
        for name, X in (("copod_residual", Nv), ("copod_residual_test", Nt)):
            pass
        sv = cop.decision_function(Nv)
        st = cop.decision_function(Nt)
        sn = cop.decision_function(fit)
        sn = _prep_tcn_normal(sn); sv, yv2 = _prep_tcn(sv, yv)
        st, yt2 = _prep_tcn(st, yt)
        nv = min(len(sv), len(yv2)); nt = min(len(st), len(yt2))
        sv, yv2 = sv[:nv], yv2[:nv]
        st, yt2 = st[:nt], yt2[:nt]
        thr = float(np.percentile(sn, 99))
        p, r, f1, pa, fpr, auc = metrics(yt2, st, thr)
        rows.append({"scheme": "copod_residual", "threshold": thr,
                     "P": p, "R": r, "F1": f1, "PA_F1": pa,
                     "FPR": fpr, "AUC": auc})
        print("copod done", flush=True)
    except Exception as e:
        print("copod failed:", e, flush=True)

    # Mahalanobis on residual vectors
    mu = fit.mean(0)
    cov = np.cov(fit - mu, rowvar=False) + np.eye(fit.shape[1]) * 1e-6
    inv = np.linalg.pinv(cov)
    def mah(X):
        d = X - mu
        return np.einsum("ij,jk,ik->i", d, inv, d)
    sn = _prep_tcn_normal(mah(fit)); sv, yv2 = _prep_tcn(mah(Nv), yv)
    st, yt2 = _prep_tcn(mah(Nt), yt)
    nv = min(len(sv), len(yv2)); nt = min(len(st), len(yt2))
    sv, yv2 = sv[:nv], yv2[:nv]
    st, yt2 = st[:nt], yt2[:nt]
    thr = float(np.percentile(sn, 99))
    p, r, f1, pa, fpr, auc = metrics(yt2, st, thr)
    rows.append({"scheme": "mahalanobis_residual", "threshold": thr,
                 "P": p, "R": r, "F1": f1, "PA_F1": pa,
                 "FPR": fpr, "AUC": auc})

    out = pd.DataFrame(rows)
    base = out[out.scheme == "mean"].iloc[0]
    out["dF1_vs_mean"] = out.F1 - base.F1
    out["dPA_vs_mean"] = out.PA_F1 - base.PA_F1
    out["dAUC_vs_mean"] = out.AUC - base.AUC
    out.to_csv(OUT / "AGG_COMPARE.csv", index=False, encoding="utf-8-sig")
    print(out.round(4).to_string(index=False))
    print("wrote", OUT / "AGG_COMPARE.csv")


if __name__ == "__main__":
    main()
