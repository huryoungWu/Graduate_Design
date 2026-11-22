# -*- coding: utf-8 -*-
"""Train Transformer forecaster on SWaT and plot daily true/pred/residual/score."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.common.config import resolve_device  # noqa: E402
from models.common.data import load_swat  # noqa: E402
from models.common.plots import plot_forecast_daily, plot_score_daily  # noqa: E402
from models.reconstruction.usad_extended_metrics import point_adjust  # noqa: E402
from repro_anomaly_transformer.forecast_recon_benchmark import (  # noqa: E402
    train_model,
)
from repro_anomaly_transformer.robust_dfa_fusion import (  # noqa: E402
    L, _clip_train, _metrics_for, _prep_tcn, _prep_tcn_normal, _win_max,
    _win_mean,
)

CACHE = ROOT / "runs" / "multidataset" / "swat"
OUT = ROOT / "runs" / "transformer_daily_plots"


@torch.no_grad()
def predict_true(model, X, device, batch=512):
    view = np.lib.stride_tricks.sliding_window_view(X, L + 1, axis=0)
    preds, trues = [], []
    for s in range(0, len(view), batch):
        w = view[s:s + batch].transpose(0, 2, 1)
        x = torch.from_numpy(np.ascontiguousarray(w[:, :-1, :])).float().to(device)
        y = torch.from_numpy(np.ascontiguousarray(w[:, -1, :])).float().to(device)
        preds.append(model(x)[:, 0, :].cpu().numpy())
        trues.append(y.cpu().numpy())
    return np.concatenate(preds), np.concatenate(trues)


def main():
    device = resolve_device("auto")
    Xtr = np.load(CACHE / "train_X.npy")
    Xv = np.load(CACHE / "val_X.npy")
    yv = np.load(CACHE / "val_y.npy").astype(int)
    Xt = np.load(CACHE / "test_X.npy")
    yt = np.load(CACHE / "test_y.npy").astype(int)
    Xtr_c, Xv_c, Xt_c = _clip_train(Xtr, Xv, Xt)
    model, fit_s = train_model("Transformer", Xtr_c, device,
                               epochs=10, max_batches=800)
    print(f"Transformer trained {fit_s:.1f}s", flush=True)

    ptr, ttr = predict_true(model, Xtr_c, device)
    pv, tv = predict_true(model, Xv_c, device)
    pt, tt = predict_true(model, Xt_c, device)
    del model
    torch.cuda.empty_cache() if device.type == "cuda" else None

    en = ((ptr - ttr) ** 2).mean(1)
    ev = ((pv - tv) ** 2).mean(1)
    et = ((pt - tt) ** 2).mean(1)
    n = _prep_tcn_normal(en)
    sv, yv2 = _prep_tcn(ev, yv)
    st, yt2 = _prep_tcn(et, yt)
    nv = min(len(sv), len(yv2))
    nt = min(len(st), len(yt2))
    sv, yv2 = sv[:nv], yv2[:nv]
    st, yt2 = st[:nt], yt2[:nt]
    met = _metrics_for(yv2, sv, yt2, st, n)
    thr = float(np.percentile(n, 99))
    print({k: round(met[k], 4) for k in
           ("Normal99_Precision", "Normal99_Recall", "Normal99_F1",
            "Normal99_PA_F1", "Normal99_AUC")})

    # per-channel aligned true/pred/residual
    T = min(len(st), len(yt2), len(tt) - 12)
    st, yt2 = st[:T], yt2[:T]
    true_s = np.stack([_win_mean(tt[:, j], 12)[1:T + 1]
                       for j in range(tt.shape[1])], axis=1)
    pred_s = np.stack([_win_mean(pt[:, j], 12)[1:T + 1]
                       for j in range(pt.shape[1])], axis=1)
    res_s = np.abs(pred_s - true_s)
    pred_bin = (st > thr).astype(int)
    tp = (pred_bin == 1) & (yt2 == 1)
    fp = (pred_bin == 1) & (yt2 == 0)
    fn = (pred_bin == 0) & (yt2 == 1)
    tn = (pred_bin == 0) & (yt2 == 0)

    b = load_swat(ROOT / "08_SWaT/SWaT_all_1s.csv", val_frac=0.20,
                  scaler="standard", verbose=False)
    ts = pd.to_datetime(b.test_df["timestamp"]).to_numpy()[L + 12:]
    ts = ts[:T]
    feats = b.sensor_cols

    plot_forecast_daily(
        timestamps=ts, true=true_s, pred=pred_s, residual=res_s,
        tp=tp, fp=fp, fn=fn, sensor_cols=feats,
        out_dir=str(OUT / "channels"), model_name="Transformer",
        score_name="forecast MSE (Normal99)", threshold=thr, tn=tn)
    plot_score_daily(
        timestamps=ts, score=st, labels=yt2, tp=tp, fp=fp, fn=fn,
        threshold=thr, out_dir=str(OUT / "score"),
        model_name="Transformer", score_name="forecast MSE (Normal99)",
        tn=tn)
    print("saved to", OUT)


if __name__ == "__main__":
    main()
