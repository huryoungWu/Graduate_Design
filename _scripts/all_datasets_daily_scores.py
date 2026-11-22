# -*- coding: utf-8 -*-
"""Generate per-point scores for four models on one cache dataset."""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.common.config import resolve_device  # noqa: E402
from repro_anomaly_transformer.backbone_compare import (  # noqa: E402
    extract_latent, train_model,
)
from repro_anomaly_transformer.classic_recon_benchmark import (  # noqa: E402
    train as train_classic,
)
from repro_anomaly_transformer.robust_dfa_fusion import (  # noqa: E402
    FIT_N, L, _clip_train, _copod_scores, _fit_copod, _prep_raw,
    _prep_raw_normal, _prep_tcn, _prep_tcn_normal,
)

CACHE = ROOT / "runs" / "multidataset"
OUT = ROOT / "runs" / "all_daily_scores"


@torch.no_grad()
def dc_score(model, X, device, batch=512):
    view = np.lib.stride_tricks.sliding_window_view(X, L, axis=0)
    parts = []
    for s in range(0, len(view), batch):
        w = view[s:s + batch].transpose(0, 2, 1)
        t = torch.from_numpy(np.ascontiguousarray(w)).float().to(device)
        d = model.score_batch(t)
        v = d["window"]["score_mean"]
        if torch.is_tensor(v):
            v = v.detach().cpu().numpy()
        parts.append(np.asarray(v).reshape(-1))
    return np.concatenate(parts).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    args = ap.parse_args()
    ds = args.dataset
    d = CACHE / ds
    Xtr = np.load(d / "train_X.npy")
    Xv = np.load(d / "val_X.npy")
    yv = np.load(d / "val_y.npy").astype(int)
    Xt = np.load(d / "test_X.npy")
    yt = np.load(d / "test_y.npy").astype(int)
    device = resolve_device("auto")
    Xtr_c, Xv_c, Xt_c = _clip_train(Xtr, Xv, Xt)
    print(f"[{ds}] train={Xtr.shape} test={Xt.shape} device={device}",
          flush=True)

    # raw COPOD
    m_r, _ = _fit_copod(Xtr, fit_n=None)
    sn_r = _copod_scores(m_r, Xtr)
    sv_r = _copod_scores(m_r, Xv)
    st_r = _copod_scores(m_r, Xt)
    raw_n = _prep_raw_normal(sn_r)
    raw_v, yv2 = _prep_raw(sv_r, yv)
    raw_t, yt2 = _prep_raw(st_r, yt)

    def latent_scores(kind):
        model, t0 = train_model(kind, Xtr_c, device, epochs=10,
                                max_batches=800)
        Ftr = extract_latent(kind, model, Xtr_c, device)
        Fv = extract_latent(kind, model, Xv_c, device)
        Ft = extract_latent(kind, model, Xt_c, device)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        idx = np.random.RandomState(42).choice(
            len(Ftr), min(FIT_N, len(Ftr)), replace=False)
        pca = PCA(n_components=min(32, Ftr.shape[1]), whiten=True,
                  random_state=42).fit(Ftr[idx])
        Fw, Fvw, Ftw = (pca.transform(Ftr), pca.transform(Fv),
                        pca.transform(Ft))
        lo = np.quantile(Fw, 0.001, axis=0)
        hi = np.quantile(Fw, 0.999, axis=0)
        Fw, Fvw, Ftw = (np.clip(Fw, lo, hi), np.clip(Fvw, lo, hi),
                        np.clip(Ftw, lo, hi))
        m, _ = _fit_copod(Fw)
        sn = _copod_scores(m, Fw)
        sv = _copod_scores(m, Fvw)
        st = _copod_scores(m, Ftw)
        print(f"  {kind} {t0:.1f}s", flush=True)
        return (sn, sv, st)

    micn = latent_scores("MICN")
    se = latent_scores("SE-TCN")

    dc, t0 = train_classic("dcdetector", Xtr_c, device, epochs=5,
                           max_batches=200)
    sn_d = dc_score(dc, Xtr_c, device)
    sv_d = dc_score(dc, Xv_c, device)
    st_d = dc_score(dc, Xt_c, device)
    del dc
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"  dcdetector {t0:.1f}s", flush=True)

    def al(sn, sv, st):
        return (_prep_tcn_normal(sn), _prep_tcn(sv, yv)[0],
                _prep_tcn(st, yt)[0])

    m_n, m_v, m_t = al(*micn)
    s_n, s_v, s_t = al(*se)
    d_n, d_v, d_t = al(sn_d, sv_d, st_d)

    nv = min(len(raw_v), len(m_v), len(s_v), len(d_v), len(yv2))
    nt = min(len(raw_t), len(m_t), len(s_t), len(d_t), len(yt2))
    T = min(len(raw_n), len(m_n), len(s_n), len(d_n))
    out = {
        "raw_n": raw_n[-T:], "raw_v": raw_v[:nv], "raw_t": raw_t[:nt],
        "micnw_n": m_n[-T:], "micnw_v": m_v[:nv], "micnw_t": m_t[:nt],
        "setcnw_n": s_n[-T:], "setcnw_v": s_v[:nv], "setcnw_t": s_t[:nt],
        "dc_n": d_n[-T:], "dc_v": d_v[:nv], "dc_t": d_t[:nt],
        "y_val": yv2[:nv], "y_test": yt2[:nt],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{ds}.npz", **out)
    print(f"  saved {OUT / (ds + '.npz')} nv={nv} nt={nt}", flush=True)


if __name__ == "__main__":
    main()
