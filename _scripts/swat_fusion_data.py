# -*- coding: utf-8 -*-
"""Generate SWaT branch scores/features for fusion experiments."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.common.config import resolve_device
from repro_anomaly_transformer.backbone_compare import (  # noqa: E402
    encode, extract_latent, train_model,
)
from repro_anomaly_transformer.classic_recon_benchmark import (  # noqa: E402
    train as train_classic,
)
from repro_anomaly_transformer.robust_dfa_fusion import (  # noqa: E402
    FIT_N, L, _clip_train, _copod_scores, _fit_copod, _prep_raw,
    _prep_raw_normal, _prep_tcn, _prep_tcn_normal, _tail_z, _win_mean,
)
from models.reconstruction.dcdetector import DCdetector  # noqa: E402

OUT = ROOT / "runs" / "swat_fusion"
CACHE = ROOT / "runs" / "multidataset" / "swat"


@torch.no_grad()
def dc_scores_and_feats(model, X, device, batch=512):
    view = np.lib.stride_tricks.sliding_window_view(X, L, axis=0)
    scores, feats = [], []
    for s in range(0, len(view), batch):
        w = view[s:s + batch].transpose(0, 2, 1)
        t = torch.from_numpy(np.ascontiguousarray(w)).float().to(device)
        z1, z2 = model(t)
        diff = 1 - torch.nn.functional.cosine_similarity(z1, z2, dim=-1)
        scores.append(diff.mean(dim=1).cpu().numpy())
        feats.append(torch.cat([z1[:, -1, :], z2[:, -1, :]], dim=1)
                     .cpu().numpy())
    return (np.concatenate(scores).astype(np.float64),
            np.concatenate(feats).astype(np.float32))


def prep_feat(feats, y):
    """Align window-level features to the 12-step grid, one row per point."""
    cols = [_win_mean(feats[:, j], 12)[1:] for j in range(feats.shape[1])]
    f = np.stack(cols, axis=1)
    yy = np.lib.stride_tricks.sliding_window_view(
        np.asarray(y, dtype=np.int8), 12).max(axis=1)[60:]
    n = min(len(f), len(yy))
    return f[:n], yy[:n]


def prep_feat_normal(feats):
    cols = [_win_mean(feats[:, j], 12) for j in range(feats.shape[1])]
    return np.stack(cols, axis=1)


def main():
    device = resolve_device("auto")
    Xtr = np.load(CACHE / "train_X.npy")
    Xv = np.load(CACHE / "val_X.npy")
    yv = np.load(CACHE / "val_y.npy").astype(int)
    Xt = np.load(CACHE / "test_X.npy")
    yt = np.load(CACHE / "test_y.npy").astype(int)
    Xtr_c, Xv_c, Xt_c = _clip_train(Xtr, Xv, Xt)

    # raw COPOD
    m_r, _ = _fit_copod(Xtr, fit_n=None)
    sn_r = _copod_scores(m_r, Xtr)
    sv_r = _copod_scores(m_r, Xv)
    st_r = _copod_scores(m_r, Xt)
    raw_n = _prep_raw_normal(sn_r)
    raw_v, yv2 = _prep_raw(sv_r, yv)
    raw_t, yt2 = _prep_raw(st_r, yt)

    # MICN latent + whiten COPOD
    micn, _ = train_model("MICN", Xtr_c, device, epochs=10,
                          max_batches=800)
    Ftr = extract_latent("MICN", micn, Xtr_c, device)
    Fv = extract_latent("MICN", micn, Xv_c, device)
    Ft = extract_latent("MICN", micn, Xt_c, device)
    del micn
    torch.cuda.empty_cache() if device.type == "cuda" else None
    m_m, _ = _fit_copod(Ftr)
    sn_m = _copod_scores(m_m, Ftr)
    sv_m = _copod_scores(m_m, Fv)
    st_m = _copod_scores(m_m, Ft)
    idx = np.random.RandomState(42).choice(
        len(Ftr), min(FIT_N, len(Ftr)), replace=False)
    pca_m = PCA(n_components=32, whiten=True, random_state=42).fit(Ftr[idx])
    Fw = pca_m.transform(Ftr)
    Fvw = pca_m.transform(Fv)
    Ftw = pca_m.transform(Ft)
    lo = np.quantile(Fw, 0.001, axis=0)
    hi = np.quantile(Fw, 0.999, axis=0)
    Fw, Fvw, Ftw = (np.clip(Fw, lo, hi), np.clip(Fvw, lo, hi),
                    np.clip(Ftw, lo, hi))
    m_mw, _ = _fit_copod(Fw)
    sn_mw = _copod_scores(m_mw, Fw)
    sv_mw = _copod_scores(m_mw, Fvw)
    st_mw = _copod_scores(m_mw, Ftw)

    # DCdetector score + features
    dc, _ = train_classic("dcdetector", Xtr_c, device, epochs=5,
                          max_batches=200)
    sn_d, Fd_tr = dc_scores_and_feats(dc, Xtr_c, device)
    sv_d, Fd_v = dc_scores_and_feats(dc, Xv_c, device)
    st_d, Fd_t = dc_scores_and_feats(dc, Xt_c, device)
    del dc
    torch.cuda.empty_cache() if device.type == "cuda" else None

    # align scores
    def al(sn, sv, st):
        n = _prep_tcn_normal(sn)
        v, _ = _prep_tcn(sv, yv)
        t, _ = _prep_tcn(st, yt)
        return n, v, t

    n_m, v_m, t_m = al(sn_m, sv_m, st_m)
    n_mw, v_mw, t_mw = al(sn_mw, sv_mw, st_mw)
    n_d, v_d, t_d = al(sn_d, sv_d, st_d)

    # features aligned
    fm_n = prep_feat_normal(Ftr)
    fm_v, _ = prep_feat(Fv, yv)
    fm_t, _ = prep_feat(Ft, yt)
    fd_n = prep_feat_normal(Fd_tr)
    fd_v, _ = prep_feat(Fd_v, yv)
    fd_t, _ = prep_feat(Fd_t, yt)
    fr_n = prep_feat_normal(Xtr[L - 1:])
    fr_v, _ = prep_feat(Xv[L - 1:], yv)
    fr_t, _ = prep_feat(Xt[L - 1:], yt)

    # common trim
    nv = min(len(raw_v), len(v_m), len(v_mw), len(v_d), len(fm_v),
             len(fd_v), len(fr_v), len(yv2))
    nt = min(len(raw_t), len(t_m), len(t_mw), len(t_d), len(fm_t),
             len(fd_t), len(fr_t), len(yt2))
    def trim(a, n, end=False):
        return a[-n:] if end else a[:n]
    out = {}
    for name, arr, is_n in [
        ("raw", (raw_n, raw_v, raw_t), False),
        ("micn", (n_m, v_m, t_m), False),
        ("micnw", (n_mw, v_mw, t_mw), False),
        ("dc", (n_d, v_d, t_d), False),
    ]:
        n, v, t = arr
        T = min(len(n), len(n_m), len(n_mw), len(n_d))
        out[f"{name}_n"] = n[-T:]
        out[f"{name}_v"] = v[:nv]
        out[f"{name}_t"] = t[:nt]
    Tf = min(len(fm_n), len(fd_n), len(fr_n))
    out["micnf_n"], out["micnf_v"], out["micnf_t"] = (
        fm_n[-Tf:], fm_v[:nv], fm_t[:nt])
    out["dcf_n"], out["dcf_v"], out["dcf_t"] = (
        fd_n[-Tf:], fd_v[:nv], fd_t[:nt])
    out["rawf_n"], out["rawf_v"], out["rawf_t"] = (
        fr_n[-Tf:], fr_v[:nv], fr_t[:nt])
    out["y_val"] = yv2[:nv]
    out["y_test"] = yt2[:nt]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "swat_fusion_data.npz", **out)
    print("saved", OUT / "swat_fusion_data.npz")
    # quick single-branch check
    from repro_anomaly_transformer.robust_dfa_fusion import _metrics_for
    for name in ["raw", "micn", "micnw", "dc"]:
        zn = _tail_z(out[f"{name}_n"], out[f"{name}_n"])
        zv = _tail_z(out[f"{name}_v"], out[f"{name}_n"])
        zt = _tail_z(out[f"{name}_t"], out[f"{name}_n"])
        met = _metrics_for(out["y_val"], zv, out["y_test"], zt, zn)
        print(name, "P/R/F1/PA/AUC",
              round(met["Normal99_Precision"], 3),
              round(met["Normal99_Recall"], 3),
              round(met["Normal99_F1"], 3),
              round(met["Normal99_PA_F1"], 3),
              round(met["Normal99_AUC"], 3))


if __name__ == "__main__":
    main()
