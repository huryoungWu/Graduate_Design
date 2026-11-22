# -*- coding: utf-8 -*-
"""SWaT fusion experiments A/B/C on saved branch scores/features."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.common.protocol import select_threshold  # noqa: E402
from models.reconstruction.usad_extended_metrics import point_adjust  # noqa: E402
from repro_anomaly_transformer.robust_dfa_fusion import (  # noqa: E402
    _fit_copod, _metrics_for, _tail_z,
)

DATA = ROOT / "runs" / "swat_fusion" / "swat_fusion_data.npz"
OUT_CSV = ROOT / "runs" / "swat_fusion" / "swat_fusion_results.csv"
OUT_MD = ROOT / "runs" / "swat_fusion" / "swat_fusion_results.md"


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
            "FPR": float((p[neg].sum()) / max(neg.sum(), 1))}


def main():
    z = np.load(DATA)
    yv, yt = z["y_val"].astype(int), z["y_test"].astype(int)
    # branch z scores
    branches = {}
    for name in ["raw", "micn", "micnw", "dc"]:
        n = z[f"{name}_n"].astype(np.float64)
        branches[name] = (_tail_z(n, n),
                          _tail_z(z[f"{name}_v"], n),
                          _tail_z(z[f"{name}_t"], n))
    zc = np.maximum(branches["raw"][0], branches["micnw"][0])
    zc_v = np.maximum(branches["raw"][1], branches["micnw"][1])
    zc_t = np.maximum(branches["raw"][2], branches["micnw"][2])
    zd_n, zd_v, zd_t = branches["dc"]

    rows = []

    def add_metrics(kind, name, y, s, thr):
        m = met(y, s > thr)
        m.update({"kind": kind, "model": name, "threshold": float(thr)})
        return m

    # ---------- Plan A: score-level fusion ----------
    for w in np.round(np.arange(0, 1.0001, 0.05), 2):
        fn = w * zd_n + (1 - w) * zc
        fv = w * zd_v + (1 - w) * zc_v
        ft = w * zd_t + (1 - w) * zc_t
        vthr, _ = select_threshold(fv, yv)
        vm = met(yv, fv > vthr)
        n99 = float(np.percentile(fn, 99))
        mt = met(yt, ft > n99)
        vt = met(yt, ft > vthr)
        from sklearn.metrics import roc_auc_score
        rows.append({"kind": "A-mean", "model": f"wDC={w:.2f}",
                     "weights": str((w, round(1 - w, 2))),
                     "val_F1": vm["F1"], "val_PA": vm["PA_F1"],
                     **{f"N99_{k}": v for k, v in mt.items()},
                     "N99_AUC": float(roc_auc_score(yt, ft)),
                     **{f"ValF1_{k}": v for k, v in vt.items()}})
    # max/min
    for name, fn, fv, ft in [
        ("A-max", np.maximum(zd_n, zc), np.maximum(zd_v, zc_v),
         np.maximum(zd_t, zc_t)),
        ("A-min", np.minimum(zd_n, zc), np.minimum(zd_v, zc_v),
         np.minimum(zd_t, zc_t)),
    ]:
        vthr, _ = select_threshold(fv, yv)
        vm = met(yv, fv > vthr)
        n99 = float(np.percentile(fn, 99))
        mt = met(yt, ft > n99)
        vt = met(yt, ft > vthr)
        from sklearn.metrics import roc_auc_score
        rows.append({"kind": name, "model": name, "weights": "",
                     "val_F1": vm["F1"], "val_PA": vm["PA_F1"],
                     **{f"N99_{k}": v for k, v in mt.items()},
                     "N99_AUC": float(roc_auc_score(yt, ft)),
                     **{f"ValF1_{k}": v for k, v in vt.items()}})

    # ---------- Plan B: cascade ----------
    qs_hi = [99.0, 99.3, 99.5, 99.7, 99.9]
    qs_lo = [98.0, 98.5, 99.0, 99.5]
    qs_d = [98.5, 99.0, 99.5, 99.8]
    for qh in qs_hi:
        for ql in qs_lo:
            if ql > qh:
                continue
            for qd in qs_d:
                th = np.quantile(zc, qh / 100)
                tl = np.quantile(zc, ql / 100)
                td = np.quantile(zd_n, qd / 100)
                for rule in ("or", "and"):
                    def pred(s_c, s_d):
                        hi = s_c > th
                        gray = (s_c > tl) & (s_c <= th)
                        conf = s_d > td
                        if rule == "or":
                            return hi | (gray & conf)
                        return conf & (s_c > tl)
                    pv = pred(zc_v, zd_v)
                    pt = pred(zc_t, zd_t)
                    vm = met(yv, pv)
                    mt = met(yt, pt)
                    rows.append({"kind": f"B-{rule}", "model":
                                 f"hi={qh},lo={ql},dc={qd},{rule}",
                                 "val_F1": vm["F1"], "val_PA": vm["PA_F1"],
                                 **{f"N99_{k}": v for k, v in mt.items()}})
    # simple AND/OR at Normal99
    for rule in ("or", "and"):
        th_c = np.quantile(zc, 0.99)
        th_d = np.quantile(zd_n, 0.99)
        for arr_c, arr_d, y, tag in [
            (zc_v, zd_v, yv, "val"), (zc_t, zd_t, yt, "test")]:
            p = (arr_c > th_c) | (arr_d > th_d) if rule == "or" else \
                (arr_c > th_c) & (arr_d > th_d)
            m = met(y, p)
            if tag == "val":
                vm = m
            else:
                rows.append({"kind": f"B-simple-{rule}",
                             "model": f"both@99,{rule}",
                             "val_F1": vm["F1"], "val_PA": vm["PA_F1"],
                             **{f"N99_{k}": v for k, v in m.items()}})

    # ---------- Plan C: feature concat ----------
    F = {
        "raw": (z["rawf_n"], z["rawf_v"], z["rawf_t"]),
        "micn": (z["micnf_n"], z["micnf_v"], z["micnf_t"]),
        "dc": (z["dcf_n"], z["dcf_v"], z["dcf_t"]),
    }
    combos = {
        "C-raw+micn": ["raw", "micn"],
        "C-raw+micn+dc": ["raw", "micn", "dc"],
        "C-micn+dc": ["micn", "dc"],
        "C-raw+dc": ["raw", "dc"],
    }
    for name, keys in combos.items():
        Fn = np.concatenate([F[k][0] for k in keys], axis=1)
        Fv = np.concatenate([F[k][1] for k in keys], axis=1)
        Ft = np.concatenate([F[k][2] for k in keys], axis=1)
        # trim all to common rows
        nv = min(len(Fv), len(yv))
        nt = min(len(Ft), len(yt))
        Fv, Ft = Fv[:nv], Ft[:nt]
        yv2, yt2 = yv[:nv], yt[:nt]
        idx = np.random.RandomState(42).choice(
            len(Fn), min(200000, len(Fn)), replace=False)
        pca = PCA(n_components=min(32, Fn.shape[1]), whiten=True,
                  random_state=42).fit(Fn[idx])
        Zn = pca.transform(Fn)
        Zv = pca.transform(Fv)
        Zt = pca.transform(Ft)
        lo = np.quantile(Zn, 0.001, axis=0)
        hi = np.quantile(Zn, 0.999, axis=0)
        Zn, Zv, Zt = (np.clip(Zn, lo, hi), np.clip(Zv, lo, hi),
                      np.clip(Zt, lo, hi))
        m, _ = _fit_copod(Zn)
        sn = m.decision_function(Zn)
        sv = m.decision_function(Zv)
        st = m.decision_function(Zt)
        metr = _metrics_for(yv2, sv, yt2, st, sn)
        rows.append({"kind": name, "model": name, "weights": "",
                     "N99_P": metr["Normal99_Precision"],
                     "N99_R": metr["Normal99_Recall"],
                     "N99_F1": metr["Normal99_F1"],
                     "N99_PA_F1": metr["Normal99_PA_F1"],
                     "N99_FPR": metr["Normal99_FPR"],
                     "N99_AUC": metr["Normal99_AUC"],
                     "ValF1_F1": metr["ValBestF1_F1"],
                     "ValF1_PA": metr["ValBestF1_PA_F1"]})

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    # Summary: best A by val F1, best B by val F1, all C
    A = df[df.kind.str.startswith("A-")]
    B = df[df.kind.str.startswith("B-")]
    C = df[df.kind.str.startswith("C-")]
    bestA = A.loc[A.val_F1.idxmax()]
    bestB = B.loc[B.val_F1.idxmax()]
    lines = ["# SWaT fusion experiments (A/B/C)", "",
             "- A: score-level weighted fusion DCdetector + COPOD-MICN.",
             "- B: cascade COPOD-MICN high/low + DCdetector confirmation.",
             "- C: feature-level concat + PCA-whiten + COPOD.",
             "- Metrics: P/R/F1/PA-F1/FPR at Normal99; ValF1 columns from validation threshold.", ""]
    lines += ["## Best A by validation F1", "",
              "| model | val F1 | val PA | N99 P | N99 R | N99 F1 | N99 PA | N99 AUC |",
              "|---|---|---|---|---|---|---|---|"]
    for _, r in A.sort_values("val_F1", ascending=False).head(10).iterrows():
        lines.append(f"| {r.model} | {r.val_F1:.3f} | {r.val_PA:.3f} | "
                     f"{r.N99_P:.3f} | {r.N99_R:.3f} | {r.N99_F1:.3f} | "
                     f"{r.N99_PA_F1:.3f} | {r.N99_AUC:.3f} |")
    lines += ["", "## Best B by validation F1", "",
              "| model | val F1 | val PA | N99 P | N99 R | N99 F1 | N99 PA | N99 FPR |",
              "|---|---|---|---|---|---|---|---|"]
    for _, r in B.sort_values("val_F1", ascending=False).head(10).iterrows():
        lines.append(f"| {r.model} | {r.val_F1:.3f} | {r.val_PA:.3f} | "
                     f"{r.N99_P:.3f} | {r.N99_R:.3f} | {r.N99_F1:.3f} | "
                     f"{r.N99_PA_F1:.3f} | {r.N99_FPR:.3f} |")
    lines += ["", "## Plan C feature concat", "",
              "| model | N99 P | N99 R | N99 F1 | N99 PA | N99 AUC | ValF1 F1 |",
              "|---|---|---|---|---|---|---|"]
    for _, r in C.iterrows():
        lines.append(f"| {r.model} | {r.N99_P:.3f} | {r.N99_R:.3f} | "
                     f"{r.N99_F1:.3f} | {r.N99_PA_F1:.3f} | "
                     f"{r.N99_AUC:.3f} | {r.get('ValF1_F1', np.nan):.3f} |")
    lines += ["", "## Selected best", "",
              f"- A: {bestA.model}, val F1={bestA.val_F1:.3f}, "
              f"test F1={bestA.N99_F1:.3f}, PA={bestA.N99_PA_F1:.3f}, "
              f"AUC={bestA.N99_AUC:.3f}",
              f"- B: {bestB.model}, val F1={bestB.val_F1:.3f}, "
              f"test F1={bestB.N99_F1:.3f}, PA={bestB.N99_PA_F1:.3f}",
              f"- C: {C.loc[C.N99_F1.idxmax()].model if len(C) else '—'}"]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT_CSV}, {OUT_MD}")
    print("bestA", bestA[["model", "val_F1", "N99_F1", "N99_PA_F1",
                          "N99_AUC"]].to_dict())
    print("bestB", bestB[["model", "val_F1", "N99_F1", "N99_PA_F1"]]
          .to_dict())
    print(C[["model", "N99_P", "N99_R", "N99_F1", "N99_PA_F1",
             "N99_AUC"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
