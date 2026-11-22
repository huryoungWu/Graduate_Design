# -*- coding: utf-8 -*-
"""Compare alternative fusion methods for the SWaT Transformer detector.

Base detectors (scores from the document):
- DCdetector contrastive-score only
- OLD-DFA-TCNwhiten[maxZ]
- COPOD(raw)+COPOD(MICN-latentWhiten)[maxZ]
Transformer: H=40 one-step forecast error (cached scores).

Methods: mean / weighted mean / max (baselines), rank mean, RRF, Fisher,
Stouffer (unweighted and weighted), noisy-OR, log-odds, joint-score COPOD,
logistic stacking, OR, AND, and a two-stage cascade tuned on validation.
All test metrics use the Normal99 threshold (or the rule's own decision).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from pyod.models.copod import COPOD

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from models.reconstruction.usad_extended_metrics import point_adjust  # noqa: E402
from fuse_transformer_swat import (  # noqa: E402
    SCORE_CACHE, base_scores,
)
from repro_anomaly_transformer.robust_dfa_fusion import _tail_z  # noqa: E402
from repro_anomaly_transformer.benchmark_all_models import _metrics  # noqa: E402

OUT = ROOT / "runs" / "transformer_fusion_methods"
EPS = 1e-12


def ecdf_upper(x, ref):
    """P_normal(S >= x), small for anomalous high scores."""
    ref = np.sort(np.asarray(ref, dtype=np.float64))
    n = max(len(ref), 1)
    p = 1.0 - np.searchsorted(ref, x, side="left") / (n + 1.0)
    return np.clip(p, 1.0 / (2 * n), 1.0 - 1.0 / (2 * n))


def rank_from_top(x, ref):
    ref = np.sort(np.asarray(ref, dtype=np.float64))
    n = max(len(ref), 1)
    return n - np.searchsorted(ref, x, side="left")


def binary_metrics(y, pred):
    p, r, f1, _ = precision_recall_fscore_support(
        y, pred.astype(int), average="binary", zero_division=0)
    pa = point_adjust(y.astype(int), pred.astype(int))
    _, _, paf1, _ = precision_recall_fscore_support(
        y, pa, average="binary", zero_division=0)
    return {"Precision": float(p), "Recall": float(r),
            "F1": float(f1), "PA_F1": float(paf1)}


def continuous_metrics(y, score, thr):
    met, _ = _metrics(y, score, float(thr))
    return {"Precision": met["Precision"], "Recall": met["Recall"],
            "F1": met["F1"], "PA_F1": met["PA_F1"],
            "AUC": met["AUC"], "PR_AUC": met["PR_AUC"]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tf = np.load(SCORE_CACHE)
    bases, base_y, base_yv = base_scores()
    Ln = len(tf["normal"])
    Lv = min(len(tf["val"]), len(base_yv))
    Lt = min(len(tf["test"]), len(base_y))
    yv = base_yv[:Lv]
    yt = base_y[:Lt]
    assert np.array_equal(yv, tf["y_val"][:Lv])
    assert np.array_equal(yt, tf["y_test"][:Lt])
    tf_n = tf["normal"][:Ln]
    tf_v = tf["val"][:Lv]
    tf_t = tf["test"][:Lt]
    zt_n = _tail_z(tf_n, tf_n)
    zt_v = _tail_z(tf_v, tf_n)
    zt_t = _tail_z(tf_t, tf_n)
    pt_n = ecdf_upper(tf_n, tf_n)
    pt_v = ecdf_upper(tf_v, tf_n)
    pt_t = ecdf_upper(tf_t, tf_n)

    rows = []
    for base_name, s in bases.items():
        bn_full = s["normal"]
        bn = bn_full[:Ln]
        bv = s["val"][:Lv]
        bt = s["test"][:Lt]
        zb_n = _tail_z(bn, bn_full)
        zb_v = _tail_z(bv, bn_full)
        zb_t = _tail_z(bt, bn_full)
        pb_n = ecdf_upper(bn, bn_full)
        pb_v = ecdf_upper(bv, bn_full)
        pb_t = ecdf_upper(bt, bn_full)
        rb_n = rank_from_top(bn, bn_full)
        rb_v = rank_from_top(bv, bn_full)
        rb_t = rank_from_top(bt, bn_full)
        rt_n = rank_from_top(tf_n, tf_n)
        rt_v = rank_from_top(tf_v, tf_n)
        rt_t = rank_from_top(tf_t, tf_n)

        methods = {}

        def add(name, n, v, t):
            methods[name] = (np.asarray(n, float), np.asarray(v, float),
                             np.asarray(t, float))

        add("mean w=0.5", 0.5 * zb_n + 0.5 * zt_n,
            0.5 * zb_v + 0.5 * zt_v, 0.5 * zb_t + 0.5 * zt_t)
        add("mean w=0.7", 0.7 * zb_n + 0.3 * zt_n,
            0.7 * zb_v + 0.3 * zt_v, 0.7 * zb_t + 0.3 * zt_t)
        add("max", np.maximum(zb_n, zt_n), np.maximum(zb_v, zt_v),
            np.maximum(zb_t, zt_t))
        # rank mean: average upper-tail percentile (1-p), high = anomalous
        add("rank mean", (1 - pb_n) + (1 - pt_n),
            (1 - pb_v) + (1 - pt_v), (1 - pb_t) + (1 - pt_t))
        # RRF with rank-from-top (high score -> rank 0)
        add("RRF k=60", 1 / (60 + rb_n) + 1 / (60 + rt_n),
            1 / (60 + rb_v) + 1 / (60 + rt_v),
            1 / (60 + rb_t) + 1 / (60 + rt_t))
        # Fisher: -2 sum log p (small p = anomalous)
        add("Fisher", -2 * (np.log(pb_n) + np.log(pt_n)),
            -2 * (np.log(pb_v) + np.log(pt_v)),
            -2 * (np.log(pb_t) + np.log(pt_t)))
        # Stouffer z (unweighted / weighted)
        zb_sn, zb_sv, zb_st = (norm.ppf(1 - pb_n), norm.ppf(1 - pb_v),
                               norm.ppf(1 - pb_t))
        zt_sn, zt_sv, zt_st = (norm.ppf(1 - pt_n), norm.ppf(1 - pt_v),
                               norm.ppf(1 - pt_t))
        add("Stouffer", (zb_sn + zt_sn) / np.sqrt(2),
            (zb_sv + zt_sv) / np.sqrt(2), (zb_st + zt_st) / np.sqrt(2))
        denom = np.sqrt(0.7 ** 2 + 0.3 ** 2)
        add("Stouffer w=0.7", (0.7 * zb_sn + 0.3 * zt_sn) / denom,
            (0.7 * zb_sv + 0.3 * zt_sv) / denom,
            (0.7 * zb_st + 0.3 * zt_st) / denom)
        # noisy-OR on anomaly probabilities q = 1 - p
        qb_n, qb_v, qb_t = 1 - pb_n, 1 - pb_v, 1 - pb_t
        qt_n, qt_v, qt_t = 1 - pt_n, 1 - pt_v, 1 - pt_t
        add("noisy-OR", 1 - (1 - qb_n) * (1 - qt_n),
            1 - (1 - qb_v) * (1 - qt_v), 1 - (1 - qb_t) * (1 - qt_t))
        # log-odds
        def logit(q):
            q = np.clip(q, EPS, 1 - EPS)
            return np.log(q / (1 - q))
        add("log-odds", logit(qb_n) + logit(qt_n),
            logit(qb_v) + logit(qt_v), logit(qb_t) + logit(qt_t))
        # joint-score COPOD
        Zn = np.column_stack([zb_n, zt_n])
        Zv = np.column_stack([zb_v, zt_v])
        Zt = np.column_stack([zb_t, zt_t])
        copod = COPOD(contamination=0.01, n_jobs=1).fit(Zn)
        add("joint COPOD", copod.decision_function(Zn),
            copod.decision_function(Zv), copod.decision_function(Zt))
        # logistic stacking (fit on validation labels)
        Xn = np.column_stack([zb_n, zt_n])
        Xv = np.column_stack([zb_v, zt_v])
        Xt = np.column_stack([zb_t, zt_t])
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        clf.fit(Xv, yv)
        add("logistic stacking", clf.predict_proba(Xn)[:, 1],
            clf.predict_proba(Xv)[:, 1], clf.predict_proba(Xt)[:, 1])

        for method, (sn, sv, st) in methods.items():
            thr = float(np.percentile(sn, 99))
            m = continuous_metrics(yt, st, thr)
            rows.append({"base_model": base_name, "method": method,
                         "threshold": thr,
                         "val_AUC": float(roc_auc_score(yv, sv)),
                         **m})

        # decision-level: OR / AND with per-model Normal99 thresholds
        thr_b = float(np.percentile(bn_full, 99))
        thr_t = float(np.percentile(tf_n, 99))
        pred_or = (bt > thr_b) | (tf_t > thr_t)
        pred_and = (bt > thr_b) & (tf_t > thr_t)
        for name, pred in [("OR @ Normal99", pred_or),
                           ("AND @ Normal99", pred_and)]:
            m = binary_metrics(yt, pred)
            rows.append({"base_model": base_name, "method": name,
                         "threshold": np.nan, "val_AUC": np.nan, **m,
                         "AUC": np.nan, "PR_AUC": np.nan})

        # cascade: base > hi OR (base > lo AND tf > t_tf); tune lo/t_tf on val
        best = None
        for lo_pct in (90, 95, 97, 99):
            lo = float(np.percentile(bn_full, lo_pct))
            for tf_pct in (95, 97, 99):
                ttf = float(np.percentile(tf_n, tf_pct))
                pv = (bv > thr_b) | ((bv > lo) & (tf_v > ttf))
                f1v = binary_metrics(yv, pv)["F1"]
                if best is None or f1v > best[0]:
                    best = (f1v, lo_pct, tf_pct, lo, ttf)
        _, lo_pct, tf_pct, lo, ttf = best
        pred_c = (bt > thr_b) | ((bt > lo) & (tf_t > ttf))
        m = binary_metrics(yt, pred_c)
        rows.append({"base_model": base_name,
                     "method": f"cascade lo={lo_pct} tf={tf_pct}",
                     "threshold": np.nan, "val_AUC": np.nan, **m,
                     "AUC": np.nan, "PR_AUC": np.nan})

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "fusion_methods_results.csv", index=False,
              encoding="utf-8-sig")

    lines = [
        "# SWaT fusion-method comparison", "",
        "- Base scores: DCdetector, OLD-DFA-TCNwhiten[maxZ], "
        "COPOD(raw)+COPOD(MICN-latentWhiten)[maxZ].",
        "- Transformer: H=40 one-step forecast error (cached).",
        "- Continuous methods use Normal99 on the fused normal score; "
        "OR/AND/cascade are decision rules.",
        "- `val_AUC` is threshold-free; logistic stacking is fitted on the "
        "validation split, so its val_AUC is in-sample.",
        "",
    ]
    for base in df.base_model.unique():
        sub = df[df.base_model == base]
        lines += [f"## {base}", "",
                  "| method | Precision | Recall | F1 | PA-F1 | AUC | "
                  "val AUC |", "|---|---:|---:|---:|---:|---:|---:|"]
        for _, r in sub.sort_values("F1", ascending=False).iterrows():
            auc = "—" if pd.isna(r.AUC) else f"{r.AUC:.4f}"
            vauc = "—" if pd.isna(r.val_AUC) else f"{r.val_AUC:.4f}"
            lines.append(
                f"| {r.method} | {r.Precision:.4f} | {r.Recall:.4f} | "
                f"{r.F1:.4f} | {r.PA_F1:.4f} | {auc} | {vauc} |")
        lines.append("")
    lines += ["## Best by test F1 (diagnostic, test-selected)", "",
              "| base model | method | F1 | AUC |", "|---|---|---:|---:|"]
    for base, sub in df.groupby("base_model"):
        r = sub.loc[sub.F1.idxmax()]
        auc = "—" if pd.isna(r.AUC) else f"{r.AUC:.4f}"
        lines.append(f"| {base} | {r.method} | {r.F1:.4f} | {auc} |")
    lines += ["", "## Best by validation AUC (deployable selection)", "",
              "| base model | method | val AUC | test F1 | test AUC |",
              "|---|---|---:|---:|---:|"]
    for base, sub in df.groupby("base_model"):
        s = sub.dropna(subset=["val_AUC"])
        r = s.loc[s.val_AUC.idxmax()]
        auc = "—" if pd.isna(r.AUC) else f"{r.AUC:.4f}"
        lines.append(f"| {base} | {r.method} | {r.val_AUC:.4f} | "
                     f"{r.F1:.4f} | {auc} |")
    lines += ["", "## Notes", "",
              "- Rank methods use the training-normal ECDF, not test ranks.",
              "- Fisher/Stouffer/noisy-OR/log-odds use upper-tail p-values "
              "from the training-normal ECDF.",
              "- Joint COPOD fits a 2-D COPOD on the normal score vectors; "
              "logistic stacking fits on validation labels.",
              "- The cascade grid chooses the lower base percentile and the "
              "Transformer percentile on validation F1.",
              ""]
    (OUT / "FUSION_METHODS_COMPARISON.md").write_text(
        "\n".join(lines), encoding="utf-8")
    print(df[["base_model", "method", "Precision", "Recall", "F1",
              "PA_F1", "AUC", "val_AUC"]].round(4).to_string(index=False))
    print(f"\nwrote {OUT / 'FUSION_METHODS_COMPARISON.md'}")


if __name__ == "__main__":
    main()
