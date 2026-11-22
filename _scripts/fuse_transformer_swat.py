# -*- coding: utf-8 -*-
"""Fuse the Transformer forecast-error detector with three SWaT detectors.

Transformer: H=40 one-step forecast-error score (the SWaT
``Transformer forecast-error only`` row in the document).
Base models:
- DCdetector contrastive-score only
- OLD-DFA-TCNwhiten[maxZ]
- COPOD(raw)+COPOD(MICN-latentWhiten)[maxZ]

Scores are aligned, transformed with ``_tail_z`` (ECDF tail z-score), and
fused with mean / weighted mean / max.  Normal99 thresholds; P/R/F1/PA-F1/
AUC before vs after fusion.

Run:
    python -I _scripts/fuse_transformer_swat.py
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from models.common.config import resolve_device  # noqa: E402
from forecast_horizon_sweep import HorizonDS, train_one  # noqa: E402
from repro_anomaly_transformer.benchmark_all_models import _metrics  # noqa: E402
from repro_anomaly_transformer.robust_dfa_fusion import (  # noqa: E402
    _clip_train, _prep_tcn, _tail_z, _win_mean,
)

CACHE = ROOT / "runs" / "multidataset" / "swat"
ALL_DAILY = ROOT / "runs" / "all_daily_scores" / "swat.npz"
OLD_DFA = (ROOT / "runs" / "dfa_fusion_scores"
           / "swat__tcn_whiten_max_z.npz")
OUT = ROOT / "runs" / "transformer_fusion"
SCORE_CACHE = OUT / "transformer_h40_scores.npz"
H = 40
SEQ = 60


@torch.inference_mode()
def scores_first(model, X, seq_len, device, batch=2048):
    """First-step MSE score for every target t+1 (full split)."""
    n = len(X) - seq_len
    ds = HorizonDS(X, seq_len, 1, horizon=1, n_windows=n)
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0)
    out = np.empty(n, dtype=np.float64)
    pos = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        pred = model(x)
        err = ((pred - y) ** 2).mean(dim=2)[:, 0]
        b = len(err)
        out[pos:pos + b] = err.cpu().numpy()
        pos += b
    return out


def ensure_transformer_scores(device, retrain=False):
    if SCORE_CACHE.exists() and not retrain:
        z = np.load(SCORE_CACHE)
        print(f"loaded {SCORE_CACHE}")
        return ({k: z[k] for k in ["normal", "val", "test"]},
                {"y_val": z["y_val"], "y_test": z["y_test"]})
    Xtr = np.load(CACHE / "train_X.npy")
    Xv = np.load(CACHE / "val_X.npy")
    Xt = np.load(CACHE / "test_X.npy")
    yv = np.load(CACHE / "val_y.npy").astype(int)
    yt = np.load(CACHE / "test_y.npy").astype(int)
    Xtr, Xv, Xt = _clip_train(Xtr, Xv, Xt)
    args = SimpleNamespace(seed=42, seq_len=SEQ, horizon=1, batch_size=512,
                           epochs=10, max_batches=400, lr=1e-4)
    t0 = time.time()
    model, train_s, n_params = train_one("Transformer", H, Xtr, args, device)
    print(f"trained Transformer H={H}: {train_s:.1f}s, {n_params:,} params")
    s_tr = scores_first(model, Xtr, SEQ, device)
    s_v = scores_first(model, Xv, SEQ, device)
    s_t = scores_first(model, Xt, SEQ, device)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    normal = _win_mean(s_tr, 12)
    val, yv2 = _prep_tcn(s_v, yv)
    test, yt2 = _prep_tcn(s_t, yt)
    out = {"normal": normal, "val": val, "test": test,
           "y_val": yv2, "y_test": yt2}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SCORE_CACHE, **out)
    print(f"saved {SCORE_CACHE} | normal={normal.shape} "
          f"test={test.shape} | total {time.time() - t0:.1f}s")
    return ({"normal": normal, "val": val, "test": test},
            {"y_val": yv2, "y_test": yt2})


def base_scores():
    a = np.load(ALL_DAILY)
    o = np.load(OLD_DFA)
    rn = _tail_z(a["raw_n"], a["raw_n"])
    rv = _tail_z(a["raw_v"], a["raw_n"])
    rt = _tail_z(a["raw_t"], a["raw_n"])
    mn = _tail_z(a["micnw_n"], a["micnw_n"])
    mv = _tail_z(a["micnw_v"], a["micnw_n"])
    mt = _tail_z(a["micnw_t"], a["micnw_n"])
    return {
        "DCdetector": {"normal": a["dc_n"], "val": a["dc_v"],
                       "test": a["dc_t"]},
        "OLD-DFA-TCNwhiten": {"normal": o["normal"], "val": o["val"],
                              "test": o["test"]},
        "COPOD(raw)+COPOD(MICN-latentWhiten)[maxZ]": {
            "normal": np.maximum(rn, mn),
            "val": np.maximum(rv, mv),
            "test": np.maximum(rt, mt),
        },
    }, a["y_test"].astype(int), a["y_val"].astype(int)


def evaluate(name, variant, normal, test, y):
    thr = float(np.percentile(normal, 99))
    met, _ = _metrics(y, test, thr)
    return {
        "base_model": name, "variant": variant, "threshold": thr,
        "Precision": met["Precision"], "Recall": met["Recall"],
        "F1": met["F1"], "PA_F1": met["PA_F1"],
        "AUC": met["AUC"], "PR_AUC": met["PR_AUC"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--out-dir", default=str(OUT))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device("auto")
    tf, tf_y = ensure_transformer_scores(device, retrain=args.retrain)
    bases, base_y, base_yv = base_scores()

    # Common alignment: both score series start at target t+1 (index 60);
    # the Transformer series is a few points shorter at the END, so use
    # the first min-length points (start-aligned), not the tail.
    Lt = min(len(tf["test"]), len(base_y))
    Ln = len(tf["normal"])
    y = base_y[:Lt]
    if len(tf_y["y_test"]) != Lt:
        Lt = min(Lt, len(tf_y["y_test"]))
        y = base_y[:Lt]
    if not np.array_equal(y, tf_y["y_test"][:Lt]):
        print("WARNING: test labels differ between base and Transformer")
    Lv = min(len(tf["val"]), len(base_yv))
    yv = base_yv[:Lv]
    if not np.array_equal(yv, tf_y["y_val"][:Lv]):
        print("WARNING: validation labels differ between base and "
              "Transformer")
    print(f"aligned lengths: normal={Ln}, val={Lv}, test={Lt}")

    rows = []
    # Transformer alone
    tf_test = tf["test"][:Lt]
    rows.append(evaluate("Transformer (H=40, first)", "before",
                         tf["normal"], tf_test, y))
    # base alone (start-aligned)
    aligned = {}
    for name, s in bases.items():
        n = s["normal"][:Ln]
        t = s["test"][:Lt]
        aligned[name] = (n, t)
        rows.append(evaluate(name, "before", n, t, y))

    # z-transform for fusion
    ztf_n = _tail_z(tf["normal"], tf["normal"])
    ztf_t = _tail_z(tf_test, tf["normal"])
    for name, (bn, bt) in aligned.items():
        zb_n = _tail_z(bn, bn)
        zb_t = _tail_z(bt, bn)
        for w in (0.5, 0.7):
            fn = w * zb_n + (1.0 - w) * ztf_n
            ft = w * zb_t + (1.0 - w) * ztf_t
            rows.append(evaluate(name, f"fuse mean w={w:.1f}", fn, ft, y))
        fn = np.maximum(zb_n, ztf_n)
        ft = np.maximum(zb_t, ztf_t)
        rows.append(evaluate(name, "fuse max", fn, ft, y))

    # validation AUC for fusion-weight selection (threshold-free)
    val_auc = {"Transformer (H=40, first)": float(
        roc_auc_score(yv, tf["val"][:Lv]))}
    ztf_v = _tail_z(tf["val"], tf["normal"])[:Lv]
    for name, (bn, bt) in aligned.items():
        bv = bases[name]["val"][:Lv]
        val_auc[(name, "before")] = float(roc_auc_score(yv, bv))
        zb_v = _tail_z(bv, bases[name]["normal"])
        for w in (0.5, 0.7):
            fv = w * zb_v + (1.0 - w) * ztf_v
            val_auc[(name, f"fuse mean w={w:.1f}")] = float(
                roc_auc_score(yv, fv))
        fv = np.maximum(zb_v, ztf_v)
        val_auc[(name, "fuse max")] = float(roc_auc_score(yv, fv))

    df = pd.DataFrame(rows)

    def _val_key(r):
        if str(r.base_model).startswith("Transformer"):
            return r.base_model
        return (r.base_model, r.variant)

    df["val_AUC"] = [val_auc[_val_key(r)] for _, r in df.iterrows()]
    # deltas vs the base's own before row
    for base in bases:
        b = df[(df.base_model == base) & (df.variant == "before")]
        if b.empty:
            continue
        f1 = float(b.F1.iloc[0])
        auc = float(b.AUC.iloc[0])
        mask = (df.base_model == base) & (df.variant != "before")
        df.loc[mask, "dF1_vs_base"] = df.loc[mask, "F1"] - f1
        df.loc[mask, "dAUC_vs_base"] = df.loc[mask, "AUC"] - auc
    df.to_csv(out_dir / "fusion_results.csv", index=False,
              encoding="utf-8-sig")

    # markdown
    lines = [
        "# Transformer forecast-error fusion on SWaT", "",
        f"- Transformer: H={H} one-step forecast-error score "
        "(`first`, Normal99).",
        "- Base scores: DCdetector, OLD-DFA-TCNwhiten[maxZ], "
        "COPOD(raw)+COPOD(MICN-latentWhiten)[maxZ].",
        "- Scores are aligned to the same test points and transformed with "
        "the training-normal ECDF tail z-score before fusion.",
        "- Threshold: Normal99 (99th percentile of the fused normal score).",
        "",
        "## Before vs after fusion", "",
        "| base model | variant | Precision | Recall | F1 | PA-F1 | AUC | "
        "val AUC | dF1 vs base | dAUC vs base |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        d1 = "" if pd.isna(r.get("dF1_vs_base")) else f"{r.dF1_vs_base:+.4f}"
        d2 = "" if pd.isna(r.get("dAUC_vs_base")) else f"{r.dAUC_vs_base:+.4f}"
        lines.append(
            f"| {r.base_model} | {r.variant} | {r.Precision:.4f} | "
            f"{r.Recall:.4f} | {r.F1:.4f} | {r.PA_F1:.4f} | "
            f"{r.AUC:.4f} | {r.val_AUC:.4f} | {d1} | {d2} |")
    lines += ["", "## Best variant per base model (by F1)", "",
              "| base model | best variant | Precision | Recall | F1 | "
              "PA-F1 | AUC | val AUC |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for base in bases:
        sub = df[df.base_model == base]
        r = sub.loc[sub.F1.idxmax()]
        lines.append(f"| {base} | {r.variant} | {r.Precision:.4f} | "
                     f"{r.Recall:.4f} | {r.F1:.4f} | {r.PA_F1:.4f} | "
                     f"{r.AUC:.4f} | {r.val_AUC:.4f} |")
    lines += ["", "## Best variant per base model (by validation AUC)", "",
              "| base model | best variant | val AUC | test F1 | test AUC |",
              "|---|---|---:|---:|---:|"]
    for base in bases:
        sub = df[df.base_model == base]
        r = sub.loc[sub.val_AUC.idxmax()]
        lines.append(f"| {base} | {r.variant} | {r.val_AUC:.4f} | "
                     f"{r.F1:.4f} | {r.AUC:.4f} |")
    lines += ["", "## Notes", "",
              "- `before` rows use the same start-aligned test points "
              "(target t+1 = index 60) as the fused rows; the Transformer "
              "row is shared by all three comparisons.",
              "- Weighted mean uses `w * base + (1-w) * Transformer` after "
              "the ECDF tail z-score.",
              "- F1/AUC use Normal99 thresholds on the test split; "
              "`val_AUC` is threshold-free and is the honest criterion for "
              "selecting a fusion weight (no test labels).",
              "- The tiny DC+Transformer w=0.7 test-F1 gain is not selected "
              "by validation AUC; treat it as noise.",
              ""]
    (out_dir / "FUSION_COMPARISON.md").write_text(
        "\n".join(lines), encoding="utf-8")

    print(df.round(4).to_string(index=False))
    print(f"\nwrote {out_dir / 'FUSION_COMPARISON.md'}")


if __name__ == "__main__":
    main()
