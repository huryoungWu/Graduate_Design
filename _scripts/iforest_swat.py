# -*- coding: utf-8 -*-
"""Isolation Forest baseline on SWaT under the unified comparison protocol.

Protocol (same as the other pointwise rows in
``runs/recon_comparison/ALL_DATASETS_ALL_MODELS.md``):

- fit ``sklearn.ensemble.IsolationForest`` on the full training-normal split
  (unclipped input, same as the raw COPOD branch);
- point score = ``-score_samples`` (higher = more anomalous);
- aggregate with the shared 12-step window mean, drop the first 60 points so
  the score series starts at the same time origin as the window models;
- threshold = Normal99 = 99th percentile of the train-normal window scores;
- metrics: P / R / F1 / PA-F1 / AUC on the SWaT test split.

No feature scaling is applied: isolation trees split uniformly between a
feature's min/max, so per-feature monotone rescaling leaves the forest
structure unchanged (the repo's ``models/classical/isolation_forest.py``
scales only for artifact consistency).

Outputs:
    runs/recon_comparison/iforest_swat_scores.npz   score series
    runs/recon_comparison/IFOREST_SWAT.csv          one-row result

Usage:
    python -I _scripts/iforest_swat.py
    python -I _scripts/iforest_swat.py --merge   # add to master + regen MD
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from repro_anomaly_transformer.benchmark_all_models import _metrics  # noqa: E402
from repro_anomaly_transformer.robust_dfa_fusion import (  # noqa: E402
    _prep_raw, _prep_raw_normal,
)

RC = ROOT / "runs" / "recon_comparison"
CACHE = ROOT / "runs" / "multidataset" / "swat"
OUT_NPZ = RC / "iforest_swat_scores.npz"
OUT_CSV = RC / "IFOREST_SWAT.csv"
MODEL_NAME = "IsolationForest pointwise only"
SOURCE = "IFOREST_SWAT"


def load_swat(data_dir: Path):
    Xtr = np.load(data_dir / "train_X.npy")
    Xv = np.load(data_dir / "val_X.npy")
    Xt = np.load(data_dir / "test_X.npy")
    yv = np.load(data_dir / "val_y.npy").astype(int)
    yt = np.load(data_dir / "test_y.npy").astype(int)
    return Xtr, Xv, Xt, yv, yt


def run_iforest(data_dir: Path, n_estimators: int = 100, seed: int = 42):
    Xtr, Xv, Xt, yv, yt = load_swat(data_dir)
    print(f"[data] {data_dir} train={Xtr.shape} val={Xv.shape} "
          f"test={Xt.shape}", flush=True)

    model = IsolationForest(
        n_estimators=n_estimators, max_samples="auto",
        contamination="auto", max_features=1.0, bootstrap=False,
        random_state=seed, n_jobs=-1, verbose=0)
    t0 = time.time()
    model.fit(Xtr)
    fit_s = time.time() - t0

    t0 = time.time()
    sn = (-model.score_samples(Xtr)).astype(np.float64)
    sv = (-model.score_samples(Xv)).astype(np.float64)
    st = (-model.score_samples(Xt)).astype(np.float64)
    score_s = time.time() - t0
    print(f"[IsolationForest] n_estimators={n_estimators} "
          f"fit={fit_s:.1f}s score={score_s:.1f}s", flush=True)

    # shared 12-step evaluation grid
    rn = _prep_raw_normal(sn)
    rv, yv2 = _prep_raw(sv, yv)
    rt, yt2 = _prep_raw(st, yt)
    thr = float(np.percentile(rn, 99))
    met = _metrics(yt2, rt, thr)[0]

    nv = min(len(rv), len(yv2))
    nt = min(len(rt), len(yt2))
    return dict(sn=sn, sv=sv, st=st, rn=rn, rv=rv[:nv], rt=rt[:nt],
                yv=yv2[:nv], yt=yt2[:nt], threshold=thr, metrics=met,
                fit_s=fit_s, score_s=score_s, n_estimators=n_estimators,
                seed=seed)


def report(res):
    met = res["metrics"]
    print(f"\n[result] Normal99 threshold = {res['threshold']:.6g}  "
          f"test points={len(res['yt'])}  "
          f"positive={100 * res['yt'].mean():.1f}%")
    print("| model | P | R | F1 | PA-F1 | AUC | FPR |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    print(f"| {MODEL_NAME} | {met['Precision']:.4f} | {met['Recall']:.4f} | "
          f"{met['F1']:.4f} | {met['PA_F1']:.4f} | {met['AUC']:.4f} | "
          f"{met['FPR']:.4f} |")


def save(res):
    RC.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_NPZ, sn=res["sn"], sv=res["sv"], st=res["st"],
        rn=res["rn"], rv=res["rv"], rt=res["rt"],
        yv=res["yv"].astype(np.int8), yt=res["yt"].astype(np.int8),
        threshold=np.float64(res["threshold"]))
    met = res["metrics"]
    row = {
        "dataset": "swat", "model": MODEL_NAME,
        "Normal99_Precision": met["Precision"], "Normal99_Recall": met["Recall"],
        "Normal99_F1": met["F1"], "Normal99_PA_F1": met["PA_F1"],
        "Normal99_AUC": met["AUC"], "Normal99_FPR": met["FPR"],
        "threshold": res["threshold"], "n": len(res["yt"]),
        "n_estimators": res["n_estimators"], "seed": res["seed"],
        "fit_s": res["fit_s"], "score_s": res["score_s"],
    }
    pd.DataFrame([row]).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"[save] {OUT_NPZ}\n[save] {OUT_CSV}")


def _update_md(md_path: Path, r):
    """Insert the row into the SWaT table only (keep the rest untouched)."""
    text = md_path.read_text(encoding="utf-8")
    start = text.index("### swat")
    end = text.index("### wadi", start)
    lines = text[start:end].splitlines()
    hi = next(i for i, ln in enumerate(lines) if ln.startswith("| best | model |"))
    di = hi + 2
    rows = []
    while di < len(lines) and lines[di].startswith("|"):
        rows.append(lines[di])
        di += 1
    if any(f"| {r.model} |" in ln for ln in rows):
        print(f"[md] {r.model} already present")
        return
    rows.append(f"|  | {r.model} | {r.Normal99_Precision:.3f} | "
                f"{r.Normal99_Recall:.3f} | {r.Normal99_F1:.3f} | "
                f"{r.Normal99_PA_F1:.3f} | {r.Normal99_AUC:.3f} | {SOURCE} |")
    rows.sort(key=lambda ln: -float(ln.split("|")[5]))
    new_sec = "\n".join(lines[:hi + 2] + rows).rstrip("\n") + "\n\n"
    text = text[:start] + new_sec + text[end:]
    # inventory: models per clean dataset (min–max over the 10 datasets)
    import re
    clean = pd.read_csv(RC / "ALL_DATASETS_ALL_MODELS.csv")
    clean = clean[clean.family == "industrial_multivariate_clean"]
    counts = clean.groupby("dataset").size()
    text = re.sub(
        r"\| industrial_multivariate_clean \| \d+ \| \d+–\d+ \|",
        f"| industrial_multivariate_clean | {clean.dataset.nunique()} | "
        f"{counts.min()}–{counts.max()} |", text)
    md_path.write_text(text, encoding="utf-8")
    print(f"[md] inserted {r.model} into {md_path}")


def merge_into_master():
    """Append the iForest row to the master CSV and the SWaT report table."""
    master = RC / "ALL_DATASETS_ALL_MODELS.csv"
    df = pd.read_csv(master)
    df = df[df.source != SOURCE].copy()
    r = pd.read_csv(OUT_CSV).iloc[0]
    add = {c: np.nan for c in df.columns}
    add.update({
        "dataset": "swat", "family": "industrial_multivariate_clean",
        "protocol": "pointwise", "model": r.model,
        "P": r.Normal99_Precision, "R": r.Normal99_Recall,
        "F1": r.Normal99_F1, "PA_F1": r.Normal99_PA_F1,
        "AUC": r.Normal99_AUC, "source": SOURCE,
    })
    df = pd.concat([df, pd.DataFrame([add])], ignore_index=True)
    df.to_csv(master, index=False, encoding="utf-8-sig")
    print(f"[master] appended {SOURCE}; rows={len(df)}")
    # iForest is not the SWaT best, so ALL_DATASETS_BEST.csv stays valid.
    _update_md(RC / "ALL_DATASETS_ALL_MODELS.md", r)


def main():
    ap = argparse.ArgumentParser(description="Isolation Forest on SWaT")
    ap.add_argument("--data-dir", default=str(CACHE))
    ap.add_argument("--n-estimators", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--merge", action="store_true",
                    help="append to ALL_DATASETS_ALL_MODELS.csv and "
                         "regenerate ALL_DATASETS_ALL_MODELS.md")
    args = ap.parse_args()
    res = run_iforest(Path(args.data_dir), args.n_estimators, args.seed)
    report(res)
    save(res)
    if args.merge:
        merge_into_master()


if __name__ == "__main__":
    main()
