# -*- coding: utf-8 -*-
"""Build per-model score series on the 10 clean datasets.

The model list and score pipelines are the ones used for the SWaT dynamic-
threshold study (``_scripts/dynamic_threshold_swat_all_models.py``).  For
every dataset we cache ``sn / sv / st / yv / yt`` so the cross-dataset
dynamic-threshold report can be regenerated without retraining.

Model configurations are fixed to the SWaT table choices:
    Transformer H=40, LSTM H=30, TCN H=60, MICN H=60,
    ModernTCN H=20, iTransformer H=20.

Usage:
    python -I _scripts/cross_dataset_dynamic_scores.py --datasets batadal
    python -I _scripts/cross_dataset_dynamic_scores.py --datasets all
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "_scripts"))

import dynamic_threshold_swat_all_models as sw  # noqa: E402

DATASETS = [
    "batadal", "leakdb_hanoi1000", "leakdb_hanoi500", "leakdb_net1",
    "psm", "sml_machine-1-1", "sml_machine-1-2", "sml_machine-2-1",
    "swat", "wadi",
]
SCORE_ROOT = ROOT / "runs" / "cross_dataset_dynamic" / "scores"
SWAT_SCORES = ROOT / "runs" / "dynamic_threshold_swat" / "scores"


def set_dataset(ds: str) -> None:
    sw.CACHE = ROOT / "runs" / "multidataset" / ds
    sw.DAILY = ROOT / "runs" / "all_daily_scores" / f"{ds}.npz"
    sw.FOUR = ROOT / "runs" / "four_branch_scores" / f"{ds}.npz"
    sw._DATA = None


def score_path(ds: str, slug: str) -> Path:
    return SCORE_ROOT / ds / f"{slug}.npz"


def save_scores(ds: str, slug: str, d: dict) -> None:
    p = score_path(ds, slug)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, sn=d["sn"], sv=d["sv"], st=d["st"],
                        yv=d["yv"], yt=d["yt"])


def load_scores(ds: str, slug: str) -> dict:
    p = score_path(ds, slug)
    if not p.exists() and ds == "swat":
        p = SWAT_SCORES / f"{slug}.npz"
    z = np.load(p)
    return {k: z[k] for k in ("sn", "sv", "st", "yv", "yt")}


def _expected_table():
    p = ROOT / "runs" / "recon_comparison" / "ALL_DATASETS_ALL_MODELS.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    return df[df.family == "industrial_multivariate_clean"]


def build_dataset(ds: str, only=None, force=False, expected=None):
    set_dataset(ds)
    print(f"\n[dataset] {ds}", flush=True)
    for spec in sw.MODELS:
        if only and spec["slug"] not in only:
            continue
        p = score_path(ds, spec["slug"])
        if p.exists() and not force:
            print(f"  [skip] {spec['slug']}", flush=True)
            continue
        if ds == "swat" and (SWAT_SCORES / f"{spec['slug']}.npz").exists():
            # SWaT caches already exist from the previous study.
            z = np.load(SWAT_SCORES / f"{spec['slug']}.npz")
            d = {k: z[k] for k in ("sn", "sv", "st", "yv", "yt")}
            save_scores(ds, spec["slug"], d)
            print(f"  [copy] {spec['slug']}", flush=True)
            continue
        t0 = time.time()
        print(f"  [build] {spec['slug']} ({spec['builder']})", flush=True)
        try:
            d = sw.build_scores(spec)
        except Exception as exc:  # noqa: BLE001
            print(f"  [fail ] {spec['slug']}: {type(exc).__name__}: {exc}",
                  flush=True)
            continue
        save_scores(ds, spec["slug"], d)
        met = sw.metrics(d["yt"], d["st"],
                         d["st"] > np.percentile(d["sn"], 99))
        msg = (f"    {time.time() - t0:.1f}s  N99 F1={met['F1']:.4f} "
               f"PA={met['PA_F1']:.4f} AUC={met['AUC']:.4f}")
        if expected is not None:
            row = expected[(expected.dataset == ds)
                           & (expected.model == spec["label"])]
            if len(row):
                e = row.iloc[0]
                msg += (f"  table F1={e.F1:.4f} "
                        f"(d={met['F1'] - e.F1:+.4f})")
        print(msg, flush=True)
    sw._DATA = None
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["all"])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    datasets = DATASETS if args.datasets == ["all"] else args.datasets
    expected = _expected_table()
    for ds in datasets:
        if ds not in DATASETS:
            print(f"[skip] unknown dataset {ds}")
            continue
        build_dataset(ds, only=args.only, force=args.force,
                      expected=expected)
    print("\n[done]")


if __name__ == "__main__":
    main()
