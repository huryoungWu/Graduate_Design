# -*- coding: utf-8 -*-
"""Merge the SWaT detection-horizon best rows into the master CSV.

For the ``swat`` dataset, removes the old ``* forecast-error only`` rows
from FORECAST_RECON_COMPARE and inserts the best first-step / Normal99
result per model from runs/detection_horizon_sweep/results.csv.
Other datasets are untouched.  A one-time .bak copy is kept.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from detection_horizon_report import MASTER_COLS, best_first_rows  # noqa: E402

RC = ROOT / "runs" / "recon_comparison"
MASTER = RC / "ALL_DATASETS_ALL_MODELS.csv"
BEST = RC / "ALL_DATASETS_BEST.csv"


def main():
    df = pd.read_csv(MASTER)
    new = best_first_rows()
    if new.empty:
        raise SystemExit("detection results not available")

    mask = ((df.dataset == "swat")
            & df.model.astype(str).str.endswith("forecast-error only"))
    n_old = int(mask.sum())
    print(f"replacing {n_old} old SWaT forecast-error-only rows")
    print(df.loc[mask, ["model", "P", "R", "F1", "source"]].to_string(
        index=False))

    backup = MASTER.with_name(MASTER.name + ".bak")
    if not backup.exists():
        shutil.copy2(MASTER, backup)
        print(f"backup: {backup}")

    out = pd.concat([df.loc[~mask], new], ignore_index=True)
    out = out.reindex(columns=MASTER_COLS)
    # keep a stable order: dataset, then F1 descending within each dataset
    out["_ds"] = out.dataset
    out = (out.sort_values(["_ds", "F1"], ascending=[True, False],
                           na_position="last")
           .drop(columns="_ds")
           .reset_index(drop=True))
    out.to_csv(MASTER, index=False, encoding="utf-8-sig")
    print(f"wrote {MASTER} rows={len(out)}")

    # sanity: SWaT best row still the same (new F1 must not exceed it)
    b = pd.read_csv(BEST)
    sw = b[b.dataset == "swat"]
    if len(sw):
        best_f1 = float(sw.F1.iloc[0])
        new_best = float(new.F1.max())
        print(f"SWaT best F1 in best table={best_f1:.4f}; "
              f"new rows max F1={new_best:.4f}")
        if new_best > best_f1 + 1e-12:
            print("WARNING: new row exceeds ALL_DATASETS_BEST for SWaT; "
                  "recompute the best table before publishing.")
    print(new[["model", "P", "R", "F1", "PA_F1", "AUC"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
