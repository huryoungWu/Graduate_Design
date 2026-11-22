# -*- coding: utf-8 -*-
"""Compare rolling-FPR protection schemes on the SWaT Transformer score."""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (precision_recall_fscore_support,
                             roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.common.protocol import (select_threshold,
                                    select_threshold_fpr)  # noqa: E402
from models.reconstruction.usad_extended_metrics import point_adjust  # noqa: E402
from repro_anomaly_transformer.robust_dfa_fusion import (  # noqa: E402
    _prep_tcn, _prep_tcn_normal,
)

PREDS = ROOT / "runs" / "transformer_agg" / "preds.npz"
CACHE = ROOT / "runs" / "multidataset" / "swat"
OUT = ROOT / "runs" / "transformer_agg" / "ROLLING_SCHEMES.csv"


def metrics(y, s, alarm):
    alarm = np.asarray(alarm, dtype=int)
    p, r, f1, _ = precision_recall_fscore_support(
        y, alarm, average="binary", zero_division=0)
    pa = point_adjust(y, alarm)
    _, _, paf1, _ = precision_recall_fscore_support(
        y, pa, average="binary", zero_division=0)
    neg = y == 0
    auc = (float(roc_auc_score(y, s)) if len(np.unique(y)) > 1
           else float("nan"))
    return p, r, f1, paf1, float(alarm[neg].mean()), auc


def rolling_base(s, window, q, burn):
    past = pd.Series(np.asarray(s, dtype=float)).shift(1)
    thr = past.rolling(window, min_periods=max(60, window // 10)).quantile(q)
    return thr.fillna(burn).to_numpy(dtype=float)


def main():
    z = np.load(PREDS)
    yt = np.load(CACHE / "test_y.npy").astype(int)
    yv = np.load(CACHE / "val_y.npy").astype(int)
    et = ((z["pt"] - z["tt"]) ** 2).mean(1)
    ev = ((z["pv"] - z["tv"]) ** 2).mean(1)
    etr = ((z["ptr"] - z["ttr"]) ** 2).mean(1)
    s, y = _prep_tcn(et, yt)
    n = min(len(s), len(y)); s, y = s[:n], y[:n]
    sv, yv2 = _prep_tcn(ev, yv)
    nv = min(len(sv), len(yv2)); sv, yv2 = sv[:nv], yv2[:nv]
    sn = _prep_tcn_normal(etr)
    burn = float(np.percentile(sn, 99))          # Normal99
    thr_val_f1, _ = select_threshold(sv, yv2)    # ValBestF1
    thr_val_fpr, _ = select_threshold_fpr(sv, yv2, 0.01)  # ValFPR1

    rows = []
    def add(name, thr, alarm=None):
        if alarm is None:
            alarm = s > thr
        p, r, f1, pa, fpr, auc = metrics(y, s, alarm)
        rows.append({"scheme": name, "threshold": float(np.median(thr)),
                     "P": p, "R": r, "F1": f1, "PA_F1": pa,
                     "FPR": fpr, "AUC": auc})

    add("static_Normal99", np.full_like(s, burn))
    add("static_ValFPR1", np.full_like(s, thr_val_fpr))
    add("static_ValBestF1", np.full_like(s, thr_val_f1))

    for W in (3600, 21600, 86400):
        q = 0.99
        base = rolling_base(s, W, q, burn)
        tag = f"{W//3600}h"

        add(f"raw_rolling_{tag}", base)

        # A: freeze while previous point is alarm or above Normal99
        thr_a = base.copy()
        alarm_prev = bool(s[0] > thr_a[0])
        for t in range(1, len(s)):
            if alarm_prev or s[t - 1] > burn:
                thr_a[t] = thr_a[t - 1]
            else:
                thr_a[t] = base[t]
            alarm_prev = bool(s[t] > thr_a[t])
        add(f"A_freeze_{tag}", thr_a)

        # B: update buffer only with normal-like points
        buf = deque(sn[-W:].tolist(), maxlen=W)
        thr_b = np.full_like(s, burn)
        cur = burn
        for t in range(len(s)):
            if t % 60 == 0:
                cur = float(np.quantile(buf, q))
            thr_b[t] = cur
            if s[t] < 0.5 * cur:
                buf.append(float(s[t]))
        add(f"B_normal_buffer_{tag}", thr_b)

        # C: clip rolling threshold to [0.8, 2] x Normal99
        thr_c = np.clip(base, 0.8 * burn, 2.0 * burn)
        add(f"C_clip_{tag}", thr_c)

        # D: hysteresis, high=rolling, low=0.8*high
        high = base
        low = 0.8 * high
        alarm = np.zeros(len(s), dtype=bool)
        state = False
        for t in range(len(s)):
            if not state and s[t] > high[t]:
                state = True
            elif state and s[t] < low[t]:
                state = False
            alarm[t] = state
        add(f"D_hysteresis_{tag}", high, alarm)

        # E: fallback to Normal99 when rolling > 2 x Normal99
        thr_e = np.where(base > 2.0 * burn, burn, base)
        add(f"E_fallback_{tag}", thr_e)

    out = pd.DataFrame(rows)
    base_f1 = out.loc[out.scheme == "static_Normal99", "F1"].iloc[0]
    base_pa = out.loc[out.scheme == "static_Normal99", "PA_F1"].iloc[0]
    base_fpr = out.loc[out.scheme == "static_Normal99", "FPR"].iloc[0]
    out["dF1_vs_N99"] = out.F1 - base_f1
    out["dPA_vs_N99"] = out.PA_F1 - base_pa
    out["dFPR_vs_N99"] = out.FPR - base_fpr
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    print("N99", round(burn, 4), "ValFPR1", round(thr_val_fpr, 4),
          "ValBestF1", round(thr_val_f1, 4))
    print(out.round(4).to_string(index=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
