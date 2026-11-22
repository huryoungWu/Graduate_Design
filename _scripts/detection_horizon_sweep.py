# -*- coding: utf-8 -*-
"""SWaT forecast-based anomaly detection across output lengths H=10..60.

For every forecasting model and every H, train a fresh model (same budget
as forecast_horizon_sweep), then build two pointwise anomaly scores:

- ``first``: one-step-ahead MSE (first output of the H-step model),
  assigned to t+1.  This is the same score as the document's
  "forecast-error only" protocol.
- ``multi``: at each target time s, average the squared errors of all
  H-step forecasts that cover s (H forecasts per interior point).

Thresholds:
- ``Normal99``: 99th percentile of the 12-step-mean score on normal
  training windows.
- ``ValBestF1``: F1-maximizing threshold on the validation split.

Metrics: Precision / Recall / F1 / PA-F1 / AUC / PR-AUC on the test split.

Outputs (runs/detection_horizon_sweep/):
    results.csv
    DETECTION_HORIZON_SWEEP.md
    f1_vs_pred_len_first.png
    f1_vs_pred_len_multi.png

Run:
    python -I _scripts/detection_horizon_sweep.py
    python -I _scripts/detection_horizon_sweep.py --models TCN \
        --horizons 10 60 --epochs 1 --max-batches 20   # smoke test
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from models.common.config import resolve_device  # noqa: E402
from models.common.protocol import select_threshold  # noqa: E402
from forecast_horizon_sweep import (  # noqa: E402
    BUILDERS, CACHE, ORDER, HorizonDS, train_one,
)
from repro_anomaly_transformer.benchmark_all_models import _metrics  # noqa: E402
from repro_anomaly_transformer.robust_dfa_fusion import (  # noqa: E402
    _clip_train, _prep_tcn, _win_mean,
)

OUT = ROOT / "runs" / "detection_horizon_sweep"
SCORE_TYPES = ["first", "multi"]
THR_TYPES = ["Normal99", "ValBestF1"]


def _loader(X, seq_len, pred_len, n_windows, batch):
    ds = HorizonDS(X, seq_len, pred_len, horizon=1, n_windows=n_windows)
    return DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0)


@torch.inference_mode()
def scores_both(model, X, seq_len, pred_len, device, batch):
    """Return (first-step score, multi-horizon pointwise score)."""
    n = len(X) - seq_len - pred_len + 1
    loader = _loader(X, seq_len, pred_len, n, batch)
    first = np.empty(n, dtype=np.float64)
    ssum = np.zeros(len(X), dtype=np.float64)
    cnt = np.zeros(len(X), dtype=np.float64)
    pos = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        pred = model(x)
        err = ((pred - y) ** 2).mean(dim=2).cpu().numpy()  # (B, H)
        b = len(err)
        first[pos:pos + b] = err[:, 0]
        base = pos + seq_len
        for k in range(pred_len):
            ssum[base + k:base + k + b] += err[:, k]
            cnt[base + k:base + k + b] += 1.0
        pos += b
    multi = ssum[seq_len:] / np.maximum(cnt[seq_len:], 1.0)
    return first, multi


def evaluate_score(name, score_tr, score_v, score_t, yv, yt):
    """Return metric rows for one score type at both threshold rules."""
    sn = _win_mean(score_tr, 12)
    sv, yv2 = _prep_tcn(score_v, yv)
    st, yt2 = _prep_tcn(score_t, yt)
    thr_n99 = float(np.percentile(sn, 99))
    thr_val, _ = select_threshold(sv, yv2)
    rows = []
    for thr_type, thr in [("Normal99", thr_n99),
                          ("ValBestF1", float(thr_val))]:
        met, _ = _metrics(yt2, st, thr)
        rows.append({
            "model": name, "score_type": None, "threshold_type": thr_type,
            "threshold": float(thr),
            "Precision": met["Precision"], "Recall": met["Recall"],
            "F1": met["F1"], "PA_F1": met["PA_F1"],
            "AUC": met["AUC"], "PR_AUC": met["PR_AUC"],
            "normal_score": float(st[yt2 == 0].mean()),
            "attack_score": float(st[yt2 == 1].mean()),
        })
    return rows


def fit_one(name, pred_len, Xtr, Xv, Xt, yv, yt, args, device):
    model, train_s, n_params = train_one(name, pred_len, Xtr, args, device)
    t0 = time.time()
    s_first_tr, s_multi_tr = scores_both(
        model, Xtr, args.seq_len, pred_len, device, args.eval_batch)
    s_first_v, s_multi_v = scores_both(
        model, Xv, args.seq_len, pred_len, device, args.eval_batch)
    s_first_t, s_multi_t = scores_both(
        model, Xt, args.seq_len, pred_len, device, args.eval_batch)
    score_s = time.time() - t0
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    rows = []
    for score_type, (tr, v, t) in [("first", (s_first_tr, s_first_v,
                                               s_first_t)),
                                   ("multi", (s_multi_tr, s_multi_v,
                                               s_multi_t))]:
        for r in evaluate_score(name, tr, v, t, yv, yt):
            r.update({"score_type": score_type, "pred_len": pred_len,
                      "params": n_params, "train_time_s": train_s,
                      "score_time_s": score_s})
            rows.append(r)
    return rows


def write_markdown(df, args, path):
    lines = [
        "# SWaT forecast-based anomaly detection vs output length", "",
        f"- Input `seq_len={args.seq_len}`, horizon=1, output length H in "
        f"{args.horizons}.",
        f"- Budget: {args.epochs} epochs x {args.max_batches} batches, "
        f"batch={args.batch_size}, lr={args.lr}, seed={args.seed}.",
        "- `first`: one-step-ahead MSE (first output), assigned to t+1.",
        "- `multi`: pointwise average MSE of all H-step forecasts covering "
        "each target time.",
        "- Normal99 threshold = 99th percentile of the 12-step-mean score "
        "on normal training windows.",
        "- ValBestF1 threshold = F1-maximising threshold on validation.",
        "- Metrics on the test split; PA-F1 is point-adjusted F1.",
        "",
    ]
    for score_type in SCORE_TYPES:
        for thr_type in THR_TYPES:
            sub = df[(df.score_type == score_type)
                     & (df.threshold_type == thr_type)]
            if sub.empty:
                continue
            lines += [f"## {score_type} score / {thr_type} threshold", "",
                      "| model | H | Precision | Recall | F1 | PA-F1 | AUC | "
                      "PR-AUC |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
            for _, r in sub.sort_values(["model", "pred_len"]).iterrows():
                lines.append(
                    f"| {r.model} | {int(r.pred_len)} | {r.Precision:.4f} | "
                    f"{r.Recall:.4f} | {r.F1:.4f} | {r.PA_F1:.4f} | "
                    f"{r.AUC:.4f} | {r.PR_AUC:.4f} |")
            lines.append("")
    # best H per model by F1 at the primary protocol
    sub = df[(df.score_type == "first")
             & (df.threshold_type == "Normal99")]
    lines += ["## Best H per model (first score, Normal99)", "",
              "| model | best H | Precision | Recall | F1 | PA-F1 | AUC |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for m, s in sub.groupby("model"):
        r = s.loc[s.F1.idxmax()]
        lines.append(f"| {m} | {int(r.pred_len)} | {r.Precision:.4f} | "
                     f"{r.Recall:.4f} | {r.F1:.4f} | {r.PA_F1:.4f} | "
                     f"{r.AUC:.4f} |")
    lines += ["", "## Notes", "",
              "- `first` is directly comparable to the document's existing "
              "forecast-error-only rows.",
              "- `multi` uses all H outputs; longer H averages more "
              "far-horizon errors, which can dilute short attacks.",
              "- Recall is reported at both thresholds; Normal99 is the "
              "deployable rule, ValBestF1 is the validation-tuned upper "
              "reference.",
              ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def make_plots(df, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for score_type in SCORE_TYPES:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
        for ax, thr_type in zip(axes, THR_TYPES):
            sub = df[(df.score_type == score_type)
                     & (df.threshold_type == thr_type)]
            for m in ORDER:
                s = sub[sub.model == m].sort_values("pred_len")
                if len(s):
                    ax.plot(s.pred_len, s.F1, marker="o", label=m)
            ax.set_title(f"{score_type} score / {thr_type}")
            ax.set_xlabel("output length H")
            ax.set_ylabel("F1")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out_dir / f"f1_vs_pred_len_{score_type}.png", dpi=150)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=ORDER, choices=ORDER)
    ap.add_argument("--horizons", nargs="*", type=int,
                    default=[10, 20, 30, 40, 50, 60])
    ap.add_argument("--seq-len", type=int, default=60)
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--max-batches", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--eval-batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    args.horizons = sorted(set(int(h) for h in args.horizons))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    Xtr = np.load(CACHE / "train_X.npy")
    Xv = np.load(CACHE / "val_X.npy")
    Xt = np.load(CACHE / "test_X.npy")
    yv = np.load(CACHE / "val_y.npy").astype(int)
    yt = np.load(CACHE / "test_y.npy").astype(int)
    Xtr, Xv, Xt = _clip_train(Xtr, Xv, Xt)
    device = resolve_device("auto")
    print(f"device={device} | train={Xtr.shape} val={Xv.shape} "
          f"test={Xt.shape} | horizons={args.horizons}", flush=True)

    res_path = out_dir / "results.csv"
    done = set()
    rows = []
    if res_path.exists() and not args.force:
        prev = pd.read_csv(res_path)
        rows = prev.to_dict("records")
        done = set(zip(prev.model, prev.pred_len.astype(int)))
    for name in args.models:
        for h in args.horizons:
            if (name, h) in done:
                print(f"[skip] {name} H={h}", flush=True)
                continue
            print(f"[run ] {name} H={h}", flush=True)
            new_rows = fit_one(name, h, Xtr, Xv, Xt, yv, yt, args, device)
            rows = [r for r in rows
                    if not (r["model"] == name
                            and int(r["pred_len"]) == h)]
            rows += new_rows
            pd.DataFrame(rows).to_csv(res_path, index=False,
                                      encoding="utf-8-sig")
            for r in new_rows:
                if (r["threshold_type"] == "Normal99"):
                    print(f"       {r['score_type']:5s} "
                          f"P={r['Precision']:.4f} R={r['Recall']:.4f} "
                          f"F1={r['F1']:.4f} PA={r['PA_F1']:.4f} "
                          f"AUC={r['AUC']:.4f} "
                          f"({r['train_time_s']:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(res_path, index=False, encoding="utf-8-sig")
    write_markdown(df, args, out_dir / "DETECTION_HORIZON_SWEEP.md")
    make_plots(df, out_dir)
    print(f"\nDone. Results: {res_path}")
    print(f"Report: {out_dir / 'DETECTION_HORIZON_SWEEP.md'}")


if __name__ == "__main__":
    main()
