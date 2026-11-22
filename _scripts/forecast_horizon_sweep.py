# -*- coding: utf-8 -*-
"""SWaT forecast horizon sweep: input 60 steps -> output 10..60 steps.

For every forecasting model and every output length H in
{10, 20, 30, 40, 50, 60}, train a fresh model on the normal training
windows and evaluate the per-step forecast error on the test set.
A naive persistence baseline (repeat the last input value) is included.

All models use the same budget: seq_len=60, horizon=1, batch=512,
10 epochs x 400 batches, lr=1e-4.  Metrics are in the standardized cache
space, so they are comparable across channels and horizons.

Outputs (runs/forecast_horizon_sweep/):
    results.csv             model x H: MAE/RMSE/R2, first/last-step errors
    per_step_metrics.csv    model x H x step: MAE/RMSE
    FORECAST_HORIZON_SWEEP.md
    mae_vs_pred_len.png
    rmse_vs_pred_len.png
    per_step_mae.png

Run:
    python -I _scripts/forecast_horizon_sweep.py
    python -I _scripts/forecast_horizon_sweep.py --models TCN iTransformer \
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
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.common.config import resolve_device  # noqa: E402
from models.forecasting.itransformer import (  # noqa: E402
    build_model as build_itransformer,
)
from models.forecasting.lstm import build_model as build_lstm  # noqa: E402
from models.forecasting.micn import build_model as build_micn  # noqa: E402
from models.forecasting.moderntcn import (  # noqa: E402
    build_model as build_moderntcn,
)
from models.forecasting.tcn import build_model as build_tcn  # noqa: E402
from models.forecasting.transformer import (  # noqa: E402
    build_model as build_transformer,
)
from repro_anomaly_transformer.robust_dfa_fusion import (  # noqa: E402
    _clip_train,
)

CACHE = ROOT / "runs" / "multidataset" / "swat"
OUT = ROOT / "runs" / "forecast_horizon_sweep"
BUILDERS = {
    "TCN": build_tcn,
    "ModernTCN": build_moderntcn,
    "MICN": build_micn,
    "LSTM": build_lstm,
    "Transformer": build_transformer,
    "iTransformer": build_itransformer,
}
ORDER = ["TCN", "ModernTCN", "MICN", "LSTM", "Transformer", "iTransformer"]


class HorizonDS(Dataset):
    """x=[seq_len,C], y=[pred_len,C] starting at t+horizon."""

    def __init__(self, X, seq_len, pred_len, horizon=1, n_windows=None):
        self.X = torch.tensor(np.asarray(X), dtype=torch.float32)
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.horizon = max(1, int(horizon))
        natural = max(0, len(self.X) - self.seq_len - self.horizon
                      - self.pred_len + 2)
        self.n = natural if n_windows is None else min(natural, int(n_windows))

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        start = i + self.seq_len + self.horizon - 1
        return (self.X[i:i + self.seq_len],
                self.X[start:start + self.pred_len])


def train_one(name, pred_len, Xtr, args, device):
    torch.manual_seed(args.seed)
    model = BUILDERS[name](Xtr.shape[1], args.seq_len, pred_len).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    ds = HorizonDS(Xtr, args.seq_len, pred_len, args.horizon)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=0, drop_last=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        for i, (x, y) in enumerate(loader):
            if i >= args.max_batches:
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
    return model.eval(), time.time() - t0, n_params


@torch.inference_mode()
def evaluate(model, Xte, pred_len, n_eval, args, device):
    ds = HorizonDS(Xte, args.seq_len, pred_len, args.horizon,
                   n_windows=n_eval)
    loader = DataLoader(ds, batch_size=args.eval_batch, shuffle=False,
                        num_workers=0)
    abs_sum = np.zeros(pred_len, dtype=np.float64)
    sq_sum = np.zeros(pred_len, dtype=np.float64)
    sse = sy = sy2 = 0.0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        pred = model(x)
        err = pred - y
        abs_sum += err.abs().sum(dim=(0, 2)).cpu().numpy()
        sq_sum += (err * err).sum(dim=(0, 2)).cpu().numpy()
        sse += float((err * err).sum())
        sy += float(y.sum())
        sy2 += float((y * y).sum())
        total += y.numel()
    per_step_count = (total // pred_len)
    mae_step = abs_sum / per_step_count
    mse_step = sq_sum / per_step_count
    rmse_step = np.sqrt(mse_step)
    sst = sy2 - sy * sy / max(total, 1)
    r2 = 1.0 - sse / sst if sst > 0 else float("nan")
    return {
        "MAE": float(mae_step.mean()),
        "RMSE": float(np.sqrt(mse_step.mean())),
        "R2": float(r2),
        "MAE_step1": float(mae_step[0]),
        "MAE_step_last": float(mae_step[-1]),
        "RMSE_step1": float(rmse_step[0]),
        "RMSE_step_last": float(rmse_step[-1]),
    }, mae_step, rmse_step


def persistence_steps(Xte, n_eval, seq_len, hmax):
    """Per-step MAE/RMSE of repeating the last input value."""
    last = np.asarray(Xte[seq_len - 1:seq_len - 1 + n_eval],
                      dtype=np.float64)
    mae, rmse, mse = [], [], []
    for k in range(1, hmax + 1):
        target = np.asarray(
            Xte[seq_len + k - 1:seq_len + k - 1 + n_eval], dtype=np.float64)
        err = last - target
        mae.append(float(np.abs(err).mean()))
        mse.append(float((err * err).mean()))
        rmse.append(float(np.sqrt((err * err).mean())))
    return np.asarray(mae), np.asarray(rmse), np.asarray(mse)


def write_markdown(results, per_step, args, path):
    lines = [
        "# SWaT forecast output-length sweep", "",
        f"- Input: `seq_len={args.seq_len}`, horizon=1; output "
        f"`pred_len` in {args.horizons}.",
        f"- Budget: {args.epochs} epochs x {args.max_batches} batches, "
        f"batch={args.batch_size}, lr={args.lr}, seed={args.seed}.",
        "- Metrics in standardized cache space; lower MAE/RMSE is better, "
        "higher R2 is better.",
        "- Each model/H is trained from scratch; the persistence baseline "
        "repeats the last input value for every step.",
        "",
        "## Overall MAE (mean over all predicted steps)", "",
        "| model | " + " | ".join(f"H={h}" for h in args.horizons) + " |",
        "|---|" + "---:|" * len(args.horizons),
    ]
    piv = results.pivot_table(index="model", columns="pred_len",
                              values="MAE", aggfunc="first")
    for m in [x for x in ORDER + ["persistence"] if x in piv.index]:
        vals = [piv.loc[m, h] if h in piv.columns else np.nan
                for h in args.horizons]
        lines.append(f"| {m} | " +
                     " | ".join(f"{v:.4f}" if np.isfinite(v) else "—"
                                for v in vals) + " |")
    lines += ["", "## Overall RMSE", "",
              "| model | " + " | ".join(f"H={h}" for h in args.horizons) + " |",
              "|---|" + "---:|" * len(args.horizons)]
    piv = results.pivot_table(index="model", columns="pred_len",
                              values="RMSE", aggfunc="first")
    for m in [x for x in ORDER + ["persistence"] if x in piv.index]:
        vals = [piv.loc[m, h] if h in piv.columns else np.nan
                for h in args.horizons]
        lines.append(f"| {m} | " +
                     " | ".join(f"{v:.4f}" if np.isfinite(v) else "—"
                                for v in vals) + " |")
    lines += ["", "## First-step MAE (step 1 after the input window)", "",
              "| model | " + " | ".join(f"H={h}" for h in args.horizons) + " |",
              "|---|" + "---:|" * len(args.horizons)]
    piv = results.pivot_table(index="model", columns="pred_len",
                              values="MAE_step1", aggfunc="first")
    for m in [x for x in ORDER if x in piv.index]:
        vals = [piv.loc[m, h] if h in piv.columns else np.nan
                for h in args.horizons]
        lines.append(f"| {m} | " +
                     " | ".join(f"{v:.4f}" if np.isfinite(v) else "—"
                                for v in vals) + " |")
    lines += ["", "## Best output length per model (by overall MAE)", "",
              "| model | best H | MAE | RMSE | R2 |", "|---|---:|---:|---:|---:|"]
    for m, sub in results.groupby("model"):
        r = sub.loc[sub["MAE"].idxmin()]
        lines.append(f"| {m} | {int(r.pred_len)} | {r.MAE:.4f} | "
                     f"{r.RMSE:.4f} | {r.R2:.4f} |")
    lines += ["", "## MAE at fixed lead step k (trained output length H)", "",
              "| model | trained H | MAE@step10 | MAE@step20 | MAE@step30 | "
              "MAE@step40 | MAE@step50 | MAE@step60 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    ks = [10, 20, 30, 40, 50, 60]
    ps = per_step[per_step.model != "persistence"]
    for m in ORDER:
        sub = ps[ps.model == m]
        for h in args.horizons:
            row = sub[(sub.pred_len == h) & (sub.step.isin(ks))]
            if row.empty:
                continue
            vals = {int(r.step): r.MAE for _, r in row.iterrows()}
            cells = [f"{vals[k]:.4f}" if k in vals else "—" for k in ks]
            lines.append(f"| {m} | {h} | " + " | ".join(cells) + " |")
    lines += ["", "## Notes", "",
              "- `MAE` averages all predicted steps (1..H), so longer H "
              "includes harder far-horizon steps.",
              "- `MAE_step1` is the one-step error; it should be similar "
              "across H if training is fair.",
              "- The persistence baseline is independent of H; its per-step "
              "curve is in `per_step_metrics.csv`.",
              ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def make_plots(results, per_step, horizons, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 5))
    for m in ORDER:
        sub = results[results.model == m].sort_values("pred_len")
        ax.plot(sub.pred_len, sub.MAE, marker="o", label=m)
    p = results[results.model == "persistence"].sort_values("pred_len")
    if len(p):
        ax.plot(p.pred_len, p.MAE, "k--", marker="x", label="persistence")
    ax.set_xlabel("output length H")
    ax.set_ylabel("MAE (standardized)")
    ax.set_title("SWaT forecast error vs output length")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "mae_vs_pred_len.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    for m in ORDER:
        sub = results[results.model == m].sort_values("pred_len")
        ax.plot(sub.pred_len, sub.RMSE, marker="o", label=m)
    ax.set_xlabel("output length H")
    ax.set_ylabel("RMSE (standardized)")
    ax.set_title("SWaT forecast RMSE vs output length")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "rmse_vs_pred_len.png", dpi=150)
    plt.close(fig)

    # per-step MAE: one subplot per model
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), sharex=True)
    for ax, m in zip(axes.ravel(), ORDER):
        sub = per_step[(per_step.model == m) & (per_step.pred_len > 0)]
        for h in horizons:
            s = sub[sub.pred_len == h].sort_values("step")
            if len(s):
                ax.plot(s.step, s.MAE, label=f"H={h}")
        ax.set_title(m, fontsize=9)
        ax.set_xlabel("prediction step")
        ax.set_ylabel("MAE")
        ax.grid(alpha=0.22)
        ax.legend(fontsize=6)
    fig.suptitle("Per-step MAE (standardized), curves truncated at H")
    fig.tight_layout()
    fig.savefig(out_dir / "per_step_mae.png", dpi=150)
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
    ap.add_argument("--eval-batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--force", action="store_true",
                    help="rerun already completed model/H rows")
    args = ap.parse_args()
    args.horizons = sorted(set(int(h) for h in args.horizons))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    Xtr = np.load(CACHE / "train_X.npy")
    Xte = np.load(CACHE / "test_X.npy")
    Xtr, Xte = _clip_train(Xtr, Xte)
    hmax = max(args.horizons)
    n_eval = len(Xte) - args.seq_len - args.horizon - hmax + 2
    if n_eval <= 0:
        raise SystemExit("test set too short for requested horizons")
    device = resolve_device("auto")
    print(f"device={device} | train={Xtr.shape} test={Xte.shape} | "
          f"n_eval={n_eval:,} | horizons={args.horizons}", flush=True)

    res_path = out_dir / "results.csv"
    ps_path = out_dir / "per_step_metrics.csv"
    done = set()
    if res_path.exists() and not args.force:
        prev = pd.read_csv(res_path)
        done = set(zip(prev.model, prev.pred_len.astype(int)))
        res_rows = prev.to_dict("records")
    else:
        res_rows = []
    ps_rows = []
    if ps_path.exists() and not args.force:
        ps_rows = pd.read_csv(ps_path).to_dict("records")

    # persistence baseline (per step, then aggregated per H)
    p_mae, p_rmse, p_mse = persistence_steps(
        Xte, n_eval, args.seq_len, hmax)
    p_curves = pd.DataFrame({
        "model": "persistence", "pred_len": 0,
        "step": np.arange(1, hmax + 1), "MAE": p_mae, "RMSE": p_rmse})
    ps_rows = [r for r in ps_rows if r.get("model") != "persistence"]
    ps_rows += p_curves.to_dict("records")
    for h in args.horizons:
        if ("persistence", h) in done:
            continue
        res_rows = [r for r in res_rows
                    if not (r["model"] == "persistence"
                            and int(r["pred_len"]) == h)]
        res_rows.append({
            "model": "persistence", "pred_len": h, "params": 0,
            "train_time_s": 0.0,
            "MAE": float(p_mae[:h].mean()),
            "RMSE": float(np.sqrt(p_mse[:h].mean())),
            "R2": float("nan"),
            "MAE_step1": float(p_mae[0]),
            "MAE_step_last": float(p_mae[h - 1]),
            "RMSE_step1": float(p_rmse[0]),
            "RMSE_step_last": float(p_rmse[h - 1]),
        })
        done.add(("persistence", h))

    for name in args.models:
        for h in args.horizons:
            if (name, h) in done:
                print(f"[skip] {name} H={h}", flush=True)
                continue
            print(f"[run ] {name} H={h}", flush=True)
            model, train_s, n_params = train_one(name, h, Xtr, args, device)
            met, mae_step, rmse_step = evaluate(
                model, Xte, h, n_eval, args, device)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            res_rows = [r for r in res_rows
                        if not (r["model"] == name
                                and int(r["pred_len"]) == h)]
            res_rows.append({"model": name, "pred_len": h,
                             "params": n_params, "train_time_s": train_s,
                             **met})
            ps_rows = [r for r in ps_rows
                       if not (r["model"] == name
                               and int(r["pred_len"]) == h)]
            for k in range(h):
                ps_rows.append({"model": name, "pred_len": h, "step": k + 1,
                                "MAE": float(mae_step[k]),
                                "RMSE": float(rmse_step[k])})
            pd.DataFrame(res_rows).to_csv(res_path, index=False,
                                          encoding="utf-8-sig")
            pd.DataFrame(ps_rows).to_csv(ps_path, index=False,
                                         encoding="utf-8-sig")
            print(f"       MAE={met['MAE']:.4f} RMSE={met['RMSE']:.4f} "
                  f"R2={met['R2']:.4f} step1={met['MAE_step1']:.4f} "
                  f"last={met['MAE_step_last']:.4f} "
                  f"({train_s:.1f}s, {n_params:,} params)", flush=True)

    results = pd.DataFrame(res_rows)
    per_step = pd.DataFrame(ps_rows)
    results.to_csv(res_path, index=False, encoding="utf-8-sig")
    per_step.to_csv(ps_path, index=False, encoding="utf-8-sig")
    write_markdown(results, per_step,
                   argparse.Namespace(**vars(args)),
                   out_dir / "FORECAST_HORIZON_SWEEP.md")
    make_plots(results, per_step, args.horizons, out_dir)
    print(f"\nDone. Results: {res_path}")
    print(f"Report: {out_dir / 'FORECAST_HORIZON_SWEEP.md'}")


if __name__ == "__main__":
    main()
