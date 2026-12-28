# -*- coding: utf-8 -*-
"""离线运行：itransformer_revin 绝对基准模型（独立脚本，不改原有代码）。

模型结构：经典 iTransformer 倒置主干 + 输入窗口级 RevIN（逐样本、逐通道实例归一化）。
不再包含其他改进变体；只保留 itransformer_revin 基准模型。

默认输出到 forecasting/results_itransformer_residual_opt_H60/{direct|rolling}/itransformer_revin/<dataset>/H60/metrics.json
支持断点续跑；已有 metrics.json 会自动跳过，加 --force 强制重跑。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
FORE = ROOT / "forecasting"
sys.path.insert(0, str(FORE))
import data as D  # noqa: E402
import models as M  # noqa: E402
import run as R  # noqa: E402

D.CACHE = FORE / "cache_clean"

DEFAULT_DATASETS = ["leakdb_hanoi1000", "leakdb_net1", "mianyang", "psm",
                    "swat", "wadi", "wuhan"]
ALL_DATASETS = ["batadal", "leakdb_hanoi1000", "leakdb_hanoi500",
                "leakdb_net1", "mianyang", "psm", "sml_machine-1-1",
                "sml_machine-1-2", "sml_machine-2-1", "swat", "wadi", "wuhan"]
ALL_MODELS = ["itransformer_revin"]
ALIASES = {
    "baseline": "itransformer_revin",
    "revin": "itransformer_revin",
}
# 与当前经典 iTransformer 配置保持一致
BASE_CFG = dict(d_model=128, nhead=8, num_layers=3, dim_ff=256, dropout=0.1)

VARIANTS = {
    "itransformer_revin": {"revin": True},
}


# ----------------------------------------------------------------------
# 工具
# ----------------------------------------------------------------------
def parse_list_args(raw, default, allowed, kind):
    vals = []
    if raw is None:
        vals = list(default)
    else:
        for item in raw:
            s = str(item).strip().strip("[]")
            for x in s.split(","):
                x = x.strip().strip("\"'").strip()
                if x:
                    vals.append(x)
    if len(vals) == 1 and vals[0].lower() in ("all", "*"):
        return list(allowed)
    out = []
    for x in vals:
        x = ALIASES.get(x, x) if kind == "models" else x
        if x not in allowed:
            raise SystemExit(f"未知 {kind}: {x}；可选：{allowed}")
        if x not in out:
            out.append(x)
    return out


def parse_modes(raw):
    vals = raw or ["direct"]
    out = []
    for item in vals:
        s = str(item).strip().strip("[]").lower()
        for x in s.split(","):
            x = x.strip()
            if x in ("both", "all"):
                picked = ["direct", "rolling"]
            elif x in ("direct",):
                picked = ["direct"]
            elif x in ("rolling", "recursive", "roll"):
                picked = ["rolling"]
            else:
                raise SystemExit(f"未知 mode: {x}；可选 direct / rolling / both")
            for p in picked:
                if p not in out:
                    out.append(p)
    return out


def parse_optional_cols(raw):
    if not raw:
        return None
    cols = []
    for item in raw:
        for x in str(item).strip().strip("[]").split(","):
            x = x.strip()
            if x != "":
                cols.append(int(x))
    return cols or None


def effective_max_windows(v, horizon):
    if v is None:
        return 5000 if horizon > 1 else None
    v = int(v)
    return None if v <= 0 else v


def subsample_rows(X, max_rows=200000):
    x = np.asarray(X)
    if len(x) > max_rows:
        step = int(np.ceil(len(x) / max_rows))
        x = x[::step]
    return np.nan_to_num(x.astype(np.float64, copy=False), nan=0.0,
                         posinf=0.0, neginf=0.0)


def build_static_adj(train_X, n_channels, topk=5, prior_path=None):
    """静态关系矩阵 A[C,C]（行归一化，含自环）。

    优先读取 --prior-adj-dir/<dataset>.npy|.csv（按方案要求可由工程物理连接给出）；
    若不存在则退化为训练段相关性 top-k 图（仅用于无物理先验时的离线实验）。
    """
    A = None
    if prior_path is not None and prior_path.exists():
        if prior_path.suffix.lower() == ".npy":
            arr = np.load(prior_path)
        else:
            arr = np.loadtxt(prior_path, delimiter=",")
        arr = np.asarray(arr, dtype=np.float64)
        if arr.ndim == 2 and arr.shape == (n_channels, n_channels):
            A = np.abs(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0))
            print(f"  [graph] 使用物理/先验邻接矩阵 {prior_path}")
    if A is None:
        x = subsample_rows(train_X)
        with np.errstate(all="ignore"):
            corr = np.corrcoef(x, rowvar=False)
        if n_channels == 1:
            corr = np.zeros((1, 1), dtype=np.float64)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(corr, 0.0)
        w = np.abs(corr)
        A = np.zeros_like(w)
        for i in range(n_channels):
            k = min(max(0, int(topk)), n_channels - 1)
            if k > 0:
                for j in np.argsort(-w[i])[:k]:
                    A[i, j] = w[i, j]
        A = np.maximum(A, A.T)
    A = A + np.eye(n_channels, dtype=np.float64)
    A = A / np.maximum(A.sum(axis=1, keepdims=True), 1e-8)
    return torch.tensor(A, dtype=torch.float32)


# ----------------------------------------------------------------------
# 优化后的 iTransformer 变体模型
# ----------------------------------------------------------------------
class RevINITransformer(nn.Module):
    """itransformer_revin：经典 iTransformer + 窗口级 RevIN 直接预测。"""

    def __init__(self, n_channels, seq_len, pred_len=1,
                 d_model=128, nhead=8, num_layers=3, dim_ff=256, dropout=0.1):
        super().__init__()
        self.n_channels = int(n_channels)
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.d_model = int(d_model)
        self.input_proj = nn.Linear(seq_len, d_model)
        self.var_emb = nn.Parameter(torch.randn(1, n_channels, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, pred_len)

    def forward(self, x):
        # x: [B, L, C]
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-5)
        x_in = (x - mean) / std
        h = self.input_proj(x_in.transpose(1, 2)) + self.var_emb[:, :x.size(2), :]
        h = self.encoder(h)
        out = self.head(self.norm(h)).transpose(1, 2)  # [B, H, C]
        return mean + std * out


def build_variant_model(model_name, dataset, n_channels, seq_len, pred_len,
                        train_X, args):
    if model_name != "itransformer_revin":
        raise ValueError(f"只保留绝对基准 itransformer_revin，收到: {model_name}")
    return RevINITransformer(n_channels, seq_len, pred_len, **BASE_CFG)


# ----------------------------------------------------------------------
# 训练 / 评估（协议与现有 run_horizon_sweep.py 一致）
# ----------------------------------------------------------------------
def train_one(model, Xtr, L, pred_len, gaps, args, device):
    ds = M.WindowDS(Xtr, L, pred_len, gap_positions=gaps.get("train"))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=0, drop_last=False)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.epochs))
    criterion = nn.MSELoss()
    t0 = time.time()
    last = float("nan")
    for epoch in range(args.epochs):
        model.train()
        total, seen = 0.0, 0
        for i, (x, y) in enumerate(loader):
            if args.max_batches is not None and i >= args.max_batches:
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.item()) * x.size(0)
            seen += x.size(0)
        sched.step()
        last = total / max(seen, 1)
        print(f"  [{args._model_name}] epoch {epoch + 1}/{args.epochs} "
              f"MSE={last:.6f}", flush=True)
    return time.time() - t0, last


@torch.inference_mode()
def predict_rolling_windows(model, name, X_input, X_target, seq_len, horizon,
                            device, batch=1024, max_windows=None,
                            gap_positions=None):
    """滚动递推预测（与 run_horizon_sweep.py 口径一致）。"""
    span = int(seq_len) + int(horizon)
    starts = M._valid_window_starts(len(X_input), span, gap_positions)
    n = int(len(starts))
    if n <= 0:
        return (np.zeros((0, horizon, X_input.shape[1]), np.float32),
                np.zeros((0, horizon, X_target.shape[1]), np.float32))
    v_in = np.lib.stride_tricks.sliding_window_view(X_input, span, axis=0)
    v_tg = np.lib.stride_tricks.sliding_window_view(X_target, span, axis=0)
    if max_windows is not None and n > int(max_windows):
        pick = np.unique(np.linspace(0, n - 1, int(max_windows)).astype(np.int64))
        idx = starts[pick]
        batch = min(int(batch), 512)
    else:
        idx = starts
    preds, trues = [], []

    def run_batch(pos):
        xw = v_in[pos, :, :seq_len].transpose(0, 2, 1)
        hist = torch.from_numpy(np.ascontiguousarray(xw)).float().to(device)
        outs = []
        for _ in range(int(horizon)):
            out = model(hist)
            nxt = out[:, -1:, :]
            outs.append(nxt)
            hist = torch.cat([hist[:, 1:, :], nxt], dim=1)
        preds.append(torch.cat(outs, dim=1).cpu().numpy())
        yw = v_tg[pos, :, seq_len:].transpose(0, 2, 1)
        trues.append(yw)

    for s in range(0, len(idx), batch):
        run_batch(idx[s:s + batch])
    return (np.concatenate(preds, axis=0).astype(np.float32),
            np.concatenate(trues, axis=0).astype(np.float32))


def eval_metrics(model, model_name, b, X_eval, X_target_clean, L, H,
                 device, args, mode):
    max_w = effective_max_windows(getattr(args, "eval_max_windows", None), H)
    gaps = b.get("gaps") or {}
    if mode == "direct":
        def predict(Xin, Xtg, gkey):
            return M.predict_windows(model, model_name, Xin, Xtg, L, H, device,
                                     max_windows=max_w, gap_positions=gaps.get(gkey))
    else:
        def predict(Xin, Xtg, gkey):
            return predict_rolling_windows(model, model_name, Xin, Xtg, L, H,
                                           device, max_windows=max_w,
                                           gap_positions=gaps.get(gkey))
    pv, tv = predict(X_eval, b["val_X"], "val")
    pt, tt = predict(X_target_clean, b["test_X"], "test")
    n_eval_v, n_eval_t = int(len(pv)), int(len(pt))
    exclude_idx = R._integral_exclude_idx(b)
    prep_v = R._prep_phys_metrics(tv, b["scaler_mean"], b["scaler_scale"],
                                  b["train_std"], exclude_idx=exclude_idx)
    met_v = R._pred_summary(tv, pv, b, prep=prep_v)
    del prep_v, pv, tv
    prep_t = R._prep_phys_metrics(tt, b["scaler_mean"], b["scaler_scale"],
                                  b["train_std"], exclude_idx=exclude_idx)
    met_t = R._pred_summary(tt, pt, b, prep=prep_t)
    rob = {}
    if not args.no_robustness:
        conds = [("noise_0.01", "noise", 0.01),
                 ("noise_0.05", "noise", 0.05),
                 ("missing_0.05", "missing", 0.05),
                 ("missing_0.10", "missing", 0.10)]
        for ci, (cname, kind, level) in enumerate(conds):
            r2 = np.random.RandomState(args.seed + 101 * (ci + 1))
            if kind == "noise":
                Xp = (X_target_clean + r2.normal(0, level, X_target_clean.shape)).astype(
                    X_target_clean.dtype)
            else:
                mask = r2.rand(*X_target_clean.shape) < level
                Xp = X_target_clean.copy()
                Xp[mask] = 0.0
            pp, _ = predict(Xp, b["test_X"], "test")
            mm = R._pred_summary(tt, pp, b, prep=prep_t)
            rob[cname] = {
                "mae": float(mm["mae"]),
                "delta_mae": float(mm["mae"] - met_t["mae"]),
                "rel_mae": float((mm["mae"] - met_t["mae"]) /
                                 max(met_t["mae"], 1e-12)),
            }
            del pp
    del prep_t, pt, tt
    return met_v, met_t, rob, n_eval_v, n_eval_t


def out_path(out_root, mode, model_name, dataset, H):
    if mode == "direct":
        d = Path(out_root) / "direct" / model_name / dataset
        if H != 1:
            d = d / f"H{H}"
    else:
        d = Path(out_root) / "rolling" / model_name / dataset / f"H{H}"
    return d / "metrics.json"


def run_task(mode, model_name, dataset, args, device):
    H = int(args.horizon)
    L = int(args.seq_len)
    b = D.load(dataset)
    gaps = b.get("gaps") or {"train": [], "val": [], "test": []}
    if len(b["train_X"]) <= L + (H if mode == "direct" else 1):
        raise RuntimeError(f"{dataset}: too few train rows for L={L}, mode={mode}")
    if not args.no_input_clip:
        Xtr_c, Xv_c, Xt_c = D.clip_train(b["train_X"], b["val_X"], b["test_X"])
    else:
        Xtr_c, Xv_c, Xt_c = b["train_X"], b["val_X"], b["test_X"]
    pred_len = H if mode == "direct" else 1
    M._seed_all(args.seed)
    t0 = time.time()
    model = build_variant_model(model_name, dataset, Xtr_c.shape[1], L,
                                pred_len, Xtr_c, args).to(device)
    train_s, last_loss = train_one(model, Xtr_c, L, pred_len, gaps, args, device)
    params, size_bytes = M.param_stats(model)
    lat_med, lat_p95 = M.latency_ms(model, model_name, Xtr_c.shape[1], L,
                                    pred_len, device)
    met_v, met_t, rob, n_eval_v, n_eval_t = eval_metrics(
        model, model_name, b, Xv_c, Xt_c, L, H, device, args, mode)
    max_w = effective_max_windows(getattr(args, "eval_max_windows", None), H)
    result = {
        "schema_version": R.SCHEMA, "package": "forecasting",
        "model": model_name, "dataset": dataset, "horizon": H,
        "mode": mode, "status": "ok",
        "dataset_meta": {
            "n_features": b["meta"]["n_features"],
            "n_train": int(len(b["train_X"])), "n_val": int(len(b["val_X"])),
            "n_test": int(len(b["test_X"])),
            "sampling_seconds": b["sampling_seconds"],
            "split_idx": b["meta"].get("split_idx"),
            "val_end": b["meta"].get("val_end"),
        },
        "config": {
            "seq_len": L, "pred_len": H, "mode": mode,
            "epochs": args.epochs, "batch_size": args.batch_size,
            "max_batches": args.max_batches, "lr": args.lr, "seed": args.seed,
            "grad_clip": 1.0, "input_clip": not args.no_input_clip,
            "eval_max_windows": max_w, "device": str(device),
            "variant_config": {k: (list(v) if isinstance(v, tuple) else v)
                               for k, v in VARIANTS[model_name].items()},
        },
        "eval_windows": {"val": int(n_eval_v), "test": int(n_eval_t)},
        "training": {
            "train_time_s": float(train_s), "last_train_mse": float(last_loss),
            "params": int(params), "size_bytes": int(size_bytes),
        },
        "latency": {"batch_size": 1, "median_ms": float(lat_med),
                    "p95_ms": float(lat_p95), "device": str(device),
                    "warmup": 20, "repeats": 200,
                    "note": ("one-step forward latency" if mode == "rolling"
                             else "H-step direct forward latency")},
        "metrics": {"val": met_v, "test": met_t, "robustness": rob},
        "files": {}, "elapsed_s": float(time.time() - t0),
    }
    p = out_path(args.out_root, mode, model_name, dataset, H)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] {mode:7s} {model_name:28s} {dataset:16s} H={H} "
          f"MAE={met_t['mae']:.4f} RMSE={met_t['rmse']:.4f} "
          f"MAPE={met_t['mape']:.2f}% lat={lat_med:.2f}ms", flush=True)


def write_summary(out_root, models, datasets, modes, H):
    rows = []
    for mode in modes:
        for model in models:
            for ds in datasets:
                p = out_path(out_root, mode, model, ds, H)
                if not p.exists():
                    continue
                r = json.loads(p.read_text(encoding="utf-8"))
                mt = r["metrics"]["test"]
                rows.append({
                    "mode": mode, "model": model, "dataset": ds,
                    "MAE": mt["mae"], "RMSE": mt["rmse"], "MAPE": mt["mape"],
                    "P95-APE": mt["p95_ape"], "ER5%": mt["er5_pct"],
                    "latency_ms": r["latency"]["median_ms"],
                    "train_mse": r["training"]["last_train_mse"],
                    "elapsed_s": r.get("elapsed_s", 0.0),
                })
    if not rows:
        return
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    with (out_root / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    ml = ["# iTransformer 变体离线运行结果汇总", "",
          "| 模式 | 模型 | 数据集 | MAE | RMSE | MAPE | P95-APE | ER5% | 延迟(ms) |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        ml.append(f"| {row['mode']} | {row['model']} | {row['dataset']} | "
                  f"{row['MAE']:.4g} | {row['RMSE']:.4g} | {row['MAPE']:.4g} | "
                  f"{row['P95-APE']:.4g} | {row['ER5%']:.4g} | "
                  f"{row['latency_ms']:.3f} |")
    (out_root / "summary.md").write_text("\n".join(ml) + "\n", encoding="utf-8")
    print(f"[summary] wrote {out_root / 'summary.csv'} and summary.md", flush=True)


def main():
    ap = argparse.ArgumentParser(
        description="离线运行绝对基准模型 itransformer_revin（不修改原有代码）")
    ap.add_argument("--datasets", nargs="+", default=None,
                    help="默认 7 数据集；可写 '[psm,wadi]' 或 all")
    ap.add_argument("--models", nargs="+", default=None,
                    help="仅支持 itransformer_revin")
    ap.add_argument("--mode", nargs="+", default=["direct"],
                    help="direct / rolling / both（默认 direct）")
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--seq-len", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-batches", type=int, default=800)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--eval-max-windows", type=int, default=None,
                    help="H>1 默认每 split 采样 5000 窗；<=0 表示全量")
    ap.add_argument("--no-input-clip", action="store_true")
    ap.add_argument("--no-robustness", action="store_true")
    ap.add_argument("--out-root", default=str(FORE / "results_itransformer_residual_opt_H60"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list-only", action="store_true")
    args = ap.parse_args()

    args.models = parse_list_args(args.models, ALL_MODELS, ALL_MODELS, "models")
    args.datasets = parse_list_args(args.datasets, DEFAULT_DATASETS, ALL_DATASETS, "datasets")
    modes = parse_modes(args.mode)
    args.out_root = Path(args.out_root)

    H = int(args.horizon)
    tasks = [(mode, m, ds) for mode in modes for ds in args.datasets for m in args.models]
    if args.list_only:
        print(f"[config] models={args.models}")
        print(f"[config] datasets={args.datasets}")
        print(f"[config] modes={modes} horizon={H} out_root={args.out_root}")
        print(f"[tasks] total={len(tasks)}")
        for mode in modes:
            for m in args.models:
                print(f"  {mode:7s} {m:30s} datasets={len(args.datasets)}")
        return 0

    device = R.resolve_device(args.device)
    print(f"[device] {device}", flush=True)
    print(f"[run-config] modes={modes} horizon={H} datasets={args.datasets} "
          f"models={args.models}", flush=True)
    t_all = time.time()
    failed = []
    for idx, (mode, model_name, ds) in enumerate(tasks, 1):
        p = out_path(args.out_root, mode, model_name, ds, H)
        if p.exists() and not args.force:
            print(f"[skip] ({idx}/{len(tasks)}) {mode} {model_name} {ds}: cached",
                  flush=True)
            continue
        print(f"\n[run] ({idx}/{len(tasks)}) {mode} {model_name} {ds} H={H} ...",
              flush=True)
        t0 = time.time()
        args._model_name = model_name
        try:
            run_task(mode, model_name, ds, args, device)
            print(f"[done] {mode} {model_name} {ds} 用时 {time.time() - t0:.1f}s "
                  f"（累计 {time.time() - t_all:.1f}s）", flush=True)
        except KeyboardInterrupt:
            print("\n[interrupt] 已完成结果已保存，可重跑本脚本断点续跑。",
                  flush=True)
            write_summary(args.out_root, args.models, args.datasets, modes, H)
            return 130
        except Exception as exc:  # noqa: BLE001
            print(f"[fail] {mode} {model_name} {ds}: {type(exc).__name__}: {exc}",
                  flush=True)
            traceback.print_exc()
            failed.append((mode, model_name, ds))
    write_summary(args.out_root, args.models, args.datasets, modes, H)
    print(f"[finished] total={len(tasks)} failed={len(failed)} "
          f"elapsed={time.time() - t_all:.1f}s", flush=True)
    if failed:
        print("failed:", failed, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
