# -*- coding: utf-8 -*-
"""离线运行：保留的 RevIN 模型（itransformer_revin、revin_dual）。

仅保留：
  - itransformer_revin：经典 iTransformer + 窗口级 RevIN 直接预测；
  - revin_dual：共享 Encoder + Direct/Last-Residual 双预测头 + 自适应门控。

默认输出到 forecasting/results_itransformer_revin_opt_H60/...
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
ALL_MODELS = ["itransformer_revin", "revin_dual"]
ALIASES = {
    "baseline": "itransformer_revin",
    "revin": "itransformer_revin",
    "dual": "revin_dual",
}
BASE_CFG = dict(d_model=128, nhead=8, num_layers=3, dim_ff=256, dropout=0.1)

VARIANTS = {
    "itransformer_revin": {},
    "revin_dual": {"output_mode": "dual"},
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
class RevINOptimizedITransformer(nn.Module):
    """itransformer_revin 及其可配置优化变体。"""

    def __init__(self, n_channels, seq_len, pred_len=1,
                 d_model=128, nhead=8, num_layers=3, dim_ff=256, dropout=0.1,
                 revin_mode="mean_std", affine=False, weighted_lambda=0.05,
                 scale_recovery=False, output_mode="direct",
                 trend_window=60, horizon_scale=False,
                 head_type="linear", head_hidden=128,
                 use_stats=False, use_diff=False, conv_frontend=False,
                 loss_mode="mse", mae_weight=0.3, huber_delta=1.0,
                 horizon_weight_strength=0.5):
        super().__init__()
        self.n_channels = int(n_channels)
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.d_model = int(d_model)
        self.revin_mode = str(revin_mode)
        self.affine = bool(affine)
        self.weighted_lambda = float(weighted_lambda)
        self.scale_recovery = bool(scale_recovery)
        self.output_mode = str(output_mode)
        self.trend_window = int(trend_window)
        self.horizon_scale = bool(horizon_scale)
        self.use_stats = bool(use_stats)
        self.use_diff = bool(use_diff)
        self.conv_frontend = bool(conv_frontend)
        self.loss_mode = str(loss_mode)
        self.mae_weight = float(mae_weight)
        self.huber_delta = float(huber_delta)
        self.horizon_weight_strength = float(horizon_weight_strength)

        # 原始 iTransformer 倒置主干
        self.input_proj = nn.Linear(seq_len, d_model)
        self.var_emb = nn.Parameter(torch.randn(1, n_channels, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

        # 预测头 / 双头
        if output_mode == "dual":
            self.direct_head = nn.Linear(d_model, pred_len)
            self.residual_head = nn.Linear(d_model, pred_len)
            self.dual_gate = nn.Sequential(
                nn.Linear(3 * n_channels, 64), nn.GELU(),
                nn.Linear(64, n_channels), nn.Sigmoid())
        elif head_type == "mlp":
            self.head = nn.Sequential(
                nn.Linear(d_model, head_hidden), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(head_hidden, pred_len))
        else:
            self.head = nn.Linear(d_model, pred_len)

        # RevIN
        if affine:
            self.revin_gamma_raw = nn.Parameter(torch.zeros(1, 1, n_channels))
            self.revin_beta = nn.Parameter(torch.zeros(1, 1, n_channels))
        if revin_mode == "weighted":
            t = torch.arange(seq_len, dtype=torch.float32)
            w = torch.exp(-self.weighted_lambda * (seq_len - 1 - t))
            self.register_buffer("revin_time_weight",
                                 (w / w.sum()).view(1, seq_len, 1))
        # 输出结构
        if scale_recovery:
            self.scale_head = nn.Sequential(
                nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 1))
        if horizon_scale:
            self.horizon_scale_param = nn.Parameter(
                torch.zeros(1, pred_len, 1))
        if output_mode == "adaptive":
            self.baseline_gate = nn.Sequential(
                nn.Linear(3 * n_channels, 64), nn.GELU(),
                nn.Linear(64, n_channels), nn.Sigmoid())
        # 特征/前端分支
        if use_stats:
            self.stats_proj = nn.Sequential(
                nn.Linear(4, d_model), nn.GELU(),
                nn.Linear(d_model, d_model))
        if use_diff:
            self.diff_proj = nn.Linear(seq_len, d_model)
            self.diff_alpha = nn.Parameter(torch.tensor(0.1))
        if conv_frontend:
            self.conv = nn.Conv1d(n_channels, n_channels, 3, padding=1,
                                  groups=n_channels, bias=False)

    def _rev_in(self, x):
        if self.revin_mode == "robust":
            med = x.median(dim=1, keepdim=True).values
            q25 = torch.quantile(x, 0.25, dim=1, keepdim=True)
            q75 = torch.quantile(x, 0.75, dim=1, keepdim=True)
            mean = med
            std = (q75 - q25).clamp_min(1e-5)
        elif self.revin_mode == "weighted":
            w = self.revin_time_weight.to(dtype=x.dtype)
            mean = (w * x).sum(dim=1, keepdim=True)
            var = (w * (x - mean).square()).sum(dim=1, keepdim=True)
            std = var.clamp_min(1e-8).sqrt().clamp_min(1e-5)
        else:
            mean = x.mean(dim=1, keepdim=True)
            std = x.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-5)
        x_norm = (x - mean) / std
        if self.affine:
            gamma = torch.exp(self.revin_gamma_raw).clamp_min(1e-4)
            x_norm = x_norm * gamma + self.revin_beta
        return x_norm, mean, std

    def _slope(self, x, window):
        B, L, C = x.shape
        w = max(2, min(int(window), int(L)))
        xs = x[:, -w:, :]
        t = torch.arange(w, device=x.device, dtype=x.dtype)
        t = t - t.mean()
        xm = xs.mean(dim=1, keepdim=True)
        num = ((xs - xm) * t.view(1, w, 1)).sum(dim=1, keepdim=True)
        den = t.square().sum().clamp_min(1e-8)
        return num / den  # [B,1,C]

    def _trend_baseline(self, x):
        slope = self._slope(x, self.trend_window)
        future_t = torch.arange(1, self.pred_len + 1,
                                device=x.device, dtype=x.dtype).view(1, -1, 1)
        return x[:, -1:, :] + slope * future_t

    def forward(self, x):
        x_norm, mean, std = self._rev_in(x)
        xt = x_norm.transpose(1, 2)  # [B,C,L]
        if self.conv_frontend:
            xt = xt + F.gelu(self.conv(xt))
        h = self.input_proj(xt) + self.var_emb[:, :x.size(2), :]
        if self.use_diff:
            dx = torch.zeros_like(x)
            dx[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
            h = h + self.diff_alpha * self.diff_proj(dx.transpose(1, 2))
        if self.use_stats:
            mean_raw = x.mean(dim=1)
            std_raw = x.std(dim=1, unbiased=False).clamp_min(1e-5)
            last = x[:, -1, :]
            slope = self._slope(x, self.seq_len).squeeze(1)
            stats = torch.stack([mean_raw, std_raw, last, slope], dim=-1)
            h = h + self.stats_proj(stats)
        h = self.encoder(h)
        z = self.norm(h)

        if self.output_mode == "dual":
            pred_d = self.direct_head(z).transpose(1, 2)
            pred_r = self.residual_head(z).transpose(1, 2)
            if self.scale_recovery:
                s = (1.0 + 0.5 * torch.tanh(self.scale_head(z))).transpose(1, 2)
                pred_d = pred_d * s
                pred_r = pred_r * s
            if self.horizon_scale:
                beta = 1.0 + 0.5 * torch.tanh(self.horizon_scale_param)
                pred_d = pred_d * beta
                pred_r = pred_r * beta
            if self.affine:
                gamma = torch.exp(self.revin_gamma_raw).clamp_min(1e-4)
                pred_d = (pred_d - self.revin_beta) / gamma
                pred_r = (pred_r - self.revin_beta) / gamma
            y_d = mean + std * pred_d
            y_r = x[:, -1:, :] + std * pred_r
            gate_in = torch.cat([
                x[:, -1, :], mean.squeeze(1), std.squeeze(1)], dim=-1)
            alpha = self.dual_gate(gate_in).unsqueeze(1)
            return alpha * y_d + (1.0 - alpha) * y_r

        pred = self.head(z).transpose(1, 2)
        if self.scale_recovery:
            s = (1.0 + 0.5 * torch.tanh(self.scale_head(z))).transpose(1, 2)
            pred = pred * s
        if self.horizon_scale:
            beta = 1.0 + 0.5 * torch.tanh(self.horizon_scale_param)
            pred = pred * beta
        if self.affine:
            gamma = torch.exp(self.revin_gamma_raw).clamp_min(1e-4)
            pred = (pred - self.revin_beta) / gamma

        if self.output_mode == "direct":
            return mean + std * pred
        if self.output_mode == "last":
            return x[:, -1:, :] + std * pred
        if self.output_mode == "trend":
            return self._trend_baseline(x) + std * pred
        if self.output_mode == "adaptive":
            last = x[:, -1:, :]
            trend = self._trend_baseline(x)
            mean_raw = x.mean(dim=1)
            std_raw = x.std(dim=1, unbiased=False).clamp_min(1e-5)
            slope = self._slope(x, self.trend_window).squeeze(1)
            feats = torch.cat([mean_raw, std_raw, slope], dim=-1)
            alpha = self.baseline_gate(feats).unsqueeze(1)
            baseline = alpha * trend + (1.0 - alpha) * last
            return baseline + std * pred
        raise ValueError(f"未知 output_mode: {self.output_mode}")

    def training_loss(self, x, y):
        pred = self(x)
        if self.loss_mode == "huber":
            loss = F.huber_loss(pred, y, delta=self.huber_delta)
        elif self.loss_mode == "mse_mae":
            loss = ((1.0 - self.mae_weight) * F.mse_loss(pred, y)
                    + self.mae_weight * F.l1_loss(pred, y))
        elif self.loss_mode == "horizon_weight":
            H = pred.shape[1]
            t = torch.arange(H, device=pred.device, dtype=pred.dtype)
            w = 1.0 + self.horizon_weight_strength * (
                1.0 - t / max(H - 1, 1))
            w = w / w.mean()
            loss = ((pred - y).square() * w.view(1, H, 1)).mean()
        else:
            loss = F.mse_loss(pred, y)
        return loss


def build_variant_model(model_name, dataset, n_channels, seq_len, pred_len,
                        train_X, args):
    cfg = dict(VARIANTS[model_name])
    kw = dict(BASE_CFG)
    kw.update(cfg)
    return RevINOptimizedITransformer(
        n_channels=n_channels, seq_len=seq_len, pred_len=pred_len, **kw)


# ----------------------------------------------------------------------
# 训练 / 评估（协议与现有 run_horizon_sweep.py 一致）
# ----------------------------------------------------------------------
@torch.inference_mode()
def validation_mae(model, Xval, L, pred_len, gaps_val, device,
                   max_windows=5000, batch_size=1024):
    """在验证集窗口上计算归一化空间 MAE，用于早停（不使用测试集）。"""
    span = int(L) + int(pred_len)
    starts = M._valid_window_starts(len(Xval), span, gaps_val)
    n = int(len(starts))
    if n <= 0:
        return float("inf")
    v = np.lib.stride_tricks.sliding_window_view(Xval, span, axis=0)
    if max_windows is not None and n > int(max_windows):
        pick = np.unique(np.linspace(0, n - 1, int(max_windows)).astype(np.int64))
        idx = starts[pick]
    else:
        idx = starts
    model.eval()
    total = 0.0
    count = 0
    for s in range(0, len(idx), int(batch_size)):
        pos = idx[s:s + int(batch_size)]
        xw = v[pos, :, :int(L)].transpose(0, 2, 1)
        yw = v[pos, :, int(L):].transpose(0, 2, 1)
        x = torch.from_numpy(np.ascontiguousarray(xw)).float().to(device)
        out = model(x)
        diff = out.cpu().numpy().astype(np.float64) - yw.astype(np.float64)
        total += float(np.abs(diff).sum())
        count += int(diff.size)
    return total / max(count, 1)


def train_one(model, Xtr, L, pred_len, gaps, args, device,
              Xval=None, gaps_val=None):
    ds = M.WindowDS(Xtr, L, pred_len, gap_positions=gaps.get("train"))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=0, drop_last=False)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.epochs))
    criterion = nn.MSELoss()
    t0 = time.time()
    last = float("nan")
    patience = int(getattr(args, "early_stop_patience", 0) or 0)
    min_delta = float(getattr(args, "early_stop_min_delta", 0.0) or 0.0)
    val_windows = int(getattr(args, "early_stop_val_windows", 5000) or 5000)
    best_val = float("inf")
    best_state = None
    best_epoch = 0
    bad_epochs = 0
    stopped_epoch = 0
    early_stopped = False
    for epoch in range(args.epochs):
        model.train()
        total, seen = 0.0, 0
        for i, (x, y) in enumerate(loader):
            if args.max_batches is not None and i >= args.max_batches:
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss_fn = getattr(model, "training_loss", None)
            loss = loss_fn(x, y) if callable(loss_fn) else criterion(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.item()) * x.size(0)
            seen += x.size(0)
        sched.step()
        last = total / max(seen, 1)
        msg = f"  [{args._model_name}] epoch {epoch + 1}/{args.epochs} MSE={last:.6f}"
        if Xval is not None and patience > 0:
            val_mae = validation_mae(model, Xval, L, pred_len, gaps_val,
                                     device, max_windows=val_windows)
            msg += f" val_MAE={val_mae:.6g}"
            if val_mae < best_val - min_delta:
                best_val = val_mae
                best_epoch = epoch + 1
                bad_epochs = 0
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            else:
                bad_epochs += 1
            if bad_epochs >= patience:
                early_stopped = True
                stopped_epoch = epoch + 1
                msg += f" [early stop: no improve {patience} epochs]"
                print(msg, flush=True)
                break
        print(msg, flush=True)
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
    else:
        stopped_epoch = epoch + 1 if 'epoch' in locals() else 0
    info = {
        "enabled": bool(patience > 0 and Xval is not None),
        "patience": patience, "min_delta": min_delta,
        "best_val_mae": float(best_val) if best_val < float("inf") else None,
        "best_epoch": int(best_epoch), "stopped_epoch": int(stopped_epoch),
        "early_stopped": bool(early_stopped),
    }
    return time.time() - t0, last, info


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
    train_s, last_loss, early_info = train_one(model, Xtr_c, L, pred_len, gaps, args, device,
                                                        Xval=Xv_c, gaps_val=gaps.get("val"))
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
            "early_stopping": early_info,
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
        description="离线运行 itransformer_revin 的进一步优化变体（不修改原有代码）")
    ap.add_argument("--datasets", nargs="+", default=None,
                    help="默认 7 数据集；可写 '[psm,wadi]' 或 all")
    ap.add_argument("--models", nargs="+", default=None,
                    help="模型列表，仅支持 itransformer_revin / revin_dual 或 all")
    ap.add_argument("--mode", nargs="+", default=["direct"],
                    help="direct / rolling / both（默认 direct）")
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--seq-len", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--early-stop-patience", type=int, default=15,
                    help="验证集连续多少 epoch 无提升后早停；0 表示关闭")
    ap.add_argument("--early-stop-min-delta", type=float, default=1e-4,
                    help="验证集 MAE 最小绝对改善量")
    ap.add_argument("--early-stop-val-windows", type=int, default=5000,
                    help="每轮早停验证最多使用的验证窗口数")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-batches", type=int, default=800)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--eval-max-windows", type=int, default=None,
                    help="H>1 默认每 split 采样 5000 窗；<=0 表示全量")
    ap.add_argument("--no-input-clip", action="store_true")
    ap.add_argument("--no-robustness", action="store_true")
    ap.add_argument("--out-root", default=str(FORE / "results_itransformer_revin_opt_H60"))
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
