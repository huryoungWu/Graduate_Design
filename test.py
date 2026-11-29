# -*- coding: utf-8 -*-
"""COPOD(raw) + COPOD(ModernTCN-latentWhiten)[maxZ] —— 单文件实现。

这是 SWaT 总表和动态阈值报告里
``COPOD(raw)+COPOD(ModernTCN-latentWhiten)[maxZ]`` 这一行的完整、独立实现，
把原来分散在多个文件里的部分合并到一个文件中，不 import 仓库内任何模块：

1. ModernTCN 主干：深度可分离大核卷积 + 逐点卷积（对应
   ``models/forecasting/moderntcn.py``）。
2. 主干训练：窗口 L=60、预测下一步、MSE、Adam 1e-4、10 epochs / 800 batches。
3. 隐表征：取 ``relu(dwconv) -> relu(pwconv) -> dropout(batchnorm)``
   在窗口最后时刻的输出（64 维）。
4. 两条 COPOD 分支：
   - raw：未裁剪的原始输入上拟合 COPOD（全训练集）；
   - latentWhiten：隐表征先做 PCA(n=32, whiten=True)，按训练集
     0.1%/99.9% 分位裁剪，再拟合 COPOD。
5. 融合：每条分支的分数经训练正常段 ECDF 的尾部 z 变换
   （``-log(1-p)`` 后标准化并裁剪到 ±8），再逐点取 max。
6. 评估：Normal99 阈值（融合后正常分数的 99 分位）下的
   P / R / F1 / PA-F1 / FPR / AUC。

数据目录需包含 ``train_X.npy``、``val_X.npy``、``test_X.npy``、
``val_y.npy``、``test_y.npy``（与 ``runs/multidataset/<dataset>/`` 一致）。

用法：
    python -I test.py --data-dir runs/multidataset/swat
    python -I test.py --data-dir runs/multidataset/wadi --device cpu
    python -I test.py --data-dir runs/multidataset/swat \
        --save runs/dynamic_threshold_swat/scores/copod_moderntcn.npz

本文件不修改、不依赖仓库内其它代码；原实现见
``repro_anomaly_transformer/backbone_compare.py`` 与
``_scripts/dynamic_threshold_swat_all_models.py``。
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from pyod.models.copod import COPOD
from sklearn.decomposition import PCA
from sklearn.metrics import (precision_recall_fscore_support,
                             roc_auc_score)
from torch.utils.data import DataLoader, Dataset

# ----------------------------------------------------------------------
# 超参数（与 backbone_compare.py / dynamic_threshold_swat_all_models.py 一致）
# ----------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
L = 60                 # 窗口长度
W = 12                 # 12 步窗口均值，与评估网格对齐
FIT_N = 200_000        # COPOD / PCA 子样本上限
EPOCHS = 10            # ModernTCN 训练轮数
MAX_BATCHES = 800      # 每轮最多 batch 数
BATCH_SIZE = 256
LR = 1e-4
CLIP_Q = (0.001, 0.999)
PCA_DIM = 32
Z_CLIP = 8.0
SEED = 42


# ----------------------------------------------------------------------
# 1. ModernTCN 主干
# ----------------------------------------------------------------------
class ModernTCNForecaster(nn.Module):
    """ModernTCN（简化版）：深度可分离大核卷积 + 逐点卷积。

    dwconv: groups=n_channels 的 Conv1d(kernel_size=5)，捕获通道内局部时序；
    pwconv: 1x1 Conv1d，把通道混合到 hidden=64；
    取窗口最后时刻的 hidden 表示做一步预测，该表示同时作为 latent。
    """

    def __init__(self, n_channels, seq_len, pred_len=1, hidden=64,
                 kernel_size=5, dropout=0.1):
        super().__init__()
        self.pred_len = pred_len
        self.n_channels = n_channels
        self.dwconv = nn.Conv1d(n_channels, n_channels,
                                kernel_size=kernel_size,
                                padding=kernel_size // 2,
                                groups=n_channels)
        self.pwconv = nn.Conv1d(n_channels, hidden, kernel_size=1)
        self.norm = nn.BatchNorm1d(hidden)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, pred_len * n_channels)

    def encode(self, x):
        """x: [B, L, C] -> 窗口最后时刻的 64 维隐表征 [B, hidden]。"""
        h = torch.relu(self.dwconv(x.transpose(1, 2)))
        h = torch.relu(self.pwconv(h))
        return self.drop(self.norm(h))[:, :, -1]

    def forward(self, x):
        out = self.head(self.encode(x))
        return out.view(-1, self.pred_len, self.n_channels)


class WindowDS(Dataset):
    """滑窗样本：(X[i:i+L], X[i+L])，即用前 L 步预测下一步。"""

    def __init__(self, X, seq_len=L):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.seq_len = seq_len

    def __len__(self):
        return max(0, len(self.X) - self.seq_len)

    def __getitem__(self, i):
        return self.X[i:i + self.seq_len], self.X[i + self.seq_len]


def train_backbone(Xtr, device, epochs=EPOCHS, max_batches=MAX_BATCHES,
                   seed=SEED):
    """训练 ModernTCN 一步预测器，返回 eval 模式和耗时。"""
    torch.manual_seed(seed)
    model = ModernTCNForecaster(Xtr.shape[1], L, 1).to(device)
    loader = DataLoader(WindowDS(Xtr), batch_size=BATCH_SIZE, shuffle=True,
                        num_workers=0)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    t0 = time.time()
    for _ in range(epochs):
        model.train()
        for i, (x, y) in enumerate(loader):
            if i >= max_batches:
                break
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x)[:, 0, :], y)
            loss.backward()
            opt.step()
    return model.eval(), time.time() - t0


@torch.no_grad()
def extract_latent(model, X, device, batch=2048):
    """对每个窗口提取最后时刻隐表征；输出长度 = len(X) - L + 1。"""
    view = np.lib.stride_tricks.sliding_window_view(X, L, axis=0)
    parts = []
    for s in range(0, len(view), batch):
        w = view[s:s + batch].transpose(0, 2, 1)  # [B, L, C]
        t = torch.from_numpy(np.ascontiguousarray(w)).float().to(device)
        parts.append(model.encode(t).cpu().numpy())
    return np.concatenate(parts, axis=0).astype(np.float32)


# ----------------------------------------------------------------------
# 2. COPOD 分支
# ----------------------------------------------------------------------
def fit_copod(X, fit_n=FIT_N, seed=SEED):
    """拟合 pyod COPOD；fit_n 为 None 时用全部样本（raw 分支的做法）。"""
    if fit_n is None or fit_n >= len(X):
        Xf = X
    else:
        idx = np.random.RandomState(seed).choice(
            len(X), int(fit_n), replace=False)
        Xf = X[idx]
    model = COPOD(contamination=0.01, n_jobs=1)
    t0 = time.time()
    model.fit(Xf)
    return model, time.time() - t0


def copod_scores(model, X, batch=100_000):
    return np.concatenate(
        [model.decision_function(X[i:i + batch])
         for i in range(0, len(X), batch)])


def clip_train(Xtr, *others, q=CLIP_Q):
    """按训练集逐通道分位裁剪，避免极端值主导主干与 PCA。"""
    lo = np.quantile(Xtr, q[0], axis=0)
    hi = np.quantile(Xtr, q[1], axis=0)
    return [np.clip(a, lo, hi) for a in (Xtr, *others)]


def whiten_latent(Ftr, Fv, Ft, seed=SEED):
    """PCA(32, whiten=True)，在 200k 子样本上拟合，再按 0.1%/99.9% 裁剪。"""
    idx = np.random.RandomState(seed).choice(
        len(Ftr), min(FIT_N, len(Ftr)), replace=False)
    pca = PCA(n_components=min(PCA_DIM, Ftr.shape[1]), whiten=True,
              random_state=seed).fit(Ftr[idx])
    Fw, Fvw, Ftw = pca.transform(Ftr), pca.transform(Fv), pca.transform(Ft)
    lo = np.quantile(Fw, CLIP_Q[0], axis=0)
    hi = np.quantile(Fw, CLIP_Q[1], axis=0)
    return np.clip(Fw, lo, hi), np.clip(Fvw, lo, hi), np.clip(Ftw, lo, hi)


# ----------------------------------------------------------------------
# 3. 评估网格对齐与 [maxZ] 融合
# ----------------------------------------------------------------------
def win_mean(x, w=W):
    x = np.asarray(x, dtype=np.float64)
    return np.lib.stride_tricks.sliding_window_view(x, w).mean(axis=1)


def win_max(y, w=W):
    y = np.asarray(y, dtype=np.int8)
    return np.lib.stride_tricks.sliding_window_view(y, w).max(axis=1)


def prep_raw(s, y):
    """raw 分数按原始时间对齐：丢弃前 60 个点（窗口长度）。"""
    s = win_mean(s, W)[60:]
    yy = win_max(y, W)[60:]
    n = min(len(s), len(yy))
    return s[:n], yy[:n]


def prep_tcn(s, y):
    """隐表征分数本身已滞后的 L 步，故只丢弃前 1 个点。"""
    s = win_mean(s, W)[1:]
    yy = win_max(y, W)[60:]
    n = min(len(s), len(yy))
    return s[:n], yy[:n]


def prep_raw_normal(s):
    return win_mean(s, W)


def prep_tcn_normal(s):
    return win_mean(s, W)


def tail_z(x, ref):
    """ECDF -> -log(1-p) -> z。单调、保尾、有界（±Z_CLIP）。"""
    ref = np.sort(np.asarray(ref, dtype=np.float64))
    n = max(len(ref), 1)
    p = np.searchsorted(ref, x, side="right") / (n + 1.0)
    p = np.clip(p, 1.0 / (2 * n), 1.0 - 1.0 / (2 * n))
    t = -np.log1p(-p)
    tref = -np.log1p(-np.clip(
        np.arange(1, n + 1) / (n + 1.0), 1e-12, 1 - 1e-12))
    mu, sd = float(tref.mean()), float(tref.std() or 1.0)
    return np.clip((t - mu) / sd, -Z_CLIP, Z_CLIP)


def fuse_max(*branches):
    """[maxZ]：逐点取各分支尾部 z 分数的最大值。"""
    return np.max(np.stack(branches, axis=0), axis=0)


# ----------------------------------------------------------------------
# 4. 指标
# ----------------------------------------------------------------------
def point_adjust(labels, pred):
    """逐段点调整：一段攻击内只要有一个告警，整段记为命中。"""
    labels = np.asarray(labels).astype(int)
    out = np.asarray(pred).astype(int).copy()
    edges = np.flatnonzero(np.diff(np.r_[0, labels, 0]))
    for s, e in zip(edges[::2], edges[1::2]):
        if out[s:e].any():
            out[s:e] = 1
    return out


def binary_metrics(y, s, thr):
    pred = (s > thr).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0)
    neg = y == 0
    fpr = float(((pred == 1) & neg).sum() / max(neg.sum(), 1))
    auc = float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else float("nan")
    pa = point_adjust(y, pred)
    _, _, paf1, _ = precision_recall_fscore_support(
        y, pa, average="binary", zero_division=0)
    return dict(P=float(p), R=float(r), F1=float(f1), PA_F1=float(paf1),
                FPR=fpr, AUC=auc)


# ----------------------------------------------------------------------
# 5. 完整流程
# ----------------------------------------------------------------------
def load_split(data_dir):
    d = Path(data_dir)
    Xtr = np.load(d / "train_X.npy").astype(np.float64)
    Xv = np.load(d / "val_X.npy").astype(np.float64)
    Xt = np.load(d / "test_X.npy").astype(np.float64)
    yv = np.load(d / "val_y.npy").astype(int)
    yt = np.load(d / "test_y.npy").astype(int)
    return Xtr, Xv, Xt, yv, yt


def run(data_dir, device, epochs=EPOCHS, max_batches=MAX_BATCHES,
        seed=SEED, save=None):
    Xtr, Xv, Xt, yv, yt = load_split(data_dir)
    print(f"[data] {data_dir} train={Xtr.shape} val={Xv.shape} "
          f"test={Xt.shape} device={device}", flush=True)

    # ---- 主干：训练在裁剪后的输入上（raw COPOD 保持未裁剪） ----
    Xtr_c, Xv_c, Xt_c = clip_train(Xtr, Xv, Xt)
    model, train_s = train_backbone(Xtr_c, device, epochs, max_batches, seed)
    Ftr = extract_latent(model, Xtr_c, device)
    Fv = extract_latent(model, Xv_c, device)
    Ft = extract_latent(model, Xt_c, device)
    del model
    print(f"[ModernTCN] latent dim={Ftr.shape[1]} train={train_s:.1f}s",
          flush=True)

    # ---- 分支 1：raw COPOD（未裁剪输入，全训练集拟合） ----
    m_r, fit_r = fit_copod(Xtr, fit_n=None)
    sn_r = copod_scores(m_r, Xtr)
    sv_r = copod_scores(m_r, Xv)
    st_r = copod_scores(m_r, Xt)
    del m_r
    print(f"[COPOD raw] fit={fit_r:.1f}s", flush=True)

    # ---- 分支 2：ModernTCN 隐表征 -> PCA 白化 -> COPOD ----
    Fw, Fvw, Ftw = whiten_latent(Ftr, Fv, Ft, seed)
    m_w, fit_w = fit_copod(Fw)
    sn_w = copod_scores(m_w, Fw)
    sv_w = copod_scores(m_w, Fvw)
    st_w = copod_scores(m_w, Ftw)
    del m_w, Ftr, Fv, Ft, Fw, Fvw, Ftw
    print(f"[COPOD latentWhiten] fit={fit_w:.1f}s", flush=True)

    # ---- 对齐到共同的 12 步评估网格 ----
    rn = prep_raw_normal(sn_r)
    wn = prep_tcn_normal(sn_w)
    T = min(len(rn), len(wn))
    rn, wn = rn[-T:], wn[-T:]

    rv, yv_r = prep_raw(sv_r, yv)
    wv, yv_w = prep_tcn(sv_w, yv)
    nv = min(len(rv), len(wv), len(yv_r), len(yv_w))
    rv, wv, yv2 = rv[:nv], wv[:nv], yv_r[:nv]

    rt, yt_r = prep_raw(st_r, yt)
    wt, yt_w = prep_tcn(st_w, yt)
    nt = min(len(rt), len(wt), len(yt_r), len(yt_w))
    rt, wt, yt2 = rt[:nt], wt[:nt], yt_r[:nt]

    # ---- ECDF 尾部 z + maxZ 融合 ----
    zn_r, zn_w = tail_z(rn, rn), tail_z(wn, wn)
    zv_r, zv_w = tail_z(rv, rn), tail_z(wv, wn)
    zt_r, zt_w = tail_z(rt, rn), tail_z(wt, wn)

    sn = fuse_max(zn_r, zn_w)
    sv = fuse_max(zv_r, zv_w)
    st = fuse_max(zt_r, zt_w)

    thr = float(np.percentile(sn, 99))  # Normal99
    rows = [
        ("raw COPOD", binary_metrics(yt2, zt_r, float(np.percentile(zn_r, 99)))),
        ("latentWhiten COPOD",
         binary_metrics(yt2, zt_w, float(np.percentile(zn_w, 99)))),
        ("fused [maxZ] Normal99", binary_metrics(yt2, st, thr)),
    ]
    print(f"\n[result] Normal99 threshold = {thr:.6g}  "
          f"test points={len(yt2)}  positive={100 * yt2.mean():.1f}%", flush=True)
    print("| branch | P | R | F1 | PA-F1 | FPR | AUC |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, m in rows:
        print(f"| {name} | {m['P']:.4f} | {m['R']:.4f} | {m['F1']:.4f} | "
              f"{m['PA_F1']:.4f} | {m['FPR']:.4f} | {m['AUC']:.4f} |")

    if save:
        out = Path(save)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, sn=sn, sv=sv, st=st,
                            yv=yv2.astype(np.int64), yt=yt2.astype(np.int64))
        print(f"[save] {out}")
    return dict(sn=sn, sv=sv, st=st, yv=yv2, yt=yt2,
                metrics=dict(rows))


def resolve_device(name):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and \
                torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def main():
    ap = argparse.ArgumentParser(
        description="COPOD(raw)+COPOD(ModernTCN-latentWhiten)[maxZ]")
    ap.add_argument("--data-dir", default=str(ROOT / "runs" / "multidataset"
                                              / "swat"),
                    help="含 train_X.npy / val_X.npy / test_X.npy / "
                         "val_y.npy / test_y.npy 的目录")
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cpu", "cuda", "mps"])
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--max-batches", type=int, default=MAX_BATCHES)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--save", default=None,
                    help="可选：把 sn/sv/st/yv/yt 保存为 npz，"
                         "键名与 dynamic_threshold_swat 的分数缓存一致")
    args = ap.parse_args()
    run(args.data_dir, resolve_device(args.device), args.epochs,
        args.max_batches, args.seed, args.save)


if __name__ == "__main__":
    main()
