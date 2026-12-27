# -*- coding: utf-8 -*-
"""10 个时序预测架构 + 训练/推理/规模/延迟。

架构从旧 ``models/forecasting/*.py`` 原样移植，保留构造签名与 forward 语义。
不 import 仓库其它代码。GraphWaveNet 统一使用训练段相关系数图，保证 10 个
数据集同口径。
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# ----------------------------------------------------------------------
# 架构
# ----------------------------------------------------------------------
class TCNForecaster(nn.Module):
    def __init__(self, n_channels, seq_len, pred_len=1, hidden=64,
                 dropout=0.1):
        super().__init__()
        self.pred_len = pred_len
        self.n_channels = n_channels
        self.input_proj = nn.Conv1d(n_channels, hidden, 1)
        self.blocks = nn.Sequential(
            _TCNBlock(hidden, dilation=1, dropout=dropout),
            _TCNBlock(hidden, dilation=2, dropout=dropout),
            _TCNBlock(hidden, dilation=4, dropout=dropout),
            _TCNBlock(hidden, dilation=8, dropout=dropout),
        )
        self.head = nn.Linear(hidden, pred_len * n_channels)

    def forward(self, x):
        h = self.blocks(self.input_proj(x.transpose(1, 2)))
        return self.head(h[:, :, -1]).view(-1, self.pred_len, self.n_channels)


class _TCNBlock(nn.Module):
    def __init__(self, ch, kernel=3, dilation=1, dropout=0.1):
        super().__init__()
        pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(ch, ch, kernel, padding=pad, dilation=dilation)
        self.norm = nn.BatchNorm1d(ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        out = self.conv(x)[:, :, :x.size(-1)]
        return self.drop(torch.relu(self.norm(out + x)))


class ModernTCNForecaster(nn.Module):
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

    def forward(self, x):
        h = torch.relu(self.dwconv(x.transpose(1, 2)))
        h = torch.relu(self.pwconv(h))
        h = self.drop(self.norm(h))[:, :, -1]
        return self.head(h).view(-1, self.pred_len, self.n_channels)


class MICNForecaster(nn.Module):
    def __init__(self, n_channels, seq_len, pred_len=1, hidden=64,
                 dropout=0.1):
        super().__init__()
        self.pred_len = pred_len
        self.n_channels = n_channels
        self.local_conv = nn.Conv1d(n_channels, hidden, kernel_size=3,
                                    padding=1)
        self.global_conv = nn.Conv1d(n_channels, hidden, kernel_size=7,
                                     padding=3)
        self.fuse = nn.Sequential(
            nn.Conv1d(hidden * 2, hidden, kernel_size=1),
            nn.ReLU(), nn.Dropout(dropout))
        self.head = nn.Linear(hidden, pred_len * n_channels)

    def forward(self, x):
        x = x.transpose(1, 2)
        h_local = torch.relu(self.local_conv(x))
        h_global = torch.relu(self.global_conv(x))
        h = self.fuse(torch.cat([h_local, h_global], dim=1))[:, :, -1]
        return self.head(h).view(-1, self.pred_len, self.n_channels)


class LSTMForecaster(nn.Module):
    def __init__(self, n_channels, seq_len, pred_len=1,
                 hidden_size=128, num_layers=2, dropout=0.1):
        super().__init__()
        self.pred_len = pred_len
        self.n_channels = n_channels
        self.lstm = nn.LSTM(
            input_size=n_channels, hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True)
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, pred_len * n_channels)

    def forward(self, x):
        h_seq, _ = self.lstm(x)
        return self.head(self.norm(h_seq[:, -1, :])).view(
            -1, self.pred_len, self.n_channels)


class RNNForecaster(nn.Module):
    def __init__(self, n_channels, seq_len, pred_len=1,
                 hidden_size=128, num_layers=2, dropout=0.1):
        super().__init__()
        self.pred_len = pred_len
        self.n_channels = n_channels
        self.rnn = nn.RNN(
            input_size=n_channels, hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True, nonlinearity="tanh")
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, pred_len * n_channels)

    def forward(self, x):
        h_seq, _ = self.rnn(x)
        return self.head(self.norm(h_seq[:, -1, :])).view(
            -1, self.pred_len, self.n_channels)


class TimeSeriesTransformer(nn.Module):
    def __init__(self, n_channels, seq_len, pred_len=1,
                 d_model=128, nhead=8, num_layers=3, dim_ff=256,
                 dropout=0.1):
        super().__init__()
        self.pred_len = pred_len
        self.n_channels = n_channels
        self.input_proj = nn.Linear(n_channels, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, pred_len * n_channels)

    def forward(self, x):
        h = self.input_proj(x) + self.pos_emb[:, :x.size(1), :]
        h = self.encoder(h)
        return self.head(self.norm(h[:, -1, :])).view(
            -1, self.pred_len, self.n_channels)


class ITransformer(nn.Module):
    def __init__(self, n_channels, seq_len, pred_len=1,
                 d_model=128, nhead=8, num_layers=3, dim_ff=256,
                 dropout=0.1):
        super().__init__()
        self.pred_len = pred_len
        self.n_channels = n_channels
        self.input_proj = nn.Linear(seq_len, d_model)
        self.var_emb = nn.Parameter(torch.randn(1, n_channels, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, pred_len)

    def forward(self, x):
        h = self.input_proj(x.transpose(1, 2)) + self.var_emb[:, :x.size(2), :]
        h = self.encoder(h)
        return self.head(self.norm(h)).transpose(1, 2)


class TimesNetForecaster(nn.Module):
    def __init__(self, n_channels, seq_len, pred_len=1, hidden=64,
                 dropout=0.1):
        super().__init__()
        self.pred_len = pred_len
        self.n_channels = n_channels
        self.time_conv = nn.Conv1d(n_channels, hidden, kernel_size=3,
                                   padding=1)
        self.freq_conv = nn.Conv1d(n_channels, hidden, kernel_size=1)
        self.fuse = nn.Sequential(
            nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.head = nn.Linear(hidden, pred_len * n_channels)

    def forward(self, x):
        x_t = x.transpose(1, 2)
        h_time = torch.relu(self.time_conv(x_t))[:, :, -1]
        x_fft = torch.fft.rfft(x_t, dim=-1).abs()
        h_freq = torch.relu(self.freq_conv(x_fft))[:, :, -1]
        h = self.fuse(torch.cat([h_time, h_freq], dim=-1))
        return self.head(h).view(-1, self.pred_len, self.n_channels)


class _SeqEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim, hidden_size=hidden_dim,
            num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0)

    def forward(self, x):
        _, (hidden, cell) = self.lstm(x)
        return hidden, cell


class _SeqDecoder(nn.Module):
    def __init__(self, output_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=output_dim, hidden_size=hidden_dim,
            num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, hidden, cell):
        out, (hidden, cell) = self.lstm(x, (hidden, cell))
        return self.fc(out), hidden, cell


class Seq2SeqLSTM(nn.Module):
    def __init__(self, n_channels, pred_len, hidden_dim=128,
                 num_layers=2, dropout=0.1, tf_ratio=0.5):
        super().__init__()
        self.n_channels = n_channels
        self.pred_len = pred_len
        self.tf_ratio = tf_ratio
        self.encoder = _SeqEncoder(n_channels, hidden_dim, num_layers, dropout)
        self.decoder = _SeqDecoder(n_channels, hidden_dim, num_layers, dropout)

    def forward(self, src, target_len=None, tgt=None,
                teacher_forcing_ratio=0.0):
        target_len = self.pred_len if target_len is None else int(target_len)
        hidden, cell = self.encoder(src)
        dec_in = torch.zeros(src.size(0), 1, self.n_channels,
                             device=src.device, dtype=src.dtype)
        outs = []
        for t in range(target_len):
            out, hidden, cell = self.decoder(dec_in, hidden, cell)
            outs.append(out)
            use_tf = (tgt is not None
                      and random.random() < teacher_forcing_ratio)
            dec_in = tgt[:, t:t + 1, :] if use_tf else out
        return torch.cat(outs, dim=1)

    def training_loss(self, x, y):
        pred = self(x, target_len=y.size(1), tgt=y,
                    teacher_forcing_ratio=self.tf_ratio)
        return F.mse_loss(pred, y)


class _GraphConv(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x, A_norm):
        return torch.einsum("ij,bjd->bid", A_norm, self.linear(x))


class GraphWaveNet(nn.Module):
    def __init__(self, n_channels, seq_len, pred_len=1, hidden=64,
                 num_layers=2, dropout=0.1, A_norm=None):
        super().__init__()
        self.pred_len = pred_len
        self.n_channels = n_channels
        self.input_proj = nn.Linear(seq_len, hidden)
        self.gconvs = nn.ModuleList(
            [_GraphConv(hidden, hidden) for _ in range(num_layers)])
        self.norms = nn.ModuleList(
            [nn.LayerNorm(hidden) for _ in range(num_layers)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, pred_len)
        self.register_buffer("A_norm", A_norm)

    def forward(self, x):
        h = self.input_proj(x.transpose(1, 2))
        for gconv, norm in zip(self.gconvs, self.norms):
            h = norm(h + self.drop(F.relu(gconv(h, self.A_norm))))
        return self.head(h).transpose(1, 2)


def build_corr_adj(train_X, topk=3):
    """训练段相关系数图（每个变量保留 top-k 邻居，+I 后行归一化）。"""
    corr = np.nan_to_num(np.corrcoef(np.asarray(train_X, dtype=np.float64).T),
                         nan=0.0)
    np.fill_diagonal(corr, 0.0)
    C = corr.shape[0]
    A = np.zeros_like(corr)
    for i in range(C):
        k = min(topk, C - 1)
        for j in np.argsort(-np.abs(corr[i]))[:k]:
            A[i, j] = abs(corr[i, j])
    A = np.maximum(A, A.T).astype(np.float32)
    A_t = torch.tensor(A) + torch.eye(C)
    return A_t / (A_t.sum(dim=1, keepdim=True) + 1e-8)


# ----------------------------------------------------------------------
# 注册表
# ----------------------------------------------------------------------
MODEL_NAMES = [
    "tcn", "micn", "lstm", "transformer", "itransformer",
    "timesnet", "seq2seq_lstm", "rnn",
]


def build_model(name, n_channels, seq_len, pred_len, train_X=None):
    if name == "tcn":
        return TCNForecaster(n_channels, seq_len, pred_len)
    if name == "moderntcn":
        return ModernTCNForecaster(n_channels, seq_len, pred_len)
    if name == "micn":
        return MICNForecaster(n_channels, seq_len, pred_len)
    if name == "lstm":
        return LSTMForecaster(n_channels, seq_len, pred_len)
    if name == "rnn":
        return RNNForecaster(n_channels, seq_len, pred_len)
    if name == "transformer":
        return TimeSeriesTransformer(n_channels, seq_len, pred_len)
    if name == "itransformer":
        return ITransformer(n_channels, seq_len, pred_len)
    if name == "timesnet":
        return TimesNetForecaster(n_channels, seq_len, pred_len)
    if name == "seq2seq_lstm":
        return Seq2SeqLSTM(n_channels, pred_len)
    if name == "graph_wavenet":
        if train_X is None:
            raise ValueError("graph_wavenet 需要训练段构造相关系数图")
        return GraphWaveNet(n_channels, seq_len, pred_len,
                            A_norm=build_corr_adj(train_X))
    raise ValueError(f"unknown model: {name}")


# ----------------------------------------------------------------------
# 训练 / 推理
# ----------------------------------------------------------------------
@dataclass
class TrainConfig:
    seq_len: int = 60
    pred_len: int = 1
    epochs: int = 10
    batch_size: int = 256
    max_batches: int | None = 800
    lr: float = 1e-4
    seed: int = 42
    grad_clip: float = 1.0


def _valid_window_starts(n_total, span, gap_positions=None):
    """不跨越时间空档的窗口起始下标（与 data.valid_window_starts 同语义）。"""
    n = max(0, int(n_total) - int(span) + 1)
    if n <= 0:
        return np.zeros(0, dtype=np.int64)
    starts = np.arange(n, dtype=np.int64)
    if not gap_positions:
        return starts
    valid = np.ones(n, dtype=bool)
    for g in gap_positions:
        g = int(g)
        lo = max(0, g - int(span) + 1)
        hi = min(n - 1, g - 1)
        if lo <= hi:
            valid[lo:hi + 1] = False
    return starts[valid]


class WindowDS(Dataset):
    def __init__(self, X, seq_len, pred_len, gap_positions=None):
        self.X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        self.L = int(seq_len)
        self.H = int(pred_len)
        self.starts = _valid_window_starts(
            len(self.X), self.L + self.H, gap_positions)
        self.n = int(len(self.starts))

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        s = int(self.starts[i])
        return self.X[s:s + self.L], self.X[s + self.L:s + self.L + self.H]


def _seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model(name, Xtr, cfg: TrainConfig, device, gap_positions=None):
    _seed_all(cfg.seed)
    model = build_model(name, Xtr.shape[1], cfg.seq_len, cfg.pred_len,
                        train_X=Xtr).to(device)
    ds = WindowDS(Xtr, cfg.seq_len, cfg.pred_len, gap_positions=gap_positions)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True,
                        num_workers=0, drop_last=False)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, cfg.epochs))
    criterion = nn.MSELoss()
    custom = getattr(model, "training_loss", None)
    t0 = time.time()
    last = float("nan")
    for epoch in range(cfg.epochs):
        model.train()
        total, seen = 0.0, 0
        for i, (x, y) in enumerate(loader):
            if cfg.max_batches is not None and i >= cfg.max_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = custom(x, y) if callable(custom) else criterion(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            total += float(loss.item()) * x.size(0)
            seen += x.size(0)
        sched.step()
        last = total / max(seen, 1)
        print(f"  [{name}] epoch {epoch + 1}/{cfg.epochs} MSE={last:.6f}",
              flush=True)
    return model.eval(), time.time() - t0, last


@torch.inference_mode()
def predict_windows(model, name, X_input, X_target, seq_len, pred_len,
                    device, batch=4096, max_windows: int | None = None,
                    gap_positions=None):
    """返回 [N,H,C] 预测与 [N,H,C] 干净目标（物理/标准化空间由调用方决定）。

    gap_positions 为输入/目标序列内的时间空档行号，跨空档窗口自动跳过。
    max_windows 不为空且有效窗口数超过它时，在有效窗口上等间距抽取
    max_windows 个窗口评估（多步预测 H>1 时避免 [N,H,C] 大数组 OOM）。
    """
    span = int(seq_len) + int(pred_len)
    starts = _valid_window_starts(len(X_input), span, gap_positions)
    n = int(len(starts))
    if n <= 0:
        return (np.zeros((0, pred_len, X_input.shape[1]), np.float32),
                np.zeros((0, pred_len, X_target.shape[1]), np.float32))
    v_in = np.lib.stride_tricks.sliding_window_view(X_input, span, axis=0)
    v_tg = np.lib.stride_tricks.sliding_window_view(X_target, span, axis=0)
    if max_windows is not None and n > int(max_windows):
        pick = np.unique(np.linspace(0, n - 1, int(max_windows)).astype(np.int64))
        idx = starts[pick]
        batch = min(int(batch), 1024)
    else:
        idx = starts
    preds, trues = [], []
    for s in range(0, len(idx), batch):
        pos = idx[s:s + batch]
        xw = v_in[pos, :, :seq_len].transpose(0, 2, 1)
        yw = v_tg[pos, :, seq_len:].transpose(0, 2, 1)
        x = torch.from_numpy(np.ascontiguousarray(xw)).float().to(device)
        if name == "seq2seq_lstm":
            out = model(x, target_len=pred_len)
        else:
            out = model(x)
        preds.append(out.cpu().numpy())
        trues.append(yw)
    return (np.concatenate(preds, axis=0).astype(np.float32),
            np.concatenate(trues, axis=0).astype(np.float32))


def param_stats(model):
    params = sum(p.numel() for p in model.parameters())
    pbytes = sum(p.numel() * p.element_size() for p in model.parameters())
    bbytes = sum(b.numel() * b.element_size() for b in model.buffers())
    return int(params), int(pbytes + bbytes)


@torch.inference_mode()
def latency_ms(model, name, n_channels, seq_len, pred_len, device,
               warmup=20, repeats=200):
    _seed_all(42)
    x = torch.randn(1, seq_len, n_channels, device=device)
    model.eval()
    for _ in range(warmup):
        if name == "seq2seq_lstm":
            model(x, target_len=pred_len)
        else:
            model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        if name == "seq2seq_lstm":
            model(x, target_len=pred_len)
        else:
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times)), float(np.percentile(times, 95))
