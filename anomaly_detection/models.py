# -*- coding: utf-8 -*-
"""22 个异常检测模型 + 训练/推理 + 汇总。

分类（结果目录）：
    statistical/pointwise_density      copod_raw, ecod, hbos
    traditional_ml/pointwise_isolation isolation_forest, lof, ocsvm
    deep_learning/prediction_based     transformer/lstm/tcn/micn/moderntcn/
                                       itransformer 的 forecast-error
    deep_learning/reconstruction_based ae, vae, usad
    deep_learning/association_based    anomaly_transformer, dcdetector, sbt
    hybrid/multi_evidence              copod_{tcn,micn,setcn,moderntcn}_whiten

阈值统一由 thresholds.py 提供；本文件只产生对齐后的 normal/val/test 分数。

用法：
    python -I anomaly_detection/models.py --datasets swat --models all
    python -I anomaly_detection/models.py --datasets all --models all
    python -I anomaly_detection/models.py --summary
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
import thresholds as T  # noqa: E402

AC = HERE
SCHEMA = "anomaly_detection/1"
L = 60
W = 12
FIT_N = 200_000
PCA_DIM = 32
CLIP_Q = (0.001, 0.999)


# ----------------------------------------------------------------------
# 预测架构（AD 内部独立实现，不 import forecasting/）
# ----------------------------------------------------------------------
class TCNForecaster(nn.Module):
    def __init__(self, n_channels, seq_len, pred_len=1, hidden=64,
                 dropout=0.1):
        super().__init__()
        self.pred_len = pred_len
        self.n_channels = n_channels
        self.input_proj = nn.Conv1d(n_channels, hidden, 1)
        self.blocks = nn.Sequential(*[
            _TCNBlock(hidden, dilation=d, dropout=dropout)
            for d in (1, 2, 4, 8)])
        self.head = nn.Linear(hidden, pred_len * n_channels)

    def forward(self, x):
        h = self.blocks(self.input_proj(x.transpose(1, 2)))
        return self.head(h[:, :, -1]).view(-1, self.pred_len, self.n_channels)

    def encode(self, x):
        h = self.blocks(self.input_proj(x.transpose(1, 2)))
        return h[:, :, -1]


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
        self.pwconv = nn.Conv1d(n_channels, hidden, 1)
        self.norm = nn.BatchNorm1d(hidden)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, pred_len * n_channels)

    def _h(self, x):
        h = torch.relu(self.dwconv(x.transpose(1, 2)))
        h = torch.relu(self.pwconv(h))
        return self.drop(self.norm(h))

    def forward(self, x):
        return self.head(self._h(x)[:, :, -1]).view(
            -1, self.pred_len, self.n_channels)

    def encode(self, x):
        return self._h(x)[:, :, -1]


class MICNForecaster(nn.Module):
    def __init__(self, n_channels, seq_len, pred_len=1, hidden=64,
                 dropout=0.1):
        super().__init__()
        self.pred_len = pred_len
        self.n_channels = n_channels
        self.local_conv = nn.Conv1d(n_channels, hidden, 3, padding=1)
        self.global_conv = nn.Conv1d(n_channels, hidden, 7, padding=3)
        self.fuse = nn.Sequential(nn.Conv1d(hidden * 2, hidden, 1),
                                  nn.ReLU(), nn.Dropout(dropout))
        self.head = nn.Linear(hidden, pred_len * n_channels)

    def _h(self, x):
        x = x.transpose(1, 2)
        return self.fuse(torch.cat([torch.relu(self.local_conv(x)),
                                    torch.relu(self.global_conv(x))], dim=1))

    def forward(self, x):
        return self.head(self._h(x)[:, :, -1]).view(
            -1, self.pred_len, self.n_channels)

    def encode(self, x):
        return self._h(x)[:, :, -1]


class LSTMForecaster(nn.Module):
    def __init__(self, n_channels, seq_len, pred_len=1,
                 hidden_size=128, num_layers=2, dropout=0.1):
        super().__init__()
        self.pred_len = pred_len
        self.n_channels = n_channels
        self.lstm = nn.LSTM(n_channels, hidden_size, num_layers,
                            dropout=dropout if num_layers > 1 else 0.0,
                            batch_first=True)
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, pred_len * n_channels)

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.head(self.norm(h[:, -1, :])).view(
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


# ----------------------------------------------------------------------
# 重构/关联架构
# ----------------------------------------------------------------------
class AutoEncoder(nn.Module):
    def __init__(self, seq_len, n_channels, latent_dim=64,
                 hidden_1=512, hidden_2=256, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.n_channels = n_channels
        in_dim = seq_len * n_channels
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_1), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_1, hidden_2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_2, latent_dim))
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_2, hidden_1), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_1, in_dim))

    def forward(self, x):
        b = x.size(0)
        return self.decoder(self.encoder(x.reshape(b, -1))).view(
            b, self.seq_len, self.n_channels)

    def training_loss(self, x):
        return F.mse_loss(self(x), x)


class VAE(nn.Module):
    BETA = 1e-3

    def __init__(self, seq_len, n_channels, latent_dim=32,
                 hidden_1=512, hidden_2=256, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.n_channels = n_channels
        in_dim = seq_len * n_channels
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_1), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_1, hidden_2), nn.GELU(), nn.Dropout(dropout))
        self.fc_mu = nn.Linear(hidden_2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_2, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_2, hidden_1), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_1, in_dim))

    def encode(self, x):
        h = self.encoder(x.reshape(x.size(0), -1))
        return self.fc_mu(h), torch.clamp(self.fc_logvar(h), -10.0, 10.0)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) \
            if self.training else mu
        return self.decoder(z).view(x.size(0), self.seq_len,
                                    self.n_channels), mu, logvar

    @staticmethod
    def _kl(mu, logvar):
        return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)

    def training_loss(self, x):
        recon, mu, logvar = self(x)
        return F.mse_loss(recon, x) + self.BETA * self._kl(mu, logvar).mean()


class _UsadEncoder(nn.Module):
    def __init__(self, in_size, latent_size):
        super().__init__()
        self.linear1 = nn.Linear(in_size, int(in_size / 2))
        self.linear2 = nn.Linear(int(in_size / 2), int(in_size / 4))
        self.linear3 = nn.Linear(int(in_size / 4), latent_size)

    def forward(self, w):
        return torch.relu(self.linear3(torch.relu(
            self.linear2(torch.relu(self.linear1(w))))))


class _UsadDecoder(nn.Module):
    def __init__(self, latent_size, out_size):
        super().__init__()
        self.linear1 = nn.Linear(latent_size, int(out_size / 4))
        self.linear2 = nn.Linear(int(out_size / 4), int(out_size / 2))
        self.linear3 = nn.Linear(int(out_size / 2), out_size)

    def forward(self, z):
        return torch.sigmoid(self.linear3(torch.relu(
            self.linear2(torch.relu(self.linear1(z))))))


class UsadModel(nn.Module):
    ALPHA = BETA = 0.5

    def __init__(self, seq_len, n_channels, hidden_size=100):
        super().__init__()
        self.seq_len = int(seq_len)
        self.n_channels = int(n_channels)
        self.w_size = self.seq_len * self.n_channels
        self.z_size = self.seq_len * int(hidden_size)
        self.encoder = _UsadEncoder(self.w_size, self.z_size)
        self.decoder1 = _UsadDecoder(self.z_size, self.w_size)
        self.decoder2 = _UsadDecoder(self.z_size, self.w_size)
        self._epoch = 1

    def _flat(self, x):
        return x.reshape(x.size(0), -1)

    def forward(self, x):
        return self.decoder1(self.encoder(self._flat(x))).view(
            x.size(0), self.seq_len, self.n_channels)

    def _losses(self, x, n):
        batch = self._flat(x)
        z = self.encoder(batch)
        w1 = self.decoder1(z)
        w2 = self.decoder2(z)
        w3 = self.decoder2(self.encoder(w1))
        l1 = (1.0 / n) * F.mse_loss(w1, batch) + \
            (1.0 - 1.0 / n) * F.mse_loss(w3, batch)
        l2 = (1.0 / n) * F.mse_loss(w2, batch) - \
            (1.0 - 1.0 / n) * F.mse_loss(w3, batch)
        return l1, l2

    def fit(self, loader, epochs, lr, device):
        self.to(device)
        opt1 = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.decoder1.parameters()),
            lr=lr)
        opt2 = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.decoder2.parameters()),
            lr=lr)
        t0 = time.time()
        for epoch in range(1, epochs + 1):
            self.train()
            self._epoch = epoch
            n = float(epoch)
            total1 = total2 = 0.0
            seen = 0
            for x, _ in loader:
                x = x.to(device)
                loss1, _ = self._losses(x, n)
                loss1.backward()
                opt1.step()
                opt1.zero_grad()
                _, loss2 = self._losses(x, n)
                loss2.backward()
                opt2.step()
                opt2.zero_grad()
                total1 += float(loss1.item()) * x.size(0)
                total2 += float(loss2.item()) * x.size(0)
                seen += x.size(0)
            print(f"  [usad] epoch {epoch}/{epochs} "
                  f"L1={total1 / max(seen, 1):.5f} "
                  f"L2={total2 / max(seen, 1):.5f}", flush=True)
        return self.eval(), time.time() - t0


class AnomalyAttention(nn.Module):
    def __init__(self, win_size, d_model, nhead, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.win_size = win_size
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.sigma = nn.Parameter(torch.tensor(1.0))

    def _prior(self, device):
        idx = torch.arange(self.win_size, device=device).float()
        dist = (idx.unsqueeze(0) - idx.unsqueeze(1)) ** 2
        sigma = torch.clamp(self.sigma, min=0.1)
        prior = torch.exp(-dist / (2 * sigma ** 2))
        prior = prior / prior.sum(dim=-1, keepdim=True)
        return prior.unsqueeze(0).unsqueeze(0)

    def forward(self, x):
        b, length, _ = x.shape
        h, d = self.nhead, self.head_dim
        q = self.q_proj(x).view(b, length, h, d).transpose(1, 2)
        k = self.k_proj(x).view(b, length, h, d).transpose(1, 2)
        v = self.v_proj(x).view(b, length, h, d).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d)
        series = self.dropout(torch.softmax(scores, dim=-1))
        prior = self._prior(x.device).expand(b, h, length, length)
        out = torch.matmul(series, v)
        out = out.transpose(1, 2).contiguous().view(b, length, self.d_model)
        return self.out_proj(out), series, prior


class _ATBlock(nn.Module):
    def __init__(self, win_size, d_model, nhead, dim_ff, dropout):
        super().__init__()
        self.attn = AnomalyAttention(win_size, d_model, nhead, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, dim_ff), nn.GELU(),
                                nn.Dropout(dropout),
                                nn.Linear(dim_ff, d_model))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out, series, prior = self.attn(x)
        x = self.norm1(x + self.dropout(out))
        x = self.norm2(x + self.dropout(self.ff(x)))
        return x, series, prior


class AnomalyTransformer(nn.Module):
    def __init__(self, n_channels, win_size, d_model=64, nhead=4,
                 num_layers=2, dim_ff=128, dropout=0.1, lambda_kl=3.0):
        super().__init__()
        self.win_size = win_size
        self.n_channels = n_channels
        self.lambda_kl = lambda_kl
        self.input_proj = nn.Linear(n_channels, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, win_size, d_model) * 0.02)
        self.blocks = nn.ModuleList([
            _ATBlock(win_size, d_model, nhead, dim_ff, dropout)
            for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.reconstruction = nn.Linear(d_model, n_channels)

    def forward(self, x):
        h = self.input_proj(x) + self.pos_emb[:, :x.size(1), :]
        series, priors = [], []
        for blk in self.blocks:
            h, sa, pr = blk(h)
            series.append(sa)
            priors.append(pr)
        return self.reconstruction(self.norm(h)), series, priors

    def training_loss(self, x):
        recon, series, priors = self(x)
        assoc = 0.0
        for sa, pr in zip(series, priors):
            assoc = assoc + (pr * (torch.log(pr + 1e-8)
                                   - torch.log(sa + 1e-8))).sum(
                dim=-1).mean()
        assoc = assoc / len(series)
        return F.mse_loss(recon, x) - self.lambda_kl * assoc

    @torch.no_grad()
    def score_batch(self, x):
        recon, series, priors = self(x)
        rec = ((recon - x) ** 2).mean(dim=-1)
        assoc = 0.0
        for sa, pr in zip(series, priors):
            kl = (sa * (torch.log(sa + 1e-8)
                        - torch.log(pr + 1e-8))).sum(dim=-1)
            assoc = assoc + kl.mean(dim=1)
        assoc = assoc / len(series)
        return rec.max(dim=1).values, assoc.max(dim=1).values


class _EncoderBranch(nn.Module):
    def __init__(self, n_channels, win_size, d_model, nhead,
                 num_layers, dim_ff, dropout):
        super().__init__()
        self.input_proj = nn.Linear(n_channels, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, win_size, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_ff, dropout, batch_first=True,
            activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        h = self.input_proj(x) + self.pos_emb[:, :x.size(1), :]
        return self.norm(self.encoder(h))


class DCdetector(nn.Module):
    def __init__(self, n_channels, win_size, d_model=64, nhead=4,
                 num_layers=2, dim_ff=128, dropout=0.1, temperature=0.1):
        super().__init__()
        self.branch1 = _EncoderBranch(n_channels, win_size, d_model, nhead,
                                      num_layers, dim_ff, dropout)
        self.branch2 = _EncoderBranch(n_channels, win_size, d_model, nhead,
                                      num_layers, dim_ff, dropout)
        self.temperature = temperature

    def forward(self, x):
        return self.branch1(x), self.branch2(x)

    def training_loss(self, x):
        z1, z2 = self(x)
        b, length, d = z1.shape
        z1 = F.normalize(z1, dim=-1).reshape(b * length, d)
        z2 = F.normalize(z2, dim=-1).reshape(b * length, d)
        logits = torch.matmul(z1, z2.T) / self.temperature
        labels = torch.arange(b * length, device=z1.device)
        return F.cross_entropy(logits, labels)

    @torch.no_grad()
    def score_batch(self, x):
        z1, z2 = self(x)
        return (1 - F.cosine_similarity(z1, z2, dim=-1)).mean(dim=1)


class SBT(nn.Module):
    def __init__(self, n_channels, win_size, d_model=64, nhead=4,
                 num_layers=2, dim_ff=128, dropout=0.1, lambda_bt=5e-3,
                 noise_std=0.05, mask_ratio=0.15):
        super().__init__()
        self.encoder = _EncoderBranch(n_channels, win_size, d_model, nhead,
                                      num_layers, dim_ff, dropout)
        self.projector = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(),
                                       nn.Linear(d_model, d_model))
        self.lambda_bt = lambda_bt
        self.noise_std = noise_std
        self.mask_ratio = mask_ratio

    def forward(self, x):
        return self.projector(self.encoder(x))

    def augment(self, x, mode):
        if mode == "noise":
            return x + torch.randn_like(x) * self.noise_std
        mask = (torch.rand_like(x) > self.mask_ratio).float()
        return x * mask

    def training_loss(self, x):
        v1, v2 = self.augment(x, "noise"), self.augment(x, "mask")
        z1, z2 = self(v1), self(v2)
        b, length, d = z1.shape
        z1 = z1.reshape(b * length, d)
        z2 = z2.reshape(b * length, d)
        z1 = (z1 - z1.mean(0)) / (z1.std(0) + 1e-6)
        z2 = (z2 - z2.mean(0)) / (z2.std(0) + 1e-6)
        c = torch.matmul(z1.T, z2) / z1.size(0)
        on = torch.diagonal(c).add_(-1).pow_(2).sum()
        off = c.flatten()[:-1].view(d - 1, d + 1)[:, 1:].flatten() \
            .pow_(2).sum()
        return on + self.lambda_bt * off

    @torch.no_grad()
    def score_batch(self, x):
        v1, v2 = self.augment(x, "noise"), self.augment(x, "mask")
        return (1 - F.cosine_similarity(self(v1), self(v2), dim=-1)).mean(
            dim=1)


class SEBlock(nn.Module):
    def __init__(self, ch, kernel=3, dilation=1, dropout=0.1, reduction=4):
        super().__init__()
        pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(ch, ch, kernel, padding=pad, dilation=dilation)
        self.norm = nn.BatchNorm1d(ch)
        self.drop = nn.Dropout(dropout)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(ch, max(ch // reduction, 4)), nn.ReLU(),
            nn.Linear(max(ch // reduction, 4), ch), nn.Sigmoid())

    def forward(self, x):
        out = self.conv(x)[:, :, :x.size(-1)]
        out = self.norm(out + x)
        return self.drop(torch.relu(out * self.se(out).unsqueeze(-1)))


class SETCNForecaster(nn.Module):
    def __init__(self, n_channels, seq_len, pred_len=1, hidden=64,
                 dropout=0.1):
        super().__init__()
        self.pred_len = pred_len
        self.n_channels = n_channels
        self.input_proj = nn.Conv1d(n_channels, hidden, 1)
        self.blocks = nn.Sequential(*[
            SEBlock(hidden, dilation=d, dropout=dropout)
            for d in (1, 2, 4, 8)])
        self.head = nn.Linear(hidden, pred_len * n_channels)

    def encode(self, x):
        return self.blocks(self.input_proj(x.transpose(1, 2)))[:, :, -1]

    def forward(self, x):
        return self.head(self.encode(x)).view(-1, self.pred_len,
                                              self.n_channels)


# ----------------------------------------------------------------------
# 注册表
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Spec:
    slug: str
    display: str
    category: str
    subcategory: str
    family: str            # point | forecast | recon | at | dc | sbt | copod
    horizon: int = 1
    epochs: int = 10
    batch: int = 256
    max_batches: int = 800
    lr: float = 1e-4
    lag: int = 59
    clip: bool = True


def _specs():
    s = {}
    # statistical / traditional ML
    s["copod_raw"] = Spec("copod_raw", "COPOD(raw)", "statistical",
                          "pointwise_density", "point", lag=0, clip=False)
    s["ecod"] = Spec("ecod", "ECOD", "statistical",
                     "pointwise_density", "point", lag=0, clip=False)
    s["hbos"] = Spec("hbos", "HBOS", "statistical",
                     "pointwise_density", "point", lag=0, clip=False)
    s["isolation_forest"] = Spec(
        "isolation_forest", "IsolationForest", "traditional_ml",
        "pointwise_isolation", "point", lag=0, clip=False)
    s["lof"] = Spec("lof", "LOF", "traditional_ml",
                    "pointwise_isolation", "point", lag=0, clip=False)
    s["ocsvm"] = Spec("ocsvm", "OCSVM", "traditional_ml",
                      "pointwise_isolation", "point", lag=0, clip=False)
    # deep forecast
    for slug, disp, H in [
            ("transformer_forecast", "Transformer forecast-error", 40),
            ("lstm_forecast", "LSTM forecast-error", 30),
            ("tcn_forecast", "TCN forecast-error", 60),
            ("micn_forecast", "MICN forecast-error", 60),
            ("moderntcn_forecast", "ModernTCN forecast-error", 20),
            ("itransformer_forecast", "iTransformer forecast-error", 20)]:
        s[slug] = Spec(slug, disp, "deep_learning", "prediction_based",
                       "forecast", horizon=H, batch=512, max_batches=400)
    # reconstruction
    s["ae"] = Spec("ae", "AE recon-error", "deep_learning",
                   "reconstruction_based", "recon")
    s["vae"] = Spec("vae", "VAE recon-error", "deep_learning",
                    "reconstruction_based", "recon")
    s["usad"] = Spec("usad", "USAD recon-error", "deep_learning",
                     "reconstruction_based", "recon")
    # association
    s["anomaly_transformer"] = Spec(
        "anomaly_transformer", "AnomalyTransformer fused", "deep_learning",
        "association_based", "at", epochs=5, batch=128, max_batches=200)
    s["dcdetector"] = Spec("dcdetector", "DCdetector contrastive",
                           "deep_learning", "association_based", "dc",
                           epochs=5, batch=32, max_batches=200)
    s["sbt"] = Spec("sbt", "SBT view-diff", "deep_learning",
                    "association_based", "sbt", epochs=5, batch=128,
                    max_batches=200)
    # hybrid
    for slug, bb in [("copod_tcn_whiten", "tcn"),
                     ("copod_micn_whiten", "micn"),
                     ("copod_setcn_whiten", "setcn"),
                     ("copod_moderntcn_whiten", "moderntcn")]:
        s[slug] = Spec(slug, f"COPOD(raw)+COPOD({bb}-latentWhiten)[maxZ]",
                       "hybrid", "multi_evidence", "copod")
    return s


SPECS = _specs()
SLUGS = list(SPECS)

# 旧论文表 SWaT static Normal99 F1（用于验收核对）
REFERENCE_F1 = {
    "dcdetector": 0.805223,
    "copod_micn_whiten": 0.796415,
    "copod_setcn_whiten": 0.793275,
    "copod_moderntcn_whiten": 0.791936,
    "copod_tcn_whiten": 0.789976,
    "transformer_forecast": 0.788536,
    "lstm_forecast": 0.765769,
    "anomaly_transformer": 0.762880,
    "tcn_forecast": 0.757990,
    "isolation_forest": 0.757464,
    "micn_forecast": 0.752323,
    "vae": 0.751446,
    "moderntcn_forecast": 0.743761,
    "ae": 0.738807,
    "usad": 0.686719,
    "itransformer_forecast": 0.081007,
    "sbt": 0.025495,
}


# ----------------------------------------------------------------------
# 训练/打分基础
# ----------------------------------------------------------------------
class WindowDS(Dataset):
    def __init__(self, X, seq_len=L, pred_len=1):
        self.X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        self.L = int(seq_len)
        self.H = int(pred_len)
        self.n = max(0, len(self.X) - self.L - self.H + 1)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return self.X[i:i + self.L], self.X[i + self.L:i + self.L + self.H]


def _seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)


def _train_loop(model, Xtr, L_, H, epochs, batch, max_batches, lr, device,
                use_custom=False, pred_first=False, tag=""):
    loader = DataLoader(WindowDS(Xtr, L_, H), batch_size=batch,
                        shuffle=True, num_workers=0)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.MSELoss()
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        total, seen = 0.0, 0
        for i, (x, y) in enumerate(loader):
            if i >= max_batches:
                break
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            if use_custom:
                loss = model.training_loss(x)
            elif pred_first:
                loss = crit(model(x)[:, 0, :], y[:, 0, :])
            else:
                loss = crit(model(x), y)
            loss.backward()
            opt.step()
            total += float(loss.item()) * x.size(0)
            seen += x.size(0)
        print(f"  [{tag}] epoch {epoch + 1}/{epochs} "
              f"loss={total / max(seen, 1):.6f}", flush=True)
    return model.eval(), time.time() - t0


def _build_deep(slug, n_channels, pred_len=1):
    _seed(42)
    if slug == "transformer_forecast":
        return TimeSeriesTransformer(n_channels, L, pred_len)
    if slug == "lstm_forecast":
        return LSTMForecaster(n_channels, L, pred_len)
    if slug == "tcn_forecast":
        return TCNForecaster(n_channels, L, pred_len)
    if slug == "micn_forecast":
        return MICNForecaster(n_channels, L, pred_len)
    if slug == "moderntcn_forecast":
        return ModernTCNForecaster(n_channels, L, pred_len)
    if slug == "itransformer_forecast":
        return ITransformer(n_channels, L, pred_len)
    if slug == "ae":
        return AutoEncoder(L, n_channels)
    if slug == "vae":
        return VAE(L, n_channels)
    if slug == "usad":
        return UsadModel(L, n_channels)
    if slug == "anomaly_transformer":
        return AnomalyTransformer(n_channels, L)
    if slug == "dcdetector":
        return DCdetector(n_channels, L)
    if slug == "sbt":
        return SBT(n_channels, L)
    raise ValueError(slug)


@torch.no_grad()
def _forecast_score(model, X, device, batch=2048):
    view = np.lib.stride_tricks.sliding_window_view(X, L + 1, axis=0)
    scores, preds, trues = [], [], []
    for s in range(0, len(view), batch):
        w = view[s:s + batch].transpose(0, 2, 1)
        x = torch.from_numpy(np.ascontiguousarray(w[:, :-1])).float().to(device)
        y = torch.from_numpy(np.ascontiguousarray(w[:, -1])).float().to(device)
        pred = model(x)[:, 0, :]
        scores.append(((pred - y) ** 2).mean(dim=1).cpu().numpy())
        preds.append(pred.cpu().numpy())
        trues.append(y.cpu().numpy())
    return (np.concatenate(scores).astype(np.float64),
            np.concatenate(preds), np.concatenate(trues))


@torch.no_grad()
def _recon_score(kind, model, X, device, batch=1024):
    view = np.lib.stride_tricks.sliding_window_view(X, L, axis=0)
    parts = []
    for s in range(0, len(view), batch):
        w = view[s:s + batch].transpose(0, 2, 1)
        x = torch.from_numpy(np.ascontiguousarray(w)).float().to(device)
        if kind == "vae":
            recon = model(x)[0]
        else:
            recon = model(x)
        parts.append((((recon[:, -1] - x[:, -1]) ** 2).mean(dim=1)
                      .cpu().numpy()))
    return np.concatenate(parts).astype(np.float64)


@torch.no_grad()
def _at_scores(model, X, device, batch=512):
    view = np.lib.stride_tricks.sliding_window_view(X, L, axis=0)
    rec, assoc = [], []
    for s in range(0, len(view), batch):
        w = view[s:s + batch].transpose(0, 2, 1)
        x = torch.from_numpy(np.ascontiguousarray(w)).float().to(device)
        r, a = model.score_batch(x)
        rec.append(r.cpu().numpy())
        assoc.append(a.cpu().numpy())
    return np.concatenate(rec), np.concatenate(assoc)


@torch.no_grad()
def _view_score(model, X, device, batch=512):
    view = np.lib.stride_tricks.sliding_window_view(X, L, axis=0)
    parts = []
    for s in range(0, len(view), batch):
        w = view[s:s + batch].transpose(0, 2, 1)
        x = torch.from_numpy(np.ascontiguousarray(w)).float().to(device)
        parts.append(model.score_batch(x).cpu().numpy())
    return np.concatenate(parts)


def _at_fuse(rn, an, rv, av, rt, at):
    def norm(x, lo, hi):
        return (x - lo) / (hi - lo + 1e-8)
    lo_r, hi_r = float(rn.min()), float(rn.max())
    lo_a, hi_a = float(an.min()), float(an.max())
    return (norm(rn, lo_r, hi_r) + norm(an, lo_a, hi_a),
            norm(rv, lo_r, hi_r) + norm(av, lo_a, hi_a),
            norm(rt, lo_r, hi_r) + norm(at, lo_a, hi_a))


def _param_stats(model):
    p = sum(x.numel() for x in model.parameters())
    b = sum(x.numel() * x.element_size() for x in model.parameters())
    b += sum(x.numel() * x.element_size() for x in model.buffers())
    return int(p), int(b)


def _fitted_bytes(obj, depth=0):
    if depth > 4:
        return 0
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if hasattr(obj, "tree_") and hasattr(obj.tree_, "__getstate__"):
        try:
            return sum(int(v.nbytes) for v in obj.tree_.__getstate__().values()
                       if isinstance(v, np.ndarray))
        except Exception:  # noqa: BLE001
            pass
    if isinstance(obj, (list, tuple)):
        return sum(_fitted_bytes(x, depth + 1) for x in obj)
    if hasattr(obj, "__dict__"):
        total = 0
        for k, v in vars(obj).items():
            if ("decision_score" in k or k in ("labels_", "U_l", "U_r",
                                               "U_skew", "O")):
                continue
            total += _fitted_bytes(v, depth + 1)
        return total
    return 0


def _latency_torch(model, n_channels, device, repeats=200):
    x = torch.randn(1, L, n_channels, device=device)
    model.eval()
    with torch.inference_mode():
        for _ in range(20):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))


def _latency_np(fn, X_one, repeats=10):
    for _ in range(3):
        fn(X_one)
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(X_one)
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))


# ----------------------------------------------------------------------
# 点式经典模型
# ----------------------------------------------------------------------
def _fit_pointwise(slug, Xtr):
    from pyod.models.copod import COPOD
    from pyod.models.ecod import ECOD
    from pyod.models.hbos import HBOS
    from pyod.models.lof import LOF
    from pyod.models.ocsvm import OCSVM

    rng = np.random.RandomState(42)
    if slug == "copod_raw":
        m, fit_X = COPOD(contamination=0.01, n_jobs=1), Xtr
    elif slug == "ecod":
        m, fit_X = ECOD(contamination=0.01, n_jobs=1), Xtr
    elif slug == "hbos":
        m, fit_X = HBOS(n_bins=10, contamination=0.01), Xtr
    elif slug == "isolation_forest":
        m = IsolationForest(n_estimators=100, max_samples="auto",
                            contamination="auto", max_features=1.0,
                            bootstrap=False, random_state=42, n_jobs=-1)
        fit_X = Xtr
    elif slug == "lof":
        idx = rng.choice(len(Xtr), min(20000, len(Xtr)), replace=False)
        m = LOF(n_neighbors=20, novelty=True, contamination=0.01, n_jobs=-1)
        fit_X = Xtr[idx]
    elif slug == "ocsvm":
        idx = rng.choice(len(Xtr), min(10000, len(Xtr)), replace=False)
        m = OCSVM(kernel="rbf", nu=0.01, gamma="scale", cache_size=1000,
                  contamination=0.01)
        fit_X = Xtr[idx]
    else:
        raise ValueError(slug)
    t0 = time.time()
    m.fit(fit_X)
    return m, time.time() - t0


def _score_pointwise(slug, model, X, batch=100_000):
    parts = []
    for s in range(0, len(X), batch):
        chunk = X[s:s + batch]
        if slug == "isolation_forest":
            parts.append(-model.score_samples(chunk))
        else:
            parts.append(model.decision_function(chunk))
    return np.concatenate(parts).astype(np.float64)


# ----------------------------------------------------------------------
# COPOD 融合
# ----------------------------------------------------------------------
def _build_backbone(kind, n_channels):
    _seed(42)
    if kind == "tcn":
        return TCNForecaster(n_channels, L)
    if kind == "micn":
        return MICNForecaster(n_channels, L)
    if kind == "moderntcn":
        return ModernTCNForecaster(n_channels, L)
    if kind == "setcn":
        return SETCNForecaster(n_channels, L)
    raise ValueError(kind)


@torch.no_grad()
def _extract_latent(kind, model, X, device, batch=2048):
    view = np.lib.stride_tricks.sliding_window_view(X, L, axis=0)
    parts = []
    for s in range(0, len(view), batch):
        w = view[s:s + batch].transpose(0, 2, 1)
        x = torch.from_numpy(np.ascontiguousarray(w)).float().to(device)
        parts.append(model.encode(x).cpu().numpy())
    return np.concatenate(parts).astype(np.float32)


def _copod_fuse(raw_n, raw_v, raw_t, lat_n, lat_v, lat_t, yv, yt):
    rn = D.win_mean(raw_n)
    wn = D.win_mean(lat_n)
    Tlen = min(len(rn), len(wn))
    rn, wn = rn[-Tlen:], wn[-Tlen:]
    rv, yv_r = D.align_eval(raw_v, yv, lag=0)
    wv, yv_w = D.align_eval(lat_v, yv, lag=59)
    nv = min(len(rv), len(wv), len(yv_r), len(yv_w))
    rv, wv, yv2 = rv[:nv], wv[:nv], yv_r[:nv]
    rt, yt_r = D.align_eval(raw_t, yt, lag=0)
    wt, yt_w = D.align_eval(lat_t, yt, lag=59)
    nt = min(len(rt), len(wt), len(yt_r), len(yt_w))
    rt, wt, yt2 = rt[:nt], wt[:nt], yt_r[:nt]
    sn = np.maximum(D.tail_z(rn, rn), D.tail_z(wn, wn))
    sv = np.maximum(D.tail_z(rv, rn), D.tail_z(wv, wn))
    st = np.maximum(D.tail_z(rt, rn), D.tail_z(wt, wn))
    return sn, sv, st, yv2, yt2


# ----------------------------------------------------------------------
# 单模型执行
# ----------------------------------------------------------------------
def _result_dir(spec, dataset):
    return AC / spec.category / spec.subcategory / spec.slug / dataset


def _to_phys(arr, b):
    return (np.asarray(arr) * b["scaler_scale"] + b["scaler_mean"]).astype(
        np.float32)


def run_one(slug, dataset, args, device):
    spec = SPECS[slug]
    lag = int(getattr(args, "alignment_lag", None) or spec.lag)
    if spec.family != "forecast":
        lag = spec.lag
    b = D.load(dataset)
    Xtr, Xv, Xt = b["train_X"], b["val_X"], b["test_X"]
    yv, yt = b["val_y"].astype(int), b["test_y"].astype(int)
    fit_time = 0.0
    params, size_bytes, fitted = 0, 0, 0
    latency = float("nan")
    pred_pack = {}

    if spec.family == "point":
        model, fit_time = _fit_pointwise(slug, Xtr)
        sn_p = _score_pointwise(slug, model, Xtr)
        sv_p = _score_pointwise(slug, model, Xv)
        st_p = _score_pointwise(slug, model, Xt)
        fitted = _fitted_bytes(model)
        size_bytes = fitted
        latency = _latency_np(
            lambda z: (-model.score_samples(z) if slug == "isolation_forest"
                       else model.decision_function(z)), Xt[:1])
        sn_eval = D.normal_eval_scores(sn_p)
        sv, yv2 = D.align_eval(sv_p, yv, lag=0)
        st, yt2 = D.align_eval(st_p, yt, lag=0)
        point_scores = (sn_p, sv_p, st_p)
    elif spec.family == "forecast":
        Xtr_c, Xv_c, Xt_c = D.clip_train(Xtr, Xv, Xt)
        model = _build_deep(slug, Xtr.shape[1], spec.horizon).to(device)
        model, fit_time = _train_loop(
            model, Xtr_c, L, spec.horizon, spec.epochs, spec.batch,
            spec.max_batches, spec.lr, device, pred_first=False, tag=slug)
        params, size_bytes = _param_stats(model)
        sn_p, _, _ = _forecast_score(model, Xtr_c, device)
        sv_p, pv, tv = _forecast_score(model, Xv_c, device)
        st_p, pt, tt = _forecast_score(model, Xt_c, device)
        sn_eval = D.normal_eval_scores(sn_p)
        sv, yv2 = D.align_eval(sv_p, yv, lag=lag)
        st, yt2 = D.align_eval(st_p, yt, lag=lag)
        point_scores = (sn_p, sv_p, st_p)
        pred_pack = {"val_pred": _to_phys(pv, b), "val_true": _to_phys(tv, b),
                     "test_pred": _to_phys(pt, b),
                     "test_true": _to_phys(tt, b)}
        latency = _latency_torch(model, Xtr.shape[1], device)
    elif spec.family == "recon":
        Xtr_c, Xv_c, Xt_c = D.clip_train(Xtr, Xv, Xt)
        if slug == "usad":
            Xu = D.minmax01(Xtr_c, Xv_c, Xt_c)
            Xtr_u, Xv_u, Xt_u = Xu
            model = _build_deep(slug, Xtr.shape[1]).to(device)
            ds = WindowDS(Xtr_u, L, 1)
            sub = torch.utils.data.Subset(
                ds, list(range(min(len(ds), spec.max_batches * spec.batch))))
            loader = DataLoader(sub, batch_size=spec.batch, shuffle=True)
            model, fit_time = model.fit(loader, spec.epochs, spec.lr, device)
            sn_p = _recon_score(slug, model, Xtr_u, device)
            sv_p = _recon_score(slug, model, Xv_u, device)
            st_p = _recon_score(slug, model, Xt_u, device)
            latency = _latency_torch(model, Xtr.shape[1], device)
        else:
            model = _build_deep(slug, Xtr.shape[1]).to(device)
            model, fit_time = _train_loop(
                model, Xtr_c, L, 1, spec.epochs, spec.batch,
                spec.max_batches, spec.lr, device, use_custom=True, tag=slug)
            sn_p = _recon_score(slug, model, Xtr_c, device)
            sv_p = _recon_score(slug, model, Xv_c, device)
            st_p = _recon_score(slug, model, Xt_c, device)
            latency = _latency_torch(model, Xtr.shape[1], device)
        params, size_bytes = _param_stats(model)
        sn_eval = D.normal_eval_scores(sn_p)
        sv, yv2 = D.align_eval(sv_p, yv, lag=lag)
        st, yt2 = D.align_eval(st_p, yt, lag=lag)
        point_scores = (sn_p, sv_p, st_p)
    elif spec.family == "at":
        Xtr_c, Xv_c, Xt_c = D.clip_train(Xtr, Xv, Xt)
        model = _build_deep(slug, Xtr.shape[1]).to(device)
        model, fit_time = _train_loop(
            model, Xtr_c, L, 1, spec.epochs, spec.batch,
            spec.max_batches, spec.lr, device, use_custom=True, tag=slug)
        rn, an = _at_scores(model, Xtr_c, device)
        rv, av = _at_scores(model, Xv_c, device)
        rt, at = _at_scores(model, Xt_c, device)
        sn_p, sv_p, st_p = _at_fuse(rn, an, rv, av, rt, at)
        params, size_bytes = _param_stats(model)
        latency = _latency_torch(model, Xtr.shape[1], device)
        sn_eval = D.normal_eval_scores(sn_p)
        sv, yv2 = D.align_eval(sv_p, yv, lag=lag)
        st, yt2 = D.align_eval(st_p, yt, lag=lag)
        point_scores = (sn_p, sv_p, st_p)
    elif spec.family in ("dc", "sbt"):
        Xtr_c, Xv_c, Xt_c = D.clip_train(Xtr, Xv, Xt)
        model = _build_deep(slug, Xtr.shape[1]).to(device)
        model, fit_time = _train_loop(
            model, Xtr_c, L, 1, spec.epochs, spec.batch,
            spec.max_batches, spec.lr, device, use_custom=True, tag=slug)
        _seed(1234)  # SBT 的随机增强固定下来，保证可复现
        sn_p = _view_score(model, Xtr_c, device)
        sv_p = _view_score(model, Xv_c, device)
        st_p = _view_score(model, Xt_c, device)
        params, size_bytes = _param_stats(model)
        latency = _latency_torch(model, Xtr.shape[1], device)
        sn_eval = D.normal_eval_scores(sn_p)
        sv, yv2 = D.align_eval(sv_p, yv, lag=lag)
        st, yt2 = D.align_eval(st_p, yt, lag=lag)
        point_scores = (sn_p, sv_p, st_p)
    elif spec.family == "copod":
        bb = slug.replace("copod_", "").replace("_whiten", "")
        from pyod.models.copod import COPOD
        Xtr_c, Xv_c, Xt_c = D.clip_train(Xtr, Xv, Xt)
        model = _build_backbone(bb, Xtr.shape[1]).to(device)
        model, fit_time = _train_loop(
            model, Xtr_c, L, 1, 10, 256, 800, 1e-4, device, pred_first=True,
            tag=bb)
        Ftr = _extract_latent(bb, model, Xtr_c, device)
        Fv = _extract_latent(bb, model, Xv_c, device)
        Ft = _extract_latent(bb, model, Xt_c, device)
        idx = np.random.RandomState(42).choice(
            len(Ftr), min(FIT_N, len(Ftr)), replace=False)
        pca = PCA(n_components=min(PCA_DIM, Ftr.shape[1]), whiten=True,
                  random_state=42).fit(Ftr[idx])
        Fw, Fvw, Ftw = pca.transform(Ftr), pca.transform(Fv), pca.transform(Ft)
        lo = np.quantile(Fw, CLIP_Q[0], axis=0)
        hi = np.quantile(Fw, CLIP_Q[1], axis=0)
        Fw, Fvw, Ftw = (np.clip(Fw, lo, hi), np.clip(Fvw, lo, hi),
                        np.clip(Ftw, lo, hi))
        m_w = COPOD(contamination=0.01, n_jobs=1).fit(
            Fw[np.random.RandomState(42).choice(
                len(Fw), min(FIT_N, len(Fw)), replace=False)])
        m_r = COPOD(contamination=0.01, n_jobs=1).fit(Xtr)

        def _cs(m, Z, bs=100_000):
            return np.concatenate([m.decision_function(Z[i:i + bs])
                                   for i in range(0, len(Z), bs)])

        snw, svw, stw = _cs(m_w, Fw), _cs(m_w, Fvw), _cs(m_w, Ftw)
        snr, svr, str_ = _cs(m_r, Xtr), _cs(m_r, Xv), _cs(m_r, Xt)
        sn, sv, st, yv2, yt2 = _copod_fuse(
            snr, svr, str_, snw, svw, stw, yv, yt)
        sn_eval = sn
        params, size_bytes = _param_stats(model)
        fitted = _fitted_bytes(m_r) + _fitted_bytes(m_w) + int(
            pca.components_.nbytes + pca.mean_.nbytes + pca.explained_variance_.nbytes)
        size_bytes += fitted

        def _lat(z):
            import torch as _t
            with _t.no_grad():
                x = torch.from_numpy(z[None, :, :]).float().to(device)
                lat = model.encode(x).cpu().numpy()
            r1 = float(m_r.decision_function(z[-1:])[0])
            r2 = float(m_w.decision_function(pca.transform(lat))[0])
            return r1 + r2
        latency = _latency_np(_lat, Xt[-L:], repeats=5)
        point_scores = (snr, svr, str_)
        sn_eval, sv, st = sn, sv, st
        skip_align = True
    else:
        raise ValueError(spec.family)

    if spec.family != "copod":
        skip_align = False

    # 评估网格
    if not skip_align:
        nv = min(len(sv), len(yv2))
        sv, yv2 = sv[:nv], yv2[:nv]
        nt = min(len(st), len(yt2))
        st, yt2 = st[:nt], yt2[:nt]
        sn_eval = D.normal_eval_scores(point_scores[0])
    else:
        nv = min(len(sv), len(yv2))
        sv, yv2 = sv[:nv], yv2[:nv]
        nt = min(len(st), len(yt2))
        st, yt2 = st[:nt], yt2[:nt]

    fs = b["sampling_seconds"]
    static = T.evaluate_scheme(yt2, st, sn_eval, 0, 1, fs)
    dyn = T.threshold_suite(yv2, sv, yt2, st, sn_eval, fs)
    sel_mode, sel_wh = T.select_on_validation(yv2, sv, sn_eval, fs)
    sel = next(r for r in dyn if r["mode"] == sel_mode
               and r["window_h"] == sel_wh)
    sel_val = T.evaluate_scheme(yv2, sv, sn_eval, sel_mode, sel_wh, fs)
    dyn_only = [r for r in dyn if r["mode"] != 0]
    orc = max(dyn_only, key=lambda r: (r["F1"], r["PA_F1"]))
    orc_mode, orc_wh = orc["mode"], orc["window_h"]
    rob = T.robustness_stats(dyn)
    rob["val_oracle_gap"] = float(orc["F1"] - sel["F1"])
    rob["val_test_gap"] = float(sel["F1"] - sel_val["F1"])
    rob["val_selected_F1"] = float(sel_val["F1"])

    out = _result_dir(spec, dataset)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "scores.npz",
        normal_point_score=np.asarray(point_scores[0], dtype=np.float32),
        val_point_score=np.asarray(point_scores[1], dtype=np.float32),
        test_point_score=np.asarray(point_scores[2], dtype=np.float32),
        normal_eval_score=np.asarray(sn_eval, dtype=np.float32),
        val_eval_score=np.asarray(sv, dtype=np.float32),
        test_eval_score=np.asarray(st, dtype=np.float32),
        val_label=yv2.astype(np.int8), test_label=yt2.astype(np.int8),
        mode=np.int16(sel_mode), window_h=np.int16(sel_wh),
        alignment_lag=np.int16(lag))
    if pred_pack:
        np.savez_compressed(out / "predictions.npz", **pred_pack)

    result = {
        "schema_version": SCHEMA, "package": "anomaly_detection",
        "model": spec.display, "slug": spec.slug,
        "category": spec.category, "subcategory": spec.subcategory,
        "dataset": dataset, "status": "ok",
        "dataset_meta": {
            "n_features": b["meta"]["n_features"],
            "n_train": int(len(Xtr)), "n_val": int(len(Xv)),
            "n_test": int(len(Xt)),
            "val_positives": int(yv.sum()),
            "test_positives": int(yt.sum()),
            "sampling_seconds": fs,
        },
        "config": {
            "seq_len": L, "eval_window": W, "alignment_lag": lag,
            "epochs": spec.epochs, "batch_size": spec.batch,
            "max_batches": spec.max_batches, "lr": spec.lr,
            "horizon": spec.horizon, "clip": spec.clip,
            "device": str(device), "seed": 42,
            "score_mode": ("recon+association(train-normal minmax)"
                           if spec.family == "at" else
                           ("raw+latent tail-z max" if spec.family == "copod"
                            else "default")),
        },
        "training": {"fit_time_s": float(fit_time), "params": int(params),
                     "fitted_state_bytes": int(fitted),
                     "size_bytes": int(size_bytes)},
        "latency": {
            "batch_size": 1, "median_ms": float(latency),
            "device": str(device), "warmup": 20, "repeats": 200,
            "note": ("pyod COPOD/ECOD 每次 call 重新计算训练集 ECDF，"
                     "单样本延迟包含该开销"
                     if slug in ("copod_raw", "ecod") else
                     ("含 raw+latent 两次 COPOD 打分" if spec.family == "copod"
                      else "")),
        },
        "static": static,
        "dynamic": dyn,
        "selected_val": sel,
        "oracle_test": orc,
        "robustness": rob,
        "files": {"scores": "scores.npz",
                  **({"predictions": "predictions.npz"} if pred_pack else {})},
        "elapsed_s": float(time.time() - getattr(args, "_t0", time.time())),
    }
    (out / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] {spec.slug:24s} {dataset:16s} "
          f"static F1={static['F1']:.4f} AUC={static['AUC']:.4f} "
          f"sel({sel_mode}/{sel_wh}h)={sel['F1']:.4f} "
          f"oracle={orc['F1']:.4f} params={params:,}", flush=True)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


# ----------------------------------------------------------------------
# 汇总
# ----------------------------------------------------------------------
def _iter_metrics():
    for p in sorted(AC.glob("*/*/*/*/metrics.json")):
        yield json.loads(p.read_text(encoding="utf-8"))


def summarize():
    rows, dyn_rows, rob_rows = [], [], []
    for r in _iter_metrics():
        if r.get("status") != "ok":
            continue
        base = {
            "model": r["slug"], "category": r["category"],
            "subcategory": r["subcategory"], "dataset": r["dataset"],
            "params": r["training"]["params"],
            "size_bytes": r["training"]["size_bytes"],
            "latency_ms": r["latency"]["median_ms"],
        }
        for variant, met in [("static_n99", r["static"]),
                             ("selected_val", r["selected_val"]),
                             ("oracle_test", r["oracle_test"])]:
            rows.append({**base, "variant": variant,
                         "mode": met["mode"], "window_h": met["window_h"],
                         "P": met["P"], "R": met["R"], "F1": met["F1"],
                         "PA_F1": met["PA_F1"], "AUC": met["AUC"],
                         "FPR": met["FPR"], "n": met["n"],
                         "positives": met["positives"]})
        for met in r["dynamic"]:
            dyn_rows.append({**base, "mode": met["mode"],
                             "window_h": met["window_h"], "F1": met["F1"],
                             "PA_F1": met["PA_F1"], "FPR": met["FPR"],
                             "AUC": met["AUC"]})
        rob = r.get("robustness", {})
        rob_rows.append({
            "model": r["slug"], "category": r["category"],
            "dataset": r["dataset"], "static_F1": r["static"]["F1"],
            "selected_F1": r["selected_val"]["F1"],
            "oracle_F1": r["oracle_test"]["F1"],
            "f1_min": rob.get("f1_min"), "f1_std": rob.get("f1_std"),
            "f1_at_fpr5": rob.get("f1_at_fpr5"),
            "val_oracle_gap": rob.get("val_oracle_gap"),
            "val_test_gap": rob.get("val_test_gap"),
        })
    if not rows:
        print("[summary] no metrics found")
        return
    with open(AC / "SUMMARY.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(AC / "SUMMARY_DYNAMIC.csv", "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(dyn_rows[0].keys()))
        w.writeheader()
        w.writerows(dyn_rows)
    wide = []
    for r in _iter_metrics():
        if r.get("status") != "ok":
            continue
        st, se, orc = r["static"], r["selected_val"], r["oracle_test"]
        rb = r.get("robustness", {})
        wide.append({
            "model": r["slug"], "category": r["category"],
            "subcategory": r["subcategory"], "dataset": r["dataset"],
            "params": r["training"]["params"],
            "size_bytes": r["training"]["size_bytes"],
            "latency_ms": r["latency"]["median_ms"],
            "static_P": st["P"], "static_R": st["R"],
            "static_F1": st["F1"], "static_PA_F1": st["PA_F1"],
            "static_AUC": st["AUC"], "static_FPR": st["FPR"],
            "selected_mode": se["mode"], "selected_window_h": se["window_h"],
            "selected_F1": se["F1"], "selected_PA_F1": se["PA_F1"],
            "selected_FPR": se["FPR"],
            "oracle_mode": orc["mode"], "oracle_window_h": orc["window_h"],
            "oracle_F1": orc["F1"], "oracle_PA_F1": orc["PA_F1"],
            "f1_min": rb.get("f1_min"), "f1_std": rb.get("f1_std"),
            "f1_at_fpr5": rb.get("f1_at_fpr5"),
            "val_oracle_gap": rb.get("val_oracle_gap"),
        })
    with open(AC / "SUMMARY_WIDE.csv", "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(wide[0].keys()))
        w.writeheader()
        w.writerows(wide)
    print(f"[summary] wrote {AC / 'SUMMARY.csv'} rows={len(rows)}")
    _write_md(rows, dyn_rows, rob_rows)


def _write_md(rows, dyn_rows, rob_rows):
    static = [r for r in rows if r["variant"] == "static_n99"]
    sel = [r for r in rows if r["variant"] == "selected_val"]
    lines = ["# 异常检测汇总", "",
             "- 主口径：static Normal99；`selected_val` 为验证集选动态方案；",
             "  `oracle_test` 为测试集选方案（上界，不可部署）。",
             "- 指标：P/R/F1/PA-F1/AUC/FPR，严格 `>` 告警。", "",
             "## SWaT 静态 Normal99", "",
             "| model | category | P | R | F1 | PA-F1 | AUC |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for r in sorted([x for x in static if x["dataset"] == "swat"],
                    key=lambda x: -x["F1"]):
        lines.append(f"| {r['model']} | {r['category']} | {r['P']:.4f} | "
                     f"{r['R']:.4f} | {r['F1']:.4f} | "
                     f"{r['PA_F1']:.4f} | {r['AUC']:.4f} |")
    sw_static = {r["model"]: r for r in static if r["dataset"] == "swat"}
    lines += ["", "## SWaT 复现核对（static F1 vs 旧论文表）", "",
              "| model | new F1 | ref F1 | Δ |", "|---|---:|---:|---:|"]
    for slug in sorted(REFERENCE_F1, key=lambda x: -REFERENCE_F1[x]):
        if slug not in sw_static:
            continue
        new_f1 = sw_static[slug]["F1"]
        ref = REFERENCE_F1[slug]
        lines.append(f"| {slug} | {new_f1:.4f} | {ref:.4f} | "
                     f"{new_f1 - ref:+.4f} |")
    lines += ["", "## SWaT 验证集选方案", "",
              "| model | mode | window_h | F1 | PA-F1 | FPR |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in sorted([x for x in sel if x["dataset"] == "swat"],
                    key=lambda x: -x["F1"]):
        lines.append(f"| {r['model']} | {r['mode']} | {r['window_h']} | "
                     f"{r['F1']:.4f} | {r['PA_F1']:.4f} | "
                     f"{r['FPR']:.4f} |")
    lines += ["", "## 鲁棒性（SWaT，18 个动态方案）", "",
              "| model | static F1 | selected F1 | oracle F1 | min F1 | std F1 | "
              "F1@FPR≤5% | val-oracle gap |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in sorted([x for x in rob_rows if x["dataset"] == "swat"],
                    key=lambda x: -x["static_F1"]):
        def f(v):
            return "nan" if v is None or not np.isfinite(v) else f"{v:.4f}"
        lines.append(
            f"| {r['model']} | {f(r['static_F1'])} | {f(r['selected_F1'])} | "
            f"{f(r['oracle_F1'])} | {f(r['f1_min'])} | {f(r['f1_std'])} | "
            f"{f(r['f1_at_fpr5'])} | {f(r['val_oracle_gap'])} |")
    lines += ["", "## 跨数据集稳定性（static F1）", "",
              "| model | n | mean F1 | std F1 | min F1 | mean rank | "
              "rank std | worst rank | top3 | wins |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    by_ds = {}
    for r in static:
        by_ds.setdefault(r["dataset"], []).append(r)
    ranks = {m: [] for m in {r["model"] for r in static}}
    for ds, arr in by_ds.items():
        for i, r in enumerate(sorted(arr, key=lambda x: -x["F1"]), 1):
            ranks[r["model"]].append(i)
    for model in sorted(ranks):
        vals = np.array([r["F1"] for r in static if r["model"] == model],
                        dtype=float)
        rr = np.array(ranks[model], dtype=float)
        lines.append(f"| {model} | {len(vals)} | {vals.mean():.4f} | "
                     f"{vals.std():.4f} | {vals.min():.4f} | "
                     f"{rr.mean():.2f} | {rr.std():.2f} | "
                     f"{int(rr.max())} | {int((rr <= 3).sum())} | "
                     f"{int((rr == 1).sum())} |")
    # 各数据集 static F1 透视
    ds_list = sorted({r["dataset"] for r in static})
    models = sorted({r["model"] for r in static})
    lines += ["", "## 各数据集 static F1", "",
              "| model | " + " | ".join(ds_list) + " | mean |",
              "|---|" + "|".join(["---:"] * (len(ds_list) + 1)) + "|"]
    for m in models:
        vals = {}
        for r in static:
            if r["model"] == m:
                vals[r["dataset"]] = r["F1"]
        arr = [vals.get(d, float("nan")) for d in ds_list]
        lines.append(f"| {m} | " + " | ".join(
            "—" if v != v else f"{v:.4f}" for v in arr
        ) + f" | {np.nanmean(arr):.4f} |")
    lines.append("")

    lines += ["", "## 规模与延迟（SWaT）", "",
              "| model | params | size | latency(ms) |",
              "|---|---:|---:|---:|"]
    for r in sorted([x for x in sel if x["dataset"] == "swat"],
                    key=lambda x: x["params"]):
        lines.append(f"| {r['model']} | {r['params']:,} | "
                     f"{r['size_bytes'] / 1e6:.3f} MB | "
                     f"{r['latency_ms']:.3f} |")
    (AC / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[summary] wrote {AC / 'SUMMARY.md'}")


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="anomaly detection runner")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--alignment-lag", type=int, default=None,
                    help="预测残差分支的对齐 lag；默认 59（旧协议），"
                         "60 为修正版")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.summary:
        summarize()
        return
    if args.smoke:
        args.datasets = args.datasets or ["swat"]
        args.models = args.models or ["copod_raw", "dcdetector"]
    datasets = D.DATASETS if (not args.datasets or args.datasets == ["all"]) \
        else args.datasets
    model_slugs = SLUGS if (not args.models or args.models == ["all"]) \
        else args.models
    device = torch.device("cuda" if (args.device == "auto"
                                     and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto"
                                else args.device))
    print(f"[run] device={device} datasets={len(datasets)} "
          f"models={len(model_slugs)}", flush=True)
    for ds in datasets:
        for slug in model_slugs:
            spec = SPECS[slug]
            out = _result_dir(spec, ds) / "metrics.json"
            if out.exists() and not args.force:
                print(f"[skip] {slug} {ds}: cached")
                continue
            args._t0 = time.time()
            try:
                run_one(slug, ds, args, device)
            except Exception as exc:  # noqa: BLE001
                print(f"[fail] {slug} {ds}: {type(exc).__name__}: {exc}",
                      flush=True)
                traceback.print_exc()
    summarize()


if __name__ == "__main__":
    main()
