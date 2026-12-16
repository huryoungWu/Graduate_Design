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


class _GLUFFN(nn.Module):
    """GLU 门控前馈网络：GELU(W1x) ⊙ sigmoid(W2x) 再投影回 d_model。"""

    def __init__(self, d_model, dim_ff, dropout):
        super().__init__()
        self.value = nn.Linear(d_model, dim_ff)
        self.gate = nn.Linear(d_model, dim_ff)
        self.proj = nn.Linear(dim_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = F.gelu(self.value(x)) * torch.sigmoid(self.gate(x))
        return self.proj(self.drop(h))


class _VariantEncoderLayer(nn.Module):
    """后归一化变量注意力层；支持 FFN 变体与自适应残差门控。

    ffn: "mlp"（与 nn.TransformerEncoderLayer 一致）| "bottleneck" | "glu"；
    adapt_res: "none" | "scalar"（标量门控）| "channel"（通道门控）|
    "input"（输入条件门控）。ffn_module 非空时直接复用，实现跨层共享 FFN。
    """

    def __init__(self, d_model, nhead, dim_ff, dropout, ffn="mlp",
                 adapt_res="none", ffn_module=None):
        super().__init__()
        self.adapt_res = adapt_res
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout,
                                          batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self.ffn = ffn_module if ffn_module is not None else (
            _GLUFFN(d_model, dim_ff, dropout) if ffn == "glu" else
            nn.Sequential(nn.Linear(d_model, dim_ff), nn.GELU(),
                          nn.Dropout(dropout), nn.Linear(dim_ff, d_model)))
        if adapt_res == "scalar":
            self.gate_attn = nn.Parameter(torch.ones(1))
            self.gate_ffn = nn.Parameter(torch.ones(1))
        elif adapt_res == "channel":
            self.gate_attn = nn.Parameter(torch.ones(d_model))
            self.gate_ffn = nn.Parameter(torch.ones(d_model))
        elif adapt_res == "input":
            hid = max(8, d_model // 4)
            self.gate_net = nn.Sequential(
                nn.Linear(d_model, hid), nn.GELU(),
                nn.Linear(hid, 2 * d_model))
            nn.init.zeros_(self.gate_net[-1].weight)
            nn.init.zeros_(self.gate_net[-1].bias)

    def _gates(self, h):
        if self.adapt_res in ("scalar", "channel"):
            return self.gate_attn, self.gate_ffn
        if self.adapt_res == "input":
            g = 2.0 * torch.sigmoid(
                self.gate_net(h.mean(dim=1, keepdim=True)))
            return g.chunk(2, dim=-1)
        return 1.0, 1.0

    def forward(self, h):
        ga, gf = self._gates(h)
        a = self.attn(h, h, h, need_weights=False)[0]
        h = self.norm1(h + self.drop1(a * ga))
        h = self.norm2(h + self.drop2(self.ffn(h) * gf))
        return h


class _GraphBranch(nn.Module):
    """变量 Token 上的图卷积分支；use_graph=False 为同参数量无图对照。"""

    def __init__(self, d_model, num_layers, dropout, use_graph=True):
        super().__init__()
        self.use_graph = bool(use_graph)
        self.gconvs = nn.ModuleList(
            [nn.Linear(d_model, d_model) for _ in range(num_layers)])
        self.norms = nn.ModuleList(
            [nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.drop = nn.Dropout(dropout)

    def forward(self, h, A):
        for lin, norm in zip(self.gconvs, self.norms):
            msg = lin(h)
            if self.use_graph:
                msg = torch.einsum("ij,bjd->bid", A, msg)
            h = norm(h + self.drop(F.relu(msg)))
        return h


class _CausalDWBlock(nn.Module):
    """深度可分离因果卷积块（左填充），带残差。"""

    def __init__(self, channels, kernel, dilation, dropout):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel,
                              dilation=dilation, groups=channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        y = self.conv(F.pad(x, (self.pad, 0)))
        return x + self.drop(F.gelu(y))


class _CausalTCN(nn.Module):
    """输入端轻量 TCN：逐变量因果膨胀卷积，不混合通道。"""

    def __init__(self, channels, kernel=3, dilations=(1, 2, 4, 8),
                 dropout=0.1):
        super().__init__()
        self.blocks = nn.ModuleList(
            [_CausalDWBlock(channels, kernel, d, dropout)
             for d in dilations])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class _MultiScaleConv(nn.Module):
    """并行多尺度深度可分离卷积，可学习尺度权重 + 残差融合。"""

    def __init__(self, channels, kernels=(3, 5, 7), dropout=0.1):
        super().__init__()
        self.convs = nn.ModuleList(
            [nn.Conv1d(channels, channels, k, padding=k // 2,
                       groups=channels) for k in kernels])
        self.scales = nn.Parameter(torch.full((len(kernels),),
                                              1.0 / len(kernels)))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        y = sum(s * conv(x) for s, conv in zip(self.scales, self.convs))
        return x + self.drop(y)


class _TrendResidualEmbed(nn.Module):
    """趋势-残差分解后分别投影到 d_model 并相加，替代线性输入投影。"""

    def __init__(self, seq_len, d_model, kernel=7):
        super().__init__()
        self.pool = nn.AvgPool1d(kernel, stride=1, padding=kernel // 2,
                                 count_include_pad=False)
        self.trend_proj = nn.Linear(seq_len, d_model)
        self.resid_proj = nn.Linear(seq_len, d_model)

    def forward(self, x):
        xt = x.transpose(1, 2)
        trend = self.pool(xt)
        resid = xt - trend
        return (self.trend_proj(trend.transpose(1, 2))
                + self.resid_proj(resid.transpose(1, 2)))


class _FreqBranch(nn.Module):
    """FFT 幅度谱分支：前 k 个频率分量投影为变量 Token 的加性特征。"""

    def __init__(self, seq_len, d_model, k=16):
        super().__init__()
        self.k = min(int(k), seq_len // 2 + 1)
        self.proj = nn.Linear(self.k, d_model)

    def forward(self, x):
        spec = torch.fft.rfft(x.transpose(1, 2), dim=-1)
        mag = spec.abs()[..., :self.k] / x.size(1)
        return self.proj(mag)


class ITransformerVariant(nn.Module):
    """以 itransformer_s 为基线的精度/效率改进变体。

    精度模块：
    - revin：按窗口做实例标准化（RevIN），输出时反标准化；
    - residual：在预测头后加窗口最后一步，等价于预测增量；
    - conv_kernel：输入前做逐变量深度可分离时间卷积；
    - stats_dim：把窗口 mean/std/min/max/last 投影后加到变量 token；
    - head_hidden：用两层 MLP 预测头替代线性头。
    效率模块：
    - num_layers / share_layers：减少独立层或共享一层重复执行；
    - d_model/nhead/dim_ff/input_rank：宽度、FFN 与输入投影剪枝。
    改进方案模块（以 s_revin_res 为基线）：
    - gnn_layers/gnn_use_graph/A_norm：与注意力并行的图卷积分支（4.1）；
    - tcn_dilations/tcn_kernel：输入端逐变量因果 TCN（4.2）；
    - ffn/share_ffn：bottleneck / GLU / 跨层共享 FFN（4.3）；
    - adapt_res：Encoder 残差门控 scalar/channel/input（4.4）；
    - ms_kernels / decomp_kernel / fft_k：多尺度、趋势-残差与频域分支（4.5）。
    """

    def __init__(self, n_channels, seq_len, pred_len=1,
                 d_model=64, nhead=4, num_layers=2, dim_ff=128,
                 dropout=0.1, share_layers=False, input_rank=None,
                 revin=False, residual=False, conv_kernel=0,
                 stats_dim=0, head_hidden=0, use_var_emb=True,
                 gnn_layers=0, gnn_use_graph=True, gnn_only=False,
                 A_norm=None,
                 tcn_dilations=None, tcn_kernel=3,
                 ffn="mlp", share_ffn=False, adapt_res="none",
                 ms_kernels=None, decomp_kernel=0, fft_k=0):
        super().__init__()
        self.pred_len = pred_len
        self.n_channels = n_channels
        self.num_layers = int(num_layers)
        self.share_layers = bool(share_layers)
        self.revin = bool(revin)
        self.residual = bool(residual)
        if decomp_kernel:
            self.input_proj = _TrendResidualEmbed(
                seq_len, d_model, int(decomp_kernel))
        elif input_rank:
            self.input_proj = nn.Sequential(
                nn.Linear(seq_len, int(input_rank)), nn.GELU(),
                nn.Linear(int(input_rank), d_model))
        else:
            self.input_proj = nn.Linear(seq_len, d_model)
        self.conv = (nn.Conv1d(n_channels, n_channels, int(conv_kernel),
                               padding=int(conv_kernel) // 2,
                               groups=n_channels)
                     if conv_kernel else None)
        self.stats_proj = (nn.Linear(5, d_model) if stats_dim else None)
        self.var_emb = (nn.Parameter(torch.randn(1, n_channels, d_model) * 0.02)
                        if use_var_emb else None)
        self.gnn_only = bool(gnn_only)
        custom_layer = (ffn != "mlp") or (adapt_res != "none") or share_ffn
        if gnn_only:
            self.layers = nn.ModuleList()
        elif custom_layer:
            shared_ffn = None
            if share_ffn:
                shared_ffn = nn.Sequential(
                    nn.Linear(d_model, dim_ff), nn.GELU(),
                    nn.Dropout(dropout), nn.Linear(dim_ff, d_model))
            n_blocks = 1 if self.share_layers else self.num_layers
            self.layers = nn.ModuleList([
                _VariantEncoderLayer(d_model, nhead, dim_ff, dropout,
                                     ffn=ffn, adapt_res=adapt_res,
                                     ffn_module=shared_ffn)
                for _ in range(n_blocks)])
        elif self.share_layers:
            self.layers = nn.ModuleList([nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
                dropout=dropout, batch_first=True, activation="gelu")])
        else:
            self.layers = nn.ModuleList([
                nn.TransformerEncoderLayer(
                    d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
                    dropout=dropout, batch_first=True, activation="gelu")
                for _ in range(self.num_layers)])
        self.norm = nn.LayerNorm(d_model)
        if head_hidden:
            self.head = nn.Sequential(
                nn.Linear(d_model, int(head_hidden)), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(int(head_hidden), pred_len))
        else:
            self.head = nn.Linear(d_model, pred_len)
        # ---- 改进方案模块（4.1–4.5） ----
        self.gnn = (_GraphBranch(d_model, int(gnn_layers), dropout,
                                 use_graph=gnn_use_graph)
                    if gnn_layers else None)
        if gnn_layers:
            self.gnn_alpha = nn.Parameter(torch.ones(1))
            self.gnn_norm = nn.LayerNorm(d_model)
            self.register_buffer(
                "A_norm",
                A_norm.float() if A_norm is not None else torch.eye(n_channels))
        self.tcn = (_CausalTCN(n_channels, int(tcn_kernel),
                               tuple(tcn_dilations), dropout)
                    if tcn_dilations else None)
        self.msconv = (_MultiScaleConv(n_channels, tuple(ms_kernels), dropout)
                       if ms_kernels else None)
        self.freq = _FreqBranch(seq_len, d_model, fft_k) if fft_k else None

    def forward(self, x):
        base = x
        mu = sd = None
        if self.revin:
            mu = x.mean(dim=1, keepdim=True)
            sd = x.std(dim=1, keepdim=True, unbiased=False) + 1e-5
            x = (x - mu) / sd
            base = x
        if self.tcn is not None:
            x = self.tcn(x.transpose(1, 2)).transpose(1, 2)
        if self.conv is not None:
            x = self.conv(x.transpose(1, 2)).transpose(1, 2)
        if self.msconv is not None:
            x = self.msconv(x.transpose(1, 2)).transpose(1, 2)
        h = self.input_proj(x.transpose(1, 2))
        if self.freq is not None:
            h = h + self.freq(x)
        if self.stats_proj is not None:
            st = torch.stack([base.mean(dim=1),
                              base.std(dim=1, unbiased=False),
                              base.amin(dim=1), base.amax(dim=1),
                              base[:, -1]], dim=-1)
            h = h + self.stats_proj(st)
        if self.var_emb is not None:
            h = h + self.var_emb[:, :x.size(2), :]
        h_g = self.gnn(h, self.A_norm) if self.gnn is not None else None
        if self.share_layers and len(self.layers):
            for _ in range(self.num_layers):
                h = self.layers[0](h)
        else:
            for layer in self.layers:
                h = layer(h)
        if h_g is not None:
            h = h + self.gnn_alpha * self.gnn_norm(h_g)
        out = self.head(self.norm(h)).transpose(1, 2)
        if self.residual:
            out = out + base[:, -1:, :]
        if self.revin:
            out = out * sd + mu
        return out


_S = dict(d_model=64, nhead=4, num_layers=2, dim_ff=128)


def _cfg(**kw):
    d = dict(_S)
    d.update(kw)
    return d


ITRANSFORMER_VARIANTS = {
    "itransformer_s": _cfg(),
    # 精度模块
    "itransformer_s_revin": _cfg(revin=True),
    "itransformer_s_res": _cfg(residual=True),
    "itransformer_s_revin_res": _cfg(revin=True, residual=True),
    "itransformer_s_conv": _cfg(conv_kernel=3),
    "itransformer_s_stats": _cfg(stats_dim=5),
    "itransformer_s_mlphead": _cfg(head_hidden=64),
    "itransformer_s_enhanced": _cfg(revin=True, residual=True, conv_kernel=3),
    # 剪枝 / 实时性
    "itransformer_s_1l": _cfg(num_layers=1),
    "itransformer_s_ff64": _cfg(dim_ff=64),
    "itransformer_s_shared2": _cfg(num_layers=2, share_layers=True),
    "itransformer_s_xs": dict(d_model=32, nhead=4, num_layers=2, dim_ff=64),
    "itransformer_s_lowrank": _cfg(dim_ff=64, input_rank=8),
}

# 改进方案 4.1–4.5：以 itransformer_s_revin_res 为新基线的单模块实验。
# 训练/数据/评估协议与旧变体完全一致（SWaT, L=60, H=1, seed=42, 10 epochs）。
_V2 = _cfg(revin=True, residual=True)

ITRANSFORMER_VARIANTS.update({
    # 4.1 GNN：注意力 + 图传播并行融合；control 为同参数量无图分支
    "itransformer_s_revin_res_gnn": dict(_V2, gnn_layers=2, gnn_topk=3),
    "itransformer_s_revin_res_gnn_control": dict(
        _V2, gnn_layers=2, gnn_topk=3, gnn_use_graph=False),
    "itransformer_s_revin_res_gnn_only": dict(
        _V2, gnn_layers=2, gnn_topk=3, gnn_only=True),
    # 4.2 TCN：输入端逐变量因果膨胀卷积
    "itransformer_s_revin_res_tcn": dict(_V2, tcn_dilations=(1, 2, 4, 8)),
    # 4.3 轻量化 FFN
    "itransformer_s_revin_res_ffn_bottleneck": dict(
        _V2, ffn="bottleneck", dim_ff=32),
    "itransformer_s_revin_res_ffn_glu": dict(_V2, ffn="glu", dim_ff=64),
    "itransformer_s_revin_res_ffn_shared": dict(_V2, share_ffn=True),
    # 4.4 自适应残差
    "itransformer_s_revin_res_ar_scalar": dict(_V2, adapt_res="scalar"),
    "itransformer_s_revin_res_ar_channel": dict(_V2, adapt_res="channel"),
    "itransformer_s_revin_res_ar_input": dict(_V2, adapt_res="input"),
    # 4.5 多尺度 / 频域
    "itransformer_s_revin_res_msconv": dict(_V2, ms_kernels=(3, 5, 7)),
    "itransformer_s_revin_res_decomp": dict(_V2, decomp_kernel=7),
    "itransformer_s_revin_res_fft": dict(_V2, fft_k=16),
    # Exp-6 组合：方案建议的 TCN + GNN + 轻量化 FFN
    "itransformer_s_revin_res_combo": dict(
        _V2, tcn_dilations=(1, 2, 4, 8), gnn_layers=2, gnn_topk=3,
        ffn="bottleneck", dim_ff=32),
    # Exp-6 组合：单模块 MAE 最优三项（多尺度 + 频域 + 输入条件门控）
    "itransformer_s_revin_res_combo_acc": dict(
        _V2, ms_kernels=(3, 5, 7), fft_k=16, adapt_res="input"),
})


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
    "tcn", "moderntcn", "micn", "lstm", "transformer", "itransformer",
    "timesnet", "seq2seq_lstm", "rnn", "graph_wavenet",
    *ITRANSFORMER_VARIANTS.keys(),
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
    if name in ITRANSFORMER_VARIANTS:
        kw = dict(ITRANSFORMER_VARIANTS[name])
        topk = int(kw.pop("gnn_topk", 3))
        if kw.get("gnn_layers"):
            if train_X is None:
                raise ValueError(f"{name} 需要训练段构造相关系数图")
            kw["A_norm"] = build_corr_adj(train_X, topk)
        return ITransformerVariant(n_channels, seq_len, pred_len, **kw)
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


class WindowDS(Dataset):
    def __init__(self, X, seq_len, pred_len):
        self.X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        self.L = int(seq_len)
        self.H = int(pred_len)
        self.n = max(0, len(self.X) - self.L - self.H + 1)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return self.X[i:i + self.L], self.X[i + self.L:i + self.L + self.H]


def _seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model(name, Xtr, cfg: TrainConfig, device):
    _seed_all(cfg.seed)
    model = build_model(name, Xtr.shape[1], cfg.seq_len, cfg.pred_len,
                        train_X=Xtr).to(device)
    ds = WindowDS(Xtr, cfg.seq_len, cfg.pred_len)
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
                    device, batch=4096):
    """返回 [N,H,C] 预测与 [N,H,C] 干净目标（物理/标准化空间由调用方决定）。"""
    span = int(seq_len) + int(pred_len)
    n = max(0, len(X_input) - span + 1)
    if n <= 0:
        return (np.zeros((0, pred_len, X_input.shape[1]), np.float32),
                np.zeros((0, pred_len, X_target.shape[1]), np.float32))
    v_in = np.lib.stride_tricks.sliding_window_view(X_input, span, axis=0)
    v_tg = np.lib.stride_tricks.sliding_window_view(X_target, span, axis=0)
    preds, trues = [], []
    for s in range(0, n, batch):
        xw = v_in[s:s + batch, :, :seq_len].transpose(0, 2, 1)
        yw = v_tg[s:s + batch, :, seq_len:].transpose(0, 2, 1)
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
