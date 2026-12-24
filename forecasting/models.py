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


# ----------------------------------------------------------------------
# 三篇 iTransformer 改进论文复现变体
# 对应仓库根目录 `iTransformer_三篇论文模型复现方案.md`：
#   itransformer_ffc  : iTransformer-FFC（Electronics 2025, 14(12), 2378）
#   sst_itransformer  : SST-iTransformer（arXiv:2509.04362）
#   mm_itransformer   : MM-iTransformer（Applied Sciences 2025, 15(3), 1241）
# 论文未公开的超参数全部作为配置项（工程复现选择），不冒充论文默认值。
# ----------------------------------------------------------------------
def _conv1d_out_len(length, kernel, stride=2, padding=None):
    if padding is None:
        padding = kernel // 2
    return (length + 2 * padding - kernel) // stride + 1


class _FFCBlock(nn.Module):
    """Fast Fourier Convolution（方案 3.4 节）。

    mixing 模式：沿通道轴按 alpha_in 拆 local/global 两支；local 为
    Conv1d -> Norm -> GELU，global 为 rFFT(时间轴) -> 可学习复数谱滤波 ->
    irFFT；两支经 1x1 Conv 双向跨路径融合后拼接回原通道数（残差相加）。
    alpha_in=0 / 1 分别退化为纯 local / 纯 global 分支。
    independent 模式：不跨通道混合，local 为逐通道深度卷积，global 为逐通道
    复数谱滤波，二者相加（用于 channel-independent 消融 FFC-6）。
    """

    def __init__(self, channels, seq_len, alpha_in=0.5, kernel=3,
                 dropout=0.1, channel_independent=False):
        super().__init__()
        self.channels = int(channels)
        self.alpha_in = float(alpha_in)
        self.channel_independent = bool(channel_independent)
        self.drop = nn.Dropout(dropout)
        freqs = seq_len // 2 + 1
        if self.channel_independent:
            self.local_conv = nn.Conv1d(channels, channels, kernel,
                                        padding=kernel // 2, groups=channels)
            self.local_norm = nn.GroupNorm(1, channels)
            self.spec_real = nn.Parameter(torch.ones(channels, freqs))
            self.spec_imag = nn.Parameter(torch.zeros(channels, freqs))
            return
        cg = min(channels, max(0, int(channels * self.alpha_in + 0.5)))
        self.c_global = cg
        self.c_local = channels - cg
        if self.c_local:
            self.local_conv = nn.Conv1d(self.c_local, self.c_local, kernel,
                                        padding=kernel // 2)
            self.local_norm = nn.GroupNorm(1, self.c_local)
        if self.c_global:
            self.spec_real = nn.Parameter(torch.ones(self.c_global, freqs))
            self.spec_imag = nn.Parameter(torch.zeros(self.c_global, freqs))
        if self.c_local and self.c_global:
            self.g2l = nn.Conv1d(self.c_global, self.c_local, 1)
            self.l2g = nn.Conv1d(self.c_local, self.c_global, 1)

    def _spectral(self, xg):
        spec = torch.fft.rfft(xg, dim=-1)
        w = torch.complex(self.spec_real, self.spec_imag)
        spec = spec * w.unsqueeze(0)
        return torch.fft.irfft(spec, n=xg.size(-1), dim=-1)

    def forward(self, x):  # x: [B, C, L]
        if self.channel_independent:
            yl = F.gelu(self.local_norm(self.local_conv(x)))
            spec = torch.fft.rfft(x, dim=-1)
            w = torch.complex(self.spec_real, self.spec_imag)
            yg = torch.fft.irfft(spec * w.unsqueeze(0), n=x.size(-1), dim=-1)
            return x + self.drop(F.gelu(yl + yg))
        yl = yg = None
        if self.c_local:
            xl = x[:, :self.c_local]
            yl = F.gelu(self.local_norm(self.local_conv(xl)))
        if self.c_global:
            xg = x[:, self.c_local:]
            yg = self._spectral(xg)
        if yl is not None and yg is not None:
            out = torch.cat([yl + self.g2l(yg), yg + self.l2g(yl)], dim=1)
        elif yl is not None:
            out = yl
        else:
            out = yg
        return x + self.drop(F.gelu(out))


class _FourierUnit(nn.Module):
    """FU：沿 Token 轴 rFFT -> 可学习复数谱滤波 -> irFFT。"""

    def __init__(self, n_tokens, channels):
        super().__init__()
        freqs = n_tokens // 2 + 1
        self.w_real = nn.Parameter(torch.ones(freqs, channels))
        self.w_imag = nn.Parameter(torch.zeros(freqs, channels))

    def forward(self, v):  # [B, N, D]
        spec = torch.fft.rfft(v, dim=1)
        w = torch.complex(self.w_real, self.w_imag)
        return torch.fft.irfft(spec * w.unsqueeze(0), n=v.size(1), dim=1)


class _LocalFourierUnit(nn.Module):
    """LFU：沿 Token 轴的局部深度卷积 + 低频段可学习谱滤波。"""

    def __init__(self, n_tokens, channels, kernel=3, freq_ratio=0.25,
                 dropout=0.1):
        super().__init__()
        self.dw = nn.Conv1d(channels, channels, kernel,
                            padding=kernel // 2, groups=channels)
        freqs = n_tokens // 2 + 1
        self.k = max(1, int(freqs * freq_ratio))
        self.w_real = nn.Parameter(torch.ones(self.k, channels))
        self.w_imag = nn.Parameter(torch.zeros(self.k, channels))
        self.drop = nn.Dropout(dropout)

    def forward(self, v):  # [B, N, D]
        n = v.size(1)
        local = F.gelu(self.dw(v.transpose(1, 2)).transpose(1, 2))
        spec = torch.fft.rfft(v, dim=1)
        k = min(self.k, spec.size(1))
        w = torch.complex(self.w_real[:k], self.w_imag[:k])
        low = torch.zeros_like(spec)
        low[:, :k] = spec[:, :k] * w.unsqueeze(0)
        glob = torch.fft.irfft(low, n=n, dim=1)
        return v + self.drop(local + glob)


class _SpectralTransformerBlock(nn.Module):
    """Spectral Transformer：1x1 通道压缩 -> FU -> LFU -> 1x1 恢复 -> 残差。"""

    def __init__(self, d_model, n_tokens, dropout=0.1):
        super().__init__()
        dc = max(8, d_model // 2)
        self.compress = nn.Linear(d_model, dc)
        self.fu = _FourierUnit(n_tokens, dc)
        self.lfu = _LocalFourierUnit(n_tokens, dc)
        self.restore = nn.Linear(dc, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, h):
        v = self.fu(self.compress(h))
        v = self.lfu(v)
        return self.norm(h + self.drop(self.restore(v)))


class _FactorizedSelfAttention(nn.Module):
    """Factorized Attention：沿 Token 轴低秩分解的自注意力（工程近似）。

    与标准 MHA 不同：K/V 沿 Token 轴经可学习线性投影到 rank 维，复杂度由
    O(C^2) 降为 O(C*rank)。方案文档 3.5 节指出论文未给出精确公式，因此这里
    明确标为工程近似（Linformer 式低秩因子化）。
    """

    def __init__(self, d_model, nhead, n_tokens, rank=8, dropout=0.1):
        super().__init__()
        self.nhead = int(nhead)
        self.head_dim = d_model // self.nhead
        self.rank = max(1, min(int(rank), n_tokens))
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.k_reduce = nn.Linear(n_tokens, self.rank)
        self.v_reduce = nn.Linear(n_tokens, self.rank)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, h):
        B, N, D = h.shape
        q = self.q_proj(h).view(B, N, self.nhead, self.head_dim).transpose(1, 2)
        k = self.k_reduce(self.k_proj(h).transpose(1, 2)).transpose(1, 2)
        v = self.v_reduce(self.v_proj(h).transpose(1, 2)).transpose(1, 2)
        k = k.reshape(B, self.rank, self.nhead, self.head_dim).transpose(1, 2)
        v = v.reshape(B, self.rank, self.nhead, self.head_dim).transpose(1, 2)
        attn = torch.softmax(
            q @ k.transpose(-2, -1) / math.sqrt(self.head_dim), dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, N, D)
        return self.drop(self.out_proj(out))


class _InceptionConv1d(nn.Module):
    """Inception 风格多尺度卷积：并行深度可分离 Conv1d(k=3/5/7) + 1x1 投影。"""

    def __init__(self, d_model, kernels=(3, 5, 7), dropout=0.1):
        super().__init__()
        kernels = tuple(int(k) for k in kernels)
        self.convs = nn.ModuleList([
            nn.Conv1d(d_model, d_model, k, padding=k // 2, groups=d_model)
            for k in kernels])
        self.proj = nn.Conv1d(d_model, d_model, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, h):  # [B, N, D]
        x = h.transpose(1, 2)
        y = sum(c(x) for c in self.convs) / len(self.convs)
        y = self.proj(F.gelu(y))
        return self.drop(y).transpose(1, 2)


class _TimesBlock(nn.Module):
    """TimesBlock = Factorized Attention + Inception 多尺度卷积（+FFN）。

    channel_mode="independent" 时不跨变量交互，只保留逐 Token 共享 FFN；
    use_factorized=False 时用标准多头注意力替代 Factorized Attention（FFC-3）。
    """

    def __init__(self, d_model, nhead, dim_ff, dropout, n_tokens,
                 rank=8, kernels=(3, 5, 7), channel_mode="mixing",
                 use_factorized=True):
        super().__init__()
        self.mixing = channel_mode != "independent"
        self.use_factorized = bool(use_factorized)
        if self.mixing:
            if self.use_factorized:
                self.attn = _FactorizedSelfAttention(
                    d_model, nhead, n_tokens, rank, dropout)
            else:
                self.attn = nn.MultiheadAttention(
                    d_model, nhead, dropout=dropout, batch_first=True)
            self.inception = _InceptionConv1d(d_model, kernels, dropout)
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_ff), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, h):
        if self.mixing:
            x1 = self.norm1(h)
            if self.use_factorized:
                a = self.attn(x1)
            else:
                a = self.attn(x1, x1, x1, need_weights=False)[0]
            h = h + self.drop(a)
            h = h + self.drop(self.inception(self.norm2(h)))
        h = h + self.drop(self.ffn(self.norm3(h)))
        return h


class _TemporalDistill(nn.Module):
    """Distillation：stride=2 卷积压缩时间长度（每次约减半）。

    采用残差形式：对输入按步长 2 下采样并对齐到输出长度（包含最后一步），
    避免纯 stride 卷积在 H=1 预测时丢失末步信息。输出长度 = ceil(L/2)。
    """

    def __init__(self, channels, kernel=3, dropout=0.1):
        super().__init__()
        self.kernel = int(kernel)
        self.conv = nn.Conv1d(channels, channels, kernel, stride=2,
                              padding=kernel // 2)
        self.norm = nn.GroupNorm(1, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):  # [B, C, L]
        y = self.drop(F.gelu(self.norm(self.conv(x))))
        L = x.size(-1)
        L_out = y.size(-1)
        start = max(0, L - 1 - 2 * (L_out - 1))
        skip = x[:, :, start::2][:, :, :L_out]
        if skip.size(-1) < L_out:
            skip = F.pad(skip, (0, L_out - skip.size(-1)))
        return y + skip


class _FFCInputEncoder(nn.Module):
    """逐变量 FFC 时间特征提取器（iTransformer-FFC 输入映射）。

    工程适配：FFC 论文中 C 是特征通道；工业数据里原始 C 是传感器/变量轴，
    直接对变量轴做通道拆分/跨分支融合会破坏 iTransformer 的变量 Token 语义。
    因此先对每个变量独立（权重共享）用 Conv1d(1->feat_ch) 提升为特征通道，
    再在特征通道上做 FFC（local Conv1d + global FFT 沿时间轴，双向融合），
    可选 Distillation 压缩时间长度，最后 1x1 投影 + 展平为 d_model Token。
    """

    def __init__(self, seq_len, d_model, feat_ch=16, out_ch=4, alpha_in=0.5,
                 kernel=3, dropout=0.1, distill_stages=0):
        super().__init__()
        self.feat_ch = int(feat_ch)
        self.out_ch = int(out_ch)
        self.lift = nn.Conv1d(1, self.feat_ch, 1)
        self.ffc = _FFCBlock(self.feat_ch, seq_len, alpha_in=alpha_in,
                             kernel=kernel, dropout=dropout)
        self.distill = None
        L_eff = seq_len
        if distill_stages:
            self.distill = nn.ModuleList([
                _TemporalDistill(self.feat_ch, kernel, dropout)
                for _ in range(int(distill_stages))])
            for _ in range(int(distill_stages)):
                L_eff = _conv1d_out_len(L_eff, kernel, stride=2)
        self.L_eff = L_eff
        self.collapse = nn.Conv1d(self.feat_ch, self.out_ch, 1)
        self.proj = nn.Linear(self.out_ch * L_eff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):  # x: [B, L, C] -> [B, C, d_model]
        B, L, C = x.shape
        v = x.transpose(1, 2).reshape(B * C, 1, L)
        # 分块处理逐变量序列：推理 batch=4096、C=98 时 B*C 条序列的
        # conv/FFT 中间激活会超过 12GB 显存，分块后显存恒定。
        n = v.size(0)
        chunk = 8192
        outs = []
        for s in range(0, n, chunk):
            h = self.lift(v[s:s + chunk])
            h = self.ffc(h)
            if self.distill is not None:
                for layer in self.distill:
                    h = layer(h)
            h = self.collapse(h)              # [b, out_ch, L_eff]
            outs.append(self.drop(self.proj(h.reshape(h.size(0), -1))))
        return torch.cat(outs, dim=0).view(B, C, -1)


class _MaskedHorizonDecoder(nn.Module):
    """label-length-aware masked decoder（不读取未来真值）。

    H 个可学习 horizon query 经因果 mask 自注意力（第 h 步只看 <= h 步），
    再 cross-attend 到编码器变量 Token；最后与每个变量 Token 融合输出
    [B, H, C]。H=1 时等价于逐变量线性预测头。
    """

    def __init__(self, d_model, nhead, pred_len, dim_ff, dropout=0.1):
        super().__init__()
        self.pred_len = int(pred_len)
        self.horizon_emb = nn.Parameter(
            torch.randn(1, self.pred_len, d_model) * 0.02)
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_ff), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model))
        self.out = nn.Linear(d_model, 1)
        self.drop = nn.Dropout(dropout)
        mask = torch.triu(torch.ones(self.pred_len, self.pred_len),
                          diagonal=1).bool()
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, h):  # h: [B, C, D] -> [B, H, C]
        B, C, _ = h.shape
        q = self.horizon_emb.expand(B, -1, -1)
        a = self.self_attn(q, q, q, attn_mask=self.causal_mask,
                           need_weights=False)[0]
        q = self.norm1(q + self.drop(a))
        q = self.norm3(q + self.drop(
            self.cross_attn(q, h, h, need_weights=False)[0]))
        q = self.norm2(q + self.drop(self.ffn(q)))
        out = self.out(h.unsqueeze(2) + q.unsqueeze(1)).squeeze(-1)
        return out.transpose(1, 2)


class ITransformerFFC(nn.Module):
    """iTransformer-FFC（Electronics 2025）复现。

    数据流：x[B,L,C] -> FFC（Local Conv + Global FFT，双向融合）
    -> Distillation（时间长度压缩，FFC-5 可关）-> Inverted Embedding
    -> Spectral Transformer（1x1 压缩 -> FU -> LFU -> 1x1 恢复 + 残差）
    -> TimesBlock × N（Factorized Attention + Inception 多尺度卷积）
    -> Masked Decoder -> [B,H,C]。

    工程适配说明（对应方案 3.3 节标注的复现选择）：
    - 原论文是时序编码器-解码器；本仓库统一接口为 [B,L,C]->[B,H,C]，
      Distillation 作用在 FFC 后的时间长度上（变量 Token 数 C 固定，
      不能压缩），随后再倒置嵌入；
    - TimesBlock 作用在变量 Token 序列上，Inception 多尺度卷积沿 Token 轴；
    - channel_mode 支持 mixing / independent；消融开关包括 use_ffc、
      use_factorized、inception_kernels 单尺度、distill_stages=0、use_spectral。
    """

    def __init__(self, n_channels, seq_len, pred_len=1, d_model=64, nhead=4,
                 num_layers=2, dim_ff=128, dropout=0.1, alpha_in=0.5,
                 ffc_kernel=3, ffc_feat_ch=16, ffc_out_ch=4,
                 distill_stages=1, factorized_rank=8,
                 inception_kernels=(3, 5, 7), channel_mode="mixing",
                 use_ffc=True, use_spectral=True, use_timesblock=True,
                 use_factorized=True, use_var_emb=True,
                 revin=False, residual=False):
        super().__init__()
        self.pred_len = pred_len
        self.n_channels = n_channels
        self.channel_mode = channel_mode
        self.revin = bool(revin)
        self.residual = bool(residual)
        self.use_ffc = bool(use_ffc)
        if self.use_ffc:
            self.ffc_encoder = _FFCInputEncoder(
                seq_len, d_model, feat_ch=ffc_feat_ch, out_ch=ffc_out_ch,
                alpha_in=alpha_in, kernel=ffc_kernel, dropout=dropout,
                distill_stages=distill_stages)
            L_eff = self.ffc_encoder.L_eff
        else:
            self.ffc_encoder = None
            self.distill_stages = int(distill_stages)
            self.distill = (nn.ModuleList([
                _TemporalDistill(n_channels, ffc_kernel, dropout)
                for _ in range(self.distill_stages)])
                if self.distill_stages else None)
            L_eff = seq_len
            for _ in range(self.distill_stages):
                L_eff = _conv1d_out_len(L_eff, ffc_kernel, stride=2)
        self.eff_seq_len = L_eff
        if not self.use_ffc:
            self.input_proj = nn.Linear(L_eff, d_model)
        else:
            self.input_proj = None
        self.var_emb = (nn.Parameter(torch.randn(1, n_channels, d_model) * 0.02)
                        if use_var_emb else None)
        self.spectral = (_SpectralTransformerBlock(d_model, n_channels, dropout)
                         if (use_spectral and channel_mode != "independent")
                         else None)
        self.blocks = (nn.ModuleList([
            _TimesBlock(d_model, nhead, dim_ff, dropout, n_channels,
                        rank=factorized_rank, kernels=inception_kernels,
                        channel_mode=channel_mode,
                        use_factorized=use_factorized)
            for _ in range(num_layers)]) if use_timesblock else nn.ModuleList())
        self.norm = nn.LayerNorm(d_model)
        self.decoder = _MaskedHorizonDecoder(d_model, nhead, pred_len,
                                             dim_ff, dropout)

    def forward(self, x):
        if self.revin:
            mu = x.mean(dim=1, keepdim=True)
            sd = x.std(dim=1, keepdim=True, unbiased=False) + 1e-5
            x = (x - mu) / sd
        else:
            mu = sd = None
        base = x
        if self.ffc_encoder is not None:
            h = self.ffc_encoder(x)  # [B, C, D]
        else:
            xt = x.transpose(1, 2)  # [B, C, L]
            if self.distill is not None:
                for layer in self.distill:
                    xt = layer(xt)
            h = self.input_proj(xt)  # [B, C, D]
        if self.var_emb is not None:
            h = h + self.var_emb[:, :x.size(2), :]
        if self.spectral is not None:
            h = self.spectral(h)
        for block in self.blocks:
            h = block(h)
        out = self.decoder(self.norm(h))  # [B, H, C]
        if self.residual:
            out = out + base[:, -1:, :]
        if self.revin:
            out = out * sd + mu
        return out


class _PatchSeriesAttention(nn.Module):
    """Series Attention：时间轴切 patch，patch 序列上做自注意力。"""

    def __init__(self, seq_len, patch_len, stride, d_model, nhead=2,
                 num_layers=1, dropout=0.1, pool="mean"):
        super().__init__()
        patch_len = min(int(patch_len), seq_len)
        stride = max(1, int(stride))
        self.patch_len = patch_len
        self.stride = stride
        self.n_patches = max(1, (seq_len - patch_len) // stride + 1)
        self.pool = pool
        self.embed = nn.Linear(patch_len, d_model)
        self.pos_emb = nn.Parameter(
            torch.randn(1, self.n_patches, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=2 * d_model,
            dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False)

    def forward(self, x, return_hidden=False):  # x [B,L,C] -> [B,C,out]
        B, L, C = x.shape
        xt = x.transpose(1, 2)  # [B, C, L]
        if L < self.patch_len:
            xt = F.pad(xt, (0, self.patch_len - L))
        patches = xt.unfold(-1, self.patch_len, self.stride)
        n = patches.size(2)
        h = self.embed(patches) + self.pos_emb[:, :n, :]
        h = h.reshape(B * C, n, -1)
        # 分块过 TransformerEncoder，避免推理 batch=4096 时 B*C 条序列一次性
        # 进入 CUDA fast-path kernel 触发 invalid configuration argument。
        chunk = 4096
        if h.size(0) > chunk:
            outs = [self.encoder(h[s:s + chunk])
                    for s in range(0, h.size(0), chunk)]
            h = torch.cat(outs, dim=0)
        else:
            h = self.encoder(h)
        h = h.reshape(B, C, n, -1)
        if self.pool == "flatten":
            v = h.reshape(B, C, -1)
        else:
            v = h.mean(dim=2)
        if return_hidden:
            return v, h
        return v


def build_pcz_assign(train_X, k=4, seed=42):
    """PCZ 分区思想的工业迁移：训练段变量统计特征 K-means 聚类。

    仅使用训练段（无泄漏）；特征为每通道 mean/std/10%-50%-90% 分位数/
    平均绝对差分，标准化后做确定性 k-means++。返回长度 C 的簇标号 int64。
    """
    X = np.asarray(train_X, dtype=np.float64)
    n, c = X.shape
    if n > 20000:
        idx = np.linspace(0, n - 1, 20000).astype(np.int64)
        Xs = X[idx]
    else:
        Xs = X
    q = np.quantile(Xs, [0.1, 0.5, 0.9], axis=0)
    feats = np.stack([
        Xs.mean(0), Xs.std(0), q[0], q[1], q[2],
        np.abs(np.diff(Xs, axis=0)).mean(0),
    ], axis=1)  # [C, 6]
    mu = feats.mean(0, keepdims=True)
    sd = feats.std(0, keepdims=True)
    feats = (feats - mu) / np.where(sd > 1e-12, sd, 1.0)
    k = max(1, min(int(k), c))
    k = min(k, len(np.unique(np.round(feats, 8), axis=0)))
    if k <= 1:
        return np.zeros(c, dtype=np.int64)
    rng = np.random.RandomState(seed)
    centers = [feats[rng.randint(c)]]
    for _ in range(1, k):
        d2 = np.min(
            ((feats[:, None, :] - np.asarray(centers)[None]) ** 2).sum(-1),
            axis=1)
        total = float(d2.sum())
        if total <= 0:
            break
        centers.append(feats[rng.choice(c, p=d2 / total)])
    centers = np.asarray(centers)
    labels = np.zeros(c, dtype=np.int64)
    for _ in range(50):
        d = ((feats[:, None, :] - centers[None]) ** 2).sum(-1)
        labels = d.argmin(1)
        for j in range(len(centers)):
            if not np.any(labels == j):
                labels[int(d.min(1).argmax())] = j
        new_centers = np.asarray([
            feats[labels == j].mean(0) if np.any(labels == j) else centers[j]
            for j in range(len(centers))])
        if np.allclose(new_centers, centers):
            break
        centers = new_centers
    uniq = np.unique(labels)
    remap = {int(v): i for i, v in enumerate(uniq)}
    return np.asarray([remap[int(v)] for v in labels], dtype=np.int64)


class _PCZBranch(nn.Module):
    """PCZ Token 分支：同簇变量 Token 求均值形成簇 Token 再广播回各变量。"""

    def __init__(self, d_model, n_channels, pcz_assign, dropout=0.1):
        super().__init__()
        assign = torch.as_tensor(pcz_assign, dtype=torch.long)
        k = int(assign.max().item()) + 1 if assign.numel() else 1
        self.register_buffer("assign", assign)
        P = torch.zeros(k, n_channels)
        P[assign, torch.arange(n_channels)] = 1.0
        P = P / P.sum(dim=1, keepdim=True).clamp(min=1.0)
        self.register_buffer("pcz_pool", P)  # [K, C]
        self.proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.gate = nn.Parameter(torch.zeros(1))
        self.drop = nn.Dropout(dropout)

    def forward(self, h):  # [B, C, D]
        cluster = torch.einsum("kc,bcd->bkd", self.pcz_pool, h)
        cluster = self.norm(F.gelu(self.proj(cluster)))
        ctx = cluster[:, self.assign, :]
        return h + self.gate * self.drop(ctx)


class SSTITransformer(nn.Module):
    """SST-iTransformer（arXiv:2509.04362）复现/工业迁移。

    - Series Attention：时间轴 patch 化后做 patch 级自注意力；
    - Channel Attention：inverted 变量 Token 跨变量注意力（iTransformer）；
    - 自监督 Masked Reconstruction：训练期随机遮蔽 20% patch 隐状态并由
      patch 重建头还原被遮蔽 patch 的原始值（潜空间 MAE 式掩码重建，
      避免额外一次编码器前向），重建损失通过 training_loss 与预测 MSE
      联合优化（两阶段预训练会改变统一训练协议，故采用联合辅助损失，
      属复现选择）；
    - PCZ：用训练段变量统计特征做 K-means 分区（无停车空间字段时的工程迁移），
      簇内变量 Token 平均形成簇 Token 并广播回同簇变量。
    未披露参数均为配置项（patch_len/patch_stride/mask_ratio/recon_weight/pcz_k）。
    """

    def __init__(self, n_channels, seq_len, pred_len=1, d_model=64, nhead=4,
                 num_layers=2, dim_ff=128, dropout=0.1,
                 patch_len=10, patch_stride=5, series_dim=32, series_heads=4,
                 series_layers=1, series_pool="mean",
                 pcz_assign=None, pcz_k=4,
                 mask_ratio=0.2, recon_weight=0.1,
                 revin=False, residual=False):
        super().__init__()
        self.pred_len = pred_len
        self.n_channels = n_channels
        self.seq_len = int(seq_len)
        self.revin = bool(revin)
        self.residual = bool(residual)
        self.mask_ratio = float(mask_ratio)
        self.recon_weight = float(recon_weight)
        self.series = _PatchSeriesAttention(
            seq_len, patch_len, patch_stride, series_dim, series_heads,
            series_layers, dropout, pool=series_pool)
        self.patch_len = self.series.patch_len
        self.patch_stride = self.series.stride
        self.n_patches = self.series.n_patches
        series_out = (self.n_patches * series_dim
                      if series_pool == "flatten" else series_dim)
        self.series_proj = nn.Linear(series_out, d_model)
        self.var_emb = nn.Parameter(
            torch.randn(1, n_channels, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, activation="gelu")
        self.channel_encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, pred_len)
        self.recon_head = nn.Sequential(
            nn.Linear(series_dim, series_dim), nn.GELU(),
            nn.Linear(series_dim, self.patch_len))
        self.mask_emb = nn.Parameter(torch.zeros(1, 1, 1, series_dim))
        self.pcz = (_PCZBranch(d_model, n_channels, pcz_assign, dropout)
                    if pcz_assign is not None and pcz_k else None)

    def _head_from_series(self, v, x):
        v = self.series_proj(v) + self.var_emb[:, :x.size(2), :]
        if self.pcz is not None:
            v = self.pcz(v)
        v = self.channel_encoder(v)
        return self.norm(v)

    def _encode(self, x):
        return self._head_from_series(self.series(x), x)

    def forward(self, x):
        if self.revin:
            mu = x.mean(dim=1, keepdim=True)
            sd = x.std(dim=1, keepdim=True, unbiased=False) + 1e-5
            x = (x - mu) / sd
        else:
            mu = sd = None
        base = x
        out = self.head(self._encode(x)).transpose(1, 2)  # [B, H, C]
        if self.residual:
            out = out + base[:, -1:, :]
        if self.revin:
            out = out * sd + mu
        return out

    def _recon_patches(self, patch_hidden, mask):
        """由 patch 隐状态重建 patch 值；masked patch 用未遮蔽 patch 的
        上下文均值 + 可学习 mask 嵌入替代（潜空间掩码重建，MAE 式）。"""
        ctx = (patch_hidden * (1.0 - mask)).sum(dim=2, keepdim=True) / \
            (1.0 - mask).sum(dim=2, keepdim=True).clamp(min=1.0)
        masked = patch_hidden * (1.0 - mask) + \
            (ctx + self.mask_emb) * mask
        return self.recon_head(masked)  # [B, C, N, P]

    def reconstruct(self, x_masked):
        """重建接口：返回 [B,L,C] 的 patch 级重建（重叠区域取平均）。"""
        _, patch_h = self.series(x_masked, return_hidden=True)
        recon = self.recon_head(patch_h)  # [B, C, N, P]
        B, C, n, P = recon.shape
        out = recon.new_zeros(B, C, self.seq_len)
        cnt = recon.new_zeros(B, C, self.seq_len)
        for i in range(n):
            s = i * self.patch_stride
            e = min(self.seq_len, s + self.patch_len)
            if e <= s:
                break
            out[:, :, s:e] += recon[:, :, i, :e - s]
            cnt[:, :, s:e] += 1.0
        return (out / cnt.clamp(min=1.0)).transpose(1, 2)

    def training_loss(self, x, y):
        if self.revin:
            mu = x.mean(dim=1, keepdim=True)
            sd = x.std(dim=1, keepdim=True, unbiased=False) + 1e-5
            x_norm = (x - mu) / sd
        else:
            mu = sd = None
            x_norm = x
        v, patch_h = self.series(x_norm, return_hidden=True)
        out = self.head(self._head_from_series(v, x)).transpose(1, 2)
        if self.residual:
            out = out + x_norm[:, -1:, :]
        if self.revin:
            out = out * sd + mu
        loss_f = F.mse_loss(out, y)
        if self.recon_weight <= 0 or self.mask_ratio <= 0:
            return loss_f
        B, C, n, _ = patch_h.shape
        mask = (torch.rand(B, C, n, device=x.device) < self.mask_ratio)
        mask = mask.float().unsqueeze(-1)
        recon = self._recon_patches(patch_h, mask)  # [B, C, N, P]
        xt = x.transpose(1, 2)
        if xt.size(-1) < self.patch_len:
            xt = F.pad(xt, (0, self.patch_len - xt.size(-1)))
        target = xt.unfold(-1, self.patch_len, self.patch_stride)[:, :, :n]
        denom = (mask.sum() * self.patch_len).clamp(min=1.0)
        loss_r = ((recon - target) ** 2 * mask).sum() / denom
        return loss_f + self.recon_weight * loss_r


class MMITransformer(nn.Module):
    """MM-iTransformer（Applied Sciences 2025）复现/工业迁移。

    - 数值支路：Inverted Embedding -> 变量 Token [B,C,D]；
    - 文本支路：FinBERT 最后一层 [CLS] -> Linear 映射 -> 文本 Token [B,1,D]；
      可通过 use_finbert=True 懒加载 transformers 编码文本，或由
      forward(x, text_token=...) 传入外部文本嵌入；
    - 融合：文本 Token 作为额外变量拼到变量轴 -> [B,C+1,D] -> 多层注意力
      + FFN -> 只取前 C 个数值 Token -> 预测头 [B,H,C]。
    本仓库 10 个数据集没有新闻/日志文本，也无与预测时点对齐的文本字段，
    因此主实验使用可学习的 no-news 占位 Token（对应论文 no-news 规则与
    MM-7 消融的工程实现）；这不等同于使用真实 FinBERT 文本的结果。
    """

    def __init__(self, n_channels, seq_len, pred_len=1, d_model=64, nhead=4,
                 num_layers=2, dim_ff=128, dropout=0.1, text_dim=0,
                 use_finbert=False, finbert_name="ProsusAI/finbert",
                 freeze_finbert=True, revin=False, residual=False):
        super().__init__()
        self.pred_len = pred_len
        self.n_channels = n_channels
        self.d_model = d_model
        self.revin = bool(revin)
        self.residual = bool(residual)
        self.input_proj = nn.Linear(seq_len, d_model)
        self.var_emb = nn.Parameter(
            torch.randn(1, n_channels, d_model) * 0.02)
        self.no_news = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.text_proj = nn.Linear(int(text_dim), d_model) if text_dim else None
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, pred_len)
        self.finbert = None
        self.finbert_tok = None
        if use_finbert:
            self._init_finbert(finbert_name, freeze_finbert)

    def _init_finbert(self, name, freeze):
        try:
            from transformers import AutoModel, AutoTokenizer
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "use_finbert=True 需要安装 transformers 并准备 FinBERT 权重"
            ) from exc
        self.finbert_tok = AutoTokenizer.from_pretrained(name)
        self.finbert = AutoModel.from_pretrained(name)
        if freeze:
            for p in self.finbert.parameters():
                p.requires_grad_(False)
        self.text_proj = nn.Linear(self.finbert.config.hidden_size,
                                   self.d_model)

    def encode_text(self, texts):
        """返回 FinBERT 最后一层 [CLS] 隐状态 [B, hidden]（需 use_finbert=True）。"""
        if self.finbert is None:
            raise RuntimeError("FinBERT 未启用：构造时设置 use_finbert=True")
        enc = self.finbert_tok(list(texts), return_tensors="pt",
                               padding=True, truncation=True, max_length=512)
        enc = {k: v.to(self.no_news.device) for k, v in enc.items()}
        return self.finbert(**enc).last_hidden_state[:, 0, :]

    def forward(self, x, text_token=None):
        if self.revin:
            mu = x.mean(dim=1, keepdim=True)
            sd = x.std(dim=1, keepdim=True, unbiased=False) + 1e-5
            x = (x - mu) / sd
        else:
            mu = sd = None
        base = x
        B, _, C = x.shape
        num_tokens = self.input_proj(x.transpose(1, 2)) \
            + self.var_emb[:, :C, :]
        if text_token is None:
            tok = self.no_news.expand(B, 1, -1)
        elif text_token.dim() == 2:
            if (self.text_proj is not None
                    and text_token.size(-1) == self.text_proj.in_features):
                tok = self.text_proj(text_token).unsqueeze(1)
            elif text_token.size(-1) == self.d_model:
                tok = text_token.unsqueeze(1)
            else:
                raise ValueError("text_token 维度与 text_proj / d_model 不匹配")
        else:
            tok = text_token
        tokens = torch.cat([num_tokens, tok], dim=1)  # [B, C+1, D]
        tokens = self.encoder(tokens)
        out = self.head(self.norm(tokens[:, :C, :])).transpose(1, 2)
        if self.residual:
            out = out + base[:, -1:, :]
        if self.revin:
            out = out * sd + mu
        return out


PAPER_VARIANT_CONFIGS = {
    # iTransformer-FFC：论文未披露的超参数作为复现工程选择
    "itransformer_ffc": dict(
        d_model=64, nhead=4, num_layers=2, dim_ff=128, dropout=0.1,
        alpha_in=0.5, ffc_kernel=3, ffc_feat_ch=16, ffc_out_ch=4,
        distill_stages=1, factorized_rank=8, inception_kernels=(3, 5, 7),
        channel_mode="mixing", use_ffc=True, use_spectral=True,
        use_timesblock=True, use_factorized=True),
    # SST-iTransformer：patch/掩码/重建权重/PCZ K 为复现工程选择
    "sst_itransformer": dict(
        d_model=64, nhead=4, num_layers=2, dim_ff=128, dropout=0.1,
        patch_len=15, patch_stride=15, series_dim=16, series_heads=2,
        series_layers=1, series_pool="flatten", pcz_k=4,
        mask_ratio=0.2, recon_weight=0.1),
    # MM-iTransformer：无文本数据，默认 no-news 可学习占位 Token
    "mm_itransformer": dict(
        d_model=64, nhead=4, num_layers=2, dim_ff=128, dropout=0.1),
}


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
    *PAPER_VARIANT_CONFIGS.keys(),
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
    if name == "itransformer_ffc":
        return ITransformerFFC(n_channels, seq_len, pred_len,
                               **PAPER_VARIANT_CONFIGS[name])
    if name == "sst_itransformer":
        kw = dict(PAPER_VARIANT_CONFIGS[name])
        pcz_k = int(kw.get("pcz_k", 4))
        if pcz_k and train_X is not None:
            kw["pcz_assign"] = build_pcz_assign(train_X, k=pcz_k)
        return SSTITransformer(n_channels, seq_len, pred_len, **kw)
    if name == "mm_itransformer":
        return MMITransformer(n_channels, seq_len, pred_len,
                              **PAPER_VARIANT_CONFIGS[name])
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
