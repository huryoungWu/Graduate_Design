# -*- coding: utf-8 -*-
"""12 个 clean 多元数据集的统一预处理、缓存与窗口/对齐工具。

本文件是 ``forecasting/`` 包的 clean_v2 版本（``anomaly_detection/data.py``
仍保留旧版协议与旧 ``cache/``，两个包互不 import）。

清洗版（clean_v2）缓存写入本文件所在目录的 ``cache_clean/<dataset>/``：

    train_X.npy [Ntr,C] float32   val_X.npy [Nv,C] float32
    val_y.npy   [Nv]   int8       test_X.npy [Nt,C] float32
    test_y.npy  [Nt]   int8       meta.json

旧缓存 ``cache/`` 与原始文件全部保留、不覆盖。统一清洗流程（所有 12 个
数据集一致）：

1. 时间戳排序（有 timestamp 的序列），检测时间空档（相邻 Δt > 1.5×采样周期），
   记录到 ``meta["gaps"]``（各 split 内相对行号）；滑窗训练/评估会跳过跨越空档的
   窗口（见 :func:`valid_window_starts`）。不删除/不重采样行。
2. 缺失值（NaN/±inf）：不再删行；按列前向填充（前导缺失用训练段中位数回填，
   无中位数时用 0），并记录各 split 缺失单元数。
3. 删除退化列：
   - 恒定列：训练段 std <= 1e-12；
   - 近恒定列：训练段 std <= 1e-6 * |训练段均值|（如武汉“170:出水浊度”）；
   SWaT/WADI 也执行同一规则（旧版不删列）。
4. 坏值检测（训练段统计，避免前视）：逐通道用训练段
   q0.1/中位数/q99.9 与训练段 std 构造
   ``robust = max(q99.9-q0.1, std, 0.1*|median|, 1e-6)``，
   超出 ``median ± 1000*robust`` 视为极端坏值（如武汉 -6e23、WADI
   ``2B_AIT_002_PV`` 从 ~9 跳到 ~8108 并持续 26h），坏值按列前向填充
   （前导坏值用训练段中位数；不把稀疏泵/二进制信号当坏值）。
5. StandardScaler 只在训练段拟合，应用到 train/val/test，存 float32。
6. meta.json 记录缺失/坏值/删列/时间空档/清洗规则等统计，供
   :func:`write_cleaning_report` 生成清洗质量报告（含裁剪比例与漂移统计）。

用法：
    python -I forecasting/data.py --datasets all --force
    python -I forecasting/data.py --verify
    python -I forecasting/data.py --report
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_CACHE = Path(__file__).resolve().parent / "cache_clean"
# 可用环境变量 FORECASTING_CACHE_DIR 切换缓存目录（清洗前后对比时用旧 cache/）
CACHE = Path(os.environ.get("FORECASTING_CACHE_DIR",
                            str(_DEFAULT_CACHE))).resolve()
LEGACY_CACHE = Path(__file__).resolve().parent / "cache"  # 保留旧缓存，不读写

CLEANING_VERSION = "clean_v2"
OUTLIER_K = 1000.0
NEAR_CONST_REL = 1e-6
GAP_FACTOR = 1.5
STRICT_CONST_STD = 1e-12

DATASETS = [
    "psm", "sml_machine-1-1", "sml_machine-1-2", "sml_machine-2-1",
    "batadal", "leakdb_hanoi500", "leakdb_hanoi1000", "leakdb_net1",
    "swat", "wadi", "wuhan", "mianyang",
]
SAMPLING_SECONDS = {
    "psm": 60, "sml_machine-1-1": 60, "sml_machine-1-2": 60,
    "sml_machine-2-1": 60, "batadal": 3600,
    "leakdb_hanoi500": 1800, "leakdb_hanoi1000": 1800, "leakdb_net1": 1800,
    "swat": 1, "wadi": 1, "wuhan": 1, "mianyang": 2,
}

# ----------------------------------------------------------------------
# 积分量（累计表计）通道排除规则（仅作用于指标计算，不改变模型输入）
# ----------------------------------------------------------------------
# 累计流量/累计电度等表计是时间积分量，带有巨大的绝对基线（如武汉
# LJflowtotal 均值约 7e7），1% 的相对误差即对应数万绝对误差。若与瞬时量
# 一起按物理量纲做"逐通道宏平均"，数据集 MAE/RMSE 会被单通道量纲主导
# （wuhan 单独占 12 数据集平均 MAE 的 98.7%），失去跨数据集可比性。
# 评估时将这些通道与无效通道一样排除（run.py::_prep_phys_metrics），
# 模型输入仍保留（累计量的差分对瞬时流量有信息量）。
# 仅收录经单调性/量级逐通道核验的积分量；下方"易误判但非积分量"保留：
#   - wuhan: flowtotal / 170:*_瞬时流量 / 70:3_瞬时流量 / 70:7_瞬时流量
#            （瞬时流量，有正有负波动）；70:7_总有功 / 70:7_总无功（瞬时功率）
#   - wadi: TOTAL_CONS_REQUIRED_FLOW（需求量设定，量级 ~0.5）
#   - mianyang: 总管瞬时流量1/2/3（瞬时流量）
INTEGRAL_CHANNELS = {
    "wuhan": (
        "LJflowtotal",
        "170:1_累计流量", "170:2_累计流量", "70:3_累计流量",
        "172:1KWH", "172:4KWH", "172:6KWH", "172:7KWH", "172:70KWH",
        "172:1_泵电度", "172:2_泵电度", "172:3_泵电度",
        "172:4_泵电度", "172:5_泵电度", "172:6_泵电度",
        "70:7_用电量",
    ),
}


def integral_channel_names(dataset: str) -> tuple[str, ...]:
    """返回 dataset 需要从指标中剔除的积分量通道名。"""
    return tuple(INTEGRAL_CHANNELS.get(dataset, ()))


def integral_channel_indices(dataset: str, features) -> list[int]:
    """返回 dataset 积分量通道在 features 中的列索引。

    规则中的通道名必须全部存在于 features，缺失时抛 KeyError，避免缓存或
    特征表变化后静默漏剔除。
    """
    names = INTEGRAL_CHANNELS.get(dataset)
    if not names:
        return []
    feats = list(features)
    name_set = set(names)
    missing = [n for n in names if n not in feats]
    if missing:
        raise KeyError(f"{dataset}: 积分量通道在 features 中不存在: {missing}")
    return [i for i, f in enumerate(feats) if f in name_set]
# (C, n_train, n_val, n_test, val_pos, test_pos) 用于构建后自检（clean_v2）。
EXPECTED = {
    "psm": (25, 132481, 10464, 77377, 1190, 23191),
    "sml_machine-1-1": (30, 28479, 17517, 10962, 1100, 1594),
    "sml_machine-1-2": (33, 23694, 5491, 18203, 64, 478),
    "sml_machine-2-1": (33, 23693, 9386, 14308, 122, 1048),
    "batadal": (36, 8761, 1773, 2404, 42, 177),
    "leakdb_hanoi500": (97, 17520, 17219, 301, 158, 158),
    "leakdb_hanoi1000": (97, 17520, 15289, 2231, 192, 192),
    "leakdb_net1": (33, 17520, 9198, 8322, 453, 453),
    "swat": (40, 495000, 89983, 359936, 5187, 49434),
    "wadi": (93, 784571, 34560, 138241, 1501, 8476),
    "wuhan": (115, 2125702, 182203, 728813, 0, 0),
    "mianyang": (58, 1698267, 145566, 582264, 0, 0),
}


# ----------------------------------------------------------------------
# 基础工具
# ----------------------------------------------------------------------
def _num_cols(df: pd.DataFrame, exclude: set[str]) -> list[str]:
    return [c for c in df.columns
            if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]


def _split_val_boundary(y: np.ndarray) -> int:
    """复现旧 _save 的正例段规则（不是固定 20% 行）。"""
    y = np.asarray(y).astype(np.int8)
    segs, in_seg, start = [], False, 0
    for i, v in enumerate(y == 1):
        if v and not in_seg:
            start, in_seg = i, True
        elif not v and in_seg:
            segs.append((start, i - 1))
            in_seg = False
    if in_seg:
        segs.append((start, len(y) - 1))
    if not segs:
        n_val = int(len(y) * 0.2)
    elif len(segs) == 1:
        a, b = segs[0]
        n_val = a + max(1, (b - a + 1) // 2)
    else:
        k = max(1, int(round(len(segs) * 0.2)))
        k = min(k, len(segs) - 1)
        n_val = segs[k - 1][1] + 1
    return min(max(n_val, 1), len(y) - 1)


def _series_to_seconds(values) -> np.ndarray:
    """把时间列（datetime 字符串 / 数值秒）统一转成 float64 秒数组。"""
    if values is None:
        return None
    s = values if isinstance(values, pd.Series) else pd.Series(values)
    if pd.api.types.is_numeric_dtype(s):
        return s.to_numpy(dtype=np.float64)
    dt = pd.to_datetime(s, errors="coerce")
    naive_ns = dt.astype("int64").to_numpy(np.int64)
    out = naive_ns.astype(np.float64) / 1e9
    out[dt.isna().to_numpy()] = np.nan
    return out


def _gap_positions(seconds: np.ndarray | None,
                   sampling_seconds: float) -> list[int]:
    """返回 split 内“空档后第一行”的行号列表：Δt > 1.5×采样周期。"""
    if seconds is None:
        return []
    arr = np.asarray(seconds, dtype=np.float64)
    if arr.size < 2:
        return []
    d = np.diff(arr)
    thr = GAP_FACTOR * float(sampling_seconds)
    with np.errstate(invalid="ignore"):
        idx = np.flatnonzero(d > thr) + 1
    return [int(i) for i in idx if i > 0]


def _gap_max_seconds(seconds: np.ndarray | None, gaps: list[int]) -> float:
    if seconds is None or not gaps:
        return 0.0
    arr = np.asarray(seconds, dtype=np.float64)
    vals = [arr[g] - arr[g - 1] for g in gaps
            if np.isfinite(arr[g]) and np.isfinite(arr[g - 1])]
    return float(max(vals)) if vals else 0.0


def _sample_rows(X: np.ndarray, target: int = 200000) -> np.ndarray:
    """等间距抽取至多 target 行用于统计/离散度判定（不改变数值分布）。"""
    n = len(X)
    if n <= target:
        return X
    idx = np.linspace(0, n - 1, target).astype(np.int64)
    return X[idx]


def _sparse_channel_mask(X_sample: np.ndarray, n_total: int) -> np.ndarray:
    """识别稀疏/二值离散通道（如泵启停、二进制状态）。

    判据（抽样）：众数占比 >= 99%（极度稀疏，如泵事件 0.01%）或不同取值
    <= 2（二值状态）。这些通道用“训练段观测范围 ± 10×range”作为坏值界，
    避免把稀疏事件（旧版 Mianyang 泵事件）误当坏值清掉；其余为连续通道
    （包括取值个数少但分布连续的量化传感器），用鲁棒分位界。
    """
    sample = _sample_rows(X_sample)
    m, c = sample.shape
    out = np.zeros(c, dtype=bool)
    for j in range(c):
        col = sample[:, j]
        col = col[np.isfinite(col)]
        if col.size == 0:
            out[j] = True
            continue
        vals, counts = np.unique(col, return_counts=True)
        out[j] = (len(vals) <= 2) or (counts.max() / col.size >= 0.99)
    return out


def _outlier_bounds(med, q_low, q_high, train_min, train_max,
                    sparse_mask) -> tuple[np.ndarray, np.ndarray]:
    """返回逐通道坏值上下界：连续通道用鲁棒分位界，稀疏通道用范围界。"""
    c = len(med)
    robust = np.maximum.reduce([
        q_high - q_low, np.abs(med) * 0.1,
        np.full(c, 1e-6)])
    lo = med - OUTLIER_K * robust
    hi = med + OUTLIER_K * robust
    if sparse_mask.any():
        rng = np.maximum(train_max - train_min, 1e-6)
        margin = 10.0 * rng
        lo_s = train_min - margin
        hi_s = train_max + margin
        lo = np.where(sparse_mask, lo_s, lo)
        hi = np.where(sparse_mask, hi_s, hi)
    return lo, hi


def _fill_nan_ffill(a: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """按列前向填充；前导缺失用 fallback（训练段中位数）回填。"""
    out = np.asarray(a, dtype=np.float64).copy()
    n, c = out.shape
    if n == 0:
        return out
    for j in range(c):
        x = out[:, j]
        m = ~np.isfinite(x)
        if not m.any():
            continue
        if m.all():
            out[:, j] = fallback[j] if np.isfinite(fallback[j]) else 0.0
            continue
        idx = np.where(~m, np.arange(n), -1)
        np.maximum.accumulate(idx, out=idx)
        valid = np.flatnonzero(~m)
        first = int(valid[0])
        filled = np.empty(n, dtype=np.float64)
        fb = fallback[j] if np.isfinite(fallback[j]) else x[first]
        filled[:first] = fb
        filled[first:] = x[idx[first:]]
        out[:, j] = filled
    return out


def _save_cache(out: Path, tr, va, te, yv, yt, meta: dict):
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "train_X.npy", np.asarray(tr, dtype=np.float32))
    np.save(out / "val_X.npy", np.asarray(va, dtype=np.float32))
    np.save(out / "val_y.npy", np.asarray(yv, dtype=np.int8))
    np.save(out / "test_X.npy", np.asarray(te, dtype=np.float32))
    np.save(out / "test_y.npy", np.asarray(yt, dtype=np.int8))
    (out / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


# ----------------------------------------------------------------------
# 统一清洗主流程（非流式数据集）
# ----------------------------------------------------------------------
def _finalize(name: str, features: list[str], splits: dict,
              sampling_seconds: int, note: str, raw_paths: list[str],
              split_idx=None, val_end=None, extra_meta: dict | None = None):
    """对 train/val/test 三段原始数组执行统一清洗并写缓存。

    splits[sp] = {"X": [n,C] 原始值, "t": 时间列或 None, "y": 标签或 None}
    """
    features = list(features)
    raw_c = len(features)
    raw, miss_counts = {}, {}
    for sp in ("train", "val", "test"):
        X = np.asarray(splits[sp]["X"], dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        fin = np.isfinite(X)
        X = np.where(fin, X, np.nan)
        raw[sp] = X
        miss_counts[sp] = int((~fin).sum())

    # 缺失填充（用训练段逐列中位数作为前导缺失回填值，不删行）
    tr_raw = raw["train"]
    with np.errstate(all="ignore"):
        fb = np.nanmedian(tr_raw, axis=0)
    fallback = np.where(np.isfinite(fb), fb, 0.0)
    for sp in ("train", "val", "test"):
        raw[sp] = _fill_nan_ffill(raw[sp], fallback)

    # 训练段统计 → 删恒定/近恒定列
    tr = raw["train"]
    mean0 = tr.mean(axis=0)
    std0 = tr.std(axis=0)
    q = np.percentile(tr, [0.1, 50.0, 99.9], axis=0)
    constant = ~np.isfinite(std0) | (std0 <= STRICT_CONST_STD)
    near_const = (~constant) & (
        std0 <= NEAR_CONST_REL * np.abs(mean0))
    keep = ~(constant | near_const)
    if not keep.any():
        raise RuntimeError(f"{name}: all columns dropped as constant")
    keep_idx = np.flatnonzero(keep)
    kept_features = [features[j] for j in keep_idx]

    # 坏值检测（训练段统计）：连续通道用鲁棒分位界（k=1000）；
    # 稀疏/离散通道用训练观测范围 ± 10×range，避免误伤泵/状态事件。
    med = q[1]
    tmin = tr.min(axis=0)
    tmax = tr.max(axis=0)
    sparse = _sparse_channel_mask(tr, len(tr))
    lo, hi = _outlier_bounds(med, q[0], q[2], tmin, tmax, sparse)
    lo_k, hi_k = lo[keep_idx], hi[keep_idx]
    fb_k = fallback[keep_idx]

    out_counts = {}
    out_col_counts = np.zeros(raw_c, dtype=np.int64)
    for sp in ("train", "val", "test"):
        X = raw[sp][:, keep_idx]
        bad = (X < lo_k) | (X > hi_k)
        out_counts[sp] = int(bad.sum())
        if bad.any():
            out_col_counts[keep_idx] += bad.sum(axis=0)
            X = np.where(bad, np.nan, X)
            raw[sp][:, keep_idx] = _fill_nan_ffill(X, fb_k)

    # 最终标准化参数（只用清洗后的训练段拟合）
    trk = raw["train"][:, keep_idx]
    mean = trk.mean(axis=0)
    std = trk.std(axis=0)
    std = np.where(std > 0, std, 1.0)
    out = {}
    for sp, fn in [("train", "train_X.npy"), ("val", "val_X.npy"),
                   ("test", "test_X.npy")]:
        z = (raw[sp][:, keep_idx] - mean) / std
        out[sp] = z.astype(np.float32)

    yv = splits["val"]["y"]
    yt = splits["test"]["y"]
    yv = (np.zeros(len(out["val"]), np.int8) if yv is None
          else np.asarray(yv, dtype=np.int8))
    yt = (np.zeros(len(out["test"]), np.int8) if yt is None
          else np.asarray(yt, dtype=np.int8))

    # 时间空档（在各 split 内部分别检测）
    gaps, gap_info, tinfo = {}, {}, {}
    for sp in ("train", "val", "test"):
        sec = _series_to_seconds(splits[sp].get("t"))
        g = _gap_positions(sec, sampling_seconds)
        gaps[sp] = g
        gap_info[sp] = {
            "n_gaps": len(g),
            "max_gap_seconds": _gap_max_seconds(sec, g),
        }
        if sec is not None and len(sec):
            tinfo[sp] = {"finite_timestamps": int(np.isfinite(sec).sum())}

    out_cols = [features[j] for j in np.flatnonzero(out_col_counts > 0)]
    meta = {
        "name": name,
        "cleaning_version": CLEANING_VERSION,
        "features": kept_features,
        "n_features": len(kept_features),
        "raw_n_features": raw_c,
        "train_rows": int(len(out["train"])),
        "val_rows": int(len(out["val"])),
        "test_rows": int(len(out["test"])),
        "val_positives": int(yv.sum()),
        "test_positives": int(yt.sum()),
        "scaler_mean": mean.tolist(),
        "scaler_scale": std.tolist(),
        "train_std": std.tolist(),
        "sampling_seconds": int(sampling_seconds),
        "split_idx": split_idx,
        "val_end": val_end,
        "raw_paths": raw_paths,
        "note": note,
        "constant_rule": f"train_std <= {STRICT_CONST_STD}",
        "near_constant_rule": (
            f"0 < train_std <= {NEAR_CONST_REL} * |train_mean|"),
        "outlier_rule": (
            f"train-only: continuous channels median +- {OUTLIER_K:g} * "
            "max(q99.9-q0.1, 0.1*|median|, 1e-6); sparse/discrete channels "
            "train [min,max] +- 10*range; column-wise forward fill "
            "(train median for leading bad)"),
        "missing_rule": "column-wise ffill, train-median for leading NaN",
        "missing_cells": miss_counts,
        "outlier_cells": out_counts,
        "outlier_cols": out_cols,
        "sparse_channels": [features[j] for j in np.flatnonzero(sparse)],
        "dropped_constant_cols": [features[j] for j
                                  in np.flatnonzero(constant)],
        "dropped_near_constant_cols": [features[j] for j
                                       in np.flatnonzero(near_const)],
        "dropped_columns": [features[j] for j in np.flatnonzero(~keep)],
        "gaps": gaps,
        "gap_info": gap_info,
        "gap_rule": f"delta_t > {GAP_FACTOR} * sampling_seconds",
        "time_info": tinfo,
    }
    if extra_meta:
        meta.update(extra_meta)
    _save_cache(CACHE / name, out["train"], out["val"], out["test"],
                yv, yt, meta)
    print(f"[cache] {name:18s} train={meta['train_rows']:>8,} "
          f"val={meta['val_rows']:>8,} test={meta['test_rows']:>8,} "
          f"C={meta['n_features']:>3d}/{raw_c:<3d} "
          f"drop={len(meta['dropped_columns']):>2d} "
          f"miss={sum(miss_counts.values()):>5d} "
          f"out={sum(out_counts.values()):>5d} "
          f"gaps={[len(gaps[s]) for s in ('train','val','test')]}",
          flush=True)
    return meta


# ----------------------------------------------------------------------
# 各数据集 builder（统一走 _finalize / 流式清洗）
# ----------------------------------------------------------------------
def build_psm():
    base = ROOT / "01_PSM" / "RANSynCoders-main" / "data"
    tr = pd.read_csv(base / "train.csv")
    te = pd.read_csv(base / "test.csv")
    lab = pd.read_csv(base / "test_label.csv")
    lab = lab.rename(columns={lab.columns[0]: "timestamp_(min)",
                              lab.columns[1]: "label"})
    te = te.merge(lab, on="timestamp_(min)", how="left")
    te["label"] = te["label"].fillna(0).astype(int)
    feats = _num_cols(tr, {"timestamp_(min)"})
    y = te["label"].to_numpy(np.int8)
    n_val = _split_val_boundary(y)
    t_tr = tr["timestamp_(min)"].to_numpy(np.float64) * 60.0
    t_te = te["timestamp_(min)"].to_numpy(np.float64) * 60.0
    splits = {
        "train": {"X": tr[feats].to_numpy(np.float64), "t": t_tr, "y": None},
        "val": {"X": te[feats].iloc[:n_val].to_numpy(np.float64),
                "t": t_te[:n_val], "y": y[:n_val]},
        "test": {"X": te[feats].iloc[n_val:].to_numpy(np.float64),
                 "t": t_te[n_val:], "y": y[n_val:]},
    }
    return _finalize(
        "psm", feats, splits, SAMPLING_SECONDS["psm"],
        "PSM train normal / test labeled; NaN rows filled (not dropped); "
        "positives-segment split",
        [str(base / "train.csv"), str(base / "test.csv"),
         str(base / "test_label.csv")], split_idx=None, val_end=n_val)


def build_sml(machines: list[str]):
    base = ROOT / "02_SML" / "OmniAnomaly-master" / "ServerMachineDataset"
    for m in machines:
        tr = pd.read_csv(base / "train" / f"{m}.txt", header=None)
        te = pd.read_csv(base / "test" / f"{m}.txt", header=None)
        lab = pd.read_csv(base / "test_label" / f"{m}.txt", header=None)
        feats = [f"f{i}" for i in range(tr.shape[1])]
        y = lab.iloc[:, 0].to_numpy(np.int8)
        n_val = _split_val_boundary(y)
        splits = {
            "train": {"X": tr.to_numpy(np.float64), "t": None, "y": None},
            "val": {"X": te.iloc[:n_val].to_numpy(np.float64),
                    "t": None, "y": y[:n_val]},
            "test": {"X": te.iloc[n_val:].to_numpy(np.float64),
                     "t": None, "y": y[n_val:]},
        }
        _finalize(
            f"sml_{m}", feats, splits, SAMPLING_SECONDS["sml_machine-1-1"],
            f"SML {m}; positional labels; constant/near-constant cols dropped",
            [str(base / "train" / f"{m}.txt"),
             str(base / "test" / f"{m}.txt"),
             str(base / "test_label" / f"{m}.txt")],
            split_idx=None, val_end=n_val)


def build_batadal():
    path = ROOT / "03_BATADAL" / "BATADAL_all.csv"
    df = pd.read_csv(path)
    df["label"] = df["label"].fillna(0).astype(int)
    tr = df[df["subset"] == "train_normal_2014_2015"].copy()
    te = df[df["subset"] == "test_labeled_2016"].copy()
    feats = _num_cols(df, {"timestamp", "label", "subset"})
    y = te["label"].to_numpy(np.int8)
    n_val = _split_val_boundary(y)
    t_tr = tr["timestamp"].reset_index(drop=True)
    t_te = te["timestamp"].reset_index(drop=True)
    splits = {
        "train": {"X": tr[feats].to_numpy(np.float64), "t": t_tr, "y": None},
        "val": {"X": te[feats].iloc[:n_val].to_numpy(np.float64),
                "t": t_te.iloc[:n_val], "y": y[:n_val]},
        "test": {"X": te[feats].iloc[n_val:].to_numpy(np.float64),
                 "t": t_te.iloc[n_val:], "y": y[n_val:]},
    }
    return _finalize(
        "batadal", feats, splits, SAMPLING_SECONDS["batadal"],
        "BATADAL 2014-2015 normal -> 2016 labeled; 2017 excluded",
        [str(path)], split_idx=None, val_end=n_val)


def build_leakdb():
    base = ROOT / "07_LeakDB"
    nets = {
        "hanoi500": ("Hanoi500_Scenario-001.csv", "Hanoi500_Scenario-007.csv"),
        "hanoi1000": ("Hanoi1000_Scenario-001.csv",
                      "Hanoi1000_Scenario-004.csv"),
        "net1": ("Net1_1000_Scenario-004.csv", "Net1_1000_Scenario-002.csv"),
    }
    for net, (no_leak, leak) in nets.items():
        tr = pd.read_csv(base / no_leak)
        te = pd.read_csv(base / leak)
        feats = _num_cols(
            te, {"timestamp", "leak_label"} |
            {c for c in te.columns if c.startswith("leak_")})
        feats = [c for c in feats if c in tr.columns]
        y = te["leak_label"].to_numpy(np.int8)
        n_val = _split_val_boundary(y)
        t_tr = tr["timestamp"].reset_index(drop=True)
        t_te = te["timestamp"].reset_index(drop=True)
        splits = {
            "train": {"X": tr[feats].to_numpy(np.float64),
                      "t": t_tr, "y": None},
            "val": {"X": te[feats].iloc[:n_val].to_numpy(np.float64),
                    "t": t_te.iloc[:n_val], "y": y[:n_val]},
            "test": {"X": te[feats].iloc[n_val:].to_numpy(np.float64),
                     "t": t_te.iloc[n_val:], "y": y[n_val:]},
        }
        _finalize(
            f"leakdb_{net}", feats, splits,
            SAMPLING_SECONDS[f"leakdb_{net}"],
            f"LeakDB {net}: {no_leak} -> {leak}; one-segment midpoint split",
            [str(base / no_leak), str(base / leak)],
            split_idx=None, val_end=n_val)


def _build_period(name: str, csv_path: Path):
    """SWaT/WADI：排序、按 first attack 切分；现在也删恒定/近恒定列并清洗坏值。"""
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    sensor_cols = [c for c in df.columns
                   if c not in ("timestamp", "label", "period")]
    y = df["label"].astype(int).to_numpy(np.int8)
    attack_idx = df.index[df["period"].astype(str).str.lower() == "attack"]
    split_idx = int(attack_idx[0]) if len(attack_idx) else int(len(df) * 0.7)
    val_end = split_idx + int((len(df) - split_idx) * 0.20)
    X = df[sensor_cols].to_numpy(np.float64)
    t = df["timestamp"].reset_index(drop=True)
    splits = {
        "train": {"X": X[:split_idx], "t": t.iloc[:split_idx], "y": None},
        "val": {"X": X[split_idx:val_end], "t": t.iloc[split_idx:val_end],
                "y": y[split_idx:val_end]},
        "test": {"X": X[val_end:], "t": t.iloc[val_end:],
                 "y": y[val_end:]},
    }
    return _finalize(
        name, sensor_cols, splits, SAMPLING_SECONDS[name],
        f"{name.upper()} period split; unified constant/near-constant drop "
        "and train-only robust outlier cleaning",
        [str(csv_path)], split_idx=split_idx, val_end=val_end)


def build_swat_wadi():
    _build_period("swat", ROOT / "08_SWaT" / "SWaT_all_1s.csv")
    _build_period("wadi", ROOT / "09_WADI" / "WADI_all_1s.csv")


# ----------------------------------------------------------------------
# 大体积无标签真实数据（流式）
# ----------------------------------------------------------------------
def _find_first_long_nan_run(path, feature_cols, max_run=10,
                             chunksize=100000):
    """找到第一个连续缺失（任一路 NaN）超过 max_run 的起始行号。"""
    bad_run = 0
    row_base = 0
    total = 0
    for ch in pd.read_csv(path, usecols=feature_cols, chunksize=chunksize):
        arr = ch.to_numpy(dtype=np.float32, na_value=np.nan)
        n = len(arr)
        if n == 0:
            continue
        bad = np.isnan(arr).any(axis=1)
        if bad.any():
            idx = np.flatnonzero(bad)
            brk = np.flatnonzero(np.diff(idx) > 1)
            starts = np.r_[idx[0], idx[brk + 1]]
            ends = np.r_[idx[brk], idx[-1]]
            for s, e in zip(starts, ends):
                s_i, e_i = int(s), int(e)
                if s_i == 0 and bad_run > 0:
                    total_run = bad_run + (e_i - s_i + 1)
                    start_global = row_base - bad_run
                else:
                    total_run = e_i - s_i + 1
                    start_global = row_base + s_i
                if total_run > max_run:
                    return start_global
            if int(ends[-1]) == n - 1:
                bad_run = (bad_run if int(starts[-1]) == 0 else 0) + \
                    int(ends[-1] - starts[-1] + 1)
            else:
                bad_run = 0
        else:
            bad_run = 0
        row_base += n
        total += n
    return total


def _sample_train_stats(path, feat, train_rows, chunksize=100000,
                        target=200000):
    """只在训练段行 [0, train_rows) 上估计逐列统计（避免前视泄漏）。

    分位/唯一值用抽样（至多约 target 行），min/max 在完整的训练段块上
    精确累计（保护稀疏泵/状态通道）。返回 q[3,C], mean[C], std[C],
    train_min[C], train_max[C], sample[C 抽样行].
    """
    stride = max(1, int(train_rows) // target)
    samples = []
    tmin = np.full(len(feat), np.inf, dtype=np.float64)
    tmax = np.full(len(feat), -np.inf, dtype=np.float64)
    seen = 0
    reader = pd.read_csv(path, usecols=feat, chunksize=chunksize)
    for ch in reader:
        if seen >= train_rows:
            break
        if seen + len(ch) > train_rows:
            ch = ch.iloc[:train_rows - seen]
        arr = ch[feat].to_numpy(dtype=np.float32, na_value=np.nan)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        with np.errstate(all="ignore"):
            cmin = np.nanmin(arr, axis=0) if len(arr) else np.full(len(feat), np.nan)
            cmax = np.nanmax(arr, axis=0) if len(arr) else np.full(len(feat), np.nan)
        tmin = np.fmin(tmin, cmin)
        tmax = np.fmax(tmax, cmax)
        samples.append(arr[::stride])
        seen += len(arr)
    sample = np.concatenate(samples, axis=0).astype(np.float64)
    with np.errstate(all="ignore"):
        q = np.nanpercentile(sample, [0.1, 50.0, 99.9], axis=0)
        mean = np.nanmean(sample, axis=0)
        std = np.nanstd(sample, axis=0)
    tmin = np.where(np.isfinite(tmin), tmin, 0.0)
    tmax = np.where(np.isfinite(tmax), tmax, 0.0)
    return q, mean, std, tmin, tmax, sample


def _build_clean_large(name, path, time_col, drop_cols, sampling_seconds,
                       note, split_frac=0.7, max_nan_run=10,
                       chunksize=100000):
    """大体积无标签真实数据：流式读取 + 统一缺失/坏值清洗 + 时序切分缓存。

    清洗版变化：
    - 坏值界只用训练段 [0, split_idx) 抽样统计，且 robust 中加入训练 std
      （避免把稀疏泵事件误判为坏值，修复旧版 Mianyang 事件被填掉的问题）；
    - 前导坏值用训练段中位数（非 0）回填；
    - 删除恒定列 + 近恒定列（std <= 1e-6*|mean|）；
    - 检测时间戳空档并写入 meta["gaps"]；
    - 分别统计 train/val/test 的缺失与坏值单元数。
    """
    header = pd.read_csv(path, nrows=0).columns.tolist()
    drop = {time_col, *drop_cols}
    feat = [c for c in header if c not in drop]
    n_feat = len(feat)
    trim = _find_first_long_nan_run(path, feat, max_run=max_nan_run,
                                    chunksize=chunksize)
    split_idx = int(trim * split_frac)
    val_end = split_idx + int((trim - split_idx) * 0.2)

    q, s_mean, s_std, tmin, tmax, sample = _sample_train_stats(
        path, feat, split_idx, chunksize=chunksize)
    med = q[1]
    fallback = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
    constant = ~np.isfinite(s_std) | (s_std <= STRICT_CONST_STD)
    near_const = (~constant) & (s_std <= NEAR_CONST_REL * np.abs(s_mean))
    keep_mask = ~(constant | near_const)
    sparse = _sparse_channel_mask(sample, split_idx)
    lo, hi = _outlier_bounds(med, q[0], q[2], tmin, tmax, sparse)
    # 待删除列不参与坏值判定/计数
    lo = np.where(keep_mask, lo, -np.inf).astype(np.float32)
    hi = np.where(keep_mask, hi, np.inf).astype(np.float32)
    fallback_f = np.where(keep_mask, fallback, 0.0).astype(np.float32)
    del sample

    out = CACHE / name
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "_raw.bin"
    raw = np.memmap(tmp, dtype=np.float32, mode="w+", shape=(trim, n_feat))

    split_bounds = {"train": (0, split_idx), "val": (split_idx, val_end),
                    "test": (val_end, trim)}
    cnt_kept = 0
    s = np.zeros(n_feat, dtype=np.float64)
    ss = np.zeros(n_feat, dtype=np.float64)
    last = fallback_f.copy()
    miss_by_split = {"train": 0, "val": 0, "test": 0}
    out_by_split = {"train": 0, "val": 0, "test": 0}
    out_col_counts = np.zeros(n_feat, dtype=np.int64)
    written = 0
    first_ts = last_ts = None
    prev_sec = None
    thr = GAP_FACTOR * float(sampling_seconds)
    gap_global: list[tuple[int, float]] = []

    reader = pd.read_csv(path, usecols=feat + [time_col],
                         chunksize=chunksize, dtype={time_col: str})
    for ch in reader:
        if written >= trim:
            break
        if written + len(ch) > trim:
            ch = ch.iloc[:trim - written]
        if first_ts is None:
            first_ts = str(ch[time_col].iloc[0])
        last_ts = str(ch[time_col].iloc[-1])
        n = len(ch)
        # 时间空档检测（chunk 内部 + 跨 chunk 边界）
        sec = _series_to_seconds(ch[time_col])
        if sec.size:
            fin = np.isfinite(sec)
            if prev_sec is not None and fin.size and fin[0]:
                d0 = sec[0] - prev_sec
                if np.isfinite(d0) and d0 > thr:
                    gap_global.append((written, float(d0)))
            d = np.diff(sec)
            with np.errstate(invalid="ignore"):
                gi = np.flatnonzero(d > thr)
            for k in gi:
                gap_global.append((written + int(k) + 1, float(d[k])))
            if fin.any():
                prev_sec = float(sec[np.flatnonzero(fin)[-1]])

        arr = ch[feat].to_numpy(dtype=np.float32, na_value=np.nan)
        finite = np.isfinite(arr)
        nan_cell = ~finite
        out_cell = finite & ((arr < lo) | (arr > hi))
        # 统计按 split 拆分
        for sp, (a, b) in split_bounds.items():
            lo_i = max(a, written) - written
            hi_i = min(b, written + n) - written
            if lo_i >= hi_i:
                continue
            miss_by_split[sp] += int(nan_cell[lo_i:hi_i][:, keep_mask].sum())
            out_by_split[sp] += int(out_cell[lo_i:hi_i][:, keep_mask].sum())
        tmp_counts = out_cell.sum(axis=0)
        out_col_counts[keep_mask] += tmp_counts[keep_mask]

        bad = (nan_cell | out_cell) & keep_mask
        if bad.any():
            bad_rows = np.flatnonzero(bad.any(axis=1))
            for i in bad_rows:
                row = arr[i]
                bm = bad[i]
                prev = arr[i - 1] if i > 0 else last
                row[bm] = prev[bm]
                arr[i] = row
        last[keep_mask] = arr[-1, keep_mask]
        raw[written:written + n] = arr
        m = max(0, min(n, split_idx - written))
        if m > 0:
            a = arr[:m, keep_mask].astype(np.float64)
            cnt_kept += m
            s[keep_mask] += a.sum(axis=0)
            ss[keep_mask] += (a * a).sum(axis=0)
        written += n
    if written != trim:
        raise RuntimeError(f"{name}: wrote {written} != trim {trim}")
    raw.flush()
    del arr, ch, reader

    mean = np.zeros(n_feat, dtype=np.float64)
    std = np.zeros(n_feat, dtype=np.float64)
    if cnt_kept > 0:
        mean[keep_mask] = s[keep_mask] / cnt_kept
        var = ss[keep_mask] / cnt_kept - mean[keep_mask] ** 2
        std[keep_mask] = np.sqrt(np.maximum(var, 0.0))
    final_keep = keep_mask & (
        std > np.maximum(STRICT_CONST_STD, NEAR_CONST_REL * np.abs(mean)))
    if not final_keep.any():
        raise RuntimeError(f"{name}: all columns dropped")
    keep_idx = np.flatnonzero(final_keep)
    feats = [feat[i] for i in keep_idx]
    dropped_const = [feat[i] for i in np.flatnonzero(constant)]
    dropped_near = [feat[i] for i in np.flatnonzero(near_const)]
    extra_dropped = [feat[i] for i in np.flatnonzero(keep_mask & ~final_keep)]
    if extra_dropped:
        dropped_near = dropped_near + extra_dropped

    for fn, a, b in [("train_X.npy", 0, split_idx),
                     ("val_X.npy", split_idx, val_end),
                     ("test_X.npy", val_end, trim)]:
        dest = np.lib.format.open_memmap(
            out / fn, mode="w+", dtype=np.float32,
            shape=(b - a, len(keep_idx)))
        for i in range(a, b, chunksize):
            j = min(b, i + chunksize)
            block = raw[i:j, keep_idx]
            block = (block - mean[keep_idx]) / std[keep_idx]
            dest[i - a:j - a] = block
        dest.flush()
        del dest
    np.save(out / "val_y.npy", np.zeros(val_end - split_idx, dtype=np.int8))
    np.save(out / "test_y.npy", np.zeros(trim - val_end, dtype=np.int8))

    # 空档映射到 split 内行号（split 起始处的 gap 不影响 split 内部窗口）
    gaps = {"train": [], "val": [], "test": []}
    max_gap_s = {"train": 0.0, "val": 0.0, "test": 0.0}
    for g, gsec in gap_global:
        if g < split_idx:
            sp, rel = "train", g
        elif g < val_end:
            sp, rel = "val", g - split_idx
        elif g < trim:
            sp, rel = "test", g - val_end
        else:
            continue
        if rel > 0:
            gaps[sp].append(int(rel))
            max_gap_s[sp] = max(max_gap_s[sp], float(gsec))
    for sp in gaps:
        gaps[sp].sort()
    gap_info = {sp: {"n_gaps": len(gaps[sp]),
                     "max_gap_seconds": float(max_gap_s[sp])}
                for sp in gaps}

    out_cols = [feats[j] for j in range(len(feats))
                if out_col_counts[keep_idx[j]] > 0]
    meta = {
        "name": name, "cleaning_version": CLEANING_VERSION,
        "features": feats, "n_features": len(feats),
        "raw_n_features": n_feat,
        "train_rows": int(split_idx),
        "val_rows": int(val_end - split_idx),
        "test_rows": int(trim - val_end),
        "val_positives": 0, "test_positives": 0,
        "scaler_mean": mean[keep_idx].tolist(),
        "scaler_scale": std[keep_idx].tolist(),
        "train_std": std[keep_idx].tolist(),
        "sampling_seconds": int(sampling_seconds),
        "split_idx": int(split_idx), "val_end": int(val_end),
        "raw_paths": [str(path)], "note": note,
        "time_first": first_ts, "time_last": last_ts,
        "constant_rule": f"train_std <= {STRICT_CONST_STD}",
        "near_constant_rule": (
            f"0 < train_std <= {NEAR_CONST_REL} * |train_mean|"),
        "outlier_rule": (
            f"train-only: continuous channels median +- {OUTLIER_K:g} * "
            "max(q99.9-q0.1, 0.1*|median|, 1e-6); sparse/discrete channels "
            "train [min,max] +- 10*range; column-wise forward fill "
            "(train median for leading bad)"),
        "missing_rule": "column-wise ffill, train-median for leading NaN",
        "missing_cells": miss_by_split,
        "outlier_cells": out_by_split,
        "outlier_cols": out_cols,
        "sparse_channels": [feat[i] for i in range(n_feat)
                            if keep_mask[i] and sparse[i]],
        "dropped_constant_cols": dropped_const,
        "dropped_near_constant_cols": dropped_near,
        "dropped_columns": dropped_const + dropped_near,
        "cleaned_missing_cells": int(sum(miss_by_split.values())),
        "cleaned_outlier_cells": int(sum(out_by_split.values())),
        "gaps": gaps, "gap_info": gap_info,
        "gap_rule": f"delta_t > {GAP_FACTOR} * sampling_seconds",
    }
    (out / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    del raw
    tmp.unlink(missing_ok=True)
    print(f"[cache] {name:18s} train={meta['train_rows']:>8,} "
          f"val={meta['val_rows']:>8,} test={meta['test_rows']:>8,} "
          f"C={meta['n_features']:>3d}/{n_feat:<3d} "
          f"drop={len(meta['dropped_columns']):>2d} "
          f"miss={sum(miss_by_split.values()):>5d} "
          f"out={sum(out_by_split.values()):>5d} "
          f"gaps={[len(gaps[s]) for s in ('train','val','test')]} "
          f"time={first_ts}~{last_ts}", flush=True)
    return meta


def build_wuhan():
    return _build_clean_large(
        "wuhan", ROOT / "04_WUHAN" / "Wuhan.csv",
        time_col="F_DateTime", drop_cols={"F_TimeStamp"},
        sampling_seconds=SAMPLING_SECONDS["wuhan"],
        note=("Wuhan real water plant; truncate before first sustained NaN "
              "outage; unified clean_v2 (train-only bounds, ffill missing/"
              "extreme, drop const/near-const); chronological 70/6/24 split"))


def build_mianyang():
    return _build_clean_large(
        "mianyang", ROOT / "06_MIANYANG" / "Mianyang.csv",
        time_col="时间", drop_cols=set(),
        sampling_seconds=SAMPLING_SECONDS["mianyang"],
        note=("Mianyang real water plant; unified clean_v2 (train-only "
              "bounds with std floor keeps sparse pump events intact); "
              "chronological 70/6/24 split"))


BUILDERS = {
    "psm": build_psm,
    "sml_machine-1-1": lambda: build_sml(["machine-1-1"]),
    "sml_machine-1-2": lambda: build_sml(["machine-1-2"]),
    "sml_machine-2-1": lambda: build_sml(["machine-2-1"]),
    "batadal": build_batadal,
    "leakdb_hanoi500": build_leakdb,
    "leakdb_hanoi1000": build_leakdb,
    "leakdb_net1": build_leakdb,
    "swat": build_swat_wadi,
    "wadi": build_swat_wadi,
    "wuhan": build_wuhan,
    "mianyang": build_mianyang,
}


def build(name: str, force: bool = False):
    if not force and (CACHE / name / "meta.json").exists():
        print(f"[skip] {name}: cached")
        return load(name)["meta"]
    meta = BUILDERS[name]()
    return meta if meta is not None else load(name)["meta"]


def build_all(names=None, force=False):
    names = names or DATASETS
    for name in names:
        build(name, force=force)
    print("[cache] done")


# ----------------------------------------------------------------------
# 读取与自检
# ----------------------------------------------------------------------
def load(name: str, cache_dir: Path | None = None) -> dict:
    d = Path(cache_dir) / name if cache_dir else CACHE / name
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return {
        "meta": meta,
        "train_X": np.load(d / "train_X.npy"),
        "val_X": np.load(d / "val_X.npy"),
        "val_y": np.load(d / "val_y.npy"),
        "test_X": np.load(d / "test_X.npy"),
        "test_y": np.load(d / "test_y.npy"),
        "scaler_mean": np.asarray(meta["scaler_mean"], dtype=np.float64),
        "scaler_scale": np.asarray(meta["scaler_scale"], dtype=np.float64),
        "train_std": np.asarray(meta["train_std"], dtype=np.float64),
        "sampling_seconds": int(meta["sampling_seconds"]),
        "gaps": meta.get("gaps", {"train": [], "val": [], "test": []}),
    }


def verify(name: str) -> bool:
    b = load(name)
    exp = EXPECTED[name]
    got = (b["train_X"].shape[1], len(b["train_X"]), len(b["val_X"]),
           len(b["test_X"]), int(b["val_y"].sum()), int(b["test_y"].sum()))
    if exp is None:
        print(f"[verify] {name:18s} OK (no expected tuple) got={got}")
        return True
    ok = got == exp
    print(f"[verify] {name:18s} {'OK' if ok else 'FAIL'} got={got} exp={exp}")
    return ok


# ----------------------------------------------------------------------
# 窗口 / 对齐 / 融合工具（两个包共用同一套语义）
# ----------------------------------------------------------------------
def valid_window_starts(n_total: int, span: int,
                        gap_positions=None) -> np.ndarray:
    """返回不跨越时间空档的窗口起始下标。

    span = seq_len + pred_len；空档位置 g 表示 split 内第 g 行与 g-1 行之间
    存在时间空档，窗口 [s, s+span-1] 跨空档当且仅当 s < g <= s+span-1。
    """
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


def sliding_view(X: np.ndarray, seq_len: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(X, seq_len, axis=0)


def win_mean(x, w=12):
    x = np.asarray(x, dtype=np.float64)
    return np.lib.stride_tricks.sliding_window_view(x, w).mean(axis=1)


def win_max(y, w=12):
    y = np.asarray(y, dtype=np.int8)
    return np.lib.stride_tricks.sliding_window_view(y, w).max(axis=1)


def align_eval(point_score, labels, lag=0, warmup=60, window=12):
    """12 步均值分数 + 12 步 max 标签，按 lag 对齐评估网格。

    lag=0  -> 复现 _prep_raw（score[60:], label[60:]）
    lag=59 -> 复现 _prep_tcn（score[1:], label[60:]）
    lag=60 -> 一步预测的修正对齐（score[0:], label[60:]）
    """
    s = win_mean(point_score, window)
    y = win_max(labels, window)
    s_off = max(int(warmup) - int(lag), 0)
    s = s[s_off:]
    y = y[int(warmup):]
    n = min(len(s), len(y))
    return s[:n], y[:n]


def normal_eval_scores(point_score, window=12):
    return win_mean(point_score, window)


def tail_z(x, ref, clip=8.0):
    """ECDF -> -log(1-p) -> z。单调、保尾、有界。"""
    ref = np.sort(np.asarray(ref, dtype=np.float64))
    n = max(len(ref), 1)
    p = np.searchsorted(ref, x, side="right") / (n + 1.0)
    p = np.clip(p, 1.0 / (2 * n), 1.0 - 1.0 / (2 * n))
    t = -np.log1p(-p)
    tref = -np.log1p(-np.clip(
        np.arange(1, n + 1) / (n + 1.0), 1e-12, 1 - 1e-12))
    mu, sd = float(tref.mean()), float(tref.std() or 1.0)
    return np.clip((t - mu) / sd, -clip, clip)


def clip_train(Xtr, *others, q=(0.001, 0.999)):
    lo = np.quantile(Xtr, q[0], axis=0)
    hi = np.quantile(Xtr, q[1], axis=0)
    return [np.clip(a, lo, hi) for a in (Xtr, *others)]


def minmax01(Xtr, *others):
    lo = np.asarray(Xtr).min(axis=0)
    hi = np.asarray(Xtr).max(axis=0)
    scale = np.maximum(hi - lo, 1e-6)
    return [np.clip((np.asarray(a) - lo) / scale, 0.0, 1.0)
            for a in (Xtr, *others)]


# ----------------------------------------------------------------------
# 清洗质量报告（裁剪比例 / 漂移统计）
# ----------------------------------------------------------------------
def compute_clip_drift_stats(name: str) -> dict:
    """基于 cache_clean 缓存计算输入裁剪比例与 train→test 分布漂移。

    裁剪界与 run.py::clip_train / data.py::clip_train 完全一致：
    训练段逐通道 0.1%/99.9% 分位。
    """
    d = CACHE / name
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    tr = np.load(d / "train_X.npy", mmap_mode="r")
    va = np.load(d / "val_X.npy", mmap_mode="r")
    te = np.load(d / "test_X.npy", mmap_mode="r")
    n_ch = tr.shape[1]
    lo = np.empty(n_ch, dtype=np.float32)
    hi = np.empty(n_ch, dtype=np.float32)
    for j in range(n_ch):
        col = np.asarray(tr[:, j])
        q = np.quantile(col, [0.001, 0.999])
        lo[j], hi[j] = q[0], q[1]

    def clip_ratio(arr, chunk=200000):
        n = len(arr)
        if n == 0:
            return 0.0
        cnt = 0
        for a in range(0, n, chunk):
            blk = np.asarray(arr[a:a + chunk])
            cnt += int(((blk < lo) | (blk > hi)).sum())
        return cnt / (n * n_ch) * 100.0

    stats = {
        "clipped_pct": {
            "train": clip_ratio(tr),
            "val": clip_ratio(va),
            "test": clip_ratio(te),
        }
    }
    # 标准化空间下 test 相对 train 的均值偏移与方差比
    s = np.zeros(n_ch, dtype=np.float64)
    ss = np.zeros(n_ch, dtype=np.float64)
    n = len(te)
    for a in range(0, n, 200000):
        blk = np.asarray(te[a:a + 200000], dtype=np.float64)
        s += blk.sum(axis=0)
        ss += (blk * blk).sum(axis=0)
    mean = s / max(n, 1)
    var = ss / max(n, 1) - mean * mean
    std = np.sqrt(np.maximum(var, 0.0))
    stats["test_abs_mean_shift"] = float(np.mean(np.abs(mean)))
    stats["test_std_ratio"] = float(np.mean(std))
    stats["test_max_abs_z"] = float(np.max(np.abs(np.asarray(te[:min(n, 200000)])))) \
        if n else 0.0
    return stats


def write_cleaning_report():
    """读取 cache_clean 全部 meta + 裁剪/漂移统计，输出 JSON 与 Markdown。"""
    rows = {}
    for name in DATASETS:
        p = CACHE / name / "meta.json"
        if not p.exists():
            continue
        meta = json.loads(p.read_text(encoding="utf-8"))
        stats = compute_clip_drift_stats(name)
        rows[name] = {"meta": meta, "stats": stats}
    (CACHE / "cleaning_report.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    L = []
    add = L.append
    add("# 数据清洗报告（clean_v2）")
    add("")
    add("- 新缓存目录：`forecasting/cache_clean/<dataset>/`（旧 `forecasting/cache/` "
        "与原始数据全部保留）")
    add("- 统一清洗规则：")
    add("  1. 时间戳排序 + 空档检测：相邻 Δt > 1.5×采样周期记为 gap；"
        "滑窗训练/评估自动跳过跨 gap 窗口（不删行/不重采样）。")
    add("  2. 缺失（NaN/±inf）：按列前向填充，前导缺失用训练段中位数回填，不删行。")
    add(f"  3. 删列：恒定列 train std <= {STRICT_CONST_STD}；"
        f"近恒定列 0 < train std <= {NEAR_CONST_REL}*|train mean|。")
    add(f"  4. 坏值：仅用训练段统计；连续通道用 "
        f"`median ± {OUTLIER_K:g}·max(q99.9-q0.1, 0.1|median|, 1e-6)`；"
        "稀疏/二值通道（众数占比≥99% 或不同取值≤2）用训练观测范围 "
        "`[min,max] ± 10·range`（保护泵启停等稀疏事件）；"
        "越界值按列前向填充（前导用训练段中位数）。")
    add("  5. StandardScaler 只用训练段拟合；评估输入仍按训练段 0.1%/99.9% 裁剪，"
        "评估目标保持清洗后原始值。")
    add("")
    add("## 1. 概览")
    add("")
    add("| 数据集 | C(原始→保留) | 删列(恒定/近恒定) | train | val | test | "
        "缺失单元(tr/va/te) | 坏值单元(tr/va/te) |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, r in rows.items():
        m = r["meta"]
        mc = m.get("missing_cells", {})
        oc = m.get("outlier_cells", {})
        add(f"| {name} | {m.get('raw_n_features', m['n_features'])}→"
            f"{m['n_features']} | "
            f"{len(m.get('dropped_constant_cols', []))}/"
            f"{len(m.get('dropped_near_constant_cols', []))} | "
            f"{m['train_rows']:,} | {m['val_rows']:,} | {m['test_rows']:,} | "
            f"{mc.get('train', 0)}/{mc.get('val', 0)}/{mc.get('test', 0)} | "
            f"{oc.get('train', 0)}/{oc.get('val', 0)}/{oc.get('test', 0)} |")
    add("")
    add("## 2. 时间空档（gap）")
    add("")
    add("| 数据集 | train gaps (max s) | val gaps (max s) | test gaps (max s) |")
    add("|---|---:|---:|---:|")
    for name, r in rows.items():
        gi = r["meta"].get("gap_info", {})

        def cell(sp):
            g = gi.get(sp, {"n_gaps": 0, "max_gap_seconds": 0.0})
            return f"{g['n_gaps']} ({g['max_gap_seconds']:.0f})"

        add(f"| {name} | {cell('train')} | {cell('val')} | {cell('test')} |")
    add("")
    add("## 3. 输入裁剪比例（训练段 0.1%/99.9% 分位）与 train→test 漂移")
    add("")
    add("| 数据集 | clip train% | clip val% | clip test% | "
        "test \\|mean shift\\| (σ) | test std ratio |")
    add("|---|---:|---:|---:|---:|---:|")
    for name, r in rows.items():
        st = r["stats"]
        c = st["clipped_pct"]
        add(f"| {name} | {c['train']:.3f} | {c['val']:.3f} | "
            f"{c['test']:.3f} | {st['test_abs_mean_shift']:.3f} | "
            f"{st['test_std_ratio']:.3f} |")
    add("")
    add("## 4. 删除列明细")
    add("")
    for name, r in rows.items():
        m = r["meta"]
        dc = m.get("dropped_constant_cols", [])
        dn = m.get("dropped_near_constant_cols", [])
        oc = m.get("outlier_cols", [])
        add(f"- **{name}**：恒定列 {len(dc)} 个"
            + (f"（{', '.join(dc[:8])}{'…' if len(dc) > 8 else ''}）" if dc else "")
            + f"；近恒定列 {len(dn)} 个"
            + (f"（{', '.join(dn[:8])}）" if dn else "")
            + f"；坏值涉及列 {len(oc)} 个"
            + (f"（{', '.join(oc[:8])}{'…' if len(oc) > 8 else ''}）" if oc else ""))
    md = "\n".join(L) + "\n"
    (CACHE / "CLEANING_REPORT.md").write_text(md, encoding="utf-8")
    print(f"[report] wrote {CACHE / 'CLEANING_REPORT.md'}")
    print(f"[report] wrote {CACHE / 'cleaning_report.json'}")
    return rows


def main():
    ap = argparse.ArgumentParser(description="build/verify clean_v2 caches")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    names = DATASETS if (not args.datasets or args.datasets == ["all"]) else args.datasets
    if args.verify:
        ok = all(verify(n) for n in names)
        raise SystemExit(0 if ok else 1)
    if args.report:
        write_cleaning_report()
        return
    build_all(names, force=args.force)
    ok = all(verify(n) for n in names)
    write_cleaning_report()
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
