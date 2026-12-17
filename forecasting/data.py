# -*- coding: utf-8 -*-
"""10 个 clean 多元数据集的预处理、缓存与窗口/对齐工具。

本文件在 ``forecasting/`` 与 ``anomaly_detection/`` 中各有一份完全相同的副本，
两个包互不 import。缓存写入本文件所在目录的 ``cache/<dataset>/``：

    train_X.npy [Ntr,C] float32   val_X.npy [Nv,C] float32
    val_y.npy   [Nv]   int8       test_X.npy [Nt,C] float32
    test_y.npy  [Nt]   int8       meta.json

与旧 ``models/common/multidataset.py`` 的协议一致：训练段只含正常；验证集取
测试段正例段的前 20%（Python round 银行家舍入）；StandardScaler 只在训练段拟合；
非 SWaT/WADI 删除训练段恒定列，SWaT/WADI 按 period 切分且不删列。

用法：
    python -I forecasting/data.py --datasets all --force
    python -I forecasting/data.py --verify
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(__file__).resolve().parent / "cache"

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
# (C, n_train, n_val, n_test, val_pos, test_pos) 用于构建后自检。
EXPECTED = {
    "psm": (25, 129784, 10464, 77377, 1190, 23191),
    "sml_machine-1-1": (30, 28479, 17517, 10962, 1100, 1594),
    "sml_machine-1-2": (33, 23694, 5491, 18203, 64, 478),
    "sml_machine-2-1": (33, 23693, 9386, 14308, 122, 1048),
    "batadal": (36, 8761, 1773, 2404, 42, 177),
    "leakdb_hanoi500": (97, 17520, 17219, 301, 158, 158),
    "leakdb_hanoi1000": (97, 17520, 15289, 2231, 192, 192),
    "leakdb_net1": (33, 17520, 9198, 8322, 453, 453),
    "swat": (45, 495000, 89983, 359936, 5187, 49434),
    "wadi": (98, 784571, 34560, 138241, 1501, 8476),
    # Wuhan/Mianyang 为无标签真实水厂数据，构建后由 _build_clean_large 填入；
    # 先置 None，verify() 会跳过 EXPECTED 为 None 的项。
    "wuhan": (114, 2125702, 182203, 728813, 0, 0),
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


def _persist(name: str, features: list[str], tr, va, te, yv, yt,
             scaler_mean, scaler_scale, train_std, note: str,
             raw_paths: list[str], split_idx=None, val_end=None):
    out = CACHE / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "train_X.npy", np.asarray(tr, dtype=np.float32))
    np.save(out / "val_X.npy", np.asarray(va, dtype=np.float32))
    np.save(out / "val_y.npy", np.asarray(yv, dtype=np.int8))
    np.save(out / "test_X.npy", np.asarray(te, dtype=np.float32))
    np.save(out / "test_y.npy", np.asarray(yt, dtype=np.int8))
    meta = {
        "name": name, "features": list(features),
        "n_features": len(features),
        "train_rows": int(len(tr)), "val_rows": int(len(va)),
        "test_rows": int(len(te)),
        "val_positives": int(np.asarray(yv).sum()),
        "test_positives": int(np.asarray(yt).sum()),
        "scaler_mean": np.asarray(scaler_mean, dtype=np.float64).tolist(),
        "scaler_scale": np.asarray(scaler_scale, dtype=np.float64).tolist(),
        "train_std": np.asarray(train_std, dtype=np.float64).tolist(),
        "sampling_seconds": int(SAMPLING_SECONDS[name]),
        "split_idx": split_idx, "val_end": val_end,
        "raw_paths": raw_paths, "note": note,
    }
    (out / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[cache] {name:18s} train={len(tr):>8,} val={len(va):>8,} "
          f"test={len(te):>8,} C={len(features):>3d} "
          f"pos={meta['val_positives']}/{meta['test_positives']}", flush=True)
    return meta


def _build_save(name: str, train_df: pd.DataFrame, test_df: pd.DataFrame,
                feature_cols: list[str], label_col: str, note: str,
                raw_paths: list[str]):
    """复现 models/common/multidataset.py::_save。"""
    feature_cols = [c for c in feature_cols
                    if c in train_df.columns and c in test_df.columns]
    train_raw = train_df[feature_cols].to_numpy(np.float64)
    test_raw = test_df[feature_cols].to_numpy(np.float64)
    y = test_df[label_col].to_numpy(np.int8)
    n_val = _split_val_boundary(y)

    keep = train_raw.std(axis=0) > 1e-12
    feature_cols = [c for c, k in zip(feature_cols, keep) if k]
    train_raw = train_raw[:, keep]
    test_raw = test_raw[:, keep]

    tr_raw = train_raw
    va_raw, te_raw = test_raw[:n_val], test_raw[n_val:]
    yv, yt = y[:n_val], y[n_val:]
    scaler = StandardScaler()
    tr = scaler.fit_transform(tr_raw)
    va = scaler.transform(va_raw)
    te = scaler.transform(te_raw)
    return _persist(name, feature_cols, tr, va, te, yv, yt,
                    scaler.mean_, scaler.scale_,
                    tr_raw.std(axis=0), note, raw_paths,
                    split_idx=None, val_end=n_val)


# ----------------------------------------------------------------------
# 10 个数据集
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
    tr = tr[feats].dropna()
    te = te.dropna(subset=feats)
    return _build_save("psm", tr, te, feats, "label",
                       "PSM train normal / test labeled; positives-segment split",
                       [str(base / "train.csv"), str(base / "test.csv"),
                        str(base / "test_label.csv")])


def build_sml(machines: list[str]):
    base = ROOT / "02_SML" / "OmniAnomaly-master" / "ServerMachineDataset"
    for m in machines:
        tr = pd.read_csv(base / "train" / f"{m}.txt", header=None)
        te = pd.read_csv(base / "test" / f"{m}.txt", header=None)
        lab = pd.read_csv(base / "test_label" / f"{m}.txt", header=None)
        feats = [f"f{i}" for i in range(tr.shape[1])]
        tr.columns = feats
        te.columns = feats
        te["label"] = lab.iloc[:, 0].to_numpy(np.int8)
        _build_save(f"sml_{m}", tr, te, feats, "label",
                    f"SML {m}; positional labels; constant columns dropped",
                    [str(base / "train" / f"{m}.txt"),
                     str(base / "test" / f"{m}.txt"),
                     str(base / "test_label" / f"{m}.txt")])


def build_batadal():
    path = ROOT / "03_BATADAL" / "BATADAL_all.csv"
    df = pd.read_csv(path)
    df["label"] = df["label"].fillna(0).astype(int)
    tr = df[df["subset"] == "train_normal_2014_2015"].copy()
    te = df[df["subset"] == "test_labeled_2016"].copy()
    feats = _num_cols(df, {"timestamp", "label", "subset"})
    return _build_save("batadal", tr, te, feats, "label",
                       "BATADAL 2014-2015 normal -> 2016 labeled; 2017 excluded",
                       [str(path)])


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
        _build_save(f"leakdb_{net}", tr, te, feats, "leak_label",
                    f"LeakDB {net}: {no_leak} -> {leak}; one-segment midpoint split",
                    [str(base / no_leak), str(base / leak)])


def _build_period(name: str, csv_path: Path):
    """SWaT/WADI：按 period 切分，不删恒定列。"""
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    sensor_cols = [c for c in df.columns
                   if c not in ("timestamp", "label", "period")]
    df["label"] = df["label"].astype(int)
    df[sensor_cols] = df[sensor_cols].ffill().fillna(0)
    attack_idx = df.index[df["period"].astype(str).str.lower() == "attack"]
    split_idx = int(attack_idx[0]) if len(attack_idx) else int(len(df) * 0.7)
    val_end = split_idx + int((len(df) - split_idx) * 0.20)
    tr_raw = df.iloc[:split_idx][sensor_cols].to_numpy(np.float64)
    va_raw = df.iloc[split_idx:val_end][sensor_cols].to_numpy(np.float64)
    te_raw = df.iloc[val_end:][sensor_cols].to_numpy(np.float64)
    yv = df.iloc[split_idx:val_end]["label"].to_numpy(np.int8)
    yt = df.iloc[val_end:]["label"].to_numpy(np.int8)
    scaler = StandardScaler()
    tr = scaler.fit_transform(tr_raw)
    va = scaler.transform(va_raw)
    te = scaler.transform(te_raw)
    return _persist(name, sensor_cols, tr, va, te, yv, yt,
                    scaler.mean_, scaler.scale_,
                    tr_raw.std(axis=0),
                    f"{name.upper()} period split; no constant-column drop",
                    [str(csv_path)], split_idx=split_idx, val_end=val_end)


def build_swat_wadi():
    _build_period("swat", ROOT / "08_SWaT" / "SWaT_all_1s.csv")
    _build_period("wadi", ROOT / "09_WADI" / "WADI_all_1s.csv")


def _find_first_long_nan_run(path, feature_cols, max_run=10,
                             chunksize=100000):
    """找到第一个连续缺失（任一路 NaN）超过 max_run 的起始行号。

    Wuhan 数据在 2026-07-16 后大量传感器停止上报（成片缺失），截断到完整
    数据段；不超过 max_run 的孤立缺失行在前向填充阶段处理。
    """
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


def _sample_column_bounds(path, feat, time_col, trim, chunksize=100000,
                          target=200000, k=1000.0):
    """用分块抽样估计每列鲁棒上下界，识别传感器坏值（如 -6e23、异常尖峰）。

    对每列取 0.1%/50%/99.9% 分位数，robust = max(q99.9-q0.1, 0.1*|median|, 1e-6)，
    超出 median ± k·robust 的单元视为坏值（k=1000 只命中极端垃圾值，不裁剪正常
    波动与合法阶跃）。返回 (lo, hi) 两个 float64 数组。
    """
    stride = max(1, trim // target)
    samples = []
    seen = 0
    reader = pd.read_csv(path, usecols=feat, chunksize=chunksize)
    for ch in reader:
        if seen >= trim:
            break
        if seen + len(ch) > trim:
            ch = ch.iloc[:trim - seen]
        arr = ch[feat].to_numpy(dtype=np.float32, na_value=np.nan)
        samples.append(arr[::stride])
        seen += len(arr)
    sample = np.concatenate(samples, axis=0)
    del samples
    q = np.nanpercentile(sample, [0.1, 50.0, 99.9], axis=0)
    del sample
    med = q[1]
    spread = q[2] - q[0]
    robust = np.maximum.reduce([spread, np.abs(med) * 0.1,
                                np.full_like(med, 1e-6)])
    return med - k * robust, med + k * robust


def _build_clean_large(name, path, time_col, drop_cols, sampling_seconds,
                       note, split_frac=0.7, max_nan_run=10,
                       chunksize=100000):
    """大体积无标签真实数据：流式读取 + 缺失/坏值清洗 + 时序切分缓存。

    与已有非 SWaT/WADI 数据集协议一致：删除训练段恒定列；StandardScaler 只在
    训练段拟合；按时间顺序切分。缺失段截断到第一个连续缺失段之前；孤立缺失
    与极端坏值（超出鲁棒界 k=1000 倍）用前向填充替换。无标签时 val_y/test_y
    全 0，验证/测试段取末尾 (1-split_frac) 部分的 20% 与 80%（与 SWaT/WADI
    的 split 后 20% 验证规则一致；split_frac 为复现工程选择）。
    """
    header = pd.read_csv(path, nrows=0).columns.tolist()
    drop = {time_col, *drop_cols}
    feat = [c for c in header if c not in drop]
    n_feat = len(feat)
    trim = _find_first_long_nan_run(path, feat, max_run=max_nan_run,
                                    chunksize=chunksize)
    lo, hi = _sample_column_bounds(path, feat, time_col, trim,
                                   chunksize=chunksize)
    out = CACHE / name
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "_raw.bin"
    split_idx = int(trim * split_frac)
    val_end = split_idx + int((trim - split_idx) * 0.2)
    raw = np.memmap(tmp, dtype=np.float32, mode="w+",
                    shape=(trim, n_feat))
    cnt = np.zeros(n_feat, dtype=np.int64)
    s = np.zeros(n_feat, dtype=np.float64)
    ss = np.zeros(n_feat, dtype=np.float64)
    last = np.zeros(n_feat, dtype=np.float32)
    n_outlier = np.zeros(n_feat, dtype=np.int64)
    n_missing = np.zeros(n_feat, dtype=np.int64)
    written = 0
    first_ts = last_ts = None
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
        arr = ch[feat].to_numpy(dtype=np.float32, na_value=np.nan)
        finite = np.isfinite(arr)
        nan_cell = ~finite
        out_cell = finite & ((arr < lo.astype(np.float32)) |
                             (arr > hi.astype(np.float32)))
        bad = nan_cell | out_cell
        n_missing += nan_cell.sum(axis=0)
        n_outlier += out_cell.sum(axis=0)
        if bad.any():
            # 逐列前向填充（结合跨 chunk 的 last），连续坏值沿用上一行填充值
            bad_rows = np.flatnonzero(bad.any(axis=1))
            for i in bad_rows:
                row = arr[i]
                bm = bad[i]
                prev = arr[i - 1] if i > 0 else last
                row[bm] = prev[bm]
                arr[i] = row
        last[:] = arr[-1]
        n = len(arr)
        raw[written:written + n] = arr
        m = max(0, min(n, split_idx - written))
        if m > 0:
            a = arr[:m].astype(np.float64)
            cnt += m
            s += a.sum(axis=0)
            ss += (a * a).sum(axis=0)
        written += n
    if written != trim:
        raise RuntimeError(f"{name}: wrote {written} != trim {trim}")
    raw.flush()
    del arr, ch, reader
    mean = s / np.maximum(cnt, 1)
    var = ss / np.maximum(cnt, 1) - mean * mean
    std = np.sqrt(np.maximum(var, 0.0))
    keep_idx = np.flatnonzero(std > 1e-12)
    feats = [feat[i] for i in keep_idx]
    n_kept = len(feats)
    # 按时间顺序流式写出标准化后的 train/val/test npy，避免额外大数组常驻内存
    for fn, a, b in [("train_X.npy", 0, split_idx),
                     ("val_X.npy", split_idx, val_end),
                     ("test_X.npy", val_end, trim)]:
        dest = np.lib.format.open_memmap(
            out / fn, mode="w+", dtype=np.float32, shape=(b - a, n_kept))
        for i in range(a, b, chunksize):
            j = min(b, i + chunksize)
            block = raw[i:j, keep_idx]
            block = (block - mean[keep_idx]) / std[keep_idx]
            dest[i - a:j - a] = block
        dest.flush()
        del dest
    np.save(out / "val_y.npy",
            np.zeros(val_end - split_idx, dtype=np.int8))
    np.save(out / "test_y.npy",
            np.zeros(trim - val_end, dtype=np.int8))
    keep_std = std[keep_idx]
    keep_mean = mean[keep_idx]
    meta = {
        "name": name, "features": feats, "n_features": n_kept,
        "train_rows": int(split_idx), "val_rows": int(val_end - split_idx),
        "test_rows": int(trim - val_end),
        "val_positives": 0, "test_positives": 0,
        "scaler_mean": keep_mean.tolist(),
        "scaler_scale": keep_std.tolist(),
        "train_std": keep_std.tolist(),
        "sampling_seconds": int(sampling_seconds),
        "split_idx": int(split_idx), "val_end": int(val_end),
        "raw_paths": [str(path)], "note": note,
        "time_first": first_ts, "time_last": last_ts,
        "dropped_constant_cols": [feat[i] for i in np.flatnonzero(
            std <= 1e-12)],
        "cleaned_missing_cells": int(n_missing.sum()),
        "cleaned_outlier_cells": int(n_outlier.sum()),
        "cleaned_outlier_cols": [feat[i] for i in np.flatnonzero(
            n_outlier > 0)],
    }
    (out / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    del raw
    tmp.unlink(missing_ok=True)
    print(f"[cache] {name:18s} train={meta['train_rows']:>8,} "
          f"val={meta['val_rows']:>8,} test={meta['test_rows']:>8,} "
          f"C={n_kept:>3d} (dropped {n_feat - n_kept} const) "
          f"time={first_ts}~{last_ts}", flush=True)
    return meta


def build_wuhan():
    return _build_clean_large(
        "wuhan", ROOT / "04_WUHAN" / "Wuhan.csv",
        time_col="F_DateTime", drop_cols={"F_TimeStamp"},
        sampling_seconds=SAMPLING_SECONDS["wuhan"],
        note=("Wuhan real water plant; truncate before first sustained NaN "
              "outage; drop train-constant cols; chronological 70/6/24 split"))


def build_mianyang():
    return _build_clean_large(
        "mianyang", ROOT / "06_MIANYANG" / "Mianyang.csv",
        time_col="时间", drop_cols=set(),
        sampling_seconds=SAMPLING_SECONDS["mianyang"],
        note=("Mianyang real water plant; drop train-constant cols; "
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
    # LeakDB/ SWaT 的 builder 一次写多个数据集：只在目标缺失或 force 时执行。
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


def main():
    ap = argparse.ArgumentParser(description="build/verify 10 clean caches")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    names = DATASETS if (not args.datasets or args.datasets == ["all"]) else args.datasets
    if args.verify:
        ok = all(verify(n) for n in names)
        raise SystemExit(0 if ok else 1)
    build_all(names, force=args.force)
    ok = all(verify(n) for n in names)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
