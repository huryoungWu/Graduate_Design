# -*- coding: utf-8 -*-
"""静态/动态阈值与检测指标。

mode 0 = 静态 Normal99（默认）；mode 1..6 = 因果动态方案：
1 raw rolling, 2 freeze, 3 normal buffer, 4 clip, 5 hysteresis, 6 fallback。
`window_h` ∈ {1,6,24}，按数据集采样率换算成点数：

    W = max(2, round(window_h * 3600 / sampling_seconds))
    min_periods = max(60, W//10)  if W >= 600 else max(2, W//10)

前一种情况与旧 SWaT/WADI/PSM/SML 实现一致；后一种只用于 BATADAL（1h）和
LeakDB（30min），避免滚动分位永远无法生效。所有动态方案只使用 t-1 及之前
的分数，热身阶段回退 Normal99。
"""
from __future__ import annotations

from collections import deque

import numpy as np
from sklearn.metrics import (average_precision_score,
                             precision_recall_fscore_support,
                             roc_auc_score)

MODES = {
    0: "static_normal99",
    1: "raw_rolling",
    2: "freeze",
    3: "normal_buffer",
    4: "clip",
    5: "hysteresis",
    6: "fallback",
}
WINDOW_H = (1, 6, 24)


# ----------------------------------------------------------------------
# 基础
# ----------------------------------------------------------------------
def normal99(normal_scores, q=0.99):
    return float(np.percentile(np.asarray(normal_scores, dtype=np.float64),
                               q * 100.0))


def window_points(window_h, sampling_seconds):
    W = max(2, int(round(float(window_h) * 3600.0 / float(sampling_seconds))))
    if W >= 600:
        minp = max(60, W // 10)
    else:
        minp = max(2, W // 10)
    return W, minp


def _rolling_base(scores, window, q, burn, min_periods):
    """r_t = Q_q({s_{t-W..t-1}})，NaN 回退 burn。返回 (r, valid)。"""
    import pandas as pd
    s = pd.Series(np.asarray(scores, dtype=np.float64))
    thr = s.shift(1).rolling(window=int(window),
                             min_periods=int(min_periods)).quantile(q)
    valid = thr.notna().to_numpy()
    return thr.fillna(burn).to_numpy(dtype=np.float64), valid


def point_adjust(labels, pred):
    labels = np.asarray(labels).astype(int)
    out = np.asarray(pred).astype(int).copy()
    edges = np.flatnonzero(np.diff(np.r_[0, labels, 0]))
    for s, e in zip(edges[::2], edges[1::2]):
        if out[s:e].any():
            out[s:e] = 1
    return out


def classification_metrics(y, scores, alarm):
    y = np.asarray(y).astype(int).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    a = np.asarray(alarm).astype(int).reshape(-1)
    p, r, f1, _ = precision_recall_fscore_support(
        y, a, average="binary", zero_division=0)
    neg = y == 0
    fpr = float(a[neg].mean()) if neg.any() else float("nan")
    auc = (float(roc_auc_score(y, s)) if len(np.unique(y)) > 1
           else float("nan"))
    prauc = (float(average_precision_score(y, s))
             if len(np.unique(y)) > 1 else float("nan"))
    pa = point_adjust(y, a)
    _, _, paf1, _ = precision_recall_fscore_support(
        y, pa, average="binary", zero_division=0)
    return {
        "P": float(p), "R": float(r), "F1": float(f1),
        "PA_F1": float(paf1), "AUC": auc, "PR_AUC": prauc, "FPR": fpr,
        "n": int(len(y)), "positives": int(y.sum()),
        "alarm_rate": float(a.mean()) if len(a) else float("nan"),
    }


def evaluate_threshold(y, scores, tau):
    return classification_metrics(y, scores, np.asarray(scores) > np.asarray(tau))


# ----------------------------------------------------------------------
# 阈值向量
# ----------------------------------------------------------------------
def compute_thresholds(scores, normal_scores, mode=0, window_h=1,
                       sampling_seconds=1, q=0.99):
    """返回 (tau, alarm, meta)。mode 5 的 alarm 是状态机输出。"""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    n = len(s)
    burn = normal99(normal_scores, q)
    meta = {"mode": int(mode), "mode_name": MODES.get(int(mode), "?"),
            "window_h": int(window_h), "q": float(q),
            "sampling_seconds": int(sampling_seconds), "burn_N99": burn,
            "effective_window_points": None, "min_periods": None,
            "warmup_frac": 0.0, "alarm_op": ">"}

    if mode == 0:
        tau = np.full(n, burn, dtype=np.float64)
        return tau, s > tau, meta

    W, minp = window_points(window_h, sampling_seconds)
    meta["effective_window_points"] = int(W)
    meta["min_periods"] = int(minp)
    r, valid = _rolling_base(s, W, q, burn, minp)
    meta["warmup_frac"] = float(1.0 - valid.mean()) if n else 0.0

    if mode == 1:
        tau = r
        return tau, s > tau, meta
    if mode == 2:
        tau = np.empty(n, dtype=np.float64)
        tau[0] = burn
        alarm = np.zeros(n, dtype=bool)
        prev = bool(s[0] > tau[0])
        alarm[0] = prev
        for t in range(1, n):
            if prev or s[t - 1] > burn:
                tau[t] = tau[t - 1]
            else:
                tau[t] = r[t]
            alarm[t] = bool(s[t] > tau[t])
            prev = alarm[t]
        return tau, alarm, meta
    if mode == 3:
        buf = deque(np.asarray(normal_scores, dtype=np.float64)[-W:].tolist(),
                    maxlen=int(W))
        tau = np.empty(n, dtype=np.float64)
        cur = burn
        for t in range(n):
            if t % 60 == 0:
                cur = float(np.quantile(np.asarray(buf), q))
            tau[t] = cur
            if s[t] < 0.5 * cur:
                buf.append(float(s[t]))
        return tau, s > tau, meta
    if mode == 4:
        tau = np.clip(r, 0.8 * burn, 2.0 * burn)
        return tau, s > tau, meta
    if mode == 6:
        tau = np.where(r > 2.0 * burn, burn, r)
        return tau, s > tau, meta
    if mode == 5:
        low = 0.8 * r
        alarm = np.zeros(n, dtype=bool)
        state = False
        for t in range(n):
            if not state and s[t] > r[t]:
                state = True
            elif state and s[t] < low[t]:
                state = False
            alarm[t] = state
        meta["alarm_op"] = "state"
        return r, alarm, meta
    raise ValueError(f"unknown mode: {mode}")


def evaluate_scheme(y, scores, normal_scores, mode=0, window_h=1,
                    sampling_seconds=1, q=0.99):
    tau, alarm, meta = compute_thresholds(
        scores, normal_scores, mode, window_h, sampling_seconds, q)
    met = classification_metrics(y, scores, alarm)
    met.update({
        "mode": int(mode), "mode_name": meta["mode_name"],
        "window_h": int(window_h),
        "window_points": meta["effective_window_points"],
        "min_periods": meta["min_periods"],
        "warmup_frac": meta["warmup_frac"],
        "burn_N99": meta["burn_N99"],
        "thr_median": float(np.median(tau)),
        "thr_min": float(np.min(tau)),
        "thr_max": float(np.max(tau)),
    })
    return met


def threshold_suite(y_val, sv, y_test, st, normal_scores, sampling_seconds=1,
                    q=0.99):
    """static + 18 个动态方案（mode 1..6 × 1/6/24h）。"""
    rows = [evaluate_scheme(y_test, st, normal_scores, 0, 1,
                            sampling_seconds, q)]
    for mode in range(1, 7):
        for wh in WINDOW_H:
            rows.append(evaluate_scheme(y_test, st, normal_scores, mode, wh,
                                        sampling_seconds, q))
    return rows


def select_on_validation(y_val, sv, normal_scores, sampling_seconds=1,
                         q=0.99):
    """在验证集上按 (F1, PA-F1) 选动态方案；不使用测试标签。"""
    best = None
    for mode in range(1, 7):
        for wh in WINDOW_H:
            met = evaluate_scheme(y_val, sv, normal_scores, mode, wh,
                                  sampling_seconds, q)
            cand = (met["F1"], met["PA_F1"], f"{mode}:{wh}")
            if best is None or cand > best[0]:
                best = (cand, mode, wh)
    return best[1], best[2]


def oracle_on_test(y_test, st, normal_scores, sampling_seconds=1, q=0.99):
    """测试集上按 F1 选动态方案（只作上界，不可部署）。"""
    best = None
    for mode in range(1, 7):
        for wh in WINDOW_H:
            met = evaluate_scheme(y_test, st, normal_scores, mode, wh,
                                  sampling_seconds, q)
            cand = (met["F1"], met["PA_F1"], mode, wh)
            if best is None or cand > best[0]:
                best = (cand, mode, wh)
    return best[1], best[2]


def robustness_stats(rows):
    """动态行的 F1 分布、F1@FPR≤5%、保护方案 vs raw。"""
    dyn = [r for r in rows if r["mode"] != 0]
    f1 = np.array([r["F1"] for r in dyn], dtype=float)
    ok = [r for r in dyn if np.isfinite(r["FPR"]) and r["FPR"] <= 0.05]
    raw = [r["F1"] for r in dyn if r["mode"] == 1]
    prot = [r["F1"] for r in dyn if r["mode"] != 1]
    return {
        "f1_min": float(np.nanmin(f1)),
        "f1_max": float(np.nanmax(f1)),
        "f1_mean": float(np.nanmean(f1)),
        "f1_std": float(np.nanstd(f1)),
        "f1_at_fpr5": float(max([r["F1"] for r in ok], default=np.nan)),
        "best_raw_f1": float(max(raw, default=np.nan)),
        "best_protected_f1": float(max(prot, default=np.nan)),
        "protection_gain": (float(max(prot, default=np.nan)
                                  - max(raw, default=np.nan))),
    }
