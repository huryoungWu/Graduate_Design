# -*- coding: utf-8 -*-
"""独立脚本：为 7 个数据集单独实现 ARIMA 与 XGBoost 基线并输出可直接汇总的 metrics.json。

目标数据集（与 H60_模型改进汇报_7数据集.md 一致）：
    leakdb_hanoi1000, leakdb_net1, mianyang, psm, swat, wadi, wuhan

设计说明（不改动任何原有文件，全部结果写到新的输出目录）：
- 只读取本地 forecasting/cache_clean 缓存，完全离线；
- 按与现有预测实验相同的 L=60、H=60、direct/rolling 评估口径评估：
    * direct：用测试输入窗口 X_test[s:s+L] 预测未来 H 步；
    * rolling：一步模型递推 H 步；
- ARIMA：每个通道独立拟合 ARIMA(p,d,q)（默认 (1,1,1)），
    直接/滚动均使用该拟合模型的多步预测（ARIMA 的多步最优预测等价于递推一步预测）；
    默认只用训练段最后 --arima-max-train 个点拟合（默认 50000，设为 0 表示全训练段，
    全量拟合会明显更慢）；用状态空间预测状态一次性计算所有评估窗口的 H 步预测；
- XGBoost：每个通道独立建模（输入该通道过去 L=60 步，输出未来 H=60 步；direct 用
    `multi_strategy='multi_output_tree'`；rolling 用单输出一步模型递推 H 步）；
- 输入/目标预处理、测试窗口抽样（等间距最多 5000 个窗口）、扰动鲁棒性条件
    （noise 0.01/0.05、missing 5%/10%）都与现有 run_horizon_sweep.py 一致；
- 指标计算复用 run_mape_sensitivity.py 的 physical_metrics_variants，保证与报告口径一致。

输出：
    <out-root>/<mode>/<model>/<dataset>/H60/metrics.json
    默认 out-root = forecasting/results_arima_xgb_7datasets
可用 entropy_ranking.load_entries 直接读取，后续由报告生成脚本合并进 7 数据集汇报。

快速烟测（少量通道/单数据集请用 --datasets 等过滤；完整运行预计 1~2 小时）：
    D:\\Python\\python.exe -X utf8 run_arima_xgboost_7datasets.py --list-only
    D:\\Python\\python.exe -X utf8 run_arima_xgboost_7datasets.py --models xgboost --datasets "[psm]" --mode direct
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FORECASTING = (HERE / "forecasting") if (HERE / "forecasting" / "data.py").exists() else HERE
for _p in (HERE, FORECASTING):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import data as D  # noqa: E402
import models as M  # noqa: E402

DEFAULT_DATASETS = [
    "leakdb_hanoi1000", "leakdb_net1", "mianyang", "psm",
    "swat", "wadi", "wuhan",
]
DEFAULT_OUT = HERE / "forecasting" / "results_arima_xgb_7datasets"
ROBUST_CONDS = [
    ("noise_0.01", "noise", 0.01),
    ("noise_0.05", "noise", 0.05),
    ("missing_0.05", "missing", 0.05),
    ("missing_0.10", "missing", 0.10),
]


def parse_list_arg(values, name):
    if values is None:
        return []
    out = []
    for raw in values:
        s = str(raw).strip()
        if s.startswith("["):
            s = s[1:]
        if s.endswith("]"):
            s = s[:-1]
        for tok in s.replace(";", ",").split(","):
            tok = tok.strip().strip("'\"").strip()
            if tok:
                out.append(tok)
    if not out:
        raise SystemExit(f"--{name} 不能为空")
    return out


def resolve_datasets(values):
    if not values:
        return list(DEFAULT_DATASETS)
    out = []
    for t in parse_list_arg(values, "datasets"):
        if t.lower() == "all":
            return list(DEFAULT_DATASETS)
        if t not in DEFAULT_DATASETS:
            raise SystemExit(f"未知数据集 {t!r}; 可选: {', '.join(DEFAULT_DATASETS)}")
        if t not in out:
            out.append(t)
    return out


def resolve_models(values):
    if not values:
        return ["arima", "xgboost"]
    out = []
    for t in parse_list_arg(values, "models"):
        k = t.lower()
        if k == "all" or k == "both":
            return ["arima", "xgboost"]
        if k not in ("arima", "xgboost"):
            raise SystemExit(f"未知模型 {t!r}; 可选 arima / xgboost / both")
        if k not in out:
            out.append(k)
    return out


def resolve_modes(values):
    if not values:
        return ["direct", "rolling"]
    out = []
    for t in parse_list_arg(values, "mode"):
        k = t.lower()
        if k in ("both", "all"):
            return ["direct", "rolling"]
        if k not in ("direct", "rolling"):
            raise SystemExit(f"未知模式 {t!r}; 可选 direct / rolling / both")
        if k not in out:
            out.append(k)
    return out


def out_path(out_root, mode, model, dataset, horizon):
    return (Path(out_root) / mode / model / dataset / f"H{horizon}"
            / "metrics.json")


# ----------------------------------------------------------------------
# 与现有预测流程一致的测试窗口/扰动准备
# ----------------------------------------------------------------------
def eval_window_starts(n_rows, L, H, max_windows, gaps):
    starts = M._valid_window_starts(int(n_rows), int(L) + int(H), gaps)
    n = len(starts)
    if n <= 0:
        return np.zeros(0, dtype=np.int64)
    if max_windows is not None and n > int(max_windows):
        pick = np.unique(np.linspace(0, n - 1, int(max_windows)).astype(np.int64))
        starts = starts[pick]
    return starts


def make_perturbed_conditions(Xt_c, seed):
    """与 run.py::run_one 完全一致的 4 个输入扰动（键名/随机种子/类型一致）。"""
    conds = {"clean": Xt_c}
    for ci, (cname, kind, level) in enumerate(ROBUST_CONDS):
        r2 = np.random.RandomState(seed + 101 * (ci + 1))
        if kind == "noise":
            Xp = Xt_c + r2.normal(0, level, Xt_c.shape)
            Xp = Xp.astype(Xt_c.dtype)
        else:
            mask = r2.rand(*Xt_c.shape) < level
            Xp = Xt_c.copy()
            Xp[mask] = 0.0
        conds[cname] = Xp
    return conds


def target_windows(X_test, starts, L, H):
    """返回 [M,H,C] 标准化目标窗口（不裁剪，和 run.py 目标一致）。"""
    idx = starts[:, None] + int(L) + np.arange(int(H))[None, :]
    return np.asarray(X_test[idx], dtype=np.float32)


def mae_only(true_z, pred_z, mean, scale, exclude_idx=None):
    """只在有效通道上计算 MAE（与 run.py::phys_metrics 的 MAE 口径一致）。"""
    m, h, c = true_z.shape
    mae_sum = 0.0
    valid = 0
    exclude_set = {int(j) for j in (exclude_idx or ())}
    for j in range(c):
        if j in exclude_set:
            continue
        yj = (true_z[:, :, j].astype(np.float64).ravel() * float(scale[j])
              + float(mean[j]))
        ay = np.abs(yj)
        sc = float(np.percentile(ay, 99))
        if not math.isfinite(sc) or sc <= 1e-8:
            continue
        mask = ay > 0.01 * sc
        if int(mask.sum()) < max(30, 0.2 * len(yj)):
            continue
        pj = (pred_z[:, :, j].astype(np.float64).ravel() * float(scale[j])
              + float(mean[j]))
        mae_sum += float(np.mean(np.abs(pj - yj)))
        valid += 1
    return mae_sum / valid if valid else float("nan")




# ----------------------------------------------------------------------
# 与 run_mape_sensitivity.py / run.py 完全一致的指标变体计算（内联，保持脚本独立）
# ----------------------------------------------------------------------
def _pct(xs, q):
    s = sorted(float(x) for x in xs)
    if not s:
        return float("nan")
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _mean(xs):
    return (sum(xs) / len(xs)) if xs else float("nan")


def _median(xs):
    return _pct(xs, 0.5)


def physical_metrics_variants(true_z, pred_z, mean, scale, train_std,
                              amp_frac=0.10, exclude_idx=None):
    true_z = np.asarray(true_z)
    pred_z = np.asarray(pred_z)
    n, h, c = true_z.shape if true_z.ndim == 3 else (0, 0, 0)
    keys = [
        "mae", "rmse", "mape", "p95_ape", "er5_pct",
        "mape_m5", "p95_ape_m5", "er5_pct_m5",
        "mape_m10", "p95_ape_m10", "er5_pct_m10",
        "mape_amp", "p95_ape_amp", "er5_pct_amp",
        "retain_points_1", "retain_points_5", "retain_points_10",
        "retain_points_amp",
    ]
    res = {k: float("nan") for k in keys}
    res.update({
        "n_points": int(n * h), "n_channels_total": int(c),
        "n_channels_valid": 0, "n_channels_excluded": int(c),
        "n_channels_amp": 0, "amp_frac": float(amp_frac),
        "nonfinite": False,
    })
    if n <= 0 or c <= 0:
        return res
    if not (np.isfinite(true_z).all() and np.isfinite(pred_z).all()):
        res["nonfinite"] = True
        return res
    mean = np.asarray(mean, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64)
    exclude_set = {int(j) for j in (exclude_idx or ())}
    stats = []
    med_abs_list = []
    for j in range(c):
        if j in exclude_set:
            stats.append((j, float("nan"), float("nan"), False))
            continue
        yj = (true_z[:, :, j].astype(np.float64).ravel() * scale[j] + mean[j])
        abs_y = np.abs(yj)
        sc = float(np.percentile(abs_y, 99))
        if not np.isfinite(sc) or sc <= 1e-8:
            stats.append((j, sc, float("nan"), False))
            continue
        mask1 = abs_y > 0.01 * sc
        ok = int(mask1.sum()) >= max(30, 0.2 * len(yj))
        med_abs = float(np.median(abs_y))
        stats.append((j, sc, med_abs, ok))
        if ok:
            med_abs_list.append(med_abs)
    global_med = _median(med_abs_list)

    mae_sum = rmse_sum = 0.0
    valid = excluded = 0
    mapes, p95s, er5s = [], [], []
    mapes5, p95s5, er5s5 = [], [], []
    mapes10, p95s10, er5s10 = [], [], []
    amp_mape, amp_p95, amp_er5 = [], [], []
    valid_pts = keep1 = keep5 = keep10 = 0
    amp_pts = amp_keep1 = 0
    for j, sc, med_abs, ok in stats:
        if not ok:
            excluded += 1
            continue
        valid += 1
        yj = (true_z[:, :, j].astype(np.float64).ravel() * scale[j] + mean[j])
        pj = (pred_z[:, :, j].astype(np.float64).ravel() * scale[j] + mean[j])
        abs_y = np.abs(yj)
        ad = np.abs(pj - yj)
        d = pj - yj
        mae_sum += float(ad.mean())
        rmse_sum += float(math.sqrt(float(np.dot(d, d)) / len(d)))
        mask1 = abs_y > 0.01 * sc
        valid_pts += len(yj)
        keep1 += int(mask1.sum())
        ape1 = 100.0 * ad[mask1] / abs_y[mask1]
        mapes.append(float(ape1.mean()))
        p95s.append(float(np.percentile(ape1, 95)))
        er5s.append(float(np.mean(ape1 > 5.0) * 100.0))
        mask5 = abs_y > 0.05 * sc
        keep5 += int(mask5.sum())
        if mask5.any():
            ape5 = 100.0 * ad[mask5] / abs_y[mask5]
            mapes5.append(float(ape5.mean()))
            p95s5.append(float(np.percentile(ape5, 95)))
            er5s5.append(float(np.mean(ape5 > 5.0) * 100.0))
        mask10 = abs_y > 0.10 * sc
        keep10 += int(mask10.sum())
        if mask10.any():
            ape10 = 100.0 * ad[mask10] / abs_y[mask10]
            mapes10.append(float(ape10.mean()))
            p95s10.append(float(np.percentile(ape10, 95)))
            er5s10.append(float(np.mean(ape10 > 5.0) * 100.0))
        cond_self = (np.isfinite(med_abs) and np.isfinite(sc)
                     and med_abs >= amp_frac * sc)
        cond_global = (np.isfinite(med_abs) and np.isfinite(global_med)
                       and med_abs >= amp_frac * global_med)
        if cond_self and cond_global:
            amp_mape.append(float(ape1.mean()))
            amp_p95.append(float(np.percentile(ape1, 95)))
            amp_er5.append(float(np.mean(ape1 > 5.0) * 100.0))
            amp_pts += len(yj)
            amp_keep1 += int(mask1.sum())
    res.update({
        "mae": mae_sum / valid if valid else float("nan"),
        "rmse": rmse_sum / valid if valid else float("nan"),
        "mape": _mean(mapes), "p95_ape": _mean(p95s), "er5_pct": _mean(er5s),
        "mape_m5": _mean(mapes5), "p95_ape_m5": _mean(p95s5), "er5_pct_m5": _mean(er5s5),
        "mape_m10": _mean(mapes10), "p95_ape_m10": _mean(p95s10), "er5_pct_m10": _mean(er5s10),
        "mape_amp": _mean(amp_mape), "p95_ape_amp": _mean(amp_p95), "er5_pct_amp": _mean(amp_er5),
        "n_channels_total": int(c), "n_channels_valid": int(valid),
        "n_channels_excluded": int(excluded), "n_channels_amp": len(amp_mape),
        "retain_points_1": keep1 / valid_pts if valid_pts else float("nan"),
        "retain_points_5": keep5 / valid_pts if valid_pts else float("nan"),
        "retain_points_10": keep10 / valid_pts if valid_pts else float("nan"),
        "retain_points_amp": (amp_keep1 / amp_pts if amp_pts else float("nan")),
    })
    return res

def metrics_from_pred(true_z, pred_z, b, amp_frac, with_variants=True, exclude_idx=None):
    if exclude_idx is None:
        exclude_idx = D.integral_channel_indices(
            (b.get("meta") or {}).get("name", ""),
            (b.get("meta") or {}).get("features") or [])
    if with_variants:
        met = physical_metrics_variants(
            true_z, pred_z, b["scaler_mean"], b["scaler_scale"],
            b["train_std"], amp_frac=amp_frac, exclude_idx=exclude_idx)
        keep = [
            "mae", "rmse", "mape", "p95_ape", "er5_pct",
            "mape_m5", "p95_ape_m5", "er5_pct_m5",
            "mape_m10", "p95_ape_m10", "er5_pct_m10",
            "mape_amp", "p95_ape_amp", "er5_pct_amp",
            "retain_points_1", "retain_points_5", "retain_points_10",
            "retain_points_amp", "n_channels_valid", "n_channels_amp",
            "n_channels_total", "nonfinite",
        ]
        return {k: met.get(k) for k in keep}
    return {"mae": mae_only(true_z, pred_z, b["scaler_mean"], b["scaler_scale"], exclude_idx=exclude_idx)}


# ----------------------------------------------------------------------
# ARIMA
# ----------------------------------------------------------------------
def run_arima_dataset(dataset, args):
    """返回 dict(metrics=..., params=..., latency_ms=...)。direct/rolling 预测相同。"""
    from statsmodels.tsa.arima.model import ARIMA
    import warnings
    warnings.filterwarnings("ignore")

    b = D.load(dataset)
    L, H = int(args.seq_len), int(args.horizon)
    gaps = b.get("gaps") or {"train": [], "val": [], "test": []}
    if args.no_input_clip:
        Xtr_c, Xt_c = b["train_X"], b["test_X"]
    else:
        Xtr_c, Xt_c = D.clip_train(b["train_X"], b["test_X"])
    starts = eval_window_starts(len(b["test_X"]), L, H,
                                args.eval_max_windows, gaps.get("test"))
    if len(starts) == 0:
        raise RuntimeError(f"{dataset}: no valid test windows")
    Mnum = len(starts)
    C = int(Xt_c.shape[1])
    true_z = target_windows(b["test_X"], starts, L, H)
    conds = make_perturbed_conditions(Xt_c, args.seed)
    preds = {k: np.empty((Mnum, H, C), dtype=np.float32) for k in conds}
    order = tuple(int(x) for x in args.arima_order.split(","))
    max_train = int(args.arima_max_train)

    params_total = 0
    lat_ops = []
    fallback = 0
    for j in range(C):
        ytrain = np.asarray(Xtr_c[:, j], dtype=np.float64)
        if max_train > 0 and len(ytrain) > max_train:
            ytrain = ytrain[-max_train:]
        try:
            res = ARIMA(ytrain, order=order).fit()
        except Exception:  # noqa: BLE001
            try:
                res = ARIMA(ytrain, order=(1, 1, 0)).fit()
                fallback += 1
            except Exception:  # noqa: BLE001
                fallback += 1
                last = float(ytrain[-1]) if len(ytrain) else 0.0
                for cname in conds:
                    preds[cname][:, :, j] = last
                continue
        params_total += int(len(res.params))
        first = True
        for cname, Xser in conds.items():
            full = np.concatenate([ytrain, np.asarray(Xser[:, j], dtype=np.float64)])
            rf = res.apply(full)
            fr = rf.filter_results
            if first:
                Z = np.asarray(fr.design[:, :, 0])  # (1,k)
                T = np.asarray(fr.transition[:, :, 0])  # (k,k)
                c0 = np.asarray(fr.obs_intercept)[:, 0]  # (1,)
                first = False
            # 预测起点：输入窗口最后一点 = start+L-1；predicted_state[:, origin+1]
            idx = len(ytrain) + starts + L
            state = np.asarray(rf.predicted_state[:, idx], dtype=np.float64)
            if lat_ops:
                # 仅保存第 0 个通道的状态做延迟估算（形状与其他通道相同）
                pass
            st = state
            for h in range(H):
                preds[cname][:, h, j] = (c0 + Z @ st).reshape(-1).astype(np.float32)
                st = T @ st
            if cname == "clean":
                lat_ops.append((Z, T, c0, state[:, :1].copy()))

    exclude_idx = D.integral_channel_indices(
        (b.get("meta") or {}).get("name", ""),
        (b.get("meta") or {}).get("features") or [])
    met_clean = metrics_from_pred(true_z, preds["clean"], b, args.amp_frac)
    rob = {}
    for cname in [c[0] for c in ROBUST_CONDS]:
        rob[cname] = {"mae": mae_only(true_z, preds[cname],
                                      b["scaler_mean"], b["scaler_scale"],
                                      exclude_idx=exclude_idx)}

    # 延迟估算：单窗口 H 步 ARIMA 状态递推（各通道串行）中位耗时
    lat_ms = float("nan")
    if lat_ops:
        reps = 20
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            for Z, T, c0, state1 in lat_ops:
                st = state1
                for _h in range(H):
                    _ = c0 + Z @ st
                    st = T @ st
            times.append((time.perf_counter() - t0) * 1000.0)
        lat_ms = float(np.median(times))
    return {
        "test": met_clean,
        "robustness": rob,
        "params": int(params_total),
        "latency_ms": lat_ms,
        "fallback_channels": fallback,
    }


# ----------------------------------------------------------------------
# XGBoost（每个通道独立，直接多输出 / 一步递推）
# ----------------------------------------------------------------------
def _xgb_params_count(model):
    try:
        dump = model.get_booster().get_dump(dump_format="json")
        return int(sum(str(tree).count('"nodeid"') for tree in dump))
    except Exception:  # noqa: BLE001
        return 0


def run_xgb_dataset(dataset, mode, args):
    import xgboost as xgb

    b = D.load(dataset)
    L, H = int(args.seq_len), int(args.horizon)
    gaps = b.get("gaps") or {"train": [], "val": [], "test": []}
    if args.no_input_clip:
        Xtr_c, Xt_c = b["train_X"], b["test_X"]
    else:
        Xtr_c, Xt_c = D.clip_train(b["train_X"], b["test_X"])
    starts_eval = eval_window_starts(len(b["test_X"]), L, H,
                                     args.eval_max_windows, gaps.get("test"))
    if len(starts_eval) == 0:
        raise RuntimeError(f"{dataset}: no valid test windows")
    Mnum = len(starts_eval)
    C = int(Xt_c.shape[1])
    true_z = target_windows(b["test_X"], starts_eval, L, H)
    conds = make_perturbed_conditions(Xt_c, args.seed)
    preds = {k: np.empty((Mnum, H, C), dtype=np.float32) for k in conds}

    span_tr = L + (H if mode == "direct" else 1)
    starts_tr_all = M._valid_window_starts(len(Xtr_c), span_tr, gaps.get("train"))
    if len(starts_tr_all) == 0:
        raise RuntimeError(f"{dataset}: no valid train windows")
    max_tr = int(args.xgb_max_train_windows)
    if max_tr > 0 and len(starts_tr_all) > max_tr:
        pick = np.unique(np.linspace(0, len(starts_tr_all) - 1, max_tr).astype(np.int64))
        starts_tr = starts_tr_all[pick]
    else:
        starts_tr = starts_tr_all
    idx_feat = starts_tr[:, None] + np.arange(L)[None, :]

    params_total = 0
    lat_samples = []
    for j in range(C):
        Xtr_j = np.asarray(Xtr_c[idx_feat, j], dtype=np.float32)  # [Ntr,L]
        if mode == "direct":
            idx_y = starts_tr[:, None] + L + np.arange(H)[None, :]
            Ytr_j = np.asarray(Xtr_c[idx_y, j], dtype=np.float32)  # [Ntr,H]
            kw = dict(
                objective="reg:squarederror", tree_method="hist",
                n_estimators=int(args.xgb_direct_trees), max_depth=4,
                learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                max_bin=128, n_jobs=int(args.xgb_n_jobs),
                random_state=int(args.seed), verbosity=0,
                multi_strategy="multi_output_tree",
            )
            model = xgb.XGBRegressor(**kw)
            model.fit(Xtr_j, Ytr_j)
            booster = model.get_booster()
            for cname, Xser in conds.items():
                Xte_j = np.asarray(
                    Xser[starts_eval[:, None] + np.arange(L)[None, :], j],
                    dtype=np.float32)
                preds[cname][:, :, j] = np.asarray(
                    booster.inplace_predict(Xte_j), dtype=np.float32).reshape(Mnum, H)
            x_one = Xtr_j[:1]
        else:
            ytr_j = np.asarray(Xtr_c[starts_tr + L, j], dtype=np.float32)
            kw = dict(
                objective="reg:squarederror", tree_method="hist",
                n_estimators=int(args.xgb_roll_trees), max_depth=4,
                learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                max_bin=128, n_jobs=int(args.xgb_n_jobs),
                random_state=int(args.seed), verbosity=0,
            )
            model = xgb.XGBRegressor(**kw)
            model.fit(Xtr_j, ytr_j)
            booster = model.get_booster()
            for cname, Xser in conds.items():
                cur = np.array(
                    Xser[starts_eval[:, None] + np.arange(L)[None, :], j],
                    dtype=np.float32, copy=True)
                for h in range(H):
                    nxt = np.asarray(
                        booster.inplace_predict(cur), dtype=np.float32).reshape(Mnum)
                    preds[cname][:, h, j] = nxt
                    cur[:, :-1] = cur[:, 1:]
                    cur[:, -1] = nxt
            x_one = Xtr_j[:1]
        params_total += _xgb_params_count(model)
        # 延迟：单窗口预测耗时（direct: H 步一次；rolling: 一步前向）
        if j < min(C, 8):
            t0 = time.perf_counter()
            nrep = 5
            for _ in range(nrep):
                _ = booster.inplace_predict(np.asarray(x_one, dtype=np.float32))
            lat_samples.append((time.perf_counter() - t0) * 1000.0 / nrep)
    # 延迟按通道均值×C 估算单窗口全通道耗时
    lat_ms = float(np.mean(lat_samples) * C) if lat_samples else float("nan")

    exclude_idx = D.integral_channel_indices(
        (b.get("meta") or {}).get("name", ""),
        (b.get("meta") or {}).get("features") or [])
    met_clean = metrics_from_pred(true_z, preds["clean"], b, args.amp_frac)
    rob = {}
    for cname in [c[0] for c in ROBUST_CONDS]:
        rob[cname] = {"mae": mae_only(true_z, preds[cname],
                                      b["scaler_mean"], b["scaler_scale"],
                                      exclude_idx=exclude_idx)}
    return {
        "test": met_clean,
        "robustness": rob,
        "params": int(params_total),
        "latency_ms": lat_ms,
    }


# ----------------------------------------------------------------------
# 主程序
# ----------------------------------------------------------------------
def save_record(out_root, mode, model, dataset, horizon, payload, args):
    p = out_path(out_root, mode, model, dataset, horizon)
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "schema": "arima_xgb/1",
        "status": "ok",
        "mode": mode,
        "model": model,
        "dataset": dataset,
        "horizon": int(horizon),
        "metrics": {
            "test": payload["test"],
            "robustness": payload["robustness"],
        },
        "training": {"params": int(payload["params"])},
        "latency": {"median_ms": float(payload["latency_ms"])},
        "config": {
            "seq_len": args.seq_len, "horizon": args.horizon,
            "eval_max_windows": args.eval_max_windows,
            "seed": args.seed, "amp_frac": args.amp_frac,
            "arima_order": args.arima_order,
            "arima_max_train": args.arima_max_train,
            "xgb_max_train_windows": args.xgb_max_train_windows,
            "xgb_direct_trees": args.xgb_direct_trees,
            "xgb_roll_trees": args.xgb_roll_trees,
        },
    }
    p.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] {model} {mode} {dataset} H={horizon} "
          f"MAE={payload['test']['mae']:.4g} MAPE={payload['test']['mape']:.4g} "
          f"P95={payload['test']['p95_ape']:.4g} ER5={payload['test']['er5_pct']:.4g} "
          f"params={payload['params']} lat={payload['latency_ms']:.3f}ms",
          flush=True)


def main():
    ap = argparse.ArgumentParser(
        description="7 数据集 ARIMA / XGBoost 基线（独立离线脚本，输出 metrics.json）")
    ap.add_argument("--datasets", nargs="+", default=None,
                    help='默认 7 数据集；例："[psm,swat]"')
    ap.add_argument("--models", nargs="+", default=None,
                    help="arima / xgboost / both（默认 both）")
    ap.add_argument("--mode", nargs="+", default=None,
                    help="direct / rolling / both（默认 both）")
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--seq-len", type=int, default=60)
    ap.add_argument("--eval-max-windows", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--amp-frac", type=float, default=0.10)
    ap.add_argument("--arima-order", default="1,1,1",
                    help="ARIMA(p,d,q), 默认 1,1,1")
    ap.add_argument("--arima-max-train", type=int, default=50000,
                    help="每通道只用训练段最后 N 个点拟合 ARIMA；0=全部训练段（很慢）")
    ap.add_argument("--xgb-max-train-windows", type=int, default=2000,
                    help="每通道 XGBoost 最多使用的训练窗口数（等间距抽样），0=全部")
    ap.add_argument("--xgb-direct-trees", type=int, default=30,
                    help="direct XGBoost 多输出树数量（默认 30）")
    ap.add_argument("--xgb-roll-trees", type=int, default=100,
                    help="rolling XGBoost 单输出树数量（默认 100）")
    ap.add_argument("--xgb-n-jobs", type=int, default=8,
                    help="XGBoost 线程数（默认 8，可按 CPU 核数调整）")
    ap.add_argument("--no-input-clip", action="store_true")
    ap.add_argument("--out-root", default=str(DEFAULT_OUT))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list-only", action="store_true")
    args = ap.parse_args()

    datasets = resolve_datasets(args.datasets)
    models = resolve_models(args.models)
    modes = resolve_modes(args.mode)
    out_root = Path(args.out_root)
    if not out_root.is_absolute():
        out_root = (HERE / out_root).resolve()

    # ARIMA 的 direct 与 rolling 结果一致，只在两种模式都缺或 force 时计算一次
    tasks = []
    for model in models:
        if model == "arima":
            # 逐数据集判断，避免重复计算
            for ds in datasets:
                missing = [m for m in modes
                           if args.force or not out_path(
                               out_root, m, "arima", ds, args.horizon).exists()]
                if missing:
                    tasks.append(("arima", ds, missing))
        else:
            for mode in modes:
                for ds in datasets:
                    if args.force or not out_path(
                            out_root, mode, "xgboost", ds, args.horizon).exists():
                        tasks.append(("xgboost", ds, [mode]))

    print(f"[arima-xgb] datasets={datasets} models={models} modes={modes} "
          f"tasks={len(tasks)} out_root={out_root}", flush=True)
    if args.list_only:
        for model, ds, ms in tasks:
            print(f"  {model:8s} {ds:18s} modes={ms}")
        return 0
    if not tasks:
        print("[arima-xgb] all results exist (use --force to rerun)")
        return 0

    t_all = time.time()
    failures = []
    n_done = 0
    for ti, (model, ds, ms) in enumerate(tasks, 1):
        print(f"\n[run] ({ti}/{len(tasks)}) model={model} dataset={ds} modes={ms} ...",
              flush=True)
        t0 = time.time()
        try:
            if model == "arima":
                payload = run_arima_dataset(ds, args)
                for mode in ms:
                    save_record(out_root, mode, "arima", ds, args.horizon,
                                payload, args)
            else:
                mode = ms[0]
                payload = run_xgb_dataset(ds, mode, args)
                save_record(out_root, mode, "xgboost", ds, args.horizon,
                            payload, args)
            n_done += 1
            print(f"[done] model={model} dataset={ds} modes={ms} "
                  f"用时 {time.time()-t0:.1f}s", flush=True)
        except KeyboardInterrupt:
            print("\n[arima-xgb] 用户中断；已完成结果已保存。", flush=True)
            break
        except Exception as exc:  # noqa: BLE001
            failures.append((model, ds, ms, f"{type(exc).__name__}: {exc}"))
            print(f"[fail] model={model} dataset={ds} modes={ms}: "
                  f"{type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
    print(f"\n[arima-xgb] done={n_done} failures={len(failures)} "
          f"total_time={time.time()-t_all:.1f}s", flush=True)
    if failures:
        print("failed:", failures, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
