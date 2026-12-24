# -*- coding: utf-8 -*-
"""独立脚本：对 MAPE 敏感性数据集尝试两种改进的 MAPE 计算口径。

目标数据集（MAE 很小但 MAPE > 5% / 10%）：
    psm, sml_machine-1-1, sml_machine-1-2, sml_machine-2-1

本脚本完全独立、离线运行，不修改任何现有代码/结果文件：
    - 只读取 forecasting/cache_clean 本地缓存；
    - 复用 forecasting/data.py 与 forecasting/models.py 的训练/模型定义；
    - 所有新结果写到单独的输出目录（默认 forecasting/results_mape_sensitivity_H60），
      不会覆盖 forecasting/results_clean_all_H60 等已有结果。

原因：H=60 的历史 metrics.json 没有保存预测值（files 为空），无法离线重算
新掩码下的 MAPE，因此本脚本会按与原实验一致的协议（H=60、seed=42、epochs=50、
max_batches=800、batch_size=256、lr=1e-4、seq_len=60、eval_max_windows=5000）
重新训练并推理，然后在同一份预测上同时计算所有 MAPE 变体。

变体定义：
    M0（现状）  : 逐通道点掩码 |y| > 1%  * P99(|y|)，在全部 valid 通道上平均 APE
    M5          : 逐通道点掩码 |y| > 5%  * P99(|y|)
    M10         : 逐通道点掩码 |y| > 10% * P99(|y|)
    Amp10       : 只保留“幅值足够”的通道：
                    通道 median(|y|) >= 10% * P99(|y|)
                    且 median(|y|) >= 10% * median_j( median(|y_j|) )
                  在保留通道上仍用 M0 的 1% * P99 点掩码计算 MAPE
    （JSON 中还额外记录 Amp10_self / Amp10_global / 覆盖率等辅助字段）

用法（在项目根目录执行，使用与项目相同的 Python）：
    D:\\Python\\python.exe -X utf8 run_mape_sensitivity.py

    # 快速小规模试跑（5 个模型 × psm × direct）
    D:\\Python\\python.exe -X utf8 run_mape_sensitivity.py ^
        --datasets "[psm]" --models "[itransformer,s_revin_res,transformer,lstm,moderntcn]" ^
        --mode direct

    # 断点续跑：已存在的 mape_variants.json 会自动跳过
    # 重新生成对比报告（不训练）：
    D:\\Python\\python.exe -X utf8 run_mape_sensitivity.py --compare-only

预计时间（RTX 3060，按历史 metrics 的 train_time_s/elapsed_s 估算）：
    4 个目标数据集 × 20 模型 × (direct+rolling) = 160 个任务，约 5~6 小时；
    可随时 Ctrl+C 中断，已保存结果不会丢失，重跑自动续跑。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if (HERE / "forecasting" / "data.py").exists():
    FORECASTING = HERE / "forecasting"
elif (HERE / "data.py").exists():
    FORECASTING = HERE
else:
    raise SystemExit(
        "找不到 forecasting/data.py；请把本脚本放在项目根目录或 forecasting/ 下运行。")

sys.path.insert(0, str(FORECASTING))
import data as D  # noqa: E402
import models as M  # noqa: E402


DEFAULT_DATASETS = [
    "psm",
    "sml_machine-1-1",
    "sml_machine-1-2",
    "sml_machine-2-1",
]

DEFAULT_MODELS = [
    "itransformer_s_revin_res",
    "itransformer_s_revin_res_gnn",
    "itransformer_s_revin_res_gnn_control",
    "itransformer_s_revin_res_gnn_only",
    "itransformer_s_revin_res_tcn",
    "itransformer_s_revin_res_ffn_bottleneck",
    "itransformer_s_revin_res_ffn_glu",
    "itransformer_s_revin_res_ffn_shared",
    "itransformer_s_revin_res_ar_scalar",
    "itransformer_s_revin_res_ar_channel",
    "itransformer_s_revin_res_ar_input",
    "itransformer",
    "transformer",
    "lstm",
    "seq2seq_lstm",
    "rnn",
    "micn",
    "timesnet",
    "tcn",
    "moderntcn",
]

MODEL_ALIAS = {
    "s_revin_res": "itransformer_s_revin_res",
}

DEFAULT_OUT_ROOT = FORECASTING / "results_mape_sensitivity_H60"


# ----------------------------------------------------------------------
# 参数解析（兼容 "[a,b]" / "a,b" / 空格分隔）
# ----------------------------------------------------------------------
def parse_list_arg(values, name):
    if values is None:
        return []
    tokens = []
    for raw in values:
        s = str(raw).strip()
        if s.startswith("["):
            s = s[1:]
        if s.endswith("]"):
            s = s[:-1]
        s = s.replace(";", ",")
        for tok in s.split(","):
            tok = tok.strip().strip("'\"").strip()
            if tok:
                tokens.append(tok)
    if not tokens:
        raise SystemExit(f"--{name} 不能为空")
    return tokens


def resolve_models(values):
    toks = parse_list_arg(values, "models") if values else list(DEFAULT_MODELS)
    all_names = list(dict.fromkeys(DEFAULT_MODELS + list(M.MODEL_NAMES)))
    lower_map = {n.lower(): n for n in all_names}
    out = []
    for tok in toks:
        key = tok.lower()
        if key == "all":
            return list(DEFAULT_MODELS)
        name = MODEL_ALIAS.get(key, lower_map.get(key, tok))
        if name not in all_names:
            raise SystemExit(f"未知模型 {tok!r}；可选：{', '.join(DEFAULT_MODELS)}")
        if name not in out:
            out.append(name)
    return out


def resolve_datasets(values):
    if not values:
        return list(DEFAULT_DATASETS)
    toks = parse_list_arg(values, "datasets")
    out = []
    for tok in toks:
        key = tok.lower()
        if key == "all":
            return list(DEFAULT_DATASETS)
        name = key if key in D.DATASETS else tok
        if name not in D.DATASETS:
            raise SystemExit(f"未知数据集 {tok!r}；可选：{', '.join(D.DATASETS)}")
        if name not in out:
            out.append(name)
    return out


def resolve_modes(values):
    if not values:
        return ["direct", "rolling"]
    toks = parse_list_arg(values, "mode")
    out = []
    for tok in toks:
        k = tok.lower()
        if k in ("both", "all"):
            return ["direct", "rolling"]
        if k in ("direct", "d"):
            m = "direct"
        elif k in ("rolling", "roll", "r"):
            m = "rolling"
        else:
            raise SystemExit(f"未知模式 {tok!r}；可选 direct / rolling / both")
        if m not in out:
            out.append(m)
    return out


def resolve_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


# ----------------------------------------------------------------------
# MAPE 指标变体（与 run.py::phys_metrics 中 M0 完全同口径）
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
    return statistics.fmean(xs) if xs else float("nan")


def _median(xs):
    return statistics.median(xs) if xs else float("nan")


def physical_metrics_variants(true_z, pred_z, mean, scale, train_std,
                              amp_frac=0.10):
    """在物理量纲上计算 M0 / M5 / M10 / Amp10 及覆盖率统计。

    true_z / pred_z: [N, H, C] 标准化空间数组。
    """
    true_z = np.asarray(true_z)
    pred_z = np.asarray(pred_z)
    n, h, c = true_z.shape if true_z.ndim == 3 else (0, 0, 0)
    keys = [
        "mae", "rmse", "mape", "p95_ape", "er5_pct",
        "mape_m5", "p95_ape_m5", "er5_pct_m5",
        "mape_m10", "p95_ape_m10", "er5_pct_m10",
        "mape_amp", "p95_ape_amp", "er5_pct_amp",
        "mape_amp_self", "mape_amp_global",
        "retain_points_1", "retain_points_5", "retain_points_10",
        "retain_points_amp", "amp_channel_keep",
    ]
    res = {k: float("nan") for k in keys}
    res.update({
        "n_points": int(n * h),
        "n_channels_total": int(c),
        "n_channels_valid": 0,
        "n_channels_excluded": int(c),
        "n_channels_m5": 0,
        "n_channels_m10": 0,
        "n_channels_amp": 0,
        "n_channels_amp_self": 0,
        "n_channels_amp_global": 0,
        "amp_frac": float(amp_frac),
        "global_amp_median": float("nan"),
        "nonfinite": False,
    })
    if n <= 0 or c <= 0:
        return res
    if not (np.isfinite(true_z).all() and np.isfinite(pred_z).all()):
        res["nonfinite"] = True
        return res

    mean = np.asarray(mean, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64)

    # 第一遍：逐通道确定 P99、valid（与 run.py _prep_phys_metrics 一致）
    stats = []
    med_abs_list = []
    for j in range(c):
        yj = (true_z[:, :, j].astype(np.float64).ravel() * scale[j]
              + mean[j])
        abs_y = np.abs(yj)
        sc = float(np.percentile(abs_y, 99))
        if not np.isfinite(sc) or sc <= 1e-8:
            stats.append((j, sc, float("nan"), False, 0))
            continue
        mask1 = abs_y > 0.01 * sc
        m1 = int(mask1.sum())
        valid = m1 >= max(30, 0.2 * len(yj))
        med_abs = float(np.median(abs_y))
        stats.append((j, sc, med_abs, valid, m1))
        if valid:
            med_abs_list.append(med_abs)
    global_med = _median(med_abs_list)
    res["global_amp_median"] = float(global_med)

    mae_sum = 0.0
    rmse_sum = 0.0
    valid = 0
    excluded = 0
    mapes, p95s, er5s = [], [], []
    mapes5, p95s5, er5s5 = [], [], []
    mapes10, p95s10, er5s10 = [], [], []
    amp_mape, amp_p95, amp_er5 = [], [], []
    amp_self_mape, amp_global_mape = [], []
    valid_pts = 0
    keep1 = keep5 = keep10 = 0
    amp_pts = amp_keep1 = 0

    for j, sc, med_abs, ok, _m1 in stats:
        if not ok:
            excluded += 1
            continue
        valid += 1
        yj = (true_z[:, :, j].astype(np.float64).ravel() * scale[j]
              + mean[j])
        pj = (pred_z[:, :, j].astype(np.float64).ravel() * scale[j]
              + mean[j])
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
        if cond_self:
            amp_self_mape.append(float(ape1.mean()))
        if cond_global:
            amp_global_mape.append(float(ape1.mean()))
        if cond_self and cond_global:
            amp_mape.append(float(ape1.mean()))
            amp_p95.append(float(np.percentile(ape1, 95)))
            amp_er5.append(float(np.mean(ape1 > 5.0) * 100.0))
            amp_pts += len(yj)
            amp_keep1 += int(mask1.sum())

    res.update({
        "mae": mae_sum / valid if valid else float("nan"),
        "rmse": rmse_sum / valid if valid else float("nan"),
        "mape": _mean(mapes),
        "p95_ape": _mean(p95s),
        "er5_pct": _mean(er5s),
        "mape_m5": _mean(mapes5),
        "p95_ape_m5": _mean(p95s5),
        "er5_pct_m5": _mean(er5s5),
        "mape_m10": _mean(mapes10),
        "p95_ape_m10": _mean(p95s10),
        "er5_pct_m10": _mean(er5s10),
        "mape_amp": _mean(amp_mape),
        "p95_ape_amp": _mean(amp_p95),
        "er5_pct_amp": _mean(amp_er5),
        "mape_amp_self": _mean(amp_self_mape),
        "mape_amp_global": _mean(amp_global_mape),
        "n_channels_total": int(c),
        "n_channels_valid": int(valid),
        "n_channels_excluded": int(excluded),
        "n_channels_m5": len(mapes5),
        "n_channels_m10": len(mapes10),
        "n_channels_amp": len(amp_mape),
        "n_channels_amp_self": len(amp_self_mape),
        "n_channels_amp_global": len(amp_global_mape),
        "retain_points_1": keep1 / valid_pts if valid_pts else float("nan"),
        "retain_points_5": keep5 / valid_pts if valid_pts else float("nan"),
        "retain_points_10": keep10 / valid_pts if valid_pts else float("nan"),
        "retain_points_amp": (amp_keep1 / amp_pts if amp_pts
                              else float("nan")),
        "amp_channel_keep": (len(amp_mape) / valid if valid
                             else float("nan")),
    })
    return res


# ----------------------------------------------------------------------
# 滚动递推预测（与 forecasting/run_horizon_sweep.py 保持同协议）
# ----------------------------------------------------------------------
@torch.inference_mode()
def predict_rolling_windows(model, name, X_input, X_target, seq_len, horizon,
                            device, batch=1024, max_windows=None,
                            gap_positions=None):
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
            if name == "seq2seq_lstm":
                out = model(hist, target_len=1)
            else:
                out = model(hist)
            nxt = out[:, -1:, :]
            outs.append(nxt)
            hist = torch.cat([hist[:, 1:, :], nxt], dim=1)
        preds.append(torch.cat(outs, dim=1).cpu().numpy())
        yw = v_tg[pos, :, seq_len:].transpose(0, 2, 1)
        trues.append(yw)

    if idx is None:
        for s in range(0, len(starts), batch):
            run_batch(starts[s:s + batch])
    else:
        for s in range(0, len(idx), batch):
            run_batch(idx[s:s + batch])
    return (np.concatenate(preds, axis=0).astype(np.float32),
            np.concatenate(trues, axis=0).astype(np.float32))


# ----------------------------------------------------------------------
# 单个模型/数据集/模式的任务
# ----------------------------------------------------------------------
def out_path(out_root: Path, mode: str, model: str, dataset: str,
             horizon: int) -> Path:
    return (out_root / mode / model / dataset / f"H{horizon}"
            / "mape_variants.json")


def run_task(mode, model_name, dataset, args, device):
    b = D.load(dataset)
    L = int(args.seq_len)
    H = int(args.horizon)
    if len(b["train_X"]) <= L + H:
        raise RuntimeError(f"{dataset}: too few train rows")
    gaps = b.get("gaps") or {"train": [], "val": [], "test": []}
    if not args.no_input_clip:
        Xtr_c, Xt_c = D.clip_train(b["train_X"], b["test_X"])
    else:
        Xtr_c, Xt_c = b["train_X"], b["test_X"]

    t0 = time.time()
    if mode == "direct":
        cfg = M.TrainConfig(
            seq_len=L, pred_len=H, epochs=args.epochs,
            batch_size=args.batch_size, max_batches=args.max_batches,
            lr=args.lr, seed=args.seed)
        model, train_s, last_loss = M.train_model(
            model_name, Xtr_c, cfg, device, gap_positions=gaps.get("train"))
        pred_z, true_z = M.predict_windows(
            model, model_name, Xt_c, b["test_X"], L, H, device,
            max_windows=args.eval_max_windows,
            gap_positions=gaps.get("test"))
    else:
        cfg = M.TrainConfig(
            seq_len=L, pred_len=1, epochs=args.epochs,
            batch_size=args.batch_size, max_batches=args.max_batches,
            lr=args.lr, seed=args.seed)
        model, train_s, last_loss = M.train_model(
            model_name, Xtr_c, cfg, device, gap_positions=gaps.get("train"))
        pred_z, true_z = predict_rolling_windows(
            model, model_name, Xt_c, b["test_X"], L, H, device,
            max_windows=args.eval_max_windows,
            gap_positions=gaps.get("test"))

    eval_s = time.time() - t0 - train_s
    met = physical_metrics_variants(
        true_z, pred_z, b["scaler_mean"], b["scaler_scale"], b["train_std"],
        amp_frac=args.amp_frac)
    status = "invalid_nonfinite" if met.get("nonfinite") else "ok"
    result = {
        "schema": "mape_sensitivity/1",
        "status": status,
        "mode": mode,
        "model": model_name,
        "dataset": dataset,
        "horizon": H,
        "n_features": int(b["meta"]["n_features"]),
        "eval_windows": int(len(pred_z)),
        "config": {
            "seq_len": L, "horizon": H, "epochs": args.epochs,
            "batch_size": args.batch_size, "max_batches": args.max_batches,
            "lr": args.lr, "seed": args.seed,
            "eval_max_windows": args.eval_max_windows,
            "input_clip": not args.no_input_clip,
            "amp_frac": args.amp_frac,
        },
        "train_time_s": float(train_s),
        "eval_time_s": float(eval_s),
        "elapsed_s": float(time.time() - t0),
        "last_train_mse": float(last_loss),
        "metrics": met,
    }
    return result


# ----------------------------------------------------------------------
# 对比报告
# ----------------------------------------------------------------------
VARIANT_SPECS = [
    # key, label, mape_field, retain_field, channel-count field
    ("M0", "M0（1%×P99，现状）", "mape", "retain_points_1", None),
    ("M5", "M5（5%×P99 掩码）", "mape_m5", "retain_points_5", "n_channels_m5"),
    ("M10", "M10（10%×P99 掩码）", "mape_m10", "retain_points_10", "n_channels_m10"),
    ("AMP", "AMP（幅值足够通道）", "mape_amp", "retain_points_amp", "n_channels_amp"),
]


def _finite(x):
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _spearman(xs, ys):
    def rank(vals):
        order = sorted(range(len(vals)), key=lambda i: (vals[i], i))
        r = [0.0] * len(vals)
        i = 0
        while i < len(order):
            j = i
            while (j + 1 < len(order)
                   and abs(vals[order[j + 1]] - vals[order[i]]) <= 1e-12):
                j += 1
            avg = (i + 1 + j + 1) / 2.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = rank(list(xs)), rank(list(ys))
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx)
                    * sum((b - my) ** 2 for b in ry))
    return num / den if den > 0 else float("nan")


def _load_results(out_root: Path):
    recs = []
    if not out_root.exists():
        return recs
    for p in sorted(out_root.rglob("mape_variants.json")):
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        recs.append(r)
    return recs


def build_comparison(out_root: Path):
    recs = _load_results(out_root)
    groups = {}
    for r in recs:
        key = (r.get("mode", "?"), r.get("dataset", "?"))
        groups.setdefault(key, []).append(r)

    rows = []
    for (mode, ds), rs in sorted(groups.items()):
        base_by_model = {}
        for r in rs:
            mt = r.get("metrics", {})
            if _finite(mt.get("mae")) and _finite(mt.get("mape")):
                base_by_model[r["model"]] = r
        # 每个 variant 与 M0 的对照值（仅同模型）
        for vkey, vlabel, mfield, rfield, cfield in VARIANT_SPECS:
            pairs = []
            retain_vals = []
            channel_vals = []
            for model, r in base_by_model.items():
                mt = r["metrics"]
                v = mt.get(mfield)
                if not _finite(v):
                    continue
                pairs.append((float(mt["mae"]), float(v)))
                if _finite(mt.get(rfield)):
                    retain_vals.append(float(mt[rfield]))
                nv = mt.get("n_channels_valid", 0)
                if cfield is None:
                    ch = 1.0
                elif _finite(mt.get(cfield)) and nv:
                    ch = float(mt[cfield]) / float(nv)
                else:
                    ch = float("nan")
                if _finite(ch):
                    channel_vals.append(ch)
            if len(pairs) < 3:
                continue
            mae_v = [p[0] for p in pairs]
            var_v = [p[1] for p in pairs]
            rho = _spearman(mae_v, var_v)
            q10, q90 = _pct(var_v, 0.10), _pct(var_v, 0.90)
            disp = q90 / q10 if q10 and q10 > 0 else float("nan")
            rows.append({
                "mode": mode, "dataset": ds, "variant": vkey,
                "variant_label": vlabel, "n_models": len(pairs),
                "rho_mae": rho, "mape_median": _median(var_v),
                "mape_p90_p10": disp,
                "retain_points": _mean(retain_vals),
                "channel_keep": _mean(channel_vals),
            })

    # 相对 M0 的提升
    by_grp = {}
    for row in rows:
        by_grp.setdefault((row["mode"], row["dataset"]), {})[row["variant"]] = row
    for row in rows:
        m0 = by_grp[(row["mode"], row["dataset"])].get("M0")
        if m0 and row["variant"] != "M0":
            row["rho_minus_M0"] = (row["rho_mae"] - m0["rho_mae"]
                                   if _finite(row["rho_mae"])
                                   and _finite(m0["rho_mae"]) else float("nan"))
            row["disp_vs_M0"] = (row["mape_p90_p10"] / m0["mape_p90_p10"]
                                 if _finite(row["mape_p90_p10"])
                                 and _finite(m0["mape_p90_p10"])
                                 and m0["mape_p90_p10"] > 0 else float("nan"))
        else:
            row["rho_minus_M0"] = 0.0 if row["variant"] == "M0" else float("nan")
            row["disp_vs_M0"] = 1.0 if row["variant"] == "M0" else float("nan")

    out_root.mkdir(parents=True, exist_ok=True)
    # CSV 明细
    csv_path = out_root / "mape_variant_comparison.csv"
    fields = ["mode", "dataset", "variant", "variant_label", "n_models",
              "rho_mae", "mape_median", "mape_p90_p10", "retain_points",
              "channel_keep", "rho_minus_M0", "disp_vs_M0"]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})

    # 汇总表
    summary = {}
    for vkey, vlabel, *_ in VARIANT_SPECS:
        sub = [r for r in rows if r["variant"] == vkey]
        if not sub:
            continue
        summary[vkey] = {
            "label": vlabel,
            "n_groups": len(sub),
            "mean_rho": _mean([r["rho_mae"] for r in sub if _finite(r["rho_mae"])]),
            "mean_mape_median": _mean([r["mape_median"] for r in sub if _finite(r["mape_median"])]),
            "mean_p90_p10": _mean([r["mape_p90_p10"] for r in sub if _finite(r["mape_p90_p10"])]),
            "mean_retain_points": _mean([r["retain_points"] for r in sub if _finite(r["retain_points"])]),
            "mean_channel_keep": _mean([r["channel_keep"] for r in sub if _finite(r["channel_keep"])]),
            "mean_rho_minus_M0": _mean([r["rho_minus_M0"] for r in sub if _finite(r["rho_minus_M0"])]),
            "mean_disp_vs_M0": _mean([r["disp_vs_M0"] for r in sub if _finite(r["disp_vs_M0"])]),
        }

    L = []
    add = L.append
    add("# MAPE 口径敏感性对比（H=60）")
    add("")
    add("- 数据集：" + "、".join(f"`{d}`" for d in DEFAULT_DATASETS))
    add("- 说明：`M0`=当前 1%×P99 点掩码；`M5`/`M10`=5%/10%×P99 点掩码；"
        "`AMP`=仅保留幅值足够通道（`median(|y|) >= 10%·P99` 且 "
        "`median(|y|) >= 10%·median_j(median(|y_j|))`，仍用 1%×P99 掩码）。")
    add("- `rho_mae`：该数据集/模式下 20 个模型的 MAPE 与 MAE 的 Spearman 秩相关"
        "（越高说明与绝对误差排序越一致）；`p90/p10` 越小说明离散度越小；"
        "`retain_points` / `channel_keep` 为保留点比例 / 通道保留比例。")
    add("")
    add("## 1. 汇总对比")
    add("")
    add("| 变体 | 组数 | 平均 ρ(MAE) | 平均 ρ 相对 M0 | 平均 MAPE 中位 | "
        "平均 p90/p10 | 离散度相对 M0 | 平均保留点比例 | 平均通道保留比例 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for vkey, vlabel, *_ in VARIANT_SPECS:
        s = summary.get(vkey)
        if not s:
            continue
        add(f"| {s['label']} | {s['n_groups']} | {s['mean_rho']:.3f} | "
            f"{s['mean_rho_minus_M0']:+.3f} | {s['mean_mape_median']:.2f} | "
            f"{s['mean_p90_p10']:.2f} | {s['mean_disp_vs_M0']:.2f} | "
            f"{s['mean_retain_points']:.2%} | {s['mean_channel_keep']:.2%} |")
    add("")
    add("## 2. 各数据集 × 模式明细")
    add("")
    add("| 模式 | 数据集 | 变体 | 模型数 | ρ(MAE) | MAPE 中位 | "
        "p90/p10 | 保留点比例 | 通道保留比例 |")
    add("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        add(f"| {row['mode']} | {row['dataset']} | {row['variant']} | "
            f"{row['n_models']} | "
            f"{row['rho_mae']:.3f} | {row['mape_median']:.2f} | "
            f"{row['mape_p90_p10']:.2f} | "
            f"{row['retain_points']:.2%} | {row['channel_keep']:.2%} |")
    add("")
    add("> 如何判断：优先选择在保留点比例/通道保留比例可接受的前提下，"
        "与 MAE 秩相关更高（Δρ>0）且离散度更接近 MAE 的变体。")
    add("")
    md_path = out_root / "mape_variant_comparison.md"
    md_path.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[compare] wrote {csv_path}", flush=True)
    print(f"[compare] wrote {md_path}", flush=True)
    return rows, summary


# ----------------------------------------------------------------------
# 主程序
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="MAPE 掩码/通道筛选方法对比（4 个目标数据集，独立离线脚本）")
    ap.add_argument("--datasets", nargs="+", default=None,
                    help='默认 4 个目标数据集；例："[psm,sml_machine-1-1]"')
    ap.add_argument("--models", nargs="+", default=None,
                    help='默认 20 个模型；例："[itransformer,s_revin_res,transformer]"')
    ap.add_argument("--mode", nargs="+", default=None,
                    help="direct / rolling / both（默认 both）")
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--seq-len", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--max-batches", type=int, default=800)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-max-windows", type=int, default=5000)
    ap.add_argument("--amp-frac", type=float, default=0.10,
                    help="AMP 通道筛选阈值：median(|y_c|) >= amp_frac*P99_c "
                         "且 >= amp_frac*通道中位幅值中位数（默认 0.10）")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    ap.add_argument("--force", action="store_true",
                    help="已存在结果也重跑")
    ap.add_argument("--compare-only", action="store_true",
                    help="不训练，只根据已有结果生成对比表")
    ap.add_argument("--no-input-clip", action="store_true")
    ap.add_argument("--list-only", action="store_true",
                    help="只打印计划任务数后退出")
    args = ap.parse_args()

    datasets = resolve_datasets(args.datasets)
    models = resolve_models(args.models)
    modes = resolve_modes(args.mode)
    out_root = Path(args.out_root)
    if not out_root.is_absolute():
        out_root = (HERE / out_root).resolve()
    args.out_root = out_root

    if args.compare_only:
        build_comparison(out_root)
        return 0

    tasks = [(mode, m, ds) for mode in modes for ds in datasets for m in models]
    done = sum(1 for mode, m, ds in tasks
               if out_path(out_root, mode, m, ds, args.horizon).exists())
    todo = len(tasks) - done
    device = resolve_device(args.device)
    print(f"[mape-sens] device={device} datasets={datasets} "
          f"models={len(models)} modes={modes} horizon={args.horizon} "
          f"out_root={out_root}", flush=True)
    print(f"[mape-sens] total={len(tasks)} done={done} todo={todo} "
          f"amp_frac={args.amp_frac}", flush=True)
    if args.list_only:
        for i, (mode, m, ds) in enumerate(tasks, 1):
            p = out_path(out_root, mode, m, ds, args.horizon)
            print(f"  {i:3d}. {mode:7s} {m:38s} {ds:16s} "
                  f"{'SKIP' if p.exists() and not args.force else 'TODO'}")
        return 0
    if todo == 0:
        build_comparison(out_root)
        return 0

    t_all = time.time()
    failures = []
    finished = 0
    try:
        for i, (mode, m, ds) in enumerate(tasks, 1):
            p = out_path(out_root, mode, m, ds, args.horizon)
            if p.exists() and not args.force:
                print(f"[skip] ({i}/{len(tasks)}) {mode} {m} {ds}: cached",
                      flush=True)
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            print(f"\n[run] ({i}/{len(tasks)}) {mode} {m} {ds} "
                  f"H={args.horizon} ...", flush=True)
            t0 = time.time()
            try:
                result = run_task(mode, m, ds, args, device)
                p.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                             encoding="utf-8")
                mt = result["metrics"]
                print(f"[ok] {mode} {m} {ds} 用时 {time.time()-t0:.1f}s "
                      f"MAE={mt.get('mae'):.5g} M0={mt.get('mape'):.4g} "
                      f"M5={mt.get('mape_m5'):.4g} "
                      f"M10={mt.get('mape_m10'):.4g} "
                      f"AMP={mt.get('mape_amp'):.4g} "
                      f"keep={mt.get('amp_channel_keep'):.2f}",
                      flush=True)
                finished += 1
            except KeyboardInterrupt:
                raise
            except Exception as exc:  # noqa: BLE001
                failures.append((mode, m, ds, f"{type(exc).__name__}: {exc}"))
                print(f"[fail] {mode} {m} {ds}: {type(exc).__name__}: {exc}",
                      flush=True)
                traceback.print_exc()
    except KeyboardInterrupt:
        print("\n[mape-sens] 用户中断；已完成结果已保存。", flush=True)
    finally:
        print(f"\n[mape-sens] finished={finished} failures={len(failures)} "
              f"total_time={time.time()-t_all:.1f}s", flush=True)
        if failures:
            print("failed tasks:", failures[:20], flush=True)
        build_comparison(out_root)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
