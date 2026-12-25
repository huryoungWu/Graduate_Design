# -*- coding: utf-8 -*-
"""预测包 CLI：训练/推理/鲁棒性/汇总。

用法：
    python -I forecasting/run.py --datasets swat --models all
    python -I forecasting/run.py --datasets all --models all
    python -I forecasting/run.py --summary
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
import models as M  # noqa: E402

OUT = HERE / "direct"      # 直接预测结果目录：forecasting/direct/<model>/<dataset>/
ROLLING_DIR = HERE / "rolling"  # 滚动递推结果目录
SUMMARY_DIR = HERE         # SUMMARY.csv / SUMMARY.md 仍放在 forecasting/ 根目录
SCHEMA = "forecasting/1"


def resolve_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


# ----------------------------------------------------------------------
# 指标
# ----------------------------------------------------------------------
def _prep_phys_metrics(true_z, mean, scale, train_std, exclude_idx=None):
    """缓存与预测无关的物理量纲目标统计，供同一目标多次（干净+扰动）复用。

    逐通道构造 float64 目标矩阵，避免在长测试段（如 Wuhan 72.8 万窗口）上
    同时产生多个 [C, N*H] 临时数组导致 MemoryError。

    exclude_idx：需要从指标中整体剔除的通道索引（积分量/累计表计通道，见
    data.INTEGRAL_CHANNELS）。这些通道与无效通道一样不计入 MAE/RMSE/MAPE/
    P95-APE/ER5，并单独计入 excluded_integral_channels。
    """
    n, h, c = true_z.shape
    exclude_set = {int(j) for j in (exclude_idx or ())}
    true_cn = np.empty((c, n * h), dtype=np.float64)
    for j in range(c):
        true_cn[j] = (true_z[:, :, j].astype(np.float64).ravel()
                      * float(scale[j]) + float(mean[j]))
    channels = []
    valid_ch = excluded_ch = excluded_integral_ch = 0
    rets = []
    for j in range(c):
        if j in exclude_set:
            excluded_ch += 1
            excluded_integral_ch += 1
            continue
        yj = true_cn[j]
        sc = float(np.percentile(np.abs(yj), 99))
        if not np.isfinite(sc) or sc <= 1e-8:
            excluded_ch += 1
            continue
        mask = np.abs(yj) > 0.01 * sc
        if int(mask.sum()) < max(30, 0.2 * len(yj)):
            excluded_ch += 1
            continue
        valid_ch += 1
        ret = float(mask.mean())
        rets.append(ret)
        channels.append((j, mask, ret))
    eps = np.where(train_std > 0, 0.01 * train_std,
                   0.01 * np.maximum(np.abs(mean), 1e-8))
    return {"true_cn": true_cn, "channels": channels,
            "valid_ch": valid_ch, "excluded_ch": excluded_ch,
            "excluded_integral_ch": excluded_integral_ch,
            "exclude_idx": tuple(sorted(exclude_set)),
            "retained_tags": rets, "eps": eps,
            "n_points": n * h, "n_channels": c}


def phys_metrics(true_z, pred_z, mean, scale, train_std, prep=None):
    """物理量纲指标。主口径=旧报告掩码（|y|>1% P99(|y|)），floor 作辅助。

    逐通道计算，峰值内存只保留一份目标与一份预测 float64 矩阵 + 单通道临时数组。
    """
    if prep is None:
        prep = _prep_phys_metrics(true_z, mean, scale, train_std)
    true_cn = prep["true_cn"]
    n_channels = prep["n_channels"]
    exclude_set = {int(j) for j in prep.get("exclude_idx", ())}
    n_eval_channels = n_channels - len(exclude_set)
    pred_cn = np.empty_like(true_cn)
    for j in range(n_channels):
        pred_cn[j] = (pred_z[:, :, j].astype(np.float64).ravel()
                      * float(scale[j]) + float(mean[j]))

    channel_meta = {j: (mask, ret) for j, mask, ret in prep["channels"]}
    mae_all_sum = 0.0
    rmse_all_sum = 0.0
    mae_valid_sum = 0.0
    rmse_valid_sum = 0.0
    abs_sum = 0.0
    sq_sum = 0.0
    total_pts = 0
    mapes, p95s, er5s, pooled_ape = [], [], [], []
    for j in range(n_channels):
        if j in exclude_set:
            continue
        yj = true_cn[j]
        pj = pred_cn[j]
        d = pj - yj
        ad = np.abs(d)
        mae_j = float(ad.mean())
        sq = float(np.dot(d, d))
        rmse_j = float(np.sqrt(sq / d.size))
        mae_all_sum += mae_j
        rmse_all_sum += rmse_j
        abs_sum += float(ad.sum())
        sq_sum += sq
        total_pts += d.size
        if j in channel_meta:
            # 有效通道（与 MAPE/P95-APE/ER5 同一筛选）才计入主口径 MAE/RMSE
            mae_valid_sum += mae_j
            rmse_valid_sum += rmse_j
            mask = channel_meta[j][0]
            ym = yj[mask]
            ape = 100.0 * np.abs(ym - pj[mask]) / np.abs(ym)
            mapes.append(float(ape.mean()))
            p95s.append(float(np.percentile(ape, 95)))
            er5s.append(float(np.mean(ape > 5.0) * 100.0))
            # 全局 pooled P95 是辅助口径，用 float32 分块降低峰值内存
            pooled_ape.append(ape.astype(np.float32))
    valid_ch = prep["valid_ch"]
    excluded_ch = prep["excluded_ch"]
    rets = prep["retained_tags"]

    if pooled_ape:
        pooled = np.concatenate(pooled_ape)
        mape_pooled = float(pooled.mean(dtype=np.float64))
        p95_ape_pooled = float(np.percentile(pooled, 95))
        er5_pct_pooled = float(np.mean(pooled > 5.0) * 100.0)
        del pooled, pooled_ape
    else:
        mape_pooled = p95_ape_pooled = er5_pct_pooled = float("nan")

    # 辅助口径：分母 max(|y|, 1% train_std)（恒定通道回退 1%|mean|）
    eps = prep["eps"]
    floor_parts = []
    floor_sum = 0.0
    floor_er5 = 0
    floor_count = 0
    for j in range(n_channels):
        if j in exclude_set:
            continue
        yj = true_cn[j]
        pj = pred_cn[j]
        den = np.abs(yj)
        np.maximum(den, eps[j], out=den)
        np.maximum(den, 1e-12, out=den)
        ap = 100.0 * np.abs(pj - yj) / den
        ap[(yj == 0) & (pj == 0)] = 0.0
        np.clip(ap, 0.0, 1e6, out=ap)
        floor_sum += float(ap.sum())
        floor_er5 += int(np.count_nonzero(ap > 5.0))
        floor_count += ap.size
        floor_parts.append(ap.astype(np.float32))
    if floor_parts:
        ape_floor = np.concatenate(floor_parts)
        mape_floor = floor_sum / floor_count
        p95_ape_floor = float(np.percentile(ape_floor, 95))
        er5_pct_floor = floor_er5 / floor_count * 100.0
        del ape_floor, floor_parts
    else:
        mape_floor = p95_ape_floor = er5_pct_floor = float("nan")

    return {
        "mape": float(np.mean(mapes)) if mapes else float("nan"),
        "p95_ape": float(np.mean(p95s)) if p95s else float("nan"),
        "er5_pct": float(np.mean(er5s)) if er5s else float("nan"),
        "retained_ratio": float(np.mean(rets)) if rets else float("nan"),
        "valid_channels": int(valid_ch), "excluded_channels": int(excluded_ch),
        "excluded_integral_channels": int(prep["excluded_integral_ch"]),
        "n_evaluated_channels": int(n_eval_channels),
        "mape_pooled": mape_pooled,
        "p95_ape_pooled": p95_ape_pooled,
        "er5_pct_pooled": er5_pct_pooled,
        "mape_floor": float(mape_floor),
        "p95_ape_floor": float(p95_ape_floor),
        "er5_pct_floor": float(er5_pct_floor),
        "mae": (float(mae_valid_sum / valid_ch) if valid_ch
                else float(mae_all_sum / n_eval_channels) if n_eval_channels
                else float("nan")),
        "rmse": (float(rmse_valid_sum / valid_ch) if valid_ch
                 else float(rmse_all_sum / n_eval_channels) if n_eval_channels
                 else float("nan")),
        "mae_all_channels": float(mae_all_sum / n_eval_channels)
        if n_eval_channels else float("nan"),
        "rmse_all_channels": float(rmse_all_sum / n_eval_channels)
        if n_eval_channels else float("nan"),
        "mae_pooled": float(abs_sum / max(total_pts, 1)),
        "rmse_pooled": float(np.sqrt(sq_sum / max(total_pts, 1))),
        "n_points": int(prep["n_points"]),
        "n_channels": int(n_channels),
        "n_valid_channels": int(valid_ch),
    }


def _to_phys(arr, mean, scale):
    return (arr.astype(np.float64) * scale + mean).astype(np.float32)


def _labels_at_target(y, seq_len, pred_len):
    """目标 horizon 内是否含正例：win_max(y, H)[L:]，长度=窗口数。"""
    if pred_len <= 1:
        return np.asarray(y, dtype=np.int8)[seq_len:]
    w = D.win_max(y, pred_len)
    return w[seq_len:]


def _integral_exclude_idx(b):
    """从数据集 bundle 的 meta 中解析需要剔除的积分量通道索引。"""
    meta = b.get("meta") or {}
    return D.integral_channel_indices(meta.get("name", ""),
                                      meta.get("features") or [])


def _pred_summary(true_z, pred_z, b, prep=None):
    if prep is None:
        prep = _prep_phys_metrics(true_z, b["scaler_mean"], b["scaler_scale"],
                                  b["train_std"],
                                  exclude_idx=_integral_exclude_idx(b))
    return phys_metrics(true_z, pred_z, b["scaler_mean"], b["scaler_scale"],
                        b["train_std"], prep=prep)


# ----------------------------------------------------------------------
# 单次运行
# ----------------------------------------------------------------------
def run_one(model_name, dataset, horizon, args, device):
    b = D.load(dataset)
    L, H = args.seq_len, horizon
    if len(b["train_X"]) <= L + H:
        raise RuntimeError(f"{dataset}: too few train rows")
    cfg = M.TrainConfig(seq_len=L, pred_len=H, epochs=args.epochs,
                        batch_size=args.batch_size,
                        max_batches=args.max_batches, lr=args.lr,
                        seed=args.seed)
    gaps = b.get("gaps") or {"train": [], "val": [], "test": []}
    use_clip = not bool(getattr(args, "no_input_clip", False))
    # 训练输入裁剪到训练段 0.1%/99.9%（--no-input-clip 可关闭做敏感性分析）；
    # 评估目标保持原始（未裁剪）尺度，避免裁剪掩盖真实误差。
    if use_clip:
        Xtr_c, Xv_c, Xt_c = D.clip_train(b["train_X"], b["val_X"], b["test_X"])
    else:
        Xtr_c, Xv_c, Xt_c = b["train_X"], b["val_X"], b["test_X"]
    t0 = time.time()
    model, train_s, last_loss = M.train_model(
        model_name, Xtr_c, cfg, device, gap_positions=gaps.get("train"))
    params, size_bytes = M.param_stats(model)

    # H>1 时 [N,H,C] 全量预测数组对长测试段会 OOM，默认等间距抽样评估；
    # H=1 保持全量，与已有结果口径完全一致。
    max_w = getattr(args, "eval_max_windows", None)
    if H > 1 and max_w is None:
        max_w = 5000
    if max_w is not None and max_w <= 0:
        max_w = None
    save_pred = (H == 1) or bool(
        getattr(args, "save_horizon_predictions", False))

    pv, tv = M.predict_windows(model, model_name, Xv_c, b["val_X"],
                               L, H, device, max_windows=max_w,
                               gap_positions=gaps.get("val"))
    pt, tt = M.predict_windows(model, model_name, Xt_c, b["test_X"],
                               L, H, device, max_windows=max_w,
                               gap_positions=gaps.get("test"))
    n_eval_v, n_eval_t = int(len(pv)), int(len(pt))

    out_dir = OUT / model_name / dataset
    if H != 1:
        out_dir = out_dir / f"H{H}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if save_pred:
        lead = _labels_at_target(b["val_y"], L, H)
        tlead = _labels_at_target(b["test_y"], L, H)
        nv = min(len(pv), len(lead))
        nt = min(len(pt), len(tlead))
        np.savez_compressed(
            out_dir / "predictions.npz",
            val_pred=_to_phys(pv[:nv], b["scaler_mean"], b["scaler_scale"]),
            val_true=_to_phys(tv[:nv], b["scaler_mean"], b["scaler_scale"]),
            val_label=lead[:nv].astype(np.int8),
            val_index=np.arange(L, L + nv, dtype=np.int64),
            test_pred=_to_phys(pt[:nt], b["scaler_mean"], b["scaler_scale"]),
            test_true=_to_phys(tt[:nt], b["scaler_mean"], b["scaler_scale"]),
            test_label=tlead[:nt].astype(np.int8),
            test_index=np.arange(L, L + nt, dtype=np.int64),
        )
        del lead, tlead

    exclude_idx = _integral_exclude_idx(b)
    prep_v = _prep_phys_metrics(tv, b["scaler_mean"], b["scaler_scale"],
                                b["train_std"], exclude_idx=exclude_idx)
    met_v = _pred_summary(tv, pv, b, prep=prep_v)
    del prep_v, pv, tv
    prep_t = _prep_phys_metrics(tt, b["scaler_mean"], b["scaler_scale"],
                                b["train_std"], exclude_idx=exclude_idx)
    met_t = _pred_summary(tt, pt, b, prep=prep_t)
    del pt

    # 鲁棒性：只扰动输入，目标保持干净
    rob = {}
    if not args.no_robustness:
        rng = np.random.RandomState(args.seed)
        conds = [("noise_0.01", "noise", 0.01), ("noise_0.05", "noise", 0.05),
                 ("missing_0.05", "missing", 0.05),
                 ("missing_0.10", "missing", 0.10)]
        for ci, (cname, kind, level) in enumerate(conds):
            r2 = np.random.RandomState(args.seed + 101 * (ci + 1))
            if kind == "noise":
                Xp = Xt_c + r2.normal(0, level, Xt_c.shape)
                Xp = Xp.astype(Xt_c.dtype)
            else:
                mask = r2.rand(*Xt_c.shape) < level
                Xp = Xt_c.copy()
                Xp[mask] = 0.0
            pp, _ = M.predict_windows(model, model_name, Xp, b["test_X"],
                                      L, H, device, max_windows=max_w,
                                      gap_positions=gaps.get("test"))
            mm = _pred_summary(tt, pp, b, prep=prep_t)
            del pp
            rob[cname] = {
                **mm,
                "delta_mae": mm["mae"] - met_t["mae"],
                "rel_mae": (mm["mae"] - met_t["mae"]) / max(met_t["mae"], 1e-12),
                "delta_mape": mm["mape"] - met_t["mape"],
            }

    lat_med, lat_p95 = M.latency_ms(model, model_name, b["train_X"].shape[1],
                                    L, H, device)

    result = {
        "schema_version": SCHEMA, "package": "forecasting",
        "model": model_name, "dataset": dataset, "horizon": H,
        "status": "ok",
        "dataset_meta": {
            "n_features": b["meta"]["n_features"],
            "n_train": int(len(b["train_X"])),
            "n_val": int(len(b["val_X"])),
            "n_test": int(len(b["test_X"])),
            "sampling_seconds": b["sampling_seconds"],
            "split_idx": b["meta"].get("split_idx"),
            "val_end": b["meta"].get("val_end"),
        },
        "config": {
            "seq_len": L, "pred_len": H, "epochs": args.epochs,
            "batch_size": args.batch_size, "max_batches": args.max_batches,
            "lr": args.lr, "seed": args.seed, "grad_clip": cfg.grad_clip,
            "scaler": "standard", "device": str(device),
            "eval_max_windows": max_w, "input_clip": bool(use_clip),
            "use_clean": getattr(args, "use_clean", None),
            "cleaning_version": b["meta"].get("cleaning_version"),
        },
        "eval_windows": {"val": n_eval_v, "test": n_eval_t},
        "training": {
            "train_time_s": float(train_s), "last_train_mse": float(last_loss),
            "train_windows": int(len(D.valid_window_starts(
                len(b["train_X"]), L + H, gaps.get("train")))),
            "params": int(params), "size_bytes": int(size_bytes),
        },
        "latency": {"batch_size": 1, "median_ms": float(lat_med),
                    "p95_ms": float(lat_p95), "device": str(device),
                    "warmup": 20, "repeats": 200},
        "metrics": {"val": met_v, "test": met_t, "robustness": rob},
        "files": ({"predictions": "predictions.npz"} if save_pred else {}),
        "elapsed_s": float(time.time() - t0),
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] {model_name:14s} {dataset:16s} H={H} "
          f"MAE={met_t['mae']:.4f} RMSE={met_t['rmse']:.4f} "
          f"MAPE={met_t['mape']:.2f}% P95={met_t['p95_ape']:.1f}% "
          f"ER5={met_t['er5_pct']:.2f}% params={params:,} "
          f"lat={lat_med:.2f}ms", flush=True)
    return result


# ----------------------------------------------------------------------
# 汇总
# ----------------------------------------------------------------------
def _iter_metrics():
    seen = set()
    for base in (OUT, ROLLING_DIR, HERE):
        for pat in ("*/*/metrics.json", "*/*/H*/metrics.json"):
            for p in sorted(base.glob(pat)):
                if p in seen:
                    continue
                seen.add(p)
                yield json.loads(p.read_text(encoding="utf-8"))


def summarize(tag=None):
    tag = tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    rows = []
    for r in _iter_metrics():
        if r.get("status") != "ok":
            continue
        m = r["metrics"]["test"]
        rb = r["metrics"].get("robustness", {})
        rows.append({
            "model": r["model"], "dataset": r["dataset"],
            "mode": r.get("mode", "direct"),
            "horizon": r["horizon"],
            "params": r["training"]["params"],
            "size_bytes": r["training"]["size_bytes"],
            "latency_ms": r["latency"]["median_ms"],
            "mae": m["mae"], "rmse": m["rmse"], "mape": m["mape"],
            "p95_ape": m["p95_ape"], "er5_pct": m["er5_pct"],
            "mape_floor": m.get("mape_floor", np.nan),
            "mae_noise_0.01": rb.get("noise_0.01", {}).get("mae", np.nan),
            "mae_noise_0.05": rb.get("noise_0.05", {}).get("mae", np.nan),
            "mae_missing_0.05": rb.get("missing_0.05", {}).get("mae", np.nan),
            "mae_missing_0.10": rb.get("missing_0.10", {}).get("mae", np.nan),
            "train_time_s": r["training"]["train_time_s"],
            "n_features": r["dataset_meta"]["n_features"],
            "n_test": r["dataset_meta"]["n_test"],
        })
    if not rows:
        print("[summary] no metrics found")
        return
    cols = list(rows[0].keys())
    csv_path = SUMMARY_DIR / "SUMMARY.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    ts_csv = SUMMARY_DIR / f"SUMMARY_{tag}.csv"
    shutil.copyfile(csv_path, ts_csv)
    print(f"[summary] wrote {csv_path} rows={len(rows)} "
          f"(timestamped: {ts_csv.name})", flush=True)
    _write_md(rows, SUMMARY_DIR / "SUMMARY.md")
    ts_md = SUMMARY_DIR / f"SUMMARY_{tag}.md"
    shutil.copyfile(SUMMARY_DIR / "SUMMARY.md", ts_md)
    print(f"[summary] wrote timestamped copy {ts_md}", flush=True)


def _write_md(rows, path=None):
    path = Path(path) if path is not None else SUMMARY_DIR / "SUMMARY.md"
    lines = ["# 时序预测汇总", "",
             "- `mode` 列区分 `direct`（直接窗口预测）与 `rolling`（滚动递推预测）；"
             "两者使用相同的数据划分与评估指标口径。",
             "- 指标为反标准化后的物理量纲；主口径 MAPE/P95-APE/ER5 只统计",
             "  `|y| > 1% * P99(|y|)` 的点（与旧报告一致）；`mape_floor` 为",
             "  `max(|y|, 0.01*train_std_c)` 的辅助口径。",
             "- MAE/RMSE/MAPE 先逐通道再宏平均；pooled 值见 metrics.json。",
             "- 延迟为 batch=1 中位数，训练设备；大小为参数+buffer 字节数。", ""]
    modes_all = sorted({r["mode"] for r in rows})

    for H in sorted({r["horizon"] for r in rows}):
        sub = [r for r in rows if r["horizon"] == H]
        lines += [f"## H={H} 主指标", "",
                  "| mode | model | dataset | MAE | RMSE | MAPE(%) | P95-APE(%) | ER5(%) |",
                  "|---|---|---|---:|---:|---:|---:|---:|"]
        for r in sorted(sub, key=lambda x: (x["mode"], x["dataset"], x["mae"])):
            lines.append(
                f"| {r['mode']} | {r['model']} | {r['dataset']} | "
                f"{r['mae']:.4f} | {r['rmse']:.4f} | {r['mape']:.2f} | "
                f"{r['p95_ape']:.2f} | {r['er5_pct']:.2f} |")
        lines.append("")

    # 各数据集 MAE 透视（按 mode 分开）
    h1 = [r for r in rows if r["horizon"] == 1]
    lines += ["## 各数据集 MAE（H=1，物理量纲）", ""]
    for mode in sorted({r["mode"] for r in h1}) if h1 else []:
        sub = [r for r in h1 if r["mode"] == mode]
        ds_list = sorted({r["dataset"] for r in sub})
        h1_models = sorted({r["model"] for r in sub})
        lines += [f"### {mode} 模式", "",
                  "| model | " + " | ".join(ds_list) + " | mean |",
                  "|---|" + "|".join(["---:"] * (len(ds_list) + 1)) + "|"]
        for m in h1_models:
            vals = {r["dataset"]: r["mae"] for r in sub if r["model"] == m}
            arr = [vals.get(d, float("nan")) for d in ds_list]
            lines.append(f"| {m} | " + " | ".join(
                "—" if v != v else f"{v:.4f}" for v in arr
            ) + f" | {np.nanmean(arr):.4f} |")
        lines.append("")

    # 稳定性：每个模型在数据集上的 MAE 统计与排名（按 H、mode 分开）
    lines += ["## 跨数据集稳定性（MAE，越低越好）", ""]
    for H in sorted({r["horizon"] for r in rows}):
        for mode in modes_all:
            sub = [r for r in rows
                   if r["horizon"] == H and r["mode"] == mode]
            if not sub:
                continue
            lines += [f"### H={H} · {mode} 模式", "",
                      "| model | n | mean MAE | std MAE | min MAE | mean rank | "
                      "rank std | worst rank | top3 | wins |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            by_ds = {}
            for r in sub:
                by_ds.setdefault(r["dataset"], []).append(r)
            ranks = {r["model"]: [] for r in sub}
            for ds, arr in by_ds.items():
                arr = sorted(arr, key=lambda x: x["mae"])
                for i, r in enumerate(arr, 1):
                    ranks[r["model"]].append(i)
            for model in sorted(ranks):
                rs = [r for r in sub if r["model"] == model]
                maes = np.array([r["mae"] for r in rs], dtype=float)
                rr = np.array(ranks[model], dtype=float)
                lines.append(
                    f"| {model} | {len(maes)} | {maes.mean():.4f} | "
                    f"{maes.std():.4f} | {maes.min():.4f} | {rr.mean():.2f} | "
                    f"{rr.std():.2f} | {int(rr.max())} | "
                    f"{int((rr <= 3).sum())} | {int((rr == 1).sum())} |")
            lines.append("")

    # 鲁棒性（rolling 无扰动指标，仅列 direct）
    lines += ["## 鲁棒性（SWaT H=1，direct 模式，测试集 MAE）", "",
              "| model | clean | noise 0.01 | noise 0.05 | missing 5% | missing 10% |",
              "|---|---:|---:|---:|---:|---:|"]
    sw1 = [r for r in rows if r["dataset"] == "swat"
           and r["horizon"] == 1 and r["mode"] == "direct"]
    for r in sorted(sw1, key=lambda x: x["mae"]):
        def cell(v):
            return ("—" if v is None or not np.isfinite(v) else
                    f"{v:.4f} ({v - r['mae']:+.4f})")
        lines.append(f"| {r['model']} | {r['mae']:.4f} | "
                     f"{cell(r.get('mae_noise_0.01'))} | "
                     f"{cell(r.get('mae_noise_0.05'))} | "
                     f"{cell(r.get('mae_missing_0.05'))} | "
                     f"{cell(r.get('mae_missing_0.10'))} |")
    lines.append("")

    # 规模/延迟
    lines += ["## 规模与实时性（SWaT）", "",
              "| mode | model | params | size | latency(ms) |",
              "|---|---|---:|---:|---:|"]
    sw = [r for r in rows if r["dataset"] == "swat" and r["horizon"] == 1]
    for r in sorted(sw, key=lambda x: (x["mode"], x["params"])):
        lines.append(f"| {r['mode']} | {r['model']} | {r['params']:,} | "
                     f"{r['size_bytes'] / 1e6:.3f} MB | "
                     f"{r['latency_ms']:.3f} |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[summary] wrote {path}", flush=True)


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="forecasting runner")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--horizons", nargs="*", type=int, default=[1])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--max-batches", type=int, default=800)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seq-len", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--eval-max-windows", type=int, default=None,
                    help="H>1 时每个 split 评估窗口上限；None=默认 5000，"
                         "<=0 表示不抽样（全量）")
    ap.add_argument("--save-horizon-predictions", action="store_true",
                    help="H>1 也保存 predictions.npz（默认不保存，避免占满磁盘）")
    ap.add_argument("--no-robustness", action="store_true")
    ap.add_argument("--no-input-clip", action="store_true",
                    help="关闭训练段 0.1%%/99.9%% 输入裁剪（裁剪敏感性分析）")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.epochs, args.max_batches = 1, 2
        args.datasets = args.datasets or ["swat"]
        args.models = args.models or ["tcn"]
        args.no_robustness = True
    if args.summary:
        summarize()
        return
    datasets = D.DATASETS if (not args.datasets or args.datasets == ["all"]) \
        else args.datasets
    models = M.MODEL_NAMES if (not args.models or args.models == ["all"]) \
        else args.models
    device = resolve_device(args.device)
    print(f"[run] device={device} datasets={len(datasets)} "
          f"models={len(models)} horizons={args.horizons}", flush=True)
    for ds in datasets:
        for model in models:
            for H in args.horizons:
                out_dir = OUT / model / ds
                if H != 1:
                    out_dir = out_dir / f"H{H}"
                if (out_dir / "metrics.json").exists() and not args.force:
                    print(f"[skip] {model} {ds} H={H}: cached")
                    continue
                try:
                    run_one(model, ds, H, args, device)
                except Exception as exc:  # noqa: BLE001
                    print(f"[fail] {model} {ds} H={H}: "
                          f"{type(exc).__name__}: {exc}", flush=True)
                    traceback.print_exc()
    summarize()


if __name__ == "__main__":
    main()
