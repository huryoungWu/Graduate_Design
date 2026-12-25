# -*- coding: utf-8 -*-
"""多步预测批量评测（直接窗口预测 + 滚动递推预测），可断点续跑。

支持命令行列表选项（可写 `"[1,10,20]"`、`"1,10,20"` 或空格分隔）。
`--mode` 默认 `both`，即 direct（直接窗口）与 rolling（滚动递推）一起运行，
也可指定单一模式 `--mode direct` 或 `--mode rolling`：

    # 默认同时运行 direct + rolling 两种模式
    python -I forecasting/run_horizon_sweep.py \
        --horizons "[1,10,20]" \
        --datasets "[swat,wadi,mianyang,wuhan]" \
        --models "[itransformer,transformer,s_revin_res,tcn]"

    # 只运行某一种模式
    python -I forecasting/run_horizon_sweep.py \
        --horizons "[1,10,20]" --mode rolling \
        --datasets "[batadal,sml_machine-1-1]" \
        --models "[itransformer,s_revin_res,tcn]"

direct：每个 H 独立训练一个预测 H 步的模型。
rolling：每个模型/数据集只训练一次一步模型（L=60 -> 1），评估 H 步时把上一步
预测值追加到历史窗口末尾、丢弃最老一步，递归前向 H 次；每个 H 的指标对
t+1…t+H 共 H 步输出取平均。

--models 支持简写：`s_revin_res` = `itransformer_s_revin_res`，
`s_revin_res_msconv` = `itransformer_s_revin_res_msconv`，
`msconv` / `fft` / `combo_acc` 等同样可解析。

结果路径：
- direct 模式：`forecasting/direct/<model>/<dataset>/metrics.json`（H=1）与
  `forecasting/direct/<model>/<dataset>/H<H>/metrics.json`（H>1）。
- rolling 模式：`forecasting/rolling/<model>/<dataset>/H<H>/metrics.json`。
- 运行结束自动把本次所选范围的结果写入 md 报告
  （默认带时间戳 `forecasting/HORIZON_RUN_RESULTS_<YYYYMMDD_HHMMSS>.md`，
  同时更新最新副本 `HORIZON_RUN_RESULTS.md`；可用 `--report-md` 指定，
  支持 `{timestamp}` 占位符）。

H>1 时每个 split 默认等间距抽取最多 5000 个窗口评估；H=1 默认全量窗口。
`--out-root <dir>` 可把 direct/rolling 结果隔离写到临时目录（试运行用）。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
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
import run as R  # noqa: E402
import horizon_report as HR  # noqa: E402

MAIN_MODELS = [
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
    "itransformer_s_revin_res_msconv",
    "itransformer_s_revin_res_decomp",
    "itransformer_s_revin_res_fft",
    "itransformer_s_revin_res_combo",
    "itransformer_s_revin_res_combo_acc",
    "itransformer", "graph_wavenet", "transformer", "lstm",
    "seq2seq_lstm", "rnn", "micn", "timesnet", "tcn", "moderntcn",
]

MODEL_ALIASES = {}


def _build_model_aliases():
    # 精确模型名优先，避免 `tcn` 这类真实模型名被变体后缀别名覆盖
    for name in M.MODEL_NAMES:
        MODEL_ALIASES[name.lower()] = name
    for name in M.MODEL_NAMES:
        k = name.lower()
        if k.startswith("itransformer_"):
            MODEL_ALIASES.setdefault(k[len("itransformer_"):], name)
    for name in M.MODEL_NAMES:
        k = name.lower()
        if k.startswith("itransformer_s_revin_res_"):
            MODEL_ALIASES.setdefault(
                k[len("itransformer_s_revin_res_"):], name)


_build_model_aliases()


# ----------------------------------------------------------------------
# 列表参数解析
# ----------------------------------------------------------------------
def parse_bool_flag(values):
    """解析布尔值参数：True/False、1/0、yes/no、on/off。"""
    if isinstance(values, bool):
        return values
    s = str(values).strip().lower()
    if s in ("true", "1", "yes", "y", "t", "on"):
        return True
    if s in ("false", "0", "no", "n", "f", "off"):
        return False
    raise SystemExit(f"无法解析布尔值 {values!r}；请使用 True 或 False")


def parse_list_arg(values, name="option"):
    """把 `[a,b,c]`、`a,b,c` 或空格分隔的多个参数解析为字符串列表。"""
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


def parse_horizons(values):
    toks = parse_list_arg(values, "horizons")
    hs = []
    for t in toks:
        try:
            h = int(t)
        except ValueError:
            raise SystemExit(f"无法解析预测步长 {t!r}；示例：--horizons \"[1,10,20]\"")
        if h <= 0:
            raise SystemExit(f"预测步长 H 必须为正整数，收到 {h}")
        if h not in hs:
            hs.append(h)
    return sorted(hs)


def resolve_datasets(values):
    toks = [t.lower() for t in parse_list_arg(values, "datasets")]
    if "all" in toks:
        return list(D.DATASETS)
    out = []
    for t in toks:
        if t not in D.DATASETS:
            raise SystemExit(
                f"未知数据集 {t!r}；可选：{', '.join(D.DATASETS)} 或 all")
        if t not in out:
            out.append(t)
    return out


def resolve_models(values):
    toks = parse_list_arg(values, "models")
    if any(t.lower() == "all" for t in toks):
        return list(MAIN_MODELS)
    out = []
    for t in toks:
        key = t.lower()
        if key not in MODEL_ALIASES:
            opts = sorted(set(MAIN_MODELS))
            raise SystemExit(
                f"未知模型 {t!r}。示例：[itransformer,transformer,"
                f"s_revin_res,tcn]；可选主模型：{', '.join(opts)}")
        m = MODEL_ALIASES[key]
        if m not in out:
            out.append(m)
    return out


def normalize_modes(values):
    """解析 --mode；默认 both = direct 与 rolling 两种模式都运行。"""
    toks = parse_list_arg(values, "mode")
    out = []
    for raw in toks:
        v = raw.strip().lower()
        if v in ("both", "all", "both_modes", "两种", "全部"):
            picked = ["direct", "rolling"]
        elif v in ("direct", "window", "direct_window", "直接", "直接窗口"):
            picked = ["direct"]
        elif v in ("rolling", "recursive", "roll", "滚动", "滚动递推"):
            picked = ["rolling"]
        else:
            raise SystemExit(
                f"未知模式 {raw!r}；可选 direct / rolling / both"
                "（默认 both：同时运行直接窗口与滚动递推）")
        for m in picked:
            if m not in out:
                out.append(m)
    return out


# ----------------------------------------------------------------------
# 路径与已完成判断
# ----------------------------------------------------------------------
def direct_path(model, dataset, horizon, out_root, filename="metrics.json"):
    base = (Path(out_root) / "direct") if out_root else (HERE / "direct")
    d = base / model / dataset
    if horizon != 1:
        d = d / f"H{horizon}"
    return d / filename


def rolling_path(model, dataset, horizon, out_root, filename="metrics.json"):
    base = (Path(out_root) / "rolling") if out_root else (HERE / "rolling")
    return base / model / dataset / f"H{horizon}" / filename


def metrics_path(mode, model, dataset, horizon, out_root):
    if mode == "direct":
        return direct_path(model, dataset, horizon, out_root)
    return rolling_path(model, dataset, horizon, out_root)


def effective_max_windows(eval_max_windows, horizon):
    if eval_max_windows is None:
        return 5000 if horizon > 1 else None
    if int(eval_max_windows) <= 0:
        return None
    return int(eval_max_windows)


# ----------------------------------------------------------------------
# 滚动递推预测
# ----------------------------------------------------------------------
@torch.inference_mode()
def predict_rolling_windows(model, name, X_input, X_target, seq_len, horizon,
                            device, batch=1024, max_windows=None,
                            gap_positions=None):
    """用一步模型逐个窗口滚动递推 horizon 步。

    X_input / X_target: [N, C]（标准化、训练段裁剪后的输入 / 干净目标）
    返回 pred [M, H, C], true [M, H, C]；跨时间空档窗口自动跳过。

    递推过程（每个窗口独立）：
        hist = [x_{t-L+1}, ..., x_t]           # 60 步真实观测
        for h in 1..H:
            x̂_{t+h} = model(hist)[:, -1, :]    # 一步模型输出下一步
            hist = [hist[1:], x̂_{t+h}]          # 滑一格，用预测值补末尾
    """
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
        xw = v_in[pos, :, :seq_len].transpose(0, 2, 1)  # [B, L, C]
        hist = torch.from_numpy(np.ascontiguousarray(xw)).float().to(device)
        outs = []
        for _ in range(int(horizon)):
            if name == "seq2seq_lstm":
                out = model(hist, target_len=1)
            else:
                out = model(hist)
            nxt = out[:, -1:, :]  # [B, 1, C]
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


def _metric_block(tt, pt, b, prep):
    return R._pred_summary(tt, pt, b, prep=prep)


def run_rolling_group(model_name, dataset, horizons, args, device, out_root):
    """训练一次一步模型，再对列表中所有待完成的 H 做滚动递推评估。"""
    b = D.load(dataset)
    L = args.seq_len
    gaps = b.get("gaps") or {"train": [], "val": [], "test": []}
    use_clip = not bool(getattr(args, "no_input_clip", False))
    if len(b["train_X"]) <= L + max(horizons):
        raise RuntimeError(f"{dataset}: too few rows for horizons={horizons}")
    if use_clip:
        Xtr_c, Xv_c, Xt_c = D.clip_train(b["train_X"], b["val_X"], b["test_X"])
    else:
        Xtr_c, Xv_c, Xt_c = b["train_X"], b["val_X"], b["test_X"]
    t0 = time.time()
    cfg = M.TrainConfig(seq_len=L, pred_len=1, epochs=args.epochs,
                        batch_size=args.batch_size,
                        max_batches=args.max_batches, lr=args.lr,
                        seed=args.seed)
    model, train_s, last_loss = M.train_model(
        model_name, Xtr_c, cfg, device, gap_positions=gaps.get("train"))
    params, size_bytes = M.param_stats(model)
    lat_med, lat_p95 = M.latency_ms(model, model_name, b["train_X"].shape[1],
                                    L, 1, device)
    results = []
    for H in horizons:
        teval = time.time()
        max_w = effective_max_windows(args.eval_max_windows, H)
        pv, tv = predict_rolling_windows(
            model, model_name, Xv_c, b["val_X"], L, H, device,
            max_windows=max_w, gap_positions=gaps.get("val"))
        pt, tt = predict_rolling_windows(
            model, model_name, Xt_c, b["test_X"], L, H, device,
            max_windows=max_w, gap_positions=gaps.get("test"))
        n_eval_v, n_eval_t = int(len(pv)), int(len(pt))
        exclude_idx = R._integral_exclude_idx(b)
        prep_v = R._prep_phys_metrics(tv, b["scaler_mean"], b["scaler_scale"],
                                      b["train_std"], exclude_idx=exclude_idx)
        met_v = _metric_block(tv, pv, b, prep_v)
        del prep_v, pv, tv
        prep_t = R._prep_phys_metrics(tt, b["scaler_mean"], b["scaler_scale"],
                                      b["train_std"], exclude_idx=exclude_idx)
        met_t = _metric_block(tt, pt, b, prep_t)
        # 鲁棒性：只扰动测试输入，目标保持干净（与 run.py 口径一致）
        rob = {}
        if not getattr(args, "no_robustness", False):
            conds = [("noise_0.01", "noise", 0.01),
                     ("noise_0.05", "noise", 0.05),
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
                pp, _ = predict_rolling_windows(
                    model, model_name, Xp, b["test_X"], L, H, device,
                    max_windows=max_w, gap_positions=gaps.get("test"))
                mm = _metric_block(tt, pp, b, prep_t)
                del pp
                rob[cname] = {
                    **mm,
                    "delta_mae": mm["mae"] - met_t["mae"],
                    "rel_mae": ((mm["mae"] - met_t["mae"])
                                / max(met_t["mae"], 1e-12)),
                    "delta_mape": mm["mape"] - met_t["mape"],
                }
        del prep_t, pt, tt
        result = {
            "schema_version": R.SCHEMA, "package": "forecasting",
            "model": model_name, "dataset": dataset, "horizon": H,
            "mode": "rolling", "base_pred_len": 1, "status": "ok",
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
                "seq_len": L, "pred_len": H, "base_pred_len": 1,
                "mode": "rolling", "epochs": args.epochs,
                "batch_size": args.batch_size,
                "max_batches": args.max_batches, "lr": args.lr,
                "seed": args.seed, "grad_clip": cfg.grad_clip,
                "scaler": "standard", "device": str(device),
                "eval_max_windows": max_w, "input_clip": bool(use_clip),
                "use_clean": bool(getattr(args, "use_clean", True)),
                "cleaning_version": b["meta"].get("cleaning_version"),
            },
            "eval_windows": {"val": n_eval_v, "test": n_eval_t},
            "training": {
                "train_time_s": float(train_s),
                "last_train_mse": float(last_loss),
                "train_windows": int(len(D.valid_window_starts(
                    len(b["train_X"]), L + 1, gaps.get("train")))),
                "params": int(params), "size_bytes": int(size_bytes),
                "shared_across_horizons": True,
            },
            "latency": {"batch_size": 1, "median_ms": float(lat_med),
                        "p95_ms": float(lat_p95), "device": str(device),
                        "warmup": 20, "repeats": 200,
                        "note": "one-step forward latency"},
            "metrics": {"val": met_v, "test": met_t, "robustness": rob},
            "files": {},
            "elapsed_s": float(time.time() - teval),
            "train_elapsed_s": float(time.time() - t0),
        }
        out = rolling_path(model_name, dataset, H, out_root)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        print(f"[ok] {model_name:28s} {dataset:16s} H={H:<3d} mode=rolling "
              f"MAE={met_t['mae']:.4f} RMSE={met_t['rmse']:.4f} "
              f"MAPE={met_t['mape']:.2f}% P95={met_t['p95_ape']:.1f}% "
              f"ER5={met_t['er5_pct']:.2f}%", flush=True)
        results.append(result)
    return results


# ----------------------------------------------------------------------
# md 报告
# ----------------------------------------------------------------------
def _fmt4(v):
    return f"{v:.4f}"


def _praw(v):
    return f"{v:.2f}%"


def _mean(xs):
    return sum(xs) / len(xs)


def _write_single_mode_report(path, mode, models, datasets, horizons, out_root,
                              eval_max_windows=None, quiet=False):
    data = {}
    for H in horizons:
        for ds in datasets:
            for m in models:
                p = metrics_path(mode, m, ds, H, out_root)
                if not p.exists():
                    continue
                try:
                    r = json.loads(p.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    continue
                if r.get("status") == "ok":
                    data[(m, ds, H)] = r

    L = []
    add = L.append
    add(f"# 多步预测运行结果（{mode} 模式）")
    add("")
    add(f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    add(f"- 预测模式：**{mode}**（"
        + ("滚动递推 rolling" if mode == "rolling"
           else "直接窗口 direct") + "）")
    add(f"- 预测步长 H：{horizons}")
    add(f"- 数据集（{len(datasets)}）：" + "、".join(f"`{d}`" for d in datasets))
    add(f"- 模型（{len(models)}）："
        + "、".join(HR.SHORT.get(m, m) for m in models))
    add("")
    add("## 1. 实验口径")
    add("")
    add("- 输入窗口 `L=60`；训练：MSE、Adam `lr=1e-4`、batch 256、"
        "10 epoch × 800 batch、seed 42，训练输入按训练段 0.1%/99.9% 裁剪。")
    if mode == "direct":
        add("- **直接窗口预测**：对每个 H 独立训练一个 `pred_len=H` 的模型，"
            "输入过去 60 步，一次输出未来 H 步（t+1…t+H），"
            "测试指标对这 H 步输出取平均。")
    else:
        add("- **滚动递推预测**：每个 (模型, 数据集) 只训练一次一步模型"
            "（`pred_len=1`）。预测 H 步时从真实 60 步历史开始，每步取模型"
            "输出作为下一步值，将其追加到窗口末尾并丢弃最老一步，再前向"
            "预测下一步，共递推 H 次；每个 H 的测试指标对 t+1…t+H 的 H 个"
            "递推输出取平均。H 列表共用同一次训练。")
    if eval_max_windows is None:
        cap_txt = ("H>1 默认每个 split 等间距最多抽取 5000 个窗口，"
                   "H=1 默认全量窗口")
    elif int(eval_max_windows) <= 0:
        cap_txt = "所有 H 每个 split 均评估全量窗口（未抽样）"
    else:
        cap_txt = (f"本次所有 H 每个 split 等间距最多抽取 "
                   f"{int(eval_max_windows)} 个窗口")
    add(f"- 评估：{cap_txt}；只评测干净输入。"
        "测试指标为反标准化后的物理量纲、逐通道宏平均，"
        "MAPE/P95-APE/ER5 只统计 `|y| > 1%·P99(|y|)` 的有效点。")
    if out_root:
        add(f"- 本次输出根目录：`{Path(out_root)}`（隔离模式）。")
    else:
        add(f"- 结果目录："
            + ("`forecasting/rolling/<model>/<dataset>/H<H>/metrics.json`"
               if mode == "rolling"
               else "`forecasting/direct/<model>/<dataset>/[H<H>/]metrics.json`"))
    add("")

    add("## 2. 完成情况")
    add("")
    add("| 预测步长 H | 已完成模型数 | 数据集数 | 已完成运行数 |")
    add("|---:|---:|---:|---:|")
    for H in horizons:
        ms = [m for m in models
              if any((m, ds, H) in data for ds in datasets)]
        dss = [ds for ds in datasets
               if any((m, ds, H) in data for m in models)]
        nrun = sum(1 for m in models for ds in datasets
                   if (m, ds, H) in data)
        add(f"| {H} | {len(ms)}/{len(models)} | {len(dss)}/{len(datasets)} "
            f"| {nrun}/{len(models) * len(datasets)} |")
    add("")

    # 排名
    rk = {}  # (H, key, ds) -> {model: rank}
    for H in horizons:
        for key, _ in HR.METRICS:
            for ds in datasets:
                vals = {m: float(data[(m, ds, H)]["metrics"]["test"][key])
                        for m in models if (m, ds, H) in data}
                if vals:
                    rk[(H, key, ds)] = HR.rank_map(vals)

    def model_mean_rank(H, m, key):
        vals = [rk[(H, key, ds)][m] for ds in datasets
                if (H, key, ds) in rk and m in rk[(H, key, ds)]]
        return _mean(vals) if vals else float("nan")

    def five_avg(H, m):
        vals = [model_mean_rank(H, m, k) for k, _ in HR.METRICS]
        vals = [v for v in vals if v == v]
        return _mean(vals) if vals else float("nan")

    add("## 3. 各预测步长的模型综合排名")
    add("")
    add("每张表按五指标平均排名升序；各列为在可用数据集上的平均排名"
        "（1=最好，只在本次所选模型内排名）。")
    add("")
    idx = 0
    for H in horizons:
        ms = [m for m in models if any((m, ds, H) in data for ds in datasets)]
        if not ms:
            continue
        idx += 1
        add(f"### 3.{idx} H={H}")
        add("")
        add("| 模型 | MAE | RMSE | MAPE | P95-APE | ER5 | 五指标平均排名 | MAE第1次数 |")
        add("|---|---:|---:|---:|---:|---:|---:|---:|")
        wins = {}
        for m in ms:
            wins[m] = sum(1 for ds in datasets
                          if (H, "mae", ds) in rk
                          and rk[(H, "mae", ds)].get(m) == 1)
        order = sorted(ms, key=lambda x: (five_avg(H, x), x))
        for m in order:
            cells = []
            for key, _ in HR.METRICS:
                v = model_mean_rank(H, m, key)
                cells.append("—" if v != v else f"{v:.2f}")
            add(f"| {HR.SHORT.get(m, m)} | " + " | ".join(cells)
                + f" | {five_avg(H, m):.2f} | {wins[m]} |")
        add("")

    add("## 4. 各预测步长逐数据集 MAE")
    add("")
    idx = 0
    for H in horizons:
        ms = [m for m in models if any((m, ds, H) in data for ds in datasets)]
        if not ms:
            continue
        idx += 1
        add(f"### 4.{idx} H={H}")
        add("")
        add("| 模型 | " + " | ".join(HR.SHORT_DS.get(d, d) for d in datasets)
            + " | MAE平均排名 | 五指标平均排名 |")
        add("|---|" + "|".join(["---:"] * (len(datasets) + 2)) + "|")
        for m in sorted(ms, key=lambda x: (five_avg(H, x), x)):
            cells = []
            for ds in datasets:
                if (m, ds, H) in data:
                    cells.append(_fmt4(
                        float(data[(m, ds, H)]["metrics"]["test"]["mae"])))
                else:
                    cells.append("—")
            mr = model_mean_rank(H, m, "mae")
            add(f"| {HR.SHORT.get(m, m)} | " + " | ".join(cells)
                + f" | {mr:.2f} | {five_avg(H, m):.2f} |")
        add("")

    add("## 5. 逐数据集完整指标（测试集）")
    add("")
    add("每张表列出所选模型在各 H 下的全部五项测试指标。")
    add("")
    di = 0
    for ds in datasets:
        rows = [(m, H) for m in models for H in horizons
                if (m, ds, H) in data]
        if not rows:
            continue
        di += 1
        add(f"### 5.{di} `{ds}`")
        add("")
        add("| 模型 | H | MAE | RMSE | MAPE | P95-APE | ER5 | 参数量 | 延迟(ms) | 评估窗口(测试) |")
        add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m, H in rows:
            r = data[(m, ds, H)]
            mt = r["metrics"]["test"]
            ev = r.get("eval_windows", {}).get("test")
            if ev is None:
                ev = max(0, int(r.get("dataset_meta", {}).get("n_test", 0))
                         - int(r.get("config", {}).get("seq_len", 60)) - H + 1)
            add(f"| {HR.SHORT.get(m, m)} | {H} | {_fmt4(mt['mae'])} | "
                f"{_fmt4(mt['rmse'])} | {_praw(mt['mape'])} | "
                f"{_praw(mt['p95_ape'])} | {_praw(mt['er5_pct'])} | "
                f"{int(r['training']['params']):,} | "
                f"{float(r['latency']['median_ms']):.3f} | {int(ev):,} |")
        add("")

    add("## 6. 说明")
    add("")
    add("- 每个 (模型, 数据集, H) 的原始结果在其 `metrics.json` 中，包含训练配置、"
        "验证/测试指标、参数量、延迟、评估窗口数等。")
    if mode == "rolling":
        add("- 滚动递推中同一 (模型, 数据集) 的各个 H 共用同一次训练；"
            "`train_time_s` 记录的是这次一步模型训练时间。"
            "每一步推断只使用上一步预测值，不使用未来真值。")
    add("- 断点续跑：重跑相同命令会自动跳过已有 `metrics.json` 的项；"
        "`--force` 可强制重跑。")
    add("")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(L), encoding="utf-8")
    if not quiet:
        print(f"[report] wrote {path}", flush=True)


def write_md_report(path, modes, models, datasets, horizons, out_root,
                    eval_max_windows=None):
    """把所选模式（direct / rolling / 两者）的结果写入同一个 md 文件。"""
    if isinstance(modes, str):
        modes = [modes]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(modes) == 1:
        _write_single_mode_report(path, modes[0], models, datasets, horizons,
                                  out_root, eval_max_windows)
        return
    # 两种模式：先分别渲染，再把子标题降一级合并到同一个 md
    chunks = []
    for mode in modes:
        tmp = Path(tempfile.gettempdir()) / (
            f"horizon_report_{mode}_{os.getpid()}.md")
        _write_single_mode_report(tmp, mode, models, datasets, horizons,
                                  out_root, eval_max_windows, quiet=True)
        text = tmp.read_text(encoding="utf-8")
        tmp.unlink(missing_ok=True)
        demoted = re.sub(r"^(#{1,5}) ", r"#\1 ", text, flags=re.M)
        chunks.append(demoted.rstrip() + "\n")
    mode_txt = "、".join(
        "direct（直接窗口 direct）" if m == "direct"
        else "rolling（滚动递推 rolling）" for m in modes)
    head = [
        f"# 多步预测运行结果（{' + '.join(modes)} 模式）",
        "",
        f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 运行模式：{mode_txt}",
        f"- 预测步长 H：{horizons}",
        f"- 数据集（{len(datasets)}）：" + "、".join(f"`{d}`" for d in datasets),
        f"- 模型（{len(models)}）："
        + "、".join(HR.SHORT.get(m, m) for m in models),
        "",
        "> 下面按模式分别给出完整结果；direct 与 rolling 使用相同的数据划分、"
        "预处理与评估指标口径。",
        "",
    ]
    path.write_text("\n".join(head) + "\n".join(chunks), encoding="utf-8")
    print(f"[report] wrote {path}", flush=True)


# ----------------------------------------------------------------------
# 主程序
# ----------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(
        description="多步预测 horizon sweep（direct 直接窗口 / rolling 滚动递推）")
    ap.add_argument("--horizons", nargs="+", default=["10", "20", "30", "40", "50", "60"],
                    help='预测步长列表，例如 --horizons "[1,10,20]"')
    ap.add_argument("--mode", nargs="+", default=["direct"],
                    help="direct / rolling / both；默认 both，同时运行直接窗口"
                         "与滚动递推两种模式（也可写 --mode direct rolling）")
    ap.add_argument("--datasets", nargs="+", default=["all"],
                    help='数据集列表，例如 --datasets "[swat,wadi,mianyang,wuhan]"')
    ap.add_argument("--models", nargs="+", default=["all"],
                    help='模型列表，例如 --models "[itransformer,transformer,s_revin_res,tcn]"')
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--max-batches", type=int, default=800)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seq-len", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-max-windows", type=int, default=None,
                    help="H>1 每个 split 评估窗口上限；None=H>1 默认 5000、"
                         "H=1 全量；<=0 表示不抽样")
    ap.add_argument("--no-input-clip", action="store_true",
                    help="关闭训练段 0.1%%/99.9%% 输入裁剪（裁剪敏感性分析）")
    ap.add_argument("--no-robustness", action="store_true",
                    help="关闭鲁棒性扰动评测（默认开启：noise 1%%/5%%、"
                         "missing 5%%/10%%）")
    ap.add_argument("--use-clean", type=parse_bool_flag, default=True,
                    metavar="True|False",
                    help="使用清洗后的数据集：True（默认，forecasting/cache_clean）；"
                         "False 使用清洗前的旧数据集 forecasting/cache")
    ap.add_argument("--out-root", default=None,
                    help="隔离输出根目录（试运行用）；默认写入标准结果路径")
    ap.add_argument("--report-md", default=None,
                    help="md 报告输出路径；默认自动带时间戳 "
                         "forecasting/HORIZON_RUN_RESULTS_<YYYYMMDD_HHMMSS>.md"
                         "（并同步更新最新副本 HORIZON_RUN_RESULTS.md）；"
                         "可用 {timestamp} 占位符")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list-only", action="store_true",
                    help="只解析并打印任务清单与已完成数量")
    ap.add_argument("--no-summary", action="store_true",
                    help="跑完不重建 SUMMARY.csv/SUMMARY.md（默认会同时汇总"
                         "direct 与 rolling 结果）")
    args = ap.parse_args()

    # 数据集缓存切换：True=清洗后 cache_clean（默认），False=清洗前旧 cache
    D.CACHE = (HERE / "cache_clean") if args.use_clean else (HERE / "cache")
    print(f"[cache] use_clean={args.use_clean} -> {D.CACHE}", flush=True)

    horizons = parse_horizons(args.horizons)
    datasets = resolve_datasets(args.datasets)
    models = resolve_models(args.models)
    modes = normalize_modes(args.mode)
    out_root = Path(args.out_root) if args.out_root else None
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_base = out_root if out_root else HERE
    if args.report_md:
        report_md = Path(str(args.report_md).replace("{timestamp}", run_ts))
        latest_report_md = None
    else:
        report_md = report_base / f"HORIZON_RUN_RESULTS_{run_ts}.md"
        latest_report_md = report_base / "HORIZON_RUN_RESULTS.md"

    def finish_report():
        write_md_report(report_md, modes, models, datasets, horizons,
                        out_root, args.eval_max_windows)
        if latest_report_md is not None and latest_report_md != report_md:
            latest_report_md.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(report_md, latest_report_md)
            print(f"[report] also wrote latest copy {latest_report_md}",
                  flush=True)

    tasks = [(mode, m, ds, H) for mode in modes for H in horizons
             for ds in datasets for m in models]
    done = sum(1 for mode, m, ds, H in tasks
               if metrics_path(mode, m, ds, H, out_root).exists())
    todo = len(tasks) - done
    print(f"[run-config] modes={modes} horizons={horizons} "
          f"datasets={datasets} models={models}", flush=True)
    print(f"[horizon] total={len(tasks)} done={done} todo={todo} "
          f"eval_max_windows={args.eval_max_windows} out_root={out_root} "
          f"report_md={report_md} timestamp={run_ts}", flush=True)
    if args.list_only:
        for mode in modes:
            print(f"  mode={mode}")
            for ds in datasets:
                miss = [sum(1 for m in models
                            if args.force or not metrics_path(
                                mode, m, ds, H, out_root).exists())
                        for H in horizons]
                print(f"    {ds:18s} missing per H: "
                      f"{dict(zip(horizons, miss))}")
        return 0

    device = R.resolve_device(args.device)
    failed = []
    t_all = time.time()

    for mode in modes:
        if mode == "direct":
            # direct 结果写 <direct>/<model>/<dataset>[/H<H>]/metrics.json，
            # 与 rolling/ 目录并列区分
            R.OUT = (out_root / "direct") if out_root else (HERE / "direct")
            R.OUT.mkdir(parents=True, exist_ok=True)
            run_args = argparse.Namespace(
                seq_len=args.seq_len, epochs=args.epochs,
                batch_size=args.batch_size, max_batches=args.max_batches,
                lr=args.lr, seed=args.seed,
                no_robustness=bool(args.no_robustness),
                eval_max_windows=args.eval_max_windows,
                save_horizon_predictions=False,
                no_input_clip=args.no_input_clip,
                use_clean=args.use_clean)
            direct_tasks = [(m, ds, H) for H in horizons for ds in datasets
                            for m in models]
            for k, (m, ds, H) in enumerate(direct_tasks, 1):
                p = direct_path(m, ds, H, out_root)
                if p.exists() and not args.force:
                    print(f"[skip] {m} {ds} H={H}: cached", flush=True)
                    continue
                print(f"\n[run] ({k}/{len(direct_tasks)}) {m} {ds} H={H} "
                      f"mode=direct ...", flush=True)
                t0 = time.time()
                try:
                    R.run_one(m, ds, H, run_args, device)
                    print(f"[done] {m} {ds} H={H} 用时 "
                          f"{time.time() - t0:.1f}s "
                          f"（累计 {time.time() - t_all:.1f}s）", flush=True)
                except KeyboardInterrupt:
                    print("\n[interrupt] 已完成结果已保存，重跑本脚本可继续。",
                          flush=True)
                    finish_report()
                    return 130
                except Exception as exc:  # noqa: BLE001
                    print(f"[fail] {m} {ds} H={H}: "
                          f"{type(exc).__name__}: {exc}", flush=True)
                    traceback.print_exc()
                    failed.append((mode, m, ds, H))
        else:
            # rolling：按 (dataset, model) 分组训练一次，再评测所有未完成的 H
            for ds in datasets:
                for m in models:
                    pending = [H for H in horizons
                               if args.force or not rolling_path(
                                   m, ds, H, out_root).exists()]
                    if not pending:
                        print(f"[skip] {m} {ds} H={horizons}: cached",
                              flush=True)
                        continue
                    print(f"\n[run] {m} {ds} H={pending} mode=rolling ...",
                          flush=True)
                    t0 = time.time()
                    try:
                        run_rolling_group(m, ds, pending, args, device,
                                          out_root)
                        print(f"[done] {m} {ds} H={pending} 用时 "
                              f"{time.time() - t0:.1f}s "
                              f"（累计 {time.time() - t_all:.1f}s）", flush=True)
                    except KeyboardInterrupt:
                        print("\n[interrupt] 已完成结果已保存，重跑本脚本可继续。",
                              flush=True)
                        finish_report()
                        return 130
                    except Exception as exc:  # noqa: BLE001
                        print(f"[fail] {m} {ds} H={pending}: "
                              f"{type(exc).__name__}: {exc}", flush=True)
                        traceback.print_exc()
                        failed.extend((mode, m, ds, H) for H in pending)

    # 生成结果 md（一个文件汇总所选的全部模式；文件名带本次运行时间戳）
    finish_report()
    if not args.no_summary and out_root is None:
        R.OUT = HERE / "direct"
        R.summarize(tag=run_ts)
    print(f"[horizon] finished: failed={len(failed)}", flush=True)
    if failed:
        print("failed tasks:", failed[:20], flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
