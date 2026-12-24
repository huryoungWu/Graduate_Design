# -*- coding: utf-8 -*-
"""清洗前后（legacy cache vs clean_v2 cache）预测指标对比的一键离线脚本。

特点：
- 只依赖 Python 标准库 + 本仓库已有代码，不联网、不调用任何 API；
- 直接调用 ``forecasting/run_horizon_sweep.py`` 跑两遍：
    1) before：用旧缓存 ``forecasting/cache/``（legacy）
    2) after ：用清洗后的新缓存 ``forecasting/cache_clean/``（clean_v2）
  通过环境变量 ``FORECASTING_CACHE_DIR`` 切换缓存目录，不改动任何原始数据/旧缓存；
- 两遍结果分别保存到 ``<out-root>/before/`` 与 ``<out-root>/after/``，可断点续跑
  （已有 metrics.json 会自动跳过，加 ``--force`` 可强制重跑）；
- 跑完自动读取两边的 ``metrics.json``，生成逐项对比 CSV 与 Markdown 报告。

默认配置（与本次要求一致）：
    模型  : itransformer, s_revin_res(=itransformer_s_revin_res), transformer
    数据集: psm, wadi, wuhan
    H     : 20
    mode  : both (direct + rolling)

用法（离线）：
    python -I forecasting/run_clean_vs_raw_compare.py
    # 只跑对比（两遍结果已经跑完时）：
    python -I forecasting/run_clean_vs_raw_compare.py --compare-only
    # 自定义：
    python -I forecasting/run_clean_vs_raw_compare.py \\
        --models "[itransformer,s_revin_res,transformer]" \\
        --datasets "[psm,wadi,wuhan]" --horizons "[20]" --mode both \\
        --out-root forecasting/compare_clean_vs_raw

输出（默认 ``forecasting/compare_clean_vs_raw/``）：
    before/                 run_horizon_sweep 旧缓存结果（direct/rolling/... + run.log）
    after/                  run_horizon_sweep 新缓存结果
    comparison_metrics.csv  逐 (mode, model, dataset, H) 宽表对比
    comparison_metrics_long.csv 逐指标长表（含 Δ / Δ% / 是否提升）
    comparison_report.md    清洗前后对比报告
    comparison_summary.json 机器可读汇总
    before/entropy_ranking/、after/entropy_ranking/
                            各阶段模型的泛化性/鲁棒性/跨领域稳定性与
                            熵权法综合评分排名（由 entropy_ranking.py 生成）
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
SWEEP = HERE / "run_horizon_sweep.py"
OLD_CACHE = HERE / "cache"
NEW_CACHE = HERE / "cache_clean"

DEFAULT_MODELS = ["itransformer", "s_revin_res", "transformer"]
DEFAULT_DATASETS = ["psm", "wadi", "wuhan"]
DEFAULT_HORIZONS = [20]
DEFAULT_OUT_ROOT = HERE / "compare_clean_vs_raw"

ERROR_METRICS = [
    ("mae", "MAE"),
    ("rmse", "RMSE"),
    ("mape", "MAPE"),
    ("p95_ape", "P95-APE"),
    ("er5_pct", "ER5%"),
]
MODEL_SHORT = {
    "itransformer": "iTransformer",
    "transformer": "Transformer",
    "itransformer_s_revin_res": "s_revin_res",
}


def parse_list_arg(values, name="option"):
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


def run_phase(phase, cache_dir, args, out_root):
    """调用 run_horizon_sweep.py 跑 before/after 其中一个阶段。"""
    phase_root = out_root / phase
    phase_root.mkdir(parents=True, exist_ok=True)
    log_path = phase_root / "run.log"
    if not cache_dir.exists():
        raise SystemExit(f"[{phase}] cache 目录不存在: {cache_dir}")
    cmd = [
        sys.executable, "-I", "-X", "utf8", str(SWEEP),
        "--horizons", "[" + ",".join(str(h) for h in args.horizons) + "]",
        "--datasets", "[" + ",".join(args.datasets) + "]",
        "--models", "[" + ",".join(args.models) + "]",
        "--mode", args.mode,
        "--use-clean", "True" if phase == "after" else "False",
        "--device", args.device,
        "--epochs", str(args.epochs),
        "--max-batches", str(args.max_batches),
        "--batch-size", str(args.batch_size),
        "--lr", str(args.lr),
        "--seq-len", str(args.seq_len),
        "--seed", str(args.seed),
        "--out-root", str(phase_root),
        "--report-md", str(phase_root / "HORIZON_RUN_RESULTS.md"),
        "--no-summary",
    ]
    if args.eval_max_windows is not None:
        cmd += ["--eval-max-windows", str(args.eval_max_windows)]
    if args.no_input_clip:
        cmd += ["--no-input-clip"]
    if args.force:
        cmd += ["--force"]
    env = os.environ.copy()
    env["FORECASTING_CACHE_DIR"] = str(cache_dir.resolve())
    print(f"\n{'=' * 78}\n[{phase}] cache={cache_dir}\n[{phase}] cmd={' '.join(cmd)}\n"
          f"[{phase}] log={log_path}\n{'=' * 78}", flush=True)
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
        proc = subprocess.Popen(
            cmd, cwd=str(HERE.parent), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace")
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
        rc = proc.wait()
    print(f"[{phase}] finished rc={rc} elapsed={time.time() - t0:.1f}s",
          flush=True)
    if rc != 0:
        print(f"[{phase}] run_horizon_sweep 返回非 0（部分任务失败？），"
              f"仍继续尝试对比已有结果", flush=True)
    return rc


def _find_metrics(base: Path, mode: str, horizon: int):
    """扫描 out_root/<mode>/<model>/<dataset>/[H<H>/]metrics.json。"""
    found = {}
    root = base / mode
    if not root.exists():
        return found
    for p in root.rglob("metrics.json"):
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if r.get("status") != "ok":
            continue
        if int(r.get("horizon", -1)) != int(horizon):
            continue
        model = str(r.get("model"))
        dataset = str(r.get("dataset"))
        key = (mode, model, dataset, int(horizon))
        found[key] = r
    return found


def collect_results(out_root: Path, modes, horizons):
    res_before, res_after = {}, {}
    for mode in modes:
        for H in horizons:
            res_before.update(_find_metrics(out_root / "before", mode, H))
            res_after.update(_find_metrics(out_root / "after", mode, H))
    return res_before, res_after


def _pct(before, after):
    if before is None or after is None:
        return None
    if before == 0:
        return None if after == 0 else float("inf")
    return (after - before) / abs(before) * 100.0


def _fmt(v, nd=4):
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "—" if v is None else ("inf" if isinstance(v, float) and math.isinf(v) else "nan")
    return f"{v:.{nd}f}"


def _fmt_pct(v):
    if v is None:
        return "—"
    if isinstance(v, float) and math.isinf(v):
        return "inf"
    return f"{v:+.2f}%"


def build_comparison(out_root: Path, args, modes):
    res_before, res_after = collect_results(out_root, modes, args.horizons)
    keys = sorted(set(res_before) | set(res_after),
                  key=lambda k: (k[0], k[1], k[2], k[3]))

    wide_rows, long_rows = [], []
    for key in keys:
        mode, model, dataset, H = key
        rb = res_before.get(key)
        ra = res_after.get(key)
        tb = rb["metrics"]["test"] if rb else None
        ta = ra["metrics"]["test"] if ra else None
        wrow = {
            "mode": mode,
            "model": model,
            "dataset": dataset,
            "horizon": H,
            "n_features_before": (rb["dataset_meta"]["n_features"]
                                  if rb else None),
            "n_features_after": (ra["dataset_meta"]["n_features"]
                                 if ra else None),
            "eval_windows_test_before": (rb["eval_windows"]["test"]
                                         if rb else None),
            "eval_windows_test_after": (ra["eval_windows"]["test"]
                                        if ra else None),
            "train_windows_before": (rb["training"]["train_windows"]
                                     if rb else None),
            "train_windows_after": (ra["training"]["train_windows"]
                                    if ra else None),
        }
        for k, _ in ERROR_METRICS:
            vb = tb.get(k) if tb else None
            va = ta.get(k) if ta else None
            pct = _pct(vb, va)
            wrow[f"{k}_before"] = vb
            wrow[f"{k}_after"] = va
            wrow[f"{k}_delta_pct"] = pct
            improved = (None if vb is None or va is None else bool(va < vb))
            wrow[f"{k}_improved"] = improved
            long_rows.append({
                "mode": mode, "model": model, "dataset": dataset,
                "horizon": H, "metric": k,
                "before": vb, "after": va,
                "delta": (None if vb is None or va is None else va - vb),
                "delta_pct": pct,
                "improved": improved,
            })
        for aux in ("mae_all_channels", "rmse_all_channels",
                    "valid_channels", "excluded_channels"):
            wrow[f"{aux}_before"] = tb.get(aux) if tb else None
            wrow[f"{aux}_after"] = ta.get(aux) if ta else None
        wide_rows.append(wrow)

    # CSV（长表 + 宽表）
    long_csv = out_root / "comparison_metrics_long.csv"
    with open(long_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=[
            "mode", "model", "dataset", "horizon", "metric",
            "before", "after", "delta", "delta_pct", "improved"])
        w.writeheader()
        w.writerows(long_rows)
    wide_csv = out_root / "comparison_metrics.csv"
    if wide_rows:
        with open(wide_csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(wide_rows[0].keys()))
            w.writeheader()
            w.writerows(wide_rows)

    # 汇总 JSON
    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "config": {
            "models": args.models, "datasets": args.datasets,
            "horizons": args.horizons, "mode": args.mode,
            "epochs": args.epochs, "max_batches": args.max_batches,
            "batch_size": args.batch_size, "lr": args.lr,
            "seq_len": args.seq_len, "seed": args.seed,
            "eval_max_windows": args.eval_max_windows,
            "input_clip": not args.no_input_clip,
            "before_cache": str(OLD_CACHE),
            "after_cache": str(NEW_CACHE),
            "out_root": str(out_root),
        },
        "n_pairs": len(wide_rows),
        "n_missing_before": sum(
            1 for k in keys if k not in res_before),
        "n_missing_after": sum(1 for k in keys if k not in res_after),
    }
    # 聚合：按 mode/model 统计指标胜场与几何平均比（after/before，<1 更好）
    agg = {}
    for row in wide_rows:
        for k, _ in ERROR_METRICS:
            vb, va = row.get(f"{k}_before"), row.get(f"{k}_after")
            if vb is None or va is None:
                continue
            for group_key in [(row["mode"], row["model"]),
                              (row["mode"], "ALL"),
                              (row["model"], "ALL"),
                              ("ALL", "ALL")]:
                g = agg.setdefault(str(group_key), {
                    "n": 0, "wins": 0,
                    "ratios": {m: [] for m, _ in ERROR_METRICS}})
                g["n"] += 1
                if va < vb:
                    g["wins"] += 1
                if vb > 0 and va > 0:
                    g["ratios"][k].append(va / vb)
    agg_out = {}
    for gk, g in agg.items():
        ratios = {}
        for k, vals in g["ratios"].items():
            if vals:
                ratios[k] = math.exp(sum(math.log(v) for v in vals) / len(vals))
        agg_out[gk] = {"n": g["n"], "wins": g["wins"],
                       "geomean_ratio": ratios}
    summary["aggregate"] = agg_out
    (out_root / "comparison_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown 报告
    L = []
    add = L.append
    add("# 数据清洗前后预测指标对比（legacy cache vs clean_v2 cache）")
    add("")
    add(f"- 生成时间：{summary['generated_at']}")
    add(f"- 模型：{', '.join(args.models)}")
    add(f"- 数据集：{', '.join(args.datasets)}")
    add(f"- 预测步长 H：{args.horizons}；模式：{args.mode}")
    add(f"- 训练口径：epochs={args.epochs}，max_batches={args.max_batches}，"
        f"batch_size={args.batch_size}，lr={args.lr}，L={args.seq_len}，"
        f"seed={args.seed}，input_clip={not args.no_input_clip}")
    add(f"- before（清洗前，旧缓存）：`{args.before_cache}`")
    add(f"- after（清洗后，新缓存）：`{args.after_cache}`")
    add("- 说明：所有指标均为测试集指标，越低越好；`改善` 表示 after < before。"
        "清洗前后使用同一套 `run_horizon_sweep.py` 代码与评估指标口径"
        "（MAE/RMSE 为有效通道宏平均，MAPE/P95-APE/ER5 只统计有效点）。")
    add("")
    add("## 1. 逐项对比（测试集）")
    add("")
    add("| mode | 模型 | 数据集 | C(前→后) | MAE 前→后 (Δ%) | "
        "RMSE 前→后 (Δ%) | MAPE 前→后 (Δ%) | P95-APE 前→后 (Δ%) | "
        "ER5% 前→后 (Δ%) | 五项改善数 |")
    add("|---|---|---|---:|---|---|---|---|---|---:|")
    for row in wide_rows:
        cells = []
        wins = 0
        for k, _ in ERROR_METRICS:
            vb, va = row.get(f"{k}_before"), row.get(f"{k}_after")
            pct = row.get(f"{k}_delta_pct")
            imp = row.get(f"{k}_improved")
            if imp:
                wins += 1
            if k in ("mape", "p95_ape", "er5_pct"):
                s = (f"{_fmt(vb, 2)}→{_fmt(va, 2)} ({_fmt_pct(pct)})"
                     if vb is not None and va is not None else "—")
            else:
                s = (f"{_fmt(vb, 4)}→{_fmt(va, 4)} ({_fmt_pct(pct)})"
                     if vb is not None and va is not None else "—")
            cells.append(s)
        c_txt = (f"{row['n_features_before']}→{row['n_features_after']}"
                 if row["n_features_before"] is not None else "—")
        add(f"| {row['mode']} | {MODEL_SHORT.get(row['model'], row['model'])} | "
            f"{row['dataset']} | {c_txt} | " + " | ".join(cells)
            + f" | {wins}/5 |")
    add("")
    add("## 2. 汇总（按 mode×模型，五项指标 × 数据集 = 15 项）")
    add("")
    add("| mode | 模型 | after 胜出项数 | MAE 几何平均比 (after/before) | "
        "RMSE 几何平均比 | MAPE 几何平均比 |")
    add("|---|---|---:|---:|---:|---:|")
    seen = set()
    for mode in modes:
        for row in wide_rows:
            if row["mode"] != mode:
                continue
            m = row["model"]
            gk = str((mode, m))
            if gk in seen:
                continue
            seen.add(gk)
            g = agg_out[gk]
            ratios = g["geomean_ratio"]
            add(f"| {mode} | {MODEL_SHORT.get(m, m)} | {g['wins']}/{g['n']} | "
                f"{_fmt(ratios.get('mae'))} | {_fmt(ratios.get('rmse'))} | "
                f"{_fmt(ratios.get('mape'))} |")
    if "('ALL', 'ALL')" in agg_out:
        g = agg_out["('ALL', 'ALL')"]
        ratios = g["geomean_ratio"]
        add(f"| 全部 | 全部 | {g['wins']}/{g['n']} | "
            f"{_fmt(ratios.get('mae'))} | {_fmt(ratios.get('rmse'))} | "
            f"{_fmt(ratios.get('mape'))} |")
    add("")
    add("> 几何平均比 < 1 表示清洗后误差降低（更好）；> 1 表示变差。")
    add("")
    if summary["n_missing_before"] or summary["n_missing_after"]:
        add(f"> 注意：缺失结果 before={summary['n_missing_before']}，"
            f"after={summary['n_missing_after']}（可重跑本脚本断点续跑补全）。")
        add("")
    add("## 3. 明细文件")
    add("")
    add("- 逐项宽表：`comparison_metrics.csv`")
    add("- 逐指标长表：`comparison_metrics_long.csv`")
    add("- 汇总 JSON：`comparison_summary.json`")
    add("- 原始结果：`before/<mode>/<model>/<dataset>/.../metrics.json`、"
        "`after/<mode>/<model>/<dataset>/.../metrics.json`")
    md_path = out_root / "comparison_report.md"
    md_path.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\n[compare] wrote {md_path}")
    print(f"[compare] wrote {wide_csv}")
    print(f"[compare] wrote {long_csv}")
    print(f"[compare] wrote {out_root / 'comparison_summary.json'}")

    # 控制台简要汇总
    print("\n[compare] 汇总（after 胜出项数 / 总项数，几何平均比 after/before）：")
    for gk in sorted(agg_out, key=lambda x: str(x)):
        g = agg_out[gk]
        r = g["geomean_ratio"]
        print(f"  {gk:45s} wins={g['wins']:>2d}/{g['n']:<2d} "
              f"MAE={_fmt(r.get('mae'))} RMSE={_fmt(r.get('rmse'))} "
              f"MAPE={_fmt(r.get('mape'))}")
    return summary


def run_entropy_rankings(args, out_root):
    """对 before/after 各自结果运行 entropy_ranking.py（单 horizon 时）。"""
    if len(args.horizons) != 1:
        print("[entropy] horizons 多于 1 个，跳过自动熵权排名；"
              "可稍后手动对指定 --horizon 运行 entropy_ranking.py")
        return
    script = HERE / "entropy_ranking.py"
    if not script.exists():
        return
    for phase in ("before", "after"):
        root = out_root / phase
        if not ((root / "direct").exists() or (root / "rolling").exists()):
            continue
        cmd = [
            sys.executable, "-I", "-X", "utf8", str(script),
            "--root", str(root), "--horizon", str(args.horizons[0]),
            "--mode", args.mode,
        ]
        print(f"\n[entropy] phase={phase}：运行 {' '.join(cmd)}", flush=True)
        rc = subprocess.call(cmd, cwd=str(HERE.parent))
        if rc != 0:
            print(f"[entropy] phase={phase} 返回非 0 ({rc})，已跳过", flush=True)


def main():
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser(
        description="清洗前后指标对比（调用 run_horizon_sweep.py 多次，纯离线）")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                    help='模型列表，默认 "[itransformer,s_revin_res,transformer]"')
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS,
                    help='数据集列表，默认 "[psm,wadi,wuhan]"')
    ap.add_argument("--horizons", nargs="+",
                    default=[str(h) for h in DEFAULT_HORIZONS],
                    help='预测步长列表，默认 "[20]"')
    ap.add_argument("--mode", default="both",
                    help="direct / rolling / both，默认 both")
    ap.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    ap.add_argument("--before-cache", default=str(OLD_CACHE))
    ap.add_argument("--after-cache", default=str(NEW_CACHE))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--max-batches", type=int, default=800)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seq-len", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-max-windows", type=int, default=None)
    ap.add_argument("--no-input-clip", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="强制重跑已有 metrics.json 的任务")
    ap.add_argument("--compare-only", action="store_true",
                    help="跳过训练，仅对已有 before/after 结果做对比")
    ap.add_argument("--skip-before", action="store_true",
                    help="只跑 after 阶段（before 已有结果时）")
    ap.add_argument("--skip-after", action="store_true",
                    help="只跑 before 阶段")
    args = ap.parse_args()

    args.models = parse_list_arg(args.models, "models")
    args.datasets = parse_list_arg(args.datasets, "datasets")
    args.horizons = [int(x) for x in parse_list_arg(args.horizons, "horizons")]
    out_root = Path(args.out_root)
    if not out_root.is_absolute():
        out_root = (HERE.parent / out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    args.before_cache = str(Path(args.before_cache).resolve())
    args.after_cache = str(Path(args.after_cache).resolve())

    if not args.compare_only:
        if not args.skip_before:
            run_phase("before", Path(args.before_cache), args, out_root)
        if not args.skip_after:
            run_phase("after", Path(args.after_cache), args, out_root)

    modes = ["direct", "rolling"] if args.mode.lower() in ("both", "all") \
        else [args.mode.lower()]
    run_entropy_rankings(args, out_root)
    summary = build_comparison(out_root, args, modes)
    if summary["n_pairs"] == 0:
        print("[compare] 没有任何可对比的结果，请检查训练是否完成。")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
