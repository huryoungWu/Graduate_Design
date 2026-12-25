# -*- coding: utf-8 -*-
"""把 wuhan H=60 积分量通道剔除后的重跑结果合并回 H60 正式结果目录。

前置：先离线运行
    python -I forecasting/run_horizon_sweep.py \
        --horizons 60 --mode direct rolling --datasets wuhan \
        --models <20 个模型名> \
        --out-root results_integral_fix_H60 --no-summary
结果在 forecasting/results_integral_fix_H60/{direct,rolling}/<model>/wuhan/H60/metrics.json。

本脚本：
1. 逐项校验新结果确实启用积分量剔除（excluded_integral_channels == 16,
   n_valid_channels == 89）且训练复现一致（last_train_mse 与旧结果一致）；
2. 把旧 wuhan metrics.json 备份到 forecasting/_backup_integral_fix_H60/；
3. 按模型所属来源目录替换 wuhan H60 的 metrics.json（其余数据集不动）；
4. 写出 MERGE_SUMMARY.md：wuhan 旧→新指标 + 20 模型 12 数据集均值（MAE/RMSE/MAPE）。

用法：
    python -I forecasting/merge_integral_fix_h60.py            # 应用
    python -I forecasting/merge_integral_fix_h60.py --dry-run  # 只校验不写入
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
_DEFAULT_SRCS = [HERE / "results_integral_fix_H60",
                 HERE.parent / "results_integral_fix_H60"]
SRC_ROOT = next((p for p in _DEFAULT_SRCS
                 if p.exists() and any(p.glob("*/*/*/H60/metrics.json"))),
                HERE / "results_integral_fix_H60")
STD_ROOT = HERE / "results_clean_all_H60"
CLASSIC_ROOT = HERE / (
    "results_clean_all_H60_[lstm,seq2seq_lstm,rnn, micn, timesnet, tcn, moderntcn]")
BACKUP_ROOT = HERE / "_backup_integral_fix_H60"
MAPE_SENS = HERE / "results_mape_sensitivity_H60"

CLASSIC_MODELS = {
    "lstm", "seq2seq_lstm", "rnn", "micn", "timesnet", "tcn", "moderntcn",
}
DATASETS = [
    "batadal", "leakdb_hanoi1000", "leakdb_hanoi500", "leakdb_net1",
    "mianyang", "psm", "sml_machine-1-1", "sml_machine-1-2",
    "sml_machine-2-1", "swat", "wadi", "wuhan",
]
MODES = ["direct", "rolling"]
# H60 汇报的 MAPE 更新口径：psm=AMP，sml_*=M5
MAPE_KEY_OVERRIDE = {
    "psm": "mape_amp",
    "sml_machine-1-1": "mape_m5",
    "sml_machine-1-2": "mape_m5",
    "sml_machine-2-1": "mape_m5",
}


def target_root(model: str) -> Path:
    return CLASSIC_ROOT if model in CLASSIC_MODELS else STD_ROOT


def metrics_path(root: Path, mode: str, model: str, dataset: str) -> Path:
    return root / mode / model / dataset / "H60" / "metrics.json"


def updated_mape(mode: str, model: str, dataset: str, base: float) -> float:
    key = MAPE_KEY_OVERRIDE.get(dataset)
    if not key:
        return float(base)
    p = MAPE_SENS / mode / model / dataset / "H60" / "mape_variants.json"
    if not p.exists():
        return float(base)
    m = json.loads(p.read_text(encoding="utf-8")).get("metrics", {})
    return float(m.get(key, base))


def agg_means(root: Path, mode: str, model: str) -> dict:
    vals = {k: [] for k in ("mae", "rmse", "mape", "p95_ape", "er5_pct")}
    for ds in DATASETS:
        p = metrics_path(root, mode, model, ds)
        if ds == "wuhan":
            bak = BACKUP_ROOT / mode / model / "wuhan" / "H60" / "metrics.json"
            if bak.exists():
                p = bak
        if not p.exists():
            continue
        t = json.loads(p.read_text(encoding="utf-8"))["metrics"]["test"]
        vals["mae"].append(float(t["mae"]))
        vals["rmse"].append(float(t["rmse"]))
        vals["mape"].append(updated_mape(mode, model, ds, t["mape"]))
        vals["p95_ape"].append(float(t["p95_ape"]))
        vals["er5_pct"].append(float(t["er5_pct"]))
    return {k: (sum(v) / len(v) if v else float("nan"))
            for k, v in vals.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", default=None,
                    help="重跑结果根目录（默认自动查找 forecasting/ 或项目根目录下的 "
                         "results_integral_fix_H60）")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="忽略 last_train_mse 不一致仍合并")
    args = ap.parse_args()

    global SRC_ROOT
    if args.src_root:
        SRC_ROOT = Path(args.src_root)
        if not SRC_ROOT.is_absolute():
            SRC_ROOT = (Path.cwd() / SRC_ROOT).resolve()
    if not SRC_ROOT.exists():
        raise SystemExit(f"找不到重跑目录: {SRC_ROOT}")

    found = sorted({
        p.name for mode in MODES
        if (SRC_ROOT / mode).exists()
        for p in (SRC_ROOT / mode).glob("*")
        if p.is_dir()
    })
    expected_models = sorted({
        p.name for root in (STD_ROOT, CLASSIC_ROOT) if root.exists()
        for mode in MODES if (root / mode).exists()
        for p in (root / mode).glob("*") if p.is_dir()
    })
    print(f"[src] {SRC_ROOT}  models={len(found)}")
    print(f"[dst] 已有模型数={len(expected_models)}: {expected_models}")

    rows, errors, missing = [], [], []
    old_aggs, new_aggs = {}, {}
    for mode in MODES:
        for model in expected_models:
            src = metrics_path(SRC_ROOT, mode, model, "wuhan")
            dst = metrics_path(target_root(model), mode, model, "wuhan")
            if not src.exists():
                missing.append(f"{mode}/{model}")
                continue
            if not dst.exists():
                errors.append(f"目标不存在: {dst}")
                continue
            new = json.loads(src.read_text(encoding="utf-8"))
            bak_p = BACKUP_ROOT / mode / model / "wuhan" / "H60" / "metrics.json"
            old = json.loads((bak_p if bak_p.exists() else dst)
                             .read_text(encoding="utf-8"))
            nt = new.get("metrics", {}).get("test", {})
            ot = old.get("metrics", {}).get("test", {})
            if new.get("status") != "ok":
                errors.append(f"{mode}/{model}: status={new.get('status')}")
                continue
            if int(nt.get("excluded_integral_channels", 0)) != 16:
                errors.append(f"{mode}/{model}: excluded_integral_channels="
                              f"{nt.get('excluded_integral_channels')} != 16")
                continue
            if int(nt.get("valid_channels", 0)) != 89:
                errors.append(f"{mode}/{model}: valid_channels="
                              f"{nt.get('valid_channels')} != 89")
                continue
            old_mse = float(old["training"]["last_train_mse"])
            new_mse = float(new["training"]["last_train_mse"])
            rel = abs(new_mse - old_mse) / max(abs(old_mse), 1e-12)
            if rel > 1e-9:
                msg = (f"{mode}/{model}: last_train_mse 不一致 "
                       f"old={old_mse:.9g} new={new_mse:.9g} rel={rel:.2e}")
                if args.force:
                    print(f"[warn] {msg}（--force 仍合并）")
                else:
                    errors.append(msg + "（确认无碍可加 --force）")
                    continue
            rows.append((mode, model, ot, nt))

    if errors:
        print("[error] 校验失败：")
        for e in errors:
            print("  -", e)
    if missing:
        print(f"[missing] 尚未完成 {len(missing)} 项：")
        for m in missing:
            print("  -", m)

    if not args.dry_run and rows:
        for mode, model, ot, nt in rows:
            dst = metrics_path(target_root(model), mode, model, "wuhan")
            bak = BACKUP_ROOT / mode / model / "wuhan" / "H60" / "metrics.json"
            if not bak.exists():
                bak.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dst, bak)
            src = metrics_path(SRC_ROOT, mode, model, "wuhan")
            shutil.copy2(src, dst)
        print(f"[apply] 已合并 {len(rows)} 个 wuhan H=60 metrics.json，"
              f"原文件备份在 {BACKUP_ROOT}")

    if rows:
        # 汇总：wuhan 新旧 + 12 数据集均值（旧均值用 backup 对比）
        lines = [
            "# wuhan 积分量通道剔除后的 H=60 结果汇总（合并脚本自动生成）",
            "",
            "- 剔除通道（16）：wuhan 的 3 个累计流量 + LJflowtotal + 5 个 KWH "
            "+ 6 个泵电度 + 用电量；有效通道 105 → 89。",
            "- 模型输入仍保留这 16 个通道，仅从 MAE/RMSE/MAPE/P95-APE/ER5 中剔除。",
            "",
            "## 1. wuhan 单项指标（test）",
            "",
            "| 模式 | 模型 | MAE 旧 | MAE 新 | RMSE 旧 | RMSE 新 | MAPE 旧 | MAPE 新 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for mode, model, ot, nt in rows:
            lines.append(
                f"| {mode} | {model} | {ot['mae']:.2f} | {nt['mae']:.2f} | "
                f"{ot['rmse']:.2f} | {nt['rmse']:.2f} | "
                f"{ot['mape']:.2f} | {nt['mape']:.2f} |")
        lines += [
            "",
            "## 2. 12 数据集均值（旧 → 新，MAPE 为更新口径）",
            "",
            "| 模式 | 模型 | MAE 旧 | MAE 新 | RMSE 旧 | RMSE 新 | MAPE 旧 | MAPE 新 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for mode in MODES:
            for model in expected_models:
                old_a = agg_means(target_root(model), mode, model)
                # 新均值：用 SRC 覆盖 wuhan 后在内存中重算
                vals = {k: [] for k in ("mae", "rmse", "mape")}
                for ds in DATASETS:
                    p = (metrics_path(SRC_ROOT, mode, model, "wuhan")
                         if ds == "wuhan"
                         else metrics_path(target_root(model), mode, model, ds))
                    if not p.exists():
                        continue
                    t = json.loads(p.read_text(encoding="utf-8"))["metrics"]["test"]
                    vals["mae"].append(float(t["mae"]))
                    vals["rmse"].append(float(t["rmse"]))
                    vals["mape"].append(updated_mape(mode, model, ds, t["mape"]))
                new_a = {k: sum(v) / len(v) for k, v in vals.items()}
                lines.append(
                    f"| {mode} | {model} | {old_a['mae']:.2f} | "
                    f"{new_a['mae']:.2f} | {old_a['rmse']:.2f} | "
                    f"{new_a['rmse']:.2f} | {old_a['mape']:.2f} | "
                    f"{new_a['mape']:.2f} |")
        out_md = (SRC_ROOT / ("MERGE_SUMMARY.md" if not args.dry_run
                              else "MERGE_SUMMARY_DRY_RUN.md"))
        out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[summary] wrote {out_md}")
    if args.dry_run:
        print(f"[dry-run] 校验通过 {len(rows)} 项，未写入")
    return 1 if (errors or missing) else 0


if __name__ == "__main__":
    raise SystemExit(main())
