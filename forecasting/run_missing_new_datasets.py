# -*- coding: utf-8 -*-
"""补跑 Wuhan / Mianyang 两个新数据集上缺失的模型（可断点续跑）。

默认目标与 ALL_MODELS_ALL_DATASETS_COMPARISON.md 的 26 个主模型一致；
通过检查 forecasting/direct/<model>/<dataset>/metrics.json 是否存在自动跳过已完成项。
每完成一个模型立即落盘 metrics.json / predictions.npz，中断后重跑本脚本即可继续。

用法（建议使用 D:\\Python\\python.exe）：
    D:\\Python\\python.exe -I forecasting\\run_missing_new_datasets.py --dry-run
    D:\\Python\\python.exe -I forecasting\\run_missing_new_datasets.py
    # 只跑其中一个数据集：
    D:\\Python\\python.exe -I forecasting\\run_missing_new_datasets.py --datasets mianyang
    # 同时补跑三篇论文变体（不进 ALL_MODELS 主表时不需要）：
    D:\\Python\\python.exe -I forecasting\\run_missing_new_datasets.py --include-paper-variants

全部主模型补齐后，脚本会自动：
1. 调用 run.summarize() 重建 SUMMARY.csv / SUMMARY.md；
2. 补全 normal_mae_cache.json 中缺失的条目；
3. 重新生成 ALL_MODELS_ALL_DATASETS_COMPARISON.md。

注意：同一张 GPU 上不要同时运行两个训练进程（会互相拖慢）；若已有后台
run.py 在跑，请等它结束或先结束它再运行本脚本。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as R  # noqa: E402

# ALL_MODELS_ALL_DATASETS_COMPARISON.md 的 26 个主模型（顺序与报告一致）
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
PAPER_MODELS = ["itransformer_ffc", "sst_itransformer", "mm_itransformer"]
DEFAULT_DATASETS = ["wuhan", "mianyang"]


def _done(model: str, ds: str) -> bool:
    return ((HERE / "direct" / model / ds / "metrics.json").exists()
            or (HERE / model / ds / "metrics.json").exists())


def _missing(models: list[str], datasets: list[str]) -> dict[str, list[str]]:
    return {ds: [m for m in models if not _done(m, ds)] for ds in datasets}


def _print_plan(models: list[str], datasets: list[str]) -> None:
    miss = _missing(models, datasets)
    print(f"[plan] 目标模型 {len(models)} 个，数据集 {datasets}")
    for ds in datasets:
        done_n = len(models) - len(miss[ds])
        print(f"  - {ds}: 已完成 {done_n}/{len(models)}，"
              f"待跑 {len(miss[ds])} 个")
        if miss[ds]:
            print("      " + ", ".join(miss[ds]))
    print(f"  - 合计待跑 {sum(len(v) for v in miss.values())} 个（模型×数据集）")


def _finalize() -> None:
    """全部主模型完成后重建 SUMMARY、normal cache 与 ALL_MODELS 对比报告。"""
    R.summarize()
    try:
        import stability_analysis as SA
        SA.load_or_compute_normal(
            MAIN_MODELS, DEFAULT_DATASETS, HERE / "normal_mae_cache.json")
        print("[finalize] normal_mae_cache.json 已补全")
    except Exception:  # noqa: BLE001
        traceback.print_exc()
    for script in ("all_datasets_report.py",):
        p = HERE / script
        print(f"[finalize] 运行 {script}")
        subprocess.run([sys.executable, "-I", str(p)], check=False)
    print("[finalize] 完成：见 forecasting/ALL_MODELS_ALL_DATASETS_COMPARISON.md")


def main() -> int:
    ap = argparse.ArgumentParser(description="补跑 Wuhan/Mianyang 缺失模型")
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS,
                    choices=["wuhan", "mianyang"])
    ap.add_argument("--models", nargs="+", default=None,
                    help="默认 26 个主模型；也可手动指定子集")
    ap.add_argument("--include-paper-variants", action="store_true",
                    help="额外补跑 3 个论文变体（FFC/SST/MM）")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--max-batches", type=int, default=800)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seq-len", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true", help="只显示缺失清单")
    ap.add_argument("--no-report", action="store_true",
                    help="跑完后不自动重建报告")
    args = ap.parse_args()

    models = list(MAIN_MODELS if args.models is None else args.models)
    if args.include_paper_variants:
        for m in PAPER_MODELS:
            if m not in models:
                models.append(m)
    datasets = list(args.datasets)
    _print_plan(models, datasets)
    if args.dry_run:
        return 0

    device = R.resolve_device(args.device)
    run_args = argparse.Namespace(
        seq_len=args.seq_len, epochs=args.epochs, batch_size=args.batch_size,
        max_batches=args.max_batches, lr=args.lr, seed=args.seed,
        no_robustness=False)

    failed = []
    t_all = time.time()
    for ds in datasets:
        todo = [m for m in models if not _done(m, ds)]
        for k, model in enumerate(todo, 1):
            print(f"\n[run] ({ds} {k}/{len(todo)}) {model} ...", flush=True)
            t0 = time.time()
            try:
                R.run_one(model, ds, 1, run_args, device)
                print(f"[done] {model} {ds} 用时 {time.time() - t0:.1f}s "
                      f"（累计 {time.time() - t_all:.1f}s）", flush=True)
            except KeyboardInterrupt:
                print("\n[interrupt] 用户中断；已完成结果已保存，重跑本脚本可继续。")
                return 130
            except Exception as exc:  # noqa: BLE001
                print(f"[fail] {model} {ds}: {type(exc).__name__}: {exc}",
                      flush=True)
                traceback.print_exc()
                failed.append((model, ds))

    R.summarize()
    miss = _missing(models, datasets)
    still = sum(len(v) for v in miss.values())
    if still:
        print(f"[warn] 仍有 {still} 个未完成（含失败项）：")
        for ds, ms in miss.items():
            if ms:
                print(f"  {ds}: {ms}")
        return 1
    main_miss = _missing(MAIN_MODELS, DEFAULT_DATASETS)
    if not args.no_report and not failed and not any(main_miss.values()):
        _finalize()
    elif not args.no_report:
        print("[info] 26 个主模型在两个新数据集尚未补齐，暂不重建 "
              "ALL_MODELS_ALL_DATASETS_COMPARISON.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
