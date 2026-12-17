# -*- coding: utf-8 -*-
"""多步预测（H=10,20,...,60）批量评测，可断点续跑。

对每个 (model, dataset, H) 独立训练一个预测步长为 H 的模型（与 H=1 相同的
训练协议：L=60、MSE、Adam 1e-4、batch 256、10 epoch × 800 batch、seed 42），
只评测干净测试/验证集（默认不做鲁棒性扰动），结果写入
forecasting/<model>/<dataset>/H<H>/metrics.json。

H>1 时每个 split 默认等间距抽取最多 5000 个窗口评估（--eval-max-windows），
不保存 [N,H,C] predictions.npz，避免长测试段数组 OOM/占满磁盘。

用法：
    python -I forecasting/run_horizon_sweep.py --list-only
    python -I forecasting/run_horizon_sweep.py --datasets all --models all \
        --horizons 10 20 30 40 50 60
    python -I forecasting/run_horizon_sweep.py --datasets swat \
        --models itransformer_s_revin_res transformer --horizons 10 20
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
import run as R  # noqa: E402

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


def out_dir(model: str, dataset: str, horizon: int) -> Path:
    return HERE / model / dataset / f"H{horizon}"


def is_done(model: str, dataset: str, horizon: int) -> bool:
    return (out_dir(model, dataset, horizon) / "metrics.json").exists()


def main() -> int:
    ap = argparse.ArgumentParser(description="多步预测 horizon sweep")
    ap.add_argument("--datasets", nargs="+", default=["all"],
                    help="数据集名或 all")
    ap.add_argument("--models", nargs="+", default=["all"],
                    help="模型名或 all（26 个主模型）")
    ap.add_argument("--horizons", nargs="+", type=int,
                    default=[10, 20, 30, 40, 50, 60])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--max-batches", type=int, default=800)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seq-len", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-max-windows", type=int, default=5000,
                    help="H>1 每个 split 评估窗口上限；<=0 不抽样")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list-only", action="store_true",
                    help="只打印任务清单和已完成数量")
    ap.add_argument("--no-summary", action="store_true",
                    help="跑完不重建 SUMMARY.csv/SUMMARY.md")
    args = ap.parse_args()

    datasets = (list(D.DATASETS) if args.datasets == ["all"]
                else list(args.datasets))
    models = (list(MAIN_MODELS) if args.models == ["all"]
              else list(args.models))
    horizons = list(args.horizons)

    tasks = [(m, ds, H) for H in horizons for ds in datasets for m in models
             if args.force or not is_done(m, ds, H)]
    total = len(models) * len(datasets) * len(horizons)
    done = total - len(tasks)
    print(f"[horizon] total={total} done={done} todo={len(tasks)} "
          f"datasets={len(datasets)} models={len(models)} "
          f"horizons={horizons} eval_max_windows={args.eval_max_windows}",
          flush=True)
    if args.list_only:
        for ds in datasets:
            miss = [sum(1 for m in models if not is_done(m, ds, H))
                    for H in horizons]
            print(f"  {ds:18s} missing per H: {dict(zip(horizons, miss))}")
        return 0

    device = R.resolve_device(args.device)
    run_args = argparse.Namespace(
        seq_len=args.seq_len, epochs=args.epochs,
        batch_size=args.batch_size, max_batches=args.max_batches,
        lr=args.lr, seed=args.seed, no_robustness=True,
        eval_max_windows=args.eval_max_windows,
        save_horizon_predictions=False)
    failed = []
    t_all = time.time()
    for k, (model, ds, H) in enumerate(tasks, 1):
        print(f"\n[run] ({k}/{len(tasks)}) {model} {ds} H={H} ...", flush=True)
        t0 = time.time()
        try:
            R.run_one(model, ds, H, run_args, device)
            print(f"[done] {model} {ds} H={H} 用时 {time.time() - t0:.1f}s "
                  f"（累计 {time.time() - t_all:.1f}s）", flush=True)
        except KeyboardInterrupt:
            print("\n[interrupt] 已完成结果已保存，重跑本脚本可继续。", flush=True)
            return 130
        except Exception as exc:  # noqa: BLE001
            print(f"[fail] {model} {ds} H={H}: {type(exc).__name__}: {exc}",
                  flush=True)
            traceback.print_exc()
            failed.append((model, ds, H))

    if not args.no_summary:
        R.summarize()
    still = len(tasks) - len(failed)
    print(f"[horizon] finished: failed={len(failed)} "
          f"remaining={0 if not failed else still}", flush=True)
    if failed:
        print("failed tasks:", failed[:20], flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
