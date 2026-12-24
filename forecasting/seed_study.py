# -*- coding: utf-8 -*-
"""多随机种子复核：与 run.py 相同的训练/评估协议，只改变 seed。

用法：
    python -I forecasting/seed_study.py \
        --models itransformer_s_revin_res ... --seeds 42 43 44

结果追加写入 forecasting/seed_study_swat.json，可断点续跑。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
import models as M  # noqa: E402
from run import phys_metrics, resolve_device  # noqa: E402

OUT = HERE / "seed_study_swat.json"


def eval_seed(name, seed, device, L=60, H=1, epochs=10, max_batches=800,
              batch_size=256, lr=1e-4):
    b = D.load("swat")
    gaps = b.get("gaps") or {"train": [], "val": [], "test": []}
    Xtr_c, _, Xt_c = D.clip_train(b["train_X"], b["val_X"], b["test_X"])
    cfg = M.TrainConfig(seq_len=L, pred_len=H, epochs=epochs,
                        batch_size=batch_size, max_batches=max_batches,
                        lr=lr, seed=seed)
    t0 = time.time()
    model, train_s, _ = M.train_model(name, Xtr_c, cfg, device,
                                      gap_positions=gaps.get("train"))
    pt, tt = M.predict_windows(model, name, Xt_c, b["test_X"], L, H, device,
                               gap_positions=gaps.get("test"))
    met = phys_metrics(tt, pt, b["scaler_mean"], b["scaler_scale"],
                       b["train_std"])
    params, _ = M.param_stats(model)
    lat, _ = M.latency_ms(model, name, b["train_X"].shape[1], L, H, device)
    return {
        "model": name, "seed": int(seed), "params": int(params),
        "latency_ms": float(lat), "mae": met["mae"], "rmse": met["rmse"],
        "mape": met["mape"], "p95_ape": met["p95_ape"],
        "er5_pct": met["er5_pct"], "train_time_s": float(train_s),
        "elapsed_s": float(time.time() - t0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = resolve_device(args.device)
    rows = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else []
    done = {(r["model"], r["seed"]) for r in rows}
    for name in args.models:
        for seed in args.seeds:
            if (name, seed) in done:
                print(f"[skip] {name} seed={seed}")
                continue
            print(f"[seed] {name} seed={seed}", flush=True)
            r = eval_seed(name, seed, device)
            rows.append(r)
            OUT.write_text(json.dumps(rows, indent=2), encoding="utf-8")
            print(f"[ok] {name} seed={seed} MAE={r['mae']:.4f} "
                  f"RMSE={r['rmse']:.4f} lat={r['latency_ms']:.3f}ms",
                  flush=True)

    print("\n| model | seeds | MAE mean±std | RMSE mean±std | "
          "MAPE mean±std | P95 mean±std | ER5 mean±std |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name in args.models:
        rs = [r for r in rows if r["model"] == name]
        if not rs:
            continue
        def ms(key, unit=""):
            v = np.array([r[key] for r in rs], dtype=float)
            return f"{v.mean():.4f}±{v.std(ddof=0):.4f}{unit}"
        print(f"| {name} | {len(rs)} | {ms('mae')} | {ms('rmse')} | "
              f"{ms('mape')} | {ms('p95_ape')} | {ms('er5_pct')} |")


if __name__ == "__main__":
    main()
