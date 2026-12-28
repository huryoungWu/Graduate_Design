"""RevIN Dual 保留变体：revin_dual、revin_dual_hybrid_loss、revin_dual_drift_recovery。"""
import argparse
import csv
import json
import math
import sys
import time
import traceback
from pathlib import Path


import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from run_itransformer_revin_opt_offline import (
    D, M, R, FORE, BASE_CFG, RevINOptimizedITransformer, build_static_adj,
    eval_metrics, out_path, parse_list_args, parse_modes, effective_max_windows,
    validation_mae,
)


class Variant(RevINOptimizedITransformer):
    def __init__(self, channels, length, horizon, train, method, output_mode):
        super().__init__(channels, length, horizon, output_mode=output_mode, **BASE_CFG)
        self.method = method

    def forward(self, x):
        return super().forward(x)

    def training_loss(self, x, y):
        pred = self(x)
        mse = F.mse_loss(pred, y)
        if self.method != "hybrid_loss":
            return mse
        error = F.pad(pred - y, (0, 0, 1, 0))
        diff = error.diff(dim=1).abs().mean()
        return 0.6 * mse + 0.3 * F.l1_loss(pred, y) + 0.1 * diff


DRIFT = "revin_dual_drift_recovery"
HYBRID = "revin_dual_hybrid_loss"
TRAIN_ONLY = "revin_dual_train_clip_only"
NO_CLIP = "revin_dual_no_clip"
STUDY = [HYBRID, TRAIN_ONLY, DRIFT, NO_CLIP]


def build_variant_model(model_name, dataset, n_channels, seq_len, pred_len, train_X, args):
    config = VARIANTS[model_name].copy()
    config.pop("recovery", None)  # Applied only after selecting the Hybrid checkpoint.
    if "method" not in config:
        return RevINOptimizedITransformer(n_channels, seq_len, pred_len, **BASE_CFG, **config)
    return Variant(n_channels, seq_len, pred_len, train_X, **config)


def train_one(model, Xtr, L, pred_len, gaps, args, device,
              Xval=None, gaps_val=None):
    ds = M.WindowDS(Xtr, L, pred_len, gap_positions=gaps.get("train"))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=0, drop_last=False)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.epochs))
    criterion = nn.MSELoss()
    t0 = time.time()
    last = float("nan")
    patience = int(getattr(args, "early_stop_patience", 0) or 0)
    min_delta = float(getattr(args, "early_stop_min_delta", 0.0) or 0.0)
    val_windows = int(getattr(args, "early_stop_val_windows", 5000) or 5000)
    best_val = float("inf")
    best_state = None
    best_epoch = 0
    bad_epochs = 0
    stopped_epoch = 0
    early_stopped = False
    for epoch in range(args.epochs):
        model.train()
        total, seen = 0.0, 0
        for i, (x, y) in enumerate(loader):
            if args.max_batches is not None and i >= args.max_batches:
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss_fn = getattr(model, "training_loss", None)
            loss = loss_fn(x, y) if callable(loss_fn) else criterion(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.item()) * x.size(0)
            seen += x.size(0)
        sched.step()
        last = total / max(seen, 1)
        msg = f"  [{args._model_name}] epoch {epoch + 1}/{args.epochs} loss={last:.6f}"
        if Xval is not None and patience > 0:
            val_mae = validation_mae(model, Xval, L, pred_len, gaps_val,
                                     device, max_windows=val_windows)
            msg += f" val_MAE={val_mae:.6g}"
            if val_mae < best_val - min_delta:
                best_val = val_mae
                best_epoch = epoch + 1
                bad_epochs = 0
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            else:
                bad_epochs += 1
            if bad_epochs >= patience:
                early_stopped = True
                stopped_epoch = epoch + 1
                msg += f" [early stop: no improve {patience} epochs]"
                print(msg, flush=True)
                break
        print(msg, flush=True)
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
    else:
        stopped_epoch = epoch + 1 if 'epoch' in locals() else 0
    info = {
        "enabled": bool(patience > 0 and Xval is not None),
        "patience": patience, "min_delta": min_delta,
        "best_val_mae": float(best_val) if best_val < float("inf") else None,
        "best_epoch": int(best_epoch), "stopped_epoch": int(stopped_epoch),
        "early_stopped": bool(early_stopped),
    }
    return time.time() - t0, last, info


class RecentContext(nn.Module):
    """Align forecast origins across all variants, including gaps."""
    def __init__(self, model, length):
        super().__init__()
        self.model = model
        self.length = length

    def forward(self, x):
        return self.model(x[:, -self.length:])


class ChannelClip(nn.Module):
    def __init__(self, lo, hi):
        super().__init__()
        self.register_buffer("lo", torch.as_tensor(lo, dtype=torch.float32))
        self.register_buffer("hi", torch.as_tensor(hi, dtype=torch.float32))

    def forward(self, x):
        return x.clamp(self.lo, self.hi)


def run_task(mode, model_name, dataset, args, device):
    H = int(args.horizon)
    L = args.seq_len * (4 if model_name.endswith("_multiscale") else 1)
    b = D.load(dataset)
    gaps = b.get("gaps") or {"train": [], "val": [], "test": []}
    if len(b["train_X"]) <= L + (H if mode == "direct" else 1):
        raise RuntimeError(f"{dataset}: too few train rows for L={L}, mode={mode}")
    study = args.clip_study
    clipped = study and model_name != NO_CLIP
    # B reuses A's checkpoint without clipping. D only needs inference bounds.
    if study and model_name == TRAIN_ONLY:
        Xtr_c = b["train_X"]
    elif clipped or model_name == DRIFT:
        from drift_recovery import DriftRecovery
        lo, hi = np.quantile(b["train_X"], [0.001, 0.999], axis=0)
        if study and model_name == DRIFT:
            Xtr_c = b["train_X"]
        else:
            Xtr_c = np.clip(b["train_X"], lo, hi)
            Xv_c = np.clip(b["val_X"], lo, hi)
    elif not study and not args.no_input_clip:
        Xtr_c, Xv_c, Xt_c = D.clip_train(b["train_X"], b["val_X"], b["test_X"])
    else:
        Xtr_c, Xv_c, Xt_c = b["train_X"], b["val_X"], b["test_X"]
    pred_len = H if mode == "direct" else 1
    M._seed_all(args.seed)
    t0 = time.time()
    model = build_variant_model(model_name, dataset, Xtr_c.shape[1], L,
                                pred_len, Xtr_c, args).to(device)
    shared = study and model_name in (TRAIN_ONLY, DRIFT)
    checkpoint = args.out_root / mode / "weights" / dataset / ("clipped.pt" if clipped else "raw.pt")
    if shared:
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(saved["state"])
        train_s, last_loss, early_info = 0., saved["loss"], saved["early"]
        print(f"[reuse] {checkpoint}", flush=True)
    else:
        train_s, last_loss, early_info = train_one(
            model, Xtr_c, L, pred_len, gaps, args, device,
            Xval=Xv_c, gaps_val=gaps.get("val"))
        if study:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(state=model.state_dict(), loss=last_loss, early=early_info), checkpoint)
    if study or model_name == DRIFT:
        # Perturb the same raw history for all arms before applying each policy.
        Xv_c, Xt_c = b["val_X"], b["test_X"]
    if model_name == DRIFT:
        model = DriftRecovery(model, lo, hi, **VARIANTS[DRIFT]["recovery"]).to(device)
    elif study and model_name == HYBRID:
        model = nn.Sequential(ChannelClip(lo, hi), model).to(device)
    model.eval()
    params, size_bytes = M.param_stats(model)
    lat_med, lat_p95 = M.latency_ms(model, model_name, Xtr_c.shape[1], L,
                                    pred_len, device)
    met_v, met_t, rob, n_eval_v, n_eval_t = eval_metrics(
        RecentContext(model, L).eval(), model_name, b, Xv_c, Xt_c,
        4 * args.seq_len, H, device, args, mode)
    max_w = effective_max_windows(getattr(args, "eval_max_windows", None), H)
    result = {
        "schema_version": R.SCHEMA, "package": "forecasting",
        "model": model_name, "dataset": dataset, "horizon": H,
        "mode": mode, "status": "ok",
        "dataset_meta": {
            "n_features": b["meta"]["n_features"],
            "n_train": int(len(b["train_X"])), "n_val": int(len(b["val_X"])),
            "n_test": int(len(b["test_X"])),
            "sampling_seconds": b["sampling_seconds"],
            "split_idx": b["meta"].get("split_idx"),
            "val_end": b["meta"].get("val_end"),
        },
        "config": {
            "eval_context": 4 * args.seq_len, "seq_len": L, "pred_len": H, "mode": mode,
            "epochs": args.epochs, "batch_size": args.batch_size,
            "max_batches": args.max_batches, "lr": args.lr, "seed": args.seed,
            "grad_clip": 1.0, "input_clip": not args.no_input_clip,
            "eval_max_windows": max_w, "device": str(device),
            "variant_config": {k: (list(v) if isinstance(v, tuple) else v)
                               for k, v in VARIANTS[model_name].items()},
        },
        "eval_windows": {"val": int(n_eval_v), "test": int(n_eval_t)},
        "training": {
            "train_time_s": float(train_s), "last_train_loss": float(last_loss),
            "params": int(params), "size_bytes": int(size_bytes),
            "early_stopping": early_info,
        },
        "latency": {"batch_size": 1, "median_ms": float(lat_med),
                    "p95_ms": float(lat_p95), "device": str(device),
                    "warmup": 20, "repeats": 200,
                    "note": ("one-step forward latency" if mode == "rolling"
                             else "H-step direct forward latency")},
        "metrics": {"val": met_v, "test": met_t, "robustness": rob},
        "files": {}, "elapsed_s": float(time.time() - t0),
    }
    if study:
        result["config"].update(train_clip=clipped, input_clip=model_name in (HYBRID, DRIFT),
                                shared_checkpoint=shared, perturb_before_clip=True)
        result["files"]["checkpoint"] = str(checkpoint)
    p = out_path(args.out_root, mode, model_name, dataset, H)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] {mode:7s} {model_name:28s} {dataset:16s} H={H} "
          f"MAE={met_t['mae']:.4f} RMSE={met_t['rmse']:.4f} "
          f"MAPE={met_t['mape']:.2f}% lat={lat_med:.2f}ms", flush=True)


def write_summary(out_root, models, datasets, modes, H):
    rows = []
    for mode in modes:
        for model in models:
            for ds in datasets:
                p = out_path(out_root, mode, model, ds, H)
                if not p.exists():
                    continue
                r = json.loads(p.read_text(encoding="utf-8"))
                mt = r["metrics"]["test"]
                rows.append({
                    "mode": mode, "model": model, "dataset": ds,
                    "MAE": mt["mae"], "RMSE": mt["rmse"], "MAPE": mt["mape"],
                    "P95-APE": mt["p95_ape"], "ER5%": mt["er5_pct"],
                    "latency_ms": r["latency"]["median_ms"],
                    "train_loss": r["training"]["last_train_loss"],
                    "elapsed_s": r.get("elapsed_s", 0.0),
                })
    if not rows:
        return
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    with (out_root / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    ml = ["# iTransformer 变体离线运行结果汇总", "",
          "| 模式 | 模型 | 数据集 | MAE | RMSE | MAPE | P95-APE | ER5% | 延迟(ms) |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        ml.append(f"| {row['mode']} | {row['model']} | {row['dataset']} | "
                  f"{row['MAE']:.4g} | {row['RMSE']:.4g} | {row['MAPE']:.4g} | "
                  f"{row['P95-APE']:.4g} | {row['ER5%']:.4g} | "
                  f"{row['latency_ms']:.3f} |")
    (out_root / "summary.md").write_text("\n".join(ml) + "\n", encoding="utf-8")
    print(f"[summary] wrote {out_root / 'summary.csv'} and summary.md", flush=True)


def main(dual=False):
    global VARIANTS
    prefix = "revin_dual" if dual else "revin"
    base = prefix if dual else "itransformer_revin"
    methods = ["hybrid_loss"] if dual else []
    VARIANTS = {base: dict(output_mode="dual" if dual else "direct")}
    for method in methods:
        VARIANTS[prefix + "_" + method] = dict(VARIANTS[base], method=method)
    if dual:
        VARIANTS[DRIFT] = dict(VARIANTS["revin_dual_hybrid_loss"])
    ALL_MODELS = list(VARIANTS)
    DEFAULT_DATASETS = ["mianyang", "psm", "swat", "wadi", "wuhan"]
    ap = argparse.ArgumentParser(
        description="离线运行保留的 RevIN Dual 模型（revin_dual / revin_dual_hybrid_loss / revin_dual_drift_recovery）")
    ap.add_argument("--datasets", nargs="+", default=None,
                    help="默认 5 数据集；可写 '[psm,wadi]' 或 all")
    ap.add_argument("--models", nargs="+", default=None,
                    help=str(ALL_MODELS))
    ap.add_argument("--mode", nargs="+", default=["direct"],
                    help="direct / rolling / both（默认 direct）")
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--seq-len", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--early-stop-patience", type=int, default=15,
                    help="验证集连续多少 epoch 无提升后早停；0 表示关闭")
    ap.add_argument("--early-stop-min-delta", type=float, default=1e-4,
                    help="验证集 MAE 最小绝对改善量")
    ap.add_argument("--early-stop-val-windows", type=int, default=5000,
                    help="每轮早停验证最多使用的验证窗口数")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-batches", type=int, default=800)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--eval-max-windows", type=int, default=None,
                    help="H>1 默认每 split 采样 5000 窗；<=0 表示全量")
    ap.add_argument("--no-input-clip", action="store_true")
    ap.add_argument("--no-robustness", action="store_true")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list-only", action="store_true")
    if dual:
        ap.add_argument("--drift-window", type=int, default=15)
        ap.add_argument("--drift-strength", type=float, default=1.0)
    ap.add_argument("--clip-study", action="store_true", help="Run A/B/D with shared weights and C separately")
    args = ap.parse_args()
    if args.clip_study:
        if not dual or args.models or args.no_input_clip:
            ap.error("--clip-study requires the Dual entry point and manages all four policies")
        for name in (TRAIN_ONLY, NO_CLIP):
            VARIANTS[name] = dict(VARIANTS[HYBRID])
        ALL_MODELS = STUDY.copy()
        args.out_root = args.out_root or FORE / f"results_clip_study_L{args.seq_len}_H{args.horizon}_E{args.epochs}_seed{args.seed}"

    args.models = parse_list_args(args.models, ALL_MODELS, ALL_MODELS, "models")
    if DRIFT in args.models:
        if args.no_input_clip:
            if args.models == [DRIFT] or args.models != ALL_MODELS:
                ap.error("Drift recovery requires input clipping")
            args.models.remove(DRIFT)
            print("[skip] Drift recovery requires input clipping")
        elif not (1 <= args.drift_window <= args.seq_len and args.drift_window % 2
                  and 0 <= args.drift_strength <= 1):
            ap.error("Use an odd drift window in [1, seq_len] and strength in [0, 1]")
        else:
            VARIANTS[DRIFT]["recovery"] = dict(window=args.drift_window, strength=args.drift_strength)
    args.datasets = parse_list_args(args.datasets, DEFAULT_DATASETS, DEFAULT_DATASETS, "datasets")
    modes = parse_modes(args.mode)
    suffix = "_drift" if args.models == [DRIFT] else ""
    args.out_root = Path(args.out_root or FORE / (
        f"results_{prefix}_v2_L{args.seq_len}_H{args.horizon}_E{args.epochs}_seed{args.seed}{suffix}"))
    if min(args.epochs, args.batch_size, args.max_batches, args.horizon, args.seq_len) < 1:
        ap.error("training parameters must be positive")

    H = int(args.horizon)
    tasks = [(mode, m, ds) for mode in modes for ds in args.datasets for m in args.models]
    if args.list_only:
        print(f"[config] models={args.models}")
        print(f"[config] datasets={args.datasets}")
        print(f"[config] modes={modes} horizon={H} out_root={args.out_root}")
        print(f"[tasks] total={len(tasks)}")
        for mode in modes:
            for m in args.models:
                print(f"  {mode:7s} {m:30s} datasets={len(args.datasets)}")
        return 0

    if args.clip_study:
        args.out_root.mkdir(parents=True, exist_ok=True)
        manifest = args.out_root / "study.json"
        settings = {k:v for k,v in vars(args).items() if k not in ("out_root","force","datasets","mode")}
        if manifest.exists() and json.loads(manifest.read_text()) != settings:
            ap.error("Study settings differ. Use another --out-root")
        if not manifest.exists() and any(args.out_root.iterdir()):
            ap.error("Choose a fresh study directory")
        manifest.write_text(json.dumps(settings, indent=2))
    device = R.resolve_device(args.device)
    print(f"[device] {device}", flush=True)
    print(f"[run-config] modes={modes} horizon={H} datasets={args.datasets} "
          f"models={args.models}", flush=True)
    t_all = time.time()
    failed = []
    for idx, (mode, model_name, ds) in enumerate(tasks, 1):
        p = out_path(args.out_root, mode, model_name, ds, H)
        if p.exists() and not args.force:
            old = json.loads(p.read_text(encoding="utf-8"))
            expected = dict(eval_context=4*args.seq_len, epochs=args.epochs, seed=args.seed, lr=args.lr,
                            batch_size=args.batch_size, max_batches=args.max_batches,
                            input_clip=(model_name in (HYBRID, DRIFT) if args.clip_study else not args.no_input_clip), variant_config=VARIANTS[model_name],
                            seq_len=args.seq_len * (4 if model_name.endswith("_multiscale") else 1),
                            eval_max_windows=effective_max_windows(args.eval_max_windows, H))
            if any(old["config"].get(k) != v for k, v in expected.items()) or (
                    bool(old["metrics"]["robustness"]) == args.no_robustness):
                raise SystemExit(f"Cached config differs: {p}. Change --out-root or use --force")
            print(f"[skip] ({idx}/{len(tasks)}) {mode} {model_name} {ds}: cached",
                  flush=True)
            continue
        print(f"\n[run] ({idx}/{len(tasks)}) {mode} {model_name} {ds} H={H} ...",
              flush=True)
        t0 = time.time()
        args._model_name = model_name
        try:
            run_task(mode, model_name, ds, args, device)
            if args.clip_study:
                write_summary(args.out_root, args.models, args.datasets, modes, H)
            print(f"[done] {mode} {model_name} {ds} 用时 {time.time() - t0:.1f}s "
                  f"（累计 {time.time() - t_all:.1f}s）", flush=True)
        except KeyboardInterrupt:
            print("\n[interrupt] 已完成结果已保存，可重跑本脚本断点续跑。",
                  flush=True)
            write_summary(args.out_root, args.models, args.datasets, modes, H)
            return 130
        except Exception as exc:  # noqa: BLE001
            print(f"[fail] {mode} {model_name} {ds}: {type(exc).__name__}: {exc}",
                  flush=True)
            traceback.print_exc()
            failed.append((mode, model_name, ds))
    write_summary(args.out_root, args.models, args.datasets, modes, H)
    print(f"[finished] total={len(tasks)} failed={len(failed)} "
          f"elapsed={time.time() - t_all:.1f}s", flush=True)
    if failed:
        print("failed:", failed, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
