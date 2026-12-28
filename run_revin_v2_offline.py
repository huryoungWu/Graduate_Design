"""RevIN baseline and seven ablations. Shared offline driver for both routes."""
import argparse
import csv
import json
import math
import sys
import time
import traceback
from pathlib import Path


import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from run_itransformer_revin_opt_offline import (
    D, M, R, FORE, BASE_CFG, RevINOptimizedITransformer, build_static_adj,
    eval_metrics, out_path, parse_list_args, parse_modes, effective_max_windows,
)


class Variant(RevINOptimizedITransformer):
    def __init__(self, channels, length, horizon, train, method, output_mode):
        # The longest scale consumes 4L rows. Keep the original projection for L.
        L = length // 4 if method == "multiscale" else length
        super().__init__(channels, L, horizon, output_mode=output_mode, **BASE_CFG)
        self.method = method
        d = self.d_model
        if method == "mstcn":
            self.filters = nn.ModuleList(
                nn.Conv1d(channels, channels, k, padding=k//2, groups=channels)
                for k in (3, 7, 15))
            self.mix = nn.Parameter(torch.zeros(3))
            self.gain = nn.Parameter(torch.tensor(0.1))
            self.drop = nn.Dropout(0.1)
        elif method == "multiscale":
            self.medium = nn.Linear(2*L, d)
            self.long_proj = nn.Linear(4*L, d)
            self.mix = nn.Parameter(torch.zeros(3))
        elif method == "freq":
            self.spectrum = nn.Linear(2*(L//2+1), d)
            self.gain = nn.Parameter(torch.tensor(0.1))
        elif method == "graph":
            self.register_buffer("adj", build_static_adj(train, channels, topk=5))
            self.q = nn.Linear(d, 32)
            self.k = nn.Linear(d, 32)
            self.v = nn.Linear(d, d)
            self.gain = nn.Parameter(torch.tensor(0.1))
        elif method == "local_global":
            self.local = nn.Sequential(
                nn.Conv1d(channels, channels, 5, padding=2, groups=channels),
                nn.GELU(), nn.Linear(L, d), nn.LayerNorm(d))
            if output_mode == "direct":
                self.local_output = nn.Linear(d, horizon)
                self.local_mix = nn.Linear(2*d, 1)
        elif method == "hgate":
            self.dual_gate = nn.Sequential(nn.Linear(d+3, 64), nn.GELU(),
                                           nn.Linear(64, horizon), nn.Sigmoid())

    def forward(self, x):
        m = self.method
        if m in ("delta", "hybrid_loss"):
            return super().forward(x)
        L = self.seq_len
        xn, mean, std = self._rev_in(x[:, -L:])
        xt = xn.transpose(1, 2)
        if m == "mstcn":
            weights = self.mix.softmax(0)
            out = sum(w * F.gelu(conv(xt)) for w, conv in zip(weights, self.filters))
            xt = xt + self.gain * self.drop(out)
        h = self.input_proj(xt)
        if m == "multiscale":
            # Each context has its own scale, output uses recent L statistics.
            mid = self._rev_in(x[:, -2*L:])[0].transpose(1, 2)
            long = self._rev_in(x)[0].transpose(1, 2)
            a, b, c = self.mix.softmax(0)
            h = a*h + b*self.medium(mid) + c*self.long_proj(long)
        elif m == "freq":
            spectrum = torch.fft.rfft(xt.contiguous(), norm="ortho")
            h = h + self.gain*self.spectrum(torch.view_as_real(spectrum).flatten(-2))
        h = h + self.var_emb
        if m == "graph":
            scores = self.q(h) @ self.k(h).transpose(1, 2) / math.sqrt(32)
            adj = 0.5*(self.adj + scores.softmax(-1))
            h = h + self.gain*(adj @ self.v(h))
        z = self.norm(self.encoder(h))
        local = self.local(xt) if m == "local_global" else z
        last = x[:, -1:, :]
        if self.output_mode == "direct":
            direct = mean + std*self.head(z).transpose(1, 2)
            if m != "local_global":
                return direct
            # Single-head baseline adds a local correction without a last-value anchor.
            weight = self.local_mix(torch.cat((z, local), -1)).sigmoid()
            return direct + std*(weight*self.local_output(local)).transpose(1, 2)
        direct = mean + std*self.direct_head(z).transpose(1, 2)
        residual = last + std*self.residual_head(local).transpose(1, 2)
        stats = (last[:, 0], mean[:, 0], std[:, 0])
        if m == "hgate":
            gate = self.dual_gate(torch.cat((z, torch.stack(stats, -1)), -1)).transpose(1, 2)
        else:
            gate = self.dual_gate(torch.cat(stats, -1)).unsqueeze(1)
        return gate*direct + (1-gate)*residual

    def training_loss(self, x, y):
        pred = self(x)
        mse = F.mse_loss(pred, y)
        if self.method not in ("delta", "hybrid_loss"):
            return mse
        error = F.pad(pred-y, (0, 0, 1, 0))
        diff = error.diff(dim=1).abs().mean()
        if self.method == "delta":
            return mse + 0.1*diff
        return 0.6*mse + 0.3*F.l1_loss(pred, y) + 0.1*diff


def build_variant_model(model_name, dataset, n_channels, seq_len, pred_len, train_X, args):
    config = VARIANTS[model_name]
    if "method" not in config:
        return RevINOptimizedITransformer(n_channels, seq_len, pred_len, **BASE_CFG, **config)
    return Variant(n_channels, seq_len, pred_len, train_X, **config)


def train_one(model, Xtr, L, pred_len, gaps, args, device):
    ds = M.WindowDS(Xtr, L, pred_len, gap_positions=gaps.get("train"))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=0, drop_last=False)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.epochs))
    criterion = nn.MSELoss()
    t0 = time.time()
    last = float("nan")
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
        print(f"  [{args._model_name}] epoch {epoch + 1}/{args.epochs} "
              f"loss={last:.6f}", flush=True)
    return time.time() - t0, last


class RecentContext(nn.Module):
    """Align forecast origins across all variants, including gaps."""
    def __init__(self, model, length):
        super().__init__()
        self.model = model
        self.length = length

    def forward(self, x):
        return self.model(x[:, -self.length:])


def run_task(mode, model_name, dataset, args, device):
    H = int(args.horizon)
    L = args.seq_len * (4 if model_name.endswith("_multiscale") else 1)
    b = D.load(dataset)
    gaps = b.get("gaps") or {"train": [], "val": [], "test": []}
    if len(b["train_X"]) <= L + (H if mode == "direct" else 1):
        raise RuntimeError(f"{dataset}: too few train rows for L={L}, mode={mode}")
    if not args.no_input_clip:
        Xtr_c, Xv_c, Xt_c = D.clip_train(b["train_X"], b["val_X"], b["test_X"])
    else:
        Xtr_c, Xv_c, Xt_c = b["train_X"], b["val_X"], b["test_X"]
    pred_len = H if mode == "direct" else 1
    M._seed_all(args.seed)
    t0 = time.time()
    model = build_variant_model(model_name, dataset, Xtr_c.shape[1], L,
                                pred_len, Xtr_c, args).to(device)
    train_s, last_loss = train_one(model, Xtr_c, L, pred_len, gaps, args, device)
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
        },
        "latency": {"batch_size": 1, "median_ms": float(lat_med),
                    "p95_ms": float(lat_p95), "device": str(device),
                    "warmup": 20, "repeats": 200,
                    "note": ("one-step forward latency" if mode == "rolling"
                             else "H-step direct forward latency")},
        "metrics": {"val": met_v, "test": met_t, "robustness": rob},
        "files": {}, "elapsed_s": float(time.time() - t0),
    }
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
    methods = ["mstcn", "multiscale", "delta", "local_global", "graph", "hybrid_loss", "freq"]
    if dual:
        methods.append("hgate")
    VARIANTS = {base: dict(output_mode="dual" if dual else "direct")}
    for method in methods:
        VARIANTS[prefix + "_" + method] = dict(VARIANTS[base], method=method)
    ALL_MODELS = list(VARIANTS)
    DEFAULT_DATASETS = ["mianyang", "psm", "swat", "wadi", "wuhan"]
    ap = argparse.ArgumentParser(
        description="离线运行 itransformer_revin 的进一步优化变体（不修改原有代码）")
    ap.add_argument("--datasets", nargs="+", default=None,
                    help="默认 5 数据集；可写 '[psm,wadi]' 或 all")
    ap.add_argument("--models", nargs="+", default=None,
                    help=str(ALL_MODELS))
    ap.add_argument("--mode", nargs="+", default=["direct"],
                    help="direct / rolling / both（默认 direct）")
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--seq-len", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=5)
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
    args = ap.parse_args()

    args.models = parse_list_args(args.models, ALL_MODELS, ALL_MODELS, "models")
    args.datasets = parse_list_args(args.datasets, DEFAULT_DATASETS, DEFAULT_DATASETS, "datasets")
    modes = parse_modes(args.mode)
    args.out_root = Path(args.out_root or FORE / (
        f"results_{prefix}_v2_L{args.seq_len}_H{args.horizon}_E{args.epochs}_seed{args.seed}"))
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
                            input_clip=not args.no_input_clip, variant_config=VARIANTS[model_name],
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
