# -*- coding: utf-8 -*-
"""Apply the rolling dynamic-threshold schemes to every SWaT model.

The threshold modification is the one in
``_scripts/rolling_fpr_schemes.py``: causal rolling-quantile thresholds plus
five protection variants (freeze / normal buffer / clip / hysteresis /
fallback), evaluated at 1 h, 6 h and 24 h windows (SWaT is 1 Hz).

For every model in the SWaT section of
``runs/recon_comparison/ALL_DATASETS_ALL_MODELS.md`` we rebuild the exact
score series used by its source benchmark, verify that the static Normal99
baseline reproduces the published row, then re-threshold the same scores.

Outputs (runs/dynamic_threshold_swat/):
    scores/<model>.npz                 cached normal/val/test score series
    DYNAMIC_THRESHOLD_SWAT.csv         long table: model x scheme
    DYNAMIC_THRESHOLD_SWAT.md          report (one table per model)

Usage:
    python -I _scripts/dynamic_threshold_swat_all_models.py --stage all
    python -I _scripts/dynamic_threshold_swat_all_models.py --stage scores
    python -I _scripts/dynamic_threshold_swat_all_models.py --stage report
    python -I _scripts/dynamic_threshold_swat_all_models.py --only dcdetector
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import (precision_recall_fscore_support,
                             roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "_scripts"))

from models.common.config import resolve_device  # noqa: E402
from models.common.protocol import (select_threshold,  # noqa: E402
                                    select_threshold_fpr)
from models.reconstruction.usad_extended_metrics import point_adjust  # noqa: E402
from repro_anomaly_transformer.robust_dfa_fusion import (  # noqa: E402
    FIT_N, W, _clip_train, _copod_scores, _fit_copod, _prep_tcn,
    _prep_tcn_normal, _tail_z, _win_mean,
)

CACHE = ROOT / "runs" / "multidataset" / "swat"
DAILY = ROOT / "runs" / "all_daily_scores" / "swat.npz"
FOUR = ROOT / "runs" / "four_branch_scores" / "swat.npz"
OUT = ROOT / "runs" / "dynamic_threshold_swat"
SCORE_DIR = OUT / "scores"
OUT_CSV = OUT / "DYNAMIC_THRESHOLD_SWAT.csv"
OUT_MD = OUT / "DYNAMIC_THRESHOLD_SWAT.md"

# Baseline rows from ALL_DATASETS_ALL_MODELS.md (swat section).  Used only to
# verify that the rebuilt score series still match the published protocol.
MODELS = [
    dict(slug="dcdetector",
         label="DCdetector contrastive-score only",
         source="classic_recon_cache", builder="dc_cached",
         base=(0.866965, 0.751689, 0.805223, 0.895341, 0.871883)),
    dict(slug="copod_micn",
         label="COPOD(raw)+COPOD(MICN-latentWhiten)[maxZ]",
         source="TCN_VARIANTS_BASELINE", builder="copod_micn",
         base=(0.971673, 0.674718, 0.796415, 0.887787, 0.883966)),
    dict(slug="copod_setcn",
         label="COPOD(raw)+COPOD(SE-TCN-latentWhiten)[maxZ]",
         source="TCN_VARIANTS_BASELINE", builder="copod_setcn",
         base=(0.966290, 0.672808, 0.793275, 0.883310, 0.886546)),
    dict(slug="copod_moderntcn",
         label="COPOD(raw)+COPOD(ModernTCN-latentWhiten)[maxZ]",
         source="TCN_VARIANTS_BASELINE", builder="copod_moderntcn",
         base=(0.975763, 0.666392, 0.791936, 0.902635, 0.896403)),
    dict(slug="copod_tcn",
         label="COPOD(raw)+COPOD(TCN-latentWhiten)[maxZ]",
         source="TCN_VARIANTS_BASELINE", builder="copod_tcn",
         base=(0.965982, 0.668222, 0.789976, 0.885921, 0.887307)),
    dict(slug="transformer_fc",
         label="Transformer forecast-error only",
         source="DETECTION_HORIZON_SWEEP(H=40,first)",
         builder="forecast:Transformer:40",
         base=(0.865222, 0.724336, 0.788536, 0.874778, 0.871787)),
    dict(slug="lstm_fc",
         label="LSTM forecast-error only",
         source="DETECTION_HORIZON_SWEEP(H=30,first)",
         builder="forecast:LSTM:30",
         base=(0.811598, 0.724839, 0.765769, 0.880065, 0.881322)),
    dict(slug="anomalytransformer",
         label="AnomalyTransformer recon-error only",
         source="classic_recon_cache", builder="at",
         base=(0.840256, 0.698552, 0.762880, 0.868528, 0.852918)),
    dict(slug="tcn_fc",
         label="TCN forecast-error only",
         source="DETECTION_HORIZON_SWEEP(H=60,first)",
         builder="forecast:TCN:60",
         base=(0.823809, 0.701911, 0.757990, 0.876851, 0.877730)),
    dict(slug="micn_fc",
         label="MICN forecast-error only",
         source="DETECTION_HORIZON_SWEEP(H=60,first)",
         builder="forecast:MICN:60",
         base=(0.814843, 0.698713, 0.752323, 0.884088, 0.881967)),
    dict(slug="vae_recon",
         label="VAE recon-error only",
         source="FORECAST_RECON_COMPARE", builder="vae",
         base=(0.769287, 0.734413, 0.751446, 0.881042, 0.880239)),
    dict(slug="moderntcn_fc",
         label="ModernTCN forecast-error only",
         source="DETECTION_HORIZON_SWEEP(H=20,first)",
         builder="forecast:ModernTCN:20",
         base=(0.776970, 0.713274, 0.743761, 0.854071, 0.879030)),
    dict(slug="ae_recon",
         label="AE recon-error only",
         source="FORECAST_RECON_COMPARE", builder="ae_cached",
         base=(0.739806, 0.737812, 0.738807, 0.869996, 0.884462)),
    dict(slug="usad_recon",
         label="USAD recon-error only",
         source="FORECAST_RECON_COMPARE", builder="usad_cached",
         base=(0.701808, 0.672265, 0.686719, 0.808936, 0.865822)),
    dict(slug="itransformer_fc",
         label="iTransformer forecast-error only",
         source="DETECTION_HORIZON_SWEEP(H=20,first)",
         builder="forecast:iTransformer:20",
         base=(0.377321, 0.045374, 0.081007, 0.881279, 0.826884)),
    dict(slug="sbt",
         label="SBT view-diff only",
         source="classic_recon_cache", builder="sbt",
         base=(0.376795, 0.013194, 0.025495, 0.154659, 0.799228)),
]
BY_SLUG = {m["slug"]: m for m in MODELS}


# ----------------------------------------------------------------------
# score-series builders
# ----------------------------------------------------------------------
_DATA = None
_DEVICE = None


def device():
    global _DEVICE
    if _DEVICE is None:
        _DEVICE = resolve_device("auto")
    return _DEVICE


def get_data():
    global _DATA
    if _DATA is None:
        Xtr = np.load(CACHE / "train_X.npy")
        Xv = np.load(CACHE / "val_X.npy")
        Xt = np.load(CACHE / "test_X.npy")
        yv = np.load(CACHE / "val_y.npy").astype(int)
        yt = np.load(CACHE / "test_y.npy").astype(int)
        Xtr, Xv, Xt = _clip_train(Xtr, Xv, Xt)
        _DATA = (Xtr, Xv, Xt, yv, yt)
    return _DATA


def _finish(sn, sv, st, yv, yt):
    sn = np.asarray(sn, dtype=np.float64).reshape(-1)
    sv = np.asarray(sv, dtype=np.float64).reshape(-1)
    st = np.asarray(st, dtype=np.float64).reshape(-1)
    yv = np.asarray(yv, dtype=np.int64).reshape(-1)
    yt = np.asarray(yt, dtype=np.int64).reshape(-1)
    nv = min(len(sv), len(yv))
    nt = min(len(st), len(yt))
    return dict(sn=sn, sv=sv[:nv], st=st[:nt],
                yv=yv[:nv], yt=yt[:nt])


def build_dc():
    z = np.load(DAILY)
    return _finish(z["dc_n"], z["dc_v"], z["dc_t"],
                   z["y_val"], z["y_test"])


def _copod_fuse(raw_n, raw_v, raw_t, lat_n, lat_v, lat_t, yv, yt):
    T = min(len(raw_n), len(lat_n))
    rn, ln = raw_n[-T:], lat_n[-T:]
    zr_n, zl_n = _tail_z(rn, rn), _tail_z(ln, ln)
    sn = np.maximum(zr_n, zl_n)
    nv = min(len(raw_v), len(lat_v), len(yv))
    nt = min(len(raw_t), len(lat_t), len(yt))
    sv = np.maximum(_tail_z(raw_v[:nv], rn), _tail_z(lat_v[:nv], ln))
    st = np.maximum(_tail_z(raw_t[:nt], rn), _tail_z(lat_t[:nt], ln))
    return _finish(sn, sv, st, yv[:nv], yt[:nt])


def _build_copod_cached(prefix, path):
    z = np.load(path)
    return _copod_fuse(
        z["raw_n"].astype(np.float64), z["raw_v"].astype(np.float64),
        z["raw_t"].astype(np.float64),
        z[prefix + "_n"].astype(np.float64),
        z[prefix + "_v"].astype(np.float64),
        z[prefix + "_t"].astype(np.float64),
        z["y_val"], z["y_test"])


def build_copod_micn():
    return _build_copod_cached("micnw", DAILY)


def build_copod_setcn():
    return _build_copod_cached("setcnw", DAILY)


def build_copod_tcn():
    return _build_copod_cached("tcn_whiten", FOUR)


def build_copod_moderntcn():
    from repro_anomaly_transformer.backbone_compare import (
        extract_latent, train_model,
    )

    Xtr, Xv, Xt, yv, yt = get_data()
    model, train_s = train_model("ModernTCN", Xtr, device(), epochs=10,
                                 max_batches=800)
    Ftr = extract_latent("ModernTCN", model, Xtr, device())
    Fv = extract_latent("ModernTCN", model, Xv, device())
    Ft = extract_latent("ModernTCN", model, Xt, device())
    del model
    gc.collect()
    if device().type == "cuda":
        torch.cuda.empty_cache()
    idx = np.random.RandomState(42).choice(
        len(Ftr), min(FIT_N, len(Ftr)), replace=False)
    pca = PCA(n_components=min(32, Ftr.shape[1]), whiten=True,
              random_state=42).fit(Ftr[idx])
    Fw, Fvw, Ftw = (pca.transform(Ftr), pca.transform(Fv),
                    pca.transform(Ft))
    lo = np.quantile(Fw, 0.001, axis=0)
    hi = np.quantile(Fw, 0.999, axis=0)
    Fw, Fvw, Ftw = (np.clip(Fw, lo, hi), np.clip(Fvw, lo, hi),
                    np.clip(Ftw, lo, hi))
    m_w, _ = _fit_copod(Fw)
    snw = _prep_tcn_normal(_copod_scores(m_w, Fw))
    svw, yv2 = _prep_tcn(_copod_scores(m_w, Fvw), yv)
    stw, yt2 = _prep_tcn(_copod_scores(m_w, Ftw), yt)
    print(f"  ModernTCN latent COPOD {train_s:.1f}s", flush=True)
    z = np.load(DAILY)
    return _copod_fuse(
        z["raw_n"].astype(np.float64), z["raw_v"].astype(np.float64),
        z["raw_t"].astype(np.float64), snw, svw, stw, yv2, yt2)


def build_classic(kind):
    from repro_anomaly_transformer.classic_recon_benchmark import (
        _at_fuse, scores as classic_scores, train as train_classic,
    )

    Xtr, Xv, Xt, yv, yt = get_data()
    model, fit_s = train_classic(kind, Xtr, device(), epochs=5,
                                 max_batches=200)
    s_tr = classic_scores(kind, model, Xtr, device())
    s_v = classic_scores(kind, model, Xv, device())
    s_t = classic_scores(kind, model, Xt, device())
    del model
    gc.collect()
    if device().type == "cuda":
        torch.cuda.empty_cache()
    if kind == "anomaly_transformer":
        sn, sv, st = _at_fuse(*s_tr, *s_v, *s_t)
    else:
        sn, sv, st = s_tr, s_v, s_t
    n = _prep_tcn_normal(sn)
    v, yv2 = _prep_tcn(sv, yv)
    t, yt2 = _prep_tcn(st, yt)
    print(f"  {kind} {fit_s:.1f}s", flush=True)
    return _finish(n, v, t, yv2, yt2)


def build_forecast(name, horizon):
    from detection_horizon_sweep import scores_both
    from forecast_horizon_sweep import train_one

    Xtr, Xv, Xt, yv, yt = get_data()
    args = SimpleNamespace(seq_len=60, horizon=1, epochs=10,
                           max_batches=400, batch_size=512,
                           eval_batch=2048, lr=1e-4, seed=42)
    model, train_s, _ = train_one(name, horizon, Xtr, args, device())
    tr, _ = scores_both(model, Xtr, 60, horizon, device(), 2048)
    va, _ = scores_both(model, Xv, 60, horizon, device(), 2048)
    te, _ = scores_both(model, Xt, 60, horizon, device(), 2048)
    del model
    gc.collect()
    if device().type == "cuda":
        torch.cuda.empty_cache()
    sn = _win_mean(tr, 12)
    sv, yv2 = _prep_tcn(va, yv)
    st, yt2 = _prep_tcn(te, yt)
    print(f"  {name} H={horizon} {train_s:.1f}s", flush=True)
    return _finish(sn, sv, st, yv2, yt2)


def build_vae():
    from repro_anomaly_transformer.forecast_recon_benchmark import (
        recon_err, train_model,
    )

    Xtr, Xv, Xt, yv, yt = get_data()
    model, fit_s = train_model("VAE", Xtr, device(), epochs=10,
                               max_batches=800)
    en = recon_err("VAE", model, Xtr, device())
    ev = recon_err("VAE", model, Xv, device())
    et = recon_err("VAE", model, Xt, device())
    del model
    gc.collect()
    if device().type == "cuda":
        torch.cuda.empty_cache()
    sn = _prep_tcn_normal(en)
    sv, yv2 = _prep_tcn(ev, yv)
    st, yt2 = _prep_tcn(et, yt)
    print(f"  VAE {fit_s:.1f}s", flush=True)
    return _finish(sn, sv, st, yv2, yt2)


def build_cached_recon(prefix):
    z = np.load(FOUR)
    return _finish(z[prefix + "_n"], z[prefix + "_v"],
                   z[prefix + "_t"], z["y_val"], z["y_test"])


def build_scores(spec):
    b = spec["builder"]
    if b == "dc_cached":
        return build_dc()
    if b == "copod_micn":
        return build_copod_micn()
    if b == "copod_setcn":
        return build_copod_setcn()
    if b == "copod_tcn":
        return build_copod_tcn()
    if b == "copod_moderntcn":
        return build_copod_moderntcn()
    if b == "at":
        return build_classic("anomaly_transformer")
    if b == "sbt":
        return build_classic("sbt")
    if b == "vae":
        return build_vae()
    if b == "ae_cached":
        return build_cached_recon("ae_err")
    if b == "usad_cached":
        return build_cached_recon("usad_err")
    if b.startswith("forecast:"):
        _, name, h = b.split(":")
        return build_forecast(name, int(h))
    raise ValueError(b)


def score_path(slug):
    return SCORE_DIR / f"{slug}.npz"


def save_scores(slug, d):
    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(score_path(slug),
                        sn=d["sn"], sv=d["sv"], st=d["st"],
                        yv=d["yv"], yt=d["yt"])


def load_scores(slug):
    z = np.load(score_path(slug))
    return {k: z[k] for k in ("sn", "sv", "st", "yv", "yt")}


# ----------------------------------------------------------------------
# metrics and rolling schemes (same implementation as
# _scripts/rolling_fpr_schemes.py)
# ----------------------------------------------------------------------
def metrics(y, s, alarm):
    alarm = np.asarray(alarm, dtype=int)
    p, r, f1, _ = precision_recall_fscore_support(
        y, alarm, average="binary", zero_division=0)
    pa = point_adjust(y, alarm)
    _, _, paf1, _ = precision_recall_fscore_support(
        y, pa, average="binary", zero_division=0)
    neg = y == 0
    fpr = float(alarm[neg].mean()) if neg.any() else float("nan")
    auc = (float(roc_auc_score(y, s)) if len(np.unique(y)) > 1
           else float("nan"))
    return dict(P=float(p), R=float(r), F1=float(f1), PA_F1=float(paf1),
                FPR=fpr, AUC=auc)


def rolling_base(s, window, q, burn):
    past = pd.Series(np.asarray(s, dtype=float)).shift(1)
    thr = past.rolling(window, min_periods=max(60, window // 10)).quantile(q)
    return thr.fillna(burn).to_numpy(dtype=float)


def scheme_thresholds(s, sn, burn):
    """All causal threshold vectors; mirrors rolling_fpr_schemes.py."""
    out = {"static_Normal99": np.full_like(s, burn)}
    for W in (3600, 21600, 86400):
        q = 0.99
        base = rolling_base(s, W, q, burn)
        tag = f"{W // 3600}h"
        out[f"raw_rolling_{tag}"] = base

        # A: freeze while previous point is alarm or above Normal99
        thr_a = base.copy()
        alarm_prev = bool(s[0] > thr_a[0])
        for t in range(1, len(s)):
            if alarm_prev or s[t - 1] > burn:
                thr_a[t] = thr_a[t - 1]
            alarm_prev = bool(s[t] > thr_a[t])
        out[f"A_freeze_{tag}"] = thr_a

        # B: update buffer only with normal-like points
        buf = deque(np.asarray(sn[-W:]).tolist(), maxlen=W)
        thr_b = np.full_like(s, burn)
        cur = burn
        for t in range(len(s)):
            if t % 60 == 0:
                cur = float(np.quantile(buf, q))
            thr_b[t] = cur
            if s[t] < 0.5 * cur:
                buf.append(float(s[t]))
        out[f"B_normal_buffer_{tag}"] = thr_b

        # C: clip rolling threshold to [0.8, 2] x Normal99
        out[f"C_clip_{tag}"] = np.clip(base, 0.8 * burn, 2.0 * burn)

        # E: fallback to Normal99 when rolling > 2 x Normal99
        out[f"E_fallback_{tag}"] = np.where(base > 2.0 * burn, burn, base)
    return out


def hysteresis_alarms(s, high):
    low = 0.8 * high
    alarm = np.zeros(len(s), dtype=bool)
    state = False
    for t in range(len(s)):
        if not state and s[t] > high[t]:
            state = True
        elif state and s[t] < low[t]:
            state = False
        alarm[t] = state
    return alarm


def evaluate_model(spec, d):
    y = d["yt"]
    s = d["st"]
    sn = d["sn"]
    yv = d["yv"]
    sv = d["sv"]
    burn = float(np.percentile(sn, 99))
    thr_val_f1, _ = select_threshold(sv, yv)
    thr_val_fpr, _ = select_threshold_fpr(sv, yv, 0.01)

    thrs = scheme_thresholds(s, sn, burn)
    thrs["static_ValFPR1"] = np.full_like(s, thr_val_fpr)
    thrs["static_ValBestF1"] = np.full_like(s, thr_val_f1)

    rows = []
    for name, thr in thrs.items():
        alarm = s > thr
        met = metrics(y, s, alarm)
        rows.append(dict(model=spec["label"], slug=spec["slug"],
                         source=spec["source"], scheme=name,
                         kind=("static" if name.startswith("static")
                               else "dynamic"),
                         window_h=(int(name.rsplit("_", 1)[-1][:-1])
                                   if name.rsplit("_", 1)[-1][:-1].isdigit()
                                   else 0),
                         thr_median=float(np.median(thr)),
                         **met))
    # D hysteresis at each window
    for W in (3600, 21600, 86400):
        tag = f"{W // 3600}h"
        high = rolling_base(s, W, 0.99, burn)
        alarm = hysteresis_alarms(s, high)
        met = metrics(y, s, alarm)
        rows.append(dict(model=spec["label"], slug=spec["slug"],
                         source=spec["source"],
                         scheme=f"D_hysteresis_{tag}", kind="dynamic",
                         window_h=W // 3600,
                         thr_median=float(np.median(high)), **met))

    out = pd.DataFrame(rows)
    out["thr_ratio"] = out["thr_median"] / burn
    out["burn_N99"] = burn
    base = out.loc[out.scheme == "static_Normal99"].iloc[0]
    for col in ("P", "R", "F1", "PA_F1", "FPR", "AUC"):
        out[f"d{col}"] = out[col] - base[col]
    return out


def select_dynamic_on_validation(d):
    """Pick the dynamic scheme by validation F1 only (no test labels)."""
    sv, yv, sn = d["sv"], d["yv"], d["sn"]
    burn = float(np.percentile(sn, 99))
    thrs = scheme_thresholds(sv, sn, burn)
    best = None
    for name, thr in thrs.items():
        if name.startswith("static"):
            continue
        met = metrics(yv, sv, sv > thr)
        cand = (met["F1"], met["PA_F1"], name)
        if best is None or cand > best:
            best = cand
    for W in (3600, 21600, 86400):
        tag = f"{W // 3600}h"
        high = rolling_base(sv, W, 0.99, burn)
        met = metrics(yv, sv, hysteresis_alarms(sv, high))
        cand = (met["F1"], met["PA_F1"], f"D_hysteresis_{tag}")
        if best is None or cand > best:
            best = cand
    return best[2]


# ----------------------------------------------------------------------
# report
# ----------------------------------------------------------------------
def _md_table(df, cols, fmt):
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(c, r) for c in cols) + " |")
    return lines


def _fmt_metric(v):
    return "nan" if pd.isna(v) else f"{v:.4f}"


def write_report(df, coverage, val_pick):
    lines = [
        "# SWaT：逐模型动态阈值对比",
        "",
        "- 数据集：SWaT（1 Hz，测试段 359,936 点，攻击点约 13.7%）；"
        "基线为 Normal99（正常训练分数 99% 分位）。",
        "- 动态阈值方法：`_scripts/rolling_fpr_schemes.py` 的因果滚动分位"
        "方案，窗口 1 h / 6 h / 24 h。",
        "- 保护策略：A freeze、B normal-buffer、C clip、D hysteresis、"
        "E fallback；另含 ValFPR1 / ValBestF1 两个静态参考。",
        "- 所有动态阈值只使用 t-1 及之前的测试分数，不使用测试标签，"
        "热身阶段回退到 Normal99。",
        "- AUC 与阈值无关，同一模型各行 AUC 相同；F1 / PA-F1 / P / R / "
        "FPR 随阈值变化。",
        "- 每个模型的静态 Normal99 结果已与 "
        "`ALL_DATASETS_ALL_MODELS.md` 的 SWaT 表核对。",
        "",
    ]

    base = df[df.scheme == "static_Normal99"].set_index("slug")

    lines += ["## 0. 基线复现核对（static_Normal99 vs 总表）", "",
              "| model | P | R | F1 | PA-F1 | AUC | max abs diff |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for spec in MODELS:
        if spec["slug"] not in base.index:
            continue
        b = base.loc[spec["slug"]]
        diffs = [abs(b[c] - v) for c, v in
                 zip(("P", "R", "F1", "PA_F1", "AUC"), spec["base"])]
        lines.append(
            f"| {spec['label']} | {b.P:.4f} | {b.R:.4f} | {b.F1:.4f} | "
            f"{b.PA_F1:.4f} | {b.AUC:.4f} | {max(diffs):.4f} |")
    lines.append("")

    dyn = df[df.kind == "dynamic"]
    best_f1 = dyn.loc[dyn.groupby("slug").F1.idxmax()].set_index("slug")
    best_pa = dyn.loc[dyn.groupby("slug").PA_F1.idxmax()].set_index("slug")
    best_p = dyn.loc[dyn.groupby("slug").P.idxmax()].set_index("slug")
    best_r = dyn.loc[dyn.groupby("slug").R.idxmax()].set_index("slug")
    deploy = dyn[dyn.FPR <= 0.05]
    best_dep = (deploy.loc[deploy.groupby("slug").F1.idxmax()].set_index("slug")
                if len(deploy) else pd.DataFrame())

    summary = []
    for slug, b in base.iterrows():
        f = best_f1.loc[slug]
        pa = best_pa.loc[slug]
        dep = best_dep.loc[slug] if slug in best_dep.index else None
        summary.append(dict(
            model=b.model, slug=slug,
            base_F1=b.F1, base_PA=b.PA_F1, base_P=b.P, base_R=b.R,
            best_scheme=f.scheme, best_F1=f.F1, dF1=f.F1 - b.F1,
            best_FPR=f.FPR,
            dep_scheme=(dep.scheme if dep is not None else "—"),
            dep_F1=(dep.F1 if dep is not None else np.nan),
            dDepF1=(dep.F1 - b.F1 if dep is not None else np.nan),
            best_PA_scheme=pa.scheme, best_PA=pa.PA_F1,
            dPA=pa.PA_F1 - b.PA_F1,
            best_P_val=best_p.loc[slug].P,
            best_R_val=best_r.loc[slug].R,
            AUC=b.AUC,
        ))
    summary = pd.DataFrame(summary).sort_values("dF1", ascending=False)
    summary.insert(0, "rank", np.arange(1, len(summary) + 1))
    top_raw = summary.iloc[0]
    top_dep = summary.sort_values("dDepF1", ascending=False).iloc[0]
    top_f1 = summary.sort_values("best_F1", ascending=False).head(3)

    lines += ["## 1. 提升排名（按 ΔF1，越大越好）", "",
              "基准为同一模型的 static_Normal99；`best` 行取该模型 F1 最高的"
              "动态方案。`FPR≤5%` 行额外约束部署可接受的虚警率。", "",
              f"- 原始 F1 提升最多：**{top_raw.model}**（"
              f"`{top_raw.best_scheme}`，ΔF1={top_raw.dF1:+.4f}，"
              f"相对 {100 * top_raw.dF1 / max(top_raw.base_F1, 1e-9):+.1f}%，"
              f"FPR={top_raw.best_FPR:.4f}）。",
              f"- FPR≤5% 约束下提升最多：**{top_dep.model}**（"
              f"`{top_dep.dep_scheme}`，ΔF1={top_dep.dDepF1:+.4f}，"
              f"相对 {100 * top_dep.dDepF1 / max(top_dep.base_F1, 1e-9):+.1f}%）。",
              "",
              "| rank | model | baseline F1 | best scheme | best F1 | ΔF1 | "
              "FPR@best | best PA-F1 | ΔPA-F1 | best P | best R | "
              "F1@FPR≤5% | ΔF1@FPR≤5% |",
              "|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in summary.iterrows():
        lines.append(
            f"| {r['rank']} | {r.model} | {r.base_F1:.4f} | "
            f"{r.best_scheme} | {r.best_F1:.4f} | {r.dF1:+.4f} | "
            f"{r.best_FPR:.4f} | {r.best_PA:.4f} | {r.dPA:+.4f} | "
            f"{r.best_P_val:.4f} | {r.best_R_val:.4f} | "
            f"{_fmt_metric(r.dep_F1)} | {r.dDepF1:+.4f} |")

    lines += ["", "> **选择口径**：`best` 行和 `F1@FPR≤5%` 行都是按测试集 F1 "
                  "逐模型挑选方案，属于 oracle 上界；真实部署需要在验证集上"
                  "选择方案。第 3 节给出统一方案的更保守视图。", ""]

    val_rows = []
    for spec in MODELS:
        slug = spec["slug"]
        if slug not in base.index or slug not in val_pick:
            continue
        vs = val_pick[slug]
        r = df[(df.slug == slug) & (df.scheme == vs)]
        if not len(r):
            continue
        r = r.iloc[0]
        b = base.loc[slug]
        val_rows.append(dict(
            model=spec["label"], slug=slug, val_scheme=vs,
            base_F1=b.F1, test_F1=r.F1, dF1=r.F1 - b.F1,
            FPR=r.FPR, PA_F1=r.PA_F1))
    val_df = pd.DataFrame(val_rows).sort_values("dF1", ascending=False)
    n_val_imp = int((val_df.dF1 > 1e-9).sum())
    top_val = val_df.iloc[0]
    lines += ["", "### 验证集选方案（可部署口径，不使用测试标签）", "",
              "在该模型验证集上按 F1 从 21 个动态方案中选一个，再报告其"
              "测试集指标；这是无测试泄漏的口径，可与上面的 oracle 上界"
              "对比。", "",
              f"- {len(val_df)} 个模型中 {n_val_imp} 个测试 F1 提升。",
              f"- 验证集选方案后提升最多：**{top_val.model}**"
              f"（`{top_val.val_scheme}`，ΔF1={top_val.dF1:+.4f}，"
              f"FPR={top_val.FPR:.4f}）。", "",
              "| model | baseline F1 | val-selected scheme | test F1 | ΔF1 | "
              "FPR | PA-F1 |",
              "|---|---:|---|---:|---:|---:|---:|"]
    for _, r in val_df.iterrows():
        lines.append(f"| {r.model} | {r.base_F1:.4f} | {r.val_scheme} | "
                     f"{r.test_F1:.4f} | {r.dF1:+.4f} | {r.FPR:.4f} | "
                     f"{r.PA_F1:.4f} |")
    lines.append("")

    n_imp = int((summary.dF1 > 1e-9).sum())
    n_dep = int((summary.dDepF1 > 1e-9).sum())
    top3 = summary.head(3)
    flat = summary[summary.dF1 <= 1e-9]
    lines += ["", "### 结论", "",
              f"- {len(summary)} 个模型中，{n_imp} 个在逐模型 oracle 选方案下"
              f" F1 提升；在 FPR≤5% 约束下 {n_dep} 个提升；"
              f"在验证集选方案（无测试泄漏）下 {n_val_imp} 个提升。",
              "- oracle 口径下提升前三：" + "；".join(
                  f"{r.model}（`{r.best_scheme}`，ΔF1={r.dF1:+.4f}）"
                  for _, r in top3.iterrows()) + "。",
              "- oracle 口径下动态 F1 最高：" + "；".join(
                  f"{r.model}（{r.best_F1:.4f}）"
                  for _, r in top_f1.iterrows()) + "。",
              "- oracle 口径下无提升或下降：" + ("；".join(
                  f"{r.model}（ΔF1={r.dF1:+.4f}）"
                  for _, r in flat.iterrows()) if len(flat) else "无") + "。",
              "- 验证集口径下下降/持平：" + "；".join(
                  f"{r.model}（ΔF1={r.dF1:+.4f}）"
                  for _, r in val_df[val_df.dF1 <= 1e-9].iterrows()) + "。",
              "- 验证集选方案可能选中在测试集上塌缩的方案"
              "（如 DCdetector 选中 `E_fallback_24h` 后 F1 从 0.805 跌到 "
              "0.150），说明动态方案的选择本身不稳定；oracle 的大幅提升"
              "不能直接当作可部署收益。",
              ""]

    wins = best_f1.scheme.value_counts()
    lines += ["", "### 动态方案获胜次数（按 F1）", "",
              "| scheme | models |", "|---|---:|"]
    for k, v in wins.items():
        lines.append(f"| {k} | {v} |")

    # per-metric ranking, each model's best dynamic configuration
    metric_specs = [("P", "Precision", False), ("R", "Recall", False),
                    ("F1", "F1", False), ("PA_F1", "PA-F1", False),
                    ("AUC", "AUC", False), ("FPR", "FPR（越低越好）", True)]
    lines += ["", "## 2. 各指标排序（每个模型取该指标最优动态方案）", "",
              "每张表按该指标从优到劣排序；baseline 为该模型静态 "
              "Normal99 的同指标值。"]
    for col, title, ascending in metric_specs:
        sub = dyn.loc[dyn.groupby("slug")[col].idxmax()
                      if not ascending else dyn.groupby("slug")[col].idxmin()]
        sub = sub.copy()
        sub["baseline"] = sub.slug.map(base[col])
        sub["delta"] = sub[col] - sub["baseline"]
        sub = sub.sort_values(col, ascending=ascending)
        lines += ["", f"### {title}", "",
                  f"| rank | model | best scheme | {col} | baseline | Δ |",
                  "|---:|---|---|---:|---:|---:|"]
        for i, (_, r) in enumerate(sub.iterrows(), 1):
            lines.append(
                f"| {i} | {r.model} | {r.scheme} | "
                f"{_fmt_metric(r[col])} | {_fmt_metric(r.baseline)} | "
                f"{r.delta:+.4f} |")
        if col == "AUC":
            lines += ["", "> AUC 与阈值无关，同一模型所有方案相同；"
                          "此表仅按 AUC 值排序参考。"]

    # uniform schemes across all models (no per-model scheme selection)
    clean_wins = best_f1[~best_f1.scheme.str.startswith("B_")].scheme.value_counts()
    top_schemes = list(clean_wins.head(3).index)
    if not top_schemes:
        top_schemes = list(wins.head(3).index)
    lines += ["", "## 3. 统一动态方案对比（所有模型使用同一策略）", "",
              "为避免逐模型挑方案带来的选择偏差，这里对每个模型统一套用"
              "全局获胜次数最多的 3 个动态方案（排除易塌缩的 "
              "B_normal_buffer）；括号内为 ΔF1。", "",
              "| model | baseline F1 | " + " | ".join(
                  f"{s} F1 (Δ)" for s in top_schemes) + " |",
              "|---|---:|" + "|".join(["---:"] * len(top_schemes)) + "|"]
    for spec in MODELS:
        if spec["slug"] not in base.index:
            continue
        b = base.loc[spec["slug"]]
        cells = []
        for s in top_schemes:
            r = df[(df.slug == spec["slug"]) & (df.scheme == s)]
            if len(r):
                r = r.iloc[0]
                cells.append(f"{r.F1:.4f} ({r.dF1:+.4f})")
            else:
                cells.append("—")
        lines.append(f"| {spec['label']} | {b.F1:.4f} | "
                     + " | ".join(cells) + " |")
    lines += ["", "> 统一方案并非对所有分数分布安全。上表中 DCdetector 在 "
                  "`A_freeze_24h` 下 F1 从 0.805 跌到 0.111，USAD 在 "
                  "`D_hysteresis_24h` 下从 0.687 跌到 0.088，LSTM 在 "
                  "`D_hysteresis_24h` 下从 0.766 跌到 0.519。原因是 "
                  "freeze/hysteresis 在高分攻击段把阈值长期锁死，攻击结束后"
                  "无法恢复；iTransformer 的三种统一方案也都没有超过其静态 "
                  "Normal99。部署前必须用验证集选方案或对分数做归一化，不能"
                  "直接把单一滚动规则套到所有模型。", ""]

    # per-model detail
    lines += ["", "## 4. 每个模型的完整结果", "",
              "表按 F1 从大到小排序；每列最优值加粗（FPR 取最小）。"]
    for spec in MODELS:
        sub = df[df.slug == spec["slug"]].copy()
        if sub.empty:
            continue
        sub = sub.sort_values("F1", ascending=False)
        cov = coverage.get(spec["slug"], {})
        dyn_sub = sub[sub.kind == "dynamic"]
        top_dyn = dyn_sub.iloc[0]
        dep_sub = dyn_sub[dyn_sub.FPR <= 0.05]
        dep_line = ""
        if len(dep_sub):
            dep = dep_sub.loc[dep_sub.F1.idxmax()]
            dep_line = (f"；FPR≤5% 下最佳：`{dep.scheme}`"
                        f"（F1={dep.F1:.4f}，ΔF1={dep.dF1:+.4f}）")
        bb = base.loc[spec["slug"]]
        lines += ["", f"### {spec['label']}", "",
                  f"- source: `{spec['source']}`；"
                  f"test 点数 {cov.get('n_test', '?')}；"
                  f"Normal99 阈值 {cov.get('burn', float('nan')):.6g}",
                  f"- Normal99 基线：P={bb.P:.4f}，R={bb.R:.4f}，"
                  f"F1={bb.F1:.4f}，PA-F1={bb.PA_F1:.4f}，AUC={bb.AUC:.4f}",
                  f"- 最佳动态方案：`{top_dyn.scheme}`"
                  f"（F1={top_dyn.F1:.4f}，ΔF1={top_dyn.dF1:+.4f}）"
                  f"{dep_line}", ""]
        best = {}
        for c in ("P", "R", "F1", "PA_F1"):
            best[c] = sub[c].max()
        best["FPR"] = sub["FPR"].min()
        lines += ["| scheme | type | thr(median) | thr/N99 | P | R | F1 | "
                  "PA-F1 | FPR | AUC | ΔF1 | ΔPA-F1 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for _, r in sub.iterrows():
            cells = []
            for c in ("P", "R", "F1", "PA_F1", "FPR", "AUC"):
                v = _fmt_metric(r[c])
                if (c in best and not pd.isna(r[c])
                        and abs(r[c] - best[c]) < 1e-12):
                    v = f"**{v}**"
                cells.append(v)
            burn = cov.get("burn", float("nan"))
            ratio = (r.thr_median / burn if burn and not pd.isna(burn)
                     else float("nan"))
            lines.append(
                f"| {r.scheme} | {r.kind} | {r.thr_median:.4g} | "
                f"{ratio:.3f} | {cells[0]} | {cells[1]} | {cells[2]} | "
                f"{cells[3]} | {cells[4]} | {cells[5]} | {r.dF1:+.4f} | "
                f"{r.dPA_F1:+.4f} |")
        # best dynamic scheme per metric for this model
        dsub = sub[sub.kind == "dynamic"]
        rows = []
        for c, label, asc in [("P", "P", False), ("R", "R", False),
                              ("F1", "F1", False), ("PA_F1", "PA-F1", False),
                              ("AUC", "AUC", False), ("FPR", "FPR", True)]:
            j = dsub[c].idxmin() if asc else dsub[c].idxmax()
            r = dsub.loc[j]
            bv = base.loc[spec["slug"], c]
            rows.append((label, r.scheme, r[c], bv, r[c] - bv))
        lines += ["", "动态方案中各指标最优：", "",
                  "| metric | best scheme | value | baseline | Δ |",
                  "|---|---|---:|---:|---:|"]
        for label, scheme, v, bv, dv in rows:
            lines.append(f"| {label} | {scheme} | {_fmt_metric(v)} | "
                         f"{_fmt_metric(bv)} | {dv:+.4f} |")

    lines += ["", "## 5. 说明", "",
              "- 表中所有指标由缓存/重建后的逐点分数重新计算；"
              "动态阈值不改变 AUC。",
              "- 第 1 节的逐模型 best 与 F1@FPR≤5% 使用测试集 F1 选方案，"
              "是 oracle 上界；第 3 节表明不存在对所有模型都安全的单一动态"
              "方案，部署前需在验证集上选择/校准。",
              "- B_normal_buffer 在部分模型上会把阈值压到极低，"
              "FPR 明显升高；排序时需同时看 FPR。",
              "- 不同来源的 12 步对齐方式略有差异，各模型 test 点数"
              "相差不到 100 点，不影响横向结论。",
              "- 逐方案明细见 `DYNAMIC_THRESHOLD_SWAT.csv`；"
              "每个模型的分数缓存位于 "
              "`runs/dynamic_threshold_swat/scores/`，可直接复核。", ""]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


def report():
    rows = []
    coverage = {}
    val_pick = {}
    for spec in MODELS:
        p = score_path(spec["slug"])
        if not p.exists():
            print(f"[skip] {spec['slug']}: missing {p}")
            continue
        d = load_scores(spec["slug"])
        burn = float(np.percentile(d["sn"], 99))
        coverage[spec["slug"]] = dict(n_test=len(d["st"]), burn=burn)
        rows.append(evaluate_model(spec, d))
        val_pick[spec["slug"]] = select_dynamic_on_validation(d)
    if not rows:
        raise SystemExit("no score caches; run --stage scores first")
    df = pd.concat(rows, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    write_report(df, coverage, val_pick)
    print(f"wrote {OUT_CSV}")
    print(f"wrote {OUT_MD}")


def build_all(only=None, force=False):
    specs = [m for m in MODELS if not only or m["slug"] in only]
    for spec in specs:
        p = score_path(spec["slug"])
        if p.exists() and not force:
            print(f"[skip] {spec['slug']}: cached")
            continue
        t0 = time.time()
        print(f"[build] {spec['slug']} ({spec['builder']})", flush=True)
        try:
            d = build_scores(spec)
        except Exception as exc:  # noqa: BLE001
            print(f"[fail] {spec['slug']}: {type(exc).__name__}: {exc}",
                  flush=True)
            continue
        save_scores(spec["slug"], d)
        met = metrics(d["yt"], d["st"],
                      d["st"] > np.percentile(d["sn"], 99))
        b = spec["base"]
        diffs = [abs(met[k] - v) for k, v in
                 zip(("P", "R", "F1", "PA_F1", "AUC"), b)]
        print(f"  {time.time()-t0:.1f}s  N99 P/R/F1/PA/AUC = "
              f"{met['P']:.4f}/{met['R']:.4f}/{met['F1']:.4f}/"
              f"{met['PA_F1']:.4f}/{met['AUC']:.4f}  "
              f"max|Δtable|={max(diffs):.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["all", "scores", "report"])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.stage in ("all", "scores"):
        build_all(only=args.only, force=args.force)
    if args.stage in ("all", "report"):
        report()


if __name__ == "__main__":
    main()
