# -*- coding: utf-8 -*-
"""模型泛化性 / 鲁棒性 / 跨领域稳定性指标 + 熵权法综合评分排名（无量纲数值口径）。

读取 ``run_horizon_sweep.py``（或 ``run.py``）生成的 ``metrics.json`` 结果，
对每个模型计算三类新增指标，然后用**熵权法**确定各指标权重并计算综合评分、
给出排名。只依赖 Python 标准库，可完全离线运行。

指标定义（均为“越小越好”的 cost 型无量纲数值，**不再使用排名**）：

1. **基础测试指标**：MAE、RMSE、MAPE、P95-APE、ER5%。在每个数据集（domain）
   内按该指标对模型做“相对最优值”无量纲化：
   r_ij = x_ij / min_i x_ij（1=该数据集最优，越大越差；若所有模型相同则记 1）；
   再跨数据集取平均，得到每个模型各指标的无量纲比值（保留模型间差距的大小，
   而不是只看名次）。
2. **泛化性（Generalization）**：五个基础指标无量纲比值的均值（越小越好），
   衡量模型在未见测试段/不同数据集上的平均表现。
3. **鲁棒性（Robustness）**：优先使用 ``metrics["robustness"]`` 中的输入扰动
   结果（噪声 σ=0.01/0.05、随机缺失 5%/10%）：每个（数据集, 扰动条件）下
   对扰动 MAE 做同样的相对最优值无量纲化（x/min），再跨条件与数据集取平均
   （越小越鲁棒）。
   如果旧结果里没有扰动字段（``run_horizon_sweep.py`` 早期版本未计算），
   则自动回退为“时间段鲁棒性代理”：``(test MAE - val MAE) / |val MAE|``
   的逐数据集相对最优值无量纲化均值，并在报告中明确标注为代理口径。
4. **跨领域稳定性（Cross-domain Stability）**：五指标无量纲比值均值 +
   五指标跨数据集无量纲比值标准差均值（越小越好）。既惩罚“平均水平差”，也惩罚
   “跨数据集波动大”，避免“稳定地最差（std=0）”被误判为最稳定。
5. **参数量（Params）**：``metrics["training"]["params"]``（可训练张量元素数，
   随输入通道数略有变化）在全部数据集上的均值，再换算为相对最优比值
   r = params / min(params)（越小越轻量）。
6. **实时性（Latency）**：``metrics["latency"]["median_ms"]``（batch=1、GPU 上
   预热 20 次后重复 200 次的中位单步推断延迟）在全部数据集上的均值，再换算为
   r = latency / min(latency)（越小越实时）。

熵权法：
- 指标矩阵 X[n_models, n_indicators] 为上述无量纲比值（全部为越小越好 cost 型）；
- 稳健缩尾（soft winsorization）：为避免 Transformer 这类极端基线把极差拉大、
  使其余模型得分挤在 100 附近，对每个指标列按四分位距取围栏
  [Q1 - 1.5*IQR, Q3 + 1.5*IQR]，围栏外的值做对数软截断
  w = fence ± k*ln(1 + |x-fence|/k)（k = 0.25*IQR），既压缩离群点影响，
  又保持模型之间严格可区分（不出现并列截断）；
- 极差标准化（cost）：y_ij = (max_i w_ij - w_ij) / (max_i w_ij - min_i w_ij)，
  若某指标所有模型相同则 y 全 0（无信息，权重 0）；
- p_ij = y_ij / sum_i y_ij，e_j = -(1/ln n) sum_i p_ij ln p_ij，
  d_j = 1 - e_j，w_j = d_j / sum_j d_j；
- 综合评分 score_i = sum_j w_j * r_ij（加权比值和，**越小越好**，按升序排名）；
  其中与权重相乘的 r_ij 就是相对最优比值 x/min（如 1.016*MAE 权重 +
  1.020*RMSE 权重 + …，参数量的 r 为 params/min(params)、实时性同理），
  不是排名、也不是极差标准化后的值；y_ij 仅用于计算熵值与权重。
- 主排名使用 10 个指标（5 个基础指标 + 泛化性 + 鲁棒性 + 跨领域稳定性 +
  参数量 + 实时性）；另给出仅用 3 个新增宏观指标（泛化/鲁棒/稳定）的辅助
  评分与排名。

输出（默认写到 ``<root>/entropy_ranking/``）：
    entropy_ranking.csv   （唯一指标文件：三组各模型综合评分/排名与全部指标值）

用法：
    python -I forecasting/entropy_ranking.py
    python -I forecasting/entropy_ranking.py \\
        --root forecasting/compare_clean_vs_raw/after --horizon 20 --mode both
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent

BASE_METRICS = [
    ("mae", "MAE"),
    ("rmse", "RMSE"),
    ("mape", "MAPE"),
    ("p95_ape", "P95-APE"),
    ("er5_pct", "ER5%"),
]
ROBUST_CONDS = ["noise_0.01", "noise_0.05", "missing_0.05", "missing_0.10"]
IND_ALL = ["MAE", "RMSE", "MAPE", "P95-APE", "ER5%",
           "泛化性", "鲁棒性", "跨领域稳定性", "参数量", "实时性"]
IND_MACRO = ["泛化性", "鲁棒性", "跨领域稳定性"]
ALL_COST = ["cost"] * len(IND_ALL)

SHORT_MODEL = {
    "itransformer": "iTransformer",
    "transformer": "Transformer",
    "itransformer_s_revin_res": "s_revin_res",
}
MODEL_ALIAS = {"s_revin_res": "itransformer_s_revin_res"}


def is_finite(v):
    try:
        return v is not None and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def mean(xs):
    vals = [float(x) for x in xs if is_finite(x)]
    return statistics.fmean(vals) if vals else 0.0


def pstdev(xs):
    vals = [float(x) for x in xs if is_finite(x)]
    return statistics.pstdev(vals) if len(vals) > 1 else 0.0


def canon_model(name):
    s = str(name).strip()
    return MODEL_ALIAS.get(s, s)


def sanitize_cost_values(values: dict) -> dict:
    """把 NaN/Inf/缺失值替换为该列有限值中的最差值（cost 型）。

    某模型在个别数据集上发散时 metrics.json 中会出现 NaN（状态仍为 ok），
    直接参与 x/min 与标准差会得到 NaN；这里按“该项最差”处理，避免崩溃。
    """
    finite = {k: float(v) for k, v in values.items() if is_finite(v)}
    if not finite:
        return {k: 1.0 for k in values}
    worst = max(finite.values())
    return {k: (float(v) if is_finite(v) else worst)
            for k, v in values.items()}


def ratio_cost_map(values: dict) -> dict:
    """相对最优值比值（cost 型）：x / min(x)，1=最优，越大越差。"""
    values = sanitize_cost_values(values)
    lo = min(values.values())
    hi = max(values.values())
    if hi - lo <= 1e-12:
        return {k: 1.0 for k in values}
    if lo > 1e-12:
        return {k: v / lo for k, v in values.items()}
    # min<=0 的兜底：避免除零，映射到 [1, 2] 且保持越小越好
    return {k: 1.0 + (v - lo) / (hi - lo) for k, v in values.items()}


def load_entries(root: Path, modes, horizon, models_filter=None,
                 datasets_filter=None):
    """扫描 root/<mode>/.../metrics.json，返回 {(mode, model, dataset): rec}。"""
    entries = {}
    for mode in modes:
        base = root / mode
        if not base.exists():
            # 允许 root 本身就是某一模式的目录
            base = root
        if not base.exists():
            continue
        for p in sorted(base.rglob("metrics.json")):
            try:
                rec = json.loads(p.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            if rec.get("status") != "ok":
                continue
            if int(rec.get("horizon", -1)) != int(horizon):
                continue
            if rec.get("mode") and rec.get("mode") != mode:
                continue
            model = str(rec.get("model", ""))
            dataset = str(rec.get("dataset", ""))
            if models_filter and model not in models_filter:
                continue
            if datasets_filter and dataset not in datasets_filter:
                continue
            entries[(mode, model, dataset)] = rec
    return entries


def analyze(entries, domains, models_preferred):
    """对给定 domains=[(mode, ds), ...] 计算指标与熵权评分。"""
    all_models = sorted({m for (_, m, _) in entries})
    if models_preferred:
        preferred = [m for m in models_preferred if m in all_models]
        extras = [m for m in all_models if m not in preferred]
        all_models = preferred + extras
    models = [m for m in all_models
              if all((mo, m, ds) in entries for mo, ds in domains)]
    if not models:
        return None
    datasets = []
    for mo, ds in domains:
        if (mo, ds) not in datasets:
            datasets.append((mo, ds))

    # 基础指标：逐 domain 对模型做相对最优值无量纲化（cost：x/min，1=最优，越大越差）
    norm_lists = {k: {m: [] for m in models} for k, _ in BASE_METRICS}
    raw = {k: {m: [] for m in models} for k, _ in BASE_METRICS}
    robust_norm_lists = {m: [] for m in models}
    robust_rel_lists = {m: [] for m in models}
    params_lists = {m: [] for m in models}
    latency_lists = {m: [] for m in models}
    robust_sources = []
    for mo, ds in domains:
        for key, _ in BASE_METRICS:
            vals_raw = {m: entries[(mo, m, ds)]["metrics"]["test"][key]
                        for m in models}
            vals = sanitize_cost_values(vals_raw)
            cm = ratio_cost_map(vals)
            for m in models:
                norm_lists[key][m].append(cm[m])
                raw[key][m].append(vals[m])

        # 参数量 / 实时性（效率指标），跨数据集取均值
        for m in models:
            rec = entries[(mo, m, ds)]
            tr = rec.get("training") or {}
            la = rec.get("latency") or {}
            if is_finite(tr.get("params")):
                params_lists[m].append(float(tr["params"]))
            if is_finite(la.get("median_ms")):
                latency_lists[m].append(float(la["median_ms"]))

        # 鲁棒性：优先扰动，缺失则回退 val→test 时间漂移代理
        have_pert = True
        for m in models:
            rb = entries[(mo, m, ds)]["metrics"].get("robustness") or {}
            if not all(c in rb and "mae" in rb[c] for c in ROBUST_CONDS):
                have_pert = False
                break
        if have_pert:
            clean = sanitize_cost_values({
                m: entries[(mo, m, ds)]["metrics"]["test"]["mae"]
                for m in models})
            for c in ROBUST_CONDS:
                vals = sanitize_cost_values({
                    m: entries[(mo, m, ds)]["metrics"]
                    ["robustness"][c]["mae"] for m in models})
                cm = ratio_cost_map(vals)
                for m in models:
                    robust_norm_lists[m].append(cm[m])
                    robust_rel_lists[m].append(
                        (vals[m] - clean[m]) / max(clean[m], 1e-12))
            robust_sources.append("perturbation")
        else:
            rel_raw = {}
            for m in models:
                mt = entries[(mo, m, ds)]["metrics"]
                test_mae = mt["test"]["mae"]
                val_mae = mt["val"]["mae"]
                if is_finite(test_mae) and is_finite(val_mae):
                    test_mae, val_mae = float(test_mae), float(val_mae)
                    rel_raw[m] = ((test_mae - val_mae)
                                  / max(abs(val_mae), 1e-12))
                else:
                    rel_raw[m] = None
            rel = sanitize_cost_values(rel_raw)
            q = {m: 1.0 + rel[m] for m in models}  # = test/val（val>0 时）
            cm = ratio_cost_map(q)
            for m in models:
                robust_norm_lists[m].append(cm[m])
                robust_rel_lists[m].append(rel[m])
            robust_sources.append("temporal_proxy")

    if all(s == "perturbation" for s in robust_sources):
        robust_source = "perturbation"
    elif all(s == "temporal_proxy" for s in robust_sources):
        robust_source = "temporal_proxy"
    else:
        robust_source = "mixed"

    avg_norm = {label: {m: mean(norm_lists[key][m]) for m in models}
                for key, label in BASE_METRICS}
    raw_mean = {label: {m: mean(raw[key][m]) for m in models}
                for key, label in BASE_METRICS}
    generalization = {m: mean([avg_norm[label][m]
                               for _, label in BASE_METRICS])
                      for m in models}
    norm_std = {m: mean([pstdev(norm_lists[key][m])
                         for key, _ in BASE_METRICS]) for m in models}
    # 稳定性 = 平均无量纲水平 + 跨数据集无量纲波动；避免“稳定地最差”得高分
    stability = {m: generalization[m] + norm_std[m] for m in models}
    robustness = {m: mean(robust_norm_lists[m]) for m in models}
    robustness_rel = {m: mean(robust_rel_lists[m]) for m in models}

    # 效率指标：参数量 / 实时性（跨数据集均值，再做 x/min 相对最优比值）
    have_params = all(params_lists[m] for m in models)
    have_latency = all(latency_lists[m] for m in models)
    params_mean = ({m: mean(params_lists[m]) for m in models}
                   if have_params else {})
    latency_mean = ({m: mean(latency_lists[m]) for m in models}
                    if have_latency else {})
    params_ratio = ratio_cost_map(params_mean) if have_params else {}
    latency_ratio = ratio_cost_map(latency_mean) if have_latency else {}
    ind_all_names = list(IND_ALL[:8])
    if have_params:
        ind_all_names.append("参数量")
    if have_latency:
        ind_all_names.append("实时性")

    # 指标矩阵（全部 cost：越小越好，均为无量纲数值而非排名）
    vals_all = {}
    vals_macro = {}
    for m in models:
        row = [avg_norm[label][m] for _, label in BASE_METRICS] + [
            generalization[m], robustness[m], stability[m]]
        if have_params:
            row.append(params_ratio[m])
        if have_latency:
            row.append(latency_ratio[m])
        vals_all[m] = row
        vals_macro[m] = [generalization[m], robustness[m], stability[m]]

    dirs_all = ["cost"] * len(ind_all_names)
    res_all = entropy_weight_score(models, ind_all_names, vals_all, dirs_all)
    res_macro = entropy_weight_score(models, IND_MACRO, vals_macro, ALL_COST)

    return {
        "models": models,
        "domains": datasets,
        "robust_source": robust_source,
        "avg_norm": avg_norm,
        "raw_mean": raw_mean,
        "generalization": generalization,
        "robustness": robustness,
        "robustness_rel": robustness_rel,
        "stability": stability,
        "stability_norm_std": norm_std,
        "ind_all": ind_all_names,
        "params_mean": params_mean,
        "latency_mean": latency_mean,
        "params_ratio": params_ratio,
        "latency_ratio": latency_ratio,
        "values_all": vals_all,
        "values_macro": vals_macro,
        "entropy_all": res_all,
        "entropy_macro": res_macro,
        "per_domain_norm": norm_lists,
        "per_domain_raw": raw,
    }


def _quantile(xs, q):
    """线性插值分位数（纯标准库实现）。"""
    s = sorted(float(x) for x in xs)
    n = len(s)
    if n == 1:
        return s[0]
    pos = (n - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


WINSOR_K_IQR = 0.25  # 软截断斜率系数：k = WINSOR_K_IQR * IQR


def _soft_winsorize(col):
    """Tukey 围栏 + 对数软截断，压缩极端离群点（如 Transformer）的影响。

    围栏为 [Q1-1.5*IQR, Q3+1.5*IQR]；围栏外按
    w = fence ± k*ln(1 + |x-fence|/k) 压缩（k=0.25*IQR），
    保持单调性（模型仍可区分），但不再让极差被离群点无限拉大。
    """
    q1 = _quantile(col, 0.25)
    q3 = _quantile(col, 0.75)
    iqr = q3 - q1
    if iqr <= 1e-12:
        return list(col)
    lo_f = q1 - 1.5 * iqr
    hi_f = q3 + 1.5 * iqr
    k = WINSOR_K_IQR * iqr
    out = []
    for v in col:
        if v > hi_f:
            out.append(hi_f + k * math.log1p((v - hi_f) / k))
        elif v < lo_f:
            out.append(lo_f - k * math.log1p((lo_f - v) / k))
        else:
            out.append(v)
    return out


def entropy_weight_score(models, ind_names, values, directions):
    """熵权法。values[model] 为与 ind_names 对齐的无量纲比值列表（cost：越小越好）。"""
    n = len(models)
    m = len(ind_names)
    y = {mod: [0.0] * m for mod in models}
    wins = {mod: [0.0] * m for mod in models}
    vals_clean = {mod: [0.0] * m for mod in models}
    ents, divs = [], []
    for j in range(m):
        col_raw = [float(values[mod][j]) for mod in models]
        finite = [v for v in col_raw if math.isfinite(v)]
        worst = max(finite) if finite else 1.0
        col_raw = [v if math.isfinite(v) else worst for v in col_raw]
        for i, mod in enumerate(models):
            vals_clean[mod][j] = col_raw[i]
        col = _soft_winsorize(col_raw)
        for i, mod in enumerate(models):
            wins[mod][j] = col[i]
        lo, hi = min(col), max(col)
        if hi - lo <= 1e-12:
            ys = [0.0] * n
            e = 1.0
        else:
            if directions[j] == "cost":
                ys = [(hi - v) / (hi - lo) for v in col]
            else:
                ys = [(v - lo) / (hi - lo) for v in col]
            s = sum(ys)
            if s <= 0 or n <= 1:
                e = 1.0
            else:
                p = [v / s for v in ys]
                e = -sum(pi * math.log(pi) for pi in p if pi > 0) / math.log(n)
                e = max(0.0, min(1.0, e))
        d = max(0.0, 1.0 - e)
        ents.append(e)
        divs.append(d)
        for i, mod in enumerate(models):
            y[mod][j] = ys[i]
    total_d = sum(divs)
    if total_d <= 1e-12:
        weights = [1.0 / m] * m if m else []
    else:
        weights = [d / total_d for d in divs]
    # 综合评分 = sum_j w_j * 原始无量纲比值 r_ij（如 1.016*w_MAE + 1.020*w_RMSE + …）
    # 比值越小越好，故 cost 型全部指标按 score 升序排名。
    scores = {mod: sum(weights[j] * vals_clean[mod][j]
                       for j in range(m)) for mod in models}
    if all(d == "cost" for d in directions):
        order = sorted(models, key=lambda x: (scores[x], x))
    else:
        order = sorted(models, key=lambda x: (-scores[x], x))
    ranks = {mod: i for i, mod in enumerate(order, 1)}
    return {
        "ind_names": list(ind_names),
        "directions": list(directions),
        "entropy": ents,
        "divergence": divs,
        "weights": weights,
        "normalized": y,
        "winsorized": wins,
        "scores": scores,
        "ranks": ranks,
        "order": order,
    }


def write_outputs(out_dir: Path, groups):
    """只写唯一的指标文件 entropy_ranking.csv。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    all_groups = [(name, res) for name, res in groups if res is not None]
    with open(out_dir / "entropy_ranking.csv", "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.writer(f)
        all_ind = (all_groups[0][1].get("ind_all", list(IND_ALL))
                   if all_groups else list(IND_ALL))
        w.writerow(["group", "rank", "model", "composite_score",
                    "macro_score", "macro_rank", "robust_source"] +
                   [f"ind_{x}" for x in all_ind])
        for name, res in all_groups:
            er = res["entropy_all"]
            em = res["entropy_macro"]
            for mod in er["order"]:
                w.writerow([
                    name, er["ranks"][mod], mod,
                    f"{er['scores'][mod]:.6f}",
                    f"{em['scores'][mod]:.6f}", em["ranks"][mod],
                    res["robust_source"],
                ] + [f"{v:.6f}" for v in res["values_all"][mod]])
    print(f"[entropy] wrote {out_dir / 'entropy_ranking.csv'}")


def main():
    try:
        sys_stdout = __import__("sys").stdout
        sys_stdout.reconfigure(errors="replace")
    except Exception:  # noqa: BLE001
        pass

    default_root = HERE / "compare_clean_vs_raw" / "after"
    if not ((default_root / "direct").exists()
            or (default_root / "rolling").exists()):
        default_root = HERE
    ap = argparse.ArgumentParser(
        description="泛化性/鲁棒性/跨领域稳定性 + 熵权法综合评分排名（无量纲数值口径，离线）")
    ap.add_argument("--root", default=str(default_root),
                    help="结果根目录（含 direct/、rolling/ 子目录）")
    ap.add_argument("--horizon", type=int, default=20)
    ap.add_argument("--mode", default="both",
                    choices=["both", "direct", "rolling"])
    ap.add_argument("--models", nargs="*", default=None,
                    help='可选模型过滤列表，例如 "[itransformer,s_revin_res,transformer]"')
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    # 兼容 "[a,b,c]" 单 token 写法
    def _parse_optional(vals):
        if not vals:
            return None
        out = []
        for v in vals:
            s = str(v).strip()
            if s.startswith("["):
                s = s[1:]
            if s.endswith("]"):
                s = s[:-1]
            for tok in s.split(","):
                tok = tok.strip().strip("'\"")
                if tok:
                    out.append(tok)
        return out or None

    models_arg = _parse_optional(args.models)
    if models_arg:
        models_arg = [canon_model(m) for m in models_arg]
    models_filter = set(models_arg) if models_arg else None
    datasets_filter = _parse_optional(args.datasets)
    root = Path(args.root)
    if not root.is_absolute():
        root = (HERE.parent / root).resolve()
    args.root = str(root)
    modes = ["direct", "rolling"] if args.mode == "both" else [args.mode]
    entries = load_entries(root, modes, args.horizon, models_filter,
                           datasets_filter)
    if not entries:
        raise SystemExit(
            f"在 {root} 下未找到 horizon={args.horizon} 的 metrics.json")

    # 各 mode 单独分析
    groups = []
    for mode in modes:
        mode_entries = {k: v for k, v in entries.items() if k[0] == mode}
        if not mode_entries:
            continue
        datasets = sorted({ds for (_, _, ds) in mode_entries})
        domains = [(mode, ds) for ds in datasets]
        res = analyze(mode_entries, domains, models_arg)
        if res:
            groups.append((mode, res))
    # combined：把所有 mode×dataset 当作任务一起排名
    if len(modes) > 1:
        dsets = []
        for (mo, _m, ds) in sorted(entries):
            if (mo, ds) not in dsets:
                dsets.append((mo, ds))
        res = analyze(entries, dsets, models_arg)
        if res:
            groups.append(("combined", res))

    out_dir = Path(args.out_dir) if args.out_dir else root / "entropy_ranking"
    if not out_dir.is_absolute():
        out_dir = (HERE.parent / out_dir).resolve()
    write_outputs(out_dir, groups)

    # 控制台简要排名
    for name, res in groups:
        er = res["entropy_all"]
        print(f"\n[entropy] {name} 综合排名（{len(er['ind_names'])} 指标，加权比值和越小越好）：")
        for mod in er["order"]:
            print(f"  {er['ranks'][mod]}. {SHORT_MODEL.get(mod, mod):14s} "
                  f"score={er['scores'][mod]:.4f}  "
                  f"macro_score={res['entropy_macro']['scores'][mod]:.4f} "
                  f"robust_source={res['robust_source']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
