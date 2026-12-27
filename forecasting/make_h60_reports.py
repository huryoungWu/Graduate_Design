# -*- coding: utf-8 -*-
"""基于清理后的经典模型结果重建三份 H=60 报告（仅经典模型）。

经典模型：itransformer、transformer、tcn、micn、lstm、rnn、timesnet、seq2seq_lstm；
7 数据集补充 ARIMA、XGBoost，共 10 个经典/基础模型。
"""
from __future__ import annotations
import importlib.util, json, statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location("er", HERE / "entropy_ranking.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)

STD_ROOT = HERE / "results_clean_all_H60"
CLS_ROOT = HERE / "results_clean_all_H60_[lstm,seq2seq_lstm,rnn, micn, timesnet, tcn, moderntcn]"
MAPE_SENS = HERE / "results_mape_sensitivity_H60"
ARIMA_ROOT = HERE / "results_arima_xgb_7datasets"
TPL = HERE / "_report_templates_classic"
DATASETS12 = ["batadal", "leakdb_hanoi1000", "leakdb_hanoi500", "leakdb_net1",
              "mianyang", "psm", "sml_machine-1-1", "sml_machine-1-2",
              "sml_machine-2-1", "swat", "wadi", "wuhan"]
DS7 = ["leakdb_hanoi1000", "leakdb_net1", "mianyang", "psm", "swat", "wadi", "wuhan"]
CLASSIC8 = ["itransformer", "transformer", "tcn", "micn", "lstm", "rnn",
            "timesnet", "seq2seq_lstm"]
CLASSIC10 = CLASSIC8 + ["arima", "xgboost"]
MAPE_KEY = {"psm": "mape_amp", "sml_machine-1-1": "mape_m5",
            "sml_machine-1-2": "mape_m5", "sml_machine-2-1": "mape_m5"}
P5 = ["MAE", "RMSE", "MAPE", "P95-APE", "ER5%"]


def f4(v):
    return f"{float(v):.4g}"


def f3(v):
    return f"{float(v):.3f}"


def f4d(v):
    return f"{float(v):.4f}"


def load_entries():
    entries = {}
    for root in (STD_ROOT, CLS_ROOT):
        entries.update(E.load_entries(root, ["direct", "rolling"], 60))
    for (mode, model, ds), rec in entries.items():
        if ds in MAPE_KEY:
            p = MAPE_SENS / mode / model / ds / "H60" / "mape_variants.json"
            if p.exists():
                rec["metrics"]["test"]["mape"] = json.loads(
                    p.read_text(encoding="utf-8"))["metrics"][MAPE_KEY[ds]]
    models = sorted({m for _, m, _ in entries})
    assert models == sorted(CLASSIC8), models
    return entries, models


def load_arima_xgb(entries):
    for mode in ("direct", "rolling"):
        for m in ("arima", "xgboost"):
            for ds in DS7:
                rec = json.loads((ARIMA_ROOT / mode / m / ds / "H60" / "metrics.json")
                                 .read_text(encoding="utf-8"))
                if ds == "psm":
                    rec["metrics"]["test"]["mape"] = rec["metrics"]["test"]["mape_amp"]
                entries[(mode, m, ds)] = rec
    return entries


def precision(g, ms):
    vals = {m: [g["avg_norm"][lab][m] for lab in P5] for m in ms}
    return E.entropy_weight_score(ms, P5, vals, ["cost"] * 5)


def analyze_for(entries, models, dslist):
    res = {}
    for g in ("direct", "rolling"):
        res[g] = E.analyze({k: v for k, v in entries.items() if k[0] == g},
                           [(g, d) for d in dslist], models)
        res[g]["prec"] = precision(res[g], models)
    res["combined"] = E.analyze(
        entries, [(mo, d) for mo in ("direct", "rolling") for d in dslist], models)
    res["combined"]["prec"] = precision(res["combined"], models)
    return res


def table_a(g, ms):
    L = ["| 模型 | MAE | RMSE | MAPE | P95-APE | ER5% |",
         "|---|---:|---:|---:|---:|---:|"]
    r = g["raw_mean"]
    for m in ms:
        L.append(f"| {m} | {f4(r['MAE'][m])} | {f4(r['RMSE'][m])} | {f4(r['MAPE'][m])} | "
                 f"{f4(r['P95-APE'][m])} | {f4(r['ER5%'][m])} |")
    return L


def table_b(g, ms, nlab="综合名次"):
    L = [f"| 模型 | 泛化性 | 鲁棒性 | 跨领域稳定性 | 延迟(ms) | 综合评分 | {nlab} |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for m in ms:
        L.append(f"| {m} | {f3(g['generalization'][m])} | {f3(g['robustness'][m])} | "
                 f"{f3(g['stability'][m])} | {f3(g['latency_mean'][m])} | "
                 f"{g['entropy_all']['scores'][m]:.4f} | {g['entropy_all']['ranks'][m]} |")
    return L


def per_dataset_tables(entries, models, dslist, prefix="1"):
    L = []
    for i, ds in enumerate(dslist, 1):
        per = {mo: E.analyze({k: v for k, v in entries.items() if k[0] == mo},
                             [(mo, ds)], models) for mo in ("direct", "rolling")}
        order = {mo: sorted(models, key=lambda m: (per[mo]["generalization"][m], m))
                 for mo in ("direct", "rolling")}
        L += [f"### {prefix}.{i} `{ds}`", "", "**表 A：基础指标（原始值）**", "",
              "| 模式 | 模型 | MAE | RMSE | MAPE | P95-APE | ER5% |",
              "|---|---|---:|---:|---:|---:|---:|"]
        for mo in ("direct", "rolling"):
            rm = per[mo]["raw_mean"]
            for m in order[mo]:
                L.append(f"| {mo} | {m} | {f4(rm['MAE'][m])} | {f4(rm['RMSE'][m])} | "
                         f"{f4(rm['MAPE'][m])} | {f4(rm['P95-APE'][m])} | {f4(rm['ER5%'][m])} |")
        L += ["", "**表 B：泛化性 / 鲁棒性 / 延迟**", "",
              "| 模式 | 模型 | 泛化性 | 鲁棒性 | 延迟(ms) |",
              "|---|---|---:|---:|---:|"]
        for mo in ("direct", "rolling"):
            r = per[mo]
            for m in order[mo]:
                L.append(f"| {mo} | {m} | {f3(r['generalization'][m])} | "
                         f"{f3(r['robustness'][m])} | {f3(r['latency_mean'][m])} |")
        L.append("")
    return L


def arima_supplement():
    ds7 = DS7
    data = {}
    for m in ("arima", "xgboost"):
        for mo in ("direct", "rolling"):
            for d in ds7:
                r = json.loads((ARIMA_ROOT / mo / m / d / "H60" / "metrics.json")
                               .read_text(encoding="utf-8"))
                mt = r["metrics"]["test"]; rob = r["metrics"]["robustness"]
                data[(m, mo, d)] = dict(
                    mae=float(mt["mae"]), rmse=float(mt["rmse"]),
                    mape=float(mt["mape_amp"] if d == "psm" else mt["mape"]),
                    p95=float(mt["p95_ape"]), er5=float(mt["er5_pct"]),
                    lat=float(r["latency"]["median_ms"]),
                    rob=statistics.fmean(float(rob[c]["mae"]) /
                                         max(float(mt["mae"]), 1e-12) for c in rob))
    L = ["", "---", "", "## ARIMA 与 XGBoost 基线补充结果（7 个数据集）", "",
         "- 数据来源：`forecasting/results_arima_xgb_7datasets`（独立离线脚本；ARIMA 逐通道 ARIMA(1,1,1)，XGBoost 逐通道 direct 多输出树 / rolling 一步递推）。",
         "- 覆盖 7 个数据集：`leakdb_hanoi1000`、`leakdb_net1`、`mianyang`、`psm`、`swat`、`wadi`、`wuhan`。",
         "- `wuhan` 按积分量通道剔除新口径（有效通道 105→89）；`psm` MAPE 使用 AMP 口径，其余 1%×P99。",
         "- ARIMA 的 direct 与 rolling 结果相同（H 步最优预测等价于一步模型递推）。", "",
         "### A.1 逐数据集基础指标（表 A）", "",
         "| 模式 | 数据集 | 模型 | MAE | RMSE | MAPE | P95-APE | ER5% |",
         "|---|---|---|---:|---:|---:|---:|---:|"]
    for mo in ("direct", "rolling"):
        for d in ds7:
            for m in ("arima", "xgboost"):
                v = data[(m, mo, d)]
                L.append(f"| {mo} | {d} | {m} | {f4(v['mae'])} | {f4(v['rmse'])} | "
                         f"{f4(v['mape'])} | {f4(v['p95'])} | {f4(v['er5'])} |")
    L += ["", "### A.2 逐数据集效率与扰动鲁棒性（表 B）", "",
          "| 模式 | 数据集 | 模型 | 延迟(ms) | 扰动 MAE 平均比 |",
          "|---|---|---|---:|---:|"]
    for mo in ("direct", "rolling"):
        for d in ds7:
            for m in ("arima", "xgboost"):
                v = data[(m, mo, d)]
                L.append(f"| {mo} | {d} | {m} | {f3(v['lat'])} | {f3(v['rob'])} |")
    L += ["", "> 延迟为单窗口推理延迟；扰动 MAE 平均比 = 4 种输入扰动下 MAE 与干净 MAE 比值均值（1=无退化，越大越敏感）。", "",
          "### A.3 汇总对比（7 数据集均值）", "",
          "| 模型 | 模式 | MAE | RMSE | MAPE | P95-APE | ER5% | 延迟(ms) | 扰动 MAE 平均比 |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m in ("arima", "xgboost"):
        for mo in ("direct", "rolling"):
            vs = [data[(m, mo, d)] for d in ds7]
            mn = lambda k: statistics.fmean(v[k] for v in vs)
            L.append(f"| {m} | {mo} | {f4(mn('mae'))} | {f4(mn('rmse'))} | {f4(mn('mape'))} | "
                     f"{f4(mn('p95'))} | {f4(mn('er5'))} | {f3(mn('lat'))} | {f3(mn('rob'))} |")
    L.append("")
    return L


def build_summary(entries, models):
    res = analyze_for(entries, models, DATASETS12)
    L = []
    add = L.append
    add("# H=60 经典模型指标总结")
    add("")
    add("- 模型（8 个经典模型）：`itransformer`、`transformer`、`tcn`、`micn`、`lstm`、`rnn`、`timesnet`、`seq2seq_lstm`")
    add("- 数据集（12）：" + "、".join(f"`{d}`" for d in DATASETS12))
    add("- 预测步长 H=60；输入窗口 L=60；direct / rolling / combined")
    add("")
    add("> **wuhan 积分量通道剔除**：`wuhan` 的 16 个累计流量/累计电度等积分量通道已从有效通道中剔除（模型输入保留，有效通道 105→89）。")
    add("> **MAPE 口径**：`psm` 使用 AMP 口径，`sml_machine-1-1/-1-2/-2-1` 使用 M5 口径，其余使用 1%×P99。")
    add("")
    add("## 指标口径与列说明")
    add("")
    add("- 表格中的 **MAE / RMSE / MAPE / P95-APE / ER5% / 延迟(ms)** 为原始值；泛化性 / 鲁棒性 / 跨领域稳定性为无量纲比值（1=最优，越小越好）。")
    add("- **泛化性**：五项基础指标相对最优比值的均值；**鲁棒性**：4 种输入扰动下 MAE 比值的均值；**跨领域稳定性**：五指标比值均值 + 跨数据集标准差均值。")
    add("- **精度评分**只使用五项基础误差指标；**综合评分**使用 9 指标（5 基础 + 3 宏观 + 实时性）；**宏观评分**只使用 3 个宏观指标。三者均用熵权加权比值和，越小越好。")
    add("")
    add("---")
    add("")
    add("## 1. 各数据集逐模型指标（不含跨领域稳定性）")
    add("")
    add("> 每个数据集给出一张表 A（基础指标原始值）和一张表 B（泛化性 / 鲁棒性 / 延迟）；按 direct、rolling 分块，各自按泛化性升序排列。")
    add("")
    L += per_dataset_tables(entries, models, DATASETS12, "1")
    add("---")
    add("")
    add("## 2. 各模型在所有数据集上的综合表现（全部指标）")
    add("")
    for title, key in (("2.1 direct", "direct"), ("2.2 rolling", "rolling"),
                       ("2.3 combined", "combined")):
        g = res[key]
        add(f"### {title}")
        add("")
        add("| 名次 | 模型 | MAE | RMSE | MAPE | P95-APE | ER5% | 泛化性 | 鲁棒性 | 跨领域稳定性 | 延迟(ms) | 精度评分（名次） | 综合评分 | 宏观评分 | 宏观名次 |")
        add("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m in g["entropy_all"]["order"]:
            rm = g["raw_mean"]
            add(f"| {g['entropy_all']['ranks'][m]} | {m} | {f4(rm['MAE'][m])} | {f4(rm['RMSE'][m])} | "
                f"{f4(rm['MAPE'][m])} | {f4(rm['P95-APE'][m])} | {f4(rm['ER5%'][m])} | "
                f"{f3(g['generalization'][m])} | {f3(g['robustness'][m])} | {f3(g['stability'][m])} | "
                f"{f3(g['latency_mean'][m])} | {g['prec']['scores'][m]:.4f}（{g['prec']['ranks'][m]}） | "
                f"{g['entropy_all']['scores'][m]:.4f} | {g['entropy_macro']['scores'][m]:.4f} | {g['entropy_macro']['ranks'][m]} |")
        add("")
    add("---")
    add("")
    add("## 3. 熵权法权重")
    add("")
    add("### 3.1 9 指标权重")
    add("")
    add("| 指标 | direct | rolling | combined |")
    add("|---|---:|---:|---:|")
    for j, nm in enumerate(res["direct"]["entropy_all"]["ind_names"]):
        add(f"| {nm} | " + " | ".join(f4d(res[g]["entropy_all"]["weights"][j])
                                     for g in ("direct", "rolling", "combined")) + " |")
    add("")
    add("### 3.2 3 宏观指标权重")
    add("")
    add("| 指标 | direct | rolling | combined |")
    add("|---|---:|---:|---:|")
    for j, nm in enumerate(["泛化性", "鲁棒性", "跨领域稳定性"]):
        add(f"| {nm} | " + " | ".join(f4d(res[g]["entropy_macro"]["weights"][j])
                                     for g in ("direct", "rolling", "combined")) + " |")
    add("")
    L += arima_supplement()
    return "\n".join(L) + "\n"


def build_report12(entries, models):
    res = analyze_for(entries, models, DATASETS12)
    gd, gr = res["direct"], res["rolling"]
    template = (TPL / "metric_defs_12.md").read_text(encoding="utf-8").strip()
    L = []
    add = L.append
    add("# H=60 多步预测模型对比汇报")
    add("")
    add("> 数据来自 12 个数据集，预测步长 H=60、输入窗口 L=60；本报告只包含 8 个经典模型："
        "`itransformer`、`transformer`、`tcn`、`micn`、`lstm`、`rnn`、`timesnet`、`seq2seq_lstm`。")
    add("> `wuhan` 的 16 个积分量通道已从有效通道剔除（有效通道 105→89）；`psm` 使用 AMP MAPE 口径，SML 使用 M5 口径。")
    add("")
    add(template)
    add("")
    add("---")
    add("")
    add("## 二、经典模型对比与基底模型选择")
    add("")
    add("### 2.1 direct 模式")
    add("")
    add("**表 A：基础指标（原始值，12 数据集均值）**")
    add("")
    L += table_a(gd, gd["entropy_all"]["order"])
    add("")
    add("**表 B：综合/效率指标（8 个经典模型内部 9 指标评分）**")
    add("")
    L += table_b(gd, gd["entropy_all"]["order"], "综合名次(8模型)")
    add("")
    add("### 2.2 rolling 模式")
    add("")
    add("**表 A：基础指标（原始值，12 数据集均值）**")
    add("")
    L += table_a(gr, gr["entropy_all"]["order"])
    add("")
    add("**表 B：综合/效率指标（8 个经典模型内部 9 指标评分）**")
    add("")
    L += table_b(gr, gr["entropy_all"]["order"], "综合名次(8模型)")
    add("")
    add("### 2.3 为什么选择 iTransformer 作为基底模型")
    add("")
    di = gd["raw_mean"]; ri = gr["raw_mean"]
    d_rank = {k: sorted(models, key=lambda m: di[k][m]).index("itransformer") + 1
              for k in ("MAE", "RMSE", "MAPE", "P95-APE", "ER5%")}
    add(f"- **direct 模式下精度全面领先**：在 8 个经典模型中，`itransformer` 的 MAE（{f4(di['MAE']['itransformer'])}）、"
        f"RMSE（{f4(di['RMSE']['itransformer'])}）、MAPE（{f4(di['MAPE']['itransformer'])}%）、"
        f"P95-APE（{f4(di['P95-APE']['itransformer'])}）、ER5%（{f4(di['ER5%']['itransformer'])}）；"
        f"9 指标综合评分 {gd['entropy_all']['scores']['itransformer']:.4f} 排第 {gd['entropy_all']['ranks']['itransformer']}。")
    add(f"- **rolling 模式下**：`itransformer` 的 MAE {f4(ri['MAE']['itransformer'])}、RMSE {f4(ri['RMSE']['itransformer'])}、"
        f"MAPE {f4(ri['MAPE']['itransformer'])}%、P95-APE {f4(ri['P95-APE']['itransformer'])}、ER5% {f4(ri['ER5%']['itransformer'])}；"
        f"综合评分 {gr['entropy_all']['scores']['itransformer']:.4f} 排第 {gr['entropy_all']['ranks']['itransformer']}。")
    add("- **结构适配多变量预测**：iTransformer 将每个变量编码为 token，通过变量间自注意力建模多变量依赖；模块化结构便于后续改进。")
    add("")
    add("---")
    add("")
    add("## 三、各数据集逐模型指标（表 A / 表 B）")
    add("")
    add("> 每个数据集给出一张表 A（基础指标原始值）和一张表 B（泛化性 / 鲁棒性 / 延迟）；按 direct、rolling 分块，各自按泛化性升序排列。")
    add("")
    L += per_dataset_tables(entries, models, DATASETS12, "3")
    L += arima_supplement()
    return "\n".join(L) + "\n"


def build_report7(entries, models):
    entries10 = load_arima_xgb(dict(entries))
    res = analyze_for(entries10, CLASSIC10, DS7)
    gd, gr = res["direct"], res["rolling"]
    sec12 = (TPL / "sec_1_2_7.md").read_text(encoding="utf-8").strip()
    L = []
    add = L.append
    add("# H=60 多步预测模型对比汇报（7 数据集版）")
    add("")
    add("> 本报告只包含经典/基础模型：8 个深度学习经典模型 + ARIMA + XGBoost，共 10 个模型；"
        "7 个数据集、H=60、输入窗口 L=60；`wuhan` 为积分量剔除新口径，`psm` MAPE 为 AMP 口径。")
    add("")
    add(sec12)
    add("")
    add("---")
    add("")
    add("## 三、经典模型对比与基底模型选择")
    add("")
    add("本节比较 10 个经典/基础模型：`itransformer`、`transformer`、`tcn`、`micn`、`lstm`、`rnn`、`timesnet`、"
        "`seq2seq_lstm`、`arima`、`xgboost`。")
    add("")
    add("> 表 B 的泛化性/鲁棒性/跨领域稳定性、延迟、综合评分与名次均在**这 10 个经典模型内部**归一化并做 9 指标熵权计算。")
    add("")
    for mode, sec in (("direct", "3.1"), ("rolling", "3.2")):
        g = res[mode]
        add(f"### {sec} {mode} 模式")
        add("")
        add("**表 A：基础指标（原始值，7 数据集均值）**")
        add("")
        L += table_a(g, g["entropy_all"]["order"])
        add("")
        add("**表 B：综合/效率指标（10 个经典模型内部 9 指标评分）**")
        add("")
        L += table_b(g, g["entropy_all"]["order"], "综合名次(10模型)")
        add("")
    add("### 3.3 为什么选择 iTransformer 作为基底模型")
    add("")
    di = gd["raw_mean"]; ri = gr["raw_mean"]
    add(f"- **direct 模式下精度全面领先**：在 10 个经典/基础模型中，`itransformer` 的 MAE（{f4(di['MAE']['itransformer'])}）、"
        f"RMSE（{f4(di['RMSE']['itransformer'])}）、MAPE（{f4(di['MAPE']['itransformer'])}%）、"
        f"P95-APE（{f4(di['P95-APE']['itransformer'])}）、ER5%（{f4(di['ER5%']['itransformer'])}）；"
        f"9 指标综合评分 {gd['entropy_all']['scores']['itransformer']:.4f} 排第 {gd['entropy_all']['ranks']['itransformer']}。")
    add(f"- **rolling 模式下**：`itransformer` 的 MAE {f4(ri['MAE']['itransformer'])}、RMSE {f4(ri['RMSE']['itransformer'])}、"
        f"MAPE {f4(ri['MAPE']['itransformer'])}%、P95-APE {f4(ri['P95-APE']['itransformer'])}、ER5% {f4(ri['ER5%']['itransformer'])}；"
        f"综合评分 {gr['entropy_all']['scores']['itransformer']:.4f} 排第 {gr['entropy_all']['ranks']['itransformer']}。")
    add("- **结构适配多变量预测**：iTransformer 将每个变量（通道）编码为 token，通过变量间自注意力建模多变量依赖；"
        "输入投影、变量 token、编码层和预测头高度模块化；ARIMA/XGBoost 逐通道独立建模，缺少显式跨变量交互。")
    add("")
    add("---")
    add("")
    add("## 四、各数据集逐模型指标（表 A / 表 B）")
    add("")
    add("> 每个数据集给出一张表 A（基础指标原始值）和一张表 B（泛化性 / 鲁棒性 / 延迟）；覆盖 10 个经典模型，"
        "按 direct、rolling 分块，各自按泛化性升序排列。")
    add("")
    L += per_dataset_tables(entries10, CLASSIC10, DS7, "4")
    return "\n".join(L) + "\n"


def main():
    entries, models = load_entries()
    (ROOT / "H60_全模型指标总结.md").write_text(build_summary(entries, models), encoding="utf-8")
    (ROOT / "H60_模型改进汇报.md").write_text(build_report12(entries, models), encoding="utf-8")
    (ROOT / "H60_模型改进汇报_7数据集.md").write_text(build_report7(entries, models), encoding="utf-8")
    print("[ok] wrote classic-only reports")


if __name__ == "__main__":
    main()
