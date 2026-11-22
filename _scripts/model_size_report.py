# -*- coding: utf-8 -*-
"""Model size / parameter-count section for ALL_DATASETS_ALL_MODELS.md.

Covers every model name that appears in the master CSV.  Parameter counts
are computed from the exact architectures used by the benchmark scripts
(window L=60, horizon 1, float32).

The section is appended by ``regen_all_datasets.py``.
"""
from __future__ import annotations

import gc
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.forecasting.itransformer import ITransformer  # noqa: E402
from models.forecasting.lstm import LSTMForecaster  # noqa: E402
from models.forecasting.micn import MICNForecaster  # noqa: E402
from models.forecasting.moderntcn import ModernTCNForecaster  # noqa: E402
from models.forecasting.tcn import TCNForecaster  # noqa: E402
from models.forecasting.transformer import TimeSeriesTransformer  # noqa: E402
from models.reconstruction.ae import AutoEncoder  # noqa: E402
from models.reconstruction.anomaly_transformer import (  # noqa: E402
    AnomalyTransformer,
)
from models.reconstruction.dcdetector import DCdetector  # noqa: E402
from models.reconstruction.lstm_vae import LSTMVAE  # noqa: E402
from models.reconstruction.sbt import SBT  # noqa: E402
from models.reconstruction.usad import UsadModel  # noqa: E402
from models.reconstruction.vae import VAE  # noqa: E402
from repro_anomaly_transformer.backbone_compare import (  # noqa: E402
    SETCNForecaster,
)

L = 60
C_REF = 45          # SWaT channel count
C_ONE = 1           # Telemanom single channel
C_MIN, C_MAX = 25, 98

# sklearn PCA(n_components=32, whiten=True) fitted on 64-d latent features.
PCA_FLOATS = 32 * 64 + 64 + 32 * 3 + 1      # 2,209 stored values
PCA_BYTES = PCA_FLOATS * 4                  # 8,836 bytes

# COPOD fitted-state reference sizes (SWaT).
COPOD_RAW_N, COPOD_RAW_D = 495_000, 45
COPOD_LAT_N, COPOD_LAT_D = 200_000, 64
COPOD_WHT_N, COPOD_WHT_D = 200_000, 32


def _builders():
    return {
        "TCN": lambda c: TCNForecaster(c, L, 1),
        "ModernTCN": lambda c: ModernTCNForecaster(c, L, 1),
        "MICN": lambda c: MICNForecaster(c, L, 1),
        "SE-TCN": lambda c: SETCNForecaster(c, L, 1),
        "LSTM": lambda c: LSTMForecaster(c, L, 1),
        "Transformer": lambda c: TimeSeriesTransformer(c, L, 1),
        "iTransformer": lambda c: ITransformer(c, L, 1),
        "AE": lambda c: AutoEncoder(L, c),
        "VAE": lambda c: VAE(L, c),
        "USAD": lambda c: UsadModel(L, c),
        "LSTMVAE": lambda c: LSTMVAE(c, L),
        "AnomalyTransformer": lambda c: AnomalyTransformer(c, L),
        "DCdetector": lambda c: DCdetector(c, L),
        "SBT": lambda c: SBT(c, L),
    }


def _count(build, c):
    model = build(c)
    n = sum(p.numel() for p in model.parameters())
    del model
    gc.collect()
    return n


def _p(n):
    return f"{n:,}"


def _size(nbytes):
    if nbytes >= 1_000_000:
        return f"{nbytes / 1_000_000:.3f} MB"
    return f"{nbytes / 1_000:.1f} KB"


def _total(params, pca=False):
    return params * 4 + (PCA_BYTES if pca else 0)


def build_lines():
    builders = _builders()
    p45 = {k: _count(b, C_REF) for k, b in builders.items()}
    p1 = {k: _count(b, C_ONE) for k, b in builders.items()}
    pmin = {k: _count(b, C_MIN) for k, b in builders.items()}
    pmax = {k: _count(b, C_MAX) for k, b in builders.items()}

    lines = [
        "## Model size and parameter counts", "",
        "Every model string in the per-dataset tables maps to one of the "
        "rows below; names that differ only in spacing or in fusion weights "
        "share the same architecture.", "",
        "- Reference configuration: window `L=60`, horizon 1, float32 weights "
        "(the setting used by `forecast_recon_benchmark.py`, "
        "`backbone_compare.py`, `four_branch_scores.py` and "
        "`classic_recon_benchmark.py`).",
        "- Deep detectors are rebuilt per dataset from its channel count `C`; "
        "the tables use SWaT (`C=45`) and one Telemanom channel (`C=1`) as "
        "references. The 10 clean multivariate datasets span `C=25-98`; "
        "composite sizes for another dataset follow by substituting its `C` "
        "in the base-network rows and adding the same branches.",
        "- `params` counts trainable tensors only. `FP32 size` is "
        "`params x 4 B`, plus 8.8 KB for the PCA whitening projection when "
        "used; BatchNorm buffers add <3 KB and optimizer state is excluded. "
        "The benchmark scripts do not persist checkpoints, so sizes are "
        "computed from the exact architectures; saved SWaT artifacts such as "
        "`runs/ae_swat/model.pt` and `runs/micn_swat/model.pt` match the "
        "parameter counts (file sizes add a few KB of ZIP metadata). "
        "`runs/usad_swat/model.pt` is the official `seq_len=12` recipe "
        "(597,765 params), not the `L=60` benchmark model.",
        "- `MB-*` weight variants (`-equal`, `-globalW[...]`, `-valW[...]`) "
        "share identical networks; only 3-5 fusion coefficients differ. "
        "`DFA-policy-*` uses the same network as `DFA-*` and only selects "
        "the fusion rule on validation.",
        "- COPOD has 0 trainable parameters but a non-trivial fitted state; "
        "see the last table.",
        "",
        "### Base networks", "",
        "| base network | params @ C=45 (SWaT) | params @ C=1 (Telemanom) | "
        "params range (C=25-98) | FP32 size @ C=45 |",
        "|---|---:|---:|---:|---:|",
    ]
    base_rows = [
        ("TCN", "TCN"),
        ("SE-TCN", "SE-TCN"),
        ("ModernTCN", "ModernTCN"),
        ("MICN", "MICN"),
        ("LSTM", "LSTM"),
        ("Transformer", "Transformer"),
        ("iTransformer", "iTransformer"),
        ("AE", "AE"),
        ("VAE", "VAE"),
        ("USAD", "USAD"),
        ("LSTMVAE", "LSTMVAE"),
        ("AnomalyTransformer", "AnomalyTransformer"),
        ("DCdetector", "DCdetector"),
        ("SBT", "SBT"),
    ]
    for label, key in base_rows:
        lines.append(
            f"| {label} | {_p(p45[key])} | {_p(p1[key])} | "
            f"{_p(pmin[key])}-{_p(pmax[key])} | {_size(_total(p45[key]))} |")
    lines.append(
        f"| PCA whitening (32-d) | {_p(PCA_FLOATS)} | {_p(PCA_FLOATS)} | "
        f"{_p(PCA_FLOATS)} | {_size(PCA_BYTES)} |")
    lines.append(
        "| COPOD (non-parametric) | 0 | 0 | 0 | 0 weights; see fitted state |")

    lines += [
        "", "### COPOD(raw) + COPOD(<backbone>-latent) two-branch models", "",
        "The document contains 8 architectures of this form (16 name "
        "strings: the `SMAP_MSL_TCN_VARIANTS_NAMED` source adds spaces "
        "around `+`, the `TCN_VARIANTS_BASELINE` source does not).", "",
        "| model | backbone | params @ C=45 | FP32 size @ C=45 |",
        "|---|---|---:|---:|",
    ]
    for bb in ["TCN", "MICN", "ModernTCN", "SE-TCN"]:
        lines.append(
            f"| `COPOD(raw)+COPOD({bb}-latentRaw)[meanZ]` | {bb} | "
            f"{_p(p45[bb])} | {_size(_total(p45[bb]))} |")
        lines.append(
            f"| `COPOD(raw)+COPOD({bb}-latentWhiten)[maxZ]` | {bb} + PCA | "
            f"{_p(p45[bb])} | {_size(_total(p45[bb], pca=True))} |")

    lines += [
        "", "### OLD-DFA models", "",
        "| model | composition | params @ C=45 | FP32 size @ C=45 |",
        "|---|---|---:|---:|",
        "| `OLD-DFA-rawCOPOD` | raw COPOD only | 0 | 0 weights |",
        f"| `OLD-DFA-TCNraw[meanZ]` | TCN | {_p(p45['TCN'])} | "
        f"{_size(_total(p45['TCN']))} |",
        f"| `OLD-DFA-TCNwhiten[maxZ]` | TCN + PCA | {_p(p45['TCN'])} | "
        f"{_size(_total(p45['TCN'], pca=True))} |",
    ]

    lines += [
        "", "### DFA / DFA-policy models", "",
        "The selected fusion rule is `r+e+w` on most clean datasets, `r+w` on "
        "SWaT, `r+e` on WADI and `r` on SMAP; the backbone is trained in "
        "every run. If `r` is selected, only the raw COPOD branch is needed "
        "at inference.", "",
        "| model | composition | params @ C=45 | FP32 size @ C=45 |",
        "|---|---|---:|---:|",
    ]
    for bb in ["TCN", "ModernTCN", "MICN", "SE-TCN"]:
        lines.append(
            f"| `DFA-{bb}`, `DFA-policy-{bb}` | {bb} + raw/whiten latent "
            f"COPOD + forecast error (+PCA) | {_p(p45[bb])} | "
            f"{_size(_total(p45[bb], pca=True))} |")

    lines += [
        "", "### MB four-branch / five-branch fusions", "",
        "All `MB-3B-*`, `MB-4B-*` and `MB-5B-*` weight variants within a row "
        "share the same networks. The shared TCN is counted once.", "",
        "| model family | branches | params @ C=45 | FP32 size @ C=45 |",
        "|---|---|---:|---:|",
    ]
    mb_rows = [
        ("`MB-BASE-raw`", "raw + tcn_raw", ["TCN"], False),
        ("`MB-BASE-whiten`", "raw + tcn_whiten", ["TCN"], True),
        ("`MB-3B-err-{equal,globalW,valW}`",
         "raw + tcn_whiten + tcn_err", ["TCN"], True),
        ("`MB-3B-err-raw-{equal,globalW,valW}`",
         "raw + tcn_raw + tcn_err", ["TCN"], False),
        ("`MB-3B-ae-{equal,globalW,valW}`", "raw + tcn_whiten + ae_err",
         ["TCN", "AE"], True),
        ("`MB-3B-usad-{equal,globalW,valW}`", "raw + tcn_whiten + usad_err",
         ["TCN", "USAD"], True),
        ("`MB-4B-ae-{equal,globalW,valW}`",
         "raw + tcn_whiten + tcn_err + ae_err", ["TCN", "AE"], True),
        ("`MB-4B-usad-{equal,globalW,valW}`",
         "raw + tcn_whiten + tcn_err + usad_err", ["TCN", "USAD"], True),
        ("`MB-4B-usad-raw-{equal,globalW,valW}`",
         "raw + tcn_raw + tcn_err + usad_err", ["TCN", "USAD"], False),
        ("`MB-5B-{equal,globalW,valW}`",
         "raw + tcn_whiten + tcn_err + ae_err + usad_err",
         ["TCN", "AE", "USAD"], True),
        ("`MB-cascade`", "raw + tcn_err + usad_err",
         ["TCN", "USAD"], False),
    ]
    for label, branches, keys, pca in mb_rows:
        n = sum(p45[k] for k in keys)
        lines.append(
            f"| {label} | {branches} | {_p(n)} | "
            f"{_size(_total(n, pca=pca))} |")

    def copod_row(label, n, d):
        x_bytes = n * d * 4
        aux = n * 16
        inter = 4 * n * d * 8
        return (f"| {label} | {_p(n)} x {d} | {_size(x_bytes)} | "
                f"{_size(x_bytes + aux)} | {_size(x_bytes + aux + inter)} |")

    lines += [
        "", "### COPOD fitted state (0 trainable parameters)", "",
        "COPOD stores its ECDF reference sample (`X_train`) and the training "
        "scores; pyod additionally leaves four `n x d` float64 scoring "
        "matrices (`U_l`, `U_r`, `U_skew`, `O`) attached to the fitted "
        "object. Sizes below are for SWaT; the raw branch uses the full "
        "training set, the latent branches are capped at `FIT_N=200,000`.", "",
        "| branch | reference sample | X_train (float32) | "
        "+ scores/labels | fitted object incl. pyod buffers |",
        "|---|---:|---:|---:|---:|",
        copod_row("raw (full train)", COPOD_RAW_N, COPOD_RAW_D),
        copod_row("latentRaw (64-d)", COPOD_LAT_N, COPOD_LAT_D),
        copod_row("latentWhiten (32-d)", COPOD_WHT_N, COPOD_WHT_D),
        "",
        "### Observations", "",
        "- The deep backbones span three orders of magnitude: ModernTCN is "
        "lightest (6.3k params / 25 KB on SWaT), USAD is heaviest (25.8M "
        "params / 103 MB). USAD's `z_size = L x 100 = 6000` makes it 8.4x "
        "AE/VAE and 463x TCN.",
        "- TCN-backed COPOD fusions (DFA-TCN, MB-3B-err, OLD-DFA-TCN*) stay "
        "below 0.24 MB of weights. Their storage is dominated by the COPOD "
        "state: the raw branch keeps the full training sample (89.1 MB on "
        "SWaT), latent branches keep up to 200k x 64/32 features "
        "(51.2 / 25.6 MB).",
        "- A full DFA run fits raw + latentRaw + latentWhiten COPOD at once: "
        "~1.53 GB on SWaT including pyod buffers (809.8 + 464.0 + 233.6 MB), "
        "which is why the benchmarks are run one dataset per process.",
        "- MB fusions that include AE or USAD inherit that branch's cost: "
        "MB-5B is the largest composition (28.96M params / 115.8 MB), while "
        "MB-3B/4B-usad are ~103.6 MB dominated by USAD.",
        "- At single-channel Telemanom scale (C=1) the ranking changes: USAD "
        "drops to 283k params, and Transformer (405.8k) and AE (358.0k) "
        "become the largest; do not read the event-channel results as a "
        "cross-dataset size ranking.",
    ]
    return lines


def main():
    print("\n".join(build_lines()))


if __name__ == "__main__":
    main()
