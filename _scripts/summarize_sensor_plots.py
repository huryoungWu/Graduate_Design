# -*- coding: utf-8 -*-
"""Summarize per-sensor daily plot counts."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "sensor_daily_plots"


def main():
    rows = []
    for d in sorted(OUT.iterdir()):
        if not d.is_dir():
            continue
        csv = d / "day_summary.csv"
        nimg = len(list(d.glob("*/*.png")))
        if csv.exists():
            s = pd.read_csv(csv)
            rows.append({"dataset": d.name, "days": len(s),
                         "sensors": int(s.sensors.max()) if len(s) else 0,
                         "images": nimg,
                         "anomaly_days": int((s.anomaly_points > 0).sum())})
        else:
            rows.append({"dataset": d.name, "days": 0, "sensors": 0,
                         "images": nimg, "anomaly_days": 0})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "SUMMARY.csv", index=False, encoding="utf-8-sig")
    print(out.to_string(index=False))
    print("total images", out.images.sum())


if __name__ == "__main__":
    main()
