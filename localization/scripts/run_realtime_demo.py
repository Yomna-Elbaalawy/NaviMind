"""Replay one recorded session through the real-time engine, row by row.

    python scripts/run_realtime_demo.py --run runs/final --csv data/raw/<session>.csv
"""

import argparse

import _common  # noqa: F401
import numpy as np
import pandas as pd

from navimind_localization.inference import RealtimeLocalizer

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--csv", required=True)
ap.add_argument("--limit", type=int, default=500)
a = ap.parse_args()
eng = RealtimeLocalizer.load(a.run)
rows = pd.read_csv(a.csv).head(a.limit)
errs = []
for r in rows.to_dict("records"):
    est = eng.push(r)
    if est is not None and not pd.isna(r.get("y")):
        errs.append(abs(est["y"] - r["y"]))
print(f"{len(rows)} rows replayed; last estimate {est}")
if errs:
    print(f"mean |y error| over the replay: {np.mean(errs):.2f} m (row by row, includes the filter warm-up)")
