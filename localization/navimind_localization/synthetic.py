"""
SYNTHETIC data for tests and smoke runs only.

Nothing here is real measurement data and no result computed on it says
anything about the thesis results. Beacon positions, signal model and noise
levels are made up so that the pipeline has something with the right shape
(the 26-column schema of thesis Table 3.4) to run on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .data import BeaconMap

SYNTHETIC_BEACON_Y = {1: 10.0, 2: 46.5, 3: 83.0, 4: 10.0, 5: 46.5, 6: 83.0}  # made up
SYNTHETIC_BEACON_FLOOR = {1: 3, 2: 3, 3: 3, 4: 4, 5: 4, 6: 4}


def synthetic_beacon_map(with_positions=False) -> BeaconMap:
    return BeaconMap({f"SYNTHETIC-BEACON-{i}": i for i in range(1, 7)}, dict(SYNTHETIC_BEACON_FLOOR),
                     dict(SYNTHETIC_BEACON_Y) if with_positions else {})


def make_sessions(collectors=("synthA", "synthB", "synthC"), floors=C.FLOORS, spacing_m=1.8,
                  obs_per_window=(6, 14), seed=0, labelled=True, unknown_beacon_rate=0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    t0 = pd.Timestamp("2026-01-01T00:00:00Z")
    fp = 0
    for ci, who in enumerate(collectors):
        for floor in floors:
            session = f"synthetic_{who}_floor{floor}"
            t = t0 + pd.Timedelta(hours=ci * 10 + floor)
            for y in np.arange(1.0, C.CORRIDOR_LENGTH_M - 1.0, spacing_m):
                fp += 1
                x = rng.uniform(0.5, 2.5)
                n = rng.integers(*obs_per_window)
                for k in range(n):
                    b = int(rng.integers(1, 7))
                    d = np.hypot(y - SYNTHETIC_BEACON_Y[b], 2.0)
                    other_floor = SYNTHETIC_BEACON_FLOOR[b] != floor
                    rssi = -59 - 20 * np.log10(max(d, 0.5)) - (15 if other_floor else 0) + rng.normal(0, 4)
                    uid = f"SYNTHETIC-BEACON-{b}"
                    if rng.random() < unknown_beacon_rate:
                        uid = f"SYNTHETIC-UNKNOWN-{int(rng.integers(1, 3))}"
                    t = t + pd.Timedelta(milliseconds=int(rng.integers(80, 250)))
                    imu = rng.normal(0, 1, 15)
                    if rng.random() < 0.01:
                        imu[rng.integers(0, 15)] = np.nan  # some missing IMU values
                    rows.append([fp, session, x if labelled else np.nan, y if labelled else np.nan,
                                 floor if labelled else np.nan, 0, uid, round(float(rssi)),
                                 t.isoformat(), *imu, np.nan, np.nan])
    return pd.DataFrame(rows, columns=C.RAW_COLUMNS)
