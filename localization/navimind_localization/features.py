"""
Feature engineering (thesis 3.7.2, Table 3.5).

All statistics (per-beacon RSSI medians) are fitted on training rows only.
Where Table 3.5 names a feature without defining it, the definition used here
is written next to it and listed in docs/SPEC_TRACEABILITY.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C

BASE_FEATURES = ["beaconId", "rssi", "rel_time"] + C.IMU_COLUMNS  # 18 (3.7.2)
SIGNAL_FEATURES = ["rssi_norm", "rssi_inv", "rssi_distance", "rssi_diff", "rssi_floor_diff"]
WINDOW_FEATURES = ["window_rssi_mean", "window_rssi_std", "window_beacon_count",
                   "window_unique_beacons", "window_progress"]
COMPARATIVE_FEATURES = ["beacon_signal_rank", "diff_to_strongest", "diff_to_second",
                        "dominant_beacon_id", "min_beacon_distance", "beacon_weight"]
TOPOLOGY_FEATURES = ["beacon_floor_match"]
MOTION_FEATURES = ["accel_magnitude", "yaw_rate"]
GEOMETRIC_FEATURES = ["beacon_y", "rssi_weighted_beacon_y", "strongest_beacon_y"]

FINAL_FEATURES = (BASE_FEATURES + SIGNAL_FEATURES + WINDOW_FEATURES + COMPARATIVE_FEATURES
                  + TOPOLOGY_FEATURES + MOTION_FEATURES)  # 37, +3 geometric = 40

# The 29 features of the intermediate sequence models (3.4.3), as listed in the
# team's experiment log ("Using features: [...]").
STAGE3_FEATURES = (["beaconId", "rssi", "rel_time"] + C.IMU_COLUMNS
                   + ["rssi_norm", "rssi_inv", "beacon_floor_match", "window_progress",
                      "rssi_distance", "rssi_diff", "beacon_signal_rank", "window_rssi_mean",
                      "window_rssi_std", "min_beacon_distance", "beacon_weight"])


def rssi_norm(rssi):
    return (np.asarray(rssi, float) + C.RSSI_NORM_OFFSET) / C.RSSI_NORM_SCALE


def log_distance(rssi):
    d = 10 ** ((C.TX_POWER_DBM - np.asarray(rssi, float)) / (10 * C.PATH_LOSS_EXPONENT))
    return np.minimum(d, C.MAX_DISTANCE_M)


@dataclass
class FeatureStats:
    beacon_median: dict  # beacon id -> median RSSI (training rows)
    beacon_floor_median: dict  # beacon id -> median RSSI on its own floor (training rows)
    global_median: float

    def to_json(self) -> dict:
        return {"beacon_median": {str(k): v for k, v in self.beacon_median.items()},
                "beacon_floor_median": {str(k): v for k, v in self.beacon_floor_median.items()},
                "global_median": self.global_median}

    @classmethod
    def from_json(cls, d) -> "FeatureStats":
        return cls({int(k): v for k, v in d["beacon_median"].items()},
                   {int(k): v for k, v in d["beacon_floor_median"].items()}, d["global_median"])


def fit_feature_stats(train_rows: pd.DataFrame, beacon_floor: dict) -> FeatureStats:
    med = train_rows.groupby("beaconId")["rssi"].median().to_dict()
    own = train_rows[train_rows["beaconId"].map(beacon_floor) == train_rows["floorLevel"]]
    floor_med = own.groupby("beaconId")["rssi"].median().to_dict()
    return FeatureStats({int(k): float(v) for k, v in med.items()},
                        {int(k): float(v) for k, v in floor_med.items()},
                        float(train_rows["rssi"].median()))


def _comparative(window: pd.DataFrame, beacon_floor: dict, beacon_y: dict):
    """Per-row features relative to the 'current fingerprint': the latest RSSI
    of every beacon heard so far in the recording window (causal)."""
    ids = window["beaconId"].to_numpy()
    rssi = window["rssi"].to_numpy(float)
    n = len(ids)
    out = {k: np.zeros(n) for k in COMPARATIVE_FEATURES + ["beacon_floor_match",
                                                          "rssi_weighted_beacon_y", "strongest_beacon_y"]}
    latest = {}
    for i in range(n):
        latest[ids[i]] = rssi[i]
        bids = np.array(list(latest.keys()))
        vals = np.array(list(latest.values()))
        order = np.argsort(-vals)
        strongest, second = vals[order[0]], vals[order[1]] if len(vals) > 1 else vals[order[0]]
        dominant = bids[order[0]]
        out["beacon_signal_rank"][i] = 1 + int(np.sum(vals > rssi[i]))
        out["diff_to_strongest"][i] = rssi[i] - strongest
        out["diff_to_second"][i] = rssi[i] - second
        out["dominant_beacon_id"][i] = dominant
        dists = log_distance(vals)
        out["min_beacon_distance"][i] = dists.min()
        # Floor estimate without the label: the floor of the dominant beacon.
        out["beacon_floor_match"][i] = float(beacon_floor.get(ids[i]) == beacon_floor.get(dominant))
        if beacon_y:
            ys = np.array([beacon_y.get(b, np.nan) for b in bids])
            w = rssi_norm(vals).clip(min=1e-3)
            ok = ~np.isnan(ys)
            out["rssi_weighted_beacon_y"][i] = float((ys[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() else 0.0
            out["strongest_beacon_y"][i] = beacon_y.get(dominant, 0.0)
    out["beacon_weight"] = 1.0 / (1.0 + log_distance(rssi))  # proximity weight
    return out


def engineer(df: pd.DataFrame, stats: FeatureStats, beacon_floor: dict, beacon_y: dict | None = None):
    """Adds every Table 3.5 feature to a cleaned frame. Returns (frame, feature_names)."""
    df = df.copy()
    beacon_y = beacon_y or {}
    r = df["rssi"].to_numpy(float)
    df["rssi_norm"] = rssi_norm(r)
    df["rssi_inv"] = 1.0 / np.maximum(np.abs(r), 1.0)
    df["rssi_distance"] = log_distance(r)
    med = df["beaconId"].map(stats.beacon_median).fillna(stats.global_median).to_numpy()
    fmed = df["beaconId"].map(stats.beacon_floor_median).fillna(stats.global_median).to_numpy()
    df["rssi_diff"] = r - med
    df["rssi_floor_diff"] = r - fmed

    g = df.groupby(C.RECORDING_WINDOW_KEYS, sort=False)
    df["window_rssi_mean"] = g["rssi"].transform("mean")
    df["window_rssi_std"] = g["rssi"].transform("std").fillna(0.0)
    df["window_beacon_count"] = g["rssi"].transform("size")
    df["window_unique_beacons"] = g["beaconId"].transform("nunique")
    pos = g.cumcount()
    df["window_progress"] = pos / (df["window_beacon_count"] - 1).clip(lower=1)

    comp = {k: np.zeros(len(df)) for k in COMPARATIVE_FEATURES + ["beacon_floor_match",
                                                                 "rssi_weighted_beacon_y", "strongest_beacon_y"]}
    for _, idx in g.indices.items():
        res = _comparative(df.iloc[idx], beacon_floor, beacon_y)
        for k, v in res.items():
            comp[k][idx] = v
    for k, v in comp.items():
        df[k] = v

    df["accel_magnitude"] = np.sqrt(df["accelX"] ** 2 + df["accelY"] ** 2 + df["accelZ"] ** 2)
    df["yaw_rate"] = df["gyroZ"].abs()

    names = list(FINAL_FEATURES)
    if beacon_y:
        df["beacon_y"] = df["beaconId"].map(beacon_y).fillna(0.0)
        names += GEOMETRIC_FEATURES
    return df, names
