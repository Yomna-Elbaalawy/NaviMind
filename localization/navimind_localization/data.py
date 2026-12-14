"""
Loading and cleaning (thesis 3.6.1 and 3.7.1).

Order of operations used here: the split groups are assigned at row level first
(by session + fingerprint, 3.6.3), so that every statistic in cleaning and
feature engineering can be fitted on the training rows only, as 3.7 requires.
Because a whole group always goes to one split, this gives the same split as
splitting the sequences afterwards.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


@dataclass
class BeaconMap:
    """beaconUid -> compact id (1..6) and installation floor (3.6.1)."""

    uid_to_id: dict
    id_to_floor: dict
    id_to_y: dict = field(default_factory=dict)  # optional, for geometric priors

    @classmethod
    def from_json(cls, path) -> "BeaconMap":
        spec = json.loads(Path(path).read_text())
        uid_to_id, id_to_floor, id_to_y = {}, {}, {}
        for b in spec["beacons"]:
            uid_to_id[b["uid"]] = int(b["id"])
            id_to_floor[int(b["id"])] = int(b["floor"])
            if b.get("y") is not None:
                id_to_y[int(b["id"])] = float(b["y"])
        return cls(uid_to_id, id_to_floor, id_to_y)

    def to_json(self) -> dict:
        return {"beacons": [
            {"uid": uid, "id": i, "floor": self.id_to_floor[i], "y": self.id_to_y.get(i)}
            for uid, i in sorted(self.uid_to_id.items(), key=lambda kv: kv[1])]}


def load_sessions(paths, session_ids=None) -> pd.DataFrame:
    """Read the labelled session CSVs (26 columns each) into one frame."""
    frames = []
    for i, p in enumerate(paths):
        df = pd.read_csv(p)
        missing = [c for c in C.RAW_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"{p}: missing columns {missing}")
        if session_ids is not None:
            df["sessionId"] = session_ids[i]
        frames.append(df[C.RAW_COLUMNS])
    return pd.concat(frames, ignore_index=True)


def check_against_thesis(df: pd.DataFrame) -> list[str]:
    """Differences between a loaded dataset and Table 3.4 (empty list = matches)."""
    issues = []
    counts = df["sessionId"].value_counts().to_dict()
    for s, n in C.EXPECTED_SESSIONS.items():
        if counts.get(s) != n:
            issues.append(f"session {s}: {counts.get(s, 0)} rows, thesis says {n}")
    if len(df) != sum(C.EXPECTED_SESSIONS.values()):
        issues.append(f"{len(df)} rows in total, thesis says {sum(C.EXPECTED_SESSIONS.values())}")
    return issues


def assign_splits(df: pd.DataFrame, fractions=(0.70, 0.15, 0.15), seed=42) -> pd.Series:
    """Group split by (session, fingerprint) (3.6.3). Returns 'train'/'val'/'test' per row.

    The fractions are applied to groups. Groups are shuffled with a fixed seed.
    """
    keys = df[C.SPLIT_GROUP_KEYS].astype(str).agg("|".join, axis=1)
    groups = np.array(sorted(keys.unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n = len(groups)
    n_train = int(round(fractions[0] * n))
    n_val = int(round(fractions[1] * n))
    label = {g: "train" for g in groups[:n_train]}
    label.update({g: "val" for g in groups[n_train:n_train + n_val]})
    label.update({g: "test" for g in groups[n_train + n_val:]})
    return keys.map(label).rename("split")


@dataclass
class CleaningStats:
    imu_medians: dict

    def to_json(self) -> dict:
        return {"imu_medians": self.imu_medians}


def clean(df: pd.DataFrame, beacons: BeaconMap, train_mask=None, stats: CleaningStats | None = None,
          labelled: bool = True):
    """Thesis 3.7.1 steps 1-6. Returns (clean_df, stats).

    ``train_mask`` selects the rows whose IMU medians are used for imputation
    (ignored when ``stats`` is given, e.g. at inference time).
    """
    df = df.copy()
    # 1. drop pressure / relative altitude
    df = df.drop(columns=[c for c in C.DROPPED_COLUMNS if c in df.columns])
    # 2. beacon id mapping; unknown beacons are removed from labelled data
    df["beaconId"] = df["beaconUid"].map(beacons.uid_to_id)
    if labelled:
        keep = df["beaconId"].notna()
        df = df[keep]
        if train_mask is not None:
            train_mask = np.asarray(train_mask)[keep.to_numpy()]
    else:
        # unlabelled path: unknown beacons get new ids (3.6.2)
        unknown = sorted(set(df.loc[df["beaconId"].isna(), "beaconUid"]))
        extra = {u: C.N_BEACONS + 1 + i for i, u in enumerate(unknown)}
        df["beaconId"] = df["beaconId"].fillna(df["beaconUid"].map(extra))
    df["beaconId"] = df["beaconId"].astype(int)
    # 3. timestamps, invalid rows dropped, sorted
    df["capturedAt"] = pd.to_datetime(df["capturedAt"], errors="coerce", utc=True, format="mixed")
    valid = df["capturedAt"].notna().to_numpy()
    df = df[valid]
    if train_mask is not None:
        train_mask = np.asarray(train_mask)[valid]
    order = np.lexsort([df["capturedAt"].to_numpy(), df["windowIndex"].to_numpy(),
                        df["fingerprintId"].astype(str).to_numpy(), df["sessionId"].astype(str).to_numpy()])
    df = df.iloc[order].reset_index(drop=True)
    if train_mask is not None:
        train_mask = np.asarray(train_mask)[order]
    # 4. relative time inside each recording window
    first = df.groupby(C.RECORDING_WINDOW_KEYS)["capturedAt"].transform("min")
    df["rel_time"] = (df["capturedAt"] - first).dt.total_seconds()
    # 5. IMU imputation: ffill + bfill per window, then training-set median
    if stats is None:
        src = df if train_mask is None else df[train_mask]
        stats = CleaningStats({c: float(src[c].median()) for c in C.IMU_COLUMNS})
    g = df.groupby(C.RECORDING_WINDOW_KEYS)
    for c in C.IMU_COLUMNS:
        df[c] = g[c].transform(lambda s: s.ffill().bfill())
        df[c] = df[c].fillna(stats.imu_medians[c])
    # 6. floor label 3/4 -> 0/1
    if labelled:
        df["floor_class"] = (df["floorLevel"].astype(int) == C.FLOORS[1]).astype(int)
    return df, stats, (None if train_mask is None else np.asarray(train_mask))
