import numpy as np
import pandas as pd
import pytest

from navimind_localization import config as C
from navimind_localization.data import assign_splits, check_against_thesis, clean


def test_schema_has_26_columns(raw):
    assert len(C.RAW_COLUMNS) == 26
    assert list(raw.columns[:26]) == C.RAW_COLUMNS or set(C.RAW_COLUMNS) <= set(raw.columns)


def test_thesis_counts_add_up():
    assert sum(C.EXPECTED_SESSIONS.values()) == 107_216  # Table 3.4
    assert len(C.EXPECTED_SESSIONS) == 6


def test_synthetic_data_is_flagged_as_not_matching_thesis(raw):
    assert check_against_thesis(raw)  # synthetic data must never pass as the real dataset


def test_splits_are_group_disjoint(raw):
    split = assign_splits(raw).to_numpy()
    keys = raw[C.SPLIT_GROUP_KEYS].astype(str).agg("|".join, axis=1).to_numpy()
    for a in ("train", "val", "test"):
        for b in ("train", "val", "test"):
            if a < b:
                assert not set(keys[split == a]) & set(keys[split == b])
    frac = pd.Series(split).value_counts(normalize=True)
    assert frac["train"] == pytest.approx(0.70, abs=0.05)


def test_clean_drops_pressure_maps_ids_and_floor(raw, beacons):
    df = raw.copy()
    df.loc[df.index[:5], "beaconUid"] = "UNKNOWN"
    out, stats, _ = clean(df, beacons)
    assert "pressure" not in out and "relativeAltitude" not in out
    assert set(out["beaconId"]) <= set(range(1, C.N_BEACONS + 1))
    assert len(out) == len(df) - 5
    assert set(out["floor_class"]) <= {0, 1}
    assert (out.loc[out.floorLevel == C.FLOORS[1], "floor_class"] == 1).all()
    assert (out["rel_time"] >= 0).all()


def test_imu_median_comes_from_training_rows_only(raw, beacons):
    df = raw.copy()
    split = assign_splits(df).to_numpy()
    df.loc[split != "train", "gyroX"] = 1e6  # poison non-training rows
    _, stats, _ = clean(df, beacons, train_mask=split == "train")
    assert abs(stats.imu_medians["gyroX"]) < 1e3


def test_imu_gaps_filled_within_window(raw, beacons):
    df = raw.copy()
    df.loc[df.index[1:4], "accelX"] = np.nan
    out, _, _ = clean(df, beacons)
    assert out["accelX"].notna().all()


def test_unlabelled_unknown_beacons_get_new_ids(raw, beacons):
    df = raw.head(50).copy()
    df.loc[df.index[:3], "beaconUid"] = "NEW-BEACON"
    out, _, _ = clean(df, beacons, labelled=False)
    assert (out["beaconId"] > C.N_BEACONS).sum() == 3
