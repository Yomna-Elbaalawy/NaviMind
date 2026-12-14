import json

import numpy as np

from navimind_localization import config as C
from navimind_localization.features import FINAL_FEATURES, STAGE3_FEATURES, log_distance, rssi_norm
from navimind_localization.sequences import Normalizer, build_sequences


def test_feature_definitions():
    assert rssi_norm(-100) == 0.0 and rssi_norm(-40) == 1.0  # (rssi + 100) / 60
    assert log_distance(C.TX_POWER_DBM) == 1.0  # 1 m at the TX power
    assert log_distance(-200) == C.MAX_DISTANCE_M  # clipped
    assert len(STAGE3_FEATURES) == 29
    assert FINAL_FEATURES[0] == "beaconId"


def test_sequence_shapes_and_filters(prepared):
    s = prepared.raw["train"]
    assert s.X.shape[1:] == (5, len(FINAL_FEATURES))
    assert s.G.shape[1:] == (C.N_BEACONS + 1, 6)
    for seq in s.X[:200]:
        ids = seq[:, 0]
        assert len(set(ids[ids > 0])) >= 3  # quality filter


def test_sequences_never_cross_splits(prepared):
    groups = {k: set(prepared.raw[k].groups) for k in ("train", "val", "test")}
    assert not groups["train"] & groups["val"]
    assert not groups["train"] & groups["test"]
    assert not groups["val"] & groups["test"]


def test_short_windows_are_padded(prepared):
    import pandas as pd
    df = pd.DataFrame({
        "sessionId": "s", "fingerprintId": "f", "windowIndex": 0, "beaconId": [1, 2, 3],
        "rssi_norm": 0.5, "rssi_distance": 2.0, "accel_magnitude": 9.8, "y": 10.0, "floor_class": 0,
        "capturedAt": pd.date_range("2026-01-01", periods=3, freq="s", tz="UTC")})
    s = build_sequences(df, ["beaconId", "rssi_norm"], length=5)
    assert len(s) == 1 and list(s.X[0, :, 0]) == [1, 2, 3, 3, 3]


def test_normalizer_uses_train_stats_and_keeps_beacon_id(prepared):
    n = prepared.normalizer
    flat = prepared.train.X.reshape(-1, prepared.train.X.shape[-1])
    assert np.allclose(flat[:, 1:].mean(0)[n.std[1:] != 1.0], 0, atol=1e-3)
    assert np.array_equal(prepared.train.X[..., 0], prepared.raw["train"].X[..., 0])
    assert prepared.train.G[..., 0].min() >= 0  # presence stays 0/1
    back = Normalizer.from_json(json.loads(json.dumps(n.to_json())))
    assert np.allclose(back.transform(prepared.raw["test"]).X, prepared.test.X)
