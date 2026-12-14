"""
Real-time localization engine (thesis 3.8.7, "Real-Time Architecture" in the
experiment log): rolling window of the last T observations, the same
preprocessing as training, optional TTA, kNN fallback when the network and the
kNN disagree by more than 10 m, range clamping, streaming MAD rejection and a
causal Kalman filter. No future observations are used.
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from . import config as C
from .data import BeaconMap, CleaningStats, clean
from .features import FeatureStats, engineer
from .models import hybrid  # noqa: F401  (registers custom layers for loading)
from .postprocess import CausalKalman1D, KNNFingerprint, StreamingMAD, clamp, knn_signature
from .sequences import Normalizer, build_sequences


class RealtimeLocalizer:
    def __init__(self, model, normalizer: Normalizer, cleaning: CleaningStats, features: FeatureStats,
                 beacons: BeaconMap, knn: KNNFingerprint | None = None, post: C.PostConfig | None = None,
                 seq_len: int = 5, kalman_q: float = 0.5, kalman_r: float = 1.0, min_unique_beacons: int = 3):
        self.model, self.norm, self.cleaning, self.features, self.beacons = model, normalizer, cleaning, features, beacons
        self.knn, self.post, self.T, self.min_unique = knn, post or C.PostConfig(), seq_len, min_unique_beacons
        self.buffer = deque(maxlen=seq_len)
        self.mad = StreamingMAD(self.post.mad_z, self.post.mad_window)
        self.kf = CausalKalman1D(kalman_q, kalman_r)
        self.last = None

    @classmethod
    def load(cls, artifact_dir, **kw) -> "RealtimeLocalizer":
        d = Path(artifact_dir)
        pre = json.loads((d / "preprocessing.json").read_text())
        b = pre["beacons"]["beacons"]
        beacons = BeaconMap({x["uid"]: x["id"] for x in b}, {x["id"]: x["floor"] for x in b},
                            {x["id"]: x["y"] for x in b if x.get("y") is not None})
        knn = None
        if (d / "knn_db.npz").exists():
            z = np.load(d / "knn_db.npz")
            knn = KNNFingerprint().fit(z["signatures"], z["y"])
        return cls(keras.models.load_model(d / "model.keras", compile=False),
                   Normalizer.from_json(json.loads((d / "normalization.json").read_text())),
                   CleaningStats(pre["cleaning"]["imu_medians"]), FeatureStats.from_json(pre["features"]),
                   beacons, knn, **kw)

    def push(self, observation: dict) -> dict | None:
        """Add one raw observation (the 26-column row format). Returns the current estimate."""
        if observation.get("beaconUid") not in self.beacons.uid_to_id:
            return self.last  # unknown beacons are ignored in the live path
        self.buffer.append(observation)
        frame = pd.DataFrame(list(self.buffer))
        for col, val in (("sessionId", "live"), ("fingerprintId", "live"), ("windowIndex", 0),
                         ("x", np.nan), ("y", np.nan), ("floorLevel", -1)):
            frame[col] = val
        for col in C.RAW_COLUMNS:
            if col not in frame:
                frame[col] = np.nan
        cleaned, _, _ = clean(frame[C.RAW_COLUMNS], self.beacons, stats=self.cleaning, labelled=False)
        feats, names = engineer(cleaned, self.features, self.beacons.id_to_floor, self.beacons.id_to_y)
        seqs = build_sequences(feats, names, self.T, 1, self.min_unique, labelled=False)
        if len(seqs) == 0:
            return self.last  # not enough distinct beacons yet
        raw = seqs.subset(np.arange(len(seqs)) == len(seqs) - 1)
        s = self.norm.transform(raw)
        out = self.model.predict({"sequence": s.X, "graph": s.G}, verbose=0)
        y_nn = float(self.norm.y_to_m(out["y_output"][0, 0]))
        floor_prob = float(out["floor_output"][0, 0])
        y = y_nn
        if self.knn is not None:
            y_knn = float(self.knn.predict(knn_signature(raw.G))[0])
            if abs(y_nn - y_knn) > self.post.knn_fallback_m:
                y = y_knn  # treat a large disagreement as a network failure
        y = float(clamp(y, tolerance=self.post.clamp_tolerance_m))
        y = self.mad.update(y)
        y = self.kf.update(y)
        self.last = {"y": y, "y_network": y_nn, "floor": C.FLOORS[int(floor_prob >= 0.5)], "floor_prob": floor_prob}
        return self.last
