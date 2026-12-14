"""
Sequence construction, graph summaries and normalization (thesis 3.6.2, 3.6.3,
3.7.3 and 3.8.3).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C


@dataclass
class SequenceSet:
    X: np.ndarray  # (N, T, F) features, column 0 = beacon id
    G: np.ndarray  # (N, 7, 6) beacon graph node features
    y: np.ndarray  # (N,) corridor coordinate in metres (nan when unlabelled)
    floor: np.ndarray  # (N,) 0 = floor 3, 1 = floor 4 (-1 when unlabelled)
    groups: np.ndarray  # (N,) "session|fingerprint"
    split: np.ndarray  # (N,) train / val / test (or "" when not assigned)
    session: np.ndarray
    order: np.ndarray  # (N,) position of the sequence in time, for trajectory post-processing
    feature_names: list

    def subset(self, mask) -> "SequenceSet":
        return SequenceSet(self.X[mask], self.G[mask], self.y[mask], self.floor[mask],
                           self.groups[mask], self.split[mask], self.session[mask],
                           self.order[mask], self.feature_names)

    def __len__(self):
        return len(self.y)


def graph_features(ids: np.ndarray, rssi_n: np.ndarray, dist: np.ndarray, motion: np.ndarray,
                   n_nodes: int = C.N_BEACONS + 1) -> np.ndarray:
    """7 nodes x 6 descriptors (3.8.3): presence, mean / std normalized RSSI,
    mean distance, count ratio, mean motion magnitude. Node index = beacon id."""
    g = np.zeros((n_nodes, 6), dtype=np.float32)
    total = len(ids)
    for node in range(n_nodes):
        m = ids == node
        if not m.any():
            continue
        g[node] = (1.0, rssi_n[m].mean(), rssi_n[m].std(), dist[m].mean(), m.sum() / total, motion[m].mean())
    return g


def build_sequences(df: pd.DataFrame, feature_names, length=5, stride=1, min_unique_beacons=3,
                    labelled=True) -> SequenceSet:
    """Sliding windows of ``length`` observations inside every recording window.

    Short recording windows are padded by repeating their edge rows. Sequences
    hearing fewer than ``min_unique_beacons`` beacons are rejected. Each sequence
    inherits the label of its recording window.
    """
    feats = df[feature_names].to_numpy(np.float32)
    ids_all = df["beaconId"].to_numpy()
    rn_all = df["rssi_norm"].to_numpy(float)
    d_all = df["rssi_distance"].to_numpy(float)
    mo_all = df["accel_magnitude"].to_numpy(float)
    X, G, Y, F, groups, split, sess, order = [], [], [], [], [], [], [], []
    has_split = "split" in df.columns
    n_nodes = C.N_BEACONS + 1
    for key, idx in df.groupby(C.RECORDING_WINDOW_KEYS, sort=False).indices.items():
        idx = np.sort(idx)
        if len(idx) < length:  # pad by repeating the edge values
            pad = length - len(idx)
            idx = np.concatenate([idx, np.repeat(idx[-1:], pad)])
        first = idx[0]
        for start in range(0, len(idx) - length + 1, stride):
            w = idx[start:start + length]
            ids = ids_all[w]
            if len(np.unique(ids[ids != C.PADDING_BEACON_ID])) < min_unique_beacons:
                continue
            X.append(feats[w])
            G.append(graph_features(np.where(ids < n_nodes, ids, 0), rn_all[w], d_all[w], mo_all[w], n_nodes))
            Y.append(df["y"].iat[first] if labelled else np.nan)
            F.append(df["floor_class"].iat[first] if labelled else -1)
            groups.append(f"{key[0]}|{key[1]}")
            split.append(df["split"].iat[first] if has_split else "")
            sess.append(str(key[0]))
            order.append(df["capturedAt"].iat[w[-1]].value if "capturedAt" in df else start)
    n = len(X)
    T, Fd = length, len(feature_names)
    return SequenceSet(
        np.asarray(X, np.float32).reshape(n, T, Fd), np.asarray(G, np.float32).reshape(n, n_nodes, 6),
        np.asarray(Y, np.float32), np.asarray(F, np.int32), np.asarray(groups), np.asarray(split),
        np.asarray(sess), np.asarray(order, np.int64), list(feature_names))


@dataclass
class Normalizer:
    """z-score with training statistics; beacon id column left as integers (3.7.3)."""

    mean: np.ndarray
    std: np.ndarray
    graph_mean: np.ndarray
    graph_std: np.ndarray
    y_mean: float
    y_std: float
    feature_names: list

    @classmethod
    def fit(cls, train: SequenceSet) -> "Normalizer":
        flat = train.X.reshape(-1, train.X.shape[-1]).astype(np.float64)
        mean, std = flat.mean(0), flat.std(0)
        mean[0], std[0] = 0.0, 1.0  # beacon id is not scaled
        std[std < 1e-8] = 1.0
        gflat = train.G.reshape(-1, train.G.shape[-1]).astype(np.float64)
        gm, gs = gflat.mean(0), gflat.std(0)
        gm[0], gs[0] = 0.0, 1.0  # presence flag kept as 0/1
        gs[gs < 1e-8] = 1.0
        return cls(mean, std, gm, gs, float(train.y.mean()), float(train.y.std() or 1.0),
                   list(train.feature_names))

    def transform(self, s: SequenceSet) -> SequenceSet:
        X = ((s.X - self.mean) / self.std).astype(np.float32)
        X[..., 0] = s.X[..., 0]
        G = ((s.G - self.graph_mean) / self.graph_std).astype(np.float32)
        return SequenceSet(X, G, s.y, s.floor, s.groups, s.split, s.session, s.order, s.feature_names)

    def y_to_std(self, y):
        return (np.asarray(y) - self.y_mean) / self.y_std

    def y_to_m(self, z):
        return np.asarray(z) * self.y_std + self.y_mean

    def to_json(self) -> dict:
        return {"feature_names": self.feature_names, "mean": self.mean.tolist(), "std": self.std.tolist(),
                "graph_mean": self.graph_mean.tolist(), "graph_std": self.graph_std.tolist(),
                "y_mean": self.y_mean, "y_std": self.y_std}

    @classmethod
    def from_json(cls, d) -> "Normalizer":
        return cls(np.array(d["mean"]), np.array(d["std"]), np.array(d["graph_mean"]),
                   np.array(d["graph_std"]), d["y_mean"], d["y_std"], d["feature_names"])

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_json(), f)
