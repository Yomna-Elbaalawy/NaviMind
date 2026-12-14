"""
Inference-time post-processing (thesis 3.8.7): TTA, weighted kNN fusion, range
clamping, MAD outlier rejection, causal Kalman filter and RTS smoother.
"""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors

from . import config as C


# ── kNN fingerprint retrieval ────────────────────────────────────────────────
def knn_signature(G_raw: np.ndarray) -> np.ndarray:
    """Per-beacon mean normalized RSSI (beacons 1..6; 0 when not heard), from raw graph features."""
    return G_raw[:, 1:C.N_BEACONS + 1, 1] * G_raw[:, 1:C.N_BEACONS + 1, 0]


class KNNFingerprint:
    """Weighted kNN over training-sequence signatures, k = 5, inverse-distance weights (3.3.1, 3.8.7)."""

    def __init__(self, k: int = 5, eps: float = 1e-6):
        self.k, self.eps = k, eps

    def fit(self, signatures, y):
        self.y = np.asarray(y, float)
        self.nn = NearestNeighbors(n_neighbors=min(self.k, len(self.y))).fit(signatures)
        self.signatures = np.asarray(signatures)
        return self

    def predict(self, signatures):
        d, idx = self.nn.kneighbors(signatures)
        w = 1.0 / (d + self.eps)
        return (w * self.y[idx]).sum(1) / w.sum(1)


def blend(nn_pred, knn_pred, w):
    return w * np.asarray(nn_pred) + (1 - w) * np.asarray(knn_pred)


def tune_blend(nn_val, knn_val, y_val, grid):
    errs = [np.mean(np.abs(blend(nn_val, knn_val, w) - y_val)) for w in grid]
    i = int(np.argmin(errs))
    return grid[i], errs[i]


# ── Range clamping ───────────────────────────────────────────────────────────
def clamp(y, low=0.0, high=C.CORRIDOR_LENGTH_M, tolerance=1.0):
    return np.clip(y, low - tolerance, high + tolerance)


# ── MAD outlier rejection ────────────────────────────────────────────────────
def mad_reject(y, z_thresh=3.0, window=7):
    """Batch mode: compare each value with the median of its neighbours (centred window)."""
    y = np.asarray(y, float).copy()
    out = y.copy()
    h = window // 2
    for i in range(len(y)):
        nb = y[max(0, i - h): i + h + 1]
        med = np.median(nb)
        mad = np.median(np.abs(nb - med))
        if mad > 0 and abs(y[i] - med) / (1.4826 * mad) > z_thresh:
            out[i] = med
    return out


class StreamingMAD:
    """Real-time mode: compare with the median of the previous values; replace with the previous value."""

    def __init__(self, z_thresh=3.0, window=7):
        self.z, self.window, self.history = z_thresh, window, []

    def update(self, v):
        hist = self.history[-(self.window - 1):]
        out = v
        if len(hist) >= 3:
            med = np.median(hist)
            mad = np.median(np.abs(np.asarray(hist) - med))
            if mad > 0 and abs(v - med) / (1.4826 * mad) > self.z:
                out = hist[-1]
        self.history.append(out)
        return out


# ── Kalman filter / RTS smoother (random-walk state) ─────────────────────────
class CausalKalman1D:
    def __init__(self, q=0.5, r=1.0):
        self.q, self.r = q, r
        self.x, self.p = None, None

    def update(self, z):
        if self.x is None:
            self.x, self.p = float(z), self.r
            return self.x
        p_pred = self.p + self.q
        k = p_pred / (p_pred + self.r)
        self.x = self.x + k * (z - self.x)
        self.p = (1 - k) * p_pred
        return self.x


def kalman_filter(z, q, r):
    """Forward pass. Returns filtered values and their variances."""
    kf = CausalKalman1D(q, r)
    xs, ps = [], []
    for v in z:
        xs.append(kf.update(v))
        ps.append(kf.p)
    return np.array(xs), np.array(ps)


def rts_smoother(z, q, r):
    """Forward Kalman + backward RTS pass (offline only, uses future values)."""
    x, p = kalman_filter(z, q, r)
    xs = x.copy()
    for t in range(len(x) - 2, -1, -1):
        c = p[t] / (p[t] + q)
        xs[t] = x[t] + c * (xs[t + 1] - x[t])
    return xs


def apply_per_trajectory(values, trajectory_ids, order, fn):
    """Runs ``fn`` on each trajectory's values in time order and puts the results back."""
    values = np.asarray(values, float)
    out = values.copy()
    for tid in np.unique(trajectory_ids):
        idx = np.where(trajectory_ids == tid)[0]
        idx = idx[np.argsort(order[idx], kind="stable")]
        out[idx] = fn(values[idx])
    return out


def tune_kalman(pred_val, y_val, trajectory_ids, order, q_grid, r_grid, causal=True):
    best = None
    for q in q_grid:
        for r in r_grid:
            f = (lambda v: kalman_filter(v, q, r)[0]) if causal else (lambda v: rts_smoother(v, q, r))
            mae = np.mean(np.abs(apply_per_trajectory(pred_val, trajectory_ids, order, f) - y_val))
            if best is None or mae < best[2]:
                best = (q, r, mae)
    return best
