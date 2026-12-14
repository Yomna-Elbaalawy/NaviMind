"""Metrics used in the thesis tables (3.1, 3.2, 3.7) and Chapter 6."""

from __future__ import annotations

import numpy as np


def regression_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = np.abs(y_pred - y_true)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return {
        "mae": float(err.mean()),
        "mse": float(np.mean(err ** 2)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "acc_1m": float(np.mean(err <= 1) * 100),
        "acc_2m": float(np.mean(err <= 2) * 100),
        "acc_5m": float(np.mean(err <= 5) * 100),
        "median": float(np.median(err)),
        "p90": float(np.percentile(err, 90)),
        "p95": float(np.percentile(err, 95)),
        "max": float(err.max()),
    }


def floor_accuracy(floor_true, floor_prob) -> float:
    return float(np.mean((np.asarray(floor_prob) >= 0.5).astype(int) == np.asarray(floor_true)) * 100)


def per_floor_mae(y_true, y_pred, floor_true) -> dict:
    out = {}
    for f, name in ((0, "floor_3"), (1, "floor_4")):
        m = np.asarray(floor_true) == f
        if m.any():
            out[name] = {"mae": float(np.mean(np.abs(np.asarray(y_pred)[m] - np.asarray(y_true)[m]))),
                         "n": int(m.sum())}
    return out
