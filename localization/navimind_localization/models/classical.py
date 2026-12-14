"""
Stage 1: point-based classical regressors (thesis 3.4.1, Table 3.1).

Reimplemented from the thesis text. The thesis describes the procedure but not
the code, so the details below marked UNSPECIFIED are our choices.

* Raw samples are aggregated over fixed time windows of 1, 2 or 3 s
  (2 s + mean aggregation was the configuration the thesis adopted).
* Statistics (mean, std, min, max) are computed per channel; gyroscope values
  are first expanded with sin, cos, sin^2 and cos^2.
* RSSI is pivoted per beacon id so each window has one RSSI value per beacon
  (UNSPECIFIED: the thesis does not say how several beacons are laid out in the
  window vector; missing beacons are filled with -100 dBm, also UNSPECIFIED).
* One model per axis (x and y). The thesis focuses on y.
* Splits: random (leaky, kept only to show the leakage), GroupKFold by
  location, and region hold-out (complete corridor regions held out).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import BayesianRidge, ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from .. import config as C

GYRO = ["gyroX", "gyroY", "gyroZ"]
MISSING_RSSI_DBM = -100.0  # UNSPECIFIED fill value for beacons not heard in a window
AGGREGATIONS = ("mean", "std", "min", "max")


def gyro_transforms(df: pd.DataFrame) -> pd.DataFrame:
    """sin, cos, sin^2, cos^2 of each gyroscope channel (3.4.1.1)."""
    out = {}
    for g in GYRO:
        v = df[g].to_numpy(float)
        s, c = np.sin(v), np.cos(v)
        out[f"{g}_sin"], out[f"{g}_cos"], out[f"{g}_sin2"], out[f"{g}_cos2"] = s, c, s * s, c * c
    return pd.DataFrame(out, index=df.index)


def window_features(df: pd.DataFrame, window_s: float = 2.0, aggregations=("mean",),
                    beacon_ids=range(1, C.N_BEACONS + 1)) -> pd.DataFrame:
    """Aggregate cleaned rows (needs beaconId, rssi, capturedAt, gyro, x, y, floorLevel,
    sessionId, fingerprintId) into fixed time windows inside each fingerprint.

    Returns one row per (session, fingerprint, time window) with feature columns
    plus x, y, floorLevel, sessionId, fingerprintId.
    """
    d = df.copy()
    t = pd.to_datetime(d["capturedAt"], utc=True, format="mixed")
    start = t.groupby([d["sessionId"], d["fingerprintId"]]).transform("min")
    d["_win"] = ((t - start).dt.total_seconds() // window_s).astype(int)
    d = pd.concat([d, gyro_transforms(d)], axis=1)
    keys = ["sessionId", "fingerprintId", "_win"]
    chans = GYRO + list(gyro_transforms(d.head(1)).columns)
    feats = d.groupby(keys)[chans].agg(list(aggregations))
    feats.columns = [f"{c}_{a}" for c, a in feats.columns]
    rssi = d.pivot_table(index=keys, columns="beaconId", values="rssi", aggfunc=list(aggregations))
    rssi.columns = [f"rssi_b{b}_{a}" for a, b in rssi.columns]
    want = [f"rssi_b{b}_{a}" for a in aggregations for b in beacon_ids]
    rssi = rssi.reindex(columns=want)
    for c in want:  # std of an absent beacon is 0, the other statistics get the fill value
        rssi[c] = rssi[c].fillna(0.0 if c.endswith("_std") else MISSING_RSSI_DBM)
    labels = d.groupby(keys)[["x", "y", "floorLevel"]].first()
    out = feats.fillna(0.0).join(rssi).join(labels).reset_index()
    return out.drop(columns="_win")


def feature_columns(windows: pd.DataFrame) -> list[str]:
    return [c for c in windows.columns if c not in ("sessionId", "fingerprintId", "x", "y", "floorLevel")]


def model_zoo(seed: int = 42) -> dict:
    """The 17 regressors named in 3.4.1.2 plus the ANN. Hyper-parameters are
    library defaults except where the thesis gives them (the ANN)."""
    scaled = lambda m: make_pipeline(StandardScaler(), m)  # noqa: E731
    zoo = {
        "KNN": scaled(KNeighborsRegressor()),
        "Decision Tree": DecisionTreeRegressor(random_state=seed),
        "Random Forest": RandomForestRegressor(random_state=seed, n_jobs=-1),
        "Extra Trees": ExtraTreesRegressor(random_state=seed, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=seed),
        "Ridge": scaled(Ridge()),
        "Lasso": scaled(Lasso()),
        "ElasticNet": scaled(ElasticNet()),
        "Bayesian Ridge": scaled(BayesianRidge()),
        "Linear Regression": scaled(LinearRegression()),
        "Polynomial Regression": make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=1e-3)),
        "SVR (linear)": scaled(SVR(kernel="linear")),
        "SVR (RBF)": scaled(SVR(kernel="rbf")),
        "SVR (poly)": scaled(SVR(kernel="poly")),
        # thesis: two hidden layers 64 and 16, ReLU, Adam lr 0.001, batch 32, up to 500 iterations
        "ANN": scaled(MLPRegressor(hidden_layer_sizes=(64, 16), activation="relu", solver="adam", learning_rate_init=0.001,
                                   batch_size=32, max_iter=500, random_state=seed)),
    }
    try:
        from xgboost import XGBRegressor
        zoo["XGBoost"] = XGBRegressor(random_state=seed, n_jobs=-1)
    except ImportError:  # optional dependency
        pass
    try:
        from lightgbm import LGBMRegressor
        zoo["LightGBM"] = LGBMRegressor(random_state=seed, verbose=-1)
    except ImportError:
        pass
    try:
        from catboost import CatBoostRegressor
        zoo["CatBoost"] = CatBoostRegressor(random_seed=seed, verbose=0)
    except ImportError:
        pass
    return zoo


def location_groups(windows: pd.DataFrame) -> np.ndarray:
    """Groups for GroupKFold: one group per physical reference location."""
    return (windows["floorLevel"].astype(str) + "|" + windows["x"].round(2).astype(str) + "|"
            + windows["y"].round(2).astype(str)).to_numpy()


def region_groups(windows: pd.DataFrame, region_m: float = 10.0) -> np.ndarray:
    """Groups for region hold-out: corridor cut into blocks of ``region_m`` metres
    (UNSPECIFIED: the thesis does not give the region size)."""
    return (windows["floorLevel"].astype(str) + "|"
            + (windows["y"] // region_m).astype(int).astype(str)).to_numpy()


def splits(windows: pd.DataFrame, protocol: str = "groupkfold", n_splits: int = 5, region_m: float = 10.0,
           seed: int = 42):
    """Yields (train_idx, test_idx). protocol: random | groupkfold | region | session."""
    idx = np.arange(len(windows))
    if protocol == "random":
        yield from KFold(n_splits, shuffle=True, random_state=seed).split(idx)
        return
    groups = {"groupkfold": location_groups(windows),
              "region": region_groups(windows, region_m),
              "session": windows["sessionId"].astype(str).to_numpy()}[protocol]
    n = min(n_splits, len(np.unique(groups)))
    yield from GroupKFold(n).split(idx, groups=groups)


def evaluate_models(windows: pd.DataFrame, target: str = "y", protocol: str = "groupkfold", models=None,
                    n_splits: int = 5, region_m: float = 10.0) -> pd.DataFrame:
    """Cross-validated R^2 / RMSE / MAE per model (the columns of Table 3.1)."""
    from ..evaluate import regression_metrics
    cols = feature_columns(windows)
    X, y = windows[cols].to_numpy(float), windows[target].to_numpy(float)
    rows = []
    for name, model in (models or model_zoo()).items():
        pred = np.full(len(y), np.nan)
        for tr, te in splits(windows, protocol, n_splits, region_m):
            model.fit(X[tr], y[tr])
            pred[te] = model.predict(X[te])
        m = regression_metrics(y, pred)
        rows.append({"model": name, "r2": m["r2"], "rmse": m["rmse"], "mae": m["mae"]})
    return pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)
