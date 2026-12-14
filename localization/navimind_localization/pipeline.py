"""
End-to-end pipeline: raw session CSVs -> leakage-free sequences -> pretraining
-> supervised training -> post-processing -> the Table 3.7 style report.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .data import BeaconMap, CleaningStats, assign_splits, clean
from .evaluate import floor_accuracy, per_floor_mae, regression_metrics
from .features import FeatureStats, engineer, fit_feature_stats
from .postprocess import (KNNFingerprint, apply_per_trajectory, blend, clamp, kalman_filter, knn_signature,
                          mad_reject, rts_smoother, tune_blend, tune_kalman)
from .sequences import Normalizer, SequenceSet, build_sequences


@dataclass
class Prepared:
    train: SequenceSet  # normalized
    val: SequenceSet
    test: SequenceSet
    raw: dict  # split -> un-normalized SequenceSet (for kNN signatures)
    normalizer: Normalizer
    cleaning: CleaningStats
    features: FeatureStats
    beacons: BeaconMap


def prepare(df: pd.DataFrame, beacons: BeaconMap, cfg: C.Config | None = None,
            feature_names: list | None = None) -> Prepared:
    """Raw labelled rows -> normalized train/val/test sequences.

    ``feature_names`` overrides the final feature set (e.g. STAGE3_FEATURES with
    ``cfg.sequence.length = 16`` for the Stage-3 comparison). The first feature
    must be ``beaconId``.
    """
    cfg = cfg or C.Config()
    df = df.copy()
    df["split"] = assign_splits(df, cfg.sequence.split, cfg.sequence.seed).to_numpy()
    cleaned, cstats, _ = clean(df, beacons, train_mask=(df["split"] == "train").to_numpy())
    fstats = fit_feature_stats(cleaned[cleaned["split"] == "train"], beacons.id_to_floor)
    feats, names = engineer(cleaned, fstats, beacons.id_to_floor, beacons.id_to_y)
    names = list(feature_names or names)
    if names[0] != "beaconId":
        raise ValueError("the first feature must be beaconId")
    seqs = build_sequences(feats, names, cfg.sequence.length, cfg.sequence.stride,
                           cfg.sequence.min_unique_beacons)
    raw = {s: seqs.subset(seqs.split == s) for s in ("train", "val", "test")}
    norm = Normalizer.fit(raw["train"])
    return Prepared(norm.transform(raw["train"]), norm.transform(raw["val"]), norm.transform(raw["test"]),
                    raw, norm, cstats, fstats, beacons)


def prepare_unlabelled(df: pd.DataFrame, prepared: Prepared, cfg: C.Config | None = None) -> np.ndarray:
    """Unlabelled sessions -> normalized sequences with the supervised training statistics (3.8.4)."""
    cfg = cfg or C.Config()
    df = df.copy()
    for col, val in (("x", np.nan), ("y", np.nan), ("floorLevel", -1)):
        if col not in df:
            df[col] = val
    cleaned, _, _ = clean(df, prepared.beacons, stats=prepared.cleaning, labelled=False)
    feats, names = engineer(cleaned, prepared.features, prepared.beacons.id_to_floor, prepared.beacons.id_to_y)
    seqs = build_sequences(feats, names, cfg.sequence.length, cfg.sequence.stride,
                           cfg.sequence.min_unique_beacons, labelled=False)
    return prepared.normalizer.transform(seqs).X


def evaluate_stages(model, prepared: Prepared, cfg: C.Config | None = None, tta_passes=None) -> dict:
    """Progressive post-processing on the test set, as in thesis Table 3.7."""
    from .training import predict, predict_tta

    cfg = cfg or C.Config()
    p = cfg.post
    passes = tta_passes or p.tta_passes
    te, va, nm = prepared.test, prepared.val, prepared.normalizer
    report = {}

    def row(name, y_pred, floor_prob, s):
        m = regression_metrics(s.y, y_pred)
        m["floor_acc"] = floor_accuracy(s.floor, floor_prob)
        m["per_floor"] = per_floor_mae(s.y, y_pred, s.floor)
        report[name] = m

    y_raw, f_raw = predict(model, te.X, te.G, nm)
    row("network_raw", y_raw, f_raw, te)
    y_tta, f_tta = predict_tta(model, te.X, te.G, nm, cfg.train, passes)
    row("tta", y_tta, f_tta, te)

    knn = KNNFingerprint(p.knn_k).fit(knn_signature(prepared.raw["train"].G), prepared.raw["train"].y)
    yv_tta, _ = predict_tta(model, va.X, va.G, nm, cfg.train, passes)
    w, _ = tune_blend(yv_tta, knn.predict(knn_signature(prepared.raw["val"].G)), va.y, list(p.blend_grid))
    y_knn = clamp(blend(y_tta, knn.predict(knn_signature(prepared.raw["test"].G)), w),
                  tolerance=p.clamp_tolerance_m)
    row("tta_knn", y_knn, f_tta, te)
    report["tta_knn"]["blend_weight"] = w

    yv = clamp(blend(yv_tta, knn.predict(knn_signature(prepared.raw["val"].G)), w), tolerance=p.clamp_tolerance_m)
    yv = apply_per_trajectory(yv, va.session, va.order, lambda v: mad_reject(v, p.mad_z, p.mad_window))
    y_mad = apply_per_trajectory(y_knn, te.session, te.order, lambda v: mad_reject(v, p.mad_z, p.mad_window))
    for causal, name in ((True, "kalman_causal"), (False, "kalman_rts")):
        q, r, _ = tune_kalman(yv, va.y, va.session, va.order, p.kalman_q_grid, p.kalman_r_grid, causal)
        f = (lambda v: kalman_filter(v, q, r)[0]) if causal else (lambda v: rts_smoother(v, q, r))
        row(name, apply_per_trajectory(y_mad, te.session, te.order, f), f_tta, te)
        report[name].update({"q": q, "r": r})
    return report


def save_artifacts(out_dir, model, prepared: Prepared):
    """Everything the live engine needs (3.7.3: 'exported to a normalization file')."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "model.keras")
    prepared.normalizer.save(out / "normalization.json")
    (out / "preprocessing.json").write_text(json.dumps({
        "cleaning": prepared.cleaning.to_json(), "features": prepared.features.to_json(),
        "beacons": prepared.beacons.to_json()}, indent=1))
    np.savez(out / "knn_db.npz", signatures=knn_signature(prepared.raw["train"].G), y=prepared.raw["train"].y)
