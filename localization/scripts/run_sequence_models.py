"""Stage 3 comparison (thesis 3.4.2, Table 3.2): six sequence models on
16-step x 29-feature sequences, then the inverse-MAE weighted top-3 ensemble.

    python scripts/run_sequence_models.py --data "data/raw/*.csv" --beacons data/beacons.json
"""

import argparse
import dataclasses

import numpy as np

from _common import load_labelled
from navimind_localization import config as C
from navimind_localization.evaluate import regression_metrics
from navimind_localization.features import STAGE3_FEATURES
from navimind_localization.models.sequence import (ARCHITECTURES, inverse_mae_weights, train_sequence_model,
                                                   weighted_ensemble)
from navimind_localization.pipeline import prepare

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--beacons", required=True)
ap.add_argument("--epochs", type=int, default=200)
a = ap.parse_args()
df, beacons = load_labelled(a.data, a.beacons)
cfg = C.Config()
cfg.sequence = dataclasses.replace(cfg.sequence, length=16)
p = prepare(df, beacons, cfg, feature_names=STAGE3_FEATURES)
nm = p.normalizer
print(f"sequences: train {len(p.train)}, val {len(p.val)}, test {len(p.test)}; shape {p.train.X.shape[1:]}")
rows, val_pred, test_pred = [], {}, {}
for name in ARCHITECTURES:
    m = train_sequence_model(name, p.train.X, nm.y_to_std(p.train.y), p.val.X, nm.y_to_std(p.val.y),
                             epochs=a.epochs)
    val_pred[name] = nm.y_to_m(m.predict(p.val.X, verbose=0)[:, 0])
    test_pred[name] = nm.y_to_m(m.predict(p.test.X, verbose=0)[:, 0])
    rows.append((name, regression_metrics(p.test.y, test_pred[name])))
    print(f"{name:24s} test MAE {rows[-1][1]['mae']:.3f}  R2 {rows[-1][1]['r2']:.3f}")
val_mae = {k: np.abs(v - p.val.y).mean() for k, v in val_pred.items()}
top3 = sorted(val_mae, key=val_mae.get)[:3]
w = inverse_mae_weights([val_mae[k] for k in top3])
ens = weighted_ensemble([test_pred[k] for k in top3], w)
m = regression_metrics(p.test.y, ens)
print("ensemble of", ", ".join(f"{k} ({wi:.3f})" for k, wi in zip(top3, w)), f": MAE {m['mae']:.3f}, R2 {m['r2']:.3f}")
