"""Stage 1 comparison (thesis 3.4.1, Table 3.1): window features + 17 regressors and the ANN.

    python scripts/run_classical.py --data "data/raw/*.csv" --beacons data/beacons.json \\
        --window 2 --protocol region --region-m 10

--protocol random shows the leaky split the thesis warns about; groupkfold
groups by reference location; region holds out whole corridor blocks; session
holds out whole walking sessions.
"""

import argparse

from _common import load_labelled
from navimind_localization.data import clean
from navimind_localization.models.classical import evaluate_models, model_zoo, window_features

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--beacons", required=True)
ap.add_argument("--window", type=float, default=2.0)
ap.add_argument("--aggregations", default="mean", help="comma list of mean,std,min,max")
ap.add_argument("--protocol", default="region", choices=["random", "groupkfold", "region", "session"])
ap.add_argument("--region-m", type=float, default=10.0)
ap.add_argument("--target", default="y", choices=["x", "y"])
ap.add_argument("--models", help="comma list; default all")
a = ap.parse_args()
df, beacons = load_labelled(a.data, a.beacons)
cleaned, _, _ = clean(df, beacons)
w = window_features(cleaned, a.window, tuple(a.aggregations.split(",")))
zoo = model_zoo()
if a.models:
    zoo = {k: v for k, v in zoo.items() if k in a.models.split(",")}
print(f"{len(w)} windows of {a.window} s; protocol {a.protocol}")
print(evaluate_models(w, a.target, a.protocol, zoo, region_m=a.region_m).to_string(index=False))
