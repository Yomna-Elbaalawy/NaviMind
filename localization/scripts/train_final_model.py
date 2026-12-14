"""Train and evaluate the final model (thesis 3.6 - 3.8): optional masked
pretraining on unlabelled sessions, supervised multi-task training, then the
post-processing stages of Table 3.7 on the held-out test split.

    python scripts/train_final_model.py --data "data/raw/*.csv" --beacons data/beacons.json \\
        --unlabelled "data/unlabelled/*.csv" --out runs/final

Writes model.keras, normalization.json, preprocessing.json, knn_db.npz and
report.json to --out. --epochs / --pretrain-epochs override the thesis values
(400 / 50) for quick trials only.
"""

import argparse
import json
from pathlib import Path

from _common import load_labelled, load_unlabelled
from navimind_localization import config as C
from navimind_localization.pipeline import evaluate_stages, prepare, prepare_unlabelled, save_artifacts
from navimind_localization.training import pretrain, train_hybrid

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--beacons", required=True)
ap.add_argument("--unlabelled")
ap.add_argument("--out", default="runs/final")
ap.add_argument("--epochs", type=int)
ap.add_argument("--pretrain-epochs", type=int)
ap.add_argument("--tta-passes", type=int)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

cfg = C.Config()
df, beacons = load_labelled(a.data, a.beacons)
p = prepare(df, beacons, cfg)
print(f"sequences: train {len(p.train)}, val {len(p.val)}, test {len(p.test)}; features {p.train.X.shape[-1]}")
pre = None
un = load_unlabelled(a.unlabelled)
if un is not None:
    X_un = prepare_unlabelled(un, p, cfg)
    print(f"pretraining on {len(X_un)} unlabelled sequences")
    pre, _ = pretrain(X_un, cfg.model, cfg.pretrain, epochs=a.pretrain_epochs, seed=a.seed)
else:
    print("no unlabelled data given: skipping masked pretraining (the thesis used it)")
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
model, hist = train_hybrid(p.train, p.val, p.normalizer, cfg.model, cfg.train, pretrainer=pre,
                           checkpoint=str(out / "best.keras"), epochs=a.epochs, seed=a.seed, verbose=2)
report = evaluate_stages(model, p, cfg, tta_passes=a.tta_passes)
save_artifacts(out, model, p)
(out / "report.json").write_text(json.dumps({"stages": report, "epochs_run": len(hist["loss"])}, indent=1))
print(f"{'stage':15s} {'MAE':>7s} {'median':>7s} {'<=5m%':>6s} {'floor%':>7s}")
for k, v in report.items():
    print(f"{k:15s} {v['mae']:7.3f} {v['median']:7.3f} {v['acc_5m']:6.1f} {v['floor_acc']:7.1f}")
