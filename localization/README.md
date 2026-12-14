# NaviMind localization (reimplementation)

BLE-beacon + phone-IMU indoor localization for NaviMind: predicts the position
along the corridor (`y`, metres) and the floor (3 or 4) from a short sequence of
beacon observations.

> **This is a reimplementation written from the graduation thesis (Chapter 3),
> not the team's original code.** The original training code, trained weights
> and dataset were not available when this folder was written. Every value the
> thesis gives is used as given; every value it does not give is marked
> `UNSPECIFIED` in the code and listed in
> [docs/SPEC_TRACEABILITY.md](docs/SPEC_TRACEABILITY.md).
> No result in this folder was produced by this code on the real data.

## Reported result (from the thesis, not reproduced here)

The team's final Transformer-based model cut the corridor position error from
about 3.4 m (best classical model) to **about 1.9 m MAE** and identified the
correct floor **100% of the time** on the held-out test set
(thesis Table 3.7: 1.915 m MAE, median 1.285 m, 93.6% of predictions within
5 m, 100.0% floor accuracy).

These are the numbers published in the thesis. They **cannot be reproduced
from this repository** until the dataset is available (see
[data/README.md](data/README.md)). Chapter 6 of the thesis also reports field
tests under different protocols (whole-session cross-validation and live
walking); those are different experiments and are not the headline result.

The system uses **Bluetooth Low Energy beacons only** (six beacons, three per
floor) plus the phone's inertial sensors. No Wi-Fi is used.

## What is implemented

| Thesis | Code |
|---|---|
| 3.6 sequences (T = 5, stride 1, >= 3 distinct beacons), 70/15/15 split by session + fingerprint | `navimind_localization/sequences.py`, `data.py` |
| 3.7.1 cleaning (drop pressure, beacon ids, timestamps, IMU imputation, floor label) | `data.py` |
| 3.7.2 features (signal, window, comparative, topology, motion) | `features.py` |
| 3.7.3 normalization with training statistics only | `sequences.py` (`Normalizer`) |
| 3.8.2 - 3.8.5 final model: Transformer branch + beacon graph branch, fusion, position and floor heads | `models/hybrid.py` |
| 3.8.4 masked self-supervised pretraining and weight transfer | `training.py`, `models/hybrid.py` |
| 3.8.6 training (clipped log-cosh, cosine schedule with warm-up, augmentation, early stopping) | `training.py` |
| 3.8.7 test-time augmentation, kNN fusion, clamping, MAD outlier rejection, Kalman / RTS | `postprocess.py` |
| 3.8.8 evaluation table (Table 3.7 rows) | `pipeline.py`, `evaluate.py` |
| real-time engine (rolling buffer, kNN fallback, causal filters) | `inference.py` |
| 3.4.1 Stage 1: window features + 17 classical regressors + ANN | `models/classical.py` |
| 3.4.2 Stage 3: six sequence models + weighted top-3 ensemble | `models/sequence.py` |

## Usage

```bash
pip install -r requirements.txt

# 1. check the data against the thesis description
python scripts/check_data.py --data "data/raw/*.csv" --beacons data/beacons.json

# 2. final model: pretrain, train, evaluate (prints the Table 3.7 style rows), save artifacts
python scripts/train_final_model.py --data "data/raw/*.csv" --beacons data/beacons.json \
    --unlabelled "data/unlabelled/*.csv" --out runs/final

# 3. earlier stages, for the comparison tables
python scripts/run_classical.py --data "data/raw/*.csv" --beacons data/beacons.json --protocol region
python scripts/run_sequence_models.py --data "data/raw/*.csv" --beacons data/beacons.json

# 4. on-device export and a replay through the real-time engine
python scripts/export_model.py --run runs/final
python scripts/run_realtime_demo.py --run runs/final --csv data/raw/adham_floor3.csv
```

Without the real data, every command can be tried on generated data:

```bash
python scripts/make_synthetic_data.py --out data/synthetic
python scripts/train_final_model.py --data "data/synthetic/labelled/*.csv" \
    --beacons data/synthetic/beacons.json --unlabelled "data/synthetic/unlabelled/*.csv" \
    --out runs/synthetic --epochs 5 --pretrain-epochs 2 --tta-passes 3
```

Numbers from synthetic data are meaningless and must not be reported.

## Tests

```bash
python -m pytest tests
```

29 tests, all on synthetic data, about one minute on a laptop CPU. They check
that the code does what the thesis describes (leakage-free splits, training-only
statistics, feature formulas, sequence filters, model dimensions, pretraining
transfer, causal filtering, artifact round trip, real-time engine). They do not
check accuracy.

## What is needed to reproduce the thesis numbers

1. The six labelled session CSVs and the unlabelled sessions (thesis Table 3.4).
2. The beacon map: UID, id 1..6 and floor of each beacon.
3. Ideally the team's original training code, so that the `UNSPECIFIED` choices
   can be replaced with what was actually used.
4. The team's consent to publish the data, if it is to be included.

## Credits

Built for the NaviMind graduation project (Benha University, Faculty of
Engineering, 2026) by Adham Ashraf Salah, Basel Ahmed Dawoud, Remon Ehab
Tadros, Yousef Magdy Elsayed and Yomna Tarek Elbaalawy, supervised by
Assoc. Prof. Hatem Mohamed Mohamed Zakaria. The models and data collection
described here are the team's work; this folder re-expresses that design as
runnable code.
