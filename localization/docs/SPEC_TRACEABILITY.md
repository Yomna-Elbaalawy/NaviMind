# Thesis to code traceability

Source: NaviMind graduation thesis, Chapter 3 (localization), plus the team's
localization experiment log where the thesis is silent on Stage 3. Section
numbers refer to the thesis.

Legend: **given** = value stated in the thesis and used as stated.
**UNSPECIFIED** = the thesis does not state it; the value in the code is our
choice and should be replaced with the team's value when the original code is
available.

## Data and preprocessing (3.6, 3.7)

| Item | Thesis | Code | Status |
|---|---|---|---|
| Sensors | BLE beacons (6: three per floor) + phone IMU; no Wi-Fi | `config.N_BEACONS`, `IMU_COLUMNS` | given |
| Schema | 26 columns, Table 3.4 | `config.RAW_COLUMNS` | given |
| Sessions | 6 sessions, 107,216 rows, Table 3.4 | `config.EXPECTED_SESSIONS`, `data.check_against_thesis` | given |
| Beacon UIDs / floors / positions | not listed | `data/beacons.example.json` (template) | **missing: needed from the team** |
| Cleaning steps 1-6 | 3.7.1 | `data.clean` | given |
| IMU imputation | ffill/bfill per window, then training median | `data.clean` | given |
| Unknown beacons (unlabelled path) | get new ids | `data.clean(labelled=False)` | given |
| Unknown beacons (real-time) | not stated | ignored in `inference.py` | UNSPECIFIED |
| Sequence length / stride | T = 5, stride 1 | `SequenceConfig` | given |
| Quality filter | >= 3 distinct beacons | `SequenceConfig.min_unique_beacons` | given (the log uses 4) |
| Short windows | padded | `sequences.build_sequences` (repeat last row) | padding method UNSPECIFIED |
| Split | 70/15/15 by (session, fingerprint) group | `data.assign_splits` | given; shuffle seed UNSPECIFIED |
| Normalization | z-score, training stats only, beacon id unscaled, target standardized, stats exported | `sequences.Normalizer` | given |

## Features (3.7.2, Table 3.5)

| Group | Code | Notes |
|---|---|---|
| Raw signal, IMU (18) | `features.BASE_FEATURES` | given |
| Signal transforms (5) | `rssi_norm = (RSSI+100)/60`, `rssi_inv`, log-distance (TX -59 dBm, n = 2, clipped at 500 m), diff from beacon median, diff from floor median | formulas given; "floor median" taken over training rows recorded on the beacon's floor (UNSPECIFIED detail) |
| Window statistics (5) | per recording window | given |
| Comparative (6) | computed against the latest RSSI of each beacon seen so far in the window (causal) | "causal current fingerprint" is our reading (UNSPECIFIED) |
| Floor topology (1) | `beacon_floor_match` = beacon's floor equals the floor of the **dominant beacon** | **deviation**: the thesis wording implies comparison with the true floor label, which would leak the label into the input. We use a label-free version. |
| Motion (2) | accel magnitude from `accelX/Y/Z`, yaw rate = abs(gyroZ) | which accelerometer and the yaw-rate definition are UNSPECIFIED |
| Geometric priors (3, optional) | only when beacon `y` is supplied | given as optional |

Final input: 37 features per step (40 with geometric priors).

## Final model (3.8.2 - 3.8.5, Table 3.6)

| Item | Value | Status |
|---|---|---|
| Beacon embedding | 16 | given |
| Projection / spatial dropout | d_model 128, 0.15 | given |
| Transformer blocks | 4 blocks, 8 heads, key dim 16, FFN 256, dropout 0.15, post-norm | given |
| Temporal pooling | average + max -> 256 | given |
| Graph branch | 7 nodes x 6 features, 2 blocks, 4 heads, dim 64, dropout 0.1, pooling -> 128 | given; graph FFN width 128 UNSPECIFIED |
| Fusion | 384 -> 256 -> 128, batch norm, GELU, dropout 0.35 / 0.25 | given |
| Position head | 256 / 128 / 64 -> 1, clipped log-cosh (clip 50) | given |
| Floor head | 64 -> sigmoid, binary cross-entropy | given |
| Loss weights | 1.0 / 0.05 | given |
| Parameter count (as built here) | 820,898 | not stated in the thesis |

## Pretraining and training (3.8.4, 3.8.6)

| Item | Value | Status |
|---|---|---|
| Masked pretraining | 15% of values masked, Adam 1e-4, 50 epochs, `temporal_` layers transferred | given |
| Pretraining early stopping | on a 10% validation split (given); patience 5 (UNSPECIFIED). The thesis splits by trajectory; the code splits by sequence (deviation, unlabelled data has no fingerprint groups) |
| Optimiser | Adam 1.5e-4, clipnorm 1.0 | given |
| Schedule | cosine with 10-epoch warm-up, down to 1e-6 | given |
| Batch / epochs / patience | 128 / 400 / 35 | given |
| Augmentation | time-step drop 0.12, presence drop 0.05 | given |
| Augmentation noise sizes | RSSI 0.1, features 0.02, graph 0.02 (standardized units) | UNSPECIFIED |

## Post-processing and evaluation (3.8.7, 3.8.8)

| Item | Value | Status |
|---|---|---|
| Test-time augmentation | 20 passes, median | given; augmentation strength at test time (0.5x training) UNSPECIFIED |
| kNN fusion | k = 5, inverse-distance weights, per-beacon mean normalized RSSI signature, blend `w*NN + (1-w)*kNN` tuned on validation | given; blend grid UNSPECIFIED |
| Real-time kNN fallback | when NN and kNN differ by > 10 m | given |
| Clamping | to [0, 93] m with a "small tolerance" | tolerance 1 m UNSPECIFIED |
| MAD outlier rejection | z = 3 | given; window 7 UNSPECIFIED |
| Kalman | causal 1-D random walk, Q and R grid-searched on validation (thesis selected Q = 0.5, R = 1.0) | given; grid UNSPECIFIED |
| RTS smoother | offline analysis only | given |
| Metrics | MAE, Acc@1/2/5 m, floor accuracy, median, p90, p95, max, per-floor MAE | given |

## Earlier stages (3.4)

| Item | Status |
|---|---|
| Stage 1 windows 1/2/3 s, mean/std/min/max, gyro sin/cos/sin^2/cos^2, per-axis models | given |
| Stage 1 model list (17) + ANN (64, 16), ReLU, Adam 0.001, batch 32, 500 iterations | given; other hyper-parameters are library defaults (UNSPECIFIED) |
| Stage 1 layout of several beacons in one window vector, fill value -100 dBm | UNSPECIFIED |
| Stage 1 region size for the region hold-out | UNSPECIFIED (10 m default) |
| Stage 1 data: the thesis says the first point-based dataset (0.9 / 1.8 m grid) differs from the later trajectory dataset; Table 3.1 uses the later one | the first dataset is not available |
| Stage 3: six architectures, 16 steps x 29 features, same protocol for all | given |
| Stage 3 layer sizes, optimiser, loss, epochs | UNSPECIFIED |
| Stage 3 ensemble weights 0.359 / 0.335 / 0.305 | the rule is not stated; inverse validation MAE reproduces them to within rounding |

## Inconsistencies found in the sources

1. **Headline numbers differ between chapters.** Chapter 3 (Table 3.7) reports
   1.915 m MAE on the held-out test split. Chapter 6 reports about 4.2 m under
   whole-session GroupKFold and about 4.4 m in live walking tests. The team's
   experiment log reports 1.151 m and 0.724 m for other variants. Per the
   team's decision, the reported final result is the Chapter 3 one
   (about 1.9 m, 100% floor accuracy).
2. **Wi-Fi.** Chapter 3 says no Wi-Fi is used; Chapter 6 and the experiment
   log mention a Wi-Fi variant. The team confirmed the system is BLE only, and
   this code has no Wi-Fi input.
3. **kNN row of Table 3.7.** The tuned blend weight is w = 1.0 (network only),
   yet the MAE drops from 2.170 m to 2.080 m on that row. With w = 1.0 the blend
   cannot change the prediction, so the improvement presumably comes from
   something else applied at that step (for example clamping). Our
   `evaluate_stages` applies clamping in the same row so the table shape
   matches, but this is a guess.
4. **Which Kalman row is "final".** The thesis says the real-time path is
   causal and the RTS smoother is offline only, but does not say which one
   produced the 1.915 m row. `evaluate_stages` reports both.
5. **Quality filter**: thesis says >= 3 distinct beacons, the log uses 4.
6. **Stage 3 split**: the log describes a random split by `fingerprintId`,
   while the thesis describes the session + fingerprint split.
7. **`beacon_floor_match`** as worded would use the true floor label (see the
   features table).

## Known limits of this reimplementation

- On small synthetic data the network with the thesis learning rate barely
  moves away from the mean in a few epochs; it learns normally with a higher
  rate (checked in `tests/test_training.py`). Whether the thesis settings
  reach the thesis accuracy can only be checked on the real data.
- In the real-time engine the "window" statistics are computed over the
  rolling buffer, because live data has no recording windows. The thesis does
  not say how the app computed them.
- ONNX export is not implemented (converter and opset are not stated).
  TensorFlow Lite export is in `scripts/export_model.py`.
