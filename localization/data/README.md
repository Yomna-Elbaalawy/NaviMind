# Data

**The NaviMind localization dataset is not in this repository.** It was
collected by the team (sessions recorded by Adham, Basel and Remon) and has not
been shared for publication. Nothing in this folder is real measurement data.

## What the code expects

Put the files here (this layout is what the commands in `../README.md` use):

```
data/
  raw/*.csv          the six labelled walking sessions (thesis Table 3.4)
  unlabelled/*.csv   unlabelled sessions for masked pretraining (optional, thesis 3.8.4)
  beacons.json       beacon UID -> id 1..6 and floor (copy beacons.example.json)
```

Each labelled CSV has the 26 columns of thesis Table 3.4:

| group | columns |
|---|---|
| labels and keys | `fingerprintId`, `sessionId`, `x`, `y`, `floorLevel`, `windowIndex` |
| BLE | `beaconUid`, `rssi` (dBm), `capturedAt` (timestamp) |
| IMU (15) | `gyroX/Y/Z`, `accelX/Y/Z`, `userAccelX/Y/Z`, `magX/Y/Z`, `pitch`, `roll`, `yaw` |
| dropped in cleaning | `pressure`, `relativeAltitude` |

`y` is metres along the corridor (0 to 93), `floorLevel` is 3 or 4. Unlabelled
CSVs have the same columns; `x`, `y` and `floorLevel` may be empty.

Expected row counts (thesis Table 3.4; `scripts/check_data.py` compares them):

| session | rows |
|---|---|
| adham_floor3 | 18,166 |
| adham_floor4 | 12,180 |
| basel_floor3 | 18,082 |
| basel_floor4 | 15,730 |
| remon_floor3 | 22,020 |
| remon_floor4 | 21,038 |
| **total** | **107,216** |

## Beacon map

The thesis says six beacons were used (three per floor, ids 1 to 6, id 0 is
padding) but does not list their UIDs, floors or positions. The experiment log
shows UIDs of the form `fda50693-a4e2-4fb1-afcf-c6eb07647825:<major>:<minor>`
but not which floor each one is on, so `beacons.json` must come from the team.
Copy `beacons.example.json` and fill it in. Do not guess.

## Synthetic data

`python scripts/make_synthetic_data.py --out data/synthetic` writes generated
data in the same schema so the scripts can be tried end to end. It is made up
(beacon positions, signal model and noise are invented) and any number computed
on it is meaningless. The `.gitignore` keeps `data/raw`, `data/unlabelled`,
`data/synthetic` and `beacons.json` out of git.
