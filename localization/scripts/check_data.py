"""Check a dataset against the thesis description (Table 3.4, 26-column schema).

    python scripts/check_data.py --data "data/raw/*.csv" --beacons data/beacons.json
"""

import argparse

from _common import load_labelled
from navimind_localization.data import check_against_thesis

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--beacons", required=True)
a = ap.parse_args()
df, beacons = load_labelled(a.data, a.beacons)
print(f"{len(df)} rows, {df['sessionId'].nunique()} sessions, {df['fingerprintId'].nunique()} fingerprints")
print(df["sessionId"].value_counts().to_string())
unknown = sorted(set(df["beaconUid"]) - set(beacons.uid_to_id))
print(f"beacon UIDs not in the beacon map: {len(unknown)}")
issues = check_against_thesis(df)
print("Matches Table 3.4." if not issues else "Differences from Table 3.4:\n  " + "\n  ".join(issues))
