"""Shared helpers for the command-line scripts."""

import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from navimind_localization.data import BeaconMap, load_sessions  # noqa: E402


def load_labelled(pattern: str, beacons: str):
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise SystemExit(f"No CSV files match {pattern!r}. See data/README.md for what is needed.")
    return load_sessions(paths), BeaconMap.from_json(beacons)


def load_unlabelled(pattern: str | None):
    if not pattern:
        return None
    import pandas as pd
    paths = sorted(glob.glob(pattern))
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True) if paths else None
