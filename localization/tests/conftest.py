"""All fixtures here are SYNTHETIC (navimind_localization.synthetic). They test
that the code does what the thesis describes; they say nothing about accuracy
on the real NaviMind data."""

import dataclasses
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from navimind_localization import config as C  # noqa: E402
from navimind_localization.pipeline import prepare  # noqa: E402
from navimind_localization.synthetic import make_sessions, synthetic_beacon_map  # noqa: E402


@pytest.fixture(scope="session")
def raw():
    return make_sessions(seed=0)


@pytest.fixture(scope="session")
def beacons():
    return synthetic_beacon_map()


@pytest.fixture(scope="session")
def prepared(raw, beacons):
    return prepare(raw, beacons)


@pytest.fixture
def small_cfg():
    """Shrunk model for fast tests (the thesis-size model is checked separately)."""
    cfg = C.Config()
    cfg.model = dataclasses.replace(cfg.model, d_model=32, n_blocks=1, n_heads=2, key_dim=8, ffn_dim=32,
                                    graph_dim=16, graph_blocks=1, graph_heads=2, graph_ffn_dim=16,
                                    fusion_units=(32, 16), regression_units=(32, 16), floor_units=8)
    return cfg
