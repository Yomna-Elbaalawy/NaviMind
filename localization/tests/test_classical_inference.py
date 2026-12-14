import numpy as np

from navimind_localization.data import clean
from navimind_localization.inference import RealtimeLocalizer
from navimind_localization.models.classical import evaluate_models, model_zoo, region_groups, splits, window_features
from navimind_localization.pipeline import save_artifacts
from navimind_localization.training import train_hybrid


def test_window_features_and_zoo(raw, beacons):
    cleaned, _, _ = clean(raw, beacons)
    w = window_features(cleaned, 2.0, ("mean", "std"))
    assert {"rssi_b1_mean", "rssi_b6_std", "gyroZ_sin2_mean", "y"} <= set(w.columns)
    zoo = model_zoo()
    assert len(zoo) >= 15 and "ANN" in zoo  # 17 regressors + ANN when the boosters are installed
    ann = zoo["ANN"][-1]
    assert ann.hidden_layer_sizes == (64, 16) and ann.batch_size == 32 and ann.max_iter == 500
    for tr, te in splits(w, "region"):
        g = region_groups(w)
        assert not set(g[tr]) & set(g[te])
    res = evaluate_models(w, "y", "region", {"Ridge": zoo["Ridge"]})
    assert list(res.columns) == ["model", "r2", "rmse", "mae"]


def test_realtime_engine_round_trip(raw, prepared, small_cfg, tmp_path):
    m, _ = train_hybrid(prepared.train, prepared.val, prepared.normalizer, small_cfg.model, small_cfg.train,
                        epochs=1)
    save_artifacts(tmp_path, m, prepared)
    eng = RealtimeLocalizer.load(tmp_path)
    rows = raw[raw.sessionId == raw.sessionId.iloc[0]].head(30).to_dict("records")
    outs = [eng.push(r) for r in rows]
    assert outs[0] is None  # needs three distinct beacons first
    last = outs[-1]
    assert last is not None and -1.0 <= last["y"] <= 94.0 and last["floor"] in (3, 4)
    assert eng.push({**rows[-1], "beaconUid": "NOT-A-BEACON"}) == last  # unknown beacon ignored
