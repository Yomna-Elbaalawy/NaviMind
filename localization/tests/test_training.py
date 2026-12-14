import dataclasses

import numpy as np

from navimind_localization.pipeline import evaluate_stages, prepare_unlabelled, save_artifacts
from navimind_localization.synthetic import make_sessions
from navimind_localization.training import mask_sequences, predict, pretrain, train_hybrid


def test_mask_never_hides_beacon_id(prepared):
    Xm, mask = mask_sequences(prepared.train.X, 0.15, np.random.default_rng(0))
    assert not mask[..., 0].any()
    assert 0.10 < mask[..., 1:].mean() < 0.20


def test_pretraining_runs_on_unlabelled_data(prepared, small_cfg):
    un = make_sessions(collectors=("u",), labelled=False, seed=3)
    X = prepare_unlabelled(un, prepared, small_cfg)
    assert X.shape[1:] == prepared.train.X.shape[1:]
    _, hist = pretrain(X, small_cfg.model, small_cfg.pretrain, epochs=2)
    assert len(hist) == 2 or len(hist.get("loss", hist)) == 2


def test_training_learns_more_than_a_constant(prepared, small_cfg):
    """Sanity check only. The thesis learning rate is tuned for the full dataset,
    so this uses a higher one; synthetic accuracy is not a result."""
    cfg = small_cfg
    cfg.train = dataclasses.replace(cfg.train, base_lr=2e-3, warmup_epochs=1, timestep_drop_prob=0.0)
    m, hist = train_hybrid(prepared.train, prepared.train, prepared.normalizer, cfg.model, cfg.train, epochs=25)
    assert hist["loss"][-1] < hist["loss"][0]
    y, f = predict(m, prepared.train.X, prepared.train.G, prepared.normalizer)
    const = np.abs(prepared.train.y - np.median(prepared.train.y)).mean()
    assert np.abs(y - prepared.train.y).mean() < 0.8 * const


def test_evaluation_report_and_artifacts(prepared, small_cfg, tmp_path):
    m, _ = train_hybrid(prepared.train, prepared.val, prepared.normalizer, small_cfg.model, small_cfg.train,
                        epochs=1)
    rep = evaluate_stages(m, prepared, small_cfg, tta_passes=2)
    assert list(rep) == ["network_raw", "tta", "tta_knn", "kalman_causal", "kalman_rts"]
    for v in rep.values():
        assert {"mae", "median", "acc_5m", "floor_acc"} <= set(v)
    save_artifacts(tmp_path, m, prepared)
    for f in ("model.keras", "normalization.json", "preprocessing.json", "knn_db.npz"):
        assert (tmp_path / f).exists()
