import numpy as np

from navimind_localization.evaluate import regression_metrics
from navimind_localization.postprocess import (CausalKalman1D, KNNFingerprint, StreamingMAD, apply_per_trajectory,
                                               blend, clamp, kalman_filter, mad_reject, rts_smoother)


def test_clamp_to_corridor():
    assert list(clamp(np.array([-5.0, 50.0, 120.0]), tolerance=1.0)) == [-1.0, 50.0, 94.0]


def test_mad_rejects_a_spike():
    y = np.array([10, 10.5, 11, 11.5, 60, 12.5, 13, 13.5], float)
    out = mad_reject(y, 3.0, 7)
    assert out[4] < 20
    s = StreamingMAD(3.0, 7)
    assert [round(s.update(v), 1) for v in y][4] < 20


def test_kalman_is_causal_and_smooths():
    rng = np.random.default_rng(0)
    truth = np.linspace(0, 50, 200)
    z = truth + rng.normal(0, 2, 200)
    k, _ = kalman_filter(z, 0.5, 1.0)
    assert np.abs(k - truth).mean() < np.abs(z - truth).mean()
    z2 = z.copy()
    z2[150:] += 100  # the future must not change earlier causal outputs
    assert np.allclose(kalman_filter(z2, 0.5, 1.0)[0][:150], k[:150])
    kf = CausalKalman1D(0.5, 1.0)
    assert np.allclose([kf.update(v) for v in z], k)
    assert np.abs(rts_smoother(z, 0.5, 1.0) - truth).mean() <= np.abs(k - truth).mean()


def test_per_trajectory_respects_order_and_ids():
    vals = np.array([3.0, 1.0, 2.0, 10.0])
    out = apply_per_trajectory(vals, np.array(["a", "a", "a", "b"]), np.array([3, 1, 2, 1]), np.cumsum)
    assert list(out) == [6.0, 1.0, 3.0, 10.0]


def test_knn_and_blend():
    sig = np.array([[0.0, 1.0], [1.0, 0.0], [0.9, 0.1]])
    knn = KNNFingerprint(k=1).fit(sig, np.array([5.0, 50.0, 45.0]))
    assert knn.predict(np.array([[0.05, 0.95]]))[0] == 5.0
    assert blend(np.array([10.0]), np.array([20.0]), 0.25)[0] == 17.5  # w weights the network


def test_metrics():
    m = regression_metrics([0, 0, 0, 0], [1, 2, 3, 10])
    assert m["mae"] == 4 and m["median"] == 2.5 and m["acc_2m"] == 50 and m["max"] == 10
