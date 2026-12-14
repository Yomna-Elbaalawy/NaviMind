import numpy as np

from navimind_localization import config as C
from navimind_localization.models.hybrid import build_hybrid, build_pretrainer, transfer_backbone
from navimind_localization.models.sequence import ARCHITECTURES, inverse_mae_weights, weighted_ensemble


def test_thesis_size_model_dimensions():
    m = build_hybrid(5, 37, C.ModelConfig())
    names = {l.name: l for l in m.layers}
    assert names["temporal_pool"].output.shape[-1] == 256  # avg + max of d_model 128
    assert names["graph_pool"].output.shape[-1] == 128
    assert names["fusion"].output.shape[-1] == 384
    assert set(m.output_names) == {"y_output", "floor_output"}


def test_pretrained_backbone_transfers(small_cfg):
    pre = build_pretrainer(5, 37, small_cfg.model)
    m = build_hybrid(5, 37, small_cfg.model)
    copied = transfer_backbone(pre, m)
    assert copied and all(n.startswith("temporal_") for n in copied)
    for n in copied:
        for a, b in zip(pre.get_layer(n).get_weights(), m.get_layer(n).get_weights()):
            assert np.array_equal(a, b)


def test_stage3_architectures_build():
    X = np.zeros((4, 16, 29), "float32")
    assert len(ARCHITECTURES) == 6
    for f in ARCHITECTURES.values():
        assert f()(X).shape == (4, 1)


def test_inverse_mae_ensemble_matches_thesis_weights():
    w = inverse_mae_weights([3.53, 3.79, 4.16])  # Table 3.2 MAEs
    assert np.allclose(w, [0.359, 0.335, 0.305], atol=0.0015)
    assert np.allclose(weighted_ensemble([[1.0], [2.0], [3.0]], [0.5, 0.25, 0.25]), [1.75])
