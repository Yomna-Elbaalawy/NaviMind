"""
The proposed dual-branch localization model (thesis 3.8.2 - 3.8.5, Table 3.6),
reimplemented in Keras from the thesis text. Every temporal-backbone layer is
named with the ``temporal_`` prefix so pretrained weights can be transferred
by name (3.8.4).
"""

from __future__ import annotations

import keras
from keras import layers, ops

from ..config import ModelConfig

TEMPORAL_PREFIX = "temporal_"


@keras.saving.register_keras_serializable(package="navimind")
class SplitBeaconId(layers.Layer):
    """Splits column 0 (integer beacon id) from the numeric features."""

    def call(self, x):
        ids = ops.cast(ops.round(x[..., 0]), "int32")
        return ids, x[..., 1:]


@keras.saving.register_keras_serializable(package="navimind")
class NodeIds(layers.Layer):
    """Constant node indices 0..n-1 for the graph embedding, batched."""

    def __init__(self, n_nodes, **kw):
        super().__init__(**kw)
        self.n_nodes = n_nodes

    def call(self, g):
        b = ops.shape(g)[0]
        return ops.broadcast_to(ops.arange(self.n_nodes, dtype="int32")[None, :], (b, self.n_nodes))

    def get_config(self):
        return {**super().get_config(), "n_nodes": self.n_nodes}


@keras.saving.register_keras_serializable(package="navimind")
def clipped_logcosh(y_true, y_pred, clip=50.0):
    """Log-cosh of the error, with the error clipped at +-50 standardized units (3.8.5)."""
    err = ops.clip(y_pred - y_true, -clip, clip)
    return ops.mean(err + ops.softplus(-2.0 * err) - ops.log(2.0), axis=-1)


def encoder_block(x, heads, key_dim, ffn_dim, dropout, prefix):
    """Post-norm Transformer block: LN(x + MHA(x)), then LN(x + FFN(x))."""
    d = x.shape[-1]
    att = layers.MultiHeadAttention(heads, key_dim, dropout=dropout, name=f"{prefix}mha")(x, x)
    att = layers.Dropout(dropout, name=f"{prefix}mha_dropout")(att)
    x = layers.LayerNormalization(epsilon=1e-6, name=f"{prefix}ln1")(layers.Add(name=f"{prefix}add1")([x, att]))
    f = layers.Dense(ffn_dim, activation="gelu", name=f"{prefix}ffn1")(x)
    f = layers.Dense(d, name=f"{prefix}ffn2")(f)
    f = layers.Dropout(dropout, name=f"{prefix}ffn_dropout")(f)
    return layers.LayerNormalization(epsilon=1e-6, name=f"{prefix}ln2")(layers.Add(name=f"{prefix}add2")([x, f]))


def temporal_backbone(seq, cfg: ModelConfig, n_beacon_ids: int):
    """Sequence (T, F) -> encoded sequence (T, d_model). Shared with pretraining."""
    p = TEMPORAL_PREFIX
    ids, numeric = SplitBeaconId(name=f"{p}split_beacon_id")(seq)
    emb = layers.Embedding(n_beacon_ids, cfg.beacon_embedding_dim, name=f"{p}beacon_embedding")(ids)
    x = layers.Concatenate(name=f"{p}concat")([emb, numeric])
    x = layers.Dense(cfg.d_model, activation="gelu", name=f"{p}projection")(x)
    x = layers.SpatialDropout1D(cfg.spatial_dropout, name=f"{p}spatial_dropout")(x)
    for i in range(cfg.n_blocks):
        x = encoder_block(x, cfg.n_heads, cfg.key_dim, cfg.ffn_dim, cfg.temporal_dropout, f"{p}block{i}_")
    return x


def build_hybrid(seq_len: int, n_features: int, cfg: ModelConfig | None = None,
                 n_beacon_ids: int = 7) -> keras.Model:
    cfg = cfg or ModelConfig()
    seq = keras.Input((seq_len, n_features), name="sequence")
    graph = keras.Input((cfg.graph_nodes, cfg.graph_node_features), name="graph")

    # Temporal branch (3.8.2): avg + max pooling -> 2 * d_model = 256
    t = temporal_backbone(seq, cfg, n_beacon_ids)
    t = layers.Concatenate(name="temporal_pool")([
        layers.GlobalAveragePooling1D(name="temporal_avg")(t),
        layers.GlobalMaxPooling1D(name="temporal_max")(t)])

    # Graph branch (3.8.3): 7 nodes, own embedding, 2 attention blocks -> 128
    node_ids = NodeIds(cfg.graph_nodes, name="graph_node_ids")(graph)
    gemb = layers.Embedding(cfg.graph_nodes, cfg.beacon_embedding_dim, name="graph_beacon_embedding")(node_ids)
    g = layers.Concatenate(name="graph_concat")([gemb, graph])
    g = layers.Dense(cfg.graph_dim, name="graph_projection")(g)
    for i in range(cfg.graph_blocks):
        g = encoder_block(g, cfg.graph_heads, cfg.key_dim, cfg.graph_ffn_dim, cfg.graph_dropout, f"graph_block{i}_")
    g = layers.Concatenate(name="graph_pool")([
        layers.GlobalAveragePooling1D(name="graph_avg")(g), layers.GlobalMaxPooling1D(name="graph_max")(g)])

    # Fusion (3.8.5): 384 -> 256 -> 128
    h = layers.Concatenate(name="fusion")([t, g])
    for i, (units, drop) in enumerate(zip(cfg.fusion_units, cfg.fusion_dropout)):
        h = layers.Dense(units, name=f"shared_dense{i}")(h)
        h = layers.BatchNormalization(name=f"shared_bn{i}")(h)
        h = layers.Activation("gelu", name=f"shared_gelu{i}")(h)
        h = layers.Dropout(drop, name=f"shared_dropout{i}")(h)

    r = h
    for i, units in enumerate(cfg.regression_units):
        r = layers.Dense(units, activation="gelu", name=f"y_dense{i}")(r)
    y_out = layers.Dense(1, name="y_output")(r)
    f = layers.Dense(cfg.floor_units, activation="gelu", name="floor_dense")(h)
    floor_out = layers.Dense(1, activation="sigmoid", name="floor_output")(f)
    return keras.Model([seq, graph], {"y_output": y_out, "floor_output": floor_out}, name="navimind_hybrid")


def compile_hybrid(model: keras.Model, cfg: ModelConfig, optimizer) -> keras.Model:
    model.compile(
        optimizer=optimizer,
        loss={"y_output": clipped_logcosh, "floor_output": "binary_crossentropy"},
        loss_weights={"y_output": cfg.loss_weight_y, "floor_output": cfg.loss_weight_floor},
        metrics={"floor_output": ["accuracy"]},
    )
    return model


def build_pretrainer(seq_len: int, n_features: int, cfg: ModelConfig | None = None,
                     n_beacon_ids: int = 7, recon_units: int = 256) -> keras.Model:
    """Masked-autoencoding model (3.8.4): temporal backbone + reconstruction head."""
    cfg = cfg or ModelConfig()
    seq = keras.Input((seq_len, n_features), name="masked_sequence")
    x = temporal_backbone(seq, cfg, n_beacon_ids)
    x = layers.Dense(recon_units, activation="gelu", name="recon_dense")(x)
    out = layers.Dense(n_features, name="recon_output")(x)
    return keras.Model(seq, out, name="navimind_pretrainer")


def transfer_backbone(pretrainer: keras.Model, model: keras.Model) -> list[str]:
    """Copies every ``temporal_*`` layer's weights by name. Returns the names copied."""
    src = {l.name: l for l in pretrainer.layers}
    copied = []
    for layer in model.layers:
        if layer.name.startswith(TEMPORAL_PREFIX) and layer.name in src and layer.weights:
            layer.set_weights(src[layer.name].get_weights())
            copied.append(layer.name)
    return copied
