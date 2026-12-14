"""
Stage 3: deep sequence models compared in thesis 3.4.2 / Table 3.2.

The thesis names six architectures, the input shape (16 time steps x 29
features, features.STAGE3_FEATURES) and says all were trained with the same
protocol. It does not give layer sizes, kernel sizes, dilations, optimiser
settings or the training protocol of this stage. Everything below marked
UNSPECIFIED is therefore our choice, kept small and conventional; these models
are a faithful *re-creation of the comparison*, not the team's exact networks.

The weighted top-3 ensemble uses weights proportional to 1 / MAE on the
validation set. The thesis does not state the rule, but with the MAEs of
Table 3.2 (3.53, 3.79, 4.16) it gives 0.360 / 0.335 / 0.305, which matches the
quoted 0.359 / 0.335 / 0.305 to within rounding.
"""

from __future__ import annotations

import keras
import numpy as np
from keras import layers

SEQ_LEN, N_FEATURES = 16, 29  # thesis 3.4.2
WIDTH = 64  # UNSPECIFIED hidden width used by every model
DROPOUT = 0.2  # UNSPECIFIED


def _attention_pool(x, name):
    """Additive attention over time -> one vector (UNSPECIFIED attention form)."""
    score = layers.Dense(1, name=f"{name}_score")(layers.Dense(WIDTH, activation="tanh", name=f"{name}_proj")(x))
    weights = layers.Softmax(axis=1, name=f"{name}_weights")(score)
    return layers.Lambda(lambda t: keras.ops.sum(t[0] * t[1], axis=1), name=f"{name}_pool")([x, weights])


def _head(x, inp, name):
    x = layers.Dropout(DROPOUT)(x)
    x = layers.Dense(WIDTH, activation="relu")(x)
    return keras.Model(inp, layers.Dense(1, name="y")(x), name=name)


def tcn_attention(T=SEQ_LEN, F=N_FEATURES):
    inp = keras.Input((T, F))
    x = inp
    for i, d in enumerate((1, 2, 4)):  # UNSPECIFIED: 3 causal dilated residual blocks, kernel 3
        y = layers.Conv1D(WIDTH, 3, padding="causal", dilation_rate=d, activation="relu")(x)
        y = layers.Conv1D(WIDTH, 3, padding="causal", dilation_rate=d, activation="relu")(y)
        x = layers.Add()([y, x if x.shape[-1] == WIDTH else layers.Conv1D(WIDTH, 1)(x)])
    return _head(_attention_pool(x, "att"), inp, "tcn_attention")


def gru_attention(T=SEQ_LEN, F=N_FEATURES):
    inp = keras.Input((T, F))
    x = layers.GRU(WIDTH, return_sequences=True)(inp)
    return _head(_attention_pool(x, "att"), inp, "gru_attention")


def bilstm(T=SEQ_LEN, F=N_FEATURES):
    inp = keras.Input((T, F))
    x = layers.Bidirectional(layers.LSTM(WIDTH // 2))(inp)
    return _head(x, inp, "bilstm")


def gru_baseline(T=SEQ_LEN, F=N_FEATURES):
    inp = keras.Input((T, F))
    return _head(layers.GRU(WIDTH)(inp), inp, "gru")


def _mixer_block(x, tokens, channels):
    y = layers.LayerNormalization()(x)
    y = layers.Permute((2, 1))(y)
    y = layers.Dense(tokens * 2, activation="gelu")(y)
    y = layers.Dense(tokens)(y)
    x = layers.Add()([x, layers.Permute((2, 1))(y)])  # token (time) mixing
    y = layers.LayerNormalization()(x)
    y = layers.Dense(channels * 2, activation="gelu")(y)
    return layers.Add()([x, layers.Dense(channels)(y)])  # channel (feature) mixing


class CLSToken(layers.Layer):
    """Learned classification token prepended to the sequence."""

    def build(self, input_shape):
        self.cls = self.add_weight(shape=(1, 1, input_shape[-1]), initializer="zeros", name="cls")

    def call(self, x):
        b = keras.ops.shape(x)[0]
        return keras.ops.concatenate([keras.ops.broadcast_to(self.cls, (b, 1, x.shape[-1])), x], axis=1)


def mlp_mixer(T=SEQ_LEN, F=N_FEATURES, cls_token=False, blocks=2):  # UNSPECIFIED depth
    inp = keras.Input((T, F))
    x = layers.Dense(WIDTH)(inp)
    tokens = T
    if cls_token:
        x, tokens = CLSToken()(x), T + 1
    for _ in range(blocks):
        x = _mixer_block(x, tokens, WIDTH)
    x = layers.LayerNormalization()(x)
    x = layers.Lambda(lambda t: t[:, 0])(x) if cls_token else layers.GlobalAveragePooling1D()(x)
    return _head(x, inp, "mlp_mixer_cls" if cls_token else "mlp_mixer")


ARCHITECTURES = {
    "TCN + attention": tcn_attention,
    "GRU + attention": gru_attention,
    "BiLSTM": bilstm,
    "GRU baseline": gru_baseline,
    "MLP-Mixer (CLS token)": lambda T=SEQ_LEN, F=N_FEATURES: mlp_mixer(T, F, cls_token=True),
    "MLP-Mixer": mlp_mixer,
}


def train_sequence_model(name, X_tr, y_tr, X_val, y_val, epochs=200, batch_size=128, lr=1e-3, patience=20,
                         seed=0, verbose=0):
    """Shared protocol for every Stage-3 model (UNSPECIFIED values: Adam 1e-3,
    batch 128, Huber loss, early stopping on val MAE)."""
    keras.utils.set_random_seed(seed)
    model = ARCHITECTURES[name](X_tr.shape[1], X_tr.shape[2])
    model.compile(keras.optimizers.Adam(lr), loss=keras.losses.Huber(), metrics=["mae"])
    model.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=epochs, batch_size=batch_size, verbose=verbose,
              callbacks=[keras.callbacks.EarlyStopping("val_mae", patience=patience, restore_best_weights=True)])
    return model


def inverse_mae_weights(maes) -> np.ndarray:
    """Ensemble weights proportional to 1 / MAE, normalised to sum to 1."""
    inv = 1.0 / np.asarray(maes, float)
    return inv / inv.sum()


def weighted_ensemble(predictions, weights) -> np.ndarray:
    return np.tensordot(np.asarray(weights, float), np.asarray(predictions, float), axes=1)
