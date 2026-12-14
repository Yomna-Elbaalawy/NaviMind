"""
Training (thesis 3.8.4 and 3.8.6): masked pretraining of the temporal backbone,
supervised multi-task fine-tuning with on-the-fly augmentation and a cosine
schedule with warm-up, and test-time augmentation for inference.
"""

from __future__ import annotations

import math

import keras
import numpy as np

from .config import ModelConfig, PretrainConfig, TrainConfig
from .models.hybrid import build_hybrid, build_pretrainer, compile_hybrid, transfer_backbone


class Augmenter:
    """The four BLE failure modes of 3.8.6, applied to standardized inputs."""

    def __init__(self, cfg: TrainConfig, rssi_index: int, absent_node: np.ndarray, scale: float = 1.0, seed=None):
        self.cfg, self.ri, self.absent, self.scale = cfg, rssi_index, absent_node, scale
        self.rng = np.random.default_rng(seed)

    def __call__(self, X, G):
        c, s, rng = self.cfg, self.scale, self.rng
        X, G = X.copy(), G.copy()
        ids = X[..., 0].copy()
        X[..., self.ri] += rng.normal(0, c.rssi_noise_std * s, X[..., self.ri].shape)
        X[..., 1:] += rng.normal(0, c.feature_noise_std * s, X[..., 1:].shape)
        X[..., 0] = ids
        drop = rng.random(X.shape[:2]) < c.timestep_drop_prob * s
        X[drop] = 0.0  # whole observation lost; beacon id 0 = padding
        G[..., 1:] += rng.normal(0, c.graph_noise_std * s, G[..., 1:].shape)
        gone = (rng.random(G.shape[:2]) < c.presence_drop_prob * s) & (G[..., 0] > 0.5)
        gone[:, 0] = False  # the padding node is never "heard"
        G[gone] = self.absent
        return X, G


class SupervisedData(keras.utils.PyDataset):
    def __init__(self, X, G, y_std, floor, batch_size, augmenter=None, shuffle=True, seed=0, **kw):
        super().__init__(**kw)
        self.X, self.G, self.y, self.f = X, G, y_std.astype("float32"), floor.astype("float32")
        self.bs, self.aug, self.shuffle = batch_size, augmenter, shuffle
        self.rng = np.random.default_rng(seed)
        self.idx = np.arange(len(X))
        self.on_epoch_end()

    def __len__(self):
        return math.ceil(len(self.X) / self.bs)

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.idx)

    def __getitem__(self, i):
        b = self.idx[i * self.bs:(i + 1) * self.bs]
        X, G = self.X[b], self.G[b]
        if self.aug is not None:
            X, G = self.aug(X, G)
        return ({"sequence": X, "graph": G}, {"y_output": self.y[b][:, None], "floor_output": self.f[b][:, None]})


def cosine_with_warmup(base_lr, min_lr, warmup, total):
    """Linear warm-up from 0 to base_lr, then cosine decay to min_lr (3.8.6)."""
    def schedule(epoch, lr=None):
        if epoch < warmup:
            return base_lr * (epoch + 1) / warmup
        progress = (epoch - warmup) / max(1, total - warmup)
        return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * min(progress, 1.0)))
    return schedule


# ── Pretraining (3.8.4) ──────────────────────────────────────────────────────
def mask_sequences(X, ratio, rng):
    """Zero ~ratio of the values; the beacon id column is never masked."""
    mask = rng.random(X.shape) < ratio
    mask[..., 0] = False
    Xm = X.copy()
    Xm[mask] = 0.0
    return Xm, mask.astype("float32")


def masked_mse(y_true, y_pred):
    n = y_pred.shape[-1]
    target, mask = y_true[..., :n], y_true[..., n:]
    return keras.ops.sum(mask * (target - y_pred) ** 2) / keras.ops.maximum(keras.ops.sum(mask), 1.0)


def pretrain(X_unlabelled, model_cfg: ModelConfig, cfg: PretrainConfig, n_beacon_ids=7, seed=0, verbose=0,
             epochs=None):
    rng = np.random.default_rng(seed)
    n_val = max(1, int(len(X_unlabelled) * cfg.val_fraction))
    perm = rng.permutation(len(X_unlabelled))
    Xv, Xt = X_unlabelled[perm[:n_val]], X_unlabelled[perm[n_val:]]
    model = build_pretrainer(X_unlabelled.shape[1], X_unlabelled.shape[2], model_cfg, n_beacon_ids,
                             cfg.reconstruction_units)
    model.compile(optimizer=keras.optimizers.Adam(cfg.lr), loss=masked_mse)
    Xvm, Mv = mask_sequences(Xv, cfg.mask_ratio, rng)
    best, best_w, wait, history = np.inf, None, 0, []
    for epoch in range(epochs or cfg.epochs):  # fresh random mask every epoch
        Xtm, Mt = mask_sequences(Xt, cfg.mask_ratio, rng)
        model.fit(Xtm, np.concatenate([Xt, Mt], -1), batch_size=128, epochs=1, verbose=verbose)
        val = float(model.evaluate(Xvm, np.concatenate([Xv, Mv], -1), verbose=0))
        history.append(val)
        if val < best:
            best, best_w, wait = val, model.get_weights(), 0
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    model.set_weights(best_w)
    return model, history


# ── Supervised training (3.8.5 - 3.8.6) ──────────────────────────────────────
def train_hybrid(train, val, normalizer, model_cfg: ModelConfig, cfg: TrainConfig, pretrainer=None,
                 n_beacon_ids=7, checkpoint=None, epochs=None, seed=0, verbose=0):
    """train / val: normalized SequenceSets. Returns (model, history)."""
    keras.utils.set_random_seed(seed)
    model = build_hybrid(train.X.shape[1], train.X.shape[2], model_cfg, n_beacon_ids)
    if pretrainer is not None:
        transfer_backbone(pretrainer, model)
    opt = keras.optimizers.Adam(cfg.base_lr, clipnorm=cfg.clipnorm)
    compile_hybrid(model, model_cfg, opt)
    absent = (-normalizer.graph_mean / normalizer.graph_std).astype("float32")
    absent[0] = 0.0
    aug = Augmenter(cfg, train.feature_names.index("rssi"), absent, seed=seed)
    data = SupervisedData(train.X, train.G, normalizer.y_to_std(train.y), train.floor, cfg.batch_size, aug, seed=seed)
    vdata = ({"sequence": val.X, "graph": val.G},
             {"y_output": normalizer.y_to_std(val.y)[:, None].astype("float32"),
              "floor_output": val.floor[:, None].astype("float32")})
    total = epochs or cfg.max_epochs
    callbacks = [
        keras.callbacks.LearningRateScheduler(cosine_with_warmup(cfg.base_lr, cfg.min_lr, cfg.warmup_epochs, total)),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=cfg.patience, restore_best_weights=True),
    ]
    if checkpoint:
        callbacks.append(keras.callbacks.ModelCheckpoint(checkpoint, monitor="val_loss", save_best_only=True))
    hist = model.fit(data, validation_data=vdata, epochs=total, callbacks=callbacks, verbose=verbose)
    return model, hist.history


def predict(model, X, G, normalizer):
    out = model.predict({"sequence": X, "graph": G}, verbose=0, batch_size=1024)
    return normalizer.y_to_m(out["y_output"][:, 0]), out["floor_output"][:, 0]


def predict_tta(model, X, G, normalizer, cfg: TrainConfig, passes=20, seed=0, scale=0.5):
    """1 clean + (passes - 1) lightly perturbed predictions; median (3.8.7)."""
    absent = (-normalizer.graph_mean / normalizer.graph_std).astype("float32")
    absent[0] = 0.0
    aug = Augmenter(cfg, normalizer.feature_names.index("rssi"), absent, scale=scale, seed=seed)
    ys, fs = [], []
    for i in range(passes):
        Xi, Gi = (X, G) if i == 0 else aug(X, G)
        y, f = predict(model, Xi, Gi, normalizer)
        ys.append(y)
        fs.append(f)
    return np.median(ys, 0), np.median(fs, 0)
