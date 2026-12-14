"""
Every constant here comes from Chapter 3 of the thesis, with the section or
table it was taken from. Values marked ``UNSPECIFIED`` are not given in the
thesis; they were chosen for this reimplementation and are listed in
docs/SPEC_TRACEABILITY.md so they can be replaced by the team's real values.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# ── Data schema (3.6.1, Table 3.4) ───────────────────────────────────────────
RAW_COLUMNS = [
    "fingerprintId", "sessionId", "x", "y", "floorLevel", "windowIndex", "beaconUid",
    "rssi", "capturedAt", "gyroX", "gyroY", "gyroZ", "accelX", "accelY", "accelZ",
    "userAccelX", "userAccelY", "userAccelZ", "magX", "magY", "magZ", "pitch", "roll",
    "yaw", "pressure", "relativeAltitude",
]  # 26 columns
IMU_COLUMNS = [
    "gyroX", "gyroY", "gyroZ", "accelX", "accelY", "accelZ",
    "userAccelX", "userAccelY", "userAccelZ", "magX", "magY", "magZ",
    "pitch", "roll", "yaw",
]  # 15 channels
DROPPED_COLUMNS = ["pressure", "relativeAltitude"]  # 3.7.1 step 1
RECORDING_WINDOW_KEYS = ["sessionId", "fingerprintId", "windowIndex"]  # 3.6.2
SPLIT_GROUP_KEYS = ["sessionId", "fingerprintId"]  # 3.6.3
FLOORS = (3, 4)  # 3.2.1, mapped to classes 0 / 1 (3.7.1 step 6)
CORRIDOR_LENGTH_M = 93.0  # 3.2.1
N_BEACONS = 6  # 3.6.1: integer ids 1..6, 0 = padding / unknown
PADDING_BEACON_ID = 0

# Published sessions (Table 3.4). Used only to check a real dataset is complete.
EXPECTED_SESSIONS = {
    "adham_floor3": 18_166, "adham_floor4": 12_180,
    "basel_floor3": 18_082, "basel_floor4": 15_730,
    "remon_floor3": 22_020, "remon_floor4": 21_038,
}

# ── Feature engineering (3.7.2) ──────────────────────────────────────────────
RSSI_NORM_OFFSET = 100.0  # rssi_norm = (RSSI + 100) / 60
RSSI_NORM_SCALE = 60.0
TX_POWER_DBM = -59.0  # log-distance model
PATH_LOSS_EXPONENT = 2.0
MAX_DISTANCE_M = 500.0


@dataclass
class SequenceConfig:
    length: int = 5  # T = 5 (3.6.2)
    stride: int = 1
    min_unique_beacons: int = 3  # quality filter (3.6.2)
    split: tuple = (0.70, 0.15, 0.15)  # 3.6.3
    seed: int = 42  # UNSPECIFIED


@dataclass
class ModelConfig:  # 3.8.2 - 3.8.5, Table 3.6
    beacon_embedding_dim: int = 16
    d_model: int = 128
    spatial_dropout: float = 0.15
    n_blocks: int = 4
    n_heads: int = 8
    key_dim: int = 16
    ffn_dim: int = 256
    temporal_dropout: float = 0.15
    graph_nodes: int = 7
    graph_node_features: int = 6
    graph_dim: int = 64
    graph_blocks: int = 2
    graph_heads: int = 4
    graph_ffn_dim: int = 128  # UNSPECIFIED
    graph_dropout: float = 0.10
    fusion_units: tuple = (256, 128)
    fusion_dropout: tuple = (0.35, 0.25)
    regression_units: tuple = (256, 128, 64)
    floor_units: int = 64
    loss_weight_y: float = 1.0
    loss_weight_floor: float = 0.05
    logcosh_clip: float = 50.0


@dataclass
class TrainConfig:  # 3.8.6, Table 3.6
    batch_size: int = 128
    max_epochs: int = 400
    patience: int = 35
    base_lr: float = 1.5e-4
    min_lr: float = 1e-6
    warmup_epochs: int = 10
    clipnorm: float = 1.0
    # Augmentation (3.8.6). Probabilities are from the thesis; noise sizes are not.
    timestep_drop_prob: float = 0.12
    presence_drop_prob: float = 0.05
    rssi_noise_std: float = 0.1  # UNSPECIFIED (standardized units)
    feature_noise_std: float = 0.02  # UNSPECIFIED
    graph_noise_std: float = 0.02  # UNSPECIFIED


@dataclass
class PretrainConfig:  # 3.8.4, Table 3.6
    epochs: int = 50
    mask_ratio: float = 0.15
    lr: float = 1e-4
    val_fraction: float = 0.10
    patience: int = 5  # UNSPECIFIED
    reconstruction_units: int = 256


@dataclass
class PostConfig:  # 3.8.7, Table 3.6
    tta_passes: int = 20
    knn_k: int = 5
    mad_z: float = 3.0
    mad_window: int = 7  # UNSPECIFIED
    clamp_tolerance_m: float = 1.0  # "small tolerance": UNSPECIFIED value
    knn_fallback_m: float = 10.0
    kalman_q_grid: tuple = (0.01, 0.05, 0.1, 0.5, 1.0, 2.0)  # grid UNSPECIFIED;
    kalman_r_grid: tuple = (0.1, 0.5, 1.0, 2.0, 5.0)  # thesis selected Q=0.5, R=1.0
    blend_grid: tuple = tuple(i / 10 for i in range(11))  # UNSPECIFIED


@dataclass
class Config:
    sequence: SequenceConfig = field(default_factory=SequenceConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    pretrain: PretrainConfig = field(default_factory=PretrainConfig)
    post: PostConfig = field(default_factory=PostConfig)
