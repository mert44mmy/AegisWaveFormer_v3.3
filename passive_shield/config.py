"""Sinyal, simulasyon, model ve dosya yolu sabitlerini tanimlayan yapilandirma modulu."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
ONNX_DIR = ARTIFACTS_DIR / "onnx"
CHECKPOINTS_DIR = ARTIFACTS_DIR / "checkpoints"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

SIGNAL_CLASSES: List[str] = [
    "ambient_noise",
    "urban_clutter_5g_wifi",
    "commercial_uav_ofdm",
    "fpv_fhss_control",
    "uav_sar_lfm_radar",
    "aircraft_pulse_doppler",
]

CLASS_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(SIGNAL_CLASSES)}
IDX_TO_CLASS: Dict[int, str] = {i: name for i, name in enumerate(SIGNAL_CLASSES)}

BENIGN_CLASS_IDS: Tuple[int, ...] = (0, 1)
THREAT_CLASS_IDS: Tuple[int, ...] = (2, 3, 4, 5)
CRITICAL_RADAR_THREAT_IDS: Tuple[int, ...] = (4, 5)

OOD_CLASS_NAME: str = "unknown_fmcw_jammer_lpi"

SAMPLE_RATE_HZ: float = 2_048_000.0
IQ_LENGTH: int = 1024
STFT_N_FFT: int = 64
STFT_HOP: int = 16
SPEC_FREQ_BINS: int = 64
SPEC_TIME_FRAMES: int = 64

TRAIN_SNR_RANGE_DB: Tuple[float, float] = (-14.0, 18.0)
EVAL_SNR_LEVELS_DB: List[float] = [-15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0]


# This class holds dataset split sizes for training, validation, testing, and OOD evaluation.
@dataclass
class DatasetConfig:
    samples_per_class_train: int = 1800
    samples_per_class_val: int = 350
    samples_per_class_test: int = 420
    ood_test_samples: int = 600
    seed: int = 42


# This class defines training hyperparameters and class loss weights.
@dataclass
class TrainConfig:
    epochs: int = 24
    batch_size: int = 128
    lr: float = 1.5e-3
    weight_decay: float = 2e-4
    patience: int = 7
    label_smoothing: float = 0.03
    class_weights: List[float] = field(default_factory=lambda: [1.18, 1.25, 1.10, 1.10, 1.20, 1.20])
    seed: int = 42


# This class stores 4x4 km city scenario geometry and passive receiver/transmitter coordinates.
@dataclass
class CitySimConfig:
    city_size_m: float = 4000.0
    dt_s: float = 0.5
    num_steps: int = 60
    rx_positions_m: List[Tuple[float, float]] = field(
        default_factory=lambda: [
            (250.0, 250.0),
            (3750.0, 300.0),
            (3700.0, 3750.0),
            (300.0, 3700.0),
        ]
    )
    ioo_position_m: Tuple[float, float] = (500.0, 2000.0)
    ioo_carrier_hz: float = 650e6
    pcl_rx_index: int = 1
    seed: int = 101
