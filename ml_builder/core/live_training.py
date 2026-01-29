from __future__ import annotations

import threading
from dataclasses import dataclass, replace
from typing import Optional, Tuple


@dataclass(frozen=True)
class LiveTrainingConfig:
    """Thread-safe, UI-updatable config for human-in-the-loop training.

    Default is disabled so training behavior is unchanged until UI opts in.
    """

    enabled: bool = False

    # Allowed mid-training adjustments (per requirements)
    learning_rate: Optional[float] = None
    optimizer: Optional[str] = None  # "sgd" | "adam" | "adamw" | "rmsprop" (existing supports rmsprop)
    weight_decay: Optional[float] = None  # L2 regularization

    # Optimizer hyperparams (used depending on optimizer)
    momentum: Optional[float] = None  # SGD/RMSprop
    betas: Optional[Tuple[float, float]] = None  # Adam/AdamW
    eps: Optional[float] = None  # Adam/AdamW/RMSprop

    # Gradient clipping
    grad_clip_enabled: Optional[bool] = None
    grad_clip_mode: Optional[str] = None  # "norm" | "value"
    grad_clip_value: Optional[float] = None

    # Mixed precision / loss scaling
    amp_enabled: Optional[bool] = None
    loss_scale: Optional[float] = None

    # LR scheduler (optional)
    lr_schedule: Optional[str] = None  # "none" | "step" | "exponential"
    step_size: Optional[int] = None  # StepLR
    gamma: Optional[float] = None  # StepLR/ExponentialLR

    # Batch size (apply at epoch boundary)
    batch_size: Optional[int] = None
    
    # Additional regularization (safe to adjust mid-training)
    l1: Optional[float] = None  # L1 regularization strength
    dropout_rate: Optional[float] = None  # Dropout rate (applied during forward pass)


class LiveTrainingController:
    """Mutable holder for LiveTrainingConfig with atomic snapshot reads."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cfg = LiveTrainingConfig()

    def snapshot(self) -> LiveTrainingConfig:
        with self._lock:
            return self._cfg

    def set_config(self, cfg: LiveTrainingConfig) -> None:
        with self._lock:
            self._cfg = cfg

    def update(self, **kwargs) -> LiveTrainingConfig:
        """Update selected fields and return new config."""
        with self._lock:
            self._cfg = replace(self._cfg, **kwargs)
            return self._cfg


_global_live_training: LiveTrainingController | None = None
_global_live_training_lock = threading.Lock()


def get_global_live_training_controller() -> LiveTrainingController:
    global _global_live_training
    if _global_live_training is not None:
        return _global_live_training
    with _global_live_training_lock:
        if _global_live_training is None:
            _global_live_training = LiveTrainingController()
        return _global_live_training

