from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional

from .metric_bus import MetricBus


@dataclass
class MetricNode:
    """Blueprint-defined metric node interface (headless)."""

    id: str
    enabled: bool = True
    bus: Optional[MetricBus] = None

    def on_step(self, step: int, context: dict) -> None:  # noqa: ARG002
        """Process a training step and optionally emit a scalar metric."""
        return

    def emit(self, step: int, value: float) -> None:
        if not self.enabled or self.bus is None:
            return
        self.bus.publish(metric_id=self.id, step=step, value=value)


class TrainingLossMetricNode(MetricNode):
    """Emits training loss with throttling (every N steps, default 5).
    
    Throttling reduces metric bus congestion and visualization overhead
    while maintaining smooth graph updates.
    """

    def __init__(
        self,
        bus: MetricBus,
        enabled: bool = True,
        metric_id: str = "training_loss",
        every_n_steps: int = 5,  # Throttle: emit every 5 steps for smoother graphs
    ) -> None:
        super().__init__(id=metric_id, enabled=enabled, bus=bus)
        self.every_n_steps = max(1, int(every_n_steps))

    def on_step(self, step: int, context: dict) -> None:
        if not self.enabled:
            return
        # Throttle emission to reduce message flooding
        if step > 0 and (step % self.every_n_steps) != 0:
            return
        loss = context.get("training_loss")
        if loss is None:
            return
        try:
            self.emit(step, float(loss))
        except Exception:
            return


class ValidationLossMetricNode(MetricNode):
    """Emits validation loss every N steps (default configured by training integration)."""

    def __init__(
        self,
        bus: MetricBus,
        every_n_steps: int,
        enabled: bool = True,
        metric_id: str = "validation_loss",
    ) -> None:
        super().__init__(id=metric_id, enabled=enabled, bus=bus)
        self.every_n_steps = max(1, int(every_n_steps))

    def on_step(self, step: int, context: dict) -> None:
        if not self.enabled:
            return
        if (step % self.every_n_steps) != 0:
            return
        val_loss = context.get("validation_loss")
        if val_loss is None:
            return
        try:
            self.emit(step, float(val_loss))
        except Exception:
            return


class GradientNormMetricNode(MetricNode):
    """Emits global L2 norm of gradients with throttling.

    Training integration can supply either:
    - context["gradient_norm"] as a precomputed float, OR
    - context["grads"] as an iterable of gradient tensors/arrays supporting .detach().float()/.norm()
      or numpy-like arrays.
      
    Throttling (default every 10 steps) reduces overhead since gradient norm 
    typically changes more slowly than loss.
    """

    def __init__(
        self,
        bus: MetricBus,
        enabled: bool = True,
        metric_id: str = "gradient_norm",
        every_n_steps: int = 10,  # Throttle: emit every 10 steps
    ) -> None:
        super().__init__(id=metric_id, enabled=enabled, bus=bus)
        self.every_n_steps = max(1, int(every_n_steps))

    def on_step(self, step: int, context: dict) -> None:
        if not self.enabled:
            return
        # Throttle emission to reduce message flooding
        if step > 0 and (step % self.every_n_steps) != 0:
            return
        if "gradient_norm" in context and context["gradient_norm"] is not None:
            try:
                self.emit(step, float(context["gradient_norm"]))
            except Exception:
                return
            return

        grads = context.get("grads")
        if grads is None:
            return

        # Conservative, dependency-free L2 norm aggregation.
        # Prefer training integration to provide a precomputed float for performance.
        try:
            total_sq = 0.0
            for g in grads:
                if g is None:
                    continue
                # Torch-like tensor path
                if hasattr(g, "detach") and hasattr(g, "float") and hasattr(g, "norm"):
                    n = float(g.detach().float().norm(2).item())
                # Numpy-like path
                elif hasattr(g, "__array__"):
                    import numpy as np  # local import to keep core lightweight

                    arr = np.asarray(g, dtype=float)
                    n = float(np.linalg.norm(arr))
                else:
                    # Last resort: try float conversion (may fail)
                    n = float(g)
                total_sq += n * n
            if total_sq > 0.0:
                self.emit(step, math.sqrt(total_sq))
        except Exception:
            return

