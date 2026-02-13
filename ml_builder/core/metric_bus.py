from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from queue import Empty, Full, Queue
from typing import Any, Dict, Iterable, List, Optional, TypedDict


class MetricEvent(TypedDict):
    metric_id: str
    step: int
    value: float
    timestamp: float


class MetricEventWithStatus(MetricEvent, total=False):
    """Optional fields for training_status overlay (epoch, accuracy, etc.)."""
    epoch: int
    train_loss: float
    val_loss: float
    accuracy: float
    lr: float
    grad_norm: float


@dataclass(frozen=True)
class MetricSubscription:
    """A subscription handle for a single metric_id."""

    metric_id: str
    _queue: Queue
    _bus: "MetricBus"
    _active: bool = True

    def get_nowait(self) -> MetricEvent:
        return self._queue.get_nowait()

    def drain(self, max_items: int | None = None) -> List[MetricEvent]:
        """Drain up to max_items events (non-blocking). If max_items is None, drain all available."""
        items: List[MetricEvent] = []
        if max_items is not None and max_items <= 0:
            return items
        while True:
            if max_items is not None and len(items) >= max_items:
                break
            try:
                items.append(self._queue.get_nowait())
            except Empty:
                break
        return items

    def unsubscribe(self) -> None:
        self._bus.unsubscribe(self)


class MetricBus:
    """Thread-safe pub/sub bus for scalar metric events.

    Training must never block on UI: publish() is non-blocking and may drop events.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._subs: Dict[str, List[Queue]] = {}  # metric_id -> list of subscriber queues

    def subscribe(self, metric_id: str, max_queue: int = 2048) -> MetricSubscription:
        """Subscribe to a metric stream.

        Args:
            metric_id: Metric id to subscribe to
            max_queue: Bounded queue size; when full, events are dropped (acceptable by design)
        """
        q: Queue = Queue(maxsize=max(1, int(max_queue)))
        with self._lock:
            self._subs.setdefault(metric_id, []).append(q)
        return MetricSubscription(metric_id=metric_id, _queue=q, _bus=self)

    def unsubscribe(self, sub: MetricSubscription) -> None:
        with self._lock:
            queues = self._subs.get(sub.metric_id)
            if not queues:
                return
            try:
                queues.remove(sub._queue)
            except ValueError:
                return
            if not queues:
                self._subs.pop(sub.metric_id, None)

    def publish(self, metric_id: str, step: int, value: float, timestamp: Optional[float] = None, **extra: Any) -> None:
        """Publish a metric event (non-blocking). Optional extra fields (epoch, accuracy, etc.) for overlay."""
        ts = time.time() if timestamp is None else float(timestamp)
        event: MetricEvent = {
            "metric_id": str(metric_id),
            "step": int(step),
            "value": float(value),
            "timestamp": ts,
            **{k: v for k, v in extra.items() if v is not None},
        }
        self.publish_event(event)

    def publish_status(
        self,
        step: int,
        epoch: Optional[int] = None,
        train_loss: Optional[float] = None,
        val_loss: Optional[float] = None,
        accuracy: Optional[float] = None,
        lr: Optional[float] = None,
        grad_norm: Optional[float] = None,
    ) -> None:
        """Publish a training_status event for graph overlays (epoch, loss, accuracy, lr). Non-blocking."""
        event: Dict[str, Any] = {
            "metric_id": "training_status",
            "step": int(step),
            "value": 0.0,
            "timestamp": time.time(),
        }
        if epoch is not None:
            event["epoch"] = int(epoch)
        if train_loss is not None:
            event["train_loss"] = float(train_loss)
        if val_loss is not None:
            event["val_loss"] = float(val_loss)
        if accuracy is not None:
            event["accuracy"] = float(accuracy)
        if lr is not None:
            event["lr"] = float(lr)
        if grad_norm is not None:
            event["grad_norm"] = float(grad_norm)
        self.publish_event(event)  # type: ignore[arg-type]

    def publish_event(self, event: MetricEvent) -> None:
        """Publish a pre-built event dict (non-blocking)."""
        with self._lock:
            queues = list(self._subs.get(event["metric_id"], []))
        if not queues:
            return
        for q in queues:
            try:
                q.put_nowait(event)
            except Full:
                # Dropped events are acceptable by design.
                continue

    def metric_ids(self) -> List[str]:
        with self._lock:
            return list(self._subs.keys())


_global_metric_bus: MetricBus | None = None
_global_metric_bus_lock = threading.Lock()


def get_global_metric_bus() -> MetricBus:
    """Global MetricBus singleton for decoupled training/visualization.

    Lives in core so training can publish headlessly.
    """
    global _global_metric_bus
    if _global_metric_bus is not None:
        return _global_metric_bus
    with _global_metric_bus_lock:
        if _global_metric_bus is None:
            _global_metric_bus = MetricBus()
        return _global_metric_bus

