"""GPU scan for CUDA/PyTorch. Used by Edit menu Scan for GPU and DL training."""

from __future__ import annotations

from typing import Tuple

from PySide6.QtCore import QObject, QRunnable, Signal


def run_gpu_scan() -> Tuple[bool, str]:
    """
    Detect CUDA GPU via PyTorch.

    Returns:
        (True, device_name) if CUDA is available, else (False, "").
    """
    try:
        import torch
    except Exception:
        return False, ""

    try:
        if not torch.cuda.is_available():
            return False, ""
        name = torch.cuda.get_device_name(0)
        return True, name.strip() if name else "CUDA"
    except Exception:
        return False, ""


class GPUScanSignals(QObject):
    """Signals for GPUScanWorker."""

    finished = Signal(bool, str)  # success, device_name


class GPUScanWorker(QRunnable):
    """Background worker that runs run_gpu_scan and emits finished(success, name)."""

    def __init__(self) -> None:
        super().__init__()
        self.signals = GPUScanSignals()

    def run(self) -> None:
        ok, name = run_gpu_scan()
        self.signals.finished.emit(ok, name)
