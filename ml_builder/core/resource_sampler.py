"""Real-time resource sampling (CPU, GPU, VRAM, RAM) for the resource monitor strip."""

from __future__ import annotations

import os
import sys
from collections import deque
from typing import Deque, List, Optional, Tuple

from PySide6.QtCore import QObject, QTimer, Signal

try:
    import psutil
except ImportError:
    psutil = None

_NVML_AVAILABLE = False


def _init_nvml() -> bool:
    global _NVML_AVAILABLE
    if _NVML_AVAILABLE:
        return True
    try:
        import pynvml
        pynvml.nvmlInit()
        _NVML_AVAILABLE = pynvml.nvmlDeviceGetCount() > 0
        return _NVML_AVAILABLE
    except Exception:
        return False


def _shutdown_nvml() -> None:
    global _NVML_AVAILABLE
    if not _NVML_AVAILABLE:
        return
    try:
        import pynvml
        pynvml.nvmlShutdown()
    except Exception:
        pass
    _NVML_AVAILABLE = False


def _sample_gpu_vram(pid: int) -> float:
    """Per-process GPU VRAM in MB. Uses PyTorch's CUDA memory API (reliable on Windows).
    Falls back to NVML per-process if torch unavailable, then device-wide as last resort."""
    # Primary: PyTorch CUDA memory (accurate per-process, works on Windows).
    # Only consult torch if it is already loaded — importing it here would
    # block the GUI thread for seconds on the first timer tick, and a process
    # that never imported torch cannot have torch-allocated VRAM anyway.
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_available():
                # memory_allocated = actual tensor memory used by this process
                allocated = torch.cuda.memory_allocated()
                if allocated > 0:
                    return allocated / (1024 * 1024)
        except Exception:
            pass

    # Fallback 1: NVML per-process (works on Linux, usually 0 on Windows WDDM)
    if _init_nvml():
        try:
            import pynvml
            total_mb = 0.0
            n = pynvml.nvmlDeviceGetCount()
            for i in range(n):
                h = pynvml.nvmlDeviceGetHandleByIndex(i)
                procs = pynvml.nvmlDeviceGetComputeRunningProcesses(h)
                for p in procs:
                    if p.pid != pid:
                        continue
                    v = getattr(p, "usedGpuMemory", 0) or 0
                    if isinstance(v, (int, float)) and 0 < v < 2**60:
                        total_mb += v / (1024 * 1024)
            if total_mb > 0:
                return total_mb
        except Exception:
            pass

    # If both fail, return 0 (no per-process data available)
    return 0.0


def _sample_gpu_util() -> float:
    """Device-wide GPU utilization % (0–100). Raw instantaneous reading from NVML."""
    if not _init_nvml():
        return 0.0
    try:
        import pynvml
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        r = pynvml.nvmlDeviceGetUtilizationRates(h)
        return float(r.gpu)
    except Exception:
        return 0.0


# Number of GPU samples to average (matches Task Manager's ~1–2 s averaging window at 500 ms interval)
_GPU_AVG_WINDOW = 4
_gpu_raw_samples: Deque[float] = deque(maxlen=_GPU_AVG_WINDOW)


def _sample_gpu_util_smoothed() -> float:
    """GPU utilization % smoothed over last few samples to align with Task Manager display."""
    raw = _sample_gpu_util()
    _gpu_raw_samples.append(raw)
    if not _gpu_raw_samples:
        return 0.0
    return sum(_gpu_raw_samples) / len(_gpu_raw_samples)


class ResourceSampler(QObject):
    """Timer-driven sampler for CPU, GPU, VRAM, RAM. Emits metrics_updated with latest + history."""

    metrics_updated = Signal(float, float, float, float, list, list, list, list)
    # cpu_pct, gpu_pct, vram_mb, ram_mb, cpu_hist, gpu_hist, vram_hist, ram_hist

    def __init__(self, interval_ms: int = 500, history_size: int = 120, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._interval_ms = max(200, interval_ms)
        self._history_size = max(60, history_size)
        self._pid = os.getpid()
        self._proc: Optional["psutil.Process"] = None
        if psutil:
            try:
                self._proc = psutil.Process(self._pid)
            except Exception:
                pass

        self._cpu: Deque[float] = deque(maxlen=self._history_size)
        self._gpu: Deque[float] = deque(maxlen=self._history_size)
        self._vram: Deque[float] = deque(maxlen=self._history_size)
        self._ram: Deque[float] = deque(maxlen=self._history_size)

        self._timer = QTimer(self)
        self._timer.setInterval(self._interval_ms)
        self._timer.timeout.connect(self._sample)

    def start(self) -> None:
        self._timer.start()
        self._sample()

    def stop(self) -> None:
        self._timer.stop()

    def is_running(self) -> bool:
        return self._timer.isActive()

    def _sample(self) -> None:
        cpu_pct = 0.0
        ram_mb = 0.0
        if psutil and self._proc is not None:
            try:
                # cpu_percent() returns usage across all cores (can exceed 100% on multi-core)
                # Cap at 100% for display purposes - high multi-core usage shows as 100%
                raw_cpu = self._proc.cpu_percent(interval=None)
                if raw_cpu is None:
                    raw_cpu = 0.0
                cpu_pct = min(100.0, raw_cpu)
                rss = self._proc.memory_info().rss
                ram_mb = rss / (1024 * 1024)
            except Exception:
                pass

        # Only sample GPU metrics if an NVIDIA GPU was detected.
        # Avoids calling _init_nvml() and `import torch` every 500ms on CPU-only systems.
        if _NVML_AVAILABLE:
            gpu_pct = _sample_gpu_util_smoothed()
            vram_mb = _sample_gpu_vram(self._pid)
        else:
            gpu_pct = 0.0
            vram_mb = 0.0

        self._cpu.append(cpu_pct)
        self._gpu.append(gpu_pct)
        self._vram.append(vram_mb)
        self._ram.append(ram_mb)

        cpu_hist = list(self._cpu)
        gpu_hist = list(self._gpu)
        vram_hist = list(self._vram)
        ram_hist = list(self._ram)

        self.metrics_updated.emit(
            cpu_pct, gpu_pct, vram_mb, ram_mb,
            cpu_hist, gpu_hist, vram_hist, ram_hist,
        )

    def get_latest(self) -> Tuple[float, float, float, float]:
        """Return (cpu_pct, gpu_pct, vram_mb, ram_mb)."""
        c = self._cpu[-1] if self._cpu else 0.0
        g = self._gpu[-1] if self._gpu else 0.0
        v = self._vram[-1] if self._vram else 0.0
        r = self._ram[-1] if self._ram else 0.0
        return (c, g, v, r)

    def get_history(self) -> Tuple[List[float], List[float], List[float], List[float]]:
        return (list(self._cpu), list(self._gpu), list(self._vram), list(self._ram))

    def gpu_available(self) -> bool:
        return _init_nvml()


def shutdown_resource_sampler() -> None:
    _shutdown_nvml()


_global_sampler: Optional[ResourceSampler] = None


def set_global_resource_sampler(sampler: Optional[ResourceSampler]) -> None:
    global _global_sampler
    _global_sampler = sampler


def get_global_resource_sampler() -> Optional[ResourceSampler]:
    return _global_sampler
