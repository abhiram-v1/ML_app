"""Real-time resource monitoring strip (CPU, GPU, VRAM, RAM) for pipeline toolbars."""

from __future__ import annotations

import os
from typing import Any, List, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ..core.config_manager import get_global_config_manager
from ..core.resource_sampler import get_global_resource_sampler

# Get CPU core count once at module load
_CPU_COUNT = os.cpu_count() or 1

try:
    import pyqtgraph as pg
    pg.setConfigOptions(antialias=True)
except ImportError:
    pg = None

STRIP_HEIGHT = 50
PLOT_MIN_WIDTH = 120
DARK_BG = "#1e1e1e"
DARK_PLOT_BG = "#252526"
FOREGROUND = "#cccccc"
GRID_COLOR = "#3e3e42"
LABEL_COLOR = "#888888"
CURVE_CPU = "#4ec9b0"
CURVE_GPU = "#dcdcaa"
CURVE_VRAM = "#c586c0"
CURVE_RAM = "#569cd6"


class MiniPlotWidget(QWidget):
    """A compact plot widget with label and real-time line graph."""

    def __init__(self, title: str, color: str, unit: str = "%", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._title = title
        self._color = color
        self._unit = unit
        self._current_value = 0.0

        self.setMinimumWidth(PLOT_MIN_WIDTH)
        self.setFixedHeight(STRIP_HEIGHT)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(0)

        # Header with title and current value
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(4)

        self._label = QLabel(title)
        self._label.setStyleSheet(f"color: {color}; font-size: 10px; font-weight: bold;")
        header.addWidget(self._label)

        self._value_label = QLabel("0" + unit)
        self._value_label.setStyleSheet(f"color: {FOREGROUND}; font-size: 10px;")
        self._value_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        header.addWidget(self._value_label)

        layout.addLayout(header)

        # Plot widget
        if pg is not None:
            self._plot = pg.PlotWidget(background=DARK_PLOT_BG)
            self._plot.setFixedHeight(STRIP_HEIGHT - 16)
            self._plot.setMouseEnabled(False, False)
            self._plot.hideButtons()
            self._plot.setMenuEnabled(False)

            pi = self._plot.getPlotItem()
            pi.hideAxis("left")
            pi.hideAxis("bottom")
            pi.setContentsMargins(0, 0, 0, 0)
            pi.getViewBox().setBackgroundColor(DARK_PLOT_BG)

            # Create the curve
            self._curve = self._plot.plot(pen=pg.mkPen(color, width=2))

            # Persistent zero-baseline for fill (reused on every update)
            self._zero_curve = pg.PlotDataItem([0], [0])

            # Fill under curve for visual effect
            self._fill = pg.FillBetweenItem(self._curve, self._zero_curve, brush=pg.mkBrush(color + "40"))
            self._plot.addItem(self._fill)

            # Set fixed Y-axis range for percentage metrics (0-100%)
            if unit == "%":
                self._plot.setYRange(0, 100, padding=0)

            layout.addWidget(self._plot)
        else:
            self._plot = None
            self._curve = None
            self._zero_curve = None
            self._fill = None
            placeholder = QLabel("N/A")
            placeholder.setStyleSheet(f"color: {LABEL_COLOR}; font-size: 9px;")
            placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(placeholder)

        self.setStyleSheet(f"""
            QWidget {{
                background-color: {DARK_PLOT_BG};
                border: 1px solid {GRID_COLOR};
                border-radius: 4px;
            }}
        """)

    def update_data(self, history: List[float], current: float) -> None:
        """Update the plot with new history data."""
        self._current_value = current

        # Update value label
        if self._unit == "%":
            self._value_label.setText(f"{current:.0f}%")
        else:
            if current >= 1024:
                self._value_label.setText(f"{current/1024:.1f} GB")
            else:
                self._value_label.setText(f"{current:.0f} MB")

        # Update plot
        if self._curve is not None and history:
            n = len(history)
            x = list(range(n))
            self._curve.setData(x, history)

            # Update fill by reusing persistent zero baseline
            if self._fill is not None and self._zero_curve is not None:
                self._zero_curve.setData(x, [0] * n)
                self._fill.setCurves(self._curve, self._zero_curve)


class ResourceMonitorStrip(QWidget):
    """Horizontal strip of four compact real-time graphs: CPU, GPU, VRAM, RAM."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(STRIP_HEIGHT)
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(8, 0, 8, 0)
        self._layout.setSpacing(8)

        self._plots: List[MiniPlotWidget] = []
        self._keys = ["cpu", "gpu", "vram", "ram"]

        if pg is None:
            no_pg = QLabel("pyqtgraph not available")
            no_pg.setStyleSheet(f"color: {FOREGROUND}; font-size: 10px;")
            self._layout.addWidget(no_pg)
            return

        # CPU shows core count context, others are straightforward
        cpu_title = f"CPU (1/{_CPU_COUNT})"
        configs = [
            (cpu_title, CURVE_CPU, "%", f"CPU usage per core (max 100% = 1 of {_CPU_COUNT} cores)"),
            ("GPU", CURVE_GPU, "%", "GPU utilization"),
            ("VRAM", CURVE_VRAM, "MB", "GPU memory used by this app"),
            ("RAM", CURVE_RAM, "MB", "System memory used by this app"),
        ]

        for title, color, unit, tooltip in configs:
            plot = MiniPlotWidget(title, color, unit)
            plot.setToolTip(tooltip)
            self._plots.append(plot)
            self._layout.addWidget(plot, 1)

        self._apply_visibility()

        sampler = get_global_resource_sampler()
        if sampler is not None:
            sampler.metrics_updated.connect(self._on_metrics_updated)

    def _apply_visibility(self) -> None:
        cm = get_global_config_manager()
        if cm is None:
            return
        
        # Check if GPU monitoring is actually available (NVIDIA GPU + pynvml)
        sampler = get_global_resource_sampler()
        gpu_available = sampler.gpu_available() if sampler else False
        
        flags = [
            cm.get_monitor_cpu(),
            cm.get_monitor_gpu() and gpu_available,  # Hide if no GPU
            cm.get_monitor_vram() and gpu_available,  # Hide if no GPU
            cm.get_monitor_ram(),
        ]
        for plot, show in zip(self._plots, flags):
            plot.setVisible(show)

    def _on_metrics_updated(
        self,
        cpu_pct: float,
        gpu_pct: float,
        vram_mb: float,
        ram_mb: float,
        cpu_hist: list,
        gpu_hist: list,
        vram_hist: list,
        ram_hist: list,
    ) -> None:
        # Note: Visibility is only updated via refresh_visibility(), not on
        # every metrics tick — calling _apply_visibility() here was slow
        # because it calls sampler.gpu_available() -> _init_nvml() each time.
        if not self._plots:
            return

        data = [
            (cpu_hist, cpu_pct),
            (gpu_hist, gpu_pct),
            (vram_hist, vram_mb),
            (ram_hist, ram_mb),
        ]

        for plot, (hist, current) in zip(self._plots, data):
            plot.update_data(hist, current)

        # Tooltip with detailed info
        cm = get_global_config_manager()
        if cm is None:
            return
        
        sampler = get_global_resource_sampler()
        gpu_available = sampler.gpu_available() if sampler else False
        
        tt = []
        if cm.get_monitor_cpu():
            # Show cores equivalent for CPU
            cores_used = cpu_pct / 100.0
            tt.append(f"CPU: {cpu_pct:.1f}% (~{cores_used:.1f}/{_CPU_COUNT} cores)")
        if cm.get_monitor_gpu() and gpu_available:
            tt.append(f"GPU: {gpu_pct:.1f}%")
        if cm.get_monitor_vram() and gpu_available:
            tt.append(f"VRAM: {vram_mb:.1f} MB")
        if cm.get_monitor_ram():
            tt.append(f"RAM: {ram_mb:.1f} MB")
        self.setToolTip(" | ".join(tt) if tt else "")

    def refresh_visibility(self) -> None:
        """Call when Settings change toggles; re-read config and show/hide plots."""
        self._apply_visibility()

    def pause(self) -> None:
        """Pause updates (disconnect from sampler). Used when tab goes dormant."""
        from ..core.resource_sampler import get_global_resource_sampler
        sampler = get_global_resource_sampler()
        if sampler is None:
            return
        try:
            sampler.metrics_updated.disconnect(self._on_metrics_updated)
        except RuntimeError:
            pass

    def resume(self) -> None:
        """Resume updates (reconnect to sampler). Used when tab becomes active."""
        from ..core.resource_sampler import get_global_resource_sampler
        sampler = get_global_resource_sampler()
        if sampler is None:
            return
        try:
            sampler.metrics_updated.connect(self._on_metrics_updated)
        except RuntimeError:
            pass

    def set_training_mode(self, training: bool) -> None:
        """Slow down or restore the resource sampler interval during training."""
        from ..core.resource_sampler import get_global_resource_sampler
        sampler = get_global_resource_sampler()
        if sampler is None:
            return
        if training:
            sampler._timer.setInterval(2000)  # 0.5 Hz during training
        else:
            sampler._timer.setInterval(sampler._interval_ms)  # restore default
