from __future__ import annotations

from typing import Any, Dict, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    QComboBox,
    QFrame,
)

from .widgets import SingleModelMetricsWidget


class MetricsPanel(QWidget):
    """Dedicated panel for displaying training results and metrics."""
    
    save_model_requested = Signal()
    device_changed = Signal(str)  # Emits "cpu" or "gpu"
    
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(15)
        
        # Top toolbar - clean, no borders
        toolbar = QWidget()
        toolbar_layout = QHBoxLayout(toolbar)
        toolbar_layout.setContentsMargins(0, 0, 0, 0)
        
        # Device selection
        device_label = QLabel("Device:")
        device_label.setStyleSheet("font-size: 12px; color: #cccccc;")
        toolbar_layout.addWidget(device_label)
        self.device_combo = QComboBox()
        self.device_combo.addItem("CPU", "cpu")
        self.device_combo.addItem("GPU", "gpu")
        self.device_combo.currentIndexChanged.connect(self._on_device_changed)
        self.device_combo.setMinimumWidth(100)
        toolbar_layout.addWidget(self.device_combo)
        
        # Check GPU availability
        from ..core.gpu_utils import get_gpu_info
        gpu_info = get_gpu_info()
        if not gpu_info.get("can_use_gpu", False):
            self.device_combo.setItemData(1, "GPU not available", Qt.ToolTipRole)
            self.device_combo.model().item(1).setEnabled(False)
            self.device_combo.setCurrentIndex(0)
        
        toolbar_layout.addStretch()
        
        # Save Model button
        self.save_button = QPushButton("Save Model")
        self.save_button.setEnabled(False)
        self.save_button.setMinimumWidth(120)
        self.save_button.clicked.connect(self.save_model_requested.emit)
        toolbar_layout.addWidget(self.save_button)
        
        main_layout.addWidget(toolbar)
        
        # Status label (minimal, no border)
        self.status_label = QLabel("No training completed yet")
        self.status_label.setStyleSheet("font-size: 12px; color: #888; padding: 5px 0px;")
        main_layout.addWidget(self.status_label)
        
        # Progress bar (only shown during training)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.hide()
        main_layout.addWidget(self.progress_bar)
        
        # Separator line
        separator = QFrame()
        separator.setFrameShape(QFrame.HLine)
        separator.setFrameShadow(QFrame.Sunken)
        separator.setStyleSheet("color: #3e3e42;")
        main_layout.addWidget(separator)
        
        # Tab widget for multiple model results - main content area
        self.tabs = QTabWidget()
        self.tabs.setStyleSheet("""
            QTabWidget::pane {
                border: none;
                background-color: #1e1e1e;
            }
            QTabBar::tab {
                background-color: #2d2d30;
                color: #cccccc;
                padding: 8px 20px;
                margin-right: 2px;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
            }
            QTabBar::tab:selected {
                background-color: #1e1e1e;
                color: #ffffff;
            }
            QTabBar::tab:hover {
                background-color: #3e3e42;
            }
        """)
        main_layout.addWidget(self.tabs, 1)  # Take remaining space
        
        self._metric_widgets: Dict[str, SingleModelMetricsWidget] = {}
        self._current_device = "cpu"
        self._last_metrics: Optional[Dict[str, Any]] = None
        self._last_all_metrics: Optional[Dict[str, Dict[str, Any]]] = None
    
    def _on_device_changed(self, index: int) -> None:
        """Handle device selection change."""
        device = self.device_combo.itemData(index)
        if device:
            self._current_device = device
            self.device_changed.emit(device)
    
    def get_device(self) -> str:
        """Get the currently selected device."""
        return self._current_device
    
    def show_status(self, text: str) -> None:
        """Update status label."""
        self.status_label.setText(text)
    
    def set_progress(self, current: int, total: int) -> None:
        """Update progress bar."""
        if total > 0:
            self.progress_bar.show()
            self.progress_bar.setMaximum(total)
            self.progress_bar.setValue(current)
            self.progress_bar.setFormat(f"%v/{total} nodes (%p%)")
        else:
            self.progress_bar.hide()
            self.progress_bar.setValue(0)
    
    def reset_progress(self) -> None:
        """Reset and hide progress bar."""
        self.progress_bar.hide()
        self.progress_bar.setValue(0)
    
    def set_save_button_enabled(self, enabled: bool) -> None:
        """Enable or disable save button."""
        self.save_button.setEnabled(enabled)
    
    def show_metrics(self, metrics: Optional[Dict[str, Any]] = None, all_metrics: Optional[Dict[str, Dict[str, Any]]] = None) -> None:
        """Display metrics in the window."""
        # Store metrics for potential reopening
        self._last_metrics = metrics
        self._last_all_metrics = all_metrics
        
        # Clear existing tabs
        while self.tabs.count() > 0:
            widget = self.tabs.widget(0)
            self.tabs.removeTab(0)
            if widget:
                widget.deleteLater()
        self._metric_widgets.clear()
        
        # Show multiple models if all_metrics is provided
        if all_metrics and len(all_metrics) > 0:
            for node_id, metrics_dict in all_metrics.items():
                # Ensure metrics_dict is actually a dict
                if not isinstance(metrics_dict, dict):
                    continue
                model_name = metrics_dict.get("model_name", f"Model {node_id[:8]}")
                widget = SingleModelMetricsWidget()
                widget.show_metrics(metrics_dict)
                self.tabs.addTab(widget, model_name)
                self._metric_widgets[node_id] = widget
        # Fallback to single metrics for backward compatibility
        elif metrics:
            widget = SingleModelMetricsWidget()
            widget.show_metrics(metrics)
            self.tabs.addTab(widget, "Model Results")
            self._metric_widgets["default"] = widget
        else:
            # No metrics to show - show empty state
            empty_widget = QWidget()
            empty_layout = QVBoxLayout(empty_widget)
            empty_label = QLabel("No training results yet.\nTrain a pipeline to see metrics here.")
            empty_label.setAlignment(Qt.AlignCenter)
            empty_label.setStyleSheet("color: #888; font-size: 14px; padding: 40px;")
            empty_layout.addWidget(empty_label)
            self.tabs.addTab(empty_widget, "No Results")
    
    def refresh_metrics(self) -> None:
        """Refresh metrics display from stored data."""
        if self._last_metrics or self._last_all_metrics:
            self.show_metrics(self._last_metrics, self._last_all_metrics)

