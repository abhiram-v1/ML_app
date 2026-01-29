"""
Inline settings panel (VS Code style) for Aurora ML Builder.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QComboBox,
    QCheckBox,
    QSpinBox,
    QGroupBox,
    QFormLayout,
    QScrollArea,
    QFrame,
)

from ..core.config_manager import ConfigManager
from .themes import THEMES, get_theme, get_default_theme
from ..core.live_training import get_global_live_training_controller


class SettingsPanel(QWidget):
    """Settings panel for tab-based display."""
    
    settings_changed = Signal()  # Emitted when settings are changed
    
    def __init__(self, config_manager: ConfigManager, parent=None) -> None:
        super().__init__(parent)
        self.config_manager = config_manager
        
        # Main layout
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        
        # Scroll area for settings
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet("""
            QScrollArea {
                background-color: #252526;
                border: none;
            }
        """)
        
        # Settings content widget
        settings_widget = QWidget()
        settings_layout = QVBoxLayout(settings_widget)
        settings_layout.setContentsMargins(16, 16, 16, 16)
        settings_layout.setSpacing(16)
        
        # Theme selection group
        theme_group = QGroupBox("Appearance")
        theme_layout = QFormLayout()
        theme_layout.setSpacing(12)
        theme_layout.setContentsMargins(12, 20, 12, 12)
        
        # Theme selector
        theme_label = QLabel("Theme:")
        self.theme_combo = QComboBox()
        for theme_name, theme in THEMES.items():
            self.theme_combo.addItem(theme.display_name, theme_name)
        
        # Set current theme
        current_theme = self.config_manager.get_theme()
        index = self.theme_combo.findData(current_theme)
        if index >= 0:
            self.theme_combo.setCurrentIndex(index)
        
        self.theme_combo.currentIndexChanged.connect(self._on_theme_changed)
        theme_layout.addRow(theme_label, self.theme_combo)

        # Font size adjustment
        font_size_label = QLabel("Font Size:")
        self.font_size_spinbox = QSpinBox()
        self.font_size_spinbox.setRange(8, 24)
        self.font_size_spinbox.setSingleStep(1)
        self.font_size_spinbox.setSuffix(" px")
        self.font_size_spinbox.setValue(self.config_manager.get_font_size())
        self.font_size_spinbox.valueChanged.connect(self._on_font_size_changed)
        self.font_size_spinbox.valueChanged.connect(self._on_font_size_changed)
        theme_layout.addRow(font_size_label, self.font_size_spinbox)
        
        # Node Style selector
        node_style_label = QLabel("Node Design:")
        self.node_style_combo = QComboBox()
        self.node_style_combo.addItem("Modern Flat", "modern")
        self.node_style_combo.addItem("Classic Gradient", "classic")
        
        current_node_style = self.config_manager.get_node_style()
        index = self.node_style_combo.findData(current_node_style)
        if index >= 0:
            self.node_style_combo.setCurrentIndex(index)
            
        self.node_style_combo.currentIndexChanged.connect(self._on_node_style_changed)
        theme_layout.addRow(node_style_label, self.node_style_combo)
        
        theme_group.setLayout(theme_layout)
        settings_layout.addWidget(theme_group)
        
        # Autosave group
        autosave_group = QGroupBox("Autosave")
        autosave_layout = QFormLayout()
        autosave_layout.setSpacing(12)
        autosave_layout.setContentsMargins(12, 20, 12, 12)
        
        # Autosave enabled checkbox
        self.autosave_checkbox = QCheckBox("Enable autosave")
        self.autosave_checkbox.setChecked(self.config_manager.get_autosave_enabled())
        self.autosave_checkbox.toggled.connect(self._on_autosave_toggled)
        autosave_layout.addRow(self.autosave_checkbox)
        
        # Autosave interval
        interval_layout = QHBoxLayout()
        self.interval_spinbox = QSpinBox()
        self.interval_spinbox.setRange(30, 3600)  # 30 seconds to 1 hour
        self.interval_spinbox.setSingleStep(30)
        self.interval_spinbox.setSuffix(" seconds")
        self.interval_spinbox.setValue(self.config_manager.get_autosave_interval())
        self.interval_spinbox.setEnabled(self.autosave_checkbox.isChecked())
        self.interval_spinbox.valueChanged.connect(self._on_interval_changed)
        interval_layout.addWidget(self.interval_spinbox)
        interval_layout.addStretch()
        
        interval_label = QLabel("Autosave interval:")
        autosave_layout.addRow(interval_label, interval_layout)
        
        autosave_group.setLayout(autosave_layout)
        settings_layout.addWidget(autosave_group)

        # Compute & power group
        power_group = QGroupBox("Compute & power")
        power_layout = QFormLayout()
        power_layout.setSpacing(12)
        power_layout.setContentsMargins(12, 20, 12, 12)

        power_label = QLabel("Power profile:")
        self.power_combo = QComboBox()
        self.power_combo.addItem("Default (auto from hardware)", ConfigManager.POWER_DEFAULT)
        self.power_combo.addItem("Minimum (low resource use)", ConfigManager.POWER_MINIMUM)
        self.power_combo.addItem("Maximum (full compute)", ConfigManager.POWER_MAXIMUM)
        idx = self.power_combo.findData(self.config_manager.get_power_profile())
        if idx >= 0:
            self.power_combo.setCurrentIndex(idx)
        self.power_combo.currentIndexChanged.connect(self._on_power_profile_changed)
        power_layout.addRow(power_label, self.power_combo)

        self.power_hint = QLabel(
            "Default: GPU when available, moderate threads. "
            "Minimum: CPU-only, idle priority. Maximum: GPU + high priority, max threads."
        )
        self.power_hint.setWordWrap(True)
        self.power_hint.setStyleSheet("color: #888888; font-size: 11px;")
        power_layout.addRow(self.power_hint)

        power_group.setLayout(power_layout)
        settings_layout.addWidget(power_group)

        # Resource monitoring group
        mon_group = QGroupBox("Resource monitoring")
        mon_layout = QFormLayout()
        mon_layout.setSpacing(12)
        mon_layout.setContentsMargins(12, 20, 12, 12)

        self.monitor_cpu_cb = QCheckBox("Show CPU usage")
        self.monitor_cpu_cb.setChecked(self.config_manager.get_monitor_cpu())
        self.monitor_cpu_cb.toggled.connect(self._on_monitor_cpu_toggled)
        mon_layout.addRow(self.monitor_cpu_cb)

        self.monitor_gpu_cb = QCheckBox("Show GPU usage")
        self.monitor_gpu_cb.setChecked(self.config_manager.get_monitor_gpu())
        self.monitor_gpu_cb.toggled.connect(self._on_monitor_gpu_toggled)
        mon_layout.addRow(self.monitor_gpu_cb)

        self.monitor_vram_cb = QCheckBox("Show VRAM usage")
        self.monitor_vram_cb.setChecked(self.config_manager.get_monitor_vram())
        self.monitor_vram_cb.toggled.connect(self._on_monitor_vram_toggled)
        mon_layout.addRow(self.monitor_vram_cb)

        self.monitor_ram_cb = QCheckBox("Show RAM usage")
        self.monitor_ram_cb.setChecked(self.config_manager.get_monitor_ram())
        self.monitor_ram_cb.toggled.connect(self._on_monitor_ram_toggled)
        mon_layout.addRow(self.monitor_ram_cb)

        mon_hint = QLabel("Toolbar graphs (right of Run). Toggles apply immediately.")
        mon_hint.setWordWrap(True)
        mon_hint.setStyleSheet("color: #888888; font-size: 11px;")
        mon_layout.addRow(mon_hint)

        mon_group.setLayout(mon_layout)
        settings_layout.addWidget(mon_group)

        # Training group (human-in-the-loop)
        training_group = QGroupBox("Training (real-time)")
        training_layout = QFormLayout()
        training_layout.setSpacing(12)
        training_layout.setContentsMargins(12, 20, 12, 12)

        self.realtime_adjust_cb = QCheckBox("Enable real-time training adjustments (mid-training)")
        self.realtime_adjust_cb.setChecked(self.config_manager.get_realtime_training_adjustments())
        self.realtime_adjust_cb.toggled.connect(self._on_realtime_adjust_toggled)
        training_layout.addRow(self.realtime_adjust_cb)

        hint = QLabel(
            "When enabled, only safe parameters can be changed during training (e.g. learning rate, optimizer settings, "
            "weight decay, gradient clipping, scheduler params, batch size at boundary). "
            "Forbidden parameters are locked while training."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #888888; font-size: 11px;")
        training_layout.addRow(hint)

        self.realtime_graphs_cb = QCheckBox("Enable real-time training graphs")
        self.realtime_graphs_cb.setChecked(self.config_manager.get_realtime_training_graphs())
        self.realtime_graphs_cb.toggled.connect(self._on_realtime_graphs_toggled)
        training_layout.addRow(self.realtime_graphs_cb)

        training_group.setLayout(training_layout)
        settings_layout.addWidget(training_group)
        
        settings_layout.addStretch()
        
        scroll.setWidget(settings_widget)
        layout.addWidget(scroll)
        
        # Apply styling
        self._apply_styling()
    
    def _apply_styling(self) -> None:
        """Apply styling to the settings panel."""
        self.setStyleSheet("""
            QFrame {
                background-color: #252526;
                border: none;
            }
            QGroupBox {
                border: 1px solid #3e3e42;
                border-radius: 4px;
                margin-top: 12px;
                padding-top: 12px;
                font-size: 13px;
                font-weight: 600;
                color: #cccccc;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 8px;
                padding: 0 4px;
                background-color: #252526;
                color: #4ec9b0;
            }
            QLabel {
                color: #cccccc;
                font-size: 13px;
            }
            QCheckBox {
                color: #cccccc;
                font-size: 13px;
            }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
                border: 2px solid #3e3e42;
                border-radius: 3px;
                background-color: #2d2d30;
            }
            QCheckBox::indicator:checked {
                background-color: #007acc;
                border-color: #007acc;
            }
            QSpinBox {
                background-color: #2d2d30;
                border: 1px solid #3e3e42;
                border-radius: 3px;
                padding: 4px;
                color: #cccccc;
                min-width: 100px;
            }
            QSpinBox:hover {
                border-color: #007acc;
            }
            QComboBox {
                background-color: #2d2d30;
                border: 1px solid #3e3e42;
                border-radius: 3px;
                padding: 4px 8px;
                color: #cccccc;
                min-width: 150px;
            }
            QComboBox:hover {
                border-color: #007acc;
            }
        """)
    
    
    def _on_theme_changed(self, index: int) -> None:
        """Handle theme selection change."""
        theme_name = self.theme_combo.itemData(index)
        if theme_name:
            self.config_manager.set_theme(theme_name)
            self.settings_changed.emit()
    
    def _on_font_size_changed(self, value: int) -> None:
        """Handle font size change."""
        self.config_manager.set_font_size(value)
        self.settings_changed.emit()

    def _on_node_style_changed(self, index: int) -> None:
        """Handle node style selection change."""
        style = self.node_style_combo.itemData(index)
        if style:
            self.config_manager.set_node_style(style)
            self.settings_changed.emit()
    
    def _on_autosave_toggled(self, checked: bool) -> None:
        """Handle autosave checkbox toggle."""
        self.config_manager.set_autosave_enabled(checked)
        self.interval_spinbox.setEnabled(checked)
        self.settings_changed.emit()
    
    def _on_interval_changed(self) -> None:
        """Handle autosave interval change."""
        self.config_manager.set_autosave_interval(self.interval_spinbox.value())
        self.settings_changed.emit()

    def _on_power_profile_changed(self, index: int) -> None:
        """Handle power profile change."""
        profile = self.power_combo.itemData(index)
        if profile:
            self.config_manager.set_power_profile(profile)
            self.settings_changed.emit()

    def _on_monitor_cpu_toggled(self, checked: bool) -> None:
        self.config_manager.set_monitor_cpu(checked)
        self.settings_changed.emit()

    def _on_monitor_gpu_toggled(self, checked: bool) -> None:
        self.config_manager.set_monitor_gpu(checked)
        self.settings_changed.emit()

    def _on_monitor_vram_toggled(self, checked: bool) -> None:
        self.config_manager.set_monitor_vram(checked)
        self.settings_changed.emit()

    def _on_monitor_ram_toggled(self, checked: bool) -> None:
        self.config_manager.set_monitor_ram(checked)
        self.settings_changed.emit()

    def _on_realtime_adjust_toggled(self, checked: bool) -> None:
        self.config_manager.set_realtime_training_adjustments(checked)
        # Wire to backend live-training controller (default OFF means no mid-training effects).
        try:
            ctl = get_global_live_training_controller()
            ctl.update(enabled=bool(checked))
        except Exception:
            pass
        self.settings_changed.emit()

    def _on_realtime_graphs_toggled(self, checked: bool) -> None:
        self.config_manager.set_realtime_training_graphs(checked)
        self.settings_changed.emit()
