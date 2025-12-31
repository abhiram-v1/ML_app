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
