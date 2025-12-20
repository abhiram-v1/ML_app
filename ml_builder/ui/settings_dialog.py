from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QCheckBox,
    QSpinBox,
    QPushButton,
    QGroupBox,
    QFormLayout,
)

from ..core.config_manager import ConfigManager


class SettingsDialog(QDialog):
    """Settings dialog for application preferences."""
    
    settings_changed = Signal()  # Emitted when settings are changed
    
    def __init__(self, config_manager: ConfigManager, parent=None) -> None:
        super().__init__(parent)
        self.config_manager = config_manager
        self.setWindowTitle("Settings")
        self.setMinimumWidth(500)
        self.setMinimumHeight(300)
        
        # Apply modern styling
        self.setStyleSheet("""
            QDialog {
                background-color: #1e1e1e;
                color: #cccccc;
            }
            QGroupBox {
                font-weight: bold;
                border: 1px solid #3e3e42;
                border-radius: 4px;
                margin-top: 12px;
                padding-top: 12px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 8px;
                padding: 0 4px;
            }
            QLabel {
                color: #cccccc;
            }
            QCheckBox {
                color: #cccccc;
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
                min-width: 80px;
            }
            QSpinBox:hover {
                border-color: #007acc;
            }
            QPushButton {
                background-color: #007acc;
                color: #ffffff;
                border: none;
                border-radius: 4px;
                padding: 8px 20px;
                min-width: 80px;
            }
            QPushButton:hover {
                background-color: #0098ff;
            }
            QPushButton:pressed {
                background-color: #005a9e;
            }
        """)
        
        layout = QVBoxLayout(self)
        layout.setSpacing(15)
        layout.setContentsMargins(20, 20, 20, 20)
        
        # Autosave group
        autosave_group = QGroupBox("Autosave")
        autosave_layout = QFormLayout()
        autosave_layout.setSpacing(12)
        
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
        interval_layout.addWidget(self.interval_spinbox)
        interval_layout.addStretch()
        
        interval_label = QLabel("Autosave interval:")
        autosave_layout.addRow(interval_label, interval_layout)
        
        autosave_group.setLayout(autosave_layout)
        layout.addWidget(autosave_group)
        
        layout.addStretch()
        
        # Buttons
        button_layout = QHBoxLayout()
        button_layout.addStretch()
        
        self.ok_button = QPushButton("OK")
        self.ok_button.clicked.connect(self._on_ok)
        button_layout.addWidget(self.ok_button)
        
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.reject)
        button_layout.addWidget(self.cancel_button)
        
        layout.addLayout(button_layout)
    
    def _on_autosave_toggled(self, checked: bool) -> None:
        """Handle autosave checkbox toggle."""
        self.interval_spinbox.setEnabled(checked)
    
    def _on_ok(self) -> None:
        """Handle OK button click - save settings."""
        # Save settings
        self.config_manager.set_autosave_enabled(self.autosave_checkbox.isChecked())
        self.config_manager.set_autosave_interval(self.interval_spinbox.value())
        
        # Emit signal to notify main window
        self.settings_changed.emit()
        
        self.accept()

