"""Minimal loading overlay shown while scanning for GPU."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
)

from .nn_loading_screen import SpinnerWidget


class GPUScanOverlay(QDialog):
    """Minimal overlay: spinner + 'Scanning for GPU...'. Non-modal."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Scanning for GPU")
        self.setModal(False)
        self.setFixedSize(280, 120)
        self.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)

        frame = QFrame()
        frame.setStyleSheet("""
            QFrame {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #2d2d30, stop:1 #252526);
                border-radius: 10px;
                border: 1px solid #3e3e42;
            }
        """)
        shadow = QGraphicsDropShadowEffect()
        shadow.setBlurRadius(20)
        shadow.setColor(QColor(0, 0, 0, 120))
        shadow.setOffset(0, 4)
        frame.setGraphicsEffect(shadow)

        frame_layout = QHBoxLayout(frame)
        frame_layout.setContentsMargins(20, 20, 20, 20)
        frame_layout.setSpacing(12)

        self.spinner = SpinnerWidget()
        frame_layout.addWidget(self.spinner)

        label = QLabel("Scanning for GPU...")
        label.setFont(QFont("Segoe UI", 12, QFont.Bold))
        label.setStyleSheet("color: #ffffff; background: transparent;")
        frame_layout.addWidget(label)
        frame_layout.addStretch()

        layout.addWidget(frame)

    def closeEvent(self, event):
        if hasattr(self, "spinner") and self.spinner:
            self.spinner.stop()
        super().closeEvent(event)
