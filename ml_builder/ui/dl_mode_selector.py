"""Pipeline mode selector: Machine Learning vs Deep Learning.

Phase 1: Shown when user clicks "+". User picks ML or DL; ML adds tab, DL placeholder.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QFrame,
    QPushButton,
)


class _OptionCard(QPushButton):
    """Minimal clickable option for one mode (ML or DL)."""

    clicked = Signal()

    def __init__(self, label: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("optionCard")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._label_text = label
        self._setup_ui()

    def _setup_ui(self) -> None:
        self.setMinimumSize(220, 170)
        self.setFlat(True)
        self.setStyleSheet("""
            QPushButton#optionCard {
                background-color: #252526;
                color: #d4d4d4;
                border: 1px solid #3e3e42;
                border-radius: 10px;
                padding: 24px 16px;
            }
            QPushButton#optionCard:hover {
                border-color: #007acc;
                color: #ffffff;
            }
        """)
        font = QFont()
        font.setPointSize(13)
        font.setWeight(QFont.Weight.DemiBold)
        self.setFont(font)
        self.setText(self._label_text)

    def mousePressEvent(self, event) -> None:
        super().mousePressEvent(event)
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()


class PipelineModeSelectorPanel(QWidget):
    """Inline selector panel for pipeline mode: Machine Learning or Deep Learning.

    This panel is embedded inside a tab. It emits `mode_selected` when a
    user chooses ML or DL so the tab can transform into the editor.
    """

    mode_selected = Signal(str)  # "ml" or "dl"

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._setup_ui()

    def _setup_ui(self) -> None:
        self.setObjectName("modeSelectorPanel")
        self.setMinimumWidth(420)
        self.setMinimumHeight(180)
        self.setStyleSheet("""
            QWidget#modeSelectorPanel {
                background-color: #1e1e1e;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 24)
        layout.setSpacing(16)

        frame = QFrame()
        frame.setStyleSheet("""
            QFrame {
                background-color: #1e1e1e;
                border: 1px solid #3e3e42;
                border-radius: 6px;
            }
        """)
        frame_layout = QVBoxLayout(frame)
        frame_layout.setContentsMargins(20, 16, 20, 20)
        frame_layout.setSpacing(16)

        prompt = QLabel("Choose pipeline type")
        prompt.setStyleSheet("color: #cccccc; font-size: 13px;")
        frame_layout.addWidget(prompt, alignment=Qt.AlignmentFlag.AlignLeft)
        frame_layout.addStretch(1)

        cards = QHBoxLayout()
        cards.setSpacing(24)

        ml_card = _OptionCard("Machine Learning")
        ml_card.clicked.connect(lambda: self._choose("ml"))
        cards.addWidget(ml_card, 1)

        dl_card = _OptionCard("Deep Learning")
        dl_card.clicked.connect(lambda: self._choose("dl"))
        cards.addWidget(dl_card, 1)

        frame_layout.addLayout(cards)
        frame_layout.addStretch(1)
        layout.addWidget(frame, 1)

    def _choose(self, mode: str) -> None:
        self.mode_selected.emit(mode)
