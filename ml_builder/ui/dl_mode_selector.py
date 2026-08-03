"""Pipeline mode selector: Machine Learning vs Deep Learning.

Phase 1: Shown when user clicks "+". User picks ML or DL; ML adds tab, DL placeholder.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


class _ModeCard(QFrame):
    """Flat clickable card for one pipeline mode.

    Both selector cards use this class so they always render at the same size.
    `available=False` mutes the title and shows a flat "Coming soon" tag.
    """

    clicked = Signal()

    def __init__(
        self,
        label: str,
        available: bool = True,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("modeCard")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(170)
        self.setMinimumWidth(220)
        self.setStyleSheet("""
            QFrame#modeCard {
                background-color: #252526;
                border: 1px solid #3e3e42;
                border-radius: 8px;
            }
            QFrame#modeCard:hover {
                border-color: #5a5b5e;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(8)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        title = QLabel(label)
        title_font = QFont()
        title_font.setPointSize(13)
        title_font.setWeight(QFont.Weight.DemiBold)
        title.setFont(title_font)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_color = "#d4d4d4" if available else "#7a7a7a"
        title.setStyleSheet(
            f"color: {title_color}; background: transparent; border: none;"
        )
        layout.addWidget(title)

        if not available:
            badge = QLabel("Coming soon")
            badge_font = QFont()
            badge_font.setPointSize(8)
            badge.setFont(badge_font)
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badge.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Maximum)
            badge.setStyleSheet("""
                QLabel {
                    color: #8a8a8a;
                    background-color: #2f2f30;
                    border: none;
                    border-radius: 3px;
                    padding: 3px 10px;
                }
            """)
            layout.addWidget(badge, alignment=Qt.AlignmentFlag.AlignCenter)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


class _DlComingSoonDialog(QDialog):
    """Popup shown when the user clicks the Deep Learning card."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Deep Learning")
        self.setWindowFlags(
            Qt.WindowType.Dialog
            | Qt.WindowType.WindowTitleHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.setModal(True)
        self.setFixedWidth(440)
        self.setStyleSheet("""
            QDialog {
                background-color: #1e1e1e;
            }
        """)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(0)
        # the dialog width is fixed, so let the layout drive the height —
        # otherwise the word-wrapped body label gets clipped
        layout.setSizeConstraint(QVBoxLayout.SizeConstraint.SetMinimumSize)

        title = QLabel("Deep Learning — Coming Soon")
        title_font = QFont()
        title_font.setPointSize(14)
        title_font.setWeight(QFont.Weight.Bold)
        title.setFont(title_font)
        title.setStyleSheet("color: #e0e0e0;")
        layout.addWidget(title)
        layout.addSpacing(14)

        body = QLabel(
            "Deep Learning support — neural network layers, custom architectures, "
            "training graphs, and PyTorch integration — is currently under active "
            "development.\n\n"
            "It will be available in a future version of Mielin.\n\n"
            "In the meantime, use Machine Learning mode to build and train "
            "classical ML models."
        )
        body.setWordWrap(True)
        body.setStyleSheet("color: #9a9a9a; font-size: 12px; line-height: 1.5;")
        layout.addWidget(body)
        layout.addSpacing(24)

        btn = QPushButton("Got it")
        btn.setFixedHeight(32)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setStyleSheet("""
            QPushButton {
                background-color: #323336;
                color: #d4d4d4;
                border: 1px solid #46474a;
                border-radius: 4px;
                font-size: 12px;
                padding: 0 20px;
            }
            QPushButton:hover {
                background-color: #3a3b3f;
            }
            QPushButton:pressed {
                background-color: #2c2d30;
            }
        """)
        btn.clicked.connect(self.accept)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_row.addWidget(btn)
        layout.addLayout(btn_row)


class PipelineModeSelectorPanel(QWidget):
    """Inline selector panel for pipeline mode: Machine Learning or Deep Learning.

    This panel is embedded inside a tab. It emits `mode_selected` when a
    user chooses ML so the tab can transform into the editor.
    Deep Learning is visually present but locked as "Coming Soon".
    """

    mode_selected = Signal(str)  # "ml" only (dl is disabled)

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
        prompt.setStyleSheet("color: #cccccc; font-size: 13px; border: none;")
        frame_layout.addWidget(prompt, alignment=Qt.AlignmentFlag.AlignLeft)
        frame_layout.addStretch(1)

        cards = QHBoxLayout()
        cards.setSpacing(24)

        ml_card = _ModeCard("Machine Learning", available=True)
        ml_card.clicked.connect(lambda: self._choose("ml"))
        cards.addWidget(ml_card, 1)

        dl_card = _ModeCard("Deep Learning", available=False)
        dl_card.clicked.connect(self._show_dl_coming_soon)
        cards.addWidget(dl_card, 1)

        frame_layout.addLayout(cards)
        frame_layout.addStretch(1)
        layout.addWidget(frame, 1)

    def _choose(self, mode: str) -> None:
        self.mode_selected.emit(mode)

    def _show_dl_coming_soon(self) -> None:
        dlg = _DlComingSoonDialog(self.window())
        dlg.exec()
