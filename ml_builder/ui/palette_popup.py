from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QDialog, QLabel, QVBoxLayout

from .widgets import NodePalette


class NodePalettePopup(QDialog):
    """Searchable node palette popup with keyboard navigation.

    ↑/↓ move the selection, Enter adds the selected node, Esc closes,
    and rows can also be dragged straight onto the canvas.
    """

    node_activated = Signal(str)

    def __init__(self, registry, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Node Palette")
        self.setWindowFlags(Qt.Popup | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_TranslucentBackground, False)
        self.setFixedWidth(420)
        self.setMinimumHeight(480)
        self.setMaximumHeight(600)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(1, 1, 1, 1)   # room for the border
        layout.setSpacing(0)

        self.palette = NodePalette(registry, show_search=True)
        layout.addWidget(self.palette, 1)

        hints = QLabel("↑↓ Navigate      ↵ Add node      Drag to canvas      Esc Close")
        hints.setAlignment(Qt.AlignCenter)
        hints.setFixedHeight(26)
        hints.setStyleSheet(
            "background:#252526; color:#6a6a6a; font-size:10px;"
            " border-top:1px solid #2e2e2e;"
        )
        layout.addWidget(hints)

        self.palette.node_activated.connect(self._on_node_activated)

        self.setStyleSheet("""
            NodePalettePopup {
                background: #1e1e1e;
                border: 1px solid #4ec9b0;
                border-radius: 6px;
            }
        """)

    # ── signal handling ───────────────────────────────────────────────────────

    def _on_node_activated(self, type_name: str) -> None:
        self.node_activated.emit(type_name)
        self.accept()

    # ── keyboard ──────────────────────────────────────────────────────────────

    def keyPressEvent(self, event) -> None:
        key = event.key()
        if key == Qt.Key_Escape:
            self.close()
        elif key in (Qt.Key_Return, Qt.Key_Enter):
            if not self.palette.activate_selection():
                super().keyPressEvent(event)
        elif key == Qt.Key_Down:
            self.palette.move_selection(1)
        elif key == Qt.Key_Up:
            self.palette.move_selection(-1)
        else:
            super().keyPressEvent(event)

    def focus_search(self) -> None:
        self.palette.focus_search()
