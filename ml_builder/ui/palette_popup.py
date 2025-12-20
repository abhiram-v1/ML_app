from __future__ import annotations

from PySide6.QtCore import Qt, Signal, QPoint
from PySide6.QtWidgets import QDialog, QVBoxLayout, QLineEdit
from .widgets import NodePalette


class NodePalettePopup(QDialog):
    """Popup dialog showing node palette with search."""
    
    node_activated = Signal(str)
    
    def __init__(self, registry, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Node Palette")
        self.setWindowFlags(Qt.Popup | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setMinimumSize(300, 400)
        self.setMaximumSize(400, 600)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        
        # Create node palette with search
        self.palette = NodePalette(registry, show_search=True)
        layout.addWidget(self.palette)
        
        # Connect signals
        self.palette.node_activated.connect(self.node_activated.emit)
        
        # Style
        self.setStyleSheet("""
            QDialog {
                background-color: #1e1e1e;
                border: 2px solid #007acc;
            }
        """)
    
    def focus_search(self) -> None:
        """Focus the search box."""
        self.palette.focus_search()
    
    def keyPressEvent(self, event) -> None:
        """Close on Escape."""
        if event.key() == Qt.Key_Escape:
            self.close()
        super().keyPressEvent(event)

