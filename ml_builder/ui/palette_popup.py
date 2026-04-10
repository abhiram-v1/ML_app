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
        self.setMinimumSize(280, 460)
        self.setMaximumSize(380, 680)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        
        # Create node palette with search
        self.palette = NodePalette(registry, show_search=True)
        layout.addWidget(self.palette)
        
        # Connect signals
        self.palette.node_activated.connect(self._on_node_activated)
        
        # Connect Enter key on tree to activate selected item
        self.palette.tree.itemClicked.connect(self._on_item_clicked)
        
        self.setStyleSheet("""
            QDialog {
                background-color: #1e1e1e;
                border: 1px solid #3c3c3c;
                border-radius: 6px;
            }
        """)
    
    def _on_node_activated(self, type_name: str) -> None:
        """Forward signal and close popup."""
        self.node_activated.emit(type_name)
        self.accept()  # End exec() loop cleanly
    
    def _on_item_clicked(self, item) -> None:
        """Handle single click - select item for Enter key activation."""
        # Just track selection, Enter key will activate
        pass
    
    def focus_search(self) -> None:
        """Focus the search box."""
        self.palette.focus_search()
    
    def keyPressEvent(self, event) -> None:
        """Handle key presses - Escape to close, Enter to select."""
        if event.key() == Qt.Key_Escape:
            self.close()
        elif event.key() in (Qt.Key_Return, Qt.Key_Enter):
            # Activate currently selected item
            current = self.palette.tree.currentItem()
            if current:
                type_name = current.data(0, Qt.UserRole)
                if type_name:
                    self.node_activated.emit(type_name)
                    self.accept()  # End exec() loop cleanly
        else:
            super().keyPressEvent(event)

