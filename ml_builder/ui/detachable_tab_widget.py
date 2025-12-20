"""
Detachable tab widget that allows tabs to be dragged out into separate windows.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, QPoint, Signal, QMimeData
from PySide6.QtWidgets import QTabWidget, QTabBar, QWidget, QMainWindow, QVBoxLayout
from PySide6.QtGui import QMouseEvent, QDrag, QPainter, QPixmap


class DetachableTabBar(QTabBar):
    """Custom tab bar that supports dragging tabs out."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMovable(True)
        self._drag_start_pos = None
        self._drag_tab_index = -1
    
    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Handle mouse press for drag detection."""
        if event.button() == Qt.LeftButton:
            tab_index = self.tabAt(event.pos())
            if tab_index >= 0:
                self._drag_start_pos = event.pos()
                self._drag_tab_index = tab_index
        super().mousePressEvent(event)
    
    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """Handle mouse move for drag detection."""
        if self._drag_start_pos and self._drag_tab_index >= 0:
            if (event.pos() - self._drag_start_pos).manhattanLength() > 20:
                # Start drag operation - detach tab
                tab_widget = self.parent()
                if isinstance(tab_widget, DetachableTabWidget):
                    tab_widget.detach_tab(self._drag_tab_index)
                    self._drag_start_pos = None
                    self._drag_tab_index = -1
                    return
        super().mouseMoveEvent(event)
    
    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """Handle mouse release."""
        self._drag_start_pos = None
        self._drag_tab_index = -1
        super().mouseReleaseEvent(event)


class DetachableTabWidget(QTabWidget):
    """Tab widget that supports detaching tabs into separate windows."""
    
    tab_detached = Signal(str, QWidget)  # tab_title, widget
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setTabsClosable(True)
        
        # Use custom tab bar
        custom_tab_bar = DetachableTabBar(self)
        self.setTabBar(custom_tab_bar)
        
        self.tabCloseRequested.connect(self._on_tab_close_requested)
        
        # Track detached windows
        self._detached_windows: dict[str, QMainWindow] = {}
    
    def _on_tab_close_requested(self, index: int) -> None:
        """Handle tab close request."""
        widget = self.widget(index)
        title = self.tabText(index)
        
        # If this tab was detached, close the detached window
        if title in self._detached_windows:
            window = self._detached_windows.pop(title)
            window.close()
        
        # Remove the tab
        self.removeTab(index)
    
    def add_tab(self, widget: QWidget, title: str) -> None:
        """Add a tab with the given widget and title."""
        index = self.addTab(widget, title)
        return index
    
    def detach_tab(self, index: int) -> None:
        """Detach a tab into a separate window."""
        if index < 0 or index >= self.count():
            return
            
        widget = self.widget(index)
        title = self.tabText(index)
        
        if not widget:
            return
        
        # Create a new main window for the detached tab
        detached_window = DetachedTabWindow(title, widget, self)
        
        # Position window near the mouse or main window
        main_window = self.window()
        if main_window:
            pos = main_window.pos()
            detached_window.move(pos.x() + 50, pos.y() + 50)
        
        detached_window.show()
        
        # Store reference
        self._detached_windows[title] = detached_window
        
        # Remove tab from this widget
        self.removeTab(index)
        
        # Emit signal
        self.tab_detached.emit(title, widget)
    
    def reattach_tab(self, title: str, widget: QWidget) -> None:
        """Reattach a previously detached tab."""
        if title in self._detached_windows:
            window = self._detached_windows.pop(title)
            window.close()
        
        # Add tab back
        self.add_tab(widget, title)
        self.setCurrentWidget(widget)


class DetachedTabWindow(QMainWindow):
    """Window for a detached tab."""
    
    def __init__(self, title: str, widget: QWidget, parent_tab_widget: DetachableTabWidget):
        super().__init__()
        self.setWindowTitle(title)
        self.setMinimumSize(600, 400)
        self._widget = widget
        self._parent_tab_widget = parent_tab_widget
        self._title = title
        
        # Set the widget as central widget
        self.setCentralWidget(widget)
        
        # Enable window controls (minimize, maximize, close)
        self.setWindowFlags(
            Qt.Window |
            Qt.WindowMinimizeButtonHint |
            Qt.WindowMaximizeButtonHint |
            Qt.WindowCloseButtonHint
        )
    
    def closeEvent(self, event) -> None:
        """Handle window close - reattach tab if parent still exists."""
        if self._parent_tab_widget and self._widget:
            # Reattach the tab
            self._parent_tab_widget.reattach_tab(self._title, self._widget)
        super().closeEvent(event)

