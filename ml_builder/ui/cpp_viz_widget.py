"""
Qt widget wrapper for C++ rendered visualization widgets.
"""
from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import QWidget, QVBoxLayout, QScrollArea
from PySide6.QtCore import Qt


class CppVizWidget(QWidget):
    """Python Qt widget that embeds C++ rendered visualization widgets."""
    
    def __init__(self, cpp_widget: Any, parent: QWidget | None = None) -> None:
        """
        Initialize the widget with an embedded C++ widget.
        
        Args:
            cpp_widget: The C++ QWidget returned from CppVizEngine
            parent: Parent widget
        """
        super().__init__(parent)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        
        # Create scroll area for large visualizations
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll_area.setFrameShape(scroll_area.Shape.NoFrame)
        
        # Set the C++ widget as the scroll area's widget
        if cpp_widget:
            # IMPORTANT: Set parent before adding to scroll area to prevent deletion
            # The scroll area will reparent it, but we need to ensure it has a parent first
            if cpp_widget.parent() is None:
                cpp_widget.setParent(self)  # Set this widget as parent temporarily
            
            # IMPORTANT: Hide the widget initially to prevent it from appearing as a separate window
            # It will be shown when properly added to a layout by the parent
            cpp_widget.setVisible(False)
            cpp_widget.hide()
            
            scroll_area.setWidget(cpp_widget)
            # Store references to prevent garbage collection
            self._cpp_widget = cpp_widget
            self._scroll_area = scroll_area
            
            # Prevent deletion - use try/except for compatibility
            try:
                from PySide6.QtCore import Qt as QtCore
                cpp_widget.setAttribute(QtCore.WidgetAttribute.WA_DeleteOnClose, False)
            except (AttributeError, ImportError):
                # Fallback if attribute not available
                pass
        else:
            print("Warning: CppVizWidget received None cpp_widget")
            self._cpp_widget = None
            self._scroll_area = scroll_area
        
        layout.addWidget(scroll_area)
        
        # Set minimum size
        self.setMinimumSize(400, 300)
        
        # Zoom state
        self._zoom_level = 1.0
        self._base_size = None
        
        # Ensure this widget is visible
        self.setVisible(True)

    def zoom_in(self) -> None:
        """Zoom in by 20%."""
        self.set_zoom(self._zoom_level * 1.2)

    def zoom_out(self) -> None:
        """Zoom out by 20%."""
        self.set_zoom(self._zoom_level / 1.2)

    def reset_zoom(self) -> None:
        """Reset zoom to fit view."""
        self.set_zoom(1.0)

    def set_zoom(self, level: float) -> None:
        """
        Set zoom level.
        1.0 = Fit to view (widget resizable)
        >1.0 = Magnified (fixed size)
        """
        # Clamp zoom level
        level = max(0.1, min(level, 5.0))
        self._zoom_level = level
        
        if abs(level - 1.0) < 0.01:
            # Fit to view
            self._scroll_area.setWidgetResizable(True)
        else:
            # Fixed size scaling
            self._scroll_area.setWidgetResizable(False)
            
            # Calculate new size based on viewport
            viewport_size = self._scroll_area.viewport().size()
            new_width = int(viewport_size.width() * level)
            new_height = int(viewport_size.height() * level)
            
            if self._cpp_widget:
                self._cpp_widget.resize(new_width, new_height)

