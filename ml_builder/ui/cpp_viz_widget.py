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
        
        # Set the C++ widget directly in the layout (no scrollbars)
        if cpp_widget:
            # IMPORTANT: Set parent before adding to layout to prevent deletion
            if cpp_widget.parent() is None:
                cpp_widget.setParent(self)
            
            # Add widget directly to layout with stretch factor to fill space
            layout.addWidget(cpp_widget, 1)
            
            # Store references to prevent garbage collection
            self._cpp_widget = cpp_widget
            
            # Prevent deletion - use try/except for compatibility
            try:
                from PySide6.QtCore import Qt as QtCore
                cpp_widget.setAttribute(QtCore.WidgetAttribute.WA_DeleteOnClose, False)
            except (AttributeError, ImportError):
                # Fallback if attribute not available
                pass
            
            # Ensure C++ widget receives focus for key events
            cpp_widget.setFocusPolicy(Qt.StrongFocus)
            
        else:
            print("Warning: CppVizWidget received None cpp_widget")
            self._cpp_widget = None
        
        # Set minimum size
        self.setMinimumSize(400, 300)
        
        # Zoom state - kept for API compatibility but behaves differently
        self._zoom_level = 1.0
        
        # Check if this is a ModernChartWidget for advanced features
        self._is_modern_widget = False
        self._modern_widget = None
        
        # Ensure this widget is visible
        self.setVisible(True)
    
    def is_modern_widget(self) -> bool:
        """Check if the embedded widget is a ModernChartWidget."""
        return self._is_modern_widget
    
    def _get_chart_view(self) -> Any:
        """
        Find the underlying QChartView/InteractiveChartView child widget.
        This allows us to call chart methods directly.
        """
        if not self._cpp_widget:
            return None
            
        # If we already found it, return it
        if hasattr(self, "_cached_chart_view") and self._cached_chart_view:
            try:
                # verify it's still valid
                if self._cached_chart_view.parent():
                    return self._cached_chart_view
            except RuntimeError:
                pass
                
        # Try to find QChartView child
        try:
            # We look for children that exhibit QChartView behavior
            # We iterate children of the container widget
            for child in self._cpp_widget.children():
                # Check for 'chart' method which QChartView has
                if hasattr(child, "chart") and callable(child.chart):
                    self._cached_chart_view = child
                    return child
                    
            # Fallback for deep hierarchy if needed (unlikely for our simple widgets)
            # from PySide6.QtWidgets import QGraphicsView
            # children = self._cpp_widget.findChildren(QGraphicsView)
            # for child in children:
            #    if hasattr(child, "chart"):
            #        self._cached_chart_view = child
            #        return child
                    
        except Exception:
            pass
            
        return None

    def reset_view(self) -> None:
        """Reset the view (only works for ModernChartWidget)."""
        if self._is_modern_widget:
            self._modern_widget.resetView()
        elif self._cpp_widget:
            view = self._get_chart_view()
            if view and hasattr(view, "chart"):
                try:
                    view.chart().zoomReset()
                except Exception:
                    pass
    
    def animate_to_view(self, transform, duration: float = 0.5) -> None:
        """Animate to a target view transform (only works for ModernChartWidget)."""
        if self._is_modern_widget:
            self._modern_widget.animateToView(transform, duration)

    def zoom_in(self) -> None:
        """Zoom in."""
        view = self._get_chart_view()
        if view and hasattr(view, "chart"):
            try:
                view.chart().zoomIn()
            except Exception:
                pass

    def zoom_out(self) -> None:
        """Zoom out."""
        view = self._get_chart_view()
        if view and hasattr(view, "chart"):
            try:
                view.chart().zoomOut()
            except Exception:
                pass

    def reset_zoom(self) -> None:
        """Reset zoom to fit view."""
        self._zoom_level = 1.0
        
        # Reset chart zoom
        view = self._get_chart_view()
        if view and hasattr(view, "chart"):
            try:
                view.chart().zoomReset()
            except Exception:
                pass

    def set_zoom(self, level: float) -> None:
        """
        Set zoom level.
        Deprecated: With direct embedding, zooming is handled internally by the C++ widget (logical zoom)
        rather than scaling the widget (physical zoom).
        """
        self._zoom_level = level

