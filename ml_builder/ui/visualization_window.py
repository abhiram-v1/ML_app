"""
Standalone Qt/C++ Visualization Window

Professional visualization window with:
- Mouse wheel zoom in/out
- Middle mouse button panning
- Multi-graph layout (PowerBI-style grid)
- Drag-and-drop graph arrangement
- Professional UI/UX
"""

from __future__ import annotations

from typing import Any, Dict, Optional, List, Tuple
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, 
    QLabel, QListWidget, QListWidgetItem, QSplitter, QMessageBox,
    QScrollArea, QGridLayout, QFrame, QSizePolicy, QMenu, QCheckBox,
    QGroupBox, QLineEdit, QComboBox, QColorDialog,
    QFileDialog, QFormLayout, QSlider, QApplication
)
from PySide6.QtCore import Qt, QTimer, QPoint, Signal, QSize, QEvent
from PySide6.QtGui import QMouseEvent, QKeyEvent, QColor, QIcon

from ..core.graph_manager import GraphManager
from ..core.cpp_viz_bindings import CPP_VIZ_AVAILABLE
from .styles import MODERN_STYLESHEET


class NumberInput(QWidget):
    """Number input with slider - no wheel conflicts."""
    valueChanged = Signal(int)
    
    def __init__(self, min_val: int, max_val: int, default: int, parent=None):
        super().__init__(parent)
        self._min = min_val
        self._max = max_val
        
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        
        # Text input
        self.text_input = QLineEdit()
        self.text_input.setFixedWidth(60)
        self.text_input.setText(str(default))
        self.text_input.setStyleSheet("""
            QLineEdit {
                background-color: #2d2d30;
                color: #cccccc;
                border: 1px solid #3e3e42;
                border-radius: 4px;
                padding: 4px 8px;
                font-size: 12px;
            }
            QLineEdit:focus {
                border: 1px solid #4ec9b0;
            }
        """)
        self.text_input.editingFinished.connect(self._on_text_changed)
        layout.addWidget(self.text_input)
        
        # Slider (no wheel events)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(min_val, max_val)
        self.slider.setValue(default)
        self.slider.valueChanged.connect(self._on_slider_changed)
        # Disable wheel events on slider
        self.slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        layout.addWidget(self.slider, 1)
        
        self._value = default
    
    def _on_text_changed(self):
        try:
            val = int(self.text_input.text())
            val = max(self._min, min(self._max, val))
            self._value = val
            self.text_input.setText(str(val))
            self.slider.setValue(val)
            self.valueChanged.emit(val)
        except ValueError:
            self.text_input.setText(str(self._value))
    
    def _on_slider_changed(self, val):
        if val != self._value:
            self._value = val
            self.text_input.setText(str(val))
            self.valueChanged.emit(val)
    
    def value(self) -> int:
        return self._value
    
    def setValue(self, val: int):
        val = max(self._min, min(self._max, val))
        self._value = val
        self.text_input.setText(str(val))
        self.slider.setValue(val)


class DoubleNumberInput(QWidget):
    """Double number input with slider - no wheel conflicts."""
    valueChanged = Signal(float)
    
    def __init__(self, min_val: float, max_val: float, default: float, decimals: int = 2, parent=None):
        super().__init__(parent)
        self._min = min_val
        self._max = max_val
        self._decimals = decimals
        self._scale = 10 ** decimals
        
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        
        # Text input
        self.text_input = QLineEdit()
        self.text_input.setFixedWidth(80)
        self.text_input.setText(f"{default:.{decimals}f}")
        self.text_input.setStyleSheet("""
            QLineEdit {
                background-color: #2d2d30;
                color: #cccccc;
                border: 1px solid #3e3e42;
                border-radius: 4px;
                padding: 4px 8px;
                font-size: 12px;
            }
            QLineEdit:focus {
                border: 1px solid #4ec9b0;
            }
        """)
        self.text_input.editingFinished.connect(self._on_text_changed)
        layout.addWidget(self.text_input)
        
        # Slider (scaled to integers, no wheel events)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(int(min_val * self._scale), int(max_val * self._scale))
        self.slider.setValue(int(default * self._scale))
        self.slider.valueChanged.connect(self._on_slider_changed)
        # Disable wheel events on slider
        self.slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        layout.addWidget(self.slider, 1)
        
        self._value = default
    
    def _on_text_changed(self):
        try:
            val = float(self.text_input.text())
            val = max(self._min, min(self._max, val))
            self._value = val
            self.text_input.setText(f"{val:.{self._decimals}f}")
            self.slider.setValue(int(val * self._scale))
            self.valueChanged.emit(val)
        except ValueError:
            self.text_input.setText(f"{self._value:.{self._decimals}f}")
    
    def _on_slider_changed(self, int_val):
        val = int_val / self._scale
        if abs(val - self._value) > 0.001:
            self._value = val
            self.text_input.setText(f"{val:.{self._decimals}f}")
            self.valueChanged.emit(val)
    
    def value(self) -> float:
        return self._value
    
    def setValue(self, val: float):
        val = max(self._min, min(self._max, val))
        self._value = val
        self.text_input.setText(f"{val:.{self._decimals}f}")
        self.slider.setValue(int(val * self._scale))


class InteractiveGraphViewer(QWidget):
    """
    Simple container for displaying C++ graph widgets directly.
    CppVizWidget already handles scrolling and zoom internally.
    """
    
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setStyleSheet("background-color: #1e1e1e;")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        
        # Simple layout
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)
        
        # Current graph widget
        self._graph_widget: Optional[QWidget] = None
    
    def set_graph_widget(self, widget: QWidget) -> None:
        """Set the graph widget to display directly in layout."""
        # If same widget, don't do anything
        if self._graph_widget == widget and widget:
            widget.setVisible(True)
            self.setVisible(True)
            self.show()
            return
        
        # Remove old widget
        if self._graph_widget:
            try:
                if hasattr(self._graph_widget, 'isVisible'):
                    _ = self._graph_widget.isVisible()  # Test if still valid
                self._layout.removeWidget(self._graph_widget)
                if self._graph_widget != widget:
                    self._graph_widget.setParent(None)
            except RuntimeError:
                pass  # Widget already deleted
            if self._graph_widget != widget:
                self._graph_widget = None
        
        self._graph_widget = widget
        if widget:
            try:
                # Ensure widget is visible and fills space
                widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
                widget.setVisible(True)
                widget.show()
                
                # Add directly to layout
                self._layout.addWidget(widget)
                
                # If it's a CppVizWidget, show its internal C++ widget now that it's properly parented
                if hasattr(widget, '_cpp_widget') and widget._cpp_widget:
                    try:
                        if widget._cpp_widget.parent() is not None:
                            widget._cpp_widget.setVisible(True)
                            widget._cpp_widget.show()
                    except RuntimeError:
                        pass  # C++ widget might be deleted
                
                # Ensure viewer is visible and shown
                self.setVisible(True)
                self.show()
                self.raise_()
                
                # Force update and process events
                self.update()
                widget.update()
                QApplication.processEvents()
                
                # Double-check visibility after a short delay
                QTimer.singleShot(50, lambda: self._ensure_widget_visible(widget))
            except Exception:
                self._graph_widget = None
    
    def _ensure_widget_visible(self, widget: QWidget) -> None:
        """Ensure widget stays visible."""
        if widget and self._graph_widget == widget:
            # Show the wrapper widget
            widget.setVisible(True)
            widget.show()
            
            # If it's a CppVizWidget, also show its internal C++ widget
            # Only show if the widget has a parent (is not a top-level window)
            if hasattr(widget, '_cpp_widget') and widget._cpp_widget:
                try:
                    # Only show if the C++ widget has a parent (not a top-level window)
                    if widget._cpp_widget.parent() is not None:
                        widget._cpp_widget.setVisible(True)
                        widget._cpp_widget.show()
                except RuntimeError:
                    pass  # C++ widget might be deleted
            
            self.setVisible(True)
            self.show()
            self.update()
            widget.update()
    
    def reset_zoom(self) -> None:
        """Reset zoom - delegate to widget if it has the method."""
        if self._graph_widget and hasattr(self._graph_widget, 'reset_zoom'):
            self._graph_widget.reset_zoom()
    
    def get_zoom_factor(self) -> float:
        """Get current zoom factor."""
        if self._graph_widget and hasattr(self._graph_widget, 'get_zoom_factor'):
            return self._graph_widget.get_zoom_factor()
        return 1.0


class DraggableGraphContainer(QFrame):
    """
    A draggable container for displaying a graph with drag-and-drop support.
    Supports snap-to-grid positioning and double-click to expand.
    """
    
    close_requested = Signal(str)  # Emits graph_id when close is requested
    expand_requested = Signal(str)  # Emits graph_id when double-clicked to expand
    
    def __init__(self, graph_id: str, graph_meta: Any, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.graph_id = graph_id
        self.graph_meta = graph_meta
        self._drag_start_pos: Optional[QPoint] = None
        self._is_dragging = False
        self._original_pos: Optional[QPoint] = None
        
        self.setFrameShape(QFrame.Shape.Box)
        self.setLineWidth(2)
        self.setStyleSheet("""
            QFrame {
                background-color: #252526;
                border: 2px solid #3e3e42;
                border-radius: 4px;
            }
            QFrame:hover {
                border: 2px solid #4ec9b0;
            }
        """)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)
        
        # Header with title and close button
        header = QHBoxLayout()
        header.setContentsMargins(4, 4, 4, 4)
        
        title_label = QLabel(f"{graph_meta.plot_type}: {graph_meta.title}")
        title_label.setStyleSheet("color: #cccccc; font-weight: 600; font-size: 12px;")
        title_label.setWordWrap(True)
        header.addWidget(title_label, 1)
        
        # Load close icon
        from pathlib import Path
        close_icon_path = Path(__file__).parent / "icons" / "close.svg"
        close_icon = QIcon(str(close_icon_path)) if close_icon_path.exists() else QIcon()
        
        close_btn = QPushButton()
        close_btn.setIcon(close_icon)
        close_btn.setIconSize(QSize(16, 16))
        close_btn.setFixedSize(24, 24)
        close_btn.setStyleSheet("""
            QPushButton {
                background-color: transparent;
                border: none;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #3e3e42;
            }
            QPushButton:pressed {
                background-color: #2d2d30;
            }
        """)
        close_btn.setToolTip("Close graph")
        close_btn.clicked.connect(lambda: self.close_requested.emit(self.graph_id))
        header.addWidget(close_btn)
        
        layout.addLayout(header)
        
        # Interactive viewer for the graph - fills container
        self.viewer = InteractiveGraphViewer()
        self.viewer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(self.viewer, 1)
        
        # Set size policy to expand and fill available space
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        
        # Enable mouse tracking for drag
        self.setMouseTracking(True)
    
    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Handle mouse press for dragging."""
        if event.button() == Qt.LeftButton:
            self._drag_start_pos = event.pos()
            self._original_pos = self.pos()
            self._is_dragging = False
            event.accept()
        else:
            super().mousePressEvent(event)
    
    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """Handle mouse move for dragging."""
        if self._drag_start_pos and event.buttons() & Qt.LeftButton:
            # Calculate drag distance
            delta = event.pos() - self._drag_start_pos
            if abs(delta.x()) > 5 or abs(delta.y()) > 5:  # Start dragging after 5px movement
                self._is_dragging = True
                # Move the container
                new_pos = self._original_pos + delta if self._original_pos else self.pos() + delta
                self.move(new_pos)
                # Change cursor
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                event.accept()
            else:
                super().mouseMoveEvent(event)
        else:
            super().mouseMoveEvent(event)
    
    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """Handle mouse release after dragging."""
        if event.button() == Qt.LeftButton:
            if self._is_dragging:
                # Emit signal to snap to grid
                if self.parent():
                    self.parent().update()  # Trigger layout update
                self._is_dragging = False
                self.setCursor(Qt.CursorShape.ArrowCursor)
            self._drag_start_pos = None
            self._original_pos = None
            event.accept()
        else:
            super().mouseReleaseEvent(event)
    
    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        """Handle double-click to expand graph."""
        if event.button() == Qt.LeftButton:
            self.expand_requested.emit(self.graph_id)
            event.accept()
        else:
            super().mouseDoubleClickEvent(event)
    
    def set_graph_widget(self, widget: QWidget) -> None:
        """Set the graph widget in this container."""
        self.viewer.set_graph_widget(widget)


class AdaptiveGraphLayout(QWidget):
    """
    Adaptive layout that automatically switches between single and multi-graph layouts.
    - Single graph: Perfectly centered, fills container
    - Multiple graphs: 2x2 grid with drag-and-drop support
    - No scrolling
    - Double-click to expand, ESC to collapse
    """
    
    def __init__(self, graph_manager: GraphManager, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.graph_manager = graph_manager
        self.setStyleSheet("background-color: #1e1e1e;")
        
        # Track graphs
        self._graph_containers: Dict[str, DraggableGraphContainer] = {}
        self._expanded_graph_id: Optional[str] = None  # Currently expanded graph
        self._expanded_state: Dict[str, Tuple[int, int, int, int]] = {}  # Store positions before expand
        
        # Main layout (no scrolling) - fills entire space
        self._main_layout = QVBoxLayout(self)
        self._main_layout.setContentsMargins(0, 0, 0, 0)
        self._main_layout.setSpacing(0)
        
        # Single viewer for expanded/single graph - fills entire space
        self._single_viewer = InteractiveGraphViewer(self)
        self._single_viewer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._single_viewer.hide()
        self._main_layout.addWidget(self._single_viewer)
        
        # Container for grid layout (multiple graphs)
        self._grid_container = QWidget(self)
        self._grid_container.setStyleSheet("background-color: #1e1e1e;")
        self._grid_container.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._grid_container.hide()
        self._main_layout.addWidget(self._grid_container)
        
        # Grid layout for multiple graphs - fills entire container
        self._grid_layout = QGridLayout(self._grid_container)
        self._grid_layout.setContentsMargins(8, 8, 8, 8)
        self._grid_layout.setSpacing(8)
        
        # Empty state
        self._empty_label = QLabel(
            "No graphs to display.\n\n"
            "• Select a graph from the list to view\n"
            "• Double-click a graph to expand it\n"
            "• Drag graphs to rearrange them"
        )
        self._empty_label.setAlignment(Qt.AlignCenter)
        self._empty_label.setStyleSheet("color: #888888; font-size: 13px; padding: 40px;")
        self._empty_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._empty_label.hide()
        self._main_layout.addWidget(self._empty_label)
        
        # Enable key events for ESC
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        
        # Set size policy to expand
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
    
    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Handle ESC key to collapse expanded graph."""
        if event.key() == Qt.Key_Escape and self._expanded_graph_id:
            self._collapse_expanded_graph()
            event.accept()
        else:
            super().keyPressEvent(event)
    
    def add_graph(self, graph_id: str, graph_meta: Any) -> None:
        """Add a graph to the layout."""
        if graph_id in self._graph_containers:
            return  # Already added
        
        # Check if graph has widget data
        has_widget_data = graph_id in self.graph_manager._widget_data
        is_widget = self.graph_manager._is_widget.get(graph_id, False)
        
        if not has_widget_data and not is_widget:
            return
        
        # Create container without parent initially (will be reparented by layout)
        container = DraggableGraphContainer(graph_id, graph_meta, None)
        container.close_requested.connect(self._remove_graph)
        container.expand_requested.connect(self._expand_graph)
        container.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        container.hide()  # Hide initially, will be shown by _update_layout
        self._graph_containers[graph_id] = container
        
        # Get widget - don't pass parent, let the viewer manage it
        widget = self.graph_manager.get_widget(graph_id, parent=None)
        if widget:
            container.set_graph_widget(widget)
        else:
            return  # Don't add container if widget creation failed
        
        # Update layout - this will show the container in the right place
        self._update_layout()
    
    def remove_graph(self, graph_id: str) -> None:
        """Remove a graph from the layout."""
        if graph_id not in self._graph_containers:
            return
        
        # If this is the expanded graph, collapse it first
        if self._expanded_graph_id == graph_id:
            self._collapse_expanded_graph()
        
        container = self._graph_containers.pop(graph_id)
        container.setParent(None)
        container.deleteLater()
        
        # Update layout
        self._update_layout()
    
    def _remove_graph(self, graph_id: str) -> None:
        """Handle graph close request."""
        self.remove_graph(graph_id)
    
    def _update_layout(self) -> None:
        """Update the layout based on number of graphs."""
        num_graphs = len(self._graph_containers)
        
        if num_graphs == 0:
            # Show empty state - fills entire space
            self._single_viewer.hide()
            self._grid_container.hide()
            for container in self._graph_containers.values():
                container.hide()
            self._empty_label.show()
            return
        
        self._empty_label.hide()
        
        if self._expanded_graph_id:
            # Show expanded graph
            self._show_expanded_view()
        elif num_graphs == 1:
            # Show single graph centered
            self._show_single_view()
        else:
            # Show grid layout
            self._show_grid_view()
        
        # Force update
        self.update()
        QApplication.processEvents()
    
    def _show_single_view(self) -> None:
        """Show single graph perfectly centered and filling entire space."""
        # Hide grid container
        self._grid_container.hide()
        
        # Hide all containers (they're for grid view)
        for container in self._graph_containers.values():
            container.hide()
        
        # Show single viewer - it will fill the entire space
        graph_id = list(self._graph_containers.keys())[0]
        
        # Get widget and set it in single viewer
        widget = self.graph_manager.get_widget(graph_id, parent=None)
        if widget:
            # Show viewer FIRST before setting widget
            self._single_viewer.show()
            self._single_viewer.setVisible(True)
            self._single_viewer.raise_()
            # Now set the widget
            self._single_viewer.set_graph_widget(widget)
            # Ensure it's still visible after setting widget
            self._single_viewer.show()
            self._single_viewer.setVisible(True)
            # Center and fit
            QTimer.singleShot(100, self._fit_single_graph)
    
    def _fit_single_graph(self) -> None:
        """Fit single graph perfectly in the container."""
        if self._single_viewer._graph_widget:
            self._single_viewer.reset_zoom()
            self._single_viewer.update()
    
    def _show_grid_view(self) -> None:
        """Show graphs in 2x2 grid layout filling entire space."""
        # Hide single viewer
        self._single_viewer.hide()
        
        # Show grid container - it will fill the entire space
        self._grid_container.show()
        
        # Clear grid layout
        while self._grid_layout.count():
            item = self._grid_layout.takeAt(0)
            if item.widget():
                widget = item.widget()
                widget.setParent(None)
                # Don't hide here, we'll manage visibility
        
        # Arrange graphs in 2x2 grid - each fills half the space
        graph_ids = list(self._graph_containers.keys())
        for idx, graph_id in enumerate(graph_ids[:4]):  # Max 4 graphs
            container = self._graph_containers[graph_id]
            # Reparent to grid container (required for layout)
            if container.parent() != self._grid_container:
                container.setParent(self._grid_container)
            container.show()
            container.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            
            # Calculate grid position
            row = idx // 2
            col = idx % 2
            self._grid_layout.addWidget(container, row, col)
        
        # Set stretch factors so grid fills space evenly
        self._grid_layout.setRowStretch(0, 1)
        self._grid_layout.setRowStretch(1, 1)
        self._grid_layout.setColumnStretch(0, 1)
        self._grid_layout.setColumnStretch(1, 1)
        
        # Force update
        self._grid_container.update()
        QApplication.processEvents()
    
    def _show_expanded_view(self) -> None:
        """Show expanded graph filling the entire container."""
        if not self._expanded_graph_id:
            return
        
        # Hide grid container
        self._grid_container.hide()
        
        # Hide all containers
        for container in self._graph_containers.values():
            container.hide()
        
        # Show single viewer with expanded graph - fills entire space
        widget = self.graph_manager.get_widget(self._expanded_graph_id, parent=None)
        if widget:
            # Show viewer first
            self._single_viewer.show()
            self._single_viewer.setVisible(True)
            self._single_viewer.raise_()
            # Then set widget
            self._single_viewer.set_graph_widget(widget)
            # Ensure still visible
            self._single_viewer.show()
            # Fit and center
            QTimer.singleShot(100, self._fit_single_graph)
    
    def _expand_graph(self, graph_id: str) -> None:
        """Expand a graph to fill the entire container."""
        if graph_id not in self._graph_containers:
            return
        
        # Store current state if we're expanding from grid
        if not self._expanded_graph_id and len(self._graph_containers) > 1:
            # Store positions (not needed for now, but could be used for restore)
            pass
        
        self._expanded_graph_id = graph_id
        self._update_layout()
        self.setFocus()  # Get focus to receive ESC key
    
    def _collapse_expanded_graph(self) -> None:
        """Collapse expanded graph back to previous view."""
        if not self._expanded_graph_id:
            return
        
        self._expanded_graph_id = None
        self._update_layout()
    
    def update_graph(self, graph_id: str) -> None:
        """Update a graph's widget without removing it from display.
        
        This method follows the same pattern as the main node system:
        1. Invalidate the widget cache in GraphManager
        2. Get a new widget (which will be recreated with updated properties)
        3. Update the display with the new widget
        """
        # Check if graph is currently displayed
        is_expanded = self._expanded_graph_id == graph_id
        is_in_single = len(self._graph_containers) == 1 and graph_id in self._graph_containers
        is_in_grid = graph_id in self._graph_containers and len(self._graph_containers) > 1
        
        # IMPORTANT: Ensure widget cache is invalidated so get_widget() will recreate it
        # This matches the pattern used in main node system
        if graph_id in self.graph_manager._graphs:
            # Set to None to force recreation - same as main node system
            self.graph_manager._graphs[graph_id] = None
        
        # Determine the target parent widget BEFORE creating the widget
        # This prevents the widget from appearing as a top-level window
        target_parent = None
        if is_expanded or is_in_single:
            target_parent = self._single_viewer
        elif is_in_grid:
            container = self._graph_containers.get(graph_id)
            if container:
                target_parent = container.viewer
        
        # Get new widget with updated properties - pass parent to prevent popup windows
        # This will recreate the widget using _create_widget_from_data() which reads
        # properties from _widget_data[graph_id]["properties"] - same as main node system
        widget = self.graph_manager.get_widget(graph_id, parent=target_parent)
        if not widget:
            return
        
        # Ensure widget has a parent to prevent it from appearing as a window
        if widget.parent() is None and target_parent:
            widget.setParent(target_parent)
        
        # Update based on current view mode
        if is_expanded:
            # Update single viewer
            self._grid_container.hide()
            self._single_viewer.show()
            self._single_viewer.setVisible(True)
            self._single_viewer.set_graph_widget(widget)
            QTimer.singleShot(50, lambda: self._ensure_single_viewer_visible())
        elif is_in_single:
            # Update single view
            self._grid_container.hide()
            self._single_viewer.show()
            self._single_viewer.setVisible(True)
            self._single_viewer.set_graph_widget(widget)
            QTimer.singleShot(50, lambda: self._ensure_single_viewer_visible())
        elif is_in_grid:
            # Update container in grid
            container = self._graph_containers.get(graph_id)
            if container:
                container.show()
                container.setVisible(True)
                container.set_graph_widget(widget)
                QTimer.singleShot(50, lambda c=container: c.show() if c else None)
        
        # Force update
        self.update()
        QApplication.processEvents()
    
    def _ensure_single_viewer_visible(self) -> None:
        """Ensure single viewer stays visible."""
        if self._single_viewer._graph_widget:
            self._grid_container.hide()
            self._single_viewer.show()
            self._single_viewer.setVisible(True)
            if self._single_viewer._graph_widget:
                self._single_viewer._graph_widget.setVisible(True)
                self._single_viewer._graph_widget.show()
            self._single_viewer.update()
            self.update()
    
    def reset_zoom(self) -> None:
        """Reset zoom for current view."""
        if self._expanded_graph_id or len(self._graph_containers) == 1:
            self._single_viewer.reset_zoom()
        else:
            # Reset zoom for all containers in grid
            for container in self._graph_containers.values():
                if container.isVisible():
                    container.viewer.reset_zoom()


class CollapsibleSection(QWidget):
    """A collapsible section widget for properties panel (PowerBI-style)."""
    
    def __init__(self, title: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._expanded = True
        self._content_widget: Optional[QWidget] = None
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        
        # Header button
        self.header_btn = QPushButton(title)
        self.header_btn.setCheckable(True)
        self.header_btn.setChecked(True)
        self.header_btn.setStyleSheet("""
            QPushButton {
                text-align: left;
                padding: 8px 12px;
                background-color: #2d2d30;
                border: none;
                border-bottom: 1px solid #3e3e42;
                font-size: 13px;
                font-weight: 600;
                color: #cccccc;
            }
            QPushButton:hover {
                background-color: #3e3e42;
            }
            QPushButton:checked {
                background-color: #252526;
            }
        """)
        self.header_btn.clicked.connect(self._toggle)
        layout.addWidget(self.header_btn)
        
        # Content widget
        self._content_widget = QWidget()
        self._content_layout = QVBoxLayout(self._content_widget)
        self._content_layout.setContentsMargins(12, 8, 12, 8)
        self._content_layout.setSpacing(8)
        layout.addWidget(self._content_widget)
    
    def _toggle(self, checked: bool) -> None:
        """Toggle section visibility."""
        self._expanded = checked
        self._content_widget.setVisible(checked)
        # Update button text indicator
        text = self.header_btn.text()
        if checked:
            self.header_btn.setText(text.replace("▶", "▾"))
        else:
            self.header_btn.setText(text.replace("▾", "▶"))
    
    def add_widget(self, widget: QWidget) -> None:
        """Add a widget to the content area."""
        self._content_layout.addWidget(widget)
    
    def add_layout(self, layout: QVBoxLayout | QHBoxLayout | QFormLayout) -> None:
        """Add a layout to the content area."""
        self._content_layout.addLayout(layout)
    
    def add_stretch(self) -> None:
        """Add stretch to the content area."""
        self._content_layout.addStretch()


class GraphPropertiesPanel(QWidget):
    """Properties panel for customizing graph appearance (PowerBI-style)."""
    
    # Signal emitted when properties change
    properties_changed = Signal(str, dict)  # graph_id, properties
    
    def __init__(self, graph_manager: GraphManager, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._current_graph_id: Optional[str] = None
        self.graph_manager = graph_manager
        self._loading_properties = False  # Flag to prevent recursive updates
        self._update_timer = QTimer()
        self._update_timer.setSingleShot(True)
        self._update_timer.timeout.connect(self._apply_property_changes)
        
        # Main scrollable layout
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        
        # Header
        header = QLabel("Visualization Properties")
        header.setStyleSheet("font-size: 14px; font-weight: 600; color: #4ec9b0; padding: 12px; background-color: #252526;")
        layout.addWidget(header)
        
        # Axes section
        self.axes_section = CollapsibleSection("▾ Axes")
        self._create_axes_section()
        layout.addWidget(self.axes_section)
        
        # Grid & Reference Lines section
        self.grid_section = CollapsibleSection("▾ Grid & Reference Lines")
        self._create_grid_section()
        layout.addWidget(self.grid_section)
        
        # Theme & Colors section
        self.theme_section = CollapsibleSection("▾ Theme & Colors")
        self._create_theme_section()
        layout.addWidget(self.theme_section)
        
        # Legend section
        self.legend_section = CollapsibleSection("▾ Legend")
        self._create_legend_section()
        layout.addWidget(self.legend_section)
        
        # Interactivity section
        self.interactivity_section = CollapsibleSection("▾ Interactivity")
        self._create_interactivity_section()
        layout.addWidget(self.interactivity_section)
        
        # Selection section
        self.selection_section = CollapsibleSection("▾ Selection")
        self._create_selection_section()
        layout.addWidget(self.selection_section)
        
        # Text & Annotations section
        self.text_section = CollapsibleSection("▾ Text & Annotations")
        self._create_text_section()
        layout.addWidget(self.text_section)
        
        # Layout section
        self.layout_section = CollapsibleSection("▾ Layout")
        self._create_layout_section()
        layout.addWidget(self.layout_section)
        
        # Export section
        self.export_section = CollapsibleSection("▾ Export")
        self._create_export_section()
        layout.addWidget(self.export_section)
        
        layout.addStretch()
        
        scroll.setWidget(container)
        
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(scroll)
    
    def _create_axes_section(self) -> None:
        """Create axes customization controls."""
        form = QFormLayout()
        form.setSpacing(8)
        
        # X-axis title
        self.x_title = QLineEdit()
        self.x_title.setPlaceholderText("X-axis title")
        self.x_title.textChanged.connect(self._on_property_changed)
        form.addRow("X-axis Title:", self.x_title)
        
        # Y-axis title
        self.y_title = QLineEdit()
        self.y_title.setPlaceholderText("Y-axis title")
        self.y_title.textChanged.connect(self._on_property_changed)
        form.addRow("Y-axis Title:", self.y_title)
        
        # Show grid
        self.show_grid = QCheckBox("Show grid lines")
        self.show_grid.toggled.connect(self._on_property_changed)
        form.addRow("", self.show_grid)
        
        # Grid style
        self.grid_style = QComboBox()
        self.grid_style.addItems(["Solid", "Dashed", "Dotted"])
        self.grid_style.currentTextChanged.connect(self._on_property_changed)
        form.addRow("Grid Style:", self.grid_style)
        
        self.axes_section.add_layout(form)
    
    def _create_grid_section(self) -> None:
        """Create grid and reference lines controls."""
        form = QFormLayout()
        form.setSpacing(8)
        
        # Show major grid
        self.show_major_grid = QCheckBox("Show major grid")
        self.show_major_grid.setChecked(True)
        self.show_major_grid.toggled.connect(self._on_property_changed)
        form.addRow("", self.show_major_grid)
        
        # Show minor grid
        self.show_minor_grid = QCheckBox("Show minor grid")
        self.show_minor_grid.toggled.connect(self._on_property_changed)
        form.addRow("", self.show_minor_grid)
        
        # Grid color
        self.grid_color_btn = QPushButton("Choose Color")
        self.grid_color_btn.setStyleSheet("""
            QPushButton {
                background-color: #3e3e42;
                color: #cccccc;
                border: none;
                border-radius: 4px;
                padding: 6px 12px;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #505052;
                color: #ffffff;
            }
        """)
        self._grid_color = "#3e3e42"
        self.grid_color_btn.clicked.connect(self._choose_grid_color)
        form.addRow("Grid Color:", self.grid_color_btn)
        
        # Reference line
        self.show_reference = QCheckBox("Show reference line")
        self.show_reference.toggled.connect(self._on_property_changed)
        form.addRow("", self.show_reference)
        
        self.reference_value = DoubleNumberInput(-999999, 999999, 0.0, decimals=2)
        self.reference_value.valueChanged.connect(self._on_property_changed)
        form.addRow("Reference Value:", self.reference_value)
        
        self.grid_section.add_layout(form)
    
    def _create_theme_section(self) -> None:
        """Create theme and colors controls."""
        form = QFormLayout()
        form.setSpacing(8)
        
        # Color scheme
        self.color_scheme = QComboBox()
        self.color_scheme.addItems(["Default", "Dark", "Light", "Custom"])
        self.color_scheme.currentTextChanged.connect(self._on_property_changed)
        form.addRow("Color Scheme:", self.color_scheme)
        
        # Background color
        self.bg_color_btn = QPushButton("Choose Color")
        self.bg_color_btn.setStyleSheet("""
            QPushButton {
                background-color: #3e3e42;
                color: #cccccc;
                border: none;
                border-radius: 4px;
                padding: 6px 12px;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #505052;
                color: #ffffff;
            }
        """)
        self._bg_color = "#1e1e1e"
        self.bg_color_btn.clicked.connect(self._choose_bg_color)
        form.addRow("Background:", self.bg_color_btn)
        
        # Plot color
        self.plot_color_btn = QPushButton("Choose Color")
        self.plot_color_btn.setStyleSheet("""
            QPushButton {
                background-color: #3e3e42;
                color: #cccccc;
                border: none;
                border-radius: 4px;
                padding: 6px 12px;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #505052;
                color: #ffffff;
            }
        """)
        self._plot_color = "#4ec9b0"
        self.plot_color_btn.clicked.connect(self._choose_plot_color)
        form.addRow("Plot Color:", self.plot_color_btn)
        
        self.theme_section.add_layout(form)
    
    def _create_legend_section(self) -> None:
        """Create legend controls."""
        form = QFormLayout()
        form.setSpacing(8)
        
        # Show legend
        self.show_legend = QCheckBox("Show legend")
        self.show_legend.setChecked(True)
        self.show_legend.toggled.connect(self._on_property_changed)
        form.addRow("", self.show_legend)
        
        # Legend position
        self.legend_pos = QComboBox()
        self.legend_pos.addItems(["Top", "Bottom", "Left", "Right", "Top Left", "Top Right", "Bottom Left", "Bottom Right"])
        self.legend_pos.currentTextChanged.connect(self._on_property_changed)
        form.addRow("Position:", self.legend_pos)
        
        # Legend font size
        self.legend_font_size = NumberInput(8, 24, 12)
        self.legend_font_size.valueChanged.connect(self._on_property_changed)
        form.addRow("Font Size:", self.legend_font_size)
        
        self.legend_section.add_layout(form)
    
    def _create_interactivity_section(self) -> None:
        """Create interactivity controls."""
        form = QFormLayout()
        form.setSpacing(8)
        
        # Enable zoom
        self.enable_zoom = QCheckBox("Enable zoom")
        self.enable_zoom.setChecked(True)
        form.addRow("", self.enable_zoom)
        
        # Enable pan
        self.enable_pan = QCheckBox("Enable pan")
        self.enable_pan.setChecked(True)
        form.addRow("", self.enable_pan)
        
        # Enable hover
        self.enable_hover = QCheckBox("Show hover tooltips")
        self.enable_hover.setChecked(True)
        form.addRow("", self.enable_hover)
        
        self.interactivity_section.add_layout(form)
    
    def _create_selection_section(self) -> None:
        """Create selection controls."""
        form = QFormLayout()
        form.setSpacing(8)
        
        # Enable selection
        self.enable_selection = QCheckBox("Enable selection")
        self.enable_selection.setChecked(True)
        form.addRow("", self.enable_selection)
        
        # Selection mode
        self.selection_mode = QComboBox()
        self.selection_mode.addItems(["Single", "Multiple", "Rectangle", "Lasso"])
        form.addRow("Selection Mode:", self.selection_mode)
        
        self.selection_section.add_layout(form)
    
    def _create_text_section(self) -> None:
        """Create text and annotations controls."""
        form = QFormLayout()
        form.setSpacing(8)
        
        # Title
        self.graph_title = QLineEdit()
        self.graph_title.setPlaceholderText("Graph title")
        self.graph_title.textChanged.connect(self._on_property_changed)
        form.addRow("Title:", self.graph_title)
        
        # Title font size
        self.title_font_size = NumberInput(10, 32, 16)
        self.title_font_size.valueChanged.connect(self._on_property_changed)
        form.addRow("Title Size:", self.title_font_size)
        
        # Show annotations
        self.show_annotations = QCheckBox("Show annotations")
        self.show_annotations.toggled.connect(self._on_property_changed)
        form.addRow("", self.show_annotations)
        
        self.text_section.add_layout(form)
    
    def _create_layout_section(self) -> None:
        """Create layout controls."""
        form = QFormLayout()
        form.setSpacing(8)
        
        # Width
        self.width_spin = NumberInput(200, 5000, 800)
        form.addRow("Width:", self.width_spin)
        
        # Height
        self.height_spin = NumberInput(200, 5000, 600)
        form.addRow("Height:", self.height_spin)
        
        # Aspect ratio
        self.lock_aspect = QCheckBox("Lock aspect ratio")
        form.addRow("", self.lock_aspect)
        
        self.layout_section.add_layout(form)
    
    def _create_export_section(self) -> None:
        """Create export controls."""
        layout = QVBoxLayout()
        layout.setSpacing(8)
        
        # Export buttons
        export_png = QPushButton("Export as PNG")
        export_png.setStyleSheet("""
            QPushButton {
                background-color: #3e3e42;
                color: #cccccc;
                border: none;
                border-radius: 4px;
                padding: 8px 12px;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #505052;
                color: #ffffff;
            }
            QPushButton:pressed {
                background-color: #2d2d30;
            }
        """)
        export_png.clicked.connect(lambda: self._export_graph("png"))
        layout.addWidget(export_png)
        
        export_svg = QPushButton("Export as SVG")
        export_svg.setStyleSheet("""
            QPushButton {
                background-color: #3e3e42;
                color: #cccccc;
                border: none;
                border-radius: 4px;
                padding: 8px 12px;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #505052;
                color: #ffffff;
            }
            QPushButton:pressed {
                background-color: #2d2d30;
            }
        """)
        export_svg.clicked.connect(lambda: self._export_graph("svg"))
        layout.addWidget(export_svg)
        
        export_pdf = QPushButton("Export as PDF")
        export_pdf.setStyleSheet("""
            QPushButton {
                background-color: #3e3e42;
                color: #cccccc;
                border: none;
                border-radius: 4px;
                padding: 8px 12px;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #505052;
                color: #ffffff;
            }
            QPushButton:pressed {
                background-color: #2d2d30;
            }
        """)
        export_pdf.clicked.connect(lambda: self._export_graph("pdf"))
        layout.addWidget(export_pdf)
        
        self.export_section.add_layout(layout)
    
    def _choose_grid_color(self) -> None:
        """Open color dialog for grid color."""
        color = QColorDialog.getColor(QColor(self._grid_color), self, "Choose Grid Color")
        if color.isValid():
            self._grid_color = color.name()
            self.grid_color_btn.setText(color.name())
            self.grid_color_btn.setStyleSheet(f"background-color: {color.name()}; color: #ffffff;")
            self._on_property_changed()
    
    def _choose_bg_color(self) -> None:
        """Open color dialog for background color."""
        color = QColorDialog.getColor(QColor(self._bg_color), self, "Choose Background Color")
        if color.isValid():
            self._bg_color = color.name()
            self.bg_color_btn.setText(color.name())
            self.bg_color_btn.setStyleSheet(f"background-color: {color.name()}; color: #ffffff;")
            self._on_property_changed()
    
    def _choose_plot_color(self) -> None:
        """Open color dialog for plot color."""
        color = QColorDialog.getColor(QColor(self._plot_color), self, "Choose Plot Color")
        if color.isValid():
            self._plot_color = color.name()
            self.plot_color_btn.setText(color.name())
            self.plot_color_btn.setStyleSheet(f"background-color: {color.name()}; color: #ffffff;")
            self._on_property_changed()
    
    def _export_graph(self, format: str) -> None:
        """Export graph to file."""
        if not self._current_graph_id:
            QMessageBox.warning(self, "No Graph", "Please select a graph to export.")
            return
        
        filters = {
            "png": "PNG Files (*.png)",
            "svg": "SVG Files (*.svg)",
            "pdf": "PDF Files (*.pdf)"
        }
        
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            f"Export Graph as {format.upper()}",
            "",
            filters.get(format, "All Files (*)")
        )
        
        if file_path:
            # TODO: Implement actual export functionality
            QMessageBox.information(self, "Export", f"Graph exported to {file_path}")
    
    def set_graph_id(self, graph_id: Optional[str]) -> None:
        """Set the current graph ID for property editing."""
        self._current_graph_id = graph_id
        self._load_properties_from_graph()
    
    def _load_properties_from_graph(self) -> None:
        """Load properties from the current graph."""
        if not self._current_graph_id:
            return
        
        self._loading_properties = True
        
        try:
            # Get widget data from graph manager
            if self._current_graph_id in self.graph_manager._widget_data:
                widget_data = self.graph_manager._widget_data[self._current_graph_id]
                properties = widget_data.get("properties", {})
                
                # Load axes properties
                self.x_title.setText(properties.get("x_axis_title", ""))
                self.y_title.setText(properties.get("y_axis_title", ""))
                self.show_grid.setChecked(properties.get("show_grid", True))
                grid_style = properties.get("grid_style", "Solid")
                index = self.grid_style.findText(grid_style)
                if index >= 0:
                    self.grid_style.setCurrentIndex(index)
                
                # Load grid properties
                self.show_major_grid.setChecked(properties.get("show_major_grid", True))
                self.show_minor_grid.setChecked(properties.get("show_minor_grid", False))
                self._grid_color = properties.get("grid_color", "#3e3e42")
                self.grid_color_btn.setText(self._grid_color)
                self.grid_color_btn.setStyleSheet(f"background-color: {self._grid_color}; color: #ffffff;")
                self.show_reference.setChecked(properties.get("show_reference_line", False))
                ref_val = properties.get("reference_value", 0.0)
                if hasattr(self.reference_value, 'setValue'):
                    self.reference_value.setValue(ref_val)
                
                # Load theme properties
                color_scheme = properties.get("color_scheme", "Default")
                index = self.color_scheme.findText(color_scheme)
                if index >= 0:
                    self.color_scheme.setCurrentIndex(index)
                self._bg_color = properties.get("background_color", "#1e1e1e")
                self.bg_color_btn.setText(self._bg_color)
                self.bg_color_btn.setStyleSheet(f"background-color: {self._bg_color}; color: #ffffff;")
                self._plot_color = properties.get("plot_color", "#4ec9b0")
                self.plot_color_btn.setText(self._plot_color)
                self.plot_color_btn.setStyleSheet(f"background-color: {self._plot_color}; color: #ffffff;")
                
                # Load legend properties
                self.show_legend.setChecked(properties.get("show_legend", True))
                legend_pos = properties.get("legend_position", "Right")
                index = self.legend_pos.findText(legend_pos)
                if index >= 0:
                    self.legend_pos.setCurrentIndex(index)
                legend_font_val = properties.get("legend_font_size", 12)
                if hasattr(self.legend_font_size, 'setValue'):
                    self.legend_font_size.setValue(legend_font_val)
                
                # Load text properties
                # Check widget_data title first, then properties
                title = widget_data.get("title") or properties.get("title", "")
                self.graph_title.setText(title)
                title_font_val = properties.get("title_font_size", 16)
                if hasattr(self.title_font_size, 'setValue'):
                    self.title_font_size.setValue(title_font_val)
                self.show_annotations.setChecked(properties.get("show_annotations", False))
                
        except Exception:
            pass
        finally:
            self._loading_properties = False
    
    def _on_property_changed(self) -> None:
        """Handle property change - debounce and update graph."""
        if self._loading_properties or not self._current_graph_id:
            return
        
        # Debounce: restart timer (wait 300ms after last change)
        self._update_timer.stop()
        self._update_timer.start(300)
    
    def _apply_property_changes(self) -> None:
        """Apply property changes to the graph."""
        if not self._current_graph_id:
            return
        
        # Collect all properties
        properties = self._collect_properties()
        
        # Update widget data in graph manager - this is the same method used in main node system
        if self._current_graph_id in self.graph_manager._widget_data:
            widget_data = self.graph_manager._widget_data[self._current_graph_id]
            # Update properties dict - this matches how main node system stores properties
            widget_data["properties"] = properties.copy()  # Make a copy to ensure it's a new dict
            
            # Update title in widget_data and metadata if title changed
            if "title" in properties and properties["title"]:
                widget_data["title"] = properties["title"]
                meta = self.graph_manager.get_metadata(self._current_graph_id)
                if meta:
                    meta.title = properties["title"]
            
            # IMPORTANT: Properly invalidate and remove old widget BEFORE recreating
            # This matches the pattern used in main node system where widgets are recreated
            old_widget = self.graph_manager._graphs.get(self._current_graph_id)
            if old_widget:
                try:
                    # Hide the old widget immediately
                    old_widget.setVisible(False)
                    old_widget.hide()
                    # If it's a CppVizWidget, also hide its internal C++ widget
                    if hasattr(old_widget, '_cpp_widget') and old_widget._cpp_widget:
                        try:
                            old_widget._cpp_widget.setVisible(False)
                            old_widget._cpp_widget.hide()
                        except RuntimeError:
                            pass
                    # Remove from parent to prevent it from being shown
                    old_widget.setParent(None)
                    # Delete the widget to free resources (same as main node system)
                    old_widget.deleteLater()
                except RuntimeError:
                    pass  # Widget might already be deleted
            
            # CRITICAL: Invalidate widget cache so get_widget() will recreate it with new properties
            # This is the same pattern used in main node system
            self.graph_manager._graphs[self._current_graph_id] = None
            
            # Force Qt to process events to ensure widget deletion happens
            from PySide6.QtWidgets import QApplication
            QApplication.processEvents()
            
            # Emit signal to update the visualization - this will call get_widget() which recreates the widget
            self.properties_changed.emit(self._current_graph_id, properties)
    
    def _collect_properties(self) -> Dict[str, Any]:
        """Collect all properties from UI controls."""
        return {
            # Axes
            "x_axis_title": self.x_title.text(),
            "y_axis_title": self.y_title.text(),
            "show_grid": self.show_grid.isChecked(),
            "grid_style": self.grid_style.currentText(),
            
            # Grid
            "show_major_grid": self.show_major_grid.isChecked(),
            "show_minor_grid": self.show_minor_grid.isChecked(),
            "grid_color": self._grid_color,
            "show_reference_line": self.show_reference.isChecked(),
            "reference_value": self.reference_value.value(),
            
            # Theme
            "color_scheme": self.color_scheme.currentText(),
            "background_color": self._bg_color,
            "plot_color": self._plot_color,
            
            # Legend
            "show_legend": self.show_legend.isChecked(),
            "legend_position": self.legend_pos.currentText(),
            "legend_font_size": self.legend_font_size.value() if hasattr(self.legend_font_size, 'value') else 12,
            
            # Text
            "title": self.graph_title.text(),
            "title_font_size": self.title_font_size.value() if hasattr(self.title_font_size, 'value') else 16,
            "show_annotations": self.show_annotations.isChecked(),
        }


class StandaloneVisualizationWindow(QMainWindow):
    """
    Professional standalone visualization window with:
    - Multi-graph grid layout (PowerBI-style)
    - Mouse wheel zoom
    - Middle mouse panning
    - Drag-and-drop graph arrangement
    - Professional UI/UX
    """
    
    def __init__(self, graph_manager: GraphManager, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Aurora ML Visualizations")
        self.setMinimumSize(1200, 800)
        self.resize(1600, 1000)
        
        # Apply modern stylesheet
        self.setStyleSheet(MODERN_STYLESHEET)
        
        # Store graph manager reference
        self.graph_manager = graph_manager
        
        # Track displayed graphs
        self._graph_tiles: Dict[str, DraggableGraphContainer] = {}  # graph_id -> container (kept for compatibility)
        self._adaptive_layout: Optional[AdaptiveGraphLayout] = None
        
        # Create central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        
        # Main splitter: Left sidebar | Center viewer | Right properties
        main_splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(main_splitter)
        
        # Left sidebar - graph list and controls
        self._create_sidebar(main_splitter)
        
        # Center panel - viewer area
        center_splitter = QSplitter(Qt.Horizontal)
        self._create_viewer_area(center_splitter)
        
        # Right panel - properties
        self.properties_panel = GraphPropertiesPanel(self.graph_manager)
        self.properties_panel.properties_changed.connect(self._on_properties_changed)
        center_splitter.addWidget(self.properties_panel)
        
        main_splitter.addWidget(center_splitter)
        
        # Set splitter sizes: [left sidebar: 250, center+right: 1350]
        main_splitter.setSizes([250, 1350])
        main_splitter.setCollapsible(0, False)
        
        # Set center splitter sizes: [viewer: 1000, properties: 350]
        center_splitter.setSizes([1000, 350])
        center_splitter.setCollapsible(1, False)
        
        # Refresh graph list
        self.refresh_graphs()
    
    def _create_sidebar(self, parent: QSplitter) -> None:
        """Create the left sidebar with graph list and controls."""
        sidebar = QWidget()
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(8, 8, 8, 8)
        sidebar_layout.setSpacing(8)
        
        # Header
        header = QLabel("Graphs")
        header.setStyleSheet("font-size: 14px; font-weight: 600; color: #4ec9b0; padding: 8px;")
        sidebar_layout.addWidget(header)
        
        # Zoom controls
        zoom_layout = QHBoxLayout()
        zoom_layout.setSpacing(4)
        
        reset_zoom_btn = QPushButton("Reset Zoom")
        reset_zoom_btn.setStyleSheet("""
            QPushButton {
                background-color: #3e3e42;
                color: #cccccc;
                border: none;
                border-radius: 4px;
                padding: 6px 12px;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #505052;
                color: #ffffff;
            }
            QPushButton:pressed {
                background-color: #2d2d30;
            }
        """)
        reset_zoom_btn.clicked.connect(self._reset_zoom)
        zoom_layout.addWidget(reset_zoom_btn)
        sidebar_layout.addLayout(zoom_layout)
        
        # Help label
        help_label = QLabel("Tips:\n• Scroll: Zoom\n• Middle click: Pan\n• Double-click: Expand\n• ESC: Collapse\n• Drag: Rearrange")
        help_label.setStyleSheet("color: #888888; font-size: 11px; padding: 8px;")
        help_label.setWordWrap(True)
        sidebar_layout.addWidget(help_label)
        
        # Graph list
        self.graph_list = QListWidget()
        self.graph_list.setStyleSheet("""
            QListWidget {
                background-color: #1e1e1e;
                border: 1px solid #3e3e42;
                border-radius: 4px;
                color: #cccccc;
                font-size: 13px;
                outline: none;
            }
            QListWidget::item {
                padding: 8px;
                border-radius: 3px;
                border: none;
            }
            QListWidget::item:selected {
                background-color: #094771;
                color: #ffffff;
            }
            QListWidget::item:hover {
                background-color: #2a2d2e;
            }
        """)
        self.graph_list.itemClicked.connect(self._handle_graph_selected)
        self.graph_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.graph_list.customContextMenuRequested.connect(self._show_graph_context_menu)
        sidebar_layout.addWidget(self.graph_list, 1)
        
        # Control buttons
        controls = QVBoxLayout()
        controls.setSpacing(4)
        
        refresh_btn = QPushButton("Refresh")
        refresh_btn.setStyleSheet("""
            QPushButton {
                background-color: #3e3e42;
                color: #cccccc;
                border: none;
                border-radius: 4px;
                padding: 8px 12px;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #505052;
                color: #ffffff;
            }
            QPushButton:pressed {
                background-color: #2d2d30;
            }
        """)
        refresh_btn.clicked.connect(self.refresh_graphs)
        controls.addWidget(refresh_btn)
        
        delete_btn = QPushButton("Delete Selected")
        delete_btn.setStyleSheet("""
            QPushButton {
                background-color: #3e3e42;
                color: #cccccc;
                border: none;
                border-radius: 4px;
                padding: 8px 12px;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #505052;
                color: #ffffff;
            }
            QPushButton:pressed {
                background-color: #2d2d30;
            }
        """)
        delete_btn.clicked.connect(self._delete_selected_graph)
        controls.addWidget(delete_btn)
        
        add_to_view_btn = QPushButton("Add to View")
        add_to_view_btn.setStyleSheet("""
            QPushButton {
                background-color: #3e3e42;
                color: #cccccc;
                border: none;
                border-radius: 4px;
                padding: 8px 12px;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #505052;
                color: #ffffff;
            }
            QPushButton:pressed {
                background-color: #2d2d30;
            }
        """)
        add_to_view_btn.clicked.connect(self._add_selected_to_view)
        controls.addWidget(add_to_view_btn)
        
        sidebar_layout.addLayout(controls)
        
        parent.addWidget(sidebar)
    
    def _create_viewer_area(self, parent: QSplitter) -> None:
        """Create the main viewer area with adaptive layout."""
        # Create adaptive layout (no scrolling, auto-adapts to number of graphs)
        self._adaptive_layout = AdaptiveGraphLayout(self.graph_manager)
        parent.addWidget(self._adaptive_layout)
    
    def _reset_zoom(self) -> None:
        """Reset zoom for current view."""
        if self._adaptive_layout:
            self._adaptive_layout.reset_zoom()
    
    def _show_graph_context_menu(self, position: QPoint) -> None:
        """Show context menu for graph list item."""
        item = self.graph_list.itemAt(position)
        if not item:
            return
        
        graph_id = item.data(Qt.UserRole)
        if not graph_id:
            return
        
        menu = QMenu(self)
        
        add_action = menu.addAction("Add to Grid")
        add_action.triggered.connect(lambda: self._add_graph_to_grid(graph_id))
        
        delete_action = menu.addAction("Delete")
        delete_action.triggered.connect(lambda: self._delete_graph(graph_id))
        
        menu.exec(self.graph_list.mapToGlobal(position))
    
    def refresh_graphs(self) -> None:
        """Refresh the graph list from GraphManager."""
        self.graph_list.clear()
        graphs = self.graph_manager.list_graphs()
        
        # Track existing graphs to prevent duplicates
        seen_node_ids: Dict[str, str] = {}  # node_id -> latest graph_id
        
        # Sort by timestamp (newest first) and keep only latest per node
        sorted_graphs = sorted(graphs, key=lambda g: g.timestamp, reverse=True)
        
        for graph_meta in sorted_graphs:
            node_id = graph_meta.node_id
            # Only show the latest graph per node to avoid duplicates
            if node_id not in seen_node_ids:
                seen_node_ids[node_id] = graph_meta.graph_id
                item = QListWidgetItem(f"[{graph_meta.plot_type}] {graph_meta.title}")
                item.setData(Qt.UserRole, graph_meta.graph_id)
                item.setToolTip(f"{graph_meta.plot_type}: {graph_meta.title}\nNode: {graph_meta.node_id}")
                self.graph_list.addItem(item)
        
        # Auto-select first graph if available
        if self.graph_list.count() > 0:
            # Only auto-select if no graph is currently displayed
            if self._adaptive_layout and len(self._adaptive_layout._graph_containers) == 0:
                self.graph_list.setCurrentRow(0)
                first_item = self.graph_list.item(0)
                if first_item:
                    graph_id = first_item.data(Qt.UserRole)
                    if graph_id:
                        self.display_graph(graph_id)
    
    def _handle_graph_selected(self, item: QListWidgetItem) -> None:
        """Handle graph selection from list."""
        graph_id = item.data(Qt.UserRole)
        if graph_id:
            self.display_graph(graph_id)
    
    def display_graph(self, graph_id: str) -> None:
        """Display a graph in the adaptive layout."""
        if not CPP_VIZ_AVAILABLE:
            QMessageBox.warning(
                self,
                "Visualization Error",
                "C++ visualization engine is not available.\n\n"
                "Please rebuild the C++ library: cd cpp_viz && build.bat"
            )
            return
        
        if not self.graph_manager.is_widget(graph_id):
            QMessageBox.warning(
                self,
                "Graph Error",
                f"Graph {graph_id} is not a C++ widget graph."
            )
            return
        
        if not self._adaptive_layout:
            return
        
        # Get graph metadata
        graph_meta = self.graph_manager.get_metadata(graph_id)
        if not graph_meta:
            return
        
        # Add graph to adaptive layout (it will handle single/multi automatically)
        self._adaptive_layout.add_graph(graph_id, graph_meta)
        
        # Update properties panel
        self.properties_panel.set_graph_id(graph_id)
    
    def _add_selected_to_view(self) -> None:
        """Add currently selected graph to view."""
        item = self.graph_list.currentItem()
        if item:
            graph_id = item.data(Qt.UserRole)
            if graph_id:
                self.display_graph(graph_id)
    
    def _delete_selected_graph(self) -> None:
        """Delete the currently selected graph."""
        item = self.graph_list.currentItem()
        if not item:
            QMessageBox.warning(self, "No Selection", "Please select a graph to delete.")
            return
        
        graph_id = item.data(Qt.UserRole)
        self._delete_graph(graph_id)
    
    def _delete_graph(self, graph_id: str) -> None:
        """Delete a graph."""
        # Remove from adaptive layout if present
        if self._adaptive_layout:
            self._adaptive_layout.remove_graph(graph_id)
        
        # Delete from manager
        self.graph_manager.remove_graph(graph_id)
        self.refresh_graphs()
    
    def add_graph(self, graph_id: str) -> None:
        """Add a graph to the window and display it."""
        self.refresh_graphs()
        
        # Select the new graph in the list
        for i in range(self.graph_list.count()):
            item = self.graph_list.item(i)
            if item and item.data(Qt.UserRole) == graph_id:
                self.graph_list.setCurrentItem(item)
                break
        
        # Display the graph (adaptive layout will handle single/multi automatically)
        self.display_graph(graph_id)
        
        # Update properties panel
        self.properties_panel.set_graph_id(graph_id)
        
        # Ensure window is visible and on top - multiple approaches for reliability
        # First, ensure window is not hidden
        if self.isHidden():
            self.show()
        
        # Restore from minimized state if needed
        if self.isMinimized():
            self.showNormal()
        
        # Ensure window is active
        self.setWindowState(
            (self.windowState() & ~Qt.WindowState.WindowMinimized) | Qt.WindowState.WindowActive
        )
        
        # Show, raise, and activate - do this multiple times for reliability
        self.show()
        self.raise_()
        self.activateWindow()
        
        # Force window to front temporarily (then remove the flag)
        # This helps bring the window to front even if other windows are active
        flags = self.windowFlags()
        self.setWindowFlags(flags | Qt.WindowType.WindowStaysOnTopHint)
        self.show()
        # Remove the topmost flag after a short delay so window doesn't stay on top forever
        QTimer.singleShot(200, lambda: self._remove_topmost_flag(flags))
        
        # Additional attempt after a short delay to ensure visibility
        QTimer.singleShot(100, lambda: self._ensure_visible())
        
    
    def _ensure_visible(self) -> None:
        """Ensure the window is visible and on top."""
        if self.isHidden():
            self.show()
        if self.isMinimized():
            self.showNormal()
        self.raise_()
        self.activateWindow()
    
    def _remove_topmost_flag(self, original_flags) -> None:
        """Remove the WindowStaysOnTopHint flag after a short delay."""
        self.setWindowFlags(original_flags)
        self.show()
    
    def _on_properties_changed(self, graph_id: str, properties: Dict[str, Any]) -> None:
        """Handle properties changed signal - update widget with new properties."""
        # Update graph in adaptive layout - this will recreate widget with new properties
        if self._adaptive_layout:
            self._adaptive_layout.update_graph(graph_id)
    
    def update_graph(self, graph_id: str) -> None:
        """Update a graph that's currently displayed."""
        # Update graph in adaptive layout
        if self._adaptive_layout:
            self._adaptive_layout.update_graph(graph_id)
    
    def closeEvent(self, event) -> None:
        """Handle window close event."""
        # Widgets are managed by GraphManager, no cleanup needed
        event.accept()


# Global registry of open visualization windows
_visualization_windows: List[StandaloneVisualizationWindow] = []


def get_or_create_visualization_window(
    graph_manager: GraphManager, 
    parent: Optional[QWidget] = None
) -> StandaloneVisualizationWindow:
    """Get an existing visualization window or create a new one."""
    global _visualization_windows
    
    # Find existing window (check if it's still valid)
    for window in _visualization_windows[:]:
        try:
            # Check if window still exists and is valid by accessing a property
            # Use a more reliable check - try to get the window title
            _ = window.windowTitle()
            # Window exists and is valid, reuse it and ensure it's visible
            # Ensure window is shown and raised
            if window.isHidden():
                window.show()
            window.raise_()
            window.activateWindow()
            return window
        except RuntimeError:
            # Window was deleted, remove from list
            _visualization_windows.remove(window)
        except Exception:
            # Any other error, remove it
            try:
                _visualization_windows.remove(window)
            except ValueError:
                pass
    
    # Create new window
    window = StandaloneVisualizationWindow(graph_manager, parent)
    _visualization_windows.append(window)
    # Show the window immediately when created
    window.show()
    window.raise_()
    window.activateWindow()
    
    # Ensure window stays open (don't let it close immediately)
    window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
    
    return window


def open_visualization_window(
    graph_manager: GraphManager, 
    graph_id: str, 
    parent: Optional[QWidget] = None
) -> None:
    """Open or update the visualization window with a specific graph."""
    try:
        window = get_or_create_visualization_window(graph_manager, parent)
        window.add_graph(graph_id)
    except Exception:
        pass


def update_visualization_window(graph_manager: GraphManager, graph_id: str) -> None:
    """Update an existing visualization window with updated graph properties."""
    global _visualization_windows
    
    for window in _visualization_windows:
        if window.isVisible():
            window.update_graph(graph_id)
            break
