from __future__ import annotations

import uuid
import random
from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal, QTimer
from PySide6.QtGui import QBrush, QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPainterPathStroker, QPen
from PySide6.QtWidgets import (
    QDialog,
    QGraphicsBlurEffect,
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsProxyWidget,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
    QMenu,
    QWidget,
    QHBoxLayout,
    QVBoxLayout,
    QPushButton,
)
from PySide6.QtCore import Qt, Signal

from ..core.nodes import Connection, NodeDefinition, NodeInstance, NodeRegistry, PortDirection, PortSpec, NodeStatus
from ..core.pipeline import GraphModel
from .constants import DATASET_MIME_TYPE, MODEL_MIME_TYPE, NODE_MIME_TYPE, COLUMN_MIME_TYPE
from .styles import Colors
from .undo_manager import UndoManager
from .sound_manager import SoundManager
from .dataset_insights_panel import DatasetInsightsPanel
from PySide6.QtWidgets import QInputDialog, QColorDialog, QLineEdit, QComboBox, QCheckBox, QSpinBox, QDoubleSpinBox, QLabel
from PySide6.QtCore import QMimeData
from PySide6.QtGui import QDragEnterEvent, QDragLeaveEvent, QDropEvent
from .widgets import PROPERTY_SCHEMAS, PropertyField, ColorPickerWidget
import json


class NodeDropdownButton(QPushButton):
    """A custom dropdown button that shows a popup menu, works reliably in QGraphicsProxyWidget.
    
    QComboBox popups get clipped in graphics scenes, so we use QPushButton + QMenu instead.
    """
    
    valueChanged = Signal(str)  # Emitted when selection changes
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._items: List[Tuple[str, str]] = []  # List of (display_text, data)
        self._current_data = ""
        self._current_text = "— Select —"
        self._placeholder = "— Select —"
        
        self.clicked.connect(self._show_popup)
        self._update_display()
    
    def _get_global_bottom_left(self) -> QPoint:
        """Get the global position of the button's bottom-left corner, accounting for graphics view transformations."""
        from PySide6.QtWidgets import QGraphicsProxyWidget, QGraphicsView
        
        # Try to find the proxy widget this button is embedded in
        proxy = None
        widget = self.parentWidget()
        while widget:
            if isinstance(widget, QGraphicsProxyWidget):
                proxy = widget
                break
            # Check if parent's graphicsProxyWidget() returns something
            try:
                proxy = widget.graphicsProxyWidget()
                if proxy:
                    break
            except:
                pass
            widget = widget.parentWidget()
        
        if proxy and proxy.scene():
            # Get button's position within the proxy widget
            button_pos_in_proxy = self.mapTo(proxy.widget(), self.rect().bottomLeft())
            
            # Map from proxy local coords to scene coords
            scene_pos = proxy.mapToScene(QPointF(button_pos_in_proxy))
            
            # Find the graphics view
            views = proxy.scene().views()
            if views:
                view = views[0]
                # Map from scene coords to view coords (returns QPoint)
                view_pos = view.mapFromScene(scene_pos)
                # Map from view coords to global screen coords
                return view.viewport().mapToGlobal(view_pos)
        
        # Fallback to standard mapping if not in graphics scene
        return self.mapToGlobal(self.rect().bottomLeft())
    
    def _update_display(self):
        """Update button text to show current selection."""
        display = self._current_text if self._current_text else self._placeholder
        # Truncate if too long
        if len(display) > 25:
            display = display[:22] + "..."
        self.setText(display)
    
    def addItem(self, text: str, data: str = None):
        """Add an item to the dropdown."""
        if data is None:
            data = text
        self._items.append((text, data))
    
    def clear(self):
        """Clear all items."""
        self._items.clear()
        self._current_data = ""
        self._current_text = self._placeholder
        self._update_display()
    
    def setCurrentByData(self, data: str):
        """Set current selection by data value."""
        for text, item_data in self._items:
            if item_data == data:
                self._current_data = item_data
                self._current_text = text
                self._update_display()
                return
        # Not found - keep placeholder
        self._current_data = ""
        self._current_text = self._placeholder
        self._update_display()
    
    def currentData(self) -> str:
        """Get current selection data."""
        return self._current_data
    
    def currentText(self) -> str:
        """Get current selection text."""
        return self._current_text
    
    def findData(self, data: str) -> int:
        """Find index of item with given data."""
        for idx, (_, item_data) in enumerate(self._items):
            if item_data == data:
                return idx
        return -1
    
    def count(self) -> int:
        """Return number of items."""
        return len(self._items)
    
    def _show_popup(self):
        """Show the dropdown menu as a top-level popup above everything."""
        if not self._items:
            return
        
        # Create menu without parent so it's a top-level window
        menu = QMenu()
        menu.setWindowFlags(menu.windowFlags() | Qt.WindowStaysOnTopHint)
        menu.setStyleSheet("""
            QMenu {
                background-color: #252526;
                border: 1px solid #3e3e42;
                border-radius: 4px;
                padding: 4px;
            }
            QMenu::item {
                padding: 8px 16px;
                color: #e0e0e0;
                font-size: 11px;
                border-radius: 3px;
            }
            QMenu::item:selected {
                background-color: #094771;
                color: #ffffff;
            }
            QMenu::item:disabled {
                color: #6e6e6e;
            }
            QMenu::separator {
                height: 1px;
                background: #3e3e42;
                margin: 4px 8px;
            }
        """)
        
        for text, data in self._items:
            action = menu.addAction(text)
            action.setData(data)
            if data == self._current_data:
                # Mark current selection
                font = action.font()
                font.setBold(True)
                action.setFont(font)
        
        # Show menu at button position (accounting for graphics view transformations)
        action = menu.exec(self._get_global_bottom_left())
        if action:
            self._current_data = action.data()
            self._current_text = action.text()
            self._update_display()
            self.valueChanged.emit(self._current_data)



class DatasetDropdownButton(NodeDropdownButton):
    """A dropdown button that refreshes available datasets when opened."""
    
    def __init__(self, node_item, parent=None):
        super().__init__(parent)
        self._node_item = node_item
        
    def _show_popup(self):
        """Override to refresh datasets from manager before showing popup."""
        current_selection = self._current_data
        
        # Get dataset manager
        scene = self._node_item.scene()
        dataset_manager = None
        if scene and hasattr(scene, 'dataset_manager'):
            dataset_manager = scene.dataset_manager
            
        # Clear and repopulate
        self.clear()
        self.addItem("— Select Dataset —", "")
        
        current_dataset_name = None
        
        if dataset_manager:
            datasets = dataset_manager.list_datasets()
            for ref in datasets:
                display_text = f"{ref.name} ({ref.shape_text})"
                self.addItem(display_text, ref.dataset_id)
                if ref.dataset_id == current_selection:
                    current_dataset_name = ref.name
        
        # Restore selection
        if current_selection:
            self.setCurrentByData(current_selection)
            # If currently selected ID is not in the list (e.g. deleted), add placeholder
            if not current_dataset_name and self.findData(current_selection) < 0:
                self.addItem(f"Dataset: {current_selection[:8]}...", current_selection)
                self.setCurrentByData(current_selection)
                
        super()._show_popup()


class ColumnDropdownButton(NodeDropdownButton):
    """A dropdown button that also supports drag-and-drop for column selection."""
    
    def __init__(self, node_item, prop_key: str, parent=None):
        super().__init__(parent)
        self._node_item = node_item
        self._prop_key = prop_key
        self.setAcceptDrops(True)
        self._normal_style = None
    
    def setNormalStyle(self, style: str) -> None:
        """Store the normal style for restoration after drag operations."""
        self._normal_style = style
        self.setStyleSheet(style)
    
    def _show_popup(self):
        """Override to refresh columns from connected dataset before showing popup."""
        # Refresh items with latest columns from connected dataset
        current_selection = self._current_data
        
        # Get fresh columns from the node's connections
        columns = self._node_item._get_available_columns()
        
        # Clear and repopulate
        self.clear()
        self.addItem("— Select —", "")
        for col in columns:
            self.addItem(col, col)
        
        # Restore selection if it exists
        if current_selection:
            self.setCurrentByData(current_selection)
        
        # Now show the popup (call parent implementation)
        super()._show_popup()
    
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasFormat(COLUMN_MIME_TYPE):
            event.acceptProposedAction()
            self.setStyleSheet("""
                QPushButton {
                    background-color: #2a5a8a;
                    border: 2px dashed #5a9eff;
                    border-radius: 4px;
                    padding: 3px 8px;
                    color: #ffffff;
                    font-size: 11px;
                }
            """)
        else:
            super().dragEnterEvent(event)
    
    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        if self._normal_style:
            self.setStyleSheet(self._normal_style)
        super().dragLeaveEvent(event)
    
    def dropEvent(self, event: QDropEvent) -> None:
        if event.mimeData().hasFormat(COLUMN_MIME_TYPE):
            try:
                data = json.loads(bytes(event.mimeData().data(COLUMN_MIME_TYPE)).decode("utf-8"))
                column = data.get("column")
                if column:
                    # Add to items if not present
                    if self.findData(column) < 0:
                        self.addItem(column, column)
                    # Select it
                    self.setCurrentByData(column)
                    self.valueChanged.emit(column)
                    event.acceptProposedAction()
                    if self._normal_style:
                        self.setStyleSheet(self._normal_style)
            except (json.JSONDecodeError, KeyError):
                pass


class MultiColumnSelectorButton(QPushButton):
    """A button that opens a multi-column selection popup with checkboxes and OK button."""
    
    columnsChanged = Signal(str)  # Emits comma-separated column string
    
    def __init__(self, node_item, prop_key: str, parent=None):
        super().__init__(parent)
        self._node_item = node_item
        self._prop_key = prop_key
        self._selected_columns: List[str] = []
        self._popup = None
        self.clicked.connect(self._show_popup)
        self._update_display()
    
    def _get_global_bottom_left(self) -> QPoint:
        """Get the global position of the button's bottom-left corner, accounting for graphics view transformations."""
        from PySide6.QtWidgets import QGraphicsProxyWidget, QGraphicsView
        
        # Try to find the proxy widget this button is embedded in
        proxy = None
        widget = self.parentWidget()
        while widget:
            if isinstance(widget, QGraphicsProxyWidget):
                proxy = widget
                break
            # Check if parent's graphicsProxyWidget() returns something
            try:
                proxy = widget.graphicsProxyWidget()
                if proxy:
                    break
            except:
                pass
            widget = widget.parentWidget()
        
        if proxy and proxy.scene():
            # Get button's position within the proxy widget
            button_pos_in_proxy = self.mapTo(proxy.widget(), self.rect().bottomLeft())
            
            # Map from proxy local coords to scene coords
            scene_pos = proxy.mapToScene(QPointF(button_pos_in_proxy))
            
            # Find the graphics view
            views = proxy.scene().views()
            if views:
                view = views[0]
                # Map from scene coords to view coords (returns QPoint)
                view_pos = view.mapFromScene(scene_pos)
                # Map from view coords to global screen coords
                return view.viewport().mapToGlobal(view_pos)
        
        # Fallback to standard mapping if not in graphics scene
        return self.mapToGlobal(self.rect().bottomLeft())
    
    def setSelectedColumns(self, columns_str: str) -> None:
        """Set selected columns from comma-separated string."""
        if columns_str:
            self._selected_columns = [c.strip() for c in columns_str.split(",") if c.strip()]
        else:
            self._selected_columns = []
        self._update_display()
    
    def getSelectedColumns(self) -> str:
        """Get selected columns as comma-separated string."""
        return ", ".join(self._selected_columns)
    
    def _update_display(self) -> None:
        """Update button text to show selected columns."""
        if not self._selected_columns:
            self.setText("— Select Columns —")
        elif len(self._selected_columns) == 1:
            self.setText(self._selected_columns[0])
        elif len(self._selected_columns) <= 3:
            self.setText(", ".join(self._selected_columns))
        else:
            self.setText(f"{len(self._selected_columns)} columns selected")
    
    def _show_popup(self) -> None:
        """Show the multi-column selection popup."""
        # Get available columns
        columns = self._node_item._get_available_columns()
        if not columns:
            columns = []  # Empty list if no columns available
        
        # Create popup dialog
        popup = QWidget()
        popup.setWindowFlags(Qt.Popup | Qt.FramelessWindowHint)
        popup.setStyleSheet("""
            QWidget {
                background-color: #252526;
                border: 1px solid #4a6fa5;
                border-radius: 4px;
            }
        """)
        
        layout = QVBoxLayout(popup)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(4)
        
        # Title label
        title_label = QLabel("Select Columns:")
        title_label.setStyleSheet("color: #e0e0e0; font-size: 11px; font-weight: bold; border: none;")
        layout.addWidget(title_label)
        
        # Scrollable area for checkboxes
        from PySide6.QtWidgets import QScrollArea
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMaximumHeight(200)
        scroll.setStyleSheet("""
            QScrollArea {
                border: none;
                background: transparent;
            }
            QScrollArea > QWidget > QWidget {
                background: transparent;
            }
        """)
        
        checkbox_container = QWidget()
        checkbox_container.setStyleSheet("background: transparent; border: none;")
        checkbox_layout = QVBoxLayout(checkbox_container)
        checkbox_layout.setContentsMargins(0, 0, 0, 0)
        checkbox_layout.setSpacing(2)
        
        checkboxes: Dict[str, QCheckBox] = {}
        
        if columns:
            for col in columns:
                checkbox = QCheckBox(col)
                checkbox.setChecked(col in self._selected_columns)
                checkbox.setStyleSheet("""
                    QCheckBox {
                        color: #c0c0c0;
                        font-size: 10px;
                        background: transparent;
                        padding: 4px;
                        border: none;
                    }
                    QCheckBox:hover {
                        background-color: #2a2d2e;
                    }
                    QCheckBox::indicator {
                        width: 14px;
                        height: 14px;
                        border: 1px solid #2a2a2a;
                        border-radius: 2px;
                        background-color: #1e1e1e;
                    }
                    QCheckBox::indicator:hover {
                        border-color: #4a6fa5;
                    }
                    QCheckBox::indicator:checked {
                        background-color: #4a6fa5;
                        border-color: #4a6fa5;
                    }
                """)
                checkbox_layout.addWidget(checkbox)
                checkboxes[col] = checkbox
        else:
            # No columns available message
            no_cols_label = QLabel("No columns available.\nConnect a dataset first.")
            no_cols_label.setStyleSheet("color: #888888; font-size: 10px; border: none;")
            no_cols_label.setAlignment(Qt.AlignCenter)
            checkbox_layout.addWidget(no_cols_label)
        
        checkbox_layout.addStretch()
        scroll.setWidget(checkbox_container)
        layout.addWidget(scroll)
        
        # Button row
        button_layout = QHBoxLayout()
        button_layout.setSpacing(8)
        
        # Select All / None buttons
        select_all_btn = QPushButton("All")
        select_all_btn.setFixedHeight(24)
        select_all_btn.setStyleSheet("""
            QPushButton {
                background-color: #2d2d30;
                border: 1px solid #3e3e42;
                border-radius: 3px;
                color: #c0c0c0;
                font-size: 10px;
                padding: 2px 8px;
            }
            QPushButton:hover {
                background-color: #3e3e42;
            }
        """)
        
        def select_all():
            for cb in checkboxes.values():
                cb.setChecked(True)
        select_all_btn.clicked.connect(select_all)
        button_layout.addWidget(select_all_btn)
        
        select_none_btn = QPushButton("None")
        select_none_btn.setFixedHeight(24)
        select_none_btn.setStyleSheet(select_all_btn.styleSheet())
        
        def select_none():
            for cb in checkboxes.values():
                cb.setChecked(False)
        select_none_btn.clicked.connect(select_none)
        button_layout.addWidget(select_none_btn)
        
        button_layout.addStretch()
        
        # OK button
        ok_btn = QPushButton("OK")
        ok_btn.setFixedHeight(26)
        ok_btn.setStyleSheet("""
            QPushButton {
                background-color: #4a6fa5;
                border: none;
                border-radius: 3px;
                color: #ffffff;
                font-size: 11px;
                font-weight: bold;
                padding: 4px 16px;
            }
            QPushButton:hover {
                background-color: #5a7fb5;
            }
            QPushButton:pressed {
                background-color: #3a5f95;
            }
        """)
        
        def on_ok():
            self._selected_columns = [col for col, cb in checkboxes.items() if cb.isChecked()]
            self._update_display()
            self.columnsChanged.emit(self.getSelectedColumns())
            popup.close()
        
        ok_btn.clicked.connect(on_ok)
        button_layout.addWidget(ok_btn)
        
        layout.addLayout(button_layout)
        
        # Position popup below button (accounting for graphics view transformations)
        global_pos = self._get_global_bottom_left()
        popup.move(global_pos)
        popup.setMinimumWidth(max(200, self.width()))
        popup.adjustSize()
        popup.show()
        
        self._popup = popup


class StatisticsMethodsSelectorButton(QPushButton):
    """A button that opens a multi-select popup with categorized statistical methods."""
    
    methodsChanged = Signal(str)  # Emits comma-separated method string
    
    # Define the statistics methods organized by category
    STATISTICS_CATEGORIES = {
        "Central Tendency": ["mean", "median", "mode"],
        "Dispersion": ["std_dev", "variance", "min", "max", "range"],
        "Quartiles": ["q1", "q2", "q3", "iqr"],
        "Shape": ["skewness", "kurtosis"],
        "Missing": ["count", "null_count", "null_percentage"],
    }
    
    # Human-readable labels for methods
    METHOD_LABELS = {
        "mean": "Mean",
        "median": "Median",
        "mode": "Mode",
        "std_dev": "Standard Deviation",
        "variance": "Variance",
        "min": "Minimum",
        "max": "Maximum",
        "range": "Range",
        "q1": "Q1 (25th Percentile)",
        "q2": "Q2 (Median)",
        "q3": "Q3 (75th Percentile)",
        "iqr": "IQR (Interquartile Range)",
        "skewness": "Skewness",
        "kurtosis": "Kurtosis",
        "count": "Count",
        "null_count": "Null Count",
        "null_percentage": "Null Percentage",
    }
    
    def __init__(self, node_item, prop_key: str, parent=None):
        super().__init__(parent)
        self._node_item = node_item
        self._prop_key = prop_key
        self._selected_methods: List[str] = []
        self._popup = None
        self.clicked.connect(self._show_popup)
        self._update_display()
    
    def _get_global_bottom_left(self) -> QPoint:
        """Get the global position of the button's bottom-left corner."""
        from PySide6.QtWidgets import QGraphicsProxyWidget, QGraphicsView
        
        proxy = None
        widget = self.parentWidget()
        while widget:
            if isinstance(widget, QGraphicsProxyWidget):
                proxy = widget
                break
            try:
                proxy = widget.graphicsProxyWidget()
                if proxy:
                    break
            except:
                pass
            widget = widget.parentWidget()
        
        if proxy and proxy.scene():
            button_pos_in_proxy = self.mapTo(proxy.widget(), self.rect().bottomLeft())
            scene_pos = proxy.mapToScene(QPointF(button_pos_in_proxy))
            views = proxy.scene().views()
            if views:
                view = views[0]
                view_pos = view.mapFromScene(scene_pos)
                return view.viewport().mapToGlobal(view_pos)
        
        return self.mapToGlobal(self.rect().bottomLeft())
    
    def setSelectedMethods(self, methods_str: str) -> None:
        """Set selected methods from comma-separated string."""
        if methods_str:
            self._selected_methods = [m.strip() for m in methods_str.split(",") if m.strip()]
        else:
            self._selected_methods = []
        self._update_display()
    
    def getSelectedMethods(self) -> str:
        """Get selected methods as comma-separated string."""
        return ", ".join(self._selected_methods)
    
    def _update_display(self) -> None:
        """Update button text to show selected methods."""
        if not self._selected_methods:
            self.setText("— All Methods —")
        elif len(self._selected_methods) == 1:
            label = self.METHOD_LABELS.get(self._selected_methods[0], self._selected_methods[0])
            self.setText(label)
        elif len(self._selected_methods) <= 2:
            labels = [self.METHOD_LABELS.get(m, m) for m in self._selected_methods]
            self.setText(", ".join(labels))
        else:
            self.setText(f"{len(self._selected_methods)} methods selected")
    
    def _show_popup(self) -> None:
        """Show the multi-method selection popup with categories."""
        popup = QWidget()
        popup.setWindowFlags(Qt.Popup | Qt.FramelessWindowHint)
        popup.setStyleSheet("""
            QWidget {
                background-color: #252526;
                border: 1px solid #4a6fa5;
                border-radius: 4px;
            }
        """)
        
        layout = QVBoxLayout(popup)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(4)
        
        # Title label
        title_label = QLabel("Select Statistics Methods:")
        title_label.setStyleSheet("color: #e0e0e0; font-size: 11px; font-weight: bold; border: none;")
        layout.addWidget(title_label)
        
        # Scrollable area for categorized checkboxes
        from PySide6.QtWidgets import QScrollArea
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMaximumHeight(300)
        scroll.setStyleSheet("""
            QScrollArea {
                border: none;
                background: transparent;
            }
            QScrollArea > QWidget > QWidget {
                background: transparent;
            }
        """)
        
        checkbox_container = QWidget()
        checkbox_container.setStyleSheet("background: transparent; border: none;")
        checkbox_layout = QVBoxLayout(checkbox_container)
        checkbox_layout.setContentsMargins(0, 0, 0, 0)
        checkbox_layout.setSpacing(2)
        
        all_checkboxes: Dict[str, QCheckBox] = {}
        category_checkboxes: Dict[str, QCheckBox] = {}
        
        # Create checkboxes organized by category
        for category, methods in self.STATISTICS_CATEGORIES.items():
            # Category header checkbox (to select/deselect all in category)
            cat_checkbox = QCheckBox(category)
            cat_checkbox.setStyleSheet("""
                QCheckBox {
                    color: #a0c0e0;
                    font-size: 11px;
                    font-weight: bold;
                    background: transparent;
                    padding: 6px 4px 2px 4px;
                    border: none;
                }
                QCheckBox:hover {
                    background-color: #2a2d2e;
                }
                QCheckBox::indicator {
                    width: 14px;
                    height: 14px;
                    border: 1px solid #2a2a2a;
                    border-radius: 2px;
                    background-color: #1e1e1e;
                }
                QCheckBox::indicator:hover {
                    border-color: #4a6fa5;
                }
                QCheckBox::indicator:checked {
                    background-color: #4a6fa5;
                    border-color: #4a6fa5;
                }
            """)
            checkbox_layout.addWidget(cat_checkbox)
            category_checkboxes[category] = cat_checkbox
            
            # Method checkboxes (indented)
            method_cbs_in_category = []
            for method in methods:
                method_label = self.METHOD_LABELS.get(method, method)
                method_checkbox = QCheckBox(f"  {method_label}")
                method_checkbox.setProperty("method_key", method)
                method_checkbox.setChecked(method in self._selected_methods or not self._selected_methods)
                method_checkbox.setStyleSheet("""
                    QCheckBox {
                        color: #c0c0c0;
                        font-size: 10px;
                        background: transparent;
                        padding: 3px 4px 3px 16px;
                        border: none;
                    }
                    QCheckBox:hover {
                        background-color: #2a2d2e;
                    }
                    QCheckBox::indicator {
                        width: 12px;
                        height: 12px;
                        border: 1px solid #2a2a2a;
                        border-radius: 2px;
                        background-color: #1e1e1e;
                    }
                    QCheckBox::indicator:hover {
                        border-color: #4a6fa5;
                    }
                    QCheckBox::indicator:checked {
                        background-color: #4a6fa5;
                        border-color: #4a6fa5;
                    }
                """)
                checkbox_layout.addWidget(method_checkbox)
                all_checkboxes[method] = method_checkbox
                method_cbs_in_category.append(method_checkbox)
            
            # Update category checkbox state based on children
            def update_category_state(cat_cb, child_cbs):
                all_checked = all(cb.isChecked() for cb in child_cbs)
                some_checked = any(cb.isChecked() for cb in child_cbs)
                cat_cb.setChecked(all_checked)
                # Could add tristate here if needed
            
            # Connect category checkbox to toggle all children
            def make_category_toggle(cat_cb, child_cbs):
                def toggle():
                    checked = cat_cb.isChecked()
                    for cb in child_cbs:
                        cb.setChecked(checked)
                return toggle
            
            cat_checkbox.clicked.connect(make_category_toggle(cat_checkbox, method_cbs_in_category))
            
            # Connect child checkboxes to update category state
            def make_child_update(cat_cb, child_cbs):
                def update():
                    all_checked = all(cb.isChecked() for cb in child_cbs)
                    cat_cb.setChecked(all_checked)
                return update
            
            for method_cb in method_cbs_in_category:
                method_cb.stateChanged.connect(make_child_update(cat_checkbox, method_cbs_in_category))
            
            # Set initial category state
            update_category_state(cat_checkbox, method_cbs_in_category)
        
        checkbox_layout.addStretch()
        scroll.setWidget(checkbox_container)
        layout.addWidget(scroll)
        
        # Button row
        button_layout = QHBoxLayout()
        button_layout.setSpacing(8)
        
        # Select All / None buttons
        select_all_btn = QPushButton("All")
        select_all_btn.setFixedHeight(24)
        select_all_btn.setStyleSheet("""
            QPushButton {
                background-color: #2d2d30;
                border: 1px solid #3e3e42;
                border-radius: 3px;
                color: #c0c0c0;
                font-size: 10px;
                padding: 2px 8px;
            }
            QPushButton:hover {
                background-color: #3e3e42;
            }
        """)
        
        def select_all():
            for cb in all_checkboxes.values():
                cb.setChecked(True)
            for cat_cb in category_checkboxes.values():
                cat_cb.setChecked(True)
        select_all_btn.clicked.connect(select_all)
        button_layout.addWidget(select_all_btn)
        
        select_none_btn = QPushButton("None")
        select_none_btn.setFixedHeight(24)
        select_none_btn.setStyleSheet(select_all_btn.styleSheet())
        
        def select_none():
            for cb in all_checkboxes.values():
                cb.setChecked(False)
            for cat_cb in category_checkboxes.values():
                cat_cb.setChecked(False)
        select_none_btn.clicked.connect(select_none)
        button_layout.addWidget(select_none_btn)
        
        button_layout.addStretch()
        
        # OK button
        ok_btn = QPushButton("OK")
        ok_btn.setFixedHeight(26)
        ok_btn.setStyleSheet("""
            QPushButton {
                background-color: #4a6fa5;
                border: none;
                border-radius: 3px;
                color: #ffffff;
                font-size: 11px;
                font-weight: bold;
                padding: 4px 16px;
            }
            QPushButton:hover {
                background-color: #5a7fb5;
            }
            QPushButton:pressed {
                background-color: #3a5f95;
            }
        """)
        
        def on_ok():
            self._selected_methods = [method for method, cb in all_checkboxes.items() if cb.isChecked()]
            self._update_display()
            self.methodsChanged.emit(self.getSelectedMethods())
            popup.close()
        
        ok_btn.clicked.connect(on_ok)
        button_layout.addWidget(ok_btn)
        
        layout.addLayout(button_layout)
        
        # Position popup below button
        global_pos = self._get_global_bottom_left()
        popup.move(global_pos)
        popup.setMinimumWidth(max(250, self.width()))
        popup.adjustSize()
        popup.show()
        
        self._popup = popup


# ============================================================================
# BLENDER-STYLE SLIDER WIDGET
# A draggable rectangular slider for numeric values
# ============================================================================

class BlenderSliderWidget(QWidget):
    """Blender-style rectangular slider that can be dragged to change value.
    
    Features:
    - Rectangular bar with fill showing current value
    - Label and value displayed on the slider
    - Click and drag to adjust value
    - Double-click to enter value manually
    - Works for both float (0-1) and integer ranges
    """
    
    valueChanged = Signal(object)  # Emits the new value (int or float)
    
    def __init__(self, label: str = "", min_val: float = 0, max_val: float = 100, 
                 value: float = 0, is_float: bool = False, decimals: int = 2, 
                 snap_step: float = 0, parent=None):
        super().__init__(parent)
        self._label = label
        self._min_val = min_val
        self._max_val = max_val
        self._value = value
        self._is_float = is_float
        self._decimals = decimals
        self._snap_step = snap_step  # If > 0, values snap to multiples of this
        self._dragging = False
        self._hover = False
        self._editing = False
        
        self.setFixedHeight(22)
        self.setMinimumWidth(80)
        self.setCursor(Qt.PointingHandCursor)
        self.setMouseTracking(True)
        
        # Create line edit for manual entry (hidden by default)
        self._edit = QLineEdit(self)
        self._edit.setAlignment(Qt.AlignCenter)
        self._edit.hide()
        self._edit.setStyleSheet("""
            QLineEdit {
                background: #1e1e1e;
                color: #ffffff;
                border: 1px solid #4a6fa5;
                border-radius: 3px;
                font-size: 10px;
                padding: 2px;
            }
        """)
        self._edit.returnPressed.connect(self._finish_editing)
        self._edit.editingFinished.connect(self._finish_editing)
        
    def setValue(self, value: float) -> None:
        """Set the current value."""
        value = max(self._min_val, min(self._max_val, value))
        if value != self._value:
            self._value = value
            self.update()
            
    def value(self) -> float:
        """Get the current value."""
        return self._value
        
    def setRange(self, min_val: float, max_val: float) -> None:
        """Set the value range."""
        self._min_val = min_val
        self._max_val = max_val
        self._value = max(min_val, min(max_val, self._value))
        self.update()
        
    def _value_to_ratio(self) -> float:
        """Convert current value to 0-1 ratio."""
        if self._max_val == self._min_val:
            return 0
        return (self._value - self._min_val) / (self._max_val - self._min_val)
        
    def _ratio_to_value(self, ratio: float) -> float:
        """Convert 0-1 ratio to value."""
        return self._min_val + ratio * (self._max_val - self._min_val)
        
    def _format_value(self) -> str:
        """Format value for display."""
        if self._is_float:
            return f"{self._value:.{self._decimals}f}"
        else:
            return str(int(self._value))
    
    def paintEvent(self, event) -> None:
        """Draw the slider."""
        if self._editing:
            return  # Don't draw while editing
            
        from PySide6.QtGui import QPainter, QColor, QLinearGradient, QPen, QFont
        
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        w = self.width()
        h = self.height()
        
        # Background (dark)
        bg_color = QColor("#252525") if self._hover else QColor("#1e1e1e")
        border_color = QColor("#4a6fa5") if self._hover or self._dragging else QColor("#2a2a2a")
        
        painter.setPen(QPen(border_color, 1))
        painter.setBrush(bg_color)
        painter.drawRoundedRect(0, 0, w - 1, h - 1, 3, 3)
        
        # Fill bar (shows value position)
        ratio = self._value_to_ratio()
        fill_width = int((w - 4) * ratio)
        
        if fill_width > 0:
            # Gradient fill
            fill_gradient = QLinearGradient(2, 0, 2 + fill_width, 0)
            fill_gradient.setColorAt(0, QColor("#3a5f95"))
            fill_gradient.setColorAt(1, QColor("#4a6fa5"))
            
            painter.setPen(Qt.NoPen)
            painter.setBrush(fill_gradient)
            painter.drawRoundedRect(2, 2, fill_width, h - 4, 2, 2)
        
        # Draw label on the left and value on the right
        painter.setPen(QColor("#c0c0c0"))
        font = QFont()
        font.setPointSize(8)
        font.setWeight(QFont.Medium)
        painter.setFont(font)
        
        # Label on left
        label_rect = self.rect().adjusted(8, 0, -8, 0)
        painter.drawText(label_rect, Qt.AlignLeft | Qt.AlignVCenter, self._label)
        
        # Value on right
        value_text = self._format_value()
        painter.drawText(label_rect, Qt.AlignRight | Qt.AlignVCenter, value_text)
        
        painter.end()
        
    def mousePressEvent(self, event) -> None:
        """Start dragging."""
        if event.button() == Qt.LeftButton and not self._editing:
            self._dragging = True
            self._update_value_from_pos(event.pos().x())
            self.update()
            
    def mouseMoveEvent(self, event) -> None:
        """Update value while dragging."""
        if self._dragging:
            self._update_value_from_pos(event.pos().x())
            
    def mouseReleaseEvent(self, event) -> None:
        """Stop dragging."""
        if event.button() == Qt.LeftButton:
            self._dragging = False
            self.update()
    
    def mouseDoubleClickEvent(self, event) -> None:
        """Double-click to enter value manually."""
        if event.button() == Qt.LeftButton:
            self._start_editing()
    
    def _start_editing(self) -> None:
        """Show text input for manual value entry."""
        self._editing = True
        self._edit.setText(self._format_value())
        self._edit.setGeometry(0, 0, self.width(), self.height())
        self._edit.show()
        self._edit.selectAll()
        self._edit.setFocus()
        self.update()
    
    def _finish_editing(self) -> None:
        """Complete manual entry."""
        if not self._editing:
            return
        try:
            new_value = float(self._edit.text())
            new_value = max(self._min_val, min(self._max_val, new_value))
            if not self._is_float:
                new_value = round(new_value)
            if new_value != self._value:
                self._value = new_value
                self.valueChanged.emit(self._value)
        except ValueError:
            pass  # Invalid input, keep old value
        
        self._editing = False
        self._edit.hide()
        self.update()
            
    def enterEvent(self, event) -> None:
        """Mouse entered widget."""
        self._hover = True
        self.update()
        
    def leaveEvent(self, event) -> None:
        """Mouse left widget."""
        self._hover = False
        self.update()
        
    def _update_value_from_pos(self, x: int) -> None:
        """Update value based on mouse x position."""
        # Calculate ratio from position
        ratio = max(0, min(1, (x - 2) / (self.width() - 4)))
        new_value = self._ratio_to_value(ratio)
        
        # Snap to step if snap_step is set
        if self._snap_step > 0:
            new_value = round(new_value / self._snap_step) * self._snap_step
            new_value = max(self._min_val, min(self._max_val, new_value))
        # Snap to integer if not float
        elif not self._is_float:
            new_value = round(new_value)
        
        if new_value != self._value:
            self._value = new_value
            self.update()
            self.valueChanged.emit(self._value)
            
    def wheelEvent(self, event) -> None:
        """Handle mouse wheel for fine adjustment."""
        delta = event.angleDelta().y()
        step = 0.01 if self._is_float else 1
        
        if delta > 0:
            new_value = self._value + step
        else:
            new_value = self._value - step
            
        new_value = max(self._min_val, min(self._max_val, new_value))
        
        if new_value != self._value:
            self._value = new_value
            self.update()
            self.valueChanged.emit(self._value)




class PortItem(QGraphicsEllipseItem):
    """Port connection point on a node with Blender-style appearance."""
    RADIUS = 7.0

    def __init__(self, node: "NodeItem", port_spec: PortSpec, index: int) -> None:
        super().__init__(-PortItem.RADIUS, -PortItem.RADIUS, PortItem.RADIUS * 2, PortItem.RADIUS * 2, node)
        self.node_item = node
        self.port_spec = port_spec
        self.index = index
        
        # Blender-style port colors - brighter and more distinct
        if port_spec.direction == PortDirection.INPUT:
            port_color = QColor("#c0c0c0")  # Light gray for inputs
        else:
            port_color = QColor("#7cbd5a")  # Bright green for outputs
        
        self.setBrush(QBrush(port_color))
        # Dark border for depth effect (Blender-style)
        self.setPen(QPen(QColor("#0a0a0a"), 1.5))
        self._base_color = port_color
        self._hover_color = QColor("#ffffff")  # White on hover
        self._is_hovered = False
        
        # Calculate port position using NodeItem's layout constants
        # Y position: from node top, offset by title area + editors + gap + spacing per port
        num_editors = len(node._inline_editors) if hasattr(node, '_inline_editors') else 0
        port_y = NodeItem._first_port_y_offset(num_editors) + index * NodeItem.PORT_SPACING
        
        # X position: inset from node edge
        if port_spec.direction == PortDirection.INPUT:
            port_x = -node.width / 2 + NodeItem.PORT_INSET
        else:
            port_x = node.width / 2 - NodeItem.PORT_INSET
        
        # Position is relative to node center (since node's bounding rect is centered)
        self.setPos(QPointF(port_x, -node.height / 2 + port_y))
        
        self.setFlag(QGraphicsItem.ItemSendsScenePositionChanges)
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setZValue(1)
    
    def hoverEnterEvent(self, event) -> None:
        self._is_hovered = True
        self.setBrush(QBrush(self._hover_color))
        self.update()
        super().hoverEnterEvent(event)
    
    def hoverLeaveEvent(self, event) -> None:
        self._is_hovered = False
        self.setBrush(QBrush(self._base_color))
        # Dark border for Blender-style
        self.setPen(QPen(QColor("#0a0a0a"), 1.5))
        self.update()
        super().hoverLeaveEvent(event)

    def mousePressEvent(self, event) -> None:
        scene: NodeGraphScene = self.scene()  # type: ignore[assignment]
        if event.button() == Qt.LeftButton:
            scene.handle_port_pressed(self)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        scene: NodeGraphScene = self.scene()  # type: ignore[assignment]
        if event.button() == Qt.LeftButton:
            scene.handle_port_released(self)
            event.accept()
            return
        super().mouseReleaseEvent(event)


class ConnectionItem(QGraphicsPathItem):
    MAX_JOINTS = 4
    JOINT_RADIUS = 4.0
    JOINT_HIT_RADIUS = 8.0  # Larger hit area for easier clicking
    
    def __init__(self, source_port: PortItem, target_port: Optional[PortItem] = None, connection: Optional[Connection] = None) -> None:
        super().__init__()
        self.source_port = source_port
        self.target_port = target_port
        self.connection = connection  # Reference to Connection object for persistence
        self.joints: List[QPointF] = []  # Joint positions in scene coordinates
        self._selected_joint_index: Optional[int] = None  # For joint removal
        self._dragging_joint_index: Optional[int] = None  # Joint being dragged
        self._drag_start_pos: Optional[QPointF] = None  # Starting position when drag begins
        
        # Load joints from connection if available
        if connection and connection.joints:
            self.joints = [QPointF(x, y) for x, y in connection.joints]
        
        self.setZValue(-1)
        self.setPen(QPen(QColor(Colors.CONNECTION_NORMAL), 2.5))
        self.setAcceptHoverEvents(True)
        self.setAcceptTouchEvents(False)
        # Enable mouse events for joint creation and dragging
        self.setAcceptedMouseButtons(Qt.LeftButton | Qt.RightButton)
        # Enable keyboard focus for Delete key support
        self.setFlag(QGraphicsItem.ItemIsFocusable, True)
        self._is_hovered = False
        self.update_path()
    
    def hoverEnterEvent(self, event) -> None:
        self._is_hovered = True
        self.setPen(QPen(QColor(Colors.CONNECTION_HOVER), 3))
        self.update()
        super().hoverEnterEvent(event)
    
    def hoverLeaveEvent(self, event) -> None:
        self._is_hovered = False
        self.setPen(QPen(QColor(Colors.CONNECTION_NORMAL), 2.5))
        self.update()
        super().hoverLeaveEvent(event)
    
    def mousePressEvent(self, event) -> None:
        """Handle mouse clicks on connection to create, drag, or select joints."""
        if event.button() == Qt.LeftButton:
            scene_pos = event.scenePos()
            
            # Check if clicking on an existing joint (for dragging or selection)
            clicked_joint = self._get_joint_at(scene_pos)
            if clicked_joint is not None:
                # Ensure current joints are saved to connection before saving state
                self._save_joints_to_connection()
                
                # Save state for undo/redo before starting drag (state will have current joint positions)
                self._save_state_for_undo()
                
                # Start dragging the joint
                self._dragging_joint_index = clicked_joint
                self._drag_start_pos = scene_pos
                self._selected_joint_index = clicked_joint
                
                # Set focus to this connection item so it can receive keyboard events
                self.setFocus()
                
                event.accept()
                return
            
            # Check if clicking on the path itself (not on a joint)
            if self._is_point_on_path(scene_pos):
                # Clear any selected joint
                self._selected_joint_index = None
                # Create new joint if under limit
                if len(self.joints) < self.MAX_JOINTS:
                    self._add_joint(scene_pos)
                    event.accept()
                else:
                    # Show feedback that limit is reached
                    event.accept()
                return
            else:
                # Clicked elsewhere - clear selection
                self._selected_joint_index = None
                self.clearFocus()
        
        super().mousePressEvent(event)
    
    def mouseMoveEvent(self, event) -> None:
        """Handle mouse movement to drag joints."""
        if self._dragging_joint_index is not None:
            scene_pos = event.scenePos()
            
            # Update joint position
            if 0 <= self._dragging_joint_index < len(self.joints):
                self.joints[self._dragging_joint_index] = scene_pos
                # Save joints to connection during drag (for real-time updates)
                self._save_joints_to_connection()
                self.update_path()
                self.update()
                event.accept()
                return
        
        super().mouseMoveEvent(event)
    
    def mouseReleaseEvent(self, event) -> None:
        """Handle mouse release to stop dragging joints."""
        if event.button() == Qt.LeftButton and self._dragging_joint_index is not None:
            # Final update
            if 0 <= self._dragging_joint_index < len(self.joints):
                scene_pos = event.scenePos()
                self.joints[self._dragging_joint_index] = scene_pos
                self._save_joints_to_connection()
                self.update_path()
                self.update()
            
            # Stop dragging but keep selection (so Delete key can work)
            self._dragging_joint_index = None
            self._drag_start_pos = None
            # Keep focus so Delete key works
            self.setFocus()
            event.accept()
            return
        
        super().mouseReleaseEvent(event)
    
    def contextMenuEvent(self, event) -> None:
        """Handle right-click to remove joints."""
        scene_pos = event.scenePos()
        clicked_joint = self._get_joint_at(scene_pos)
        
        if clicked_joint is not None:
            # Remove the joint
            self._remove_joint(clicked_joint)
            event.accept()
        else:
            super().contextMenuEvent(event)
    
    def _get_joint_at(self, pos: QPointF) -> Optional[int]:
        """Find joint index at given position, or None if no joint there."""
        for i, joint_pos in enumerate(self.joints):
            dist = (pos - joint_pos).manhattanLength()
            if dist <= self.JOINT_HIT_RADIUS:
                return i
        return None
    
    def _is_point_on_path(self, pos: QPointF, tolerance: float = 10.0) -> bool:
        """Check if a point is on or near the connection path."""
        # Convert scene position to item coordinates
        item_pos = self.mapFromScene(pos)
        path = self.path()
        # Create a small rect around the point
        hit_rect = QRectF(item_pos.x() - tolerance, item_pos.y() - tolerance, tolerance * 2, tolerance * 2)
        # Check if path intersects with this rect
        return path.intersects(hit_rect) or path.contains(item_pos)
    
    def _add_joint(self, pos: QPointF) -> None:
        """Add a joint at the specified position."""
        if len(self.joints) >= self.MAX_JOINTS:
            return
        
        # Ensure current joints are saved to connection before saving state
        self._save_joints_to_connection()
        
        # Save state for undo/redo (state will have current joints, before adding new one)
        self._save_state_for_undo()
        
        # Insert joint in order along the path
        self._insert_joint_along_path(pos)
        self._save_joints_to_connection()
        self.update_path()
        self.update()
    
    def _insert_joint_along_path(self, pos: QPointF) -> None:
        """Insert joint at appropriate position along path based on distance."""
        # Rebuild path temporarily to find closest point
        start = self.source_port.scenePos()
        end = self.target_port.scenePos() if self.target_port else getattr(self, "target_pos", start)
        
        temp_path = QPainterPath(start)
        current_point = start
        waypoints = self.joints + [end]
        
        for target_point in waypoints:
            dx = (target_point.x() - current_point.x()) * 0.5
            c1 = QPointF(current_point.x() + dx, current_point.y())
            c2 = QPointF(target_point.x() - dx, target_point.y())
            temp_path.cubicTo(c1, c2, target_point)
            current_point = target_point
        
        # Find the closest point on the path
        closest_point = pos
        min_dist = float('inf')
        closest_t = 0.0
        
        # Sample points along the path to find closest
        for t in range(0, 101, 2):  # Sample at 2% intervals
            point_at_t = temp_path.pointAtPercent(t / 100.0)
            dist = (pos - point_at_t).manhattanLength()
            if dist < min_dist:
                min_dist = dist
                closest_point = point_at_t
                closest_t = t / 100.0
        
        # Find insertion index based on path position (t value)
        if not self.joints:
            self.joints.append(closest_point)
            return
        
        # Calculate approximate t values for existing joints
        joint_t_values = []
        for joint in self.joints:
            min_joint_t = 0.0
            min_joint_dist = float('inf')
            for t in range(0, 101, 2):
                point_at_t = temp_path.pointAtPercent(t / 100.0)
                dist = (joint - point_at_t).manhattanLength()
                if dist < min_joint_dist:
                    min_joint_dist = dist
                    min_joint_t = t / 100.0
            joint_t_values.append(min_joint_t)
        
        # Insert at appropriate position based on t value
        insert_index = 0
        for i, joint_t in enumerate(joint_t_values):
            if closest_t < joint_t:
                insert_index = i
                break
            insert_index = i + 1
        
        self.joints.insert(insert_index, closest_point)
    
    def _remove_joint(self, index: int) -> None:
        """Remove a joint at the given index."""
        if 0 <= index < len(self.joints):
            # Ensure current joints are saved to connection before saving state
            self._save_joints_to_connection()
            
            # Save state for undo/redo (state will have current joints, before removal)
            self._save_state_for_undo()
            
            self.joints.pop(index)
            self._save_joints_to_connection()
            self.update_path()
            self.update()
    
    def _save_joints_to_connection(self) -> None:
        """Save joints to connection object for persistence."""
        if self.connection:
            self.connection.joints = [(float(j.x()), float(j.y())) for j in self.joints]
    
    def _save_state_for_undo(self) -> None:
        """Save state to undo manager before joint operation."""
        # First, ensure joints are saved to connection object
        self._save_joints_to_connection()
        
        # Then save state
        scene = self.scene()
        if scene and hasattr(scene, '_save_state'):
            scene._save_state()
    
    def reload_joints_from_connection(self) -> None:
        """Reload joints from connection object (used after undo/redo)."""
        if self.connection and self.connection.joints:
            self.joints = [QPointF(x, y) for x, y in self.connection.joints]
        else:
            self.joints = []
        self.update_path()
        self.update()
    
    def keyPressEvent(self, event) -> None:
        """Handle keyboard events for joint deletion."""
        if event.key() == Qt.Key_Delete or event.key() == Qt.Key_Backspace:
            if self._selected_joint_index is not None and 0 <= self._selected_joint_index < len(self.joints):
                # Remove the selected joint
                self._remove_joint(self._selected_joint_index)
                self._selected_joint_index = None
                event.accept()
                return
        
        super().keyPressEvent(event)
    
    def set_target_pos(self, pos: QPointF) -> None:
        self.target_pos = pos
        self.update_path()

    def update_path(self) -> None:
        """Update the connection path, using joints as fixed anchor points."""
        start = self.source_port.scenePos()
        end = self.target_port.scenePos() if self.target_port else getattr(self, "target_pos", start)
        
        # Convert scene coordinates to item coordinates for the path
        start_item = self.mapFromScene(start)
        end_item = self.mapFromScene(end)
        
        path = QPainterPath(start_item)
        
        # Build path through joints
        current_point = start_item
        waypoints = [self.mapFromScene(joint) for joint in self.joints] + [end_item]
        
        for target_point in waypoints:
            # Create cubic bezier segment from current_point to target_point
            dx = (target_point.x() - current_point.x()) * 0.5
            c1 = QPointF(current_point.x() + dx, current_point.y())
            c2 = QPointF(target_point.x() - dx, target_point.y())
            path.cubicTo(c1, c2, target_point)
            current_point = target_point
        
        self.setPath(path)
    
    def shape(self) -> QPainterPath:
        """Override shape to make path easier to click (wider hit area)."""
        path = super().shape()
        # Create a stroked path with wider width for better hit detection
        stroked_path = QPainterPathStroker()
        stroked_path.setWidth(10.0)  # Wider hit area
        return stroked_path.createStroke(path)
    
    def paint(self, painter: QPainter, option, widget=None) -> None:
        """Override paint to draw joints."""
        # Draw the path first
        super().paint(painter, option, widget)
        
        # Draw joints
        for i, joint_pos in enumerate(self.joints):
            # Convert scene coordinates to item coordinates
            item_pos = self.mapFromScene(joint_pos)
            
            # Highlight selected/dragged joint
            if i == self._selected_joint_index or i == self._dragging_joint_index:
                painter.setPen(QPen(QColor(Colors.CONNECTION_HOVER), 2))
                painter.setBrush(QBrush(QColor(Colors.CONNECTION_HOVER)))
                painter.drawEllipse(item_pos, self.JOINT_RADIUS + 2, self.JOINT_RADIUS + 2)
            else:
                painter.setPen(QPen(QColor(Colors.CONNECTION_NORMAL), 1.5))
                painter.setBrush(QBrush(QColor(Colors.CONNECTION_NORMAL)))
                painter.drawEllipse(item_pos, self.JOINT_RADIUS, self.JOINT_RADIUS)


class CommentBoxItem(QGraphicsItem):
    """Comment box that groups nodes together, similar to Unreal Engine comment boxes."""
    
    # Predefined colors that suit the dark environment (semi-transparent)
    COMMENT_COLORS = [
        QColor(100, 150, 255, 30),   # Blue - semi-opaque
        QColor(150, 100, 255, 30),   # Purple - semi-opaque
        QColor(255, 150, 100, 30),   # Orange - semi-opaque
        QColor(100, 255, 150, 30),   # Green - semi-opaque
        QColor(255, 200, 100, 30),   # Yellow - semi-opaque
        QColor(255, 100, 150, 30),   # Pink - semi-opaque
        QColor(100, 255, 255, 30),   # Cyan - semi-opaque
        QColor(200, 150, 255, 30),   # Light Purple - semi-opaque
    ]
    
    PADDING = 20  # Padding around nodes
    TITLE_HEIGHT = 30  # Height for title bar
    CORNER_RADIUS = 8
    
    def __init__(self, comment_id: str, name: str = "Comment", color: Optional[QColor] = None) -> None:
        super().__init__()
        self.comment_id = comment_id
        self.name = name
        # Ensure color is semi-transparent (alpha 30-40)
        if color is None:
            color = random.choice(self.COMMENT_COLORS)
        else:
            # Make sure alpha is set correctly for semi-transparency
            if color.alpha() > 50:
                color.setAlpha(30)
        self.color = color
        self.contained_nodes: List[str] = []  # List of node IDs
        self.width = 300
        self.height = 200
        self._last_position = QPointF(0, 0)  # Track last position for moving nodes
        self._updating_bounds = False  # Flag to prevent recursive updates
        self._moving_nodes = False  # Flag to prevent recursive node movement
        
        # Set flags - make it movable like nodes
        self.setFlags(
            QGraphicsItem.ItemIsSelectable
            | QGraphicsItem.ItemIsMovable
            | QGraphicsItem.ItemSendsGeometryChanges
        )
        self.setAcceptHoverEvents(True)
        self.setZValue(-2)  # Behind nodes but above connections
    
    def add_node(self, node_id: str) -> None:
        """Add a node to this comment box."""
        if node_id not in self.contained_nodes:
            self.contained_nodes.append(node_id)
            self.update_bounds()
    
    def remove_node(self, node_id: str) -> None:
        """Remove a node from this comment box."""
        if node_id in self.contained_nodes:
            self.contained_nodes.remove(node_id)
            self.update_bounds()
    
    def update_bounds(self, skip_position_update: bool = False) -> None:
        """Update comment box bounds to contain all nodes based on their distribution.
        
        Comment boxes expand to fit nodes - they don't constrain node movement.
        
        Args:
            skip_position_update: If True, only update size, don't change position
        """
        if self._updating_bounds:
            return  # Prevent recursive calls
        
        self._updating_bounds = True
        try:
            scene = self.scene()
            if not isinstance(scene, NodeGraphScene) or not self.contained_nodes:
                return
            
            # Find bounding rect of all contained nodes
            min_x = float('inf')
            min_y = float('inf')
            max_x = float('-inf')
            max_y = float('-inf')
            
            valid_nodes = []
            for node_id in self.contained_nodes:
                node_item = scene._node_items.get(node_id)
                if node_item:
                    valid_nodes.append(node_id)
                    node_rect = node_item.boundingRect()
                    node_pos = node_item.pos()
                    scene_rect = node_rect.translated(node_pos)
                    
                    min_x = min(min_x, scene_rect.left())
                    min_y = min(min_y, scene_rect.top())
                    max_x = max(max_x, scene_rect.right())
                    max_y = max(max_y, scene_rect.bottom())
            
            # Remove invalid nodes
            if len(valid_nodes) != len(self.contained_nodes):
                self.contained_nodes = valid_nodes
            
            if min_x != float('inf') and valid_nodes:
                # Calculate new dimensions with padding
                new_width = max(200, max_x - min_x + self.PADDING * 2)
                new_height = max(100, max_y - min_y + self.PADDING * 2 + self.TITLE_HEIGHT)
                
                # Only update if size changed significantly
                if abs(self.width - new_width) > 5 or abs(self.height - new_height) > 5:
                    self.prepareGeometryChange()
                    self.width = new_width
                    self.height = new_height
                
                # Update position to center on nodes (but only if explicitly requested)
                if not skip_position_update:
                    center_x = (min_x + max_x) / 2
                    center_y = (min_y + max_y) / 2
                    
                    # Position so nodes are centered in the main area (below title)
                    new_pos = QPointF(center_x, center_y - self.TITLE_HEIGHT / 2)
                    
                    # Only reposition if significantly different
                    if (self.pos() - new_pos).manhattanLength() > 10.0:
                        old_moving = self._moving_nodes
                        self._moving_nodes = True
                        try:
                            QGraphicsItem.setPos(self, new_pos)
                            self._last_position = new_pos
                        finally:
                            self._moving_nodes = old_moving
                
                self.update()
                
                # Update graph model
                position = (self.pos().x(), self.pos().y())
                scene.graph_model.update_comment_box(self.comment_id, position=position, node_ids=valid_nodes)
        finally:
            self._updating_bounds = False
    
    def constrain_node(self, node_item: "NodeItem") -> bool:
        """DEPRECATED: No longer constrains nodes - comment boxes now expand to fit nodes.
        
        This method previously constrained nodes to stay inside the comment box,
        but that behavior was problematic and blocked normal node movement.
        Now comment boxes simply expand to contain nodes when they move outside.
        """
        # Don't constrain nodes - let them move freely
        # The update_bounds method will expand the comment box to fit
        return False
    
    def boundingRect(self) -> QRectF:
        return QRectF(-self.width / 2, -self.height / 2, self.width, self.height)
    
    def shape(self) -> QPainterPath:
        """Return shape for hit-testing - only the title bar and border are clickable.
        
        This allows clicks inside the comment box body to pass through to nodes.
        """
        path = QPainterPath()
        rect = self.boundingRect()
        
        # Title bar is always clickable
        title_rect = QRectF(rect.left(), rect.top(), rect.width(), self.TITLE_HEIGHT)
        path.addRect(title_rect)
        
        # Add thin border around the entire box for resize/selection
        border_width = 8  # Clickable border area
        
        # Left border
        path.addRect(QRectF(rect.left(), rect.top() + self.TITLE_HEIGHT, 
                           border_width, rect.height() - self.TITLE_HEIGHT))
        # Right border
        path.addRect(QRectF(rect.right() - border_width, rect.top() + self.TITLE_HEIGHT,
                           border_width, rect.height() - self.TITLE_HEIGHT))
        # Bottom border
        path.addRect(QRectF(rect.left(), rect.bottom() - border_width,
                           rect.width(), border_width))
        
        return path
    
    def paint(self, painter, option, widget=None) -> None:  # noqa: D401
        style_mode = getattr(NodeItem, "CURRENT_STYLE", "modern")
        
        rect = self.boundingRect()
        painter.setRenderHint(QPainter.Antialiasing)
        
        # --- MODERN FLAT STYLE ---
        if style_mode == "modern":
            # Very subtle flat fill
            bg_color = QColor(self.color)
            bg_color.setAlpha(20) # Very light fill
            
            # Stronger border for nice definition
            border_color = QColor(self.color)
            border_color.setAlpha(180) 
            
            if self.isSelected():
                border_width = 2
                border_color.setAlpha(255)
            else:
                border_width = 1
            
            # Title Bar Area
            title_rect = QRectF(
                rect.left(),
                rect.top(),
                rect.width(),
                self.TITLE_HEIGHT
            )
            
            # Draw background
            painter.setBrush(QBrush(bg_color))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(rect, self.CORNER_RADIUS, self.CORNER_RADIUS)
            
            # Draw Title Header (solid flat color)
            header_color = QColor(self.color)
            header_color.setAlpha(50) # Distinct but semi-transparent header
            
            # Clip header to rounded top
            header_path = QPainterPath()
            header_path.addRoundedRect(rect, self.CORNER_RADIUS, self.CORNER_RADIUS)
            painter.setClipPath(header_path)
            painter.fillRect(title_rect, header_color)
            painter.setClipping(False)
            
            # Draw border
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(border_color, border_width))
            painter.drawRoundedRect(rect, self.CORNER_RADIUS, self.CORNER_RADIUS)
            
            # Title text
            painter.setPen(QColor(Colors.TEXT_PRIMARY))
            font = QFont("Segoe UI", 11, QFont.Bold)
            painter.setFont(font)
            text_rect = QRectF(
                title_rect.left() + 10,
                title_rect.top(),
                title_rect.width() - 20,
                title_rect.height()
            )
            painter.drawText(text_rect, Qt.AlignLeft | Qt.AlignVCenter | Qt.TextSingleLine, self.name)

        # --- CLASSIC STYLE ---
        else:
            # Draw background with semi-transparent color
            bg_rect = QRectF(
                rect.left(),
                rect.top() + self.TITLE_HEIGHT,
                rect.width(),
                rect.height() - self.TITLE_HEIGHT
            )
            
            # Background fill
            painter.setBrush(QBrush(self.color))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(bg_rect, self.CORNER_RADIUS, self.CORNER_RADIUS)
            
            # Title bar (slightly more opaque than background)
            title_rect = QRectF(
                rect.left(),
                rect.top(),
                rect.width(),
                self.TITLE_HEIGHT
            )
            title_color = QColor(self.color)
            title_color.setAlpha(min(80, self.color.alpha() + 50))  # More visible but still semi-transparent
            painter.setBrush(QBrush(title_color))
            painter.drawRoundedRect(
                QRectF(title_rect.left(), title_rect.top(), title_rect.width(), title_rect.height() + self.CORNER_RADIUS),
                self.CORNER_RADIUS, self.CORNER_RADIUS
            )
            
            # Border (more visible for contrast)
            border_color = QColor(self.color)
            border_color.setAlpha(min(150, self.color.alpha() + 100))  # More visible border
            if self.isSelected():
                border_width = 3
            else:
                border_width = 2
            painter.setPen(QPen(border_color, border_width))
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(rect, self.CORNER_RADIUS, self.CORNER_RADIUS)
            
            # Title text
            painter.setPen(QColor(Colors.TEXT_PRIMARY))
            font = QFont("Segoe UI", 11, QFont.Bold)
            painter.setFont(font)
            text_rect = QRectF(
                title_rect.left() + 10,
                title_rect.top(),
                title_rect.width() - 20,
                title_rect.height()
            )
            painter.drawText(text_rect, Qt.AlignLeft | Qt.AlignVCenter | Qt.TextSingleLine, self.name)
    
    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionHasChanged:
            # When comment box moves, move all contained nodes with it
            # But only if we're not already updating bounds (prevents recursion)
            if self._updating_bounds or self._moving_nodes:
                return super().itemChange(change, value)
            
            scene: NodeGraphScene = self.scene()  # type: ignore[assignment]
            if isinstance(scene, NodeGraphScene):
                current_pos = self.pos()
                if hasattr(self, '_last_position') and self._last_position != QPointF(0, 0):
                    delta = current_pos - self._last_position
                    
                    # Only move nodes if there's a significant delta
                    if delta.manhattanLength() > 0.1:
                        self._moving_nodes = True
                        try:
                            # Move all contained nodes by the same delta
                            moved_nodes = []
                            for node_id in self.contained_nodes:
                                node_item = scene._node_items.get(node_id)
                                if node_item:
                                    new_node_pos = node_item.pos() + delta
                                    # Temporarily disable itemChange callbacks to prevent recursion
                                    node_item.setFlag(QGraphicsItem.ItemSendsGeometryChanges, False)
                                    node_item.setPos(new_node_pos)
                                    node_item.instance.position = (new_node_pos.x(), new_node_pos.y())
                                    node_item.setFlag(QGraphicsItem.ItemSendsGeometryChanges, True)
                                    moved_nodes.append(node_item)
                            
                            # Refresh connections after moving all nodes
                            # This ensures connection lines update properly
                            scene.refresh_connections()
                        finally:
                            self._moving_nodes = False
                
                # Update last position for next movement
                self._last_position = current_pos
                
                # Update graph model with new position
                position = (current_pos.x(), current_pos.y())
                scene.graph_model.update_comment_box(self.comment_id, position=position)
        return super().itemChange(change, value)
    
    def contextMenuEvent(self, event) -> None:
        """Show context menu for comment box."""
        scene: NodeGraphScene = self.scene()  # type: ignore[assignment]
        if not isinstance(scene, NodeGraphScene):
            return
        
        event.accept()
        menu = QMenu()
        menu.setStyleSheet("""
            QMenu {
                background-color: #252526;
                border: 1px solid #3c3c3c;
                padding: 4px;
            }
            QMenu::item {
                padding: 6px 20px;
                color: #cccccc;
            }
            QMenu::item:selected {
                background-color: #094771;
                color: #ffffff;
            }
            QMenu::separator {
                height: 1px;
                background: #3c3c3c;
                margin: 4px 0px;
            }
        """)
        
        # Change name
        change_name_action = menu.addAction("Change Name")
        change_name_action.triggered.connect(lambda: scene._change_comment_name(self.comment_id))
        
        # Change color
        change_color_action = menu.addAction("Change Color")
        change_color_action.triggered.connect(lambda: scene._change_comment_color(self.comment_id))
        
        menu.addSeparator()
        
        # Delete
        delete_action = menu.addAction("Delete")
        delete_action.triggered.connect(lambda: scene._delete_comment_box(self.comment_id))
        
        menu.exec(event.screenPos())





class NodeItem(QGraphicsItem):
    """
    Node visual representation with consistent layout system.
    Blender-inspired design with beveled edges and improved visual depth.
    
    Layout Structure (top to bottom):
    ┌─────────────────────────────────────┐
    │  PADDING_TOP (8px)                  │
    │  ┌─────────────────────────────────┐│
    │  │  TITLE (height: 28px)           ││
    │  └─────────────────────────────────┘│
    │  TITLE_PORT_GAP (12px)              │
    │  ○ Port 0 (label)      (label) ○   │
    │  PORT_SPACING (26px)                │
    │  ○ Port 1 (label)      (label) ○   │
    │  PADDING_BOTTOM (12px)              │
    └─────────────────────────────────────┘
    
    Horizontal Layout:
    │ PADDING_H │ PORT │ LABEL_GAP │ ... │ LABEL_GAP │ PORT │ PADDING_H │
    """
    
    # === Layout Constants (all in pixels) ===
    # Node dimensions - vary by node type
    DEFAULT_NODE_WIDTH = 280  # Standard width
    SMALL_NODE_WIDTH = 220    # For simpler nodes
    LARGE_NODE_WIDTH = 340    # For complex nodes with many properties
    MIN_NODE_HEIGHT = 80
    CORNER_RADIUS = 6         # Subtle rounded corners for modern look
    EDITOR_SECTION_HEIGHT = 8  # Gap between title and editors
    EDITOR_SPACING = 44  # Vertical spacing between editors (label + control + gap)
    
    # Global Style Preference
    CURRENT_STYLE = "blender"  # Default to new Blender-style
    
    # Vertical spacing
    PADDING_TOP = 8
    TITLE_HEIGHT = 28         # Slightly taller title bar
    TITLE_PORT_GAP = 12  # Space between title and first port
    PORT_SPACING = 26         # Slightly more spacing between ports
    PADDING_BOTTOM = 12
    
    # Horizontal spacing
    PADDING_HORIZONTAL = 16  # Increased for better spacing
    PORT_INSET = 6       # How far port center is from node edge
    PORT_LABEL_GAP = 8   # Space between port circle and label
    
    # Blender-style colors (used when CURRENT_STYLE is "blender")
    HEADER_GRADIENT_TOP = "#4a6fa5"    # Lighter top for bevel
    HEADER_GRADIENT_MID = "#3a5683"    # Main header color
    HEADER_GRADIENT_BOTTOM = "#2d4a6e" # Darker bottom for depth
    BODY_HIGHLIGHT = "#3a3a3a"         # Top edge highlight
    BODY_MAIN = "#2d2d30"              # Main body color
    BODY_SHADOW = "#1e1e1e"            # Bottom shadow
    SOCKET_BORDER_COLOR = "#0a0a0a"    # Dark socket border
    SELECTION_GLOW = "#ff9500"         # Orange selection
    
    # Calculated positions
    @classmethod
    def _title_y_offset(cls) -> float:
        """Y offset from node top to title center."""
        return cls.PADDING_TOP + cls.TITLE_HEIGHT / 2
    
    @classmethod
    def _first_port_y_offset(cls, num_editors: int = 0) -> float:
        """Y offset from node top to first port center.
        
        Args:
            num_editors: Number of inline editors (to position ports below them)
        """
        base_offset = cls.PADDING_TOP + cls.TITLE_HEIGHT + cls.EDITOR_SECTION_HEIGHT
        if num_editors > 0:
            # Ports go below editors
            editor_height = num_editors * cls.EDITOR_SPACING + 8
            return base_offset + editor_height + cls.TITLE_PORT_GAP
        else:
            # No editors, use original spacing
            return base_offset + cls.TITLE_PORT_GAP
    
    @classmethod
    def _calculate_height(cls, num_ports: int) -> float:
        """Calculate node height based on number of ports."""
        if num_ports <= 0:
            return cls.MIN_NODE_HEIGHT
        
        content_height = (
            cls.PADDING_TOP +
            cls.TITLE_HEIGHT +
            cls.TITLE_PORT_GAP +
            (num_ports - 1) * cls.PORT_SPACING +
            cls.PADDING_BOTTOM
        )
        return max(cls.MIN_NODE_HEIGHT, content_height)
    
    def __init__(self, instance: NodeInstance) -> None:
        super().__init__()
        self.instance = instance
        # Determine width based on node type
        self.width = self._get_node_width_for_type(instance.definition.type_name)
        self.height = self.MIN_NODE_HEIGHT
        self.input_ports: Dict[str, PortItem] = {}
        self.output_ports: Dict[str, PortItem] = {}
        self._inline_editors: Dict[str, QGraphicsProxyWidget] = {}  # Store inline property editors
        self._insights_panel_proxy: Optional[QGraphicsProxyWidget] = None  # Insights panel for dataset nodes
        self._insights_panel: Optional[DatasetInsightsPanel] = None
        self.setFlags(
            QGraphicsItem.ItemIsMovable
            | QGraphicsItem.ItemIsSelectable
            | QGraphicsItem.ItemSendsGeometryChanges
        )
        self.setAcceptHoverEvents(True)
        # Disable caching to prevent artifacts when moving (Blender-style fix)
        self.setCacheMode(QGraphicsItem.NoCache)
        
        # For python_code nodes, parse the code to get dynamic parameters/ports
        # This is needed when loading saved graphs
        if instance.definition.type_name == "python_code":
            code = instance.properties.get("code", "")
            if code and code.strip():
                from ..core.node_sdk.code_parser import update_node_from_code
                changed, new_props = update_node_from_code(instance.properties, code)
                if changed:
                    instance.properties.update(new_props)
        
        # Calculate size first (including space for editors), then create editors, then position ports
        self._update_size()
        self._create_inline_editors()  # Create inline property editors
        self._update_ports()  # Position ports after editors (ports go below editors)
        self._create_insights_panel()  # Create insights panel for dataset nodes
        self.update_paused_state()
    
    def _get_node_width_for_type(self, type_name: str) -> float:
        """Determine the appropriate node width based on node type."""
        # Large nodes - complex with many properties
        large_nodes = {
            "random_forest", "gradient_boosting", "xgboost", "lightgbm", "catboost",
            "hyperparameter_tuner", "grid_search", "random_search", "cross_validation",
            "ensemble", "feature_selection", "data_balancer", "data_profiler",
            "python_code", "shap_explainer", "data_validator",
            "categorical_encoding", "feature_scaling", "categorical_normalize",
            "drop_columns", "select_columns",  # Multi-column selection nodes
            # Visualization nodes - many configurable properties
            "scatter_plot", "roc_curve", "pr_curve", "confusion_matrix_plot",
            "feature_distribution", "correlation_heatmap", "loss_curve",
            # Dataset nodes - need dropdown for dataset selection
            "dataset", "test_dataset"
        }
        # Small nodes - simple with few or no properties  
        small_nodes = {
            "console", "log", "inspect", "breakpoint", "get_variable", "set_variable",
            "increment_variable", "metrics", "prediction_output", "prediction_results"
        }
        
        if type_name in large_nodes:
            return self.LARGE_NODE_WIDTH
        elif type_name in small_nodes:
            return self.SMALL_NODE_WIDTH
        else:
            return self.DEFAULT_NODE_WIDTH

    def update_paused_state(self) -> None:
        """Update visual state based on paused property."""
        is_paused = self.instance.is_paused
        self.setOpacity(0.4 if is_paused else 1.0)
        self.update()
    
    def _create_inline_editors(self) -> None:
        """Create inline property editors for this node.
        
        Shows essential properties inline. Visualization nodes show more properties.
        """
        # Clear existing editors
        self._clear_inline_editors()
        
        schema = PROPERTY_SCHEMAS.get(self.instance.definition.type_name, {})
        
        # For python_code nodes, check if we have dynamic parameters (transformed node)
        is_transformed_python_code = False
        if self.instance.definition.type_name == "python_code":
            dynamic_schema = self._get_python_code_dynamic_schema()
            if dynamic_schema:
                # This is a transformed python_code node - use ONLY the dynamic schema
                # Don't show the "Open Code Editor" button as primary control
                schema = dynamic_schema
                is_transformed_python_code = True
            else:
                # Not transformed yet - keep the code editor button
                pass
        
        if not schema:
            return
        
        # Visualization nodes - show more properties
        visualization_nodes = {
            "scatter_plot", "roc_curve", "pr_curve", "confusion_matrix_plot",
            "feature_distribution", "correlation_heatmap", "loss_curve", "model_comparison"
        }
        is_visualization_node = self.instance.definition.type_name in visualization_nodes
        
        # Skip patterns and limits - minimal for visualization nodes, more aggressive for others
        if is_visualization_node:
            # For visualization nodes, only skip internal smoothing/gradient details
            skip_patterns = [
                "smoothing_alpha", "smoothing_polyorder", "smoothing_sigma", "smoothing_expression",
                "gradient_start", "gradient_end"
            ]
            MAX_INLINE_EDITORS = 15  # Allow more editors for visualization nodes
        elif is_transformed_python_code:
            # Transformed python_code nodes - show all parameter controls like normal nodes
            skip_patterns = []
            MAX_INLINE_EDITORS = 10  # Allow more editors for custom nodes with parameters
        else:
            # Check if this is an ML model node that needs more editors
            ml_model_nodes = {
                "random_forest", "gradient_boosting", "xgboost", "lightgbm", "catboost",
                "linear_regression", "logistic_regression", "decision_tree", "svm",
                "adaboost", "knn", "naive_bayes"
            }
            is_ml_model = self.instance.definition.type_name in ml_model_nodes
            
            # For other nodes, skip styling/color properties
            skip_patterns = [
                "background_color", "grid_color", "line_color", "point_color", 
                "curve_color", "bar_color", "train_color", "val_color", "value_color",
                "diagonal_color", "gradient_start", "gradient_end", "colormap",
                "x_label", "y_label", "z_label", "title", "legend_visible", 
                "grid_visible", "show_values", "show_ap", "show_auc",
                "smoothing_", "color_scheme", "invert_x", "invert_y", "swap_axes"
            ]
            MAX_INLINE_EDITORS = 8 if is_ml_model else 5  # More for ML models to show save_model
        
        # Calculate starting Y position for editors (below title, above ports)
        editor_start_y = -self.height / 2 + self.PADDING_TOP + self.TITLE_HEIGHT + self.EDITOR_SECTION_HEIGHT
        editor_x = -self.width / 2 + self.PADDING_HORIZONTAL
        editor_width = max(200, self.width - 2 * self.PADDING_HORIZONTAL)
        
        current_y = editor_start_y
        editor_count = 0
        
        # Special handling for outlier_treatment dynamic properties
        allowed_props = None
        if self.instance.definition.type_name == "outlier_treatment":
            strategy = self.instance.properties.get("strategy", "iqr")
            allowed_props = {"strategy", "columns"}
            if strategy == "percentile":
                allowed_props.update({"lower_percentile", "upper_percentile"})
            elif strategy == "iqr":
                allowed_props.add("iqr_multiplier")
            elif strategy == "zscore":
                allowed_props.add("zscore_threshold")
            elif strategy == "winsorize":
                allowed_props.add("winsorize_limit")
        
        # Create editors for each property in schema
        for prop_key, prop_field in schema.items():
            # Stop if we've reached the limit
            if editor_count >= MAX_INLINE_EDITORS:
                break
            
            # Use dynamic filtering if defined
            if allowed_props is not None and prop_key not in allowed_props:
                continue
            
            # Skip internal properties
            if prop_key.startswith("_"):
                continue
            
            # Skip styling/color properties
            if any(pattern in prop_key.lower() for pattern in skip_patterns):
                continue
            
            editor_widget = self._create_property_editor(prop_key, prop_field, editor_width)
            if editor_widget:
                proxy = QGraphicsProxyWidget(self)
                proxy.setWidget(editor_widget)
                proxy.setFlags(
                    QGraphicsItem.ItemIsFocusable |
                    QGraphicsItem.ItemIsSelectable |
                    QGraphicsItem.ItemSendsGeometryChanges
                )
                proxy.setAcceptHoverEvents(True)
                proxy.setAcceptedMouseButtons(Qt.LeftButton | Qt.RightButton)
                proxy.setPos(editor_x, current_y)
                proxy.setZValue(10)
                self._inline_editors[prop_key] = proxy
                current_y += self.EDITOR_SPACING
                editor_count += 1
    
    def _get_python_code_dynamic_schema(self) -> Dict[str, PropertyField]:
        """Get dynamic property schema for python_code nodes from parsed parameters."""
        import json
        
        parsed_params = self.instance.properties.get("_parsed_parameters", "")
        if not parsed_params:
            return {}
        
        try:
            parameters = json.loads(parsed_params)
        except json.JSONDecodeError:
            return {}
        
        schema = {}
        for param in parameters:
            name = param["name"]
            param_type = param.get("type", "slider")
            
            if param_type == "slider":
                schema[name] = PropertyField(
                    label=param.get("label", name.replace('_', ' ').title()),
                    default=str(param.get("default", 0)),
                    options=None,
                    required=False,
                )
                # Store slider metadata for UI
                from ..core.node_sdk.ui_generator import _SDK_PROPERTY_METADATA
                if self.instance.definition.type_name not in _SDK_PROPERTY_METADATA:
                    _SDK_PROPERTY_METADATA[self.instance.definition.type_name] = {}
                _SDK_PROPERTY_METADATA[self.instance.definition.type_name][name] = {
                    "min": param.get("min", 0),
                    "max": param.get("max", 100),
                    "step": param.get("step", 1),
                    "is_float": param.get("step", 1) < 1,
                }
            elif param_type == "checkbox":
                schema[name] = PropertyField(
                    label=param.get("label", name.replace('_', ' ').title()),
                    default="true" if param.get("default", False) else "false",
                    options=["true", "false"],
                    required=False,
                )
            elif param_type == "dropdown":
                options = param.get("options", [])
                schema[name] = PropertyField(
                    label=param.get("label", name.replace('_', ' ').title()),
                    default=param.get("default", options[0] if options else ""),
                    options=options,
                    required=False,
                )
        
        return schema
    
    def _clear_inline_editors(self) -> None:
        """Remove all inline property editors."""
        for proxy in self._inline_editors.values():
            if proxy.scene():
                proxy.scene().removeItem(proxy)
        self._inline_editors.clear()
    
    def _clear_insights_panel(self) -> None:
        """Remove insights panel."""
        if self._insights_panel_proxy:
            if self._insights_panel_proxy.scene():
                self._insights_panel_proxy.scene().removeItem(self._insights_panel_proxy)
            self._insights_panel_proxy = None
        self._insights_panel = None
    
    def refresh_inline_editors(self) -> None:
        """Refresh inline editors (e.g., when properties change)."""
        self._update_size()  # Update size first to accommodate new editors
        self._create_inline_editors()
        self.prepareGeometryChange()
        self.update()
    
    def _create_property_editor(self, prop_key: str, prop_field: PropertyField, width: int) -> Optional[QWidget]:
        """Create an inline property editor widget."""
        current_value = self.instance.properties.get(prop_key, prop_field.default)
        
        # Skip JSON array properties - these need special handling (too complex for inline)
        if "json array" in prop_field.label.lower():
            # For now, skip these - they would need a more complex UI
            # TODO: Add support for multi-column inline editors
            return None
        
        # Multi-column selector for encoding, scaling, normalization, and column selection nodes
        node_type = self.instance.definition.type_name
        
        # For python_code nodes, check if this property is a dynamic parameter
        # by checking if there's SDK metadata for it
        if node_type == "python_code":
            from ..core.node_sdk.ui_generator import _SDK_PROPERTY_METADATA
            sdk_meta = _SDK_PROPERTY_METADATA.get(node_type, {}).get(prop_key)
            if sdk_meta:
                # This is a dynamic slider parameter - use numeric editor
                return self._create_numeric_editor(prop_key, prop_field, current_value, width)
            # Skip code property - double-click opens editor, no inline buttons needed
            if prop_key == "code":
                return None
        
        if prop_key == "columns" and node_type in ("categorical_encoding", "feature_scaling", "categorical_normalize", "drop_columns", "select_columns", "outlier_treatment", "distribution_transform", "statistics"):
            return self._create_multi_column_selector(prop_key, prop_field, current_value, width)
        
        # Statistics methods multi-selector for statistics node
        if prop_key == "statistics_methods" and node_type == "statistics":
            return self._create_statistics_methods_selector(prop_key, prop_field, current_value, width)
        
        # Dataset selector dropdown for dataset nodes
        if prop_key == "dataset_id" and node_type in ("dataset", "test_dataset"):
            return self._create_dataset_dropdown(prop_key, prop_field, current_value, width)
        
        # Color properties - use color picker
        if "color" in prop_key.lower() and prop_key != "color_by":
            return self._create_color_editor(prop_key, prop_field, current_value, width)
        
        # Column dropdown (with drag-and-drop support) - single column only
        if any(col_key in prop_key.lower() for col_key in ["column", "feature", "x_column", "y_column", "z_column", "color_by"]):
            # Only handle single column properties, not multi-column (JSON arrays)
            if "json array" not in prop_field.label.lower():
                return self._create_column_dropdown(prop_key, prop_field, current_value, width)
        
        # Options/choices - use ComboBox
        if prop_field.options:
            # Boolean checkbox for true/false
            if len(prop_field.options) == 2 and set(prop_field.options) == {"true", "false"}:
                return self._create_checkbox_editor(prop_key, prop_field, current_value, width)
            # Regular dropdown
            return self._create_dropdown_editor(prop_key, prop_field, current_value, width)
        
        # Numeric inputs - check by common keywords
        # Special case: row_limit on dataset nodes should use snapping slider with dataset row count
        if prop_key == "row_limit" and node_type == "dataset":
            return self._create_row_limit_slider(prop_key, prop_field, current_value, width)
        
        if any(key in prop_key.lower() for key in ["size", "width", "alpha", "bins", "window", "sigma", "degree", "ratio", "rate", "tolerance", "state", "iter", "percentile", "multiplier", "threshold", "limit", "n_", "max_", "min_", "num_"]):
            return self._create_numeric_editor(prop_key, prop_field, current_value, width)
        
        # Default: text input
        return self._create_text_editor(prop_key, prop_field, current_value, width)
    
    def _create_dataset_dropdown(self, prop_key: str, prop_field: PropertyField, current_value: str, width: int) -> QWidget:
        """Create a dataset selector dropdown for dataset nodes.
        
        Shows the current dataset name and allows selection from available datasets.
        """
        container = QWidget()
        container.setFixedHeight(42)
        container.setFixedWidth(width)
        container.setStyleSheet("background: transparent;")
        
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        
        # Label on top showing "Dataset" or the dataset name if selected
        label = QLabel("Dataset")
        label.setStyleSheet("""
            QLabel {
                color: #a0a0a0;
                font-size: 10px;
                font-weight: 500;
                background: transparent;
                padding: 0;
                margin: 0;
            }
        """)
        label.setFixedHeight(14)
        layout.addWidget(label)
        
        # Dataset dropdown button
        dropdown = DatasetDropdownButton(self)
        dropdown.setFixedHeight(22)
        dropdown.setStyleSheet("""
            QPushButton {
                background-color: #1e1e1e;
                border: 1px solid #2a2a2a;
                border-radius: 3px;
                padding: 2px 8px;
                padding-right: 18px;
                color: #e0e0e0;
                font-size: 10px;
                text-align: left;
            }
            QPushButton:hover {
                border: 1px solid #4a6fa5;
                background-color: #252525;
            }
            QPushButton:pressed {
                background-color: #1a1a1a;
            }
        """)
        
        # Add datasets from dataset manager
        dropdown.addItem("— Select Dataset —", "")
        
        # Try to get dataset manager from scene
        scene = self.scene()
        dataset_manager = None
        if scene and hasattr(scene, 'dataset_manager'):
            dataset_manager = scene.dataset_manager
        
        current_dataset_name = None
        if dataset_manager:
            datasets = dataset_manager.list_datasets()
            for ref in datasets:
                display_text = f"{ref.name} ({ref.shape_text})"
                dropdown.addItem(display_text, ref.dataset_id)
                if ref.dataset_id == current_value:
                    current_dataset_name = ref.name
        
        # Set current value
        if current_value:
            dropdown.setCurrentByData(current_value)
            # If we couldn't find the dataset name but have an ID, add it anyway
            if not current_dataset_name and dropdown.findData(current_value) < 0:
                dropdown.addItem(f"Dataset: {current_value[:8]}...", current_value)
                dropdown.setCurrentByData(current_value)
        
        def on_changed(value: str):
            self.instance.properties[prop_key] = value
            self._emit_property_changed()
            # Update the row_limit to dataset size
            current_scene = self.scene()
            if value and current_scene and hasattr(current_scene, 'dataset_manager') and current_scene.dataset_manager:
                ref = current_scene.dataset_manager.get_dataset(value)
                if ref and ref.dataframe is not None:
                    rows = len(ref.dataframe)
                    self.instance.properties["row_limit"] = str(rows)
                    # Refresh editors to update row_limit slider
                    self.refresh_inline_editors()
                    # Trigger insights analysis (only if panel exists)
                    if self._insights_panel:
                        self._trigger_insights_analysis(ref)
            else:
                # Dataset cleared - clear insights
                if self._insights_panel:
                    self._insights_panel._clear_content()
                    self._insights_panel.stop_loading()
        
        dropdown.valueChanged.connect(on_changed)
        layout.addWidget(dropdown)
        
        return container
    
    def _create_column_dropdown(self, prop_key: str, prop_field: PropertyField, current_value: str, width: int) -> QWidget:
        """Create a column dropdown that supports drag-and-drop with vertical layout."""
        container = QWidget()
        container.setFixedHeight(42)
        container.setFixedWidth(width)
        container.setStyleSheet("background: transparent;")
        
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        
        # Clean up label text
        label_text = prop_field.label
        if "(" in label_text:
            label_text = label_text.split("(")[0].strip()
        if label_text.endswith(":"):
            label_text = label_text[:-1]
        
        # Label on top (Blender-style muted text)
        label = QLabel(label_text)
        label.setStyleSheet("""
            QLabel {
                color: #a0a0a0;
                font-size: 10px;
                font-weight: 500;
                background: transparent;
                padding: 0;
                margin: 0;
            }
        """)
        label.setFixedHeight(14)
        layout.addWidget(label)
        
        # Custom dropdown button (Blender-style with dark background)
        dropdown = ColumnDropdownButton(self, prop_key)
        dropdown.setFixedHeight(22)
        btn_style = """
            QPushButton {
                background-color: #1e1e1e;
                border: 1px solid #2a2a2a;
                border-radius: 3px;
                padding: 2px 8px;
                padding-right: 18px;
                color: #e0e0e0;
                font-size: 10px;
                text-align: left;
            }
            QPushButton:hover {
                border: 1px solid #4a6fa5;
                background-color: #252525;
            }
            QPushButton:pressed {
                background-color: #1a1a1a;
            }
        """
        dropdown.setStyleSheet(btn_style)
        dropdown.setNormalStyle(btn_style)
        
        # Populate with available columns
        columns = self._get_available_columns()
        dropdown.addItem("— Select —", "")
        for col in columns:
            dropdown.addItem(col, col)
        
        # Set current value
        if current_value:
            dropdown.setCurrentByData(current_value)
        
        # Handle selection change
        def on_changed(value: str):
            if value:
                self.instance.properties[prop_key] = value
                self._emit_property_changed()
            else:
                self.instance.properties.pop(prop_key, None)
                self._emit_property_changed()
        
        dropdown.valueChanged.connect(on_changed)
        layout.addWidget(dropdown)
        
        return container
    
    def _create_multi_column_selector(self, prop_key: str, prop_field: PropertyField, current_value: str, width: int) -> QWidget:
        """Create a multi-column selector for categorical_encoding and feature_scaling nodes."""
        container = QWidget()
        container.setFixedHeight(40)
        container.setFixedWidth(width)
        container.setStyleSheet("background: transparent;")
        
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        
        # Clean up label text
        label_text = prop_field.label
        if "(" in label_text:
            label_text = label_text.split("(")[0].strip()
        if label_text.endswith(":"):
            label_text = label_text[:-1]
        
        # Label on top
        label = QLabel(label_text)
        label.setStyleSheet("""
            QLabel {
                color: #a0a0a0;
                font-size: 10px;
                font-weight: 500;
                background: transparent;
                padding: 0;
                margin: 0;
            }
        """)
        label.setFixedHeight(14)
        layout.addWidget(label)
        
        # Multi-column selector button
        selector = MultiColumnSelectorButton(self, prop_key)
        selector.setFixedHeight(22)
        selector.setStyleSheet("""
            QPushButton {
                background-color: #1e1e1e;
                border: 1px solid #2a2a2a;
                border-radius: 3px;
                padding: 2px 8px;
                color: #e0e0e0;
                font-size: 10px;
                text-align: left;
            }
            QPushButton:hover {
                border: 1px solid #4a6fa5;
                background-color: #252525;
            }
            QPushButton:pressed {
                background-color: #1a1a1a;
            }
        """)
        
        # Set current value
        if current_value:
            selector.setSelectedColumns(current_value)
        
        # Handle selection change
        def on_changed(columns_str: str):
            self.instance.properties[prop_key] = columns_str
            self._emit_property_changed()
        
        selector.columnsChanged.connect(on_changed)
        layout.addWidget(selector)
        
        return container
    
    def _create_statistics_methods_selector(self, prop_key: str, prop_field: PropertyField, current_value: str, width: int) -> QWidget:
        """Create a statistics methods multi-selector for the statistics node."""
        container = QWidget()
        container.setFixedHeight(40)
        container.setFixedWidth(width)
        container.setStyleSheet("background: transparent;")
        
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        
        # Label on top
        label = QLabel("Statistics Methods")
        label.setStyleSheet("""
            QLabel {
                color: #a0a0a0;
                font-size: 10px;
                font-weight: 500;
                background: transparent;
                padding: 0;
                margin: 0;
            }
        """)
        label.setFixedHeight(14)
        layout.addWidget(label)
        
        # Statistics methods selector button
        selector = StatisticsMethodsSelectorButton(self, prop_key)
        selector.setFixedHeight(22)
        selector.setStyleSheet("""
            QPushButton {
                background-color: #1e1e1e;
                border: 1px solid #2a2a2a;
                border-radius: 3px;
                padding: 2px 8px;
                color: #e0e0e0;
                font-size: 10px;
                text-align: left;
            }
            QPushButton:hover {
                border: 1px solid #4a6fa5;
                background-color: #252525;
            }
            QPushButton:pressed {
                background-color: #1a1a1a;
            }
        """)
        
        # Set current value
        if current_value:
            selector.setSelectedMethods(current_value)
        
        # Handle selection change
        def on_changed(methods_str: str):
            self.instance.properties[prop_key] = methods_str
            self._emit_property_changed()
        
        selector.methodsChanged.connect(on_changed)
        layout.addWidget(selector)
        
        return container
    
    def _create_dropdown_editor(self, prop_key: str, prop_field: PropertyField, current_value: str, width: int) -> QWidget:
        """Create a dropdown editor with vertical layout using custom popup button."""
        container = QWidget()
        container.setFixedHeight(40)
        container.setFixedWidth(width)
        container.setStyleSheet("background: transparent;")
        
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        
        # Clean up label text
        label_text = prop_field.label
        if "(" in label_text:
            label_text = label_text.split("(")[0].strip()
        if label_text.endswith(":"):
            label_text = label_text[:-1]
        
        # Label on top (Blender-style muted text)
        label = QLabel(label_text)
        label.setStyleSheet("""
            QLabel {
                color: #a0a0a0;
                font-size: 10px;
                font-weight: 500;
                background: transparent;
                padding: 0;
                margin: 0;
            }
        """)
        label.setFixedHeight(14)
        layout.addWidget(label)
        
        # Custom dropdown button (Blender-style)
        dropdown = NodeDropdownButton()
        dropdown.setFixedHeight(22)
        dropdown.setStyleSheet("""
            QPushButton {
                background-color: #1e1e1e;
                border: 1px solid #2a2a2a;
                border-radius: 3px;
                padding: 2px 8px;
                padding-right: 18px;
                color: #e0e0e0;
                font-size: 10px;
                text-align: left;
            }
            QPushButton:hover {
                border: 1px solid #4a6fa5;
                background-color: #252525;
            }
            QPushButton:pressed {
                background-color: #1a1a1a;
            }
        """)
        
        # Add options
        for option in prop_field.options:
            dropdown.addItem(option, option)
        
        # Set current value
        if current_value:
            dropdown.setCurrentByData(current_value)
        elif prop_field.default:
            dropdown.setCurrentByData(prop_field.default)
        
        def on_changed(value: str):
            self.instance.properties[prop_key] = value
            self._emit_property_changed()
        
        dropdown.valueChanged.connect(on_changed)
        layout.addWidget(dropdown)
        
        return container
    
    def _create_checkbox_editor(self, prop_key: str, prop_field: PropertyField, current_value: str, width: int) -> QWidget:
        """Create a checkbox editor with Blender-style toggle."""
        container = QWidget()
        container.setFixedHeight(26)  # Single row height for checkbox
        container.setFixedWidth(width)
        container.setStyleSheet("background: transparent;")
        
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setSpacing(8)
        
        # Clean up label text
        label_text = prop_field.label
        if "(" in label_text:
            label_text = label_text.split("(")[0].strip()
        
        checkbox = QCheckBox(label_text)
        checkbox.setStyleSheet("""
            QCheckBox {
                color: #a0a0a0;
                font-size: 10px;
                font-weight: 400;
                background: transparent;
                spacing: 6px;
            }
            QCheckBox::indicator {
                width: 14px;
                height: 14px;
                border: 1px solid #2a2a2a;
                border-radius: 2px;
                background-color: #1e1e1e;
            }
            QCheckBox::indicator:hover {
                border-color: #4a6fa5;
            }
            QCheckBox::indicator:checked {
                background-color: #4a6fa5;
                border-color: #4a6fa5;
            }
            QCheckBox::indicator:checked:hover {
                background-color: #5a7fb5;
                border-color: #5a7fb5;
            }
        """)
        checkbox.setChecked(current_value.lower() == "true" if current_value else prop_field.default.lower() == "true")
        
        def on_toggled(checked: bool):
            self.instance.properties[prop_key] = "true" if checked else "false"
            self._emit_property_changed()
        
        checkbox.toggled.connect(on_toggled)
        layout.addWidget(checkbox)
        layout.addStretch()
        
        return container
    
    def _create_numeric_editor(self, prop_key: str, prop_field: PropertyField, current_value: str, width: int) -> QWidget:
        """Create a Blender-style slider editor for numeric values."""
        container = QWidget()
        container.setFixedHeight(28)  # Compact slider height
        container.setFixedWidth(width)
        container.setStyleSheet("background: transparent;")
        
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(0)
        
        # Clean up label text for display on slider
        label_text = prop_field.label
        if "(" in label_text:
            label_text = label_text.split("(")[0].strip()
        if label_text.endswith(":"):
            label_text = label_text[:-1]
        
        try:
            num_value = float(current_value) if current_value else float(prop_field.default)
            
            # Determine if this is a float (0-1 range) or integer property
            is_float = False
            min_val = 0
            max_val = 100
            decimals = 2
            
            # Priority 1: Check if PropertyField has explicit slider settings
            if prop_field.property_type == "slider":
                min_val = prop_field.slider_min
                max_val = prop_field.slider_max
                decimals = prop_field.slider_decimals
                is_float = decimals > 0
            else:
                # Priority 2: Check for SDK node property metadata
                node_type = self.instance.definition.type_name
                sdk_metadata = None
                try:
                    from ..core.node_sdk.ui_generator import get_sdk_property_metadata
                    sdk_metadata = get_sdk_property_metadata(node_type, prop_key)
                except ImportError:
                    pass  # SDK not available, use heuristics
                
                if sdk_metadata:
                    # Use SDK metadata for slider properties
                    min_val = sdk_metadata["min"]
                    max_val = sdk_metadata["max"]
                    step = sdk_metadata["step"]
                    is_float = sdk_metadata.get("is_float", False)
                    # Calculate decimals from step
                    if step < 1.0:
                        step_str = str(step)
                        if '.' in step_str:
                            decimals = len(step_str.split('.')[-1].rstrip('0'))
                        else:
                            decimals = 2
                    elif is_float:
                        decimals = 2
                    else:
                        decimals = 0
                else:
                    # Fall back to heuristics for non-SDK nodes
                    # Float properties (0-1 range): test_size, ratio, alpha, rate, threshold
                    if any(key in prop_key.lower() for key in ["test_size", "ratio", "alpha", "rate", "threshold", "tolerance"]):
                        is_float = True
                        min_val = 0.0
                        max_val = 1.0
                        decimals = 2
                    # Integer properties with specific ranges
                    elif "random_state" in prop_key.lower() or "state" in prop_key.lower():
                        min_val = 0
                        max_val = 9999
                    elif "iter" in prop_key.lower():
                        min_val = 1
                        max_val = 10000
                    elif "bins" in prop_key.lower():
                        min_val = 2
                        max_val = 100
                    elif "window" in prop_key.lower():
                        min_val = 1
                        max_val = 100
                    elif "degree" in prop_key.lower():
                        min_val = 1
                        max_val = 10
                    elif "percentile" in prop_key.lower():
                        min_val = 0
                        max_val = 100
                    elif "multiplier" in prop_key.lower():
                        is_float = True
                        min_val = 0.1
                        max_val = 10.0
                        decimals = 1
                    elif "limit" in prop_key.lower():
                        min_val = 1
                        max_val = 1000
                    elif "size" in prop_key.lower():
                        # For sizes other than test_size (which is already handled above)
                        min_val = 1
                        max_val = 1000
                    elif "width" in prop_key.lower():
                        min_val = 1
                        max_val = 500
                    elif "sigma" in prop_key.lower():
                        is_float = True
                        min_val = 0.1
                        max_val = 10.0
                        decimals = 1
            
            # Create the Blender-style slider
            slider = BlenderSliderWidget(
                label=label_text,
                min_val=min_val,
                max_val=max_val,
                value=num_value,
                is_float=is_float,
                decimals=decimals
            )
            slider.setFixedHeight(22)
            
            def on_changed(value):
                if is_float:
                    self.instance.properties[prop_key] = str(value)
                else:
                    self.instance.properties[prop_key] = str(int(value))
                self._emit_property_changed()
            
            slider.valueChanged.connect(on_changed)
            layout.addWidget(slider)
            
        except (ValueError, TypeError):
            return self._create_text_editor(prop_key, prop_field, current_value, width)
        
        return container
    
    def _create_row_limit_slider(self, prop_key: str, prop_field: PropertyField, current_value: str, width: int) -> QWidget:
        """Create a snapping slider for dataset row limit with 10 discrete segments."""
        container = QWidget()
        container.setFixedHeight(28)
        container.setFixedWidth(width)
        container.setStyleSheet("background: transparent;")
        
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(0)
        
        try:
            num_value = int(current_value) if current_value else 0
            
            # Get max value from dataset
            max_val = 10000  # Default fallback
            dataset_id = self.instance.properties.get("dataset_id")
            if dataset_id:
                scene = self.scene()
                if hasattr(scene, 'dataset_manager') and scene.dataset_manager:
                    dataset_ref = scene.dataset_manager.get_dataset(dataset_id)
                    if dataset_ref and dataset_ref.dataframe is not None:
                        max_val = len(dataset_ref.dataframe)
            
            # Calculate nice snap step (10 segments, rounded to nice number)
            # e.g., 1296675 rows -> step ~130000 -> round to 150000
            raw_step = max_val / 10
            if raw_step > 0:
                # Find order of magnitude
                import math
                magnitude = 10 ** int(math.floor(math.log10(raw_step)))
                # Round to 1, 2, or 5 times the magnitude
                normalized = raw_step / magnitude
                if normalized <= 1.5:
                    snap_step = magnitude
                elif normalized <= 3.5:
                    snap_step = 2 * magnitude
                elif normalized <= 7.5:
                    snap_step = 5 * magnitude
                else:
                    snap_step = 10 * magnitude
            else:
                snap_step = 1000
            
            # Ensure snap_step is at least 1
            snap_step = max(1, int(snap_step))
            
            slider = BlenderSliderWidget(
                label="Rows",
                min_val=0,
                max_val=max_val,
                value=num_value,
                is_float=False,
                decimals=0,
                snap_step=snap_step
            )
            slider.setFixedHeight(22)
            
            def on_changed(value):
                self.instance.properties[prop_key] = str(int(value))
                self._emit_property_changed()
            
            slider.valueChanged.connect(on_changed)
            layout.addWidget(slider)
            
        except (ValueError, TypeError):
            return self._create_text_editor(prop_key, prop_field, current_value, width)
        
        return container
    
    def _create_color_editor(self, prop_key: str, prop_field: PropertyField, current_value: str, width: int) -> QWidget:
        """Create a color picker editor with vertical layout."""
        container = QWidget()
        container.setFixedHeight(42)
        container.setFixedWidth(width)
        container.setStyleSheet("background: transparent;")
        
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        
        # Clean up label text
        label_text = prop_field.label
        if "(" in label_text:
            label_text = label_text.split("(")[0].strip()
        if label_text.endswith(":"):
            label_text = label_text[:-1]
        
        # Label on top
        label = QLabel(label_text)
        label.setStyleSheet("""
            QLabel {
                color: #9d9d9d;
                font-size: 10px;
                font-weight: 500;
                background: transparent;
                padding: 0;
                margin: 0;
            }
        """)
        label.setFixedHeight(14)
        layout.addWidget(label)
        
        # Color picker
        color_picker = ColorPickerWidget(current_value or prop_field.default or "#007acc")
        
        def on_color_changed(color_hex: str):
            self.instance.properties[prop_key] = color_hex
            self._emit_property_changed()
        
        color_picker.color_changed.connect(on_color_changed)
        layout.addWidget(color_picker)
        
        return container
    
    def _create_code_editor_launcher(self, prop_key: str, current_value: str, width: int) -> QWidget:
        """Create buttons to launch the code editor and convert to node."""
        container = QWidget()
        container.setFixedHeight(70)  # Increased for two buttons
        container.setFixedWidth(width)
        container.setStyleSheet("background: transparent;")
        
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        
        # Open Code Editor button
        btn = QPushButton("Open Code Editor")
        btn.setStyleSheet("""
            QPushButton {
                background-color: #2d2d30;
                border: 1px solid #3e3e42;
                border-radius: 3px;
                color: #e0e0e0;
                padding: 4px;
            }
            QPushButton:hover {
                background-color: #3e3e42;
                border-color: #007acc;
            }
        """)
        
        node_instance = self.instance  # Capture reference
        
        def open_editor():
            # Try external editor first
            self._open_external_code_editor()
        
        btn.clicked.connect(open_editor)
        layout.addWidget(btn)
        
        # Convert to Node button
        convert_btn = QPushButton("Convert to Node")
        convert_btn.setStyleSheet("""
            QPushButton {
                background-color: #2d2d30;
                border: 1px solid #3e3e42;
                border-radius: 3px;
                color: #e0e0e0;
                padding: 4px;
            }
            QPushButton:hover {
                background-color: #3e3e42;
                border-color: #007acc;
            }
        """)
        
        def convert_node():
            self._convert_code_to_node()
            
        convert_btn.clicked.connect(convert_node)
        layout.addWidget(convert_btn)
        
        return container

    def _create_text_editor(self, prop_key: str, prop_field: PropertyField, current_value: str, width: int) -> QWidget:
        """Create a text input editor with Blender-style vertical layout."""
        container = QWidget()
        container.setFixedHeight(40)
        container.setFixedWidth(width)
        container.setStyleSheet("background: transparent;")
        
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        
        # Clean up label text
        label_text = prop_field.label
        if "(" in label_text:
            label_text = label_text.split("(")[0].strip()
        if label_text.endswith(":"):
            label_text = label_text[:-1]
        
        # Label on top (Blender-style muted text)
        label = QLabel(label_text)
        label.setStyleSheet("""
            QLabel {
                color: #a0a0a0;
                font-size: 10px;
                font-weight: 500;
                background: transparent;
                padding: 0;
                margin: 0;
            }
        """)
        label.setFixedHeight(14)
        layout.addWidget(label)
        
        # Text input (Blender-style)
        line_edit = QLineEdit(str(current_value) if current_value else prop_field.default)
        line_edit.setFixedHeight(22)
        line_edit.setStyleSheet("""
            QLineEdit {
                background-color: #1e1e1e;
                border: 1px solid #2a2a2a;
                border-radius: 3px;
                padding: 2px 8px;
                color: #e0e0e0;
                font-size: 10px;
            }
            QLineEdit:hover {
                border: 1px solid #4a6fa5;
                background-color: #252525;
            }
            QLineEdit:focus {
                border: 1px solid #4a6fa5;
            }
        """)
        
        def on_changed():
            self.instance.properties[prop_key] = line_edit.text()
            self._emit_property_changed()
        
        line_edit.editingFinished.connect(on_changed)
        layout.addWidget(line_edit)
        
        return container
    
    def _get_available_columns(self) -> List[str]:
        """Get available columns from connected dataframe input.
        
        Traces backwards through the graph to find the source dataset node,
        handling intermediate processing nodes that pass data through.
        """
        scene = self.scene()
        if not isinstance(scene, NodeGraphScene) or not scene.dataset_manager:
            return []
        
        # Common dataframe-like input port names
        dataframe_ports = ["dataframe", "data", "input", "train", "test", "df"]
        
        def find_dataset_from_node(node_id: str, visited: set) -> Optional[List[str]]:
            """Recursively trace back to find the source dataset."""
            if node_id in visited:
                return None
            visited.add(node_id)
            
            node = scene.graph_model.nodes.get(node_id)
            if not node:
                return None
            
            # If this is a dataset node, get its columns
            if node.definition.type_name == "dataset":
                dataset_id = node.properties.get("dataset_id")
                if dataset_id:
                    dataset = scene.dataset_manager.get_dataset(dataset_id)
                    if dataset and hasattr(dataset, 'dataframe'):
                        return list(dataset.dataframe.columns)
                return None
            
            # Otherwise, look for incoming dataframe connections and trace back
            for connection in scene.graph_model.connections:
                if connection.target_node == node_id:
                    # Check if target port is a dataframe-like port
                    if any(port in connection.target_port.lower() for port in dataframe_ports):
                        result = find_dataset_from_node(connection.source_node, visited)
                        if result:
                            return result
            
            return None
        
        # Find connection to this node's dataframe input
        for connection in scene.graph_model.connections:
            if connection.target_node == self.instance.node_id:
                # Check if target port is a dataframe-like port
                if any(port in connection.target_port.lower() for port in dataframe_ports):
                    columns = find_dataset_from_node(connection.source_node, set())
                    if columns:
                        return columns
        
        return []
    
    def _refresh_column_dropdown(self, prop_key: str, new_column: Optional[str] = None) -> None:
        """Refresh a column dropdown when columns become available or column is dropped."""
        proxy = self._inline_editors.get(prop_key)
        if not proxy:
            return
        
        widget = proxy.widget()
        if not widget:
            return
        
        # Find the dropdown button in the widget
        dropdown = widget.findChild(ColumnDropdownButton)
        if not dropdown:
            return
        
        # Get current selection
        current_selection = dropdown.currentData()
        
        # Refresh available columns
        columns = self._get_available_columns()
        
        # Clear and repopulate
        dropdown.clear()
        dropdown.addItem("— Select —", "")
        
        for col in columns:
            dropdown.addItem(col, col)
        
        # If new_column was provided but not found, add it
        if new_column and dropdown.findData(new_column) < 0:
            dropdown.addItem(new_column, new_column)
        
        # Set selection
        target = new_column or current_selection
        if target:
            dropdown.setCurrentByData(target)
    
    def _refresh_all_column_dropdowns(self) -> None:
        """Refresh all column dropdowns (e.g., when a dataset connection is made)."""
        schema = PROPERTY_SCHEMAS.get(self.instance.definition.type_name, {})
        for prop_key in schema.keys():
            if any(col_key in prop_key.lower() for col_key in ["column", "feature", "group_by", "x_column", "y_column", "z_column", "color_by"]):
                self._refresh_column_dropdown(prop_key)
    
    def _emit_property_changed(self) -> None:
        """Emit property changed signal."""
        scene = self.scene()
        if isinstance(scene, NodeGraphScene):
            scene.properties_changed.emit(self.instance.node_id, dict(self.instance.properties))
            # Refresh ports if needed (for dynamic outputs or inputs)
            if self.instance.definition.supports_dynamic_outputs or self.instance.definition.supports_dynamic_inputs:
                self.refresh_ports()
            
            # Refresh inline editors for nodes with dynamic properties
            if self.instance.definition.type_name in ("outlier_treatment", "dataset"):
                # Use singleShot to defer the refresh, preventing crash due to
                # destroying widget while it's still processing the signal
                QTimer.singleShot(0, self.refresh_inline_editors)

    def _update_ports(self) -> None:
        """Update ports based on current instance definition and properties."""
        # Remove old ports
        for port_item in list(self.input_ports.values()) + list(self.output_ports.values()):
            if port_item.scene():
                port_item.scene().removeItem(port_item)
        self.input_ports.clear()
        self.output_ports.clear()
        
        # Calculate number of editors for port positioning
        num_editors = len(self._inline_editors)
        
        # Add input ports
        effective_inputs = self.instance.get_effective_inputs() if hasattr(self.instance, 'get_effective_inputs') else self.instance.definition.inputs
        for idx, spec in enumerate(effective_inputs):
            port_item = PortItem(self, spec, idx)
            # Manually position port to account for editors
            port_y = self._first_port_y_offset(num_editors) + idx * self.PORT_SPACING
            port_x = -self.width / 2 + self.PORT_INSET
            port_item.setPos(QPointF(port_x, -self.height / 2 + port_y))
            self.input_ports[spec.name] = port_item
        
        # Add output ports
        effective_outputs = self.instance.get_effective_outputs()
        for idx, spec in enumerate(effective_outputs):
            port_item = PortItem(self, spec, idx)
            # Manually position port to account for editors
            port_y = self._first_port_y_offset(num_editors) + idx * self.PORT_SPACING
            port_x = self.width / 2 - self.PORT_INSET
            port_item.setPos(QPointF(port_x, -self.height / 2 + port_y))
            self.output_ports[spec.name] = port_item
    
    def _update_size(self) -> None:
        """Update node size based on current ports and inline editors."""
        # IMPORTANT: Notify the graphics system that geometry is about to change
        # This prevents rendering artifacts when node size changes
        self.prepareGeometryChange()
        
        effective_outputs = self.instance.get_effective_outputs()
        effective_inputs = self.instance.get_effective_inputs() if hasattr(self.instance, 'get_effective_inputs') else self.instance.definition.inputs
        max_ports = max(len(effective_inputs), len(effective_outputs))
        
        # Calculate base height for ports
        base_height = self._calculate_height(max_ports)
        
        # Count inline editors with same logic as _create_inline_editors
        is_transformed_python_code = False
        if self.instance.definition.type_name == "python_code":
            dynamic_schema = self._get_python_code_dynamic_schema()
            if dynamic_schema:
                is_transformed_python_code = True
        
        if is_transformed_python_code:
            MAX_INLINE_EDITORS = 10
            skip_patterns = []
            schema = dynamic_schema  # Use dynamic schema for size calculation
        else:
            # Check for visualization nodes
            visualization_nodes = {
                "scatter_plot", "roc_curve", "pr_curve", "confusion_matrix_plot",
                "feature_distribution", "correlation_heatmap", "loss_curve", "model_comparison"
            }
            is_visualization_node = self.instance.definition.type_name in visualization_nodes
            
            # Check for ML model nodes
            ml_model_nodes = {
                "random_forest", "gradient_boosting", "xgboost", "lightgbm", "catboost",
                "linear_regression", "logistic_regression", "decision_tree", "svm",
                "adaboost", "knn", "naive_bayes"
            }
            is_ml_model = self.instance.definition.type_name in ml_model_nodes
            
            if is_visualization_node:
                MAX_INLINE_EDITORS = 15
                skip_patterns = [
                    "smoothing_alpha", "smoothing_polyorder", "smoothing_sigma", "smoothing_expression",
                    "gradient_start", "gradient_end"
                ]
            elif is_ml_model:
                MAX_INLINE_EDITORS = 8
                skip_patterns = [
                    "background_color", "grid_color", "line_color", "point_color", 
                    "curve_color", "bar_color", "train_color", "val_color", "value_color",
                    "diagonal_color", "gradient_start", "gradient_end", "colormap",
                    "x_label", "y_label", "z_label", "title", "legend_visible", 
                    "grid_visible", "show_values", "show_ap", "show_auc",
                    "smoothing_", "color_scheme", "invert_x", "invert_y", "swap_axes"
                ]
            else:
                MAX_INLINE_EDITORS = 5
                skip_patterns = [
                    "background_color", "grid_color", "line_color", "point_color", 
                    "curve_color", "bar_color", "train_color", "val_color", "value_color",
                    "diagonal_color", "gradient_start", "gradient_end", "colormap",
                    "x_label", "y_label", "z_label", "title", "legend_visible", 
                    "grid_visible", "show_values", "show_ap", "show_auc",
                    "smoothing_", "color_scheme", "invert_x", "invert_y", "swap_axes"
                ]
            schema = PROPERTY_SCHEMAS.get(self.instance.definition.type_name, {})
        
        # Special handling for outlier_treatment dynamic properties in size calculation
        allowed_props = None
        if self.instance.definition.type_name == "outlier_treatment":
            strategy = self.instance.properties.get("strategy", "iqr")
            allowed_props = {"strategy", "columns"}
            if strategy == "percentile":
                allowed_props.update({"lower_percentile", "upper_percentile"})
            elif strategy == "iqr":
                allowed_props.add("iqr_multiplier")
            elif strategy == "zscore":
                allowed_props.add("zscore_threshold")
            elif strategy == "winsorize":
                allowed_props.add("winsorize_limit")
        
        num_editors = 0
        for prop_key in schema.keys():
            if num_editors >= MAX_INLINE_EDITORS:
                break
            
            # Use dynamic filtering if defined
            if allowed_props is not None and prop_key not in allowed_props:
                continue
            
            if prop_key.startswith("_"):
                continue
            if any(pattern in prop_key.lower() for pattern in skip_patterns):
                continue
            if "json array" not in schema[prop_key].label.lower():
                num_editors += 1
        
        if num_editors > 0:
            editor_height = num_editors * self.EDITOR_SPACING + 8
            port_offset = self.TITLE_PORT_GAP
            self.height = base_height + editor_height + port_offset
        else:
            self.height = base_height
    
    def refresh_ports(self) -> None:
        """Refresh ports when properties change (for dynamic inputs/outputs)."""
        old_output_port_names = set(self.output_ports.keys())
        old_input_port_names = set(self.input_ports.keys())
        
        scene = self.scene()
        is_node_graph_scene = isinstance(scene, NodeGraphScene)
        
        # BEFORE updating ports, remove ALL connections involving this node
        # This prevents orphaned connections from hanging in the air
        if is_node_graph_scene:
            # Collect all connections involving this node
            connections_to_remove = []
            for key, conn_item in list(scene._connection_items.items()):
                source_node, source_port, target_node, target_port = key
                if source_node == self.instance.node_id or target_node == self.instance.node_id:
                    connections_to_remove.append(key)
            
            # Remove all connection items from scene
            for key in connections_to_remove:
                conn_item = scene._connection_items.pop(key, None)
                if conn_item and conn_item.scene():
                    scene.removeItem(conn_item)
            
            # Remove from graph model
            if connections_to_remove:
                scene.graph_model.connections = [
                    c for c in scene.graph_model.connections
                    if not (c.source_node == self.instance.node_id or c.target_node == self.instance.node_id)
                ]
                # Play disconnect sound
                scene._sound_manager.play_disconnect()
        
        # Now update size and ports
        self._update_size()  # Update size first, then ports
        self._update_ports()
        
        new_output_port_names = set(self.output_ports.keys())
        new_input_port_names = set(self.input_ports.keys())
        
        # Rebuild connections for ports that still exist (if any were preserved)
        if is_node_graph_scene:
            # Check if any connections in the graph model still reference this node
            # (they shouldn't after the cleanup above, but just in case)
            connections_to_rebuild = []
            for conn in scene.graph_model.connections:
                if conn.source_node == self.instance.node_id or conn.target_node == self.instance.node_id:
                    # Only rebuild if both ports still exist
                    source_item = scene._node_items.get(conn.source_node)
                    target_item = scene._node_items.get(conn.target_node)
                    
                    if source_item and target_item:
                        source_port = source_item.output_ports.get(conn.source_port)
                        target_port = target_item.input_ports.get(conn.target_port)
                        
                        if source_port and target_port:
                            connections_to_rebuild.append(conn)
            
            # Recreate connection items with new port references
            for conn in connections_to_rebuild:
                source_item = scene._node_items.get(conn.source_node)
                target_item = scene._node_items.get(conn.target_node)
                
                if source_item and target_item:
                    source_port = source_item.output_ports.get(conn.source_port)
                    target_port = target_item.input_ports.get(conn.target_port)
                    
                    if source_port and target_port:
                        conn_item = ConnectionItem(source_port, target_port, conn)
                        scene.addItem(conn_item)
                        key = (conn.source_node, conn.source_port, conn.target_node, conn.target_port)
                        scene._connection_items[key] = conn_item
            
            scene.refresh_connections()
        self.update()
    
    def _create_insights_panel(self) -> None:
        """Create insights panel for dataset nodes."""
        # Only create for dataset nodes
        if self.instance.definition.type_name not in ("dataset", "test_dataset"):
            return
        
        # Create the panel widget
        self._insights_panel = DatasetInsightsPanel()
        
        # Connect to expand/collapse signal to update bounding rect
        self._insights_panel.expanded_changed.connect(self._on_insights_panel_expanded_changed)
        
        # Create proxy widget to embed in graphics scene
        self._insights_panel_proxy = QGraphicsProxyWidget(self)
        self._insights_panel_proxy.setWidget(self._insights_panel)
        self._insights_panel_proxy.setFlags(
            QGraphicsItem.ItemIsFocusable |
            QGraphicsItem.ItemIsSelectable
        )
        self._insights_panel_proxy.setAcceptHoverEvents(True)
        self._insights_panel_proxy.setAcceptedMouseButtons(Qt.LeftButton | Qt.RightButton)
        
        # Position panel below the node
        self._update_insights_panel_position()
        
        # Use QTimer to defer analysis until after node is fully added to scene
        from PySide6.QtCore import QTimer
        QTimer.singleShot(100, self._try_trigger_insights_analysis)
    
    def _on_insights_panel_expanded_changed(self, expanded: bool):
        """Handle insights panel expand/collapse."""
        self.prepareGeometryChange()
        self._update_insights_panel_position()
        self.update()
    
    def _update_insights_panel_position(self) -> None:
        """Update insights panel position below the node."""
        if not self._insights_panel_proxy or not self._insights_panel:
            return
        
        # Match panel width to node width
        self._insights_panel.setFixedWidth(int(self.width))
        
        # Position panel centered below the node
        panel_x = -self.width / 2
        panel_y = self.height / 2  # Below the node
        self._insights_panel_proxy.setPos(panel_x, panel_y)
        self._insights_panel_proxy.setZValue(5)  # Above node body but below connections
    
    def _try_trigger_insights_analysis(self) -> None:
        """Try to trigger insights analysis if dataset is assigned."""
        if not self._insights_panel:
            return
        
        dataset_id = self.instance.properties.get("dataset_id")
        if not dataset_id:
            return
        
        scene = self.scene()
        if not scene or not hasattr(scene, 'dataset_manager') or not scene.dataset_manager:
            return
        
        ref = scene.dataset_manager.get_dataset(dataset_id)
        if ref:
            self._trigger_insights_analysis(ref)
    
    def _trigger_insights_analysis(self, dataset_ref) -> None:
        """Trigger background analysis for dataset insights."""
        if not self._insights_panel:
            return
        
        # Get thread pool from scene
        scene = self.scene()
        if not scene:
            return
        
        # Try to get thread pool from scene or create one
        thread_pool = None
        if hasattr(scene, 'thread_pool'):
            thread_pool = scene.thread_pool
        else:
            # Create a thread pool if not available
            from PySide6.QtCore import QThreadPool
            thread_pool = QThreadPool.globalInstance()
        
        # Start analysis
        self._insights_panel.start_analysis(dataset_ref, thread_pool)
        
        # Update panel position after analysis starts (in case size changes)
        self._update_insights_panel_position()
        self.prepareGeometryChange()
        self.update()
    
    def _update_title(self, new_title: str) -> None:
        """Update the node's display title."""
        if new_title:
            self._custom_title = new_title
        self.update()  # Trigger repaint
    
    def get_display_name(self) -> str:
        """Get the node's display name (custom or definition name)."""
        if hasattr(self, '_custom_title') and self._custom_title:
            return self._custom_title
        return self.instance.definition.display_name

    def boundingRect(self) -> QRectF:
        """Return bounding rect including insights panel if present."""
        base_rect = QRectF(-self.width / 2, -self.height / 2, self.width, self.height)
        
        # Add insights panel height if present and expanded
        if self._insights_panel and self._insights_panel._is_expanded:
            panel_height = self._insights_panel.EXPANDED_HEIGHT
        elif self._insights_panel:
            panel_height = self._insights_panel.COLLAPSED_HEIGHT
        else:
            panel_height = 0
        
        if panel_height > 0:
            # Extend bounding rect downward to include panel
            base_rect.setBottom(base_rect.bottom() + panel_height)
        
        return base_rect
    
    def shape(self) -> QPainterPath:
        """Return the shape of the node for hit testing."""
        path = QPainterPath()
        rect = self.boundingRect()
        # Only round the top corners, bottom is extended for insights panel
        if self._insights_panel:
            # Node body (rounded top corners)
            node_rect = QRectF(rect.left(), rect.top(), rect.width(), self.height)
            path.addRoundedRect(node_rect, self.CORNER_RADIUS, self.CORNER_RADIUS)
            # Insights panel (rectangular, attached below)
            if rect.height() > self.height:
                panel_rect = QRectF(rect.left(), rect.top() + self.height, rect.width(), rect.height() - self.height)
                path.addRect(panel_rect)
        else:
            path.addRoundedRect(rect, self.CORNER_RADIUS, self.CORNER_RADIUS)
        return path

    def paint(self, painter, option, widget=None) -> None:  # noqa: D401
        """Paint the node with Blender-inspired design."""
        style_mode = getattr(NodeItem, "CURRENT_STYLE", "blender")
        
        rect = self.boundingRect()
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        
        # Check if node is paused
        is_paused = self.instance.is_paused
        
        # === BLENDER-STYLE DESIGN ===
        if style_mode == "blender":
            # Drop shadow for depth (draw first, behind everything)
            shadow_offset = 3
            shadow_rect = rect.adjusted(shadow_offset, shadow_offset, shadow_offset, shadow_offset)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(QColor(0, 0, 0, 50)))
            painter.drawRoundedRect(shadow_rect, self.CORNER_RADIUS + 1, self.CORNER_RADIUS + 1)
            
            # Selection glow (draw before body)
            if self.isSelected():
                glow_rect = rect.adjusted(-3, -3, 3, 3)
                painter.setPen(QPen(QColor(self.SELECTION_GLOW), 2.5))
                painter.setBrush(Qt.NoBrush)
                painter.drawRoundedRect(glow_rect, self.CORNER_RADIUS + 2, self.CORNER_RADIUS + 2)
            
            # Status indicator glow
            border_color = QColor(self.SOCKET_BORDER_COLOR)
            border_width = 1
            if is_paused:
                border_color = QColor("#666666")
                border_width = 2
            elif self.instance.status == NodeStatus.RUNNING:
                border_color = QColor(Colors.STATUS_RUNNING)
                border_width = 2
            elif self.instance.status == NodeStatus.SUCCESS:
                border_color = QColor(Colors.STATUS_SUCCESS)
                border_width = 2
            elif self.instance.status == NodeStatus.ERROR:
                border_color = QColor(Colors.STATUS_ERROR)
                border_width = 2
            elif self.instance.status == NodeStatus.SKIPPED:
                border_color = QColor("#555555")
            
            # Body background with bevel gradient
            body_gradient = QLinearGradient(rect.topLeft(), rect.bottomLeft())
            if is_paused:
                body_gradient.setColorAt(0, QColor("#333333"))
                body_gradient.setColorAt(0.05, QColor("#2a2a2a"))
                body_gradient.setColorAt(0.95, QColor("#2a2a2a"))
                body_gradient.setColorAt(1, QColor("#1a1a1a"))
            else:
                body_gradient.setColorAt(0, QColor(self.BODY_HIGHLIGHT))
                body_gradient.setColorAt(0.05, QColor(self.BODY_MAIN))
                body_gradient.setColorAt(0.95, QColor(self.BODY_MAIN))
                body_gradient.setColorAt(1, QColor(self.BODY_SHADOW))
            
            painter.setPen(QPen(border_color, border_width))
            painter.setBrush(QBrush(body_gradient))
            painter.drawRoundedRect(rect, self.CORNER_RADIUS, self.CORNER_RADIUS)
            
            # Header bar with gradient for bevel effect
            header_height = self.TITLE_HEIGHT + self.PADDING_TOP
            header_rect = QRectF(rect.left(), rect.top(), rect.width(), header_height)
            
            # Clip to node shape for header
            clip_path = QPainterPath()
            clip_path.addRoundedRect(rect, self.CORNER_RADIUS, self.CORNER_RADIUS)
            painter.setClipPath(clip_path)
            
            # Header gradient for bevel
            header_gradient = QLinearGradient(header_rect.topLeft(), header_rect.bottomLeft())
            if is_paused:
                header_gradient.setColorAt(0, QColor("#4a4a4a"))
                header_gradient.setColorAt(0.5, QColor("#3a3a3a"))
                header_gradient.setColorAt(1, QColor("#2a2a2a"))
                # Custom Nodes / Python Code - Special Yellow/Gold Style
                if self.instance.definition.category == "Custom Nodes" or self.instance.definition.type_name == "python_code":
                   header_gradient.setColorAt(0, QColor("#D4AF37"))      # Gold/Yellow Top
                   header_gradient.setColorAt(0.5, QColor("#C5A028"))    # Gold Middle
                   header_gradient.setColorAt(1, QColor("#A6861E"))      # Darker Gold Bottom
                else:
                    header_gradient.setColorAt(0, QColor(self.HEADER_GRADIENT_TOP))
                    header_gradient.setColorAt(0.5, QColor(self.HEADER_GRADIENT_MID))
                    header_gradient.setColorAt(1, QColor(self.HEADER_GRADIENT_BOTTOM))
            
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(header_gradient))
            painter.drawRect(header_rect)
            
            # Subtle highlight line at top for bevel effect
            painter.setPen(QPen(QColor(255, 255, 255, 30), 1))
            painter.drawLine(
                int(rect.left() + self.CORNER_RADIUS), int(rect.top() + 1),
                int(rect.right() - self.CORNER_RADIUS), int(rect.top() + 1)
            )
            
            # Separator line under header
            painter.setPen(QPen(QColor(0, 0, 0, 80), 1))
            painter.drawLine(
                int(rect.left()), int(rect.top() + header_height),
                int(rect.right()), int(rect.top() + header_height)
            )
            
            painter.setClipping(False)
        
        # === MODERN FLAT STYLE ===
        elif style_mode == "modern":
            # Draw shadow
            shadow_rect = rect.translated(0, 2)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(QColor(0, 0, 0, 60)))
            painter.drawRoundedRect(shadow_rect, self.CORNER_RADIUS, self.CORNER_RADIUS)
            
            bg_color = QColor(Colors.NODE_BACKGROUND)
            if self.isSelected():
                bg_color = QColor(Colors.NODE_BACKGROUND_SELECTED)
            
            border_color = QColor(Colors.NODE_BORDER)
            border_width = 1
            
            if self.isSelected():
                border_color = QColor(Colors.NODE_BORDER_SELECTED)
                border_width = 2
            
            if is_paused:
                border_color = QColor(Colors.TEXT_DISABLED)
                bg_color = bg_color.darker(120)
            elif self.instance.status == NodeStatus.RUNNING:
                border_color = QColor(Colors.STATUS_RUNNING)
                border_width = 2
            elif self.instance.status == NodeStatus.SUCCESS:
                border_color = QColor(Colors.STATUS_SUCCESS)
                border_width = 2
            elif self.instance.status == NodeStatus.ERROR:
                border_color = QColor(Colors.STATUS_ERROR)
                border_width = 2
            elif self.instance.status == NodeStatus.SKIPPED:
                border_color = QColor(Colors.TEXT_DISABLED)
            
            painter.setBrush(QBrush(bg_color))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(rect, self.CORNER_RADIUS, self.CORNER_RADIUS)
            
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(border_color, border_width))
            painter.drawRoundedRect(rect, self.CORNER_RADIUS, self.CORNER_RADIUS)
            
            # Header
            header_height = self.TITLE_HEIGHT + self.PADDING_TOP
            title_rect = QRectF(rect.left(), rect.top(), rect.width(), header_height)
            clip_path = QPainterPath()
            clip_path.addRoundedRect(rect, self.CORNER_RADIUS, self.CORNER_RADIUS)
            painter.setClipPath(clip_path)
            
            header_color = QColor("#3e3e42")
            painter.fillRect(title_rect, header_color)
            
            painter.setPen(QPen(QColor("#007acc"), 1))
            painter.drawLine(rect.left(), rect.top(), rect.right(), rect.top())
            
            painter.setPen(QPen(QColor(Colors.BORDER_LIGHT), 1))
            painter.drawLine(rect.left(), rect.top() + header_height,
                           rect.right(), rect.top() + header_height)
            
            painter.setClipping(False)
        
        # === CLASSIC GRADIENT STYLE ===
        else:
            shadow_rect = rect.translated(0, 2)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(QColor(0, 0, 0, 60)))
            painter.drawRoundedRect(shadow_rect, self.CORNER_RADIUS, self.CORNER_RADIUS)
            
            gradient = QLinearGradient(rect.topLeft(), rect.bottomLeft())
            if self.isSelected():
                gradient.setColorAt(0, QColor(42, 45, 62))
                gradient.setColorAt(1, QColor(35, 38, 52))
                border_color = QColor(Colors.NODE_BORDER_SELECTED)
                border_width = 3
            else:
                gradient.setColorAt(0, QColor(42, 45, 62))
                gradient.setColorAt(1, QColor(30, 33, 45))
                border_color = QColor(Colors.NODE_BORDER)
                border_width = 2
            
            if is_paused:
                border_color = QColor("#666666")
                gradient.setColorAt(0, QColor(35, 35, 45))
                gradient.setColorAt(1, QColor(25, 25, 35))
            elif self.instance.status == NodeStatus.RUNNING:
                border_color = QColor("#FFD700")
                border_width = 3
            elif self.instance.status == NodeStatus.SUCCESS:
                border_color = QColor("#32CD32")
                border_width = 3
            elif self.instance.status == NodeStatus.ERROR:
                border_color = QColor("#FF4500")
                border_width = 3
            elif self.instance.status == NodeStatus.SKIPPED:
                border_color = QColor("#555555")
                border_width = 2
            
            painter.setBrush(QBrush(gradient))
            painter.setPen(QPen(border_color, border_width))
            painter.drawRoundedRect(rect, self.CORNER_RADIUS, self.CORNER_RADIUS)

        # === Common Elements (all styles) ===
        
        # Custom highlight if configured
        highlight_color = self.instance.properties.get("_highlight_color", "")
        if highlight_color:
            try:
                c = QColor(highlight_color)
                if c.isValid():
                    painter.setPen(QPen(c, 2, Qt.DashLine))
                    painter.setBrush(Qt.NoBrush)
                    painter.drawRoundedRect(rect.adjusted(-3, -3, 3, 3), self.CORNER_RADIUS+2, self.CORNER_RADIUS+2)
            except:
                pass
        
        # Pause icon
        if is_paused:
            icon_size = 16
            icon_x = rect.right() - icon_size - 8
            icon_y = rect.top() + 8
            icon_rect = QRectF(icon_x, icon_y, icon_size, icon_size)
            
            painter.setBrush(QBrush(QColor(80, 80, 80, 220)))
            painter.setPen(QPen(QColor(180, 180, 180), 1))
            painter.drawRoundedRect(icon_rect, 3, 3)
            
            bar_width = 3
            bar_height = 10
            bar_spacing = 2
            center_x = icon_rect.center().x()
            center_y = icon_rect.center().y()
            
            painter.setBrush(QBrush(QColor(255, 255, 255)))
            painter.setPen(Qt.NoPen)
            left_bar = QRectF(center_x - bar_spacing/2 - bar_width, center_y - bar_height/2, bar_width, bar_height)
            painter.drawRect(left_bar)
            right_bar = QRectF(center_x + bar_spacing/2, center_y - bar_height/2, bar_width, bar_height)
            painter.drawRect(right_bar)
        
        # Title text
        title_color = QColor("#f0f0f0") if style_mode == "blender" else QColor(Colors.TEXT_PRIMARY)
        if is_paused:
            title_color = QColor("#999999")
        painter.setPen(title_color)
        font = QFont("Segoe UI", 10, QFont.Bold)
        painter.setFont(font)
        title_rect = QRectF(
            rect.left() + self.PADDING_HORIZONTAL,
            rect.top() + self.PADDING_TOP,
            rect.width() - 2 * self.PADDING_HORIZONTAL,
            self.TITLE_HEIGHT
        )
        display_name = self.instance.get_display_name()
        # Left-align title for Blender style, center for others
        align = Qt.AlignLeft | Qt.AlignVCenter if style_mode == "blender" else Qt.AlignCenter | Qt.AlignVCenter
        painter.drawText(title_rect, align | Qt.TextSingleLine, display_name)
        
        # Port labels
        label_color = QColor("#a0a0a0") if style_mode == "blender" else QColor(Colors.TEXT_SECONDARY)
        if is_paused:
            label_color = QColor("#777777")
        painter.setPen(label_color)
        font = QFont("Segoe UI", 9)
        painter.setFont(font)
        
        label_height = 14
        port_radius = PortItem.RADIUS
        label_x_offset = self.PORT_INSET + port_radius + self.PORT_LABEL_GAP
        label_width = self.width / 2 - label_x_offset - self.PADDING_HORIZONTAL
        
        num_editors = len(self._inline_editors)
        
        # Input port labels (left side)
        for idx, (name, port) in enumerate(self.input_ports.items()):
            port_y = -self.height / 2 + self._first_port_y_offset(num_editors) + idx * self.PORT_SPACING
            label_rect = QRectF(
                -self.width / 2 + label_x_offset,
                port_y - label_height / 2,
                label_width,
                label_height
            )
            painter.drawText(label_rect, Qt.AlignLeft | Qt.AlignVCenter | Qt.TextSingleLine, name)
        
        # Output port labels (right side)
        for idx, (name, port) in enumerate(self.output_ports.items()):
            port_y = -self.height / 2 + self._first_port_y_offset(num_editors) + idx * self.PORT_SPACING
            label_rect = QRectF(
                self.PADDING_HORIZONTAL,
                port_y - label_height / 2,
                label_width,
                label_height
            )
            painter.drawText(label_rect, Qt.AlignRight | Qt.AlignVCenter | Qt.TextSingleLine, name)

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemSceneHasChanged:
            # Item was added to or removed from scene
            if value:  # Added to scene
                # Try to trigger analysis now that we're in the scene
                from PySide6.QtCore import QTimer
                QTimer.singleShot(50, self._try_trigger_insights_analysis)
        elif change == QGraphicsItem.ItemPositionHasChanged:
            self.instance.position = (self.pos().x(), self.pos().y())
            scene = self.scene()
            if isinstance(scene, NodeGraphScene):
                # Refresh connections when node moves
                scene.refresh_connections()
                # Update comment box bounds to fit the node (no constraining)
                scene._update_comment_boxes_for_node(self.instance.node_id)
            # Update insights panel position
            self._update_insights_panel_position()
        return super().itemChange(change, value)

    def update_status(self, status: NodeStatus) -> None:
        """Update the visual status of the node."""
        self.instance.status = status
        self.update()
    
    def mousePressEvent(self, event) -> None:
        """Handle mouse press - check if click is on a proxy widget first."""
        # Check if click is on a proxy widget (inline editor)
        scene_pos = event.scenePos()
        for proxy in self._inline_editors.values():
            # Get proxy's bounding rect in scene coordinates
            proxy_rect = proxy.boundingRect()
            proxy_scene_pos = proxy.scenePos()
            proxy_scene_rect = QRectF(
                proxy_scene_pos.x() + proxy_rect.x(),
                proxy_scene_pos.y() + proxy_rect.y(),
                proxy_rect.width(),
                proxy_rect.height()
            )
            if proxy_scene_rect.contains(scene_pos):
                # Click is on a proxy widget - let Qt handle event propagation
                # Don't accept the event here, let it propagate to the proxy
                event.ignore()  # Let event propagate to proxy widget
                super().mousePressEvent(event)
                # If event was accepted by proxy, don't handle node movement
                if event.isAccepted():
                    return
                # If not accepted, continue to normal handling
                break
        
        # Not on a proxy widget or proxy didn't accept - handle normally
        if event.button() == Qt.RightButton:
            # Right-click selects the node (like left-click)
            scene: NodeGraphScene = self.scene()  # type: ignore[assignment]
            if isinstance(scene, NodeGraphScene):
                if not self.isSelected():
                    scene.clearSelection()
                    self.setSelected(True)
                    scene.node_selected.emit(self.instance.node_id)
                # Store that we clicked on a node (view will check for drag)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        super().mouseReleaseEvent(event)
        # Final update of comment box bounds after node movement completes
        # This time we can update position since movement is complete
        scene = self.scene()
        if isinstance(scene, NodeGraphScene):
            # Refresh connections one final time after movement completes
            scene.refresh_connections()
            
            for comment_box in scene._comment_boxes.values():
                if self.instance.node_id in comment_box.contained_nodes:
                    # Final update with position adjustment
                    comment_box.update_bounds(skip_position_update=False)
    
    def mouseDoubleClickEvent(self, event) -> None:
        """Handle double-click to open external editor for python_code nodes."""
        if self.instance.definition.type_name == "python_code":
            # Open external code editor
            print(f"[DEBUG] Double-click detected on python_code node: {self.instance.node_id}")
            self._open_external_code_editor(event.screenPos())
            event.accept()
            return
        
        # Default behavior for other nodes
        super().mouseDoubleClickEvent(event)
    
    def _convert_code_to_node(self) -> None:
        """Convert the python_code node's code into a registered SDK node."""
        from ..core.node_sdk.dynamic_registry import get_dynamic_registry
        from PySide6.QtWidgets import QMessageBox, QDialog, QVBoxLayout, QLabel, QLineEdit, QCheckBox, QDialogButtonBox
        
        # Get the code
        code = self.instance.properties.get("code", "")
        if not code or not code.strip():
            QMessageBox.warning(
                None,
                "No Code",
                "Please write some code first before converting to a node."
            )
            return
        
        # Get dynamic registry
        scene = self.scene()
        if not scene or not hasattr(scene, 'registry'):
            QMessageBox.warning(
                None,
                "Error",
                "Could not access node registry."
            )
            return
        
        registry = scene.registry
        dynamic_registry = get_dynamic_registry()
        
        if not dynamic_registry:
            # Create dynamic registry if it doesn't exist
            from ..core.node_sdk.dynamic_registry import DynamicNodeRegistry, set_dynamic_registry
            dynamic_registry = DynamicNodeRegistry(registry)
            set_dynamic_registry(dynamic_registry)
        
        # Create Custom Dialog
        dialog = QDialog()
        dialog.setWindowTitle("Convert to Node")
        dialog.resize(400, 180)
        
        layout = QVBoxLayout(dialog)
        
        layout.addWidget(QLabel("Node Name:"))
        name_input = QLineEdit()
        name_input.setText(f"Custom Node {self.instance.node_id[:8]}")
        # Select all text for easy replacement
        name_input.selectAll()
        layout.addWidget(name_input)
        
        layout.addSpacing(10)
        
        persist_cb = QCheckBox("Save to Custom Nodes category (Persistent)")
        persist_cb.setToolTip("If checked, this node will be saved to your disk and available in future sessions.")
        layout.addWidget(persist_cb)
        
        layout.addSpacing(10)
        
        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        button_box.accepted.connect(dialog.accept)
        button_box.rejected.connect(dialog.reject)
        layout.addWidget(button_box)
        
        name_input.setFocus()
        
        if dialog.exec() != QDialog.Accepted:
            return
            
        node_name = name_input.text().strip()
        if not node_name:
            QMessageBox.warning(None, "Invalid Name", "Node name cannot be empty.")
            return

        should_persist = persist_cb.isChecked()
        
        # Generate and register the node
        try:
            definition = None
            if should_persist:
                 definition = dynamic_registry.save_custom_node(node_name, code)
            else:
                 definition = dynamic_registry.generate_and_register_node(
                    self.instance.node_id,
                    code,
                    node_name
                )
            
            if definition:
                action = "saved and registered" if should_persist else "registered"
                location = "Custom Nodes" if should_persist else definition.category
                
                QMessageBox.information(
                    None,
                    "Success",
                    f"Node '{definition.display_name}' has been {action}!\n\n"
                    f"It is available in the '{location}' category.\n"
                    f"{'It will persist across restarts.' if should_persist else 'It is available for this session only.'}"
                )
                
                # Refresh node palette
                self._refresh_node_palette_in_main_window()
            else:
                QMessageBox.warning(
                    None,
                    "Error",
                    "Failed to generate node from code.\n\n"
                    "Please check the console for error details."
                )
        except Exception as e:
            import traceback
            QMessageBox.critical(
                None,
                "Error",
                f"Error converting code to node:\n{str(e)}\n\n{traceback.format_exc()}"
            )


    
    def _refresh_node_palette_in_main_window(self) -> None:
        """Refresh the node palette in the main window."""
        scene = self.scene()
        if not scene:
            return
        
        # Find the main window through the view
        views = scene.views()
        if views:
            view = views[0]
            main_window = view.window()
            if main_window:
                # Refresh all node palettes in the main window
                self._refresh_all_node_palettes(main_window)
    
    def _refresh_all_node_palettes(self, widget) -> None:
        """Recursively find and refresh all NodePalette widgets."""
        from .widgets import NodePalette
        
        # Check if this widget is a NodePalette
        if isinstance(widget, NodePalette):
            widget.refresh()
        
        # Recursively check children
        for child in widget.findChildren(QWidget):
            if isinstance(child, NodePalette):
                child.refresh()
    
    def _open_external_code_editor(self, pos: Optional[QPoint] = None) -> None:
        """Open the node's code in an external editor with selection menu."""
        try:
            from ..core.editor_launcher import open_external_editor, is_editor_open, detect_editors
            from PySide6.QtGui import QCursor
            
            node_id = self.instance.node_id
            current_code = self.instance.properties.get("code", "")
            
            # Detect available editors
            editors = detect_editors()
            
            if not editors:
                # Fallback to built-in message
                from PySide6.QtWidgets import QMessageBox
                QMessageBox.warning(
                    None,
                    "No Editor Found",
                    "No supported external code editors (VS Code, Cursor, Sublime) found."
                )
                return
            
            target_editor_name = None
            
            # If we have multiple editors or want to force selection, show menu
            # The user explicitly requested a menu to select the editor
            menu = QMenu()
            menu.setStyleSheet("""
                QMenu {
                    background-color: #252526;
                    border: 1px solid #3e3e42;
                    padding: 4px;
                }
                QMenu::item {
                    padding: 6px 20px;
                    color: #cccccc;
                }
                QMenu::item:selected {
                    background-color: #094771;
                    color: #ffffff;
                }
            """)
            
            # Title action (disabled)
            title = menu.addAction("Open with:")
            title.setEnabled(False)
            menu.addSeparator()
            
            # Add action for each editor
            for ed in editors:
                action = menu.addAction(ed.name)
                action.setData(ed.name)
            
            # Show menu
            if pos is None:
                pos = QCursor.pos()
                
            selected_action = menu.exec(pos)
            
            if selected_action:
                target_editor_name = selected_action.data()
            else:
                # User cancelled menu
                return
            
            # Define callback to update node properties when code changes
            def on_code_changed(new_code: str) -> None:
                self.instance.properties["code"] = new_code
                self._emit_property_changed()
            
            # Open editor
            success, message = open_external_editor(
                node_id=node_id,
                initial_code=current_code,
                on_code_changed=on_code_changed,
                editor_name=target_editor_name
            )
            
            if not success:
                # Fallback to built-in editor if external editor fails
                from PySide6.QtWidgets import QMessageBox
                reply = QMessageBox.question(
                    None,
                    "External Editor Not Available",
                    f"Could not open {target_editor_name}:\n{message}\n\n"
                    "Would you like to use the built-in editor instead?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.Yes
                )
                
                if reply == QMessageBox.Yes:
                    # Open built-in editor as fallback
                    from .code_editor import CodeEditorDialog
                    code = current_code
                    
                    # Provide a default template if code is empty
                    if not code.strip():
                        code = """# Aurora ML Builder - Custom Python Code
# Available variables:
#   df - The input DataFrame from previous node
#   inputs - Dictionary of all connected inputs
#   np - NumPy module
#   pd - Pandas module
#
# Set 'df' to pass a modified DataFrame to the next node
# Set 'result' to output a custom value

# Example: Add a new column
# df['new_column'] = df['existing_column'] * 2

# Your code here:

"""
                    
                    # Get the main window as parent for proper dialog display
                    main_window = None
                    view = self.scene().views()[0] if self.scene() and self.scene().views() else None
                    if view:
                        main_window = view.window()
                    
                    dialog = CodeEditorDialog(code, main_window)
                    dialog.setModal(True)
                    
                    if dialog.exec() == QDialog.Accepted:
                        new_code = dialog.get_code()
                        self.instance.properties["code"] = new_code
                        self._emit_property_changed()
        except Exception as e:
            # Show error and fallback to built-in editor
            from PySide6.QtWidgets import QMessageBox
            import traceback
            error_msg = f"Error opening external editor: {str(e)}\n\n{traceback.format_exc()}"
            QMessageBox.critical(
                None,
                "Error",
                error_msg
            )
    
    def contextMenuEvent(self, event) -> None:
        """Show context menu for single node (when right-clicked without drag)."""
        scene: NodeGraphScene = self.scene()  # type: ignore[assignment]
        if not isinstance(scene, NodeGraphScene):
            return
        
        event.accept()
        
        menu = QMenu()
        
        # For dataset nodes, add "Generate Default Pipeline" option at the top
        if self.instance.definition.type_name == "dataset":
            generate_pipeline_action = menu.addAction("Generate Default Pipeline")
            generate_pipeline_action.triggered.connect(
                lambda: scene.generate_pipeline_requested.emit(self.instance.node_id)
            )
            menu.addSeparator()
        
        # Delete node action
        delete_action = menu.addAction("Delete Node")
        delete_action.triggered.connect(lambda: scene._delete_node(self.instance.node_id))
        
        # Disconnect all connections action
        disconnect_action = menu.addAction("Disconnect All")
        disconnect_action.triggered.connect(lambda: scene._disconnect_node(self.instance.node_id))
        
        # Isolate (Pause) action - as requested by user
        # Visual effect: opacity goes down (same as pause)
        is_paused = self.instance.is_paused
        isolate_text = "Resume Pipeline" if is_paused else "Isolate"
        isolate_action = menu.addAction(isolate_text)
        isolate_action.triggered.connect(lambda: scene._set_nodes_paused([self.instance.node_id], not is_paused))
        
        menu.addSeparator()
        
        # Duplicate node action
        duplicate_action = menu.addAction("Duplicate Node")
        duplicate_action.triggered.connect(lambda: scene._duplicate_node(self.instance.node_id))
        
        # Reset properties action
        reset_action = menu.addAction("Reset Properties")
        reset_action.triggered.connect(lambda: scene._reset_node_properties(self.instance.node_id))
        
        menu.addSeparator()
        
        # Highlight/Color submenu
        highlight_menu = menu.addMenu("Highlight")
        highlight_none_action = highlight_menu.addAction("None (Remove Highlight)")
        highlight_none_action.triggered.connect(lambda: scene._set_node_highlight(self.instance.node_id, ""))
        highlight_menu.addSeparator()
        
        # Predefined highlight colors
        highlight_colors = [
            ("Yellow", "#FFD700"),
            ("Green", "#32CD32"),
            ("Blue", "#007ACC"),
            ("Red", "#FF4500"),
            ("Purple", "#9B59B6"),
            ("Orange", "#FF8C00"),
            ("Cyan", "#00CED1"),
            ("Pink", "#FF69B4"),
        ]
        for color_name, color_hex in highlight_colors:
            color_action = highlight_menu.addAction(color_name)
            color_action.triggered.connect(lambda checked, c=color_hex: scene._set_node_highlight(self.instance.node_id, c))
        
        highlight_custom_action = highlight_menu.addAction("Custom Color...")
        highlight_custom_action.triggered.connect(lambda: scene._set_node_highlight_custom(self.instance.node_id))
        
        menu.addSeparator()
        
        # Select connected nodes action
        select_connected_action = menu.addAction("Select Connected Nodes")
        select_connected_action.triggered.connect(lambda: scene._select_connected_nodes(self.instance.node_id))
        
        # Center view on node action
        center_action = menu.addAction("Center View on Node")
        center_action.triggered.connect(lambda: scene._center_view_on_node(self.instance.node_id))
        
        # Show menu at cursor position
        menu.exec(event.screenPos())


class NodeGraphScene(QGraphicsScene):
    node_selected = Signal(object)
    connection_created = Signal(object)  # Emits Connection object
    state_changed = Signal()  # Emitted when state changes (for undo/redo)
    generate_pipeline_requested = Signal(str)  # Emits node_id for dataset nodes requesting pipeline generation
    properties_changed = Signal(str, dict)  # Emits (node_id, properties) when node properties change
    generate_graph_requested = Signal(str)  # Emits node_id for visualization nodes requesting graph generation

    def __init__(self, registry: NodeRegistry, dataset_manager=None, data_inspector=None) -> None:
        super().__init__()
        self.registry = registry
        self.dataset_manager = dataset_manager
        self.data_inspector = data_inspector
        self.graph_model = GraphModel()
        self.dataset_manager = dataset_manager  # Store dataset_manager for inline editors
        self.data_inspector = data_inspector  # Store data_inspector for column dropdowns
        self._node_items: Dict[str, NodeItem] = {}
        self._connection_items: Dict[Tuple[str, str, str, str], ConnectionItem] = {}
        self._comment_boxes: Dict[str, CommentBoxItem] = {}
        self._drag_connection: Optional[ConnectionItem] = None
        self._drag_source_port: Optional[PortItem] = None
        self._undo_manager: Optional[UndoManager] = None
        self._sound_manager = SoundManager.instance()  # Initialize sound manager
        # Large scene rect like Unreal Engine Blueprints - effectively infinite workspace
        # Using a very large rect that expands as needed
        self.setSceneRect(-50000, -50000, 100000, 100000)
        self.setBackgroundBrush(QBrush(QColor(Colors.BACKGROUND_PRIMARY)))
        self.selectionChanged.connect(self._notify_selection)
        self._selection_toolbar_proxy: Optional[QGraphicsProxyWidget] = None
        
        # Connect property changes to auto-regenerate nodes from code
        self.properties_changed.connect(self._on_properties_changed)
    
    def set_undo_manager(self, undo_manager: UndoManager) -> None:
        """Set the undo manager for this scene."""
        self._undo_manager = undo_manager
    
    def _save_state(self) -> None:
        """Save current state for undo/redo."""
        if self._undo_manager:
            self._undo_manager.save_state(self.graph_model, self.registry)
            self.state_changed.emit()
    
    def clear_status_colors(self) -> None:
        """Clear execution status colors from all nodes (reset to IDLE)."""
        from ..core.nodes import NodeStatus
        for node_item in self._node_items.values():
            if node_item.instance.status in (NodeStatus.SUCCESS, NodeStatus.ERROR, NodeStatus.RUNNING):
                node_item.update_status(NodeStatus.IDLE)
    
    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:
        """Draw modern grid background - supports infinite scrolling like Unreal Blueprints."""
        super().drawBackground(painter, rect)
        
        # Draw subtle grid pattern that extends infinitely
        grid_size = 20
        left = int(rect.left()) - (int(rect.left()) % grid_size)
        top = int(rect.top()) - (int(rect.top()) % grid_size)
        
        lines = []
        # Vertical lines - draw only what's visible
        x = left
        while x < rect.right():
            lines.append((QPointF(x, rect.top()), QPointF(x, rect.bottom())))
            x += grid_size
        
        # Horizontal lines - draw only what's visible
        y = top
        while y < rect.bottom():
            lines.append((QPointF(rect.left(), y), QPointF(rect.right(), y)))
            y += grid_size
        
        # Draw major grid lines (every 10th line) slightly more visible
        major_grid_size = grid_size * 10
        major_left = int(rect.left()) - (int(rect.left()) % major_grid_size)
        major_top = int(rect.top()) - (int(rect.top()) % major_grid_size)
        
        major_lines = []
        # Major vertical lines
        x = major_left
        while x < rect.right():
            major_lines.append((QPointF(x, rect.top()), QPointF(x, rect.bottom())))
            x += major_grid_size
        
        # Major horizontal lines
        y = major_top
        while y < rect.bottom():
            major_lines.append((QPointF(rect.left(), y), QPointF(rect.right(), y)))
            y += major_grid_size
        
        # Draw minor grid lines
        painter.setPen(QPen(QColor(Colors.BORDER_LIGHT), 1))
        for line in lines:
            painter.drawLine(line[0], line[1])
        
        # Draw major grid lines (slightly more visible)
        painter.setPen(QPen(QColor(Colors.BORDER_LIGHT).lighter(120), 1.5))
        for line in major_lines:
            painter.drawLine(line[0], line[1])

    def create_node(self, definition: NodeDefinition, position: QPointF, properties: Optional[Dict[str, str]] = None) -> NodeInstance:
        self._save_state()
        node_id = uuid.uuid4().hex
        instance = NodeInstance(
            node_id=node_id,
            definition=definition,
            properties=dict(properties or {}),
            position=(position.x(), position.y()),
        )
        self.graph_model.add_node(instance)
        item = NodeItem(instance)
        item.setPos(position)
        self.addItem(item)
        self._node_items[node_id] = item
        
        # Expand scene rect if node is placed outside current bounds (like Unreal Blueprints)
        node_rect = item.boundingRect()
        node_scene_rect = node_rect.translated(position)
        current_scene_rect = self.sceneRect()
        if not current_scene_rect.contains(node_scene_rect):
            # Expand scene rect to include the new node with padding
            expanded_rect = current_scene_rect.united(node_scene_rect.adjusted(-1000, -1000, 1000, 1000))
            self.setSceneRect(expanded_rect)
        
        return instance

    def connect_nodes(self, source_node: str, source_port: str, target_node: str, target_port: str) -> None:
        source_item = self._node_items.get(source_node)
        target_item = self._node_items.get(target_node)
        if not source_item or not target_item:
            return
        source_port_item = source_item.output_ports.get(source_port)
        target_port_item = target_item.input_ports.get(target_port)
        if not source_port_item or not target_port_item:
            return
        connection = Connection(
            source_node=source_node,
            source_port=source_port,
            target_node=target_node,
            target_port=target_port,
        )
        self.graph_model.add_connection(connection)
        item = ConnectionItem(source_port_item, target_port_item, connection)
        self.addItem(item)
        key = (connection.source_node, connection.source_port, connection.target_node, connection.target_port)
        self._connection_items[key] = item

    def handle_port_pressed(self, port_item: PortItem) -> None:
        if port_item.port_spec.direction == PortDirection.INPUT:
            # allow drag from input if a connection exists to break it later
            return
        self._drag_source_port = port_item
        self._drag_connection = ConnectionItem(port_item)
        self.addItem(self._drag_connection)

    def handle_port_released(self, port_item: PortItem) -> None:
        if self._drag_connection and self._drag_source_port:
            if (
                port_item.port_spec.direction == PortDirection.INPUT
                and port_item.node_item != self._drag_source_port.node_item
            ):
                self._finalize_connection(self._drag_source_port, port_item)
        self._clear_drag_connection()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_connection is not None:
            self._drag_connection.set_target_pos(event.scenePos())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_connection and self._drag_source_port:
            target_port = self._port_at(event.scenePos())
            if target_port:
                self._finalize_connection(self._drag_source_port, target_port)
        self._clear_drag_connection()
        super().mouseReleaseEvent(event)

    def _port_at(self, pos: QPointF) -> Optional[PortItem]:
        for item in self.items(pos):
            if isinstance(item, PortItem) and item.port_spec.direction == PortDirection.INPUT:
                if item.node_item != self._drag_source_port.node_item:
                    return item
        return None

    def _clear_drag_connection(self) -> None:
        if self._drag_connection:
            self.removeItem(self._drag_connection)
        self._drag_connection = None
        self._drag_source_port = None

    def _finalize_connection(self, source_port: PortItem, target_port: PortItem) -> None:
        self._save_state()
        connection = Connection(
            source_node=source_port.node_item.instance.node_id,
            source_port=source_port.port_spec.name,
            target_node=target_port.node_item.instance.node_id,
            target_port=target_port.port_spec.name,
        )
        
        # Enforce one-to-one connections: one output can only connect to one input
        # Check if this source output is already connected to another input
        to_remove_source = []
        for key, conn_item in self._connection_items.items():
            # key format: (source_node, source_port, target_node, target_port)
            if key[0] == connection.source_node and key[1] == connection.source_port:
                # This output port is already connected, remove the old connection
                to_remove_source.append(key)
                self.removeItem(conn_item)
        
        # Remove old connections from data structures
        for key in to_remove_source:
            self._connection_items.pop(key, None)
        self.graph_model.connections = [
            c
            for c in self.graph_model.connections
            if not (c.source_node == connection.source_node and c.source_port == connection.source_port)
        ]
        
        # Ensure single incoming connection per target port (one input can only have one connection)
        to_remove_target = []
        for key, conn_item in self._connection_items.items():
            if key[2] == connection.target_node and key[3] == connection.target_port:
                to_remove_target.append(key)
                self.removeItem(conn_item)
        
        # Play disconnect sound if replacing existing connections
        if to_remove_source or to_remove_target:
            self._sound_manager.play_disconnect()
        
        for key in to_remove_target:
            self._connection_items.pop(key, None)
        self.graph_model.connections = [
            c
            for c in self.graph_model.connections
            if not (c.target_node == connection.target_node and c.target_port == connection.target_port)
        ]
        
        # Prevent duplicate (same source and target)
        existing_key = (connection.source_node, connection.source_port, connection.target_node, connection.target_port)
        if existing_key in self._connection_items:
            return
        
        # Create the new connection
        self.graph_model.add_connection(connection)
        item = ConnectionItem(source_port, target_port, connection)
        self.addItem(item)
        self._connection_items[existing_key] = item
        self.connection_created.emit(connection)
        
        # Play connection sound effect
        self._sound_manager.play_connect()
        
        # Refresh column dropdowns for target node (columns may now be available)
        target_item = self._node_items.get(connection.target_node)
        if target_item:
            target_item._refresh_all_column_dropdowns()

    def refresh_connections(self) -> None:
        for item in self._connection_items.values():
            # Reload joints from connection (important after undo/redo)
            item.reload_joints_from_connection()
            item.update_path()

    def delete_selected(self) -> None:
        """Delete selected nodes (with undo support)."""
        selected_nodes = [item for item in self.selectedItems() if isinstance(item, NodeItem)]
        if selected_nodes:
            self._save_state()
        for item in selected_nodes:
            self._remove_node(item.instance.node_id)
        if not self.selectedItems():
            self.node_selected.emit(None)

    def _delete_node(self, node_id: str) -> None:
        """Delete a node (with undo support)."""
        self._save_state()
        self._remove_node(node_id)
        if not self.selectedItems():
            self.node_selected.emit(None)
    
    def _disconnect_node(self, node_id: str) -> None:
        """Disconnect all connections from a node without deleting it."""
        self._save_state()
        to_remove = []
        for key, conn_item in list(self._connection_items.items()):
            source_node, source_port, target_node, target_port = key
            if source_node == node_id or target_node == node_id:
                to_remove.append(key)
                self.removeItem(conn_item)
        
        # Play disconnect sound if any connections were removed
        if to_remove:
            self._sound_manager.play_disconnect()
        
        for key in to_remove:
            self._connection_items.pop(key, None)
        
        self.graph_model.connections = [
            c for c in self.graph_model.connections 
            if c.source_node != node_id and c.target_node != node_id
        ]
        self.refresh_connections()
    
    def _duplicate_node(self, node_id: str) -> None:
        """Duplicate a node with its properties."""
        node = self.graph_model.nodes.get(node_id)
        if not node:
            return
        
        self._save_state()
        
        # Create new node instance with same properties
        new_node_id = uuid.uuid4().hex  # Use same format as create_node
        new_node = NodeInstance(
            node_id=new_node_id,
            definition=node.definition,
            properties=dict(node.properties),  # Copy properties
            position=(node.position[0] + 50, node.position[1] + 50),  # Offset position
            status=NodeStatus.IDLE,
        )
        
        self.graph_model.add_node(new_node)
        item = NodeItem(new_node)
        item.setPos(QPointF(new_node.position[0], new_node.position[1]))
        self.addItem(item)
        self._node_items[new_node_id] = item
        
        # Select the new node
        self.clearSelection()
        item.setSelected(True)
        self.node_selected.emit(new_node_id)
    
    def _reset_node_properties(self, node_id: str) -> None:
        """Reset node properties to defaults."""
        node = self.graph_model.nodes.get(node_id)
        if not node:
            return
        
        self._save_state()
        
        # Reset to default properties (empty dict uses defaults from schema)
        node.properties.clear()
        
        # Refresh the node item to reflect changes
        item = self._node_items.get(node_id)
        if item:
            item.refresh_ports()
            self.update()
        
        # Emit property change signal
        self.node_selected.emit(node_id)  # Trigger properties panel refresh
    
    def _select_connected_nodes(self, node_id: str) -> None:
        """Select all nodes connected to this node."""
        connected_node_ids = set()
        
        # Find all connected nodes
        for conn in self.graph_model.connections:
            if conn.source_node == node_id:
                connected_node_ids.add(conn.target_node)
            elif conn.target_node == node_id:
                connected_node_ids.add(conn.source_node)
        
        # Select connected nodes
        self.clearSelection()
        for connected_id in connected_node_ids:
            item = self._node_items.get(connected_id)
            if item:
                item.setSelected(True)
        
        # Also select the original node
        original_item = self._node_items.get(node_id)
        if original_item:
            original_item.setSelected(True)
    
    def _center_view_on_node(self, node_id: str) -> None:
        """Center the view on a specific node."""
        item = self._node_items.get(node_id)
        if item:
            # Find the view and center on the node
            views = self.views()
            if views:
                view = views[0]
                view.centerOn(item)
    
    def _set_node_highlight(self, node_id: str, color: str) -> None:
        """Set highlight color for a node."""
        node = self.graph_model.nodes.get(node_id)
        if not node:
            return
        
        self._save_state()
        
        if color:
            node.properties["_highlight_color"] = color
        else:
            node.properties.pop("_highlight_color", None)
        
        # Refresh the node visual
        item = self._node_items.get(node_id)
        if item:
            item.update()
    
    def _set_node_highlight_custom(self, node_id: str) -> None:
        """Open color picker for custom highlight color."""
        from PySide6.QtWidgets import QColorDialog
        
        node = self.graph_model.nodes.get(node_id)
        if not node:
            return
        
        current_color = node.properties.get("_highlight_color", "#007ACC")
        try:
            initial_color = QColor(current_color)
        except Exception:
            initial_color = QColor("#007ACC")
        
        color = QColorDialog.getColor(initial_color, None, "Select Highlight Color")
        if color.isValid():
            self._set_node_highlight(node_id, color.name())
    

    
    def _delete_selected_nodes(self, node_ids: List[str]) -> None:
        """Delete multiple nodes."""
        if not node_ids:
            return
        self._save_state()
        for node_id in node_ids:
            self._remove_node(node_id)
        if not self.selectedItems():
            self.node_selected.emit(None)
    
    def _disconnect_selected_nodes(self, node_ids: List[str]) -> None:
        """Disconnect all connections from selected nodes."""
        if not node_ids:
            return
        self._save_state()
        for node_id in node_ids:
            self._disconnect_node(node_id)
    
    def _set_nodes_paused(self, node_ids: List[str], paused: bool) -> None:
        """Set paused state for multiple nodes using state-driven mechanism."""
        if not node_ids:
            return
        
        self._save_state()
        for node_id in node_ids:
            node = self.graph_model.nodes.get(node_id)
            if node:
                # Use proper state-driven set_paused method
                node.set_paused(paused)
                # Update visual appearance
                node_item = self._node_items.get(node_id)
                if node_item:
                    node_item.update_paused_state()
        
        self.state_changed.emit()
        # Hide the context menu after action
        self._hide_selection_context_menu()
    
    def _hide_selection_context_menu(self) -> None:
        """Hide the selection context menu if visible."""
        # Clean up any proxy widgets if they exist
        if hasattr(self, '_selection_menu_proxy') and self._selection_menu_proxy:
            self.removeItem(self._selection_menu_proxy)
            self._selection_menu_proxy = None
        if hasattr(self, '_selection_toolbar_proxy') and self._selection_toolbar_proxy:
            self.removeItem(self._selection_toolbar_proxy)
            self._selection_toolbar_proxy = None
    
    def show_box_selection_menu(self, global_pos: QPoint, selected_items: List[NodeItem]) -> None:
        """Show simple context menu after box selection completes."""
        if not selected_items:
            return
        
        # Get node IDs
        node_ids = [item.instance.node_id for item in selected_items]
        paused_nodes = [nid for nid in node_ids if self.graph_model.nodes.get(nid) and self.graph_model.nodes[nid].is_paused]
        all_paused = len(paused_nodes) == len(node_ids)
        any_paused = len(paused_nodes) > 0
        
        # Create simple menu
        menu = QMenu()
        menu.setStyleSheet("""
            QMenu {
                background-color: #252526;
                border: 1px solid #3c3c3c;
                padding: 4px;
            }
            QMenu::item {
                padding: 6px 20px;
                color: #cccccc;
            }
            QMenu::item:selected {
                background-color: #094771;
                color: #ffffff;
            }
            QMenu::separator {
                height: 1px;
                background: #3c3c3c;
                margin: 4px 0px;
            }
        """)
        
        # Pause/Resume actions
        if all_paused:
            resume_action = menu.addAction("Resume Selected Pipelines")
            resume_action.triggered.connect(lambda: self._set_nodes_paused(node_ids, False))
        elif any_paused:
            resume_action = menu.addAction(f"Resume Paused ({len(paused_nodes)})")
            resume_action.triggered.connect(lambda: self._set_nodes_paused(paused_nodes, False))
            unpaused = [nid for nid in node_ids if nid not in paused_nodes]
            pause_action = menu.addAction(f"Pause Active ({len(unpaused)})")
            pause_action.triggered.connect(lambda: self._set_nodes_paused(unpaused, True))
        else:
            pause_action = menu.addAction("Pause Selected Pipelines")
            pause_action.triggered.connect(lambda: self._set_nodes_paused(node_ids, True))
        
        menu.addSeparator()
        
        # Group by (Comment Box) action
        group_action = menu.addAction("Group by")
        group_action.triggered.connect(lambda: self._create_comment_box_for_nodes(node_ids))
        
        menu.addSeparator()
        
        # Duplicate action
        duplicate_action = menu.addAction("Duplicate Selected")
        duplicate_action.triggered.connect(lambda: self._duplicate_selected_nodes(node_ids))
        
        menu.addSeparator()
        
        # Delete actions
        delete_action = menu.addAction("Delete Selected")
        delete_action.triggered.connect(lambda: self._delete_selected_nodes(node_ids))
        
        all_ids = list(self.graph_model.nodes.keys())
        delete_all_action = menu.addAction("Delete All Pipelines")
        delete_all_action.triggered.connect(lambda: self._delete_selected_nodes(all_ids))
        
        # Show menu at cursor
        menu.exec(global_pos)
    
    # Keep old method names for compatibility
    def _show_selection_context_menu_at_cursor(self, selected_items: List[NodeItem], pos: QPointF) -> None:
        """Deprecated - redirects to show_box_selection_menu."""
        # Convert scene pos to global pos through views
        views = self.views()
        if views:
            view = views[0]
            view_pos = view.mapFromScene(pos)
            global_pos = view.mapToGlobal(view_pos.toPoint())
            self.show_box_selection_menu(global_pos, selected_items)
    
    def _show_selection_toolbar(self, selected_items: List[NodeItem], pos: Optional[QPointF] = None) -> None:
        """Deprecated - redirects to show_box_selection_menu."""
        if pos:
            self._show_selection_context_menu_at_cursor(selected_items, pos)
    
    def _duplicate_selected_nodes(self, node_ids: List[str]) -> None:
        """Duplicate selected nodes."""
        if not node_ids:
            return
        
        self._save_state()
        
        new_node_ids = []
        for node_id in node_ids:
            node = self.graph_model.nodes.get(node_id)
            if not node:
                continue
            
            # Create new node instance with same properties
            new_node_id = uuid.uuid4().hex
            new_node = NodeInstance(
                node_id=new_node_id,
                definition=node.definition,
                properties=dict(node.properties),  # Copy properties
                position=(node.position[0] + 50, node.position[1] + 50),  # Offset position
                status=NodeStatus.IDLE,
            )
            
            self.graph_model.add_node(new_node)
            item = NodeItem(new_node)
            item.setPos(QPointF(new_node.position[0], new_node.position[1]))
            self.addItem(item)
            self._node_items[new_node_id] = item
            new_node_ids.append(new_node_id)
        
        # Select the new nodes
        self.clearSelection()
        for new_node_id in new_node_ids:
            item = self._node_items.get(new_node_id)
            if item:
                item.setSelected(True)
        
        if new_node_ids:
            self.node_selected.emit(new_node_ids[0])
    
    def _remove_node(self, node_id: str) -> None:
        item = self._node_items.pop(node_id, None)
        if item:
            self.removeItem(item)
        self.graph_model.nodes.pop(node_id, None)
        to_remove = []
        for key, conn_item in self._connection_items.items():
            source_node, _, target_node, _ = key
            if source_node == node_id or target_node == node_id:
                to_remove.append(key)
                self.removeItem(conn_item)
        for key in to_remove:
            self._connection_items.pop(key, None)
        self.graph_model.connections = [
            c for c in self.graph_model.connections if c.source_node != node_id and c.target_node != node_id
        ]
        
        # Remove node from comment boxes
        for comment_box in self._comment_boxes.values():
            comment_box.remove_node(node_id)
            # Update comment box bounds
            comment_box.update_bounds()
            # If comment box is empty, we could optionally delete it, but let's keep it for now
        
        # Update graph model comment boxes
        for comment_id, comment_data in list(self.graph_model.comment_boxes.items()):
            node_ids = comment_data.get("node_ids", [])
            if node_id in node_ids:
                node_ids.remove(node_id)
                self.graph_model.update_comment_box(comment_id, node_ids=node_ids)

    def set_graph_model(self, graph: GraphModel) -> None:
        """Set the graph model and rebuild the scene."""
        self.clear()
        self._node_items.clear()
        self._connection_items.clear()
        self._comment_boxes.clear()
        self.graph_model = graph
        
        # Recreate node items
        for node in graph.nodes.values():
            item = NodeItem(node)
            item.setPos(QPointF(node.position[0], node.position[1]))
            self.addItem(item)
            self._node_items[node.node_id] = item
        
        # Recreate comment boxes
        for comment_id, comment_data in graph.comment_boxes.items():
            color_hex = comment_data.get("color", "#6496FF")
            color = QColor(color_hex)
            color.setAlpha(30)  # Semi-transparent
            comment_box = CommentBoxItem(
                comment_id,
                comment_data.get("name", "Comment"),
                color
            )
            position = comment_data.get("position", (0.0, 0.0))
            pos = QPointF(position[0], position[1])
            comment_box.setPos(pos)
            comment_box._last_position = pos  # Initialize position tracking
            
            # Add nodes to comment box
            for node_id in comment_data.get("node_ids", []):
                comment_box.add_node(node_id)
            
            self.addItem(comment_box)
            self._comment_boxes[comment_id] = comment_box
            
        # Update comment box bounds after all items are added
        for comment_box in self._comment_boxes.values():
            comment_box.update_bounds()
            
        # Recreate connection items
        for conn in graph.connections:
            source_item = self._node_items.get(conn.source_node)
            target_item = self._node_items.get(conn.target_node)
            
            if source_item and target_item:
                source_port = source_item.output_ports.get(conn.source_port)
                target_port = target_item.input_ports.get(conn.target_port)
                
                if source_port and target_port:
                    item = ConnectionItem(source_port, target_port, conn)
                    self.addItem(item)
                    key = (conn.source_node, conn.source_port, conn.target_node, conn.target_port)
                    self._connection_items[key] = item

    def _on_properties_changed(self, node_id: str, properties: dict) -> None:
        """Handle property changes, including updating python_code nodes in-place."""
        node = self.graph_model.nodes.get(node_id)
        if not node:
            return
        
        # For python_code nodes, parse code and update ports/controls in-place
        if node.definition.type_name == "python_code" and "code" in properties:
            code = properties.get("code", "")
            if code and code.strip():
                # Parse code and update node properties
                self._update_python_code_node(node_id, code)
    
    def _update_python_code_node(self, node_id: str, code: str) -> None:
        """Update a python_code node based on code analysis (in-place transformation)."""
        from ..core.node_sdk.code_parser import update_node_from_code
        
        node = self.graph_model.nodes.get(node_id)
        if not node:
            return
        
        # Parse code and update properties
        changed, new_props = update_node_from_code(node.properties, code)
        
        if changed:
            # Update node properties
            node.properties.update(new_props)
            
            # Refresh the node item to show new ports and controls
            node_item = self._node_items.get(node_id)
            if node_item:
                # Update node name if provided in code
                custom_name = new_props.get("_node_name")
                if custom_name:
                    node_item._update_title(custom_name)
                
                # Refresh ports based on new input/output definitions
                node_item.refresh_ports()
                
                # Refresh inline editors to show new controls
                node_item.refresh_inline_editors()
    
    def _notify_selection(self) -> None:
        items = [item for item in self.selectedItems() if isinstance(item, NodeItem)]
        if not items:
            self.node_selected.emit(None)
            # Hide selection context menu when no selection
            self._hide_selection_context_menu()
            return
        self.node_selected.emit(items[-1].instance.node_id)
        # Don't show menu here - wait for mouse release
    
    def _create_comment_box_for_nodes(self, node_ids: List[str]) -> None:
        """Create a comment box containing the specified nodes."""
        if not node_ids:
            return
        
        # Check if any of these nodes are already in a comment box
        existing_comment_boxes = []
        for comment_box in self._comment_boxes.values():
            for node_id in node_ids:
                if node_id in comment_box.contained_nodes:
                    existing_comment_boxes.append(comment_box.name)
                    break
        
        if existing_comment_boxes:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.warning(
                None,
                "Nodes Already Grouped",
                f"Some selected nodes are already in comment box(es): {', '.join(existing_comment_boxes)}\n\n"
                "Please remove nodes from existing comment boxes first."
            )
            return
        
        # Ask for comment box name
        name, ok = QInputDialog.getText(
            None,
            "Create Comment Box",
            "Enter name for the comment box:",
            text=f"Group ({len(node_ids)} nodes)"
        )
        
        if not ok or not name.strip():
            return  # User cancelled or entered empty name
        
        # Calculate bounding area of selected nodes
        min_x = float('inf')
        min_y = float('inf')
        max_x = float('-inf')
        max_y = float('-inf')
        
        for node_id in node_ids:
            node_item = self._node_items.get(node_id)
            if node_item:
                node_rect = node_item.boundingRect()
                node_pos = node_item.pos()
                scene_rect = node_rect.translated(node_pos)
                
                min_x = min(min_x, scene_rect.left())
                min_y = min(min_y, scene_rect.top())
                max_x = max(max_x, scene_rect.right())
                max_y = max(max_y, scene_rect.bottom())
        
        if min_x == float('inf'):
            return  # No valid nodes found
        
        # Calculate dimensions with padding
        padding = CommentBoxItem.PADDING
        title_height = CommentBoxItem.TITLE_HEIGHT
        
        width = max(200, max_x - min_x + padding * 2)
        height = max(100, max_y - min_y + padding * 2 + title_height)
        
        # Calculate center position
        center_x = (min_x + max_x) / 2
        center_y = (min_y + max_y) / 2
        
        # Generate comment ID
        comment_id = uuid.uuid4().hex
        
        # Get a random color (semi-transparent)
        color = random.choice(CommentBoxItem.COMMENT_COLORS)
        color_hex = color.name()
        
        # Create comment box with calculated dimensions
        comment_box = CommentBoxItem(comment_id, name.strip(), color)
        comment_box.width = width
        comment_box.height = height
        comment_box.setPos(center_x, center_y - title_height / 2)
        comment_box._last_position = QPointF(center_x, center_y - title_height / 2)  # Initialize position tracking
        
        # Add nodes to comment box
        for node_id in node_ids:
            comment_box.add_node(node_id)
        
        # Add to scene
        self.addItem(comment_box)
        self._comment_boxes[comment_id] = comment_box
        
        # Store in graph model
        position = (comment_box.pos().x(), comment_box.pos().y())
        self.graph_model.add_comment_box(comment_id, name.strip(), color_hex, position, node_ids)
        
        # Select the comment box
        self.clearSelection()
        comment_box.setSelected(True)
    
    def _change_comment_name(self, comment_id: str) -> None:
        """Change the name of a comment box."""
        comment_box = self._comment_boxes.get(comment_id)
        if not comment_box:
            return
        
        self._save_state()
        
        # Show input dialog
        new_name, ok = QInputDialog.getText(
            None,
            "Change Comment Name",
            "Enter new name:",
            text=comment_box.name
        )
        
        if ok and new_name.strip():
            comment_box.name = new_name.strip()
            comment_box.update()
            
            # Update graph model
            if comment_id in self.graph_model.comment_boxes:
                self.graph_model.update_comment_box(comment_id, name=new_name.strip())
    
    def _change_comment_color(self, comment_id: str) -> None:
        """Change the color of a comment box."""
        comment_box = self._comment_boxes.get(comment_id)
        if not comment_box:
            return
        
        self._save_state()
        
        # Show color dialog
        current_color = comment_box.color
        # Make it fully opaque for the dialog
        dialog_color = QColor(current_color)
        dialog_color.setAlpha(255)
        
        color = QColorDialog.getColor(dialog_color, None, "Select Comment Box Color")
        if color.isValid():
            # Set alpha for semi-transparency (30 for semi-opaque)
            color.setAlpha(30)
            comment_box.color = color
            comment_box.update()
            
            # Update graph model
            if comment_id in self.graph_model.comment_boxes:
                # Store without alpha for persistence
                color_hex = color.name()
                self.graph_model.update_comment_box(comment_id, color=color_hex)
    
    def _delete_comment_box(self, comment_id: str) -> None:
        """Delete a comment box."""
        comment_box = self._comment_boxes.get(comment_id)
        if not comment_box:
            return
        
        self._save_state()
        
        # Remove from scene
        self.removeItem(comment_box)
        self._comment_boxes.pop(comment_id, None)
        
        # Remove from graph model
        self.graph_model.remove_comment_box(comment_id)
    
    def _constrain_node_in_comment_boxes(self, node_id: str) -> None:
        """DEPRECATED: No longer constrains nodes.
        
        Comment boxes now expand to fit nodes instead of constraining them.
        This method is kept for backward compatibility but does nothing.
        """
        pass  # No longer constrains nodes
    
    def _update_comment_boxes_for_node(self, node_id: str) -> None:
        """Update all comment boxes that contain this node (called during and after movement)."""
        for comment_box in self._comment_boxes.values():
            if node_id in comment_box.contained_nodes:
                # Skip if comment box is currently moving or updating (prevents recursion)
                if comment_box._moving_nodes or comment_box._updating_bounds:
                    continue
                
                # Update bounds to fit all nodes (real-time during movement)
                # Skip position update to prevent recursion - only update size
                comment_box.update_bounds(skip_position_update=True)
                
                # Constrain the node to ensure it stays within bounds
                node_item = self._node_items.get(node_id)
                if node_item:
                    comment_box.constrain_node(node_item)
        
        # Ensure connections are refreshed after updating comment boxes
        # This handles cases where nodes move and connections need to update
        self.refresh_connections()


class NodeGraphView(QGraphicsView):
    node_drop_requested = Signal(str, dict, QPointF)
    right_clicked = Signal(QPointF)  # Emits scene position on right click
    background_clicked = Signal()  # Emitted when clicking on empty background

    def __init__(self, scene: NodeGraphScene) -> None:
        super().__init__(scene)
        # Use SmartViewportUpdate for better performance with dropdowns
        self.setViewportUpdateMode(QGraphicsView.SmartViewportUpdate)
        self.setDragMode(QGraphicsView.RubberBandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        # Modern dark grid background
        self.setBackgroundBrush(QColor(Colors.BACKGROUND_PRIMARY))
        self.setRenderHint(QPainter.Antialiasing, True)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setAcceptDrops(True)
        # Ensure viewport is set up correctly for dropdown popups
        if self.viewport():
            self.viewport().setAttribute(Qt.WA_AcceptTouchEvents, False)
        self._panning = False
        self._last_pan_pos = QPoint()
        self._right_click_drag_start = None
        self._right_click_drag_active = False
        self._right_click_rubber_band = None
        
        # Enable smooth scrolling and ensure scrollbars are always available
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        
        # Center the view on origin (0, 0) initially
        self.centerOn(0, 0)

    def wheelEvent(self, event) -> None:
        # Discrete zoom levels (like Unreal Blueprints)
        zoom_levels = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0]
        
        # Get current scale
        current_scale = self.transform().m11()
        
        # Find current zoom level index
        current_index = 0
        for i, level in enumerate(zoom_levels):
            if abs(current_scale - level) < 0.1:  # Within tolerance
                current_index = i
                break
            elif current_scale < level:
                current_index = i
                break
        else:
            current_index = len(zoom_levels) - 1
        
        # Determine direction
        if event.angleDelta().y() > 0:
            # Zoom in
            new_index = min(current_index + 1, len(zoom_levels) - 1)
        else:
            # Zoom out
            new_index = max(current_index - 1, 0)
        
        # Get target zoom level
        target_zoom = zoom_levels[new_index]
        
        # Calculate scale factor needed
        scale_factor = target_zoom / current_scale
        
        # Apply zoom centered on mouse position
        self.scale(scale_factor, scale_factor)

    # Drag and drop ------------------------------------------------------
    def dragEnterEvent(self, event) -> None:
        if self._accepts_mime(event.mimeData()):
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:
        if self._accepts_mime(event.mimeData()):
            event.acceptProposedAction()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event) -> None:
        if not self._accepts_mime(event.mimeData()):
            super().dropEvent(event)
            return
        scene_pos = self.mapToScene(event.position().toPoint())
        mime = event.mimeData()
        if mime.hasFormat(DATASET_MIME_TYPE):
            dataset_id = bytes(mime.data(DATASET_MIME_TYPE)).decode("utf-8")
            self.node_drop_requested.emit("dataset", {"dataset_id": dataset_id}, scene_pos)
        elif mime.hasFormat(NODE_MIME_TYPE):
            type_name = bytes(mime.data(NODE_MIME_TYPE)).decode("utf-8")
            self.node_drop_requested.emit("node", {"type_name": type_name}, scene_pos)
        elif mime.hasFormat(MODEL_MIME_TYPE):
            model_id = bytes(mime.data(MODEL_MIME_TYPE)).decode("utf-8")
            self.node_drop_requested.emit("model", {"model_id": model_id}, scene_pos)
        event.acceptProposedAction()

    def _accepts_mime(self, mime) -> bool:
        return mime.hasFormat(DATASET_MIME_TYPE) or mime.hasFormat(NODE_MIME_TYPE) or mime.hasFormat(MODEL_MIME_TYPE)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MiddleButton:
            # Middle button for panning
            self._panning = True
            self._last_pan_pos = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        elif event.button() == Qt.LeftButton:
            # Check if clicking on empty background (for clearing execution outlines)
            item = self.itemAt(event.pos())
            # NodeItem is defined earlier in this same file, so we can use isinstance
            # Check if we clicked on something other than a NodeItem (background, connection, etc.)
            if item is None or not isinstance(item, NodeItem):
                # Clicked on empty space - emit signal to clear execution outlines
                self.background_clicked.emit()
        elif event.button() == Qt.RightButton:
            item = self.itemAt(event.pos())
            if item is None:
                # Start right-click drag selection
                self._right_click_drag_start = event.pos()
                self._right_click_drag_active = True
                # Create rubber band rectangle
                scene_pos = self.mapToScene(event.pos())
                self._right_click_rubber_band = QGraphicsRectItem()
                self._right_click_rubber_band.setRect(QRectF(scene_pos, scene_pos))
                self._right_click_rubber_band.setPen(QPen(QColor(100, 150, 255, 200), 2, Qt.DashLine))
                self._right_click_rubber_band.setBrush(QBrush(QColor(100, 150, 255, 50)))
                self.scene().addItem(self._right_click_rubber_band)
                event.accept()
                return
            else:
                # Right-click on item - let the item handle it (it will select itself)
                super().mousePressEvent(event)
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._panning:
            delta = event.pos() - self._last_pan_pos
            self._last_pan_pos = event.pos()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            event.accept()
            return
        elif self._right_click_drag_active and self._right_click_drag_start:
            # Update rubber band rectangle
            scene_start = self.mapToScene(self._right_click_drag_start)
            scene_current = self.mapToScene(event.pos())
            
            if self._right_click_rubber_band:
                rect = QRectF(scene_start, scene_current).normalized()
                self._right_click_rubber_band.setRect(rect)
                
                # Select items within the rectangle
                scene: NodeGraphScene = self.scene()  # type: ignore[assignment]
                if isinstance(scene, NodeGraphScene):
                    # Clear current selection
                    scene.clearSelection()
                    # Select nodes within rectangle
                    for item in scene.items(rect):
                        if isinstance(item, NodeItem):
                            item.setSelected(True)
            
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MiddleButton and self._panning:
            self._panning = False
            self.setCursor(Qt.ArrowCursor)
            event.accept()
            return
        elif event.button() == Qt.LeftButton:
            # Check if we just completed a box selection (multiple nodes selected)
            scene: NodeGraphScene = self.scene()  # type: ignore[assignment]
            if isinstance(scene, NodeGraphScene):
                selected_items = [item for item in scene.selectedItems() if isinstance(item, NodeItem)]
                # Only show context menu if multiple nodes are selected (box selection)
                if len(selected_items) > 1:
                    # Show context menu at global cursor position
                    global_pos = event.globalPos()
                    scene.show_box_selection_menu(global_pos, selected_items)
        elif event.button() == Qt.RightButton:
            if self._right_click_drag_active:
                # End right-click drag selection
                self._right_click_drag_active = False
                
                # Remove rubber band
                if self._right_click_rubber_band:
                    self.scene().removeItem(self._right_click_rubber_band)
                    self._right_click_rubber_band = None
                
                scene: NodeGraphScene = self.scene()  # type: ignore[assignment]
                if isinstance(scene, NodeGraphScene):
                    selected_items = [item for item in scene.selectedItems() if isinstance(item, NodeItem)]
                    
                    # Check if we did a box selection (drag distance)
                    drag_distance = 0
                    if self._right_click_drag_start:
                        drag_distance = (event.pos() - self._right_click_drag_start).manhattanLength()
                    
                    if drag_distance > 5 and len(selected_items) > 0:
                        # Box selection completed - show context menu at cursor
                        global_pos = event.globalPos()
                        scene.show_box_selection_menu(global_pos, selected_items)
                    elif drag_distance <= 5:
                        # Just a click, not a drag
                        item = self.itemAt(event.pos())
                        if isinstance(item, NodeItem) and item.isSelected():
                            # Right-clicked on a selected node - show context menu
                            selected_nodes = [n for n in scene.selectedItems() if isinstance(n, NodeItem)]
                            if selected_nodes:
                                global_pos = event.globalPos()
                                scene.show_box_selection_menu(global_pos, selected_nodes)
                        elif isinstance(item, NodeItem):
                            # Clicking on a non-selected node - let the node handle it
                            super().mouseReleaseEvent(event)
                        elif item is None:
                            # Empty space - show popup palette
                            scene_pos = self.mapToScene(event.pos())
                            self.right_clicked.emit(scene_pos)
                
                self._right_click_drag_start = None
                event.accept()
                return
            else:
                # Right-click without drag - check if clicking on a node
                item = self.itemAt(event.pos())
                if isinstance(item, NodeItem):
                    # Node will handle its own context menu
                    super().mouseReleaseEvent(event)
                    return
                elif item is None:
                    # Empty space - show popup palette
                    scene_pos = self.mapToScene(event.pos())
                    self.right_clicked.emit(scene_pos)
                    event.accept()
                    return
        super().mouseReleaseEvent(event)
