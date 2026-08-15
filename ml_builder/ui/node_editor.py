from __future__ import annotations

import time
import uuid
import random
import math
from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt, Signal, QTimer, QSize, QPropertyAnimation, QEasingCurve
from PySide6.QtGui import QBrush, QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPainterPathStroker, QPen, QIcon, QPixmap, QTransform
from PySide6.QtWidgets import (
    QDialog,
    QGraphicsBlurEffect,
    QGraphicsOpacityEffect,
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
    QTextEdit,
)
from PySide6.QtCore import Qt, Signal

from ..core.nodes import Connection, NodeDefinition, NodeInstance, NodeRegistry, PortDirection, PortSpec, NodeStatus
from ..core.pipeline import GraphModel
from .constants import (
    CATEGORY_COLORS,
    COLUMN_MIME_TYPE,
    DATASET_MIME_TYPE,
    DEFAULT_CATEGORY_COLOR,
    MODEL_MIME_TYPE,
    NODE_MIME_TYPE,
)
from .styles import Colors
from .undo_manager import UndoManager

from .dataset_insights_panel import DatasetInsightsPanel
from .painted_editors import (
    PaintedEditorBase, PaintedDropdown, PaintedSlider, PaintedCheckbox,
    PaintedColumnSelector, PaintedMultiColumnSelector, PaintedTextInput, PaintedDatasetSelector,
    PaintedPortCounter, PaintedColorPicker, PaintedBreakpointToggle, PaintedSpawnSelector,
    PaintedSpectrumPalette,
)
from PySide6.QtWidgets import QInputDialog, QLineEdit, QComboBox, QCheckBox, QSpinBox, QDoubleSpinBox, QLabel, QMessageBox
from PySide6.QtCore import QMimeData
from PySide6.QtGui import QDragEnterEvent, QDragLeaveEvent, QDropEvent
from .widgets import PROPERTY_SCHEMAS, PropertyField, ColorPickerWidget
from .manual_input_dialog import ManualInputDialog
from .data_input_dialog import DataInputDialog
from .training_progress_dialog import DeepLearningModeDialog
from .performance_manager import get_performance_manager
from ..core.config_manager import get_global_config_manager
import json



# ============================================================================
# ICON CACHE
# ============================================================================
_icon_renderer_cache: Dict[str, "QSvgRenderer"] = {}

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
        self._chevron_visible = False
        
        self.clicked.connect(self._show_popup)
        self._update_display()

    def setChevronVisible(self, visible: bool) -> None:  # noqa: N802 - Qt naming convention
        self._chevron_visible = visible
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().paintEvent(event)
        if not self._chevron_visible:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        center_x = self.width() - 13
        center_y = self.height() / 2
        path = QPainterPath()
        path.moveTo(center_x - 4, center_y - 2)
        path.lineTo(center_x, center_y + 2)
        path.lineTo(center_x + 4, center_y - 2)
        painter.setPen(QPen(QColor("#aeb8bd"), 1.4))
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(path)
    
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




# DatasetDropdownButton — REMOVED (replaced by PaintedDatasetSelector)
# ColumnDropdownButton — REMOVED (replaced by PaintedColumnSelector)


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





# SingleColumnSelectorButton — REMOVED (replaced by PaintedColumnSelector)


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
            self.setText("— Select Methods —")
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
                method_checkbox.setChecked(method in self._selected_methods)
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
        # Also finish on focus loss even when text is unchanged.
        _orig_focus_out = self._edit.focusOutEvent
        def _edit_focus_out(event, _orig=_orig_focus_out):
            _orig(event)
            self._finish_editing()
        self._edit.focusOutEvent = _edit_focus_out
        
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
        # Throttle hover updates using performance manager
        pm = get_performance_manager()
        if pm.limits.enable_hover_effects and pm.should_update_hover(f"slider_{id(self)}"):
            self._hover = True
            self.update()
        elif not pm.limits.enable_hover_effects:
            pass  # Skip hover effects entirely in minimal mode
        else:
            self._hover = True  # Update state but don't repaint
        
    def leaveEvent(self, event) -> None:
        """Mouse left widget."""
        self._hover = False
        self.update()  # Always update on leave to ensure correct visual state
        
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
        # Special colors for specific port types
        if port_spec.data_type == "profiler_findings":
            port_color = QColor("#00BCD4")  # Cyan for profiler findings
        elif port_spec.data_type == "feature_group":
            port_color = QColor("#9C27B0")  # Purple for feature groups
        elif port_spec.direction == PortDirection.INPUT:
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
        self._hover_throttle_key = f"port_{id(self)}"
    
    def hoverEnterEvent(self, event) -> None:
        # Throttle hover updates to reduce CPU usage
        pm = get_performance_manager()
        if not pm.limits.enable_hover_effects:
            super().hoverEnterEvent(event)
            return
        if not pm.should_update_hover(self._hover_throttle_key):
            super().hoverEnterEvent(event)
            return
        scene = self.scene()
        if isinstance(scene, NodeGraphScene):
            scene.request_hover_repaint()
        self._is_hovered = True
        self.setBrush(QBrush(self._hover_color))
        self.update()
        super().hoverEnterEvent(event)
    
    def hoverLeaveEvent(self, event) -> None:
        scene = self.scene()
        if isinstance(scene, NodeGraphScene):
            scene.request_hover_repaint()
        self._is_hovered = False
        self.setBrush(QBrush(self._base_color))
        # Dark border for Blender-style
        self.setPen(QPen(QColor("#0a0a0a"), 1.5))
        # Always update on leave to ensure visual state is correct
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
        # Throttle hover updates to reduce CPU usage
        pm = get_performance_manager()
        if not pm.limits.enable_hover_effects:
            super().hoverEnterEvent(event)
            return
        if not pm.should_update_hover(f"conn_{id(self)}"):
            super().hoverEnterEvent(event)
            return
        scene = self.scene()
        if isinstance(scene, NodeGraphScene):
            scene.request_hover_repaint()
        self._is_hovered = True
        self.setPen(QPen(QColor(Colors.CONNECTION_HOVER), 3))
        self.update()
        super().hoverEnterEvent(event)
    
    def hoverLeaveEvent(self, event) -> None:
        scene = self.scene()
        if isinstance(scene, NodeGraphScene):
            scene.request_hover_repaint()
        self._is_hovered = False
        self.setPen(QPen(QColor(Colors.CONNECTION_NORMAL), 2.5))
        # Always update on leave to ensure visual state is correct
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
                scene = self.scene()
                if isinstance(scene, NodeGraphScene):
                    scene.begin_connection_geometry_drag()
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
            scene = self.scene()
            if isinstance(scene, NodeGraphScene):
                scene.end_connection_geometry_drag()
            # Keep focus so Delete key works
            self.setFocus()
            event.accept()
            return
        
        super().mouseReleaseEvent(event)
    
    def contextMenuEvent(self, event) -> None:
        """Handle right-click context menu."""
        scene_pos = event.scenePos()
        clicked_joint = self._get_joint_at(scene_pos)
        
        # If clicked on a joint, remove it (existing behavior)
        if clicked_joint is not None:
            self._remove_joint(clicked_joint)
            event.accept()
            return
            
        # If clicked on path, show menu options
        if self._is_point_on_path(scene_pos):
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
            
            delete_action = menu.addAction("Delete Connection")
            insert_action = menu.addAction("Insert Node...")
            
            action = menu.exec(event.screenPos())
            
            if action == delete_action:
                self._delete_connection()
            elif action == insert_action:
                self._insert_node_at(scene_pos, event.screenPos())
                
            event.accept()
        else:
            super().contextMenuEvent(event)

    def _delete_connection(self) -> None:
        """Delete this connection."""
        scene = self.scene()
        if not scene:
            return
            
        # Remove from graph model
        if self.connection in scene.graph_model.connections:
            scene.graph_model.remove_connection(self.connection)
            
        # Remove from scene dictionary
        key = (self.connection.source_node, self.connection.source_port, 
               self.connection.target_node, self.connection.target_port)
        if key in scene._connection_items:
            del scene._connection_items[key]
            
        # Remove visual item
        scene.removeItem(self)

            
    def _insert_node_at(self, scene_pos: QPointF, screen_pos: QPoint) -> None:
        """Insert a new node at the specified position and reroute connections."""
        scene = self.scene()
        if not scene:
            return
            
        # Show node palette popup
        from .palette_popup import NodePalettePopup
        
        # Create popup
        popup = NodePalettePopup(scene.registry)
        
        # Store connection info before it might be deleted
        orig_source_node = self.connection.source_node
        orig_source_port = self.connection.source_port
        orig_target_node = self.connection.target_node
        orig_target_port = self.connection.target_port
        connection_item = self  # Store reference to self
        
        # Track which node type was selected
        selected_type = [None]  # Use list for mutability in closure
        
        def on_node_selected(type_name: str):
            selected_type[0] = type_name
            popup.accept()  # Properly end exec() loop
        
        popup.node_activated.connect(on_node_selected)
        
        # Position and show the popup
        if hasattr(screen_pos, 'toPoint'):
            popup.move(screen_pos.toPoint())
        else:
            popup.move(screen_pos)
        popup.show()
        popup.focus_search()
        popup.exec()
        
        # After popup closes, check if a node was selected
        if selected_type[0] is None:
            return
        
        type_name = selected_type[0]
        node_def = scene.registry.get(type_name)
        if not node_def:
            return
        
        # Create the new node
        new_node = scene.create_node(node_def, scene_pos)
        if not new_node:
            return
            
        # Get the new node item
        new_node_item = scene._node_items.get(new_node.node_id)
        if not new_node_item:
            return
            
        # --- Rewire connections ---
        
        # 1. Connect original source -> new node input (if available)
        target_input_port = None
        if new_node.definition.inputs:
            target_input_port = new_node.definition.inputs[0].name
            
        if target_input_port:
            new_conn1 = Connection(
                source_node=orig_source_node,
                source_port=orig_source_port,
                target_node=new_node.node_id,
                target_port=target_input_port
            )
            scene.graph_model.add_connection(new_conn1)
            
            # Visuals for connection 1
            source_item = scene._node_items.get(orig_source_node)
            if source_item:
                s_port = source_item.output_ports.get(orig_source_port)
                t_port = new_node_item.input_ports.get(target_input_port)
                if s_port and t_port:
                    item1 = ConnectionItem(s_port, t_port, new_conn1)
                    scene.addItem(item1)
                    key1 = (new_conn1.source_node, new_conn1.source_port, new_conn1.target_node, new_conn1.target_port)
                    scene._connection_items[key1] = item1
        
        # 2. Connect new node output -> original target (if available)
        source_output_port = None
        if new_node.definition.outputs:
            source_output_port = new_node.definition.outputs[0].name
            
        if source_output_port:
            new_conn2 = Connection(
                source_node=new_node.node_id,
                source_port=source_output_port,
                target_node=orig_target_node,
                target_port=orig_target_port
            )
            scene.graph_model.add_connection(new_conn2)
            
            # Visuals for connection 2
            target_item = scene._node_items.get(orig_target_node)
            if target_item:
                s_port = new_node_item.output_ports.get(source_output_port)
                t_port = target_item.input_ports.get(orig_target_port)
                if s_port and t_port:
                    item2 = ConnectionItem(s_port, t_port, new_conn2)
                    scene.addItem(item2)
                    key2 = (new_conn2.source_node, new_conn2.source_port, new_conn2.target_node, new_conn2.target_port)
                    scene._connection_items[key2] = item2
        
        # 3. Delete the original connection
        connection_item._delete_connection()


    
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
        # Ensure ports are still valid (they may have been recreated)
        if not self.source_port or not self.source_port.scene():
            return  # Port is invalid, skip update
        
        start = self.source_port.scenePos()
        end = self.target_port.scenePos() if self.target_port and self.target_port.scene() else getattr(self, "target_pos", start)
        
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
        
        # Record the old stroked area explicitly. QGraphicsPathItem updates its
        # new geometry, but partial viewport updates can otherwise retain
        # antialiased pixels from the previous path in the backing store.
        scene = self.scene()
        old_scene_rect = (
            self.sceneBoundingRect().adjusted(-8, -8, 8, 8)
            if scene is not None
            else QRectF()
        )

        self.prepareGeometryChange()
        self.setPath(path)

        if scene is not None:
            new_scene_rect = self.sceneBoundingRect().adjusted(-8, -8, 8, 8)
            if not old_scene_rect.isEmpty():
                scene.update(old_scene_rect)
            if not new_scene_rect.isEmpty():
                scene.update(new_scene_rect)
    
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
                            for node_id in self.contained_nodes:
                                node_item = scene._node_items.get(node_id)
                                if node_item:
                                    new_node_pos = node_item.pos() + delta
                                    # Temporarily disable itemChange callbacks to prevent recursion
                                    node_item.setFlag(QGraphicsItem.ItemSendsGeometryChanges, False)
                                    node_item.setPos(new_node_pos)
                                    node_item.instance.position = (new_node_pos.x(), new_node_pos.y())
                                    node_item.setFlag(QGraphicsItem.ItemSendsGeometryChanges, True)
                            
                            # Deferred refresh — only for contained nodes
                            for node_id in self.contained_nodes:
                                scene._schedule_connection_refresh(node_id)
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

class PythonExpressionEdit(QTextEdit):
    """Plain-text editor with Python-style indentation for multiline expressions."""

    _INDENT = "    "

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAcceptRichText(False)
        self.setTabChangesFocus(False)
        self.setTabStopDistance(4 * self.fontMetrics().horizontalAdvance(" "))
        self.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Tab:
            self.insertPlainText(self._INDENT)
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            cursor = self.textCursor()
            line = cursor.block().text()
            leading = line[: len(line) - len(line.lstrip(" \t"))]
            extra = self._INDENT if line.rstrip().endswith(("(", "[", "{")) else ""
            super().keyPressEvent(event)
            self.insertPlainText(leading.replace("\t", self._INDENT) + extra)
            return
        super().keyPressEvent(event)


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
    SELECTION_BORDER_WIDTH = 2.5
    # Extra margin so boundingRect includes selection glow and custom highlight (prevents ghost trails when moving)
    PAINT_MARGIN = 10
    EDITOR_SECTION_HEIGHT = 8  # Gap between title and editors
    # Collapse: ML nodes only; double-click header toggles; state saved in _collapsed
    _ML_COLLAPSE_DL_TYPES = frozenset({"neural_network", "dl_architecture", "dl_activation_config"})
    EDITOR_SPACING = 44  # Vertical spacing between editors (label + control + gap)
    
    # Global Style Preference
    CURRENT_STYLE = "modern"  # Default node style
    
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

    # Architecture view (DL) settings
    ARCH_VIEW_PADDING_TOP = 4   # Minimal padding above diagram
    ARCH_VIEW_PADDING_BOTTOM = 8
    ARCH_VIEW_SIDE_PADDING = 8  # Minimal side padding for more diagram space
    ARCH_MAX_LAYERS = 8
    ARCH_MAX_NEURONS_PER_LAYER = 32
    ARCH_MAX_TOTAL_NEURONS = 256
    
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
        self._inline_editors: Dict[str, QGraphicsProxyWidget] = {}  # Store inline property editors (proxy, being phased out)
        self._painted_editors: List[PaintedEditorBase] = []  # Zero-widget painted editors (new, fast)
        self._active_painted_editor: Optional[PaintedEditorBase] = None  # Editor currently handling a drag
        self._node_drag_repaint_active = False
        self._n_components_slider: Optional[BlenderSliderWidget] = None  # Reference to n_components slider for feature_selection
        self._insights_panel_proxy: Optional[QGraphicsProxyWidget] = None  # Insights panel for dataset nodes
        self._insights_panel: Optional[DatasetInsightsPanel] = None
        self._arch_view_proxy: Optional[QGraphicsProxyWidget] = None
        self._arch_view_widget = None
        self._arch_view_expanded = False
        self._arch_view_height = 0
        self._arch_view_collapsed_width: Optional[float] = None
        self._arch_view_collapsed_height: Optional[float] = None
        self.setFlags(
            QGraphicsItem.ItemIsMovable
            | QGraphicsItem.ItemIsSelectable
            | QGraphicsItem.ItemSendsGeometryChanges
        )
        self.setAcceptHoverEvents(True)
        # Disable caching to prevent artifacts when moving (Blender-style fix)
        self.setCacheMode(QGraphicsItem.NoCache)
        

        
        # Calculate size first (estimate), then create editors, then recalculate size (actual), then position ports
        self._update_size()                  # Initial size estimate
        self._create_inline_editors()        # Create inline property editors
        self._update_size_from_editors()     # Recalculate size based on actual editor heights
        self._update_ports()                 # Position ports after editors (ports go below editors)
        self._create_insights_panel()        # Create insights panel for dataset nodes
        # Apply saved collapsed state (ML nodes only; persisted in properties)
        if self._is_ml_node_collapse_allowed() and self.instance.properties.get("_collapsed", "").lower() == "true":
            self._set_collapsed(True)
        self.update_paused_state()
    
    def _get_node_width_for_type(self, type_name: str) -> float:
        """Determine the appropriate node width based on node type."""
        # Large nodes - complex with many properties
        large_nodes = {
            "random_forest", "gradient_boosting", "xgboost", "lightgbm", "catboost",
            "hyperparameter_tuner", "random_search", "cross_validation",
            "ensemble", "feature_selection", "data_balancer", "data_profiler",
            "python_code", "shap_explainer",
            "categorical_encoding", "feature_scaling", "categorical_normalize",
            "drop_columns", "select_columns", "group_by",  # Multi-column selection nodes
            # Visualization nodes - many configurable properties
            "scatter_plot", "feature_distribution", "correlation_heatmap",
            # Dataset nodes - need dropdown for dataset selection
            "dataset", "test_dataset",
            # Neural network - many layer/training parameters
            "neural_network"
        }
        # Small nodes - simple with few or no properties  
        small_nodes = {
            "console", "log", "inspect", "breakpoint", "get_variable", "set_variable",
            "increment_variable", "metrics", "prediction_output", "prediction_results",
            "render_plot",
        }
        
        if type_name in large_nodes:
            return self.LARGE_NODE_WIDTH
        elif type_name in small_nodes:
            return self.SMALL_NODE_WIDTH
        else:
            return self.DEFAULT_NODE_WIDTH

    def _is_ml_node_collapse_allowed(self) -> bool:
        """True if this node is an ML (pipeline) node and collapse is supported (excludes DL nodes)."""
        t = self.instance.definition.type_name
        return t not in self._ML_COLLAPSE_DL_TYPES and not t.startswith("dl_")

    def _set_collapsed(self, collapsed: bool) -> None:
        """Toggle collapsed state: hide/show property editors, keep ports; position and connections preserved."""
        # Close any open text editor proxy before changing state so it doesn't
        # get stranded when the node resizes or hides its editors.
        for ped in self._painted_editors:
            if getattr(ped, '_edit_proxy', None) is not None and getattr(ped, '_editing', False):
                ped._editing = False
                if ped._edit_proxy.scene():
                    ped._edit_proxy.scene().removeItem(ped._edit_proxy)
                ped._edit_proxy = None
                self.update()

        self.instance.properties["_collapsed"] = "true" if collapsed else "false"
        self.prepareGeometryChange()
        if collapsed:
            for proxy in self._inline_editors.values():
                proxy.setVisible(False)
            if self._insights_panel_proxy:
                self._insights_panel_proxy.setVisible(False)
            effective_inputs = self.instance.get_effective_inputs() if hasattr(self.instance, "get_effective_inputs") else self.instance.definition.inputs
            effective_outputs = self.instance.get_effective_outputs()
            max_ports = max(len(effective_inputs), len(effective_outputs))
            self.height = self._calculate_height(max_ports)
            self._update_ports()
        else:
            for proxy in self._inline_editors.values():
                proxy.setVisible(True)
            if self._insights_panel_proxy:
                self._insights_panel_proxy.setVisible(True)
            # _update_size() first to recalculate the full expanded height
            # (critical for nodes with special height logic like categorical_encoding)
            self._update_size()
            self._update_size_from_editors()
            self._update_ports()
        self.update()
        scene = self.scene()
        if isinstance(scene, NodeGraphScene):
            # Refresh connections to follow port positions
            scene.refresh_connections(dirty_node_ids={self.instance.node_id})
            scene.state_changed.emit()

    def _is_point_in_header(self, local_pos: QPointF) -> bool:
        """True if local_pos is inside the node header (title bar used for dragging)."""
        header_height = self.TITLE_HEIGHT + self.PADDING_TOP
        top = -self.height / 2
        return top <= local_pos.y() <= top + header_height and -self.width / 2 <= local_pos.x() <= self.width / 2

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
        
        # Feature Router - special handling with Refresh button (before schema check)
        if self.instance.definition.type_name == "feature_router":
            self._create_feature_router_button()
            return

        if self.instance.definition.type_name == "manual_input":
            self._create_manual_input_button()
            return

        if self.instance.definition.type_name == "data_input":
            self._create_data_input_controls()
            return
        
        if not schema:
            return
        
        # Visualization nodes - show more properties (including histogram bar color, etc.)
        visualization_nodes = {
            "histogram", "scatter_plot", "box_plot", "line_plot",
            "feature_distribution", "correlation_heatmap",
            "roc_curve", "pr_curve", "confusion_matrix", "residual_plot", "prediction_vs_actual",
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
                "adaboost", "knn", "naive_bayes", "neural_network"
            }
            is_ml_model = self.instance.definition.type_name in ml_model_nodes
            is_neural_network = self.instance.definition.type_name == "neural_network"
            
            # For other nodes, skip only non-critical styling/text properties.
            # Color properties are now shown inline using the ModernColorDialog-based picker.
            skip_patterns = [
                "x_label", "y_label", "title", "legend_visible",
                "grid_visible", "show_values", "show_ap", "show_auc",
                "smoothing_", "invert_x", "invert_y", "swap_axes", "colormap",
            ]
            # Neural networks have many parameters (epochs, layers, neurons, etc.), so allow more editors
            if is_neural_network:
                MAX_INLINE_EDITORS = 12
            elif is_ml_model:
                MAX_INLINE_EDITORS = 8  # More for ML models to show save_model
            else:
                MAX_INLINE_EDITORS = 5
        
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
        
        # Special handling for feature_selection/extraction mode toggle
        elif self.instance.definition.type_name == "feature_selection":
            extraction_mode = self.instance.properties.get("extraction_mode", "false") == "true"
            allowed_props = {"extraction_mode"}  # Checkbox always visible
            if extraction_mode:
                # Extraction mode: show extraction methods and n_components (no target needed)
                allowed_props.update({"extraction_method", "n_components"})
                # Show kernel only for kernel_pca
                if self.instance.properties.get("extraction_method", "pca") == "kernel_pca":
                    allowed_props.add("kernel")
            else:
                # Selection mode: show target column (required) and selection methods
                allowed_props.update({"target_column", "method", "k"})
        
        # Special handling for dl_architecture: dynamic layer sliders based on num_hidden_layers
        # Skip if architecture view is expanded (only show diagram)
        elif self.instance.definition.type_name == "dl_architecture":
            if self._arch_view_expanded:
                # When expanded, hide all inline editors - only show the NN diagram
                allowed_props = set()  # Empty set means no editors shown
            else:
                num_hidden = int(self.instance.properties.get("num_hidden_layers", "1") or 1)
                allowed_props = {"num_hidden_layers"}
                # Only show layer sliders up to the selected number of hidden layers
                for i in range(1, num_hidden + 1):
                    allowed_props.add(f"layer{i}_neurons")
        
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
            
            # Track how many painted editors exist before this call
            _painted_before = len(self._painted_editors)

            editor_widget = self._create_property_editor(prop_key, prop_field, editor_width)

            # Check if a painted editor was added (returned None but appended to _painted_editors)
            _painted_added = len(self._painted_editors) > _painted_before

            if _painted_added:
                # A painted editor was created — no proxy needed, but count the height
                new_ed = self._painted_editors[-1]
                current_y += new_ed.TOTAL_HEIGHT + 4  # gap
                editor_count += 1
            elif editor_widget:
                proxy = QGraphicsProxyWidget(self)
                proxy.setWidget(editor_widget)
                proxy.setFlags(
                    QGraphicsItem.ItemIsFocusable |
                    QGraphicsItem.ItemIsSelectable
                )
                proxy.setAcceptHoverEvents(True)
                proxy.setAcceptedMouseButtons(Qt.LeftButton | Qt.RightButton)
                proxy.setPos(editor_x, current_y)
                proxy.setZValue(10)
                self._inline_editors[prop_key] = proxy
                
                # Use actual widget height if available (for dynamic-height editors like per-column encoding)
                widget_height = editor_widget.height() if editor_widget.height() > 0 else editor_widget.sizeHint().height()
                if widget_height > self.EDITOR_SPACING:
                    current_y += widget_height + 4  # Add small gap
                else:
                    current_y += self.EDITOR_SPACING
                editor_count += 1
    
    def _create_feature_router_button(self) -> None:
        """Create the Refresh Ports button for Feature Router nodes."""
        # Clear existing editors first
        self._clear_inline_editors()
        
        # Calculate position
        editor_start_y = -self.height / 2 + self.PADDING_TOP + self.TITLE_HEIGHT + self.EDITOR_SECTION_HEIGHT
        editor_x = -self.width / 2 + self.PADDING_HORIZONTAL
        editor_width = max(200, self.width - 2 * self.PADDING_HORIZONTAL)
        
        # Create Refresh Ports button (icon-only)
        refresh_btn = QPushButton("⟳")
        btn_size = 26
        refresh_btn.setFixedSize(btn_size, btn_size)
        refresh_btn.setToolTip("Refresh ports")
        refresh_btn.setStyleSheet("""
            QPushButton {
                background-color: #6A1B9A;
                border: 1px solid #9C27B0;
                border-radius: 4px;
                padding: 0px;
                color: #ffffff;
                font-size: 12px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #8E24AA;
                border: 1px solid #CE93D8;
            }
            QPushButton:pressed {
                background-color: #4A148C;
            }
        """)
        
        def on_refresh_clicked():
            # Find the pipeline tab and call refresh
            scene = self.scene()
            if scene and hasattr(scene, '_pipeline_tab'):
                tab = scene._pipeline_tab
                success, error_msg = tab.refresh_feature_router_ports(self.instance.node_id)
                if not success:
                    # Use existing status message system
                    tab.status_message.emit(f"Route Columns: {error_msg}", False)
                else:
                    tab.status_message.emit("Route Columns: ports updated successfully", True)
        
        refresh_btn.clicked.connect(on_refresh_clicked)
        
        proxy = QGraphicsProxyWidget(self)
        proxy.setWidget(refresh_btn)
        proxy.setPos(editor_x + (editor_width - btn_size) / 2, editor_start_y)
        proxy.setZValue(10)
        self._inline_editors["_refresh_btn"] = proxy

    def _create_manual_input_button(self) -> None:
        """Show the schema-aware row editor as the node's primary control."""
        self._clear_inline_editors()
        try:
            schema = json.loads(self.instance.properties.get("schema", "[]") or "[]")
            rows = json.loads(self.instance.properties.get("rows", "[]") or "[]")
            if not isinstance(schema, list) or not isinstance(rows, list):
                raise ValueError
        except (json.JSONDecodeError, TypeError, ValueError):
            schema, rows = [], []

        editor_start_y = -self.height / 2 + self.PADDING_TOP + self.TITLE_HEIGHT + self.EDITOR_SECTION_HEIGHT
        editor_x = -self.width / 2 + self.PADDING_HORIZONTAL
        editor_width = max(200, self.width - 2 * self.PADDING_HORIZONTAL)
        row_count = len(rows)
        field_count = len(schema)
        label = f"Edit Rows  ·  {row_count} × {field_count}"
        button = QPushButton(label)
        button.setFixedSize(editor_width, 34)
        button.setToolTip("Define input columns and enter one or more rows for inference")

        def open_editor() -> None:
            try:
                current_schema = json.loads(self.instance.properties.get("schema", "[]") or "[]")
                current_rows = json.loads(self.instance.properties.get("rows", "[]") or "[]")
            except json.JSONDecodeError:
                QMessageBox.warning(None, "Invalid manual input", "The stored schema or rows are not valid JSON.")
                return
            scene = self.scene()
            parent = scene.views()[0] if scene and scene.views() else None
            dialog = ManualInputDialog(current_schema, current_rows, parent)
            if dialog.exec() != QDialog.Accepted:
                return
            if isinstance(scene, NodeGraphScene):
                scene._save_state()
            self.instance.properties["schema"] = json.dumps(dialog.get_schema())
            self.instance.properties["rows"] = json.dumps(dialog.get_rows())
            self._emit_property_changed("rows")
            QTimer.singleShot(0, self.refresh_inline_editors)

        button.clicked.connect(open_editor)
        proxy = QGraphicsProxyWidget(self)
        proxy.setWidget(button)
        proxy.setPos(editor_x, editor_start_y)
        proxy.setZValue(10)
        self._inline_editors["_manual_input_btn"] = proxy

    def _create_data_input_controls(self) -> None:
        """Show a visible JSON/Python selector and the literal editor action."""
        from ..core.data_input import (
            describe_data_value,
            literal_to_dataframe,
            migrate_legacy_table_input,
            parse_data_literal,
        )

        self._clear_inline_editors()
        input_format = migrate_legacy_table_input(self.instance.properties)
        editor_start_y = -self.height / 2 + self.PADDING_TOP + self.TITLE_HEIGHT + self.EDITOR_SECTION_HEIGHT
        editor_x = -self.width / 2 + self.PADDING_HORIZONTAL
        editor_width = max(200, self.width - 2 * self.PADDING_HORIZONTAL)

        container = QWidget()
        container.setFixedSize(editor_width, 88)
        container.setStyleSheet("background: transparent;")
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        format_label = QLabel("Input Format")
        format_label.setFixedHeight(14)
        format_label.setStyleSheet(
            "color: #a0a0a0; font-size: 10px; font-weight: 500; background: transparent;"
        )
        layout.addWidget(format_label)

        format_button = NodeDropdownButton()
        format_button.setAccessibleName("Input Format")
        format_button.setChevronVisible(True)
        format_button.setToolTip("Choose JSON or Python Literal")
        format_button.setFixedHeight(26)
        format_button.addItem("JSON", "json")
        format_button.addItem("Python Literal", "python")
        format_button.setCurrentByData(input_format)
        format_button.setStyleSheet(
            """
            QPushButton {
                background-color: #2a3a4a;
                border: 1px solid #3a4a5a;
                border-radius: 3px;
                padding: 3px 28px 3px 8px;
                color: #e0e0e0;
                font-size: 10px;
                text-align: left;
            }
            QPushButton:hover {
                background-color: #3a4a5a;
                border-color: #4a6fa5;
            }
            QPushButton:pressed { background-color: #223140; }
            """
        )
        layout.addWidget(format_button)

        try:
            value = parse_data_literal(self.instance.properties.get("content", "{}"), input_format)
            frame = literal_to_dataframe(value)
            summary = (
                f"Records · {frame.shape[0]} × {frame.shape[1]}"
                if frame is not None
                else describe_data_value(value)
            )
        except ValueError:
            summary = "Invalid value"

        edit_button = QPushButton(f"Edit Data  ·  {summary}")
        edit_button.setFixedHeight(34)
        edit_button.setToolTip("Enter JSON, safe Python literals, or table rows")
        layout.addWidget(edit_button)

        def save_before_edit() -> None:
            scene = self.scene()
            if isinstance(scene, NodeGraphScene):
                scene._save_state()

        def on_format_changed(new_format: str) -> None:
            import pprint

            save_before_edit()
            old_format = (self.instance.properties.get("format") or "json").lower()
            current_content = self.instance.properties.get("content", "{}")
            try:
                value = parse_data_literal(current_content, old_format)
            except ValueError:
                value = None
            if value is not None:
                self.instance.properties["content"] = (
                    json.dumps(value, indent=2, ensure_ascii=False)
                    if new_format == "json"
                    else pprint.pformat(value, width=100, sort_dicts=False)
                )
            self.instance.properties["format"] = new_format
            self._emit_property_changed("format")
            QTimer.singleShot(0, self.refresh_inline_editors)

        def open_editor() -> None:
            scene = self.scene()
            parent = scene.views()[0] if scene and scene.views() else None
            current_format = (self.instance.properties.get("format") or "json").lower()
            dialog = DataInputDialog(
                current_format,
                self.instance.properties.get("content", "{}"),
                parent,
            )
            if dialog.exec() != QDialog.Accepted:
                return
            save_before_edit()
            self.instance.properties["content"] = dialog.content()
            self._emit_property_changed("content")
            QTimer.singleShot(0, self.refresh_inline_editors)

        format_button.valueChanged.connect(on_format_changed)
        edit_button.clicked.connect(open_editor)

        proxy = QGraphicsProxyWidget(self)
        proxy.setWidget(container)
        proxy.setPos(editor_x, editor_start_y)
        proxy.setZValue(10)
        self._inline_editors["_data_input_controls"] = proxy
    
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
                    property_type="slider",
                    slider_min=param.get("min", 0),
                    slider_max=param.get("max", 100),
                    slider_step=param.get("step", 1),
                    slider_decimals=param.get("decimals", 0),
                )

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
            elif param_type == "feature_select":
                schema[name] = PropertyField(
                    label=param.get("label", name.replace('_', ' ').title()),
                    default=param.get("default", ""),
                    options=None,
                    required=False,
                    property_type="column",
                )
            elif param_type == "multi_feature_select":
                schema[name] = PropertyField(
                    label=param.get("label", name.replace('_', ' ').title()),
                    default=param.get("default", ""),
                    options=None,
                    required=False,
                    property_type="multi_column",
                )
            elif param_type == "text":
                schema[name] = PropertyField(
                    label=param.get("label", name.replace('_', ' ').title()),
                    default=param.get("default", ""),
                    options=None,
                    required=False,
                    property_type="text",
                )
            elif param_type == "color_picker":
                schema[name] = PropertyField(
                    label=param.get("label", name.replace('_', ' ').title()),
                    default=param.get("default", "#3498db"),
                    options=None,
                    required=False,
                    property_type="color_picker",
                )
            elif param_type == "palette_picker":
                schema[name] = PropertyField(
                    label=param.get("label", name.replace('_', ' ').title()),
                    default=param.get("default", ""),
                    options=None,
                    required=False,
                    property_type="palette_picker",
                )
            elif param_type == "spinbox":
                schema[name] = PropertyField(
                    label=param.get("label", name.replace('_', ' ').title()),
                    default=str(param.get("default", 10)),
                    options=None,
                    required=False,
                    property_type="slider",
                    slider_min=param.get("min", 0),
                    slider_max=param.get("max", 100),
                    slider_step=param.get("step", 1),
                    slider_decimals=0,
                )

        return schema
    
    def _clear_inline_editors(self) -> None:
        """Remove all inline property editors."""
        for proxy in self._inline_editors.values():
            if proxy.scene():
                proxy.scene().removeItem(proxy)
        self._inline_editors.clear()
        # Clear slider reference when editors are cleared
        self._n_components_slider = None
        # Clear painted editors
        self._painted_editors.clear()
        self._active_painted_editor = None
    
    def _clear_insights_panel(self) -> None:
        """Remove insights panel."""
        if self._insights_panel_proxy:
            if self._insights_panel_proxy.scene():
                self._insights_panel_proxy.scene().removeItem(self._insights_panel_proxy)
            self._insights_panel_proxy = None
        self._insights_panel = None
    
    def _reposition_inline_editors(self) -> None:
        """Reposition proxy editors based on current node height.
        
        Proxy editors are positioned below painted editors (which are drawn
        at computed offsets during paint() and don't need explicit positioning).
        """
        if not self._inline_editors:
            return
        
        # Calculate starting Y position: below title + painted editors
        editor_start_y = -self.height / 2 + self.PADDING_TOP + self.TITLE_HEIGHT + self.EDITOR_SECTION_HEIGHT
        editor_start_y += self._total_painted_editor_height()  # skip past painted editors
        editor_x = -self.width / 2 + self.PADDING_HORIZONTAL
        
        current_y = editor_start_y
        for prop_key, proxy in self._inline_editors.items():
            proxy.setPos(editor_x, current_y)
            widget = proxy.widget()
            if widget:
                widget_height = widget.height() if widget.height() > 0 else self.EDITOR_SPACING
                current_y += max(widget_height, self.EDITOR_SPACING)
            else:
                current_y += self.EDITOR_SPACING
    
    def refresh_inline_editors(self) -> None:
        """Refresh inline editors (e.g., when properties change)."""
        self._update_size()  # Update size first to accommodate new editors
        self._create_inline_editors()
        self._update_size_from_editors()  # Recalculate based on actual editor heights
        self._update_ports()  # Reposition ports below editors (this will refresh connections)
        # Update n_components slider max if it exists (for feature_selection nodes)
        if self.instance.definition.type_name == "feature_selection":
            self._update_n_components_slider_max()
        if self.instance.definition.type_name == "dl_architecture" and self._arch_view_expanded:
            layers = self._get_architecture_layers()
            self._ensure_arch_view_widget(layers)
            self._update_arch_view_position()
        # Re-apply collapsed state if ML node was collapsed (e.g. after property-driven refresh)
        if self._is_ml_node_collapse_allowed() and self.instance.properties.get("_collapsed", "").lower() == "true":
            self._set_collapsed(True)
        self.prepareGeometryChange()
        self.update()
    
    def _create_property_editor(self, prop_key: str, prop_field: PropertyField, width: int) -> Optional[QWidget]:
        """Create an inline property editor widget."""
        current_value = self.instance.properties.get(prop_key, prop_field.default)
        
        node_type = self.instance.definition.type_name
        
        # Multi-column selector for Group By → PaintedMultiColumnSelector with JSON format
        if prop_key == "group_by_columns" and node_type == "group_by":
            self._painted_editors.append(PaintedMultiColumnSelector(
                prop_key, prop_field.label, default=current_value,
                column_source=self._get_available_columns,
                use_json_format=True,
                on_value_changed=self._on_painted_editor_changed,
            ))
            return None
        
        # Spawn Use: spawn_channel → PaintedSpawnSelector (lazy, always fresh)
        if prop_key == "spawn_channel" and node_type == "spawn_use":
            def _get_spawn_sources() -> list:
                """Return [(channel_id, display_label), ...] for all Spawn nodes."""
                scene = self.scene()
                if not scene or not hasattr(scene, "graph_model") or not scene.graph_model:
                    return []
                result = []
                for nid, inst in scene.graph_model.nodes.items():
                    if inst.definition.type_name == "spawn" and nid != self.instance.node_id:
                        ch = nid[:6]
                        result.append((ch, f"Spawn #{ch}"))
                result.sort(key=lambda x: x[0])
                return result

            self._painted_editors.append(PaintedSpawnSelector(
                prop_key, "Source Spawn",
                default=current_value,
                spawn_source=_get_spawn_sources,
                on_value_changed=self._on_painted_editor_changed,
            ))
            return None
        
        # Spawn Use: exec_order → PaintedPortCounter (min=2, max=99)
        if prop_key == "exec_order" and node_type == "spawn_use":
            try:
                val = int(current_value)
            except ValueError:
                val = 2
            self._painted_editors.append(PaintedPortCounter(
                prop_key, prop_field.label,
                value=val, min_val=2, max_val=99,
                on_value_changed=self._on_painted_editor_changed,
            ))
            return None
        
        # Skip JSON array properties - these need special handling (too complex for inline)
        if "json array" in prop_field.label.lower():
            # For now, skip these - they would need a more complex UI
            # TODO: Add support for multi-column inline editors
            return None
        
        # Multi-column selector for encoding, scaling, normalization, and column selection nodes
        # For python_code nodes, route all SDK-defined parameter types properly
        if node_type == "python_code":
            if prop_key == "code":
                return None
            # Multi-column selector (FeatureSelect with multi=True)
            if prop_field.property_type == "multi_column":
                self._painted_editors.append(PaintedMultiColumnSelector(
                    prop_key, prop_field.label, default=current_value,
                    column_source=self._get_available_columns,
                    on_value_changed=self._on_painted_editor_changed,
                ))
                return None
            # Single-column selector (FeatureSelect)
            if prop_field.property_type == "column":
                self._painted_editors.append(PaintedColumnSelector(
                    prop_key, prop_field.label, default=current_value,
                    column_source=self._get_available_columns,
                    on_value_changed=self._on_painted_editor_changed,
                ))
                return None
            # Color picker (ColorPicker — modern HSV dialog)
            if prop_field.property_type == "color_picker":
                self._painted_editors.append(PaintedColorPicker(
                    prop_key, prop_field.label,
                    default=current_value or prop_field.default or "#3498db",
                    on_value_changed=self._on_painted_editor_changed,
                ))
                return None
            # Palette picker (PalettePicker — spectrum hue-range dialog)
            if prop_field.property_type == "palette_picker":
                self._painted_editors.append(PaintedSpectrumPalette(
                    prop_key, prop_field.label,
                    default=current_value or prop_field.default or "",
                    on_value_changed=self._on_painted_editor_changed,
                ))
                return None
            # Boolean checkbox (Toggle)
            if prop_field.options and set(prop_field.options) == {"true", "false"}:
                checked = (current_value or prop_field.default).lower() in ("true", "1", "yes")
                self._painted_editors.append(PaintedCheckbox(
                    prop_key, prop_field.label, checked,
                    on_value_changed=self._on_painted_editor_changed,
                ))
                return None
            # Regular dropdown (Dropdown)
            if prop_field.options:
                self._painted_editors.append(PaintedDropdown(
                    prop_key, prop_field.label, prop_field.options,
                    default=current_value or prop_field.default,
                    on_value_changed=self._on_painted_editor_changed,
                ))
                return None
            # Slider / SpinBox (property_type="slider")
            slider = self._build_painted_slider(prop_key, prop_field, current_value)
            if slider:
                self._painted_editors.append(slider)
                return None
            # Text input (TextInput) and any remaining types
            self._painted_editors.append(PaintedTextInput(
                prop_key, prop_field.label,
                default=current_value or prop_field.default,
                on_value_changed=self._on_painted_editor_changed,
            ))
            return None
        
        if prop_key == "columns" and node_type in ("categorical_encoding", "rename_columns", "feature_scaling", "categorical_normalize", "drop_columns", "select_columns", "outlier_treatment", "distribution_transform", "statistics", "correlation_analysis", "distribution_analysis", "derived_expression"):
            # For categorical_encoding, use the special per-column encoding selector (keep as proxy — complex widget)
            if node_type == "categorical_encoding":
                return self._create_per_column_encoding_selector(prop_key, prop_field, current_value, width)
            # Scale Columns supports a distinct scaler for every selected column.
            if node_type == "feature_scaling":
                return self._create_per_column_scaling_selector(prop_key, prop_field, current_value, width)
            # For rename_columns, use the special per-column renaming selector
            if node_type == "rename_columns":
                return self._create_per_column_rename_selector(prop_key, prop_field, current_value, width)
            # Multi-column selector → PaintedMultiColumnSelector
            self._painted_editors.append(PaintedMultiColumnSelector(
                prop_key, prop_field.label, default=current_value,
                column_source=self._get_available_columns,
                on_value_changed=self._on_painted_editor_changed,
            ))
            return None
        
        # Single-column selector for Target Column → PaintedColumnSelector
        if prop_key == "target_column":
            self._painted_editors.append(PaintedColumnSelector(
                prop_key, prop_field.label, default=current_value,
                column_source=self._get_available_columns,
                on_value_changed=self._on_painted_editor_changed,
            ))
            return None

        # Multi-column selector for DL Activation Config target columns
        if prop_key == "target_columns" and node_type == "dl_activation_config":
            self._painted_editors.append(PaintedMultiColumnSelector(
                prop_key, prop_field.label, default=current_value,
                column_source=self._get_available_columns,
                use_json_format=True,
                on_value_changed=self._on_painted_editor_changed,
            ))
            return None
        
        # For categorical_encoding: hide all other properties - only show per-column selector
        if node_type == "categorical_encoding":
            if prop_key == "column_encodings":
                return None
            if prop_key in ("encoding_method", "handle_unknown", "hash_features"):
                return None

        # The mapping is edited through the column/scaler rows, never as raw JSON.
        if node_type == "feature_scaling" and prop_key == "column_scalers":
            return None
        
        # For rename_columns: hide all other properties - only show per-column selector
        if node_type == "rename_columns":
            if prop_key == "rename_mapping":
                return None
        
        # Statistics methods multi-selector — keep as proxy (complex popup with checkboxes)
        if prop_key == "statistics_methods" and node_type == "statistics":
            return self._create_statistics_methods_selector(prop_key, prop_field, current_value, width)
        
        # Dataset selector → PaintedDatasetSelector
        if prop_key == "dataset_id" and node_type in ("dataset", "test_dataset"):
            self._painted_editors.append(PaintedDatasetSelector(
                prop_key, prop_field.label, default=current_value,
                dataset_source=self._get_dataset_list_for_painted_editor,
                on_value_changed=self._on_painted_dataset_changed,
            ))
            return None
        
        # Spectrum Palette for visualization nodes that support multi-color palettes
        if node_type in ("box_plot", "histogram", "scatter_plot", "line_plot") and prop_key == "color_palette":
            self._painted_editors.append(PaintedSpectrumPalette(
                prop_key, prop_field.label, default=current_value or "",
                on_value_changed=self._on_painted_editor_changed,
            ))
            return None

        # Color properties → PaintedColorPicker (swatch + dialog)
        if "color" in prop_key.lower() and prop_key != "color_by" and prop_key != "color_palette":
            self._painted_editors.append(PaintedColorPicker(
                prop_key, prop_field.label, default=current_value or prop_field.default or "#007acc",
                on_value_changed=self._on_painted_editor_changed,
            ))
            return None
        
        # Derived Expression — keep as proxy (multi-line QTextEdit with syntax highlighting)
        if node_type == "derived_expression" and prop_key == "expression":
            return self._create_derived_expression_editor(prop_key, prop_field, current_value, width)

        # Visualization & generic column properties → PaintedColumnSelector
        _viz_single_column_types = ("histogram", "scatter_plot", "box_plot", "line_plot")
        _viz_single_column_props = ("column", "x_column", "y_column", "group_by", "series_by")
        if node_type in _viz_single_column_types and prop_key in _viz_single_column_props:
            self._painted_editors.append(PaintedColumnSelector(
                prop_key, prop_field.label, default=current_value,
                column_source=self._get_available_columns,
                on_value_changed=self._on_painted_editor_changed,
            ))
            return None

        # Column dropdown (generic column properties) → PaintedColumnSelector
        if not (node_type == "create_column" and prop_key == "column_name"):
            if any(col_key in prop_key.lower() for col_key in ["column", "feature", "group_by", "series_by", "x_column", "y_column", "color_by"]):
                if "json array" not in prop_field.label.lower():
                    self._painted_editors.append(PaintedColumnSelector(
                        prop_key, prop_field.label, default=current_value,
                        column_source=self._get_available_columns,
                        on_value_changed=self._on_painted_editor_changed,
                    ))
                    return None
        
        # Options/choices — route to painted editors (zero-proxy) where possible
        if prop_field.options:
            # Breakpoint active toggle → PaintedBreakpointToggle (red glow circle)
            if prop_key == "active" and node_type == "breakpoint":
                is_active = (current_value or prop_field.default).lower() == "true"
                self._painted_editors.append(PaintedBreakpointToggle(
                    prop_key, prop_field.label, active=is_active,
                    on_value_changed=self._on_painted_editor_changed,
                ))
                return None
            # Boolean checkbox → PaintedCheckbox (toggle switch)
            if len(prop_field.options) == 2 and set(prop_field.options) == {"true", "false"}:
                checked = current_value.lower() in ("true", "1", "yes")
                self._painted_editors.append(PaintedCheckbox(
                    prop_key, prop_field.label, checked,
                    on_value_changed=self._on_painted_editor_changed,
                ))
                return None  # skip proxy creation
            # Regular dropdown → PaintedDropdown
            self._painted_editors.append(PaintedDropdown(
                prop_key, prop_field.label, prop_field.options,
                default=current_value or prop_field.default,
                on_value_changed=self._on_painted_editor_changed,
            ))
            return None  # skip proxy creation
        
        # Dataset row_limit → PaintedSlider with dataset-aware max
        if prop_key == "row_limit" and node_type == "dataset":
            row_slider = self._build_painted_row_limit_slider(prop_key, current_value)
            if row_slider:
                self._painted_editors.append(row_slider)
                return None
            # Fallback to proxy if build fails
            return self._create_row_limit_slider(prop_key, prop_field, current_value, width)
        
        # Numeric / slider properties → PaintedSlider
        _is_numeric_prop = (
            prop_field.property_type == "slider"
            or any(key in prop_key.lower() for key in [
                "size", "width", "alpha", "bins", "window", "sigma", "degree",
                "ratio", "rate", "tolerance", "state", "iter", "percentile",
                "multiplier", "threshold", "limit", "n_", "max_", "min_",
                "num_", "epoch", "batch", "neurons", "layers", "dropout",
            ])
        )
        if _is_numeric_prop:
            # Port counter → PaintedPortCounter (up/down arrows)
            if prop_key == "num_ports" and node_type == "breakpoint":
                try:
                    num_val = int(current_value) if current_value else 1
                except ValueError:
                    num_val = 1
                self._painted_editors.append(PaintedPortCounter(
                    prop_key, "Ports", value=num_val,
                    on_value_changed=self._on_painted_editor_changed,
                ))
                return None
            # Build PaintedSlider with the same range-detection logic as _create_numeric_editor
            slider = self._build_painted_slider(prop_key, prop_field, current_value)
            if slider:
                self._painted_editors.append(slider)
                return None  # skip proxy creation
            # Fallback to proxy if we couldn't build a painted slider
            return self._create_numeric_editor(prop_key, prop_field, current_value, width)
        
        # Default: text input → PaintedTextInput
        self._painted_editors.append(PaintedTextInput(
            prop_key, prop_field.label, default=current_value or prop_field.default,
            on_value_changed=self._on_painted_editor_changed,
        ))
        return None
    
    # REMOVED: _create_dataset_dropdown — replaced by painted editor
    
    # REMOVED: _create_column_dropdown — replaced by painted editor
    
    # REMOVED: _create_multi_column_selector — replaced by painted editor
    

    # REMOVED: _create_single_column_selector — replaced by painted editor

    def _create_per_column_encoding_selector(self, prop_key: str, prop_field: PropertyField, current_value: str, width: int) -> QWidget:
        """Create a per-column encoding selector for categorical_encoding node.
        
        Displays:
        1. A multi-column selector button to pick columns
        2. For each selected column, a row with column name and encoding dropdown
        """
        import json
        
        # Create main container with dynamic height
        container = QWidget()
        container.setStyleSheet("background: transparent;")
        container.setMinimumWidth(width)
        
        main_layout = QVBoxLayout(container)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(4)
        
        # Label on top
        label = QLabel("Columns & Encodings")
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
        main_layout.addWidget(label)
        
        # Column selector button (using existing MultiColumnSelectorButton)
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
        if current_value:
            selector.setSelectedColumns(current_value)
        main_layout.addWidget(selector)
        
        # Container for column-encoding rows
        rows_widget = QWidget()
        rows_widget.setStyleSheet("background: transparent;")
        rows_layout = QVBoxLayout(rows_widget)
        rows_layout.setContentsMargins(0, 8, 0, 0)
        rows_layout.setSpacing(8)
        main_layout.addWidget(rows_widget)
        
        # Store references
        container._rows_widget = rows_widget
        container._rows_layout = rows_layout
        container._row_widgets = []
        
        encoding_options = ["one_hot", "ordinal", "nominal", "binary", "frequency", "hashing", "target"]
        default_encoding = self.instance.properties.get("encoding_method", "one_hot")
        node_item = self  # Capture reference for closures
        
        def get_column_encodings() -> dict:
            """Parse column_encodings from instance properties."""
            encodings_str = node_item.instance.properties.get("column_encodings", "{}")
            try:
                return json.loads(encodings_str)
            except json.JSONDecodeError:
                return {}
        
        def save_column_encodings(encodings: dict):
            """Save column_encodings to instance properties."""
            node_item.instance.properties["column_encodings"] = json.dumps(encodings)
            node_item._emit_property_changed("column_encodings")
        
        def create_encoding_dropdown(col_name: str, current_enc: str) -> QPushButton:
            """Create an encoding dropdown button using NodeDropdownButton pattern."""
            btn = NodeDropdownButton()
            btn.setFixedHeight(20)
            btn.setFixedWidth(width // 2 - 4)
            btn.setStyleSheet("""
                QPushButton {
                    background-color: #2a3a4a;
                    border: 1px solid #3a4a5a;
                    border-radius: 2px;
                    padding: 2px 6px;
                    color: #e0e0e0;
                    font-size: 10px;
                    text-align: left;
                }
                QPushButton:hover {
                    background-color: #3a4a5a;
                    border: 1px solid #4a6fa5;
                }
            """)
            
            # Add encoding options
            for enc in encoding_options:
                btn.addItem(enc, enc)
            btn.setCurrentByData(current_enc)
            
            def on_encoding_changed(new_enc: str):
                encodings = get_column_encodings()
                encodings[col_name] = new_enc
                save_column_encodings(encodings)
            
            btn.valueChanged.connect(on_encoding_changed)
            return btn
        
        def create_column_row(col_name: str, encoding: str) -> QWidget:
            """Create a row with column name label and encoding dropdown."""
            row = QWidget()
            row.setFixedHeight(28)
            row.setStyleSheet("background: transparent;")
            
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(4)
            
            # Column name label (truncated if too long)
            display_name = col_name if len(col_name) <= 12 else col_name[:10] + "..."
            col_label = QLabel(display_name)
            col_label.setFixedWidth(width // 2 - 4)
            col_label.setFixedHeight(20)
            col_label.setStyleSheet("""
                QLabel {
                    color: #c0c0c0;
                    font-size: 10px;
                    background: #1e1e1e;
                    border: 1px solid #2a2a2a;
                    border-radius: 2px;
                    padding: 2px 4px;
                }
            """)
            col_label.setToolTip(col_name)
            row_layout.addWidget(col_label)
            
            # Encoding dropdown
            encoding_dropdown = create_encoding_dropdown(col_name, encoding)
            row_layout.addWidget(encoding_dropdown)
            
            return row
        
        def rebuild_rows():
            """Rebuild all column-encoding rows based on current selection."""
            # Clear existing rows
            for row_widget in container._row_widgets:
                rows_layout.removeWidget(row_widget)
                row_widget.deleteLater()
            container._row_widgets.clear()
            
            # Get selected columns
            columns_str = node_item.instance.properties.get(prop_key, "")
            if not columns_str:
                # No columns selected - set minimum height
                container.setFixedHeight(42)
                node_item.prepareGeometryChange()
                node_item._update_size()
                node_item._reposition_inline_editors()  # Reposition editors after size change
                node_item._update_ports()  # Reposition ports after size change (this will refresh connections)
                node_item.update()
                return
            
            # Parse columns (JSON array or comma-separated)
            columns = []
            if columns_str.startswith("["):
                try:
                    columns = json.loads(columns_str)
                except json.JSONDecodeError:
                    pass
            if not columns:
                columns = [c.strip() for c in columns_str.split(",") if c.strip()]
            
            if not columns:
                container.setFixedHeight(42)
                node_item.prepareGeometryChange()
                node_item._update_size()
                node_item._reposition_inline_editors()  # Reposition editors after size change
                node_item._update_ports()  # Reposition ports after size change (this will refresh connections)
                node_item.update()
                return
            
            # Get existing encodings
            encodings = get_column_encodings()
            updated = False
            
            # Create rows for each column
            for col in columns:
                enc = encodings.get(col, default_encoding)
                if col not in encodings:
                    encodings[col] = enc
                    updated = True
                row = create_column_row(col, enc)
                rows_layout.addWidget(row)
                container._row_widgets.append(row)
            
            # Save updated encodings if any were defaulted
            if updated:
                save_column_encodings(encodings)
            
            # Calculate new height: 50 (label + selector + padding) + 36 per row (28 height + 8 spacing)
            row_count = len(columns)
            new_height = 50 + (row_count * 36)
            container.setFixedHeight(new_height)
            
            # Trigger node resize and reposition everything
            node_item.prepareGeometryChange()
            node_item._update_size()
            node_item._reposition_inline_editors()  # Reposition editors after size change
            node_item._update_ports()  # Reposition ports after size change
            node_item.update()
        
        # Handle column selection change
        def on_columns_changed(columns_str: str):
            node_item.instance.properties[prop_key] = columns_str
            node_item._emit_property_changed(prop_key)
            # Rebuild rows after a short delay to allow UI to settle
            QTimer.singleShot(10, rebuild_rows)
        
        selector.columnsChanged.connect(on_columns_changed)
        
        # Initial build
        rebuild_rows()
        
        return container

    def _create_per_column_scaling_selector(self, prop_key: str, prop_field: PropertyField, current_value: str, width: int) -> QWidget:
        """Create column rows that allow a different scaling method per column."""
        import json

        container = QWidget()
        container.setStyleSheet("background: transparent;")
        container.setMinimumWidth(width)

        main_layout = QVBoxLayout(container)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(4)

        label = QLabel("Columns & Scaling")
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
        main_layout.addWidget(label)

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
        if current_value:
            selector.setSelectedColumns(current_value)
        main_layout.addWidget(selector)

        rows_widget = QWidget()
        rows_widget.setStyleSheet("background: transparent;")
        rows_layout = QVBoxLayout(rows_widget)
        rows_layout.setContentsMargins(0, 8, 0, 0)
        rows_layout.setSpacing(8)
        main_layout.addWidget(rows_widget)

        container._row_widgets = []
        scaling_options = ["standard", "minmax", "robust", "maxabs"]
        default_scaling = self.instance.properties.get("scaling_method", "standard")
        node_item = self

        def get_column_scalers() -> dict:
            raw = node_item.instance.properties.get("column_scalers", "{}")
            try:
                parsed = json.loads(raw)
                return parsed if isinstance(parsed, dict) else {}
            except (json.JSONDecodeError, TypeError):
                return {}

        def save_column_scalers(scalers: dict) -> None:
            node_item.instance.properties["column_scalers"] = json.dumps(scalers)
            node_item._emit_property_changed("column_scalers")

        def create_scaling_dropdown(col_name: str, current_method: str) -> QPushButton:
            button = NodeDropdownButton()
            button.setFixedHeight(20)
            button.setFixedWidth(width // 2 - 4)
            button.setStyleSheet("""
                QPushButton {
                    background-color: #2a3a4a;
                    border: 1px solid #3a4a5a;
                    border-radius: 2px;
                    padding: 2px 6px;
                    color: #e0e0e0;
                    font-size: 10px;
                    text-align: left;
                }
                QPushButton:hover {
                    background-color: #3a4a5a;
                    border: 1px solid #4a6fa5;
                }
            """)
            for method in scaling_options:
                button.addItem(method, method)
            button.setCurrentByData(current_method)

            def on_scaling_changed(new_method: str) -> None:
                scalers = get_column_scalers()
                scalers[col_name] = new_method
                save_column_scalers(scalers)

            button.valueChanged.connect(on_scaling_changed)
            return button

        def create_column_row(col_name: str, method: str) -> QWidget:
            row = QWidget()
            row.setFixedHeight(28)
            row.setStyleSheet("background: transparent;")
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(4)

            display_name = col_name if len(col_name) <= 12 else col_name[:10] + "..."
            col_label = QLabel(display_name)
            col_label.setFixedWidth(width // 2 - 4)
            col_label.setFixedHeight(20)
            col_label.setStyleSheet("""
                QLabel {
                    color: #c0c0c0;
                    font-size: 10px;
                    background: #1e1e1e;
                    border: 1px solid #2a2a2a;
                    border-radius: 2px;
                    padding: 2px 4px;
                }
            """)
            col_label.setToolTip(col_name)
            row_layout.addWidget(col_label)
            row_layout.addWidget(create_scaling_dropdown(col_name, method))
            return row

        def rebuild_rows() -> None:
            for row_widget in container._row_widgets:
                rows_layout.removeWidget(row_widget)
                row_widget.deleteLater()
            container._row_widgets.clear()

            columns_str = node_item.instance.properties.get(prop_key, "")
            columns = [c.strip() for c in columns_str.split(",") if c.strip()]
            if not columns:
                container.setFixedHeight(42)
                node_item.prepareGeometryChange()
                node_item._update_size()
                node_item._reposition_inline_editors()
                node_item._update_ports()
                node_item.update()
                return

            scalers = get_column_scalers()
            selected_scalers = {
                col: scalers.get(col, default_scaling)
                for col in columns
            }
            if selected_scalers != scalers:
                save_column_scalers(selected_scalers)

            for col in columns:
                row = create_column_row(col, selected_scalers[col])
                rows_layout.addWidget(row)
                container._row_widgets.append(row)

            container.setFixedHeight(50 + (len(columns) * 36))
            node_item.prepareGeometryChange()
            node_item._update_size()
            node_item._reposition_inline_editors()
            node_item._update_ports()
            node_item.update()

        def on_columns_changed(columns_str: str) -> None:
            node_item.instance.properties[prop_key] = columns_str
            node_item.instance.properties["columns_user_override"] = "true"
            node_item.instance.properties.pop("columns_auto_applied", None)
            node_item._emit_property_changed(prop_key)
            QTimer.singleShot(10, rebuild_rows)

        selector.columnsChanged.connect(on_columns_changed)
        rebuild_rows()
        return container

    def _create_per_column_rename_selector(self, prop_key: str, prop_field: PropertyField, current_value: str, width: int) -> QWidget:
        """Create a per-column rename selector for rename_columns node."""
        import json
        
        container = QWidget()
        container.setStyleSheet("background: transparent;")
        container.setMinimumWidth(width)
        
        main_layout = QVBoxLayout(container)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(4)
        
        label = QLabel("Columns & Renaming")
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
        main_layout.addWidget(label)
        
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
        if current_value:
            selector.setSelectedColumns(current_value)
        main_layout.addWidget(selector)
        
        rows_widget = QWidget()
        rows_widget.setStyleSheet("background: transparent;")
        rows_layout = QVBoxLayout(rows_widget)
        rows_layout.setContentsMargins(0, 8, 0, 0)
        rows_layout.setSpacing(8)
        main_layout.addWidget(rows_widget)
        
        container._rows_widget = rows_widget
        container._rows_layout = rows_layout
        container._row_widgets = []
        
        node_item = self
        
        def get_rename_mapping() -> dict:
            mapping_str = node_item.instance.properties.get("rename_mapping", "{}")
            try:
                return json.loads(mapping_str)
            except json.JSONDecodeError:
                return {}
        
        def save_rename_mapping(mapping: dict):
            node_item.instance.properties["rename_mapping"] = json.dumps(mapping)
            node_item._emit_property_changed("rename_mapping")
        
        def create_rename_input(col_name: str, current_name: str) -> QLineEdit:
            inp = QLineEdit()
            inp.setFixedHeight(20)
            inp.setFixedWidth(width // 2 - 4)
            inp.setStyleSheet("""
                QLineEdit {
                    background-color: #2a3a4a;
                    border: 1px solid #3a4a5a;
                    border-radius: 2px;
                    padding: 2px 6px;
                    color: #e0e0e0;
                    font-size: 10px;
                }
                QLineEdit:focus {
                    background-color: #3a4a5a;
                    border: 1px solid #4a6fa5;
                }
            """)
            inp.setText(current_name)
            
            def on_text_changed(text: str):
                mapping = get_rename_mapping()
                mapping[col_name] = text
                save_rename_mapping(mapping)
            
            inp.textChanged.connect(on_text_changed)
            return inp
        
        def create_column_row(col_name: str, current_name: str) -> QWidget:
            row = QWidget()
            row.setFixedHeight(28)
            row.setStyleSheet("background: transparent;")
            
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(4)
            
            display_name = col_name if len(col_name) <= 12 else col_name[:10] + "..."
            col_label = QLabel(display_name)
            col_label.setFixedWidth(width // 2 - 4)
            col_label.setFixedHeight(20)
            col_label.setStyleSheet("""
                QLabel {
                    color: #c0c0c0;
                    font-size: 10px;
                    background: #1e1e1e;
                    border: 1px solid #2a2a2a;
                    border-radius: 2px;
                    padding: 2px 4px;
                }
            """)
            col_label.setToolTip(col_name)
            row_layout.addWidget(col_label)
            
            rename_input = create_rename_input(col_name, current_name)
            row_layout.addWidget(rename_input)
            
            return row
        
        def rebuild_rows():
            for row_widget in container._row_widgets:
                rows_layout.removeWidget(row_widget)
                row_widget.deleteLater()
            container._row_widgets.clear()
            
            columns_str = node_item.instance.properties.get(prop_key, "")
            if not columns_str:
                container.setFixedHeight(42)
                node_item.prepareGeometryChange()
                node_item._update_size()
                node_item._reposition_inline_editors()
                node_item._update_ports()
                node_item.update()
                return
            
            columns = []
            if columns_str.startswith("["):
                try:
                    columns = json.loads(columns_str)
                except json.JSONDecodeError:
                    pass
            if not columns:
                columns = [c.strip() for c in columns_str.split(",") if c.strip()]
            
            if not columns:
                container.setFixedHeight(42)
                node_item.prepareGeometryChange()
                node_item._update_size()
                node_item._reposition_inline_editors()
                node_item._update_ports()
                node_item.update()
                return
            
            mapping = get_rename_mapping()
            updated = False
            
            for col in columns:
                if col not in mapping:
                    mapping[col] = col
                    updated = True
                row = create_column_row(col, mapping[col])
                rows_layout.addWidget(row)
                container._row_widgets.append(row)
            
            if updated:
                save_rename_mapping(mapping)
            
            row_count = len(columns)
            new_height = 50 + (row_count * 36)
            container.setFixedHeight(new_height)
            
            node_item.prepareGeometryChange()
            node_item._update_size()
            node_item._reposition_inline_editors()
            node_item._update_ports()
            node_item.update()
        
        def on_columns_changed(columns_str: str):
            node_item.instance.properties[prop_key] = columns_str
            node_item._emit_property_changed(prop_key)
            QTimer.singleShot(10, rebuild_rows)
        
        selector.columnsChanged.connect(on_columns_changed)
        
        rebuild_rows()
        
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
            self._emit_property_changed(prop_key)
        
        selector.methodsChanged.connect(on_changed)
        layout.addWidget(selector)
        
        return container
    
    # REMOVED: _create_dropdown_editor — replaced by painted editor
    
    # REMOVED: _create_port_counter_editor — replaced by painted editor
    
    # REMOVED: _create_breakpoint_toggle — replaced by painted editor
    
    # REMOVED: _create_checkbox_editor — replaced by painted editor
    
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
                # Priority 2: Not an SDK node, use heuristics
                node_type = self.instance.definition.type_name
                
                # Fall back to heuristics

                # Float properties (0-1 range): test_size, ratio, alpha, rate, threshold
                if any(key in prop_key.lower() for key in ["test_size", "ratio", "alpha", "rate", "threshold", "tolerance"]):
                    is_float = True
                    min_val = 0.0
                    max_val = 1.0
                    decimals = 2
                
                # Special handling for Feature Selection n_components
                elif prop_key == "n_components" and self.instance.definition.type_name == "feature_selection":
                    min_val = 1
                    max_val = 100 # Default fallback
                    
                    # Try to get columns from input to set dynamic max
                    columns = self._get_available_columns()
                    if columns:
                        n_features = len(columns)
                        # Cap at n-1, floor at 1
                        max_val = max(1, n_features - 1)
                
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
                self._emit_property_changed(prop_key)
            
            slider.valueChanged.connect(on_changed)
            layout.addWidget(slider)
            
            # Store slider reference for feature_selection n_components to update max dynamically
            if prop_key == "n_components" and self.instance.definition.type_name == "feature_selection":
                self._n_components_slider = slider
                # Update max value if columns are available
                self._update_n_components_slider_max()
            
        except (ValueError, TypeError):
            return self._create_text_editor(prop_key, prop_field, current_value, width)
        
        return container
    
    def _update_n_components_slider_max(self) -> None:
        """Update the n_components slider max value based on available columns."""
        if not self._n_components_slider:
            return
        
        if self.instance.definition.type_name != "feature_selection":
            return
        
        # Get available columns from connected input
        columns = self._get_available_columns()
        if columns:
            n_features = len(columns)
            # Cap at n-1, floor at 1
            max_val = max(1, n_features - 1)
            current_value = self._n_components_slider.value()
            # Update the slider range (this will clamp the current value if needed)
            self._n_components_slider.setRange(1, max_val)
            # Update the property if it was clamped
            if current_value > max_val:
                self.instance.properties["n_components"] = str(int(max_val))
                self._emit_property_changed("n_components")
    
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
            
            # Cap max to actual dataset row count so slider never exceeds available rows
            max_val = 0  # No dataset: 0 = "all rows" only
            dataset_id = self.instance.properties.get("dataset_id")
            if dataset_id:
                scene = self.scene()
                if scene and getattr(scene, "dataset_manager", None):
                    dataset_ref = scene.dataset_manager.get_dataset(dataset_id)
                    if dataset_ref and dataset_ref.dataframe is not None:
                        max_val = len(dataset_ref.dataframe)
            # Clamp current value to actual max so we don't store row_limit > dataset size
            if max_val > 0 and num_value > max_val:
                num_value = max_val
                self.instance.properties[prop_key] = str(num_value)
                self._emit_property_changed(prop_key)
            
            # Calculate nice snap step (10 segments, rounded to nice number)
            # e.g., 1296675 rows -> step ~130000 -> round to 150000
            raw_step = max_val / 10 if max_val > 0 else 1
            if raw_step > 0:
                import math
                magnitude = 10 ** int(math.floor(math.log10(raw_step)))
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
                snap_step = 1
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
                self._emit_property_changed(prop_key)
            
            slider.valueChanged.connect(on_changed)
            layout.addWidget(slider)
            
        except (ValueError, TypeError):
            return self._create_text_editor(prop_key, prop_field, current_value, width)
        
        return container
    
    # REMOVED: _create_color_editor — replaced by painted editor
    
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
            self._open_scripting_tab_for_node()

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
            text = line_edit.text()
            if self.instance:
                self.instance.properties[prop_key] = text
            self._emit_property_changed(prop_key)
        
        line_edit.editingFinished.connect(on_changed)
        layout.addWidget(line_edit)
        
        return container

    def _create_derived_expression_editor(self, prop_key: str, prop_field: PropertyField, current_value: str, width: int) -> QWidget:
        """Build the minimal expression editor with live validity feedback."""
        from PySide6.QtGui import QFontDatabase
        from .code_editor import PythonHighlighter
        from ..core.expression_evaluator import ExpressionEvaluator

        container = QWidget()
        container.setFixedHeight(132)
        container.setFixedWidth(width)
        container.setStyleSheet("background: transparent;")

        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        label = QLabel("Expression")
        label.setStyleSheet(
            """
            QLabel {
                color: #a0a0a0;
                font-size: 10px;
                font-weight: 500;
                background: transparent;
                padding: 0;
                margin: 0;
            }
        """
        )
        label.setFixedHeight(14)
        layout.addWidget(label)

        text_edit = PythonExpressionEdit()
        font = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        font.setPointSize(10)
        text_edit.setFont(font)
        text_edit.setPlainText(str(current_value) if current_value else (prop_field.default or ""))
        self._expression_highlighter = PythonHighlighter(text_edit.document())
        text_edit.setMinimumHeight(78)
        text_edit.setStyleSheet(
            """
            QTextEdit {
                background-color: #1e1e1e;
                border: 1px solid #2a2a2a;
                border-radius: 3px;
                padding: 4px 8px;
                color: #e0e0e0;
                font-size: 10px;
            }
            QTextEdit:hover {
                border: 1px solid #4a6fa5;
                background-color: #252525;
            }
            QTextEdit:focus {
                border: 1px solid #4a6fa5;
            }
        """
        )
        layout.addWidget(text_edit, 1)

        validation_label = QLabel()
        validation_label.setMinimumHeight(14)
        validation_label.setStyleSheet("font-size: 9px; padding: 1px 2px; background: transparent;")
        layout.addWidget(validation_label)

        evaluator = ExpressionEvaluator()

        def update_validation(text: str) -> None:
            if not text.strip():
                validation_label.setText("Invalid")
                validation_label.setStyleSheet("color: #8f9aa3; font-size: 9px; padding: 1px 2px; background: transparent;")
                return
            valid, message = evaluator.validate(text)
            if valid:
                validation_label.setText("Valid")
                validation_label.setStyleSheet("color: #63c174; font-size: 9px; padding: 1px 2px; background: transparent;")
            else:
                validation_label.setText("Invalid")
                validation_label.setToolTip(message)
                validation_label.setStyleSheet("color: #ef8b78; font-size: 9px; padding: 1px 2px; background: transparent;")

        def on_text_changed() -> None:
            text = text_edit.toPlainText()
            if self.instance:
                self.instance.properties[prop_key] = text
            update_validation(text)
            self._emit_property_changed(prop_key)

        text_edit.textChanged.connect(on_text_changed)
        update_validation(text_edit.toPlainText())

        return container
    
    def _get_available_columns(self) -> List[str]:
        """Get available columns from connected dataframe input.
        
        Uses upstream schema so that after Drop Columns (or similar) nodes,
        downstream dropdowns only show columns that still exist.
        """
        scene = self.scene()
        if not isinstance(scene, NodeGraphScene):
            return []
        
        # Prefer pipeline tab's upstream columns (respects Drop Columns, Select Columns, etc.)
        if hasattr(scene, "_pipeline_tab") and scene._pipeline_tab is not None:
            columns = scene._pipeline_tab.get_upstream_columns_for_node(self.instance.node_id)
            if columns:
                return columns
        
        # Fallback: trace to dataset (for when no pipeline tab or no run yet)
        if not scene.dataset_manager:
            return []
        
        dataframe_ports = ["dataframe", "data", "input", "train", "test", "df"]
        
        def find_dataset_from_node(node_id: str, visited: set) -> Optional[List[str]]:
            if node_id in visited:
                return None
            visited.add(node_id)
            node = scene.graph_model.nodes.get(node_id)
            if not node:
                return None
            if node.definition.type_name == "dataset":
                dataset_id = node.properties.get("dataset_id")
                if dataset_id:
                    dataset = scene.dataset_manager.get_dataset(dataset_id)
                    if dataset and hasattr(dataset, "dataframe"):
                        return list(dataset.dataframe.columns)
                return None
            for connection in scene.graph_model.connections:
                if connection.target_node == node_id and any(
                    p in connection.target_port.lower() for p in dataframe_ports
                ):
                    result = find_dataset_from_node(connection.source_node, visited)
                    if result:
                        return result
            return None
        
        for connection in scene.graph_model.connections:
            if connection.target_node == self.instance.node_id and any(
                p in connection.target_port.lower() for p in dataframe_ports
            ):
                columns = find_dataset_from_node(connection.source_node, set())
                if columns:
                    return columns
        return []
    
    def _refresh_column_dropdown(self, prop_key: str, new_column: Optional[str] = None) -> None:
        """No-op: painted column selectors fetch columns lazily on each click."""
        pass
    
    def _refresh_all_column_dropdowns(self) -> None:
        """No-op: painted column selectors fetch columns lazily on each click."""
        pass
    
    def _emit_property_changed(self, changed_prop_key: str = None) -> None:
        """Emit property changed signal.
        
        Args:
            changed_prop_key: The property key that changed, if known. Used to determine
                              if ports need to be refreshed (only for num_ports).
        """
        scene = self.scene()
        if isinstance(scene, NodeGraphScene):
            scene.properties_changed.emit(self.instance.node_id, dict(self.instance.properties))
            
            # Refresh ports only when num_ports changes (not for other properties)
            if self.instance.definition.supports_dynamic_outputs or self.instance.definition.supports_dynamic_inputs:
                if changed_prop_key == "num_ports":
                    self.refresh_ports()
            
            # Refresh inline editors for nodes with dynamic properties
            # BUT skip refresh for breakpoint nodes when only "active" changes
            # to avoid disconnecting connections
            if self.instance.definition.type_name == "breakpoint":
                # For breakpoint, only refresh editors if num_ports changes, not for active toggle
                if changed_prop_key == "num_ports":
                    QTimer.singleShot(0, self.refresh_inline_editors)
                elif changed_prop_key == "active":
                    # Just update the visual, don't refresh editors
                    self.update()
            elif self.instance.definition.type_name in ("outlier_treatment", "dataset", "feature_selection"):
                # Use singleShot to defer the refresh, preventing crash due to
                # destroying widget while it's still processing the signal
                QTimer.singleShot(0, self.refresh_inline_editors)
            elif self.instance.definition.type_name == "python_code" and changed_prop_key == "code":
                # Code was saved — trigger Unity-style parse-on-save
                QTimer.singleShot(0, self._trigger_parse_and_refresh)
            elif self.instance.definition.type_name == "box_plot" and changed_prop_key == "group_by":
                # Refresh editors so the Color Palette appears/disappears
                QTimer.singleShot(0, self.refresh_inline_editors)

            # Auto-propagate target_column to downstream nodes when it changes
            if changed_prop_key == "target_column":
                target_value = self.instance.properties.get("target_column", "")
                if target_value and target_value.strip():
                    scene._propagate_target_column_downstream(
                        self.instance.node_id, target_value
                    )
    
    def _trigger_parse_and_refresh(self) -> None:
        """Parse the stored @node script and rebuild this node's UI (Unity-style compile-on-save)."""
        code = self.instance.properties.get("code", "")
        if not code.strip():
            return

        # Show "Parsing Script..." overlay on the node
        self.instance.properties["_parse_status"] = "parsing"
        self.update()

        try:
            from ..core.custom_node_engine import CustomNodeEngine
            result = CustomNodeEngine.parse_and_apply(self.instance)
        except Exception as exc:
            result = None
            self.instance.properties["_parse_status"] = f"error:{exc}"
            self.update()
            return

        if result is None:
            return

        if result.success:
            self.instance.properties["_parse_status"] = "ok"
            # Refresh ports so input/output pins match the new signature
            self.refresh_ports()
            # Rebuild inline editors to show the new param controls
            self.refresh_inline_editors()
            self.update()
        else:
            self.instance.properties["_parse_status"] = f"error:{result.error}"
            self.update()
            # Surface the parse error in the console without crashing
            print(f"[Custom Node] Parse error in node '{self.instance.node_id}':\n{result.error}")

    def _total_painted_editor_height(self) -> float:
        """Return the sum of TOTAL_HEIGHT for all painted editors (plus gap per editor)."""
        if not self._painted_editors:
            return 0.0
        return sum(ped.TOTAL_HEIGHT + 4 for ped in self._painted_editors)

    def _on_painted_editor_changed(self, prop_key: str, value: str) -> None:
        """Callback for painted editors — writes the new value and emits the change signal."""
        # Handle spawn_use execution order collisions
        if prop_key == "exec_order" and self.instance.definition.type_name == "spawn_use":
            try:
                target_val = int(value)
                scene = self.scene()
                if scene and hasattr(scene, "graph_model") and scene.graph_model:
                    # Find used exec_orders in other spawn_use nodes
                    used_orders = set()
                    for nid, inst in scene.graph_model.nodes.items():
                        if inst.definition.type_name == "spawn_use" and nid != self.instance.node_id:
                            val = inst.properties.get("exec_order", "2")
                            try:
                                used_orders.add(int(val))
                            except ValueError:
                                pass
                    
                    # Jump if conflict
                    while target_val in used_orders:
                        target_val += 1
                        
                    value = str(target_val)
                    # To sync the painted editor UI with the jumped value:
                    for editor in self._painted_editors:
                        if editor.prop_key == "exec_order":
                            editor.set_value(value)
                            break
            except ValueError:
                pass

        self.instance.properties[prop_key] = value
        self._emit_property_changed(prop_key)
        self.update()

    def _get_dataset_list_for_painted_editor(self) -> List[tuple]:
        """Return list of (dataset_id, name, shape_text) for PaintedDatasetSelector."""
        scene = self.scene()
        if not scene or not hasattr(scene, 'dataset_manager') or not scene.dataset_manager:
            return []
        result = []
        for ref in scene.dataset_manager.list_datasets():
            result.append((ref.dataset_id, ref.name, ref.shape_text))
        return result

    def _on_painted_dataset_changed(self, prop_key: str, value: str) -> None:
        """Callback for PaintedDatasetSelector — handles row_limit and insights side-effects."""
        self.instance.properties[prop_key] = value
        self._emit_property_changed(prop_key)
        scene = self.scene()
        if value and scene and hasattr(scene, 'dataset_manager') and scene.dataset_manager:
            ref = scene.dataset_manager.get_dataset(value)
            if ref and ref.dataframe is not None:
                rows = len(ref.dataframe)
                self.instance.properties["row_limit"] = str(rows)
                self.refresh_inline_editors()
                if self._insights_panel:
                    self._trigger_insights_analysis(ref)
        else:
            if self._insights_panel:
                self._insights_panel._clear_content()
                self._insights_panel.stop_loading()

    def _build_painted_slider(self, prop_key: str, prop_field, current_value: str) -> Optional[PaintedSlider]:
        """Build a PaintedSlider with the correct range, mirroring _create_numeric_editor logic."""
        label_text = prop_field.label
        if "(" in label_text:
            label_text = label_text.split("(")[0].strip()
        if label_text.endswith(":"):
            label_text = label_text[:-1]

        try:
            num_value = float(current_value) if current_value else float(prop_field.default)
        except (ValueError, TypeError):
            return None

        is_float = False
        min_val = 0.0
        max_val = 100.0
        decimals = 0
        snap_step = 0.0

        if prop_field.property_type == "slider":
            min_val = prop_field.slider_min
            max_val = prop_field.slider_max
            decimals = prop_field.slider_decimals
            is_float = decimals > 0
            if prop_field.slider_step > 0:
                snap_step = prop_field.slider_step
        else:
            node_type = self.instance.definition.type_name
            if any(k in prop_key.lower() for k in ["test_size", "ratio", "alpha", "rate", "threshold", "tolerance"]):
                is_float, min_val, max_val, decimals = True, 0.0, 1.0, 2
            elif prop_key == "n_components" and node_type == "feature_selection":
                min_val, max_val = 1, 100
                columns = self._get_available_columns()
                if columns:
                    max_val = max(1, len(columns) - 1)
            elif "random_state" in prop_key.lower() or "state" in prop_key.lower():
                min_val, max_val = 0, 9999
            elif "iter" in prop_key.lower():
                min_val, max_val = 1, 10000
            elif "bins" in prop_key.lower():
                min_val, max_val = 2, 100
            elif "window" in prop_key.lower():
                min_val, max_val = 1, 100
            elif "degree" in prop_key.lower():
                min_val, max_val = 1, 10
            elif "percentile" in prop_key.lower():
                min_val, max_val = 0, 100
            elif "multiplier" in prop_key.lower():
                is_float, min_val, max_val, decimals = True, 0.1, 10.0, 1
            elif "limit" in prop_key.lower():
                min_val, max_val = 1, 1000
            elif "size" in prop_key.lower():
                min_val, max_val = 1, 1000
            elif "width" in prop_key.lower():
                min_val, max_val = 1, 500
            elif "sigma" in prop_key.lower():
                is_float, min_val, max_val, decimals = True, 0.1, 10.0, 1
            elif "dropout" in prop_key.lower():
                is_float, min_val, max_val, decimals = True, 0.0, 0.9, 2
            elif "epoch" in prop_key.lower():
                min_val, max_val = 1, 1000
            elif "batch" in prop_key.lower():
                min_val, max_val = 1, 512
            elif "neurons" in prop_key.lower() or "layers" in prop_key.lower():
                min_val, max_val = 1, 512
            elif "n_" in prop_key.lower() or "num_" in prop_key.lower():
                min_val, max_val = 1, 500

        num_value = max(min_val, min(max_val, num_value))

        return PaintedSlider(
            prop_key=prop_key,
            label=label_text,
            value=num_value,
            min_val=min_val,
            max_val=max_val,
            is_float=is_float,
            decimals=decimals,
            snap_step=snap_step,
            on_value_changed=self._on_painted_editor_changed,
        )

    def _build_painted_row_limit_slider(self, prop_key: str, current_value: str) -> Optional[PaintedSlider]:
        """Build a PaintedSlider for dataset row_limit with dataset-aware max and snap."""
        try:
            num_value = int(current_value) if current_value else 0
        except (ValueError, TypeError):
            return None

        max_val = 0
        dataset_id = self.instance.properties.get("dataset_id")
        if dataset_id:
            scene = self.scene()
            if scene and getattr(scene, "dataset_manager", None):
                dataset_ref = scene.dataset_manager.get_dataset(dataset_id)
                if dataset_ref and dataset_ref.dataframe is not None:
                    max_val = len(dataset_ref.dataframe)

        if max_val > 0 and num_value > max_val:
            num_value = max_val

        # Calculate nice snap step (10 segments)
        import math
        raw_step = max_val / 10 if max_val > 0 else 1
        if raw_step > 1:
            magnitude = 10 ** int(math.floor(math.log10(raw_step)))
            normalized = raw_step / magnitude
            if normalized <= 1.5:
                snap_step = magnitude
            elif normalized <= 3.5:
                snap_step = 2 * magnitude
            elif normalized <= 7.5:
                snap_step = 5 * magnitude
            else:
                snap_step = 10 * magnitude
            snap_step = max(1, int(snap_step))
        else:
            snap_step = 1

        return PaintedSlider(
            prop_key=prop_key,
            label="Rows",
            value=float(num_value),
            min_val=0,
            max_val=float(max_val) if max_val > 0 else 100000,
            is_float=False,
            decimals=0,
            snap_step=float(snap_step),
            on_value_changed=self._on_painted_editor_changed,
        )

    def _show_deep_learning_dialog(self) -> None:
        """Show dialog suggesting deep learning mode for neural networks with >3 layers."""
        # Get the main window as parent
        view = self.scene().views()[0] if self.scene() and self.scene().views() else None
        parent_widget = view.window() if view else None
        
        dialog = DeepLearningModeDialog(parent_widget)
        result = dialog.exec()
        
        if result == QDialog.Accepted:
            # Coming soon — silently ignore, user can continue with the current node
            pass
        # If rejected (Ignore), just continue - user can use the node as-is

    def _update_ports(self) -> None:
        """Update ports based on current instance definition and properties."""
        # Remove old ports
        for port_item in list(self.input_ports.values()) + list(self.output_ports.values()):
            if port_item.scene():
                port_item.scene().removeItem(port_item)
        self.input_ports.clear()
        self.output_ports.clear()
        
        # Calculate actual total editor height for port positioning (0 when collapsed)
        collapsed = self.instance.properties.get("_collapsed", "").lower() == "true"
        total_editor_height = 0
        if not collapsed:
            # Painted editors (zero-widget)
            total_editor_height += self._total_painted_editor_height()
            # Proxy editors (legacy)
            for proxy in self._inline_editors.values():
                widget = proxy.widget()
                if widget:
                    widget_height = widget.height() if widget.height() > 0 else widget.sizeHint().height()
                    if widget_height > 0:
                        total_editor_height += max(widget_height, self.EDITOR_SPACING)
                    else:
                        total_editor_height += self.EDITOR_SPACING

        # Calculate port Y offset using actual editor height
        base_offset = self.PADDING_TOP + self.TITLE_HEIGHT + (0 if collapsed else self.EDITOR_SECTION_HEIGHT)
        if total_editor_height > 0:
            port_y_offset = base_offset + total_editor_height + 8 + self.TITLE_PORT_GAP
        else:
            port_y_offset = base_offset + self.TITLE_PORT_GAP
        
        # Add input ports
        effective_inputs = self.instance.get_effective_inputs() if hasattr(self.instance, 'get_effective_inputs') else self.instance.definition.inputs
        for idx, spec in enumerate(effective_inputs):
            port_item = PortItem(self, spec, idx)
            port_y = port_y_offset + idx * self.PORT_SPACING
            port_x = -self.width / 2 + self.PORT_INSET
            port_item.setPos(QPointF(port_x, -self.height / 2 + port_y))
            self.input_ports[spec.name] = port_item
        
        # Add output ports
        effective_outputs = self.instance.get_effective_outputs()
        for idx, spec in enumerate(effective_outputs):
            port_item = PortItem(self, spec, idx)
            port_y = port_y_offset + idx * self.PORT_SPACING
            port_x = self.width / 2 - self.PORT_INSET
            port_item.setPos(QPointF(port_x, -self.height / 2 + port_y))
            self.output_ports[spec.name] = port_item
        
        # CRITICAL: Refresh all connections after ports are repositioned
        # This ensures connection paths update to follow the new port positions
        scene = self.scene()
        if isinstance(scene, NodeGraphScene):
            scene.refresh_connections()
    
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
        
        # Collapsed (ML only): use title + ports height only
        if self.instance.properties.get("_collapsed", "").lower() == "true":
            self.height = base_height
            if self._arch_view_expanded:
                self._update_arch_view_position()
            return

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
            # Check for visualization nodes (must match set in _create_inline_editors)
            visualization_nodes = {
                "histogram", "scatter_plot", "box_plot", "line_plot",
                "feature_distribution", "correlation_heatmap",
                "roc_curve", "pr_curve", "confusion_matrix", "residual_plot", "prediction_vs_actual",
            }
            is_visualization_node = self.instance.definition.type_name in visualization_nodes
            
            # Check for ML model nodes
            ml_model_nodes = {
                "random_forest", "gradient_boosting", "xgboost", "lightgbm", "catboost",
                "linear_regression", "logistic_regression", "decision_tree", "svm",
                "adaboost", "knn", "naive_bayes", "neural_network"
            }
            is_ml_model = self.instance.definition.type_name in ml_model_nodes
            is_neural_network = self.instance.definition.type_name == "neural_network"
            
            if is_visualization_node:
                MAX_INLINE_EDITORS = 15
                skip_patterns = [
                    "smoothing_alpha", "smoothing_polyorder", "smoothing_sigma", "smoothing_expression",
                    "gradient_start", "gradient_end"
                ]
            elif is_neural_network:
                # Neural networks have many parameters (epochs, layers, neurons, etc.)
                MAX_INLINE_EDITORS = 12
                skip_patterns = [
                    "x_label", "y_label", "title", "legend_visible",
                    "grid_visible", "show_values", "show_ap", "show_auc",
                    "smoothing_", "invert_x", "invert_y", "swap_axes", "colormap",
                ]
            elif is_ml_model:
                MAX_INLINE_EDITORS = 8
                skip_patterns = [
                    "x_label", "y_label", "title", "legend_visible",
                    "grid_visible", "show_values", "show_ap", "show_auc",
                    "smoothing_", "invert_x", "invert_y", "swap_axes", "colormap",
                ]
            else:
                MAX_INLINE_EDITORS = 5
                skip_patterns = [
                    "x_label", "y_label", "title", "legend_visible",
                    "grid_visible", "show_values", "show_ap", "show_auc",
                    "smoothing_", "invert_x", "invert_y", "swap_axes", "colormap",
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
        
        # Special handling for feature_selection (same as _create_inline_editors)
        if self.instance.definition.type_name == "feature_selection":
            extraction_mode = self.instance.properties.get("extraction_mode", "false") == "true"
            allowed_props = {"extraction_mode"}
            if extraction_mode:
                allowed_props.update({"extraction_method", "n_components"})
                if self.instance.properties.get("extraction_method", "pca") == "kernel_pca":
                    allowed_props.add("kernel")
            else:
                allowed_props.update({"target_column", "method", "k"})
        
        # Special handling for categorical_encoding and rename_columns - use actual editor widget height
        if self.instance.definition.type_name in ("categorical_encoding", "rename_columns"):
            # Calculate height based on the per-column encoding widget
            import json
            columns_str = self.instance.properties.get("columns", "")
            num_columns = 0
            if columns_str:
                if columns_str.startswith("["):
                    try:
                        num_columns = len(json.loads(columns_str))
                    except json.JSONDecodeError:
                        num_columns = len([c.strip() for c in columns_str.split(",") if c.strip()])
                else:
                    num_columns = len([c.strip() for c in columns_str.split(",") if c.strip()])
            
            # Widget height: 50 (label + selector + padding) + 36 per row (28 height + 8 spacing)
            widget_height = 50 + (num_columns * 36) if num_columns > 0 else 42
            
            # Total height: base + widget + gap + ports
            port_offset = self.TITLE_PORT_GAP
            self.height = base_height + widget_height + port_offset + 16
            return  # Skip generic calculation
        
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

        if self._arch_view_expanded:
            self._update_arch_view_position()
    
    def _update_size_from_editors(self) -> None:
        """Recalculate node size based on actual inline editor heights.
        
        This is called AFTER editors are created to account for dynamic-height
        editors like the per-column encoding selector.
        """
        if not self._inline_editors and not self._painted_editors:
            return  # No editors at all, keep existing size
        if self.instance.properties.get("_collapsed", "").lower() == "true":
            return  # Collapsed state keeps minimal height; don't expand

        self.prepareGeometryChange()
        
        # For categorical_encoding and rename_columns, use the special height calculation (already done in _update_size)
        # Just need to reposition editors based on current height
        if self.instance.definition.type_name in ("categorical_encoding", "rename_columns"):
            self._reposition_inline_editors()
            return
        
        # Calculate actual total editor height (painted + proxy)
        total_editor_height = self._total_painted_editor_height()
        for proxy in self._inline_editors.values():
            widget = proxy.widget()
            if widget:
                widget_height = widget.height() if widget.height() > 0 else widget.sizeHint().height()
                if widget_height > 0:
                    total_editor_height += max(widget_height, self.EDITOR_SPACING)
                else:
                    total_editor_height += self.EDITOR_SPACING
        
        # Calculate node height based on actual editor heights
        effective_outputs = self.instance.get_effective_outputs()
        effective_inputs = self.instance.get_effective_inputs() if hasattr(self.instance, 'get_effective_inputs') else self.instance.definition.inputs
        max_ports = max(len(effective_inputs), len(effective_outputs))
        base_height = self._calculate_height(max_ports)
        
        port_offset = self.TITLE_PORT_GAP
        self.height = base_height + total_editor_height + port_offset + 8
        
        # Reposition proxy editors (painted editors are positioned during paint())
        self._reposition_inline_editors()

        if self._arch_view_expanded:
            self._update_arch_view_position()
    
    def refresh_ports(self) -> None:
        """Refresh ports when properties change (for dynamic inputs/outputs)."""
        old_output_port_names = set(self.output_ports.keys())
        old_input_port_names = set(self.input_ports.keys())
        
        scene = self.scene()
        is_node_graph_scene = isinstance(scene, NodeGraphScene)
        
        # Save joints and collect connections BEFORE updating ports
        connections_to_preserve = []  # Connections that should be kept (ports still exist)
        connections_to_remove = []   # Connections that should be removed (ports don't exist)
        
        if is_node_graph_scene:
            # First, save all joints to connection objects before any changes
            for key, conn_item in list(scene._connection_items.items()):
                source_node, source_port, target_node, target_port = key
                if source_node == self.instance.node_id or target_node == self.instance.node_id:
                    # Save joints before we potentially lose the connection item
                    if conn_item and conn_item.connection:
                        conn_item._save_joints_to_connection()
            
            # Now collect connections and determine which to keep/remove
            for key, conn_item in list(scene._connection_items.items()):
                source_node, source_port, target_node, target_port = key
                if source_node == self.instance.node_id or target_node == self.instance.node_id:
                    # Check if the port still exists (will exist after refresh)
                    if source_node == self.instance.node_id:
                        # This is an output connection - check if output port will still exist
                        if source_port in old_output_port_names:
                            # Port exists, preserve connection
                            connections_to_preserve.append((key, conn_item))
                        else:
                            # Port doesn't exist, remove connection
                            connections_to_remove.append((key, conn_item))
                    else:
                        # This is an input connection - check if input port will still exist
                        if target_port in old_input_port_names:
                            # Port exists, preserve connection
                            connections_to_preserve.append((key, conn_item))
                        else:
                            # Port doesn't exist, remove connection
                            connections_to_remove.append((key, conn_item))
        
        # Now update size and ports
        self._update_size()  # Update size first, then ports
        self._update_ports()
        
        new_output_port_names = set(self.output_ports.keys())
        new_input_port_names = set(self.input_ports.keys())
        
        # Process connections
        if is_node_graph_scene:
            # Remove connections whose ports no longer exist
            removed_any = False
            for key, conn_item in connections_to_remove:
                scene._connection_items.pop(key, None)
                if conn_item and conn_item.scene():
                    scene.removeItem(conn_item)
                # Remove from graph model
                conn = conn_item.connection if conn_item else None
                if conn and conn in scene.graph_model.connections:
                    scene.graph_model.connections.remove(conn)
                removed_any = True
            

            
            # For preserved connections, recreate connection items with new port references
            # This ensures ports are properly linked after refresh
            for key, old_conn_item in connections_to_preserve:
                source_node, source_port, target_node, target_port = key
                conn = old_conn_item.connection if old_conn_item else None
                
                if not conn:
                    continue
                
                # Get new port references
                source_item = scene._node_items.get(conn.source_node)
                target_item = scene._node_items.get(conn.target_node)
                
                if source_item and target_item:
                    new_source_port = source_item.output_ports.get(conn.source_port)
                    new_target_port = target_item.input_ports.get(conn.target_port)
                    
                    if new_source_port and new_target_port:
                        # Remove old connection item
                        scene._connection_items.pop(key, None)
                        if old_conn_item and old_conn_item.scene():
                            scene.removeItem(old_conn_item)
                        
                        # Create new connection item with preserved joints
                        new_conn_item = ConnectionItem(new_source_port, new_target_port, conn)
                        scene.addItem(new_conn_item)
                        new_key = (conn.source_node, conn.source_port, conn.target_node, conn.target_port)
                        scene._connection_items[new_key] = new_conn_item
                        
                        # Joints are already saved in conn.joints, so they'll be loaded automatically
            
            # Also check graph model for any connections we might have missed
            connections_to_rebuild = []
            for conn in scene.graph_model.connections:
                if conn.source_node == self.instance.node_id or conn.target_node == self.instance.node_id:
                    # Check if connection item already exists
                    key = (conn.source_node, conn.source_port, conn.target_node, conn.target_port)
                    if key not in scene._connection_items:
                        # Connection exists in model but not in scene - rebuild it
                        source_item = scene._node_items.get(conn.source_node)
                        target_item = scene._node_items.get(conn.target_node)
                        
                        if source_item and target_item:
                            source_port = source_item.output_ports.get(conn.source_port)
                            target_port = target_item.input_ports.get(conn.target_port)
                            
                            if source_port and target_port:
                                connections_to_rebuild.append(conn)
            
            # Recreate missing connection items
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

    def _get_architecture_layers(self) -> List[int]:
        """Parse architecture layers from node properties."""
        raw = self.instance.properties.get("layers", "")
        num_hidden = int(self.instance.properties.get("num_hidden_layers", "1") or 1)
        try:
            import json
            data = json.loads(raw) if isinstance(raw, str) else raw
            if isinstance(data, list):
                layers: List[int] = []
                for item in data:
                    if isinstance(item, int):
                        layers.append(item)
                    elif isinstance(item, dict):
                        for key in ("units", "neurons", "count"):
                            if key in item and isinstance(item[key], int):
                                layers.append(item[key])
                                break
                if layers:
                    return layers
        except Exception:
            pass
        # Fallback: comma-separated numbers
        parts = [p.strip() for p in str(raw).split(",") if p.strip()]
        layers = []
        for part in parts:
            try:
                layers.append(int(part))
            except ValueError:
                continue
        if layers:
            return layers

        # Build from sliders - use defaults matching schema
        defaults = [32, 16, 8, 8, 8]  # Match dl_architecture schema defaults
        hidden_layers = []
        for idx in range(1, max(1, num_hidden) + 1):
            key = f"layer{idx}_neurons"
            default_val = defaults[idx - 1] if idx <= len(defaults) else 8
            hidden_layers.append(int(self.instance.properties.get(key, str(default_val)) or default_val))
        return hidden_layers[:num_hidden]

    def _can_expand_architecture(self, layers: List[int]) -> bool:
        if not layers:
            return False
        if len(layers) > self.ARCH_MAX_LAYERS:
            return False
        if max(layers) > self.ARCH_MAX_NEURONS_PER_LAYER:
            return False
        if sum(layers) > self.ARCH_MAX_TOTAL_NEURONS:
            return False
        return True

    def _calculate_arch_node_width(self, layers: List[int]) -> float:
        """Calculate node width based on architecture complexity."""
        from .nn_architecture_viewer import NNArchitectureView

        layers_count = max(1, len(layers))
        # Calculate required width for clear layer separation
        diagram_width = (
            2 * NNArchitectureView.PADDING_X
            + max(0, layers_count - 1) * NNArchitectureView.LAYER_GAP_MIN
            + 2 * NNArchitectureView.NEURON_RADIUS  # Account for neuron size at edges
        )
        # Minimum width for visibility (at least 200px for small networks)
        diagram_width = max(200, diagram_width)
        node_width = diagram_width + 2 * self.ARCH_VIEW_SIDE_PADDING

        # Don't shrink below the collapsed width
        base_width = self._arch_view_collapsed_width or self.width
        return max(base_width, node_width)

    def _ensure_arch_view_widget(self, layers: List[int], show_input_output: bool = False, has_output: bool = True) -> None:
        """Ensure the architecture view widget exists and is configured."""
        if self._arch_view_widget is None:
            from .nn_architecture_viewer import NNArchitectureView
            self._arch_view_widget = NNArchitectureView(layers, show_input_output=show_input_output, has_output=has_output)
            self._arch_view_proxy = QGraphicsProxyWidget(self)
            self._arch_view_proxy.setWidget(self._arch_view_widget)
            self._arch_view_proxy.setZValue(4)
        else:
            self._arch_view_widget.set_layers(layers, show_input_output=show_input_output, has_output=has_output)

    def _update_arch_view_position(self) -> None:
        if not self._arch_view_proxy or not self._arch_view_widget:
            return
        available_width = int(self.width - self.ARCH_VIEW_SIDE_PADDING * 2)
        if available_width < 100:
            available_width = 100
        self._arch_view_widget.setFixedWidth(available_width)
        view_height = self._arch_view_widget.preferred_height(available_width)
        self._arch_view_widget.setFixedHeight(view_height)
        self._arch_view_height = (
            self.ARCH_VIEW_PADDING_TOP + view_height + self.ARCH_VIEW_PADDING_BOTTOM
        )
        view_x = -self.width / 2 + self.ARCH_VIEW_SIDE_PADDING
        # Position diagram right below the node body (at the bottom edge)
        view_y = self.height / 2 + 4  # Small gap below node body
        self._arch_view_proxy.setPos(view_x, view_y)

    def _toggle_architecture_view(self) -> None:
        hidden_layers = self._get_architecture_layers()
        if not self._arch_view_expanded:
            if not self._can_expand_architecture(hidden_layers):
                # Architecture too large - silently return without showing a popup
                return
            self.prepareGeometryChange()
            
            # Check if connected to Activation Config to get input/output dims
            connected, input_dim, output_dim = self._get_connected_activation_dims()
            
            # Build full layers list based on what's available:
            # - Input layer appears when connected (from dataset dimensions)
            # - Output layer appears only when target feature is selected
            has_output = False
            if connected and input_dim > 0:
                if output_dim > 0:
                    # Both input and output available
                    full_layers = [input_dim] + hidden_layers + [output_dim]
                    has_output = True
                else:
                    # Only input available (no target selected yet)
                    full_layers = [input_dim] + hidden_layers
                    has_output = False
                show_input_output = True
            else:
                # Not connected or no data - show only hidden layers
                full_layers = hidden_layers
                show_input_output = False
                has_output = False
            
            self._ensure_arch_view_widget(full_layers, show_input_output=show_input_output, has_output=has_output)
            # Save collapsed dimensions
            if self._arch_view_collapsed_width is None:
                self._arch_view_collapsed_width = self.width
            if self._arch_view_collapsed_height is None:
                self._arch_view_collapsed_height = self.height
            
            # Expand node width based on layer count (bounded by complexity limits)
            self.width = self._calculate_arch_node_width(full_layers)
            
            # Shrink node height to just title + output port (remove editor space)
            # This puts the diagram right below the title bar
            minimal_height = self.PADDING_TOP + self.TITLE_HEIGHT + self.PORT_SPACING + self.PADDING_BOTTOM
            self.height = minimal_height
            
            self._arch_view_expanded = True
            
            # Refresh inline editors to hide them when expanded
            self.refresh_inline_editors()
            self._update_arch_view_position()
            self.update()
            scene = self.scene()
            if isinstance(scene, NodeGraphScene):
                scene.refresh_connections()
        else:
            self.prepareGeometryChange()
            if self._arch_view_proxy:
                self._arch_view_proxy.setParentItem(None)
                if self._arch_view_proxy.scene():
                    self.scene().removeItem(self._arch_view_proxy)  # type: ignore[union-attr]
            self._arch_view_proxy = None
            self._arch_view_widget = None
            self._arch_view_height = 0
            self._arch_view_expanded = False
            
            # Restore collapsed dimensions
            if self._arch_view_collapsed_width is not None:
                self.width = self._arch_view_collapsed_width
                self._arch_view_collapsed_width = None
            if self._arch_view_collapsed_height is not None:
                self.height = self._arch_view_collapsed_height
                self._arch_view_collapsed_height = None
            
            # Refresh inline editors to show them when collapsed
            self.refresh_inline_editors()
            self.update()
            scene = self.scene()
            if isinstance(scene, NodeGraphScene):
                scene.refresh_connections()

    def _get_connected_activation_dims(self) -> tuple[bool, int, int]:
        """Check if Architecture node is connected to Activation Config and get inferred dims."""
        scene = self.scene()
        if not isinstance(scene, NodeGraphScene):
            return False, 0, 0
        
        # Find outgoing connections from this node's architecture port
        for conn in scene.graph_model.connections:
            if conn.source_node == self.instance.node_id:
                target_node = scene.graph_model.nodes.get(conn.target_node)
                if target_node and target_node.definition.type_name == "dl_activation_config":
                    # Check if there's cached execution data with dims
                    # For now, we can't get runtime dims without execution
                    # But we can infer from target node's train connection
                    for conn2 in scene.graph_model.connections:
                        if conn2.target_node == target_node.node_id and conn2.target_port == "train":
                            # Found train data connection - try to get dims from dataset
                            source_train = scene.graph_model.nodes.get(conn2.source_node)
                            if source_train:
                                return self._infer_dims_from_data_chain(source_train, target_node, scene)
                    return True, 0, 0  # Connected but no train data yet
        return False, 0, 0

    def _infer_dims_from_data_chain(self, data_node, activation_node, scene) -> tuple[bool, int, int]:
        """Try to infer input/output dims from data chain and activation config settings."""
        input_dim = 0
        output_dim = 0
        
        # Trace back to find dataset node
        visited = set()
        to_check = [data_node.node_id]
        dataset_ref = None
        
        while to_check and not dataset_ref:
            current_id = to_check.pop(0)
            if current_id in visited:
                continue
            visited.add(current_id)
            
            node = scene.graph_model.nodes.get(current_id)
            if not node:
                continue
            
            if node.definition.type_name in ("dataset", "test_dataset"):
                dataset_id = node.properties.get("dataset_id")
                if dataset_id and hasattr(scene, "dataset_manager") and scene.dataset_manager:
                    dataset_ref = scene.dataset_manager.get_dataset(dataset_id)
                    break
            
            # Check incoming connections
            for conn in scene.graph_model.connections:
                if conn.target_node == current_id and conn.source_node not in visited:
                    to_check.append(conn.source_node)
        
        if dataset_ref and hasattr(dataset_ref, "dataframe"):
            df = dataset_ref.dataframe
            
            # Get target columns from activation config (unified JSON array)
            target_cols_raw = activation_node.properties.get("target_columns", "[]")
            try:
                import json
                target_cols = json.loads(target_cols_raw) if isinstance(target_cols_raw, str) else target_cols_raw
                if not isinstance(target_cols, list):
                    target_cols = []
            except Exception:
                target_cols = []
            
            target_type = activation_node.properties.get("target_type", "binary_classification")
            
            # Input dim: always show when dataset is connected
            # = total columns minus target columns (if targets selected)
            if target_cols:
                valid_targets = [col for col in target_cols if col in df.columns]
                input_dim = len(df.columns) - len(valid_targets)
                
                # Output dim: only calculate when targets are selected
                if target_type == "regression":
                    output_dim = len(valid_targets)  # Multi-output regression
                elif target_type == "binary_classification":
                    output_dim = 1
                elif target_type == "multiclass_classification":
                    if len(valid_targets) == 1:
                        try:
                            output_dim = int(df[valid_targets[0]].nunique())
                        except Exception:
                            output_dim = 2
                    else:
                        output_dim = 2
                elif target_type == "multilabel_classification":
                    output_dim = len(valid_targets)
                else:
                    output_dim = 1
            else:
                # No target selected yet - show all columns as input, no output layer
                input_dim = len(df.columns)
                output_dim = 0  # No output layer until target is selected
        
        return True, input_dim, output_dim
    
    def _try_trigger_insights_analysis(self) -> None:
        """Try to trigger insights analysis if dataset is assigned."""
        if not self._insights_panel:
            return
        
        dataset_id = self.instance.properties.get("dataset_id")
        if not dataset_id:
            return
        
        try:
            scene = self.scene()
        except RuntimeError:
            return  # C++ object deleted during tab deactivation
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
        """Return bounding rect including optional panels and paint margin (selection glow / custom highlight)."""
        m = self.PAINT_MARGIN
        base_rect = QRectF(-self.width / 2 - m, -self.height / 2 - m, self.width + 2 * m, self.height + 2 * m)

        extra_height = 0
        if self._arch_view_expanded and self._arch_view_height > 0:
            extra_height += self._arch_view_height

        # Add insights panel height if present, visible, and expanded
        if self._insights_panel_proxy and self._insights_panel_proxy.isVisible():
            if self._insights_panel and self._insights_panel._is_expanded:
                extra_height += self._insights_panel.EXPANDED_HEIGHT
            elif self._insights_panel:
                extra_height += self._insights_panel.COLLAPSED_HEIGHT

        if extra_height > 0:
            base_rect.setBottom(base_rect.bottom() + extra_height)

        return base_rect
    
    def shape(self) -> QPainterPath:
        """Return the shape of the node for hit testing (content rect only, not paint margin)."""
        path = QPainterPath()
        rect = self.boundingRect().adjusted(self.PAINT_MARGIN, self.PAINT_MARGIN, -self.PAINT_MARGIN, -self.PAINT_MARGIN)
        # Only round the top corners, bottom can be extended for panels
        has_extra = rect.height() > self.height
        if has_extra or self._insights_panel or self._arch_view_expanded:
            node_rect = QRectF(rect.left(), rect.top(), rect.width(), self.height)
            path.addRoundedRect(node_rect, self.CORNER_RADIUS, self.CORNER_RADIUS)
            if has_extra:
                panel_rect = QRectF(rect.left(), rect.top() + self.height, rect.width(), rect.height() - self.height)
                path.addRect(panel_rect)
        else:
            path.addRoundedRect(rect, self.CORNER_RADIUS, self.CORNER_RADIUS)
        return path

    def paint(self, painter, option, widget=None) -> None:  # noqa: D401
        """Paint the node with Blender-inspired design."""
        style_mode = getattr(NodeItem, "CURRENT_STYLE", "blender")
        
        # Use inner rect for drawing (boundingRect includes PAINT_MARGIN for invalidation to prevent ghost trails)
        full_rect = self.boundingRect()
        rect = full_rect.adjusted(self.PAINT_MARGIN, self.PAINT_MARGIN, -self.PAINT_MARGIN, -self.PAINT_MARGIN)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        
        # Check if node is paused
        is_paused = self.instance.is_paused
        
        # Helper: resolve category accent colour for special and category nodes
        def _node_accent(default="#2196f3") -> str:
            tn = self.instance.definition.type_name
            cat = self.instance.definition.category
            if tn == "data_profiler":       return "#00e5ff"
            if tn == "feature_router":      return "#ce93d8"
            if tn == "python_code" or cat == "Custom Nodes":
                cc = self.instance.properties.get("_node_color", "")
                return cc if cc else "#ffd54f"
            return {
                "Data":                    "#29b6f6",  # bright sky blue
                "Processing":              "#9ccc65",  # vivid lime green
                "Models":                  "#ffca28",  # vivid amber
                "Model Tuning":            "#ffb74d",  # warm orange
                "Architecture":            "#ff7043",  # vivid deep orange
                "Activation":              "#f06292",  # vivid pink
                "Init & Regularization":   "#ba68c8",  # vivid purple
                "Training":                "#ef5350",  # vivid red
                "Evaluation":              "#26c6da",  # vivid cyan
                "Visualization":           "#42a5f5",  # vivid blue
                "Outputs":                 "#ab47bc",  # vivid purple
                "Logic":                   "#7986cb",  # vivid indigo
                "Variables":               "#4db6ac",  # vivid teal
                "Debugging":               "#ff5252",  # vivid red-orange
                "Error Handling":          "#ff6e40",  # vivid orange-red
                "Custom":                  "#ffd54f",  # vivid gold
            }.get(cat, default)

        header_height = self.TITLE_HEIGHT + self.PADDING_TOP

        # === MODERN FLAT STYLE (default / fallback) ===
        if style_mode not in ("elevated", "neon", "frosted"):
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
                border_width = self.SELECTION_BORDER_WIDTH
            if is_paused:
                border_color = QColor(Colors.TEXT_DISABLED)
                bg_color = bg_color.darker(120)
            elif self.instance.status == NodeStatus.RUNNING:
                border_color = QColor(Colors.STATUS_RUNNING); border_width = 2
            elif self.instance.status == NodeStatus.SUCCESS:
                border_color = QColor(Colors.STATUS_SUCCESS); border_width = 2
            elif self.instance.status == NodeStatus.ERROR:
                border_color = QColor(Colors.STATUS_ERROR); border_width = 2
            elif self.instance.status == NodeStatus.SKIPPED:
                border_color = QColor(Colors.TEXT_DISABLED)

            painter.setBrush(QBrush(bg_color))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(rect, self.CORNER_RADIUS, self.CORNER_RADIUS)
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(border_color, border_width))
            painter.drawRoundedRect(rect, self.CORNER_RADIUS, self.CORNER_RADIUS)

            title_rect = QRectF(rect.left(), rect.top(), rect.width(), header_height)
            clip_path = QPainterPath()
            clip_path.addRoundedRect(rect, self.CORNER_RADIUS, self.CORNER_RADIUS)
            painter.setClipPath(clip_path)

            accent_hex = _node_accent()
            accent_c = QColor(accent_hex)
            if self.instance.definition.type_name == "data_profiler":
                header_color = QColor("#00838F")
            elif self.instance.definition.type_name == "feature_router":
                header_color = QColor("#6A1B9A")
            elif self.instance.definition.category == "Custom Nodes" or self.instance.definition.type_name == "python_code":
                _c = QColor(accent_hex); header_color = _c.darker(150)
            else:
                # Tint the header with the category accent so it's visible
                header_color = QColor(Colors.BACKGROUND_TERTIARY)
                tint = QColor(accent_c); tint.setAlpha(55)
                painter.fillRect(title_rect, header_color)
                painter.fillRect(title_rect, tint)
                header_color = None  # already painted

            if header_color is not None:
                painter.fillRect(title_rect, header_color)

            painter.setPen(QPen(QColor(Colors.BORDER_LIGHT), 1))
            painter.drawLine(rect.left(), rect.top() + header_height,
                             rect.right(), rect.top() + header_height)
            painter.setClipping(False)

        # === ELEVATED — Professional card with depth shadow + category stripe ===
        elif style_mode == "elevated":
            # Layered soft shadow
            painter.setPen(Qt.NoPen)
            for off, alpha in ((6, 12), (4, 22), (2, 32)):
                painter.setBrush(QBrush(QColor(0, 0, 0, alpha)))
                painter.drawRoundedRect(rect.adjusted(0, off, 0, off),
                                        self.CORNER_RADIUS, self.CORNER_RADIUS)

            accent_hex = _node_accent()
            accent_c = QColor(accent_hex)

            # Status / state border — use a dim version of the accent as the idle border
            _accent_dim = QColor(accent_c); _accent_dim.setAlpha(120)
            border_c = _accent_dim
            border_w = 1
            if self.isSelected():
                border_c = QColor(Colors.NODE_BORDER_SELECTED); border_w = self.SELECTION_BORDER_WIDTH
            if is_paused:
                border_c = QColor(Colors.TEXT_DISABLED)
            elif self.instance.status == NodeStatus.RUNNING:
                border_c = QColor(Colors.STATUS_RUNNING); border_w = 2
            elif self.instance.status == NodeStatus.SUCCESS:
                border_c = QColor(Colors.STATUS_SUCCESS); border_w = 2
            elif self.instance.status == NodeStatus.ERROR:
                border_c = QColor(Colors.STATUS_ERROR); border_w = 2
            elif self.instance.status == NodeStatus.SKIPPED:
                border_c = QColor(Colors.BORDER_LIGHT)

            # Body — use theme node background
            body_c = QColor(Colors.NODE_BACKGROUND)
            if is_paused:
                body_c = body_c.darker(115)
            painter.setBrush(QBrush(body_c))
            painter.setPen(QPen(border_c, border_w))
            painter.drawRoundedRect(rect, self.CORNER_RADIUS, self.CORNER_RADIUS)

            # Header tint
            clip_path = QPainterPath()
            clip_path.addRoundedRect(rect, self.CORNER_RADIUS, self.CORNER_RADIUS)
            painter.setClipPath(clip_path)

            header_rect = QRectF(rect.left(), rect.top(), rect.width(), header_height)
            tint = QColor(accent_c); tint.setAlpha(55)
            painter.fillRect(header_rect, tint)

            painter.setClipping(False)
            painter.setPen(QPen(QColor(accent_c.red(), accent_c.green(), accent_c.blue(), 60), 1))
            painter.drawLine(int(rect.left()), int(rect.top() + header_height),
                             int(rect.right()), int(rect.top() + header_height))

            # Selection outer ring
            if self.isSelected():
                glow_c = QColor(Colors.NODE_BORDER_SELECTED); glow_c.setAlpha(80)
                painter.setPen(QPen(glow_c, 1.25))
                painter.setBrush(Qt.NoBrush)
                painter.drawRoundedRect(rect.adjusted(-2, -2, 2, 2),
                                        self.CORNER_RADIUS + 2, self.CORNER_RADIUS + 2)

        # === NEON EDGE — Ultra-dark body with vibrant category-coloured glow border ===
        elif style_mode == "neon":
            accent_hex = _node_accent()
            accent_c = QColor(accent_hex)

            # Glow shadow in category colour
            glow_c = QColor(accent_c); glow_c.setAlpha(55 if not self.isSelected() else 110)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(glow_c))
            painter.drawRoundedRect(rect.adjusted(-5, -3, 5, 6),
                                    self.CORNER_RADIUS + 5, self.CORNER_RADIUS + 5)

            # Status border colour
            border_c = QColor(accent_hex)
            border_w = 1.5
            if is_paused:
                border_c = QColor("#555555"); border_w = 1
            elif self.instance.status == NodeStatus.RUNNING:
                border_c = QColor(Colors.STATUS_RUNNING); border_w = 2
            elif self.instance.status == NodeStatus.SUCCESS:
                border_c = QColor(Colors.STATUS_SUCCESS); border_w = 2
            elif self.instance.status == NodeStatus.ERROR:
                border_c = QColor(Colors.STATUS_ERROR); border_w = 2
            elif self.instance.status == NodeStatus.SKIPPED:
                border_c = QColor("#484848"); border_w = 1

            if self.isSelected():
                border_c = border_c.lighter(140); border_w = self.SELECTION_BORDER_WIDTH

            # Body — neon uses a darker variant of the theme node background
            body_c = QColor(Colors.NODE_BACKGROUND).darker(130)
            if is_paused:
                body_c = body_c.darker(110)
            painter.setBrush(QBrush(body_c))
            painter.setPen(QPen(border_c, border_w))
            painter.drawRoundedRect(rect, self.CORNER_RADIUS, self.CORNER_RADIUS)

            # Header overlay + top accent bar
            clip_path = QPainterPath()
            clip_path.addRoundedRect(rect, self.CORNER_RADIUS, self.CORNER_RADIUS)
            painter.setClipPath(clip_path)

            header_rect = QRectF(rect.left(), rect.top(), rect.width(), header_height)
            overlay = QColor(accent_c); overlay.setAlpha(50)
            painter.fillRect(header_rect, overlay)

            painter.setClipping(False)
            painter.setPen(QPen(QColor(accent_c.red(), accent_c.green(), accent_c.blue(), 70), 1))
            painter.drawLine(int(rect.left()), int(rect.top() + header_height),
                             int(rect.right()), int(rect.top() + header_height))

        # === FROSTED — Glass-inspired with translucent layered fills ===
        elif style_mode == "frosted":
            cr = 10  # slightly larger corner radius for glassy feel
            accent_hex = _node_accent()
            accent_c = QColor(accent_hex)

            # Drop shadow
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(QColor(0, 0, 0, 80)))
            painter.drawRoundedRect(rect.adjusted(0, 4, 0, 4), cr, cr)

            # Body: subtle top-to-bottom gradient using theme node background
            _base = QColor(Colors.NODE_BACKGROUND)
            body_grad = QLinearGradient(rect.topLeft(), rect.bottomLeft())
            if is_paused:
                body_grad.setColorAt(0, _base.darker(110))
                body_grad.setColorAt(1, _base.darker(125))
            else:
                _top = _base.lighter(115)
                _top.setAlpha(240)
                body_grad.setColorAt(0, _top)
                body_grad.setColorAt(0.35, _base)
                body_grad.setColorAt(1, _base.darker(110))

            _accent_border = QColor(accent_c); _accent_border.setAlpha(110)
            border_c = _accent_border
            border_w = 1
            if self.isSelected():
                border_c = QColor(Colors.NODE_BORDER_SELECTED); border_w = self.SELECTION_BORDER_WIDTH
            if is_paused:
                border_c = QColor(255, 255, 255, 10)
            elif self.instance.status == NodeStatus.RUNNING:
                border_c = QColor(Colors.STATUS_RUNNING); border_w = 2
            elif self.instance.status == NodeStatus.SUCCESS:
                border_c = QColor(Colors.STATUS_SUCCESS); border_w = 2
            elif self.instance.status == NodeStatus.ERROR:
                border_c = QColor(Colors.STATUS_ERROR); border_w = 2
            elif self.instance.status == NodeStatus.SKIPPED:
                border_c = QColor(255, 255, 255, 8)

            painter.setBrush(QBrush(body_grad))
            painter.setPen(QPen(border_c, border_w))
            painter.drawRoundedRect(rect, cr, cr)

            # Glass rim — bright top highlight
            painter.setPen(QPen(QColor(255, 255, 255, 55), 1))
            painter.drawLine(int(rect.left() + cr), int(rect.top() + 1),
                             int(rect.right() - cr), int(rect.top() + 1))

            # Header tint
            clip_path = QPainterPath()
            clip_path.addRoundedRect(rect, cr, cr)
            painter.setClipPath(clip_path)

            header_rect = QRectF(rect.left(), rect.top(), rect.width(), header_height)
            hdr_tint = QColor(accent_c); hdr_tint.setAlpha(70 if not is_paused else 15)
            painter.fillRect(header_rect, hdr_tint)

            # Inner white sheen on header top half
            sheen = QLinearGradient(header_rect.topLeft(), header_rect.bottomLeft())
            sheen.setColorAt(0, QColor(255, 255, 255, 22))
            sheen.setColorAt(1, QColor(255, 255, 255, 0))
            painter.fillRect(header_rect, sheen)

            painter.setClipping(False)

            # Header separator
            painter.setPen(QPen(QColor(accent_c.red(), accent_c.green(), accent_c.blue(), 60), 1))
            painter.drawLine(int(rect.left()), int(rect.top() + header_height),
                             int(rect.right()), int(rect.top() + header_height))

            # Bottom-edge rim for depth
            painter.setPen(QPen(QColor(0, 0, 0, 60), 1))
            painter.drawLine(int(rect.left() + cr), int(rect.bottom() - 1),
                             int(rect.right() - cr), int(rect.bottom() - 1))

        # === Painted Editors (zero-widget, drawn directly) ===
        collapsed = self.instance.properties.get("_collapsed", "").lower() == "true"
        if not collapsed and self._painted_editors:
            editor_x = rect.left() + self.PADDING_HORIZONTAL
            editor_w = rect.width() - 2 * self.PADDING_HORIZONTAL
            # Start below title bar + editor section gap
            editor_y = rect.top() + self.PADDING_TOP + self.TITLE_HEIGHT + self.EDITOR_SECTION_HEIGHT
            for ped in self._painted_editors:
                editor_y += ped.paint(painter, editor_x, editor_y, editor_w) + 4

        # === Common Elements (all styles) ===
        
        # Custom highlight if configured (drawn outward so it doesn't overlap selection glow)
        highlight_color = self.instance.properties.get("_highlight_color", "")
        if highlight_color:
            try:
                c = QColor(highlight_color)
                if c.isValid():
                    outline_margin = 6  # outside selection glow (selection uses 3)
                    highlight_rect = rect.adjusted(-outline_margin, -outline_margin, outline_margin, outline_margin)
                    painter.setPen(QPen(c, 3, Qt.SolidLine))
                    painter.setBrush(Qt.NoBrush)
                    painter.drawRoundedRect(highlight_rect, self.CORNER_RADIUS + outline_margin - 1, self.CORNER_RADIUS + outline_margin - 1)
            except Exception:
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
        
        # Breakpoint icon for breakpoint nodes (draw before title)
        if self.instance.definition.type_name == "breakpoint":
            is_breakpoint_active = self.instance.properties.get("active", "true").lower() == "true"
            
            # Load breakpoint icon from cache
            import pathlib
            from PySide6.QtSvg import QSvgRenderer
            
            icon_name = "breakpoint_active.svg" if is_breakpoint_active else "breakpoint_inactive.svg"
            
            # Use module-level cache
            renderer = _icon_renderer_cache.get(icon_name)
            
            if renderer is None:
                # Load and cache if not present
                icons_dir = pathlib.Path(__file__).parent / "icons"
                icon_path = icons_dir / icon_name
                if icon_path.exists():
                    renderer = QSvgRenderer(str(icon_path))
                    if renderer.isValid():
                        _icon_renderer_cache[icon_name] = renderer
            
            if renderer:
                icon_size = 16
                icon_x = rect.right() - icon_size - 8
                icon_y = rect.top() + (header_height - icon_size) / 2
                icon_rect = QRectF(icon_x, icon_y, icon_size, icon_size)
                
                # Render SVG icon
                renderer.render(painter, icon_rect)
                
                # If active, add a subtle glow effect
                if is_breakpoint_active:
                    glow_rect = icon_rect.adjusted(-2, -2, 2, 2)
                    painter.setPen(QPen(QColor(255, 50, 50, 100), 1))
                    painter.setBrush(Qt.NoBrush)
                    painter.drawEllipse(glow_rect)
        
        # Title text
        title_color = QColor("#f0f0f0") if style_mode == "blender" else QColor(Colors.TEXT_PRIMARY)
        if is_paused:
            title_color = QColor("#999999")
        painter.setPen(title_color)
        font = QFont("Segoe UI", 10, QFont.Bold)
        painter.setFont(font)
        
        # Adjust title rect to make room for breakpoint icon
        title_left_padding = self.PADDING_HORIZONTAL
        title_right_padding = self.PADDING_HORIZONTAL
        if self.instance.definition.type_name == "breakpoint":
            title_right_padding = 26  # Make room for icon (16px icon + 8px margin + 2px spacing)
        
        title_rect = QRectF(
            rect.left() + title_left_padding,
            rect.top() + self.PADDING_TOP,
            rect.width() - title_left_padding - title_right_padding,
            self.TITLE_HEIGHT
        )
        display_name = self.instance.get_display_name()
        # Left-align title for Blender style, center for others
        align = Qt.AlignLeft | Qt.AlignVCenter if style_mode == "blender" else Qt.AlignCenter | Qt.AlignVCenter
        painter.drawText(title_rect, align | Qt.TextSingleLine, display_name)

        # "Parsing Script..." / parse-error overlay for python_code nodes
        if self.instance.definition.type_name == "python_code":
            parse_status = self.instance.properties.get("_parse_status", "")
            _hdr_h = self.TITLE_HEIGHT + self.PADDING_TOP  # safe fallback, always defined
            if parse_status == "parsing":
                overlay_rect = QRectF(rect.left() + 4, rect.top() + _hdr_h + 2,
                                      rect.width() - 8, 18)
                painter.setBrush(QBrush(QColor(30, 20, 0, 200)))
                painter.setPen(Qt.NoPen)
                painter.drawRoundedRect(overlay_rect, 3, 3)
                painter.setPen(QColor("#D4AF37"))
                painter.setFont(QFont("Segoe UI", 8))
                painter.drawText(overlay_rect, Qt.AlignCenter, "Parsing Script...")
            elif parse_status.startswith("error:"):
                overlay_rect = QRectF(rect.left() + 4, rect.top() + _hdr_h + 2,
                                      rect.width() - 8, 18)
                painter.setBrush(QBrush(QColor(60, 10, 10, 200)))
                painter.setPen(Qt.NoPen)
                painter.drawRoundedRect(overlay_rect, 3, 3)
                painter.setPen(QColor("#FF6B6B"))
                painter.setFont(QFont("Segoe UI", 8))
                painter.drawText(overlay_rect, Qt.AlignCenter, "Parse Error — check console")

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
        
        # Calculate actual editor height for port label positioning (same logic as _update_ports)
        collapsed = self.instance.properties.get("_collapsed", "").lower() == "true"
        total_editor_height = 0
        if not collapsed:
            # Painted editors (zero-widget)
            total_editor_height += self._total_painted_editor_height()
            # Proxy editors (legacy)
            for proxy in self._inline_editors.values():
                widget = proxy.widget()
                if widget:
                    widget_height = widget.height() if widget.height() > 0 else widget.sizeHint().height()
                    if widget_height > 0:
                        total_editor_height += max(widget_height, self.EDITOR_SPACING)
                    else:
                        total_editor_height += self.EDITOR_SPACING
        
        # Calculate port Y offset using actual editor height (mirrors _update_ports exactly)
        base_offset = self.PADDING_TOP + self.TITLE_HEIGHT + (0 if collapsed else self.EDITOR_SECTION_HEIGHT)
        if total_editor_height > 0:
            port_y_offset = base_offset + total_editor_height + 8 + self.TITLE_PORT_GAP
        else:
            port_y_offset = base_offset + self.TITLE_PORT_GAP
        
        # Input port labels (left side)
        for idx, (name, port) in enumerate(self.input_ports.items()):
            port_y = -self.height / 2 + port_y_offset + idx * self.PORT_SPACING
            label_rect = QRectF(
                -self.width / 2 + label_x_offset,
                port_y - label_height / 2,
                label_width,
                label_height
            )
            painter.drawText(label_rect, Qt.AlignLeft | Qt.AlignVCenter | Qt.TextSingleLine, name)
        
        # Output port labels (right side)
        for idx, (name, port) in enumerate(self.output_ports.items()):
            port_y = -self.height / 2 + port_y_offset + idx * self.PORT_SPACING
            label_rect = QRectF(
                self.PADDING_HORIZONTAL,
                port_y - label_height / 2,
                label_width,
                label_height
            )
            painter.drawText(label_rect, Qt.AlignRight | Qt.AlignVCenter | Qt.TextSingleLine, name)

    def _visual_scene_bounds(self) -> QRectF:
        """Scene bounds for the node and every embedded proxy/editor child."""
        local_bounds = self.boundingRect()
        child_bounds = self.childrenBoundingRect()
        if not child_bounds.isEmpty():
            local_bounds = local_bounds.united(child_bounds)
        return self.mapRectToScene(local_bounds).adjusted(-6, -6, 6, 6)

    def _invalidate_move_regions(self, proposed_position: QPointF) -> None:
        """Erase both old and future subtree pixels before Qt moves the item."""
        scene = self.scene()
        if not isinstance(scene, NodeGraphScene):
            return

        old_bounds = self._visual_scene_bounds()
        new_bounds = old_bounds.translated(proposed_position - self.pos())

        # QGraphicsProxyWidget descendants use the viewport backing store. Ask
        # each view to repaint the mapped rectangles explicitly; this closes a
        # long-standing Qt partial-update gap that leaves horizontal slices.
        needs_scene_regions = not scene.views()
        for view in scene.views():
            viewport = view.viewport()
            if viewport is None:
                continue
            if (
                view.viewportUpdateMode()
                == QGraphicsView.ViewportUpdateMode.FullViewportUpdate
            ):
                viewport.update()
                continue
            needs_scene_regions = True
            old_view_rect = view.mapFromScene(old_bounds).boundingRect().adjusted(-2, -2, 2, 2)
            new_view_rect = view.mapFromScene(new_bounds).boundingRect().adjusted(-2, -2, 2, 2)
            viewport.update(old_view_rect)
            viewport.update(new_view_rect)
        if needs_scene_regions:
            scene.invalidate(old_bounds, QGraphicsScene.SceneLayer.AllLayers)
            scene.invalidate(new_bounds, QGraphicsScene.SceneLayer.AllLayers)

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionChange:
            proposed_position = QPointF(value)
            # Snap to grid if the setting is enabled
            cm = get_global_config_manager()
            if cm is not None and cm.get_canvas_snap_to_grid():
                grid_size = 20
                proposed_position = QPointF(
                    round(proposed_position.x() / grid_size) * grid_size,
                    round(proposed_position.y() / grid_size) * grid_size,
                )
            scene = self.scene()
            if isinstance(scene, NodeGraphScene):
                proposed_position = scene.clamp_node_position(self, proposed_position)
            self._invalidate_move_regions(proposed_position)
            return proposed_position
        elif change == QGraphicsItem.ItemSceneHasChanged:
            # Item was added to or removed from scene
            if value:  # Added to scene
                from PySide6.QtCore import QTimer
                # Row limit slider needs scene.dataset_manager to cap max; recreate editors now that we have a scene
                if self.instance.definition.type_name == "dataset":
                    QTimer.singleShot(0, self.refresh_inline_editors)
                # Try to trigger analysis now that we're in the scene
                QTimer.singleShot(50, self._try_trigger_insights_analysis)
        elif change == QGraphicsItem.ItemPositionHasChanged:
            self.instance.position = (self.pos().x(), self.pos().y())
            scene = self.scene()
            if isinstance(scene, NodeGraphScene):
                # Update comment box bounds (this does NOT call refresh_connections anymore)
                scene._update_comment_boxes_for_node(self.instance.node_id)
                # Single deferred refresh of connections for THIS node only
                scene._schedule_connection_refresh(self.instance.node_id)
                scene.navigation_activity.emit()
            # Update insights panel position
            self._update_insights_panel_position()
        elif change == QGraphicsItem.GraphicsItemChange.ItemTransformHasChanged:
            # Node size/shape or transform changed (ItemGeometryHasChanged was removed in Qt6)
            scene = self.scene()
            if isinstance(scene, NodeGraphScene):
                scene._schedule_connection_refresh()
        return super().itemChange(change, value)

    def update_status(self, status: NodeStatus) -> None:
        """Update the visual status of the node."""
        self.instance.status = status
        if status == NodeStatus.ERROR and self.instance.error_message:
            self.setToolTip(self.instance.error_message)
        else:
            self.setToolTip("")
        self.update()
    
    def _get_breakpoint_icon_rect(self) -> Optional[QRectF]:
        """Get the breakpoint icon rectangle in local coordinates.
        
        Returns None if this is not a breakpoint node.
        The icon is positioned at the top-right of the node header.
        """
        if self.instance.definition.type_name != "breakpoint":
            return None
        
        # Icon positioning matches paint() method
        icon_size = 16
        rect = self.boundingRect()
        # Icon is at top-right of header with 8px margin
        icon_x = rect.right() - icon_size - 8
        icon_y = rect.top() + (self.TITLE_HEIGHT + self.PADDING_TOP - icon_size) / 2
        
        # Make hit area slightly larger for easier clicking
        padding = 4
        return QRectF(
            icon_x - padding,
            icon_y - padding,
            icon_size + padding * 2,
            icon_size + padding * 2
        )
    
    def _toggle_breakpoint(self) -> None:
        """Toggle the breakpoint active state and update visuals.
        
        This only toggles the active property - it does NOT refresh ports
        or disconnect any connections. The breakpoint node remains connected
        to the pipeline and can be toggled freely between active/inactive.
        """
        if self.instance.definition.type_name != "breakpoint":
            return
        
        # Toggle the active property
        current_active = self.instance.properties.get("active", "true").lower() == "true"
        new_active = not current_active
        self.instance.properties["active"] = "true" if new_active else "false"
        
        # Emit property changed to update properties panel and save state
        # Only emit the "active" property change, not a full property dict
        scene = self.scene()
        if isinstance(scene, NodeGraphScene):
            scene.properties_changed.emit(self.instance.node_id, {"active": self.instance.properties["active"]})
            scene.state_changed.emit()
        
        # Force visual update of this node only (repaints the icon)
        # Do NOT call refresh_inline_editors() as that can trigger unnecessary updates
        self.update()
    
    def _update_painted_editor_hover(self, pos: Optional[QPointF]) -> QRectF:
        """Update painted-editor hover and repaint only their opaque control area."""
        dirty_rect = QRectF()
        for ped in self._painted_editors:
            hovered = pos is not None and ped.hit_test(pos)
            if ped.set_hover(hovered):
                control_rect = getattr(ped, "_ctrl_rect", QRectF())
                if not control_rect.isEmpty():
                    dirty_rect = (
                        QRectF(control_rect)
                        if dirty_rect.isEmpty()
                        else dirty_rect.united(control_rect)
                    )
        if not dirty_rect.isEmpty():
            # Hover changes only the inline control. Repainting boundingRect()
            # here dirties the node's transparent PAINT_MARGIN; on Qt/Windows
            # MinimalViewportUpdate that exposed the right and bottom edges of
            # the dirty region as an L-shaped backing-store seam.
            scene = self.scene()
            if isinstance(scene, NodeGraphScene):
                scene.request_hover_repaint()
            self.update(dirty_rect.adjusted(-2, -2, 2, 2))
        return dirty_rect

    def hoverEnterEvent(self, event) -> None:
        """Paint one complete frame when the cursor crosses the node boundary."""
        scene = self.scene()
        if isinstance(scene, NodeGraphScene):
            # Request this before the base handler can queue its item-sized
            # dirty region. Bare node borders do not change editor hover state,
            # so the editor-only repaint path cannot cover this transition.
            scene.request_hover_repaint()
        super().hoverEnterEvent(event)

    def hoverMoveEvent(self, event) -> None:
        """Forward hover to painted editors for highlight feedback."""
        self._update_painted_editor_hover(event.pos())
        super().hoverMoveEvent(event)

    def hoverLeaveEvent(self, event) -> None:
        """Clear hover state on all painted editors."""
        scene = self.scene()
        if isinstance(scene, NodeGraphScene):
            scene.request_hover_repaint()
        self._update_painted_editor_hover(None)
        super().hoverLeaveEvent(event)

    def mousePressEvent(self, event) -> None:
        """Handle mouse press - check for breakpoint toggle, painted editors, and proxy widgets."""
        local_pos = event.pos()
        
        # Check if click is on breakpoint icon (left-click only)
        if event.button() == Qt.LeftButton:
            bp_rect = self._get_breakpoint_icon_rect()
            if bp_rect and bp_rect.contains(local_pos):
                self._toggle_breakpoint()
                event.accept()
                return

        # Check painted editors (zero-widget) before proxy widgets.
        # Skip when collapsed — editors are not painted and should not respond to clicks.
        _is_collapsed = self.instance.properties.get("_collapsed", "").lower() == "true"
        if event.button() == Qt.LeftButton and not _is_collapsed:
            for ped in self._painted_editors:
                if ped.handle_press(local_pos, self):
                    self._active_painted_editor = ped
                    # Disable caching during slider drag for smooth updates
                    self.setCacheMode(QGraphicsItem.NoCache)
                    self.update()
                    event.accept()
                    return

        # Check if click is on a proxy widget (inline editor)
        scene_pos = event.scenePos()
        for proxy in self._inline_editors.values():
            # Skip hidden editors (e.g. when node is collapsed)
            if not proxy.isVisible():
                continue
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

    def mouseMoveEvent(self, event) -> None:
        """Forward drag to active painted editor (slider scrub) or default node drag."""
        if self._active_painted_editor:
            if self._active_painted_editor.handle_move(event.pos(), self):
                self.update()
                event.accept()
                return
        if event.buttons() & Qt.LeftButton and not self._node_drag_repaint_active:
            scene = self.scene()
            if isinstance(scene, NodeGraphScene):
                for view in scene.views():
                    begin_drag = getattr(view, "begin_interactive_node_drag", None)
                    if callable(begin_drag):
                        begin_drag()
                self._node_drag_repaint_active = True
        super().mouseMoveEvent(event)
        if self._node_drag_repaint_active:
            scene = self.scene()
            if isinstance(scene, NodeGraphScene):
                for view in scene.views():
                    view.viewport().update()

    def mouseReleaseEvent(self, event) -> None:
        # Finish any active painted editor interaction (slider release)
        if self._active_painted_editor:
            self._active_painted_editor.handle_release(event.pos(), self)
            self._active_painted_editor = None
            # Nodes can contain QGraphicsProxyWidget controls. Device-coordinate
            # caching retains stale child-widget strips when the parent moves.
            self.setCacheMode(QGraphicsItem.NoCache)
            self.update()

        super().mouseReleaseEvent(event)
        # Final update of comment box bounds after node movement completes
        # This time we can update position since movement is complete
        scene = self.scene()
        if isinstance(scene, NodeGraphScene):
            # Refresh only wires attached to this node. A full graph refresh on
            # every release causes avoidable repaint spikes in large pipelines.
            scene.refresh_connections(dirty_node_ids={self.instance.node_id})
            for view in scene.views():
                if self._node_drag_repaint_active:
                    end_drag = getattr(view, "end_interactive_node_drag", None)
                    if callable(end_drag):
                        end_drag()
                cleanup = getattr(view, "refresh_after_node_drag", None)
                if callable(cleanup):
                    cleanup()
            self._node_drag_repaint_active = False
            
            for comment_box in scene._comment_boxes.values():
                if self.instance.node_id in comment_box.contained_nodes:
                    # Final update with position adjustment
                    comment_box.update_bounds(skip_position_update=False)
    
    def mouseDoubleClickEvent(self, event) -> None:
        """Handle double-click: ML collapse check first, then painted editors, then node-type actions."""
        local_pos = QPointF(event.pos())

        # ML nodes: header double-click always takes priority for collapse/expand.
        # Checked first so the header area can never accidentally open a text editor.
        if self._is_ml_node_collapse_allowed() and self._is_point_in_header(local_pos):
            collapsed = self.instance.properties.get("_collapsed", "").lower() == "true"
            self._set_collapsed(not collapsed)
            event.accept()
            return

        # Forward to painted editors only when the node is expanded.
        collapsed = self.instance.properties.get("_collapsed", "").lower() == "true"
        if not collapsed and hasattr(self, '_painted_editors') and self._painted_editors:
            for ped in self._painted_editors:
                if ped.handle_double_click(local_pos, self):
                    event.accept()
                    return

        if self.instance.definition.type_name == "dl_architecture":
            self._toggle_architecture_view()
            event.accept()
            return

        if self.instance.definition.type_name == "python_code":
            self._open_scripting_tab_for_node()
            event.accept()
            return
        
        # Default behavior for other nodes
        super().mouseDoubleClickEvent(event)
    
    def _convert_code_to_node(self) -> None:
        """Convert the python_code node's code into a registered SDK node."""
        from PySide6.QtWidgets import QMessageBox, QDialog, QVBoxLayout, QLabel, QLineEdit, QCheckBox, QDialogButtonBox
        
        # Get the code
        code = self.instance.properties.get("code", "")
        if not code or not code.strip():
            # No code written yet — silently return
            return
        
        # Get dynamic registry
        scene = self.scene()
        if not scene or not hasattr(scene, 'registry'):
            # Registry not accessible — silently return
            return
        
        registry = scene.registry
        
        if not dynamic_registry:
            # Create dynamic registry if it doesn't exist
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
    
    def _open_scripting_tab_for_node(self) -> None:
        """Open the in-app scripting tab for this python_code node."""
        try:
            view = self.scene().views()[0] if self.scene() and self.scene().views() else None
            main_window = view.window() if view else None
            if main_window is not None and hasattr(main_window, "_open_scripting_tab"):
                main_window._open_scripting_tab(node_instance=self.instance)
            else:
                # Fallback — no main window found
                self._open_external_code_editor()
        except Exception as exc:
            print(f"[ScriptingTab] Could not open scripting tab: {exc}")
            self._open_external_code_editor()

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
                self._emit_property_changed("code")
            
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
                        code = """# Mielin - Custom Python Code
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
                        self._emit_property_changed("code")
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
    CANVAS_WIDTH = 24000.0
    CANVAS_HEIGHT = 16000.0
    CANVAS_RECT = QRectF(
        -CANVAS_WIDTH / 2,
        -CANVAS_HEIGHT / 2,
        CANVAS_WIDTH,
        CANVAS_HEIGHT,
    )

    node_selected = Signal(object)
    connection_created = Signal(object)  # Emits Connection object
    state_changed = Signal()  # Emitted when state changes (for undo/redo)
    generate_pipeline_requested = Signal(str)  # Emits node_id for dataset nodes requesting pipeline generation
    properties_changed = Signal(str, dict)  # Emits (node_id, properties) when node properties change
    generate_graph_requested = Signal(str)  # Emits node_id for visualization nodes requesting graph generation
    navigation_activity = Signal()  # Node/map geometry changed; reveal the navigator.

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
        self._grid_tile_cache: Dict[Tuple[int, int, int, int], QPixmap] = {}

        # A generous but finite workspace keeps navigation and scrollbar maths
        # precise and prevents nodes from disappearing into unbounded space.
        self.setSceneRect(QRectF(self.CANVAS_RECT))
        self.setBackgroundBrush(QBrush(QColor(Colors.BACKGROUND_PRIMARY)))
        self.selectionChanged.connect(self._notify_selection)
        self._selection_toolbar_proxy: Optional[QGraphicsProxyWidget] = None
        
        # Connect property changes to auto-regenerate nodes from code
        self.properties_changed.connect(self._on_properties_changed)
    
    def set_undo_manager(self, undo_manager: UndoManager) -> None:
        """Set the undo manager for this scene."""
        self._undo_manager = undo_manager

    def request_hover_repaint(self) -> None:
        """Ask attached views for one complete frame after a hover transition."""
        for view in self.views():
            request_frame = getattr(view, "request_hover_repaint", None)
            if callable(request_frame):
                request_frame()

    def begin_connection_geometry_drag(self) -> None:
        """Keep complete frames active while a connection path changes shape."""
        for view in self.views():
            begin_drag = getattr(view, "begin_interactive_connection_drag", None)
            if callable(begin_drag):
                begin_drag()

    def end_connection_geometry_drag(self) -> None:
        """Restore optimized painting after connection geometry stops changing."""
        for view in self.views():
            end_drag = getattr(view, "end_interactive_connection_drag", None)
            if callable(end_drag):
                end_drag()
    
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
        """Draw modern grid background - supports infinite scrolling like Unreal Blueprints.

        Uses a cached texture tile instead of rebuilding and alpha-blending
        hundreds of viewport-spanning vector lines on every partial repaint.
        Respects performance mode to reduce CPU/GPU usage during training.
        """
        rect = rect.intersected(self.sceneRect())
        if rect.isEmpty():
            return
        background = QColor(Colors.BACKGROUND_PRIMARY)
        
        # Check user setting first - honour the "Show grid lines" toggle
        cm = get_global_config_manager()
        if cm is not None and not cm.get_canvas_show_grid():
            painter.fillRect(rect, background)
            return

        # Check performance mode - skip grid in minimal mode
        pm = get_performance_manager()
        if not pm.limits.enable_grid_lines:
            painter.fillRect(rect, background)
            return
        
        # Build the tile in an oversampled pixmap and map it back into scene
        # coordinates. Pen widths account for view scale so the grid remains
        # approximately one device pixel wide while zooming.
        grid_size = 40 if pm.is_training else 20
        minor_color = QColor(Colors.BORDER_LIGHT)
        minor_color.setAlpha(72)
        major_color = QColor(Colors.BORDER_LIGHT).lighter(125)
        major_color.setAlpha(138)

        raw_scale = max(abs(painter.worldTransform().m11()), 0.05)
        view_scale = max(round(raw_scale * 20) / 20, 0.05)
        cache_key = (
            grid_size,
            int(round(view_scale * 20)),
            int(background.rgba()),
            int(QColor(Colors.BORDER_LIGHT).rgba()),
        )
        tile = self._grid_tile_cache.get(cache_key)
        if tile is None:
            # Keep the cache bounded during long sessions with many zoom levels.
            if len(self._grid_tile_cache) >= 24:
                self._grid_tile_cache.clear()

            oversample = 4
            major_grid_size = grid_size * 5
            tile_extent = major_grid_size * oversample
            tile = QPixmap(tile_extent, tile_extent)
            tile.fill(background)

            tile_painter = QPainter(tile)
            tile_painter.setRenderHint(QPainter.Antialiasing, False)
            minor_pen = QPen(minor_color, oversample / view_scale)
            tile_painter.setPen(minor_pen)
            minor_step = grid_size * oversample
            for offset in range(0, tile_extent, minor_step):
                tile_painter.drawLine(offset, 0, offset, tile_extent)
                tile_painter.drawLine(0, offset, tile_extent, offset)

            major_pen = QPen(major_color, 1.25 * oversample / view_scale)
            tile_painter.setPen(major_pen)
            tile_painter.drawLine(0, 0, 0, tile_extent)
            tile_painter.drawLine(0, 0, tile_extent, 0)
            tile_painter.end()
            self._grid_tile_cache[cache_key] = tile

        brush = QBrush(tile)
        brush.setTransform(QTransform.fromScale(0.25, 0.25))
        painter.save()
        painter.setBrushOrigin(QPointF(0, 0))
        painter.fillRect(rect, brush)
        painter.restore()

    def _get_next_spawn_use_order(self, target_val: int) -> str:
        """Find the next available execution order for spawn_use to prevent collisions."""
        used_orders = set()
        for nid, inst in self.graph_model.nodes.items():
            if inst.definition.type_name == "spawn_use":
                try:
                    used_orders.add(int(inst.properties.get("exec_order", "2")))
                except ValueError:
                    pass
        while target_val in used_orders:
            target_val += 1
        return str(target_val)

    def clamp_node_position(self, item: NodeItem, position: QPointF) -> QPointF:
        """Keep a node's complete painted bounds inside the fixed canvas."""
        canvas = self.sceneRect()
        local_bounds = item.boundingRect()
        child_bounds = item.childrenBoundingRect()
        if not child_bounds.isEmpty():
            local_bounds = local_bounds.united(child_bounds)

        minimum_x = canvas.left() - local_bounds.left()
        maximum_x = canvas.right() - local_bounds.right()
        minimum_y = canvas.top() - local_bounds.top()
        maximum_y = canvas.bottom() - local_bounds.bottom()
        return QPointF(
            min(max(position.x(), minimum_x), maximum_x),
            min(max(position.y(), minimum_y), maximum_y),
        )

    def create_node(self, definition: NodeDefinition, position: QPointF, properties: Optional[Dict[str, str]] = None) -> NodeInstance:
        self._save_state()
        node_id = uuid.uuid4().hex
        
        props = dict(properties or {})
        if definition.type_name == "spawn_use":
            # Auto-assign an execution order to avoid collisions
            props["exec_order"] = self._get_next_spawn_use_order(int(props.get("exec_order", "2")))
            
        instance = NodeInstance(
            node_id=node_id,
            definition=definition,
            properties=props,
            position=(position.x(), position.y()),
        )
        self.graph_model.add_node(instance)
        item = NodeItem(instance)
        self.addItem(item)
        position = self.clamp_node_position(item, position)
        item.setPos(position)
        instance.position = (position.x(), position.y())
        self._node_items[node_id] = item
        self.navigation_activity.emit()
        
        # Spawn Use needs editor rebuild after being added to scene (scene is None during __init__)
        if definition.type_name == "spawn_use":
            item.refresh_inline_editors()
        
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
        if self._drag_connection is not None:
            self._clear_drag_connection()
        self.begin_connection_geometry_drag()
        self._drag_source_port = port_item
        try:
            self._drag_connection = ConnectionItem(port_item)
            self.addItem(self._drag_connection)
        except Exception:
            self._drag_connection = None
            self._drag_source_port = None
            self.end_connection_geometry_drag()
            raise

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
        had_drag_connection = self._drag_connection is not None
        if self._drag_connection:
            self.removeItem(self._drag_connection)
        self._drag_connection = None
        self._drag_source_port = None
        if had_drag_connection:
            self.end_connection_geometry_drag()

    def _finalize_connection(self, source_port: PortItem, target_port: PortItem) -> None:
        self._save_state()
        connection = Connection(
            source_node=source_port.node_item.instance.node_id,
            source_port=source_port.port_spec.name,
            target_node=target_port.node_item.instance.node_id,
            target_port=target_port.port_spec.name,
        )
        
        # Blender-style connections:
        # - One output can connect to multiple inputs
        # - One input can receive from multiple outputs (data will be merged/combined)
        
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

        
        # Refresh column dropdowns for target node (columns may now be available)
        # Refresh column dropdowns and inline editors (sliders range) for target node
        target_item = self._node_items.get(connection.target_node)
        if target_item:
            target_item._refresh_all_column_dropdowns()
            target_item.refresh_inline_editors()
            # Specifically update n_components slider max for feature_selection nodes
            if target_item.instance.definition.type_name == "feature_selection":
                target_item._update_n_components_slider_max()
        
        # Auto-propagate target_column from upstream to newly connected downstream nodes
        self._auto_propagate_target_on_connect(connection)
        
        # Refresh Architecture node's visualization when connected to Activation Config
        source_item = self._node_items.get(connection.source_node)
        if source_item and source_item.instance.definition.type_name == "dl_architecture":
            target_node = self.graph_model.nodes.get(connection.target_node)
            if target_node and target_node.definition.type_name == "dl_activation_config":
                # If Architecture is expanded, refresh to show input/output layers
                if source_item._arch_view_expanded:
                    source_item._toggle_architecture_view()  # Close
                    source_item._toggle_architecture_view()  # Reopen with dims from connection

    # ── Target Column Auto-Propagation ──────────────────────────────────

    def _find_upstream_target_column(self, node_id: str, visited: set = None) -> str:
        """Trace upstream from *node_id* to find the first set target_column.

        Walks backward through connections. Returns the first non-empty
        target_column value found on any upstream node, or empty string.
        """
        if visited is None:
            visited = set()
        if node_id in visited:
            return ""
        visited.add(node_id)

        node = self.graph_model.nodes.get(node_id)
        if not node:
            return ""

        # Check if this node itself has a set target_column
        schema = PROPERTY_SCHEMAS.get(node.definition.type_name, {})
        if "target_column" in schema:
            target = node.properties.get("target_column", "")
            if target and target.strip():
                return target

        # Trace upstream through all incoming connections
        for conn in self.graph_model.connections:
            if conn.target_node == node_id:
                result = self._find_upstream_target_column(conn.source_node, visited)
                if result:
                    return result
        return ""

    def _propagate_target_column_downstream(
        self, from_node_id: str, target_value: str, visited: set = None
    ) -> None:
        """Propagate *target_value* to all downstream nodes that accept target_column.

        Only fills nodes whose target_column is empty or was previously
        auto-propagated (i.e. never overrides a user-set value).
        Recursively follows connections through the entire downstream graph.
        """
        if visited is None:
            visited = set()
        if from_node_id in visited:
            return
        visited.add(from_node_id)

        for conn in self.graph_model.connections:
            if conn.source_node != from_node_id:
                continue
            downstream_id = conn.target_node
            if downstream_id in visited:
                continue

            downstream_node = self.graph_model.nodes.get(downstream_id)
            if not downstream_node:
                continue

            schema = PROPERTY_SCHEMAS.get(downstream_node.definition.type_name, {})
            if "target_column" in schema:
                current = downstream_node.properties.get("target_column", "")
                was_auto = (
                    downstream_node.properties.get("_target_auto_propagated", "false")
                    == "true"
                )
                if not current or not current.strip() or was_auto:
                    downstream_node.properties["target_column"] = target_value
                    downstream_node.properties["_target_auto_propagated"] = "true"

                    node_item = self._node_items.get(downstream_id)
                    if node_item:
                        node_item.refresh_inline_editors()

            # Continue propagating regardless (pass through intermediate nodes)
            self._propagate_target_column_downstream(
                downstream_id, target_value, visited
            )

    def _auto_propagate_target_on_connect(self, connection) -> None:
        """Called after a new connection is created.

        Looks upstream from the *source* side to find a target_column value,
        then pushes it to the target node and all its downstream dependents.
        """
        upstream_target = self._find_upstream_target_column(connection.source_node)
        if not upstream_target:
            return

        target_node = self.graph_model.nodes.get(connection.target_node)
        if not target_node:
            return

        schema = PROPERTY_SCHEMAS.get(target_node.definition.type_name, {})
        if "target_column" in schema:
            current = target_node.properties.get("target_column", "")
            was_auto = (
                target_node.properties.get("_target_auto_propagated", "false")
                == "true"
            )
            if not current or not current.strip() or was_auto:
                target_node.properties["target_column"] = upstream_target
                target_node.properties["_target_auto_propagated"] = "true"

                node_item = self._node_items.get(connection.target_node)
                if node_item:
                    node_item.refresh_inline_editors()

        # Also propagate further downstream from the target node
        self._propagate_target_column_downstream(
            connection.target_node, upstream_target
        )

    def _schedule_connection_refresh(self, node_id: str = None) -> None:
        """Schedule a deferred connection refresh to coalesce rapid calls.
        
        Multiple node movements within the same frame only trigger one refresh.
        
        Args:
            node_id: If given, only refresh connections attached to this node.
                     If None, refresh all connections (full refresh).
        """
        if not hasattr(self, '_conn_refresh_timer'):
            self._conn_refresh_timer = QTimer()
            self._conn_refresh_timer.setSingleShot(True)
            self._conn_refresh_timer.setInterval(0)  # Process on next event loop tick
            self._conn_refresh_timer.timeout.connect(self._do_connection_refresh)
            self._dirty_node_ids: set = set()
            self._full_refresh_requested = False
        
        if node_id is None:
            self._full_refresh_requested = True
        else:
            self._dirty_node_ids.add(node_id)
        
        if not self._conn_refresh_timer.isActive():
            self._conn_refresh_timer.start()

    def _do_connection_refresh(self) -> None:
        """Execute the actual connection refresh (called by deferred timer)."""
        if self._full_refresh_requested:
            self._full_refresh_requested = False
            self._dirty_node_ids.clear()
            self.refresh_connections()
        else:
            dirty = self._dirty_node_ids.copy()
            self._dirty_node_ids.clear()
            self.refresh_connections(dirty_node_ids=dirty)

    def refresh_connections(self, dirty_node_ids: set = None) -> None:
        """Refresh connection items, preserving joints and avoiding interference with active drags.
        
        This method ensures connections update their paths when ports move (e.g., when node UI adjusts).
        It also updates port references if ports were recreated.
        
        Args:
            dirty_node_ids: If given, only refresh connections attached to these nodes.
                           If None, refresh all connections.
        """
        for key, item in list(self._connection_items.items()):
            source_node_id, source_port_name, target_node_id, target_port_name = key
            
            # If we have a dirty set, skip connections not involving dirty nodes
            if dirty_node_ids is not None:
                if source_node_id not in dirty_node_ids and target_node_id not in dirty_node_ids:
                    continue
            
            # Skip if this connection item is currently being dragged (preserve drag state)
            if item._dragging_joint_index is not None:
                continue
            
            # Update port references if ports were recreated (e.g., after _update_ports)
            source_node_item = self._node_items.get(source_node_id)
            target_node_item = self._node_items.get(target_node_id)
            
            if source_node_item and target_node_item:
                # Get current port references (ports may have been recreated)
                new_source_port = source_node_item.output_ports.get(source_port_name)
                new_target_port = target_node_item.input_ports.get(target_port_name)
                
                # Update port references if they changed (ports were recreated)
                if new_source_port and new_source_port != item.source_port:
                    item.source_port = new_source_port
                if new_target_port and new_target_port != item.target_port:
                    item.target_port = new_target_port
            
            # Only update the path geometry — don't reload joints from model during
            # interactive movement (joints haven't changed, only positions have).
            item.update_path()

    def select_all_nodes(self) -> None:
        """Select all nodes on the canvas."""
        for item in self._node_items.values():
            item.setSelected(True)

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

        
        for key in to_remove:
            self._connection_items.pop(key, None)
        
        self.graph_model.connections = [
            c for c in self.graph_model.connections 
            if c.source_node != node_id and c.target_node != node_id
        ]
        
        # Refresh affected nodes
        nodes_to_refresh = {node_id}
        for key in to_remove:
            # key format: (source_node, source_port, target_node, target_port)
            nodes_to_refresh.add(key[2]) # Add target node
            
        for nid in nodes_to_refresh:
            item = self._node_items.get(nid)
            if item:
                item._refresh_all_column_dropdowns()
                item.refresh_inline_editors()
                
        self.refresh_connections()
    
    def _duplicate_node(self, node_id: str) -> None:
        """Duplicate a node with its properties."""
        node = self.graph_model.nodes.get(node_id)
        if not node:
            return
        
        self._save_state()
        
        # Create new node instance with same properties
        new_node_id = uuid.uuid4().hex  # Use same format as create_node
        
        props = dict(node.properties)
        if node.definition.type_name == "spawn_use":
            props["exec_order"] = self._get_next_spawn_use_order(int(props.get("exec_order", "2")))
            
        new_node = NodeInstance(
            node_id=new_node_id,
            definition=node.definition,
            properties=props,  # Copy properties
            position=(node.position[0] + 50, node.position[1] + 50),  # Offset position
            status=NodeStatus.IDLE,
        )
        
        self.graph_model.add_node(new_node)
        item = NodeItem(new_node)
        item.setPos(QPointF(new_node.position[0], new_node.position[1]))
        self.addItem(item)
        self._node_items[new_node_id] = item
        
        if new_node.definition.type_name == "spawn_use":
            item.refresh_inline_editors()
        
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
        
        from .color_picker import ModernColorDialog
        color = ModernColorDialog.getColor(initial_color, None, "Select Highlight Color")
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
            
            props = dict(node.properties)
            if node.definition.type_name == "spawn_use":
                props["exec_order"] = self._get_next_spawn_use_order(int(props.get("exec_order", "2")))
                
            new_node = NodeInstance(
                node_id=new_node_id,
                definition=node.definition,
                properties=props,  # Copy properties
                position=(node.position[0] + 50, node.position[1] + 50),  # Offset position
                status=NodeStatus.IDLE,
            )
            
            self.graph_model.add_node(new_node)
            item = NodeItem(new_node)
            item.setPos(QPointF(new_node.position[0], new_node.position[1]))
            self.addItem(item)
            self._node_items[new_node_id] = item
            
            if new_node.definition.type_name == "spawn_use":
                item.refresh_inline_editors()
                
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
        self.navigation_activity.emit()

    # Number of nodes added per event-loop tick during incremental loading.
    # Lower = more responsive UI; higher = faster total load time.
    _RENDER_BATCH_SIZE = 40

    def set_graph_model(self, graph: GraphModel) -> None:
        """Set the graph model and rebuild the scene.

        Small graphs (≤ _RENDER_BATCH_SIZE nodes) are loaded synchronously.
        Larger graphs are loaded incrementally — one batch per event-loop tick —
        so the UI stays responsive and does not freeze during startup or tab
        activation with large workflows.
        """
        self.clear()
        self._node_items.clear()
        self._connection_items.clear()
        self._comment_boxes.clear()
        self.graph_model = graph
        self.navigation_activity.emit()

        nodes = list(graph.nodes.values())
        if len(nodes) <= self._RENDER_BATCH_SIZE:
            # Fast synchronous path for typical graphs
            self._add_node_items(nodes)
            self._add_comment_box_items()
            self._add_connection_items()
        else:
            # Incremental path: keeps event loop alive between batches
            self._start_incremental_load(nodes)

    def _add_node_items(self, nodes: list) -> None:
        """Add a list of NodeItems to the scene and refresh spawn_use editors."""
        for node in nodes:
            item = NodeItem(node)
            item.setPos(QPointF(node.position[0], node.position[1]))
            self.addItem(item)
            self._node_items[node.node_id] = item
        for node_id, item in self._node_items.items():
            if item.instance.definition.type_name == "spawn_use":
                item.refresh_inline_editors()

    def _add_comment_box_items(self) -> None:
        """Add CommentBoxItems for the current graph_model to the scene."""
        for comment_id, comment_data in self.graph_model.comment_boxes.items():
            color_hex = comment_data.get("color", "#6496FF")
            color = QColor(color_hex)
            color.setAlpha(30)
            comment_box = CommentBoxItem(
                comment_id,
                comment_data.get("name", "Comment"),
                color,
            )
            position = comment_data.get("position", (0.0, 0.0))
            pos = QPointF(position[0], position[1])
            comment_box.setPos(pos)
            comment_box._last_position = pos
            for node_id in comment_data.get("node_ids", []):
                comment_box.add_node(node_id)
            self.addItem(comment_box)
            self._comment_boxes[comment_id] = comment_box
        for comment_box in self._comment_boxes.values():
            comment_box.update_bounds()

    def _add_connection_items(self) -> None:
        """Add ConnectionItems for the current graph_model to the scene."""
        for conn in self.graph_model.connections:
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

    def _start_incremental_load(self, nodes: list) -> None:
        """Load a large graph in batches, yielding to the event loop between each."""
        batch_size = self._RENDER_BATCH_SIZE
        batches = [nodes[i:i + batch_size] for i in range(0, len(nodes), batch_size)]

        def _load_batch(idx: int) -> None:
            if idx < len(batches):
                for node in batches[idx]:
                    item = NodeItem(node)
                    item.setPos(QPointF(node.position[0], node.position[1]))
                    self.addItem(item)
                    self._node_items[node.node_id] = item
                QTimer.singleShot(0, lambda i=idx: _load_batch(i + 1))
            else:
                # All nodes rendered — wire up spawn_use, comments, and connections
                for item in self._node_items.values():
                    if item.instance.definition.type_name == "spawn_use":
                        item.refresh_inline_editors()
                self._add_comment_box_items()
                self._add_connection_items()

        _load_batch(0)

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
        
        # For dl_activation_config, refresh connected Architecture nodes' visualization
        if node.definition.type_name == "dl_activation_config":
            self._refresh_connected_architecture_nodes(node_id)
        
        # For dl_architecture, refresh the visualization if expanded
        if node.definition.type_name == "dl_architecture":
            node_item = self._node_items.get(node_id)
            if node_item and node_item._arch_view_expanded:
                # Re-toggle to refresh the view with updated layers
                node_item._toggle_architecture_view()  # Close
                node_item._toggle_architecture_view()  # Reopen with new dims

    def _refresh_connected_architecture_nodes(self, activation_config_id: str) -> None:
        """Refresh Architecture nodes connected to an Activation Config node."""
        # Find Architecture nodes connected to this Activation Config
        for conn in self.graph_model.connections:
            if conn.target_node == activation_config_id and conn.target_port == "architecture":
                source_node = self.graph_model.nodes.get(conn.source_node)
                if source_node and source_node.definition.type_name == "dl_architecture":
                    arch_item = self._node_items.get(conn.source_node)
                    if arch_item and arch_item._arch_view_expanded:
                        # Re-toggle to refresh the view
                        arch_item._toggle_architecture_view()  # Close
                        arch_item._toggle_architecture_view()  # Reopen with new dims
    
    def _update_python_code_node(self, node_id: str, code: str) -> None:
        """Update a python_code node based on code analysis (in-place transformation)."""
        # Custom node updates are handled by the CustomNodeEngine via the scripting tab.
        # This stub is intentionally a no-op for direct property-change triggers.
        return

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
        
        from .color_picker import ModernColorDialog
        color = ModernColorDialog.getColor(dialog_color, None, "Select Comment Box Color")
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
        """Update all comment boxes that contain this node (called during and after movement).
        
        NOTE: This no longer calls refresh_connections() — the caller is responsible
        for scheduling a single connection refresh after all updates are done.
        
        During active dragging this is a lightweight check; the expensive
        update_bounds() is skipped because comment boxes should NOT resize
        on every pixel of movement — they only need to adjust when the drag
        finishes (handled by mouseReleaseEvent).
        """
        # During interactive movement, skip expensive bound recalculations.
        # Comment boxes will adjust when the drag ends.
        pass



class NavigationSpeedWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        
        self.layout = QHBoxLayout(self)
        self.layout.setContentsMargins(10, 5, 10, 5)
        
        self.label = QLabel("Navigation Speed: 1.0")
        self.label.setStyleSheet("""
            QLabel {
                color: rgba(255, 255, 255, 0.9);
                font-family: "Segoe UI", sans-serif;
                font-size: 14px;
                font-weight: bold;
                background-color: rgba(20, 20, 20, 180);
                border-radius: 6px;
                padding: 6px 12px;
                border: 1px solid rgba(255, 255, 255, 0.1);
            }
        """)
        self.layout.addWidget(self.label)
        
        # Opacity effect for fading
        self.opacity_effect = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(self.opacity_effect)
        
        self.fade_anim = QPropertyAnimation(self.opacity_effect, b"opacity")
        self.fade_anim.setDuration(800)
        self.fade_anim.setEasingCurve(QEasingCurve.OutQuad)
        self.fade_anim.finished.connect(self.hide)
        
        self.hide()
        
    def show_speed(self, speed):
        self.label.setText(f"Navigation Speed: {speed:.1f}")
        self.label.adjustSize()
        self.adjustSize()
        
        self.show()
        self.opacity_effect.setOpacity(1.0)
        if self.fade_anim.state() == QPropertyAnimation.Running:
            self.fade_anim.stop()
        
        # Fade out after a delay
        QTimer.singleShot(1500, self.start_fade_out)
        
    def start_fade_out(self):
        self.fade_anim.setStartValue(1.0)
        self.fade_anim.setEndValue(0.0)
        self.fade_anim.start()


class CanvasNavigator(QWidget):
    """Transient, interactive overview of the graph and current viewport."""

    FADE_DURATION_MS = 420
    ASPECT_RATIO = 0.62
    MAX_REPAINT_FPS = 30

    def __init__(self, view: "NodeGraphView") -> None:
        # Keep this as view chrome, outside the scrolling viewport and all
        # scene transforms. It must never share coordinates with graph items.
        super().__init__(view)
        self._view = view
        self._enabled = True
        self._persistent = False
        self._hide_delay_ms = 3000
        self._dragging = False
        self._last_scene_rect = QRectF()
        self._last_map_rect = QRectF()

        self.setAccessibleName("Canvas navigator")
        self.setAccessibleDescription(
            "Overview of node positions and the currently visible canvas area"
        )
        self.setToolTip("Click or drag to move around the canvas")
        self.setCursor(Qt.OpenHandCursor)
        self.setMouseTracking(True)

        self._opacity = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(self._opacity)
        self._fade = QPropertyAnimation(self._opacity, b"opacity", self)
        self._fade.setDuration(self.FADE_DURATION_MS)
        self._fade.setEasingCurve(QEasingCurve.OutCubic)
        self._fade.finished.connect(self._finish_fade)

        self._idle_timer = QTimer(self)
        self._idle_timer.setSingleShot(True)
        self._idle_timer.timeout.connect(self._start_fade)

        self._repaint_timer = QTimer(self)
        self._repaint_timer.setSingleShot(True)
        self._repaint_timer.setInterval(round(1000 / self.MAX_REPAINT_FPS))
        self._repaint_timer.timeout.connect(self.update)

        self.refresh_preferences(initial=True)

    def request_repaint(self, *_args) -> None:
        """Coalesce rapid scene changes into at most 30 map paints per second."""
        if not self._enabled or (self.isHidden() and not self._persistent):
            return
        if not self._repaint_timer.isActive():
            self._repaint_timer.start()

    def refresh_preferences(self, initial: bool = False) -> None:
        cm = get_global_config_manager()
        self._enabled = cm.get_canvas_navigator_enabled() if cm is not None else True
        self._persistent = cm.get_canvas_navigator_persistent() if cm is not None else False
        width = cm.get_canvas_navigator_width() if cm is not None else 220
        delay = cm.get_canvas_navigator_hide_delay() if cm is not None else 3
        self._hide_delay_ms = delay * 1000
        self.setFixedSize(width, max(100, round(width * self.ASPECT_RATIO)))

        self._idle_timer.stop()
        self._fade.stop()
        if not self._enabled:
            self.hide()
        elif self._persistent:
            self._opacity.setOpacity(1.0)
            self.show()
            self.raise_()
        elif initial:
            self.hide()
        else:
            self.reveal()
        self.request_repaint()

    def reveal(self) -> None:
        if not self._enabled:
            return
        self._fade.stop()
        self._opacity.setOpacity(1.0)
        self.show()
        self.raise_()
        self.request_repaint()
        if self._persistent:
            self._idle_timer.stop()
        else:
            self._idle_timer.start(self._hide_delay_ms)

    def _start_fade(self) -> None:
        if not self._enabled or self._persistent or self._dragging:
            return
        self._fade.stop()
        self._fade.setStartValue(self._opacity.opacity())
        self._fade.setEndValue(0.0)
        self._fade.start()

    def _finish_fade(self) -> None:
        if not self._persistent and self._opacity.opacity() <= 0.01:
            self.hide()

    def enterEvent(self, event) -> None:
        if self._enabled:
            self._idle_timer.stop()
            self._fade.stop()
            self._opacity.setOpacity(1.0)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        if self._enabled and not self._persistent and not self._dragging:
            self._idle_timer.start(self._hide_delay_ms)
        super().leaveEvent(event)

    def _visible_scene_rect(self) -> QRectF:
        return self._view.mapToScene(self._view.viewport().rect()).boundingRect()

    def _scene_bounds(self) -> QRectF:
        scene = self._view.scene()
        bounds = self._visible_scene_rect()
        if isinstance(scene, NodeGraphScene):
            for node in scene._node_items.values():
                bounds = bounds.united(node.sceneBoundingRect())

        width = max(bounds.width(), 320.0)
        height = max(bounds.height(), 220.0)
        center = bounds.center()
        bounds = QRectF(
            center.x() - width / 2,
            center.y() - height / 2,
            width,
            height,
        )
        pad_x = max(40.0, bounds.width() * 0.08)
        pad_y = max(40.0, bounds.height() * 0.08)
        return bounds.adjusted(-pad_x, -pad_y, pad_x, pad_y)

    def _mapping_rect(self, scene_rect: QRectF) -> QRectF:
        available = QRectF(self.rect()).adjusted(10, 10, -10, -10)
        if scene_rect.width() <= 0 or scene_rect.height() <= 0:
            return available
        scale = min(
            available.width() / scene_rect.width(),
            available.height() / scene_rect.height(),
        )
        width = scene_rect.width() * scale
        height = scene_rect.height() * scale
        return QRectF(
            available.center().x() - width / 2,
            available.center().y() - height / 2,
            width,
            height,
        )

    @staticmethod
    def _map_point(point: QPointF, scene_rect: QRectF, map_rect: QRectF) -> QPointF:
        if scene_rect.width() <= 0 or scene_rect.height() <= 0:
            return map_rect.center()
        return QPointF(
            map_rect.left()
            + ((point.x() - scene_rect.left()) / scene_rect.width()) * map_rect.width(),
            map_rect.top()
            + ((point.y() - scene_rect.top()) / scene_rect.height()) * map_rect.height(),
        )

    def _map_scene_rect(
        self, rect: QRectF, scene_rect: QRectF, map_rect: QRectF
    ) -> QRectF:
        top_left = self._map_point(rect.topLeft(), scene_rect, map_rect)
        bottom_right = self._map_point(rect.bottomRight(), scene_rect, map_rect)
        return QRectF(top_left, bottom_right).normalized()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        panel = QRectF(self.rect()).adjusted(0.75, 0.75, -0.75, -0.75)
        panel_color = QColor(Colors.BACKGROUND_SECONDARY)
        panel_color.setAlpha(238)
        border_color = QColor(Colors.BORDER_MEDIUM)
        border_color.setAlpha(205)
        painter.setPen(QPen(border_color, 1))
        painter.setBrush(panel_color)
        painter.drawRoundedRect(panel, 7, 7)

        scene = self._view.scene()
        scene_rect = self._scene_bounds()
        map_rect = self._mapping_rect(scene_rect)
        self._last_scene_rect = scene_rect
        self._last_map_rect = map_rect

        if not isinstance(scene, NodeGraphScene):
            return

        connection_pen = QPen(QColor(Colors.CONNECTION_NORMAL), 1)
        connection_pen.setCosmetic(True)
        connection_color = connection_pen.color()
        connection_color.setAlpha(105)
        connection_pen.setColor(connection_color)
        painter.setPen(connection_pen)
        for connection in scene.graph_model.connections:
            source = scene._node_items.get(connection.source_node)
            target = scene._node_items.get(connection.target_node)
            if source is None or target is None:
                continue
            painter.drawLine(
                self._map_point(source.sceneBoundingRect().center(), scene_rect, map_rect),
                self._map_point(target.sceneBoundingRect().center(), scene_rect, map_rect),
            )

        for node in scene._node_items.values():
            node_rect = self._map_scene_rect(node.sceneBoundingRect(), scene_rect, map_rect)
            if node_rect.width() < 5:
                node_rect.setLeft(node_rect.center().x() - 2.5)
                node_rect.setRight(node_rect.center().x() + 2.5)
            if node_rect.height() < 4:
                node_rect.setTop(node_rect.center().y() - 2)
                node_rect.setBottom(node_rect.center().y() + 2)

            category = node.instance.definition.category
            node_color = QColor(CATEGORY_COLORS.get(category, DEFAULT_CATEGORY_COLOR))
            node_color.setAlpha(220)
            if node.isSelected():
                selection_pen = QPen(QColor(Colors.NODE_BORDER_SELECTED), 1.4)
                selection_pen.setCosmetic(True)
                painter.setPen(selection_pen)
            else:
                painter.setPen(Qt.NoPen)
            painter.setBrush(node_color)
            painter.drawRoundedRect(node_rect, 1.5, 1.5)

        viewport_rect = self._map_scene_rect(
            self._visible_scene_rect(), scene_rect, map_rect
        ).intersected(map_rect)
        viewport_fill = QColor(Colors.ACCENT_PRIMARY)
        viewport_fill.setAlpha(28)
        viewport_border = QColor(Colors.ACCENT_PRIMARY)
        viewport_border.setAlpha(230)
        viewport_pen = QPen(viewport_border, 1.35)
        viewport_pen.setCosmetic(True)
        painter.setPen(viewport_pen)
        painter.setBrush(viewport_fill)
        painter.drawRoundedRect(viewport_rect, 2.5, 2.5)

        if not scene._node_items:
            painter.setPen(QColor(Colors.TEXT_DISABLED))
            empty_font = QFont(self.font())
            empty_font.setPixelSize(10)
            painter.setFont(empty_font)
            painter.drawText(map_rect, Qt.AlignCenter, "No nodes yet")

    def _navigate_to(self, position: QPointF) -> None:
        if not self._last_map_rect.contains(position):
            return
        scene_rect = self._last_scene_rect
        map_rect = self._last_map_rect
        x_fraction = (position.x() - map_rect.left()) / max(1.0, map_rect.width())
        y_fraction = (position.y() - map_rect.top()) / max(1.0, map_rect.height())
        self._view.centerOn(
            scene_rect.left() + x_fraction * scene_rect.width(),
            scene_rect.top() + y_fraction * scene_rect.height(),
        )
        self.reveal()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._dragging = True
            self.setCursor(Qt.ClosedHandCursor)
            self._navigate_to(event.position())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._dragging and (event.buttons() & Qt.LeftButton):
            self._navigate_to(event.position())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self._dragging:
            self._dragging = False
            self.setCursor(Qt.OpenHandCursor)
            if not self._persistent:
                self._idle_timer.start(self._hide_delay_ms)
            event.accept()
            return
        super().mouseReleaseEvent(event)


class NodeGraphView(QGraphicsView):
    node_drop_requested = Signal(str, dict, QPointF)
    right_clicked = Signal(QPointF)  # Emits scene position on right click
    background_clicked = Signal()  # Emitted when clicking on empty background

    def __init__(self, scene: NodeGraphScene) -> None:
        super().__init__(scene)
        # ConnectionItem explicitly invalidates its old and new stroked paths.
        # MinimalViewportUpdate therefore repaints small dirty regions instead
        # of merging distant moving wires into one expensive canvas-sized box.
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.MinimalViewportUpdate)
        self._interactive_node_drag_depth = 0
        self._interactive_connection_drag_depth = 0
        self._interactive_pointer_gesture_depth = 0
        self._pre_drag_viewport_update_mode = self.viewportUpdateMode()
        self._pre_connection_drag_viewport_update_mode = self.viewportUpdateMode()
        self._pre_pointer_viewport_update_mode = self.viewportUpdateMode()
        self._hover_full_frame_pending = False
        self._pre_hover_viewport_update_mode = self.viewportUpdateMode()
        # Do NOT use CacheBackground — Qt caches the view's background brush (solid colour)
        # and skips calling NodeGraphScene.drawBackground, so the grid would never render.
        self.setCacheMode(QGraphicsView.CacheModeFlag.CacheNone)
        self.setDragMode(QGraphicsView.RubberBandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        # Modern dark grid background
        self.setBackgroundBrush(QColor(Colors.BACKGROUND_PRIMARY))
        self.setRenderHint(QPainter.Antialiasing, True)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setAcceptDrops(True)
        
        # Ensure proper focus and event handling for joints and connections
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)  # Enable mouse tracking for better joint interaction
        
        # Ensure viewport is set up correctly for dropdown popups and mouse events
        if self.viewport():
            self.viewport().setAttribute(Qt.WA_AcceptTouchEvents, False)
            # Ensure viewport can receive mouse events properly
            self.viewport().setMouseTracking(True)
        
        self._panning = False
        self._last_pan_pos = QPoint()
        self._right_click_drag_start = None
        self._right_click_drag_active = False
        self._right_click_rubber_band = None
        
        # Pan throttling for performance
        self._last_pan_time = 0.0
        
        # Enable smooth scrolling and ensure scrollbars are always available
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        
        # Center the view on origin (0, 0) initially
        self.centerOn(0, 0)

        # Navigation speed control
        self._camera_speed = 1.0
        self._speed_overlay = NavigationSpeedWidget(self)
        self._speed_overlay.hide()  # Ensure hidden initially

        self._navigator = CanvasNavigator(self)
        scene.navigation_activity.connect(self._on_navigation_activity)
        scene.changed.connect(self._navigator.request_repaint)
        self.horizontalScrollBar().valueChanged.connect(self._on_navigation_activity)
        self.verticalScrollBar().valueChanged.connect(self._on_navigation_activity)
        self.horizontalScrollBar().rangeChanged.connect(
            lambda _minimum, _maximum: self._position_overlays()
        )
        self.verticalScrollBar().rangeChanged.connect(
            lambda _minimum, _maximum: self._position_overlays()
        )
        self.refresh_canvas_preferences(initial=True)
        self._position_overlays()

    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:
        """Paint the scene background through the active view paint path."""
        scene = self.scene()
        if isinstance(scene, NodeGraphScene):
            scene.drawBackground(painter, rect)
            return
        super().drawBackground(painter, rect)

    def refresh_canvas_preferences(self, initial: bool = False) -> None:
        cm = get_global_config_manager()
        antialiasing = cm.get_canvas_antialiasing() if cm is not None else True
        self.setRenderHint(QPainter.Antialiasing, antialiasing)
        self.setBackgroundBrush(QColor(Colors.BACKGROUND_PRIMARY))
        if hasattr(self, "_navigator"):
            self._navigator.refresh_preferences(initial=initial)
        self._position_overlays()
        scene = self.scene()
        if scene is not None:
            scene.invalidate(scene.sceneRect())
        self.viewport().update()

    def refresh_after_node_drag(self) -> None:
        """Perform one final backing-store cleanup after an interactive move."""
        # Movement uses targeted old/new subtree invalidation for speed. A
        # single full viewport update on release guarantees that any native
        # child-widget pixels coalesced by Windows/Qt are removed immediately.
        self.viewport().update()
        if hasattr(self, "_navigator"):
            self._navigator.request_repaint()

    def request_hover_repaint(self) -> None:
        """Coalesce hover invalidations into one seam-free complete frame."""
        if (
            self._interactive_node_drag_depth > 0
            or self._interactive_connection_drag_depth > 0
            or self._interactive_pointer_gesture_depth > 0
        ):
            # Dragging already uses complete frames.
            self.viewport().update()
            return
        if not self._hover_full_frame_pending:
            self._pre_hover_viewport_update_mode = self.viewportUpdateMode()
            self._hover_full_frame_pending = True
            self.setViewportUpdateMode(
                QGraphicsView.ViewportUpdateMode.FullViewportUpdate
            )
        self.viewport().update()

    def paintEvent(self, event) -> None:
        """Restore optimized updates after a requested complete hover frame."""
        super().paintEvent(event)
        if (
            self._hover_full_frame_pending
            and self._interactive_node_drag_depth == 0
            and self._interactive_connection_drag_depth == 0
            and self._interactive_pointer_gesture_depth == 0
        ):
            self._hover_full_frame_pending = False
            self.setViewportUpdateMode(self._pre_hover_viewport_update_mode)

    def begin_interactive_node_drag(self) -> None:
        """Use complete frames while a node is actively following the pointer."""
        if self._interactive_node_drag_depth == 0:
            if self._hover_full_frame_pending:
                self._hover_full_frame_pending = False
                self.setViewportUpdateMode(self._pre_hover_viewport_update_mode)
            self._pre_drag_viewport_update_mode = self.viewportUpdateMode()
            self.setViewportUpdateMode(
                QGraphicsView.ViewportUpdateMode.FullViewportUpdate
            )
        self._interactive_node_drag_depth += 1
        self.viewport().update()

    def end_interactive_node_drag(self) -> None:
        """Restore optimized partial updates after the live drag transition."""
        if self._interactive_node_drag_depth <= 0:
            return
        self._interactive_node_drag_depth -= 1
        if self._interactive_node_drag_depth == 0:
            self.setViewportUpdateMode(self._pre_drag_viewport_update_mode)
            self.viewport().update()

    def begin_interactive_connection_drag(self) -> None:
        """Use complete frames while a temporary path or joint follows the pointer."""
        if self._interactive_connection_drag_depth == 0:
            if self._hover_full_frame_pending:
                self._hover_full_frame_pending = False
                self.setViewportUpdateMode(self._pre_hover_viewport_update_mode)
            self._pre_connection_drag_viewport_update_mode = self.viewportUpdateMode()
            self.setViewportUpdateMode(
                QGraphicsView.ViewportUpdateMode.FullViewportUpdate
            )
        self._interactive_connection_drag_depth += 1
        self.viewport().update()

    def end_interactive_connection_drag(self) -> None:
        """Restore partial updates after live connection geometry stops changing."""
        if self._interactive_connection_drag_depth <= 0:
            return
        self._interactive_connection_drag_depth -= 1
        if self._interactive_connection_drag_depth == 0:
            self.setViewportUpdateMode(
                self._pre_connection_drag_viewport_update_mode
            )
            # A complete cleanup removes the temporary path on release/cancel.
            self.viewport().update()

    def begin_interactive_pointer_gesture(self) -> None:
        """Use complete frames for any canvas gesture from press through release."""
        if self._interactive_pointer_gesture_depth > 0:
            self.viewport().update()
            return
        if self._hover_full_frame_pending:
            self._hover_full_frame_pending = False
            self.setViewportUpdateMode(self._pre_hover_viewport_update_mode)
        self._pre_pointer_viewport_update_mode = self.viewportUpdateMode()
        self.setViewportUpdateMode(
            QGraphicsView.ViewportUpdateMode.FullViewportUpdate
        )
        self._interactive_pointer_gesture_depth = 1
        self.viewport().update()

    def end_interactive_pointer_gesture(self) -> None:
        """Restore optimized updates after all pressed-button geometry is settled."""
        if self._interactive_pointer_gesture_depth <= 0:
            return
        self._interactive_pointer_gesture_depth -= 1
        if self._interactive_pointer_gesture_depth == 0:
            self.setViewportUpdateMode(self._pre_pointer_viewport_update_mode)
            self.viewport().update()

    def viewportEvent(self, event) -> bool:
        """Wrap mouse-driven scene changes in a seam-free repaint lifecycle."""
        event_type = event.type()
        starts_gesture = event_type in (
            QEvent.Type.MouseButtonPress,
            QEvent.Type.MouseButtonDblClick,
        ) and event.button() in (Qt.LeftButton, Qt.RightButton)
        ends_gesture = event_type == QEvent.Type.MouseButtonRelease and event.button() in (
            Qt.LeftButton,
            Qt.RightButton,
        )

        if starts_gesture:
            self.begin_interactive_pointer_gesture()
        try:
            return super().viewportEvent(event)
        finally:
            # Run this after QGraphicsView has removed its native rubber band or
            # our scene has removed the custom selector/temporary connection.
            if ends_gesture:
                self.end_interactive_pointer_gesture()

    def _on_navigation_activity(self, *_args) -> None:
        if hasattr(self, "_navigator"):
            self._navigator.reveal()

    def _position_overlays(self) -> None:
        if hasattr(self, "_speed_overlay"):
            margin = 20
            x = self.width() - self._speed_overlay.width() - margin
            self._speed_overlay.move(x, margin)
        if hasattr(self, "_navigator"):
            margin = 18
            x = self.width() - self._navigator.width() - margin
            y = self.height() - self._navigator.height() - margin
            self._navigator.move(max(margin, x), max(margin, y))
            self._navigator.raise_()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._position_overlays()
        if hasattr(self, "_navigator"):
            self._navigator.request_repaint()

    def wheelEvent(self, event) -> None:
        # Check if MMB is pressed (panning active) or if modifying speed
        if self._panning or (event.buttons() & Qt.MiddleButton):
            # Adjust navigation speed
            delta_y = event.angleDelta().y()
            if delta_y != 0:
                # 0.1 per click (usually 120 units)
                change = 0.1 if delta_y > 0 else -0.1
                
                self._camera_speed = max(0.1, min(self._camera_speed + change, 5.0))
                
                # Show overlay
                if hasattr(self, "_speed_overlay"):
                    # Reposition first in case of resize
                    margin = 20
                    x = self.width() - self._speed_overlay.width() - margin
                    y = margin
                    self._speed_overlay.move(x, y)
                    self._speed_overlay.show_speed(self._camera_speed)
            
            event.accept()
            return

        # Regular Zooming (Scaled by Speed)
        # Use smooth scaling based on speed instead of discrete steps
        zoom_speed = getattr(self, "_camera_speed", 1.0)
        
        # Base zoom factor (1.1 means 10% zoom per scroll)
        # Adjusted by speed: speed=1 -> 1.1, speed=2 -> 1.2
        target_factor = 1.0 + (0.10 * zoom_speed)
        
        # Get current scale
        current_scale = self.transform().m11()
        
        # Define limits (0.1 = 10%, 5.0 = 500%)
        # Matches typical node editor bounds
        MIN_ZOOM = 0.2
        MAX_ZOOM = 5.0
        
        if event.angleDelta().y() > 0:
            # Zoom In
            # Check if multiplying by factor would exceed limit
            if current_scale * target_factor <= MAX_ZOOM:
                self.scale(target_factor, target_factor)
            else:
                # Clamp to max
                current_zoom = self.transform().m11()
                if current_zoom < MAX_ZOOM:
                    factor = MAX_ZOOM / current_zoom
                    self.scale(factor, factor)
        else:
            # Zoom Out
            # Check if dividing by factor would go below limit
            if current_scale / target_factor >= MIN_ZOOM:
                self.scale(1.0 / target_factor, 1.0 / target_factor)
            else:
                # Clamp to min
                current_zoom = self.transform().m11()
                if current_zoom > MIN_ZOOM:
                    factor = MIN_ZOOM / current_zoom
                    self.scale(factor, factor)

        self._on_navigation_activity()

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
            item = self.itemAt(event.pos())
            # Shift+Click: add node to selection (or toggle), like standard desktop multi-select
            if (event.modifiers() & Qt.KeyboardModifier.ShiftModifier) and isinstance(item, NodeItem):
                item.setSelected(not item.isSelected())
                event.accept()
                return
            # Check if clicking on empty background (for clearing execution outlines)
            # NodeItem is defined earlier in this same file, so we can use isinstance
            if item is None or not isinstance(item, NodeItem):
                # Clicked on empty space - emit signal to clear execution outlines
                self.background_clicked.emit()
        elif event.button() == Qt.RightButton:
            item = self.itemAt(event.pos())
            scene_pos = self.mapToScene(event.pos())
            
            # Check if clicking on a connection (ConnectionItem has thin path, itemAt might miss it)
            # Use items() with a small area to catch thin connection lines
            scene = self.scene()
            if isinstance(scene, NodeGraphScene):
                # Check for ConnectionItem at this position with tolerance
                hit_rect = QRectF(scene_pos.x() - 5, scene_pos.y() - 5, 10, 10)
                items_at_pos = scene.items(hit_rect)
                connection_item = None
                for candidate in items_at_pos:
                    if isinstance(candidate, ConnectionItem):
                        # Verify the click is actually on the path
                        if candidate._is_point_on_path(scene_pos):
                            connection_item = candidate
                            break
                
                if connection_item is not None:
                    # Let the ConnectionItem handle the right-click context menu
                    super().mousePressEvent(event)
                    return
            
            if item is None:
                # Start right-click drag selection
                self._right_click_drag_start = event.pos()
                self._right_click_drag_active = True
                # Create rubber band rectangle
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
        # Get performance-aware throttle interval
        pm = get_performance_manager()
        throttle_interval = 0.016 if pm.mode.value == 1 else 0.033  # 60 FPS normal, 30 FPS training
        
        if self._panning:
            # Throttle pan updates based on performance mode
            current_time = time.perf_counter()
            if current_time - self._last_pan_time < throttle_interval:
                event.accept()
                return
            self._last_pan_time = current_time
            
            delta = event.pos() - self._last_pan_pos
            self._last_pan_pos = event.pos()
            
            # Apply navigation speed to panning
            speed_mult = getattr(self, "_camera_speed", 1.0)
            
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x() * speed_mult)
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y() * speed_mult)
            event.accept()
            return
        elif self._right_click_drag_active and self._right_click_drag_start:
            # Throttle rubber band updates during training
            current_time = time.perf_counter()
            if pm.is_training and current_time - self._last_pan_time < 0.05:  # 20 FPS for rubber band during training
                event.accept()
                return
            self._last_pan_time = current_time
            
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
            # End of node drag — update comment box bounds now that movement is done
            scene: NodeGraphScene = self.scene()  # type: ignore[assignment]
            if isinstance(scene, NodeGraphScene):
                selected_items = [item for item in scene.selectedItems() if isinstance(item, NodeItem)]
                # Update comment box bounds for all nodes that were being dragged
                for node_item in selected_items:
                    for comment_box in scene._comment_boxes.values():
                        if node_item.instance.node_id in comment_box.contained_nodes:
                            comment_box.update_bounds(skip_position_update=True)
            # For left-click release, do not automatically show any context menu.
            # Context menus for multi-selection are handled via right-click only.
            # This part is for single-node selection or background click.
            item = self.itemAt(event.pos())
            if item is None or not isinstance(item, NodeItem):
                # Clicked on empty space - emit signal to clear execution outlines
                self.background_clicked.emit()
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
                    scene = self.scene()
                    if isinstance(scene, NodeGraphScene):
                        selected_items = [i for i in scene.selectedItems() if isinstance(i, NodeItem)]
                        # Multiple nodes selected: show multi-selection menu (delete/duplicate all)
                        if len(selected_items) > 1 and item.isSelected():
                            scene.show_box_selection_menu(event.globalPos(), selected_items)
                            event.accept()
                            return
                    # Single node or not in selection: node shows its own context menu
                    super().mouseReleaseEvent(event)
                    return
                elif item is None:
                    # Empty space - show popup palette
                    scene_pos = self.mapToScene(event.pos())
                    self.right_clicked.emit(scene_pos)
                    event.accept()
                    return
        super().mouseReleaseEvent(event)
