from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any, Dict, Optional

try:
    from PySide6.QtWebEngineWidgets import QWebEngineView
    WEB_ENGINE_AVAILABLE = True
except ImportError:
    WEB_ENGINE_AVAILABLE = False

import pandas as pd
from PySide6.QtCore import Qt, QSize, Signal, QMimeData, QAbstractTableModel, QRectF, QTimer, QEvent, QPointF, QRect
from PySide6.QtGui import QDrag, QColor, QPainter, QPen, QBrush, QFont, QFontMetrics, QIcon
from pathlib import Path
from .material_icons import icon, icon_label, get_icon_name
from PySide6.QtWidgets import (
    QAbstractItemView,

    QComboBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QSpinBox,
    QSlider,
    QSplitter,
    QTableView,
    QTextEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
    QProgressBar,
    QDoubleSpinBox,
    QCheckBox,
    QSizePolicy,
)

from typing import TYPE_CHECKING, Any

from ..core.config_manager import get_global_config_manager
from ..core.dataset_manager import DatasetRef
from ..core.nodes import NodeInstance, build_default_registry
from .constants import (
    CATEGORY_COLORS,
    CHART_MIME_TYPE,
    COLUMN_MIME_TYPE,
    DATASET_MIME_TYPE,
    DEFAULT_CATEGORY_COLOR,
    MODEL_MIME_TYPE,
    NODE_MIME_TYPE,
)

if TYPE_CHECKING:
    from ..core.model_store import ModelStore


# ---------------------------------------------------------------------------
# Auto-resizing list widget base
# ---------------------------------------------------------------------------
from PySide6.QtCore import QSize


class _AutoResizeList(QListWidget):
    """QListWidget that grows to fit its items up to a maximum height.

    When items exceed the cap, a local vertical scrollbar appears so each
    section scrolls independently.  The outer QScrollArea provides global
    scrolling between sections.
    """

    _MIN_ROWS = 3
    _MAX_HEIGHT = 400  # px – local scroll kicks in above this

    def __init__(self) -> None:
        super().__init__()
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setDragEnabled(True)
        # Local scrollbar appears only when content exceeds _MAX_HEIGHT
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.setMaximumHeight(self._MAX_HEIGHT)
        self.setStyleSheet("""
            QListWidget {
                background-color: #1e1e1e;
                border: none;
                color: #cccccc;
                font-size: 12px;
                outline: none;
            }
            QListWidget::item {
                padding: 0px;
                border-radius: 4px;
            }
            QListWidget::item:selected {
                background-color: #1a3352;
            }
            QListWidget::item:hover:!selected {
                background-color: #222222;
            }
            QScrollBar:vertical {
                background: #1e1e1e;
                width: 5px;
                margin: 0;
            }
            QScrollBar::handle:vertical {
                background: #4a4a4a;
                border-radius: 2px;
                min-height: 20px;
            }
            QScrollBar::handle:vertical:hover {
                background: #666666;
            }
            QScrollBar::add-line:vertical,
            QScrollBar::sub-line:vertical {
                height: 0;
            }
        """)

    def apply_theme(self, colors) -> None:
        self.setStyleSheet(f"""
            QListWidget {{
                background-color: {colors.background_primary};
                border: none;
                color: {colors.text_secondary};
                font-size: 12px;
                outline: none;
            }}
            QListWidget::item {{
                padding: 0px;
                border-radius: 4px;
            }}
            QListWidget::item:selected {{
                background-color: {colors.accent_active};
            }}
            QListWidget::item:hover:!selected {{
                background-color: {colors.background_hover};
            }}
            QScrollBar:vertical {{
                background: {colors.background_primary};
                width: 5px;
                margin: 0;
            }}
            QScrollBar::handle:vertical {{
                background: {colors.border_medium};
                border-radius: 2px;
                min-height: 20px;
            }}
            QScrollBar::handle:vertical:hover {{
                background: {colors.text_disabled};
            }}
            QScrollBar::add-line:vertical,
            QScrollBar::sub-line:vertical {{
                height: 0;
            }}
        """)

    # ------------------------------------------------------------------
    def _content_height(self) -> int:
        """Pixel height needed to show every item, capped at _MAX_HEIGHT."""
        row_h = self.sizeHintForRow(0)
        if row_h <= 0:
            row_h = 52   # default for two-line items
        n = max(self.count(), self._MIN_ROWS)
        return min(n * row_h + 2, self._MAX_HEIGHT)

    def sizeHint(self) -> QSize:          # noqa: D401
        base = super().sizeHint()
        return QSize(base.width(), self._content_height())

    def minimumSizeHint(self) -> QSize:   # noqa: D401
        return self.sizeHint()

    # Called automatically when the model changes (items added/removed)
    def rowsInserted(self, parent, start, end) -> None:
        super().rowsInserted(parent, start, end)
        self.updateGeometry()

    def rowsAboutToBeRemoved(self, parent, start, end) -> None:
        super().rowsAboutToBeRemoved(parent, start, end)
        self.updateGeometry()


class DatasetListWidget(_AutoResizeList):
    def startDrag(self, supportedActions) -> None:  # noqa: D401
        item = self.currentItem()
        if not item:
            return
        dataset_id = item.data(Qt.UserRole)
        if not dataset_id:
            return
        mime = QMimeData()
        mime.setData(DATASET_MIME_TYPE, dataset_id.encode("utf-8"))
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.exec(Qt.CopyAction)


class SavedModelListWidget(_AutoResizeList):
    def startDrag(self, supportedActions) -> None:  # noqa: D401
        item = self.currentItem()
        if not item:
            return
        model_id = item.data(Qt.UserRole)
        if not model_id:
            return
        mime = QMimeData()
        mime.setData(MODEL_MIME_TYPE, model_id.encode("utf-8"))
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.exec(Qt.CopyAction)


class SavedChartListWidget(_AutoResizeList):
    def startDrag(self, supportedActions) -> None:  # noqa: D401
        item = self.currentItem()
        if not item:
            return
        chart_id = item.data(Qt.UserRole)
        if not chart_id:
            return
        mime = QMimeData()
        mime.setData(CHART_MIME_TYPE, chart_id.encode("utf-8"))
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.exec(Qt.CopyAction)


class CollapsibleSection(QWidget):
    """A collapsible section with a styled header toggle button and content area.
    
    Designed to be placed inside a single outer QScrollArea so the full left
    panel scrolls as one unit rather than each section scrolling independently.
    """

    def __init__(self, title: str, parent=None, expanded: bool = True) -> None:
        super().__init__(parent)
        self._expanded = expanded

        # Maximum vertical policy: section takes only the space it needs and
        # never stretches to fill surplus space (fixes collapse leaving gaps).
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Header ──────────────────────────────────────────────────────────
        self._header_btn = QPushButton()
        self._header_btn.setCheckable(False)
        self._header_btn.setCursor(Qt.PointingHandCursor)
        self._header_btn.setFocusPolicy(Qt.NoFocus)
        self._header_btn.clicked.connect(self.toggle)
        self._header_btn.setStyleSheet("""
            QPushButton {
                background-color: #252526;
                border: none;
                border-bottom: 1px solid #2a2a2a;
                border-radius: 0px;
                margin: 0px;
                text-align: left;
                padding: 8px 12px;
                font-weight: 600;
                font-size: 11px;
                letter-spacing: 0.4px;
                color: #9e9e9e;
            }
            QPushButton:hover {
                background-color: #2c2c2e;
                color: #cccccc;
            }
        """)
        self._update_header_text(title)
        self._title = title
        root.addWidget(self._header_btn)

        # ── Content ──────────────────────────────────────────────────────────
        self._content = QWidget()
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(6, 6, 6, 6)
        self._content_layout.setSpacing(6)
        root.addWidget(self._content)

        self._content.setVisible(expanded)

    def apply_theme(self, colors) -> None:
        self._theme_colors = colors
        self.setStyleSheet(f"background-color: {colors.background_primary};")
        self._content.setStyleSheet(f"background-color: {colors.background_primary};")
        self._header_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {colors.background_secondary};
                border: none;
                border-bottom: 1px solid {colors.border_light};
                border-radius: 0px;
                margin: 0px;
                text-align: left;
                padding: 8px 12px;
                font-weight: 600;
                font-size: 11px;
                letter-spacing: 0.4px;
                color: {colors.text_secondary};
            }}
            QPushButton:hover {{
                background-color: {colors.background_hover};
                color: {colors.text_primary};
            }}
        """)
        for child in self.findChildren(_AutoResizeList):
            child.apply_theme(colors)

    def _update_header_text(self, title: str) -> None:
        arrow = "▼" if self._expanded else "▶"
        self._header_btn.setText(f"  {arrow}  {title}")

    def toggle(self) -> None:
        self._expanded = not self._expanded
        self._content.setVisible(self._expanded)
        self._update_header_text(self._title)
        # With Maximum size policy the layout reclaims space automatically;
        # just nudge the geometry chain so the scroll area updates.
        self.adjustSize()
        self.updateGeometry()

    def add_widget(self, widget: QWidget) -> None:
        self._content_layout.addWidget(widget)

    def add_layout(self, layout) -> None:
        self._content_layout.addLayout(layout)


class SavedModelsPanel(CollapsibleSection):
    model_double_clicked = Signal(str)

    def __init__(self, model_store: Any) -> None:
        super().__init__("Saved Models", expanded=False)
        self.model_store = model_store
        self._theme_colors = None

        self.list_widget = SavedModelListWidget()
        self.list_widget.itemDoubleClicked.connect(self._handle_double_click)
        self.list_widget.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list_widget.customContextMenuRequested.connect(self._show_context_menu)
        self.add_widget(self.list_widget)

        controls = QHBoxLayout()
        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self.refresh_models)
        controls.addWidget(refresh_btn)
        controls.addStretch()
        self.add_layout(controls)

    def refresh_models(self) -> None:
        """Refresh the list of saved models."""
        self.list_widget.clear()
        try:
            from datetime import datetime, timezone as _tz
            models = self.model_store.list_active_models()
            for meta in models:
                ptype = meta.problem_type.capitalize() if meta.problem_type else ""
                # Parse ISO date → "Apr 07, 2026"
                try:
                    dt = datetime.fromisoformat(meta.created_at)
                    date_str = dt.strftime("%b %d, %Y")
                except Exception:
                    date_str = meta.created_at[:10] if meta.created_at else ""
                alg = meta.algorithm or ""
                sub = f"{alg}  ·  {date_str}" if alg else date_str
                item = QListWidgetItem()
                item.setText("")
                item.setData(Qt.UserRole, meta.model_id)
                item.setData(Qt.UserRole + 1, meta.name)
                item.setToolTip(f"Dataset: {meta.dataset_name}\nType: {ptype}")
                item.setSizeHint(QSize(0, 52))
                self.list_widget.addItem(item)
                self.list_widget.setItemWidget(
                    item,
                    _make_panel_item_widget(meta.name, sub, colors=self._theme_colors),
                )
        except Exception:  # noqa: BLE001
            pass

    def _handle_double_click(self, item: QListWidgetItem) -> None:
        model_id = item.data(Qt.UserRole)
        if model_id:
            self.model_double_clicked.emit(model_id)
    
    def _show_context_menu(self, position) -> None:
        """Show context menu for model items."""
        item = self.list_widget.itemAt(position)
        if not item:
            return
            
        from PySide6.QtWidgets import QMenu
        menu = QMenu()
        
        delete_action = menu.addAction("Delete Permanently")
        archive_action = menu.addAction("Archive")
        
        action = menu.exec(self.list_widget.mapToGlobal(position))
        
        if action == delete_action:
            self._delete_selected_model()
        elif action == archive_action:
            self._archive_selected_model()

    def _archive_selected_model(self) -> None:
        """Archive the currently selected model."""
        item = self.list_widget.currentItem()
        if not item:
            return
        
        model_id = item.data(Qt.UserRole)
        if not model_id:
            return
            
        try:
            self.model_store.archive_model(model_id)
            self.refresh_models()
        except Exception as e:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.critical(self, "Error", f"Failed to archive model: {e}")

    def _delete_selected_model(self) -> None:
        """Delete the currently selected model."""
        item = self.list_widget.currentItem()
        if not item:
            return
        
        model_id = item.data(Qt.UserRole)
        if not model_id:
            return
        
        # Get model name for confirmation
        model_name = item.data(Qt.UserRole + 1) or model_id
        
        from PySide6.QtWidgets import QMessageBox
        reply = QMessageBox.question(
            self,
            "Delete Model",
            f"Are you sure you want to PERMANENTLY delete '{model_name}'?\n\nThis action cannot be undone.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            try:
                self.model_store.delete_model(model_id)
                self.refresh_models()
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to delete model: {e}")


class SavedChartsPanel(CollapsibleSection):
    chart_double_clicked = Signal(str)

    def __init__(self, chart_store: Any) -> None:
        super().__init__("Saved Charts", expanded=False)
        self.chart_store = chart_store
        self._theme_colors = None

        self.list_widget = SavedChartListWidget()
        self.list_widget.itemDoubleClicked.connect(self._handle_double_click)
        self.list_widget.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list_widget.customContextMenuRequested.connect(self._show_context_menu)
        self.add_widget(self.list_widget)

        controls = QHBoxLayout()
        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self.refresh_charts)
        controls.addWidget(refresh_btn)
        controls.addStretch()
        self.add_layout(controls)

    def refresh_charts(self) -> None:
        self.list_widget.clear()
        chart_icon_path = Path(__file__).parent / "icons" / "datasets.svg"
        chart_icon = QIcon(str(chart_icon_path)) if chart_icon_path.exists() else QIcon()
        try:
            for meta in self.chart_store.list_charts():
                item = QListWidgetItem(f"{meta.name} ({meta.plot_type or 'chart'})")
                item.setIcon(chart_icon)
                item.setData(Qt.UserRole, meta.chart_id)
                self.list_widget.addItem(item)
        except Exception:
            pass

    def _handle_double_click(self, item: QListWidgetItem) -> None:
        chart_id = item.data(Qt.UserRole)
        if chart_id:
            self.chart_double_clicked.emit(chart_id)

    def _show_context_menu(self, position) -> None:
        item = self.list_widget.itemAt(position)
        if not item:
            return
        from PySide6.QtWidgets import QMenu, QMessageBox
        menu = QMenu()
        delete_action = menu.addAction("Delete")
        action = menu.exec(self.list_widget.mapToGlobal(position))
        if action == delete_action:
            self._delete_selected_chart()

    def _delete_selected_chart(self) -> None:
        item = self.list_widget.currentItem()
        if not item:
            return
        chart_id = item.data(Qt.UserRole)
        if not chart_id:
            return
        from PySide6.QtWidgets import QMessageBox
        name = item.text()
        reply = QMessageBox.question(
            self,
            "Delete Chart",
            f"Delete saved chart '{name}'?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            try:
                self.chart_store.delete_chart(chart_id)
                self.refresh_charts()
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to delete chart: {e}")


def _format_dataset_label(ref: DatasetRef) -> str:
    intent = getattr(ref, "intent_label", None)
    suffix = f" · {intent}" if intent else ""
    return f"{ref.name}{suffix} ({ref.shape_text})"


# Intent badge colours -------------------------------------------------------
_INTENT_COLORS = {
    "ML":       ("#9cdcfe", "#132030"),
    "DL":       ("#c586c0", "#241324"),
    "Text":     ("#4ec9b0", "#0d1f1b"),
    "Sequence": ("#d19a66", "#1c1710"),
}


def _make_panel_item_widget(primary: str, secondary: str, badge: str = "", colors=None) -> QWidget:
    """Two-line item widget for the Explorer panel lists.

    primary:   name / title line  (white-ish, 12 px)
    secondary: metadata line      (dim, 10 px)
    badge:     optional pill tag  (intent label, algorithm, etc.)
    """
    root = QWidget()
    root.setStyleSheet("background: transparent;")
    if colors is None:
        from .themes import get_default_theme
        colors = get_default_theme().colors
    vlay = QVBoxLayout(root)
    vlay.setContentsMargins(8, 6, 8, 5)
    vlay.setSpacing(2)

    # ── top row: name + optional badge ──────────────────────────────────────
    top = QHBoxLayout()
    top.setContentsMargins(0, 0, 0, 0)
    top.setSpacing(6)

    name_lbl = QLabel(primary)
    name_lbl.setStyleSheet(
        f"color: {colors.text_primary}; font-size: 12px; font-weight: 500; background: transparent;"
    )
    name_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
    top.addWidget(name_lbl, 1)

    if badge:
        fc, bc = _INTENT_COLORS.get(badge, ("#aaaaaa", "#1e1e1e"))
        badge_lbl = QLabel(badge)
        badge_lbl.setStyleSheet(
            f"color: {fc}; background: {bc}; border-radius: 3px;"
            " padding: 0px 5px; font-size: 10px; font-weight: 600;"
        )
        badge_lbl.setFixedHeight(16)
        top.addWidget(badge_lbl)

    vlay.addLayout(top)

    # ── bottom row: metadata ─────────────────────────────────────────────────
    sub_lbl = QLabel(secondary)
    sub_lbl.setStyleSheet(
        f"color: {colors.text_disabled}; font-size: 10px; background: transparent;"
    )
    sub_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
    vlay.addWidget(sub_lbl)

    return root


class DatasetPanel(CollapsibleSection):
    dataset_double_clicked = Signal(str)
    dataset_deleted = Signal(str)  # Emit when dataset is deleted (permanently)
    dataset_archived = Signal(str) # Emit when dataset is archived
    dataset_intent_changed = Signal(str, object)  # dataset_id, intent_label or None

    def __init__(self) -> None:
        super().__init__("Datasets", expanded=True)
        self._theme_colors = None

        self.list_widget = DatasetListWidget()
        self.list_widget.itemDoubleClicked.connect(self._handle_double_click)
        self.list_widget.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list_widget.customContextMenuRequested.connect(self._show_context_menu)
        # No fixed minimum height — _AutoResizeList.sizeHint() drives the size
        self.add_widget(self.list_widget)
    
    def _show_context_menu(self, position) -> None:
        """Show context menu for dataset items."""
        item = self.list_widget.itemAt(position)
        if not item:
            return
            
        from PySide6.QtWidgets import QMenu
        menu = QMenu()
        
        intent_menu = menu.addMenu("Set Intent")
        clear_intent = intent_menu.addAction("Clear")
        ml_intent = intent_menu.addAction("ML")
        dl_intent = intent_menu.addAction("DL")
        text_intent = intent_menu.addAction("Text")
        seq_intent = intent_menu.addAction("Sequence")
        menu.addSeparator()
        delete_action = menu.addAction("Delete (Remove from list)")
        archive_action = menu.addAction("Archive")
        
        action = menu.exec(self.list_widget.mapToGlobal(position))
        
        if action == clear_intent:
            self._set_dataset_intent(None)
        elif action == ml_intent:
            self._set_dataset_intent("ML")
        elif action == dl_intent:
            self._set_dataset_intent("DL")
        elif action == text_intent:
            self._set_dataset_intent("Text")
        elif action == seq_intent:
            self._set_dataset_intent("Sequence")
        elif action == delete_action:
            self._delete_selected_dataset()
        elif action == archive_action:
            self._archive_selected_dataset()

    def _set_dataset_intent(self, intent_label: Optional[str]) -> None:
        item = self.list_widget.currentItem()
        if not item:
            return
        dataset_id = item.data(Qt.UserRole)
        if dataset_id:
            self.dataset_intent_changed.emit(dataset_id, intent_label)

    def _archive_selected_dataset(self) -> None:
        """Archive selection."""
        item = self.list_widget.currentItem()
        if not item:
            return
        dataset_id = item.data(Qt.UserRole)
        if dataset_id:
            self.dataset_archived.emit(dataset_id)

    def _delete_selected_dataset(self) -> None:
        """Delete the currently selected dataset."""
        item = self.list_widget.currentItem()
        if not item:
            return
        
        dataset_id = item.data(Qt.UserRole)
        if not dataset_id:
            return
        
        # Get dataset name for confirmation
        dataset_name = item.data(Qt.UserRole + 1) or dataset_id
        
        from PySide6.QtWidgets import QMessageBox
        reply = QMessageBox.question(
            self,
            "Delete Dataset",
            f"Are you sure you want to delete '{dataset_name}'?\n\nThis will remove it from the dataset list, but the source file will not be deleted.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            self.dataset_deleted.emit(dataset_id)

    def update_datasets(self, datasets: list[DatasetRef]) -> None:
        current_id = self.current_dataset_id
        self.list_widget.clear()
        for ref in datasets:
            intent = getattr(ref, "intent_label", None) or ""
            item = QListWidgetItem()
            item.setText("")
            item.setData(Qt.UserRole, ref.dataset_id)
            item.setData(Qt.UserRole + 1, ref.name)
            item.setSizeHint(QSize(0, 52))
            self.list_widget.addItem(item)
            self.list_widget.setItemWidget(
                item,
                _make_panel_item_widget(ref.name, ref.shape_text, badge=intent, colors=self._theme_colors),
            )
            if current_id == ref.dataset_id:
                self.list_widget.setCurrentItem(item)

    @property
    def current_dataset_id(self) -> Optional[str]:
        item = self.list_widget.currentItem()
        return item.data(Qt.UserRole) if item else None

    def _handle_double_click(self, item: QListWidgetItem) -> None:
        dataset_id = item.data(Qt.UserRole)
        if dataset_id:
            self.dataset_double_clicked.emit(dataset_id)


class DataFrameModel(QAbstractTableModel):
    def __init__(self, dataframe: pd.DataFrame, parent=None) -> None:
        super().__init__(parent)
        self._dataframe = dataframe

    def rowCount(self, parent=None):  # noqa: D401
        return len(self._dataframe.index)

    def columnCount(self, parent=None):  # noqa: D401
        return len(self._dataframe.columns)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or role != Qt.DisplayRole:
            return None
        value = self._dataframe.iat[index.row(), index.column()]
        if pd.isna(value):
            return ""
        return str(value)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal:
            try:
                return str(self._dataframe.columns[section])
            except IndexError:
                return ""
        return str(section + 1)


class ColumnListWidget(QListWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setDragEnabled(True)
        self._dataset_id: Optional[str] = None
        self._all_columns: list[str] = []
        self._dtypes: dict[str, str] = {}
        # Expand to fill available space; internal scrollbar handles overflow
        self.setMinimumHeight(80)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setStyleSheet("""
            QListWidget {
                background-color: #1e1e1e;
                border: none;
                color: #cccccc;
                font-size: 12px;
                outline: none;
            }
            QListWidget::item {
                padding: 4px 8px;
                border-radius: 2px;
            }
            QListWidget::item:selected {
                background-color: #094771;
                color: #ffffff;
            }
            QListWidget::item:hover:!selected {
                background-color: #2a2d2e;
            }
            QScrollBar:vertical {
                background: #1e1e1e;
                width: 5px;
                margin: 0;
            }
            QScrollBar::handle:vertical {
                background: #4a4a4a;
                border-radius: 2px;
                min-height: 20px;
            }
            QScrollBar::handle:vertical:hover { background: #666; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
        """)

    def set_columns(self, dataset_id: str, columns: list[str],
                    dtypes: dict[str, str] | None = None) -> None:
        self._dataset_id = dataset_id
        self._all_columns = list(columns)
        self._dtypes = dtypes or {}
        self._rebuild_items(filter_text="")

    def filter(self, text: str) -> None:
        """Show only columns whose name contains text (case-insensitive)."""
        self._rebuild_items(filter_text=text)

    def _rebuild_items(self, filter_text: str) -> None:
        self.clear()
        fl = filter_text.lower()
        for name in self._all_columns:
            if fl and fl not in name.lower():
                continue
            item = QListWidgetItem(name)
            item.setData(Qt.UserRole, name)
            dtype_str = self._dtypes.get(name, "")
            item.setData(Qt.UserRole + 1, dtype_str)
            # Colour by dtype family
            if any(t in dtype_str for t in ("int", "float", "uint", "complex")):
                item.setForeground(QColor("#7db8e8"))   # blue — numeric
            elif any(t in dtype_str for t in ("object", "string", "category")):
                item.setForeground(QColor("#d4a96a"))   # amber — categorical
            elif "bool" in dtype_str:
                item.setForeground(QColor("#7de89a"))   # green — boolean
            elif any(t in dtype_str for t in ("datetime", "timedelta")):
                item.setForeground(QColor("#c07de8"))   # purple — datetime
            self.addItem(item)

    def startDrag(self, supportedActions) -> None:  # noqa: D401
        if not self._dataset_id:
            return
        item = self.currentItem()
        if not item:
            return
        column_name = item.data(Qt.UserRole)
        payload = json.dumps({"dataset_id": self._dataset_id, "column": column_name})
        mime = QMimeData()
        mime.setData(COLUMN_MIME_TYPE, payload.encode("utf-8"))
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.exec(Qt.CopyAction)


class TargetDropWidget(QFrame):
    target_dropped = Signal(str, str)

    def __init__(self) -> None:
        super().__init__()
        self.setAcceptDrops(True)
        self.setFrameShape(QFrame.StyledPanel)
        self.setFrameShadow(QFrame.Plain)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        self.title = QLabel("Target Column")
        self.title.setStyleSheet("font-weight: 600;")
        self.target_label = QLabel("Drop a column here")
        self.target_label.setWordWrap(True)
        self.problem_label = QLabel("")
        self.problem_label.setObjectName("subtextLabel")
        self.problem_label.setStyleSheet("color: #bbbbbb;") # font-size handled by theme
        layout.addWidget(self.title)
        layout.addSpacing(6)
        layout.addWidget(self.target_label)
        layout.addSpacing(4)
        layout.addWidget(self.problem_label)

    def set_target(self, column_name: Optional[str], problem_type: Optional[str], source: Optional[str]) -> None:
        if column_name:
            self.target_label.setText(column_name)
        else:
            self.target_label.setText("Drop a column here")
            self.problem_label.setText("")
            return
        if problem_type:
            origin = "manual" if source == "manual" else "suggested"
            pretty = "Classification" if problem_type == "classification" else "Regression"
            self.problem_label.setText(f"{pretty} ({origin})")
        else:
            self.problem_label.setText("Analyzing...")

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasFormat(COLUMN_MIME_TYPE):
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dropEvent(self, event) -> None:
        if not event.mimeData().hasFormat(COLUMN_MIME_TYPE):
            super().dropEvent(event)
            return
        payload = bytes(event.mimeData().data(COLUMN_MIME_TYPE)).decode("utf-8")
        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            return
        dataset_id = data.get("dataset_id")
        column = data.get("column")
        if dataset_id and column:
            self.target_dropped.emit(dataset_id, column)
            event.acceptProposedAction()


class ColorPickerWidget(QWidget):
    """Widget for selecting colors in properties panel."""
    
    color_changed = Signal(str)  # Emits color as hex string
    
    def __init__(self, default_color: str = "#007acc") -> None:
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        self._color = QColor(default_color)
        
        # Color preview button
        self.color_btn = QPushButton()
        self.color_btn.setFixedSize(40, 25)
        self.color_btn.setStyleSheet(f"background-color: {default_color}; border: 1px solid #3e3e42;")
        self.color_btn.clicked.connect(self._pick_color)
        layout.addWidget(self.color_btn)
        
        # Color hex input
        self.color_input = QLineEdit(default_color)
        self.color_input.setMaximumWidth(80)
        self.color_input.textChanged.connect(self._color_text_changed)
        layout.addWidget(self.color_input)
        
        layout.addStretch()
    
    def _pick_color(self) -> None:
        from .color_picker import ModernColorDialog
        color = ModernColorDialog.getColor(self._color, None, "Select Color")
        if color.isValid():
            self.set_color(color.name())
    
    def _color_text_changed(self, text: str) -> None:
        """Handle color text input change."""
        color = QColor(text)
        if color.isValid():
            self._color = color
            self.color_btn.setStyleSheet(f"background-color: {text}; border: 1px solid #3e3e42;")
            self.color_changed.emit(text)
    
    def set_color(self, color_hex: str) -> None:
        """Set the color."""
        color = QColor(color_hex)
        if color.isValid():
            self._color = color
            self.color_input.setText(color_hex)
            self.color_btn.setStyleSheet(f"background-color: {color_hex}; border: 1px solid #3e3e42;")
            self.color_changed.emit(color_hex)
    
    def get_color(self) -> str:
        """Get the current color as hex string."""
        return self._color.name()


class ColumnDropWidget(QFrame):
    """Widget for dropping columns from Data Inspector."""
    
    column_dropped = Signal(str)  # Emits column name
    
    def __init__(self, label: str = "Drop column here") -> None:
        super().__init__()
        self.setAcceptDrops(True)
        self.setFrameShape(QFrame.StyledPanel)
        self.setFrameShadow(QFrame.Plain)
        self._column_name: Optional[str] = None
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        self.label = QLabel(label)
        self.label.setWordWrap(True)
        self.label.setObjectName("subtextLabel")
        self.label.setStyleSheet("color: #888888;")
        layout.addWidget(self.label)
        
        self.current_column_label = QLabel("")
        self.current_column_label.setStyleSheet("color: #ffffff; font-weight: 600;")
        layout.addWidget(self.current_column_label)
        
        remove_btn = QPushButton("Remove")
        remove_btn.clicked.connect(self._remove_column)
        remove_btn.setMaximumWidth(80)
        layout.addWidget(remove_btn)
    
    def _remove_column(self) -> None:
        """Remove the selected column."""
        self._column_name = None
        self.current_column_label.setText("")
        self.label.show()
        self.column_dropped.emit("")
    
    def set_column(self, column_name: str) -> None:
        """Set the column name."""
        self._column_name = column_name
        if column_name:
            self.current_column_label.setText(column_name)
            self.label.hide()
        else:
            self.current_column_label.setText("")
            self.label.show()
    
    def get_column(self) -> Optional[str]:
        """Get the current column name."""
        return self._column_name
    
    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasFormat(COLUMN_MIME_TYPE):
            event.acceptProposedAction()
            self.setStyleSheet("QFrame { background-color: #2a5a8a; }")
    
    def dragLeaveEvent(self, event) -> None:
        self.setStyleSheet("")
    
    def dropEvent(self, event) -> None:
        self.setStyleSheet("")
        if not event.mimeData().hasFormat(COLUMN_MIME_TYPE):
            return
        
        data = json.loads(bytes(event.mimeData().data(COLUMN_MIME_TYPE)).decode("utf-8"))
        column = data.get("column")
        if column:
            self.set_column(column)
            self.column_dropped.emit(column)
            event.acceptProposedAction()


class _DropZoneFrame(QFrame):
    """Internal frame for handling drag-and-drop in MultiColumnDropWidget."""
    
    def __init__(self, label_text: str, drop_callback) -> None:
        super().__init__()
        self.setAcceptDrops(True)
        self.setFrameShape(QFrame.StyledPanel)
        self.setFrameShadow(QFrame.Plain)
        self._drop_callback = drop_callback
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        
        self.label = QLabel(label_text)
        self.label.setWordWrap(True)
        self.label.setObjectName("subtextLabel")
        self.label.setStyleSheet("color: #888888;")
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.label)
    
    def set_label_text(self, text: str) -> None:
        """Update label text."""
        self.label.setText(text)
    
    def set_label_style(self, style: str) -> None:
        """Update label style."""
        # Remove font-size from style if present to allow theme to control it
        cleaned_style = style.replace("font-size: 11px;", "").replace("font-size:11px;", "").replace("font-size: 11px", "")
        self.label.setStyleSheet(cleaned_style)
    
    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasFormat(COLUMN_MIME_TYPE):
            event.acceptProposedAction()
            self.setStyleSheet("QFrame { background-color: #2a5a8a; border: 2px dashed #5a9eff; }")
    
    def dragLeaveEvent(self, event) -> None:
        self.setStyleSheet("")
    
    def dropEvent(self, event) -> None:
        self.setStyleSheet("")
        if not event.mimeData().hasFormat(COLUMN_MIME_TYPE):
            return
        
        data = json.loads(bytes(event.mimeData().data(COLUMN_MIME_TYPE)).decode("utf-8"))
        column = data.get("column")
        if column and self._drop_callback:
            self._drop_callback(column)
        event.acceptProposedAction()


class MultiColumnDropWidget(QWidget):
    """Widget for dropping multiple columns from Data Inspector."""
    
    columns_changed = Signal(list)  # Emits list of column names
    
    def __init__(self, label: str = "Drop columns here", allow_multiple: bool = True) -> None:
        super().__init__()
        self.setAcceptDrops(True)
        self._columns: list[str] = []
        self._allow_multiple = allow_multiple
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)
        
        # Drop zone
        self.drop_zone = _DropZoneFrame(label, self._handle_drop)
        self.drop_zone.setMinimumHeight(50)
        layout.addWidget(self.drop_zone)
        
        # List of selected columns
        self.columns_list = QListWidget()
        self.columns_list.setMaximumHeight(150)
        self.columns_list.itemDoubleClicked.connect(self._remove_column_item)
        layout.addWidget(self.columns_list)
        
        # Remove all button
        remove_all_btn = QPushButton("Clear All")
        remove_all_btn.clicked.connect(self._clear_all)
        remove_all_btn.setMaximumWidth(100)
        layout.addWidget(remove_all_btn)
    
    def _handle_drop(self, column_name: str) -> None:
        """Handle column drop."""
        self._add_column(column_name)
    
    def _add_column(self, column_name: str) -> None:
        """Add a column to the list if not already present."""
        if not self._allow_multiple:
            # If single column mode, replace existing
            self._columns.clear()
            self.columns_list.clear()
            self._columns.append(column_name)
        else:
            # Add only if not already present
            if column_name not in self._columns:
                self._columns.append(column_name)
            else:
                return  # Already exists
        
        # Update list widget
        item = QListWidgetItem(column_name)
        item.setData(Qt.UserRole, column_name)
        self.columns_list.addItem(item)
        
        # Update drop zone label
        if self._columns:
            self.drop_zone.set_label_text(f"{len(self._columns)} column(s) selected")
            self.drop_zone.set_label_style("color: #4ec9b0; font-size: 11px;")
        else:
            self.drop_zone.set_label_text("Drop columns here")
            self.drop_zone.set_label_style("color: #888888; font-size: 11px;")
        
        self.columns_changed.emit(self._columns.copy())
    
    def _remove_column_item(self, item: QListWidgetItem) -> None:
        """Remove a column when double-clicked."""
        column_name = item.data(Qt.UserRole)
        if column_name in self._columns:
            self._columns.remove(column_name)
        self.columns_list.takeItem(self.columns_list.row(item))
        
        # Update drop zone label
        if self._columns:
            self.drop_zone.set_label_text(f"{len(self._columns)} column(s) selected")
            self.drop_zone.set_label_style("color: #4ec9b0; font-size: 11px;")
        else:
            self.drop_zone.set_label_text("Drop columns here")
            self.drop_zone.set_label_style("color: #888888; font-size: 11px;")
        
        self.columns_changed.emit(self._columns.copy())
    
    def _clear_all(self) -> None:
        """Clear all columns."""
        self._columns.clear()
        self.columns_list.clear()
        self.drop_zone.set_label_text("Drop columns here")
        self.drop_zone.set_label_style("color: #888888; font-size: 11px;")
        self.columns_changed.emit([])
    
    def set_columns(self, columns: list[str]) -> None:
        """Set the columns list."""
        self._columns = columns.copy() if columns else []
        self.columns_list.clear()
        
        for col in self._columns:
            item = QListWidgetItem(col)
            item.setData(Qt.UserRole, col)
            self.columns_list.addItem(item)
        
        # Update drop zone label
        if self._columns:
            self.drop_zone.set_label_text(f"{len(self._columns)} column(s) selected")
            self.drop_zone.set_label_style("color: #4ec9b0; font-size: 11px;")
        else:
            self.drop_zone.set_label_text("Drop columns here")
            self.drop_zone.set_label_style("color: #888888; font-size: 11px;")
    
    def get_columns(self) -> list[str]:
        """Get the current list of column names."""
        return self._columns.copy()


class QualityScoreGauge(QWidget):
    """Circular gauge widget displaying dataset quality score (0-100)."""
    
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._score: float = 0.0
        self._breakdown: Optional[Dict[str, Any]] = None
        self.setMinimumSize(120, 120)
        self.setMaximumSize(120, 120)
        self.setToolTip("Click for detailed breakdown")
    
    def set_score(self, score: float, breakdown: Optional[Dict[str, Any]] = None) -> None:
        """Set the quality score and optional breakdown."""
        self._score = max(0.0, min(100.0, score))
        self._breakdown = breakdown
        self.update()
    
    def get_score(self) -> float:
        """Get the current quality score."""
        return self._score
    
    def paintEvent(self, event) -> None:
        """Paint the circular gauge."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        # Get widget dimensions
        width = self.width()
        height = self.height()
        size = min(width, height)
        center_x = width / 2
        center_y = height / 2
        radius = (size - 20) / 2
        
        # Determine color based on score
        if self._score < 60:
            color = QColor(220, 53, 69)  # Red
        elif self._score < 80:
            color = QColor(255, 193, 7)  # Yellow/Orange
        else:
            color = QColor(40, 167, 69)  # Green
        
        # Draw background circle (gray)
        bg_pen = QPen(QColor(60, 60, 60), 8)
        painter.setPen(bg_pen)
        painter.drawArc(
            int(center_x - radius),
            int(center_y - radius),
            int(radius * 2),
            int(radius * 2),
            0,
            5760  # 360 * 16 (Qt uses 1/16 degree units)
        )
        
        # Draw score arc
        score_pen = QPen(color, 8)
        score_pen.setCapStyle(Qt.RoundCap)
        painter.setPen(score_pen)
        
        # Calculate angle (0-360 degrees, converted to 1/16 degree units)
        angle = int((self._score / 100.0) * 5760)
        start_angle = 90 * 16  # Start at top (12 o'clock)
        span_angle = -angle  # Negative for clockwise
        
        painter.drawArc(
            int(center_x - radius),
            int(center_y - radius),
            int(radius * 2),
            int(radius * 2),
            start_angle,
            span_angle
        )
        
        # Draw score text
        painter.setPen(QColor(255, 255, 255))
        font = QFont("Arial", 16, QFont.Bold)
        painter.setFont(font)
        
        score_text = f"{int(self._score)}"
        font_metrics = QFontMetrics(font)
        text_rect = font_metrics.boundingRect(score_text)
        text_x = center_x - text_rect.width() / 2
        text_y = center_y + text_rect.height() / 4
        painter.drawText(int(text_x), int(text_y), score_text)
        
        # Draw label
        label_font = QFont("Arial", 8)
        painter.setFont(label_font)
        painter.setPen(QColor(200, 200, 200))
        label_text = "Quality"
        label_metrics = QFontMetrics(label_font)
        label_rect = label_metrics.boundingRect(label_text)
        label_x = center_x - label_rect.width() / 2
        label_y = center_y + radius / 2 + 10
        painter.drawText(int(label_x), int(label_y), label_text)
    
    def mousePressEvent(self, event) -> None:
        """Show detailed breakdown in a tooltip or dialog."""
        if self._breakdown:
            from PySide6.QtWidgets import QToolTip
            
            # Build tooltip text
            tooltip_lines = [f"Quality Score: {self._score:.1f}/100", ""]
            
            if "issues_by_category" in self._breakdown:
                issues_by_cat = self._breakdown["issues_by_category"]
                for category, issues in issues_by_cat.items():
                    critical = sum(1 for i in issues if i.severity == "critical")
                    moderate = sum(1 for i in issues if i.severity == "moderate")
                    minor = sum(1 for i in issues if i.severity == "minor")
                    tooltip_lines.append(f"{category}:")
                    if critical > 0:
                        tooltip_lines.append(f"  Critical: {critical}")
                    if moderate > 0:
                        tooltip_lines.append(f"  Moderate: {moderate}")
                    if minor > 0:
                        tooltip_lines.append(f"  Minor: {minor}")
                    tooltip_lines.append("")
            
            tooltip_text = "\n".join(tooltip_lines)
            QToolTip.showText(event.globalPos(), tooltip_text, self)
        
        super().mousePressEvent(event)


class ExpandableIssueGroup(QGroupBox):
    """Expandable group box for displaying data quality issues by category."""
    
    def __init__(self, title: str, parent=None) -> None:
        super().__init__(title, parent)
        self.setCheckable(True)
        self.setChecked(False)  # Collapsed by default
        self.toggled.connect(self._on_toggled)
        
        self.content_widget = QWidget()
        self.content_layout = QVBoxLayout(self.content_widget)
        self.content_layout.setContentsMargins(8, 8, 8, 8)
        self.content_layout.setSpacing(8)
        
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(8, 20, 8, 8)
        main_layout.addWidget(self.content_widget)
        
        self._issue_count_label = QLabel("0 issues")
        self._issue_count_label.setStyleSheet("color: #888; font-size: 10px;")
        main_layout.addWidget(self._issue_count_label)
        
        self.content_widget.hide()
        self._issues = []
    
    def _on_toggled(self, checked: bool) -> None:
        """Handle expand/collapse."""
        self.content_widget.setVisible(checked)
    
    def set_issues(self, issues: list) -> None:
        """Set the issues to display."""
        self._issues = issues
        
        # Clear existing content
        while self.content_layout.count():
            child = self.content_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()
        
        if not issues:
            self._issue_count_label.setText("No issues")
            self.setStyleSheet("QGroupBox { font-weight: bold; margin-top: 8px; padding-top: 12px; } QGroupBox::title { subcontrol-origin: margin; left: 8px; }")
            return
        
        # Update count
        critical = sum(1 for i in issues if i.severity == "critical")
        moderate = sum(1 for i in issues if i.severity == "moderate")
        minor = sum(1 for i in issues if i.severity == "minor")
        
        count_text = f"{len(issues)} issue(s)"
        if critical > 0:
            count_text += f" - {critical} critical"
        elif moderate > 0:
            count_text += f" - {moderate} moderate"
        self._issue_count_label.setText(count_text)
        
        # Set color based on severity
        if critical > 0:
            color = "#dc3545"  # Red
        elif moderate > 0:
            color = "#ffc107"  # Yellow
        else:
            color = "#17a2b8"  # Blue
        
        self.setStyleSheet(f"""
            QGroupBox {{
                font-weight: bold;
                margin-top: 8px;
                padding-top: 12px;
                border: 1px solid {color};
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 8px;
                color: {color};
            }}
        """)
        
        # Sort issues by severity (critical first)
        severity_order = {"critical": 0, "moderate": 1, "minor": 2}
        sorted_issues = sorted(issues, key=lambda x: severity_order.get(x.severity, 3))
        
        # Add issue widgets
        for issue in sorted_issues:
            issue_widget = self._create_issue_widget(issue)
            self.content_layout.addWidget(issue_widget)
        
        # Auto-expand if there are critical issues
        if critical > 0:
            self.setChecked(True)
    
    def _create_issue_widget(self, issue) -> QWidget:
        """Create a widget for displaying a single issue."""
        container = QFrame()
        container.setFrameShape(QFrame.StyledPanel)
        container.setFrameShadow(QFrame.Raised)
        
        layout = QVBoxLayout(container)
        layout.setContentsMargins(10, 8, 8, 8)
        layout.setSpacing(6)
        
        # Severity indicator and title
        header_layout = QHBoxLayout()
        
        # Severity color indicator
        severity_colors = {
            "critical": "#dc3545",
            "moderate": "#ffc107",
            "minor": "#17a2b8"
        }
        color = severity_colors.get(issue.severity, "#888")
        
        severity_indicator = QLabel("●")
        severity_indicator.setStyleSheet(f"color: {color}; font-size: 16px; font-weight: bold;")
        severity_indicator.setMaximumWidth(20)
        header_layout.addWidget(severity_indicator)
        
        title_label = QLabel(issue.title)
        title_label.setStyleSheet(f"font-weight: bold; color: {color}; font-size: 12px;")
        title_label.setWordWrap(True)
        header_layout.addWidget(title_label, 1)
        
        layout.addLayout(header_layout)
        
        # Description
        desc_label = QLabel(issue.description)
        desc_label.setStyleSheet("color: #ccc; font-size: 11px;")
        desc_label.setWordWrap(True)
        layout.addWidget(desc_label)
        
        # Impact
        impact_label = QLabel(f"Impact: {issue.impact}")
        impact_label.setStyleSheet("color: #aaa; font-size: 10px; font-style: italic;")
        impact_label.setWordWrap(True)
        layout.addWidget(impact_label)
        
        # Recommendations
        if issue.recommendations:
            rec_label = QLabel("Recommendations:")
            rec_label.setStyleSheet("color: #4a9eff; font-size: 10px; font-weight: bold; margin-top: 4px;")
            layout.addWidget(rec_label)
            
            for rec in issue.recommendations:
                rec_item = QLabel(f"• {rec}")
                rec_item.setStyleSheet("color: #bbb; font-size: 10px; margin-left: 10px;")
                rec_item.setWordWrap(True)
                layout.addWidget(rec_item)
        
        # Affected features (if any)
        if issue.affected_features and len(issue.affected_features) > 0:
            features_text = ", ".join(issue.affected_features[:5])
            if len(issue.affected_features) > 5:
                features_text += f" (+{len(issue.affected_features) - 5} more)"
            features_label = QLabel(f"Affected: {features_text}")
            features_label.setStyleSheet("color: #888; font-size: 9px; margin-top: 4px;")
            features_label.setWordWrap(True)
            layout.addWidget(features_label)
        
        return container


class _DatasetMeta:
    """Lightweight metadata for a dataset (no DataFrame reference)."""
    __slots__ = ("dataset_id", "name", "columns", "dtypes", "row_count", "col_count",
                 "target_column", "problem_type", "intent_label", "shape_text")

    def __init__(self, ref: DatasetRef) -> None:
        self.dataset_id: str = ref.dataset_id
        self.name: str = ref.name
        df = ref.dataframe
        if df is None:
            self.columns: list[str] = []
            self.dtypes: dict[str, str] = {}
            self.row_count: int = 0
            self.col_count: int = 0
        else:
            self.columns = list(df.columns)
            self.dtypes = {col: str(df[col].dtype) for col in df.columns}
            self.row_count = len(df.index)
            self.col_count = len(df.columns)
        self.target_column: Optional[str] = getattr(ref, "target_column", None)
        self.problem_type: Optional[str] = getattr(ref, "problem_type", None)
        self.intent_label: Optional[str] = getattr(ref, "intent_label", None)
        self.shape_text: str = f"{self.row_count} rows × {self.col_count} cols"


class DataInspector(QWidget):
    dataset_double_clicked = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self._dataset_metas: Dict[str, _DatasetMeta] = {}
        self._current_dataset_id: Optional[str] = None
        self._cached_column_widths: list[int] = []
        self._preview_loaded: bool = False
        self._column_fit_timer = QTimer(self)
        self._column_fit_timer.setSingleShot(True)
        self._column_fit_timer.timeout.connect(self._apply_table_fit_impl)

        # Callback to fetch a DataFrame on demand: (dataset_id) -> Optional[pd.DataFrame]
        self._dataframe_provider: Optional[Any] = None

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(8, 8, 8, 8)

        # ── Controls toolbar ─────────────────────────────────────────────────
        toolbar = QWidget()
        toolbar.setFixedHeight(40)
        toolbar.setStyleSheet("""
            QWidget#di_toolbar {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #202020, stop:1 #1a1a1a);
                border-bottom: 1px solid #2a2a2a;
            }
        """)
        toolbar.setObjectName("di_toolbar")
        controls_layout = QHBoxLayout(toolbar)
        controls_layout.setContentsMargins(12, 0, 12, 0)
        controls_layout.setSpacing(10)

        # ── Row limit ────────────────────────────────────────────────────────
        rows_lbl = QLabel("⬛ Rows")
        rows_lbl.setStyleSheet(
            "color: #555555; font-size: 10px; font-weight: 600; letter-spacing: 0.5px; background: transparent;"
        )
        self.row_spinner = QSpinBox()
        self.row_spinner.setRange(10, 10000)
        self.row_spinner.setValue(200)
        self.row_spinner.setFixedWidth(72)
        self.row_spinner.setFixedHeight(26)
        self.row_spinner.setToolTip("Maximum number of rows to preview")
        self.row_spinner.setStyleSheet("""
            QSpinBox {
                background-color: #2a2a2a;
                color: #cccccc;
                border: 1px solid #383838;
                border-radius: 4px;
                padding: 2px 6px;
                font-size: 11px;
                selection-background-color: #094771;
            }
            QSpinBox:hover  { border-color: #4a4a4a; }
            QSpinBox:focus  { border-color: #007acc; }
            QSpinBox::up-button, QSpinBox::down-button {
                width: 16px;
                background: transparent;
                border: none;
            }
            QSpinBox::up-arrow   { image: none; width: 0; }
            QSpinBox::down-arrow { image: none; width: 0; }
        """)
        self.row_spinner.valueChanged.connect(self._refresh_preview)
        controls_layout.addWidget(rows_lbl)
        controls_layout.addWidget(self.row_spinner)

        # ── Divider ──────────────────────────────────────────────────────────
        div1 = QFrame()
        div1.setFrameShape(QFrame.Shape.VLine)
        div1.setFixedWidth(1)
        div1.setFixedHeight(20)
        div1.setStyleSheet("background: #2e2e2e;")
        controls_layout.addWidget(div1)

        controls_layout.addStretch()

        # ── Dataset info badge (populated later) ─────────────────────────────
        self._toolbar_info_label = QLabel("")
        self._toolbar_info_label.setStyleSheet(
            "color: #3d3d3d; font-size: 10px; font-family: 'Consolas', monospace; background: transparent;"
        )
        controls_layout.addWidget(self._toolbar_info_label)

        # ── Divider ──────────────────────────────────────────────────────────
        div2 = QFrame()
        div2.setFrameShape(QFrame.Shape.VLine)
        div2.setFixedWidth(1)
        div2.setFixedHeight(20)
        div2.setStyleSheet("background: #2e2e2e;")
        controls_layout.addWidget(div2)

        # ── Column fit slider ────────────────────────────────────────────────
        fit_lbl = QLabel("⟺ Column fit")
        fit_lbl.setStyleSheet(
            "color: #555555; font-size: 10px; font-weight: 600; letter-spacing: 0.5px; background: transparent;"
        )
        self.column_fit_slider = QSlider(Qt.Horizontal)
        self.column_fit_slider.setRange(0, 100)
        self.column_fit_slider.setValue(100)  # Default: stretch to fill view
        self.column_fit_slider.setFixedWidth(110)
        self.column_fit_slider.setFixedHeight(18)
        self.column_fit_slider.setToolTip(
            "Right: stretch columns to fill view\nLeft: natural content widths"
        )
        self.column_fit_slider.setStyleSheet("""
            QSlider::groove:horizontal {
                height: 3px;
                background: #2e2e2e;
                border-radius: 2px;
            }
            QSlider::sub-page:horizontal {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #005a9e, stop:1 #4da6ff);
                border-radius: 2px;
            }
            QSlider::handle:horizontal {
                background: #4da6ff;
                border: 2px solid #1a1a1a;
                width: 12px;
                height: 12px;
                margin: -5px 0;
                border-radius: 6px;
            }
            QSlider::handle:horizontal:hover {
                background: #76beff;
                border-color: #1a1a1a;
            }
        """)
        self.column_fit_slider.valueChanged.connect(self._apply_table_fit_debounced)
        controls_layout.addWidget(fit_lbl)
        controls_layout.addWidget(self.column_fit_slider)

        main_layout.addWidget(toolbar)


        # --- Stacked: loading overlay vs content splitter ---
        from PySide6.QtWidgets import QStackedWidget
        self._stack = QStackedWidget()
        main_layout.addWidget(self._stack, 1)

        # Page 0: loading placeholder
        loading_page = QWidget()
        loading_layout = QVBoxLayout(loading_page)
        loading_layout.setAlignment(Qt.AlignCenter)
        self._loading_label = QLabel("Loading dataset...")
        self._loading_label.setAlignment(Qt.AlignCenter)
        self._loading_label.setStyleSheet("color: #888; font-size: 14px;")
        loading_layout.addWidget(self._loading_label)
        self._stack.addWidget(loading_page)

        # Page 1: actual content splitter
        splitter = QSplitter(Qt.Horizontal)
        self._stack.addWidget(splitter)

        # ── Left panel: global scroll wraps all sections ────────────────
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        left_scroll.setFrameShape(QFrame.Shape.NoFrame)
        left_scroll.setStyleSheet("""
            QScrollArea { background-color: #1e1e1e; border: none; }
            QScrollBar:vertical {
                background: #1e1e1e; width: 5px; margin: 0;
            }
            QScrollBar::handle:vertical {
                background: #4a4a4a; border-radius: 2px; min-height: 20px;
            }
            QScrollBar::handle:vertical:hover { background: #666; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
        """)

        left_container = QWidget()
        left_container.setStyleSheet("background-color: #1e1e1e;")
        # Preferred vertical policy: content reports its natural height so the
        # scroll area knows when to scroll rather than stretching to fill viewport.
        left_container.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        left_layout = QVBoxLayout(left_container)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)

        # ── Helper: styled section header ────────────────────────────────
        def _section_header(title: str, right_widget=None) -> QWidget:
            hdr = QWidget()
            hdr.setFixedHeight(30)
            hdr.setStyleSheet("background-color: #252526; border-bottom: 1px solid #2a2a2a;")
            hl = QHBoxLayout(hdr)
            hl.setContentsMargins(10, 0, 8, 0)
            lbl = QLabel(title)
            lbl.setStyleSheet(
                "color: #7a7a7a; font-size: 10px; font-weight: 700; letter-spacing: 0.8px; background: transparent;"
            )
            hl.addWidget(lbl)
            hl.addStretch()
            if right_widget:
                hl.addWidget(right_widget)
            return hdr

        # ── DATASETS section ─────────────────────────────────────────────
        left_layout.addWidget(_section_header("DATASETS"))

        ds_body = QWidget()
        ds_body.setStyleSheet("background-color: #1e1e1e;")
        ds_body.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        ds_body_layout = QVBoxLayout(ds_body)
        ds_body_layout.setContentsMargins(0, 4, 0, 4)
        ds_body_layout.setSpacing(4)

        self.dataset_list = DatasetListWidget()
        self.dataset_list.itemDoubleClicked.connect(self._emit_dataset_double_click)
        self.dataset_list.currentItemChanged.connect(self._handle_dataset_selection)
        ds_body_layout.addWidget(self.dataset_list)

        self.dataset_info = QLabel("")
        self.dataset_info.setStyleSheet(
            "color: #5a5a5a; font-size: 11px; padding: 2px 10px 4px 10px; background: transparent;"
        )
        ds_body_layout.addWidget(self.dataset_info)
        left_layout.addWidget(ds_body)

        # separator
        _sep1 = QFrame()
        _sep1.setFrameShape(QFrame.Shape.HLine)
        _sep1.setFixedHeight(1)
        _sep1.setStyleSheet("background-color: #2a2a2a;")
        left_layout.addWidget(_sep1)

        # ── FEATURES section ─────────────────────────────────────────────
        self._col_count_label = QLabel("")
        self._col_count_label.setStyleSheet(
            "color: #4a4a4a; font-size: 10px; background: transparent;"
        )
        left_layout.addWidget(_section_header("FEATURES", self._col_count_label))

        feat_body = QWidget()
        feat_body.setStyleSheet("background-color: #1e1e1e;")
        feat_body.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        feat_body_layout = QVBoxLayout(feat_body)
        feat_body_layout.setContentsMargins(8, 6, 8, 6)
        feat_body_layout.setSpacing(6)

        # Column search
        self._col_search = QLineEdit()
        self._col_search.setPlaceholderText("Filter features...")
        self._col_search.setStyleSheet("""
            QLineEdit {
                background-color: #2c2c2c;
                color: #cccccc;
                border: 1px solid #3a3a3a;
                border-radius: 3px;
                padding: 4px 8px;
                font-size: 11px;
            }
            QLineEdit:focus { border-color: #4ec9b0; }
            QLineEdit::placeholder { color: #555; }
        """)
        self._col_search.textChanged.connect(
            lambda txt: self.column_list.filter(txt)
        )
        feat_body_layout.addWidget(self._col_search)

        # Dtype legend
        legend = QLabel(
            "<span style='color:#7db8e8'>■</span> Numeric &nbsp;"
            "<span style='color:#d4a96a'>■</span> Text &nbsp;"
            "<span style='color:#7de89a'>■</span> Bool &nbsp;"
            "<span style='color:#c07de8'>■</span> Date"
        )
        legend.setTextFormat(Qt.RichText)
        legend.setStyleSheet("font-size: 10px; color: #4a4a4a; background: transparent; padding: 0px 2px;")
        feat_body_layout.addWidget(legend)

        # Column list — expands to fill remaining space; its own scrollbar handles overflow
        self.column_list = ColumnListWidget()
        self.column_list.setEnabled(False)
        feat_body_layout.addWidget(self.column_list, 1)  # stretch=1 so it fills feat_body

        left_layout.addWidget(feat_body, 1)  # stretch=1 so features fill remaining left panel

        # Keep old text areas for backward compatibility (hidden by default)
        self.imbalance_summary = QTextEdit()
        self.imbalance_summary.setReadOnly(True)
        self.imbalance_summary.hide()

        self.missing_summary = QTextEdit()
        self.missing_summary.setReadOnly(True)
        self.missing_summary.hide()

        left_scroll.setWidget(left_container)
        left_scroll.setMinimumWidth(220)
        splitter.addWidget(left_scroll)
        splitter.setStretchFactor(0, 1)  # left panel gets reasonable share

        self.preview_table = QTableView()
        self.preview_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.preview_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.preview_table.setAlternatingRowColors(True)
        # Allow full-width table with horizontal scroll: columns size to content, no stretch-to-fit
        header = self.preview_table.horizontalHeader()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setMinimumSectionSize(80)
        self.preview_table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.preview_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        # Right-panel stack: page 0 = empty state with SVG, page 1 = preview table
        from PySide6.QtWidgets import QStackedWidget as _SW
        from PySide6.QtSvgWidgets import QSvgWidget
        self._preview_stack = _SW()

        _empty_svg = b"""<?xml version="1.0" ?>
<svg fill="#3c3c3c" width="800px" height="800px" viewBox="0 0 96 96" xmlns="http://www.w3.org/2000/svg">
  <path d="M82.2422,25.7578l-24-24A5.9956,5.9956,0,0,0,54,0H18a5.9966,5.9966,0,0,0-6,6V90a5.9966,5.9966,0,0,0,6,6H78a5.9966,5.9966,0,0,0,6-6V30A5.9958,5.9958,0,0,0,82.2422,25.7578ZM24,84V12H48V30a5.9966,5.9966,0,0,0,6,6H72V84Z" stroke="#3c3c3c" stroke-width="0.3" fill="#3c3c3c"/>
  <line x1="48" y1="12" x2="48" y2="84" stroke="#3c3c3c" stroke-width="2.8" stroke-linecap="round"/>
  <line x1="24" y1="26.4" x2="72" y2="26.4" stroke="#3c3c3c" stroke-width="2.8" stroke-linecap="round"/>
  <line x1="24" y1="40.8" x2="72" y2="40.8" stroke="#3c3c3c" stroke-width="2.8" stroke-linecap="round"/>
  <line x1="24" y1="55.2" x2="72" y2="55.2" stroke="#3c3c3c" stroke-width="2.8" stroke-linecap="round"/>
  <line x1="24" y1="69.6" x2="72" y2="69.6" stroke="#3c3c3c" stroke-width="2.8" stroke-linecap="round"/>
</svg>"""
        preview_empty = QWidget()
        preview_empty_layout = QVBoxLayout(preview_empty)
        preview_empty_layout.setAlignment(Qt.AlignCenter)
        preview_empty_layout.setSpacing(14)
        _svg = QSvgWidget()
        _svg.load(_empty_svg)
        _svg.setFixedSize(130, 130)
        preview_empty_layout.addWidget(_svg, 0, Qt.AlignCenter)
        _hint = QLabel("Select a dataset to preview")
        _hint.setAlignment(Qt.AlignCenter)
        _hint.setStyleSheet("color: #4a4a4a; font-size: 13px;")
        preview_empty_layout.addWidget(_hint)
        self._preview_stack.addWidget(preview_empty)   # index 0 — empty state
        self._preview_stack.addWidget(self.preview_table)  # index 1 — data
        self._preview_stack.setCurrentIndex(0)

        splitter.addWidget(self._preview_stack)
        splitter.setStretchFactor(1, 3)
        splitter.setSizes([280, 700])  # sensible default: left panel 280px

        # Start on loading page (switches to content once update_datasets is called)
        self._stack.setCurrentIndex(0)
        self._loading_label.setText("Select a dataset to preview")

    def _apply_table_fit_debounced(self) -> None:
        """Debounce slider so we don't recompute on every pixel (smoother, less lag)."""
        if not self._column_fit_timer.isActive():
            self._column_fit_timer.start(60)

    def _apply_table_fit(self) -> None:
        """Called after refresh or when debounce fires. Applies current slider value (no debounce)."""
        self._column_fit_timer.stop()
        self._apply_table_fit_impl()

    def _apply_table_fit_impl(self) -> None:
        """Apply column fit: 0 = full expand, 100 = full compress, middle = blended widths."""
        header = self.preview_table.horizontalHeader()
        value = self.column_fit_slider.value() if hasattr(self, "column_fit_slider") else 0
        n_cols = header.count()
        if n_cols == 0:
            return
        if value >= 99:
            header.setStretchLastSection(True)
            header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
            return
        if value <= 1:
            self._cached_column_widths = []
            header.setStretchLastSection(False)
            header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
            header.setMinimumSectionSize(80)
            QTimer.singleShot(80, self._cache_and_apply_blend)
            return
        # Middle: use blended widths from cache
        viewport_w = self.preview_table.viewport().width()
        if len(self._cached_column_widths) != n_cols:
            header.setStretchLastSection(False)
            header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
            header.setMinimumSectionSize(80)
            QTimer.singleShot(80, self._cache_and_apply_blend)
            return
        total_natural = sum(self._cached_column_widths)
        if total_natural <= 0:
            return
        s = value / 100.0
        target_total = (1.0 - s) * total_natural + s * viewport_w
        factor = target_total / total_natural
        min_w = 80
        self.preview_table.setUpdatesEnabled(False)
        try:
            header.setStretchLastSection(False)
            header.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
            for i in range(n_cols):
                w = max(min_w, int(self._cached_column_widths[i] * factor))
                header.resizeSection(i, w)
        finally:
            self.preview_table.setUpdatesEnabled(True)

    def _cache_and_apply_blend(self) -> None:
        """Cache current section sizes (after ResizeToContents layout), then re-apply blend if slider in middle."""
        header = self.preview_table.horizontalHeader()
        n_cols = header.count()
        if n_cols == 0:
            return
        self._cached_column_widths = [header.sectionSize(i) for i in range(n_cols)]
        value = self.column_fit_slider.value() if hasattr(self, "column_fit_slider") else 0
        if 1 < value < 99:
            self._apply_table_fit_impl()

    def set_dataframe_provider(self, provider) -> None:
        """Set the callback used to fetch a DataFrame on demand.

        ``provider`` signature: ``(dataset_id: str) -> Optional[pd.DataFrame]``
        """
        self._dataframe_provider = provider

    def _fetch_dataframe(self, dataset_id: str) -> Optional[pd.DataFrame]:
        """Fetch a DataFrame via the provider (on demand, not stored)."""
        if self._dataframe_provider is None:
            return None
        try:
            return self._dataframe_provider(dataset_id)
        except Exception:
            return None

    def update_datasets(self, datasets: list[DatasetRef]) -> None:
        current_id = self._current_dataset_id
        # Store only lightweight metadata — drop DataFrame references immediately
        self._dataset_metas = {ref.dataset_id: _DatasetMeta(ref) for ref in datasets}
        self.dataset_list.clear()
        for ref in datasets:
            intent = getattr(ref, "intent_label", None) or ""
            item = QListWidgetItem()
            item.setText("")
            item.setData(Qt.UserRole, ref.dataset_id)
            item.setData(Qt.UserRole + 1, ref.name)
            item.setSizeHint(QSize(0, 52))
            self.dataset_list.addItem(item)
            self.dataset_list.setItemWidget(
                item,
                _make_panel_item_widget(ref.name, ref.shape_text, badge=intent),
            )
            if current_id == ref.dataset_id:
                self.dataset_list.setCurrentItem(item)
        if current_id and current_id in self._dataset_metas:
            # Re-select previously viewed dataset (no extra load if already loaded)
            self.display_dataset(current_id)
        else:
            # Show content page (with dataset list visible) but don't auto-load any preview
            self._current_dataset_id = None
            self._preview_loaded = False
            self.preview_table.setModel(None)
            self.column_list.clear()
            self.column_list.setEnabled(False)
            self._col_count_label.setText("")
            self._col_search.clear()
            self.dataset_info.setText("")
            # Show content page (dataset list visible) with SVG in the preview panel
            self._stack.setCurrentIndex(1)
            self._preview_stack.setCurrentIndex(0)

    def display_dataset(self, dataset_id: str) -> None:
        meta = self._dataset_metas.get(dataset_id)
        if not meta:
            return
        # Release previous preview to free memory immediately
        if self._current_dataset_id != dataset_id:
            self.preview_table.setModel(None)
        self._current_dataset_id = dataset_id
        self.column_list.set_columns(dataset_id, list(meta.columns), meta.dtypes)
        self.column_list.setEnabled(True)
        self._col_count_label.setText(f"{meta.col_count} cols")
        self._col_search.clear()
        self._preview_loaded = False
        # Update toolbar info badge
        if hasattr(self, "_toolbar_info_label"):
            rows_str = f"{meta.row_count:,}" if meta.row_count else "?"
            self._toolbar_info_label.setText(
                f"{meta.name}  ·  {rows_str} rows × {meta.col_count} cols"
            )
            self._toolbar_info_label.setStyleSheet(
                "color: #4a4a4a; font-size: 10px; font-family: 'Consolas', monospace; background: transparent;"
            )
        # If the tab is currently visible, load the preview now
        if self.isVisible():
            self._refresh_preview()
        else:
            # Show loading placeholder — will load when tab becomes visible
            self._stack.setCurrentIndex(0)
            self._loading_label.setText(f"Loading {meta.name}...")

    def set_target_hint(
        self,
        dataset_id: str,
        column: Optional[str],
        problem_type: Optional[str],
        problem_source: Optional[str],
        warning: Optional[str],
    ) -> None:
        """No-op: target configuration removed from Data Inspector."""
        pass

    def _emit_dataset_double_click(self, item: QListWidgetItem) -> None:
        dataset_id = item.data(Qt.UserRole)
        if dataset_id:
            self.dataset_double_clicked.emit(dataset_id)

    def _handle_dataset_selection(self, current: Optional[QListWidgetItem], previous: Optional[QListWidgetItem]) -> None:
        if current:
            dataset_id = current.data(Qt.UserRole)
            if dataset_id:
                self.display_dataset(dataset_id)
        else:
            self._current_dataset_id = None
            self._preview_loaded = False
            self.preview_table.setModel(None)
            self.column_list.clear()
            self.column_list.setEnabled(False)
            self._col_count_label.setText("")
            self._col_search.clear()
            self.dataset_info.setText("")
            if hasattr(self, "_toolbar_info_label"):
                self._toolbar_info_label.setText("")
            self.imbalance_summary.clear()
            self.missing_summary.clear()
            self._stack.setCurrentIndex(1)
            self._preview_stack.setCurrentIndex(0)

    def _select_dataset(self, dataset_id: str) -> None:
        for i in range(self.dataset_list.count()):
            item = self.dataset_list.item(i)
            if item.data(Qt.UserRole) == dataset_id:
                self.dataset_list.setCurrentItem(item)
                break

    def on_tab_shown(self) -> None:
        """Called by MainWindow when the Data Inspector tab becomes active.

        Loads the preview for the current dataset on demand.
        """
        if self._current_dataset_id and not self._preview_loaded:
            self._refresh_preview()

    def on_tab_hidden(self) -> None:
        """Called by MainWindow when the user navigates away from the Data Inspector tab.

        Releases the preview DataFrame to free memory.
        """
        self.preview_table.setModel(None)
        self._preview_loaded = False

    def _refresh_preview(self) -> None:
        if not self._current_dataset_id:
            return
        meta = self._dataset_metas.get(self._current_dataset_id)
        if meta is None:
            return
        self._cached_column_widths = []

        # Show loading state while we fetch
        self._stack.setCurrentIndex(0)
        self._loading_label.setText(f"Loading {meta.name}...")

        # Fetch the DataFrame on demand (not stored permanently)
        df = self._fetch_dataframe(self._current_dataset_id)
        if df is None:
            self._loading_label.setText("Failed to load dataset")
            self._preview_loaded = False
            return

        limit = self.row_spinner.value()
        df_preview = df.head(limit)
        self.preview_table.setModel(DataFrameModel(df_preview))
        self._apply_table_fit()
        total_rows = meta.row_count
        shown = min(limit, total_rows)
        self.dataset_info.setText(f"Showing {shown} of {total_rows} rows")
        self._preview_loaded = True

        # Switch from loading page to content page, showing the table
        self._stack.setCurrentIndex(1)
        self._preview_stack.setCurrentIndex(1)

        # Summaries (use the already-fetched df, then let it go)
        self._update_missing_summary(df)
        self._update_imbalance_summary(df, meta)
    
    def _update_missing_summary(self, df: Optional[pd.DataFrame] = None) -> None:
        if df is None:
            self.missing_summary.clear()
            return
        missing = df.isna().sum()
        total_rows = max(len(df.index), 1)
        lines = []
        for column, count in missing.items():
            if count > 0:
                percent = (count / total_rows) * 100
                lines.append(f"{column}: {count} missing ({percent:.1f}%)")
        if not lines:
            lines = ["No missing values detected."]
        self.missing_summary.setPlainText("\n".join(lines))

    def get_dataset_config(self, dataset_id: str) -> Optional[Dict[str, Optional[str]]]:
        """Get target column and problem type for a dataset from lightweight metadata."""
        meta = self._dataset_metas.get(dataset_id)
        if meta is None:
            return None
        return {
            "target_column": meta.target_column,
            "problem_type": meta.problem_type,
        }

    def _update_imbalance_summary(self, df: Optional[pd.DataFrame] = None,
                                   meta: Optional[_DatasetMeta] = None) -> None:
        if df is None or meta is None:
            self.imbalance_summary.clear()
            return
        target = meta.target_column
        if not target or target not in df.columns:
            self.imbalance_summary.setPlainText("")
            return
        value_counts = df[target].value_counts(dropna=False)
        total = max(int(value_counts.sum()), 1)
        lines = [f"Target: {target}", ""]
        for value, count in value_counts.items():
            percent = (count / total) * 100
            label = str(value)
            lines.append(f"{label}: {count} ({percent:.1f}%)")
        self.imbalance_summary.setPlainText("\n".join(lines))

    def _update_warning(self, warning: Optional[str]) -> None:
        pass


def _fuzzy_match(query: str, text: str) -> tuple[bool, int, list[int]]:
    """Match query against text. Returns (matched, score, matched char indices).

    Substring matches rank above subsequence matches; earlier and
    word-boundary matches rank higher still.
    """
    q = query.lower()
    t = text.lower()
    if not q:
        return True, 0, []
    idx = t.find(q)
    if idx >= 0:
        score = 100 - idx
        if idx == 0:
            score += 50
        elif t[idx - 1] in " _-":
            score += 25
        return True, score, list(range(idx, idx + len(q)))
    # subsequence match — tighter spans score higher
    positions: list[int] = []
    ti = 0
    for ch in q:
        ti = t.find(ch, ti)
        if ti < 0:
            return False, 0, []
        positions.append(ti)
        ti += 1
    span = positions[-1] - positions[0] + 1
    return True, max(1, 40 - (span - len(q))), positions


class _NodeItem(QWidget):
    """A single draggable, clickable node row in the palette.

    Custom-painted with a category marker and a full-width node name.
    """

    activated = Signal(str)

    HEIGHT = 36
    _TEXT_X = 32
    _HIGHLIGHT = "#4ec9b0"

    def __init__(self, defn, accent: str, parent=None) -> None:
        super().__init__(parent)
        self._type_name = defn.type_name
        self._display_name = defn.display_name
        self._accent = QColor(accent)
        self._match_positions: list[int] = []
        self._hovered = False
        self._selected = False
        self._drag_origin = None
        self.setFixedHeight(self.HEIGHT)
        self.setCursor(Qt.PointingHandCursor)
        self.setAccessibleName(defn.display_name)
        self.setAccessibleDescription(f"{defn.category} node")
        tip = f"<b>{defn.display_name}</b><br/>{defn.category}"
        self.setToolTip(tip)

    # ── state ─────────────────────────────────────────────────────────────────

    def set_selected(self, selected: bool) -> None:
        if self._selected != selected:
            self._selected = selected
            self.update()

    def set_match(self, positions) -> None:
        self._match_positions = list(positions or [])
        self.update()

    def enterEvent(self, _e) -> None:
        self._hovered = True
        self.update()

    def leaveEvent(self, _e) -> None:
        self._hovered = False
        self.update()

    # ── painting ──────────────────────────────────────────────────────────────

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self.rect()

        if self._selected:
            bg = QColor(self._accent)
            bg.setAlpha(36)
            p.setPen(Qt.NoPen)
            p.setBrush(bg)
            p.drawRoundedRect(r.adjusted(2, 1, -2, -1), 4, 4)
        elif self._hovered:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#2a2d2e"))
            p.drawRoundedRect(r.adjusted(2, 1, -2, -1), 4, 4)

        # A compact circular category marker reads as notation, not decoration.
        p.setPen(Qt.NoPen)
        p.setBrush(self._accent)
        p.drawEllipse(QPointF(15, r.height() / 2), 4, 4)

        name_font = QFont(self.font())
        name_font.setPixelSize(14)
        fm = QFontMetrics(name_font)
        baseline = int((r.height() + fm.ascent() - fm.descent()) / 2)
        avail = r.width() - self._TEXT_X - 16
        name_color = QColor("#ffffff" if (self._selected or self._hovered) else "#cccccc")
        name_w = fm.horizontalAdvance(self._display_name)

        p.setFont(name_font)
        if name_w > avail:
            p.setPen(name_color)
            p.drawText(self._TEXT_X, baseline, fm.elidedText(self._display_name, Qt.ElideRight, avail))
        elif self._match_positions:
            x = float(self._TEXT_X)
            matched = set(self._match_positions)
            highlight = QColor(self._HIGHLIGHT)
            for i, ch in enumerate(self._display_name):
                p.setPen(highlight if i in matched else name_color)
                p.drawText(QPointF(x, baseline), ch)
                x += fm.horizontalAdvance(ch)
        else:
            p.setPen(name_color)
            p.drawText(self._TEXT_X, baseline, self._display_name)

    # ── mouse: click to add, drag to canvas ───────────────────────────────────

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.LeftButton:
            self._drag_origin = e.position().toPoint()

    def mouseReleaseEvent(self, e) -> None:
        if e.button() == Qt.LeftButton and self._drag_origin is not None:
            self.activated.emit(self._type_name)
        self._drag_origin = None

    def mouseMoveEvent(self, e) -> None:
        if (
            self._drag_origin is None
            or (e.position().toPoint() - self._drag_origin).manhattanLength() <= 6
        ):
            return
        type_name = self._type_name
        mime = QMimeData()
        mime.setData(NODE_MIME_TYPE, type_name.encode("utf-8"))
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.setPixmap(self.grab())
        drag.setHotSpot(e.position().toPoint())
        self._drag_origin = None
        result = drag.exec(Qt.CopyAction)
        # `self` may have been destroyed while the drag ran (popup palettes
        # close on focus loss) — only touch globals from here on.
        if result == Qt.CopyAction:
            cm = get_global_config_manager()
            if cm is not None:
                try:
                    cm.add_recent_node(type_name)
                except Exception:
                    pass


class _SectionHeader(QWidget):
    """Clickable, collapsible category header: arrow, colour dot, title, count."""

    clicked = Signal()

    HEIGHT = 26

    def __init__(self, title: str, accent: str, count: int, parent=None) -> None:
        super().__init__(parent)
        self._title = title.upper()
        self._accent = QColor(accent)
        self._count = count
        self._collapsed = False
        self._hovered = False
        self.setFixedHeight(self.HEIGHT)
        self.setCursor(Qt.PointingHandCursor)

    def set_collapsed(self, collapsed: bool) -> None:
        if self._collapsed != collapsed:
            self._collapsed = collapsed
            self.update()

    def set_count(self, count: int) -> None:
        if self._count != count:
            self._count = count
            self.update()

    def enterEvent(self, _e) -> None:
        self._hovered = True
        self.update()

    def leaveEvent(self, _e) -> None:
        self._hovered = False
        self.update()

    def mouseReleaseEvent(self, e) -> None:
        if e.button() == Qt.LeftButton:
            self.clicked.emit()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self.rect()

        # hairline under the header
        p.setPen(QColor("#2a2a2a"))
        p.drawLine(2, r.height() - 1, r.width() - 2, r.height() - 1)

        # disclosure arrow
        arrow_font = QFont(self.font())
        arrow_font.setPixelSize(9)
        p.setFont(arrow_font)
        p.setPen(QColor("#9a9a9a" if self._hovered else "#6a6a6a"))
        p.drawText(QRect(4, 0, 14, r.height()), Qt.AlignCenter, "▸" if self._collapsed else "▾")

        # category colour dot
        p.setPen(Qt.NoPen)
        p.setBrush(self._accent)
        p.drawEllipse(QPointF(25, r.height() / 2), 3, 3)

        # title
        title_font = QFont(self.font())
        title_font.setPixelSize(10)
        title_font.setBold(True)
        title_font.setLetterSpacing(QFont.AbsoluteSpacing, 1.0)
        p.setFont(title_font)
        p.setPen(QColor("#c0c8c6" if self._hovered else "#8f9b99"))
        fm = QFontMetrics(title_font)
        baseline = int((r.height() + fm.ascent() - fm.descent()) / 2)
        p.drawText(35, baseline, self._title)

        # item count, right-aligned
        count_font = QFont(self.font())
        count_font.setPixelSize(10)
        p.setFont(count_font)
        p.setPen(QColor("#5a5a5a"))
        cfm = QFontMetrics(count_font)
        count_text = str(self._count)
        p.drawText(r.width() - 8 - cfm.horizontalAdvance(count_text), baseline, count_text)


class _PaletteSection(QWidget):
    """A category header plus its node rows. Collapsible by clicking the header.

    While a search is active, sections are forced open so matches stay visible;
    the user's collapse choice is restored when the search is cleared.
    """

    def __init__(self, title: str, accent: str, items: list, on_toggle=None, parent=None) -> None:
        super().__init__(parent)
        self.items = items
        self.collapsed = False          # the user's choice
        self._searching = False
        self._on_toggle = on_toggle

        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        self.header = _SectionHeader(title, accent, len(items))
        self.header.clicked.connect(self._toggle)
        v.addWidget(self.header)

        self.body = QWidget()
        bv = QVBoxLayout(self.body)
        bv.setContentsMargins(0, 5, 0, 10)
        bv.setSpacing(2)
        for item in items:
            bv.addWidget(item)
        v.addWidget(self.body)

    def is_collapsed(self) -> bool:
        return self.collapsed and not self._searching

    def set_searching(self, searching: bool) -> None:
        self._searching = searching
        self._update_body()

    def set_collapsed(self, collapsed: bool) -> None:
        self.collapsed = collapsed
        self._update_body()

    def _toggle(self) -> None:
        if self._searching:
            return
        self.set_collapsed(not self.collapsed)
        if self._on_toggle is not None:
            self._on_toggle()

    def _update_body(self) -> None:
        effective = self.is_collapsed()
        self.body.setVisible(not effective)
        self.header.set_collapsed(effective)


class NodePalette(QWidget):
    """Single-column node palette: collapsible category sections, fuzzy search
    with match highlighting, keyboard navigation, drag-and-drop, and a
    persisted Recently Used section. Category accents match node colours
    on the canvas.
    """

    node_activated = Signal(str)

    _BG        = "#1e1e1e"
    _SEARCH_BG = "#252526"

    _CATEGORY_ORDER = [
        "Data", "Processing", "Models", "Model Tuning", "Architecture", "Activation",
        "Init & Regularization", "Training", "Evaluation", "Visualization",
        "Outputs", "Testing", "Debugging", "Logic", "Variables",
        "Error Handling", "Custom",
    ]

    def __init__(self, registry=None, show_search: bool = True) -> None:
        super().__init__()
        self.registry = registry or build_default_registry()
        self.show_search = show_search
        self._sections: list[_PaletteSection] = []
        self._recent_section: Optional[_PaletteSection] = None
        self._visible_items: list[_NodeItem] = []
        self._selected_item: Optional[_NodeItem] = None
        self._empty_label: Optional[QLabel] = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── search bar ───────────────────────────────────────────────────────
        if show_search:
            bar = QWidget()
            bar.setFixedHeight(46)
            bar.setStyleSheet(
                f"background:{self._SEARCH_BG}; border-bottom:1px solid #2e2e2e;"
            )
            bl = QHBoxLayout(bar)
            bl.setContentsMargins(10, 8, 10, 8)
            self.search_edit = QLineEdit()
            self.search_edit.setPlaceholderText("Search nodes…")
            self.search_edit.setClearButtonEnabled(True)
            self.search_edit.setStyleSheet("""
                QLineEdit {
                    background:#2d2d2d; color:#d4d4d4;
                    border:1px solid #3c3c3c; border-radius:6px;
                    padding:5px 10px; font-size:12px;
                }
                QLineEdit:focus { border-color:#4ec9b0; }
                QLineEdit::placeholder { color:#5a5a5a; }
            """)
            self.search_edit.textChanged.connect(self._filter_nodes)
            self.search_edit.installEventFilter(self)
            bl.addWidget(self.search_edit)
            root.addWidget(bar)

        # ── scrollable body ──────────────────────────────────────────────────
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._scroll.setFocusPolicy(Qt.NoFocus)
        self._scroll.setStyleSheet(f"""
            QScrollArea {{ background:{self._BG}; border:none; }}
            QScrollBar:vertical {{
                background:{self._BG}; width:6px; border:none;
            }}
            QScrollBar::handle:vertical {{
                background:#3a3a3a; border-radius:3px; min-height:20px;
            }}
            QScrollBar::handle:vertical:hover {{ background:#4a4a4a; }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height:0; }}
        """)
        self._body = QWidget()
        self._body.setStyleSheet(f"background:{self._BG};")
        self._body_layout = QVBoxLayout(self._body)
        self._body_layout.setContentsMargins(6, 2, 6, 8)
        self._body_layout.setSpacing(0)
        self._scroll.setWidget(self._body)
        root.addWidget(self._scroll, 1)

        self._populate()

    # ── build ─────────────────────────────────────────────────────────────────

    @classmethod
    def _category_accent(cls, category: str) -> str:
        accent = CATEGORY_COLORS.get(category)
        if accent:
            return accent
        if "Custom" in category:
            return CATEGORY_COLORS["Custom"]
        return DEFAULT_CATEGORY_COLOR

    def _make_item(self, defn) -> _NodeItem:
        item = _NodeItem(defn, self._category_accent(defn.category))
        item.activated.connect(self._on_item_activated)
        return item

    def _populate(self) -> None:
        while self._body_layout.count():
            entry = self._body_layout.takeAt(0)
            w = entry.widget()
            if w:
                w.deleteLater()
        self._sections = []
        self._recent_section = None
        self._selected_item = None

        def _prio(cat):
            try:
                return self._CATEGORY_ORDER.index(cat)
            except ValueError:
                return len(self._CATEGORY_ORDER)

        categories = self.registry.list_by_category()

        # Recently used — only types that still exist in this registry
        defs_by_type = {d.type_name: d for defs in categories.values() for d in defs}
        cm = get_global_config_manager()
        recent_types = cm.get_recent_nodes() if cm else []
        recent_defs = [defs_by_type[t] for t in recent_types if t in defs_by_type]
        if recent_defs:
            items = [self._make_item(d) for d in recent_defs]
            self._recent_section = _PaletteSection(
                "Recent", "#4ec9b0", items, on_toggle=self._rebuild_visible
            )
            self._body_layout.addWidget(self._recent_section)

        for cat, defs in sorted(categories.items(), key=lambda x: _prio(x[0])):
            items = [
                self._make_item(d)
                for d in sorted(defs, key=lambda d: d.display_name)
            ]
            section = _PaletteSection(
                cat, self._category_accent(cat), items, on_toggle=self._rebuild_visible
            )
            self._sections.append(section)
            self._body_layout.addWidget(section)

        self._empty_label = QLabel("No nodes match your search")
        self._empty_label.setAlignment(Qt.AlignCenter)
        self._empty_label.setStyleSheet("color:#5a5a5a; font-size:12px; padding:24px 0;")
        self._empty_label.hide()
        self._body_layout.addWidget(self._empty_label)
        self._body_layout.addStretch(1)

        self._rebuild_visible()

    # ── activation / recents ──────────────────────────────────────────────────

    def _on_item_activated(self, type_name: str) -> None:
        cm = get_global_config_manager()
        if cm is not None:
            try:
                cm.add_recent_node(type_name)
            except Exception:
                pass
        self.node_activated.emit(type_name)

    # ── search ────────────────────────────────────────────────────────────────

    def _filter_nodes(self, text: str) -> None:
        q = text.strip()
        searching = bool(q)

        if self._recent_section is not None:
            self._recent_section.set_searching(searching)
            self._recent_section.setVisible(not searching)

        any_visible = False
        best_item: Optional[_NodeItem] = None
        best_score = -1
        for section in self._sections:
            section.set_searching(searching)
            match_count = 0
            for item in section.items:
                if searching:
                    ok_name, s_name, positions = _fuzzy_match(q, item._display_name)
                    ok_type, s_type, _ = _fuzzy_match(q, item._type_name.replace("_", " "))
                    ok = ok_name or ok_type
                    score = max(
                        s_name if ok_name else -1,
                        s_type - 5 if ok_type else -1,
                    )
                    item.set_match(positions if ok_name else [])
                else:
                    ok, score = True, 0
                    item.set_match([])
                item.setVisible(ok)
                if ok:
                    match_count += 1
                    if searching and score > best_score:
                        best_score, best_item = score, item
            section.header.set_count(match_count if searching else len(section.items))
            section.setVisible(match_count > 0)
            any_visible = any_visible or match_count > 0

        if self._empty_label is not None:
            self._empty_label.setVisible(searching and not any_visible)

        self._rebuild_visible()
        self._set_selected(best_item if searching else None)

    # ── selection / keyboard ──────────────────────────────────────────────────

    def _all_sections(self) -> list[_PaletteSection]:
        recents = [self._recent_section] if self._recent_section is not None else []
        return recents + self._sections

    def _rebuild_visible(self) -> None:
        self._visible_items = []
        for section in self._all_sections():
            if section.isHidden() or section.is_collapsed():
                continue
            for item in section.items:
                if not item.isHidden():
                    self._visible_items.append(item)
        if self._selected_item is not None and self._selected_item not in self._visible_items:
            self._set_selected(None)

    def _set_selected(self, item: Optional[_NodeItem]) -> None:
        if self._selected_item is item:
            return
        if self._selected_item is not None:
            self._selected_item.set_selected(False)
        self._selected_item = item
        if item is not None:
            item.set_selected(True)
            self._scroll.ensureWidgetVisible(item, 0, 40)

    def move_selection(self, delta: int) -> None:
        if not self._visible_items:
            return
        if self._selected_item not in self._visible_items:
            idx = 0 if delta >= 0 else len(self._visible_items) - 1
        else:
            idx = self._visible_items.index(self._selected_item) + delta
            idx %= len(self._visible_items)
        self._set_selected(self._visible_items[idx])

    def activate_selection(self) -> bool:
        item = self._selected_item
        if item is None and self._visible_items:
            item = self._visible_items[0]
        if item is None:
            return False
        self._on_item_activated(item._type_name)
        return True

    def eventFilter(self, obj, event):
        if (
            self.show_search
            and obj is getattr(self, "search_edit", None)
            and event.type() == QEvent.KeyPress
        ):
            key = event.key()
            if key == Qt.Key_Down:
                self.move_selection(1)
                return True
            if key == Qt.Key_Up:
                self.move_selection(-1)
                return True
            if key in (Qt.Key_Return, Qt.Key_Enter):
                if self.activate_selection():
                    return True
        return super().eventFilter(obj, event)

    # ── public API ────────────────────────────────────────────────────────────

    def refresh(self) -> None:
        self._populate()
        if self.show_search and hasattr(self, "search_edit") and self.search_edit.text():
            self._filter_nodes(self.search_edit.text())

    def focus_search(self) -> None:
        if self.show_search and hasattr(self, "search_edit"):
            self.search_edit.setFocus()
            self.search_edit.selectAll()

    def get_first_visible_type(self) -> str | None:
        if self._selected_item is not None:
            return self._selected_item._type_name
        if self._visible_items:
            return self._visible_items[0]._type_name
        return None


@dataclass
class PropertyField:
    label: str
    default: str
    options: Optional[list[str]] = None
    required: bool = False
    property_type: str = "text"  # "text", "column", "number", "boolean", "json", "slider"
    # Slider configuration (only used when property_type="slider")
    slider_min: float = 0
    slider_max: float = 100
    slider_step: float = 1
    slider_decimals: int = 0


class ParameterRangesEditor(QFrame):
    """Small table editor for model-tuning ranges, stored as node properties."""

    value_changed = Signal(str)

    _COLUMNS = ("Parameter", "Range type", "From", "To / choices", "Spacing")

    def __init__(self, value: str = "[]", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._loading = False
        self.setFrameShape(QFrame.Shape.StyledPanel)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(5)

        hint = QLabel("Add each setting you want to test. Choices are comma-separated; use From and To for numbers.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #9aa4ad; font-size: 11px;")
        layout.addWidget(hint)

        self.table = QTableWidget(0, len(self._COLUMNS), self)
        self.table.setHorizontalHeaderLabels(self._COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setMinimumHeight(150)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table)

        buttons = QHBoxLayout()
        add_button = QPushButton("Add parameter")
        remove_button = QPushButton("Remove selected")
        buttons.addWidget(add_button)
        buttons.addWidget(remove_button)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        add_button.clicked.connect(self.add_row)
        remove_button.clicked.connect(self.remove_selected)
        self.table.itemChanged.connect(lambda _item: self._emit_value())
        self.set_value(value)

    def _combo(self, values: list[str], current: str) -> QComboBox:
        combo = QComboBox(self.table)
        combo.addItems(values)
        combo.setCurrentText(current if current in values else values[0])
        combo.currentTextChanged.connect(lambda _value: self._emit_value())
        return combo

    def add_row(self, row: Optional[dict[str, Any]] = None) -> None:
        row = row or {"name": "", "kind": "integer", "start": "", "end": "", "spacing": "linear"}
        index = self.table.rowCount()
        self.table.insertRow(index)
        self.table.setItem(index, 0, QTableWidgetItem(str(row.get("name", ""))))
        self.table.setCellWidget(index, 1, self._combo(["integer", "number", "choice"], str(row.get("kind", "integer"))))
        self.table.setItem(index, 2, QTableWidgetItem(str(row.get("start", ""))))
        self.table.setItem(index, 3, QTableWidgetItem(str(row.get("end", ""))))
        self.table.setCellWidget(index, 4, self._combo(["linear", "log"], str(row.get("spacing", "linear"))))
        if not self._loading:
            self._emit_value()

    def remove_selected(self) -> None:
        rows = sorted({item.row() for item in self.table.selectedItems()}, reverse=True)
        for row in rows:
            self.table.removeRow(row)
        self._emit_value()

    def set_value(self, value: str) -> None:
        self._loading = True
        self.table.setRowCount(0)
        try:
            rows = json.loads(value) if value else []
        except (TypeError, json.JSONDecodeError):
            rows = []
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict):
                    self.add_row(row)
        self._loading = False

    def value(self) -> str:
        rows: list[dict[str, str]] = []
        for index in range(self.table.rowCount()):
            item = lambda column: self.table.item(index, column)
            kind_widget = self.table.cellWidget(index, 1)
            spacing_widget = self.table.cellWidget(index, 4)
            rows.append({
                "name": item(0).text().strip() if item(0) else "",
                "kind": kind_widget.currentText() if isinstance(kind_widget, QComboBox) else "integer",
                "start": item(2).text().strip() if item(2) else "",
                "end": item(3).text().strip() if item(3) else "",
                "spacing": spacing_widget.currentText() if isinstance(spacing_widget, QComboBox) else "linear",
            })
        return json.dumps(rows)

    def _emit_value(self) -> None:
        if not self._loading:
            self.value_changed.emit(self.value())


PROPERTY_SCHEMAS: Dict[str, Dict[str, PropertyField]] = {
    "dataset": {
        # Select a dataset reference; target is no longer chosen here
        "dataset_id": PropertyField("Dataset", "", None, True),
        # Row limit - 0 means all rows, otherwise limit to N rows
        "row_limit": PropertyField("Row Limit", "0", None, False, "slider", 0, 100000, 100, 0),
    },
    "builtin_dataset": {
        "dataset_name": PropertyField(
            "Dataset",
            "iris",
            ["iris", "wine", "breast_cancer", "digits"],
            False,
        ),
    },
    "builtin_dataset_dl": {
        # DL tab only: tabular + MNIST (flattened); image (e.g. mnist_images) can be added later
        "dataset_name": PropertyField(
            "Dataset",
            "iris",
            ["iris", "wine", "breast_cancer", "digits", "mnist"],
            False,
        ),
    },
    "save_dataset": {
        "dataset_name": PropertyField("Dataset Name", "Preprocessed Dataset", None, True),
    },
    "missing_values": {
        "strategy": PropertyField(
            "Select Method",
            "auto",
            ["auto", "drop_rows", "mean", "median", "mode", "constant"],
        ),
        "fill_value": PropertyField("Fill Value (for constant)", ""),
    },
    "outlier_treatment": {
        "strategy": PropertyField(
            "Treatment Strategy",
            "iqr",
            ["percentile", "iqr", "zscore", "winsorize"],
        ),
        "columns": PropertyField("Columns (comma-separated, leave empty for all numeric)", ""),
        "lower_percentile": PropertyField("Lower Percentile (for percentile method)", "1.0"),
        "upper_percentile": PropertyField("Upper Percentile (for percentile method)", "99.0"),
        "iqr_multiplier": PropertyField("IQR Multiplier (for IQR method)", "1.5"),
        "zscore_threshold": PropertyField("Z-Score Threshold (for zscore method)", "3.0"),
        "winsorize_limit": PropertyField("Winsorize Limit (for winsorize method)", "0.05"),
    },
    "distribution_transform": {
        "transform_type": PropertyField(
            "Transformation Type",
            "log",
            ["log", "sqrt", "boxcox", "yeojohnson"],
        ),
        "columns": PropertyField("Columns (comma-separated, leave empty for all numeric)", ""),
    },
    "categorical_normalize": {
        "columns": PropertyField("Columns (comma-separated, leave empty for all categorical)", ""),
        "case_handling": PropertyField(
            "Case Handling",
            "lower",
            ["preserve", "lower", "upper", "title"],
        ),
        "strip_whitespace": PropertyField("Strip Whitespace", "true", ["true", "false"]),
    },
    "rare_category_consolidation": {
        "columns": PropertyField("Columns (comma-separated, leave empty for all categorical)", ""),
        "threshold_type": PropertyField(
            "Threshold Type",
            "count",
            ["count", "percentage"],
        ),
        "threshold_value": PropertyField("Threshold Value", "5"),
        "fallback_label": PropertyField("Fallback Label", "Other"),
    },
    "categorical_encoding": {
        # Default global encoding (fallback if per-column not specified)
        "encoding_method": PropertyField(
            "Default Encoding",
            "one_hot",
            ["one_hot", "ordinal", "nominal", "binary", "frequency", "hashing", "target"],
        ),
        # Column selector - selects which columns to encode
        "columns": PropertyField("Columns (select categorical columns)", ""),
        # Per-column encoding mappings as JSON: {"col1": "one_hot", "col2": "ordinal"}
        "column_encodings": PropertyField("Per-Column Encodings (JSON)", "{}"),
        "handle_unknown": PropertyField("Handle Unknown", "error", ["error", "ignore", "use_encoded_value"]),
        "hash_features": PropertyField("Hash Output Columns", "10"),
    },
    "feature_scaling": {
        "scaling_method": PropertyField(
            "Default Scaling",
            "standard",
            ["standard", "minmax", "robust", "maxabs"],
        ),
        "columns": PropertyField("Columns (comma-separated, leave empty for all numeric)", ""),
        # Per-column scaling mappings as JSON: {"age": "robust", "income": "minmax"}
        "column_scalers": PropertyField("Per-Column Scaling (JSON)", "{}"),
        "exclude_binary": PropertyField("Exclude Binary Columns", "true", ["true", "false"]),
    },
    "drop_columns": {
        "columns": PropertyField("Columns to Drop (comma-separated)", ""),
    },
    "select_columns": {
        "columns": PropertyField("Columns to Keep (fallback)", ""),
    },
    "train_test_split": {
        "test_size": PropertyField("Test Size", "0.2"),
        "random_state": PropertyField("Random State", "42"),
    },

    "feature_router": {
        # Feature Router has no configurable properties - it routes based on dtype and profiler findings
        # Outputs: numerical, categorical, boolean, datetime, id_like (fixed five ports)
    },
    "spawn": {
        # Channel comes from this node's ID and cannot be edited.
    },
    "spawn_use": {
        "spawn_channel": PropertyField("Spawn Source", ""),
    },
    "schema_converter": {
    },
    "combine_datasets": {
        "shuffle": PropertyField("Shuffle Rows", "false", ["true", "false"]),
        "shuffle_strength": PropertyField("Shuffle Strength", "1.0", None, False, "slider", 0.0, 1.0, 0.05, 2),
        "random_seed": PropertyField("Random Seed", "42", None, False, "number"),
        "drop_duplicates": PropertyField("Drop Duplicates", "false", ["true", "false"]),
        "reset_index": PropertyField("Reset Index", "true", ["true", "false"]),
        "keep_source": PropertyField("Add Source Column", "false", ["true", "false"]),
        "source_column": PropertyField("Source Column Name", "_source"),
    },
    "data_balancer": {
        "method": PropertyField(
            "Method",
            "select",
            [
                "select",
                "none",
                "random_oversampling",
                "random_undersampling",
                "smote",
                "adasyn",
                "borderline_smote",
                "tomek_links",
                "edited_nearest_neighbours",
                "smote_tomek",
                "smote_enn",
            ],
            True,
        ),
        "random_state": PropertyField("Random State", "42"),
        "target_column": PropertyField("Target Column", "", None, False, "column"),
    },
    "random_forest": {
        "problem_type": PropertyField("Problem Type", "classification", ["classification", "regression"], False),
        "target_column": PropertyField("Target Column", "", None, False, "column"),
        "n_estimators": PropertyField("Trees", "200"),
        "max_depth": PropertyField("Max Depth", "", None, True),
        "save_model": PropertyField("Save Model", "false", ["true", "false"], False),
    },
    "svm": {
        "problem_type": PropertyField("Problem Type", "classification", ["classification", "regression"], False),
        "target_column": PropertyField("Target Column", "", None, False, "column"),
        "kernel": PropertyField("Kernel", "rbf", ["rbf", "linear", "poly", "sigmoid"]),
        "c": PropertyField("C (Regularization)", "1.0"),
        "gamma": PropertyField("Gamma", "scale", ["scale", "auto"]),
        "random_state": PropertyField("Random State", "42"),
        "save_model": PropertyField("Save Model", "false", ["true", "false"], False),
    },
    "logistic_regression": {
        "target_column": PropertyField("Target Column", "", None, False, "column"),
        "c": PropertyField("C (Regularization)", "1.0"),
        "max_iter": PropertyField("Max Iterations", "1000"),
        "random_state": PropertyField("Random State", "42"),
        "save_model": PropertyField("Save Model", "false", ["true", "false"], False),
    },
    "linear_regression": {
        "target_column": PropertyField("Target Column", "", None, False, "column"),
        "degree": PropertyField("Degree", "1", None, False),
        "solver": PropertyField(
            "Solver",
            "normal",
            ["normal", "sgd"],
            False,
        ),
        "loss": PropertyField(
            "Loss Function",
            "squared_error",
            ["squared_error", "huber", "epsilon_insensitive", "squared_epsilon_insensitive"],
            False,
        ),
        "regularization": PropertyField(
            "Regularization",
            "none",
            ["none", "l1", "l2", "elasticnet"],
            False,
        ),
        "alpha": PropertyField("Regularization Strength", "1.0", None, False),
        "l1_ratio": PropertyField("L1 Ratio (for ElasticNet)", "0.5", None, False),
        "fit_intercept": PropertyField("Fit Intercept", "true", ["true", "false"], False),
        "max_iter": PropertyField("Max Iterations", "1000", None, False),
        "learning_rate": PropertyField(
            "Learning Rate Schedule",
            "constant",
            ["constant", "optimal", "invscaling", "adaptive"],
            False,
        ),
        "learning_rate_init": PropertyField("Initial Learning Rate", "0.01", None, False),
        "random_state": PropertyField("Random State", "42", None, False),
        "tolerance": PropertyField("Tolerance", "0.001", None, False),
        "include_bias": PropertyField("Include Bias (for polynomial)", "true", ["true", "false"], False),
        "interaction_only": PropertyField("Interaction Only (for polynomial)", "false", ["true", "false"], False),
        "save_model": PropertyField("Save Model", "false", ["true", "false"], False),
    },
    "gradient_boosting": {
        "problem_type": PropertyField("Problem Type", "classification", ["classification", "regression"], False),
        "target_column": PropertyField("Target Column", "", None, False, "column"),
        "n_estimators": PropertyField("Estimators", "100"),
        "learning_rate": PropertyField("Learning Rate", "0.1"),
        "max_depth": PropertyField("Max Depth", "3"),
        "random_state": PropertyField("Random State", "42"),
        "save_model": PropertyField("Save Model", "false", ["true", "false"], False),
    },
    "adaboost": {
        "target_column": PropertyField("Target Column", "", None, False, "column"),
        "n_estimators": PropertyField("Estimators", "50"),
        "learning_rate": PropertyField("Learning Rate", "1.0"),
        "random_state": PropertyField("Random State", "42"),
        "save_model": PropertyField("Save Model", "false", ["true", "false"], False),
    },
    "knn": {
        "target_column": PropertyField("Target Column", "", None, False, "column"),
        "n_neighbors": PropertyField("Number of Neighbors", "5"),
        "weights": PropertyField("Weights", "uniform", ["uniform", "distance"]),
        "save_model": PropertyField("Save Model", "false", ["true", "false"], False),
    },
    "naive_bayes": {
        "target_column": PropertyField("Target Column", "", None, False, "column"),
        "alpha": PropertyField("Alpha (Smoothing)", "1.0"),
        "save_model": PropertyField("Save Model", "false", ["true", "false"], False),
    },
    "kmeans": {
        "n_clusters": PropertyField("Number of Clusters", "3"),
        "random_state": PropertyField("Random State", "42"),
        "max_iter": PropertyField("Max Iterations", "300"),
        "save_model": PropertyField("Save Model", "false", ["true", "false"], False),
    },
    # Phase 1: Professional ML Nodes
    "feature_encoder": {
        "encoding_method": PropertyField("Encoding Method", "one_hot", ["one_hot", "label", "ordinal"]),
        "columns": PropertyField("Columns to Encode (comma-separated, leave empty for auto)", ""),
        "handle_unknown": PropertyField("Handle Unknown", "error", ["error", "ignore", "use_encoded_value"]),
    },
    "feature_selector": {
        "method": PropertyField("Selection Method", "selectkbest", ["variance_threshold", "selectkbest", "rfe", "selectfrommodel"]),
        "k": PropertyField("Columns to Keep (K)", "10"),
        "threshold": PropertyField("Variance Threshold", "0.0"),
    },
    "model_setup": {
        "algorithm": PropertyField(
            "Model",
            "random_forest",
            ["random_forest", "svm", "logistic_regression", "linear_regression",
             "gradient_boosting", "adaboost", "knn", "naive_bayes",
             "xgboost", "lightgbm", "catboost"],
        ),
        "random_seed": PropertyField("Random Seed", "42"),
    },
    "parameter_ranges": {
        "ranges": PropertyField("Parameters to Try", "[]", None, False, "parameter_ranges"),
    },
    "validation_settings": {
        "method": PropertyField("Check Method", "auto", ["auto", "stratified", "kfold"]),
        "folds": PropertyField("Validation Folds", "5"),
        "metric": PropertyField(
            "Score to Improve", "auto",
            ["auto", "accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "r2", "mae", "mse", "rmse"],
        ),
        "random_seed": PropertyField("Random Seed", "42"),
    },
    "tune_model": {
        "search_method": PropertyField("Search Method", "random", ["random", "grid"]),
        "max_attempts": PropertyField("Max Attempts", "30"),
        "max_minutes": PropertyField("Time Limit (minutes, 0 = no limit)", "0"),
        "workers": PropertyField("Parallel Workers", "1"),
    },
    "cross_validator": {
        "cv_method": PropertyField("CV Method", "kfold", ["kfold", "stratified"]),
        "n_folds": PropertyField("Number of Folds", "5"),
        "scoring": PropertyField("Scoring Metric", "accuracy", ["accuracy", "precision", "recall", "f1", "r2", "mse"]),
    },
    "xgboost": {
        "regression": PropertyField("Regression (uncheck for Classification)", "false", ["true", "false"], False),
        "target_column": PropertyField("Target Column", "", None, False, "column"),
        "n_estimators": PropertyField("Number of Estimators", "100", None, False, "slider", 10, 1000, 10, 0),
        "max_depth": PropertyField("Max Depth", "6", None, False, "slider", 1, 20, 1, 0),
        "learning_rate": PropertyField("Learning Rate", "0.1", None, False, "slider", 0.01, 1.0, 0.01, 2),
        "random_state": PropertyField("Random State", "42"),
        "save_model": PropertyField("Save Model", "false", ["true", "false"], False),
    },
    "neural_network": {
        "problem_type": PropertyField("Problem Type", "classification", ["classification", "regression"], False),
        "target_column": PropertyField("Target Column", "", None, False, "column"),
        "layer1_neurons": PropertyField("Hidden Layer Size", "64", None, False, "slider", 8, 512, 8, 0),
        "activation": PropertyField("Activation Function", "relu", ["relu", "tanh", "sigmoid", "leaky_relu"], False),
        "epochs": PropertyField("Epochs", "100", None, False, "slider", 10, 1000, 10, 0),
        "batch_size": PropertyField("Batch Size", "32", None, False, "slider", 8, 256, 8, 0),
        "learning_rate": PropertyField("Learning Rate", "0.001", None, False, "slider", 0.0001, 0.1, 0.0001, 4),
        "optimizer": PropertyField("Optimizer", "adam", ["adam", "sgd", "rmsprop", "adagrad"], False),
        "dropout_rate": PropertyField("Dropout Rate", "0.2", None, False, "slider", 0.0, 0.5, 0.05, 2),
        "random_state": PropertyField("Random State", "42"),
        "save_model": PropertyField("Save Model", "false", ["true", "false"], False),
    },
    # Deep Learning v1 nodes (Neural Networks only)
    "dl_architecture": {
        # Only hidden layer config - input/output inferred by Activation Config
        "num_hidden_layers": PropertyField("Hidden Layers", "1", None, False, "slider", 1, 5, 1, 0),
        "layer1_neurons": PropertyField("Layer 1 Neurons", "32", None, False, "slider", 1, 512, 1, 0),
        "layer2_neurons": PropertyField("Layer 2 Neurons", "16", None, False, "slider", 1, 512, 1, 0),
        "layer3_neurons": PropertyField("Layer 3 Neurons", "8", None, False, "slider", 1, 512, 1, 0),
        "layer4_neurons": PropertyField("Layer 4 Neurons", "8", None, False, "slider", 1, 512, 1, 0),
        "layer5_neurons": PropertyField("Layer 5 Neurons", "8", None, False, "slider", 1, 512, 1, 0),
        # layer_type and connectivity removed - not needed in v1
    },
    "dl_cnn_architecture": {
        "num_conv_blocks": PropertyField("Conv Blocks", "3", None, False, "slider", 1, 6, 1, 0),
        "block1_channels": PropertyField("Block 1 Channels", "32", None, False, "slider", 8, 256, 8, 0),
        "block1_kernel": PropertyField("Block 1 Kernel", "3", None, False, "slider", 1, 7, 1, 0),
        "block1_pool": PropertyField("Block 1 Pool", "2", None, False, "slider", 1, 4, 1, 0),
        "block2_channels": PropertyField("Block 2 Channels", "64", None, False, "slider", 8, 256, 8, 0),
        "block2_kernel": PropertyField("Block 2 Kernel", "3", None, False, "slider", 1, 7, 1, 0),
        "block2_pool": PropertyField("Block 2 Pool", "2", None, False, "slider", 1, 4, 1, 0),
        "block3_channels": PropertyField("Block 3 Channels", "128", None, False, "slider", 8, 256, 8, 0),
        "block3_kernel": PropertyField("Block 3 Kernel", "3", None, False, "slider", 1, 7, 1, 0),
        "block3_pool": PropertyField("Block 3 Pool", "2", None, False, "slider", 1, 4, 1, 0),
        "block4_channels": PropertyField("Block 4 Channels", "128", None, False, "slider", 8, 256, 8, 0),
        "block4_kernel": PropertyField("Block 4 Kernel", "3", None, False, "slider", 1, 7, 1, 0),
        "block4_pool": PropertyField("Block 4 Pool", "2", None, False, "slider", 1, 4, 1, 0),
        "block5_channels": PropertyField("Block 5 Channels", "256", None, False, "slider", 8, 512, 8, 0),
        "block5_kernel": PropertyField("Block 5 Kernel", "3", None, False, "slider", 1, 7, 1, 0),
        "block5_pool": PropertyField("Block 5 Pool", "2", None, False, "slider", 1, 4, 1, 0),
        "block6_channels": PropertyField("Block 6 Channels", "256", None, False, "slider", 8, 512, 8, 0),
        "block6_kernel": PropertyField("Block 6 Kernel", "3", None, False, "slider", 1, 7, 1, 0),
        "block6_pool": PropertyField("Block 6 Pool", "2", None, False, "slider", 1, 4, 1, 0),
        "num_fc_layers": PropertyField("FC Layers", "2", None, False, "slider", 0, 4, 1, 0),
        "fc1_neurons": PropertyField("FC 1 Neurons", "128", None, False, "slider", 1, 512, 1, 0),
        "fc2_neurons": PropertyField("FC 2 Neurons", "64", None, False, "slider", 1, 512, 1, 0),
        "fc3_neurons": PropertyField("FC 3 Neurons", "32", None, False, "slider", 1, 512, 1, 0),
        "fc4_neurons": PropertyField("FC 4 Neurons", "16", None, False, "slider", 1, 512, 1, 0),
    },
    "image_dataset": {
        "source": PropertyField("Source", "folder", ["folder", "csv"]),
        "folder_path": PropertyField("Folder Path", "", None, False),
        "csv_path": PropertyField("CSV Path", "", None, False),
        "path_column": PropertyField("Path Column", "path", None, False),
        "label_column": PropertyField("Label Column", "label", None, False),
        "image_height": PropertyField("Image Height", "64", None, False, "slider", 16, 512, 8, 0),
        "image_width": PropertyField("Image Width", "64", None, False, "slider", 16, 512, 8, 0),
        "channels": PropertyField("Channels", "3", None, False, "slider", 1, 4, 1, 0),
    },
    "dl_activation_config": {
        "target_type": PropertyField(
            "Target Type",
            "binary_classification",
            ["binary_classification", "multiclass_classification", "multilabel_classification", "regression"],
            False,
        ),
        # Single unified target selector - supports one or more columns via MultiColumnDropWidget
        "target_columns": PropertyField("Target Columns", "[]", None, False, "multi_column"),
        "activation": PropertyField("Activation (Global)", "relu", ["relu", "sigmoid", "tanh", "linear"]),
        "per_layer_overrides": PropertyField("Per-Layer Overrides (JSON)", "[]", None, False, "json"),
    },
    "dl_init_regularization": {
        "initializer": PropertyField("Initializer", "xavier", ["xavier", "he", "normal"]),
        "dropout_rate": PropertyField("Dropout Rate", "0.0", None, False, "slider", 0.0, 0.8, 0.05, 2),
        "batch_norm": PropertyField("Batch Norm", "false", ["true", "false"]),
        "l1": PropertyField("L1 Strength", "0.0", None, False, "slider", 0.0, 1.0, 0.01, 2),
        "l2": PropertyField("L2 Strength", "0.0", None, False, "slider", 0.0, 1.0, 0.01, 2),
    },
    "dl_training_strategy": {
        "optimizer": PropertyField("Optimizer", "adam", ["sgd", "adam", "adamw", "rmsprop"]),
        "learning_rate": PropertyField("Learning Rate", "0.001", None, False, "slider", 0.0001, 1.0, 0.0001, 4),
        "lr_schedule": PropertyField("LR Schedule", "none", ["none", "step", "exponential"]),
        "epochs": PropertyField("Epochs", "100", None, False, "slider", 1, 1000, 1, 0),
        "batch_size": PropertyField("Batch Size", "32", None, False, "slider", 1, 512, 1, 0),
        "device": PropertyField("Device", "cpu", ["cpu", "gpu"]),
        # Optimizer hyperparameters (allowed mid-training)
        "momentum": PropertyField("Momentum (SGD/RMSprop)", "0.0", None, False, "slider", 0.0, 0.99, 0.01, 2),
        "beta1": PropertyField("Beta 1 (Adam/AdamW)", "0.9", None, False, "slider", 0.0, 0.999, 0.001, 3),
        "beta2": PropertyField("Beta 2 (Adam/AdamW)", "0.999", None, False, "slider", 0.0, 0.9999, 0.0001, 4),
        "epsilon": PropertyField("Epsilon", "1e-8"),
        # Gradient clipping (allowed mid-training)
        "grad_clip_enabled": PropertyField("Gradient Clipping", "false", ["true", "false"]),
        "grad_clip_mode": PropertyField("Clip Mode", "norm", ["norm", "value"]),
        "grad_clip_value": PropertyField("Clip Value", "1.0", None, False, "slider", 0.0, 10.0, 0.1, 2),
        # Mixed precision / loss scaling (allowed mid-training)
        "amp_enabled": PropertyField("Mixed Precision (AMP)", "false", ["true", "false"]),
        "loss_scale": PropertyField("Loss Scale", "65536", None, False, "slider", 128.0, 1048576.0, 128.0, 0),
        # Scheduler parameters (allowed mid-training)
        "step_size": PropertyField("Step Size (StepLR)", "10", None, False, "slider", 1, 200, 1, 0),
        "gamma": PropertyField("Gamma (LR decay)", "0.1", None, False, "slider", 0.0, 1.0, 0.01, 2),
    },
    "dl_evaluation_inference": {
        "metrics": PropertyField("Metrics (comma-separated)", "accuracy,loss"),
        "validation_split": PropertyField("Validation Split", "0.2", None, False, "slider", 0.0, 0.5, 0.05, 2),
        "validation_dataset": PropertyField("Validation Dataset", ""),
        "prediction_mode": PropertyField("Prediction Mode", "batch", ["batch", "single"]),
        "threshold": PropertyField("Threshold", "0.5", None, False, "slider", 0.0, 1.0, 0.01, 2),
    },
    # Real-time Visualization nodes (no properties - just connect to activate)
    "dl_training_loss_graph": {
        # No properties - presence of this node activates training loss visualization
    },
    "dl_validation_loss_graph": {
        # No properties - presence of this node activates validation loss visualization
    },
    "dl_gradient_norm_graph": {
        # No properties - presence of this node activates gradient norm visualization
    },
    # Testing category nodes
    "test_dataset": {
        "dataset_id": PropertyField("Dataset", ""),
    },
    "predict": {
        # No properties needed - uses inputs
    },
    "prediction_results": {
        # No properties needed - uses inputs
    },
    "lightgbm": {
        "regression": PropertyField("Regression (uncheck for Classification)", "false", ["true", "false"], False),
        "target_column": PropertyField("Target Column", "", None, False, "column"),
        "n_estimators": PropertyField("Number of Estimators", "100", None, False, "slider", 10, 1000, 10, 0),
        "max_depth": PropertyField("Max Depth", "-1", None, False, "slider", -1, 20, 1, 0),
        "learning_rate": PropertyField("Learning Rate", "0.1", None, False, "slider", 0.01, 1.0, 0.01, 2),
        "random_state": PropertyField("Random State", "42"),
        "save_model": PropertyField("Save Model", "false", ["true", "false"], False),
    },
    "catboost": {
        "regression": PropertyField("Regression (uncheck for Classification)", "false", ["true", "false"], False),
        "target_column": PropertyField("Target Column", "", None, False, "column"),
        "n_estimators": PropertyField("Number of Estimators", "100", None, False, "slider", 10, 1000, 10, 0),
        "max_depth": PropertyField("Max Depth", "6", None, False, "slider", 1, 16, 1, 0),
        "learning_rate": PropertyField("Learning Rate", "0.1", None, False, "slider", 0.01, 1.0, 0.01, 2),
        "random_state": PropertyField("Random State", "42"),
        "save_model": PropertyField("Save Model", "false", ["true", "false"], False),
    },
    "shap_explainer": {
        "explainer_type": PropertyField("Explainer Type", "tree", ["tree", "kernel", "linear"]),
        "sample_size": PropertyField("Sample Size", "100"),
    },

    "synthetic_input": {
        "model_id": PropertyField("Model ID", "", None, True),
        "model_name": PropertyField("Model Name", "", None, True),
        "schema": PropertyField("Schema", "[]"),
        "rows": PropertyField("Rows", "[]"),
    },
    "manual_input": {
        "schema": PropertyField("Schema JSON Array", "[]"),
        "rows": PropertyField("Rows JSON Array", "[]"),
    },
    "data_input": {
        "format": PropertyField("Format", "json", ["json", "python", "table"]),
        "content": PropertyField("Value", "{}"),
        "schema": PropertyField("Table Schema", "[]"),
        "rows": PropertyField("Table Rows", "[]"),
    },
    "saved_model_ref": {
        "model_id": PropertyField("Model ID", "", None, True),
        "model_name": PropertyField("Model Name", "", None, True),
    },
    "histogram": {
        "column": PropertyField("Column", ""),
        "bins": PropertyField("Bins", "30"),
        "density": PropertyField("Density", "false", ["true", "false"]),
        "log_scale": PropertyField("Log Scale", "false", ["true", "false"]),
        "cumulative": PropertyField("Cumulative", "false", ["true", "false"]),
        "color_palette": PropertyField("Color Palette", ""),
        "data_sync": PropertyField("Sync Colors to Data", "false", ["true", "false"]),
        "title": PropertyField("Title", ""),
    },
    "scatter_plot": {
        "x_column": PropertyField("X Column", ""),
        "y_column": PropertyField("Y Column", ""),
        "color_by": PropertyField("Color By Column", ""),
        "title": PropertyField("Graph Title", "Scatter Plot"),
        "invert_x": PropertyField("Invert X Axis", "false", ["true", "false"]),
        "invert_y": PropertyField("Invert Y Axis", "false", ["true", "false"]),
        "swap_axes": PropertyField("Swap X and Y", "false", ["true", "false"]),
        "color_palette": PropertyField("Color Palette", ""),
        "point_size": PropertyField("Point Size", "5"),
        "point_alpha": PropertyField("Point Transparency", "1.0"),
        "line_color": PropertyField("Line Color", "#007acc"),
        "line_width": PropertyField("Line Width", "1"),
        "line_style": PropertyField("Line Style", "solid", ["solid", "dashed", "dotted", "dashdot"]),
        "background_color": PropertyField("Background Color", "#1e1e1e"),
        "grid_color": PropertyField("Grid Color", "#3e3e42"),
        "grid_visible": PropertyField("Show Grid", "true", ["true", "false"]),
        "legend_visible": PropertyField("Show Legend", "true", ["true", "false"]),
        "x_scale": PropertyField("X Scale", "linear", ["linear", "log"]),
        "y_scale": PropertyField("Y Scale", "linear", ["linear", "log"]),
        "smoothing_enabled": PropertyField("Enable Smoothing", "false", ["true", "false"]),
        "smoothing_method": PropertyField("Smoothing Method", "none", ["none", "moving_average", "exponential", "savgol", "gaussian", "custom"]),
        "smoothing_window": PropertyField("Smoothing Window Size", "5"),
        "smoothing_alpha": PropertyField("Exponential Smoothing Alpha", "0.3"),
        "smoothing_polyorder": PropertyField("Savitzky-Golay Polynomial Order", "3"),
        "smoothing_sigma": PropertyField("Gaussian Smoothing Sigma", "1.0"),
        "smoothing_expression": PropertyField("Custom Smoothing Expression", ""),
        "color_scheme": PropertyField("Color Scheme", "static", ["static", "gradient", "heatmap", "spectral", "viridis", "plasma"]),
        "gradient_start": PropertyField("Gradient Start Color", "#007acc"),
        "gradient_end": PropertyField("Gradient End Color", "#ff6b6b"),
    },
    "feature_distribution": {
        "features": PropertyField("Columns (JSON array)", "[]"),
        "plot_type": PropertyField("Plot Type", "histogram", ["histogram", "box", "violin"]),
        "title": PropertyField("Graph Title", "Column Distribution"),
        "x_label": PropertyField("X Axis Label", "Value"),
        "y_label": PropertyField("Y Axis Label", "Frequency"),
        "invert_x": PropertyField("Invert X Axis", "false", ["true", "false"]),
        "invert_y": PropertyField("Invert Y Axis", "false", ["true", "false"]),
        "swap_axes": PropertyField("Swap X and Y", "false", ["true", "false"]),
        "bar_color": PropertyField("Bar Color", "#007acc"),
        "bar_alpha": PropertyField("Bar Transparency", "0.7"),
        "bins": PropertyField("Number of Bins", "30"),
        "background_color": PropertyField("Background Color", "#1e1e1e"),
        "grid_color": PropertyField("Grid Color", "#3e3e42"),
        "grid_visible": PropertyField("Show Grid", "true", ["true", "false"]),
        "legend_visible": PropertyField("Show Legend", "true", ["true", "false"]),
    },
    "correlation_heatmap": {
        "title": PropertyField("Graph Title", "Correlation Heatmap"),
        "x_label": PropertyField("X Axis Label", ""),
        "y_label": PropertyField("Y Axis Label", ""),
        "invert_x": PropertyField("Invert X Axis", "false", ["true", "false"]),
        "invert_y": PropertyField("Invert Y Axis", "false", ["true", "false"]),
        "swap_axes": PropertyField("Swap X and Y", "false", ["true", "false"]),
        "colormap": PropertyField("Color Map", "RdBu", ["RdBu", "Blues", "Reds", "Greens", "Greys", "Viridis", "Plasma", "Coolwarm"]),
        "show_values": PropertyField("Show Cell Values", "true", ["true", "false"]),
        "value_color": PropertyField("Value Text Color", "#ffffff"),
        "background_color": PropertyField("Background Color", "#1e1e1e"),
        "grid_color": PropertyField("Grid Color", "#3e3e42"),
        "grid_visible": PropertyField("Show Grid", "true", ["true", "false"]),
    },
    "box_plot": {
        "column": PropertyField("Column", ""),
        "group_by": PropertyField("Group By", ""),
        "title": PropertyField("Title", ""),
        "color_palette": PropertyField("Color Palette", ""),
        "data_sync": PropertyField("Sync Colors to Data", "false", ["true", "false"]),
        "color_metric": PropertyField("Color Metric", "median", ["median", "mean", "IQR", "min", "max", "range"]),
    },
    "roc_curve": {
        "show_auc": PropertyField("Show AUC", "true", ["true", "false"]),
        "title": PropertyField("Title", ""),
        "curve_color": PropertyField("Curve Color", "#4ec9b0"),
    },
    "pr_curve": {
        "show_auc_ap": PropertyField("Show AUC / Average Precision", "true", ["true", "false"]),
        "title": PropertyField("Title", ""),
        "curve_color": PropertyField("Curve Color", "#4ec9b0"),
    },
    "confusion_matrix": {
        "normalized": PropertyField("Normalized", "false", ["true", "false"]),
        "per_class_breakdown": PropertyField("Per-class P/R/F1", "true", ["true", "false"]),
        "title": PropertyField("Title", ""),
        "color_scheme": PropertyField("Color", "#4ec9b0"),
    },
    "residual_plot": {
        "zero_line": PropertyField("Zero line", "true", ["true", "false"]),
        "title": PropertyField("Title", ""),
        "point_color": PropertyField("Point Color", "#4ec9b0"),
    },
    "prediction_vs_actual": {
        "show_diagonal": PropertyField("Show diagonal (y=x)", "true", ["true", "false"]),
        "title": PropertyField("Title", ""),
        "point_color": PropertyField("Point Color", "#4ec9b0"),
    },
    "render_plot": {
        "tab_name": PropertyField("Tab Name", "Chart Renderer"),
        "theme_color": PropertyField("Theme", "#252526"),
        "show_grid": PropertyField("Show Grid", "false", ["true", "false"]),
    },
    "line_plot": {
        "x_column": PropertyField("X Column", ""),
        "y_column": PropertyField("Y Column", ""),
        "series_by": PropertyField("Series By", ""),
        "title": PropertyField("Title", ""),
        "x_label": PropertyField("X Axis Label", ""),
        "y_label": PropertyField("Y Axis Label", ""),
        "color_palette": PropertyField("Color Palette", ""),
        "data_sync": PropertyField("Sync Colors to Data", "false", ["true", "false"]),
        "color_metric": PropertyField("Color Metric", "mean", ["mean", "max", "min", "range"]),
        "line_width": PropertyField("Line Width", "2"),
    },
    "filter_rows": {
        "filter_column": PropertyField("Column", "", None, False),
        "filter_operator": PropertyField("Operator", ">", [">", "<", ">=", "<=", "==", "!=", "contains", "isin", "not_in"], False),
        "filter_value": PropertyField("Value", "", None, False),
        "condition": PropertyField("Condition Expression (fallback)", "", None, False),
    },
    "branch": {
        "condition": PropertyField("Condition Expression (optional if using condition port)", ""),
    },
    "for_loop": {
        "loop_variable": PropertyField("Loop Variable Name", "item"),
    },
    # Phase 2: Data Transformation nodes
    # Note: select_columns and drop_columns are defined earlier in this file with comma-separated format
    "group_by": {
        "group_by_columns": PropertyField("Group By Columns (JSON array)", "[]", None, True),
    },
    "aggregate": {
        "target_column": PropertyField("Target / Value Column", "", None, True, "column"),
        "method": PropertyField("Aggregation Method", "mean", ["mean", "sum", "count", "min", "max", "std", "median"]),
        "output_column_name": PropertyField("Output Column Name", ""),
    },
    "create_column": {
        "column_name": PropertyField("New Column Name", "", None, True),
        # Expression now comes from a Derived Expression node connected via the 'expression' port.
        "overwrite": PropertyField("Overwrite if Exists", "false", ["true", "false"]),
    },
    "derived_expression": {
        "expression": PropertyField("Python Expression", "", None, True),
    },
    "rename_columns": {
        "columns": PropertyField("Columns to Rename", ""),
        "rename_mapping": PropertyField("Rename Mapping (JSON object, e.g., {\"old\": \"new\"})", "{}", None, False, "json"),
    },
    "sort": {
        "sort_columns": PropertyField("Sort Columns (JSON array)", "[]", None, True),
        "ascending": PropertyField("Ascending Order", "true", ["true", "false"]),
    },
    "join_merge": {
        "join_type": PropertyField("Join Type", "inner", ["inner", "left", "right", "outer"]),
        "on": PropertyField("Common Key Column (optional)", ""),
        "left_on": PropertyField("Left DataFrame Key", ""),
        "right_on": PropertyField("Right DataFrame Key", ""),
    },
    "pivot": {
        "index": PropertyField("Rows / Index", "", None, True, "column"),
        "columns": PropertyField("New Columns From", "", None, True, "column"),
        "values": PropertyField("Cell Values", "", None, True, "column"),
        "aggfunc": PropertyField("Duplicate Handling", "mean", ["mean", "sum", "count", "min", "max", "first", "last"]),
    },
    # Phase 3: Advanced ML Operations
    "cross_validation": {
        "model_type": PropertyField("Model Type", "random_forest", ["random_forest", "svm", "logistic_regression", "gradient_boosting", "knn"]),
        "k_folds": PropertyField("K Folds", "5"),
        "scoring": PropertyField("Scoring Metric", "accuracy", ["accuracy", "r2", "f1", "precision", "recall"]),
        "random_state": PropertyField("Random State", "42"),
    },
    "stratified_cv": {
        "model_type": PropertyField("Model Type", "random_forest", ["random_forest", "svm", "logistic_regression", "gradient_boosting", "knn"]),
        "k_folds": PropertyField("K Folds", "5"),
        "scoring": PropertyField("Scoring Metric", "accuracy", ["accuracy", "f1", "precision", "recall"]),
        "random_state": PropertyField("Random State", "42"),
    },
    "model_comparison": {
        "models": PropertyField("Models (JSON array, e.g., [\"random_forest\", \"svm\", \"logistic_regression\"])", "[]", None, True),
        "metric": PropertyField("Comparison Metric", "accuracy", ["accuracy", "r2", "mae", "rmse"]),
    },
    "ensemble": {
        "ensemble_type": PropertyField("Ensemble Type", "voting", ["voting", "stacking"]),
        "models": PropertyField("Models (JSON array, e.g., [\"random_forest\", \"svm\"])", "[]", None, True),
    },
    "feature_selection": {
        "extraction_mode": PropertyField("Extract Components", "false", ["true", "false"], False),
        "target_column": PropertyField("Target Column (required in Selection mode)", "", None, False, "column"),
        "method": PropertyField("Method", "select_k_best", ["select_k_best", "rfe"]),
        "extraction_method": PropertyField("Extraction Method", "pca", ["pca", "kernel_pca", "factor_analysis", "ica", "truncated_svd"]),
        "k": PropertyField("Columns to Keep (K)", "10"),
        "n_components": PropertyField("N Components", "5", None, False, "slider", 1, 100, 1, 0),  # Max dynamically adjusted to n-1
        "kernel": PropertyField("Kernel (for Kernel PCA)", "rbf", ["linear", "poly", "rbf", "sigmoid", "cosine"]),
    },
    "python_code": {
        "code": PropertyField("Code", "", None, False),
    },
    # Phase 5: Production Features - Error Handling
    "try_catch": {
        "enabled": PropertyField("Enabled", "true", ["true", "false"], False),
    },
    "retry": {
        "max_retries": PropertyField("Max Retries", "3", None, True),
        "retry_delay": PropertyField("Retry Delay (seconds)", "0.0", None, False),
    },
    "validate": {
        "validation_rules": PropertyField("Validation Rules", "", None, False),
    },
    # Phase 5: Production Features - Debugging & Monitoring
    "log": {
        "message": PropertyField("Message", "Data logged", None, False),
        "log_level": PropertyField("Log Level", "INFO", ["DEBUG", "INFO", "WARNING", "ERROR"], False),
        "log_to_file": PropertyField("Log to File", "false", ["true", "false"], False),
        "log_file_path": PropertyField("Log File Path", "pipeline.log", None, False),
    },
    "inspect": {
        "show_summary": PropertyField("Show Summary", "true", ["true", "false"], False),
    },
    "breakpoint": {
        "active": PropertyField("Active", "true", ["true", "false"], False),
        "num_ports": PropertyField("Number of Ports", "1"),
    },
    "extract": {
        "detail_level": PropertyField("Detail Level", "standard", ["minimal", "standard", "verbose"], False),
        "include_sample_data": PropertyField("Include Sample Data", "false", ["true", "false"], False),
    },
    "statistics": {
        "columns": PropertyField("Columns (comma-separated, leave empty for all numeric)", ""),
        "statistics_methods": PropertyField("Statistics Methods", ""),  # Comma-separated list, empty = all
    },
    "correlation_analysis": {
        "columns": PropertyField("Numeric Columns (empty means all)", ""),
        "method": PropertyField("Method", "pearson", ["pearson", "spearman", "kendall"]),
        "min_absolute_correlation": PropertyField(
            "Minimum Absolute Correlation", "0.3", None, False, "slider", 0.0, 1.0, 0.05, 2
        ),
        "top_pairs": PropertyField("Maximum Ranked Pairs", "10", None, False, "slider", 1, 100, 1, 0),
    },
    "distribution_analysis": {
        "columns": PropertyField("Numeric Columns (empty means all)", ""),
        "normality_test": PropertyField("Normality Test", "auto", ["auto", "shapiro", "dagostino", "none"]),
        "alpha": PropertyField("Significance Level", "0.05", None, False, "slider", 0.001, 0.2, 0.001, 3),
    },
    "relationship_test": {
        "column_a": PropertyField("Column A", "", None, True, "column"),
        "column_b": PropertyField("Column B", "", None, True, "column"),
        "test": PropertyField(
            "Test",
            "auto",
            ["auto", "pearson", "spearman", "independent_t", "mann_whitney", "chi_square", "one_way_anova"],
        ),
        "alpha": PropertyField("Significance Level", "0.05", None, False, "slider", 0.001, 0.2, 0.001, 3),
    },
}


class WrappingLabel(QLabel):
    """Label that wraps text and adjusts to available width like Unity Inspector."""
    def __init__(self, text: str = "", parent=None) -> None:
        super().__init__(text, parent)
        self.setWordWrap(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.setStyleSheet("""
            QLabel {
                color: #cccccc;
                font-size: 12px;
                padding: 2px 0px;
                line-height: 1.4;
            }
        """)
    
    def minimumSizeHint(self) -> QSize:
        """Return minimum size hint that allows wrapping."""
        hint = super().minimumSizeHint()
        # Allow narrower width for wrapping
        hint.setWidth(min(100, hint.width()))
        return hint


class ResponsiveLineEdit(QLineEdit):
    """Line edit that shows tooltip for long text and adjusts to width."""
    def __init__(self, text: str = "", parent=None) -> None:
        super().__init__(text, parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.textChanged.connect(self._update_tooltip)
        self._update_tooltip()
    
    def _update_tooltip(self) -> None:
        """Update tooltip to show full text if it's long."""
        text = self.text()
        if len(text) > 30:
            self.setToolTip(text)
        else:
            self.setToolTip("")
    
    def setText(self, text: str) -> None:
        """Override to update tooltip when text is set."""
        super().setText(text)
        self._update_tooltip()


class SliderWithEdit(QWidget):
    """A slider widget that supports double-click to manually enter a number.
    
    Shows only the slider by default. Double-click on the value label to 
    enter a custom number directly.
    """
    valueChanged = Signal(float)
    
    def __init__(self, min_val: float = 0, max_val: float = 100, default_val: float = 50, 
                 step: float = 1, decimals: int = 0, parent=None) -> None:
        super().__init__(parent)
        self._decimals = decimals
        self._step = step
        self._min = min_val
        self._max = max_val
        self._value = default_val
        
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        
        # Create slider
        self._slider = QSlider(Qt.Horizontal)
        scale = 10 ** decimals
        self._slider.setRange(int(min_val * scale), int(max_val * scale))
        self._slider.setSingleStep(int(step * scale))
        self._slider.setValue(int(default_val * scale))
        self._slider.setMinimumWidth(80)
        
        # Value label (clickable to edit) - shows current value
        self._value_label = QPushButton()
        self._value_label.setFixedWidth(55)
        self._update_label()
        self._value_label.setCursor(Qt.IBeamCursor)
        self._value_label.setToolTip("Double-click to enter value manually")
        
        # Hidden line edit for manual entry
        self._edit = QLineEdit()
        self._edit.setFixedWidth(55)
        self._edit.setVisible(False)
        self._edit.setAlignment(Qt.AlignCenter)
        
        # Style
        self._slider.setStyleSheet("""
            QSlider::groove:horizontal {
                border: 1px solid #3e3e42;
                height: 4px;
                background: #2d2d30;
                border-radius: 2px;
            }
            QSlider::handle:horizontal {
                background: #007acc;
                border: 1px solid #005a9e;
                width: 12px;
                margin: -4px 0;
                border-radius: 6px;
            }
            QSlider::handle:horizontal:hover {
                background: #1e90ff;
            }
        """)
        self._value_label.setStyleSheet("""
            QPushButton {
                background: #2d2d30;
                color: #cccccc;
                border: 1px solid #3e3e42;
                border-radius: 3px;
                padding: 2px 4px;
                font-size: 11px;
            }
            QPushButton:hover {
                background: #3e3e42;
                border-color: #007acc;
            }
        """)
        self._edit.setStyleSheet("""
            QLineEdit {
                background: #1e1e1e;
                color: #ffffff;
                border: 1px solid #007acc;
                border-radius: 3px;
                padding: 2px 4px;
                font-size: 11px;
            }
        """)
        
        layout.addWidget(self._slider, 1)
        layout.addWidget(self._value_label, 0)
        layout.addWidget(self._edit, 0)
        
        # Connect signals
        self._slider.valueChanged.connect(self._on_slider_change)
        self._value_label.clicked.connect(self._show_edit)
        self._edit.editingFinished.connect(self._on_edit_finished)
        self._edit.returnPressed.connect(self._on_edit_finished)
        self._updating = False
    
    def _update_label(self) -> None:
        """Update the value label text."""
        if self._decimals > 0:
            self._value_label.setText(f"{self._value:.{self._decimals}f}")
        else:
            self._value_label.setText(str(int(self._value)))
    
    def _on_slider_change(self, value: int) -> None:
        if self._updating:
            return
        self._updating = True
        scale = 10 ** self._decimals
        self._value = value / scale
        self._update_label()
        self.valueChanged.emit(self._value)
        self._updating = False
    
    def _show_edit(self) -> None:
        """Show the edit field for manual entry."""
        self._value_label.setVisible(False)
        self._edit.setVisible(True)
        if self._decimals > 0:
            self._edit.setText(f"{self._value:.{self._decimals}f}")
        else:
            self._edit.setText(str(int(self._value)))
        self._edit.selectAll()
        self._edit.setFocus()
    
    def _on_edit_finished(self) -> None:
        """Handle manual entry completion."""
        try:
            new_value = float(self._edit.text())
            new_value = max(self._min, min(self._max, new_value))  # Clamp to range
            self._value = new_value
            scale = 10 ** self._decimals
            self._updating = True
            self._slider.setValue(int(new_value * scale))
            self._updating = False
            self._update_label()
            self.valueChanged.emit(self._value)
        except ValueError:
            pass  # Invalid input, keep old value
        
        self._edit.setVisible(False)
        self._value_label.setVisible(True)
    
    def value(self) -> float:
        """Get current value."""
        return self._value
    
    def setValue(self, value: float) -> None:
        """Set current value."""
        self._updating = True
        self._value = value
        scale = 10 ** self._decimals
        self._slider.setValue(int(value * scale))
        self._update_label()
        self._updating = False

    def setRange(self, min_val: float, max_val: float) -> None:
        """Set the range of the slider."""
        self._min = min_val
        self._max = max_val
        scale = 10 ** self._decimals
        self._slider.setRange(int(min_val * scale), int(max_val * scale))
        # Clamp current value
        if self._value < min_val:
            self.setValue(min_val)
        elif self._value > max_val:
            self.setValue(max_val)


class CollapsibleGroupBox(QGroupBox):
    """Group box that can be collapsed/expanded like Unity Inspector sections."""
    def __init__(self, title: str = "", parent=None) -> None:
        super().__init__(title, parent)
        self.setCheckable(True)
        self.setChecked(True)
        self.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 12px;
                color: #4ec9b0;
                border: 1px solid #3e3e42;
                border-radius: 4px;
                margin-top: 8px;
                padding-top: 8px;
                background-color: #252526;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                left: 8px;
                padding: 0 4px;
                background-color: #1e1e1e;
            }
            QGroupBox::indicator {
                width: 12px;
                height: 12px;
            }
            QGroupBox::indicator:unchecked {
                image: none;
                border: 1px solid #3e3e42;
                background-color: #2d2d30;
                border-radius: 2px;
            }
            QGroupBox::indicator:checked {
                image: none;
                border: 1px solid #4ec9b0;
                background-color: #4ec9b0;
                border-radius: 2px;
            }
        """)
        # Hide content when collapsed
        self.toggled.connect(self._on_toggled)
        self._content_widget = None
    
    def setContentWidget(self, widget: QWidget) -> None:
        """Set the content widget that will be shown/hidden."""
        self._content_widget = widget
    
    def _on_toggled(self, checked: bool) -> None:
        """Handle collapse/expand toggle."""
        if self._content_widget:
            self._content_widget.setVisible(checked)
        # Hide/show all child widgets in the layout
        layout = self.layout()
        if layout:
            for i in range(layout.count()):
                item = layout.itemAt(i)
                if item and item.widget():
                    item.widget().setVisible(checked)


class PropertiesPanel(QWidget):
    properties_changed = Signal(str, dict)
    edit_samples_requested = Signal()
    generate_graph_requested = Signal(str)  # Emits node_id

    def __init__(self, graph_model: Any = None, dataset_manager: Any = None) -> None:
        super().__init__()
        self.graph_model = graph_model
        self.dataset_manager = dataset_manager
        self.setMinimumWidth(280)  # Reduced minimum width
        self.setMaximumWidth(500)  # Set maximum width to prevent excessive expansion
        
        self.setObjectName("PropertiesPanelContainer")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        
        # Header with Unity-style appearance
        self.header = QLabel("Properties")
        self.header.setStyleSheet("""
            QLabel {
                font-weight: bold;
                font-size: 13px;
                padding: 8px 12px;
                color: #f2f2f2;
                background-color: #2d2d30;
                border-bottom: 1px solid #3e3e42;
            }
        """)
        layout.addWidget(self.header)
        
        # Create scroll area with Unity-style styling
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("""
            QScrollArea {
                background-color: #1e1e1e;
                border: none;
            }
            QScrollBar:vertical {
                background-color: #1e1e1e;
                width: 10px;
                border: none;
            }
            QScrollBar::handle:vertical {
                background-color: #424242;
                min-height: 20px;
                border-radius: 5px;
                margin: 1px;
            }
            QScrollBar::handle:vertical:hover {
                background-color: #5a5a5a;
            }
        """)
        
        # Content widget
        self.content_widget = QWidget()
        self.content_layout = QVBoxLayout(self.content_widget)
        self.content_layout.setContentsMargins(8, 8, 8, 8)
        self.content_layout.setSpacing(8)  # Reduced spacing
        
        scroll.setWidget(self.content_widget)
        layout.addWidget(scroll, 1)
        
        self._active_node: Optional[NodeInstance] = None
        self._editors: Dict[str, QWidget] = {}
        self._edit_samples_btn: Optional[QPushButton] = None
        self._category_groups: Dict[str, CollapsibleGroupBox] = {}
        self._main_form_layout: Optional[QFormLayout] = None

    def _clear_content(self) -> None:
        """Clear all widgets from content layout."""
        while self.content_layout.count():
            item = self.content_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._editors.clear()
        self._edit_samples_btn = None
        self._category_groups.clear()
        self._main_form_layout = None
    
    def _get_form_layout(self, category: str = "General") -> QFormLayout:
        """Get or create a form layout for a category."""
        if category == "General" and self._main_form_layout:
            return self._main_form_layout
        
        group = self._get_category_group(category)
        # Get the content widget's layout
        content_widget = group.findChild(QWidget)
        if content_widget:
            layout = content_widget.layout()
            if isinstance(layout, QFormLayout):
                if category == "General":
                    self._main_form_layout = layout
                return layout
        
        # Should not reach here, but create layout if needed
        layout = QFormLayout()
        layout.setSpacing(6)
        layout.setContentsMargins(10, 12, 10, 8)
        layout.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        if category == "General":
            self._main_form_layout = layout
        return layout
    
    def _add_form_row(self, layout: QFormLayout, label_text: str, widget: QWidget) -> None:
        """Add a row to form layout with wrapping label (Unity-style)."""
        label = WrappingLabel(label_text)
        label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        layout.addRow(label, widget)
    
    def _get_category_group(self, category: str) -> CollapsibleGroupBox:
        """Get or create a collapsible category group box (Unity-style)."""
        if category not in self._category_groups:
            group = CollapsibleGroupBox(category)
            group.setCheckable(True)
            group.setChecked(True)
            
            # Create content widget for the group
            content_widget = QWidget()
            layout = QFormLayout(content_widget)
            layout.setSpacing(6)  # Tighter spacing
            layout.setContentsMargins(10, 12, 10, 8)
            layout.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
            
            # Set field growth policy to make controls expand
            layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
            
            group.setContentWidget(content_widget)
            group_layout = QVBoxLayout(group)
            group_layout.setContentsMargins(0, 0, 0, 0)
            group_layout.addWidget(content_widget)
            
            self._category_groups[category] = group
            self.content_layout.addWidget(group)
        return self._category_groups[category]
    
    def _get_available_columns(self, node: NodeInstance) -> list[str]:
        """Get available columns from connected dataframe input.
        
        Uses schema propagation so that after Drop Columns (or similar) nodes,
        only columns that still exist are shown.
        """
        if not self.graph_model:
            return []
        dataframe_ports = ["dataframe", "data", "input", "train", "test", "df"]
        for conn in self.graph_model.connections:
            if conn.target_node != node.node_id:
                continue
            if not any(p in conn.target_port.lower() for p in dataframe_ports):
                continue
            result = self._get_output_columns_via_schema(conn.source_node, conn.source_port, set())
            if result is not None:
                return result
        return []

    def _get_output_columns_via_schema(self, node_id: str, port_name: str, visited: set) -> Optional[list[str]]:
        """Compute output columns for (node_id, port_name) by propagating schema through the graph."""
        import json
        if node_id in visited:
            return None
        visited.add(node_id)
        node = self.graph_model.nodes.get(node_id) if self.graph_model else None
        if not node:
            return None
        typ = node.definition.type_name

        def upstream_columns(nid: str, port: str) -> Optional[list[str]]:
            if not self.graph_model:
                return None
            for c in self.graph_model.connections:
                if c.target_node == nid and c.target_port == port:
                    return self._get_output_columns_via_schema(c.source_node, c.source_port, visited)
            return None

        if typ == "dataset" or typ == "test_dataset":
            if not self.dataset_manager:
                return None
            dataset_id = node.properties.get("dataset_id")
            if dataset_id:
                ref = self.dataset_manager.get_dataset(dataset_id)
                if ref and ref.dataframe is not None:
                    return list(ref.dataframe.columns)
            return None

        if typ == "drop_columns":
            inp = upstream_columns(node_id, "dataframe")
            if inp is None:
                return None
            columns_str = (node.properties.get("columns") or "").strip()
            to_drop = []
            if columns_str:
                if columns_str.startswith("["):
                    try:
                        to_drop = json.loads(columns_str)
                        if not isinstance(to_drop, list):
                            to_drop = []
                    except json.JSONDecodeError:
                        to_drop = []
                if not to_drop:
                    to_drop = [c.strip() for c in columns_str.split(",") if c.strip()]
            return [c for c in inp if c not in to_drop]

        if typ == "select_columns":
            inp = upstream_columns(node_id, "dataframe")
            if inp is None:
                return None
            columns_str = (node.properties.get("columns") or "").strip()
            if not columns_str:
                return inp
            to_keep = [c.strip() for c in columns_str.split(",") if c.strip()]
            if not to_keep:
                return inp
            return [c for c in inp if c in to_keep]

        if typ == "feature_router":
            raw = node.properties.get("_feature_groups", "")
            if not raw:
                return []
            try:
                groups = json.loads(raw)
                return list(groups.get(port_name, []))
            except (json.JSONDecodeError, TypeError):
                return []

        passthrough = {
            "data_profiler", "missing_values", "missing_value_handler", "outlier_treatment",
            "feature_scaling", "categorical_encoding", "train_test_split",
            "statistics", "correlation_analysis", "distribution_analysis", "relationship_test",
            "console", "save_dataset", "combine_datasets",
        }
        if typ in passthrough:
            return upstream_columns(node_id, "dataframe")
        return None
    
    def _get_target_from_connected_dataset(self, node: NodeInstance) -> Optional[str]:
        """Get target column from connected dataset node (traces back through connections)."""
        if not self.graph_model or not self.dataset_manager:
            return None
        
        # Trace back through connections to find dataset node
        visited = set()
        to_check = [node.node_id]
        
        while to_check:
            current_id = to_check.pop(0)
            if current_id in visited:
                continue
            visited.add(current_id)
            
            # Check all incoming connections
            for connection in self.graph_model.connections:
                if connection.target_node == current_id:
                    source_node = self.graph_model.nodes.get(connection.source_node)
                    if not source_node:
                        continue
                    
                    # If this is a dataset node, get target from it
                    if source_node.definition.type_name == "dataset":
                        dataset_id = source_node.properties.get("dataset_id")
                        if dataset_id:
                            # Get target from Data Inspector config first, then from dataset ref
                            if self.data_inspector:
                                config = self.data_inspector.get_dataset_config(dataset_id)
                                if config and config.get("target_column"):
                                    return config.get("target_column")
                            
                            # Fallback to dataset ref
                            dataset = self.dataset_manager.get_dataset(dataset_id)
                            if dataset and dataset.target_column:
                                return dataset.target_column
                    
                    # Continue tracing back (for train/test split nodes, etc.)
                    if connection.source_node not in visited:
                        to_check.append(connection.source_node)
        
        return None
    
    def _detect_connected_model_type(self, node: NodeInstance) -> Optional[str]:
        """Detect model type from connected algorithm nodes."""
        if not self.graph_model:
            return None
        
        # Mapping from node type_name to model_type string
        MODEL_TYPE_MAP = {
            "random_forest": "random_forest",
            "svm": "svm",
            "logistic_regression": "logistic_regression",
            "linear_regression": "linear_regression",
            "gradient_boosting": "gradient_boosting",
            "adaboost": "adaboost",
            "knn": "knn",
            "naive_bayes": "naive_bayes",
            "kmeans": "kmeans",
        }
        
        # Check for connections to base_model input port
        for connection in self.graph_model.connections:
            if connection.target_node == node.node_id and connection.target_port == "base_model":
                source_node = self.graph_model.nodes.get(connection.source_node)
                if source_node:
                    node_type = source_node.definition.type_name
                    if node_type in MODEL_TYPE_MAP:
                        return MODEL_TYPE_MAP[node_type]
        
        # Also check if any model node outputs to this node's input
        # (in case the connection is made differently)
        for connection in self.graph_model.connections:
            if connection.target_node == node.node_id:
                source_node = self.graph_model.nodes.get(connection.source_node)
                if source_node and source_node.definition.type_name in MODEL_TYPE_MAP:
                    # Check if this is a model output port
                    for output_port in source_node.definition.outputs:
                        if output_port.name == "model" and connection.source_port == "model":
                            return MODEL_TYPE_MAP[source_node.definition.type_name]
        
        return None

    def _update_dataset_limits_and_shape(self, node: NodeInstance, row_limit_widget: SliderWithEdit, shape_label: QLabel, dataset_id: str) -> None:
        """Update row limit slider and size label based on selected dataset."""
        if not self.dataset_manager or not dataset_id:
            row_limit_widget.setRange(0, 1_000_000_000)
            row_limit_widget.setValue(0)
            shape_label.setText("Rows: — , Cols: —")
            return
        
        ref = self.dataset_manager.get_dataset(dataset_id)
        if not ref or ref.dataframe is None:
            row_limit_widget.setRange(0, 1_000_000_000)
            row_limit_widget.setValue(0)
            shape_label.setText("Rows: — , Cols: —")
            return
        
        rows, cols = ref.dataframe.shape
        shape_label.setText(f"Rows: {rows} , Cols: {cols}")
        
        # Set slider max to dataset row count (allow 0 for "all rows")
        row_limit_widget.blockSignals(True)
        
        # Get current value - prefer the widget's current value if user is editing, otherwise use saved property
        current_widget_value = int(row_limit_widget.value())
        try:
            saved_limit = int(node.properties.get("row_limit", "0") or 0)
        except (ValueError, TypeError):
            saved_limit = 0
        
        # Use the widget value if it's valid, otherwise use saved value
        # This preserves user's input while they're editing
        if 0 <= current_widget_value <= rows:
            current_limit = current_widget_value
        elif 0 <= saved_limit <= rows:
            current_limit = saved_limit
        else:
            # Only auto-set if both values are invalid
            if saved_limit < 0 or saved_limit > rows:
                current_limit = 0  # Default to 0 (all rows) if invalid
            else:
                current_limit = saved_limit
        
        # Update the range to match dataset size
        # We start start from 0 because 0 means "All Rows"
        row_limit_widget.setRange(0, max(1, rows))
        
        # Only update the widget value if it's different and invalid, to avoid disrupting user input
        if current_widget_value < 0 or current_widget_value > rows:
            row_limit_widget.setValue(float(current_limit))
        # If current widget value is valid, keep it (don't change it)
        
        row_limit_widget.blockSignals(False)
        
        # Persist the current valid value
        node.properties["row_limit"] = str(current_limit)

    def bind_node(self, node: Optional[NodeInstance]) -> None:
        self._active_node = node
        self._clear_content()
        
        if not node:
            self.header.setText("Properties")
            return
        self.header.setText(node.definition.display_name)
        schema = PROPERTY_SCHEMAS.get(node.definition.type_name, {})

        if node.definition.type_name == "data_input":
            form_layout = self._get_form_layout()
            current_format = (node.properties.get("format") or "json").replace("_", " ").title()
            format_label = WrappingLabel(current_format)
            format_label.setStyleSheet("color: #dddddd; padding: 4px;")
            self._add_form_row(form_layout, "Format:", format_label)
            guidance = WrappingLabel("Use Edit Data on the node to edit and validate its value.")
            guidance.setStyleSheet("color: #999999; padding: 6px 4px;")
            form_layout.addRow(guidance)
            return
        
        # Special handling for dataset and test_dataset nodes
        if node.definition.type_name in ("dataset", "test_dataset"):
            form_layout = self._get_form_layout()
            # Create dataset dropdown
            dataset_combo = QComboBox()
            dataset_combo.addItem("-- Select Dataset --", "")
            
            if self.dataset_manager:
                datasets = self.dataset_manager.list_datasets()
                current_dataset_id = node.properties.get("dataset_id", "")
                for ref in datasets:
                    display_text = f"{ref.name} ({ref.shape_text})"
                    dataset_combo.addItem(display_text, ref.dataset_id)
                    if ref.dataset_id == current_dataset_id:
                        dataset_combo.setCurrentIndex(dataset_combo.count() - 1)
            
            def handle_dataset_change(index: int) -> None:
                dataset_id = dataset_combo.itemData(index)
                if dataset_id:
                    node.properties["dataset_id"] = dataset_id
                    # Update row limit max/value and shape when dataset changes
                    self._update_dataset_limits_and_shape(node, row_limit_spin, shape_label, dataset_id)
                    self.properties_changed.emit(node.node_id, dict(node.properties))
            
            dataset_combo.currentIndexChanged.connect(handle_dataset_change)
            dataset_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            self._add_form_row(form_layout, "Dataset:", dataset_combo)
            self._editors["dataset_id"] = dataset_combo
            
            # Dataset info (rows x cols)
            shape_label = QLabel("Rows: — , Cols: —")
            shape_label.setStyleSheet("color: #bbbbbb; font-size: 11px; padding: 2px 4px;")
            # Filled later by helper
            self._add_form_row(form_layout, "Size:", shape_label)
            self._editors["_dataset_shape"] = shape_label
            
            # Row limit
            # Row limit
            row_limit_slider = SliderWithEdit(min_val=0, max_val=100000, default_val=0, step=100, decimals=0)
            # Initialize using helper to respect dataset size
            self._update_dataset_limits_and_shape(node, row_limit_slider, shape_label, node.properties.get("dataset_id", ""))
            def handle_row_limit_change(val: float) -> None:
                """Handle row limit change - update property without triggering automatic reset."""
                if not self._active_node or self._active_node.node_id != node.node_id:
                    return
                node.properties["row_limit"] = str(int(val))
                self.properties_changed.emit(node.node_id, dict(node.properties))
            
            row_limit_slider.valueChanged.connect(handle_row_limit_change)
            self._add_form_row(form_layout, "Row Limit (0 = all):", row_limit_slider)
            self._editors["row_limit"] = row_limit_slider
            return
        
        # Special handling for filter_rows node
        if node.definition.type_name == "filter_rows":
            self._build_filter_rows_ui(node, schema)
            return
        
        # Special handling for preprocessing nodes with conditional properties
        if node.definition.type_name in ("outlier_treatment", "distribution_transform", "categorical_normalize", 
                                         "rare_category_consolidation", "categorical_encoding", "feature_scaling"):
            self._build_preprocessing_node_ui(node, schema)
            return
        
        # Special handling for linear regression node (dynamic display name and conditional properties)
        if node.definition.type_name == "linear_regression":
            self._build_linear_regression_ui(node, schema)
            return
        
        # Special handling for algorithm nodes (use _build_algorithm_node_ui for proper checkbox handling)
        algorithm_nodes = [
            "random_forest", "svm", "logistic_regression", "gradient_boosting", 
            "adaboost", "knn", "naive_bayes", "kmeans", "xgboost", "lightgbm", "catboost", "neural_network"
        ]
        if node.definition.type_name in algorithm_nodes:
            self._build_algorithm_node_ui(node, schema)
            return
        
        # Special handling for nodes that accept multiple columns via drag-and-drop
        if node.definition.type_name in ("select_columns", "drop_columns", "group_by", "aggregate"):
            self._build_multi_column_node_ui(node, schema)
            return
        
        # Special handling for DL Activation Config node - uses MultiColumnDropWidget for target
        if node.definition.type_name == "dl_activation_config":
            self._build_dl_activation_config_ui(node, schema)
            return
        
        # Special handling for statistics node
        if node.definition.type_name == "statistics":
            self._build_statistics_node_ui(node, schema)
            return
        
        # Get default form layout for backward compatibility
        form_layout = self._get_form_layout()
        
        # Special handling for synthetic_input nodes
        if node.definition.type_name == "synthetic_input":
            form_layout = self._get_form_layout("Model Information")
            # Show model_id and model_name as read-only or simple fields
            for key in ["model_id", "model_name"]:
                if key in schema:
                    field = schema[key]
                    current_value = node.properties.get(key, field.default)
                    editor = ResponsiveLineEdit(current_value)
                    editor.setReadOnly(True)
                    editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                    label_text = f"{field.label}{' *' if field.required else ''}"
                    self._add_form_row(form_layout, label_text, editor)
                    self._editors[key] = editor
            
            # Show feature schema if available
            schema_raw = node.properties.get("schema", "[]")
            try:
                feature_schema = json.loads(schema_raw)
                if feature_schema:
                    features_text = "\n".join([f"• {spec.get('name', 'Unknown')} ({spec.get('kind', 'unknown')})" for spec in feature_schema])
                    features_label = QLabel(features_text)
                    features_label = WrappingLabel(features_text)
                    features_label.setStyleSheet("color: #bbbbbb; font-size: 11px; padding: 5px;")
                    features_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
                    self._add_form_row(form_layout, "Columns:", features_label)
                    self._editors["_features_display"] = features_label
            except (json.JSONDecodeError, AttributeError):
                pass
            
            # Add Edit Samples button instead of showing schema/rows as JSON
            self._edit_samples_btn = QPushButton("Edit Samples...")
            self._edit_samples_btn.clicked.connect(self.edit_samples_requested.emit)
            self._edit_samples_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            self._add_form_row(form_layout, "Input Data:", self._edit_samples_btn)
            return
        
        # Special handling for visualization nodes
        viz_node_types = ["histogram", "scatter_plot", "feature_distribution", "correlation_heatmap",
                         "box_plot", "line_plot", "roc_curve", "pr_curve",
                         "confusion_matrix", "residual_plot", "prediction_vs_actual"]
        if node.definition.type_name in viz_node_types:
            self._build_visualization_ui(node, schema)
            return
        
        # Legacy handling for feature_distribution (should not reach here if above works)
        if node.definition.type_name == "feature_distribution":
            form_layout = self._get_form_layout("Column Selection")
            
            # Single column drag-and-drop widget
            features_drop = ColumnDropWidget("Drop feature column here")
            features_value = node.properties.get("features", "")
            # Handle both JSON array format and single column name
            if features_value:
                try:
                    features_json = json.loads(features_value) if isinstance(features_value, str) else features_value
                    if isinstance(features_json, list) and len(features_json) > 0:
                        # Take first feature if it's an array
                        features_drop.set_column(str(features_json[0]))
                    elif isinstance(features_json, str):
                        features_drop.set_column(features_json)
                except (json.JSONDecodeError, TypeError):
                    # Treat as single column name
                    features_drop.set_column(features_value)
            
            features_drop.column_dropped.connect(lambda col: self._handle_column_drop("features", col))
            form_layout.addRow("Column:", features_drop)
            self._editors["features"] = features_drop
            
            # Regular properties
            for key, field in schema.items():
                if key == "features":
                    continue  # Handled above with ColumnDropWidget
                current_value = node.properties.get(key, field.default)
                if field.options:
                    editor = QComboBox()
                    editor.addItems(field.options)
                    if current_value not in field.options:
                        editor.addItem(current_value)
                    editor.setCurrentText(current_value)
                    editor.currentTextChanged.connect(lambda value, key=key: self._handle_choice_change(key, value))
                else:
                    editor = ResponsiveLineEdit(current_value)
                    editor.editingFinished.connect(lambda key=key, widget=editor: self._handle_text_change(key, widget))
                label_text = f"{field.label}{' *' if field.required else ''}"
                editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                self._add_form_row(form_layout, label_text, editor)
                self._editors[key] = editor
            
            # Add Generate Graph button
            generate_btn = QPushButton("Generate Graph")
            generate_btn.clicked.connect(lambda: self._generate_graph_requested(node.node_id))
            generate_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            label = WrappingLabel("")
            label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
            form_layout.addRow(label, generate_btn)
            self._editors["_generate_btn"] = generate_btn
            return

        # Special handling for python_code node (improved code editor)
        if node.definition.type_name == "python_code":
            # Editor Selection
            editor_layout = self._get_form_layout("Editor Settings")
            editor_combo = QComboBox()
            editor_combo.addItems(["VS Code", "Cursor", "PyCharm", "Sublime Text", "Built-in"])
            editor_pref = node.properties.get("editor_preference", "Built-in")
            if editor_pref in ["VS Code", "Cursor", "PyCharm", "Sublime Text", "Built-in"]:
                editor_combo.setCurrentText(editor_pref)
            editor_combo.currentTextChanged.connect(lambda value: self._handle_choice_change("editor_preference", value))
            editor_layout.addRow("Preferred Editor:", editor_combo)
            self._editors["editor_preference"] = editor_combo
            
            # Open in External Editor button
            open_external_btn = QPushButton("Open in External Editor")
            open_external_btn.clicked.connect(lambda: self._open_in_external_editor(node))
            editor_layout.addRow("", open_external_btn)
            self._editors["_open_external_btn"] = open_external_btn
            
            # Code Editor Section
            code_layout = self._get_form_layout("Custom Code")
            code_value = node.properties.get("code", "")
            
            # Add header info label
            header_info = QLabel(
                "Code will be wrapped with headers/footers automatically.\n"
                "Available variables: df (dataframe), inputs (dict), np (numpy), pd (pandas), variables (VariableStore)"
            )
            header_info.setWordWrap(True)
            header_info.setStyleSheet("color: #888888; font-size: 11px; padding: 8px; background-color: #2d2d30; border-radius: 4px;")
            code_layout.addRow("", header_info)
            
            # Improved code editor with better styling
            code_editor = QTextEdit()
            code_editor.setPlainText(code_value)
            code_editor.setPlaceholderText(
                "# Your custom code here\n"
                "# df: incoming dataframe\n"
                "# inputs: dict of all inputs\n"
                "# np: numpy, pd: pandas\n"
                "# variables: VariableStore for pipeline variables\n"
                "# Set 'df' to modify dataframe, 'result' to return a value"
            )
            # Better styling for code editor
            code_editor.setStyleSheet("""
                QTextEdit {
                    background-color: #1e1e1e;
                    color: #d4d4d4;
                    font-family: 'Consolas', 'Monaco', 'Courier New', monospace;
                    font-size: 12px;
                    border: 1px solid #3e3e42;
                    border-radius: 4px;
                    padding: 8px;
                    selection-background-color: #264f78;
                }
                QTextEdit:focus {
                    border: 1px solid #007acc;
                }
            """)
            code_editor.setMinimumHeight(300)
            
            def update_code():
                # Ensure code has proper headers/footers
                code = code_editor.toPlainText()
                node.properties["code"] = code
                self.properties_changed.emit(node.node_id, dict(node.properties))
            
            code_editor.textChanged.connect(update_code)
            code_editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            self._add_form_row(code_layout, "Code:", code_editor)
            self._editors["code"] = code_editor
            
            # Show generated wrapper code
            wrapper_info = QLabel("Code will be automatically wrapped with input/output handling")
            wrapper_info.setWordWrap(True)
            wrapper_info.setStyleSheet("color: #4ec9b0; font-size: 10px; padding: 4px;")
            code_layout.addRow("", wrapper_info)
            return
        
        # Special handling for log node (multiline message editor)
        if node.definition.type_name == "log":
            form_layout = self._get_form_layout("Log Settings")
            message_value = node.properties.get("message", "")
            message_editor = QTextEdit()
            message_editor.setPlainText(message_value)
            message_editor.setPlaceholderText("Enter log message")
            message_editor.setMaximumHeight(80)
            def update_message():
                node.properties["message"] = message_editor.toPlainText()
                self.properties_changed.emit(node.node_id, dict(node.properties))
            message_editor.textChanged.connect(update_message)
            message_editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
            self._add_form_row(form_layout, "Message:", message_editor)
            self._editors["message"] = message_editor
            # Add other properties normally
            for prop_name, prop_field in schema.items():
                if prop_name != "message":
                    self._add_property_field(node, prop_name, prop_field, form_layout)
            return
        
        # ── Spawn (sender) node: show auto-generated ID as read-only ──
        if node.definition.type_name == "spawn":
            form_layout = self._get_form_layout("Spawn Configuration")
            channel_id = node.node_id[:6]
            id_label = QLabel(f"#{channel_id}")
            id_label.setStyleSheet("color: #00cfd8; font-size: 13px; font-weight: bold; padding: 4px;")
            self._add_form_row(form_layout, "Channel ID:", id_label)
            info_label = QLabel("This ID is automatic. Add Use Spawn wherever you want to retrieve this value.")
            info_label.setStyleSheet("color: #888; font-size: 11px; padding: 4px;")
            info_label.setWordWrap(True)
            self._add_form_row(form_layout, "", info_label)
            return
        
        # ── Use Spawn (receiver): dropdown of available Spawn nodes ──
        if node.definition.type_name == "spawn_use":
            form_layout = self._get_form_layout("Use Spawn")
            current_channel = node.properties.get("spawn_channel", "")
            
            channel_combo = QComboBox()
            channel_combo.addItem("-- Select Spawn --", "")
            
            # Collect all Spawn sender nodes from the graph
            spawn_entries = []
            if self.graph_model and hasattr(self.graph_model, "nodes"):
                for nid, inst in self.graph_model.nodes.items():
                    if inst.definition.type_name == "spawn" and nid != node.node_id:
                        ch = nid[:6]
                        spawn_entries.append((ch, f"Spawn #{ch}"))
            
            spawn_entries.sort(key=lambda x: x[0])
            
            for ch, label in spawn_entries:
                channel_combo.addItem(label, ch)
            
            idx = channel_combo.findData(current_channel)
            if idx >= 0:
                channel_combo.setCurrentIndex(idx)
            elif current_channel:
                channel_combo.addItem(f"Spawn #{current_channel} (Missing)", current_channel)
                channel_combo.setCurrentIndex(channel_combo.count() - 1)
            
            def on_channel_selected(index: int) -> None:
                ch_value = channel_combo.itemData(index)
                if ch_value is not None:
                    node.properties["spawn_channel"] = ch_value
                    self.properties_changed.emit(node.node_id, dict(node.properties))
            
            channel_combo.currentIndexChanged.connect(on_channel_selected)
            channel_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            self._add_form_row(form_layout, "Source Spawn:", channel_combo)
            self._editors["spawn_channel"] = channel_combo
            
            if not spawn_entries:
                info_label = QLabel("No Spawn nodes yet. Add a Spawn node first.")
                info_label.setStyleSheet("color: #ff9944; font-size: 11px; padding: 4px;")
                info_label.setWordWrap(True)
                self._add_form_row(form_layout, "", info_label)
            return
        
        # Regular property handling for other node types
        form_layout = self._get_form_layout()
        for key, field in schema.items():
            # Check if this is a column field that should use drag-and-drop
            is_column_field = any(col_key in key.lower() for col_key in ["column", "feature", "group_by"])
            # Skip if it's an array field that we want to convert to single column
            if key in ("group_by_columns", "features") and "json array" in field.label.lower():
                # Convert to single column drop widget
                column_drop = ColumnDropWidget(f"Drop {field.label.replace('(JSON array)', '').strip().lower()} here")
                current_value = node.properties.get(key, "")
                # Handle JSON array format
                if current_value:
                    try:
                        value_json = json.loads(current_value) if isinstance(current_value, str) else current_value
                        if isinstance(value_json, list) and len(value_json) > 0:
                            column_drop.set_column(str(value_json[0]))
                        elif isinstance(value_json, str):
                            column_drop.set_column(value_json)
                    except (json.JSONDecodeError, TypeError):
                        column_drop.set_column(str(current_value))
                column_drop.column_dropped.connect(lambda col, k=key: self._handle_column_drop(k, col))
                label_text = field.label.replace("(JSON array)", "").strip()
                if field.required:
                    label_text += " *"
                column_drop.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                self._add_form_row(form_layout, f"{label_text}:", column_drop)
                self._editors[key] = column_drop
                continue
            
            current_value = node.properties.get(key, field.default)
            
            if field.property_type == "parameter_ranges":
                editor = ParameterRangesEditor(current_value)
                editor.value_changed.connect(
                    lambda value, key=key: self._handle_choice_change(key, value)
                )
                editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
                label_text = f"{field.label}{' *' if field.required else ''}"
                self._add_form_row(form_layout, label_text, editor)
                self._editors[key] = editor
                continue

            # Handle Column Selection Header
            if field.property_type == "column" or key == "target_column":
                editor = QComboBox()
                editor.addItem("-- Select Column --", "")
                available_columns = self._get_available_columns(node)
                
                # Add columns
                for col in available_columns:
                    editor.addItem(col, col)
                
                # Set current value
                index = editor.findData(current_value)
                if index >= 0:
                    editor.setCurrentIndex(index)
                else:
                    # If value exists but not in columns (e.g. dynamic content changed), add it momentarily or keep at 0
                    if current_value:
                        editor.addItem(f"{current_value} (Missing)", current_value)
                        editor.setCurrentIndex(editor.count() - 1)
                        
                editor.currentTextChanged.connect(lambda value, key=key, w=editor: self._handle_choice_change(key, w.currentData()))
                editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                label_text = f"{field.label}{' *' if field.required else ''}"
                self._add_form_row(form_layout, label_text, editor)
                self._editors[key] = editor
                continue
            
            # Handle slider property type
            if field.property_type == "slider":
                try:
                    current_float = float(current_value) if current_value else float(field.default)
                except (ValueError, TypeError):
                    current_float = float(field.default)
                
                editor = SliderWithEdit(
                    min_val=field.slider_min,
                    max_val=field.slider_max,
                    default_val=current_float,
                    step=field.slider_step,
                    decimals=field.slider_decimals
                )
                
                def on_slider_change(value, key=key, decimals=field.slider_decimals):
                    if decimals > 0:
                        self._handle_choice_change(key, str(value))
                    else:
                        self._handle_choice_change(key, str(int(value)))
                
                editor.valueChanged.connect(on_slider_change)
                editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                label_text = f"{field.label}{' *' if field.required else ''}"
                self._add_form_row(form_layout, label_text, editor)
                self._editors[key] = editor
                continue

            if field.options:
                editor = QComboBox()
                editor.addItems(field.options)
                if current_value not in field.options:
                    editor.addItem(current_value)
                editor.setCurrentText(current_value)
                editor.currentTextChanged.connect(lambda value, key=key: self._handle_choice_change(key, value))
                editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                label_text = f"{field.label}{' *' if field.required else ''}"
                self._add_form_row(form_layout, label_text, editor)
                self._editors[key] = editor
            else:
                editor = ResponsiveLineEdit(current_value)
                editor.editingFinished.connect(lambda key=key, widget=editor: self._handle_text_change(key, widget))
                label_text = f"{field.label}{' *' if field.required else ''}"
                editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                self._add_form_row(form_layout, label_text, editor)
                self._editors[key] = editor

    def _handle_text_change(self, key: str, editor: QLineEdit) -> None:
        if not self._active_node:
            return
        self._active_node.properties[key] = editor.text()
        
        # Set user override flag for columns property on auto-config nodes
        # This prevents auto-config from overwriting user edits
        if key == "columns" and self._active_node.definition.type_name in ("feature_scaling", "categorical_encoding", "drop_columns"):
            self._active_node.properties["columns_user_override"] = "true"
            # Clear the auto-applied flag since user has taken control
            if "columns_auto_applied" in self._active_node.properties:
                del self._active_node.properties["columns_auto_applied"]
        
        self.properties_changed.emit(self._active_node.node_id, dict(self._active_node.properties))

    def _handle_multiline_change(self, key: str, editor: QTextEdit) -> None:
        if not self._active_node:
            return
        self._active_node.properties[key] = editor.toPlainText()
        self.properties_changed.emit(self._active_node.node_id, dict(self._active_node.properties))

    def _handle_choice_change(self, key: str, value: str) -> None:
        if not self._active_node:
            return
        self._active_node.properties[key] = value
        self.properties_changed.emit(self._active_node.node_id, dict(self._active_node.properties))
    
    def _build_visualization_ui(self, node: NodeInstance, schema: Dict[str, PropertyField]) -> None:
        """Build comprehensive UI for visualization nodes with all customization options."""
        node_type = node.definition.type_name
        
        # Data Configuration Section
        data_layout = self._get_form_layout("Data Configuration")
        
        if node_type == "scatter_plot":
            # X Column
            x_drop = ColumnDropWidget("Drop X-axis column here")
            x_col = node.properties.get("x_column", "")
            if x_col:
                x_drop.set_column(x_col)
            x_drop.column_dropped.connect(lambda col: self._handle_column_drop("x_column", col))
            x_drop.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            self._add_form_row(data_layout, "X Column:", x_drop)
            self._editors["x_column"] = x_drop
            
            # Y Column
            y_drop = ColumnDropWidget("Drop Y-axis column here")
            y_col = node.properties.get("y_column", "")
            if y_col:
                y_drop.set_column(y_col)
            y_drop.column_dropped.connect(lambda col: self._handle_column_drop("y_column", col))
            y_drop.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            self._add_form_row(data_layout, "Y Column:", y_drop)
            self._editors["y_column"] = y_drop
            
            # Color By Column
            color_drop = ColumnDropWidget("Drop column to color by (optional)")
            color_col = node.properties.get("color_by", "")
            if color_col:
                color_drop.set_column(color_col)
            color_drop.column_dropped.connect(lambda col: self._handle_column_drop("color_by", col))
            color_drop.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            self._add_form_row(data_layout, "Color By:", color_drop)
            self._editors["color_by"] = color_drop
        
        elif node_type == "feature_distribution":
            features_drop = ColumnDropWidget("Drop feature column here")
            features_value = node.properties.get("features", "")
            if features_value:
                try:
                    features_json = json.loads(features_value) if isinstance(features_value, str) else features_value
                    if isinstance(features_json, list) and len(features_json) > 0:
                        features_drop.set_column(str(features_json[0]))
                    elif isinstance(features_json, str):
                        features_drop.set_column(features_json)
                except (json.JSONDecodeError, TypeError):
                    features_drop.set_column(features_value)
            features_drop.column_dropped.connect(lambda col: self._handle_column_drop("features", col))
            features_drop.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            self._add_form_row(data_layout, "Column:", features_drop)
            self._editors["features"] = features_drop
        
        # Title and Labels Section
        labels_layout = self._get_form_layout("Title & Labels")
        if "title" in schema:
            self._add_property_editor(node, "title", schema.get("title"), labels_layout)
        if "x_label" in schema:
            self._add_property_editor(node, "x_label", schema.get("x_label"), labels_layout)
        if "y_label" in schema:
            self._add_property_editor(node, "y_label", schema.get("y_label"), labels_layout)
        # Axes Configuration Section
        axes_layout = self._get_form_layout("Axes Configuration")
        if "invert_x" in schema:
            self._add_property_editor(node, "invert_x", schema.get("invert_x"), axes_layout)
        if "invert_y" in schema:
            self._add_property_editor(node, "invert_y", schema.get("invert_y"), axes_layout)
        if "swap_axes" in schema:
            self._add_property_editor(node, "swap_axes", schema.get("swap_axes"), axes_layout)
        if "x_scale" in schema:
            self._add_property_editor(node, "x_scale", schema.get("x_scale"), axes_layout)
        if "y_scale" in schema:
            self._add_property_editor(node, "y_scale", schema.get("y_scale"), axes_layout)
        
        # Colors Section
        colors_layout = self._get_form_layout("Colors")
        color_properties = [k for k in schema.keys() if "color" in k.lower() and k not in ("color_by", "colormap")]
        for key in color_properties:
            self._add_property_editor(node, key, schema.get(key), colors_layout)
        if "colormap" in schema:
            self._add_property_editor(node, "colormap", schema.get("colormap"), colors_layout)
        
        # Styling Section
        style_layout = self._get_form_layout("Styling")
        style_properties = [k for k in schema.keys() if any(term in k.lower() for term in ["width", "size", "alpha", "style", "bins"])]
        for key in style_properties:
            self._add_property_editor(node, key, schema.get(key), style_layout)
        
        # Display Options Section
        display_layout = self._get_form_layout("Display Options")
        display_properties = [k for k in schema.keys() if any(term in k.lower() for term in ["visible", "show", "grid", "legend"])]
        for key in display_properties:
            self._add_property_editor(node, key, schema.get(key), display_layout)
        
        # Smoothing Section
        smoothing_layout = self._get_form_layout("Smoothing")
        smoothing_enabled = node.properties.get("smoothing_enabled", "false").lower() == "true"
        smoothing_method = node.properties.get("smoothing_method", "none")
        smoothing_properties = [k for k in schema.keys() if k.startswith("smoothing_")]
        
        # Enable/Disable smoothing checkbox
        if "smoothing_enabled" in schema:
            self._add_property_editor(node, "smoothing_enabled", schema.get("smoothing_enabled"), smoothing_layout)
        
        # Method selection
        if "smoothing_method" in schema:
            method_editor = self._add_property_editor(node, "smoothing_method", schema.get("smoothing_method"), smoothing_layout)
            # Connect to update visibility
            if isinstance(method_editor, QComboBox):
                method_editor.currentTextChanged.connect(lambda: self._update_smoothing_ui_visibility(node, smoothing_layout, schema))
        
        # Conditional properties based on method
        if smoothing_enabled and smoothing_method != "none":
            if smoothing_method in ("moving_average", "savgol"):
                if "smoothing_window" in schema:
                    self._add_property_editor(node, "smoothing_window", schema.get("smoothing_window"), smoothing_layout)
            if smoothing_method == "exponential":
                if "smoothing_alpha" in schema:
                    self._add_property_editor(node, "smoothing_alpha", schema.get("smoothing_alpha"), smoothing_layout)
            if smoothing_method == "savgol":
                if "smoothing_polyorder" in schema:
                    self._add_property_editor(node, "smoothing_polyorder", schema.get("smoothing_polyorder"), smoothing_layout)
            if smoothing_method == "gaussian":
                if "smoothing_sigma" in schema:
                    self._add_property_editor(node, "smoothing_sigma", schema.get("smoothing_sigma"), smoothing_layout)
            if smoothing_method == "custom":
                if "smoothing_expression" in schema:
                    # Custom expression as multiline editor
                    expr_value = node.properties.get("smoothing_expression", "")
                    expr_editor = QTextEdit()
                    expr_editor.setPlainText(expr_value)
                    expr_editor.setPlaceholderText("Enter custom smoothing expression (e.g., np.convolve(y, np.ones(5)/5, mode='valid'))")
                    expr_editor.setMaximumHeight(100)
                    expr_editor.setStyleSheet("""
                        QTextEdit {
                            background-color: #1e1e1e;
                            color: #d4d4d4;
                            font-family: 'Consolas', 'Monaco', 'Courier New', monospace;
                            font-size: 11px;
                            border: 1px solid #3e3e42;
                            border-radius: 4px;
                            padding: 6px;
                        }
                    """)
                    def update_expr():
                        node.properties["smoothing_expression"] = expr_editor.toPlainText()
                        self.properties_changed.emit(node.node_id, dict(node.properties))
                    expr_editor.textChanged.connect(update_expr)
                    expr_editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
                    self._add_form_row(smoothing_layout, "Custom Expression:", expr_editor)
                    self._editors["smoothing_expression"] = expr_editor
        
        # Dynamic Colors Section
        dynamic_colors_layout = self._get_form_layout("Dynamic Colors")
        dynamic_color_properties = [k for k in schema.keys() if k in ("color_scheme", "gradient_start", "gradient_end")]
        for key in dynamic_color_properties:
            self._add_property_editor(node, key, schema.get(key), dynamic_colors_layout)
        
        # Add remaining properties to General
        general_layout = self._get_form_layout("General")
        handled_keys = {"x_column", "y_column", "color_by", "features", "title",
                       "x_label", "y_label", "invert_x", "invert_y", "swap_axes",
                       "x_scale", "y_scale"} | set(color_properties) | set(style_properties) | set(display_properties) | set(smoothing_properties) | set(dynamic_color_properties)
        for key, field in schema.items():
            if key not in handled_keys:
                self._add_property_editor(node, key, field, general_layout)
        
        # Add Generate Graph button
        generate_btn = QPushButton("Generate Graph")
        generate_btn.clicked.connect(lambda: self._generate_graph_requested(node.node_id))
        generate_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        label = WrappingLabel("")
        label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        general_layout.addRow(label, generate_btn)
        self._editors["_generate_btn"] = generate_btn
    
    def _add_property_editor(self, node: NodeInstance, key: str, field: Optional[PropertyField], layout: QFormLayout) -> Optional[QWidget]:
        """Add a property editor widget to the layout with Unity-style responsive design. Returns the editor widget."""
        if not field:
            return None
        
        current_value = node.properties.get(key, field.default)
        label_text = f"{field.label}{' *' if field.required else ''}"
        
        # Create wrapping label for long text
        label = WrappingLabel(label_text)
        label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        
        # Color picker for color properties
        if "color" in key.lower() and key != "color_by" and key != "colormap":
            color_picker = ColorPickerWidget(current_value if current_value else field.default)
            color_picker.color_changed.connect(lambda color, k=key: self._handle_color_change(k, color))
            color_picker.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            layout.addRow(label, color_picker)
            self._editors[key] = color_picker
            return color_picker
        
        # ComboBox for options
        if field.options:
            editor = QComboBox()
            editor.addItems(field.options)
            if current_value not in field.options:
                editor.addItem(current_value)
            editor.setCurrentText(current_value)
            editor.currentTextChanged.connect(lambda value, k=key: self._handle_choice_change(k, value))
            editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            layout.addRow(label, editor)
            self._editors[key] = editor
            return editor
        
        # Handle slider property type
        if field.property_type == "slider":
            try:
                current_float = float(current_value) if current_value else float(field.default)
            except (ValueError, TypeError):
                current_float = float(field.default)
            
            editor = SliderWithEdit(
                min_val=field.slider_min,
                max_val=field.slider_max,
                default_val=current_float,
                step=field.slider_step,
                decimals=field.slider_decimals
            )
            
            def on_slider_change(value, key=key, decimals=field.slider_decimals):
                if decimals > 0:
                    self._handle_choice_change(key, str(value))
                else:
                    self._handle_choice_change(key, str(int(value)))
            
            editor.valueChanged.connect(on_slider_change)
            editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            layout.addRow(label, editor)
            self._editors[key] = editor
            return editor
        
        # Numeric inputs
        if any(key.endswith(suffix) for suffix in ["_size", "_width", "_alpha", "bins", "_window", "_sigma", "degree", "l1_ratio", "learning_rate_init", "tolerance"]) or key in ["alpha", "l1_ratio", "learning_rate_init", "tolerance", "degree", "max_iter", "random_state"]:
            try:
                num_value = float(current_value) if current_value else float(field.default)
                if key.endswith("_alpha"):
                    editor = QDoubleSpinBox()
                    editor.setRange(0.0, 1.0)
                    editor.setSingleStep(0.1)
                    editor.setDecimals(2)
                elif key.endswith("_sigma"):
                    editor = QDoubleSpinBox()
                    editor.setRange(0.1, 10.0)
                    editor.setSingleStep(0.1)
                    editor.setDecimals(2)
                else:
                    editor = QSpinBox()
                    editor.setRange(1, 1000)
                editor.setValue(int(num_value) if isinstance(editor, QSpinBox) else num_value)
                editor.valueChanged.connect(lambda value, k=key: self._handle_numeric_change(k, value))
                editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                layout.addRow(label, editor)
                self._editors[key] = editor
                return editor
            except (ValueError, TypeError):
                pass
        
        # Boolean/Checkbox for true/false options
        if field.options and len(field.options) == 2 and set(field.options) == {"true", "false"}:
            editor = QCheckBox()
            editor.setChecked(current_value.lower() == "true" if current_value else field.default.lower() == "true")
            editor.toggled.connect(lambda checked, k=key: self._handle_choice_change(k, "true" if checked else "false"))
            layout.addRow(label, editor)
            self._editors[key] = editor
            return editor
        
        # For long text fields, use QTextEdit with limited height
        text_value = str(current_value) if current_value else field.default
        if len(text_value) > 50 or "\n" in text_value:
            # Use QTextEdit for long text with word wrapping
            editor = QTextEdit()
            editor.setPlainText(text_value)
            editor.setMaximumHeight(80)
            editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
            editor.setStyleSheet("""
                QTextEdit {
                    background-color: #3c3c3c;
                    color: #cccccc;
                    border: 1px solid #5a5a5a;
                    border-radius: 3px;
                    padding: 4px;
                    font-size: 11px;
                }
                QTextEdit:focus {
                    border: 1px solid #007acc;
                }
            """)
            editor.textChanged.connect(lambda: self._handle_multiline_change(key, editor))
            layout.addRow(label, editor)
            self._editors[key] = editor
            return editor
        
        # Default: responsive line edit with tooltip for long text
        editor = ResponsiveLineEdit(text_value)
        editor.editingFinished.connect(lambda k=key, w=editor: self._handle_text_change(k, w))
        editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        layout.addRow(label, editor)
        self._editors[key] = editor
        return editor
    
    def _update_smoothing_ui_visibility(self, node: NodeInstance, layout: QFormLayout, schema: Dict[str, PropertyField]) -> None:
        """Update visibility of smoothing properties based on method selection."""
        # This will be called when smoothing method changes
        # Rebuild the smoothing section
        pass
    
    def _handle_color_change(self, key: str, color: str) -> None:
        """Handle color picker change."""
        if not self._active_node:
            return
        self._active_node.properties[key] = color
        self.properties_changed.emit(self._active_node.node_id, dict(self._active_node.properties))
    
    def _handle_numeric_change(self, key: str, value: float | int) -> None:
        """Handle numeric input change."""
        if not self._active_node:
            return
        self._active_node.properties[key] = str(value)
        self.properties_changed.emit(self._active_node.node_id, dict(self._active_node.properties))
    
    def _handle_column_drop(self, key: str, column_name: str) -> None:
        """Handle column drop for graph nodes."""
        if not self._active_node:
            return
        # Store as simple string, not JSON array
        self._active_node.properties[key] = column_name
        self.properties_changed.emit(self._active_node.node_id, dict(self._active_node.properties))
    
    def _handle_filter_column_drop(self, node: NodeInstance, column_name: str) -> None:
        """Handle column drop for filter_rows node."""
        if not self._active_node or self._active_node.node_id != node.node_id:
            return
        node.properties["filter_column"] = column_name
        # Update condition if operator and value are already set
        if node.properties.get("filter_operator") and node.properties.get("filter_value"):
            self._update_filter_condition(node)
        else:
            self.properties_changed.emit(node.node_id, dict(node.properties))
    
    def _build_filter_rows_ui(self, node: NodeInstance, schema: Dict[str, Any]) -> None:
        """Build UI for filter_rows node with column drag-and-drop and operator selection."""
        form_layout = self._get_form_layout("Filter Settings")
        
        # Column drag-and-drop widget
        column_drop = ColumnDropWidget("Drop column here to filter")
        current_col = node.properties.get("filter_column", "")
        if current_col:
            column_drop.set_column(current_col)
        column_drop.column_dropped.connect(lambda col: self._handle_filter_column_drop(node, col))
        column_drop.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._add_form_row(form_layout, "Column:", column_drop)
        self._editors["filter_column"] = column_drop
        
        # Operator dropdown
        operator_combo = QComboBox()
        operators = [">", "<", ">=", "<=", "==", "!=", "contains", "isin", "not_in"]
        operator_combo.addItems(operators)
        current_op = node.properties.get("filter_operator", ">")
        if current_op in operators:
            operator_combo.setCurrentText(current_op)
        else:
            operator_combo.setCurrentText(">")
        operator_combo.currentTextChanged.connect(lambda: self._update_filter_condition(node))
        operator_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._add_form_row(form_layout, "Operator:", operator_combo)
        self._editors["filter_operator"] = operator_combo
        
        # Value input
        value_edit = ResponsiveLineEdit(node.properties.get("filter_value", ""))
        value_edit.setPlaceholderText("Enter value to compare")
        value_edit.editingFinished.connect(lambda: self._update_filter_condition(node))
        value_edit.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._add_form_row(form_layout, "Value:", value_edit)
        self._editors["filter_value"] = value_edit
        
        # Advanced condition (optional)
        adv_form = self._get_form_layout("Advanced")
        condition_edit = ResponsiveLineEdit(node.properties.get("condition", ""))
        condition_edit.setPlaceholderText("Advanced: Custom expression (e.g., age > 18 and income < 50000)")
        condition_edit.editingFinished.connect(lambda: self._handle_filter_condition_change(node, condition_edit.text()))
        condition_edit.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._add_form_row(adv_form, "Custom Expression:", condition_edit)
        self._editors["condition"] = condition_edit
    
    def _build_preprocessing_node_ui(self, node: NodeInstance, schema: Dict[str, PropertyField]) -> None:
        """Build UI for preprocessing nodes with conditional property visibility."""
        form_layout = self._get_form_layout("Configuration")
        node_type = node.definition.type_name
        
        # Add all properties from schema, with conditional visibility where needed
        strategy_editor = None
        encoding_editor = None
        strategy_widgets = {}
        strategy_rows = {}
        hash_features_editor = None
        hash_row_idx = None
        
        # First pass: add all properties
        for key, field in schema.items():
            # These mappings are managed by the inline per-column controls.
            # Exposing serialized JSON here creates two conflicting editors.
            if (
                (node_type == "categorical_encoding" and key == "column_encodings")
                or (node_type == "feature_scaling" and key == "column_scalers")
            ):
                continue
            editor = self._add_property_editor(node, key, field, form_layout)
            if editor:
                # Store editors for conditional visibility
                if node_type == "outlier_treatment" and key == "strategy":
                    strategy_editor = editor
                elif node_type == "outlier_treatment" and key in ["lower_percentile", "upper_percentile", "iqr_multiplier", "zscore_threshold", "winsorize_limit"]:
                    strategy_widgets[key] = editor
                    # Find row index
                    for i in range(form_layout.rowCount()):
                        item = form_layout.itemAt(i, QFormLayout.FieldRole)
                        if item and item.widget() == editor:
                            strategy_rows[key] = i
                            break
                elif node_type == "categorical_encoding" and key == "encoding_method":
                    encoding_editor = editor
                elif node_type == "categorical_encoding" and key == "hash_features":
                    hash_features_editor = editor
                    # Find row index
                    for i in range(form_layout.rowCount()):
                        item = form_layout.itemAt(i, QFormLayout.FieldRole)
                        if item and item.widget() == editor:
                            hash_row_idx = i
                            break
        
        # Second pass: set initial visibility and connect signals for conditional properties
        if node_type == "outlier_treatment" and strategy_editor and isinstance(strategy_editor, QComboBox):
            strategy = node.properties.get("strategy", "iqr")
            
            def update_outlier_visibility():
                strategy = strategy_editor.currentText()
                for key, widget in strategy_widgets.items():
                    visible = False
                    if key in ["lower_percentile", "upper_percentile"]:
                        visible = strategy == "percentile"
                    elif key == "iqr_multiplier":
                        visible = strategy == "iqr"
                    elif key == "zscore_threshold":
                        visible = strategy == "zscore"
                    elif key == "winsorize_limit":
                        visible = strategy == "winsorize"
                    
                    widget.setVisible(visible)
                    # Also hide/show the label
                    if key in strategy_rows:
                        row_idx = strategy_rows[key]
                        label_item = form_layout.itemAt(row_idx, QFormLayout.LabelRole)
                        if label_item and label_item.widget():
                            label_item.widget().setVisible(visible)
            
            # Set initial visibility
            for key, widget in strategy_widgets.items():
                visible = False
                if key in ["lower_percentile", "upper_percentile"]:
                    visible = strategy == "percentile"
                elif key == "iqr_multiplier":
                    visible = strategy == "iqr"
                elif key == "zscore_threshold":
                    visible = strategy == "zscore"
                elif key == "winsorize_limit":
                    visible = strategy == "winsorize"
                widget.setVisible(visible)
                if key in strategy_rows:
                    row_idx = strategy_rows[key]
                    label_item = form_layout.itemAt(row_idx, QFormLayout.LabelRole)
                    if label_item and label_item.widget():
                        label_item.widget().setVisible(visible)
            
            # Connect signal
            strategy_editor.currentTextChanged.connect(update_outlier_visibility)
        
        elif node_type == "categorical_encoding" and encoding_editor and hash_features_editor and isinstance(encoding_editor, QComboBox):
            def update_encoding_visibility():
                method = encoding_editor.currentText()
                visible = method == "hashing"
                hash_features_editor.setVisible(visible)
                if hash_row_idx is not None:
                    label_item = form_layout.itemAt(hash_row_idx, QFormLayout.LabelRole)
                    if label_item and label_item.widget():
                        label_item.widget().setVisible(visible)
            
            encoding_editor.currentTextChanged.connect(update_encoding_visibility)
            # Set initial visibility
            method = node.properties.get("encoding_method", "one_hot")
            update_encoding_visibility()
    
    def _build_algorithm_node_ui(self, node: NodeInstance, schema: Dict[str, PropertyField]) -> None:
        """Build UI for algorithm nodes. Target column must be explicitly selected by user."""
        form_layout = self._get_form_layout("Configuration")
        
        # Get current target (no auto-population - user must explicitly select)
        current_target = node.properties.get("target_column", "")
        
        # Add all properties
        for key, field in schema.items():
            if key == "target_column":
                # Use ColumnDropWidget for target column with auto-populated value
                target_drop = ColumnDropWidget("Drop target column here")
                if current_target:
                    target_drop.set_column(current_target)
                
                def handle_target_drop(column_name: str) -> None:
                    if not self._active_node or self._active_node.node_id != node.node_id:
                        return
                    node.properties["target_column"] = column_name if column_name else ""
                    self.properties_changed.emit(node.node_id, dict(node.properties))
                
                target_drop.column_dropped.connect(handle_target_drop)
                target_drop.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                self._add_form_row(form_layout, f"{field.label}:", target_drop)
                self._editors[key] = target_drop
            elif key == "problem_type":
                # For problem_type, try to auto-detect from dataset
                current_problem = node.properties.get("problem_type", field.default)
                if not current_problem or current_problem == field.default:
                    # Try to get from connected dataset
                    if self.graph_model:
                        for connection in self.graph_model.connections:
                            if connection.target_node == node.node_id:
                                source_node = self.graph_model.nodes.get(connection.source_node)
                                if source_node and source_node.definition.type_name == "dataset":
                                    dataset_id = source_node.properties.get("dataset_id")
                                    if dataset_id and self.data_inspector:
                                        config = self.data_inspector.get_dataset_config(dataset_id)
                                        if config and config.get("problem_type"):
                                            current_problem = config.get("problem_type")
                                            node.properties["problem_type"] = current_problem
                                            break
                
                editor = QComboBox()
                editor.addItems(field.options or [])
                if current_problem not in (field.options or []):
                    editor.addItem(current_problem)
                editor.setCurrentText(current_problem)
                editor.currentTextChanged.connect(lambda value, k=key: self._handle_choice_change(k, value))
                editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                label_text = f"{field.label}:"
                self._add_form_row(form_layout, label_text, editor)
                self._editors[key] = editor
            else:
                # Generic property editor for other fields
                self._add_property_editor(node, key, field, form_layout)
    
    def _build_linear_regression_ui(self, node: NodeInstance, schema: Dict[str, PropertyField]) -> None:
        """Build UI for linear regression node with conditional properties based on solver and degree."""
        form_layout = self._get_form_layout("Configuration")
        
        # Get current target (no auto-population - user must explicitly select)
        current_target = node.properties.get("target_column", "")
        
        # Store editors for conditional visibility
        degree_editor = None
        solver_editor = None
        loss_editor = None
        regularization_editor = None
        alpha_editor = None
        l1_ratio_editor = None
        max_iter_editor = None
        learning_rate_editor = None
        learning_rate_init_editor = None
        tolerance_editor = None
        include_bias_editor = None
        interaction_only_editor = None
        
        editor_rows = {}
        
        # Add all properties
        for key, field in schema.items():
            if key == "target_column":
                # Use ColumnDropWidget for target column with auto-populated value
                target_drop = ColumnDropWidget("Drop target column here")
                if current_target:
                    target_drop.set_column(current_target)
                
                def handle_target_drop(column_name: str) -> None:
                    if not self._active_node or self._active_node.node_id != node.node_id:
                        return
                    node.properties["target_column"] = column_name if column_name else ""
                    self.properties_changed.emit(node.node_id, dict(node.properties))
                
                target_drop.column_dropped.connect(handle_target_drop)
                target_drop.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                self._add_form_row(form_layout, f"{field.label}:", target_drop)
                self._editors[key] = target_drop
                continue
            
            editor = self._add_property_editor(node, key, field, form_layout)
            if editor:
                # Store editors for conditional visibility
                if key == "degree":
                    degree_editor = editor
                elif key == "solver":
                    solver_editor = editor
                elif key == "loss":
                    loss_editor = editor
                elif key == "regularization":
                    regularization_editor = editor
                elif key == "alpha":
                    alpha_editor = editor
                elif key == "l1_ratio":
                    l1_ratio_editor = editor
                elif key == "max_iter":
                    max_iter_editor = editor
                elif key == "learning_rate":
                    learning_rate_editor = editor
                elif key == "learning_rate_init":
                    learning_rate_init_editor = editor
                elif key == "tolerance":
                    tolerance_editor = editor
                elif key == "include_bias":
                    include_bias_editor = editor
                elif key == "interaction_only":
                    interaction_only_editor = editor
                
                # Store row index for visibility control
                for i in range(form_layout.rowCount()):
                    item = form_layout.itemAt(i, QFormLayout.FieldRole)
                    if item and item.widget() == editor:
                        editor_rows[key] = i
                        break
        
        # Function to update visibility based on solver and degree
        def update_visibility() -> None:
            if not solver_editor or not degree_editor:
                return
            
            solver = solver_editor.currentText() if isinstance(solver_editor, QComboBox) else ""
            try:
                if isinstance(degree_editor, QSpinBox):
                    degree_val = degree_editor.value()
                elif isinstance(degree_editor, QLineEdit):
                    degree_val = int(degree_editor.text())
                else:
                    degree_val = int(node.properties.get("degree", "1") or "1")
            except (ValueError, TypeError):
                degree_val = 1
            
            is_sgd = solver == "sgd"
            is_polynomial = degree_val > 1
            
            # Loss function: only visible for SGD
            if loss_editor:
                loss_editor.setVisible(is_sgd)
                if "loss" in editor_rows:
                    row_idx = editor_rows["loss"]
                    label_item = form_layout.itemAt(row_idx, QFormLayout.LabelRole)
                    if label_item and label_item.widget():
                        label_item.widget().setVisible(is_sgd)
            
            # Learning rate options: only visible for SGD
            if learning_rate_editor:
                learning_rate_editor.setVisible(is_sgd)
                if "learning_rate" in editor_rows:
                    row_idx = editor_rows["learning_rate"]
                    label_item = form_layout.itemAt(row_idx, QFormLayout.LabelRole)
                    if label_item and label_item.widget():
                        label_item.widget().setVisible(is_sgd)
            
            if learning_rate_init_editor:
                learning_rate_init_editor.setVisible(is_sgd)
                if "learning_rate_init" in editor_rows:
                    row_idx = editor_rows["learning_rate_init"]
                    label_item = form_layout.itemAt(row_idx, QFormLayout.LabelRole)
                    if label_item and label_item.widget():
                        label_item.widget().setVisible(is_sgd)
            
            # Regularization: visible for SGD or when using normal solver with regularization
            if regularization_editor:
                reg_visible = is_sgd or solver == "normal"
                regularization_editor.setVisible(reg_visible)
                if "regularization" in editor_rows:
                    row_idx = editor_rows["regularization"]
                    label_item = form_layout.itemAt(row_idx, QFormLayout.LabelRole)
                    if label_item and label_item.widget():
                        label_item.widget().setVisible(reg_visible)
            
            # Alpha: visible when regularization is enabled
            reg_value = ""
            if regularization_editor and isinstance(regularization_editor, QComboBox):
                reg_value = regularization_editor.currentText()
            
            alpha_visible = is_sgd or (solver == "normal" and reg_value not in ("none", ""))
            if alpha_editor:
                alpha_editor.setVisible(alpha_visible)
                if "alpha" in editor_rows:
                    row_idx = editor_rows["alpha"]
                    label_item = form_layout.itemAt(row_idx, QFormLayout.LabelRole)
                    if label_item and label_item.widget():
                        label_item.widget().setVisible(alpha_visible)
            
            # L1 ratio: visible for elasticnet regularization
            l1_visible = (is_sgd or solver == "normal") and reg_value == "elasticnet"
            if l1_ratio_editor:
                l1_ratio_editor.setVisible(l1_visible)
                if "l1_ratio" in editor_rows:
                    row_idx = editor_rows["l1_ratio"]
                    label_item = form_layout.itemAt(row_idx, QFormLayout.LabelRole)
                    if label_item and label_item.widget():
                        label_item.widget().setVisible(l1_visible)
            
            # Max iterations: visible for SGD or regularized normal solver
            max_iter_visible = is_sgd or (solver == "normal" and reg_value not in ("none", ""))
            if max_iter_editor:
                max_iter_editor.setVisible(max_iter_visible)
                if "max_iter" in editor_rows:
                    row_idx = editor_rows["max_iter"]
                    label_item = form_layout.itemAt(row_idx, QFormLayout.LabelRole)
                    if label_item and label_item.widget():
                        label_item.widget().setVisible(max_iter_visible)
            
            # Tolerance: visible for SGD or regularized normal solver
            tol_visible = is_sgd or (solver == "normal" and reg_value not in ("none", ""))
            if tolerance_editor:
                tolerance_editor.setVisible(tol_visible)
                if "tolerance" in editor_rows:
                    row_idx = editor_rows["tolerance"]
                    label_item = form_layout.itemAt(row_idx, QFormLayout.LabelRole)
                    if label_item and label_item.widget():
                        label_item.widget().setVisible(tol_visible)
            
            # Polynomial-specific options: only visible when degree > 1
            if include_bias_editor:
                include_bias_editor.setVisible(is_polynomial)
                if "include_bias" in editor_rows:
                    row_idx = editor_rows["include_bias"]
                    label_item = form_layout.itemAt(row_idx, QFormLayout.LabelRole)
                    if label_item and label_item.widget():
                        label_item.widget().setVisible(is_polynomial)
            
            if interaction_only_editor:
                interaction_only_editor.setVisible(is_polynomial)
                if "interaction_only" in editor_rows:
                    row_idx = editor_rows["interaction_only"]
                    label_item = form_layout.itemAt(row_idx, QFormLayout.LabelRole)
                    if label_item and label_item.widget():
                        label_item.widget().setVisible(is_polynomial)
            
                # Note: Display name update is handled by get_display_name() method in NodeInstance
        
        # Connect signals to update visibility
        if solver_editor and isinstance(solver_editor, QComboBox):
            solver_editor.currentTextChanged.connect(update_visibility)
        
        if degree_editor and isinstance(degree_editor, (QLineEdit, QSpinBox)):
            if isinstance(degree_editor, QLineEdit):
                degree_editor.editingFinished.connect(update_visibility)
            else:
                degree_editor.valueChanged.connect(update_visibility)
        
        if regularization_editor and isinstance(regularization_editor, QComboBox):
            regularization_editor.currentTextChanged.connect(update_visibility)
        
        # Set initial visibility
        update_visibility()
        
        # Connect degree change to also trigger node update in main window
        def handle_degree_change() -> None:
            update_visibility()
            # Emit properties changed to update node display name
            if self._active_node and self._active_node.node_id == node.node_id:
                self.properties_changed.emit(node.node_id, dict(node.properties))
        
        if degree_editor:
            if isinstance(degree_editor, QLineEdit):
                degree_editor.editingFinished.connect(handle_degree_change)
            elif isinstance(degree_editor, QSpinBox):
                degree_editor.valueChanged.connect(handle_degree_change)
    
    def _build_multi_column_node_ui(self, node: NodeInstance, schema: Dict[str, PropertyField]) -> None:
        """Build UI for nodes that accept multiple columns via drag-and-drop."""
        form_layout = self._get_form_layout("Configuration")
        node_type = node.definition.type_name
        
        if node_type == "select_columns":
            # Multi-column drop widget for selecting columns
            columns_drop = MultiColumnDropWidget("Drop columns here to select", allow_multiple=True)
            current_value = node.properties.get("columns", "[]")
            try:
                columns_json = json.loads(current_value) if isinstance(current_value, str) else current_value
                if isinstance(columns_json, list):
                    columns_drop.set_columns([str(c) for c in columns_json])
            except (json.JSONDecodeError, TypeError):
                pass
            
            def handle_columns_change(columns: list[str]) -> None:
                if not self._active_node or self._active_node.node_id != node.node_id:
                    return
                # Store as JSON array
                node.properties["columns"] = json.dumps(columns)
                self.properties_changed.emit(node.node_id, dict(node.properties))
            
            columns_drop.columns_changed.connect(handle_columns_change)
            columns_drop.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            self._add_form_row(form_layout, "Columns to Select:", columns_drop)
            self._editors["columns"] = columns_drop
        
        elif node_type == "drop_columns":
            # Multi-column drop widget for dropping columns
            columns_drop = MultiColumnDropWidget("Drop columns here to remove", allow_multiple=True)
            current_value = node.properties.get("columns", "[]")
            try:
                columns_json = json.loads(current_value) if isinstance(current_value, str) else current_value
                if isinstance(columns_json, list):
                    columns_drop.set_columns([str(c) for c in columns_json])
            except (json.JSONDecodeError, TypeError):
                pass
            
            def handle_columns_change(columns: list[str]) -> None:
                if not self._active_node or self._active_node.node_id != node.node_id:
                    return
                # Store as JSON array
                node.properties["columns"] = json.dumps(columns)
                # Set user override flag to prevent auto-config from overwriting
                node.properties["columns_user_override"] = "true"
                if "columns_auto_applied" in node.properties:
                    del node.properties["columns_auto_applied"]
                self.properties_changed.emit(node.node_id, dict(node.properties))
            
            columns_drop.columns_changed.connect(handle_columns_change)
            columns_drop.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            self._add_form_row(form_layout, "Columns to Drop:", columns_drop)
            self._editors["columns"] = columns_drop
        
        elif node_type == "group_by":
            # Group by columns only - multi-column drop (same pattern as drop_columns / select_columns)
            group_by_drop = MultiColumnDropWidget("Drop columns here to group by", allow_multiple=True)
            current_value = node.properties.get("group_by_columns", "[]")
            try:
                columns_json = json.loads(current_value) if isinstance(current_value, str) else current_value
                if isinstance(columns_json, list):
                    group_by_drop.set_columns([str(c) for c in columns_json])
            except (json.JSONDecodeError, TypeError):
                pass

            def handle_group_by_change(columns: list[str]) -> None:
                if not self._active_node or self._active_node.node_id != node.node_id:
                    return
                node.properties["group_by_columns"] = json.dumps(columns)
                self.properties_changed.emit(node.node_id, dict(node.properties))

            group_by_drop.columns_changed.connect(handle_group_by_change)
            group_by_drop.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            self._add_form_row(form_layout, "Group By Columns:", group_by_drop)
            self._editors["group_by_columns"] = group_by_drop

        elif node_type == "aggregate":
            # Aggregation method only (no column selector - applies to all numeric columns of input)
            if "method" in schema:
                field = schema["method"]
                current_method = node.properties.get("method", field.default)
                editor = QComboBox()
                editor.addItems(field.options or [])
                if current_method not in (field.options or []):
                    editor.addItem(current_method)
                editor.setCurrentText(current_method)
                editor.currentTextChanged.connect(lambda value, key="method": self._handle_choice_change(key, value))
                editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                self._add_form_row(form_layout, "Aggregation Method:", editor)
                self._editors["method"] = editor
    
    def _build_dl_activation_config_ui(self, node: NodeInstance, schema: Dict[str, PropertyField]) -> None:
        """Build UI for DL Activation Config node with unified target column selector."""
        form_layout = self._get_form_layout("Target Configuration")
        
        # Target Type dropdown
        if "target_type" in schema:
            field = schema["target_type"]
            current_type = node.properties.get("target_type", field.default)
            type_editor = QComboBox()
            type_editor.addItems(field.options or [])
            if current_type not in (field.options or []):
                type_editor.addItem(current_type)
            type_editor.setCurrentText(current_type)
            type_editor.currentTextChanged.connect(lambda value: self._handle_choice_change("target_type", value))
            type_editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            self._add_form_row(form_layout, "Target Type:", type_editor)
            self._editors["target_type"] = type_editor
        
        # Multi-column drop widget for target feature(s) - like drop_columns
        target_drop = MultiColumnDropWidget("Drop target column(s) here", allow_multiple=True)
        current_value = node.properties.get("target_columns", "[]")
        try:
            columns_json = json.loads(current_value) if isinstance(current_value, str) else current_value
            if isinstance(columns_json, list):
                target_drop.set_columns([str(c) for c in columns_json])
        except (json.JSONDecodeError, TypeError):
            pass
        
        def handle_target_change(columns: list[str]) -> None:
            if not self._active_node or self._active_node.node_id != node.node_id:
                return
            # Store as JSON array
            node.properties["target_columns"] = json.dumps(columns)
            self.properties_changed.emit(node.node_id, dict(node.properties))
        
        target_drop.columns_changed.connect(handle_target_change)
        target_drop.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._add_form_row(form_layout, "Target Columns:", target_drop)
        self._editors["target_columns"] = target_drop
        
        # Add info label for target selection
        info_label = QLabel("Tip: For binary/multi-class classification, select ONE target column.\nFor multi-label or multi-output regression, select multiple columns.")
        info_label.setWordWrap(True)
        info_label.setStyleSheet("color: #888888; font-size: 10px; padding: 5px;")
        form_layout.addRow("", info_label)
        
        # Activation settings section
        activation_layout = self._get_form_layout("Activation Settings")
        
        # Global activation dropdown
        if "activation" in schema:
            field = schema["activation"]
            current_activation = node.properties.get("activation", field.default)
            act_editor = QComboBox()
            act_editor.addItems(field.options or [])
            if current_activation not in (field.options or []):
                act_editor.addItem(current_activation)
            act_editor.setCurrentText(current_activation)
            act_editor.currentTextChanged.connect(lambda value: self._handle_choice_change("activation", value))
            act_editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            self._add_form_row(activation_layout, "Hidden Layer Activation:", act_editor)
            self._editors["activation"] = act_editor
        
        # Per-layer overrides (JSON) - optional advanced config
        if "per_layer_overrides" in schema:
            field = schema["per_layer_overrides"]
            current_overrides = node.properties.get("per_layer_overrides", field.default)
            override_editor = ResponsiveLineEdit(current_overrides)
            override_editor.setPlaceholderText('[{"layer": 0, "activation": "tanh"}]')
            override_editor.editingFinished.connect(lambda: self._handle_text_change("per_layer_overrides", override_editor))
            override_editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            self._add_form_row(activation_layout, "Per-Layer Overrides:", override_editor)
            self._editors["per_layer_overrides"] = override_editor
    
    def _build_statistics_node_ui(self, node: NodeInstance, schema: Dict[str, PropertyField]) -> None:
        """Build UI for statistics node with column selection."""
        form_layout = self._get_form_layout("Column Selection")
        
        # Multi-column drop widget for selecting numeric columns for statistics
        columns_drop = MultiColumnDropWidget("Drop numeric columns here for statistics", allow_multiple=True)
        current_value = node.properties.get("selected_columns", "[]")
        try:
            columns_json = json.loads(current_value) if isinstance(current_value, str) else current_value
            if isinstance(columns_json, list):
                columns_drop.set_columns([str(c) for c in columns_json])
        except (json.JSONDecodeError, TypeError):
            pass
        
        def handle_columns_change(columns: list[str]) -> None:
            if not self._active_node or self._active_node.node_id != node.node_id:
                return
            # Store as JSON array
            node.properties["selected_columns"] = json.dumps(columns)
            self.properties_changed.emit(node.node_id, dict(node.properties))
        
        columns_drop.columns_changed.connect(handle_columns_change)
        columns_drop.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._add_form_row(form_layout, "Numeric Columns:", columns_drop)
        self._editors["selected_columns"] = columns_drop
        
        # Add info label
        info_label = QLabel("Note: Only numeric columns will be used for statistics. If no columns are selected, all numeric columns will be analyzed.")
        info_label.setWordWrap(True)
        info_label.setStyleSheet("color: #888888; font-size: 10px; padding: 5px;")
        form_layout.addRow("", info_label)
    
    def _update_filter_condition(self, node: NodeInstance) -> None:
        """Update condition expression from filter components."""
        if not self._active_node or self._active_node.node_id != node.node_id:
            return
        
        column = self._editors.get("filter_column")
        operator = self._editors.get("filter_operator")
        value = self._editors.get("filter_value")
        
        if not (column and operator and value):
            return
        
        # Get column name from ColumnDropWidget
        col_val = column.get_column() if isinstance(column, ColumnDropWidget) else (column.currentData() if isinstance(column, QComboBox) else node.properties.get("filter_column", ""))
        op_val = operator.currentText() if isinstance(operator, QComboBox) else ""
        val_val = value.text() if isinstance(value, QLineEdit) else ""
        
        if not col_val or not op_val:
            return
        
        # Build condition expression
        if op_val == "contains":
            condition = f"{col_val}.str.contains('{val_val}')"
        elif op_val == "isin":
            # Convert comma-separated values to list
            vals = [v.strip() for v in val_val.split(",")]
            vals_str = ", ".join([f"'{v}'" for v in vals])
            condition = f"{col_val} in [{vals_str}]"
        elif op_val == "not_in":
            vals = [v.strip() for v in val_val.split(",")]
            vals_str = ", ".join([f"'{v}'" for v in vals])
            condition = f"{col_val} not in [{vals_str}]"
        else:
            # Try to parse value as number, otherwise treat as string
            try:
                float(val_val)
                condition = f"{col_val} {op_val} {val_val}"
            except ValueError:
                condition = f"{col_val} {op_val} '{val_val}'"
        
        node.properties["filter_column"] = col_val
        node.properties["filter_operator"] = op_val
        node.properties["filter_value"] = val_val
        node.properties["condition"] = condition
        
        # Update advanced condition field if it exists
        if "condition" in self._editors:
            cond_edit = self._editors["condition"]
            if isinstance(cond_edit, QLineEdit):
                cond_edit.setText(condition)
        
        self.properties_changed.emit(node.node_id, dict(node.properties))
    
    def _handle_filter_condition_change(self, node: NodeInstance, condition: str) -> None:
        """Handle manual condition expression change."""
        if not self._active_node or self._active_node.node_id != node.node_id:
            return
        node.properties["condition"] = condition
        self.properties_changed.emit(node.node_id, dict(node.properties))
    
    def _generate_graph_requested(self, node_id: str) -> None:
        """Handle generate graph button click."""
        self.generate_graph_requested.emit(node_id)
    
    def _open_in_external_editor(self, node: NodeInstance) -> None:
        """Open code in external editor (VS Code, Cursor, etc.)."""
        import tempfile
        import os
        import subprocess
        import platform
        
        editor_pref = node.properties.get("editor_preference", "Built-in")
        code = node.properties.get("code", "")
        
        # Create temporary file
        temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False)
        temp_file.write(code)
        temp_file.close()
        
        try:
            system = platform.system()
            editor_commands = {
                "VS Code": ["code"],
                "Cursor": ["cursor"],
                "PyCharm": ["pycharm"],
                "Sublime Text": ["subl"],
            }
            
            if editor_pref in editor_commands and editor_pref != "Built-in":
                cmd = editor_commands[editor_pref] + [temp_file.name]
                if system == "Windows":
                    subprocess.Popen(cmd, shell=True)
                else:
                    subprocess.Popen(cmd)
                # Silently opened — no popup needed
            else:
                # Editor not found — silently fall through to built-in
                pass
        except Exception as e:
            # Could not open external editor — silently log to stderr
            import sys
            print(f"Could not open external editor: {e}", file=sys.stderr)


class SingleModelMetricsWidget(QWidget):
    """Widget to display metrics for a single model."""
    
    def __init__(self) -> None:
        super().__init__()
        self.setStyleSheet("background-color: #1e1e1e;")
        
        # Main scroll area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setStyleSheet("""
            QScrollArea {
                border: none;
                background-color: #1e1e1e;
            }
            QScrollBar:vertical {
                background-color: transparent;
                width: 8px;
                border: none;
            }
            QScrollBar::handle:vertical {
                background-color: rgba(128, 128, 128, 0.4);
                border-radius: 4px;
                min-height: 20px;
                margin: 2px 1px;
            }
            QScrollBar::handle:vertical:hover {
                background-color: rgba(128, 128, 128, 0.7);
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
                background: transparent;
                height: 0px;
            }
        """)
        
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(16)
        
        # Model info header - minimal
        header_container = QWidget()
        header_container.setStyleSheet("background-color: transparent;")
        info_layout = QHBoxLayout(header_container)
        info_layout.setContentsMargins(0, 0, 0, 0)
        info_layout.setSpacing(12)
        
        # Mode indicator with icon
        mode_icon_widget = icon_label("model_training", size=14, color="#888888")
        info_layout.addWidget(mode_icon_widget)
        
        self.mode_label = QLabel("Mode: --")
        self.mode_label.setStyleSheet("""
            color: #cccccc;
            font-size: 12px;
            font-weight: 500;
        """)
        info_layout.addWidget(self.mode_label)
        
        info_layout.addStretch()
        layout.addWidget(header_container)
        
        # Separator
        separator = QFrame()
        separator.setFrameShape(QFrame.HLine)
        separator.setStyleSheet("color: #3e3e42; max-height: 1px;")
        layout.addWidget(separator)

        # Classification metrics section
        self.classification_widget = QWidget()
        class_layout = QVBoxLayout(self.classification_widget)
        class_layout.setContentsMargins(0, 0, 0, 0)
        class_layout.setSpacing(16)
        
        # Accuracy metric - minimal display
        accuracy_container = QWidget()
        accuracy_container.setStyleSheet("""
            QWidget {
                background-color: #252526;
                border: 1px solid #3e3e42;
                border-radius: 4px;
            }
        """)
        accuracy_layout = QHBoxLayout(accuracy_container)
        accuracy_layout.setContentsMargins(16, 12, 16, 12)
        accuracy_layout.setSpacing(12)
        
        accuracy_icon_widget = icon_label("accuracy", size=16, color="#888888")
        accuracy_layout.addWidget(accuracy_icon_widget)
        
        accuracy_title = QLabel("Accuracy")
        accuracy_title.setStyleSheet("""
            color: #cccccc;
            font-size: 12px;
            font-weight: 500;
        """)
        accuracy_layout.addWidget(accuracy_title)
        
        accuracy_layout.addStretch()
        
        self.accuracy_label = QLabel("--")
        self.accuracy_label.setStyleSheet("""
            color: #e0e0e0;
                font-size: 13px;
            font-weight: 600;
        """)
        accuracy_layout.addWidget(self.accuracy_label)
        
        class_layout.addWidget(accuracy_container)

        # Classification Report section
        report_container = QWidget()
        report_container.setStyleSheet("""
            QWidget {
                background-color: #252526;
                border: 1px solid #3e3e42;
                border-radius: 4px;
            }
        """)
        report_layout = QVBoxLayout(report_container)
        report_layout.setContentsMargins(16, 12, 16, 16)
        report_layout.setSpacing(10)
        
        report_header = QWidget()
        report_header.setStyleSheet("background-color: transparent;")
        report_header_layout = QHBoxLayout(report_header)
        report_header_layout.setContentsMargins(0, 0, 0, 0)
        report_header_layout.setSpacing(8)
        
        report_icon_widget = icon_label("assessment", size=14, color="#888888")
        report_header_layout.addWidget(report_icon_widget)
        
        report_title = QLabel("Classification Report")
        report_title.setStyleSheet("""
            color: #cccccc;
            font-size: 12px;
            font-weight: 500;
        """)
        report_header_layout.addWidget(report_title)
        report_header_layout.addStretch()
        report_layout.addWidget(report_header)
        
        self.report_table = QTableWidget()
        self.report_table.setColumnCount(4)
        self.report_table.setHorizontalHeaderLabels(["Label", "Precision", "Recall", "F1-score"])
        self.report_table.horizontalHeader().setStretchLastSection(True)
        self.report_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.report_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.report_table.setAlternatingRowColors(True)
        self.report_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.report_table.setStyleSheet("""
            QTableWidget {
                border: none;
                background-color: #1e1e1e;
                gridline-color: #2d2d30;
            }
            QTableWidget::item {
                padding: 8px;
                color: #e0e0e0;
                border: none;
                font-size: 12px;
            }
            QTableWidget::item:alternate {
                background-color: #252526;
            }
            QHeaderView::section {
                background-color: #2d2d30;
                color: #cccccc;
                padding: 8px;
                border: none;
                border-bottom: 1px solid #3e3e42;
                font-weight: 500;
                font-size: 11px;
            }
        """)
        self.report_table.setMinimumHeight(150)
        report_layout.addWidget(self.report_table)
        class_layout.addWidget(report_container)
        
        # Confusion Matrix section
        confusion_container = QWidget()
        confusion_container.setStyleSheet("""
            QWidget {
                background-color: #252526;
                border: 1px solid #3e3e42;
                border-radius: 4px;
            }
        """)
        confusion_layout = QVBoxLayout(confusion_container)
        confusion_layout.setContentsMargins(16, 12, 16, 16)
        confusion_layout.setSpacing(10)
        
        confusion_header = QWidget()
        confusion_header.setStyleSheet("background-color: transparent;")
        confusion_header_layout = QHBoxLayout(confusion_header)
        confusion_header_layout.setContentsMargins(0, 0, 0, 0)
        confusion_header_layout.setSpacing(8)
        
        confusion_icon_widget = icon_label("confusion_matrix", size=14, color="#888888")
        confusion_header_layout.addWidget(confusion_icon_widget)
        
        confusion_title = QLabel("Confusion Matrix")
        confusion_title.setStyleSheet("""
            color: #cccccc;
            font-size: 12px;
            font-weight: 500;
        """)
        confusion_header_layout.addWidget(confusion_title)
        confusion_header_layout.addStretch()
        confusion_layout.addWidget(confusion_header)
        
        self.confusion_table = QTableWidget()
        self.confusion_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.confusion_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.confusion_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.confusion_table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.confusion_table.setStyleSheet("""
            QTableWidget {
                border: none;
                background-color: #1e1e1e;
                gridline-color: #3e3e42;
            }
            QTableWidget::item {
                padding: 10px;
                color: #e0e0e0;
                font-size: 12px;
                font-weight: 500;
                text-align: center;
            }
            QHeaderView::section {
                background-color: #2d2d30;
                color: #cccccc;
                padding: 8px;
                border: none;
                border-bottom: 1px solid #3e3e42;
                border-right: 1px solid #3e3e42;
                font-weight: 500;
                font-size: 11px;
                min-width: 50px;
            }
        """)
        self.confusion_table.setMinimumSize(350, 250)
        confusion_layout.addWidget(self.confusion_table)
        class_layout.addWidget(confusion_container)
        
        layout.addWidget(self.classification_widget)

        # Regression metrics section
        self.regression_widget = QWidget()
        reg_layout = QVBoxLayout(self.regression_widget)
        reg_layout.setContentsMargins(0, 0, 0, 0)
        reg_layout.setSpacing(12)
        
        # Individual metric cards
        metrics_list = [
            ("MAE", "Mean Absolute Error", "▬"),
            ("MSE", "Mean Squared Error", "▬"),
            ("RMSE", "Root Mean Squared Error", "▬"),
            ("R²", "R-squared Score", "▬"),
        ]
        
        self.regression_labels = {}
        for metric_key, metric_name, icon in metrics_list:
            metric_container = QWidget()
            metric_container.setStyleSheet("""
                QWidget {
                    background-color: #252526;
                border: 1px solid #3e3e42;
                border-radius: 4px;
            }
            """)
            metric_layout = QHBoxLayout(metric_container)
            metric_layout.setContentsMargins(16, 10, 16, 10)
            metric_layout.setSpacing(12)
            
            # Map metric to icon
            icon_map = {
                "MAE": "analytics",
                "MSE": "analytics",
                "RMSE": "analytics",
                "R²": "trending_up"
            }
            icon_key = icon_map.get(metric_key, "analytics")
            metric_icon_widget = icon_label(icon_key, size=14, color="#888888")
            metric_layout.addWidget(metric_icon_widget)
            
            metric_title = QLabel(metric_name)
            metric_title.setStyleSheet("""
                color: #cccccc;
                font-size: 12px;
                font-weight: 500;
            """)
            metric_layout.addWidget(metric_title)
            
            metric_layout.addStretch()
            
            metric_value = QLabel("--")
            metric_value.setStyleSheet("""
                color: #e0e0e0;
                font-size: 12px;
                font-weight: 500;
        """)
            metric_layout.addWidget(metric_value)
            self.regression_labels[metric_key] = metric_value
            
            reg_layout.addWidget(metric_container)
        
        layout.addWidget(self.regression_widget)
        self.regression_widget.hide()
        
        # Clustering metrics section
        self.clustering_widget = QWidget()
        cluster_layout = QVBoxLayout(self.clustering_widget)
        cluster_layout.setContentsMargins(0, 0, 0, 0)
        cluster_layout.setSpacing(12)
        
        # Silhouette score
        silhouette_container = QWidget()
        silhouette_container.setStyleSheet("""
            QWidget {
                background-color: #252526;
                border: 1px solid #3e3e42;
                border-radius: 4px;
            }
        """)
        silhouette_layout = QHBoxLayout(silhouette_container)
        silhouette_layout.setContentsMargins(16, 12, 16, 12)
        silhouette_layout.setSpacing(12)
        
        silhouette_icon_widget = icon_label("analytics", size=16, color="#888888")
        silhouette_layout.addWidget(silhouette_icon_widget)
        
        silhouette_title = QLabel("Silhouette Score")
        silhouette_title.setStyleSheet("""
            color: #cccccc;
            font-size: 12px;
            font-weight: 500;
        """)
        silhouette_layout.addWidget(silhouette_title)
        
        silhouette_layout.addStretch()
        
        self.silhouette_label = QLabel("--")
        self.silhouette_label.setStyleSheet("""
            color: #e0e0e0;
            font-size: 12px;
            font-weight: 500;
        """)
        silhouette_layout.addWidget(self.silhouette_label)
        
        cluster_layout.addWidget(silhouette_container)
        
        layout.addWidget(self.clustering_widget)
        self.clustering_widget.hide()
        
        # Set scroll content
        scroll.setWidget(content)
        
        # Main layout
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(scroll)

    def show_metrics(self, metrics: Dict[str, Any]) -> None:
        self.report_table.setRowCount(0)
        self.confusion_table.setRowCount(0)
        self.confusion_table.setColumnCount(0)
        
        if not metrics:
            self.mode_label.setText("Mode: --")
            self.accuracy_label.setText("--")
            self.classification_widget.show()
            self.regression_widget.hide()
            self.clustering_widget.hide()
            return

        # Check if this is a prediction result (not training metrics)
        is_custom_prediction = metrics.get("is_custom_prediction", False)
        if is_custom_prediction:
            # Display prediction results
            self._show_predictions(metrics)
            return

        problem_type = metrics.get("problem_type", "classification")
        self.mode_label.setText(f"Mode: {problem_type.title()}")
        
        if problem_type == "clustering":
            self.classification_widget.hide()
            self.regression_widget.hide()
            self.clustering_widget.show()
            silhouette = metrics.get("silhouette_score")
            if silhouette is not None:
                self.silhouette_label.setText(f"{silhouette:.4f}")
            else:
                self.silhouette_label.setText("--")
        elif problem_type == "regression":
            self.classification_widget.hide()
            self.regression_widget.show()
            self.clustering_widget.hide()
            self.regression_labels["MAE"].setText(f"{metrics.get('mae', 0):.4f}" if metrics.get('mae') is not None else "--")
            self.regression_labels["MSE"].setText(f"{metrics.get('mse', 0):.4f}" if metrics.get('mse') is not None else "--")
            self.regression_labels["RMSE"].setText(f"{metrics.get('rmse', 0):.4f}" if metrics.get('rmse') is not None else "--")
            self.regression_labels["R²"].setText(f"{metrics.get('r2', 0):.4f}" if metrics.get('r2') is not None else "--")
        else:
            self.classification_widget.show()
            self.regression_widget.hide()
            self.clustering_widget.hide()
            accuracy = metrics.get("accuracy")
            if accuracy is not None:
                self.accuracy_label.setText(f"{accuracy:.3f}")
            else:
                self.accuracy_label.setText("--")

            report_dict: Dict[str, Dict[str, float]] = metrics.get("report", {})
            rows = [
                (label, values)
                for label, values in report_dict.items()
                if isinstance(values, dict) and label.lower() != "accuracy"
            ]
            self.report_table.setRowCount(len(rows))
            for row_idx, (label, values) in enumerate(rows):
                self.report_table.setItem(row_idx, 0, QTableWidgetItem(str(label)))
                self.report_table.setItem(row_idx, 1, QTableWidgetItem(f"{values.get('precision', 0):.3f}"))
                self.report_table.setItem(row_idx, 2, QTableWidgetItem(f"{values.get('recall', 0):.3f}"))
                self.report_table.setItem(row_idx, 3, QTableWidgetItem(f"{values.get('f1-score', 0):.3f}"))

            matrix = metrics.get("confusion_matrix")
            if matrix and isinstance(matrix, list):
                rows = len(matrix)
                cols = len(matrix[0]) if rows else 0
                self.confusion_table.setRowCount(rows)
                self.confusion_table.setColumnCount(cols)
                
                # Set column and row headers
                labels = metrics.get("labels", [])
                if labels and len(labels) >= rows:
                    # Use provided labels
                    header_labels = [str(l) for l in labels[:rows]]
                else:
                    # Generate default labels
                    header_labels = [f"Class {i}" for i in range(rows)]
                
                self.confusion_table.setHorizontalHeaderLabels(header_labels)
                self.confusion_table.setVerticalHeaderLabels(header_labels)
                
                # Populate matrix - minimal color coding
                max_val = max(max(row) for row in matrix) if matrix else 1
                for i in range(rows):
                    for j in range(cols):
                        value = matrix[i][j]
                        item = QTableWidgetItem(str(value))
                        item.setTextAlignment(Qt.AlignCenter)
                        
                        # Subtle color coding: slightly lighter for diagonal
                        if i == j:
                            # Correct predictions - subtle highlight
                            intensity = int(40 + (20 * value / max_val)) if max_val > 0 else 40
                            item.setBackground(QColor(40 + intensity, 40 + intensity, 40 + intensity))
                            item.setForeground(QColor(230, 230, 230))
                        else:
                            # Incorrect predictions - default
                            item.setBackground(QColor(30, 30, 30))
                            item.setForeground(QColor(200, 200, 200))
                        
                        self.confusion_table.setItem(i, j, item)
                
                # Resize columns to fit content but keep minimums
                self.confusion_table.resizeColumnsToContents()
                self.confusion_table.resizeRowsToContents()
                
                # Ensure minimum cell size for visibility
                for i in range(rows):
                    self.confusion_table.setRowHeight(i, max(40, self.confusion_table.rowHeight(i)))
                for j in range(cols):
                    self.confusion_table.setColumnWidth(j, max(60, self.confusion_table.columnWidth(j)))
            else:
                self.confusion_table.setRowCount(0)
                self.confusion_table.setColumnCount(0)
    
    def _show_predictions(self, prediction_data: Dict[str, Any]) -> None:
        """Display prediction results for custom dataset predictions."""
        # Hide all metric widgets
        self.classification_widget.hide()
        self.regression_widget.hide()
        self.clustering_widget.hide()
        
        # Update mode label
        model_name = prediction_data.get("model_name", "Model")
        dataset_name = prediction_data.get("dataset_name", "Custom Dataset")
        self.mode_label.setText(f"Predictions: {model_name} on {dataset_name}")
        
        # Show predictions in a simple table format
        predictions = prediction_data.get("predictions", [])
        if not predictions:
            return
        
        # Create a simple display for predictions
        # For now, we'll show a summary - can be enhanced later
        num_predictions = len(predictions)
        problem_type = prediction_data.get("problem_type", "unknown")
        
        # Show classification widget with prediction summary
        self.classification_widget.show()
        self.accuracy_label.setText(f"{num_predictions} predictions")
        
        # Clear tables
        self.report_table.setRowCount(0)
        self.confusion_table.setRowCount(0)
        self.confusion_table.setColumnCount(0)
        
        # If we have prediction data, show it in the report table
        if predictions:
            # Show first few predictions as examples
            self.report_table.setRowCount(min(10, num_predictions))
            self.report_table.setColumnCount(2)
            self.report_table.setHorizontalHeaderLabels(["Index", "Prediction"])
            
            for idx in range(min(10, num_predictions)):
                self.report_table.setItem(idx, 0, QTableWidgetItem(str(idx + 1)))
                pred_value = predictions[idx]
                self.report_table.setItem(idx, 1, QTableWidgetItem(str(pred_value)))
            
            # Resize columns
            self.report_table.resizeColumnsToContents()


class MetricsPanel(QWidget):
    save_model_requested = Signal()
    device_changed = Signal(str)  # Emits "cpu" or "gpu"

    def __init__(self) -> None:
        super().__init__()
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        
        # Top toolbar with status and controls
        toolbar = QWidget()
        toolbar.setFixedHeight(50)
        toolbar.setStyleSheet("""
            QWidget {
                background-color: #252526;
                border-bottom: 1px solid #3e3e42;
            }
        """)
        toolbar_layout = QHBoxLayout(toolbar)
        toolbar_layout.setContentsMargins(16, 8, 16, 8)
        toolbar_layout.setSpacing(12)
        
        # Status indicator
        status_icon_widget = icon_label("info", size=14, color="#888888")
        toolbar_layout.addWidget(status_icon_widget)
        
        self.status_label = QLabel("Ready")
        self.status_label.setStyleSheet("""
            QLabel {
                color: #cccccc;
                font-size: 11px;
                font-weight: 400;
            }
        """)
        toolbar_layout.addWidget(self.status_label)
        
        # Progress bar (inline)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("%p%")
        self.progress_bar.setFixedHeight(20)
        self.progress_bar.hide()
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 1px solid #3e3e42;
                border-radius: 3px;
                background-color: #1e1e1e;
                text-align: center;
                color: #cccccc;
                font-size: 10px;
                font-weight: 400;
            }
            QProgressBar::chunk {
                background-color: #888888;
                border-radius: 2px;
            }
        """)
        toolbar_layout.addWidget(self.progress_bar)
        
        toolbar_layout.addStretch()
        
        # Device selection
        device_icon_widget = icon_label("computer", size=14, color="#888888")
        toolbar_layout.addWidget(device_icon_widget)
        
        device_label = QLabel("Device:")
        device_label.setStyleSheet("color: #888888; font-size: 11px;")
        toolbar_layout.addWidget(device_label)
        
        self.device_combo = QComboBox()
        self.device_combo.addItem("CPU", "cpu")
        self.device_combo.addItem("GPU", "gpu")
        self.device_combo.currentIndexChanged.connect(self._on_device_changed)
        self.device_combo.setStyleSheet("""
            QComboBox {
                background-color: #2d2d30;
                border: 1px solid #3e3e42;
                border-radius: 3px;
                padding: 3px 6px;
                color: #cccccc;
                font-size: 11px;
                min-width: 70px;
            }
            QComboBox:hover {
                border-color: #4e4e52;
            }
            QComboBox::drop-down {
                border: none;
                width: 18px;
            }
            QComboBox::down-arrow {
                image: none;
                border-left: 3px solid transparent;
                border-right: 3px solid transparent;
                border-top: 4px solid #888888;
                width: 0;
                height: 0;
            }
            QComboBox QAbstractItemView {
                background-color: #252526;
                border: 1px solid #3e3e42;
                selection-background-color: #3e3e42;
                color: #cccccc;
                padding: 4px;
            }
        """)
        toolbar_layout.addWidget(self.device_combo)
        
        # Check GPU availability and update UI
        from ..core.gpu_utils import get_gpu_info
        gpu_info = get_gpu_info()
        if not gpu_info.get("can_use_gpu", False):
            self.device_combo.setItemData(1, "GPU not available", Qt.ToolTipRole)
            self.device_combo.model().item(1).setEnabled(False)
            self.device_combo.setCurrentIndex(0)  # Default to CPU
        
        # Save Model button
        self.save_button = QPushButton()
        self.save_button.setIcon(icon("save", color="#cccccc", size=14))
        self.save_button.setText("Save Model")
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self.save_model_requested.emit)
        self.save_button.setFixedHeight(28)
        self.save_button.setStyleSheet("""
            QPushButton {
                background-color: #2d2d30;
                color: #cccccc;
                border: 1px solid #3e3e42;
                border-radius: 3px;
                padding: 5px 12px;
                font-size: 11px;
                font-weight: 400;
            }
            QPushButton:hover {
                background-color: #3e3e42;
                border-color: #4e4e52;
            }
            QPushButton:pressed {
                background-color: #252526;
            }
            QPushButton:disabled {
                background-color: #252526;
                color: #666666;
                border-color: #2d2d30;
            }
        """)
        toolbar_layout.addWidget(self.save_button)
        
        main_layout.addWidget(toolbar)
        
        # Results section with tabs
        self.tabs = QTabWidget()
        self.tabs.setStyleSheet("""
            QTabWidget::pane {
                border: none;
                background-color: #1e1e1e;
            }
            QTabBar::tab {
                background-color: #2d2d30;
                color: #888888;
                border: none;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
                padding: 10px 20px;
                margin-right: 2px;
                font-size: 13px;
                font-weight: 500;
            }
            QTabBar::tab:selected {
                background-color: #1e1e1e;
                color: #ffffff;
                border-bottom: 2px solid #007acc;
            }
            QTabBar::tab:hover:!selected {
                background-color: #3e3e42;
                color: #cccccc;
            }
        """)
        main_layout.addWidget(self.tabs)
        
        self._metric_widgets: Dict[str, SingleModelMetricsWidget] = {}
        self._current_device = "cpu"

    def _on_device_changed(self, index: int) -> None:
        """Handle device selection change."""
        device = self.device_combo.itemData(index)
        if device:
            self._current_device = device
            self.device_changed.emit(device)
    
    def get_device(self) -> str:
        """Get the currently selected device."""
        return self._current_device

    def show_status(self, text: str, status_type: str = "info") -> None:
        """Update status with optional type (info, success, error, warning)."""
        self.status_label.setText(text)
    
    def set_progress(self, current: int, total: int) -> None:
        """Update progress bar."""
        if total > 0:
            self.progress_bar.show()
            self.progress_bar.setMaximum(total)
            self.progress_bar.setValue(current)
            self.progress_bar.setFormat(f"{current}/{total} nodes (%p%)")
        else:
            self.progress_bar.hide()
            self.progress_bar.setValue(0)

    def reset_progress(self) -> None:
        """Reset and hide progress bar."""
        self.progress_bar.hide()
        self.progress_bar.setValue(0)
    
    def set_save_button_enabled(self, enabled: bool) -> None:
        self.save_button.setEnabled(enabled)

    def show_metrics(self, metrics: Optional[Dict[str, Any]] = None, all_metrics: Optional[Dict[str, Dict[str, Any]]] = None) -> None:
        # Clear existing tabs
        while self.tabs.count() > 0:
            widget = self.tabs.widget(0)
            self.tabs.removeTab(0)
            if widget:
                widget.deleteLater()
        self._metric_widgets.clear()
        
        # Show multiple models if all_metrics is provided
        if all_metrics and len(all_metrics) > 0:
            for node_id, metrics_dict in all_metrics.items():
                # Ensure metrics_dict is actually a dict
                if not isinstance(metrics_dict, dict):
                    continue
                model_name = metrics_dict.get("model_name", f"Model {node_id[:8]}")
                widget = SingleModelMetricsWidget()
                widget.show_metrics(metrics_dict)
                self.tabs.addTab(widget, model_name)
                self._metric_widgets[node_id] = widget
        # Fallback to single metrics for backward compatibility
        elif metrics:
            widget = SingleModelMetricsWidget()
            widget.show_metrics(metrics)
            self.tabs.addTab(widget, "Model Results")
            self._metric_widgets["default"] = widget
        else:
            # No metrics to show - show empty state
            empty_widget = QWidget()
            empty_layout = QVBoxLayout(empty_widget)
            empty_layout.setAlignment(Qt.AlignCenter)
            
            empty_icon_widget = icon_label("analytics", size=48, color="#666666")
            empty_icon_widget.setAlignment(Qt.AlignCenter)
            empty_layout.addWidget(empty_icon_widget)
            
            empty_label = QLabel("No Training Results")
            empty_label.setAlignment(Qt.AlignCenter)
            empty_label.setStyleSheet("""
                color: #888888;
                font-size: 13px;
                font-weight: 500;
                padding: 8px;
            """)
            empty_layout.addWidget(empty_label)
            
            empty_subtitle = QLabel("Train a pipeline to see metrics and results here")
            empty_subtitle.setAlignment(Qt.AlignCenter)
            empty_subtitle.setStyleSheet("color: #666666; font-size: 11px; padding: 4px;")
            empty_layout.addWidget(empty_subtitle)
            
            empty_layout.addStretch()
            self.tabs.addTab(empty_widget, "No Results")


class NodeTreeWidget(QTreeWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setDragEnabled(True)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setIndentation(14)
        self.setAnimated(True)
        self.setStyleSheet("""
            QTreeWidget {
                background-color: #1e1e1e;
                border: none;
                color: #cccccc;
                font-size: 12px;
                outline: none;
                padding-top: 2px;
            }
            QTreeWidget::item {
                padding-left: 6px;
                border: none;
            }
            QTreeWidget::item:selected {
                background-color: #094771;
                color: #ffffff;
                border-radius: 3px;
            }
            QTreeWidget::item:hover:!selected {
                background-color: #2a2d2e;
                border-radius: 3px;
            }
            QTreeWidget::branch {
                background-color: transparent;
            }
            QTreeWidget::branch:has-children:!has-siblings:closed,
            QTreeWidget::branch:closed:has-children:has-siblings {
                border-image: none;
                image: url(:/icons/arrow_right.png);
            }
            QTreeWidget::branch:open:has-children:!has-siblings,
            QTreeWidget::branch:open:has-children:has-siblings {
                border-image: none;
                image: url(:/icons/arrow_down.png);
            }
            QScrollBar:vertical {
                background: #1e1e1e;
                width: 5px;
                margin: 0;
                border-radius: 2px;
            }
            QScrollBar::handle:vertical {
                background: #4a4a4a;
                border-radius: 2px;
                min-height: 24px;
            }
            QScrollBar::handle:vertical:hover {
                background: #666666;
            }
            QScrollBar::add-line:vertical,
            QScrollBar::sub-line:vertical {
                height: 0;
            }
            QScrollBar::add-page:vertical,
            QScrollBar::sub-page:vertical {
                background: none;
            }
        """)

    def startDrag(self, supportedActions) -> None:  # noqa: D401
        item = self.currentItem()
        if not item:
            return
        type_name = item.data(0, Qt.UserRole)
        if not type_name:
            return
        mime = QMimeData()
        mime.setData(NODE_MIME_TYPE, type_name.encode("utf-8"))
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.exec(Qt.CopyAction)


class InteractiveGraphWidget(QWidget):
    """Widget for displaying interactive Plotly graphs or chart widgets."""
    
    def __init__(self) -> None:
        super().__init__()
        self._current_widget = None
        self._current_graph_id = None  # Track which graph is currently displayed
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        if WEB_ENGINE_AVAILABLE:
            self.web_view = QWebEngineView()
            layout.addWidget(self.web_view)
            self.error_label = None
        else:
            self.web_view = None
            self.error_label = QLabel("PySide6.QtWebEngineWidgets not available.\nCannot display interactive graphs.")
            self.error_label.setAlignment(Qt.AlignCenter)
            self.error_label.setStyleSheet("color: #ff4444; font-size: 14px;")
            layout.addWidget(self.error_label)
            
    def display_figure(self, figure_json: str) -> None:
        """Display a Plotly figure JSON (legacy support)."""
        if not self.web_view:
            return

        # Create HTML content with Plotly.js
        # Using a fixed version to ensure compatibility
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
            <style>
                body, html {{ margin: 0; padding: 0; height: 100%; width: 100%; overflow: hidden; background-color: #1e1e1e; }}
                #chart {{ height: 100%; width: 100%; }}
            </style>
        </head>
        <body>
            <div id="chart"></div>
            <script>
                try {{
                    var figure = {figure_json};
                    console.log("Figure data received:", figure);
                    
                    // Force dark theme layout
                    if (!figure.layout) figure.layout = {{}};
                    figure.layout.paper_bgcolor = '#1e1e1e';
                    figure.layout.plot_bgcolor = '#1e1e1e';
                    figure.layout.font = {{ color: '#e0e0e0' }};
                    figure.layout.autosize = true;
                    figure.layout.margin = {{ l: 50, r: 50, t: 50, b: 50 }};
                    
                    Plotly.newPlot('chart', figure.data, figure.layout, {{responsive: true}})
                        .then(function() {{ console.log("Plot rendered successfully"); }})
                        .catch(function(err) {{ console.error("Plot render error:", err); }});
                    
                    window.onresize = function() {{
                        Plotly.Plots.resize(document.getElementById('chart'));
                    }};
                }} catch (e) {{
                    console.error("Script execution error:", e);
                    document.body.innerHTML = '<div style="color:red; padding:20px;">Error rendering graph: ' + e.message + '</div>';
                }}
            </script>
        </body>
        </html>
        """
        print(f"Displaying graph with {len(figure_json)} bytes of JSON data")
        self.web_view.setHtml(html)
    
    def display_widget(self, widget: QWidget) -> None:
        """Display a chart widget."""
        if not widget:
            print("Warning: display_widget called with None widget")
            return
        
        # Check if widget is still valid (not deleted)
        try:
            # Try to access a property to check if widget is still alive
            _ = widget.isVisible()
        except RuntimeError:
            print("Warning: Widget has been deleted, cannot display")
            return
        
        layout = self.layout()
        if not layout:
            print("Warning: Widget has no layout")
            return
        
        # Remove current widget if exists and is different
        if self._current_widget and self._current_widget != widget:
            try:
                # Check if current widget is still valid
                _ = self._current_widget.isVisible()
                layout.removeWidget(self._current_widget)
                self._current_widget.setParent(None)
                # Don't delete - it might be stored in GraphManager
                # Just remove from layout and clear reference
            except RuntimeError:
                # Widget already deleted, just clear reference
                pass
            self._current_widget = None
        
        # Hide web view if visible (but keep it in layout for reuse)
        if self.web_view and self.web_view.isVisible():
            self.web_view.setVisible(False)
            self.web_view.hide()
        
        # Hide error label if visible
        if hasattr(self, 'error_label') and self.error_label and self.error_label.isVisible():
            self.error_label.setVisible(False)
            self.error_label.hide()
        
        # Check if widget is already in this layout
        widget_index = layout.indexOf(widget)
        if widget_index >= 0 and widget.parent() == self:
            # Widget already in layout, just show it and bring to front
            widget.setVisible(True)
            widget.show()
            # Move to end to bring to front
            layout.removeWidget(widget)
            layout.addWidget(widget, 1)
        else:
            # Add new widget
            self._current_widget = widget
            widget.setParent(self)
            widget.setVisible(True)
            layout.addWidget(widget, 1)  # Add with stretch factor
            widget.show()  # Ensure widget is shown
        
        widget.update()  # Force update
        self.update()  # Force parent update
        
        print(f"Widget displayed: {type(widget).__name__}, visible: {widget.isVisible()}, size: {widget.size()}")
    
    def clear(self) -> None:
        """Clear the displayed graph."""
        if self._current_widget:
            layout = self.layout()
            layout.removeWidget(self._current_widget)
            self._current_widget.setParent(None)
            self._current_widget = None
        
        if self.web_view:
            self.web_view.setHtml("")
            self.web_view.setVisible(True)


class GraphListWidget(QListWidget):
    """List widget for displaying available graphs."""
    
    def __init__(self) -> None:
        super().__init__()
        self.setSelectionMode(QAbstractItemView.SingleSelection)
    
    def add_graph_item(self, graph_id: str, title: str, plot_type: str) -> None:
        """Add a graph item to the list."""
        item = QListWidgetItem(f"[{plot_type}] {title}")
        item.setData(Qt.UserRole, graph_id)
        item.setToolTip(f"{plot_type}: {title}")
        self.addItem(item)


class GraphsWorkspace(QWidget):
    """Main workspace for displaying graphs."""
    
    graph_selected = Signal(str)  # Emits graph_id
    
    def __init__(self, graph_manager: Any) -> None:
        super().__init__()
        self.graph_manager = graph_manager
        
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        splitter = QSplitter(Qt.Horizontal)
        layout.addWidget(splitter)
        
        # Left sidebar - graph list
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.addWidget(QLabel("Graphs"))
        self.graph_list = GraphListWidget()
        self.graph_list.itemClicked.connect(self._handle_graph_selected)
        left_layout.addWidget(self.graph_list, 1)
        
        # Control buttons
        controls = QHBoxLayout()
        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self.refresh_graphs)
        controls.addWidget(refresh_btn)
        delete_btn = QPushButton("Delete")
        delete_btn.setIcon(icon("delete", color="#cccccc", size=14))
        delete_btn.clicked.connect(self._delete_selected_graph)
        controls.addWidget(delete_btn)
        left_layout.addLayout(controls)
        
        splitter.addWidget(left_panel)
        
        # Right panel - graph viewer
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        self.graph_viewer = InteractiveGraphWidget()
        right_layout.addWidget(self.graph_viewer, 1)
        
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(1, 3)
        
        self.refresh_graphs()
    
    def _handle_graph_selected(self, item: QListWidgetItem) -> None:
        """Handle graph selection from list."""
        graph_id = item.data(Qt.UserRole)
        if graph_id:
            self.display_graph(graph_id)
            self.graph_selected.emit(graph_id)
    
    def display_graph(self, graph_id: str) -> None:
        """Display a graph by ID (supports both Plotly JSON and chart widgets)."""
        # Check if it's a widget or JSON
        if self.graph_manager.is_widget(graph_id):
            widget = self.graph_manager.get_widget(graph_id)
            if widget:
                print(f"Displaying widget graph {graph_id}")
                self.graph_viewer._current_graph_id = graph_id  # Track current graph
                self.graph_viewer.display_widget(widget)
            else:
                # Widget creation failed — silently log, no popup
                print(f"Warning: Widget for graph {graph_id} is None - widget creation may have failed")
        else:
            figure = self.graph_manager.get_graph(graph_id)
            if figure:
                print(f"Displaying JSON graph {graph_id}")
                self.graph_viewer._current_graph_id = graph_id  # Track current graph
                self.graph_viewer.display_figure(figure)
            else:
                print(f"Warning: No graph found for ID {graph_id}")
    
    def refresh_graphs(self) -> None:
        """Refresh the graph list from GraphManager."""
        self.graph_list.clear()
        graphs = self.graph_manager.list_graphs()
        for graph_meta in graphs:
            self.graph_list.add_graph_item(
                graph_meta.graph_id,
                graph_meta.title,
                graph_meta.plot_type
            )
    
    def _delete_selected_graph(self) -> None:
        """Delete the currently selected graph."""
        item = self.graph_list.currentItem()
        if not item:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.warning(self, "No Selection", "Please select a graph to delete.")
            return
        
        graph_id = item.data(Qt.UserRole)
        if not graph_id:
            return
        
        # Get graph name for confirmation
        graph_name = item.text()
        
        from PySide6.QtWidgets import QMessageBox
        reply = QMessageBox.question(
            self,
            "Delete Graph",
            f"Are you sure you want to delete '{graph_name}'?\n\nThis action cannot be undone.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            self.graph_manager.remove_graph(graph_id)
            self.refresh_graphs()
            # Clear the viewer if the deleted graph was being displayed
            self.graph_viewer.clear()
            QMessageBox.information(self, "Success", "Graph deleted successfully.")

