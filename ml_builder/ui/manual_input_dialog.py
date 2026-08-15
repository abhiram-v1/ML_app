from __future__ import annotations

import csv
import io
from typing import Any, Dict, List, Optional

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QDoubleValidator, QIntValidator
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDialog,
    QFrame,
    QGraphicsDropShadowEffect,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSizeGrip,
    QSizePolicy,
    QSplitter,
    QStyle,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..core.manual_input import normalise_manual_schema
from .styles import Colors


class _DialogTitleBar(QFrame):
    """Clean draggable title bar for a fully themeable frameless dialog."""

    def __init__(self, dialog: QDialog) -> None:
        super().__init__(dialog)
        self._dialog = dialog
        self._drag_offset: Optional[QPoint] = None
        self.setObjectName("dialogTitleBar")
        self.setFixedHeight(44)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 0, 10, 0)
        title = QLabel("Enter Table Data")
        title.setObjectName("dialogTitle")
        layout.addWidget(title)
        layout.addStretch()

        close = QToolButton()
        close.setObjectName("titleClose")
        close.setAccessibleName("Close")
        close.setToolTip("Close")
        close.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_TitleBarCloseButton))
        close.setFixedSize(28, 28)
        close.clicked.connect(dialog.reject)
        layout.addWidget(close)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt override
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self._dialog.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt override
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self._dialog.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt override
        self._drag_offset = None
        super().mouseReleaseEvent(event)


class ManualInputDialog(QDialog):
    """Dark, schema-aware master/detail editor for inference records."""

    _KINDS = ["string", "integer", "numeric", "boolean", "categorical", "datetime"]
    _FORM_COLUMNS = 2

    def __init__(
        self,
        schema: List[Dict[str, Any]],
        rows: List[Dict[str, Any]],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Enter Table Data")
        self.setModal(True)
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setMinimumSize(860, 600)
        self.resize(1080, 700)

        self._schema = normalise_manual_schema(schema)
        self._rows: List[Dict[str, str]] = []
        self._current_row = -1
        self._loading_row = False
        self._field_editors: Dict[str, QWidget] = {}
        self._field_cards: Dict[str, QFrame] = {}

        self._build_shell()
        self._build_schema_tab()
        self._build_rows_tab()
        self._load_schema_table(self._schema)
        self._set_rows(rows)
        self.tabs.setCurrentIndex(1 if self._schema else 0)
        self._apply_theme()
        self._update_summary()

    def _build_shell(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(0)

        self.surface = QFrame()
        self.surface.setObjectName("dialogSurface")
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(28)
        shadow.setOffset(0, 6)
        shadow.setColor(Qt.GlobalColor.black)
        self.surface.setGraphicsEffect(shadow)
        root.addWidget(self.surface)

        surface_layout = QVBoxLayout(self.surface)
        surface_layout.setContentsMargins(0, 0, 0, 0)
        surface_layout.setSpacing(0)
        surface_layout.addWidget(_DialogTitleBar(self))

        body = QFrame()
        body.setObjectName("dialogBody")
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(18, 14, 18, 14)
        body_layout.setSpacing(10)

        intro = QLabel(
            "Enter one or many prediction rows. Select a row on the left, then edit its values "
            "in the searchable form. Columns can come from Extract Metadata or be defined here."
        )
        intro.setObjectName("introText")
        intro.setWordWrap(True)
        body_layout.addWidget(intro)

        self.error_banner = QLabel()
        self.error_banner.setObjectName("errorBanner")
        self.error_banner.setWordWrap(True)
        self.error_banner.setVisible(False)
        body_layout.addWidget(self.error_banner)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        body_layout.addWidget(self.tabs, 1)

        footer = QFrame()
        footer.setObjectName("dialogFooter")
        footer_layout = QHBoxLayout(footer)
        footer_layout.setContentsMargins(0, 10, 0, 0)
        footer_layout.setSpacing(8)
        self.summary = QLabel()
        self.summary.setObjectName("summaryText")
        footer_layout.addWidget(self.summary)
        footer_layout.addStretch()

        cancel = QPushButton("Cancel")
        cancel.setProperty("role", "secondary")
        cancel.clicked.connect(self.reject)
        save = QPushButton("Save Input")
        save.setProperty("role", "primary")
        save.setDefault(True)
        save.clicked.connect(self._accept)
        footer_layout.addWidget(cancel)
        footer_layout.addWidget(save)
        footer_layout.addWidget(QSizeGrip(self.surface), 0, Qt.AlignmentFlag.AlignBottom)
        body_layout.addWidget(footer)
        surface_layout.addWidget(body, 1)

    def _build_schema_tab(self) -> None:
        page = QWidget()
        page.setObjectName("tabPage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(10)

        helper = QLabel(
            "Use this only when the connected model metadata is incomplete. Applying changes keeps values "
            "for columns whose names still match."
        )
        helper.setObjectName("helperText")
        helper.setWordWrap(True)
        layout.addWidget(helper)

        self.schema_search = QLineEdit()
        self.schema_search.setPlaceholderText("Find a column…")
        self.schema_search.setClearButtonEnabled(True)
        self.schema_search.setAccessibleName("Find a column")
        self.schema_search.textChanged.connect(self._filter_schema_rows)
        layout.addWidget(self.schema_search)

        self.schema_table = QTableWidget(0, 3)
        self.schema_table.setHorizontalHeaderLabels(["Column", "Type", "Allowed values"])
        self.schema_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.schema_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.schema_table.setAlternatingRowColors(False)
        self.schema_table.setShowGrid(False)
        self.schema_table.verticalHeader().setVisible(False)
        self.schema_table.verticalHeader().setDefaultSectionSize(36)
        header = self.schema_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.schema_table, 1)

        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.setSpacing(8)
        add = QPushButton("Add Column")
        add.setProperty("role", "secondary")
        add.clicked.connect(self._add_column)
        remove = QPushButton("Remove Column")
        remove.setProperty("role", "secondary")
        remove.clicked.connect(self._remove_column)
        apply_columns = QPushButton("Apply Columns")
        apply_columns.setProperty("role", "primary")
        apply_columns.clicked.connect(self._apply_schema)
        buttons.addWidget(add)
        buttons.addWidget(remove)
        buttons.addStretch()
        buttons.addWidget(apply_columns)
        layout.addLayout(buttons)
        self.tabs.addTab(page, "Columns")

    def _build_rows_tab(self) -> None:
        page = QWidget()
        page.setObjectName("tabPage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(0)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(1)
        layout.addWidget(splitter, 1)

        sidebar = QFrame()
        sidebar.setObjectName("rowSidebar")
        sidebar.setMinimumWidth(220)
        sidebar.setMaximumWidth(290)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(10, 10, 10, 10)
        sidebar_layout.setSpacing(8)

        sidebar_header = QHBoxLayout()
        sidebar_header.setContentsMargins(2, 2, 2, 2)
        rows_title = QLabel("Rows")
        rows_title.setObjectName("sectionTitle")
        self.row_count_label = QLabel("0")
        self.row_count_label.setObjectName("countBadge")
        sidebar_header.addWidget(rows_title)
        sidebar_header.addStretch()
        sidebar_header.addWidget(self.row_count_label)
        sidebar_layout.addLayout(sidebar_header)

        self.row_search = QLineEdit()
        self.row_search.setPlaceholderText("Find a row…")
        self.row_search.setClearButtonEnabled(True)
        self.row_search.setAccessibleName("Find a row")
        self.row_search.textChanged.connect(self._filter_row_list)
        sidebar_layout.addWidget(self.row_search)

        self.row_list = QListWidget()
        self.row_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.row_list.setUniformItemSizes(True)
        self.row_list.setWordWrap(True)
        self.row_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.row_list.currentRowChanged.connect(self._on_row_changed)
        sidebar_layout.addWidget(self.row_list, 1)

        row_actions = QGridLayout()
        row_actions.setContentsMargins(0, 4, 0, 0)
        row_actions.setHorizontalSpacing(6)
        row_actions.setVerticalSpacing(6)
        add = QPushButton("Add")
        add.setProperty("role", "secondary")
        add.clicked.connect(self._add_row)
        duplicate = QPushButton("Duplicate")
        duplicate.setProperty("role", "secondary")
        duplicate.clicked.connect(self._duplicate_row)
        remove = QPushButton("Remove")
        remove.setProperty("role", "secondary")
        remove.clicked.connect(self._remove_row)
        paste = QPushButton("Paste Table")
        paste.setProperty("role", "secondary")
        paste.setToolTip("Append comma- or tab-separated rows; the first line must contain column names")
        paste.clicked.connect(self._paste_rows)
        row_actions.addWidget(add, 0, 0)
        row_actions.addWidget(duplicate, 0, 1)
        row_actions.addWidget(remove, 1, 0)
        row_actions.addWidget(paste, 1, 1)
        sidebar_layout.addLayout(row_actions)
        splitter.addWidget(sidebar)

        editor_panel = QFrame()
        editor_panel.setObjectName("recordEditor")
        editor_layout = QVBoxLayout(editor_panel)
        editor_layout.setContentsMargins(14, 2, 4, 4)
        editor_layout.setSpacing(10)

        editor_header = QHBoxLayout()
        editor_header.setContentsMargins(2, 2, 2, 2)
        self.selected_row_label = QLabel("Select a row")
        self.selected_row_label.setObjectName("sectionTitle")
        self.field_count_label = QLabel()
        self.field_count_label.setObjectName("helperText")
        editor_header.addWidget(self.selected_row_label)
        editor_header.addStretch()
        editor_header.addWidget(self.field_count_label)
        editor_layout.addLayout(editor_header)

        self.column_search = QLineEdit()
        self.column_search.setPlaceholderText("Find a column…")
        self.column_search.setClearButtonEnabled(True)
        self.column_search.setAccessibleName("Find an input column")
        self.column_search.textChanged.connect(self._filter_field_cards)
        editor_layout.addWidget(self.column_search)

        self.field_scroll = QScrollArea()
        self.field_scroll.setWidgetResizable(True)
        self.field_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.field_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.field_container = QWidget()
        self.field_container.setObjectName("fieldContainer")
        self.field_grid = QGridLayout(self.field_container)
        self.field_grid.setContentsMargins(2, 4, 6, 8)
        self.field_grid.setHorizontalSpacing(14)
        self.field_grid.setVerticalSpacing(12)
        self.field_grid.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.field_scroll.setWidget(self.field_container)
        editor_layout.addWidget(self.field_scroll, 1)
        splitter.addWidget(editor_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([240, 780])
        self.tabs.addTab(page, "Rows")

    def _apply_theme(self) -> None:
        self.setStyleSheet(
            f"""
            QDialog {{ background: transparent; }}
            QFrame#dialogSurface {{
                background-color: {Colors.BACKGROUND_PRIMARY};
                border: 1px solid {Colors.BORDER_LIGHT};
                border-radius: 8px;
            }}
            QFrame#dialogTitleBar {{
                background-color: {Colors.BACKGROUND_SECONDARY};
                border: none;
                border-bottom: 1px solid {Colors.BORDER_LIGHT};
                border-top-left-radius: 8px;
                border-top-right-radius: 8px;
            }}
            QLabel#dialogTitle {{
                color: {Colors.TEXT_PRIMARY};
                font-size: 13px;
                font-weight: 600;
                letter-spacing: 0.2px;
            }}
            QToolButton#titleClose {{
                background: transparent;
                border: none;
                border-radius: 4px;
                padding: 4px;
            }}
            QToolButton#titleClose:hover {{
                background-color: {Colors.STATUS_ERROR};
            }}
            QFrame#dialogBody, QWidget#tabPage {{
                background-color: {Colors.BACKGROUND_PRIMARY};
                border: none;
            }}
            QLabel {{
                color: {Colors.TEXT_PRIMARY};
                background: transparent;
            }}
            QLabel#introText {{
                color: {Colors.TEXT_SECONDARY};
                font-size: 12px;
            }}
            QLabel#helperText, QLabel#summaryText {{
                color: {Colors.TEXT_SECONDARY};
                font-size: 11px;
            }}
            QLabel#sectionTitle {{
                color: {Colors.TEXT_PRIMARY};
                font-size: 13px;
                font-weight: 600;
            }}
            QLabel#countBadge {{
                color: {Colors.TEXT_SECONDARY};
                background-color: {Colors.BACKGROUND_TERTIARY};
                border: 1px solid {Colors.BORDER_LIGHT};
                border-radius: 4px;
                padding: 1px 6px;
                font-size: 11px;
                font-weight: 500;
            }}
            QLabel#typeBadge {{
                color: {Colors.TEXT_SECONDARY};
                background-color: {Colors.BACKGROUND_TERTIARY};
                border: 1px solid {Colors.BORDER_LIGHT};
                border-radius: 3px;
                padding: 1px 5px;
                font-size: 10px;
                font-weight: 500;
            }}
            QLabel#errorBanner {{
                color: {Colors.TEXT_PRIMARY};
                background-color: rgba(190, 45, 55, 0.25);
                border: 1px solid {Colors.STATUS_ERROR};
                border-radius: 5px;
                padding: 7px 10px;
                font-size: 12px;
            }}
            QTabWidget::pane {{
                border: none;
                background: transparent;
                top: 0;
            }}
            QTabBar {{
                qproperty-drawBase: 0;
                background: transparent;
                border: none;
                margin-bottom: 2px;
            }}
            QTabBar::tab {{
                background-color: transparent;
                color: {Colors.TEXT_SECONDARY};
                border: 1px solid transparent;
                border-radius: 5px;
                padding: 6px 16px;
                margin-right: 4px;
                font-size: 12px;
                font-weight: 500;
                min-width: 68px;
            }}
            QTabBar::tab:hover {{
                color: {Colors.TEXT_PRIMARY};
                background-color: {Colors.BACKGROUND_TERTIARY};
            }}
            QTabBar::tab:selected {{
                color: {Colors.TEXT_PRIMARY};
                background-color: {Colors.BACKGROUND_TERTIARY};
                border: 1px solid {Colors.BORDER_LIGHT};
                font-weight: 600;
            }}
            QFrame#rowSidebar {{
                background-color: {Colors.BACKGROUND_SECONDARY};
                border: 1px solid {Colors.BORDER_LIGHT};
                border-radius: 6px;
            }}
            QFrame#recordEditor {{
                background: transparent;
                border: none;
            }}
            QFrame#fieldCard {{
                background: transparent;
                border: none;
            }}
            QLineEdit, QComboBox {{
                background-color: {Colors.BACKGROUND_SECONDARY};
                color: {Colors.TEXT_PRIMARY};
                border: 1px solid {Colors.BORDER_LIGHT};
                border-radius: 5px;
                padding: 5px 8px;
                min-height: 20px;
                font-size: 12px;
                selection-background-color: {Colors.ACCENT_PRIMARY};
                selection-color: {Colors.BACKGROUND_PRIMARY};
            }}
            QLineEdit:hover, QComboBox:hover {{
                border-color: {Colors.BORDER_MEDIUM};
            }}
            QLineEdit:focus, QComboBox:focus {{
                border-color: {Colors.ACCENT_PRIMARY};
                background-color: {Colors.BACKGROUND_TERTIARY};
            }}
            QLineEdit::placeholder {{
                color: {Colors.TEXT_DISABLED};
            }}
            QComboBox::drop-down {{
                border: none;
                width: 20px;
            }}
            QComboBox QAbstractItemView {{
                background-color: {Colors.BACKGROUND_SECONDARY};
                color: {Colors.TEXT_PRIMARY};
                border: 1px solid {Colors.BORDER_MEDIUM};
                border-radius: 4px;
                selection-background-color: {Colors.ACCENT_PRIMARY};
                selection-color: {Colors.BACKGROUND_PRIMARY};
                padding: 4px;
            }}
            QListWidget, QTableWidget {{
                background-color: transparent;
                alternate-background-color: transparent;
                color: {Colors.TEXT_PRIMARY};
                border: none;
                border-radius: 4px;
                outline: none;
                gridline-color: {Colors.BORDER_LIGHT};
                selection-background-color: rgba(78, 201, 176, 0.14);
            }}
            QTableWidget {{
                background-color: {Colors.BACKGROUND_SECONDARY};
                border: 1px solid {Colors.BORDER_LIGHT};
                border-radius: 6px;
            }}
            QListWidget::item {{
                padding: 7px 9px;
                margin: 1px 0;
                border-radius: 4px;
                border: 1px solid transparent;
                color: {Colors.TEXT_PRIMARY};
                font-size: 12px;
            }}
            QListWidget::item:hover {{
                background-color: {Colors.BACKGROUND_TERTIARY};
            }}
            QListWidget::item:selected {{
                background-color: rgba(78, 201, 176, 0.14);
                color: {Colors.TEXT_PRIMARY};
                border: 1px solid rgba(78, 201, 176, 0.35);
                font-weight: 500;
            }}
            QHeaderView::section {{
                background-color: {Colors.BACKGROUND_TERTIARY};
                color: {Colors.TEXT_SECONDARY};
                border: none;
                border-bottom: 1px solid {Colors.BORDER_LIGHT};
                padding: 7px 10px;
                font-size: 11px;
                font-weight: 600;
            }}
            QTableWidget QTableCornerButton::section {{
                background-color: {Colors.BACKGROUND_TERTIARY};
                border: none;
            }}
            QPushButton {{
                background-color: {Colors.BACKGROUND_TERTIARY};
                color: {Colors.TEXT_PRIMARY};
                border: 1px solid {Colors.BORDER_LIGHT};
                border-radius: 5px;
                padding: 5px 12px;
                min-height: 20px;
                font-size: 12px;
                font-weight: 500;
            }}
            QPushButton:hover {{
                border-color: {Colors.BORDER_MEDIUM};
                background-color: {Colors.BACKGROUND_SECONDARY};
            }}
            QPushButton[role="primary"] {{
                background-color: {Colors.ACCENT_PRIMARY};
                color: {Colors.BACKGROUND_PRIMARY};
                border: 1px solid {Colors.ACCENT_PRIMARY};
                font-weight: 600;
            }}
            QPushButton[role="primary"]:hover {{
                background-color: {Colors.ACCENT_HOVER};
                border-color: {Colors.ACCENT_HOVER};
            }}
            QPushButton[role="secondary"] {{
                background-color: {Colors.BACKGROUND_TERTIARY};
            }}
            QScrollArea, QWidget#fieldContainer {{
                background: transparent;
                border: none;
            }}
            QSplitter::handle {{
                background-color: {Colors.BORDER_LIGHT};
                width: 1px;
            }}
            QScrollBar:vertical {{
                background: transparent;
                width: 8px;
                margin: 0;
            }}
            QScrollBar::handle:vertical {{
                background: {Colors.BORDER_MEDIUM};
                min-height: 24px;
                border-radius: 4px;
            }}
            QScrollBar::handle:vertical:hover {{
                background: {Colors.TEXT_DISABLED};
            }}
            QScrollBar:horizontal {{
                background: transparent;
                height: 8px;
                margin: 0;
            }}
            QScrollBar::handle:horizontal {{
                background: {Colors.BORDER_MEDIUM};
                min-width: 24px;
                border-radius: 4px;
            }}
            QScrollBar::handle:horizontal:hover {{
                background: {Colors.TEXT_DISABLED};
            }}
            QScrollBar::add-line, QScrollBar::sub-line {{
                width: 0;
                height: 0;
            }}
            """
        )

    def _show_error(self, message: str) -> None:
        self.error_banner.setText(message)
        self.error_banner.setVisible(True)

    def _clear_error(self) -> None:
        self.error_banner.clear()
        self.error_banner.setVisible(False)

    # Column schema ---------------------------------------------------------

    def _load_schema_table(self, schema: List[Dict[str, Any]]) -> None:
        self.schema_table.setRowCount(0)
        for spec in schema:
            row = self.schema_table.rowCount()
            self.schema_table.insertRow(row)
            self.schema_table.setItem(row, 0, QTableWidgetItem(spec["name"]))
            kind = QComboBox()
            kind.addItems(self._KINDS)
            kind.setCurrentText(spec.get("kind", "string"))
            self.schema_table.setCellWidget(row, 1, kind)
            options = ", ".join(str(value) for value in spec.get("options", []))
            self.schema_table.setItem(row, 2, QTableWidgetItem(options))

    def _read_schema_table(self) -> List[Dict[str, Any]]:
        raw: List[Dict[str, Any]] = []
        names = set()
        for row in range(self.schema_table.rowCount()):
            name_item = self.schema_table.item(row, 0)
            name = name_item.text().strip() if name_item else ""
            if not name:
                raise ValueError(f"Column {row + 1} needs a name.")
            if name in names:
                raise ValueError(f"Column name {name!r} is duplicated.")
            names.add(name)
            kind_widget = self.schema_table.cellWidget(row, 1)
            kind = kind_widget.currentText() if isinstance(kind_widget, QComboBox) else "string"
            options_item = self.schema_table.item(row, 2)
            options = [part.strip() for part in options_item.text().split(",") if part.strip()] if options_item else []
            raw.append({"name": name, "kind": kind, "dtype": "object", "options": options})
        return normalise_manual_schema(raw)

    def _add_column(self) -> None:
        self._clear_error()
        row = self.schema_table.rowCount()
        self.schema_table.insertRow(row)
        self.schema_table.setItem(row, 0, QTableWidgetItem(f"column_{row + 1}"))
        kind = QComboBox()
        kind.addItems(self._KINDS)
        self.schema_table.setCellWidget(row, 1, kind)
        self.schema_table.setItem(row, 2, QTableWidgetItem(""))
        self.schema_table.setCurrentCell(row, 0)
        self.schema_table.editItem(self.schema_table.item(row, 0))

    def _remove_column(self) -> None:
        self._clear_error()
        selected = sorted({index.row() for index in self.schema_table.selectedIndexes()}, reverse=True)
        if not selected and self.schema_table.currentRow() >= 0:
            selected = [self.schema_table.currentRow()]
        for row in selected:
            self.schema_table.removeRow(row)

    def _filter_schema_rows(self, text: str) -> None:
        query = text.strip().lower()
        for row in range(self.schema_table.rowCount()):
            item = self.schema_table.item(row, 0)
            self.schema_table.setRowHidden(row, bool(query and query not in (item.text().lower() if item else "")))

    def _apply_schema(self) -> bool:
        self._clear_error()
        self._commit_current_row()
        try:
            schema = self._read_schema_table()
        except ValueError as exc:
            self._show_error(str(exc))
            return False
        if not schema:
            self._show_error("Add at least one input column before editing rows.")
            return False

        existing = list(self._rows)
        self._schema = schema
        projected = [
            {spec["name"]: str(row.get(spec["name"], "") or "") for spec in schema}
            for row in existing
        ]
        self._set_rows(projected)
        self.tabs.setCurrentIndex(1)
        self._update_summary()
        return True

    # Row navigation and form ---------------------------------------------

    def _set_rows(self, rows: List[Dict[str, Any]]) -> None:
        self._rows = [
            {spec["name"]: "" if row.get(spec["name"]) is None else str(row.get(spec["name"], "")) for spec in self._schema}
            for row in rows
        ]
        if self._schema and not self._rows:
            self._rows = [{spec["name"]: "" for spec in self._schema}]
        self._rebuild_field_form()
        self._refresh_row_list(select_index=0 if self._rows else -1)

    def _clear_layout(self, layout: QGridLayout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _rebuild_field_form(self) -> None:
        self._clear_layout(self.field_grid)
        self._field_editors.clear()
        self._field_cards.clear()
        self.field_count_label.setText(f"{len(self._schema)} columns")

        for index, spec in enumerate(self._schema):
            card = QFrame()
            card.setObjectName("fieldCard")
            card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(0, 0, 0, 0)
            card_layout.setSpacing(4)

            label_row = QHBoxLayout()
            label_row.setContentsMargins(0, 0, 0, 0)
            label = QLabel(spec["name"])
            label.setToolTip(spec["name"])
            label.setStyleSheet("font-weight: 500; font-size: 12px;")
            badge = QLabel(spec.get("kind", "string"))
            badge.setObjectName("typeBadge")
            label_row.addWidget(label)
            label_row.addStretch()
            label_row.addWidget(badge)
            card_layout.addLayout(label_row)

            editor = self._make_value_editor(spec)
            editor.setAccessibleName(spec["name"])
            label.setBuddy(editor)
            card_layout.addWidget(editor)
            self._field_editors[spec["name"]] = editor
            self._field_cards[spec["name"]] = card

            grid_row = index // self._FORM_COLUMNS
            grid_column = index % self._FORM_COLUMNS
            self.field_grid.addWidget(card, grid_row, grid_column)

        for column in range(self._FORM_COLUMNS):
            self.field_grid.setColumnStretch(column, 1)
        self._filter_field_cards(self.column_search.text() if hasattr(self, "column_search") else "")

    def _make_value_editor(self, spec: Dict[str, Any]) -> QWidget:
        kind = spec.get("kind", "string")
        options = list(spec.get("options") or [])
        if kind == "boolean":
            options = ["true", "false"]
        if options:
            combo = QComboBox()
            combo.addItem("")
            combo.addItems([str(option) for option in options])
            combo.currentTextChanged.connect(self._on_editor_changed)
            return combo

        editor = QLineEdit()
        editor.setClearButtonEnabled(True)
        if kind == "integer":
            editor.setValidator(QIntValidator(editor))
            editor.setPlaceholderText("Whole number")
        elif kind == "numeric":
            validator = QDoubleValidator(editor)
            validator.setNotation(QDoubleValidator.Notation.ScientificNotation)
            editor.setValidator(validator)
            editor.setPlaceholderText("Number")
        elif kind == "datetime":
            editor.setPlaceholderText("YYYY-MM-DD or ISO timestamp")
        else:
            editor.setPlaceholderText("Value")
        editor.editingFinished.connect(self._on_editor_changed)
        return editor

    def _editor_value(self, editor: QWidget) -> str:
        if isinstance(editor, QComboBox):
            return editor.currentText().strip()
        if isinstance(editor, QLineEdit):
            return editor.text().strip()
        return ""

    def _set_editor_value(self, editor: QWidget, value: Any) -> None:
        text = "" if value is None else str(value)
        if isinstance(editor, QComboBox):
            if text and editor.findText(text) < 0:
                editor.addItem(text)
            editor.setCurrentText(text)
        elif isinstance(editor, QLineEdit):
            editor.setText(text)

    def _load_row(self, index: int) -> None:
        self._loading_row = True
        try:
            record = self._rows[index] if 0 <= index < len(self._rows) else {}
            for spec in self._schema:
                self._set_editor_value(self._field_editors[spec["name"]], record.get(spec["name"], ""))
            self.selected_row_label.setText(f"Row {index + 1}" if index >= 0 else "Select a row")
        finally:
            self._loading_row = False

    def _commit_current_row(self) -> None:
        if self._loading_row or not (0 <= self._current_row < len(self._rows)):
            return
        record = self._rows[self._current_row]
        for spec in self._schema:
            record[spec["name"]] = self._editor_value(self._field_editors[spec["name"]])
        self._update_row_item(self._current_row)
        self._update_summary()

    def _on_editor_changed(self, *_args) -> None:
        if not self._loading_row:
            self._commit_current_row()

    def _on_row_changed(self, index: int) -> None:
        if index == self._current_row:
            return
        self._commit_current_row()
        self._current_row = index
        self._load_row(index)

    def _row_item_text(self, index: int) -> str:
        record = self._rows[index]
        preview = [f"{name}: {value}" for name, value in record.items() if str(value).strip()][:2]
        return f"Row {index + 1}" + (f"\n{' · '.join(preview)}" if preview else "\nEmpty")

    def _update_row_item(self, index: int) -> None:
        item = self.row_list.item(index)
        if item is not None and 0 <= index < len(self._rows):
            item.setText(self._row_item_text(index))

    def _refresh_row_list(self, select_index: Optional[int] = None) -> None:
        previous = self._current_row if select_index is None else select_index
        self._loading_row = True
        self.row_list.blockSignals(True)
        try:
            self.row_list.clear()
            for index in range(len(self._rows)):
                item = QListWidgetItem(self._row_item_text(index))
                self.row_list.addItem(item)
        finally:
            self.row_list.blockSignals(False)
            self._loading_row = False
        self._current_row = -1
        if self._rows:
            previous = max(0, min(previous, len(self._rows) - 1))
            self.row_list.setCurrentRow(previous)
        else:
            self._load_row(-1)
        self.row_count_label.setText(str(len(self._rows)))
        self._filter_row_list(self.row_search.text() if hasattr(self, "row_search") else "")
        self._update_summary()

    def _filter_row_list(self, text: str) -> None:
        query = text.strip().lower()
        for index in range(self.row_list.count()):
            item = self.row_list.item(index)
            item.setHidden(bool(query and query not in item.text().lower()))

    def _filter_field_cards(self, text: str) -> None:
        query = text.strip().lower()
        for spec in self._schema:
            name = spec["name"]
            haystack = f"{name} {spec.get('kind', '')} {spec.get('dtype', '')}".lower()
            self._field_cards[name].setVisible(not query or query in haystack)

    def _add_row(self) -> None:
        self._clear_error()
        if not self._schema and not self._apply_schema():
            return
        self._commit_current_row()
        self._rows.append({spec["name"]: "" for spec in self._schema})
        self._refresh_row_list(select_index=len(self._rows) - 1)

    def _duplicate_row(self) -> None:
        self._clear_error()
        self._commit_current_row()
        if not (0 <= self._current_row < len(self._rows)):
            return
        insert_at = self._current_row + 1
        self._rows.insert(insert_at, dict(self._rows[self._current_row]))
        self._refresh_row_list(select_index=insert_at)

    def _remove_row(self) -> None:
        self._clear_error()
        if not (0 <= self._current_row < len(self._rows)):
            return
        remove_at = self._current_row
        self._rows.pop(remove_at)
        if not self._rows and self._schema:
            self._rows.append({spec["name"]: "" for spec in self._schema})
        self._refresh_row_list(select_index=min(remove_at, len(self._rows) - 1))

    def _paste_rows(self) -> None:
        self._clear_error()
        if not self._schema:
            self._show_error("Define or connect input columns before pasting rows.")
            return
        text = QApplication.clipboard().text().strip()
        if not text:
            self._show_error("The clipboard does not contain a table.")
            return
        try:
            dialect = csv.Sniffer().sniff(text[:4096], delimiters=",\t;")
            parsed = list(csv.reader(io.StringIO(text), dialect))
        except (csv.Error, UnicodeError):
            self._show_error("Could not read the clipboard as comma-, tab-, or semicolon-separated data.")
            return
        if len(parsed) < 2:
            self._show_error("Paste a table with a column-name header and at least one data row.")
            return

        headers = [value.strip() for value in parsed[0]]
        expected = {spec["name"] for spec in self._schema}
        unknown = [name for name in headers if name not in expected]
        if not headers or any(not name for name in headers) or len(set(headers)) != len(headers):
            self._show_error("The pasted header contains blank or duplicate column names.")
            return
        if unknown:
            self._show_error(f"The pasted table contains unknown columns: {unknown}")
            return

        appended: List[Dict[str, str]] = []
        for row_number, values in enumerate(parsed[1:], start=2):
            if not any(value.strip() for value in values):
                continue
            if len(values) != len(headers):
                self._show_error(f"Pasted row {row_number} has {len(values)} values; expected {len(headers)}.")
                return
            record = {spec["name"]: "" for spec in self._schema}
            for name, value in zip(headers, values):
                record[name] = value.strip()
            appended.append(record)
        if not appended:
            self._show_error("The pasted table does not contain any populated rows.")
            return

        self._commit_current_row()
        if len(self._rows) == 1 and not any(self._rows[0].values()):
            self._rows.clear()
        first_new = len(self._rows)
        self._rows.extend(appended)
        self._refresh_row_list(select_index=first_new)

    # Public result --------------------------------------------------------

    def _collect_rows(self, include_empty: bool = False) -> List[Dict[str, Any]]:
        self._commit_current_row()
        rows: List[Dict[str, Any]] = []
        for record in self._rows:
            normalised = {spec["name"]: str(record.get(spec["name"], "") or "").strip() for spec in self._schema}
            if include_empty or any(normalised.values()):
                rows.append(normalised)
        return rows

    def _update_summary(self) -> None:
        if not hasattr(self, "summary"):
            return
        populated = sum(1 for row in self._rows if any(str(value).strip() for value in row.values()))
        columns = len(self._schema)
        self.summary.setText(
            f"{columns} column{'s' if columns != 1 else ''} · "
            f"{populated} populated row{'s' if populated != 1 else ''}"
        )

    def _accept(self) -> None:
        self._clear_error()
        if not self._apply_schema():
            return
        if not self._collect_rows():
            self._show_error("Enter values for at least one inference row.")
            self.tabs.setCurrentIndex(1)
            return
        self.accept()

    def get_schema(self) -> List[Dict[str, Any]]:
        return list(self._schema)

    def get_rows(self) -> List[Dict[str, Any]]:
        return self._collect_rows()
