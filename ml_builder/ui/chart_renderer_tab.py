"""
Chart Renderer tab: displays charts produced by the Chart Renderer node.

- One chart at a time with left/right navigation (buttons, keyboard, dots).
- Pagination dots at top (active = filled/brighter, inactive = dimmed).
- Export current chart as PNG or PDF.
- Empty state when no charts.
- Tab is created only when a Renderer Node is used (handled by main_window).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional, TYPE_CHECKING

from PySide6.QtCore import Qt, Signal, QSize
from PySide6.QtGui import QKeyEvent, QPainter, QColor, QBrush, QDragEnterEvent, QDropEvent, QIcon
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QLabel,
    QStackedWidget,
    QFrame,
    QSizePolicy,
    QMenu,
    QFileDialog,
    QMessageBox,
    QInputDialog,
)

from .constants import CHART_MIME_TYPE
from ..core.chart_store import ChartStore

if TYPE_CHECKING:
    from ..core.graph_manager import GraphManager


# Dot radius and spacing for pagination
DOT_RADIUS = 5
DOT_SPACING = 10
ACTIVE_OPACITY = 1.0
INACTIVE_OPACITY = 0.45


def _get_nav_icon(direction: str) -> QIcon:
    svg_path = Path(__file__).parent / "icons" / f"chevron_{direction}.svg"
    if svg_path.exists():
        return QIcon(str(svg_path))
    try:
        from .material_icons import icon as mat_icon
        return mat_icon(f"chevron_{direction}", color="#e0e0e0", size=16)
    except Exception:
        return QIcon()


class DotButton(QPushButton):
    """A small circular button used as a pagination dot."""

    def __init__(self, index: int, active: bool, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._index = index
        self._active = active
        self.setFixedSize(DOT_RADIUS * 2 + 8, DOT_RADIUS * 2 + 8)
        self.setCursor(Qt.PointingHandCursor)
        self.setFlat(True)
        self.setStyleSheet("background: transparent; border: none;")

    def set_active(self, active: bool) -> None:
        if self._active != active:
            self._active = active
            self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        cx = self.width() // 2
        cy = self.height() // 2
        opacity = ACTIVE_OPACITY if self._active else INACTIVE_OPACITY
        if self._active:
            painter.setBrush(QBrush(QColor(100, 150, 220, int(255 * opacity))))
            painter.setPen(Qt.NoPen)
        else:
            painter.setBrush(QBrush(QColor(180, 180, 180, int(255 * opacity))))
            painter.setPen(Qt.NoPen)
        painter.drawEllipse(cx - DOT_RADIUS, cy - DOT_RADIUS, DOT_RADIUS * 2, DOT_RADIUS * 2)
        painter.end()


class _DropChartFrame(QFrame):
    """Frame that accepts drag-and-drop of saved chart (CHART_MIME_TYPE)."""

    def __init__(self, on_drop: Any, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._on_drop = on_drop
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasFormat(CHART_MIME_TYPE):
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        if not event.mimeData().hasFormat(CHART_MIME_TYPE):
            return
        chart_id = bytes(event.mimeData().data(CHART_MIME_TYPE)).decode("utf-8")
        if chart_id and self._on_drop:
            self._on_drop(chart_id)
        event.acceptProposedAction()


class ChartRendererTab(QWidget):
    """
    Tab widget that shows one chart at a time with navigation and export.

    Public API:
    - set_graph_manager(gm): set the GraphManager (for get_widget in Phase 2).
    - set_chart_store(store): set the ChartStore for Save and drop-from-panel.
    - set_charts(graph_ids: List[str]): set the list of chart graph_ids; updates dots and stack.
    - focus_tab(): call from main_window to switch to this tab and give it focus.
    """

    chart_saved = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._graph_manager: Optional[GraphManager] = None
        self._chart_store: Optional[ChartStore] = None
        self._chart_ids: List[str] = []
        self._current_index = 0
        self._dot_buttons: List[DotButton] = []
        self._stack = QStackedWidget()
        self._empty_label: Optional[QWidget] = None
        self._toolbar: Optional[QWidget] = None
        self._content_container: Optional[QWidget] = None
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # Toolbar: Export, then arrows, then dots
        toolbar = QHBoxLayout()
        toolbar.setSpacing(12)

        self._save_btn = QPushButton("Save")
        self._save_btn.setToolTip("Save current chart to Saved Charts panel")
        self._save_btn.setCursor(Qt.PointingHandCursor)
        self._save_btn.clicked.connect(self._on_save_clicked)
        toolbar.addWidget(self._save_btn)

        self._export_btn = QPushButton("Export")
        self._export_btn.setToolTip("Export current chart as image or PDF")
        self._export_btn.setCursor(Qt.PointingHandCursor)
        self._export_btn.clicked.connect(self._on_export_clicked)
        toolbar.addWidget(self._export_btn)

        toolbar.addStretch()

        self._prev_btn = QPushButton()
        self._prev_btn.setIcon(_get_nav_icon("left"))
        self._prev_btn.setIconSize(QSize(16, 16))
        self._prev_btn.setToolTip("Previous chart (Left Arrow)")
        self._prev_btn.setFixedSize(32, 28)
        self._prev_btn.setCursor(Qt.PointingHandCursor)
        self._prev_btn.clicked.connect(self._go_prev)
        toolbar.addWidget(self._prev_btn)

        self._dots_container = QWidget()
        self._dots_layout = QHBoxLayout(self._dots_container)
        self._dots_layout.setContentsMargins(0, 0, 0, 0)
        self._dots_layout.setSpacing(DOT_SPACING)
        toolbar.addWidget(self._dots_container)

        self._next_btn = QPushButton()
        self._next_btn.setIcon(_get_nav_icon("right"))
        self._next_btn.setIconSize(QSize(16, 16))
        self._next_btn.setToolTip("Next chart (Right Arrow)")
        self._next_btn.setFixedSize(32, 28)
        self._next_btn.setCursor(Qt.PointingHandCursor)
        self._next_btn.clicked.connect(self._go_next)
        toolbar.addWidget(self._next_btn)

        toolbar.addStretch()
        layout.addLayout(toolbar)
        self._toolbar = self._dots_container  # keep ref for layout

        # Content area: stacked widget (one page per chart) or empty state; accepts drop of saved charts
        content = _DropChartFrame(lambda cid: self._on_dropped_saved_chart(cid))
        content.setFrameShape(QFrame.Shape.StyledPanel)
        content.setFrameShadow(QFrame.Shadow.Plain)
        content.setStyleSheet("QFrame { background-color: #252526; border: 1px solid #3e3e42; border-radius: 4px; }")
        content.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)

        self._stack.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        content_layout.addWidget(self._stack)

        from PySide6.QtSvgWidgets import QSvgWidget
        empty = QWidget()
        empty_layout = QVBoxLayout(empty)
        empty_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.setSpacing(12)
        _chart_svg = QSvgWidget()
        _chart_svg.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        _chart_svg_path = Path(__file__).parent / "icons" / "charts.svg"
        _chart_svg.load(str(_chart_svg_path))
        _chart_svg.setFixedSize(120, 120)
        empty_layout.addWidget(_chart_svg, 0, Qt.AlignmentFlag.AlignCenter)
        _hint = QLabel("Drop your charts here")
        _hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        _hint.setStyleSheet("color: #6e6e6e; font-size: 12px;")
        empty_layout.addWidget(_hint, 0, Qt.AlignmentFlag.AlignCenter)
        self._stack.addWidget(empty)
        self._empty_label = empty

        layout.addWidget(content)
        self._content_container = content

        # Accept focus so keyboard navigation works
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        content.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._update_ui()

    def set_graph_manager(self, gm: Optional[GraphManager]) -> None:
        self._graph_manager = gm

    def set_chart_store(self, store: Optional[ChartStore]) -> None:
        self._chart_store = store

    def set_charts(self, graph_ids: List[str]) -> None:
        """Set the list of chart graph_ids (from Render Node execution). Rebuilds stack and dots."""
        self._chart_ids = list(graph_ids) if graph_ids else []
        self._current_index = 0 if self._chart_ids else -1
        self._rebuild_stack_and_dots()
        self._update_ui()

    def _rebuild_stack_and_dots(self) -> None:
        # Remove all pages except the empty state (index 0)
        while self._stack.count() > 1:
            w = self._stack.widget(1)
            self._stack.removeWidget(w)
            if w != self._empty_label:
                w.deleteLater()

        # Clear dots
        for btn in self._dot_buttons:
            btn.deleteLater()
        self._dot_buttons.clear()

        if not self._chart_ids:
            self._stack.setCurrentIndex(0)
            return

        # Add one page per chart (placeholder for Phase 1; Phase 2 will put real widget via get_widget)
        for i, gid in enumerate(self._chart_ids):
            if self._graph_manager:
                w = self._graph_manager.get_widget(gid, parent=self._stack)
            else:
                w = None
            if w is None:
                placeholder = QLabel(f"Chart {i + 1}")
                placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
                placeholder.setStyleSheet("color: #808080; font-size: 14px;")
                w = placeholder
            self._stack.addWidget(w)

        # Dots
        for i in range(len(self._chart_ids)):
            dot = DotButton(i, active=(i == self._current_index), parent=self._dots_container)
            dot.clicked.connect(lambda checked=False, idx=i: self._go_to_index(idx))
            self._dots_layout.addWidget(dot)
            self._dot_buttons.append(dot)

        self._stack.setCurrentIndex(self._current_index + 1)

    def _update_ui(self) -> None:
        has_charts = len(self._chart_ids) > 0
        self._prev_btn.setEnabled(has_charts and self._current_index > 0)
        self._next_btn.setEnabled(has_charts and self._current_index < len(self._chart_ids) - 1)
        for i, dot in enumerate(self._dot_buttons):
            dot.set_active(i == self._current_index)
        if has_charts and 0 <= self._current_index < self._stack.count():
            self._stack.setCurrentIndex(self._current_index + 1)
        else:
            self._stack.setCurrentIndex(0)

    def _go_prev(self) -> None:
        if self._current_index > 0:
            self._current_index -= 1
            self._update_ui()

    def _go_next(self) -> None:
        if self._current_index < len(self._chart_ids) - 1:
            self._current_index += 1
            self._update_ui()

    def _go_to_index(self, index: int) -> None:
        if 0 <= index < len(self._chart_ids):
            self._current_index = index
            self._update_ui()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Left:
            self._go_prev()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Right:
            self._go_next()
            event.accept()
            return
        super().keyPressEvent(event)

    def _on_save_clicked(self) -> None:
        if not self._chart_store:
            QMessageBox.information(self, "Save Chart", "Chart store not available.")
            return
        if not self._chart_ids or self._current_index < 0:
            QMessageBox.information(
                self,
                "Save Chart",
                "No chart to save. Run the pipeline with visualization nodes connected to the Chart Renderer, or drop a saved chart here first.",
            )
            return
        graph_id = self._chart_ids[self._current_index]
        plot_spec = self._graph_manager.get_widget_data(graph_id) if self._graph_manager else None
        if not plot_spec or not isinstance(plot_spec, dict) or "plot_type" not in plot_spec:
            QMessageBox.warning(self, "Save Chart", "Current chart has no data to save.")
            return
        default_name = plot_spec.get("title", "Chart")
        if self._graph_manager:
            meta = self._graph_manager.get_metadata(graph_id)
            if meta:
                default_name = meta.title or default_name
        name, ok = QInputDialog.getText(self, "Save Chart", "Chart name:", text=default_name)
        if not ok or not name.strip():
            return
        try:
            self._chart_store.save_chart(name.strip(), plot_spec)
            self.chart_saved.emit()
            QMessageBox.information(self, "Save Chart", f"Saved as '{name.strip()}'.")
        except Exception as e:
            QMessageBox.critical(self, "Save Chart", f"Failed to save chart: {e}")

    def _on_dropped_saved_chart(self, chart_id: str) -> None:
        if not self._chart_store:
            QMessageBox.information(self, "Charts", "Chart store not available.")
            return
        if not self._graph_manager:
            QMessageBox.information(
                self,
                "Charts",
                "Open a pipeline tab first to view saved charts here.",
            )
            return
        try:
            plot_spec = self._chart_store.get_plot_spec(chart_id)
        except Exception as e:
            QMessageBox.warning(self, "Charts", f"Could not load chart: {e}")
            return
        title = plot_spec.get("title", "Saved")
        plot_type = plot_spec.get("plot_type", "")
        new_id = self._graph_manager.add_widget_data(
            plot_spec,
            node_id="saved",
            title=title,
            plot_type=plot_type,
            auto_open=False,
        )
        self.set_charts(self._chart_ids + [new_id])
        self._current_index = len(self._chart_ids) - 1
        self._update_ui()

    def _on_export_clicked(self) -> None:
        if not self._chart_ids or self._current_index < 0:
            QMessageBox.information(
                self,
                "Export",
                "No chart to export. Run the pipeline with visualization nodes connected to the Chart Renderer.",
            )
            return

        menu = QMenu(self)
        png_action = menu.addAction("PNG")
        pdf_action = menu.addAction("PDF")
        pos = self._export_btn.mapToGlobal(self._export_btn.rect().bottomLeft())
        action = menu.exec(pos)
        if action == png_action:
            self._export_png()
        elif action == pdf_action:
            self._export_pdf()

    def _export_png(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export chart as PNG", "", "PNG images (*.png)"
        )
        if not path:
            return
        # Export current chart widget (stack page)
        idx = self._current_index + 1
        if idx < 0 or idx >= self._stack.count():
            return
        w = self._stack.widget(idx)
        if w:
            pixmap = w.grab()
            if not pixmap.isNull():
                if pixmap.save(path):
                    QMessageBox.information(self, "Export", f"Saved to {path}")
                else:
                    QMessageBox.warning(self, "Export", "Failed to save PNG.")
            else:
                QMessageBox.warning(self, "Export", "Could not capture chart.")

    def _export_pdf(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export chart as PDF", "", "PDF files (*.pdf)"
        )
        if not path:
            return
        idx = self._current_index + 1
        if idx < 0 or idx >= self._stack.count():
            return
        w = self._stack.widget(idx)
        if not w:
            return
        try:
            try:
                from PySide6.QtGui import QPdfWriter, QPageLayout, QPageSize
            except ImportError:
                from PySide6.QtPrintSupport import QPdfWriter
                from PySide6.QtGui import QPageLayout, QPageSize
            from PySide6.QtCore import QMarginsF

            pixmap = w.grab()
            if pixmap.isNull():
                QMessageBox.warning(self, "Export", "Could not capture chart.")
                return
            layout = QPageLayout(QPageSize(QPageSize.PageSizeId.A4), QPageLayout.Portrait, QMarginsF(10, 10, 10, 10))
            writer = QPdfWriter(path)
            writer.setPageLayout(layout)
            if hasattr(writer, "setResolution"):
                writer.setResolution(150)
            painter = QPainter(writer)
            page_w = writer.width()
            page_h = writer.height()
            scaled = pixmap.scaled(
                page_w, page_h,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            x = (page_w - scaled.width()) // 2
            y = (page_h - scaled.height()) // 2
            painter.drawPixmap(x, y, scaled)
            painter.end()
            QMessageBox.information(self, "Export", f"Saved to {path}")
        except Exception as e:
            QMessageBox.warning(self, "Export", f"Failed to save PDF: {e}")

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.setFocus(Qt.FocusReason.OtherFocusReason)
