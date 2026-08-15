from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import numpy as np

from PySide6.QtCore import QPoint, QPointF, Qt, QTimer, QSize, QRect, Signal
from PySide6.QtGui import QAction, QIcon, QPainter, QPen, QColor, QBrush, QLinearGradient, QFont
from pathlib import Path
from PySide6.QtWidgets import QApplication, QDockWidget, QFrame, QInputDialog, QMainWindow, QMessageBox, QMenu, QScrollArea, QSizePolicy, QSplitter, QTabWidget, QTabBar, QVBoxLayout, QWidget, QFileDialog, QStatusBar, QLabel, QPushButton, QDialog, QHBoxLayout, QProgressBar, QListWidget, QListWidgetItem, QTextEdit
from PySide6.QtCore import QThreadPool


class CustomTabBar(QTabBar):
    """Full QPainter tab bar — no reliance on QStyle for tab rendering.

    Design language:
    - Active tab: solid background_primary fill, 2 px accent top-border, accent-tinted glow strip
    - Inactive tab: background_secondary fill, muted text, right separator line
    - Hover: background_hover fill with text_secondary colour
    - Close button: drawn as a thin × glyph, turns red on hover
    - 36 px fixed height, variable width, 12 px horizontal padding
    """

    tabContextMenuRequested = Signal(int, QPoint)

    # geometry constants
    _H = 36              # tab bar height
    _PAD_X = 14          # text left/right padding
    _CLOSE_W = 14        # close button bounding square
    _CLOSE_PAD = 6       # gap between text and close button
    _ACCENT_H = 2        # top accent line thickness
    _RADIUS = 4          # tab corner radius (top corners only)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._closable: set[int] = set()
        self._hover_close: int = -1     # tab index whose × is hovered
        self._hover_tab: int = -1       # tab index whose body is hovered
        self.setMouseTracking(True)
        self.setDrawBase(False)         # suppress Qt's default baseline
        self.setExpanding(False)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._on_context_menu_requested)

        # Colour slots populated by apply_theme()
        self._c_active_bg   = QColor("#1e1e1e")
        self._c_inactive_bg = QColor("#252526")
        self._c_hover_bg    = QColor("#3e3e42")
        self._c_accent      = QColor("#4ec9b0")
        self._c_text_active = QColor("#e0e0e0")
        self._c_text_muted  = QColor("#6e6e6e")
        self._c_text_hover  = QColor("#cccccc")
        self._c_separator   = QColor("#3e3e42")
        self._c_bar_bg      = QColor("#252526")

    # ── public API ────────────────────────────────────────────────────────────

    def apply_theme(self, colors) -> None:
        self._c_active_bg   = QColor(colors.background_primary)
        self._c_inactive_bg = QColor(colors.background_secondary)
        self._c_hover_bg    = QColor(colors.background_hover)
        self._c_accent      = QColor(colors.accent_primary)
        self._c_text_active = QColor(colors.text_primary)
        self._c_text_muted  = QColor(colors.text_disabled)
        self._c_text_hover  = QColor(colors.text_secondary)
        self._c_separator   = QColor(colors.border_light)
        self._c_bar_bg      = QColor(colors.background_secondary)
        self.update()

    def set_tab_closable(self, index: int, closable: bool) -> None:
        changed = (index in self._closable) != closable
        if closable:
            self._closable.add(index)
        else:
            self._closable.discard(index)
        if changed:
            self.updateGeometry()
            self.update()

    # ── size hints ────────────────────────────────────────────────────────────

    def tabSizeHint(self, index: int) -> QSize:
        fm = self.fontMetrics()
        text_w = fm.horizontalAdvance(self.tabText(index))
        w = self._PAD_X * 2 + text_w
        if index in self._closable:
            w += self._CLOSE_PAD + self._CLOSE_W
        return QSize(max(w, 90), self._H)

    def minimumTabSizeHint(self, index: int) -> QSize:
        return self.tabSizeHint(index)

    def sizeHint(self) -> QSize:
        total_w = sum(self.tabRect(i).width() for i in range(self.count()))
        return QSize(total_w, self._H)

    def minimumSizeHint(self) -> QSize:
        return QSize(0, self._H)

    # ── geometry helpers ──────────────────────────────────────────────────────

    def _close_rect(self, index: int) -> QRect:
        tr = self.tabRect(index)
        x = tr.right() - self._CLOSE_PAD - self._CLOSE_W
        y = tr.top() + (tr.height() - self._CLOSE_W) // 2
        return QRect(x, y, self._CLOSE_W, self._CLOSE_W)

    def _text_rect(self, index: int) -> QRect:
        tr = self.tabRect(index)
        left = tr.left() + self._PAD_X
        right = tr.right() - self._PAD_X
        if index in self._closable:
            right -= self._CLOSE_W + self._CLOSE_PAD
        return QRect(left, tr.top(), right - left, tr.height())

    # ── painting ──────────────────────────────────────────────────────────────

    def paintEvent(self, event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.TextAntialiasing)

        # Bar background
        p.fillRect(self.rect(), self._c_bar_bg)

        current = self.currentIndex()

        # Draw inactive tabs first so the active tab paints on top
        for i in range(self.count()):
            if i != current:
                self._draw_tab(p, i, active=False)
        if current >= 0:
            self._draw_tab(p, current, active=True)

        p.end()

    def _draw_tab(self, p: QPainter, index: int, *, active: bool) -> None:
        tr = self.tabRect(index)
        is_hover = (index == self._hover_tab) and not active

        # ── background fill ──────────────────────────────────────────────────
        if active:
            fill = self._c_active_bg
        elif is_hover:
            fill = self._c_hover_bg
        else:
            fill = self._c_inactive_bg

        # Draw rounded rect — only top corners rounded
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(fill))
        # Clip bottom so corners are only at the top
        p.save()
        clip = QRect(tr.left(), tr.top(), tr.width(), tr.height() + self._RADIUS)
        p.setClipRect(clip)
        p.drawRoundedRect(tr, self._RADIUS, self._RADIUS)
        p.restore()

        # ── active accent & glow ─────────────────────────────────────────────
        if active:
            # Soft glow strip just below the accent line
            glow = QLinearGradient(0, tr.top(), 0, tr.top() + 12)
            glow_c = QColor(self._c_accent)
            glow_c.setAlpha(40)
            glow.setColorAt(0.0, glow_c)
            glow_c2 = QColor(self._c_accent)
            glow_c2.setAlpha(0)
            glow.setColorAt(1.0, glow_c2)
            p.fillRect(QRect(tr.left(), tr.top(), tr.width(), 12), glow)

            # 2 px accent line
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(self._c_accent))
            p.drawRect(tr.left(), tr.top(), tr.width(), self._ACCENT_H)
        else:
            # Subtle right separator between inactive tabs
            sep_pen = QPen(self._c_separator)
            sep_pen.setWidth(1)
            p.setPen(sep_pen)
            p.drawLine(tr.right(), tr.top() + 6, tr.right(), tr.bottom() - 4)

        # ── label ────────────────────────────────────────────────────────────
        if active:
            text_color = self._c_text_active
            font = self.font()
            font.setWeight(QFont.Weight.DemiBold)
        elif is_hover:
            text_color = self._c_text_hover
            font = self.font()
        else:
            text_color = self._c_text_muted
            font = self.font()

        p.setFont(font)
        p.setPen(QPen(text_color))
        txt_r = self._text_rect(index)
        p.drawText(txt_r, Qt.AlignVCenter | Qt.AlignLeft, self.tabText(index))

        # ── close button ─────────────────────────────────────────────────────
        if index in self._closable:
            cr = self._close_rect(index)
            close_hovered = (index == self._hover_close)

            if close_hovered:
                # Red hover circle
                hover_fill = QColor(220, 60, 60, 180)
                p.setBrush(QBrush(hover_fill))
                p.setPen(Qt.NoPen)
                p.drawRoundedRect(cr, 3, 3)

            # X glyph
            x_pen = QPen(QColor("#ff6666") if close_hovered else QColor("#909090"))
            x_pen.setWidth(2)
            x_pen.setCapStyle(Qt.RoundCap)
            p.setPen(x_pen)
            m = 4
            p.drawLine(cr.left() + m, cr.top() + m, cr.right() - m, cr.bottom() - m)
            p.drawLine(cr.right() - m, cr.top() + m, cr.left() + m, cr.bottom() - m)

    # ── mouse events ──────────────────────────────────────────────────────────

    def mouseMoveEvent(self, event) -> None:
        pos = event.pos()
        old_close = self._hover_close
        old_tab   = self._hover_tab
        self._hover_close = -1
        self._hover_tab   = -1

        for i in range(self.count()):
            if i in self._closable and self._close_rect(i).contains(pos):
                self._hover_close = i
                break
            if self.tabRect(i).contains(pos):
                self._hover_tab = i

        if old_close != self._hover_close or old_tab != self._hover_tab:
            self.update()

        self.setCursor(
            Qt.PointingHandCursor if self._hover_close >= 0 else Qt.ArrowCursor
        )
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            pos = event.pos()
            for i in range(self.count()):
                if i in self._closable and self._close_rect(i).contains(pos):
                    parent = self.parent()
                    if isinstance(parent, QTabWidget):
                        parent.tabCloseRequested.emit(i)
                    return
        super().mousePressEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover_close = -1
        self._hover_tab   = -1
        self.update()
        super().leaveEvent(event)

    def _on_context_menu_requested(self, pos: QPoint) -> None:
        idx = self.tabAt(pos)
        if idx >= 0:
            self.tabContextMenuRequested.emit(idx, self.mapToGlobal(pos))


class CustomTabWidget(QTabWidget):
    """QTabWidget using CustomTabBar, with theme-aware pane styling."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._custom_tab_bar = CustomTabBar(self)
        self.setTabBar(self._custom_tab_bar)
        self.setTabsClosable(False)   # we draw our own × buttons
        from .themes import get_default_theme
        self.apply_theme(get_default_theme().colors)

    def apply_theme(self, colors) -> None:
        """Propagate theme colours to both the tab bar and the pane border."""
        self._custom_tab_bar.apply_theme(colors)
        # Only the pane needs a stylesheet — tabs are fully QPainter-rendered
        self.setStyleSheet(f"""
            QTabWidget::pane {{
                border: none;
                border-top: 1px solid {colors.border_light};
                background-color: {colors.background_primary};
            }}
            QTabBar::scroller {{
                width: 22px;
            }}
        """)

    def set_tab_closable(self, index: int, closable: bool) -> None:
        self._custom_tab_bar.set_tab_closable(index, closable)

    def update_closable_tabs(self) -> None:
        self._custom_tab_bar._closable = {
            i for i in self._custom_tab_bar._closable if i < self.count()
        }
        self._custom_tab_bar.update()

from ..core.worker import PipelineWorker
from ..core.nodes import NodeStatus

from ..core.dataset_manager import DatasetManager
from ..core.graph_manager import GraphManager
from ..core.config_manager import ConfigManager, set_global_config_manager
from ..core.resource_sampler import ResourceSampler, set_global_resource_sampler
from ..core.model_store import ModelStore
from ..core.chart_store import ChartStore
from ..core.nodes import NodeDefinition, NodeInstance, build_default_registry
from ..core.pipeline import PipelineExecutor
from .dialogs import select_dataset_file, select_model_file, ArchivedItemsDialog
from .node_editor import NodeGraphScene, NodeGraphView
from PySide6.QtCore import QPointF
from .widgets import (
    DataInspector,
    DatasetPanel,
    NodePalette,
    SavedModelsPanel,
    SavedChartsPanel,
    PROPERTY_SCHEMAS,
)
from .profiler_console import ProfilerConsole


from .settings_panel import SettingsPanel
from .themes import get_theme, get_default_theme
from .gpu_scan_overlay import GPUScanOverlay
from ..core.gpu_scanner import GPUScanWorker
from .resource_monitor_strip import ResourceMonitorStrip


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Mielin")
        # Comfortable default size without overwhelming the editor
        self.resize(1500, 950)
        self.setMinimumSize(1200, 820)
        
        # Enable dock nesting for better space utilization
        self.setDockNestingEnabled(True)

        self.config_manager = ConfigManager()
        set_global_config_manager(self.config_manager)

        self._resource_sampler = ResourceSampler(interval_ms=500, history_size=120, parent=self)
        set_global_resource_sampler(self._resource_sampler)
        self._resource_sampler.start()

        # Load and apply theme
        self._apply_theme()
        self.dataset_manager = DatasetManager(self.config_manager.config_dir)
        # Defer dataset I/O until after the first event-loop cycle so the
        # window appears before pd.read_csv/json/excel blocks the main thread.
        from PySide6.QtCore import QTimer as _QTimer
        _QTimer.singleShot(0, self.dataset_manager.initialize)
        self.registry = build_default_registry()
        

        
        self.model_store = ModelStore(self.config_manager.data_dir / "saved_models")
        self.chart_store = ChartStore(self.config_manager.data_dir / "saved_charts")
        self.graph_manager = GraphManager()
        
        # --- Memory Cache Layer: trades RAM for performance ---
        from ..core.memory_cache import MemoryCacheLayer, set_global_memory_cache
        self._memory_cache = MemoryCacheLayer(budget_mb=2048)
        set_global_memory_cache(self._memory_cache)
        
        self.data_inspector = DataInspector()
        # Wire the on-demand DataFrame provider so the inspector never stores DataFrames
        self.data_inspector.set_dataframe_provider(self._provide_dataframe)
        
        # Track pipeline tabs (they'll be added directly to the main tab widget)
        self._pipeline_tabs: list = []
        self._dl_tabs: list = []
        # Scripting tabs: node_id (or standalone key) → ScriptingTab widget
        self._scripting_tabs: dict = {}
        self._script_tab_counter: int = 0
        self._loading_project: bool = False  # Guard flag to prevent deactivation during load
        # Chart Renderer tab (created only when a Renderer Node is in the graph)
        self._chart_renderer_tab: Optional[QWidget] = None   # legacy ref (most-recently created)
        self._chart_renderer_tab_index: int = -1
        self._chart_renderer_tabs: dict = {}  # {render_node_id: ChartRendererTab}

        # App-level undo (tab add/remove/rename); graph undo is per-tab
        from .undo_manager import AppUndoManager
        self.app_undo_manager = AppUndoManager()
        
        self.dataset_panel = DatasetPanel()
        self.saved_models_panel = SavedModelsPanel(self.model_store)
        self.saved_charts_panel = SavedChartsPanel(self.chart_store)

        # Create settings panel (will be added as a closable tab)
        self.settings_panel = SettingsPanel(self.config_manager, self)
        self.settings_panel.settings_changed.connect(self._on_settings_changed)
        self._settings_tab_index = -1  # Track settings tab index
        
        # Create archives panel (will be added as a closable tab)
        from .archives_panel import ArchivedItemsPanel
        self.archives_panel = ArchivedItemsPanel(self.dataset_manager, self.model_store)
        # Connect restoration signals to refresh main panels
        self.archives_panel.datasets_panel.dataset_restored.connect(lambda _: self._refresh_dataset_views())
        self.archives_panel.models_panel.model_restored.connect(lambda _: self.saved_models_panel.refresh_models())
        
        
        # Create tab widget for main views with custom close buttons
        self.tab_widget = CustomTabWidget()
        self.tab_widget.tabCloseRequested.connect(self._on_tab_close_requested)
        
        # Add initial pipeline tab and Data Inspector
        self._add_pipeline_tab("Pipeline 1")
        self.tab_widget.addTab(self.data_inspector, "Data Inspector")
        
        # Add "+" button to tab bar corner for adding new pipeline tabs
        from PySide6.QtWidgets import QToolButton
        self._add_tab_btn = QToolButton()
        self._add_tab_btn.setText("+")
        self._add_tab_btn.setToolTip("New Pipeline Tab")
        from .themes import get_default_theme as _gdt
        _tc = _gdt().colors
        self._add_tab_btn.setStyleSheet(f"""
            QToolButton {{
                background-color: {_tc.background_secondary};
                border: none;
                border-left: 1px solid {_tc.border_light};
                font-size: 18px;
                font-weight: 400;
                color: {_tc.text_disabled};
                padding: 4px 12px;
                min-height: 34px;
            }}
            QToolButton:hover {{
                background-color: {_tc.background_hover};
                color: {_tc.text_secondary};
            }}
        """)
        self._add_tab_btn.clicked.connect(self._add_new_pipeline_tab)
        self.tab_widget.setCornerWidget(self._add_tab_btn, Qt.Corner.TopRightCorner)
        
        # Connect tab change signal to hide/show panels
        self.tab_widget.currentChanged.connect(self._on_tab_changed)
        
        # Update close button visibility (show on closable tabs only)
        QTimer.singleShot(0, self._update_tab_close_buttons)
        
        # Settings tab will be added when opened (closable)
        
        self.setCentralWidget(self.tab_widget)
        self._selected_node_id: Optional[str] = None
        self._last_model_artifacts: Optional[Dict[str, Any]] = None
        self._current_project_path: Optional[Path] = None

        # self.executor removed (moved to PipelineTab)
        # self.undo_manager removed (moved to PipelineTab)

        # Track if pipeline has been executed (to show green outlines until click)
        self._pipeline_executed = False

        self._create_actions()
        self._create_menus()
        self._create_docks()
        self._create_status_bar()
        self._connect_signals()
        self._apply_theme()
        
        
        # Initialize autosave timer
        self._autosave_timer = QTimer(self)
        self._autosave_timer.timeout.connect(self._on_autosave_timer_timeout) # Directly call handle save which checks project path
        self._update_autosave_timer()

        # Auto-load last project after the window has painted its first frame so
        # startup feels instant even with large workflows.
        QTimer.singleShot(0, self._load_initial_project)
        
        # Defer refresh operations until after window is shown for faster startup
        QTimer.singleShot(0, self._refresh_dataset_views)
        
        # Initialize undo/redo action state
        QTimer.singleShot(0, self._update_undo_redo_actions)
    
    # Console toggle removed (delegated to tabs)

    
    def _show_popup_palette(self, pos: QPointF) -> None:
        """Show popup node palette on middle-click."""
        from .palette_popup import NodePalettePopup
        
        # Use current editor tab's view
        tab = self.current_editor_tab()
        if not tab:
            return

        registry = tab.get_registry() if hasattr(tab, "get_registry") else self.registry
        popup = NodePalettePopup(registry, self)
        
        def handle_node_activation(type_name: str) -> None:
            self._add_node_from_palette(type_name, position=pos)
            popup.close()
        
        popup.node_activated.connect(handle_node_activation)
        
        # Convert scene position to global screen position
        view_pos = tab.node_view.mapFromScene(pos)
        global_pos = tab.node_view.mapToGlobal(view_pos)
        popup.move(global_pos)
        popup.show()
        popup.focus_search()
        
    def _on_node_drop(self, drop_type: str, data: dict, pos: QPointF) -> None:
        """Handle node drop event from NodeGraphView."""
        if drop_type == "dataset":
            self._create_dataset_node(data["dataset_id"], pos)
        elif drop_type == "model":
            self._create_saved_model_node(data["model_id"], pos)
        elif drop_type == "node":
            self._add_node_from_palette(data["type_name"], pos)


    # ------------------------------------------------------------------ UI setup
    def _create_actions(self) -> None:
        self.new_project_action = QAction("New Project", self)
        self.new_project_action.setShortcut("Ctrl+N")
        self.new_project_action.triggered.connect(self._handle_new_project)

        self.import_action = QAction("Import Dataset", self)
        self.import_action.setShortcut("Ctrl+O")
        self.import_action.triggered.connect(self._handle_import)

        self.import_model_action = QAction("Import Model...", self)
        self.import_model_action.setShortcut("Ctrl+Shift+M")
        self.import_model_action.triggered.connect(self._handle_import_model)

        self.train_action = QAction("Train Pipeline", self)
        self.train_action.setShortcut("Ctrl+Enter")
        self.train_action.triggered.connect(self._handle_train)

        self.delete_action = QAction("Delete Selection", self)
        self.delete_action.setShortcut("Del")
        self.delete_action.triggered.connect(self._handle_delete_selection)


        self.save_model_action = QAction("Save Model...", self)
        self.save_model_action.setEnabled(False)
        self.save_model_action.triggered.connect(self._handle_save_model)

        self.open_project_action = QAction("Open Project Folder...", self)
        self.open_project_action.setShortcut("Ctrl+Shift+O")
        self.open_project_action.triggered.connect(self._handle_open_project_folder)

        self.save_project_action = QAction("Save Project", self)
        self.save_project_action.setShortcut("Ctrl+S")
        self.save_project_action.triggered.connect(self._handle_save_project)

        self.save_project_as_action = QAction("Save Project As...", self)
        self.save_project_as_action.setShortcut("Ctrl+Shift+S")
        self.save_project_as_action.triggered.connect(self._handle_save_project_as)

        self.undo_action = QAction("Undo", self)
        self.undo_action.setShortcut("Ctrl+Z")
        self.undo_action.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)
        self.undo_action.triggered.connect(self._handle_undo)

        self.redo_action = QAction("Redo", self)
        self.redo_action.setShortcut("Ctrl+Y")
        self.redo_action.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)
        self.redo_action.triggered.connect(self._handle_redo)
        
        # Add alternative redo shortcut (Ctrl+Shift+Z is common on Mac and some applications)
        self.redo_alt_action = QAction("Redo (Alt)", self)
        self.redo_alt_action.setShortcut("Ctrl+Shift+Z")
        self.redo_alt_action.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)
        self.redo_alt_action.triggered.connect(self._handle_redo)

        self.settings_action = QAction("Settings...", self)
        self.settings_action = QAction("Settings...", self)
        self.settings_action.triggered.connect(self._handle_settings)

        self.archived_datasets_action = QAction("Archived Datasets...", self)
        self.archived_datasets_action.triggered.connect(self._handle_archived_datasets)

        self.archived_models_action = QAction("Archived Models...", self)
        self.archived_models_action.triggered.connect(self._handle_archived_models)

        self.scan_gpu_action = QAction("Scan for GPU", self)
        self.scan_gpu_action.triggered.connect(self._handle_scan_gpu)

        self.select_all_action = QAction("Select All", self)
        self.select_all_action.setShortcut("Ctrl+A")
        self.select_all_action.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)
        self.select_all_action.triggered.connect(self._handle_select_all)

        self.clear_pipeline_action = QAction("Clear Pipeline", self)
        self.clear_pipeline_action.triggered.connect(self._handle_clear_pipeline)

        self.stop_training_action = QAction("Stop Training", self)
        self.stop_training_action.setEnabled(False)
        self.stop_training_action.triggered.connect(self._handle_stop_training)

        self.clear_run_markers_action = QAction("Clear Run Markers", self)
        self.clear_run_markers_action.triggered.connect(self._handle_clear_run_markers)

        self.toggle_left_panel_action = QAction("Toggle Left Panel", self)
        self.toggle_left_panel_action.triggered.connect(self._handle_toggle_left_panel)

        self.reset_layout_action = QAction("Reset Layout", self)
        self.reset_layout_action.triggered.connect(self._reset_layout)

    def _create_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        file_menu.addAction(self.new_project_action)
        file_menu.addAction(self.open_project_action)
        self._recent_projects_menu = file_menu.addMenu("Recent Projects")
        file_menu.addSeparator()
        file_menu.addAction(self.save_project_action)
        file_menu.addAction(self.save_project_as_action)
        file_menu.addSeparator()
        file_menu.addAction(self.import_action)
        file_menu.addAction(self.import_model_action)
        file_menu.addSeparator()

        archive_menu = file_menu.addMenu("Archived Items")
        archive_menu.addAction(self.archived_datasets_action)
        archive_menu.addAction(self.archived_models_action)

        file_menu.addSeparator()
        quit_action = QAction("Exit", self)
        quit_action.triggered.connect(QApplication.instance().quit)
        file_menu.addAction(quit_action)

        edit_menu = self.menuBar().addMenu("&Edit")
        edit_menu.addAction(self.undo_action)
        edit_menu.addAction(self.redo_action)
        # Add the alternative redo action (hidden but active for Ctrl+Shift+Z)
        self.addAction(self.redo_alt_action)
        edit_menu.addSeparator()
        edit_menu.addAction(self.select_all_action)
        edit_menu.addAction(self.delete_action)
        edit_menu.addAction(self.clear_pipeline_action)
        edit_menu.addSeparator()
        edit_menu.addAction(self.scan_gpu_action)

        window_menu = self.menuBar().addMenu("&Window")
        window_menu.addAction("New Pipeline Tab", self._add_new_pipeline_tab)
        window_menu.addSeparator()
        window_menu.addAction(self.toggle_left_panel_action)
        window_menu.addAction(self.reset_layout_action)
        window_menu.addSeparator()
        window_menu.addAction("Open Plots Window", self._open_visualization_window_manual)
        window_menu.addAction("Chart Renderer", self._open_chart_renderer_manual)
        window_menu.addSeparator()
        window_menu.addAction("New Script", lambda: self._open_scripting_tab(node_instance=None))

        pipeline_menu = self.menuBar().addMenu("&Pipeline")
        pipeline_menu.addAction(self.train_action)
        pipeline_menu.addAction(self.stop_training_action)
        pipeline_menu.addAction(self.save_model_action)
        pipeline_menu.addSeparator()
        pipeline_menu.addAction(self.clear_run_markers_action)

        settings_menu = self.menuBar().addMenu("&Settings")
        settings_menu.addAction(self.settings_action)

        # Populate recent projects from config
        self._populate_recent_projects_menu()

    def _create_docks(self) -> None:
        # Single left panel: Datasets, Saved Models, Saved Charts in one scrollable area.
        # Each section is a CollapsibleSection with an _AutoResizeList that grows to show
        # all items. The single outer QScrollArea is the only scrolling mechanism.
        left_content = QWidget()
        left_content.setObjectName("explorerContent")
        # Preferred vertical policy: content reports its natural height so the
        # scroll area can scroll when sections overflow the viewport.
        from PySide6.QtWidgets import QSizePolicy as _SP
        left_content.setSizePolicy(_SP.Policy.Expanding, _SP.Policy.Preferred)
        left_layout = QVBoxLayout(left_content)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)
        left_layout.addWidget(self.dataset_panel)
        left_layout.addWidget(self.saved_models_panel)
        left_layout.addWidget(self.saved_charts_panel)
        # Stretch absorbs leftover space so collapsed sections stay compact
        # instead of spreading out with empty gaps.
        left_layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setObjectName("explorerScroll")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(left_content)
        left_panel_dock = QDockWidget("Explorer", self)
        left_panel_dock.setWidget(scroll)
        left_panel_dock.setMinimumWidth(240)
        left_panel_dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
            | QDockWidget.DockWidgetFeature.DockWidgetClosable
        )
        self._explorer_content = left_content
        self._explorer_scroll = scroll
        self.left_panel_dock = left_panel_dock
        active_theme = get_theme(self.config_manager.get_theme()) or get_default_theme()
        self._apply_explorer_theme(active_theme.colors)
        self.addDockWidget(Qt.LeftDockWidgetArea, left_panel_dock)
        # Keep refs for code that still expects these (e.g. Data Inspector hide/show)
        self.dataset_dock = self.models_dock = self.charts_dock = left_panel_dock

        # Defer saved models and charts refresh until after window is shown for faster startup
        QTimer.singleShot(0, self.saved_models_panel.refresh_models)
        QTimer.singleShot(0, self.saved_charts_panel.refresh_charts)

    def _apply_explorer_theme(self, colors) -> None:
        """Theme the Explorer container, including otherwise-unpainted viewport space."""
        content = getattr(self, "_explorer_content", None)
        scroll = getattr(self, "_explorer_scroll", None)
        dock = getattr(self, "left_panel_dock", None)

        if content is not None:
            content.setStyleSheet(
                f"QWidget#explorerContent {{ background-color: {colors.background_primary}; }}"
            )
        if scroll is not None:
            scroll.setStyleSheet(f"""
                QScrollArea#explorerScroll {{
                    background-color: {colors.background_primary};
                    border: none;
                }}
                QScrollArea#explorerScroll > QWidget > QWidget {{
                    background-color: {colors.background_primary};
                }}
            """)
            # A QScrollArea viewport is a private child QWidget and can retain
            # the platform's light Base colour when the content is shorter.
            scroll.viewport().setStyleSheet(
                f"background-color: {colors.background_primary}; border: none;"
            )
        if dock is None:
            return

        dock.setStyleSheet(f"""
            QDockWidget {{
                background-color: {colors.background_primary};
                color: {colors.text_primary};
                font-size: 11px;
                font-weight: 600;
                letter-spacing: 0.5px;
                text-transform: uppercase;
            }}
            QDockWidget::title {{
                background-color: {colors.background_secondary};
                padding: 6px 10px;
                border-bottom: 1px solid {colors.border_light};
                text-align: left;
            }}
            QDockWidget::close-button,
            QDockWidget::float-button {{
                background: transparent;
                border: none;
                padding: 2px;
            }}
            QDockWidget::close-button:hover,
            QDockWidget::float-button:hover {{
                background-color: {colors.background_hover};
                border-radius: 3px;
            }}
        """)
    
    def _connect_dock_visibility_signals(self) -> None:
        """Connect dock visibility changes to update menu checkboxes."""
        if hasattr(self, 'dataset_dock') and hasattr(self, 'datasets_toggle'):
            self.dataset_dock.visibilityChanged.connect(self.datasets_toggle.setChecked)
        if hasattr(self, 'models_dock') and hasattr(self, 'models_toggle'):
            self.models_dock.visibilityChanged.connect(self.models_toggle.setChecked)
    
    def _create_status_bar(self) -> None:
        """Create status bar."""
        self.status_bar = QStatusBar(self)
        self.setStatusBar(self.status_bar)

        # Default status message
        self.status_bar.showMessage("Ready")

        self._gpu_scan_overlay: Optional[QDialog] = None
    
    def _update_training_status(self, message: str, completed: bool = False) -> None:
        """Deprecated."""
        pass
    
    def _handle_scan_gpu(self) -> None:
        """Show overlay, run GPU scan worker, then update config."""
        if self._gpu_scan_overlay is not None:
            return
        self.scan_gpu_action.setEnabled(False)
        overlay = GPUScanOverlay(self)
        self._gpu_scan_overlay = overlay
        center = self.mapToGlobal(self.rect().center())
        overlay.move(center.x() - overlay.width() // 2, center.y() - overlay.height() // 2)
        overlay.show()
        worker = GPUScanWorker()
        worker.signals.finished.connect(self._on_gpu_scan_finished)
        QThreadPool.globalInstance().start(worker)

    def _on_gpu_scan_finished(self, success: bool, device_name: str) -> None:
        """Close overlay, persist result. Runs on main thread (QueuedConnection)."""
        overlay = self._gpu_scan_overlay
        self._gpu_scan_overlay = None
        if overlay:
            overlay.close()
            overlay.deleteLater()
        self.config_manager.set_gpu_detected(success)
        self.config_manager.set_use_gpu(success)
        self.config_manager.set_gpu_device_name(device_name if success else "")
        self.scan_gpu_action.setEnabled(True)
        if success:
            self.status_bar.showMessage(f"GPU detected: {device_name}", 4000)
        else:
            self.status_bar.showMessage("No GPU detected. Training will use CPU.", 4000)

    def _open_visualization_window_manual(self) -> None:
        """Manually open the visualization window (for testing/debugging)."""
        try:
            # Get current tab's graph manager
            tab = self.pipeline_manager.current_tab()
            graph_manager = tab.graph_manager if tab else self.graph_manager

            from .visualization_window import get_or_create_visualization_window
            graphs = graph_manager.list_graphs()
            if not graphs:
                QMessageBox.information(
                    self,
                    "No Graphs",
                    "No graphs available to display.\n\n"
                    "Please run a pipeline that generates visualizations first."
                )
                return
            
            # Get or create window
            window = get_or_create_visualization_window(graph_manager, self)
            
            # Show the most recent graph
            latest_graph = max(graphs, key=lambda g: g.timestamp)
            window.add_graph(latest_graph.graph_id)
            
            QMessageBox.information(
                self,
                "Visualization Window",
                f"Visualization window opened with {len(graphs)} graph(s)."
            )
        except Exception as e:
            import traceback
            QMessageBox.critical(
                self,
                "Error",
                f"Failed to open visualization window:\n{str(e)}\n\n{traceback.format_exc()}"
            )
    
    
    def _toggle_datasets_dock(self) -> None:
        """Toggle Datasets dock visibility."""
        if self.dataset_dock.isVisible():
            self.dataset_dock.hide()
            self.datasets_toggle.setChecked(False)
        else:
            self.dataset_dock.show()
            self.datasets_toggle.setChecked(True)
    
    def _toggle_models_dock(self) -> None:
        """Toggle Saved Models dock visibility."""
        if self.models_dock.isVisible():
            self.models_dock.hide()
            self.models_toggle.setChecked(False)
        else:
            self.models_dock.show()
            self.models_toggle.setChecked(True)
    
    def _reset_layout(self) -> None:
        """Reset the window layout to default."""
        reply = QMessageBox.question(
            self,
            "Reset Layout",
            "This will reset all dock positions to their default layout. Continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if reply == QMessageBox.StandardButton.Yes:
            # Hide all floating docks
            for dock in self.findChildren(QDockWidget):
                if dock.isFloating():
                    dock.hide()
            
            # Show left docks
            self.dataset_dock.show()
            self.models_dock.show()
            
            # Switch to Pipeline tab
            self.tab_widget.setCurrentIndex(0)
            
            # Update toggle states
            if hasattr(self, 'datasets_toggle'):
                self.datasets_toggle.setChecked(True)
            if hasattr(self, 'models_toggle'):
                self.models_toggle.setChecked(True)


    def _connect_signals(self) -> None:
        self.dataset_panel.dataset_double_clicked.connect(self._create_dataset_node)
        self.dataset_panel.dataset_deleted.connect(self._delete_dataset)
        self.dataset_panel.dataset_archived.connect(self._archive_dataset)
        self.dataset_panel.dataset_intent_changed.connect(self._set_dataset_intent)
        self.data_inspector.dataset_double_clicked.connect(self._create_dataset_node)
        # Node palette is now only in right-click popup, not bottom panel
        # Connections for popup palette are made when it's opened
        
        self.saved_models_panel.model_double_clicked.connect(self._create_saved_model_node)

        bar = self.tab_widget.tabBar()
        if hasattr(bar, "tabContextMenuRequested"):
            bar.tabContextMenuRequested.connect(self._on_tab_context_menu_requested)
        
    # ------------------------------------------------------------------ Pipeline Tab Management
    def _build_pipeline_tab(self) -> 'PipelineTab':
        """Create a PipelineTab without inserting it into tabs.
        
        The tab starts in UNINITIALIZED state. Heavy objects are created
        lazily when the tab becomes active via _on_tab_changed.
        """
        from .pipeline_tab import PipelineTab
        
        tab = PipelineTab(self.registry, self.dataset_manager, self.model_store)
        # DO NOT call tab.initialize() here — it activates on first switch-to
        
        # Connect signals that don't depend on scene/view existing
        tab.save_model_requested.connect(self._update_save_model_action)
        tab.status_message.connect(self._update_training_status)
        tab.training_started.connect(lambda: self.stop_training_action.setEnabled(True))
        tab.training_finished.connect(lambda: self.stop_training_action.setEnabled(False))
        tab.training_finished.connect(self._refresh_dataset_views)
        tab.state_changed.connect(self._update_undo_redo_actions)
        tab.state_changed.connect(self._ensure_chart_renderer_tab_if_needed)
        tab.charts_ready.connect(self._on_charts_ready)
        
        # Use proxy signals — these forward from node_view when active
        tab.view_right_clicked.connect(self._show_popup_palette)
        tab.view_node_drop_requested.connect(self._on_node_drop)
        
        return tab



    def _insert_tab_before_data_inspector(self, widget: QWidget, name: str) -> int:
        """Insert a tab before the Data Inspector tab."""
        data_inspector_index = -1
        for i in range(self.tab_widget.count()):
            if self.tab_widget.widget(i) == self.data_inspector:
                data_inspector_index = i
                break
        
        if data_inspector_index >= 0:
            return self.tab_widget.insertTab(data_inspector_index, widget, name)
        return self.tab_widget.addTab(widget, name)

    def _all_tab_names(self) -> set[str]:
        """Return the set of all current tab labels."""
        names: set[str] = set()
        for i in range(self.tab_widget.count()):
            names.add(self.tab_widget.tabText(i))
        return names

    def _next_unique_tab_name(self, base: str = "Pipeline") -> str:
        """Generate a tab name that does not collide with any existing tab."""
        existing = self._all_tab_names()
        n = 1
        while f"{base} {n}" in existing:
            n += 1
        return f"{base} {n}"

    def _uniquify_tab_name(self, name: str, exclude_index: Optional[int] = None) -> str:
        """Ensure name is unique among tabs. Exclude tab at exclude_index (e.g. when renaming)."""
        existing = self._all_tab_names()
        if exclude_index is not None and 0 <= exclude_index < self.tab_widget.count():
            existing.discard(self.tab_widget.tabText(exclude_index))
        if name not in existing:
            return name
        suffix = 2
        while f"{name} ({suffix})" in existing:
            suffix += 1
        return f"{name} ({suffix})"

    def _add_pipeline_tab(self, name: str = "Pipeline", activate: bool = True) -> 'PipelineTab':
        """Create and add a new pipeline tab to the main tab widget."""
        tab = self._build_pipeline_tab()
        self._pipeline_tabs.append(tab)
        
        index = self._insert_tab_before_data_inspector(tab, name)
        
        if activate:
            tab.activate(self.data_inspector)
            self.tab_widget.setCurrentIndex(index)
        
        # Update close buttons (may need to show if now >1 pipeline)
        QTimer.singleShot(0, self._update_tab_close_buttons)
        
        return tab

    # ------------------------------------------------------------------ Scripting Tab

    def _open_scripting_tab(self, node_instance=None) -> None:
        """
        Open (or focus) a scripting tab.

        node_instance=None  → standalone tab named "Script", "Script (1)", …
        node_instance=<obj> → node-linked tab named with the node's short UUID;
                              if already open, focus the existing tab.
        """
        from .scripting_tab import ScriptingTab

        # --- node-linked: reuse existing tab if already open -------------
        if node_instance is not None:
            node_id = node_instance.node_id
            if node_id in self._scripting_tabs:
                tab = self._scripting_tabs[node_id]
                idx = self.tab_widget.indexOf(tab)
                if idx >= 0:
                    self.tab_widget.setCurrentIndex(idx)
                    return
            # Build short display name: "node_" + first 8 hex chars of UUID
            short = "node_" + node_id.replace("-", "")[:8]
            tab = ScriptingTab(
                node_short_id=short,
                node_instance=node_instance,
                main_window=self,
                parent=self,
            )
            self._scripting_tabs[node_id] = tab
            tab_title = short
        else:
            # --- standalone: generate a unique name ----------------------
            if self._script_tab_counter == 0:
                tab_title = "Script"
            else:
                tab_title = f"Script ({self._script_tab_counter})"
            self._script_tab_counter += 1
            standalone_key = f"__standalone_{self._script_tab_counter}"
            tab = ScriptingTab(
                node_short_id=tab_title,
                node_instance=None,
                main_window=self,
                parent=self,
            )
            self._scripting_tabs[standalone_key] = tab

        # When Run is pressed, refresh the node's ports/editors in its pipeline tab
        tab.run_requested.connect(self._on_script_run_committed)
        # When script submits pipeline blueprints, create the tabs
        tab.pipeline_blueprint_ready.connect(self._on_pipeline_blueprints_ready)

        idx = self._insert_tab_before_data_inspector(tab, tab_title)
        self.tab_widget.setCurrentIndex(idx)
        QTimer.singleShot(0, self._update_tab_close_buttons)

    def focus_node_in_pipeline(self, node_id: str) -> None:
        """
        Switch to the pipeline tab that contains *node_id*, then center and
        select the node so the user can see it immediately after a Run.
        """
        from .pipeline_tab import PipelineTab

        # Find which pipeline tab owns this node
        for i in range(self.tab_widget.count()):
            widget = self.tab_widget.widget(i)
            if not isinstance(widget, PipelineTab):
                continue
            gm = widget.get_graph_model()
            if gm is None:
                continue
            if node_id not in gm.nodes:
                continue

            # Switch to this tab — activates it if dormant
            self.tab_widget.setCurrentIndex(i)

            # Center + select the node after the scene has been activated
            def _center_node(nid=node_id, tab=widget):
                if not hasattr(tab, "node_scene") or tab.node_scene is None:
                    return
                scene = tab.node_scene
                item = scene._node_items.get(nid)
                if item is None:
                    return
                # Clear old selection, select this node
                scene.clearSelection()
                item.setSelected(True)
                # Centre the view on it
                views = scene.views()
                if views:
                    views[0].centerOn(item)

            QTimer.singleShot(100, _center_node)
            return

    def _on_script_run_committed(self, node_id: str) -> None:
        """Called when ScriptingTab.run_requested fires. Refreshes the node item."""
        if not node_id:
            return
        from .pipeline_tab import PipelineTab
        for i in range(self.tab_widget.count()):
            widget = self.tab_widget.widget(i)
            if not isinstance(widget, PipelineTab):
                continue
            if not hasattr(widget, "node_scene") or widget.node_scene is None:
                continue
            item = widget.node_scene._node_items.get(node_id)
            if item is not None:
                item.refresh_ports()
                item.refresh_inline_editors()
                item.update()
                break

    def _on_pipeline_blueprints_ready(self, blueprints: list) -> None:
        """
        Called when a scripting tab emits pipeline_blueprint_ready.
        Materialises each blueprint as a new pipeline tab with pre-placed nodes
        and connections drawn from the blueprint spec.
        """
        import uuid as _uuid
        from ..core.nodes import NodeInstance, Connection
        from ..core.pipeline import GraphModel

        for bp in blueprints:
            tab = self._add_pipeline_tab(bp.name)
            if not hasattr(tab, "node_scene") or tab.node_scene is None:
                continue

            # Build a fresh GraphModel from the blueprint
            gm = GraphModel()

            # --- Add nodes --------------------------------------------------
            id_map = {}  # blueprint short_id -> real NodeInstance
            for spec in bp._nodes:
                definition = self.registry.get(spec.type_name)
                if definition is None:
                    # Case-insensitive fallback
                    for tn, defn in self.registry._definitions.items():
                        if tn.lower() == spec.type_name.lower():
                            definition = defn
                            break
                if definition is None:
                    continue  # unknown type — skip
                instance = NodeInstance(
                    node_id=_uuid.uuid4().hex,
                    definition=definition,
                    properties=dict(spec.properties),
                    position=spec.position,
                )
                gm.add_node(instance)
                id_map[spec.node_id] = instance

            # --- Add connections --------------------------------------------
            for conn_spec in bp._connections:
                src = id_map.get(conn_spec.source_id)
                tgt = id_map.get(conn_spec.target_id)
                if src is None or tgt is None:
                    continue
                gm.add_connection(Connection(
                    source_node=src.node_id,
                    source_port=conn_spec.source_port,
                    target_node=tgt.node_id,
                    target_port=conn_spec.target_port,
                ))

            # Load the graph model into the scene (rebuilds all node items)
            tab.node_scene.set_graph_model(gm)
            tab.undo_manager.clear()
            tab.undo_manager.save_initial_state(gm, self.registry)

    def _build_dl_tab(self) -> QWidget:
        """Create a DL tab without inserting it into the tab widget."""
        from .dl_pipeline_tab import DLPipelineTab

        tab = DLPipelineTab(self.dataset_manager, self.data_inspector, parent=self)
        # Use proxy signals for view-dependent connections
        if hasattr(tab, 'view_right_clicked'):
            tab.view_right_clicked.connect(self._show_popup_palette)
            tab.view_node_drop_requested.connect(self._on_node_drop)
        else:
            # Fallback for DLPipelineTab until it gets proxy signals
            tab.node_view.right_clicked.connect(self._show_popup_palette)
            tab.node_view.node_drop_requested.connect(self._on_node_drop)
        tab.status_message.connect(self._update_training_status)
        tab.training_started.connect(lambda: self.stop_training_action.setEnabled(True))
        tab.training_finished.connect(lambda: self.stop_training_action.setEnabled(False))
        tab.training_finished.connect(self._refresh_dataset_views)
        return tab

    def _add_dl_tab(self, name: str) -> QWidget:
        """Create and add a DL tab."""
        tab = self._build_dl_tab()
        self._dl_tabs.append(tab)
        index = self._insert_tab_before_data_inspector(tab, name)
        self.tab_widget.setCurrentIndex(index)
        QTimer.singleShot(0, self._update_tab_close_buttons)
        return tab

    def _recreate_tab_for_undo(self, name: str, is_dl: bool, graph_dict: dict) -> QWidget:
        """Create and insert an ML or DL tab with the given graph (for undo of tab remove)."""
        from ..core.pipeline import GraphModel
        if is_dl:
            from ..core.dl_registry import build_dl_registry
            tab = self._build_dl_tab()
            self._dl_tabs.append(tab)
            reg = build_dl_registry()
        else:
            tab = self._build_pipeline_tab()
            self._pipeline_tabs.append(tab)
            reg = self.registry
        self._insert_tab_before_data_inspector(tab, name)
        gm = GraphModel.from_dict(graph_dict, reg)
        if hasattr(tab, "set_graph_model"):
            tab.set_graph_model(gm)
        else:
            tab.node_scene.set_graph_model(gm)
        tab.undo_manager.clear()
        tab.undo_manager.save_initial_state(gm, tab.registry)
        QTimer.singleShot(0, self._update_tab_close_buttons)
        return tab

    def _app_push_tab_added(self, tab: QWidget, name: str, is_dl: bool) -> None:
        """Record 'tab added' for app-level undo. Undo = remove tab; Redo = recreate."""
        graph_dict = tab.get_graph_dict() if hasattr(tab, 'get_graph_dict') else tab.node_scene.graph_model.to_dict()

        def undo() -> None:
            idx = self.tab_widget.indexOf(tab)
            if idx < 0:
                return
            if tab in self._pipeline_tabs:
                self._pipeline_tabs.remove(tab)
            if tab in self._dl_tabs:
                self._dl_tabs.remove(tab)
            self.tab_widget.removeTab(idx)
            tab.deleteLater()
            QTimer.singleShot(0, self._update_tab_close_buttons)
            self._update_undo_redo_actions()
            self._update_save_model_action()

        def redo() -> None:
            self._recreate_tab_for_undo(name, is_dl, graph_dict)
            self._update_undo_redo_actions()
            self._update_save_model_action()

        self.app_undo_manager.push(undo, redo)
        self._update_undo_redo_actions()

    def _app_push_tab_removed(self, name: str, is_dl: bool, graph_dict: dict) -> None:
        """Record 'tab removed' for app-level undo. Undo = recreate tab; Redo = remove it."""
        created_ref: list = [None]  # type: ignore[list-item]

        def undo() -> None:
            t = self._recreate_tab_for_undo(name, is_dl, graph_dict)
            created_ref[0] = t
            self.tab_widget.setCurrentIndex(self.tab_widget.indexOf(t))
            QTimer.singleShot(0, self._update_tab_close_buttons)
            self._update_undo_redo_actions()
            self._update_save_model_action()

        def redo() -> None:
            t = created_ref[0]
            if t is None:
                return
            if t in self._pipeline_tabs:
                self._pipeline_tabs.remove(t)
            if t in self._dl_tabs:
                self._dl_tabs.remove(t)
            idx = self.tab_widget.indexOf(t)
            if idx >= 0:
                self.tab_widget.removeTab(idx)
            t.deleteLater()
            created_ref[0] = None
            QTimer.singleShot(0, self._update_tab_close_buttons)
            self._update_undo_redo_actions()
            self._update_save_model_action()

        self.app_undo_manager.push(undo, redo)
        self._update_undo_redo_actions()

    def _app_push_tab_renamed(self, tab: QWidget, old_name: str, new_name: str) -> None:
        """Record 'tab renamed' for app-level undo. Skip if no-op."""
        if old_name == new_name:
            return

        def undo() -> None:
            i = self.tab_widget.indexOf(tab)
            if i >= 0:
                self.tab_widget.setTabText(i, old_name)
            self._update_undo_redo_actions()

        def redo() -> None:
            i = self.tab_widget.indexOf(tab)
            if i >= 0:
                self.tab_widget.setTabText(i, new_name)
            self._update_undo_redo_actions()

        self.app_undo_manager.push(undo, redo)
        self._update_undo_redo_actions()
    
    def _add_new_pipeline_tab(self) -> None:
        """Add a new pipeline tab (called from + button).
        
        Shows an inline selector inside the tab itself. The tab transforms
        into the editor after selection.
        """
        from .dl_mode_selector import PipelineModeSelectorPanel

        tab_name = self._next_unique_tab_name("Pipeline")
        selector = PipelineModeSelectorPanel(self)
        index = self._insert_tab_before_data_inspector(selector, tab_name)
        self.tab_widget.setCurrentIndex(index)

        def handle_mode(mode: str) -> None:
            # Find the current index of this selector in case tabs were moved
            selector_index = self.tab_widget.indexOf(selector)
            if selector_index < 0:
                return

            if mode == "ml":
                pipeline_tab = self._build_pipeline_tab()
                self._pipeline_tabs.append(pipeline_tab)
                self.tab_widget.removeTab(selector_index)
                self.tab_widget.insertTab(selector_index, pipeline_tab, tab_name)
                self.tab_widget.setCurrentIndex(selector_index)
                QTimer.singleShot(0, self._update_tab_close_buttons)
                self._app_push_tab_added(pipeline_tab, tab_name, is_dl=False)
            elif mode == "dl":
                dl_tab = self._build_dl_tab()
                self._dl_tabs.append(dl_tab)
                self.tab_widget.removeTab(selector_index)
                self.tab_widget.insertTab(selector_index, dl_tab, tab_name)
                self.tab_widget.setCurrentIndex(selector_index)
                QTimer.singleShot(0, self._update_tab_close_buttons)
                self._app_push_tab_added(dl_tab, tab_name, is_dl=True)

        selector.mode_selected.connect(handle_mode)
    
    def current_pipeline_tab(self) -> Optional['PipelineTab']:
        """Get the currently active pipeline tab, if any."""
        current = self.tab_widget.currentWidget()
        if current in self._pipeline_tabs:
            return current
        return self._pipeline_tabs[0] if self._pipeline_tabs else None

    def current_editor_tab(self) -> Optional[QWidget]:
        """Get the currently active editor tab (ML or DL)."""
        current = self.tab_widget.currentWidget()
        if current in self._pipeline_tabs or current in self._dl_tabs:
            return current
        # Fallback to first available editor tab
        if self._pipeline_tabs:
            return self._pipeline_tabs[0]
        if self._dl_tabs:
            return self._dl_tabs[0]
        return None
    
    def all_pipeline_tabs(self) -> list:
        """Return all pipeline tabs."""
        return self._pipeline_tabs.copy()


    # ------------------------------------------------------------------ Handlers
    def _handle_import(self) -> None:
        path = select_dataset_file(self)
        if not path:
            return
        try:
            ref = self.dataset_manager.load_dataset(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Import failed", str(exc))
            return
        self.dataset_manager.analyze_problem_type(ref.dataset_id)
        self._refresh_dataset_views(ref.dataset_id)
        self._create_dataset_node(ref.dataset_id)

    def _set_dataset_intent(self, dataset_id: str, intent_label: Optional[str]) -> None:
        if self.dataset_manager.set_dataset_intent(dataset_id, intent_label):
            self._refresh_dataset_views(dataset_id)

    def _handle_import_model(self) -> None:
        """Handle importing an external model file."""
        from ..core.model_importer import ModelImporter, UnsupportedFormatError
        
        path = select_model_file(self)
        if not path:
            return
        
        try:
            importer = ModelImporter()
            model_info = importer.import_model(path)
        except UnsupportedFormatError as exc:
            QMessageBox.critical(
                self,
                "Unsupported Format",
                str(exc)
            )
            return
        except ImportError as exc:
            QMessageBox.critical(
                self,
                "Missing Dependency",
                f"Failed to import model:\n\n{exc}\n\n"
                "Please install the required package and try again."
            )
            return
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Import Failed",
                f"Failed to import model:\n\n{exc}"
            )
            return
        
        # Ask user for model name
        default_name = path.stem
        name, ok = QInputDialog.getText(
            self,
            "Model Name",
            "Enter a name for the imported model:",
            text=default_name
        )
        if not ok or not name:
            return
        
        # Ask if user wants to save to model store
        save_to_store = QMessageBox.question(
            self,
            "Save Model",
            "Do you want to save this model to your project's model store?\n\n"
            "If you select 'Yes', the model will be copied to the project directory "
            "and can be used in future sessions.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes
        ) == QMessageBox.Yes
        
        try:
            # Import into model store
            meta = self.model_store.import_external_model(
                name=name,
                estimator=model_info.estimator,
                framework=model_info.metadata.framework,
                problem_type=model_info.metadata.problem_type,
                original_path=model_info.original_path,
                feature_names=model_info.metadata.feature_names,
                n_features=model_info.metadata.n_features,
                save_to_store=save_to_store,
            )
            
            # Refresh models panel
            self.saved_models_panel.refresh_models()
            
            # Create a saved_model_ref node in the editor
            self._create_saved_model_node(meta.model_id)
            
            # Show success message
            details = []
            details.append(f"Type: {model_info.metadata.model_type}")
            details.append(f"Framework: {model_info.metadata.framework}")
            details.append(f"Problem Type: {model_info.metadata.problem_type}")
            if model_info.metadata.n_features:
                details.append(f"Features: {model_info.metadata.n_features}")
            
            QMessageBox.information(
                self,
                "Model Imported",
                f"Successfully imported model '{name}'.\n\n" + "\n".join(details)
            )
            
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Save Failed",
                f"Failed to save imported model:\n\n{exc}"
            )

    def _create_dataset_node(self, dataset_id: str, position: Optional[QPointF] = None) -> None:
        tab = self.current_editor_tab()
        if not tab:
            return
        registry = tab.get_registry() if hasattr(tab, "get_registry") else self.registry
        definition = registry.get("dataset")
        if not definition:
            return
        dataset = self.dataset_manager.get_dataset(dataset_id)
        if not dataset:
            return
            
        # Set row_limit to the full dataset size
        row_limit = len(dataset.dataframe) if dataset.dataframe is not None else 0
        props = self._default_properties("dataset")
        props.update({"dataset_id": dataset_id, "row_limit": str(row_limit)})
        drop_position = position or tab.node_view.mapToScene(tab.node_view.viewport().rect().center())
        instance = tab.node_scene.create_node(
            definition,
            drop_position,
            properties=props,
        )
        # Properties are now inline on nodes, no need to show panel

    def _add_node_from_palette(self, type_name: str, position: Optional[QPointF] = None) -> None:
        tab = self.current_editor_tab()
        if not tab:
            return
        registry = tab.get_registry() if hasattr(tab, "get_registry") else self.registry
        definition: Optional[NodeDefinition] = registry.get(type_name)
        if not definition:
            return
        
        pos = position or tab.node_view.mapToScene(tab.node_view.viewport().rect().center())
        props = self._default_properties(type_name)
        node = tab.node_scene.create_node(definition, pos, props)
        # Properties are now inline on nodes, no need to show panel

    def _create_saved_model_node(self, model_id: str, position: Optional[QPointF] = None) -> None:
        definition = self.registry.get("saved_model_ref")
        if not definition:
            return
            
        tab = self.current_pipeline_tab()
        if not tab:
            return
            
        try:
            meta = self.model_store.load_metadata(model_id)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Model not found", f"Could not load model: {exc}")
            return
        props = self._default_properties("saved_model_ref")
        props.update({"model_id": model_id, "model_name": meta.name})
        drop_position = position or tab.node_view.mapToScene(tab.node_view.viewport().rect().center())
        instance = tab.node_scene.create_node(
            definition,
            drop_position,
            properties=props,
        )
        # Properties are now inline on nodes, no need to show panel

    def _handle_selection_changed(self, node_id: Optional[str]) -> None:
        self._selected_node_id = node_id
        # Properties are now inline on nodes, no panel needed

    def _handle_properties_changed(self, node_id: str, properties: dict) -> None:
        """Handle property changes, refreshing ports for nodes with dynamic outputs."""
        # Handled in PipelineTab now? 
        # Actually this listener in MainWindow seems redundant if logic moves to PipelineTab
        # ONLY if Main Window needs to know.
        # But wait, MainWindow connects to node_scene in init? 
        # I removed that connection in Block 1.
        # So this handler is now dead code unless I allow PipelineTab to emit signal.
        # But PipelineTab logic handles itself.
        pass


    def _handle_train(self) -> None:
        tab = self.current_editor_tab()
        if tab and hasattr(tab, "train_pipeline"):
            tab.train_pipeline()
    
    def _handle_delete_selection(self) -> None:
        tab = self.current_editor_tab()
        if tab and hasattr(tab, "node_scene"):
            tab.node_scene.delete_selected()
            
    def _handle_undo(self) -> None:
        """Undo: app-level first (tab add/remove/rename), then current tab graph."""
        if self.app_undo_manager.can_undo():
            self.app_undo_manager.undo()
            self._update_undo_redo_actions()
            n = self.app_undo_manager.get_undo_count()
            self.status_bar.showMessage(f"Undo successful ({n} more available)", 2000)
            return
        tab = self.current_editor_tab()
        if tab and hasattr(tab, "undo_manager") and hasattr(tab, "node_scene") and tab.node_scene:
            if tab.undo_manager.can_undo():
                if tab.undo_manager.undo(tab.node_scene.graph_model, tab.registry):
                    tab.node_scene.set_graph_model(tab.node_scene.graph_model)
                    self._update_undo_redo_actions()
                    n = tab.undo_manager.get_undo_count()
                    self.status_bar.showMessage(f"Undo successful ({n} more available)", 2000)
            
    def _handle_redo(self) -> None:
        """Redo: app-level first, then current tab graph."""
        if self.app_undo_manager.can_redo():
            self.app_undo_manager.redo()
            self._update_undo_redo_actions()
            n = self.app_undo_manager.get_redo_count()
            self.status_bar.showMessage(f"Redo successful ({n} more available)", 2000)
            return
        tab = self.current_editor_tab()
        if tab and hasattr(tab, "undo_manager") and hasattr(tab, "node_scene") and tab.node_scene:
            if tab.undo_manager.can_redo():
                if tab.undo_manager.redo(tab.node_scene.graph_model, tab.registry):
                    tab.node_scene.set_graph_model(tab.node_scene.graph_model)
                    self._update_undo_redo_actions()
                    n = tab.undo_manager.get_redo_count()
                    self.status_bar.showMessage(f"Redo successful ({n} more available)", 2000)
            
    def _update_undo_redo_actions(self) -> None:
        """Update undo/redo enabled state and counts (app + current tab graph)."""
        app_undo = self.app_undo_manager.get_undo_count()
        app_redo = self.app_undo_manager.get_redo_count()
        tab = self.current_editor_tab()
        graph_undo = tab.undo_manager.get_undo_count() if (tab and hasattr(tab, "undo_manager")) else 0
        graph_redo = tab.undo_manager.get_redo_count() if (tab and hasattr(tab, "undo_manager")) else 0
        can_undo = self.app_undo_manager.can_undo() or (tab and hasattr(tab, "undo_manager") and tab.undo_manager.can_undo())
        can_redo = self.app_undo_manager.can_redo() or (tab and hasattr(tab, "undo_manager") and tab.undo_manager.can_redo())
        undo_count = app_undo + graph_undo
        redo_count = app_redo + graph_redo
        self.undo_action.setEnabled(can_undo)
        self.redo_action.setEnabled(can_redo)
        self.redo_alt_action.setEnabled(can_redo)
        self.undo_action.setText(f"Undo ({undo_count})" if undo_count > 0 else "Undo")
        self.redo_action.setText(f"Redo ({redo_count})" if redo_count > 0 else "Redo")



    
    def _on_profiler_column_selected(self, column_name: str) -> None:
        """Handle column selection from profiler console - highlight in Data Inspector."""
        # Switch to Data Inspector tab
        for i in range(self.tab_widget.count()):
            if self.tab_widget.widget(i) == self.data_inspector:
                self.tab_widget.setCurrentIndex(i)
                break
        
        # TODO: Implement column highlighting in Data Inspector when a profiler finding column is selected
    
    def _clear_execution_outlines(self) -> None:
        """Clear execution outlines (green/red) from all nodes on the current canvas."""
        tab = self.current_pipeline_tab()
        if tab:
            tab._clear_execution_outlines()

    def _handle_generate_default_pipeline(self, dataset_node_id: str) -> None:
        """Generate a default ML pipeline based on Data Inspector configuration for a dataset node."""
        tab = self.current_pipeline_tab()
        if not tab or not tab.node_scene:
            return
        scene = tab.node_scene
        # Get the dataset node
        dataset_node = scene.graph_model.nodes.get(dataset_node_id)
        if not dataset_node or dataset_node.definition.type_name != "dataset":
            QMessageBox.warning(self, "Invalid Node", "This action is only available for dataset nodes.")
            return
        
        dataset_id = dataset_node.properties.get("dataset_id")
        if not dataset_id:
            QMessageBox.warning(self, "No Dataset", "Please assign a dataset to this node first.")
            return
        
        # Get configuration from Data Inspector
        config = self.data_inspector.get_dataset_config(dataset_id)
        if not config:
            QMessageBox.warning(self, "Dataset Not Found", "Dataset not found in Data Inspector.")
            return
        
        target_column = config.get("target_column")
        problem_type = config.get("problem_type")
        
        if not target_column:
            QMessageBox.warning(
                self, 
                "No Target Column", 
                "Please select a target column in the Data Inspector before generating a pipeline."
            )
            return
        
        if not problem_type:
            QMessageBox.warning(
                self,
                "Unknown Problem Type",
                "Please select a problem type (Classification or Regression) in the Data Inspector."
            )
            return
        
        # Update dataset node properties with target column from Data Inspector
        dataset_node.properties["target_column"] = target_column
        
        # Find the NodeItem for position
        from .node_editor import NodeItem
        dataset_node_item = None
        for item in scene.items():
            if isinstance(item, NodeItem) and item.instance.node_id == dataset_node_id:
                dataset_node_item = item
                break
        
        if not dataset_node_item:
            QMessageBox.warning(self, "Error", "Could not find dataset node on canvas.")
            return
        
        # Calculate positions relative to dataset node
        node_pos = dataset_node_item.pos()
        spacing_x = 280
        spacing_y = 0  # Keep nodes on same row for simplicity
        
        # Helper function to create nodes
        def create_node_at(type_name: str, x: float, y: float, properties: Optional[Dict[str, str]] = None) -> NodeInstance:
            definition = self.registry.get(type_name)
            if not definition:
                raise ValueError(f"Node type '{type_name}' not found")
            props = self._default_properties(type_name)
            if properties:
                props.update(properties)
            return scene.create_node(definition, QPointF(x, y), props)
        
        try:
            # Create pipeline nodes
            # 1. Train/Test Split
            split_node = create_node_at("train_test_split", node_pos.x() + spacing_x, node_pos.y(), {
                "test_size": "0.2",
                "random_state": "42"
            })
            
            # 2. Choose model based on problem type
            if problem_type == "classification":
                model_type = "random_forest"  # Default to Random Forest for classification
                model_props = {
                    "n_estimators": "100",
                    "max_depth": "10",
                    "random_state": "42"
                }
            else:  # regression
                model_type = "linear_regression"  # Use Linear Regression for regression
                model_props = {
                    "fit_intercept": "True"
                }
            
            model_node = create_node_at(model_type, node_pos.x() + spacing_x * 2, node_pos.y(), model_props)
            
            # 3. Metrics node
            metrics_node = create_node_at("metrics", node_pos.x() + spacing_x * 3, node_pos.y())
            
            # Connect the pipeline
            # Dataset -> Split
            scene.connect_nodes(dataset_node_id, "dataframe", split_node.node_id, "dataframe")
            # Split -> Model
            scene.connect_nodes(split_node.node_id, "train", model_node.node_id, "train")
            scene.connect_nodes(split_node.node_id, "test", model_node.node_id, "test")
            # Model -> Metrics
            scene.connect_nodes(model_node.node_id, "model", metrics_node.node_id, "model")
            scene.connect_nodes(split_node.node_id, "test", metrics_node.node_id, "test_data")
            
            QMessageBox.information(
                self,
                "Pipeline Generated",
                f"Default {problem_type.title()} pipeline has been generated successfully!\n\n"
                f"Target: {target_column}\n"
                f"Model: {model_type.replace('_', ' ').title()}"
            )
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to generate pipeline: {e}")
            import traceback
            if __debug__:
                traceback.print_exc()

    def _handle_generate_graph(self, node_id: str) -> None:
        """Handle Generate Graph button click - execute single visualization node."""
        tab = self.current_pipeline_tab()
        if not tab or not tab.node_scene:
            return
        scene = tab.node_scene
        executor = tab.executor

        node = scene.graph_model.nodes.get(node_id)
        if not node:
            QMessageBox.warning(self, "Error", "Node not found")
            return

        # Check if it's a visualization node
        viz_node_types = [
            "histogram", "scatter_plot", "feature_distribution", "correlation_heatmap", "box_plot", "line_plot",
            "roc_curve", "pr_curve", "confusion_matrix", "residual_plot", "prediction_vs_actual",
        ]
        if node.definition.type_name not in viz_node_types:
            QMessageBox.warning(self, "Error", "This node does not generate graphs")
            return

        try:
            # Get topological order and execute all dependencies first
            ordered_nodes = executor._topological_sort(scene.graph_model)

            # Find the position of our target node
            if node_id not in ordered_nodes:
                QMessageBox.warning(self, "Error", "Node is not part of a valid pipeline")
                return

            target_index = ordered_nodes.index(node_id)
            dependencies = ordered_nodes[:target_index + 1]

            # Execute all dependencies
            port_values: Dict[tuple, Any] = {}
            for dep_node_id in dependencies:
                dep_node = scene.graph_model.nodes[dep_node_id]
                inputs = executor._collect_inputs(scene.graph_model, port_values, dep_node_id)
                result = executor._execute_node(dep_node, inputs, scene.graph_model)
                
                # Store outputs in port_values
                if result and result.outputs:
                    for output_port, value in result.outputs.items():
                        port_values[(dep_node_id, output_port)] = value
            
            # Now get the graph from the last execution (our target node)
            if result and "graph_output" in result.outputs:
                graph_id = result.outputs["graph_output"]
                if graph_id:
                    # Graph window will open automatically via graph_manager.add_widget_data
                    # But ensure it's visible
                    from .visualization_window import open_visualization_window
                    open_visualization_window(self.graph_manager, graph_id, self)
                else:
                    QMessageBox.warning(self, "Error", "Graph generation failed")
            else:
                QMessageBox.warning(self, "Error", "No graph was generated")
        except Exception as e:  # noqa: BLE001
            import traceback
            QMessageBox.critical(self, "Error", f"Failed to generate graph: {str(e)}\n\n{traceback.format_exc()}")
    

    def _handle_save_model(self) -> None:
        if not self._last_model_artifacts:
            return
        
        name, ok = QInputDialog.getText(self, "Save Model", "Model Name:")
        if not ok or not name:
            return
            
        try:
            model_id = self.model_store.save_model(
                name=name,
                model_payload=self._last_model_artifacts["model_payload"],
                metrics=self._last_model_artifacts.get("metrics"),
                feature_names=self._last_model_artifacts.get("feature_names"),
            )
            self.saved_models_panel.refresh_models()
            QMessageBox.information(self, "Success", f"Model saved with ID: {model_id}")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Error", f"Could not save model: {exc}")

    def _handle_new_project(self) -> None:
        """Clear all tabs and start a fresh project."""
        reply = QMessageBox.question(
            self,
            "New Project",
            "Start a new project? Unsaved changes will be lost.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        # Create a new unnamed project folder
        new_folder = self.config_manager.config_dir / "default_project"
        new_folder.mkdir(parents=True, exist_ok=True)

        # Clear all tabs down to one blank pipeline
        self._loading_project = True
        try:
            while len(self._pipeline_tabs) > 1:
                tab = self._pipeline_tabs[-1]
                idx = self.tab_widget.indexOf(tab)
                if idx >= 0:
                    self.tab_widget.removeTab(idx)
                self._pipeline_tabs.remove(tab)
                tab.deleteLater()
            while self._dl_tabs:
                tab = self._dl_tabs[-1]
                idx = self.tab_widget.indexOf(tab)
                if idx >= 0:
                    self.tab_widget.removeTab(idx)
                self._dl_tabs.remove(tab)
                tab.deleteLater()
            if self._pipeline_tabs:
                tab = self._pipeline_tabs[0]
                if tab.node_scene:
                    tab.node_scene.clear()
                idx = self.tab_widget.indexOf(tab)
                if idx >= 0:
                    self.tab_widget.setTabText(idx, "Pipeline 1")
        finally:
            self._loading_project = False

        self._current_project_path = new_folder
        self.config_manager.set_last_opened_project(str(new_folder))
        self.app_undo_manager.clear()
        self._update_window_title()
        self.status_bar.showMessage("New project created.", 3000)

    def _populate_recent_projects_menu(self) -> None:
        """Rebuild the Recent Projects submenu from config."""
        self._recent_projects_menu.clear()
        recents = self.config_manager.get_recent_projects()
        if not recents:
            no_recent = QAction("(No recent projects)", self)
            no_recent.setEnabled(False)
            self._recent_projects_menu.addAction(no_recent)
            return
        for path_str in recents:
            p = Path(path_str)
            action = QAction(p.name or path_str, self)
            action.setToolTip(path_str)
            action.triggered.connect(lambda checked=False, p=p: self._open_project(p))
            self._recent_projects_menu.addAction(action)

    def _handle_select_all(self) -> None:
        """Select all nodes on the current canvas."""
        tab = self.current_editor_tab()
        if tab and hasattr(tab, "node_scene") and tab.node_scene:
            for item in tab.node_scene._node_items.values():
                item.setSelected(True)

    def _handle_clear_pipeline(self) -> None:
        """Clear all nodes from the current canvas after confirmation."""
        tab = self.current_editor_tab()
        if not tab or not hasattr(tab, "node_scene") or not tab.node_scene:
            return
        if not tab.node_scene._node_items:
            return
        reply = QMessageBox.question(
            self,
            "Clear Pipeline",
            "Remove all nodes from the current canvas?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        tab.node_scene.select_all_nodes()
        tab.node_scene.delete_selected()

    def _handle_stop_training(self) -> None:
        """Request cancellation of the currently running training."""
        tab = self.current_editor_tab()
        if tab and hasattr(tab, "executor"):
            tab.executor.request_cancel()
            self.status_bar.showMessage("Stop requested — waiting for current step to finish...", 4000)

    def _handle_clear_run_markers(self) -> None:
        """Clear execution status colours from all nodes on the current canvas."""
        tab = self.current_pipeline_tab()
        if tab:
            tab._clear_execution_outlines()

    def _handle_toggle_left_panel(self) -> None:
        """Toggle the left panel dock."""
        if self.left_panel_dock.isVisible():
            self.left_panel_dock.hide()
        else:
            self.left_panel_dock.show()

    def _handle_open_project_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Open Project Folder")
        if not folder:
            return
        self._open_project(Path(folder))

    def _load_initial_project(self) -> None:
        """Load the last-opened project after the window's first paint."""
        last_project = self.config_manager.get_last_opened_project()
        if last_project and Path(last_project).exists():
            self._open_project(Path(last_project))
        else:
            default_project = self.config_manager.config_dir / "default_project"
            default_project.mkdir(parents=True, exist_ok=True)
            self.config_manager.set_last_opened_project(str(default_project))
            self._open_project(default_project)

    def _open_project(self, folder: Path) -> None:
        self._loading_project = True  # Prevent _on_tab_changed from deactivating tabs
        try:
            self._open_project_impl(folder)
        finally:
            self._loading_project = False
    
    def _open_project_impl(self, folder: Path) -> None:
        self._current_project_path = folder
        self.config_manager.set_last_opened_project(str(folder))
        self.config_manager.add_recent_project(str(folder))
        self._update_window_title()
        self._populate_recent_projects_menu()

        pipeline_file = folder / "pipeline.json"

        self.app_undo_manager.clear()
        
        # Clear existing ML pipeline tabs (except keep one for reuse)
        while len(self._pipeline_tabs) > 1:
            tab_to_remove = self._pipeline_tabs[-1]
            idx = self.tab_widget.indexOf(tab_to_remove)
            if idx >= 0:
                self.tab_widget.removeTab(idx)
            self._pipeline_tabs.remove(tab_to_remove)
            tab_to_remove.deleteLater()
        
        # Clear ALL existing DL tabs
        while len(self._dl_tabs) > 0:
            tab_to_remove = self._dl_tabs[-1]
            idx = self.tab_widget.indexOf(tab_to_remove)
            if idx >= 0:
                self.tab_widget.removeTab(idx)
            self._dl_tabs.remove(tab_to_remove)
            tab_to_remove.deleteLater()
            
        if pipeline_file.exists():
            try:
                import json
                with open(pipeline_file, "r") as f:
                    data = json.load(f)
                
                # Check format
                if "pipelines" in data and isinstance(data["pipelines"], list):
                    # Multi-pipeline format
                    first_ml_tab = True
                    for pipe_data in data["pipelines"]:
                        name = self._uniquify_tab_name(pipe_data.get("name", "Pipeline"))
                        graph_data = pipe_data.get("graph", {})
                        pipe_type = pipe_data.get("type", "ml")  # Default to ML for backward compatibility
                        
                        if pipe_type == "dl":
                            # Create DL tab
                            from .dl_pipeline_tab import DLPipelineTab
                            from ..core.dl_registry import build_dl_registry
                            
                            dl_tab = DLPipelineTab(self.dataset_manager, self.data_inspector, self)
                            self._dl_tabs.append(dl_tab)
                            
                            # Connect signals via proxy if available
                            if hasattr(dl_tab, 'view_right_clicked'):
                                dl_tab.view_right_clicked.connect(self._show_popup_palette)
                                dl_tab.view_node_drop_requested.connect(self._on_node_drop)
                            else:
                                dl_tab.node_view.right_clicked.connect(self._show_popup_palette)
                                dl_tab.node_view.node_drop_requested.connect(self._on_node_drop)
                            dl_tab.status_message.connect(self._update_training_status)
                            dl_tab.training_started.connect(lambda: self.stop_training_action.setEnabled(True))
                            dl_tab.training_finished.connect(lambda: self.stop_training_action.setEnabled(False))
                            dl_tab.training_finished.connect(self._refresh_dataset_views)
                            
                            # Insert tab before Data Inspector
                            self._insert_tab_before_data_inspector(dl_tab, name)
                            
                            # Load graph with DL registry
                            from ..core.pipeline import GraphModel
                            dl_registry = build_dl_registry()
                            try:
                                graph_model = GraphModel.from_dict(graph_data, dl_registry)
                                dl_tab.node_scene.set_graph_model(graph_model)
                            except Exception as tab_exc:
                                self.status_bar.showMessage(
                                    f"Warning: could not restore tab '{name}': {tab_exc}", 6000)
                        else:
                            # Create or reuse ML tab
                            if first_ml_tab and len(self._pipeline_tabs) > 0:
                                # Reuse the existing tab
                                tab = self._pipeline_tabs[0]
                                idx = self.tab_widget.indexOf(tab)
                                if idx >= 0:
                                    name = self._uniquify_tab_name(name, exclude_index=idx)
                                    self.tab_widget.setTabText(idx, name)
                                first_ml_tab = False
                            else:
                                # Create new tab
                                tab = self._add_pipeline_tab(name, activate=False)

                            # Load graph — active tab renders immediately; inactive tabs
                            # store raw data and defer from_dict until first activation.
                            try:
                                if tab.is_active():
                                    from ..core.pipeline import GraphModel
                                    graph_model = GraphModel.from_dict(graph_data, self.registry)
                                    tab.set_graph_model(graph_model)
                                else:
                                    tab.set_raw_graph_data(graph_data, self.registry)
                            except Exception as tab_exc:
                                self.status_bar.showMessage(
                                    f"Warning: could not restore tab '{name}': {tab_exc}", 6000)
                        
                    if len(self._pipeline_tabs) == 0 and len(self._dl_tabs) == 0:
                        self._add_pipeline_tab(self._uniquify_tab_name("Default Pipeline"))
                        
                else:
                    # Legacy single-pipeline format (or direct graph dict)
                    if len(self._pipeline_tabs) > 0:
                        # Reuse existing tab
                        tab = self._pipeline_tabs[0]
                        idx = self.tab_widget.indexOf(tab)
                        if idx >= 0:
                            name = self._uniquify_tab_name("Default Pipeline", exclude_index=idx)
                            self.tab_widget.setTabText(idx, name)
                    else:
                        tab = self._add_pipeline_tab(self._uniquify_tab_name("Default Pipeline"))
                    
                    from ..core.pipeline import GraphModel
                    try:
                        graph = self.graph_manager.load_pipeline(str(pipeline_file), self.registry)
                        tab.set_graph_model(graph)
                        if self.graph_manager.last_load_warnings:
                            self.status_bar.showMessage(
                                self.graph_manager.last_load_warnings[0],
                                10000,
                            )
                    except Exception as tab_exc:
                        self.status_bar.showMessage(
                            f"Warning: could not restore pipeline: {tab_exc}", 6000)

                self._update_training_status(f"Project loaded: {folder.name}", False)

                # Restore standalone scripting tabs
                if "scripts" in data and isinstance(data["scripts"], list):
                    # Remove any existing standalone scripting tabs from a previous session
                    from .scripting_tab import ScriptingTab
                    stale_keys = [
                        k for k, v in list(self._scripting_tabs.items())
                        if isinstance(v, ScriptingTab) and v.node_id() is None
                    ]
                    for k in stale_keys:
                        tab = self._scripting_tabs.pop(k)
                        idx = self.tab_widget.indexOf(tab)
                        if idx >= 0:
                            self.tab_widget.removeTab(idx)
                        tab.deleteLater()

                    for script_entry in data["scripts"]:
                        title = script_entry.get("title", "Script")
                        code = script_entry.get("code", "")
                        self._script_tab_counter += 1
                        key = f"__standalone_{self._script_tab_counter}"
                        stab = ScriptingTab(
                            node_short_id=title,
                            node_instance=None,
                            main_window=self,
                            parent=self,
                        )
                        stab._editor.setPlainText(code)
                        self._scripting_tabs[key] = stab
                        stab.run_requested.connect(self._on_script_run_committed)
                        stab.pipeline_blueprint_ready.connect(self._on_pipeline_blueprints_ready)
                        self._insert_tab_before_data_inspector(stab, title)

                # Clear undo history and save initial state for all loaded ML tabs
                for tab in self._pipeline_tabs:
                    tab.undo_manager.clear()
                    gm = tab.get_graph_model() if hasattr(tab, 'get_graph_model') else tab.node_scene.graph_model
                    tab.undo_manager.save_initial_state(gm, tab.registry)
                
                # Clear undo history and save initial state for all loaded DL tabs
                for tab in self._dl_tabs:
                    tab.undo_manager.clear()
                    gm = tab.get_graph_model() if hasattr(tab, 'get_graph_model') else tab.node_scene.graph_model
                    tab.undo_manager.save_initial_state(gm, tab.registry)
                
                self._update_undo_redo_actions()
                
            except Exception as exc:  # noqa: BLE001
                # If failed, ensure at least one tab exists
                if len(self._pipeline_tabs) == 0 and len(self._dl_tabs) == 0:
                    self._add_pipeline_tab(self._uniquify_tab_name("Default Pipeline"))
                QMessageBox.critical(self, "Error", f"Could not load pipeline: {exc}")
        else:
            # New project in this folder - reuse existing tab or create new
            if len(self._pipeline_tabs) > 0:
                tab = self._pipeline_tabs[0]
                tab.node_scene.clear()
                tab.undo_manager.clear()  # Clear undo history for fresh start
                idx = self.tab_widget.indexOf(tab)
                if idx >= 0:
                    name = self._uniquify_tab_name("Pipeline 1", exclude_index=idx)
                    self.tab_widget.setTabText(idx, name)
            else:
                self._add_pipeline_tab(self._next_unique_tab_name("Pipeline"))
            self._update_training_status(f"New project created: {folder.name}", False)
            self._update_undo_redo_actions()

    def _save_project_impl(self, silent: bool = False) -> bool:
        """Internal implementation of project saving."""
        if not self._current_project_path:
            return False
        if not self._current_project_path.exists():
            if not silent:
                QMessageBox.critical(
                    self,
                    "Save Failed",
                    f"Project folder no longer exists:\n{self._current_project_path}\n\nUse Save Project As... to choose a new location.",
                )
            return False
        try:
            self._current_project_path.mkdir(parents=True, exist_ok=True)
            pipeline_file = self._current_project_path / "pipeline.json"

            # Serialize all ML pipelines (use get_graph_model/get_graph_dict so dormant tabs are saved)
            pipelines_data = []
            for tab in self._pipeline_tabs:
                idx = self.tab_widget.indexOf(tab)
                name = self.tab_widget.tabText(idx) if idx >= 0 else "Pipeline"
                graph_dict = None
                if hasattr(tab, "get_graph_dict") and callable(tab.get_graph_dict):
                    graph_dict = tab.get_graph_dict()
                elif hasattr(tab, "get_graph_model") and callable(tab.get_graph_model):
                    gm = tab.get_graph_model()
                    if gm:
                        graph_dict = gm.to_dict()
                if graph_dict is None:
                    continue
                pipelines_data.append(
                    {
                        "name": name,
                        "type": "ml",
                        "graph": graph_dict,
                    }
                )

            # Serialize all DL pipelines
            for tab in self._dl_tabs:
                idx = self.tab_widget.indexOf(tab)
                name = self.tab_widget.tabText(idx) if idx >= 0 else "DL Pipeline"
                graph_dict = None
                if hasattr(tab, "get_graph_dict") and callable(tab.get_graph_dict):
                    graph_dict = tab.get_graph_dict()
                elif getattr(tab, "node_scene", None) is not None:
                    gm = getattr(tab.node_scene, "graph_model", None)
                    if gm is not None:
                        graph_dict = gm.to_dict()
                if graph_dict is None:
                    continue
                pipelines_data.append(
                    {
                        "name": name,
                        "type": "dl",
                        "graph": graph_dict,
                    }
                )

            # Scripting tabs: flush node-linked code to node properties; collect standalone scripts
            from .scripting_tab import ScriptingTab
            scripts_data = []
            for tab in self._scripting_tabs.values():
                if not isinstance(tab, ScriptingTab):
                    continue
                code = tab._editor.toPlainText()
                node_id = tab.node_id()
                if node_id is not None:
                    # Flush current editor content into the node so the graph saves it
                    if tab._node_instance is not None:
                        tab._node_instance.properties["code"] = code
                else:
                    # Standalone script — persist title + code
                    idx = self.tab_widget.indexOf(tab)
                    title = self.tab_widget.tabText(idx) if idx >= 0 else tab._node_short_id
                    scripts_data.append({"title": title, "code": code})

            data = {"pipelines": pipelines_data, "scripts": scripts_data}

            import json
            with open(pipeline_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)

            if not silent:
                self._update_training_status(f"Project saved: {self._current_project_path.name}", False)
            return True
        except Exception as exc:  # noqa: BLE001
            if not silent:
                QMessageBox.critical(self, "Error", f"Could not save project: {exc}")
            else:
                print(f"Autosave failed: {exc}")
            return False

    def _handle_save_project(self) -> None:
        if not self._current_project_path:
            self._handle_save_project_as()
            return
        
        self._save_project_impl(silent=False)

    def _on_autosave_timer_timeout(self) -> None:
        """Handle autosave timer timeout."""
        if self._current_project_path and self.config_manager.get_autosave_enabled():
            self._save_project_impl(silent=True)


    def _handle_save_project_as(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Save Project As")
        if not folder:
            return
        
        self._current_project_path = Path(folder)
        self.config_manager.set_last_opened_project(str(folder))
        self._update_window_title()
        self._handle_save_project()
    

    def _update_window_title(self) -> None:
        title = "Mielin"
        if self._current_project_path:
            title += f" - {self._current_project_path.name}"
        self.setWindowTitle(title)

    def _default_properties(self, type_name: str) -> dict[str, str]:
        schema = PROPERTY_SCHEMAS.get(type_name, {})
        return {key: field.default for key, field in schema.items()}

    def _handle_node_drop(self, drop_type: str, payload: dict, position: QPointF) -> None:
        if drop_type == "dataset":
            dataset_id = payload.get("dataset_id")
            if dataset_id:
                self._create_dataset_node(dataset_id, position)
            return
        if drop_type == "node":
            type_name = payload.get("type_name")
            if type_name:
                self._add_node_from_palette(type_name, position)
            return
        if drop_type == "model":
            model_id = payload.get("model_id")
            if model_id:
                self._create_saved_model_node(model_id, position)

    def _delete_dataset(self, dataset_id: str) -> None:
        """Handle dataset deletion."""
        try:
            self.dataset_manager.remove_dataset(dataset_id)
            # Invalidate the memory cache for this dataset
            from ..core.memory_cache import get_global_memory_cache
            cache = get_global_memory_cache()
            if cache:
                cache.invalidate_dataset(dataset_id)
            self._refresh_dataset_views()
            QMessageBox.information(self, "Success", "Dataset deleted permanently.")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to delete dataset: {e}")

    def _archive_dataset(self, dataset_id: str) -> None:
        """Handle dataset archiving."""
        try:
            self.dataset_manager.archive_dataset(dataset_id)
            self._refresh_dataset_views()
            QMessageBox.information(self, "Archived", "Dataset moved to archive.")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to archive dataset: {e}")

    def _show_archives_tab(self, tab_index: int = 0) -> None:
        """Show the archives panel tab."""
        # Check if tab checks passed
        found = False
        for i in range(self.tab_widget.count()):
            if self.tab_widget.widget(i) == self.archives_panel:
                self.tab_widget.setCurrentIndex(i)
                found = True
                break
        
        if not found:
            index = self.tab_widget.addTab(self.archives_panel, "Archives")
            self.tab_widget.setCurrentIndex(index)
            # Make the tab closable (though all tabs are closable by default based on init)
        
        # Switch internal tab
        if tab_index == 0:
            self.archives_panel.show_datasets_tab()
        else:
            self.archives_panel.show_models_tab()

    def _handle_archived_datasets(self) -> None:
        """Open archives panel with Datasets selected."""
        self._show_archives_tab(0)

    def _handle_archived_models(self) -> None:
        """Open archives panel with Models selected."""
        self._show_archives_tab(1)


    def _provide_dataframe(self, dataset_id: str):
        """On-demand DataFrame provider for the Data Inspector.

        First checks the global memory cache; on miss, fetches from DatasetManager
        and caches the result.
        """
        from ..core.memory_cache import get_global_memory_cache

        cache = get_global_memory_cache()
        if cache:
            cached = cache.get_cached_dataset(dataset_id)
            if cached is not None:
                return cached

        ref = self.dataset_manager.get_dataset(dataset_id)
        if ref is None or ref.dataframe is None:
            return None

        df = ref.dataframe
        if cache:
            cache.cache_dataset(dataset_id, df)
        return df

    def _refresh_dataset_views(self, focus_id: Optional[str] = None) -> None:
        datasets = self.dataset_manager.list_datasets()
        self.dataset_panel.update_datasets(datasets)
        self.data_inspector.update_datasets(datasets)
        if focus_id:
            self.data_inspector.display_dataset(focus_id)
            self._update_dataset_hint(focus_id)

    def _handle_target_override(self, dataset_id: str, column: str) -> None:
        dataset = self.dataset_manager.get_dataset(dataset_id)
        if dataset is None:
            QMessageBox.warning(self, "Dataset missing", "Please reload the dataset before selecting a target.")
            return
        try:
            self.dataset_manager.set_target_column(dataset_id, column)
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid target", str(exc))
            return
        affected_nodes = []
        
        # Iterate over all pipeline tabs to find nodes to update
        for tab in self.pipeline_manager.all_tabs():
            for node in tab.node_scene.graph_model.nodes.values():
                if node.definition.type_name == "dataset" and node.properties.get("dataset_id") == dataset_id:
                    node.properties["target_column"] = column
                    affected_nodes.append(node.node_id)
                    # Refresh if selected
                    if self._selected_node_id == node.node_id:
                         node_item = tab.node_scene._node_items.get(node.node_id)
                         if node_item:
                             node_item.refresh_inline_editors()

        self.dataset_manager.analyze_problem_type(dataset_id)
        self.dataset_manager.analyze_problem_type(dataset_id)
        # Refresh logic is handled locally in the loop now

        self._update_dataset_hint(dataset_id)

    def _handle_problem_choice(self, dataset_id: str, selection: Optional[str]) -> None:
        dataset = self.dataset_manager.get_dataset(dataset_id)
        if dataset is None:
            return
        if selection in (None, "auto"):
            self.dataset_manager.analyze_problem_type(dataset_id)
        else:
            self.dataset_manager.set_problem_type(dataset_id, selection, source="manual")
            dataset.analysis_warning = None
        self._update_dataset_hint(dataset_id)
    
    def _update_dataset_hint(self, dataset_id: str) -> None:
        dataset = self.dataset_manager.get_dataset(dataset_id)
        if not dataset:
            return
        self.data_inspector.set_target_hint(
            dataset_id,
            dataset.target_column,
            dataset.problem_type,
            dataset.problem_source,
            dataset.analysis_warning,
        )
    
    def _handle_target_suggestions(self, dataset_id: str) -> None:
        """Handle request for target feature suggestions."""
        
        dataset = self.dataset_manager.get_dataset(dataset_id)
        if not dataset:
            QMessageBox.warning(self, "Dataset Missing", "Dataset not found.")
            return
        
        # Get target candidates (suggested ones)
        candidates = self.dataset_manager.get_target_candidates(dataset_id, top_n=10)
        candidate_names = {c["column_name"] for c in candidates}
        
        # Create dialog
        dialog = QDialog(self)
        dialog.setWindowTitle("Select Target Column")
        dialog.setMinimumWidth(500)
        dialog.setMinimumHeight(400)
        layout = QVBoxLayout(dialog)
        
        info_label = QLabel(
            "Select a target feature from the list below.\n"
            "Suggested targets are marked with ★ and shown at the top."
        )
        info_label.setWordWrap(True)
        layout.addWidget(info_label)
        
        list_widget = QListWidget()
        
        # First, add suggested candidates (if any)
        if candidates:
            for candidate in candidates:
                confidence_pct = int(candidate["confidence"] * 100)
                problem_type = candidate.get("problem_type", "unknown")
                problem_conf = candidate.get("problem_confidence", 0.0)
                problem_conf_pct = int(problem_conf * 100)
                
                # Format reasons
                reasons = candidate.get("reasons", [])
                reasons_text = "; ".join(reasons[:2]) if reasons else "Auto-detected"
                
                item_text = (
                    f"★ {candidate['column_name']} (Suggested - {confidence_pct}% confidence)\n"
                    f"  Problem Type: {problem_type.title()} ({problem_conf_pct}%)\n"
                    f"  {reasons_text}"
                )
                item = QListWidgetItem(item_text)
                item.setData(Qt.UserRole, candidate["column_name"])
                list_widget.addItem(item)
            
            # Add separator
            separator = QListWidgetItem("─────────────────────────────────────")
            separator.setFlags(Qt.ItemFlag.NoItemFlags)  # Make it non-selectable
            list_widget.addItem(separator)
        
        # Then add all other columns
        all_columns = list(dataset.dataframe.columns)
        for col in all_columns:
            if col not in candidate_names:
                item = QListWidgetItem(col)
                item.setData(Qt.UserRole, col)
                list_widget.addItem(item)
        
        list_widget.itemDoubleClicked.connect(lambda: dialog.accept())
        layout.addWidget(list_widget)
        
        buttons_layout = QHBoxLayout()
        select_btn = QPushButton("Select")
        select_btn.clicked.connect(lambda: dialog.accept() if list_widget.currentItem() else None)
        buttons_layout.addWidget(select_btn)
        
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(dialog.reject)
        buttons_layout.addWidget(cancel_btn)
        layout.addLayout(buttons_layout)
        
        if dialog.exec() == QDialog.Accepted:
            selected_item = list_widget.currentItem()
            if selected_item:
                column_name = selected_item.data(Qt.UserRole)
                if column_name:
                    self._handle_target_override(dataset_id, column_name)

    # _collect_validation_errors removed (delegated to PipelineTab)



    def _handle_save_model(self) -> None:
        tab = self.pipeline_manager.current_tab()
        if not tab:
            return
            
        # We need to access artifacts from the tab
        # For now, let's assume PipelineTab tracks this or Executor has it
        # Actually PipelineExecutor naturally doesn't hold state forever unless we ask.
        # But we previously used `self._last_model_artifacts` in MainWindow.
        # We should add `last_model_artifacts` to PipelineTab.
        # For this step, I'll access it safely assuming it will exist.
        
        if not hasattr(tab, 'last_model_artifacts') or not tab.last_model_artifacts:
             QMessageBox.information(self, "Save Model", "Train a model before saving.")
             return
             
        payload_container = tab.last_model_artifacts or {}
        payload = payload_container.get("model_payload") if isinstance(payload_container, dict) else None
        
        if not payload:
            QMessageBox.information(self, "Save Model", "Train a model before saving.")
            return
            
        dataset_id = payload.get("dataset_id")
        dataset = self.dataset_manager.get_dataset(dataset_id) if dataset_id else None
        default_name = f"{payload.get('algorithm', 'Model')} {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        name, ok = QInputDialog.getText(self, "Save Model", "Model name:", text=default_name)
        if not ok or not name.strip():
            return
        name = name.strip()
        try:
            meta = self.model_store.save_model(
                name=name,
                algorithm=payload.get("algorithm", "Model"),
                problem_type=payload.get("problem_type", "classification"),
                dataset_id=dataset_id,
                dataset_name=dataset.name if dataset else payload.get("dataset_name", ""),
                raw_schema=payload.get("raw_schema", []),
                encoded_columns=payload.get("encoded_columns", []),
                estimator=payload["estimator"],
                preprocessors=payload.get("preprocessors", []),
            )
            self.saved_models_panel.refresh_models()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Save failed", str(exc))
            return
        QMessageBox.information(self, "Model saved", f"Saved model: {name}")

    def _update_save_model_action(self) -> None:
        tab = self.current_pipeline_tab() # Use existing helper method
        payload = None
        if tab and hasattr(tab, 'last_model_artifacts') and tab.last_model_artifacts:
            payload = tab.last_model_artifacts.get("model_payload")
        
        enabled = payload is not None
        self.save_model_action.setEnabled(enabled)
        # Metrics panel removed, so no need to update it

    def _handle_settings(self) -> None:
        """Open or show settings tab."""
        if self._settings_tab_index >= 0:
            # Settings tab already exists, just switch to it
            self.tab_widget.setCurrentIndex(self._settings_tab_index)
        else:
            # Add settings tab
            _settings_icon_path = Path(__file__).parent / "icons" / "settings.svg"
            _settings_icon = QIcon(str(_settings_icon_path)) if _settings_icon_path.exists() else QIcon()
            self._settings_tab_index = self.tab_widget.addTab(self.settings_panel, _settings_icon, "Settings")
            self.tab_widget.setCurrentIndex(self._settings_tab_index)
            # Update all close buttons (settings tab is closable)
            QTimer.singleShot(0, self._update_tab_close_buttons)
    
    def _update_tab_close_buttons(self) -> None:
        """Update close button visibility for all tabs using our custom tab bar.
        
        Shows close buttons on:
        - Pipeline tabs (if more than one exists)
        - Settings tab
        - Archives tab
        
        Hides close buttons on:
        - Data Inspector (never closable)
        - The only remaining Pipeline tab (can't close last one)
        """
        if self.tab_widget.count() == 0:
            return
        
        for i in range(self.tab_widget.count()):
            widget = self.tab_widget.widget(i)
            
            # Determine if this tab should show close button
            should_show = False
            
            # Data Inspector - never closable
            if widget is self.data_inspector:
                should_show = False

            # Pipeline / DL tabs - always show close button (the close handler
            # prevents closing the very last editor tab)
            elif widget in self._pipeline_tabs or widget in self._dl_tabs:
                should_show = True

            # Settings tab - always closable (use widget identity, not index,
            # because the index shifts when scripting/archive tabs are added)
            elif widget is self.settings_panel:
                should_show = True
                self._settings_tab_index = i  # keep index in sync while we're here

            # Archives panel - always closable
            elif widget is self.archives_panel:
                should_show = True

            # Chart Renderer tab(s) - closable (recreated when Renderer Node is used again)
            elif widget in self._chart_renderer_tabs.values():
                should_show = True

            # Scripting tabs - always closable
            else:
                from .scripting_tab import ScriptingTab
                if isinstance(widget, ScriptingTab):
                    should_show = True

            # Use our custom method to set closable state
            self.tab_widget.set_tab_closable(i, should_show)
    
    def _on_tab_changed(self, index: int) -> None:
        """Handle tab change — manages lifecycle (activate/deactivate) for pipeline tabs."""
        current_widget = self.tab_widget.widget(index)
        
        # --- Skip deactivation during project loading to prevent access violation ---
        if not getattr(self, '_loading_project', False):
            # --- Deactivate all other editor tabs ---
            for tab in self._pipeline_tabs + self._dl_tabs:
                if tab != current_widget and hasattr(tab, 'is_active') and tab.is_active():
                    tab.deactivate()
        
        if current_widget == self.data_inspector:
            # Hide the left-panel docks for a clear Data Inspector view
            if hasattr(self, 'dataset_dock'):
                self.dataset_dock.hide()
            if hasattr(self, 'models_dock'):
                self.models_dock.hide()
            if hasattr(self, 'charts_dock'):
                self.charts_dock.hide()
            # Lazy-load the preview when the Data Inspector becomes visible
            self.data_inspector.on_tab_shown()
        else:
            # Show the left-panel docks for pipeline/Chart Renderer/etc.
            if hasattr(self, 'dataset_dock'):
                self.dataset_dock.show()
            if hasattr(self, 'models_dock'):
                self.models_dock.show()
            if hasattr(self, 'charts_dock'):
                self.charts_dock.show()
            # Release the Data Inspector's preview DataFrame when leaving
            self.data_inspector.on_tab_hidden()
        
        # --- Activate current editor tab ---
        if current_widget in self._pipeline_tabs or current_widget in self._dl_tabs:
            if hasattr(current_widget, 'activate'):
                current_widget.activate(self.data_inspector)
            
            # Ensure the view receives focus (after activation finishes)
            QTimer.singleShot(50, lambda: (
                current_widget.node_view.setFocus()
                if hasattr(current_widget, 'node_view') and current_widget.node_view
                else None
            ))
        
        # Update actions if pipeline tab changed
        if current_widget in self._pipeline_tabs:
            self._update_undo_redo_actions()
            self._update_save_model_action()
        
        # Ensure Chart Renderer tab exists when any graph contains a Renderer Node
        self._ensure_chart_renderer_tab_if_needed()
    
    def _graph_has_render_plot(self, tab: QWidget) -> bool:
        """Return True if the given editor tab's graph contains a node with type_name 'render_plot'."""
        gm = None
        if hasattr(tab, "get_graph_model"):
            gm = tab.get_graph_model()
        elif hasattr(tab, "node_scene") and getattr(tab.node_scene, "graph_model", None):
            gm = tab.node_scene.graph_model
        if not gm or not getattr(gm, "nodes", None):
            return False
        for node in gm.nodes.values():
            if getattr(node, "definition", None) and getattr(node.definition, "type_name", None) == "render_plot":
                return True
        return False
    
    def _get_render_plot_node_ids(self, tab: QWidget) -> list:
        """Return a list of node_ids for every render_plot node in the given editor tab's graph."""
        gm = None
        if hasattr(tab, "get_graph_model"):
            gm = tab.get_graph_model()
        elif hasattr(tab, "node_scene") and getattr(tab.node_scene, "graph_model", None):
            gm = tab.node_scene.graph_model
        if not gm or not getattr(gm, "nodes", None):
            return []
        return [
            nid
            for nid, node in gm.nodes.items()
            if getattr(node, "definition", None)
            and getattr(node.definition, "type_name", None) == "render_plot"
        ]

    def _wire_chart_renderer_tab(self) -> None:
        """Set chart_store and connect chart_saved to refresh the Saved Charts panel."""
        if self._chart_renderer_tab is None:
            return
        self._chart_renderer_tab.set_chart_store(self.chart_store)
        try:
            self._chart_renderer_tab.chart_saved.disconnect()
        except (TypeError, RuntimeError):
            pass
        self._chart_renderer_tab.chart_saved.connect(self.saved_charts_panel.refresh_charts)

    def _ensure_chart_renderer_tab_if_needed(self) -> None:
        """Create and add the Chart Renderer tab if any editor tab's graph contains a Renderer Node.

        Also registers the auto-created tab in _chart_renderer_tabs keyed by each render_plot
        node_id found, so _on_charts_ready can reuse the tab instead of spawning a duplicate.
        """
        for tab in self._pipeline_tabs + self._dl_tabs:
            if not self._graph_has_render_plot(tab):
                continue
            # Gather all render_plot node IDs from this tab
            render_node_ids = self._get_render_plot_node_ids(tab)

            if self._chart_renderer_tab is None:
                from .chart_renderer_tab import ChartRendererTab
                self._chart_renderer_tab = ChartRendererTab()
                self._chart_renderer_tab.set_charts([])
                editor = self.current_editor_tab()
                if editor and getattr(editor, "graph_manager", None):
                    self._chart_renderer_tab.set_graph_manager(editor.graph_manager)
                self._wire_chart_renderer_tab()
                self._chart_renderer_tab_index = self._insert_tab_before_data_inspector(
                    self._chart_renderer_tab, "Chart Renderer"
                )
                QTimer.singleShot(0, self._update_tab_close_buttons)

            # Assign the auto-tab only to the first render_plot node not yet tracked.
            # Subsequent nodes are left unregistered — _on_charts_ready creates their own tabs.
            for nid in render_node_ids:
                if nid not in self._chart_renderer_tabs:
                    self._chart_renderer_tabs[nid] = self._chart_renderer_tab
                    break  # only claim the auto-tab for one node
            break
    
    def _open_chart_renderer_manual(self) -> None:
        """Open the Chart Renderer tab (create if needed). User can then drag saved charts into it."""
        if self._chart_renderer_tab is None:
            from .chart_renderer_tab import ChartRendererTab
            self._chart_renderer_tab = ChartRendererTab()
            self._chart_renderer_tab.set_charts([])
            editor = self.current_editor_tab()
            if editor and getattr(editor, "graph_manager", None):
                self._chart_renderer_tab.set_graph_manager(editor.graph_manager)
            self._wire_chart_renderer_tab()
            self._chart_renderer_tab_index = self._insert_tab_before_data_inspector(
                self._chart_renderer_tab, "Chart Renderer"
            )
            QTimer.singleShot(0, self._update_tab_close_buttons)
        self.focus_chart_renderer_tab()

    def focus_chart_renderer_tab(self) -> None:
        """Switch to the Chart Renderer tab and give it focus (call after Render Node finishes in Phase 2)."""
        if self._chart_renderer_tab is None:
            return
        idx = self.tab_widget.indexOf(self._chart_renderer_tab)
        if idx >= 0:
            self._chart_renderer_tab_index = idx
            self.tab_widget.setCurrentIndex(idx)
            self._chart_renderer_tab.setFocus(Qt.FocusReason.OtherFocusReason)

    def _on_charts_ready(self, per_node: dict) -> None:
        """Create/update one Chart Renderer tab per render_plot node and focus the last one."""
        if not per_node:
            return

        # Resolve graph_manager and graph model from the emitting pipeline tab
        sending_tab = self.sender()
        graph_manager = None
        graph_model = None
        if sending_tab is not None and hasattr(sending_tab, "graph_manager"):
            graph_manager = getattr(sending_tab, "graph_manager", None)
        if graph_manager is None:
            editor = self.current_editor_tab()
            if editor is not None:
                graph_manager = getattr(editor, "graph_manager", None)
        if sending_tab is not None and hasattr(sending_tab, "node_scene"):
            graph_model = getattr(sending_tab.node_scene, "graph_model", None)

        last_tab = None
        for render_node_id, graph_ids in per_node.items():
            if not graph_ids:
                continue

            # Derive tab name from the node's own "tab_name" property
            tab_label = "Chart Renderer"
            if graph_model is not None:
                node_inst = graph_model.nodes.get(render_node_id)
                if node_inst is not None:
                    user_name = (node_inst.properties.get("tab_name") or "").strip()
                    tab_label = user_name if user_name else "Chart Renderer"

            # Ensure uniqueness: if another tab already has this label (but different node), append (1),(2)…
            existing_labels = {
                self.tab_widget.tabText(i)
                for i in range(self.tab_widget.count())
                if self.tab_widget.widget(i) is not self._chart_renderer_tabs.get(render_node_id)
            }
            base_label = tab_label
            counter = 1
            while tab_label in existing_labels:
                tab_label = f"{base_label} ({counter})"
                counter += 1

            # Create or reuse the tab for this render node
            if render_node_id not in self._chart_renderer_tabs:
                from .chart_renderer_tab import ChartRendererTab
                renderer_tab = ChartRendererTab()
                renderer_tab.set_charts([])
                if graph_manager is not None:
                    renderer_tab.set_graph_manager(graph_manager)
                renderer_tab.set_chart_store(self.chart_store)
                try:
                    renderer_tab.chart_saved.disconnect()
                except (TypeError, RuntimeError):
                    pass
                renderer_tab.chart_saved.connect(self.saved_charts_panel.refresh_charts)
                self._chart_renderer_tabs[render_node_id] = renderer_tab
                # Keep legacy single-tab ref pointing to the most recently created tab
                self._chart_renderer_tab = renderer_tab
                self._insert_tab_before_data_inspector(renderer_tab, tab_label)
                QTimer.singleShot(0, self._update_tab_close_buttons)
            else:
                renderer_tab = self._chart_renderer_tabs[render_node_id]
                # Rename tab if node was renamed since last run
                idx = self.tab_widget.indexOf(renderer_tab)
                if idx >= 0 and self.tab_widget.tabText(idx) != tab_label:
                    self.tab_widget.setTabText(idx, tab_label)

            if graph_manager is not None:
                renderer_tab.set_graph_manager(graph_manager)
            renderer_tab.set_charts(list(graph_ids))
            last_tab = renderer_tab

        # Focus the last updated tab
        if last_tab is not None:
            idx = self.tab_widget.indexOf(last_tab)
            if idx >= 0:
                self.tab_widget.setCurrentIndex(idx)
                last_tab.setFocus()

    def _on_tab_close_requested(self, index: int) -> None:
        """Handle tab close request - allow closing pipeline tabs (if more than one) and Settings/Archives tabs."""
        widget = self.tab_widget.widget(index)
        
        # Don't close the Data Inspector
        if widget == self.data_inspector:
            return
        
        # Chart Renderer tab(s) - allow closing; clear refs so they can be recreated when needed
        if widget in self._chart_renderer_tabs.values():
            self.tab_widget.removeTab(index)
            # Remove from per-node tracking dict
            key_to_del = next((k for k, v in self._chart_renderer_tabs.items() if v is widget), None)
            if key_to_del is not None:
                del self._chart_renderer_tabs[key_to_del]
            # Keep legacy ref in sync
            if widget is self._chart_renderer_tab:
                self._chart_renderer_tab = next(iter(self._chart_renderer_tabs.values()), None)
            self._chart_renderer_tab_index = -1
            QTimer.singleShot(0, self._update_tab_close_buttons)
            return
        
        # Pipeline/DL tabs - allow closing if more than one editor tab exists
        if widget in self._pipeline_tabs or widget in self._dl_tabs:
            total_editors = len(self._pipeline_tabs) + len(self._dl_tabs)
            if total_editors <= 1:
                return  # Don't close the last editor tab

            name = self.tab_widget.tabText(index)
            is_dl = widget in self._dl_tabs
            graph_dict = widget.get_graph_dict() if hasattr(widget, 'get_graph_dict') else widget.node_scene.graph_model.to_dict()
            self._app_push_tab_removed(name, is_dl, graph_dict)
            
            if widget in self._pipeline_tabs:
                self._pipeline_tabs.remove(widget)
            if widget in self._dl_tabs:
                self._dl_tabs.remove(widget)
            self.tab_widget.removeTab(index)
            widget.deleteLater()
            QTimer.singleShot(0, self._update_tab_close_buttons)
            return
        
        # Close settings tab
        if index == self._settings_tab_index:
            self.tab_widget.removeTab(index)
            self._settings_tab_index = -1
            QTimer.singleShot(0, self._update_tab_close_buttons)
            return
        
        # Archives tab can be closed too
        if widget == self.archives_panel:
            self.tab_widget.removeTab(index)
            QTimer.singleShot(0, self._update_tab_close_buttons)
            return

        # Scripting tabs
        from .scripting_tab import ScriptingTab
        if isinstance(widget, ScriptingTab):
            if widget.is_modified():
                reply = QMessageBox.question(
                    self,
                    "Unsaved Script",
                    f"'{self.tab_widget.tabText(index)}' has unsaved changes. Close anyway?",
                    QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                )
                if reply != QMessageBox.StandardButton.Discard:
                    return
            # Remove from tracking dict
            key_to_del = None
            for k, v in self._scripting_tabs.items():
                if v is widget:
                    key_to_del = k
                    break
            if key_to_del is not None:
                del self._scripting_tabs[key_to_del]
            self.tab_widget.removeTab(index)
            widget.deleteLater()
            QTimer.singleShot(0, self._update_tab_close_buttons)
            return

    def _on_tab_context_menu_requested(self, index: int, global_pos: QPoint) -> None:
        """Show Rename / Delete / Duplicate menu for pipeline/DL tabs; Rename+Delete for selector."""
        widget = self.tab_widget.widget(index)
        if widget is None:
            return

        from .dl_mode_selector import PipelineModeSelectorPanel

        is_ml = widget in self._pipeline_tabs
        is_dl = widget in self._dl_tabs
        is_selector = isinstance(widget, PipelineModeSelectorPanel)
        if not (is_ml or is_dl or is_selector):
            return

        menu = QMenu(self)
        rename_action = menu.addAction("Rename...")
        delete_action = menu.addAction("Delete")
        if is_ml or is_dl:
            dup_action = menu.addAction("Duplicate")
        else:
            dup_action = None

        choice = menu.exec(global_pos)
        if choice is None:
            return

        if choice == rename_action:
            current = self.tab_widget.tabText(index)
            new_name, ok = QInputDialog.getText(self, "Rename Tab", "Tab name:", text=current)
            if ok and new_name and new_name.strip():
                new_name = new_name.strip()
                new_name = self._uniquify_tab_name(new_name, exclude_index=index)
                self._app_push_tab_renamed(widget, current, new_name)
                self.tab_widget.setTabText(index, new_name)
        elif choice == delete_action:
            if is_selector:
                self.tab_widget.removeTab(index)
                widget.deleteLater()
                QTimer.singleShot(0, self._update_tab_close_buttons)
            else:
                self._on_tab_close_requested(index)
        elif dup_action and choice == dup_action:
            self._duplicate_tab(index, is_dl)

    def _duplicate_tab(self, index: int, is_dl: bool) -> None:
        """Duplicate the ML or DL tab at index: clone graph, new tab with unique name."""
        widget = self.tab_widget.widget(index)
        if widget is None or (widget not in self._pipeline_tabs and widget not in self._dl_tabs):
            return
        graph_dict = widget.get_graph_dict() if hasattr(widget, 'get_graph_dict') else widget.node_scene.graph_model.to_dict()
        name = self._next_unique_tab_name("Pipeline")

        if is_dl:
            tab = self._build_dl_tab()
            self._dl_tabs.append(tab)
            # Signals already connected by _build_dl_tab
            self._insert_tab_before_data_inspector(tab, name)
            from ..core.pipeline import GraphModel
            from ..core.dl_registry import build_dl_registry
            reg = build_dl_registry()
            gm = GraphModel.from_dict(graph_dict, reg)
            tab.node_scene.set_graph_model(gm)
            tab.undo_manager.clear()
            tab.undo_manager.save_initial_state(tab.node_scene.graph_model, tab.registry)
        else:
            tab = self._add_pipeline_tab(name)
            from ..core.pipeline import GraphModel
            gm = GraphModel.from_dict(graph_dict, self.registry)
            tab.node_scene.set_graph_model(gm)
            tab.undo_manager.clear()
            tab.undo_manager.save_initial_state(tab.node_scene.graph_model, tab.registry)

        self.tab_widget.setCurrentIndex(self.tab_widget.indexOf(tab))
        QTimer.singleShot(0, self._update_tab_close_buttons)
        self._app_push_tab_added(tab, name, is_dl)
    
    def _on_settings_changed(self) -> None:
        """Handle settings changes - update autosave timer, theme, and resource monitor visibility."""
        self._update_autosave_timer()
        self._apply_theme()
        for tab in self._pipeline_tabs + self._dl_tabs:
            for strip in tab.findChildren(ResourceMonitorStrip):
                strip.refresh_visibility()
            # If a DL tab is currently training, re-apply lock state based on new settings.
            if hasattr(tab, "refresh_training_lock_state"):
                try:
                    tab.refresh_training_lock_state()
                except Exception:
                    pass
            # Refresh canvas so grid show/hide takes effect immediately.
            if hasattr(tab, "node_scene") and tab.node_scene is not None:
                tab.node_scene.invalidate(tab.node_scene.sceneRect())
            if hasattr(tab, "node_view") and tab.node_view is not None:
                refresh_canvas = getattr(tab.node_view, "refresh_canvas_preferences", None)
                if callable(refresh_canvas):
                    refresh_canvas()
    
    def _apply_theme(self) -> None:
        """Apply the current theme to the application."""
        theme_name = self.config_manager.get_theme()
        font_size = self.config_manager.get_font_size()
        theme = get_theme(theme_name) or get_default_theme()

        # Apply Qt stylesheet to all widgets
        app = QApplication.instance()
        if app:
            app.setStyleSheet(theme.get_stylesheet(font_size=font_size))

        # Sync the dynamic Colors class used by the node painter / scene
        from .styles import Colors
        Colors.update(theme.colors)

        # Update node style preference globally
        from .node_editor import NodeItem
        NodeItem.CURRENT_STYLE = self.config_manager.get_node_style()

        # Re-theme widgets that carry their own hardcoded stylesheets
        if hasattr(self, "tab_widget"):
            self.tab_widget.apply_theme(theme.colors)
        if hasattr(self, "_add_tab_btn"):
            c = theme.colors
            self._add_tab_btn.setStyleSheet(f"""
                QToolButton {{
                    background-color: {c.background_secondary};
                    border: none;
                    border-left: 1px solid {c.border_light};
                    font-size: 18px;
                    font-weight: 400;
                    color: {c.text_disabled};
                    padding: 4px 12px;
                    min-height: 34px;
                }}
                QToolButton:hover {{
                    background-color: {c.background_hover};
                    color: {c.text_secondary};
                }}
            """)
        if hasattr(self, "left_panel_dock"):
            c = theme.colors
            self.left_panel_dock.setStyleSheet(f"""
                QDockWidget {{
                    color: {c.text_primary};
                    font-size: 11px;
                    font-weight: 600;
                    letter-spacing: 0.5px;
                    text-transform: uppercase;
                }}
                QDockWidget::title {{
                    background-color: {c.background_secondary};
                    padding: 6px 10px;
                    border-bottom: 1px solid {c.border_light};
                    text-align: left;
                }}
                QDockWidget::close-button,
                QDockWidget::float-button {{
                    background: transparent;
                    border: none;
                    padding: 2px;
                }}
                QDockWidget::close-button:hover,
                QDockWidget::float-button:hover {{
                    background-color: {c.background_hover};
                    border-radius: 3px;
                }}
            """)
        if hasattr(self, "settings_panel"):
            self.settings_panel.apply_theme(theme.colors)
        for panel_name in ("dataset_panel", "saved_models_panel", "saved_charts_panel"):
            panel = getattr(self, panel_name, None)
            if panel is not None and hasattr(panel, "apply_theme"):
                panel.apply_theme(theme.colors)
        self._apply_explorer_theme(theme.colors)
        if hasattr(self, "dataset_panel"):
            self._refresh_dataset_views()
        if hasattr(self, "saved_models_panel"):
            self.saved_models_panel.refresh_models()
        if hasattr(self, "saved_charts_panel"):
            self.saved_charts_panel.refresh_charts()

        # Refresh every pipeline tab's scene and view so nodes + background repaint
        from .pipeline_tab import PipelineTab
        from .node_editor import ConnectionItem, PortItem
        from PySide6.QtGui import QBrush, QColor, QPen
        if not hasattr(self, "tab_widget"):
            return
        for i in range(self.tab_widget.count()):
            tab = self.tab_widget.widget(i)
            if hasattr(tab, "apply_theme"):
                tab.apply_theme(theme.colors)
            if not hasattr(tab, "node_scene") or not hasattr(tab, "node_view"):
                continue
            if not hasattr(tab, "node_scene") or tab.node_scene is None:
                continue
            # Update background brush on scene and view
            tab.node_scene.setBackgroundBrush(QBrush(QColor(Colors.BACKGROUND_PRIMARY)))
            if hasattr(tab, "node_view") and tab.node_view is not None:
                tab.node_view.setBackgroundBrush(QBrush(QColor(Colors.BACKGROUND_PRIMARY)))
            # Repaint all items; refresh connection pens so wires adopt the new color
            tab.node_scene.invalidate(tab.node_scene.sceneRect())
            for item in tab.node_scene.items():
                if isinstance(item, ConnectionItem):
                    item.setPen(QPen(QColor(Colors.CONNECTION_NORMAL), 2.5))
                item.update()
    
    def _update_autosave_timer(self) -> None:
        """Update autosave timer based on current settings."""
        if self.config_manager.get_autosave_enabled():
            interval = self.config_manager.get_autosave_interval() * 1000  # Convert to milliseconds
            self._autosave_timer.setInterval(interval)
            self._autosave_timer.start()
        else:
            self._autosave_timer.stop()

    def changeEvent(self, event) -> None:
        """Pause the resource sampler while the window is minimised."""
        super().changeEvent(event)
        from PySide6.QtCore import QEvent
        if event.type() == QEvent.Type.WindowStateChange:
            if self.isMinimized():
                self._resource_sampler.stop()
            elif not self._resource_sampler.is_running():
                self._resource_sampler.start()
    
