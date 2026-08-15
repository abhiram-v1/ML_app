from __future__ import annotations

import logging
import uuid
from enum import Enum, auto
from typing import Optional, Dict, Any, List

from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QTabWidget, QLabel, QSplitter
from PySide6.QtCore import Qt, QTimer, Signal, QSize, QThreadPool, QPointF
from PySide6.QtGui import QIcon, QAction

from ..core.nodes import NodeRegistry, NodeStatus, NodeDefinition
from ..core.dataset_manager import DatasetManager
from ..core.model_store import ModelStore
from ..core.graph_manager import GraphManager
from ..core.worker import PipelineWorker
from ..core.config_manager import default_config_dir

from .profiler_console import ProfilerConsole

from .undo_manager import UndoManager
from .widgets import PROPERTY_SCHEMAS
from PySide6.QtWidgets import QMessageBox
from .training_progress_dialog import TrainingProgressDialog, DeepLearningModeDialog
from .nn_loading_screen import NNLoadingScreen
from .performance_manager import get_performance_manager

import pathlib

logger = logging.getLogger(__name__)


class TabLifecycleState(Enum):
    """Pipeline tab lifecycle states."""
    UNINITIALIZED = auto()  # Created but never activated
    ACTIVE = auto()         # Fully initialized, scene + executor alive
    DORMANT = auto()        # State preserved in memory, scene torn down

class PipelineTab(QWidget):
    """
    A single pipeline editor tab containing its own node graph, executor, and console.
    
    Lifecycle:
        UNINITIALIZED -> ACTIVE (on first switch-to)
        ACTIVE -> DORMANT (on switch away)
        DORMANT -> ACTIVE (on switch back)
    
    In DORMANT state, the GraphModel and undo history are kept alive in RAM
    (rich dormant state) while the scene, view, and executor are torn down.
    This eliminates CPU waste from idle tabs.
    """
    
    # Signals to communicate with MainWindow
    training_started = Signal()
    training_finished = Signal()
    pipeline_failed = Signal(str)
    status_message = Signal(str, bool)
    progress_update = Signal(int, int)
    save_model_requested = Signal()
    state_changed = Signal()
    charts_ready = Signal(dict)  # {render_node_id: [graph_ids]} from Render Nodes (for Chart Renderer tabs)
    # Proxy signals for view-dependent signals (forwarded when active)
    view_right_clicked = Signal(QPointF)
    view_node_drop_requested = Signal(str, dict, QPointF)
    view_background_clicked = Signal()
    
    def __init__(
        self, 
        registry: NodeRegistry, 
        dataset_manager: DatasetManager, 
        model_store: ModelStore,
        parent: Optional[QWidget] = None
    ):
        super().__init__(parent)
        
        # --- Lightweight references only ---
        self.registry = registry
        self.dataset_manager = dataset_manager
        self.model_store = model_store
        self._tab_id = str(uuid.uuid4())  # Unique ID for cache keying
        
        # --- Lifecycle state ---
        self._lifecycle_state = TabLifecycleState.UNINITIALIZED
        
        # --- Dormant state (rich — kept in RAM for instant reactivation) ---
        self._dormant_graph_model = None       # GraphModel object (not serialized)
        self._dormant_undo_manager = None      # UndoManager preserved
        # Raw graph dict deferred until first activation (avoids eager from_dict)
        self._deferred_graph_data: Optional[Dict[str, Any]] = None
        self._deferred_graph_registry = None
        self._dormant_view_state: Optional[Dict[str, Any]] = None
        self._dormant_console_visible: bool = True
        self._dormant_pipeline_executed: bool = False
        self._dormant_last_model_artifacts = None
        self._dormant_port_values: Optional[Dict] = None
        self._dormant_console_contents: Optional[Dict[str, str]] = None
        
        # --- These will be created on activate() ---
        self.graph_manager: Optional[GraphManager] = None
        self.executor = None   # PipelineExecutor — created lazily
        self.undo_manager = UndoManager()  # Lightweight, always alive
        self.node_scene = None  # NodeGraphScene
        self.node_view = None   # NodeGraphView
        self.thread_pool: Optional[QThreadPool] = None
        
        # --- Track training artifacts ---
        self.last_model_artifacts: Optional[Dict[str, Any]] = None
        self._pipeline_executed = False
        self._nn_loading_screen: Optional[NNLoadingScreen] = None
        
        # --- Lightweight UI (toolbar + console — always alive) ---
        self._setup_ui()
        
        # --- Connect lightweight signals ---
        self._connect_signals()

    def _setup_ui(self) -> None:
        """Setup the tab UI layout."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        
        # --- Toolbar ---
        self._toolbar = QWidget()
        self._toolbar.setFixedHeight(56)
        toolbar_layout = QHBoxLayout(self._toolbar)
        toolbar_layout.setContentsMargins(8, 4, 8, 4)
        toolbar_layout.setSpacing(8)
        
        # Run/Pause Button (toggles between play and pause)
        play_icon_path = pathlib.Path(__file__).parent / "icons" / "play.svg"
        play_icon = QIcon(str(play_icon_path)) if play_icon_path.exists() else QIcon()
        
        pause_icon_path = pathlib.Path(__file__).parent / "icons" / "pause-svgrepo-com.svg"
        pause_icon = QIcon(str(pause_icon_path)) if pause_icon_path.exists() else QIcon()
        
        self.run_button = QPushButton()
        self.run_button.setIcon(play_icon)
        self.run_button.setIconSize(QSize(14, 14))
        self.run_button.setToolTip("Run Pipeline")
        self.run_button.setFixedSize(40, 40)
        self.run_button.setStyleSheet("""
            QPushButton {
                background-color: #007acc;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 6px;
                outline: none;
            }
            QPushButton:hover {
                background-color: #0098ff;
            }
            QPushButton:pressed {
                background-color: #005a9e;
            }
            QPushButton:disabled {
                background-color: #3e3e42;
                color: #888888;
            }
            QPushButton:focus {
                outline: none;
                border: none;
            }
        """)
        self.run_button.setFocusPolicy(Qt.NoFocus)
        self.run_button.clicked.connect(self._handle_run_pause_click)
        
        self._play_icon = play_icon
        self._pause_icon = pause_icon
        self._is_paused = False

        from .resource_monitor_strip import ResourceMonitorStrip

        self._resource_monitor_strip = ResourceMonitorStrip()

        toolbar_layout.addWidget(self.run_button)
        toolbar_layout.addWidget(self._resource_monitor_strip, 1)
        toolbar_layout.addStretch()
        
        layout.addWidget(self._toolbar)
        
        # --- Node Editor ---
        # DataInspector is passed to NodeGraphScene for inline viewing, 
        # but DataInspector is a singleton/global tool in MainWindow.
        # We need to access it. For now, we'll accept it as None or assume 
        # MainWindow handles binding if it's passed during init.
        # Actually, NodeGraphScene uses it for `create_dataset_node` logic sometimes? 
        # No, it uses it for viewing data.
        # Let's import it purely for typing or assume it's passed if needed.
        # Looking at NodeGraphScene init signature: `def __init__(self, registry, dataset_manager, data_inspector)`
        # We need access to the global DataInspector.
        
        # Solution: We will set `data_inspector` later or pass it in `__init__`.
        # For now, let's modify `__init__` to accept `data_inspector`.
        # I will patch `__init__` in the next tool call properly or just pass it now if I can refactor.
        # Since I am writing this file from scratch, I can add it to `__init__`.
        
        self.data_inspector = None # Will be set by property or passed
        
        # Placeholder for scene/view until data_inspector is set? 
        # No, we must construct them. Let's assume data_inspector is passed in `__init__`. Needs update.
        
        # For this step, I'll just write the file assuming data_inspector is passed.
        
        # --- Bottom Console ---
        self.console_container = QWidget()
        console_layout = QVBoxLayout(self.console_container)
        console_layout.setContentsMargins(0, 0, 0, 0)
        console_layout.setSpacing(0)

        self.console_toggle_btn = QPushButton("▼  Console")
        self.console_toggle_btn.setCheckable(True)
        self.console_toggle_btn.setChecked(True)
        self.console_toggle_btn.setStyleSheet("""
            QPushButton {
                text-align: left;
                padding: 4px 10px;
                background-color: #1a1a1a;
                border: none;
                border-top: 1px solid #242424;
                color: #666666;
                font-size: 11px;
                font-family: 'Segoe UI', sans-serif;
            }
            QPushButton:hover {
                background-color: #1e1e1e;
                color: #999999;
            }
            QPushButton:checked {
                color: #888888;
            }
        """)
        self.console_toggle_btn.toggled.connect(self._toggle_console)
        
        # Tab widget for multiple consoles
        self.console_tabs = QTabWidget()
        self.console_tabs.setMinimumHeight(80)  # Just enough to see the tab bar
        self.console_tabs.setTabPosition(QTabWidget.South)
        self.console_tabs.setStyleSheet("""
            QTabWidget::pane {
                border: none;
                border-top: 1px solid #2a2a2a;
                background-color: #141414;
            }
            QTabBar {
                background-color: #1a1a1a;
            }
            QTabBar::tab {
                background-color: transparent;
                color: #555555;
                padding: 4px 14px;
                margin-right: 1px;
                border: none;
                border-top: 2px solid transparent;
                font-size: 11px;
                font-family: 'Segoe UI', sans-serif;
            }
            QTabBar::tab:selected {
                color: #d4d4d4;
                border-top: 2px solid #4da6ff;
                background-color: #141414;
            }
            QTabBar::tab:hover:!selected {
                color: #aaaaaa;
                background-color: #1e1e1e;
            }
        """)
        
        # Keep track of created tabs
        self.console_instances = {}  # node_id -> ProfilerConsole widget
        
        # Create a default "Main" console for general logs
        self.main_console = ProfilerConsole()
        self.console_tabs.addTab(self.main_console, "Main")
        self.console_instances["main"] = self.main_console
        
        console_layout.addWidget(self.console_toggle_btn)  # Always at top of console panel
        console_layout.addWidget(self.console_tabs, 1)

        # --- Main Splitter: node view area (top) + console container (bottom) ---
        self._view_placeholder = QWidget()  # Temporary placeholder until the scene is ready

        self._main_splitter = QSplitter(Qt.Vertical)
        self._main_splitter.setHandleWidth(4)
        self._main_splitter.setStyleSheet("""
            QSplitter::handle:vertical {
                background-color: #2a2a2a;
                border-top: 1px solid #3a3a3a;
                height: 4px;
            }
            QSplitter::handle:vertical:hover {
                background-color: #007acc;
            }
        """)
        self._main_splitter.addWidget(self._view_placeholder)
        self._main_splitter.addWidget(self.console_container)
        # Default split: give canvas most space, console a reasonable default
        self._main_splitter.setSizes([700, 250])
        self._main_splitter.setCollapsible(0, False)  # Canvas cannot collapse
        self._main_splitter.setCollapsible(1, False)  # Console container cannot fully collapse
        #  The minimum height ensures the toggle button always stays visible
        self.console_container.setMinimumHeight(self.console_toggle_btn.sizeHint().height() + 2)

        layout.addWidget(self._main_splitter, 1)


    
    def initialize(self, data_inspector_ref):
        """Initialize the scene and view (backward compat — delegates to activate)."""
        self.activate(data_inspector_ref)

    # ------------------------------------------------------------------ Lifecycle
    def activate(self, data_inspector_ref=None) -> None:
        """Activate this tab — create or restore scene, executor, view.
        
        Called when the tab becomes the active/visible tab.
        If UNINITIALIZED: creates everything fresh.
        If DORMANT: restores from rich in-memory state.
        If already ACTIVE: no-op.
        """
        if self._lifecycle_state == TabLifecycleState.ACTIVE:
            return
        
        if data_inspector_ref is not None:
            self.data_inspector = data_inspector_ref
        
        logger.debug("Activating tab %s (state=%s)", self._tab_id[:8], self._lifecycle_state.name)
        
        if self._lifecycle_state == TabLifecycleState.UNINITIALIZED:
            self._activate_fresh()
        elif self._lifecycle_state == TabLifecycleState.DORMANT:
            self._activate_from_dormant()
        
        self._lifecycle_state = TabLifecycleState.ACTIVE
        
        # Resume resource monitor strips
        from .resource_monitor_strip import ResourceMonitorStrip
        for strip in self.findChildren(ResourceMonitorStrip):
            strip.resume()
        
        logger.debug("Tab %s is now ACTIVE", self._tab_id[:8])
    
    def _activate_fresh(self) -> None:
        """First-time activation — create all heavy objects."""
        from ..core.pipeline import PipelineExecutor
        from .node_editor import NodeGraphScene, NodeGraphView
        
        # Create heavy objects
        self.graph_manager = GraphManager()
        self.executor = PipelineExecutor(
            self.dataset_manager,
            self.registry,
            self.graph_manager,
            self.model_store,
        )
        self.thread_pool = QThreadPool()
        
        # Setup NN training callback
        self.executor._nn_training_callback = self._handle_nn_training
        
        # Create scene and view
        self.node_scene = NodeGraphScene(self.registry, self.dataset_manager, self.data_inspector)
        self.node_scene.set_undo_manager(self.undo_manager)
        self.node_scene._pipeline_tab = self

        # Resolve any deferred graph data (lazy from_dict)
        if self._deferred_graph_data is not None:
            from ..core.pipeline import GraphModel
            reg = self._deferred_graph_registry or self.registry
            try:
                graph_model = GraphModel.from_dict(self._deferred_graph_data, reg)
                self.node_scene.set_graph_model(graph_model)
            except Exception as exc:
                import logging
                logging.getLogger(__name__).warning("Failed to restore deferred graph: %s", exc)
            self._deferred_graph_data = None
            self._deferred_graph_registry = None
        elif self._dormant_graph_model is not None:
            self.node_scene.set_graph_model(self._dormant_graph_model)
            self._dormant_graph_model = None

        self.node_view = NodeGraphView(self.node_scene)

        self._insert_view_into_layout()
        self._connect_scene_signals()

    def _activate_from_dormant(self) -> None:
        """Restore from dormant state — reuse GraphModel from RAM."""
        from ..core.pipeline import PipelineExecutor
        from .node_editor import NodeGraphScene, NodeGraphView
        
        # Re-create executor and graph manager
        self.graph_manager = GraphManager()
        self.executor = PipelineExecutor(
            self.dataset_manager,
            self.registry,
            self.graph_manager,
            self.model_store,
        )
        self.executor._nn_training_callback = self._handle_nn_training
        self.thread_pool = QThreadPool()
        
        # Restore cached port values if available
        if self._dormant_port_values is not None:
            self.executor._current_port_values = self._dormant_port_values
            self._dormant_port_values = None
        
        # Re-create scene with the preserved GraphModel
        self.node_scene = NodeGraphScene(self.registry, self.dataset_manager, self.data_inspector)
        self.node_scene.set_undo_manager(self.undo_manager)
        self.node_scene._pipeline_tab = self
        
        # Restore the graph model (rich — kept alive in RAM)
        if self._dormant_graph_model is not None:
            self.node_scene.set_graph_model(self._dormant_graph_model)
            self._dormant_graph_model = None
        
        # Restore undo manager
        if self._dormant_undo_manager is not None:
            self.undo_manager = self._dormant_undo_manager
            self.node_scene.set_undo_manager(self.undo_manager)
            self._dormant_undo_manager = None
        
        self.node_view = NodeGraphView(self.node_scene)
        
        self._insert_view_into_layout()
        self._connect_scene_signals()
        
        # Restore view state (scroll position, zoom)
        if self._dormant_view_state is not None:
            vs = self._dormant_view_state
            try:
                from PySide6.QtGui import QTransform
                scale = vs.get('scale', 1.0)
                t = QTransform()
                t.scale(scale, scale)
                self.node_view.setTransform(t)
                # Defer scroll restoration to after layout
                h_scroll = vs.get('h_scroll', 0)
                v_scroll = vs.get('v_scroll', 0)
                QTimer.singleShot(0, lambda: self._restore_scroll(h_scroll, v_scroll))
            except Exception:
                pass
            self._dormant_view_state = None
        
        # Restore other state
        self._pipeline_executed = self._dormant_pipeline_executed
        self.last_model_artifacts = self._dormant_last_model_artifacts
        self._dormant_last_model_artifacts = None
        
        # Restore console visibility
        if not self._dormant_console_visible:
            self.console_tabs.hide()
            self.console_toggle_btn.setChecked(False)
            # Snap console container to just the toggle button height
            btn_h = self.console_toggle_btn.sizeHint().height() + 2
            total = sum(self._main_splitter.sizes())
            self._main_splitter.setSizes([total - btn_h, btn_h])
        elif hasattr(self, '_dormant_splitter_sizes') and self._dormant_splitter_sizes:
            self._main_splitter.setSizes(self._dormant_splitter_sizes)
            self._dormant_splitter_sizes = None
        
        # Restore console contents
        if self._dormant_console_contents:
            for node_id, text in self._dormant_console_contents.items():
                if node_id == "main":
                    if text:
                        self.main_console.append_text(text)
                else:
                    console = self._get_or_create_console_tab(node_id, f"Console: {node_id[:8]}")
                    console.append_text(text)
            self._dormant_console_contents = None
        
        logger.debug("Tab %s restored from dormant state", self._tab_id[:8])
    
    def _restore_scroll(self, h: int, v: int) -> None:
        """Restore scroll bar positions after layout settles."""
        if self.node_view:
            self.node_view.horizontalScrollBar().setValue(h)
            self.node_view.verticalScrollBar().setValue(v)
    
    def _insert_view_into_layout(self) -> None:
        """Insert the node view into the splitter (replacing the placeholder)."""
        sizes = self._main_splitter.sizes()
        self._view_placeholder.setParent(None)  # Remove placeholder from splitter
        self._main_splitter.insertWidget(0, self.node_view)
        if sizes and sizes[0] > 0:
            self._main_splitter.setSizes(sizes)
        else:
            self._main_splitter.setSizes([700, 250])
    
    def _connect_scene_signals(self) -> None:
        """Connect scene/view signals. Called on every activation."""
        self.node_scene.properties_changed.connect(self._handle_properties_changed)
        self.node_scene.connection_created.connect(self._handle_connection_created)
        self.node_scene.state_changed.connect(self._on_state_changed)
        
        # Proxy view signals so MainWindow doesn't need direct view access
        self.node_view.right_clicked.connect(self.view_right_clicked.emit)
        self.node_view.node_drop_requested.connect(self.view_node_drop_requested.emit)
        self.node_view.background_clicked.connect(self._clear_execution_outlines)
        self.node_view.background_clicked.connect(self.view_background_clicked.emit)
        
        # Ensure view is properly set up
        self.node_view.setFocusPolicy(Qt.StrongFocus)
        self.node_view.setMouseTracking(True)
    
    def deactivate(self) -> None:
        """Deactivate this tab — preserve state in RAM, tear down heavy objects.
        
        Called when the user switches away from this tab.
        The GraphModel is kept alive (not serialized) for instant reactivation.
        """
        if self._lifecycle_state != TabLifecycleState.ACTIVE:
            return
        
        if self.node_scene is None or self.node_view is None:
            return
        
        logger.debug("Deactivating tab %s", self._tab_id[:8])
        
        # --- Capture rich dormant state ---
        # Keep GraphModel alive in RAM (NOT serialized to dict)
        self._dormant_graph_model = self.node_scene.graph_model
        self._dormant_undo_manager = self.undo_manager
        self._dormant_pipeline_executed = self._pipeline_executed
        self._dormant_last_model_artifacts = self.last_model_artifacts
        self._dormant_console_visible = self.console_tabs.isVisible()
        self._dormant_splitter_sizes = self._main_splitter.sizes()
        
        # Capture view state for pixel-perfect restoration
        try:
            self._dormant_view_state = {
                'scale': self.node_view.transform().m11(),
                'h_scroll': self.node_view.horizontalScrollBar().value(),
                'v_scroll': self.node_view.verticalScrollBar().value(),
            }
        except Exception:
            self._dormant_view_state = None
        
        # Cache execution results (port values from last run)
        if self.executor and hasattr(self.executor, '_current_port_values'):
            self._dormant_port_values = self.executor._current_port_values
            # Also cache in the global memory cache
            from ..core.memory_cache import get_global_memory_cache
            cache = get_global_memory_cache()
            if cache and self._dormant_port_values:
                cache.cache_execution_results(self._tab_id, self._dormant_port_values)
        
        # Capture console text contents
        self._dormant_console_contents = {}
        for node_id, console in self.console_instances.items():
            text = console.toPlainText() if hasattr(console, 'toPlainText') else ""
            if text:
                self._dormant_console_contents[node_id] = text
        
        # --- Tear down heavy objects ---
        # Disconnect scene signals first to prevent stale callbacks during teardown
        if self.node_scene is not None:
            try:
                self.node_scene.properties_changed.disconnect(self._handle_properties_changed)
                self.node_scene.connection_created.disconnect(self._handle_connection_created)
                self.node_scene.state_changed.disconnect(self._on_state_changed)
            except (RuntimeError, TypeError):
                pass
        
        if self.node_view is not None:
            try:
                self.node_view.right_clicked.disconnect(self.view_right_clicked.emit)
                self.node_view.node_drop_requested.disconnect(self.view_node_drop_requested.emit)
                self.node_view.background_clicked.disconnect(self._clear_execution_outlines)
                self.node_view.background_clicked.disconnect(self.view_background_clicked.emit)
            except (RuntimeError, TypeError):
                pass
        
        # Remove view from layout first
        layout = self.layout()
        if self.node_view is not None:
            layout.removeWidget(self.node_view)
            self.node_view.setParent(None)
            self.node_view.deleteLater()
            self.node_view = None
        
        # Clear scene (releases QGraphicsItems)
        if self.node_scene is not None:
            self.node_scene.clear()
            self.node_scene.deleteLater()
            self.node_scene = None
        
        # Process pending events so all C++ objects are deleted 
        # before any deferred callbacks can fire
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance()
        if app:
            app.processEvents()
        
        # Release executor (frees sklearn dispatch table, port values reference)
        self.executor = None
        self.graph_manager = None
        self.thread_pool = None
        
        # Pause resource monitor strips
        from .resource_monitor_strip import ResourceMonitorStrip
        for strip in self.findChildren(ResourceMonitorStrip):
            strip.pause()
        
        self._lifecycle_state = TabLifecycleState.DORMANT
        logger.debug("Tab %s is now DORMANT (GraphModel alive in RAM)", self._tab_id[:8])
    
    def is_active(self) -> bool:
        """Check if this tab is currently active (scene and executor alive)."""
        return self._lifecycle_state == TabLifecycleState.ACTIVE
    
    def get_graph_model(self):
        """Get the graph model regardless of lifecycle state."""
        if self._lifecycle_state == TabLifecycleState.ACTIVE and self.node_scene:
            return self.node_scene.graph_model
        elif self._dormant_graph_model is not None:
            return self._dormant_graph_model
        elif self._deferred_graph_data is not None:
            # Materialise the model on demand (e.g. for autosave)
            from ..core.pipeline import GraphModel
            reg = self._deferred_graph_registry or self.registry
            return GraphModel.from_dict(self._deferred_graph_data, reg)
        return None

    def set_graph_model(self, graph_model) -> None:
        """Set the tab graph without forcing UI activation."""
        if self._lifecycle_state == TabLifecycleState.ACTIVE and self.node_scene:
            self.node_scene.set_graph_model(graph_model)
        else:
            self._dormant_graph_model = graph_model
            self._deferred_graph_data = None  # Clear any pending deferred data

    def set_raw_graph_data(self, data: dict, registry) -> None:
        """Store raw graph dict to defer GraphModel construction until activation.

        Call this instead of set_graph_model for tabs that are not yet active.
        GraphModel.from_dict is called lazily on first activate(), avoiding
        unnecessary object construction for pipelines the user may never open.
        """
        if self._lifecycle_state == TabLifecycleState.ACTIVE and self.node_scene:
            # Tab is already active — reconstruct immediately
            from ..core.pipeline import GraphModel
            graph_model = GraphModel.from_dict(data, registry)
            self.node_scene.set_graph_model(graph_model)
        else:
            self._deferred_graph_data = data
            self._deferred_graph_registry = registry
            self._dormant_graph_model = None  # Clear any previously stored model
    
    def get_graph_dict(self) -> Optional[dict]:
        """Get graph as dict for serialization (works in any state)."""
        # For deferred tabs return the raw dict directly — no need to materialise
        # a full GraphModel just to immediately re-serialise it.
        if self._deferred_graph_data is not None and self._lifecycle_state != TabLifecycleState.ACTIVE:
            return self._deferred_graph_data
        gm = self.get_graph_model()
        if gm:
            return gm.to_dict()
        return None
    
    def showEvent(self, event) -> None:
        """Handle tab becoming visible - ensure view is properly activated."""
        super().showEvent(event)
        # When tab becomes visible, ensure the view can receive focus and events
        if self.is_active() and self.node_view:
            QTimer.singleShot(0, lambda: self.node_view.setFocus() if self.node_view else None)
    
    def _on_state_changed(self) -> None:
        """Handle state change from node scene (undo/redo state updated)."""
        self.state_changed.emit()

    def _connect_signals(self) -> None:
        """Connect internal signals."""
        self.main_console.column_selected.connect(self._on_profiler_column_selected)

    def get_registry(self):
        return self.registry

    def _get_or_create_console_tab(self, node_id: str, title: str) -> ProfilerConsole:
        """Get existing console tab for a node or create a new one."""
        if node_id in self.console_instances:
            return self.console_instances[node_id]
            
        # Create new console
        console = ProfilerConsole()
        console.column_selected.connect(self._on_profiler_column_selected)
        
        # Add to tabs
        self.console_tabs.addTab(console, title)
        self.console_instances[node_id] = console
        
        return console

    def _get_or_create_debug_console(self) -> "ProfilerConsole":
        """Return the Debugging tab, creating it lazily on first error."""
        return self._get_or_create_console_tab("__debug__", "Debugging")

    def _show_debug_error(self, source: str, message: str, severity: str = "critical") -> None:
        """Append an error to the Debugging tab and make sure the console is open."""
        debug = self._get_or_create_debug_console()
        debug.append_error(source, message, severity=severity)
        self.console_tabs.setCurrentWidget(debug)
        # Auto-open the console panel if it is collapsed
        if not self.console_tabs.isVisible():
            self.console_toggle_btn.setChecked(True)

    def _reset_consoles(self) -> None:
        """Clear all consoles and remove extra tabs."""
        # Clear main console
        self.main_console.clear()

        # Remove all other tabs
        while self.console_tabs.count() > 1:
            self.console_tabs.removeTab(1)

        # Reset instances
        self.console_instances = {"main": self.main_console}

    def _toggle_console(self, checked: bool) -> None:
        btn_h = self.console_toggle_btn.sizeHint().height() + 2  # minimum visible height
        if checked:
            self.console_toggle_btn.setText("▼  Console")
            self.console_tabs.show()
            sizes = self._main_splitter.sizes()
            total = sum(sizes)
            # If it's currently at near-minimum, restore to a comfortable 250px
            if sizes[1] <= btn_h + 4:
                self._main_splitter.setSizes([max(total - 250, 200), 250])
        else:
            self.console_toggle_btn.setText("▶  Console")
            self.console_tabs.hide()
            # Snap the bottom panel to just the toggle button height — button stays visible
            sizes = self._main_splitter.sizes()
            total = sum(sizes)
            self._main_splitter.setSizes([total - btn_h, btn_h])
    
    def _handle_run_pause_click(self) -> None:
        """Handle run/pause button click - toggles between run and resume."""
        if self._is_paused:
            # Resume from pause
            self._resume_pipeline()
        else:
            # Start new pipeline run
            self.train_pipeline()
    
    def _resume_pipeline(self) -> None:
        """Resume pipeline execution from breakpoint.
        
        Deactivates the current breakpoint so it won't pause again,
        then reruns the pipeline. Like stepping over a breakpoint in VS Code.
        """
        if not self._is_paused:
            return
        
        # Get the breakpoint node and deactivate it
        pause_node_id = self.executor.get_pause_node_id()
        if pause_node_id:
            node = self.node_scene.graph_model.nodes.get(pause_node_id)
            if node and node.definition.type_name == "breakpoint":
                # Deactivate this breakpoint so it won't pause again
                node.properties["active"] = "false"
                
                # Update the visual state
                node_item = self.node_scene._node_items.get(pause_node_id)
                if node_item:
                    node_item.update()  # Refresh icon
                    node_item.refresh_inline_editors()  # Update toggle state
        
        # Clear pause state in executor
        self.executor.request_resume()
        self._is_paused = False
        
        # Update button back to play icon
        self.run_button.setIcon(self._play_icon)
        self.run_button.setToolTip("Run Pipeline")
        
        self.status_message.emit("Resuming pipeline...", False)
        
        # Re-run the pipeline - the breakpoint is now inactive so it will continue
        self.train_pipeline()

    def train_pipeline(self) -> None:
        """Execute the pipeline in this tab."""
        # Validation
        errors = self._collect_validation_errors()
        if errors:
            message = "\n".join(errors)
            self._show_debug_error("Missing Configuration", message, severity="warning")
            self.status_message.emit("Configuration incomplete — see Debugging tab", False)
            return

        self.run_button.setEnabled(False)
        self.training_started.emit()
        self.status_message.emit("Training...", False)
        
        self.status_message.emit("Training...", False)
        
        self._reset_consoles()
        self._pipeline_executed = False
        self.last_model_artifacts = None # Clear previous artifacts
        
        # Reset statuses
        for item in self.node_scene._node_items.values():
            item.update_status(NodeStatus.IDLE)
            
        worker = PipelineWorker(self.executor, self.node_scene.graph_model)
        worker.signals.progress.connect(lambda msg: self.status_message.emit(msg, False))
        worker.signals.progress_value.connect(self.progress_update.emit)
        worker.signals.node_started.connect(self._on_node_started)
        worker.signals.node_finished.connect(self._on_node_finished)
        worker.signals.finished.connect(self._on_pipeline_finished)
        worker.signals.error.connect(self._on_pipeline_error)
        
        self.thread_pool.start(worker)
        
        # Enter training mode for reduced UI updates
        pm = get_performance_manager()
        pm.enter_training_mode(intensity=0.5)
        
        # Slow down resource monitor during training to reduce UI repaints
        if hasattr(self, '_resource_monitor_strip'):
            self._resource_monitor_strip.set_training_mode(True)
        
        # Check for pause after starting
        QTimer.singleShot(500, self._check_for_pause)
    
    def _check_for_pause(self) -> None:
        """Check if pipeline execution is paused and update UI."""
        if self.executor and self.executor.is_paused():
            self._is_paused = True
            self.run_button.setIcon(self._pause_icon)
            self.run_button.setToolTip("Resume Pipeline")
            self.run_button.setEnabled(True)
            pause_node_id = self.executor.get_pause_node_id()
            if pause_node_id:
                self.status_message.emit(f"Pipeline paused at breakpoint", False)
                # Update the breakpoint node visual state
                node_item = self.node_scene._node_items.get(pause_node_id)
                if node_item:
                    node_item.update()
        elif not self.run_button.isEnabled():
            # Pipeline is still running, check again later
            QTimer.singleShot(500, self._check_for_pause)

    def _collect_validation_errors(self) -> List[str]:
        errors: List[str] = []
        
        # ML model nodes that require a target column to be selected
        ml_nodes_requiring_target = {
            "random_forest", "svm", "logistic_regression", "linear_regression",
            "gradient_boosting", "adaboost", "knn", "naive_bayes", "decision_tree",
            "xgboost", "lightgbm", "catboost", "neural_network"
        }
        
        for node in self.node_scene.graph_model.nodes.values():
            schema = PROPERTY_SCHEMAS.get(node.definition.type_name, {})
            for key, field in schema.items():
                if not field.required:
                    continue
                value = node.properties.get(key, "")
                value_str = "" if value is None else str(value).strip()
                default_str = (field.default or "").strip()
                placeholder_defaults = {"", "select", "choose"}
                is_placeholder_default = default_str.lower() in placeholder_defaults
                if value_str == "" or (field.options and is_placeholder_default and value_str.lower() == default_str.lower()):
                    errors.append(f"{node.definition.display_name}: {field.label} is required.")
            
            # Check for target_column in ML model nodes
            if node.definition.type_name in ml_nodes_requiring_target:
                target_col = node.properties.get("target_column", "")

                if not target_col or str(target_col).strip() == "":
                    errors.append(f"{node.definition.display_name}: Target Column is required.")
            
            # Feature Selection in selection mode requires target column
            if node.definition.type_name == "feature_selection":
                extraction_mode = node.properties.get("extraction_mode", "false") == "true"
                if not extraction_mode:
                    target_col = node.properties.get("target_column", "")
                    if not target_col or str(target_col).strip() == "":
                        errors.append(f"{node.definition.display_name}: Target Column is required in selection mode. Assign a target or switch to component extraction mode.")
            
            if node.definition.type_name == "data_balancer":
                method = (node.properties.get("method") or "none").lower()
                # If specific checks needed for balancer, add here
                pass
        

        return errors
    
    def _setup_nn_training_callback(self) -> None:
        """Setup the neural network training callback on the executor."""
        self.executor._nn_training_callback = self._handle_nn_training
    
    def _handle_nn_training(self, event: str, data: Dict[str, Any]) -> None:
        """Handle neural network training events (thread-safe).
        
        Args:
            event: One of 'start', 'progress', 'complete'
            data: Event-specific data
        """
        # Use QTimer to ensure UI updates happen on main thread
        # This prevents crashes when callback is called from worker thread
        def update_ui():
            try:
                if event == "start":
                    # Show minimal loading screen
                    total_epochs = data.get("total_epochs", 100)
                    if self._nn_loading_screen is None:
                        self._nn_loading_screen = NNLoadingScreen(self, total_epochs)
                    self._nn_loading_screen.show()
                    # Position in bottom-right of parent window
                    if self.parent():
                        parent_rect = self.parent().geometry()
                        x = parent_rect.right() - self._nn_loading_screen.width() - 20
                        y = parent_rect.bottom() - self._nn_loading_screen.height() - 60
                        self._nn_loading_screen.move(x, y)
                    
                elif event == "progress":
                    if self._nn_loading_screen:
                        epoch = data.get("epoch", 0)
                        eta = data.get("eta")
                        loss = data.get("loss")
                        accuracy = data.get("accuracy")
                        self._nn_loading_screen.update_progress(epoch, eta, loss, accuracy)
                    
                elif event == "complete":
                    if self._nn_loading_screen:
                        self._nn_loading_screen.set_complete(True)
                        # Clear reference after auto-close
                        QTimer.singleShot(2000, self._close_nn_loading_screen)
            except Exception as e:
                # Silently handle any UI update errors to prevent crashes
                logging.debug(f"NN loading screen update error: {e}")
        
        # Schedule UI update on main thread
        QTimer.singleShot(0, update_ui)
    
    def _on_training_cancelled(self) -> None:
        """Handle training cancellation."""
        # Note: Currently we can't actually cancel sklearn training mid-epoch
        # This is a placeholder for future implementation with proper threading
        self.status_message.emit("Training cancellation requested...", False)
    
    def _close_nn_loading_screen(self) -> None:
        """Close the neural network loading screen."""
        if self._nn_loading_screen:
            self._nn_loading_screen.close()
            self._nn_loading_screen = None

    def _on_node_started(self, node_id: str) -> None:
        item = self.node_scene._node_items.get(node_id)
        if item:
            item.update_status(NodeStatus.RUNNING)

    def _on_node_finished(self, node_id: str, success: bool) -> None:
        item = self.node_scene._node_items.get(node_id)
        if item:
            item.update_status(NodeStatus.SUCCESS if success else NodeStatus.ERROR)

        if not success:
            node = self.node_scene.graph_model.nodes.get(node_id)
            if node:
                msg = node.error_message or "An unexpected error occurred."
                self._show_debug_error(node.definition.display_name, msg, severity="critical")
            return

        # Handle console/profiler outputs
        node = self.node_scene.graph_model.nodes.get(node_id)
        if node and success:
            # Enter Data may receive and cache a schema during execution (for
            # example when an older graph is opened with its connections
            # already in place). Reflect the seeded fields without requiring
            # the user to disconnect or reopen the pipeline.
            if node.definition.type_name == "data_input" and item:
                item.refresh_inline_editors()
                self.node_scene.properties_changed.emit(node_id, dict(node.properties))

            console_tab = None
            
            # Check for console output in executor's current values
            if hasattr(self.executor, '_current_port_values'):
                
                # 1. Handle Profiler Findings (Structure)
                if node.definition.type_name == "data_profiler":
                    findings_key = (node_id, "findings")
                    findings_data = self.executor._current_port_values.get(findings_key)
                    if findings_data:
                        from ..core.data_profiler import ProfilerFindings
                        findings = ProfilerFindings.from_dict(findings_data)
                        
                        console_tab = self._get_or_create_console_tab(node_id, f"Profiler: {node.get_display_name()}")
                        console_tab.display_findings(findings)

                # 2. Handle Text Output (Statistics, Console, Log, Inspect, Profiler, SHAP)
                if node.definition.type_name in (
                    "console", "log", "inspect", "statistics", "correlation_analysis",
                    "distribution_analysis", "relationship_test", "data_profiler", "shap_explainer",
                ):
                    console_key = (node_id, "console_output")
                    console_output = self.executor._current_port_values.get(console_key)
                    

                    
                    if console_output:
                        if console_tab is None:
                            if node.definition.type_name == "shap_explainer":
                                title = f"SHAP: {node.get_display_name()}"
                            else:
                                title = f"{node.definition.display_name}: {node.get_display_name()}"
                            console_tab = self._get_or_create_console_tab(node_id, title)

                        console_tab.append_text(console_output)
            
            # Switch to the updated tab
            if console_tab:
                self.console_tabs.setCurrentWidget(console_tab)
            
            # Check for model output to enable saving
            if hasattr(self.executor, '_current_port_values'):
                model_key = (node_id, "model")
                if model_key in self.executor._current_port_values:
                    artifacts = self.executor._current_port_values[model_key]
                    # Verify if it has payload structure (simple check)
                    if isinstance(artifacts, dict) and "model_payload" in artifacts:
                        self.last_model_artifacts = artifacts
                        self.save_model_requested.emit()

    def _on_pipeline_finished(self, outcome: Any) -> None:
        self.run_button.setEnabled(True)
        self.training_finished.emit()
        self._pipeline_executed = True
        
        # Exit training mode to restore normal UI performance
        pm = get_performance_manager()
        pm.exit_training_mode()
        
        # Restore resource monitor to normal update rate
        if hasattr(self, '_resource_monitor_strip'):
            self._resource_monitor_strip.set_training_mode(False)
        
        # Check if paused (breakpoint hit)
        if self.executor.is_paused():
            self._is_paused = True
            self.run_button.setIcon(self._pause_icon)
            self.run_button.setToolTip("Resume Pipeline")
            pause_node_id = self.executor.get_pause_node_id()
            if pause_node_id:
                self.status_message.emit(f"Pipeline paused at breakpoint", False)
                # Update the breakpoint node visual (mark as paused)
                node_item = self.node_scene._node_items.get(pause_node_id)
                if node_item:
                    node_item.update()
            return
        
        # Check if outcome message indicates a pause (backup check)
        if not outcome.success and "paused at breakpoint" in outcome.message.lower():
            self._is_paused = True
            self.run_button.setIcon(self._pause_icon)
            self.run_button.setToolTip("Resume Pipeline")
            self.status_message.emit("Pipeline paused at breakpoint", False)
            return
        
        if outcome.success:
            self.status_message.emit("Training completed successfully", True)
            # Apply property updates from tuner so algorithm node UI reflects tuned values
            if getattr(outcome, "property_updates", None) and self.node_scene:
                graph = self.node_scene.graph_model
                for node_id, props in outcome.property_updates.items():
                    node = graph.nodes.get(node_id)
                    if node is None:
                        continue
                    for key, value in props.items():
                        if key in node.properties:
                            node.properties[key] = value
                    self.node_scene.properties_changed.emit(node_id, dict(node.properties))
                    # Refresh inline editors (sliders, etc.) so they show the new values
                    node_item = self.node_scene._node_items.get(node_id)
                    if node_item and hasattr(node_item, "refresh_inline_editors"):
                        node_item.refresh_inline_editors()
            # If Render Node ran, update Chart Renderer tab and focus it (defer so main thread sees updates)
            if self.graph_manager:
                gm = self.graph_manager
                def emit_charts_ready():
                    if gm is None:
                        return
                    per_node = gm.get_render_graph_ids_per_node()
                    if per_node:
                        self.charts_ready.emit(per_node)
                    gm._last_render_graph_ids.clear()
                QTimer.singleShot(0, emit_charts_ready)
        else:
            self.status_message.emit("Pipeline failed — see Debugging tab", False)
            # If no specific node captured the error (e.g. cycle detection, pre-run failures),
            # surface it in the Debugging tab. Node-level errors are already shown via
            # _on_node_finished, so only handle the pipeline-wide case here.
            if not getattr(outcome, "failed_node_id", None):
                self._show_debug_error("Pipeline", outcome.message, severity="warning")
        
        # If we had metrics/artifacts, they would be in results
        # We can emit them if needed for a shared metrics panel if one existed
        # But now we only use console.

    def _on_pipeline_error(self, error: str) -> None:
        self.run_button.setEnabled(True)
        self.training_finished.emit()

        # Exit training mode to restore normal UI performance
        pm = get_performance_manager()
        pm.exit_training_mode()

        # error is the full traceback string from the worker — extract the last meaningful line
        lines = [l.strip() for l in error.strip().split("\n") if l.strip()]
        # Strip exception-type prefix (e.g. "ValueError: ") to get a plain message
        raw = lines[-1] if lines else "An internal error occurred."
        msg = raw.split(": ", 1)[-1] if ": " in raw else raw
        self._show_debug_error("Pipeline", msg, severity="critical")
        self.status_message.emit("Pipeline error — see Debugging tab", False)

    def _clear_execution_outlines(self) -> None:
        if self._pipeline_executed:
            self.node_scene.clear_status_colors()
            self._pipeline_executed = False

    def _handle_properties_changed(self, node_id: str, properties: dict) -> None:
        # Forward or handle logic for dynamic ports/graphs
        pass # The logic for updating graphs/ports is mainly in MainWindow, 
             # but strictly speaking it operates on the scene/graph manager.
             # We should move that logic HERE to keep tabs independent.
        
        # Copied logic from MainWindow._handle_properties_changed:
        node = self.node_scene.graph_model.nodes.get(node_id)
        if not node:
            return
            
        if node.definition.supports_dynamic_outputs:
            # Avoid disconnecting breakpoint nodes when toggling active/inactive.
            # Breakpoint ports only need refresh when num_ports changes, which is
            # already handled in the node editor's property change logic.
            if node.definition.type_name != "breakpoint":
                self.node_scene._save_state()
                node_item = self.node_scene._node_items.get(node_id)
                if node_item:
                    node_item.refresh_ports()
                
        if node.definition.type_name == "linear_regression":
             node_item = self.node_scene._node_items.get(node_id)
             if node_item:
                 node_item.update()

        # Graph updates
        viz_node_types = [
            "histogram", "scatter_plot", "feature_distribution", "correlation_heatmap", "box_plot", "line_plot",
            "roc_curve", "pr_curve", "confusion_matrix", "residual_plot", "prediction_vs_actual",
        ]
        
        if node.definition.type_name in viz_node_types:
             graphs_to_update = self.graph_manager.get_graphs_by_node(node_id)
             if graphs_to_update:
                 for graph_id in graphs_to_update:
                      if graph_id in self.graph_manager._widget_data:
                          widget_data = self.graph_manager._widget_data[graph_id]
                          widget_type = widget_data.get("type")
                          widget_data["properties"] = dict(properties)
                          
                          if "title" in properties:
                              widget_data["title"] = properties["title"]
                              meta = self.graph_manager.get_metadata(graph_id)
                              if meta:
                                  meta.title = properties["title"]
                                  
                          if widget_type == "feature_distribution" and "bins" in properties:
                              widget_data["bins"] = int(properties.get("bins", 30))
                          
                          self.graph_manager._graphs[graph_id] = None # Invalidate
                 
                 # Update visualization window if open
                 from .visualization_window import update_visualization_window
                 for graph_id in graphs_to_update:
                     update_visualization_window(self.graph_manager, graph_id)

    def _handle_connection_created(self, connection) -> None:
        """Handle connection creation for auto-config, feature router, and hyperparameter tuner."""
        target_node = self.node_scene.graph_model.nodes.get(connection.target_node)
        if not target_node:
            return

        schema_input_nodes = {"manual_input", "data_input"}
        if target_node.definition.type_name in schema_input_nodes and connection.target_port == "schema":
            self._auto_config_manual_input(connection, target_node)
        elif target_node.definition.type_name == "extract":
            # The user may wire Extract -> Manual Input before attaching the
            # saved model. Revisit existing downstream schema connections so
            # either connection order produces the same immediate editor setup.
            for downstream in self.node_scene.graph_model.connections:
                if downstream.source_node != target_node.node_id or downstream.source_port != "metadata":
                    continue
                input_node = self.node_scene.graph_model.nodes.get(downstream.target_node)
                if input_node and input_node.definition.type_name in schema_input_nodes and downstream.target_port == "schema":
                    self._auto_config_manual_input(downstream, input_node)
        
        # Handle hyperparameter_tuner (existing logic)
        if target_node.definition.type_name == "hyperparameter_tuner":
            # Refresh inline editors if needed
            pass
        
        # Handle auto-config for preprocessing nodes
        self._auto_config_on_connect(connection, target_node)

    def _auto_config_manual_input(self, connection, target_node) -> None:
        """Populate schema-aware input fields from cached metadata or a saved model chain."""
        from ..core.data_input import cache_schema_and_seed_input
        from ..core.manual_input import normalise_manual_schema

        schema_source = None
        cached = getattr(self.executor, "_current_port_values", {}) or {}
        schema_source = cached.get((connection.source_node, connection.source_port))

        source_node = self.node_scene.graph_model.nodes.get(connection.source_node)
        model_node = source_node if source_node and source_node.definition.type_name == "saved_model_ref" else None
        if source_node and source_node.definition.type_name == "extract":
            for upstream in self.node_scene.graph_model.connections:
                if upstream.target_node != source_node.node_id or upstream.target_port != "input":
                    continue
                candidate = self.node_scene.graph_model.nodes.get(upstream.source_node)
                if candidate and candidate.definition.type_name == "saved_model_ref":
                    model_node = candidate
                    break

        if schema_source is None and model_node is not None:
            model_id = model_node.properties.get("model_id")
            if model_id:
                try:
                    meta = self.model_store.load_metadata(model_id)
                    feature_schema = [
                        {
                            "name": spec.name,
                            "kind": spec.kind,
                            "dtype": spec.dtype,
                            "options": spec.options,
                        }
                        for spec in meta.feature_schema
                    ]
                    # Imported/legacy models may predate persisted feature
                    # schemas. sklearn estimators often still retain their
                    # original column names, which are safe to use as a basic
                    # editor schema.
                    if not feature_schema:
                        bundle = self.model_store.load_model_bundle(model_id)
                        estimator = bundle.get("estimator")
                        names = getattr(estimator, "feature_names_in_", None)
                        if names is not None:
                            feature_schema = [
                                {"name": str(name), "kind": "string", "dtype": "object", "options": []}
                                for name in names
                            ]
                    target_column = None
                    if meta.dataset_id:
                        dataset_ref = self.dataset_manager.get_dataset(meta.dataset_id)
                        if dataset_ref:
                            target_column = dataset_ref.target_column
                    schema_source = {
                        "feature_schema": feature_schema,
                        "target_column": target_column,
                    }
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Could not prefill manual input schema: %s", exc)

        if schema_source is None:
            return
        try:
            schema = normalise_manual_schema(schema_source)
        except ValueError as exc:
            logger.debug("Connected manual input schema was not usable: %s", exc)
            return
        if not schema:
            return
        if target_node.definition.type_name == "data_input":
            cache_schema_and_seed_input(target_node.properties, schema)
        else:
            import json

            target_node.properties["schema"] = json.dumps(schema)
        node_item = self.node_scene._node_items.get(target_node.node_id)
        if node_item:
            node_item.refresh_inline_editors()
        self.node_scene.state_changed.emit()
    
    def _auto_config_on_connect(self, connection, target_node) -> None:
        """Auto-populate column selection for preprocessing nodes on connection.
        
        When connecting to feature_scaling, categorical_encoding, or drop_columns,
        read the source payload's 'columns' list and auto-fill the target's columns property.
        Respects user override - if user has edited columns, don't overwrite.
        """
        # Nodes that support auto-config for columns
        AUTO_CONFIG_NODES = {"feature_scaling", "categorical_encoding", "drop_columns", "select_columns"}
        
        if target_node.definition.type_name not in AUTO_CONFIG_NODES:
            return
        
        # Check if user has overridden columns (don't auto-fill if so)
        if target_node.properties.get("columns_user_override") == "true":
            return
        
        columns_list = None
        
        # 1) Try to pull columns directly from Feature Router properties (no pipeline run needed)
        source_node = self.node_scene.graph_model.nodes.get(connection.source_node)
        if source_node and source_node.definition.type_name == "feature_router":
            feature_groups_json = source_node.properties.get("_feature_groups", "")
            if feature_groups_json:
                try:
                    import json
                    feature_groups = json.loads(feature_groups_json)
                    columns_list = feature_groups.get(connection.source_port)
                except (json.JSONDecodeError, TypeError):
                    columns_list = None
        
        # 2) Fall back to cached payload from last pipeline run
        if columns_list is None:
            if not hasattr(self.executor, '_current_port_values') or not self.executor._current_port_values:
                # No cached payload available - can't auto-fill
                return
            
            source_key = (connection.source_node, connection.source_port)
            source_payload = self.executor._current_port_values.get(source_key)
            
            if source_payload is None:
                return
            
            # Check if payload has 'columns' list (from Feature Router or similar)
            if isinstance(source_payload, dict):
                columns_list = source_payload.get("columns")
        
        if not columns_list or not isinstance(columns_list, list):
            return
        
        # Auto-fill the columns property
        columns_str = ", ".join(columns_list)
        target_node.properties["columns"] = columns_str
        target_node.properties["columns_auto_applied"] = "true"
        
        # Refresh the node's inline editors to show the auto-filled value
        node_item = self.node_scene._node_items.get(connection.target_node)
        if node_item:
            node_item.refresh_inline_editors()
        
        # Emit state changed for undo/redo
        self.node_scene.state_changed.emit()

    def refresh_feature_router_ports(self, node_id: str) -> tuple[bool, str]:
        """Refresh Feature Router ports by fetching data from connected profiler/dataset.
        
        Called when user clicks the Refresh button on a Feature Router node.
        Returns (True, "") if successful, (False, error_message) otherwise.
        """
        import json
        import pandas as pd
        
        graph = self.node_scene.graph_model
        target_node = graph.nodes.get(node_id)
        if not target_node or target_node.definition.type_name != "feature_router":
            return False, "Invalid node"
        
        df = None
        target_col = None
        insights_dict = None
        has_dataframe_connection = False
        has_insights_connection = False
        
        # Find connections to the Feature Router's inputs
        for conn in graph.connections:
            if conn.target_node == node_id:
                if conn.target_port == "dataframe":
                    has_dataframe_connection = True
                    df, target_col = self._trace_upstream_for_dataframe(conn.source_node)
                elif conn.target_port == "insights":
                    has_insights_connection = True
                    insights_dict = self._get_profiler_insights(conn.source_node)
        
        # Check for missing connections
        if not has_dataframe_connection and not has_insights_connection:
            return False, "No connections found. Connect Route Columns to Profile Dataset or Load Dataset."
        
        if not has_dataframe_connection:
            return False, "Missing dataframe connection. Connect a Data Profiler's 'dataframe' output or a Dataset node."
        
        # Need at least a dataframe to infer types
        if df is None or not isinstance(df, pd.DataFrame):
            return False, "No dataset found. Connect a Dataset node to the Data Profiler's input first."
        
        if df.empty:
            return False, "Dataset is empty. Select a dataset with data in the Dataset node."
        
        # Infer column types using the executor's helper
        column_types = self.executor._infer_column_types(df, target_col, insights_dict)
        
        # Group columns by type
        groups = {
            "numerical": [],
            "categorical": [],
            "boolean": [],
            "datetime": [],
            "id_like": [],
        }
        
        for col, col_type in column_types.items():
            if col_type in groups:
                groups[col_type].append(col)
        
        # Store in node properties for dynamic port generation
        target_node.properties["_feature_groups"] = json.dumps(groups)
        
        # Refresh the node item to update ports
        node_item = self.node_scene._node_items.get(node_id)
        if node_item:
            node_item._update_size()
            node_item._update_size_from_editors()
            node_item._update_ports()
            node_item.update()
        
        # Emit state changed
        self.node_scene.state_changed.emit()
        return True, ""
    
    def _trace_upstream_for_dataframe(self, node_id: str, visited: set = None):
        """Trace upstream from a node to find and load the source dataset.
        
        Returns (DataFrame, target_column) or (None, None) if not found.
        """
        import pandas as pd
        
        if visited is None:
            visited = set()
        
        if node_id in visited:
            return None, None
        visited.add(node_id)
        
        graph = self.node_scene.graph_model
        node = graph.nodes.get(node_id)
        if not node:
            return None, None
        
        # If this is a dataset node, load directly from datasets manager
        if node.definition.type_name == "dataset":
            dataset_id = node.properties.get("dataset_id")
            if dataset_id and hasattr(self.executor, 'datasets'):
                ref = self.executor.datasets.get_dataset(dataset_id)
                if ref and ref.dataframe is not None:
                    target_col = node.properties.get("target_column") or None
                    return ref.dataframe.copy(), target_col
            return None, None
        
        # If this is a data profiler, it passes through data - trace its input
        if node.definition.type_name == "data_profiler":
            for conn in graph.connections:
                if conn.target_node == node_id and conn.target_port == "dataframe":
                    return self._trace_upstream_for_dataframe(conn.source_node, visited)
        
        # For other nodes that pass through dataframes, trace their dataframe input
        passthrough_nodes = {"missing_values", "missing_value_handler", "outlier_treatment", 
                            "feature_scaling", "categorical_encoding", "train_test_split",
                            "statistics", "correlation_analysis", "distribution_analysis", "relationship_test",
                            "console", "save_dataset"}
        if node.definition.type_name in passthrough_nodes:
            for conn in graph.connections:
                if conn.target_node == node_id and conn.target_port == "dataframe":
                    return self._trace_upstream_for_dataframe(conn.source_node, visited)
        
        return None, None
    
    def _get_profiler_insights(self, profiler_node_id: str):
        """Get profiler insights from cached values or run profiler on upstream data.
        
        Returns insights dict or None.
        """
        # First try to get from cached pipeline values
        if hasattr(self.executor, '_current_port_values') and self.executor._current_port_values:
            source_key = (profiler_node_id, "findings")
            cached = self.executor._current_port_values.get(source_key)
            if cached:
                return cached
        
        # If not cached, try to run profiler on upstream data
        graph = self.node_scene.graph_model
        profiler_node = graph.nodes.get(profiler_node_id)
        if not profiler_node or profiler_node.definition.type_name != "data_profiler":
            return None
        
        # Trace upstream to get the dataframe
        for conn in graph.connections:
            if conn.target_node == profiler_node_id and conn.target_port == "dataframe":
                df, target_col = self._trace_upstream_for_dataframe(conn.source_node)
                if df is not None:
                    # Run profiler to get insights
                    return self._run_quick_profiler(df, target_col)
        
        return None
    
    def _run_quick_profiler(self, df, target_col):
        """Run a quick profiler analysis to get column type insights.
        
        Returns insights dict with findings list.
        """
        from ..core.data_profiler import DataProfiler
        try:
            rules_path = default_config_dir() / "profiler_rules.json"
            
            profiler = DataProfiler(
                rules_path=rules_path if rules_path.exists() else None,
                target_column=target_col
            )
            
            findings = profiler.profile(df)
            return findings.to_dict()
        except Exception:
            return None

    def get_upstream_columns_for_node(self, node_id: str) -> List[str]:
        """Get the list of column names available at this node's dataframe input.
        
        Uses cached port values from last run when available; otherwise propagates
        schema (e.g. after Drop Columns, downstream nodes see only remaining columns).
        """
        import json
        graph = self.node_scene.graph_model
        dataframe_ports = ["dataframe", "data", "input", "train", "test", "df"]
        
        # Find connection that feeds this node's dataframe input
        for conn in graph.connections:
            if conn.target_node != node_id:
                continue
            if not any(p in conn.target_port.lower() for p in dataframe_ports):
                continue
            source_node_id = conn.source_node
            source_port = conn.source_port
            
            # 1) Prefer cached payload from last pipeline run
            if hasattr(self.executor, "_current_port_values") and self.executor._current_port_values:
                key = (source_node_id, source_port)
                payload = self.executor._current_port_values.get(key)
                if payload is not None and isinstance(payload, dict):
                    cols = payload.get("columns")
                    if isinstance(cols, list) and cols:
                        return cols
                    data = payload.get("data")
                    if data is not None and hasattr(data, "columns"):
                        return list(data.columns)
            
            # 2) Schema propagation (no run required)
            result = self._get_output_columns_via_schema(source_node_id, source_port, set())
            if result is not None:
                return result
        
        return []

    def _get_output_columns_via_schema(self, node_id: str, port_name: str, visited: set) -> Optional[List[str]]:
        """Compute output columns for (node_id, port_name) by propagating schema through the graph."""
        import json
        if node_id in visited:
            return None
        visited.add(node_id)
        graph = self.node_scene.graph_model
        node = graph.nodes.get(node_id)
        if not node:
            return None
        typ = node.definition.type_name
        
        def upstream_columns(nid: str, port: str) -> Optional[List[str]]:
            for c in graph.connections:
                if c.target_node == nid and c.target_port == port:
                    return self._get_output_columns_via_schema(c.source_node, c.source_port, visited)
            return None
        
        # Dataset: columns from loaded dataframe
        if typ == "dataset":
            dataset_id = node.properties.get("dataset_id")
            if dataset_id and hasattr(self.executor, "datasets"):
                ref = self.executor.datasets.get_dataset(dataset_id)
                if ref and ref.dataframe is not None:
                    return list(ref.dataframe.columns)
            return None
        
        # Drop Columns: input columns minus columns to drop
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
        
        # Select Columns: columns to keep (intersection with input), or all input if empty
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
        
        # Feature Router: output is one group (numerical, categorical, etc.)
        if typ == "feature_router":
            raw = node.properties.get("_feature_groups", "")
            if not raw:
                return []
            try:
                groups = json.loads(raw)
                return list(groups.get(port_name, []))
            except (json.JSONDecodeError, TypeError):
                return []
        
        # Passthrough nodes: same columns as upstream
        passthrough = {
            "data_profiler", "missing_values", "missing_value_handler", "outlier_treatment",
            "feature_scaling", "categorical_encoding", "train_test_split",
            "statistics", "correlation_analysis", "distribution_analysis", "relationship_test",
            "console", "save_dataset", "combine_datasets",
            "group_by", "breakpoint",
        }
        if typ in passthrough:
            return upstream_columns(node_id, "dataframe")
            
        # Create Column: appends a new column
        if typ == "create_column":
            inp = upstream_columns(node_id, "dataframe")
            if inp is None:
                return None
            new_col = (node.properties.get("column_name") or "").strip()
            if new_col and new_col not in inp:
                return inp + [new_col]
            return inp
        
        # Aggregate: output is group-by columns + aggregated target column
        if typ == "aggregate":
            inp = upstream_columns(node_id, "dataframe")
            if inp is None:
                return None
            target_col = (node.properties.get("target_column") or "").strip()
            output_name = (node.properties.get("output_column_name") or "").strip()
            if not output_name:
                output_name = target_col  # default: keep original name
            
            # Find group-by columns from the upstream Group By node
            group_cols = []
            for c in graph.connections:
                if c.target_node == node_id and c.target_port == "dataframe":
                    src = graph.nodes.get(c.source_node)
                    if src and src.definition.type_name == "group_by":
                        try:
                            group_cols = json.loads(
                                src.properties.get("group_by_columns", "[]")
                            )
                        except (json.JSONDecodeError, TypeError):
                            group_cols = []
                    break
            
            # Remove target col from group cols (same logic as execution)
            group_cols = [c for c in group_cols if c != target_col]
            
            result_cols = list(group_cols)
            if output_name:
                result_cols.append(output_name)
            return result_cols if result_cols else None
        
        # Generic fallback: assume node passes columns through
        # (better than returning None which falls all the way back to raw dataset)
        for c in graph.connections:
            if c.target_node == node_id:
                if any(p in c.target_port.lower() for p in
                       ["dataframe", "data", "input", "train", "test", "df"]):
                    result = self._get_output_columns_via_schema(
                        c.source_node, c.source_port, visited
                    )
                    if result is not None:
                        return result
        
        return None

    def _on_profiler_column_selected(self, column_name: str) -> None:
        # Signal to main window to focus data inspector
        pass 
