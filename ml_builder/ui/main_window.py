from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import numpy as np

from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QAction, QIcon
from pathlib import Path
from PySide6.QtWidgets import QApplication, QDockWidget, QInputDialog, QMainWindow, QMessageBox, QSizePolicy, QSplitter, QTabWidget, QTabBar, QVBoxLayout, QWidget, QFileDialog, QStatusBar, QLabel, QPushButton, QDialog, QHBoxLayout, QProgressBar, QListWidget, QListWidgetItem
from PySide6.QtCore import QSize
from PySide6.QtCore import QThreadPool
from ..core.worker import PipelineWorker
from ..core.nodes import NodeStatus

from ..core.dataset_manager import DatasetManager
from ..core.graph_manager import GraphManager
from ..core.config_manager import ConfigManager
from ..core.model_store import ModelStore
from ..core.nodes import NodeDefinition, NodeInstance, build_default_registry
from ..core.pipeline import PipelineExecutor
from .dialogs import select_dataset_file, ArchivedItemsDialog
from .node_editor import NodeGraphScene, NodeGraphView
from PySide6.QtCore import QPointF
from .widgets import (
    DataInspector,
    DatasetPanel,
    NodePalette,
    SavedModelsPanel,
    PROPERTY_SCHEMAS,
)
from .profiler_console import ProfilerConsole
from .metrics_window import MetricsPanel
from .settings_panel import SettingsPanel
from .themes import get_theme, get_default_theme


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Aurora ML Builder")
        # Comfortable default size without overwhelming the editor
        self.resize(1500, 950)
        self.setMinimumSize(1200, 820)
        
        # Enable dock nesting for better space utilization
        self.setDockNestingEnabled(True)

        self.config_manager = ConfigManager()
        
        # Load and apply theme
        self._apply_theme()
        self.dataset_manager = DatasetManager()
        self.registry = build_default_registry()
        self.model_store = ModelStore(Path(__file__).resolve().parents[2] / "saved_models")
        self.graph_manager = GraphManager()
        self.data_inspector = DataInspector()  # Create before node_scene for inline editors
        self.node_scene = NodeGraphScene(self.registry, self.dataset_manager, self.data_inspector)
        self.node_view = NodeGraphView(self.node_scene)
        self.thread_pool = QThreadPool()
        
        # Create metrics panel
        self.metrics_panel = MetricsPanel(self)
        
        # Pipeline container with node editor and minimizable palette
        self.pipeline_container = QWidget()
        pipeline_layout = QVBoxLayout(self.pipeline_container)
        pipeline_layout.setContentsMargins(0, 0, 0, 0)
        pipeline_layout.setSpacing(0)
        
        # Run button toolbar at top
        run_toolbar = QWidget()
        run_toolbar_layout = QHBoxLayout(run_toolbar)
        run_toolbar_layout.setContentsMargins(8, 8, 8, 8)
        run_toolbar_layout.setSpacing(8)
        
        # Load play icon
        play_icon_path = Path(__file__).parent / "icons" / "play.svg"
        play_icon = QIcon(str(play_icon_path)) if play_icon_path.exists() else QIcon()
        
        self.run_button = QPushButton()
        self.run_button.setIcon(play_icon)
        self.run_button.setIconSize(QSize(14, 14))
        self.run_button.setToolTip("Run Pipeline")
        self.run_button.setStyleSheet("""
            QPushButton {
                background-color: #007acc;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 6px;
                min-width: 28px;
                min-height: 28px;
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
        # Remove focus policy to prevent focus outline
        self.run_button.setFocusPolicy(Qt.NoFocus)
        self.run_button.clicked.connect(self._handle_train)
        run_toolbar_layout.addWidget(self.run_button)
        run_toolbar_layout.addStretch()
        
        pipeline_layout.addWidget(run_toolbar)
        
        # Node editor view
        pipeline_layout.addWidget(self.node_view, 1)  # Takes most space
        
        # Console at bottom (replaces Node Palette)
        self.console_collapsible = QWidget()
        console_collapsible_layout = QVBoxLayout(self.console_collapsible)
        console_collapsible_layout.setContentsMargins(0, 0, 0, 0)
        console_collapsible_layout.setSpacing(0)
        
        # Collapse button
        self.console_toggle_btn = QPushButton("▼ Console")
        self.console_toggle_btn.setCheckable(True)
        self.console_toggle_btn.setChecked(True)  # Start expanded
        self.console_toggle_btn.setStyleSheet("""
            QPushButton {
                text-align: left;
                padding: 5px 10px;
                background-color: #2d2d30;
                border: none;
                border-top: 1px solid #3e3e42;
            }
            QPushButton:hover {
                background-color: #3e3e42;
            }
        """)
        self.console_toggle_btn.toggled.connect(self._toggle_console)
        console_collapsible_layout.addWidget(self.console_toggle_btn)
        
        # Profiler Console widget (can be extended for other uses in the future)
        self.profiler_console = ProfilerConsole()
        self.profiler_console.column_selected.connect(self._on_profiler_column_selected)
        self.profiler_console.setMaximumHeight(300)  # Limit height
        console_collapsible_layout.addWidget(self.profiler_console)
        
        pipeline_layout.addWidget(self.console_collapsible)

        self.dataset_panel = DatasetPanel()
        self.saved_models_panel = SavedModelsPanel(self.model_store)
        
        # Create settings panel (will be added as a closable tab)
        self.settings_panel = SettingsPanel(self.config_manager, self)
        self.settings_panel.settings_changed.connect(self._on_settings_changed)
        self._settings_tab_index = -1  # Track settings tab index
        
        # Create tab widget for main views
        self.tab_widget = QTabWidget()
        self.tab_widget.setTabsClosable(True)  # Enable close buttons (we'll control visibility)
        self.tab_widget.tabCloseRequested.connect(self._on_tab_close_requested)
        
        # Load close icon for tab buttons
        close_icon_path = Path(__file__).parent / "icons" / "close.svg"
        self.close_icon = QIcon(str(close_icon_path)) if close_icon_path.exists() else QIcon()
        
        # Customize tab close buttons with custom icon
        self._customize_tab_close_buttons()
        
        # Add permanent tabs (not closable)
        self.tab_widget.addTab(self.pipeline_container, "Pipeline")
        self.tab_widget.addTab(self.data_inspector, "Data Inspector")
        self.tab_widget.addTab(self.metrics_panel, "Training Results")
        # Customize close buttons for initial tabs
        QTimer.singleShot(0, self._customize_tab_close_buttons)
        
        # Connect tab change signal to hide/show panels
        self.tab_widget.currentChanged.connect(self._on_tab_changed)
        
        # Hide all close buttons by default
        # We'll show them on hover for Settings tab only
        QTimer.singleShot(0, self._hide_all_tab_close_buttons)
        
        # Install event filter on tab bar to detect hover
        tab_bar = self.tab_widget.tabBar()
        tab_bar.installEventFilter(self)
        tab_bar.setMouseTracking(True)  # Enable mouse tracking for hover detection
        
        # Settings tab will be added when opened (closable on hover)
        
        self.setCentralWidget(self.tab_widget)
        self._selected_node_id: Optional[str] = None
        self._last_model_artifacts: Optional[Dict[str, Any]] = None
        self._current_project_path: Optional[Path] = None

        self.executor = PipelineExecutor(self.dataset_manager, self.registry, self.graph_manager)

        # Initialize undo/redo manager
        from .undo_manager import UndoManager
        self.undo_manager = UndoManager()
        self.node_scene.set_undo_manager(self.undo_manager)
        
        # Track if pipeline has been executed (to show green outlines until click)
        self._pipeline_executed = False

        self._create_actions()
        self._create_menus()
        self._create_docks()
        self._create_status_bar()
        self._connect_signals()
        
        # Connect device selection to executor
        self.metrics_panel.device_changed.connect(self.executor.set_device)
        
        # Connect background click to clear execution outlines
        self.node_view.background_clicked.connect(self._clear_execution_outlines)
        
        # Initialize autosave timer
        self._autosave_timer = QTimer(self)
        self._autosave_timer.timeout.connect(self._autosave_project)
        self._update_autosave_timer()

        # Auto-load last project
        last_project = self.config_manager.get_last_opened_project()
        if last_project and Path(last_project).exists():
            self._open_project(Path(last_project))
        
        # Defer refresh operations until after window is shown for faster startup
        QTimer.singleShot(0, self._refresh_dataset_views)
    
    def _toggle_console(self, checked: bool) -> None:
        """Toggle the bottom console visibility."""
        if checked:
            self.console_toggle_btn.setText("▼ Console")
            self.profiler_console.show()
        else:
            self.console_toggle_btn.setText("▶ Console")
            self.profiler_console.hide()
    
    def _show_popup_palette(self, pos: QPointF) -> None:
        """Show popup node palette on middle-click."""
        from .palette_popup import NodePalettePopup
        
        popup = NodePalettePopup(self.registry, self)
        
        def handle_node_activation(type_name: str) -> None:
            # Special handling for dummy Blender-style node
            if type_name == "__dummy_random_forest__":
                from .node_editor import BlenderStyleNodeItem
                dummy_node = BlenderStyleNodeItem(pos)
                self.node_scene.addItem(dummy_node)
                popup.close()
                return
            
            self._add_node_from_palette(type_name, position=pos)
            popup.close()
        
        popup.node_activated.connect(handle_node_activation)
        
        # Convert scene position to global screen position
        view_pos = self.node_view.mapFromScene(pos)
        global_pos = self.node_view.mapToGlobal(view_pos)
        popup.move(global_pos)
        popup.show()
        popup.focus_search()

    # ------------------------------------------------------------------ UI setup
    def _create_actions(self) -> None:
        self.import_action = QAction("Import Dataset", self)
        self.import_action.setShortcut("Ctrl+O")
        self.import_action.triggered.connect(self._handle_import)

        self.train_action = QAction("Train Pipeline", self)
        self.train_action.setShortcut("Ctrl+Enter")
        self.train_action.triggered.connect(self._handle_train)

        self.delete_action = QAction("Delete Selection", self)
        self.delete_action.setShortcut("Del")
        self.delete_action.triggered.connect(self.node_scene.delete_selected)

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

        self.demo_action = QAction("Load Phase 1 Demo", self)
        self.demo_action.setShortcut("Ctrl+D")
        self.demo_action.triggered.connect(self._load_phase1_demo)

        self.export_code_action = QAction("Export to Python Code...", self)
        self.export_code_action.setShortcut("Ctrl+E")
        self.export_code_action.triggered.connect(self._handle_export_code)

        self.undo_action = QAction("Undo", self)
        self.undo_action.setShortcut("Ctrl+Z")
        self.undo_action.triggered.connect(self._handle_undo)

        self.redo_action = QAction("Redo", self)
        self.redo_action.setShortcut("Ctrl+Y")
        self.redo_action.triggered.connect(self._handle_redo)

        self.settings_action = QAction("Settings...", self)
        self.settings_action = QAction("Settings...", self)
        self.settings_action.triggered.connect(self._handle_settings)

        self.archived_datasets_action = QAction("Archived Datasets...", self)
        self.archived_datasets_action.triggered.connect(self._handle_archived_datasets)

        self.archived_models_action = QAction("Archived Models...", self)
        self.archived_models_action.triggered.connect(self._handle_archived_models)

    def _create_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        file_menu.addAction(self.open_project_action)
        file_menu.addSeparator()
        file_menu.addAction(self.save_project_action)
        file_menu.addAction(self.save_project_as_action)
        file_menu.addSeparator()
        file_menu.addAction(self.export_code_action)
        file_menu.addSeparator()
        file_menu.addAction(self.import_action)
        file_menu.addSeparator()
        file_menu.addAction(self.import_action)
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
        edit_menu.addSeparator()
        edit_menu.addAction(self.delete_action)

        window_menu = self.menuBar().addMenu("&Window")
        window_menu.addAction("Show Datasets Panel", lambda: self.dataset_dock.show())
        window_menu.addAction("Show Saved Models Panel", lambda: self.models_dock.show())
        # Properties panel removed - properties are now inline on nodes
        window_menu.addSeparator()
        window_menu.addAction("Open Visualization Window", self._open_visualization_window_manual)

        pipeline_menu = self.menuBar().addMenu("&Pipeline")
        pipeline_menu.addAction(self.train_action)
        pipeline_menu.addAction(self.save_model_action)
        pipeline_menu.addSeparator()
        pipeline_menu.addAction(self.demo_action)

        settings_menu = self.menuBar().addMenu("&Settings")
        settings_menu.addAction(self.settings_action)

    def _create_docks(self) -> None:
        # Left side docks
        dataset_dock = QDockWidget("Datasets", self)
        dataset_dock.setWidget(self.dataset_panel)
        dataset_dock.setMinimumWidth(220)
        dataset_dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable |
            QDockWidget.DockWidgetFeature.DockWidgetFloatable |
            QDockWidget.DockWidgetFeature.DockWidgetClosable
        )
        self.addDockWidget(Qt.LeftDockWidgetArea, dataset_dock)
        self.dataset_dock = dataset_dock

        models_dock = QDockWidget("Saved Models", self)
        models_dock.setWidget(self.saved_models_panel)
        models_dock.setMinimumWidth(220)
        models_dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable |
            QDockWidget.DockWidgetFeature.DockWidgetFloatable |
            QDockWidget.DockWidgetFeature.DockWidgetClosable
        )
        self.addDockWidget(Qt.LeftDockWidgetArea, models_dock)
        self.models_dock = models_dock
        

        # Defer saved models refresh until after window is shown for faster startup
        QTimer.singleShot(0, self.saved_models_panel.refresh_models)
    
    def _connect_dock_visibility_signals(self) -> None:
        """Connect dock visibility changes to update menu checkboxes."""
        if hasattr(self, 'dataset_dock') and hasattr(self, 'datasets_toggle'):
            self.dataset_dock.visibilityChanged.connect(self.datasets_toggle.setChecked)
        if hasattr(self, 'models_dock') and hasattr(self, 'models_toggle'):
            self.models_dock.visibilityChanged.connect(self.models_toggle.setChecked)
    
    def _create_status_bar(self) -> None:
        """Create status bar with double-clickable training status."""
        self.status_bar = QStatusBar(self)
        self.setStatusBar(self.status_bar)
        
        # Training status label (double-clickable)
        self.training_status_label = QLabel("Ready")
        self.training_status_label.setStyleSheet("""
            QLabel {
                padding: 5px 10px;
                background-color: #2d2d30;
                border: 1px solid #3e3e42;
                border-radius: 3px;
            }
            QLabel:hover {
                background-color: #3e3e42;
                border-color: #007acc;
            }
        """)
        self.training_status_label.setCursor(Qt.PointingHandCursor)
        self.training_status_label.mouseDoubleClickEvent = self._on_status_double_click
        self.status_bar.addPermanentWidget(self.training_status_label)
        
        # Default status message
        self.status_bar.showMessage("Ready")
    
    def _update_training_status(self, message: str, completed: bool = False) -> None:
        """Update the training status label."""
        self.training_status_label.setText(message)
        if completed:
            self.training_status_label.setStyleSheet("""
                QLabel {
                    padding: 5px 10px;
                    background-color: #1e7e34;
                    border: 1px solid #2ea043;
                    border-radius: 3px;
                    color: #ffffff;
                }
                QLabel:hover {
                    background-color: #2ea043;
                    border-color: #3fc653;
                }
            """)
        else:
            self.training_status_label.setStyleSheet("""
                QLabel {
                    padding: 5px 10px;
                    background-color: #2d2d30;
                    border: 1px solid #3e3e42;
                    border-radius: 3px;
                }
                QLabel:hover {
                    background-color: #3e3e42;
                    border-color: #007acc;
                }
            """)
    
    def _on_status_double_click(self, event) -> None:
        """Handle double-click on status label to open metrics tab."""
        # Refresh metrics if they exist
        self.metrics_panel.refresh_metrics()
        # Switch to metrics dock
        self._show_tab("Training Results")
    
    def _open_visualization_window_manual(self) -> None:
        """Manually open the visualization window (for testing/debugging)."""
        try:
            from .visualization_window import get_or_create_visualization_window
            graphs = self.graph_manager.list_graphs()
            if not graphs:
                QMessageBox.information(
                    self,
                    "No Graphs",
                    "No graphs available to display.\n\n"
                    "Please run a pipeline that generates visualizations first."
                )
                return
            
            # Get or create window
            window = get_or_create_visualization_window(self.graph_manager, self)
            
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
    
    def _toggle_properties_dock(self) -> None:
        """Toggle Properties dock visibility - removed, properties are now inline."""
        pass
    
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
        self.dataset_panel.dataset_double_clicked.connect(self._create_dataset_node)
        self.dataset_panel.dataset_deleted.connect(self._delete_dataset)
        self.dataset_panel.dataset_archived.connect(self._archive_dataset)
        self.data_inspector.dataset_double_clicked.connect(self._create_dataset_node)
        self.data_inspector.target_column_dropped.connect(self._handle_target_override)
        self.data_inspector.problem_type_changed.connect(self._handle_problem_choice)
        self.data_inspector.target_suggestions_requested.connect(self._handle_target_suggestions)
        # Node palette is now only in right-click popup, not bottom panel
        self.node_view.right_clicked.connect(self._show_popup_palette)
        self.node_scene.node_selected.connect(self._handle_selection_changed)
        self.node_view.node_drop_requested.connect(self._handle_node_drop)
        # Connect inline property changes from nodes
        self.node_scene.properties_changed.connect(self._handle_properties_changed)
        self.node_scene.generate_graph_requested.connect(self._handle_generate_graph)
        self.saved_models_panel.model_double_clicked.connect(self._create_saved_model_node)
        self.node_scene.generate_pipeline_requested.connect(self._handle_generate_default_pipeline)
        self.metrics_panel.save_model_requested.connect(self._handle_save_model)
        
        # Connect connection creation to refresh hyperparameter_tuner properties
        self.node_scene.connection_created.connect(self._handle_connection_created_for_hyperparameter)
        
        # Connect undo/redo state changes
        self.node_scene.state_changed.connect(self._update_undo_redo_actions)
        
        # Initialize undo/redo action states
        self._update_undo_redo_actions()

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

    def _create_dataset_node(self, dataset_id: str, position: Optional[QPointF] = None) -> None:
        definition = self.registry.get("dataset")
        if not definition:
            return
        dataset = self.dataset_manager.get_dataset(dataset_id)
        if not dataset:
            return
        target_column = dataset.target_column or dataset.dataframe.columns[-1]
        props = self._default_properties("dataset")
        props.update({"dataset_id": dataset_id, "target_column": target_column})
        drop_position = position or self.node_view.mapToScene(self.node_view.viewport().rect().center())
        instance = self.node_scene.create_node(
            definition,
            drop_position,
            properties=props,
        )
        # Properties are now inline on nodes, no need to show panel

    def _add_node_from_palette(self, type_name: str, position: Optional[QPointF] = None) -> None:
        definition: Optional[NodeDefinition] = self.registry.get(type_name)
        if not definition:
            return
        pos = position or self.node_view.mapToScene(self.node_view.viewport().rect().center())
        props = self._default_properties(type_name)
        node = self.node_scene.create_node(definition, pos, props)
        # Properties are now inline on nodes, no need to show panel

    def _create_saved_model_node(self, model_id: str, position: Optional[QPointF] = None) -> None:
        definition = self.registry.get("saved_model_ref")
        if not definition:
            return
        try:
            meta = self.model_store.load_metadata(model_id)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Model not found", f"Could not load model: {exc}")
            return
        props = self._default_properties("saved_model_ref")
        props.update({"model_id": model_id, "model_name": meta.name})
        drop_position = position or self.node_view.mapToScene(self.node_view.viewport().rect().center())
        instance = self.node_scene.create_node(
            definition,
            drop_position,
            properties=props,
        )
        # Properties are now inline on nodes, no need to show panel

    def _handle_connection_created_for_hyperparameter(self, connection) -> None:
        """Handle connection creation to auto-update hyperparameter_tuner model_type."""
        # Check if the target node is a hyperparameter_tuner
        target_node = self.node_scene.graph_model.nodes.get(connection.target_node)
        if target_node and target_node.definition.type_name == "hyperparameter_tuner":
            # Refresh inline editors if this node is currently selected
            if self._selected_node_id == connection.target_node:
                node_item = self.node_scene._node_items.get(connection.target_node)
                if node_item:
                    node_item.refresh_inline_editors()
    
    def _handle_selection_changed(self, node_id: Optional[str]) -> None:
        self._selected_node_id = node_id
        # Properties are now inline on nodes, no panel needed

    def _handle_properties_changed(self, node_id: str, properties: dict) -> None:
        """Handle property changes, refreshing ports for nodes with dynamic outputs."""
        node = self.node_scene.graph_model.nodes.get(node_id)
        if not node:
            return
        
        # Save state before property changes (especially for dynamic outputs)
        if node.definition.supports_dynamic_outputs:
            self.node_scene._save_state()
            
        # Refresh ports for nodes with dynamic outputs
        if node.definition.supports_dynamic_outputs:
            node_item = self.node_scene._node_items.get(node_id)
            if node_item:
                node_item.refresh_ports()
        
        # Update node display name if it has dynamic naming (e.g., linear regression based on degree)
        if node.definition.type_name == "linear_regression":
            node_item = self.node_scene._node_items.get(node_id)
            if node_item:
                node_item.update()  # Trigger repaint with new display name
        
        # Check if this is a visualization node - if so, update existing graphs
        viz_node_types = [
            "scatter_plot", "roc_curve", "pr_curve", "confusion_matrix_plot",
            "feature_distribution", "correlation_heatmap", "loss_curve"
        ]
        
        if node.definition.type_name in viz_node_types:
            # Update widget_data for any existing graphs from this node
            graphs_to_update = self.graph_manager.get_graphs_by_node(node_id)
            
            if graphs_to_update:
                # Update widget_data with new properties for all graphs from this node
                for graph_id in graphs_to_update:
                    if graph_id in self.graph_manager._widget_data:
                        widget_data = self.graph_manager._widget_data[graph_id]
                        widget_type = widget_data.get("type")
                        
                        # Update properties in widget_data
                        widget_data["properties"] = dict(properties)
                        
                        # Update property-dependent values
                        if "title" in properties:
                            widget_data["title"] = properties["title"]
                            # Update metadata title too
                            meta = self.graph_manager.get_metadata(graph_id)
                            if meta:
                                meta.title = properties["title"]
                        
                        # Update specific properties that affect data
                        if widget_type == "feature_distribution" and "bins" in properties:
                            widget_data["bins"] = int(properties.get("bins", 30))
                        
                        # Invalidate existing widget so it will be recreated with new properties
                        self.graph_manager._graphs[graph_id] = None
                
                # Update visualization window if open
                from .visualization_window import update_visualization_window
                for graph_id in graphs_to_update:
                    update_visualization_window(self.graph_manager, graph_id)


    def _handle_train(self) -> None:
        self._last_model_artifacts = None
        self._update_save_model_action()
        errors = self._collect_validation_errors()
        if errors:
            message = "Please complete the required settings before training:\n\n" + "\n".join(errors)
            QMessageBox.warning(self, "Missing configuration", message)
            self._update_training_status("Waiting for required inputs", False)
            return

        self._update_training_status("Training...", False)
        
        # Reset node statuses
        for item in self.node_scene._node_items.values():
            item.update_status(NodeStatus.IDLE)
        
        # Mark that pipeline execution is starting
        self._pipeline_executed = False
            
        # Disable train action and run button during training
        self.train_action.setEnabled(False)
        self.run_button.setEnabled(False)
        
        worker = PipelineWorker(self.executor, self.node_scene.graph_model)
        worker.signals.progress.connect(lambda msg: self._update_training_status(msg, False))
        worker.signals.progress_value.connect(self.metrics_panel.set_progress)
        worker.signals.node_started.connect(self._on_node_started)
        worker.signals.node_finished.connect(self._on_node_finished)
        worker.signals.finished.connect(self._on_pipeline_finished)
        worker.signals.error.connect(self._on_pipeline_error)
        
        self.thread_pool.start(worker)

    def _on_node_started(self, node_id: str) -> None:
        item = self.node_scene._node_items.get(node_id)
        if item:
            item.update_status(NodeStatus.RUNNING)

    def _on_node_finished(self, node_id: str, success: bool) -> None:
        item = self.node_scene._node_items.get(node_id)
        if item:
            item.update_status(NodeStatus.SUCCESS if success else NodeStatus.ERROR)
        
        # Check if this is a profiler or console node
        node = self.node_scene.graph_model.nodes.get(node_id)
        if node and success:
            if hasattr(self.executor, '_current_port_values'):
                if node.definition.type_name == "data_profiler":
                    # Get findings from executor's port values
                    findings_key = (node_id, "findings")
                    findings_data = self.executor._current_port_values.get(findings_key)
                    if findings_data:
                        from ..core.data_profiler import ProfilerFindings
                        findings = ProfilerFindings.from_dict(findings_data)
                        self.profiler_console.display_findings(findings)
                elif node.definition.type_name == "console":
                    # Get console output
                    console_key = (node_id, "console_output")
                    console_output = self.executor._current_port_values.get(console_key)
                    if console_output:
                        self.profiler_console.append_text(console_output)
    
    def _on_profiler_column_selected(self, column_name: str) -> None:
        """Handle column selection from profiler console - highlight in Data Inspector."""
        # Switch to Data Inspector tab
        for i in range(self.tab_widget.count()):
            if self.tab_widget.widget(i) == self.data_inspector:
                self.tab_widget.setCurrentIndex(i)
                break
        
        # TODO: Implement column highlighting in Data Inspector when a profiler finding column is selected
    
    def _clear_execution_outlines(self) -> None:
        """Clear execution outlines (green/red) from all nodes when clicking on background."""
        if self._pipeline_executed:
            for item in self.node_scene._node_items.values():
                # Clear execution-related statuses (SUCCESS, ERROR, RUNNING) back to IDLE
                if item.instance.status in (NodeStatus.SUCCESS, NodeStatus.ERROR, NodeStatus.RUNNING):
                    item.update_status(NodeStatus.IDLE)
            self._pipeline_executed = False

    def _on_pipeline_finished(self, outcome) -> None:
        self.train_action.setEnabled(True)
        self.run_button.setEnabled(True)
        self.metrics_panel.reset_progress()
        
        # Mark that pipeline execution completed - nodes will stay green until user clicks
        self._pipeline_executed = True
        
        # Refresh dataset views in case any datasets were saved during pipeline execution
        self._refresh_dataset_views()
        
        # Check for newly generated graphs and open visualization window
        try:
            from .visualization_window import open_visualization_window
            graphs = self.graph_manager.list_graphs()
            if graphs:
                # Get the most recently created graph
                latest_graph = max(graphs, key=lambda g: g.timestamp)
                print(f"Pipeline finished - opening visualization window for graph: {latest_graph.graph_id[:8]}...")
                open_visualization_window(self.graph_manager, latest_graph.graph_id, self)
        except Exception as e:
            import traceback
            print(f"Warning: Could not open visualization window after pipeline: {e}")
            traceback.print_exc()
        
        if outcome.success:
            self._update_training_status("Training completed successfully - Double-click to view results", True)
            if outcome.metrics or outcome.all_metrics:
                self.metrics_panel.show_metrics(outcome.metrics, outcome.all_metrics)
                # Switch to results tab
                self.tab_widget.setCurrentWidget(self.metrics_panel)
        else:
            self._update_training_status(f"Training failed: {outcome.message} - Double-click to view details", True)
            if outcome.metrics or outcome.all_metrics:
                self.metrics_panel.show_metrics(outcome.metrics, outcome.all_metrics)
                # Switch to results tab
                self.tab_widget.setCurrentWidget(self.metrics_panel)
        
        self._last_model_artifacts = outcome.artifacts
        self._update_save_model_action()
        
        if not outcome.success:
            QMessageBox.warning(self, "Pipeline warning", outcome.message)

    def _on_pipeline_error(self, error_msg: str) -> None:
        self.train_action.setEnabled(True)
        self.run_button.setEnabled(True)
        self._update_training_status(f"Error: {error_msg} - Double-click to view details", True)
        self.metrics_panel.reset_progress()
        self.metrics_panel.show_status(f"Error: {error_msg}")
        QMessageBox.critical(self, "Pipeline Error", error_msg)
    
    def _handle_generate_default_pipeline(self, dataset_node_id: str) -> None:
        """Generate a default ML pipeline based on Data Inspector configuration for a dataset node."""
        # Get the dataset node
        dataset_node = self.node_scene.graph_model.nodes.get(dataset_node_id)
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
        for item in self.node_scene.items():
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
            return self.node_scene.create_node(definition, QPointF(x, y), props)
        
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
            self.node_scene.connect_nodes(dataset_node_id, "dataframe", split_node.node_id, "dataframe")
            # Split -> Model
            self.node_scene.connect_nodes(split_node.node_id, "train", model_node.node_id, "train")
            self.node_scene.connect_nodes(split_node.node_id, "test", model_node.node_id, "test")
            # Model -> Metrics
            self.node_scene.connect_nodes(model_node.node_id, "model", metrics_node.node_id, "model")
            self.node_scene.connect_nodes(split_node.node_id, "test", metrics_node.node_id, "test_data")
            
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
        node = self.node_scene.graph_model.nodes.get(node_id)
        if not node:
            QMessageBox.warning(self, "Error", "Node not found")
            return
        
        # Check if it's a visualization node
        viz_node_types = [
            "scatter_plot", "roc_curve", "pr_curve", "confusion_matrix_plot",
            "feature_distribution", "correlation_heatmap", "loss_curve"
        ]
        if node.definition.type_name not in viz_node_types:
            QMessageBox.warning(self, "Error", "This node does not generate graphs")
            return
        
        try:
            # Get topological order and execute all dependencies first
            ordered_nodes = self.executor._topological_sort(self.node_scene.graph_model)
            
            # Find the position of our target node
            if node_id not in ordered_nodes:
                QMessageBox.warning(self, "Error", "Node is not part of a valid pipeline")
                return
            
            target_index = ordered_nodes.index(node_id)
            dependencies = ordered_nodes[:target_index + 1]
            
            # Execute all dependencies
            port_values: Dict[tuple, Any] = {}
            for dep_node_id in dependencies:
                dep_node = self.node_scene.graph_model.nodes[dep_node_id]
                inputs = self.executor._collect_inputs(self.node_scene.graph_model, port_values, dep_node_id)
                result = self.executor._execute_node(dep_node, inputs, self.node_scene.graph_model)
                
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

    def _handle_open_project_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Open Project Folder")
        if not folder:
            return
        self._open_project(Path(folder))

    def _open_project(self, folder: Path) -> None:
        self._current_project_path = folder
        self.config_manager.set_last_opened_project(str(folder))
        self._update_window_title()

        pipeline_file = folder / "pipeline.json"
        if pipeline_file.exists():
            try:
                graph = self.graph_manager.load_pipeline(str(pipeline_file), self.registry)
                self.node_scene.set_graph_model(graph)
                self._update_training_status(f"Project loaded: {folder.name}", False)
            except Exception as exc:  # noqa: BLE001
                QMessageBox.critical(self, "Error", f"Could not load pipeline: {exc}")
        else:
            # New project in this folder
            self.node_scene.clear()
            self._update_training_status(f"New project created: {folder.name}", False)

    def _handle_save_project(self) -> None:
        if not self._current_project_path:
            self._handle_save_project_as()
            return
        
        try:
            pipeline_file = self._current_project_path / "pipeline.json"
            self.graph_manager.save_pipeline(self.node_scene.graph_model, str(pipeline_file))
            self._update_training_status(f"Project saved: {self._current_project_path.name}", False)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Error", f"Could not save project: {exc}")

    def _handle_save_project_as(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Save Project As")
        if not folder:
            return
        
        self._current_project_path = Path(folder)
        self.config_manager.set_last_opened_project(str(folder))
        self._update_window_title()
        self._handle_save_project()
    
    def _handle_undo(self) -> None:
        """Handle undo operation."""
        if self.undo_manager.can_undo():
            if self.undo_manager.undo(self.node_scene.graph_model, self.registry):
                # Rebuild scene from restored graph model
                self.node_scene.set_graph_model(self.node_scene.graph_model)
                # Update undo/redo action states
                self._update_undo_redo_actions()
    
    def _handle_redo(self) -> None:
        """Handle redo operation."""
        if self.undo_manager.can_redo():
            if self.undo_manager.redo(self.node_scene.graph_model, self.registry):
                # Rebuild scene from restored graph model
                self.node_scene.set_graph_model(self.node_scene.graph_model)
                # Update undo/redo action states
                self._update_undo_redo_actions()
    
    def _update_undo_redo_actions(self) -> None:
        """Update undo/redo action enabled states."""
        self.undo_action.setEnabled(self.undo_manager.can_undo())
        self.redo_action.setEnabled(self.undo_manager.can_redo())
    
    def _handle_export_code(self) -> None:
        """Export pipeline to Python code."""
        if not self.node_scene.graph_model.nodes:
            QMessageBox.warning(self, "No Pipeline", "Please create a pipeline before exporting.")
            return
        
        # Determine save location
        if self._current_project_path:
            default_path = self._current_project_path / "pipeline_code.py"
        else:
            default_path = Path.home() / "pipeline_code.py"
        
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Pipeline to Python Code",
            str(default_path),
            "Python Files (*.py);;All Files (*)"
        )
        
        if not file_path:
            return
        
        try:
            from ..core.code_generator import PipelineCodeGenerator
            
            generator = PipelineCodeGenerator(
                self.node_scene.graph_model,
                self.dataset_manager
            )
            code = generator.generate()
            
            # Write to file
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(code)
            
            QMessageBox.information(
                self,
                "Export Successful",
                f"Pipeline code exported successfully to:\n{file_path}\n\n"
                "You can now use this code independently."
            )
        except Exception as e:  # noqa: BLE001
            import traceback
            QMessageBox.critical(
                self,
                "Export Error",
                f"Failed to export pipeline code:\n{str(e)}\n\n{traceback.format_exc()}"
            )

    def _update_window_title(self) -> None:
        title = "Aurora ML Builder"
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

    def _handle_archived_datasets(self) -> None:
        """Open dialog to manage archived datasets."""
        archived = self.dataset_manager.list_archived_datasets()
        
        def restore_cb(did: str):
            self.dataset_manager.restore_dataset(did)
            self._refresh_dataset_views()
            
        def delete_cb(did: str):
            self.dataset_manager.remove_dataset(did)
            # No need to refresh main view as item was already archived/hidden
        
        dialog = ArchivedItemsDialog(
            "Archived Datasets",
            archived,
            lambda d: f"{d.name} ({d.shape_text})",
            lambda d: d.dataset_id,
            restore_cb,
            delete_cb,
            self
        )
        dialog.exec()

    def _handle_archived_models(self) -> None:
        """Open dialog to manage archived models."""
        archived = self.model_store.list_archived_models()
        
        def restore_cb(mid: str):
            self.model_store.restore_model(mid)
            self.saved_models_panel.refresh_models()
            
        def delete_cb(mid: str):
            self.model_store.delete_model(mid)
            # No need to refresh main panel
            
        dialog = ArchivedItemsDialog(
            "Archived Models",
            archived,
            lambda m: f"{m.name} ({m.algorithm})",
            lambda m: m.model_id,
            restore_cb,
            delete_cb,
            self
        )
        dialog.exec()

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
        for node in self.node_scene.graph_model.nodes.values():
            if node.definition.type_name == "dataset" and node.properties.get("dataset_id") == dataset_id:
                node.properties["target_column"] = column
                affected_nodes.append(node.node_id)
        self.dataset_manager.analyze_problem_type(dataset_id)
        if self._selected_node_id in affected_nodes:
            active_node = self.node_scene.graph_model.nodes.get(self._selected_node_id)  # type: ignore[arg-type]
            if active_node:
                # Refresh inline editors for the selected node
                node_item = self.node_scene._node_items.get(self._selected_node_id)
                if node_item:
                    node_item.refresh_inline_editors()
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
        dialog.setWindowTitle("Select Target Feature")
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

    def _collect_validation_errors(self) -> list[str]:
        errors: list[str] = []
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
            if node.definition.type_name == "data_balancer":
                method = (node.properties.get("method") or "none").lower()
                if method == "constant":
                    fill = node.properties.get("fill_value", "")
                    if fill is None or str(fill).strip() == "":
                        errors.append(f"{node.definition.display_name}: Fill Value is required for constant strategy.")
            if node.definition.type_name == "dataset":
                dataset_id = node.properties.get("dataset_id", "")
                if dataset_id is None or str(dataset_id).strip() == "":
                    errors.append(
                        f"{node.definition.display_name}: Please assign a dataset via the Data Inspector or dataset panel."
                    )
        return errors

    def _handle_save_model(self) -> None:
        payload_container = self._last_model_artifacts or {}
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
            meta =             self.model_store.save_model(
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
        payload = None
        if self._last_model_artifacts and isinstance(self._last_model_artifacts, dict):
            payload = self._last_model_artifacts.get("model_payload")
        enabled = payload is not None
        self.save_model_action.setEnabled(enabled)
        self.metrics_panel.set_save_button_enabled(enabled)

    def _load_phase1_demo(self) -> None:
        """Load a comprehensive demo workflow showcasing all Phase 1 features."""
        # Ask user if they want to clear existing nodes
        reply = QMessageBox.question(
            self,
            "Load Phase 1 Demo",
            "This will create a demo workflow showcasing all Phase 1 features.\n\nClear existing nodes?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel
        )
        
        if reply == QMessageBox.StandardButton.Cancel:
            return
        
        # Clear existing nodes if requested
        if reply == QMessageBox.StandardButton.Yes:
            self.node_scene.clear()
            self.node_scene.graph_model = self.node_scene.graph_model.__class__()
            self.node_scene._node_items.clear()
            self.node_scene._connection_items.clear()
        
        # Create a sample dataset for the demo
        try:
            # Generate sample data
            np.random.seed(42)
            n_samples = 100
            data = {
                'age': np.random.randint(18, 80, n_samples),
                'income': np.random.normal(50000, 15000, n_samples),
                'credit_score': np.random.randint(300, 850, n_samples),
                'purchases': np.random.randint(0, 50, n_samples),
                'target': np.random.choice(['Low', 'Medium', 'High'], n_samples)
            }
            df = pd.DataFrame(data)
            
            # Save to a temporary CSV file
            import tempfile
            temp_dir = Path(tempfile.gettempdir())
            demo_csv = temp_dir / "phase1_demo_dataset.csv"
            df.to_csv(demo_csv, index=False)
            
            # Load dataset into dataset manager
            dataset_ref = self.dataset_manager.load_dataset(demo_csv)
            dataset_ref.target_column = "target"
            dataset_ref.problem_type = "classification"
            self.dataset_manager.analyze_problem_type(dataset_ref.dataset_id)
            
            # Refresh dataset views
            self._refresh_dataset_views(dataset_ref.dataset_id)
            
        except Exception as e:
            QMessageBox.critical(self, "Demo Setup Error", f"Failed to create demo dataset: {e}")
            return
        
        # Helper function to create and position nodes
        def create_node_at(type_name: str, x: float, y: float, properties: Optional[Dict[str, str]] = None) -> NodeInstance:
            definition = self.registry.get(type_name)
            if not definition:
                raise ValueError(f"Node type '{type_name}' not found")
            props = self._default_properties(type_name)
            if properties:
                props.update(properties)
            return self.node_scene.create_node(definition, QPointF(x, y), props)
        
        try:
            # Calculate center of view
            view_center = self.node_view.mapToScene(self.node_view.viewport().rect().center())
            start_x = view_center.x() - 400
            start_y = view_center.y() - 200
            spacing_x = 280
            spacing_y = 150
            
            # Row 1: Dataset and Initial Processing
            dataset_node = create_node_at("dataset", start_x, start_y, {
                "dataset_id": dataset_ref.dataset_id,
                "target_column": "target"
            })
            
            cleaner_node = create_node_at("data_cleaner", start_x + spacing_x, start_y, {
                "strategy": "auto"
            })
            
            split_node = create_node_at("train_test_split", start_x + spacing_x * 2, start_y, {
                "test_size": "0.2",
                "random_state": "42"
            })
            
            # Row 2: Filter Rows Demo
            filter_node = create_node_at("filter_rows", start_x, start_y + spacing_y * 2, {
                "condition": "income > 50000"
            })
            
            # Row 3: Model and Metrics (main pipeline)
            model_node = create_node_at("logistic_regression", start_x + spacing_x, start_y + spacing_y * 3, {
                "c": "1.0",
                "max_iter": "1000",
                "random_state": "42"
            })
            
            metrics_node = create_node_at("metrics", start_x + spacing_x * 2, start_y + spacing_y * 3)
            
            # Connect main pipeline: Dataset -> Cleaner -> Split -> Model -> Metrics
            self.node_scene.connect_nodes(dataset_node.node_id, "dataframe", cleaner_node.node_id, "dataframe")
            self.node_scene.connect_nodes(cleaner_node.node_id, "dataframe", split_node.node_id, "dataframe")
            self.node_scene.connect_nodes(split_node.node_id, "train", model_node.node_id, "train")
            self.node_scene.connect_nodes(split_node.node_id, "test", model_node.node_id, "test")
            self.node_scene.connect_nodes(model_node.node_id, "model", metrics_node.node_id, "model")
            self.node_scene.connect_nodes(split_node.node_id, "test", metrics_node.node_id, "test_data")
            
            # Connect Filter Rows demo: Split -> Filter
            self.node_scene.connect_nodes(split_node.node_id, "test", filter_node.node_id, "dataframe")
            
            # Phase 1 Features Demo Section (right side)
            demo_start_x = start_x + spacing_x * 3
            demo_start_y = start_y
            
            # Variables section
            set_var_node = create_node_at("set_variable", demo_start_x, demo_start_y, {
                "variable_name": "threshold"
            })
            
            get_var_node = create_node_at("get_variable", demo_start_x + spacing_x, demo_start_y, {
                "variable_name": "threshold",
                "default_value": "50000"
            })
            
            increment_node = create_node_at("increment_variable", demo_start_x + spacing_x * 2, demo_start_y, {
                "variable_name": "counter",
                "increment": "1"
            })
            
            # Expression section
            expression_node = create_node_at("expression", demo_start_x, demo_start_y + spacing_y, {
                "expression": "a * 2"
            })
            
            # Connect variable to expression to demonstrate usage
            self.node_scene.connect_nodes(get_var_node.node_id, "value", expression_node.node_id, "a")
            
            # Branch section
            branch_node = create_node_at("branch", demo_start_x + spacing_x, demo_start_y + spacing_y, {
                "condition": "True"
            })
            
            # Connect filter output to branch for demo
            self.node_scene.connect_nodes(filter_node.node_id, "dataframe", branch_node.node_id, "data")
            
            # For Loop section
            for_loop_node = create_node_at("for_loop", demo_start_x + spacing_x * 2, demo_start_y + spacing_y, {
                "loop_variable": "row"
            })
            
            # Connect split train to for loop
            self.node_scene.connect_nodes(split_node.node_id, "train", for_loop_node.node_id, "iterator")
            
            # Refresh views
            self.node_view.fitInView(self.node_scene.itemsBoundingRect(), Qt.AspectRatioMode.KeepAspectRatio)
            self.dataset_panel.update_datasets(self.dataset_manager.list_datasets())
            
            QMessageBox.information(
                self,
                "Phase 1 Demo Loaded",
                "Demo workflow loaded successfully!\n\n"
                "This demo showcases:\n"
                "• Variables (Set/Get Variable nodes)\n"
                "• Expression Evaluator\n"
                "• Filter Rows (conditional filtering)\n"
                "• Branch Node (conditional logic)\n"
                "• For Loop (iteration)\n"
                "• Complete ML Pipeline\n\n"
                "Click 'Train Pipeline' (Ctrl+Enter) to execute!"
            )
            
        except Exception as e:
            QMessageBox.critical(self, "Demo Creation Error", f"Failed to create demo nodes: {e}")
            import traceback
            traceback.print_exc()
    
    def _handle_settings(self) -> None:
        """Open or show settings tab."""
        if self._settings_tab_index >= 0:
            # Settings tab already exists, just switch to it
            self.tab_widget.setCurrentIndex(self._settings_tab_index)
        else:
            # Add settings tab
            self._settings_tab_index = self.tab_widget.addTab(self.settings_panel, "⚙️ Settings")
            # Customize close button for new tab
            QTimer.singleShot(0, self._customize_tab_close_buttons)
            self.tab_widget.setCurrentIndex(self._settings_tab_index)
            # Hide close button by default (will show on hover)
            QTimer.singleShot(0, lambda: self._show_settings_tab_close_button(False))
    
    def _customize_tab_close_buttons(self) -> None:
        """Customize tab close buttons with custom icon."""
        tab_bar = self.tab_widget.tabBar()
        for i in range(tab_bar.count()):
            close_button = tab_bar.tabButton(i, QTabBar.RightSide)
            if close_button:
                close_button.setIcon(self.close_icon)
                close_button.setIconSize(QSize(16, 16))
    
    def _hide_all_tab_close_buttons(self) -> None:
        """Hide all close buttons by default."""
        tab_bar = self.tab_widget.tabBar()
        for i in range(tab_bar.count()):
            close_button = tab_bar.tabButton(i, QTabBar.RightSide)
            if close_button:
                close_button.hide()
                # Ensure icon is set when button is shown again
                close_button.setIcon(self.close_icon)
                close_button.setIconSize(QSize(16, 16))
    
    def _show_settings_tab_close_button(self, show: bool) -> None:
        """Show or hide close button on Settings tab."""
        if self._settings_tab_index < 0:
            return
        tab_bar = self.tab_widget.tabBar()
        close_button = tab_bar.tabButton(self._settings_tab_index, QTabBar.RightSide)
        if close_button:
            close_button.setVisible(show)
    
    def eventFilter(self, obj, event) -> bool:
        """Event filter to detect hover on tabs."""
        if obj == self.tab_widget.tabBar():
            from PySide6.QtCore import QEvent
            from PySide6.QtGui import QMouseEvent
            
            if event.type() == QEvent.MouseMove:
                # Check which tab is under the mouse
                tab_bar = self.tab_widget.tabBar()
                mouse_event = event  # type: QMouseEvent
                pos = mouse_event.position().toPoint() if hasattr(mouse_event, 'position') else mouse_event.pos()
                tab_index = tab_bar.tabAt(pos)
                
                # Show close button only if hovering over Settings tab (and it exists)
                if tab_index == self._settings_tab_index and self._settings_tab_index >= 0:
                    self._show_settings_tab_close_button(True)
                else:
                    # Hide close button when not hovering over Settings tab
                    self._show_settings_tab_close_button(False)
            elif event.type() == QEvent.Leave:
                # Hide close button when mouse leaves tab bar
                self._show_settings_tab_close_button(False)
        
        return super().eventFilter(obj, event)
    
    def _on_tab_changed(self, index: int) -> None:
        """Handle tab change - hide Datasets and Saved Models panels when Data Inspector is active."""
        # Data Inspector is at index 1
        if index == 1:  # Data Inspector tab
            # Hide the dock widgets
            if hasattr(self, 'dataset_dock'):
                self.dataset_dock.hide()
            if hasattr(self, 'models_dock'):
                self.models_dock.hide()
        else:
            # Show the dock widgets for other tabs
            if hasattr(self, 'dataset_dock'):
                self.dataset_dock.show()
            if hasattr(self, 'models_dock'):
                self.models_dock.show()
    
    def _on_tab_close_requested(self, index: int) -> None:
        """Handle tab close request - only allow closing Settings tab and Analysis tab."""
        # First 3 tabs (Pipeline, Data Inspector, Training Results) are permanent
        if index < 3:
            return  # Don't close permanent tabs
        
        # Close settings tab
        if index == self._settings_tab_index:
            self.tab_widget.removeTab(index)
            self._settings_tab_index = -1
            # Re-hide all close buttons after removal
            QTimer.singleShot(0, self._hide_all_tab_close_buttons)
        
    
    def _on_settings_changed(self) -> None:
        """Handle settings changes - update autosave timer and theme."""
        self._update_autosave_timer()
        self._apply_theme()
    
    def _apply_theme(self) -> None:
        """Apply the current theme to the application."""
        theme_name = self.config_manager.get_theme()
        font_size = self.config_manager.get_font_size()
        theme = get_theme(theme_name) or get_default_theme()
        
        # Apply stylesheet to application
        app = QApplication.instance()
        if app:
            app.setStyleSheet(theme.get_stylesheet(font_size=font_size))
        
        # Update node scene colors if needed
        if hasattr(self, 'node_scene'):
            # The node scene will use theme colors from the Colors class
            # We need to update the node editor to use theme colors dynamically
            # Force update of all nodes to apply potentially new styles
            for item in self.node_scene.items():
                if hasattr(item, 'update'):
                    item.update()
                    
        # Update node style preference globally (hacky but effective for now)
        from .node_editor import NodeItem
        NodeItem.CURRENT_STYLE = self.config_manager.get_node_style()
    
    def _update_autosave_timer(self) -> None:
        """Update autosave timer based on current settings."""
        if self.config_manager.get_autosave_enabled():
            interval = self.config_manager.get_autosave_interval() * 1000  # Convert to milliseconds
            self._autosave_timer.setInterval(interval)
            self._autosave_timer.start()
        else:
            self._autosave_timer.stop()
    
    def _autosave_project(self) -> None:
        """Autosave the current project if it exists."""
        if not self._current_project_path:
            return
        
        try:
            pipeline_file = self._current_project_path / "pipeline.json"
            self.graph_manager.save_pipeline(self.node_scene.graph_model, str(pipeline_file))
            # Silently save - don't show status message for autosave
        except Exception:  # noqa: BLE001
            # Silently fail - autosave errors shouldn't interrupt user
            pass

