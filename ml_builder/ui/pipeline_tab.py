from __future__ import annotations

import logging
from typing import Optional, Dict, Any, List

from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QPushButton
from PySide6.QtCore import Qt, QTimer, Signal, QSize, QThreadPool, QPointF
from PySide6.QtGui import QIcon, QAction

from ..core.nodes import NodeRegistry, NodeStatus, NodeDefinition
from ..core.dataset_manager import DatasetManager
from ..core.model_store import ModelStore
from ..core.pipeline import PipelineExecutor
from ..core.graph_manager import GraphManager
from ..core.worker import PipelineWorker

from .node_editor import NodeGraphScene, NodeGraphView
from .profiler_console import ProfilerConsole

from .undo_manager import UndoManager # Import UndoManager
from .widgets import PROPERTY_SCHEMAS
from PySide6.QtWidgets import QMessageBox

import pathlib

class PipelineTab(QWidget):
    """
    A single pipeline editor tab containing its own node graph, executor, and console.
    """
    
    # Signals to communicate with MainWindow
    training_started = Signal()
    training_finished = Signal()
    status_message = Signal(str, bool) # message, is_success
    progress_update = Signal(int, int)  # current, total - matches progress_value signal
    save_model_requested = Signal()
    
    def __init__(
        self, 
        registry: NodeRegistry, 
        dataset_manager: DatasetManager, 
        model_store: ModelStore,
        parent: Optional[QWidget] = None
    ):
        super().__init__(parent)
        
        self.registry = registry
        self.dataset_manager = dataset_manager
        self.model_store = model_store
        
        # Each tab has its own graph manager and executor
        self.graph_manager = GraphManager()
        self.executor = PipelineExecutor(
            self.dataset_manager, 
            self.registry, 
            self.graph_manager, 
            self.model_store
        )
        
        # Undo Manager
        self.undo_manager = UndoManager()
        
        # Track training artifacts
        self.last_model_artifacts: Optional[Dict[str, Any]] = None
        
        # UI Setup
        self._setup_ui()
        
        # Thread pool for training
        self.thread_pool = QThreadPool()
        self._pipeline_executed = False
        
        # Connect internal signals
        self._connect_signals()

    def _setup_ui(self) -> None:
        """Setup the tab UI layout."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        
        # --- Toolbar ---
        toolbar = QWidget()
        toolbar_layout = QHBoxLayout(toolbar)
        toolbar_layout.setContentsMargins(8, 8, 8, 8)
        toolbar_layout.setSpacing(8)
        
        # Run/Pause Button (toggles between play and pause)
        play_icon_path = pathlib.Path(__file__).parents[2] / "ml_builder" / "ui" / "icons" / "play.svg"
        play_icon = QIcon(str(play_icon_path)) if play_icon_path.exists() else QIcon()
        
        pause_icon_path = pathlib.Path(__file__).parents[0].parent.parent / "pause-svgrepo-com.svg"
        pause_icon = QIcon(str(pause_icon_path)) if pause_icon_path.exists() else QIcon()
        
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
        self.run_button.setFocusPolicy(Qt.NoFocus)
        self.run_button.clicked.connect(self._handle_run_pause_click)
        
        self._play_icon = play_icon
        self._pause_icon = pause_icon
        self._is_paused = False
        
        toolbar_layout.addWidget(self.run_button)
        toolbar_layout.addStretch()
        
        layout.addWidget(toolbar)
        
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
        
        self.console_toggle_btn = QPushButton("▼ Console")
        self.console_toggle_btn.setCheckable(True)
        self.console_toggle_btn.setChecked(True)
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
        
        self.profiler_console = ProfilerConsole()
        self.profiler_console.setMinimumHeight(200)
        self.profiler_console.setMaximumHeight(400)
        
        console_layout.addWidget(self.console_toggle_btn)
        console_layout.addWidget(self.profiler_console, 1)  # Add stretch factor to expand
        
        # We add the view later in `initialize_scene` to handle dependency injection cleanly
        # But to keep it simple, let's require data_inspector in init.
    
    def initialize(self, data_inspector_ref):
        """Initialize the scene and view with the global data inspector."""
        self.data_inspector = data_inspector_ref
        
        self.node_scene = NodeGraphScene(self.registry, self.dataset_manager, self.data_inspector)
        self.node_scene.set_undo_manager(self.undo_manager)
        
        self.node_view = NodeGraphView(self.node_scene)
        
        # Insert into layout (Index 1, between toolbar and console)
        self.layout().insertWidget(1, self.node_view, 1) # Stretch = 1
        
        # Add Console at bottom
        self.layout().addWidget(self.console_container)
        
        # Connect scene signals
        self.node_scene.properties_changed.connect(self._handle_properties_changed)
        self.node_scene.connection_created.connect(self._handle_connection_created)
        # We need to forward node drops, selection changes etc if MainWindow needs them
        # MainWindow used to listen to `node_view.right_clicked` for palette.
        
        # Connect background click
        self.node_view.background_clicked.connect(self._clear_execution_outlines)

    def _connect_signals(self) -> None:
        """Connect internal signals."""
        self.profiler_console.column_selected.connect(self._on_profiler_column_selected)

    def _toggle_console(self, checked: bool) -> None:
        if checked:
            self.console_toggle_btn.setText("▼ Console")
            self.profiler_console.show()
        else:
            self.console_toggle_btn.setText("▶ Console")
            self.profiler_console.hide()
    
    def _handle_run_pause_click(self) -> None:
        """Handle run/pause button click - toggles between run and resume."""
        if self._is_paused:
            # Resume from pause
            self._resume_pipeline()
        else:
            # Start new pipeline run
            self.train_pipeline()
    
    def _resume_pipeline(self) -> None:
        """Resume pipeline execution from breakpoint."""
        if not self._is_paused:
            return
        
        # Request resume from executor
        self.executor.request_resume()
        self._is_paused = False
        
        # Update button to play icon
        self.run_button.setIcon(self._play_icon)
        self.run_button.setToolTip("Run Pipeline")
        
        # Continue execution (would need to implement resume logic in executor)
        # For now, we'll just reset the pause state
        self.status_message.emit("Resuming pipeline...", False)
        # Note: Full resume implementation would require storing execution state
        # This is a simplified version

    def train_pipeline(self) -> None:
        """Execute the pipeline in this tab."""
        # Validation
        errors = self._collect_validation_errors()
        if errors:
            message = "Please complete the required settings before training:\n\n" + "\n".join(errors)
            QMessageBox.warning(self, "Missing configuration", message)
            self.status_message.emit("Waiting for required inputs", False)
            return

        self.run_button.setEnabled(False)
        self.training_started.emit()
        self.status_message.emit("Training...", False)
        
        self.profiler_console.clear()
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
        
        # Check for pause after starting
        QTimer.singleShot(100, self._check_for_pause)
    
    def _check_for_pause(self) -> None:
        """Check if pipeline execution is paused and update UI."""
        if self.executor.is_paused():
            self._is_paused = True
            self.run_button.setIcon(self._pause_icon)
            self.run_button.setToolTip("Resume Pipeline")
            self.run_button.setEnabled(True)
            pause_node_id = self.executor.get_pause_node_id()
            if pause_node_id:
                self.status_message.emit(f"Pipeline paused at breakpoint", False)

    def _collect_validation_errors(self) -> List[str]:
        errors: List[str] = []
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
                # If specific checks needed for balancer, add here
                pass
        return errors

    def _on_node_started(self, node_id: str) -> None:
        item = self.node_scene._node_items.get(node_id)
        if item:
            item.update_status(NodeStatus.RUNNING)

    def _on_node_finished(self, node_id: str, success: bool) -> None:
        item = self.node_scene._node_items.get(node_id)
        if item:
            item.update_status(NodeStatus.SUCCESS if success else NodeStatus.ERROR)

        # Handle console/profiler outputs
        node = self.node_scene.graph_model.nodes.get(node_id)
        if node and success:
            # Check for console output in executor's current values
            if hasattr(self.executor, '_current_port_values'):
                if node.definition.type_name == "data_profiler":
                    findings_key = (node_id, "findings")
                    findings_data = self.executor._current_port_values.get(findings_key)
                    if findings_data:
                        from ..core.data_profiler import ProfilerFindings
                        findings = ProfilerFindings.from_dict(findings_data)
                        self.profiler_console.display_findings(findings)
                elif node.definition.type_name in ("console", "log", "inspect", "statistics"):
                    # Console, Log, Inspect, and Statistics nodes output to console panel
                    console_key = (node_id, "console_output")
                    console_output = self.executor._current_port_values.get(console_key)
                    if console_output:
                        self.profiler_console.append_text(console_output)
                elif node.definition.type_name == "data_profiler":
                    # Data profiler also outputs to console
                    console_key = (node_id, "console_output")
                    console_output = self.executor._current_port_values.get(console_key)
                    if console_output:
                        self.profiler_console.append_text(console_output)
            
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
        
        # Check if paused (breakpoint hit)
        if self.executor.is_paused():
            self._is_paused = True
            self.run_button.setIcon(self._pause_icon)
            self.run_button.setToolTip("Resume Pipeline")
            pause_node_id = self.executor.get_pause_node_id()
            if pause_node_id:
                self.status_message.emit(f"Pipeline paused at breakpoint", False)
            return
        
        # Auto-update breakpoint nodes: change "Stop" to "Ignore" after first run
        for node in self.node_scene.graph_model.nodes.values():
            if node.definition.type_name == "breakpoint":
                if node.properties.get("ignore", "Stop") == "Stop":
                    node.properties["ignore"] = "Ignore"
                    # Emit property change to update UI
                    self.node_scene.properties_changed.emit(node.node_id, dict(node.properties))
        
        if outcome.success:
            self.status_message.emit("Training completed successfully", True)
        else:
            # Check if it's a pause, not a real error
            if "paused at breakpoint" in outcome.message.lower():
                self._is_paused = True
                self.run_button.setIcon(self._pause_icon)
                self.run_button.setToolTip("Resume Pipeline")
                self.status_message.emit("Pipeline paused at breakpoint", False)
            else:
                self.status_message.emit(f"Training failed: {outcome.message}", False)
        
        # If we had metrics/artifacts, they would be in results
        # We can emit them if needed for a shared metrics panel if one existed
        # But now we only use console.

    def _on_pipeline_error(self, error: Exception) -> None:
        self.run_button.setEnabled(True)
        self.training_finished.emit()
        error_message = str(error)
        self.status_message.emit(f"Error: {error_message}", False)
        
        # Show message box for critical errors (like missing target selection)
        if isinstance(error, ValueError) and ("target" in error_message.lower() or "Target" in error_message):
            QMessageBox.warning(self, "Missing Target Feature", error_message)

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
            "scatter_plot", "roc_curve", "pr_curve", "confusion_matrix_plot",
            "feature_distribution", "correlation_heatmap", "loss_curve"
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
        # Copied logic
        target_node = self.node_scene.graph_model.nodes.get(connection.target_node)
        if target_node and target_node.definition.type_name == "hyperparameter_tuner":
            # We don't have access to _selected_node_id easily unless we track it
            # But the scene should handle repaint if needed.
            # MainWindow logic was just refreshing inline editors if selected.
            pass

    def _on_profiler_column_selected(self, column_name: str) -> None:
        # Signal to main window to focus data inspector
        pass 
