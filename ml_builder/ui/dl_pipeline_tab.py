from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, QSize, QThreadPool, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QTabWidget,
    QDialog, QTextEdit, QLabel, QDialogButtonBox
)

from ..core.dataset_manager import DatasetManager
from ..core.dl_registry import build_dl_registry
from ..core.config_manager import get_global_config_manager
from ..core.nodes import NodeStatus
from ..core.live_training import get_global_live_training_controller
from .node_editor import NodeGraphScene, NodeGraphView
from .profiler_console import ProfilerConsole
from .undo_manager import UndoManager
from ..core.graph_manager import GraphManager
from ..core.pipeline import PipelineExecutor
from ..core.worker import PipelineWorker
from .widgets import PROPERTY_SCHEMAS
from .training_metrics_panel import TrainingMetricsDock

import pathlib


class CopyableErrorDialog(QDialog):
    """Error dialog with copyable text."""
    
    def __init__(self, title: str, message: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumSize(500, 300)
        self.setMaximumSize(800, 600)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)
        
        # Title label
        title_label = QLabel(title)
        title_label.setStyleSheet("font-weight: bold; font-size: 14px; color: #ff6b6b;")
        layout.addWidget(title_label)
        
        # Instructions
        hint_label = QLabel("You can select and copy the error message below:")
        hint_label.setStyleSheet("color: #888888; font-size: 11px;")
        layout.addWidget(hint_label)
        
        # Copyable text area
        self.text_edit = QTextEdit()
        self.text_edit.setPlainText(message)
        self.text_edit.setReadOnly(True)
        self.text_edit.setStyleSheet("""
            QTextEdit {
                background-color: #1e1e1e;
                color: #d4d4d4;
                border: 1px solid #3e3e42;
                border-radius: 4px;
                padding: 8px;
                font-family: 'Consolas', 'Monaco', monospace;
                font-size: 12px;
            }
        """)
        layout.addWidget(self.text_edit, 1)
        
        # Copy button and close button
        button_layout = QHBoxLayout()
        
        copy_btn = QPushButton("Copy to Clipboard")
        copy_btn.clicked.connect(self._copy_to_clipboard)
        copy_btn.setStyleSheet("""
            QPushButton {
                background-color: #007acc;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 8px 16px;
            }
            QPushButton:hover {
                background-color: #0098ff;
            }
        """)
        button_layout.addWidget(copy_btn)
        
        button_layout.addStretch()
        
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        close_btn.setStyleSheet("""
            QPushButton {
                background-color: #3e3e42;
                color: #cccccc;
                border: none;
                border-radius: 4px;
                padding: 8px 16px;
            }
            QPushButton:hover {
                background-color: #4e4e52;
            }
        """)
        button_layout.addWidget(close_btn)
        
        layout.addLayout(button_layout)
        
        # Dialog styling
        self.setStyleSheet("""
            QDialog {
                background-color: #252526;
            }
            QLabel {
                color: #cccccc;
            }
        """)
    
    def _copy_to_clipboard(self):
        from PySide6.QtWidgets import QApplication
        clipboard = QApplication.clipboard()
        clipboard.setText(self.text_edit.toPlainText())
        # Brief visual feedback
        self.text_edit.selectAll()


class DLPipelineTab(QWidget):
    """Deep Learning editor tab (Phase 3 preview)."""

    training_started = Signal()
    training_finished = Signal()
    status_message = Signal(str, bool)

    def __init__(
        self,
        dataset_manager: DatasetManager,
        data_inspector: QWidget,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.dataset_manager = dataset_manager
        self.data_inspector = data_inspector
        self.registry = build_dl_registry()
        self.undo_manager = UndoManager()
        self.graph_manager = GraphManager()
        self.executor = PipelineExecutor(
            self.dataset_manager,
            self.registry,
            self.graph_manager,
            None,
        )
        self.thread_pool = QThreadPool()
        self.executor._nn_training_callback = self._handle_nn_training
        self._active_worker: Optional[PipelineWorker] = None
        self._is_training: bool = False
        self._metrics_dock: Optional[TrainingMetricsDock] = None
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # --- Toolbar ---
        toolbar = QWidget()
        toolbar.setFixedHeight(58)
        toolbar_layout = QHBoxLayout(toolbar)
        toolbar_layout.setContentsMargins(8, 4, 8, 4)
        toolbar_layout.setSpacing(8)

        play_icon_path = pathlib.Path(__file__).parent / "icons" / "play.svg"
        play_icon = QIcon(str(play_icon_path)) if play_icon_path.exists() else QIcon()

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
        """)
        self.run_button.setFocusPolicy(Qt.NoFocus)
        self.run_button.clicked.connect(self.train_pipeline)

        from .resource_monitor_strip import ResourceMonitorStrip
        self._resource_monitor_strip = ResourceMonitorStrip()
        toolbar_layout.addWidget(self.run_button)
        toolbar_layout.addWidget(self._resource_monitor_strip, 1)
        toolbar_layout.addStretch()
        layout.addWidget(toolbar)

        # --- Node Editor ---
        self.node_scene = NodeGraphScene(self.registry, self.dataset_manager, self.data_inspector)
        self.node_scene.set_undo_manager(self.undo_manager)
        self.node_scene.properties_changed.connect(self._on_node_properties_changed)
        self.node_view = NodeGraphView(self.node_scene)
        layout.addWidget(self.node_view, 1)

        # --- Training Metrics Dock (right side, dockable/movable) ---
        # NOT created by default - only when visualization nodes are present in the pipeline
        # This dock is created lazily in _detect_and_configure_visualization()

        # Palette handled by MainWindow in Phase 4

        # --- Console (basic) ---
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

        self.console_tabs = QTabWidget()
        self.console_tabs.setMinimumHeight(180)
        self.console_tabs.setMaximumHeight(320)
        self.console_tabs.setTabPosition(QTabWidget.South)
        self.console_tabs.setStyleSheet("""
            QTabWidget::pane {
                border: none;
                background-color: #1e1e1e;
            }
            QTabBar::tab {
                background-color: #2d2d30;
                color: #888888;
                padding: 5px 10px;
                margin-right: 2px;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
            }
            QTabBar::tab:selected {
                background-color: #1e1e1e;
                color: #d4d4d4;
            }
            QTabBar::tab:hover {
                background-color: #3e3e42;
            }
        """)

        self.main_console = ProfilerConsole()
        self.console_tabs.addTab(self.main_console, "Main")

        console_layout.addWidget(self.console_toggle_btn)
        console_layout.addWidget(self.console_tabs, 1)
        layout.addWidget(self.console_container)

    def _get_visualization_node_types(self) -> set[str]:
        """Detect which visualization nodes are present in the current pipeline."""
        vis_node_types = {
            "dl_training_loss_graph",
            "dl_validation_loss_graph", 
            "dl_gradient_norm_graph",
        }
        present = set()
        graph = getattr(self.node_scene, "graph_model", None)
        if graph is None:
            return present
        for node in graph.nodes.values():
            if node.definition.type_name in vis_node_types:
                present.add(node.definition.type_name)
        return present

    def _ensure_metrics_dock(self) -> None:
        """Create the metrics dock if it doesn't exist."""
        if self._metrics_dock is not None:
            return
        # Attach to the nearest QMainWindow if available; otherwise float as a standalone window.
        main_win = self.window()
        try:
            from PySide6.QtWidgets import QMainWindow

            if isinstance(main_win, QMainWindow):
                self._metrics_dock = TrainingMetricsDock(parent=main_win)
                main_win.addDockWidget(Qt.RightDockWidgetArea, self._metrics_dock)
                # Don't show yet - will be shown when configured with graphs
                return
        except Exception:
            pass

        # Fallback: float (still non-blocking and optional)
        self._metrics_dock = TrainingMetricsDock(parent=None)
        self._metrics_dock.setFloating(True)
        self._metrics_dock.resize(520, 700)
        # Don't show yet - will be shown when configured with graphs

    def _detect_and_configure_visualization(self) -> bool:
        """Detect visualization nodes and configure the metrics dock accordingly.
        
        Returns:
            True if any visualization nodes were found (dock will be shown).
        """
        vis_nodes = self._get_visualization_node_types()
        
        if not vis_nodes:
            # No visualization nodes - hide dock if it exists
            if self._metrics_dock is not None:
                self._metrics_dock.stop_visualization()
                self._metrics_dock.hide()
            return False
        
        # Create dock if needed
        self._ensure_metrics_dock()
        
        if self._metrics_dock is not None:
            # Clear previous data and configure for new training run
            self._metrics_dock.clear_all_data()
            self._metrics_dock.configure_for_nodes(vis_nodes)
            
            if self._metrics_dock.has_graphs():
                self._metrics_dock.start_visualization()
                self._metrics_dock.show()
                return True
        
        return False

    def _stop_visualization(self) -> None:
        """Stop and hide visualization when training ends."""
        if self._metrics_dock is not None:
            self._metrics_dock.stop_visualization()
            # Don't hide - let user see final state

    def refresh_training_lock_state(self) -> None:
        """Called when Settings change; re-apply locks if training is active."""
        if not self._is_training:
            return
        self._apply_training_parameter_locks()

    def _apply_training_parameter_locks(self) -> None:
        """Disable + dim forbidden parameters during training.

        Allowed parameters are enabled only when 'real-time training adjustments' is ON.
        
        Deep Learning Mid-Training Parameter Guidelines:
        
        ✅ SAFE TO ADJUST (won't break training):
        - learning_rate: Can be changed anytime; common in learning rate warmup/decay
        - weight_decay (L2): Affects gradient computation, safe to adjust
        - L1 regularization: Affects loss computation, safe to adjust  
        - momentum, betas, epsilon: Optimizer state params, changes take effect gradually
        - gradient clipping: Safety feature, can enable/disable anytime
        - dropout_rate: Training-time regularization, safe to change between epochs
        - scheduler params (step_size, gamma): Affect LR schedule only
        
        ⚠️ RISKY BUT SUPPORTED (may cause training instability):
        - optimizer: Changes optimizer type; resets momentum buffers
        - lr_schedule: Changes scheduling strategy
        - batch_size: Requires DataLoader rebuild; affects gradient noise
        - amp_enabled/loss_scale: Mixed precision; can cause loss spikes
        
        ❌ FORBIDDEN (would corrupt training state):
        - epochs: Total training length is set at start
        - device: Model is on specific device; can't move mid-training
        - architecture (layers, neurons): Would require model rebuild
        - batch_norm: Affects architecture structure
        - initializer: Only applies at model creation
        - target_type, target_columns: Would change loss function & output shape
        """
        cm = get_global_config_manager()
        realtime = bool(cm.get_realtime_training_adjustments()) if cm else False

        # Parameters that CAN be adjusted mid-training (grouped by risk level)
        # Note: All parameter names must match the property keys in PROPERTY_SCHEMAS
        allowed_by_type = {
            "dl_training_strategy": {
                # SAFE: Core hyperparameters
                "learning_rate",          # Most common mid-training adjustment
                "momentum",               # SGD/RMSprop momentum
                "beta1",                  # Adam/AdamW beta1
                "beta2",                  # Adam/AdamW beta2
                "epsilon",                # Numerical stability param
                
                # SAFE: Gradient clipping (can enable/adjust anytime)
                "grad_clip_enabled",
                "grad_clip_mode",
                "grad_clip_value",
                
                # SAFE: Scheduler parameters (affect future LR decay)
                "step_size",              # StepLR step size
                "gamma",                  # LR decay factor
                
                # RISKY: These work but may cause training instability
                "optimizer",              # Changes optimizer type (resets momentum)
                "lr_schedule",            # Changes scheduling strategy
                "batch_size",             # Requires DataLoader rebuild
                "amp_enabled",            # Enable/disable mixed precision
                "loss_scale",             # AMP loss scaling factor
            },
            "dl_init_regularization": {
                # SAFE: Regularization strengths (affect loss computation)
                "l1",                     # L1 sparsity penalty
                "l2",                     # L2 weight decay
                "dropout_rate",           # Training-time dropout (safe to adjust)
                # NOTE: batch_norm and initializer are FORBIDDEN (architecture/init-only)
            },
            # dl_activation_config: ALL FORBIDDEN (target_type, target_columns, activation change architecture)
            # dl_architecture: ALL FORBIDDEN (layer structure can't change mid-training)
        }
        
        # Node types that have training-sensitive parameters
        lock_types = {"dl_training_strategy", "dl_init_regularization", "dl_activation_config", "dl_architecture"}

        for node_id, node_item in getattr(self.node_scene, "_node_items", {}).items():
            try:
                type_name = node_item.instance.definition.type_name
            except Exception:
                continue
            if type_name not in lock_types:
                continue

            allowed = allowed_by_type.get(type_name, set())
            for prop_key, proxy in getattr(node_item, "_inline_editors", {}).items():
                w = proxy.widget()
                if w is None:
                    continue

                if prop_key in allowed:
                    enabled = realtime
                else:
                    enabled = False

                w.setEnabled(enabled)
                proxy.setOpacity(1.0 if enabled else 0.35)

    def _on_node_properties_changed(self, node_id: str, properties: dict) -> None:
        """Propagate allowed training-related property changes to live training controller."""
        if not self._is_training:
            return
        cm = get_global_config_manager()
        realtime = bool(cm.get_realtime_training_adjustments()) if cm else False
        if not realtime:
            return

        # Build a live config snapshot from the current graph model to avoid partial updates.
        graph = getattr(self.node_scene, "graph_model", None)
        if graph is None:
            return

        train_node = None
        init_node = None
        for n in graph.nodes.values():
            if n.definition.type_name == "dl_training_strategy":
                train_node = n
            elif n.definition.type_name == "dl_init_regularization":
                init_node = n

        if train_node is None:
            return

        def _get_str(props: dict, key: str, default: str = "") -> str:
            v = props.get(key, default)
            return "" if v is None else str(v).strip()

        def _get_bool(props: dict, key: str, default: bool = False) -> bool:
            v = _get_str(props, key, "true" if default else "false").lower()
            return v == "true"

        def _get_float(props: dict, key: str) -> float | None:
            s = _get_str(props, key, "")
            if s == "":
                return None
            try:
                return float(s)
            except Exception:
                return None

        def _get_int(props: dict, key: str) -> int | None:
            s = _get_str(props, key, "")
            if s == "":
                return None
            try:
                return int(float(s))
            except Exception:
                return None

        tprops = train_node.properties
        iprops = init_node.properties if init_node is not None else {}

        beta1 = _get_float(tprops, "beta1")
        beta2 = _get_float(tprops, "beta2")
        betas = (beta1, beta2) if (beta1 is not None and beta2 is not None) else None

        ctl = get_global_live_training_controller()
        ctl.update(
            enabled=True,
            learning_rate=_get_float(tprops, "learning_rate"),
            optimizer=_get_str(tprops, "optimizer", "").lower() or None,
            weight_decay=_get_float(iprops, "l2"),
            momentum=_get_float(tprops, "momentum"),
            betas=betas,
            eps=_get_float(tprops, "epsilon"),
            grad_clip_enabled=_get_bool(tprops, "grad_clip_enabled", False),
            grad_clip_mode=_get_str(tprops, "grad_clip_mode", "norm").lower() or None,
            grad_clip_value=_get_float(tprops, "grad_clip_value"),
            amp_enabled=_get_bool(tprops, "amp_enabled", False),
            loss_scale=_get_float(tprops, "loss_scale"),
            lr_schedule=_get_str(tprops, "lr_schedule", "none").lower() or None,
            step_size=_get_int(tprops, "step_size"),
            gamma=_get_float(tprops, "gamma"),
            batch_size=_get_int(tprops, "batch_size"),
            # Additional regularization params (safe to adjust mid-training)
            l1=_get_float(iprops, "l1"),
            dropout_rate=_get_float(iprops, "dropout_rate"),
        )

    def _handle_nn_training(self, event: str, data: dict) -> None:
        """Handle DL training events (start/progress/complete). Device is reported via config last_compute_device."""
        # Optional: add loading screen or progress UI here. For now we rely on status bar + GPU widget.
        pass

    def _toggle_console(self, checked: bool) -> None:
        if checked:
            self.console_toggle_btn.setText("▼ Console")
            self.console_tabs.show()
        else:
            self.console_toggle_btn.setText("▶ Console")
            self.console_tabs.hide()

    def train_pipeline(self) -> None:
        # If a training run is active, treat this as a stop request (backend cancel).
        if self._is_training and self._active_worker is not None:
            try:
                self.status_message.emit("Stopping training...", False)
                self._active_worker.request_cancel()
            except Exception:
                pass
            return

        errors = self._collect_validation_errors()
        if errors:
            message = "Please complete the required settings before training:\n\n" + "\n".join(errors)
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.warning(self, "Missing configuration", message)
            self.status_message.emit("Waiting for required inputs", False)
            return

        # Detect and configure visualization nodes BEFORE training starts
        self._detect_and_configure_visualization()

        self.run_button.setEnabled(False)
        self.training_started.emit()
        self.status_message.emit("Training...", False)
        self._is_training = True
        self._apply_training_parameter_locks()

        # Reset statuses
        for item in self.node_scene._node_items.values():
            item.update_status(NodeStatus.IDLE)

        worker = PipelineWorker(self.executor, self.node_scene.graph_model)
        self._active_worker = worker
        worker.signals.progress.connect(lambda msg: self.status_message.emit(msg, False))
        worker.signals.node_started.connect(self._on_node_started)
        worker.signals.node_finished.connect(self._on_node_finished)
        worker.signals.finished.connect(self._on_pipeline_finished)
        worker.signals.error.connect(self._on_pipeline_error)

        self.thread_pool.start(worker)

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
        return errors

    def _on_node_started(self, node_id: str) -> None:
        item = self.node_scene._node_items.get(node_id)
        if item:
            item.update_status(NodeStatus.RUNNING)

    def _on_node_finished(self, node_id: str, success: bool) -> None:
        item = self.node_scene._node_items.get(node_id)
        if item:
            item.update_status(NodeStatus.SUCCESS if success else NodeStatus.ERROR)

        node = self.node_scene.graph_model.nodes.get(node_id)
        if node and success and hasattr(self.executor, "_current_port_values"):
            if node.definition.type_name in ("console", "log", "inspect", "statistics", "data_profiler"):
                console_key = (node_id, "console_output")
                console_output = self.executor._current_port_values.get(console_key)
                if console_output:
                    self.main_console.append_text(console_output)

    def _on_pipeline_finished(self, outcome) -> None:
        self.run_button.setEnabled(True)
        self._is_training = False
        self._active_worker = None
        # Stop visualization updates (but keep graphs visible for inspection)
        self._stop_visualization()
        # Restore UI controls
        for node_item in getattr(self.node_scene, "_node_items", {}).values():
            for proxy in getattr(node_item, "_inline_editors", {}).values():
                w = proxy.widget()
                if w is not None:
                    w.setEnabled(True)
                    proxy.setOpacity(1.0)
        if getattr(outcome, "success", False):
            self.status_message.emit("Training completed successfully", True)
        else:
            message = getattr(outcome, "message", "Unknown error")
            self.status_message.emit(f"Training failed - click for details", False)
            # Log to console for easy access
            self.main_console.append_text(f"\n[ERROR] Training failed:\n{message}\n")
            # Show copyable error dialog
            dialog = CopyableErrorDialog("Training Failed", message, self)
            dialog.exec()
        self.training_finished.emit()

    def _on_pipeline_error(self, error) -> None:
        self.run_button.setEnabled(True)
        self._is_training = False
        self._active_worker = None
        # Stop visualization updates
        self._stop_visualization()
        # Restore UI controls
        for node_item in getattr(self.node_scene, "_node_items", {}).values():
            for proxy in getattr(node_item, "_inline_editors", {}).values():
                w = proxy.widget()
                if w is not None:
                    w.setEnabled(True)
                    proxy.setOpacity(1.0)
        error_msg = str(error)
        self.status_message.emit(f"Error - click for details", False)
        # Log to console for easy access
        self.main_console.append_text(f"\n[ERROR] Pipeline error:\n{error_msg}\n")
        # Show copyable error dialog
        dialog = CopyableErrorDialog("Pipeline Error", error_msg, self)
        dialog.exec()
        self.training_finished.emit()

    def get_registry(self):
        return self.registry
