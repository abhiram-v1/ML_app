from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd
from PySide6.QtCore import QPointF, Qt, QMimeData
from PySide6.QtGui import QDrag
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core.inference import SandboxExecutor
from ..core.model_store import ModelStore, SavedModelMeta
from ..core.nodes import Connection, build_sandbox_registry
from ..core.pipeline import GraphModel
from .constants import MODEL_MIME_TYPE
from .node_editor import NodeGraphScene, NodeGraphView
from .widgets import NodePalette


class SyntheticEditorDialog(QDialog):
    def __init__(self, schema: List[Dict[str, Any]], rows: List[Dict[str, Any]], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Edit Synthetic Samples")
        self.schema = schema
        layout = QVBoxLayout(self)
        self.table = QTableWidget(len(rows) or 1, len(schema))
        self.table.setHorizontalHeaderLabels([spec["name"] for spec in schema])
        layout.addWidget(self.table)
        button_row = QHBoxLayout()
        add_btn = QPushButton("Add Row")
        add_btn.clicked.connect(self._add_row)
        remove_btn = QPushButton("Remove Row")
        remove_btn.clicked.connect(self._remove_row)
        button_row.addWidget(add_btn)
        button_row.addWidget(remove_btn)
        button_row.addStretch()
        layout.addLayout(button_row)
        action_row = QHBoxLayout()
        save_btn = QPushButton("Save")
        save_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        action_row.addStretch()
        action_row.addWidget(save_btn)
        action_row.addWidget(cancel_btn)
        layout.addLayout(action_row)
        if rows:
            self._load_rows(rows)

    def _add_row(self) -> None:
        self.table.insertRow(self.table.rowCount())

    def _remove_row(self) -> None:
        current = self.table.currentRow()
        if current >= 0:
            self.table.removeRow(current)

    def _load_rows(self, rows: List[Dict[str, Any]]) -> None:
        for row_idx, row in enumerate(rows):
            if row_idx >= self.table.rowCount():
                self.table.insertRow(row_idx)
            for col_idx, spec in enumerate(self.schema):
                value = row.get(spec["name"], "")
                item = QTableWidgetItem(str(value))
                self.table.setItem(row_idx, col_idx, item)

    def get_rows(self) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for row_idx in range(self.table.rowCount()):
            row_data: Dict[str, Any] = {}
            empty = True
            for col_idx, spec in enumerate(self.schema):
                item = self.table.item(row_idx, col_idx)
                value = item.text().strip() if item else ""
                if value:
                    empty = False
                row_data[spec["name"]] = value
            if not empty:
                rows.append(row_data)
        return rows


class SandboxResultPanel(QWidget):
    def __init__(self) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        self.info_label = QLabel("No predictions yet.")
        layout.addWidget(self.info_label)
        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        layout.addWidget(self.table, 1)

    def show_predictions(self, payload: Dict[str, Any]) -> None:
        if not payload:
            self.info_label.setText("No predictions available.")
            self.table.setRowCount(0)
            self.table.setColumnCount(0)
            return
        model_name = payload.get("model_name", "")
        mode = payload.get("problem_type", "")
        self.info_label.setText(f"Model: {model_name} | Mode: {mode}")
        inputs = pd.DataFrame(payload.get("inputs", []))
        predictions = payload.get("prediction", [])
        result_df = inputs.copy()
        result_df["prediction"] = predictions
        if mode == "classification" and "probabilities" in payload:
            classes = payload.get("classes", [])
            probs = payload.get("probabilities", [])
            for idx, class_label in enumerate(classes):
                column_name = f"prob_{class_label}"
                result_df[column_name] = [row[idx] if idx < len(row) else None for row in probs]
        self.table.setColumnCount(len(result_df.columns))
        self.table.setHorizontalHeaderLabels(list(result_df.columns))
        self.table.setRowCount(len(result_df.index))
        for row_idx in range(len(result_df.index)):
            for col_idx, column in enumerate(result_df.columns):
                value = result_df.iloc[row_idx, col_idx]
                self.table.setItem(row_idx, col_idx, QTableWidgetItem("" if value is None else str(value)))


class SavedModelList(QListWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setDragEnabled(True)

    def populate(self, models: List[SavedModelMeta]) -> None:
        self.clear()
        for meta in models:
            ptype = meta.problem_type.capitalize() if meta.problem_type else "Unknown"
            display = f"{meta.model_id} · {meta.algorithm} [{ptype}]"
            item = QListWidgetItem(display)
            item.setData(Qt.UserRole, meta)
            item.setToolTip(f"{meta.name}\nDataset: {meta.dataset_name}\nType: {ptype}")
            self.addItem(item)

    def selected_meta(self) -> Optional[SavedModelMeta]:
        item = self.currentItem()
        if not item:
            return None
        return item.data(Qt.UserRole)

    def startDrag(self, supportedActions) -> None:  # noqa: D401
        item = self.currentItem()
        if not item:
            return
        meta = item.data(Qt.UserRole)
        if not meta or not isinstance(meta, SavedModelMeta):
            return
        mime = QMimeData()
        mime.setData(MODEL_MIME_TYPE, meta.model_id.encode("utf-8"))
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.exec(Qt.CopyAction)


class ModelsWorkspace(QWidget):
    def __init__(self, model_store: ModelStore) -> None:
        super().__init__()
        self.model_store = model_store
        self.executor = SandboxExecutor(model_store)
        self.graph_model = GraphModel()
        # Create dataset_manager and data_inspector for inline editors
        from ..core.dataset_manager import DatasetManager
        from .widgets import DataInspector
        dataset_manager = DatasetManager()
        data_inspector = DataInspector()
        self.scene = NodeGraphScene(build_sandbox_registry(), dataset_manager, data_inspector)
        self.view = NodeGraphView(self.scene)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        splitter = QSplitter(Qt.Horizontal)
        layout.addWidget(splitter)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        
        # Saved Models section
        left_layout.addWidget(QLabel("Saved Models"))
        self.model_list = SavedModelList()
        self.model_list.itemDoubleClicked.connect(self._handle_model_double_click)
        left_layout.addWidget(self.model_list, 1)
        controls = QHBoxLayout()
        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self.refresh_models)
        rename_btn = QPushButton("Rename")
        rename_btn.clicked.connect(self._rename_selected_model)
        delete_btn = QPushButton("Delete")
        delete_btn.clicked.connect(self._delete_selected_model)
        controls.addWidget(refresh_btn)
        controls.addWidget(rename_btn)
        controls.addWidget(delete_btn)
        left_layout.addLayout(controls)
        
        # Node Palette section
        left_layout.addWidget(QLabel("Node Palette"))
        self.node_palette = NodePalette(self.scene.registry)
        self.node_palette.node_activated.connect(self._handle_palette_node_activated)
        left_layout.addWidget(self.node_palette, 2)
        
        splitter.addWidget(left_panel)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        
        # View only (properties are now inline on nodes)
        right_layout.addWidget(self.view, 3)
        
        control_row = QHBoxLayout()
        self.edit_samples_btn = QPushButton("Edit Samples")
        self.edit_samples_btn.clicked.connect(self._edit_selected_synthetic)
        self.edit_samples_btn.setEnabled(False)
        run_btn = QPushButton("Run Predictions")
        run_btn.clicked.connect(self._run_predictions)
        control_row.addWidget(self.edit_samples_btn)
        control_row.addStretch()
        control_row.addWidget(run_btn)
        right_layout.addLayout(control_row)
        self.result_panel = SandboxResultPanel()
        right_layout.addWidget(self.result_panel, 2)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(1, 3)

        self.scene.node_selected.connect(self._handle_selection_changed)
        self.scene.connection_created.connect(self._handle_connection_created)
        self.view.node_drop_requested.connect(self._handle_node_drop)
        # Connect inline property changes from nodes
        self.scene.properties_changed.connect(self._handle_properties_changed)
        self._selected_node = None
        self.refresh_models()

    def refresh_models(self) -> None:
        self.model_list.populate(self.model_store.list_models())

    def _handle_model_double_click(self, item: QListWidgetItem) -> None:
        meta: SavedModelMeta = item.data(Qt.UserRole)
        if not meta:
            return
        self._add_model_nodes(meta)

    def _rename_selected_model(self) -> None:
        meta = self.model_list.selected_meta()
        if not meta:
            return
        text, ok = QInputDialog.getText(self, "Rename Model", "New name:", text=meta.name)
        if not ok or not text.strip():
            return
        self.model_store.rename_model(meta.model_id, text.strip())
        self.refresh_models()

    def _delete_selected_model(self) -> None:
        meta = self.model_list.selected_meta()
        if not meta:
            return
        confirm = QMessageBox.question(
            self,
            "Delete model",
            f"Delete saved model '{meta.name}'?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if confirm != QMessageBox.Yes:
            return
        self.model_store.delete_model(meta.model_id)
        self.refresh_models()

    def _add_model_nodes(self, meta: SavedModelMeta) -> None:
        position = self.view.mapToScene(self.view.viewport().rect().center())
        saved_def = self.scene.registry.get("saved_model_ref")
        synth_def = self.scene.registry.get("synthetic_input")
        if not saved_def or not synth_def:
            return
        saved_node = self.scene.create_node(
            saved_def,
            position,
            properties={
                "model_id": meta.model_id,
                "model_name": meta.name,
            },
        )
        synth_pos = position + QPointF(-220, -120)
        synth_node = self.scene.create_node(
            synth_def,
            synth_pos,
            properties={
                "model_id": meta.model_id,
                "model_name": meta.name,
                "schema": json.dumps([spec.__dict__ for spec in meta.feature_schema]),
                "rows": "[]",
            },
        )
        output_def = self.scene.registry.get("prediction_output")
        output_node = None
        if output_def:
            output_pos = position + QPointF(220, 80)
            output_node = self.scene.create_node(output_def, output_pos)
        self.scene.connect_nodes(synth_node.node_id, "dataframe", saved_node.node_id, "dataframe")
        if output_node:
            self.scene.connect_nodes(saved_node.node_id, "predictions", output_node.node_id, "predictions")

    def _handle_node_drop(self, drop_type: str, payload: dict, position: QPointF) -> None:
        if drop_type == "model":
            model_id = payload.get("model_id")
            if model_id:
                self._create_saved_model_node(model_id, position)
            return
        if drop_type == "dataset":
            # Note: Dataset support in sandbox would require DatasetManager
            # For now, we'll skip this but leave the structure for future enhancement
            return
        if drop_type == "node":
            type_name = payload.get("type_name")
            if type_name:
                self._add_node_from_registry(type_name, position)
            return

    def _create_saved_model_node(self, model_id: str, position: Optional[QPointF] = None) -> None:
        definition = self.scene.registry.get("saved_model_ref")
        if not definition:
            return
        try:
            meta = self.model_store.load_metadata(model_id)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Model not found", f"Could not load model: {exc}")
            return
        drop_position = position or self.view.mapToScene(self.view.viewport().rect().center())
        instance = self.scene.create_node(
            definition,
            drop_position,
            properties={
                "model_id": model_id,
                "model_name": meta.name,
            },
        )

    def _add_node_from_registry(self, type_name: str, position: Optional[QPointF] = None) -> None:
        definition = self.scene.registry.get(type_name)
        if not definition:
            return
        pos = position or self.view.mapToScene(self.view.viewport().rect().center())
        props = {}
        node = self.scene.create_node(definition, pos, props)

    def _handle_palette_node_activated(self, type_name: str) -> None:
        position = self.view.mapToScene(self.view.viewport().rect().center())
        self._add_node_from_registry(type_name, position)

    def _handle_connection_created(self, connection: Connection) -> None:
        """Auto-populate synthetic_input schema when connected to saved_model_ref."""
        source_node = self.scene.graph_model.nodes.get(connection.source_node)
        target_node = self.scene.graph_model.nodes.get(connection.target_node)
        
        # Check if synthetic_input is connected to saved_model_ref via dataframe port
        if (
            source_node
            and target_node
            and source_node.definition.type_name == "synthetic_input"
            and target_node.definition.type_name == "saved_model_ref"
            and connection.source_port == "dataframe"
            and connection.target_port == "dataframe"
        ):
            model_id = target_node.properties.get("model_id")
            if model_id:
                try:
                    meta = self.model_store.load_metadata(model_id)
                    # Populate schema in synthetic_input node
                    # Convert FeatureSpec to dict
                    schema_data = []
                    for spec in meta.feature_schema:
                        spec_dict = {
                            "name": spec.name,
                            "kind": spec.kind,
                            "dtype": spec.dtype,
                            "options": spec.options,
                        }
                        schema_data.append(spec_dict)
                    source_node.properties["schema"] = json.dumps(schema_data)
                    source_node.properties["model_id"] = model_id
                    source_node.properties["model_name"] = meta.name
                    # Properties are now inline on nodes, no need to refresh panel
                except Exception as exc:  # noqa: BLE001
                    # Silent fail - model might not exist or other error
                    pass

    def _handle_selection_changed(self, node_id: Optional[str]) -> None:
        node = self.scene.graph_model.nodes.get(node_id) if node_id else None
        self.edit_samples_btn.setEnabled(node is not None and node.definition.type_name == "synthetic_input")
        self._selected_node = node
        # Properties are now inline on nodes
    
    def _handle_properties_changed(self, node_id: str, properties: dict) -> None:
        """Handle property changes from inline editors."""
        # Properties are handled inline, but we can add any workspace-specific logic here if needed
        pass

    def _edit_selected_synthetic(self) -> None:
        node = getattr(self, "_selected_node", None)
        if not node or node.definition.type_name != "synthetic_input":
            return
        schema_raw = node.properties.get("schema", "[]")
        try:
            schema = json.loads(schema_raw)
        except json.JSONDecodeError:
            QMessageBox.warning(
                self,
                "Invalid schema",
                "Cannot edit samples without schema information.\n\nTip: Drag a saved model from the list to automatically set up the schema.",
            )
            return
        if not schema or len(schema) == 0:
            QMessageBox.warning(
                self,
                "No schema",
                "This synthetic input node has no schema defined.\n\nTip: Drag a saved model from the list to automatically set up the schema, or create a synthetic input node by double-clicking a saved model.",
            )
            return
        rows_raw = node.properties.get("rows", "[]")
        try:
            rows = json.loads(rows_raw)
        except json.JSONDecodeError:
            rows = []
        dialog = SyntheticEditorDialog(schema, rows, self)
        if dialog.exec() == QDialog.Accepted:
            new_rows = dialog.get_rows()
            node.properties["rows"] = json.dumps(new_rows)

    def _run_predictions(self) -> None:
        outcome = self.executor.run(self.scene.graph_model)
        if not outcome.success:
            QMessageBox.warning(self, "Prediction error", outcome.message)
            return
        self.result_panel.show_predictions(outcome.prediction_summary or {})

