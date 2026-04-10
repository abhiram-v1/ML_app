from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import pandas as pd

from .model_store import ModelStore
from .nodes import NodeInstance
from .pipeline import GraphModel, NodeExecutionResult


@dataclass
class SandboxOutcome:
    success: bool
    message: str
    prediction_summary: Dict[str, Any] | None = None


class SandboxExecutor:
    def __init__(self, model_store: ModelStore) -> None:
        self.model_store = model_store

    def run(self, graph: GraphModel) -> SandboxOutcome:
        try:
            ordered_nodes = self._topological_sort(graph)
        except ValueError as exc:
            return SandboxOutcome(False, str(exc))

        port_values: Dict[Tuple[str, str], Any] = {}
        prediction_payload: Dict[str, Any] | None = None
        for node_id in ordered_nodes:
            instance = graph.nodes[node_id]
            inputs = self._collect_inputs(graph, port_values, node_id)
            result = self._execute_node(instance, inputs)
            if result is None:
                return SandboxOutcome(False, f"Unsupported node: {instance.definition.display_name}")
            for port_name, value in result.outputs.items():
                key = (node_id, port_name)
                port_values[key] = value
                if instance.definition.type_name == "prediction_output":
                    prediction_payload = value

        if prediction_payload is None:
            return SandboxOutcome(False, "No prediction output node connected.")
        return SandboxOutcome(True, "Predictions ready", prediction_payload)

    def _collect_inputs(
        self,
        graph: GraphModel,
        port_values: Dict[Tuple[str, str], Any],
        node_id: str,
    ) -> Dict[str, Any]:
        # Support multiple connections to same port (Blender-style)
        # First pass: collect all values for each port
        port_collections: Dict[str, list] = {}
        for connection in graph.connections:
            if connection.target_node != node_id:
                continue
            key = (connection.source_node, connection.source_port)
            if key in port_values:
                target_port = connection.target_port
                if target_port not in port_collections:
                    port_collections[target_port] = []
                port_collections[target_port].append(port_values[key])
        
        # Second pass: use single value or merge multiple values
        inputs: Dict[str, Any] = {}
        for port_name, values in port_collections.items():
            if len(values) == 1:
                inputs[port_name] = values[0]
            else:
                # Multiple connections - merge DataFrames or return list
                if all(isinstance(v, pd.DataFrame) for v in values):
                    inputs[port_name] = pd.concat(values, ignore_index=True)
                else:
                    inputs[port_name] = values
        return inputs

    def _topological_sort(self, graph: GraphModel) -> List[str]:
        virtual_edges = []
        spawn_nodes = {nid: n for nid, n in graph.nodes.items() if n.definition.type_name == "spawn"}
        
        for nid, node in graph.nodes.items():
            if node.definition.type_name == "spawn_use":
                ch = node.properties.get("spawn_channel", "").strip()
                if ch:
                    spawn_id = next((snid for snid in spawn_nodes if snid.startswith(ch)), None)
                    if spawn_id:
                        virtual_edges.append((spawn_id, nid))
                        
        incoming_count: Dict[str, int] = {node_id: 0 for node_id in graph.nodes}
        for connection in graph.connections:
            incoming_count[connection.target_node] = incoming_count.get(connection.target_node, 0) + 1
        for src, tgt in virtual_edges:
            incoming_count[tgt] = incoming_count.get(tgt, 0) + 1

        ready = [node_id for node_id, count in incoming_count.items() if count == 0]
        ordered: List[str] = []

        def get_priority(nid: str) -> int:
            inst = graph.nodes.get(nid)
            if not inst:
                return 1
            t_name = inst.definition.type_name
            if t_name == "spawn":
                return 0
            if t_name == "spawn_use":
                try:
                    return int(inst.properties.get("exec_order", "2"))
                except ValueError:
                    return 2
            return 1

        while ready:
            ready.sort(key=get_priority, reverse=True)
            node_id = ready.pop()
            ordered.append(node_id)
            
            for connection in list(graph.connections):
                if connection.source_node == node_id:
                    incoming_count[connection.target_node] -= 1
                    if incoming_count[connection.target_node] == 0:
                        ready.append(connection.target_node)
                        
            for src, tgt in virtual_edges:
                if src == node_id:
                    incoming_count[tgt] -= 1
                    if incoming_count[tgt] == 0:
                        ready.append(tgt)

        if len(ordered) != len(graph.nodes):
            raise ValueError("Cycle detected in sandbox graph")
        return ordered

    def _execute_node(self, instance: NodeInstance, inputs: Dict[str, Any]) -> Any:
        type_name = instance.definition.type_name
        if type_name == "synthetic_input":
            return self._exec_synthetic_input(instance)
        if type_name == "saved_model_ref":
            return self._exec_saved_model(instance, inputs)
        if type_name == "prediction_output":
            return self._exec_prediction_output(inputs)
        return None

    def _exec_synthetic_input(self, instance: NodeInstance):
        rows_data = instance.properties.get("rows", "[]")
        try:
            rows = json.loads(rows_data) if rows_data else []
        except json.JSONDecodeError:
            rows = []
        schema_raw = instance.properties.get("schema", "[]")
        try:
            schema = json.loads(schema_raw) if schema_raw else []
        except json.JSONDecodeError:
            schema = []
        feature_names = [spec["name"] for spec in schema]
        if not rows:
            df = pd.DataFrame(columns=feature_names)
        else:
            df = pd.DataFrame(rows, columns=feature_names)
        for spec in schema:
            if spec.get("kind") == "numeric":
                col = spec["name"]
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return NodeExecutionResult(outputs={"dataframe": df})

    def _exec_saved_model(self, instance: NodeInstance, inputs: Dict[str, Any]):
        df = inputs.get("dataframe")
        if df is None or df.empty:
            raise ValueError("Saved Model requires synthetic input data")
        model_id = instance.properties.get("model_id")
        if not model_id:
            raise ValueError("Saved Model node missing model reference")
        meta = self.model_store.load_metadata(model_id)
        bundle = self.model_store.load_model_bundle(model_id)
        encoded_columns = bundle.get("encoded_columns", [])
        encoded = pd.get_dummies(df, drop_first=True)
        encoded = encoded.reindex(columns=encoded_columns, fill_value=0)
        data = encoded
        for step in bundle.get("preprocessors", []):
            processor = step.get("object")
            if processor is None:
                continue
            transformed = processor.transform(data.values if isinstance(data, pd.DataFrame) else data)
            if isinstance(encoded, pd.DataFrame) and hasattr(transformed, "shape"):
                if transformed.ndim == 2:
                    data = pd.DataFrame(transformed, columns=encoded.columns)
                else:
                    data = transformed
            else:
                data = transformed
        estimator = bundle["estimator"]
        predictions = estimator.predict(data)
        result = {
            "model_id": model_id,
            "model_name": meta.name,
            "problem_type": meta.problem_type,
            "inputs": df.reset_index(drop=True),
            "prediction": predictions.tolist(),
        }
        if meta.problem_type == "classification" and hasattr(estimator, "predict_proba"):
            proba = estimator.predict_proba(data)
            result["probabilities"] = proba.tolist()
            result["classes"] = getattr(estimator, "classes_", [])
        return NodeExecutionResult(outputs={"predictions": result})

    def _exec_prediction_output(self, inputs: Dict[str, Any]):
        payload = inputs.get("predictions")
        if payload is None:
            raise ValueError("Prediction Output requires predictions input")
        return NodeExecutionResult(outputs={"predictions": payload})

